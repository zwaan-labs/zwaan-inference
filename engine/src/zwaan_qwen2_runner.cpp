// Zwaan Native Qwen2 Dense Graph Execution Runtime (G3.4 / G3.5 / G3.7 / G3.8 / G3.10 / G3-P).
// Zero llama.cpp dependencies (uses libggml compute substrate + Zwaan G2/G3 native components).

#include "zwaan_hybrid_ops.h"
#include "zwaan_kv_policy.h"
#include "zwaan_qwen2_runner.h"
// [Z10F-W4-DENSE-BEGIN]
#include "zwaan_w4_dense.h"
// [Z10F-W4-DENSE-END]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <thread>

namespace zwaan::native {

Qwen2Runner::~Qwen2Runner() {
    set_abort_callback(nullptr, nullptr);
    release_last_temp_graph();
    invalidate_cached_graph();
    if (sched_) {
        ggml_backend_sched_synchronize(sched_);
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    pinned_logits_.release();
    pinned_embd_.release();
    pinned_tokens_.release();
    pinned_pos_.release();
    pinned_kv_idxs_.release();
    pinned_kv_idxs_swa_.release();
    pinned_out_ids_.release();
    pinned_mask_.release();
    pinned_mask_swa_.release();
    pinned_rs_read_.release();
    pinned_rs_write_.release();
    pinned_ple_rows_.release();
    pinned_ple_raw_.release();
// [Z10F-DENSE-BEGIN]
    pinned_attn_scale_.release();
// [Z10F-DENSE-END]
    pinned_qsa_pool_cells_.release();
    pinned_qsa_pool_idxs_.release();
    pinned_qsa_pool_mask_.release();
    pinned_qsa_tail_idxs_.release();
    pinned_qsa_new_idxs_.release();
    pinned_qsa_new_rep_.release();
    pinned_qsa_new_pos_.release();
    pinned_scalars_.release();
    // Flush/stop background expert promoter before tearing down split-exec events and backends.
    if (const char * st_env = std::getenv("ZWAAN_SPLIT_TIMERS"), * rp_env = std::getenv("ZWAAN_REPACK_TRACE");
        (st_env && std::strcmp(st_env, "1") == 0) || (rp_env && std::strcmp(rp_env, "1") == 0)) {
        std::fprintf(stderr,
            "{\"type\":\"z4k_kernel_runtime\",\"z4k_mul_mat_calls\":%llu,\"z4k_mul_mat_id_calls\":%llu,\"isa\":\"%s\"}\n",
            static_cast<unsigned long long>(q4k::z4k_mul_mat_calls()),
            static_cast<unsigned long long>(q4k::z4k_mul_mat_id_calls()),
            q4k::q4k_simd_backend_name(q4k::select_q4k_simd_backend()));
    }
    if (glm_coord_) {
        glm_coord_->set_reclaim_bytes_callback(nullptr);
        glm_coord_->set_reclaim_callback(nullptr);
    }
    if (expert_cache_) { expert_cache_->flush_promotions(); }
    if (hybrid_split_exec_) { hybrid_split_exec_->destroy(); hybrid_split_exec_.reset(); }
    if (split_exec_) { split_exec_->destroy(); split_exec_.reset(); }
    if (expert_cache_) { expert_cache_->destroy(); expert_cache_.reset(); }
    if (ple_storage_active_) { ple_table_.close(); ple_storage_active_ = false; }
    moe_streamer_.reset();
    recr_.destroy();
    pkv_.destroy();
    pkv_.set_glm_coordinator(nullptr, KvTier::Gpu);
    kv_.destroy();
    if (glm_coord_) { glm_coord_->destroy(); glm_coord_.reset(); }
// [Z10F-W4-DENSE-BEGIN]
    if (w4_state_) { w4_state_->destroy(pool_); w4_state_.reset(); }
// [Z10F-W4-DENSE-END]
    pool_.destroy_all();
    // Strict teardown order: detach threadpool from CPU backends, free backends, then free pools.
    cpu_tp_.detach_backends();
    if (gpu_backend_) {
        ggml_backend_free(gpu_backend_);
        gpu_backend_ = nullptr;
    }
    if (cpu_backend_) {
        ggml_backend_free(cpu_backend_);
        cpu_backend_ = nullptr;
    }
    cpu_tp_.destroy();
}

bool Qwen2Runner::check_aborted() const {
    if (cancel_flag_.load(std::memory_order_acquire)) {
        return true;
    }
    NativeAbortCallbackFn cb = nullptr;
    void * ud = nullptr;
    {
        std::lock_guard<std::mutex> lk(cb_mu_);
        cb = abort_cb_;
        ud = abort_ud_;
        if (cb) {
            cb_inflight_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    bool aborted = false;
    if (cb) {
        aborted = cb(ud);
        cb_inflight_.fetch_sub(1, std::memory_order_release);
    }
    return aborted;
}

bool Qwen2Runner::ggml_abort_trampoline(void * data) {
    auto * self = static_cast<Qwen2Runner *>(data);
    if (!self) { return false; }
    if (self->check_aborted()) {
        self->eval_aborted_.store(true, std::memory_order_release);
        return true;
    }
    return false;
}

bool Qwen2Runner::ggml_eval_observe_trampoline(ggml_tensor * t, bool ask, void * user_data) {
    auto * self = static_cast<Qwen2Runner *>(user_data);
    if (!self) { return true; }
    if (ask) {
        if (self->check_aborted()) {
            self->eval_aborted_.store(true, std::memory_order_release);
            return true;
        }
        if (!self->node_observer_ || !t || t->name[0] == '\0') { return false; }
        return !self->node_filter_ || self->node_filter_(std::string(t->name));
    }
    if (self->check_aborted()) {
        self->eval_aborted_.store(true, std::memory_order_release);
        return false;
    }
    if (self->node_observer_ && t && t->name[0] != '\0') {
        self->node_observer_(std::string(t->name), t);
    }
    return true;
}

void Qwen2Runner::invalidate_cached_graph() {
    if (cached_decode_.gctx) {
        ggml_free(cached_decode_.gctx);
    }
    cached_decode_ = GraphHandles{};
    cached_mask_pos_ = -2;
    cached_mask_nkv_ = 0;
    cached_mask_seq_id_ = -1;
    cached_mask_paged_epoch_ = 0;
    last_logits_tensor_ = nullptr;
    logits_host_valid_  = false;
    gpu_argmax_ready_   = false;
}

void Qwen2Runner::release_last_temp_graph() {
    if (last_temp_gh_.gctx) {
        ggml_free(last_temp_gh_.gctx);
    }
    last_temp_gh_ = GraphHandles{};
    last_logits_tensor_ = nullptr;
    logits_host_valid_  = false;
    gpu_argmax_ready_   = false;
}

void Qwen2Runner::ensure_host_logits() const {
    if (logits_host_valid_ || !last_logits_tensor_ || n_outputs_ <= 0) {
        return;
    }
    const size_t bytes = static_cast<size_t>(n_outputs_) *
                         static_cast<size_t>(model_->arch().n_vocab) * sizeof(float);
    pinned_logits_.ensure_bytes(bytes);
    ggml_backend_tensor_get(last_logits_tensor_, pinned_logits_.data(), 0, bytes);
    logits_host_valid_ = true;
}

void Qwen2Runner::set_cpu_threads(int32_t n_threads, bool is_batch) {
    const int32_t clamped = std::max<int32_t>(1, n_threads);
    if (cpu_tp_.initialized()) {
        cpu_tp_.apply(clamped, is_batch);
        cur_threads_ = clamped;
        return;
    }
    if (set_n_threads_fn_ && cpu_backend_ && cur_threads_ != clamped) {
        set_n_threads_fn_(cpu_backend_, clamped);
        cur_threads_ = clamped;
    }
    if (set_n_threads_fn_ && gpu_backend_ && ggml_backend_dev_type(ggml_backend_get_device(gpu_backend_)) == GGML_BACKEND_DEVICE_TYPE_CPU) { set_n_threads_fn_(gpu_backend_, clamped); }
}

bool Qwen2Runner::recreate_sched(bool op_offload) {
    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (gpu_backend_) {
        backends.push_back(gpu_backend_);
        bufts.push_back(ggml_backend_get_default_buffer_type(gpu_backend_));
    }
    backends.push_back(cpu_backend_);
    bufts.push_back(ggml_backend_get_default_buffer_type(cpu_backend_));
    ggml_backend_sched_t next = nullptr;
    if (sched_create_fail_next_for_test_) {
        sched_create_fail_next_for_test_ = false;
    } else {
        next = ggml_backend_sched_new(
            backends.data(), bufts.data(), static_cast<int>(backends.size()),
            graph_nodes_cap_, /*parallel=*/false, /*op_offload=*/op_offload);
    }
    if (!next) { return false; }
    if (sched_) {
        ggml_backend_sched_synchronize(sched_);
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    if (sched_) {
        ggml_backend_sched_free(sched_);
    }
    sched_ = next;
    last_eval_cb_ = false;
    cur_op_offload_ = op_offload;
    stats_.last_op_offload_enabled = op_offload;
    const bool need_cb = static_cast<bool>(node_observer_) || (abort_cb_ != nullptr);
    if (need_cb) {
        ggml_backend_sched_set_eval_callback(
            sched_, &Qwen2Runner::ggml_eval_observe_trampoline, this);
        last_eval_cb_ = true;
    }
    return true;
}

bool Qwen2Runner::can_use_host_embd(bool need_eval_cb) const {
    // Keep ggml_get_rows inside graph when node_observer_ is active so "inp_embd" fires as an observed node.
    return host_embd_cap_ && !need_eval_cb;
}

bool Qwen2Runner::dequant_tokens_to_host(const int32_t * tokens, int32_t n_tokens, float * dst) const {
    const ggml_tensor * te = model_->tok_embd();
    if (!te || !te->data || !dst) { return false; }
    const int64_t n_embd  = model_->arch().n_embd;
    const int64_t n_vocab = model_->arch().n_vocab;
    const size_t  row_nb  = te->nb[1];
    const float   sc      = model_->arch().embd_scale;
    const bool    on_host = !te->buffer || ggml_backend_buffer_is_host(te->buffer);
    const uint8_t * base  = on_host ? static_cast<const uint8_t *>(te->data) : nullptr;

    if (te->type == GGML_TYPE_F32) {
        const size_t row_bytes = static_cast<size_t>(n_embd) * sizeof(float);
        for (int32_t i = 0; i < n_tokens; ++i) {
            if (tokens[i] < 0 || tokens[i] >= n_vocab) { return false; }
            float * row = dst + static_cast<size_t>(i) * n_embd;
            const size_t off = static_cast<size_t>(tokens[i]) * row_nb;
            if (on_host) {
                std::memcpy(row, base + off, row_bytes);
            } else {
                ggml_backend_tensor_get(te, row, off, row_bytes);
            }
            if (sc != 1.0f) {
                for (int64_t j = 0; j < n_embd; ++j) { row[j] *= sc; }
            }
        }
        return true;
    }

    const ggml_type_traits * traits = ggml_get_type_traits(te->type);
    if (!traits || !traits->to_float) { return false; }
    std::vector<uint8_t> row_buf;
    if (!on_host) { row_buf.resize(row_nb); }
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= n_vocab) { return false; }
        float * row = dst + static_cast<size_t>(i) * n_embd;
        const size_t off = static_cast<size_t>(tokens[i]) * row_nb;
        const void * src_row = nullptr;
        if (on_host) {
            src_row = base + off;
        } else {
            ggml_backend_tensor_get(te, row_buf.data(), off, row_nb);
            src_row = row_buf.data();
        }
        traits->to_float(src_row, row, n_embd);
        if (sc != 1.0f) {
            for (int64_t j = 0; j < n_embd; ++j) { row[j] *= sc; }
        }
    }
    return true;
}

bool Qwen2Runner::resolve_attention_dispatch(std::string & err_out) {
    const auto & arch = model_->arch();
    const bool use_gpu_kv = gpu_backend_ && cfg_.kv_offload;
    const bool req_fa_probe = (cfg_.attn_dispatch != AttentionDispatch::Standard);
    std::vector<ggml_type> eff_k, eff_v;
    resolve_mixed_kv_dtypes(
        arch.n_layers, cfg_.kv_type_k, cfg_.kv_type_v,
        arch.head_dim_k, arch.head_dim_v,
        arch.head_dim_k_per_layer, arch.head_dim_v_per_layer,
        arch.kv_source_layer, use_gpu_kv, req_fa_probe,
        cfg_.enable_mixed_kv_dtype, eff_k, eff_v);
    bool kv_is_f32 = false;
    bool v_quantized = false;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        if (arch.kv_source_at(il) == -2) { continue; }
        const size_t i = static_cast<size_t>(il);
        if (eff_k[i] == GGML_TYPE_F32 || eff_v[i] == GGML_TYPE_F32) { kv_is_f32 = true; }
        if (ggml_is_quantized(eff_v[i])) { v_quantized = true; }
    }

    auto backend_supports_fa = [&](ggml_backend_t be) -> bool {
        if (!be || kv_is_f32) { return false; }
        auto probe_hd = [&](int64_t nh, int64_t hkv, int64_t hd_k, int64_t hd_v, ggml_type tk, ggml_type tv) -> bool {
            if (nh <= 0 || hkv <= 0 || (nh % hkv) != 0) { return false; }
            std::vector<uint8_t> tmp(ggml_tensor_overhead() * 16 + 2048);
            ggml_init_params gp{tmp.size(), tmp.data(), true};
            ggml_context * pctx = ggml_init(gp);
            if (!pctx) { return false; }
            ggml_tensor * q = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, hd_k, 1, nh, 1);
            ggml_tensor * k = ggml_new_tensor_4d(pctx, tk, hd_k, 256, hkv, 1);
            ggml_tensor * v = ggml_new_tensor_4d(pctx, tv, hd_v, 256, hkv, 1);
            ggml_tensor * m = ggml_new_tensor_4d(pctx, GGML_TYPE_F16, 256, 1, 1, 1);
            ggml_tensor * fa = ggml_flash_attn_ext(
                pctx, q, k, v, m, 1.0f / std::sqrt(static_cast<float>(hd_k)), 0.0f, 0.0f);
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            const bool ok = ggml_backend_supports_op(be, fa);
            ggml_free(pctx);
            return ok;
        };
        if (arch.n_layers == 0) {
            return probe_hd(arch.n_head, arch.n_head_kv, arch.head_dim_k, arch.head_dim_v, cfg_.kv_type_k, cfg_.kv_type_v);
        }
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            if (arch.kv_source_at(il) != -1) { continue; }
            const size_t i = static_cast<size_t>(il);
            if (!probe_hd(arch.head_at(il), arch.head_kv_at(il), arch.head_dim_k_at(il), arch.head_dim_v_at(il), eff_k[i], eff_v[i])) {
                return false;
            }
        }
        return true;
    };

    ggml_backend_t attn_be = use_gpu_kv ? gpu_backend_ : cpu_backend_;
    const bool fa_supported = backend_supports_fa(attn_be);
    const ZwaanAttentionMode req_mode =
        (cfg_.attn_dispatch == AttentionDispatch::FlashAttn) ? ZWAAN_ATTN_FLASH_ATTN :
        (cfg_.attn_dispatch == AttentionDispatch::Standard)  ? ZWAAN_ATTN_STANDARD :
                                                               ZWAAN_ATTN_AUTO;
    const ZwaanAttentionDecision decision =
        zwaan_resolve_attention_policy(req_mode, fa_supported, v_quantized);

    if (!decision.ok) {
        if (req_mode == ZWAAN_ATTN_FLASH_ATTN) {
            ggml_backend_dev_t attn_dev = attn_be ? ggml_backend_get_device(attn_be) : nullptr;
            const char * be_name = attn_be ? ggml_backend_name(attn_be) : "unknown";
            const char * dev_desc = attn_dev ? ggml_backend_dev_description(attn_dev) : "";
            err_out = "FlashAttention requested but unsupported by target backend '" +
                      std::string(be_name ? be_name : "unknown") +
                      ((dev_desc && dev_desc[0]) ? " (" + std::string(dev_desc) + ")" : "") +
                      "' for head_dim=" + std::to_string(arch.head_dim_k) + " / KV types (" +
                      ggml_type_name(cfg_.kv_type_k) + "/" + ggml_type_name(cfg_.kv_type_v) + ")";
            if (attn_dev && zwaan_backend_dev_is_metal(attn_dev)) {
                err_out += "; ggml-metal requires simdgroup_mm support (Apple7+; unavailable on Metal 2 / Intel / paravirtual GPUs)";
            }
        } else if (req_mode == ZWAAN_ATTN_STANDARD) {
            err_out = "Standard attention unsupported with quantized V KV cache (" +
                      std::string(ggml_type_name(cfg_.kv_type_v)) + "); enable FlashAttention";
        } else {
            err_out = "No supported attention path for quantized V KV cache on target backend";
        }
        return false;
    }
    if (decision.fell_back_to_std) {
        if (cfg_.paged_kv && cfg_.paged_prefix_cache) {
            // Z77-FAOFF-01: refuse silent FA disable when paged prefix-reuse holes can occur
            // (measured max_abs=0.4457, 15/16 drift on FA=OFF vs 0.00000000 on FA=ON in Z7).
            err_out = "Refusing silent FlashAttention fallback to Standard with paged_kv prefix reuse enabled "
                      "(Z77-FAOFF-01: non-FA masked-hole drift observed on prefix reuse). "
                      "Use a FlashAttention-capable head_dim/KV dtype or explicitly pass Standard attention.";
            return false;
        }
        std::fprintf(stderr,
            "[zwaan-native] Auto attention fell back to Standard (FlashAttention unsupported for head_dim=%lld, KV=%s/%s)\n",
            static_cast<long long>(arch.head_dim_k),
            ggml_type_name(cfg_.kv_type_k),
            ggml_type_name(cfg_.kv_type_v));
    }
    if (!decision.use_flash_attn && cfg_.paged_kv && cfg_.paged_prefix_cache) {
        std::fprintf(stderr,
            "[zwaan-native] WARNING (Z77-FAOFF-01): Standard attention (FA=OFF) with paged_kv prefix reuse "
            "can exhibit masked-hole numerical drift; prefer FlashAttention=ON.\n");
    }
    use_flash_attn_ = decision.use_flash_attn;
    return true;
}

} // namespace zwaan::native
