// Zwaan Native Qwen2 Dense Graph Execution Runtime (G3.4 / G3.5 / G3.7 / G3.8 / G3.10 / G3-P).
// Zero llama.cpp dependencies (uses libggml compute substrate + Zwaan G2/G3 native components).

#include "zwaan_hybrid_ops.h"
#include "zwaan_qwen2_runner.h"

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

namespace {

inline uint64_t elapsed_us(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

// IEEE-754 float32 -> float16 conversion for causal mask values (0.0f and -INF).
inline uint16_t f32_to_f16_mask(float v) {
    if (v == 0.0f) { return 0x0000u; }
    if (std::isinf(v) && v < 0.0f) { return 0xFC00u; } // -INFINITY in IEEE-754 binary16
    return ggml_fp32_to_fp16(v);
}

} // namespace

Qwen2Runner::~Qwen2Runner() {
    set_abort_callback(nullptr, nullptr);
    release_last_temp_graph();
    invalidate_cached_graph();
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    pinned_logits_.release();
    pinned_embd_.release();
    pinned_tokens_.release();
    pinned_pos_.release();
    pinned_kv_idxs_.release();
    pinned_out_ids_.release();
    pinned_mask_.release();
    pinned_mask_swa_.release();
    pinned_rs_read_.release();
    pinned_rs_write_.release();
    pinned_ple_rows_.release();
    pinned_qsa_pool_cells_.release();
    pinned_qsa_pool_idxs_.release();
    pinned_qsa_pool_mask_.release();
    pinned_qsa_tail_idxs_.release();
    pinned_qsa_new_idxs_.release();
    pinned_qsa_new_rep_.release();
    pinned_qsa_new_pos_.release();
    pinned_scalars_.release();
    // Flush/stop background expert promoter before tearing down split-exec events and backends.
    if (expert_cache_) { expert_cache_->flush_promotions(); }
    if (split_exec_) { split_exec_->destroy(); split_exec_.reset(); }
    if (expert_cache_) { expert_cache_->destroy(); expert_cache_.reset(); }
    moe_streamer_.reset();
    recr_.destroy();
    pkv_.destroy();
    kv_.destroy();
    pool_.destroy_all();
    if (gpu_backend_) {
        ggml_backend_free(gpu_backend_);
        gpu_backend_ = nullptr;
    }
    if (cpu_backend_) {
        ggml_backend_free(cpu_backend_);
        cpu_backend_ = nullptr;
    }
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

void Qwen2Runner::set_cpu_threads(int32_t n_threads) {
    const int32_t clamped = std::max<int32_t>(1, n_threads);
    if (set_n_threads_fn_ && cpu_backend_ && cur_threads_ != clamped) {
        set_n_threads_fn_(cpu_backend_, clamped);
        cur_threads_ = clamped;
    }
    if (set_n_threads_fn_ && gpu_backend_ && ggml_backend_dev_type(ggml_backend_get_device(gpu_backend_)) == GGML_BACKEND_DEVICE_TYPE_CPU) { set_n_threads_fn_(gpu_backend_, clamped); }
}

bool Qwen2Runner::recreate_sched(bool op_offload) {
    release_last_temp_graph();
    invalidate_cached_graph();
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    last_eval_cb_ = false;
    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (gpu_backend_) {
        backends.push_back(gpu_backend_);
        bufts.push_back(ggml_backend_get_default_buffer_type(gpu_backend_));
    }
    backends.push_back(cpu_backend_);
    bufts.push_back(ggml_backend_get_default_buffer_type(cpu_backend_));
    sched_ = ggml_backend_sched_new(
        backends.data(), bufts.data(), static_cast<int>(backends.size()),
        graph_nodes_cap_, /*parallel=*/false, /*op_offload=*/op_offload);
    if (!sched_) { return false; }
    cur_op_offload_ = op_offload;
    stats_.last_op_offload_enabled = op_offload;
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
    const bool kv_quantized = ggml_is_quantized(cfg_.kv_type_k) || ggml_is_quantized(cfg_.kv_type_v);
    const bool kv_is_f32    = (cfg_.kv_type_k == GGML_TYPE_F32 || cfg_.kv_type_v == GGML_TYPE_F32);

    auto backend_supports_fa = [&](ggml_backend_t be) -> bool {
        if (!be || kv_is_f32) { return false; }
        auto probe_hd = [&](int64_t hkv, int64_t hd_k, int64_t hd_v) -> bool {
            std::vector<uint8_t> tmp(ggml_tensor_overhead() * 16 + 2048);
            ggml_init_params gp{tmp.size(), tmp.data(), true};
            ggml_context * pctx = ggml_init(gp);
            if (!pctx) { return false; }
            ggml_tensor * q = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, hd_k, 1, arch.n_head, 1);
            ggml_tensor * k = ggml_new_tensor_4d(pctx, cfg_.kv_type_k, hd_k, 256, hkv, 1);
            ggml_tensor * v = ggml_new_tensor_4d(pctx, cfg_.kv_type_v, hd_v, 256, hkv, 1);
            ggml_tensor * m = ggml_new_tensor_4d(pctx, GGML_TYPE_F16, 256, 1, 1, 1);
            ggml_tensor * fa = ggml_flash_attn_ext(
                pctx, q, k, v, m, 1.0f / std::sqrt(static_cast<float>(hd_k)), 0.0f, 0.0f);
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            const bool ok = ggml_backend_supports_op(be, fa);
            ggml_free(pctx);
            return ok;
        };
        if (!probe_hd(arch.n_head_kv, arch.head_dim_k, arch.head_dim_v)) { return false; }
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            const int64_t hkv = arch.head_kv_at(il);
            const int64_t hk = arch.head_dim_k_at(il);
            const int64_t hv = arch.head_dim_v_at(il);
            if ((hkv != arch.n_head_kv || hk != arch.head_dim_k || hv != arch.head_dim_v) && !probe_hd(hkv, hk, hv)) {
                return false;
            }
        }
        return true;
    };

    ggml_backend_t attn_be = (gpu_backend_ && cfg_.kv_offload) ? gpu_backend_ : cpu_backend_;
    const bool fa_supported = backend_supports_fa(attn_be);
    const bool v_quantized  = kv_quantized && ggml_is_quantized(cfg_.kv_type_v);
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
        std::fprintf(stderr,
            "[zwaan-native] Auto attention fell back to Standard (FlashAttention unsupported for head_dim=%lld, KV=%s/%s)\n",
            static_cast<long long>(arch.head_dim_k),
            ggml_type_name(cfg_.kv_type_k),
            ggml_type_name(cfg_.kv_type_v));
    }
    use_flash_attn_ = decision.use_flash_attn;
    return true;
}

ExecResult Qwen2Runner::create(
        const NativeWeightModel &      model,
        const Qwen2ContextConfig &     cfg,
        std::unique_ptr<Qwen2Runner> & out_runner) {
    out_runner.reset();
    if (!is_native_supported_arch(model.arch().kind)) {
        return {ExecStatus::Unsupported,
                "native runtime does not support architecture '" + model.arch().arch_name + "'"};
    }
    if (cfg.n_ctx <= 0 || cfg.n_ubatch <= 0) {
        return {ExecStatus::InvalidArgument, "n_ctx and n_ubatch must be positive"};
    }
    if (cfg.n_seq_max <= 0 || cfg.n_seq_max > 256 || cfg.n_seq_max > cfg.n_ctx) {
        return {ExecStatus::InvalidArgument, "n_seq_max must be in [1, min(256, n_ctx)]"};
    }

    ensure_ggml_backends_loaded();
    auto r = std::make_unique<Qwen2Runner>();
    r->model_ = &model;
    r->cfg_   = cfg;
    r->cfg_.n_ubatch = std::min<int32_t>(cfg.n_ubatch, cfg.n_ctx);
    if (cfg.pool_budget_bytes > 0) {
        r->pool_.set_max_budget_bytes(cfg.pool_budget_bytes);
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        return {ExecStatus::InternalError, "no GGML CPU backend device available"};
    }
    r->cpu_backend_ = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!r->cpu_backend_) {
        return {ExecStatus::InternalError, "failed to initialize GGML CPU backend"};
    }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    if (cpu_reg) {
        r->set_n_threads_fn_ = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads"));
        r->cpu_abort_fn_ = reinterpret_cast<ggml_backend_set_abort_callback_t>(
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_abort_callback"));
    }
    r->set_cpu_threads(cfg.n_threads);
    if (r->cpu_abort_fn_) {
        r->cpu_abort_fn_(r->cpu_backend_, &Qwen2Runner::ggml_abort_trampoline, r.get());
    }

    ggml_backend_dev_t gpu_dev = model.gpu_device();
    if (gpu_dev) {
        r->gpu_backend_ = ggml_backend_dev_init(gpu_dev, nullptr);
        if (!r->gpu_backend_) {
            return {ExecStatus::InternalError, "failed to initialize GGML GPU backend"};
        }
        ggml_backend_reg_t gpu_reg = ggml_backend_dev_backend_reg(gpu_dev);
        if (gpu_reg) {
            r->gpu_abort_fn_ = reinterpret_cast<ggml_backend_set_abort_callback_t>(
                ggml_backend_reg_get_proc_address(gpu_reg, "ggml_backend_set_abort_callback"));
            if (r->gpu_abort_fn_) {
                r->gpu_abort_fn_(r->gpu_backend_, &Qwen2Runner::ggml_abort_trampoline, r.get());
            }
        }
    }

    std::string attn_err;
    if (!r->resolve_attention_dispatch(attn_err)) {
        return {ExecStatus::Unsupported, attn_err};
    }

    const auto & arch = model.arch();
    r->is_hybrid_ = is_hybrid_arch(arch.kind);
    r->has_global_attn_ = false;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        if (arch.is_recurrent_at(il)) { continue; }
        const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                            arch.is_swa_layer[static_cast<size_t>(il)] != 0;
        if (!is_swa) { r->has_global_attn_ = true; break; }
    }
    if (r->is_hybrid_ && arch.indexer.enabled && arch.indexer.kpool > 0 && cfg.n_ctx > arch.indexer.top_k) {
        if (arch.indexer.kpool < 2 || arch.indexer.top_k < arch.indexer.kpool ||
            (arch.indexer.top_k % arch.indexer.kpool) != 0) {
            return {ExecStatus::Unsupported,
                    "qwen4exp QSA requires kpool >= 2 dividing indexer.top_k (top_k >= kpool, fail-closed)"};
        }
        r->qsa_active_ = true;
        ggml_backend_t qsa_be = (r->gpu_backend_ && cfg.kv_offload) ? r->gpu_backend_ : r->cpu_backend_;
        r->qsa_use_li_op_ = qsa::backend_supports_lightning_indexer(
            qsa_be, arch.indexer.head_size, arch.indexer.n_head);
        r->qsa_use_topk_mask_op_ = qsa::backend_supports_top_k_mask(
            qsa_be, r->use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32,
            cfg.n_ctx, arch.indexer.kpool, std::max<int64_t>(1, arch.indexer.top_k / arch.indexer.kpool));
    }

    // Build canonical StateCompatDescriptor (covers identity, KV layout, effective attention & recurrent schema).
    uint64_t kv_dig = 14695981039346656037ULL;
    uint32_t n_attn_l = 0, n_shared_l = 0;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const int32_t src = arch.kv_source_at(il);
        if (src == -1) { n_attn_l++; }
        else if (src >= 0) { n_attn_l++; n_shared_l++; }
        auto mix = [&](uint64_t v) { kv_dig ^= v; kv_dig *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(src + 2));
        mix(static_cast<uint64_t>(arch.head_dim_k_at(il)));
        mix(static_cast<uint64_t>(arch.head_dim_v_at(il)));
        mix(static_cast<uint64_t>(arch.head_kv_at(il)));
    }
    const char * env_rd_compat = std::getenv("ZWAAN_KV_ROT_DISABLE");
    const bool kv_rot_on = !(env_rd_compat && std::strcmp(env_rd_compat, "1") == 0) &&
                           (ggml_is_quantized(cfg.kv_type_k) || ggml_is_quantized(cfg.kv_type_v));
    const bool use_gpu_kv_eff = cfg.kv_offload && (gpu_dev != nullptr);
    StateCompatDescriptor cd{};
    cd.model_sha256       = !cfg.model_sha256.empty() ? cfg.model_sha256 : ("gguf_bytes:" + std::to_string(model.gguf().total_tensor_bytes()));
    cd.model_revision     = cfg.model_revision;
    cd.arch_name          = arch.arch_name;
    cd.arch_kind          = arch_kind_name(arch.kind);
    cd.rope_config        = "mode=" + std::to_string(static_cast<int>(arch.rope_mode)) +
                            ",dim=" + std::to_string(arch.rope_dim) +
                            ",base=" + std::to_string(arch.rope_freq_base) +
                            ",scale=" + std::to_string(arch.rope_freq_scale);
    if (arch.rope_mode == RopeMode::Imrope) {
        cd.rope_config += ",sec=" + std::to_string(arch.hybrid.rope_sections[0]) + "/" +
                          std::to_string(arch.hybrid.rope_sections[1]) + "/" +
                          std::to_string(arch.hybrid.rope_sections[2]) + "/" +
                          std::to_string(arch.hybrid.rope_sections[3]);
    }
    cd.adapter_id         = cfg.adapter_id;
    cd.kv_type_k          = cfg.kv_type_k;
    cd.kv_type_v          = cfg.kv_type_v;
    cd.kv_block_size      = cfg.paged_kv ? (cfg.paged_block_size > 0 ? cfg.paged_block_size : 16u) : 256u;
    cd.kv_layout_ver      = cfg.paged_kv ? 2u : 1u;
    cd.has_hetero_kv      = arch.has_hetero_kv || r->is_hybrid_;
    cd.n_attn_layers      = n_attn_l;
    cd.n_shared_kv_layers = n_shared_l;
    cd.kv_layout_digest   = kv_dig;
    cd.attn_semantics.impl            = r->use_flash_attn_ ? AttentionImplKind::FlashAttn : AttentionImplKind::Standard;
    cd.attn_semantics.backend_name    = use_gpu_kv_eff ? (ggml_backend_name(r->gpu_backend_)) : "cpu";
    cd.attn_semantics.device_arch     = use_gpu_kv_eff ? (ggml_backend_dev_description(gpu_dev)) : "cpu";
    cd.attn_semantics.kernel_version  = "ggml-1579b02";
    // CPU FlashAttention uses F32 accumulators (ggml-cpu/ops.cpp). CUDA FlashAttention chooses
    // half2 (F16) vs float (F32) VKQ accumulators per kernel/tile/head_dim internally and ignores
    // ggml_flash_attn_ext_get_prec, so report Unknown on GPU FA instead of mislabeling as F16.
    cd.attn_semantics.effective_accum = r->use_flash_attn_
        ? (use_gpu_kv_eff ? AccumPrecision::Unknown : AccumPrecision::F32)
        : AccumPrecision::F32;
    cd.attn_semantics.flash_attn_on   = r->use_flash_attn_;
    cd.attn_semantics.kv_rotation_on  = kv_rot_on;
    cd.attn_semantics.swa_enabled     = arch.any_swa_layer;
    cd.attn_semantics.qsa_enabled     = r->qsa_active_;
    cd.attn_semantics.numerical_flags = "paged=" + std::string(cfg.paged_kv ? "1" : "0") +
                                        ",kv_offload=" + (use_gpu_kv_eff ? "1" : "0");
    cd.recurrent_schema = arch.recurrent;
    r->compat_desc_ = cd;

    uint64_t compat_digest = 14695981039346656037ULL;
    auto hstr = [&](const std::string & s) {
        for (unsigned char c : s) { compat_digest ^= c; compat_digest *= 1099511628211ULL; }
    };
    auto hu64 = [&](uint64_t v) {
        compat_digest ^= v + 0x9e3779b97f4a7c15ULL + (compat_digest << 6) + (compat_digest >> 2);
    };
    hstr(cd.arch_kind); hstr(cd.rope_config);
    hstr(cd.attn_semantics.backend_name); hstr(cd.attn_semantics.device_arch);
    hstr(cd.attn_semantics.kernel_version); hstr(cd.attn_semantics.numerical_flags);
    hu64(static_cast<uint64_t>(cd.attn_semantics.impl));
    hu64(static_cast<uint64_t>(cd.attn_semantics.effective_accum));
    hu64(cd.attn_semantics.kv_rotation_on ? 1u : 0u);
    hu64(cd.attn_semantics.swa_enabled ? 1u : 0u);
    hu64(cd.attn_semantics.qsa_enabled ? 1u : 0u);
    hu64(cd.kv_layout_digest);
    hu64(cd.recurrent_schema.layer_map_digest);
    hu64(cd.recurrent_schema.state_bytes_seq);

    std::string kv_err;
    if (cfg.paged_kv) {
        const uint32_t bs = cfg.paged_block_size > 0 ? cfg.paged_block_size : 16u;
        const bool use_gpu_kv = cfg.kv_offload && (gpu_dev != nullptr);
        // Pad auto-sized GPU FlashAttention slabs to GGML's FATTN_KQ_STRIDE (256 rows) so
        // gqa_opt / KV_max fast paths stay enabled without inflating tiny CPU/Standard slabs.
        const int32_t padded_ctx = (use_gpu_kv && r->use_flash_attn_)
            ? (((cfg.n_ctx + 255) / 256) * 256)
            : cfg.n_ctx;
        const uint32_t ctx_blks = static_cast<uint32_t>((padded_ctx + static_cast<int32_t>(bs) - 1) / static_cast<int32_t>(bs));
        PagedKvConfig pcfg{};
        pcfg.n_layers            = arch.n_layers;
        pcfg.n_head_kv           = arch.n_head_kv;
        pcfg.n_head_kv_per_layer = arch.n_head_kv_per_layer;
        pcfg.head_dim_k          = arch.head_dim_k;
        pcfg.head_dim_v          = arch.head_dim_v;
        pcfg.head_dim_k_per_layer = arch.head_dim_k_per_layer;
        pcfg.head_dim_v_per_layer = arch.head_dim_v_per_layer;
        pcfg.kv_source_layer      = arch.kv_source_layer;
        pcfg.compat_digest        = compat_digest;
        pcfg.n_ctx               = cfg.n_ctx;
        pcfg.n_seq_max           = cfg.n_seq_max;
        pcfg.block_size          = bs;
        pcfg.gpu_blocks          = use_gpu_kv ? (cfg.paged_gpu_blocks > 0 ? cfg.paged_gpu_blocks : std::max<uint32_t>(1u, ctx_blks)) : 0u;
        pcfg.host_blocks         = use_gpu_kv ? cfg.paged_host_blocks : (cfg.paged_host_blocks > 0 ? cfg.paged_host_blocks : std::max<uint32_t>(1u, ctx_blks));
        pcfg.type_k              = cfg.kv_type_k;
        pcfg.type_v              = cfg.kv_type_v;
        pcfg.kv_offload          = use_gpu_kv;
        pcfg.flash_attn          = r->use_flash_attn_;
        pcfg.use_pinned_host     = cfg.paged_pinned_host;
        pcfg.enable_prefix_cache = cfg.paged_prefix_cache;
        pcfg.enable_checksums    = cfg.paged_checksums;
        pcfg.max_cached_blocks   = cfg.paged_max_cached_blocks;
        pcfg.model_sha256        = !cfg.model_sha256.empty() ? cfg.model_sha256 : ("gguf_bytes:" + std::to_string(model.gguf().total_tensor_bytes()));
        pcfg.model_revision      = cfg.model_revision;
        pcfg.arch_kind           = arch.arch_name;
        pcfg.rope_config         = "dim=" + std::to_string(arch.rope_dim) + ",base=" + std::to_string(arch.rope_freq_base) + ",scale=" + std::to_string(arch.rope_freq_scale);
        pcfg.adapter_id          = cfg.adapter_id;
        pcfg.exec_config         = std::string(ggml_type_name(cfg.kv_type_k)) + "/" + ggml_type_name(cfg.kv_type_v) + "/fa=" + (r->use_flash_attn_ ? "1" : "0");
        {
            const char * env_rd = std::getenv("ZWAAN_KV_ROT_DISABLE");
            pcfg.enable_kv_rotation = !(env_rd && std::strcmp(env_rd, "1") == 0);
        }
        const PagedKvStatus pst = r->pkv_.allocate(r->pool_, gpu_dev, r->gpu_backend_, r->cpu_backend_, pcfg, &kv_err);
        if (pst != PagedKvStatus::Ok) {
            const ExecStatus st = (pst == PagedKvStatus::Unsupported) ? ExecStatus::Unsupported :
                                  (pst == PagedKvStatus::OutOfMemory) ? ExecStatus::OutOfMemory :
                                                                        ExecStatus::InvalidArgument;
            return {st, kv_err.empty() ? paged_kv_status_name(pst) : kv_err};
        }
    } else {
        KvCacheConfig kv_cfg{};
        kv_cfg.n_layers   = arch.n_layers;
        kv_cfg.n_head_kv  = arch.n_head_kv;
        kv_cfg.n_head_kv_per_layer = arch.n_head_kv_per_layer;
        kv_cfg.head_dim_k = arch.head_dim_k;
        kv_cfg.head_dim_v = arch.head_dim_v;
        kv_cfg.head_dim_k_per_layer = arch.head_dim_k_per_layer;
        kv_cfg.head_dim_v_per_layer = arch.head_dim_v_per_layer;
        kv_cfg.kv_source_layer      = arch.kv_source_layer;
        kv_cfg.n_ctx      = cfg.n_ctx;
        kv_cfg.n_seq_max  = cfg.n_seq_max;
        kv_cfg.type_k     = cfg.kv_type_k;
        kv_cfg.type_v     = cfg.kv_type_v;
        kv_cfg.kv_offload = cfg.kv_offload && (gpu_dev != nullptr);
        kv_cfg.flash_attn = r->use_flash_attn_;
        {
            const char * env_rd = std::getenv("ZWAAN_KV_ROT_DISABLE");
            kv_cfg.enable_kv_rotation = !(env_rd && std::strcmp(env_rd, "1") == 0);
        }
        if (!r->kv_.allocate(r->pool_, gpu_dev, kv_cfg, &kv_err)) {
            const ExecStatus st = (kv_err.find("unsupported") != std::string::npos ||
                                   kv_err.find("requires flash_attn") != std::string::npos)
                ? ExecStatus::Unsupported
                : ExecStatus::OutOfMemory;
            return {st, kv_err};
        }
    }

    // Allocate hybrid O(1) recurrent / conv / PLE-conv state store when model has recurrent layers.
    if (r->is_hybrid_) {
        RecurrentStoreConfig rcfg{};
        rcfg.schema               = arch.recurrent;
        rcfg.n_seq_max            = cfg.n_seq_max;
        // QSA kpool rows are indexed by physical KV slot (kv_idxs), which can exceed cfg.n_ctx
        // when PagedKV pads GPU slabs to 256 rows or allocates extra blocks for multi-seq COW/reuse.
        rcfg.n_ctx                = r->qsa_active_
            ? std::max<int32_t>(cfg.n_ctx, r->kv_tier_row_capacity())
            : cfg.n_ctx;
        rcfg.offload_to_gpu       = cfg.kv_offload && (gpu_dev != nullptr);
        rcfg.use_pinned_host      = cfg.paged_pinned_host;
        rcfg.enable_tx_backups    = cfg.enable_recurrent_tx_backups;
        rcfg.max_checkpoint_bytes = cfg.recurrent_max_checkpoint_bytes;
        rcfg.max_checkpoints      = cfg.recurrent_max_checkpoints;
        rcfg.compat               = r->compat_desc_;
        rcfg.layers.resize(static_cast<size_t>(arch.n_layers));
        const int64_t head_d   = arch.hybrid.ssm_state_size;
        const int64_t n_kh     = arch.hybrid.ssm_group_count;
        const int64_t n_vh     = arch.hybrid.ssm_time_step_rank;
        const int64_t conv_dim = 2 * head_d * n_kh + head_d * n_vh;
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            auto & ls = rcfg.layers[static_cast<size_t>(il)];
            ls.layer_idx = static_cast<int32_t>(il);
            if (arch.is_recurrent_at(il)) {
                ls.is_recurrent  = true;
                ls.conv_cols     = arch.hybrid.ssm_conv_kernel - 1;
                ls.conv_channels = conv_dim;
                ls.ssm_elems     = head_d * head_d * n_vh;
            }
            if (arch.is_ple_at(il)) {
                ls.is_ple_conv   = true;
                ls.ple_hist_cols = (arch.ple_ngram.conv_kernel - 1) * arch.ple_ngram.ngram_size;
                ls.ple_channels  = arch.hc.count * arch.n_embd;
            }
            if (r->qsa_active_ && il < static_cast<int64_t>(arch.indexer.compress_ratios.size()) &&
                arch.indexer.compress_ratios[static_cast<size_t>(il)] > 0) {
                ls.is_qsa_kpool  = true;
                ls.qsa_kpool_dim = 2 * arch.indexer.head_size;
            }
        }
        std::string rerr;
        const RecurrentStatus rst = r->recr_.allocate(
            r->pool_, gpu_dev, r->gpu_backend_, r->cpu_backend_, rcfg, &rerr);
        if (rst != RecurrentStatus::Ok) {
            return {rst == RecurrentStatus::OutOfMemory ? ExecStatus::OutOfMemory : ExecStatus::InvalidArgument,
                    rerr.empty() ? recurrent_status_name(rst) : rerr};
        }
    }

    // Determine whether single-GPU-split host embedding dequant is safe and beneficial:
    // true when GPU holds all transformer layers + output + KV, while token_embd stays on CPU mmap.
    const auto & ms = model.stats();
    const ggml_tensor * te = model.tok_embd();
    const bool kv_on_gpu = cfg.paged_kv ? (r->pkv_.default_exec_tier() == KvTier::Gpu) : r->kv_.on_gpu();
    const bool te_dequant_ok = te && te->data &&
        (te->type == GGML_TYPE_F32 ||
         (ggml_get_type_traits(te->type) && ggml_get_type_traits(te->type)->to_float != nullptr));
    r->host_embd_cap_ = (r->gpu_backend_ != nullptr)
                     && kv_on_gpu
                     && !r->is_hybrid_
                     && (arch.ple_dim == 0)
                     && !ms.tok_embd_on_gpu
                     && ms.output_on_gpu
                     && (ms.offloaded_layers == static_cast<uint32_t>(arch.n_layers))
                     && te_dequant_ok;

    // Capability check for GPU-side greedy argmax + finite guard (eliminates 608 KB D2H + CPU scan).
    if (r->gpu_backend_ && ms.output_on_gpu) {
        const char * env_ga = std::getenv("ZWAAN_NATIVE_GPU_ARGMAX");
        if (!env_ga || std::strcmp(env_ga, "0") != 0) {
            std::vector<uint8_t> tmp(ggml_tensor_overhead() * 8 + 1024);
            ggml_init_params gp{tmp.size(), tmp.data(), true};
            if (ggml_context * pctx = ggml_init(gp)) {
                ggml_tensor * lg = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, arch.n_vocab, 1);
                ggml_tensor * am = ggml_argmax(pctx, lg);
                ggml_tensor * sm = ggml_sum_rows(pctx, lg);
                r->gpu_argmax_cap_ = ggml_backend_supports_op(r->gpu_backend_, am) &&
                                     ggml_backend_supports_op(r->gpu_backend_, sm);
                ggml_free(pctx);
            }
        }
    }

    // Configure pinned host staging buffers (CUDA_Host on discrete GPUs; UMA/CPU stay unpinned).
    ggml_backend_buffer_type_t host_buft = zwaan_backend_host_buffer_type(gpu_dev);
    r->pinned_logits_.set_host_buft(host_buft);
    r->pinned_embd_.set_host_buft(host_buft);
    r->pinned_tokens_.set_host_buft(host_buft);
    r->pinned_pos_.set_host_buft(host_buft);
    r->pinned_kv_idxs_.set_host_buft(host_buft);
    r->pinned_out_ids_.set_host_buft(host_buft);
    r->pinned_mask_.set_host_buft(host_buft);
    r->pinned_mask_swa_.set_host_buft(host_buft);
    r->pinned_rs_read_.set_host_buft(host_buft);
    r->pinned_rs_write_.set_host_buft(host_buft);
    r->pinned_ple_rows_.set_host_buft(host_buft);
    r->pinned_qsa_pool_cells_.set_host_buft(host_buft);
    r->pinned_qsa_pool_idxs_.set_host_buft(host_buft);
    r->pinned_qsa_pool_mask_.set_host_buft(host_buft);
    r->pinned_qsa_tail_idxs_.set_host_buft(host_buft);
    r->pinned_qsa_new_idxs_.set_host_buft(host_buft);
    r->pinned_qsa_new_rep_.set_host_buft(host_buft);
    r->pinned_qsa_new_pos_.set_host_buft(host_buft);
    r->pinned_scalars_.set_host_buft(host_buft);

    const size_t ubatch_sz = static_cast<size_t>(r->cfg_.n_ubatch);
    r->pinned_logits_.ensure_bytes(static_cast<size_t>(arch.n_vocab) * sizeof(float));
    if (r->host_embd_cap_) {
        r->pinned_embd_.ensure_bytes(ubatch_sz * static_cast<size_t>(arch.n_embd) * sizeof(float));
    }
    r->pinned_tokens_.ensure_bytes(ubatch_sz * sizeof(int32_t));
    r->pinned_pos_.ensure_bytes(ubatch_sz * sizeof(int32_t));
    r->pinned_kv_idxs_.ensure_bytes(ubatch_sz * sizeof(int64_t));
    r->pinned_out_ids_.ensure_bytes(ubatch_sz * sizeof(int32_t));
    const size_t mask_elem_bytes = r->use_flash_attn_ ? sizeof(uint16_t) : sizeof(float);
    const int32_t max_kv_rows = r->kv_tier_row_capacity();
    r->pinned_mask_.ensure_bytes(ubatch_sz * static_cast<size_t>(max_kv_rows) * mask_elem_bytes);
    if (arch.any_swa_layer) {
        r->pinned_mask_swa_.ensure_bytes(ubatch_sz * static_cast<size_t>(max_kv_rows) * mask_elem_bytes);
    }
    if (r->is_hybrid_) {
        r->pinned_rs_read_.ensure_bytes(static_cast<size_t>(cfg.n_seq_max) * sizeof(int32_t));
        r->pinned_rs_write_.ensure_bytes(static_cast<size_t>(cfg.n_seq_max) * sizeof(int64_t));
        if (arch.ple_ngram.enabled) {
            r->pinned_ple_rows_.ensure_bytes(ubatch_sz * static_cast<size_t>(arch.ple_ngram.n_heads) * sizeof(int32_t));
        }
    }
    r->pinned_scalars_.ensure_bytes(16);
    r->stats_.using_pinned_host = r->pinned_logits_.is_pinned();
    r->stats_.using_gpu_argmax  = r->gpu_argmax_cap_;

    const char * env_rt = std::getenv("ZWAAN_ROUTING_TRACE");
    const char * env_rcap = std::getenv("ZWAAN_ROUTING_RING_CAP");
    const char * env_pt = std::getenv("ZWAAN_PHASE_TIMERS");
    if (env_rcap && env_rcap[0] != '\0') {
        const long parsed = std::strtol(env_rcap, nullptr, 10);
        if (parsed > 0) {
            r->cfg_.routing_ring_capacity = RoutingRingBuffer::clamp_capacity(static_cast<uint32_t>(parsed));
        }
    } else {
        r->cfg_.routing_ring_capacity = RoutingRingBuffer::clamp_capacity(r->cfg_.routing_ring_capacity);
    }
    r->routing_trace_enabled_ = cfg.enable_routing_trace || (env_rt && std::strcmp(env_rt, "1") == 0);
    r->phase_timers_enabled_  = cfg.enable_phase_timers  || (env_pt && std::strcmp(env_pt, "1") == 0);
    if (r->routing_trace_enabled_) {
        r->routing_ring_.reserve(r->cfg_.routing_ring_capacity);
    }

    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (r->gpu_backend_) {
        backends.push_back(r->gpu_backend_);
        bufts.push_back(ggml_backend_get_default_buffer_type(r->gpu_backend_));
    }
    backends.push_back(r->cpu_backend_);
    bufts.push_back(ggml_backend_get_default_buffer_type(r->cpu_backend_));

    // Z6.1 B.2: hardware-aware CPU thread resolution (only probes DDR when caller passes <= 0).
    r->cpu_phys_cores_    = platform::cpu_physical_cores();
    r->cpu_logical_cores_ = platform::cpu_logical_cores();
    const double init_temp_c = platform::cpu_package_temp_c();
    r->stats_.hw_cpu_phys_cores    = r->cpu_phys_cores_;
    r->stats_.hw_cpu_logical_cores = r->cpu_logical_cores_;
    r->stats_.hw_cpu_temp_c        = init_temp_c;
    if (cfg.n_threads <= 0 || cfg.n_threads_batch <= 0) {
        const auto ddr_sweep = probe_ddr_thread_sweep(r->cpu_phys_cores_, r->cpu_logical_cores_);
        double peak_ddr = 0.0;
        for (const auto & [nt, bw] : ddr_sweep) { peak_ddr = std::max(peak_ddr, bw); }
        if (peak_ddr > 0.0) { r->stats_.hw_ddr_bw_gbs = peak_ddr; }
        CpuThreadPolicyInput d_in{cfg.n_threads, r->cpu_phys_cores_, r->cpu_logical_cores_, false, init_temp_c, ddr_sweep};
        CpuThreadPolicyInput b_in{cfg.n_threads_batch, r->cpu_phys_cores_, r->cpu_logical_cores_, true, init_temp_c, ddr_sweep};
        const CpuThreadDecision d_dec = select_cpu_threads(d_in);
        const CpuThreadDecision b_dec = select_cpu_threads(b_in);
        r->cfg_.n_threads       = d_dec.threads;
        r->cfg_.n_threads_batch = b_dec.threads;
        r->auto_threads_decode_ = (cfg.n_threads <= 0);
        r->stats_.hw_ddr_opt_threads   = d_dec.ddr_opt_threads;
        r->stats_.thread_policy_reason = (cfg.n_threads <= 0) ? d_dec.reason : b_dec.reason;
    }
    r->stats_.resolved_n_threads       = r->cfg_.n_threads;
    r->stats_.resolved_n_threads_batch = r->cfg_.n_threads_batch;

    const size_t nodes_per_layer = arch.moe.enabled
        ? static_cast<size_t>((r->is_hybrid_ ? 260 : 160) + arch.moe.n_expert_used * 8)
        : (r->is_hybrid_ ? 240u : (arch.ple_dim > 0 ? 160u : 128u));
    r->graph_nodes_cap_ = std::max<size_t>(4096, static_cast<size_t>(arch.n_layers) * nodes_per_layer + 512);

    // Collect CPU-resident routed MoE expert stats directly from materialized layers.
    for (const auto & lw : model.layers()) {
        for (ggml_tensor * et : {lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps, lw.ffn_gate_up_exps}) {
            if (!et || !et->buffer || !ggml_backend_buffer_is_host(et->buffer)) { continue; }
            const uint64_t nb = static_cast<uint64_t>(ggml_nbytes(et));
            r->cpu_exp_bytes_ += nb;
            r->max_cpu_exp_tensor_bytes_ = std::max(r->max_cpu_exp_tensor_bytes_, nb);
            r->cpu_exp_type_ = et->type;
            const int64_t blk = ggml_blck_size(et->type);
            if (blk > 0) {
                r->cpu_exp_bpp_ = static_cast<double>(ggml_type_size(et->type)) / static_cast<double>(blk);
            }
        }
    }

    const char * env_oo = std::getenv("ZWAAN_SCHED_OP_OFFLOAD");
    if (env_oo && env_oo[0] != '\0') {
        if      (std::strcmp(env_oo, "0") == 0)    { r->cfg_.op_offload_mode = OpOffloadMode::ForceOff; }
        else if (std::strcmp(env_oo, "1") == 0)    { r->cfg_.op_offload_mode = OpOffloadMode::ForceOn; }
        else if (std::strcmp(env_oo, "auto") == 0) { r->cfg_.op_offload_mode = OpOffloadMode::Auto; }
    }
    bool sched_op_offload = true;
    if (r->cfg_.op_offload_mode == OpOffloadMode::ForceOff) {
        sched_op_offload = false;
        r->stats_.last_op_offload_reason = "explicit_off";
    } else if (r->cfg_.op_offload_mode == OpOffloadMode::ForceOn) {
        sched_op_offload = true;
        r->stats_.last_op_offload_reason = "explicit_on";
    } else if (r->gpu_backend_ && r->cpu_exp_bytes_ > 0) {
        r->hw_prof_ = probe_adaptive_hardware(
            gpu_dev, r->gpu_backend_, r->cpu_backend_, r->cpu_exp_type_,
            model.stats().repack_anon_bytes > 0, r->cfg_.n_threads_batch, r->set_n_threads_fn_);
        r->stats_.hw_pcie_h2d_gbs       = r->hw_prof_.pcie_h2d_bps / 1e9;
        r->stats_.hw_ddr_bw_gbs         = r->hw_prof_.ddr_bw_bps / 1e9;
        r->stats_.hw_cpu_moe_gflops     = r->hw_prof_.cpu_moe_gflops;
        r->stats_.hw_gpu_moe_gflops     = r->hw_prof_.gpu_moe_gflops;
        r->stats_.hw_pcie_h2d_rel_iqr   = r->hw_prof_.pcie_h2d_stats.rel_iqr;
        r->stats_.hw_cpu_moe_rel_iqr    = r->hw_prof_.cpu_moe_stats.rel_iqr;
        r->stats_.hw_gpu_moe_rel_iqr    = r->hw_prof_.gpu_moe_stats.rel_iqr;
        r->stats_.hw_probe_ms           = r->hw_prof_.probe_elapsed_ms;
        r->stats_.hw_probe_samples_cpu  = r->hw_prof_.cpu_moe_stats.n_samples;
        sched_op_offload = false; // start in sparse decode-safe mode; prefill switches dynamically if faster
        r->stats_.last_op_offload_reason = "auto_init_cpu";
    } else {
        sched_op_offload = true;
        r->stats_.last_op_offload_reason = "no_cpu_moe_experts";
    }
    r->stats_.last_prefill_op_offload_enabled = sched_op_offload;
    r->stats_.last_prefill_op_offload_reason  = r->stats_.last_op_offload_reason;
    if (!r->recreate_sched(sched_op_offload)) {
        return {ExecStatus::OutOfMemory, "ggml_backend_sched_new failed"};
    }

    const size_t meta_bytes = ggml_tensor_overhead() * r->graph_nodes_cap_
                            + ggml_graph_overhead_custom(r->graph_nodes_cap_, false)
                            + 65536;
    // Extra headroom (256 x 64 B = 16 KiB) gives distinct graph shape buckets distinct first_node_ptr
    // keys in ggml-cuda so incompatible multi-dim memcpy shapes do not collide on cudaGraphExecUpdate (#34).
    r->graph_meta_min_bytes_ = meta_bytes;
    r->graph_meta_buf_.resize(meta_bytes + Qwen2Runner::kGraphBucketSlots * Qwen2Runner::kGraphBucketStride);

    // Pre-reserve compute workspace from worst-case measure graph (n_ubatch tokens, full KV row capacity,
    // and up to min(n_seq_max, n_ubatch) simultaneous output rows so continuous batching does not realloc).
    GraphHandles measure{};
    const int32_t n_measure_out = (r->cfg_.n_seq_max > 1)
        ? std::min<int32_t>(r->cfg_.n_seq_max, r->cfg_.n_ubatch)
        : 1;
    std::vector<int32_t> measure_out;
    measure_out.reserve(static_cast<size_t>(n_measure_out));
    for (int32_t i = 0; i < n_measure_out; ++i) {
        measure_out.push_back(r->cfg_.n_ubatch - n_measure_out + i);
    }
    qsa::QsaKpoolPlan measure_qsa{};
    const qsa::QsaKpoolPlan * measure_qsa_ptr = nullptr;
    if (r->qsa_active_) {
        measure_qsa.kpool = static_cast<uint32_t>(arch.indexer.kpool);
        measure_qsa.n_pool = std::max<uint32_t>(1u, static_cast<uint32_t>(max_kv_rows / arch.indexer.kpool));
        measure_qsa.n_new = std::max<uint32_t>(1u, static_cast<uint32_t>(r->cfg_.n_ubatch / arch.indexer.kpool + r->cfg_.n_seq_max));
        measure_qsa_ptr = &measure_qsa;
    }
    if (!r->build_graph(r->cfg_.n_ubatch, max_kv_rows, measure_out,
                        r->host_embd_cap_, r->gpu_argmax_cap_, measure, 1, measure_qsa_ptr)) {
        return {ExecStatus::InternalError, "failed to construct worst-case measure graph"};
    }
    r->pin_graph_inputs_to_gpu(measure);
    const bool reserved = ggml_backend_sched_reserve(r->sched_, measure.gf);
    ggml_free(measure.gctx);
    if (!reserved) {
        return {ExecStatus::OutOfMemory, "ggml_backend_sched_reserve failed (insufficient compute workspace)"};
    }

    if (r->gpu_backend_) {
        r->stats_.compute_workspace_gpu = ggml_backend_sched_get_buffer_size(r->sched_, r->gpu_backend_);
    }
    r->stats_.compute_workspace_cpu = ggml_backend_sched_get_buffer_size(r->sched_, r->cpu_backend_);
    if (cfg.paged_kv) {
        const auto pst = r->pkv_.stats();
        r->stats_.kv_cache_bytes = pst.gpu_bytes_total + pst.host_bytes_total;
    } else {
        r->stats_.kv_cache_bytes = r->kv_.total_bytes();
    }
    if (r->is_hybrid_) {
        const auto rs = r->recr_.stats();
        r->stats_.recurrent_bytes_total = rs.gpu_bytes_total + rs.host_bytes_total;
        r->stats_.recurrent_bytes_seq   = rs.state_bytes_seq;
    }
    r->stats_.using_flash_attn      = r->use_flash_attn_;
    if (arch.moe.enabled && r->gpu_backend_ &&
        (cfg.moe_policy == MoEPlacementPolicy::GpuStreamLayerMajor || cfg.moe_policy == MoEPlacementPolicy::Mixed)) {
        auto strm = std::make_unique<NativeMoEStreamer>();
        std::string serr;
        if (strm->init(model, gpu_dev, r->gpu_backend_, cfg.vram_reserve_bytes, &serr) != MoEStreamStatus::Ok) {
            return {ExecStatus::InternalError, serr};
        }
        std::vector<MoEStreamLayerPlan> plans(static_cast<size_t>(arch.n_layers));
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            auto & lp = plans[static_cast<size_t>(il)];
            lp.layer_idx = static_cast<int32_t>(il);
            if (strm->is_layer_pinned_on_gpu(static_cast<int32_t>(il))) {
                lp.residence = MoEStreamTier::VramPinned;
            } else if (cfg.moe_host_pin_budget_bytes > 0) {
                lp.residence = MoEStreamTier::HostPinned;
            } else {
                lp.residence = MoEStreamTier::HostMmap;
            }
        }
        MoEStreamConfig scfg{};
        scfg.vram_stage_budget_bytes = cfg.moe_vram_stage_budget_bytes;
        scfg.host_pin_budget_bytes   = cfg.moe_host_pin_budget_bytes;
        scfg.ring_slots              = cfg.moe_ring_slots;
        scfg.async_prefetch          = cfg.moe_async_prefetch;
        scfg.enforce_swap_guard      = cfg.moe_enforce_swap_guard;
        const MoEStreamStatus pst = strm->plan_layers(plans, scfg, &serr);
        if (pst != MoEStreamStatus::Ok) {
            return {pst == MoEStreamStatus::OutOfBudget || pst == MoEStreamStatus::SwapPressure
                        ? ExecStatus::OutOfMemory : ExecStatus::InternalError,
                    serr};
        }
        r->moe_streamer_ = std::move(strm);
    } else if (arch.moe.enabled && r->gpu_backend_ && cfg.moe_policy == MoEPlacementPolicy::CpuExperts) {
        auto strm = std::make_unique<NativeMoEStreamer>();
        std::string serr;
        if (strm->init(model, gpu_dev, r->gpu_backend_, cfg.vram_reserve_bytes, &serr) == MoEStreamStatus::Ok) {
            r->moe_streamer_ = std::move(strm);
        }
    }

    // Z6.2: optional global expert residency cache + split-tier decode executor.
    if (cfg.expert_cache.mode != ExpertCacheMode::Off && arch.moe.enabled && r->gpu_backend_) {
        ExpertCacheConfig ecfg = cfg.expert_cache;
        if (ecfg.vram_reserve_bytes == 0) { ecfg.vram_reserve_bytes = cfg.vram_reserve_bytes; }
        // Reserve measured sustained multi-prompt CUDA Graph + cuBLAS + split-exec scratch overhead
        // (~86 MiB observed init->min drop across 4x256 decode, plus Standard-attn transpose scratch
        // up to n_kv=4096), keeping sustained free VRAM >= vram_reserve_bytes (256 MiB).
        uint64_t extra_ws = (r->cfg_.op_offload_mode == OpOffloadMode::Auto) ? (104ULL << 20) : (96ULL << 20);
        if (!r->use_flash_attn_) {
            const uint64_t std_nkv = static_cast<uint64_t>(std::min<int32_t>(max_kv_rows, 4096));
            extra_ws += std_nkv * static_cast<uint64_t>(std::max<int64_t>(arch.n_embd_v_gqa, 2048)) * 2ULL;
        }
        if (r->cfg_.op_offload_mode == OpOffloadMode::Auto && !r->cur_op_offload_ && r->cpu_exp_bytes_ > 0 && !r->qsa_active_) {
            const uint64_t ws_oo0 = r->stats_.compute_workspace_gpu;
            if (r->recreate_sched(true)) {
                GraphHandles m1{};
                if (r->build_graph(r->cfg_.n_ubatch, max_kv_rows, measure_out, r->host_embd_cap_, r->gpu_argmax_cap_, m1, 1, measure_qsa_ptr)) {
                    r->pin_graph_inputs_to_gpu(m1);
                    if (ggml_backend_sched_reserve(r->sched_, m1.gf)) {
                        const uint64_t ws_oo1 = ggml_backend_sched_get_buffer_size(r->sched_, r->gpu_backend_);
                        if (ws_oo1 > ws_oo0) { extra_ws += (ws_oo1 - ws_oo0); }
                    }
                    ggml_free(m1.gctx);
                }
                if (!r->recreate_sched(false)) {
                    return {ExecStatus::OutOfMemory, "failed restoring oo=0 sched after measuring oo=1 delta"};
                }
                GraphHandles m0{};
                if (r->build_graph(r->cfg_.n_ubatch, max_kv_rows, measure_out, r->host_embd_cap_, r->gpu_argmax_cap_, m0, 1, measure_qsa_ptr)) {
                    r->pin_graph_inputs_to_gpu(m0);
                    (void) ggml_backend_sched_reserve(r->sched_, m0.gf);
                    ggml_free(m0.gctx);
                }
            }
        }
        ecfg.extra_ws_reserved_bytes = std::max(ecfg.extra_ws_reserved_bytes, extra_ws);
        auto ec = std::make_unique<ExpertCache>();
        std::string ec_err;
        const bool ec_ok = ec->init(model, gpu_dev, r->gpu_backend_, ecfg, &ec_err);
        if (!ec_ok) {
            return {ExecStatus::InvalidArgument, ec_err.empty() ? "expert cache init failed" : ec_err};
        }
        r->expert_cache_ = std::move(ec);
        if (r->expert_cache_->active()) {
            auto se = std::make_unique<MoESplitDecodeExecutor>();
            se->set_time_phases(r->phase_timers_enabled_);
            std::string se_err;
            if (se->init(model, *r->expert_cache_, gpu_dev, r->gpu_backend_, r->cpu_backend_,
                         r->use_flash_attn_, ecfg.overlap_cpu_gpu, &se_err)) {
                r->split_exec_ = std::move(se);
            } else {
                // Unsupported arch for split executor -> cleanly release cache arena so zero VRAM is wasted.
                r->expert_cache_->destroy();
            }
        }
    }
    r->samplers_.resize(static_cast<size_t>(cfg.n_seq_max));
    for (int32_t s = 0; s < cfg.n_seq_max; ++s) {
        r->samplers_[static_cast<size_t>(s)].reset(42u, static_cast<uint64_t>(s) + 1u);
    }

    out_runner = std::move(r);
    return {ExecStatus::Ok, {}};
}

NativeMemoryEstimate Qwen2Runner::memory_estimate() const {
    if (!model_) { return {}; }
    auto est = estimate_native_memory(
        *model_, cfg_.n_ctx, cfg_.n_seq_max, cfg_.kv_type_k, cfg_.kv_type_v,
        cfg_.moe_vram_stage_budget_bytes, cfg_.moe_host_pin_budget_bytes,
        cfg_.recurrent_max_checkpoint_bytes, cfg_.enable_recurrent_tx_backups,
        cfg_.vram_reserve_bytes, kv_tier_row_capacity());
    est.compute_workspace_gpu = stats_.compute_workspace_gpu;
    est.compute_workspace_cpu = stats_.compute_workspace_cpu;
    est.kv_cache_bytes = stats_.kv_cache_bytes > 0 ? stats_.kv_cache_bytes : est.kv_cache_bytes;
    return est;
}

} // namespace zwaan::native
