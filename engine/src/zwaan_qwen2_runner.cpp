// Zwaan Native Qwen2 Dense Graph Execution Runtime (G3.4 / G3.5 / G3.7 / G3.8 / G3.10 / G3-P).
// Zero llama.cpp dependencies (uses libggml compute substrate + Zwaan G2/G3 native components).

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

inline const char * getenv_zwaan_or_argus(const char * zwaan_key, const char * argus_key) {
    if (const char * v = std::getenv(zwaan_key); v && v[0] != '\0') { return v; }
    return std::getenv(argus_key);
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
    pinned_scalars_.release();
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
}

bool Qwen2Runner::can_use_host_embd(bool need_eval_cb) const {
    // Keep ggml_get_rows inside graph when node_observer_ is active so "inp_embd" fires as an observed node.
    return host_embd_cap_ && !need_eval_cb;
}

bool Qwen2Runner::dequant_tokens_to_host(const int32_t * tokens, int32_t n_tokens, float * dst) const {
    const ggml_tensor * te = model_->tok_embd();
    if (!te || !te->data || !dst) { return false; }
    const int64_t n_embd = model_->arch().n_embd;
    const size_t  row_nb = te->nb[1];
    const uint8_t * base = static_cast<const uint8_t *>(te->data);

    if (te->type == GGML_TYPE_F32) {
        const size_t row_bytes = static_cast<size_t>(n_embd) * sizeof(float);
        const float sc = model_->arch().embd_scale;
        for (int32_t i = 0; i < n_tokens; ++i) {
            float * row = dst + static_cast<size_t>(i) * n_embd;
            std::memcpy(row, base + static_cast<size_t>(tokens[i]) * row_nb, row_bytes);
            if (sc != 1.0f) {
                for (int64_t j = 0; j < n_embd; ++j) { row[j] *= sc; }
            }
        }
        return true;
    }

    const ggml_type_traits * traits = ggml_get_type_traits(te->type);
    if (!traits || !traits->to_float) { return false; }
    for (int32_t i = 0; i < n_tokens; ++i) {
        float * row = dst + static_cast<size_t>(i) * n_embd;
        traits->to_float(base + static_cast<size_t>(tokens[i]) * row_nb, row, n_embd);
        if (model_->arch().embd_scale != 1.0f) {
            const float sc = model_->arch().embd_scale;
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
        auto probe_hd = [&](int64_t hd_k, int64_t hd_v) -> bool {
            std::vector<uint8_t> tmp(ggml_tensor_overhead() * 16 + 2048);
            ggml_init_params gp{tmp.size(), tmp.data(), true};
            ggml_context * pctx = ggml_init(gp);
            if (!pctx) { return false; }
            ggml_tensor * q = ggml_new_tensor_4d(pctx, GGML_TYPE_F32, hd_k, 1, arch.n_head, 1);
            ggml_tensor * k = ggml_new_tensor_4d(pctx, cfg_.kv_type_k, hd_k, 256, arch.n_head_kv, 1);
            ggml_tensor * v = ggml_new_tensor_4d(pctx, cfg_.kv_type_v, hd_v, 256, arch.n_head_kv, 1);
            ggml_tensor * m = ggml_new_tensor_4d(pctx, GGML_TYPE_F16, 256, 1, 1, 1);
            ggml_tensor * fa = ggml_flash_attn_ext(
                pctx, q, k, v, m, 1.0f / std::sqrt(static_cast<float>(hd_k)), 0.0f, 0.0f);
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            const bool ok = ggml_backend_supports_op(be, fa);
            ggml_free(pctx);
            return ok;
        };
        if (!probe_hd(arch.head_dim_k, arch.head_dim_v)) { return false; }
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            const int64_t hk = arch.head_dim_k_at(il);
            const int64_t hv = arch.head_dim_v_at(il);
            if ((hk != arch.head_dim_k || hv != arch.head_dim_v) && !probe_hd(hk, hv)) {
                return false;
            }
        }
        return true;
    };

    ggml_backend_t attn_be = (gpu_backend_ && cfg_.kv_offload) ? gpu_backend_ : cpu_backend_;
    const bool fa_supported = backend_supports_fa(attn_be);

    if (cfg_.attn_dispatch == AttentionDispatch::FlashAttn) {
        if (!fa_supported) {
            err_out = "FlashAttention requested but unsupported by target backend for head_dim=" +
                      std::to_string(arch.head_dim_k) + " / KV types (" +
                      ggml_type_name(cfg_.kv_type_k) + "/" + ggml_type_name(cfg_.kv_type_v) + ")";
            return false;
        }
        use_flash_attn_ = true;
        return true;
    }
    if (cfg_.attn_dispatch == AttentionDispatch::Standard) {
        if (kv_quantized && ggml_is_quantized(cfg_.kv_type_v)) {
            err_out = "Standard attention unsupported with quantized V KV cache (" +
                      std::string(ggml_type_name(cfg_.kv_type_v)) + "); enable FlashAttention";
            return false;
        }
        use_flash_attn_ = false;
        return true;
    }

    if (fa_supported) {
        use_flash_attn_ = true;
        return true;
    }
    if (kv_quantized && ggml_is_quantized(cfg_.kv_type_v)) {
        err_out = "No supported attention path for quantized V KV cache on target backend";
        return false;
    }
    use_flash_attn_ = false;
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
    std::string kv_err;
    if (cfg.paged_kv) {
        if (arch.has_hetero_kv) {
            return {ExecStatus::Unsupported,
                    "paged KV cache does not yet support heterogeneous per-layer KV / shared_kv_layers (use contiguous KV)"};
        }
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
        pcfg.head_dim_k          = arch.head_dim_k;
        pcfg.head_dim_v          = arch.head_dim_v;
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
            const char * env_rd = getenv_zwaan_or_argus("ZWAAN_KV_ROT_DISABLE", "ARGUS_KV_ROT_DISABLE");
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
                     && (arch.ple_dim == 0)
                     && !ms.tok_embd_on_gpu
                     && ms.output_on_gpu
                     && (ms.offloaded_layers == static_cast<uint32_t>(arch.n_layers))
                     && te_dequant_ok;

    // Capability check for GPU-side greedy argmax + finite guard (eliminates 608 KB D2H + CPU scan).
    if (r->gpu_backend_ && ms.output_on_gpu) {
        const char * env_ga = getenv_zwaan_or_argus("ZWAAN_NATIVE_GPU_ARGMAX", "ARGUS_NATIVE_GPU_ARGMAX");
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

    // Configure pinned host staging buffers (CUDA_Host when GPU active; pageable fallback on CPU).
    ggml_backend_buffer_type_t host_buft = gpu_dev ? ggml_backend_dev_host_buffer_type(gpu_dev) : nullptr;
    r->pinned_logits_.set_host_buft(host_buft);
    r->pinned_embd_.set_host_buft(host_buft);
    r->pinned_tokens_.set_host_buft(host_buft);
    r->pinned_pos_.set_host_buft(host_buft);
    r->pinned_kv_idxs_.set_host_buft(host_buft);
    r->pinned_out_ids_.set_host_buft(host_buft);
    r->pinned_mask_.set_host_buft(host_buft);
    r->pinned_mask_swa_.set_host_buft(host_buft);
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
    r->pinned_scalars_.ensure_bytes(16);
    r->stats_.using_pinned_host = r->pinned_logits_.is_pinned();
    r->stats_.using_gpu_argmax  = r->gpu_argmax_cap_;

    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (r->gpu_backend_) {
        backends.push_back(r->gpu_backend_);
        bufts.push_back(ggml_backend_get_default_buffer_type(r->gpu_backend_));
    }
    backends.push_back(r->cpu_backend_);
    bufts.push_back(ggml_backend_get_default_buffer_type(r->cpu_backend_));

    const size_t nodes_per_layer = arch.moe.enabled
        ? static_cast<size_t>(160 + arch.moe.n_expert_used * 8)
        : (arch.ple_dim > 0 ? 160u : 128u);
    const size_t graph_nodes_cap = std::max<size_t>(4096, static_cast<size_t>(arch.n_layers) * nodes_per_layer + 512);
    r->sched_ = ggml_backend_sched_new(
        backends.data(), bufts.data(), static_cast<int>(backends.size()),
        graph_nodes_cap, /*parallel=*/false, /*op_offload=*/true);
    if (!r->sched_) {
        return {ExecStatus::OutOfMemory, "ggml_backend_sched_new failed"};
    }

    const size_t meta_bytes = ggml_tensor_overhead() * graph_nodes_cap
                            + ggml_graph_overhead_custom(graph_nodes_cap, false)
                            + 65536;
    r->graph_meta_buf_.resize(meta_bytes);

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
    if (!r->build_graph(r->cfg_.n_ubatch, max_kv_rows, measure_out,
                        r->host_embd_cap_, r->gpu_argmax_cap_, measure)) {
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
        if (arch.has_hetero_kv) {
            return {ExecStatus::Unsupported,
                    "paged KV cache does not yet support heterogeneous per-layer KV / shared_kv_layers (use contiguous KV)"};
        }
        const auto pst = r->pkv_.stats();
        r->stats_.kv_cache_bytes = pst.gpu_bytes_total + pst.host_bytes_total;
    } else {
        r->stats_.kv_cache_bytes = r->kv_.total_bytes();
    }
    r->stats_.using_flash_attn      = r->use_flash_attn_;
    r->samplers_.resize(static_cast<size_t>(cfg.n_seq_max));
    for (int32_t s = 0; s < cfg.n_seq_max; ++s) {
        r->samplers_[static_cast<size_t>(s)].reset(42u, static_cast<uint64_t>(s) + 1u);
    }

    out_runner = std::move(r);
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::eval_ubatch(
        const int32_t *              tokens,
        const int32_t *              positions,
        const int32_t *              seq_ids,
        int32_t                      n_tokens,
        const std::vector<int32_t> & out_ids) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated; destroy and recreate"};
    }
    const auto & arch = model_->arch();
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] < 0 || tokens[i] >= arch.n_vocab) {
            return {ExecStatus::InvalidArgument,
                    "token ID out of vocab range: " + std::to_string(tokens[i])};
        }
    }

    BatchKvPlan    plan{};
    PagedBatchPlan pplan{};
    std::vector<int32_t> zero_sids;
    const int32_t * eff_seq_ids = seq_ids;
    if (cfg_.paged_kv) {
        if (!eff_seq_ids) {
            zero_sids.assign(static_cast<size_t>(n_tokens), 0);
            eff_seq_ids = zero_sids.data();
        }
        const PagedKvStatus pst = pkv_.prepare_batch_write(
            tokens, eff_seq_ids, positions, static_cast<size_t>(n_tokens), pkv_.default_exec_tier(), pplan);
        if (pst != PagedKvStatus::Ok) {
            ExecStatus st = ExecStatus::InvalidArgument;
            if (pst == PagedKvStatus::OutOfMemory) { st = ExecStatus::OutOfMemory; }
            else if (pst == PagedKvStatus::ContextOverflow) { st = ExecStatus::ContextOverflow; }
            else if (pst == PagedKvStatus::Unsupported) { st = ExecStatus::Unsupported; }
            else if (pst == PagedKvStatus::TransferFailed || pst == PagedKvStatus::TransferIncomplete) { st = ExecStatus::InternalError; }
            return {st, pplan.error.empty() ? paged_kv_status_name(pst) : pplan.error};
        }
    } else {
        if (!kv_.prepare_batch_write(seq_ids, positions, static_cast<size_t>(n_tokens), plan)) {
            ExecStatus st = ExecStatus::InvalidArgument;
            if (plan.overflow) {
                st = (plan.error.find("KV pool capacity exhausted") != std::string::npos)
                    ? ExecStatus::OutOfMemory
                    : ExecStatus::ContextOverflow;
            }
            return {st, plan.error};
        }
    }

    bool plan_settled = false;
    auto abort_active_plan = [&]() {
        if (plan_settled) { return; }
        plan_settled = true;
        if (cfg_.paged_kv) { pkv_.abort_batch_write(pplan); }
        else               { kv_.abort_batch_write(plan); }
    };
    auto release_pins_only = [&]() {
        plan_settled = true;
        if (cfg_.paged_kv) { pkv_.release_exec_pins(pplan); }
    };
    // RAII guard ensures exec_pins and staged sequence edits roll back if any allocation throws.
    struct PlanGuard {
        bool & settled;
        const std::function<void()> on_abort;
        ~PlanGuard() { if (!settled) { on_abort(); } }
    } plan_guard{plan_settled, abort_active_plan};
    const bool plan_is_overwrite = cfg_.paged_kv ? pplan.is_overwrite : plan.is_overwrite;
    const auto & plan_seq_ids    = cfg_.paged_kv ? pplan.seq_ids      : plan.seq_ids;
    const auto & plan_positions  = cfg_.paged_kv ? pplan.positions    : plan.positions;
    const auto & plan_kv_idxs    = cfg_.paged_kv ? pplan.kv_idxs      : plan.kv_idxs;

    const auto t_cancel_check = std::chrono::steady_clock::now();
    if (check_aborted()) {
        // Nothing has been written to KV prior to graph launch, so rollback is safe even on overwrite.
        abort_active_plan();
        stats_.last_cancel_us = elapsed_us(t_cancel_check, std::chrono::steady_clock::now());
        return {ExecStatus::Cancelled, "execution cancelled before launch"};
    }

    set_cpu_threads(n_tokens > 1 ? cfg_.n_threads_batch : cfg_.n_threads);
    eval_aborted_.store(false, std::memory_order_release);

    const bool use_gpu_fa = (pplan.exec_tier == KvTier::Gpu) && use_flash_attn_;
    const int32_t n_kv = cfg_.paged_kv
        ? (use_gpu_fa ? std::min(pkv_.tier_slot_capacity(pplan.exec_tier), ((pplan.active_kv_pad + 255) / 256) * 256)
                      : pplan.active_kv_pad)
        : plan.active_kv_pad;

    const bool need_eval_cb = static_cast<bool>(node_observer_) || (abort_cb_ != nullptr);
    if (need_eval_cb != last_eval_cb_) {
        ggml_backend_sched_set_eval_callback(
            sched_,
            need_eval_cb ? &Qwen2Runner::ggml_eval_observe_trampoline : nullptr,
            need_eval_cb ? this : nullptr);
        last_eval_cb_ = need_eval_cb;
    }

    const bool use_host_embd  = can_use_host_embd(need_eval_cb);
    const bool use_gpu_argmax = gpu_argmax_cap_ && (out_ids.size() == 1) && !need_eval_cb;
    const bool can_cache_decode = (n_tokens == 1 && out_ids.size() == 1 && !need_eval_cb);
    const bool reusing_cached = can_cache_decode && cached_decode_.valid &&
                                cached_decode_.n_tokens == 1 &&
                                cached_decode_.n_kv == n_kv &&
                                cached_decode_.host_embd == use_host_embd &&
                                cached_decode_.gpu_argmax == use_gpu_argmax;

    GraphHandles local_gh{};
    GraphHandles * gh_ptr = nullptr;

    if (reusing_cached) {
        gh_ptr = &cached_decode_;
        logits_host_valid_  = false;
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        stats_.graph_reuses++;
        stats_.last_graph_build_us = 0;
        stats_.last_graph_alloc_us = 0;
    } else {
        release_last_temp_graph();
        invalidate_cached_graph();
        const auto t_build0 = std::chrono::steady_clock::now();
        GraphHandles & target = can_cache_decode ? cached_decode_ : local_gh;
        if (!build_graph(n_tokens, n_kv, out_ids, use_host_embd, use_gpu_argmax, target)) {
            abort_active_plan();
            return {ExecStatus::InternalError, "failed to build Qwen2 compute graph"};
        }
        const auto t_build1 = std::chrono::steady_clock::now();
        stats_.graph_builds++;
        stats_.last_graph_build_us = elapsed_us(t_build0, t_build1);

        const auto t_alloc0 = std::chrono::steady_clock::now();
        ggml_backend_sched_reset(sched_);
        pin_graph_inputs_to_gpu(target);
        const bool alloc_ok = ggml_backend_sched_alloc_graph(sched_, target.gf);
        const auto t_alloc1 = std::chrono::steady_clock::now();
        stats_.graph_allocs++;
        stats_.last_graph_alloc_us = elapsed_us(t_alloc0, t_alloc1);
        stats_.last_sched_splits = ggml_backend_sched_get_n_splits(sched_);

        if (!alloc_ok) {
            if (can_cache_decode) { invalidate_cached_graph(); }
            else { ggml_free(local_gh.gctx); }
            abort_active_plan();
            return {ExecStatus::OutOfMemory, "ggml_backend_sched_alloc_graph failed"};
        }
        gh_ptr = &target;
    }
    GraphHandles & gh = *gh_ptr;
    auto release_temp_graph_now = [&]() {
        if (!can_cache_decode && local_gh.gctx) {
            ggml_free(local_gh.gctx);
            local_gh.gctx = nullptr;
        }
    };

    // Helper: non-blocking async H2D from pinned host memory when tensor is on GPU (zero extra syncs!).
    auto set_input_pinned = [&](ggml_tensor * t, const void * pinned_src, size_t offset, size_t nbytes) {
        if (!t || nbytes == 0) { return; }
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched_, t);
        if (be && be == gpu_backend_ && pinned_logits_.is_pinned()) {
            ggml_backend_tensor_set_async(be, t, pinned_src, offset, nbytes);
        } else {
            ggml_backend_tensor_set(t, pinned_src, offset, nbytes);
        }
    };

    // 1. Upload token embeddings (host-dequantized single GPU split) OR token IDs
    if (gh.host_embd) {
        const size_t embd_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(arch.n_embd) * sizeof(float);
        pinned_embd_.ensure_bytes(embd_bytes);
        float * embd_dst = pinned_embd_.as<float>();
        if (!dequant_tokens_to_host(tokens, n_tokens, embd_dst)) {
            release_temp_graph_now();
            abort_active_plan();
            return {ExecStatus::InternalError, "host token embedding dequantization failed"};
        }
        set_input_pinned(gh.inp_embd, embd_dst, 0, embd_bytes);
    } else {
        const size_t tok_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
        pinned_tokens_.ensure_bytes(tok_bytes);
        std::memcpy(pinned_tokens_.data(), tokens, tok_bytes);
        set_input_pinned(gh.inp_tokens, pinned_tokens_.data(), 0, tok_bytes);
    }

    // 2. Upload positions and KV write indices (I64) from persistent pinned buffers
    const size_t pos_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
    const size_t idx_bytes = static_cast<size_t>(n_tokens) * sizeof(int64_t);
    pinned_pos_.ensure_bytes(pos_bytes);
    pinned_kv_idxs_.ensure_bytes(idx_bytes);
    std::memcpy(pinned_pos_.data(), plan_positions.data(), pos_bytes);
    std::memcpy(pinned_kv_idxs_.data(), plan_kv_idxs.data(), idx_bytes);
    set_input_pinned(gh.inp_pos, pinned_pos_.data(), 0, pos_bytes);
    set_input_pinned(gh.inp_kv_idxs, pinned_kv_idxs_.data(), 0, idx_bytes);

    if (gh.inp_out_id) {
        const size_t oid_bytes = out_ids.size() * sizeof(int32_t);
        pinned_out_ids_.ensure_bytes(oid_bytes);
        std::memcpy(pinned_out_ids_.data(), out_ids.data(), oid_bytes);
        set_input_pinned(gh.inp_out_id, pinned_out_ids_.data(), 0, oid_bytes);
    }

    // 3. Upload unpadded causal (+ optional sliding-window) masks (contiguous single-seq fast path,
    //    coalesced paged block-slot interval fill, and per-(seq_id, pos) multi-seq isolation).
    const size_t mask_elems = static_cast<size_t>(n_kv) * static_cast<size_t>(n_tokens);
    const bool single_seq_fast = !cfg_.paged_kv && kv_.is_contiguous_single_seq();
    auto fill_paged_mask_rows = [&](auto * mptr, auto ninf_val, int64_t swa_window) {
        using ElemT = std::remove_pointer_t<decltype(mptr)>;
        const uint32_t bs = pkv_.block_size();
        const size_t n_seq_cap = static_cast<size_t>(std::max<int32_t>(1, cfg_.n_seq_max));
        if (pkv_slot_cache_.size() != n_seq_cap) {
            pkv_slot_cache_.assign(n_seq_cap, {});
            pkv_slot_cached_.assign(n_seq_cap, 0u);
        } else {
            std::fill(pkv_slot_cached_.begin(), pkv_slot_cached_.end(), 0u);
        }
        for (int32_t i = 0; i < n_tokens; ++i) {
            ElemT * row = mptr + static_cast<size_t>(i) * static_cast<size_t>(n_kv);
            std::fill_n(row, static_cast<size_t>(n_kv), ninf_val);
            const int32_t s_i = plan_seq_ids[static_cast<size_t>(i)];
            const int32_t p_i = plan_positions[static_cast<size_t>(i)];
            if (s_i < 0 || static_cast<size_t>(s_i) >= n_seq_cap || p_i < 0) { continue; }
            const int32_t p_min = (swa_window > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_window) + 1) : 0;
            auto & slots = pkv_slot_cache_[static_cast<size_t>(s_i)];
            if (!pkv_slot_cached_[static_cast<size_t>(s_i)]) {
                pkv_.seq_block_slots(s_i, slots);
                pkv_slot_cached_[static_cast<size_t>(s_i)] = 1u;
            }
            const size_t min_lb = static_cast<size_t>(p_min) / bs;
            const size_t max_lb = static_cast<size_t>(p_i) / bs;
            int32_t run_start = -1, run_end = -1;
            for (size_t lb = min_lb; lb <= max_lb && lb < slots.size(); ++lb) {
                const uint32_t slot = slots[lb];
                if (slot == std::numeric_limits<uint32_t>::max()) { continue; }
                const int32_t b_start = static_cast<int32_t>(lb * bs);
                const int32_t off_lo  = std::max<int32_t>(0, p_min - b_start);
                const int32_t off_hi  = std::min<int32_t>(static_cast<int32_t>(bs), p_i - b_start + 1);
                const int32_t base    = static_cast<int32_t>(slot * bs) + off_lo;
                const int32_t end     = std::min<int32_t>(static_cast<int32_t>(slot * bs) + off_hi, n_kv);
                if (base >= end) { continue; }
                if (run_start < 0) { run_start = base; run_end = end; }
                else if (base == run_end) { run_end = end; }
                else {
                    std::memset(row + run_start, 0, static_cast<size_t>(run_end - run_start) * sizeof(ElemT));
                    run_start = base; run_end = end;
                }
            }
            if (run_start >= 0 && run_start < run_end) {
                std::memset(row + run_start, 0, static_cast<size_t>(run_end - run_start) * sizeof(ElemT));
            }
        }
    };
    auto fill_contig_mask_rows = [&](auto * mptr, auto zero_val, auto ninf_val, int64_t swa_window) {
        using ElemT = std::remove_pointer_t<decltype(mptr)>;
        for (int32_t i = 0; i < n_tokens; ++i) {
            ElemT * row = mptr + static_cast<size_t>(i) * static_cast<size_t>(n_kv);
            const int32_t p_i = plan_positions[static_cast<size_t>(i)];
            const int32_t p_min = (swa_window > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_window) + 1) : 0;
            if (single_seq_fast) {
                const int32_t lo = std::min<int32_t>(std::max<int32_t>(0, p_min), n_kv);
                const int32_t hi = std::min<int32_t>(std::max<int32_t>(lo, p_i + 1), n_kv);
                if (lo > 0) { std::fill_n(row, static_cast<size_t>(lo), ninf_val); }
                if (hi > lo) { std::memset(row + lo, 0, static_cast<size_t>(hi - lo) * sizeof(ElemT)); }
                if (hi < n_kv) { std::fill_n(row + hi, static_cast<size_t>(n_kv - hi), ninf_val); }
            } else {
                const int32_t s_i = plan_seq_ids[static_cast<size_t>(i)];
                for (int32_t c = 0; c < n_kv; ++c) {
                    const int32_t cs = kv_.cell_seq_id(c);
                    const int32_t cp = kv_.cell_pos(c);
                    row[c] = (cs == s_i && cp >= p_min && cp <= p_i) ? zero_val : ninf_val;
                }
            }
        }
    };
    auto upload_mask = [&](ggml_tensor * target, PinnedHostBuf & buf, int64_t swa_window, bool allow_delta) {
        if (!target) { return; }
        if (use_flash_attn_) {
            const uint16_t h_zero = f32_to_f16_mask(0.0f);
            const uint16_t h_ninf = f32_to_f16_mask(-INFINITY);
            buf.ensure_bytes(mask_elems * sizeof(uint16_t));
            uint16_t * mptr = buf.as<uint16_t>();
            if (allow_delta && single_seq_fast && reusing_cached && n_tokens == 1 &&
                cached_mask_nkv_ == n_kv && plan_positions[0] == cached_mask_pos_ + 1 &&
                plan_positions[0] >= 0 && plan_positions[0] < n_kv) {
                mptr[plan_positions[0]] = h_zero;
                cached_mask_pos_ = plan_positions[0];
            } else {
                if (cfg_.paged_kv) { fill_paged_mask_rows(mptr, h_ninf, swa_window); }
                else { fill_contig_mask_rows(mptr, h_zero, h_ninf, swa_window); }
                if (allow_delta) {
                    if (single_seq_fast && can_cache_decode && n_tokens == 1) {
                        cached_mask_pos_ = plan_positions[0]; cached_mask_nkv_ = n_kv;
                    } else { cached_mask_pos_ = -2; cached_mask_nkv_ = 0; }
                }
            }
            set_input_pinned(target, mptr, 0, mask_elems * sizeof(uint16_t));
        } else {
            buf.ensure_bytes(mask_elems * sizeof(float));
            float * mptr = buf.as<float>();
            if (cfg_.paged_kv) { fill_paged_mask_rows(mptr, -INFINITY, swa_window); }
            else { fill_contig_mask_rows(mptr, 0.0f, -INFINITY, swa_window); }
            if (allow_delta) { cached_mask_pos_ = -2; cached_mask_nkv_ = 0; }
            set_input_pinned(target, mptr, 0, mask_elems * sizeof(float));
        }
    };
    upload_mask(gh.inp_mask,     pinned_mask_,     0,                   true);
    upload_mask(gh.inp_mask_swa, pinned_mask_swa_, arch.sliding_window, false);

    // 4. Launch compute graph + queue async pinned output D2H BEFORE single synchronize!
    // On GPU greedy path (gh.gpu_argmax), transfer ONLY 8 bytes (argmax int32 + finite-guard float)
    // and keep gh.logits resident on GPU for lazy on-demand full logits_data() reads!
    const auto t_comp0 = std::chrono::steady_clock::now();
    const enum ggml_status st = ggml_backend_sched_graph_compute_async(sched_, gh.gf);

    bool async_scalar_queued = false;
    bool async_logits_queued = false;
    size_t logits_bytes = 0;
    if (st == GGML_STATUS_SUCCESS && gh.logits && gh.n_outputs > 0) {
        if (gh.gpu_argmax && gh.argmax && gh.logits_sum) {
            ggml_backend_t be_am = ggml_backend_sched_get_tensor_backend(sched_, gh.argmax);
            ggml_backend_t be_sm = ggml_backend_sched_get_tensor_backend(sched_, gh.logits_sum);
            if (be_am && be_sm) {
                ggml_backend_tensor_get_async(be_am, gh.argmax, pinned_scalars_.data(), 0, sizeof(int32_t));
                ggml_backend_tensor_get_async(be_sm, gh.logits_sum, pinned_scalars_.data() + 4, 0, sizeof(float));
                async_scalar_queued = true;
            }
        } else {
            logits_bytes = static_cast<size_t>(gh.n_outputs) * static_cast<size_t>(arch.n_vocab) * sizeof(float);
            pinned_logits_.ensure_bytes(logits_bytes);
            ggml_backend_t logits_be = ggml_backend_sched_get_tensor_backend(sched_, gh.logits);
            if (logits_be) {
                ggml_backend_tensor_get_async(logits_be, gh.logits, pinned_logits_.data(), 0, logits_bytes);
                async_logits_queued = true;
            }
        }
    }

    ggml_backend_sched_synchronize(sched_);
    stats_.sync_calls++;
    stats_.last_n_outputs = static_cast<uint32_t>(gh.n_outputs);
    const auto t_comp1 = std::chrono::steady_clock::now();
    stats_.last_compute_us = elapsed_us(t_comp0, t_comp1);

    const bool aborted = (st == GGML_STATUS_ABORTED) || eval_aborted_.load(std::memory_order_acquire) || check_aborted();
    if (aborted || st != GGML_STATUS_SUCCESS) {
        release_temp_graph_now();
        if (can_cache_decode) { invalidate_cached_graph(); }
        logits_generation_++;
        n_outputs_ = 0;
        output_seq_ids_.clear();
        if (plan_is_overwrite) {
            release_pins_only();
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {aborted ? ExecStatus::Cancelled : ExecStatus::InternalError,
                    "execution aborted/failed during KV overwrite; context invalidated for safety"};
        }
        abort_active_plan();
        if (aborted) {
            stats_.last_cancel_us = elapsed_us(t_comp0, std::chrono::steady_clock::now());
            return {ExecStatus::Cancelled, "execution cancelled and KV watermark rolled back cleanly"};
        }
        return {ExecStatus::InternalError, "ggml_backend_sched_graph_compute_async failed with status " +
                                           std::to_string(static_cast<int>(st))};
    }

    if (gh.logits && gh.n_outputs > 0) {
        if (async_scalar_queued) {
            std::memcpy(&gpu_argmax_token_, pinned_scalars_.data(), sizeof(int32_t));
            std::memcpy(&gpu_logits_sum_, pinned_scalars_.data() + 4, sizeof(float));
            gpu_argmax_ready_   = true;
            last_logits_tensor_ = gh.logits;
            logits_host_valid_  = false;
            stats_.last_logits_d2h_us = 0;
            // Keep temp graph metadata alive so lazy logits_data() stays valid until next eval/reset!
            if (!can_cache_decode) {
                last_temp_gh_ = local_gh;
                local_gh.gctx = nullptr;
            }
        } else if (async_logits_queued) {
            gpu_argmax_ready_   = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_  = true;
            stats_.last_logits_d2h_us = 0;
            release_temp_graph_now();
        } else {
            const auto t_d2h0 = std::chrono::steady_clock::now();
            logits_bytes = static_cast<size_t>(gh.n_outputs) * static_cast<size_t>(arch.n_vocab) * sizeof(float);
            pinned_logits_.ensure_bytes(logits_bytes);
            ggml_backend_tensor_get(gh.logits, pinned_logits_.data(), 0, logits_bytes);
            stats_.last_logits_d2h_us = elapsed_us(t_d2h0, std::chrono::steady_clock::now());
            gpu_argmax_ready_   = false;
            last_logits_tensor_ = nullptr;
            logits_host_valid_  = true;
            release_temp_graph_now();
        }
        n_outputs_ = gh.n_outputs;
        output_seq_ids_.clear();
        output_seq_ids_.reserve(out_ids.size());
        for (int32_t oid : out_ids) {
            output_seq_ids_.push_back(plan_seq_ids[static_cast<size_t>(oid)]);
        }
    } else {
        gpu_argmax_ready_   = false;
        last_logits_tensor_ = nullptr;
        logits_host_valid_  = false;
        n_outputs_ = 0;
        output_seq_ids_.clear();
        release_temp_graph_now();
    }

    if (cfg_.paged_kv) {
        pkv_.commit_batch_write(pplan);
        pkv_.release_exec_pins(pplan);
    } else {
        kv_.commit_batch_write(plan);
    }
    plan_settled = true;
    logits_generation_++;
    return {ExecStatus::Ok, {}};
}

} // namespace zwaan::native
