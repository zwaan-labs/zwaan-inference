// Zwaan Native Qwen2 / Hybrid Runner — Context Creation & Memory Estimate.
// Split out of zwaan_qwen2_runner.cpp to keep translation units cohesive and <850 lines.

#include "zwaan_gguf_digest.h"
#include "zwaan_hybrid_dispatch.h"
#include "zwaan_kv_policy.h"
#include "zwaan_paged_kv_caps.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_repack_loader.h"
// [Z10F-W4-DENSE-BEGIN]
#include "zwaan_w4_dense.h"
// [Z10F-W4-DENSE-END]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace zwaan::native {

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

    const zwaan_internal_policy_v1_t pol = zwaan_effective_policy();
    if (pol.mixed_kv_dtype_mode == ZWAAN_POLICY_TRISTATE_OFF) { r->cfg_.enable_mixed_kv_dtype = false; }
    else if (pol.mixed_kv_dtype_mode == ZWAAN_POLICY_TRISTATE_ON) { r->cfg_.enable_mixed_kv_dtype = true; }
    if (pol.pin_p_cores_mode == ZWAAN_POLICY_TRISTATE_OFF) { r->cfg_.pin_decode_p_cores = false; }
    else if (pol.pin_p_cores_mode == ZWAAN_POLICY_TRISTATE_ON) { r->cfg_.pin_decode_p_cores = true; }

    const auto & arch = model.arch();
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_custom_arch(arch.kind)) {
        r->is_z10f_w4_ = true;
        r->has_kv_ = true;
        r->use_flash_attn_ = false;
        r->w4_state_ = std::make_unique<Z10fW4RunnerState>();
        std::string werr;
        if (!r->w4_state_->init(model, r->pool_, gpu_dev, r->gpu_backend_, r->cpu_backend_,
                                cfg.n_ctx, cfg.n_seq_max, werr)) {
            return {ExecStatus::OutOfMemory, werr};
        }
        r->graph_nodes_cap_ = std::max<size_t>(8192u, static_cast<size_t>(arch.n_layers) * 512u + 4096u);
        r->graph_meta_min_bytes_ = ggml_tensor_overhead() * r->graph_nodes_cap_
                                 + ggml_graph_overhead_custom(r->graph_nodes_cap_, false) + 65536u;
        if (!r->recreate_sched(false)) {
            return {ExecStatus::OutOfMemory, "ggml_backend_sched_new failed for W4 runner"};
        }
        r->pinned_logits_.ensure_bytes(static_cast<size_t>(arch.n_vocab) * sizeof(float));
        r->samplers_.resize(static_cast<size_t>(cfg.n_seq_max));
        for (int32_t s = 0; s < cfg.n_seq_max; ++s) {
            r->samplers_[static_cast<size_t>(s)].reset(42u, static_cast<uint64_t>(s) + 1u);
        }
        out_runner = std::move(r);
        return {ExecStatus::Ok, {}};
    }
// [Z10F-W4-DENSE-END]
    r->is_z10f_hybrid_ = is_z10f_wired_hybrid_arch(arch.kind);
    bool any_kv_layer = false;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        if (arch.kv_source_at(il) >= -1) { any_kv_layer = true; break; }
    }
    r->has_kv_         = !is_z10f_pure_recurrent_arch(arch.kind) && (!r->is_z10f_hybrid_ || any_kv_layer);
// [Z10F-C2-HYBRID-BEGIN]
    if (arch.kind == ArchKind::BitNet && gpu_dev != nullptr) {
        return {ExecStatus::Unsupported,
                "bitnet TQ1_0/TQ2_0 requires CPU execution (pinned ggml-cuda 1579b02 lacks ternary matmul kernels)"};
    }
    r->is_hybrid_      = is_hybrid_arch(arch.kind) || (r->is_z10f_hybrid_ && arch.kind != ArchKind::BitNet);
// [Z10F-C2-HYBRID-END]
    if (r->is_z10f_hybrid_) {
        r->use_flash_attn_ = false;
        if (r->has_kv_ && (ggml_is_quantized(cfg.kv_type_k) || ggml_is_quantized(cfg.kv_type_v))) {
            return {ExecStatus::Unsupported,
                    "Z10F hybrid attention currently requires non-quantized KV cache (F16/F32)"};
        }
    } else {
        std::string attn_err;
        if (!r->resolve_attention_dispatch(attn_err)) {
            return {ExecStatus::Unsupported, attn_err};
        }
    }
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

    const bool use_gpu_kv_eff = cfg.kv_offload && (gpu_dev != nullptr);
    PagedKvCapDecision pkv_cap{};
    if (r->has_kv_ && cfg.paged_kv) {
        PagedKvCapRequest creq{};
        creq.arch                        = &arch;
        creq.type_k                      = cfg.kv_type_k;
        creq.type_v                      = cfg.kv_type_v;
        creq.flash_attn                  = r->use_flash_attn_;
        creq.block_size                  = cfg.paged_block_size > 0 ? cfg.paged_block_size : 16u;
        creq.kv_offload                  = cfg.kv_offload;
        creq.has_gpu                     = (gpu_dev != nullptr);
        creq.n_seq_max                   = cfg.n_seq_max;
        creq.explicit_paged_request      = true;
        creq.g3_abi_boundary             = cfg.g3_abi_boundary;
        creq.enable_mixed_kv_dtype       = r->cfg_.enable_mixed_kv_dtype;
        creq.enable_swa_reclaim          = true;
        creq.enable_recurrent_tx_backups = cfg.enable_recurrent_tx_backups;
        pkv_cap = evaluate_paged_kv_capabilities(creq);
        if (!pkv_cap.allowed) {
            return {ExecStatus::Unsupported, pkv_cap.reason};
        }
    }
    std::vector<ggml_type> eff_kv_k;
    std::vector<ggml_type> eff_kv_v;
    const uint32_t kv_promoted = !r->has_kv_
        ? 0u
        : (cfg.paged_kv
            ? (eff_kv_k = pkv_cap.eff_type_k, eff_kv_v = pkv_cap.eff_type_v, pkv_cap.promoted_mixed_layers)
            : resolve_mixed_kv_dtypes(
                arch.n_layers, cfg.kv_type_k, cfg.kv_type_v,
                arch.head_dim_k, arch.head_dim_v,
                arch.head_dim_k_per_layer, arch.head_dim_v_per_layer,
                arch.kv_source_layer, use_gpu_kv_eff, r->use_flash_attn_,
                r->cfg_.enable_mixed_kv_dtype, eff_kv_k, eff_kv_v));

    GgufIdentityDigests digests{};
    const LoaderError dig_err = compute_gguf_identity_digests(model.gguf(), digests);
    if (!dig_err.ok()) {
        return {ExecStatus::InternalError, "failed to compute GGUF identity digests: " + dig_err.message};
    }
    const bool caller_verified_sha = !cfg.model_sha256.empty();
    const bool model_id_verified = !digests.shard_replaced_on_disk && (caller_verified_sha ||
        (digests.kind == ModelIdentityKind::VerifiedFullSha256 && !digests.verified_model_sha256.empty()));
    const std::string eff_verified_model_sha = model_id_verified
        ? (caller_verified_sha ? cfg.model_sha256 : digests.verified_model_sha256)
        : std::string();
    // Never bind sampled fingerprints into model_sha256. When identity is not fully verified,
    // bind intra-context PagedKvConfig::model_sha256 strictly to instance_scoped_id.
    const std::string eff_paged_model_id = model_id_verified
        ? eff_verified_model_sha
        : digests.instance_scoped_id;
    const std::string eff_sampled_fp = model_id_verified ? std::string() : digests.sampled_fingerprint;
    const std::string & computed_tok_sha = digests.tokenizer_sha256;

    // Build canonical StateCompatDescriptor (covers identity, KV layout, effective attention & recurrent schema).
    uint64_t kv_dig = 14695981039346656037ULL;
    uint32_t n_attn_l = 0, n_shared_l = 0, n_latent_l = 0;
    bool any_kv_quant = false;
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const int32_t src = arch.kv_source_at(il);
        if (src == -1) { n_attn_l++; }
        else if (src >= 0) { n_attn_l++; n_shared_l++; }
        if (src != -2 && arch.head_kv_at(il) == 1 && arch.head_dim_v_at(il) == 0) { n_latent_l++; }
        if (src != -2 && (ggml_is_quantized(eff_kv_k[i]) || ggml_is_quantized(eff_kv_v[i]))) {
            any_kv_quant = true;
        }
        auto mix = [&](uint64_t v) { kv_dig ^= v; kv_dig *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(src + 2));
        mix(static_cast<uint64_t>(arch.head_dim_k_at(il)));
        mix(static_cast<uint64_t>(arch.head_dim_v_at(il)));
        mix(static_cast<uint64_t>(arch.head_kv_at(il)));
        if (kv_promoted > 0u) {
            mix(static_cast<uint64_t>(eff_kv_k[i]));
            mix(static_cast<uint64_t>(eff_kv_v[i]));
        }
    }
    const bool kv_rot_on = (pol.kv_rot_disable == 0u) && any_kv_quant;
    StateCompatDescriptor cd{};
    cd.model_sha256              = eff_verified_model_sha;
    cd.model_sampled_fingerprint = eff_sampled_fp;
    cd.model_identity_verified   = model_id_verified;
    cd.tokenizer_sha256          = computed_tok_sha;
    cd.model_revision     = cfg.model_revision;
    cd.arch_name          = arch.arch_name;
    cd.arch_kind          = arch_kind_name(arch.kind);
    cd.rope_config        = "mode=" + std::to_string(static_cast<int>(arch.rope_mode)) +
                            ",dim=" + std::to_string(arch.rope_dim) +
                            ",base=" + std::to_string(arch.rope_freq_base) +
                            ",scale=" + std::to_string(arch.rope_freq_scale) +
                            ",stype=" + std::to_string(static_cast<int>(arch.rope_scaling.type));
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
    cd.has_hetero_kv      = arch.has_hetero_kv || r->is_hybrid_ || (n_latent_l > 0u);
    cd.has_latent_kv      = (n_latent_l > 0u);
    cd.n_attn_layers      = n_attn_l;
    cd.n_shared_kv_layers = n_shared_l;
    cd.n_latent_layers    = n_latent_l;
    cd.kv_layout_digest   = kv_dig;
    {
        PagedKvConfig geo_cfg{};
        geo_cfg.n_layers             = arch.n_layers;
        geo_cfg.n_head_kv            = arch.n_head_kv;
        geo_cfg.n_head_kv_per_layer  = arch.n_head_kv_per_layer;
        geo_cfg.head_dim_k           = arch.head_dim_k;
        geo_cfg.head_dim_v           = arch.head_dim_v;
        geo_cfg.head_dim_k_per_layer = arch.head_dim_k_per_layer;
        geo_cfg.head_dim_v_per_layer = arch.head_dim_v_per_layer;
        geo_cfg.kv_source_layer      = arch.kv_source_layer;
        geo_cfg.block_size           = cd.kv_block_size;
        geo_cfg.type_k               = cfg.kv_type_k;
        geo_cfg.type_v               = cfg.kv_type_v;
        geo_cfg.type_k_per_layer     = eff_kv_k;
        geo_cfg.type_v_per_layer     = eff_kv_v;
        cd.kv_geometry_digest        = compute_paged_kv_geometry_digest(geo_cfg);
    }
    r->hidden_capture_enabled_ = cfg.enable_hidden_capture;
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
    hstr(cd.tokenizer_sha256);
    hstr(cd.model_sampled_fingerprint);
    hu64(cd.model_identity_verified ? 1u : 0u);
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

    PagedKvConfig saved_pcfg{};
    bool has_saved_pcfg = false;
    std::string kv_err;
    if (!r->has_kv_) {
        // Pure-recurrent SSM/RWKV models allocate zero KV cache.
    } else if (cfg.paged_kv) {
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
        pcfg.type_k_per_layer    = eff_kv_k;
        pcfg.type_v_per_layer    = eff_kv_v;
        pcfg.sliding_window      = arch.sliding_window;
        pcfg.is_swa_layer        = arch.is_swa_layer;
// [Z10F-DENSE-BEGIN]
        pcfg.enable_swa_reclaim  = pkv_cap.swa_reclaim_supported && !arch.swa_chunked;
// [Z10F-DENSE-END]
        pcfg.kv_offload          = use_gpu_kv;
        pcfg.flash_attn          = r->use_flash_attn_;
        pcfg.use_pinned_host     = cfg.paged_pinned_host;
        pcfg.enable_prefix_cache = cfg.paged_prefix_cache;
        pcfg.enable_checksums    = cfg.paged_checksums;
        pcfg.max_cached_blocks   = cfg.paged_max_cached_blocks;
        pcfg.model_sha256              = eff_paged_model_id;
        pcfg.model_sampled_fingerprint = eff_sampled_fp;
        pcfg.model_identity_verified   = model_id_verified;
        pcfg.tokenizer_sha256          = computed_tok_sha;
        pcfg.model_revision      = cfg.model_revision;
        pcfg.arch_kind           = arch.arch_name;
        pcfg.rope_config         = "dim=" + std::to_string(arch.rope_dim) + ",base=" + std::to_string(arch.rope_freq_base) + ",scale=" + std::to_string(arch.rope_freq_scale);
        pcfg.adapter_id          = cfg.adapter_id;
        pcfg.exec_config         = std::string(ggml_type_name(cfg.kv_type_k)) + "/" + ggml_type_name(cfg.kv_type_v) +
                                   "/fa=" + (r->use_flash_attn_ ? "1" : "0") +
                                   "/mixed=" + std::to_string(kv_promoted);
        pcfg.enable_kv_rotation = (pol.kv_rot_disable == 0u);
        const PagedKvConfig orig_pcfg = pcfg;
        saved_pcfg = orig_pcfg; has_saved_pcfg = true;
        const PagedKvStatus pst = r->allocate_paged_kv_with_glm(gpu_dev, use_gpu_kv, pcfg, &kv_err);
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
        kv_cfg.type_k_per_layer = eff_kv_k;
        kv_cfg.type_v_per_layer = eff_kv_v;
        kv_cfg.kv_offload = cfg.kv_offload && (gpu_dev != nullptr);
        kv_cfg.flash_attn = r->use_flash_attn_;
        kv_cfg.sliding_window = arch.sliding_window;
        kv_cfg.n_ubatch = r->cfg_.n_ubatch;
        kv_cfg.is_swa_layer = arch.is_swa_layer;
// [Z10F-DENSE-BEGIN]
        kv_cfg.enable_swa_ring = arch.any_swa_layer && !arch.swa_chunked && !r->is_z10f_hybrid_ && (cfg.n_seq_max == 1);
// [Z10F-DENSE-END]
        kv_cfg.enable_kv_rotation = (pol.kv_rot_disable == 0u);
        if (!r->kv_.allocate(r->pool_, gpu_dev, kv_cfg, &kv_err)) {
            const ExecStatus st = (kv_err.find("unsupported") != std::string::npos ||
                                   kv_err.find("requires flash_attn") != std::string::npos)
                ? ExecStatus::Unsupported
                : ExecStatus::OutOfMemory;
            return {st, kv_err};
        }
        if (r->kv_.is_swa_ring_active()) {
            r->compat_desc_.attn_semantics.numerical_flags += ",swa_ring=1";
        }
    }

    // Allocate hybrid O(1) recurrent / conv / PLE-conv state store when model has recurrent layers.
    if (r->is_hybrid_) {
        RecurrentStoreConfig rcfg{};
        std::string rerr;
        if (r->is_z10f_hybrid_) {
            if (!build_z10f_hybrid_store_config(
                    arch, cfg.n_seq_max, cfg.kv_offload && (gpu_dev != nullptr),
                    cfg.enable_recurrent_tx_backups, cfg.recurrent_max_checkpoint_bytes,
                    cfg.recurrent_max_checkpoints, r->compat_desc_, rcfg, &rerr,
                    std::max<int32_t>(cfg.n_ctx, r->kv_tier_row_capacity()))) {
                return {ExecStatus::InvalidArgument, rerr.empty() ? "failed to build Z10F recurrent config" : rerr};
            }
        } else {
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
        }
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
    const bool kv_on_gpu = r->has_kv_ && (cfg.paged_kv ? (r->pkv_.default_exec_tier() == KvTier::Gpu) : r->kv_.on_gpu());
    const bool te_dequant_ok = te && te->data &&
        (te->type == GGML_TYPE_F32 ||
         (ggml_get_type_traits(te->type) && ggml_get_type_traits(te->type)->to_float != nullptr));
    r->host_embd_cap_ = (r->gpu_backend_ != nullptr)
                     && kv_on_gpu
                     && !r->is_hybrid_
                     && !r->is_z10f_hybrid_
                     && !arch.is_mla_arch()
                     && (arch.ple_dim == 0)
                     && !ms.tok_embd_on_gpu
                     && ms.output_on_gpu
                     && (ms.offloaded_layers == static_cast<uint32_t>(arch.n_layers))
                     && te_dequant_ok;

    // Capability check for GPU-side greedy argmax + finite guard (eliminates 608 KB D2H + CPU scan).
    if (r->gpu_backend_ && ms.output_on_gpu && !r->is_z10f_hybrid_) {
        if (pol.native_gpu_argmax_disable == 0u) {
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
    r->pinned_kv_idxs_swa_.set_host_buft(host_buft);
    r->pinned_out_ids_.set_host_buft(host_buft);
    r->pinned_mask_.set_host_buft(host_buft);
    r->pinned_mask_swa_.set_host_buft(host_buft);
    r->pinned_rs_read_.set_host_buft(host_buft);
    r->pinned_rs_write_.set_host_buft(host_buft);
    r->pinned_ple_rows_.set_host_buft(host_buft);
    r->pinned_ple_raw_.set_host_buft(host_buft);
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
    if (!cfg.paged_kv && r->kv_.is_swa_ring_active()) {
        r->pinned_kv_idxs_swa_.ensure_bytes(ubatch_sz * sizeof(int64_t));
    }
    r->pinned_out_ids_.ensure_bytes(ubatch_sz * sizeof(int32_t));
    const size_t mask_elem_bytes = r->use_flash_attn_ ? sizeof(uint16_t) : sizeof(float);
    int32_t max_kv_rows = r->kv_tier_row_capacity();
    int32_t max_swa_kv_rows = r->kv_swa_row_capacity();
    if (r->has_kv_) {
        r->pinned_mask_.ensure_bytes(ubatch_sz * static_cast<size_t>(max_kv_rows) * mask_elem_bytes);
    }
    if (arch.any_swa_layer) {
        r->pinned_mask_swa_.ensure_bytes(ubatch_sz * static_cast<size_t>(max_swa_kv_rows) * mask_elem_bytes);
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

    if (pol.routing_ring_cap > 0u) {
        r->cfg_.routing_ring_capacity = RoutingRingBuffer::clamp_capacity(pol.routing_ring_cap);
    } else {
        r->cfg_.routing_ring_capacity = RoutingRingBuffer::clamp_capacity(r->cfg_.routing_ring_capacity);
    }
    r->routing_trace_enabled_ = cfg.enable_routing_trace || (pol.routing_trace != 0u);
    r->phase_timers_enabled_  = cfg.enable_phase_timers  || (pol.phase_timers != 0u);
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

    r->stats_.kv_layer_types_k       = std::move(eff_kv_k);
    r->stats_.kv_layer_types_v       = std::move(eff_kv_v);
    r->stats_.kv_layers_promoted_f16 = kv_promoted;
    // Z6.1 B.2: hardware-aware CPU thread resolution (only probes DDR when caller passes <= 0).
    const auto cpu_topo = platform::cpu_core_topology();
    r->cpu_phys_cores_    = cpu_topo.physical_cores;
    r->cpu_logical_cores_ = cpu_topo.logical_cores;
    const double init_temp_c = platform::cpu_package_temp_c();
    r->stats_.hw_cpu_phys_cores    = r->cpu_phys_cores_;
    r->stats_.hw_cpu_logical_cores = r->cpu_logical_cores_;
    r->stats_.hw_cpu_p_cores       = static_cast<int32_t>(cpu_topo.p_core_ids.size());
    r->stats_.hw_cpu_temp_c        = init_temp_c;
    if (cfg.n_threads <= 0 || cfg.n_threads_batch <= 0) {
        std::vector<std::pair<int32_t, double>> ddr_sweep;
        zwaan_policy_ddr_curve_c_t cached_ddr{};
        cached_ddr.struct_size = static_cast<uint32_t>(sizeof(cached_ddr));
        cached_ddr.abi_version = ZWAAN_DDR_CURVE_ABI_VERSION;
        const int32_t hit = zwaan_internal_ddr_curve_load(&cached_ddr);
        if (hit == 1 && cached_ddr.phys_cores == r->cpu_phys_cores_ &&
            cached_ddr.logical_cores == r->cpu_logical_cores_ &&
            cached_ddr.n_points > 0 && cached_ddr.n_points <= ZWAAN_DDR_CURVE_MAX_POINTS) {
            ddr_sweep.reserve(cached_ddr.n_points);
            for (uint32_t i = 0; i < cached_ddr.n_points; ++i) {
                ddr_sweep.emplace_back(cached_ddr.points[i].threads, cached_ddr.points[i].bw_gbs);
            }
        } else {
            ddr_sweep = probe_ddr_thread_sweep(r->cpu_phys_cores_, r->cpu_logical_cores_);
            if (!ddr_sweep.empty()) {
                zwaan_policy_ddr_curve_c_t pub{};
                pub.struct_size   = static_cast<uint32_t>(sizeof(pub));
                pub.abi_version   = ZWAAN_DDR_CURVE_ABI_VERSION;
                pub.phys_cores    = std::max<int32_t>(1, r->cpu_phys_cores_);
                pub.logical_cores = std::max<int32_t>(pub.phys_cores, r->cpu_logical_cores_);
                pub.l3_bytes      = detect_host_l3_bytes();
                pub.working_set_bytes = 64ULL << 20;
                double peak = 0.0;
                int32_t opt_t = pub.phys_cores;
                uint32_t n = 0;
                for (const auto & [nt, bw] : ddr_sweep) {
                    if (n >= ZWAAN_DDR_CURVE_MAX_POINTS || nt <= 0 || !std::isfinite(bw) || bw <= 0.0) { continue; }
                    pub.points[n].threads = nt;
                    pub.points[n].bw_gbs  = bw;
                    if (bw > peak) { peak = bw; opt_t = nt; }
                    ++n;
                }
                if (n > 0 && peak > 0.0) {
                    pub.peak_bw_gbs     = peak;
                    pub.optimal_threads = opt_t;
                    pub.n_points        = n;
                    (void) zwaan_internal_ddr_curve_store(&pub);
                }
            }
        }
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
    r->cpu_tp_.init(cpu_dev, r->cpu_backend_, r->gpu_backend_, r->set_n_threads_fn_);
    r->cpu_tp_.configure(r->cfg_.n_threads, r->cfg_.n_threads_batch, cpu_topo);
    r->set_cpu_threads(r->cfg_.n_threads, /*is_batch=*/false);

    const size_t nodes_per_layer = arch.moe.enabled
        ? static_cast<size_t>((r->is_hybrid_ ? 260 : (arch.is_mla_arch() ? 220 : 180)) + arch.moe.n_expert_used * 8)
        : (r->is_hybrid_ ? 240u : (arch.is_mla_arch() ? 200u : (arch.ple_dim > 0 ? 160u : 128u)));
    r->graph_nodes_cap_ = std::max<size_t>(4096, static_cast<size_t>(arch.n_layers) * nodes_per_layer + 512);

    // Collect CPU-resident routed MoE expert stats directly from materialized layers,
    // separating pinned host staging buffers from pageable mmap/anonymous buffers.
    ggml_backend_buffer_type_t pinned_host_buft = gpu_dev ? ggml_backend_dev_host_buffer_type(gpu_dev) : nullptr;
    for (const auto & lw : model.layers()) {
        for (ggml_tensor * et : {lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps, lw.ffn_gate_up_exps,
                                 lw.ffn_gate_chexps, lw.ffn_up_chexps, lw.ffn_down_chexps}) {
            if (!et || !et->buffer || !is_host_or_cpu_repack_buffer(et->buffer)) { continue; }
            const uint64_t nb = static_cast<uint64_t>(ggml_nbytes(et));
            r->cpu_exp_bytes_ += nb;
            if (pinned_host_buft && ggml_backend_buffer_get_type(et->buffer) == pinned_host_buft) {
                r->cpu_exp_pinned_bytes_ += nb;
            } else {
                r->cpu_exp_pageable_bytes_ += nb;
            }
            r->max_cpu_exp_tensor_bytes_ = std::max(r->max_cpu_exp_tensor_bytes_, nb);
            r->cpu_exp_type_ = et->type;
            const int64_t blk = ggml_blck_size(et->type);
            if (blk > 0) {
                r->cpu_exp_bpp_ = static_cast<double>(ggml_type_size(et->type)) / static_cast<double>(blk);
            }
        }
    }

    // Z6.5: open bounded storage-backed PLE row cache when loader deferred binding or override requested.
    if (ExecResult ple_res = r->init_ple_storage_subsystem(model, ubatch_sz); !ple_res.ok()) {
        return ple_res;
    }

    const char * env_oo = pol.sched_op_offload;
    if (env_oo[0] != '\0') {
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
    } else if (pol.rust_op_offload_decided != ZWAAN_POLICY_TRISTATE_UNSET) {
        sched_op_offload = (pol.rust_op_offload_decided == ZWAAN_POLICY_TRISTATE_ON);
        r->stats_.last_op_offload_reason = "rust_canonical_policy";
    } else if (r->gpu_backend_ && r->cpu_exp_bytes_ > 0) {
        {
            r->set_cpu_threads(r->cfg_.n_threads_batch, /*is_batch=*/true);
            ScopedThreadpoolPause tp_pause(r->cpu_tp_);
            r->hw_prof_ = probe_adaptive_hardware(
                gpu_dev, r->gpu_backend_, r->cpu_backend_, r->cpu_exp_type_,
                model.stats().repack_anon_bytes > 0, r->cfg_.n_threads_batch, nullptr);
        }
        r->set_cpu_threads(r->cfg_.n_threads, /*is_batch=*/false);
        const OpOffloadH2dResolution h2d_res = resolve_op_offload_h2d_bandwidth(
            r->cpu_exp_pinned_bytes_, r->cpu_exp_pageable_bytes_,
            r->hw_prof_.pcie_h2d_bps, r->hw_prof_.pcie_pageable_h2d_bps,
            r->hw_prof_.pcie_h2d_stats.rel_iqr, r->hw_prof_.pcie_pageable_h2d_stats.rel_iqr);
        r->stats_.hw_pcie_h2d_gbs          = r->hw_prof_.pcie_h2d_bps / 1e9;
        r->stats_.hw_pcie_pageable_h2d_gbs = r->hw_prof_.pcie_pageable_h2d_bps / 1e9;
        r->stats_.hw_op_offload_h2d_gbs    = h2d_res.effective_bps / 1e9;
        r->stats_.hw_op_offload_h2d_source = h2d_res.source_kind;
        r->stats_.cpu_exp_pinned_bytes     = r->cpu_exp_pinned_bytes_;
        r->stats_.cpu_exp_pageable_bytes   = r->cpu_exp_pageable_bytes_;
        r->stats_.hw_ddr_bw_gbs            = r->hw_prof_.ddr_bw_bps / 1e9;
        r->stats_.hw_cpu_moe_gflops        = r->hw_prof_.cpu_moe_gflops;
        r->stats_.hw_gpu_moe_gflops        = r->hw_prof_.gpu_moe_gflops;
        r->stats_.hw_pcie_h2d_rel_iqr      = r->hw_prof_.pcie_h2d_stats.rel_iqr;
        r->stats_.hw_cpu_moe_rel_iqr       = r->hw_prof_.cpu_moe_stats.rel_iqr;
        r->stats_.hw_gpu_moe_rel_iqr       = r->hw_prof_.gpu_moe_stats.rel_iqr;
        r->stats_.hw_probe_ms              = r->hw_prof_.probe_elapsed_ms;
        r->stats_.hw_probe_samples_cpu     = r->hw_prof_.cpu_moe_stats.n_samples;
        zwaan_policy_op_offload_input_c_t oi{};
        oi.n_tokens                    = 1;
        oi.n_moe_layers                = static_cast<int32_t>(model.arch().n_layers);
        oi.n_experts                   = static_cast<int32_t>(model.arch().moe.n_expert);
        oi.n_experts_used              = static_cast<int32_t>(model.arch().moe.n_expert_used);
        oi.cpu_exp_bytes               = r->cpu_exp_bytes_;
        oi.max_single_exp_tensor_bytes = r->max_cpu_exp_tensor_bytes_;
        oi.exp_bytes_per_param         = r->cpu_exp_bpp_;
        oi.vram_reserve_bytes          = r->cfg_.vram_reserve_bytes;
        oi.pcie_h2d_bps                = h2d_res.effective_bps;
        oi.ddr_bw_bps                  = r->hw_prof_.ddr_bw_bps;
        oi.cpu_moe_gflops              = r->hw_prof_.cpu_moe_gflops;
        oi.gpu_moe_gflops              = r->hw_prof_.gpu_moe_gflops;
        oi.pcie_h2d_rel_iqr            = h2d_res.effective_rel_iqr;
        oi.cpu_moe_gflops_rel_iqr      = r->hw_prof_.cpu_moe_stats.rel_iqr;
        oi.gpu_moe_gflops_rel_iqr      = r->hw_prof_.gpu_moe_stats.rel_iqr;
        oi.repack_active               = (model.stats().repack_anon_bytes > 0) ? 1u : 0u;
        zwaan_policy_op_offload_decision_c_t dec{};
        if (zwaan_internal_estimate_op_offload(&oi, &dec) == 0) {
            sched_op_offload = (dec.enable_offload != 0u);
            r->stats_.last_op_offload_reason = dec.reason ? dec.reason : "decode_sparse_routing";
        } else {
            sched_op_offload = false;
            r->stats_.last_op_offload_reason = "decode_sparse_routing";
        }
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
    if (parity_trace_layers_enabled()) {
        r->tag_parity_trace_nodes(measure);
        r->last_trace_layers_ = true;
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
    if (!r->has_kv_) {
        r->stats_.kv_cache_bytes = 0;
    } else if (cfg.paged_kv) {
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
    if (ExecResult strm_res = r->init_moe_streamer_subsystem(model, gpu_dev, cfg); !strm_res.ok()) {
        return strm_res;
    }
    if (ExecResult ec_res = r->init_expert_cache_and_split_subsystem(
            model, gpu_dev, cfg, has_saved_pcfg ? &saved_pcfg : nullptr,
            max_kv_rows, max_swa_kv_rows, measure_out, measure_qsa_ptr); !ec_res.ok()) {
        return ec_res;
    }
    r->samplers_.resize(static_cast<size_t>(cfg.n_seq_max));
    for (int32_t s = 0; s < cfg.n_seq_max; ++s) {
        r->samplers_[static_cast<size_t>(s)].reset(42u, static_cast<uint64_t>(s) + 1u);
    }

    out_runner = std::move(r);
    return {ExecStatus::Ok, {}};
}

} // namespace zwaan::native
