// Zwaan Native Qwen2Runner — Opt-In Bipolar GLM Tier-B/C Elastic Coordinator Wiring (ZAEF R4.1).
// Disabled by default (cfg_.enable_glm_elastic == false and ZWAAN_GLM_ELASTIC unset/0).
// Allocates ONE unified physical slab shared between PagedKvCache (low->high) and ExpertCache
// (high->low). Fails closed with an explicit admission_reason whenever physical sharing is
// impossible (UMA, hetero CPU-KV/GPU-EC, multi-group EC, unsupported dtype, alignment overhead,
// or allocation failure). Zero unused 3rd shadow slab.

#include "zwaan_backend.h"
#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace zwaan::native {

namespace {

inline uint64_t align_up_u64_qglm(uint64_t v, uint64_t a) {
    if (a <= 1u) { return v; }
    const uint64_t rem = v % a;
    if (rem == 0u) { return v; }
    const uint64_t pad = a - rem;
    return (v > std::numeric_limits<uint64_t>::max() - pad) ? std::numeric_limits<uint64_t>::max() : (v + pad);
}

inline bool checked_mul_u64_qglm(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

inline uint64_t sat_add_u64_qglm(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
        ? std::numeric_limits<uint64_t>::max() : (a + b);
}

inline uint64_t sat_mul_u64_qglm(uint64_t a, uint64_t b) {
    uint64_t out = 0;
    return checked_mul_u64_qglm(a, b, out) ? out : std::numeric_limits<uint64_t>::max();
}

uint64_t estimate_glm_sched_ws_bytes(
        const ModelArchDesc & arch,
        int32_t               n_ubatch,
        int32_t               est_max_kv,
        int32_t               n_seq_max,
        bool                  use_flash_attn) {
    const uint64_t ub    = static_cast<uint64_t>(std::max<int32_t>(1, n_ubatch));
    const uint64_t nkv   = static_cast<uint64_t>(std::max<int32_t>(256, est_max_kv));
    const uint64_t seqs  = static_cast<uint64_t>(std::max<int32_t>(1, n_seq_max));
    const uint64_t embd  = static_cast<uint64_t>(std::max<int64_t>(1, arch.n_embd));
    const uint64_t head  = static_cast<uint64_t>(std::max<int64_t>(1, arch.n_head));
    const uint64_t vocab = static_cast<uint64_t>(std::max<int64_t>(1, arch.n_vocab));
    const uint64_t hd_k  = static_cast<uint64_t>(std::max<int64_t>(1, arch.head_dim_k));
    const uint64_t hd_v  = static_cast<uint64_t>(std::max<int64_t>(1, arch.head_dim_v));
    const uint64_t ff    = static_cast<uint64_t>(std::max<int64_t>(arch.n_embd * 4, arch.n_ff));

    uint64_t ws = 1ULL << 20;
    ws = sat_add_u64_qglm(ws, sat_mul_u64_qglm(sat_mul_u64_qglm(embd, ub), 16ULL));
    ws = sat_add_u64_qglm(ws, sat_mul_u64_qglm(sat_mul_u64_qglm(ff, ub), 8ULL));
    ws = sat_add_u64_qglm(ws, sat_mul_u64_qglm(sat_mul_u64_qglm(vocab, seqs), 4ULL));
    ws = sat_add_u64_qglm(ws, sat_mul_u64_qglm(sat_mul_u64_qglm(head, std::max(hd_k, hd_v)), sat_mul_u64_qglm(ub, 8ULL)));
    if (!use_flash_attn) {
        ws = sat_add_u64_qglm(ws, sat_mul_u64_qglm(sat_mul_u64_qglm(head, nkv), sat_mul_u64_qglm(ub, 4ULL)));
    }
    return align_up_u64_qglm(ws, 4096u);
}

} // namespace

bool Qwen2Runner::try_prepare_glm_bipolar_slab(
        ggml_backend_dev_t       gpu_dev,
        PagedKvConfig &          pcfg,
        PagedKvInterleavedPlan & out_kv_plan,
        std::string *            err_out) {
    out_kv_plan = PagedKvInterleavedPlan{};
    glm_pending_ec_frame_ = ExpertBipolarFramePlan{};
    glm_pending_ec_slots_ = 0;
    glm_pending_init_ec_slots_ = 0;

    const zwaan_internal_policy_v1_t pol = zwaan_effective_policy();
    const bool requested = cfg_.enable_glm_elastic || (pol.glm_elastic != 0u);
    if (!requested) {
        glm_admission_reason_ = "disabled";
        return false;
    }
    if (!has_kv_ || !cfg_.paged_kv) {
        glm_admission_reason_ = "paged_kv_disabled";
        return false;
    }
    if (is_z10f_hybrid_) {
        glm_admission_reason_ = "z10f_hybrid_declined";
        return false;
    }
    if (gpu_dev && zwaan_backend_is_uma(gpu_dev)) {
        glm_admission_reason_ = "uma_backend_declined";
        return false;
    }
    if (gpu_dev && !cfg_.kv_offload) {
        glm_admission_reason_ = "hetero_cpu_kv_gpu_ec_declined";
        return false;
    }
    if (!gpu_dev && !cfg_.glm_elastic.allow_host_slab_fallback) {
        glm_admission_reason_ = "cpu_only_host_slab_disabled";
        return false;
    }
    if (cfg_.expert_cache.mode == ExpertCacheMode::Off || !model_ || !model_->arch().moe.enabled) {
        glm_admission_reason_ = "expert_cache_disabled_or_non_moe";
        return false;
    }

    std::vector<ExpertGroupSpecProbe> ec_groups;
    uint32_t fb_layers = 0;
    std::string perr;
    if (!ExpertCache::probe_group_specs(*model_, ec_groups, &fb_layers, &perr)) {
        glm_admission_reason_ = perr.empty() ? "no_cpu_moe_layers" : perr;
        return false;
    }
    if (ec_groups.size() != 1u) {
        glm_admission_reason_ = "multi_group_ec_declined";
        return false;
    }

    ggml_backend_buffer_type_t buft = gpu_dev
        ? ggml_backend_dev_buffer_type(gpu_dev)
        : ggml_backend_cpu_buffer_type();
    if (!buft) {
        glm_admission_reason_ = "no_backend_buft";
        return false;
    }
    const GlmElasticConfig gcfg = cfg_.glm_elastic;
    const uint64_t eff_align = std::max<uint64_t>(
        std::max<uint64_t>(16u, gcfg.alignment),
        static_cast<uint64_t>(ggml_backend_buft_get_alignment(buft)));
    if ((eff_align & (eff_align - 1u)) != 0u) {
        glm_admission_reason_ = "invalid_bipolar_alignment";
        return false;
    }

    out_kv_plan = compute_interleaved_kv_plan(
        pcfg, buft, eff_align, gcfg.max_kv_stride_overhead_frac, gpu_dev != nullptr);
    if (!out_kv_plan.ok) {
        glm_admission_reason_ = out_kv_plan.reason.empty() ? "kv_interleaved_plan_failed" : out_kv_plan.reason;
        return false;
    }

    const ExpertGroupSpecProbe & grp = ec_groups[0];
    ExpertBipolarFramePlan probe_frame = compute_ec_bipolar_frame(
        grp.key, 1u, buft, eff_align, gcfg.max_ec_align_overhead_frac);
    if (!probe_frame.ok) {
        glm_admission_reason_ = probe_frame.reason ? probe_frame.reason : "ec_bipolar_frame_failed";
        return false;
    }

    const uint32_t base_kv_blocks = std::max<uint32_t>(1u, gpu_dev ? pcfg.gpu_blocks : pcfg.host_blocks);
    const uint32_t env_res = pol.glm_kv_reserve_min_chunks;
    const uint32_t kv_min_blocks = std::min<uint32_t>(
        base_kv_blocks,
        (gcfg.kv_reserved_min_chunks > 0) ? gcfg.kv_reserved_min_chunks :
        ((env_res > 0) ? env_res : std::min<uint32_t>(base_kv_blocks, 4u)));
    const uint32_t ec_cap_hint = (cfg_.expert_cache.max_slots_cap > 0)
        ? std::min<uint32_t>(grp.total_experts, cfg_.expert_cache.max_slots_cap)
        : grp.total_experts;
    if (ec_cap_hint == 0) {
        glm_admission_reason_ = "no_ec_slots_requested";
        return false;
    }

    uint64_t kv_base_bytes = 0, ec_want_bytes = 0, kv_min_bytes = 0;
    if (!checked_mul_u64_qglm(base_kv_blocks, out_kv_plan.block_bytes, kv_base_bytes) ||
        !checked_mul_u64_qglm(ec_cap_hint, probe_frame.ec_slot_bytes, ec_want_bytes) ||
        !checked_mul_u64_qglm(kv_min_blocks, out_kv_plan.block_bytes, kv_min_bytes)) {
        glm_admission_reason_ = "bipolar_size_overflow";
        return false;
    }

    const uint64_t rough_tail = align_up_u64_qglm(
        std::max(out_kv_plan.row_stride_bytes, probe_frame.max_off_in_frame) +
        std::max(out_kv_plan.tail_pad_bytes, probe_frame.tail_pad_bytes),
        eff_align);
    const uint64_t rough_scale = grp.key.has_ds
        ? align_up_u64_qglm(static_cast<uint64_t>(ec_cap_hint) * grp.key.ds_stride, eff_align)
        : 0u;
    uint64_t budget_bytes = sat_add_u64_qglm(sat_add_u64_qglm(kv_base_bytes, ec_want_bytes),
                                             sat_add_u64_qglm(rough_tail, rough_scale));
    if (gcfg.max_slab_bytes > 0) {
        budget_bytes = std::min(budget_bytes, gcfg.max_slab_bytes);
    }
    const bool use_rust_glm_plan = (pol.policy_source == ZWAAN_POLICY_SOURCE_RUST_CANONICAL) &&
                                   (pol.glm_has_rust_budget_plan != 0u);
    if (use_rust_glm_plan && pol.glm_rust_max_slab_bytes > 0u) {
        budget_bytes = std::min(budget_bytes, pol.glm_rust_max_slab_bytes);
    }
    // TRANSITIONAL R1->R2 FALLBACK (requires R2 Rust staticlib to remove): local VRAM safety bound.
    if (gpu_dev || gcfg.simulated_free_vram_bytes_for_test > 0) {
        size_t free_vram = 0, total_vram = 0;
        if (gpu_dev) {
            ggml_backend_dev_memory(gpu_dev, &free_vram, &total_vram);
        }
        const uint64_t avail_free_vram = (gcfg.simulated_free_vram_bytes_for_test > 0)
            ? gcfg.simulated_free_vram_bytes_for_test
            : static_cast<uint64_t>(free_vram);
        const uint64_t eff_total_vram = (total_vram > 0)
            ? static_cast<uint64_t>(total_vram) : avail_free_vram;
        const uint64_t rt_margin = compute_expert_cache_runtime_margin(eff_total_vram);
        const uint64_t vram_res = (cfg_.expert_cache.vram_reserve_bytes > 0)
            ? cfg_.expert_cache.vram_reserve_bytes : cfg_.vram_reserve_bytes;
        const uint64_t kv_rows_hint = std::max<uint64_t>(
            sat_mul_u64_qglm(base_kv_blocks, std::max<uint32_t>(1u, pcfg.block_size)),
            static_cast<uint64_t>(std::max<int32_t>(cfg_.n_ctx, 256)));
        const int32_t est_max_kv = static_cast<int32_t>(std::min<uint64_t>(kv_rows_hint, 0x7FFFFFFFu));
        const uint64_t sched_ws_est = estimate_glm_sched_ws_bytes(
            model_->arch(), cfg_.n_ubatch, est_max_kv, cfg_.n_seq_max, use_flash_attn_);
        const uint64_t split_est_ws = is_hybrid_
            ? MoESplitHybridExecutor::estimate_vram_bytes(*model_, est_max_kv, use_flash_attn_)
            : MoESplitDecodeExecutor::estimate_vram_bytes(*model_, est_max_kv, est_max_kv, use_flash_attn_);
        uint64_t recurrent_est = 0;
        if (is_hybrid_) {
            recurrent_est = sat_mul_u64_qglm(
                model_->arch().recurrent.state_bytes_seq,
                static_cast<uint64_t>(std::max<int32_t>(1, cfg_.n_seq_max)));
            if (cfg_.enable_recurrent_tx_backups && cfg_.recurrent_max_checkpoint_bytes > 0) {
                recurrent_est = sat_add_u64_qglm(recurrent_est, cfg_.recurrent_max_checkpoint_bytes);
            }
        }
        uint64_t reserved = sat_add_u64_qglm(vram_res, rt_margin);
        reserved = sat_add_u64_qglm(reserved, cfg_.expert_cache.extra_ws_reserved_bytes);
        reserved = sat_add_u64_qglm(reserved, sched_ws_est);
        reserved = sat_add_u64_qglm(reserved, split_est_ws);
        reserved = sat_add_u64_qglm(reserved, recurrent_est);
        if (avail_free_vram <= reserved) {
            glm_admission_reason_ = "insufficient_vram_for_bipolar_slab";
            return false;
        }
        const uint64_t gross = avail_free_vram - reserved;
        const double ov = std::clamp(cfg_.expert_cache.alloc_overhead_frac, 0.0, 0.50);
        const uint64_t net = static_cast<uint64_t>(std::floor(static_cast<double>(gross) * (1.0 - ov)));
        budget_bytes = std::min(budget_bytes, net);
    }
    if (budget_bytes <= rough_tail + rough_scale + kv_min_bytes) {
        glm_admission_reason_ = "bipolar_budget_below_minimum";
        return false;
    }

    const uint64_t usable_for_shared = budget_bytes - rough_tail - rough_scale;
    const uint64_t max_shared = align_up_u64_qglm(usable_for_shared, probe_frame.align_lcm);
    uint64_t shared_bytes = (max_shared > usable_for_shared && max_shared >= probe_frame.align_lcm)
        ? (max_shared - probe_frame.align_lcm) : max_shared;
    if (shared_bytes < kv_min_bytes + probe_frame.ec_slot_bytes) {
        glm_admission_reason_ = "bipolar_budget_below_minimum";
        return false;
    }

    const uint64_t max_ec_by_shared = shared_bytes / probe_frame.ec_slot_bytes;
    uint32_t max_ec_slots = static_cast<uint32_t>(std::min<uint64_t>(ec_cap_hint, max_ec_by_shared));
    uint32_t max_kv_blocks = static_cast<uint32_t>(
        std::min<uint64_t>(shared_bytes / out_kv_plan.block_bytes, 0x7FFFFFFFu));
    if (use_rust_glm_plan && pol.glm_rust_max_kv_blocks > 0u) {
        max_kv_blocks = std::min(max_kv_blocks, pol.glm_rust_max_kv_blocks);
    }
    if (max_ec_slots == 0 || max_kv_blocks < kv_min_blocks) {
        glm_admission_reason_ = "bipolar_budget_below_minimum";
        return false;
    }

    ExpertBipolarFramePlan ec_frame = compute_ec_bipolar_frame(
        grp.key, max_ec_slots, buft, eff_align, gcfg.max_ec_align_overhead_frac);
    if (!ec_frame.ok) {
        glm_admission_reason_ = ec_frame.reason ? ec_frame.reason : "ec_bipolar_frame_failed";
        return false;
    }
    const uint64_t tail_pad = align_up_u64_qglm(
        std::max(out_kv_plan.row_stride_bytes, ec_frame.max_off_in_frame) +
        std::max(out_kv_plan.tail_pad_bytes, ec_frame.tail_pad_bytes),
        eff_align);
    uint64_t ec_span = 0;
    if (!checked_mul_u64_qglm(max_ec_slots, ec_frame.ec_slot_bytes, ec_span) || ec_span > shared_bytes) {
        glm_admission_reason_ = "bipolar_geometry_overflow";
        return false;
    }

    uint32_t init_ec_slots = max_ec_slots;
    if (shared_bytes > kv_base_bytes) {
        init_ec_slots = std::min<uint32_t>(
            max_ec_slots,
            static_cast<uint32_t>((shared_bytes - kv_base_bytes) / ec_frame.ec_slot_bytes));
    } else {
        init_ec_slots = 0u;
    }
    if (use_rust_glm_plan && pol.glm_rust_init_ec_slots > 0u) {
        init_ec_slots = std::min(init_ec_slots, pol.glm_rust_init_ec_slots);
    }

    GlmBipolarSlabConfig bcfg{};
    bcfg.shared_region_bytes      = shared_bytes;
    bcfg.tail_pad_bytes           = tail_pad;
    bcfg.scale_tail_bytes         = ec_frame.scale_tail_bytes;
    bcfg.kv_block_bytes           = out_kv_plan.block_bytes;
    bcfg.max_kv_blocks            = max_kv_blocks;
    bcfg.kv_reserved_min_blocks   = kv_min_blocks;
    bcfg.ec_slot_bytes            = ec_frame.ec_slot_bytes;
    bcfg.max_ec_slots             = max_ec_slots;
    bcfg.ec_base_offset_bytes     = shared_bytes - ec_span;
    const uint32_t env_q = pol.glm_borrow_quantum;
    bcfg.borrow_quantum           = (env_q > 0) ? env_q : (gcfg.borrow_quantum > 0 ? gcfg.borrow_quantum : 4u);
    bcfg.alignment                = eff_align;
    bcfg.allow_host_slab_fallback = gcfg.allow_host_slab_fallback;

    auto coord = std::make_unique<GlmElasticCoordinator>();
    std::string gerr;
    if (!coord->init_bipolar_slab(pool_, gpu_dev, bcfg, &gerr)) {
        glm_admission_reason_ = coord->admission_reason();
        if (err_out) { *err_out = gerr; }
        std::fprintf(stderr, "[zwaan-native] GLM bipolar slab declined (fallback legacy): %s\n", gerr.c_str());
        return false;
    }

    glm_coord_ = std::move(coord);
    glm_admission_reason_ = "admitted_bipolar_physical";
    glm_pending_ec_frame_ = ec_frame;
    glm_pending_ec_slots_ = max_ec_slots;
    glm_pending_init_ec_slots_ = init_ec_slots;
    if (gpu_dev) {
        pcfg.gpu_blocks = max_kv_blocks;
    } else {
        pcfg.host_blocks = max_kv_blocks;
    }
    return true;
}

bool Qwen2Runner::try_init_glm_expert_cache(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        const ExpertCacheConfig & ecfg,
        std::string *             err_out) {
    if (!glm_coord_ || !glm_coord_->is_bipolar_physical()) {
        if (err_out) { *err_out = "bipolar GLM coordinator not prepared"; }
        return false;
    }
    ggml_backend_t be = gpu_dev ? gpu_backend_ : cpu_backend_;
    auto ec = std::make_unique<ExpertCache>();
    std::string ec_err;
    if (!ec->init_on_glm_slab(model, gpu_dev, be, ecfg, *glm_coord_,
                              glm_pending_ec_frame_, glm_pending_init_ec_slots_, &ec_err)) {
        if (err_out) { *err_out = ec_err; }
        return false;
    }
    expert_cache_ = std::move(ec);
    pkv_.set_glm_coordinator(glm_coord_.get(), gpu_dev ? KvTier::Gpu : KvTier::Host);
    glm_coord_->set_reclaim_bytes_callback([this](uint64_t need_bytes) -> bool {
        return expert_cache_ && expert_cache_->reclaim_elastic_bytes_for_kv(need_bytes);
    });
    return true;
}

PagedKvStatus Qwen2Runner::fallback_disable_glm_bipolar(
        ggml_backend_dev_t    gpu_dev,
        const PagedKvConfig & pcfg,
        const std::string &   reason,
        std::string *         err_out) {
    glm_admission_reason_ = reason;
    if (glm_coord_) {
        glm_coord_->set_reclaim_bytes_callback(nullptr);
        glm_coord_->set_reclaim_callback(nullptr);
        glm_coord_->set_admission_reason(reason);
    }
    if (expert_cache_) {
        expert_cache_->attach_glm_coordinator(nullptr);
    }
    if (pkv_.is_allocated()) {
        pkv_.set_glm_coordinator(nullptr, gpu_dev ? KvTier::Gpu : KvTier::Host);
        pkv_.destroy();
    }
    glm_coord_.reset();
    glm_pending_ec_frame_ = ExpertBipolarFramePlan{};
    glm_pending_ec_slots_ = 0;
    glm_pending_init_ec_slots_ = 0;
    if (cfg_.glm_elastic.fail_fallback_pkv_alloc_for_test) {
        if (err_out) { *err_out = "injected_fallback_pkv_alloc_failure"; }
        return PagedKvStatus::OutOfMemory;
    }
    return pkv_.allocate(pool_, gpu_dev, gpu_backend_, cpu_backend_, pcfg, err_out);
}

PagedKvStatus Qwen2Runner::allocate_paged_kv_with_glm(
        ggml_backend_dev_t gpu_dev,
        bool               use_gpu_kv,
        PagedKvConfig &    pcfg,
        std::string *      err_out) {
    PagedKvInterleavedPlan glm_kv_plan{};
    const PagedKvConfig orig_pcfg = pcfg;
    std::string kv_err;
    if (try_prepare_glm_bipolar_slab(gpu_dev, pcfg, glm_kv_plan, &kv_err)) {
        PagedKvStatus pst = pkv_.allocate_on_glm_slab(
            pool_, gpu_dev, gpu_backend_, cpu_backend_,
            pcfg, *glm_coord_, use_gpu_kv ? KvTier::Gpu : KvTier::Host, glm_kv_plan, &kv_err);
        if (pst == PagedKvStatus::Ok) { return pst; }
        return fallback_disable_glm_bipolar(gpu_dev, orig_pcfg, "pkv_bipolar_alloc_failed", err_out);
    }
    return pkv_.allocate(pool_, gpu_dev, gpu_backend_, cpu_backend_, pcfg, err_out);
}

bool Qwen2Runner::init_expert_cache_with_glm(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        const ExpertCacheConfig & ecfg,
        const PagedKvConfig *     fallback_pcfg,
        std::string *             err_out) {
    if (glm_elastic_active()) {
        std::string ec_err;
        if (try_init_glm_expert_cache(model, gpu_dev, ecfg, &ec_err)) {
            return true;
        }
        if (!fallback_pcfg) {
            if (err_out) { *err_out = ec_err.empty() ? "ec_bipolar_init_failed" : ec_err; }
            return false;
        }
        std::string fb_err;
        const PagedKvStatus fb_st = fallback_disable_glm_bipolar(
            gpu_dev, *fallback_pcfg, ec_err.empty() ? "ec_bipolar_init_failed" : ec_err, &fb_err);
        if (fb_st != PagedKvStatus::Ok || !pkv_.is_allocated()) {
            if (err_out) { *err_out = fb_err.empty() ? "fallback_pkv_alloc_failed" : fb_err; }
            return false;
        }
        if (!gpu_backend_) { return true; }
    }
    auto ec = std::make_unique<ExpertCache>();
    if (!ec->init(model, gpu_dev, gpu_backend_, ecfg, err_out)) {
        return false;
    }
    expert_cache_ = std::move(ec);
    return true;
}

bool Qwen2Runner::glm_elastic_active() const {
    return glm_coord_ && glm_coord_->is_initialized() &&
           glm_admission_reason_ == "admitted_bipolar_physical";
}

GlmElasticStats Qwen2Runner::glm_elastic_stats() const {
    if (glm_coord_) { return glm_coord_->stats(); }
    GlmElasticStats st{};
    st.admission_reason = glm_admission_reason_;
    return st;
}

uint64_t Qwen2Runner::current_glm_bucket_epoch() const {
    return glm_coord_ ? glm_coord_->graph_bucket_epoch() : 0u;
}

uintptr_t Qwen2Runner::current_kv_slab_base() const {
    if (!has_kv_) { return 0u; }
    if (cfg_.paged_kv) {
        return reinterpret_cast<uintptr_t>(pkv_.slab_base_ptr(pkv_.default_exec_tier()));
    }
    const int64_t n_layers = model_ ? model_->arch().n_layers : 0;
    for (int64_t il = 0; il < n_layers; ++il) {
        ggml_tensor * t = kv_.k_layer(static_cast<int32_t>(il));
        if (t && t->data) { return reinterpret_cast<uintptr_t>(t->data); }
    }
    return 0u;
}

uint64_t Qwen2Runner::current_kv_layout_fingerprint() const {
    if (!has_kv_) { return 0u; }
    if (cfg_.paged_kv) {
        return pkv_.graph_layout_fingerprint(pkv_.default_exec_tier());
    }
    return kv_.graph_layout_fingerprint();
}

GlmStatus Qwen2Runner::begin_glm_spec_tx(
        uint64_t                      tx_epoch,
        uint32_t                      shadow_chunks,
        std::vector<GlmChunkHandle> * out) {
    if (!glm_coord_) { return GlmStatus::ErrInvalidTransition; }
    return glm_coord_->begin_spec_tx(tx_epoch, shadow_chunks, out);
}

GlmStatus Qwen2Runner::commit_glm_spec_tx(uint64_t tx_epoch) {
    if (!glm_coord_) { return GlmStatus::ErrInvalidTransition; }
    return glm_coord_->commit_spec_tx(tx_epoch);
}

GlmStatus Qwen2Runner::rollback_glm_spec_tx(uint64_t tx_epoch) {
    if (!glm_coord_) { return GlmStatus::ErrInvalidTransition; }
    return glm_coord_->rollback_spec_tx(tx_epoch);
}

} // namespace zwaan::native
