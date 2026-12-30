// Zwaan Native ExpertCache — Bipolar GLM Slab Discovery, Framing & Staging Helpers (ZAEF R4.2).
// Split out from zwaan_expert_cache_elastic.cpp to preserve <1000-line responsibility boundaries.

#include "zwaan_backend.h"
#include "zwaan_expert_cache.h"
#include "zwaan_repack_loader.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <numeric>

namespace zwaan::native {

namespace {

inline bool checked_mul_u64_ecbp(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

inline bool checked_add_u64_ecbp(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

inline bool checked_align_up_u64_ecbp(uint64_t v, uint64_t align, uint64_t & out) {
    if (align <= 1u) { out = v; return true; }
    const uint64_t r = v % align;
    if (r == 0u) { out = v; return true; }
    const uint64_t pad = align - r;
    if (v > std::numeric_limits<uint64_t>::max() - pad) { return false; }
    out = v + pad;
    return true;
}

struct DiscoveredEcModel {
    uint32_t                            n_layers = 0;
    uint32_t                            n_experts = 0;
    uint32_t                            total_moe_layers = 0;
    uint32_t                            dense_layers = 0;
    uint32_t                            already_gpu_layers = 0;
    uint32_t                            fallback_cpu_layers = 0;
    uint64_t                            min_slot_bytes = 0;
    uint64_t                            max_slot_bytes = 0;
    uint64_t                            max_piece_sum = 0;
    bool                                uniform_ne = true;
    std::string                         detail_reason;
    std::vector<ExpertGroupSpecProbe>   groups;
    std::vector<LayerRawExpertDesc>     raw_descs;
    std::vector<uint32_t>               layer_n_experts;
    std::vector<int32_t>                layer_group;
    std::vector<ExpertLayerDisposition> layer_disp;
    std::vector<std::string>            layer_fallback_reason;
};

void discover_ec_model_groups(const NativeWeightModel & model, DiscoveredEcModel & out) {
    const auto & arch = model.arch();
    out = DiscoveredEcModel{};
    if (!arch.moe.enabled || arch.moe.n_expert <= 0 || arch.n_layers <= 0) {
        return;
    }
    out.n_layers = static_cast<uint32_t>(arch.n_layers);
    out.raw_descs.assign(out.n_layers, {});
    out.layer_n_experts.assign(out.n_layers, 0u);
    out.layer_group.assign(out.n_layers, -1);
    out.layer_disp.assign(out.n_layers, ExpertLayerDisposition::DenseFfn);
    out.layer_fallback_reason.assign(out.n_layers, {});

    auto mark_fb = [&](uint32_t il, const char * reason) {
        out.layer_disp[il] = ExpertLayerDisposition::FallbackCpu;
        out.layer_group[il] = -1;
        out.layer_fallback_reason[il] = reason;
        out.raw_descs[il].disposition = ExpertLayerDisposition::FallbackCpu;
        out.raw_descs[il].fallback_reason = reason;
        out.raw_descs[il].valid = false;
        out.fallback_cpu_layers++;
        if (out.detail_reason.empty()) {
            out.detail_reason = "blk." + std::to_string(il) + ":" + reason;
        }
    };

    bool saw_ne = false;
    uint32_t ref_ne = 0;
    uint32_t max_ne = 0;
    out.min_slot_bytes = UINT64_MAX;
    for (uint32_t il = 0; il < out.n_layers; ++il) {
        const auto & lw = model.layers()[il];
        if (!lw.ffn_gate_inp) {
            if (lw.ffn_gate && lw.ffn_up && lw.ffn_down) { out.dense_layers++; }
            out.layer_disp[il] = ExpertLayerDisposition::DenseFfn;
            continue;
        }
        out.total_moe_layers++;
        if (!lw.ffn_down_exps) { mark_fb(il, "missing_down_exps"); continue; }
        const uint32_t layer_ne = static_cast<uint32_t>(std::max<int64_t>(0, lw.ffn_down_exps->ne[2]));
        out.layer_n_experts[il] = layer_ne;
        if (layer_ne == 0) { mark_fb(il, "missing_raw_expert_desc"); continue; }
        if (!saw_ne) { ref_ne = layer_ne; saw_ne = true; }
        else if (layer_ne != ref_ne) { out.uniform_ne = false; }
        max_ne = std::max(max_ne, layer_ne);

        const bool l_fused = (lw.ffn_gate_up_exps != nullptr);
        auto is_gpu_t = [](const ggml_tensor * t) -> bool {
            return t && t->buffer && !is_host_or_cpu_repack_buffer(t->buffer);
        };
        const bool d_gpu = is_gpu_t(lw.ffn_down_exps);
        const bool gu_gpu = l_fused ? is_gpu_t(lw.ffn_gate_up_exps)
                                    : (is_gpu_t(lw.ffn_gate_exps) && is_gpu_t(lw.ffn_up_exps));
        const bool any_gpu = d_gpu || (l_fused ? is_gpu_t(lw.ffn_gate_up_exps)
                                               : (is_gpu_t(lw.ffn_gate_exps) || is_gpu_t(lw.ffn_up_exps)));
        if (d_gpu && gu_gpu) {
            out.layer_disp[il] = ExpertLayerDisposition::AlreadyOnGpu;
            out.raw_descs[il].disposition = ExpertLayerDisposition::AlreadyOnGpu;
            out.raw_descs[il].n_experts = layer_ne;
            out.already_gpu_layers++;
            continue;
        }
        if (any_gpu) { mark_fb(il, "mixed_device_expert_tensors"); continue; }

        const std::string p = "blk." + std::to_string(il) + ".";
        LayerRawExpertDesc ld{};
        ExpertGroupKey key{};
        key.fused = l_fused;
        if (l_fused) {
            ld.gate_up = model.gguf().find_tensor(p + "ffn_gate_up_exps.weight");
            if (!ld.gate_up || lw.ffn_gate_up_exps->ne[2] != static_cast<int64_t>(layer_ne)) {
                mark_fb(il, "missing_raw_expert_desc"); continue;
            }
            key.t_gu = lw.ffn_gate_up_exps->type;
            key.ne_gu0 = lw.ffn_gate_up_exps->ne[0];
            key.ne_gu1 = lw.ffn_gate_up_exps->ne[1];
            key.gu_stride = static_cast<uint64_t>(lw.ffn_gate_up_exps->nb[2]);
            ld.gu_stride = key.gu_stride;
            uint64_t exp_b = 0;
            if (ld.gu_stride == 0 || !checked_mul_u64_ecbp(ld.gu_stride, layer_ne, exp_b) ||
                static_cast<uint64_t>(ld.gate_up->nbytes) != exp_b) {
                mark_fb(il, "non_contiguous_expert_tensor"); continue;
            }
        } else {
            ld.gate = model.gguf().find_tensor(p + "ffn_gate_exps.weight");
            ld.up   = model.gguf().find_tensor(p + "ffn_up_exps.weight");
            if (!ld.gate || !ld.up || !lw.ffn_gate_exps || !lw.ffn_up_exps ||
                lw.ffn_gate_exps->ne[2] != static_cast<int64_t>(layer_ne) ||
                lw.ffn_up_exps->ne[2] != static_cast<int64_t>(layer_ne)) {
                mark_fb(il, "missing_raw_expert_desc"); continue;
            }
            key.t_g = lw.ffn_gate_exps->type;
            key.ne_g0 = lw.ffn_gate_exps->ne[0];
            key.ne_g1 = lw.ffn_gate_exps->ne[1];
            key.g_stride = static_cast<uint64_t>(lw.ffn_gate_exps->nb[2]);
            key.t_u = lw.ffn_up_exps->type;
            key.ne_u0 = lw.ffn_up_exps->ne[0];
            key.ne_u1 = lw.ffn_up_exps->ne[1];
            key.u_stride = static_cast<uint64_t>(lw.ffn_up_exps->nb[2]);
            ld.g_stride = key.g_stride;
            ld.u_stride = key.u_stride;
            uint64_t eg = 0, eu = 0;
            if (ld.g_stride == 0 || ld.u_stride == 0 ||
                !checked_mul_u64_ecbp(ld.g_stride, layer_ne, eg) ||
                !checked_mul_u64_ecbp(ld.u_stride, layer_ne, eu) ||
                static_cast<uint64_t>(ld.gate->nbytes) != eg ||
                static_cast<uint64_t>(ld.up->nbytes) != eu) {
                mark_fb(il, "non_contiguous_expert_tensor"); continue;
            }
        }
        ld.down = model.gguf().find_tensor(p + "ffn_down_exps.weight");
        if (!ld.down) { mark_fb(il, "missing_raw_expert_desc"); continue; }
        key.t_d = lw.ffn_down_exps->type;
        key.ne_d0 = lw.ffn_down_exps->ne[0];
        key.ne_d1 = lw.ffn_down_exps->ne[1];
        key.d_stride = static_cast<uint64_t>(lw.ffn_down_exps->nb[2]);
        ld.d_stride = key.d_stride;
        uint64_t ed = 0;
        if (ld.d_stride == 0 || !checked_mul_u64_ecbp(ld.d_stride, layer_ne, ed) ||
            static_cast<uint64_t>(ld.down->nbytes) != ed) {
            mark_fb(il, "non_contiguous_expert_tensor"); continue;
        }
        if (lw.ffn_down_exps_s != nullptr) {
            key.has_ds = true;
            key.t_ds = lw.ffn_down_exps_s->type;
            key.ds_stride = static_cast<uint64_t>(ggml_type_size(key.t_ds));
            ld.down_scale = model.gguf().find_tensor(p + "ffn_down_exps.scale");
            uint64_t eds = 0;
            if (!ld.down_scale || key.ds_stride == 0 ||
                !checked_mul_u64_ecbp(key.ds_stride, layer_ne, eds) ||
                static_cast<uint64_t>(ld.down_scale->nbytes) != eds) {
                mark_fb(il, "missing_raw_expert_scale"); continue;
            }
            ld.ds_stride = key.ds_stride;
        }
        int32_t gid = -1;
        for (size_t g = 0; g < out.groups.size(); ++g) {
            if (out.groups[g].key == key) { gid = static_cast<int32_t>(g); break; }
        }
        if (gid < 0) {
            gid = static_cast<int32_t>(out.groups.size());
            out.groups.push_back({key, 0u, 0u});
        }
        auto & grp = out.groups[static_cast<size_t>(gid)];
        grp.n_layers++;
        grp.total_experts = static_cast<uint32_t>(
            std::min<uint64_t>(static_cast<uint64_t>(grp.total_experts) + layer_ne, UINT32_MAX));
        const uint64_t gsb = key.slot_bytes();
        out.min_slot_bytes = std::min(out.min_slot_bytes, gsb);
        out.max_slot_bytes = std::max(out.max_slot_bytes, gsb);
        out.max_piece_sum = std::max(out.max_piece_sum, key.piece_sum());

        ld.n_experts = layer_ne;
        ld.group_id = gid;
        ld.disposition = ExpertLayerDisposition::Cached;
        ld.valid = true;
        out.raw_descs[il] = ld;
        out.layer_group[il] = gid;
        out.layer_disp[il] = ExpertLayerDisposition::Cached;
    }
    out.n_experts = out.uniform_ne ? ref_ne : max_ne;
    if (out.min_slot_bytes == UINT64_MAX) { out.min_slot_bytes = 0; }
}

} // namespace

bool checked_compute_expert_staging_bytes(const ExpertGroupKey & k, uint64_t & out_bytes) {
    out_bytes = 0;
    uint64_t cursor = 0;
    auto add_piece = [&](uint64_t sz) -> bool {
        if (sz == 0) { return true; }
        uint64_t off = 0;
        if (!checked_align_up_u64_ecbp(cursor, 64u, off)) { return false; }
        if (!checked_add_u64_ecbp(off, sz, cursor)) { return false; }
        return true;
    };
    if (k.fused) {
        if (!add_piece(k.gu_stride)) { return false; }
    } else {
        if (!add_piece(k.g_stride) || !add_piece(k.u_stride)) { return false; }
    }
    if (!add_piece(k.d_stride)) { return false; }
    if (k.has_ds && !add_piece(k.ds_stride)) { return false; }
    uint64_t rounded = 0;
    if (!checked_align_up_u64_ecbp(cursor, 4096u, rounded)) { return false; }
    if (rounded > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) { return false; }
    out_bytes = rounded;
    return true;
}

ExpertBipolarFramePlan compute_ec_bipolar_frame(
        const ExpertGroupKey &     key,
        uint32_t                   max_ec_slots,
        ggml_backend_buffer_type_t buft,
        uint64_t                   buf_align,
        double                     max_overhead_frac) {
    ExpertBipolarFramePlan out{};
    if (!buft || max_ec_slots == 0 || key.slot_bytes() == 0) {
        out.reason = "invalid_ec_bipolar_input";
        return out;
    }
    const uint64_t eff_align = std::max<uint64_t>(buf_align, std::max<uint64_t>(16u, ggml_backend_buft_get_alignment(buft)));
    uint64_t lcm_align = eff_align;
    uint64_t cursor = 0;
    uint64_t max_pad = 0;
    ggml_context * probe_ctx = ggml_init({ggml_tensor_overhead() * 8u + 512u, nullptr, true});

    auto place_member = [&](ggml_type t, int64_t ne0, int64_t ne1, uint64_t slice_b, uint64_t & off_out) -> bool {
        const uint64_t ts = std::max<uint64_t>(1u, static_cast<uint64_t>(ggml_type_size(t)));
        lcm_align = std::lcm(lcm_align, ts);
        const uint64_t mem_align = std::max<uint64_t>(16u, std::lcm(16u, ts));
        if (!checked_align_up_u64_ecbp(cursor, mem_align, off_out) ||
            off_out > std::numeric_limits<uint64_t>::max() - slice_b) {
            return false;
        }
        cursor = off_out + slice_b;
        out.max_off_in_frame = std::max(out.max_off_in_frame, off_out);
        if (probe_ctx) {
            ggml_tensor * tmp = ggml_new_tensor_2d(probe_ctx, t, ne0, ne1);
            const size_t nb = ggml_nbytes(tmp);
            const size_t as = ggml_backend_buft_get_alloc_size(buft, tmp);
            if (as > nb) { max_pad = std::max<uint64_t>(max_pad, as - nb); }
        }
        return true;
    };

    bool ok = true;
    if (key.fused) {
        ok = place_member(key.t_gu, key.ne_gu0, key.ne_gu1, key.gu_stride, out.off_gu);
    } else {
        ok = place_member(key.t_g, key.ne_g0, key.ne_g1, key.g_stride, out.off_g) &&
             place_member(key.t_u, key.ne_u0, key.ne_u1, key.u_stride, out.off_u);
    }
    if (ok) {
        ok = place_member(key.t_d, key.ne_d0, key.ne_d1, key.d_stride, out.off_d);
    }
    if (probe_ctx) { ggml_free(probe_ctx); }
    if (!ok || cursor == 0) {
        out.reason = "ec_bipolar_frame_overflow";
        return out;
    }

    uint64_t frame_bytes = 0, tail_pad = 0, scale_bytes = 0;
    if (!checked_align_up_u64_ecbp(cursor, lcm_align, frame_bytes) ||
        !checked_align_up_u64_ecbp(max_pad, eff_align, tail_pad)) {
        out.reason = "ec_bipolar_frame_overflow";
        return out;
    }
    if (key.has_ds) {
        uint64_t ds_raw = 0;
        if (!checked_mul_u64_ecbp(key.ds_stride, max_ec_slots, ds_raw) ||
            !checked_align_up_u64_ecbp(ds_raw, eff_align, scale_bytes)) {
            out.reason = "ec_bipolar_scale_overflow";
            return out;
        }
    }
    const uint64_t raw_no_ds = (key.fused ? key.gu_stride : (key.g_stride + key.u_stride)) + key.d_stride;
    const double ov = (raw_no_ds > 0)
        ? (static_cast<double>(frame_bytes - raw_no_ds) / static_cast<double>(raw_no_ds))
        : 0.0;
    if (ov > max_overhead_frac) {
        out.reason = "ec_alignment_overhead_exceeded";
        return out;
    }
    out.ok                  = true;
    out.reason              = "ok";
    out.raw_slot_bytes      = raw_no_ds;
    out.ec_slot_bytes       = frame_bytes;
    out.scale_tail_bytes    = scale_bytes;
    out.tail_pad_bytes      = tail_pad;
    out.max_piece_sum       = key.piece_sum();
    out.align_lcm           = lcm_align;
    out.align_overhead_frac = ov;
    return out;
}

bool ExpertCache::probe_group_specs(
        const NativeWeightModel &           model,
        std::vector<ExpertGroupSpecProbe> & out_groups,
        uint32_t *                          out_fallback_layers,
        std::string *                       err_out) {
    DiscoveredEcModel dm{};
    discover_ec_model_groups(model, dm);
    out_groups = std::move(dm.groups);
    if (out_fallback_layers) { *out_fallback_layers = dm.fallback_cpu_layers; }
    if (out_groups.empty() && err_out) {
        *err_out = dm.detail_reason.empty() ? "no_cpu_moe_layers" : dm.detail_reason;
    }
    return !out_groups.empty();
}

bool ExpertCache::init_on_glm_slab(
        const NativeWeightModel &      model,
        ggml_backend_dev_t             gpu_dev,
        ggml_backend_t                 compute_backend,
        const ExpertCacheConfig &      cfg,
        GlmElasticCoordinator &        coord,
        const ExpertBipolarFramePlan & frame,
        uint32_t                       initial_ec_slots,
        std::string *                  err_out) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) {
        if (err_out) { *err_out = "concurrent decode-thread ownership violation in ExpertCache::init_on_glm_slab"; }
        return false;
    }
    destroy();
    cfg_ = cfg;
    if (cfg.mode == ExpertCacheMode::Off || !compute_backend || !coord.is_initialized() ||
        !coord.is_bipolar_physical() || !frame.ok || !coord.slab_buffer() || !coord.slab_base_ptr()) {
        if (err_out) { *err_out = "invalid bipolar GLM slab inputs for ExpertCache"; }
        return false;
    }
    const GlmBipolarSlabConfig bcfg = coord.bipolar_config();
    if (bcfg.max_ec_slots == 0 || bcfg.ec_slot_bytes != frame.ec_slot_bytes ||
        initial_ec_slots > bcfg.max_ec_slots) {
        if (err_out) { *err_out = "GLM bipolar EC frame geometry mismatch"; }
        return false;
    }

    DiscoveredEcModel dm{};
    discover_ec_model_groups(model, dm);
    if (dm.groups.size() != 1u) {
        if (err_out) {
            *err_out = dm.groups.empty() ? "no_cpu_moe_layers" : "multi_group_ec_declined";
        }
        return false;
    }

    uint64_t stg_u64 = 0;
    if (!checked_compute_expert_staging_bytes(dm.groups[0].key, stg_u64) || stg_u64 == 0) {
        if (err_out) { *err_out = "expert_staging_size_overflow"; }
        return false;
    }

    ArgetrcProfile prof{};
    bool has_prof = false;
    if (!cfg.profile_path.empty()) {
        if (!dm.uniform_ne) {
            if (err_out) { *err_out = "profile_rejected: ARGETRC v1 requires uniform per-layer n_experts"; }
            return false;
        }
        std::string perr;
        if (!load_argetrc_v1_profile(cfg.profile_path, dm.n_layers, dm.n_experts, cfg.expected_fingerprint, prof, &perr)) {
            if (err_out) { *err_out = perr.empty() ? "profile_rejected" : perr; }
            return false;
        }
        has_prof = true;
    } else if (cfg.mode == ExpertCacheMode::Static) {
        if (err_out) { *err_out = "missing_static_profile"; }
        return false;
    }

    model_               = &model;
    gpu_dev_             = gpu_dev;
    compute_backend_     = compute_backend;
    n_layers_            = dm.n_layers;
    n_experts_           = dm.n_experts;
    total_moe_layers_    = dm.total_moe_layers;
    dense_layers_        = dm.dense_layers;
    already_gpu_layers_  = dm.already_gpu_layers;
    fallback_cpu_layers_ = dm.fallback_cpu_layers;
    min_slot_bytes_      = dm.min_slot_bytes;
    max_slot_bytes_      = dm.max_slot_bytes;
    detail_reason_       = dm.detail_reason;
    raw_descs_           = std::move(dm.raw_descs);
    layer_n_experts_     = std::move(dm.layer_n_experts);
    layer_group_         = std::move(dm.layer_group);
    layer_disp_          = std::move(dm.layer_disp);
    layer_fallback_reason_ = std::move(dm.layer_fallback_reason);
    layer_lookup_offset_.assign(n_layers_, 0u);
    layer_hits_.reset(new std::atomic<uint64_t>[n_layers_]);
    layer_misses_.reset(new std::atomic<uint64_t>[n_layers_]);
    for (uint32_t il = 0; il < n_layers_; ++il) {
        layer_hits_[il].store(0, std::memory_order_relaxed);
        layer_misses_[il].store(0, std::memory_order_relaxed);
    }

    auto gs_ptr = std::make_unique<GroupState>();
    gs_ptr->key                  = dm.groups[0].key;
    gs_ptr->n_layers             = dm.groups[0].n_layers;
    gs_ptr->total_experts        = dm.groups[0].total_experts;
    gs_ptr->active               = true;
    gs_ptr->reversed_arena_slots = true;
    gs_ptr->max_physical_slots   = bcfg.max_ec_slots;
    gs_ptr->slot_base            = 0u;
    gs_ptr->allocated_cap        = bcfg.max_ec_slots;
    gs_ptr->capacity.store(0u, std::memory_order_release);
    groups_.push_back(std::move(gs_ptr));

    total_lookup_entries_ = 0;
    uint64_t cacheable_total = 0;
    for (uint32_t il = 0; il < n_layers_; ++il) {
        layer_lookup_offset_[il] = total_lookup_entries_;
        total_lookup_entries_ += layer_n_experts_[il];
        if (layer_disp_[il] == ExpertLayerDisposition::Cached) {
            cacheable_total += layer_n_experts_[il];
        }
    }
    total_cacheable_experts_ = static_cast<uint32_t>(std::min<uint64_t>(cacheable_total, UINT32_MAX));
    slot_bytes_ = frame.ec_slot_bytes;

    // Bind AoS strided 3D tensors directly into coord.slab_buffer() high->low region.
    const size_t meta_sz = ggml_tensor_overhead() * 12u + 1024u;
    arena_ctx_ = ggml_init({meta_sz, nullptr, true});
    if (!arena_ctx_) {
        destroy();
        if (err_out) { *err_out = "ggml_init failed for bipolar GLM ExpertCache arena"; }
        return false;
    }
    GroupState & gs = *groups_[0];
    const ExpertGroupKey & k = gs.key;
    ggml_backend_buffer_t sbuf = coord.slab_buffer();
    uint8_t * ec_base = coord.slab_base_ptr() + bcfg.ec_base_offset_bytes;
    uint8_t * sc_base = coord.slab_base_ptr() + coord.scale_tail_offset_bytes();

    auto bind_strided = [&](ggml_type t, int64_t ne0, int64_t ne1, uint64_t off, const char * name) -> ggml_tensor * {
        ggml_tensor * ten = ggml_new_tensor_3d(arena_ctx_, t, ne0, ne1, bcfg.max_ec_slots);
        if (!ten) { return nullptr; }
        ten->nb[2] = static_cast<size_t>(frame.ec_slot_bytes);
        ten->nb[3] = ten->nb[2] * static_cast<size_t>(bcfg.max_ec_slots);
        ggml_set_name(ten, name);
        if (ggml_backend_tensor_alloc(sbuf, ten, ec_base + off) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }
        return ten;
    };
    if (k.fused) {
        gs.arena.gate_up = bind_strided(k.t_gu, k.ne_gu0, k.ne_gu1, frame.off_gu, "ec_glm_gu");
        if (!gs.arena.gate_up) { destroy(); if (err_out) { *err_out = "failed binding ec_glm_gu"; } return false; }
    } else {
        gs.arena.gate = bind_strided(k.t_g, k.ne_g0, k.ne_g1, frame.off_g, "ec_glm_g");
        gs.arena.up   = bind_strided(k.t_u, k.ne_u0, k.ne_u1, frame.off_u, "ec_glm_u");
        if (!gs.arena.gate || !gs.arena.up) { destroy(); if (err_out) { *err_out = "failed binding ec_glm_g/u"; } return false; }
    }
    gs.arena.down = bind_strided(k.t_d, k.ne_d0, k.ne_d1, frame.off_d, "ec_glm_d");
    if (!gs.arena.down) { destroy(); if (err_out) { *err_out = "failed binding ec_glm_d"; } return false; }
    if (k.has_ds) {
        gs.arena.down_scale = ggml_new_tensor_1d(arena_ctx_, k.t_ds, bcfg.max_ec_slots);
        ggml_set_name(gs.arena.down_scale, "ec_glm_ds");
        if (!gs.arena.down_scale ||
            ggml_backend_tensor_alloc(sbuf, gs.arena.down_scale, sc_base) != GGML_STATUS_SUCCESS) {
            destroy();
            if (err_out) { *err_out = "failed binding ec_glm_ds tail"; }
            return false;
        }
    }
    gs.arena.fused    = k.fused;
    gs.arena.capacity = bcfg.max_ec_slots;
    arena_            = gs.arena;
    arena_buf_        = sbuf;
    owns_arena_buf_   = false; // Owned exclusively by GlmElasticCoordinator.

    // Overflow-safe per-piece 64B-aligned staging buffer sized for one expert slice set.
    const size_t stg_sz = static_cast<size_t>(stg_u64);
    if (gpu_dev_) {
        ggml_backend_buffer_type_t host_buft = zwaan_backend_host_buffer_type(gpu_dev_);
        if (host_buft) {
            stage_buf_ = ggml_backend_buft_alloc_buffer(host_buft, stg_sz);
            if (stage_buf_) {
                stage_ptr_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(stage_buf_));
                stage_cap_ = stg_sz;
            }
        }
    }
    if (!stage_ptr_) {
        stage_fallback_.resize(stg_sz);
        stage_ptr_ = stage_fallback_.data();
        stage_cap_ = stg_sz;
    }

    slots_.reset(new SlotEntry[bcfg.max_ec_slots]);
    slots_count_ = static_cast<size_t>(bcfg.max_ec_slots);
    for (uint32_t j = 0; j < bcfg.max_ec_slots; ++j) {
        slots_[j].group_id = 0;
    }
    lookup_.reset(new std::atomic<int32_t>[total_lookup_entries_]);
    for (size_t i = 0; i < total_lookup_entries_; ++i) {
        lookup_[i].store(-1, std::memory_order_relaxed);
    }
    lfu_scores_.assign(total_lookup_entries_, 0.0f);
    lfu_last_decay_step_.assign(total_lookup_entries_, 0u);
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        in_flight_promo_.assign(total_lookup_entries_, 0);
    }

    // Immediate t=0 physical lease acquisition from GlmElasticCoordinator.
    std::vector<GlmChunkHandle> init_handles;
    if (initial_ec_slots > 0) {
        const GlmStatus gst = coord.borrow_ec_slots_bipolar(initial_ec_slots, 0, true, &init_handles);
        if (gst != GlmStatus::Ok) {
            destroy();
            if (err_out) { *err_out = std::string("initial bipolar EC lease failed: ") + glm_status_name(gst); }
            return false;
        }
    }
    gs.elastic_handles  = std::move(init_handles);
    const uint32_t init_cap = static_cast<uint32_t>(gs.elastic_handles.size());
    const uint64_t init_vram = static_cast<uint64_t>(init_cap) * frame.ec_slot_bytes;
    gs.capacity.store(init_cap, std::memory_order_release);
    gs.arena_vram_bytes.store(init_vram, std::memory_order_release);
    capacity_slots_.store(init_cap, std::memory_order_release);
    arena_vram_bytes_.store(init_vram, std::memory_order_release);
    resident_slots_.store(0u, std::memory_order_release);

    force_null_events_for_test_ = cfg.force_null_events_for_test;
    cancel_flag_.store(false, std::memory_order_release);
    attach_glm_coordinator(&coord);
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        sync_meta_and_shadow_after_resize();
    }
    if (gpu_dev_) {
        xfer_backend_ = ggml_backend_dev_init(gpu_dev_, nullptr);
        if (xfer_backend_) {
            owns_xfer_be_ = true;
        } else {
            xfer_backend_ = compute_backend_;
            owns_xfer_be_ = false;
        }
    } else {
        xfer_backend_ = compute_backend_;
        owns_xfer_be_ = false;
    }
    uint32_t pinned = 0;
    if (has_prof && (cfg.mode == ExpertCacheMode::Static || cfg.lfu_warm_start) && gs.main_cap.load(std::memory_order_acquire) > 0) {
        uint64_t max_prof_cnt = 1u;
        if (!prof.ranked_global.empty()) {
            const auto & [tl, te] = prof.ranked_global[0];
            if (tl < n_layers_ && te < n_experts_) {
                max_prof_cnt = std::max<uint64_t>(1u, prof.counts[static_cast<size_t>(tl) * n_experts_ + te]);
            }
        }
        for (const auto & [l_u16, e_u16] : prof.ranked_global) {
            if (pinned >= gs.main_cap.load(std::memory_order_acquire)) { break; }
            if (l_u16 >= n_layers_ || !raw_descs_[l_u16].valid || e_u16 >= layer_n_experts_[l_u16]) { continue; }
            const uint64_t cnt = prof.counts[static_cast<size_t>(l_u16) * n_experts_ + e_u16];
            if (cnt == 0) { break; }
            const uint32_t dst_slot = gs.slot_base + pinned;
            uint64_t bytes = 0;
            std::string cerr;
            if (!copy_expert_sync_on_backend(xfer_backend_, dst_slot, l_u16, e_u16, stage_ptr_, stage_cap_, bytes, &cerr)) {
                if (err_out) { *err_out = cerr; }
                break;
            }
            SlotEntry & s = slots_[dst_slot];
            s.layer.store(l_u16, std::memory_order_release);
            s.expert_id.store(e_u16, std::memory_order_release);
            s.last_use_step = 0;
            s.last_promo_step = 0;
            const size_t idx = pair_index(l_u16, e_u16);
            lookup_[idx].store(static_cast<int32_t>(dst_slot), std::memory_order_release);
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
            if (cfg.mode == ExpertCacheMode::Lfu) {
                const float norm = static_cast<float>(cnt) / static_cast<float>(max_prof_cnt);
                lfu_scores_[idx] = std::max(1.0f, static_cast<float>(cfg.lfu_min_admit_score) * (1.0f + norm));
                lfu_last_decay_step_[idx] = 0u;
            }
            gs.resident_slots.fetch_add(1u, std::memory_order_acq_rel);
            pinned++;
        }
        if (pinned > 0) { ggml_backend_synchronize(xfer_backend_); }
    }
    pinned_on_load_ = pinned;
    resident_slots_.store(pinned, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        rebuild_free_slots_locked();
    }
    fail_next_promo_.store(cfg.fail_next_promo_for_test, std::memory_order_release);
    if (gpu_dev_) {
        size_t pf = 0, pt = 0;
        ggml_backend_dev_memory(gpu_dev_, &pf, &pt);
        post_init_free_vram_bytes_ = static_cast<uint64_t>(pf);
    }
    if (cfg.mode == ExpertCacheMode::Lfu) {
        start_promoter();
    }
    arena_generation_.fetch_add(1u, std::memory_order_acq_rel);
    status_reason_.store("admitted_bipolar_physical", std::memory_order_release);
    active_.store(true, std::memory_order_release);
    return true;
}

} // namespace zwaan::native
