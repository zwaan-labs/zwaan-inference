// Zwaan Native Expert Residency Cache (Z6.2 Phases A, B, D).
//
// Zero llama.cpp dependencies (pure libggml backend + event APIs + C++17 stdlib).
// Stores cached routed experts in ONE contiguous device-side SoA arena:
//   - fused:    [arena_gate_up, arena_down, (optional arena_down_scale)]
//   - separate: [arena_gate, arena_up, arena_down, (optional arena_down_scale)]
//
// Copies raw un-repacked GGUF expert slices (never CPU_REPACK scrambled buffers).
// Background single promoter thread handles Evicting -> Promoting -> Ready
// asynchronously over a dedicated GGML transfer stream using explicit device events.

#include "zwaan_backend.h"
#include "zwaan_expert_cache.h"
#include "zwaan_repack_loader.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace zwaan::native {

namespace {

inline uint64_t now_us_ec() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline bool checked_align_up_u64(uint64_t v, uint64_t align, uint64_t & out) {
    if (align <= 1) { out = v; return true; }
    const uint64_t r = v % align;
    if (r == 0) { out = v; return true; }
    const uint64_t pad = align - r;
    if (v > std::numeric_limits<uint64_t>::max() - pad) { return false; }
    out = v + pad;
    return true;
}

inline bool checked_mul_u64_ec(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

} // namespace

ExpertCache::~ExpertCache() {
    destroy();
}

void ExpertCache::destroy() {
    stop_promoter();
    if (compute_backend_) {
        ggml_backend_synchronize(compute_backend_);
    }
    if (xfer_backend_ && xfer_backend_ != compute_backend_) {
        ggml_backend_synchronize(xfer_backend_);
    }
    free_arena();
    if (stage_buf_) {
        ggml_backend_buffer_free(stage_buf_);
        stage_buf_ = nullptr;
    }
    stage_ptr_ = nullptr;
    stage_cap_ = 0;
    stage_fallback_.clear();
    stage_fallback_.shrink_to_fit();
    if (owns_xfer_be_ && xfer_backend_) {
        ggml_backend_free(xfer_backend_);
    }
    xfer_backend_ = nullptr;
    owns_xfer_be_ = false;
    compute_backend_ = nullptr;
    gpu_dev_ = nullptr;
    model_ = nullptr;
    raw_descs_.clear();
    lookup_.reset();
    lfu_scores_.clear();
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        in_flight_promo_.clear();
    }
    active_.store(false, std::memory_order_release);
    n_layers_ = 0;
    n_experts_ = 0;
    status_reason_.store("disabled", std::memory_order_release);
    resident_slots_.store(0, std::memory_order_release);
}

void ExpertCache::reset_stats() {
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);
    all_k_hits_.store(0, std::memory_order_relaxed);
    partial_hits_.store(0, std::memory_order_relaxed);
    zero_hits_.store(0, std::memory_order_relaxed);
    promos_enq_.store(0, std::memory_order_relaxed);
    promos_done_.store(0, std::memory_order_relaxed);
    promos_fail_.store(0, std::memory_order_relaxed);
    promos_busy_.store(0, std::memory_order_relaxed);
    evictions_.store(0, std::memory_order_relaxed);
    promo_bytes_.store(0, std::memory_order_relaxed);
    promo_dma_us_.store(0, std::memory_order_relaxed);
    promo_wait_evict_us_.store(0, std::memory_order_relaxed);
    null_event_sync_fallbacks_.store(0, std::memory_order_relaxed);
    vram_pressure_shrinks_.store(0, std::memory_order_relaxed);
    tokens_obs_.store(0, std::memory_order_relaxed);
}

bool ExpertCache::read_raw_slice(
        const TensorDesc & td,
        uint64_t           offset_in_tensor,
        uint64_t           nbytes,
        uint8_t *          dst) const {
    if (!model_ || !dst || nbytes == 0) { return false; }
    return model_->gguf().read_tensor_slice(td, offset_in_tensor, nbytes, dst).ok();
}

void ExpertCache::free_arena() {
    const bool had_arena = (slots_ != nullptr || arena_ctx_ != nullptr || arena_buf_ != nullptr);
    if (slots_) {
        for (size_t i = 0; i < slots_count_; ++i) {
            if (slots_[i].ready_event) {
                ggml_backend_event_free(slots_[i].ready_event);
                slots_[i].ready_event = nullptr;
            }
            if (slots_[i].use_event) {
                ggml_backend_event_free(slots_[i].use_event);
                slots_[i].use_event = nullptr;
            }
            slots_[i].last_use_event = nullptr;
        }
        slots_.reset();
    }
    slots_count_ = 0;
    if (arena_ctx_) {
        ggml_free(arena_ctx_);
        arena_ctx_ = nullptr;
    }
    if (arena_buf_) {
        ggml_backend_buffer_free(arena_buf_);
        arena_buf_ = nullptr;
    }
    arena_ = ExpertArenaTensors{};
    capacity_slots_.store(0, std::memory_order_release);
    arena_vram_bytes_.store(0, std::memory_order_release);
    resident_slots_.store(0, std::memory_order_release);
    if (had_arena) {
        arena_generation_.fetch_add(1, std::memory_order_acq_rel);
    }
}

bool ExpertCache::allocate_arena(uint32_t slots, std::string * err_out) {
    free_arena();
    if (slots == 0 || !gpu_dev_ || !model_) { return true; }
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    if (!gpu_buft) {
        if (err_out) { *err_out = "null GPU buffer type for expert cache"; }
        return false;
    }
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(gpu_buft), 32);

    // Reference tensor metadata from first valid MoE layer.
    const Qwen2LayerWeights * ref_lw = nullptr;
    for (size_t il = 0; il < raw_descs_.size(); ++il) {
        if (raw_descs_[il].valid) { ref_lw = &model_->layers()[il]; break; }
    }
    if (!ref_lw) {
        if (err_out) { *err_out = "no valid MoE layer found for expert cache arena"; }
        return false;
    }
    const bool fused = (ref_lw->ffn_gate_up_exps != nullptr);
    const size_t meta_sz = ggml_tensor_overhead() * 8 + 1024;
    ggml_init_params gp{meta_sz, nullptr, true};
    arena_ctx_ = ggml_init(gp);
    if (!arena_ctx_) {
        if (err_out) { *err_out = "ggml_init failed for expert cache arena"; }
        return false;
    }
    ggml_tensor * t_gu = nullptr;
    ggml_tensor * t_g  = nullptr;
    ggml_tensor * t_u  = nullptr;
    if (fused) {
        t_gu = ggml_new_tensor_3d(arena_ctx_, ref_lw->ffn_gate_up_exps->type,
                                  ref_lw->ffn_gate_up_exps->ne[0], ref_lw->ffn_gate_up_exps->ne[1], slots);
        ggml_set_name(t_gu, "ec_arena_gu");
    } else {
        t_g = ggml_new_tensor_3d(arena_ctx_, ref_lw->ffn_gate_exps->type,
                                 ref_lw->ffn_gate_exps->ne[0], ref_lw->ffn_gate_exps->ne[1], slots);
        t_u = ggml_new_tensor_3d(arena_ctx_, ref_lw->ffn_up_exps->type,
                                 ref_lw->ffn_up_exps->ne[0], ref_lw->ffn_up_exps->ne[1], slots);
        ggml_set_name(t_g, "ec_arena_g");
        ggml_set_name(t_u, "ec_arena_u");
    }
    ggml_tensor * t_d = ggml_new_tensor_3d(arena_ctx_, ref_lw->ffn_down_exps->type,
                                           ref_lw->ffn_down_exps->ne[0], ref_lw->ffn_down_exps->ne[1], slots);
    ggml_set_name(t_d, "ec_arena_d");
    ggml_tensor * t_ds = nullptr;
    if (ref_lw->ffn_down_exps_s != nullptr) {
        t_ds = ggml_new_tensor_1d(arena_ctx_, ref_lw->ffn_down_exps_s->type, slots);
        ggml_set_name(t_ds, "ec_arena_ds");
    }

    uint64_t total_sz = 0;
    uint64_t off_gu = 0, off_g = 0, off_u = 0, off_d = 0, off_ds = 0;
    auto place = [&](ggml_tensor * t, uint64_t & out_off) -> bool {
        if (!t) { return true; }
        const uint64_t sz = static_cast<uint64_t>(ggml_backend_buft_get_alloc_size(gpu_buft, t));
        if (!checked_align_up_u64(total_sz, align, out_off)) { return false; }
        if (out_off > std::numeric_limits<uint64_t>::max() - sz) { return false; }
        total_sz = out_off + sz;
        return true;
    };
    if (!place(t_gu, off_gu) || !place(t_g, off_g) || !place(t_u, off_u) ||
        !place(t_d, off_d) || !place(t_ds, off_ds) ||
        !checked_align_up_u64(total_sz, align, total_sz)) {
        free_arena();
        if (err_out) { *err_out = "expert cache arena size overflow"; }
        return false;
    }

    const size_t buft_max = ggml_backend_buft_get_max_size(gpu_buft);
    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(gpu_dev_, &dev_free, &dev_total);
    if (total_sz > static_cast<uint64_t>(buft_max) ||
        (dev_total > 0 && total_sz > static_cast<uint64_t>(dev_total))) {
        free_arena();
        if (err_out) {
            *err_out = "requested expert cache arena (" + std::to_string(total_sz >> 20) +
                       " MiB) exceeds device/buffer capacity";
        }
        return false;
    }

    arena_buf_ = ggml_backend_buft_alloc_buffer(gpu_buft, static_cast<size_t>(total_sz));
    if (!arena_buf_) {
        free_arena();
        if (err_out) { *err_out = "failed to allocate GPU expert cache arena (" + std::to_string(total_sz >> 20) + " MiB)"; }
        return false;
    }
    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(arena_buf_));
    auto bind = [&](ggml_tensor * t, uint64_t off) -> bool {
        return !t || ggml_backend_tensor_alloc(arena_buf_, t, base + off) == GGML_STATUS_SUCCESS;
    };
    if (!bind(t_gu, off_gu) || !bind(t_g, off_g) || !bind(t_u, off_u) ||
        !bind(t_d, off_d) || !bind(t_ds, off_ds)) {
        free_arena();
        if (err_out) { *err_out = "failed to bind expert cache arena tensors"; }
        return false;
    }

    arena_.gate_up    = t_gu;
    arena_.gate       = t_g;
    arena_.up         = t_u;
    arena_.down       = t_d;
    arena_.down_scale = t_ds;
    arena_.fused      = fused;
    arena_.capacity   = slots;
    capacity_slots_.store(slots, std::memory_order_release);
    arena_vram_bytes_.store(static_cast<uint64_t>(ggml_backend_buffer_get_size(arena_buf_)), std::memory_order_release);

    slots_.reset(new SlotEntry[slots]);
    slots_count_ = slots;
    for (uint32_t i = 0; i < slots; ++i) {
        if (!force_null_events_for_test_) {
            slots_[i].ready_event = ggml_backend_event_new(gpu_dev_);
            slots_[i].use_event   = ggml_backend_event_new(gpu_dev_);
        }
    }
    arena_generation_.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

bool ExpertCache::copy_expert_sync_on_backend(
        ggml_backend_t  be,
        uint32_t        slot,
        int32_t         layer,
        int32_t         expert_id,
        uint8_t *       stage_ptr,
        size_t          stage_cap,
        uint64_t &      bytes_out,
        std::string *   err_out,
        bool            sync_after) {
    bytes_out = 0;
    if (!be || layer < 0 || static_cast<size_t>(layer) >= raw_descs_.size() ||
        expert_id < 0 || static_cast<uint32_t>(expert_id) >= n_experts_ || slot >= arena_.capacity) {
        if (err_out) { *err_out = "invalid expert copy indices"; }
        return false;
    }
    const auto & ld = raw_descs_[static_cast<size_t>(layer)];
    if (!ld.valid) {
        if (err_out) { *err_out = "layer has no raw expert descriptors"; }
        return false;
    }
    const uint64_t ei = static_cast<uint64_t>(expert_id);
    const uint64_t si = static_cast<uint64_t>(slot);
    uint64_t stage_off = 0;
    auto copy_3d = [&](const TensorDesc * td, ggml_tensor * dst, uint64_t slice_bytes) -> bool {
        if (!td || !dst) { return true; }
        uint64_t off = 0;
        if (!checked_align_up_u64(stage_off, 64u, off) || off > stage_cap || slice_bytes > stage_cap - off) {
            return false;
        }
        uint8_t * ptr = stage_ptr + off;
        if (!read_raw_slice(*td, ei * slice_bytes, slice_bytes, ptr)) { return false; }
        ggml_backend_tensor_set_async(be, dst, ptr, static_cast<size_t>(si * dst->nb[2]), static_cast<size_t>(slice_bytes));
        stage_off = off + slice_bytes;
        bytes_out += slice_bytes;
        return true;
    };
    if (arena_.fused) {
        if (!copy_3d(ld.gate_up, arena_.gate_up, gu_bytes_)) {
            if (err_out) { *err_out = "failed reading gate_up expert slice"; }
            return false;
        }
    } else {
        if (!copy_3d(ld.gate, arena_.gate, g_bytes_) || !copy_3d(ld.up, arena_.up, u_bytes_)) {
            if (err_out) { *err_out = "failed reading gate/up expert slice"; }
            return false;
        }
    }
    if (!copy_3d(ld.down, arena_.down, d_bytes_)) {
        if (err_out) { *err_out = "failed reading down expert slice"; }
        return false;
    }
    if (ld.down_scale && arena_.down_scale) {
        uint64_t off = 0;
        if (!checked_align_up_u64(stage_off, 64u, off) || off > stage_cap || ds_bytes_ > stage_cap - off ||
            !read_raw_slice(*ld.down_scale, ei * ds_bytes_, ds_bytes_, stage_ptr + off)) {
            if (err_out) { *err_out = "failed reading down_scale expert slice"; }
            return false;
        }
        ggml_backend_tensor_set_async(be, arena_.down_scale, stage_ptr + off,
                                      static_cast<size_t>(si * ds_bytes_), static_cast<size_t>(ds_bytes_));
        stage_off = off + ds_bytes_;
        bytes_out += ds_bytes_;
    }
    // Wait for queued async H2D reads from staging before caller reuses stage_ptr on next expert.
    if (sync_after) {
        ggml_backend_synchronize(be);
    }
    return true;
}

bool ExpertCache::init(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            compute_backend,
        const ExpertCacheConfig & cfg,
        std::string *             err_out) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) {
        if (err_out) { *err_out = "concurrent decode-thread ownership violation in ExpertCache::init"; }
        return false;
    }
    destroy();
    cfg_ = cfg;
    if (cfg.mode == ExpertCacheMode::Off) {
        status_reason_.store("disabled", std::memory_order_release);
        return true;
    }
    const auto & arch = model.arch();
    if (!gpu_dev || !compute_backend || !arch.moe.enabled || arch.moe.n_expert <= 0 || arch.n_layers <= 0) {
        status_reason_.store("unsupported_model_or_backend", std::memory_order_release);
        return true;
    }
    model_           = &model;
    gpu_dev_         = gpu_dev;
    compute_backend_ = compute_backend;
    n_layers_        = static_cast<uint32_t>(arch.n_layers);
    n_experts_       = static_cast<uint32_t>(arch.moe.n_expert);

    // Inspect raw GGUF tensor descriptors and verify uniform expert shape across all MoE layers.
    raw_descs_.assign(n_layers_, {});
    bool ref_set = false;
    bool fused = false;
    ggml_type t_gu = GGML_TYPE_F32, t_g = GGML_TYPE_F32, t_u = GGML_TYPE_F32, t_d = GGML_TYPE_F32, t_ds = GGML_TYPE_F32;
    int64_t ne_gu0 = 0, ne_gu1 = 0, ne_g0 = 0, ne_g1 = 0, ne_u0 = 0, ne_u1 = 0, ne_d0 = 0, ne_d1 = 0;
    bool has_ds = false;
    uint32_t n_moe_layers = 0;
    for (uint32_t il = 0; il < n_layers_; ++il) {
        const auto & lw = model.layers()[il];
        if (!lw.ffn_gate_inp || !lw.ffn_down_exps) { continue; }
        const std::string p = "blk." + std::to_string(il) + ".";
        LayerRawExpertDesc ld{};
        const bool l_fused = (lw.ffn_gate_up_exps != nullptr);
        if (l_fused) {
            ld.gate_up = model.gguf().find_tensor(p + "ffn_gate_up_exps.weight");
            if (!ld.gate_up || lw.ffn_gate_up_exps->ne[2] != n_experts_) {
                status_reason_.store("missing_raw_expert_desc", std::memory_order_release);
                return true;
            }
            if (ref_set && (!fused || lw.ffn_gate_up_exps->type != t_gu ||
                            lw.ffn_gate_up_exps->ne[0] != ne_gu0 || lw.ffn_gate_up_exps->ne[1] != ne_gu1)) {
                status_reason_.store("non_uniform_expert_shapes", std::memory_order_release);
                return true;
            }
            if (!ref_set) {
                fused = true;
                t_gu = lw.ffn_gate_up_exps->type;
                ne_gu0 = lw.ffn_gate_up_exps->ne[0];
                ne_gu1 = lw.ffn_gate_up_exps->ne[1];
                gu_bytes_ = static_cast<uint64_t>(lw.ffn_gate_up_exps->nb[2]);
            }
            ld.gu_stride = gu_bytes_;
            if (static_cast<uint64_t>(ld.gate_up->nbytes) != gu_bytes_ * n_experts_) {
                status_reason_.store("non_contiguous_expert_tensor", std::memory_order_release);
                return true;
            }
        } else {
            ld.gate = model.gguf().find_tensor(p + "ffn_gate_exps.weight");
            ld.up   = model.gguf().find_tensor(p + "ffn_up_exps.weight");
            if (!ld.gate || !ld.up || !lw.ffn_gate_exps || !lw.ffn_up_exps ||
                lw.ffn_gate_exps->ne[2] != n_experts_ || lw.ffn_up_exps->ne[2] != n_experts_) {
                status_reason_.store("missing_raw_expert_desc", std::memory_order_release);
                return true;
            }
            if (ref_set && (fused || lw.ffn_gate_exps->type != t_g || lw.ffn_up_exps->type != t_u ||
                            lw.ffn_gate_exps->ne[0] != ne_g0 || lw.ffn_gate_exps->ne[1] != ne_g1 ||
                            lw.ffn_up_exps->ne[0] != ne_u0 || lw.ffn_up_exps->ne[1] != ne_u1)) {
                status_reason_.store("non_uniform_expert_shapes", std::memory_order_release);
                return true;
            }
            if (!ref_set) {
                fused = false;
                t_g = lw.ffn_gate_exps->type;
                t_u = lw.ffn_up_exps->type;
                ne_g0 = lw.ffn_gate_exps->ne[0]; ne_g1 = lw.ffn_gate_exps->ne[1];
                ne_u0 = lw.ffn_up_exps->ne[0];   ne_u1 = lw.ffn_up_exps->ne[1];
                g_bytes_ = static_cast<uint64_t>(lw.ffn_gate_exps->nb[2]);
                u_bytes_ = static_cast<uint64_t>(lw.ffn_up_exps->nb[2]);
            }
            ld.g_stride = g_bytes_;
            ld.u_stride = u_bytes_;
            if (static_cast<uint64_t>(ld.gate->nbytes) != g_bytes_ * n_experts_ ||
                static_cast<uint64_t>(ld.up->nbytes) != u_bytes_ * n_experts_) {
                status_reason_.store("non_contiguous_expert_tensor", std::memory_order_release);
                return true;
            }
        }
        ld.down = model.gguf().find_tensor(p + "ffn_down_exps.weight");
        if (!ld.down || lw.ffn_down_exps->ne[2] != n_experts_) {
            status_reason_.store("missing_raw_expert_desc", std::memory_order_release);
            return true;
        }
        if (ref_set && (lw.ffn_down_exps->type != t_d || lw.ffn_down_exps->ne[0] != ne_d0 ||
                        lw.ffn_down_exps->ne[1] != ne_d1 || (lw.ffn_down_exps_s != nullptr) != has_ds)) {
            status_reason_.store("non_uniform_expert_shapes", std::memory_order_release);
            return true;
        }
        if (!ref_set) {
            t_d = lw.ffn_down_exps->type;
            ne_d0 = lw.ffn_down_exps->ne[0];
            ne_d1 = lw.ffn_down_exps->ne[1];
            d_bytes_ = static_cast<uint64_t>(lw.ffn_down_exps->nb[2]);
            has_ds = (lw.ffn_down_exps_s != nullptr);
            if (has_ds) {
                t_ds = lw.ffn_down_exps_s->type;
                ds_bytes_ = static_cast<uint64_t>(ggml_type_size(t_ds));
            }
            ref_set = true;
        }
        ld.d_stride = d_bytes_;
        if (static_cast<uint64_t>(ld.down->nbytes) != d_bytes_ * n_experts_) {
            status_reason_.store("non_contiguous_expert_tensor", std::memory_order_release);
            return true;
        }
        if (has_ds) {
            ld.down_scale = model.gguf().find_tensor(p + "ffn_down_exps.scale");
            if (!ld.down_scale || static_cast<uint64_t>(ld.down_scale->nbytes) != ds_bytes_ * n_experts_) {
                status_reason_.store("missing_raw_expert_scale", std::memory_order_release);
                return true;
            }
            ld.ds_stride = ds_bytes_;
        }
        // Only cache layers whose routed experts are actually on CPU host memory.
        if (lw.ffn_down_exps->buffer && !is_host_or_cpu_repack_buffer(lw.ffn_down_exps->buffer)) {
            status_reason_.store("experts_already_on_gpu", std::memory_order_release);
            return true;
        }
        ld.valid = true;
        raw_descs_[il] = ld;
        n_moe_layers++;
    }
    if (n_moe_layers == 0 || !ref_set) {
        status_reason_.store("no_cpu_moe_layers", std::memory_order_release);
        return true;
    }

    slot_bytes_ = (fused ? gu_bytes_ : (g_bytes_ + u_bytes_)) + d_bytes_ + ds_bytes_;
    uint64_t total_model_exp = 0;
    if (!checked_mul_u64_ec(n_moe_layers, n_experts_, total_model_exp)) {
        status_reason_.store("size_overflow", std::memory_order_release);
        return true;
    }

    // Load optional ARGETRC v1 calibration trace before VRAM allocation so invalid/mismatched profiles
    // fail closed consistently (active()==false, CPU fallback) across both Static and Lfu modes.
    ArgetrcProfile prof{};
    bool has_prof = false;
    if (!cfg.profile_path.empty()) {
        std::string perr;
        if (!load_argetrc_v1_profile(cfg.profile_path, n_layers_, n_experts_, cfg.expected_fingerprint, prof, &perr)) {
            status_reason_.store("profile_rejected", std::memory_order_release);
            if (err_out) { *err_out = perr; }
            return true;
        }
        has_prof = true;
    } else if (cfg.mode == ExpertCacheMode::Static) {
        // Without a trace, fail closed cleanly (never invent fake pinning rankings).
        status_reason_.store("missing_static_profile", std::memory_order_release);
        return true;
    }

    // Compute live runtime cache budget from post-model, post-KV, post-workspace free VRAM.
    // Separated from CPU_REPACK admission: ExpertCache allocates GPU VRAM + one small pinned
    // staging buffer (~3-6 MiB), not multi-GiB anonymous host RAM.
    const uint64_t piece_sum = (fused ? gu_bytes_ : (g_bytes_ + u_bytes_)) + d_bytes_ + ds_bytes_ + 256u;
    const size_t stg_sz = static_cast<size_t>(((piece_sum + 4095u) / 4096u) * 4096u);
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(gpu_dev_, &free_vram, &total_vram);
    ZwaanHostMemorySnapshot hsnap = zwaan_probe_host_memory();
    ZwaanPressureLevel ec_pressure = evaluate_expert_cache_host_pressure(hsnap, static_cast<uint64_t>(stg_sz));
    if (ec_pressure == ZWAAN_PRESSURE_CRITICAL && hsnap.psi_available && hsnap.psi_totals_available) {
        ZwaanHostMemorySnapshot no_psi = hsnap;
        no_psi.psi_available = false;
        if (evaluate_expert_cache_host_pressure(no_psi, static_cast<uint64_t>(stg_sz)) != ZWAAN_PRESSURE_CRITICAL) {
            const auto t_psi0 = std::chrono::steady_clock::now();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const uint64_t elapsed_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_psi0).count());
            const ZwaanHostMemorySnapshot after = zwaan_probe_host_memory();
            (void) zwaan_apply_instantaneous_psi_window(hsnap, after, elapsed_us);
            ec_pressure = evaluate_expert_cache_host_pressure(hsnap, static_cast<uint64_t>(stg_sz));
        }
    }
    ExpertCacheBudgetInput bin{};
    bin.free_vram_bytes         = static_cast<uint64_t>(free_vram);
    bin.total_vram_bytes        = static_cast<uint64_t>(total_vram);
    bin.extra_ws_reserved_bytes = cfg.extra_ws_reserved_bytes;
    bin.kv_growth_reserve_bytes = cfg.kv_growth_reserve_bytes;
    bin.device_staging_bytes    = 0;
    bin.vram_reserve_bytes      = cfg.vram_reserve_bytes;
    bin.single_expert_bytes     = slot_bytes_;
    bin.total_model_experts     = static_cast<uint32_t>(std::min<uint64_t>(total_model_exp, UINT32_MAX));
    bin.max_slots_cap           = cfg.max_slots_cap;
    bin.alloc_overhead_frac     = cfg.alloc_overhead_frac;
    bin.host_pressure           = ec_pressure;
    const ExpertCacheBudget budget = compute_expert_cache_budget(bin);
    gross_budget_ = budget.gross_available_bytes;
    net_budget_   = budget.net_available_bytes;
    if (budget.admitted_slots == 0) {
        status_reason_.store(budget.reason, std::memory_order_release);
        return true;
    }

    force_null_events_for_test_ = cfg.force_null_events_for_test;
    cancel_flag_.store(false, std::memory_order_release);

    // Allocate one pinned host staging buffer holding one complete expert with 64B piece alignment
    // (~3.19 MiB on Gemma-4-26B) so gate/up/down/scale async H2D DMAs never overlap in staging.
    ggml_backend_buffer_type_t host_buft = zwaan_backend_host_buffer_type(gpu_dev_);
    if (host_buft) {
        stage_buf_ = ggml_backend_buft_alloc_buffer(host_buft, stg_sz);
        if (stage_buf_) {
            stage_ptr_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(stage_buf_));
            stage_cap_ = stg_sz;
        }
    }
    if (!stage_ptr_) {
        stage_fallback_.resize(stg_sz);
        stage_ptr_ = stage_fallback_.data();
        stage_cap_ = stg_sz;
    }

    std::string aerr;
    if (!allocate_arena(budget.admitted_slots, &aerr)) {
        if (err_out) { *err_out = aerr; }
        destroy();
        status_reason_.store("arena_alloc_failed", std::memory_order_release);
        return true; // fail closed to CPU fallback rather than crashing runner create
    }

    // Create dedicated transfer stream for Phase D background promotion DMA.
    xfer_backend_ = ggml_backend_dev_init(gpu_dev_, nullptr);
    if (xfer_backend_) {
        owns_xfer_be_ = true;
    } else {
        xfer_backend_ = compute_backend_;
        owns_xfer_be_ = false;
    }

    const size_t total_pairs = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
    lookup_.reset(new std::atomic<int32_t>[total_pairs]);
    for (size_t i = 0; i < total_pairs; ++i) {
        lookup_[i].store(-1, std::memory_order_relaxed);
    }
    lfu_scores_.assign(total_pairs, 0.0f);
    lfu_last_decay_step_.assign(total_pairs, 0u);
    victim_scan_cursor_ = 0u;
    shadow_slots_ = (cfg.shadow_scratch_slots > 0u && arena_.capacity > 1u)
        ? std::min<uint32_t>(cfg.shadow_scratch_slots, arena_.capacity - 1u)
        : 0u;
    shadow_cursor_ = 0u;
    if (cfg.meta_controller_enabled) {
        ExpertCacheControlBounds b{};
        b.max_capacity_slots = arena_.capacity - shadow_slots_;
        meta_ctrl_ = MetaAdaptiveExpertController(cfg.meta_overrides, b);
    }
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        in_flight_promo_.assign(total_pairs, 0);
    }

    // Pin global top-ranked experts from calibration trace (static or warm-start LFU).
    const uint64_t t_pin0 = now_us_ec();
    uint32_t pinned = 0;
    const uint32_t pin_limit = arena_.capacity - shadow_slots_;
    uint64_t max_prof_cnt = 1u;
    if (has_prof && !prof.ranked_global.empty()) {
        const auto & [tl, te] = prof.ranked_global[0];
        if (tl < n_layers_ && te < n_experts_) {
            max_prof_cnt = std::max<uint64_t>(1u, prof.counts[static_cast<size_t>(tl) * n_experts_ + te]);
        }
    }
    if (has_prof && (cfg.mode == ExpertCacheMode::Static || cfg.lfu_warm_start)) {
        for (const auto & [l_u16, e_u16] : prof.ranked_global) {
            if (pinned >= pin_limit) { break; }
            if (l_u16 >= n_layers_ || !raw_descs_[l_u16].valid || e_u16 >= n_experts_) { continue; }
            const uint64_t cnt = prof.counts[static_cast<size_t>(l_u16) * n_experts_ + e_u16];
            if (cnt == 0) { break; }
            uint64_t bytes = 0;
            std::string cerr;
            if (!copy_expert_sync_on_backend(xfer_backend_, pinned, l_u16, e_u16, stage_ptr_, stage_cap_, bytes, &cerr)) {
                if (err_out) { *err_out = cerr; }
                break;
            }
            SlotEntry & s = slots_[pinned];
            s.layer = l_u16;
            s.expert_id = e_u16;
            s.last_use_step = 0;
            s.last_promo_step = 0;
            const size_t idx = static_cast<size_t>(l_u16) * n_experts_ + e_u16;
            lookup_[idx].store(static_cast<int32_t>(pinned), std::memory_order_release);
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
            if (cfg.mode == ExpertCacheMode::Lfu) {
                // Z10B-14 (P2): rank/count-normalized warm-start score (replaces flat 2.0f) so
                // genuinely hotter profile experts stay protected over borderline tail pins.
                const float norm = static_cast<float>(cnt) / static_cast<float>(max_prof_cnt);
                lfu_scores_[idx] = std::max(1.0f, static_cast<float>(cfg.lfu_min_admit_score) * (1.0f + norm));
                lfu_last_decay_step_[idx] = 0u;
            }
            pinned++;
        }
        if (pinned > 0) {
            ggml_backend_synchronize(xfer_backend_);
        }
    }
    pinned_on_load_ = pinned;
    resident_slots_.store(pinned, std::memory_order_release);
    load_pin_ms_ = static_cast<double>(now_us_ec() - t_pin0) / 1000.0;
    fail_next_promo_.store(cfg.fail_next_promo_for_test, std::memory_order_release);

    if (cfg.mode == ExpertCacheMode::Lfu) {
        start_promoter();
    }
    status_reason_.store(budget.reason, std::memory_order_release);
    active_.store(true, std::memory_order_release);
    return true;
}

int32_t ExpertCache::lookup_and_acquire(int32_t layer, int32_t expert_id, bool acquire) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return -1; }
    if (!active_.load(std::memory_order_acquire) || layer < 0 || static_cast<uint32_t>(layer) >= n_layers_ ||
        expert_id < 0 || static_cast<uint32_t>(expert_id) >= n_experts_) {
        return -1;
    }
    const int32_t slot = lookup_[static_cast<size_t>(layer) * n_experts_ + static_cast<uint32_t>(expert_id)].load(std::memory_order_acquire);
    if (slot < 0 || static_cast<size_t>(slot) >= slots_count_) { return -1; }
    SlotEntry & s = slots_[static_cast<size_t>(slot)];
    if (!acquire) {
        const auto st = static_cast<ExpertSlotState>(s.state.load(std::memory_order_acquire));
        return ((st == ExpertSlotState::Ready || st == ExpertSlotState::InUse) &&
                s.layer == layer && s.expert_id == expert_id) ? slot : -1;
    }
    s.refcount.fetch_add(1, std::memory_order_acq_rel);
    uint8_t cur = s.state.load(std::memory_order_acquire);
    while (cur == static_cast<uint8_t>(ExpertSlotState::Ready)) {
        if (s.state.compare_exchange_weak(
                cur, static_cast<uint8_t>(ExpertSlotState::InUse),
                std::memory_order_acq_rel, std::memory_order_acquire)) {
            cur = static_cast<uint8_t>(ExpertSlotState::InUse);
            break;
        }
    }
    if (cur != static_cast<uint8_t>(ExpertSlotState::InUse) ||
        s.layer != layer || s.expert_id != expert_id) {
        const uint32_t prev = s.refcount.fetch_sub(1, std::memory_order_acq_rel);
        if (prev == 1u && cur == static_cast<uint8_t>(ExpertSlotState::InUse)) {
            uint8_t exp_inuse = static_cast<uint8_t>(ExpertSlotState::InUse);
            s.state.compare_exchange_strong(
                exp_inuse, static_cast<uint8_t>(ExpertSlotState::Ready),
                std::memory_order_release, std::memory_order_relaxed);
        }
        return -1;
    }
    return slot;
}

void ExpertCache::release_acquired_slots(
        const int32_t *      slots,
        int32_t              n_slots,
        ggml_backend_event_t use_event,
        uint64_t             step,
        bool                 gpu_work_submitted) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return; }
    if (!active_.load(std::memory_order_acquire) || !slots || n_slots <= 0) { return; }
    for (int32_t i = 0; i < n_slots; ++i) {
        const int32_t si = slots[i];
        if (si < 0 || static_cast<size_t>(si) >= slots_count_) { continue; }
        SlotEntry & s = slots_[static_cast<size_t>(si)];
        s.last_use_step = step;
        if (gpu_work_submitted) {
            if (s.use_event && compute_backend_) {
                ggml_backend_event_record(s.use_event, compute_backend_);
                s.last_use_event = nullptr;
                s.needs_compute_sync.store(false, std::memory_order_relaxed);
                s.use_pending.store(true, std::memory_order_release);
            } else if (use_event) {
                s.last_use_event = use_event;
                s.needs_compute_sync.store(false, std::memory_order_relaxed);
                s.use_pending.store(true, std::memory_order_release);
            } else {
                // Fail-closed synchronization fallback when backend event creation failed/unavailable.
                s.last_use_event = nullptr;
                s.needs_compute_sync.store(true, std::memory_order_relaxed);
                s.use_pending.store(true, std::memory_order_release);
            }
        }
        const uint32_t prev = s.refcount.fetch_sub(1, std::memory_order_acq_rel);
        if (prev == 1u) {
            uint8_t expected = static_cast<uint8_t>(ExpertSlotState::InUse);
            if (s.state.compare_exchange_strong(
                    expected, static_cast<uint8_t>(ExpertSlotState::Ready),
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                if (s.refcount.load(std::memory_order_acquire) != 0) {
                    uint8_t exp_r = static_cast<uint8_t>(ExpertSlotState::Ready);
                    s.state.compare_exchange_strong(
                        exp_r, static_cast<uint8_t>(ExpertSlotState::InUse),
                        std::memory_order_release, std::memory_order_relaxed);
                }
            }
        }
    }
}

ExpertCacheStats ExpertCache::stats() const {
    ExpertCacheStats st{};
    st.active = active_.load(std::memory_order_acquire);
    st.mode = cfg_.mode;
    st.status_reason = status_reason_.load(std::memory_order_acquire);
    st.capacity_slots = capacity_slots_.load(std::memory_order_acquire);
    st.resident_slots = resident_slots_.load(std::memory_order_acquire);
    st.pinned_on_load = pinned_on_load_;
    st.arena_vram_bytes = arena_vram_bytes_.load(std::memory_order_acquire);
    st.staging_host_bytes = static_cast<uint64_t>(stage_cap_);
    st.single_expert_bytes = slot_bytes_;
    st.gross_budget_bytes = gross_budget_;
    st.net_budget_bytes = net_budget_;
    st.load_pin_ms = load_pin_ms_;
    st.hits = hits_.load(std::memory_order_relaxed);
    st.misses = misses_.load(std::memory_order_relaxed);
    st.all_k_hit_layers = all_k_hits_.load(std::memory_order_relaxed);
    st.partial_hit_layers = partial_hits_.load(std::memory_order_relaxed);
    st.zero_hit_layers = zero_hits_.load(std::memory_order_relaxed);
    st.promotions_enqueued = promos_enq_.load(std::memory_order_relaxed);
    st.promotions_completed = promos_done_.load(std::memory_order_relaxed);
    st.promotions_failed = promos_fail_.load(std::memory_order_relaxed);
    st.promotions_skipped_busy = promos_busy_.load(std::memory_order_relaxed);
    st.evictions = evictions_.load(std::memory_order_relaxed);
    st.promo_bytes = promo_bytes_.load(std::memory_order_relaxed);
    st.promo_dma_us = promo_dma_us_.load(std::memory_order_relaxed);
    st.promo_wait_evict_us = promo_wait_evict_us_.load(std::memory_order_relaxed);
    st.null_event_sync_fallbacks = null_event_sync_fallbacks_.load(std::memory_order_relaxed);
    st.vram_pressure_shrinks = vram_pressure_shrinks_.load(std::memory_order_relaxed);
    st.owner_violations = decode_owner_.violations();
    st.tokens_observed = tokens_obs_.load(std::memory_order_relaxed);
    return st;
}

ExpertSlotState ExpertCache::slot_state(uint32_t slot) const {
    if (!slots_ || slot >= slots_count_) { return ExpertSlotState::Free; }
    return static_cast<ExpertSlotState>(slots_[slot].state.load(std::memory_order_acquire));
}

uint32_t ExpertCache::slot_refcount(uint32_t slot) const {
    if (!slots_ || slot >= slots_count_) { return 0; }
    return slots_[slot].refcount.load(std::memory_order_acquire);
}

} // namespace zwaan::native
