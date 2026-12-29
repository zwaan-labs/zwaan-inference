// Zwaan Native Layer-Major MoE Weight Streamer (Z4.3 / #28).
// Zero llama.cpp dependencies (pure libggml backend + event APIs).

#include "zwaan_moe_streamer.h"
#include "zwaan_repack_loader.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <sstream>

namespace zwaan::native {

namespace {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b; return true;
}
inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b; return true;
}
inline bool checked_add_sz(size_t a, size_t b, size_t & out) {
    if (a > std::numeric_limits<size_t>::max() - b) { return false; }
    out = a + b; return true;
}
inline bool checked_align_up_sz(size_t v, size_t a, size_t & out) {
    if (a <= 1) { out = v; return true; }
    const size_t r = v % a;
    return r == 0 ? (out = v, true) : checked_add_sz(v, a - r, out);
}
inline uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

ggml_tensor * clone_tensor_header(ggml_context * ctx, const ggml_tensor * src) {
    if (!src) { return nullptr; }
    ggml_tensor * t = ggml_new_tensor(ctx, src->type, GGML_MAX_DIMS, src->ne);
    if (t && src->name[0] != '\0') {
        ggml_set_name(t, src->name);
    }
    return t;
}

} // namespace

NativeMoEStreamer::~NativeMoEStreamer() {
    destroy();
}

void NativeMoEStreamer::release_ring_and_pins() {
    for (auto & slot : ring_) {
        if (slot.xfer_done) {
            if (slot.xfer_pending) {
                ggml_backend_event_synchronize(slot.xfer_done);
                slot.xfer_pending = false;
            }
            ggml_backend_event_free(slot.xfer_done);
            slot.xfer_done = nullptr;
        }
        if (slot.compute_done) {
            if (slot.comp_pending) {
                ggml_backend_event_synchronize(slot.compute_done);
                slot.comp_pending = false;
            }
            ggml_backend_event_free(slot.compute_done);
            slot.compute_done = nullptr;
        }
        if (slot.meta_ctx) {
            ggml_free(slot.meta_ctx);
            slot.meta_ctx = nullptr;
        }
        if (slot.buffer) {
            ggml_backend_buffer_free(slot.buffer);
            slot.buffer = nullptr;
        }
        if (slot.host_stage_buf) {
            ggml_backend_buffer_free(slot.host_stage_buf);
            slot.host_stage_buf = nullptr;
        }
        slot.host_stage_ptr = nullptr;
        slot.host_stage_cap = 0;
        slot.base = nullptr;
        slot.capacity = 0;
        slot.gate_exps = slot.up_exps = slot.down_exps = slot.gate_up_exps = slot.down_scale = nullptr;
        slot.layer_idx = -1;
        slot.state = SlotState::Free;
    }
    ring_.clear();
    for (auto & hp : host_pins_) {
        if (hp.buffer) {
            ggml_backend_buffer_free(hp.buffer);
            hp.buffer = nullptr;
        }
        hp.base = nullptr;
        hp.capacity = 0;
        hp.layer_idx = -1;
    }
    host_pins_.clear();
    host_pin_used_bytes_ = 0;

    if (mmap_stage_buf_) {
        ggml_backend_buffer_free(mmap_stage_buf_);
        mmap_stage_buf_ = nullptr;
    }
    mmap_stage_ptr_ = nullptr;
    mmap_stage_cap_ = 0;
    ext_stats_.active_ring_slots = 0;
    ext_stats_.vram_stage_bytes_alloc = 0;
    ext_stats_.vram_pinned_bytes_alloc = 0;
    ext_stats_.host_pin_bytes_alloc = 0;
}

void NativeMoEStreamer::destroy() {
    reset();
    release_ring_and_pins();
    if (owns_xfer_backend_ && transfer_backend_) {
        ggml_backend_free(transfer_backend_);
    }
    transfer_backend_ = nullptr;
    owns_xfer_backend_ = false;
    compute_backend_ = nullptr;
    gpu_device_ = nullptr;
    model_ = nullptr;
    enabled_ = false;
    layer_src_.clear();
    layer_plans_.clear();
}

MoEStreamStatus NativeMoEStreamer::init(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_device,
        ggml_backend_t            compute_backend,
        uint64_t                  vram_reserve_bytes,
        std::string *             err_out) {
    destroy();
    if (!gpu_device || !compute_backend) {
        if (err_out) { *err_out = "NativeMoEStreamer requires valid GPU device and compute backend"; }
        return MoEStreamStatus::TransferFailed;
    }
    model_ = &model;
    gpu_device_ = gpu_device;
    compute_backend_ = compute_backend;
    vram_reserve_bytes_ = vram_reserve_bytes;

    // Try creating a dedicated second backend stream on the same GPU device for overlapped H2D DMA.
    transfer_backend_ = ggml_backend_dev_init(gpu_device_, nullptr);
    if (transfer_backend_) {
        owns_xfer_backend_ = true;
        ext_stats_.async_stream_active = true;
    } else {
        transfer_backend_ = compute_backend_;
        owns_xfer_backend_ = false;
        ext_stats_.async_stream_active = false;
    }

    const auto & arch = model.arch();
    layer_src_.assign(static_cast<size_t>(arch.n_layers), {});
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const auto & lw = model.layers()[static_cast<size_t>(il)];
        auto & dst = layer_src_[static_cast<size_t>(il)];
        dst.gate_exps    = lw.ffn_gate_exps;
        dst.up_exps      = lw.ffn_up_exps;
        dst.down_exps    = lw.ffn_down_exps;
        dst.gate_up_exps = lw.ffn_gate_up_exps;
        dst.down_scale   = lw.ffn_down_exps_s;
        dst.is_moe       = (lw.ffn_down_exps != nullptr) &&
                           (lw.ffn_gate_up_exps != nullptr || (lw.ffn_gate_exps != nullptr && lw.ffn_up_exps != nullptr));
        if (dst.is_moe) {
            const bool has_z40 = lw.ffn_gate_up_exps_z40 || lw.ffn_gate_exps_z40 ||
                                 lw.ffn_up_exps_z40 || lw.ffn_down_exps_z40 ||
                                 lw.ffn_gate_up_exps_z4k || lw.ffn_gate_exps_z4k ||
                                 lw.ffn_up_exps_z4k || lw.ffn_down_exps_z4k;
            const bool has_cpu_repack =
                (dst.gate_up_exps && is_cpu_repack_buffer(dst.gate_up_exps->buffer)) ||
                (dst.gate_exps && is_cpu_repack_buffer(dst.gate_exps->buffer)) ||
                (dst.up_exps && is_cpu_repack_buffer(dst.up_exps->buffer)) ||
                (dst.down_exps && is_cpu_repack_buffer(dst.down_exps->buffer)) ||
                (dst.down_scale && is_cpu_repack_buffer(dst.down_scale->buffer));
            if (has_z40 || has_cpu_repack) {
                destroy();
                if (err_out) {
                    *err_out = "NativeMoEStreamer cannot stream CPU_REPACK or Zwaan native Q4_0x8 repacked tensors directly to GPU";
                }
                return MoEStreamStatus::TransferFailed;
            }
            if (dst.gate_up_exps) { dst.total_bytes += ggml_nbytes(dst.gate_up_exps); }
            if (dst.gate_exps)    { dst.total_bytes += ggml_nbytes(dst.gate_exps); }
            if (dst.up_exps)      { dst.total_bytes += ggml_nbytes(dst.up_exps); }
            if (dst.down_exps)    { dst.total_bytes += ggml_nbytes(dst.down_exps); }
            if (dst.down_scale)   { dst.total_bytes += ggml_nbytes(dst.down_scale); }
        }
    }
    init_routing_telemetry(static_cast<int32_t>(arch.n_layers),
                           static_cast<int32_t>(std::max<int64_t>(0, arch.moe.n_expert)));
    return MoEStreamStatus::Ok;
}

bool NativeMoEStreamer::check_swap_pressure(uint64_t need_bytes, std::string * err_out) {
    if (!cfg_.enforce_swap_guard) { return true; }
    const ZwaanHostMemorySnapshot snap = zwaan_probe_host_memory();
    if (snap.pressure_level() != ZWAAN_PRESSURE_NORMAL) {
        ext_stats_.base.swap_guard_trips++;
        if (err_out) { *err_out = "host memory/PSI pressure elevated; refusing pinned MoE staging"; }
        return false;
    }
    if (snap.mem_available_bytes > 0 && need_bytes > snap.mem_available_bytes / 2u) {
        ext_stats_.base.swap_guard_trips++;
        if (err_out) {
            std::ostringstream oss;
            oss << "host RAM headroom insufficient for pinned MoE staging: need "
                << (need_bytes >> 20) << " MiB > half of avail " << (snap.mem_available_bytes >> 20) << " MiB";
            *err_out = oss.str();
        }
        return false;
    }
    return true;
}

MoEStreamStatus NativeMoEStreamer::plan_layers(
        const std::vector<MoEStreamLayerPlan> & plans,
        const MoEStreamConfig &                 cfg,
        std::string *                           err_out) {
    if (!model_ || !gpu_device_ || !compute_backend_) {
        if (err_out) { *err_out = "NativeMoEStreamer::init() must be called before plan_layers()"; }
        return MoEStreamStatus::InvalidLayer;
    }
    release_ring_and_pins();
    cfg_ = cfg;
    enabled_ = false;
    layer_plans_.assign(layer_src_.size(), {});
    for (size_t i = 0; i < layer_src_.size(); ++i) {
        layer_plans_[i].layer_idx = static_cast<int32_t>(i);
        layer_plans_[i].residence = MoEStreamTier::HostMmap;
        layer_plans_[i].expert_bytes = layer_src_[i].total_bytes;
    }

    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_device_);
    if (!gpu_buft) {
        if (err_out) { *err_out = "GPU device returned null default buffer type"; }
        return MoEStreamStatus::OutOfBudget;
    }
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(gpu_buft), 32);

    size_t max_stream_bytes = 0;
    uint32_t n_stream_layers = 0;
    uint64_t total_pinned_req = 0;
    std::vector<uint8_t> seen_layer(layer_src_.size(), 0u);
    for (const auto & p : plans) {
        if (p.layer_idx < 0 || static_cast<size_t>(p.layer_idx) >= layer_src_.size()) {
            if (err_out) { *err_out = "layer_idx out of range in MoEStreamLayerPlan"; }
            return MoEStreamStatus::InvalidLayer;
        }
        if (seen_layer[static_cast<size_t>(p.layer_idx)]) {
            if (err_out) { *err_out = "duplicate layer_idx in MoEStreamLayerPlan"; }
            return MoEStreamStatus::InvalidLayer;
        }
        seen_layer[static_cast<size_t>(p.layer_idx)] = 1u;
        const auto & src = layer_src_[static_cast<size_t>(p.layer_idx)];
        layer_plans_[static_cast<size_t>(p.layer_idx)] = p;
        if (!src.is_moe) { continue; }
        if (p.residence == MoEStreamTier::VramPinned) {
            if (!checked_add_u64(ext_stats_.vram_pinned_bytes_alloc, src.total_bytes, ext_stats_.vram_pinned_bytes_alloc)) {
                ext_stats_.vram_pinned_bytes_alloc = 0;
                if (err_out) { *err_out = "VRAM pinned byte sum overflow"; }
                return MoEStreamStatus::OutOfBudget;
            }
            continue;
        }
        n_stream_layers++;
        size_t padded = 0;
        bool ovf = false;
        auto acc = [&](const ggml_tensor * t) {
            if (!t || ovf) { return; }
            if (!checked_align_up_sz(padded, align, padded)) { ovf = true; return; }
            const size_t sz = ggml_backend_buft_get_alloc_size(gpu_buft, t);
            if (!checked_add_sz(padded, sz, padded)) { ovf = true; return; }
            if (!checked_align_up_sz(padded, align, padded)) { ovf = true; return; }
        };
        acc(src.gate_up_exps);
        acc(src.gate_exps);
        acc(src.up_exps);
        acc(src.down_exps);
        acc(src.down_scale);
        if (ovf) {
            ext_stats_.vram_pinned_bytes_alloc = 0;
            if (err_out) { *err_out = "MoE expert layer allocation size overflow"; }
            return MoEStreamStatus::OutOfBudget;
        }
        max_stream_bytes = std::max(max_stream_bytes, padded);
        if (p.residence == MoEStreamTier::HostPinned) {
            if (!checked_add_u64(total_pinned_req, src.total_bytes, total_pinned_req)) {
                ext_stats_.vram_pinned_bytes_alloc = 0;
                if (err_out) { *err_out = "HostPinned request byte sum overflow"; }
                return MoEStreamStatus::OutOfBudget;
            }
        }
    }

    if (n_stream_layers == 0 || cfg_.ring_slots == 0 || cfg_.vram_stage_budget_bytes == 0 || max_stream_bytes == 0) {
        // Valid plan with zero streaming ring (e.g. all VramPinned or pure CPU experts).
        return MoEStreamStatus::Ok;
    }

    max_layer_bytes_ = max_stream_bytes;
    uint64_t need_ring_vram = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(cfg_.ring_slots), static_cast<uint64_t>(max_layer_bytes_), need_ring_vram)) {
        ext_stats_.vram_pinned_bytes_alloc = 0;
        if (err_out) { *err_out = "MoE streaming ring size overflow (ring_slots * max_layer_bytes)"; }
        return MoEStreamStatus::OutOfBudget;
    }
    if (need_ring_vram > cfg_.vram_stage_budget_bytes) {
        ext_stats_.vram_pinned_bytes_alloc = 0;
        if (err_out) {
            std::ostringstream oss;
            oss << "MoE streaming ring requires " << (need_ring_vram >> 20)
                << " MiB (" << cfg_.ring_slots << " x " << (max_layer_bytes_ >> 20)
                << " MiB) > vram_stage_budget " << (cfg_.vram_stage_budget_bytes >> 20) << " MiB";
            *err_out = oss.str();
        }
        return MoEStreamStatus::OutOfBudget;
    }

    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(gpu_device_, &dev_free, &dev_total);
    if (dev_total > 0) {
        const uint64_t usable = (dev_free > vram_reserve_bytes_) ? (dev_free - vram_reserve_bytes_) : 0;
        if (need_ring_vram > usable) {
            ext_stats_.vram_pinned_bytes_alloc = 0;
            if (err_out) {
                std::ostringstream oss;
                oss << "MoE streaming ring requires " << (need_ring_vram >> 20)
                    << " MiB > live usable VRAM " << (usable >> 20) << " MiB (free="
                    << (dev_free >> 20) << " MiB, reserve=" << (vram_reserve_bytes_ >> 20) << " MiB)";
                *err_out = oss.str();
            }
            return MoEStreamStatus::OutOfBudget;
        }
    }

    // Check swap/RAM pressure before allocating HostPinned arena.
    if (cfg_.host_pin_budget_bytes > 0 && total_pinned_req > 0) {
        const uint64_t cap_pin = std::min<uint64_t>(cfg_.host_pin_budget_bytes, total_pinned_req);
        if (!check_swap_pressure(cap_pin, err_out)) {
            ext_stats_.vram_pinned_bytes_alloc = 0;
            return MoEStreamStatus::SwapPressure;
        }
    }

    // Allocate bounded VRAM ring slots + synchronization events.
    ring_.resize(cfg_.ring_slots);
    for (uint32_t i = 0; i < cfg_.ring_slots; ++i) {
        auto & slot = ring_[i];
        slot.buffer = ggml_backend_buft_alloc_buffer(gpu_buft, max_layer_bytes_);
        if (!slot.buffer) {
            release_ring_and_pins();
            if (err_out) { *err_out = "failed to allocate VRAM ring slot " + std::to_string(i); }
            return MoEStreamStatus::OutOfBudget;
        }
        slot.base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(slot.buffer));
        slot.capacity = max_layer_bytes_;
        slot.xfer_done = ggml_backend_event_new(gpu_device_);
        slot.compute_done = ggml_backend_event_new(gpu_device_);
        if (!slot.xfer_done || !slot.compute_done) {
            release_ring_and_pins();
            if (err_out) { *err_out = "failed to allocate GGML backend sync events for MoE ring slot"; }
            return MoEStreamStatus::TransferFailed;
        }
        ext_stats_.vram_stage_bytes_alloc += slot.capacity;
    }
    ext_stats_.active_ring_slots = cfg_.ring_slots;

    // Allocate per-slot pinned host staging buffers ONLY when explicitly budgeted by host_pin_budget_bytes.
    // On partial failure, free all staging buffers so slots stay symmetric.
    if (cfg_.host_pin_budget_bytes > 0) {
        if (ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(gpu_device_)) {
            uint64_t total_stage = 0;
            const bool fit_budget = checked_mul_u64(static_cast<uint64_t>(cfg_.ring_slots),
                                                    static_cast<uint64_t>(max_layer_bytes_), total_stage) &&
                                    cfg_.host_pin_budget_bytes >= total_stage;
            if (fit_budget && check_swap_pressure(total_stage, nullptr)) {
                bool all_ok = true;
                for (auto & slot : ring_) {
                    slot.host_stage_buf = ggml_backend_buft_alloc_buffer(host_buft, max_layer_bytes_);
                    if (!slot.host_stage_buf) { all_ok = false; break; }
                    slot.host_stage_ptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(slot.host_stage_buf));
                    slot.host_stage_cap = max_layer_bytes_;
                    host_pin_used_bytes_ += slot.host_stage_cap;
                    ext_stats_.host_pin_bytes_alloc += slot.host_stage_cap;
                }
                if (!all_ok) {
                    for (auto & slot : ring_) {
                        if (slot.host_stage_buf) {
                            ggml_backend_buffer_free(slot.host_stage_buf);
                            slot.host_stage_buf = nullptr;
                        }
                        slot.host_stage_ptr = nullptr;
                        slot.host_stage_cap = 0;
                    }
                    host_pin_used_bytes_ = 0;
                    ext_stats_.host_pin_bytes_alloc = 0;
                }
            }
        }
    }

    enabled_ = true;
    return MoEStreamStatus::Ok;
}

int32_t NativeMoEStreamer::find_layer_slot(int32_t layer_idx) const {
    for (size_t i = 0; i < ring_.size(); ++i) {
        if (ring_[i].layer_idx == layer_idx && ring_[i].state != SlotState::Free) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

int32_t NativeMoEStreamer::acquire_free_slot(std::string * err_out) {
    int32_t best = -1;
    uint64_t best_seq = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < ring_.size(); ++i) {
        if (ring_[i].state == SlotState::InCompute) { continue; }
        if (ring_[i].state == SlotState::Free) { return static_cast<int32_t>(i); }
        if (ring_[i].last_use_seq < best_seq) {
            best_seq = ring_[i].last_use_seq;
            best = static_cast<int32_t>(i);
        }
    }
    if (best < 0) {
        if (err_out) { *err_out = "all MoE VRAM ring slots are currently pinned in compute"; }
        return -1;
    }
    auto & slot = ring_[static_cast<size_t>(best)];
    if (slot.comp_pending && slot.compute_done) {
        ggml_backend_event_synchronize(slot.compute_done);
        ext_stats_.sync_events_waited++;
        slot.comp_pending = false;
    }
    if (slot.xfer_pending && slot.xfer_done) {
        ggml_backend_event_synchronize(slot.xfer_done);
        ext_stats_.sync_events_waited++;
        slot.xfer_pending = false;
    }
    slot.state = SlotState::Free;
    slot.layer_idx = -1;
    return best;
}

MoEStreamStatus NativeMoEStreamer::bind_slot_tensors(
        RingSlot & slot, const LayerExpertTensors & src, std::string * err_out) {
    if (slot.meta_ctx) {
        ggml_free(slot.meta_ctx);
        slot.meta_ctx = nullptr;
    }
    slot.gate_exps = slot.up_exps = slot.down_exps = slot.gate_up_exps = slot.down_scale = nullptr;

    ggml_init_params gp{};
    gp.mem_size = ggml_tensor_overhead() * 8 + 1024;
    gp.mem_buffer = nullptr;
    gp.no_alloc = true;
    slot.meta_ctx = ggml_init(gp);
    if (!slot.meta_ctx) {
        if (err_out) { *err_out = "ggml_init failed for MoE ring slot metadata"; }
        return MoEStreamStatus::OutOfBudget;
    }
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_device_);
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(gpu_buft), 32);
    size_t off = 0;

    auto alloc_one = [&](const ggml_tensor * st, ggml_tensor *& out_t) -> MoEStreamStatus {
        if (!st) { out_t = nullptr; return MoEStreamStatus::Ok; }
        out_t = clone_tensor_header(slot.meta_ctx, st);
        if (!out_t) {
            if (err_out) { *err_out = "failed to clone MoE expert tensor header"; }
            return MoEStreamStatus::OutOfBudget;
        }
        const size_t sz = ggml_backend_buft_get_alloc_size(gpu_buft, out_t);
        size_t end_off = 0;
        if (!checked_align_up_sz(off, align, off) || !checked_add_sz(off, sz, end_off) || end_off > slot.capacity) {
            if (err_out) { *err_out = "MoE expert tensor exceeds VRAM ring slot capacity"; }
            return MoEStreamStatus::OutOfBudget;
        }
        if (ggml_backend_tensor_alloc(slot.buffer, out_t, slot.base + off) != GGML_STATUS_SUCCESS) {
            if (err_out) { *err_out = "ggml_backend_tensor_alloc failed in MoE VRAM ring slot"; }
            return MoEStreamStatus::TransferFailed;
        }
        if (!checked_align_up_sz(end_off, align, off)) {
            if (err_out) { *err_out = "MoE expert tensor aligned offset overflow"; }
            return MoEStreamStatus::OutOfBudget;
        }
        return MoEStreamStatus::Ok;
    };

    MoEStreamStatus st = MoEStreamStatus::Ok;
    if ((st = alloc_one(src.gate_up_exps, slot.gate_up_exps)) != MoEStreamStatus::Ok) { return st; }
    if ((st = alloc_one(src.gate_exps, slot.gate_exps)) != MoEStreamStatus::Ok) { return st; }
    if ((st = alloc_one(src.up_exps, slot.up_exps)) != MoEStreamStatus::Ok) { return st; }
    if ((st = alloc_one(src.down_exps, slot.down_exps)) != MoEStreamStatus::Ok) { return st; }
    if ((st = alloc_one(src.down_scale, slot.down_scale)) != MoEStreamStatus::Ok) { return st; }
    return MoEStreamStatus::Ok;
}

MoEStreamStatus NativeMoEStreamer::stage_host_pinned_bytes(
        int32_t layer_idx, const LayerExpertTensors & src, uint8_t *& out_ptr, std::string * err_out) {
    out_ptr = nullptr;
    for (auto & hp : host_pins_) {
        if (hp.layer_idx == layer_idx && hp.base && hp.capacity >= src.total_bytes) {
            out_ptr = hp.base;
            return MoEStreamStatus::Ok;
        }
    }
    uint64_t next_pin_used = 0;
    if (cfg_.host_pin_budget_bytes == 0 ||
        !checked_add_u64(host_pin_used_bytes_, src.total_bytes, next_pin_used) ||
        next_pin_used > cfg_.host_pin_budget_bytes) {
        return MoEStreamStatus::Ok; // gracefully fall through to per-slot staging / direct sync copy
    }
    // Fail cleanly before allocating if any source expert tensor lacks host data.
    const ggml_tensor * src_tensors[5] = {
        src.gate_up_exps, src.gate_exps, src.up_exps, src.down_exps, src.down_scale
    };
    for (const ggml_tensor * t : src_tensors) {
        if (t && !t->data) {
            if (err_out) { *err_out = "source MoE expert tensor data pointer is null"; }
            return MoEStreamStatus::TransferFailed;
        }
    }
    if (!check_swap_pressure(src.total_bytes, err_out)) {
        return MoEStreamStatus::SwapPressure;
    }
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(gpu_device_);
    if (!host_buft) { return MoEStreamStatus::Ok; }

    HostPinSlot hp{};
    hp.buffer = ggml_backend_buft_alloc_buffer(host_buft, src.total_bytes);
    if (!hp.buffer) { return MoEStreamStatus::Ok; }
    hp.base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(hp.buffer));
    hp.capacity = src.total_bytes;
    hp.layer_idx = layer_idx;
    size_t cur_off = 0;
    for (const ggml_tensor * t : src_tensors) {
        if (!t) { continue; }
        const size_t nb = ggml_nbytes(t);
        size_t end_off = 0;
        if (!checked_add_sz(cur_off, nb, end_off) || end_off > hp.capacity) {
            ggml_backend_buffer_free(hp.buffer);
            if (err_out) { *err_out = "HostPinned staging copy overflow"; }
            return MoEStreamStatus::OutOfBudget;
        }
        std::memcpy(hp.base + cur_off, t->data, nb);
        cur_off = end_off;
    }
    host_pin_used_bytes_ = next_pin_used;
    ext_stats_.host_pin_bytes_alloc += hp.capacity;
    out_ptr = hp.base;
    host_pins_.push_back(hp);
    return MoEStreamStatus::Ok;
}

MoEStreamStatus NativeMoEStreamer::prefetch_layer(int32_t layer_idx, std::string * err_out) {
    if (cancel_flag_.load(std::memory_order_acquire)) {
        if (err_out) { *err_out = "MoE prefetch cancelled"; }
        return MoEStreamStatus::Cancelled;
    }
    if (!enabled_) {
        if (err_out) { *err_out = "NativeMoEStreamer is not enabled"; }
        return MoEStreamStatus::NotImplemented;
    }
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_src_.size()) {
        if (err_out) { *err_out = "invalid layer_idx in prefetch_layer"; }
        return MoEStreamStatus::InvalidLayer;
    }
    ext_stats_.base.prefetch_requests++;
    const auto & src = layer_src_[static_cast<size_t>(layer_idx)];
    if (!src.is_moe || layer_plans_[static_cast<size_t>(layer_idx)].residence == MoEStreamTier::VramPinned) {
        ext_stats_.base.stage_hits++;
        return MoEStreamStatus::Ok;
    }
    if (const int32_t hit = find_layer_slot(layer_idx); hit >= 0) {
        ring_[static_cast<size_t>(hit)].last_use_seq = ++use_clock_;
        ext_stats_.base.stage_hits++;
        return MoEStreamStatus::Ok;
    }
    ext_stats_.base.stage_misses++;

    if (fail_next_transfer_.exchange(false, std::memory_order_acq_rel)) {
        ext_stats_.transfer_failures++;
        if (err_out) { *err_out = "injected MoE DMA transfer failure"; }
        return MoEStreamStatus::TransferFailed;
    }

    const int32_t sidx = acquire_free_slot(err_out);
    if (sidx < 0) { return MoEStreamStatus::OutOfBudget; }
    auto & slot = ring_[static_cast<size_t>(sidx)];

    // Ensure any previous compute reading this ring slot has completed before overwriting (WAR guard).
    if (slot.comp_pending && slot.compute_done) {
        ggml_backend_event_wait(transfer_backend_, slot.compute_done);
        ext_stats_.sync_events_waited++;
        slot.comp_pending = false;
    }

    MoEStreamStatus st = bind_slot_tensors(slot, src, err_out);
    if (st != MoEStreamStatus::Ok) { return st; }

    // Optional bounded HostPinned caching for repeated chunks across layers.
    uint8_t * pin_ptr = nullptr;
    if (layer_plans_[static_cast<size_t>(layer_idx)].residence == MoEStreamTier::HostPinned) {
        const MoEStreamStatus pst = stage_host_pinned_bytes(layer_idx, src, pin_ptr, err_out);
        if (pst != MoEStreamStatus::Ok) { return pst; }
    }

    // Also wait for any prior async DMA on this slot to complete before overwriting its per-slot host_stage_ptr.
    if (slot.xfer_pending && slot.xfer_done) {
        ggml_backend_event_synchronize(slot.xfer_done);
        ext_stats_.sync_events_waited++;
        slot.xfer_pending = false;
    }

    const uint64_t t0 = now_ns();
    size_t pin_off = 0;
    size_t stage_off = 0;
    uint64_t xfer_bytes = 0;
    bool async_queued = false;

    auto upload_one = [&](const ggml_tensor * st_src, ggml_tensor * st_dst) -> MoEStreamStatus {
        if (!st_src || !st_dst) { return MoEStreamStatus::Ok; }
        const size_t nb = ggml_nbytes(st_src);
        if (!st_src->data) {
            if (err_out) { *err_out = "source MoE expert tensor data pointer is null"; }
            return MoEStreamStatus::TransferFailed;
        }
        if (is_cpu_repack_buffer(st_src->buffer)) {
            if (err_out) { *err_out = "refusing to copy CPU_REPACK tensor bytes directly to GPU"; }
            return MoEStreamStatus::TransferFailed;
        }
        size_t end_off = 0;
        if (pin_ptr && checked_add_sz(pin_off, nb, end_off) && end_off <= src.total_bytes) {
            ggml_backend_tensor_set_async(transfer_backend_, st_dst, pin_ptr + pin_off, 0, nb);
            pin_off = end_off;
            async_queued = true;
        } else if (slot.host_stage_ptr && owns_xfer_backend_ &&
                   checked_add_sz(stage_off, nb, end_off) && end_off <= slot.host_stage_cap) {
            std::memcpy(slot.host_stage_ptr + stage_off, st_src->data, nb);
            ggml_backend_tensor_set_async(transfer_backend_, st_dst, slot.host_stage_ptr + stage_off, 0, nb);
            stage_off = end_off;
            async_queued = true;
        } else {
            // Safe synchronous copy when no per-slot pinned staging buffer is available.
            ggml_backend_tensor_set(st_dst, st_src->data, 0, nb);
        }
        xfer_bytes += nb;
        return MoEStreamStatus::Ok;
    };

    auto abort_partial_upload = [&]() {
        if (async_queued && owns_xfer_backend_ && transfer_backend_) {
            ggml_backend_synchronize(transfer_backend_);
        }
        slot.state = SlotState::Free;
        slot.layer_idx = -1;
        slot.xfer_pending = false;
    };
    if ((st = upload_one(src.gate_up_exps, slot.gate_up_exps)) != MoEStreamStatus::Ok) { abort_partial_upload(); return st; }
    if ((st = upload_one(src.gate_exps, slot.gate_exps)) != MoEStreamStatus::Ok) { abort_partial_upload(); return st; }
    if ((st = upload_one(src.up_exps, slot.up_exps)) != MoEStreamStatus::Ok) { abort_partial_upload(); return st; }
    if ((st = upload_one(src.down_exps, slot.down_exps)) != MoEStreamStatus::Ok) { abort_partial_upload(); return st; }
    if ((st = upload_one(src.down_scale, slot.down_scale)) != MoEStreamStatus::Ok) { abort_partial_upload(); return st; }

    ggml_backend_event_record(slot.xfer_done, transfer_backend_);
    ext_stats_.sync_events_recorded++;
    slot.xfer_pending = true;
    slot.layer_idx = layer_idx;
    slot.state = SlotState::Prefetching;
    slot.last_use_seq = ++use_clock_;
    slot.xfer_start_ns = t0;
    slot.xfer_bytes = xfer_bytes;
    ext_stats_.base.dma_bytes_h2d += xfer_bytes;
    ext_stats_.expert_loads++;
    return MoEStreamStatus::Ok;
}

MoEStreamStatus NativeMoEStreamer::wait_layer(
        int32_t         layer_idx,
        ggml_tensor *&  out_gate_exps,
        ggml_tensor *&  out_up_exps,
        ggml_tensor *&  out_down_exps,
        ggml_tensor *&  out_gate_up_exps,
        std::string *   err_out) {
    out_gate_exps = out_up_exps = out_down_exps = out_gate_up_exps = nullptr;
    if (cancel_flag_.load(std::memory_order_acquire)) {
        if (err_out) { *err_out = "MoE wait_layer cancelled"; }
        return MoEStreamStatus::Cancelled;
    }
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_src_.size()) {
        if (err_out) { *err_out = "invalid layer_idx in wait_layer"; }
        return MoEStreamStatus::InvalidLayer;
    }
    const auto & src = layer_src_[static_cast<size_t>(layer_idx)];
    if (!src.is_moe || !enabled_ || layer_plans_[static_cast<size_t>(layer_idx)].residence == MoEStreamTier::VramPinned) {
        out_gate_exps = src.gate_exps;
        out_up_exps = src.up_exps;
        out_down_exps = src.down_exps;
        out_gate_up_exps = src.gate_up_exps;
        return MoEStreamStatus::Ok;
    }

    int32_t sidx = find_layer_slot(layer_idx);
    if (sidx < 0) {
        const MoEStreamStatus pst = prefetch_layer(layer_idx, err_out);
        if (pst != MoEStreamStatus::Ok) { return pst; }
        sidx = find_layer_slot(layer_idx);
        if (sidx < 0) {
            if (err_out) { *err_out = "internal error: MoE slot vanished after prefetch"; }
            return MoEStreamStatus::TransferFailed;
        }
    }

    auto & slot = ring_[static_cast<size_t>(sidx)];
    if (slot.xfer_pending && slot.xfer_done) {
        const uint64_t tw0 = now_ns();
        if (owns_xfer_backend_) {
            ggml_backend_event_wait(compute_backend_, slot.xfer_done);
            ext_stats_.sync_events_waited++;
        } else {
            ggml_backend_event_synchronize(slot.xfer_done);
            ext_stats_.sync_events_waited++;
        }
        const uint64_t tw1 = now_ns();
        const uint64_t wait_us = (tw1 - tw0) / 1000u;
        const uint64_t total_us = (tw1 - slot.xfer_start_ns) / 1000u;
        ext_stats_.base.dma_wait_us += wait_us;
        ext_stats_.total_transfer_us += total_us;
        if (total_us > wait_us) {
            ext_stats_.overlap_us += (total_us - wait_us);
        }
        slot.xfer_pending = false;
    }
    slot.state = SlotState::InCompute;
    slot.last_use_seq = ++use_clock_;
    out_gate_exps = slot.gate_exps;
    out_up_exps = slot.up_exps;
    out_down_exps = slot.down_exps;
    out_gate_up_exps = slot.gate_up_exps;
    return MoEStreamStatus::Ok;
}

ggml_tensor * NativeMoEStreamer::staged_down_scale(int32_t layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_src_.size()) { return nullptr; }
    if (!enabled_ || layer_plans_[static_cast<size_t>(layer_idx)].residence == MoEStreamTier::VramPinned) {
        return layer_src_[static_cast<size_t>(layer_idx)].down_scale;
    }
    const int32_t sidx = find_layer_slot(layer_idx);
    return sidx >= 0 ? ring_[static_cast<size_t>(sidx)].down_scale : layer_src_[static_cast<size_t>(layer_idx)].down_scale;
}

void NativeMoEStreamer::release_layer(int32_t layer_idx) {
    const int32_t sidx = find_layer_slot(layer_idx);
    if (sidx < 0) { return; }
    auto & slot = ring_[static_cast<size_t>(sidx)];
    if (slot.compute_done) {
        ggml_backend_event_record(slot.compute_done, compute_backend_);
        ext_stats_.sync_events_recorded++;
        slot.comp_pending = true;
    }
    slot.state = SlotState::Ready;
    slot.last_use_seq = ++use_clock_;
}

void NativeMoEStreamer::reset() {
    for (auto & slot : ring_) {
        if (slot.xfer_pending && slot.xfer_done) {
            ggml_backend_event_synchronize(slot.xfer_done);
            slot.xfer_pending = false;
        }
        if (slot.comp_pending && slot.compute_done) {
            ggml_backend_event_synchronize(slot.compute_done);
            slot.comp_pending = false;
        }
        slot.state = SlotState::Free;
        slot.layer_idx = -1;
    }
    ext_stats_.base = {};
    ext_stats_.total_transfer_us = 0;
    ext_stats_.overlap_us = 0;
    ext_stats_.expert_loads = 0;
    ext_stats_.sync_events_recorded = 0;
    ext_stats_.sync_events_waited = 0;
    ext_stats_.transfer_failures = 0;
    ext_stats_.effective_h2d_gbps = 0.0;
    cancel_flag_.store(false, std::memory_order_release);
}

MoEStreamExtendedStats NativeMoEStreamer::extended_stats() const {
    MoEStreamExtendedStats out = ext_stats_;
    if (out.total_transfer_us > 0) {
        out.effective_h2d_gbps = static_cast<double>(out.base.dma_bytes_h2d) /
                                 (static_cast<double>(out.total_transfer_us) * 1000.0);
    }
    return out;
}

void NativeMoEStreamer::init_routing_telemetry(int32_t n_layers, int32_t n_experts) {
    routing_ = MoERoutingTelemetry{};
    if (n_layers > 0 && n_experts > 0) {
        routing_.active_experts_per_layer.assign(static_cast<size_t>(n_layers), 0);
        routing_.selections_per_layer.assign(static_cast<size_t>(n_layers), 0);
        routing_.hit_histogram.assign(static_cast<size_t>(n_layers),
                                      std::vector<uint32_t>(static_cast<size_t>(n_experts), 0));
    }
}

void NativeMoEStreamer::record_routing_selections(
        int32_t         layer_idx,
        const int32_t * topk_ids,
        int32_t         n_used,
        int32_t         n_tokens,
        uint64_t        bytes_per_expert) {
    if (!topk_ids || layer_idx < 0 || static_cast<size_t>(layer_idx) >= routing_.hit_histogram.size()) {
        return;
    }
    auto & hist = routing_.hit_histogram[static_cast<size_t>(layer_idx)];
    const int32_t n_exp = static_cast<int32_t>(hist.size());
    routing_seen_scratch_.assign(static_cast<size_t>(n_exp), 0u);
    auto & seen = routing_seen_scratch_;
    uint32_t unique_cnt = 0;
    const int64_t total = static_cast<int64_t>(n_used) * static_cast<int64_t>(n_tokens);
    for (int64_t i = 0; i < total; ++i) {
        const int32_t eid = topk_ids[i];
        if (eid < 0 || eid >= n_exp) { continue; }
        hist[static_cast<size_t>(eid)]++;
        if (!seen[static_cast<size_t>(eid)]) {
            seen[static_cast<size_t>(eid)] = 1;
            unique_cnt++;
        }
    }
    routing_.total_selections += static_cast<uint64_t>(total);
    routing_.unique_experts_sum += unique_cnt;
    routing_.layer_eval_events++;
    routing_.active_experts_per_layer[static_cast<size_t>(layer_idx)] = unique_cnt;
    routing_.selections_per_layer[static_cast<size_t>(layer_idx)] += static_cast<uint64_t>(total);
    routing_.expert_bytes_loaded += static_cast<uint64_t>(unique_cnt) * bytes_per_expert;
    if (is_layer_pinned_on_gpu(layer_idx)) {
        routing_.cache_hits += unique_cnt;
    } else {
        routing_.cache_misses += unique_cnt;
    }
}

void NativeMoEStreamer::reset_routing_telemetry() {
    const int32_t nl = static_cast<int32_t>(routing_.hit_histogram.size());
    const int32_t ne = nl > 0 ? static_cast<int32_t>(routing_.hit_histogram[0].size()) : 0;
    init_routing_telemetry(nl, ne);
}

MoEStreamTier NativeMoEStreamer::layer_residence(int32_t layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_plans_.size()) {
        return MoEStreamTier::HostMmap;
    }
    return layer_plans_[static_cast<size_t>(layer_idx)].residence;
}

bool NativeMoEStreamer::is_layer_pinned_on_gpu(int32_t layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_src_.size()) { return false; }
    if (layer_idx < static_cast<int32_t>(layer_plans_.size()) &&
        layer_plans_[static_cast<size_t>(layer_idx)].residence == MoEStreamTier::VramPinned) {
        return true;
    }
    const auto * t = layer_src_[static_cast<size_t>(layer_idx)].down_exps;
    return t && t->buffer && !is_host_or_cpu_repack_buffer(t->buffer);
}

} // namespace zwaan::native
