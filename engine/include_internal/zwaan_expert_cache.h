#pragma once
// Zwaan Native Dynamic/Static Expert Residency Cache & Runtime Budget Admission (Z6.2 / Z10F).
//
// Zero llama.cpp dependencies (pure libggml backend + event APIs + C++17 stdlib).
// Stores cached routed MoE experts in ONE contiguous device-side buffer holding one or more
// shape/quant-grouped SoA arenas:
//   - fused:    [arena_gate_up, arena_down, (optional arena_down_scale)]
//   - separate: [arena_gate, arena_up, arena_down, (optional arena_down_scale)]
//
// Uniform models (K == 1 group) preserve bit-identical budget math, slot count, and arena layout.
// Heterogeneous models (K > 1 groups: mixed quants, shapes, strides, fused/separate, down_scale,
// or variable per-layer n_experts) share one byte-budgeted VRAM pool with disjoint per-group slots.
//
// Explicit per-slot ownership lifecycle:
//   Free -> Promoting -> Ready -> InUse -> Evicting -> Free
//
// Never reads CPU_REPACK scrambled buffers for H2D promotion: always copies raw GGUF
// quantized expert slices directly from NativeGgufModel (mmap or pread fallback).
// Dynamic LRU and uncached Markov decode prefetch remain disabled/rejected on PCIe Gen3 x4.

#include "zwaan_admission.h"
#include "zwaan_expert_cache_meta.h"
#include "zwaan_glm_elastic.h"
#include "zwaan_routing_trace.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace zwaan::native {

enum class ExpertCacheMode : uint8_t {
    Off    = 0,
    Static = 1, // Global static pinning from ARGETRC v1 calibration trace
    Lfu    = 2, // Low-churn decayed LFU with hysteresis & background DMA promoter
};

enum class ExpertSlotState : uint8_t {
    Free      = 0,
    Promoting = 1,
    Ready     = 2,
    InUse     = 3,
    Evicting  = 4,
};

enum class ExpertLayerDisposition : uint8_t {
    Cached       = 0, // CPU-resident MoE layer assigned to an active ExpertCache group
    DenseFfn     = 1, // Dense FFN layer (no router / routed experts)
    AlreadyOnGpu = 2, // Routed experts already reside on GPU (direct GPU mul_mat_id)
    FallbackCpu  = 3, // CPU-resident MoE layer bypassed to CPU fallback (reason recorded)
};

inline const char * expert_cache_mode_name(ExpertCacheMode m) {
    switch (m) {
        case ExpertCacheMode::Off:    return "off";
        case ExpertCacheMode::Static: return "static";
        case ExpertCacheMode::Lfu:    return "lfu";
    }
    return "unknown";
}

inline const char * expert_slot_state_name(ExpertSlotState s) {
    switch (s) {
        case ExpertSlotState::Free:      return "Free";
        case ExpertSlotState::Promoting: return "Promoting";
        case ExpertSlotState::Ready:     return "Ready";
        case ExpertSlotState::InUse:     return "InUse";
        case ExpertSlotState::Evicting:  return "Evicting";
    }
    return "Unknown";
}

inline const char * expert_layer_disposition_name(ExpertLayerDisposition d) {
    switch (d) {
        case ExpertLayerDisposition::Cached:       return "cached";
        case ExpertLayerDisposition::DenseFfn:     return "dense_ffn";
        case ExpertLayerDisposition::AlreadyOnGpu: return "already_on_gpu";
        case ExpertLayerDisposition::FallbackCpu:  return "fallback_cpu";
    }
    return "unknown";
}

inline constexpr double kDefaultExpertCacheAllocOverheadFrac = 0.02;

// Non-blocking single-decode-thread ownership guard.
// Enforces at most one active decode/mutation thread at a time while supporting:
//   - sequential thread migration (Thread A completes -> Thread B enters with acquire/release sync)
//   - same-thread re-entrancy (e.g., eval_batch -> eval_ubatch, enforce_vram_reserve -> resize_slots)
// Concurrent overlapping entry from a second thread fails closed without touching non-atomic state.
class SingleThreadOwner {
public:
    class ScopedGuard {
    public:
        explicit ScopedGuard(SingleThreadOwner & owner)
            : owner_(&owner), acquired_(owner.try_acquire()) {}
        ~ScopedGuard() {
            if (acquired_ && owner_) { owner_->release(); }
        }
        ScopedGuard(const ScopedGuard &) = delete;
        ScopedGuard & operator=(const ScopedGuard &) = delete;
        bool acquired() const { return acquired_; }
        explicit operator bool() const { return acquired_; }
    private:
        SingleThreadOwner * owner_    = nullptr;
        bool                acquired_ = false;
    };

    bool try_acquire() {
        const std::thread::id self = std::this_thread::get_id();
        if (owner_tid_.load(std::memory_order_relaxed) == self) {
            depth_++;
            return true;
        }
        std::thread::id expected{};
        if (owner_tid_.compare_exchange_strong(
                expected, self, std::memory_order_acq_rel, std::memory_order_acquire)) {
            depth_ = 1;
            return true;
        }
        violations_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    void release() {
        if (depth_ > 1) {
            depth_--;
            return;
        }
        depth_ = 0;
        owner_tid_.store(std::thread::id{}, std::memory_order_release);
    }

    uint64_t violations() const { return violations_.load(std::memory_order_relaxed); }

private:
    std::atomic<std::thread::id> owner_tid_{};
    uint32_t                     depth_ = 0;
    std::atomic<uint64_t>        violations_{0};
};

// Pure runtime VRAM admission calculation for uniform (single-group) expert cache.
struct ExpertCacheBudgetInput {
    uint64_t           free_vram_bytes         = 0;
    uint64_t           total_vram_bytes        = 0;
    uint64_t           extra_ws_reserved_bytes = 0;
    uint64_t           kv_growth_reserve_bytes = 0;
    uint64_t           device_staging_bytes    = 0;
    uint64_t           vram_reserve_bytes      = 256ULL << 20;
    uint64_t           single_expert_bytes     = 0;
    uint32_t           total_model_experts     = 0;
    uint32_t           max_slots_cap           = 0;
    double             alloc_overhead_frac     = kDefaultExpertCacheAllocOverheadFrac;
    ZwaanPressureLevel host_pressure           = ZWAAN_PRESSURE_NORMAL;
};

struct ExpertCacheBudget {
    uint64_t     gross_available_bytes = 0;
    uint64_t     net_available_bytes   = 0;
    uint64_t     reserved_total_bytes  = 0;
    uint32_t     admitted_slots        = 0;
    const char * reason                = "disabled";
};

inline ExpertCacheBudget compute_expert_cache_budget(const ExpertCacheBudgetInput & in) {
    ExpertCacheBudget out{};
    if (in.host_pressure == ZWAAN_PRESSURE_CRITICAL) {
        out.reason = "host_pressure_critical";
        return out;
    }
    if (in.single_expert_bytes == 0 || in.total_model_experts == 0) {
        out.reason = "no_uniform_experts";
        return out;
    }
    auto add_sat = [](uint64_t a, uint64_t b) -> uint64_t {
        return (a > std::numeric_limits<uint64_t>::max() - b) ? std::numeric_limits<uint64_t>::max() : (a + b);
    };
    uint64_t reserved = in.extra_ws_reserved_bytes;
    reserved = add_sat(reserved, in.kv_growth_reserve_bytes);
    reserved = add_sat(reserved, in.device_staging_bytes);
    reserved = add_sat(reserved, in.vram_reserve_bytes);
    out.reserved_total_bytes = reserved;
    if (reserved == std::numeric_limits<uint64_t>::max() || in.free_vram_bytes <= reserved) {
        out.reason = "insufficient_vram";
        return out;
    }
    const uint64_t gross = in.free_vram_bytes - reserved;
    out.gross_available_bytes = gross;
    const double ov = std::clamp(in.alloc_overhead_frac, 0.0, 0.50);
    const uint64_t net = static_cast<uint64_t>(std::floor(static_cast<double>(gross) * (1.0 - ov)));
    out.net_available_bytes = net;
    uint64_t slots = net / in.single_expert_bytes;
    if (slots == 0) {
        out.reason = "below_one_slot";
        return out;
    }
    slots = std::min<uint64_t>(slots, in.total_model_experts);
    if (in.max_slots_cap > 0) {
        slots = std::min<uint64_t>(slots, in.max_slots_cap);
    }
    out.admitted_slots = static_cast<uint32_t>(slots);
    out.reason = (in.max_slots_cap > 0 && out.admitted_slots == in.max_slots_cap) ? "capped_by_user" : "admitted";
    return out;
}

// Smooth device-scaled runtime safety margin (CUDA Graphs, cuBLAS, driver allocator headroom).
// Preserves the exact legacy formula up to 4.5 GiB (zero regression on 4 GiB GPUs) and scales
// excess capacity smoothly above 4.5 GiB up to a 2 GiB cap so large GPUs never sit near OOM.
inline uint64_t compute_expert_cache_runtime_margin(uint64_t total_vram_bytes) {
    constexpr uint64_t kMiB = 1ULL << 20;
    constexpr uint64_t kSmallFloor = 32ULL * kMiB;
    constexpr uint64_t kSmallCeil  = 128ULL * kMiB;
    constexpr uint64_t kSmallVram  = 4608ULL * kMiB; // 4.5 GiB
    constexpr uint64_t kMaxMargin  = 2048ULL * kMiB; // 2.0 GiB
    if (total_vram_bytes == 0u) { return kSmallFloor; }
    const uint64_t base = std::clamp<uint64_t>(total_vram_bytes / 40ULL, kSmallFloor, kSmallCeil);
    if (total_vram_bytes <= kSmallVram) { return base; }
    const uint64_t extra = (total_vram_bytes - kSmallVram) / 7ULL;
    return std::min<uint64_t>(base + extra, kMaxMargin);
}

// Pure calculation for reactive mid-run VRAM reserve protection (single-group).
inline uint32_t compute_vram_pressure_target_slots(
        uint64_t free_vram_bytes,
        uint64_t reserve_bytes,
        uint64_t hysteresis_bytes,
        uint64_t single_expert_bytes,
        uint32_t current_slots) {
    if (current_slots == 0 || single_expert_bytes == 0 || reserve_bytes == 0 ||
        free_vram_bytes >= reserve_bytes) {
        return current_slots;
    }
    const uint64_t deficit = reserve_bytes - free_vram_bytes;
    const uint64_t release_target =
        (deficit > std::numeric_limits<uint64_t>::max() - hysteresis_bytes)
            ? std::numeric_limits<uint64_t>::max()
            : (deficit + hysteresis_bytes);
    const uint64_t drop_slots =
        (release_target > std::numeric_limits<uint64_t>::max() - (single_expert_bytes - 1u))
            ? static_cast<uint64_t>(current_slots)
            : ((release_target + single_expert_bytes - 1u) / single_expert_bytes);
    return (drop_slots >= static_cast<uint64_t>(current_slots))
               ? 0u
               : static_cast<uint32_t>(static_cast<uint64_t>(current_slots) - drop_slots);
}

// Exact layout key defining one homogeneous SoA arena pool within ExpertCache.
// Two MoE layers share a pool iff all 20 fields match identically (n_experts may vary per layer).
struct ExpertGroupKey {
    bool      fused     = false;
    ggml_type t_gu      = GGML_TYPE_F32;
    int64_t   ne_gu0    = 0;
    int64_t   ne_gu1    = 0;
    ggml_type t_g       = GGML_TYPE_F32;
    int64_t   ne_g0     = 0;
    int64_t   ne_g1     = 0;
    ggml_type t_u       = GGML_TYPE_F32;
    int64_t   ne_u0     = 0;
    int64_t   ne_u1     = 0;
    ggml_type t_d       = GGML_TYPE_F32;
    int64_t   ne_d0     = 0;
    int64_t   ne_d1     = 0;
    bool      has_ds    = false;
    ggml_type t_ds      = GGML_TYPE_F32;
    uint64_t  gu_stride = 0;
    uint64_t  g_stride  = 0;
    uint64_t  u_stride  = 0;
    uint64_t  d_stride  = 0;
    uint64_t  ds_stride = 0;

    bool operator==(const ExpertGroupKey & o) const;
    uint64_t slot_bytes() const {
        return (fused ? gu_stride : (g_stride + u_stride)) + d_stride + (has_ds ? ds_stride : 0u);
    }
    uint64_t piece_sum() const {
        return slot_bytes() + 256u;
    }
};

struct ExpertGroupBudgetSpec {
    uint64_t slot_bytes    = 0;
    uint32_t total_experts = 0;
};

struct ExpertGroupSpecProbe {
    ExpertGroupKey key{};
    uint32_t       n_layers      = 0;
    uint32_t       total_experts = 0;
};

struct ExpertBipolarFramePlan {
    bool         ok                  = false;
    const char * reason              = "disabled";
    uint64_t     raw_slot_bytes      = 0;
    uint64_t     ec_slot_bytes       = 0;
    uint64_t     scale_tail_bytes    = 0;
    uint64_t     tail_pad_bytes      = 0;
    uint64_t     max_off_in_frame    = 0;
    uint64_t     max_piece_sum       = 0;
    uint64_t     align_lcm           = 16;
    double       align_overhead_frac = 0.0;
    uint64_t     off_gu              = 0;
    uint64_t     off_g               = 0;
    uint64_t     off_u               = 0;
    uint64_t     off_d               = 0;
};

ExpertBipolarFramePlan compute_ec_bipolar_frame(
    const ExpertGroupKey &     key,
    uint32_t                   max_ec_slots,
    ggml_backend_buffer_type_t buft,
    uint64_t                   buf_align,
    double                     max_overhead_frac);

struct ExpertGroupBudgetResult {
    uint32_t admitted_slots  = 0;
    uint64_t allocated_bytes = 0;
};

struct ExpertCacheGroupBudgetInput {
    uint64_t                           free_vram_bytes         = 0;
    uint64_t                           total_vram_bytes        = 0;
    uint64_t                           extra_ws_reserved_bytes = 0;
    uint64_t                           kv_growth_reserve_bytes = 0;
    uint64_t                           device_staging_bytes    = 0;
    uint64_t                           vram_reserve_bytes      = 256ULL << 20;
    uint32_t                           max_slots_cap           = 0;
    double                             alloc_overhead_frac     = kDefaultExpertCacheAllocOverheadFrac;
    ZwaanPressureLevel                 host_pressure           = ZWAAN_PRESSURE_NORMAL;
    std::vector<ExpertGroupBudgetSpec> groups;
};

struct ExpertCacheGroupBudgetOutput {
    uint64_t                             gross_available_bytes = 0;
    uint64_t                             net_available_bytes   = 0;
    uint64_t                             reserved_total_bytes  = 0;
    uint64_t                             used_bytes            = 0;
    uint64_t                             unused_vram_bytes     = 0;
    uint32_t                             total_admitted_slots  = 0;
    uint32_t                             active_groups         = 0;
    const char *                         reason                = "disabled";
    std::string                          detail_reason;
    std::vector<ExpertGroupBudgetResult> groups;
};

// Pure byte-budgeted grouped VRAM admission (bit-identical to compute_expert_cache_budget when K == 1).
ExpertCacheGroupBudgetOutput compute_grouped_expert_cache_budget(const ExpertCacheGroupBudgetInput & in);

// Pure byte-budgeted reactive VRAM pressure target computation across active groups.
std::vector<uint32_t> compute_vram_pressure_group_targets(
    uint64_t                                   free_vram_bytes,
    uint64_t                                   reserve_bytes,
    uint64_t                                   hysteresis_bytes,
    const std::vector<ExpertGroupBudgetSpec> & active_groups,
    const std::vector<uint32_t> &              cur_slots);

// Separated host-pressure evaluation for ExpertCache (allocates GPU VRAM + small pinned host
// staging buffer, NOT multi-GiB anonymous RAM like CPU_REPACK).
inline ZwaanPressureLevel evaluate_expert_cache_host_pressure(
        const ZwaanHostMemorySnapshot & hsnap,
        uint64_t                        staging_bytes) {
    const size_t eff_avail = hsnap.effective_available_bytes();
    const size_t reserve   = hsnap.dynamic_os_reserve_bytes();
    const size_t stage_floor = static_cast<size_t>(
        std::min<uint64_t>(staging_bytes > (UINT64_MAX / 16u) ? UINT64_MAX : (staging_bytes * 16u),
                           static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
    const size_t min_avail_crit = std::max<size_t>(reserve, stage_floor);
    const size_t ample_ram_floor = std::max<size_t>(reserve * 2u, static_cast<size_t>(2ULL << 30));

    const bool psi_crit    = hsnap.psi_available && (hsnap.psi_full_avg10 >= 10.0 || hsnap.psi_some_avg10 >= 35.0);
    const bool psi_elev    = hsnap.psi_available && (hsnap.psi_full_avg10 >= 5.0 || hsnap.psi_some_avg10 >= 15.0);
    const bool ram_crit    = (eff_avail > 0 && eff_avail < min_avail_crit) ||
                             (eff_avail == 0 && hsnap.cgroup_limit_bytes > 0);
    const bool zram_ram_crit = hsnap.mem_total_bytes > 0 && hsnap.zram_compr_bytes > (hsnap.mem_total_bytes / 4u);
    const bool commit_crit = hsnap.win_commit_limit_bytes > 0 && hsnap.win_commit_avail_bytes < min_avail_crit;
    const bool commit_elev = hsnap.win_commit_limit_bytes > 0 && hsnap.win_commit_avail_bytes < (min_avail_crit * 7u) / 4u;
    const bool darwin_crit = hsnap.darwin_pressure_level >= 4;
    const bool darwin_elev = hsnap.darwin_pressure_level == 2;

    bool swap_exhausted = false;
    if (hsnap.swap_breakdown_available) {
        const bool disk_low = hsnap.disk_swap_total_bytes > 0 &&
                              hsnap.disk_swap_free_bytes < (hsnap.disk_swap_total_bytes / 8u);
        const bool zram_low = hsnap.zram_swap_total_bytes > 0 &&
                              hsnap.zram_swap_free_bytes < std::min<size_t>(size_t(256) << 20, hsnap.zram_swap_total_bytes / 16u);
        swap_exhausted = disk_low || zram_low;
    } else {
        swap_exhausted = hsnap.swap_total_bytes > 0 && hsnap.swap_free_bytes < (hsnap.swap_total_bytes / 8u);
    }

    const bool ample_ram = (eff_avail >= ample_ram_floor);
    const bool swap_crit = swap_exhausted && (!ample_ram || (!hsnap.psi_available && eff_avail == 0));

    if (psi_crit || ram_crit || zram_ram_crit || commit_crit || darwin_crit || swap_crit) {
        return ZWAAN_PRESSURE_CRITICAL;
    }
    if (psi_elev || swap_exhausted || commit_elev || darwin_elev ||
        (eff_avail > 0 && eff_avail < (min_avail_crit * 7u) / 4u)) {
        return ZWAAN_PRESSURE_ELEVATED;
    }
    return ZWAAN_PRESSURE_NORMAL;
}

struct ArgetrcProfile {
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
    uint32_t max_k = 0;
    uint64_t decode_records = 0;
    std::string model_fingerprint;
    std::vector<uint64_t> counts;
    std::vector<std::pair<uint16_t, uint16_t>> ranked_global;
};

bool load_argetrc_v1_profile(
    const std::string & path,
    uint32_t            expected_layers,
    uint32_t            expected_experts,
    const std::string & expected_fingerprint,
    ArgetrcProfile &    out,
    std::string *       err_out = nullptr);

struct AdaptivePromoInput {
    double   step_ema_us          = 0.0;  // Measured decode step wall EMA (0 = not yet measured)
    double   dma_per_promo_ema_us = 0.0;  // Measured full per-promotion wall cost (evict wait + staging memcpy + DMA + sync)
    double   promo_bytes_ema      = 0.0;  // Measured bytes per promotion EMA (0 = not yet measured)
    uint32_t total_free_slots     = 0;    // Current free main slots across active groups
    uint32_t total_main_cap       = 0;    // Total main slot capacity across active groups
    uint32_t num_cached_layers    = 0;    // Active cached MoE layers (model-proportional cap)
    uint32_t prev_budget          = 0;    // Previous step budget (for smooth backoff/ramp)
    uint32_t promo_queue_depth    = 0;    // Queued + inflight promoter jobs
    double   target_dma_frac      = 0.15; // Max fraction of decode step spent on cold-fill promo wall cost
    uint64_t max_bytes_per_tok    = 16ULL << 20; // General cold-fill staging+H2D byte-rate cap per token
};

// Pure measurement-driven per-token promotion budget (general across all MoE models).
uint32_t compute_adaptive_promo_budget(const AdaptivePromoInput & in);

struct ExpertCacheConfig {
    ExpertCacheMode mode                    = ExpertCacheMode::Off;
    std::string     profile_path;
    std::string     expected_fingerprint;
    uint32_t        max_slots_cap           = 0;
    uint64_t        extra_ws_reserved_bytes = 0;
    uint64_t        kv_growth_reserve_bytes = 0;
    uint64_t        vram_reserve_bytes      = 256ULL << 20;
    double          alloc_overhead_frac     = kDefaultExpertCacheAllocOverheadFrac;
    double          lfu_decay               = 0.995;
    double          lfu_hysteresis          = 1.15;
    double          lfu_min_admit_score     = 1.5;
    uint32_t        lfu_cooldown_tokens     = 8;
    uint32_t        lfu_max_promos_per_tok  = 0;     // 0 + !lfu_explicit_max_promos => adaptive auto mode
    bool            lfu_explicit_max_promos = false; // true honors lfu_max_promos_per_tok verbatim (incl. 0)
    bool            lfu_warm_start          = true;
    bool            lfu_fair_layer_rr       = true;
    uint32_t        lfu_fair_window_mult    = 3u;
    bool            meta_controller_enabled = false;
    MetaCacheOverrides meta_overrides{};
    uint32_t        shadow_scratch_slots    = 0u;
    bool            overlap_cpu_gpu         = false;
    bool            fail_next_promo_for_test = false;
    bool            force_null_events_for_test = false;
};

struct ExpertGroupStats {
    uint32_t  group_id             = 0;
    bool      active               = false;
    bool      fused                = false;
    ggml_type t_gate_up            = GGML_TYPE_F32;
    ggml_type t_gate               = GGML_TYPE_F32;
    ggml_type t_up                 = GGML_TYPE_F32;
    ggml_type t_down               = GGML_TYPE_F32;
    ggml_type t_down_scale         = GGML_TYPE_F32;
    bool      has_down_scale       = false;
    uint32_t  n_layers             = 0;
    uint32_t  total_experts        = 0;
    uint32_t  slot_base            = 0;
    uint32_t  capacity_slots       = 0;
    uint32_t  resident_slots       = 0;
    uint32_t  shadow_slots         = 0;
    uint64_t  slot_bytes           = 0;
    uint64_t  arena_vram_bytes     = 0;
    uint64_t  hits                 = 0;
    uint64_t  misses               = 0;
    uint64_t  hit_bytes            = 0;
    uint64_t  miss_bytes           = 0;
    uint64_t  evictions            = 0;
    uint64_t  promotions_completed = 0;
    uint64_t  promotions_failed    = 0;
    uint64_t  promo_bytes          = 0;
    uint64_t  promo_dma_us         = 0;
};

struct ExpertLayerStats {
    int32_t                layer_idx       = 0;
    int32_t                group_id        = -1;
    uint32_t               n_experts       = 0;
    ExpertLayerDisposition disposition     = ExpertLayerDisposition::DenseFfn;
    std::string            fallback_reason;
    uint64_t               hits            = 0;
    uint64_t               misses          = 0;
};

struct ExpertCacheStats {
    bool            active                   = false;
    ExpertCacheMode mode                     = ExpertCacheMode::Off;
    const char *    status_reason            = "disabled";
    std::string     detail_reason;
    uint32_t        capacity_slots           = 0;
    uint32_t        resident_slots           = 0;
    uint32_t        pinned_on_load           = 0;
    uint64_t        arena_vram_bytes         = 0;
    uint64_t        staging_host_bytes       = 0;
    uint64_t        single_expert_bytes      = 0;
    uint64_t        min_slot_bytes           = 0;
    uint64_t        max_slot_bytes           = 0;
    uint64_t        gross_budget_bytes       = 0;
    uint64_t        net_budget_bytes         = 0;
    uint64_t        unused_vram_bytes        = 0;
    uint64_t        post_init_free_vram_bytes = 0;
    uint32_t        num_groups               = 0;
    uint32_t        active_groups            = 0;
    uint32_t        total_moe_layers         = 0;
    uint32_t        cached_layers            = 0;
    uint32_t        fallback_cpu_layers      = 0;
    uint32_t        already_gpu_layers       = 0;
    uint32_t        dense_layers             = 0;
    bool            heterogeneous            = false;
    double          load_pin_ms              = 0.0;
    uint64_t        hits                     = 0;
    uint64_t        misses                   = 0;
    uint64_t        hit_bytes                = 0;
    uint64_t        miss_bytes               = 0;
    uint64_t        all_k_hit_layers         = 0;
    uint64_t        partial_hit_layers       = 0;
    uint64_t        zero_hit_layers          = 0;
    uint64_t        promotions_enqueued      = 0;
    uint64_t        promotions_completed     = 0;
    uint64_t        promotions_failed        = 0;
    uint64_t        promotions_skipped_busy  = 0;
    uint64_t        evictions                = 0;
    uint64_t        promo_bytes              = 0;
    uint64_t        promo_dma_us             = 0;
    uint64_t        promo_wait_evict_us      = 0;
    uint64_t        null_event_sync_fallbacks = 0;
    uint64_t        events_allocated         = 0;
    double          init_events_ms           = 0.0;
    uint64_t        vram_pressure_shrinks    = 0;
    uint64_t        owner_violations         = 0;
    uint64_t        tokens_observed          = 0;
    uint32_t        adaptive_promo_budget    = 0;
    bool            adaptive_promo_enabled   = false;
    std::vector<ExpertGroupStats> groups;
    std::vector<ExpertLayerStats> layers;

    double hit_rate() const {
        const uint64_t tot = hits + misses;
        return tot > 0 ? static_cast<double>(hits) / static_cast<double>(tot) : 0.0;
    }
    double byte_weighted_hit_rate() const {
        const uint64_t tot = hit_bytes + miss_bytes;
        return tot > 0 ? static_cast<double>(hit_bytes) / static_cast<double>(tot) : 0.0;
    }
    double promo_amortization() const {
        return promo_bytes > 0 ? static_cast<double>(hit_bytes) / static_cast<double>(promo_bytes) : 0.0;
    }
    double fill_ratio() const {
        return capacity_slots > 0 ? static_cast<double>(resident_slots) / static_cast<double>(capacity_slots) : 0.0;
    }
    double promos_per_tok() const {
        return tokens_observed > 0 ? static_cast<double>(promotions_completed) / static_cast<double>(tokens_observed) : 0.0;
    }
    double effective_promos_per_tok() const {
        return promos_per_tok();
    }
};

std::string format_expert_cache_summary(const ExpertCacheStats & st);
void        log_expert_cache_summary(const ExpertCacheStats & st);
void        emit_expert_cache_runtime_json_if_env(const ExpertCacheStats & st, bool hybrid_split_active);

struct ExpertArenaTensors {
    ggml_tensor * gate_up    = nullptr;
    ggml_tensor * gate       = nullptr;
    ggml_tensor * up         = nullptr;
    ggml_tensor * down       = nullptr;
    ggml_tensor * down_scale = nullptr;
    bool          fused      = false;
    uint32_t      capacity   = 0;
};

// Overflow-safe per-piece 64B-aligned staging buffer size (4096B rounded, <= SIZE_MAX).
bool checked_compute_expert_staging_bytes(const ExpertGroupKey & k, uint64_t & out_bytes);

struct LayerRawExpertDesc {
    const TensorDesc *     gate_up    = nullptr;
    const TensorDesc *     gate       = nullptr;
    const TensorDesc *     up         = nullptr;
    const TensorDesc *     down       = nullptr;
    const TensorDesc *     down_scale = nullptr;
    uint64_t               gu_stride  = 0;
    uint64_t               g_stride   = 0;
    uint64_t               u_stride   = 0;
    uint64_t               d_stride   = 0;
    uint64_t               ds_stride  = 0;
    uint32_t               n_experts  = 0;
    int32_t                group_id   = -1;
    ExpertLayerDisposition disposition = ExpertLayerDisposition::DenseFfn;
    std::string            fallback_reason;
    bool                   valid      = false;
};

class ExpertCache {
public:
    using ScopedDecodeOwner = SingleThreadOwner::ScopedGuard;

    ExpertCache() = default;
    ~ExpertCache();

    ExpertCache(const ExpertCache &) = delete;
    ExpertCache & operator=(const ExpertCache &) = delete;

    ScopedDecodeOwner acquire_decode_owner() { return ScopedDecodeOwner(decode_owner_); }
    uint64_t          owner_violations() const { return decode_owner_.violations(); }

    // Initializes grouped SoA arena(s) inside one contiguous device buffer, handles mixed quant/shape/
    // stride/fused/down_scale/n_experts layers natively, and degrades incompatible layers per-layer.
    bool init(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            compute_backend,
        const ExpertCacheConfig & cfg,
        std::string *             err_out = nullptr);

    // Frees 100% of GPU arena/staging VRAM (arena_vram_bytes == 0) while preserving status_reason,
    // detail_reason, budgets, unused_vram_bytes, and layer/group dispositions for observability.
    void release_arena_with_reason(const char * reason, const std::string & detail);
    void destroy();
    void reset_stats();

    // Drains async promoter, syncs compute+transfer streams, and resizes GPU arena(s) safely.
    bool resize_slots(uint32_t new_slots, std::string * err_out = nullptr);
    bool enforce_vram_reserve(std::string * err_out = nullptr);

    // Opt-in GLM Tier-B/C fixed-address elastic resize & cooperative KV reclaim (default nullptr = STW).
    static bool probe_group_specs(
        const NativeWeightModel &           model,
        std::vector<ExpertGroupSpecProbe> & out_groups,
        uint32_t *                          out_fallback_layers = nullptr,
        std::string *                       err_out = nullptr);
    bool init_on_glm_slab(
        const NativeWeightModel &      model,
        ggml_backend_dev_t             gpu_dev,
        ggml_backend_t                 compute_backend,
        const ExpertCacheConfig &      cfg,
        GlmElasticCoordinator &        coord,
        const ExpertBipolarFramePlan & frame,
        uint32_t                       initial_ec_slots,
        std::string *                  err_out = nullptr);
    void                    attach_glm_coordinator(GlmElasticCoordinator * coord);
    GlmElasticCoordinator * glm_coordinator() const;
    bool                    owns_arena_buf() const { return owns_arena_buf_; }
    bool                    elastic_resize_group_targets(const std::vector<uint32_t> & targets, std::string * err_out = nullptr);
    bool                    reclaim_elastic_slots_for_kv(uint32_t needed_chunks);
    bool                    reclaim_elastic_bytes_for_kv(uint64_t needed_bytes);
    uint32_t                allocated_capacity() const;

    // O(1) lock-free lookup during decode. Returns global slot index >= 0 if Ready/InUse, else -1.
    int32_t lookup_and_acquire(int32_t layer, int32_t expert_id, bool acquire = true);

    void release_acquired_slots(
        const int32_t *      slots,
        int32_t              n_slots,
        ggml_backend_event_t use_event,
        uint64_t             step,
        bool                 gpu_work_submitted = true);

    void observe_layer_decode(
        int32_t         layer,
        const int32_t * topk_ids,
        int32_t         k,
        int32_t         n_hits,
        uint64_t        step);

    void begin_decode_step(uint64_t step);
    void flush_promotions();

    void cancel_promotions() { cancel_flag_.store(true, std::memory_order_release); }
    void reset_cancel() { cancel_flag_.store(false, std::memory_order_release); }
    bool is_cancelled() const { return cancel_flag_.load(std::memory_order_acquire); }
    void set_fail_next_promo_for_test(bool v) { fail_next_promo_.store(v, std::memory_order_release); }
    void set_force_null_events_for_test(bool v) { force_null_events_for_test_ = v; }

    bool               active() const { return active_.load(std::memory_order_acquire); }
    bool               fused_gate_up() const { return arena_.fused; }
    uint32_t           capacity() const { return capacity_slots_.load(std::memory_order_acquire); }
    uint32_t           resident_slots() const { return resident_slots_.load(std::memory_order_acquire); }
    uint32_t           total_model_experts() const {
        return total_cacheable_experts_ > 0 ? total_cacheable_experts_ : (n_layers_ * n_experts_);
    }
    uint64_t           arena_generation() const { return arena_generation_.load(std::memory_order_acquire); }
    uint32_t           n_layers() const { return n_layers_; }
    uint32_t           n_experts() const { return n_experts_; }
    uint32_t           layer_n_experts(int32_t layer) const;
    uint32_t           num_groups() const { return static_cast<uint32_t>(groups_.size()); }
    int32_t            group_for_layer(int32_t layer) const;
    ExpertLayerDisposition layer_disposition(int32_t layer) const;
    ExpertArenaTensors arena() const { return arena_; }
    ExpertArenaTensors arena_for_group(int32_t group_id) const;
    ExpertArenaTensors arena_for_layer(int32_t layer) const;
    uint32_t           arena_slot_index(int32_t global_slot) const;
    bool               layer_holds_all_experts(int32_t layer) const;
    bool               all_cached_groups_hold_all() const;
    uint64_t           vram_reserve_bytes() const { return cfg_.vram_reserve_bytes; }

    uint32_t try_fill_free_slots_for_prefill(
        int32_t         layer,
        const int32_t * expert_ids,
        int32_t         n_ids,
        uint64_t        step);
    int32_t  try_stage_shadow_expert(int32_t layer, int32_t expert_id, uint64_t step);
    uint32_t main_capacity() const {
        std::lock_guard<std::mutex> lk(promo_mu_);
        const uint32_t cap = capacity_slots_.load(std::memory_order_acquire);
        const uint32_t sh  = std::min(shadow_slots_.load(std::memory_order_acquire), cap);
        return cap - sh;
    }
    uint32_t shadow_capacity() const {
        std::lock_guard<std::mutex> lk(promo_mu_);
        return std::min(shadow_slots_.load(std::memory_order_acquire), capacity_slots_.load(std::memory_order_acquire));
    }
    uint32_t main_capacity_for_group(int32_t group_id) const;
    uint32_t shadow_capacity_for_group(int32_t group_id) const;
    uint32_t group_free_slots_count(int32_t group_id) const;
    ExpertCachePolicy active_meta_policy() const {
        std::lock_guard<std::mutex> lk(promo_mu_);
        return meta_ctrl_.current_policy();
    }
    ExpertCacheControlParams active_meta_params() const {
        std::lock_guard<std::mutex> lk(promo_mu_);
        return meta_ctrl_.current_params();
    }
    MetaPolicyDecision update_meta_controller(const MetaCacheSignals & sig);
    ExpertCacheStats   stats() const;
    ExpertSlotState    slot_state(uint32_t slot) const;
    uint32_t           slot_refcount(uint32_t slot) const;

private:
    struct SlotEntry {
        std::atomic<uint8_t>  state{static_cast<uint8_t>(ExpertSlotState::Free)};
        std::atomic<uint32_t> refcount{0};
        std::atomic<bool>     use_pending{false};
        std::atomic<bool>     needs_compute_sync{false};
        int32_t               group_id        = -1;
        std::atomic<int32_t>  layer{-1};
        std::atomic<int32_t>  expert_id{-1};
        uint64_t              last_use_step   = 0;
        uint64_t              last_promo_step = 0;
        ggml_backend_event_t  use_event       = nullptr;
        ggml_backend_event_t  last_use_event  = nullptr;
        ggml_backend_event_t  ready_event     = nullptr;
    };

    struct GroupState {
        ExpertGroupKey        key{};
        ExpertArenaTensors    arena{};
        bool                  active               = false;
        bool                  reversed_arena_slots = false;
        uint32_t              n_layers             = 0;
        uint32_t              total_experts        = 0;
        uint32_t              slot_base            = 0;
        std::atomic<uint32_t> capacity{0};
        uint32_t              allocated_cap        = 0;
        uint32_t              max_physical_slots   = 0;
        std::atomic<uint32_t> main_cap{0};
        std::atomic<uint32_t> shadow_slots{0};
        uint32_t              victim_scan_cursor   = 0;
        uint32_t              shadow_cursor        = 0;
        std::atomic<uint64_t> arena_vram_bytes{0};
        std::vector<GlmChunkHandle> elastic_handles;
        std::vector<GlmChunkHandle> pending_reclaim_handles;
        std::vector<uint32_t> free_slots; // O(1) main-slot freelist [slot_base, slot_base + main_cap), guarded by promo_mu_
        std::atomic<uint32_t> resident_slots{0};
        std::atomic<uint64_t> hits{0};
        std::atomic<uint64_t> misses{0};
        std::atomic<uint64_t> hit_bytes{0};
        std::atomic<uint64_t> miss_bytes{0};
        std::atomic<uint64_t> evictions{0};
        std::atomic<uint64_t> promos_done{0};
        std::atomic<uint64_t> promos_fail{0};
        std::atomic<uint64_t> promo_bytes{0};
        std::atomic<uint64_t> promo_dma_us{0};
    };

    struct PromoJob {
        uint32_t slot      = 0;
        int32_t  layer     = 0;
        int32_t  expert_id = 0;
        int32_t  old_layer = -1;
        int32_t  old_exp   = -1;
        uint64_t step      = 0;
    };

    size_t pair_index(int32_t layer, int32_t expert_id) const {
        return layer_lookup_offset_[static_cast<size_t>(layer)] + static_cast<size_t>(expert_id);
    }
    bool allocate_grouped_arena(const std::vector<uint32_t> & group_caps, std::string * err_out);
    bool resize_group_targets(const std::vector<uint32_t> & targets, std::string * err_out);
    bool try_elastic_vram_pressure_shrink(const std::vector<uint32_t> & targets, std::string * err_out);
    void free_arena();
    bool copy_expert_sync_on_backend(
        ggml_backend_t  be,
        uint32_t        slot,
        int32_t         layer,
        int32_t         expert_id,
        uint8_t *       stage_ptr,
        size_t          stage_cap,
        uint64_t &      bytes_out,
        std::string *   err_out,
        bool            sync_after = true);
    bool read_raw_slice(
        const TensorDesc & td,
        uint64_t           offset_in_tensor,
        uint64_t           nbytes,
        uint8_t *          dst) const;
    void start_promoter();
    void stop_promoter();
    void promoter_loop();
    float decayed_lfu_score_mut(size_t idx, uint64_t step);
    void maybe_schedule_lfu_promo(int32_t layer, int32_t expert_id, uint64_t step);
    void sync_meta_and_shadow_after_resize();
    void rebuild_free_slots_locked();
    void update_adaptive_promo_budget();
    void wait_slot_use_complete(SlotEntry & s);
    uint32_t purge_queued_promos_for_range_locked(uint32_t begin_slot, uint32_t end_slot);
    bool retire_pending_reclaim_handles(GroupState & gs, bool sync_wait, uint32_t * out_retired = nullptr);
    struct ScopedPromoPause {
        ExpertCache & ec;
        explicit ScopedPromoPause(ExpertCache & e);
        ~ScopedPromoPause();
        ScopedPromoPause(const ScopedPromoPause &) = delete;
        ScopedPromoPause & operator=(const ScopedPromoPause &) = delete;
    };
    ggml_backend_event_t ensure_slot_event(ggml_backend_event_t & ev);
    bool adaptive_promo_active() const {
        return cfg_.mode == ExpertCacheMode::Lfu && !cfg_.meta_controller_enabled &&
               !cfg_.lfu_explicit_max_promos && cfg_.lfu_max_promos_per_tok == 0u;
    }

    const NativeWeightModel * model_           = nullptr;
    ggml_backend_dev_t        gpu_dev_         = nullptr;
    ggml_backend_t            compute_backend_ = nullptr;
    ggml_backend_t            xfer_backend_    = nullptr;
    bool                      owns_xfer_be_    = false;
    ggml_backend_buffer_t     arena_buf_       = nullptr;
    bool                      owns_arena_buf_  = true;
    ggml_context *            arena_ctx_       = nullptr;
    ExpertArenaTensors        arena_{};
    ggml_backend_buffer_t     stage_buf_       = nullptr;
    uint8_t *                 stage_ptr_       = nullptr;
    size_t                    stage_cap_       = 0;
    std::vector<uint8_t>      stage_fallback_;

    ExpertCacheConfig         cfg_{};
    SingleThreadOwner         decode_owner_;
    std::atomic<bool>         active_{false};
    std::atomic<uint32_t>     capacity_slots_{0};
    std::atomic<uint64_t>     arena_vram_bytes_{0};
    uint32_t                  n_layers_        = 0;
    uint32_t                  n_experts_       = 0;
    uint32_t                  total_cacheable_experts_ = 0;
    uint32_t                  total_moe_layers_ = 0;
    uint32_t                  dense_layers_    = 0;
    uint32_t                  already_gpu_layers_ = 0;
    uint32_t                  fallback_cpu_layers_ = 0;
    uint64_t                  slot_bytes_      = 0;
    uint64_t                  min_slot_bytes_  = 0;
    uint64_t                  max_slot_bytes_  = 0;
    std::vector<std::unique_ptr<GroupState>> groups_;
    std::vector<LayerRawExpertDesc>          raw_descs_;
    std::vector<uint32_t>                    layer_n_experts_;
    std::vector<size_t>                      layer_lookup_offset_;
    size_t                                   total_lookup_entries_ = 0;
    std::vector<int32_t>                     layer_group_;     // raw admitted group id (-1 if ungrouped)
    std::vector<ExpertLayerDisposition>      layer_disp_;
    std::vector<std::string>                 layer_fallback_reason_;
    std::unique_ptr<std::atomic<uint64_t>[]> layer_hits_;
    std::unique_ptr<std::atomic<uint64_t>[]> layer_misses_;
    std::unique_ptr<SlotEntry[]>             slots_;
    size_t                                   slots_count_ = 0;
    std::unique_ptr<std::atomic<int32_t>[]>  lookup_;

    std::vector<float>        lfu_scores_;
    std::vector<uint32_t>     lfu_last_decay_step_;
    uint64_t                  cur_step_        = 0;
    uint32_t                  promos_this_step_ = 0;
    std::atomic<uint32_t>     shadow_slots_{0};
    double                    step_ema_us_     = 0.0;
    uint64_t                  last_step_t_us_  = 0;
    double                    dma_per_promo_ema_us_ = 0.0; // guarded by promo_mu_ (full promo wall cost)
    double                    promo_bytes_ema_      = 0.0; // guarded by promo_mu_
    std::atomic<uint32_t>     last_adaptive_budget_{0};
    MetaAdaptiveExpertController meta_ctrl_{};

    // Lock order DAG: PagedKvCache::mu_ -> elastic_op_mu_ -> promo_mu_ -> GlmElasticCoordinator::mu_ -> ZwaanBufferPool::mu_.
    // promoter_loop() NEVER acquires elastic_op_mu_.
    mutable std::mutex        elastic_op_mu_;
    mutable std::mutex        promo_mu_;
    std::condition_variable   promo_cv_;
    std::condition_variable   promo_done_cv_;
    std::deque<PromoJob>      promo_q_;
    std::vector<uint8_t>      in_flight_promo_;
    uint32_t                  promo_inflight_    = 0;
    uint32_t                  promo_pause_count_ = 0;
    bool                      stop_promoter_     = false;
    std::thread               promoter_thread_;
    std::atomic<bool>         cancel_flag_{false};
    std::atomic<bool>         fail_next_promo_{false};
    bool                      force_null_events_for_test_ = false;
    std::atomic<uint64_t>     arena_generation_{0};
    GlmElasticCoordinator *   glm_coord_             = nullptr;
    uint64_t                  last_glm_bucket_epoch_ = 0;

    std::atomic<const char *> status_reason_{"disabled"};
    std::string               detail_reason_;
    uint32_t                  pinned_on_load_           = 0;
    uint64_t                  gross_budget_             = 0;
    uint64_t                  net_budget_               = 0;
    uint64_t                  unused_vram_bytes_        = 0;
    uint64_t                  post_init_free_vram_bytes_ = 0;
    double                    load_pin_ms_              = 0.0;
    std::atomic<uint64_t>     hits_{0};
    std::atomic<uint64_t>     misses_{0};
    std::atomic<uint64_t>     hit_bytes_{0};
    std::atomic<uint64_t>     miss_bytes_{0};
    std::atomic<uint64_t>     all_k_hits_{0};
    std::atomic<uint64_t>     partial_hits_{0};
    std::atomic<uint64_t>     zero_hits_{0};
    std::atomic<uint64_t>     promos_enq_{0};
    std::atomic<uint64_t>     promos_done_{0};
    std::atomic<uint64_t>     promos_fail_{0};
    std::atomic<uint64_t>     promos_busy_{0};
    std::atomic<uint64_t>     evictions_{0};
    std::atomic<uint64_t>     promo_bytes_{0};
    std::atomic<uint64_t>     promo_dma_us_{0};
    std::atomic<uint64_t>     promo_wait_evict_us_{0};
    std::atomic<uint64_t>     null_event_sync_fallbacks_{0};
    std::atomic<uint64_t>     events_allocated_{0};
    std::atomic<uint64_t>     init_events_us_{0};
    std::atomic<uint64_t>     vram_pressure_shrinks_{0};
    std::atomic<uint64_t>     tokens_obs_{0};
    std::atomic<uint32_t>     resident_slots_{0};
};

} // namespace zwaan::native
