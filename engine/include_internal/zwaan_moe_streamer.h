#pragma once
// Zwaan Native Layer-Major MoE Weight Streamer Implementation (Z4.3 / #28).
//
// Zero llama.cpp dependencies (pure libggml backend + event APIs).
// Implements IMoEWeightStreamer with:
//   - Bounded VRAM ring buffer (default ring_slots=2 double-buffering)
//   - Dedicated async transfer stream + event-based WAW/WAR/RAW synchronization
//   - Bounded HostPinned staging arena gated by live host RAM / swap pressure
//   - VramPinned (resident), HostPinned (DMA-staged), and HostMmap (zero-copy / direct-staged) tiers
//   - Dynamic hardware discovery, explicit budget enforcement, fail-closed errors
//   - Per-layer routing histogram & expert reuse telemetry

#include "zwaan_admission.h"
#include "zwaan_arch_desc.h"
#include "zwaan_moe_streaming.h"
#include "zwaan_weight_loader.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

enum class MoEPlacementPolicy : uint8_t {
    Default             = 0, // Existing behavior: experts follow layer on_gpu flag
    CpuExperts          = 1, // Non-expert weights on GPU, routed experts zero-copy HostMmap on CPU
    GpuStreamLayerMajor = 2, // Non-expert weights on GPU, routed experts streamed via bounded VRAM ring
    Mixed               = 3, // Pin hottest/earliest expert layers in VRAM budget, stream or CPU for rest
};

struct MoERoutingTelemetry {
    uint64_t total_selections      = 0;
    uint64_t unique_experts_sum    = 0;
    uint64_t layer_eval_events     = 0;
    uint64_t cache_hits            = 0;
    uint64_t cache_misses          = 0;
    uint64_t expert_bytes_loaded   = 0;
    std::vector<uint32_t> active_experts_per_layer;
    std::vector<uint64_t> selections_per_layer;
    std::vector<std::vector<uint32_t>> hit_histogram; // [layer_idx][expert_idx]

    double avg_unique_per_layer() const {
        return layer_eval_events > 0
            ? static_cast<double>(unique_experts_sum) / static_cast<double>(layer_eval_events)
            : 0.0;
    }
    double cache_hit_rate() const {
        const uint64_t tot = cache_hits + cache_misses;
        return tot > 0 ? static_cast<double>(cache_hits) / static_cast<double>(tot) : 0.0;
    }
};

struct MoEStreamExtendedStats {
    MoEStreamStats base{};
    uint64_t       vram_stage_bytes_alloc   = 0;
    uint64_t       vram_pinned_bytes_alloc  = 0;
    uint64_t       host_pin_bytes_alloc     = 0;
    uint64_t       total_transfer_us        = 0;
    uint64_t       overlap_us               = 0;
    uint64_t       expert_loads             = 0;
    uint64_t       sync_events_recorded     = 0;
    uint64_t       sync_events_waited       = 0;
    uint64_t       transfer_failures        = 0;
    uint32_t       active_ring_slots        = 0;
    bool           async_stream_active      = false;
    double         effective_h2d_gbps       = 0.0;
};

struct NativeMemoryEstimate {
    uint64_t non_expert_gpu_bytes      = 0;
    uint64_t non_expert_cpu_bytes      = 0;
    uint64_t resident_experts_gpu      = 0;
    uint64_t routed_experts_cpu_mmap   = 0; // non-repacked zero-copy CPU mmap routed experts (logical)
    uint64_t exp_mmap_logical_bytes    = 0; // all CPU-resident routed expert logical GGUF bytes
    uint64_t exp_mmap_resident_bytes   = 0; // mincore() resident file-backed mmap bytes for CPU routed experts
    uint64_t exp_repack_anon_bytes     = 0; // anonymous CPU_REPACK allocated bytes for routed experts
    uint64_t ple_table_mmap_bytes      = 0;
    uint64_t staging_vram_ring_bytes   = 0;
    uint64_t host_pinned_staging_bytes = 0;
    uint64_t kv_cache_bytes            = 0;
    uint64_t recurrent_state_bytes     = 0;
    uint64_t qsa_kpool_bytes           = 0;
    uint64_t checkpoint_budget_bytes   = 0;
    uint64_t tx_backup_bytes           = 0;
    uint64_t compute_workspace_gpu     = 0;
    uint64_t compute_workspace_cpu     = 0;
    uint64_t safety_reserve_bytes      = 0;
    uint64_t total_vram_required() const {
        auto add_sat = [](uint64_t a, uint64_t b) -> uint64_t {
            return (a > ~uint64_t{0} - b) ? ~uint64_t{0} : (a + b);
        };
        uint64_t s = 0;
        s = add_sat(s, non_expert_gpu_bytes);
        s = add_sat(s, resident_experts_gpu);
        s = add_sat(s, staging_vram_ring_bytes);
        s = add_sat(s, kv_cache_bytes);
        s = add_sat(s, recurrent_state_bytes);
        s = add_sat(s, qsa_kpool_bytes);
        s = add_sat(s, compute_workspace_gpu);
        s = add_sat(s, safety_reserve_bytes);
        return s;
    }
    uint64_t total_ram_required() const {
        auto add_sat = [](uint64_t a, uint64_t b) -> uint64_t {
            return (a > ~uint64_t{0} - b) ? ~uint64_t{0} : (a + b);
        };
        uint64_t s = 0;
        s = add_sat(s, non_expert_cpu_bytes);
        s = add_sat(s, exp_repack_anon_bytes);
        s = add_sat(s, host_pinned_staging_bytes);
        s = add_sat(s, checkpoint_budget_bytes);
        s = add_sat(s, tx_backup_bytes);
        s = add_sat(s, compute_workspace_cpu);
        return s;
    }
};

// Computes explicit pre-allocation memory budget accounting across all model & state domains.
NativeMemoryEstimate estimate_native_memory(
    const NativeWeightModel & model,
    int32_t                   n_ctx,
    int32_t                   n_seq_max,
    ggml_type                 kv_type_k,
    ggml_type                 kv_type_v,
    uint64_t                  vram_stage_budget_bytes,
    uint64_t                  host_pin_budget_bytes,
    uint64_t                  checkpoint_budget_bytes,
    bool                      enable_tx_backups,
    uint64_t                  safety_reserve_bytes,
    int32_t                   qsa_row_capacity = 0);

class NativeMoEStreamer final : public IMoEWeightStreamer {
public:
    NativeMoEStreamer() = default;
    ~NativeMoEStreamer() override;

    NativeMoEStreamer(const NativeMoEStreamer &) = delete;
    NativeMoEStreamer & operator=(const NativeMoEStreamer &) = delete;

    // Bind model, target GPU device, compute backend stream (for event ordering),
    // and optional explicit VRAM safety reserve. Must be called before plan_layers().
    MoEStreamStatus init(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_device,
        ggml_backend_t            compute_backend,
        uint64_t                  vram_reserve_bytes = 256ULL << 20,
        std::string *             err_out            = nullptr);

    MoEStreamStatus plan_layers(
        const std::vector<MoEStreamLayerPlan> & plans,
        const MoEStreamConfig &                 cfg,
        std::string *                           err_out) override;

    MoEStreamStatus prefetch_layer(int32_t layer_idx, std::string * err_out) override;
    MoEStreamStatus wait_layer(
        int32_t         layer_idx,
        ggml_tensor *&  out_gate_exps,
        ggml_tensor *&  out_up_exps,
        ggml_tensor *&  out_down_exps,
        ggml_tensor *&  out_gate_up_exps,
        std::string *   err_out) override;
    // Also returns staged per-expert down scale tensor (nullptr if model has none).
    ggml_tensor *   staged_down_scale(int32_t layer_idx) const;

    void            release_layer(int32_t layer_idx) override;
    void            reset() override;
    void            destroy();

    MoEStreamStats         stats() const override { return ext_stats_.base; }
    MoEStreamExtendedStats extended_stats() const;
    bool                   enabled() const override { return enabled_; }

    // Cancellation & deterministic failure injection (for robustness testing).
    void cancel() { cancel_flag_.store(true, std::memory_order_release); }
    void reset_cancel() { cancel_flag_.store(false, std::memory_order_release); }
    void set_fail_next_transfer_for_test(bool fail) { fail_next_transfer_.store(fail, std::memory_order_release); }

    // Routing distribution & reuse telemetry across executed layers.
    void init_routing_telemetry(int32_t n_layers, int32_t n_experts);
    void record_routing_selections(
        int32_t         layer_idx,
        const int32_t * topk_ids,
        int32_t         n_used,
        int32_t         n_tokens,
        uint64_t        bytes_per_expert);
    const MoERoutingTelemetry & routing_telemetry() const { return routing_; }
    void reset_routing_telemetry();

    // Query effective planned residence for a layer.
    MoEStreamTier layer_residence(int32_t layer_idx) const;
    bool          is_layer_pinned_on_gpu(int32_t layer_idx) const;

private:
    enum class SlotState : uint8_t {
        Free       = 0,
        Prefetching = 1,
        Ready      = 2,
        InCompute  = 3,
    };

    struct LayerExpertTensors {
        ggml_tensor * gate_exps    = nullptr;
        ggml_tensor * up_exps      = nullptr;
        ggml_tensor * down_exps    = nullptr;
        ggml_tensor * gate_up_exps = nullptr;
        ggml_tensor * down_scale   = nullptr;
        uint64_t      total_bytes  = 0;
        bool          is_moe       = false;
    };

    struct RingSlot {
        ggml_backend_buffer_t buffer        = nullptr;
        uint8_t *             base          = nullptr;
        size_t                capacity      = 0;
        ggml_backend_buffer_t host_stage_buf = nullptr; // per-slot pinned staging eliminates WAR race across async DMA
        uint8_t *             host_stage_ptr = nullptr;
        size_t                host_stage_cap = 0;
        ggml_context *        meta_ctx      = nullptr;
        ggml_tensor *         gate_exps     = nullptr;
        ggml_tensor *         up_exps       = nullptr;
        ggml_tensor *         down_exps     = nullptr;
        ggml_tensor *         gate_up_exps  = nullptr;
        ggml_tensor *         down_scale    = nullptr;
        ggml_backend_event_t  xfer_done     = nullptr;
        ggml_backend_event_t  compute_done  = nullptr;
        bool                  xfer_pending  = false;
        bool                  comp_pending  = false;
        int32_t               layer_idx     = -1;
        SlotState             state         = SlotState::Free;
        uint64_t              last_use_seq  = 0;
        uint64_t              xfer_start_ns = 0;
        uint64_t              xfer_bytes    = 0;
    };

    struct HostPinSlot {
        ggml_backend_buffer_t buffer   = nullptr;
        uint8_t *             base     = nullptr;
        size_t                capacity = 0;
        int32_t               layer_idx = -1;
    };

    void release_ring_and_pins();
    int32_t find_layer_slot(int32_t layer_idx) const;
    int32_t acquire_free_slot(std::string * err_out);
    MoEStreamStatus bind_slot_tensors(RingSlot & slot, const LayerExpertTensors & src, std::string * err_out);
    MoEStreamStatus stage_host_pinned_bytes(int32_t layer_idx, const LayerExpertTensors & src, uint8_t *& out_ptr, std::string * err_out);
    bool check_swap_pressure(uint64_t need_bytes, std::string * err_out);

    const NativeWeightModel * model_              = nullptr;
    ggml_backend_dev_t        gpu_device_         = nullptr;
    ggml_backend_t            compute_backend_    = nullptr;
    ggml_backend_t            transfer_backend_   = nullptr;
    bool                      owns_xfer_backend_  = false;
    uint64_t                  vram_reserve_bytes_ = 256ULL << 20;

    MoEStreamConfig           cfg_{};
    bool                      enabled_            = false;
    uint64_t                  use_clock_          = 0;
    size_t                    max_layer_bytes_    = 0;

    std::vector<LayerExpertTensors> layer_src_;
    std::vector<MoEStreamLayerPlan> layer_plans_;
    std::vector<RingSlot>           ring_;
    std::vector<HostPinSlot>        host_pins_;
    uint64_t                        host_pin_used_bytes_ = 0;

    // Pinned staging scratch when copying directly from HostMmap without exceeding host_pin_budget.
    ggml_backend_buffer_t           mmap_stage_buf_   = nullptr;
    uint8_t *                       mmap_stage_ptr_   = nullptr;
    size_t                          mmap_stage_cap_   = 0;

    MoEStreamExtendedStats          ext_stats_{};
    MoERoutingTelemetry             routing_{};
    std::vector<uint8_t>            routing_seen_scratch_;

    std::atomic<bool>               cancel_flag_{false};
    std::atomic<bool>               fail_next_transfer_{false};
};

} // namespace zwaan::native
