#pragma once
// Zwaan Native Layer-Major MoE Streaming Interface (Z4.3 / #28 preparation).
//
// Header-only contract defining ownership, double-buffered prefetch lifecycle,
// memory tier accounting, and fail-closed status semantics.
// Zero llama.cpp dependencies. No premature streaming implementation in Z4.2.

#include "ggml.h"

#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

enum class MoEStreamTier : uint8_t {
    VramPinned = 0, // Permanently resident on GPU VRAM
    HostPinned = 1, // Pinned host RAM staged via async H2D DMA into double-buffered VRAM slot
    HostMmap   = 2, // Pageable mmap backing (requires RAM headroom & swap-pressure gate)
};

enum class MoEStreamStatus : int32_t {
    Ok             = 0,
    NotImplemented = 1,
    InvalidLayer   = 2,
    OutOfBudget    = 3,
    SwapPressure   = 4,
    TransferFailed = 5,
    Cancelled      = 6,
};

struct MoEStreamConfig {
    uint64_t vram_stage_budget_bytes = 0;     // 0 = disabled / no streaming arena
    uint64_t host_pin_budget_bytes   = 0;     // bounded pinned RAM ceiling
    uint32_t ring_slots              = 2;     // double-buffering default for Z4.3
    bool     async_prefetch          = true;  // overlap layer il+1 H2D with layer il compute
    bool     enforce_swap_guard      = true;  // refuse promotion under tight-RAM / PSI pressure
};

struct MoEStreamLayerPlan {
    int32_t       layer_idx        = -1;
    MoEStreamTier residence        = MoEStreamTier::HostMmap;
    uint64_t      expert_bytes     = 0;
    uint64_t      non_expert_bytes = 0;
};

struct MoEStreamStats {
    uint64_t prefetch_requests = 0;
    uint64_t dma_bytes_h2d     = 0;
    uint64_t dma_wait_us       = 0;
    uint64_t stage_hits        = 0;
    uint64_t stage_misses      = 0;
    uint64_t swap_guard_trips  = 0;
};

// Pure interface consumed by future Z4.3 graph/runner integration (#28).
// Hybrid/dense runners never hold raw CUDA streams or model-name branches.
class IMoEWeightStreamer {
public:
    virtual ~IMoEWeightStreamer() = default;

    virtual MoEStreamStatus plan_layers(
        const std::vector<MoEStreamLayerPlan> & plans,
        const MoEStreamConfig &                 cfg,
        std::string *                           err_out) = 0;

    virtual MoEStreamStatus prefetch_layer(int32_t layer_idx, std::string * err_out) = 0;
    virtual MoEStreamStatus wait_layer(int32_t layer_idx, ggml_tensor *& out_gate_exps,
                                       ggml_tensor *& out_up_exps, ggml_tensor *& out_down_exps,
                                       ggml_tensor *& out_gate_up_exps, std::string * err_out) = 0;
    virtual void            release_layer(int32_t layer_idx) = 0;
    virtual void            reset() = 0;
    virtual MoEStreamStats  stats() const = 0;
    virtual bool            enabled() const = 0;
};

// Explicit fail-closed stub used throughout Z4.2 (zero silent fallback).
class DisabledMoEStreamer final : public IMoEWeightStreamer {
public:
    MoEStreamStatus plan_layers(
            const std::vector<MoEStreamLayerPlan> &,
            const MoEStreamConfig &,
            std::string * err_out) override {
        if (err_out) { *err_out = "native layer-major MoE streaming is deferred to Z4.3 (#28)"; }
        return MoEStreamStatus::NotImplemented;
    }

    MoEStreamStatus prefetch_layer(int32_t, std::string * err_out) override {
        if (err_out) { *err_out = "native layer-major MoE streaming is deferred to Z4.3 (#28)"; }
        return MoEStreamStatus::NotImplemented;
    }

    MoEStreamStatus wait_layer(
            int32_t,
            ggml_tensor *& out_gate_exps,
            ggml_tensor *& out_up_exps,
            ggml_tensor *& out_down_exps,
            ggml_tensor *& out_gate_up_exps,
            std::string * err_out) override {
        out_gate_exps = out_up_exps = out_down_exps = out_gate_up_exps = nullptr;
        if (err_out) { *err_out = "native layer-major MoE streaming is deferred to Z4.3 (#28)"; }
        return MoEStreamStatus::NotImplemented;
    }

    void           release_layer(int32_t) override {}
    void           reset() override {}
    MoEStreamStats stats() const override { return {}; }
    bool           enabled() const override { return false; }
};

} // namespace zwaan::native
