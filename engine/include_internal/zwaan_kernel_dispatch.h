#pragma once
// Zwaan Modular Adaptive Kernel Dispatch (Z10B-25 / D-05 / RFC 07).
//
// Zero llama.cpp dependencies, zero new GGML patches, zero machine-name hardcoding.
// Strict precedence: Explicit user override > Safety/Quality gate > Autotune profile > Analytical default.

#include "zwaan_cpu_isa.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

// Extended ISA capability bits probed cleanly outside zwaan_cpu_isa.h (no unowned file edit).
struct ExtendedCpuIsaCaps {
    bool     avx512_bf16          = false;
    bool     amx_tile             = false;
    bool     amx_int8             = false;
    bool     amx_bf16             = false;
    bool     arm_sve              = false;
    uint32_t arm_sve_vl_bytes     = 0;
    bool     exec_verified        = false;
    bool     os_xcomp_perm_amx    = false;
    bool     supports_amx_prefill = false; // requires amx_int8 && os_xcomp_perm_amx
};

ExtendedCpuIsaCaps probe_extended_cpu_isa();

// Multi-group (>64 logical processors) topology summary for Windows Group >= 1 readiness (#33).
struct LogicalGroupSpan {
    uint16_t group_id   = 0;
    uint64_t mask       = 0;
    uint8_t  eff_class  = 0;
    uint32_t core_count = 0;
};

struct ExtendedTopologyInfo {
    int32_t                       total_logical_cores = 1;
    int32_t                       total_physical_cores = 1;
    uint16_t                      processor_groups    = 1;
    bool                          is_hybrid           = false;
    bool                          has_gt64_lp         = false;
    std::vector<LogicalGroupSpan> groups;
};

ExtendedTopologyInfo probe_extended_cpu_topology();

// Portable best-effort thread scheduling hint: macOS QoS, Linux/Win32 safe no-op here.
bool set_current_thread_qos(bool interactive);

// Backend kind matching RFC 07 §4 cross-platform dispatch predicates.
enum class DispatchBackendKind : uint8_t {
    CpuOnly = 0,
    Cuda,
    Rocm,
    Vulkan,
    Metal,
};

enum class QualityDispatchMode : uint8_t {
    Exact = 0,       // default lossless F16 KV, FA=ON
    BalancedKv,      // permits policy-gated Q8_0 KV (hd <= 256)
    StrictF32Acc,    // #35: bypass SM75/SM86 MMA_F16 FA accumulation drift -> Standard / F32 acc
};

struct DispatchHardwareCaps {
    DispatchBackendKind backend             = DispatchBackendKind::CpuOnly;
    bool                is_unified_memory   = false;
    bool                is_rocm_apu         = false;
    int32_t             sm_count            = 0;     // CUDA SMs (0 if unknown / non-CUDA)
    int32_t             compute_cap_major   = 0;
    int32_t             compute_cap_minor   = 0;
    uint64_t            vram_free_bytes     = 0;
    uint64_t            vram_total_bytes    = 0;
    bool                supports_fa         = true;
    bool                supports_block_table_fa = false; // false on pinned 1579b02 (#30)
    bool                supports_vulkan_fp16 = false;
    bool                supports_vulkan_coopmat = false;
    int32_t             physical_cores      = 1;
    int32_t             logical_cores       = 1;
    bool                cpu_is_hybrid       = false;
    CpuIsaProbeResult   isa{};
    ExtendedCpuIsaCaps  ext_isa{};
};

struct DispatchWorkloadDesc {
    int32_t             n_tokens          = 1;
    int32_t             n_kv              = 0;
    int32_t             head_dim_max      = 128;
    bool                paged_kv          = false;
    bool                has_paged_holes   = false; // Z77-FAOFF-01
    bool                is_serving_daemon = false;
    bool                has_routed_moe    = false;
    QualityDispatchMode quality_mode      = QualityDispatchMode::Exact;
};

struct DispatchUserOverrides {
    bool has_graph_opt     = false; bool graph_opt_val     = false;
    bool has_flash_attn    = false; bool flash_attn_val    = true;
    bool has_mixed_batch   = false; bool mixed_batch_val   = true;
    bool has_warmup_prefill = false; bool warmup_prefill_val = false;
    bool disable_adaptive  = false; // --no-adaptive-dispatch rollback invariant
};

struct KernelDispatchPlan {
    bool        use_flash_attn      = true;
    bool        use_strict_f32_acc  = false;
    bool        use_indirect_bt_fa  = false;
    bool        enable_cuda_graphs  = true;
    bool        enable_graph_opt    = false; // gated n_SM >= 64 (or explicit override)
    bool        enable_mixed_batch  = true;
    bool        enable_amx_prefill  = false;
    bool        warmup_prefill      = false;
    bool        skip_pcie_promoter  = false; // true on UMA / Metal / ROCm APU
    bool        use_std_fa_fallback = false;
    uint32_t    bucket_n_tokens     = 1;
    uint32_t    bucket_n_kv         = 256;
    bool        fa_off_hole_warning = false; // Z77-FAOFF-01 diagnostic
    const char * reason             = "analytical_default";
    std::string diagnostic;
};

// Shape-bucket canonicalizer (RFC 07 §3.3):
// n_tokens in {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}, n_kv rounded to 256-row FA alignment.
// Only pads n_tokens when padding overhead < max_pad_frac (default 5%) unless masked tail allowed.
struct ShapeBucketResult {
    int32_t bucket_n_tokens = 1;
    int32_t bucket_n_kv     = 256;
    bool    tokens_padded   = false;
    double  pad_overhead    = 0.0;
};

ShapeBucketResult canonicalize_graph_shape_bucket(
    int32_t n_tokens,
    int32_t n_kv,
    bool    mask_hides_tail = false,
    double  max_pad_frac    = 0.05);

// Fixed-size zero-allocation CUDA Graph error-910 circuit breaker (RFC 07 §3.3).
// Trips when > max_recaptures_in_window (default 3) error-910 recaptures occur in 64 steps,
// cleanly dropping mixed-batch mode back to staged prefill/decode fallback.
class CudaGraphCircuitBreaker {
public:
    static constexpr size_t   kWindowSteps         = 64;
    static constexpr uint32_t kDefaultTripCount    = 3;
    static constexpr uint32_t kDefaultCooldownSteps = 128;

    explicit CudaGraphCircuitBreaker(
        uint32_t trip_after_gt = kDefaultTripCount,
        uint32_t cooldown_steps = kDefaultCooldownSteps)
        : trip_after_gt_(trip_after_gt), cooldown_steps_(cooldown_steps) {}

    // Returns true if circuit breaker is currently tripped (disable mixed batch).
    bool record_step(bool had_error_910, bool had_bucket_wraparound = false);
    bool is_tripped() const { return tripped_; }
    uint32_t total_trips() const { return total_trips_; }
    uint32_t recent_error_910_count() const;
    void reset();

private:
    std::array<uint8_t, kWindowSteps> ring_{};
    size_t   pos_            = 0;
    uint32_t trip_after_gt_  = kDefaultTripCount;
    uint32_t cooldown_steps_ = kDefaultCooldownSteps;
    uint32_t cooldown_rem_   = 0;
    uint32_t total_trips_    = 0;
    bool     tripped_        = false;
};

// Pure modular kernel & graph dispatch policy evaluator (unit-testable across synthetic HW tiers).
KernelDispatchPlan resolve_kernel_dispatch(
    const DispatchHardwareCaps &    hw,
    const DispatchWorkloadDesc &    wl,
    const DispatchUserOverrides &   ov,
    bool                            autotune_graph_opt = false,
    const CudaGraphCircuitBreaker * breaker = nullptr);

} // namespace zwaan::native
