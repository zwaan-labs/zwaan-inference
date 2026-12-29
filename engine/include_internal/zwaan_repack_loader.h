#pragma once
// Parallel selective CPU_REPACK loader extracted from zwaan_weight_loader.cpp (Z6.4).
//
// Zero llama.cpp dependencies.
// Handles:
//   - Q4_0 / Q4_K *_exps.weight candidate filtering (Q2_K remains strictly rejected)
//   - Dynamic OS/model-aware headroom & worker count clamping (replaces hardcoded 4 GiB)
//   - Parallel tensor-level repacking across physical P-cores with safe deterministic rollback
//   - Clean coexistence with ExpertCache (ExpertCache reads raw un-repacked GGUF bytes while
//     CPU_REPACK reclaims clean source mmap pages via MADV_DONTNEED + pressure-aware fadvise)

#include "zwaan_admission.h"
#include "zwaan_weight_loader.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace zwaan::native {

struct PendingCpuTensor {
    const TensorDesc * desc   = nullptr;
    ggml_tensor *      tensor = nullptr;
};

struct RepackHeadroomPlan {
    bool     allowed         = false;
    uint64_t reserve_bytes   = 0; // dynamic OS + model-scaled headroom floor
    uint64_t min_free_bytes  = 0; // total_repack + peak_source + reserve
    int32_t  workers         = 1; // clamped to fit peak concurrent source pages safely
    RepackSkipReason skip_reason = RepackSkipReason::None;
};

// GGML's CPU_REPACK buffer type sets .is_host = nullptr (repack.cpp:5271), so
// ggml_backend_buffer_is_host() returns false for repacked host MoE experts.
// Treat both regular host buffers and CPU_REPACK buffers as CPU-resident.
inline bool is_cpu_repack_buffer(ggml_backend_buffer_t buf) {
    if (!buf) { return false; }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    const char * nm = buft ? ggml_backend_buft_name(buft) : nullptr;
    return nm && std::strcmp(nm, "CPU_REPACK") == 0;
}

inline bool is_host_or_cpu_repack_buffer(ggml_backend_buffer_t buf) {
    if (!buf) { return false; }
    if (ggml_backend_buffer_is_host(buf)) { return true; }
    return is_cpu_repack_buffer(buf);
}

// Global POSIX_FADV_DONTNEED policy during CPU_REPACK: evict clean OS page cache on real
// RAM/swap/zram/proc_vmswap/cgroup/commit/darwin pressure or tight headroom, but do NOT
// self-evict clean model pages solely due to transient clean read-in PSI stalls.
inline bool should_evict_repack_os_cache_during_repack(
        const ZwaanHostMemorySnapshot & live_h,
        uint64_t                        evict_reserve_bytes) {
    ZwaanHostMemorySnapshot no_psi = live_h;
    no_psi.psi_available = false;
    if (no_psi.pressure_level() != ZWAAN_PRESSURE_NORMAL) {
        return true;
    }
    const uint64_t eff_avail = static_cast<uint64_t>(live_h.effective_available_bytes());
    if (eff_avail == 0) {
        return live_h.cgroup_limit_bytes > 0;
    }
    const auto eff_free = live_h.effective_free_bytes_opt();
    if (eff_free.has_value() && static_cast<uint64_t>(*eff_free) < evict_reserve_bytes) {
        return true;
    }
    return eff_avail < evict_reserve_bytes;
}

// Pure dynamic admission & worker-budget calculator (unit-testable with synthetic snapshots).
RepackHeadroomPlan plan_cpu_repack_headroom(
    const ZwaanHostMemorySnapshot & hsnap,
    uint64_t                        total_repack_bytes,
    uint64_t                        max_source_bytes,
    int32_t                         requested_workers,
    size_t                          n_candidates,
    bool                            repack_overflow);

// Attempts selective parallel CPU_REPACK (or Zwaan native D-04 Q4_0x8 when ZWAAN_CPU_REPACK=native)
// for eligible MoE expert tensors. Populates `anon_host_names`, updates `stats`, and returns the
// remaining non-repacked CPU tensors in `out_remaining_cpu` (on any rollback/skip, returns all `cpu_list`).
void materialize_cpu_repack_tensors(
    const NativeGgufModel &                                       gguf,
    ModelWeightStore &                                            weight_store,
    const WeightMaterializeOptions &                              options,
    const std::vector<PendingCpuTensor> &                         cpu_list,
    std::unordered_set<std::string> &                             anon_host_names,
    WeightMaterializeStats &                                      stats,
    std::vector<PendingCpuTensor> &                               out_remaining_cpu,
    std::vector<std::unique_ptr<NativeQ40Binding>> *                     out_native_q40_store = nullptr,
    std::unordered_map<const ggml_tensor *, q40::CustomQ40MatMulCtx *> * out_native_q40_map = nullptr,
    std::vector<std::unique_ptr<NativeQ4KBinding>> *                     out_native_q4k_store = nullptr,
    std::unordered_map<const ggml_tensor *, q4k::CustomQ4KMatMulCtx *> * out_native_q4k_map = nullptr);

} // namespace zwaan::native
