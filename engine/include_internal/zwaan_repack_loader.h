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

// Pure dynamic admission & worker-budget calculator (unit-testable with synthetic snapshots).
RepackHeadroomPlan plan_cpu_repack_headroom(
    const ZwaanHostMemorySnapshot & hsnap,
    uint64_t                        total_repack_bytes,
    uint64_t                        max_source_bytes,
    int32_t                         requested_workers,
    size_t                          n_candidates,
    bool                            repack_overflow);

// Attempts selective parallel CPU_REPACK for eligible Q4_0/Q4_K MoE expert tensors.
// Populates `anon_host_names`, updates `stats`, and returns the remaining non-repacked
// CPU tensors in `out_remaining_cpu` (on any rollback/skip, returns all original `cpu_list`).
void materialize_cpu_repack_tensors(
    const NativeGgufModel &              gguf,
    ModelWeightStore &                   weight_store,
    const WeightMaterializeOptions &     options,
    const std::vector<PendingCpuTensor> & cpu_list,
    std::unordered_set<std::string> &    anon_host_names,
    WeightMaterializeStats &             stats,
    std::vector<PendingCpuTensor> &      out_remaining_cpu);

} // namespace zwaan::native
