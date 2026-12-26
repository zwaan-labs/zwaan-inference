#pragma once
// Zwaan Native mmap & Residency Policy Controller (G2.5).
//
// Zero llama.cpp dependencies, zero global singletons.
// Separates four physical memory domains cleanly (never double-counting resident pages
// and never applying MADV_DONTNEED to anonymous RAM):
//   1. FileBackedLazy       — cold mmap tensors, PLE/N-gram tables (MADV_RANDOM, demand-paged)
//   2. FileBackedStreaming  — mmap MoE expert working-set (MADV_SEQUENTIAL / MADV_NORMAL, reclaimable)
//   3. AnonRepacked         — CPU_REPACK or non-mmap anonymous host weights (never MADV_DONTNEED)
//   4. MutableRuntime       — KV cache, recurrent state, pinned staging, activations (non-reclaimable)

#include "zwaan_admission.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_sequence_boundary.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace zwaan::native {

enum class TensorMemoryDomain : uint8_t {
    FileBackedLazy      = 0,
    FileBackedStreaming = 1,
    AnonRepacked        = 2,
    MutableRuntime      = 3,
    DeviceOffloaded     = 4,
};

enum class AccessPatternAdvice : uint8_t {
    Normal     = 0,
    Random     = 1,
    Sequential = 2,
    DontNeed   = 3,
};

struct ProcessMemoryProbe {
    uint64_t rss_bytes       = 0;
    uint64_t pss_bytes       = 0;
    uint64_t rss_anon_bytes  = 0;
    uint64_t rss_file_bytes  = 0;
    uint64_t swap_bytes      = 0;
    uint64_t minor_faults    = 0;
    uint64_t major_faults    = 0;
};

struct ResidencySnapshot {
    // Non-overlapping physical accounting across memory domains (bytes).
    uint64_t file_mapped_virtual_bytes   = 0; // Virtual mmap footprint (NOT physical RAM!)
    uint64_t file_lazy_total_bytes       = 0; // e.g. PLE/N-gram tables & cold tensors
    uint64_t file_streaming_total_bytes  = 0; // Host MoE working-set mapped from GGUF
    uint64_t file_resident_bytes         = 0; // Actual OS page-cache resident bytes measured via mincore()
    uint64_t anon_repacked_bytes         = 0; // CPU_REPACK / non-mmap anonymous weights
    uint64_t mutable_runtime_bytes       = 0; // KV / recurrent / staging / pinned
    uint64_t device_offloaded_bytes      = 0; // Weights copied to discrete GPU
    uint64_t repacked_source_mmap_resident_bytes = 0; // Clean source GGUF mmap pages still resident for AnonRepacked tensors
    uint64_t reclaimed_file_bytes        = 0; // Cumulative clean file-backed pages reclaimed via madvise/fadvise

    double   moe_residency_fraction      = 0.0; // [0.0, 1.0] measured via mincore() on FileBackedStreaming tensors
    ZwaanPressureLevel pressure_level    = ZWAAN_PRESSURE_NORMAL;
    ProcessMemoryProbe proc_mem          = {};
};

struct TensorResidencyPolicy {
    size_t              tensor_index = 0;
    TensorMemoryDomain  domain       = TensorMemoryDomain::FileBackedLazy;
    AccessPatternAdvice advice       = AccessPatternAdvice::Normal;
    int32_t             layer_index  = -1;
};

// Probe current Linux process RSS, PSS (from /proc/self/smaps_rollup), RssAnon/RssFile, swap, and page faults.
ProcessMemoryProbe probe_process_memory();

// Reclaim strictly interior whole pages of a read-only file-backed mmap range.
// Never spills onto neighboring tensors sharing a boundary page and never touches anonymous RAM.
struct ReclaimRangeStats {
    uint64_t madv_requested_bytes = 0; // Interior whole pages passed to madvise(MADV_DONTNEED/MADV_FREE)
    uint64_t fadv_evicted_bytes   = 0; // Interior whole pages passed to posix_fadvise(POSIX_FADV_DONTNEED)
    bool     fadv_evicted         = false;
};

ReclaimRangeStats reclaim_mapped_file_range_detailed(
    const uint8_t * ptr,
    uint64_t        len,
    int             fd,
    uint64_t        file_offset,
    bool            evict_os_page_cache);

uint64_t reclaim_mapped_file_range(
    const uint8_t * ptr,
    uint64_t        len,
    int             fd,
    uint64_t        file_offset,
    bool            evict_os_page_cache);

// Measure resident bytes within a mapped file range via mincore().
void probe_mapped_file_residency(
    const uint8_t * ptr,
    uint64_t        len,
    uint64_t &      resident_bytes,
    uint64_t &      total_page_bytes);

// Pure capability-based classification of a model tensor's residency domain & access advice.
// Uses structural tensor roles (PLE tables, MoE experts, GPU offload set, repack flag) — zero hardcoded model names.
TensorMemoryDomain classify_tensor_domain(
    const TensorDesc & desc,
    bool               is_file_mapped,
    bool               is_gpu_offloaded,
    bool               is_repacked_anon);

AccessPatternAdvice select_access_advice(
    TensorMemoryDomain domain,
    bool               prefer_sequential_streaming,
    ZwaanPressureLevel pressure);

// Model-scoped residency controller (explicit owner, zero global singleton).
class ResidencyController {
public:
    explicit ResidencyController(const NativeGgufModel & model);

    // Build domain classification from placement info without double-counting any tensor.
    void configure_placement(
        const std::unordered_set<std::string> & gpu_offloaded_tensors,
        const std::unordered_set<std::string> & repacked_anon_tensors,
        uint64_t                                mutable_runtime_bytes,
        bool                                    prefer_sequential_streaming = false);

    // Apply POSIX madvise hints according to each tensor's domain & live host memory pressure.
    // Strictly skips AnonRepacked / MutableRuntime / DeviceOffloaded tensors for file-reclaim operations.
    size_t apply_advice_policy(const ZwaanHostMemorySnapshot & host_mem);

    // Release process PTEs (MADV_DONTNEED) for DeviceOffloaded tensors already copied to VRAM.
    // Only evicts global OS page cache (POSIX_FADV_DONTNEED) when `evict_os_page_cache` is true
    // (e.g., under elevated/critical RAM pressure), preserving warm page-cache reloads otherwise.
    uint64_t reclaim_offloaded_file_pages(bool evict_os_page_cache = false);

    // Reclaim clean read-only file-backed GGUF mmap source pages of repacked MoE expert tensors
    // (model_.tensor_data(td), NEVER the anonymous CPU_REPACK working buffers).
    uint64_t reclaim_repacked_file_sources(bool evict_os_page_cache = false);

    // Under elevated/critical host RAM, PSI, or swap pressure, shed clean file-backed streaming
    // (MoE) layers starting from highest layer index until `target_reclaim_bytes` are yielded.
    // Never touches AnonRepacked or MutableRuntime memory.
    uint64_t reclaim_streaming_under_pressure(uint64_t target_reclaim_bytes);

    // Query live mincore() residency across a specific layer's FileBackedStreaming tensors.
    double probe_layer_residency(int32_t layer_index) const;

    // Full non-double-counted residency + kernel memory pressure snapshot.
    ResidencySnapshot snapshot(const ZwaanHostMemorySnapshot & host_mem) const;

    // Z10B-01b (D-02): feed live ResidencySnapshot pressure + MoE residency fraction
    // directly into ExpertCache's single meta-adaptive controller (zero competing loops).
    void populate_expert_cache_residency_signals(
        const ZwaanHostMemorySnapshot & host_mem,
        double &                        out_moe_residency_frac,
        ZwaanPressureLevel &            out_pressure) const;

    // Z10B-05b (D-11): event-driven sequence-aware boundary check embedded in the single
    // model-scoped ResidencyController (zero competing controllers, zero OS mutations).
    ZwaanSequenceBoundaryDecision evaluate_boundary(
        ZwaanBoundaryEventKind               event,
        const ZwaanHostMemorySnapshot &      host_mem,
        uint64_t                             timestamp_ms,
        const ZwaanSequenceResourceContext & ctx,
        bool                                 is_unified_memory = false,
        bool                                 has_discrete_vram = false,
        std::optional<uint64_t>              vram_free_bytes   = std::nullopt,
        std::optional<uint64_t>              vram_floor_bytes  = std::nullopt,
        bool                                 explicit_bound_conflict = false) const;

    void record_lifecycle_event(const ZwaanSequenceLifecycleEvent & ev) const;
    const ZwaanSequenceTracker & sequence_tracker() const { return sequence_tracker_; }
    ZwaanSequenceTracker &       sequence_tracker() { return sequence_tracker_; }

    const std::vector<TensorResidencyPolicy> & policies() const { return policies_; }

private:
    const NativeGgufModel &            model_;
    std::vector<TensorResidencyPolicy> policies_;
    uint64_t                           mutable_runtime_bytes_ = 0;
    uint64_t                           reclaimed_file_bytes_  = 0;
    bool                               prefer_seq_streaming_  = false;
    mutable ZwaanSequenceTracker       sequence_tracker_{};
};

} // namespace zwaan::native
