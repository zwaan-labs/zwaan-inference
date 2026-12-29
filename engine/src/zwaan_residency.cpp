// Zwaan Native mmap & Residency Policy Controller implementation (G2.5).
// Links ONLY against libggml-base (ZERO libllama dependency, ZERO global singletons).

#include "zwaan_residency.h"
#include "zwaan_expert_cache_meta.h"
#include "zwaan_platform.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <tuple>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace zwaan::native {

namespace {

int32_t parse_layer_index(const std::string & name) {
    if (name.compare(0, 4, "blk.") != 0) { return -1; }
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) { return -1; }
    char * end = nullptr;
    const long v = std::strtol(name.c_str() + 4, &end, 10);
    if (!end || end != name.c_str() + dot || v < 0) { return -1; }
    return static_cast<int32_t>(v);
}

bool is_ple_table_tensor(const std::string & name) {
    return name.find("per_layer_token_embd") != std::string::npos
        || name.find("per_layer_embd") != std::string::npos
        || name.find("engram_embd") != std::string::npos;
}

bool is_moe_expert_tensor(const std::string & name) {
    return name.compare(0, 4, "blk.") == 0 && name.find("_exps") != std::string::npos;
}

size_t host_page_size() {
    return platform::page_size();
}

void advise_mapped_file_range(const uint8_t * ptr, uint64_t len, AccessPatternAdvice advice) {
#if defined(__linux__) || defined(__APPLE__)
    if (!ptr || len == 0) { return; }
    const size_t ps = host_page_size();
    if (ps == 0 || (ps & (ps - 1)) != 0) { return; }
    const uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    if (len > static_cast<uint64_t>(UINTPTR_MAX - raw) ||
        raw + static_cast<uintptr_t>(len) > UINTPTR_MAX - (ps - 1)) { return; }
    const uintptr_t beg = raw & ~(ps - 1);
    const uintptr_t end = (raw + static_cast<uintptr_t>(len) + ps - 1) & ~(ps - 1);
    if (end <= beg) { return; }
    int posix_adv = POSIX_MADV_NORMAL;
    switch (advice) {
        case AccessPatternAdvice::Random:     posix_adv = POSIX_MADV_RANDOM; break;
        case AccessPatternAdvice::Sequential: posix_adv = POSIX_MADV_SEQUENTIAL; break;
        case AccessPatternAdvice::DontNeed:   posix_adv = POSIX_MADV_DONTNEED; break;
        case AccessPatternAdvice::Normal:
        default:                              posix_adv = POSIX_MADV_NORMAL; break;
    }
    (void) posix_madvise(reinterpret_cast<void *>(beg), static_cast<size_t>(end - beg), posix_adv);
#else
    (void) ptr; (void) len; (void) advice;
#endif
}

void record_reclaim_stats(
        ZwaanSequenceTracker &                tracker,
        std::chrono::steady_clock::time_point t0,
        uint64_t                              reclaimed) {
    const uint64_t elapsed_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
    ZwaanSequenceLifecycleEvent ev{};
    ev.event        = ZwaanBoundaryEventKind::PostReclaim;
    ev.timestamp_ms = zwaan_sequence_monotonic_ms();
    ev.latency_ms   = elapsed_ms;
    tracker.record_lifecycle_event(ev);
    tracker.record_recovery_outcome(
        true, reclaimed > 0, elapsed_ms > zwaan_d11_boundary::kDefaultReclaimTimeoutMs);
}

} // namespace

ReclaimRangeStats reclaim_mapped_file_range_detailed(
        const uint8_t * ptr,
        uint64_t        len,
        int             fd,
        uint64_t        file_offset,
        bool            evict_os_page_cache) {
    ReclaimRangeStats out{};
#if defined(__linux__) || defined(__APPLE__)
    if (!ptr || len == 0) { return out; }
    const size_t ps = host_page_size();
    if (ps == 0 || (ps & (ps - 1)) != 0) { return out; }
    const uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    if (len > static_cast<uint64_t>(UINTPTR_MAX - raw) ||
        raw > UINTPTR_MAX - (ps - 1)) { return out; }
    const uintptr_t beg = (raw + ps - 1) & ~(ps - 1);
    const uintptr_t end = (raw + static_cast<uintptr_t>(len)) & ~(ps - 1);
    if (end <= beg) { return out; }
    const size_t bytes = static_cast<size_t>(end - beg);
#  ifdef __APPLE__
    (void) madvise(reinterpret_cast<void *>(beg), bytes, MADV_FREE);
    out.madv_requested_bytes = static_cast<uint64_t>(bytes);
    (void) fd; (void) file_offset; (void) evict_os_page_cache;
#  else
#    if defined(__linux__) && defined(MADV_COLD)
    (void) madvise(reinterpret_cast<void *>(beg), bytes, MADV_COLD);
#    endif
    (void) madvise(reinterpret_cast<void *>(beg), bytes, MADV_DONTNEED);
    out.madv_requested_bytes = static_cast<uint64_t>(bytes);
    if (evict_os_page_cache && fd >= 0) {
        const uint64_t delta = static_cast<uint64_t>(beg - raw);
        constexpr uint64_t kMaxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
        if (file_offset <= UINT64_MAX - delta) {
            const uint64_t foff = file_offset + delta;
            const uint64_t blen = static_cast<uint64_t>(bytes);
            if (foff <= kMaxOff && blen <= kMaxOff && blen <= kMaxOff - foff) {
                (void) posix_fadvise(fd, static_cast<off_t>(foff),
                                     static_cast<off_t>(blen), POSIX_FADV_DONTNEED);
                out.fadv_evicted_bytes = blen;
                out.fadv_evicted = true;
            }
        }
    }
#  endif
    return out;
#else
    (void) ptr; (void) len; (void) fd; (void) file_offset; (void) evict_os_page_cache;
    return out;
#endif
}

uint64_t reclaim_mapped_file_range(const uint8_t * ptr, uint64_t len, int fd, uint64_t file_offset, bool evict_os_page_cache) {
    return reclaim_mapped_file_range_detailed(ptr, len, fd, file_offset, evict_os_page_cache).madv_requested_bytes;
}

void probe_mapped_file_residency(const uint8_t * ptr, uint64_t len, uint64_t & resident_bytes, uint64_t & total_page_bytes) {
#if defined(__linux__) || defined(__APPLE__)
    if (!ptr || len == 0) { return; }
    const size_t ps = host_page_size();
    if (ps == 0 || (ps & (ps - 1)) != 0) { return; }
    const uintptr_t raw = reinterpret_cast<uintptr_t>(ptr);
    if (len > static_cast<uint64_t>(UINTPTR_MAX - raw) ||
        raw + static_cast<uintptr_t>(len) > UINTPTR_MAX - (ps - 1)) { return; }
    const uintptr_t beg = raw & ~(ps - 1);
    const uintptr_t end = (raw + static_cast<uintptr_t>(len) + ps - 1) & ~(ps - 1);
    if (end <= beg) { return; }
    const size_t npages = static_cast<size_t>((end - beg) / ps);
#  ifdef __APPLE__
    std::vector<char> vec(npages, 0);
    if (mincore(reinterpret_cast<void *>(beg), static_cast<size_t>(end - beg), vec.data()) == 0) {
        size_t in_ram = 0;
        for (char b : vec) {
            if (static_cast<unsigned char>(b) & MINCORE_INCORE) { ++in_ram; }
        }
        resident_bytes   += static_cast<uint64_t>(in_ram) * ps;
        total_page_bytes += static_cast<uint64_t>(npages) * ps;
    }
#  else
    std::vector<unsigned char> vec(npages, 0);
    if (mincore(reinterpret_cast<void *>(beg), static_cast<size_t>(end - beg), vec.data()) == 0) {
        size_t in_ram = 0;
        for (unsigned char b : vec) {
            if (b & 1u) { ++in_ram; }
        }
        resident_bytes   += static_cast<uint64_t>(in_ram) * ps;
        total_page_bytes += static_cast<uint64_t>(npages) * ps;
    }
#  endif
#else
    (void) ptr; (void) len; (void) resident_bytes; (void) total_page_bytes;
#endif
}

ProcessMemoryProbe probe_process_memory() {
    ProcessMemoryProbe out{};
#ifdef __linux__
    {
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line)) {
            unsigned long long kb = 0;
            if      (std::sscanf(line.c_str(), "VmRSS: %llu kB",   &kb) == 1) { out.rss_bytes      = kb << 10; }
            else if (std::sscanf(line.c_str(), "RssAnon: %llu kB", &kb) == 1) { out.rss_anon_bytes = kb << 10; }
            else if (std::sscanf(line.c_str(), "RssFile: %llu kB", &kb) == 1) { out.rss_file_bytes = kb << 10; }
            else if (std::sscanf(line.c_str(), "VmSwap: %llu kB",  &kb) == 1) { out.swap_bytes     = kb << 10; }
        }
    }
    {
        std::ifstream smaps("/proc/self/smaps_rollup");
        std::string line;
        while (std::getline(smaps, line)) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str(), "Pss: %llu kB", &kb) == 1) {
                out.pss_bytes = kb << 10;
                break;
            }
        }
        if (out.pss_bytes == 0) {
            out.pss_bytes = out.rss_bytes;
        }
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        out.minor_faults = static_cast<uint64_t>(ru.ru_minflt);
        out.major_faults = static_cast<uint64_t>(ru.ru_majflt);
    }
#elif defined(_WIN32) || defined(__APPLE__)
    const platform::ProcessMemoryInfo pm = platform::probe_process_memory();
    out.rss_bytes      = pm.rss_bytes;
    out.pss_bytes      = pm.pss_bytes;
    out.rss_anon_bytes = pm.rss_anon_bytes;
    out.rss_file_bytes = pm.rss_file_bytes;
    out.swap_bytes     = pm.swap_bytes;
    out.minor_faults   = pm.minor_faults;
    out.major_faults   = pm.major_faults;
#endif
    return out;
}

TensorMemoryDomain classify_tensor_domain(
        const TensorDesc & desc,
        bool               is_file_mapped,
        bool               is_gpu_offloaded,
        bool               is_repacked_anon) {
    if (is_gpu_offloaded) {
        return TensorMemoryDomain::DeviceOffloaded;
    }
    if (is_repacked_anon || !is_file_mapped) {
        return TensorMemoryDomain::AnonRepacked;
    }
    if (is_ple_table_tensor(desc.name)) {
        return TensorMemoryDomain::FileBackedLazy;
    }
    if (is_moe_expert_tensor(desc.name)) {
        return TensorMemoryDomain::FileBackedStreaming;
    }
    return TensorMemoryDomain::FileBackedLazy;
}

AccessPatternAdvice select_access_advice(
        TensorMemoryDomain domain,
        bool               prefer_sequential_streaming,
        ZwaanPressureLevel pressure) {
    switch (domain) {
        case TensorMemoryDomain::DeviceOffloaded:
            return AccessPatternAdvice::DontNeed;
        case TensorMemoryDomain::FileBackedLazy:
            // PLE/N-gram hash lookups & cold tensors: disable 128 KiB sequential readahead
            // so random lookups never flood host RAM.
            return AccessPatternAdvice::Random;
        case TensorMemoryDomain::FileBackedStreaming:
            if (pressure == ZWAAN_PRESSURE_CRITICAL) {
                return AccessPatternAdvice::Random;
            }
            return prefer_sequential_streaming
                ? AccessPatternAdvice::Sequential
                : AccessPatternAdvice::Normal;
        case TensorMemoryDomain::AnonRepacked:
        case TensorMemoryDomain::MutableRuntime:
        default:
            return AccessPatternAdvice::Normal;
    }
}

ResidencyController::ResidencyController(const NativeGgufModel & model)
    : model_(model) {}

void ResidencyController::configure_placement(
        const std::unordered_set<std::string> & gpu_offloaded_tensors,
        const std::unordered_set<std::string> & repacked_anon_tensors,
        uint64_t                                mutable_runtime_bytes,
        bool                                    prefer_sequential_streaming) {
    mutable_runtime_bytes_ = mutable_runtime_bytes;
    prefer_seq_streaming_  = prefer_sequential_streaming;
    policies_.clear();
    policies_.reserve(model_.tensor_count());

    const bool mapped = model_.is_mapped();
    const auto & tensors = model_.tensors();
    for (size_t i = 0; i < tensors.size(); ++i) {
        const TensorDesc & td = tensors[i];
        const bool is_gpu    = gpu_offloaded_tensors.count(td.name) > 0;
        const bool is_repack = !is_gpu && repacked_anon_tensors.count(td.name) > 0;
        TensorResidencyPolicy pol{};
        pol.tensor_index = i;
        pol.domain       = classify_tensor_domain(td, mapped, is_gpu, is_repack);
        pol.advice       = select_access_advice(pol.domain, prefer_seq_streaming_, ZWAAN_PRESSURE_NORMAL);
        pol.layer_index  = parse_layer_index(td.name);
        policies_.push_back(pol);
    }
}

size_t ResidencyController::apply_advice_policy(const ZwaanHostMemorySnapshot & host_mem) {
    if (!model_.is_mapped()) { return 0; }
    const ZwaanPressureLevel pressure = host_mem.pressure_level();
    size_t advised = 0;
    const auto & tensors = model_.tensors();
    for (auto & pol : policies_) {
        if (pol.domain != TensorMemoryDomain::FileBackedLazy &&
            pol.domain != TensorMemoryDomain::FileBackedStreaming) {
            continue;
        }
        pol.advice = select_access_advice(pol.domain, prefer_seq_streaming_, pressure);
        const TensorDesc & td = tensors[pol.tensor_index];
        if (const uint8_t * ptr = model_.tensor_data(td)) {
            advise_mapped_file_range(ptr, td.nbytes, pol.advice);
            ++advised;
        }
    }
    return advised;
}

uint64_t ResidencyController::reclaim_offloaded_file_pages(bool evict_os_page_cache) {
    if (!model_.is_mapped()) { return 0; }
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t reclaimed = 0;
    const auto & tensors = model_.tensors();
    for (const auto & pol : policies_) {
        // Strictly reclaim ONLY DeviceOffloaded file-backed mmap pages here.
        if (pol.domain != TensorMemoryDomain::DeviceOffloaded) { continue; }
        const TensorDesc & td = tensors[pol.tensor_index];
        if (const uint8_t * ptr = model_.tensor_data(td)) {
            reclaimed += reclaim_mapped_file_range(
                ptr, td.nbytes, model_.shard_fd(td.shard_index), td.file_offset, evict_os_page_cache);
        }
    }
    reclaimed_file_bytes_ += reclaimed;
    record_reclaim_stats(sequence_tracker_, t0, reclaimed);
    return reclaimed;
}

uint64_t ResidencyController::reclaim_repacked_file_sources(bool evict_os_page_cache) {
    if (!model_.is_mapped()) { return 0; }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t ps = host_page_size();
    if (ps == 0 || (ps & (ps - 1)) != 0) { return 0; }
    const auto & tensors = model_.tensors();

    // Collect full page ranges of non-repacked file-backed tensors per shard and sort
    // for O((R + S) log S) overlap checks instead of O(R * S).
    std::map<uint32_t, std::vector<std::pair<uint64_t, uint64_t>>> protected_by_shard;
    for (const auto & pol : policies_) {
        if (pol.domain != TensorMemoryDomain::FileBackedLazy &&
            pol.domain != TensorMemoryDomain::FileBackedStreaming) {
            continue;
        }
        const TensorDesc & td = tensors[pol.tensor_index];
        if (td.nbytes == 0 || td.file_offset > UINT64_MAX - td.nbytes) { continue; }
        protected_by_shard[td.shard_index].emplace_back(td.file_offset, td.file_offset + td.nbytes);
    }
    for (auto & [sidx, vec] : protected_by_shard) {
        (void) sidx;
        std::sort(vec.begin(), vec.end());
        std::vector<std::pair<uint64_t, uint64_t>> merged;
        merged.reserve(vec.size());
        for (const auto & r : vec) {
            if (!merged.empty() && r.first <= merged.back().second) {
                merged.back().second = std::max(merged.back().second, r.second);
            } else {
                merged.push_back(r);
            }
        }
        vec.swap(merged);
    }

    uint64_t reclaimed = 0;
    for (const auto & pol : policies_) {
        // Reclaim strictly the clean read-only GGUF file-backed source mmap pages of repacked MoE experts
        // (model_.tensor_data(td), NEVER the anonymous CPU_REPACK working buffers).
        if (pol.domain != TensorMemoryDomain::AnonRepacked) { continue; }
        const TensorDesc & td = tensors[pol.tensor_index];
        if (!is_moe_expert_tensor(td.name) || td.nbytes == 0) { continue; }
        if (td.file_offset > UINT64_MAX - td.nbytes || td.file_offset > UINT64_MAX - (ps - 1)) { continue; }
        const uint64_t ibeg = (td.file_offset + ps - 1) & ~(static_cast<uint64_t>(ps) - 1);
        const uint64_t iend = (td.file_offset + td.nbytes) & ~(static_cast<uint64_t>(ps) - 1);
        if (iend <= ibeg) { continue; }
        bool overlaps_live = false;
        if (auto it = protected_by_shard.find(td.shard_index); it != protected_by_shard.end()) {
            const auto & merged = it->second;
            auto lb = std::lower_bound(merged.begin(), merged.end(), std::make_pair(iend, uint64_t{0}));
            if (lb != merged.begin()) {
                --lb;
                if (lb->second > ibeg) { overlaps_live = true; }
            }
        }
        if (overlaps_live) { continue; }
        if (const uint8_t * ptr = model_.tensor_data(td)) {
            reclaimed += reclaim_mapped_file_range(
                ptr, td.nbytes, model_.shard_fd(td.shard_index), td.file_offset, evict_os_page_cache);
        }
    }
    reclaimed_file_bytes_ += reclaimed;
    record_reclaim_stats(sequence_tracker_, t0, reclaimed);
    return reclaimed;
}

uint64_t ResidencyController::reclaim_streaming_under_pressure(uint64_t target_reclaim_bytes) {
    if (!model_.is_mapped() || target_reclaim_bytes == 0) { return 0; }
    const auto t0 = std::chrono::steady_clock::now();
    const auto & tensors = model_.tensors();

    // Group FileBackedStreaming tensors by layer descending (reclaim tail layers first, preserving early layers).
    std::map<int32_t, std::vector<size_t>, std::greater<int32_t>> by_layer;
    for (const auto & pol : policies_) {
        if (pol.domain == TensorMemoryDomain::FileBackedStreaming) {
            by_layer[pol.layer_index].push_back(pol.tensor_index);
        }
    }

    uint64_t reclaimed = 0;
    for (const auto & [layer, idxs] : by_layer) {
        (void) layer;
        for (size_t idx : idxs) {
            const TensorDesc & td = tensors[idx];
            if (const uint8_t * ptr = model_.tensor_data(td)) {
                reclaimed += reclaim_mapped_file_range(
                    ptr, td.nbytes, model_.shard_fd(td.shard_index), td.file_offset, /*evict_os_page_cache=*/true);
            }
        }
        if (reclaimed >= target_reclaim_bytes) { break; }
    }
    reclaimed_file_bytes_ += reclaimed;
    record_reclaim_stats(sequence_tracker_, t0, reclaimed);
    return reclaimed;
}

double ResidencyController::probe_layer_residency(int32_t layer_index) const {
    if (!model_.is_mapped()) { return 0.0; }
    uint64_t resident = 0, total = 0;
    const auto & tensors = model_.tensors();
    for (const auto & pol : policies_) {
        if (pol.layer_index == layer_index && pol.domain == TensorMemoryDomain::FileBackedStreaming) {
            const TensorDesc & td = tensors[pol.tensor_index];
            if (const uint8_t * ptr = model_.tensor_data(td)) {
                probe_mapped_file_residency(ptr, td.nbytes, resident, total);
            }
        }
    }
    return total > 0 ? static_cast<double>(resident) / static_cast<double>(total) : 0.0;
}

ResidencySnapshot ResidencyController::snapshot(const ZwaanHostMemorySnapshot & host_mem) const {
    ResidencySnapshot snap{};
    snap.file_mapped_virtual_bytes = model_.total_mapped_bytes();
    snap.mutable_runtime_bytes     = mutable_runtime_bytes_;
    snap.reclaimed_file_bytes      = reclaimed_file_bytes_;
    snap.pressure_level            = host_mem.pressure_level();
    snap.proc_mem                  = probe_process_memory();

    uint64_t moe_res = 0, moe_tot = 0;
    uint64_t all_file_res = 0, all_file_tot = 0;
    const auto & tensors = model_.tensors();

    for (const auto & pol : policies_) {
        const TensorDesc & td = tensors[pol.tensor_index];
        switch (pol.domain) {
            case TensorMemoryDomain::FileBackedLazy:
                snap.file_lazy_total_bytes += td.nbytes;
                if (const uint8_t * p = model_.tensor_data(td)) {
                    probe_mapped_file_residency(p, td.nbytes, all_file_res, all_file_tot);
                }
                break;
            case TensorMemoryDomain::FileBackedStreaming:
                snap.file_streaming_total_bytes += td.nbytes;
                if (const uint8_t * p = model_.tensor_data(td)) {
                    uint64_t r = 0, t = 0;
                    probe_mapped_file_residency(p, td.nbytes, r, t);
                    moe_res += r;
                    moe_tot += t;
                    all_file_res += r;
                    all_file_tot += t;
                }
                break;
            case TensorMemoryDomain::AnonRepacked:
                snap.anon_repacked_bytes += td.nbytes;
                if (model_.is_mapped()) {
                    if (const uint8_t * p = model_.tensor_data(td)) {
                        uint64_t r = 0, t = 0;
                        probe_mapped_file_residency(p, td.nbytes, r, t);
                        snap.repacked_source_mmap_resident_bytes += r;
                    }
                }
                break;
            case TensorMemoryDomain::DeviceOffloaded:
                snap.device_offloaded_bytes += td.nbytes;
                break;
            case TensorMemoryDomain::MutableRuntime:
                snap.mutable_runtime_bytes += td.nbytes;
                break;
        }
    }
    snap.file_resident_bytes    = all_file_res;
    snap.moe_residency_fraction = (moe_tot > 0) ? (static_cast<double>(moe_res) / static_cast<double>(moe_tot)) : 0.0;
    return snap;
}

void ResidencyController::populate_expert_cache_residency_signals(
        const ZwaanHostMemorySnapshot & host_mem,
        double &                        out_moe_residency_frac,
        ZwaanPressureLevel &            out_pressure) const {
    const ResidencySnapshot snap = snapshot(host_mem);
    out_moe_residency_frac = snap.moe_residency_fraction;
    out_pressure           = snap.pressure_level;
}

ZwaanSequenceBoundaryDecision ResidencyController::evaluate_boundary(
        ZwaanBoundaryEventKind               event,
        const ZwaanHostMemorySnapshot &      host_mem,
        uint64_t                             timestamp_ms,
        const ZwaanSequenceResourceContext & ctx,
        bool                                 is_unified_memory,
        bool                                 has_discrete_vram,
        std::optional<uint64_t>              vram_free_bytes,
        std::optional<uint64_t>              vram_floor_bytes,
        bool                                 explicit_bound_conflict) const {
    const ZwaanBoundaryObservation obs = ZwaanBoundaryObservation::from_host_snapshot(
        host_mem, timestamp_ms, is_unified_memory, has_discrete_vram, vram_free_bytes, vram_floor_bytes);
    const ZwaanPressureLevel band = host_mem.pressure_level();
    // Evaluate against prior rolling trends/timestamp so detection latency reflects the sampling gap.
    const ZwaanSequenceBoundaryDecision dec = sequence_tracker_.evaluate_boundary(
        event, obs, ctx, band, /*hard_floor_breach=*/false, explicit_bound_conflict);
    sequence_tracker_.update_from_observation(obs, band);
    return dec;
}

void ResidencyController::record_lifecycle_event(const ZwaanSequenceLifecycleEvent & ev) const {
    sequence_tracker_.record_lifecycle_event(ev);
}

} // namespace zwaan::native
