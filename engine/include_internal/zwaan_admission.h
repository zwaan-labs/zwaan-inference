// Dynamic VRAM & Host RAM resource admission, pressure/cgroup/PSI probing, and
// pre-execution P3/batch-major plan selection.
//
// Zero hardcoded GPU-model, model-name, or fixed-machine memory thresholds (no 128 MiB / 20 GiB / 6 GiB rules).
// Separates persistent KV reserve, compute workspace, transient P3 staging arena, pinned host DMA,
// anonymous vs file-backed residency (avoiding double-counting), cgroup limits, swap, and Linux PSI.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "zwaan_platform.h"

#ifdef __linux__
#include <unistd.h>
#endif

enum ZwaanPressureLevel : int {
    ZWAAN_PRESSURE_NORMAL   = 0,
    ZWAAN_PRESSURE_ELEVATED = 1,
    ZWAAN_PRESSURE_CRITICAL = 2,
};

// Canonical shared host-pressure thresholds aligned 1:1 with Rust adaptive_control/controller.rs (Z10B-05).
namespace zwaan_pressure_thresholds {
inline constexpr double kPsiSomeElevEnter       = 15.0;
inline constexpr double kPsiSomeElevExit        = 10.0;
inline constexpr double kPsiFullElevEnter       = 5.0;
inline constexpr double kPsiFullElevExit        = 3.0;
inline constexpr double kPsiSomeCritEnter       = 35.0;
inline constexpr double kPsiSomeCritExit        = 15.0;
inline constexpr double kPsiFullCritEnter       = 15.0;
inline constexpr double kPsiFullCritExit        = 5.0;
inline constexpr double kReserveElevEnterRatio  = 0.25; // 1.25x reserve
inline constexpr double kReserveElevExitRatio   = 0.50; // 1.50x reserve
inline constexpr double kReserveCritExitRatio   = 0.25; // 1.25x reserve
inline constexpr double kDefaultFileResidencyFrac = 0.85;
} // namespace zwaan_pressure_thresholds

enum ZwaanExecutionPlanKind : int {
    ZWAAN_EXEC_PLAN_REJECT      = -1,
    ZWAAN_EXEC_PLAN_BATCH_MAJOR = 0,
    ZWAAN_EXEC_PLAN_P3_SINGLE   = 1,
    ZWAAN_EXEC_PLAN_P3_DOUBLE   = 2,
};

struct ZwaanHostMemorySnapshot {
    size_t mem_total_bytes            = 0;
    size_t mem_free_bytes             = 0; // Linux MemFree (excludes clean file-backed page cache)
    size_t mem_available_bytes        = 0; // Linux MemAvailable (includes reclaimable file page-cache)
    size_t file_cached_bytes          = 0; // Clean file-backed page cache (Cached + Buffers - Shmem)
    size_t swap_total_bytes           = 0;
    size_t swap_free_bytes            = 0;
    // Linux /proc/swaps + /sys/block/zram*/mm_stat breakdown (separates compressed RAM from virtual zram slots).
    bool   swap_breakdown_available   = false;
    size_t zram_swap_total_bytes      = 0;
    size_t zram_swap_free_bytes       = 0;
    size_t zram_compr_bytes           = 0; // zram mem_used_total (actual physical RAM held by zram)
    size_t disk_swap_total_bytes      = 0;
    size_t disk_swap_free_bytes       = 0;

    // Process accounting: distinguish virtual address space vs non-reclaimable anon vs file-backed RSS.
    size_t proc_vm_size_bytes         = 0;
    size_t proc_rss_bytes             = 0;
    size_t proc_rss_anon_bytes        = 0;
    size_t proc_rss_file_bytes        = 0;
    size_t proc_vmswap_bytes          = 0;

    // Cgroup v2/v1 effective memory boundary (limit == 0 means unlimited / "max").
    size_t cgroup_limit_bytes         = 0;
    size_t cgroup_current_bytes       = 0;
    size_t cgroup_inactive_file_bytes = 0;

    // Windows commit limit (ullTotalPageFile / ullAvailPageFile); 0 on non-Windows.
    size_t win_commit_limit_bytes     = 0;
    size_t win_commit_avail_bytes     = 0;

    // macOS Darwin memorystatus pressure level (1=normal, 2=warn, 4=critical; -1=unavailable).
    int    darwin_pressure_level      = -1;

    // Linux PSI (/proc/pressure/memory) stall percentages (0.0 .. 100.0) and monotonic totals (us).
    double   psi_some_avg10           = 0.0;
    double   psi_full_avg10           = 0.0;
    uint64_t psi_some_total_us        = 0;
    uint64_t psi_full_total_us        = 0;
    bool     psi_available            = false;
    bool     psi_totals_available     = false;

    // Effective available host RAM respecting both host MemAvailable and cgroup memory ceiling.
    size_t effective_available_bytes() const {
        size_t avail = mem_available_bytes;
        if (cgroup_limit_bytes > 0) {
            const size_t cg_free = (cgroup_limit_bytes > cgroup_current_bytes)
                ? (cgroup_limit_bytes - cgroup_current_bytes)
                : 0;
            // Reclaimable inactive_file inside the cgroup behaves like MemAvailable's file cache.
            const size_t cg_avail = std::min(cgroup_limit_bytes, cg_free + cgroup_inactive_file_bytes);
            avail = (avail > 0) ? std::min(avail, cg_avail) : cg_avail;
        }
        return avail;
    }

    // Distinguishes unknown free RAM (mem_free_bytes == 0 && cgroup_limit_bytes == 0)
    // from a genuinely exhausted cgroup ceiling (cgroup_limit_bytes > 0 && current >= limit -> 0).
    bool has_effective_free_bytes() const {
        return mem_free_bytes > 0 || cgroup_limit_bytes > 0;
    }

    std::optional<size_t> effective_free_bytes_opt() const {
        if (!has_effective_free_bytes()) {
            return std::nullopt;
        }
        return effective_free_bytes();
    }

    // Effective free host RAM excluding clean file cache.
    // Note: 0 is ambiguous for callers that do not check has_effective_free_bytes() /
    // effective_free_bytes_opt() (e.g., Win32/unknown vs exhausted cgroup ceiling).
    size_t effective_free_bytes() const {
        size_t f = mem_free_bytes;
        if (cgroup_limit_bytes > 0) {
            // Exclude inactive_file so cgroup free reflects headroom without evicting clean cache.
            const size_t cg_free = (cgroup_limit_bytes > cgroup_current_bytes)
                ? (cgroup_limit_bytes - cgroup_current_bytes)
                : 0;
            f = (f > 0) ? std::min(f, cg_free) : cg_free;
        }
        return f;
    }

    // Dynamic OS safety reserve scaling proportionally with physical/cgroup RAM (no hardcoded 20 GiB / 3 GiB).
    size_t dynamic_os_reserve_bytes(size_t explicit_reserve_bytes = 0) const {
        if (explicit_reserve_bytes > 0) {
            return explicit_reserve_bytes;
        }
        size_t effective_total = mem_total_bytes;
        if (cgroup_limit_bytes > 0 && (effective_total == 0 || cgroup_limit_bytes < effective_total)) {
            effective_total = cgroup_limit_bytes;
        }
        constexpr size_t kMinReserve = size_t(256) << 20;
        constexpr size_t kMaxReserve = size_t(2048) << 20;
        if (effective_total == 0) {
            return kMinReserve;
        }
        const size_t prop = (effective_total / 100) * 6; // 6% of total addressable RAM
        return std::clamp(prop, kMinReserve, kMaxReserve);
    }

    ZwaanPressureLevel pressure_level(size_t explicit_reserve_bytes = 0) const {
        using namespace zwaan_pressure_thresholds;
        const size_t eff_avail = effective_available_bytes();
        const size_t reserve   = dynamic_os_reserve_bytes(explicit_reserve_bytes);
        const size_t elev_enter_bytes = reserve + static_cast<size_t>(static_cast<double>(reserve) * kReserveElevEnterRatio);
        const bool psi_crit    = psi_available && (psi_full_avg10 >= kPsiFullCritEnter || psi_some_avg10 >= kPsiSomeCritEnter);
        const bool psi_elev    = psi_available && (psi_full_avg10 >= kPsiFullElevEnter || psi_some_avg10 >= kPsiSomeElevEnter);
        bool swap_crit = false;
        if (swap_breakdown_available) {
            const bool disk_swap_crit = disk_swap_total_bytes > 0 && disk_swap_free_bytes < (disk_swap_total_bytes / 8);
            const bool zram_ram_crit  = mem_total_bytes > 0 && zram_compr_bytes > (mem_total_bytes / 4);
            const bool zram_slot_crit = zram_swap_total_bytes > 0 &&
                zram_swap_free_bytes < std::min<size_t>(size_t(256) << 20, zram_swap_total_bytes / 16);
            swap_crit = disk_swap_crit || zram_ram_crit || zram_slot_crit;
        } else {
            swap_crit = swap_total_bytes > 0 && swap_free_bytes < (swap_total_bytes / 8);
        }
        const bool swap_elev   = proc_vmswap_bytes > (mem_total_bytes > 0 ? std::max<size_t>(size_t(32) << 20, mem_total_bytes / 256) : (size_t(64) << 20));
        // Windows-specific pressure rule using commit headroom rather than fabricated swap metrics.
        const bool commit_crit = win_commit_limit_bytes > 0 && win_commit_avail_bytes < reserve;
        const bool commit_elev = win_commit_limit_bytes > 0 && win_commit_avail_bytes < elev_enter_bytes;
        // macOS Darwin kernel memory pressure level (never fabricates Linux PSI).
        const bool darwin_crit = darwin_pressure_level >= 4;
        const bool darwin_elev = darwin_pressure_level == 2;

        if (psi_crit || swap_crit || commit_crit || darwin_crit || (eff_avail > 0 && eff_avail < reserve)) {
            return ZWAAN_PRESSURE_CRITICAL;
        }
        if (psi_elev || swap_elev || commit_elev || darwin_elev || (eff_avail > 0 && eff_avail < elev_enter_bytes)) {
            return ZWAAN_PRESSURE_ELEVATED;
        }
        return ZWAAN_PRESSURE_NORMAL;
    }
};

// Stateful hysteresis wrapper preventing oscillation on borderline PSI/RAM readings (Z10B-05).
struct ZwaanPressureHysteresis {
    ZwaanPressureLevel current            = ZWAAN_PRESSURE_NORMAL;
    uint32_t           healthy_samples    = 0;
    uint32_t           min_healthy_exit   = 5;
    uint64_t           entered_at_ms      = 0;
    uint64_t           crit_to_elev_ms    = 5000;
    uint64_t           elev_to_norm_ms    = 3000;

    ZwaanPressureLevel update(const ZwaanHostMemorySnapshot & snap,
                              uint64_t now_ms,
                              size_t explicit_reserve_bytes = 0) {
        using namespace zwaan_pressure_thresholds;
        const ZwaanPressureLevel instant = snap.pressure_level(explicit_reserve_bytes);
        if (instant > current) {
            current = instant;
            healthy_samples = 0;
            entered_at_ms = now_ms;
            return current;
        }
        if (current == ZWAAN_PRESSURE_NORMAL) {
            return current;
        }
        const size_t eff_avail = snap.effective_available_bytes();
        const size_t reserve   = snap.dynamic_os_reserve_bytes(explicit_reserve_bytes);
        if (current == ZWAAN_PRESSURE_CRITICAL) {
            const size_t crit_exit_bytes = reserve + static_cast<size_t>(static_cast<double>(reserve) * kReserveCritExitRatio);
            const bool psi_ok = !snap.psi_available ||
                (snap.psi_full_avg10 < kPsiFullCritExit && snap.psi_some_avg10 < kPsiSomeCritExit);
            const bool ram_ok = (eff_avail == 0) || (eff_avail >= crit_exit_bytes);
            const bool commit_ok = (snap.win_commit_limit_bytes == 0) || (snap.win_commit_avail_bytes >= crit_exit_bytes);
            const bool darwin_ok = (snap.darwin_pressure_level < 4);
            if (instant < ZWAAN_PRESSURE_CRITICAL && psi_ok && ram_ok && commit_ok && darwin_ok) {
                ++healthy_samples;
                if (healthy_samples >= min_healthy_exit && (now_ms >= entered_at_ms + crit_to_elev_ms)) {
                    current = ZWAAN_PRESSURE_ELEVATED;
                    healthy_samples = 0;
                    entered_at_ms = now_ms;
                }
            } else {
                healthy_samples = 0;
            }
            return current;
        }
        // current == ZWAAN_PRESSURE_ELEVATED
        const size_t elev_exit_bytes = reserve + static_cast<size_t>(static_cast<double>(reserve) * kReserveElevExitRatio);
        const bool psi_ok = !snap.psi_available ||
            (snap.psi_full_avg10 < kPsiFullElevExit && snap.psi_some_avg10 < kPsiSomeElevExit);
        const bool ram_ok = (eff_avail == 0) || (eff_avail >= elev_exit_bytes);
        const bool commit_ok = (snap.win_commit_limit_bytes == 0) || (snap.win_commit_avail_bytes >= elev_exit_bytes);
        const bool darwin_ok = (snap.darwin_pressure_level < 2);
        if (instant == ZWAAN_PRESSURE_NORMAL && psi_ok && ram_ok && commit_ok && darwin_ok) {
            ++healthy_samples;
            if (healthy_samples >= min_healthy_exit && (now_ms >= entered_at_ms + elev_to_norm_ms)) {
                current = ZWAAN_PRESSURE_NORMAL;
                healthy_samples = 0;
                entered_at_ms = now_ms;
            }
        } else {
            healthy_samples = 0;
        }
        return current;
    }
};

// Decides whether global OS page-cache eviction (POSIX_FADV_DONTNEED) is warranted for repacked
// source mmap pages. Distinguishes unknown memory (eff_avail == 0 && no cgroup limit -> false, do
// not blindly drop warm cache) from a genuinely exhausted cgroup ceiling (cgroup_limit_bytes > 0).
inline bool should_evict_repack_os_cache(
        const ZwaanHostMemorySnapshot & snap,
        uint64_t                        reserve_bytes) {
    if (snap.pressure_level() != ZWAAN_PRESSURE_NORMAL) {
        return true;
    }
    const uint64_t eff_avail = static_cast<uint64_t>(snap.effective_available_bytes());
    if (eff_avail == 0) {
        return snap.cgroup_limit_bytes > 0;
    }
    return eff_avail < reserve_bytes;
}

// Pure text parsers (unit-testable with synthetic /proc and /sys fixtures).
inline void zwaan_parse_meminfo_text(const std::string & text, ZwaanHostMemorySnapshot & out) {
    std::istringstream iss(text);
    std::string key, rest;
    size_t val_kb = 0;
    size_t cached_kb = 0, buffers_kb = 0, shmem_kb = 0;
    while (iss >> key >> val_kb) {
        std::getline(iss, rest);
        if      (key == "MemTotal:")     { out.mem_total_bytes     = val_kb << 10; }
        else if (key == "MemFree:")      { out.mem_free_bytes      = val_kb << 10; }
        else if (key == "MemAvailable:") { out.mem_available_bytes = val_kb << 10; }
        else if (key == "SwapTotal:")    { out.swap_total_bytes    = val_kb << 10; }
        else if (key == "SwapFree:")     { out.swap_free_bytes     = val_kb << 10; }
        else if (key == "Cached:")       { cached_kb  = val_kb; }
        else if (key == "Buffers:")      { buffers_kb = val_kb; }
        else if (key == "Shmem:")        { shmem_kb   = val_kb; }
    }
    const size_t clean_kb = (cached_kb + buffers_kb > shmem_kb) ? (cached_kb + buffers_kb - shmem_kb) : 0;
    out.file_cached_bytes = clean_kb << 10;
}

inline void zwaan_parse_proc_status_text(const std::string & text, ZwaanHostMemorySnapshot & out) {
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        unsigned long long kb = 0;
        if      (std::sscanf(line.c_str(), "VmSize: %llu kB",  &kb) == 1) { out.proc_vm_size_bytes  = static_cast<size_t>(kb) << 10; }
        else if (std::sscanf(line.c_str(), "VmRSS: %llu kB",   &kb) == 1) { out.proc_rss_bytes      = static_cast<size_t>(kb) << 10; }
        else if (std::sscanf(line.c_str(), "RssAnon: %llu kB", &kb) == 1) { out.proc_rss_anon_bytes = static_cast<size_t>(kb) << 10; }
        else if (std::sscanf(line.c_str(), "RssFile: %llu kB", &kb) == 1) { out.proc_rss_file_bytes = static_cast<size_t>(kb) << 10; }
        else if (std::sscanf(line.c_str(), "VmSwap: %llu kB",  &kb) == 1) { out.proc_vmswap_bytes   = static_cast<size_t>(kb) << 10; }
    }
}

inline void zwaan_parse_psi_memory_text(const std::string & text, ZwaanHostMemorySnapshot & out) {
    auto parse_total_us = [](const std::string & line, uint64_t & dst) -> bool {
        const size_t pos = line.find("total=");
        if (pos == std::string::npos) { return false; }
        const char * s = line.c_str() + pos + 6;
        char * end = nullptr;
        const unsigned long long val = std::strtoull(s, &end, 10);
        if (end == s) { return false; }
        dst = static_cast<uint64_t>(val);
        return true;
    };
    std::istringstream iss(text);
    std::string line;
    bool parsed = false;
    bool got_some_total = false;
    bool got_full_total = false;
    while (std::getline(iss, line)) {
        double a10 = 0.0;
        if (line.compare(0, 5, "some ") == 0 && std::sscanf(line.c_str(), "some avg10=%lf", &a10) == 1) {
            out.psi_some_avg10 = a10;
            parsed = true;
            got_some_total = parse_total_us(line, out.psi_some_total_us);
        } else if (line.compare(0, 5, "full ") == 0 && std::sscanf(line.c_str(), "full avg10=%lf", &a10) == 1) {
            out.psi_full_avg10 = a10;
            parsed = true;
            got_full_total = parse_total_us(line, out.psi_full_total_us);
        }
    }
    out.psi_available = parsed;
    out.psi_totals_available = got_some_total && got_full_total;
}

// Replaces trailing 10s PSI EWMA with an instantaneous stall delta measured over elapsed_us
// when monotonic totals show the system is currently idle (<5% full, <15% some). Always copies
// `after`'s fresh RAM/swap/zram/cgroup/commit/darwin metrics into `snap` so real pressure changes
// are never masked by stale pre-window counts.
inline bool zwaan_apply_instantaneous_psi_window(
        ZwaanHostMemorySnapshot &       snap,
        const ZwaanHostMemorySnapshot & after,
        uint64_t                        elapsed_us) {
    if (elapsed_us == 0 || !snap.psi_totals_available || !after.psi_totals_available ||
        after.psi_some_total_us < snap.psi_some_total_us ||
        after.psi_full_total_us < snap.psi_full_total_us) {
        return false;
    }
    const uint64_t d_some = after.psi_some_total_us - snap.psi_some_total_us;
    const uint64_t d_full = after.psi_full_total_us - snap.psi_full_total_us;
    const double inst_some = std::clamp(100.0 * static_cast<double>(d_some) / static_cast<double>(elapsed_us), 0.0, 100.0);
    const double inst_full = std::clamp(100.0 * static_cast<double>(d_full) / static_cast<double>(elapsed_us), 0.0, 100.0);
    snap = after;
    if (inst_full < zwaan_pressure_thresholds::kPsiFullElevEnter &&
        inst_some < zwaan_pressure_thresholds::kPsiSomeElevEnter) {
        snap.psi_full_avg10 = inst_full;
        snap.psi_some_avg10 = inst_some;
        return true;
    }
    snap.psi_full_avg10 = std::max(after.psi_full_avg10, inst_full);
    snap.psi_some_avg10 = std::max(after.psi_some_avg10, inst_some);
    return false;
}

inline void zwaan_parse_cgroup_v2_fields(const std::string & max_text,
                                         const std::string & current_text,
                                         const std::string & stat_text,
                                         ZwaanHostMemorySnapshot & out) {
    auto trim = [](std::string s) {
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) { s.pop_back(); }
        return s;
    };
    const std::string mx = trim(max_text);
    if (!mx.empty() && mx != "max") {
        char * end = nullptr;
        const unsigned long long lim = std::strtoull(mx.c_str(), &end, 10);
        // Ignore bogus sentinel values >= 1 PiB used by some kernels/cgroup v1 controllers.
        if (end != mx.c_str() && lim > 0 && lim < (1ULL << 50)) {
            out.cgroup_limit_bytes = static_cast<size_t>(lim);
        }
    }
    const std::string cur = trim(current_text);
    if (!cur.empty()) {
        char * end = nullptr;
        const unsigned long long cval = std::strtoull(cur.c_str(), &end, 10);
        if (end != cur.c_str()) {
            out.cgroup_current_bytes = static_cast<size_t>(cval);
        }
    }
    std::istringstream iss(stat_text);
    std::string k;
    unsigned long long v = 0;
    while (iss >> k >> v) {
        if (k == "inactive_file") {
            out.cgroup_inactive_file_bytes = static_cast<size_t>(v);
            break;
        }
    }
}

inline void zwaan_parse_proc_swaps_text(
        const std::string & swaps_text,
        const std::vector<std::pair<std::string, std::string>> & zram_mm_stats,
        ZwaanHostMemorySnapshot & out) {
    out.swap_breakdown_available = false;
    out.zram_swap_total_bytes    = 0;
    out.zram_swap_free_bytes     = 0;
    out.zram_compr_bytes         = 0;
    out.disk_swap_total_bytes    = 0;
    out.disk_swap_free_bytes     = 0;

    std::istringstream iss(swaps_text);
    std::string line;
    bool first = true;
    bool found_any = false;
    bool all_zram_ok = true;
    while (std::getline(iss, line)) {
        if (first) {
            first = false;
            if (line.compare(0, 8, "Filename") == 0) { continue; }
        }
        std::istringstream ls(line);
        std::string filename, type;
        size_t size_kb = 0, used_kb = 0;
        long prio = 0;
        if (!(ls >> filename >> type >> size_kb >> used_kb >> prio)) { continue; }
        found_any = true;
        const size_t tot = size_kb << 10;
        const size_t used = std::min(used_kb << 10, tot);
        const size_t free_b = tot - used;
        if (filename.compare(0, 9, "/dev/zram") == 0) {
            const std::string dev = filename.substr(5); // e.g. "zram0"
            out.zram_swap_total_bytes += tot;
            out.zram_swap_free_bytes  += free_b;
            bool parsed_mm = false;
            for (const auto & kv : zram_mm_stats) {
                if (kv.first == dev) {
                    std::istringstream ms(kv.second);
                    unsigned long long orig_b = 0, compr_b = 0, mem_used_b = 0;
                    if (ms >> orig_b >> compr_b >> mem_used_b) {
                        out.zram_compr_bytes += static_cast<size_t>(mem_used_b);
                        parsed_mm = true;
                    }
                    break;
                }
            }
            if (!parsed_mm) { all_zram_ok = false; }
        } else {
            out.disk_swap_total_bytes += tot;
            out.disk_swap_free_bytes  += free_b;
        }
    }
    out.swap_breakdown_available = found_any && all_zram_ok;
}

inline ZwaanHostMemorySnapshot zwaan_probe_host_memory() {
    ZwaanHostMemorySnapshot snap{};
#ifdef __linux__
    auto read_all = [](const std::string & path) -> std::string {
        std::ifstream f(path);
        if (!f) { return {}; }
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    zwaan_parse_meminfo_text(read_all("/proc/meminfo"), snap);
    zwaan_parse_proc_status_text(read_all("/proc/self/status"), snap);
    zwaan_parse_psi_memory_text(read_all("/proc/pressure/memory"), snap);
    {
        const std::string swaps_text = read_all("/proc/swaps");
        std::vector<std::pair<std::string, std::string>> zram_stats;
        std::istringstream sis(swaps_text);
        std::string sline, sfile;
        while (std::getline(sis, sline)) {
            std::istringstream ls(sline);
            if ((ls >> sfile) && sfile.compare(0, 9, "/dev/zram") == 0) {
                const std::string dev = sfile.substr(5);
                if (dev.find('/') == std::string::npos) {
                    const std::string mm = read_all("/sys/block/" + dev + "/mm_stat");
                    if (!mm.empty()) { zram_stats.emplace_back(dev, mm); }
                }
            }
        }
        zwaan_parse_proc_swaps_text(swaps_text, zram_stats, snap);
    }

    // Resolve cgroup v2 path from /proc/self/cgroup ("0::<relpath>"), walking ancestors for effective cap.
    std::string cg_text = read_all("/proc/self/cgroup");
    std::istringstream cg_iss(cg_text);
    std::string line, v2_rel;
    while (std::getline(cg_iss, line)) {
        if (line.compare(0, 3, "0::") == 0) {
            v2_rel = line.substr(3);
            while (!v2_rel.empty() && (v2_rel.back() == '\r' || v2_rel.back() == '\n')) { v2_rel.pop_back(); }
            break;
        }
    }
    if (!v2_rel.empty()) {
        std::string dir = std::string("/sys/fs/cgroup") + v2_rel;
        for (int depth = 0; depth < 16 && dir.size() >= 14; ++depth) {
            ZwaanHostMemorySnapshot cand{};
            zwaan_parse_cgroup_v2_fields(
                read_all(dir + "/memory.max"),
                read_all(dir + "/memory.current"),
                read_all(dir + "/memory.stat"),
                cand);
            if (cand.cgroup_limit_bytes > 0) {
                // Tighten to the strictest ancestor limit along the hierarchy.
                if (snap.cgroup_limit_bytes == 0 || cand.cgroup_limit_bytes < snap.cgroup_limit_bytes) {
                    snap.cgroup_limit_bytes         = cand.cgroup_limit_bytes;
                    snap.cgroup_current_bytes       = cand.cgroup_current_bytes;
                    snap.cgroup_inactive_file_bytes = cand.cgroup_inactive_file_bytes;
                }
            }
            if (dir == "/sys/fs/cgroup") { break; }
            const size_t slash = dir.rfind('/');
            if (slash == std::string::npos || slash < 14) { break; }
            dir.resize(slash);
        }
    }
#elif defined(_WIN32)
    const auto host = zwaan::native::platform::probe_host_memory();
    if (host.valid) {
        snap.mem_total_bytes        = static_cast<size_t>(host.total_phys_bytes);
        snap.mem_available_bytes    = static_cast<size_t>(host.avail_phys_bytes);
        snap.win_commit_limit_bytes = static_cast<size_t>(host.total_commit_bytes);
        snap.win_commit_avail_bytes = static_cast<size_t>(host.avail_commit_bytes);
    }
    const auto pm = zwaan::native::platform::probe_process_memory();
    snap.proc_rss_bytes      = static_cast<size_t>(pm.rss_bytes);
    snap.proc_rss_anon_bytes = static_cast<size_t>(pm.rss_anon_bytes);
    snap.proc_vmswap_bytes   = static_cast<size_t>(pm.swap_bytes);
    snap.psi_available       = false;
#elif defined(__APPLE__)
    const auto host = zwaan::native::platform::probe_host_memory();
    if (host.valid) {
        snap.mem_total_bytes       = static_cast<size_t>(host.total_phys_bytes);
        snap.mem_available_bytes   = static_cast<size_t>(host.avail_phys_bytes);
        snap.darwin_pressure_level = host.memory_pressure_level;
    }
    const auto pm = zwaan::native::platform::probe_process_memory();
    snap.proc_rss_bytes = static_cast<size_t>(pm.rss_bytes);
    snap.psi_available  = false;
#endif
    return snap;
}

// Dynamic device-memory safety reserve computed from device capacity & allocator alignment
// rather than hardcoded GPU profiles or fixed 64/128/144 MiB floors.
inline size_t zwaan_dynamic_vram_floor(size_t free_vram,
                                       size_t total_vram,
                                       size_t buft_alignment,
                                       size_t n_allocs,
                                       size_t configured_margin,
                                       bool   margin_explicit) {
    if (margin_explicit) {
        return configured_margin;
    }
    constexpr size_t kMinDriverFloor = size_t(32) << 20;
    constexpr size_t kMaxDriverFloor = size_t(512) << 20;
    const size_t align_pad = n_allocs * std::max<size_t>(buft_alignment, size_t(2) << 20);
    size_t proportional = 0;
    if (total_vram > 0) {
        // 3.5% of total device VRAM for CUDA/driver/display allocator metadata & fragmentation.
        proportional = (total_vram / 1000) * 35;
    } else if (free_vram > 0) {
        // Fallback when only free_vram is known (e.g. isolated budget query): 12% of free VRAM.
        proportional = (free_vram / 100) * 12;
    }
    const size_t dynamic_floor = std::clamp(proportional + align_pad, kMinDriverFloor, kMaxDriverFloor);
    return configured_margin > 0 ? std::min(configured_margin, dynamic_floor) : dynamic_floor;
}

// Separate persistent-KV vs transient-P3 arena budgeting (replaces hardcoded 144 MiB / 64 MiB floors).
inline size_t zwaan_plan_separated_vram_budget(size_t free_vram,
                                               size_t total_vram,
                                               size_t shared_expert_bytes,
                                               size_t full_kv_bytes,
                                               size_t buft_alignment,
                                               size_t configured_margin,
                                               bool   margin_explicit) {
    const size_t persistent_reserve = configured_margin;
    const size_t base_budget = free_vram > persistent_reserve ? free_vram - persistent_reserve : 0;
    if (margin_explicit) {
        return base_budget;
    }
    // Dynamic allocator/driver floor scales with device VRAM + alignment (zero hardcoded 144/64 MiB).
    const size_t kv_floor = zwaan_dynamic_vram_floor(free_vram, total_vram, buft_alignment, 2, configured_margin, false);
    if (full_kv_bytes > base_budget && free_vram >= full_kv_bytes + kv_floor) {
        return std::max(full_kv_bytes, shared_expert_bytes);
    }
    const size_t transient_floor = zwaan_dynamic_vram_floor(free_vram, total_vram, buft_alignment, 1, configured_margin, false);
    if (shared_expert_bytes > base_budget && free_vram >= shared_expert_bytes + transient_floor) {
        return shared_expert_bytes;
    }
    return base_budget;
}

struct ZwaanP3AdmissionInput {
    // Device memory (live pre-execution snapshot)
    size_t free_vram_bytes                = 0;
    size_t total_vram_bytes               = 0;
    size_t buft_alignment                 = 256;
    size_t configured_vram_margin         = size_t(256) << 20;
    bool   vram_margin_explicit           = false;

    // Separate persistent vs transient VRAM consumers
    size_t persistent_kv_bytes            = 0; // Already resident or reserved persistent KV
    size_t p3_slot_bytes                  = 0; // One P3 layer staging arena
    bool   slot0_already_backed           = false; // True if shared KV arena or pre-allocated slot0 covers slot 0
    bool   slot1_already_backed           = false; // True if slot 1 already allocated
    size_t compute_workspace_p3_bytes     = 0; // 1-layer P3 compute buffer
    size_t compute_workspace_batch_bytes  = 0; // Batch-major compute buffer (if larger than P3's)

    // Capabilities & execution shape (for performance-vs-cost evaluation of buf=2 vs buf=1)
    bool     has_async_dma                = true;
    int      explicit_p3_buffers          = 0; // 0 = auto, 1 = single, 2 = double
    int      n_moe_layers                 = 0;
    uint32_t n_tokens                     = 0;
    uint32_t n_ubatch                     = 512;

    // Host RAM working-set (live pre-execution snapshot)
    ZwaanHostMemorySnapshot host_mem      = {};
    size_t explicit_ram_reserve_bytes     = 0;
    size_t moe_host_total_bytes           = 0; // Total host MoE weights across layers
    bool   moe_is_file_mapped             = false;
    double moe_residency_frac             = 1.0; // [0.0, 1.0] from mincore(); already-resident pages NOT double-counted
    size_t ple_active_bytes               = 0; // Non-lazy active PLE working set if any
    size_t hidden_state_staging_bytes     = 0; // P3 inter-layer host activation staging (n_tokens * n_embd_hc * 4)
    size_t pinned_dma_bytes               = size_t(32) << 20; // Pinned bounce ring for buf=2 async DMA
    size_t temp_unrepack_bytes            = 0; // Sync unrepack scratch (16 MiB when CPU_REPACK)
    size_t batch_major_ram_delta_bytes    = 0; // Incremental host scratch if falling back to batch-major
};

struct ZwaanP3AdmissionDecision {
    ZwaanExecutionPlanKind plan                  = ZWAAN_EXEC_PLAN_BATCH_MAJOR;
    int                    admitted_buffers      = 0; // 0=batch-major/reject, 1=single, 2=double
    bool                   fallback_budget_valid = true;
    size_t                 vram_required_bytes   = 0;
    size_t                 vram_floor_bytes      = 0;
    size_t                 ram_required_bytes    = 0;
    size_t                 ram_effective_avail   = 0;
    size_t                 ram_os_reserve        = 0;
    std::string            reason;
};

// Joint VRAM + Host RAM pre-execution admission evaluator.
// Evaluates: (1) safe & beneficial buf=2, (2) safe & beneficial buf=1,
// (3) validated batch-major fallback, (4) explicit rejection if no plan fits safely.
inline ZwaanP3AdmissionDecision zwaan_evaluate_p3_admission(const ZwaanP3AdmissionInput & in) {
    ZwaanP3AdmissionDecision out{};
    const size_t eff_ram_avail = in.host_mem.effective_available_bytes();
    const size_t os_reserve    = in.host_mem.dynamic_os_reserve_bytes(in.explicit_ram_reserve_bytes);
    const ZwaanPressureLevel ram_pressure = in.host_mem.pressure_level(in.explicit_ram_reserve_bytes);
    out.ram_effective_avail = eff_ram_avail;
    out.ram_os_reserve      = os_reserve;

    const size_t slot0_inc = in.slot0_already_backed ? 0 : in.p3_slot_bytes;
    const size_t slot1_inc = in.slot1_already_backed ? 0 : in.p3_slot_bytes;

    const size_t vram_floor_1 = zwaan_dynamic_vram_floor(
        in.free_vram_bytes, in.total_vram_bytes, in.buft_alignment, 1,
        in.configured_vram_margin, in.vram_margin_explicit);
    const size_t vram_floor_2 = zwaan_dynamic_vram_floor(
        in.free_vram_bytes, in.total_vram_bytes, in.buft_alignment, 2,
        in.configured_vram_margin, in.vram_margin_explicit);

    // Compute incremental anonymous + un-reclaimed host RAM demand for P3.
    // Note:
    // - Already-allocated anonymous weights (!moe_is_file_mapped, e.g. CPU_REPACK) are already
    //   deducted from Linux MemAvailable, so they MUST NOT be counted a second time.
    // - File-backed mmap pages already resident in OS page cache are already included inside
    //   MemAvailable (reclaimable file cache); P3 streams one layer at a time so the strict
    //   incremental resident floor is one streaming window (`2 * p3_slot_bytes`) plus P3's
    //   anonymous hidden-state staging, pinned DMA ring (buf=2), and active non-lazy PLE.
    const double clamped_res = std::clamp(in.moe_residency_frac, 0.0, 1.0);
    const size_t non_resident_moe = in.moe_is_file_mapped
        ? static_cast<size_t>(std::llround((1.0 - clamped_res) * static_cast<double>(in.moe_host_total_bytes)))
        : 0;
    const size_t streaming_window = in.moe_is_file_mapped
        ? std::min(non_resident_moe, in.p3_slot_bytes * 2)
        : 0;
    const size_t p3_ram_single = in.hidden_state_staging_bytes + in.temp_unrepack_bytes + in.ple_active_bytes + streaming_window;
    const size_t p3_ram_double = p3_ram_single + in.pinned_dma_bytes;

    auto ram_fits = [&](size_t needed) -> bool {
        if (eff_ram_avail == 0) { return true; } // Unknown/non-Linux host telemetry: cannot prove RAM failure.
        return eff_ram_avail >= os_reserve + needed;
    };
    auto vram_fits = [&](size_t needed, size_t floor) -> bool {
        if (in.total_vram_bytes == 0 && in.free_vram_bytes == 0) { return true; }
        return in.free_vram_bytes >= needed + floor;
    };

    // Validate batch-major fallback's own VRAM and RAM budget (every fallback must pass its own budget).
    const size_t batch_extra_vram = (in.compute_workspace_batch_bytes > in.compute_workspace_p3_bytes)
        ? (in.compute_workspace_batch_bytes - in.compute_workspace_p3_bytes)
        : 0;
    const bool batch_vram_ok = vram_fits(batch_extra_vram, vram_floor_1);
    const bool batch_ram_ok  = ram_fits(in.batch_major_ram_delta_bytes + in.ple_active_bytes);
    out.fallback_budget_valid = batch_vram_ok && batch_ram_ok;

    if (in.p3_slot_bytes == 0) {
        if (out.fallback_budget_valid) {
            out.plan = ZWAAN_EXEC_PLAN_BATCH_MAJOR;
            out.reason = "no_host_moe_slot";
        } else {
            out.plan = ZWAAN_EXEC_PLAN_REJECT;
            out.reason = !batch_vram_ok ? "batch_major_vram_insufficient" : "batch_major_ram_insufficient";
        }
        return out;
    }

    // Severe host RAM/PSI/swap thrashing guard: P3 allocates large inter-layer host activation buffers
    // (`n_tokens * n_embd_hc * 4`) that worsen thrashing compared to single-ubatch batch-major.
    const bool severe_psi_thrash = in.host_mem.psi_available &&
        in.host_mem.psi_full_avg10 >= zwaan_pressure_thresholds::kPsiFullCritEnter;
    const bool p3_staging_risky_under_pressure =
        (ram_pressure == ZWAAN_PRESSURE_CRITICAL) &&
        (severe_psi_thrash || !ram_fits(p3_ram_single) ||
         (eff_ram_avail > 0 && in.hidden_state_staging_bytes > eff_ram_avail / 4));

    if (!p3_staging_risky_under_pressure) {
        // Candidate 1: Double-buffered async DMA (buf=2) — ONLY when both safe AND beneficial!
        const bool want_double = (in.explicit_p3_buffers != 1) && in.has_async_dma && (in.n_moe_layers >= 2);
        const size_t vram_need_2 = slot0_inc + slot1_inc;
        const bool vram_ok_2 = vram_fits(vram_need_2, vram_floor_2);
        const bool ram_ok_2  = ram_fits(p3_ram_double) && (ram_pressure != ZWAAN_PRESSURE_CRITICAL);

        // Cost-vs-benefit guard: do NOT pick buf=2 automatically if there is only a single small ubatch
        // (tiny compute window to overlap) and committing slot 1 leaves less than 2x driver floor headroom.
        const bool single_ubatch_tiny = (in.n_tokens > 0 && in.n_ubatch > 0 && in.n_tokens <= in.n_ubatch);
        const bool tight_after_slot1  = (in.total_vram_bytes > 0) &&
            (in.free_vram_bytes < vram_need_2 + vram_floor_2 * 2);
        const bool double_beneficial  = (in.explicit_p3_buffers == 2) || !(single_ubatch_tiny && tight_after_slot1);

        if (want_double && vram_ok_2 && ram_ok_2 && double_beneficial) {
            out.plan                = ZWAAN_EXEC_PLAN_P3_DOUBLE;
            out.admitted_buffers    = 2;
            out.vram_required_bytes = vram_need_2;
            out.vram_floor_bytes    = vram_floor_2;
            out.ram_required_bytes  = p3_ram_double;
            out.reason              = "admitted_p3_double";
            return out;
        }

        // Candidate 2: Single-buffered layer staging (buf=1).
        const bool vram_ok_1 = vram_fits(slot0_inc, vram_floor_1);
        const bool ram_ok_1  = ram_fits(p3_ram_single);
        if (vram_ok_1 && ram_ok_1) {
            out.plan                = ZWAAN_EXEC_PLAN_P3_SINGLE;
            out.admitted_buffers    = 1;
            out.vram_required_bytes = slot0_inc;
            out.vram_floor_bytes    = vram_floor_1;
            out.ram_required_bytes  = p3_ram_single;
            if (!want_double) {
                out.reason = (in.explicit_p3_buffers == 1) ? "admitted_p3_single_explicit"
                           : (!in.has_async_dma ? "admitted_p3_single_no_async_dma" : "admitted_p3_single_few_layers");
            } else if (!vram_ok_2) {
                out.reason = "admitted_p3_single_slot1_vram_tight";
            } else if (!ram_ok_2) {
                out.reason = "admitted_p3_single_ram_tight";
            } else {
                out.reason = "admitted_p3_single_low_overlap_benefit";
            }
            return out;
        }
    }

    // Candidate 3: Validated batch-major fallback (only if its OWN resource budget passes!).
    if (out.fallback_budget_valid) {
        out.plan                = ZWAAN_EXEC_PLAN_BATCH_MAJOR;
        out.admitted_buffers    = 0;
        out.vram_required_bytes = batch_extra_vram;
        out.vram_floor_bytes    = vram_floor_1;
        out.ram_required_bytes  = in.batch_major_ram_delta_bytes + in.ple_active_bytes;
        if (p3_staging_risky_under_pressure) {
            out.reason = severe_psi_thrash ? "fallback_batch_major_psi_pressure" : "fallback_batch_major_ram_pressure";
        } else if (!vram_fits(slot0_inc, vram_floor_1)) {
            out.reason = "fallback_batch_major_vram_tight";
        } else {
            out.reason = "fallback_batch_major_ram_tight";
        }
        return out;
    }

    // Candidate 4: Neither P3 nor batch-major fits safely -> explicit rejection BEFORE state mutation.
    out.plan                = ZWAAN_EXEC_PLAN_REJECT;
    out.admitted_buffers    = 0;
    out.vram_required_bytes = std::min(slot0_inc, batch_extra_vram);
    out.vram_floor_bytes    = vram_floor_1;
    out.ram_required_bytes  = in.batch_major_ram_delta_bytes + in.ple_active_bytes;
    if (!batch_vram_ok && !batch_ram_ok) {
        out.reason = "reject_vram_and_ram_exhausted";
    } else if (!batch_vram_ok) {
        out.reason = "reject_vram_exhausted";
    } else {
        out.reason = "reject_ram_or_cgroup_exhausted";
    }
    return out;
}

// Unified 11-bucket Resource Budget (G2.3) shared conceptually between Rust control-plane
// planner (policy owner) and native data-plane pre-allocation / pre-execution verifier.
// Separates discrete GPU vs Unified UMA memory models and never double-counts file-backed
// mmap pages alongside anonymous resident weights.
struct ZwaanResourceBudget {
    bool   is_unified_memory           = false;
    bool   kv_on_gpu                   = true;
    bool   recurrent_on_gpu            = true;
    double file_residency_frac         = zwaan_pressure_thresholds::kDefaultFileResidencyFrac; // Expected active fraction of file-backed pages

    size_t resident_model_weights_bytes = 0; // Non-reclaimable anonymous host weights (e.g. CPU_REPACK)
    size_t file_backed_tensor_bytes     = 0; // Clean demand-paged mmap weights + lazy PLE
    size_t gpu_weights_bytes            = 0; // Offloaded GPU weights (+ mmproj/MTP GPU weights)
    size_t kv_cache_bytes               = 0; // Persistent KV cache (GPU or host per kv_on_gpu)
    size_t recurrent_state_bytes        = 0; // O(1) recurrent state (GPU or host per recurrent_on_gpu)
    size_t compute_workspace_bytes      = 0; // Graph compute scratch
    size_t transient_p3_arena_bytes     = 0; // Transient P3 layer staging slot(s)
    size_t dma_staging_bytes            = 0; // Sync unrepack / DMA transfer scratch
    size_t pinned_host_bytes            = 0; // Pinned host DMA ring / host KV mirror (0 on UMA)
    size_t allocation_overhead_bytes    = 0; // Runtime/driver/alignment overhead
    size_t os_user_reserve_bytes        = 0; // Explicit user/OS reserve (0 = dynamic proportional floor)
};

struct ZwaanBudgetValidation {
    bool        admitted            = false;
    size_t      vram_required_bytes = 0;
    size_t      vram_available_bytes = 0;
    size_t      ram_required_bytes  = 0;
    size_t      ram_available_bytes = 0;
    std::string reason;
};

inline ZwaanBudgetValidation zwaan_validate_resource_budget(
        const ZwaanResourceBudget &     b,
        size_t                          free_vram_bytes,
        size_t                          total_vram_bytes,
        const ZwaanHostMemorySnapshot & host_mem) {
    ZwaanBudgetValidation res{};
    const size_t eff_ram = host_mem.effective_available_bytes();
    const size_t os_res  = host_mem.dynamic_os_reserve_bytes(b.os_user_reserve_bytes);
    const double f_frac  = std::clamp(b.file_residency_frac, 0.0, 1.0);
    const size_t file_working = static_cast<size_t>(std::llround(f_frac * static_cast<double>(b.file_backed_tensor_bytes)));

    if (b.is_unified_memory) {
        // Unified UMA: GPU weights, KV, recurrent state, compute workspace, and host working-set
        // all share a single physical memory pool (never double-budgeted as discrete VRAM + RAM).
        const size_t shared_need =
            b.resident_model_weights_bytes +
            file_working +
            b.gpu_weights_bytes +
            b.kv_cache_bytes +
            b.recurrent_state_bytes +
            b.compute_workspace_bytes +
            b.transient_p3_arena_bytes +
            b.dma_staging_bytes +
            b.allocation_overhead_bytes;
        res.vram_required_bytes  = 0;
        res.vram_available_bytes = 0;
        res.ram_required_bytes   = shared_need + os_res;
        res.ram_available_bytes  = eff_ram;
        if (eff_ram > 0 && res.ram_required_bytes > eff_ram) {
            res.admitted = false;
            res.reason   = "uma_shared_memory_exceeded";
            return res;
        }
        res.admitted = true;
        res.reason   = "admitted_uma";
        return res;
    }

    // Discrete GPU: separate device VRAM pool and host RAM pool cleanly.
    const size_t vram_need =
        b.gpu_weights_bytes +
        (b.kv_on_gpu ? b.kv_cache_bytes : 0) +
        (b.recurrent_on_gpu ? b.recurrent_state_bytes : 0) +
        b.compute_workspace_bytes +
        b.transient_p3_arena_bytes +
        b.allocation_overhead_bytes;
    const size_t vram_floor = zwaan_dynamic_vram_floor(
        free_vram_bytes, total_vram_bytes, 256, 2, b.os_user_reserve_bytes, b.os_user_reserve_bytes > 0);

    const size_t ram_need =
        b.resident_model_weights_bytes +
        file_working +
        (!b.kv_on_gpu ? b.kv_cache_bytes : 0) +
        (!b.recurrent_on_gpu ? b.recurrent_state_bytes : 0) +
        b.dma_staging_bytes +
        b.pinned_host_bytes;

    res.vram_required_bytes  = vram_need + (vram_need > 0 ? vram_floor : 0);
    res.vram_available_bytes = free_vram_bytes;
    res.ram_required_bytes   = ram_need + os_res;
    res.ram_available_bytes  = eff_ram;

    if (vram_need > 0 && (total_vram_bytes > 0 || free_vram_bytes > 0) && res.vram_required_bytes > free_vram_bytes) {
        res.admitted = false;
        res.reason   = "discrete_vram_exceeded";
        return res;
    }
    if (ram_need > 0 && eff_ram > 0 && res.ram_required_bytes > eff_ram) {
        res.admitted = false;
        res.reason   = "discrete_host_ram_exceeded";
        return res;
    }
    res.admitted = true;
    res.reason   = "admitted_discrete";
    return res;
}
