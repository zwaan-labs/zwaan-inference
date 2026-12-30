#pragma once
// Extended per-trial telemetry helpers for z5_native_bench (John6666 Section 3).
// Reuses zwaan::native::Sha256 from zwaan_gguf_digest.h; distinguishes missing telemetry
// (`null` in JSON) strictly from numeric `0`; NEVER modifies or drops OS page caches.

#include "zwaan_gguf_digest.h"
#include "zwaan_gguf_loader.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace zwaan::bench {

// Short 12-hex SHA-256 matching Python `hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()[:12]`.
inline std::string token_list_id_hash(const std::vector<int32_t> & ids) {
    std::string payload;
    payload.reserve(ids.size() * 8 + 4);
    payload.push_back('[');
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) { payload += ", "; }
        payload += std::to_string(ids[i]);
    }
    payload.push_back(']');
    zwaan::native::Sha256 sha;
    sha.update(payload.data(), payload.size());
    const std::string full = sha.finalize_hex();
    return full.substr(0, 12);
}

inline std::optional<uint64_t> read_proc_self_io_read_bytes() {
#if defined(__linux__)
    std::ifstream f("/proc/self/io");
    if (!f.is_open()) { return std::nullopt; }
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("read_bytes:", 0) == 0) {
            unsigned long long val = 0;
            if (std::sscanf(line.c_str() + 11, " %llu", &val) == 1) {
                return static_cast<uint64_t>(val);
            }
            return std::nullopt;
        }
    }
#endif
    return std::nullopt;
}

inline std::optional<uint64_t> delta_opt_u64(std::optional<uint64_t> a, std::optional<uint64_t> b) {
    if (!a.has_value() || !b.has_value() || *b < *a) { return std::nullopt; }
    return *b - *a;
}

inline std::optional<double> read_cpu0_freq_mhz() {
#if defined(__linux__)
    std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
    if (!f.is_open()) { return std::nullopt; }
    double khz = 0.0;
    if (f >> khz && khz > 0.0) { return khz / 1000.0; }
#endif
    return std::nullopt;
}

struct MincoreResidency {
    uint64_t resident_bytes = 0;
    uint64_t total_bytes    = 0;
    double   resident_mib() const { return static_cast<double>(resident_bytes) / (1024.0 * 1024.0); }
    double   ratio() const {
        return total_bytes > 0 ? static_cast<double>(resident_bytes) / static_cast<double>(total_bytes) : 0.0;
    }
};

// Strictly read-only mmap + mincore probe (never calls madvise/fadvise/drop_caches).
inline std::optional<MincoreResidency> probe_shards_mincore_mib(
        const std::vector<zwaan::native::ShardInfo> & shards) {
#if defined(__linux__)
    if (shards.empty()) { return std::nullopt; }
    const long page_sz_l = sysconf(_SC_PAGESIZE);
    if (page_sz_l <= 0) { return std::nullopt; }
    const size_t page_sz = static_cast<size_t>(page_sz_l);
    MincoreResidency out{};
    bool any_ok = false;
    std::vector<unsigned char> vec;
    for (const auto & sh : shards) {
        if (sh.path.empty()) { continue; }
        const int fd = open(sh.path.c_str(), O_RDONLY);
        if (fd < 0) { return std::nullopt; }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 0) {
            close(fd);
            return std::nullopt;
        }
        const size_t fsize = static_cast<size_t>(st.st_size);
        out.total_bytes += static_cast<uint64_t>(fsize);
        if (fsize == 0) {
            close(fd);
            any_ok = true;
            continue;
        }
        void * map = mmap(nullptr, fsize, PROT_NONE, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) {
            close(fd);
            return std::nullopt;
        }
        const size_t n_pages = (fsize + page_sz - 1) / page_sz;
        vec.assign(n_pages, 0);
        const int rc = mincore(map, fsize, vec.data());
        munmap(map, fsize);
        close(fd);
        if (rc != 0) { return std::nullopt; }
        size_t res_pages = 0;
        for (size_t i = 0; i < n_pages; ++i) {
            if (vec[i] & 1u) { ++res_pages; }
        }
        const size_t full_bytes = std::min<size_t>(fsize, res_pages * page_sz);
        out.resident_bytes += static_cast<uint64_t>(full_bytes);
        any_ok = true;
    }
    if (!any_ok) { return std::nullopt; }
    return out;
#else
    (void)shards;
    return std::nullopt;
#endif
}

struct RepetitionSummary {
    int32_t max_run_length = 0;
    std::optional<int32_t> max_run_token = std::nullopt;
    size_t  unique_tokens = 0;
    bool    degenerate_repetition = false;
};

inline RepetitionSummary analyze_token_repetition(const std::vector<int32_t> & tokens, int32_t threshold = 16) {
    RepetitionSummary rs{};
    if (tokens.empty()) { return rs; }
    int32_t best_len = 1;
    int32_t best_tok = tokens[0];
    int32_t cur_len = 1;
    std::vector<int32_t> uniq = tokens;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    for (size_t i = 1; i < tokens.size(); ++i) {
        if (tokens[i] == tokens[i - 1]) {
            ++cur_len;
            if (cur_len > best_len) {
                best_len = cur_len;
                best_tok = tokens[i];
            }
        } else {
            cur_len = 1;
        }
    }
    rs.max_run_length = best_len;
    rs.max_run_token = best_tok;
    rs.unique_tokens = uniq.size();
    rs.degenerate_repetition = (best_len >= threshold);
    return rs;
}

template <typename T>
inline void json_emit_opt(std::ostringstream & js, const std::optional<T> & v) {
    if (v.has_value()) { js << *v; }
    else               { js << "null"; }
}

inline void json_emit_opt_u64(std::ostringstream & js, const std::optional<uint64_t> & v) {
    if (v.has_value()) { js << *v; }
    else               { js << "null"; }
}

inline void json_emit_opt_i32(std::ostringstream & js, const std::optional<int32_t> & v) {
    if (v.has_value()) { js << *v; }
    else               { js << "null"; }
}

inline void json_emit_opt_double(std::ostringstream & js, const std::optional<double> & v) {
    if (v.has_value()) { js << *v; }
    else               { js << "null"; }
}

} // namespace zwaan::bench
