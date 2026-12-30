// Backend-neutral Hardware Abstraction Layer (HAL) over upstream ggml-backend.h.
// Selects physical GPUs dynamically by PCI bus ID / capability / available memory rather than
// fixed enumeration index or device-name heuristics, and deduplicates multi-backend views of
// the same physical GPU so device memory is never double-budgeted.
#pragma once

#include "ggml-backend.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_platform.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

enum ZwaanBackendKind : int32_t {
    ZWAAN_BACKEND_CPU     = 0,
    ZWAAN_BACKEND_CUDA    = 1,
    ZWAAN_BACKEND_ROCM    = 2,
    ZWAAN_BACKEND_VULKAN  = 3,
    ZWAAN_BACKEND_METAL   = 4,
    ZWAAN_BACKEND_UNKNOWN = 5,
};

// Static device capabilities separated cleanly from live dynamic memory availability.
struct ZwaanBackendCaps {
    ZwaanBackendKind kind                  = ZWAAN_BACKEND_CPU;
    const char *     name                  = "cpu";
    std::string      pci_bus_id;           // canonical lowercase "dddd:bb:dd.f" if available
    bool             is_gpu                = false;
    bool             is_uma                = false;
    bool             supports_async        = false;
    bool             supports_events       = false;
    bool             supports_fast_h2d     = false;
    bool             has_custom_s1_kernels = false;
    bool             has_async_p3_dma      = false;
    bool             supports_pinned_host  = false;
    // Dynamic availability snapshot (re-queried separately on pre-execution revalidation).
    size_t           free_mem              = 0;
    size_t           total_mem             = 0;
};

inline bool zwaan_is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

inline char zwaan_to_ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
}

inline bool zwaan_is_ascii_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

// Normalize PCI bus IDs ("00000000:01:00.0", "0000:01:00.0", "01:00.0") to canonical "dddd:bb:dd.f".
inline std::string zwaan_normalize_pci_bus_id(const char * raw) {
    if (!raw || !*raw) { return {}; }
    std::string s;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p) {
        if (!zwaan_is_ascii_space(*p)) {
            s.push_back(zwaan_to_ascii_lower(*p));
        }
    }
    if (s.empty()) { return {}; }
    // Count ':' separators: 2 -> "domain:bus:dev.fn", 1 -> "bus:dev.fn"
    size_t first_colon = s.find(':');
    if (first_colon == std::string::npos) { return s; }
    size_t second_colon = s.find(':', first_colon + 1);
    if (second_colon == std::string::npos) {
        return "0000:" + s;
    }
    std::string dom = s.substr(0, first_colon);
    // Strip leading zeros down to 4 hex chars (NVML emits 8-char domain "00000000:", sysfs/ggml emits "0000:").
    while (dom.size() > 4 && dom.front() == '0') {
        dom.erase(dom.begin());
    }
    while (dom.size() < 4) {
        dom.insert(dom.begin(), '0');
    }
    return dom + s.substr(first_colon);
}

// Pure attention-dispatch negotiation independent of live GGML backends.
// Strict modes (FlashAttn, Standard) never silently override user intent.
enum ZwaanAttentionMode : uint8_t {
    ZWAAN_ATTN_AUTO       = 0,
    ZWAAN_ATTN_FLASH_ATTN = 1,
    ZWAAN_ATTN_STANDARD   = 2,
};

struct ZwaanAttentionDecision {
    bool ok              = false;
    bool use_flash_attn  = false;
    bool fell_back_to_std = false;
    const char * reason  = "";
};

inline ZwaanAttentionDecision zwaan_resolve_attention_policy(
        ZwaanAttentionMode requested,
        bool               fa_supported,
        bool               v_quantized) {
    if (requested == ZWAAN_ATTN_FLASH_ATTN) {
        if (!fa_supported) {
            return {false, false, false, "flash_attn_unsupported"};
        }
        return {true, true, false, ""};
    }
    if (requested == ZWAAN_ATTN_STANDARD) {
        if (v_quantized) {
            return {false, false, false, "standard_unsupported_quant_v"};
        }
        return {true, false, false, ""};
    }
    if (fa_supported) {
        return {true, true, false, ""};
    }
    if (v_quantized) {
        return {false, false, false, "no_supported_path_quant_v"};
    }
    return {true, false, true, "auto_fallback_standard"};
}

inline const char * zwaan_backend_kind_name(ZwaanBackendKind kind) {
    switch (kind) {
        case ZWAAN_BACKEND_CUDA:   return "cuda";
        case ZWAAN_BACKEND_ROCM:   return "rocm";
        case ZWAAN_BACKEND_VULKAN: return "vulkan";
        case ZWAAN_BACKEND_METAL:  return "metal";
        case ZWAAN_BACKEND_CPU:    return "cpu";
        default:                   return "unknown";
    }
}

inline std::string zwaan_ascii_trim_lower(const char * raw) {
    if (!raw || !*raw) { return {}; }
    const unsigned char * start = reinterpret_cast<const unsigned char *>(raw);
    while (*start && zwaan_is_ascii_space(*start)) { ++start; }
    const unsigned char * end = start + std::strlen(reinterpret_cast<const char *>(start));
    while (end > start && zwaan_is_ascii_space(*(end - 1))) { --end; }
    std::string out;
    out.reserve(static_cast<size_t>(end - start));
    for (const unsigned char * p = start; p < end; ++p) {
        out.push_back(zwaan_to_ascii_lower(*p));
    }
    return out;
}

inline ZwaanBackendKind zwaan_backend_kind_from_name(const char * backend_name) {
    std::string norm = zwaan_ascii_trim_lower(backend_name);
    if (norm.empty()) { return ZWAAN_BACKEND_UNKNOWN; }
    // Strip trailing instance digits (e.g. "CUDA0", "ROCm0", "MTL0", "Vulkan1") without loose substring matching.
    while (!norm.empty() && zwaan_is_ascii_digit(static_cast<unsigned char>(norm.back()))) {
        norm.pop_back();
    }
    if (norm == "cuda")                        { return ZWAAN_BACKEND_CUDA; }
    if (norm == "rocm" || norm == "hip")       { return ZWAAN_BACKEND_ROCM; }
    if (norm == "vulkan" || norm == "vk")      { return ZWAAN_BACKEND_VULKAN; }
    if (norm == "metal" || norm == "mtl")      { return ZWAAN_BACKEND_METAL; }
    if (norm == "cpu")                         { return ZWAAN_BACKEND_CPU; }
    return ZWAAN_BACKEND_UNKNOWN;
}

enum ZwaanBackendRequestMode : uint8_t {
    ZWAAN_BE_REQ_AUTO     = 0,
    ZWAAN_BE_REQ_CPU      = 1,
    ZWAAN_BE_REQ_ANY_GPU  = 2,
    ZWAAN_BE_REQ_SPECIFIC = 3,
    ZWAAN_BE_REQ_INVALID  = 4,
};

struct ZwaanBackendRequest {
    ZwaanBackendRequestMode mode = ZWAAN_BE_REQ_AUTO;
    ZwaanBackendKind        kind = ZWAAN_BACKEND_UNKNOWN;
};

// Normalize ZWAAN_DEVICE_BACKEND env values case-insensitively and fail closed on unknown/whitespace-only inputs.
inline ZwaanBackendRequest zwaan_parse_backend_request(const char * raw) {
    if (!raw || raw[0] == '\0') {
        return {ZWAAN_BE_REQ_AUTO, ZWAAN_BACKEND_UNKNOWN};
    }
    const std::string norm = zwaan_ascii_trim_lower(raw);
    if (norm.empty()) {
        return {ZWAAN_BE_REQ_INVALID, ZWAAN_BACKEND_UNKNOWN};
    }
    if (norm == "auto") {
        return {ZWAAN_BE_REQ_AUTO, ZWAAN_BACKEND_UNKNOWN};
    }
    if (norm == "gpu") {
        return {ZWAAN_BE_REQ_ANY_GPU, ZWAAN_BACKEND_UNKNOWN};
    }
    const ZwaanBackendKind kind = zwaan_backend_kind_from_name(norm.c_str());
    if (kind == ZWAAN_BACKEND_CPU) {
        return {ZWAAN_BE_REQ_CPU, ZWAAN_BACKEND_CPU};
    }
    if (kind != ZWAAN_BACKEND_UNKNOWN) {
        return {ZWAAN_BE_REQ_SPECIFIC, kind};
    }
    return {ZWAAN_BE_REQ_INVALID, ZWAAN_BACKEND_UNKNOWN};
}

inline const char * zwaan_backend_compiled_name() {
#if defined(ZWAAN_HIP) || defined(GGML_USE_HIP)
    return "rocm";
#elif defined(ZWAAN_CUDA) || defined(GGML_USE_CUDA)
    return "cuda";
#elif defined(ZWAAN_VULKAN) || defined(GGML_USE_VULKAN)
    return "vulkan";
#elif defined(GGML_USE_METAL)
    return "metal";
#else
    return "cpu";
#endif
}

inline const char * zwaan_backend_dev_reg_name(ggml_backend_dev_t dev) {
    if (!dev) { return ""; }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * rname = reg ? ggml_backend_reg_name(reg) : nullptr;
    return rname ? rname : "";
}

inline bool zwaan_backend_dev_is_metal(ggml_backend_dev_t dev) {
    if (!dev) { return false; }
    // Upstream ggml-metal (1579b02) uses device name "MTL0" while registry name is "Metal".
    return zwaan_backend_kind_from_name(zwaan_backend_dev_reg_name(dev)) == ZWAAN_BACKEND_METAL ||
           zwaan_backend_kind_from_name(ggml_backend_dev_name(dev)) == ZWAAN_BACKEND_METAL;
}

inline bool zwaan_is_metal_plugin_filename(const std::string & name) {
    std::string lower;
    lower.reserve(name.size());
    for (unsigned char c : name) {
        lower.push_back(zwaan_to_ascii_lower(c));
    }
    return lower.find("metal") != std::string::npos;
}

inline bool zwaan_is_version_token(const std::string & s) {
    if (s.empty() ||
        !zwaan_is_ascii_digit(static_cast<unsigned char>(s.front())) ||
        !zwaan_is_ascii_digit(static_cast<unsigned char>(s.back()))) {
        return false;
    }
    bool prev_dot = false;
    for (unsigned char c : s) {
        if (c == '.') {
            if (prev_dot) { return false; }
            prev_dot = true;
        } else if (zwaan_is_ascii_digit(c)) {
            prev_dot = false;
        } else {
            return false;
        }
    }
    return true;
}

inline bool zwaan_is_allowed_ggml_backend_family(const std::string & family) {
    // Matches upstream ggml_backend_load_all_from_path() (ggml-backend-reg.cpp, rev 1579b02).
    static constexpr const char * kAllowed[] = {
        "blas", "zendnn", "zdnn", "cann", "cuda", "hip", "hrx", "metal",
        "rpc", "sycl", "vulkan", "virtgpu", "opencl", "hexagon", "musa",
        "openvino", "cpu",
    };
    for (const char * allowed : kAllowed) {
        if (family == allowed) { return true; }
    }
    return false;
}

// Returns canonical lowercase backend plugin key (e.g. "cpu", "cpu-haswell", "cuda", "metal")
// if `name` is a legitimate unversioned GGML backend plugin for the target OS, else "".
// Excludes core/support libraries (libggml*, libggml-base*, ggml.dll, ggml-base*), versioned
// aliases (*.so.1, *.1.dylib, *-1.2.0.so, *.dll.1), and Metal plugins when `skip_metal` is true.
inline std::string zwaan_ggml_backend_plugin_key(
        const std::string & name,
        bool                is_windows,
        bool                skip_metal) {
    if (name.empty()) { return {}; }
    std::string lower;
    lower.reserve(name.size());
    for (unsigned char c : name) {
        if (c == '/' || c == '\\') { return {}; }
        lower.push_back(zwaan_to_ascii_lower(c));
    }
    const char * prefix = is_windows ? "ggml-" : "libggml-";
    const size_t prefix_len = std::strlen(prefix);
    if (lower.size() <= prefix_len || lower.compare(0, prefix_len, prefix) != 0) {
        return {};
    }
    size_t ext_len = 0;
    if (is_windows) {
        if (lower.size() > 4 && lower.compare(lower.size() - 4, 4, ".dll") == 0) {
            ext_len = 4;
        }
    } else {
        if (lower.size() > 3 && lower.compare(lower.size() - 3, 3, ".so") == 0) {
            ext_len = 3;
        } else if (lower.size() > 6 && lower.compare(lower.size() - 6, 6, ".dylib") == 0) {
            ext_len = 6;
        }
    }
    if (ext_len == 0 || lower.size() <= prefix_len + ext_len) {
        return {};
    }
    const std::string rest = lower.substr(prefix_len, lower.size() - prefix_len - ext_len);
    const size_t dash = rest.find('-');
    const std::string family = (dash == std::string::npos) ? rest : rest.substr(0, dash);
    const std::string variant = (dash == std::string::npos) ? std::string{} : rest.substr(dash + 1);
    if (!zwaan_is_allowed_ggml_backend_family(family)) {
        return {};
    }
    if (skip_metal && family == "metal") {
        return {};
    }
    if (dash != std::string::npos && (variant.empty() || zwaan_is_version_token(variant))) {
        return {};
    }
    return rest;
}

// Filters, deterministically orders, and deduplicates backend plugin filenames against `seen_keys`.
inline std::vector<std::string> zwaan_select_ggml_backend_plugins(
        const std::vector<std::string> & filenames,
        bool                             is_windows,
        bool                             skip_metal,
        std::unordered_set<std::string> & seen_keys) {
    std::vector<std::string> sorted = filenames;
    std::sort(sorted.begin(), sorted.end());
    std::vector<std::string> selected;
    for (const std::string & fname : sorted) {
        const std::string key = zwaan_ggml_backend_plugin_key(fname, is_windows, skip_metal);
        if (key.empty()) { continue; }
        if (seen_keys.insert(key).second) {
            selected.push_back(fname);
        }
    }
    return selected;
}

inline bool zwaan_backend_is_apple_unified_metal(ggml_backend_dev_t dev) {
#if defined(__APPLE__)
    if (!zwaan_backend_dev_is_metal(dev)) { return false; }
    // Upstream ggml-metal (1579b02) reports GGML_BACKEND_DEVICE_TYPE_GPU even on unified-memory
    // Apple Silicon SoCs. Check OS architecture capability rather than hardcoded chip names.
    return zwaan::native::platform::is_apple_silicon_host();
#else
    (void) dev;
    return false;
#endif
}

inline bool zwaan_backend_is_uma(ggml_backend_dev_t dev) {
    if (!dev) { return false; }
    return ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU ||
           zwaan_backend_is_apple_unified_metal(dev);
}

inline bool zwaan_backend_is_gpu_dev(ggml_backend_dev_t dev) {
    if (!dev) { return false; }
    const enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
    return t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

inline ZwaanBackendCaps zwaan_backend_classify_dev(ggml_backend_dev_t dev) {
    ZwaanBackendCaps caps{};
    if (!dev) {
        return caps;
    }
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);

    const enum ggml_backend_dev_type t = props.type;
    caps.is_gpu = (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU);
    caps.is_uma = (t == GGML_BACKEND_DEVICE_TYPE_IGPU) || zwaan_backend_is_apple_unified_metal(dev);
    // Note: on Metal, ggml reports recommendedMaxWorkingSetSize (NOT guaranteed allocatable VRAM)
    // and saturating (recommendedMaxWorkingSetSize - currentAllocatedSize) as memory_free.
    caps.free_mem = props.memory_free;
    caps.total_mem = props.memory_total;
    caps.pci_bus_id = zwaan_normalize_pci_bus_id(props.device_id);
    caps.supports_async = props.caps.async;
    caps.supports_events = props.caps.events;
    caps.supports_fast_h2d = props.caps.fast_async_host_input;
    caps.supports_pinned_host = props.caps.host_buffer || (ggml_backend_dev_host_buffer_type(dev) != nullptr);

    const char * dname = props.name ? props.name : ggml_backend_dev_name(dev);
    ZwaanBackendKind bk = zwaan_backend_kind_from_name(dname);
    if (bk == ZWAAN_BACKEND_UNKNOWN) {
        bk = zwaan_backend_kind_from_name(zwaan_backend_dev_reg_name(dev));
    }
    if (bk == ZWAAN_BACKEND_UNKNOWN && !caps.is_gpu) {
        bk = ZWAAN_BACKEND_CPU;
    }
    caps.kind = bk;
    caps.name = zwaan_backend_kind_name(bk);

#if defined(ZWAAN_CUDA) || defined(ZWAAN_HIP)
    if (!caps.is_uma && caps.supports_async && caps.supports_events &&
        (caps.kind == ZWAAN_BACKEND_CUDA || caps.kind == ZWAAN_BACKEND_ROCM)) {
        caps.has_custom_s1_kernels = true;
        caps.has_async_p3_dma      = true;
    }
#endif
    return caps;
}

// Pure capability-based physical GPU descriptor & deduplication (unit-testable without live GPUs).
struct ZwaanBackendCandidate {
    size_t           orig_index = 0;
    ZwaanBackendCaps caps;
};

inline int zwaan_backend_capability_rank(const ZwaanBackendCaps & c) {
    int score = 0;
    if (!c.is_gpu)                { return -1; }
    if (!c.is_uma)                { score += 1000; } // discrete GPU over UMA
    if (c.has_async_p3_dma)       { score += 400; }  // async DMA + events + custom kernels
    if (c.has_custom_s1_kernels)  { score += 200; }
    if (c.supports_async)         { score += 100; }
    if (c.supports_events)        { score += 50; }
    if (c.supports_pinned_host)   { score += 25; }
    if (c.supports_fast_h2d)      { score += 10; }
    return score;
}

// Deduplicate multi-backend views of the same physical GPU (matching canonical PCI bus ID) so
// CUDA0 + Vulkan0 pointing to the same physical card never double-budget VRAM.
inline std::vector<ZwaanBackendCandidate> zwaan_dedup_physical_gpus(
        const std::vector<ZwaanBackendCandidate> & candidates) {
    std::vector<ZwaanBackendCandidate> unique;
    std::unordered_map<std::string, size_t> by_pci;
    for (const auto & cand : candidates) {
        if (!cand.caps.is_gpu) { continue; }
        if (cand.caps.pci_bus_id.empty()) {
            unique.push_back(cand);
            continue;
        }
        auto it = by_pci.find(cand.caps.pci_bus_id);
        if (it == by_pci.end()) {
            by_pci[cand.caps.pci_bus_id] = unique.size();
            unique.push_back(cand);
        } else {
            ZwaanBackendCandidate & cur = unique[it->second];
            const int cur_rank  = zwaan_backend_capability_rank(cur.caps);
            const int cand_rank = zwaan_backend_capability_rank(cand.caps);
            if (cand_rank > cur_rank || (cand_rank == cur_rank && cand.caps.free_mem > cur.caps.free_mem)) {
                cur = cand;
            }
        }
    }
    return unique;
}

// Select the primary physical GPU dynamically:
// 1. Exact canonical PCI bus ID match if explicitly requested (`__ZWAAN_PCI_ENV__`),
// 2. Otherwise highest-capability deduplicated GPU (discrete > UMA, async+events, highest free VRAM).
// Never relies on enumeration index 0 or hardcoded GPU model names.
inline size_t zwaan_select_primary_gpu_index(
        const std::vector<ZwaanBackendCandidate> & candidates,
        const char * explicit_pci_bus_id = nullptr) {
    const std::vector<ZwaanBackendCandidate> dedup = zwaan_dedup_physical_gpus(candidates);
    if (dedup.empty()) { return static_cast<size_t>(-1); }

    const bool has_explicit_pci = (explicit_pci_bus_id && explicit_pci_bus_id[0] != '\0');
    if (has_explicit_pci) {
        const std::string want_pci = zwaan_normalize_pci_bus_id(explicit_pci_bus_id);
        if (want_pci.empty()) {
            return static_cast<size_t>(-1);
        }
        for (const auto & c : dedup) {
            if (c.caps.pci_bus_id == want_pci) {
                return c.orig_index;
            }
        }
        // Fail closed: never silently fall back to another GPU when an explicit PCI target is missing/invalid.
        return static_cast<size_t>(-1);
    }

    const ZwaanBackendCandidate * best = &dedup[0];
    for (size_t i = 1; i < dedup.size(); ++i) {
        const ZwaanBackendCandidate & c = dedup[i];
        const int r_best = zwaan_backend_capability_rank(best->caps);
        const int r_cur  = zwaan_backend_capability_rank(c.caps);
        if (r_cur > r_best ||
            (r_cur == r_best && c.caps.free_mem > best->caps.free_mem) ||
            (r_cur == r_best && c.caps.free_mem == best->caps.free_mem && c.caps.total_mem > best->caps.total_mem)) {
            best = &c;
        }
    }
    return best->orig_index;
}

namespace zwaan_detail {
inline const char * & active_device_pci_slot() {
    thread_local const char * ptr = nullptr;
    return ptr;
}
} // namespace zwaan_detail

// Context-scoped thread-local PCI bus ID target (avoids process-global setenv races).
struct ZwaanDeviceScope {
    const char * prev;
    explicit ZwaanDeviceScope(const char * pci_bus_id) : prev(zwaan_detail::active_device_pci_slot()) {
        zwaan_detail::active_device_pci_slot() = (pci_bus_id && *pci_bus_id) ? pci_bus_id : nullptr;
    }
    ~ZwaanDeviceScope() { zwaan_detail::active_device_pci_slot() = prev; }
    ZwaanDeviceScope(const ZwaanDeviceScope &) = delete;
    ZwaanDeviceScope & operator=(const ZwaanDeviceScope &) = delete;
};

// Discover the primary physical GPU device dynamically using PCI bus identity + capability ranking.
inline ggml_backend_dev_t zwaan_backend_find_primary_gpu() {
    const size_t n = ggml_backend_dev_count();
    std::vector<ZwaanBackendCandidate> cands;
    cands.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev || !zwaan_backend_is_gpu_dev(dev)) { continue; }
        cands.push_back({i, zwaan_backend_classify_dev(dev)});
    }
    const char * target_pci = zwaan_detail::active_device_pci_slot();
    zwaan_internal_policy_v1_t pol{};
    if (!target_pci) {
        pol = zwaan_effective_policy();
        target_pci = pol.device_pci_bus_id[0] ? pol.device_pci_bus_id : nullptr;
    }
    const size_t chosen = zwaan_select_primary_gpu_index(cands, target_pci);
    if (chosen == static_cast<size_t>(-1) || chosen >= n) {
        return nullptr;
    }
    return ggml_backend_dev_get(chosen);
}

// Total unique physical GPU VRAM across all registered backends (never double-counting multi-backend views).
inline size_t zwaan_backend_total_unique_vram_bytes() {
    const size_t n = ggml_backend_dev_count();
    std::vector<ZwaanBackendCandidate> cands;
    cands.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev || !zwaan_backend_is_gpu_dev(dev)) { continue; }
        cands.push_back({i, zwaan_backend_classify_dev(dev)});
    }
    size_t total = 0;
    for (const auto & c : zwaan_dedup_physical_gpus(cands)) {
        total += c.caps.total_mem;
    }
    return total;
}

inline ggml_backend_buffer_type_t zwaan_backend_host_buffer_type(ggml_backend_dev_t dev) {
    if (!dev) { return nullptr; }
    // Integrated UMA GPUs already share system RAM; pinning a separate host mirror wastes RAM.
    if (zwaan_backend_is_uma(dev)) { return nullptr; }
    return ggml_backend_dev_host_buffer_type(dev);
}
