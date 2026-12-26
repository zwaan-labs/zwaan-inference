#pragma once
// Shared overflow-safe integer math & post-init VRAM clamping helpers (Z10B-28).
// Header-only, zero external dependencies.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace zwaan::native {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0 || b == 0) { out = 0; return true; }
    if (a > std::numeric_limits<uint64_t>::max() / b) { return false; }
    out = a * b;
    return true;
}

inline bool checked_add_size(size_t a, size_t b, size_t & out) {
    if (a > std::numeric_limits<size_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

inline bool checked_mul_size(size_t a, size_t b, size_t & out) {
    if (a == 0 || b == 0) { out = 0; return true; }
    if (a > std::numeric_limits<size_t>::max() / b) { return false; }
    out = a * b;
    return true;
}

inline bool checked_align_up(size_t v, size_t align, size_t & out) {
    if (align <= 1) { out = v; return true; }
    const size_t r = v % align;
    if (r == 0) { out = v; return true; }
    const size_t pad = align - r;
    if (v > std::numeric_limits<size_t>::max() - pad) { return false; }
    out = v + pad;
    return true;
}

inline uint64_t add_sat_u64(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
        ? std::numeric_limits<uint64_t>::max()
        : (a + b);
}

// Clamps usable post-init GPU free VRAM after subtracting explicit/dynamic reserve
// and any extra runtime workspace reservation (shared across cache/split-exec sizing).
inline uint64_t clamp_post_init_gpu_free_vram(
        uint64_t free_vram_bytes,
        uint64_t reserve_bytes,
        uint64_t extra_ws_bytes = 0) {
    const uint64_t total_deduct = add_sat_u64(reserve_bytes, extra_ws_bytes);
    return (free_vram_bytes > total_deduct) ? (free_vram_bytes - total_deduct) : 0u;
}

} // namespace zwaan::native
