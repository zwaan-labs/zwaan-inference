#pragma once
// Private platform I/O helpers shared between zwaan_ple_io.cpp and zwaan_ple_io_platform.cpp.
// Zero llama.cpp dependencies and zero ggml.h exposure.

#include "zwaan_ple_storage.h"
#include "zwaan_platform.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native::ple_io_detail {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

inline bool checked_align_up_u64(uint64_t v, uint64_t align, uint64_t & out) {
    if (align <= 1) { out = v; return true; }
    const uint64_t rem = v % align;
    if (rem == 0) { out = v; return true; }
    return checked_add_u64(v, align - rem, out);
}

inline uint64_t align_down_u64(uint64_t v, uint64_t align) {
    if (align <= 1) { return v; }
    return (v / align) * align;
}

inline size_t io_page_align() {
    const size_t ps = platform::page_size();
    return ps >= 4096u ? ps : 4096u;
}

struct AlignedBuf {
    uint8_t * ptr   = nullptr;
    size_t    cap   = 0;
    size_t    align = 4096;

    AlignedBuf() = default;
    ~AlignedBuf();
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf & operator=(const AlignedBuf &) = delete;

    void reset();
    bool ensure(size_t bytes, size_t req_align);
};

struct ShardHandle {
    std::string path;
    uint64_t    file_size    = 0;
    uint64_t    interior_beg = 0; // page-aligned start strictly inside tensor
    uint64_t    interior_end = 0; // page-aligned end strictly inside tensor
#if defined(_WIN32)
    HANDLE      win_handle   = INVALID_HANDLE_VALUE;
#else
    int         fd           = -1;
    bool        owns_fd      = false;
#endif

    void close();
};

struct WorkerScratch {
    AlignedBuf           aligned;
    std::vector<uint8_t> bounce;
#if defined(_WIN32)
    HANDLE               ov_event = nullptr;
    ~WorkerScratch();
#endif
};

// Opens every shard with a strictly uniform OS backend (closes & retries all shards on Auto fallback).
bool open_shards_uniform(
    const std::vector<PleShardSpec> & shards,
    PleIoBackendKind                  requested_backend,
    bool                              use_o_direct,
    bool                              drop_page_cache,
    size_t                            page_align,
    std::vector<ShardHandle> &        out_shards,
    PleIoBackendKind &                out_backend,
    std::string *                     err_out);

// Thread-safe exact positional read; fails closed on short/EOF/error reads (never silent zeros).
bool read_exact_pos(
    const ShardHandle & sh,
    void *              dst,
    size_t              len,
    uint64_t            offset,
    WorkerScratch &     ws,
    bool                is_o_direct,
    std::string &       err);

// Releases clean interior tensor pages on Linux (no-op on macOS F_NOCACHE / Win32 / O_DIRECT).
void drop_interior_pages(
    const ShardHandle & sh,
    PleIoBackendKind    backend,
    bool                drop_page_cache,
    uint64_t            p0,
    uint64_t            p1);

} // namespace zwaan::native::ple_io_detail
