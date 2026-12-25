// Zwaan PLE Portable Multi-Threaded Sorted Positional I/O Backends (Z6.5).
//
// Zero llama.cpp dependencies and zero mandatory liburing dependency.
// Measured justification (SATA SSD, btrfs compress=zstd:3, kernel 7.3.9-zen):
//   - mmap_rand:                 204.94 ms p95 / 43.70 ms mean / 11,671x amp / +421 MiB bloat
//   - pread_mt8_sorted_dontneed:   1.61 ms p95 /  1.50 ms mean /   58.1x amp /    0 KB leak
//   - Beats single-ring io_uring (2.44 ms) on btrfs 16-row decode without liburing dep.
//
// Portable backends:
//   - Linux:   POSIX pread + POSIX_FADV_DONTNEED (interior pages), optional aligned O_DIRECT
//              with dynamic straddle buffer (handles Qwen4 mod-4096=576 and Gemma4 7392 B/row).
//   - macOS:   POSIX pread + F_NOCACHE.
//   - Windows: Win32 CreateFileW (UTF-8 extended path) + FILE_FLAG_OVERLAPPED per-worker event.
//   - Other:   Portable std::ifstream fallback (fail closed on short/error reads).

#include "zwaan_ple_storage.h"
#include "zwaan_platform.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#  include <cerrno>
#  include <fcntl.h>
#  include <unistd.h>
#endif

#if defined(_WIN32)
#  include <malloc.h>
#endif

namespace zwaan::native {

namespace {

inline uint64_t now_us_ple_io() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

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

inline uint32_t default_io_workers() {
    const int32_t phys = platform::cpu_physical_cores();
    const int32_t want = phys > 0 ? (phys * 2) : 4;
    return static_cast<uint32_t>(std::clamp<int32_t>(want, 2, 8));
}

constexpr uint64_t kMaxDirectChunkBytes = 1ULL << 20; // 1 MiB cap per aligned staging buffer read

struct AlignedBuf {
    uint8_t * ptr   = nullptr;
    size_t    cap   = 0;
    size_t    align = 4096;

    AlignedBuf() = default;
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf & operator=(const AlignedBuf &) = delete;

    void reset() {
        if (!ptr) { return; }
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
        ptr = nullptr;
        cap = 0;
    }

    bool ensure(size_t bytes, size_t req_align) {
        const size_t target_align = std::max<size_t>(req_align, 4096u);
        if (ptr && cap >= bytes && align == target_align) {
            return true;
        }
        reset();
        const size_t alloc_sz = std::max<size_t>(bytes, 8192u);
        void * p = nullptr;
#if defined(_WIN32)
        p = _aligned_malloc(alloc_sz, target_align);
#else
        if (posix_memalign(&p, target_align, alloc_sz) != 0) {
            p = nullptr;
        }
#endif
        if (!p) { return false; }
        ptr = static_cast<uint8_t *>(p);
        cap = alloc_sz;
        align = target_align;
        return true;
    }
};

struct CoalescedGroup {
    uint32_t shard_index = 0;
    uint64_t p0          = 0; // page-aligned start
    uint64_t p1          = 0; // page-aligned end (exclusive)
    size_t   req_begin   = 0;
    size_t   req_end     = 0;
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

    void close() {
#if defined(_WIN32)
        if (win_handle != INVALID_HANDLE_VALUE) {
            (void) CloseHandle(win_handle);
            win_handle = INVALID_HANDLE_VALUE;
        }
#else
        if (owns_fd && fd >= 0) {
            (void) ::close(fd);
        }
        fd = -1;
        owns_fd = false;
#endif
    }
};

struct WorkerScratch {
    AlignedBuf aligned;
    std::vector<uint8_t> bounce;
#if defined(_WIN32)
    HANDLE ov_event = nullptr;
    ~WorkerScratch() {
        if (ov_event) {
            (void) CloseHandle(ov_event);
            ov_event = nullptr;
        }
    }
#endif
};

} // namespace

struct PleIoReader::Impl {
    std::vector<ShardHandle> shards;
    PleIoBackendKind         backend         = PleIoBackendKind::PortableFallback;
    bool                     drop_page_cache = true;
    size_t                   page_align      = 4096;

    // Persistent worker pool for zero per-token thread spawn overhead.
    std::vector<std::thread>         workers;
    std::unique_ptr<WorkerScratch[]> scratch;
    std::mutex                 mu;
    std::condition_variable    cv_work;
    std::condition_variable    cv_done;
    bool                       stop = false;
    uint64_t                   gen  = 0;
    uint32_t                   done_workers = 0;

    // Current batch (immutable while workers execute).
    const std::vector<PleReadRequest> * cur_reqs   = nullptr;
    const std::vector<CoalescedGroup> * cur_groups = nullptr;
    const std::atomic<bool> *           cur_cancel = nullptr;
    std::atomic<size_t>                 next_group{0};
    std::atomic<bool>                   batch_err{false};
    std::atomic<bool>                   batch_cancelled{false};
    std::mutex                          err_mu;
    std::string                         first_err;

    ~Impl() { shutdown(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) { t.join(); }
        }
        workers.clear();
        scratch.reset();
        for (auto & s : shards) { s.close(); }
        shards.clear();
    }

    void record_error(const std::string & msg) {
        if (!batch_err.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(err_mu);
            first_err = msg;
        }
    }

    bool read_exact_pos(const ShardHandle & sh, void * dst, size_t len, uint64_t offset,
                        WorkerScratch & ws, bool is_o_direct, std::string & err) const {
        if (len == 0) { return true; }
        if (offset >= sh.file_size || (!is_o_direct && len > sh.file_size - offset)) {
            err = "PLE read out of shard bounds";
            return false;
        }
        const size_t valid_len = is_o_direct
            ? static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(len), sh.file_size - offset))
            : len;
#if defined(_WIN32)
        if (sh.win_handle == INVALID_HANDLE_VALUE) {
            err = "PLE Win32 handle not open";
            return false;
        }
        if (!ws.ov_event) {
            ws.ov_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!ws.ov_event) {
                err = "PLE CreateEventW failed: " + platform::last_error_string(GetLastError());
                return false;
            }
        }
        auto * out = static_cast<uint8_t *>(dst);
        size_t done = 0;
        while (done < len) {
            const uint64_t cur_off = offset + done;
            const DWORD want = (len - done) > 0x7FFFFFFFU ? 0x7FFFFFFFU : static_cast<DWORD>(len - done);
            (void) ResetEvent(ws.ov_event);
            OVERLAPPED ov{};
            ov.Offset     = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>((cur_off >> 32) & 0xFFFFFFFFULL);
            ov.hEvent     = ws.ov_event;
            DWORD got = 0;
            BOOL ok = ReadFile(sh.win_handle, out + done, want, &got, &ov);
            if (!ok) {
                const DWORD code = GetLastError();
                if (code == ERROR_IO_PENDING) {
                    if (!GetOverlappedResult(sh.win_handle, &ov, &got, TRUE)) {
                        err = "PLE GetOverlappedResult failed: " + platform::last_error_string(GetLastError());
                        return false;
                    }
                } else {
                    err = "PLE ReadFile failed: " + platform::last_error_string(code);
                    return false;
                }
            }
            if (got == 0) {
                err = "PLE unexpected EOF during Win32 overlapped read";
                return false;
            }
            done += static_cast<size_t>(got);
        }
        (void) is_o_direct;
        return true;
#else
        (void) ws;
        if (sh.fd >= 0) {
            if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
                err = "PLE offset exceeds off_t";
                return false;
            }
            auto * out = static_cast<uint8_t *>(dst);
            size_t done = 0;
            while (done < len) {
                const uint64_t cur_off = offset + done;
                if (cur_off > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
                    err = "PLE offset exceeds off_t";
                    return false;
                }
                const size_t want = std::min<size_t>(
                    len - done, static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
                const ssize_t n = ::pread(sh.fd, out + done, want, static_cast<off_t>(cur_off));
                if (n < 0) {
                    if (errno == EINTR) { continue; }
                    err = std::string("PLE pread failed: ") + std::strerror(errno);
                    return false;
                }
                if (n == 0) {
                    // O_DIRECT reads aligned past EOF return short bytes once all valid bytes arrive.
                    if (is_o_direct && done >= valid_len) {
                        break;
                    }
                    err = "PLE unexpected EOF / short pread";
                    return false;
                }
                done += static_cast<size_t>(n);
            }
            if (done < valid_len) {
                err = "PLE short pread";
                return false;
            }
            return true;
        }
        // Portable fallback via ifstream (used only when no OS handle is available).
        if (sh.path.empty()) {
            err = "PLE shard has neither handle nor path";
            return false;
        }
        std::ifstream ifs(sh.path, std::ios::binary);
        if (!ifs.is_open()) {
            err = "PLE fallback open failed for '" + sh.path + "'";
            return false;
        }
        ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!ifs.good()) {
            err = "PLE fallback seek failed";
            return false;
        }
        ifs.read(static_cast<char *>(dst), static_cast<std::streamsize>(len));
        if (static_cast<size_t>(ifs.gcount()) != len) {
            err = "PLE fallback short read";
            return false;
        }
        return true;
#endif
    }

    void drop_interior_pages(const ShardHandle & sh, uint64_t p0, uint64_t p1) const {
#if defined(__linux__)
        if (!drop_page_cache || backend != PleIoBackendKind::PosixPreadMtSortedDontNeed || sh.fd < 0) {
            return;
        }
        const uint64_t beg = std::max(p0, sh.interior_beg);
        const uint64_t end = std::min(p1, sh.interior_end);
        if (end <= beg) { return; }
        constexpr uint64_t kMaxOff = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
        if (beg <= kMaxOff && (end - beg) <= kMaxOff - beg) {
            (void) posix_fadvise(sh.fd, static_cast<off_t>(beg),
                                 static_cast<off_t>(end - beg), POSIX_FADV_DONTNEED);
        }
#else
        (void) sh; (void) p0; (void) p1;
#endif
    }

    void execute_group(const CoalescedGroup & g,
                       const std::vector<PleReadRequest> & reqs,
                       WorkerScratch & ws,
                       const std::atomic<bool> * cancel_flag) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            batch_cancelled.store(true, std::memory_order_release);
            return;
        }
        if (batch_err.load(std::memory_order_acquire)) {
            return;
        }
        const ShardHandle & sh = shards[g.shard_index];
        const bool is_direct = (backend == PleIoBackendKind::PosixODirectMtSorted);
        std::string err;

        if (!is_direct && (g.req_end - g.req_begin) == 1) {
            const PleReadRequest & r = reqs[g.req_begin];
            if (!read_exact_pos(sh, r.dst, static_cast<size_t>(r.length), r.file_offset, ws, false, err)) {
                record_error(err);
                return;
            }
            drop_interior_pages(sh, g.p0, g.p1);
            return;
        }

        // Coalesced multi-request same-page read OR O_DIRECT aligned read (handles straddling rows).
        const uint64_t span_len = g.p1 - g.p0;
        if (span_len <= kMaxDirectChunkBytes) {
            uint64_t valid_len = span_len;
            if (!is_direct && g.p0 <= sh.file_size) {
                valid_len = std::min<uint64_t>(span_len, sh.file_size - g.p0);
            }
            uint8_t * tmp = nullptr;
            if (is_direct) {
                if (!ws.aligned.ensure(static_cast<size_t>(span_len), page_align)) {
                    record_error("PLE failed to allocate O_DIRECT aligned staging buffer");
                    return;
                }
                tmp = ws.aligned.ptr;
                // Keep O_DIRECT transfer length aligned to page_align; read_exact_pos checks valid bytes vs EOF.
                if (!read_exact_pos(sh, tmp, static_cast<size_t>(span_len), g.p0, ws, true, err)) {
                    record_error(err);
                    return;
                }
            } else {
                if (ws.bounce.size() < static_cast<size_t>(valid_len)) {
                    ws.bounce.resize(static_cast<size_t>(valid_len));
                }
                tmp = ws.bounce.data();
                if (!read_exact_pos(sh, tmp, static_cast<size_t>(valid_len), g.p0, ws, false, err)) {
                    record_error(err);
                    return;
                }
            }
            for (size_t i = g.req_begin; i < g.req_end; ++i) {
                const PleReadRequest & r = reqs[i];
                const uint64_t rel = r.file_offset - g.p0;
                if (rel > span_len || r.length > span_len - rel) {
                    record_error("PLE internal coalesced slice out of bounds");
                    return;
                }
                std::memcpy(r.dst, tmp + rel, static_cast<size_t>(r.length));
            }
            drop_interior_pages(sh, g.p0, g.p1);
            return;
        }

        // Very large coalesced span (> 1 MiB): read each request individually using chunked staging.
        for (size_t i = g.req_begin; i < g.req_end; ++i) {
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
                batch_cancelled.store(true, std::memory_order_release);
                return;
            }
            const PleReadRequest & r = reqs[i];
            if (!is_direct) {
                if (!read_exact_pos(sh, r.dst, static_cast<size_t>(r.length), r.file_offset, ws, false, err)) {
                    record_error(err);
                    return;
                }
            } else {
                const uint64_t rp0 = align_down_u64(r.file_offset, page_align);
                uint64_t rp1 = 0;
                if (!checked_align_up_u64(r.file_offset + r.length, page_align, rp1)) {
                    record_error("PLE O_DIRECT align overflow");
                    return;
                }
                uint64_t cur = rp0;
                while (cur < rp1) {
                    const uint64_t chunk_p = std::min<uint64_t>(kMaxDirectChunkBytes, rp1 - cur);
                    const uint64_t valid_chunk = std::min<uint64_t>(chunk_p, sh.file_size > cur ? (sh.file_size - cur) : 0);
                    if (!ws.aligned.ensure(static_cast<size_t>(chunk_p), page_align)) {
                        record_error("PLE failed to allocate O_DIRECT chunk buffer");
                        return;
                    }
                    if (!read_exact_pos(sh, ws.aligned.ptr, static_cast<size_t>(chunk_p), cur, ws, true, err)) {
                        record_error(err);
                        return;
                    }
                    const uint64_t ov_beg = std::max(cur, r.file_offset);
                    const uint64_t ov_end = std::min(cur + valid_chunk, r.file_offset + r.length);
                    if (ov_end > ov_beg) {
                        std::memcpy(r.dst + (ov_beg - r.file_offset),
                                    ws.aligned.ptr + (ov_beg - cur),
                                    static_cast<size_t>(ov_end - ov_beg));
                    }
                    cur += chunk_p;
                }
            }
            drop_interior_pages(sh, align_down_u64(r.file_offset, page_align),
                                std::min<uint64_t>(g.p1, r.file_offset + r.length + page_align - 1));
        }
    }

    void worker_loop(size_t worker_idx) {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::vector<PleReadRequest> * reqs = nullptr;
            const std::vector<CoalescedGroup> * groups = nullptr;
            const std::atomic<bool> * cancel_flag = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&] { return stop || gen != seen_gen; });
                if (stop) { return; }
                seen_gen = gen;
                reqs = cur_reqs;
                groups = cur_groups;
                cancel_flag = cur_cancel;
            }
            const size_t n_groups = groups->size();
            for (;;) {
                const size_t gi = next_group.fetch_add(1, std::memory_order_relaxed);
                if (gi >= n_groups) { break; }
                execute_group((*groups)[gi], *reqs, scratch[worker_idx], cancel_flag);
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                ++done_workers;
                if (done_workers == workers.size()) {
                    cv_done.notify_one();
                }
            }
        }
    }
};

PleIoReader::PleIoReader() = default;

PleIoReader::~PleIoReader() {
    close();
}

void PleIoReader::close() {
    if (impl_) {
        impl_->shutdown();
        impl_.reset();
    }
    open_ = false;
    worker_count_ = 0;
    backend_ = PleIoBackendKind::PortableFallback;
}

bool PleIoReader::open(
        const std::vector<PleShardSpec> & shards,
        PleIoBackendKind                  requested_backend,
        bool                              use_o_direct,
        bool                              drop_page_cache,
        uint32_t                          io_workers,
        std::string *                     err_out) {
    close();
    if (shards.empty()) {
        if (err_out) { *err_out = "PLE I/O reader requires at least one shard"; }
        return false;
    }

    auto impl = std::make_unique<Impl>();
    impl->page_align = io_page_align();
    impl->drop_page_cache = drop_page_cache;
    impl->shards.resize(shards.size());

    PleIoBackendKind chosen = requested_backend;
    if (chosen == PleIoBackendKind::Auto) {
#if defined(__linux__)
        chosen = use_o_direct
            ? PleIoBackendKind::PosixODirectMtSorted
            : PleIoBackendKind::PosixPreadMtSortedDontNeed;
#elif defined(__APPLE__)
        chosen = PleIoBackendKind::DarwinPreadNoCache;
#elif defined(_WIN32)
        chosen = PleIoBackendKind::Win32Overlapped;
#else
        chosen = PleIoBackendKind::PortableFallback;
#endif
    }

    auto close_all_shards = [&] {
        for (auto & s : impl->shards) {
            s.close();
            s.path.clear();
            s.file_size = 0;
            s.interior_beg = 0;
            s.interior_end = 0;
        }
    };

#if defined(__linux__)
    // Enforce a strictly uniform backend across ALL shards in one reader (never mix O_DIRECT & buffered fds).
    bool retry_buffered = false;
    bool retry_portable = false;
    for (int pass = 0; pass < 3; ++pass) {
        close_all_shards();
        if (retry_portable) {
            chosen = PleIoBackendKind::PortableFallback;
        } else if (retry_buffered) {
            chosen = PleIoBackendKind::PosixPreadMtSortedDontNeed;
        }
        retry_buffered = false;
        retry_portable = false;
        const bool direct_active = (chosen == PleIoBackendKind::PosixODirectMtSorted);
        const bool portable_only = (chosen == PleIoBackendKind::PortableFallback);
        for (size_t i = 0; i < shards.size(); ++i) {
            const auto & spec = shards[i];
            auto & sh = impl->shards[i];
            sh.path = spec.path;
            sh.file_size = spec.file_size;
            uint64_t t_end = 0;
            if (spec.tensor_nbytes > 0 && checked_add_u64(spec.tensor_file_offset, spec.tensor_nbytes, t_end)) {
                uint64_t ib = 0;
                if (checked_align_up_u64(spec.tensor_file_offset, impl->page_align, ib)) {
                    sh.interior_beg = ib;
                    sh.interior_end = align_down_u64(t_end, impl->page_align);
                }
            }
            if (portable_only) {
                continue;
            }
            if (!spec.path.empty()) {
                const int flags = O_RDONLY | O_CLOEXEC;
                int fd = -1;
                if (direct_active) {
                    fd = ::open(spec.path.c_str(), flags | O_DIRECT);
                    if (fd < 0) {
                        if (requested_backend == PleIoBackendKind::PosixODirectMtSorted) {
                            close_all_shards();
                            if (err_out) {
                                *err_out = "O_DIRECT open failed for '" + spec.path + "': " + std::strerror(errno);
                            }
                            return false;
                        }
                        retry_buffered = true;
                        break;
                    }
                } else {
                    fd = ::open(spec.path.c_str(), flags);
                }
                if (fd < 0) {
                    close_all_shards();
                    if (err_out) {
                        *err_out = "failed to open PLE shard '" + spec.path + "': " + std::strerror(errno);
                    }
                    return false;
                }
                sh.fd = fd;
                sh.owns_fd = true;
            } else if (spec.borrowed_fd >= 0) {
                if (direct_active) {
                    if (requested_backend == PleIoBackendKind::PosixODirectMtSorted) {
                        close_all_shards();
                        if (err_out) { *err_out = "O_DIRECT requires shard file path"; }
                        return false;
                    }
                    retry_buffered = true;
                    break;
                }
                sh.fd = spec.borrowed_fd;
                sh.owns_fd = false;
            } else if (requested_backend == PleIoBackendKind::Auto) {
                retry_portable = true;
                break;
            } else {
                close_all_shards();
                if (err_out) { *err_out = "PLE shard missing path and fd"; }
                return false;
            }
        }
        if (!retry_buffered && !retry_portable) { break; }
    }
#elif defined(__APPLE__)
    (void) use_o_direct;
    bool need_portable = (chosen == PleIoBackendKind::PortableFallback);
    for (int pass = 0; pass < 2; ++pass) {
        close_all_shards();
        if (need_portable) { chosen = PleIoBackendKind::PortableFallback; }
        bool restart = false;
        for (size_t i = 0; i < shards.size(); ++i) {
            const auto & spec = shards[i];
            auto & sh = impl->shards[i];
            sh.path = spec.path;
            sh.file_size = spec.file_size;
            if (chosen == PleIoBackendKind::PortableFallback) { continue; }
            if (!spec.path.empty()) {
                const int fd = ::open(spec.path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) {
                    close_all_shards();
                    if (err_out) {
                        *err_out = "failed to open PLE shard '" + spec.path + "': " + std::strerror(errno);
                    }
                    return false;
                }
                if (drop_page_cache) { (void) fcntl(fd, F_NOCACHE, 1); }
                sh.fd = fd;
                sh.owns_fd = true;
                chosen = PleIoBackendKind::DarwinPreadNoCache;
            } else if (spec.borrowed_fd >= 0) {
                sh.fd = spec.borrowed_fd;
                sh.owns_fd = false;
                chosen = PleIoBackendKind::DarwinPreadNoCache;
            } else if (requested_backend == PleIoBackendKind::Auto) {
                need_portable = true;
                restart = true;
                break;
            } else {
                close_all_shards();
                if (err_out) { *err_out = "PLE shard missing path and fd"; }
                return false;
            }
        }
        if (!restart) { break; }
    }
#elif defined(_WIN32)
    (void) use_o_direct;
    bool need_portable = (chosen == PleIoBackendKind::PortableFallback);
    for (int pass = 0; pass < 2; ++pass) {
        close_all_shards();
        if (need_portable) { chosen = PleIoBackendKind::PortableFallback; }
        bool restart = false;
        for (size_t i = 0; i < shards.size(); ++i) {
            const auto & spec = shards[i];
            auto & sh = impl->shards[i];
            sh.path = spec.path;
            sh.file_size = spec.file_size;
            if (chosen == PleIoBackendKind::PortableFallback) { continue; }
            if (spec.path.empty()) {
                if (requested_backend == PleIoBackendKind::Auto) {
                    need_portable = true;
                    restart = true;
                    break;
                }
                close_all_shards();
                if (err_out) { *err_out = "Win32 OVERLAPPED requires shard file path"; }
                return false;
            }
            const std::wstring wpath = platform::to_win32_extended_path(platform::utf8_to_wide(spec.path));
            if (wpath.empty()) {
                close_all_shards();
                if (err_out) { *err_out = "invalid UTF-8 shard path for PLE reader"; }
                return false;
            }
            HANDLE h = CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
                nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                close_all_shards();
                if (err_out) {
                    *err_out = "CreateFileW failed for PLE shard '" + spec.path + "': " +
                               platform::last_error_string(GetLastError());
                }
                return false;
            }
            sh.win_handle = h;
            chosen = PleIoBackendKind::Win32Overlapped;
        }
        if (!restart) { break; }
    }
#else
    (void) use_o_direct;
    close_all_shards();
    for (size_t i = 0; i < shards.size(); ++i) {
        impl->shards[i].path = shards[i].path;
        impl->shards[i].file_size = shards[i].file_size;
    }
    chosen = PleIoBackendKind::PortableFallback;
#endif

    impl->backend = chosen;
    const uint32_t n_workers = (io_workers > 0) ? std::clamp<uint32_t>(io_workers, 1u, 32u) : default_io_workers();
    impl->scratch = std::make_unique<WorkerScratch[]>(n_workers);
    if (n_workers > 1) {
        impl->workers.reserve(n_workers);
        for (uint32_t w = 0; w < n_workers; ++w) {
            impl->workers.emplace_back([raw = impl.get(), w] { raw->worker_loop(w); });
        }
    }

    backend_ = chosen;
    worker_count_ = n_workers;
    impl_ = std::move(impl);
    open_ = true;
    return true;
}

PleReadBatchResult PleIoReader::read_batch(
        std::vector<PleReadRequest> & requests,
        const std::atomic<bool> *     cancel_flag) {
    PleReadBatchResult res{};
    if (!open_ || !impl_) {
        res.io_errors = 1;
        res.error = "PLE I/O reader is closed";
        return res;
    }
    if (requests.empty()) {
        res.ok = true;
        return res;
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        res.cancelled = true;
        res.error = "cancelled";
        return res;
    }

    const uint64_t t0 = now_us_ple_io();
    const size_t ps = impl_->page_align;

    // 1. Validate shard index, dst pointer, overflow-free offset+length, and shard file bounds.
    for (const auto & r : requests) {
        if (!r.dst && r.length > 0) {
            res.io_errors = 1;
            res.error = "PLE read request has null destination buffer";
            return res;
        }
        if (r.shard_index >= impl_->shards.size()) {
            res.io_errors = 1;
            res.error = "PLE read request shard_index out of bounds";
            return res;
        }
        uint64_t end_off = 0;
        if (!checked_add_u64(r.file_offset, r.length, end_off) ||
            end_off > impl_->shards[r.shard_index].file_size) {
            res.io_errors = 1;
            res.error = "PLE read request exceeds shard file bounds or overflows uint64_t";
            return res;
        }
    }

    // 2. Sort by (shard_index, file_offset) for NCQ/extent locality.
    std::sort(requests.begin(), requests.end(), [](const PleReadRequest & a, const PleReadRequest & b) {
        if (a.shard_index != b.shard_index) { return a.shard_index < b.shard_index; }
        return a.file_offset < b.file_offset;
    });

    // 3. Coalesce requests that share an aligned page so no 4K page is read twice.
    std::vector<CoalescedGroup> groups;
    groups.reserve(requests.size());
    uint64_t total_page_bytes = 0;
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto & r = requests[i];
        if (r.length == 0) { continue; }
        const uint64_t p0 = align_down_u64(r.file_offset, ps);
        uint64_t p1 = 0;
        if (!checked_align_up_u64(r.file_offset + r.length, ps, p1)) {
            res.io_errors = 1;
            res.error = "PLE page alignment overflow";
            return res;
        }
        if (!groups.empty() &&
            groups.back().shard_index == r.shard_index &&
            p0 < groups.back().p1) {
            groups.back().p1 = std::max(groups.back().p1, p1);
            groups.back().req_end = i + 1;
        } else {
            groups.push_back(CoalescedGroup{r.shard_index, p0, p1, i, i + 1});
        }
    }
    for (const auto & g : groups) {
        uint64_t tmp = 0;
        if (checked_add_u64(total_page_bytes, g.p1 - g.p0, tmp)) {
            total_page_bytes = tmp;
        }
    }

    // 4. Execute inline if single group or 1 worker; otherwise fan out on persistent worker pool.
    impl_->batch_err.store(false, std::memory_order_release);
    impl_->batch_cancelled.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(impl_->err_mu);
        impl_->first_err.clear();
    }

    if (groups.size() <= 1 || impl_->workers.empty()) {
        for (const auto & g : groups) {
            impl_->execute_group(g, requests, impl_->scratch[0], cancel_flag);
            if (impl_->batch_err.load(std::memory_order_acquire) ||
                impl_->batch_cancelled.load(std::memory_order_acquire)) {
                break;
            }
        }
    } else {
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            impl_->cur_reqs = &requests;
            impl_->cur_groups = &groups;
            impl_->cur_cancel = cancel_flag;
            impl_->next_group.store(0, std::memory_order_relaxed);
            impl_->done_workers = 0;
            ++impl_->gen;
        }
        impl_->cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(impl_->mu);
            impl_->cv_done.wait(lk, [&] { return impl_->done_workers == impl_->workers.size(); });
            impl_->cur_reqs = nullptr;
            impl_->cur_groups = nullptr;
            impl_->cur_cancel = nullptr;
        }
    }

    res.io_wait_us = now_us_ple_io() - t0;
    res.disk_read_bytes = total_page_bytes;
    if (impl_->batch_err.load(std::memory_order_acquire)) {
        res.io_errors = 1;
        std::lock_guard<std::mutex> lk(impl_->err_mu);
        res.error = impl_->first_err;
        return res;
    }
    if (impl_->batch_cancelled.load(std::memory_order_acquire)) {
        res.cancelled = true;
        res.error = "cancelled";
        return res;
    }
    res.ok = true;
    return res;
}

} // namespace zwaan::native
