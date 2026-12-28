// Zwaan PLE Portable OS File-I/O Primitives (extracted from zwaan_ple_io.cpp in Z6.5).
//
// Zero llama.cpp dependencies and zero mandatory liburing dependency.
// Implements uniform multi-shard open, aligned buffers, positioned reads, and page-cache drops:
//   - Linux:   POSIX pread + interior-page POSIX_FADV_DONTNEED; optional aligned O_DIRECT.
//   - macOS:   POSIX pread + F_NOCACHE.
//   - Windows: Win32 CreateFileW (UTF-8 extended path) + FILE_FLAG_OVERLAPPED per-worker event.
//   - Other:   Portable std::ifstream fallback (fail closed on short/error reads).

#include "zwaan_ple_io_internal.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>

#if !defined(_WIN32)
#  include <cerrno>
#  include <fcntl.h>
#  include <unistd.h>
#endif
#if defined(__linux__) && defined(ZWAAN_ENABLE_IO_URING)
#  include <sys/syscall.h>
#  include <linux/io_uring.h>
#endif

#if defined(_WIN32)
#  include <malloc.h>
#endif

namespace zwaan::native::ple_io_detail {

AlignedBuf::~AlignedBuf() {
    reset();
}

void AlignedBuf::reset() {
    if (!ptr) { return; }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
    ptr = nullptr;
    cap = 0;
}

bool AlignedBuf::ensure(size_t bytes, size_t req_align) {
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

void ShardHandle::close() {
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

#if defined(_WIN32)
WorkerScratch::~WorkerScratch() {
    if (ov_event) {
        (void) CloseHandle(ov_event);
        ov_event = nullptr;
    }
}
#endif

bool open_shards_uniform(
        const std::vector<PleShardSpec> & shards,
        PleIoBackendKind                  requested_backend,
        bool                              use_o_direct,
        bool                              drop_page_cache,
        size_t                            page_align,
        std::vector<ShardHandle> &        out_shards,
        PleIoBackendKind &                out_backend,
        std::string *                     err_out) {
    out_shards.clear();
    out_shards.resize(shards.size());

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

    auto close_all = [&] {
        for (auto & s : out_shards) {
            s.close();
            s.path.clear();
            s.file_size = 0;
            s.interior_beg = 0;
            s.interior_end = 0;
        }
    };

#if defined(__linux__)
    (void) drop_page_cache;
    // Optional compile-flagged Linux io_uring runtime probe: never requires liburing at link time;
    // if io_uring_setup is blocked (seccomp/container) or unsupported, falls back cleanly to pread.
#  if defined(ZWAAN_ENABLE_IO_URING)
    if (chosen == PleIoBackendKind::PosixIoUring) {
        struct io_uring_params params{};
        const long ufd = ::syscall(SYS_io_uring_setup, 8u, &params);
        if (ufd >= 0) {
            (void) ::close(static_cast<int>(ufd));
            // Runtime verified available; positional reads stay safely on uniform pread worker pool here.
            chosen = PleIoBackendKind::PosixIoUring;
        } else {
            chosen = PleIoBackendKind::PosixPreadMtSortedDontNeed;
        }
    }
#  else
    if (chosen == PleIoBackendKind::PosixIoUring) {
        chosen = PleIoBackendKind::PosixPreadMtSortedDontNeed;
    }
#  endif
    bool retry_buffered = false;
    bool retry_portable = false;
    for (int pass = 0; pass < 3; ++pass) {
        close_all();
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
            auto & sh = out_shards[i];
            sh.path = spec.path;
            sh.file_size = spec.file_size;
            uint64_t t_end = 0;
            if (spec.tensor_nbytes > 0 && checked_add_u64(spec.tensor_file_offset, spec.tensor_nbytes, t_end)) {
                uint64_t ib = 0;
                if (checked_align_up_u64(spec.tensor_file_offset, page_align, ib)) {
                    sh.interior_beg = ib;
                    sh.interior_end = align_down_u64(t_end, page_align);
                }
            }
            if (portable_only) { continue; }
            if (!spec.path.empty()) {
                const int flags = O_RDONLY | O_CLOEXEC;
                int fd = -1;
                if (direct_active) {
                    fd = ::open(spec.path.c_str(), flags | O_DIRECT);
                    if (fd < 0) {
                        if (requested_backend == PleIoBackendKind::PosixODirectMtSorted) {
                            close_all();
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
                    close_all();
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
                        close_all();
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
                close_all();
                if (err_out) { *err_out = "PLE shard missing path and fd"; }
                return false;
            }
        }
        if (!retry_buffered && !retry_portable) { break; }
    }
#elif defined(__APPLE__)
    (void) use_o_direct;
    (void) page_align;
    bool need_portable = (chosen == PleIoBackendKind::PortableFallback);
    for (int pass = 0; pass < 2; ++pass) {
        close_all();
        if (need_portable) { chosen = PleIoBackendKind::PortableFallback; }
        bool restart = false;
        for (size_t i = 0; i < shards.size(); ++i) {
            const auto & spec = shards[i];
            auto & sh = out_shards[i];
            sh.path = spec.path;
            sh.file_size = spec.file_size;
            if (chosen == PleIoBackendKind::PortableFallback) { continue; }
            if (!spec.path.empty()) {
                const int fd = ::open(spec.path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) {
                    close_all();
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
                close_all();
                if (err_out) { *err_out = "PLE shard missing path and fd"; }
                return false;
            }
        }
        if (!restart) { break; }
    }
#elif defined(_WIN32)
    (void) drop_page_cache;
    (void) page_align;
    bool try_unbuffered = (chosen == PleIoBackendKind::Win32OverlappedNoBuffering ||
                           (chosen == PleIoBackendKind::Auto && use_o_direct));
    bool need_portable = (chosen == PleIoBackendKind::PortableFallback);
    for (int pass = 0; pass < 3; ++pass) {
        close_all();
        if (need_portable) { chosen = PleIoBackendKind::PortableFallback; }
        bool restart = false;
        for (size_t i = 0; i < shards.size(); ++i) {
            const auto & spec = shards[i];
            auto & sh = out_shards[i];
            sh.path = spec.path;
            sh.file_size = spec.file_size;
            if (chosen == PleIoBackendKind::PortableFallback) { continue; }
            if (spec.path.empty()) {
                if (requested_backend == PleIoBackendKind::Auto) {
                    need_portable = true;
                    restart = true;
                    break;
                }
                close_all();
                if (err_out) { *err_out = "Win32 OVERLAPPED requires shard file path"; }
                return false;
            }
            const std::wstring wpath = platform::to_win32_extended_path(platform::utf8_to_wide(spec.path));
            if (wpath.empty()) {
                close_all();
                if (err_out) { *err_out = "invalid UTF-8 shard path for PLE reader"; }
                return false;
            }
            const DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED |
                                (try_unbuffered ? FILE_FLAG_NO_BUFFERING : 0u);
            HANDLE h = CreateFileW(
                wpath.c_str(), GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING, flags, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                if (try_unbuffered && requested_backend == PleIoBackendKind::Auto) {
                    try_unbuffered = false;
                    restart = true;
                    break;
                }
                close_all();
                if (err_out) {
                    *err_out = "CreateFileW failed for PLE shard '" + spec.path + "': " +
                               platform::last_error_string(GetLastError());
                }
                return false;
            }
            sh.win_handle = h;
            chosen = try_unbuffered
                ? PleIoBackendKind::Win32OverlappedNoBuffering
                : PleIoBackendKind::Win32Overlapped;
        }
        if (!restart) { break; }
    }
#else
    (void) use_o_direct;
    (void) drop_page_cache;
    (void) page_align;
    close_all();
    for (size_t i = 0; i < shards.size(); ++i) {
        out_shards[i].path = shards[i].path;
        out_shards[i].file_size = shards[i].file_size;
    }
    chosen = PleIoBackendKind::PortableFallback;
#endif

    out_backend = chosen;
    return true;
}

bool read_exact_pos(
        const ShardHandle & sh,
        void *              dst,
        size_t              len,
        uint64_t            offset,
        WorkerScratch &     ws,
        bool                is_o_direct,
        std::string &       err) {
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
    (void) valid_len;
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
                if (is_o_direct && done >= valid_len) { break; }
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

void drop_interior_pages(
        const ShardHandle & sh,
        PleIoBackendKind    backend,
        bool                drop_page_cache,
        uint64_t            p0,
        uint64_t            p1) {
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
    (void) sh; (void) backend; (void) drop_page_cache; (void) p0; (void) p1;
#endif
}

} // namespace zwaan::native::ple_io_detail
