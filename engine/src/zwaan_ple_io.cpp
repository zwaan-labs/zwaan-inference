// Zwaan PLE Portable Multi-Threaded Sorted Positional I/O Scheduler (Z6.5).
//
// Zero llama.cpp dependencies and zero mandatory liburing dependency.
// OS file-handle/read/fadvise primitives live in zwaan_ple_io_platform.cpp.

#include "zwaan_ple_io_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace zwaan::native {

namespace {

using ple_io_detail::ShardHandle;
using ple_io_detail::WorkerScratch;
using ple_io_detail::align_down_u64;
using ple_io_detail::checked_add_u64;
using ple_io_detail::checked_align_up_u64;
using ple_io_detail::drop_interior_pages;
using ple_io_detail::io_page_align;
using ple_io_detail::open_shards_uniform;
using ple_io_detail::read_exact_pos;

inline uint64_t now_us_ple_io() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline uint32_t default_io_workers() {
    const int32_t phys = platform::cpu_physical_cores();
    const int32_t want = phys > 0 ? (phys * 2) : 4;
    return static_cast<uint32_t>(std::clamp<int32_t>(want, 2, 8));
}

constexpr uint64_t kMaxDirectChunkBytes = 1ULL << 20; // 1 MiB cap per aligned staging buffer read

struct CoalescedGroup {
    uint32_t shard_index = 0;
    uint64_t p0          = 0; // page-aligned start
    uint64_t p1          = 0; // page-aligned end (exclusive)
    size_t   req_begin   = 0;
    size_t   req_end     = 0;
};

} // namespace

struct PleIoReader::Impl {
    std::vector<ShardHandle>         shards;
    PleIoBackendKind                 backend         = PleIoBackendKind::PortableFallback;
    bool                             drop_page_cache = true;
    size_t                           page_align      = 4096;

    // Persistent worker pool for zero per-token thread spawn overhead.
    std::mutex                       batch_mu; // serializes concurrent read_batch() callers (e.g. EngramIoRing + foreground gather)
    std::vector<std::thread>         workers;
    std::unique_ptr<WorkerScratch[]> scratch;
    std::mutex                       mu;
    std::condition_variable          cv_work;
    std::condition_variable          cv_done;
    bool                             stop = false;
    uint64_t                         gen  = 0;
    uint32_t                         done_workers = 0;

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
        const bool is_direct = (backend == PleIoBackendKind::PosixODirectMtSorted ||
                                backend == PleIoBackendKind::Win32OverlappedNoBuffering);
        std::string err;

        if (!is_direct && (g.req_end - g.req_begin) == 1) {
            const PleReadRequest & r = reqs[g.req_begin];
            if (!read_exact_pos(sh, r.dst, static_cast<size_t>(r.length), r.file_offset, ws, false, err)) {
                record_error(err);
                return;
            }
            drop_interior_pages(sh, backend, drop_page_cache, g.p0, g.p1);
            return;
        }

        // Coalesced multi-request same-page read OR direct unbuffered aligned read (handles straddling rows).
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
            drop_interior_pages(sh, backend, drop_page_cache, g.p0, g.p1);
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
            drop_interior_pages(sh, backend, drop_page_cache,
                                align_down_u64(r.file_offset, page_align),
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

    PleIoBackendKind chosen = PleIoBackendKind::PortableFallback;
    if (!open_shards_uniform(shards, requested_backend, use_o_direct, drop_page_cache,
                             impl->page_align, impl->shards, chosen, err_out)) {
        return false;
    }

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

    std::lock_guard<std::mutex> batch_lk(impl_->batch_mu);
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
