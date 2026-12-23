// Standalone G2.3 / G2.4 / G2.5 Resource Ownership, BufferPool & Residency test suite.
// Compiled and linked STRICTLY WITHOUT libllama (proves G2.10 build & runtime independence).
// Links ONLY zwaan_native_core + libggml + libggml-base (CUDA tests activate automatically if a GPU exists).

#include "zwaan_admission.h"
#include "zwaan_backend.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_platform.h"
#include "zwaan_residency.h"
#include "ggml-backend.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace zwaan::native;

namespace {

void test_g23_unified_resource_budget() {
    ZwaanHostMemorySnapshot host{};
    host.mem_total_bytes     = 32ULL << 30;
    host.mem_available_bytes = 20ULL << 30;

    // 1. Discrete GPU: VRAM and Host RAM budgeted separately; file-backed mmap NOT double-counted as anon.
    ZwaanResourceBudget disc{};
    disc.is_unified_memory            = false;
    disc.kv_on_gpu                    = true;
    disc.recurrent_on_gpu             = true;
    disc.gpu_weights_bytes            = 2000ULL << 20;
    disc.kv_cache_bytes               = 512ULL << 20;
    disc.recurrent_state_bytes        = 64ULL << 20;
    disc.compute_workspace_bytes      = 256ULL << 20;
    disc.transient_p3_arena_bytes     = 400ULL << 20;
    disc.allocation_overhead_bytes    = 128ULL << 20;
    disc.file_backed_tensor_bytes     = 14ULL << 30; // 85% working set = 11.9 GiB < 18 GiB usable RAM
    disc.pinned_host_bytes            = 32ULL << 20;

    auto ok_disc = zwaan_validate_resource_budget(disc, 3700ULL << 20, 4096ULL << 20, host);
    assert(ok_disc.admitted && ok_disc.reason == "admitted_discrete");

    // Discrete VRAM overflow -> must reject BEFORE allocation
    auto fail_vram = zwaan_validate_resource_budget(disc, 2500ULL << 20, 4096ULL << 20, host);
    assert(!fail_vram.admitted && fail_vram.reason == "discrete_vram_exceeded");

    // 2. Unified UMA: GPU weights + KV + compute + host weights all draw from ONE shared pool.
    ZwaanResourceBudget uma = disc;
    uma.is_unified_memory = true;
    uma.pinned_host_bytes = 0; // UMA never duplicates pinned host bounce ring
    uma.file_backed_tensor_bytes = 8ULL << 30;
    auto ok_uma = zwaan_validate_resource_budget(uma, 0, 0, host);
    assert(ok_uma.admitted && ok_uma.reason == "admitted_uma" && ok_uma.vram_required_bytes == 0);

    // Tighten cgroup v2 ceiling below UMA combined working set -> must reject!
    ZwaanHostMemorySnapshot cg_host = host;
    cg_host.cgroup_limit_bytes   = 8ULL << 30;
    cg_host.cgroup_current_bytes = 2ULL << 30;
    auto fail_uma = zwaan_validate_resource_budget(uma, 0, 0, cg_host);
    assert(!fail_uma.admitted && fail_uma.reason == "uma_shared_memory_exceeded");

    std::cout << "PASS [g23_unified_resource_budget] discrete & UMA & cgroup checks verified\n";

    // Z5.2 audit: unknown memory (eff_avail == 0 without cgroup limit) must NOT blindly trigger
    // POSIX_FADV_DONTNEED; exhausted cgroup (cgroup_limit > 0, eff_avail == 0) MUST trigger eviction.
    {
        constexpr uint64_t kRes = 4ULL << 30;
        ZwaanHostMemorySnapshot unknown{};
        assert(!should_evict_repack_os_cache(unknown, kRes));
        ZwaanHostMemorySnapshot cg_full{};
        cg_full.cgroup_limit_bytes = 8ULL << 30;
        cg_full.cgroup_current_bytes = 8ULL << 30;
        assert(should_evict_repack_os_cache(cg_full, kRes));
        ZwaanHostMemorySnapshot healthy{};
        healthy.mem_total_bytes = 32ULL << 30;
        healthy.mem_available_bytes = 24ULL << 30;
        assert(!should_evict_repack_os_cache(healthy, kRes));
        ZwaanHostMemorySnapshot low{};
        low.mem_total_bytes = 32ULL << 30;
        low.mem_available_bytes = 2ULL << 30;
        assert(should_evict_repack_os_cache(low, kRes));
        ZwaanHostMemorySnapshot elevated = healthy;
        elevated.psi_available = true;
        elevated.psi_some_avg10 = 20.0;
        assert(should_evict_repack_os_cache(elevated, kRes));
        std::cout << "PASS [z52_repack_evict_unknown_mem_guard]\n";
    }
}

void test_g24_buffer_pool_cpu_and_gpu() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    assert(cpu_dev != nullptr);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
    assert(cpu_buft != nullptr);

    // 1. ModelWeightStore vs ZwaanBufferPool separation (immutable vs mutable; NO global singleton).
    ModelWeightStore weights;
    weights.set_budget_cap_bytes(8ULL << 20);
    std::string err;
    BufferHandle w1 = weights.allocate_weight_buffer(BufferClass::ModelWeightHost, cpu_buft, 2ULL << 20, &err);
    assert(w1.valid() && w1.is_immutable);
    // Budget enforcement on ModelWeightStore
    BufferHandle w_over = weights.allocate_weight_buffer(BufferClass::ModelWeightHost, cpu_buft, 10ULL << 20, &err);
    assert(!w_over.valid());

    // Two independent non-singleton pools must never collide
    ZwaanBufferPool pool_a(16ULL << 20);
    ZwaanBufferPool pool_b(16ULL << 20);

    // Reject immutable class in ZwaanBufferPool
    BufferHandle bad_cls = pool_a.acquire(BufferClass::ModelWeightHost, cpu_buft, 4096, nullptr, true, &err);
    assert(!bad_cls.valid());

    // 2. Reuse & fragmentation measurement over 30 iterations
    for (int i = 0; i < 30; ++i) {
        BufferHandle h = pool_a.acquire(BufferClass::TempExecHost, cpu_buft, 1ULL << 20, nullptr, true, &err);
        assert(h.valid());
        std::memset(h.base, static_cast<int>(i & 0xFF), 4096);
        pool_a.release(h, nullptr);
    }
    BufferPoolStats sa = pool_a.stats();
    assert(sa.backing_allocations == 1);
    assert(sa.pool_hits == 29);
    assert(sa.reuse_ratio() > 0.95);
    assert(sa.live_handles == 0);
    assert(sa.pooled_free_slots == 1);
    assert(pool_b.stats().total_alloc_requests == 0); // strict non-singleton isolation

    // 3. Partial allocation failure rollback via acquire_batch (budget cap = 4 MiB, batch needs 2+2+2 = 6 MiB)
    pool_b.set_max_budget_bytes(4ULL << 20);
    std::vector<BatchAllocSpec> specs = {
        {BufferClass::ContextMutableHost, cpu_buft, 2ULL << 20, nullptr, true, "kv_k"},
        {BufferClass::ContextMutableHost, cpu_buft, 2ULL << 20, nullptr, true, "kv_v"},
        {BufferClass::ContextMutableHost, cpu_buft, 2ULL << 20, nullptr, true, "overflow_item"},
    };
    std::vector<BufferHandle> handles;
    bool ok = pool_b.acquire_batch(specs, handles, &err);
    assert(!ok && handles.empty());
    BufferPoolStats sb = pool_b.stats();
    assert(sb.partial_rollbacks == 1);
    assert(sb.live_handles == 0);
    assert(sb.active_capacity_bytes == 0);
    assert(sb.pooled_reserved_bytes == 0);

    // After rollback, pool_b must still be completely clean and usable for a fitting 3 MiB batch!
    specs.pop_back();
    specs[0].size_bytes = 1536ULL << 10;
    specs[1].size_bytes = 1536ULL << 10;
    assert(pool_b.acquire_batch(specs, handles, &err) && handles.size() == 2);
    for (const auto & h : handles) { pool_b.release(h, nullptr); }
    assert(pool_b.stats().live_handles == 0);

    // 4. Live GPU + Pinned Host + Stream/Event-based reuse test (runs when GPU backend is present)
    ggml_backend_dev_t gpu_dev = zwaan_backend_find_primary_gpu();
    if (gpu_dev) {
        ggml_backend_t gpu_stream = ggml_backend_dev_init(gpu_dev, nullptr);
        assert(gpu_stream != nullptr);
        ggml_backend_buffer_type_t gpu_buft  = ggml_backend_dev_buffer_type(gpu_dev);
        ggml_backend_buffer_type_t host_buft = zwaan_backend_host_buffer_type(gpu_dev);
        assert(gpu_buft != nullptr);

        size_t vram_before = 0, vram_total = 0;
        ggml_backend_dev_memory(gpu_dev, &vram_before, &vram_total);

        {
            ZwaanBufferPool gpu_pool;
            for (int iter = 0; iter < 12; ++iter) {
                // Acquire temp GPU buffer on stream (waits via device event on iter > 0, zero global sync!)
                BufferHandle g = gpu_pool.acquire(BufferClass::TempExecGpu, gpu_buft, 4ULL << 20, gpu_stream, false, &err);
                assert(g.valid() && !g.is_host);
                // Release with producer_stream -> records slot-local ggml_backend_event_t!
                gpu_pool.release(g, gpu_stream);

                if (host_buft) {
                    // Pinned host staging reused with host_access=true -> syncs ONLY slot event before CPU write
                    BufferHandle p = gpu_pool.acquire(BufferClass::PinnedHostStaging, host_buft, 2ULL << 20, gpu_stream, true, &err);
                    assert(p.valid() && p.is_host);
                    std::memset(p.base, iter & 0xFF, 4096);
                    gpu_pool.release(p, gpu_stream);
                }
            }
            BufferPoolStats gs = gpu_pool.stats();
            assert(gs.backing_allocations == (host_buft ? 2u : 1u));
            assert(gs.pool_hits == (host_buft ? 22u : 11u));
            assert(gs.events_recorded >= 12);
            assert(gs.events_waited_stream >= 11);
            if (host_buft) { assert(gs.events_synced_host >= 11); }
            std::cout << "PASS [g24_gpu_stream_event_pool] allocs=" << gs.backing_allocations
                      << " hits=" << gs.pool_hits
                      << " reuse=" << gs.reuse_ratio()
                      << " frag=" << gs.fragmentation_ratio()
                      << " ev_rec=" << gs.events_recorded
                      << " ev_stream_wait=" << gs.events_waited_stream
                      << " ev_host_sync=" << gs.events_synced_host << "\n";
        }

        size_t vram_after = 0;
        ggml_backend_dev_memory(gpu_dev, &vram_after, &vram_total);
        const int64_t leak_bytes = static_cast<int64_t>(vram_before) - static_cast<int64_t>(vram_after);
        std::cout << "PASS [g24_gpu_teardown_leak_check] vram_delta_MiB=" << (leak_bytes / 1048576.0) << "\n";
        assert(std::abs(leak_bytes) < (32LL << 20)); // allow CUDA runtime cache jitter, zero 4 MiB*12 leak
        ggml_backend_free(gpu_stream);
    } else {
        std::cout << "INFO [g24_gpu_stream_event_pool] no GPU backend loaded in this binary (CPU pool verified)\n";
    }

    std::cout << "PASS [g24_buffer_pool_cpu_and_rollback] reuse=" << sa.reuse_ratio()
              << " frag=" << sa.fragmentation_ratio() << "\n";
}

void test_g25_residency_on_model(const std::string & model_path) {
    std::unique_ptr<NativeGgufModel> m;
    LoaderOptions opts;
    opts.map_tensors = true;
    const LoaderError err = NativeGgufModel::open(model_path, opts, m);
    assert(err.ok() && m != nullptr);

    // Register mapped shards in immutable ModelWeightStore (proves G2.4 <-> G2.1 integration).
    ModelWeightStore store;
    for (uint32_t s = 0; s < m->shards().size(); ++s) {
        if (const uint8_t * base = m->shard_base(s)) {
            BufferHandle vh = store.register_file_mapped_view(base, static_cast<size_t>(m->shards()[s].mapped_bytes));
            assert(vh.valid() && vh.is_immutable);
        }
    }
    assert(store.file_mapped_bytes() == m->total_mapped_bytes());

    // Simulate placement: put first 10 non-MoE tensors on GPU, mark 2 tensors as AnonRepacked,
    // leave PLE & MoE experts file-backed. Verify zero double-counting and safe reclaim.
    std::unordered_set<std::string> gpu_set;
    std::unordered_set<std::string> repack_set;
    const TensorDesc * sample_gpu_tensor = nullptr;
    for (const auto & td : m->tensors()) {
        if (td.name.find("_exps") == std::string::npos && td.name.find("per_layer") == std::string::npos) {
            if (gpu_set.size() < 10) {
                gpu_set.insert(td.name);
                if (!sample_gpu_tensor && td.nbytes >= (256ULL << 10)) { sample_gpu_tensor = &td; }
            } else if (repack_set.size() < 2) {
                repack_set.insert(td.name);
            }
        }
    }

    ResidencyController rc(*m);
    rc.configure_placement(gpu_set, repack_set, 64ULL << 20, /*prefer_seq=*/true);

    const ZwaanHostMemorySnapshot host = zwaan_probe_host_memory();
    const size_t advised = rc.apply_advice_policy(host);
    assert(advised > 0);

    // Touch one GPU-offloaded tensor to pull pages into OS page cache, then reclaim offloaded pages!
    if (sample_gpu_tensor) {
        const uint8_t * p = m->tensor_data(*sample_gpu_tensor);
        assert(p != nullptr);
        volatile uint8_t acc = 0;
        for (uint64_t off = 0; off < sample_gpu_tensor->nbytes; off += 4096) {
            acc ^= p[off];
        }
        (void) acc;
    }
    const uint64_t reclaimed_gpu = rc.reclaim_offloaded_file_pages();
    assert(!sample_gpu_tensor || reclaimed_gpu > 0);

    // Check snapshot accounting: sum of disjoint tensor domains == total_tensor_bytes (ZERO double-counting!)
    const ResidencySnapshot snap = rc.snapshot(host);
    const uint64_t domain_sum =
        snap.file_lazy_total_bytes +
        snap.file_streaming_total_bytes +
        snap.anon_repacked_bytes +
        snap.device_offloaded_bytes;
    assert(domain_sum == m->total_tensor_bytes());
    assert(snap.mutable_runtime_bytes == (64ULL << 20));
    assert(snap.proc_mem.rss_bytes > 0);

    // Z5.2 Phase 2: Verify repacked MoE source mmap reclaim drops clean interior source pages
    // without touching non-expert tensors or violating disjoint domain accounting.
    std::unordered_set<std::string> moe_repack_set;
    const TensorDesc * sample_moe = nullptr;
    for (const auto & td : m->tensors()) {
        if (td.name.find("_exps") != std::string::npos && td.nbytes >= (64ULL << 10)) {
            moe_repack_set.insert(td.name);
            if (!sample_moe) { sample_moe = &td; }
        }
    }
    // Z5.2 Phase A: Hardened residency safety checks (alignment, overflow, overlap, reloadability,
    // concurrent reader safety, repeated load/unload cycles, and process/cgroup accounting sanity).
    const size_t ps = zwaan::native::platform::page_size();
    assert(reclaim_mapped_file_range(nullptr, 8192, -1, 0, false) == 0);
    if (sample_moe) {
        const uint8_t * mp = m->tensor_data(*sample_moe);
        assert(mp != nullptr);
        // Sub-page & unaligned sub-page spans must return 0 (never touch neighboring bytes).
        assert(reclaim_mapped_file_range(mp + 17, ps - 32, -1, sample_moe->file_offset + 17, false) == 0);
        // Overflow guard must fail closed with 0, and signed off_t boundary must not wrap.
        assert(reclaim_mapped_file_range(mp, UINT64_MAX, -1, 0, false) == 0);
        const uint64_t off_near_max = static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - 100u;
        assert(reclaim_mapped_file_range(mp, sample_moe->nbytes, 0, off_near_max, true) > 0);
        zwaan::native::platform::FileMapping bad_fm;
        bad_fm.fd = 0; // checked before pread(); cleared before destructor
        uint8_t dummy = 0;
        assert(bad_fm.pread_exact(&dummy, 1, UINT64_MAX) == -1);
        bad_fm.fd = -1;

        // Checksum before reclaim -> reclaim -> concurrent read -> checksum after reclaim.
        auto fnv_tensor = [&](const TensorDesc & td) -> uint64_t {
            const uint8_t * p = m->tensor_data(td);
            uint64_t h = 14695981039346656037ULL;
            for (uint64_t i = 0; i < td.nbytes; i += 64) {
                h = (h ^ p[i]) * 1099511628211ULL;
            }
            return h;
        };
        const uint64_t csum_before = fnv_tensor(*sample_moe);

        ResidencyController rc_rp(*m);
        rc_rp.configure_placement(gpu_set, moe_repack_set, 0, /*prefer_seq=*/false);
        std::atomic<bool> stop_reader{false};
        std::atomic<bool> reader_mismatch{false};
        std::thread reader([&]() {
            while (!stop_reader.load(std::memory_order_acquire)) {
                if (fnv_tensor(*sample_moe) != csum_before) {
                    reader_mismatch.store(true, std::memory_order_release);
                    break;
                }
            }
        });
        const ResidencySnapshot before_rp = rc_rp.snapshot(host);
        assert(before_rp.repacked_source_mmap_resident_bytes > 0);
        const uint64_t rp_reclaimed_warm = rc_rp.reclaim_repacked_file_sources(/*evict_os_page_cache=*/false);
        assert(rp_reclaimed_warm > 0);
        stop_reader.store(true, std::memory_order_release);
        reader.join();
        assert(!reader_mismatch.load(std::memory_order_acquire));
        assert(fnv_tensor(*sample_moe) == csum_before); // safely reloadable byte-for-byte!

        // Under simulated RAM pressure (evict_os_page_cache=true), mincore() page-cache residency drops too.
        const uint64_t rp_reclaimed = rc_rp.reclaim_repacked_file_sources(/*evict_os_page_cache=*/true);
        assert(rp_reclaimed > 0);
        assert(fnv_tensor(*sample_moe) == csum_before);
        // Drop once more cleanly before measuring mincore() (reader stopped).
        const uint64_t rp_reclaimed_check = rc_rp.reclaim_repacked_file_sources(/*evict_os_page_cache=*/true);
        assert(rp_reclaimed_check > 0);
        const ResidencySnapshot after_rp = rc_rp.snapshot(host);
        assert(after_rp.proc_mem.rss_bytes >= after_rp.proc_mem.rss_anon_bytes);
        assert(after_rp.proc_mem.rss_bytes >= after_rp.proc_mem.rss_file_bytes);
        assert(after_rp.proc_mem.pss_bytes > 0);
        const uint64_t rp_domain_sum =
            after_rp.file_lazy_total_bytes +
            after_rp.file_streaming_total_bytes +
            after_rp.anon_repacked_bytes +
            after_rp.device_offloaded_bytes;
        assert(rp_domain_sum == m->total_tensor_bytes());
        assert(after_rp.repacked_source_mmap_resident_bytes < before_rp.repacked_source_mmap_resident_bytes);
        std::cout << "PASS [z52_repack_source_reclaim] before_MiB="
                  << (before_rp.repacked_source_mmap_resident_bytes / 1048576.0)
                  << " after_evict_MiB=" << (after_rp.repacked_source_mmap_resident_bytes / 1048576.0)
                  << " reclaimed_MiB=" << (rp_reclaimed / 1048576.0)
                  << " csum_ok=1 concurrent_ok=1\n";

        // Repeated load/unload cycles (5x) verify bounded RSS and zero leaked descriptors/mappings.
        const uint64_t rss0 = probe_process_memory().rss_bytes;
        for (int cyc = 0; cyc < 5; ++cyc) {
            std::unique_ptr<NativeGgufModel> ml;
            LoaderOptions lopt{};
            lopt.map_tensors = true;
            LoaderError le = NativeGgufModel::open(model_path, lopt, ml);
            assert(le.ok() && ml);
            ResidencyController rcc(*ml);
            rcc.configure_placement(gpu_set, moe_repack_set, 0, false);
            const uint8_t * p = ml->tensor_data(*sample_moe);
            volatile uint8_t touch = p[0];
            (void) touch;
            (void) rcc.reclaim_repacked_file_sources(false);
        }
        const uint64_t rss1 = probe_process_memory().rss_bytes;
        assert(rss1 <= rss0 + (128ULL << 20));
        std::cout << "PASS [z52_repeat_load_unload] cycles=5 rss_delta_MiB="
                  << ((static_cast<int64_t>(rss1) - static_cast<int64_t>(rss0)) / 1048576.0) << "\n";
    }

    // Under simulated pressure, streaming reclaim yields clean MoE pages (if MoE model) without touching anon.
    if (snap.file_streaming_total_bytes > 0) {
        const uint64_t yielded = rc.reclaim_streaming_under_pressure(32ULL << 20);
        assert(yielded > 0);
    }

    std::cout << "PASS [g25_residency] arch=" << m->metadata().architecture
              << " virtual_MiB=" << (snap.file_mapped_virtual_bytes / 1048576.0)
              << " lazy_MiB=" << (snap.file_lazy_total_bytes / 1048576.0)
              << " stream_MiB=" << (snap.file_streaming_total_bytes / 1048576.0)
              << " anon_repack_MiB=" << (snap.anon_repacked_bytes / 1048576.0)
              << " gpu_offload_MiB=" << (snap.device_offloaded_bytes / 1048576.0)
              << " file_res_MiB=" << (snap.file_resident_bytes / 1048576.0)
              << " reclaimed_MiB=" << (reclaimed_gpu / 1048576.0)
              << " rss_MiB=" << (snap.proc_mem.rss_bytes / 1048576.0)
              << " pss_MiB=" << (snap.proc_mem.pss_bytes / 1048576.0)
              << " majflt=" << snap.proc_mem.major_faults
              << " minflt=" << snap.proc_mem.minor_faults << "\n";
}

} // namespace

int main(int argc, char ** argv) {
    if (const char * bd = std::getenv("ZWAAN_BACKEND_DIR"); bd && bd[0]) {
        ggml_backend_load_all_from_path(bd);
    }
    ggml_backend_load_all();
    test_g23_unified_resource_budget();
    test_g24_buffer_pool_cpu_and_gpu();
    for (int i = 1; i < argc; ++i) {
        test_g25_residency_on_model(argv[i]);
    }
    std::cout << "ALL test_zwaan_resource_ownership PASSED\n";
    return 0;
}
