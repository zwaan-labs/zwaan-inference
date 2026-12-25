// Unit, synthetic large-table, O_DIRECT straddle, concurrency, and optional real-shard parity tests
// for Z6.5 PleStorageTable / PleIoReader / compute_ple_memory_footprint.

#include "zwaan_gguf_loader.h"
#include "zwaan_moe_split_hybrid.h"
#include "zwaan_ple_storage.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #expr "\n"; \
        std::exit(1); \
    } \
} while (0)

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <unistd.h>
#endif

namespace {

using zwaan::native::LoaderOptions;
using zwaan::native::NativeGgufModel;
using zwaan::native::PleIoBackendKind;
using zwaan::native::PleResidencyPolicy;
using zwaan::native::PleShardSpec;
using zwaan::native::PleStorageTable;
using zwaan::native::PleTableConfig;
using zwaan::native::TensorDesc;
using zwaan::native::compute_ple_memory_footprint;
using zwaan::native::select_ple_residency_policy;

constexpr uint64_t kGiB = 1ULL << 30;
constexpr uint64_t kMiB = 1ULL << 20;

void fill_pattern(std::vector<uint8_t> & buf, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < buf.size(); ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        buf[i] = static_cast<uint8_t>((x * 0x2545f4914f6cdd1dULL) >> 56);
    }
}

void write_bytes_to_file(const std::string & path, const std::vector<uint8_t> & data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.is_open());
    ofs.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    CHECK(ofs.good());
}

void check_eq(const uint8_t * a, const uint8_t * b, size_t n, const char * ctx) {
    if (std::memcmp(a, b, n) != 0) {
        std::cerr << "FAIL byte mismatch in " << ctx << "\n";
        std::exit(1);
    }
}

void test_residency_policy() {
    // 1. RAM-rich 64 GiB workstation -> RamResident
    ZwaanHostMemorySnapshot rich{};
    rich.mem_total_bytes = 64 * kGiB;
    rich.mem_available_bytes = 56 * kGiB;
    auto dec_rich = select_ple_residency_policy(rich, 11 * kGiB, 0, 17 * kGiB);
    CHECK(dec_rich.policy == PleResidencyPolicy::RamResident);
    CHECK(dec_rich.cache_budget_bytes == 0);

    // 2. 31 GiB laptop with Qwen4-35B-A3B footprint -> StorageBackedBoundedCache
    ZwaanHostMemorySnapshot laptop{};
    laptop.mem_total_bytes = 31 * kGiB;
    laptop.mem_available_bytes = 25 * kGiB;
    auto dec_lap = select_ple_residency_policy(laptop, 10987 * kMiB, 0, 17280 * kMiB);
    CHECK(dec_lap.policy == PleResidencyPolicy::StorageBackedBoundedCache);
    CHECK(dec_lap.cache_budget_bytes >= 64 * kMiB);
    CHECK(dec_lap.cache_budget_bytes <= 512 * kMiB);

    // 3. compute_ple_memory_footprint lowers Qwen4 RAM demand from ~28 GiB to ~17.5 GiB (non-GPU host).
    auto fp = compute_ple_memory_footprint(laptop, 10987 * kMiB, 0, 17280 * kMiB);
    CHECK(fp.effective_ram_required_bytes < fp.ram_required_resident_bytes);
    CHECK(fp.effective_ram_required_bytes <= 17280 * kMiB + 512 * kMiB);

    // 4. Unknown RAM fails safe to StorageBackedBoundedCache with 0 cache (uncached read-through).
    ZwaanHostMemorySnapshot unk{};
    auto dec_unk = select_ple_residency_policy(unk, 10 * kGiB, 0, 0);
    CHECK(dec_unk.policy == PleResidencyPolicy::StorageBackedBoundedCache);
    CHECK(dec_unk.cache_budget_bytes == 0);

    // 4b. Monotonic spare_ram curve: spare == 0 -> 0; 0 < spare < 64 MiB -> spare/2; >= 64 MiB -> [64, 512] MiB.
    auto budget_for_spare = [](uint64_t spare_bytes) -> uint64_t {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 32 * kGiB;
        const uint64_t os_res = static_cast<uint64_t>(s.dynamic_os_reserve_bytes());
        s.mem_available_bytes = os_res + spare_bytes;
        return select_ple_residency_policy(s, 11 * kGiB, 0, 0).cache_budget_bytes;
    };
    const uint64_t b0 = budget_for_spare(0);
    const uint64_t b16 = budget_for_spare(16 * kMiB);
    const uint64_t b63 = budget_for_spare(63 * kMiB);
    const uint64_t b64 = budget_for_spare(64 * kMiB);
    const uint64_t b4g = budget_for_spare(4 * kGiB);
    CHECK(b0 == 0);
    CHECK(b16 == 8 * kMiB);
    CHECK(b63 == (63 * kMiB) / 2);
    CHECK(b64 == 64 * kMiB);
    CHECK(b4g >= 64 * kMiB && b4g <= 512 * kMiB);
    CHECK(b0 <= b16 && b16 <= b63 && b63 <= b64 && b64 <= b4g);

    // 5. Tight cgroup overrides large host RAM.
    ZwaanHostMemorySnapshot cg{};
    cg.mem_total_bytes = 64 * kGiB;
    cg.mem_available_bytes = 56 * kGiB;
    cg.cgroup_limit_bytes = 2 * kGiB;
    cg.cgroup_current_bytes = 1536 * kMiB;
    auto dec_cg = select_ple_residency_policy(cg, 1848 * kMiB, 0, 0);
    CHECK(dec_cg.policy == PleResidencyPolicy::StorageBackedBoundedCache);
    CHECK(dec_cg.cache_budget_bytes <= 512 * kMiB);

    // 6. Elevated PSI forces StorageBackedBoundedCache even when RAM looks large.
    ZwaanHostMemorySnapshot press = rich;
    press.psi_available = true;
    press.psi_some_avg10 = 20.0;
    auto dec_p = select_ple_residency_policy(press, 11 * kGiB, 0, 17 * kGiB);
    CHECK(dec_p.policy == PleResidencyPolicy::StorageBackedBoundedCache);

    // 7. Explicit override honored.
    auto dec_exp = select_ple_residency_policy(rich, 11 * kGiB, 0, 17 * kGiB, 32 * kMiB);
    CHECK(dec_exp.policy == PleResidencyPolicy::StorageBackedBoundedCache);
    CHECK(dec_exp.cache_budget_bytes == 32 * kMiB);
    std::cout << "[PASS] test_residency_policy\n";
}

void test_unaligned_dedup_and_clock(const std::filesystem::path & tmp_dir) {
    // Matches Qwen4 exact misalignment: abs_off mod 4096 = 576, mod 72 = 64, row_bytes = 72.
    constexpr uint64_t kOff = 576;
    constexpr uint64_t kRowBytes = 72;
    constexpr uint64_t kRows = 4096;
    constexpr uint64_t kTableBytes = kRows * kRowBytes;
    const std::string path = (tmp_dir / "ple_qwen4_syn.bin").string();
    std::vector<uint8_t> file_data(kOff + kTableBytes + 13, 0xAA);
    std::vector<uint8_t> table_data(kTableBytes);
    fill_pattern(table_data, 12345);
    std::memcpy(file_data.data() + kOff, table_data.data(), kTableBytes);
    write_bytes_to_file(path, file_data);

    PleShardSpec sh{};
    sh.path = path;
    sh.file_size = file_data.size();

    ZwaanHostMemorySnapshot hm{};
    hm.mem_total_bytes = 31 * kGiB;
    hm.mem_available_bytes = 12 * kGiB;

    PleTableConfig cfg{};
    cfg.cache_budget_bytes = 16 * 1024; // ~170 rows incl. index -> triggers evictions
    cfg.io_workers = 4;

    PleStorageTable tbl;
    std::string err;
    CHECK(tbl.open_raw(sh, kOff, kTableBytes, kRows, kRowBytes, hm, cfg, &err));
    const auto init_st = tbl.stats();
    CHECK(init_st.cache_capacity_rows > 32);
    CHECK(init_st.total_cache_bytes() <= cfg.cache_budget_bytes);

    // Same-4K-page coalescing + duplicate row dedup check.
    const std::vector<uint64_t> q_dup = {1, 2, 1, 2, 3, 1};
    std::vector<uint8_t> out(q_dup.size() * kRowBytes, 0xCC);
    CHECK(tbl.gather_batch(q_dup.data(), q_dup.size(), out.data(), out.size(), true, &err));
    for (size_t i = 0; i < q_dup.size(); ++i) {
        check_eq(out.data() + i * kRowBytes, table_data.data() + q_dup[i] * kRowBytes, kRowBytes, "dedup_same_page");
    }
    auto st1 = tbl.stats();
    CHECK(st1.unique_misses == 3);
    CHECK(st1.misses == 6);
    CHECK(st1.hits == 0);
    CHECK(st1.disk_read_bytes == 4096); // all 3 rows share page 0!
    CHECK(st1.prefill_batches == 1);

    // Immediate-admit verification: second read of rows 1,2,3 MUST hit immediately (NO 2-hit penalty!).
    CHECK(tbl.gather_batch(q_dup.data(), q_dup.size(), out.data(), out.size(), false, &err));
    auto st2 = tbl.stats();
    CHECK(st2.hits == 6);
    CHECK(st2.misses == 6);
    CHECK(st2.disk_read_bytes == 4096);

    // Page-straddling row (row 48: 576 + 48*72 = 4032..4104 crosses 4096!)
    // plus heavy multi-batch CLOCK eviction / backward-shift deletion stress (zero tombstone corruption).
    std::vector<uint8_t> bout(16 * kRowBytes, 0);
    std::vector<uint64_t> batch(16, 0);
    for (uint64_t step = 0; step < 80; ++step) {
        for (size_t j = 0; j < 16; ++j) {
            const uint64_t idx = step * 16 + j;
            batch[j] = (idx == 0) ? 48 : (idx == 1 ? 49 : ((idx * 131 + 17) % kRows));
        }
        CHECK(tbl.gather_batch(batch.data(), batch.size(), bout.data(), bout.size(), false, &err));
        for (size_t j = 0; j < 16; ++j) {
            check_eq(bout.data() + j * kRowBytes, table_data.data() + batch[j] * kRowBytes, kRowBytes, "clock_stress");
        }
    }
    // Re-read straddling row 48 and early rows across evicted index.
    std::vector<uint64_t> reread = {48, 1, 2, 48, 100, 4095};
    std::vector<uint8_t> rout(reread.size() * kRowBytes, 0);
    CHECK(tbl.gather_batch(reread.data(), reread.size(), rout.data(), rout.size(), false, &err));
    for (size_t i = 0; i < reread.size(); ++i) {
        check_eq(rout.data() + i * kRowBytes, table_data.data() + reread[i] * kRowBytes, kRowBytes, "reread_post_evict");
    }
    auto st3 = tbl.stats();
    CHECK(st3.evictions > 500);
    CHECK(st3.io_errors == 0);
    CHECK(st3.total_cache_bytes() <= cfg.cache_budget_bytes);
    tbl.close();

    // Direct uncached read-through (tiny budget < 1 row + index).
    PleTableConfig uncached_cfg{};
    uncached_cfg.cache_budget_bytes = 32;
    CHECK(tbl.open_raw(sh, kOff, kTableBytes, kRows, kRowBytes, hm, uncached_cfg, &err));
    CHECK(tbl.stats().cache_capacity_rows == 0);
    CHECK(tbl.gather_batch(reread.data(), reread.size(), rout.data(), rout.size(), false, &err));
    for (size_t i = 0; i < reread.size(); ++i) {
        check_eq(rout.data() + i * kRowBytes, table_data.data() + reread[i] * kRowBytes, kRowBytes, "uncached_readthrough");
    }
    std::cout << "[PASS] test_unaligned_dedup_and_clock\n";
}

void test_gemma4_large_row_and_odirect(const std::filesystem::path & tmp_dir) {
    // Matches Gemma-4-E4B exact shape: row_bytes = 7392 (Q5_K), abs_off mod 4096 = 2880 (3-page straddle!).
    constexpr uint64_t kOff = 2880;
    constexpr uint64_t kRowBytes = 7392;
    constexpr uint64_t kRows = 64;
    constexpr uint64_t kTableBytes = kRows * kRowBytes;
    const std::string path = (tmp_dir / "ple_gemma4_syn.bin").string();
    std::vector<uint8_t> file_data(kOff + kTableBytes + 17, 0x55);
    std::vector<uint8_t> table_data(kTableBytes);
    fill_pattern(table_data, 98765);
    std::memcpy(file_data.data() + kOff, table_data.data(), kTableBytes);
    write_bytes_to_file(path, file_data);

    PleShardSpec sh{};
    sh.path = path;
    sh.file_size = file_data.size();
    ZwaanHostMemorySnapshot hm{};
    hm.mem_total_bytes = 31 * kGiB;
    hm.mem_available_bytes = 12 * kGiB;

    const std::vector<uint64_t> q = {0, 1, 17, 63, 17};
    std::vector<uint8_t> out(q.size() * kRowBytes, 0xEE);

    PleTableConfig cfg{};
    cfg.cache_budget_bytes = 128 * 1024;
    cfg.io_workers = 4;
    PleStorageTable tbl;
    std::string err;
    CHECK(tbl.open_raw(sh, kOff, kTableBytes, kRows, kRowBytes, hm, cfg, &err));
    CHECK(tbl.gather_batch(q.data(), q.size(), out.data(), out.size(), false, &err));
    for (size_t i = 0; i < q.size(); ++i) {
        check_eq(out.data() + i * kRowBytes, table_data.data() + q[i] * kRowBytes, kRowBytes, "gemma4_pread");
    }
    tbl.close();

#if defined(__linux__)
    PleTableConfig dcfg{};
    dcfg.cache_budget_bytes = 128 * 1024;
    dcfg.io_workers = 4;
    dcfg.io_backend = PleIoBackendKind::PosixODirectMtSorted;
    dcfg.use_o_direct = true;
    PleStorageTable dtbl;
    if (!dtbl.open_raw(sh, kOff, kTableBytes, kRows, kRowBytes, hm, dcfg, &err)) {
        std::cout << "[SKIP] O_DIRECT unsupported on temp fs: " << err << "\n";
    } else {
        std::fill(out.begin(), out.end(), 0xDD);
        CHECK(dtbl.gather_batch(q.data(), q.size(), out.data(), out.size(), false, &err));
        for (size_t i = 0; i < q.size(); ++i) {
            check_eq(out.data() + i * kRowBytes, table_data.data() + q[i] * kRowBytes, kRowBytes, "gemma4_odirect");
        }
        dtbl.close();
        std::cout << "[PASS] test_gemma4_large_row_and_odirect (O_DIRECT verified)\n";
        return;
    }
#endif
    std::cout << "[PASS] test_gemma4_large_row_and_odirect (pread verified)\n";
}

void test_bounds_and_fail_closed(const std::filesystem::path & tmp_dir) {
    const std::string path = (tmp_dir / "ple_bounds.bin").string();
    std::vector<uint8_t> data(8192, 0x33);
    write_bytes_to_file(path, data);

    PleShardSpec sh{};
    sh.path = path;
    sh.file_size = data.size();
    ZwaanHostMemorySnapshot hm{};
    hm.mem_total_bytes = 31 * kGiB;
    hm.mem_available_bytes = 12 * kGiB;
    PleTableConfig cfg{};
    cfg.cache_budget_bytes = 4096;

    PleStorageTable tbl;
    std::string err;
    // Overflow & bounds checks on open_raw
    CHECK(!tbl.open_raw(sh, UINT64_MAX - 10, 72, 1, 72, hm, cfg, &err));
    CHECK(!tbl.open_raw(sh, 0, UINT64_MAX, UINT64_MAX / 2, 72, hm, cfg, &err));
    CHECK(!tbl.open_raw(sh, 8190, 72, 1, 72, hm, cfg, &err));
    CHECK(!tbl.open_raw(sh, 0, 144, 2, 71, hm, cfg, &err));

    CHECK(tbl.open_raw(sh, 576, 720, 10, 72, hm, cfg, &err));
    uint8_t sentinel[72];
    std::memset(sentinel, 0xA5, sizeof(sentinel));
    uint8_t out[72];
    std::memcpy(out, sentinel, sizeof(out));

    // OOB row_id and negative row_id must fail closed without zeroing dst.
    const uint64_t bad_u64 = 10;
    CHECK(!tbl.gather_batch(&bad_u64, 1, out, sizeof(out), false, &err));
    check_eq(out, sentinel, sizeof(out), "oob_no_zero");
    const int32_t bad_i32 = -1;
    CHECK(!tbl.gather_batch_i32(&bad_i32, 1, out, sizeof(out), false, &err));
    check_eq(out, sentinel, sizeof(out), "neg_no_zero");
    // Too-small output buffer rejected.
    const uint64_t good = 0;
    CHECK(!tbl.gather_batch(&good, 1, out, 10, false, &err));
    CHECK(tbl.stats().io_errors >= 2);

    // Truncate underlying shard file -> short read MUST fail closed (never silent zeros!).
    tbl.clear_cache();
#if !defined(_WIN32)
    CHECK(::truncate(path.c_str(), 600) == 0);
    std::memcpy(out, sentinel, sizeof(out));
    const uint64_t row_eof = 5; // offset = 576 + 360 = 936 > 600
    CHECK(!tbl.gather_batch(&row_eof, 1, out, sizeof(out), false, &err));
    check_eq(out, sentinel, sizeof(out), "short_read_no_zero");
#endif
    tbl.close();
    std::cout << "[PASS] test_bounds_and_fail_closed\n";
}

void test_synthetic_sparse_huge_offset(const std::filesystem::path & tmp_dir) {
#if !defined(_WIN32)
    constexpr uint64_t kOff = (4ULL << 30) + 576; // > 4 GiB offset!
    constexpr uint64_t kRowBytes = 72;
    constexpr uint64_t kRows = 64;
    const uint64_t file_sz = kOff + kRows * kRowBytes;
    const std::string path = (tmp_dir / "ple_sparse_5gb.bin").string();
    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
    CHECK(fd >= 0);
    CHECK(::ftruncate(fd, static_cast<off_t>(file_sz)) == 0);
    std::vector<uint8_t> table_data(kRows * kRowBytes);
    fill_pattern(table_data, 555777);
    const ssize_t wr = ::pwrite(fd, table_data.data(), table_data.size(), static_cast<off_t>(kOff));
    CHECK(wr == static_cast<ssize_t>(table_data.size()));
    ::close(fd);

    PleShardSpec sh{};
    sh.path = path;
    sh.file_size = file_sz;
    ZwaanHostMemorySnapshot hm{};
    hm.mem_total_bytes = 31 * kGiB;
    hm.mem_available_bytes = 12 * kGiB;
    PleTableConfig cfg{};
    cfg.cache_budget_bytes = 8192;
    PleStorageTable tbl;
    std::string err;
    CHECK(tbl.open_raw(sh, kOff, kRows * kRowBytes, kRows, kRowBytes, hm, cfg, &err));
    const std::vector<uint64_t> q = {0, 48, 63};
    std::vector<uint8_t> out(q.size() * kRowBytes, 0);
    CHECK(tbl.gather_batch(q.data(), q.size(), out.data(), out.size(), false, &err));
    for (size_t i = 0; i < q.size(); ++i) {
        check_eq(out.data() + i * kRowBytes, table_data.data() + q[i] * kRowBytes, kRowBytes, "sparse_gt4g");
    }
    tbl.close();
    std::filesystem::remove(path);
    std::cout << "[PASS] test_synthetic_sparse_huge_offset (>4 GiB)\n";
#else
    (void) tmp_dir;
    std::cout << "[SKIP] test_synthetic_sparse_huge_offset on Win32\n";
#endif
}

void test_async_prefetch_and_threads(const std::filesystem::path & tmp_dir) {
    constexpr uint64_t kOff = 576;
    constexpr uint64_t kRowBytes = 72;
    constexpr uint64_t kRows = 256;
    const std::string path = (tmp_dir / "ple_async.bin").string();
    std::vector<uint8_t> file_data(kOff + kRows * kRowBytes, 0);
    std::vector<uint8_t> table_data(kRows * kRowBytes);
    fill_pattern(table_data, 246810);
    std::memcpy(file_data.data() + kOff, table_data.data(), table_data.size());
    write_bytes_to_file(path, file_data);

    PleShardSpec sh{};
    sh.path = path;
    sh.file_size = file_data.size();
    ZwaanHostMemorySnapshot hm{};
    hm.mem_total_bytes = 31 * kGiB;
    hm.mem_available_bytes = 12 * kGiB;
    PleTableConfig cfg{};
    cfg.cache_budget_bytes = 16384;
    cfg.io_workers = 4;

    PleStorageTable tbl;
    std::string err;
    CHECK(tbl.open_raw(sh, kOff, table_data.size(), kRows, kRowBytes, hm, cfg, &err));

    // wait_and_gather without active prefetch fails closed.
    std::vector<uint8_t> out(16 * kRowBytes, 0);
    CHECK(!tbl.wait_and_gather(out.data(), out.size(), &err));

    std::atomic<bool> stop_poller{false};
    std::thread stats_poller([&] {
        while (!stop_poller.load(std::memory_order_acquire)) {
            const auto st = tbl.stats();
            CHECK(st.io_errors == 0);
        }
    });

    for (uint64_t step = 0; step < 32; ++step) {
        std::vector<uint64_t> rows(16);
        for (size_t h = 0; h < 16; ++h) {
            rows[h] = (step * 17 + h * 13) % kRows;
        }
        CHECK(tbl.prefetch_async(rows.data(), rows.size(), &err));
        CHECK(tbl.has_pending_prefetch());
        // Double prefetch while active must fail closed.
        CHECK(!tbl.prefetch_async(rows.data(), rows.size(), &err));
        CHECK(tbl.wait_and_gather(out.data(), out.size(), &err));
        CHECK(!tbl.has_pending_prefetch());
        for (size_t h = 0; h < 16; ++h) {
            check_eq(out.data() + h * kRowBytes, table_data.data() + rows[h] * kRowBytes, kRowBytes, "async_prefetch");
        }
    }

    // Cancellation path fails closed cleanly.
    tbl.cancel();
    const std::vector<uint64_t> cold = {200, 201, 202};
    tbl.clear_cache();
    CHECK(!tbl.gather_batch(cold.data(), cold.size(), out.data(), out.size(), false, &err));
    tbl.reset_cancel();

    stop_poller.store(true, std::memory_order_release);
    stats_poller.join();
    tbl.close();
    std::cout << "[PASS] test_async_prefetch_and_threads\n";
}

void test_effective_policy_multishard_and_hybrid_caps(const std::filesystem::path & tmp_dir) {
    // 1. Effective policy & backend telemetry honesty when RAM-rich.
    const std::string p0 = (tmp_dir / "ple_honest.bin").string();
    std::vector<uint8_t> raw(4096, 0x7A);
    write_bytes_to_file(p0, raw);

    ZwaanHostMemorySnapshot rich{};
    rich.mem_total_bytes = 64 * kGiB;
    rich.mem_available_bytes = 56 * kGiB;

    PleShardSpec sh{};
    sh.path = p0;
    sh.file_size = raw.size();
    sh.mapped_ptr = raw.data();

    PleStorageTable t_nommap;
    PleTableConfig cfg_nommap{};
    cfg_nommap.allow_mmap_ram_resident = false;
    std::string err;
    CHECK(t_nommap.open_raw(sh, 0, 144, 2, 72, rich, cfg_nommap, &err));
    CHECK(t_nommap.decision().policy == PleResidencyPolicy::StorageBackedBoundedCache);
    CHECK(t_nommap.stats().policy == PleResidencyPolicy::StorageBackedBoundedCache);
    CHECK(t_nommap.stats().io_backend != PleIoBackendKind::MmapDirect);
    t_nommap.close();

    PleStorageTable t_mmap;
    PleTableConfig cfg_mmap{};
    cfg_mmap.allow_mmap_ram_resident = true;
    CHECK(t_mmap.open_raw(sh, 0, 144, 2, 72, rich, cfg_mmap, &err));
    CHECK(t_mmap.decision().policy == PleResidencyPolicy::RamResident);
    CHECK(t_mmap.stats().io_backend == PleIoBackendKind::MmapDirect);
    uint8_t out_row[72]{};
    const uint64_t r0 = 1;
    CHECK(t_mmap.gather_batch(&r0, 1, out_row, sizeof(out_row), false, &err));
    CHECK(t_mmap.stats().disk_read_bytes == 0);
    check_eq(out_row, raw.data() + 72, 72, "mmap_direct");
    t_mmap.close();

    // 2. Multi-shard PleIoReader enforces uniform backend (never mixes O_DIRECT shard 0 + fallback shard 1).
    PleShardSpec s0{};
    s0.path = p0;
    s0.file_size = raw.size();
    PleShardSpec s1{};
    s1.path = "";
    s1.borrowed_fd = -1;
    s1.file_size = raw.size();
    zwaan::native::PleIoReader reader;
    CHECK(reader.open({s0, s1}, PleIoBackendKind::Auto, true, true, 2, &err));
    CHECK(reader.backend_kind() == PleIoBackendKind::PortableFallback);
    reader.close();
    CHECK(!reader.open({s0, s1}, PleIoBackendKind::PosixODirectMtSorted, true, true, 2, &err));

    // 3. MoESplitHybridExecutor capability validator (split HC vs fused hc_*_down_inj vs missing tensor)
    // and fail-closed run_token() when uninitialized.
    zwaan::native::ModelArchDesc arch{};
    arch.kind = zwaan::native::ArchKind::Qwen4Exp;
    arch.n_layers = 2;
    arch.n_embd = 64;
    arch.moe.enabled = true;
    arch.moe.n_expert_used = 8;
    arch.hybrid.enabled = true;
    arch.hybrid.is_recurrent_layer = {1, 0};
    arch.hc.enabled = true;
    arch.hc.count = 4;
    arch.indexer.enabled = true;
    arch.ple_ngram.enabled = true;
    arch.ple_ngram.n_heads = 16;
    arch.ple_ngram.head_dim = 128;
    arch.ple_ngram.is_ple_layer = {0, 1};

    ggml_tensor dummy{};
    std::vector<zwaan::native::LayerWeights> layers(2);
    for (auto & lw : layers) {
        lw.ffn_gate_inp = &dummy;
        lw.ffn_gate_up_exps = &dummy;
        lw.ffn_down_exps = &dummy;
        lw.hc_attn_norm = &dummy;
        lw.hc_attn_up = &dummy;
        lw.hc_attn_down = &dummy;
        lw.hc_attn_inject = &dummy;
        lw.hc_ffn_norm = &dummy;
        lw.hc_ffn_up = &dummy;
        lw.hc_ffn_down = &dummy;
        lw.hc_ffn_inject = &dummy;
    }
    layers[1].indexer_q_proj = &dummy;
    layers[1].ple_key = &dummy;
    layers[1].ple_value = &dummy;
    layers[1].ple_norm_key = &dummy;
    layers[1].ple_norm_query = &dummy;
    layers[1].ple_norm_conv = &dummy;
    layers[1].ple_conv1d = &dummy;

    TensorDesc ple_td{};
    ple_td.ne = {128, 160003584, 1, 1};
    ple_td.nbytes = 160003584ULL * 72ULL;

    auto p_split = zwaan::native::validate_hybrid_split_plan_caps(arch, layers, true, true, false, true, &ple_td, &err);
    CHECK(p_split.supported);
    CHECK(p_split.n_recurrent_layers == 1 && p_split.n_qsa_layers == 1 && p_split.ple_layer_idx == 1);
    CHECK(p_split.ple_compact_bytes == 16ULL * 72ULL);

    // Fused hc_*_down_inj must also be accepted.
    layers[0].hc_attn_down = nullptr;
    layers[0].hc_attn_inject = nullptr;
    layers[0].hc_attn_down_inj = &dummy;
    layers[1].hc_ffn_down = nullptr;
    layers[1].hc_ffn_inject = nullptr;
    layers[1].hc_ffn_down_inj = &dummy;
    auto p_fused = zwaan::native::validate_hybrid_split_plan_caps(arch, layers, true, true, false, true, &ple_td, &err);
    CHECK(p_fused.supported);

    // Missing HC projection must fail closed.
    layers[0].hc_attn_down_inj = nullptr;
    auto p_bad = zwaan::native::validate_hybrid_split_plan_caps(arch, layers, true, true, false, true, &ple_td, &err);
    CHECK(!p_bad.supported);

    zwaan::native::MoESplitHybridExecutor hexec;
    zwaan::native::HybridSplitStepInput hin{};
    auto hres = hexec.run_token(hin);
    CHECK(!hres.ok && hres.fallback_monolithic);
    std::cout << "[PASS] test_effective_policy_multishard_and_hybrid_caps\n";
}

void test_real_model_parity(const std::string & model_path, const char * label, bool use_odirect) {
    LoaderOptions lopts{};
    lopts.map_tensors = false; // Zero mmap RSS bloat!
    std::unique_ptr<NativeGgufModel> gguf;
    auto lerr = NativeGgufModel::open(model_path, lopts, gguf);
    if (!lerr.ok()) {
        std::cerr << "FAIL opening " << label << ": " << lerr.message << "\n";
        std::exit(1);
    }
    const TensorDesc * td = gguf->find_tensor("per_layer_token_embd.weight");
    CHECK(td != nullptr);
    const uint64_t n_rows = static_cast<uint64_t>(td->ne[1]);
    const uint64_t row_bytes = td->nbytes / n_rows;

    ZwaanHostMemorySnapshot hm{};
    hm.mem_total_bytes = 31 * kGiB;
    hm.mem_available_bytes = 12 * kGiB;
    PleTableConfig cfg{};
    cfg.cache_budget_bytes = 64 * kMiB;
    cfg.io_workers = 8;
    cfg.use_o_direct = use_odirect;
    cfg.io_backend = use_odirect ? PleIoBackendKind::PosixODirectMtSorted : PleIoBackendKind::Auto;

    PleStorageTable tbl;
    std::string err;
    if (!tbl.open(*gguf, *td, hm, cfg, &err)) {
        std::cerr << "FAIL opening PLE table for " << label << ": " << err << "\n";
        std::exit(1);
    }

    // Verify 32 deterministic rows spanning start, middle, page-straddles, and end of table.
    std::vector<uint64_t> rows;
    rows.push_back(0);
    rows.push_back(1);
    rows.push_back(n_rows - 1);
    for (uint64_t i = 0; i < 29; ++i) {
        rows.push_back(((i + 1) * 5517269ULL) % n_rows);
    }
    std::vector<uint8_t> ple_out(rows.size() * static_cast<size_t>(row_bytes), 0xCC);
    if (!tbl.gather_batch(rows.data(), rows.size(), ple_out.data(), ple_out.size(), false, &err)) {
        std::cerr << "FAIL gather_batch " << label << ": " << err << "\n";
        std::exit(1);
    }

    std::vector<uint8_t> ref_row(static_cast<size_t>(row_bytes), 0x55);
    for (size_t i = 0; i < rows.size(); ++i) {
        auto rerr = gguf->read_tensor_slice(*td, rows[i] * row_bytes, row_bytes, ref_row.data());
        CHECK(rerr.ok());
        check_eq(ple_out.data() + i * static_cast<size_t>(row_bytes), ref_row.data(),
                 static_cast<size_t>(row_bytes), label);
    }
    const auto st = tbl.stats();
    std::cout << "[PASS] " << label << " parity: 0 mismatches across " << rows.size()
              << " rows (row_bytes=" << row_bytes << ", n_rows=" << n_rows
              << ", shard=" << td->shard_index << ", off=" << td->file_offset
              << ", backend=" << zwaan::native::ple_io_backend_name(st.io_backend)
              << ", read_amp=" << st.read_amp() << "x, io_wait_us=" << st.io_wait_us << ")\n";
    tbl.close();
}

} // namespace

int main(int argc, char ** argv) {
    bool run_real_qwen4 = false;
    bool run_real_gemma4 = false;
    bool use_odirect = false;
    std::string qwen4_path;
    std::string gemma4_path;
    std::string tmp_override;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--qwen4-parity" && i + 1 < argc) {
            run_real_qwen4 = true;
            qwen4_path = argv[++i];
        } else if (a == "--gemma4-parity" && i + 1 < argc) {
            run_real_gemma4 = true;
            gemma4_path = argv[++i];
        } else if (a == "--tmp-dir" && i + 1 < argc) {
            tmp_override = argv[++i];
        } else if (a == "--odirect") {
            use_odirect = true;
        }
    }

    const std::filesystem::path base_tmp = tmp_override.empty()
        ? std::filesystem::temp_directory_path()
        : std::filesystem::path(tmp_override);
    const std::filesystem::path tmp_dir =
        base_tmp / ("zwaan_ple_test_" + std::to_string(
#if defined(_WIN32)
            0
#else
            static_cast<long>(getpid())
#endif
        ));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    test_residency_policy();
    test_unaligned_dedup_and_clock(tmp_dir);
    test_gemma4_large_row_and_odirect(tmp_dir);
    test_bounds_and_fail_closed(tmp_dir);
    test_synthetic_sparse_huge_offset(tmp_dir);
    test_async_prefetch_and_threads(tmp_dir);
    test_effective_policy_multishard_and_hybrid_caps(tmp_dir);

    std::filesystem::remove_all(tmp_dir);

    if (run_real_qwen4) {
        test_real_model_parity(qwen4_path, "qwen4_shard2", use_odirect);
    }
    if (run_real_gemma4) {
        test_real_model_parity(gemma4_path, "gemma4_e4b", use_odirect);
    }
    std::cout << "[OK] all requested PLE storage tests passed\n";
    return 0;
}
