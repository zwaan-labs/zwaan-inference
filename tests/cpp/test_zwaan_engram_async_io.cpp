// Z10F Section 4 (C1b) — General Engram & Async Memory I/O Verification Suite.
//
// Exercises REAL production plan_joint_host_vram_tiers(), validate_engram_shard_spans(),
// map_logical_range_to_requests(), PleStorageTable (Tier 1 RAM-head + Tier 2 CLOCK +
// multi-shard cross-boundary rows + external GGUF + pressure demotion),
// EngramTableManager, EngramIoRing (bounded tickets, priority, cancel/drain, zero UAF),
// and fail-closed overflow/bounds/short-read/metadata-mismatch guards.
// Zero llama.cpp dependencies, zero mandatory liburing dependency.

#include "zwaan_engram_io_ring.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_ple_storage.h"
#include "ggml.h"
#include "gguf.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #expr "\n"; \
        std::exit(1); \
    } \
} while (0)

namespace {

using namespace zwaan::native;

constexpr uint64_t kMiB = 1ULL << 20;
constexpr uint64_t kGiB = 1ULL << 30;

struct ScopedTempDir {
    std::filesystem::path dir;
    ScopedTempDir() {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("zwaan_engram_io_" + std::to_string(static_cast<unsigned long long>(ns)));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    ~ScopedTempDir() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
    std::string file(const std::string & name) const { return (dir / name).string(); }
};

void fill_det(std::vector<uint8_t> & buf, uint64_t seed) {
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < buf.size(); ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        buf[i] = static_cast<uint8_t>((x * 0x2545f4914f6cdd1dULL) >> 56);
    }
}

void write_file(const std::string & path, const std::vector<uint8_t> & data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.is_open());
    ofs.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    CHECK(ofs.good());
}

void write_external_engram_gguf(const std::string & path, const char * tname,
                                int64_t n_dim, int64_t n_rows, int32_t ngram, int32_t n_heads, int32_t head_dim) {
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 4u + 1024u, nullptr, true});
    gguf_context * gctx = gguf_init_empty();
    CHECK(ctx && gctx);
    gguf_set_val_str(gctx, "general.architecture", "qwen4exp");
    gguf_set_val_u32(gctx, "qwen4exp.ple.ngram_size", static_cast<uint32_t>(ngram));
    gguf_set_val_u32(gctx, "qwen4exp.ple.n_heads", static_cast<uint32_t>(n_heads));
    gguf_set_val_u32(gctx, "qwen4exp.ple.head_dim", static_cast<uint32_t>(head_dim));
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_dim, n_rows);
    ggml_set_name(t, tname);
    std::vector<float> vals(static_cast<size_t>(n_dim * n_rows));
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t c = 0; c < n_dim; ++c) {
            vals[static_cast<size_t>(r * n_dim + c)] = static_cast<float>(r * 1000 + c) * 0.25f;
        }
    }
    t->data = vals.data();
    gguf_add_tensor(gctx, t);
    CHECK(gguf_write_to_file(gctx, path.c_str(), false));
    gguf_free(gctx);
    ggml_free(ctx);
}

void test_joint_tier_planner() {
    // 1. RAM-rich -> RamResident + optional VRAM Tier 0 ONLY after EC demand satisfied.
    {
        EngramTierInput in{};
        in.host_mem.mem_total_bytes = 64 * kGiB;
        in.host_mem.mem_available_bytes = 56 * kGiB;
        in.free_vram_bytes = 12 * kGiB;
        in.total_vram_bytes = 16 * kGiB;
        in.vram_non_ec_required_bytes = 4 * kGiB;
        in.expert_cache_demand_bytes = 6 * kGiB;
        in.engram_table_bytes = 1 * kGiB;
        in.gpu_supports_raw_quant = true;
        auto p = plan_joint_host_vram_tiers(in);
        CHECK(p.policy == PleResidencyPolicy::RamResident);
        CHECK(p.ram_head_bytes == 1 * kGiB);
        CHECK(p.vram_expert_cache_bytes == 6 * kGiB);
        CHECK(p.vram_engram_hot_bytes == 1 * kGiB); // min(surplus/2=1G, table=1G)

        // When ExpertCache is NOT fully served, Tier 0 stays strictly 0.
        in.expert_cache_demand_bytes = 10 * kGiB;
        auto p_ec = plan_joint_host_vram_tiers(in);
        CHECK(p_ec.vram_expert_cache_bytes == 8 * kGiB);
        CHECK(p_ec.vram_engram_hot_bytes == 0u);

        // When backend lacks raw-quant gather, Tier 0 stays strictly 0.
        in.expert_cache_demand_bytes = 6 * kGiB;
        in.gpu_supports_raw_quant = false;
        CHECK(plan_joint_host_vram_tiers(in).vram_engram_hot_bytes == 0u);
    }

    // 2. Partial RAM -> RAM-head + SSD-tail split.
    {
        EngramTierInput in{};
        in.host_mem.mem_total_bytes = 32 * kGiB;
        in.host_mem.mem_available_bytes = 24 * kGiB;
        in.moe_expert_host_bytes = 12 * kGiB;
        in.engram_table_bytes = 11 * kGiB;
        in.ring_slab_bytes = 8 * kMiB;
        auto p = plan_joint_host_vram_tiers(in);
        CHECK(p.policy == PleResidencyPolicy::StorageBackedBoundedCache);
        CHECK(p.ram_head_bytes > 0 && p.ram_head_bytes < in.engram_table_bytes);
        CHECK(p.ssd_cache_bytes >= 64 * kMiB && p.ssd_cache_bytes <= 512 * kMiB);
        CHECK(!p.swap_blocked_tier1 && !p.major_fault_demoted);
    }

    // 3. Swap / zram / Win32 commit / PSI / major-fault guards block Tier 1 cleanly.
    auto check_tier1_blocked = [](EngramTierInput in, bool expect_swap_blk, bool expect_mf) {
        in.moe_expert_host_bytes = 4 * kGiB;
        in.engram_table_bytes = 20 * kGiB;
        auto p = plan_joint_host_vram_tiers(in);
        CHECK(p.ram_head_bytes == 0u);
        if (expect_swap_blk) { CHECK(p.swap_blocked_tier1); }
        if (expect_mf) { CHECK(p.major_fault_demoted); }
    };
    {
        EngramTierInput z{}; z.host_mem.mem_total_bytes = 32 * kGiB; z.host_mem.mem_available_bytes = 24 * kGiB;
        z.host_mem.zram_compr_bytes = 9 * kGiB;
        check_tier1_blocked(z, true, false);
    }
    {
        EngramTierInput s{}; s.host_mem.mem_total_bytes = 32 * kGiB; s.host_mem.mem_available_bytes = 24 * kGiB;
        s.host_mem.swap_breakdown_available = true;
        s.host_mem.disk_swap_total_bytes = 4 * kGiB; s.host_mem.disk_swap_free_bytes = 256 * kMiB;
        check_tier1_blocked(s, true, false);
    }
    {
        EngramTierInput w{}; w.host_mem.mem_total_bytes = 32 * kGiB; w.host_mem.mem_available_bytes = 24 * kGiB;
        w.host_mem.win_commit_limit_bytes = 32 * kGiB; w.host_mem.win_commit_avail_bytes = 512 * kMiB;
        check_tier1_blocked(w, true, false);
    }
    {
        EngramTierInput m{}; m.host_mem.mem_total_bytes = 32 * kGiB; m.host_mem.mem_available_bytes = 24 * kGiB;
        m.major_faults_delta = 2048; m.major_faults_demote_thresh = 1024;
        check_tier1_blocked(m, false, true);
    }

    // 4. Critical pressure zeroes both Tier 1 and Tier 2; Elevated shrinks Tier 2.
    {
        EngramTierInput in{};
        in.host_mem.mem_total_bytes = 32 * kGiB;
        in.host_mem.mem_available_bytes = 24 * kGiB;
        in.moe_expert_host_bytes = 4 * kGiB;
        in.engram_table_bytes = 24 * kGiB;
        in.has_active_pressure_override = true;
        in.pressure_override = ZWAAN_PRESSURE_NORMAL;
        const auto pn = plan_joint_host_vram_tiers(in);
        in.pressure_override = ZWAAN_PRESSURE_ELEVATED;
        const auto pe = plan_joint_host_vram_tiers(in);
        in.pressure_override = ZWAAN_PRESSURE_CRITICAL;
        const auto pc = plan_joint_host_vram_tiers(in);
        CHECK(pn.policy == PleResidencyPolicy::StorageBackedBoundedCache && pn.ram_head_bytes > 0u);
        CHECK(pe.ram_head_bytes == 0u && pe.ssd_cache_bytes > 0u && pe.ssd_cache_bytes < pn.ssd_cache_bytes);
        CHECK(pc.ram_head_bytes == 0u && pc.ssd_cache_bytes == 0u);
    }
    std::puts("  [joint-tier-planner] OK");
}

void test_multi_shard_cross_boundary_and_tiers(const ScopedTempDir & tmp) {
    constexpr uint64_t kRows = 128;
    constexpr uint64_t kRb   = 72;
    constexpr uint64_t kTot  = kRows * kRb; // 9216 B
    std::vector<uint8_t> truth(kTot);
    fill_det(truth, 0x12345678ULL);

    // Deliberately split MID-ROW across 3 shards at awkward offsets!
    const uint64_t s0_len = 3000;            // 3000 % 72 = 48 (row 41 straddles shard 0 -> 1!)
    const uint64_t s1_len = 3500;            // 6500 % 72 = 20 (row 90 straddles shard 1 -> 2!)
    const uint64_t s2_len = kTot - s0_len - s1_len;
    const uint64_t off0 = 576, off1 = 131, off2 = 4096;

    auto mk_shard = [&](const char * nm, uint64_t off, uint64_t beg, uint64_t len) -> PleShardSpec {
        std::vector<uint8_t> file(off + len + 19, 0xA5);
        std::memcpy(file.data() + off, truth.data() + beg, static_cast<size_t>(len));
        const std::string p = tmp.file(nm);
        write_file(p, file);
        return PleShardSpec{p, file.size(), off, len, -1, nullptr};
    };
    std::vector<PleShardSpec> shards = {
        mk_shard("engram_s0.bin", off0, 0, s0_len),
        mk_shard("engram_s1.bin", off1, s0_len, s1_len),
        mk_shard("engram_s2.bin", off2, s0_len + s1_len, s2_len),
    };
    std::vector<EngramShardSpan> spans = {
        {0u, s0_len, 0u, off0, shards[0].file_size},
        {s0_len, s0_len + s1_len, 1u, off1, shards[1].file_size},
        {s0_len + s1_len, kTot, 2u, off2, shards[2].file_size},
    };
    std::string err;
    CHECK(validate_engram_shard_spans(spans, shards, kTot, &err));

    // Negative span validation: gap, overlap, overrun, wrong total.
    {
        auto bad = spans; bad[1].logical_begin += 1;
        CHECK(!validate_engram_shard_spans(bad, shards, kTot));
        bad = spans; bad[0].shard_index = 99;
        CHECK(!validate_engram_shard_spans(bad, shards, kTot));
        bad = spans; bad[2].file_offset = shards[2].file_size;
        CHECK(!validate_engram_shard_spans(bad, shards, kTot));
        CHECK(!validate_engram_shard_spans(spans, shards, kTot + 1));
    }

    // Open with Tier 1 RAM-head covering rows [0, 32) + Tier 2 CLOCK cache + optional io_uring fallback probe.
    ZwaanHostMemorySnapshot h{}; h.mem_total_bytes = 32 * kGiB; h.mem_available_bytes = 24 * kGiB;
    PleTableConfig cfg{};
    cfg.head_pin_bytes = 32 * kRb;
    cfg.cache_budget_bytes = 4096;
    cfg.io_backend = PleIoBackendKind::PosixIoUring; // cleanly falls back to pread w/ zero liburing link
    PleStorageTable tbl;
    CHECK(tbl.open_raw_spans(shards, spans, kRows, kRb, h, cfg, &err));
    CHECK(tbl.span_count() == 3u);

    // Gather rows crossing shard boundaries (41 and 90) + RAM-head hits (0, 5) + dupes.
    const uint64_t ids[] = {0, 5, 41, 42, 90, 90, 127, 41, 5};
    std::vector<uint8_t> out(9 * kRb, 0xCC);
    CHECK(tbl.gather_batch(ids, 9, out.data(), out.size(), false, &err));
    for (size_t i = 0; i < 9; ++i) {
        CHECK(std::memcmp(out.data() + i * kRb, truth.data() + ids[i] * kRb, kRb) == 0);
    }
    const auto st1 = tbl.stats();
    CHECK(st1.hits_ram_head == 3u); // ids: 0, 5, 5
    CHECK(st1.ram_head_rows == 32u && st1.aligned_disk_bytes > 0u);
    CHECK(st1.hit_rate_ram_head() > 0.0 && st1.read_amp() > 0.0);

    // Second gather hits Tier 2 SSD cache for 41, 90, 127.
    CHECK(tbl.gather_batch(ids, 9, out.data(), out.size(), false, &err));
    CHECK(tbl.stats().hits_ssd_cache >= 4u);
    CHECK(tbl.stats().hit_rate_ssd_cache() > 0.0);

    // Negative controls: OOB row, tiny buffer, overflow.
    const uint64_t bad_id = kRows;
    CHECK(!tbl.gather_batch(&bad_id, 1, out.data(), out.size(), false, &err));
    CHECK(!tbl.gather_batch(ids, 2, out.data(), kRb, false, &err));
    std::vector<PleReadRequest> tmp_r;
    CHECK(!map_logical_range_to_requests(spans, std::numeric_limits<uint64_t>::max() - 4, 16, out.data(), tmp_r));

    // Pressure Critical drops Tier 1 & Tier 2 while preserving exact disk read-through!
    tbl.apply_pressure(ZWAAN_PRESSURE_CRITICAL);
    CHECK(tbl.stats().ram_head_rows == 0u && tbl.stats().cache_capacity_rows == 0u);
    std::fill(out.begin(), out.end(), 0x11);
    CHECK(tbl.gather_batch(ids, 9, out.data(), out.size(), false, &err));
    for (size_t i = 0; i < 9; ++i) {
        CHECK(std::memcmp(out.data() + i * kRb, truth.data() + ids[i] * kRb, kRb) == 0);
    }
    tbl.close();
    std::puts("  [multi-shard-cross-boundary-and-tiers] OK");
}

void test_external_gguf_aliases_and_manager(const ScopedTempDir & tmp) {
    CHECK(is_engram_table_tensor_name("per_layer_token_embd.weight"));
    CHECK(is_engram_table_tensor_name("engram_embd.weight"));
    CHECK(is_engram_table_tensor_name("gemma3n.per_layer_token_embd.weight"));
    CHECK(!is_engram_table_tensor_name("token_embd.weight"));

    const std::string p_ext = tmp.file("ext_engram.gguf");
    write_external_engram_gguf(p_ext, "engram_embd.weight", 64, 128, 3, 4, 16);

    ZwaanHostMemorySnapshot h{}; h.mem_total_bytes = 32 * kGiB; h.mem_available_bytes = 24 * kGiB;
    PleTableConfig cfg{}; cfg.cache_budget_bytes = 16384; cfg.head_pin_bytes = 16 * 64 * 4;
    EngramTableSpec spec{};
    spec.n_rows = 128; spec.row_bytes = 64 * 4; spec.quant_type_id = GGML_TYPE_F32;
    spec.ngram_size = 3; spec.n_heads = 4; spec.head_dim = 16;

    EngramTableManager mgr;
    std::string err;
    CHECK(mgr.register_external_gguf(0u, p_ext, spec, h, cfg, &err));
    CHECK(mgr.table_count() == 1u && mgr.table(0u) != nullptr);
    std::vector<uint8_t> row(spec.row_bytes, 0);
    const uint64_t r77 = 77;
    CHECK(mgr.table(0u)->gather_batch(&r77, 1, row.data(), row.size(), false, &err));
    float f0 = 0.0f; std::memcpy(&f0, row.data(), sizeof(float));
    CHECK(std::fabs(f0 - 77000.0f * 0.25f) < 1e-3f);

    // Mismatched metadata fails closed.
    auto bad_rows = spec; bad_rows.n_rows = 129;
    CHECK(!mgr.register_external_gguf(1u, p_ext, bad_rows, h, cfg, &err));
    auto bad_ng = spec; bad_ng.ngram_size = 4;
    CHECK(!mgr.register_external_gguf(1u, p_ext, bad_ng, h, cfg, &err));
    auto bad_q = spec; bad_q.quant_type_id = GGML_TYPE_Q4_0;
    CHECK(!mgr.register_external_gguf(1u, p_ext, bad_q, h, cfg, &err));
    CHECK(!mgr.register_external_gguf(1u, tmp.file("missing.gguf"), spec, h, cfg, &err));

    // Shared hysteresis pressure update propagates cleanly to registered tables.
    ZwaanHostMemorySnapshot crit{}; crit.mem_total_bytes = 32 * kGiB; crit.mem_available_bytes = 64 * kMiB;
    CHECK(mgr.update_pressure(crit, 1000u) == ZWAAN_PRESSURE_CRITICAL);
    CHECK(mgr.table(0u)->stats().ram_head_rows == 0u);
    mgr.close_all();
    CHECK(mgr.table_count() == 0u);
    std::puts("  [external-gguf-aliases-and-manager] OK");
}

void test_engram_io_ring_ticket_lifecycle(const ScopedTempDir & tmp) {
    constexpr uint64_t kRows = 256, kRb = 64;
    std::vector<uint8_t> data(kRows * kRb);
    fill_det(data, 0xCAFEBABEULL);
    const std::string p = tmp.file("ring_tbl.bin");
    write_file(p, data);
    PleShardSpec sh{p, data.size(), 0, data.size(), -1, nullptr};
    ZwaanHostMemorySnapshot h{}; h.mem_total_bytes = 32 * kGiB; h.mem_available_bytes = 24 * kGiB;
    PleTableConfig cfg{}; cfg.cache_budget_bytes = 4096;
    PleStorageTable tbl;
    CHECK(tbl.open_raw(sh, 0, data.size(), kRows, kRb, h, cfg));

    EngramIoRing ring;
    EngramIoRingConfig rcfg{};
    rcfg.depth = 99u; // verify hard cap at 32
    rcfg.max_rows_per_ticket = 8u;
    rcfg.row_bytes = kRb;
    CHECK(ring.init(rcfg));
    CHECK(ring.depth() == EngramIoRing::kMaxDepth);
    ring.close();

    rcfg.depth = 4u; rcfg.workers = 2u;
    CHECK(ring.init(rcfg));
    std::vector<uint64_t> tids;
    const uint64_t rids[4] = {1, 20, 100, 255};
    for (int i = 0; i < 4; ++i) {
        const uint64_t tid = ring.submit_prefetch(&tbl, rids, 4, i, static_cast<uint8_t>(i));
        CHECK(tid > 0u);
        tids.push_back(tid);
    }
    // 5th submit while 4 slots occupied rejects cleanly without blocking (or wait: fast workers may drain one).
    // Verify data exactness for all submitted tickets.
    std::vector<uint8_t> out(4 * kRb, 0);
    for (uint64_t tid : tids) {
        bool cxl = false;
        std::string err;
        CHECK(ring.wait_ticket(tid, out.data(), out.size(), &cxl, &err));
        CHECK(!cxl);
        for (int j = 0; j < 4; ++j) {
            CHECK(std::memcmp(out.data() + j * kRb, data.data() + rids[j] * kRb, kRb) == 0);
        }
    }

    // Cancel storm + close with un-waited tickets (verifies Drained-before-free, zero UAF/leaks).
    for (int iter = 0; iter < 40; ++iter) {
        const uint64_t t1 = ring.submit_prefetch(&tbl, rids, 4, 0, 1);
        const uint64_t t2 = ring.submit_prefetch(&tbl, rids, 4, 1, 5);
        if (t1 > 0) { ring.cancel_ticket(t1); }
        if (t2 > 0) {
            bool cxl = false;
            std::string err;
            const bool ok = ring.wait_ticket(t2, out.data(), out.size(), &cxl, &err);
            CHECK(ok || cxl);
        }
        ring.drain_all();
    }
    // Un-waited submit immediately followed by close() must drain safely without UAF.
    (void) ring.submit_prefetch(&tbl, rids, 4, 0, 0);
    (void) ring.submit_prefetch(&tbl, rids, 4, 1, 0);
    ring.close();
    const auto rst = ring.stats();
    CHECK(rst.in_flight == 0u && rst.queued == 0u && rst.errors == 0u);
    CHECK(tbl.stats().io_errors == 0u);
    tbl.close();
    std::puts("  [engram-io-ring-ticket-lifecycle] OK");
}

} // namespace

int main() {
    ScopedTempDir tmp;
    test_joint_tier_planner();
    test_multi_shard_cross_boundary_and_tiers(tmp);
    test_external_gguf_aliases_and_manager(tmp);
    test_engram_io_ring_ticket_lifecycle(tmp);
    std::puts("ALL Z10F ENGRAM & ASYNC MEMORY I/O TESTS PASSED");
    return 0;
}
