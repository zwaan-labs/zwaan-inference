// Z6.2 ExpertCache Unit & Production Runtime Concurrency/Lifecycle Regression Suite.
//
// Exercises REAL production ExpertCache, promoter_loop(), NativeWeightModel, and
// NativeGgufModel::read_tensor_slice() on CPU backend with ZERO GPU required, so
// Linux/macOS/Windows CI and ASan+UBSan+LSan / TSan run against real runtime code.
// Zero llama.cpp dependencies.
#include "zwaan_backend.h"
#include "zwaan_expert_cache.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"

#include <atomic>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace zwaan::native;
#define ZWAAN_CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)


namespace {

struct ScopedTempDir {
    std::filesystem::path dir;
    ScopedTempDir() {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("zwaan_ec_test_" + std::to_string(static_cast<unsigned long long>(ns)));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    ~ScopedTempDir() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
    std::string file(const std::string & name) const {
        return (dir / name).string();
    }
};

struct TinyMoeFixture {
    int64_t n_layers      = 2;
    int64_t n_embd        = 32;
    int64_t n_ff          = 64;
    int64_t n_head        = 4;
    int64_t n_head_kv     = 4;
    int64_t n_vocab       = 64;
    int64_t n_ctx         = 256;
    int64_t n_expert      = 16;
    int64_t n_expert_used = 2;
};

bool write_tiny_olmoe_gguf(const TinyMoeFixture & s, const std::string & out_path) {
    const size_t max_t = 16 + static_cast<size_t>(s.n_layers) * 16;
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * max_t + 8192, nullptr, true});
    gguf_context * gctx = gguf_init_empty();
    if (!ctx || !gctx) {
        if (gctx) { gguf_free(gctx); }
        if (ctx)  { ggml_free(ctx); }
        return false;
    }

    gguf_set_val_str(gctx, "general.architecture", "olmoe");
    gguf_set_val_str(gctx, "general.name", "tiny-olmoe-ec-test");
    gguf_set_val_u32(gctx, "olmoe.block_count", static_cast<uint32_t>(s.n_layers));
    gguf_set_val_u32(gctx, "olmoe.context_length", static_cast<uint32_t>(s.n_ctx));
    gguf_set_val_u32(gctx, "olmoe.embedding_length", static_cast<uint32_t>(s.n_embd));
    gguf_set_val_u32(gctx, "olmoe.feed_forward_length", static_cast<uint32_t>(s.n_ff));
    gguf_set_val_u32(gctx, "olmoe.attention.head_count", static_cast<uint32_t>(s.n_head));
    gguf_set_val_u32(gctx, "olmoe.attention.head_count_kv", static_cast<uint32_t>(s.n_head_kv));
    gguf_set_val_f32(gctx, "olmoe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gctx, "olmoe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gctx, "olmoe.vocab_size", static_cast<uint32_t>(s.n_vocab));
    gguf_set_val_u32(gctx, "olmoe.expert_count", static_cast<uint32_t>(s.n_expert));
    gguf_set_val_u32(gctx, "olmoe.expert_used_count", static_cast<uint32_t>(s.n_expert_used));
    gguf_set_val_u32(gctx, "olmoe.expert_feed_forward_length", static_cast<uint32_t>(s.n_ff));

    std::vector<std::vector<float>> storage;
    storage.reserve(max_t);
    auto fill_det = [](std::vector<float> & v, uint32_t seed) {
        for (size_t i = 0; i < v.size(); ++i) {
            const uint32_t h = (seed * 2654435761u) ^ static_cast<uint32_t>(i * 2246822519u + 17u);
            v[i] = static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 65536.0f;
        }
    };
    auto add1 = [&](const std::string & name, int64_t n0, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0), 1.0f);
        fill_det(storage.back(), seed);
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };
    auto add2 = [&](const std::string & name, int64_t n0, int64_t n1, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1), 0.0f);
        fill_det(storage.back(), seed);
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };
    auto add3 = [&](const std::string & name, int64_t n0, int64_t n1, int64_t n2, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1 * n2), 0.0f);
        // Tag each expert slice uniquely so memcmp catches any mis-indexed slice copy.
        for (int64_t e = 0; e < n2; ++e) {
            const size_t base = static_cast<size_t>(e * n0 * n1);
            for (int64_t j = 0; j < n0 * n1; ++j) {
                storage.back()[base + static_cast<size_t>(j)] =
                    static_cast<float>(seed) * 0.01f + static_cast<float>(e + 1) + static_cast<float>(j) * 1e-4f;
            }
        }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };

    uint32_t seed = 100;
    add2("token_embd.weight", s.n_embd, s.n_vocab, seed++);
    add1("output_norm.weight", s.n_embd, seed++);
    add2("output.weight", s.n_embd, s.n_vocab, seed++);
    for (int64_t il = 0; il < s.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add1(p + "attn_norm.weight", s.n_embd, seed++);
        add1(p + "attn_q_norm.weight", s.n_embd, seed++);
        add1(p + "attn_k_norm.weight", s.n_embd, seed++);
        add2(p + "attn_q.weight", s.n_embd, s.n_embd, seed++);
        add2(p + "attn_k.weight", s.n_embd, s.n_embd, seed++);
        add2(p + "attn_v.weight", s.n_embd, s.n_embd, seed++);
        add2(p + "attn_output.weight", s.n_embd, s.n_embd, seed++);
        add1(p + "ffn_norm.weight", s.n_embd, seed++);
        add2(p + "ffn_gate_inp.weight", s.n_embd, s.n_expert, seed++);
        add3(p + "ffn_gate_exps.weight", s.n_embd, s.n_ff, s.n_expert, seed++);
        add3(p + "ffn_up_exps.weight", s.n_embd, s.n_ff, s.n_expert, seed++);
        add3(p + "ffn_down_exps.weight", s.n_ff, s.n_embd, s.n_expert, seed++);
    }

    const bool ok = gguf_write_to_file(gctx, out_path.c_str(), /*only_meta=*/false);
    gguf_free(gctx);
    ggml_free(ctx);
    return ok;
}

ggml_backend_dev_t find_cpu_dev() {
    ensure_ggml_backends_loaded();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) { return d; }
    }
    return nullptr;
}

void verify_slot_invariants(ExpertCache & ec, uint32_t n_layers, uint32_t n_experts, bool after_flush) {
    const uint32_t cap = ec.capacity();
    const auto st = ec.stats();
    ZWAAN_CHECK(st.resident_slots <= cap);
    std::vector<int32_t> slot_owner(cap, -1);
    uint32_t mapped = 0;
    for (uint32_t l = 0; l < n_layers; ++l) {
        for (uint32_t e = 0; e < n_experts; ++e) {
            const int32_t sl = ec.lookup_and_acquire(static_cast<int32_t>(l), static_cast<int32_t>(e), /*acquire=*/false);
            if (sl >= 0) {
                ZWAAN_CHECK(static_cast<uint32_t>(sl) < cap);
                // Exclusive slot ownership invariant: no two (layer, expert) pairs may ever alias one slot.
                ZWAAN_CHECK(slot_owner[static_cast<size_t>(sl)] == -1);
                slot_owner[static_cast<size_t>(sl)] = static_cast<int32_t>(l * n_experts + e);
                mapped++;
            }
        }
    }
    ZWAAN_CHECK(mapped <= cap);
    if (after_flush) {
        ZWAAN_CHECK(mapped == st.resident_slots);
        uint32_t ready_slots = 0;
        for (uint32_t s = 0; s < cap; ++s) {
            ZWAAN_CHECK(ec.slot_refcount(s) == 0);
            const auto sst = ec.slot_state(s);
            ZWAAN_CHECK(sst == ExpertSlotState::Free || sst == ExpertSlotState::Ready);
            if (sst == ExpertSlotState::Ready) { ready_slots++; }
        }
        ZWAAN_CHECK(ready_slots == st.resident_slots);
    }
}

} // namespace

static void test_budget_admission() {
    constexpr uint64_t MiB = 1ULL << 20;
    constexpr uint64_t EXP = 3345412ULL; // Gemma-4-26B Q4_0 exact single expert

    // Default allocation overhead must stay aligned between budget admission and runtime config.
    ZWAAN_CHECK(ExpertCacheBudgetInput{}.alloc_overhead_frac == kDefaultExpertCacheAllocOverheadFrac);
    ZWAAN_CHECK(ExpertCacheConfig{}.alloc_overhead_frac == kDefaultExpertCacheAllocOverheadFrac);
    static_assert(kDefaultExpertCacheAllocOverheadFrac == 0.02);

    // Normal admission at n_ctx=512, oo=0
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes     = 2065ULL * MiB;
        in.total_vram_bytes    = 3792ULL * MiB;
        in.vram_reserve_bytes  = 256ULL * MiB;
        in.single_expert_bytes = EXP;
        in.total_model_experts = 3840;
        in.alloc_overhead_frac = 0.08;
        const auto b = compute_expert_cache_budget(in);
        ZWAAN_CHECK(b.admitted_slots > 450 && b.admitted_slots < 560);
        ZWAAN_CHECK(std::strcmp(b.reason, "admitted") == 0);
    }
    // oo=1 extra workspace delta shrinks slots deterministically
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes         = 2065ULL * MiB;
        in.extra_ws_reserved_bytes = 206ULL * MiB;
        in.kv_growth_reserve_bytes = 170ULL * MiB;
        in.vram_reserve_bytes      = 256ULL * MiB;
        in.single_expert_bytes     = EXP;
        in.total_model_experts     = 3840;
        in.alloc_overhead_frac     = 0.08;
        const auto b = compute_expert_cache_budget(in);
        ZWAAN_CHECK(b.admitted_slots > 380 && b.admitted_slots < 430);
    }
    // CRITICAL host pressure fails closed to 0
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes     = 2048ULL * MiB;
        in.single_expert_bytes = EXP;
        in.total_model_experts = 3840;
        in.host_pressure       = ZWAAN_PRESSURE_CRITICAL;
        const auto b = compute_expert_cache_budget(in);
        ZWAAN_CHECK(b.admitted_slots == 0);
        ZWAAN_CHECK(std::strcmp(b.reason, "host_pressure_critical") == 0);
    }
    // Insufficient VRAM & overflow fail closed to 0
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes         = 300ULL * MiB;
        in.vram_reserve_bytes      = 256ULL * MiB;
        in.kv_growth_reserve_bytes = 100ULL * MiB;
        in.single_expert_bytes     = EXP;
        in.total_model_experts     = 3840;
        ZWAAN_CHECK(compute_expert_cache_budget(in).admitted_slots == 0);
        in.free_vram_bytes         = 500ULL * MiB;
        in.extra_ws_reserved_bytes = UINT64_MAX - 10ULL;
        ZWAAN_CHECK(compute_expert_cache_budget(in).admitted_slots == 0);
    }
    // User cap & model expert count cap
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes     = 8192ULL * MiB;
        in.single_expert_bytes = EXP;
        in.total_model_experts = 64;
        in.max_slots_cap       = 32;
        const auto b = compute_expert_cache_budget(in);
        ZWAAN_CHECK(b.admitted_slots == 32 && std::strcmp(b.reason, "capped_by_user") == 0);
        in.max_slots_cap = 0;
        ZWAAN_CHECK(compute_expert_cache_budget(in).admitted_slots == 64);
    }
    // Below one slot
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes     = 258ULL * MiB;
        in.vram_reserve_bytes  = 256ULL * MiB;
        in.single_expert_bytes = EXP;
        in.total_model_experts = 100;
        const auto b = compute_expert_cache_budget(in);
        ZWAAN_CHECK(b.admitted_slots == 0 && std::strcmp(b.reason, "below_one_slot") == 0);
    }
    // Reactive mid-run VRAM reserve shrink calculation (partial shrink, full release, overflow safety).
    {
        constexpr uint64_t RES = 256ULL * MiB;
        constexpr uint64_t HYST = 16ULL * MiB;
        // Healthy free VRAM -> unchanged.
        ZWAAN_CHECK(compute_vram_pressure_target_slots(300ULL * MiB, RES, HYST, EXP, 493) == 493);
        ZWAAN_CHECK(compute_vram_pressure_target_slots(RES, RES, HYST, EXP, 493) == 493);
        // External consumer drives free VRAM to 24 MiB -> drops ceil((232+16) MiB / 3.19 MiB) = 78 slots -> 415.
        const uint32_t t_part = compute_vram_pressure_target_slots(24ULL * MiB, RES, HYST, EXP, 493);
        ZWAAN_CHECK(t_part > 400 && t_part < 425);
        ZWAAN_CHECK(static_cast<uint64_t>(493 - t_part) * EXP >= (232ULL + 16ULL) * MiB);
        // Small cache unable to satisfy deficit -> releases cleanly to 0 (CPU fallback).
        ZWAAN_CHECK(compute_vram_pressure_target_slots(100ULL * MiB, RES, HYST, EXP, 16) == 0);
        // Overflow & zero guards.
        ZWAAN_CHECK(compute_vram_pressure_target_slots(0, RES, UINT64_MAX - 10ULL, EXP, 493) == 0);
        ZWAAN_CHECK(compute_vram_pressure_target_slots(100ULL * MiB, RES, HYST, 0, 493) == 493);
        ZWAAN_CHECK(compute_vram_pressure_target_slots(100ULL * MiB, 0, HYST, EXP, 493) == 493);
    }
}

static void test_host_pressure_separation() {
    constexpr size_t GiB = size_t(1) << 30;
    constexpr size_t MiB = size_t(1) << 20;
    constexpr uint64_t kStaging = 4ULL << 20;

    // 1. Healthy host -> NORMAL
    {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 32 * GiB;
        s.mem_available_bytes = 24 * GiB;
        s.psi_available = true;
        s.psi_some_avg10 = 0.05;
        s.psi_full_avg10 = 0.01;
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s, kStaging) == ZWAAN_PRESSURE_NORMAL);
    }
    // 2. Desktop cold 512 MiB disk swapfile 92% full, 24 GiB MemAvailable, ~0% PSI:
    //    CPU_REPACK strict pressure_level() stays CRITICAL, while ExpertCache (~4 MiB staging)
    //    classifies as ELEVATED and admits cleanly (fixes P1-4).
    {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 32 * GiB;
        s.mem_available_bytes = 24 * GiB;
        s.swap_breakdown_available = true;
        s.disk_swap_total_bytes = 512 * MiB;
        s.disk_swap_free_bytes = 40 * MiB;
        s.zram_swap_total_bytes = 4 * GiB;
        s.zram_swap_free_bytes = 2 * GiB;
        s.zram_compr_bytes = 300 * MiB;
        s.psi_available = true;
        s.psi_some_avg10 = 0.02;
        s.psi_full_avg10 = 0.0;
        ZWAAN_CHECK(s.pressure_level() == ZWAAN_PRESSURE_CRITICAL);
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s, kStaging) == ZWAAN_PRESSURE_ELEVATED);
    }
    // 3. Genuine low MemAvailable -> CRITICAL (fail closed)
    {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 32 * GiB;
        s.mem_available_bytes = 1024 * MiB; // below 6% dynamic OS reserve (1966 MiB)
        s.psi_available = true;
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s, kStaging) == ZWAAN_PRESSURE_CRITICAL);
    }
    // 4. Active Linux PSI memory stalling -> CRITICAL (fail closed)
    {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 32 * GiB;
        s.mem_available_bytes = 20 * GiB;
        s.psi_available = true;
        s.psi_full_avg10 = 12.0;
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s, kStaging) == ZWAAN_PRESSURE_CRITICAL);
    }
    // 5. Physical zram RAM > 25% of host RAM -> CRITICAL (fail closed)
    {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 32 * GiB;
        s.mem_available_bytes = 16 * GiB;
        s.swap_breakdown_available = true;
        s.zram_compr_bytes = 9 * GiB;
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s, kStaging) == ZWAAN_PRESSURE_CRITICAL);
    }
    // 6. Cgroup ceiling exhausted -> CRITICAL (fail closed)
    {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 32 * GiB;
        s.mem_available_bytes = 24 * GiB;
        s.cgroup_limit_bytes = 4 * GiB;
        s.cgroup_current_bytes = 4 * GiB;
        s.cgroup_inactive_file_bytes = 0;
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s, kStaging) == ZWAAN_PRESSURE_CRITICAL);
    }
    // 7. Swap exhausted with tight RAM (below ample_ram_floor) -> CRITICAL (fail closed)
    {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 32 * GiB;
        s.mem_available_bytes = 3 * GiB;
        s.swap_breakdown_available = true;
        s.disk_swap_total_bytes = 512 * MiB;
        s.disk_swap_free_bytes = 16 * MiB;
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s, kStaging) == ZWAAN_PRESSURE_CRITICAL);
    }
    // 8. Windows commit exhaustion & macOS Darwin critical -> CRITICAL (fail closed)
    {
        ZwaanHostMemorySnapshot w{};
        w.mem_total_bytes = 16 * GiB;
        w.mem_available_bytes = 8 * GiB;
        w.win_commit_limit_bytes = 16 * GiB;
        w.win_commit_avail_bytes = 256 * MiB;
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(w, kStaging) == ZWAAN_PRESSURE_CRITICAL);

        ZwaanHostMemorySnapshot m{};
        m.mem_total_bytes = 16 * GiB;
        m.mem_available_bytes = 12 * GiB;
        m.darwin_pressure_level = 4;
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(m, kStaging) == ZWAAN_PRESSURE_CRITICAL);
    }
    // 9. Z6.6: PSI total= parsing (present vs absent) + instantaneous window (stale EWMA vs active stall vs dropped RAM).
    {
        ZwaanHostMemorySnapshot s_notot{};
        zwaan_parse_psi_memory_text("some avg10=1.00 avg60=0.50\nfull avg10=12.00 avg60=4.00\n", s_notot);
        ZWAAN_CHECK(s_notot.psi_available && !s_notot.psi_totals_available);
        ZWAAN_CHECK(s_notot.psi_full_avg10 == 12.0);

        ZwaanHostMemorySnapshot s_pre{};
        s_pre.mem_total_bytes = 32 * GiB;
        s_pre.mem_available_bytes = 20 * GiB;
        zwaan_parse_psi_memory_text(
            "some avg10=38.00 avg60=6.00 avg300=4.00 total=1000000\n"
            "full avg10=14.00 avg60=5.00 avg300=3.00 total=500000\n", s_pre);
        ZWAAN_CHECK(s_pre.psi_available && s_pre.psi_totals_available);
        ZWAAN_CHECK(s_pre.psi_some_total_us == 1000000u && s_pre.psi_full_total_us == 500000u);
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s_pre, kStaging) == ZWAAN_PRESSURE_CRITICAL);

        // Stale EWMA + quiet 50ms delta -> clears to NORMAL.
        ZwaanHostMemorySnapshot s_quiet = s_pre;
        ZwaanHostMemorySnapshot after_quiet = s_pre;
        after_quiet.psi_some_total_us = 1000500u; // 1%
        after_quiet.psi_full_total_us = 500100u;  // 0.2%
        ZWAAN_CHECK(zwaan_apply_instantaneous_psi_window(s_quiet, after_quiet, 50000u));
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s_quiet, kStaging) == ZWAAN_PRESSURE_NORMAL);

        // Active stall 50ms delta -> stays CRITICAL (fail closed).
        ZwaanHostMemorySnapshot s_stall = s_pre;
        ZwaanHostMemorySnapshot after_stall = s_pre;
        after_stall.psi_some_total_us = 1015000u; // 30%
        after_stall.psi_full_total_us = 506000u;  // 12%
        ZWAAN_CHECK(!zwaan_apply_instantaneous_psi_window(s_stall, after_stall, 50000u));
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s_stall, kStaging) == ZWAAN_PRESSURE_CRITICAL);

        // Quiet delta + dropped mem_available -> copies fresh RAM and stays CRITICAL (fail closed).
        ZwaanHostMemorySnapshot s_drop = s_pre;
        ZwaanHostMemorySnapshot after_drop = after_quiet;
        after_drop.mem_available_bytes = 1024 * MiB;
        ZWAAN_CHECK(zwaan_apply_instantaneous_psi_window(s_drop, after_drop, 50000u));
        ZWAAN_CHECK(s_drop.mem_available_bytes == 1024 * MiB);
        ZWAAN_CHECK(evaluate_expert_cache_host_pressure(s_drop, kStaging) == ZWAAN_PRESSURE_CRITICAL);
    }
}

static void test_argetrc_loader(const ScopedTempDir & tmp) {
    const std::string path = tmp.file("test_z62_argetrc.bin");
    RoutingRingBuffer ring;
    ring.reserve(16);
    RoutingRingEntry e1{};
    e1.step = 1; e1.layer = 0; e1.k = 2; e1.phase = kRoutingPhaseDecode; e1.ids[0] = 3; e1.ids[1] = 7;
    RoutingRingEntry e2{};
    e2.step = 2; e2.layer = 0; e2.k = 2; e2.phase = kRoutingPhaseDecode; e2.ids[0] = 3; e2.ids[1] = 1;
    RoutingRingEntry e3{};
    e3.step = 0; e3.layer = 1; e3.k = 2; e3.phase = kRoutingPhasePrefill; e3.ids[0] = 5; e3.ids[1] = 5;
    ring.push(e1);
    ring.push(e2);
    ring.push(e3);
    ZWAAN_CHECK(ring.write_argetrc_v1(path, 2, 8, 2, "3eca3b8f6d7baf21"));

    ArgetrcProfile prof{};
    std::string err;
    ZWAAN_CHECK(load_argetrc_v1_profile(path, 2, 8, "3eca3b8f", prof, &err));
    ZWAAN_CHECK(prof.decode_records == 2);
    ZWAAN_CHECK(prof.ranked_global[0].first == 0 && prof.ranked_global[0].second == 3);
    ZWAAN_CHECK(prof.counts[0 * 8 + 3] == 2);
    ZWAAN_CHECK(prof.counts[1 * 8 + 5] == 0); // prefill ignored for decode ranking

    // Fingerprint mismatch & layer count mismatch fail closed
    ZWAAN_CHECK(!load_argetrc_v1_profile(path, 2, 8, "deadbeef", prof, &err));
    ZWAAN_CHECK(!load_argetrc_v1_profile(path, 4, 8, "", prof, &err));
}

static void test_production_expert_cache_runtime(const ScopedTempDir & tmp) {
    ggml_backend_dev_t cpu_dev = find_cpu_dev();
    ZWAAN_CHECK(cpu_dev && "CPU GGML backend device required");
    ggml_backend_t compute_be = ggml_backend_dev_init(cpu_dev, nullptr);
    ZWAAN_CHECK(compute_be != nullptr);

    const TinyMoeFixture spec{};
    const std::string gguf_path = tmp.file("tiny_olmoe.gguf");
    ZWAAN_CHECK(write_tiny_olmoe_gguf(spec, gguf_path));

    // Create a matching ARGETRC profile for our synthetic 2x16 MoE model.
    const std::string prof_path = tmp.file("tiny_olmoe.argetrc");
    {
        RoutingRingBuffer ring;
        ring.reserve(32);
        for (uint32_t s = 0; s < 8; ++s) {
            for (uint16_t l = 0; l < static_cast<uint16_t>(spec.n_layers); ++l) {
                RoutingRingEntry e{};
                e.step = s; e.layer = l; e.k = 2; e.phase = kRoutingPhaseDecode;
                e.ids[0] = static_cast<int32_t>((l * 3 + (s % 4)) % spec.n_expert);
                e.ids[1] = static_cast<int32_t>((l * 5 + 1) % spec.n_expert);
                ring.push(e);
            }
        }
        ZWAAN_CHECK(ring.write_argetrc_v1(prof_path, static_cast<uint32_t>(spec.n_layers),
                                     static_cast<uint32_t>(spec.n_expert),
                                     static_cast<uint32_t>(spec.n_expert_used),
                                     "abcdef0123456789"));
    }

    // 1. Load with use_mmap=false to exercise cross-platform FileMapping::pread_exact slice reads (P2-2).
    std::unique_ptr<NativeWeightModel> nommap_model;
    {
        WeightMaterializeOptions wcfg{};
        wcfg.use_mmap = false;
        wcfg.n_gpu_layers = 0;
        wcfg.offload_routed_experts = false;
        const auto lr = NativeWeightModel::load(gguf_path, wcfg, nommap_model);
        ZWAAN_CHECK(lr.ok && !nommap_model->gguf().is_mapped());
    }

    // 1a. Consistent Static/Lfu profile rejection fail-closed behavior (P2-4).
    {
        ExpertCache ec;
        ExpertCacheConfig cfg{};
        cfg.mode = ExpertCacheMode::Static;
        cfg.profile_path = "";
        ZWAAN_CHECK(ec.init(*nommap_model, cpu_dev, compute_be, cfg));
        ZWAAN_CHECK(!ec.active());
        ZWAAN_CHECK(std::strcmp(ec.stats().status_reason, "missing_static_profile") == 0);

        cfg.profile_path = prof_path;
        cfg.expected_fingerprint = "00000000bad";
        std::string perr;
        ZWAAN_CHECK(ec.init(*nommap_model, cpu_dev, compute_be, cfg, &perr));
        ZWAAN_CHECK(!ec.active());
        ZWAAN_CHECK(std::strcmp(ec.stats().status_reason, "profile_rejected") == 0);
        ZWAAN_CHECK(!perr.empty());

        cfg.mode = ExpertCacheMode::Lfu;
        perr.clear();
        ZWAAN_CHECK(ec.init(*nommap_model, cpu_dev, compute_be, cfg, &perr));
        ZWAAN_CHECK(!ec.active());
        ZWAAN_CHECK(std::strcmp(ec.stats().status_reason, "profile_rejected") == 0);
    }

    // 1b. Non-mmap Static promotion copies exact raw GGUF bytes into arena (P2-2).
    {
        ExpertCache ec;
        ExpertCacheConfig cfg{};
        cfg.mode = ExpertCacheMode::Static;
        cfg.profile_path = prof_path;
        cfg.expected_fingerprint = "abcdef01";
        cfg.max_slots_cap = 4;
        ZWAAN_CHECK(ec.init(*nommap_model, cpu_dev, compute_be, cfg));
        ZWAAN_CHECK(ec.active() && ec.capacity() == 4 && ec.stats().resident_slots == 4);

        const auto arena = ec.arena();
        ZWAAN_CHECK(!arena.fused && arena.gate && arena.up && arena.down);
        const uint64_t g_stride = static_cast<uint64_t>(arena.gate->nb[2]);
        const uint64_t d_stride = static_cast<uint64_t>(arena.down->nb[2]);
        std::vector<uint8_t> expected_g(g_stride), expected_d(d_stride);
        uint32_t checked = 0;
        for (int32_t l = 0; l < spec.n_layers; ++l) {
            const auto * td_g = nommap_model->gguf().find_tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
            const auto * td_d = nommap_model->gguf().find_tensor("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            ZWAAN_CHECK(td_g && td_d);
            for (int32_t e = 0; e < spec.n_expert; ++e) {
                const int32_t sl = ec.lookup_and_acquire(l, e, false);
                if (sl < 0) { continue; }
                ZWAAN_CHECK(nommap_model->gguf().read_tensor_slice(*td_g, static_cast<uint64_t>(e) * g_stride, g_stride, expected_g.data()).ok());
                ZWAAN_CHECK(nommap_model->gguf().read_tensor_slice(*td_d, static_cast<uint64_t>(e) * d_stride, d_stride, expected_d.data()).ok());
                const uint8_t * got_g = static_cast<const uint8_t *>(arena.gate->data) + static_cast<size_t>(sl) * g_stride;
                const uint8_t * got_d = static_cast<const uint8_t *>(arena.down->data) + static_cast<size_t>(sl) * d_stride;
                ZWAAN_CHECK(std::memcmp(got_g, expected_g.data(), g_stride) == 0);
                ZWAAN_CHECK(std::memcmp(got_d, expected_d.data(), d_stride) == 0);
                checked++;
            }
        }
        ZWAAN_CHECK(checked == 4);
    }

    // 2. High-churn concurrent LFU promoter stress under TSan & ASan/UBSan/LSan (P0-2, P0-3, P1-3, P2-3).
    {
        ExpertCache ec;
        ExpertCacheConfig cfg{};
        cfg.mode = ExpertCacheMode::Lfu;
        cfg.profile_path = prof_path;
        cfg.max_slots_cap = 4;
        cfg.lfu_decay = 0.85;
        cfg.lfu_cooldown_tokens = 0;
        cfg.lfu_hysteresis = 1.0;
        cfg.lfu_min_admit_score = 0.5;
        cfg.lfu_max_promos_per_tok = 4;
        cfg.force_null_events_for_test = true; // Force P2-3 null-event sync fallback path!
        ZWAAN_CHECK(ec.init(*nommap_model, cpu_dev, compute_be, cfg));
        ZWAAN_CHECK(ec.active() && ec.capacity() == 4);

        auto run_churn = [&](uint64_t step_start, uint64_t n_steps) {
            for (uint64_t step = step_start; step < step_start + n_steps; ++step) {
                ec.begin_decode_step(step);
                // Phase-shift hot working sets every 10 steps so LFU actively promotes and evicts.
                const int32_t base_e = static_cast<int32_t>(((step / 10u) % 4u) * 4u);
                for (int32_t l = 0; l < spec.n_layers; ++l) {
                    const int32_t e0 = (base_e + static_cast<int32_t>((step + static_cast<uint64_t>(l)) % 4u)) % static_cast<int32_t>(spec.n_expert);
                    const int32_t e1 = (base_e + static_cast<int32_t>((step + static_cast<uint64_t>(l) + 1u) % 4u)) % static_cast<int32_t>(spec.n_expert);
                    int32_t topk[2] = {e0, e1};
                    int32_t hit_slots[2] = {-1, -1};
                    int32_t n_hit = 0;
                    for (int j = 0; j < 2; ++j) {
                        const int32_t sl = ec.lookup_and_acquire(l, topk[j], true);
                        if (sl >= 0) { hit_slots[n_hit++] = sl; }
                    }
                    if (n_hit > 0) {
                        // Null event -> exercises fail-closed compute_backend_ synchronization fallback (P2-3).
                        ec.release_acquired_slots(hit_slots, n_hit, nullptr, step, true);
                    }
                    ec.observe_layer_decode(l, topk, 2, n_hit, step);
                }
                if ((step & 3u) == 0u) {
                    // Brief pacing simulates compute time so promoter_loop() actively overlaps
                    // concurrent completions with decode lookups and evictions.
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                if ((step & 7u) == 0u) {
                    verify_slot_invariants(ec, static_cast<uint32_t>(spec.n_layers),
                                           static_cast<uint32_t>(spec.n_expert), /*after_flush=*/false);
                }
            }
        };

        // 2a. 300-step high-churn stress -> zero duplicate slot ownership, zero accounting drift,
        //     and confirmed null-event compute sync fallback executions.
        run_churn(1, 300);
        ec.flush_promotions();
        verify_slot_invariants(ec, static_cast<uint32_t>(spec.n_layers),
                               static_cast<uint32_t>(spec.n_expert), /*after_flush=*/true);
        const auto st1 = ec.stats();
        std::printf("  [ec-runtime-lfu] enq=%llu done=%llu evict=%llu busy=%llu null_sync=%llu fail=%llu\n",
                    static_cast<unsigned long long>(st1.promotions_enqueued),
                    static_cast<unsigned long long>(st1.promotions_completed),
                    static_cast<unsigned long long>(st1.evictions),
                    static_cast<unsigned long long>(st1.promotions_skipped_busy),
                    static_cast<unsigned long long>(st1.null_event_sync_fallbacks),
                    static_cast<unsigned long long>(st1.promotions_failed));
        ZWAAN_CHECK(st1.promotions_completed >= 40);
        ZWAAN_CHECK(st1.evictions >= 30);
        ZWAAN_CHECK(st1.null_event_sync_fallbacks > 0);

        // 2b. Promotion failure injection rolls slot cleanly back to Free without breaking accounting.
        const uint64_t fail0 = ec.stats().promotions_failed;
        ec.set_fail_next_promo_for_test(true);
        run_churn(301, 20);
        ec.flush_promotions();
        verify_slot_invariants(ec, static_cast<uint32_t>(spec.n_layers),
                               static_cast<uint32_t>(spec.n_expert), /*after_flush=*/true);
        ZWAAN_CHECK(ec.stats().promotions_failed >= fail0 + 1);

        // 2c. Cancel + reset_cancel recovery (P1-3).
        ec.cancel_promotions();
        ZWAAN_CHECK(ec.is_cancelled());
        ec.flush_promotions();
        const uint64_t enq_c0 = ec.stats().promotions_enqueued;
        run_churn(321, 20);
        ec.flush_promotions();
        ZWAAN_CHECK(ec.stats().promotions_enqueued == enq_c0);

        ec.reset_cancel();
        ZWAAN_CHECK(!ec.is_cancelled());
        run_churn(341, 40);
        ec.flush_promotions();
        verify_slot_invariants(ec, static_cast<uint32_t>(spec.n_layers),
                               static_cast<uint32_t>(spec.n_expert), /*after_flush=*/true);
        ZWAAN_CHECK(ec.stats().promotions_enqueued > enq_c0);

        // 2d. Repeated resize_slots lifecycle: shrink -> grow -> 0 -> grow + arena_generation monotonicity (P0-3).
        const uint64_t gen0 = ec.arena_generation();
        std::string rerr;
        ZWAAN_CHECK(ec.resize_slots(2, &rerr));
        ZWAAN_CHECK(ec.active() && ec.capacity() == 2 && ec.arena_generation() > gen0);
        const uint64_t gen1 = ec.arena_generation();
        run_churn(381, 30);
        ec.flush_promotions();
        verify_slot_invariants(ec, static_cast<uint32_t>(spec.n_layers),
                               static_cast<uint32_t>(spec.n_expert), /*after_flush=*/true);

        ZWAAN_CHECK(ec.resize_slots(6, &rerr));
        ZWAAN_CHECK(ec.active() && ec.capacity() == 6 && ec.arena_generation() > gen1);
        const uint64_t gen2 = ec.arena_generation();
        run_churn(411, 30);
        ec.flush_promotions();
        verify_slot_invariants(ec, static_cast<uint32_t>(spec.n_layers),
                               static_cast<uint32_t>(spec.n_expert), /*after_flush=*/true);

        ZWAAN_CHECK(ec.resize_slots(0, &rerr));
        ZWAAN_CHECK(!ec.active() && ec.capacity() == 0 && ec.arena_generation() > gen2);
        const uint64_t gen3 = ec.arena_generation();

        ZWAAN_CHECK(ec.resize_slots(4, &rerr));
        ZWAAN_CHECK(ec.active() && ec.capacity() == 4 && ec.arena_generation() > gen3);
        run_churn(441, 30);
        ec.flush_promotions();
        verify_slot_invariants(ec, static_cast<uint32_t>(spec.n_layers),
                               static_cast<uint32_t>(spec.n_expert), /*after_flush=*/true);

        // 2e. Allocation failure on absurd resize fails closed cleanly without leaking or crashing.
        ZWAAN_CHECK(!ec.resize_slots(std::numeric_limits<uint32_t>::max() / 2u, &rerr));
        ZWAAN_CHECK(!ec.active() && ec.capacity() == 0);
        ZWAAN_CHECK(std::strcmp(ec.stats().status_reason, "resize_alloc_failed") == 0);

        // 2f. Teardown with active un-flushed promotion queue must not deadlock, leak, or race.
        ZWAAN_CHECK(ec.resize_slots(4, &rerr));
        ZWAAN_CHECK(ec.active());
        run_churn(471, 25);
        ec.destroy(); // intentionally without flush_promotions()!
        ZWAAN_CHECK(!ec.active() && ec.capacity() == 0);
    }

    ggml_backend_free(compute_be);
}

static void test_thread_ownership_and_cpu_split_runtime(const ScopedTempDir & tmp) {
    ggml_backend_dev_t cpu_dev = find_cpu_dev();
    ZWAAN_CHECK(cpu_dev != nullptr);
    const std::string gguf_path = tmp.file("tiny_olmoe.gguf");
    const std::string prof_path = tmp.file("tiny_olmoe.argetrc");

    // 1. ExpertCache sequential migration (OK) vs concurrent overlapping entry (fail-closed).
    {
        ggml_backend_t be = ggml_backend_dev_init(cpu_dev, nullptr);
        std::unique_ptr<NativeWeightModel> model;
        WeightMaterializeOptions wcfg{};
        wcfg.use_mmap = false; wcfg.n_gpu_layers = 0;
        ZWAAN_CHECK(NativeWeightModel::load(gguf_path, wcfg, model).ok);

        ExpertCache ec;
        ExpertCacheConfig ecfg{};
        ecfg.mode = ExpertCacheMode::Lfu;
        ecfg.profile_path = prof_path;
        ecfg.max_slots_cap = 4;
        ZWAAN_CHECK(ec.init(*model, cpu_dev, be, ecfg));
        ZWAAN_CHECK(ec.active() && ec.owner_violations() == 0);

        std::thread ta([&]() {
            ec.begin_decode_step(1);
            int32_t ids[2] = {0, 1};
            ec.observe_layer_decode(0, ids, 2, 0, 1);
        });
        ta.join();
        std::thread tb([&]() {
            ec.begin_decode_step(2);
            int32_t ids[2] = {1, 2};
            ec.observe_layer_decode(0, ids, 2, 0, 2);
        });
        tb.join();
        ZWAAN_CHECK(ec.owner_violations() == 0);

        std::atomic<bool> held{false};
        std::atomic<bool> release{false};
        std::thread holder([&]() {
            auto g = ec.acquire_decode_owner();
            ZWAAN_CHECK(static_cast<bool>(g));
            held.store(true, std::memory_order_release);
            while (!release.load(std::memory_order_acquire)) { std::this_thread::yield(); }
        });
        while (!held.load(std::memory_order_acquire)) { std::this_thread::yield(); }
        const uint64_t v0 = ec.owner_violations();
        ec.begin_decode_step(3);
        ZWAAN_CHECK(ec.lookup_and_acquire(0, 0, true) == -1);
        std::string rerr;
        ZWAAN_CHECK(!ec.resize_slots(2, &rerr));
        ZWAAN_CHECK(!ec.enforce_vram_reserve(&rerr));
        release.store(true, std::memory_order_release);
        holder.join();
        ZWAAN_CHECK(ec.owner_violations() >= v0 + 4);
        ZWAAN_CHECK(ec.stats().owner_violations == ec.owner_violations());
        ec.destroy();
        ggml_backend_free(be);
    }

    // 2. End-to-end CPU Qwen2Runner + MoESplitDecodeExecutor + ExpertCache (ASan/TSan-covered in CI).
    std::unique_ptr<NativeWeightModel> cpu_model;
    {
        WeightMaterializeOptions wcfg{};
        wcfg.use_mmap = false;
        wcfg.gpu_device = cpu_dev;
        wcfg.n_gpu_layers = 99;
        wcfg.offload_routed_experts = false;
        ZWAAN_CHECK(NativeWeightModel::load(gguf_path, wcfg, cpu_model).ok);
    }

    auto make_runner = [&](ExpertCacheMode mode, bool ov, std::unique_ptr<Qwen2Runner> & out) {
        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = 128; ccfg.n_ubatch = 64; ccfg.n_seq_max = 1;
        // Single GGML CPU compute thread avoids uninstrumented libgomp/pthread-barrier false positives
        // under TSan while keeping promoter_thread_ and SingleThreadOwner concurrency active.
        ccfg.n_threads = 1; ccfg.n_threads_batch = 1;
        ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = true; ccfg.attn_dispatch = AttentionDispatch::Standard;
        ccfg.op_offload_mode = OpOffloadMode::ForceOff;
        ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        ccfg.expert_cache.mode = mode;
        ccfg.expert_cache.profile_path = prof_path;
        ccfg.expert_cache.max_slots_cap = 4;
        ccfg.expert_cache.overlap_cpu_gpu = ov;
        ccfg.expert_cache.vram_reserve_bytes = 64ULL << 20;
        ZWAAN_CHECK(Qwen2Runner::create(*cpu_model, ccfg, out).ok());
    };

    const int32_t prompt[6] = {1, 2, 3, 4, 5, 6};
    std::unique_ptr<Qwen2Runner> ref, cand;
    make_runner(ExpertCacheMode::Off, false, ref);
    make_runner(ExpertCacheMode::Lfu, true, cand);
    if (!cand->expert_cache() || !cand->expert_cache()->active() || !cand->split_executor()) {
        std::puts("  [cpu-split-runtime] skipped (CPU backend reported insufficient free memory for ExpertCache)");
        return;
    }

    // 2a. Split-decode parity vs Off on CPU.
    ZWAAN_CHECK(ref->eval_tokens(prompt, 6, 0, true).ok());
    ZWAAN_CHECK(cand->eval_tokens(prompt, 6, 0, true).ok());
    int32_t tok = 0;
    ZWAAN_CHECK(ref->sample_greedy(-1, tok).ok());
    ZWAAN_CHECK(ref->eval_tokens(&tok, 1, 6, true).ok());
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 6, true).ok());
    const float * rlg = ref->logits_data(-1);
    const float * clg = cand->logits_data(-1);
    ZWAAN_CHECK(rlg && clg);
    double max_abs = 0.0;
    for (int32_t i = 0; i < ref->vocab_size(); ++i) {
        ZWAAN_CHECK(std::isfinite(clg[i]));
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(rlg[i]) - static_cast<double>(clg[i])));
    }
    ZWAAN_CHECK(max_abs <= 1e-3);
    ZWAAN_CHECK(cand->split_executor()->static_graphs_prebound() &&
                cand->split_executor()->cpu_graphs_prebound() &&
                cand->split_executor()->pre_moe_graphs_prebound());

    // 2b. Static rebuild failure after resize -> safe monolithic fallback (0 IO bytes) -> recovery on next resize.
    std::string rerr;
    ZWAAN_CHECK(cand->expert_cache()->resize_slots(2, &rerr));
    cand->split_executor()->set_fail_next_static_rebuild_for_test(true);
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 7, true).ok());
    ZWAAN_CHECK(!cand->split_executor()->ready() && cand->split_executor()->io_vram_bytes() == 0);
    ZWAAN_CHECK(!cand->split_executor()->has_buffers() && !cand->split_executor()->cpu_pin_aliased() &&
                !cand->split_executor()->pre_moe_graphs_prebound() &&
                !cand->split_executor()->static_graphs_prebound() &&
                !cand->split_executor()->cpu_graphs_prebound());
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 8, true).ok());
    ZWAAN_CHECK(!cand->split_executor()->ready()); // no thrashing at same generation
    ZWAAN_CHECK(cand->expert_cache()->resize_slots(4, &rerr));
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 9, true).ok());
    ZWAAN_CHECK(cand->split_executor()->ready() && cand->split_executor()->io_vram_bytes() > 0);
    ZWAAN_CHECK(cand->split_executor()->has_buffers() &&
                cand->split_executor()->static_graphs_prebound() &&
                cand->split_executor()->pre_moe_graphs_prebound());
    ZWAAN_CHECK(cand->split_executor()->built_arena_generation() == cand->expert_cache()->arena_generation());

    // 2c. resize_slots(0) releases split-exec buffers; explicit regrowth reacquires them.
    ZWAAN_CHECK(cand->expert_cache()->resize_slots(0, &rerr));
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 10, true).ok());
    ZWAAN_CHECK(!cand->split_executor()->ready() && cand->split_executor()->io_vram_bytes() == 0);
    ZWAAN_CHECK(!cand->split_executor()->has_buffers() && !cand->split_executor()->cpu_pin_aliased() &&
                !cand->split_executor()->pre_moe_graphs_prebound() &&
                !cand->split_executor()->static_graphs_prebound() &&
                !cand->split_executor()->cpu_graphs_prebound());
    ZWAAN_CHECK(cand->expert_cache()->resize_slots(4, &rerr));
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 11, true).ok());
    ZWAAN_CHECK(cand->split_executor()->ready() && cand->split_executor()->io_vram_bytes() > 0);
    ZWAAN_CHECK(cand->split_executor()->has_buffers() &&
                cand->split_executor()->static_graphs_prebound() &&
                cand->split_executor()->pre_moe_graphs_prebound());

    // 2d. Mid-step failure after layer 0 KV write: append rolls back cleanly, overwrite invalidates.
    const int32_t used_before = cand->kv_n_used();
    cand->split_executor()->set_fail_midstep_layer_for_test(0);
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 12, true).status == ExecStatus::InternalError);
    ZWAAN_CHECK(!cand->is_invalid() && cand->kv_n_used() == used_before);
    for (uint32_t s = 0; s < cand->expert_cache()->capacity(); ++s) {
        ZWAAN_CHECK(cand->expert_cache()->slot_refcount(s) == 0);
    }
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 12, true).ok());

    // 2e. Sequential thread migration (OK) + concurrent overlapping entry on Qwen2Runner (fail-closed).
    std::thread t_mig([&]() { ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 13, true).ok()); });
    t_mig.join();
    ZWAAN_CHECK(cand->owner_violations() == 0);

    std::atomic<bool> in_obs{false};
    std::atomic<bool> obs_done{false};
    cand->set_node_observer([&](const std::string &, const ggml_tensor *) {
        bool exp = false;
        if (in_obs.compare_exchange_strong(exp, true, std::memory_order_acq_rel)) {
            while (!obs_done.load(std::memory_order_acquire)) { std::this_thread::yield(); }
        }
    });
    std::thread t_eval([&]() { ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 14, true).ok()); });
    while (!in_obs.load(std::memory_order_acquire)) { std::this_thread::yield(); }
    const uint64_t rv0 = cand->owner_violations();
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 15, true).status == ExecStatus::InternalError);
    ZWAAN_CHECK(cand->reset().status == ExecStatus::InternalError);
    obs_done.store(true, std::memory_order_release);
    t_eval.join();
    cand->set_node_observer({});
    ZWAAN_CHECK(cand->owner_violations() >= rv0 + 2);

    // Overwrite mid-step failure must invalidate context cleanly.
    cand->split_executor()->set_fail_midstep_layer_for_test(0);
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 0, true).status == ExecStatus::InternalError);
    ZWAAN_CHECK(cand->is_invalid() && cand->stats().context_invalid);
    ZWAAN_CHECK(cand->eval_tokens(&tok, 1, 15, true).status == ExecStatus::ContextInvalid);
    std::printf("  [cpu-split-runtime] parity=%.2e rebuild_fail/release/regrowth/midstep/owner OK\n", max_abs);
}

#include "test_zwaan_expert_cache_b2.inl"
#include "test_zwaan_expert_cache_b4.inl"

static void test_prebound_buft_allowlist() {
    const char * kPos[] = {"CPU", "CUDA0", "ROCm0", "MTL0", "Metal", "Vulkan0"};
    for (const char * n : kPos) { ZWAAN_CHECK(is_prebound_gallocr_buft_name(n)); }
    const char * kNeg[] = {
        nullptr, "", "Meta", "Meta0", "OpenCL", "OpenCL_CPU", "SYCL0", "SYCL_CUDA",
        "Meta_CPU", "CUDA_Host", "ROCm_Host", "Vulkan_Host", "ZDNN", "Unknown"
    };
    for (const char * n : kNeg) { ZWAAN_CHECK(!is_prebound_gallocr_buft_name(n)); }
    std::puts("  [prebound-buft-allowlist] 6 positive + 14 negative OK");
}

int main() {
    ScopedTempDir tmp;
    test_budget_admission();
    test_host_pressure_separation();
    test_prebound_buft_allowlist();
    test_argetrc_loader(tmp);
    test_production_expert_cache_runtime(tmp);
    test_thread_ownership_and_cpu_split_runtime(tmp);
    test_b2_meta_controller_and_traces(tmp);
    test_b4_d11_sequence_boundary(tmp);
    std::puts("ALL Z6.2 EXPERT CACHE UNIT & RUNTIME CONCURRENCY TESTS PASSED");
    return 0;
}
