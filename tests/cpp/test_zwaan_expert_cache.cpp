// Standalone unit tests for Z6.2 ExpertCacheBudget admission and ARGETRC v1 profile loader.
// Zero llama.cpp / GPU runtime required.
#include "zwaan_expert_cache.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace zwaan::native;

static void test_budget_admission() {
    constexpr uint64_t MiB = 1ULL << 20;
    constexpr uint64_t EXP = 3345412ULL; // Gemma-4-26B Q4_0 exact single expert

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
        assert(b.admitted_slots > 450 && b.admitted_slots < 560);
        assert(std::strcmp(b.reason, "admitted") == 0);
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
        assert(b.admitted_slots > 380 && b.admitted_slots < 430);
    }
    // CRITICAL host pressure fails closed to 0
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes     = 2048ULL * MiB;
        in.single_expert_bytes = EXP;
        in.total_model_experts = 3840;
        in.host_pressure       = ZWAAN_PRESSURE_CRITICAL;
        const auto b = compute_expert_cache_budget(in);
        assert(b.admitted_slots == 0);
        assert(std::strcmp(b.reason, "host_pressure_critical") == 0);
    }
    // Insufficient VRAM & overflow fail closed to 0
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes         = 300ULL * MiB;
        in.vram_reserve_bytes      = 256ULL * MiB;
        in.kv_growth_reserve_bytes = 100ULL * MiB;
        in.single_expert_bytes     = EXP;
        in.total_model_experts     = 3840;
        assert(compute_expert_cache_budget(in).admitted_slots == 0);
        in.free_vram_bytes         = 500ULL * MiB;
        in.extra_ws_reserved_bytes = UINT64_MAX - 10ULL;
        assert(compute_expert_cache_budget(in).admitted_slots == 0);
    }
    // User cap & model expert count cap
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes     = 8192ULL * MiB;
        in.single_expert_bytes = EXP;
        in.total_model_experts = 64;
        in.max_slots_cap       = 32;
        const auto b = compute_expert_cache_budget(in);
        assert(b.admitted_slots == 32 && std::strcmp(b.reason, "capped_by_user") == 0);
        in.max_slots_cap = 0;
        assert(compute_expert_cache_budget(in).admitted_slots == 64);
    }
    // Below one slot
    {
        ExpertCacheBudgetInput in{};
        in.free_vram_bytes     = 258ULL * MiB;
        in.vram_reserve_bytes  = 256ULL * MiB;
        in.single_expert_bytes = EXP;
        in.total_model_experts = 100;
        const auto b = compute_expert_cache_budget(in);
        assert(b.admitted_slots == 0 && std::strcmp(b.reason, "below_one_slot") == 0);
    }
}

static void test_argetrc_loader() {
    const std::string path = "/tmp/test_z62_argetrc.bin";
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
    assert(ring.write_argetrc_v1(path, 2, 8, 2, "3eca3b8f6d7baf21"));

    ArgetrcProfile prof{};
    std::string err;
    assert(load_argetrc_v1_profile(path, 2, 8, "3eca3b8f", prof, &err));
    assert(prof.decode_records == 2);
    assert(prof.ranked_global[0].first == 0 && prof.ranked_global[0].second == 3);
    assert(prof.counts[0 * 8 + 3] == 2);
    assert(prof.counts[1 * 8 + 5] == 0); // prefill ignored for decode ranking

    // Fingerprint mismatch fails closed
    assert(!load_argetrc_v1_profile(path, 2, 8, "deadbeef", prof, &err));
    // Layer count mismatch fails closed
    assert(!load_argetrc_v1_profile(path, 4, 8, "", prof, &err));
    std::remove(path.c_str());
}

int main() {
    test_budget_admission();
    test_argetrc_loader();
    std::puts("ALL Z6.2 EXPERT CACHE UNIT TESTS PASSED");
    return 0;
}
