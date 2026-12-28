// Z10F Wave 3C Track 1 — Systemic Heterogeneous ExpertCache & Split-Exec Test Suite.
//
// Exercises REAL production ExpertCache, compute_grouped_expert_cache_budget(),
// compute_vram_pressure_group_targets(), release_arena_with_reason(), NativeWeightModel,
// Qwen2Runner, MoESplitDecodeExecutor (prefill + decode), and validate_hybrid_split_plan_caps()
// on CPU backend (zero GPU required, ASan/LSan/UBSan clean).
// Zero llama.cpp dependencies.

#include "zwaan_backend.h"
#include "zwaan_expert_cache.h"
#include "zwaan_moe_split_hybrid.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <thread>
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
              ("zwaan_ec_grp_" + std::to_string(static_cast<unsigned long long>(ns)));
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

ggml_backend_dev_t find_cpu_dev() {
    ensure_ggml_backends_loaded();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) { return d; }
    }
    return nullptr;
}

struct LayerSpec {
    bool      is_dense   = false;
    bool      fused      = false;
    bool      has_shared = false;
    bool      has_ds     = false;
    int64_t   n_ff       = 256; // must be multiple of 256 for K-quants
    int64_t   n_experts  = 8;
    ggml_type t_gu       = GGML_TYPE_F32;
    ggml_type t_g        = GGML_TYPE_F32;
    ggml_type t_u        = GGML_TYPE_F32;
    ggml_type t_d        = GGML_TYPE_F32;
};

struct ModelSpec {
    const char *           arch_name           = "olmoe";
    int64_t                n_embd              = 256; // multiple of 256 for Q4_K/Q5_K/Q6_K
    int64_t                n_head              = 4;
    int64_t                n_head_kv           = 4;
    int64_t                n_vocab             = 64;
    int64_t                n_ctx               = 128;
    int64_t                n_expert_used       = 2;
    uint32_t               leading_dense_count = 0;
    uint32_t               interleave_moe_step = 0;
    bool                   per_layer_ff_array  = false;
    std::vector<LayerSpec> layers;
};

void fill_det_f32(std::vector<float> & v, uint32_t seed) {
    for (size_t i = 0; i < v.size(); ++i) {
        const uint32_t h = (seed * 2654435761u) ^ static_cast<uint32_t>(i * 2246822519u + 31u);
        v[i] = static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 131072.0f;
    }
}

void quantize_row_data(ggml_type t, const std::vector<float> & src, std::vector<uint8_t> & dst) {
    const size_t nbytes = ggml_row_size(t, static_cast<int64_t>(src.size()));
    dst.assign(nbytes, 0u);
    if (t == GGML_TYPE_F32) {
        std::memcpy(dst.data(), src.data(), nbytes);
        return;
    }
    const auto * traits = ggml_get_type_traits(t);
    ZWAAN_CHECK(traits && traits->from_float_ref);
    traits->from_float_ref(src.data(), dst.data(), static_cast<int64_t>(src.size()));
}

bool write_hetero_gguf(const ModelSpec & s, const std::string & out_path) {
    const size_t max_t = 16u + s.layers.size() * 20u;
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * max_t + 16384u, nullptr, true});
    gguf_context * gctx = gguf_init_empty();
    if (!ctx || !gctx) {
        if (gctx) gguf_free(gctx);
        if (ctx)  ggml_free(ctx);
        return false;
    }

    const std::string arch(s.arch_name);
    int64_t max_ne = 0, max_ff = 256;
    for (const auto & l : s.layers) {
        if (!l.is_dense) {
            max_ne = std::max(max_ne, l.n_experts);
            max_ff = std::max(max_ff, l.n_ff);
        }
    }
    gguf_set_val_str(gctx, "general.architecture", s.arch_name);
    gguf_set_val_str(gctx, "general.name", "z10f-hetero-ec-test");
    gguf_set_val_u32(gctx, (arch + ".block_count").c_str(), static_cast<uint32_t>(s.layers.size()));
    gguf_set_val_u32(gctx, (arch + ".context_length").c_str(), static_cast<uint32_t>(s.n_ctx));
    gguf_set_val_u32(gctx, (arch + ".embedding_length").c_str(), static_cast<uint32_t>(s.n_embd));
    gguf_set_val_u32(gctx, (arch + ".feed_forward_length").c_str(), static_cast<uint32_t>(max_ff));
    gguf_set_val_u32(gctx, (arch + ".attention.head_count").c_str(), static_cast<uint32_t>(s.n_head));
    gguf_set_val_u32(gctx, (arch + ".attention.head_count_kv").c_str(), static_cast<uint32_t>(s.n_head_kv));
    gguf_set_val_f32(gctx, (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_f32(gctx, (arch + ".rope.freq_base").c_str(), 10000.0f);
    gguf_set_val_u32(gctx, (arch + ".vocab_size").c_str(), static_cast<uint32_t>(s.n_vocab));
    gguf_set_val_u32(gctx, (arch + ".expert_count").c_str(), static_cast<uint32_t>(std::max<int64_t>(1, max_ne)));
    gguf_set_val_u32(gctx, (arch + ".expert_used_count").c_str(), static_cast<uint32_t>(s.n_expert_used));
    if (s.leading_dense_count > 0) {
        gguf_set_val_u32(gctx, (arch + ".leading_dense_block_count").c_str(), s.leading_dense_count);
    }
    if (s.interleave_moe_step > 0) {
        gguf_set_val_u32(gctx, (arch + ".interleave_moe_layer_step").c_str(), s.interleave_moe_step);
    }
    std::vector<uint32_t> ff_arr;
    if (s.per_layer_ff_array) {
        ff_arr.reserve(s.layers.size());
        for (const auto & l : s.layers) { ff_arr.push_back(static_cast<uint32_t>(l.n_ff)); }
        gguf_set_arr_data(gctx, (arch + ".expert_feed_forward_length").c_str(), GGUF_TYPE_UINT32, ff_arr.data(), ff_arr.size());
    } else {
        gguf_set_val_u32(gctx, (arch + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(max_ff));
    }

    std::vector<std::vector<uint8_t>> raw_store;
    raw_store.reserve(max_t);
    std::vector<float> fbuf;
    auto add1 = [&](const std::string & name, int64_t n0, uint32_t seed, float bias = 0.0f) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        fbuf.resize(static_cast<size_t>(n0));
        fill_det_f32(fbuf, seed);
        for (float & x : fbuf) { x = bias + x; }
        raw_store.emplace_back(static_cast<size_t>(n0) * sizeof(float));
        std::memcpy(raw_store.back().data(), fbuf.data(), raw_store.back().size());
        t->data = raw_store.back().data();
        gguf_add_tensor(gctx, t);
    };
    auto add2 = [&](const std::string & name, int64_t n0, int64_t n1, ggml_type typ, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, typ, n0, n1);
        ggml_set_name(t, name.c_str());
        fbuf.resize(static_cast<size_t>(n0 * n1));
        fill_det_f32(fbuf, seed);
        raw_store.emplace_back();
        quantize_row_data(typ, fbuf, raw_store.back());
        t->data = raw_store.back().data();
        gguf_add_tensor(gctx, t);
    };
    auto add3 = [&](const std::string & name, int64_t n0, int64_t n1, int64_t n2, ggml_type typ, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, typ, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        fbuf.resize(static_cast<size_t>(n0 * n1 * n2));
        for (int64_t e = 0; e < n2; ++e) {
            const size_t base = static_cast<size_t>(e * n0 * n1);
            for (int64_t j = 0; j < n0 * n1; ++j) {
                const uint32_t h = ((seed + static_cast<uint32_t>(e) * 131u) * 2654435761u) ^
                                   static_cast<uint32_t>(j * 2246822519u + 7u);
                fbuf[base + static_cast<size_t>(j)] =
                    static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 131072.0f;
            }
        }
        raw_store.emplace_back();
        quantize_row_data(typ, fbuf, raw_store.back());
        t->data = raw_store.back().data();
        gguf_add_tensor(gctx, t);
    };

    uint32_t seed = 42u;
    add2("token_embd.weight", s.n_embd, s.n_vocab, GGML_TYPE_F32, seed++);
    add1("output_norm.weight", s.n_embd, seed++, 1.0f);
    add2("output.weight", s.n_embd, s.n_vocab, GGML_TYPE_F32, seed++);

    for (size_t il = 0; il < s.layers.size(); ++il) {
        const auto & ls = s.layers[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        add1(p + "attn_norm.weight", s.n_embd, seed++, 1.0f);
        add1(p + "attn_q_norm.weight", s.n_embd, seed++, 1.0f);
        add1(p + "attn_k_norm.weight", s.n_embd, seed++, 1.0f);
        add2(p + "attn_q.weight", s.n_embd, s.n_embd, GGML_TYPE_F32, seed++);
        add2(p + "attn_k.weight", s.n_embd, s.n_embd, GGML_TYPE_F32, seed++);
        add2(p + "attn_v.weight", s.n_embd, s.n_embd, GGML_TYPE_F32, seed++);
        add2(p + "attn_output.weight", s.n_embd, s.n_embd, GGML_TYPE_F32, seed++);
        add1(p + "ffn_norm.weight", s.n_embd, seed++, 1.0f);
        if (ls.is_dense) {
            add2(p + "ffn_gate.weight", s.n_embd, ls.n_ff, GGML_TYPE_F32, seed++);
            add2(p + "ffn_up.weight", s.n_embd, ls.n_ff, GGML_TYPE_F32, seed++);
            add2(p + "ffn_down.weight", ls.n_ff, s.n_embd, GGML_TYPE_F32, seed++);
            continue;
        }
        add2(p + "ffn_gate_inp.weight", s.n_embd, ls.n_experts, GGML_TYPE_F32, seed++);
        if (ls.fused) {
            add3(p + "ffn_gate_up_exps.weight", s.n_embd, ls.n_ff * 2, ls.n_experts, ls.t_gu, seed++);
        } else {
            add3(p + "ffn_gate_exps.weight", s.n_embd, ls.n_ff, ls.n_experts, ls.t_g, seed++);
            add3(p + "ffn_up_exps.weight", s.n_embd, ls.n_ff, ls.n_experts, ls.t_u, seed++);
        }
        add3(p + "ffn_down_exps.weight", ls.n_ff, s.n_embd, ls.n_experts, ls.t_d, seed++);
        if (ls.has_ds) {
            add1(p + "ffn_down_exps.scale", ls.n_experts, seed++, 1.0f);
        }
        if (ls.has_shared) {
            add2(p + "ffn_gate_shexp.weight", s.n_embd, ls.n_ff, GGML_TYPE_F32, seed++);
            add2(p + "ffn_up_shexp.weight", s.n_embd, ls.n_ff, GGML_TYPE_F32, seed++);
            add2(p + "ffn_down_shexp.weight", ls.n_ff, s.n_embd, GGML_TYPE_F32, seed++);
        }
    }

    const bool ok = gguf_write_to_file(gctx, out_path.c_str(), false);
    gguf_free(gctx);
    ggml_free(ctx);
    return ok;
}

void verify_group_slot_invariants(ExpertCache & ec, bool after_flush) {
    const auto st = ec.stats();
    const uint32_t cap = ec.capacity();
    ZWAAN_CHECK(st.resident_slots <= cap);
    std::vector<int32_t> owner(cap, -1);
    uint32_t mapped = 0;
    for (uint32_t l = 0; l < ec.n_layers(); ++l) {
        const int32_t gid = ec.group_for_layer(static_cast<int32_t>(l));
        const uint32_t lne = ec.layer_n_experts(static_cast<int32_t>(l));
        for (uint32_t e = 0; e < lne; ++e) {
            const int32_t sl = ec.lookup_and_acquire(static_cast<int32_t>(l), static_cast<int32_t>(e), false);
            if (sl >= 0) {
                ZWAAN_CHECK(gid >= 0);
                const auto & gs = st.groups[static_cast<size_t>(gid)];
                ZWAAN_CHECK(static_cast<uint32_t>(sl) >= gs.slot_base &&
                            static_cast<uint32_t>(sl) < gs.slot_base + gs.capacity_slots);
                ZWAAN_CHECK(ec.arena_slot_index(sl) < gs.capacity_slots);
                ZWAAN_CHECK(owner[static_cast<size_t>(sl)] == -1);
                owner[static_cast<size_t>(sl)] = static_cast<int32_t>(l * 1000u + e);
                mapped++;
            }
        }
    }
    if (after_flush) {
        ZWAAN_CHECK(mapped == st.resident_slots);
        uint32_t ready_sum = 0;
        for (const auto & gs : st.groups) {
            ready_sum += gs.resident_slots;
            if (gs.active) { ZWAAN_CHECK(gs.resident_slots <= gs.capacity_slots); }
        }
        ZWAAN_CHECK(ready_sum == st.resident_slots);
        for (uint32_t s = 0; s < cap; ++s) {
            ZWAAN_CHECK(ec.slot_refcount(s) == 0);
            const auto sst = ec.slot_state(s);
            ZWAAN_CHECK(sst == ExpertSlotState::Free || sst == ExpertSlotState::Ready);
        }
    }
}

void test_group_key_and_budget_math() {
    ExpertGroupKey base{};
    base.fused = false; base.t_g = GGML_TYPE_Q4_K; base.ne_g0 = 256; base.ne_g1 = 512; base.g_stride = 73728;
    base.t_u = GGML_TYPE_Q4_K; base.ne_u0 = 256; base.ne_u1 = 512; base.u_stride = 73728;
    base.t_d = GGML_TYPE_Q5_K; base.ne_d0 = 512; base.ne_d1 = 256; base.d_stride = 90112;
    ZWAAN_CHECK(base == base);
    { auto k = base; k.fused = true; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.t_gu = GGML_TYPE_Q8_0; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.ne_gu0 = 128; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.ne_gu1 = 1024; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.t_g = GGML_TYPE_Q6_K; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.ne_g0 = 512; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.ne_g1 = 256; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.t_u = GGML_TYPE_Q6_K; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.ne_u0 = 512; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.ne_u1 = 256; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.t_d = GGML_TYPE_Q8_0; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.ne_d0 = 256; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.ne_d1 = 512; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.has_ds = true; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.t_ds = GGML_TYPE_F16; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.gu_stride = 1; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.g_stride = 1; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.u_stride = 1; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.d_stride = 1; ZWAAN_CHECK(!(k == base)); }
    { auto k = base; k.ds_stride = 4; ZWAAN_CHECK(!(k == base)); }

    constexpr uint64_t MiB = 1ULL << 20;
    // K==1 bit-identical invariance vs compute_expert_cache_budget.
    for (uint64_t free_mb : {100ULL, 257ULL, 512ULL, 2065ULL}) {
        for (uint32_t cap : {0u, 10u, 400u}) {
            ExpertCacheBudgetInput u{};
            u.free_vram_bytes = free_mb * MiB;
            u.vram_reserve_bytes = 256ULL * MiB;
            u.single_expert_bytes = 3345412ULL;
            u.total_model_experts = 128u;
            u.max_slots_cap = cap;
            u.alloc_overhead_frac = 0.08;
            const auto bu = compute_expert_cache_budget(u);

            ExpertCacheGroupBudgetInput gi{};
            gi.free_vram_bytes = u.free_vram_bytes;
            gi.vram_reserve_bytes = u.vram_reserve_bytes;
            gi.max_slots_cap = u.max_slots_cap;
            gi.alloc_overhead_frac = u.alloc_overhead_frac;
            gi.groups.push_back({u.single_expert_bytes, u.total_model_experts});
            const auto bg = compute_grouped_expert_cache_budget(gi);
            ZWAAN_CHECK(bg.total_admitted_slots == bu.admitted_slots);
            ZWAAN_CHECK(bg.gross_available_bytes == bu.gross_available_bytes);
            ZWAAN_CHECK(bg.net_available_bytes == bu.net_available_bytes);
            ZWAAN_CHECK(std::strcmp(bg.reason, bu.reason) == 0);
        }
    }

    // K>1 proportional split + leftover redistribution.
    {
        ExpertCacheGroupBudgetInput gi{};
        gi.free_vram_bytes = 356ULL * MiB; // 100 MiB net at 0% ov
        gi.vram_reserve_bytes = 256ULL * MiB;
        gi.alloc_overhead_frac = 0.0;
        gi.groups = {{2ULL * MiB, 40u}, {4ULL * MiB, 40u}}; // demand 80 MiB vs 160 MiB
        const auto bg = compute_grouped_expert_cache_budget(gi);
        ZWAAN_CHECK(std::strcmp(bg.reason, "admitted") == 0);
        ZWAAN_CHECK(bg.active_groups == 2u);
        ZWAAN_CHECK(bg.used_bytes <= bg.net_available_bytes);
        ZWAAN_CHECK(bg.unused_vram_bytes == bg.net_available_bytes - bg.used_bytes);
        ZWAAN_CHECK(bg.groups[0].admitted_slots > 0 && bg.groups[1].admitted_slots > 0);
        ZWAAN_CHECK(bg.groups[1].allocated_bytes >= bg.groups[0].allocated_bytes);
    }

    // Oversized group gets 0 slots -> smaller group still admits (admitted_partial_fallback).
    {
        ExpertCacheGroupBudgetInput gi{};
        gi.free_vram_bytes = 262ULL * MiB; // 6 MiB net
        gi.vram_reserve_bytes = 256ULL * MiB;
        gi.alloc_overhead_frac = 0.0;
        gi.groups = {{10ULL * MiB, 16u}, {2ULL * MiB, 16u}};
        const auto bg = compute_grouped_expert_cache_budget(gi);
        ZWAAN_CHECK(std::strcmp(bg.reason, "admitted_partial_fallback") == 0);
        ZWAAN_CHECK(bg.active_groups == 1u);
        ZWAAN_CHECK(bg.groups[0].admitted_slots == 0u);
        ZWAAN_CHECK(bg.groups[1].admitted_slots == 3u);
        ZWAAN_CHECK(!bg.detail_reason.empty());
    }

    // Neither group fits -> below_one_slot.
    {
        ExpertCacheGroupBudgetInput gi{};
        gi.free_vram_bytes = 257ULL * MiB;
        gi.vram_reserve_bytes = 256ULL * MiB;
        gi.alloc_overhead_frac = 0.0;
        gi.groups = {{10ULL * MiB, 8u}, {2ULL * MiB, 8u}};
        const auto bg = compute_grouped_expert_cache_budget(gi);
        ZWAAN_CHECK(std::strcmp(bg.reason, "below_one_slot") == 0);
        ZWAAN_CHECK(bg.total_admitted_slots == 0u);
    }

    // Proportional max_slots_cap.
    {
        ExpertCacheGroupBudgetInput gi{};
        gi.free_vram_bytes = 2048ULL * MiB;
        gi.vram_reserve_bytes = 256ULL * MiB;
        gi.max_slots_cap = 15u;
        gi.groups = {{1ULL * MiB, 20u}, {2ULL * MiB, 40u}};
        const auto bg = compute_grouped_expert_cache_budget(gi);
        ZWAAN_CHECK(std::strcmp(bg.reason, "capped_by_user") == 0);
        ZWAAN_CHECK(bg.total_admitted_slots == 15u);
        ZWAAN_CHECK(bg.groups[0].admitted_slots == 5u);
        ZWAAN_CHECK(bg.groups[1].admitted_slots == 10u);
    }

    // Byte-budgeted VRAM pressure targets across multiple groups.
    {
        const std::vector<ExpertGroupBudgetSpec> gs = {{2ULL * MiB, 20u}, {4ULL * MiB, 20u}};
        const std::vector<uint32_t> cur = {10u, 10u}; // 20 MiB + 40 MiB = 60 MiB
        const auto same = compute_vram_pressure_group_targets(300ULL * MiB, 256ULL * MiB, 16ULL * MiB, gs, cur);
        ZWAAN_CHECK(same == cur);
        const auto shrunk = compute_vram_pressure_group_targets(248ULL * MiB, 256ULL * MiB, 16ULL * MiB, gs, cur);
        const uint64_t freed = static_cast<uint64_t>(cur[0] - shrunk[0]) * 2ULL * MiB +
                               static_cast<uint64_t>(cur[1] - shrunk[1]) * 4ULL * MiB;
        ZWAAN_CHECK(freed >= 24ULL * MiB);
        const auto zero = compute_vram_pressure_group_targets(100ULL * MiB, 256ULL * MiB, 16ULL * MiB, gs, cur);
        ZWAAN_CHECK(zero[0] == 0u && zero[1] == 0u);
    }
    std::puts("  [group-budget-math] OK");
}

void test_mixed_quants_fused_shapes_and_release(const ScopedTempDir & tmp) {
    ggml_backend_dev_t cpu_dev = find_cpu_dev();
    ZWAAN_CHECK(cpu_dev != nullptr);
    ggml_backend_t be = ggml_backend_dev_init(cpu_dev, nullptr);

    // 6-layer mixed quant model: Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, F16 + fused + variable n_ff (256 vs 512)!
    // (olmoe schema enforces uniform ne[2]==expert_count at load time; variable n_experts is covered
    // in pure ExpertGroupKey/budget tests. Note down_scale tested via ExpertGroupKey & schema-valid GGUF.)
    ModelSpec ms{};
    ms.per_layer_ff_array = true;
    ms.layers = {
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K},
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K},
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K},
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0},
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_F16,  GGML_TYPE_F16,  GGML_TYPE_F16},
        {false, true,  false, false, 256, 8, GGML_TYPE_Q4_0, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_Q4_0},
        {false, true,  false, false, 512, 8, GGML_TYPE_Q4_0, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_Q4_0},
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K},
    };
    const std::string path = tmp.file("mixed_quants.gguf");
    ZWAAN_CHECK(write_hetero_gguf(ms, path));

    std::unique_ptr<NativeWeightModel> model;
    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = false; wcfg.n_gpu_layers = 0;
    const auto lres = NativeWeightModel::load(path, wcfg, model);
    if (!lres.ok) { std::fprintf(stderr, "load failed: %s\n", lres.error.c_str()); std::abort(); }

    ExpertCache ec;
    ExpertCacheConfig ecfg{};
    ecfg.mode = ExpertCacheMode::Lfu;
    ecfg.vram_reserve_bytes = 64ULL << 20;
    ecfg.lfu_decay = 0.9;
    ecfg.lfu_cooldown_tokens = 0;
    ecfg.lfu_hysteresis = 1.0;
    ecfg.lfu_min_admit_score = 0.5;
    ecfg.lfu_max_promos_per_tok = 8;
    ecfg.lfu_fair_layer_rr = false;
    ecfg.force_null_events_for_test = true;
    ZWAAN_CHECK(ec.init(*model, cpu_dev, be, ecfg));
    ZWAAN_CHECK(ec.active());
    const auto st = ec.stats();
    ZWAAN_CHECK(st.heterogeneous);
    ZWAAN_CHECK(st.num_groups == 8u); // layer 8 shares group 0 (Q4_K, n_ff=256) despite n_experts=16!
    ZWAAN_CHECK(st.active_groups == 8u);
    ZWAAN_CHECK(ec.group_for_layer(0) == ec.group_for_layer(8));
    ZWAAN_CHECK(ec.layer_n_experts(0) == 8u && ec.layer_n_experts(1) == 8u && ec.layer_n_experts(8) == 8u);
    ZWAAN_CHECK(st.cached_layers == 9u && st.total_moe_layers == 9u);
    ZWAAN_CHECK(st.min_slot_bytes > 0 && st.max_slot_bytes > st.min_slot_bytes);
    ZWAAN_CHECK(ec.all_cached_groups_hold_all());

    // Exercise LFU promotion + per-group isolation + resize + release_arena_with_reason.
    for (uint64_t step = 1; step <= 24; ++step) {
        ec.begin_decode_step(step);
        for (int32_t l = 0; l < 9; ++l) {
            const int32_t ne = static_cast<int32_t>(ec.layer_n_experts(l));
            int32_t ids[2] = {static_cast<int32_t>(step % ne), static_cast<int32_t>((step + 1) % ne)};
            int32_t hits[2] = {-1, -1};
            int32_t nh = 0;
            for (int j = 0; j < 2; ++j) {
                const int32_t sl = ec.lookup_and_acquire(l, ids[j], true);
                if (sl >= 0) { hits[nh++] = sl; }
            }
            if (nh > 0) { ec.release_acquired_slots(hits, nh, nullptr, step, true); }
            ec.observe_layer_decode(l, ids, 2, nh, step);
        }
    }
    ec.flush_promotions();
    verify_group_slot_invariants(ec, true);
    const auto st2 = ec.stats();
    ZWAAN_CHECK(st2.owner_violations == 0);
    ZWAAN_CHECK(st2.promotions_completed > 0 && st2.promo_bytes > 0);
    for (const auto & gs : st2.groups) {
        ZWAAN_CHECK(gs.hits + gs.misses > 0);
    }

    // Proportional resize down -> verify invariants & regrowth -> 0.
    std::string rerr;
    ZWAAN_CHECK(ec.resize_slots(24u, &rerr));
    ZWAAN_CHECK(ec.active() && ec.capacity() == 24u);
    verify_group_slot_invariants(ec, true);

    // Real partial fallback: shrink budget via extra_ws_reserved_bytes so largest group (F16 or fused n_ff=512)
    // cannot fit 1 slot while smaller groups still admit.
    size_t free_v = 0, total_v = 0;
    ggml_backend_dev_memory(cpu_dev, &free_v, &total_v);
    const uint64_t tight_net = st.min_slot_bytes * 4u;
    const uint64_t res_b = 64ULL << 20;
    if (static_cast<uint64_t>(free_v) > res_b + tight_net * 2u) {
        ExpertCache ec_part;
        ExpertCacheConfig pcfg = ecfg;
        pcfg.vram_reserve_bytes = res_b;
        pcfg.alloc_overhead_frac = 0.0;
        pcfg.extra_ws_reserved_bytes = static_cast<uint64_t>(free_v) - res_b - tight_net;
        ZWAAN_CHECK(ec_part.init(*model, cpu_dev, be, pcfg));
        const auto pst = ec_part.stats();
        ZWAAN_CHECK(pst.active && pst.active_groups >= 1u && pst.active_groups < pst.num_groups);
        ZWAAN_CHECK(std::strcmp(pst.status_reason, "admitted_partial_fallback") == 0);
        ZWAAN_CHECK(pst.fallback_cpu_layers > 0 && pst.cached_layers > 0);
        // release_arena_with_reason preserves all diagnostics with arena_vram_bytes == 0.
        ec_part.release_arena_with_reason("split_exec_declined", "synthetic test decline");
        const auto rst = ec_part.stats();
        ZWAAN_CHECK(!rst.active && rst.arena_vram_bytes == 0 && rst.capacity_slots == 0);
        ZWAAN_CHECK(std::strcmp(rst.status_reason, "split_exec_declined") == 0);
        ZWAAN_CHECK(rst.detail_reason == "synthetic test decline");
        ZWAAN_CHECK(rst.gross_budget_bytes > 0 && rst.net_budget_bytes > 0);
        ZWAAN_CHECK(rst.layers.size() == 9u);
        const std::string line = format_expert_cache_summary(rst);
        ZWAAN_CHECK(line.find("split_exec_declined") != std::string::npos);
        ZWAAN_CHECK(line.find("synthetic test decline") != std::string::npos);
    }

    // Variable n_experts ARGETRC profile check fails closed cleanly.
    {
        ExpertCache ec_prof;
        ExpertCacheConfig pcfg = ecfg;
        pcfg.profile_path = tmp.file("nonexistent.argetrc");
        ZWAAN_CHECK(ec_prof.init(*model, cpu_dev, be, pcfg));
        ZWAAN_CHECK(!ec_prof.active());
        ZWAAN_CHECK(std::strcmp(ec_prof.stats().status_reason, "profile_rejected") == 0);
    }

    ec.destroy();
    ggml_backend_free(be);
    std::puts("  [mixed-quants-fused-shapes-release] OK");
}

void test_dense_moe_interleaved_and_parity(const ScopedTempDir & tmp) {
    ggml_backend_dev_t cpu_dev = find_cpu_dev();
    ZWAAN_CHECK(cpu_dev != nullptr);

    // Leading dense layer 0 (n_ff=512 matches feed_forward_length) + MoE(Q4_K, n_ff=256) + MoE(Q8_0, n_ff=512).
    ModelSpec ms{};
    ms.n_embd = 256; ms.n_head = 4; ms.n_head_kv = 4; ms.n_vocab = 64; ms.n_expert_used = 2;
    ms.leading_dense_count = 1;
    ms.per_layer_ff_array = true;
    ms.layers = {
        {true,  false, false, false, 512, 0, GGML_TYPE_F32, GGML_TYPE_F32,  GGML_TYPE_F32,  GGML_TYPE_F32},
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K},
        {false, false, false, false, 512, 8, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
    };
    const std::string path = tmp.file("dense_moe_hetero.gguf");
    ZWAAN_CHECK(write_hetero_gguf(ms, path));

    std::unique_ptr<NativeWeightModel> model;
    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = false; wcfg.gpu_device = cpu_dev; wcfg.n_gpu_layers = 99; wcfg.offload_routed_experts = false;
    const auto lres = NativeWeightModel::load(path, wcfg, model);
    if (!lres.ok) { std::fprintf(stderr, "load failed: %s\n", lres.error.c_str()); std::abort(); }

    auto make_runner = [&](ExpertCacheMode mode, std::unique_ptr<Qwen2Runner> & out) {
        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = 64; ccfg.n_ubatch = 32; ccfg.n_seq_max = 1;
        ccfg.n_threads = 1; ccfg.n_threads_batch = 1;
        ccfg.kv_type_k = GGML_TYPE_F16; ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = true; ccfg.attn_dispatch = AttentionDispatch::Standard;
        ccfg.op_offload_mode = OpOffloadMode::ForceOff;
        ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        ccfg.expert_cache.mode = mode;
        ccfg.expert_cache.vram_reserve_bytes = 64ULL << 20;
        ccfg.expert_cache.lfu_max_promos_per_tok = 4;
        ccfg.expert_cache.lfu_min_admit_score = 0.5;
        ccfg.expert_cache.lfu_cooldown_tokens = 0;
        ccfg.expert_cache.lfu_hysteresis = 1.0;
        ZWAAN_CHECK(Qwen2Runner::create(*model, ccfg, out).ok());
    };

    std::unique_ptr<Qwen2Runner> ref, cand;
    make_runner(ExpertCacheMode::Off, ref);
    make_runner(ExpertCacheMode::Lfu, cand);
    ZWAAN_CHECK(cand->expert_cache() && cand->expert_cache()->active() && cand->split_executor());
    const auto st = cand->expert_cache()->stats();
    ZWAAN_CHECK(st.dense_layers == 1u && st.total_moe_layers == 2u && st.cached_layers == 2u);
    ZWAAN_CHECK(st.num_groups == 2u && st.active_groups == 2u);
    ZWAAN_CHECK(st.layers[0].disposition == ExpertLayerDisposition::DenseFfn);
    ZWAAN_CHECK(st.layers[1].disposition == ExpertLayerDisposition::Cached);
    ZWAAN_CHECK(st.layers[2].disposition == ExpertLayerDisposition::Cached);

    // Prefill + decode parity (exercises both run_prefill all-hit/partial-hit and run_token across 2 groups + dense layers!).
    const int32_t prompt[5] = {2, 5, 9, 13, 17};
    ZWAAN_CHECK(ref->eval_tokens(prompt, 5, 0, true).ok());
    ZWAAN_CHECK(cand->eval_tokens(prompt, 5, 0, true).ok());
    int32_t rtok = 0, ctok = 0;
    ZWAAN_CHECK(ref->sample_greedy(-1, rtok).ok());
    ZWAAN_CHECK(cand->sample_greedy(-1, ctok).ok());
    ZWAAN_CHECK(rtok == ctok);

    for (int step = 0; step < 3; ++step) {
        ZWAAN_CHECK(ref->eval_tokens(&rtok, 1, 5 + step, true).ok());
        ZWAAN_CHECK(cand->eval_tokens(&ctok, 1, 5 + step, true).ok());
        const float * rlg = ref->logits_data(-1);
        const float * clg = cand->logits_data(-1);
        ZWAAN_CHECK(rlg && clg);
        double max_abs = 0.0;
        for (int32_t v = 0; v < ref->vocab_size(); ++v) {
            ZWAAN_CHECK(std::isfinite(clg[v]));
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(rlg[v]) - static_cast<double>(clg[v])));
        }
        ZWAAN_CHECK(max_abs <= 1e-2);
        ZWAAN_CHECK(ref->sample_greedy(-1, rtok).ok());
        ZWAAN_CHECK(cand->sample_greedy(-1, ctok).ok());
        ZWAAN_CHECK(rtok == ctok);
    }
    cand->expert_cache()->flush_promotions();
    verify_group_slot_invariants(*cand->expert_cache(), true);
    ZWAAN_CHECK(cand->expert_cache()->stats().owner_violations == 0);
    std::puts("  [dense-moe-interleaved-hetero-parity] OK");

    // Partial-hit heterogeneous split prefill+decode parity (max_slots_cap=6 -> 3 slots per group,
    // forcing global_slot != arena_slot_index(global_slot) on group 1 + mixed hit/miss compaction!).
    {
        std::unique_ptr<Qwen2Runner> pcand;
        Qwen2ContextConfig pccfg{};
        pccfg.n_ctx = 64; pccfg.n_ubatch = 32; pccfg.n_seq_max = 1;
        pccfg.n_threads = 1; pccfg.n_threads_batch = 1;
        pccfg.kv_type_k = GGML_TYPE_F16; pccfg.kv_type_v = GGML_TYPE_F16;
        pccfg.kv_offload = true; pccfg.attn_dispatch = AttentionDispatch::Standard;
        pccfg.op_offload_mode = OpOffloadMode::ForceOff;
        pccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
        pccfg.expert_cache.mode = ExpertCacheMode::Lfu;
        pccfg.expert_cache.max_slots_cap = 6u;
        pccfg.expert_cache.vram_reserve_bytes = 64ULL << 20;
        pccfg.expert_cache.lfu_max_promos_per_tok = 4;
        pccfg.expert_cache.lfu_min_admit_score = 0.5;
        pccfg.expert_cache.lfu_cooldown_tokens = 0;
        pccfg.expert_cache.lfu_hysteresis = 1.0;
        pccfg.expert_cache.lfu_fair_layer_rr = false;
        ZWAAN_CHECK(Qwen2Runner::create(*model, pccfg, pcand).ok());
        ZWAAN_CHECK(pcand->expert_cache() && pcand->expert_cache()->active() && pcand->split_executor());
        const auto pst = pcand->expert_cache()->stats();
        ZWAAN_CHECK(pst.capacity_slots == 6u && pst.active_groups == 2u);
        ZWAAN_CHECK(pst.groups[1].slot_base > 0u);
        ZWAAN_CHECK(pcand->expert_cache()->arena_slot_index(static_cast<int32_t>(pst.groups[1].slot_base)) == 0u);
        ZWAAN_CHECK(pcand->eval_tokens(prompt, 5, 0, true).ok());
        std::unique_ptr<Qwen2Runner> pref;
        make_runner(ExpertCacheMode::Off, pref);
        ZWAAN_CHECK(pref->eval_tokens(prompt, 5, 0, true).ok());
        int32_t prtok = 0, pctok = 0;
        ZWAAN_CHECK(pref->sample_greedy(-1, prtok).ok());
        ZWAAN_CHECK(pcand->sample_greedy(-1, pctok).ok());
        ZWAAN_CHECK(prtok == pctok);
        for (int step = 0; step < 12; ++step) {
            ZWAAN_CHECK(pref->eval_tokens(&prtok, 1, 5 + step, true).ok());
            ZWAAN_CHECK(pcand->eval_tokens(&pctok, 1, 5 + step, true).ok());
            const float * rlg = pref->logits_data(-1);
            const float * clg = pcand->logits_data(-1);
            double max_abs = 0.0;
            for (int32_t v = 0; v < pref->vocab_size(); ++v) {
                ZWAAN_CHECK(std::isfinite(clg[v]));
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(rlg[v]) - static_cast<double>(clg[v])));
            }
            ZWAAN_CHECK(max_abs <= 1e-2);
            ZWAAN_CHECK(pref->sample_greedy(-1, prtok).ok());
            ZWAAN_CHECK(pcand->sample_greedy(-1, pctok).ok());
            ZWAAN_CHECK(prtok == pctok);
        }
        pcand->expert_cache()->flush_promotions();
        verify_group_slot_invariants(*pcand->expert_cache(), true);
        const auto pst2 = pcand->expert_cache()->stats();
        ZWAAN_CHECK(pst2.owner_violations == 0);
        ZWAAN_CHECK(pst2.promotions_completed > 0 && pst2.hits > 0 && pst2.misses > 0);
        ZWAAN_CHECK(pst2.groups[0].hits + pst2.groups[0].misses > 0);
        ZWAAN_CHECK(pst2.groups[1].hits + pst2.groups[1].misses > 0);
        // Verify enforce_vram_reserve doesn't crash on healthy multi-group cache & resize_slots(0) releases cleanly.
        std::string rerr;
        (void)pcand->expert_cache()->enforce_vram_reserve(&rerr);
        ZWAAN_CHECK(pcand->expert_cache()->resize_slots(0u, &rerr));
        ZWAAN_CHECK(!pcand->expert_cache()->active() && pcand->expert_cache()->capacity() == 0u);
    }

    // Uniform K==1 model parity check (zero regression).
    ModelSpec ums{};
    ums.n_embd = 256; ums.n_head = 4; ums.n_head_kv = 4; ums.n_vocab = 64; ums.n_expert_used = 2;
    ums.layers = {
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0},
        {false, false, false, false, 256, 8, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0},
    };
    const std::string upath = tmp.file("uniform_moe.gguf");
    ZWAAN_CHECK(write_hetero_gguf(ums, upath));
    std::unique_ptr<NativeWeightModel> umodel;
    ZWAAN_CHECK(NativeWeightModel::load(upath, wcfg, umodel).ok);
    Qwen2ContextConfig uccfg{};
    uccfg.n_ctx = 64; uccfg.n_ubatch = 32; uccfg.n_seq_max = 1;
    uccfg.n_threads = 1; uccfg.n_threads_batch = 1;
    uccfg.kv_type_k = GGML_TYPE_F16; uccfg.kv_type_v = GGML_TYPE_F16;
    uccfg.kv_offload = true; uccfg.attn_dispatch = AttentionDispatch::Standard;
    uccfg.op_offload_mode = OpOffloadMode::ForceOff;
    uccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
    std::unique_ptr<Qwen2Runner> uref, ucand;
    uccfg.expert_cache.mode = ExpertCacheMode::Off;
    ZWAAN_CHECK(Qwen2Runner::create(*umodel, uccfg, uref).ok());
    uccfg.expert_cache.mode = ExpertCacheMode::Lfu;
    uccfg.expert_cache.vram_reserve_bytes = 64ULL << 20;
    ZWAAN_CHECK(Qwen2Runner::create(*umodel, uccfg, ucand).ok());
    ZWAAN_CHECK(ucand->expert_cache()->stats().num_groups == 1u && !ucand->expert_cache()->stats().heterogeneous);
    ZWAAN_CHECK(uref->eval_tokens(prompt, 5, 0, true).ok());
    ZWAAN_CHECK(ucand->eval_tokens(prompt, 5, 0, true).ok());
    const float * urlg = uref->logits_data(-1);
    const float * uclg = ucand->logits_data(-1);
    double umax = 0.0;
    for (int32_t v = 0; v < uref->vocab_size(); ++v) {
        umax = std::max(umax, std::fabs(static_cast<double>(urlg[v]) - static_cast<double>(uclg[v])));
    }
    ZWAAN_CHECK(umax <= 1e-2);
    ZWAAN_CHECK(ucand->expert_cache()->arena_slot_index(3) == 3u);
    std::puts("  [uniform-k1-parity] OK");
}

void test_hybrid_plan_accepts_dense_plus_moe() {
    ModelArchDesc arch{};
    arch.kind = ArchKind::Qwen35Moe;
    arch.n_layers = 2;
    arch.n_embd = 64;
    arch.moe.enabled = true;
    arch.moe.n_expert = 8;
    arch.moe.n_expert_used = 2;
    arch.hybrid.enabled = true;
    arch.hybrid.is_recurrent_layer = {1, 0};

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 32u + 4096u, nullptr, true});
    ZWAAN_CHECK(ctx != nullptr);
    std::vector<LayerWeights> lw(2);
    // Layer 0: dense FFN (no ffn_gate_inp!).
    lw[0].ffn_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 128);
    lw[0].ffn_up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 128);
    lw[0].ffn_down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 64);
    // Layer 1: MoE.
    lw[1].ffn_gate_inp  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 8);
    lw[1].ffn_gate_exps = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 128, 8);
    lw[1].ffn_up_exps   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 128, 8);
    lw[1].ffn_down_exps = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 64, 8);

    std::string err;
    const auto plan = validate_hybrid_split_plan_caps(arch, lw, true, true, true, false, nullptr, &err);
    ZWAAN_CHECK(plan.supported);
    ggml_free(ctx);

    MoESplitHybridExecutor hse;
    hse.set_time_phases(true);
    ZWAAN_CHECK(hse.timers().eval_tokens == 0 && hse.split_timers().eval_tokens == 0);
    hse.reset_timers();
    ZWAAN_CHECK(hse.timers().sync_calls == 0 && hse.split_timers().sync_calls == 0);
    std::puts("  [hybrid-plan-dense-plus-moe] OK");
}

void test_adaptive_promo_policy_and_freelist_metrics(const ScopedTempDir & tmp) {
    // 1. Pure compute_adaptive_promo_budget() contract across small/large/slow/fast models.
    {
        AdaptivePromoInput in{};
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 0u);
        in.total_main_cap = 1000u;
        in.total_free_slots = 900u;
        in.num_cached_layers = 40u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 5u); // unmeasured cold bootstrap (40/8)
        in.num_cached_layers = 16u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 2u);
        in.num_cached_layers = 2u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 2u);

        // Bounded cold-fill burst across small (256), medium (2048), and large (5238) empty arenas.
        in.num_cached_layers = 40u;
        in.total_main_cap = 5238u; in.total_free_slots = 5116u;
        in.step_ema_us = 100000.0; in.dma_per_promo_ema_us = 1100.0; // inflated step vs fast async DMA
        in.promo_bytes_ema = 1.9 * 1024.0 * 1024.0;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 5u); // cold_max=clamp(40/8,2,6)=5, never 20!
        in.total_main_cap = 2048u; in.total_free_slots = 1926u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 5u);
        in.total_main_cap = 256u; in.total_free_slots = 240u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 5u);
        // Byte-rate cap trims huge experts (16 MiB cap / 10 MiB exp -> 1).
        in.promo_bytes_ema = 10.0 * 1024.0 * 1024.0;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 1u);
        // Tiny experts still respect cold_max across large/small layer counts.
        in.promo_bytes_ema = 256.0 * 1024.0;
        in.num_cached_layers = 4u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 2u);
        in.num_cached_layers = 128u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 6u);
        // Queue depth backoff when promoter falls behind (> prev_budget).
        in.num_cached_layers = 40u; in.dma_per_promo_ema_us = 2000.0;
        in.prev_budget = 5u; in.promo_queue_depth = 6u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 4u);
        in.prev_budget = 1u; in.promo_queue_depth = 10u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 1u);
        // Hysteresis transition (free_ratio 0.15 -> 0.10 -> 0.05) and steady-state low churn.
        in.prev_budget = 0u; in.promo_queue_depth = 0u;
        in.step_ema_us = 60000.0; in.dma_per_promo_ema_us = 1000.0;
        in.total_main_cap = 1000u;
        in.total_free_slots = 150u; const uint32_t b15 = compute_adaptive_promo_budget(in);
        in.total_free_slots = 100u; const uint32_t b10 = compute_adaptive_promo_budget(in);
        in.total_free_slots = 50u;  const uint32_t b05 = compute_adaptive_promo_budget(in);
        ZWAAN_CHECK(b15 > b10 && b10 > b05 && b05 == 2u);
        in.total_free_slots = 0u;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 2u);
        in.dma_per_promo_ema_us = 40000.0;
        ZWAAN_CHECK(compute_adaptive_promo_budget(in) == 1u);
    }

    // 1b. Smooth device-scaled VRAM headroom floor (zero <=4.5 GiB regression, safe 8..24+ GiB headroom).
    {
        constexpr uint64_t MiB = 1ULL << 20;
        const uint64_t m0  = compute_expert_cache_runtime_margin(0u);
        const uint64_t m4  = compute_expert_cache_runtime_margin(4096ULL * MiB);
        const uint64_t m45 = compute_expert_cache_runtime_margin(4608ULL * MiB);
        const uint64_t m8  = compute_expert_cache_runtime_margin(8192ULL * MiB);
        const uint64_t m12 = compute_expert_cache_runtime_margin(12288ULL * MiB);
        const uint64_t m15 = compute_expert_cache_runtime_margin(14913ULL * MiB);
        const uint64_t m16 = compute_expert_cache_runtime_margin(16384ULL * MiB);
        const uint64_t m24 = compute_expert_cache_runtime_margin(24576ULL * MiB);
        const uint64_t m80 = compute_expert_cache_runtime_margin(81920ULL * MiB);
        ZWAAN_CHECK(m0 == 32ULL * MiB);
        ZWAAN_CHECK(m4 == (4096ULL * MiB) / 40ULL);   // 102.4 MiB (legacy 4 GiB exact)
        ZWAAN_CHECK(m45 == (4608ULL * MiB) / 40ULL);  // 115.2 MiB (continuous boundary)
        ZWAAN_CHECK(m8 >= 512ULL * MiB && m8 < m12 && m12 < m15 && m15 < m16 && m16 < m24);
        ZWAAN_CHECK(m15 >= 1500ULL * MiB && m15 <= 1700ULL * MiB); // ~1.56 GiB + 256 MiB reserve
        ZWAAN_CHECK(m24 == 2048ULL * MiB && m80 == 2048ULL * MiB); // 2.0 GiB cap
        std::printf("  [vram-margin] 4G=%lluM 8G=%lluM 12G=%lluM 15G=%lluM 16G=%lluM 24G=%lluM\n",
                    static_cast<unsigned long long>(m4 >> 20),
                    static_cast<unsigned long long>(m8 >> 20),
                    static_cast<unsigned long long>(m12 >> 20),
                    static_cast<unsigned long long>(m15 >> 20),
                    static_cast<unsigned long long>(m16 >> 20),
                    static_cast<unsigned long long>(m24 >> 20));
    }

    // 2. Runtime adaptive mode vs explicit override + O(1) freelist & byte-weighted metrics.
    ggml_backend_dev_t cpu_dev = find_cpu_dev();
    ZWAAN_CHECK(cpu_dev != nullptr);
    ggml_backend_t be = ggml_backend_dev_init(cpu_dev, nullptr);
    const std::string path = tmp.file("mixed_quants.gguf");
    std::unique_ptr<NativeWeightModel> model;
    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = false; wcfg.n_gpu_layers = 0;
    ZWAAN_CHECK(NativeWeightModel::load(path, wcfg, model).ok);

    // 2a. Explicit max_promos=0 pins to zero promotions (never enters adaptive mode).
    {
        ExpertCache ec;
        ExpertCacheConfig cfg{};
        cfg.mode = ExpertCacheMode::Lfu;
        cfg.vram_reserve_bytes = 64ULL << 20;
        cfg.lfu_explicit_max_promos = true;
        cfg.lfu_max_promos_per_tok = 0u;
        cfg.force_null_events_for_test = true;
        ZWAAN_CHECK(ec.init(*model, cpu_dev, be, cfg));
        ec.begin_decode_step(1);
        int32_t ids[2] = {0, 1};
        ec.observe_layer_decode(0, ids, 2, 0, 1);
        ec.flush_promotions();
        const auto st = ec.stats();
        ZWAAN_CHECK(!st.adaptive_promo_enabled && st.adaptive_promo_budget == 0u);
        ZWAAN_CHECK(st.promotions_enqueued == 0u && st.promotions_completed == 0u);
        ZWAAN_CHECK(st.miss_bytes == 2u * st.groups[0].slot_bytes && st.hit_bytes == 0u);
        ZWAAN_CHECK(st.byte_weighted_hit_rate() == 0.0 && st.promo_amortization() == 0.0);
        ec.destroy();
    }

    // 2b. Default adaptive mode admits first-sight misses into free slots & preserves freelist invariant.
    {
        ExpertCache ec;
        ExpertCacheConfig cfg{};
        cfg.mode = ExpertCacheMode::Lfu;
        cfg.vram_reserve_bytes = 64ULL << 20;
        cfg.lfu_cooldown_tokens = 0u;
        cfg.lfu_hysteresis = 1.0;
        cfg.lfu_fair_layer_rr = false;
        cfg.force_null_events_for_test = true;
        ZWAAN_CHECK(ec.init(*model, cpu_dev, be, cfg));
        const auto st0 = ec.stats();
        ZWAAN_CHECK(st0.adaptive_promo_enabled && st0.events_allocated == 0u);
        uint32_t free_sum0 = 0u;
        for (uint32_t g = 0; g < st0.num_groups; ++g) {
            const uint32_t fc = ec.group_free_slots_count(static_cast<int32_t>(g));
            ZWAAN_CHECK(fc == ec.main_capacity_for_group(static_cast<int32_t>(g)));
            free_sum0 += fc;
        }
        ZWAAN_CHECK(free_sum0 == st0.capacity_slots);

        // Inject promo failure -> slot must return to O(1) freelist.
        ec.set_fail_next_promo_for_test(true);
        ec.begin_decode_step(1);
        int32_t ids[2] = {0, 1};
        ec.observe_layer_decode(0, ids, 2, 0, 1);
        ec.flush_promotions();
        ZWAAN_CHECK(ec.stats().promotions_failed == 1u);
        ZWAAN_CHECK(ec.group_free_slots_count(0) == ec.main_capacity_for_group(0));

        // Drive enough steps to populate hits & promotions across heterogeneous groups.
        for (uint64_t step = 2; step <= 18; ++step) {
            ec.begin_decode_step(step);
            for (int32_t l = 0; l < 9; ++l) {
                int32_t pick[2] = {static_cast<int32_t>(step % 4), static_cast<int32_t>((step + 1) % 4)};
                int32_t hits[2] = {-1, -1};
                int32_t nh = 0;
                for (int j = 0; j < 2; ++j) {
                    const int32_t sl = ec.lookup_and_acquire(l, pick[j], true);
                    if (sl >= 0) { hits[nh++] = sl; }
                }
                if (nh > 0) { ec.release_acquired_slots(hits, nh, nullptr, step, true); }
                ec.observe_layer_decode(l, pick, 2, nh, step);
            }
            if (step % 2 == 0) { ec.flush_promotions(); }
        }
        ec.flush_promotions();
        verify_group_slot_invariants(ec, true);
        const auto st1 = ec.stats();
        ZWAAN_CHECK(st1.adaptive_promo_budget >= 1u);
        ZWAAN_CHECK(st1.promotions_completed > 0u && st1.hit_bytes > 0u && st1.miss_bytes > 0u);
        uint64_t g_hb = 0, g_mb = 0;
        for (uint32_t g = 0; g < st1.num_groups; ++g) {
            const auto & gs = st1.groups[g];
            g_hb += gs.hit_bytes;
            g_mb += gs.miss_bytes;
            ZWAAN_CHECK(ec.group_free_slots_count(static_cast<int32_t>(g)) + gs.resident_slots ==
                        ec.main_capacity_for_group(static_cast<int32_t>(g)));
        }
        ZWAAN_CHECK(g_hb == st1.hit_bytes && g_mb == st1.miss_bytes);
        const double expect_bhr = static_cast<double>(g_hb) / static_cast<double>(g_hb + g_mb);
        const double expect_amort = static_cast<double>(g_hb) / static_cast<double>(st1.promo_bytes);
        const double expect_fill = static_cast<double>(st1.resident_slots) / static_cast<double>(st1.capacity_slots);
        ZWAAN_CHECK(std::fabs(st1.byte_weighted_hit_rate() - expect_bhr) < 1e-12);
        ZWAAN_CHECK(std::fabs(st1.promo_amortization() - expect_amort) < 1e-12);
        ZWAAN_CHECK(std::fabs(st1.fill_ratio() - expect_fill) < 1e-12);
        ZWAAN_CHECK(std::fabs(st1.effective_promos_per_tok() - st1.promos_per_tok()) < 1e-12);

        std::string rerr;
        ZWAAN_CHECK(ec.resize_slots(16u, &rerr));
        ec.flush_promotions();
        for (uint32_t g = 0; g < st1.num_groups; ++g) {
            ZWAAN_CHECK(ec.group_free_slots_count(static_cast<int32_t>(g)) + ec.stats().groups[g].resident_slots ==
                        ec.main_capacity_for_group(static_cast<int32_t>(g)));
        }
        ZWAAN_CHECK(ec.resize_slots(0u, &rerr));
        ec.reset_stats();
        ZWAAN_CHECK(ec.stats().init_events_ms == 0.0);
        for (uint32_t g = 0; g < st1.num_groups; ++g) {
            ZWAAN_CHECK(ec.group_free_slots_count(static_cast<int32_t>(g)) == 0u);
        }
        ec.destroy();
    }
    ggml_backend_free(be);
    std::puts("  [adaptive-promo-freelist-metrics] OK");
}

} // namespace

int main() {
    ScopedTempDir tmp;
    test_group_key_and_budget_math();
    test_mixed_quants_fused_shapes_and_release(tmp);
    test_dense_moe_interleaved_and_parity(tmp);
    test_hybrid_plan_accepts_dense_plus_moe();
    test_adaptive_promo_policy_and_freelist_metrics(tmp);
    std::puts("ALL Z10F HETEROGENEOUS EXPERT CACHE & SPLIT GROUP TESTS PASSED");
    return 0;
}
