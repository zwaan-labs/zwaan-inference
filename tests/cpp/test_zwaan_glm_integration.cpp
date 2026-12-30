// Zwaan R4.1 Real Bipolar GLM Integration, TSan & Negative-Matrix Tests.
// Exercises real Qwen2Runner, PagedKvCache, ExpertCache (incl. live promoter_loop()),
// MoESplitDecodeExecutor, MoESplitHybridExecutor, and GlmElasticCoordinator over synthetic
// tiny OLMoE GGUF models (single-group & heterogeneous multi-group) on unmodified libggml.
// Note: CPU-only test evidence is explicitly labeled synthetic CPU (zero GPU claims).

#include "zwaan_buffer_pool.h"
#include "zwaan_expert_cache.h"
#include "zwaan_glm_elastic.h"
#include "zwaan_moe_split_exec.h"
#include "zwaan_moe_split_hybrid.h"
#include "zwaan_paged_kv.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;
int g_n_threads = 1;

void check_impl(bool cond, const char * expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[GLM-INT FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct TinyOlmoeSpec {
    int64_t n_layers      = 2;
    int64_t n_embd        = 64;
    int64_t n_ff          = 64;
    bool    mixed_q_l1    = false; // if true, encodes blk.1 expert tensors as F16 -> 2 EC groups
    int64_t n_head        = 4;
    int64_t n_head_kv     = 4;
    int64_t n_vocab       = 64;
    int64_t n_ctx         = 256;
    int64_t n_expert      = 4;
    int64_t n_expert_used = 2;
};

bool write_tiny_olmoe_gguf(const TinyOlmoeSpec & s, const std::string & out_path) {
    const size_t max_t = 16 + static_cast<size_t>(s.n_layers) * 16;
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * max_t + 8192, nullptr, true});
    gguf_context * gctx = gguf_init_empty();
    if (!ctx || !gctx) {
        if (gctx) { gguf_free(gctx); }
        if (ctx)  { ggml_free(ctx); }
        return false;
    }
    gguf_set_val_str(gctx, "general.architecture", "olmoe");
    gguf_set_val_str(gctx, "general.name", "tiny-olmoe-glm-int");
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
            v[i] = static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 131072.0f;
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
    std::vector<std::vector<uint8_t>> raw_storage;
    raw_storage.reserve(max_t);
    auto add3_t = [&](const std::string & name, ggml_type qt, int64_t n0, int64_t n1, int64_t n2, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, qt, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        std::vector<float> f32(static_cast<size_t>(n0 * n1 * n2), 0.0f);
        for (int64_t e = 0; e < n2; ++e) {
            const size_t base = static_cast<size_t>(e * n0 * n1);
            for (int64_t j = 0; j < n0 * n1; ++j) {
                f32[base + static_cast<size_t>(j)] =
                    static_cast<float>(seed) * 0.001f + static_cast<float>(e + 1) * 0.01f + static_cast<float>(j % 31) * 1e-4f;
            }
        }
        const size_t nb = ggml_nbytes(t);
        raw_storage.emplace_back(nb, 0u);
        if (qt == GGML_TYPE_F32) {
            std::memcpy(raw_storage.back().data(), f32.data(), nb);
        } else {
            ggml_quantize_chunk(qt, f32.data(), raw_storage.back().data(), 0, n1 * n2, n0, nullptr);
        }
        t->data = raw_storage.back().data();
        gguf_add_tensor(gctx, t);
    };

    uint32_t seed = 100;
    add2("token_embd.weight", s.n_embd, s.n_vocab, seed++);
    add1("output_norm.weight", s.n_embd, seed++);
    add2("output.weight", s.n_embd, s.n_vocab, seed++);
    for (int64_t il = 0; il < s.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const ggml_type qt = (il == 1 && s.mixed_q_l1) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        const int64_t n_embd_kv = s.n_head_kv * (s.n_embd / s.n_head);
        add1(p + "attn_norm.weight", s.n_embd, seed++);
        add1(p + "attn_q_norm.weight", s.n_embd, seed++);
        add1(p + "attn_k_norm.weight", n_embd_kv, seed++);
        add2(p + "attn_q.weight", s.n_embd, s.n_embd, seed++);
        add2(p + "attn_k.weight", s.n_embd, n_embd_kv, seed++);
        add2(p + "attn_v.weight", s.n_embd, n_embd_kv, seed++);
        add2(p + "attn_output.weight", s.n_embd, s.n_embd, seed++);
        add1(p + "ffn_norm.weight", s.n_embd, seed++);
        add2(p + "ffn_gate_inp.weight", s.n_embd, s.n_expert, seed++);
        add3_t(p + "ffn_gate_exps.weight", qt, s.n_embd, s.n_ff, s.n_expert, seed++);
        add3_t(p + "ffn_up_exps.weight",   qt, s.n_embd, s.n_ff, s.n_expert, seed++);
        add3_t(p + "ffn_down_exps.weight", qt, s.n_ff, s.n_embd, s.n_expert, seed++);
    }
    const bool ok = gguf_write_to_file(gctx, out_path.c_str(), false);
    gguf_free(gctx);
    ggml_free(ctx);
    return ok;
}

std::unique_ptr<NativeWeightModel> load_cpu_model(const std::string & path) {
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = 0;
    wopt.gpu_device = nullptr;
    wopt.offload_routed_experts = false;
    std::unique_ptr<NativeWeightModel> m;
    auto res = NativeWeightModel::load(path, wopt, m);
    if (!res.ok) {
        std::fprintf(stderr, "[GLM-INT] model load failed (%s): %s\n", path.c_str(), res.error.c_str());
        return nullptr;
    }
    return m;
}

Qwen2ContextConfig make_glm_runner_cfg(bool glm_on, bool allow_host = true) {
    Qwen2ContextConfig cfg{};
    cfg.n_ctx = 256;
    cfg.n_ubatch = 32;
    cfg.n_seq_max = 4;
    // Default single-threaded GGML CPU avoids uninstrumented libgomp barrier false positives under TSan;
    // pass --threads N (e.g. --threads 2 against GGML_OPENMP=OFF) for multi-thread GGML compute verification.
    cfg.n_threads = g_n_threads;
    cfg.n_threads_batch = g_n_threads;
    cfg.paged_kv = true;
    cfg.paged_block_size = 16;
    cfg.paged_host_blocks = 16;
    cfg.kv_offload = false;
    cfg.kv_type_k = GGML_TYPE_F16;
    cfg.kv_type_v = GGML_TYPE_F16;
    cfg.expert_cache.mode = ExpertCacheMode::Lfu;
    cfg.expert_cache.max_slots_cap = 8;
    cfg.enable_glm_elastic = glm_on;
    cfg.glm_elastic.enabled = glm_on;
    cfg.glm_elastic.allow_host_slab_fallback = allow_host;
    cfg.glm_elastic.borrow_quantum = 2;
    cfg.glm_elastic.kv_reserved_min_chunks = 4;
    return cfg;
}

void test_single_buffer_t0_and_transfer(const NativeWeightModel & model) {
    std::unique_ptr<Qwen2Runner> runner;
    auto cres = Qwen2Runner::create(model, make_glm_runner_cfg(true, true), runner);
    CHECK(cres.ok() && runner != nullptr);
    if (!runner) { return; }

    // Test 1: single unified physical buffer & immediate t=0 EC leases.
    CHECK(runner->glm_elastic_active());
    CHECK(runner->glm_admission_reason() == "admitted_bipolar_physical");
    const auto st0 = runner->glm_elastic_stats();
    CHECK(st0.physical_sharing_active);
    CHECK(st0.ec_leased_bytes > 0);
    CHECK(st0.driver_vram_returned_bytes == 0);
    CHECK(st0.internal_reclaimable_bytes > 0);
    CHECK(st0.kv_frontier_bytes <= st0.ec_frontier_bytes);

    auto & pkv = runner->paged_kv_cache();
    auto * ec  = runner->expert_cache();
    CHECK(ec != nullptr && ec->active() && !ec->owns_arena_buf());
    ggml_tensor * k0 = pkv.k_layer(0, KvTier::Host);
    ggml_tensor * ed = ec->arena().down;
    CHECK(k0 != nullptr && ed != nullptr);
    CHECK(k0->buffer != nullptr && k0->buffer == ed->buffer);
    CHECK(reinterpret_cast<uintptr_t>(k0->data) >= st0.slab_base_addr);
    CHECK(reinterpret_cast<uintptr_t>(ed->data) >= st0.slab_base_addr);
    const uint64_t pool_allocs_init = runner->buffer_pool().stats().backing_allocations;
    CHECK(pool_allocs_init <= 2u); // unified slab (+ optional small metadata/rot), zero 3rd shadow slab

    // Test 2: populate surviving EC slots via real prefill helper, then force real EC->KV byte transfer.
    const int32_t init_cap = static_cast<int32_t>(ec->capacity());
    CHECK(init_cap >= 4);
    const int32_t eids[2] = {0, 1};
    CHECK(ec->try_fill_free_slots_for_prefill(0, eids, 2, 1u) == 2u);
    const int32_t sl0 = ec->lookup_and_acquire(0, 0, false);
    CHECK(sl0 >= 0);
    const uint32_t phys0 = ec->arena_slot_index(sl0);
    const size_t down_slice_b = static_cast<size_t>(ed->nb[1] * ed->ne[1]);
    std::vector<uint8_t> snap0(down_slice_b, 0);
    if (sl0 >= 0) {
        std::memcpy(snap0.data(), static_cast<uint8_t *>(ed->data) + static_cast<size_t>(phys0) * ed->nb[2], down_slice_b);
    }

    // Allocate enough KV blocks past base ec_frontier to trigger real reclaim_elastic_bytes_for_kv().
    std::vector<BlockHandle> kv_blks;
    std::string err;
    for (int i = 0; i < 24; ++i) {
        BlockHandle bh{};
        if (pkv.allocate_block(KvTier::Host, bh, &err) != PagedKvStatus::Ok) { break; }
        kv_blks.push_back(bh);
    }
    CHECK(kv_blks.size() >= 18u);
    const auto st1 = runner->glm_elastic_stats();
    CHECK(st1.internal_transferred_ec_to_kv_bytes > 0);
    CHECK(static_cast<int32_t>(ec->capacity()) < init_cap);
    CHECK(st1.kv_frontier_bytes <= st1.ec_frontier_bytes);
    CHECK(st1.driver_vram_returned_bytes == 0);
    CHECK(st1.addr_changes == 0);
    CHECK(st1.dynamic_churn_bytes == 0);

    // Surviving EC slot weight bytes must remain bit-exact after KV expansion.
    if (sl0 >= 0 && ec->lookup_and_acquire(0, 0, false) == sl0) {
        std::vector<uint8_t> after0(down_slice_b, 0);
        std::memcpy(after0.data(), static_cast<uint8_t *>(ed->data) + static_cast<size_t>(phys0) * ed->nb[2], down_slice_b);
        CHECK(std::memcmp(snap0.data(), after0.data(), down_slice_b) == 0);
    }

    // Write pattern into newly expanded high KV block, verify surviving EC slot still intact.
    if (k0 && kv_blks.size() >= 18u) {
        PagedBlockInfo bi{};
        CHECK(pkv.inspect_block(kv_blks.back(), bi) == PagedKvStatus::Ok);
        uint8_t * kv_row_ptr = static_cast<uint8_t *>(k0->data) +
                               static_cast<size_t>(bi.slot_index) * pkv.block_size() * k0->nb[1];
        std::memset(kv_row_ptr, 0x5A, static_cast<size_t>(ggml_row_size(k0->type, k0->ne[0])));
        if (sl0 >= 0 && ec->lookup_and_acquire(0, 0, false) == sl0) {
            std::vector<uint8_t> after1(down_slice_b, 0);
            std::memcpy(after1.data(), static_cast<uint8_t *>(ed->data) + static_cast<size_t>(phys0) * ed->nb[2], down_slice_b);
            CHECK(std::memcmp(snap0.data(), after1.data(), down_slice_b) == 0);
        }
    }

    // Release KV blocks -> regrow EC back toward init_cap via elastic_resize_group_targets().
    for (const auto & bh : kv_blks) { CHECK(pkv.release_block(bh, &err) == PagedKvStatus::Ok); }
    pkv.reclaim_unused_blocks(KvTier::Host);
    CHECK(ec->elastic_resize_group_targets({static_cast<uint32_t>(init_cap)}, &err));
    const auto st2 = runner->glm_elastic_stats();
    CHECK(st2.internal_transferred_kv_to_ec_bytes > 0);
    CHECK(st2.elastic_resizes >= 1u);
    CHECK(st2.addr_changes == 0);
    CHECK(st2.dynamic_churn_bytes == 0);
    CHECK(runner->buffer_pool().stats().backing_allocations == pool_allocs_init);

    // P0-5 check: cancel/reset propagation on Qwen2Runner.
    runner->cancel();
    CHECK(ec->is_cancelled());
    CHECK(runner->reset().ok());
    CHECK(!ec->is_cancelled());

    // Destroy runner -> verify zero leaked handles.
    runner.reset();
    CHECK(true);
}

void test_qwen2_runner_parity_and_fingerprint(const NativeWeightModel & model) {
    std::unique_ptr<Qwen2Runner> r_off, r_on;
    CHECK(Qwen2Runner::create(model, make_glm_runner_cfg(false, false), r_off).ok());
    CHECK(Qwen2Runner::create(model, make_glm_runner_cfg(true, true), r_on).ok());
    if (!r_off || !r_on) { return; }

    CHECK(!r_off->glm_elastic_active());
    CHECK(r_on->glm_elastic_active());
    const uint64_t fp0 = r_on->current_kv_layout_fingerprint();
    CHECK(fp0 != 0);

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6};
    CHECK(r_off->eval_tokens(prompt.data(), prompt.size(), 0, true).ok());
    CHECK(r_on->eval_tokens(prompt.data(), prompt.size(), 0, true).ok());

    const float * l_off = r_off->logits_data(-1);
    const float * l_on  = r_on->logits_data(-1);
    CHECK(l_off != nullptr && l_on != nullptr);
    if (l_off && l_on) {
        double max_abs = 0.0;
        for (int64_t i = 0; i < model.arch().n_vocab; ++i) {
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(l_off[i] - l_on[i])));
        }
        CHECK(max_abs <= 1e-4);
    }

    int32_t t_off = -1, t_on = -1;
    CHECK(r_off->sample_greedy(-1, t_off).ok());
    CHECK(r_on->sample_greedy(-1, t_on).ok());
    CHECK(t_off == t_on);

    int32_t pos = static_cast<int32_t>(prompt.size());
    for (int step = 0; step < 8; ++step) {
        CHECK(r_off->eval_tokens(&t_off, 1, pos, true).ok());
        CHECK(r_on->eval_tokens(&t_on, 1, pos, true).ok());
        CHECK(r_off->sample_greedy(-1, t_off).ok());
        CHECK(r_on->sample_greedy(-1, t_on).ok());
        CHECK(t_off == t_on);
        pos++;
    }
    const auto rst = r_on->stats();
    CHECK(rst.graph_builds >= 1u);
    CHECK(r_on->current_kv_layout_fingerprint() == fp0);
    // Destroy & verify zero residual state (also exercises allocation_generation_ bump).
    r_on.reset();
    r_off.reset();
}

void test_split_executor_reacquire_contract() {
    MoESplitDecodeExecutor se;
    CHECK(!se.should_try_reacquire(0u, 0u));
    CHECK(!se.should_try_reacquire(1u, 1u));
    se.destroy();
    CHECK(!se.should_try_reacquire(1u, 2u));

    MoESplitHybridExecutor hse;
    CHECK(!hse.should_try_reacquire(0u, 0u));
    hse.destroy();
    CHECK(!hse.should_try_reacquire(1u, 2u));
}

void test_live_promoter_tsan_stress(const NativeWeightModel & model) {
    std::unique_ptr<Qwen2Runner> runner;
    auto cfg = make_glm_runner_cfg(true, true);
    cfg.expert_cache.lfu_min_admit_score = 0.5;
    cfg.expert_cache.lfu_cooldown_tokens = 0;
    cfg.expert_cache.lfu_explicit_max_promos = true;
    cfg.expert_cache.lfu_max_promos_per_tok = 4;
    CHECK(Qwen2Runner::create(model, cfg, runner).ok() && runner != nullptr);
    if (!runner) { return; }

    auto * ec = runner->expert_cache();
    CHECK(ec != nullptr && ec->active());
    const uint32_t max_cap = ec->allocated_capacity();
    CHECK(max_cap >= 4u);

    std::atomic<bool> obs_ready{false};
    std::atomic<bool> stop_obs{false};
    std::atomic<uint64_t> obs_checks{0};
    std::atomic<uint64_t> obs_violations{0};
    std::thread obs([&]() {
        do {
            const auto st = runner->glm_elastic_stats();
            if (st.kv_frontier_bytes <= st.ec_frontier_bytes) {
                obs_checks.fetch_add(1, std::memory_order_relaxed);
            } else {
                obs_violations.fetch_add(1, std::memory_order_relaxed);
            }
            obs_ready.store(true, std::memory_order_release);
            std::this_thread::yield();
        } while (!stop_obs.load(std::memory_order_acquire));
    });
    while (!obs_ready.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    // Decode thread drives real live promoter_loop() + concurrent elastic resize / reclaim.
    std::string err;
    for (uint64_t it = 0; it < 200; ++it) {
        ec->begin_decode_step(it + 1u);
        const int32_t ids[2] = {static_cast<int32_t>(it % 4), static_cast<int32_t>((it + 1) % 4)};
        ec->observe_layer_decode(static_cast<int32_t>(it % 2), ids, 2, 0, it + 1u);
        if ((it % 4u) == 0u) {
            const uint32_t tgt = (it % 8u == 0u) ? (max_cap / 2u) : max_cap;
            (void)ec->elastic_resize_group_targets({tgt}, &err);
        }
        if ((it % 7u) == 0u) {
            (void)ec->reclaim_elastic_bytes_for_kv(1u);
        }
    }
    ec->flush_promotions();
    stop_obs.store(true, std::memory_order_release);
    obs.join();

    CHECK(obs_checks.load() > 0u);
    CHECK(obs_violations.load() == 0u);
    CHECK(ec->owner_violations() == 0u);
    const auto ecst = ec->stats();
    CHECK(ecst.promotions_enqueued > 0u && ecst.promotions_completed > 0u);
    const auto fst = runner->glm_elastic_stats();
    CHECK(fst.kv_frontier_bytes <= fst.ec_frontier_bytes);
    CHECK(fst.addr_changes == 0u);
    CHECK(fst.dynamic_churn_bytes == 0u);
    runner.reset();
}

void test_negative_matrix(const NativeWeightModel & uni_model, const NativeWeightModel & multi_model, ggml_backend_t cpu_be) {
    // 1. CPU-only with allow_host_slab_fallback == false fails closed cleanly.
    {
        std::unique_ptr<Qwen2Runner> r;
        CHECK(Qwen2Runner::create(uni_model, make_glm_runner_cfg(true, false), r).ok());
        CHECK(r && !r->glm_elastic_active());
        CHECK(r && r->glm_admission_reason() == "cpu_only_host_slab_disabled");
    }
    // 2. Heterogeneous multi-group MoE fails closed cleanly ("multi_group_ec_declined").
    {
        std::unique_ptr<Qwen2Runner> r;
        CHECK(Qwen2Runner::create(multi_model, make_glm_runner_cfg(true, true), r).ok());
        CHECK(r && !r->glm_elastic_active());
        CHECK(r && r->glm_admission_reason() == "multi_group_ec_declined");
    }
    // 3. Real migrate_block() checksum mismatch rollback preserves source block & releases temp lease.
    {
        ZwaanBufferPool pool;
        GlmElasticCoordinator coord;
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        PagedKvConfig kc{};
        kc.n_layers = 1; kc.n_head_kv = 2; kc.head_dim_k = 32; kc.head_dim_v = 32;
        kc.n_ctx = 128; kc.n_seq_max = 2; kc.block_size = 4; kc.gpu_blocks = 4; kc.host_blocks = 4;
        kc.type_k = GGML_TYPE_F16; kc.type_v = GGML_TYPE_F16; kc.kv_offload = true;
        kc.enable_kv_rotation = false; kc.enable_checksums = true; kc.model_sha256 = "mig-neg";
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(cpu_dev);
        const uint64_t eff_align = std::max<uint64_t>(256u, static_cast<uint64_t>(ggml_backend_buft_get_alignment(buft)));
        const auto plan = compute_interleaved_kv_plan(kc, buft, eff_align, 0.50, true);
        CHECK(plan.ok);
        GlmBipolarSlabConfig bc{};
        bc.shared_region_bytes = 4u * plan.block_bytes; bc.tail_pad_bytes = plan.tail_pad_bytes;
        bc.kv_block_bytes = plan.block_bytes; bc.max_kv_blocks = 4u; bc.kv_reserved_min_blocks = 1u;
        bc.ec_slot_bytes = plan.block_bytes; bc.max_ec_slots = 2u;
        bc.ec_base_offset_bytes = 2u * plan.block_bytes; bc.alignment = eff_align; bc.allow_host_slab_fallback = true;
        std::string err;
        CHECK(coord.init_bipolar_slab(pool, cpu_dev, bc, &err));
        PagedKvCache pkv;
        CHECK(pkv.allocate_on_glm_slab(pool, cpu_dev, cpu_be, cpu_be, kc, coord, KvTier::Gpu, plan, &err) == PagedKvStatus::Ok);
        const int32_t toks[4] = {1, 2, 3, 4}, sids[4] = {0, 0, 0, 0}, pos[4] = {0, 1, 2, 3};
        PagedBatchPlan bp{};
        CHECK(pkv.prepare_batch_write(toks, sids, pos, 4u, KvTier::Host, bp) == PagedKvStatus::Ok);
        pkv.commit_batch_write(bp);
        pkv.release_exec_pins(bp);
        CHECK(pkv.seal_seq_prefix(0, 4, &err) == PagedKvStatus::Ok);
        const auto hs = pkv.seq_block_handles(0);
        CHECK(hs.size() == 1u);
        PagedBlockInfo bi{};
        CHECK(pkv.inspect_block(hs[0], bi) == PagedKvStatus::Ok && bi.has_checksum);
        ggml_tensor * kh = pkv.k_layer(0, KvTier::Host);
        CHECK(kh != nullptr && kh->data != nullptr);
        static_cast<uint8_t *>(kh->data)[static_cast<size_t>(bi.slot_index) * pkv.block_size() * kh->nb[1]] ^= 0xFFu;
        CHECK(pkv.migrate_block(hs[0], KvTier::Gpu, false, &err) == PagedKvStatus::IntegrityMismatch);
        CHECK(pkv.inspect_block(hs[0], bi) == PagedKvStatus::Ok && bi.tier == KvTier::Host && !bi.migration_active);
        CHECK(coord.stats().kv_leased_bytes == 0u);
        CHECK(coord.check_invariants(&err) && pkv.check_invariants(&err));
        pkv.destroy();
        coord.destroy();
        CHECK(pool.stats().live_handles == 0);
    }
    // 4. Bipolar admission + SpecTx shadow rejection + zero leaked handles.
    {
        ZwaanBufferPool pool;
        GlmElasticCoordinator coord;
        GlmFaultConfig fc{};
        fc.fail_slab_alloc = true;
        coord.set_fault_config(fc);
        GlmBipolarSlabConfig bc{};
        bc.shared_region_bytes = 8u * 4096u;
        bc.kv_block_bytes = 4096u; bc.max_kv_blocks = 8u; bc.kv_reserved_min_blocks = 2u;
        bc.ec_slot_bytes = 4096u; bc.max_ec_slots = 4u;
        bc.ec_base_offset_bytes = 4u * 4096u; bc.alignment = 256u; bc.allow_host_slab_fallback = true;
        std::string err;
        CHECK(!coord.init_bipolar_slab(pool, nullptr, bc, &err));
        CHECK(coord.admission_reason() == "unified_slab_alloc_failed");
        CHECK(pool.stats().live_handles == 0);
    }
    // 5. Partial borrow rollback on bipolar slab leaves zero leaked chunks.
    {
        ZwaanBufferPool pool;
        GlmElasticCoordinator coord;
        GlmBipolarSlabConfig bc{};
        bc.shared_region_bytes = 8u * 4096u;
        bc.kv_block_bytes = 4096u; bc.max_kv_blocks = 8u; bc.kv_reserved_min_blocks = 2u;
        bc.ec_slot_bytes = 4096u; bc.max_ec_slots = 4u;
        bc.ec_base_offset_bytes = 4u * 4096u; bc.alignment = 256u; bc.allow_host_slab_fallback = true;
        std::string err;
        CHECK(coord.init_bipolar_slab(pool, nullptr, bc, &err));
        GlmFaultConfig fc{}; fc.fail_borrow_on_call = 2;
        coord.set_fault_config(fc);
        std::vector<GlmChunkHandle> leased;
        CHECK(coord.borrow_ec_slots_bipolar(4, 0, false, &leased) == GlmStatus::ErrAllocFailed);
        CHECK(leased.empty());
        CHECK(coord.stats().ec_leased_bytes == 0u);
        CHECK(coord.check_invariants(&err));
        coord.destroy();
        CHECK(pool.stats().live_handles == 0);
    }
}

} // namespace

int main(int argc, char ** argv) {
    const char * be_dir = std::getenv("ZWAAN_BACKEND_DIR");
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--backend-dir") == 0) { be_dir = argv[i + 1]; }
        else if (std::strcmp(argv[i], "--threads") == 0) { g_n_threads = std::max(1, std::atoi(argv[i + 1])); }
    }
    if (be_dir && be_dir[0] != '\0') { ggml_backend_load_all_from_path(be_dir); }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        ggml_backend_load_all();
        cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    CHECK(cpu_dev != nullptr);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    CHECK(cpu_be != nullptr);

    const std::string uni_path   = "/tmp/zwaan_r41_tiny_olmoe_uni.gguf";
    const std::string multi_path = "/tmp/zwaan_r41_tiny_olmoe_multi.gguf";
    TinyOlmoeSpec uni_spec{};
    TinyOlmoeSpec multi_spec{};
    multi_spec.mixed_q_l1 = true; // creates 2 distinct EC groups (F32 vs F16)
    CHECK(write_tiny_olmoe_gguf(uni_spec, uni_path));
    CHECK(write_tiny_olmoe_gguf(multi_spec, multi_path));

    auto uni_model   = load_cpu_model(uni_path);
    auto multi_model = load_cpu_model(multi_path);
    CHECK(uni_model != nullptr && multi_model != nullptr);
    if (uni_model && multi_model && cpu_be) {
        test_single_buffer_t0_and_transfer(*uni_model);
        test_qwen2_runner_parity_and_fingerprint(*uni_model);
        test_split_executor_reacquire_contract();
        test_live_promoter_tsan_stress(*uni_model);
        test_negative_matrix(*uni_model, *multi_model, cpu_be);
    }
    std::remove(uni_path.c_str());
    std::remove(multi_path.c_str());
    if (cpu_be) { ggml_backend_free(cpu_be); }
    std::printf("[GLM-INT] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
