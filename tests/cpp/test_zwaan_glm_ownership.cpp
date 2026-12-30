// Zwaan R4.2 Ownership Closure & Lifecycle Regression Suite (P0-A..D, P1-A..E).
// Exercises real production entry points: PagedKvCache::migrate_block / compact_tier /
// allocate_block, ExpertCache::resize_slots / resize_group_targets / enforce_vram_reserve /
// reclaim_elastic_slots_for_kv / promoter_loop, Qwen2Runner::create fallback paths,
// zwaan_spec_session_create gate, GlmElasticCoordinator fences/SpecTx, and
// MoESplitDecodeExecutor::reacquire_buffers failure/retry.
// Note: CPU-only test evidence is explicitly synthetic CPU (zero GPU claims).

#include "zwaan_buffer_pool.h"
#include "zwaan_expert_cache.h"
#include "zwaan_glm_elastic.h"
#include "zwaan_moe_split_exec.h"
#include "zwaan_native_abi_internal.h"
#include "zwaan_paged_kv.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_spec.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char * expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[GLM-OWN FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct TinyOlmoeSpec {
    int64_t n_layers      = 2;
    int64_t n_embd        = 64;
    int64_t n_ff          = 64;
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
    gguf_set_val_str(gctx, "general.name", "tiny-olmoe-glm-own");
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
    auto add3 = [&](const std::string & name, int64_t n0, int64_t n1, int64_t n2, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1 * n2), 0.0f);
        fill_det(storage.back(), seed);
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };
    uint32_t seed = 500;
    add2("token_embd.weight", s.n_embd, s.n_vocab, seed++);
    add1("output_norm.weight", s.n_embd, seed++);
    add2("output.weight", s.n_embd, s.n_vocab, seed++);
    for (int64_t il = 0; il < s.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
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
        add3(p + "ffn_gate_exps.weight", s.n_embd, s.n_ff, s.n_expert, seed++);
        add3(p + "ffn_up_exps.weight",   s.n_embd, s.n_ff, s.n_expert, seed++);
        add3(p + "ffn_down_exps.weight", s.n_ff, s.n_embd, s.n_expert, seed++);
    }
    const bool ok = gguf_write_to_file(gctx, out_path.c_str(), false);
    gguf_free(gctx);
    ggml_free(ctx);
    return ok;
}

std::unique_ptr<NativeWeightModel> load_model(const std::string & path, ggml_backend_dev_t gpu_dev, int32_t ngl) {
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = ngl;
    wopt.gpu_device = gpu_dev;
    wopt.offload_routed_experts = false;
    std::unique_ptr<NativeWeightModel> m;
    auto res = NativeWeightModel::load(path, wopt, m);
    if (!res.ok) {
        std::fprintf(stderr, "[GLM-OWN] load failed (%s): %s\n", path.c_str(), res.error.c_str());
        return nullptr;
    }
    return m;
}

Qwen2ContextConfig make_cfg(bool glm_on) {
    Qwen2ContextConfig cfg{};
    cfg.n_ctx = 256;
    cfg.n_ubatch = 32;
    cfg.n_seq_max = 4;
    cfg.n_threads = 2;
    cfg.n_threads_batch = 2;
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
    cfg.glm_elastic.allow_host_slab_fallback = true;
    cfg.glm_elastic.borrow_quantum = 2;
    cfg.glm_elastic.kv_reserved_min_chunks = 4;
    return cfg;
}

PagedKvConfig make_bipolar_kv_cfg(uint32_t gpu_blocks, uint32_t host_blocks, uint32_t block_size, bool checksums) {
    PagedKvConfig kc{};
    kc.n_layers = 1;
    kc.n_head_kv = 2;
    kc.head_dim_k = 32;
    kc.head_dim_v = 32;
    kc.n_ctx = 128;
    kc.n_seq_max = 4;
    kc.block_size = block_size;
    kc.gpu_blocks = gpu_blocks;
    kc.host_blocks = host_blocks;
    kc.type_k = GGML_TYPE_F16;
    kc.type_v = GGML_TYPE_F16;
    kc.kv_offload = (gpu_blocks > 0);
    kc.enable_kv_rotation = false;
    kc.enable_checksums = checksums;
    kc.model_sha256 = "r42-own";
    return kc;
}

bool make_bipolar_kv_and_coord(
        ZwaanBufferPool &        pool,
        ggml_backend_dev_t       gpu_dev,
        ggml_backend_t           gpu_be,
        ggml_backend_t           cpu_be,
        const PagedKvConfig &    kc,
        KvTier                   tracked_tier,
        uint32_t                 max_ec_slots,
        uint32_t                 kv_min_blocks,
        GlmElasticCoordinator &  coord,
        PagedKvCache &           pkv) {
    ggml_backend_buffer_type_t buft = gpu_dev ? ggml_backend_dev_buffer_type(gpu_dev) : ggml_backend_cpu_buffer_type();
    const uint64_t eff_align = std::max<uint64_t>(256u, static_cast<uint64_t>(ggml_backend_buft_get_alignment(buft)));
    const auto plan = compute_interleaved_kv_plan(kc, buft, eff_align, 0.50, tracked_tier == KvTier::Gpu);
    if (!plan.ok) { return false; }
    const uint32_t max_kv = (tracked_tier == KvTier::Gpu) ? kc.gpu_blocks : kc.host_blocks;
    GlmBipolarSlabConfig bc{};
    bc.shared_region_bytes = static_cast<uint64_t>(max_kv) * plan.block_bytes;
    bc.tail_pad_bytes = plan.tail_pad_bytes;
    bc.kv_block_bytes = plan.block_bytes;
    bc.max_kv_blocks = max_kv;
    bc.kv_reserved_min_blocks = kv_min_blocks;
    bc.ec_slot_bytes = plan.block_bytes;
    bc.max_ec_slots = max_ec_slots;
    bc.ec_base_offset_bytes = (max_ec_slots <= max_kv) ? static_cast<uint64_t>(max_kv - max_ec_slots) * plan.block_bytes : 0u;
    bc.borrow_quantum = 2u;
    bc.alignment = eff_align;
    bc.allow_host_slab_fallback = true;
    std::string err;
    if (!coord.init_bipolar_slab(pool, gpu_dev, bc, &err)) { return false; }
    return pkv.allocate_on_glm_slab(pool, gpu_dev, gpu_be, cpu_be, kc, coord, tracked_tier, plan, &err) == PagedKvStatus::Ok;
}

std::vector<uint8_t> make_pat(size_t n, uint8_t tag) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) { v[i] = static_cast<uint8_t>((tag * 31u + i * 7u) & 0xFFu); }
    return v;
}

void write_seq_block_tokens(PagedKvCache & pkv, int32_t seq_id, const std::vector<int32_t> & toks, KvTier tier) {
    std::vector<int32_t> sids(toks.size(), seq_id);
    std::vector<int32_t> pos(toks.size(), 0);
    for (size_t i = 0; i < toks.size(); ++i) { pos[i] = static_cast<int32_t>(i); }
    PagedBatchPlan plan{};
    CHECK(pkv.prepare_batch_write(toks.data(), sids.data(), pos.data(), toks.size(), tier, plan) == PagedKvStatus::Ok);
    pkv.commit_batch_write(plan);
    pkv.release_exec_pins(plan);
}

// P0-A: Host -> tracked GPU tier migrate_block() happy paths + lease denial + copy fail + checksum fail + pending destroy.
void test_p0a_host_to_gpu_migration(ggml_backend_dev_t cpu_dev, ggml_backend_t cpu_be) {
    // 1. Happy paths: PrivateWritable & SharedImmutable.
    {
        ZwaanBufferPool pool;
        GlmElasticCoordinator coord;
        PagedKvCache pkv;
        auto kc = make_bipolar_kv_cfg(8, 4, 4, true);
        CHECK(make_bipolar_kv_and_coord(pool, cpu_dev, cpu_be, cpu_be, kc, KvTier::Gpu, 4, 0, coord, pkv));
        std::string err;

        // PrivateWritable Host -> Gpu
        write_seq_block_tokens(pkv, 0, {10, 11, 12, 13}, KvTier::Host);
        auto hs0 = pkv.seq_block_handles(0);
        CHECK(hs0.size() == 1u);
        const auto pat0 = make_pat(pkv.block_size() * pkv.k_row_bytes_at(0), 0x21u);
        CHECK(pkv.write_block_k_from_host(hs0[0], 0, pat0));
        CHECK(pkv.migrate_block(hs0[0], KvTier::Gpu, false, &err) == PagedKvStatus::Ok);
        PagedBlockInfo bi0{};
        CHECK(pkv.inspect_block(hs0[0], bi0) == PagedKvStatus::Ok);
        CHECK(bi0.tier == KvTier::Gpu && bi0.state == BlockState::PrivateWritable);
        std::vector<uint8_t> got0;
        CHECK(pkv.copy_block_k_to_host(hs0[0], 0, got0) && got0 == pat0);
        CHECK(coord.stats().kv_leased_bytes > 0u);
        CHECK(coord.check_invariants(&err) && pkv.check_invariants(&err));

        // SharedImmutable Host -> Gpu
        int32_t s1 = -1;
        CHECK(pkv.create_seq(1, s1, &err) == PagedKvStatus::Ok);
        write_seq_block_tokens(pkv, s1, {20, 21, 22, 23}, KvTier::Host);
        CHECK(pkv.seal_seq_prefix(s1, 4, &err) == PagedKvStatus::Ok);
        auto hs1 = pkv.seq_block_handles(s1);
        CHECK(hs1.size() == 1u);
        std::vector<uint8_t> orig1;
        CHECK(pkv.copy_block_k_to_host(hs1[0], 0, orig1));
        CHECK(pkv.migrate_block(hs1[0], KvTier::Gpu, false, &err) == PagedKvStatus::Ok);
        PagedBlockInfo bi1{};
        CHECK(pkv.inspect_block(hs1[0], bi1) == PagedKvStatus::Ok);
        CHECK(bi1.tier == KvTier::Gpu && bi1.state == BlockState::SharedImmutable);
        std::vector<uint8_t> got1;
        CHECK(pkv.copy_block_k_to_host(hs1[0], 0, got1) && got1 == orig1);
        CHECK(coord.check_invariants(&err) && pkv.check_invariants(&err));
        pkv.destroy();
        coord.destroy();
        CHECK(pool.stats().live_handles == 0u);
    }

    // 2. Lease denial: destination bytes untouched (sentinel 0xCD), source intact.
    {
        ZwaanBufferPool pool;
        GlmElasticCoordinator coord;
        PagedKvCache pkv;
        auto kc = make_bipolar_kv_cfg(4, 4, 4, true);
        CHECK(make_bipolar_kv_and_coord(pool, cpu_dev, cpu_be, cpu_be, kc, KvTier::Gpu, 4, 0, coord, pkv));
        std::string err;

        write_seq_block_tokens(pkv, 0, {1, 2, 3, 4}, KvTier::Host);
        auto hs = pkv.seq_block_handles(0);
        const auto pat = make_pat(pkv.block_size() * pkv.k_row_bytes_at(0), 0x44u);
        CHECK(pkv.write_block_k_from_host(hs[0], 0, pat));

        const uint64_t shared_b = coord.bipolar_config().shared_region_bytes;
        uint8_t * dst_base = coord.slab_base_ptr();
        CHECK(dst_base != nullptr);
        std::memset(dst_base, 0xCD, static_cast<size_t>(shared_b));

        std::vector<GlmChunkHandle> ec_h;
        CHECK(coord.borrow_ec_slots_bipolar(4u, 0, true, &ec_h) == GlmStatus::Ok);
        GlmFaultConfig gfc{};
        gfc.force_reclaim_busy = true;
        coord.set_fault_config(gfc);

        CHECK(pkv.migrate_block(hs[0], KvTier::Gpu, false, &err) == PagedKvStatus::OutOfMemory);
        bool sentinel_ok = true;
        for (uint64_t i = 0; i < shared_b; ++i) {
            if (dst_base[i] != 0xCD) { sentinel_ok = false; break; }
        }
        CHECK(sentinel_ok);
        PagedBlockInfo bi{};
        CHECK(pkv.inspect_block(hs[0], bi) == PagedKvStatus::Ok);
        CHECK(bi.tier == KvTier::Host && !bi.migration_active);
        std::vector<uint8_t> got;
        CHECK(pkv.copy_block_k_to_host(hs[0], 0, got) && got == pat);
        CHECK(coord.stats().kv_leased_bytes == 0u);
        CHECK(coord.check_invariants(&err) && pkv.check_invariants(&err));

        for (const auto & ch : ec_h) {
            CHECK(coord.begin_reclaim_ec_chunk(ch, 0u) == GlmStatus::Ok);
            CHECK(coord.finish_reclaim_after_fence(ch) == GlmStatus::Ok);
        }
        coord.set_fault_config({});

        // 3. Copy failure rollback: dst_glm released, source intact.
        PagedKvFaultConfig pfc{};
        pfc.fail_copy_on_call = 0;
        pkv.set_fault_config(pfc);
        CHECK(pkv.migrate_block(hs[0], KvTier::Gpu, false, &err) == PagedKvStatus::TransferFailed);
        CHECK(coord.stats().kv_leased_bytes == 0u);
        CHECK(pkv.inspect_block(hs[0], bi) == PagedKvStatus::Ok && bi.tier == KvTier::Host);
        CHECK(coord.check_invariants(&err) && pkv.check_invariants(&err));
        pkv.set_fault_config({});

        // 4. Real checksum mismatch during migrate_block(): flip 1 byte in source Host slab after seal.
        CHECK(pkv.seal_seq_prefix(0, 4, &err) == PagedKvStatus::Ok);
        CHECK(pkv.inspect_block(hs[0], bi) == PagedKvStatus::Ok && bi.has_checksum);
        ggml_tensor * kh = pkv.k_layer(0, KvTier::Host);
        CHECK(kh != nullptr && kh->data != nullptr);
        uint8_t * src_byte = static_cast<uint8_t *>(kh->data) +
                             static_cast<size_t>(bi.slot_index) * pkv.block_size() * kh->nb[1];
        src_byte[0] ^= 0xFFu;
        CHECK(pkv.migrate_block(hs[0], KvTier::Gpu, false, &err) == PagedKvStatus::IntegrityMismatch);
        CHECK(coord.stats().kv_leased_bytes == 0u);
        CHECK(pkv.inspect_block(hs[0], bi) == PagedKvStatus::Ok);
        CHECK(bi.tier == KvTier::Host && !bi.migration_active);
        CHECK(coord.check_invariants(&err) && pkv.check_invariants(&err));

        // 5. Destroy while migration pending (mig_dst_glm_chunk held).
        int32_t s2 = -1;
        CHECK(pkv.create_seq(2, s2, &err) == PagedKvStatus::Ok);
        write_seq_block_tokens(pkv, s2, {30, 31, 32, 33}, KvTier::Host);
        auto hs2 = pkv.seq_block_handles(s2);
        PagedKvFaultConfig pfc2{};
        pfc2.skip_transfer_completion = true;
        pkv.set_fault_config(pfc2);
        CHECK(pkv.migrate_block(hs2[0], KvTier::Gpu, false, &err) == PagedKvStatus::TransferIncomplete);
        PagedBlockInfo bi2{};
        CHECK(pkv.inspect_block(hs2[0], bi2) == PagedKvStatus::Ok && bi2.migration_active);
        CHECK(coord.stats().kv_leased_bytes > 0u);
        pkv.destroy();
        CHECK(coord.stats().kv_leased_bytes == 0u);
        CHECK(coord.check_invariants(&err));
        coord.destroy();
        CHECK(pool.stats().live_handles == 0u);
    }
}

// P0-B: force_fence_pending through real pkv.allocate_block() -> reclaim_elastic_bytes_for_kv(),
// incl. lookup rejection during pending fence and retirement when elastic_handles.empty().
void test_p0b_pending_fence_reclaim(const NativeWeightModel & model) {
    std::unique_ptr<Qwen2Runner> runner;
    auto cfg = make_cfg(true);
    cfg.expert_cache.max_slots_cap = 8;
    cfg.paged_host_blocks = 12;
    CHECK(Qwen2Runner::create(model, cfg, runner).ok() && runner != nullptr);
    if (!runner) { return; }

    auto * ec = runner->expert_cache();
    auto * coord = runner->glm_coordinator();
    auto & pkv = runner->paged_kv_cache();
    CHECK(ec != nullptr && coord != nullptr);
    if (!ec || !coord) { return; }

    const uint32_t init_cap = ec->capacity();
    CHECK(init_cap >= 4u);
    const int32_t eids[4] = {0, 1, 2, 3};
    const uint32_t f0 = ec->try_fill_free_slots_for_prefill(0, eids, 4, 1u);
    const uint32_t f1 = ec->try_fill_free_slots_for_prefill(1, eids, 4, 1u);
    CHECK(f0 + f1 >= 4u);
    int32_t tail_l = -1, tail_e = -1;
    for (int32_t l = 0; l < 2; ++l) {
        for (int32_t e = 0; e < 4; ++e) {
            if (ec->lookup_and_acquire(l, e, false) == static_cast<int32_t>(init_cap - 1u)) {
                tail_l = l; tail_e = e;
            }
        }
    }
    CHECK(tail_l >= 0 && tail_e >= 0);

    GlmFaultConfig gfc{};
    gfc.force_fence_pending = true;
    coord->set_fault_config(gfc);

    std::vector<BlockHandle> kv_blks;
    std::string err;
    bool hit_oom = false;
    for (int i = 0; i < 32; ++i) {
        BlockHandle bh{};
        if (pkv.allocate_block(KvTier::Host, bh, &err) != PagedKvStatus::Ok) {
            hit_oom = true;
            break;
        }
        kv_blks.push_back(bh);
    }
    CHECK(hit_oom);
    CHECK(ec->capacity() < init_cap);
    if (tail_l >= 0 && tail_e >= 0) {
        CHECK(ec->lookup_and_acquire(tail_l, tail_e, false) == -1);
    }
    const auto st_pend = coord->stats();
    CHECK(st_pend.reclaiming_chunks >= 1u);
    CHECK(st_pend.kv_frontier_bytes <= st_pend.ec_frontier_bytes);

    // Drain remaining elastic handles into pending_reclaim_handles so elastic_handles.empty().
    for (int i = 0; i < 8 && ec->capacity() > 0u; ++i) {
        (void)ec->reclaim_elastic_slots_for_kv(1u);
    }
    CHECK(ec->capacity() == 0u);
    CHECK(coord->stats().reclaiming_chunks >= 1u);

    // Clear fault: next pkv.allocate_block() must retire pending handles even with elastic_handles.empty().
    coord->set_fault_config({});
    BlockHandle bh_after{};
    CHECK(pkv.allocate_block(KvTier::Host, bh_after, &err) == PagedKvStatus::Ok);
    kv_blks.push_back(bh_after);
    CHECK(coord->stats().reclaiming_chunks == 0u);

    for (const auto & bh : kv_blks) { CHECK(pkv.release_block(bh, &err) == PagedKvStatus::Ok); }
    pkv.reclaim_unused_blocks(KvTier::Host);
    CHECK(ec->resize_slots(init_cap, &err));
    CHECK(ec->capacity() == init_cap);
    CHECK(coord->check_invariants(&err) && pkv.check_invariants(&err));
}

// P0-C: Public resize_slots() across K==1 and 0-capacity transitions + default-OFF isolation.
void test_p0c_public_resize_dispatch(const NativeWeightModel & model) {
    std::unique_ptr<Qwen2Runner> r_off;
    CHECK(Qwen2Runner::create(model, make_cfg(false), r_off).ok() && r_off != nullptr);
    CHECK(r_off && !r_off->glm_elastic_active() && r_off->glm_admission_reason() == "disabled");

    std::unique_ptr<Qwen2Runner> runner;
    auto cfg = make_cfg(true);
    cfg.paged_host_blocks = 8;
    cfg.expert_cache.max_slots_cap = 8;
    CHECK(Qwen2Runner::create(model, cfg, runner).ok() && runner != nullptr);
    if (!runner) { return; }

    auto * ec = runner->expert_cache();
    auto * coord = runner->glm_coordinator();
    auto & pkv = runner->paged_kv_cache();
    CHECK(ec != nullptr && coord != nullptr && ec->allocated_capacity() >= 6u);
    const uint64_t allocs0 = runner->buffer_pool().stats().backing_allocations;
    ggml_backend_buffer_t k0_buf = pkv.k_layer(0, KvTier::Host)->buffer;
    CHECK(k0_buf != nullptr && k0_buf == ec->arena().down->buffer);

    std::string err;
    CHECK(ec->resize_slots(4u, &err) && ec->capacity() == 4u);
    CHECK(ec->resize_slots(0u, &err) && ec->capacity() == 0u);
    CHECK(ec->resize_slots(6u, &err) && ec->capacity() == 6u);
    CHECK(ec->elastic_resize_group_targets({2u}, &err) && ec->capacity() == 2u);
    CHECK(ec->resize_slots(4u, &err) && ec->capacity() == 4u);
    CHECK(runner->buffer_pool().stats().backing_allocations == allocs0);
    const auto st = coord->stats();
    CHECK(st.addr_changes == 0u && st.dynamic_churn_bytes == 0u);
    CHECK(coord->check_invariants(&err));
}

// P0-D: Bipolar compaction preserves SharedImmutable + ref_count; copy fail rolls back; non-bipolar returns Unsupported.
void test_p0d_compaction(ggml_backend_dev_t cpu_dev, ggml_backend_t cpu_be) {
    {
        ZwaanBufferPool pool;
        GlmElasticCoordinator coord;
        PagedKvCache pkv;
        auto kc = make_bipolar_kv_cfg(0, 6, 4, true);
        CHECK(make_bipolar_kv_and_coord(pool, cpu_dev, cpu_be, cpu_be, kc, KvTier::Host, 2, 0, coord, pkv));
        std::string err;

        BlockHandle b0{}, b1{};
        CHECK(pkv.allocate_block(KvTier::Host, b0, &err) == PagedKvStatus::Ok);
        CHECK(pkv.allocate_block(KvTier::Host, b1, &err) == PagedKvStatus::Ok);
        write_seq_block_tokens(pkv, 0, {7, 8, 9, 10}, KvTier::Host);
        auto hs = pkv.seq_block_handles(0);
        CHECK(hs.size() == 1u);
        const auto pat = make_pat(pkv.block_size() * pkv.k_row_bytes_at(0), 0x67u);
        CHECK(pkv.write_block_k_from_host(hs[0], 0, pat));
        CHECK(pkv.seal_seq_prefix(0, 4, &err) == PagedKvStatus::Ok);
        int32_t s1 = -1, reused = 0;
        CHECK(pkv.create_seq(1, s1, &err) == PagedKvStatus::Ok);
        CHECK(pkv.fork_seq_prefix(0, s1, 4, reused, &err) == PagedKvStatus::Ok && reused == 4);

        const uint64_t frontier_before = coord.stats().kv_frontier_bytes;
        CHECK(pkv.release_block(b0, &err) == PagedKvStatus::Ok);
        CHECK(pkv.release_block(b1, &err) == PagedKvStatus::Ok);
        pkv.reclaim_unused_blocks(KvTier::Host);

        uint32_t moved = 0;
        CHECK(pkv.compact_tier(KvTier::Host, 4u, &moved, &err) == PagedKvStatus::Ok && moved >= 1u);
        PagedBlockInfo bi{};
        CHECK(pkv.inspect_block(hs[0], bi) == PagedKvStatus::Ok);
        CHECK(bi.slot_index == 0u && bi.state == BlockState::SharedImmutable && bi.ref_count == 2u);
        std::vector<uint8_t> got;
        CHECK(pkv.copy_block_k_to_host(hs[0], 0, got) && got == pat);
        CHECK(coord.stats().kv_frontier_bytes < frontier_before);
        CHECK(coord.check_invariants(&err) && pkv.check_invariants(&err));

        // Compaction copy failure rollback: leave a real hole at slot 1 below seq 0 block 1 (slot 2).
        BlockHandle h_gap{};
        CHECK(pkv.allocate_block(KvTier::Host, h_gap, &err) == PagedKvStatus::Ok);
        write_seq_block_tokens(pkv, 0, {7, 8, 9, 10, 11, 12, 13, 14}, KvTier::Host);
        auto hs0b = pkv.seq_block_handles(0);
        CHECK(hs0b.size() == 2u);
        PagedBlockInfo bi_pre{};
        CHECK(pkv.inspect_block(hs0b[1], bi_pre) == PagedKvStatus::Ok && bi_pre.valid_tokens > 0u);
        CHECK(pkv.release_block(h_gap, &err) == PagedKvStatus::Ok);
        pkv.reclaim_unused_blocks(KvTier::Host);
        PagedKvFaultConfig pfc{};
        pfc.fail_copy_on_call = 0;
        pkv.set_fault_config(pfc);
        uint32_t moved_fail = 0;
        CHECK(pkv.compact_tier(KvTier::Host, 4u, &moved_fail, &err) == PagedKvStatus::TransferFailed);
        CHECK(moved_fail == 0u);
        PagedBlockInfo bi_post{};
        CHECK(pkv.inspect_block(hs0b[1], bi_post) == PagedKvStatus::Ok && bi_post.slot_index == bi_pre.slot_index);
        CHECK(coord.check_invariants(&err) && pkv.check_invariants(&err));
        pkv.set_fault_config({});
        pkv.destroy();
        coord.destroy();
        CHECK(pool.stats().live_handles == 0u);
    }

    // Non-bipolar uniform GLM tracked tier -> explicit Unsupported.
    {
        ZwaanBufferPool pool;
        GlmElasticCoordinator coord;
        GlmElasticConfig gc{};
        gc.enabled = true; gc.chunk_bytes = 4096; gc.n_chunks = 8;
        gc.kv_reserved_min_chunks = 2; gc.allow_host_slab_fallback = true;
        std::string err;
        CHECK(coord.init(pool, nullptr, gc, &err));
        PagedKvConfig kc = make_bipolar_kv_cfg(0, 6, 4, false);
        PagedKvCache pkv;
        CHECK(pkv.allocate(pool, nullptr, nullptr, cpu_be, kc, &err) == PagedKvStatus::Ok);
        pkv.set_glm_coordinator(&coord, KvTier::Host);
        uint32_t moved = 0;
        CHECK(pkv.compact_tier(KvTier::Host, 4u, &moved, &err) == PagedKvStatus::Unsupported);
        pkv.destroy();
        coord.destroy();
        CHECK(pool.stats().live_handles == 0u);
    }
}

// P1-A: Simulated VRAM budget rejection + enforce_vram_reserve() does not shrink shared bipolar slab.
void test_p1a_workspace_budget_and_reserve(const NativeWeightModel & model) {
    {
        auto cfg = make_cfg(true);
        cfg.glm_elastic.simulated_free_vram_bytes_for_test = 1024u;
        std::unique_ptr<Qwen2Runner> r;
        CHECK(Qwen2Runner::create(model, cfg, r).ok() && r != nullptr);
        CHECK(r && !r->glm_elastic_active());
        CHECK(r && r->glm_admission_reason() == "insufficient_vram_for_bipolar_slab");
    }
    {
        auto cfg = make_cfg(true);
        cfg.expert_cache.vram_reserve_bytes = std::numeric_limits<uint64_t>::max() / 2u;
        std::unique_ptr<Qwen2Runner> r;
        CHECK(Qwen2Runner::create(model, cfg, r).ok() && r != nullptr);
        if (r && r->expert_cache() && r->glm_coordinator()) {
            const uint32_t cap0 = r->expert_cache()->capacity();
            const uint64_t ev0 = r->glm_coordinator()->stats().external_driver_vram_pressure_events;
            CHECK(!r->expert_cache()->enforce_vram_reserve());
            CHECK(r->expert_cache()->capacity() == cap0);
            CHECK(r->glm_coordinator()->stats().external_driver_vram_pressure_events >= ev0);
        }
    }
}

// P1-B: Fallback propagation when ExpertCache bipolar init fails (Static mode without profile).
void test_p1b_fallback_propagation(const NativeWeightModel & model) {
    {
        auto cfg = make_cfg(true);
        cfg.expert_cache.mode = ExpertCacheMode::Static;
        cfg.expert_cache.profile_path.clear();
        cfg.glm_elastic.fail_fallback_pkv_alloc_for_test = true;
        std::unique_ptr<Qwen2Runner> r;
        auto res = Qwen2Runner::create(model, cfg, r);
        CHECK(!res.ok() && r == nullptr);
    }
    {
        auto cfg = make_cfg(true);
        cfg.expert_cache.mode = ExpertCacheMode::Static;
        cfg.expert_cache.profile_path.clear();
        cfg.glm_elastic.fail_fallback_pkv_alloc_for_test = false;
        std::unique_ptr<Qwen2Runner> r;
        auto res = Qwen2Runner::create(model, cfg, r);
        CHECK(res.ok() && r != nullptr);
        CHECK(r && !r->glm_elastic_active());
        CHECK(r && r->paged_kv_cache().is_allocated());
        if (r) {
            const uint64_t expected_kv = r->paged_kv_cache().stats().gpu_bytes_total + r->paged_kv_cache().stats().host_bytes_total;
            CHECK(expected_kv > 0u && r->stats().kv_cache_bytes == expected_kv);
        }
    }
}

// P1-C: Fence seq separation, SpecTx migration guard, and SpecSession gate.
void test_p1c_fences_spectx_and_spec_gate(const NativeWeightModel & model) {
    {
        ZwaanBufferPool pool;
        GlmElasticCoordinator coord;
        GlmElasticConfig gc{};
        gc.enabled = true; gc.chunk_bytes = 4096; gc.n_chunks = 8;
        gc.kv_reserved_min_chunks = 2; gc.allow_host_slab_fallback = true;
        std::string err;
        CHECK(coord.init(pool, nullptr, gc, &err));

        std::vector<GlmChunkHandle> ec_h;
        CHECK(coord.borrow_for_expert_cache(1u, 0, &ec_h) == GlmStatus::Ok && ec_h.size() == 1u);
        CHECK(coord.record_stream_fence(ec_h[0], 1u, 10u, nullptr) == GlmStatus::Ok);
        CHECK(coord.begin_reclaim_ec_chunk(ec_h[0], 20u) == GlmStatus::Ok);
        coord.complete_fence(1u, 10u);
        CHECK(coord.finish_reclaim_after_fence(ec_h[0]) == GlmStatus::ErrFencePending);
        coord.complete_fence(1u, 20u);
        CHECK(coord.finish_reclaim_after_fence(ec_h[0]) == GlmStatus::Ok);

        std::vector<GlmChunkHandle> sh;
        CHECK(coord.begin_spec_tx(1u, 0u, &sh) == GlmStatus::Ok);
        GlmChunkHandle kh{};
        CHECK(coord.alloc_kv_private(0, true, 1u, &kh) == GlmStatus::Ok);
        CHECK(coord.set_migrating(kh, true) == GlmStatus::Ok);
        CHECK(coord.rollback_spec_tx(1u) == GlmStatus::ErrMigratingBlock);
        CHECK(coord.set_migrating(kh, false) == GlmStatus::Ok);
        CHECK(coord.rollback_spec_tx(1u) == GlmStatus::Ok);
        CHECK(coord.check_invariants(&err));
        coord.destroy();
        CHECK(pool.stats().live_handles == 0u);
    }

    // Public SpecSession gate via zwaan_spec_session_create.
    {
        std::unique_ptr<Qwen2Runner> r;
        CHECK(Qwen2Runner::create(model, make_cfg(true), r).ok() && r != nullptr);
        CHECK(r && r->glm_elastic_active());
        zwaan_context ctx{};
        ctx.runner = std::move(r);
        zwaan_spec_session_params_t sp = zwaan_spec_session_default_params();
        zwaan_spec_session_t * sess = nullptr;
        sp.mode = ZWAAN_SPEC_MODE_AUTO;
        CHECK(zwaan_spec_session_create(&ctx, nullptr, &sp, &sess) == ZWAAN_STATUS_UNSUPPORTED && sess == nullptr);
        sp.mode = ZWAAN_SPEC_MODE_OFF;
        CHECK(zwaan_spec_session_create(&ctx, nullptr, &sp, &sess) == ZWAAN_STATUS_OK && sess != nullptr);
        if (sess) { zwaan_spec_session_free(sess); }
    }
}

// P1-D: Overflow-safe staging calc + concurrent pinned lookup / promoter / resize / KV reclaim stress.
void test_p1d_staging_and_concurrency_stress(const NativeWeightModel & model) {
    {
        ExpertGroupKey k{};
        k.fused = false;
        k.g_stride = 13u;
        k.u_stride = 19u;
        k.d_stride = 37u;
        k.has_ds = true;
        k.ds_stride = 5u;
        uint64_t sb = 0;
        CHECK(checked_compute_expert_staging_bytes(k, sb));
        CHECK(sb == 4096u);
        ExpertGroupKey ko = k;
        ko.g_stride = std::numeric_limits<uint64_t>::max() - 10u;
        CHECK(!checked_compute_expert_staging_bytes(ko, sb));
    }

    std::unique_ptr<Qwen2Runner> runner;
    auto cfg = make_cfg(true);
    cfg.expert_cache.lfu_min_admit_score = 0.5;
    cfg.expert_cache.lfu_cooldown_tokens = 0;
    cfg.expert_cache.lfu_explicit_max_promos = true;
    cfg.expert_cache.lfu_max_promos_per_tok = 4;
    cfg.expert_cache.meta_controller_enabled = true;
    cfg.expert_cache.shadow_scratch_slots = 1u;
    CHECK(Qwen2Runner::create(model, cfg, runner).ok() && runner != nullptr);
    if (!runner) { return; }

    auto * ec = runner->expert_cache();
    auto * coord = runner->glm_coordinator();
    auto & pkv = runner->paged_kv_cache();
    const uint32_t max_cap = ec->allocated_capacity();
    CHECK(max_cap >= 4u);

    std::atomic<bool> stop{false};
    std::atomic<bool> inv_ok{true};
    std::thread kv_thr([&]() {
        std::string err;
        for (int i = 0; i < 80; ++i) {
            std::vector<BlockHandle> blks;
            for (int b = 0; b < 20; ++b) {
                BlockHandle bh{};
                if (pkv.allocate_block(KvTier::Host, bh, &err) != PagedKvStatus::Ok) { break; }
                blks.push_back(bh);
            }
            for (const auto & bh : blks) { (void)pkv.release_block(bh, &err); }
            pkv.reclaim_unused_blocks(KvTier::Host);
        }
    });
    std::thread obs_thr([&]() {
        std::string err;
        while (!stop.load(std::memory_order_acquire)) {
            const auto st = coord->stats();
            if (st.kv_frontier_bytes > st.ec_frontier_bytes || !coord->check_invariants(&err)) {
                inv_ok.store(false, std::memory_order_release);
            }
            const uint32_t mc = ec->main_capacity();
            const uint32_t sc = ec->shadow_capacity();
            const uint32_t cap = ec->capacity();
            const uint32_t gmc = ec->main_capacity_for_group(0);
            (void)ec->active_meta_policy();
            (void)ec->active_meta_params();
            (void)ec->stats();
            if (mc + sc > ec->allocated_capacity() || gmc > ec->allocated_capacity() || cap > ec->allocated_capacity()) {
                inv_ok.store(false, std::memory_order_release);
            }
            (void)coord->poll_reclaim_fences(false);
            std::this_thread::yield();
        }
    });

    std::string err;
    for (uint64_t it = 0; it < 200; ++it) {
        ec->begin_decode_step(it + 1u);
        const int32_t e0 = static_cast<int32_t>(it % 4u);
        (void)ec->lookup_and_acquire(0, e0, false);
        const int32_t sl = ec->lookup_and_acquire(0, e0, true);
        if (sl >= 0) {
            ec->release_acquired_slots(&sl, 1, nullptr, it + 1u, false);
        }
        const int32_t ids[2] = {e0, static_cast<int32_t>((it + 1u) % 4u)};
        ec->observe_layer_decode(static_cast<int32_t>(it % 2u), ids, 2, 0, it + 1u);
        if ((it % 10u) == 0u) {
            MetaCacheSignals ms{};
            ms.step = it + 1u;
            ms.hit_rate_window = 0.5;
            (void)ec->update_meta_controller(ms);
        }
        if ((it % 15u) == 0u) {
            GlmFaultConfig fc{};
            fc.force_fence_pending = true;
            coord->set_fault_config(fc);
            (void)ec->reclaim_elastic_slots_for_kv(1u);
            coord->set_fault_config({});
            (void)coord->poll_reclaim_fences(true);
        }
        if ((it % 5u) == 0u) {
            const uint32_t tgt = ((it / 5u) % 2u == 0u) ? (max_cap / 2u) : max_cap;
            (void)ec->resize_slots(tgt, &err);
        }
    }
    ec->flush_promotions();
    kv_thr.join();
    stop.store(true, std::memory_order_release);
    obs_thr.join();

    CHECK(inv_ok.load(std::memory_order_acquire));
    CHECK(ec->owner_violations() == 0u);
    CHECK(ec->stats().promotions_completed > 0u);
    const auto fst = coord->stats();
    CHECK(fst.kv_frontier_bytes <= fst.ec_frontier_bytes);
    CHECK(fst.addr_changes == 0u && fst.dynamic_churn_bytes == 0u);
}

// P1-E: Initialized MoESplitDecodeExecutor reacquire failure/retry gating across GLM epoch bump.
void test_p1e_split_exec_reacquire(const std::string & model_path, ggml_backend_dev_t cpu_dev, ggml_backend_t cpu_be) {
    auto sim_model = load_model(model_path, cpu_dev, 999);
    CHECK(sim_model != nullptr);
    if (!sim_model) { return; }

    auto cpu_model = load_model(model_path, nullptr, 0);
    CHECK(cpu_model != nullptr);
    if (!cpu_model) { return; }

    std::unique_ptr<Qwen2Runner> runner;
    auto cfg = make_cfg(true);
    cfg.paged_host_blocks = 8;
    cfg.expert_cache.max_slots_cap = 8;
    CHECK(Qwen2Runner::create(*cpu_model, cfg, runner).ok() && runner != nullptr);
    if (!runner) { return; }

    auto * ec = runner->expert_cache();
    auto * coord = runner->glm_coordinator();
    CHECK(ec != nullptr && coord != nullptr);
    if (!ec || !coord) { return; }

    MoESplitDecodeExecutor se;
    std::string err;
    const bool init_ok = se.init(*sim_model, *ec, cpu_dev, cpu_be, cpu_be, false, false, &err, 256, 256);
    if (!init_ok) {
        std::fprintf(stderr, "[GLM-OWN] MoESplitDecodeExecutor::init(cpu_dev) declined: %s\n", err.c_str());
    }
    CHECK(init_ok);
    if (!init_ok) { return; }

    CHECK(se.ready());
    se.release_buffers();
    CHECK(!se.ready());

    const uint64_t gen0 = ec->arena_generation();
    const uint64_t ep0 = coord->graph_bucket_epoch();
    se.set_fail_next_reacquire_for_test(true);
    CHECK(!se.reacquire_buffers(&err));
    CHECK(!se.ready());
    CHECK(!se.should_try_reacquire(gen0, ep0));
    CHECK(se.should_try_reacquire(gen0, ep0 + 1u));
    CHECK(se.should_try_reacquire(gen0 + 1u, ep0));

    // Real EC resize crosses borrow_quantum bucket -> advances graph_bucket_epoch.
    const uint32_t cur_cap = ec->capacity();
    const uint32_t new_cap = (cur_cap > 2u) ? (cur_cap - 2u) : 0u;
    CHECK(ec->resize_slots(new_cap, &err));
    const uint64_t ep1 = coord->graph_bucket_epoch();
    CHECK(ep1 != ep0 || ec->arena_generation() != gen0);
    CHECK(se.should_try_reacquire(ec->arena_generation(), ep1));
    CHECK(se.reacquire_buffers(&err) && se.ready());
    se.destroy();
    CHECK(!se.ready() && !se.should_try_reacquire(0u, 0u));
}

void test_gpu_live_event_fence_and_ownership(ggml_backend_dev_t gpu_dev, ggml_backend_t gpu_be) {
    // CUDA FlashAttention requires head_dim >= 32 (default TinyOlmoeSpec uses head_dim=16, which trips Z77-FAOFF-01).
    const std::string gpu_model_path = "/tmp/zwaan_r42_tiny_olmoe_own_gpu.gguf";
    TinyOlmoeSpec gpu_spec{};
    gpu_spec.n_embd = 256;
    gpu_spec.n_ff = 256;
    gpu_spec.n_head = 4;
    gpu_spec.n_head_kv = 4;
    CHECK(write_tiny_olmoe_gguf(gpu_spec, gpu_model_path));
    struct TmpCleanup {
        std::string p;
        ~TmpCleanup() { std::remove(p.c_str()); }
    } cleanup{gpu_model_path};
    auto model = load_model(gpu_model_path, gpu_dev, 999);
    CHECK(model != nullptr);
    if (!model) { return; }
    Qwen2ContextConfig cfg = make_cfg(true);
    cfg.kv_offload = true;
    cfg.paged_gpu_blocks = 16;
    cfg.paged_host_blocks = 0;
    cfg.glm_elastic.allow_host_slab_fallback = false;
    std::unique_ptr<Qwen2Runner> runner;
    auto cres = Qwen2Runner::create(*model, cfg, runner);
    if (!cres.ok()) {
        std::fprintf(stderr, "[GLM-OWN] gpu Qwen2Runner::create failed: %s\n", cres.error.c_str());
    }
    CHECK(cres.ok() && runner != nullptr);
    if (!runner) { return; }
    auto * ec = runner->expert_cache();
    auto * coord = runner->glm_coordinator();
    auto * se = runner->split_executor();
    CHECK(runner->glm_elastic_active() && coord && coord->stats().physical_sharing_active);
    CHECK(ec && ec->active() && !ec->owns_arena_buf() && se && se->ready());
    if (!ec || !coord || !se) { return; }
    CHECK(se->timers().static_rebuilds >= 1u);

    ggml_backend_event_t ev = ggml_backend_event_new(gpu_dev);
    CHECK(ev != nullptr);
    const int32_t prompt[4] = {1, 2, 3, 4};
    CHECK(runner->eval_tokens(prompt, 4, 0, true).ok());
    int32_t tok = 0;
    (void)runner->sample_greedy(-1, tok);
    CHECK(runner->eval_tokens(&tok, 1, 4, true).ok());
    (void)runner->sample_greedy(-1, tok);
    CHECK(runner->eval_tokens(&tok, 1, 5, true).ok());
    CHECK(se->timers().step_reuses >= 1u);
    CHECK(ec->stats().hits + ec->stats().misses > 0u);

    if (ev) {
        ggml_backend_event_record(ev, gpu_be);
        const int32_t slot = ec->lookup_and_acquire(0, 0, true);
        if (slot >= 0) {
            ec->release_acquired_slots(&slot, 1, ev, 99u, true);
        }
        GlmFaultConfig fc{};
        fc.force_fence_pending = true;
        coord->set_fault_config(fc);
        (void)ec->reclaim_elastic_slots_for_kv(1u);
        coord->set_fault_config({});
        (void)coord->poll_reclaim_fences(true);
        std::string ierr;
        CHECK(coord->check_invariants(&ierr));
        ggml_backend_event_free(ev);
    }

    std::string err;
    const uint64_t rb0 = se->timers().static_rebuilds;
    const uint64_t gen0 = ec->arena_generation();
    const uint64_t ep0 = coord->graph_bucket_epoch();
    se->release_buffers();
    CHECK(!se->ready());
    se->set_fail_next_reacquire_for_test(true);
    CHECK(!se->reacquire_buffers(&err) && !se->ready());
    CHECK(!se->should_try_reacquire(gen0, ep0));
    const uint32_t cur_cap = ec->capacity();
    CHECK(ec->resize_slots(cur_cap > 2u ? (cur_cap - 2u) : 0u, &err));
    const uint64_t gen1 = ec->arena_generation();
    const uint64_t ep1 = coord->graph_bucket_epoch();
    CHECK(se->should_try_reacquire(gen1, ep1));
    CHECK(se->reacquire_buffers(&err) && se->ready() && se->timers().static_rebuilds > rb0);
    (void)runner->sample_greedy(-1, tok);
    CHECK(runner->eval_tokens(&tok, 1, 6, true).ok());
    CHECK(coord->check_invariants(&err));
    runner.reset();
}

} // namespace

int main(int argc, char ** argv) {
    const char * be_dir = std::getenv("ZWAAN_BACKEND_DIR");
    bool require_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--backend-dir") == 0 && i + 1 < argc) { be_dir = argv[++i]; }
        else if (std::strcmp(argv[i], "--require-gpu") == 0) { require_gpu = true; }
    }
    if (be_dir && be_dir[0] != '\0') { ggml_backend_load_all_from_path(be_dir); }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        ggml_backend_load_all();
        cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (require_gpu && !gpu_dev) {
        std::fprintf(stderr, "[GLM-OWN FAIL] --require-gpu set but no GPU backend available\n");
        return 2;
    }
    CHECK(cpu_dev != nullptr);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    ggml_backend_t gpu_be = gpu_dev ? ggml_backend_dev_init(gpu_dev, nullptr) : nullptr;
    CHECK(cpu_be != nullptr);
    if (gpu_dev) { CHECK(gpu_be != nullptr); }

    const std::string uni_path = "/tmp/zwaan_r42_tiny_olmoe_own.gguf";
    CHECK(write_tiny_olmoe_gguf(TinyOlmoeSpec{}, uni_path));
    auto uni_model = load_model(uni_path, nullptr, 0);
    CHECK(uni_model != nullptr);

    if (cpu_dev && cpu_be && uni_model) {
        test_p0a_host_to_gpu_migration(cpu_dev, cpu_be);
        test_p0b_pending_fence_reclaim(*uni_model);
        test_p0c_public_resize_dispatch(*uni_model);
        test_p0d_compaction(cpu_dev, cpu_be);
        test_p1a_workspace_budget_and_reserve(*uni_model);
        test_p1b_fallback_propagation(*uni_model);
        test_p1c_fences_spectx_and_spec_gate(*uni_model);
        test_p1d_staging_and_concurrency_stress(*uni_model);
        test_p1e_split_exec_reacquire(uni_path, cpu_dev, cpu_be);
        if (gpu_dev && gpu_be) {
            test_gpu_live_event_fence_and_ownership(gpu_dev, gpu_be);
        }
    }

    uni_model.reset();
    std::remove(uni_path.c_str());
    if (gpu_be) { ggml_backend_free(gpu_be); }
    if (cpu_be) { ggml_backend_free(cpu_be); }
    std::printf("[GLM-OWN] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
