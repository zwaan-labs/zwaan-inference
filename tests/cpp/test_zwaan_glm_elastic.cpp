// Zwaan R4-1 GLM Tier-B/C Elastic Coordinator Integration, Fault-Injection & Concurrency Tests.
// Zero libllama dependency: links zwaan_native_{runtime,core} + ggml + ggml-base.
// Tests default-OFF, fixed-address slab invariance, generation/ABA, cross-stream fences,
// PagedKvCache + RecurrentStateStore + ExpertCache ownership contracts, SpecTx shadow isolation,
// allocation failure rollback, cancellation, CUDA Graph bucket hysteresis, and 4-thread TSan stress.

#include "zwaan_buffer_pool.h"
#include "zwaan_expert_cache.h"
#include "zwaan_glm_elastic.h"
#include "zwaan_paged_kv.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_recurrent_state.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[GLM-TEST FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

PagedKvConfig make_pkv_cfg(uint32_t host_blocks, int32_t n_seq_max = 8) {
    PagedKvConfig c{};
    c.n_layers            = 2;
    c.n_head_kv           = 2;
    c.head_dim_k          = 64;
    c.head_dim_v          = 64;
    c.n_ctx               = 512;
    c.n_seq_max           = n_seq_max;
    c.block_size          = 16;
    c.gpu_blocks          = 0;
    c.host_blocks         = host_blocks;
    c.type_k              = GGML_TYPE_F16;
    c.type_v              = GGML_TYPE_F16;
    c.kv_offload          = false;
    c.flash_attn          = true;
    c.enable_kv_rotation  = false;
    c.enable_prefix_cache = true;
    c.enable_checksums    = true;
    c.model_sha256        = "glm-r41-test-sha";
    c.model_revision      = "rev1";
    c.arch_kind           = "qwen2";
    c.rope_config         = "theta=10000";
    c.exec_config         = "cpu_host_test";
    return c;
}

RecurrentStoreConfig make_recr_cfg(int32_t n_seq_max = 4) {
    RecurrentStoreConfig c{};
    c.n_seq_max            = n_seq_max;
    c.offload_to_gpu       = false;
    c.use_pinned_host      = false;
    c.enable_tx_backups    = true;
    c.max_checkpoint_bytes = 16ULL << 20;
    c.max_checkpoints      = 8;
    RecurrentLayerSpec rl{};
    rl.layer_idx     = 0;
    rl.is_recurrent  = true;
    rl.conv_cols     = 3;
    rl.conv_channels = 16;
    rl.ssm_elems     = 64;
    c.layers.push_back(rl);
    return c;
}

void test_default_off_and_slab_init() {
    Qwen2ContextConfig qcfg{};
    CHECK(qcfg.enable_glm_elastic == false);
    CHECK(qcfg.glm_elastic.enabled == false);

    ZwaanBufferPool pool;
    GlmElasticCoordinator coord;
    CHECK(!coord.is_initialized());
    CHECK(coord.slab_base_addr() == 0);
    CHECK(coord.graph_bucket_epoch() == 0);

    GlmElasticConfig bad{};
    bad.n_chunks = 8; bad.chunk_bytes = 4096; bad.alignment = 300; // non power-of-two
    std::string err;
    CHECK(!coord.init(pool, nullptr, bad, &err));

    bad.alignment = 256; bad.kv_reserved_min_chunks = 9;
    CHECK(!coord.init(pool, nullptr, bad, &err));

    GlmElasticConfig no_host{};
    no_host.n_chunks = 8; no_host.chunk_bytes = 4096; no_host.allow_host_slab_fallback = false;
    CHECK(!coord.init(pool, nullptr, no_host, &err));
    CHECK(pool.stats().live_handles == 0);
}

void test_fixed_addr_aba_fence_and_hysteresis() {
    ZwaanBufferPool pool;
    GlmElasticCoordinator coord;
    GlmElasticConfig cfg{};
    cfg.enabled                  = true;
    cfg.chunk_bytes              = 4096;
    cfg.n_chunks                 = 16;
    cfg.kv_reserved_min_chunks   = 4;
    cfg.borrow_quantum           = 4;
    cfg.alignment                = 256;
    cfg.allow_host_slab_fallback = true;
    std::string err;
    CHECK(coord.init(pool, nullptr, cfg, &err));

    const uint64_t base0 = coord.slab_base_addr();
    CHECK(base0 != 0);
    CHECK(coord.slab_total_bytes() == 16ULL * 4096ULL);

    // 50 borrow/reclaim cycles: base address invariant, zero churn, hysteresis bucket stability.
    for (int cyc = 0; cyc < 50; ++cyc) {
        const uint64_t e0 = coord.graph_bucket_epoch();
        std::vector<GlmChunkHandle> ec_h;
        CHECK(coord.borrow_for_expert_cache(2, 0, &ec_h) == GlmStatus::Ok);
        const uint64_t e_b1 = coord.graph_bucket_epoch();
        CHECK(e_b1 == e0 + 1u); // bucket 0 -> 1

        // Intra-bucket grow (2 -> 4, still bucket 1 with borrow_quantum=4): epoch MUST NOT bump!
        std::vector<GlmChunkHandle> ec_h2;
        CHECK(coord.borrow_for_expert_cache(2, 0, &ec_h2) == GlmStatus::Ok);
        CHECK(coord.graph_bucket_epoch() == e_b1);

        // Cross-bucket grow (4 -> 5, bucket 1 -> 2): epoch MUST bump!
        std::vector<GlmChunkHandle> ec_h3;
        CHECK(coord.borrow_for_expert_cache(1, 0, &ec_h3) == GlmStatus::Ok);
        CHECK(coord.graph_bucket_epoch() == e_b1 + 1u);

        for (const auto & h : ec_h3) {
            CHECK(coord.begin_reclaim_ec_chunk(h, static_cast<uint64_t>(cyc * 10 + 1)) == GlmStatus::Ok);
            CHECK(coord.finish_reclaim_after_fence(h) == GlmStatus::ErrFencePending);
        }
        coord.complete_fence(0, static_cast<uint64_t>(cyc * 10 + 1));
        CHECK(coord.poll_reclaim_fences(false) == 1u);
        for (auto & vec : {ec_h, ec_h2}) {
            for (const auto & h : vec) {
                CHECK(coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok);
                CHECK(coord.finish_reclaim_after_fence(h) == GlmStatus::Ok);
            }
        }
        CHECK(coord.slab_base_addr() == base0);
    }

    auto st = coord.stats();
    CHECK(st.addr_changes == 0);
    CHECK(st.dynamic_churn_bytes == 0);
    CHECK(st.free_chunks == 16);
    CHECK(coord.check_invariants(&err));

    // ABA stale generation, double-release, cross-stream hazard, pinned EC protection.
    GlmChunkHandle kv{};
    CHECK(coord.alloc_kv_private(0, false, 0, &kv) == GlmStatus::Ok);
    CHECK(coord.try_borrow_chunk(kv, 0) == GlmStatus::ErrLiveKvPinned);
    CHECK(coord.pin_exec(kv, 1u, 50u) == GlmStatus::Ok);
    CHECK(coord.pin_exec(kv, 2u, 51u) == GlmStatus::ErrCrossStreamHazard);
    CHECK(coord.release_kv_ref(kv) == GlmStatus::ErrLiveKvPinned);
    CHECK(coord.unpin_exec(kv) == GlmStatus::Ok);
    CHECK(coord.unpin_exec(kv) == GlmStatus::ErrDoubleRelease);
    coord.complete_fence(1u, 50u);
    CHECK(coord.release_kv_ref(kv) == GlmStatus::Ok);
    CHECK(coord.release_kv_ref(kv) == GlmStatus::ErrStaleGeneration);
    CHECK(coord.try_borrow_chunk(kv, 0) == GlmStatus::ErrStaleGeneration);

    // Pinned ExpertCache chunk cannot be reclaimed.
    std::vector<GlmChunkHandle> ec_pin;
    CHECK(coord.borrow_for_expert_cache(1, 0, &ec_pin) == GlmStatus::Ok);
    CHECK(coord.pin_exec(ec_pin[0], 1u, 99u) == GlmStatus::Ok);
    CHECK(coord.begin_reclaim_ec_chunk(ec_pin[0], 100u) == GlmStatus::ErrLiveKvPinned);
    CHECK(coord.unpin_exec(ec_pin[0]) == GlmStatus::Ok);
    coord.complete_fence(1u, 100u);
    CHECK(coord.begin_reclaim_ec_chunk(ec_pin[0], 100u) == GlmStatus::Ok);
    CHECK(coord.finish_reclaim_after_fence(ec_pin[0]) == GlmStatus::Ok);

    // P0-4 regression guards:
    // (1) complete_fence must NOT poison Free slots or mismatched generations.
    // (2) try_borrow_chunk must enforce kv_reserved_min_chunks.
    GlmChunkHandle f_kv{};
    CHECK(coord.alloc_kv_private(2, false, 0, &f_kv) == GlmStatus::Ok);
    CHECK(coord.record_stream_fence(f_kv, 3u, 77u, nullptr) == GlmStatus::Ok);
    CHECK(coord.release_kv_ref(f_kv) == GlmStatus::Ok); // deferred to ReclaimingFenceWait
    coord.complete_fence(3u, 77u);
    CHECK(coord.poll_reclaim_fences(false) == 1u);
    // Re-allocate same slot -> new generation; stale complete_fence(3, 999) must NOT advance it.
    GlmChunkHandle f_kv2{};
    CHECK(coord.alloc_kv_private(2, false, 0, &f_kv2) == GlmStatus::Ok);
    CHECK(f_kv2.generation != f_kv.generation);
    CHECK(coord.record_stream_fence(f_kv2, 3u, 1000u, nullptr) == GlmStatus::Ok);
    coord.complete_fence(3u, 999u);
    CHECK(coord.release_kv_ref(f_kv2) == GlmStatus::Ok);
    CHECK(coord.poll_reclaim_fences(false) == 0u);
    coord.complete_fence(3u, 1000u);
    CHECK(coord.poll_reclaim_fences(false) == 1u);

    // Reserve floor via try_borrow_chunk: fill up to 12 borrowed chunks (4 left == reserve).
    std::vector<GlmChunkHandle> fill12;
    CHECK(coord.borrow_for_expert_cache(12, 0, &fill12) == GlmStatus::Ok);
    // Free chunk id 15 (gen=1) cannot be borrowed via try_borrow_chunk because free_n == 4 == kv_reserved_min_chunks.
    GlmChunkHandle probe_free{15u, 1u};
    CHECK(coord.try_borrow_chunk(probe_free, 0) == GlmStatus::ErrBelowKvReserve);
    for (const auto & h : fill12) {
        CHECK(coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok);
        CHECK(coord.finish_reclaim_after_fence(h) == GlmStatus::Ok);
    }
    // Check bipolar internal vs driver VRAM stats directly.
    {
        GlmElasticCoordinator bp;
        GlmBipolarSlabConfig bc{};
        bc.shared_region_bytes = 16u * 4096u;
        bc.kv_block_bytes = 4096u; bc.max_kv_blocks = 16u; bc.kv_reserved_min_blocks = 4u;
        bc.ec_slot_bytes = 8192u; bc.max_ec_slots = 4u;
        bc.ec_base_offset_bytes = bc.shared_region_bytes - 4u * 8192u;
        bc.alignment = 256u; bc.borrow_quantum = 2u; bc.allow_host_slab_fallback = true;
        CHECK(bp.init_bipolar_slab(pool, nullptr, bc, &err));
        std::vector<GlmChunkHandle> ec_bp;
        CHECK(bp.borrow_ec_slots_bipolar(2, 0, true, &ec_bp) == GlmStatus::Ok);
        const auto bpst = bp.stats();
        CHECK(bpst.physical_sharing_active);
        CHECK(bpst.driver_vram_returned_bytes == 0u);
        CHECK(bpst.internal_reclaimable_bytes == bc.shared_region_bytes);
        CHECK(bpst.ec_leased_bytes == 16384u);
        CHECK(bpst.kv_frontier_bytes <= bpst.ec_frontier_bytes);
        CHECK(bp.check_invariants(&err));
        for (const auto & h : ec_bp) {
            CHECK(bp.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok);
            CHECK(bp.finish_reclaim_after_fence(h) == GlmStatus::Ok);
        }
        // Bipolar SpecTx with shadow_chunks > 0 must fail closed; shadow_chunks == 0 freezes EC borrow.
        std::vector<GlmChunkHandle> sh_bad;
        CHECK(bp.begin_spec_tx(1u, 1u, &sh_bad) == GlmStatus::ErrInvalidTransition);
        CHECK(bp.begin_spec_tx(2u, 0u, &sh_bad) == GlmStatus::Ok);
        CHECK(bp.borrow_ec_slots_bipolar(1, 0, false, &sh_bad) == GlmStatus::ErrSpecTxActive);
        CHECK(bp.commit_spec_tx(2u) == GlmStatus::Ok);
        bp.destroy();
    }

    coord.destroy();
    CHECK(pool.stats().live_handles == 0);
}

void test_fault_injection_and_cancellation() {
    ZwaanBufferPool pool;
    GlmElasticCoordinator coord;
    GlmFaultConfig fc{};
    fc.fail_slab_alloc = true;
    coord.set_fault_config(fc);
    GlmElasticConfig cfg{};
    cfg.enabled = true; cfg.chunk_bytes = 4096; cfg.n_chunks = 10;
    cfg.kv_reserved_min_chunks = 4; cfg.allow_host_slab_fallback = true;
    std::string err;
    CHECK(!coord.init(pool, nullptr, cfg, &err));
    CHECK(coord.stats().alloc_failures >= 1);

    // Clear slab fault; inject mid-borrow failure -> atomic rollback (0 leaked chunks).
    fc.fail_slab_alloc = false;
    fc.fail_borrow_on_call = 2;
    coord.set_fault_config(fc);
    CHECK(coord.init(pool, nullptr, cfg, &err));
    std::vector<GlmChunkHandle> leased;
    CHECK(coord.borrow_for_expert_cache(4, 0, &leased) == GlmStatus::ErrAllocFailed);
    CHECK(leased.empty());
    CHECK(coord.stats().free_chunks == 10);

    // Cancellation prevents allocation & borrowing without corrupting live state.
    coord.set_fault_config({});
    GlmChunkHandle live{};
    CHECK(coord.alloc_kv_private(1, false, 0, &live) == GlmStatus::Ok);
    coord.cancel();
    CHECK(coord.is_cancelled());
    GlmChunkHandle denied{};
    CHECK(coord.alloc_kv_private(2, false, 0, &denied) == GlmStatus::ErrCancelled);
    CHECK(coord.borrow_for_expert_cache(1, 0, &leased) == GlmStatus::ErrCancelled);
    coord.reset_cancel();
    CHECK(coord.release_kv_ref(live) == GlmStatus::Ok);
    CHECK(coord.stats().free_chunks == 10);
    CHECK(coord.check_invariants(&err));

    // Verify exact try_borrow_chunk reserve denial with live Free handle (chunk 9 untouched by borrow 0..5).
    std::vector<GlmChunkHandle> six_ec;
    CHECK(coord.borrow_for_expert_cache(6, 0, &six_ec) == GlmStatus::Ok);
    GlmChunkHandle free_h{9u, 1u};
    CHECK(coord.try_borrow_chunk(free_h, 0) == GlmStatus::ErrBelowKvReserve);
    for (const auto & h : six_ec) {
        CHECK(coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok);
        CHECK(coord.finish_reclaim_after_fence(h) == GlmStatus::Ok);
    }

    // Reserve floor blocks over-borrowing.
    CHECK(coord.borrow_for_expert_cache(7, 0, &leased) == GlmStatus::ErrBelowKvReserve);
    CHECK(coord.borrow_for_expert_cache(6, 0, &leased) == GlmStatus::Ok);
    CHECK(coord.stats().free_chunks == 4);
    for (const auto & h : leased) {
        CHECK(coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok);
        CHECK(coord.finish_reclaim_after_fence(h) == GlmStatus::Ok);
    }
    coord.destroy();
    CHECK(pool.stats().live_handles == 0);
}

void test_paged_kv_and_cooperative_reclaim(ggml_backend_t cpu_be) {
    ZwaanBufferPool pool;
    GlmElasticCoordinator coord;
    GlmElasticConfig gcfg{};
    gcfg.enabled = true; gcfg.chunk_bytes = 4096; gcfg.n_chunks = 8;
    gcfg.kv_reserved_min_chunks = 2; gcfg.borrow_quantum = 2;
    gcfg.allow_host_slab_fallback = true;
    std::string err;
    CHECK(coord.init(pool, nullptr, gcfg, &err));

    PagedKvCache pkv;
    CHECK(pkv.allocate(pool, nullptr, nullptr, cpu_be, make_pkv_cfg(8, 4), &err) == PagedKvStatus::Ok);
    pkv.set_glm_coordinator(&coord, KvTier::Host);

    // Borrow 6 chunks for mock ExpertCache, leaving exactly 2 (KV reserve floor).
    std::vector<GlmChunkHandle> ec_leased;
    CHECK(coord.borrow_for_expert_cache(6, 0, &ec_leased) == GlmStatus::Ok);
    coord.set_reclaim_callback([&](uint32_t need) -> bool {
        uint32_t did = 0;
        while (did < need && !ec_leased.empty()) {
            const auto h = ec_leased.back();
            ec_leased.pop_back();
            if (coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok &&
                coord.finish_reclaim_after_fence(h) == GlmStatus::Ok) {
                did++;
            }
        }
        return did > 0;
    });

    // Allocate 3 KV blocks -> first 2 fit in reserve floor; 3rd triggers cooperative EC reclaim!
    BlockHandle b0{}, b1{}, b2{};
    CHECK(pkv.allocate_block(KvTier::Host, b0, &err) == PagedKvStatus::Ok);
    CHECK(pkv.allocate_block(KvTier::Host, b1, &err) == PagedKvStatus::Ok);
    CHECK(pkv.allocate_block(KvTier::Host, b2, &err) == PagedKvStatus::Ok);
    CHECK(coord.stats().reclaim_callbacks >= 1);
    CHECK(ec_leased.size() == 5);

    // Shared immutable prefix survives sibling release & blocks borrowing.
    CHECK(pkv.retain_block(b0, &err) == PagedKvStatus::Ok); // ref=2, SharedImmutable
    CHECK(pkv.release_block(b0, &err) == PagedKvStatus::Ok); // ref=1, still live
    CHECK(coord.stats().kv_shared_chunks >= 1);
    CHECK(pkv.release_block(b0, &err) == PagedKvStatus::Ok); // ref=0, freed

    // Sequence lifecycle + fork + destroy_seq preserves sibling shared prefix.
    int32_t s1 = -1;
    CHECK(pkv.create_seq(1, s1, &err) == PagedKvStatus::Ok);
    CHECK(pkv.set_seq_isolation_domain(0, "shared", &err) == PagedKvStatus::Ok);
    CHECK(pkv.set_seq_isolation_domain(1, "shared", &err) == PagedKvStatus::Ok);
    std::vector<int32_t> toks(16, 42);
    std::vector<int32_t> sids(16, 0);
    std::vector<int32_t> pos(16);
    for (int i = 0; i < 16; ++i) { pos[i] = i; }
    PagedBatchPlan bp{};
    CHECK(pkv.prepare_batch_write(toks.data(), sids.data(), pos.data(), 16, KvTier::Host, bp) == PagedKvStatus::Ok);
    pkv.commit_batch_write(bp);
    pkv.release_exec_pins(bp);
    CHECK(pkv.seal_seq_prefix(0, 16, &err) == PagedKvStatus::Ok);
    int32_t reused = 0;
    CHECK(pkv.fork_seq_prefix(0, 1, 16, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 16);
    CHECK(pkv.destroy_seq(0, &err) == PagedKvStatus::Ok);
    CHECK(pkv.is_seq_active(1));
    CHECK(pkv.seq_n_used(1) == 16);

    CHECK(pkv.destroy_seq(1, &err) == PagedKvStatus::Ok);
    CHECK(pkv.release_block(b1, &err) == PagedKvStatus::Ok);
    CHECK(pkv.release_block(b2, &err) == PagedKvStatus::Ok);
    pkv.reclaim_unused_blocks(KvTier::Host);
    CHECK(pkv.check_invariants(&err));
    CHECK(coord.check_invariants(&err));

    // Remaining leased EC chunks returned before destroy.
    for (const auto & h : ec_leased) {
        CHECK(coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok);
        CHECK(coord.finish_reclaim_after_fence(h) == GlmStatus::Ok);
    }
    CHECK(coord.stats().free_chunks == 8);
    pkv.destroy();
    coord.destroy();
    CHECK(pool.stats().live_handles == 0);
}

void test_recurrent_spec_tx_isolation(ggml_backend_t cpu_be) {
    ZwaanBufferPool pool;
    GlmElasticCoordinator coord;
    GlmElasticConfig gcfg{};
    gcfg.enabled = true; gcfg.chunk_bytes = 4096; gcfg.n_chunks = 12;
    gcfg.kv_reserved_min_chunks = 2; gcfg.allow_host_slab_fallback = true;
    std::string err;
    CHECK(coord.init(pool, nullptr, gcfg, &err));

    PagedKvCache pkv;
    CHECK(pkv.allocate(pool, nullptr, nullptr, cpu_be, make_pkv_cfg(12, 4), &err) == PagedKvStatus::Ok);
    pkv.set_glm_coordinator(&coord, KvTier::Host);

    RecurrentStateStore recr;
    CHECK(recr.allocate(pool, nullptr, nullptr, cpu_be, make_recr_cfg(4), &err) == RecurrentStatus::Ok);

    // Commit prefix token in KV + recurrent state.
    int32_t t0 = 7, s0 = 0, p0 = 0;
    PagedBatchPlan bp0{};
    RecurrentBatchPlan rp0{};
    CHECK(pkv.prepare_batch_write(&t0, &s0, &p0, 1, KvTier::Host, bp0) == PagedKvStatus::Ok);
    CHECK(recr.prepare_batch_write(&t0, &s0, &p0, 1, rp0) == RecurrentStatus::Ok);
    pkv.commit_batch_write(bp0); pkv.release_exec_pins(bp0);
    recr.commit_batch_write(rp0);
    uint64_t prefix_cksum = 0;
    CHECK(recr.compute_seq_checksum(0, prefix_cksum, &err) == RecurrentStatus::Ok);

    // Begin speculative shadow tx: freezes EC borrowing!
    std::vector<GlmChunkHandle> shadows;
    CHECK(coord.begin_spec_tx(100, 2, &shadows) == GlmStatus::Ok);
    std::vector<GlmChunkHandle> denied_ec;
    CHECK(coord.borrow_for_expert_cache(1, 0, &denied_ec) == GlmStatus::ErrSpecTxActive);
    GlmChunkHandle spec_sfx{};
    CHECK(coord.alloc_kv_private(0, true, 100, &spec_sfx) == GlmStatus::Ok);

    // Speculative step rolled back atomically across KV, RecurrentStateStore, and GLM.
    int32_t t1 = 99, p1 = 1;
    PagedBatchPlan bp1{};
    RecurrentBatchPlan rp1{};
    CHECK(pkv.prepare_batch_write(&t1, &s0, &p1, 1, KvTier::Host, bp1) == PagedKvStatus::Ok);
    CHECK(recr.prepare_batch_write(&t1, &s0, &p1, 1, rp1) == RecurrentStatus::Ok);
    pkv.abort_batch_write(bp1);
    CHECK(recr.abort_batch_write(rp1, &err) == RecurrentStatus::Ok);
    CHECK(coord.rollback_spec_tx(100) == GlmStatus::Ok);
    CHECK(coord.try_borrow_chunk(spec_sfx, 0) == GlmStatus::ErrStaleGeneration);
    CHECK(recr.verify_seq_integrity(0, prefix_cksum, &err) == RecurrentStatus::Ok);
    CHECK(pkv.seq_n_used(0) == 1);

    // Commit path promotes suffix cleanly and releases shadows.
    CHECK(coord.begin_spec_tx(101, 2, &shadows) == GlmStatus::Ok);
    GlmChunkHandle acc_sfx{};
    CHECK(coord.alloc_kv_private(0, true, 101, &acc_sfx) == GlmStatus::Ok);
    CHECK(coord.commit_spec_tx(101) == GlmStatus::Ok);
    CHECK(coord.active_tx_epoch() == 0);
    CHECK(coord.release_kv_ref(acc_sfx) == GlmStatus::Ok);

    recr.destroy();
    pkv.destroy();
    coord.destroy();
    CHECK(pool.stats().live_handles == 0);
}

void test_concurrent_reclaim_tsan_stress() {
    ZwaanBufferPool pool;
    GlmElasticCoordinator coord;
    GlmElasticConfig cfg{};
    cfg.enabled = true; cfg.chunk_bytes = 2048; cfg.n_chunks = 64;
    cfg.kv_reserved_min_chunks = 8; cfg.borrow_quantum = 4;
    cfg.allow_host_slab_fallback = true;
    std::string err;
    CHECK(coord.init(pool, nullptr, cfg, &err));

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> fence_gen{1};
    std::atomic<uint64_t> errors{0};

    // Thread 1: sequence create / private KV alloc / destroy_sequence_chunks churn.
    std::thread t_kv([&]() {
        std::mt19937 rng(42);
        for (int iter = 0; iter < 600; ++iter) {
            const int32_t sid = static_cast<int32_t>(rng() % 4);
            std::vector<GlmChunkHandle> mine;
            for (int k = 0; k < 3; ++k) {
                GlmChunkHandle h{};
                if (coord.alloc_kv_private(sid, false, 0, &h) == GlmStatus::Ok) {
                    const uint64_t f = fence_gen.fetch_add(1, std::memory_order_relaxed);
                    (void)coord.pin_exec(h, 1u, f);
                    (void)coord.unpin_exec(h);
                    mine.push_back(h);
                }
            }
            if (!mine.empty()) {
                uint32_t rel = 0, def = 0;
                const GlmStatus dst = coord.destroy_sequence_chunks(sid, &rel, &def);
                if (dst != GlmStatus::Ok && dst != GlmStatus::ErrLiveKvPinned) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        stop.store(true, std::memory_order_release);
    });

    // Thread 2: ExpertCache elastic borrow / reclaim churn.
    std::thread t_ec([&]() {
        std::vector<GlmChunkHandle> leased;
        while (!stop.load(std::memory_order_acquire)) {
            std::vector<GlmChunkHandle> batch;
            if (coord.borrow_for_expert_cache(4, 0, &batch) == GlmStatus::Ok) {
                for (const auto & h : batch) { leased.push_back(h); }
            }
            if (leased.size() >= 8) {
                for (int i = 0; i < 4; ++i) {
                    const auto h = leased.back();
                    leased.pop_back();
                    const uint64_t f = fence_gen.fetch_add(1, std::memory_order_relaxed);
                    if (coord.begin_reclaim_ec_chunk(h, f) == GlmStatus::Ok) {
                        (void)coord.finish_reclaim_after_fence(h);
                    }
                }
            }
        }
        for (const auto & h : leased) {
            if (coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok) {
                (void)coord.finish_reclaim_after_fence(h);
            }
        }
    });

    // Thread 3: Stream fence completer + reclaim poller.
    std::thread t_fence([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            const uint64_t cur = fence_gen.load(std::memory_order_relaxed);
            coord.complete_fence(1u, cur);
            coord.complete_fence(0u, cur);
            (void)coord.poll_reclaim_fences(false);
        }
        const uint64_t final_f = fence_gen.load(std::memory_order_acquire) + 1000u;
        coord.complete_fence(0u, final_f);
        coord.complete_fence(1u, final_f);
        (void)coord.poll_reclaim_fences(false);
    });

    // Thread 4: Continuous invariant & stats reader.
    std::thread t_obs([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            std::string ierr;
            if (!coord.check_invariants(&ierr)) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
            const auto st = coord.stats();
            const uint32_t sum = st.free_chunks + st.kv_private_chunks + st.kv_shared_chunks +
                                 st.spec_shadow_chunks + st.ec_borrowed_chunks + st.ec_in_use_chunks +
                                 st.reclaiming_chunks;
            if (sum != st.total_chunks || st.addr_changes != 0) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    t_kv.join();
    t_ec.join();
    t_fence.join();
    t_obs.join();

    const uint64_t final_f = fence_gen.load(std::memory_order_acquire) + 2000u;
    coord.complete_fence(0u, final_f);
    coord.complete_fence(1u, final_f);
    (void)coord.poll_reclaim_fences(false);

    CHECK(errors.load() == 0);
    CHECK(coord.check_invariants(&err));
    const auto st = coord.stats();
    CHECK(st.free_chunks == 64);
    CHECK(st.addr_changes == 0);
    CHECK(st.dynamic_churn_bytes == 0);
    coord.destroy();
    CHECK(pool.stats().live_handles == 0);
}

void test_expert_cache_api_contract() {
    ExpertCache ec;
    CHECK(ec.glm_coordinator() == nullptr);
    CHECK(ec.allocated_capacity() == 0);
    std::vector<uint32_t> empty_targets;
    std::string err;
    CHECK(!ec.elastic_resize_group_targets(empty_targets, &err));
    CHECK(!ec.reclaim_elastic_slots_for_kv(1));

    ZwaanBufferPool pool;
    GlmElasticCoordinator coord;
    GlmElasticConfig cfg{};
    cfg.enabled = true; cfg.chunk_bytes = 4096; cfg.n_chunks = 8;
    cfg.allow_host_slab_fallback = true;
    CHECK(coord.init(pool, nullptr, cfg, &err));
    ec.attach_glm_coordinator(&coord);
    CHECK(ec.glm_coordinator() == &coord);
    CHECK(!ec.elastic_resize_group_targets(empty_targets, &err));
    ec.attach_glm_coordinator(nullptr);
    coord.destroy();
    CHECK(pool.stats().live_handles == 0);
}

void test_kv_slab_base_and_bucket_epoch_stability(ggml_backend_t cpu_be) {
    ZwaanBufferPool pool;
    GlmElasticCoordinator coord;
    GlmElasticConfig gcfg{};
    gcfg.enabled = true; gcfg.chunk_bytes = 4096; gcfg.n_chunks = 16;
    gcfg.kv_reserved_min_chunks = 4; gcfg.borrow_quantum = 4;
    gcfg.allow_host_slab_fallback = true;
    std::string err;
    CHECK(coord.init(pool, nullptr, gcfg, &err));

    PagedKvCache pkv;
    CHECK(pkv.allocate(pool, nullptr, nullptr, cpu_be, make_pkv_cfg(16, 4), &err) == PagedKvStatus::Ok);
    pkv.set_glm_coordinator(&coord, KvTier::Host);

    const void * base0 = pkv.slab_base_ptr(KvTier::Host);
    const uint64_t layout0 = pkv.layout_epoch();
    const uint64_t bucket0 = coord.graph_bucket_epoch();
    CHECK(base0 != nullptr);

    // 0 -> 2 crosses bucket 0 -> 1 (borrow_quantum == 4).
    std::vector<GlmChunkHandle> ec_small;
    CHECK(coord.borrow_for_expert_cache(2, 0, &ec_small) == GlmStatus::Ok);
    const uint64_t bucket1 = coord.graph_bucket_epoch();
    CHECK(bucket1 == bucket0 + 1u);

    // Intra-bucket borrow (2 -> 4, still bucket 1) and allocating KV blocks advance
    // layout_epoch() every block while slab_base_ptr() and graph_bucket_epoch() stay fixed.
    std::vector<GlmChunkHandle> ec_same_bucket;
    CHECK(coord.borrow_for_expert_cache(2, 0, &ec_same_bucket) == GlmStatus::Ok);
    CHECK(coord.graph_bucket_epoch() == bucket1);

    BlockHandle blks[4]{};
    for (int i = 0; i < 4; ++i) {
        CHECK(pkv.allocate_block(KvTier::Host, blks[i], &err) == PagedKvStatus::Ok);
    }
    CHECK(pkv.layout_epoch() > layout0);
    CHECK(pkv.slab_base_ptr(KvTier::Host) == base0);
    CHECK(coord.graph_bucket_epoch() == bucket1);

    // Crossing borrow_quantum (4 -> 5 chunks, bucket 1 -> 2) MUST advance graph_bucket_epoch().
    std::vector<GlmChunkHandle> ec_cross;
    CHECK(coord.borrow_for_expert_cache(1, 0, &ec_cross) == GlmStatus::Ok);
    CHECK(coord.graph_bucket_epoch() > bucket1);
    CHECK(pkv.slab_base_ptr(KvTier::Host) == base0);

    for (auto & b : blks) { CHECK(pkv.release_block(b, &err) == PagedKvStatus::Ok); }
    pkv.reclaim_unused_blocks(KvTier::Host);
    for (const auto & h : ec_small) {
        CHECK(coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok);
        CHECK(coord.finish_reclaim_after_fence(h) == GlmStatus::Ok);
    }
    for (const auto & h : ec_same_bucket) {
        CHECK(coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok);
        CHECK(coord.finish_reclaim_after_fence(h) == GlmStatus::Ok);
    }
    for (const auto & h : ec_cross) {
        CHECK(coord.begin_reclaim_ec_chunk(h, 0) == GlmStatus::Ok);
        CHECK(coord.finish_reclaim_after_fence(h) == GlmStatus::Ok);
    }
    pkv.destroy();
    coord.destroy();
    CHECK(pool.stats().live_handles == 0);
}

} // namespace

int main(int argc, char ** argv) {
    const char * be_dir = std::getenv("ZWAAN_BACKEND_DIR");
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--backend-dir") == 0) { be_dir = argv[i + 1]; }
    }
    if (be_dir && be_dir[0] != '\0') {
        ggml_backend_load_all_from_path(be_dir);
    }
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        ggml_backend_load_all();
        cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    CHECK(cpu_dev != nullptr);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    CHECK(cpu_be != nullptr);

    test_default_off_and_slab_init();
    test_fixed_addr_aba_fence_and_hysteresis();
    test_fault_injection_and_cancellation();
    if (cpu_be) {
        test_paged_kv_and_cooperative_reclaim(cpu_be);
        test_recurrent_spec_tx_isolation(cpu_be);
        test_kv_slab_base_and_bucket_epoch_stability(cpu_be);
    }
    test_concurrent_reclaim_tsan_stress();
    test_expert_cache_api_contract();

    if (cpu_be) { ggml_backend_free(cpu_be); }
    std::printf("[GLM-TEST] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
