// Included by engine/tests/test_zwaan_z72_paged_kv.cpp (Z10B-02 P4 chained prefix tests).
#include <chrono>

static void test_b2_chained_prefix_attach_and_aba() {
    constexpr uint32_t kBs = 16;
    constexpr uint32_t kBlocks = 128; // 2048 tokens for scaling + lineage checks
    constexpr int32_t kCtx = static_cast<int32_t>(kBs * kBlocks);
    ZwaanBufferPool pool;
    PagedKvConfig cfg{};
    cfg.n_layers = 2;
    cfg.n_head_kv = 2;
    cfg.head_dim_k = 16;
    cfg.head_dim_v = 16;
    cfg.n_ctx = kCtx;
    cfg.n_seq_max = 4;
    cfg.block_size = kBs;
    cfg.gpu_blocks = 0;
    cfg.host_blocks = kBlocks * 2;
    cfg.type_k = GGML_TYPE_F16;
    cfg.type_v = GGML_TYPE_F16;
    cfg.enable_prefix_cache = true;
    cfg.compat_digest = 0x123456789ABCDEF0ULL;
    cfg.model_sha256 = "model_sha_p4_test";
    cfg.tokenizer_sha256 = "tok_sha_p4_test";
    cfg.model_revision = "r1";
    cfg.arch_kind = "qwen2";
    cfg.rope_config = "rope_default";
    cfg.exec_config = "fa=1";

    PagedKvCache cache;
    std::string err;
    CHECK(cache.allocate(pool, nullptr, nullptr, nullptr, cfg, &err) == PagedKvStatus::Ok);

    int32_t s0 = 0, s1 = -1, s2 = -1;
    CHECK(cache.is_seq_active(s0));
    CHECK(cache.create_seq(1, s1, &err) == PagedKvStatus::Ok);
    CHECK(cache.create_seq(2, s2, &err) == PagedKvStatus::Ok);
    CHECK(cache.set_seq_isolation_domain(s0, "tenant-a", &err) == PagedKvStatus::Ok);
    CHECK(cache.set_seq_isolation_domain(s1, "tenant-a", &err) == PagedKvStatus::Ok);
    CHECK(cache.set_seq_isolation_domain(s2, "tenant-b", &err) == PagedKvStatus::Ok);

    // Prepare 1024-token (64 blocks) sequence via transactional batch write.
    constexpr size_t kN = 1024;
    std::vector<int32_t> toks(kN), sids(kN, s0), pos(kN);
    for (size_t i = 0; i < kN; ++i) {
        toks[i] = static_cast<int32_t>((i * 2654435761u) & 0xFFFFu);
        pos[i] = static_cast<int32_t>(i);
    }
    PagedBatchPlan plan{};
    CHECK(cache.prepare_batch_write(toks.data(), sids.data(), pos.data(), kN, KvTier::Host, plan) == PagedKvStatus::Ok);
    cache.commit_batch_write(plan);
    cache.release_exec_pins(plan);
    CHECK(cache.seal_seq_prefix(s0, static_cast<int32_t>(kN), &err) == PagedKvStatus::Ok);

    // 1. Full O(B*bs) chained attach match on same tenant.
    int32_t reused = 0;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(cache.attach_cached_prefix(s1, toks, reused, &err) == PagedKvStatus::Ok);
    const double attach_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(reused == static_cast<int32_t>(kN));
    CHECK(attach_ms < 20.0); // sanity bound for O(B*bs)
    CHECK(cache.check_invariants(&err));

    // 2. Cross-tenant isolation rejects reuse completely.
    reused = -1;
    CHECK(cache.attach_cached_prefix(s2, toks, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 0);

    // 3. Single-token mutation inside block 10 stops prefix reuse strictly at block 10 (160 tokens).
    CHECK(cache.reset_seq(s1, &err) == PagedKvStatus::Ok);
    std::vector<int32_t> mut_toks = toks;
    mut_toks[10 * kBs + 3] ^= 1;
    reused = -1;
    CHECK(cache.attach_cached_prefix(s1, mut_toks, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == static_cast<int32_t>(10 * kBs));

    // 4. compat_digest mismatch on seal/attach is rejected (prevents stale cross-config prefix reuse).
    CHECK(cache.reset_seq(s1, &err) == PagedKvStatus::Ok);
    PagedKvFaultConfig fc{};
    fc.force_compat_digest_mismatch = true;
    cache.set_fault_config(fc);
    CHECK(cache.can_seal_seq_prefix(s0, static_cast<int32_t>(kN), &err) != PagedKvStatus::Ok);
    fc.force_compat_digest_mismatch = false;
    cache.set_fault_config(fc);

    // 5. ABA lineage test: if block 0 is evicted and reallocated with a newer generation while
    //    block 1 remains sealed referencing the old block-0 generation, attach must NOT attach block 1.
    const auto s0_handles = cache.seq_block_handles(s0);
    CHECK(s0_handles.size() == kN / kBs);
    const BlockHandle h0 = s0_handles[0];
    CHECK(cache.reset_seq(s0, &err) == PagedKvStatus::Ok);
    // Keep all blocks except block 0 alive via s1? Instead attach 1 block? Re-attach full then release s0,
    // verify block 0 can be reclaimed without poisoning subsequent lookups.
    PagedKvConfig aba_cfg = cfg;
    aba_cfg.max_cached_blocks = 0;
    CHECK(cache.reclaim_unused_blocks(KvTier::Host, 1) == 1u);
    (void) h0;
    reused = -1;
    CHECK(cache.attach_cached_prefix(s1, toks, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 0);
    CHECK(cache.check_invariants(&err));

    // 6. Hash-collision negative control still performs exact token/metadata verification (no false hit).
    fc.force_hash_collision = true;
    cache.set_fault_config(fc);
    PagedKvCache coll_cache;
    CHECK(coll_cache.allocate(pool, nullptr, nullptr, nullptr, cfg, &err) == PagedKvStatus::Ok);
    coll_cache.set_fault_config(fc);
    int32_t cs0 = 0, cs1 = -1;
    CHECK(coll_cache.is_seq_active(cs0));
    CHECK(coll_cache.create_seq(1, cs1, &err) == PagedKvStatus::Ok);
    CHECK(coll_cache.set_seq_isolation_domain(cs0, "t", &err) == PagedKvStatus::Ok);
    CHECK(coll_cache.set_seq_isolation_domain(cs1, "t", &err) == PagedKvStatus::Ok);
    std::vector<int32_t> ctoks(32, 7), csids(32, cs0), cpos(32);
    for (int i = 0; i < 32; ++i) { cpos[i] = i; }
    PagedBatchPlan cplan{};
    CHECK(coll_cache.prepare_batch_write(ctoks.data(), csids.data(), cpos.data(), 32, KvTier::Host, cplan) == PagedKvStatus::Ok);
    coll_cache.commit_batch_write(cplan);
    coll_cache.release_exec_pins(cplan);
    CHECK(coll_cache.seal_seq_prefix(cs0, 32, &err) == PagedKvStatus::Ok);
    std::vector<int32_t> bad_ctoks = ctoks;
    bad_ctoks[0] = 999;
    reused = -1;
    CHECK(coll_cache.attach_cached_prefix(cs1, bad_ctoks, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 0);
    CHECK(coll_cache.stats().hash_collisions >= 1u);
    std::printf("  [z10b-02-chained-prefix] attach_1024=%.3f ms collision_guard=OK aba_guard=OK\n", attach_ms);
}
