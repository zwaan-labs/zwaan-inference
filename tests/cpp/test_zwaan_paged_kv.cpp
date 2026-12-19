// Zwaan Z2.1 - Z2.3 Paged KV Cache Unit, Property, Fault-Injection & Concurrency Tests.
// Zero libllama dependency: links only libzwaan_native_{runtime,core} + libggml + libggml-base.

#include "zwaan_paged_kv.h"
#include "zwaan_buffer_pool.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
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
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

PagedKvConfig make_cfg(uint32_t block_size, uint32_t gpu_blocks, uint32_t host_blocks, int32_t n_seq_max = 8, bool checksums = true) {
    PagedKvConfig c;
    c.n_layers = 2;
    c.n_head_kv = 2;
    c.head_dim_k = 64;
    c.head_dim_v = 64;
    c.n_ctx = 512;
    c.n_seq_max = n_seq_max;
    c.block_size = block_size;
    c.gpu_blocks = gpu_blocks;
    c.host_blocks = host_blocks;
    c.type_k = GGML_TYPE_F16;
    c.type_v = GGML_TYPE_F16;
    c.kv_offload = (gpu_blocks > 0);
    c.flash_attn = true;
    c.enable_kv_rotation = false;
    c.enable_prefix_cache = true;
    c.enable_checksums = checksums;
    c.model_sha256 = "deadbeef01234567";
    c.model_revision = "rev1";
    c.arch_kind = "qwen2";
    c.rope_config = "theta=1000000";
    c.adapter_id = "";
    c.exec_config = "f16_fa1";
    return c;
}

std::vector<uint8_t> make_pattern(size_t bytes, uint8_t seed) {
    std::vector<uint8_t> v(bytes);
    for (size_t i = 0; i < bytes; ++i) {
        v[i] = static_cast<uint8_t>((seed * 131u + i * 17u + (i >> 3)) & 0xFFu);
    }
    return v;
}

void write_seq_block_pattern(PagedKvCache & kv, int32_t seq_id, uint32_t lb, uint8_t seed) {
    auto handles = kv.seq_block_handles(seq_id);
    CHECK(lb < handles.size());
    const size_t kbytes = kv.k_row_bytes() * kv.block_size();
    const size_t vbytes = kv.v_row_bytes() * kv.block_size();
    for (int32_t il = 0; il < static_cast<int32_t>(kv.config().n_layers); ++il) {
        CHECK(kv.write_block_k_from_host(handles[lb], il, make_pattern(kbytes, static_cast<uint8_t>(seed + il * 7))));
        CHECK(kv.write_block_v_from_host(handles[lb], il, make_pattern(vbytes, static_cast<uint8_t>(seed + il * 13 + 3))));
    }
}

void verify_seq_block_pattern(PagedKvCache & kv, int32_t seq_id, uint32_t lb, uint8_t seed) {
    auto handles = kv.seq_block_handles(seq_id);
    CHECK(lb < handles.size());
    PagedBlockInfo info;
    CHECK(kv.inspect_block(handles[lb], info) == PagedKvStatus::Ok);
    const size_t n_valid = info.valid_tokens;
    const size_t kfull = kv.k_row_bytes() * kv.block_size();
    const size_t vfull = kv.v_row_bytes() * kv.block_size();
    const size_t kvalid = kv.k_row_bytes() * n_valid;
    const size_t vvalid = kv.v_row_bytes() * n_valid;
    std::vector<uint8_t> out;
    for (int32_t il = 0; il < static_cast<int32_t>(kv.config().n_layers); ++il) {
        auto exp_k = make_pattern(kfull, static_cast<uint8_t>(seed + il * 7));
        auto exp_v = make_pattern(vfull, static_cast<uint8_t>(seed + il * 13 + 3));
        CHECK(kv.copy_block_k_to_host(handles[lb], il, out));
        CHECK(out.size() == kfull && std::memcmp(out.data(), exp_k.data(), kvalid) == 0);
        CHECK(kv.copy_block_v_to_host(handles[lb], il, out));
        CHECK(out.size() == vfull && std::memcmp(out.data(), exp_v.data(), vvalid) == 0);
    }
}

void append_tokens(PagedKvCache & kv, int32_t seq_id, const std::vector<int32_t> & toks, KvTier tier) {
    std::vector<int32_t> sids(toks.size(), seq_id);
    std::vector<int32_t> pos(toks.size());
    const int32_t base = kv.seq_n_used(seq_id);
    for (size_t i = 0; i < toks.size(); ++i) { pos[i] = base + static_cast<int32_t>(i); }
    PagedBatchPlan plan;
    CHECK(kv.prepare_batch_write(toks.data(), sids.data(), pos.data(), toks.size(), tier, plan) == PagedKvStatus::Ok);
    kv.commit_batch_write(plan);
    kv.release_exec_pins(plan);
}

void test_config_validation_and_overflow() {
    std::string err;
    PagedKvConfig bad = make_cfg(0, 0, 8);
    CHECK(!validate_paged_kv_config(bad, false, &err));

    bad = make_cfg(16, 4, 0);
    CHECK(!validate_paged_kv_config(bad, false, &err)); // GPU requested without GPU device

    bad = make_cfg(16, 0, 0);
    CHECK(!validate_paged_kv_config(bad, false, &err)); // zero total blocks

    bad = make_cfg(16, 0, std::numeric_limits<uint32_t>::max());
    CHECK(!validate_paged_kv_config(bad, false, &err)); // overflow protection

    bad = make_cfg(16, 0, 4);
    bad.n_head_kv = std::numeric_limits<int64_t>::max() / 4;
    CHECK(!validate_paged_kv_config(bad, false, &err)); // n_embd overflow

    bad = make_cfg(16, 0, 4);
    bad.type_k = GGML_TYPE_F32;
    bad.flash_attn = true;
    CHECK(!validate_paged_kv_config(bad, false, &err));

    bad = make_cfg(16, 0, 4);
    bad.type_v = GGML_TYPE_Q8_0;
    bad.flash_attn = false;
    CHECK(!validate_paged_kv_config(bad, false, &err));

    bad = make_cfg(16, 0, 4);
    bad.type_k = GGML_TYPE_Q8_0;
    bad.type_v = GGML_TYPE_Q8_0;
    CHECK(validate_paged_kv_config(bad, false, &err));
}

void test_handle_lifecycle_and_safety(ggml_backend_dev_t gpu_dev, ggml_backend_t gpu_be, ggml_backend_t cpu_be) {
    ZwaanBufferPool pool;
    PagedKvCache kv;
    const KvTier tier = gpu_dev ? KvTier::Gpu : KvTier::Host;
    auto cfg = make_cfg(16, gpu_dev ? 4u : 0u, 4u);
    std::string err;
    CHECK(kv.allocate(pool, gpu_dev, gpu_be, cpu_be, cfg, &err) == PagedKvStatus::Ok);

    BlockHandle h1{}, h2{};
    CHECK(kv.allocate_block(tier, h1, &err) == PagedKvStatus::Ok);
    CHECK(h1.valid());
    CHECK(kv.retain_block(h1, &err) == PagedKvStatus::Ok);
    PagedBlockInfo info;
    CHECK(kv.inspect_block(h1, info) == PagedKvStatus::Ok);
    CHECK(info.ref_count == 2 && info.state == BlockState::SharedImmutable);

    // Pin blocks free/destroy/demote.
    CHECK(kv.pin_block(h1, &err) == PagedKvStatus::Ok);
    CHECK(kv.release_block(h1, &err) == PagedKvStatus::Ok);
    CHECK(kv.release_block(h1, &err) == PagedKvStatus::BlockPinned);
    CHECK(kv.migrate_block(h1, KvTier::Host, false, &err) == (tier == KvTier::Gpu ? PagedKvStatus::BlockPinned : PagedKvStatus::Ok));
    CHECK(kv.unpin_block(h1, &err) == PagedKvStatus::Ok);
    CHECK(kv.unpin_block(h1, &err) == PagedKvStatus::RefCountUnderflow);

    // Free & verify stale handle + double free protection across reallocation.
    CHECK(kv.release_block(h1, &err) == PagedKvStatus::Ok);
    CHECK(kv.release_block(h1, &err) == PagedKvStatus::StaleHandle);
    CHECK(kv.inspect_block(h1, info) == PagedKvStatus::StaleHandle);

    CHECK(kv.allocate_block(tier, h2, &err) == PagedKvStatus::Ok);
    CHECK(h2.id == h1.id && h2.generation != h1.generation);
    CHECK(kv.retain_block(h1, &err) == PagedKvStatus::StaleHandle);
    CHECK(kv.release_block(h2, &err) == PagedKvStatus::Ok);

    // Invalid handles.
    CHECK(kv.inspect_block(BlockHandle{ 99999u, 1u }, info) == PagedKvStatus::InvalidHandle);
    CHECK(kv.inspect_block(BlockHandle{ 0u, 0u }, info) == PagedKvStatus::InvalidHandle);

    // Deterministic allocation failure injection (call index resets when arming fault config).
    PagedKvFaultConfig fc;
    fc.fail_alloc_on_call = 1;
    kv.set_fault_config(fc);
    BlockHandle a{}, b{};
    CHECK(kv.allocate_block(tier, a, &err) == PagedKvStatus::Ok);
    CHECK(kv.allocate_block(tier, b, &err) == PagedKvStatus::OutOfMemory);
    CHECK(kv.stats().alloc_failures >= 1);
    CHECK(kv.release_block(a, &err) == PagedKvStatus::Ok);
    kv.set_fault_config({});

    // Zero leaked blocks & invariants hold.
    const auto st = kv.stats();
    CHECK(st.gpu_blocks_used == 0 && st.host_blocks_used == 0);
    CHECK(kv.check_invariants(&err));
    kv.destroy();
    CHECK(pool.stats().live_handles == 0);
}

void test_prefix_sharing_cow_and_isolation(ggml_backend_dev_t gpu_dev, ggml_backend_t gpu_be, ggml_backend_t cpu_be) {
    ZwaanBufferPool pool;
    PagedKvCache kv;
    const KvTier tier = KvTier::Host;
    auto cfg = make_cfg(4, gpu_dev ? 4u : 0u, 24u, 8, true);
    std::string err;
    CHECK(kv.allocate(pool, gpu_dev, gpu_be, cpu_be, cfg, &err) == PagedKvStatus::Ok);

    int32_t s1 = -1, s2 = -1, s3 = -1;
    CHECK(kv.create_seq(1, s1, &err) == PagedKvStatus::Ok);
    CHECK(kv.create_seq(2, s2, &err) == PagedKvStatus::Ok);
    CHECK(kv.create_seq(3, s3, &err) == PagedKvStatus::Ok);

    // Cross-tenant reuse disabled by default (empty domain != explicit domain).
    CHECK(kv.set_seq_isolation_domain(s1, "tenantA", &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s2, "tenantA", &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s3, "tenantB", &err) == PagedKvStatus::Ok);

    // 6 tokens -> full block 0 (4 tokens) + partial block 1 (2 tokens).
    append_tokens(kv, s1, { 10, 11, 12, 13, 14, 15 }, tier);
    write_seq_block_pattern(kv, s1, 0, 11);
    write_seq_block_pattern(kv, s1, 1, 22);
    // Re-seal full prefix including partial final block.
    CHECK(kv.seal_seq_prefix(s1, 6, &err) == PagedKvStatus::Ok);

    // Verify strict sub-range inside longer partial block is rejected.
    CHECK(kv.seal_seq_prefix(s1, 5, &err) == PagedKvStatus::InvalidArgument);

    // tenantB cannot attach tenantA's cached prefix.
    int32_t reused = -1;
    CHECK(kv.attach_cached_prefix(s3, { 10, 11, 12, 13, 14, 15, 99 }, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 0);

    // Default private seq 0 also cannot attach tenantA's cached prefix.
    CHECK(kv.attach_cached_prefix(0, { 10, 11, 12, 13, 14, 15 }, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 0);

    // tenantA attaches both full and partial shared blocks (exact 6-token prefix).
    CHECK(kv.attach_cached_prefix(s2, { 10, 11, 12, 13, 14, 15 }, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 6);
    auto h1 = kv.seq_block_handles(s1);
    auto h2 = kv.seq_block_handles(s2);
    CHECK(h1[0] == h2[0] && h1[1] == h2[1]);

    // Hash collision negative control: constant hash must NEVER allow wrong prefix reuse.
    PagedKvFaultConfig fc;
    fc.force_hash_collision = true;
    kv.set_fault_config(fc);
    int32_t s4 = -1;
    CHECK(kv.create_seq(4, s4, &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s4, "tenantA", &err) == PagedKvStatus::Ok);
    append_tokens(kv, s4, { 99, 98, 97, 96 }, tier);
    CHECK(kv.seal_seq_prefix(s4, 4, &err) == PagedKvStatus::Ok);
    int32_t s5 = -1;
    CHECK(kv.create_seq(5, s5, &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s5, "tenantA", &err) == PagedKvStatus::Ok);
    CHECK(kv.attach_cached_prefix(s5, { 10, 11, 12, 13 }, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 0); // constant hash collided with block 0 of s4/s1, operator== must reject mismatch
    // Wait: s1 block 0 is ALSO in prefix_index_ under normal hash, not collision hash; s4 had {99..96} under collision hash!
    CHECK(kv.stats().hash_collisions >= 1);
    kv.set_fault_config({});

    // Checksum corruption negative control.
    fc = {};
    fc.corrupt_block_id = static_cast<int32_t>(h1[0].id);
    kv.set_fault_config(fc);
    int32_t s6 = -1;
    CHECK(kv.create_seq(6, s6, &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s6, "tenantA", &err) == PagedKvStatus::Ok);
    CHECK(kv.attach_cached_prefix(s6, { 10, 11, 12, 13 }, reused, &err) == PagedKvStatus::IntegrityMismatch);
    CHECK(kv.verify_block_integrity(h1[0], &err) == PagedKvStatus::IntegrityMismatch);
    kv.set_fault_config({});

    // Failed COW copy leaves original shared block and sequence untouched!
    fc = {};
    fc.fail_copy_on_call = 0;
    kv.set_fault_config(fc);
    PagedBatchPlan bad_plan;
    int32_t tok7 = 77, pos6 = 6;
    CHECK(kv.prepare_batch_write(&tok7, &s2, &pos6, 1, tier, bad_plan) == PagedKvStatus::TransferFailed);
    CHECK(kv.seq_n_used(s2) == 6);
    CHECK(kv.seq_block_handles(s2)[1] == h1[1]);
    CHECK(kv.stats().cow_failures >= 1);
    kv.set_fault_config({});

    // Successful partial-block COW when appending token at pos=6 to s2: s1 remains unchanged!
    append_tokens(kv, s2, { 77 }, tier);
    auto h2_after = kv.seq_block_handles(s2);
    CHECK(h2_after[0] == h1[0]);     // full block still shared
    CHECK(h2_after[1] != h1[1]);     // partial block copied on write!
    write_seq_block_pattern(kv, s2, 1, 55);
    verify_seq_block_pattern(kv, s1, 1, 22); // s1 untouched!
    verify_seq_block_pattern(kv, s2, 1, 55);

    // Destroy original owner s1; s2 still retains shared block 0 intact!
    CHECK(kv.destroy_seq(s1, &err) == PagedKvStatus::Ok);
    verify_seq_block_pattern(kv, s2, 0, 11);
    CHECK(kv.check_invariants(&err));

    // Fork s2 -> s3 mismatch domain rejected, matching domain accepted.
    CHECK(kv.fork_seq_prefix(s2, s3, 4, reused, &err) == PagedKvStatus::InvalidArgument);
    CHECK(kv.reset_seq(s3, &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s3, "tenantA", &err) == PagedKvStatus::Ok);
    CHECK(kv.fork_seq_prefix(s2, s3, 4, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 4);
    CHECK(kv.seq_block_handles(s3)[0] == kv.seq_block_handles(s2)[0]);

    // Clean up and reclaim unreferenced prefix cache entries.
    CHECK(kv.destroy_seq(s2, &err) == PagedKvStatus::Ok);
    CHECK(kv.destroy_seq(s3, &err) == PagedKvStatus::Ok);
    CHECK(kv.destroy_seq(s4, &err) == PagedKvStatus::Ok);
    CHECK(kv.destroy_seq(s5, &err) == PagedKvStatus::Ok);
    CHECK(kv.destroy_seq(s6, &err) == PagedKvStatus::Ok);
    kv.reclaim_unused_blocks(KvTier::Host);
    kv.reclaim_unused_blocks(KvTier::Gpu);
    const auto st = kv.stats();
    CHECK(st.gpu_blocks_used == 0 && st.host_blocks_used == 0);
    CHECK(kv.check_invariants(&err));
}

void test_audit_regressions(ggml_backend_dev_t gpu_dev, ggml_backend_t gpu_be, ggml_backend_t cpu_be) {
    std::string err;

    // F4 & F5: Reserved private domain spoofing rejected; nested private forks succeed (0->1->2).
    {
        ZwaanBufferPool pool;
        PagedKvCache kv;
        CHECK(kv.allocate(pool, nullptr, nullptr, nullptr, make_cfg(4, 0u, 16u, 8, true), &err) == PagedKvStatus::Ok);
        int32_t s1 = -1, s2 = -1, s3 = -1;
        CHECK(kv.create_seq(1, s1, &err) == PagedKvStatus::Ok);
        CHECK(kv.create_seq(2, s2, &err) == PagedKvStatus::Ok);
        CHECK(kv.create_seq(3, s3, &err) == PagedKvStatus::Ok);
        append_tokens(kv, 0, { 1, 2, 3, 4, 5, 6 }, KvTier::Host);
        int32_t reused = 0;
        CHECK(kv.fork_seq_prefix(0, s1, 6, reused, &err) == PagedKvStatus::Ok && reused == 6);
        CHECK(kv.fork_seq_prefix(s1, s2, 6, reused, &err) == PagedKvStatus::Ok && reused == 6);
        CHECK(kv.fork_seq_prefix(s1, s3, -2, reused, &err) == PagedKvStatus::InvalidArgument);

        const std::string priv_dom = kv.seq_isolation_domain(0);
        CHECK(priv_dom.rfind("__private_seq_", 0) == 0);
        CHECK(kv.destroy_seq(0, &err) == PagedKvStatus::Ok);
        CHECK(kv.destroy_seq(s1, &err) == PagedKvStatus::Ok);
        CHECK(kv.destroy_seq(s2, &err) == PagedKvStatus::Ok);
        CHECK(kv.set_seq_isolation_domain(s3, priv_dom, &err) == PagedKvStatus::InvalidArgument);
        CHECK(kv.set_seq_isolation_domain(s3, "legit_tenant", &err) == PagedKvStatus::Ok);
        CHECK(kv.attach_cached_prefix(s3, { 1, 2, 3, 4, 5, 6 }, reused, &err) == PagedKvStatus::Ok && reused == 0);
        CHECK(kv.destroy_seq(s3, &err) == PagedKvStatus::Ok);
        kv.reclaim_unused_blocks(KvTier::Host);
        CHECK(kv.stats().host_blocks_used == 0);
        CHECK(kv.check_invariants(&err));
    }

    // F3: rollback_seq_range rejects pinned blocks and is atomic across seq_id == -1.
    {
        ZwaanBufferPool pool;
        PagedKvCache kv;
        CHECK(kv.allocate(pool, nullptr, nullptr, nullptr, make_cfg(4, 0u, 16u, 4, false), &err) == PagedKvStatus::Ok);
        int32_t s1 = -1;
        CHECK(kv.create_seq(1, s1, &err) == PagedKvStatus::Ok);
        append_tokens(kv, 0, { 1, 2, 3, 4 }, KvTier::Host);
        append_tokens(kv, s1, { 1, 2, 3, 4, 5, 6, 7, 8 }, KvTier::Host);
        CHECK(kv.rollback_seq_range(-1, 2, 5, &err) == PagedKvStatus::InvalidArgument);
        CHECK(kv.seq_n_used(0) == 4 && kv.seq_n_used(s1) == 8); // atomic!
        CHECK(kv.rollback_seq_range(0, 3, 1, &err) == PagedKvStatus::InvalidArgument);
        const auto h0 = kv.seq_block_handles(0)[0];
        CHECK(kv.pin_block(h0, &err) == PagedKvStatus::Ok);
        CHECK(kv.rollback_seq_range(0, 0, -1, &err) == PagedKvStatus::BlockPinned);
        CHECK(kv.seq_n_used(0) == 4);
        CHECK(kv.unpin_block(h0, &err) == PagedKvStatus::Ok);
        CHECK(kv.rollback_seq_range(0, 0, -1, &err) == PagedKvStatus::Ok);
        CHECK(kv.seq_n_used(0) == 0);
        CHECK(kv.check_invariants(&err));
    }

    if (gpu_dev && gpu_be) {
        // F1, F3 (migrating), and F6 (real byte corruption preserves source slot on migration).
        ZwaanBufferPool pool;
        PagedKvCache kv;
        CHECK(kv.allocate(pool, gpu_dev, gpu_be, cpu_be, make_cfg(4, 4u, 4u, 4, true), &err) == PagedKvStatus::Ok);
        append_tokens(kv, 0, { 1, 2, 3, 4 }, KvTier::Gpu);
        write_seq_block_pattern(kv, 0, 0, 77);
        CHECK(kv.seal_seq_prefix(0, 4, &err) == PagedKvStatus::Ok);
        const auto h = kv.seq_block_handles(0)[0];

        PagedKvFaultConfig fc;
        fc.skip_transfer_completion = true;
        kv.set_fault_config(fc);
        CHECK(kv.migrate_block(h, KvTier::Host, true, &err) == PagedKvStatus::Ok);
        // Destroying last owner of sealed migrating block MUST preserve BlockState::Migrating!
        CHECK(kv.destroy_seq(0, &err) == PagedKvStatus::Ok);
        PagedBlockInfo bi{};
        CHECK(kv.inspect_block(h, bi) == PagedKvStatus::Ok);
        CHECK(bi.state == BlockState::Migrating && bi.migration_active && bi.ref_count == 0);
        CHECK(kv.check_invariants(&err));
        kv.set_fault_config({});
        CHECK(kv.complete_migration(h, &err) == PagedKvStatus::Ok);
        CHECK(kv.inspect_block(h, bi) == PagedKvStatus::Ok);
        CHECK(bi.state == BlockState::SharedImmutable && !bi.migration_active && bi.tier == KvTier::Host);
        CHECK(kv.reclaim_unused_blocks(KvTier::Host) == 1);
        CHECK(kv.stats().gpu_blocks_used == 0 && kv.stats().host_blocks_used == 0);
        CHECK(kv.check_invariants(&err));

        // Unsealed migrating block blocks destroy_seq, reset_seq, and rollback_seq_range cleanly.
        int32_t s0 = -1;
        CHECK(kv.create_seq(0, s0, &err) == PagedKvStatus::Ok);
        append_tokens(kv, 0, { 9, 8, 7, 6 }, KvTier::Gpu);
        write_seq_block_pattern(kv, 0, 0, 88);
        const auto hu = kv.seq_block_handles(0)[0];
        fc = {}; fc.skip_transfer_completion = true;
        kv.set_fault_config(fc);
        CHECK(kv.migrate_block(hu, KvTier::Host, true, &err) == PagedKvStatus::Ok);
        CHECK(kv.destroy_seq(0, &err) == PagedKvStatus::TransferIncomplete);
        CHECK(kv.reset_seq(0, &err) == PagedKvStatus::TransferIncomplete);
        CHECK(kv.rollback_seq_range(0, 0, -1, &err) == PagedKvStatus::TransferIncomplete);
        CHECK(kv.seq_n_used(0) == 4);
        kv.set_fault_config({});
        CHECK(kv.complete_migration(hu, &err) == PagedKvStatus::Ok);
        CHECK(kv.destroy_seq(0, &err) == PagedKvStatus::Ok);
        CHECK(kv.check_invariants(&err));

        // F6: REAL byte flip in slab tensor is detected before commit and preserves source slot.
        CHECK(kv.create_seq(0, s0, &err) == PagedKvStatus::Ok);
        append_tokens(kv, 0, { 3, 4, 5, 6 }, KvTier::Gpu);
        write_seq_block_pattern(kv, 0, 0, 91);
        CHECK(kv.seal_seq_prefix(0, 4, &err) == PagedKvStatus::Ok);
        const auto hc = kv.seq_block_handles(0)[0];
        CHECK(kv.inspect_block(hc, bi) == PagedKvStatus::Ok);
        const size_t off = static_cast<size_t>(bi.slot_index) * kv.block_size() * kv.k_row_bytes();
        uint8_t flipped = 0xAAu;
        ggml_backend_tensor_set(kv.k_layer(0, KvTier::Gpu), &flipped, off, 1);
        CHECK(kv.verify_block_integrity(hc, &err) == PagedKvStatus::IntegrityMismatch);
        const uint64_t d2h_before = kv.stats().mig_d2h_count;
        CHECK(kv.migrate_block(hc, KvTier::Host, false, &err) == PagedKvStatus::IntegrityMismatch);
        CHECK(kv.inspect_block(hc, bi) == PagedKvStatus::Ok);
        CHECK(bi.tier == KvTier::Gpu && !bi.migration_active);
        CHECK(kv.stats().mig_d2h_count == d2h_before);
        CHECK(kv.destroy_seq(0, &err) == PagedKvStatus::Ok);
        kv.reclaim_unused_blocks(KvTier::Gpu);
        CHECK(kv.check_invariants(&err));
    }
}

void test_heterogeneous_migration_and_eviction(ggml_backend_dev_t gpu_dev, ggml_backend_t gpu_be, ggml_backend_t cpu_be) {
    if (!gpu_dev || !gpu_be) {
        std::printf("[SKIP] test_heterogeneous_migration_and_eviction (no GPU device)\n");
        return;
    }
    ZwaanBufferPool pool;
    PagedKvCache kv;
    auto cfg = make_cfg(4, 2u, 4u, 4, true); // intentionally tiny 2-block GPU slab to force pressure!
    std::string err;
    CHECK(kv.allocate(pool, gpu_dev, gpu_be, cpu_be, cfg, &err) == PagedKvStatus::Ok);

    int32_t s0 = 0, s1 = -1;
    CHECK(kv.create_seq(1, s1, &err) == PagedKvStatus::Ok);
    append_tokens(kv, s0, { 1, 2, 3, 4, 5, 6 }, KvTier::Gpu); // uses both GPU blocks!
    write_seq_block_pattern(kv, s0, 0, 41);
    write_seq_block_pattern(kv, s0, 1, 42);
    auto h0 = kv.seq_block_handles(s0);

    // Sync round trip GPU -> Host -> GPU preserves exact bytes & checksum.
    CHECK(kv.migrate_block(h0[0], KvTier::Host, false, &err) == PagedKvStatus::Ok);
    PagedBlockInfo info;
    CHECK(kv.inspect_block(h0[0], info) == PagedKvStatus::Ok);
    CHECK(info.tier == KvTier::Host);
    verify_seq_block_pattern(kv, s0, 0, 41);

    CHECK(kv.migrate_block(h0[0], KvTier::Gpu, false, &err) == PagedKvStatus::Ok);
    CHECK(kv.inspect_block(h0[0], info) == PagedKvStatus::Ok);
    CHECK(info.tier == KvTier::Gpu);
    verify_seq_block_pattern(kv, s0, 0, 41);

    // Async migration + skip_transfer_completion negative control.
    PagedKvFaultConfig fc;
    fc.skip_transfer_completion = true;
    kv.set_fault_config(fc);
    CHECK(kv.migrate_block(h0[1], KvTier::Host, true, &err) == PagedKvStatus::Ok);
    CHECK(kv.inspect_block(h0[1], info) == PagedKvStatus::Ok);
    CHECK(info.migration_active && info.tier == KvTier::Gpu);
    KvTier rt = KvTier::Host;
    int64_t rslot = -1;
    CHECK(kv.resolve_position(s0, 4, rt, rslot) == PagedKvStatus::TransferIncomplete);
    CHECK(kv.complete_migration(h0[1], &err) == PagedKvStatus::TransferIncomplete);
    kv.set_fault_config({});
    CHECK(kv.complete_migration(h0[1], &err) == PagedKvStatus::Ok);
    CHECK(kv.inspect_block(h0[1], info) == PagedKvStatus::Ok);
    CHECK(!info.migration_active && info.tier == KvTier::Host);
    verify_seq_block_pattern(kv, s0, 1, 42);

    // Transfer failure rollback leaves original copy intact.
    fc = {};
    fc.fail_copy_on_call = 0;
    kv.set_fault_config(fc);
    CHECK(kv.migrate_block(h0[1], KvTier::Gpu, false, &err) == PagedKvStatus::TransferFailed);
    CHECK(kv.inspect_block(h0[1], info) == PagedKvStatus::Ok);
    CHECK(info.tier == KvTier::Host && !info.migration_active);
    verify_seq_block_pattern(kv, s0, 1, 42);
    kv.set_fault_config({});

    // Simulated GPU exhaustion returns OutOfMemory cleanly.
    fc = {};
    fc.force_gpu_exhaustion = true;
    kv.set_fault_config(fc);
    CHECK(kv.migrate_block(h0[1], KvTier::Gpu, false, &err) == PagedKvStatus::OutOfMemory);
    kv.set_fault_config({});

    // Pressure-driven demotion: bring s0 block 1 back to Gpu (2/2 full), then append s1 on Gpu -> s0 block demotes to Host!
    CHECK(kv.migrate_block(h0[1], KvTier::Gpu, false, &err) == PagedKvStatus::Ok);
    append_tokens(kv, s1, { 21, 22, 23, 24 }, KvTier::Gpu);
    CHECK(kv.stats().evictions >= 1);
    verify_seq_block_pattern(kv, s0, 0, 41);
    verify_seq_block_pattern(kv, s0, 1, 42);

    // Promoting a 3-block sequence into a 2-block GPU slab must fail atomically with OutOfMemory.
    CHECK(kv.migrate_seq(s0, KvTier::Host, false, &err) == PagedKvStatus::Ok);
    append_tokens(kv, s0, { 7, 8, 9 }, KvTier::Host); // now 3 blocks on Host
    PagedBatchPlan too_big;
    int32_t tok = 10, pos = 9;
    CHECK(kv.prepare_batch_write(&tok, &s0, &pos, 1, KvTier::Gpu, too_big) == PagedKvStatus::OutOfMemory);
    CHECK(kv.seq_n_used(s0) == 9);
    CHECK(kv.check_invariants(&err));

    CHECK(kv.destroy_seq(s0, &err) == PagedKvStatus::Ok);
    CHECK(kv.destroy_seq(s1, &err) == PagedKvStatus::Ok);
    CHECK(kv.stats().gpu_blocks_used == 0 && kv.stats().host_blocks_used == 0);

    // Addendum §3: Lossless physical tier migration preserves logical PrefixIdentity, seal validity,
    // and checksum across GPU <-> Host without recomputation.
    {
        ZwaanBufferPool pool2;
        PagedKvCache kv2;
        CHECK(kv2.allocate(pool2, gpu_dev, gpu_be, cpu_be, make_cfg(4, 2u, 4u, 4, true), &err) == PagedKvStatus::Ok);
        int32_t a = 0, b = -1;
        CHECK(kv2.create_seq(1, b, &err) == PagedKvStatus::Ok);
        CHECK(kv2.set_seq_isolation_domain(a, "tier_inv", &err) == PagedKvStatus::Ok);
        CHECK(kv2.set_seq_isolation_domain(b, "tier_inv", &err) == PagedKvStatus::Ok);
        append_tokens(kv2, a, { 1, 2, 3, 4 }, KvTier::Gpu);
        write_seq_block_pattern(kv2, a, 0, 53);
        CHECK(kv2.seal_seq_prefix(a, 4, &err) == PagedKvStatus::Ok);
        const auto ha = kv2.seq_block_handles(a)[0];
        CHECK(kv2.migrate_block(ha, KvTier::Host, false, &err) == PagedKvStatus::Ok);
        CHECK(kv2.verify_block_integrity(ha, &err) == PagedKvStatus::Ok);
        int32_t reused = 0;
        CHECK(kv2.attach_cached_prefix(b, { 1, 2, 3, 4 }, reused, &err) == PagedKvStatus::Ok);
        CHECK(reused == 4 && kv2.seq_block_handles(b)[0] == ha);
        CHECK(kv2.migrate_block(ha, KvTier::Gpu, false, &err) == PagedKvStatus::Ok);
        CHECK(kv2.verify_block_integrity(ha, &err) == PagedKvStatus::Ok);
        verify_seq_block_pattern(kv2, b, 0, 53);
        CHECK(kv2.destroy_seq(a, &err) == PagedKvStatus::Ok);
        CHECK(kv2.destroy_seq(b, &err) == PagedKvStatus::Ok);
        kv2.reclaim_unused_blocks(KvTier::Gpu);
        kv2.reclaim_unused_blocks(KvTier::Host);
        CHECK(kv2.stats().gpu_blocks_used == 0 && kv2.stats().host_blocks_used == 0);
        CHECK(kv2.check_invariants(&err));
    }
}

void test_randomized_lifecycle_and_concurrency() {
    ZwaanBufferPool pool;
    PagedKvCache kv;
    auto cfg = make_cfg(4, 0u, 128u, 16, false);
    std::string err;
    CHECK(kv.allocate(pool, nullptr, nullptr, nullptr, cfg, &err) == PagedKvStatus::Ok);
    CHECK(kv.destroy_seq(0, &err) == PagedKvStatus::Ok);

    // Randomized single-threaded lifecycle stress (5,000 ops).
    std::mt19937 rng(20261219);
    std::vector<int32_t> active_seqs;
    for (int step = 0; step < 5000; ++step) {
        const int op = static_cast<int>(rng() % 100);
        if (op < 25 || active_seqs.empty()) {
            int32_t sid = -1;
            if (kv.create_seq(-1, sid, &err) == PagedKvStatus::Ok) {
                kv.set_seq_isolation_domain(sid, (rng() % 2 == 0) ? "domA" : "domB", &err);
                active_seqs.push_back(sid);
            }
        } else if (op < 65) {
            const int32_t sid = active_seqs[rng() % active_seqs.size()];
            const int32_t cur = kv.seq_n_used(sid);
            if (cur < 20) {
                const int32_t n = 1 + static_cast<int32_t>(rng() % 3);
                std::vector<int32_t> toks(n), sids(n, sid), poss(n);
                for (int i = 0; i < n; ++i) {
                    toks[i] = static_cast<int32_t>(1 + (rng() % 5));
                    poss[i] = cur + i;
                }
                PagedBatchPlan plan;
                if (kv.prepare_batch_write(toks.data(), sids.data(), poss.data(), n, KvTier::Host, plan) == PagedKvStatus::Ok) {
                    if (rng() % 5 == 0) {
                        kv.abort_batch_write(plan);
                    } else {
                        kv.commit_batch_write(plan);
                        kv.release_exec_pins(plan);
                    }
                }
            }
        } else if (op < 78) {
            const int32_t sid = active_seqs[rng() % active_seqs.size()];
            const int32_t cur = kv.seq_n_used(sid);
            if (cur > 0) {
                kv.rollback_seq_range(sid, static_cast<int32_t>(rng() % (cur + 1)), -1, &err);
            }
        } else if (op < 88) {
            const int32_t src = active_seqs[rng() % active_seqs.size()];
            int32_t dst = -1;
            if (kv.seq_n_used(src) > 0 && kv.create_seq(-1, dst, &err) == PagedKvStatus::Ok) {
                kv.set_seq_isolation_domain(dst, kv.seq_isolation_domain(src), &err);
                int32_t reused = 0;
                kv.fork_seq_prefix(src, dst, kv.seq_n_used(src), reused, &err);
                active_seqs.push_back(dst);
            }
        } else if (op < 94) {
            const int32_t sid = active_seqs[rng() % active_seqs.size()];
            kv.reset_seq(sid, &err);
        } else {
            const size_t idx = rng() % active_seqs.size();
            const int32_t sid = active_seqs[idx];
            kv.destroy_seq(sid, &err);
            active_seqs.erase(active_seqs.begin() + static_cast<std::ptrdiff_t>(idx));
        }
        if ((step % 50) == 0) {
            CHECK(kv.check_invariants(&err));
        }
    }
    for (int32_t sid : active_seqs) {
        CHECK(kv.destroy_seq(sid, &err) == PagedKvStatus::Ok);
    }
    kv.reclaim_unused_blocks(KvTier::Host);
    CHECK(kv.stats().host_blocks_used == 0);
    CHECK(kv.check_invariants(&err));

    // Concurrent multi-thread ownership/isolation stress (TSan target!).
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 200; ++iter) {
                int32_t sid = -1;
                std::string terr;
                if (kv.create_seq(-1, sid, &terr) != PagedKvStatus::Ok) { continue; }
                kv.set_seq_isolation_domain(sid, "shared", &terr);
                std::vector<int32_t> toks = { 1, 2, 3, 4, t + 10 };
                std::vector<int32_t> sids(toks.size(), sid);
                std::vector<int32_t> poss = { 0, 1, 2, 3, 4 };
                PagedBatchPlan plan;
                if (kv.prepare_batch_write(toks.data(), sids.data(), poss.data(), toks.size(), KvTier::Host, plan) == PagedKvStatus::Ok) {
                    kv.commit_batch_write(plan);
                    kv.release_exec_pins(plan);
                    kv.seal_seq_prefix(sid, 4, &terr);
                }
                if (kv.destroy_seq(sid, &terr) != PagedKvStatus::Ok) { ok.store(false); }
            }
        });
    }
    for (auto & th : threads) { th.join(); }
    CHECK(ok.load());
    kv.reclaim_unused_blocks(KvTier::Host);
    CHECK(kv.stats().host_blocks_used == 0);
    CHECK(kv.check_invariants(&err));

    // Z3 follow-up checks: duplicate (seq_id, pos) rejection, has_checksum flag, and seq_block_slots.
    {
        int32_t dsid = -1;
        CHECK(kv.create_seq(-1, dsid, &err) == PagedKvStatus::Ok);
        std::vector<int32_t> dtoks = { 7, 8 };
        std::vector<int32_t> dsids = { dsid, dsid };
        std::vector<int32_t> dpos_dup = { 0, 0 };
        PagedBatchPlan dplan;
        CHECK(kv.prepare_batch_write(dtoks.data(), dsids.data(), dpos_dup.data(), 2, KvTier::Host, dplan) == PagedKvStatus::InvalidArgument);
        CHECK(dplan.aborted);
        std::vector<int32_t> dpos_ok = { 0, 1 };
        CHECK(kv.prepare_batch_write(dtoks.data(), dsids.data(), dpos_ok.data(), 2, KvTier::Host, dplan) == PagedKvStatus::Ok);
        kv.commit_batch_write(dplan);
        kv.release_exec_pins(dplan);
        std::vector<uint32_t> slots;
        CHECK(kv.seq_block_slots(dsid, slots) && slots.size() == 1);
        const auto handles = kv.seq_block_handles(dsid);
        PagedBlockInfo bi{};
        CHECK(handles.size() == 1 && kv.inspect_block(handles[0], bi) == PagedKvStatus::Ok);
        CHECK(bi.slot_index == slots[0]);
        CHECK(!bi.has_checksum); // enable_checksums=false in this randomized fixture
        CHECK(kv.destroy_seq(dsid, &err) == PagedKvStatus::Ok);
        kv.reclaim_unused_blocks(KvTier::Host);
        CHECK(kv.check_invariants(&err));
    }
    // Also verify has_checksum=true when enable_checksums=true.
    {
        ZwaanBufferPool cpool;
        PagedKvCache ckv;
        auto ccfg = make_cfg(2, 0u, 8u, 16, true);
        CHECK(ckv.allocate(cpool, nullptr, nullptr, nullptr, ccfg, &err) == PagedKvStatus::Ok);
        std::vector<int32_t> ctoks = { 3, 4 };
        std::vector<int32_t> csids = { 0, 0 };
        std::vector<int32_t> cposs = { 0, 1 };
        PagedBatchPlan cplan;
        CHECK(ckv.prepare_batch_write(ctoks.data(), csids.data(), cposs.data(), 2, KvTier::Host, cplan) == PagedKvStatus::Ok);
        ckv.commit_batch_write(cplan);
        ckv.release_exec_pins(cplan);
        const auto ch = ckv.seq_block_handles(0);
        PagedBlockInfo cbi{};
        CHECK(ch.size() == 1 && ckv.inspect_block(ch[0], cbi) == PagedKvStatus::Ok && cbi.has_checksum);
        CHECK(ckv.verify_block_integrity(ch[0], &err) == PagedKvStatus::Ok);
    }
}

} // namespace

int main() {
    const char * ggml_dir = std::getenv("ZWAAN_GGML_BIN");
    ggml_backend_load_all_from_path((ggml_dir && ggml_dir[0]) ? ggml_dir : "/tmp/z2-ggml-bin");
    ggml_backend_dev_t gpu_dev = nullptr;
    ggml_backend_t gpu_be = nullptr;
    ggml_backend_t cpu_be = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto dt = ggml_backend_dev_type(d);
        if (!gpu_dev && (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            gpu_dev = d;
            gpu_be = ggml_backend_dev_init(d, nullptr);
        } else if (!cpu_be && dt == GGML_BACKEND_DEVICE_TYPE_CPU) {
            cpu_be = ggml_backend_dev_init(d, nullptr);
        }
    }

    test_config_validation_and_overflow();
    test_handle_lifecycle_and_safety(gpu_dev, gpu_be, cpu_be);
    test_prefix_sharing_cow_and_isolation(gpu_dev, gpu_be, cpu_be);
    test_heterogeneous_migration_and_eviction(gpu_dev, gpu_be, cpu_be);
    test_audit_regressions(gpu_dev, gpu_be, cpu_be);
    test_randomized_lifecycle_and_concurrency();

    if (gpu_be) { ggml_backend_free(gpu_be); }
    if (cpu_be) { ggml_backend_free(cpu_be); }

    std::printf("test_zwaan_paged_kv: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
