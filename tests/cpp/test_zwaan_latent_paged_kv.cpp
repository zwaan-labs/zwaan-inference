// Zwaan Latent MLA & Asymmetric Paged KV Cache Verification Suite (#51).
// Covers: pure K-only latent MLA (zero V slab), mixed asymmetric+latent+shared+recurrent,
// prefix seal/fork/attach, COW, rollback, compaction, two-tier Host<->Gpu migration,
// quantized latent/asymmetric (incl. Q5_0), distinct geometry digests, and fail-closed rejects.

#include "zwaan_backend_loader.h"
#include "zwaan_paged_kv.h"
#include "zwaan_state_compat.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [L%d]: %s\n", line, msg);
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

void fill_pattern(std::vector<uint8_t> & buf, uint8_t seed) {
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((seed * 31u + i * 17u + (i >> 3)) & 0xFFu);
    }
}

PagedKvConfig make_pure_latent_cfg(uint32_t gpu_blocks, uint32_t host_blocks, uint32_t bs = 8) {
    PagedKvConfig cfg{};
    cfg.n_layers            = 2;
    cfg.n_head_kv           = 1;
    cfg.head_dim_k          = 576;
    cfg.head_dim_v          = 0;
    cfg.n_ctx               = 64;
    cfg.n_seq_max           = 4;
    cfg.block_size          = bs;
    cfg.gpu_blocks          = gpu_blocks;
    cfg.host_blocks         = host_blocks;
    cfg.type_k              = GGML_TYPE_F16;
    cfg.type_v              = GGML_TYPE_F16;
    cfg.kv_offload          = (gpu_blocks > 0);
    cfg.flash_attn          = true;
    cfg.enable_prefix_cache = true;
    cfg.enable_checksums    = true;
    cfg.model_sha256        = "latent_mla_sha";
    cfg.tokenizer_sha256    = "tok_sha";
    cfg.arch_kind           = "deepseek2";
    return cfg;
}

PagedKvConfig make_mixed_asym_latent_cfg(uint32_t gpu_blocks, uint32_t host_blocks, uint32_t bs = 4) {
    PagedKvConfig cfg{};
    cfg.n_layers             = 4;
    cfg.n_head_kv            = 2;
    cfg.head_dim_k           = 128;
    cfg.head_dim_v           = 64;
    cfg.n_head_kv_per_layer  = {2, 1, 1, 2};
    cfg.head_dim_k_per_layer = {128, 576, 576, 128};
    cfg.head_dim_v_per_layer = {64, 0, 0, 64};
    cfg.kv_source_layer      = {-1, -1, 1, -2};
    cfg.n_ctx                = 64;
    cfg.n_seq_max            = 4;
    cfg.block_size           = bs;
    cfg.gpu_blocks           = gpu_blocks;
    cfg.host_blocks          = host_blocks;
    cfg.type_k               = GGML_TYPE_F16;
    cfg.type_v               = GGML_TYPE_F16;
    cfg.kv_offload           = (gpu_blocks > 0);
    cfg.flash_attn           = true;
    cfg.enable_prefix_cache  = true;
    cfg.enable_checksums     = true;
    cfg.model_sha256         = "mixed_mla_sha";
    cfg.tokenizer_sha256     = "tok_sha";
    cfg.arch_kind            = "kimi-k3";
    return cfg;
}

void test_pure_latent_zero_v_slab(ggml_backend_dev_t cpu_dev, ggml_backend_t cpu_be) {
    ZwaanBufferPool pool;
    PagedKvCache kv;
    std::string err;
    auto cfg = make_pure_latent_cfg(0u, 8u, 8u);
    CHECK(kv.allocate(pool, nullptr, nullptr, cpu_be, cfg, &err) == PagedKvStatus::Ok);
    CHECK(kv.has_latent_kv());
    CHECK(kv.n_latent_layers() == 2u);
    CHECK(kv.is_latent_layer(0));
    CHECK(kv.is_latent_layer(1));
    CHECK(kv.slab_handle_count(KvTier::Host) == 1u); // K slab only — zero wasted V slab!
    CHECK(kv.v_row_bytes() == 0u);
    CHECK(kv.v_row_bytes_at(0) == 0u);
    CHECK(kv.v_row_bytes_at(1) == 0u);
    CHECK(kv.k_layer(0, KvTier::Host) != nullptr);
    CHECK(kv.v_layer(0, KvTier::Host) == nullptr);
    CHECK(kv.v_layer(1, KvTier::Host) == nullptr);

    const uint64_t exp_row = ggml_row_size(GGML_TYPE_F16, 576) * 2u;
    CHECK(kv.block_bytes_all_layers() == exp_row * 8u);

    ggml_context * gctx = ggml_init({ggml_tensor_overhead() * 16u + 4096u, nullptr, true});
    CHECK(gctx != nullptr);
    ggml_tensor * kv0 = kv.build_k_read_view(gctx, 0, KvTier::Host, 16);
    ggml_tensor * vv0 = kv.build_v_read_view(gctx, 0, KvTier::Host, 16);
    CHECK(kv0 != nullptr && kv0->ne[0] == 576 && kv0->ne[1] == 1 && kv0->ne[2] == 16);
    CHECK(vv0 == nullptr);
    ggml_free(gctx);

    BlockHandle h{};
    CHECK(kv.allocate_block(KvTier::Host, h, &err) == PagedKvStatus::Ok);
    std::vector<uint8_t> kbuf(kv.k_row_bytes_at(0) * 8u);
    fill_pattern(kbuf, 0x3A);
    CHECK(kv.write_block_k_from_host(h, 0, kbuf));
    std::vector<uint8_t> vdummy(64, 0x55);
    CHECK(!kv.write_block_v_from_host(h, 0, vdummy));
    std::vector<uint8_t> vread;
    CHECK(!kv.copy_block_v_to_host(h, 0, vread));
    std::vector<uint8_t> kread;
    CHECK(kv.copy_block_k_to_host(h, 0, kread));
    CHECK(kread == kbuf);
    CHECK(kv.verify_block_integrity(h, &err) == PagedKvStatus::Ok);
    CHECK(kv.migrate_block(h, KvTier::Gpu, false, &err) == PagedKvStatus::Unsupported);
    CHECK(kv.release_block(h, &err) == PagedKvStatus::Ok);
    CHECK(kv.check_invariants(&err));
    (void)cpu_dev;
}

void test_mixed_asym_latent_lifecycle_cow_rollback_compact(ggml_backend_t cpu_be) {
    ZwaanBufferPool pool;
    PagedKvCache kv;
    std::string err;
    auto cfg = make_mixed_asym_latent_cfg(0u, 12u, 4u);
    CHECK(kv.allocate(pool, nullptr, nullptr, cpu_be, cfg, &err) == PagedKvStatus::Ok);
    CHECK(kv.has_latent_kv());
    CHECK(kv.n_latent_layers() == 2u); // layer 1 (owner) + layer 2 (alias)
    CHECK(!kv.is_latent_layer(0));
    CHECK(kv.is_latent_layer(1));
    CHECK(kv.is_latent_layer(2));
    CHECK(!kv.is_latent_layer(3));
    CHECK(kv.k_layer(0, KvTier::Host) != nullptr && kv.v_layer(0, KvTier::Host) != nullptr);
    CHECK(kv.k_layer(1, KvTier::Host) != nullptr && kv.v_layer(1, KvTier::Host) == nullptr);
    CHECK(kv.k_layer(2, KvTier::Host) == kv.k_layer(1, KvTier::Host) && kv.v_layer(2, KvTier::Host) == nullptr);
    CHECK(kv.k_layer(3, KvTier::Host) == nullptr && kv.v_layer(3, KvTier::Host) == nullptr);
    CHECK(kv.slab_handle_count(KvTier::Host) == 2u); // layer 0 V exists, so K+V handles

    const uint64_t l0_row = ggml_row_size(GGML_TYPE_F16, 256) + ggml_row_size(GGML_TYPE_F16, 128);
    const uint64_t l1_row = ggml_row_size(GGML_TYPE_F16, 576);
    CHECK(kv.block_bytes_all_layers() == (l0_row + l1_row) * 4u);

    int32_t s0 = 0, s1 = -1, s2 = -1;
    CHECK(kv.create_seq(-1, s1, &err) == PagedKvStatus::Ok);
    CHECK(kv.create_seq(-1, s2, &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s0, "tenant-a", &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s1, "tenant-a", &err) == PagedKvStatus::Ok);
    CHECK(kv.set_seq_isolation_domain(s2, "tenant-b", &err) == PagedKvStatus::Ok);

    const std::vector<int32_t> toks = {11, 22, 33, 44, 55, 66, 77, 88};
    const std::vector<int32_t> sids(toks.size(), s0);
    const std::vector<int32_t> pos = {0, 1, 2, 3, 4, 5, 6, 7};
    PagedBatchPlan plan;
    CHECK(kv.prepare_batch_write(toks.data(), sids.data(), pos.data(), toks.size(), KvTier::Host, plan) == PagedKvStatus::Ok);
    auto h0 = kv.seq_block_handles(s0);
    CHECK(h0.size() == 2u);
    std::vector<uint8_t> k0(kv.k_row_bytes_at(0) * 4u), v0(kv.v_row_bytes_at(0) * 4u), k1(kv.k_row_bytes_at(1) * 4u);
    fill_pattern(k0, 0x11);
    fill_pattern(v0, 0x22);
    fill_pattern(k1, 0x33);
    CHECK(kv.write_block_k_from_host(h0[0], 0, k0));
    CHECK(kv.write_block_v_from_host(h0[0], 0, v0));
    CHECK(kv.write_block_k_from_host(h0[0], 1, k1));
    CHECK(!kv.write_block_v_from_host(h0[0], 1, v0));
    kv.commit_batch_write(plan);
    kv.release_exec_pins(plan);

    CHECK(kv.seal_seq_prefix(s0, 8, &err) == PagedKvStatus::Ok);
    int32_t reused = 0;
    CHECK(kv.fork_seq_prefix(s0, s1, 8, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 8);
    CHECK(kv.fork_seq_prefix(s0, s2, 8, reused, &err) == PagedKvStatus::InvalidArgument); // isolation domain

    // Attach cached prefix on s2 after setting matching domain.
    CHECK(kv.set_seq_isolation_domain(s2, "tenant-a", &err) == PagedKvStatus::Ok);
    CHECK(kv.attach_cached_prefix(s2, toks, reused, &err) == PagedKvStatus::Ok);
    CHECK(reused == 8);

    // COW on s1 block 0 diverges from s0 without mutating s0's latent K bytes.
    BlockHandle cow_h{};
    CHECK(kv.ensure_writable_block(s1, 0, cow_h, &err) == PagedKvStatus::Ok);
    CHECK(cow_h != h0[0]);
    std::vector<uint8_t> cow_k1, src_k1;
    CHECK(kv.copy_block_k_to_host(cow_h, 1, cow_k1));
    CHECK(cow_k1 == k1);
    std::vector<uint8_t> mut_k1 = k1;
    mut_k1[0] ^= 0xFFu;
    CHECK(kv.write_block_k_from_host(cow_h, 1, mut_k1));
    CHECK(kv.copy_block_k_to_host(h0[0], 1, src_k1));
    CHECK(src_k1 == k1);

    // Rollback s1 to 4 tokens and verify compaction preserves latent K checksums & handles.
    CHECK(kv.rollback_seq_range(s1, 4, -1, &err) == PagedKvStatus::Ok);
    CHECK(kv.seq_n_used(s1) == 4);
    BlockHandle hole_h{};
    CHECK(kv.allocate_block(KvTier::Host, hole_h, &err) == PagedKvStatus::Ok);
    CHECK(kv.verify_block_integrity(cow_h, &err) == PagedKvStatus::Ok);
    uint32_t moved = 0;
    CHECK(kv.compact_tier(KvTier::Host, 8u, &moved, &err) == PagedKvStatus::Ok);
    CHECK(kv.verify_block_integrity(h0[0], &err) == PagedKvStatus::Ok);
    CHECK(kv.verify_block_integrity(hole_h, &err) == PagedKvStatus::Ok);
    CHECK(kv.release_block(hole_h, &err) == PagedKvStatus::Ok);
    CHECK(kv.check_invariants(&err));
}

void test_two_tier_host_gpu_migration(ggml_backend_dev_t cpu_dev, ggml_backend_t cpu_be) {
    // Pass cpu_dev/cpu_be as secondary device tier to exercise real two-tier Host<->Gpu
    // migration, checksum verification, eviction, and rollback on CPU-only hardware.
    ZwaanBufferPool pool;
    PagedKvCache kv;
    std::string err;
    auto cfg = make_pure_latent_cfg(2u, 4u, 4u);
    CHECK(kv.allocate(pool, cpu_dev, cpu_be, cpu_be, cfg, &err) == PagedKvStatus::Ok);
    CHECK(kv.slab_handle_count(KvTier::Gpu) == 1u);
    CHECK(kv.slab_handle_count(KvTier::Host) == 1u);

    const std::vector<int32_t> toks = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<int32_t> sids(toks.size(), 0);
    const std::vector<int32_t> pos = {0, 1, 2, 3, 4, 5, 6, 7};
    PagedBatchPlan plan;
    CHECK(kv.prepare_batch_write(toks.data(), sids.data(), pos.data(), toks.size(), KvTier::Gpu, plan) == PagedKvStatus::Ok);
    auto h0 = kv.seq_block_handles(0);
    CHECK(h0.size() == 2u);
    std::vector<uint8_t> kbuf0(kv.k_row_bytes_at(0) * 4u), kbuf1(kv.k_row_bytes_at(1) * 4u);
    fill_pattern(kbuf0, 0x4C);
    fill_pattern(kbuf1, 0x7D);
    CHECK(kv.write_block_k_from_host(h0[0], 0, kbuf0));
    CHECK(kv.write_block_k_from_host(h0[0], 1, kbuf1));
    kv.commit_batch_write(plan);
    kv.release_exec_pins(plan);

    // Gpu -> Host -> Gpu round-trip preserves exact latent K bytes & checksum.
    CHECK(kv.migrate_block(h0[0], KvTier::Host, false, &err) == PagedKvStatus::Ok);
    PagedBlockInfo info{};
    CHECK(kv.inspect_block(h0[0], info) == PagedKvStatus::Ok && info.tier == KvTier::Host);
    CHECK(kv.verify_block_integrity(h0[0], &err) == PagedKvStatus::Ok);

    std::vector<uint8_t> out0, out1;
    CHECK(kv.copy_block_k_to_host(h0[0], 0, out0) && out0 == kbuf0);
    CHECK(kv.copy_block_k_to_host(h0[0], 1, out1) && out1 == kbuf1);

    CHECK(kv.migrate_block(h0[0], KvTier::Gpu, false, &err) == PagedKvStatus::Ok);
    CHECK(kv.inspect_block(h0[0], info) == PagedKvStatus::Ok && info.tier == KvTier::Gpu);
    CHECK(kv.verify_block_integrity(h0[0], &err) == PagedKvStatus::Ok);

    // Injected copy failure on migrate_seq rolls back block 0 cleanly to Gpu.
    PagedKvFaultConfig fc{};
    fc.fail_copy_on_call = 1;
    kv.set_fault_config(fc);
    CHECK(kv.migrate_seq(0, KvTier::Host, false, &err) == PagedKvStatus::TransferFailed);
    kv.set_fault_config({});
    CHECK(kv.inspect_block(h0[0], info) == PagedKvStatus::Ok && info.tier == KvTier::Gpu);
    CHECK(kv.inspect_block(h0[1], info) == PagedKvStatus::Ok && info.tier == KvTier::Gpu);

    // Full migrate_seq round-trip succeeds.
    CHECK(kv.migrate_seq(0, KvTier::Host, false, &err) == PagedKvStatus::Ok);
    CHECK(kv.inspect_block(h0[0], info) == PagedKvStatus::Ok && info.tier == KvTier::Host);
    CHECK(kv.inspect_block(h0[1], info) == PagedKvStatus::Ok && info.tier == KvTier::Host);
    CHECK(kv.check_invariants(&err));
}

void test_quantized_latent_and_asym_q50(ggml_backend_t cpu_be) {
    ZwaanBufferPool pool;
    std::string err;
    {
        PagedKvCache kv;
        auto cfg = make_pure_latent_cfg(0u, 4u, 4u);
        cfg.type_k = GGML_TYPE_Q8_0;
        CHECK(kv.allocate(pool, nullptr, nullptr, cpu_be, cfg, &err) == PagedKvStatus::Ok);
        CHECK(kv.n_rot_k() == 64 && kv.n_rot_v() == 0);
        CHECK(kv.slab_handle_count(KvTier::Host) == 1u);
        CHECK(kv.check_invariants(&err));
    }
    {
        PagedKvCache kv;
        auto cfg = make_mixed_asym_latent_cfg(0u, 4u, 4u);
        cfg.type_k = GGML_TYPE_Q8_0;
        cfg.type_v = GGML_TYPE_Q5_0;
        CHECK(kv.allocate(pool, nullptr, nullptr, cpu_be, cfg, &err) == PagedKvStatus::Ok);
        CHECK(kv.has_latent_kv());
        CHECK(kv.k_row_bytes_at(0) == ggml_row_size(GGML_TYPE_Q8_0, 256));
        CHECK(kv.v_row_bytes_at(0) == ggml_row_size(GGML_TYPE_Q5_0, 128));
        CHECK(kv.v_row_bytes_at(1) == 0u);
        CHECK(kv.check_invariants(&err));
    }
}

void test_distinct_digests_and_fail_closed_rejects() {
    auto base = make_mixed_asym_latent_cfg(0u, 4u, 4u);
    auto c_sym = base;
    c_sym.n_head_kv_per_layer = {2, 2, 2, 2};
    c_sym.head_dim_k_per_layer = {64, 64, 64, 64};
    c_sym.head_dim_v_per_layer = {64, 64, 64, 64};
    c_sym.kv_source_layer = {-1, -1, -1, -1};

    auto c_asym_kv = c_sym;
    c_asym_kv.head_dim_k_per_layer = {128, 128, 128, 128};
    c_asym_kv.head_dim_v_per_layer = {64, 64, 64, 64};

    auto c_asym_vk = c_sym;
    c_asym_vk.head_dim_k_per_layer = {64, 64, 64, 64};
    c_asym_vk.head_dim_v_per_layer = {128, 128, 128, 128};

    auto c_lat = make_pure_latent_cfg(0u, 4u, 4u);
    c_lat.n_layers = 4;

    auto c_lat_q8 = c_lat;
    c_lat_q8.type_k = GGML_TYPE_Q8_0;

    auto c_mixed_q50 = base;
    c_mixed_q50.type_v_per_layer = {GGML_TYPE_Q5_0, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_Q5_0};

    auto c_no_alias = base;
    c_no_alias.kv_source_layer = {-1, -1, -1, -2};

    std::unordered_set<uint64_t> digs;
    for (const auto * c : {&base, &c_sym, &c_asym_kv, &c_asym_vk, &c_lat, &c_lat_q8, &c_mixed_q50, &c_no_alias}) {
        digs.insert(compute_paged_kv_geometry_digest(*c));
    }
    CHECK(digs.size() == 8u);

    StateCompatDescriptor d_sym{}, d_asym{}, d_lat{};
    fill_state_compat_kv_geometry(c_sym, d_sym);
    fill_state_compat_kv_geometry(c_asym_kv, d_asym);
    fill_state_compat_kv_geometry(c_lat, d_lat);
    CHECK(!d_sym.has_latent_kv && d_sym.n_latent_layers == 0u);
    CHECK(d_lat.has_latent_kv && d_lat.n_latent_layers == 4u);
    CHECK(evaluate_state_compatibility(d_sym, d_asym, StateTransitionKind::ReuseInPlace).verdict ==
          StateCompatVerdict::IncompatibleKvFormat);
    CHECK(evaluate_state_compatibility(d_sym, d_lat, StateTransitionKind::ReuseInPlace).verdict ==
          StateCompatVerdict::IncompatibleKvFormat);
    CHECK(evaluate_state_compatibility(d_asym, d_lat, StateTransitionKind::ReuseInPlace).verdict ==
          StateCompatVerdict::IncompatibleKvFormat);
    CHECK(evaluate_state_compatibility(d_lat, d_lat, StateTransitionKind::ReuseInPlace).compatible());

    PrefixIdentity p1{}, p2{};
    p1.geometry_digest = compute_paged_kv_geometry_digest(c_sym);
    p2.geometry_digest = compute_paged_kv_geometry_digest(c_lat);
    CHECK(!(p1 == p2));

    // Invalid configs fail closed.
    std::string err;
    auto bad_nh = make_pure_latent_cfg(0u, 4u, 4u);
    bad_nh.n_head_kv = 2; // hd_v=0 requires nh_kv=1
    CHECK(!validate_paged_kv_config(bad_nh, false, &err));

    auto bad_neg = make_pure_latent_cfg(0u, 4u, 4u);
    bad_neg.head_dim_v = -1;
    CHECK(!validate_paged_kv_config(bad_neg, false, &err));

    auto bad_alias = make_mixed_asym_latent_cfg(0u, 4u, 4u);
    bad_alias.kv_source_layer = {-1, -1, 0, -2}; // alias latent layer 2 onto non-latent layer 0
    CHECK(!validate_paged_kv_config(bad_alias, false, &err));

    auto bad_align = make_pure_latent_cfg(0u, 4u, 4u);
    bad_align.type_k = GGML_TYPE_Q8_0;
    bad_align.head_dim_k = 500; // not divisible by 32
    CHECK(!validate_paged_kv_config(bad_align, false, &err));

    auto bad_mixed_nh = make_mixed_asym_latent_cfg(0u, 4u, 4u);
    bad_mixed_nh.n_head_kv_per_layer[1] = 2;
    CHECK(!validate_paged_kv_config(bad_mixed_nh, false, &err));
}

} // namespace

int main() {
    zwaan::native::ensure_ggml_backends_loaded();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    CHECK(cpu_dev != nullptr && cpu_be != nullptr);
    if (!cpu_dev || !cpu_be) {
        std::printf("test_zwaan_latent_paged_kv: pass=%d fail=%d\n", g_pass, g_fail);
        return 1;
    }
    test_pure_latent_zero_v_slab(cpu_dev, cpu_be);
    test_mixed_asym_latent_lifecycle_cow_rollback_compact(cpu_be);
    test_two_tier_host_gpu_migration(cpu_dev, cpu_be);
    test_quantized_latent_and_asym_q50(cpu_be);
    test_distinct_digests_and_fail_closed_rejects();
    ggml_backend_free(cpu_be);
    std::printf("test_zwaan_latent_paged_kv: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
