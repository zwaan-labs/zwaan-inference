// Z10-Final Regression Suite: D-04 native Q4_0x8 edges, D-11 boundary parity,
// Meta-Adaptive ExpertCache controller contract, ZwaanBufferPool overflow/budget guards,
// MgpuTransferEngine sub-tensor fallback, and Z10B-09 KV dtype policy check.
// Runs on unmodified CPU GGML substrate (zero GPU requirement, ASan/UBSan friendly).

#include "zwaan_adaptive_exec.h"
#include "zwaan_backend_loader.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_cpu_isa.h"
#include "zwaan_expert_cache.h"
#include "zwaan_kv_policy.h"
#include "zwaan_mgpu_transfer.h"
#include "zwaan_native_q40.h"
#include "zwaan_native_q4k.h"
#include "zwaan_paged_kv.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_repack_loader.h"
#include "zwaan_sequence_boundary.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

void test_q40_scale_shapes_noncontig_and_overflow() {
    using namespace zwaan::native::q40;
    constexpr int64_t K = 32;
    constexpr int64_t M = 8;
    constexpr int64_t E = 2;
    constexpr size_t kRawExp = M * (K / kQ40BlockSize) * kQ40RawBytes;
    std::vector<uint8_t> raw(E * kRawExp, 0);
    // Encode fp16 scale = 1.0 (0x3c00) and nibbles = 9 (signed 1 after -8 bias) for every weight.
    for (int64_t e = 0; e < E; ++e) {
        for (int64_t r = 0; r < M; ++r) {
            uint8_t * blk = raw.data() + static_cast<size_t>(e) * kRawExp + static_cast<size_t>(r) * kQ40RawBytes;
            blk[0] = 0x00;
            blk[1] = 0x3c;
            std::memset(blk + 2, 0x99, 16);
        }
    }

    OwnedQ40Tensor w;
    check(w.pack_from_raw(raw.data(), K, M, E), "pack_from_raw valid Q4_0 succeeds");

    // Overflow guard must reject absurd dimensions without crashing or resizing.
    OwnedQ40Tensor bad;
    check(!bad.pack_from_raw(raw.data(), K, M, std::numeric_limits<int64_t>::max() / 2),
          "pack_from_raw rejects overflowing expert count");
    check(!bad.pack_from_raw(raw.data(), K, std::numeric_limits<int64_t>::max() & ~7LL, 1),
          "pack_from_raw rejects overflowing row count");

    CustomQ40MatMulCtx op_ctx{&w, Q40SimdBackend::Scalar, nullptr, 0};

    // Execute mul_mat_id with scale_as shape [1, n_exp] and non-contiguous transposed view.
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    check(cpu_be != nullptr, "init CPU backend for Q4_0 scale test");
    if (!cpu_be) { return; }

    ggml_init_params gp{16u * 1024u * 1024u, nullptr, false};
    ggml_context * ctx = ggml_init(gp);
    check(ctx != nullptr, "ggml_init for Q4_0 scale test");
    if (!ctx) { ggml_backend_free(cpu_be); return; }

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    float * xp = static_cast<float *>(x->data);
    for (int64_t i = 0; i < K; ++i) { xp[i] = 1.0f; }

    // Reject 3D input in dense mul_mat instead of dropping ne[2].
    ggml_tensor * x3d = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 2);
    check(build_zwaan_q40_custom_mul_mat(ctx, x3d, &op_ctx) == nullptr,
          "build_zwaan_q40_custom_mul_mat rejects 3D x_f32");

    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
    static_cast<int32_t *>(ids->data)[0] = 0;
    static_cast<int32_t *>(ids->data)[1] = 1;

    // Shape [1, n_exp] with scales {2.0, -3.0}.
    ggml_tensor * scale_1ne = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, E);
    static_cast<float *>(scale_1ne->data)[0] = 2.0f;
    static_cast<float *>(scale_1ne->data)[1] = -3.0f;

    // Non-contiguous strided [1, n_exp] view (stride nb1 = 2 * sizeof(float) over backing [2, n_exp]).
    ggml_tensor * scale_backing = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, E);
    float * sbp = static_cast<float *>(scale_backing->data);
    sbp[0] = 2.0f;  sbp[1] = 999.0f;
    sbp[2] = -3.0f; sbp[3] = 888.0f;
    ggml_tensor * scale_nc = ggml_view_2d(ctx, scale_backing, 1, E, 2 * sizeof(float), 0);
    check(!ggml_is_contiguous(scale_nc), "strided scale tensor is non-contiguous");

    ggml_tensor * y1 = build_zwaan_q40_custom_mul_mat_id(ctx, x, ids, &op_ctx, scale_1ne);
    ggml_tensor * y2 = build_zwaan_q40_custom_mul_mat_id(ctx, x, ids, &op_ctx, scale_nc);
    check(y1 != nullptr && y2 != nullptr, "mul_mat_id builds for [1, n_exp] and non-contiguous scale");

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y1);
    ggml_build_forward_expand(gf, y2);
    check(ggml_backend_graph_compute(cpu_be, gf) == GGML_STATUS_SUCCESS,
          "graph compute succeeds for scaled Q4_0 mul_mat_id");
    ggml_backend_free(cpu_be);

    const float * out1 = static_cast<const float *>(y1->data);
    const float * out2 = static_cast<const float *>(y2->data);
    // Expected: dot(32 ones, 32 ones) ~= 32 * scale.
    check(std::fabs(out1[0] - 64.0f) < 1.0f && std::fabs(out1[M] - (-96.0f)) < 1.0f,
          "scale_as [1, n_exp] applies per-expert scales accurately");
    check(std::fabs(out2[0] - out1[0]) < 1e-4f && std::fabs(out2[M] - out1[M]) < 1e-4f,
          "non-contiguous scale_as matches contiguous output");

    ggml_free(ctx);
}

void test_meta_controller_ratchet_and_sticky_reset() {
    ExpertCacheControlBounds bounds{};
    bounds.max_capacity_slots = 16;
    MetaAdaptiveExpertController ctrl(MetaCacheOverrides{}, bounds, 0.05, 4);

    // 1. High transfer cost raises min_profitable_reuse_m; lower cost must decay back down.
    MetaCacheSignals s1{};
    s1.step = 10;
    s1.t_xfer_ms = 20.0;
    s1.dt_hit_ms = 1.0;
    s1.moe_residency_frac = 0.9;
    s1.host_pressure = ZWAAN_PRESSURE_NORMAL;
    auto d1 = ctrl.update(s1);
    check(d1.params.min_profitable_reuse_m > 15.0, "high breakeven raises min_profitable_reuse_m");

    MetaCacheSignals s2 = s1;
    s2.step = 20;
    s2.t_xfer_ms = 2.0;
    auto d2 = ctrl.update(s2);
    check(std::fabs(d2.params.min_profitable_reuse_m - 2.0) < 1e-6,
          "min_profitable_reuse_m follows lower breakeven instead of ratcheting");

    // 2. Elevated pressure bumps aggressiveness; returning to Normal default_fair_rr must reset it.
    MetaCacheSignals s3 = s2;
    s3.step = 30;
    s3.host_pressure = ZWAAN_PRESSURE_ELEVATED;
    auto d3 = ctrl.update(s3);
    check(d3.params.admission_aggressiveness >= 1.35, "elevated pressure tightens admission");

    MetaCacheSignals s4 = s2;
    s4.step = 40;
    s4.host_pressure = ZWAAN_PRESSURE_NORMAL;
    auto d4 = ctrl.update(s4);
    check(d4.policy == ExpertCachePolicy::LayerAwareFairPromo, "normal regime returns to fair-RR");
    check(std::fabs(d4.params.admission_aggressiveness - 1.15) < 1e-6,
          "default_fair_rr resets sticky admission_aggressiveness to 1.15");
    check(d4.params.promotion_budget_per_tok == 2u,
          "default_fair_rr restores promotion_budget_per_tok to 2");

    // 3. set_capacity_bounds shrinks params safely.
    bounds.max_capacity_slots = 3;
    ctrl.set_capacity_bounds(bounds);
    check(ctrl.current_params().capacity_slots <= 3u,
          "set_capacity_bounds clamps capacity_slots after shrink");

    // 4. Default ExpertCache keeps meta_controller disabled (no-op update).
    ExpertCache ec;
    auto disabled_dec = ec.update_meta_controller(s4);
    check(std::string(disabled_dec.reason) == "meta_controller_disabled",
          "ExpertCache::update_meta_controller is no-op when disabled by default");
}

void test_d11_fragmented_trim_and_cold_load_timeout() {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    constexpr uint64_t GiB = 1024ULL * MiB;
    ZwaanSequenceTracker tracker;

    ZwaanBoundaryObservation obs{};
    obs.timestamp_ms = 1000;
    obs.is_unified_memory = false;
    obs.has_discrete_vram = true;
    obs.host_available_bytes = 2 * GiB;
    obs.host_floor_bytes = GiB;
    obs.vram_free_bytes = 2 * GiB;
    obs.vram_floor_bytes = 512 * MiB;

    // 1. Slow cold model load must NOT poison RecoveryTimeoutExceeded under elevated pressure.
    ZwaanSequenceLifecycleEvent load_ev{};
    load_ev.event = ZwaanBoundaryEventKind::PostModelLoad;
    load_ev.timestamp_ms = 1200;
    load_ev.cold_load = true;
    load_ev.latency_ms = 25000;
    tracker.record_lifecycle_event(load_ev);

    ZwaanSequenceResourceContext ctx_ok{};
    ctx_ok.residual_pressure_band = ZWAAN_PRESSURE_ELEVATED;
    ctx_ok.reclaim_timeout_ms = 5000;
    ctx_ok.next_workload_peak_host_bytes = 256 * MiB;
    auto d_load = tracker.evaluate_boundary(
        ZwaanBoundaryEventKind::PreWorkloadAdmit, obs, ctx_ok, ZWAAN_PRESSURE_ELEVATED);
    check(d_load.reason != ZwaanSequenceReason::RecoveryTimeoutExceeded,
          "slow PostModelLoad does not trigger RecoveryTimeoutExceeded");

    // 2. Fragmentation = 0.5 => frag_keep = 0.75. Optional cache 1000 MiB yields 750 MiB.
    //    Shortfall = 800 MiB (> 750 MiB) must escalate to ReclaimEngineResources, NOT TrimOptionalCaches.
    ZwaanSequenceResourceContext ctx_frag{};
    ctx_frag.allocator_fragmentation_ratio = 0.5;
    ctx_frag.next_workload_peak_host_bytes = 1800 * MiB; // immediate = 1024 MiB -> short = 776 MiB
    ctx_frag.optional_cache_host_bytes = 1000 * MiB;     // scaled = 750 MiB < 776 MiB
    ctx_frag.reclaimable_engine_host_bytes = 512 * MiB;  // scaled = 384 MiB -> post covers
    auto d_frag = tracker.evaluate_boundary(
        ZwaanBoundaryEventKind::PreLargeAlloc, obs, ctx_frag, ZWAAN_PRESSURE_NORMAL);
    check(d_frag.action == ZwaanSequenceAction::ReclaimEngineResources,
          "fragmented optional cache escalates to ReclaimEngineResources when scaled yield < deficit");
    check(d_frag.suggested_trim_cache_host_bytes == 750 * MiB,
          "suggested trim matches fragmentation-scaled optional cache yield");
    check(d_frag.suggested_reclaim_host_bytes == 26 * MiB,
          "suggested reclaim covers remaining deficit above scaled cache yield");

    // 3. Real slow PostReclaim STILL triggers RecoveryTimeoutExceeded.
    ZwaanSequenceLifecycleEvent rec_ev{};
    rec_ev.event = ZwaanBoundaryEventKind::PostReclaim;
    rec_ev.timestamp_ms = 2000;
    rec_ev.latency_ms = 9000;
    tracker.record_lifecycle_event(rec_ev);
    auto d_rec = tracker.evaluate_boundary(
        ZwaanBoundaryEventKind::PreWorkloadAdmit, obs, ctx_ok, ZWAAN_PRESSURE_ELEVATED);
    check(d_rec.action == ZwaanSequenceAction::RejectWithDiagnostics &&
              d_rec.reason == ZwaanSequenceReason::RecoveryTimeoutExceeded,
          "slow PostReclaim still enforces RecoveryTimeoutExceeded");
}

void test_buffer_pool_overflow_and_budget_guard() {
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    check(cpu_be != nullptr, "init CPU backend for buffer pool test");
    if (!cpu_be) { return; }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(cpu_be);
    ZwaanBufferPool pool(1024 * 1024);
    std::string err;
    auto bad = pool.acquire(BufferClass::TempExecHost, buft, std::numeric_limits<size_t>::max(), nullptr, true, &err);
    check(!bad.valid(), "ZwaanBufferPool rejects SIZE_MAX without overflow");
    auto bad2 = pool.acquire(BufferClass::TempExecHost, buft, std::numeric_limits<size_t>::max() - 16u, nullptr, true, &err);
    check(!bad2.valid(), "ZwaanBufferPool rejects near-SIZE_MAX alignment overflow");

    auto ok = pool.acquire(BufferClass::TempExecHost, buft, 4096, nullptr, true, &err);
    check(ok.valid(), "ZwaanBufferPool acquires normal buffer within cap");
    pool.release(ok);
    ggml_backend_free(cpu_be);
}

struct MockXferState {
    int p2p_calls = 0;
    int d2h_calls = 0;
    int h2d_calls = 0;
};

void test_mgpu_offset_p2p_falls_back_cleanly() {
    MgpuDeviceInfo d0{}; d0.device_id = 0; d0.caps.is_gpu = true; d0.supports_events = true;
    MgpuDeviceInfo d1{}; d1.device_id = 1; d1.caps.is_gpu = true; d1.supports_events = true;
    auto matrix = build_peer_matrix(
        {d0, d1},
        [](const MgpuDeviceInfo & a, const MgpuDeviceInfo & b, void *) {
            return a.device_id == 0 && b.device_id == 1;
        },
        nullptr);

    MockXferState st;
    MgpuTransferOps ops{};
    ops.ctx = &st;
    ops.alloc_host_pageable = [](void *, size_t n, size_t, MgpuHostBuffer * out) {
        out->ptr = new uint8_t[n];
        out->size_bytes = n;
        out->is_pinned = false;
        return true;
    };
    ops.free_host_pageable = [](void *, MgpuHostBuffer * b) {
        delete[] static_cast<uint8_t *>(b->ptr);
        b->ptr = nullptr;
        b->size_bytes = 0;
    };
    ops.copy_p2p_async = [](void * ctx, const MgpuTensorView &, const MgpuTensorView &, size_t, size_t) {
        static_cast<MockXferState *>(ctx)->p2p_calls++;
        return false; // Simulate ggml_copy_p2p_async_fn refusing offset slices.
    };
    ops.copy_d2h_async = [](void * ctx, const MgpuTensorView & src, size_t rel, void * dst, size_t n, bool) {
        static_cast<MockXferState *>(ctx)->d2h_calls++;
        std::memcpy(dst, static_cast<const uint8_t *>(src.mock_data) + src.offset + rel, n);
        return true;
    };
    ops.copy_h2d_async = [](void * ctx, const void * src, const MgpuTensorView & dst, size_t rel, size_t n, bool) {
        static_cast<MockXferState *>(ctx)->h2d_calls++;
        std::memcpy(static_cast<uint8_t *>(dst.mock_data) + dst.offset + rel, src, n);
        return true;
    };

    MgpuTransferEngine engine(ops);
    std::vector<uint8_t> src_buf(256), dst_buf(256, 0);
    for (size_t i = 0; i < src_buf.size(); ++i) { src_buf[i] = static_cast<uint8_t>(i); }
    MgpuTensorView src{0, nullptr, nullptr, nullptr, src_buf.data(), 64, 128};
    MgpuTensorView dst{1, nullptr, nullptr, nullptr, dst_buf.data(), 32, 128};
    MgpuTransferMode mode = MgpuTransferMode::DirectP2pAsync;
    MgpuError err = engine.transfer(d0, d1, src, dst, matrix, {}, &mode);
    check(err.ok(), "offset sub-tensor transfer succeeds via staged fallback");
    check(mode == MgpuTransferMode::PageableHostSyncFallback, "offset sub-tensor bypassed P2P");
    check(st.p2p_calls == 0 && st.d2h_calls == 1 && st.h2d_calls == 1,
          "offset sub-tensor copied without calling copy_p2p_async");
    check(std::memcmp(src_buf.data() + 64, dst_buf.data() + 32, 128) == 0,
          "offset sub-tensor payload bytes match exactly");
}

void test_kv_policy_standard_no_silent_promote() {
    std::vector<ggml_type> ek, ev;
    const uint32_t promoted = resolve_mixed_kv_dtypes(
        4, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
        512, 512, {}, {}, {},
        /*on_gpu=*/true, /*flash_attn=*/false, /*enable_mixed_promote=*/true,
        ek, ev);
    check(promoted == 0u && ek[0] == GGML_TYPE_Q8_0 && ev[0] == GGML_TYPE_Q8_0,
          "Standard attention (flash_attn=false) never silently promotes quantized KV (Z10B-09)");
}

void test_cpu_repack_helper_null_safe() {
    check(!is_cpu_repack_buffer(nullptr), "is_cpu_repack_buffer(nullptr) is false");
    check(!is_host_or_cpu_repack_buffer(nullptr), "is_host_or_cpu_repack_buffer(nullptr) is false");
}

double cosine_sim_vec(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

double max_abs_diff_vec(const float * a, const float * b, size_t n) {
    double d = 0.0;
    for (size_t i = 0; i < n; ++i) { d = std::max(d, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]))); }
    return d;
}

void test_native_q4k_repack_and_simd_parity() {
    using namespace zwaan::native::q4k;
    constexpr int64_t K = 512;
    constexpr int64_t M = 32;
    constexpr int64_t E = 2;
    constexpr int64_t N = 13;

    std::vector<float> w_f32(static_cast<size_t>(E * M * K));
    std::vector<float> x_f32(static_cast<size_t>(N * K));
    uint64_t seed = 0xCAFEBABE12345678ULL;
    auto rnd = [&]() -> float {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    };
    for (auto & v : w_f32) { v = rnd(); }
    for (auto & v : x_f32) { v = rnd(); }

    const size_t exp_raw_bytes = ggml_row_size(GGML_TYPE_Q4_K, K) * static_cast<size_t>(M);
    std::vector<uint8_t> raw_q4k(static_cast<size_t>(E) * exp_raw_bytes);
    for (int64_t e = 0; e < E; ++e) {
        ggml_quantize_chunk(
            GGML_TYPE_Q4_K,
            w_f32.data() + static_cast<size_t>(e * M * K),
            raw_q4k.data() + static_cast<size_t>(e) * exp_raw_bytes,
            0, M, K, nullptr);
    }

    OwnedQ4KTensor owned;
    check(owned.pack_from_raw(raw_q4k.data(), K, M, E), "Q4_K pack_from_raw succeeds");
    check(sizeof(ZwaanBlockQ4_Kx8) == kQ4KTileBytes && owned.nbytes() == q4k_packed_bytes(K, M, E),
          "ZwaanBlockQ4_Kx8 has exact pre-decoded 1184B tile size (1.028x raw)");
    check((reinterpret_cast<uintptr_t>(owned.tiles.data()) % 64u) == 0u,
          "ZwaanBlockQ4_Kx8 tile buffer is 64-byte aligned for GGML CPU wrapper");

    OwnedQ4KTensor bad;
    check(!bad.pack_from_raw(raw_q4k.data(), K, M, std::numeric_limits<int64_t>::max() / 2),
          "Q4_K pack_from_raw rejects overflowing expert count");
    check(q4k_packed_bytes(K, M, std::numeric_limits<int64_t>::max() / 2) == 0,
          "q4k_packed_bytes returns 0 on overflowing expert count");
    check(!bad.pack_from_raw(raw_q4k.data(), 128, M, 1),
          "Q4_K pack_from_raw rejects non-256-aligned K");

    std::vector<uint8_t> rt(exp_raw_bytes, 0);
    unpack_zwaan_8x8_to_q4_k(owned.expert_tiles(1), rt.data(), K, M);
    check(std::memcmp(rt.data(), raw_q4k.data() + exp_raw_bytes, exp_raw_bytes) == 0,
          "ZwaanBlockQ4_Kx8 pack/unpack bit-exact round-trip");

    // Q8_K quantizer parity across Scalar and runtime-verified SIMD backends.
    const auto isa = probe_cpu_isa_verified();
    const bool has_avx2   = isa.avx2 && isa.fma && isa.f16c;
    const bool has_avx512 = isa.avx512f && isa.avx512bw && isa.avx512vl && isa.fma && isa.f16c;
    const bool has_vnni   = has_avx512 && isa.avx512vnni;
    const size_t nq = static_cast<size_t>(N * (K / kQ4KBlockSize));
    std::vector<ZwaanBlockQ8_K> qs(nq), qa2(nq), qa5(nq);
    quantize_zwaan_q8_k_scalar(x_f32.data(), qs.data(), K, N);
    if (has_avx2) { quantize_f32_to_zwaan_q8_k_isa(x_f32.data(), qa2.data(), K, N, Q4KSimdBackend::Avx2); }
    if (has_avx512) { quantize_f32_to_zwaan_q8_k_isa(x_f32.data(), qa5.data(), K, N, Q4KSimdBackend::Avx512); }
    bool q8_ok = true;
    for (size_t i = 0; i < nq; ++i) {
        if (has_avx2 &&
            (std::memcmp(qs[i].bsums, qa2[i].bsums, sizeof(qs[i].bsums)) != 0 ||
             std::memcmp(qs[i].qs, qa2[i].qs, sizeof(qs[i].qs)) != 0)) {
            q8_ok = false;
        }
        if (has_avx512 &&
            (std::memcmp(qs[i].bsums, qa5[i].bsums, sizeof(qs[i].bsums)) != 0 ||
             std::memcmp(qs[i].qs, qa5[i].qs, sizeof(qs[i].qs)) != 0)) {
            q8_ok = false;
        }
    }
    check(q8_ok, "Q8_K quantizer SIMD matches Scalar bit-exact (qs + bsums)");

    // Matmul parity across Scalar / runtime-verified SIMD / selected backend vs FP32 ref.
    std::vector<float> y_ref(static_cast<size_t>(N * M), 0.0f);
    std::vector<float> y_sc(static_cast<size_t>(N * M), 0.0f);
    std::vector<float> y_a2(static_cast<size_t>(N * M), 0.0f);
    std::vector<float> y_a5(static_cast<size_t>(N * M), 0.0f);
    std::vector<float> y_vn(static_cast<size_t>(N * M), 0.0f);
    std::vector<float> y_sel(static_cast<size_t>(N * M), 0.0f);
    const auto sel = select_q4k_simd_backend();
    matmul_q4_k_ref_f32(raw_q4k.data(), x_f32.data(), y_ref.data(), K, M, N);
    matmul_zwaan_q4_kx8_q8_k_slice(owned.expert_tiles(0), qs.data(), y_sc.data(), K, M, N, 0, M / 8, Q4KSimdBackend::Scalar);
    matmul_zwaan_q4_kx8_q8_k_slice(owned.expert_tiles(0), qs.data(), y_sel.data(), K, M, N, 0, M / 8, sel);
    const double cos_sc = cosine_sim_vec(y_ref.data(), y_sc.data(), y_ref.size());
    const double mad_sl = max_abs_diff_vec(y_sc.data(), y_sel.data(), y_sc.size());
    double mad_a2 = -1.0, mad_a5 = -1.0, mad_vn = -1.0;
    check(cos_sc >= 0.9999, "Q4_Kx8 Scalar vs FP32 ref cosine >= 0.9999");
    check(mad_sl < 1e-4, "Q4_Kx8 selected backend matches Scalar (mad < 1e-4)");
    if (has_avx2) {
        matmul_zwaan_q4_kx8_q8_k_slice(owned.expert_tiles(0), qs.data(), y_a2.data(), K, M, N, 0, M / 8, Q4KSimdBackend::Avx2);
        mad_a2 = max_abs_diff_vec(y_sc.data(), y_a2.data(), y_sc.size());
        check(mad_a2 < 1e-4, "Q4_Kx8 AVX2 matches Scalar (mad < 1e-4)");
    } else {
        std::printf("[SKIP] Q4_Kx8 AVX2 parity (CPU lacks verified AVX2+FMA+F16C)\n");
    }
    if (has_avx512) {
        matmul_zwaan_q4_kx8_q8_k_slice(owned.expert_tiles(0), qs.data(), y_a5.data(), K, M, N, 0, M / 8, Q4KSimdBackend::Avx512);
        mad_a5 = max_abs_diff_vec(y_sc.data(), y_a5.data(), y_sc.size());
        check(mad_a5 < 1e-4, "Q4_Kx8 AVX-512 matches Scalar (mad < 1e-4)");
        // Exercise odd-tile AVX2 tail fallback (tile_end - tile_beg == 3).
        std::vector<float> y_odd(static_cast<size_t>(N * M), 0.0f);
        matmul_zwaan_q4_kx8_q8_k_slice(owned.expert_tiles(0), qs.data(), y_odd.data(), K, M, N, 0, 3, Q4KSimdBackend::Avx512);
        bool odd_ok = true;
        for (int64_t t = 0; t < N; ++t) {
            if (max_abs_diff_vec(y_sc.data() + t * M, y_odd.data() + t * M, 24) >= 1e-4) { odd_ok = false; }
        }
        check(odd_ok, "Q4_Kx8 2-tile AVX-512 odd-tile tail matches Scalar");
    } else {
        std::printf("[SKIP] Q4_Kx8 AVX-512 parity + odd-tile tail (CPU lacks verified AVX-512F/BW/VL)\n");
    }
    if (has_vnni) {
        matmul_zwaan_q4_kx8_q8_k_slice(owned.expert_tiles(0), qs.data(), y_vn.data(), K, M, N, 0, M / 8, Q4KSimdBackend::Avx512Vnni);
        mad_vn = max_abs_diff_vec(y_sc.data(), y_vn.data(), y_sc.size());
        check(mad_vn < 1e-4, "Q4_Kx8 AVX-512 VNNI matches Scalar (mad < 1e-4)");
    } else {
        std::printf("[SKIP] Q4_Kx8 AVX-512 VNNI parity (CPU lacks verified AVX-512 VNNI)\n");
    }
    std::printf("D04_Q4K_PARITY: cos_sc_vs_f32=%.8f mad_avx2=%.3e mad_avx512=%.3e mad_vnni=%.3e mad_%s=%.3e\n",
                cos_sc, mad_a2, mad_a5, mad_vn, q4k_simd_backend_name(sel), mad_sl);

    // Graph parity vs unmodified GGML CPU ggml_mul_mat + MoE scaled mul_mat_id.
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    check(cpu_be != nullptr, "init CPU backend for Q4_K graph test");
    if (!cpu_be) { return; }

    ggml_context * ctx = ggml_init({16u * 1024u * 1024u, nullptr, false});
    check(ctx != nullptr, "ggml_init for Q4_K graph test");
    if (ctx) {
        OwnedQ4KTensor w0;
        check(w0.pack_from_raw(raw_q4k.data(), K, M, 1), "Q4_K dense pack_from_raw");
        CustomQ4KMatMulCtx op0{&w0, sel};
        ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, M);
        std::memcpy(wg->data, raw_q4k.data(), exp_raw_bytes);
        ggml_tensor * xg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 4);
        std::memcpy(xg->data, x_f32.data(), static_cast<size_t>(4 * K) * sizeof(float));
        ggml_tensor * y_gg = ggml_mul_mat(ctx, wg, xg);
        ggml_tensor * y_zw = build_zwaan_q4k_custom_mul_mat(ctx, xg, &op0);
        ggml_tensor * x3d  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 2);
        check(build_zwaan_q4k_custom_mul_mat(ctx, x3d, &op0) == nullptr, "Q4_K dense rejects 3D x_f32");

        // MoE mul_mat_id with non-contiguous [1, E] scale_as.
        CustomQ4KMatMulCtx opm{&owned, sel};
        ggml_tensor * xm  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        std::memcpy(xm->data, x_f32.data(), static_cast<size_t>(K) * sizeof(float));
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
        static_cast<int32_t *>(ids->data)[0] = 0;
        static_cast<int32_t *>(ids->data)[1] = 1;
        ggml_tensor * sb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, E);
        static_cast<float *>(sb->data)[0] = 2.0f;  static_cast<float *>(sb->data)[1] = 999.0f;
        static_cast<float *>(sb->data)[2] = -3.0f; static_cast<float *>(sb->data)[3] = 888.0f;
        ggml_tensor * snc = ggml_view_2d(ctx, sb, 1, E, 2 * sizeof(float), 0);
        ggml_tensor * ym = build_zwaan_q4k_custom_mul_mat_id(ctx, xm, ids, &opm, snc);
        ggml_tensor * ym_unscaled = build_zwaan_q4k_custom_mul_mat_id(ctx, xm, ids, &opm, nullptr);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y_gg);
        ggml_build_forward_expand(gf, y_zw);
        ggml_build_forward_expand(gf, ym);
        ggml_build_forward_expand(gf, ym_unscaled);
        check(ggml_backend_graph_compute(cpu_be, gf) == GGML_STATUS_SUCCESS,
              "Q4_K dense + MoE custom graph compute succeeds");
        const double cos_gg = cosine_sim_vec(
            static_cast<const float *>(y_gg->data),
            static_cast<const float *>(y_zw->data),
            static_cast<size_t>(4 * M));
        check(cos_gg >= 0.9999, "Q4_K custom op matches unmodified GGML Q4_K mul_mat (cos >= 0.9999)");

        const float * up = static_cast<const float *>(ym_unscaled->data);
        const float * sp = static_cast<const float *>(ym->data);
        bool sc_ok = true;
        for (int64_t r = 0; r < M; ++r) {
            if (std::fabs(sp[r] - up[r] * 2.0f) > 1e-4f ||
                std::fabs(sp[M + r] - up[M + r] * (-3.0f)) > 1e-4f) {
                sc_ok = false;
            }
        }
        check(sc_ok, "Q4_K MoE mul_mat_id applies strided [1, n_exp] scale_as accurately");
        ggml_free(ctx);
    }
    ggml_backend_free(cpu_be);
}

void test_moe_hetero_mixed_kv_paged_cache() {
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    check(cpu_be != nullptr, "init CPU backend for hetero MoE mixed-KV PagedKvCache test");
    if (!cpu_be) { return; }

    ZwaanBufferPool pool;
    PagedKvCache kv;
    PagedKvConfig c{};
    c.n_layers = 6;
    c.n_head_kv = 4;
    c.head_dim_k = 32;
    c.head_dim_v = 32;
    // Heterogeneous MoE + hybrid + shared-KV + mixed F16/Q8_0 layout:
    // L0/L1 own F16 KV, L2 aliases L1, L3 is recurrent (-2), L4 owns Q8_0 (2h x 64d), L5 owns F16 (2h x 32d).
    c.n_head_kv_per_layer  = {4, 4, 4, 0, 2, 2};
    c.head_dim_k_per_layer = {32, 32, 32, 0, 64, 32};
    c.head_dim_v_per_layer = {32, 32, 32, 0, 64, 32};
    c.kv_source_layer      = {-1, -1, 1, -2, -1, -1};
    c.type_k_per_layer     = {GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F16};
    c.type_v_per_layer     = {GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F16};
    c.n_ctx = 128;
    c.n_seq_max = 4;
    c.block_size = 8;
    c.gpu_blocks = 0;
    c.host_blocks = 12;
    c.kv_offload = false;
    c.flash_attn = true;
    c.enable_prefix_cache = true;
    c.enable_checksums = true;
    c.model_sha256 = "moe-hetero-mixed-kv";

    std::string err;
    check(kv.allocate(pool, nullptr, nullptr, cpu_be, c, &err) == PagedKvStatus::Ok,
          "hetero MoE mixed-KV PagedKvCache allocate succeeds");
    check(kv.owns_kv_at(0) && kv.owns_kv_at(1) && !kv.owns_kv_at(2) && !kv.owns_kv_at(3) &&
          kv.owns_kv_at(4) && kv.owns_kv_at(5),
          "hetero MoE ownership map matches (-1 own, 1 alias, -2 recurrent)");
    check(kv.type_k_at(0) == GGML_TYPE_F16 && kv.type_k_at(4) == GGML_TYPE_Q8_0 &&
          kv.type_k_at(5) == GGML_TYPE_F16,
          "hetero MoE preserves per-layer F16/Q8_0 dtypes without silent promotion");
    check(kv.k_layer(2, KvTier::Host) == kv.k_layer(1, KvTier::Host) &&
          kv.k_layer(3, KvTier::Host) == nullptr,
          "aliased layer 2 shares layer 1 slab and recurrent layer 3 allocates zero slab");
    check(kv.k_layer(4, KvTier::Host) != nullptr && kv.k_layer(4, KvTier::Host)->type == GGML_TYPE_Q8_0,
          "layer 4 Q8_0 slab preserves GGML_TYPE_Q8_0");

    // Negative control: alias layer 2 cannot point to incompatible Q8_0 layer 4.
    PagedKvConfig bad = c;
    bad.kv_source_layer[2] = 4;
    PagedKvCache kv_bad;
    ZwaanBufferPool pool_bad;
    check(kv_bad.allocate(pool_bad, nullptr, nullptr, cpu_be, bad, &err) != PagedKvStatus::Ok,
          "hetero MoE rejects alias layer pointing to mismatched dtype/shape");

    // Multi-sequence prefix seal, isolation domain refusal, fork, COW write, rollback, reclaim.
    int32_t s0 = -1, s1 = -1, s2 = -1;
    const auto cs0 = kv.create_seq(-1, s0, &err);
    const auto cs1 = kv.create_seq(-1, s1, &err);
    const auto cs2 = kv.create_seq(-1, s2, &err);
    check(cs0 == PagedKvStatus::Ok && cs1 == PagedKvStatus::Ok && cs2 == PagedKvStatus::Ok,
          "create 3 sequences on hetero MoE paged KV");
    check(kv.set_seq_isolation_domain(s0, "tenant-a", &err) == PagedKvStatus::Ok &&
          kv.set_seq_isolation_domain(s1, "tenant-a", &err) == PagedKvStatus::Ok &&
          kv.set_seq_isolation_domain(s2, "tenant-b", &err) == PagedKvStatus::Ok,
          "assign tenant isolation domains");

    const std::vector<int32_t> toks = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    std::vector<int32_t> sids(toks.size(), s0), poss(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) { poss[i] = static_cast<int32_t>(i); }
    PagedBatchPlan bp;
    check(kv.prepare_batch_write(toks.data(), sids.data(), poss.data(), toks.size(), KvTier::Host, bp) == PagedKvStatus::Ok,
          "prepare batch write on hetero MoE paged KV");
    kv.commit_batch_write(bp);
    kv.release_exec_pins(bp);

    // Stamp distinct bytes into layer 0 (F16) and layer 4 (Q8_0) block 0 to verify COW preserves both.
    const auto h0_list = kv.seq_block_handles(s0);
    check(h0_list.size() == 2u, "10 tokens at block_size=8 occupy 2 logical blocks");
    if (h0_list.size() == 2u) {
        std::vector<uint8_t> pat0(kv.k_row_bytes_at(0) * c.block_size, 0x3C);
        std::vector<uint8_t> pat4(kv.k_row_bytes_at(4) * c.block_size, 0x5A);
        check(kv.write_block_k_from_host(h0_list[0], 0, pat0) &&
              kv.write_block_k_from_host(h0_list[0], 4, pat4),
              "write layer 0 (F16) and layer 4 (Q8_0) block payloads");
        check(kv.seal_seq_prefix(s0, 8, &err) == PagedKvStatus::Ok,
              "seal full 8-token prefix block on hetero MoE paged KV");
        int32_t reused = 0;
        check(kv.fork_seq_prefix(s0, s2, 8, reused, &err) != PagedKvStatus::Ok && reused == 0,
              "cross-tenant fork rejected cleanly");
        check(kv.fork_seq_prefix(s0, s1, 8, reused, &err) == PagedKvStatus::Ok && reused == 8,
              "same-tenant fork reuses 8 tokens");
        BlockHandle cow_h{};
        check(kv.ensure_writable_block(s1, 0, cow_h, &err) == PagedKvStatus::Ok && cow_h != h0_list[0],
              "COW allocates distinct writable block for forked child");
        std::vector<uint8_t> got0, got4;
        check(kv.copy_block_k_to_host(cow_h, 0, got0) && got0 == pat0 &&
              kv.copy_block_k_to_host(cow_h, 4, got4) && got4 == pat4,
              "COW preserves both F16 (L0) and Q8_0 (L4) bytes bit-exact");
    }

    check(kv.rollback_seq_range(s0, 8, -1, &err) == PagedKvStatus::Ok && kv.seq_n_used(s0) == 8,
          "rollback_seq_range trims tail past sealed prefix");
    check(kv.destroy_seq(s0, &err) == PagedKvStatus::Ok &&
          kv.destroy_seq(s1, &err) == PagedKvStatus::Ok &&
          kv.destroy_seq(s2, &err) == PagedKvStatus::Ok,
          "destroy all hetero MoE sequences");
    if (kv.is_seq_active(0)) { check(kv.destroy_seq(0, &err) == PagedKvStatus::Ok, "destroy default seq 0"); }
    kv.reclaim_unused_blocks(KvTier::Host);
    const PagedKvStats st = kv.stats();
    check(st.host_blocks_used == 0 && st.active_sequences == 0 && kv.check_invariants(&err),
          "zero leaked blocks and invariants hold after hetero MoE reclaim");

    kv.destroy();
    ggml_backend_free(cpu_be);
}

// #39 regression: migrating to an unallocated tier (0 blocks) fails closed with Unsupported,
// while same-tier migration is a safe no-op. Note: zwaan_qwen2_create intentionally sets
// host_blocks=0 when kv_offload=true unless callers request pp.host_blocks > 0.
void test_kv_migrate_zero_tier_fails_closed() {
    ensure_ggml_backends_loaded();
    ggml_backend_t cpu_be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check(cpu_be != nullptr, "cpu backend init for zero-tier migrate test");
    if (!cpu_be) { return; }

    PagedKvConfig c{};
    c.n_layers = 2;
    c.n_head_kv = 2;
    c.head_dim_k = 16;
    c.head_dim_v = 16;
    c.n_ctx = 64;
    c.n_seq_max = 2;
    c.block_size = 8;
    c.gpu_blocks = 0;
    c.host_blocks = 8;
    c.type_k = GGML_TYPE_F16;
    c.type_v = GGML_TYPE_F16;
    c.kv_offload = false;
    c.enable_checksums = true;
    c.enable_prefix_cache = true;
    c.model_sha256 = "z10f-mig-zero-tier";

    PagedKvCache kv;
    ZwaanBufferPool pool;
    std::string err;
    check(kv.allocate(pool, nullptr, nullptr, cpu_be, c, &err) == PagedKvStatus::Ok,
          "allocate host-only paged KV for migrate regression");
    int32_t s0 = -1;
    check(kv.create_seq(0, s0, &err) == PagedKvStatus::Ok || kv.is_seq_active(0), "create seq 0");
    if (s0 < 0) { s0 = 0; }
    const std::vector<int32_t> toks{10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<int32_t> sids(toks.size(), s0);
    const std::vector<int32_t> poss{0, 1, 2, 3, 4, 5, 6, 7};
    PagedBatchPlan bp;
    check(kv.prepare_batch_write(toks.data(), sids.data(), poss.data(), toks.size(), KvTier::Host, bp) == PagedKvStatus::Ok,
          "prepare host batch for migrate regression");
    kv.commit_batch_write(bp);
    kv.release_exec_pins(bp);

    check(kv.migrate_seq(s0, KvTier::Gpu, false, &err) == PagedKvStatus::Unsupported,
          "migrate_seq to unallocated/absent GPU tier returns Unsupported");
    check(kv.migrate_seq(s0, KvTier::Host, false, &err) == PagedKvStatus::Ok,
          "same-tier migrate_seq Host->Host is a safe no-op");
    const PagedKvStats st = kv.stats();
    check(st.mig_d2h_count == 0 && st.mig_h2d_count == 0 && kv.check_invariants(&err),
          "zero migration counters and valid invariants after rejected/noop migrate");

    check(kv.destroy_seq(s0, &err) == PagedKvStatus::Ok, "destroy seq 0");
    kv.reclaim_unused_blocks(KvTier::Host);
    kv.destroy();
    ggml_backend_free(cpu_be);
}

void test_op_offload_h2d_source_selection() {
    const auto pin = resolve_op_offload_h2d_bandwidth(1024, 0, 11.9e9, 5.5e9, 0.02, 0.04);
    check(std::string(pin.source_kind) == "pinned" && std::fabs(pin.effective_bps - 11.9e9) < 1.0,
          "pinned-only MoE selects pinned H2D");
    const auto pg = resolve_op_offload_h2d_bandwidth(0, 24771559424ULL, 11.9e9, 5.5e9, 0.02, 0.04);
    check(std::string(pg.source_kind) == "pageable" && std::fabs(pg.effective_bps - 5.5e9) < 1.0,
          "pageable-only MoE selects pageable H2D");
    const auto mix = resolve_op_offload_h2d_bandwidth(500, 500, 10.0e9, 5.0e9, 0.02, 0.05);
    const double exp_mix = 1000.0 / (500.0 / 10.0e9 + 500.0 / 5.0e9);
    check(std::string(mix.source_kind) == "mixed" && std::fabs(mix.effective_bps - exp_mix) < 1.0,
          "mixed MoE computes exact harmonic H2D");
    const auto fb = resolve_op_offload_h2d_bandwidth(0, 4096, 11.9e9, 0.0, 0.03, 0.0);
    check(std::string(fb.source_kind) == "pageable_unavailable" && fb.effective_bps == 0.0 && fb.effective_rel_iqr == 0.0,
          "missing pageable probe fails closed instead of assuming pinned H2D");
    const auto mix_fb = resolve_op_offload_h2d_bandwidth(4096, 4096, 11.9e9, 0.0, 0.03, 0.0);
    check(std::string(mix_fb.source_kind) == "pageable_unavailable" && mix_fb.effective_bps == 0.0 && mix_fb.effective_rel_iqr == 0.0,
          "mixed placement with missing pageable probe fails closed");
    const auto pin_unavail = resolve_op_offload_h2d_bandwidth(4096, 0, 0.0, 5.5e9, 0.0, 0.0);
    check(std::string(pin_unavail.source_kind) == "unavailable" && pin_unavail.effective_bps == 0.0,
          "pinned-only placement with missing pinned probe reports unavailable");

    zwaan_policy_op_offload_input_c_t oi{};
    oi.n_tokens = 64;
    oi.n_moe_layers = 40;
    oi.n_experts = 256;
    oi.n_experts_used = 8;
    oi.cpu_exp_bytes = 24771559424ULL;
    oi.max_single_exp_tensor_bytes = 250000000ULL;
    oi.exp_bytes_per_param = 0.5625;
    oi.free_vram_bytes = 8ULL << 30;
    oi.vram_reserve_bytes = 256ULL << 20;
    oi.pcie_h2d_bps = pg.effective_bps;
    oi.ddr_bw_bps = 37.5e9;
    oi.cpu_moe_gflops = 100.0;
    oi.gpu_moe_gflops = 5286.0;
    oi.pcie_h2d_rel_iqr = pg.effective_rel_iqr;
    oi.cpu_moe_gflops_rel_iqr = 0.03;
    oi.gpu_moe_gflops_rel_iqr = 0.03;
    zwaan_policy_op_offload_decision_c_t dec{};
    check(zwaan_internal_estimate_op_offload(&oi, &dec) == 0 && dec.enable_offload == 0u,
          "pageable H2D keeps Qwen4-35B-A3B 4-thread prefill(64) on CPU");
    zwaan_policy_op_offload_input_c_t oi_fb = oi;
    oi_fb.pcie_h2d_bps = fb.effective_bps;
    oi_fb.pcie_h2d_rel_iqr = fb.effective_rel_iqr;
    zwaan_policy_op_offload_decision_c_t dec_fb{};
    check(zwaan_internal_estimate_op_offload(&oi_fb, &dec_fb) == 0 &&
              dec_fb.enable_offload == 0u &&
              dec_fb.reason != nullptr &&
              std::string(dec_fb.reason) == "probe_unavailable_fail_safe",
          "unavailable pageable H2D triggers probe_unavailable_fail_safe on CPU");
}

void test_prefill_decode_sched_telemetry_separation() {
    ensure_ggml_backends_loaded();
    const std::string tmp_dir =
        "/tmp/zwaan_sched_telemetry_" + std::to_string(static_cast<long long>(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const std::string gguf_path = tmp_dir + "/tiny_qwen3moe.gguf";

    gguf_context * gc = gguf_init_empty();
    const int64_t n_embd = 64, n_head = 4, n_kv = 2, hd = 16, n_vocab = 32;
    const int64_t n_layers = 1, n_exp = 2, n_used = 1, n_ff_exp = 32;
    gguf_set_val_str(gc, "general.architecture", "qwen3moe");
    gguf_set_val_str(gc, "general.name", "tiny-sched-telemetry");
    gguf_set_val_u32(gc, "qwen3moe.block_count", n_layers);
    gguf_set_val_u32(gc, "qwen3moe.context_length", 64);
    gguf_set_val_u32(gc, "qwen3moe.embedding_length", n_embd);
    gguf_set_val_u32(gc, "qwen3moe.feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gc, "qwen3moe.attention.head_count", n_head);
    gguf_set_val_u32(gc, "qwen3moe.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gc, "qwen3moe.attention.key_length", hd);
    gguf_set_val_u32(gc, "qwen3moe.attention.value_length", hd);
    gguf_set_val_f32(gc, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen3moe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen3moe.vocab_size", n_vocab);
    gguf_set_val_u32(gc, "qwen3moe.expert_count", n_exp);
    gguf_set_val_u32(gc, "qwen3moe.expert_used_count", n_used);
    gguf_set_val_u32(gc, "qwen3moe.expert_feed_forward_length", n_ff_exp);

    std::vector<std::string> toks;
    std::vector<const char *> tok_ptrs;
    std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
    std::vector<int32_t> ttypes(static_cast<size_t>(n_vocab), 1);
    for (int i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
    for (const auto & s : toks) { tok_ptrs.push_back(s.c_str()); }
    gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), n_vocab);
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(gc, "tokenizer.ggml.add_bos_token", false);

    ggml_init_params gp{8ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    uint64_t seed = 0x51A7E22123456789ULL;
    auto next_f32 = [&](float amp) -> float {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * amp;
    };
    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne, float amp, bool fill_one = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { p[i] = fill_one ? 1.0f : next_f32(amp); }
        gguf_add_tensor(gc, t);
    };
    add_f32("token_embd.weight", {n_embd, n_vocab}, 0.10f);
    add_f32("output_norm.weight", {n_embd}, 0.0f, true);
    add_f32("output.weight", {n_embd, n_vocab}, 0.08f);
    add_f32("blk.0.attn_norm.weight", {n_embd}, 0.0f, true);
    add_f32("blk.0.attn_q.weight", {n_embd, n_head * hd}, 0.05f);
    add_f32("blk.0.attn_k.weight", {n_embd, n_kv * hd}, 0.05f);
    add_f32("blk.0.attn_v.weight", {n_embd, n_kv * hd}, 0.05f);
    add_f32("blk.0.attn_output.weight", {n_head * hd, n_embd}, 0.05f);
    add_f32("blk.0.attn_q_norm.weight", {hd}, 0.0f, true);
    add_f32("blk.0.attn_k_norm.weight", {hd}, 0.0f, true);
    add_f32("blk.0.ffn_norm.weight", {n_embd}, 0.0f, true);
    add_f32("blk.0.ffn_gate_inp.weight", {n_embd, n_exp}, 0.10f);
    add_f32("blk.0.ffn_gate_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.05f);
    add_f32("blk.0.ffn_up_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.05f);
    add_f32("blk.0.ffn_down_exps.weight", {n_ff_exp, n_embd, n_exp}, 0.05f);
    gguf_write_to_file(gc, gguf_path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);

    WeightMaterializeOptions opt{};
    opt.use_mmap = true;
    opt.n_gpu_layers = 0;
    opt.offload_routed_experts = false;
    std::unique_ptr<NativeWeightModel> model;
    const auto lres = NativeWeightModel::load(gguf_path, opt, model);
    check(lres.ok && model != nullptr, "load tiny CPU model for sched telemetry separation test");
    if (lres.ok && model) {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 64;
        cc.n_ubatch = 32;
        cc.n_threads = 2;
        cc.n_threads_batch = 2;
        cc.kv_offload = false;
        cc.attn_dispatch = AttentionDispatch::Standard;
        std::unique_ptr<Qwen2Runner> runner;
        check(Qwen2Runner::create(*model, cc, runner).ok() && runner != nullptr,
              "create Qwen2Runner for sched telemetry separation test");
        if (runner) {
            const std::vector<int32_t> prompt = {1, 3, 5, 7, 9, 11};
            check(runner->eval_tokens(prompt.data(), prompt.size(), 0, true).ok(),
                  "prefill eval succeeds");
            const auto st_pre = runner->stats();
            check(st_pre.prefill_sched_splits > 0 && st_pre.last_sched_splits == st_pre.prefill_sched_splits,
                  "prefill records prefill_sched_splits and last_sched_splits");
            check(st_pre.decode_sched_splits == 0 && !st_pre.last_eval_used_split_exec,
                  "prefill leaves decode_sched_splits zero and marks monolithic path");

            check(runner->recreate_sched_for_test(false), "recreate_sched_for_test succeeds");
            const auto st_rec = runner->stats();
            check(st_rec.last_sched_splits == 0 && st_rec.prefill_sched_splits == st_pre.prefill_sched_splits,
                  "recreate_sched clears stale last_sched_splits without erasing prefill_sched_splits");

            const int32_t d1 = 4;
            check(runner->eval_tokens(&d1, 1, static_cast<int32_t>(prompt.size()), true).ok(),
                  "first decode eval succeeds");
            const auto st_dec1 = runner->stats();
            check(st_dec1.decode_sched_splits > 0 &&
                      st_dec1.last_sched_splits == st_dec1.decode_sched_splits &&
                      st_dec1.prefill_sched_splits == st_pre.prefill_sched_splits &&
                      !st_dec1.last_eval_used_split_exec,
                  "decode populates decode_sched_splits while preserving prefill_sched_splits");

            const int32_t d2 = 6;
            check(runner->eval_tokens(&d2, 1, static_cast<int32_t>(prompt.size() + 1), true).ok(),
                  "cached decode eval succeeds");
            const auto st_dec2 = runner->stats();
            check(st_dec2.decode_sched_splits == st_dec1.decode_sched_splits &&
                      st_dec2.last_sched_splits == st_dec1.decode_sched_splits &&
                      !st_dec2.last_eval_used_split_exec,
                  "cached decode keeps decode_sched_splits and last_sched_splits synchronized");

            check(runner->reset().ok(), "runner reset succeeds");

            const std::vector<int32_t> m_toks = {2, 4};
            const std::vector<int32_t> m_pos  = {0, 1};
            std::vector<float> m_embd(static_cast<size_t>(2 * n_embd), 0.05f);
            Qwen2Runner::MixedEmbeddingsInput minp{};
            minp.tokens              = m_toks.data();
            minp.embeddings          = m_embd.data();
            minp.kv_positions        = m_pos.data();
            minp.n_tokens            = 2;
            minp.compute_last_logits = true;
            check(runner->eval_mixed_embeddings(minp).ok(),
                  "eval_mixed_embeddings succeeds");
            const auto st_mix = runner->stats();
            check(st_mix.prefill_sched_splits > 0 &&
                      st_mix.last_sched_splits == st_mix.prefill_sched_splits &&
                      !st_mix.last_eval_used_split_exec,
                  "eval_mixed_embeddings updates prefill_sched_splits and clears split-exec flag");
        }
    }
    std::filesystem::remove_all(tmp_dir, ec);
}

} // namespace

int main() {
    test_op_offload_h2d_source_selection();
    test_prefill_decode_sched_telemetry_separation();
    test_q40_scale_shapes_noncontig_and_overflow();
    test_meta_controller_ratchet_and_sticky_reset();
    test_d11_fragmented_trim_and_cold_load_timeout();
    test_buffer_pool_overflow_and_budget_guard();
    test_mgpu_offset_p2p_falls_back_cleanly();
    test_kv_policy_standard_no_silent_promote();
    test_cpu_repack_helper_null_safe();
    test_native_q4k_repack_and_simd_parity();
    test_moe_hetero_mixed_kv_paged_cache();
    test_kv_migrate_zero_tier_fails_closed();
    std::printf("test_zwaan_z10f_adaptive_serving: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
