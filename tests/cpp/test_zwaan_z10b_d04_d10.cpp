// D-10 (4-Layer Format Independence + SafeTensors) & D-04 (Zwaan-Owned Q4_0_8x8
// on UNMODIFIED GGML Substrate) Test & Benchmark Suite (Z10B-40 / Z10B-40b).
// Zero GGML patches, zero libllama, zero libgomp.

#include "zwaan_format_layer.h"
#include "zwaan_native_q40.h"
#include "zwaan_tensor_layout.h"
#include "zwaan_backend_loader.h"
#include "zwaan_cpu_isa.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { ++g_pass; }
    else { ++g_fail; std::fprintf(stderr, "FAIL: %s\n", msg.c_str()); }
}

void write_st_file(const fs::path & p, const std::string & header_json, const std::vector<uint8_t> & payload) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    const uint64_t hlen = header_json.size();
    for (int i = 0; i < 8; ++i) {
        const char b = static_cast<char>((hlen >> (i * 8)) & 0xFFu);
        f.write(&b, 1);
    }
    f.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
    if (!payload.empty()) {
        f.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
}

double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) { return 0.0; }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double max_abs_diff(const float * a, const float * b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

void test_d10_format_and_safetensors(const fs::path & tmp) {
    // 1. Valid single-file SafeTensors (BF16 + F32 + __metadata__).
    const fs::path st1 = tmp / "model.safetensors";
    std::vector<uint8_t> payload(16 + 16, 0x3C); // 8 BF16 + 4 F32
    const std::string hdr1 =
        "{\"__metadata__\":{\"format\":\"pt\"},"
        "\"w\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]},"
        "\"b\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]}}";
    write_st_file(st1, hdr1, payload);

    check(detect_model_format_by_magic(st1.string()) == ModelFormatKind::SafeTensors, "sniff SafeTensors magic");
    std::unique_ptr<SafeTensorsModel> sm;
    auto err = SafeTensorsModel::open(st1.string(), LoaderOptions{}, sm);
    check(err.ok() && sm != nullptr, "open valid SafeTensors: " + err.message);
    if (sm) {
        const ISerializationReader & reader = *sm;
        check(reader.format() == ModelFormatKind::SafeTensors && reader.is_readonly(), "Layer 1 read-only SafeTensors");
        check(reader.metadata_string("format") == "pt", "SafeTensors __metadata__ parsed");
        const TensorDesc * tw = reader.find_tensor("w");
        check(tw && tw->n_dims == 2 && tw->ne[0] == 4 && tw->ne[1] == 2 && tw->quant.type_id == 30,
              "SafeTensors shape reversed to GGML ne[0]=inner & BF16 mapped");
        if (tw) {
            const QuantRepDesc qr = describe_quant_rep(tw->quant);
            check(qr.lossless_supported && qr.canonical_name == "bf16", "Layer 2 QuantRepDesc BF16");
            const TensorLayoutDesc tl = make_canonical_layout(tw->name, tw->quant.type_id, tw->n_dims, tw->ne, tw->nbytes, true);
            check(tl.source_file_readonly && tl.reclaimable_clean && tl.amplification_ratio() == 1.0,
                  "Layer 3 canonical layout 1.0x readonly");
        }
    }

    // 2. Multi-shard HuggingFace index.json.
    const fs::path s0 = tmp / "model-00001-of-00002.safetensors";
    const fs::path s1 = tmp / "model-00002-of-00002.safetensors";
    const fs::path idx = tmp / "model.safetensors.index.json";
    write_st_file(s0, "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}", std::vector<uint8_t>(16, 1));
    write_st_file(s1, "{\"c\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,8]}}", std::vector<uint8_t>(8, 2));
    {
        std::ofstream f(idx);
        f << "{\"metadata\":{\"total_size\":24},\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"c\":\"model-00002-of-00002.safetensors\"}}";
    }
    std::unique_ptr<SafeTensorsModel> msh;
    check(SafeTensorsModel::open(idx.string(), LoaderOptions{}, msh).ok() && msh && msh->shards().size() == 2 && msh->tensors().size() == 2,
          "multi-shard SafeTensors index.json loads");

    // 3. Hardening attacks: overlap, duplicate key, path traversal, truncated, bad dtype.
    const fs::path ov_p = tmp / "overlap.safetensors";
    write_st_file(ov_p,
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
        "\"y\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[8,24]}}",
        std::vector<uint8_t>(24, 0));
    std::unique_ptr<SafeTensorsModel> bad;
    check(SafeTensorsModel::open(ov_p.string(), LoaderOptions{}, bad).code == LoaderErrorCode::OutOfBoundsLayout,
          "overlapping SafeTensors offsets rejected");

    const fs::path dup_p = tmp / "dup.safetensors";
    write_st_file(dup_p,
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
        "\"x\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]}}",
        std::vector<uint8_t>(32, 0));
    check(SafeTensorsModel::open(dup_p.string(), LoaderOptions{}, bad).code == LoaderErrorCode::DuplicateTensor,
          "duplicate SafeTensors key rejected");

    const fs::path tr_idx = tmp / "trav.index.json";
    { std::ofstream f(tr_idx); f << "{\"weight_map\":{\"a\":\"../evil.safetensors\"}}"; }
    check(!SafeTensorsModel::open(tr_idx.string(), LoaderOptions{}, bad).ok(), "path traversal in index.json rejected");

    const fs::path bdt_p = tmp / "baddtype.safetensors";
    write_st_file(bdt_p, "{\"x\":{\"dtype\":\"Q99\",\"shape\":[4],\"data_offsets\":[0,4]}}", std::vector<uint8_t>(4, 0));
    check(SafeTensorsModel::open(bdt_p.string(), LoaderOptions{}, bad).code == LoaderErrorCode::UnsupportedQuantization,
          "unknown SafeTensors dtype rejected fail-closed");

    // 4. Layer 4 Execution Strategy decoupling.
    ExecutionStrategyInput esi{};
    esi.backend = QuantBackend::Cpu;
    esi.weight_type_id = 2; // Q4_0
    esi.ne0 = 2048; esi.ne1 = 1024;
    esi.prefer_zwaan_native = true;
    esi.allow_repack_headroom = true;
    esi.has_avx2_or_avx512 = true;
    auto d_nat = select_execution_strategy(esi);
    check(d_nat.strategy == ExecutionStrategyKind::ZwaanNativeQ40Simd && !d_nat.uses_ggml_patch &&
          d_nat.preferred_layout == TensorLayoutKind::ZwaanQ4_0_8x8_U4,
          "D-10 selects Zwaan-native Q4_0 on unmodified GGML");
    esi.allow_repack_headroom = false;
    auto d_fb = select_execution_strategy(esi);
    check(d_fb.strategy == ExecutionStrategyKind::GgmlCpuDefault && d_fb.fallback_applied,
          "D-10 falls back cleanly to canonical CPU default when RAM headroom tight");
    esi.weight_type_id = 40; // NVFP4 fail-closed
    auto d_rej = select_execution_strategy(esi);
    check(d_rej.strategy == ExecutionStrategyKind::RejectUnsupported, "D-10 rejects NVFP4 fail-closed");
}

void test_and_bench_d04_native_q40() {
    ensure_ggml_backends_loaded();
    const int64_t K = 2048;
    const int64_t M = 1024;
    const int64_t N_TOKENS = 8;

    // Deterministic synthetic Q4_0 weights + FP32 activations.
    std::vector<float> w_f32(static_cast<size_t>(K * M));
    std::vector<float> x_f32(static_cast<size_t>(K * N_TOKENS));
    uint64_t seed = 0x123456789ABCDEFULL;
    auto rnd = [&]() -> float {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * 0.2f;
    };
    for (auto & v : w_f32) { v = rnd(); }
    for (auto & v : x_f32) { v = rnd(); }

    const size_t qsz = ggml_row_size(GGML_TYPE_Q4_0, K) * static_cast<size_t>(M);
    std::vector<uint8_t> raw_q40(qsz);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, w_f32.data(), raw_q40.data(), 0, M, K, nullptr);

    // 1. Lossless pack -> unpack round-trip.
    q40::OwnedQ40Tensor owned;
    check(owned.pack_from_raw(raw_q40.data(), K, M, 1), "pack Q4_0 -> ZwaanBlockQ4_0x8 ok");
    check(owned.nbytes() == raw_q40.size(), "ZwaanBlockQ4_0x8 has 1.000x byte size (zero amplification)");
    std::vector<uint8_t> roundtrip(qsz, 0);
    q40::unpack_zwaan_8x8_to_q4_0(owned.tiles.data(), roundtrip.data(), K, M);
    check(roundtrip == raw_q40, "ZwaanBlockQ4_0x8 pack/unpack bit-exact round-trip");

    // 2. Explicit ^0x08 GGML pre-XORed block_q4_0x8 conversion test (1 tile).
    {
        const auto * src = reinterpret_cast<const q40::RawBlockQ4_0 *>(raw_q40.data());
        const int64_t nb = K / 32;
        uint8_t ggml_xored[144]{};
        for (int r = 0; r < 8; ++r) {
            std::memcpy(ggml_xored + r * 2, &src[r * nb].d, 2);
        }
        for (int i = 0; i < 16; ++i) {
            const int r = i % 8;
            const int off = (i / 8) * 8;
            for (int j = 0; j < 8; ++j) {
                ggml_xored[16 + i * 8 + j] = static_cast<uint8_t>(src[r * nb].qs[off + j] ^ 0x88u);
            }
        }
        q40::ZwaanBlockQ4_0x8 conv{};
        q40::convert_ggml_xored_q4_0x8_to_zwaan(ggml_xored, &conv);
        check(std::memcmp(&conv, &owned.tiles[0], sizeof(conv)) == 0,
              "^0x08 GGML pre-XORed block_q4_0x8 converts bit-exact to ZwaanBlockQ4_0x8");
    }

    // 3. Numerical parity: Scalar == AVX2 == AVX-512 == AVX-512-VNNI (both Q8_0 quant and matmul).
    std::vector<q40::ZwaanBlockQ8_0> x_q8(static_cast<size_t>(N_TOKENS * (K / 32)));
    std::vector<q40::ZwaanBlockQ8_0> x_q8_a2(x_q8.size()), x_q8_a5(x_q8.size());
    q40::quantize_zwaan_q8_0_scalar(x_f32.data(), x_q8.data(), K, N_TOKENS);
    q40::quantize_zwaan_q8_0_avx2(x_f32.data(), x_q8_a2.data(), K, N_TOKENS);
    const auto & isa = probe_cpu_isa_verified();
    bool q8_a2_eq = true, q8_a5_eq = true;
    for (size_t i = 0; i < x_q8.size(); ++i) {
        if (x_q8[i].asum8 != x_q8_a2[i].asum8 || std::memcmp(x_q8[i].qs, x_q8_a2[i].qs, 32) != 0) {
            q8_a2_eq = false;
        }
    }
    if (isa.avx512f) {
        q40::quantize_zwaan_q8_0_avx512(x_f32.data(), x_q8_a5.data(), K, N_TOKENS);
        for (size_t i = 0; i < x_q8.size(); ++i) {
            if (x_q8[i].asum8 != x_q8_a5[i].asum8 || std::memcmp(x_q8[i].qs, x_q8_a5[i].qs, 32) != 0) {
                q8_a5_eq = false;
            }
        }
    }
    check(q8_a2_eq && q8_a5_eq, "SIMD Q8_0 quantizer matches Scalar bit-exact (qs + asum8)");

    std::vector<float> y_ref(static_cast<size_t>(M * N_TOKENS), 0.0f);
    std::vector<float> y_sc(static_cast<size_t>(M * N_TOKENS), 0.0f);
    std::vector<float> y_a2(static_cast<size_t>(M * N_TOKENS), 0.0f);
    std::vector<float> y_a5(static_cast<size_t>(M * N_TOKENS), 0.0f);
    std::vector<float> y_vn(static_cast<size_t>(M * N_TOKENS), 0.0f);
    q40::matmul_q4_0_ref_f32(raw_q40.data(), x_f32.data(), y_ref.data(), K, M, N_TOKENS);
    q40::matmul_zwaan_q40_scalar(owned.tiles.data(), x_q8.data(), y_sc.data(), K, M, N_TOKENS, 0, M / 8);
    q40::matmul_zwaan_q40_avx2(owned.tiles.data(), x_q8.data(), y_a2.data(), K, M, N_TOKENS, 0, M / 8);
    if (isa.avx512f && isa.avx512bw && isa.avx512vl && isa.fma && isa.f16c) {
        q40::matmul_zwaan_q40_avx512(owned.tiles.data(), x_q8.data(), y_a5.data(), K, M, N_TOKENS, 0, M / 8);
    } else {
        y_a5 = y_sc;
    }
    const auto selected = q40::select_q40_simd_backend();
    q40::matmul_zwaan_q4_0x8_q8_0_slice(owned.tiles.data(), x_q8.data(), y_vn.data(), K, M, N_TOKENS, 0, M / 8, selected);

    const double cos_sc = cosine_sim(y_ref.data(), y_sc.data(), y_ref.size());
    const double mad_a2 = max_abs_diff(y_sc.data(), y_a2.data(), y_sc.size());
    const double mad_a5 = max_abs_diff(y_sc.data(), y_a5.data(), y_sc.size());
    const double mad_vn = max_abs_diff(y_sc.data(), y_vn.data(), y_sc.size());
    check(cos_sc >= 0.9999, "Scalar Q4_0x8 vs FP32 ref cosine >= 0.9999");
    check(mad_a2 < 1e-4, "AVX2 Q4_0x8 matches Scalar (mad < 1e-4)");
    check(mad_a5 < 1e-4, "AVX-512 BW/VL Q4_0x8 matches Scalar (mad < 1e-4)");
    check(mad_vn < 1e-4, "Selected SIMD (" + std::string(q40::q40_simd_backend_name(selected)) + ") matches Scalar (mad < 1e-4)");
    std::printf("D04_PARITY: cos_sc_vs_f32=%.8f mad_avx2_vs_sc=%.3e mad_avx512_vs_sc=%.3e mad_%s_vs_sc=%.3e\n",
                cos_sc, mad_a2, mad_a5, q40::q40_simd_backend_name(selected), mad_vn);

    // 3b. Exercise 8 + 4 + 1 token tiling tails explicitly (N=13).
    {
        const int64_t n13 = 13;
        std::vector<float> x13(static_cast<size_t>(K * n13));
        for (auto & v : x13) { v = rnd(); }
        std::vector<q40::ZwaanBlockQ8_0> q13(static_cast<size_t>(n13 * (K / 32)));
        q40::quantize_f32_to_zwaan_q8_0(x13.data(), q13.data(), K, n13);
        std::vector<float> s13(static_cast<size_t>(M * n13), 0.0f), d13(static_cast<size_t>(M * n13), 0.0f);
        q40::matmul_zwaan_q40_scalar(owned.tiles.data(), q13.data(), s13.data(), K, M, n13, 0, M / 8);
        q40::matmul_zwaan_q4_0x8_q8_0_slice(owned.tiles.data(), q13.data(), d13.data(), K, M, n13, 0, M / 8, selected);
        check(max_abs_diff(s13.data(), d13.data(), s13.size()) < 1e-4,
              "N=13 (8+4+1 tail) matches Scalar (" + std::string(q40::q40_simd_backend_name(selected)) + ")");
    }

    // 4. Verify unmodified GGML CPU backend executes Zwaan custom op on persistent threads + compare vs GGML mul_mat & CPU_REPACK.
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    check(cpu_be != nullptr, "init CPU backend");
    if (!cpu_be) { return; }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto set_nt = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads"));
    if (set_nt) { set_nt(cpu_be, 4); }

    auto bench_graph = [&](ggml_backend_buffer_type_t w_buft, bool use_zwaan_custom, int64_t n_tok,
                           std::vector<float> & out_y, double & out_ms) -> bool {
        ggml_init_params gp{ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true};
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tok);
        ggml_tensor * y = nullptr;
        ggml_tensor * w = nullptr;
        q40::CustomQ40MatMulCtx op_ctx{&owned, selected, nullptr, 0};
        if (use_zwaan_custom) {
            y = q40::build_zwaan_q40_custom_mul_mat(ctx, x, &op_ctx);
        } else {
            w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, M);
            y = ggml_mul_mat(ctx, w, x);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);

        ggml_backend_buffer_type_t def_buft = ggml_backend_get_default_buffer_type(cpu_be);
        ggml_backend_buffer_t xb = ggml_backend_buft_alloc_buffer(def_buft, ggml_backend_buft_get_alloc_size(def_buft, x));
        ggml_backend_buffer_t yb = ggml_backend_buft_alloc_buffer(def_buft, ggml_backend_buft_get_alloc_size(def_buft, y));
        ggml_backend_buffer_t wb = nullptr;
        if (w) {
            ggml_backend_buffer_type_t eb = w_buft ? w_buft : def_buft;
            wb = ggml_backend_buft_alloc_buffer(eb, ggml_backend_buft_get_alloc_size(eb, w));
            if (!wb || ggml_backend_tensor_alloc(wb, w, ggml_backend_buffer_get_base(wb)) != GGML_STATUS_SUCCESS) {
                if (wb) ggml_backend_buffer_free(wb);
                ggml_backend_buffer_free(xb); ggml_backend_buffer_free(yb); ggml_free(ctx);
                return false;
            }
            ggml_backend_tensor_set(w, raw_q40.data(), 0, raw_q40.size());
        }
        bool ok = xb && yb &&
                  ggml_backend_tensor_alloc(xb, x, ggml_backend_buffer_get_base(xb)) == GGML_STATUS_SUCCESS &&
                  ggml_backend_tensor_alloc(yb, y, ggml_backend_buffer_get_base(yb)) == GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_set(x, x_f32.data(), 0, static_cast<size_t>(K * n_tok) * sizeof(float));
            ok = (ggml_backend_graph_compute(cpu_be, gf) == GGML_STATUS_SUCCESS);
            if (ok) {
                constexpr int kReps = 30;
                std::vector<double> ms_s;
                for (int it = 0; it < kReps; ++it) {
                    const auto t0 = std::chrono::steady_clock::now();
                    ggml_backend_graph_compute(cpu_be, gf);
                    ms_s.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
                std::sort(ms_s.begin(), ms_s.end());
                out_ms = ms_s[ms_s.size() / 2];
                out_y.resize(static_cast<size_t>(M * n_tok));
                ggml_backend_tensor_get(y, out_y.data(), 0, out_y.size() * sizeof(float));
            }
        }
        if (wb) ggml_backend_buffer_free(wb);
        if (xb) ggml_backend_buffer_free(xb);
        if (yb) ggml_backend_buffer_free(yb);
        ggml_free(ctx);
        return ok;
    };

    ggml_backend_buffer_type_t repack_buft = nullptr;
    auto get_extra = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts"));
    if (get_extra) {
        for (auto * it = get_extra(cpu_dev); it && *it; ++it) {
            const char * nm = ggml_backend_buft_name(*it);
            if (nm && std::strcmp(nm, "CPU_REPACK") == 0) { repack_buft = *it; break; }
        }
    }

    for (int64_t nt : {int64_t{1}, int64_t{4}, int64_t{8}}) {
        std::vector<float> y_raw, y_rp, y_zw;
        double ms_raw = 0, ms_rp = 0, ms_zw = 0;
        const bool ok_raw = bench_graph(nullptr, false, nt, y_raw, ms_raw);
        const bool ok_rp  = repack_buft && bench_graph(repack_buft, false, nt, y_rp, ms_rp);
        const bool ok_zw  = bench_graph(nullptr, true, nt, y_zw, ms_zw);
        check(ok_raw && ok_zw, "raw & zwaan custom graph compute ok N=" + std::to_string(nt));
        if (ok_raw && ok_zw) {
            const double c_zw = cosine_sim(y_ref.data(), y_zw.data(), static_cast<size_t>(M * nt));
            const double c_rp = ok_rp ? cosine_sim(y_ref.data(), y_rp.data(), static_cast<size_t>(M * nt)) : 0.0;
            const double mad_rp = ok_rp ? max_abs_diff(y_ref.data(), y_rp.data(), static_cast<size_t>(M * nt)) : 0.0;
            check(c_zw >= 0.9999, "Zwaan custom GGML_OP_CUSTOM parity >= 0.9999 N=" + std::to_string(nt));
            std::printf("D04_BENCH N=%lld (K=%lld M=%lld t=4): raw=%.4fms | cpu_repack=%.4fms (cos=%.4f mad=%.4f) | zwaan_q40_%s=%.4fms (cos=%.6f)\n",
                        static_cast<long long>(nt), static_cast<long long>(K), static_cast<long long>(M),
                        ms_raw, ms_rp, c_rp, mad_rp,
                        q40::q40_simd_backend_name(selected), ms_zw, c_zw);
        }
    }

    // 5. Routed MoE mul_mat_id via GGML_OP_CUSTOM on unmodified GGML.
    {
        const int64_t mK = 256, mM = 128, n_exp = 4, n_used = 2;
        std::vector<float> ew(static_cast<size_t>(mK * mM * n_exp));
        for (auto & v : ew) { v = rnd(); }
        const size_t eqsz = ggml_row_size(GGML_TYPE_Q4_0, mK) * static_cast<size_t>(mM * n_exp);
        std::vector<uint8_t> raw_e(eqsz);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, ew.data(), raw_e.data(), 0, mM * n_exp, mK, nullptr);
        q40::OwnedQ40Tensor moe_w;
        check(moe_w.pack_from_raw(raw_e.data(), mK, mM, n_exp), "pack MoE 3D Q4_0");
        q40::CustomQ40MatMulCtx mctx{&moe_w, selected, nullptr, 0};
        ggml_init_params gp{ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true};
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mK, 1);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        ggml_tensor * y = q40::build_zwaan_q40_custom_mul_mat_id(ctx, x, ids, &mctx);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        auto buft = ggml_backend_get_default_buffer_type(cpu_be);
        auto xb = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, x));
        auto ib = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, ids));
        auto yb = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, y));
        ggml_backend_tensor_alloc(xb, x, ggml_backend_buffer_get_base(xb));
        ggml_backend_tensor_alloc(ib, ids, ggml_backend_buffer_get_base(ib));
        ggml_backend_tensor_alloc(yb, y, ggml_backend_buffer_get_base(yb));
        const int32_t sel_ids[2] = {3, 1};
        ggml_backend_tensor_set(x, x_f32.data(), 0, static_cast<size_t>(mK) * sizeof(float));
        ggml_backend_tensor_set(ids, sel_ids, 0, sizeof(sel_ids));
        check(ggml_backend_graph_compute(cpu_be, gf) == GGML_STATUS_SUCCESS, "MoE mul_mat_id custom op compute ok");
        std::vector<float> got(static_cast<size_t>(mM * n_used)), exp_out(static_cast<size_t>(mM * n_used));
        ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
        const size_t raw_e_bytes = ggml_row_size(GGML_TYPE_Q4_0, mK) * static_cast<size_t>(mM);
        q40::matmul_q4_0_ref_f32(raw_e.data() + 3 * raw_e_bytes, x_f32.data(), exp_out.data(), mK, mM, 1);
        q40::matmul_q4_0_ref_f32(raw_e.data() + 1 * raw_e_bytes, x_f32.data(), exp_out.data() + mM, mK, mM, 1);
        check(cosine_sim(exp_out.data(), got.data(), got.size()) >= 0.9999, "MoE mul_mat_id custom op parity >= 0.9999");
        ggml_backend_buffer_free(xb); ggml_backend_buffer_free(ib); ggml_backend_buffer_free(yb);
        ggml_free(ctx);

        // 5b. total_jobs == 1 (tile-split parallelism across nth=4) + F32 & F16 per-expert scale_as.
        auto test_single_job_scaled = [&](bool use_f16_scale, const char * tag) {
            ggml_init_params gp2{ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true};
            ggml_context * c2 = ggml_init(gp2);
            ggml_tensor * x2 = ggml_new_tensor_2d(c2, GGML_TYPE_F32, mK, 1);
            ggml_tensor * i2 = ggml_new_tensor_2d(c2, GGML_TYPE_I32, 1, 1);
            ggml_tensor * s2 = ggml_new_tensor_1d(c2, use_f16_scale ? GGML_TYPE_F16 : GGML_TYPE_F32, n_exp);
            ggml_tensor * y2 = q40::build_zwaan_q40_custom_mul_mat_id(c2, x2, i2, &mctx, s2);
            ggml_cgraph * gf2 = ggml_new_graph(c2);
            ggml_build_forward_expand(gf2, y2);
            auto xb2 = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, x2));
            auto ib2 = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, i2));
            auto sb2 = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, s2));
            auto yb2 = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, y2));
            ggml_backend_tensor_alloc(xb2, x2, ggml_backend_buffer_get_base(xb2));
            ggml_backend_tensor_alloc(ib2, i2, ggml_backend_buffer_get_base(ib2));
            ggml_backend_tensor_alloc(sb2, s2, ggml_backend_buffer_get_base(sb2));
            ggml_backend_tensor_alloc(yb2, y2, ggml_backend_buffer_get_base(yb2));
            const int32_t one_id = 2;
            const float scales_f32[4] = {0.5f, 1.25f, 2.5f, 0.75f};
            ggml_backend_tensor_set(x2, x_f32.data(), 0, static_cast<size_t>(mK) * sizeof(float));
            ggml_backend_tensor_set(i2, &one_id, 0, sizeof(one_id));
            if (use_f16_scale) {
                ggml_fp16_t scales_f16[4];
                for (int i = 0; i < 4; ++i) { scales_f16[i] = ggml_fp32_to_fp16(scales_f32[i]); }
                ggml_backend_tensor_set(s2, scales_f16, 0, sizeof(scales_f16));
            } else {
                ggml_backend_tensor_set(s2, scales_f32, 0, sizeof(scales_f32));
            }
            check(ggml_backend_graph_compute(cpu_be, gf2) == GGML_STATUS_SUCCESS,
                  std::string("MoE single-job tile-split ") + tag + " compute ok");
            std::vector<float> got2(static_cast<size_t>(mM)), exp2(static_cast<size_t>(mM));
            ggml_backend_tensor_get(y2, got2.data(), 0, got2.size() * sizeof(float));
            q40::matmul_q4_0_ref_f32(raw_e.data() + static_cast<size_t>(one_id) * raw_e_bytes, x_f32.data(), exp2.data(), mK, mM, 1);
            for (float & v : exp2) { v *= scales_f32[one_id]; }
            check(cosine_sim(exp2.data(), got2.data(), got2.size()) >= 0.9999 &&
                  max_abs_diff(exp2.data(), got2.data(), got2.size()) < 0.05,
                  std::string("MoE single-job tile-split ") + tag + " scale_as parity");
            ggml_backend_buffer_free(xb2); ggml_backend_buffer_free(ib2);
            ggml_backend_buffer_free(sb2); ggml_backend_buffer_free(yb2);
            ggml_free(c2);
        };
        test_single_job_scaled(false, "F32");
        test_single_job_scaled(true, "F16");
    }

    ggml_backend_free(cpu_be);
}

} // namespace

int main() {
    std::string tmpl = (fs::temp_directory_path() / "zwaan_d10_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char * d = mkdtemp(buf.data());
    check(d != nullptr, "mkdtemp d10");
    if (d) {
        test_d10_format_and_safetensors(d);
        fs::remove_all(d);
    }
    test_and_bench_d04_native_q40();
    std::printf("test_zwaan_z10b_d04_d10: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
