// Z10-Final #32: Measured lossless vs explicit lossy KV packing evaluation harness.
// Compares pure-stdlib lossless byte-plane/XOR-delta RLE codecs (bit-exact round-trip)
// against GGML's opt-in lossy Q8_0 and Q4_0 block quantizers on synthetic 16 MiB KV slabs.
// Zero new dependencies, zero thermal loops, zero llama.cpp references.

#include "zwaan_backend_loader.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// PackBits-style byte RLE (pure stdlib, lossless, bounded worst-case overhead <= 1/128 + 1).
void rle_encode(const uint8_t * in, size_t n, std::vector<uint8_t> & out) {
    out.clear();
    out.reserve(n + n / 64u + 16u);
    size_t i = 0;
    while (i < n) {
        size_t run = 1;
        while (i + run < n && run < 128u && in[i + run] == in[i]) {
            ++run;
        }
        if (run >= 3u) {
            out.push_back(static_cast<uint8_t>(128u + (run - 1u)));
            out.push_back(in[i]);
            i += run;
            continue;
        }
        const size_t lit_start = i;
        ++i;
        while (i < n && (i - lit_start) < 128u) {
            if (i + 2u < n && in[i] == in[i + 1u] && in[i] == in[i + 2u]) {
                break;
            }
            ++i;
        }
        const size_t lit_len = i - lit_start;
        out.push_back(static_cast<uint8_t>(lit_len - 1u));
        out.insert(out.end(), in + lit_start, in + i);
    }
}

bool rle_decode(const uint8_t * in, size_t in_len, uint8_t * out, size_t out_len) {
    size_t ip = 0;
    size_t op = 0;
    while (ip < in_len) {
        const uint8_t hdr = in[ip++];
        if (hdr >= 128u) {
            const size_t cnt = static_cast<size_t>(hdr - 128u) + 1u;
            if (ip >= in_len || op + cnt > out_len) { return false; }
            std::memset(out + op, in[ip++], cnt);
            op += cnt;
        } else {
            const size_t cnt = static_cast<size_t>(hdr) + 1u;
            if (ip + cnt > in_len || op + cnt > out_len) { return false; }
            std::memcpy(out + op, in + ip, cnt);
            ip += cnt;
            op += cnt;
        }
    }
    return op == out_len;
}

// Lossless F16 byte-plane split (+ optional XOR delta on exponent/sign plane).
void byteplane_encode(const uint8_t * src, size_t nbytes, bool xor_delta,
                      std::vector<uint8_t> & packed, std::vector<uint8_t> & scratch) {
    const size_t n_elems = nbytes / 2u;
    scratch.resize(nbytes);
    uint8_t * hi = scratch.data();
    uint8_t * lo = scratch.data() + n_elems;
    uint8_t prev_hi = 0;
    uint8_t prev_lo = 0;
    for (size_t i = 0; i < n_elems; ++i) {
        const uint8_t b_lo = src[2u * i];
        const uint8_t b_hi = src[2u * i + 1u];
        if (xor_delta) {
            hi[i] = static_cast<uint8_t>(b_hi ^ prev_hi);
            lo[i] = static_cast<uint8_t>(b_lo ^ prev_lo);
            prev_hi = b_hi;
            prev_lo = b_lo;
        } else {
            hi[i] = b_hi;
            lo[i] = b_lo;
        }
    }
    rle_encode(scratch.data(), nbytes, packed);
}

bool byteplane_decode(const std::vector<uint8_t> & packed, size_t nbytes, bool xor_delta,
                      uint8_t * dst, std::vector<uint8_t> & scratch) {
    const size_t n_elems = nbytes / 2u;
    scratch.resize(nbytes);
    if (!rle_decode(packed.data(), packed.size(), scratch.data(), nbytes)) {
        return false;
    }
    const uint8_t * hi = scratch.data();
    const uint8_t * lo = scratch.data() + n_elems;
    uint8_t prev_hi = 0;
    uint8_t prev_lo = 0;
    for (size_t i = 0; i < n_elems; ++i) {
        const uint8_t b_hi = xor_delta ? static_cast<uint8_t>(hi[i] ^ prev_hi) : hi[i];
        const uint8_t b_lo = xor_delta ? static_cast<uint8_t>(lo[i] ^ prev_lo) : lo[i];
        prev_hi = b_hi;
        prev_lo = b_lo;
        dst[2u * i] = b_lo;
        dst[2u * i + 1u] = b_hi;
    }
    return true;
}

double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return den > 0.0 ? (dot / den) : 0.0;
}

double max_abs_err(const float * a, const float * b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) { m = d; }
    }
    return m;
}

void run_slab_eval(const char * label, const std::vector<float> & src_f32, size_t page_elems) {
    const size_t n_elems = src_f32.size();
    const size_t f16_bytes = n_elems * sizeof(ggml_fp16_t);
    std::vector<ggml_fp16_t> f16_slab(n_elems);
    ggml_fp32_to_fp16_row(src_f32.data(), f16_slab.data(), static_cast<int64_t>(n_elems));
    const uint8_t * raw = reinterpret_cast<const uint8_t *>(f16_slab.data());

    std::vector<uint8_t> packed, scratch, decoded(f16_bytes);
    const double raw_gb = static_cast<double>(f16_bytes) / 1e9;

    // 1. Raw byte RLE (lossless).
    auto t0 = Clock::now();
    rle_encode(raw, f16_bytes, packed);
    auto t1 = Clock::now();
    bool ok = rle_decode(packed.data(), packed.size(), decoded.data(), f16_bytes);
    auto t2 = Clock::now();
    const bool exact_rle = ok && (std::memcmp(decoded.data(), raw, f16_bytes) == 0);
    check(exact_rle, "byte-RLE lossless round-trip is bit-exact");
    std::printf("EVAL %-20s %-18s ratio=%.3fx enc_gbs=%.2f dec_gbs=%.2f exact=%d cos=1.000000 max_err=0.000e+00\n",
                label, "lossless_rle",
                static_cast<double>(f16_bytes) / static_cast<double>(packed.size()),
                raw_gb / (elapsed_ms(t0, t1) * 1e-3),
                raw_gb / (elapsed_ms(t1, t2) * 1e-3),
                exact_rle ? 1 : 0);

    // 2. Byte-plane split + RLE (lossless).
    t0 = Clock::now();
    byteplane_encode(raw, f16_bytes, false, packed, scratch);
    t1 = Clock::now();
    ok = byteplane_decode(packed, f16_bytes, false, decoded.data(), scratch);
    t2 = Clock::now();
    const bool exact_bp = ok && (std::memcmp(decoded.data(), raw, f16_bytes) == 0);
    check(exact_bp, "byte-plane RLE lossless round-trip is bit-exact");
    std::printf("EVAL %-20s %-18s ratio=%.3fx enc_gbs=%.2f dec_gbs=%.2f exact=%d cos=1.000000 max_err=0.000e+00\n",
                label, "lossless_bp_rle",
                static_cast<double>(f16_bytes) / static_cast<double>(packed.size()),
                raw_gb / (elapsed_ms(t0, t1) * 1e-3),
                raw_gb / (elapsed_ms(t1, t2) * 1e-3),
                exact_bp ? 1 : 0);

    // 3. Byte-plane split + XOR-delta + RLE (lossless).
    t0 = Clock::now();
    byteplane_encode(raw, f16_bytes, true, packed, scratch);
    t1 = Clock::now();
    ok = byteplane_decode(packed, f16_bytes, true, decoded.data(), scratch);
    t2 = Clock::now();
    const bool exact_xor = ok && (std::memcmp(decoded.data(), raw, f16_bytes) == 0);
    check(exact_xor, "byte-plane XOR-delta RLE lossless round-trip is bit-exact");
    std::printf("EVAL %-20s %-18s ratio=%.3fx enc_gbs=%.2f dec_gbs=%.2f exact=%d cos=1.000000 max_err=0.000e+00\n",
                label, "lossless_bpxor_rle",
                static_cast<double>(f16_bytes) / static_cast<double>(packed.size()),
                raw_gb / (elapsed_ms(t0, t1) * 1e-3),
                raw_gb / (elapsed_ms(t1, t2) * 1e-3),
                exact_xor ? 1 : 0);

    // Single-page (16-token) restore latency for byte-plane XOR-delta RLE.
    const size_t page_bytes = page_elems * sizeof(ggml_fp16_t);
    std::vector<uint8_t> page_packed, page_scratch, page_out(page_bytes);
    byteplane_encode(raw, page_bytes, true, page_packed, page_scratch);
    auto pt0 = Clock::now();
    bool pok = true;
    for (int it = 0; it < 256; ++it) {
        pok = pok && byteplane_decode(page_packed, page_bytes, true, page_out.data(), page_scratch);
    }
    auto pt1 = Clock::now();
    check(pok && std::memcmp(page_out.data(), raw, page_bytes) == 0,
          "single-page lossless restore matches bit-exact");
    std::printf("PAGE %-20s bpxor_rle page_bytes=%zu packed=%zu restore_us=%.2f\n",
                label, page_bytes, page_packed.size(), elapsed_ms(pt0, pt1) * 1000.0 / 256.0);

    // 4. Lossy GGML Q8_0 and Q4_0 block quantization (explicit opt-in baselines).
    std::vector<float> recon(n_elems);
    for (ggml_type qt : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        const ggml_type_traits * tr = ggml_get_type_traits(qt);
        check(tr != nullptr && tr->to_float != nullptr, "ggml type traits available");
        const size_t q_bytes = ggml_row_size(qt, static_cast<int64_t>(n_elems));
        std::vector<uint8_t> qbuf(q_bytes);
        t0 = Clock::now();
        const size_t wrote = ggml_quantize_chunk(
            qt, src_f32.data(), qbuf.data(), 0, 1, static_cast<int64_t>(n_elems), nullptr);
        t1 = Clock::now();
        tr->to_float(qbuf.data(), recon.data(), static_cast<int64_t>(n_elems));
        t2 = Clock::now();
        check(wrote == q_bytes, "ggml_quantize_chunk wrote exact expected bytes");
        const double cos_q = cosine_sim(src_f32.data(), recon.data(), n_elems);
        const double err_q = max_abs_err(src_f32.data(), recon.data(), n_elems);
        std::printf("EVAL %-20s %-18s ratio=%.3fx enc_gbs=%.2f dec_gbs=%.2f exact=0 cos=%.6f max_err=%.3e\n",
                    label, qt == GGML_TYPE_Q8_0 ? "lossy_q8_0" : "lossy_q4_0",
                    static_cast<double>(f16_bytes) / static_cast<double>(q_bytes),
                    raw_gb / (elapsed_ms(t0, t1) * 1e-3),
                    raw_gb / (elapsed_ms(t1, t2) * 1e-3),
                    cos_q, err_q);
        // Single-page Q8_0 / Q4_0 dequant latency.
        auto qt0 = Clock::now();
        for (int it = 0; it < 256; ++it) {
            tr->to_float(qbuf.data(), recon.data(), static_cast<int64_t>(page_elems));
        }
        auto qt1 = Clock::now();
        std::printf("PAGE %-20s %-10s page_bytes=%zu packed=%zu restore_us=%.2f\n",
                    label, qt == GGML_TYPE_Q8_0 ? "q8_0" : "q4_0",
                    page_bytes, ggml_row_size(qt, static_cast<int64_t>(page_elems)),
                    elapsed_ms(qt0, qt1) * 1000.0 / 256.0);
    }
}

int run_real_kv_eval(const char * model_path, int n_prompt, int n_threads) {
    using namespace zwaan::native;
    ensure_ggml_backends_loaded();
    WeightMaterializeOptions wopt{};
    wopt.use_mmap = true;
    wopt.n_gpu_layers = 0;
    std::unique_ptr<NativeWeightModel> wm;
    auto wr = NativeWeightModel::load(model_path, wopt, wm);
    if (!wr.ok || !wm) {
        std::fprintf(stderr, "REAL_KV load failed: %s\n", wr.error.c_str());
        return 2;
    }
    Qwen2ContextConfig cfg{};
    cfg.n_ctx = 64;
    cfg.n_threads = n_threads;
    cfg.n_threads_batch = n_threads;
    cfg.kv_type_k = GGML_TYPE_F16;
    cfg.kv_type_v = GGML_TYPE_F16;
    cfg.kv_offload = false;
    cfg.paged_kv = false;
    std::unique_ptr<Qwen2Runner> runner;
    auto cr = Qwen2Runner::create(*wm, cfg, runner);
    if (!cr.ok() || !runner) {
        std::fprintf(stderr, "REAL_KV create failed: %s\n", cr.error.c_str());
        return 3;
    }
    std::vector<int32_t> toks(static_cast<size_t>(n_prompt));
    for (int i = 0; i < n_prompt; ++i) {
        toks[static_cast<size_t>(i)] = static_cast<int32_t>(10 + (i * 17) % 1000);
    }
    auto er = runner->eval_tokens(toks.data(), toks.size(), 0, true);
    if (!er.ok()) {
        std::fprintf(stderr, "REAL_KV eval failed: %s\n", er.error.c_str());
        return 4;
    }
    const auto & kv = runner->kv_cache();
    const int64_t n_layers = wm->arch().n_layers;
    std::vector<uint8_t> raw_all, tmp;
    size_t zero_elems = 0;
    size_t total_elems = 0;
    double max_write_amp = 0.0;
    std::vector<uint8_t> packed, scratch;
    for (int32_t il = 0; il < static_cast<int32_t>(n_layers); ++il) {
        if (kv.copy_layer_k_to_host(il, n_prompt, tmp) && !tmp.empty()) {
            rle_encode(tmp.data(), tmp.size(), packed);
            max_write_amp = std::max(max_write_amp, static_cast<double>(packed.size()) / static_cast<double>(tmp.size()));
            raw_all.insert(raw_all.end(), tmp.begin(), tmp.end());
        }
        if (kv.copy_layer_v_to_host(il, n_prompt, tmp) && !tmp.empty()) {
            rle_encode(tmp.data(), tmp.size(), packed);
            max_write_amp = std::max(max_write_amp, static_cast<double>(packed.size()) / static_cast<double>(tmp.size()));
            raw_all.insert(raw_all.end(), tmp.begin(), tmp.end());
        }
    }
    total_elems = raw_all.size() / sizeof(ggml_fp16_t);
    if (total_elems == 0 || (total_elems % 32u) != 0u) {
        std::fprintf(stderr, "REAL_KV invalid dumped element count: %zu\n", total_elems);
        return 5;
    }
    const auto * f16p = reinterpret_cast<const ggml_fp16_t *>(raw_all.data());
    std::vector<float> src_f32(total_elems);
    ggml_fp16_to_fp32_row(f16p, src_f32.data(), static_cast<int64_t>(total_elems));
    for (float v : src_f32) {
        if (v == 0.0f) { ++zero_elems; }
    }
    std::printf("REAL_KV_META layers=%lld prompt_toks=%d bytes=%zu elems=%zu exact_zero_pct=%.3f rle_max_write_amp=%.4f\n",
                static_cast<long long>(n_layers), n_prompt, raw_all.size(), total_elems,
                100.0 * static_cast<double>(zero_elems) / static_cast<double>(total_elems),
                max_write_amp);
    std::vector<uint8_t> decoded(raw_all.size());
    const double raw_gb = static_cast<double>(raw_all.size()) / 1e9;
    auto report_ll = [&](const char * name, bool bp, bool xor_d) {
        auto t0 = Clock::now();
        if (bp) { byteplane_encode(raw_all.data(), raw_all.size(), xor_d, packed, scratch); }
        else { rle_encode(raw_all.data(), raw_all.size(), packed); }
        auto t1 = Clock::now();
        bool ok = bp ? byteplane_decode(packed, raw_all.size(), xor_d, decoded.data(), scratch)
                     : rle_decode(packed.data(), packed.size(), decoded.data(), raw_all.size());
        auto t2 = Clock::now();
        const bool exact = ok && (std::memcmp(decoded.data(), raw_all.data(), raw_all.size()) == 0);
        check(exact, "real KV lossless round-trip is bit-exact");
        std::printf("REAL_EVAL %-18s ratio=%.3fx write_amp=%.4f enc_gbs=%.2f dec_gbs=%.2f exact=%d\n",
                    name,
                    static_cast<double>(raw_all.size()) / static_cast<double>(packed.size()),
                    static_cast<double>(packed.size()) / static_cast<double>(raw_all.size()),
                    raw_gb / std::max(1e-9, elapsed_ms(t0, t1) * 1e-3),
                    raw_gb / std::max(1e-9, elapsed_ms(t1, t2) * 1e-3),
                    exact ? 1 : 0);
    };
    report_ll("lossless_rle", false, false);
    report_ll("lossless_bp_rle", true, false);
    report_ll("lossless_bpxor_rle", true, true);
    std::vector<float> recon(total_elems);
    for (ggml_type qt : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        const ggml_type_traits * tr = ggml_get_type_traits(qt);
        const size_t q_bytes = ggml_row_size(qt, static_cast<int64_t>(total_elems));
        std::vector<uint8_t> qbuf(q_bytes);
        auto t0 = Clock::now();
        const size_t wrote = ggml_quantize_chunk(
            qt, src_f32.data(), qbuf.data(), 0, 1, static_cast<int64_t>(total_elems), nullptr);
        auto t1 = Clock::now();
        tr->to_float(qbuf.data(), recon.data(), static_cast<int64_t>(total_elems));
        auto t2 = Clock::now();
        check(wrote == q_bytes, "real KV lossy quant wrote exact bytes");
        std::printf("REAL_EVAL %-18s ratio=%.3fx write_amp=%.4f enc_gbs=%.2f dec_gbs=%.2f cos=%.6f max_err=%.3e\n",
                    qt == GGML_TYPE_Q8_0 ? "lossy_q8_0" : "lossy_q4_0",
                    static_cast<double>(raw_all.size()) / static_cast<double>(q_bytes),
                    static_cast<double>(q_bytes) / static_cast<double>(raw_all.size()),
                    raw_gb / std::max(1e-9, elapsed_ms(t0, t1) * 1e-3),
                    raw_gb / std::max(1e-9, elapsed_ms(t1, t2) * 1e-3),
                    cosine_sim(src_f32.data(), recon.data(), total_elems),
                    max_abs_err(src_f32.data(), recon.data(), total_elems));
    }
    return g_fail == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--real-kv") == 0) {
        const int n_prompt = (argc >= 4) ? std::max(16, std::atoi(argv[3])) : 16;
        const int n_threads = (argc >= 5) ? std::max(1, std::atoi(argv[4])) : 2;
        const int rc = run_real_kv_eval(argv[2], n_prompt, n_threads);
        std::printf("test_zwaan_kv_codec_eval --real-kv: pass=%d fail=%d\n", g_pass, g_fail);
        return rc;
    }
    // 16 MiB F16 slab = 8,388,608 elements; 16-token KV page (4 heads * 128 dim * 16 tok = 8192 elems).
    constexpr size_t kElems = 8u * 1024u * 1024u;
    constexpr size_t kPageElems = 16u * 4u * 128u;
    std::mt19937 rng(0xC0DEC32u);

    // Case A: Smooth correlated attention activations (small Gaussian + sinusoidal channel drift).
    std::vector<float> smooth(kElems);
    std::normal_distribution<float> nd_small(0.0f, 0.25f);
    for (size_t i = 0; i < kElems; ++i) {
        const float ch = 0.4f * std::sin(static_cast<float>(i % 128u) * 0.1f);
        smooth[i] = ch + 0.05f * nd_small(rng);
    }
    // Case B: Sparse outlier/masked activations (60% zeros + occasional large outliers).
    std::vector<float> sparse(kElems, 0.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::normal_distribution<float> nd_out(0.0f, 3.0f);
    for (size_t i = 0; i < kElems; ++i) {
        const float u = ud(rng);
        if (u > 0.60f) { sparse[i] = nd_small(rng); }
        if (u > 0.99f) { sparse[i] = nd_out(rng); }
    }
    // Case C: High-entropy Gaussian negative control (worst case for lossless codecs).
    std::vector<float> gauss(kElems);
    std::normal_distribution<float> nd_unit(0.0f, 1.0f);
    for (size_t i = 0; i < kElems; ++i) {
        gauss[i] = nd_unit(rng);
    }

    run_slab_eval("f16_smooth_16m", smooth, kPageElems);
    run_slab_eval("f16_sparse_16m", sparse, kPageElems);
    run_slab_eval("f16_gauss_16m",  gauss,  kPageElems);

    std::printf("test_zwaan_kv_codec_eval: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
