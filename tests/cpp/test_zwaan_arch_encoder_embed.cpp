// Zwaan Z10F Bidirectional Encoder, Pooling & BitNet TQ1_0/TQ2_0 Test Suite.
//
// Proves true bidirectional attention (changing the last token alters the first token's
// hidden state and pooled embedding), exercises BERT / Nomic-BERT / Jina-BERT-v2 (ALiBi) /
// ModernBERT (SWA + GeGLU-ERF) / GritLM (bidirectional override), and empirically tests
// BitNet sub_norm graphs with real GGML_TYPE_TQ1_0 & GGML_TYPE_TQ2_0 quantized weights on CPU.

#include "zwaan_backend_loader.h"
#include "zwaan_ssm_ops.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

bool all_finite_nonzero(const std::vector<float> & v) {
    if (v.empty()) { return false; }
    double sum = 0.0;
    for (float x : v) {
        if (!std::isfinite(x)) { return false; }
        sum += std::abs(static_cast<double>(x));
    }
    return sum > 1e-6;
}

float l2_norm(const std::vector<float> & v) {
    double sq = 0.0;
    for (float x : v) { sq += static_cast<double>(x) * static_cast<double>(x); }
    return static_cast<float>(std::sqrt(sq));
}

struct DetRng {
    uint64_t s = 0x517CC1B727220A95ULL;
    float next(float scale = 0.2f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

ggml_backend_t cpu_be() {
    static ggml_backend_t be = []() {
        ensure_ggml_backends_loaded();
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        return dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    }();
    return be;
}

struct WeightBag {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    DetRng rng;
    struct Item { ggml_tensor * t; float fixed; ggml_type qtype; };
    std::vector<Item> pending;

    WeightBag() { ggml_init_params gp{64ULL << 20, nullptr, true}; ctx = ggml_init(gp); }
    ~WeightBag() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); }

    ggml_tensor * add1d(int64_t n0, float fixed = NAN) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        pending.push_back({t, fixed, GGML_TYPE_F32});
        return t;
    }
    ggml_tensor * add2d(int64_t n0, int64_t n1, ggml_type qtype = GGML_TYPE_F32) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, qtype, n0, n1);
        pending.push_back({t, NAN, qtype});
        return t;
    }
    void finalize() {
        buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_be());
        for (const auto & p : pending) {
            const size_t ne = static_cast<size_t>(ggml_nelements(p.t));
            std::vector<float> f32(ne);
            for (size_t i = 0; i < ne; ++i) {
                f32[i] = std::isnan(p.fixed) ? rng.next(p.qtype == GGML_TYPE_F32 ? 0.2f : 0.6f) : p.fixed;
            }
            if (p.qtype == GGML_TYPE_F32) {
                ggml_backend_tensor_set(p.t, f32.data(), 0, ne * sizeof(float));
            } else {
                const ggml_type_traits * tr = ggml_get_type_traits(p.qtype);
                std::vector<uint8_t> qbuf(ggml_nbytes(p.t));
                const int64_t row_e = p.t->ne[0];
                const int64_t rows  = p.t->ne[1];
                const size_t row_b  = ggml_row_size(p.qtype, row_e);
                for (int64_t r = 0; r < rows; ++r) {
                    tr->from_float_ref(f32.data() + static_cast<size_t>(r * row_e),
                                       qbuf.data() + static_cast<size_t>(r) * row_b, row_e);
                }
                ggml_backend_tensor_set(p.t, qbuf.data(), 0, qbuf.size());
            }
        }
    }
};

void test_encoder(const std::string & label, encoder::EncoderConfig c, bool use_fused_qkv, bool fused_gu) {
    WeightBag bag;
    encoder::EncoderModelWeights w;
    w.tok_embd = bag.add2d(c.n_embd, c.n_vocab);
    if (c.use_pos_embd) { w.pos_embd = bag.add2d(c.n_embd, c.n_ctx_train); }
    if (c.use_type_embd) { w.type_embd = bag.add2d(c.n_embd, 2); }
    w.tok_norm = bag.add1d(c.n_embd, 1.0f);
    if (c.norm_has_bias) { w.tok_norm_b = bag.add1d(c.n_embd, 0.0f); }
    if (c.pre_norm) { w.output_norm = bag.add1d(c.n_embd, 1.0f); }
    if (c.n_embd_out != c.n_embd) { w.dense_2 = bag.add2d(c.n_embd, c.n_embd_out); }
    w.layers.resize(static_cast<size_t>(c.n_layers));
    for (int64_t il = 0; il < c.n_layers; ++il) {
        auto & lw = w.layers[static_cast<size_t>(il)];
        if (c.pre_norm) {
            lw.attn_norm = bag.add1d(c.n_embd, 1.0f);
            if (c.norm_has_bias) { lw.attn_norm_b = bag.add1d(c.n_embd, 0.0f); }
            lw.ffn_norm = bag.add1d(c.n_embd, 1.0f);
            if (c.norm_has_bias) { lw.ffn_norm_b = bag.add1d(c.n_embd, 0.0f); }
        } else {
            lw.attn_out_norm = bag.add1d(c.n_embd, 1.0f);
            lw.attn_out_norm_b = bag.add1d(c.n_embd, 0.0f);
            lw.layer_out_norm = bag.add1d(c.n_embd, 1.0f);
            lw.layer_out_norm_b = bag.add1d(c.n_embd, 0.0f);
        }
        if (use_fused_qkv) {
            lw.wqkv = bag.add2d(c.n_embd, c.n_embd + 2 * c.n_head_kv * c.head_dim);
        } else {
            lw.wq = bag.add2d(c.n_embd, c.n_head * c.head_dim);
            lw.wk = bag.add2d(c.n_embd, c.n_head_kv * c.head_dim);
            lw.wv = bag.add2d(c.n_embd, c.n_head_kv * c.head_dim);
        }
        lw.wo = bag.add2d(c.n_head * c.head_dim, c.n_embd);
        if (fused_gu) {
            lw.ffn_up = bag.add2d(c.n_embd, 2 * c.n_ff);
        } else if (c.ffn_gated) {
            lw.ffn_gate = bag.add2d(c.n_embd, c.n_ff);
            lw.ffn_up = bag.add2d(c.n_embd, c.n_ff);
        } else {
            lw.ffn_up = bag.add2d(c.n_embd, c.n_ff);
        }
        lw.ffn_down = bag.add2d(c.n_ff, c.n_embd);
    }
    bag.finalize();

    auto run_seq = [&](const std::vector<int32_t> & toks, bool force_causal) {
        const int32_t nt = static_cast<int32_t>(toks.size());
        ggml_init_params gp{16ULL << 20, nullptr, true};
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);
        encoder::EncoderGraphInputs inp;
        const bool ok = encoder::build_bidirectional_encoder_graph(gctx, gf, c, w, nt, inp);
        if (!ok) { ggml_free(gctx); return std::vector<float>{}; }
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_be()));
        ggml_gallocr_alloc_graph(alloc, gf);
        ggml_backend_tensor_set(inp.inp_tokens, toks.data(), 0, toks.size() * sizeof(int32_t));
        if (inp.inp_pos) {
            std::vector<int32_t> pos(static_cast<size_t>(nt));
            for (int32_t i = 0; i < nt; ++i) { pos[static_cast<size_t>(i)] = i; }
            ggml_backend_tensor_set(inp.inp_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
        }
        const int32_t mh = c.use_alibi ? static_cast<int32_t>(c.n_head) : 1;
        std::vector<float> mask(static_cast<size_t>(mh) * static_cast<size_t>(nt) * static_cast<size_t>(nt));
        encoder::fill_bidirectional_mask(mask.data(), nt, static_cast<int32_t>(c.n_head), force_causal, 0, c.use_alibi, c.alibi_max_bias);
        ggml_backend_tensor_set(inp.inp_mask, mask.data(), 0, mask.size() * sizeof(float));
        if (inp.inp_mask_swa) {
            std::vector<float> sm(static_cast<size_t>(nt) * static_cast<size_t>(nt));
            encoder::fill_bidirectional_mask(sm.data(), nt, static_cast<int32_t>(c.n_head), force_causal,
                                             static_cast<int32_t>(c.sliding_window), false, 0.0f);
            ggml_backend_tensor_set(inp.inp_mask_swa, sm.data(), 0, sm.size() * sizeof(float));
        }
        ggml_backend_graph_compute(cpu_be(), gf);
        std::vector<float> emb(static_cast<size_t>(c.n_embd_out) * static_cast<size_t>(nt));
        ggml_backend_tensor_get(inp.embeddings, emb.data(), 0, emb.size() * sizeof(float));
        ggml_gallocr_free(alloc); ggml_free(gctx);
        return emb;
    };

    const auto emb_a = run_seq({1, 2, 3, 4}, false);
    const auto emb_b = run_seq({1, 2, 3, 9}, false); // flip ONLY last token
    check(all_finite_nonzero(emb_a) && all_finite_nonzero(emb_b), label + " finite non-zero embeddings");

    // True bidirectionality proof: changing token 3 MUST change token 0's hidden state!
    float tok0_diff = 0.0f;
    for (int64_t d = 0; d < c.n_embd_out; ++d) {
        tok0_diff = std::max(tok0_diff, std::abs(emb_a[static_cast<size_t>(d)] - emb_b[static_cast<size_t>(d)]));
    }
    check(tok0_diff > 1e-4f, label + " bidirectional attention propagates last->first token diff=" + std::to_string(tok0_diff));

    // Causal control: with causal mask, flipping last token leaves token 0 unchanged.
    const auto c_a = run_seq({1, 2, 3, 4}, true);
    const auto c_b = run_seq({1, 2, 3, 9}, true);
    float causal_tok0_diff = 0.0f;
    for (int64_t d = 0; d < c.n_embd_out; ++d) {
        causal_tok0_diff = std::max(causal_tok0_diff, std::abs(c_a[static_cast<size_t>(d)] - c_b[static_cast<size_t>(d)]));
    }
    check(causal_tok0_diff < 1e-5f, label + " causal control leaves token 0 invariant diff=" + std::to_string(causal_tok0_diff));

    auto pooled_mean = encoder::apply_pooling_and_norm(emb_a.data(), 4, static_cast<int32_t>(c.n_embd_out), encoder::PoolingKind::Mean, true);
    auto pooled_cls  = encoder::apply_pooling_and_norm(emb_a.data(), 4, static_cast<int32_t>(c.n_embd_out), encoder::PoolingKind::Cls,  true);
    auto pooled_last = encoder::apply_pooling_and_norm(emb_a.data(), 4, static_cast<int32_t>(c.n_embd_out), encoder::PoolingKind::Last, true);
    check(std::abs(l2_norm(pooled_mean) - 1.0f) < 1e-4f, label + " mean pooled L2 norm == 1");
    check(std::abs(l2_norm(pooled_cls)  - 1.0f) < 1e-4f, label + " cls pooled L2 norm == 1");
    check(std::abs(l2_norm(pooled_last) - 1.0f) < 1e-4f, label + " last pooled L2 norm == 1");
}

void test_bitnet_ternary(ggml_type qtype, bool use_relu_sqr, const std::string & label) {
    check(bitnet::ggml_supports_ternary_type(qtype, false), label + " supported on CPU");
    check(!bitnet::ggml_supports_ternary_type(qtype, true), label + " fails closed on GPU (no CUDA kernel in ggml 1579b02)");

    bitnet::BitNetConfig c;
    c.n_layers = 1; c.n_embd = 256; c.n_ff = 256; // block size of TQ1_0/TQ2_0 is 256
    c.n_head = 4; c.n_head_kv = 4; c.head_dim = 64; c.n_vocab = 32; c.rope_dim = 64;
    c.use_relu_sqr = use_relu_sqr;

    WeightBag bag;
    bitnet::BitNetModelWeights w;
    w.tok_embd = bag.add2d(c.n_embd, c.n_vocab, GGML_TYPE_F32);
    w.output_norm = bag.add1d(c.n_embd, 1.0f);
    w.layers.resize(1);
    auto & lw = w.layers[0];
    lw.attn_norm = bag.add1d(c.n_embd, 1.0f);
    lw.attn_sub_norm = bag.add1d(c.n_embd, 1.0f);
    lw.wq = bag.add2d(c.n_embd, c.n_embd, qtype);
    lw.wk = bag.add2d(c.n_embd, c.n_embd, qtype);
    lw.wv = bag.add2d(c.n_embd, c.n_embd, qtype);
    lw.wo = bag.add2d(c.n_embd, c.n_embd, qtype);
    lw.ffn_norm = bag.add1d(c.n_embd, 1.0f);
    lw.ffn_sub_norm = bag.add1d(c.n_ff, 1.0f);
    lw.ffn_gate = bag.add2d(c.n_embd, c.n_ff, qtype);
    lw.ffn_up = bag.add2d(c.n_embd, c.n_ff, qtype);
    lw.ffn_down = bag.add2d(c.n_ff, c.n_embd, qtype);
    bag.finalize();

    const std::vector<int32_t> toks = {1, 4, 7};
    const int32_t nt = static_cast<int32_t>(toks.size());
    ggml_init_params gp{16ULL << 20, nullptr, true};
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 1024, false);
    bitnet::BitNetGraphInputs inp;
    check(bitnet::build_bitnet_model_graph(gctx, gf, c, w, nt, inp), label + " build_bitnet_model_graph");
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_be()));
    check(ggml_gallocr_alloc_graph(alloc, gf), label + " alloc graph");
    ggml_backend_tensor_set(inp.inp_tokens, toks.data(), 0, toks.size() * sizeof(int32_t));
    std::vector<int32_t> pos = {0, 1, 2};
    ggml_backend_tensor_set(inp.inp_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
    std::vector<float> mask(static_cast<size_t>(nt) * static_cast<size_t>(nt), -INFINITY);
    for (int32_t q = 0; q < nt; ++q) for (int32_t k = 0; k <= q; ++k) mask[static_cast<size_t>(q * nt + k)] = 0.0f;
    ggml_backend_tensor_set(inp.inp_mask, mask.data(), 0, mask.size() * sizeof(float));
    ggml_backend_graph_compute(cpu_be(), gf);
    std::vector<float> logits(static_cast<size_t>(c.n_vocab) * static_cast<size_t>(nt));
    ggml_backend_tensor_get(inp.logits, logits.data(), 0, logits.size() * sizeof(float));
    ggml_gallocr_free(alloc); ggml_free(gctx);
    check(all_finite_nonzero(logits), label + " finite non-zero ternary logits");
}

} // namespace

int main() {
    // 1. BERT (learned pos_embd, type_embd, LayerNorm, post-norm, GELU)
    {
        encoder::EncoderConfig c;
        c.kind = ArchKind::Bert; c.n_layers = 2; c.n_embd = 32; c.n_ff = 64; c.n_head = 4; c.n_head_kv = 4; c.head_dim = 8;
        c.n_vocab = 24; c.n_ctx_train = 16; c.n_embd_out = 32; c.use_pos_embd = true; c.use_type_embd = true;
        test_encoder("bert", c, false, false);
    }
    // 2. Nomic-BERT (NeoX RoPE, SwiGLU, post-norm)
    {
        encoder::EncoderConfig c;
        c.kind = ArchKind::NomicBert; c.n_layers = 2; c.n_embd = 32; c.n_ff = 64; c.n_head = 4; c.n_head_kv = 4; c.head_dim = 8;
        c.n_vocab = 24; c.n_ctx_train = 16; c.n_embd_out = 32; c.use_rope = true; c.ffn_gated = true; c.ffn_act = FfnActivation::SwiGlu;
        test_encoder("nomic-bert", c, false, false);
    }
    // 3. Jina-BERT-v2 (ALiBi bidirectional max_bias=8.0, GeGLU fused up)
    {
        encoder::EncoderConfig c;
        c.kind = ArchKind::JinaBertV2; c.n_layers = 2; c.n_embd = 32; c.n_ff = 64; c.n_head = 4; c.n_head_kv = 4; c.head_dim = 8;
        c.n_vocab = 24; c.n_ctx_train = 16; c.n_embd_out = 32; c.use_alibi = true; c.alibi_max_bias = 8.0f; c.ffn_gated = true; c.ffn_act = FfnActivation::GeGlu;
        test_encoder("jina-bert-v2", c, false, true);
    }
    // 4. ModernBERT (pre-norm no-bias LayerNorm, fused QKV, GeGLU-ERF, symmetric SWA on odd layers)
    {
        encoder::EncoderConfig c;
        c.kind = ArchKind::ModernBert; c.n_layers = 2; c.n_embd = 32; c.n_ff = 64; c.n_head = 4; c.n_head_kv = 4; c.head_dim = 8;
        c.n_vocab = 24; c.n_ctx_train = 16; c.n_embd_out = 32; c.use_rope = true; c.pre_norm = true; c.norm_has_bias = false;
        c.ffn_gated = true; c.ffn_act = FfnActivation::GeGluErf; c.sliding_window = 2; c.is_swa_layer = {0, 1};
        test_encoder("modern-bert", c, true, true);
    }
    // 5. GritLM (RMSNorm pre-norm decoder trunk run bidirectionally)
    {
        encoder::EncoderConfig c;
        c.kind = ArchKind::GritLm; c.n_layers = 2; c.n_embd = 32; c.n_ff = 64; c.n_head = 4; c.n_head_kv = 2; c.head_dim = 8;
        c.n_vocab = 24; c.n_ctx_train = 16; c.n_embd_out = 16; c.use_rope = true; c.pre_norm = true; c.norm_has_bias = false;
        c.norm_kind = NormKind::RmsNorm; c.ffn_gated = true; c.ffn_act = FfnActivation::SwiGlu;
        test_encoder("gritlm", c, false, false);
    }
    // 6. BitNet empirically executing real GGML_TYPE_TQ1_0 & GGML_TYPE_TQ2_0 quantized weights on CPU
    test_bitnet_ternary(GGML_TYPE_TQ1_0, false, "bitnet_tq1_0_silu");
    test_bitnet_ternary(GGML_TYPE_TQ2_0, true,  "bitnet_tq2_0_relu2");

    std::printf("[z10f_encoder_bitnet] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
