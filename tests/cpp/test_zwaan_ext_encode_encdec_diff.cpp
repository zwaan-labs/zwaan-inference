// Zwaan Z10F Wave 2.1 E2E Test Suite:
//   - D-ABI-1: ALL 13 bidirectional encoders (`zwaan_encode.h`)
//   - D-ABI-3: `t5` encoder-decoder with immutable cross-KV slab & self-KV rollback (`zwaan_encdec.h`)
//   - D-SUB-4f: ALL 4 masked diffusion LLMs (`dream`, `llada`, `llada-moe`, `rnd1`, `zwaan_diffusion.h`)
//   - Native `plamo2` / `plamo3` tokenizer (`ZwaanTokenizer::load` + encode/decode roundtrip)

#include "zwaan_diffusion.h"
#include "zwaan_encdec.h"
#include "zwaan_encode.h"
#include "zwaan_tokenizer.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

bool finite_nz(const float * p, size_t n) {
    if (!p || n == 0) { return false; }
    bool nz = false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
        if (std::fabs(p[i]) > 1e-7f) { nz = true; }
    }
    return nz;
}

float l2_norm(const float * p, int32_t n) {
    double sq = 0.0;
    for (int32_t i = 0; i < n; ++i) { sq += static_cast<double>(p[i]) * p[i]; }
    return static_cast<float>(std::sqrt(sq));
}

struct DetRng {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    float next(float scale = 0.15f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<float>(((static_cast<double>(s & 0xFFFFFFULL) / 16777215.0) * 2.0 - 1.0) * scale);
    }
};

struct GgufB {
    gguf_context * g = nullptr;
    ggml_context * c = nullptr;
    DetRng rng;
    GgufB() { g = gguf_init_empty(); c = ggml_init({32ULL << 20, nullptr, false}); }
    ~GgufB() { if (c) { ggml_free(c); } if (g) { gguf_free(g); } }
    void fill(ggml_tensor * t, float val, bool cst) {
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { p[i] = cst ? val : rng.next(0.15f); }
    }
    void add1(const std::string & nm, int64_t n0, float val = 0.0f, bool cst = false) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_F32, n0);
        ggml_set_name(t, nm.c_str()); fill(t, val, cst); gguf_add_tensor(g, t);
    }
    void add2(const std::string & nm, int64_t n0, int64_t n1, float val = 0.0f, bool cst = false) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, nm.c_str()); fill(t, val, cst); gguf_add_tensor(g, t);
    }
    void add3(const std::string & nm, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, nm.c_str()); fill(t, 0.0f, false); gguf_add_tensor(g, t);
    }
    void set_arr_u32(const std::string & k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(g, k.c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void set_meta(const std::string & p, int64_t nl, int64_t ne, int64_t nf, int64_t nh, int64_t hkv, int64_t hd, int64_t nv) {
        gguf_set_val_str(g, "general.architecture", p.c_str());
        gguf_set_val_u32(g, (p + ".block_count").c_str(), static_cast<uint32_t>(nl));
        gguf_set_val_u32(g, (p + ".embedding_length").c_str(), static_cast<uint32_t>(ne));
        gguf_set_val_u32(g, (p + ".feed_forward_length").c_str(), static_cast<uint32_t>(nf));
        gguf_set_val_u32(g, (p + ".context_length").c_str(), 64);
        gguf_set_val_u32(g, (p + ".vocab_size").c_str(), static_cast<uint32_t>(nv));
        gguf_set_val_u32(g, (p + ".attention.head_count").c_str(), static_cast<uint32_t>(nh));
        gguf_set_val_u32(g, (p + ".attention.head_count_kv").c_str(), static_cast<uint32_t>(hkv));
        gguf_set_val_u32(g, (p + ".attention.key_length").c_str(), static_cast<uint32_t>(hd));
        gguf_set_val_f32(g, (p + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
        gguf_set_val_f32(g, (p + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    }
    void write(const std::string & path) { gguf_write_to_file(g, path.c_str(), false); }
};

void write_encoder_gguf(const std::string & path, const std::string & arch) {
    GgufB b;
    const int64_t nl = 2, ne = 32, nf = 64, nh = 4, hkv = 2, hd = 8, nv = 32;
    const bool is_t5 = (arch == "t5encoder");
    const bool is_bert = (arch == "bert");
    const bool is_nomic = (arch == "nomic-bert");
    const bool is_nomic_moe = (arch == "nomic-bert-moe");
    const bool is_jina2 = (arch == "jina-bert-v2");
    const bool is_jina3 = (arch == "jina-bert-v3");
    const bool is_modern = (arch == "modern-bert");
    const bool is_neo = (arch == "neo-bert");
    const bool is_g1 = (arch == "gemma-embedding");
    const bool is_g2 = (arch == "gemma-embedding2");
    const bool is_rms_enc = (arch == "gritlm" || arch == "eurobert" || arch == "llama-embed");
    const int64_t e_hkv = (is_bert || is_nomic || is_nomic_moe || is_jina2 || is_jina3 || is_t5) ? nh : hkv;
    const int64_t out_dim = is_g2 ? 16 : ne;

    b.set_meta(arch, nl, ne, nf, nh, e_hkv, hd, nv);
    gguf_set_val_u32(b.g, (arch + ".pooling_type").c_str(), 1);
    if (is_t5) { gguf_set_val_u32(b.g, (arch + ".attention.relative_buckets_count").c_str(), 16); }
    if (is_modern || is_g1 || is_g2) {
        gguf_set_val_u32(b.g, (arch + ".attention.sliding_window").c_str(), 4);
        b.set_arr_u32(arch + ".attention.sliding_window_pattern", {1, 0});
    }
    if (is_g2) {
        gguf_set_val_u32(b.g, (arch + ".embedding_length_per_layer").c_str(), 8);
        gguf_set_val_u32(b.g, (arch + ".embedding_length_out").c_str(), static_cast<uint32_t>(out_dim));
    }
    if (is_nomic_moe) {
        gguf_set_val_u32(b.g, (arch + ".moe_every_n_layers").c_str(), 2);
        gguf_set_val_u32(b.g, (arch + ".expert_count").c_str(), 4);
        gguf_set_val_u32(b.g, (arch + ".expert_used_count").c_str(), 2);
    }

    b.add2("token_embd.weight", ne, nv);
    if (is_bert) {
        b.add2("position_embd.weight", ne, 64);
        b.add2("token_types.weight", ne, 2);
        b.add1("token_embd_norm.weight", ne, 1.0f, true);
        b.add1("token_embd_norm.bias", ne, 0.0f, true);
        b.add2("cls_out.weight", ne, 1);
        b.add1("cls_out.bias", 1, 0.1f, true);
    } else if (is_nomic || is_nomic_moe || is_jina2 || is_jina3) {
        b.add2("token_types.weight", ne, 2);
        b.add1("token_embd_norm.weight", ne, 1.0f, true);
        b.add1("token_embd_norm.bias", ne, 0.0f, true);
    } else if (is_modern) {
        b.add1("token_embd_norm.weight", ne, 1.0f, true);
    } else if (is_t5 || is_neo) {
        b.add1("enc.output_norm.weight", ne, 1.0f, true);
    } else {
        b.add1("output_norm.weight", ne, 1.0f, true);
    }
    if (is_g2) {
        b.add2("per_layer_model_proj.weight", ne, 8 * nl);
        b.add1("per_layer_proj_norm.weight", 8, 1.0f, true);
        b.add2("output.weight", ne, out_dim);
    }
    if (is_g1) {
        b.add2("dense_2.weight", ne, ne);
        b.add2("dense_3.weight", ne, ne);
    }

    for (int64_t il = 0; il < nl; ++il) {
        const std::string bp = "blk." + std::to_string(il) + ".";
        const std::string ep = is_t5 ? ("enc." + bp) : bp;
        if (is_t5) {
            b.add1(ep + "attn_norm.weight", ne, 1.0f, true);
            if (il == 0) { b.add2(ep + "attn_rel_b.weight", nh, 16); }
            b.add2(ep + "attn_q.weight", ne, nh * hd);
            b.add2(ep + "attn_k.weight", ne, e_hkv * hd);
            b.add2(ep + "attn_v.weight", ne, e_hkv * hd);
            b.add2(ep + "attn_o.weight", nh * hd, ne);
            b.add1(ep + "ffn_norm.weight", ne, 1.0f, true);
            b.add2(ep + "ffn_gate.weight", ne, nf);
            b.add2(ep + "ffn_up.weight", ne, nf);
            b.add2(ep + "ffn_down.weight", nf, ne);
        } else if (is_neo) {
            b.add1(ep + "attn_norm.weight", ne, 1.0f, true);
            b.add2(ep + "attn_qkv.weight", ne, (nh + 2 * e_hkv) * hd);
            b.add2(ep + "attn_output.weight", nh * hd, ne);
            b.add1(ep + "ffn_norm.weight", ne, 1.0f, true);
            b.add2(ep + "ffn_up.weight", ne, 2 * nf);
            b.add2(ep + "ffn_down.weight", nf, ne);
        } else if (is_modern) {
            if (il > 0) { b.add1(ep + "attn_norm.weight", ne, 1.0f, true); }
            b.add2(ep + "attn_qkv.weight", ne, (nh + 2 * e_hkv) * hd);
            b.add2(ep + "attn_output.weight", nh * hd, ne);
            b.add1(ep + "ffn_norm.weight", ne, 1.0f, true);
            b.add2(ep + "ffn_up.weight", ne, 2 * nf);
            b.add2(ep + "ffn_down.weight", nf, ne);
        } else {
            if (is_rms_enc || is_g1 || is_g2) { b.add1(ep + "attn_norm.weight", ne, 1.0f, true); }
            b.add2(ep + "attn_q.weight", ne, nh * hd);
            b.add2(ep + "attn_k.weight", ne, e_hkv * hd);
            b.add2(ep + "attn_v.weight", ne, e_hkv * hd);
            b.add2(ep + "attn_output.weight", nh * hd, ne);
            if (is_g1 || is_g2) {
                b.add1(ep + "attn_q_norm.weight", hd, 1.0f, true);
                b.add1(ep + "attn_k_norm.weight", hd, 1.0f, true);
                b.add1(ep + "post_attention_norm.weight", ne, 1.0f, true);
                b.add1(ep + "post_ffw_norm.weight", ne, 1.0f, true);
            }
            if (is_bert || is_nomic || is_nomic_moe || is_jina2 || is_jina3) {
                b.add1(ep + "attn_output_norm.weight", ne, 1.0f, true);
                b.add1(ep + "attn_output_norm.bias", ne, 0.0f, true);
                b.add1(ep + "layer_output_norm.weight", ne, 1.0f, true);
                b.add1(ep + "layer_output_norm.bias", ne, 0.0f, true);
            } else {
                b.add1(ep + "ffn_norm.weight", ne, 1.0f, true);
            }
            if (is_nomic_moe && (il % 2) == 1) {
                b.add2(ep + "ffn_gate_inp.weight", ne, 4);
                b.add3(ep + "ffn_up_exps.weight", ne, nf, 4);
                b.add3(ep + "ffn_down_exps.weight", nf, ne, 4);
            } else if (is_nomic || is_rms_enc || is_g1 || is_g2) {
                b.add2(ep + "ffn_gate.weight", ne, nf);
                b.add2(ep + "ffn_up.weight", ne, nf);
                b.add2(ep + "ffn_down.weight", nf, ne);
            } else {
                b.add2(ep + "ffn_up.weight", ne, nf);
                b.add2(ep + "ffn_down.weight", nf, ne);
            }
            if (is_g2) {
                b.add2(bp + "inp_gate.weight", ne, 8);
                b.add2(bp + "proj.weight", 8, ne);
                b.add1(bp + "post_norm.weight", ne, 1.0f, true);
                b.add1(bp + "out_scale.weight", 1, 1.0f, true);
            }
        }
    }
    b.write(path);
}

void write_lora_gguf(const std::string & path) {
    GgufB b;
    gguf_set_val_str(b.g, "general.type", "adapter");
    b.add2("blk.0.attn_q.weight.lora_a", 32, 4);
    b.add2("blk.0.attn_q.weight.lora_b", 4, 32);
    b.write(path);
}

void write_t5_gguf(const std::string & path, bool canonical_o = true) {
    GgufB b;
    const int64_t ne = 32, nf = 64, nh = 4, hd = 8, nv = 24, nb = 16;
    const std::string o_suf = canonical_o ? "attn_o.weight" : "attn_output.weight";
    const std::string co_suf = canonical_o ? "cross_attn_o.weight" : "cross_attn_output.weight";
    b.set_meta("t5", 2, ne, nf, nh, nh, hd, nv);
    gguf_set_val_u32(b.g, "t5.decoder_block_count", 2);
    gguf_set_val_u32(b.g, "t5.attention.relative_buckets_count", nb);
    gguf_set_val_u32(b.g, "t5.decoder_start_token_id", 0);
    b.add2("token_embd.weight", ne, nv);
    b.add1("enc.output_norm.weight", ne, 1.0f, true);
    b.add1("dec.output_norm.weight", ne, 1.0f, true);
    b.add2("output.weight", ne, nv);
    for (int64_t il = 0; il < 2; ++il) {
        const std::string ep = "enc.blk." + std::to_string(il) + ".";
        b.add1(ep + "attn_norm.weight", ne, 1.0f, true);
        if (il == 0) { b.add2(ep + "attn_rel_b.weight", nh, nb); }
        b.add2(ep + "attn_q.weight", ne, nh * hd); b.add2(ep + "attn_k.weight", ne, nh * hd);
        b.add2(ep + "attn_v.weight", ne, nh * hd); b.add2(ep + o_suf, nh * hd, ne);
        b.add1(ep + "ffn_norm.weight", ne, 1.0f, true);
        b.add2(ep + "ffn_gate.weight", ne, nf); b.add2(ep + "ffn_up.weight", ne, nf); b.add2(ep + "ffn_down.weight", nf, ne);

        const std::string dp = "dec.blk." + std::to_string(il) + ".";
        b.add1(dp + "attn_norm.weight", ne, 1.0f, true);
        if (il == 0) { b.add2(dp + "attn_rel_b.weight", nh, nb); }
        b.add2(dp + "attn_q.weight", ne, nh * hd); b.add2(dp + "attn_k.weight", ne, nh * hd);
        b.add2(dp + "attn_v.weight", ne, nh * hd); b.add2(dp + o_suf, nh * hd, ne);
        b.add1(dp + "cross_attn_norm.weight", ne, 1.0f, true);
        b.add2(dp + "cross_attn_q.weight", ne, nh * hd); b.add2(dp + "cross_attn_k.weight", ne, nh * hd);
        b.add2(dp + "cross_attn_v.weight", ne, nh * hd); b.add2(dp + co_suf, nh * hd, ne);
        b.add1(dp + "ffn_norm.weight", ne, 1.0f, true);
        b.add2(dp + "ffn_gate.weight", ne, nf); b.add2(dp + "ffn_up.weight", ne, nf); b.add2(dp + "ffn_down.weight", nf, ne);
    }
    b.write(path);
}

void test_modernbert_bert_alias_and_array_kv(const std::string & dir) {
    const std::string p = dir + "/enc_modernbert_bert_alias.gguf";
    GgufB b;
    const int64_t nl = 3, ne = 32, nf = 64, nh = 4, hd = 8, nv = 32;
    gguf_set_val_str(b.g, "general.architecture", "bert");
    gguf_set_val_u32(b.g, "bert.block_count", static_cast<uint32_t>(nl));
    gguf_set_val_u32(b.g, "bert.embedding_length", static_cast<uint32_t>(ne));
    b.set_arr_u32("bert.feed_forward_length", {64u, 64u, 64u});
    gguf_set_val_u32(b.g, "bert.context_length", 64);
    gguf_set_val_u32(b.g, "bert.attention.head_count", static_cast<uint32_t>(nh));
    gguf_set_val_f32(b.g, "bert.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32(b.g, "modern-bert.attention.sliding_window", 4);
    gguf_set_val_u32(b.g, "modern-bert.pooling_type", 1);
    b.add2("token_embd.weight", ne, nv);
    b.add1("token_embd_norm.weight", ne, 1.0f, true);
    b.add1("output_norm.weight", ne, 1.0f, true);
    for (int64_t il = 0; il < nl; ++il) {
        const std::string bp = "blk." + std::to_string(il) + ".";
        if (il > 0) { b.add1(bp + "attn_norm.weight", ne, 1.0f, true); }
        b.add2(bp + "attn_qkv.weight", ne, 3 * nh * hd);
        b.add2(bp + "attn_output.weight", nh * hd, ne);
        b.add1(bp + "ffn_norm.weight", ne, 1.0f, true);
        b.add2(bp + "ffn_up.weight", ne, 2 * nf);
        b.add2(bp + "ffn_down.weight", nf, ne);
    }
    b.write(p);

    zwaan_encode_params_t ep = zwaan_encode_default_params();
    zwaan_encode_context_t * ctx = nullptr;
    check(zwaan_encode_load(p.c_str(), &ep, &ctx) == ZWAAN_STATUS_OK && ctx != nullptr,
          std::string("modernbert-as-bert load: ") + (zwaan_encode_last_error_message() ? zwaan_encode_last_error_message() : "ok"));
    if (!ctx) { return; }
    zwaan_encode_info_t info{};
    info.struct_size = sizeof(info); info.abi_version = ZWAAN_ENCODE_ABI_VERSION;
    check(zwaan_encode_get_info(ctx, &info) == ZWAAN_STATUS_OK &&
          info.arch == ZWAAN_ENCODE_ARCH_MODERN_BERT && info.n_vocab == nv && info.n_embd_out == ne,
          "modernbert-as-bert promoted to MODERN_BERT with derived vocab/array ff");
    const zwaan_token_t toks[4] = {1, 4, 7, 2};
    zwaan_encode_input_t in{};
    in.struct_size = sizeof(in); in.abi_version = ZWAAN_ENCODE_ABI_VERSION;
    in.tokens = toks; in.n_tokens = 4; in.pooling_override = -1; in.l2_normalize = 1;
    zwaan_encode_view_t vw{};
    vw.struct_size = sizeof(vw); vw.abi_version = ZWAAN_ENCODE_ABI_VERSION;
    check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK && vw.n_rows == 1 && vw.n_cols == ne &&
          finite_nz(vw.data, static_cast<size_t>(ne)) && std::fabs(l2_norm(vw.data, ne) - 1.0f) < 1e-4f,
          "modernbert-as-bert run finite normalized");
    zwaan_encode_free(ctx);

    // Verify general.architecture="bert" with no-hyphen modernbert.* metadata keys promotes cleanly.
    const std::string pmb = dir + "/enc_modernbert_nohyphen.gguf";
    GgufB bm;
    gguf_set_val_str(bm.g, "general.architecture", "bert");
    gguf_set_val_u32(bm.g, "modernbert.block_count", static_cast<uint32_t>(nl));
    gguf_set_val_u32(bm.g, "modernbert.embedding_length", static_cast<uint32_t>(ne));
    gguf_set_val_u32(bm.g, "modernbert.feed_forward_length", static_cast<uint32_t>(nf));
    gguf_set_val_u32(bm.g, "modernbert.context_length", 64);
    gguf_set_val_u32(bm.g, "modernbert.attention.head_count", static_cast<uint32_t>(nh));
    gguf_set_val_f32(bm.g, "modernbert.attention.layer_norm_epsilon", 1e-5f);
    bm.add2("token_embd.weight", ne, nv);
    bm.add1("token_embd_norm.weight", ne, 1.0f, true);
    bm.add1("output_norm.weight", ne, 1.0f, true);
    for (int64_t il = 0; il < nl; ++il) {
        const std::string bp = "blk." + std::to_string(il) + ".";
        if (il > 0) { bm.add1(bp + "attn_norm.weight", ne, 1.0f, true); }
        bm.add2(bp + "attn_qkv.weight", ne, 3 * nh * hd);
        bm.add2(bp + "attn_output.weight", nh * hd, ne);
        bm.add1(bp + "ffn_norm.weight", ne, 1.0f, true);
        bm.add2(bp + "ffn_up.weight", ne, 2 * nf);
        bm.add2(bp + "ffn_down.weight", nf, ne);
    }
    bm.write(pmb);
    zwaan_encode_context_t * mctx = nullptr;
    check(zwaan_encode_load(pmb.c_str(), &ep, &mctx) == ZWAAN_STATUS_OK && mctx != nullptr, "modernbert.* no-hyphen load");
    if (mctx) {
        zwaan_encode_info_t minfo{};
        minfo.struct_size = sizeof(minfo); minfo.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        check(zwaan_encode_get_info(mctx, &minfo) == ZWAAN_STATUS_OK && minfo.arch == ZWAAN_ENCODE_ARCH_MODERN_BERT,
              "modernbert.* promoted to MODERN_BERT");
        zwaan_encode_free(mctx);
    }

    // Also verify missing modern-bert dims produce diagnostic field values and tensor sample.
    const std::string pbad = dir + "/enc_bert_bad_dims.gguf";
    GgufB bb;
    gguf_set_val_str(bb.g, "general.architecture", "bert");
    gguf_set_val_u32(bb.g, "bert.block_count", 1);
    gguf_set_val_u32(bb.g, "bert.embedding_length", 32);
    bb.write(pbad);
    zwaan_encode_context_t * null_ctx = nullptr;
    check(zwaan_encode_load(pbad.c_str(), &ep, &null_ctx) == ZWAAN_STATUS_INVALID_ARGUMENT &&
          zwaan_encode_last_error_message() != nullptr &&
          std::strstr(zwaan_encode_last_error_message(), "nh=") != nullptr &&
          std::strstr(zwaan_encode_last_error_message(), "nt=") != nullptr &&
          std::strstr(zwaan_encode_last_error_message(), "t=[") != nullptr,
          "bert bad dims reports explicit dimension tuple and tensor sample");
}

void test_modernbert_enc_dot_layout(const std::string & dir) {
    // Matches real HF GGUF enc.<il>.* layout (e.g. cstr/gte-modernbert-base-GGUF) with inferred block_count & ffn dim.
    const int64_t nl = 3, ne = 32, nf = 64, nh = 4, hd = 8, nv = 32;
    const zwaan_token_t toks[4] = {1, 4, 7, 2};
    const zwaan_token_t toks_pad[5] = {1, 4, 7, 2, 19};
    const uint8_t mask_pad[5] = {1, 1, 1, 1, 0};
    zwaan_encode_params_t ep = zwaan_encode_default_params();

    auto write_enc_dot = [&](const std::string & path, const std::string & arch, const std::string & meta_pfx,
                             bool use_ffn_norm, bool split_qkv) {
        GgufB b;
        gguf_set_val_str(b.g, "general.architecture", arch.c_str());
        gguf_set_val_u32(b.g, (meta_pfx + ".context_length").c_str(), 64);
        gguf_set_val_u32(b.g, (meta_pfx + ".attention.head_count").c_str(), static_cast<uint32_t>(nh));
        gguf_set_val_f32(b.g, (meta_pfx + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
        gguf_set_val_u32(b.g, (meta_pfx + ".attention.sliding_window").c_str(), 4);
        b.add2("token_embd.weight", ne, nv);
        b.add1("embd_ln.weight", ne, 1.0f, true);
        b.add1("final_norm.weight", ne, 1.0f, true);
        for (int64_t il = 0; il < nl; ++il) {
            const std::string mp = "enc." + std::to_string(il) + ".";
            if (il > 0) { b.add1(mp + "ln1.weight", ne, 1.0f, true); }
            if (split_qkv) {
                b.add2(mp + "attn.q.weight", ne, nh * hd);
                b.add1(mp + "attn.q.bias", nh * hd, 0.01f, true);
                b.add2(mp + "attn.k.weight", ne, nh * hd);
                b.add1(mp + "attn.k.bias", nh * hd, -0.01f, true);
                b.add2(mp + "attn.v.weight", ne, nh * hd);
                b.add1(mp + "attn.v.bias", nh * hd, 0.02f, true);
            } else {
                b.add2(mp + "attn.qkv.weight", ne, 3 * nh * hd);
            }
            b.add2(mp + "attn.out.weight", nh * hd, ne);
            b.add1(mp + "attn.out.bias", ne, 0.0f, true);
            b.add1(mp + (use_ffn_norm ? "ffn_norm.weight" : "ln2.weight"), ne, 1.0f, true);
            b.add2(mp + "ffn_gate.weight", ne, nf);
            b.add2(mp + "ffn_up.weight", ne, nf);
            b.add2(mp + "ffn_down.weight", nf, ne);
        }
        b.write(path);
    };

    const std::string p1 = dir + "/enc_modernbert_dot_bert.gguf";
    write_enc_dot(p1, "bert", "bert", false, true);
    zwaan_encode_context_t * ctx = nullptr;
    check(zwaan_encode_load(p1.c_str(), &ep, &ctx) == ZWAAN_STATUS_OK && ctx != nullptr,
          std::string("enc.0.* modernbert-as-bert load: ") + (zwaan_encode_last_error_message() ? zwaan_encode_last_error_message() : "ok"));
    if (ctx) {
        zwaan_encode_info_t info{};
        info.struct_size = sizeof(info); info.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        check(zwaan_encode_get_info(ctx, &info) == ZWAAN_STATUS_OK &&
              info.arch == ZWAAN_ENCODE_ARCH_MODERN_BERT && info.n_layers == nl &&
              info.n_embd == ne && info.n_vocab == nv,
              "enc.0.* promoted to MODERN_BERT with inferred nl/ne/nf/nv");
        zwaan_encode_input_t in{};
        in.struct_size = sizeof(in); in.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        in.tokens = toks; in.n_tokens = 4; in.pooling_override = ZWAAN_POOLING_MEAN; in.l2_normalize = 1;
        zwaan_encode_view_t vw{};
        vw.struct_size = sizeof(vw); vw.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK && vw.n_rows == 1 && vw.n_cols == ne &&
              finite_nz(vw.data, static_cast<size_t>(ne)) && std::fabs(l2_norm(vw.data, ne) - 1.0f) < 1e-4f,
              "enc.0.* modernbert run finite normalized");
        std::vector<float> base_v(vw.data, vw.data + ne);
        in.tokens = toks_pad; in.n_tokens = 5; in.attn_mask = mask_pad;
        check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK, "enc.0.* padded run");
        float pad_d = 0.0f;
        for (int32_t d = 0; d < ne; ++d) { pad_d = std::max(pad_d, std::fabs(vw.data[d] - base_v[static_cast<size_t>(d)])); }
        check(pad_d < 1e-4f, "enc.0.* pad invariance diff=" + std::to_string(pad_d));
        zwaan_encode_free(ctx);
    }

    const std::string p2 = dir + "/enc_modernbert_dot_ffnnorm.gguf";
    write_enc_dot(p2, "modern-bert", "modernbert", true, false);
    zwaan_encode_context_t * ctx2 = nullptr;
    check(zwaan_encode_load(p2.c_str(), &ep, &ctx2) == ZWAAN_STATUS_OK && ctx2 != nullptr,
          std::string("enc.0.* modern-bert ffn_norm+qkv load: ") + (zwaan_encode_last_error_message() ? zwaan_encode_last_error_message() : "ok"));
    if (ctx2) {
        zwaan_encode_input_t in{};
        in.struct_size = sizeof(in); in.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        in.tokens = toks; in.n_tokens = 4; in.pooling_override = ZWAAN_POOLING_MEAN; in.l2_normalize = 1;
        zwaan_encode_view_t vw{};
        vw.struct_size = sizeof(vw); vw.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        check(zwaan_encode_run(ctx2, &in, &vw) == ZWAAN_STATUS_OK && finite_nz(vw.data, static_cast<size_t>(ne)),
              "enc.0.* modern-bert ffn_norm+qkv run finite");
        zwaan_encode_free(ctx2);
    }

    // Fail-closed negative control: enc.0.* without head_count must reject with INVALID_ARGUMENT.
    const std::string pbad = dir + "/enc_modernbert_dot_noheads.gguf";
    GgufB bb;
    gguf_set_val_str(bb.g, "general.architecture", "bert");
    bb.add2("token_embd.weight", ne, nv);
    bb.add1("embd_ln.weight", ne, 1.0f, true);
    bb.add1("final_norm.weight", ne, 1.0f, true);
    bb.add2("enc.0.attn.q.weight", ne, nh * hd);
    bb.add2("enc.0.attn.k.weight", ne, nh * hd);
    bb.add2("enc.0.attn.v.weight", ne, nh * hd);
    bb.add2("enc.0.attn.out.weight", nh * hd, ne);
    bb.add1("enc.0.ln2.weight", ne, 1.0f, true);
    bb.add2("enc.0.ffn_up.weight", ne, nf);
    bb.add2("enc.0.ffn_down.weight", nf, ne);
    bb.write(pbad);
    zwaan_encode_context_t * null_ctx = nullptr;
    check(zwaan_encode_load(pbad.c_str(), &ep, &null_ctx) == ZWAAN_STATUS_INVALID_ARGUMENT,
          "enc.0.* missing head_count fails closed");

    // C3b: dot-named enc.0.ffn.* and fused enc.0.mlp.{Wi,Wo}.weight execute cleanly.
    auto run_dot_ffn = [&](const std::string & tag, const std::string & up_nm, const std::string & dn_nm,
                           int64_t up_ne1, const std::string & meta_pfx) {
        const std::string pf = dir + "/enc_modernbert_" + tag + ".gguf";
        GgufB bf;
        gguf_set_val_str(bf.g, "general.architecture", "bert");
        gguf_set_val_u32(bf.g, (meta_pfx + ".context_length").c_str(), 64);
        gguf_set_val_u32(bf.g, (meta_pfx + ".attention.head_count").c_str(), static_cast<uint32_t>(nh));
        gguf_set_val_f32(bf.g, (meta_pfx + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
        bf.add2("token_embd.weight", ne, nv);
        bf.add1("embd_ln.weight", ne, 1.0f, true);
        bf.add1("final_norm.weight", ne, 1.0f, true);
        for (int64_t il = 0; il < nl; ++il) {
            const std::string mp = "enc." + std::to_string(il) + ".";
            if (il > 0) { bf.add1(mp + "ln1.weight", ne, 1.0f, true); }
            bf.add2(mp + "attn.q.weight", ne, nh * hd);
            bf.add2(mp + "attn.k.weight", ne, nh * hd);
            bf.add2(mp + "attn.v.weight", ne, nh * hd);
            bf.add2(mp + "attn.out.weight", nh * hd, ne);
            bf.add1(mp + "ln2.weight", ne, 1.0f, true);
            bf.add2(mp + up_nm, ne, up_ne1);
            bf.add2(mp + dn_nm, nf, ne);
        }
        bf.write(pf);
        zwaan_encode_context_t * fctx = nullptr;
        check(zwaan_encode_load(pf.c_str(), &ep, &fctx) == ZWAAN_STATUS_OK && fctx != nullptr,
              tag + " load: " + (zwaan_encode_last_error_message() ? zwaan_encode_last_error_message() : "ok"));
        if (!fctx) { return; }
        zwaan_encode_info_t info{};
        info.struct_size = sizeof(info); info.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        check(zwaan_encode_get_info(fctx, &info) == ZWAAN_STATUS_OK &&
              info.arch == ZWAAN_ENCODE_ARCH_MODERN_BERT && info.n_layers == nl && info.n_embd == ne,
              tag + " info matches nl/ne");
        zwaan_encode_input_t in{};
        in.struct_size = sizeof(in); in.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        in.tokens = toks; in.n_tokens = 4; in.pooling_override = ZWAAN_POOLING_MEAN; in.l2_normalize = 1;
        zwaan_encode_view_t vw{};
        vw.struct_size = sizeof(vw); vw.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        check(zwaan_encode_run(fctx, &in, &vw) == ZWAAN_STATUS_OK &&
              finite_nz(vw.data, static_cast<size_t>(ne)) && std::fabs(l2_norm(vw.data, ne) - 1.0f) < 1e-4f,
              tag + " run finite normalized");
        zwaan_encode_free(fctx);
    };
    run_dot_ffn("dot_ffn", "ffn.up.weight", "ffn.down.weight", nf, "modernbert");
    run_dot_ffn("mlp_wi_wo", "mlp.Wi.weight", "mlp.Wo.weight", 2 * nf, "bert");

    // C3b: nl=22, ne=768 missing-KV enc.0.* diagnostics (skip tokenizer.*, show enc.0.*, list missing keys).
    const std::string p22 = dir + "/enc_modernbert_22_768_missing.gguf";
    {
        GgufB b22;
        gguf_set_val_str(b22.g, "general.architecture", "bert");
        const char * merges[1] = {"a b"};
        gguf_set_arr_str(b22.g, "tokenizer.ggml.merges", merges, 1);
        auto add_q4 = [&](const std::string & nm, int64_t n0, int64_t n1) {
            ggml_tensor * t = ggml_new_tensor_2d(b22.c, GGML_TYPE_Q4_0, n0, n1);
            ggml_set_name(t, nm.c_str());
            std::memset(t->data, 0, ggml_nbytes(t));
            gguf_add_tensor(b22.g, t);
        };
        b22.add2("tokenizer.merges", 1, 1, 0.0f, true);
        b22.add2("token_embd.weight", 768, 32, 0.0f, true);
        b22.add1("embd_ln.weight", 768, 1.0f, true);
        b22.add1("final_norm.weight", 768, 1.0f, true);
        b22.add1("enc.0.ln2.weight", 768, 1.0f, true);
        add_q4("enc.0.attn.q.weight", 768, 768);
        add_q4("enc.0.attn.k.weight", 768, 768);
        add_q4("enc.0.attn.v.weight", 768, 768);
        for (int64_t il = 0; il < 22; ++il) {
            add_q4("enc." + std::to_string(il) + ".attn.out.weight", 768, 768);
        }
        b22.write(p22);
    }
    null_ctx = nullptr;
    const zwaan_status_t st22 = zwaan_encode_load(p22.c_str(), &ep, &null_ctx);
    const std::string em22 = zwaan_encode_last_error_message() ? zwaan_encode_last_error_message() : "";
    check(st22 == ZWAAN_STATUS_INVALID_ARGUMENT &&
          em22.find("nl=22") != std::string::npos &&
          em22.find("ne=768") != std::string::npos &&
          em22.find("nf=0") != std::string::npos &&
          em22.find("nh=0") != std::string::npos &&
          em22.find("missing=[feed_forward_length,attention.head_count,attention.key_length]") != std::string::npos &&
          em22.find("enc.0.") != std::string::npos &&
          em22.find("tokenizer.merges") == std::string::npos,
          "nl=22 ne=768 missing-KV fails closed cleanly: " + em22);
}

void write_diffusion_gguf(const std::string & path, const std::string & arch) {
    GgufB b;
    const bool is_moe = (arch == "llada-moe" || arch == "rnd1");
    const int64_t ne = 32, nf = 64, nh = 4, hkv = 2, hd = 8, nv = 24;
    b.set_meta(arch, 2, ne, nf, nh, hkv, hd, nv);
    if (is_moe) {
        gguf_set_val_u32(b.g, (arch + ".expert_count").c_str(), 4);
        gguf_set_val_u32(b.g, (arch + ".expert_used_count").c_str(), 2);
        gguf_set_val_u32(b.g, (arch + ".expert_feed_forward_length").c_str(), 32);
    }
    b.add2("token_embd.weight", ne, nv);
    b.add1("output_norm.weight", ne, 1.0f, true);
    b.add2("output.weight", ne, nv);
    for (int64_t il = 0; il < 2; ++il) {
        const std::string bp = "blk." + std::to_string(il) + ".";
        b.add1(bp + "attn_norm.weight", ne, 1.0f, true);
        b.add2(bp + "attn_q.weight", ne, nh * hd);
        b.add2(bp + "attn_k.weight", ne, hkv * hd);
        b.add2(bp + "attn_v.weight", ne, hkv * hd);
        b.add2(bp + "attn_output.weight", nh * hd, ne);
        if (is_moe) {
            b.add1(bp + "attn_q_norm.weight", hd, 1.0f, true);
            b.add1(bp + "attn_k_norm.weight", hd, 1.0f, true);
            b.add1(bp + "ffn_norm.weight", ne, 1.0f, true);
            b.add2(bp + "ffn_gate_inp.weight", ne, 4);
            b.add3(bp + "ffn_gate_exps.weight", ne, 32, 4);
            b.add3(bp + "ffn_up_exps.weight", ne, 32, 4);
            b.add3(bp + "ffn_down_exps.weight", 32, ne, 4);
        } else {
            b.add1(bp + "ffn_norm.weight", ne, 1.0f, true);
            b.add2(bp + "ffn_gate.weight", ne, nf);
            b.add2(bp + "ffn_up.weight", ne, nf);
            b.add2(bp + "ffn_down.weight", nf, ne);
        }
    }
    b.write(path);
}

void write_plamo_tok_gguf(const std::string & path, const std::string & tok_model, bool omit_byte0) {
    GgufB b;
    gguf_set_val_str(b.g, "general.architecture", "plamo2");
    gguf_set_val_str(b.g, "tokenizer.ggml.model", tok_model.c_str());
    std::vector<std::string> toks;
    std::vector<int32_t> ttypes;
    std::vector<float> scores;
    for (int i = 0; i < 256; ++i) {
        if (omit_byte0 && i == 0) { continue; }
        char hb[8];
        std::snprintf(hb, sizeof(hb), "<0x%02X>", i);
        toks.push_back(hb);
        ttypes.push_back(6); // Byte
        scores.push_back(0.0f);
    }
    const char * words[] = {"hello", "world", " ", "aa", "test", "日本語", "<|plamo:op|>"};
    for (size_t i = 0; i < sizeof(words) / sizeof(words[0]); ++i) {
        toks.push_back(words[i]);
        ttypes.push_back(1);
        scores.push_back(static_cast<float>(5.0 + static_cast<double>(i) * 0.25));
    }
    std::vector<const char *> ptrs;
    for (const auto & t : toks) { ptrs.push_back(t.c_str()); }
    gguf_set_arr_str(b.g, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(b.g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
    gguf_set_arr_data(b.g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    b.write(path);
}

void test_all_encoders(const std::string & dir) {
    const std::vector<std::string> archs = {
        "bert", "modern-bert", "nomic-bert", "jina-bert-v2", "gritlm",
        "eurobert", "neo-bert", "llama-embed", "gemma-embedding",
        "gemma-embedding2", "nomic-bert-moe", "jina-bert-v3", "t5encoder"
    };
    const std::string lora_path = dir + "/jina_task.lora.gguf";
    write_lora_gguf(lora_path);

    const zwaan_token_t toks[4] = {1, 4, 7, 2};
    const zwaan_token_t toks_pad[5] = {1, 4, 7, 2, 19};
    const uint8_t mask_pad[5] = {1, 1, 1, 1, 0};
    const int32_t ttypes_a[4] = {0, 0, 0, 0};
    const int32_t ttypes_b[4] = {0, 0, 1, 1};

    for (const auto & a : archs) {
        const std::string p = dir + "/enc_" + a + ".gguf";
        write_encoder_gguf(p, a);
        zwaan_encode_params_t ep = zwaan_encode_default_params();
        zwaan_encode_context_t * ctx = nullptr;
        const auto st = zwaan_encode_load(p.c_str(), &ep, &ctx);
        check(st == ZWAAN_STATUS_OK && ctx != nullptr,
              a + " encode_load: " + (zwaan_encode_last_error_message() ? zwaan_encode_last_error_message() : "ok"));
        if (!ctx) { continue; }

        zwaan_encode_info_t info{};
        info.struct_size = sizeof(info); info.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        check(zwaan_encode_get_info(ctx, &info) == ZWAAN_STATUS_OK && info.weight_bytes > 0, a + " get_info");
        const int32_t expected_dim = (a == "gemma-embedding2") ? 16 : 32;
        check(info.n_embd_out == expected_dim, a + " n_embd_out");

        zwaan_encode_input_t in{};
        in.struct_size = sizeof(in); in.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        in.tokens = toks; in.n_tokens = 4; in.pooling_override = ZWAAN_POOLING_MEAN; in.l2_normalize = 1;
        zwaan_encode_view_t vw{};
        vw.struct_size = sizeof(vw); vw.abi_version = ZWAAN_ENCODE_ABI_VERSION;
        check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK && vw.n_rows == 1 && vw.n_cols == expected_dim &&
              finite_nz(vw.data, static_cast<size_t>(vw.n_cols)), a + " MEAN run");
        const float nrm = l2_norm(vw.data, vw.n_cols);
        check(std::fabs(nrm - 1.0f) < 1e-4f, a + " L2 norm=" + std::to_string(nrm));
        std::vector<float> base_vec(vw.data, vw.data + vw.n_cols);

        // Padding mask invariance for MEAN pooling
        in.tokens = toks_pad; in.n_tokens = 5; in.attn_mask = mask_pad;
        check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK, a + " MEAN padded run");
        float pad_diff = 0.0f;
        for (int32_t d = 0; d < expected_dim; ++d) { pad_diff = std::max(pad_diff, std::fabs(vw.data[d] - base_vec[static_cast<size_t>(d)])); }
        check(pad_diff < 1e-4f, a + " pad invariance diff=" + std::to_string(pad_diff));

        // Exercise NONE, CLS, LAST, RANK on bert (+ token_type_ids sensitivity)
        if (a == "bert") {
            in.tokens = toks; in.n_tokens = 4; in.attn_mask = nullptr; in.l2_normalize = 0;
            in.pooling_override = ZWAAN_POOLING_NONE;
            check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK && vw.n_rows == 4 && vw.n_cols == expected_dim, "bert NONE shape");
            in.pooling_override = ZWAAN_POOLING_CLS;
            check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK && finite_nz(vw.data, expected_dim), "bert CLS");
            in.pooling_override = ZWAAN_POOLING_LAST; in.tokens = toks_pad; in.n_tokens = 5; in.attn_mask = mask_pad;
            check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK && finite_nz(vw.data, expected_dim), "bert LAST masked");
            in.pooling_override = ZWAAN_POOLING_RANK; in.tokens = toks; in.n_tokens = 4; in.attn_mask = nullptr;
            check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK && vw.n_rows == 1 && vw.n_cols == 1 && std::isfinite(vw.data[0]), "bert RANK");
            in.pooling_override = ZWAAN_POOLING_MEAN; in.token_type_ids = ttypes_a;
            check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK, "bert type_a");
            std::vector<float> va(vw.data, vw.data + expected_dim);
            in.token_type_ids = ttypes_b;
            check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK, "bert type_b");
            float tdiff = 0.0f;
            for (int32_t d = 0; d < expected_dim; ++d) { tdiff = std::max(tdiff, std::fabs(vw.data[d] - va[static_cast<size_t>(d)])); }
            check(tdiff > 1e-4f, "bert token_type_ids changes output diff=" + std::to_string(tdiff));
        }

        // Exercise jina-bert-v3 task LoRA adapter
        if (a == "jina-bert-v3") {
            in.tokens = toks; in.n_tokens = 4; in.attn_mask = nullptr; in.pooling_override = ZWAAN_POOLING_MEAN; in.l2_normalize = 1;
            check(zwaan_encode_set_task_lora(ctx, lora_path.c_str(), 1.0f) == ZWAAN_STATUS_OK, "jina3 load task lora");
            check(zwaan_encode_run(ctx, &in, &vw) == ZWAAN_STATUS_OK, "jina3 lora run");
            float ldiff = 0.0f;
            for (int32_t d = 0; d < expected_dim; ++d) { ldiff = std::max(ldiff, std::fabs(vw.data[d] - base_vec[static_cast<size_t>(d)])); }
            check(ldiff > 1e-4f, "jina3 task lora alters output diff=" + std::to_string(ldiff));
            check(zwaan_encode_set_task_lora(ctx, nullptr, 0.0f) == ZWAAN_STATUS_OK, "jina3 clear lora");
        }

        zwaan_encode_free(ctx);
    }

    // Admission & ABI mismatch negative controls
    zwaan_encode_params_t bad = zwaan_encode_default_params();
    bad.abi_version = 99u;
    zwaan_encode_context_t * null_ctx = nullptr;
    check(zwaan_encode_load((dir + "/enc_bert.gguf").c_str(), &bad, &null_ctx) == ZWAAN_STATUS_ABI_MISMATCH, "encode ABI mismatch rejected");
    bad = zwaan_encode_default_params(); bad.max_memory_bytes = 16;
    check(zwaan_encode_load((dir + "/enc_bert.gguf").c_str(), &bad, &null_ctx) == ZWAAN_STATUS_ADMISSION_REJECTED, "encode admission reject");
}

void test_t5_encdec(const std::string & dir) {
    const std::string p = dir + "/t5.gguf";
    write_t5_gguf(p);
    zwaan_encdec_params_t ep = zwaan_encdec_default_params();
    ep.n_seq_max = 2; ep.n_ctx = 32;
    zwaan_encdec_context_t * ctx = nullptr;
    check(zwaan_encdec_load(p.c_str(), &ep, &ctx) == ZWAAN_STATUS_OK && ctx != nullptr,
          std::string("t5 encdec_load: ") + (zwaan_encdec_last_error_message() ? zwaan_encdec_last_error_message() : "ok"));
    if (!ctx) { return; }

    zwaan_encdec_info_t info{};
    info.struct_size = sizeof(info); info.abi_version = ZWAAN_ENCDEC_ABI_VERSION;
    check(zwaan_encdec_get_info(ctx, &info) == ZWAAN_STATUS_OK && info.cross_kv_bytes == 0 && info.self_kv_bytes > 0, "t5 initial cross_kv=0");

    zwaan_encdec_logits_view_t lv{};
    lv.struct_size = sizeof(lv); lv.abi_version = ZWAAN_ENCDEC_ABI_VERSION;
    const zwaan_token_t dpre[2] = {0, 3};
    check(zwaan_encdec_decode(ctx, 0, dpre, 2, 0, 0, &lv) != ZWAAN_STATUS_OK, "t5 decode before encode denied");

    const zwaan_token_t enc0[4] = {2, 5, 7, 1};
    const zwaan_token_t enc1[3] = {9, 4, 1};
    check(zwaan_encdec_encode(ctx, 0, enc0, 4) == ZWAAN_STATUS_OK, "t5 encode seq0");
    check(zwaan_encdec_get_info(ctx, &info) == ZWAAN_STATUS_OK && info.cross_kv_bytes > 0, "t5 cross_kv_bytes>0 after encode");
    const uint64_t ckb0 = info.cross_kv_bytes;

    check(zwaan_encdec_decode(ctx, 0, dpre, 2, 0, 0, &lv) == ZWAAN_STATUS_OK && finite_nz(lv.data, 24), "t5 decode prefill(2)");
    const zwaan_token_t dstep = 6;
    check(zwaan_encdec_decode(ctx, 0, &dstep, 1, 2, 0, &lv) == ZWAAN_STATUS_OK && finite_nz(lv.data, 24), "t5 decode step(2)");
    std::vector<float> ref(lv.data, lv.data + 24);

    // Rollback decoder only; cross-KV MUST stay intact and replay matches exact logits!
    check(zwaan_encdec_rollback_decoder(ctx, 0, 2) == ZWAAN_STATUS_OK, "t5 rollback_decoder(2)");
    check(zwaan_encdec_get_info(ctx, &info) == ZWAAN_STATUS_OK && info.cross_kv_bytes == ckb0, "t5 rollback preserves cross_kv");
    check(zwaan_encdec_decode(ctx, 0, &dstep, 1, 2, 0, &lv) == ZWAAN_STATUS_OK, "t5 replay step(2)");
    float rdiff = 0.0f;
    for (int i = 0; i < 24; ++i) { rdiff = std::max(rdiff, std::fabs(lv.data[i] - ref[static_cast<size_t>(i)])); }
    check(rdiff < 1e-4f, "t5 rollback replay parity diff=" + std::to_string(rdiff));

    // Multi-seq isolation
    check(zwaan_encdec_encode(ctx, 1, enc1, 3) == ZWAAN_STATUS_OK, "t5 encode seq1");
    check(zwaan_encdec_decode(ctx, 1, dpre, 2, 0, 0, &lv) == ZWAAN_STATUS_OK, "t5 decode seq1");
    std::vector<float> s1_lg(lv.data, lv.data + 24);
    check(zwaan_encdec_rollback_decoder(ctx, 0, 2) == ZWAAN_STATUS_OK, "t5 seq0 rollback(2)");
    check(zwaan_encdec_decode(ctx, 0, &dstep, 1, 2, 0, &lv) == ZWAAN_STATUS_OK, "t5 seq0 replay after seq1");
    float sdiff = 0.0f, iso_diff = 0.0f;
    for (int i = 0; i < 24; ++i) {
        sdiff = std::max(sdiff, std::fabs(lv.data[i] - ref[static_cast<size_t>(i)]));
        iso_diff = std::max(iso_diff, std::fabs(s1_lg[static_cast<size_t>(i)] - ref[static_cast<size_t>(i)]));
    }
    check(sdiff < 1e-4f && iso_diff > 1e-4f, "t5 seq isolation ok");

    check(zwaan_encdec_clear_encoder_state(ctx, 0) == ZWAAN_STATUS_OK, "t5 clear seq0");
    check(zwaan_encdec_decode(ctx, 0, dpre, 2, 0, 0, &lv) != ZWAAN_STATUS_OK, "t5 decode after clear denied");
    zwaan_encdec_free(ctx);

    // Verify legacy attn_output.weight / cross_attn_output.weight fallback still loads and computes.
    const std::string pleg = dir + "/t5_legacy.gguf";
    write_t5_gguf(pleg, false);
    zwaan_encdec_context_t * lctx = nullptr;
    check(zwaan_encdec_load(pleg.c_str(), &ep, &lctx) == ZWAAN_STATUS_OK && lctx != nullptr, "t5 legacy attn_output fallback load");
    if (lctx) { zwaan_encdec_free(lctx); }
}

void test_diffusion(const std::string & dir) {
    for (const std::string a : {"dream", "llada", "llada-moe", "rnd1"}) {
        const std::string p = dir + "/diff_" + a + ".gguf";
        write_diffusion_gguf(p, a);
        zwaan_diffusion_params_t dp = zwaan_diffusion_default_params();
        zwaan_diffusion_context_t * ctx = nullptr;
        check(zwaan_diffusion_load(p.c_str(), &dp, &ctx) == ZWAAN_STATUS_OK && ctx != nullptr,
              a + " diffusion_load: " + (zwaan_diffusion_last_error_message() ? zwaan_diffusion_last_error_message() : "ok"));
        if (!ctx) { continue; }
        zwaan_diffusion_info_t info{};
        info.struct_size = sizeof(info); info.abi_version = ZWAAN_DIFFUSION_ABI_VERSION;
        check(zwaan_diffusion_get_info(ctx, &info) == ZWAAN_STATUS_OK && info.kv_cache_bytes == 0, a + " zero kv_cache_bytes");
        check(info.shift_logits == (a == "dream" ? 1 : 0), a + " shift_logits flag");

        const zwaan_token_t inp[4] = {1, 2, 3, 4};
        std::vector<float> logits(4 * 24, 0.0f);
        check(zwaan_diffusion_logits(ctx, inp, 4, logits.data(), logits.size()) == ZWAAN_STATUS_OK &&
              finite_nz(logits.data(), logits.size()), a + " logits finite & nz");
        if (a == "dream") {
            float sh_diff = 0.0f;
            for (int v = 0; v < 24; ++v) { sh_diff = std::max(sh_diff, std::fabs(logits[v] - logits[24 + v])); }
            check(sh_diff == 0.0f, "dream shifted logits row0==row1");
        }

        // Iterative masked remasking: 4 mask tokens -> unmask 2 -> 2 remaining -> unmask 2 -> 0 remaining.
        zwaan_token_t canvas[6] = {1, 23, 23, 4, 23, 23};
        float conf[6] = {};
        zwaan_diffusion_step_params_t sp{};
        sp.struct_size = sizeof(sp); sp.abi_version = ZWAAN_DIFFUSION_ABI_VERSION;
        sp.canvas_tokens = canvas; sp.out_confidence = conf; sp.n_tokens = 6;
        sp.mask_token_id = 23; sp.unmask_count = 2; sp.temperature = 0.0f; sp.seed = 7u;
        zwaan_diffusion_step_result_t sr{};
        sr.struct_size = sizeof(sr); sr.abi_version = ZWAAN_DIFFUSION_ABI_VERSION;
        check(zwaan_diffusion_step(ctx, &sp, &sr) == ZWAAN_STATUS_OK && sr.unmasked_now == 2 && sr.remaining_masks == 2, a + " step1");
        sp.temperature = 0.8f;
        check(zwaan_diffusion_step(ctx, &sp, &sr) == ZWAAN_STATUS_OK && sr.unmasked_now == 2 && sr.remaining_masks == 0, a + " step2");
        zwaan_diffusion_free(ctx);
    }
}

void test_plamo_tokenizer(const std::string & dir) {
    for (const std::string m : {"plamo2", "plamo3"}) {
        const std::string p = dir + "/" + m + "_tok.gguf";
        write_plamo_tok_gguf(p, m, false);
        std::unique_ptr<zwaan::native::NativeGgufModel> gm;
        check(zwaan::native::NativeGgufModel::open(p, {}, gm).ok() && gm != nullptr, m + " open tok gguf");
        std::unique_ptr<zwaan::native::ZwaanTokenizer> tok;
        auto tr = zwaan::native::ZwaanTokenizer::load(*gm, tok);
        check(tr.ok && tok != nullptr, m + " load: " + tr.error);
        if (!tok) { continue; }
        const std::string s = "hello world 日本語 Z";
        const auto ids = tok->encode(s, false, false);
        check(!ids.empty(), m + " encode non-empty");
        check(tok->decode(ids.data(), ids.size(), false, false) == s, m + " roundtrip decode");

        // Test U+FEFF handling (plamo2 strips leading U+FEFF; plamo3 preserves it)
        const std::string bom_s = "\xEF\xBB\xBFhello";
        const auto bids = tok->encode(bom_s, false, false);
        const std::string bdec = tok->decode(bids.data(), bids.size(), false, false);
        if (m == "plamo2") { check(bdec == "hello", "plamo2 strips leading U+FEFF"); }
        else { check(bdec == bom_s, "plamo3 preserves leading U+FEFF"); }

        // Test plamo3 pre-segmentation over <|plamo:op|>, repeated chars, spaces, U+EE00
        if (m == "plamo3") {
            const std::string seg = "hello    aaaa\xEE\xB8\x80<|plamo:op|>world";
            const auto sids = tok->encode(seg, false, false);
            check(!sids.empty(), "plamo3 pre-segment encode non-empty");
            const std::string sdec = tok->decode(sids.data(), sids.size(), false, false);
            check(sdec == "hello    aaaa<|plamo:op|>world", "plamo3 U+EE00 boundary stripped on roundtrip");
        }
    }
    const std::string pbad = dir + "/plamo2_bad.gguf";
    write_plamo_tok_gguf(pbad, "plamo2", true);
    std::unique_ptr<zwaan::native::NativeGgufModel> gm;
    check(zwaan::native::NativeGgufModel::open(pbad, {}, gm).ok(), "plamo2 bad open");
    std::unique_ptr<zwaan::native::ZwaanTokenizer> tok;
    check(!zwaan::native::ZwaanTokenizer::load(*gm, tok).ok, "plamo2 missing byte token rejected");
}

} // namespace

int main() {
    std::string tmpl = (std::filesystem::temp_directory_path() / "zwaan_ext_w21_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back('\0');
    char * d = mkdtemp(buf.data());
    if (!d) { std::fprintf(stderr, "[FAIL] mkdtemp\n"); return 1; }
    const std::string dir(d);

    test_all_encoders(dir);
    test_modernbert_bert_alias_and_array_kv(dir);
    test_modernbert_enc_dot_layout(dir);
    test_t5_encdec(dir);
    test_diffusion(dir);
    test_plamo_tokenizer(dir);

    std::error_code ec; std::filesystem::remove_all(dir, ec);
    std::printf("[z10f_w21_ext] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
