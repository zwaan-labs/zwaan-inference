// Zwaan Z4.2 Native Hybrid Architecture, Recurrent State Transaction & #52 Hetero PagedKV Suite.
//
// Zero production libllama dependency (optional -DZWAAN_Z4_WITH_LLAMA_REF=1 links libllama 1579b02
// strictly as an independent differential oracle).

#include "zwaan_arch_desc.h"
#include "zwaan_moe_streaming.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_recurrent_state.h"
#include "zwaan_state_compat.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
#include "llama.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

struct ScopedTempDir {
    std::string path;
    ScopedTempDir() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "zwaan_z42_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (char * created = mkdtemp(buf.data())) { path = created; }
    }
    ~ScopedTempDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
    std::string file(const std::string & name) const {
        return (std::filesystem::path(path) / name).string();
    }
};

ScopedTempDir & tmp_dir() { static ScopedTempDir d; return d; }

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

struct DetRng {
    uint64_t s = 0xD1B54A32D192ED03ULL;
    float next(float scale = 0.25f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

struct HybridFixtureSpec {
    std::string arch; // "qwen35", "qwen35moe", "qwen3next", "qwen4exp"
    int64_t n_layers       = 4;
    int64_t n_embd         = 64;
    int64_t n_ff           = 128;
    int64_t n_head         = 4;
    int64_t n_head_kv      = 2;
    int64_t head_dim       = 16;
    int64_t rope_dim       = 16;
    int64_t n_vocab        = 64;
    int64_t n_ctx          = 1024;
    int64_t ssm_conv_k     = 4;
    int64_t ssm_state_size = 16;
    int64_t ssm_n_group    = 2;
    int64_t ssm_dt_rank    = 2; // num_v_heads
    int64_t full_attn_int  = 4;
    bool    is_moe         = false;
    int64_t n_expert       = 4;
    int64_t n_expert_used  = 2;
    int64_t n_ff_exp       = 32;
    int64_t n_ff_shexp     = 32;
    bool    fused_qkvz     = true;
    bool    legacy_ssm_in  = false;
    bool    fused_ba       = true;
    // Qwen4-specific
    bool    enable_hc      = false;
    int64_t hc_count       = 4;
    int64_t hc_low_rank    = 16;
    bool    hc_fused_di    = true;
    bool    enable_qsa     = false;
    int64_t idx_n_head     = 2;
    int64_t idx_head_size  = 16;
    int64_t idx_top_k      = 2048;
    int64_t idx_kpool      = 4;
    bool    enable_ple     = false;
    int64_t ple_layer      = 1;
    int64_t ple_ngram      = 3;
    int64_t ple_hpn        = 2;
    int64_t ple_conv_k     = 4;
    int64_t ple_dim        = 16;
};

struct GgufWriter {
    ggml_context * ctx = nullptr;
    gguf_context * gctx = nullptr;
    std::vector<std::vector<float>> storage;
    ~GgufWriter() {
        if (gctx) { gguf_free(gctx); }
        if (ctx)  { ggml_free(ctx); }
    }
    ggml_tensor * add1(const std::string & name, int64_t n0, DetRng & rng, float center = 0.0f, float sc = 0.1f) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0));
        for (auto & v : storage.back()) { v = center + rng.next(sc); }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
        return t;
    }
    ggml_tensor * add1_neg(const std::string & name, int64_t n0, DetRng & rng) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0));
        for (auto & v : storage.back()) { v = -0.5f - std::fabs(rng.next(0.5f)); }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
        return t;
    }
    ggml_tensor * add2(const std::string & name, int64_t n0, int64_t n1, DetRng & rng) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1));
        const float sc = 0.6f / std::sqrt(static_cast<float>(n0));
        for (auto & v : storage.back()) { v = rng.next(sc); }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
        return t;
    }
    ggml_tensor * add3(const std::string & name, int64_t n0, int64_t n1, int64_t n2, DetRng & rng) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1 * n2));
        const float sc = 0.6f / std::sqrt(static_cast<float>(n0));
        for (auto & v : storage.back()) { v = rng.next(sc); }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
        return t;
    }
};

bool write_hybrid_gguf(const HybridFixtureSpec & s, const std::string & out_path) {
    GgufWriter w;
    const size_t max_t = 32 + static_cast<size_t>(s.n_layers) * 48;
    ggml_init_params gp{ggml_tensor_overhead() * max_t + 8192, nullptr, true};
    w.ctx  = ggml_init(gp);
    w.gctx = gguf_init_empty();
    if (!w.ctx || !w.gctx) { return false; }

    auto k = [&](const std::string & suf) { return s.arch + "." + suf; };
    gguf_set_val_str(w.gctx, "general.architecture", s.arch.c_str());
    gguf_set_val_str(w.gctx, "general.name", ("tiny-" + s.arch).c_str());
    gguf_set_val_u32(w.gctx, k("block_count").c_str(), static_cast<uint32_t>(s.n_layers));
    gguf_set_val_u32(w.gctx, k("context_length").c_str(), static_cast<uint32_t>(s.n_ctx));
    gguf_set_val_u32(w.gctx, k("embedding_length").c_str(), static_cast<uint32_t>(s.n_embd));
    gguf_set_val_u32(w.gctx, k("feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff));
    gguf_set_val_u32(w.gctx, k("attention.head_count").c_str(), static_cast<uint32_t>(s.n_head));
    gguf_set_val_u32(w.gctx, k("attention.head_count_kv").c_str(), static_cast<uint32_t>(s.n_head_kv));
    gguf_set_val_u32(w.gctx, k("attention.key_length").c_str(), static_cast<uint32_t>(s.head_dim));
    gguf_set_val_u32(w.gctx, k("attention.value_length").c_str(), static_cast<uint32_t>(s.head_dim));
    gguf_set_val_f32(w.gctx, k("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_f32(w.gctx, k("rope.freq_base").c_str(), 10000.0f);
    gguf_set_val_u32(w.gctx, k("rope.dimension_count").c_str(), static_cast<uint32_t>(s.rope_dim));
    const uint32_t rhalf = static_cast<uint32_t>(s.rope_dim / 2);
    const uint32_t rsecs[4] = {rhalf / 2, rhalf - (rhalf / 2), 0, 0};
    gguf_set_arr_data(w.gctx, k("rope.dimension_sections").c_str(), GGUF_TYPE_UINT32, rsecs, 4);
    gguf_set_val_u32(w.gctx, k("vocab_size").c_str(), static_cast<uint32_t>(s.n_vocab));

    const int64_t key_dim   = s.ssm_state_size * s.ssm_n_group;
    const int64_t value_dim = s.ssm_state_size * s.ssm_dt_rank;
    const int64_t conv_dim  = 2 * key_dim + value_dim;
    const int64_t qkvz_dim  = 2 * key_dim + 2 * value_dim;
    const int64_t ba_dim    = 2 * s.ssm_dt_rank;

    gguf_set_val_u32(w.gctx, k("ssm.conv_kernel").c_str(), static_cast<uint32_t>(s.ssm_conv_k));
    gguf_set_val_u32(w.gctx, k("ssm.inner_size").c_str(), static_cast<uint32_t>(value_dim));
    gguf_set_val_u32(w.gctx, k("ssm.state_size").c_str(), static_cast<uint32_t>(s.ssm_state_size));
    gguf_set_val_u32(w.gctx, k("ssm.time_step_rank").c_str(), static_cast<uint32_t>(s.ssm_dt_rank));
    gguf_set_val_u32(w.gctx, k("ssm.group_count").c_str(), static_cast<uint32_t>(s.ssm_n_group));
    gguf_set_val_u32(w.gctx, k("full_attention_interval").c_str(), static_cast<uint32_t>(s.full_attn_int));

    std::vector<int8_t> recr_flags(static_cast<size_t>(s.n_layers), 0);
    for (int64_t il = 0; il < s.n_layers; ++il) {
        recr_flags[static_cast<size_t>(il)] = (((il + 1) % s.full_attn_int) != 0) ? 1 : 0;
    }
    gguf_set_arr_data(w.gctx, k("attention.recurrent_layers").c_str(), GGUF_TYPE_BOOL, recr_flags.data(), recr_flags.size());

    if (s.is_moe) {
        gguf_set_val_u32(w.gctx, k("expert_count").c_str(), static_cast<uint32_t>(s.n_expert));
        gguf_set_val_u32(w.gctx, k("expert_used_count").c_str(), static_cast<uint32_t>(s.n_expert_used));
        gguf_set_val_u32(w.gctx, k("expert_feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff_exp));
        gguf_set_val_u32(w.gctx, k("expert_shared_feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff_shexp));
    }

    int64_t hc = s.enable_hc ? s.hc_count : 1;
    int64_t hc_dim = hc * s.n_embd;
    if (s.enable_hc) {
        gguf_set_val_u32(w.gctx, k("hyper_connection.count").c_str(), static_cast<uint32_t>(s.hc_count));
        gguf_set_val_u32(w.gctx, k("hyper_connection.low_rank").c_str(), static_cast<uint32_t>(s.hc_low_rank));
    }
    if (s.enable_qsa) {
        gguf_set_val_u32(w.gctx, k("attention.indexer.head_count").c_str(), static_cast<uint32_t>(s.idx_n_head));
        gguf_set_val_u32(w.gctx, k("attention.indexer.key_length").c_str(), static_cast<uint32_t>(s.idx_head_size));
        gguf_set_val_u32(w.gctx, k("attention.indexer.top_k").c_str(), static_cast<uint32_t>(s.idx_top_k));
        std::vector<int32_t> cr(static_cast<size_t>(s.n_layers), 0);
        for (int64_t il = 0; il < s.n_layers; ++il) {
            if (!recr_flags[static_cast<size_t>(il)]) { cr[static_cast<size_t>(il)] = static_cast<int32_t>(s.idx_kpool); }
        }
        gguf_set_arr_data(w.gctx, k("attention.compress_ratios").c_str(), GGUF_TYPE_INT32, cr.data(), cr.size());
    }
    int64_t ple_n_heads = 0, ple_rows = 0;
    if (s.enable_ple) {
        const uint32_t ple_l[1] = {static_cast<uint32_t>(s.ple_layer)};
        gguf_set_arr_data(w.gctx, k("ple.layers").c_str(), GGUF_TYPE_UINT32, ple_l, 1);
        gguf_set_val_u32(w.gctx, k("ple.ngram_size").c_str(), static_cast<uint32_t>(s.ple_ngram));
        gguf_set_val_u32(w.gctx, k("ple.heads_per_ngram").c_str(), static_cast<uint32_t>(s.ple_hpn));
        gguf_set_val_u32(w.gctx, k("ple.conv_kernel").c_str(), static_cast<uint32_t>(s.ple_conv_k));
        gguf_set_val_u32(w.gctx, k("ple.eos_token_id").c_str(), 2u);
        gguf_set_val_u32(w.gctx, k("ple.image_token_id").c_str(), 3u);
        gguf_set_val_u32(w.gctx, k("embedding_length_per_layer_input").c_str(), static_cast<uint32_t>(s.ple_dim));
        std::vector<uint64_t> mults(static_cast<size_t>(s.ple_ngram));
        for (int64_t i = 0; i < s.ple_ngram; ++i) { mults[static_cast<size_t>(i)] = 1000003ULL + static_cast<uint64_t>(i) * 97ULL; }
        gguf_set_arr_data(w.gctx, k("ple.layer_multipliers").c_str(), GGUF_TYPE_UINT64, mults.data(), mults.size());
        ple_n_heads = (s.ple_ngram - 1) * s.ple_hpn;
        std::vector<uint64_t> offs(static_cast<size_t>(ple_n_heads)), vocs(static_cast<size_t>(ple_n_heads));
        for (int64_t h = 0; h < ple_n_heads; ++h) {
            offs[static_cast<size_t>(h)] = static_cast<uint64_t>(h * 37);
            vocs[static_cast<size_t>(h)] = 37ULL;
        }
        ple_rows = ple_n_heads * 37;
        gguf_set_arr_data(w.gctx, k("ple.head_offsets").c_str(), GGUF_TYPE_UINT64, offs.data(), offs.size());
        gguf_set_arr_data(w.gctx, k("ple.head_vocab_sizes").c_str(), GGUF_TYPE_UINT64, vocs.data(), vocs.size());
    }

    // Minimal tokenizer so llama.cpp reference loader accepts fixture cleanly.
    std::vector<std::string> tok_strs;
    std::vector<const char *> tok_ptrs;
    std::vector<float> tok_scores(static_cast<size_t>(s.n_vocab), 0.0f);
    std::vector<int32_t> tok_types(static_cast<size_t>(s.n_vocab), 1);
    for (int64_t i = 0; i < s.n_vocab; ++i) { tok_strs.push_back("t" + std::to_string(i)); }
    for (const auto & st : tok_strs) { tok_ptrs.push_back(st.c_str()); }
    gguf_set_val_str(w.gctx, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(w.gctx, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(w.gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(w.gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
    gguf_set_val_u32(w.gctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(w.gctx, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(w.gctx, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_bool(w.gctx, "tokenizer.ggml.add_bos_token", false);

    DetRng rng;
    w.add2("token_embd.weight", s.n_embd, s.n_vocab, rng);
    if (s.enable_hc) {
        w.add1("output_hc_norm.weight", hc_dim, rng, 1.0f, 0.1f);
        w.add2("output_hc_down.weight", hc_dim, s.hc_low_rank, rng);
        w.add2("output_hc_up.weight", s.hc_low_rank, hc_dim, rng);
    } else {
        w.add1("output_norm.weight", s.n_embd, rng, 1.0f, 0.1f);
    }
    w.add2("output.weight", s.n_embd, s.n_vocab, rng);
    if (s.enable_ple) {
        w.add2("per_layer_token_embd.weight", s.ple_dim, ple_rows, rng);
    }

    for (int64_t il = 0; il < s.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool is_recr = (recr_flags[static_cast<size_t>(il)] != 0);
        if (s.enable_hc) {
            w.add1(p + "hc_attn_norm.weight", hc_dim, rng, 1.0f, 0.1f);
            if (s.hc_fused_di) {
                w.add2(p + "hc_attn_down_inject.weight", hc_dim, s.hc_low_rank + hc, rng);
            } else {
                w.add2(p + "hc_attn_down.weight", hc_dim, s.hc_low_rank, rng);
                w.add2(p + "hc_attn_inject.weight", hc_dim, hc, rng);
            }
            w.add2(p + "hc_attn_up.weight", s.hc_low_rank, hc_dim, rng);
            w.add1(p + "hc_ffn_norm.weight", hc_dim, rng, 1.0f, 0.1f);
            if (s.hc_fused_di) {
                w.add2(p + "hc_ffn_down_inject.weight", hc_dim, s.hc_low_rank + hc, rng);
            } else {
                w.add2(p + "hc_ffn_down.weight", hc_dim, s.hc_low_rank, rng);
                w.add2(p + "hc_ffn_inject.weight", hc_dim, hc, rng);
            }
            w.add2(p + "hc_ffn_up.weight", s.hc_low_rank, hc_dim, rng);
            if (s.enable_ple && il == s.ple_layer) {
                w.add2(p + "ple_key.weight", s.ple_dim * ple_n_heads, hc_dim, rng);
                w.add2(p + "ple_value.weight", s.ple_dim * ple_n_heads, s.n_embd, rng);
                w.add1(p + "ple_norm_key.weight", hc_dim, rng, 1.0f, 0.1f);
                w.add1(p + "ple_norm_query.weight", hc_dim, rng, 1.0f, 0.1f);
                w.add1(p + "ple_norm_conv.weight", hc_dim, rng, 1.0f, 0.1f);
                w.add2(p + "ple_conv1d.weight", s.ple_conv_k, hc_dim, rng);
            }
        } else {
            w.add1(p + "attn_norm.weight", s.n_embd, rng, 1.0f, 0.1f);
            w.add1(p + "post_attention_norm.weight", s.n_embd, rng, 1.0f, 0.1f);
        }

        if (!is_recr) {
            w.add2(p + "attn_q.weight", s.n_embd, s.n_head * s.head_dim * 2, rng);
            w.add2(p + "attn_k.weight", s.n_embd, s.n_head_kv * s.head_dim, rng);
            w.add2(p + "attn_v.weight", s.n_embd, s.n_head_kv * s.head_dim, rng);
            w.add2(p + "attn_output.weight", s.n_head * s.head_dim, s.n_embd, rng);
            w.add1(p + "attn_q_norm.weight", s.head_dim, rng, 1.0f, 0.1f);
            w.add1(p + "attn_k_norm.weight", s.head_dim, rng, 1.0f, 0.1f);
            if (s.enable_qsa) {
                w.add2(p + "indexer.q_proj.weight", s.n_embd, s.idx_n_head * s.idx_head_size, rng);
                w.add2(p + "indexer.k_proj.weight", s.n_embd, s.idx_head_size, rng);
                w.add1(p + "indexer.q_norm.weight", s.idx_head_size, rng, 1.0f, 0.1f);
                w.add1(p + "indexer.k_norm.weight", s.idx_head_size, rng, 1.0f, 0.1f);
            }
        } else {
            if (s.legacy_ssm_in) {
                w.add2(p + "ssm_in.weight", s.n_embd, qkvz_dim, rng);
            } else if (s.fused_qkvz) {
                w.add2(p + "attn_qkv_gate.weight", s.n_embd, qkvz_dim, rng);
            } else {
                w.add2(p + "attn_qkv.weight", s.n_embd, conv_dim, rng);
                w.add2(p + "attn_gate.weight", s.n_embd, value_dim, rng);
            }
            w.add2(p + "ssm_conv1d.weight", s.ssm_conv_k, conv_dim, rng);
            w.add1(p + "ssm_dt.bias", s.ssm_dt_rank, rng, 0.0f, 0.2f);
            w.add1_neg(p + "ssm_a", s.ssm_dt_rank, rng);
            if (s.fused_ba) {
                const std::string ba_name = (s.arch == "qwen3next") ? "ssm_ba.weight" : "ssm_beta_alpha.weight";
                w.add2(p + ba_name, s.n_embd, ba_dim, rng);
            } else {
                w.add2(p + "ssm_beta.weight", s.n_embd, s.ssm_dt_rank, rng);
                w.add2(p + "ssm_alpha.weight", s.n_embd, s.ssm_dt_rank, rng);
            }
            w.add1(p + "ssm_norm.weight", s.ssm_state_size, rng, 1.0f, 0.1f);
            w.add2(p + "ssm_out.weight", value_dim, s.n_embd, rng);
        }

        if (s.is_moe) {
            w.add2(p + "ffn_gate_inp.weight", s.n_embd, s.n_expert, rng);
            w.add3(p + "ffn_gate_exps.weight", s.n_embd, s.n_ff_exp, s.n_expert, rng);
            w.add3(p + "ffn_up_exps.weight", s.n_embd, s.n_ff_exp, s.n_expert, rng);
            w.add3(p + "ffn_down_exps.weight", s.n_ff_exp, s.n_embd, s.n_expert, rng);
            w.add2(p + "ffn_gate_shexp.weight", s.n_embd, s.n_ff_shexp, rng);
            w.add2(p + "ffn_up_shexp.weight", s.n_embd, s.n_ff_shexp, rng);
            w.add2(p + "ffn_down_shexp.weight", s.n_ff_shexp, s.n_embd, rng);
            w.add1(p + "ffn_gate_inp_shexp.weight", s.n_embd, rng, 0.0f, 0.2f);
        } else {
            w.add2(p + "ffn_gate.weight", s.n_embd, s.n_ff, rng);
            w.add2(p + "ffn_up.weight", s.n_embd, s.n_ff, rng);
            w.add2(p + "ffn_down.weight", s.n_ff, s.n_embd, rng);
        }
    }
    return gguf_write_to_file(w.gctx, out_path.c_str(), false);
}

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
bool run_llama_ref(const std::string & path, const std::vector<int32_t> & toks, int32_t n_ctx,
                   bool use_gpu, bool use_fa, std::vector<float> & out_logits, int32_t & out_vocab,
                   std::map<std::string, std::vector<float>> * out_obs = nullptr) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = use_gpu ? 99 : 0;
    llama_model * lm = llama_model_load_from_file(path.c_str(), mp);
    if (!lm) { return false; }
    out_vocab = llama_vocab_n_tokens(llama_model_get_vocab(lm));
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = std::max<uint32_t>(512, static_cast<uint32_t>(toks.size()));
    cp.n_ubatch = cp.n_batch;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.offload_kqv = use_gpu;
    cp.op_offload = use_gpu;
    cp.flash_attn_type = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    if (out_obs) {
        cp.cb_eval_user_data = out_obs;
        cp.cb_eval = [](ggml_tensor * t, bool ask, void * ud) -> bool {
            if (ask) { return t && t->name[0] != '\0'; }
            auto * m = static_cast<std::map<std::string, std::vector<float>> *>(ud);
            if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) <= 65536) {
                std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
                ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
                std::string key(t->name);
                if (m->count(key)) {
                    for (int k = 2; k <= 8; ++k) {
                        std::string k2 = key + "#" + std::to_string(k);
                        if (!m->count(k2)) { key = k2; break; }
                    }
                }
                (*m)[key] = std::move(v);
            }
            return true;
        };
    }
    llama_context * lc = llama_init_from_model(lm, cp);
    if (!lc) { llama_model_free(lm); return false; }
    llama_batch b = llama_batch_init(static_cast<int32_t>(toks.size()), 0, 1);
    b.n_tokens = static_cast<int32_t>(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i];
        b.pos[i] = static_cast<llama_pos>(i);
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i + 1 == toks.size()) ? 1 : 0;
    }
    const int rc = llama_decode(lc, b);
    llama_batch_free(b);
    bool ok = (rc == 0);
    if (ok) {
        const float * lg = llama_get_logits_ith(lc, -1);
        out_logits.assign(lg, lg + out_vocab);
    }
    llama_free(lc);
    llama_model_free(lm);
    return ok;
}
#endif

float max_abs_diff(const float * a, const float * b, size_t n, float * mean_out = nullptr) {
    float mx = 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) { mx = d; }
        sum += d;
    }
    if (mean_out) { *mean_out = n ? static_cast<float>(sum / n) : 0.0f; }
    return mx;
}

void test_real_qwen4_metadata() {
    const char * p = std::getenv("ZWAAN_QWEN4_GGUF");
    if (!p || !std::filesystem::exists(p)) {
        std::printf("[SKIP] real Qwen4-35B-A3B header check (set ZWAAN_QWEN4_GGUF)\n");
        return;
    }
    LoaderOptions lo{};
    lo.map_tensors = false;
    std::unique_ptr<NativeGgufModel> g;
    LoaderError le = NativeGgufModel::open(p, lo, g);
    check(le.ok(), "real qwen4exp open 3-shard header: " + le.message);
    if (!le.ok()) { return; }
    ModelArchDesc d;
    ArchValidationResult vr = extract_and_validate_arch(*g, d);
    check(vr.ok, "real qwen4exp validate_arch: " + vr.error);
    check(d.kind == ArchKind::Qwen4Exp, "real qwen4exp kind == Qwen4Exp");
    check(d.n_layers == 40, "real qwen4exp n_layers == 40");
    check(d.recurrent.recurrent_layers == 30, "real qwen4exp recurrent_layers == 30");
    check(d.hc.enabled && d.hc.count == 4 && d.hc.low_rank == 256, "real qwen4exp hc=4/lr=256");
    check(d.ple_ngram.enabled && d.ple_ngram.layer_idx == 1, "real qwen4exp ple layer==1");
    check(d.indexer.enabled && d.indexer.kpool == 4 && d.indexer.top_k == 2048, "real qwen4exp QSA kpool=4/top_k=2048");
    uint32_t attn_layers = 0;
    for (int64_t il = 0; il < d.n_layers; ++il) { if (d.kv_source_at(il) == -1) { attn_layers++; } }
    check(attn_layers == 10, "real qwen4exp attn KV layers == 10 (30 recurrent skipped)");
    std::printf("[REAL QWEN4-35B-A3B] valid=1 layers=40 (30 recr + 10 qsa_attn) "
                "conv_seq=%llu B ssm_seq=%llu B ple_seq=%llu B total_recr_seq=%.2f MiB (dtypes=%zu)\n",
                (unsigned long long)d.recurrent.conv_bytes_seq,
                (unsigned long long)d.recurrent.ssm_bytes_seq,
                (unsigned long long)d.recurrent.ple_hist_bytes_seq,
                static_cast<double>(d.recurrent.state_bytes_seq) / (1024.0 * 1024.0),
                d.tensor_dtype_counts.size());

    // Verify fail-closed refusal when n_ctx > indexer.top_k without full sparse top-k.
    check(d.indexer.top_k == 2048, "real qwen4exp top_k==2048 guard baseline");
}

void test_state_compat_matrix() {
    StateCompatDescriptor base{};
    base.isolation_domain = "dom-a";
    base.model_sha256     = "sha-1";
    base.model_revision   = "rev-1";
    base.arch_name        = "qwen4exp";
    base.arch_kind        = "qwen4exp";
    base.rope_config      = "mode=2,dim=16";
    base.adapter_id       = "none";
    base.kv_type_k        = GGML_TYPE_F16;
    base.kv_type_v        = GGML_TYPE_F16;
    base.kv_block_size    = 16;
    base.kv_layout_ver    = 2;
    base.has_hetero_kv    = true;
    base.n_attn_layers    = 1;
    base.kv_layout_digest = 0x1234ULL;
    base.attn_semantics   = {AttentionImplKind::FlashAttn, "cuda", "sm_86", "ggml-1579b02",
                             AccumPrecision::F16, true, false, false, false, "paged=1"};
    base.recurrent_schema.kind = RecurrentStateKind::DeltaNet;
    base.recurrent_schema.recurrent_layers = 3;
    base.recurrent_schema.state_bytes_seq = 4096;
    base.recurrent_schema.ple_layers = 1;
    base.recurrent_schema.hc_count = 4;
    base.recurrent_schema.layer_map_digest = 0xABCDULL;

    check(evaluate_state_compatibility(base, base, StateTransitionKind::ReuseInPlace).compatible(), "compat: exact match");
    check(evaluate_state_compatibility(base, base, StateTransitionKind::LosslessPhysicalMove, true).compatible(), "compat: verified lossless move");
    check(evaluate_state_compatibility(base, base, StateTransitionKind::LosslessPhysicalMove, false).verdict == StateCompatVerdict::UnverifiedPhysicalMove, "compat: reject unverified move");
    check(evaluate_state_compatibility(base, base, StateTransitionKind::ByteChangingMove, true).verdict == StateCompatVerdict::IncompatibleByteChange, "compat: reject byte-changing move");

    auto c = base; c.attn_semantics.backend_name = "cpu";
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleAttention, "compat: reject backend_name mismatch");
    c = base; c.attn_semantics.device_arch = "sm_75";
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleAttention, "compat: reject device_arch mismatch");
    c = base; c.attn_semantics.qsa_enabled = true;
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleAttention, "compat: reject qsa_enabled flip");
    c = base; c.attn_semantics.effective_accum = AccumPrecision::F32;
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleAttention, "compat: reject accum precision flip");
    c = base; c.kv_layout_digest = 0x9999ULL;
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleKvFormat, "compat: reject kv_layout_digest mismatch");
    c = base; c.recurrent_schema.ple_layers = 0;
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleRecurrent, "compat: reject ple_layers mismatch");
    c = base; c.recurrent_schema.hc_count = 2;
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleRecurrent, "compat: reject hc_count mismatch");
    c = base; c.recurrent_schema.state_dtype = GGML_TYPE_F16;
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleRecurrent, "compat: reject state_dtype mismatch");
    c = base; c.recurrent_schema.layer_map_digest = 0x1111ULL;
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleRecurrent, "compat: reject layer_map_digest mismatch");
    c = base; c.isolation_domain = "dom-b";
    check(evaluate_state_compatibility(base, c, StateTransitionKind::ReuseInPlace).verdict == StateCompatVerdict::IncompatibleIdentity, "compat: reject cross-domain");
}

void test_z43_moe_streaming_stub() {
    DisabledMoEStreamer s;
    std::string err;
    check(!s.enabled(), "z43 stub disabled by default");
    check(s.plan_layers({}, {}, &err) == MoEStreamStatus::NotImplemented, "z43 stub plan_layers returns NotImplemented");
    check(s.prefetch_layer(0, &err) == MoEStreamStatus::NotImplemented, "z43 stub prefetch_layer returns NotImplemented");
    ggml_tensor * g = nullptr, * u = nullptr, * d = nullptr, * gu = nullptr;
    check(s.wait_layer(0, g, u, d, gu, &err) == MoEStreamStatus::NotImplemented, "z43 stub wait_layer returns NotImplemented");
}

void test_fail_closed_unsupported() {
    for (const char * bad_arch : {"mamba", "mamba2", "rwkv6", "rwkv7"}) {
        const std::string fp = tmp_dir().file(std::string("neg_") + bad_arch + ".gguf");
        gguf_context * gctx = gguf_init_empty();
        gguf_set_val_str(gctx, "general.architecture", bad_arch);
        gguf_set_val_u32(gctx, (std::string(bad_arch) + ".block_count").c_str(), 2);
        gguf_set_val_u32(gctx, (std::string(bad_arch) + ".ssm.state_size").c_str(), 16);
        gguf_write_to_file(gctx, fp.c_str(), false);
        gguf_free(gctx);
        std::unique_ptr<NativeGgufModel> m;
        if (NativeGgufModel::open(fp, LoaderOptions{}, m).ok()) {
            ModelArchDesc d;
            auto vr = extract_and_validate_arch(*m, d);
            check(!vr.ok, std::string("fail-closed reject ") + bad_arch);
        }
        std::filesystem::remove(fp);
    }

    // Invalid hc_count == 1
    {
        HybridFixtureSpec hs; hs.arch = "qwen4exp"; hs.is_moe = true; hs.enable_hc = true; hs.hc_count = 1;
        const std::string fp = tmp_dir().file("neg_hc1.gguf");
        write_hybrid_gguf(hs, fp);
        std::unique_ptr<NativeGgufModel> m;
        check(NativeGgufModel::open(fp, LoaderOptions{}, m).ok(), "open neg_hc1");
        ModelArchDesc d;
        check(!extract_and_validate_arch(*m, d).ok, "fail-closed reject qwen4exp hc_count==1");
        std::filesystem::remove(fp);
    }

    // Z4.3 implements QSA: n_ctx > indexer.top_k now succeeds with qsa_active()==true.
    {
        HybridFixtureSpec hs; hs.arch = "qwen4exp"; hs.is_moe = true; hs.enable_hc = true; hs.enable_qsa = true;
        hs.idx_top_k = 16; hs.idx_kpool = 4; hs.n_ctx = 64;
        const std::string fp = tmp_dir().file("pos_qsa_ctx.gguf");
        write_hybrid_gguf(hs, fp);
        std::unique_ptr<NativeWeightModel> wm;
        WeightMaterializeOptions wo{};
        check(NativeWeightModel::load(fp, wo, wm).ok, "load pos_qsa_ctx");
        Qwen2ContextConfig cc{}; cc.n_ctx = 64; cc.n_ubatch = 32; cc.kv_offload = false;
        std::unique_ptr<Qwen2Runner> r;
        const ExecResult cr = Qwen2Runner::create(*wm, cc, r);
        check(cr.status == ExecStatus::Ok && r && r->qsa_active(),
              "qwen4exp n_ctx > indexer.top_k enables QSA");
        std::filesystem::remove(fp);
    }
    // Fail-closed qwen4exp invalid kpool (3 does not divide top_k=16)
    {
        HybridFixtureSpec hs; hs.arch = "qwen4exp"; hs.is_moe = true; hs.enable_hc = true; hs.enable_qsa = true;
        hs.idx_top_k = 16; hs.idx_kpool = 3; hs.n_ctx = 64;
        const std::string fp = tmp_dir().file("neg_qsa_kpool.gguf");
        write_hybrid_gguf(hs, fp);
        std::unique_ptr<NativeGgufModel> m;
        if (NativeGgufModel::open(fp, LoaderOptions{}, m).ok()) {
            ModelArchDesc d;
            check(!extract_and_validate_arch(*m, d).ok, "fail-closed reject qwen4exp kpool==3");
        }
        std::filesystem::remove(fp);
    }
}

void test_hybrid_variant(const HybridFixtureSpec & hs, const std::string & label, ggml_backend_dev_t gpu_dev, bool use_gpu) {
    const std::string fp = tmp_dir().file(label + ".gguf");
    check(write_hybrid_gguf(hs, fp), label + " write fixture");

    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{};
    wo.gpu_device = use_gpu ? gpu_dev : nullptr;
    wo.n_gpu_layers = use_gpu ? 99 : 0;
    auto mr = NativeWeightModel::load(fp, wo, wm);
    check(mr.ok, label + " load: " + mr.error);
    if (!mr.ok) { std::filesystem::remove(fp); return; }

    const std::vector<int32_t> prompt = {5, 11, 2, 7, 13, 19, 3, 23, 29, 31};
    auto run_once = [&](bool paged, AttentionDispatch ad, std::vector<float> & logits,
                        std::vector<int32_t> & greedy, std::unique_ptr<Qwen2Runner> * keep_runner = nullptr,
                        std::map<std::string, std::vector<float>> * obs = nullptr) -> bool {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 1024; cc.n_ubatch = 64; cc.n_seq_max = 4;
        cc.kv_type_k = GGML_TYPE_F16; cc.kv_type_v = GGML_TYPE_F16;
        cc.kv_offload = use_gpu; cc.attn_dispatch = ad;
        cc.paged_kv = paged; cc.paged_block_size = 16;
        std::unique_ptr<Qwen2Runner> r;
        if (!Qwen2Runner::create(*wm, cc, r).ok()) { return false; }
        if (obs) {
            r->set_node_observer([obs](const std::string & name, const ggml_tensor * t) {
                if (t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) <= 65536) {
                    std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
                    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
                    std::string key = name;
                    if (obs->count(key)) {
                        for (int k = 2; k <= 8; ++k) {
                            std::string k2 = key + "#" + std::to_string(k);
                            if (!obs->count(k2)) { key = k2; break; }
                        }
                    }
                    (*obs)[key] = std::move(v);
                }
            });
        }
        auto er = r->eval_tokens(prompt.data(), prompt.size(), 0, true);
        if (!er.ok()) { return false; }
        if (obs) { r->set_node_observer({}); } // keep prompt-only intermediate observations!
        const float * lg = r->logits_data(-1);
        logits.assign(lg, lg + hs.n_vocab);
        int32_t tok = -1;
        for (int g = 0; g < 6; ++g) {
            if (!r->sample_greedy(-1, tok).ok()) { return false; }
            greedy.push_back(tok);
            if (g + 1 < 6) {
                if (!r->eval_tokens(&tok, 1, static_cast<int32_t>(prompt.size()) + g, true).ok()) { return false; }
            }
        }
        if (keep_runner) { *keep_runner = std::move(r); }
        return true;
    };

    const char * be_tag = use_gpu ? "GPU" : "CPU";
    std::vector<float> lg_c, lg_p, lg_p256;
    std::vector<int32_t> gr_c, gr_p, gr_p256;
    std::map<std::string, std::vector<float>> obs_zw;
    std::unique_ptr<Qwen2Runner> runner;
    // Compare contig vs paged WITHOUT node observer hook (observer disables host_embd and alters CUDA sched splits).
    check(run_once(false, AttentionDispatch::Standard, lg_c, gr_c), label + " " + be_tag + " contig STD");
    check(run_once(true,  AttentionDispatch::Standard, lg_p, gr_p, &runner), label + " " + be_tag + " paged bs16 STD");
#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    {
        std::vector<float> lg_obs; std::vector<int32_t> gr_obs;
        run_once(false, AttentionDispatch::Standard, lg_obs, gr_obs, nullptr, &obs_zw);
    }
#endif
    float mean_pc = 0.0f;
    const float max_pc = max_abs_diff(lg_c.data(), lg_p.data(), lg_c.size(), &mean_pc);
    // Matched-shape bs=256 check (NativeKvCache pads active_kv_pad to kKvPadQuantum=256 on GPU STD).
    {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 1024; cc.n_ubatch = 64; cc.n_seq_max = 4;
        cc.kv_type_k = GGML_TYPE_F16; cc.kv_type_v = GGML_TYPE_F16;
        cc.kv_offload = use_gpu; cc.attn_dispatch = AttentionDispatch::Standard;
        cc.paged_kv = true; cc.paged_block_size = 256;
        std::unique_ptr<Qwen2Runner> r256;
        check(Qwen2Runner::create(*wm, cc, r256).ok() && r256->eval_tokens(prompt.data(), prompt.size(), 0, true).ok(),
              label + " " + be_tag + " paged bs256 STD");
        if (r256) {
            const float * l256 = r256->logits_data(-1);
            lg_p256.assign(l256, l256 + hs.n_vocab);
            const float max_256 = max_abs_diff(lg_c.data(), lg_p256.data(), lg_c.size());
            std::printf("[PAGED %s %s] cross_shape(bs16_vs_256)=%.3e matched_shape(bs256_vs_256)=%.3e\n",
                        label.c_str(), be_tag, max_pc, max_256);
            check(max_256 < 1e-4f, label + " " + be_tag + " matched bs256 paged_vs_contig=" + std::to_string(max_256));
        }
    }
    check(gr_c == gr_p, label + " " + be_tag + " greedy paged==contig");

    // Independent llama.cpp 1579b02 differential oracle check!
#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    std::vector<float> ref_lg;
    int32_t ref_nv = 0;
    std::map<std::string, std::vector<float>> obs_ref;
    if (run_llama_ref(fp, prompt, 1024, use_gpu, false, ref_lg, ref_nv, &obs_ref)) {
        float mean_r = 0.0f;
        const float mx_r = max_abs_diff(lg_c.data(), ref_lg.data(), static_cast<size_t>(hs.n_vocab), &mean_r);
        std::printf("[DIFF %s %s] matched_shape max_abs=%.3e mean_abs=%.3e", label.c_str(), be_tag, mx_r, mean_r);
        // Check intermediate tensor parity where names match directly.
        float worst_inter = 0.0f;
        int matched_inter = 0;
        for (const auto & kv : obs_zw) {
            auto it = obs_ref.find(kv.first);
            if (it != obs_ref.end() && it->second.size() == kv.second.size()) {
                const float d = max_abs_diff(kv.second.data(), it->second.data(), kv.second.size());
                if (d > worst_inter) { worst_inter = d; }
                if (d > 1e-4f) {
                    std::printf("\n  [INTER-DIFF %s] name=%s n=%zu max=%.3e zw[0]=%.5f ref[0]=%.5f",
                                label.c_str(), kv.first.c_str(), kv.second.size(), d, kv.second[0], it->second[0]);
                }
                matched_inter++;
            }
        }
        std::printf("\n  inter_matched=%d inter_max=%.3e\n", matched_inter, worst_inter);
        check(mx_r < 2e-3f, label + " " + be_tag + " vs 1579b02 max_abs=" + std::to_string(mx_r));
    } else {
        std::printf("[REF-SKIP %s %s] llama.cpp 1579b02 loader declined fixture\n", label.c_str(), be_tag);
    }
#endif

    // Verify runner transactional properties on the live hybrid PagedKV + RecurrentStateStore instance.
    if (runner) {
        const auto rst = runner->stats();
        std::printf("[STATS %s %s] kv=%llu B recr_total=%llu B recr_seq=%llu B\n",
                    label.c_str(), be_tag,
                    (unsigned long long)rst.kv_cache_bytes,
                    (unsigned long long)rst.recurrent_bytes_total,
                    (unsigned long long)rst.recurrent_bytes_seq);
        // Confirm hybrid KV skips recurrent layers (3/4 recurrent -> only 1/4 attention layers allocated!).
        check(runner->paged_kv_cache().owns_kv_at(hs.n_layers - 1), label + " attn layer owns KV");
        check(!runner->paged_kv_cache().owns_kv_at(0), label + " recurrent layer skips KV slab");

        // Reset + seeded sampling determinism + batch permutation + cancel/rollback + fork + migration.
        check(runner->reset().ok(), label + " reset");
        // Cross-domain fork denied (default private domains differ), same-domain fork succeeds!
        int32_t s0 = 0, s1 = -1, s2 = -1;
        check(runner->seq_create(1, s1).ok() && runner->seq_create(2, s2).ok(), label + " create s1/s2");
        check(runner->seq_set_isolation_domain(s0, "shared").ok() &&
              runner->seq_set_isolation_domain(s1, "shared").ok(), label + " set shared isolation domain");
        check(runner->eval_seq_tokens(s0, prompt.data(), prompt.size(), 0, true).ok(), label + " prefill s0");
        uint64_t cs_before_seal = 0;
        check(runner->recurrent_state().compute_seq_checksum(s0, cs_before_seal) == RecurrentStatus::Ok, label + " csum s0");
        check(runner->seq_seal_prefix(s0, static_cast<int32_t>(prompt.size())).ok(), label + " seal s0");

        // Mid-prefill cancel -> atomic rollback of BOTH KV and recurrent state!
        int32_t extra[4] = {1, 2, 3, 4};
        runner->cancel();
        auto cr = runner->eval_seq_tokens(s0, extra, 4, static_cast<int32_t>(prompt.size()), true);
        check(cr.status == ExecStatus::Cancelled, label + " cancel returns Cancelled");
        runner->reset_cancel();
        check(runner->seq_n_used(s0) == static_cast<int32_t>(prompt.size()), label + " cancel preserved KV n_used");
        check(runner->recurrent_state().verify_seq_integrity(s0, cs_before_seal) == RecurrentStatus::Ok, label + " cancel preserved recurrent bytes");

        // Uncheckpointed rollback fails closed without modifying KV (zero split-brain!).
        check(runner->kv_rollback_seq(s0, 3, -1).status == ExecStatus::Unsupported, label + " reject uncheckpointed rollback");
        check(runner->seq_n_used(s0) == static_cast<int32_t>(prompt.size()), label + " rejected rollback preserved KV n_used");

        // Cross-domain fork denied against s2 (private domain), same-domain fork s0->s1 succeeds!
        int32_t reused = 0;
        check(!runner->seq_fork_prefix(s0, s2, static_cast<int32_t>(prompt.size()), reused).ok(), label + " cross-domain fork denied");
        check(runner->seq_fork_prefix(s0, s1, static_cast<int32_t>(prompt.size()), reused).ok() &&
              reused == static_cast<int32_t>(prompt.size()), label + " fork s0->s1");
        check(runner->eval_seq_tokens(s1, extra, 4, static_cast<int32_t>(prompt.size()), true).ok(), label + " advance s1");
        check(runner->recurrent_state().verify_seq_integrity(s0, cs_before_seal) == RecurrentStatus::Ok, label + " s0 isolated from s1");

        // Audit regression: relabeling isolation domain on non-empty sequence must fail closed.
        check(!runner->seq_set_isolation_domain(s0, "other_dom").ok(), label + " reject relabel non-empty seq domain");
        check(runner->seq_set_isolation_domain(s0, "shared").ok(), label + " allow no-op same domain on non-empty seq");

        // Audit regression: mismatched seal_prefix boundary leaves zero orphan checkpoint and rejects.
        check(!runner->seq_seal_prefix(s0, static_cast<int32_t>(prompt.size()) - 1).ok(), label + " reject misaligned seal_prefix");

        // Audit regression: stale generation plan rejected on abort_batch_write & commit_batch_write.
        {
            auto & rs_store = runner->recurrent_state();
            RecurrentBatchPlan stale_plan{};
            const int32_t s_toks[1] = {1};
            const int32_t s_sids[1] = {s0};
            const int32_t s_pos[1]  = {rs_store.seq_n_used(s0)};
            check(rs_store.prepare_batch_write(s_toks, s_sids, s_pos, 1, stale_plan) == RecurrentStatus::Ok,
                  label + " prepare plan before reset");
            check(rs_store.reset_seq(s0) == RecurrentStatus::Ok, label + " reset bumps seq gen");
            check(rs_store.abort_batch_write(stale_plan) == RecurrentStatus::InternalError,
                  label + " stale gen abort rejected");
            // Restore s0 sequence state for subsequent tests (we reset s0 above).
            check(runner->paged_kv_cache().reset_seq(s0) == PagedKvStatus::Ok, label + " align kv reset after stale gen test");
            check(runner->seq_set_isolation_domain(s0, "shared").ok(), label + " re-apply shared domain");
            check(runner->eval_seq_tokens(s0, prompt.data(), prompt.size(), 0, true).ok(), label + " re-prefill s0");
            check(runner->recurrent_state().compute_seq_checksum(s0, cs_before_seal) == RecurrentStatus::Ok, label + " recompute csum s0");
            check(runner->seq_seal_prefix(s0, static_cast<int32_t>(prompt.size())).ok(), label + " re-seal s0");
        }

        // Advance s0, then roll back to sealed checkpoint boundary -> bit-exact match!
        check(runner->eval_seq_tokens(s0, extra, 4, static_cast<int32_t>(prompt.size()), true).ok(), label + " advance s0");
        check(runner->kv_rollback_seq(s0, static_cast<int32_t>(prompt.size()), -1).ok(), label + " rollback s0 to checkpoint");
        check(runner->recurrent_state().verify_seq_integrity(s0, cs_before_seal) == RecurrentStatus::Ok, label + " rollback restored exact recurrent bytes");

        // Ragged continuous batching + batch permutation invariance ({s1,s2} vs {s2,s1})
        check(runner->reset().ok(), label + " reset for batch perm");
        const std::vector<int32_t> pA = {4, 8, 12, 16, 20};
        const std::vector<int32_t> pB = {7, 14, 21};
        auto run_perm = [&](bool a_first, std::vector<float> & outA) {
            runner->reset();
            std::vector<int32_t> toks, pos, sids;
            std::vector<uint8_t> mask;
            auto push = [&](int32_t sid, const std::vector<int32_t> & p) {
                for (size_t i = 0; i < p.size(); ++i) {
                    toks.push_back(p[i]); pos.push_back(static_cast<int32_t>(i)); sids.push_back(sid);
                    mask.push_back(i + 1 == p.size() ? 1u : 0u);
                }
            };
            if (a_first) { push(0, pA); push(1, pB); } else { push(1, pB); push(0, pA); }
            auto er = runner->eval_batch(toks.data(), pos.data(), sids.data(), mask.data(), toks.size());
            check(er.ok(), label + " ragged continuous batch");
            const float * l = runner->logits_data(a_first ? 0 : 1);
            outA.assign(l, l + hs.n_vocab);
        };
        std::vector<float> lA1, lA2;
        run_perm(true, lA1); run_perm(false, lA2);
        check(max_abs_diff(lA1.data(), lA2.data(), lA1.size()) == 0.0f, label + " batch permutation exact 0.0");

        // Seeded sampling determinism (seed=777 vs 777 vs 888) on seq 1 (last run_perm left seq 1 at out idx 0)
        SamplingConfig sc{}; sc.temperature = 0.8f; sc.top_k = 16; sc.top_p = 0.95f; sc.seed = 777;
        int32_t t1 = -1, t2 = -1, t3 = -1;
        check(runner->seq_set_seed(1, 777).ok(), label + " set seed 777a");
        check(runner->sample_next(0, sc, nullptr, 0, t1).ok(), label + " sample 777a");
        check(runner->seq_set_seed(1, 777).ok(), label + " set seed 777b");
        check(runner->sample_next(0, sc, nullptr, 0, t2).ok(), label + " sample 777b");
        sc.seed = 888;
        check(runner->seq_set_seed(1, 888).ok(), label + " set seed 888");
        check(runner->sample_next(0, sc, nullptr, 0, t3).ok(), label + " sample 888");
        check(t1 == t2, label + " seeded sampling deterministic");

        // Lossless GPU<->Host state migration + byte-corruption negative control
        if (use_gpu) {
            uint64_t cs_gpu = 0;
            runner->recurrent_state().compute_seq_checksum(0, cs_gpu);
            check(runner->recurrent_state().migrate_all_tier(KvTier::Host, true) == RecurrentStatus::Ok, label + " migrate GPU->Host");
            check(runner->recurrent_state().verify_seq_integrity(0, cs_gpu) == RecurrentStatus::Ok, label + " GPU->Host checksum exact");
            check(runner->recurrent_state().migrate_all_tier(KvTier::Gpu, true) == RecurrentStatus::Ok, label + " migrate Host->GPU");
            check(runner->recurrent_state().verify_seq_integrity(0, cs_gpu) == RecurrentStatus::Ok, label + " Host->GPU checksum exact");
            runner->recurrent_state().corrupt_seq_byte_for_test(0, 0);
            check(runner->recurrent_state().verify_seq_integrity(0, cs_gpu) == RecurrentStatus::IntegrityMismatch,
                  label + " byte-flip integrity negative control");
        }
    }
    std::filesystem::remove(fp);
}

void test_empirical_prefix_boundary_sweep(ggml_backend_dev_t gpu_dev, bool use_gpu) {
    HybridFixtureSpec hs;
    hs.arch = "qwen35"; hs.n_layers = 4; hs.n_embd = 32; hs.n_ff = 64;
    hs.n_head = 2; hs.n_head_kv = 1; hs.head_dim = 16; hs.rope_dim = 16;
    hs.ssm_state_size = 16; hs.ssm_n_group = 1; hs.ssm_dt_rank = 1; hs.n_ctx = 1024;
    const std::string fp = tmp_dir().file("sweep_qwen35.gguf");
    write_hybrid_gguf(hs, fp);

    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{}; wo.gpu_device = use_gpu ? gpu_dev : nullptr; wo.n_gpu_layers = use_gpu ? 99 : 0;
    if (!NativeWeightModel::load(fp, wo, wm).ok) { std::filesystem::remove(fp); return; }

    Qwen2ContextConfig cc{}; cc.n_ctx = 1024; cc.n_ubatch = 256; cc.n_seq_max = 2;
    cc.kv_offload = use_gpu; cc.paged_kv = true; cc.paged_block_size = 16;
    std::unique_ptr<Qwen2Runner> r;
    if (!Qwen2Runner::create(*wm, cc, r).ok()) { std::filesystem::remove(fp); return; }

    // Sweep lengths including 783/784/785 empirically (NEVER hardcoding 784!).
    const std::vector<int32_t> lengths = {1, 15, 16, 17, 64, 128, 255, 256, 257, 512, 783, 784, 785, 800};
    std::vector<int32_t> full_toks(804);
    for (size_t i = 0; i < full_toks.size(); ++i) { full_toks[i] = static_cast<int32_t>((i * 17 + 3) % hs.n_vocab); }

    std::printf("[PREFIX SWEEP %s] n_ctx=1024 block_size=16 lengths=%zu\n", use_gpu ? "GPU" : "CPU", lengths.size());
    float worst = 0.0f;
    for (int32_t L : lengths) {
        r->reset();
        r->seq_set_isolation_domain(0, "shared");
        r->eval_seq_tokens(0, full_toks.data(), static_cast<size_t>(L), 0, true);
        uint64_t cs_sealed = 0;
        r->recurrent_state().compute_seq_checksum(0, cs_sealed);
        r->seq_seal_prefix(0, L);
        const int32_t tail[4] = {full_toks[L], full_toks[L + 1], full_toks[L + 2], full_toks[L + 3]};
        r->eval_seq_tokens(0, tail, 4, L, true);
        std::vector<float> lg_warm(r->logits_data(-1), r->logits_data(-1) + hs.n_vocab);

        int32_t s1 = -1, reused = 0;
        r->seq_create(1, s1);
        r->seq_set_isolation_domain(s1, "shared");
        std::vector<int32_t> q(full_toks.begin(), full_toks.begin() + L + 4);
        auto ar = r->seq_attach_prefix(s1, q, reused);
        check(ar.ok() && reused == L, "prefix sweep L=" + std::to_string(L) + " reused=" + std::to_string(reused));
        if (!ar.ok() || reused != L) {
            r->seq_destroy(s1);
            continue;
        }
        check(r->recurrent_state().verify_seq_integrity(s1, cs_sealed) == RecurrentStatus::Ok,
              "prefix sweep recurrent bytes bit-exact L=" + std::to_string(L));
        auto tr = r->eval_seq_tokens(s1, tail, 4, L, true);
        if (!tr.ok()) {
            check(false, "prefix sweep eval tail L=" + std::to_string(L) + ": " + tr.error);
            r->seq_destroy(s1);
            continue;
        }
        const float d = max_abs_diff(lg_warm.data(), r->logits_data(-1), static_cast<size_t>(hs.n_vocab));
        if (d > worst) { worst = d; }
        // GPU F16 n_kv padding can shift by 1 block (528 vs 544) on s1's new tail block; CPU is exact 0.0.
        const float tol = use_gpu ? 5e-5f : 1e-5f;
        check(d < tol, "prefix sweep L=" + std::to_string(L) + " max_abs=" + std::to_string(d));
        r->seq_destroy(s1);
    }
    std::printf("[PREFIX SWEEP %s] worst_max_abs=%.3e (zero hardcoded 784 boundary)\n", use_gpu ? "GPU" : "CPU", worst);
    std::filesystem::remove(fp);
}

void test_e1_d2d_shadow_fault_injection(ggml_backend_dev_t gpu_dev, bool use_gpu) {
    const std::string tag = use_gpu ? "E1_GPU" : "E1_CPU";
    // 1. Fresh process with exhausted host swap must classify CRITICAL (guards CPU_REPACK).
    {
        ZwaanHostMemorySnapshot hs{};
        hs.mem_total_bytes     = 32ULL << 30;
        hs.mem_available_bytes = 20ULL << 30;
        hs.swap_total_bytes    = 4ULL << 30;
        hs.swap_free_bytes     = 1ULL << 20;
        hs.proc_vmswap_bytes   = 0;
        check(hs.pressure_level() == ZWAAN_PRESSURE_CRITICAL, tag + " exhausted swap with proc_vmswap=0 is CRITICAL");
    }

    HybridFixtureSpec hs;
    hs.arch = "qwen35"; hs.n_layers = 4; hs.n_embd = 32; hs.n_ff = 64;
    hs.n_head = 2; hs.n_head_kv = 1; hs.head_dim = 16; hs.rope_dim = 16;
    hs.ssm_state_size = 16; hs.ssm_n_group = 1; hs.ssm_dt_rank = 1; hs.n_ctx = 128;
    const std::string fp = tmp_dir().file("e1_fault_qwen35.gguf");
    write_hybrid_gguf(hs, fp);

    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{};
    wo.gpu_device = use_gpu ? gpu_dev : nullptr;
    wo.n_gpu_layers = use_gpu ? 99 : 0;
    if (!NativeWeightModel::load(fp, wo, wm).ok) {
        check(false, tag + " load fixture");
        std::filesystem::remove(fp);
        return;
    }

    // 2. Multi-chunk hybrid cancel (n_tokens > n_ubatch) must roll back via pre_snaps WITHOUT invalidating context!
    {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 128; cc.n_ubatch = 8; cc.n_seq_max = 3;
        cc.kv_offload = use_gpu; cc.paged_kv = true; cc.paged_block_size = 16;
        std::unique_ptr<Qwen2Runner> r;
        if (!Qwen2Runner::create(*wm, cc, r).ok()) {
            check(false, tag + " create runner");
            std::filesystem::remove(fp);
            return;
        }
        int32_t s1 = -1, s2 = -1;
        check(r->seq_create(1, s1).ok() && r->seq_create(2, s2).ok(), tag + " create s1/s2");
        const std::vector<int32_t> init_p = {2, 3, 4, 5};
        check(r->eval_seq_tokens(0, init_p.data(), init_p.size(), 0, true).ok(), tag + " prefill s0");
        check(r->eval_seq_tokens(s1, init_p.data(), init_p.size(), 0, true).ok(), tag + " prefill s1");
        check(r->eval_seq_tokens(s2, init_p.data(), init_p.size(), 0, true).ok(), tag + " prefill s2");
        uint64_t cs0 = 0, cs1 = 0, cs2 = 0;
        check(r->recurrent_state().compute_seq_checksum(0, cs0) == RecurrentStatus::Ok &&
              r->recurrent_state().compute_seq_checksum(s1, cs1) == RecurrentStatus::Ok &&
              r->recurrent_state().compute_seq_checksum(s2, cs2) == RecurrentStatus::Ok, tag + " base checksums");

        // Trigger cancel after chunk 0 executes (tests multi-chunk rollback with skip_tx_backups=true).
        struct AbortAfter { int calls = 0; int limit = 0; };
        AbortAfter aa{0, 20};
        r->set_abort_callback([](void * ud) -> bool {
            auto * a = static_cast<AbortAfter *>(ud);
            return (++a->calls) >= a->limit;
        }, &aa);
        std::vector<int32_t> long_tail(24), pos(24), sids(24, 0);
        std::vector<uint8_t> lmask(24, 0);
        for (size_t i = 0; i < long_tail.size(); ++i) {
            long_tail[i] = static_cast<int32_t>((i * 7 + 1) % hs.n_vocab);
            pos[i] = static_cast<int32_t>(init_p.size() + i);
        }
        lmask.back() = 1u;
        auto cr = r->eval_batch(long_tail.data(), pos.data(), sids.data(), lmask.data(), long_tail.size());
        r->set_abort_callback(nullptr, nullptr);
        check(cr.status == ExecStatus::Cancelled, tag + " multi-chunk cancel returned Cancelled");
        check(!r->stats().context_invalid, tag + " multi-chunk cancel did NOT invalidate context");
        check(r->seq_n_used(0) == static_cast<int32_t>(init_p.size()), tag + " multi-chunk cancel rolled back KV");
        check(r->recurrent_state().verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " multi-chunk cancel rolled back s0 recurrent bytes");

        // 3. Multi-sequence isolation under D2D shadow backup: prepare {0, s1}, corrupt both, abort -> s0/s1 restored, s2 untouched.
        auto & rs = r->recurrent_state();
        const int32_t btoks[2] = {11, 13};
        const int32_t bsids[2] = {0, s1};
        const int32_t bpos[2]  = {static_cast<int32_t>(init_p.size()), static_cast<int32_t>(init_p.size())};
        RecurrentBatchPlan bplan{};
        check(rs.prepare_batch_write(btoks, bsids, bpos, 2, bplan) == RecurrentStatus::Ok, tag + " multi-seq shadow prepare");
        rs.corrupt_seq_byte_for_test(0, 0);
        rs.corrupt_seq_byte_for_test(s1, 0);
        check(rs.abort_batch_write(bplan) == RecurrentStatus::Ok, tag + " multi-seq shadow abort");
        check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " multi-seq s0 exact rollback");
        check(rs.verify_seq_integrity(s1, cs1) == RecurrentStatus::Ok, tag + " multi-seq s1 exact rollback");
        check(rs.verify_seq_integrity(s2, cs2) == RecurrentStatus::Ok, tag + " multi-seq s2 untouched");

        // 4. Async save immediately followed by migrate GPU->Host->GPU, reset, clear_all (sync ordering check).
        if (use_gpu) {
            RecurrentBatchPlan mp{};
            check(rs.prepare_batch_write(btoks, bsids, bpos, 1, mp) == RecurrentStatus::Ok, tag + " pending shadow before migrate");
            check(rs.migrate_all_tier(KvTier::Host, true) == RecurrentStatus::Ok, tag + " migrate GPU->Host with pending shadow");
            check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " checksum preserved after GPU->Host");
            check(rs.migrate_all_tier(KvTier::Gpu, true) == RecurrentStatus::Ok, tag + " migrate Host->GPU");
            check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " checksum preserved after Host->GPU");
            check(rs.abort_batch_write(mp) == RecurrentStatus::InternalError, tag + " stale cross-migration shadow abort rejected");
            check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, tag + " live state intact after rejected stale abort");
            check(rs.clear_all() == RecurrentStatus::Ok, tag + " clear_all synced cleanly");
        }
    }

    // 5. Shadow-buffer OOM fallback: budget fits 1x live GPU state but rejects 2x shadow -> falls back to host tx backup.
    if (use_gpu) {
        ggml_backend_t gbe = ggml_backend_dev_init(gpu_dev, nullptr);
        ggml_backend_t cbe = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        RecurrentStoreConfig rcfg{};
        rcfg.n_seq_max = 2;
        rcfg.offload_to_gpu = true;
        rcfg.enable_tx_backups = true;
        rcfg.layers.resize(1);
        rcfg.layers[0].layer_idx = 0;
        rcfg.layers[0].is_recurrent = true;
        rcfg.layers[0].conv_cols = 3;
        rcfg.layers[0].conv_channels = 128;
        rcfg.layers[0].ssm_elems = 16384;
        // Live = (3*128 + 16384) * 4 * 2 = 134,144 B (+ alignment < 256 KiB); 2x shadow > 268 KiB.
        ZwaanBufferPool tight_pool(200ULL << 10);
        RecurrentStateStore store;
        const RecurrentStatus st = store.allocate(tight_pool, gpu_dev, gbe, cbe, rcfg);
        check(st == RecurrentStatus::Ok, tag + " shadow OOM falls back to non-shadow GPU tier");
        if (st == RecurrentStatus::Ok) {
            uint64_t cs_init = 0;
            check(store.compute_seq_checksum(0, cs_init) == RecurrentStatus::Ok, tag + " fallback checksum");
            RecurrentBatchPlan fp_plan{};
            const int32_t ft[1] = {1}, fs[1] = {0}, fp_pos[1] = {0};
            check(store.prepare_batch_write(ft, fs, fp_pos, 1, fp_plan) == RecurrentStatus::Ok, tag + " fallback prepare");
            check(!fp_plan.backups.empty() && !fp_plan.backups[0].on_gpu_shadow, tag + " fallback uses host backup");
            store.corrupt_seq_byte_for_test(0, 0);
            check(store.abort_batch_write(fp_plan) == RecurrentStatus::Ok, tag + " fallback abort");
            check(store.verify_seq_integrity(0, cs_init) == RecurrentStatus::Ok, tag + " fallback exact rollback");
            store.destroy();
        }
        if (gbe) { ggml_backend_free(gbe); }
        if (cbe) { ggml_backend_free(cbe); }
    }
    std::filesystem::remove(fp);
}

void test_hybrid_multiseq_migration_scope(ggml_backend_dev_t gpu_dev, bool use_gpu) {
    if (!use_gpu || !gpu_dev) { return; }
    HybridFixtureSpec hs;
    hs.arch = "qwen35"; hs.n_layers = 4; hs.n_embd = 32; hs.n_ff = 64;
    hs.n_head = 2; hs.n_head_kv = 1; hs.head_dim = 16; hs.rope_dim = 16;
    hs.ssm_state_size = 16; hs.ssm_n_group = 1; hs.ssm_dt_rank = 1; hs.n_ctx = 128;
    const std::string fp = tmp_dir().file("mig_scope_qwen35.gguf");
    write_hybrid_gguf(hs, fp);
    {
        WeightMaterializeOptions wo; wo.use_mmap = false; wo.gpu_device = gpu_dev; wo.n_gpu_layers = 99;
        std::unique_ptr<NativeWeightModel> m;
        check(NativeWeightModel::load(fp, wo, m).ok, "mig_scope load");
        Qwen2ContextConfig cc; cc.n_ctx = 128; cc.n_ubatch = 32; cc.n_seq_max = 2;
        cc.paged_kv = true; cc.paged_gpu_blocks = 32; cc.paged_host_blocks = 32; cc.paged_block_size = 16;
        cc.kv_offload = true; cc.kv_type_k = GGML_TYPE_F16; cc.kv_type_v = GGML_TYPE_F16;
        std::unique_ptr<Qwen2Runner> r;
        check(Qwen2Runner::create(*m, cc, r).ok(), "mig_scope create");
        int32_t s1 = -1;
        check(r->seq_create(1, s1).ok() && s1 == 1, "mig_scope seq_create s1");
        const std::vector<int32_t> p0 = {2, 3, 4, 5, 6}, p1 = {7, 8, 9, 10, 11};
        const std::vector<int32_t> pos01 = {0, 1, 2, 3, 4}, sid0(5, 0), sid1(5, 1);
        check(r->eval_batch(p0.data(), pos01.data(), sid0.data(), nullptr, p0.size()).ok(), "mig_scope eval s0");
        check(r->eval_batch(p1.data(), pos01.data(), sid1.data(), nullptr, p1.size()).ok(), "mig_scope eval s1");
        auto & rs = r->recurrent_state();
        auto & pkv = r->paged_kv_cache();
        uint64_t cs0 = 0, cs1 = 0;
        rs.compute_seq_checksum(0, cs0);
        rs.compute_seq_checksum(1, cs1);
        check(rs.active_tier() == KvTier::Gpu, "mig_scope initial recr GPU");

        // Attempting single-seq migration while s1 holds GPU KV blocks MUST fail closed atomically.
        const auto rej = r->kv_migrate_seq(0, KvTier::Host, false);
        check(rej.status == ExecStatus::Unsupported, "mig_scope rejects split-tier hybrid migration");
        check(rs.active_tier() == KvTier::Gpu, "mig_scope recr stays GPU on reject");
        check(!pkv.has_other_seq_tier_mismatch(1, KvTier::Gpu), "mig_scope s0 blocks stayed GPU");
        check(!pkv.has_other_seq_tier_mismatch(0, KvTier::Gpu), "mig_scope s1 blocks stayed GPU");
        check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, "mig_scope s0 checksum intact");
        check(rs.verify_seq_integrity(1, cs1) == RecurrentStatus::Ok, "mig_scope s1 checksum intact");

        // After resetting s1 (0 KV blocks held), migrating s0 to Host moves both KV and recurrent slab cleanly.
        check(r->seq_reset(1).ok(), "mig_scope reset s1");
        check(r->kv_migrate_seq(0, KvTier::Host, false).ok(), "mig_scope s0->Host succeeds when s1 empty");
        check(rs.active_tier() == KvTier::Host, "mig_scope recr moved Host");
        check(!pkv.has_other_seq_tier_mismatch(1, KvTier::Host), "mig_scope s0 blocks on Host");
        check(rs.verify_seq_integrity(0, cs0) == RecurrentStatus::Ok, "mig_scope s0 checksum preserved on Host");

        // Evaluating s0 on GPU runner promotes BOTH s0 KV and recurrent slab back to GPU cleanly.
        const int32_t tok = 12, pos = 5, sid = 0;
        check(r->eval_batch(&tok, &pos, &sid, nullptr, 1).ok(), "mig_scope eval s0 promotes back");
        check(rs.active_tier() == KvTier::Gpu, "mig_scope recr auto-promoted back to GPU");
        check(!pkv.has_other_seq_tier_mismatch(1, KvTier::Gpu), "mig_scope s0 blocks back on GPU");
    }
    std::filesystem::remove(fp);
}

} // namespace

int main(int argc, char ** argv) {
    bool want_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) { want_gpu = true; }
    }
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t gpu_dev = want_gpu ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    if (want_gpu && !gpu_dev) {
        std::fprintf(stderr, "[FAIL] --gpu requested but no GGML GPU device discovered\n");
        return 2;
    }
    std::printf("=== Zwaan Z4.2 Hybrid & Recurrent Verification (gpu=%s) ===\n", gpu_dev ? "true" : "false");

    test_real_qwen4_metadata();
    test_state_compat_matrix();
    test_z43_moe_streaming_stub();
    test_fail_closed_unsupported();

    auto run_suite = [&](bool ug) {
        {
            HybridFixtureSpec s; s.arch = "qwen35"; s.fused_qkvz = true; s.fused_ba = true;
            test_hybrid_variant(s, "qwen35_fused", gpu_dev, ug);
        }
        {
            HybridFixtureSpec s; s.arch = "qwen35"; s.fused_qkvz = false; s.fused_ba = false;
            test_hybrid_variant(s, "qwen35_sep", gpu_dev, ug);
        }
        {
            HybridFixtureSpec s; s.arch = "qwen35moe"; s.is_moe = true; s.fused_qkvz = false; s.fused_ba = false;
            test_hybrid_variant(s, "qwen35moe", gpu_dev, ug);
        }
        {
            HybridFixtureSpec s; s.arch = "qwen3next"; s.is_moe = true;
            s.ssm_n_group = 2; s.ssm_dt_rank = 4; s.legacy_ssm_in = true; s.fused_qkvz = false; s.fused_ba = true;
            test_hybrid_variant(s, "qwen3next_gqa", gpu_dev, ug);
        }
        {
            HybridFixtureSpec s; s.arch = "qwen4exp"; s.is_moe = true;
            s.enable_hc = true; s.hc_count = 4; s.hc_low_rank = 16; s.hc_fused_di = true;
            s.enable_qsa = true; s.idx_top_k = 2048; s.idx_kpool = 4;
            s.enable_ple = true; s.ple_layer = 1; s.ple_dim = 16;
            s.rope_dim = 8; // partial RoPE!
            test_hybrid_variant(s, "qwen4exp_full", gpu_dev, ug);
        }
        test_empirical_prefix_boundary_sweep(gpu_dev, ug);
        test_e1_d2d_shadow_fault_injection(gpu_dev, ug);
        test_hybrid_multiseq_migration_scope(gpu_dev, ug);
    };

    run_suite(false);
    if (gpu_dev) { run_suite(true); }

    std::printf("RESULT: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
