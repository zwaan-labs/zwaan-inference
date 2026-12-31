// Z10F Phase S0 Track S0-B — Hybrid Split-Tier Small-Batch Verify & UD3.5 ExpertCache Audit Suite.
//
// Tests REAL production MoESplitHybridExecutor::run_batch() (2 <= n_tokens <= 8) on CPU backend
// (CUDA_VISIBLE_DEVICES="", ASan/LSan/UBSan clean):
//   1. Fail-closed validation (uninit, n_tokens=1, n_tokens=9, out_ids OOB, missing token_ids/qsa_plan).
//   2. GDN + PLE-ngram (PleStorageTable) + HyperConn + QSA (kpool=2) + mixed-quant partial ExpertCache
//      parity (n_tokens = 2..6, overlap={false,true}) vs sequential run_token() AND monolithic Qwen2Runner:
//      tight max_abs < 1e-4, zero NaN/Inf, exact argmax, hidden_out_host, out_ids subset,
//      post-batch follow-up token causal state parity, and unique_hit_experts < hit_pairs proof.
//   3. GDN + gated full attention + MoE without HyperConn/PLE/QSA (qwen35moe, Q4_0 + Q8_0).
//   4. Unsloth Dynamic v3.5 mixed-quant ExpertCache audit (Q8_0/Q6_K/Q5_K/Q4_K/IQ4_XS/Q3_K/IQ3_XXS/IQ3_S/IQ2_XXS).
// Zero llama.cpp dependencies.

#include "zwaan_backend.h"
#include "zwaan_expert_cache.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_kv_cache.h"
#include "zwaan_moe_split_hybrid.h"
#include "zwaan_ple_storage.h"
#include "zwaan_qsa_ops.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_recurrent_state.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

using namespace zwaan::native;

static int g_saved_stderr_fd = -1;
#define ZB_CHECK(cond) do { \
    if (!(cond)) { \
        if (g_saved_stderr_fd >= 0) { std::fflush(stderr); (void)::dup2(g_saved_stderr_fd, STDERR_FILENO); } \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

struct ScopedTempDir {
    std::filesystem::path dir;
    ScopedTempDir() {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("zwaan_hyb_batch_" + std::to_string(static_cast<unsigned long long>(ns)));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    ~ScopedTempDir() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
    std::string file(const std::string & name) const { return (dir / name).string(); }
};

struct DetRng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    float next_f32(float amp) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const uint32_t v = static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 40);
        return (static_cast<float>(v & 0xFFFFFFu) / 8388608.0f - 1.0f) * amp;
    }
};

ggml_backend_dev_t find_cpu_dev() {
    ensure_ggml_backends_loaded();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) { return d; }
    }
    return nullptr;
}

bool type_has_quantizer(ggml_type t) {
    const auto * tr = ggml_get_type_traits(t);
    return tr && tr->from_float_ref;
}

void write_quant_3d(
        ggml_context * tc,
        gguf_context * gc,
        const std::string & name,
        ggml_type qt,
        int64_t ne0, int64_t ne1, int64_t ne2,
        DetRng & rng, float amp) {
    std::vector<float> src(static_cast<size_t>(ne0 * ne1 * ne2));
    for (float & v : src) { v = rng.next_f32(amp); }
    ggml_tensor * t = ggml_new_tensor_3d(tc, qt, ne0, ne1, ne2);
    ggml_set_name(t, name.c_str());
    const size_t row_b = ggml_row_size(qt, ne0);
    const auto * tr = ggml_get_type_traits(qt);
    ZB_CHECK(qt == GGML_TYPE_F32 || (tr && tr->from_float_ref));
    if (qt == GGML_TYPE_F32) {
        std::memcpy(t->data, src.data(), src.size() * sizeof(float));
    } else {
        ggml_quantize_init(qt);
        for (int64_t r = 0; r < ne1 * ne2; ++r) {
            tr->from_float_ref(src.data() + static_cast<size_t>(r * ne0),
                               static_cast<uint8_t *>(t->data) + static_cast<size_t>(r) * row_b,
                               ne0);
        }
    }
    gguf_add_tensor(gc, t);
}

void fill_causal_f32_mask(std::vector<float> & m, int32_t n_kv, int32_t nt, const int32_t * positions) {
    m.assign(static_cast<size_t>(n_kv) * static_cast<size_t>(nt), -std::numeric_limits<float>::infinity());
    for (int32_t i = 0; i < nt; ++i) {
        const int32_t p = positions[i];
        for (int32_t c = 0; c < n_kv; ++c) {
            if (c <= p) {
                m[static_cast<size_t>(i) * static_cast<size_t>(n_kv) + static_cast<size_t>(c)] = 0.0f;
            }
        }
    }
}

void dequant_embd_rows(const NativeWeightModel & model, const int32_t * toks, int32_t nt, std::vector<float> & out) {
    const ggml_tensor * te = model.tok_embd();
    ZB_CHECK(te && te->type == GGML_TYPE_F32 && te->data);
    const int64_t ne = model.arch().n_embd;
    out.resize(static_cast<size_t>(ne * nt));
    const float * base = static_cast<const float *>(te->data);
    for (int32_t i = 0; i < nt; ++i) {
        std::memcpy(out.data() + static_cast<size_t>(i * ne),
                    base + static_cast<size_t>(toks[i] * ne),
                    static_cast<size_t>(ne) * sizeof(float));
    }
}

std::string write_hybrid_batch_gguf(const std::string & path, bool qwen4_mode, int64_t n_ctx_train) {
    gguf_context * gc = gguf_init_empty();
    const std::string arch = qwen4_mode ? "qwen4exp" : "qwen35moe";
    const int64_t n_layers = qwen4_mode ? 4 : 2;
    const int64_t n_embd = 256; // multiple of 256 for K-quants
    const int64_t n_vocab = 64;
    const int64_t n_head = 4, n_kv_h = 2, hd = 64;
    const int64_t n_exp = 6, n_used = 2, n_ff_exp = 256;
    const int64_t ssm_d = 16, ssm_nv = 2, ssm_nk = 2, ssm_k = 4;
    const int64_t key_dim = ssm_d * ssm_nk;
    const int64_t val_dim = ssm_d * ssm_nv;
    const int64_t conv_dim = 2 * key_dim + val_dim;
    const int64_t hc = qwen4_mode ? 4 : 1;
    const int64_t hc_lr = 16;
    const int64_t hc_dim = n_embd * hc;
    const int64_t kpool = 2, idx_nh = 4, idx_dim = 16, top_k = 4;
    const int64_t ple_dim = 8, ple_ngram = 3, ple_hpn = 2, ple_k = 4, ple_rows = 256;
    const int64_t ple_nh = (ple_ngram - 1) * ple_hpn;

    gguf_set_val_str(gc, "general.architecture", arch.c_str());
    gguf_set_val_str(gc, "general.name", ("s0b-batch-" + arch).c_str());
    auto kv = [&](const char * suf) { return arch + "." + suf; };
    gguf_set_val_u32(gc, kv("block_count").c_str(), static_cast<uint32_t>(n_layers));
    gguf_set_val_u32(gc, kv("context_length").c_str(), static_cast<uint32_t>(n_ctx_train));
    gguf_set_val_u32(gc, kv("embedding_length").c_str(), static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(gc, kv("feed_forward_length").c_str(), static_cast<uint32_t>(n_ff_exp));
    gguf_set_val_u32(gc, kv("attention.head_count").c_str(), static_cast<uint32_t>(n_head));
    gguf_set_val_u32(gc, kv("attention.head_count_kv").c_str(), static_cast<uint32_t>(n_kv_h));
    gguf_set_val_u32(gc, kv("attention.key_length").c_str(), static_cast<uint32_t>(hd));
    gguf_set_val_u32(gc, kv("attention.value_length").c_str(), static_cast<uint32_t>(hd));
    gguf_set_val_f32(gc, kv("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_f32(gc, kv("rope.freq_base").c_str(), 10000.0f);
    const int64_t rope_dim = 16;
    gguf_set_val_u32(gc, kv("rope.dimension_count").c_str(), static_cast<uint32_t>(rope_dim));
    const uint32_t rsec[4] = {static_cast<uint32_t>(rope_dim / 4), static_cast<uint32_t>(rope_dim / 4), 0, 0};
    gguf_set_arr_data(gc, kv("rope.dimension_sections").c_str(), GGUF_TYPE_UINT32, rsec, 4);
    gguf_set_val_u32(gc, kv("vocab_size").c_str(), static_cast<uint32_t>(n_vocab));
    gguf_set_val_u32(gc, kv("expert_count").c_str(), static_cast<uint32_t>(n_exp));
    gguf_set_val_u32(gc, kv("expert_used_count").c_str(), static_cast<uint32_t>(n_used));
    gguf_set_val_u32(gc, kv("expert_feed_forward_length").c_str(), static_cast<uint32_t>(n_ff_exp));
    gguf_set_val_u32(gc, kv("expert_shared_feed_forward_length").c_str(), static_cast<uint32_t>(n_ff_exp));
    gguf_set_val_u32(gc, kv("ssm.conv_kernel").c_str(), static_cast<uint32_t>(ssm_k));
    gguf_set_val_u32(gc, kv("ssm.inner_size").c_str(), static_cast<uint32_t>(val_dim));
    gguf_set_val_u32(gc, kv("ssm.state_size").c_str(), static_cast<uint32_t>(ssm_d));
    gguf_set_val_u32(gc, kv("ssm.time_step_rank").c_str(), static_cast<uint32_t>(ssm_nv));
    gguf_set_val_u32(gc, kv("ssm.group_count").c_str(), static_cast<uint32_t>(ssm_nk));
    gguf_set_val_u32(gc, kv("full_attention_interval").c_str(), static_cast<uint32_t>(n_layers));

    std::vector<int8_t> rflags(static_cast<size_t>(n_layers), 0);
    std::vector<int32_t> cr(static_cast<size_t>(n_layers), 0);
    for (int64_t il = 0; il < n_layers; ++il) {
        const bool is_recr = (il + 1 < n_layers);
        rflags[static_cast<size_t>(il)] = is_recr ? 1 : 0;
        cr[static_cast<size_t>(il)] = (!is_recr && qwen4_mode) ? static_cast<int32_t>(kpool) : 0;
    }
    gguf_set_arr_data(gc, kv("attention.recurrent_layers").c_str(), GGUF_TYPE_BOOL, rflags.data(), rflags.size());
    if (qwen4_mode) {
        gguf_set_val_u32(gc, kv("hyper_connection.count").c_str(), static_cast<uint32_t>(hc));
        gguf_set_val_u32(gc, kv("hyper_connection.low_rank").c_str(), static_cast<uint32_t>(hc_lr));
        gguf_set_val_u32(gc, kv("attention.indexer.head_count").c_str(), static_cast<uint32_t>(idx_nh));
        gguf_set_val_u32(gc, kv("attention.indexer.key_length").c_str(), static_cast<uint32_t>(idx_dim));
        gguf_set_val_u32(gc, kv("attention.indexer.top_k").c_str(), static_cast<uint32_t>(top_k));
        gguf_set_arr_data(gc, kv("attention.compress_ratios").c_str(), GGUF_TYPE_INT32, cr.data(), cr.size());
        const int32_t ple_layers[1] = {1};
        const uint64_t ple_mult[3] = {1000003ULL, 1000033ULL, 1000037ULL};
        const uint64_t ple_off[4] = {0ULL, 64ULL, 128ULL, 192ULL};
        const uint64_t ple_vs[4] = {64ULL, 64ULL, 64ULL, 64ULL};
        gguf_set_arr_data(gc, kv("ple.layers").c_str(), GGUF_TYPE_INT32, ple_layers, 1);
        gguf_set_val_u32(gc, kv("ple.ngram_size").c_str(), static_cast<uint32_t>(ple_ngram));
        gguf_set_val_u32(gc, kv("ple.heads_per_ngram").c_str(), static_cast<uint32_t>(ple_hpn));
        gguf_set_val_u32(gc, kv("ple.conv_kernel").c_str(), static_cast<uint32_t>(ple_k));
        gguf_set_val_u32(gc, kv("embedding_length_per_layer").c_str(), static_cast<uint32_t>(ple_dim));
        gguf_set_val_u32(gc, kv("ple.eos_token_id").c_str(), 2);
        gguf_set_val_u32(gc, kv("ple.image_token_id").c_str(), 3);
        gguf_set_arr_data(gc, kv("ple.layer_multipliers").c_str(), GGUF_TYPE_UINT64, ple_mult, 3);
        gguf_set_arr_data(gc, kv("ple.head_offsets").c_str(), GGUF_TYPE_UINT64, ple_off, 4);
        gguf_set_arr_data(gc, kv("ple.head_vocab_sizes").c_str(), GGUF_TYPE_UINT64, ple_vs, 4);
    }

    std::vector<std::string> toks;
    std::vector<const char *> tptrs;
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> ttypes(n_vocab, 1);
    for (int i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
    for (const auto & s : toks) { tptrs.push_back(s.c_str()); }
    gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", tptrs.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), n_vocab);
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);

    ggml_context * tc = ggml_init({192ULL << 20, nullptr, false});
    ZB_CHECK(tc != nullptr);
    DetRng rng;
    rng.s = qwen4_mode ? 0x5157454e34ULL : 0x5157454e3335ULL;
    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne,
                       float amp = 0.05f, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = is_fill ? fill : rng.next_f32(amp); }
        gguf_add_tensor(gc, t);
    };

    add_f32("token_embd.weight", {n_embd, n_vocab}, 0.16f);
    add_f32("output.weight", {n_embd, n_vocab}, 0.10f);
    if (qwen4_mode) {
        add_f32("output_hc_norm.weight", {hc_dim}, 0.0f, 1.0f, true);
        add_f32("output_hc_down.weight", {hc_dim, hc_lr}, 0.04f);
        add_f32("output_hc_up.weight", {hc_lr, hc_dim}, 0.04f);
        add_f32("per_layer_token_embd.weight", {ple_dim, ple_rows}, 0.12f);
        add_f32("per_layer_token_embd.scale", {1}, 0.0f, 0.5f, true);
    } else {
        add_f32("output_norm.weight", {n_embd}, 0.0f, 1.0f, true);
    }

    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool is_recr = (rflags[static_cast<size_t>(il)] != 0);
        if (qwen4_mode) {
            add_f32(p + "hc_attn_norm.weight", {hc_dim}, 0.0f, 1.0f, true);
            add_f32(p + "hc_attn_down.weight", {hc_dim, hc_lr}, 0.04f);
            add_f32(p + "hc_attn_inject.weight", {hc_dim, hc}, 0.04f);
            add_f32(p + "hc_attn_up.weight", {hc_lr, hc_dim}, 0.04f);
            add_f32(p + "hc_ffn_norm.weight", {hc_dim}, 0.0f, 1.0f, true);
            add_f32(p + "hc_ffn_down_inject.weight", {hc_dim, hc_lr + hc}, 0.04f);
            add_f32(p + "hc_ffn_up.weight", {hc_lr, hc_dim}, 0.04f);
            if (il == 1) {
                const int64_t ple_in = ple_dim * ple_nh;
                add_f32(p + "ple_key.weight", {ple_in, hc_dim}, 0.04f);
                add_f32(p + "ple_value.weight", {ple_in, n_embd}, 0.04f);
                add_f32(p + "ple_norm_key.weight", {hc_dim}, 0.0f, 1.0f, true);
                add_f32(p + "ple_norm_query.weight", {hc_dim}, 0.0f, 1.0f, true);
                add_f32(p + "ple_norm_conv.weight", {hc_dim}, 0.0f, 1.0f, true);
                add_f32(p + "ple_conv1d.weight", {ple_k, hc_dim}, 0.04f);
            }
        } else {
            add_f32(p + "attn_norm.weight", {n_embd}, 0.0f, 1.0f, true);
            add_f32(p + "post_attention_norm.weight", {n_embd}, 0.0f, 1.0f, true);
        }
        if (is_recr) {
            add_f32(p + "attn_qkv_gate.weight", {n_embd, conv_dim + val_dim}, 0.04f);
            add_f32(p + "ssm_conv1d.weight", {ssm_k, conv_dim}, 0.04f);
            add_f32(p + "ssm_dt.bias", {ssm_nv}, 0.04f);
            add_f32(p + "ssm_a", {ssm_nv}, 0.0f, -0.5f, true);
            add_f32(p + "ssm_beta_alpha.weight", {n_embd, 2 * ssm_nv}, 0.04f);
            add_f32(p + "ssm_norm.weight", {ssm_d}, 0.0f, 1.0f, true);
            add_f32(p + "ssm_out.weight", {val_dim, n_embd}, 0.04f);
        } else {
            add_f32(p + "attn_q.weight", {n_embd, n_head * hd * 2}, 0.04f);
            add_f32(p + "attn_k.weight", {n_embd, n_kv_h * hd}, 0.04f);
            add_f32(p + "attn_v.weight", {n_embd, n_kv_h * hd}, 0.04f);
            add_f32(p + "attn_output.weight", {n_head * hd, n_embd}, 0.04f);
            add_f32(p + "attn_q_norm.weight", {hd}, 0.0f, 1.0f, true);
            add_f32(p + "attn_k_norm.weight", {hd}, 0.0f, 1.0f, true);
            if (qwen4_mode) {
                add_f32(p + "indexer.q_proj.weight", {n_embd, idx_nh * idx_dim}, 0.04f);
                add_f32(p + "indexer.k_proj.weight", {n_embd, idx_dim}, 0.04f);
                add_f32(p + "indexer.q_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
                add_f32(p + "indexer.k_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
            }
        }
        add_f32(p + "ffn_gate_inp.weight", {n_embd, n_exp}, 0.14f);
        // Distinct mixed-quant tuples across layers (exercises heterogeneous ExpertCache groups).
        ggml_type tg = GGML_TYPE_Q4_K, tu = GGML_TYPE_Q4_K, td = GGML_TYPE_Q5_K;
        if (qwen4_mode) {
            if (il == 0)      { tg = GGML_TYPE_Q4_K; tu = GGML_TYPE_Q4_K; td = GGML_TYPE_Q5_K; }
            else if (il == 1) { tg = GGML_TYPE_Q6_K; tu = GGML_TYPE_Q8_0; td = GGML_TYPE_Q4_K; }
            else if (il == 2) { tg = GGML_TYPE_Q3_K; tu = GGML_TYPE_Q4_K; td = GGML_TYPE_Q6_K; }
            else              { tg = GGML_TYPE_Q8_0; tu = GGML_TYPE_Q8_0; td = GGML_TYPE_Q8_0; }
        } else {
            if (il == 0)      { tg = GGML_TYPE_Q4_0; tu = GGML_TYPE_Q4_0; td = GGML_TYPE_Q4_0; }
            else              { tg = GGML_TYPE_Q8_0; tu = GGML_TYPE_Q8_0; td = GGML_TYPE_Q8_0; }
        }
        write_quant_3d(tc, gc, p + "ffn_gate_exps.weight", tg, n_embd, n_ff_exp, n_exp, rng, 0.05f);
        write_quant_3d(tc, gc, p + "ffn_up_exps.weight",   tu, n_embd, n_ff_exp, n_exp, rng, 0.05f);
        write_quant_3d(tc, gc, p + "ffn_down_exps.weight", td, n_ff_exp, n_embd, n_exp, rng, 0.05f);
        add_f32(p + "ffn_gate_shexp.weight", {n_embd, n_ff_exp}, 0.04f);
        add_f32(p + "ffn_up_shexp.weight",   {n_embd, n_ff_exp}, 0.04f);
        add_f32(p + "ffn_down_shexp.weight", {n_ff_exp, n_embd}, 0.04f);
        add_f32(p + "ffn_gate_inp_shexp.weight", {n_embd}, 0.04f);
    }

    ZB_CHECK(gguf_write_to_file(gc, path.c_str(), false));
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

double max_abs_diff_finite(const float * a, const float * b, size_t n) {
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ZB_CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return mx;
}

int32_t cpu_argmax(const float * v, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (v[i] > v[best]) { best = i; }
    }
    return best;
}

void build_prev_tokens_for_slice(
        const std::vector<int32_t> & seq,
        int32_t start_pos,
        int32_t nt,
        int64_t ngram_size,
        std::vector<int32_t> & out_prev) {
    const int64_t n_prev = std::max<int64_t>(0, ngram_size - 1);
    out_prev.assign(static_cast<size_t>(nt) * static_cast<size_t>(n_prev), -1);
    for (int32_t i = 0; i < nt; ++i) {
        const int32_t pos = start_pos + i;
        for (int64_t j = 0; j < n_prev; ++j) {
            const int32_t p = pos - static_cast<int32_t>(n_prev - j);
            if (p >= 0 && static_cast<size_t>(p) < seq.size()) {
                out_prev[static_cast<size_t>(i) * static_cast<size_t>(n_prev) + static_cast<size_t>(j)] = seq[static_cast<size_t>(p)];
            }
        }
    }
}

void test_fail_closed_and_uninit() {
    MoESplitHybridExecutor exec;
    HybridSplitBatchInput inp{};
    auto r0 = exec.run_batch(inp);
    ZB_CHECK(!r0.ok && r0.fallback_monolithic);
    std::puts("  [fail-closed-uninit] OK");
}

void test_hybrid_batch_parity_suite(const ScopedTempDir & tmp, bool qwen4_mode) {
    ggml_backend_dev_t cpu_dev = find_cpu_dev();
    ZB_CHECK(cpu_dev != nullptr);
    ggml_backend_t be = ggml_backend_dev_init(cpu_dev, nullptr);
    ZB_CHECK(be != nullptr);

    const std::string tag = qwen4_mode ? "qwen4exp" : "qwen35moe";
    const int64_t n_ctx_train = 64;
    const std::string path = write_hybrid_batch_gguf(tmp.file(tag + "_batch.gguf"), qwen4_mode, n_ctx_train);

    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = false;
    wcfg.n_gpu_layers = 0;
    std::unique_ptr<NativeWeightModel> model;
    auto lres = NativeWeightModel::load(path, wcfg, model);
    ZB_CHECK(lres.ok);

    // For Qwen4Exp, open real storage-backed PleStorageTable to test async prefetch + batch gather!
    std::unique_ptr<NativeGgufModel> ple_gguf;
    PleStorageTable ple_tbl;
    PleStorageTable * ple_ptr = nullptr;
    if (qwen4_mode) {
        LoaderOptions lopt{}; lopt.map_tensors = false;
        ZB_CHECK(NativeGgufModel::open(path, lopt, ple_gguf).ok());
        const TensorDesc * ptd = ple_gguf->find_tensor("per_layer_token_embd.weight");
        ZB_CHECK(ptd != nullptr);
        ZwaanHostMemorySnapshot hm{};
        hm.mem_total_bytes = 32ULL << 30; hm.mem_available_bytes = 24ULL << 30;
        PleTableConfig pcfg{}; pcfg.cache_budget_bytes = 64ULL << 10; pcfg.io_workers = 2;
        std::string perr;
        ZB_CHECK(ple_tbl.open(*ple_gguf, *ptd, hm, pcfg, &perr));
        ple_ptr = &ple_tbl;
    }

    // Partial ExpertCache: cap at ~50% of experts so BOTH GPU hits AND CPU misses run!
    const uint32_t total_exps = static_cast<uint32_t>(model->arch().n_layers * model->arch().moe.n_expert);
    ExpertCache ec;
    ExpertCacheConfig ecfg{};
    ecfg.mode = ExpertCacheMode::Lfu;
    ecfg.vram_reserve_bytes = 64ULL << 20;
    ecfg.max_slots_cap = total_exps / 2u; // forces heterogeneous partial hits + CPU misses!
    ecfg.lfu_max_promos_per_tok = 4u;
    ecfg.lfu_min_admit_score = 0.5;
    ecfg.lfu_cooldown_tokens = 0u;
    ecfg.lfu_hysteresis = 1.0;
    ecfg.lfu_fair_layer_rr = false;
    ecfg.force_null_events_for_test = true;
    std::string cerr;
    ZB_CHECK(ec.init(*model, cpu_dev, be, ecfg, &cerr));
    ZB_CHECK(ec.active());
    const auto ec_st0 = ec.stats();
    ZB_CHECK(ec_st0.heterogeneous && ec_st0.active_groups == ec_st0.num_groups);
    ZB_CHECK(ec_st0.capacity_slots > 0 && ec_st0.capacity_slots < total_exps);

    // Pre-warm cache with a few tokens so batch run sees real GPU hits AND real CPU misses.
    const std::vector<int32_t> full_seq = {1, 5, 11, 7, 5, 11, 2, 9, 13, 5, 11, 7, 3, 15, 21, 5};
    const int32_t prefix_len = 5;
    const int32_t n_embd = static_cast<int32_t>(model->arch().n_embd);
    const int32_t n_vocab = static_cast<int32_t>(model->arch().n_vocab);
    const int64_t ngram_sz = qwen4_mode ? model->arch().ple_ngram.ngram_size : 1;

    // Reference monolithic runner (exact baseline parity check).
    Qwen2ContextConfig rcfg{};
    rcfg.n_ctx = 64; rcfg.n_ubatch = 32; rcfg.n_seq_max = 1;
    rcfg.n_threads = 1; rcfg.n_threads_batch = 1;
    rcfg.kv_type_k = GGML_TYPE_F32; rcfg.kv_type_v = GGML_TYPE_F32;
    rcfg.kv_offload = true; rcfg.attn_dispatch = AttentionDispatch::Standard;
    rcfg.op_offload_mode = OpOffloadMode::ForceOff;
    rcfg.moe_policy = MoEPlacementPolicy::CpuExperts;
    rcfg.expert_cache.mode = ExpertCacheMode::Off;
    rcfg.enable_hidden_capture = true;
    std::unique_ptr<Qwen2Runner> mono;
    ZB_CHECK(Qwen2Runner::create(*model, rcfg, mono).ok());
    const int32_t tap_res = qwen4_mode ? -2 : -3;
    mono->set_hidden_capture_layers({-1, tap_res, 0});
    ZB_CHECK(mono->eval_tokens(full_seq.data(), prefix_len, 0, true).ok());

    const std::string trace_path = tmp.file(tag + "_trace.log");
    const int saved_err = ::dup(STDERR_FILENO);
    const int tr_fd = ::open(trace_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    ZB_CHECK(saved_err >= 0 && tr_fd >= 0);
    auto set_cap_stderr = [&](bool on) {
        std::fflush(stderr);
        g_saved_stderr_fd = on ? saved_err : -1;
        ZB_CHECK(::dup2(on ? tr_fd : saved_err, STDERR_FILENO) >= 0);
    };
    const std::vector<int32_t> tap_ids = {-1, tap_res, 0};
    HybridSplitDecodeTimers t_end{};
    {

    MoESplitHybridExecutor exec;
    const bool qsa_on = qwen4_mode;
    ZB_CHECK(exec.init(*model, &ec, ple_ptr, cpu_dev, be, be,
                       /*use_flash_attn=*/false, /*overlap_cpu_gpu=*/false,
                       /*max_mask_nkv=*/64, /*qsa_active=*/qsa_on, false, false, &cerr));

    auto make_state_pair = [&](ZwaanBufferPool & pool, NativeKvCache & kv, RecurrentStateStore & rs) {
        const auto & arch = model->arch();
        KvCacheConfig kcfg{};
        kcfg.n_layers = arch.n_layers;
        kcfg.n_head_kv = arch.n_head_kv;
        kcfg.head_dim_k = arch.head_dim_k;
        kcfg.head_dim_v = arch.head_dim_v;
        kcfg.n_ctx = 64;
        kcfg.n_seq_max = 1;
        kcfg.type_k = GGML_TYPE_F32;
        kcfg.type_v = GGML_TYPE_F32;
        kcfg.kv_offload = false;
        kcfg.flash_attn = false;
        kcfg.enable_kv_rotation = false;
        std::string serr;
        ZB_CHECK(kv.allocate(pool, nullptr, kcfg, &serr));

        RecurrentStoreConfig rcfg{};
        rcfg.schema = arch.recurrent;
        rcfg.n_seq_max = 1;
        rcfg.n_ctx = 256;
        rcfg.offload_to_gpu = false;
        rcfg.use_pinned_host = false;
        rcfg.enable_tx_backups = false;
        rcfg.layers.resize(static_cast<size_t>(arch.n_layers));
        const int64_t head_d = arch.hybrid.ssm_state_size;
        const int64_t n_kh = arch.hybrid.ssm_group_count;
        const int64_t n_vh = arch.hybrid.ssm_time_step_rank;
        const int64_t conv_dim = 2 * head_d * n_kh + head_d * n_vh;
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            auto & ls = rcfg.layers[static_cast<size_t>(il)];
            ls.layer_idx = static_cast<int32_t>(il);
            if (arch.is_recurrent_at(il)) {
                ls.is_recurrent = true;
                ls.conv_cols = arch.hybrid.ssm_conv_kernel - 1;
                ls.conv_channels = conv_dim;
                ls.ssm_elems = head_d * head_d * n_vh;
            }
            if (arch.is_ple_at(il)) {
                ls.is_ple_conv = true;
                ls.ple_hist_cols = (arch.ple_ngram.conv_kernel - 1) * arch.ple_ngram.ngram_size;
                ls.ple_channels = arch.hc.count * arch.n_embd;
            }
            if (qsa_on && il < static_cast<int64_t>(arch.indexer.compress_ratios.size()) &&
                arch.indexer.compress_ratios[static_cast<size_t>(il)] > 0) {
                ls.is_qsa_kpool = true;
                ls.qsa_kpool_dim = 2 * arch.indexer.head_size;
            }
        }
        ZB_CHECK(rs.allocate(pool, nullptr, nullptr, be, rcfg, &serr) == RecurrentStatus::Ok);
        if (!rs.is_seq_active(0)) {
            int32_t sid = -1;
            ZB_CHECK(rs.create_seq(0, sid, &serr) == RecurrentStatus::Ok && sid == 0);
        }
        ZB_CHECK(rs.clear_all(&serr) == RecurrentStatus::Ok);
    };
    auto build_qsa = [&](int32_t start_pos, int32_t nt, qsa::QsaKpoolPlan & qp) {
        if (!qsa_on) { return; }
        const int32_t n_kv = start_pos + nt;
        std::vector<int32_t> sids(static_cast<size_t>(nt), 0);
        std::vector<int32_t> pos(static_cast<size_t>(nt));
        std::vector<int64_t> slots(static_cast<size_t>(nt));
        std::vector<std::vector<std::pair<int32_t, int32_t>>> sc(1);
        for (int32_t c = 0; c < n_kv; ++c) { sc[0].emplace_back(c, c); }
        for (int32_t i = 0; i < nt; ++i) { pos[i] = start_pos + i; slots[i] = start_pos + i; }
        ZB_CHECK(qsa::build_kpool_plan(
            static_cast<uint32_t>(model->arch().indexer.kpool),
            static_cast<uint32_t>(model->arch().indexer.top_k),
            n_kv, 64, sids.data(), pos.data(), slots.data(), nt, sc,
            /*use_f16_mask=*/false, /*rebuild_all=*/(nt > 1), qp));
    };

    // Fail-closed negative controls on live executor.
    {
        HybridSplitBatchInput bad{};
        bad.n_tokens = 1; ZB_CHECK(!exec.run_batch(bad).ok && exec.run_batch(bad).fallback_monolithic);
        bad.n_tokens = 9; ZB_CHECK(!exec.run_batch(bad).ok && exec.run_batch(bad).fallback_monolithic);
        bad.n_tokens = 2; bad.n_out = 1; bad.out_ids = nullptr;
        ZB_CHECK(!exec.run_batch(bad).ok && exec.run_batch(bad).fallback_monolithic);
        const int32_t oob_out = 2;
        bad.out_ids = &oob_out; bad.n_out = 1;
        ZB_CHECK(!exec.run_batch(bad).ok && exec.run_batch(bad).fallback_monolithic);
    }

    bool saw_dedup_saving = false;
    uint64_t step_ctr = 1;
    for (int overlap_i = 0; overlap_i < 2; ++overlap_i) {
        exec.set_overlap(overlap_i == 1);
        for (int32_t nt = 2; nt <= 6; ++nt) {
            ZwaanBufferPool pool_seq, pool_bat;
            NativeKvCache kv_seq, kv_bat;
            RecurrentStateStore rs_seq, rs_bat;
            make_state_pair(pool_seq, kv_seq, rs_seq);
            make_state_pair(pool_bat, kv_bat, rs_bat);

            // Warm both state copies identically over prefix_len tokens using run_token().
            auto run_one = [&](NativeKvCache & kv, RecurrentStateStore & rs, int32_t pos, float * out_lg, int32_t * out_am) {
                std::vector<float> emb;
                dequant_embd_rows(*model, &full_seq[static_cast<size_t>(pos)], 1, emb);
                std::vector<int32_t> prev;
                if (qwen4_mode) { build_prev_tokens_for_slice(full_seq, pos, 1, ngram_sz, prev); }
                std::vector<float> mask;
                const int32_t n_kv = pos + 1;
                fill_causal_f32_mask(mask, n_kv, 1, &pos);
                qsa::QsaKpoolPlan qp;
                build_qsa(pos, 1, qp);
                HybridSplitStepInput si{};
                si.token_id = full_seq[static_cast<size_t>(pos)];
                si.prev_tokens = qwen4_mode ? prev.data() : nullptr;
                si.n_kv = n_kv; si.pos_val = pos; si.kv_slot = pos;
                si.rs_read_slot = 0; si.rs_write_slot = 0;
                si.embd_host_f32 = emb.data();
                si.mask_global = mask.data(); si.mask_global_bytes = mask.size() * sizeof(float);
                si.kv_contig = &kv; si.recr_store = &rs; si.qsa_plan = qsa_on ? &qp : nullptr;
                si.step_id = step_ctr++; si.want_gpu_argmax = true; si.logits_host_out = out_lg;
                const auto sr = exec.run_token(si);
                if (!sr.ok) {
                    std::fprintf(stderr, "run_token failed (%s pos=%d): %s\n", tag.c_str(), pos, sr.error.c_str());
                    std::abort();
                }
                if (out_am) { *out_am = sr.argmax_token; }
            };

            std::vector<float> tmp_lg(static_cast<size_t>(n_vocab));
            for (int32_t p = 0; p < prefix_len; ++p) {
                run_one(kv_seq, rs_seq, p, tmp_lg.data(), nullptr);
                run_one(kv_bat, rs_bat, p, tmp_lg.data(), nullptr);
            }
            ec.flush_promotions();

            // 1. Sequential reference over [prefix_len, prefix_len + nt).
            std::vector<float> seq_lg(static_cast<size_t>(nt * n_vocab));
            std::vector<int32_t> seq_am(static_cast<size_t>(nt));
            for (int32_t i = 0; i < nt; ++i) {
                run_one(kv_seq, rs_seq, prefix_len + i,
                        seq_lg.data() + static_cast<size_t>(i * n_vocab), &seq_am[static_cast<size_t>(i)]);
            }

            // 2. Small-batch verify via MoESplitHybridExecutor::run_batch().
            std::vector<float> emb_b, mask_b, bat_lg(static_cast<size_t>(nt * n_vocab));
            std::vector<float> bat_hid(static_cast<size_t>(nt * n_embd));
            std::vector<int32_t> prev_b, pos_b(static_cast<size_t>(nt)), bat_am(static_cast<size_t>(nt));
            std::vector<float> bat_sum(static_cast<size_t>(nt));
            std::vector<int64_t> slots_b(static_cast<size_t>(nt));
            dequant_embd_rows(*model, &full_seq[static_cast<size_t>(prefix_len)], nt, emb_b);
            if (qwen4_mode) { build_prev_tokens_for_slice(full_seq, prefix_len, nt, ngram_sz, prev_b); }
            for (int32_t i = 0; i < nt; ++i) {
                pos_b[static_cast<size_t>(i)] = prefix_len + i;
                slots_b[static_cast<size_t>(i)] = prefix_len + i;
            }
            const int32_t n_kv = prefix_len + nt;
            fill_causal_f32_mask(mask_b, n_kv, nt, pos_b.data());
            qsa::QsaKpoolPlan qp_b;
            build_qsa(prefix_len, nt, qp_b);

            HybridSplitBatchInput bi{};
            bi.token_ids = &full_seq[static_cast<size_t>(prefix_len)];
            bi.prev_tokens = qwen4_mode ? prev_b.data() : nullptr;
            bi.n_tokens = nt; bi.n_kv = n_kv;
            bi.positions = pos_b.data(); bi.kv_slots = slots_b.data();
            bi.rs_read_slot = 0; bi.rs_write_slot = 0;
            bi.embd_host_f32 = emb_b.data();
            bi.mask_global = mask_b.data(); bi.mask_global_bytes = mask_b.size() * sizeof(float);
            bi.kv_contig = &kv_bat; bi.recr_store = &rs_bat; bi.qsa_plan = qsa_on ? &qp_b : nullptr;
            bi.step_id = step_ctr++;
            bi.want_gpu_argmax = true;
            bi.logits_host_out = bat_lg.data();
            bi.argmax_host_out = bat_am.data();
            bi.logits_sum_host_out = bat_sum.data();
            bi.hidden_out_host = bat_hid.data();
            const auto br = exec.run_batch(bi);
            if (!br.ok) {
                std::fprintf(stderr, "run_batch failed (%s nt=%d ov=%d): %s\n", tag.c_str(), nt, overlap_i, br.error.c_str());
                std::abort();
            }
            ZB_CHECK(br.state_mutated && !br.aborted && !br.fallback_monolithic);
            ZB_CHECK(br.hits > 0 && br.misses > 0); // proves partial GPU hit + CPU miss both executed!
            ZB_CHECK(br.unique_hit_experts <= br.hits);
            if (br.unique_hit_experts < br.hits) { saw_dedup_saving = true; }

            const double d_seq = max_abs_diff_finite(seq_lg.data(), bat_lg.data(), seq_lg.size());
            if (d_seq >= 1e-4) {
                std::fprintf(stderr, "PARITY FAIL (%s nt=%d ov=%d): max_abs_vs_seq=%.6e\n", tag.c_str(), nt, overlap_i, d_seq);
                for (int32_t i = 0; i < nt; ++i) {
                    const double di = max_abs_diff_finite(
                        seq_lg.data() + static_cast<size_t>(i * n_vocab),
                        bat_lg.data() + static_cast<size_t>(i * n_vocab),
                        static_cast<size_t>(n_vocab));
                    std::fprintf(stderr, "  row %d (pos=%d): max_abs=%.6e seq_am=%d bat_am=%d\n",
                                 i, prefix_len + i, di, seq_am[static_cast<size_t>(i)], bat_am[static_cast<size_t>(i)]);
                }
                if (mono->eval_tokens(&full_seq[static_cast<size_t>(prefix_len)], nt, prefix_len, true).ok()) {
                    const float * mptr = mono->logits_data(-1);
                    if (mptr) {
                        std::fprintf(stderr, "  last vs mono: seq=%.6e bat=%.6e\n",
                                     max_abs_diff_finite(mptr, seq_lg.data() + static_cast<size_t>((nt - 1) * n_vocab), static_cast<size_t>(n_vocab)),
                                     max_abs_diff_finite(mptr, bat_lg.data() + static_cast<size_t>((nt - 1) * n_vocab), static_cast<size_t>(n_vocab)));
                    }
                }
                std::abort();
            }
            for (int32_t i = 0; i < nt; ++i) {
                ZB_CHECK(bat_am[static_cast<size_t>(i)] == cpu_argmax(bat_lg.data() + static_cast<size_t>(i * n_vocab), n_vocab));
                ZB_CHECK(bat_am[static_cast<size_t>(i)] == seq_am[static_cast<size_t>(i)]);
                ZB_CHECK(std::isfinite(bat_sum[static_cast<size_t>(i)]));
            }
            ZB_CHECK(br.argmax_token == bat_am.back());
            for (float h : bat_hid) { ZB_CHECK(std::isfinite(h)); }

            // 3. Post-batch causal state parity: one follow-up run_token() at prefix_len + nt.
            std::vector<float> next_seq(static_cast<size_t>(n_vocab)), next_bat(static_cast<size_t>(n_vocab));
            run_one(kv_seq, rs_seq, prefix_len + nt, next_seq.data(), nullptr);
            run_one(kv_bat, rs_bat, prefix_len + nt, next_bat.data(), nullptr);
            const double d_next = max_abs_diff_finite(next_seq.data(), next_bat.data(), next_seq.size());
            if (d_next >= 1e-4) {
                std::fprintf(stderr, "STATE PARITY FAIL (%s nt=%d ov=%d): max_abs_next=%.6e\n", tag.c_str(), nt, overlap_i, d_next);
                std::abort();
            }

            // 4. Verify monolithic Qwen2Runner parity, hidden_capture, trace, mask check, and out_ids subset on nt==4, ov==1.
            if (overlap_i == 1 && nt == 4) {
                ZB_CHECK(exec.last_batch_logits_tensor() != nullptr);
                if (exec.plan().n_qsa_layers + exec.plan().n_full_attn_layers > 0) {
                    HybridSplitBatchInput mbad = bi;
                    mbad.mask_global_bytes = (mbad.mask_global_bytes > 0) ? (mbad.mask_global_bytes - 1u) : 1u;
                    const auto mr = exec.run_batch(mbad);
                    ZB_CHECK(!mr.ok && mr.fallback_monolithic);
                }
                ::setenv("ZWAAN_PARITY_TRACE_LAYERS", "1", 1);
                zwaan_internal_policy_invalidate_cache();
                set_cap_stderr(true);
                const uint8_t all_m[4] = {1, 1, 1, 1};
                ZB_CHECK(mono->eval_tokens_masked(&full_seq[static_cast<size_t>(prefix_len)], nt, prefix_len, all_m).ok());
                const float * mptr = mono->logits_data(-1);
                ZB_CHECK(mptr != nullptr);
                const double d_mono = max_abs_diff_finite(mptr, bat_lg.data() + static_cast<size_t>((nt - 1) * n_vocab), static_cast<size_t>(n_vocab));
                if (d_mono >= 1e-4) {
                    std::fprintf(stderr, "MONO PARITY FAIL (%s nt=%d): max_abs_vs_mono=%.6e\n", tag.c_str(), nt, d_mono);
                    std::abort();
                }
                ZB_CHECK(cpu_argmax(mptr, n_vocab) == bat_am.back());

                // Subset out_ids=[1, 3] + hidden_capture check (vs monolithic & full batch).
                ZwaanBufferPool pool_sub;
                NativeKvCache kv_sub; RecurrentStateStore rs_sub;
                make_state_pair(pool_sub, kv_sub, rs_sub);
                for (int32_t p = 0; p < prefix_len; ++p) { run_one(kv_sub, rs_sub, p, tmp_lg.data(), nullptr); }
                const int32_t oids[2] = {1, 3};
                std::vector<float> sub_lg(static_cast<size_t>(2 * n_vocab)), sub_hid(static_cast<size_t>(2 * n_embd));
                std::vector<int32_t> sub_am(2);
                std::vector<std::vector<float>> b_taps(tap_ids.size());
                std::vector<HybridHiddenCaptureSpec> bcaps;
                for (size_t ti = 0; ti < tap_ids.size(); ++ti) { bcaps.push_back({tap_ids[ti], 0, 0, &b_taps[ti]}); }
                bi.kv_contig = &kv_sub; bi.recr_store = &rs_sub;
                bi.out_ids = oids; bi.n_out = 2;
                bi.logits_host_out = sub_lg.data();
                bi.argmax_host_out = sub_am.data();
                bi.logits_sum_host_out = nullptr;
                bi.hidden_out_host = sub_hid.data();
                bi.hidden_capture = &bcaps;
                bi.step_id = step_ctr++;
                const auto sr = exec.run_batch(bi);
                bi.hidden_capture = nullptr;
                ZB_CHECK(sr.ok);
                ZB_CHECK(max_abs_diff_finite(sub_lg.data(), bat_lg.data() + static_cast<size_t>(1 * n_vocab), static_cast<size_t>(n_vocab)) < 1e-5);
                ZB_CHECK(max_abs_diff_finite(sub_lg.data() + static_cast<size_t>(n_vocab), bat_lg.data() + static_cast<size_t>(3 * n_vocab), static_cast<size_t>(n_vocab)) < 1e-5);
                ZB_CHECK(max_abs_diff_finite(sub_hid.data(), bat_hid.data() + static_cast<size_t>(1 * n_embd), static_cast<size_t>(n_embd)) < 1e-5);
                ZB_CHECK(max_abs_diff_finite(sub_hid.data() + static_cast<size_t>(n_embd), bat_hid.data() + static_cast<size_t>(3 * n_embd), static_cast<size_t>(n_embd)) < 1e-5);
                ZB_CHECK(sub_am[0] == bat_am[1] && sub_am[1] == bat_am[3]);
                for (size_t ti = 0; ti < tap_ids.size(); ++ti) {
                    int32_t me = 0, mt = 0;
                    const float * mp = mono->captured_hidden(tap_ids[ti], me, mt);
                    ZB_CHECK(mp != nullptr);
                    if (tap_ids[ti] == -1) {
                        ZB_CHECK(bcaps[ti].n_embd == me && bcaps[ti].n_tokens == 2);
                        ZB_CHECK(max_abs_diff_finite(b_taps[ti].data(), sub_hid.data(), static_cast<size_t>(2 * me)) < 1e-5);
                    } else if (tap_ids[ti] == -2 || tap_ids[ti] == -3) {
                        ZB_CHECK(bcaps[ti].n_embd == me && bcaps[ti].n_tokens == nt && mt == nt);
                        ZB_CHECK(max_abs_diff_finite(b_taps[ti].data(), mp, static_cast<size_t>(nt * me)) < 1e-4);
                    } else {
                        ZB_CHECK(bcaps[ti].n_tokens == mt && mt == nt && bcaps[ti].n_embd == n_embd);
                        if (qwen4_mode && me > n_embd) {
                            const int64_t hc = model->arch().hc.count;
                            std::vector<float> rm(static_cast<size_t>(n_embd * nt), 0.0f);
                            for (int32_t t = 0; t < nt; ++t)
                                for (int64_t c = 0; c < hc; ++c)
                                    for (int32_t d = 0; d < n_embd; ++d)
                                        rm[static_cast<size_t>(t * n_embd + d)] += mp[(static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)) * static_cast<size_t>(n_embd) + static_cast<size_t>(d)] / static_cast<float>(hc);
                            ZB_CHECK(max_abs_diff_finite(b_taps[ti].data(), rm.data(), rm.size()) < 1e-5);
                        } else {
                            ZB_CHECK(max_abs_diff_finite(b_taps[ti].data(), mp, static_cast<size_t>(n_embd * nt)) < 1e-4);
                        }
                    }
                }
                // Single-token run_token() hidden_capture + hybrid_split_tok parity trace check.
                std::vector<std::vector<float>> t_taps(tap_ids.size());
                std::vector<HybridHiddenCaptureSpec> tcaps;
                for (size_t ti = 0; ti < tap_ids.size(); ++ti) { tcaps.push_back({tap_ids[ti], 0, 0, &t_taps[ti]}); }
                const int32_t p_t = prefix_len + nt;
                std::vector<float> t_emb, t_mask;
                dequant_embd_rows(*model, &full_seq[static_cast<size_t>(p_t)], 1, t_emb);
                std::vector<int32_t> t_prev;
                if (ngram_sz > 1) {
                    t_prev.assign(static_cast<size_t>(ngram_sz - 1), -1);
                    for (int64_t k = 0; k < ngram_sz - 1; ++k) {
                        const int32_t hp = p_t - static_cast<int32_t>(ngram_sz - 1 - k);
                        if (hp >= 0) { t_prev[static_cast<size_t>(k)] = full_seq[static_cast<size_t>(hp)]; }
                    }
                }
                t_mask.assign(static_cast<size_t>(p_t + 1), 0.0f);
                qsa::QsaKpoolPlan t_qp{};
                build_qsa(p_t, 1, t_qp);
                HybridSplitStepInput ti_in{};
                ti_in.token_id = full_seq[static_cast<size_t>(p_t)];
                ti_in.prev_tokens = t_prev.empty() ? nullptr : t_prev.data();
                ti_in.n_kv = p_t + 1; ti_in.pos_val = p_t; ti_in.kv_slot = p_t;
                ti_in.rs_read_slot = 0; ti_in.rs_write_slot = 0;
                ti_in.embd_host_f32 = t_emb.data();
                ti_in.mask_global = t_mask.data(); ti_in.mask_global_bytes = t_mask.size() * sizeof(float);
                ti_in.kv_contig = &kv_sub; ti_in.recr_store = &rs_sub;
                ti_in.qsa_plan = qsa_on ? &t_qp : nullptr;
                ti_in.step_id = step_ctr++;
                ti_in.want_gpu_argmax = false; ti_in.logits_host_out = tmp_lg.data();
                ti_in.hidden_capture = &tcaps;
                ZB_CHECK(exec.run_token(ti_in).ok);
                for (size_t ti = 0; ti < tap_ids.size(); ++ti) {
                    ZB_CHECK(tcaps[ti].n_tokens == 1 && tcaps[ti].n_embd == bcaps[ti].n_embd);
                    for (float v : t_taps[ti]) { ZB_CHECK(std::isfinite(v)); }
                }
                set_cap_stderr(false);
                ::unsetenv("ZWAAN_PARITY_TRACE_LAYERS");
                zwaan_internal_policy_invalidate_cache();
            }
        }
    }
    t_end = exec.timers();
    ZB_CHECK(saw_dedup_saving);
    ZB_CHECK(t_end.batch_calls >= 10u && t_end.batch_unique_hits < t_end.batch_hit_pairs);
    ZB_CHECK(exec.owner_violations() == 0u && ec.stats().owner_violations == 0u);
    ZB_CHECK(exec.pre_moe_graphs_prebound() && exec.static_graphs_prebound());
    ec.flush_promotions();
    ::setenv("ZWAAN_SPLIT_TIMERS", "1", 1);
    zwaan_internal_policy_invalidate_cache();
    set_cap_stderr(true);
    exec.destroy();
    ZB_CHECK(!exec.has_buffers() && !exec.cpu_pin_aliased() && !exec.pre_moe_graphs_prebound() && !exec.static_graphs_prebound() && !exec.cpu_graphs_prebound());
    }
    set_cap_stderr(false);
    ::unsetenv("ZWAAN_SPLIT_TIMERS");
    zwaan_internal_policy_invalidate_cache();
    ::close(tr_fd);
    ::close(saved_err);
    {
        std::ifstream ifs(trace_path);
        std::ostringstream oss; oss << ifs.rdbuf();
        const std::string log = oss.str();
        ZB_CHECK(log.find("\"path\":\"monolithic\"") != std::string::npos);
        ZB_CHECK(log.find("\"path\":\"hybrid_split_batch\"") != std::string::npos);
        ZB_CHECK(log.find("\"path\":\"hybrid_split_tok\"") != std::string::npos);
        ZB_CHECK(log.find("\"type\":\"hybrid_split_timers\"") != std::string::npos);
        ZB_CHECK(log.find("\"batch_unique_hits\":") != std::string::npos);
    }
    ec.destroy();
    ple_tbl.close();
    ggml_backend_free(be);
    std::printf("  [%s-batch-parity] nt=2..6 ov=0,1 max_abs<1e-4 dedup=%llu/%llu capture+trace OK\n",
                tag.c_str(),
                static_cast<unsigned long long>(t_end.batch_unique_hits),
                static_cast<unsigned long long>(t_end.batch_hit_pairs));
}

void test_ud35_mixed_quant_expert_cache_audit(const ScopedTempDir & tmp) {
    // Cover all Unsloth Dynamic v3.5 expert quant types supported by unmodified GGML 1579b02 from_float_ref.
    const ggml_type candidates[] = {
        GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K,
        GGML_TYPE_IQ4_XS, GGML_TYPE_Q3_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS
    };
    std::vector<ggml_type> avail;
    for (ggml_type qt : candidates) {
        if (type_has_quantizer(qt)) { avail.push_back(qt); }
        else { std::printf("  [ud35-skip] %s (no from_float_ref)\n", ggml_type_name(qt)); }
    }
    ZB_CHECK(avail.size() >= 5u);

    ggml_backend_dev_t cpu_dev = find_cpu_dev();
    ZB_CHECK(cpu_dev != nullptr);
    ggml_backend_t be = ggml_backend_dev_init(cpu_dev, nullptr);
    ZB_CHECK(be != nullptr);

    const std::string path = tmp.file("ud35_audit.gguf");
    const int64_t n_layers = static_cast<int64_t>(avail.size());
    const int64_t n_embd = 256, n_ff = 256, n_exp = 4, n_used = 2, n_vocab = 32;
    gguf_context * gc = gguf_init_empty();
    gguf_set_val_str(gc, "general.architecture", "olmoe");
    gguf_set_val_str(gc, "general.name", "ud35-ec-audit");
    gguf_set_val_u32(gc, "olmoe.block_count", static_cast<uint32_t>(n_layers));
    gguf_set_val_u32(gc, "olmoe.context_length", 64);
    gguf_set_val_u32(gc, "olmoe.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(gc, "olmoe.feed_forward_length", static_cast<uint32_t>(n_ff));
    gguf_set_val_u32(gc, "olmoe.attention.head_count", 4);
    gguf_set_val_u32(gc, "olmoe.attention.head_count_kv", 4);
    gguf_set_val_f32(gc, "olmoe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gc, "olmoe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "olmoe.vocab_size", static_cast<uint32_t>(n_vocab));
    gguf_set_val_u32(gc, "olmoe.expert_count", static_cast<uint32_t>(n_exp));
    gguf_set_val_u32(gc, "olmoe.expert_used_count", static_cast<uint32_t>(n_used));
    gguf_set_val_u32(gc, "olmoe.expert_feed_forward_length", static_cast<uint32_t>(n_ff));

    ggml_context * tc = ggml_init({128ULL << 20, nullptr, false});
    DetRng rng;
    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                                           : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { p[i] = is_fill ? fill : rng.next_f32(0.05f); }
        gguf_add_tensor(gc, t);
    };
    add_f32("token_embd.weight", {n_embd, n_vocab});
    add_f32("output_norm.weight", {n_embd}, 1.0f, true);
    add_f32("output.weight", {n_embd, n_vocab});
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_f32(p + "attn_norm.weight", {n_embd}, 1.0f, true);
        add_f32(p + "attn_q_norm.weight", {n_embd}, 1.0f, true);
        add_f32(p + "attn_k_norm.weight", {n_embd}, 1.0f, true);
        add_f32(p + "attn_q.weight", {n_embd, n_embd});
        add_f32(p + "attn_k.weight", {n_embd, n_embd});
        add_f32(p + "attn_v.weight", {n_embd, n_embd});
        add_f32(p + "attn_output.weight", {n_embd, n_embd});
        add_f32(p + "ffn_norm.weight", {n_embd}, 1.0f, true);
        add_f32(p + "ffn_gate_inp.weight", {n_embd, n_exp});
        const ggml_type tg = avail[static_cast<size_t>(il)];
        const ggml_type td = avail[(static_cast<size_t>(il) + 1u) % avail.size()];
        write_quant_3d(tc, gc, p + "ffn_gate_exps.weight", tg, n_embd, n_ff, n_exp, rng, 0.05f);
        write_quant_3d(tc, gc, p + "ffn_up_exps.weight",   tg, n_embd, n_ff, n_exp, rng, 0.05f);
        write_quant_3d(tc, gc, p + "ffn_down_exps.weight", td, n_ff, n_embd, n_exp, rng, 0.05f);
    }
    ZB_CHECK(gguf_write_to_file(gc, path.c_str(), false));
    ggml_free(tc);
    gguf_free(gc);

    WeightMaterializeOptions wcfg{}; wcfg.use_mmap = false; wcfg.n_gpu_layers = 0;
    std::unique_ptr<NativeWeightModel> model;
    auto lres = NativeWeightModel::load(path, wcfg, model);
    ZB_CHECK(lres.ok);

    ExpertCache ec;
    ExpertCacheConfig ecfg{};
    ecfg.mode = ExpertCacheMode::Lfu;
    ecfg.vram_reserve_bytes = 64ULL << 20;
    ecfg.lfu_max_promos_per_tok = 4u;
    ecfg.lfu_min_admit_score = 0.5;
    ecfg.lfu_cooldown_tokens = 0u;
    ecfg.lfu_hysteresis = 1.0;
    ecfg.lfu_fair_layer_rr = false;
    ecfg.force_null_events_for_test = true;
    ZB_CHECK(ec.init(*model, cpu_dev, be, ecfg));
    const auto st = ec.stats();
    ZB_CHECK(ec.active() && st.heterogeneous);
    ZB_CHECK(st.num_groups == static_cast<uint32_t>(avail.size()));
    ZB_CHECK(st.active_groups == st.num_groups);
    ZB_CHECK(st.fallback_cpu_layers == 0u); // zero global-disable or spurious fallback triggers!

    // Exercise LFU promotion across every UD3.5 group.
    for (uint64_t step = 1; step <= 12; ++step) {
        ec.begin_decode_step(step);
        for (int32_t l = 0; l < static_cast<int32_t>(n_layers); ++l) {
            int32_t ids[2] = {static_cast<int32_t>(step % n_exp), static_cast<int32_t>((step + 1) % n_exp)};
            int32_t hits[2] = {-1, -1}; int32_t nh = 0;
            for (int j = 0; j < 2; ++j) {
                const int32_t sl = ec.lookup_and_acquire(l, ids[j], true);
                if (sl >= 0) { hits[nh++] = sl; }
            }
            if (nh > 0) { ec.release_acquired_slots(hits, nh, nullptr, step, true); }
            ec.observe_layer_decode(l, ids, 2, nh, step);
        }
    }
    ec.flush_promotions();
    const auto st2 = ec.stats();
    ZB_CHECK(st2.promotions_completed > 0 && st2.promotions_failed == 0 && st2.owner_violations == 0);
    for (const auto & gs : st2.groups) { ZB_CHECK(gs.hits + gs.misses > 0); }

    // Constrained budget verifies clean partial fallback (smaller groups stay cached, zero global disable).
    ExpertCacheGroupBudgetInput gi{};
    gi.free_vram_bytes = 256ULL << 20; gi.vram_reserve_bytes = 256ULL << 20;
    gi.free_vram_bytes += st.min_slot_bytes * 2u;
    gi.alloc_overhead_frac = 0.0;
    for (const auto & gs : st2.groups) { gi.groups.push_back({gs.slot_bytes, gs.total_experts}); }
    const auto bg = compute_grouped_expert_cache_budget(gi);
    ZB_CHECK(std::strcmp(bg.reason, "admitted_partial_fallback") == 0);
    ZB_CHECK(bg.active_groups >= 1u && bg.active_groups < st2.num_groups);

    ec.destroy();
    ggml_backend_free(be);
    std::printf("  [ud35-mixed-quant-audit] types=%zu/%zu groups=%u/%u fallback=0 promos=%llu OK\n",
                avail.size(), sizeof(candidates) / sizeof(candidates[0]),
                st.active_groups, st.num_groups,
                static_cast<unsigned long long>(st2.promotions_completed));
}

} // namespace

int main() {
    ScopedTempDir tmp;
    test_fail_closed_and_uninit();
    test_hybrid_batch_parity_suite(tmp, /*qwen4_mode=*/true);
    test_hybrid_batch_parity_suite(tmp, /*qwen4_mode=*/false);
    test_ud35_mixed_quant_expert_cache_audit(tmp);
    ggml_quantize_free();
    std::puts("ALL Z10F S0-B HYBRID SPLIT BATCH & UD3.5 AUDIT TESTS PASSED");
    return 0;
}
