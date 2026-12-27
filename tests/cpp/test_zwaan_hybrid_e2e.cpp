// Zwaan Z10-Final End-to-End C99 ABI Verification for the 11 Wired SSM/ShortConv/Hybrid/RWKV Families.
// Exercises zwaan_engine_create -> zwaan_model_load -> zwaan_model_get_info -> zwaan_context_create(_paged)
// -> zwaan_eval_prefill -> zwaan_context_get_logits_view -> zwaan_eval_decode -> zwaan_seq_reset
// -> checkpoint seal/rollback -> cleanup, plus negative fail-closed controls.

#include "zwaan_engine.h"
#include "zwaan_qwen2_runner.h"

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

bool finite_nonzero(const float * p, int32_t n) {
    if (!p || n <= 0) { return false; }
    bool any_nz = false;
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
        if (std::fabs(p[i]) > 1e-7f) { any_nz = true; }
    }
    return any_nz;
}

struct DetRng {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    float next(float scale = 0.2f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

struct GgufBuilder {
    gguf_context * g = nullptr;
    ggml_context * c = nullptr;
    DetRng rng;

    GgufBuilder() {
        g = gguf_init_empty();
        ggml_init_params gp{32ULL << 20, nullptr, false};
        c = ggml_init(gp);
    }
    ~GgufBuilder() {
        if (c) { ggml_free(c); }
        if (g) { gguf_free(g); }
    }
    void fill(ggml_tensor * t, float fill_val, bool use_const) {
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = use_const ? fill_val : rng.next(0.15f); }
    }
    void add1(const std::string & nm, int64_t n0, float fill_val = 0.0f, bool use_const = false) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_F32, n0);
        ggml_set_name(t, nm.c_str()); fill(t, fill_val, use_const); gguf_add_tensor(g, t);
    }
    void add2(const std::string & nm, int64_t n0, int64_t n1, float fill_val = 0.0f, bool use_const = false) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, nm.c_str()); fill(t, fill_val, use_const); gguf_add_tensor(g, t);
    }
    void add3(const std::string & nm, int64_t n0, int64_t n1, int64_t n2, float fill_val = 0.0f, bool use_const = false) {
        ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, nm.c_str()); fill(t, fill_val, use_const); gguf_add_tensor(g, t);
    }
    void add4(const std::string & nm, int64_t n0, int64_t n1, int64_t n2, int64_t n3, float fill_val = 0.0f, bool use_const = false) {
        ggml_tensor * t = ggml_new_tensor_4d(c, GGML_TYPE_F32, n0, n1, n2, n3);
        ggml_set_name(t, nm.c_str()); fill(t, fill_val, use_const); gguf_add_tensor(g, t);
    }
    void set_arr_u32(const std::string & key, const std::vector<uint32_t> & vals) {
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_UINT32, vals.data(), vals.size());
    }
    void write(const std::string & path) { gguf_write_to_file(g, path.c_str(), false); }
};

struct Spec {
    std::string arch;
    int64_t n_layers = 2, n_embd = 32, n_vocab = 24, n_ff = 64;
    int64_t n_head = 4, n_head_kv = 2, hd = 8, rope_dim = 0;
    int64_t d_conv = 4, d_inner = 64, d_state = 8, dt_rank = 4, n_group = 2;
    int64_t l_cache = 3;
    int64_t wkv_hd = 16;
    bool is_m1 = false, is_m2 = false, is_shortconv = false, is_parallel = false, is_rwkv = false, is_rwkv7 = false;
    bool is_nemotron = false, is_lfm = false, is_jamba = false, is_granite = false;
    bool dt_b_c_rms = false, qk_norm = false, relu_sqr = false, omit_ssm_d = false;
    bool has_moe = false, moe_ungated = false, has_shexp = false, tied = false;
    int64_t n_exp = 4, n_exp_used = 2, n_ff_exp = 32, n_ff_sh = 32, lead_dense = 0;
    std::vector<uint32_t> hkv_arr, ff_arr, h_arr;
};

void write_ssm_gguf(const Spec & s, const std::string & path) {
    GgufBuilder b;
    const std::string & p = s.arch;
    gguf_set_val_str(b.g, "general.architecture", p.c_str());
    gguf_set_val_u32(b.g, (p + ".block_count").c_str(), static_cast<uint32_t>(s.n_layers));
    gguf_set_val_u32(b.g, (p + ".embedding_length").c_str(), static_cast<uint32_t>(s.n_embd));
    gguf_set_val_u32(b.g, (p + ".context_length").c_str(), 64);
    gguf_set_val_u32(b.g, (p + ".vocab_size").c_str(), static_cast<uint32_t>(s.n_vocab));
    gguf_set_val_f32(b.g, (p + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    {
        std::vector<std::string> toks;
        std::vector<const char *> ptrs;
        toks.reserve(static_cast<size_t>(s.n_vocab));
        ptrs.reserve(static_cast<size_t>(s.n_vocab));
        for (int64_t i = 0; i < s.n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
        for (const auto & tk : toks) { ptrs.push_back(tk.c_str()); }
        gguf_set_arr_str(b.g, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
        gguf_set_val_str(b.g, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(b.g, "tokenizer.ggml.pre", "default");
        const char * dm[] = {"t0 t1"};
        gguf_set_arr_str(b.g, "tokenizer.ggml.merges", dm, 1);
        std::vector<float> scores(static_cast<size_t>(s.n_vocab), 0.0f);
        gguf_set_arr_data(b.g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        std::vector<int32_t> tt(static_cast<size_t>(s.n_vocab), 1);
        gguf_set_arr_data(b.g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        gguf_set_val_u32(b.g, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(b.g, "tokenizer.ggml.eos_token_id", 2);
    }
    if (!s.is_rwkv) {
        if (!s.ff_arr.empty()) { b.set_arr_u32(p + ".feed_forward_length", s.ff_arr); }
        else if (s.n_ff > 0)   { gguf_set_val_u32(b.g, (p + ".feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff)); }
        if (!s.h_arr.empty())  { b.set_arr_u32(p + ".attention.head_count", s.h_arr); }
        else if (s.n_head > 0) { gguf_set_val_u32(b.g, (p + ".attention.head_count").c_str(), static_cast<uint32_t>(s.n_head)); }
        if (!s.hkv_arr.empty())  { b.set_arr_u32(p + ".attention.head_count_kv", s.hkv_arr); }
        else if (s.n_head_kv > 0){ gguf_set_val_u32(b.g, (p + ".attention.head_count_kv").c_str(), static_cast<uint32_t>(s.n_head_kv)); }
        if (s.hd > 0) {
            gguf_set_val_u32(b.g, (p + ".attention.key_length").c_str(), static_cast<uint32_t>(s.hd));
            gguf_set_val_u32(b.g, (p + ".attention.value_length").c_str(), static_cast<uint32_t>(s.hd));
        }
        if (s.rope_dim > 0) { gguf_set_val_u32(b.g, (p + ".rope.dimension_count").c_str(), static_cast<uint32_t>(s.rope_dim)); }
        if (s.is_m1 || s.is_m2 || s.is_parallel) {
            gguf_set_val_u32(b.g, (p + ".ssm.conv_kernel").c_str(), static_cast<uint32_t>(s.d_conv));
            gguf_set_val_u32(b.g, (p + ".ssm.inner_size").c_str(), static_cast<uint32_t>(s.d_inner));
            gguf_set_val_u32(b.g, (p + ".ssm.state_size").c_str(), static_cast<uint32_t>(s.d_state));
            gguf_set_val_u32(b.g, (p + ".ssm.time_step_rank").c_str(), static_cast<uint32_t>(s.dt_rank));
            if (s.is_m2 || s.is_parallel) {
                gguf_set_val_u32(b.g, (p + ".ssm.group_count").c_str(), static_cast<uint32_t>(s.n_group));
            }
            if (s.dt_b_c_rms) { gguf_set_val_bool(b.g, (p + ".ssm.dt_b_c_rms").c_str(), true); }
        }
        if (s.is_lfm) {
            gguf_set_val_u32(b.g, (p + ".shortconv.l_cache").c_str(), static_cast<uint32_t>(s.l_cache));
        }
        if (s.is_granite) {
            gguf_set_val_f32(b.g, (p + ".embedding_scale").c_str(), 1.5f);
            gguf_set_val_f32(b.g, (p + ".residual_scale").c_str(), 0.25f);
            gguf_set_val_f32(b.g, (p + ".logit_scale").c_str(), 2.0f);
        }
        if (s.has_moe) {
            gguf_set_val_u32(b.g, (p + ".expert_count").c_str(), static_cast<uint32_t>(s.n_exp));
            gguf_set_val_u32(b.g, (p + ".expert_used_count").c_str(), static_cast<uint32_t>(s.n_exp_used));
            gguf_set_val_u32(b.g, (p + ".expert_feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff_exp));
            if (s.has_shexp) {
                gguf_set_val_u32(b.g, (p + ".expert_shared_feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff_sh));
            }
            if (s.lead_dense > 0) {
                gguf_set_val_u32(b.g, (p + ".leading_dense_block_count").c_str(), static_cast<uint32_t>(s.lead_dense));
            }
        }
    } else {
        gguf_set_val_u32(b.g, (p + ".feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff));
        gguf_set_val_u32(b.g, (p + ".wkv.head_size").c_str(), static_cast<uint32_t>(s.wkv_hd));
        gguf_set_val_u32(b.g, (p + ".token_shift_count").c_str(), 2);
        gguf_set_val_f32(b.g, (p + ".attention.layer_norm_epsilon").c_str(), 1e-5f);
        if (!s.is_rwkv7) {
            gguf_set_val_u32(b.g, (p + ".time_mix_extra_dim").c_str(), 8);
            gguf_set_val_u32(b.g, (p + ".time_decay_extra_dim").c_str(), 8);
        } else {
            gguf_set_val_u32(b.g, (p + ".attention.decay_lora_rank").c_str(), 8);
            gguf_set_val_u32(b.g, (p + ".attention.iclr_lora_rank").c_str(), 8);
            gguf_set_val_u32(b.g, (p + ".attention.value_residual_mix_lora_rank").c_str(), 8);
            gguf_set_val_u32(b.g, (p + ".attention.gate_lora_rank").c_str(), 8);
        }
    }

    b.add2("token_embd.weight", s.n_embd, s.n_vocab);
    if (s.is_rwkv) {
        b.add1("token_embd_norm.weight", s.n_embd, 1.0f, true);
        b.add1("token_embd_norm.bias", s.n_embd, 0.0f, true);
        b.add1("output_norm.weight", s.n_embd, 1.0f, true);
        b.add1("output_norm.bias", s.n_embd, 0.0f, true);
        b.add2("output.weight", s.n_embd, s.n_vocab);
        for (int64_t il = 0; il < s.n_layers; ++il) {
            const std::string lp = "blk." + std::to_string(il) + ".";
            b.add1(lp + "attn_norm.weight", s.n_embd, 1.0f, true);
            b.add1(lp + "attn_norm.bias", s.n_embd, 0.0f, true);
            b.add1(lp + "ffn_norm.weight", s.n_embd, 1.0f, true);
            b.add1(lp + "ffn_norm.bias", s.n_embd, 0.0f, true);
            b.add2(lp + "time_mix_key.weight", s.n_embd, s.n_embd);
            b.add2(lp + "time_mix_value.weight", s.n_embd, s.n_embd);
            b.add2(lp + "time_mix_receptance.weight", s.n_embd, s.n_embd);
            b.add2(lp + "time_mix_output.weight", s.n_embd, s.n_embd);
            b.add1(lp + "time_mix_ln.weight", s.n_embd, 1.0f, true);
            b.add1(lp + "time_mix_ln.bias", s.n_embd, 0.0f, true);
            b.add3(lp + "channel_mix_lerp_k.weight", s.n_embd, 1, 1);
            b.add2(lp + "channel_mix_key.weight", s.n_embd, s.n_ff);
            b.add2(lp + "channel_mix_value.weight", s.n_ff, s.n_embd);
            if (!s.is_rwkv7) {
                b.add3(lp + "time_mix_lerp_x.weight", s.n_embd, 1, 1);
                b.add4(lp + "time_mix_lerp_fused.weight", s.n_embd, 1, 1, 5);
                b.add2(lp + "time_mix_w1.weight", s.n_embd, 40);
                b.add3(lp + "time_mix_w2.weight", 8, s.n_embd, 5);
                b.add2(lp + "time_mix_first.weight", s.wkv_hd, s.n_embd / s.wkv_hd);
                b.add1(lp + "time_mix_decay.weight", s.n_embd, -1.0f, true);
                b.add2(lp + "time_mix_decay_w1.weight", s.n_embd, 8);
                b.add2(lp + "time_mix_decay_w2.weight", 8, s.n_embd);
                b.add2(lp + "time_mix_gate.weight", s.n_embd, s.n_embd);
                b.add3(lp + "channel_mix_lerp_r.weight", s.n_embd, 1, 1);
                b.add2(lp + "channel_mix_receptance.weight", s.n_embd, s.n_embd);
            } else {
                b.add4(lp + "time_mix_lerp_fused.weight", s.n_embd, 1, 1, 6);
                b.add1(lp + "time_mix_w0.weight", s.n_embd, -0.5f, true);
                b.add2(lp + "time_mix_w1.weight", s.n_embd, 8);
                b.add2(lp + "time_mix_w2.weight", 8, s.n_embd);
                b.add1(lp + "time_mix_a0.weight", s.n_embd, 0.0f, true);
                b.add2(lp + "time_mix_a1.weight", s.n_embd, 8);
                b.add2(lp + "time_mix_a2.weight", 8, s.n_embd);
                if (il > 0) {
                    b.add1(lp + "time_mix_v0.weight", s.n_embd, 0.0f, true);
                    b.add2(lp + "time_mix_v1.weight", s.n_embd, 8);
                    b.add2(lp + "time_mix_v2.weight", 8, s.n_embd);
                }
                b.add2(lp + "time_mix_g1.weight", s.n_embd, 8);
                b.add2(lp + "time_mix_g2.weight", 8, s.n_embd);
                b.add1(lp + "time_mix_k_k.weight", s.n_embd, 0.2f, true);
                b.add1(lp + "time_mix_k_a.weight", s.n_embd, 0.2f, true);
                b.add1(lp + "time_mix_r_k.weight", s.n_embd, 0.1f, true);
            }
        }
        b.write(path);
        return;
    }

    b.add1(s.is_lfm ? "token_embd_norm.weight" : "output_norm.weight", s.n_embd, 1.0f, true);
    if (!s.tied) { b.add2("output.weight", s.n_embd, s.n_vocab); }
    const bool pure_ssm = (p == "mamba" || p == "mamba2");
    const bool single_sub = pure_ssm || s.is_nemotron;
    for (int64_t il = 0; il < s.n_layers; ++il) {
        const std::string lp = "blk." + std::to_string(il) + ".";
        b.add1(lp + "attn_norm.weight", s.n_embd, 1.0f, true);
        const uint32_t hkv_i = s.hkv_arr.empty() ? static_cast<uint32_t>(s.n_head_kv) : s.hkv_arr[static_cast<size_t>(il)];
        const uint32_t ff_i  = s.ff_arr.empty()  ? static_cast<uint32_t>(s.n_ff)      : s.ff_arr[static_cast<size_t>(il)];
        const bool is_ffn_only = s.is_nemotron && ff_i > 0;
        const bool is_attn = s.is_parallel || (hkv_i > 0 && !is_ffn_only);
        const bool is_ssm_l = s.is_parallel || (hkv_i == 0 && !is_ffn_only);
        if (is_ssm_l) {
            if (s.is_lfm) {
                b.add2(lp + "shortconv.conv.weight", s.l_cache, s.n_embd);
                b.add2(lp + "shortconv.in_proj.weight", s.n_embd, 3 * s.n_embd);
                b.add2(lp + "shortconv.out_proj.weight", s.n_embd, s.n_embd);
            } else if (s.is_m1) {
                b.add2(lp + "ssm_in.weight", s.n_embd, 2 * s.d_inner);
                b.add2(lp + "ssm_conv1d.weight", s.d_conv, s.d_inner);
                b.add1(lp + "ssm_conv1d.bias", s.d_inner, 0.0f, true);
                b.add2(lp + "ssm_x.weight", s.d_inner, s.dt_rank + 2 * s.d_state);
                b.add2(lp + "ssm_dt.weight", s.dt_rank, s.d_inner);
                b.add1(lp + "ssm_dt.bias", s.d_inner, -1.0f, true);
                b.add2(lp + "ssm_a", s.d_state, s.d_inner, -0.5f, true);
                if (!s.omit_ssm_d) { b.add1(lp + "ssm_d", s.d_inner, 0.5f, true); }
                b.add2(lp + "ssm_out.weight", s.d_inner, s.n_embd);
                if (s.dt_b_c_rms) {
                    b.add1(lp + "ssm_dt_norm.weight", s.dt_rank, 1.0f, true);
                    b.add1(lp + "ssm_b_norm.weight", s.d_state, 1.0f, true);
                    b.add1(lp + "ssm_c_norm.weight", s.d_state, 1.0f, true);
                }
            } else {
                const int64_t cdim = s.d_inner + 2 * s.n_group * s.d_state;
                b.add2(lp + "ssm_in.weight", s.n_embd, s.d_inner + cdim + s.dt_rank);
                b.add2(lp + "ssm_conv1d.weight", s.d_conv, cdim);
                b.add1(lp + "ssm_conv1d.bias", cdim, 0.0f, true);
                b.add1(lp + "ssm_dt.bias", s.dt_rank, -1.0f, true);
                b.add2(lp + "ssm_a", 1, s.dt_rank, -0.5f, true);
                if (!s.omit_ssm_d) { b.add1(lp + "ssm_d", s.dt_rank, 0.5f, true); }
                b.add1(lp + "ssm_norm.weight", s.d_inner / s.n_group, 1.0f, true);
                b.add2(lp + "ssm_out.weight", s.d_inner, s.n_embd);
            }
        }
        if (is_attn) {
            b.add2(lp + "attn_q.weight", s.n_embd, s.n_head * s.hd);
            b.add2(lp + "attn_k.weight", s.n_embd, hkv_i * s.hd);
            b.add2(lp + "attn_v.weight", s.n_embd, hkv_i * s.hd);
            b.add2(lp + "attn_output.weight", s.n_head * s.hd, s.n_embd);
            if (s.qk_norm) {
                b.add1(lp + "attn_q_norm.weight", s.hd, 1.0f, true);
                b.add1(lp + "attn_k_norm.weight", s.hd, 1.0f, true);
            }
        }
        if (single_sub && !is_ffn_only) { continue; }
        if (!single_sub) { b.add1(lp + "ffn_norm.weight", s.n_embd, 1.0f, true); }
        const bool moe_l = s.has_moe && (s.is_nemotron ? is_ffn_only
                                       : (s.is_jamba ? is_attn : (il >= s.lead_dense)));
        if (moe_l) {
            b.add2(lp + "ffn_gate_inp.weight", s.n_embd, s.n_exp);
            if (s.moe_ungated) {
                b.add1(lp + "exp_probs_b.bias", s.n_exp, 0.0f, true);
                b.add3(lp + "ffn_up_exps.weight", s.n_embd, s.n_ff_exp, s.n_exp);
                b.add3(lp + "ffn_down_exps.weight", s.n_ff_exp, s.n_embd, s.n_exp);
                b.add2(lp + "ffn_up_shexp.weight", s.n_embd, s.n_ff_sh);
                b.add2(lp + "ffn_down_shexp.weight", s.n_ff_sh, s.n_embd);
            } else {
                b.add3(lp + "ffn_gate_exps.weight", s.n_embd, s.n_ff_exp, s.n_exp);
                b.add3(lp + "ffn_up_exps.weight", s.n_embd, s.n_ff_exp, s.n_exp);
                b.add3(lp + "ffn_down_exps.weight", s.n_ff_exp, s.n_embd, s.n_exp);
                if (s.has_shexp) {
                    b.add2(lp + "ffn_gate_shexp.weight", s.n_embd, s.n_ff_sh);
                    b.add2(lp + "ffn_up_shexp.weight", s.n_embd, s.n_ff_sh);
                    b.add2(lp + "ffn_down_shexp.weight", s.n_ff_sh, s.n_embd);
                }
            }
        } else if (s.relu_sqr) {
            b.add2(lp + "ffn_up.weight", s.n_embd, ff_i);
            b.add2(lp + "ffn_down.weight", ff_i, s.n_embd);
        } else {
            b.add2(lp + "ffn_gate.weight", s.n_embd, ff_i);
            b.add2(lp + "ffn_up.weight", s.n_embd, ff_i);
            b.add2(lp + "ffn_down.weight", ff_i, s.n_embd);
        }
    }
    b.write(path);
}

void run_c_abi_e2e(const std::string & dir, const Spec & s) {
    const std::string path = dir + "/" + s.arch + ".gguf";
    write_ssm_gguf(s, path);

    zwaan_engine_params_t ep = zwaan_engine_default_params();
    zwaan_engine_t * eng = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng != nullptr, s.arch + " engine_create");
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * mdl = nullptr;
    const zwaan_status_t ls = zwaan_model_load(eng, path.c_str(), &mp, &mdl);
    check(ls == ZWAAN_STATUS_OK && mdl != nullptr, s.arch + " model_load: " + (ls == ZWAAN_STATUS_OK ? "ok" : zwaan_last_error_message()));
    if (ls != ZWAAN_STATUS_OK || !mdl) { zwaan_engine_free(eng); return; }

    zwaan_model_info_t info{};
    check(zwaan_model_get_info(mdl, &info) == ZWAAN_STATUS_OK && info.has_recurrent_state, s.arch + " model_get_info recurrent=1");

    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 32; cp.n_batch = 8; cp.n_ubatch = 8; cp.n_seq_max = 2;
    cp.kv_offload = false; cp.flash_attn = false; cp.kv_type_k = ZWAAN_KV_DTYPE_F32; cp.kv_type_v = ZWAAN_KV_DTYPE_F32;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    zwaan_context_t * ctx = nullptr;
    const zwaan_status_t cs = zwaan_context_create(mdl, &cp, &ctx);
    check(cs == ZWAAN_STATUS_OK && ctx != nullptr, s.arch + " context_create: " + (cs == ZWAAN_STATUS_OK ? "ok" : zwaan_last_error_message()));
    if (cs == ZWAAN_STATUS_OK && ctx) {
        const zwaan_token_t prompt[4] = {1, 3, 5, 2};
        check(zwaan_eval_prefill(ctx, 0, prompt, 4, 0, true) == ZWAAN_STATUS_OK, s.arch + " prefill(4)");
        zwaan_logits_view_t lv{};
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && lv.vocab_size == s.n_vocab &&
              finite_nonzero(lv.data, lv.vocab_size), s.arch + " prefill logits finite & non-zero");
        std::vector<float> pre_lg(lv.data, lv.data + lv.vocab_size);
        check(zwaan_eval_decode(ctx, 0, 7, 4, true) == ZWAAN_STATUS_OK, s.arch + " decode(1)");
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK &&
              finite_nonzero(lv.data, lv.vocab_size), s.arch + " decode logits finite & non-zero");
        check(zwaan_seq_reset(ctx, 0) == ZWAAN_STATUS_OK, s.arch + " seq_reset");
        check(zwaan_eval_prefill(ctx, 0, prompt, 4, 0, true) == ZWAAN_STATUS_OK, s.arch + " post-reset prefill(4)");
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK, s.arch + " post-reset logits");
        float max_d = 0.0f;
        for (int32_t i = 0; i < lv.vocab_size; ++i) { max_d = std::max(max_d, std::fabs(lv.data[i] - pre_lg[static_cast<size_t>(i)])); }
        check(max_d < 1e-4f, s.arch + " post-reset determinism max_diff=" + std::to_string(max_d));
        check(zwaan_kv_rollback(ctx, 0, 2, -1) == ZWAAN_STATUS_UNSUPPORTED, s.arch + " uncheckpointed rollback fails closed");
        zwaan_context_free(ctx);
    }

    // Paged checkpoint seal/rollback/fork via Qwen2Runner on pure-SSM (mamba2), ShortConv hybrid (lfm2), and rwkv7.
    if (s.arch == "mamba2" || s.arch == "lfm2" || s.arch == "rwkv7") {
        zwaan::native::WeightMaterializeOptions wo{};
        wo.n_gpu_layers = 0; wo.use_mmap = false;
        std::unique_ptr<zwaan::native::NativeWeightModel> wm;
        auto mr = zwaan::native::NativeWeightModel::load(path, wo, wm);
        check(mr.ok && wm != nullptr, s.arch + " NativeWeightModel::load(ckpt): " + mr.error);
        if (mr.ok && wm) {
            zwaan::native::Qwen2ContextConfig qc{};
            qc.n_ctx = 32; qc.n_ubatch = 8; qc.n_seq_max = 2;
            qc.kv_offload = false; qc.paged_kv = true; qc.paged_block_size = 16;
            qc.paged_prefix_cache = true; qc.enable_recurrent_tx_backups = true;
            qc.kv_type_k = GGML_TYPE_F32; qc.kv_type_v = GGML_TYPE_F32;
            qc.attn_dispatch = zwaan::native::AttentionDispatch::Standard;
            qc.n_threads = 2; qc.n_threads_batch = 2;
            std::unique_ptr<zwaan::native::Qwen2Runner> runner;
            auto cr = zwaan::native::Qwen2Runner::create(*wm, qc, runner);
            check(cr.ok() && runner != nullptr, s.arch + " paged runner create: " + cr.error);
            if (cr.ok() && runner) {
                const int32_t prompt[4] = {1, 3, 5, 2};
                check(runner->seq_set_isolation_domain(0, "shared").ok(), s.arch + " set domain(0)");
                check(runner->eval_seq_tokens(0, prompt, 4, 0, true).ok(), s.arch + " paged prefill");
                check(runner->seq_seal_prefix(0, 4).ok(), s.arch + " seal checkpoint(4)");
                check(runner->eval_seq_tokens(0, &prompt[2], 1, 4, true).ok(), s.arch + " paged decode(4)");
                const float * p1 = runner->logits_data(-1);
                check(finite_nonzero(p1, s.n_vocab), s.arch + " paged logits1");
                std::vector<float> lg1(p1, p1 + s.n_vocab);
                check(runner->kv_rollback_seq(0, 4, -1).ok(), s.arch + " rollback to checkpoint(4)");
                check(runner->eval_seq_tokens(0, &prompt[2], 1, 4, true).ok(), s.arch + " paged re-decode(4)");
                const float * p2 = runner->logits_data(-1);
                check(finite_nonzero(p2, s.n_vocab), s.arch + " paged logits2");
                float d = 0.0f;
                for (int32_t i = 0; i < s.n_vocab; ++i) { d = std::max(d, std::fabs(p2[i] - lg1[static_cast<size_t>(i)])); }
                check(d < 1e-4f, s.arch + " checkpoint rollback reproduces exact logits diff=" + std::to_string(d));
                int32_t s1 = -1, reused = 0;
                check(runner->seq_create(1, s1).ok() && s1 == 1, s.arch + " seq_create(1)");
                check(runner->kv_rollback_seq(0, 4, -1).ok(), s.arch + " rollback(4) before fork");
                check(!runner->seq_fork_prefix(0, s1, 4, reused).ok(), s.arch + " cross-domain fork denied");
                check(runner->seq_set_isolation_domain(s1, "shared").ok(), s.arch + " set domain(1)");
                auto fr = runner->seq_fork_prefix(0, s1, 4, reused);
                check(fr.ok() && reused == 4, s.arch + " fork sealed prefix(4): " + fr.error);
                if (fr.ok() && reused == 4) {
                    auto fdr = runner->eval_seq_tokens(s1, &prompt[2], 1, 4, true);
                    check(fdr.ok(), s.arch + " forked decode(4): " + fdr.error);
                    const float * p3 = runner->logits_data(-1);
                    check(finite_nonzero(p3, s.n_vocab), s.arch + " forked logits3");
                    if (finite_nonzero(p3, s.n_vocab)) {
                        float d2 = 0.0f;
                        for (int32_t i = 0; i < s.n_vocab; ++i) { d2 = std::max(d2, std::fabs(p3[i] - lg1[static_cast<size_t>(i)])); }
                        check(d2 < 1e-4f, s.arch + " forked seq matches exact logits diff=" + std::to_string(d2));
                    }
                }
            }
        }
    }
    zwaan_model_free(mdl);
    zwaan_engine_free(eng);
}

void run_negative_controls(const std::string & dir) {
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    zwaan_engine_t * eng = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK, "neg engine_create");
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;

    auto expect_load_fail = [&](const std::string & p, const std::string & label) {
        zwaan_model_t * m = nullptr;
        const zwaan_status_t st = zwaan_model_load(eng, p.c_str(), &mp, &m);
        check(st != ZWAAN_STATUS_OK && m == nullptr, "neg rejected: " + label);
        if (m) { zwaan_model_free(m); }
    };

    // 1. rwkv7 unaligned wkv_head_size=16 rejected cleanly
    { Spec s; s.arch = "rwkv7"; s.is_rwkv = true; s.is_rwkv7 = true; s.n_embd = 32; s.wkv_hd = 16;
      const std::string p = dir + "/bad_rwkv7.gguf"; write_ssm_gguf(s, p); expect_load_fail(p, "rwkv7 wkv_head_size=16"); }
    // 2. mamba missing required ssm_d rejected cleanly
    { Spec s; s.arch = "mamba"; s.is_m1 = true; s.omit_ssm_d = true;
      const std::string p = dir + "/bad_mamba_no_d.gguf"; write_ssm_gguf(s, p); expect_load_fail(p, "mamba missing ssm_d"); }
    // 3. mamba conv_kernel=1 rejected cleanly
    { Spec s; s.arch = "mamba"; s.is_m1 = true; s.d_conv = 1;
      const std::string p = dir + "/bad_mamba_k1.gguf"; write_ssm_gguf(s, p); expect_load_fail(p, "mamba conv_kernel=1"); }
    // 4. Deferred families remain fail-closed (kimi-linear, rwkv6qwen2, bitnet, bert)
    for (const char * da : {"kimi-linear", "rwkv6qwen2", "bitnet", "bert"}) {
        const std::string p = dir + "/deferred_" + da + ".gguf";
        GgufBuilder b;
        gguf_set_val_str(b.g, "general.architecture", da);
        gguf_set_val_u32(b.g, (std::string(da) + ".block_count").c_str(), 1);
        b.write(p);
        expect_load_fail(p, std::string("deferred ") + da);
    }
    zwaan_engine_free(eng);
}

} // namespace

int main() {
    std::string tmpl = (std::filesystem::temp_directory_path() / "zwaan_hybrid_e2e_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back('\0');
    char * d = mkdtemp(buf.data());
    if (!d) { std::fprintf(stderr, "[FAIL] mkdtemp\n"); return 1; }
    const std::string dir(d);

    std::vector<Spec> specs;
    // 1. mamba
    { Spec s; s.arch = "mamba"; s.is_m1 = true; s.dt_rank = 8; s.n_head = 0; s.n_head_kv = 0; s.hd = 0; s.n_ff = 0; specs.push_back(s); }
    // 2. mamba2
    { Spec s; s.arch = "mamba2"; s.is_m2 = true; s.n_head = 0; s.n_head_kv = 0; s.hd = 0; s.n_ff = 0; specs.push_back(s); }
    // 3. jamba
    { Spec s; s.arch = "jamba"; s.is_m1 = true; s.is_jamba = true; s.dt_rank = 8; s.dt_b_c_rms = true; s.has_moe = true;
      s.h_arr = {4, 4}; s.hkv_arr = {0, 2}; s.ff_arr = {64, 64}; specs.push_back(s); }
    // 4. falcon-h1
    { Spec s; s.arch = "falcon-h1"; s.is_parallel = true; s.rope_dim = 8; specs.push_back(s); }
    // 5. nemotron_h
    { Spec s; s.arch = "nemotron_h"; s.is_m2 = true; s.is_nemotron = true; s.relu_sqr = true; s.n_layers = 3;
      s.h_arr = {0, 0, 4}; s.hkv_arr = {0, 0, 2}; s.ff_arr = {0, 64, 0}; specs.push_back(s); }
    // 6. nemotron_h_moe
    { Spec s; s.arch = "nemotron_h_moe"; s.is_m2 = true; s.is_nemotron = true; s.relu_sqr = true; s.has_moe = true; s.moe_ungated = true; s.has_shexp = true;
      s.n_head = 0; s.n_head_kv = 0; s.hd = 0; s.h_arr = {0, 0}; s.hkv_arr = {0, 0}; s.ff_arr = {0, 64}; specs.push_back(s); }
    // 7. granitehybrid
    { Spec s; s.arch = "granitehybrid"; s.is_m2 = true; s.is_granite = true; s.rope_dim = 8; s.has_moe = true; s.has_shexp = true;
      s.h_arr = {4, 4}; s.hkv_arr = {0, 2}; s.ff_arr = {64, 64}; specs.push_back(s); }
    // 8. lfm2
    { Spec s; s.arch = "lfm2"; s.is_lfm = true; s.is_shortconv = true; s.rope_dim = 8; s.qk_norm = true;
      s.h_arr = {4, 4}; s.hkv_arr = {0, 2}; s.ff_arr = {64, 64}; specs.push_back(s); }
    // 9. lfm2moe
    { Spec s; s.arch = "lfm2moe"; s.is_lfm = true; s.is_shortconv = true; s.rope_dim = 8; s.qk_norm = true; s.has_moe = true; s.lead_dense = 1;
      s.h_arr = {4, 4}; s.hkv_arr = {0, 2}; s.ff_arr = {64, 64}; specs.push_back(s); }
    // 10. rwkv6
    { Spec s; s.arch = "rwkv6"; s.is_rwkv = true; s.n_embd = 32; s.wkv_hd = 16; specs.push_back(s); }
    // 11. rwkv7
    { Spec s; s.arch = "rwkv7"; s.is_rwkv = true; s.is_rwkv7 = true; s.n_embd = 128; s.wkv_hd = 64; specs.push_back(s); }

    for (const auto & s : specs) { run_c_abi_e2e(dir, s); }
    run_negative_controls(dir);

    std::error_code ec; std::filesystem::remove_all(dir, ec);
    std::printf("[z10f_hybrid_e2e] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
