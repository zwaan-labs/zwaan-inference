// Zwaan Z10-Final End-to-End C99 ABI Verification for the 15 Wired SSM/ShortConv/Hybrid/RWKV/BitNet Families.
// Exercises zwaan_engine_create -> zwaan_model_load -> zwaan_model_get_info -> zwaan_context_create(_paged)
// -> zwaan_eval_prefill -> zwaan_context_get_logits_view -> zwaan_eval_decode -> zwaan_seq_reset
// -> checkpoint seal/rollback -> cleanup, plus negative fail-closed controls.

#include "zwaan_engine.h"
#include "zwaan_hybrid_dispatch.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_ssm_ops.h"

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
    void add2_q(const std::string & nm, int64_t n0, int64_t n1, ggml_type qtype) {
        if (qtype == GGML_TYPE_F32) { add2(nm, n0, n1); return; }
        ggml_tensor * t = ggml_new_tensor_2d(c, qtype, n0, n1);
        ggml_set_name(t, nm.c_str());
        std::vector<float> f32(static_cast<size_t>(n0 * n1));
        for (float & v : f32) { v = rng.next(0.6f); }
        const ggml_type_traits * tr = ggml_get_type_traits(qtype);
        const size_t row_b = ggml_row_size(qtype, n0);
        uint8_t * dst = static_cast<uint8_t *>(t->data);
        for (int64_t r = 0; r < n1; ++r) {
            tr->from_float_ref(f32.data() + static_cast<size_t>(r * n0), dst + static_cast<size_t>(r) * row_b, n0);
        }
        gguf_add_tensor(g, t);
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
    std::string tag;
    int64_t n_layers = 2, n_embd = 32, n_vocab = 24, n_ff = 64;
    int64_t n_head = 4, n_head_kv = 2, hd = 8, rope_dim = 0;
    int64_t d_conv = 4, d_inner = 64, d_state = 8, dt_rank = 4, n_group = 2;
    int64_t l_cache = 3;
    int64_t wkv_hd = 16;
    bool is_m1 = false, is_m2 = false, is_shortconv = false, is_parallel = false, is_rwkv = false, is_rwkv7 = false;
    bool is_hybrid_mlp = false, is_plamo2 = false, is_bitnet = false, bitnet_relu_sqr = false;
    bool is_nemotron = false, is_lfm = false, is_jamba = false, is_granite = false;
    bool real_hf_norms = false;
    bool dt_b_c_rms = false, qk_norm = false, relu_sqr = false, omit_ssm_d = false;
    bool has_moe = false, moe_ungated = false, has_shexp = false, tied = false;
    int64_t n_exp = 4, n_exp_used = 2, n_ff_exp = 32, n_ff_sh = 32, lead_dense = 0;
    ggml_type weight_qtype = GGML_TYPE_F32;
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
        if (s.is_bitnet && s.bitnet_relu_sqr) {
            gguf_set_val_bool(b.g, "bitnet.use_relu_sqr", true);
        }
        if (s.is_m1 || s.is_m2 || s.is_parallel) {
            gguf_set_val_u32(b.g, (p + ".ssm.conv_kernel").c_str(), static_cast<uint32_t>(s.d_conv));
            gguf_set_val_u32(b.g, (p + ".ssm.inner_size").c_str(), static_cast<uint32_t>(s.d_inner));
            gguf_set_val_u32(b.g, (p + ".ssm.state_size").c_str(), static_cast<uint32_t>(s.d_state));
            gguf_set_val_u32(b.g, (p + ".ssm.time_step_rank").c_str(), static_cast<uint32_t>(s.dt_rank));
            if (s.is_m2 || s.is_parallel) {
                gguf_set_val_u32(b.g, (p + ".ssm.group_count").c_str(), static_cast<uint32_t>(s.n_group));
            } else if (s.is_plamo2) {
                gguf_set_val_u32(b.g, (p + ".ssm.group_count").c_str(), 0);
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
    if (s.is_bitnet) {
        b.add1("output_norm.weight", s.n_embd, 1.0f, true);
        if (!s.tied) { b.add2("output.weight", s.n_embd, s.n_vocab); }
        for (int64_t il = 0; il < s.n_layers; ++il) {
            const std::string lp = "blk." + std::to_string(il) + ".";
            b.add1(lp + "attn_norm.weight", s.n_embd, 1.0f, true);
            b.add1(lp + "attn_sub_norm.weight", s.n_embd, 1.0f, true);
            b.add2_q(lp + "attn_q.weight", s.n_embd, s.n_head * s.hd, s.weight_qtype);
            b.add2_q(lp + "attn_k.weight", s.n_embd, s.n_head_kv * s.hd, s.weight_qtype);
            b.add2_q(lp + "attn_v.weight", s.n_embd, s.n_head_kv * s.hd, s.weight_qtype);
            b.add2_q(lp + "attn_output.weight", s.n_head * s.hd, s.n_embd, s.weight_qtype);
            b.add1(lp + "ffn_norm.weight", s.n_embd, 1.0f, true);
            b.add1(lp + "ffn_sub_norm.weight", s.n_ff, 1.0f, true);
            b.add2_q(lp + "ffn_gate.weight", s.n_embd, s.n_ff, s.weight_qtype);
            b.add2_q(lp + "ffn_up.weight", s.n_embd, s.n_ff, s.weight_qtype);
            b.add2_q(lp + "ffn_down.weight", s.n_ff, s.n_embd, s.weight_qtype);
        }
        b.write(path);
        return;
    }
    if (s.is_rwkv) {
        if (!s.is_hybrid_mlp) {
            b.add1("token_embd_norm.weight", s.n_embd, 1.0f, true);
            b.add1("token_embd_norm.bias", s.n_embd, 0.0f, true);
            b.add1("output_norm.bias", s.n_embd, 0.0f, true);
        }
        b.add1("output_norm.weight", s.n_embd, 1.0f, true);
        if (!s.tied) { b.add2("output.weight", s.n_embd, s.n_vocab); }
        for (int64_t il = 0; il < s.n_layers; ++il) {
            const std::string lp = "blk." + std::to_string(il) + ".";
            b.add1(lp + "attn_norm.weight", s.n_embd, 1.0f, true);
            const std::string n2 = (!s.is_hybrid_mlp && s.real_hf_norms) ? "attn_norm_2" : "ffn_norm";
            b.add1(lp + n2 + ".weight", s.n_embd, 1.0f, true);
            if (!s.is_hybrid_mlp) {
                b.add1(lp + "attn_norm.bias", s.n_embd, 0.0f, true);
                b.add1(lp + n2 + ".bias", s.n_embd, 0.0f, true);
                b.add1(lp + "time_mix_ln.weight", s.n_embd, 1.0f, true);
                b.add1(lp + "time_mix_ln.bias", s.n_embd, 0.0f, true);
                b.add3(lp + "channel_mix_lerp_k.weight", s.n_embd, 1, 1);
                b.add2(lp + "channel_mix_key.weight", s.n_embd, s.n_ff);
                b.add2(lp + "channel_mix_value.weight", s.n_ff, s.n_embd);
            } else {
                b.add2(lp + "ffn_gate.weight", s.n_embd, s.n_ff);
                b.add2(lp + "ffn_up.weight", s.n_embd, s.n_ff);
                b.add2(lp + "ffn_down.weight", s.n_ff, s.n_embd);
            }
            b.add2(lp + "time_mix_key.weight", s.n_embd, s.n_embd);
            b.add2(lp + "time_mix_value.weight", s.n_embd, s.n_embd);
            b.add2(lp + "time_mix_receptance.weight", s.n_embd, s.n_embd);
            b.add2(lp + "time_mix_output.weight", s.n_embd, s.n_embd);
            if (!s.is_rwkv7) {
                b.add3(lp + "time_mix_lerp_x.weight", s.n_embd, 1, 1);
                b.add4(lp + "time_mix_lerp_fused.weight", s.n_embd, 1, 1, 5);
                b.add2(lp + "time_mix_w1.weight", s.n_embd, 40);
                b.add3(lp + "time_mix_w2.weight", 8, s.n_embd, 5);
                if (!s.is_hybrid_mlp) {
                    b.add2(lp + "time_mix_first.weight", s.wkv_hd, s.n_embd / s.wkv_hd);
                    b.add3(lp + "channel_mix_lerp_r.weight", s.n_embd, 1, 1);
                    b.add2(lp + "channel_mix_receptance.weight", s.n_embd, s.n_embd);
                }
                b.add1(lp + "time_mix_decay.weight", s.n_embd, -1.0f, true);
                b.add2(lp + "time_mix_decay_w1.weight", s.n_embd, 8);
                b.add2(lp + "time_mix_decay_w2.weight", 8, s.n_embd);
                b.add2(lp + "time_mix_gate.weight", s.n_embd, s.n_embd);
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
            } else if (s.is_plamo2) {
                const int64_t dt_dim = std::max<int64_t>(64, s.n_embd / 16);
                const std::string sfx = s.real_hf_norms ? "" : ".weight";
                b.add2(lp + "ssm_in.weight", s.n_embd, 2 * s.d_inner);
                b.add2(lp + "ssm_conv1d.weight", s.d_conv, s.d_inner);
                b.add2(lp + "ssm_x.weight", s.d_inner, dt_dim + 2 * s.d_state);
                b.add2(lp + "ssm_dt.weight", dt_dim, s.dt_rank);
                b.add1(lp + "ssm_dt.bias", s.dt_rank, -1.0f, true);
                b.add1(lp + "ssm_a", s.dt_rank, -0.5f, true);
                b.add1(lp + "ssm_d", s.dt_rank, 0.5f, true);
                b.add1(lp + "ssm_dt_norm" + sfx, dt_dim, 1.0f, true);
                b.add1(lp + "ssm_b_norm" + sfx, s.d_state, 1.0f, true);
                b.add1(lp + "ssm_c_norm" + sfx, s.d_state, 1.0f, true);
                b.add2(lp + "ssm_out.weight", s.d_inner, s.n_embd);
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
            if (s.is_plamo2) {
                const uint32_t h_i = s.h_arr.empty() ? static_cast<uint32_t>(s.n_head) : s.h_arr[static_cast<size_t>(il)];
                b.add2(lp + "attn_qkv.weight", s.n_embd, s.hd * (h_i + 2 * hkv_i));
                b.add2(lp + "attn_q_norm.weight", s.hd, h_i, 1.0f, true);
                b.add2(lp + "attn_k_norm.weight", s.hd, hkv_i, 1.0f, true);
                b.add2(lp + "attn_output.weight", h_i * s.hd, s.n_embd);
            } else {
                b.add2(lp + "attn_q.weight", s.n_embd, s.n_head * s.hd);
                b.add2(lp + "attn_k.weight", s.n_embd, hkv_i * s.hd);
                b.add2(lp + "attn_v.weight", s.n_embd, hkv_i * s.hd);
                b.add2(lp + "attn_output.weight", s.n_head * s.hd, s.n_embd);
                if (s.qk_norm) {
                    b.add1(lp + "attn_q_norm.weight", s.hd, 1.0f, true);
                    b.add1(lp + "attn_k_norm.weight", s.hd, 1.0f, true);
                }
            }
        }
        if (s.is_plamo2) {
            const std::string sfx = s.real_hf_norms ? "" : ".weight";
            b.add1(lp + "post_attention_norm" + sfx, s.n_embd, 1.0f, true);
            b.add1(lp + "ffn_norm.weight", s.n_embd, 1.0f, true);
            b.add2(lp + "ffn_up.weight", s.n_embd, 2 * ff_i);
            b.add2(lp + "ffn_down.weight", ff_i, s.n_embd);
            b.add1(lp + "post_ffw_norm" + sfx, s.n_embd, 1.0f, true);
            continue;
        }
        if (single_sub && !is_ffn_only) { continue; }
        if (!single_sub) { b.add1(lp + ((s.is_parallel && s.real_hf_norms) ? "ffn_norm" : "ffn_norm.weight"), s.n_embd, 1.0f, true); }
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
    const std::string label = s.tag.empty() ? s.arch : s.tag;
    const std::string path = dir + "/" + label + ".gguf";
    write_ssm_gguf(s, path);

    zwaan_engine_params_t ep = zwaan_engine_default_params();
    zwaan_engine_t * eng = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng != nullptr, label + " engine_create");
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * mdl = nullptr;
    const zwaan_status_t ls = zwaan_model_load(eng, path.c_str(), &mp, &mdl);
    check(ls == ZWAAN_STATUS_OK && mdl != nullptr, label + " model_load: " + (ls == ZWAAN_STATUS_OK ? "ok" : zwaan_last_error_message()));
    if (ls != ZWAAN_STATUS_OK || !mdl) { zwaan_engine_free(eng); return; }

    zwaan_model_info_t info{};
    check(zwaan_model_get_info(mdl, &info) == ZWAAN_STATUS_OK && info.has_recurrent_state == !s.is_bitnet,
          label + " model_get_info recurrent=" + (s.is_bitnet ? "0" : "1"));

    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 32; cp.n_batch = 8; cp.n_ubatch = 8; cp.n_seq_max = 2;
    cp.kv_offload = false; cp.flash_attn = false; cp.kv_type_k = ZWAAN_KV_DTYPE_F32; cp.kv_type_v = ZWAAN_KV_DTYPE_F32;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    zwaan_context_t * ctx = nullptr;
    const zwaan_status_t cs = zwaan_context_create(mdl, &cp, &ctx);
    check(cs == ZWAAN_STATUS_OK && ctx != nullptr, label + " context_create: " + (cs == ZWAAN_STATUS_OK ? "ok" : zwaan_last_error_message()));
    if (cs == ZWAAN_STATUS_OK && ctx) {
        const zwaan_token_t prompt[4] = {1, 3, 5, 2};
        check(zwaan_eval_prefill(ctx, 0, prompt, 4, 0, true) == ZWAAN_STATUS_OK, label + " prefill(4)");
        zwaan_logits_view_t lv{};
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && lv.vocab_size == s.n_vocab &&
              finite_nonzero(lv.data, lv.vocab_size), label + " prefill logits finite & non-zero");
        std::vector<float> pre_lg(lv.data, lv.data + lv.vocab_size);
        check(zwaan_eval_decode(ctx, 0, 7, 4, true) == ZWAAN_STATUS_OK, label + " decode(1)");
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK &&
              finite_nonzero(lv.data, lv.vocab_size), label + " decode logits finite & non-zero");
        if (s.is_bitnet) {
            std::vector<float> dec_lg(lv.data, lv.data + lv.vocab_size);
            check(zwaan_kv_rollback(ctx, 0, 4, -1) == ZWAAN_STATUS_OK, label + " kv_rollback(4)");
            check(zwaan_eval_decode(ctx, 0, 7, 4, true) == ZWAAN_STATUS_OK, label + " post-rollback decode(1)");
            check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK, label + " post-rollback logits");
            float rd = 0.0f;
            for (int32_t i = 0; i < lv.vocab_size; ++i) { rd = std::max(rd, std::fabs(lv.data[i] - dec_lg[static_cast<size_t>(i)])); }
            check(rd < 1e-4f, label + " kv_rollback determinism diff=" + std::to_string(rd));
        }
        check(zwaan_seq_reset(ctx, 0) == ZWAAN_STATUS_OK, label + " seq_reset");
        check(zwaan_eval_prefill(ctx, 0, prompt, 4, 0, true) == ZWAAN_STATUS_OK, label + " post-reset prefill(4)");
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK, label + " post-reset logits");
        float max_d = 0.0f;
        for (int32_t i = 0; i < lv.vocab_size; ++i) { max_d = std::max(max_d, std::fabs(lv.data[i] - pre_lg[static_cast<size_t>(i)])); }
        check(max_d < 1e-4f, label + " post-reset determinism max_diff=" + std::to_string(max_d));
        if (!s.is_bitnet) {
            check(zwaan_kv_rollback(ctx, 0, 2, -1) == ZWAAN_STATUS_UNSUPPORTED, label + " uncheckpointed rollback fails closed");
        }
        zwaan_context_free(ctx);
    }

    // Verify upstream llama-model.cpp:3844,3882,3892,3910,3938-3939 RoPE mode (NeoX vs Normal vs None).
    {
        std::unique_ptr<zwaan::native::NativeGgufModel> gm;
        const auto gr = zwaan::native::NativeGgufModel::open(path, zwaan::native::LoaderOptions{}, gm);
        zwaan::native::ModelArchDesc ad{};
        const auto vr = (gr.ok() && gm) ? zwaan::native::validate_ssm_rwkv_bitnet_encoder_arch(*gm, ad)
                                        : zwaan::native::ArchValidationResult{false, gr.message};
        const zwaan::native::RopeMode exp_rope =
            (s.arch == "falcon-h1" || s.arch == "lfm2" || s.arch == "lfm2moe" ||
             s.arch == "plamo2" || s.arch == "bitnet") ? zwaan::native::RopeMode::Neox
          : (s.arch == "granitehybrid") ? zwaan::native::RopeMode::Normal
          : zwaan::native::RopeMode::None;
        check(vr.ok && ad.rope_mode == exp_rope, label + " rope_mode matches upstream");
    }

    // Paged checkpoint seal/rollback/fork via Qwen2Runner on mamba2, lfm2, rwkv7, and plamo2.
    if (s.arch == "mamba2" || s.arch == "lfm2" || s.arch == "rwkv7" || s.arch == "plamo2") {
        zwaan::native::WeightMaterializeOptions wo{};
        wo.n_gpu_layers = 0; wo.use_mmap = false;
        std::unique_ptr<zwaan::native::NativeWeightModel> wm;
        auto mr = zwaan::native::NativeWeightModel::load(path, wo, wm);
        check(mr.ok && wm != nullptr, label + " NativeWeightModel::load(ckpt): " + mr.error);
        if (mr.ok && wm && s.arch == "plamo2") {
            // Structural CUDA-safety invariants for plamo2 (F16 KV, contiguous rms_norm/set_rows inputs, F32 kq accum).
            zwaan::native::RecurrentStoreConfig rcfg{};
            std::string rerr;
            check(zwaan::native::ssm::build_recurrent_store_config(wm->arch(), 2, false, false, rcfg, &rerr), label + " graph recr cfg: " + rerr);
            zwaan::native::ZwaanBufferPool pool;
            ggml_backend_dev_t cdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_t cbe = cdev ? ggml_backend_dev_init(cdev, nullptr) : nullptr;
            check(cbe != nullptr, label + " graph cpu backend init");
            zwaan::native::RecurrentStateStore rstore;
            const auto rst = cbe ? rstore.allocate(pool, nullptr, nullptr, cbe, rcfg, &rerr) : zwaan::native::RecurrentStatus::InternalError;
            check(rst == zwaan::native::RecurrentStatus::Ok, label + " graph recr allocate: " + rerr);
            if (rst == zwaan::native::RecurrentStatus::Ok) {
                ggml_init_params gp{8ULL << 20, nullptr, true};
                ggml_context * gctx = ggml_init(gp);
                ggml_cgraph * gf = ggml_new_graph_custom(gctx, 2048, false);
                const auto & a = wm->arch();
                std::vector<ggml_tensor *> kl(static_cast<size_t>(a.n_layers), nullptr), vl(static_cast<size_t>(a.n_layers), nullptr);
                for (int64_t il = 0; il < a.n_layers; ++il) {
                    if (a.kv_source_at(il) >= -1) {
                        const int64_t w_k = a.head_kv_at(il) * a.head_dim_k_at(il);
                        const int64_t w_v = a.head_kv_at(il) * a.head_dim_v_at(il);
                        kl[static_cast<size_t>(il)] = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, w_k, 16);
                        vl[static_cast<size_t>(il)] = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, w_v, 16);
                    }
                }
                zwaan::native::Z10fHybridGraphInputs hi{};
                const std::vector<int32_t> oids = {0};
                check(zwaan::native::build_z10f_hybrid_graph(gctx, gf, *wm, rstore, kl, vl, 1, 1, 1, 8, oids, hi), label + " graph build(F16 KV, dec=1)");
                int n_rms = 0, n_sr = 0, n_kq = 0, n_rope = 0;
                bool rms_cont_ok = true, sr_cont_ok = true, kq_f32_ok = true, rope_neox_ok = true;
                const int n_nodes = ggml_graph_n_nodes(gf);
                for (int ni = 0; ni < n_nodes; ++ni) {
                    ggml_tensor * nd = ggml_graph_node(gf, ni);
                    if (nd->op == GGML_OP_RMS_NORM) { ++n_rms; if (!ggml_is_contiguous(nd->src[0])) { rms_cont_ok = false; } }
                    if (nd->op == GGML_OP_SET_ROWS) { ++n_sr; if (!ggml_is_contiguous(nd->src[1])) { sr_cont_ok = false; } }
                    if (nd->op == GGML_OP_SOFT_MAX && nd->src[0] && nd->src[0]->op == GGML_OP_MUL_MAT) {
                        ++n_kq;
                        if (ggml_prec_get_acc(nd->src[0]) != GGML_PREC_F32) { kq_f32_ok = false; }
                    }
                    if (nd->op == GGML_OP_ROPE) {
                        ++n_rope;
                        if (nd->op_params[2] != static_cast<int32_t>(zwaan::native::RopeMode::Neox)) { rope_neox_ok = false; }
                    }
                }
                check(n_rms > 0 && rms_cont_ok, label + " all GGML_OP_RMS_NORM inputs contiguous");
                check(n_sr > 0 && sr_cont_ok, label + " all GGML_OP_SET_ROWS src1 contiguous");
                check(n_kq > 0 && kq_f32_ok, label + " attention kq mul_mat uses GGML_PREC_F32");
                check(n_rope > 0 && rope_neox_ok, label + " GGML_OP_ROPE uses RopeMode::Neox");
                ggml_free(gctx);
                rstore.destroy();
            }
            if (cbe) { ggml_backend_free(cbe); }
        }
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

    // 1. rwkv7 & arwkv7 unaligned wkv_head_size=16 rejected cleanly
    for (const char * ra : {"rwkv7", "arwkv7"}) {
        Spec s; s.arch = ra; s.is_rwkv = true; s.is_rwkv7 = true; s.is_hybrid_mlp = (std::string(ra) == "arwkv7");
        s.n_embd = 32; s.wkv_hd = 16;
        const std::string p = dir + "/bad_" + ra + ".gguf"; write_ssm_gguf(s, p);
        expect_load_fail(p, std::string(ra) + " wkv_head_size=16");
    }
    // 2. bitnet GPU offload rejected cleanly (TQ1_0/TQ2_0 lack ggml-cuda kernels in 1579b02)
    check(zwaan::native::bitnet::ggml_supports_ternary_type(GGML_TYPE_TQ1_0, false) &&
          !zwaan::native::bitnet::ggml_supports_ternary_type(GGML_TYPE_TQ1_0, true) &&
          zwaan::native::bitnet::ggml_supports_ternary_type(GGML_TYPE_TQ2_0, false) &&
          !zwaan::native::bitnet::ggml_supports_ternary_type(GGML_TYPE_TQ2_0, true),
          "ternary capability matrix CPU=true GPU=false");
    {
        Spec s; s.arch = "bitnet"; s.is_bitnet = true; s.n_layers = 1; s.n_embd = 256; s.n_ff = 256;
        s.n_head = 4; s.n_head_kv = 2; s.hd = 64; s.rope_dim = 64; s.n_vocab = 64; s.tied = true;
        s.weight_qtype = GGML_TYPE_TQ1_0;
        const std::string p = dir + "/bitnet_gpu_neg.gguf"; write_ssm_gguf(s, p);
        std::unique_ptr<zwaan::native::NativeGgufModel> gg;
        auto gr = zwaan::native::NativeGgufModel::open(p, zwaan::native::LoaderOptions{}, gg);
        check(gr.ok() && gg != nullptr, "neg bitnet gguf open");
        if (gr.ok() && gg) {
            zwaan::native::ModelArchDesc ad{};
            auto vr = zwaan::native::extract_and_validate_arch(*gg, ad);
            check(vr.ok && ad.kind == zwaan::native::ArchKind::BitNet, "neg bitnet arch validate");
            ggml_tensor * te = nullptr, * tn = nullptr, * tnb = nullptr, * on = nullptr, * onb = nullptr, * out = nullptr;
            std::vector<zwaan::native::Qwen2LayerWeights> bl;
            zwaan::native::Z10fHybridExtraWeights ex{};
            bool tied = false;
            auto noop_reg = [](const std::string &, bool, ggml_tensor *&) -> zwaan::native::MaterializeResult { return {true, {}}; };
            auto r1 = zwaan::native::register_z10f_hybrid_weights(*gg, ad, 1, false, false, noop_reg, te, tn, tnb, on, onb, out, bl, ex, tied);
            auto r2 = zwaan::native::register_z10f_hybrid_weights(*gg, ad, 0, true, false, noop_reg, te, tn, tnb, on, onb, out, bl, ex, tied);
            auto r3 = zwaan::native::register_z10f_hybrid_weights(*gg, ad, 0, false, true, noop_reg, te, tn, tnb, on, onb, out, bl, ex, tied);
            check(!r1.ok && !r2.ok && !r3.ok, "neg rejected: bitnet GPU offload (gpu_layers/output/tok)");
        }
    }
    // 3. mamba missing required ssm_d rejected cleanly
    { Spec s; s.arch = "mamba"; s.is_m1 = true; s.omit_ssm_d = true;
      const std::string p = dir + "/bad_mamba_no_d.gguf"; write_ssm_gguf(s, p); expect_load_fail(p, "mamba missing ssm_d"); }
    // 4. mamba conv_kernel=1 rejected cleanly
    { Spec s; s.arch = "mamba"; s.is_m1 = true; s.d_conv = 1;
      const std::string p = dir + "/bad_mamba_k1.gguf"; write_ssm_gguf(s, p); expect_load_fail(p, "mamba conv_kernel=1"); }
    // 5. Remaining deferred families stay fail-closed (bert, t5, llava).
    // Note: kimi-linear, lfm3, and minimax-01 moved to test_zwaan_arch_dsub4_internal.cpp (Wave 1.6).
    for (const char * da : {"bert", "t5", "llava"}) {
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
    // 12. rwkv6qwen2 (ggml_gated_linear_attn + RMSNorm + SwiGLU MLP)
    { Spec s; s.arch = "rwkv6qwen2"; s.is_rwkv = true; s.is_hybrid_mlp = true; s.n_embd = 32; s.wkv_hd = 16; specs.push_back(s); }
    // 13. arwkv7 (WKV7 + RMSNorm + SwiGLU MLP, wkv_head_size=64)
    { Spec s; s.arch = "arwkv7"; s.is_rwkv = true; s.is_rwkv7 = true; s.is_hybrid_mlp = true; s.n_embd = 128; s.wkv_hd = 64; specs.push_back(s); }
    // 14. plamo2 (Mamba1 ssm_group_count=0 + B/C/dt RMSNorm + fused attn_qkv + sandwich norms + fused ffn_up)
    { Spec s; s.arch = "plamo2"; s.is_m1 = true; s.is_plamo2 = true; s.dt_rank = 8; s.n_group = 0; s.rope_dim = 8;
      s.h_arr = {4, 4}; s.hkv_arr = {0, 2}; s.ff_arr = {64, 64}; specs.push_back(s); }
    // 15. bitnet CPU TQ1_0 (SiLU) & TQ2_0 (ReLU^2)
    { Spec s; s.arch = "bitnet"; s.tag = "bitnet_tq1_silu"; s.is_bitnet = true; s.n_layers = 1; s.n_embd = 256; s.n_ff = 256;
      s.n_head = 4; s.n_head_kv = 2; s.hd = 64; s.rope_dim = 64; s.n_vocab = 64; s.tied = true;
      s.weight_qtype = GGML_TYPE_TQ1_0; specs.push_back(s); }
    { Spec s; s.arch = "bitnet"; s.tag = "bitnet_tq2_relusqr"; s.is_bitnet = true; s.bitnet_relu_sqr = true; s.n_layers = 1;
      s.n_embd = 256; s.n_ff = 256; s.n_head = 4; s.n_head_kv = 2; s.hd = 64; s.rope_dim = 64; s.n_vocab = 64; s.tied = true;
      s.weight_qtype = GGML_TYPE_TQ2_0; specs.push_back(s); }
    // 16. Real HF GGUF tensor-naming regressions (falcon-h1, plamo2 suffixless norms; rwkv6, rwkv7 attn_norm_2.{weight,bias})
    { Spec s; s.arch = "falcon-h1"; s.tag = "falcon_h1_real_hf"; s.is_parallel = true; s.rope_dim = 8; s.real_hf_norms = true; specs.push_back(s); }
    { Spec s; s.arch = "plamo2"; s.tag = "plamo2_real_hf"; s.is_m1 = true; s.is_plamo2 = true; s.real_hf_norms = true; s.dt_rank = 8; s.n_group = 0; s.rope_dim = 8;
      s.h_arr = {4, 4}; s.hkv_arr = {0, 2}; s.ff_arr = {64, 64}; specs.push_back(s); }
    { Spec s; s.arch = "rwkv6"; s.tag = "rwkv6_real_hf"; s.is_rwkv = true; s.real_hf_norms = true; s.n_embd = 32; s.wkv_hd = 16; specs.push_back(s); }
    { Spec s; s.arch = "rwkv7"; s.tag = "rwkv7_real_hf"; s.is_rwkv = true; s.is_rwkv7 = true; s.real_hf_norms = true; s.n_embd = 128; s.wkv_hd = 64; specs.push_back(s); }

    for (const auto & s : specs) { run_c_abi_e2e(dir, s); }
    run_negative_controls(dir);

    std::error_code ec; std::filesystem::remove_all(dir, ec);
    std::printf("[z10f_hybrid_e2e] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
