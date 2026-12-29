// Zwaan Z10-Final Dense, Attention-Variant, MoE, MLA & Meta Llama 4 Expanded Verification Suite.
// Lightweight CPU synthetic correctness, KV lifecycle, chunked-SWA isolation, fail-closed,
// tokenizer/chat-template, and SafeTensors dtype checks. Zero libllama / zero heavy benchmarks.

#include "zwaan_arch_desc.h"
#include "zwaan_arch_ops.h"
#include "zwaan_format_layer.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;
int g_arch_verified = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

bool all_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
    }
    return n > 0;
}

float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

struct ScopedTmpDir {
    std::string path;
    ScopedTmpDir() {
        std::string t = (std::filesystem::temp_directory_path() / "zwaan_z10f_dense_XXXXXX").string();
        std::vector<char> b(t.begin(), t.end());
        b.push_back('\0');
        if (char * p = mkdtemp(b.data())) { path = p; }
    }
    ~ScopedTmpDir() {
        if (!path.empty()) { std::error_code ec; std::filesystem::remove_all(path, ec); }
    }
    std::string file(const std::string & n) const { return (std::filesystem::path(path) / n).string(); }
};

ScopedTmpDir & tmp_dir() { static ScopedTmpDir d; return d; }

struct DetRng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    float next(float scale = 0.15f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

struct GgufBuilder {
    gguf_context * gctx = nullptr;
    ggml_context * ctx  = nullptr;
    DetRng rng;

    GgufBuilder() {
        gctx = gguf_init_empty();
        ggml_init_params gp{16ULL << 20, nullptr, false};
        ctx = ggml_init(gp);
    }
    ~GgufBuilder() {
        if (ctx) { ggml_free(ctx); }
        if (gctx) { gguf_free(gctx); }
    }
    void set_str(const std::string & k, const std::string & v) { gguf_set_val_str(gctx, k.c_str(), v.c_str()); }
    void set_u32(const std::string & k, uint32_t v) { gguf_set_val_u32(gctx, k.c_str(), v); }
    void set_i32(const std::string & k, int32_t v) { gguf_set_val_i32(gctx, k.c_str(), v); }
    void set_f32(const std::string & k, float v) { gguf_set_val_f32(gctx, k.c_str(), v); }
    void set_bool(const std::string & k, bool v) { gguf_set_val_bool(gctx, k.c_str(), v); }
    void set_arr_u32(const std::string & k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(gctx, k.c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void set_arr_bool(const std::string & k, const std::vector<int8_t> & v) {
        gguf_set_arr_data(gctx, k.c_str(), GGUF_TYPE_BOOL, v.data(), v.size());
    }
    void add_dummy_vocab(int64_t n_vocab) {
        std::vector<std::string> strs;
        std::vector<const char *> ptrs;
        for (int64_t i = 0; i < n_vocab; ++i) { strs.push_back("t" + std::to_string(i)); }
        for (const auto & s : strs) { ptrs.push_back(s.c_str()); }
        gguf_set_arr_str(gctx, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
        set_str("tokenizer.ggml.model", "gpt2");
        set_str("tokenizer.ggml.pre", "default");
        const char * dm[] = {"t0 t1"};
        gguf_set_arr_str(gctx, "tokenizer.ggml.merges", dm, 1);
        std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
        gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        std::vector<int32_t> tt(static_cast<size_t>(n_vocab), 1);
        gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        set_u32("tokenizer.ggml.bos_token_id", 1);
        set_u32("tokenizer.ggml.eos_token_id", 2);
    }
    void add_f32(const std::string & name, std::vector<int64_t> ne, float scale = 0.15f, bool is_norm = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            p[i] = is_norm ? (1.0f + rng.next(0.05f)) : rng.next(scale);
        }
        gguf_add_tensor(gctx, t);
    }
    void init_meta(const std::string & arch, uint32_t n_layer, uint32_t n_vocab, uint32_t n_embd,
                   uint32_t n_head, uint32_t n_kv, uint32_t hd, uint32_t n_ff, uint32_t n_ctx,
                   bool is_ln = false) {
        set_str("general.architecture", arch);
        set_str("general.name", "z10f_" + arch);
        set_u32(arch + ".block_count", n_layer);
        set_u32(arch + ".embedding_length", n_embd);
        set_u32(arch + ".attention.head_count", n_head);
        set_u32(arch + ".attention.head_count_kv", n_kv);
        set_u32(arch + ".attention.key_length", hd);
        set_u32(arch + ".attention.value_length", hd);
        set_u32(arch + ".feed_forward_length", n_ff);
        set_u32(arch + ".context_length", n_ctx);
        if (is_ln) { set_f32(arch + ".attention.layer_norm_epsilon", 1e-5f); }
        else       { set_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f); }
        add_dummy_vocab(n_vocab);
    }
    bool write(const std::string & p) { return gguf_write_to_file(gctx, p.c_str(), false); }
};

struct Spec {
    std::string tag;
    std::string arch;
    uint32_t n_layer = 2, n_vocab = 64, n_embd = 64, n_head = 4, n_kv = 2, hd = 16, n_ff = 64, n_ctx = 64;
    bool ln = false;
    bool no_rope = false;
    uint32_t rope_dim = 0; // 0 = default hd
    bool pos_embd = false;
    bool tok_norm = false;
    bool no_tok_embd_tie_out = false; // CodeShell fallback
    bool no_norms = false;            // OLMo v1
    bool no_attn_norm = false;        // PostNorm (Exaone4)
    bool no_ffn_norm = false;         // Phi2/CommandR/Falcon/OpenAiMoe/Glm4Moe
    bool attn_norm_2 = false;         // Falcon 40B
    bool has_attn_post = false;       // post_attention_norm
    bool has_ffn_post = false;        // post_ffw_norm
    bool attn_out_norm_as_ffn = false;// DBRX
    bool attn_out_norm_as_post = false;// Grok
    bool layer_out_norm_as_post = false;// Grok
    bool fused_qkv = false;
    bool fused_ffn_up = false;
    bool non_gated = false;
    bool qk_norm = false;
    bool qk_norm_2d = false;
    bool qk_norm_full = false;
    bool qk_norm_bias = false;
    bool qk_norm_none = false; // weightless Llama4 L2 norm
    bool qkv_bias = false;
    bool ffn_bias = false;
    bool out_norm_bias = false;
    // MoE
    uint32_t n_exp = 0, n_used = 0, n_ff_exp = 0, n_sh = 0, n_sh_ff = 0, lead_dense = 0;
    uint32_t n_grp = 0, n_grp_used = 0, moe_step = 0;
    bool exp_probs_b = false;
    bool ffn_norm_exps = false;       // Arctic
    bool dense_with_moe = false;      // Arctic / Grok
    bool dense_ff_is_embd = false;    // Arctic
    // Extras
    float alibi = 0.0f;
    uint32_t swa = 0;
    float temp_scale = 0.0f;
    float logit_scale = 0.0f;
    float embd_scale = 0.0f;
    float resid_scale = 0.0f;
    bool openelm_arr = false;
    bool test_fa_parity = true;
    bool mla = false;
    uint32_t kv_lora = 0, q_lora = 0, hd_k_mla = 0, hd_v_mla = 0, mla_rot = 0;
    bool exp_norm_flag = false;
    bool has_yarn_zero_ext = false;
};

void build_spec_gguf(GgufBuilder & gb, const Spec & s) {
    gb.init_meta(s.arch, s.n_layer, s.n_vocab, s.n_embd, s.n_head, s.n_kv, s.hd, s.n_ff, s.n_ctx, s.ln);
    if (!s.no_rope && s.rope_dim > 0) { gb.set_u32(s.arch + ".rope.dimension_count", s.rope_dim); }
    if (s.alibi > 0.0f) { gb.set_f32(s.arch + ".attention.max_alibi_bias", s.alibi); }
    if (s.swa > 0) { gb.set_u32(s.arch + ".attention.sliding_window", s.swa); }
    if (s.temp_scale > 0.0f) {
        gb.set_f32(s.arch + ".attention.temperature_scale", s.temp_scale);
        gb.set_u32(s.arch + ".rope.scaling.original_context_length", s.n_ctx);
    }
    if (s.logit_scale > 0.0f) { gb.set_f32(s.arch + ".logit_scale", s.logit_scale); }
    if (s.embd_scale > 0.0f)  { gb.set_f32(s.arch + ".embedding_scale", s.embd_scale); }
    if (s.resid_scale > 0.0f) { gb.set_f32(s.arch + ".residual_scale", s.resid_scale); }
    if (s.arch == "gptneox" && s.no_ffn_norm == false && s.tag.find("par") != std::string::npos) {
        gb.set_bool(s.arch + ".use_parallel_residual", true);
    }
    if (s.openelm_arr) {
        gb.set_arr_u32(s.arch + ".attention.head_count", {2u, 4u});
        gb.set_arr_u32(s.arch + ".attention.head_count_kv", {1u, 2u});
        gb.set_arr_u32(s.arch + ".feed_forward_length", {64u, 96u});
    }
    if (s.n_exp > 0) {
        gb.set_u32(s.arch + ".expert_count", s.n_exp);
        gb.set_u32(s.arch + ".expert_used_count", s.n_used);
        if (s.n_ff_exp > 0) { gb.set_u32(s.arch + ".expert_feed_forward_length", s.n_ff_exp); }
        if (s.n_sh > 0) { gb.set_u32(s.arch + ".expert_shared_count", s.n_sh); }
        if (s.n_sh_ff > 0) { gb.set_u32(s.arch + ".expert_shared_feed_forward_length", s.n_sh_ff); }
        if (s.lead_dense > 0) { gb.set_u32(s.arch + ".leading_dense_block_count", s.lead_dense); }
        if (s.n_grp > 1) {
            gb.set_u32(s.arch + ".expert_group_count", s.n_grp);
            gb.set_u32(s.arch + ".expert_group_used_count", s.n_grp_used);
        }
        if (s.moe_step > 0) { gb.set_u32(s.arch + ".interleave_moe_layer_step", s.moe_step); }
        if (s.exp_norm_flag) { gb.set_bool(s.arch + ".expert_weights_norm", true); }
        if (s.arch == "deepseek2") { gb.set_u32(s.arch + ".expert_gating_func", 2u); }
    }
    if (s.mla) {
        gb.set_u32(s.arch + ".attention.kv_lora_rank", s.kv_lora);
        gb.set_u32(s.arch + ".attention.q_lora_rank", s.q_lora);
        gb.set_u32(s.arch + ".attention.key_length_mla", s.hd_k_mla);
        gb.set_u32(s.arch + ".attention.value_length_mla", s.hd_v_mla);
        gb.set_u32(s.arch + ".rope.dimension_count", s.mla_rot);
        if (s.has_yarn_zero_ext) {
            gb.set_str(s.arch + ".rope.scaling.type", "yarn");
            gb.set_f32(s.arch + ".rope.scaling.factor", 4.0f);
            gb.set_f32(s.arch + ".rope.scaling.yarn_ext_factor", 0.0f);
            gb.set_f32(s.arch + ".rope.scaling.yarn_log_multiplier", 0.1f);
            gb.set_u32(s.arch + ".rope.scaling.original_context_length", s.n_ctx);
        }
    }

    if (!s.no_tok_embd_tie_out) { gb.add_f32("token_embd.weight", {s.n_embd, s.n_vocab}); }
    gb.add_f32("output.weight", {s.n_embd, s.n_vocab});
    if (s.pos_embd) { gb.add_f32("position_embd.weight", {s.n_embd, s.n_ctx}); }
    if (s.tok_norm) {
        gb.add_f32("token_embd_norm.weight", {s.n_embd}, 0.05f, true);
        gb.add_f32("token_embd_norm.bias", {s.n_embd}, 0.02f, false);
    }
    if (!s.no_norms) {
        gb.add_f32("output_norm.weight", {s.n_embd}, 0.05f, true);
        if (s.out_norm_bias) { gb.add_f32("output_norm.bias", {s.n_embd}, 0.02f, false); }
    }

    for (uint32_t il = 0; il < s.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t nh = s.openelm_arr ? (il == 0 ? 2u : 4u) : s.n_head;
        const uint32_t hkv = s.openelm_arr ? (il == 0 ? 1u : 2u) : s.n_kv;
        const uint32_t nff = s.openelm_arr ? (il == 0 ? 64u : 96u) : s.n_ff;
        const uint32_t nffe = s.n_ff_exp > 0 ? s.n_ff_exp : nff;
        const uint32_t qdim = nh * (s.mla ? s.hd_k_mla : s.hd);
        const uint32_t kvdim = hkv * s.hd;

        if (!s.no_norms && !s.no_attn_norm) {
            gb.add_f32(p + "attn_norm.weight", {s.n_embd}, 0.05f, true);
            if (s.ln && s.out_norm_bias) { gb.add_f32(p + "attn_norm.bias", {s.n_embd}, 0.02f, false); }
        }
        if (s.attn_norm_2) {
            gb.add_f32(p + "attn_norm_2.weight", {s.n_embd}, 0.05f, true);
            if (s.ln && s.out_norm_bias) { gb.add_f32(p + "attn_norm_2.bias", {s.n_embd}, 0.02f, false); }
        }

        if (s.mla) {
            if (s.q_lora > 0) {
                gb.add_f32(p + "attn_q_a.weight", {s.n_embd, s.q_lora});
                gb.add_f32(p + "attn_q_a_norm.weight", {s.q_lora}, 0.05f, true);
                gb.add_f32(p + "attn_q_b.weight", {s.q_lora, qdim});
            } else {
                gb.add_f32(p + "attn_q.weight", {s.n_embd, qdim});
            }
            gb.add_f32(p + "attn_kv_a_mqa.weight", {s.n_embd, s.kv_lora + s.mla_rot});
            gb.add_f32(p + "attn_kv_a_norm.weight", {s.kv_lora}, 0.05f, true);
            gb.add_f32(p + "attn_k_b.weight", {s.hd_k_mla - s.mla_rot, s.kv_lora, nh});
            gb.add_f32(p + "attn_v_b.weight", {s.kv_lora, s.hd_v_mla, nh});
            gb.add_f32(p + "attn_output.weight", {nh * s.hd_v_mla, s.n_embd});
        } else {
            if (s.fused_qkv) {
                gb.add_f32(p + "attn_qkv.weight", {s.n_embd, qdim + 2 * kvdim});
                if (s.qkv_bias) { gb.add_f32(p + "attn_qkv.bias", {qdim + 2 * kvdim}, 0.02f); }
            } else {
                gb.add_f32(p + "attn_q.weight", {s.n_embd, qdim});
                gb.add_f32(p + "attn_k.weight", {s.n_embd, kvdim});
                gb.add_f32(p + "attn_v.weight", {s.n_embd, kvdim});
                if (s.qkv_bias) {
                    gb.add_f32(p + "attn_q.bias", {qdim}, 0.02f);
                    gb.add_f32(p + "attn_k.bias", {kvdim}, 0.02f);
                    gb.add_f32(p + "attn_v.bias", {kvdim}, 0.02f);
                }
            }
            gb.add_f32(p + "attn_output.weight", {qdim, s.n_embd});
            if (s.qkv_bias) { gb.add_f32(p + "attn_output.bias", {s.n_embd}, 0.02f); }
            if (s.qk_norm && !s.qk_norm_none) {
                if (s.qk_norm_2d) {
                    gb.add_f32(p + "attn_q_norm.weight", {s.hd, nh}, 0.05f, true);
                    gb.add_f32(p + "attn_k_norm.weight", {s.hd, hkv}, 0.05f, true);
                } else {
                    const uint32_t qnd = s.qk_norm_full ? qdim : s.hd;
                    const uint32_t knd = s.qk_norm_full ? kvdim : s.hd;
                    gb.add_f32(p + "attn_q_norm.weight", {qnd}, 0.05f, true);
                    gb.add_f32(p + "attn_k_norm.weight", {knd}, 0.05f, true);
                    if (s.qk_norm_bias) {
                        gb.add_f32(p + "attn_q_norm.bias", {qnd}, 0.02f);
                        gb.add_f32(p + "attn_k_norm.bias", {knd}, 0.02f);
                    }
                }
            }
        }

        if (s.has_attn_post) {
            gb.add_f32(p + (s.attn_out_norm_as_post ? "attn_output_norm.weight" : "post_attention_norm.weight"),
                       {s.n_embd}, 0.05f, true);
        }
        if (s.attn_out_norm_as_ffn) {
            gb.add_f32(p + "attn_output_norm.weight", {s.n_embd}, 0.05f, true);
        } else if (!s.no_norms && !s.no_ffn_norm) {
            gb.add_f32(p + "ffn_norm.weight", {s.n_embd}, 0.05f, true);
            if (s.ln && s.out_norm_bias) { gb.add_f32(p + "ffn_norm.bias", {s.n_embd}, 0.02f, false); }
        }
        if (s.ffn_norm_exps) { gb.add_f32(p + "ffn_norm_exps.weight", {s.n_embd}, 0.05f, true); }

        const bool is_moe_l = (s.n_exp > 0) &&
            (s.moe_step > 0 ? (((il + 1) % s.moe_step) == 0) : (il >= s.lead_dense));
        if (is_moe_l) {
            gb.add_f32(p + "ffn_gate_inp.weight", {s.n_embd, s.n_exp});
            if (s.exp_probs_b) { gb.add_f32(p + "exp_probs_b.bias", {s.n_exp}, 0.05f); }
            gb.add_f32(p + "ffn_gate_exps.weight", {s.n_embd, nffe, s.n_exp});
            gb.add_f32(p + "ffn_up_exps.weight", {s.n_embd, nffe, s.n_exp});
            gb.add_f32(p + "ffn_down_exps.weight", {nffe, s.n_embd, s.n_exp});
            if (s.dense_with_moe) {
                const uint32_t dff = s.dense_ff_is_embd ? s.n_embd : nff;
                gb.add_f32(p + "ffn_gate.weight", {s.n_embd, dff});
                gb.add_f32(p + "ffn_up.weight", {s.n_embd, dff});
                gb.add_f32(p + "ffn_down.weight", {dff, s.n_embd});
            }
            const uint32_t eff_sh_ff = (s.arch == "llama4") ? nffe : (s.n_sh > 0 ? (s.n_sh_ff > 0 ? s.n_sh_ff : nffe) * s.n_sh : s.n_sh_ff);
            if (eff_sh_ff > 0) {
                gb.add_f32(p + "ffn_gate_shexp.weight", {s.n_embd, eff_sh_ff});
                gb.add_f32(p + "ffn_up_shexp.weight", {s.n_embd, eff_sh_ff});
                gb.add_f32(p + "ffn_down_shexp.weight", {eff_sh_ff, s.n_embd});
            }
        } else {
            if (s.fused_ffn_up) {
                gb.add_f32(p + "ffn_up.weight", {s.n_embd, nff * 2});
                if (s.ffn_bias) { gb.add_f32(p + "ffn_up.bias", {nff * 2}, 0.02f); }
            } else if (s.non_gated) {
                gb.add_f32(p + "ffn_up.weight", {s.n_embd, nff});
                if (s.ffn_bias) { gb.add_f32(p + "ffn_up.bias", {nff}, 0.02f); }
            } else {
                gb.add_f32(p + "ffn_gate.weight", {s.n_embd, nff});
                gb.add_f32(p + "ffn_up.weight", {s.n_embd, nff});
                if (s.ffn_bias) {
                    gb.add_f32(p + "ffn_gate.bias", {nff}, 0.02f);
                    gb.add_f32(p + "ffn_up.bias", {nff}, 0.02f);
                }
            }
            gb.add_f32(p + "ffn_down.weight", {nff, s.n_embd});
            if (s.ffn_bias) { gb.add_f32(p + "ffn_down.bias", {s.n_embd}, 0.02f); }
        }
        if (s.has_ffn_post) {
            gb.add_f32(p + (s.layer_out_norm_as_post ? "layer_out_norm.weight" : "post_ffw_norm.weight"),
                       {s.n_embd}, 0.05f, true);
        }
    }
}

void run_spec_test(const Spec & s) {
    const std::string path = tmp_dir().file("z10f_" + s.tag + ".gguf");
    GgufBuilder gb;
    build_spec_gguf(gb, s);
    check(gb.write(path), s.tag + ": write gguf");

    std::unique_ptr<NativeWeightModel> wm;
    auto lr = NativeWeightModel::load(path, WeightMaterializeOptions{}, wm);
    check(lr.ok, s.tag + ": load (" + lr.error + ")");
    if (!lr.ok) { return; }

    const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21};
    auto eval_once = [&](AttentionDispatch disp, std::vector<float> & out_lg, bool & ok_out) {
        ok_out = false;
        Qwen2ContextConfig cfg{};
        cfg.n_ctx = 64; cfg.n_ubatch = 32; cfg.n_threads = 2; cfg.n_threads_batch = 2;
        cfg.kv_offload = false; cfg.attn_dispatch = disp;
        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*wm, cfg, runner);
        if (!cr) { check(false, s.tag + ": create (" + cr.error + ")"); return; }
        auto er = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
        if (!er) { check(false, s.tag + ": prefill (" + er.error + ")"); return; }
        const int32_t v = runner->vocab_size();
        const float * lg1 = runner->logits_data(-1);
        check(all_finite(lg1, v), s.tag + ": prefill logits finite");
        std::vector<float> p_copy(lg1, lg1 + v);

        // Single-token decode step
        const int32_t tok_d = 25;
        er = runner->eval_tokens(&tok_d, 1, static_cast<int32_t>(prompt.size()), true);
        if (!er) { check(false, s.tag + ": decode (" + er.error + ")"); return; }
        const float * lg2 = runner->logits_data(-1);
        check(all_finite(lg2, v), s.tag + ": decode logits finite");
        check(max_abs_diff(p_copy.data(), lg2, v) > 1e-6f, s.tag + ": decode differs from prefill");

        // Reset + re-eval deterministic repeatability
        er = runner->reset();
        check(er.ok(), s.tag + ": reset");
        er = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
        check(er.ok() && max_abs_diff(p_copy.data(), runner->logits_data(-1), v) < 1e-4f,
              s.tag + ": reset replay deterministic");

        // Out-of-vocab token rejected cleanly
        const int32_t bad_tok = static_cast<int32_t>(s.n_vocab) + 7;
        auto br = runner->eval_tokens(&bad_tok, 1, 0, true);
        check(!br.ok(), s.tag + ": rejects out-of-vocab token");

        out_lg = std::move(p_copy);
        ok_out = true;
    };

    std::vector<float> lg_std, lg_fa;
    bool ok_std = false, ok_fa = false;
    eval_once(AttentionDispatch::Standard, lg_std, ok_std);
    if (s.test_fa_parity && ok_std) {
        eval_once(AttentionDispatch::FlashAttn, lg_fa, ok_fa);
        if (ok_fa) {
            const float diff = max_abs_diff(lg_std.data(), lg_fa.data(), lg_std.size());
            check(diff < 5e-3f, s.tag + ": Std vs FA diff=" + std::to_string(diff));
        }
    }
    if (ok_std && (!s.test_fa_parity || ok_fa)) {
        g_arch_verified++;
        std::printf("  [PASS] %s\n", s.tag.c_str());
    } else {
        std::printf("  [FAIL] %s\n", s.tag.c_str());
    }
    std::fflush(stdout);
}

void test_llama4_chunked_isolation() {
    Spec s{};
    s.tag = "llama4_chunk_iso"; s.arch = "llama4"; s.n_layer = 1;
    s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.swa = 4; s.moe_step = 1;
    s.qk_norm = true; s.qk_norm_none = true; s.test_fa_parity = false;
    const std::string path = tmp_dir().file("llama4_iso.gguf");
    GgufBuilder gb;
    build_spec_gguf(gb, s);
    check(gb.write(path), "llama4_iso: write");
    std::unique_ptr<NativeWeightModel> wm;
    auto lr = NativeWeightModel::load(path, WeightMaterializeOptions{}, wm);
    check(lr.ok && wm->arch().swa_chunked && wm->arch().sliding_window == 4, "llama4_iso: metadata");
    if (!lr.ok) { return; }

    auto eval_all = [&](const std::vector<int32_t> & toks, std::vector<float> & out) {
        Qwen2ContextConfig cfg{};
        cfg.n_ctx = 32; cfg.n_ubatch = 16; cfg.n_threads = 2; cfg.n_threads_batch = 2;
        cfg.kv_offload = false; cfg.attn_dispatch = AttentionDispatch::Standard;
        std::unique_ptr<Qwen2Runner> r;
        auto cr = Qwen2Runner::create(*wm, cfg, r);
        check(cr.ok(), "llama4_iso: create (" + cr.error + ")");
        if (!cr.ok() || !r) { return; }
        std::vector<uint8_t> mask(toks.size(), 1u);
        check(r->eval_tokens_masked(toks.data(), toks.size(), 0, mask.data()).ok(), "llama4_iso: eval");
        const int32_t v = r->vocab_size();
        out.resize(toks.size() * v);
        for (size_t i = 0; i < toks.size(); ++i) {
            std::memcpy(out.data() + i * v, r->logits_data(static_cast<int32_t>(i)), v * sizeof(float));
        }
    };
    std::vector<float> a, b;
    eval_all({1, 2, 3, 4, 5, 6}, a);
    eval_all({9, 2, 3, 4, 5, 6}, b);
    const int32_t v = 64;
    const float d_same = max_abs_diff(a.data() + 3 * v, b.data() + 3 * v, v);
    const float d_next = max_abs_diff(a.data() + 4 * v, b.data() + 4 * v, v);
    check(d_same > 1e-4f, "llama4_iso: pos 0 affects pos 3 in chunk [0,3] d=" + std::to_string(d_same));
    check(d_next < 1e-5f, "llama4_iso: pos 0 isolated from pos 4 in chunk [4,7] d=" + std::to_string(d_next));

    // Verify fill_attn_temp_scale formula (llama-graph.cpp:339-341)
    const int32_t pos[3] = {0, 8190, 8191};
    float sc[3] = {};
    ops::fill_attn_temp_scale(pos, 3, 0.1f, 1.0f, 8192, sc);
    check(std::fabs(sc[0] - 1.0f) < 1e-6f && std::fabs(sc[1] - 1.0f) < 1e-6f &&
          std::fabs(sc[2] - (1.0f + 0.1f * std::log(2.0f))) < 1e-6f, "fill_attn_temp_scale exact");
}

void test_catalog_specs() {
    std::vector<Spec> specs;
    // Meta Llama 4 Scout (QK-norm + chunked SWA + NoPE + temp tuning + shared+routed sigmoid MoE) & Maverick (128E no QK-norm)
    { Spec s; s.tag = "llama4_scout"; s.arch = "llama4"; s.n_layer = 4; s.n_exp = 8; s.n_used = 2; s.n_ff_exp = 32; s.swa = 4; s.moe_step = 2; s.qk_norm = true; s.qk_norm_none = true; s.temp_scale = 0.1f; specs.push_back(s); }
    { Spec s; s.tag = "llama4_maverick_128e"; s.arch = "llama4"; s.n_layer = 2; s.n_exp = 128; s.n_used = 2; s.n_ff_exp = 16; s.swa = 4; s.moe_step = 1; s.qk_norm = false; s.temp_scale = 0.1f; specs.push_back(s); }
    // Dense & Attention-variant catalog
    { Spec s; s.tag = "gemma"; s.arch = "gemma"; specs.push_back(s); }
    { Spec s; s.tag = "phi2"; s.arch = "phi2"; s.ln = true; s.out_norm_bias = true; s.no_ffn_norm = true; s.non_gated = true; s.qkv_bias = true; s.ffn_bias = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "gpt2"; s.arch = "gpt2"; s.ln = true; s.out_norm_bias = true; s.no_rope = true; s.pos_embd = true; s.non_gated = true; s.qkv_bias = true; s.ffn_bias = true; specs.push_back(s); }
    { Spec s; s.tag = "gptneox_seq"; s.arch = "gptneox"; s.ln = true; s.out_norm_bias = true; s.non_gated = true; s.qkv_bias = true; s.ffn_bias = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "gptneox_par"; s.arch = "gptneox"; s.ln = true; s.out_norm_bias = true; s.non_gated = true; s.qkv_bias = true; s.ffn_bias = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "olmo"; s.arch = "olmo"; s.ln = true; s.no_norms = true; specs.push_back(s); }
    { Spec s; s.tag = "granite_dense"; s.arch = "granite"; s.embd_scale = 12.0f; s.resid_scale = 0.22f; s.logit_scale = 16.0f; specs.push_back(s); }
    { Spec s; s.tag = "granitemoe"; s.arch = "granitemoe"; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.n_sh_ff = 32; s.embd_scale = 12.0f; s.resid_scale = 0.22f; s.logit_scale = 16.0f; specs.push_back(s); }
    { Spec s; s.tag = "chatglm"; s.arch = "chatglm"; s.fused_ffn_up = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "glm4"; s.arch = "glm4"; s.fused_ffn_up = true; s.has_attn_post = true; s.has_ffn_post = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "command_r"; s.arch = "command-r"; s.ln = true; s.no_ffn_norm = true; s.qk_norm = true; s.qk_norm_2d = true; s.logit_scale = 0.0625f; specs.push_back(s); }
    { Spec s; s.tag = "cohere2"; s.arch = "cohere2"; s.n_layer = 4; s.ln = true; s.no_ffn_norm = true; s.swa = 4; s.logit_scale = 0.0625f; specs.push_back(s); }
    { Spec s; s.tag = "smollm3"; s.arch = "smollm3"; s.n_layer = 4; specs.push_back(s); }
    { Spec s; s.tag = "falcon_7b"; s.arch = "falcon"; s.ln = true; s.out_norm_bias = true; s.no_ffn_norm = true; s.non_gated = true; specs.push_back(s); }
    { Spec s; s.tag = "falcon_40b"; s.arch = "falcon"; s.ln = true; s.out_norm_bias = true; s.no_ffn_norm = true; s.attn_norm_2 = true; s.non_gated = true; specs.push_back(s); }
    { Spec s; s.tag = "starcoder"; s.arch = "starcoder"; s.ln = true; s.out_norm_bias = true; s.no_rope = true; s.pos_embd = true; s.non_gated = true; s.qkv_bias = true; s.ffn_bias = true; specs.push_back(s); }
    { Spec s; s.tag = "starcoder2"; s.arch = "starcoder2"; s.ln = true; s.out_norm_bias = true; s.non_gated = true; s.qkv_bias = true; s.ffn_bias = true; specs.push_back(s); }
    { Spec s; s.tag = "internlm2"; s.arch = "internlm2"; specs.push_back(s); }
    { Spec s; s.tag = "baichuan_rope"; s.arch = "baichuan"; specs.push_back(s); }
    { Spec s; s.tag = "baichuan_alibi"; s.arch = "baichuan"; s.no_rope = true; s.alibi = 8.0f; specs.push_back(s); }
    { Spec s; s.tag = "mpt"; s.arch = "mpt"; s.ln = true; s.no_rope = true; s.alibi = 8.0f; s.pos_embd = true; s.non_gated = true; s.qk_norm = true; s.qk_norm_full = true; s.qk_norm_bias = true; specs.push_back(s); }
    { Spec s; s.tag = "bloom"; s.arch = "bloom"; s.ln = true; s.out_norm_bias = true; s.no_rope = true; s.alibi = 8.0f; s.tok_norm = true; s.non_gated = true; s.qkv_bias = true; s.ffn_bias = true; specs.push_back(s); }
    { Spec s; s.tag = "stablelm_seq"; s.arch = "stablelm"; s.ln = true; s.out_norm_bias = true; s.qk_norm = true; s.qk_norm_2d = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "stablelm_par"; s.arch = "stablelm"; s.ln = true; s.out_norm_bias = true; s.no_ffn_norm = true; s.qk_norm = true; s.qk_norm_2d = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "exaone"; s.arch = "exaone"; specs.push_back(s); }
    { Spec s; s.tag = "exaone4"; s.arch = "exaone4"; s.no_attn_norm = true; s.no_ffn_norm = true; s.has_attn_post = true; s.has_ffn_post = true; s.qk_norm = true; specs.push_back(s); }
    { Spec s; s.tag = "openelm"; s.arch = "openelm"; s.n_head = 4; s.n_kv = 2; s.fused_qkv = true; s.qk_norm = true; s.openelm_arr = true; specs.push_back(s); }
    { Spec s; s.tag = "jais"; s.arch = "jais"; s.ln = true; s.out_norm_bias = true; s.no_rope = true; s.alibi = 8.0f; specs.push_back(s); }
    { Spec s; s.tag = "orion"; s.arch = "orion"; s.ln = true; s.out_norm_bias = true; specs.push_back(s); }
    { Spec s; s.tag = "xverse"; s.arch = "xverse"; specs.push_back(s); }
    { Spec s; s.tag = "plamo"; s.arch = "plamo"; s.no_ffn_norm = true; specs.push_back(s); }
    { Spec s; s.tag = "codeshell"; s.arch = "codeshell"; s.ln = true; s.out_norm_bias = true; s.no_tok_embd_tie_out = true; s.non_gated = true; s.qkv_bias = true; s.ffn_bias = true; specs.push_back(s); }
    { Spec s; s.tag = "refact"; s.arch = "refact"; s.no_rope = true; s.alibi = 8.0f; specs.push_back(s); }
    { Spec s; s.tag = "nemotron"; s.arch = "nemotron"; s.ln = true; s.out_norm_bias = true; s.non_gated = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "mellum"; s.arch = "mellum"; s.n_layer = 4; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.qk_norm = true; s.swa = 4; specs.push_back(s); }
    { Spec s; s.tag = "mistral3_temp"; s.arch = "mistral3"; s.temp_scale = 0.1f; specs.push_back(s); }
    // MoE & MLA catalog
    { Spec s; s.tag = "glm4moe"; s.arch = "glm4moe"; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.n_sh = 1; s.n_grp = 2; s.n_grp_used = 1; s.lead_dense = 1; s.has_attn_post = true; s.no_ffn_norm = true; s.exp_probs_b = true; s.qk_norm = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "deepseek_v1"; s.arch = "deepseek"; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.n_sh = 1; s.lead_dense = 1; specs.push_back(s); }
    { Spec s; s.tag = "deepseek2_v3_kimi_k2"; s.arch = "deepseek2"; s.n_kv = 4; s.hd = 24; s.mla = true; s.kv_lora = 32; s.q_lora = 16; s.hd_k_mla = 24; s.hd_v_mla = 16; s.mla_rot = 8; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.n_sh = 1; s.n_grp = 2; s.n_grp_used = 1; s.lead_dense = 1; s.exp_probs_b = true; s.exp_norm_flag = true; s.has_yarn_zero_ext = true; s.temp_scale = 0.1f; specs.push_back(s); }
    { Spec s; s.tag = "minimax_m2"; s.arch = "minimax-m2"; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.n_grp = 2; s.n_grp_used = 1; s.exp_probs_b = true; s.qk_norm = true; s.qk_norm_full = true; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "hunyuan_dense"; s.arch = "hunyuan-dense"; s.qk_norm = true; specs.push_back(s); }
    { Spec s; s.tag = "hunyuan_moe"; s.arch = "hunyuan-moe"; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.n_sh_ff = 32; s.qk_norm = true; specs.push_back(s); }
    { Spec s; s.tag = "dbrx"; s.arch = "dbrx"; s.ln = true; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.attn_out_norm_as_ffn = true; specs.push_back(s); }
    { Spec s; s.tag = "grok"; s.arch = "grok"; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.has_attn_post = true; s.attn_out_norm_as_post = true; s.has_ffn_post = true; s.layer_out_norm_as_post = true; s.dense_with_moe = true; specs.push_back(s); }
    { Spec s; s.tag = "arctic"; s.arch = "arctic"; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.ffn_norm_exps = true; s.dense_with_moe = true; s.dense_ff_is_embd = true; specs.push_back(s); }
    { Spec s; s.tag = "bailingmoe"; s.arch = "bailingmoe"; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.n_sh = 1; s.lead_dense = 1; s.rope_dim = 8; specs.push_back(s); }
    { Spec s; s.tag = "bailingmoe2"; s.arch = "bailingmoe2"; s.n_exp = 4; s.n_used = 2; s.n_ff_exp = 32; s.n_sh = 1; s.n_sh_ff = 32; s.n_grp = 2; s.n_grp_used = 1; s.lead_dense = 1; s.qk_norm = true; s.rope_dim = 8; specs.push_back(s); }

    for (const auto & s : specs) { run_spec_test(s); }
    std::printf("  Synthetic arch configs verified: %d/%zu\n", g_arch_verified, specs.size());
}

void test_negative_controls() {
    auto expect_fail = [&](const std::string & tag, GgufBuilder & gb) {
        const std::string p = tmp_dir().file("neg_" + tag + ".gguf");
        check(gb.write(p), "neg write " + tag);
        std::unique_ptr<NativeGgufModel> g;
        check(NativeGgufModel::open(p, {}, g).ok(), "neg open " + tag);
        ModelArchDesc d;
        auto r = extract_and_validate_arch(*g, d);
        check(!r.ok, "neg fail-closed " + tag + " (got ok)");
    };
    for (const char * unsup : {"gemma3n", "deepseek32", "plamo2", "granitemoe", "llama4"}) {
        GgufBuilder gb;
        gb.init_meta(unsup, 1, 64, 64, 4, 2, 16, 64, 64);
        expect_fail(unsup, gb);
    }
    { GgufBuilder gb; gb.init_meta("granite", 1, 64, 64, 4, 2, 16, 64, 64); gb.set_f32("granite.logit_scale", 0.0f); expect_fail("granite_ls0", gb); }
    { GgufBuilder gb; gb.init_meta("mpt", 1, 64, 64, 4, 2, 16, 64, 64, true); gb.set_f32("mpt.attention.max_alibi_bias", -1.0f); expect_fail("mpt_neg_alibi", gb); }
    { GgufBuilder gb; gb.init_meta("gpt2", 1, 64, 64, 4, 2, 16, 64, 64, true); gb.add_f32("token_embd.weight", {64, 64}); gb.add_f32("output_norm.weight", {64}, 0.05f, true); expect_fail("gpt2_no_pos", gb); }
}

void test_tokenizer_templates_safetensors() {
    for (const char * pre : {"falcon", "bailingmoe", "bailingmoe2", "bloom", "gpt-4o", "llama4", "minimax-m2"}) {
        detail::PreKind pk{}; bool im=false, ab=false, cs=false, ew=false, ru=false, bn=false;
        detail::MetaspacePrepend mp{};
        check(detail::resolve_bpe_pre_kind(pre, pk, im, ab, cs, ew, ru, bn, mp), std::string("pretok resolve ") + pre);
        std::vector<std::string> w;
        detail::pretokenize_family(pk, "Hello, world! 12345 it's", false, w);
        check(!w.empty(), std::string("pretok emit ") + pre);
    }
    const std::vector<ChatMessage> msgs = {{"system", "Be concise."}, {"user", "Hi"}};
    auto check_tpl = [&](const char * ov, const std::string & must_contain) {
        std::string out;
        auto r = detail::render_chat_template("", ov, "<bos>", "<eos>", msgs, true, out);
        check(r.ok && out.find(must_contain) != std::string::npos, std::string("template ") + ov);
    };
    check_tpl("llama4", "<|header_start|>assistant<|header_end|>\n\n");
    check_tpl("command-r", "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>");
    check_tpl("cohere2", "<|USER_TOKEN|>Hi<|END_OF_TURN_TOKEN|>");
    check_tpl("glm4", "[gMASK]<sop><|system|>\nBe concise.<|user|>\nHi<|assistant|>\n");
    check_tpl("granite", "<|start_of_role|>assistant<|end_of_role|>");
    check_tpl("exaone3", "[|assistant|]");
    check_tpl("exaone4", "[|system|]Be concise.[|endofturn|]\n");

    // Muse Glimmer pretokenizers: ggml-org ("llama4") vs unsloth ("inkling2") per llama-vocab.cpp:2678-2690.
    {
        detail::PreKind pk{}; bool im=false, ab=false, cs=true, ew=false, ru=false, bn=false;
        detail::MetaspacePrepend mp{};
        check(detail::resolve_bpe_pre_kind("llama4", pk, im, ab, cs, ew, ru, bn, mp) &&
              pk == detail::PreKind::Gpt4o && !cs, "pretok llama4 clean_spaces=false");
        cs = true; im = false; bn = false;
        check(detail::resolve_bpe_pre_kind("inkling2", pk, im, ab, cs, ew, ru, bn, mp) &&
              pk == detail::PreKind::Gpt4o && !cs && bn && im, "pretok inkling2 matches llama-vocab.cpp");
        std::vector<std::string> w;
        detail::pretokenize_family(pk, "Hello, world! 12345 it's", false, w);
        check(!w.empty(), "pretok inkling2 emits words");
    }

    // SafeTensors fail-closed check on U16/U32/U64/F8_E8M0
    for (const char * dt : {"U16", "U32", "U64", "F8_E8M0"}) {
        const size_t eb = (std::strcmp(dt, "U64") == 0) ? 8 : (std::strcmp(dt, "U32") == 0) ? 4 : (std::strcmp(dt, "U16") == 0) ? 2 : 1;
        const std::string hdr = std::string("{\"t\":{\"dtype\":\"") + dt + "\",\"shape\":[4],\"data_offsets\":[0," + std::to_string(eb * 4) + "]}}";
        const std::string p = tmp_dir().file(std::string("st_") + dt + ".safetensors");
        {
            std::ofstream ofs(p, std::ios::binary);
            uint64_t hlen = hdr.size();
            ofs.write(reinterpret_cast<const char *>(&hlen), 8);
            ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            std::vector<char> zeros(eb * 4, 0);
            ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
        }
        std::unique_ptr<SafeTensorsModel> fm;
        auto err = SafeTensorsModel::open(p, LoaderOptions{}, fm);
        if (err.ok()) {
            const TensorDesc * td = fm->find_tensor("t");
            check(td != nullptr && td->quant.type_id == -1,
                  std::string("safetensors preserves unsupported dtype fail-closed (type_id=-1) ") + dt);
        } else {
            check(true, std::string("safetensors rejected unsupported dtype ") + dt);
        }
    }
}

void test_muse_glimmer_exact() {
    auto add_arr_f32 = [](GgufBuilder & gb, const std::string & name, std::vector<int64_t> ne, const std::vector<float> & vals) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(gb.ctx, GGML_TYPE_F32, ne[0])
                                           : ggml_new_tensor_2d(gb.ctx, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        std::memcpy(t->data, vals.data(), vals.size() * sizeof(float));
        gguf_add_tensor(gb.gctx, t);
    };
    auto make_vals = [](DetRng & rng, size_t n, float scale, bool norm = false) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) { v[i] = norm ? (1.0f + rng.next(0.05f)) : rng.next(scale); }
        return v;
    };
    auto rms_norm = [](const float * x, const float * w, int d, float eps, float * out) {
        double ss = 0.0;
        for (int i = 0; i < d; ++i) { ss += static_cast<double>(x[i]) * x[i]; }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / d) + eps);
        for (int i = 0; i < d; ++i) { out[i] = x[i] * inv * (w ? w[i] : 1.0f); }
    };
    auto mm = [](const float * w, int ni, int no, const float * x, float * out) {
        for (int o = 0; o < no; ++o) {
            double s = 0.0;
            for (int i = 0; i < ni; ++i) { s += static_cast<double>(w[static_cast<size_t>(o) * ni + i]) * x[i]; }
            out[o] = static_cast<float>(s);
        }
    };
    auto rope_norm = [](float * vec, int hd, int pos, float base) {
        for (int i = 0; i < hd; i += 2) {
            const float th = static_cast<float>(pos) * std::pow(base, -static_cast<float>(i) / hd);
            const float c = std::cos(th), s = std::sin(th), x0 = vec[i], x1 = vec[i + 1];
            vec[i] = x0 * c - x1 * s; vec[i + 1] = x0 * s + x1 * c;
        }
    };
    const int n_layer = 4, n_vocab = 64, n_embd = 16, n_head = 4, n_kv = 2, hd = 4, n_ff = 32, n_ctx = 32, swa = 4;
    const float norm_eps = 1e-5f, post_eps = 1e-8f, rope_base = 500000.0f, logit_scale = 0.19611613f, softcap = 20.0f;
    auto run_case = [&](const std::string & tag, float ws, float ref_peps) -> float {
        GgufBuilder gb;
        gb.init_meta("muse-glimmer", n_layer, n_vocab, n_embd, n_head, n_kv, hd, n_ff, n_ctx, false);
        gb.set_f32("muse-glimmer.attention.layer_norm_rms_epsilon", norm_eps);
        gb.set_u32("muse-glimmer.attention.sliding_window", swa);
        gb.set_f32("muse-glimmer.rope.freq_base", rope_base);
        gb.set_f32("muse-glimmer.logit_scale", logit_scale);
        gb.set_f32("muse-glimmer.final_logit_softcapping", softcap);
        DetRng rng;
        const auto tok_w = make_vals(rng, static_cast<size_t>(n_embd) * n_vocab, ws);
        const auto out_w = make_vals(rng, static_cast<size_t>(n_embd) * n_vocab, 0.2f);
        const auto on_w  = make_vals(rng, n_embd, 0.05f, true);
        add_arr_f32(gb, "token_embd.weight", {n_embd, n_vocab}, tok_w);
        add_arr_f32(gb, "output.weight", {n_embd, n_vocab}, out_w);
        add_arr_f32(gb, "output_norm.weight", {n_embd}, on_w);
        struct Lyr { std::vector<float> an, apn, wq, wk, wv, wo, qn, kn, gate, fn, fpn, fg, fu, fd; };
        std::vector<Lyr> ly(n_layer);
        const int qdim = n_head * hd, kvdim = n_kv * hd;
        for (int il = 0; il < n_layer; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            auto & L = ly[il];
            L.an = make_vals(rng, n_embd, 0.05f, true); L.apn = make_vals(rng, n_embd, 0.05f, true);
            L.wq = make_vals(rng, n_embd * qdim, ws); L.wk = make_vals(rng, n_embd * kvdim, ws);
            L.wv = make_vals(rng, n_embd * kvdim, ws); L.wo = make_vals(rng, qdim * n_embd, ws);
            L.qn = make_vals(rng, hd, 0.05f, true); L.kn = make_vals(rng, hd, 0.05f, true);
            L.gate = make_vals(rng, n_embd * qdim, 0.2f);
            L.fn = make_vals(rng, n_embd, 0.05f, true); L.fpn = make_vals(rng, n_embd, 0.05f, true);
            L.fg = make_vals(rng, n_embd * n_ff, ws); L.fu = make_vals(rng, n_embd * n_ff, ws);
            L.fd = make_vals(rng, n_ff * n_embd, ws);
            add_arr_f32(gb, p + "attn_norm.weight", {n_embd}, L.an);
            add_arr_f32(gb, p + "post_attention_norm.weight", {n_embd}, L.apn);
            add_arr_f32(gb, p + "attn_q.weight", {n_embd, qdim}, L.wq);
            add_arr_f32(gb, p + "attn_k.weight", {n_embd, kvdim}, L.wk);
            add_arr_f32(gb, p + "attn_v.weight", {n_embd, kvdim}, L.wv);
            add_arr_f32(gb, p + "attn_output.weight", {qdim, n_embd}, L.wo);
            add_arr_f32(gb, p + "attn_q_norm.weight", {hd}, L.qn);
            add_arr_f32(gb, p + "attn_k_norm.weight", {hd}, L.kn);
            add_arr_f32(gb, p + "attn_gate.weight", {n_embd, qdim}, L.gate);
            add_arr_f32(gb, p + "ffn_norm.weight", {n_embd}, L.fn);
            add_arr_f32(gb, p + "post_ffw_norm.weight", {n_embd}, L.fpn);
            add_arr_f32(gb, p + "ffn_gate.weight", {n_embd, n_ff}, L.fg);
            add_arr_f32(gb, p + "ffn_up.weight", {n_embd, n_ff}, L.fu);
            add_arr_f32(gb, p + "ffn_down.weight", {n_ff, n_embd}, L.fd);
        }
        const std::string path = tmp_dir().file("muse_" + tag + ".gguf");
        check(gb.write(path), tag + ": write");
        std::unique_ptr<NativeWeightModel> wm;
        auto lr = NativeWeightModel::load(path, WeightMaterializeOptions{}, wm);
        check(lr.ok, tag + ": load (" + lr.error + ")");
        if (!lr.ok) { return 0.0f; }
        const auto & ad = wm->arch();
        check(ad.kind == ArchKind::MuseGlimmer && std::strcmp(arch_kind_name(ad.kind), "muse-glimmer") == 0 &&
              ad.rope_mode == RopeMode::Normal && ad.attn_gate_kind == 2 &&
              ad.residual_style == ResidualStyle::SandwichNorm && ad.tok_norm_no_weight && !ad.has_tok_norm &&
              std::fabs(ad.post_norm_eps - post_eps) < 1e-12f &&
              ad.is_swa_layer == std::vector<uint8_t>({1, 1, 1, 0}) &&
              ad.use_rope_layer == std::vector<uint8_t>({1, 1, 1, 0}) &&
              std::fabs(ad.logit_scale - logit_scale) < 1e-6f &&
              std::fabs(ad.final_logit_softcap - softcap) < 1e-6f, tag + ": arch flags");
        const std::vector<int32_t> prompt = {1, 3, 5, 7, 9, 11};
        const int T = static_cast<int>(prompt.size());
        auto eval_mode = [&](AttentionDispatch disp, std::vector<float> & out_lg) {
            Qwen2ContextConfig cfg{};
            cfg.n_ctx = 32; cfg.n_ubatch = 32; cfg.n_threads = 2; cfg.n_threads_batch = 2;
            cfg.kv_offload = false; cfg.attn_dispatch = disp;
            std::unique_ptr<Qwen2Runner> r;
            check(Qwen2Runner::create(*wm, cfg, r).ok() && r, tag + ": create");
            if (!r) { return; }
            check(r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok(), tag + ": eval");
            out_lg.assign(r->logits_data(-1), r->logits_data(-1) + n_vocab);
        };
        std::vector<float> lg_std, lg_fa;
        eval_mode(AttentionDispatch::Standard, lg_std);
        eval_mode(AttentionDispatch::FlashAttn, lg_fa);
        check(max_abs_diff(lg_std.data(), lg_fa.data(), n_vocab) < 1e-3f, tag + ": std vs fa");

        std::vector<float> h(T * n_embd);
        for (int t = 0; t < T; ++t) { rms_norm(tok_w.data() + prompt[t] * n_embd, nullptr, n_embd, norm_eps, h.data() + t * n_embd); }
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int il = 0; il < n_layer; ++il) {
            const auto & L = ly[il];
            const bool is_swa = (il % 4) != 3;
            std::vector<float> q(T * qdim), k(T * kvdim), v(T * kvdim), g(T * qdim), xn(n_embd);
            for (int t = 0; t < T; ++t) {
                rms_norm(h.data() + t * n_embd, L.an.data(), n_embd, norm_eps, xn.data());
                mm(L.wq.data(), n_embd, qdim, xn.data(), q.data() + t * qdim);
                mm(L.wk.data(), n_embd, kvdim, xn.data(), k.data() + t * kvdim);
                mm(L.wv.data(), n_embd, kvdim, xn.data(), v.data() + t * kvdim);
                mm(L.gate.data(), n_embd, qdim, xn.data(), g.data() + t * qdim);
                for (int ih = 0; ih < n_head; ++ih) {
                    float * qh = q.data() + t * qdim + ih * hd;
                    rms_norm(qh, L.qn.data(), hd, norm_eps, qh);
                    if (is_swa) { rope_norm(qh, hd, t, rope_base); }
                }
                for (int ikv = 0; ikv < n_kv; ++ikv) {
                    float * kh = k.data() + t * kvdim + ikv * hd;
                    rms_norm(kh, L.kn.data(), hd, norm_eps, kh);
                    if (is_swa) { rope_norm(kh, hd, t, rope_base); }
                }
            }
            for (int t = 0; t < T; ++t) {
                std::vector<float> a_out(qdim, 0.0f), ao(n_embd), an2(n_embd), fi(n_embd), fn(n_embd);
                std::vector<float> fgv(n_ff), fuv(n_ff), fmid(n_ff), fo(n_embd), fp(n_embd);
                const int j0 = is_swa ? std::max(0, t - swa + 1) : 0;
                for (int ih = 0; ih < n_head; ++ih) {
                    const int ikv = ih / (n_head / n_kv);
                    const float * qh = q.data() + t * qdim + ih * hd;
                    std::vector<float> sc(t - j0 + 1); float mx = -1e30f, den = 0.0f;
                    for (int j = j0; j <= t; ++j) {
                        float dot = 0.0f;
                        for (int d = 0; d < hd; ++d) { dot += qh[d] * k[j * kvdim + ikv * hd + d]; }
                        sc[j - j0] = dot * kq_scale; mx = std::max(mx, sc[j - j0]);
                    }
                    for (float & s : sc) { s = std::exp(s - mx); den += s; }
                    for (int j = j0; j <= t; ++j) {
                        const float w = sc[j - j0] / den;
                        for (int d = 0; d < hd; ++d) { a_out[ih * hd + d] += w * v[j * kvdim + ikv * hd + d]; }
                    }
                }
                for (int d = 0; d < qdim; ++d) { a_out[d] *= 1.0f / (1.0f + std::exp(-g[t * qdim + d])); }
                mm(L.wo.data(), qdim, n_embd, a_out.data(), ao.data());
                rms_norm(ao.data(), L.apn.data(), n_embd, ref_peps, an2.data());
                for (int d = 0; d < n_embd; ++d) { fi[d] = h[t * n_embd + d] + an2[d]; }
                rms_norm(fi.data(), L.fn.data(), n_embd, norm_eps, fn.data());
                mm(L.fg.data(), n_embd, n_ff, fn.data(), fgv.data());
                mm(L.fu.data(), n_embd, n_ff, fn.data(), fuv.data());
                for (int i = 0; i < n_ff; ++i) { fmid[i] = (fgv[i] / (1.0f + std::exp(-fgv[i]))) * fuv[i]; }
                mm(L.fd.data(), n_ff, n_embd, fmid.data(), fo.data());
                rms_norm(fo.data(), L.fpn.data(), n_embd, ref_peps, fp.data());
                for (int d = 0; d < n_embd; ++d) { h[t * n_embd + d] = fi[d] + fp[d]; }
            }
        }
        std::vector<float> fn(n_embd), ref_lg(n_vocab);
        rms_norm(h.data() + (T - 1) * n_embd, on_w.data(), n_embd, norm_eps, fn.data());
        mm(out_w.data(), n_embd, n_vocab, fn.data(), ref_lg.data());
        for (float & x : ref_lg) { x = softcap * std::tanh((x * logit_scale) / softcap); }
        return max_abs_diff(lg_std.data(), ref_lg.data(), n_vocab);
    };
    const float diff_exact = run_case("exact", 0.15f, post_eps);
    const float diff_ok = run_case("eps_ok", 0.002f, post_eps);
    const float diff_wrong = run_case("eps_wrong", 0.002f, norm_eps);
    check(diff_exact < 1e-4f, "muse-glimmer ref parity max_abs=" + std::to_string(diff_exact));
    check(diff_ok < 1e-4f && diff_wrong > 1e-3f,
          "muse-glimmer post_norm_eps=1e-8 ok=" + std::to_string(diff_ok) + " wrong=" + std::to_string(diff_wrong));
    auto expect_bad = [&](const std::string & tag, auto mutate) {
        GgufBuilder gb;
        gb.init_meta("muse-glimmer", 4, 64, 16, 4, 2, 4, 32, 32, false);
        gb.set_u32("muse-glimmer.attention.sliding_window", 4);
        gb.set_f32("muse-glimmer.logit_scale", logit_scale);
        mutate(gb);
        const std::string p = tmp_dir().file("muse_neg_" + tag + ".gguf");
        check(gb.write(p), "muse neg write " + tag);
        std::unique_ptr<NativeGgufModel> g;
        check(NativeGgufModel::open(p, {}, g).ok(), "muse neg open " + tag);
        ModelArchDesc d;
        check(!extract_and_validate_arch(*g, d).ok, "muse neg fail-closed " + tag);
    };
    expect_bad("moe", [](GgufBuilder & gb) { gb.set_u32("muse-glimmer.expert_count", 4); gb.set_u32("muse-glimmer.expert_used_count", 2); });
    expect_bad("ls0", [](GgufBuilder & gb) { gb.set_f32("muse-glimmer.logit_scale", 0.0f); });
    expect_bad("cap_neg", [](GgufBuilder & gb) { gb.set_f32("muse-glimmer.final_logit_softcapping", -1.0f); });
    std::printf("  [PASS] muse_glimmer_exact (diff=%g, eps_wrong=%g)\n", diff_exact, diff_wrong);
}

void test_qwen4exp_hc_stream_mean_capture() {
    const int64_t ne = 16, nh = 2, nkv = 1, hd = 8, nv = 64, nff = 32, nl = 4, hc = 4, hclr = 8;
    const int64_t nexp = 4, nused = 2, nffe = 16, inh = 2, idim = 8, topk = 8, kpool = 4;
    const int64_t sk = 4, sd = 8, snv = 2, snk = 2, vdim = sd * snv, cdim = 2 * sd * snk + vdim;
    GgufBuilder gb;
    gb.set_str("general.architecture", "qwen4exp");
    gb.set_u32("qwen4exp.block_count", nl); gb.set_u32("qwen4exp.context_length", 32);
    gb.set_u32("qwen4exp.embedding_length", ne); gb.set_u32("qwen4exp.feed_forward_length", nff);
    gb.set_u32("qwen4exp.attention.head_count", nh); gb.set_u32("qwen4exp.attention.head_count_kv", nkv);
    gb.set_u32("qwen4exp.attention.key_length", hd); gb.set_u32("qwen4exp.attention.value_length", hd);
    gb.set_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gb.set_f32("qwen4exp.rope.freq_base", 10000.0f); gb.set_u32("qwen4exp.rope.dimension_count", hd);
    gb.set_arr_u32("qwen4exp.rope.dimension_sections", {2u, 2u, 0u, 0u});
    gb.set_u32("qwen4exp.vocab_size", nv); gb.set_u32("qwen4exp.expert_count", nexp);
    gb.set_u32("qwen4exp.expert_used_count", nused); gb.set_u32("qwen4exp.expert_feed_forward_length", nffe);
    gb.set_u32("qwen4exp.expert_shared_feed_forward_length", nffe);
    gb.set_u32("qwen4exp.ssm.conv_kernel", sk); gb.set_u32("qwen4exp.ssm.inner_size", vdim);
    gb.set_u32("qwen4exp.ssm.state_size", sd); gb.set_u32("qwen4exp.ssm.time_step_rank", snv);
    gb.set_u32("qwen4exp.ssm.group_count", snk); gb.set_u32("qwen4exp.full_attention_interval", 4);
    gb.set_arr_bool("qwen4exp.attention.recurrent_layers", {1, 1, 1, 0});
    gb.set_u32("qwen4exp.hyper_connection.count", hc); gb.set_u32("qwen4exp.hyper_connection.low_rank", hclr);
    gb.set_u32("qwen4exp.attention.indexer.head_count", inh); gb.set_u32("qwen4exp.attention.indexer.key_length", idim);
    gb.set_u32("qwen4exp.attention.indexer.top_k", topk);
    const int32_t cr[4] = {0, 0, 0, static_cast<int32_t>(kpool)};
    gguf_set_arr_data(gb.gctx, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, cr, 4);
    gb.add_dummy_vocab(nv);
    gb.add_f32("token_embd.weight", {ne, nv}, 0.25f); gb.add_f32("output.weight", {ne, nv}, 0.15f);
    gb.add_f32("output_hc_norm.weight", {ne * hc}, 0.05f, true);
    gb.add_f32("output_hc_down.weight", {ne * hc, hclr}, 0.08f); gb.add_f32("output_hc_up.weight", {hclr, ne * hc}, 0.08f);
    for (int64_t il = 0; il < nl; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        gb.add_f32(p + "hc_attn_norm.weight", {ne * hc}, 0.05f, true);
        gb.add_f32(p + "hc_attn_down_inject.weight", {ne * hc, hclr + hc}, 0.15f);
        gb.add_f32(p + "hc_attn_up.weight", {hclr, ne * hc}, 0.12f);
        gb.add_f32(p + "hc_ffn_norm.weight", {ne * hc}, 0.05f, true);
        gb.add_f32(p + "hc_ffn_down_inject.weight", {ne * hc, hclr + hc}, 0.15f);
        gb.add_f32(p + "hc_ffn_up.weight", {hclr, ne * hc}, 0.12f);
        if (il < 3) {
            gb.add_f32(p + "attn_qkv_gate.weight", {ne, cdim + vdim}, 0.08f);
            gb.add_f32(p + "ssm_conv1d.weight", {sk, cdim}, 0.1f); gb.add_f32(p + "ssm_dt.bias", {snv}, 0.1f);
            gb.add_f32(p + "ssm_a", {snv}, 0.05f); gb.add_f32(p + "ssm_beta_alpha.weight", {ne, 2 * snv}, 0.08f);
            gb.add_f32(p + "ssm_norm.weight", {sd}, 0.05f, true); gb.add_f32(p + "ssm_out.weight", {vdim, ne}, 0.08f);
        } else {
            gb.add_f32(p + "attn_q.weight", {ne, nh * hd * 2}, 0.08f); gb.add_f32(p + "attn_k.weight", {ne, nkv * hd}, 0.08f);
            gb.add_f32(p + "attn_v.weight", {ne, nkv * hd}, 0.08f); gb.add_f32(p + "attn_output.weight", {nh * hd, ne}, 0.08f);
            gb.add_f32(p + "attn_q_norm.weight", {hd}, 0.05f, true); gb.add_f32(p + "attn_k_norm.weight", {hd}, 0.05f, true);
            gb.add_f32(p + "indexer.q_proj.weight", {ne, inh * idim}, 0.12f); gb.add_f32(p + "indexer.k_proj.weight", {ne, idim}, 0.12f);
            gb.add_f32(p + "indexer.q_norm.weight", {idim}, 0.05f, true); gb.add_f32(p + "indexer.k_norm.weight", {idim}, 0.05f, true);
        }
        gb.add_f32(p + "ffn_gate_inp.weight", {ne, nexp}, 0.12f);
        gb.add_f32(p + "ffn_gate_exps.weight", {ne, nffe, nexp}, 0.08f); gb.add_f32(p + "ffn_up_exps.weight", {ne, nffe, nexp}, 0.08f);
        gb.add_f32(p + "ffn_down_exps.weight", {nffe, ne, nexp}, 0.08f); gb.add_f32(p + "ffn_gate_shexp.weight", {ne, nffe}, 0.08f);
        gb.add_f32(p + "ffn_up_shexp.weight", {ne, nffe}, 0.08f); gb.add_f32(p + "ffn_down_shexp.weight", {nffe, ne}, 0.08f);
        gb.add_f32(p + "ffn_gate_inp_shexp.weight", {ne}, 0.08f);
    }
    const std::string path = tmp_dir().file("qwen4exp_hc_cap.gguf");
    check(gb.write(path), "qwen4exp_hc_cap: write");
    std::unique_ptr<NativeWeightModel> wm;
    auto lr = NativeWeightModel::load(path, WeightMaterializeOptions{}, wm);
    check(lr.ok, "qwen4exp_hc_cap: load (" + lr.error + ")");
    if (!lr.ok) { return; }
    Qwen2ContextConfig cfg{}; cfg.n_ctx = 32; cfg.n_ubatch = 32; cfg.n_threads = 2; cfg.n_threads_batch = 2; cfg.kv_offload = false;
    std::unique_ptr<Qwen2Runner> r;
    check(Qwen2Runner::create(*wm, cfg, r).ok() && r, "qwen4exp_hc_cap: create");
    if (!r) { return; }
    r->set_hidden_capture_layers({static_cast<int32_t>(Qwen2Runner::HiddenTapId::HyperConnResidual), 0, 3,
                                  static_cast<int32_t>(Qwen2Runner::HiddenTapId::ResultNorm)});
    const std::vector<int32_t> prompt = {1, 3, 5, 7};
    const std::vector<uint8_t> omask(prompt.size(), 1u);
    check(r->eval_tokens_masked(prompt.data(), prompt.size(), 0, omask.data()).ok(), "qwen4exp_hc_cap: eval");
    int32_t ne_res = 0, nt_res = 0, ne0 = 0, nt0 = 0, ne3 = 0, nt3 = 0, nen = 0, ntn = 0;
    const float * h_res = r->captured_hidden(static_cast<int32_t>(Qwen2Runner::HiddenTapId::HyperConnResidual), ne_res, nt_res);
    const float * h_l0 = r->captured_hidden(0, ne0, nt0);
    const float * h_l3 = r->captured_hidden(3, ne3, nt3);
    const float * h_rn = r->captured_hidden(static_cast<int32_t>(Qwen2Runner::HiddenTapId::ResultNorm), nen, ntn);
    check(h_res && ne_res == ne * hc && nt_res == 4, "hc_res width == hc*n_embd (got " + std::to_string(ne_res) + "x" + std::to_string(nt_res) + ")");
    check(h_l0 && ne0 == ne && nt0 == 4 && all_finite(h_l0, ne * 4), "l_out-0 width == n_embd (got " + std::to_string(ne0) + "x" + std::to_string(nt0) + ")");
    check(h_l3 && ne3 == ne && nt3 == 4 && all_finite(h_l3, ne * 4), "l_out-3 width == n_embd (got " + std::to_string(ne3) + "x" + std::to_string(nt3) + ")");
    check(h_rn && nen == ne && ntn == 4 && all_finite(h_rn, ne * 4), "result_norm width == n_embd (got " + std::to_string(nen) + "x" + std::to_string(ntn) + ")");
    if (h_res && h_l3 && ne_res == ne * hc && ne3 == ne && nt_res == 4 && nt3 == 4) {
        std::vector<float> ref(ne * 4, 0.0f); float sdiv = 0.0f;
        for (int t = 0; t < 4; ++t) {
            const float * b = h_res + static_cast<size_t>(t) * ne_res;
            for (int64_t d = 0; d < ne; ++d) {
                sdiv = std::max(sdiv, std::fabs(b[d] - b[ne + d]));
                double acc = 0.0;
                for (int64_t s = 0; s < hc; ++s) { acc += b[s * ne + d]; }
                ref[t * ne + d] = static_cast<float>(acc / hc);
            }
        }
        const float mdiff = max_abs_diff(h_l3, ref.data(), ref.size());
        check(sdiv > 1e-4f && mdiff < 1e-5f,
              "hc_stream_mean parity sdiv=" + std::to_string(sdiv) + " mdiff=" + std::to_string(mdiff));
        std::printf("  [PASS] qwen4exp_hc_stream_mean (sdiv=%g, mdiff=%g)\n", sdiv, mdiff);
    }
    r->set_hidden_capture_layers({});
    check(!r->hidden_capture_enabled() && r->hidden_capture_buffer_bytes() == 0, "hc capture cleared cleanly");
}

} // namespace

int main() {
    ensure_ggml_backends_loaded();
    std::printf("=== Zwaan Z10-Final Dense/Attention/MoE/MLA/Llama4 Expanded Suite ===\n");
    test_negative_controls();
    test_llama4_chunked_isolation();
    test_catalog_specs();
    test_tokenizer_templates_safetensors();
    test_muse_glimmer_exact();
    test_qwen4exp_hc_stream_mean_capture();
    std::printf("Z10F dense/moe expanded suite: %d PASS, %d FAIL (%d arch configs verified)\n",
                g_pass, g_fail, g_arch_verified);
    return g_fail == 0 ? 0 : 1;
}
