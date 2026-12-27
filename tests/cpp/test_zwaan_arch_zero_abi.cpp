// Zwaan Z10-Final Wave 1.5 — 14 ZERO-ABI Architectures End-to-End C99 ABI Suite.
// Exercises every architecture strictly through frozen zwaan_engine.h (47/47 ABI):
//   zwaan_model_load -> zwaan_context_create -> prefill -> decode -> rollback -> reset -> replay.
// Checks finite non-degenerate logits, token sensitivity, adapter switching, and fail-closed rejects.

#include "zwaan_engine.h"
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
int g_arch_ok = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

bool all_finite(const float * p, size_t n) {
    if (!p || n == 0) { return false; }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
    }
    return true;
}

float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { return 1e30f; }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

bool non_degenerate(const float * p, size_t n) {
    if (!p || n < 2) { return false; }
    float mn = p[0], mx = p[0];
    for (size_t i = 1; i < n; ++i) { mn = std::min(mn, p[i]); mx = std::max(mx, p[i]); }
    return (mx - mn) > 1e-6f;
}

struct ScopedTmpDir {
    std::string path;
    ScopedTmpDir() {
        std::string t = (std::filesystem::temp_directory_path() / "zwaan_w4_zero_XXXXXX").string();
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
    explicit DetRng(uint64_t seed = 0x9e3779b97f4a7c15ULL) : s(seed) {}
    float next(float scale = 0.14f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

struct GgufBuilder {
    gguf_context * gctx = nullptr;
    ggml_context * ctx  = nullptr;
    DetRng rng;

    GgufBuilder(size_t mem_bytes = 32ULL << 20, uint64_t seed = 0x9e3779b97f4a7c15ULL) : rng(seed) {
        gctx = gguf_init_empty();
        ggml_init_params gp{mem_bytes, nullptr, false};
        ctx = ggml_init(gp);
    }
    ~GgufBuilder() {
        if (ctx) { ggml_free(ctx); }
        if (gctx) { gguf_free(gctx); }
    }
    void set_str(const std::string & k, const std::string & v) { gguf_set_val_str(gctx, k.c_str(), v.c_str()); }
    void set_u32(const std::string & k, uint32_t v) { gguf_set_val_u32(gctx, k.c_str(), v); }
    void set_i32(const std::string & k, int32_t v)  { gguf_set_val_i32(gctx, k.c_str(), v); }
    void set_f32(const std::string & k, float v)    { gguf_set_val_f32(gctx, k.c_str(), v); }
    void set_bool(const std::string & k, bool v)    { gguf_set_val_bool(gctx, k.c_str(), v); }
    void set_arr_u32(const std::string & k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(gctx, k.c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void set_arr_i32(const std::string & k, const std::vector<int32_t> & v) {
        gguf_set_arr_data(gctx, k.c_str(), GGUF_TYPE_INT32, v.data(), v.size());
    }
    void set_arr_u64(const std::string & k, const std::vector<uint64_t> & v) {
        gguf_set_arr_data(gctx, k.c_str(), GGUF_TYPE_UINT64, v.data(), v.size());
    }
    void add_vocab(int64_t n_vocab) {
        std::vector<std::string> strs;
        std::vector<const char *> ptrs;
        for (int64_t i = 0; i < n_vocab; ++i) { strs.push_back("w" + std::to_string(i)); }
        for (const auto & s : strs) { ptrs.push_back(s.c_str()); }
        gguf_set_arr_str(gctx, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
        set_str("tokenizer.ggml.model", "gpt2");
        set_str("tokenizer.ggml.pre", "default");
        const char * dm[] = {"w0 w1"};
        gguf_set_arr_str(gctx, "tokenizer.ggml.merges", dm, 1);
        std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
        gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        std::vector<int32_t> tt(static_cast<size_t>(n_vocab), 1);
        gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        set_u32("tokenizer.ggml.bos_token_id", 1);
        set_u32("tokenizer.ggml.eos_token_id", 2);
    }
    void add_f32(const std::string & name, std::vector<int64_t> ne, float scale = 0.14f, bool is_norm = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * d = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { d[i] = is_norm ? (1.0f + rng.next(0.05f)) : rng.next(scale); }
        gguf_add_tensor(gctx, t);
    }
    void add_f32_const(const std::string & name, std::vector<int64_t> ne, float val) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = val; }
        gguf_add_tensor(gctx, t);
    }
    void add_i32_table(const std::string & name, int64_t ne0, int64_t ne1, int32_t mod) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        int32_t * d = static_cast<int32_t *>(t->data);
        for (int64_t i = 0; i < ne0 * ne1; ++i) { d[i] = static_cast<int32_t>(i % mod); }
        gguf_add_tensor(gctx, t);
    }
    void add_dense_ffn(const std::string & p, int64_t n_embd, int64_t n_ff) {
        add_f32(p + "ffn_gate.weight", {n_embd, n_ff});
        add_f32(p + "ffn_up.weight",   {n_embd, n_ff});
        add_f32(p + "ffn_down.weight", {n_ff, n_embd});
    }
    void add_moe_ffn(const std::string & p, int64_t n_embd, int64_t n_exp, int64_t n_ff_exp,
                     int64_t n_ff_sh, bool exp_bias = false, int64_t latent = 0,
                     bool hash_router = false, int64_t n_used = 2, int64_t n_vocab = 32) {
        if (hash_router) {
            add_i32_table(p + "ffn_gate_tid2eid.weight", n_used, n_vocab, static_cast<int32_t>(n_exp));
        } else {
            add_f32(p + "ffn_gate_inp.weight", {n_embd, n_exp});
            if (exp_bias) { add_f32(p + "exp_probs_b.bias", {n_exp}, 0.05f); }
        }
        const int64_t ein = latent > 0 ? latent : n_embd;
        if (latent > 0) {
            add_f32(p + "ffn_routed_down.weight", {n_embd, latent});
            add_f32(p + "ffn_routed_up.weight",   {latent, n_embd});
        }
        add_f32(p + "ffn_gate_exps.weight", {ein, n_ff_exp, n_exp});
        add_f32(p + "ffn_up_exps.weight",   {ein, n_ff_exp, n_exp});
        add_f32(p + "ffn_down_exps.weight", {n_ff_exp, ein, n_exp});
        if (n_ff_sh > 0) {
            add_f32(p + "ffn_gate_shexp.weight", {n_embd, n_ff_sh});
            add_f32(p + "ffn_up_shexp.weight",   {n_embd, n_ff_sh});
            add_f32(p + "ffn_down_shexp.weight", {n_ff_sh, n_embd});
        }
    }
    void add_hc_layer(const std::string & p, int64_t n_embd, int64_t hc, bool mhc) {
        const int64_t md = mhc ? (2 + hc) * hc : 2 * hc;
        const int64_t sd = mhc ? 3 : 2;
        add_f32(p + "hc_attn_fn.weight",    {hc * n_embd, md}, 0.05f);
        add_f32_const(p + "hc_attn_base.weight",  {md}, 0.0f);
        add_f32_const(p + "hc_attn_scale.weight", {sd}, 0.5f);
        add_f32(p + "hc_ffn_fn.weight",     {hc * n_embd, md}, 0.05f);
        add_f32_const(p + "hc_ffn_base.weight",   {md}, 0.0f);
        add_f32_const(p + "hc_ffn_scale.weight",  {sd}, 0.5f);
    }
    void add_hc_head(int64_t n_embd, int64_t hc) {
        add_f32("output_hc_fn.weight", {hc * n_embd, hc}, 0.05f);
        add_f32_const("output_hc_base.weight",  {hc}, 0.0f);
        add_f32_const("output_hc_scale.weight", {1},  0.5f);
    }
    void add_dsa_indexer(const std::string & p, int64_t n_embd, int64_t q_lr, int64_t idx_nh,
                         int64_t idx_hd, bool use_q_proj, bool q_norm, bool k_norm_b, bool ssmax, bool kpool_t, int64_t kpool = 2) {
        if (use_q_proj) { add_f32(p + "indexer.q_proj.weight", {n_embd, idx_nh * idx_hd}); }
        else            { add_f32(p + "indexer.attn_q_b.weight", {q_lr, idx_nh * idx_hd}); }
        if (q_norm) {
            add_f32(p + "indexer.q_norm.weight", {idx_nh * idx_hd}, 1.0f, true);
            add_f32_const(p + "indexer.q_norm.bias", {idx_nh * idx_hd}, 0.0f);
        }
        add_f32(p + "indexer.attn_k.weight", {n_embd, idx_hd});
        add_f32(p + "indexer.k_norm.weight", {idx_hd}, 1.0f, true);
        if (k_norm_b) { add_f32_const(p + "indexer.k_norm.bias", {idx_hd}, 0.0f); }
        add_f32(p + "indexer.proj.weight", {n_embd, idx_nh});
        if (ssmax) {
            add_f32_const(p + "indexer.ssmax.weight", {idx_nh}, 0.1f);
            add_f32_const(p + "indexer.ssmax.bias",   {idx_nh}, 1.0f);
        }
        if (kpool_t) {
            add_f32(p + "indexer_compressor_value.weight", {idx_hd, idx_hd});
            add_f32(p + "indexer_compressor_gate.weight",  {idx_hd, idx_hd});
            add_f32(p + "indexer_compressor_ape.weight",   {idx_hd, kpool});
            add_f32(p + "indexer_compressor_norm.weight",  {idx_hd}, 1.0f, true);
        }
    }
    void add_kda_layer(const std::string & p, int64_t n_embd, int64_t nh, int64_t hd, int64_t ck, bool with_b_proj) {
        const int64_t din = nh * hd;
        add_f32(p + "attn_q.weight", {n_embd, din});
        add_f32(p + "attn_k.weight", {n_embd, din});
        add_f32(p + "attn_v.weight", {n_embd, din});
        add_f32(p + "attn_output.weight", {din, n_embd});
        add_f32(p + "ssm_conv1d_q.weight", {ck, din}, 0.1f);
        add_f32(p + "ssm_conv1d_k.weight", {ck, din}, 0.1f);
        add_f32(p + "ssm_conv1d_v.weight", {ck, din}, 0.1f);
        if (with_b_proj) {
            add_f32(p + "ssm_f_a.weight", {n_embd, hd});
            add_f32(p + "ssm_f_b.weight", {hd, din});
            add_f32(p + "ssm_g_a.weight", {n_embd, hd});
            add_f32(p + "ssm_g_b.weight", {hd, din});
        } else {
            add_f32(p + "ssm_f_a.weight", {n_embd, din});
            add_f32(p + "ssm_g_a.weight", {n_embd, din});
        }
        add_f32(p + "ssm_beta.weight", {n_embd, nh});
        add_f32_const(p + "ssm_a", {1, nh}, 0.25f);
        add_f32_const(p + "ssm_dt.bias", {din}, 0.0f);
        add_f32(p + "ssm_norm.weight", {hd}, 1.0f, true);
    }
    void add_engram(const std::string & p, int64_t n_embd, int64_t hc, int64_t ple_nh, int64_t ple_hd, bool flash_extras) {
        add_f32(p + "engram_kv.weight", {ple_nh * ple_hd, n_embd * (hc + 1)}, 0.05f);
        add_f32(p + "engram_gate.weight", {n_embd, hc}, 0.1f);
        if (flash_extras) {
            add_f32_const(p + "engram_kv_b.weight", {n_embd, hc + 1}, 0.0f);
            add_f32(p + "engram_lookup_norm.weight", {ple_hd, ple_nh}, 1.0f, true);
            add_f32(p + "engram_pre_gamma.weight", {n_embd}, 1.0f, true);
            add_f32_const(p + "engram_hc_scale.weight", {n_embd, hc}, 0.0f);
        }
    }
    void write(const std::string & path) { gguf_write_to_file(gctx, path.c_str(), false); }
};

void set_base_kv(GgufBuilder & b, const std::string & a, int64_t n_l, int64_t n_embd, int64_t n_ff,
                 int64_t nh, int64_t hkv, int64_t hd_k, int64_t hd_v, int64_t n_vocab = 32, int64_t n_ctx = 32) {
    b.set_str("general.architecture", a);
    b.set_u32(a + ".block_count", static_cast<uint32_t>(n_l));
    b.set_u32(a + ".embedding_length", static_cast<uint32_t>(n_embd));
    b.set_u32(a + ".feed_forward_length", static_cast<uint32_t>(n_ff));
    b.set_u32(a + ".attention.head_count", static_cast<uint32_t>(nh));
    b.set_u32(a + ".attention.head_count_kv", static_cast<uint32_t>(hkv));
    b.set_u32(a + ".attention.key_length", static_cast<uint32_t>(hd_k));
    b.set_u32(a + ".attention.value_length", static_cast<uint32_t>(hd_v));
    b.set_u32(a + ".context_length", static_cast<uint32_t>(n_ctx));
    b.set_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
    b.set_f32(a + ".rope.freq_base", 10000.0f);
    b.add_vocab(n_vocab);
}

void set_moe_kv(GgufBuilder & b, const std::string & a, uint32_t n_exp, uint32_t n_used, uint32_t n_ff_exp,
                uint32_t n_sh = 1, uint32_t lead_dense = 0, uint32_t gating = 0) {
    b.set_u32(a + ".expert_count", n_exp);
    b.set_u32(a + ".expert_used_count", n_used);
    b.set_u32(a + ".expert_feed_forward_length", n_ff_exp);
    if (n_sh > 0) { b.set_u32(a + ".expert_shared_count", n_sh); }
    if (lead_dense > 0) { b.set_u32(a + ".leading_dense_block_count", lead_dense); }
    if (gating > 0) { b.set_u32(a + ".expert_gating_func", gating); }
}

bool run_c99_abi_lifecycle(zwaan_engine_t * eng, const std::string & label, const std::string & path,
                           int32_t n_vocab, bool test_rollback = true, std::vector<float> * out_prefill = nullptr,
                           const std::vector<zwaan_token_t> & prompt = {3, 7, 11, 5}) {
    std::fprintf(stderr, "[RUN] %s\n", label.c_str());
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * model = nullptr;
    if (zwaan_model_load(eng, path.c_str(), &mp, &model) != ZWAAN_STATUS_OK || !model) {
        std::fprintf(stderr, "[FAIL] %s: zwaan_model_load failed: %s\n", label.c_str(), zwaan_last_error_message());
        g_fail++;
        return false;
    }
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 32; cp.n_batch = 16; cp.n_ubatch = 16; cp.n_seq_max = 1;
    cp.n_threads = 1; cp.n_threads_batch = 1; cp.kv_offload = false; cp.flash_attn = false;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F32; cp.kv_type_v = ZWAAN_KV_DTYPE_F32;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(model, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx) {
        std::fprintf(stderr, "[FAIL] %s: zwaan_context_create failed: %s\n", label.c_str(), zwaan_last_error_message());
        zwaan_model_free(model); g_fail++; return false;
    }

    zwaan_status_t st = zwaan_eval_prefill(ctx, 0, prompt.data(), prompt.size(), 0, true);
    check(st == ZWAAN_STATUS_OK, label + " prefill ok (" + std::string(zwaan_last_error_message()) + ")");
    zwaan_logits_view_t lv{};
    st = zwaan_context_get_logits_view(ctx, -1, &lv);
    check(st == ZWAAN_STATUS_OK && lv.vocab_size == n_vocab && all_finite(lv.data, static_cast<size_t>(n_vocab)) &&
          non_degenerate(lv.data, static_cast<size_t>(n_vocab)), label + " prefill logits finite & non-degenerate");
    std::vector<float> p1(lv.data, lv.data + n_vocab);
    if (out_prefill) { *out_prefill = p1; }

    // Decode 1 token and check finite non-degenerate logits.
    st = zwaan_eval_decode(ctx, 0, 13, static_cast<zwaan_pos_t>(prompt.size()), true);
    check(st == ZWAAN_STATUS_OK, label + " decode ok");
    st = zwaan_context_get_logits_view(ctx, -1, &lv);
    check(st == ZWAAN_STATUS_OK && all_finite(lv.data, static_cast<size_t>(n_vocab)), label + " decode logits finite");
    std::vector<float> d1(lv.data, lv.data + n_vocab);

    if (test_rollback) {
        st = zwaan_kv_rollback(ctx, 0, static_cast<zwaan_pos_t>(prompt.size()), -1);
        check(st == ZWAAN_STATUS_OK, label + " rollback ok");
        st = zwaan_eval_decode(ctx, 0, 13, static_cast<zwaan_pos_t>(prompt.size()), true);
        check(st == ZWAAN_STATUS_OK, label + " post-rollback decode ok");
        st = zwaan_context_get_logits_view(ctx, -1, &lv);
        check(st == ZWAAN_STATUS_OK && max_abs_diff(d1.data(), lv.data, static_cast<size_t>(n_vocab)) < 1e-4f,
              label + " post-rollback deterministic replay");
    }

    // Reset + replay prompt -> exact match.
    st = zwaan_context_reset(ctx);
    check(st == ZWAAN_STATUS_OK, label + " reset ok");
    st = zwaan_eval_prefill(ctx, 0, prompt.data(), prompt.size(), 0, true);
    check(st == ZWAAN_STATUS_OK, label + " replay prefill ok");
    st = zwaan_context_get_logits_view(ctx, -1, &lv);
    check(st == ZWAAN_STATUS_OK && max_abs_diff(p1.data(), lv.data, static_cast<size_t>(n_vocab)) < 1e-4f,
          label + " reset replay deterministic");

    // Distinct prompt yields distinct logits (proves real token-dependent compute).
    zwaan_context_reset(ctx);
    std::vector<zwaan_token_t> alt = {17, 2, 9, 21};
    st = zwaan_eval_prefill(ctx, 0, alt.data(), alt.size(), 0, true);
    check(st == ZWAAN_STATUS_OK && zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK &&
          max_abs_diff(p1.data(), lv.data, static_cast<size_t>(n_vocab)) > 1e-5f,
          label + " distinct prompt changes logits");

    zwaan_context_free(ctx);
    zwaan_model_free(model);
    g_arch_ok++;
    return true;
}

void expect_reject(zwaan_engine_t * eng, const std::string & label, const std::string & path) {
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * m = nullptr;
    zwaan_status_t st = zwaan_model_load(eng, path.c_str(), &mp, &m);
    check(st != ZWAAN_STATUS_OK && m == nullptr, label + " rejected fail-closed");
    if (m) { zwaan_model_free(m); }
}

void test_mistral4(zwaan_engine_t * eng) {
    GgufBuilder b;
    set_base_kv(b, "mistral4", 2, 16, 32, 2, 1, 12, 8);
    b.set_u32("mistral4.attention.q_lora_rank", 8);
    b.set_u32("mistral4.attention.kv_lora_rank", 8);
    b.set_u32("mistral4.attention.key_length_mla", 12);
    b.set_u32("mistral4.attention.value_length_mla", 8);
    b.set_u32("mistral4.rope.dimension_count", 4);
    set_moe_kv(b, "mistral4", 4, 2, 16, 1, 1, 1);
    b.add_f32("token_embd.weight", {16, 32});
    b.add_f32("output_norm.weight", {16}, 1.0f, true);
    b.add_f32("output.weight", {16, 32});
    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "attn_norm.weight", {16}, 1.0f, true);
        b.add_f32(p + "attn_q_a.weight", {16, 8});
        b.add_f32(p + "attn_q_a_norm.weight", {8}, 1.0f, true);
        b.add_f32(p + "attn_q_b.weight", {8, 24});
        b.add_f32(p + "attn_kv_a_mqa.weight", {16, 12});
        b.add_f32(p + "attn_kv_a_norm.weight", {8}, 1.0f, true);
        b.add_f32(p + "attn_k_b.weight", {8, 8, 2});
        b.add_f32(p + "attn_v_b.weight", {8, 8, 2});
        b.add_f32(p + "attn_output.weight", {16, 16});
        b.add_f32(p + "ffn_norm.weight", {16}, 1.0f, true);
        if (il == 0) { b.add_dense_ffn(p, 16, 32); }
        else         { b.add_moe_ffn(p, 16, 4, 16, 16); }
    }
    auto path = tmp_dir().file("mistral4.gguf"); b.write(path);
    run_c99_abi_lifecycle(eng, "mistral4", path, 32);
}

void test_mobilellm(zwaan_engine_t * eng) {
    GgufBuilder b;
    set_base_kv(b, "mobilellm", 2, 16, 32, 2, 1, 8, 8);
    b.set_u32("mobilellm.num_loops", 2);
    b.set_u32("mobilellm.num_phys_layers", 2);
    b.add_f32("token_embd.weight", {16, 32});
    b.add_f32("output_norm.weight", {16}, 1.0f, true);
    b.add_f32("output.weight", {16, 32});
    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "attn_norm.weight", {16}, 1.0f, true);
        b.add_f32(p + "attn_q.weight", {16, 16});
        b.add_f32(p + "attn_k.weight", {16, 8});
        b.add_f32(p + "attn_v.weight", {16, 8});
        b.add_f32(p + "attn_output.weight", {16, 16});
        b.add_f32(p + "ffn_norm.weight", {16}, 1.0f, true);
        b.add_dense_ffn(p, 16, 32);
    }
    auto path = tmp_dir().file("mobilellm.gguf"); b.write(path);
    run_c99_abi_lifecycle(eng, "mobilellm", path, 32);
}

void test_llama4_dense_mobilellm(zwaan_engine_t * eng) {
    // 1. MobileLLM-R1 GGUF layout: general.architecture="llama4", expert_count=0, sliding_window=0, tied embeddings.
    {
        GgufBuilder b;
        set_base_kv(b, "llama4", 2, 16, 32, 2, 1, 8, 8);
        b.set_u32("llama4.expert_count", 0);
        b.set_u32("llama4.expert_used_count", 0);
        b.set_u32("llama4.interleave_moe_layer_step", 1);
        b.set_u32("llama4.attention.sliding_window", 0);
        b.add_f32("token_embd.weight", {16, 32});
        b.add_f32("output_norm.weight", {16}, 1.0f, true);
        for (int il = 0; il < 2; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            b.add_f32(p + "attn_norm.weight", {16}, 1.0f, true);
            b.add_f32(p + "attn_q.weight", {16, 16});
            b.add_f32(p + "attn_k.weight", {16, 8});
            b.add_f32(p + "attn_v.weight", {16, 8});
            b.add_f32(p + "attn_output.weight", {16, 16});
            b.add_f32(p + "ffn_norm.weight", {16}, 1.0f, true);
            b.add_dense_ffn(p, 16, 32);
        }
        auto path = tmp_dir().file("llama4_dense_mobilellm.gguf"); b.write(path);
        run_c99_abi_lifecycle(eng, "llama4_dense_mobilellm", path, 32);
    }
    // 2. Dense llama4 without sliding_window KV (4 layers -> iRoPE + chunked SWA + temp scale on layer 3).
    {
        GgufBuilder b;
        set_base_kv(b, "llama4", 4, 16, 32, 2, 1, 8, 8);
        b.add_f32("token_embd.weight", {16, 32});
        b.add_f32("output_norm.weight", {16}, 1.0f, true);
        for (int il = 0; il < 4; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            b.add_f32(p + "attn_norm.weight", {16}, 1.0f, true);
            b.add_f32(p + "attn_q.weight", {16, 16});
            b.add_f32(p + "attn_k.weight", {16, 8});
            b.add_f32(p + "attn_v.weight", {16, 8});
            b.add_f32(p + "attn_output.weight", {16, 16});
            b.add_f32(p + "ffn_norm.weight", {16}, 1.0f, true);
            b.add_dense_ffn(p, 16, 32);
        }
        auto path = tmp_dir().file("llama4_dense_mobilellm_chunked.gguf"); b.write(path);
        run_c99_abi_lifecycle(eng, "llama4_dense_mobilellm_chunked", path, 32);
    }
}

void test_gptj(zwaan_engine_t * eng) {
    GgufBuilder b;
    set_base_kv(b, "gptj", 2, 16, 32, 2, 2, 8, 8);
    b.set_f32("gptj.attention.layer_norm_epsilon", 1e-5f);
    b.set_u32("gptj.rope.dimension_count", 4);
    b.add_f32("token_embd.weight", {16, 32});
    b.add_f32("output_norm.weight", {16}, 1.0f, true);
    b.add_f32_const("output_norm.bias", {16}, 0.0f);
    b.add_f32("output.weight", {16, 32});
    b.add_f32_const("output.bias", {32}, 0.0f);
    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "attn_norm.weight", {16}, 1.0f, true);
        b.add_f32_const(p + "attn_norm.bias", {16}, 0.0f);
        b.add_f32(p + "attn_q.weight", {16, 16});
        b.add_f32(p + "attn_k.weight", {16, 16});
        b.add_f32(p + "attn_v.weight", {16, 16});
        b.add_f32(p + "attn_output.weight", {16, 16});
        b.add_f32(p + "ffn_up.weight", {16, 32});
        b.add_f32_const(p + "ffn_up.bias", {32}, 0.0f);
        b.add_f32(p + "ffn_down.weight", {32, 16});
        b.add_f32_const(p + "ffn_down.bias", {16}, 0.0f);
    }
    auto path = tmp_dir().file("gptj.gguf"); b.write(path);
    run_c99_abi_lifecycle(eng, "gptj", path, 32);
}

void test_graniteswitch(zwaan_engine_t * eng) {
    GgufBuilder b;
    set_base_kv(b, "graniteswitch", 2, 16, 32, 2, 1, 8, 8);
    b.set_u32("graniteswitch.adapter_count", 2);
    b.set_u32("graniteswitch.adapter_lora_rank", 4);
    b.set_f32("graniteswitch.adapter_router_gain", 10000.0f);
    b.set_f32("graniteswitch.embedding_scale", 1.2f);
    b.set_f32("graniteswitch.residual_scale", 0.5f);
    b.set_f32("graniteswitch.attention.scale", 0.35f);
    b.set_f32("graniteswitch.logit_scale", 2.0f);
    b.set_arr_i32("graniteswitch.adapter_token_ids_activate",   {28, 29});
    b.set_arr_i32("graniteswitch.adapter_token_ids_substitute", {4, 5});
    b.add_f32("token_embd.weight", {16, 32});
    b.add_f32("output_norm.weight", {16}, 1.0f, true);
    b.add_f32("output.weight", {16, 32});
    auto add_lora = [&](const std::string & p, const char * stem, int64_t in_d, int64_t out_d) {
        b.add_f32(p + stem + ".lora_a", {in_d, 4, 3}, 0.2f);
        b.add_f32(p + stem + ".lora_b", {4, out_d, 3}, 0.2f);
    };
    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "attn_norm.weight", {16}, 1.0f, true);
        b.add_f32(p + "attn_qkv.weight", {16, 32});
        b.add_f32(p + "attn_output.weight", {16, 16});
        b.add_f32(p + "ffn_norm.weight", {16}, 1.0f, true);
        b.add_dense_ffn(p, 16, 32);
        add_lora(p, "attn_q", 16, 16);
        add_lora(p, "attn_k", 16, 8);
        add_lora(p, "attn_v", 16, 8);
        add_lora(p, "attn_output", 16, 16);
        add_lora(p, "ffn_gate", 16, 32);
        add_lora(p, "ffn_up", 16, 32);
        add_lora(p, "ffn_down", 32, 16);
    }
    auto path = tmp_dir().file("graniteswitch.gguf"); b.write(path);
    std::vector<float> base_l, act_l;
    run_c99_abi_lifecycle(eng, "graniteswitch", path, 32, true, &base_l, {4, 7, 11, 5});
    // Activate token 28 substitutes to token 4, so difference MUST come from LoRA adapter slot 1!
    zwaan_model_params_t mp = zwaan_model_default_params();
    zwaan_model_t * m = nullptr;
    if (zwaan_model_load(eng, path.c_str(), &mp, &m) == ZWAAN_STATUS_OK) {
        zwaan_context_params_t cp = zwaan_context_default_params();
        cp.n_ctx = 32; cp.n_batch = 16; cp.n_ubatch = 16; cp.n_seq_max = 1;
        cp.n_threads = 1; cp.n_threads_batch = 1; cp.kv_offload = false; cp.flash_attn = false;
        zwaan_context_t * ctx = nullptr;
        if (zwaan_context_create(m, &cp, &ctx) == ZWAAN_STATUS_OK) {
            std::vector<zwaan_token_t> ap = {28, 7, 11, 5};
            zwaan_eval_prefill(ctx, 0, ap.data(), ap.size(), 0, true);
            zwaan_logits_view_t lv{};
            zwaan_context_get_logits_view(ctx, -1, &lv);
            check(max_abs_diff(base_l.data(), lv.data, 32) > 1e-4f, "graniteswitch activate token engages LoRA slot 1");
            zwaan_context_free(ctx);
        }
        zwaan_model_free(m);
    }
}

void test_absorbed_mla_dsa(zwaan_engine_t * eng, const std::string & a, bool has_kpool, bool has_ssmax,
                           bool direct_q, bool use_ihc, bool use_mhc, bool is_flash, bool has_engram, bool has_kda, bool bailing_gate) {
    const bool use_idx = !bailing_gate;
    const int64_t n_embd = 16, n_ff = 32, nh = 2, q_lr = 8, kv_lr = 8, hd_k = 12, hd_v = 8, n_rot = 4, n_vocab = 32;
    const int64_t hc = 2, idx_nh = 2, idx_hd = 8;
    GgufBuilder b(32ULL << 20, 0x12345ULL + static_cast<uint64_t>(a.size() * 997 + (is_flash ? 17 : 0)));
    set_base_kv(b, a, 2, n_embd, n_ff, nh, has_kda ? 0 : 1, hd_k, hd_v, n_vocab);
    if (has_kda) {
        b.set_arr_i32(a + ".attention.head_count",    {2, 2});
        b.set_arr_i32(a + ".attention.head_count_kv", {0, 1});
        b.set_u32(a + ".kda.head_dim", 8);
        if (bailing_gate) {
            b.set_bool(a + ".kda.safe_gate", true);
            b.set_f32(a + ".kda.gate_lower_bound", -5.0f);
        }
    }
    b.set_u32(a + ".attention.q_lora_rank", direct_q ? 0 : q_lr);
    b.set_u32(a + ".attention.kv_lora_rank", kv_lr);
    b.set_u32(a + ".attention.key_length_mla", hd_k);
    b.set_u32(a + ".attention.value_length_mla", hd_v);
    b.set_u32(a + ".rope.dimension_count", n_rot);
    if (use_ihc || use_mhc) {
        b.set_u32(a + ".hyper_connection.count", hc);
        b.set_f32(a + ".hyper_connection.epsilon", 1e-6f);
        if (use_mhc) { b.set_u32(a + ".hyper_connection.sinkhorn_iterations", 4); }
        else         { b.set_f32(a + ".hyper_connection.magnitude", 2.0f); }
    }
    if (use_idx) {
        b.set_u32(a + ".attention.indexer.head_count", idx_nh);
        b.set_u32(a + ".attention.indexer.key_length", idx_hd);
        b.set_u32(a + ".attention.indexer.top_k", has_kpool ? 2 : 3);
        if (has_kpool) { b.set_u32(a + ".attention.indexer.kpool", 2); }
    }
    if (has_ssmax) {
        b.set_arr_i32(a + ".attention.rope_pattern", {1, 0});
        b.set_arr_i32(a + ".attention.kv_source_map", {-1, 0});
        b.set_f32(a + ".final_logit_softcapping", 30.0f);
    }
    if (is_flash) {
        b.set_u32(a + ".attention.sliding_window", 4);
        b.set_arr_i32(a + ".attention.sliding_window_pattern", {1, 0});
        b.set_u32(a + ".expert_latent_length", 8);
        b.set_f32(a + ".swiglu_clamp_exp", 7.0f);
        b.set_f32(a + ".swiglu_clamp_shexp", 7.0f);
    }
    if (has_engram) {
        b.set_u32(a + ".ple.ngram_size", 2);
        b.set_u32(a + ".ple.heads_per_ngram", 2);
        b.set_u32(a + ".ple.n_heads", 2);
        b.set_u32(a + ".ple.head_dim", 4);
        b.set_u32(a + ".engram.pad_token_id", 0);
        b.set_arr_u32(a + ".ple.head_vocab_sizes", {16, 16});
        b.set_arr_u32(a + ".ple.head_offsets", {0, 16});
        b.set_arr_u64(a + ".ple.layer_multipliers", {131, 977});
        std::vector<int32_t> tmap(n_vocab);
        for (int i = 0; i < n_vocab; ++i) { tmap[i] = i; }
        b.set_arr_i32(a + ".engram.token_map", tmap);
        b.add_f32("per_layer_token_embd.weight", {4, 32}, 0.1f);
    }
    set_moe_kv(b, a, 4, 2, 16, 1, 1, 2);
    b.add_f32("token_embd.weight", {n_embd, n_vocab});
    b.add_f32("output_norm.weight", {n_embd}, 1.0f, true);
    b.add_f32("output.weight", {n_embd, n_vocab});
    if (use_ihc || use_mhc) { b.add_hc_head(n_embd, hc); }
    if (has_ssmax) { b.add_f32_const("rope_freqs.weight", {n_rot / 2}, 1.0f); }

    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        if (use_ihc || use_mhc) { b.add_hc_layer(p, n_embd, hc, use_mhc); }
        if (has_engram && il == 1) { b.add_engram(p, n_embd, hc, 2, 4, is_flash); }
        b.add_f32(p + "attn_norm.weight", {n_embd}, 1.0f, true);
        if (has_kda && il == 0) {
            b.add_kda_layer(p, n_embd, nh, 8, 3, !bailing_gate);
        } else {
            const bool own_kv = !(has_ssmax && il == 1);
            if (direct_q) {
                b.add_f32(p + "attn_q.weight", {n_embd, nh * hd_k});
            } else {
                b.add_f32(p + "attn_q_a.weight", {n_embd, q_lr});
                b.add_f32(p + "attn_q_a_norm.weight", {q_lr}, 1.0f, true);
                b.add_f32(p + "attn_q_b.weight", {q_lr, nh * hd_k});
            }
            if (own_kv) {
                b.add_f32(p + "attn_kv_a_mqa.weight", {n_embd, kv_lr + n_rot});
                b.add_f32(p + "attn_kv_a_norm.weight", {kv_lr}, 1.0f, true);
            }
            b.add_f32(p + "attn_k_b.weight", {hd_k - n_rot, kv_lr, nh});
            b.add_f32(p + "attn_v_b.weight", {kv_lr, hd_v, nh});
            b.add_f32(p + "attn_output.weight", {nh * hd_v, n_embd});
            if (use_ihc) {
                b.add_f32(p + "attn_gate.weight", {n_embd, nh * hd_v});
                b.add_f32_const(p + "attn_sinks.weight", {nh}, -1.0f);
            } else if (bailing_gate) {
                b.add_f32(p + "attn_gate.weight", {n_embd, nh});
            }
            if (has_ssmax) {
                b.add_f32_const(p + "attn_ssmax.weight", {nh}, 0.1f);
                b.add_f32_const(p + "attn_ssmax.bias",   {nh}, 1.0f);
            }
            if (is_flash) { b.add_f32(p + "attn_post_norm.weight", {n_embd}, 1.0f, true); }
            if (use_idx) {
                b.add_dsa_indexer(p, n_embd, q_lr, idx_nh, idx_hd, direct_q, has_ssmax, !use_ihc, has_ssmax, has_kpool, 2);
            }
        }
        b.add_f32(p + "ffn_norm.weight", {n_embd}, 1.0f, true);
        if (il == 0) { b.add_dense_ffn(p, n_embd, n_ff); }
        else         { b.add_moe_ffn(p, n_embd, 4, 16, 16, true, is_flash ? 8 : 0); }
        if (is_flash) { b.add_f32(p + "ffn_post_norm.weight", {n_embd}, 1.0f, true); }
    }
    auto path = tmp_dir().file(a + ".gguf"); b.write(path);
    run_c99_abi_lifecycle(eng, a, path, static_cast<int32_t>(n_vocab), true);
}

void test_deepseek4_family(zwaan_engine_t * eng, const std::string & a, bool is_v41) {
    const int64_t n_embd = 16, n_ff = 32, nh = 2, q_lr = 8, hd = 8, n_rot = 4, hc = 2, n_vocab = 32;
    GgufBuilder b(32ULL << 20, is_v41 ? 0x414141ULL : 0x404040ULL);
    set_base_kv(b, a, 2, n_embd, n_ff, nh, 1, hd, hd, n_vocab);
    b.set_u32(a + ".attention.q_lora_rank", q_lr);
    b.set_u32(a + ".attention.key_length_mla", hd);
    b.set_u32(a + ".attention.value_length_mla", hd);
    b.set_u32(a + ".rope.dimension_count", n_rot);
    b.set_u32(a + ".hyper_connection.count", hc);
    b.set_u32(a + ".hyper_connection.sinkhorn_iterations", 4);
    b.set_f32(a + ".hyper_connection.epsilon", 1e-6f);
    b.set_u32(a + ".attention.o_lora_rank", 4);
    b.set_u32(a + ".attention.o_group_count", 2);
    b.set_f32(a + ".swiglu_clamp_exp", 7.0f);
    b.set_f32(a + ".swiglu_clamp_shexp", 7.0f);
    if (!is_v41) { b.set_u32(a + ".hash_layer_count", 2); }
    else {
        b.set_arr_i32(a + ".attention.kv_source_layers", {-1, 0});
        b.set_u32(a + ".ple.ngram_size", 2);
        b.set_u32(a + ".ple.heads_per_ngram", 2);
        b.set_u32(a + ".ple.n_heads", 2);
        b.set_u32(a + ".ple.head_dim", 4);
        b.set_u32(a + ".engram.pad_token_id", 0);
        b.set_arr_u32(a + ".ple.head_vocab_sizes", {16, 16});
        b.set_arr_u32(a + ".ple.head_offsets", {0, 16});
        b.set_arr_u64(a + ".ple.layer_multipliers", {131, 977});
        std::vector<int32_t> tmap(n_vocab); for (int i = 0; i < n_vocab; ++i) { tmap[i] = i; }
        b.set_arr_i32(a + ".engram.token_map", tmap);
        b.add_f32("per_layer_token_embd.weight", {4, 32}, 0.1f);
    }
    set_moe_kv(b, a, 4, 2, 16, 1, 1, 4);
    b.add_f32("token_embd.weight", {n_embd, n_vocab});
    b.add_f32("output_norm.weight", {n_embd}, 1.0f, true);
    b.add_f32("output.weight", {n_embd, n_vocab});
    if (!is_v41) { b.add_hc_head(n_embd, hc); }
    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        b.add_hc_layer(p, n_embd, hc, true);
        if (is_v41 && il == 1) { b.add_engram(p, n_embd, hc, 2, 4, false); }
        b.add_f32(p + "attn_norm.weight", {n_embd}, 1.0f, true);
        b.add_f32(p + "attn_q_a.weight", {n_embd, q_lr});
        b.add_f32(p + "attn_q_a_norm.weight", {q_lr}, 1.0f, true);
        b.add_f32(p + "attn_q_b.weight", {q_lr, nh * hd});
        if (!(is_v41 && il == 1)) {
            b.add_f32(p + "attn_kv.weight", {n_embd, hd});
            b.add_f32(p + "attn_kv_a_norm.weight", {hd}, 1.0f, true);
        }
        b.add_f32_const(p + "attn_sinks.weight", {nh}, -1.0f);
        b.add_f32(p + "attn_output_a.weight", {hd, 4, 2});
        b.add_f32(p + "attn_output_b.weight", {8, n_embd});
        b.add_f32(p + "ffn_norm.weight", {n_embd}, 1.0f, true);
        if (il == 0) { b.add_dense_ffn(p, n_embd, n_ff); }
        else         { b.add_moe_ffn(p, n_embd, 4, 16, 16, true, 0, !is_v41, 2, n_vocab); }
    }
    auto path = tmp_dir().file(a + ".gguf"); b.write(path);
    run_c99_abi_lifecycle(eng, a, path, static_cast<int32_t>(n_vocab));
}

void test_minimax_m3(zwaan_engine_t * eng) {
    const int64_t n_embd = 16, n_ff = 32, nh = 2, hkv = 1, hd = 8, n_vocab = 32;
    GgufBuilder b;
    set_base_kv(b, "minimax-m3", 2, n_embd, n_ff, nh, hkv, hd, hd, n_vocab);
    b.set_u32("minimax-m3.rope.dimension_count", 4);
    b.set_u32("minimax-m3.attention.indexer.block_size", 2);
    b.set_u32("minimax-m3.attention.indexer.top_k", 1);
    b.set_u32("minimax-m3.attention.indexer.local_blocks", 1);
    set_moe_kv(b, "minimax-m3", 4, 2, 16, 1, 1, 2);
    b.add_f32("token_embd.weight", {n_embd, n_vocab});
    b.add_f32("output_norm.weight", {n_embd}, 1.0f, true);
    b.add_f32("output.weight", {n_embd, n_vocab});
    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "attn_norm.weight", {n_embd}, 1.0f, true);
        b.add_f32(p + "attn_q.weight", {n_embd, nh * hd});
        b.add_f32(p + "attn_k.weight", {n_embd, hkv * hd});
        b.add_f32(p + "attn_v.weight", {n_embd, hkv * hd});
        b.add_f32(p + "attn_output.weight", {nh * hd, n_embd});
        b.add_f32(p + "attn_q_norm.weight", {hd}, 1.0f, true);
        b.add_f32(p + "attn_k_norm.weight", {hd}, 1.0f, true);
        b.add_f32(p + "ffn_norm.weight", {n_embd}, 1.0f, true);
        if (il == 0) { b.add_dense_ffn(p, n_embd, n_ff); }
        else         { b.add_moe_ffn(p, n_embd, 4, 16, 16, true); }
    }
    auto path = tmp_dir().file("minimax-m3.gguf"); b.write(path);
    run_c99_abi_lifecycle(eng, "minimax-m3", path, static_cast<int32_t>(n_vocab), true, nullptr, {3, 7, 11, 5, 14, 9, 1, 6});
}

void test_negative_controls(zwaan_engine_t * eng) {
    // 1. graniteswitch adapter id length mismatch
    {
        GgufBuilder b;
        set_base_kv(b, "graniteswitch", 1, 16, 32, 2, 1, 8, 8);
        b.set_u32("graniteswitch.adapter_count", 2);
        b.set_u32("graniteswitch.adapter_lora_rank", 4);
        b.set_arr_i32("graniteswitch.adapter_token_ids_activate",   {28});
        b.set_arr_i32("graniteswitch.adapter_token_ids_substitute", {4, 5});
        b.add_f32("token_embd.weight", {16, 32}); b.add_f32("output_norm.weight", {16}, 1.0f, true);
        auto p = tmp_dir().file("neg_gs.gguf"); b.write(p);
        expect_reject(eng, "neg_graniteswitch_mismatch", p);
    }
    // 2. bailingmoe3 safe_gate with positive lower bound
    {
        GgufBuilder b;
        set_base_kv(b, "bailingmoe3", 1, 16, 32, 2, 1, 12, 8);
        b.set_u32("bailingmoe3.attention.kv_lora_rank", 8);
        b.set_u32("bailingmoe3.attention.key_length_mla", 12);
        b.set_u32("bailingmoe3.attention.value_length_mla", 8);
        b.set_u32("bailingmoe3.rope.dimension_count", 4);
        b.set_bool("bailingmoe3.kda.safe_gate", true);
        b.set_f32("bailingmoe3.kda.gate_lower_bound", 1.0f);
        b.add_f32("token_embd.weight", {16, 32}); b.add_f32("output_norm.weight", {16}, 1.0f, true);
        auto p = tmp_dir().file("neg_bm3.gguf"); b.write(p);
        expect_reject(eng, "neg_bailingmoe3_gate_lb", p);
    }
    // 3. deepseek4 invalid hc_mult = 9
    {
        GgufBuilder b;
        set_base_kv(b, "deepseek4", 1, 16, 32, 2, 1, 8, 8);
        b.set_u32("deepseek4.attention.key_length_mla", 8);
        b.set_u32("deepseek4.attention.value_length_mla", 8);
        b.set_u32("deepseek4.rope.dimension_count", 4);
        b.set_u32("deepseek4.hyper_connection.count", 9);
        b.add_f32("token_embd.weight", {16, 32}); b.add_f32("output_norm.weight", {16}, 1.0f, true);
        auto p = tmp_dir().file("neg_ds4.gguf"); b.write(p);
        expect_reject(eng, "neg_deepseek4_hc_mult", p);
    }
    // 4. deepseek32 missing indexer.attn_k.weight
    {
        GgufBuilder b;
        set_base_kv(b, "deepseek32", 1, 16, 32, 2, 1, 12, 8);
        b.set_u32("deepseek32.attention.q_lora_rank", 8);
        b.set_u32("deepseek32.attention.kv_lora_rank", 8);
        b.set_u32("deepseek32.attention.key_length_mla", 12);
        b.set_u32("deepseek32.attention.value_length_mla", 8);
        b.set_u32("deepseek32.rope.dimension_count", 4);
        b.set_u32("deepseek32.attention.indexer.head_count", 2);
        b.set_u32("deepseek32.attention.indexer.key_length", 8);
        b.set_u32("deepseek32.attention.indexer.top_k", 3);
        b.add_f32("token_embd.weight", {16, 32}); b.add_f32("output_norm.weight", {16}, 1.0f, true);
        b.add_f32("blk.0.attn_norm.weight", {16}, 1.0f, true);
        b.add_f32("blk.0.attn_q_a.weight", {16, 8}); b.add_f32("blk.0.attn_q_a_norm.weight", {8}, 1.0f, true);
        b.add_f32("blk.0.attn_q_b.weight", {8, 24});
        b.add_f32("blk.0.attn_kv_a_mqa.weight", {16, 12}); b.add_f32("blk.0.attn_kv_a_norm.weight", {8}, 1.0f, true);
        b.add_f32("blk.0.attn_k_b.weight", {8, 8, 2}); b.add_f32("blk.0.attn_v_b.weight", {8, 8, 2});
        b.add_f32("blk.0.attn_output.weight", {16, 16});
        auto p = tmp_dir().file("neg_ds32.gguf"); b.write(p);
        expect_reject(eng, "neg_deepseek32_missing_idx_k", p);
    }
    // 5. deepseek41 missing per_layer_token_embd.weight when engram layer declared
    {
        GgufBuilder b;
        set_base_kv(b, "deepseek41", 1, 16, 32, 2, 1, 8, 8);
        b.set_u32("deepseek41.attention.key_length_mla", 8);
        b.set_u32("deepseek41.attention.value_length_mla", 8);
        b.set_u32("deepseek41.rope.dimension_count", 4);
        b.set_u32("deepseek41.hyper_connection.count", 2);
        b.set_u32("deepseek41.ple.ngram_size", 2);
        b.set_u32("deepseek41.ple.n_heads", 2);
        b.set_u32("deepseek41.ple.head_dim", 4);
        b.set_u32("deepseek41.engram.pad_token_id", 0);
        b.set_arr_i32("deepseek41.engram.token_map", {0, 1, 2});
        b.add_f32("token_embd.weight", {16, 32}); b.add_f32("output_norm.weight", {16}, 1.0f, true);
        b.add_f32("blk.0.engram_kv.weight", {8, 48}, 0.05f);
        auto p = tmp_dir().file("neg_ds41_ple.gguf"); b.write(p);
        expect_reject(eng, "neg_deepseek41_missing_ple", p);
    }
    // 6. llama4 half-configured MoE (expert_count=0, expert_used_count=2)
    {
        GgufBuilder b;
        set_base_kv(b, "llama4", 1, 16, 32, 2, 1, 8, 8);
        b.set_u32("llama4.expert_count", 0);
        b.set_u32("llama4.expert_used_count", 2);
        b.set_u32("llama4.attention.sliding_window", 0);
        b.add_f32("token_embd.weight", {16, 32}); b.add_f32("output_norm.weight", {16}, 1.0f, true);
        b.add_f32("blk.0.attn_norm.weight", {16}, 1.0f, true);
        b.add_f32("blk.0.attn_q.weight", {16, 16}); b.add_f32("blk.0.attn_k.weight", {16, 8});
        b.add_f32("blk.0.attn_v.weight", {16, 8}); b.add_f32("blk.0.attn_output.weight", {16, 16});
        b.add_f32("blk.0.ffn_norm.weight", {16}, 1.0f, true);
        b.add_dense_ffn("blk.0.", 16, 32);
        auto p = tmp_dir().file("neg_llama4_half_moe.gguf"); b.write(p);
        expect_reject(eng, "neg_llama4_half_moe", p);
    }
    // 7. dense llama4 with unexpected router tensor
    {
        GgufBuilder b;
        set_base_kv(b, "llama4", 1, 16, 32, 2, 1, 8, 8);
        b.set_u32("llama4.expert_count", 0);
        b.set_u32("llama4.expert_used_count", 0);
        b.set_u32("llama4.attention.sliding_window", 0);
        b.add_f32("token_embd.weight", {16, 32}); b.add_f32("output_norm.weight", {16}, 1.0f, true);
        b.add_f32("blk.0.attn_norm.weight", {16}, 1.0f, true);
        b.add_f32("blk.0.attn_q.weight", {16, 16}); b.add_f32("blk.0.attn_k.weight", {16, 8});
        b.add_f32("blk.0.attn_v.weight", {16, 8}); b.add_f32("blk.0.attn_output.weight", {16, 16});
        b.add_f32("blk.0.ffn_norm.weight", {16}, 1.0f, true);
        b.add_f32("blk.0.ffn_gate_inp.weight", {16, 4});
        b.add_dense_ffn("blk.0.", 16, 32);
        auto p = tmp_dir().file("neg_llama4_dense_router.gguf"); b.write(p);
        expect_reject(eng, "neg_llama4_dense_router", p);
    }
}

} // namespace

int main() {
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || !eng) {
        std::fprintf(stderr, "zwaan_engine_create failed: %s\n", zwaan_last_error_message());
        return 1;
    }

    test_mistral4(eng);
    test_mobilellm(eng);
    test_llama4_dense_mobilellm(eng);
    test_gptj(eng);
    test_graniteswitch(eng);
    test_absorbed_mla_dsa(eng, "deepseek32",     false, false, false, false, false, false, false, false, false);
    test_deepseek4_family(eng, "deepseek4",      false);
    test_deepseek4_family(eng, "deepseek41",     true);
    test_absorbed_mla_dsa(eng, "glm-dsa",        false, false, false, false, false, false, false, false, false);
    test_absorbed_mla_dsa(eng, "glm5-next",      true,  false, false, false, true,  false, false, true,  false);
    test_absorbed_mla_dsa(eng, "bailingmoe3",    false, false, false, false, false, false, false, true,  true);
    test_minimax_m3(eng);
    test_absorbed_mla_dsa(eng, "mistral-large4", false, true,  true,  false, false, false, false, false, false);
    test_absorbed_mla_dsa(eng, "hy_v4",          false, false, false, true,  false, false, false, false, false);
    test_absorbed_mla_dsa(eng, "hy_v4_flash",    true,  false, false, true,  false, true,  true,  false, false);
    test_negative_controls(eng);

    zwaan_engine_free(eng);
    std::printf("[ZERO-ABI] archs=%d/16 pass=%d fail=%d\n", g_arch_ok, g_pass, g_fail);
    return (g_fail == 0 && g_arch_ok == 16) ? 0 : 1;
}
