// Zwaan Z10-Final Wave 2 Architecture, Kimi-K2 Pretokenizer & MXFP4 Empirical Parity Suite.
// Lightweight CPU synthetic correctness, KV lifecycle, Std vs FA parity, fail-closed checks.
// Zero libllama / zero heavy benchmarks.

#include "zwaan_arch_desc.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;
int g_arch_ok = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

bool all_finite(const float * p, size_t n) {
    if (n == 0) { return false; }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
    }
    return true;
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
        std::string t = (std::filesystem::temp_directory_path() / "zwaan_z10f_extra_XXXXXX").string();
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
    uint64_t s = 0x517cc1b727220a95ULL;
    float next(float scale = 0.12f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

struct GgufBuilder {
    gguf_context * gctx = nullptr;
    ggml_context * ctx  = nullptr;
    DetRng rng;

    GgufBuilder(size_t mem_bytes = 32ULL << 20) {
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
    void set_f32(const std::string & k, float v) { gguf_set_val_f32(gctx, k.c_str(), v); }
    void set_bool(const std::string & k, bool v) { gguf_set_val_bool(gctx, k.c_str(), v); }
    void set_arr_u32(const std::string & k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(gctx, k.c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void set_arr_f32(const std::string & k, const std::vector<float> & v) {
        gguf_set_arr_data(gctx, k.c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
    void set_arr_bool(const std::string & k, const std::vector<int8_t> & v) {
        gguf_set_arr_data(gctx, k.c_str(), GGUF_TYPE_BOOL, v.data(), v.size());
    }
    void add_vocab(int64_t n_vocab, const std::string & pre = "default", bool with_merges = true) {
        std::vector<std::string> strs;
        std::vector<const char *> ptrs;
        for (int64_t i = 0; i < n_vocab; ++i) { strs.push_back("t" + std::to_string(i)); }
        for (const auto & s : strs) { ptrs.push_back(s.c_str()); }
        gguf_set_arr_str(gctx, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
        set_str("tokenizer.ggml.model", "gpt2");
        set_str("tokenizer.ggml.pre", pre);
        if (with_merges) {
            const char * dm[] = {"t0 t1"};
            gguf_set_arr_str(gctx, "tokenizer.ggml.merges", dm, 1);
        }
        std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
        gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        std::vector<int32_t> tt(static_cast<size_t>(n_vocab), 1);
        gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        set_u32("tokenizer.ggml.bos_token_id", 1);
        set_u32("tokenizer.ggml.eos_token_id", 2);
    }
    void add_f32(const std::string & name, std::vector<int64_t> ne, float scale = 0.12f, bool is_norm = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            p[i] = is_norm ? (1.0f + rng.next(0.04f)) : rng.next(scale);
        }
        gguf_add_tensor(gctx, t);
    }
    void init_meta(const std::string & arch, uint32_t n_layer, uint32_t n_vocab, uint32_t n_embd,
                   uint32_t n_head, uint32_t n_kv, uint32_t hd, uint32_t n_ff, uint32_t n_ctx,
                   bool is_ln = false) {
        set_str("general.architecture", arch);
        set_str("general.name", "z10f_extra_" + arch);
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
        add_vocab(n_vocab);
    }
    bool write(const std::string & p) { return gguf_write_to_file(gctx, p.c_str(), false); }
};

void run_model_smoke(const std::string & tag, const std::string & path,
                     uint32_t n_vocab, int64_t pad_tail_start = -1, bool check_fa = true) {
    std::printf("[RUN] %s\n", tag.c_str()); std::fflush(stdout);
    std::unique_ptr<NativeWeightModel> wm;
    auto mr = NativeWeightModel::load(path, WeightMaterializeOptions{}, wm);
    check(mr.ok, tag + ": load failed: " + mr.error);
    if (!mr.ok) { return; }

    auto eval_mode = [&](AttentionDispatch disp, std::vector<float> & out_prefill, std::vector<float> & out_dec) -> bool {
        const bool fa = (disp == AttentionDispatch::FlashAttn);
        Qwen2ContextConfig cfg{};
        cfg.n_ctx = 64;
        cfg.n_ubatch = 32;
        cfg.n_threads = 2;
        cfg.n_threads_batch = 2;
        cfg.kv_offload = false;
        cfg.attn_dispatch = disp;
        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*wm, cfg, runner);
        if (!cr.ok()) {
            check(false, tag + (fa ? " FA" : " Std") + ": create failed: " + cr.error);
            return false;
        }
        const int32_t prompt[4] = {1, 5, 9, 13};
        auto er = runner->eval_tokens(prompt, 4, 0, true);
        if (!er.ok()) {
            check(false, tag + (fa ? " FA" : " Std") + ": prefill failed: " + er.error);
            return false;
        }
        const int32_t v = runner->vocab_size();
        const float * lg1 = runner->logits_data(-1);
        out_prefill.assign(lg1, lg1 + v);
        if (pad_tail_start > 0 && pad_tail_start < static_cast<int64_t>(n_vocab)) {
            check(all_finite(out_prefill.data(), static_cast<size_t>(pad_tail_start)), tag + ": active logits finite");
            bool pad_ok = true;
            for (int64_t i = pad_tail_start; i < static_cast<int64_t>(n_vocab); ++i) {
                if (!(out_prefill[static_cast<size_t>(i)] < -1e30f)) { pad_ok = false; break; }
            }
            check(pad_ok, tag + ": apertus padded tail logits == -FLT_MAX");
        } else {
            check(all_finite(out_prefill.data(), out_prefill.size()), tag + ": prefill logits finite");
        }
        const int32_t dtok = 7;
        er = runner->eval_tokens(&dtok, 1, 4, true);
        if (!er.ok()) {
            check(false, tag + (fa ? " FA" : " Std") + ": decode failed: " + er.error);
            return false;
        }
        const float * lg2 = runner->logits_data(-1);
        out_dec.assign(lg2, lg2 + v);
        const size_t check_n = (pad_tail_start > 0) ? static_cast<size_t>(pad_tail_start) : out_dec.size();
        check(all_finite(out_dec.data(), check_n), tag + ": decode logits finite");
        if (!fa) {
            er = runner->reset();
            check(er.ok(), tag + ": reset");
            er = runner->eval_tokens(prompt, 4, 0, true);
            check(er.ok() && max_abs_diff(out_prefill.data(), runner->logits_data(-1), check_n) < 1e-4f,
                  tag + ": reset replay deterministic");
            const int32_t bad_tok = static_cast<int32_t>(n_vocab + 5);
            auto br = runner->eval_tokens(&bad_tok, 1, 0, true);
            check(!br.ok(), tag + ": OOV token rejected");
        }
        return true;
    };

    std::vector<float> p_std, d_std, p_fa, d_fa;
    if (!eval_mode(AttentionDispatch::Standard, p_std, d_std)) { return; }
    if (check_fa && eval_mode(AttentionDispatch::FlashAttn, p_fa, d_fa)) {
        const size_t check_n = (pad_tail_start > 0) ? static_cast<size_t>(pad_tail_start) : p_std.size();
        check(max_abs_diff(p_std.data(), p_fa.data(), check_n) < 5e-3f &&
              max_abs_diff(d_std.data(), d_fa.data(), check_n) < 5e-3f,
              tag + ": Std vs FA parity");
    }
    g_arch_ok++;
}

void add_std_layers(GgufBuilder & b, const std::string & p, uint32_t n_embd, uint32_t n_head, uint32_t n_kv,
                    uint32_t hd, uint32_t n_ff, bool ln_b, bool wo_b, bool fused_qkv, bool fused_ffn_up,
                    bool non_gated, bool qk_norm, bool post_attn_norm, bool post_ffn_norm, bool no_ffn_norm,
                    bool attn_sinks = false, int attn_gate_kind = 0, bool is_moe = false, uint32_t n_exp = 0,
                    uint32_t n_ff_exp = 0, bool exp_probs_b = false, bool has_shexp = false,
                    uint32_t n_ff_shexp = 0, bool fused_shexp = false, bool has_chexps = false,
                    uint32_t n_ch_exp = 0, uint32_t n_ff_chexp = 0, bool ffn_b = false, bool qkv_b = false) {
    const uint32_t qd = n_head * hd;
    const uint32_t kvd = n_kv * hd;
    b.add_f32(p + "attn_norm.weight", {n_embd}, 0.1f, true);
    if (ln_b) { b.add_f32(p + "attn_norm.bias", {n_embd}, 0.02f); }
    if (fused_qkv) {
        b.add_f32(p + "attn_qkv.weight", {n_embd, qd + 2 * kvd});
        if (qkv_b) { b.add_f32(p + "attn_qkv.bias", {qd + 2 * kvd}, 0.02f); }
    } else {
        b.add_f32(p + "attn_q.weight", {n_embd, qd});
        b.add_f32(p + "attn_k.weight", {n_embd, kvd});
        b.add_f32(p + "attn_v.weight", {n_embd, kvd});
    }
    if (qk_norm) {
        b.add_f32(p + "attn_q_norm.weight", {hd}, 0.1f, true);
        b.add_f32(p + "attn_k_norm.weight", {hd}, 0.1f, true);
    }
    b.add_f32(p + "attn_output.weight", {qd, n_embd});
    if (wo_b) { b.add_f32(p + "attn_output.bias", {n_embd}, 0.02f); }
    if (attn_sinks) { b.add_f32(p + "attn_sinks.weight", {n_head}, 0.05f); }
    if (attn_gate_kind == 1) { b.add_f32(p + "attn_gate.weight", {n_embd, n_head}); }
    else if (attn_gate_kind == 2) { b.add_f32(p + "attn_gate.weight", {n_embd, qd}); }
    if (post_attn_norm) { b.add_f32(p + "post_attention_norm.weight", {n_embd}, 0.1f, true); }
    if (!no_ffn_norm) {
        b.add_f32(p + "ffn_norm.weight", {n_embd}, 0.1f, true);
        if (ln_b) { b.add_f32(p + "ffn_norm.bias", {n_embd}, 0.02f); }
    }
    if (is_moe) {
        b.add_f32(p + "ffn_gate_inp.weight", {n_embd, n_exp});
        if (exp_probs_b) { b.add_f32(p + "exp_probs_b.bias", {n_exp}, 0.02f); }
        b.add_f32(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_exp});
        b.add_f32(p + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_exp});
        b.add_f32(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_exp});
        if (has_shexp) {
            if (fused_shexp) {
                b.add_f32(p + "ffn_up_shexp.weight", {n_embd, n_ff_shexp * 2});
            } else {
                b.add_f32(p + "ffn_gate_shexp.weight", {n_embd, n_ff_shexp});
                b.add_f32(p + "ffn_up_shexp.weight", {n_embd, n_ff_shexp});
            }
            b.add_f32(p + "ffn_down_shexp.weight", {n_ff_shexp, n_embd});
        }
        if (has_chexps) {
            b.add_f32(p + "ffn_gate_chexps.weight", {n_embd, n_ff_chexp, n_ch_exp});
            b.add_f32(p + "ffn_up_chexps.weight", {n_embd, n_ff_chexp, n_ch_exp});
            b.add_f32(p + "ffn_down_chexps.weight", {n_ff_chexp, n_embd, n_ch_exp});
        }
    } else if (fused_ffn_up) {
        b.add_f32(p + "ffn_up.weight", {n_embd, n_ff * 2});
        b.add_f32(p + "ffn_down.weight", {n_ff, n_embd});
    } else if (non_gated) {
        b.add_f32(p + "ffn_up.weight", {n_embd, n_ff});
        if (ffn_b) { b.add_f32(p + "ffn_up.bias", {n_ff}, 0.02f); }
        b.add_f32(p + "ffn_down.weight", {n_ff, n_embd});
        if (ffn_b) { b.add_f32(p + "ffn_down.bias", {n_embd}, 0.02f); }
    } else {
        b.add_f32(p + "ffn_gate.weight", {n_embd, n_ff});
        b.add_f32(p + "ffn_up.weight", {n_embd, n_ff});
        b.add_f32(p + "ffn_down.weight", {n_ff, n_embd});
    }
    if (post_ffn_norm) { b.add_f32(p + "post_ffw_norm.weight", {n_embd}, 0.1f, true); }
}

void add_globals(GgufBuilder & b, uint32_t n_vocab, uint32_t n_embd, bool ln_b = false, uint32_t n_vocab_out = 0) {
    b.add_f32("token_embd.weight", {n_embd, n_vocab});
    b.add_f32("output_norm.weight", {n_embd}, 0.1f, true);
    if (ln_b) { b.add_f32("output_norm.bias", {n_embd}, 0.02f); }
    b.add_f32("output.weight", {n_embd, n_vocab_out > 0 ? n_vocab_out : n_vocab});
}

void test_kimi_k2_pretok() {
    // 1. Merge-free GGUF load succeeds for kimi-k2 (llama-vocab.cpp:2341-2350).
    GgufBuilder b;
    b.add_vocab(64, "kimi-k2", /*with_merges=*/false);
    const std::string p = tmp_dir().file("kimi_k2_nomerges.gguf");
    check(b.write(p), "kimi-k2: write merge-free GGUF");
    std::unique_ptr<NativeGgufModel> gm;
    check(NativeGgufModel::open(p, LoaderOptions{}, gm).ok(), "kimi-k2: open GGUF");
    std::unique_ptr<ZwaanTokenizer> tok;
    auto lr = ZwaanTokenizer::load(*gm, tok);
    check(lr.ok && tok != nullptr, "kimi-k2: load without merges: " + lr.error);

    // 2. Han-excluding pretokenizer rules (unicode.cpp:933-1101).
    std::vector<std::string> w;
    detail::pretokenize_family(detail::PreKind::KimiK2, "\xe4\xb8\xad\xe6\x96\x87Hello'RE 1234567!\r\n  x", false, w);
    check(w.size() >= 7, "kimi-k2: token count >= 7 (got " + std::to_string(w.size()) + ")");
    if (w.size() >= 7) {
        check(w[0] == "\xe4\xb8\xad\xe6\x96\x87", "kimi-k2: Han run separated");
        check(w[1] == "Hello'RE", "kimi-k2: Latin + case-insensitive contraction");
        check(w[2] == " ", "kimi-k2: space before number");
        check(w[3] == "123" && w[4] == "456" && w[5] == "7", "kimi-k2: left-to-right 3-digit split");
        check(w[6] == "!\r\n", "kimi-k2: punctuation + CRLF");
    }
    w.clear();
    detail::pretokenize_family(detail::PreKind::KimiK2, "don't   end", false, w);
    check(w.size() == 3 && w[0] == "don't" && w[1] == "  " && w[2] == " end", "kimi-k2: ws+(?!S) + leading-space word");
}

void test_mxfp4_mul_mat_id_cpu() {
    // Empirical CPU parity check of ggml_mul_mat_id(GGML_TYPE_MXFP4) vs dequantize_row_mxfp4 + F32 matmul.
    const int64_t K = 64, N = 32, E = 4, U = 2;
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
    check(tr && tr->from_float_ref && tr->to_float, "MXFP4: ggml type traits present");
    if (!tr || !tr->from_float_ref || !tr->to_float) { return; }

    DetRng rng;
    std::vector<float> w_f32(static_cast<size_t>(K * N * E));
    for (float & v : w_f32) { v = rng.next(0.5f); }
    std::vector<uint8_t> w_mx(static_cast<size_t>(N * E) * ggml_row_size(GGML_TYPE_MXFP4, K));
    tr->from_float_ref(w_f32.data(), w_mx.data(), K * N * E);
    std::vector<float> w_dq(static_cast<size_t>(K * N * E));
    tr->to_float(w_mx.data(), w_dq.data(), K * N * E);

    const char * be_dir = std::getenv("ZWAAN_BACKEND_DIR");
    if (be_dir && be_dir[0] != '\0') { ggml_backend_load_all_from_path(be_dir); }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check(cpu != nullptr, "MXFP4: CPU backend initialized");
    if (!cpu) { return; }

    for (int64_t n_tok : {int64_t(1), int64_t(8)}) {
        ggml_init_params gp{16ULL << 20, nullptr, true};
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, K, N, E);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, n_tok);
        ggml_tensor * y = ggml_mul_mat_id(ctx, a, x, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        check(buf != nullptr, "MXFP4: backend buffer allocated");
        if (!buf) { ggml_free(ctx); ggml_backend_free(cpu); return; }
        std::vector<float> xv(static_cast<size_t>(K * n_tok));
        for (float & v : xv) { v = rng.next(0.5f); }
        std::vector<int32_t> idv(static_cast<size_t>(U * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            idv[static_cast<size_t>(t * U + 0)] = static_cast<int32_t>(t % E);
            idv[static_cast<size_t>(t * U + 1)] = static_cast<int32_t>((t + 2) % E);
        }
        ggml_backend_tensor_set(a, w_mx.data(), 0, w_mx.size());
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        const ggml_status st = ggml_backend_graph_compute(cpu, gf);
        check(st == GGML_STATUS_SUCCESS, "MXFP4 mul_mat_id CPU compute n_tok=" + std::to_string(n_tok));

        std::vector<float> yv(static_cast<size_t>(N * U * n_tok));
        ggml_backend_tensor_get(y, yv.data(), 0, yv.size() * sizeof(float));
        float max_err = 0.0f, max_ref = 0.0f;
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t u = 0; u < U; ++u) {
                const int32_t e = idv[static_cast<size_t>(t * U + u)];
                for (int64_t r = 0; r < N; ++r) {
                    float acc = 0.0f;
                    const float * wr = &w_dq[static_cast<size_t>((e * N + r) * K)];
                    const float * xr = &xv[static_cast<size_t>(t * K)];
                    for (int64_t k = 0; k < K; ++k) { acc += wr[k] * xr[k]; }
                    const float got = yv[static_cast<size_t>((t * U + u) * N + r)];
                    max_err = std::max(max_err, std::fabs(got - acc));
                    max_ref = std::max(max_ref, std::fabs(acc));
                }
            }
        }
        const float rel = max_ref > 0.0f ? (max_err / max_ref) : max_err;
        std::printf("[MXFP4-EMPIRICAL] n_tok=%lld max_abs_err=%.6e rel_err=%.6e (max_ref=%.4f)\n",
                    static_cast<long long>(n_tok), max_err, rel, max_ref);
        check(std::isfinite(max_err) && rel < 2e-2f, "MXFP4 mul_mat_id parity n_tok=" + std::to_string(n_tok));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(cpu);
}

void test_openelm_270m_hetero_heads() {
    // Mirrors real apple/OpenELM-270M-Instruct per-layer heads (12 % 5 != 0 caught old scalar arch.n_head probe!).
    const std::vector<uint32_t> nh_arr  = {12, 12, 12, 12, 12, 16, 16, 16, 16, 16, 16, 16, 20, 20, 20, 20};
    const std::vector<uint32_t> hkv_arr = {3,  3,  3,  3,  3,  4,  4,  4,  4,  4,  4,  4,  5,  5,  5,  5};
    const std::vector<uint32_t> ff_arr  = {64, 64, 64, 64, 80, 80, 80, 80, 96, 96, 96, 96, 112, 112, 112, 112};
    constexpr uint32_t n_layers = 16, n_embd = 64, hd = 64, n_vocab = 64, n_ctx = 64;

    GgufBuilder b(64ULL << 20);
    b.set_str("general.architecture", "openelm");
    b.set_str("general.name", "z10f_openelm270m_reg");
    b.set_u32("openelm.block_count", n_layers);
    b.set_u32("openelm.embedding_length", n_embd);
    b.set_u32("openelm.attention.key_length", hd);
    b.set_u32("openelm.attention.value_length", hd);
    b.set_u32("openelm.context_length", n_ctx);
    b.set_f32("openelm.attention.layer_norm_rms_epsilon", 1e-5f);
    b.set_arr_u32("openelm.attention.head_count", nh_arr);
    b.set_arr_u32("openelm.attention.head_count_kv", hkv_arr);
    b.set_arr_u32("openelm.feed_forward_length", ff_arr);
    b.add_vocab(n_vocab);
    b.add_f32("token_embd.weight", {n_embd, n_vocab});
    b.add_f32("output_norm.weight", {n_embd}, 0.1f, true);
    for (uint32_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t nh = nh_arr[il], hkv = hkv_arr[il], nff = ff_arr[il];
        b.add_f32(p + "attn_norm.weight", {n_embd}, 0.1f, true);
        b.add_f32(p + "attn_qkv.weight", {n_embd, (nh + 2 * hkv) * hd}, 0.04f);
        b.add_f32(p + "attn_q_norm.weight", {hd}, 0.1f, true);
        b.add_f32(p + "attn_k_norm.weight", {hd}, 0.1f, true);
        b.add_f32(p + "attn_output.weight", {nh * hd, n_embd}, 0.04f);
        b.add_f32(p + "ffn_norm.weight", {n_embd}, 0.1f, true);
        b.add_f32(p + "ffn_gate.weight", {n_embd, nff}, 0.05f);
        b.add_f32(p + "ffn_up.weight", {n_embd, nff}, 0.05f);
        b.add_f32(p + "ffn_down.weight", {nff, n_embd}, 0.05f);
    }
    const std::string path = tmp_dir().file("openelm_270m_reg.gguf");
    check(b.write(path), "openelm_270m_reg: write GGUF");
    std::unique_ptr<NativeWeightModel> wm;
    auto mr = NativeWeightModel::load(path, WeightMaterializeOptions{}, wm);
    check(mr.ok, "openelm_270m_reg: load failed: " + mr.error);
    if (mr.ok) {
        auto run_case = [&](const char * label, AttentionDispatch disp, bool paged,
                            std::vector<float> & out_p, std::vector<float> & out_d) -> bool {
            Qwen2ContextConfig cfg{};
            cfg.n_ctx = 64; cfg.n_ubatch = 32; cfg.n_threads = 2; cfg.n_threads_batch = 2;
            cfg.kv_offload = false; cfg.attn_dispatch = disp; cfg.paged_kv = paged;
            if (paged) { cfg.paged_block_size = 16; cfg.paged_host_blocks = 4; }
            std::unique_ptr<Qwen2Runner> runner;
            auto cr = Qwen2Runner::create(*wm, cfg, runner);
            if (!cr.ok()) { check(false, std::string("openelm_270m_reg ") + label + " create: " + cr.error); return false; }
            const int32_t prompt[4] = {1, 5, 9, 13};
            auto er = runner->eval_tokens(prompt, 4, 0, true);
            if (!er.ok()) { check(false, std::string("openelm_270m_reg ") + label + " prefill: " + er.error); return false; }
            const int32_t v = runner->vocab_size();
            out_p.assign(runner->logits_data(-1), runner->logits_data(-1) + v);
            const int32_t dt = 7;
            er = runner->eval_tokens(&dt, 1, 4, true);
            if (!er.ok()) { check(false, std::string("openelm_270m_reg ") + label + " decode: " + er.error); return false; }
            out_d.assign(runner->logits_data(-1), runner->logits_data(-1) + v);
            check(all_finite(out_p.data(), out_p.size()) && all_finite(out_d.data(), out_d.size()),
                  std::string("openelm_270m_reg ") + label + ": finite logits");
            return true;
        };
        std::vector<float> ps, ds, pf, df, pp, dp;
        if (run_case("Std", AttentionDispatch::Standard, false, ps, ds) &&
            run_case("FA", AttentionDispatch::FlashAttn, false, pf, df)) {
            check(max_abs_diff(ps.data(), pf.data(), ps.size()) < 5e-3f &&
                  max_abs_diff(ds.data(), df.data(), ds.size()) < 5e-3f,
                  "openelm_270m_reg: Std vs FA parity");
        }
        if (run_case("PagedFA", AttentionDispatch::FlashAttn, true, pp, dp) && !ps.empty()) {
            check(max_abs_diff(ps.data(), pp.data(), ps.size()) < 5e-3f &&
                  max_abs_diff(ds.data(), dp.data(), ds.size()) < 5e-3f,
                  "openelm_270m_reg: Std vs PagedFA parity");
        }
    }

    // Fail-closed: mismatched openelm head_count_kv array length must reject.
    GgufBuilder bad;
    bad.set_str("general.architecture", "openelm");
    bad.set_u32("openelm.block_count", 16);
    bad.set_u32("openelm.embedding_length", 64);
    bad.set_u32("openelm.attention.key_length", 64);
    bad.set_u32("openelm.attention.value_length", 64);
    bad.set_u32("openelm.context_length", 64);
    bad.set_f32("openelm.attention.layer_norm_rms_epsilon", 1e-5f);
    bad.set_arr_u32("openelm.attention.head_count", nh_arr);
    bad.set_arr_u32("openelm.attention.head_count_kv", {3u, 4u});
    bad.set_arr_u32("openelm.feed_forward_length", ff_arr);
    bad.add_vocab(64);
    const std::string bad_p = tmp_dir().file("neg_openelm_hkv_len.gguf");
    if (bad.write(bad_p)) {
        std::unique_ptr<NativeGgufModel> gm;
        check(NativeGgufModel::open(bad_p, LoaderOptions{}, gm).ok(), "neg_openelm_hkv_len: open");
        ModelArchDesc d;
        check(!extract_and_validate_arch(*gm, d).ok, "neg_openelm_hkv_len: rejected");
    }
}

void test_gpt2_reference_parity() {
    // Independent F32 reference matching llama.cpp gpt2.cpp (pos_embd, LayerNorm, fused wqkv_b, GELU, output_b).
    constexpr uint32_t L = 2, E = 128, H = 2, HD = 64, FF = 128, V = 32, C = 32;
    constexpr float eps = 1e-5f;
    GgufBuilder b(16ULL << 20);
    b.init_meta("gpt2", L, V, E, H, H, HD, FF, C, /*is_ln=*/true);
    b.add_f32("token_embd.weight", {E, V});
    b.add_f32("position_embd.weight", {E, C});
    b.add_f32("output_norm.weight", {E}, 0.1f, true);
    b.add_f32("output_norm.bias", {E}, 0.02f);
    b.add_f32("output.weight", {E, V});
    b.add_f32("output.bias", {V}, 0.02f);
    for (uint32_t il = 0; il < L; ++il) {
        add_std_layers(b, "blk." + std::to_string(il) + ".", E, H, H, HD, FF,
                       true, true, true, false, true, false, false, false, false,
                       false, 0, false, 0, 0, false, false, 0, false, false, 0, 0, true, true);
    }
    const std::string path = tmp_dir().file("gpt2_ref_parity.gguf");
    check(b.write(path), "gpt2_ref: write GGUF");
    auto td = [&](const std::string & n) -> const float * {
        ggml_tensor * t = ggml_get_tensor(b.ctx, n.c_str());
        return t ? static_cast<const float *>(t->data) : nullptr;
    };
    auto matvec = [](const float * w, const float * bias, const float * x, int in_d, int out_d, float * y) {
        for (int o = 0; o < out_d; ++o) {
            double s = bias ? bias[o] : 0.0;
            const float * wr = w + static_cast<size_t>(o) * in_d;
            for (int i = 0; i < in_d; ++i) { s += static_cast<double>(wr[i]) * x[i]; }
            y[o] = static_cast<float>(s);
        }
    };
    auto layernorm = [&](const float * x, const float * w, const float * bias, float * y) {
        double mean = 0.0;
        for (uint32_t i = 0; i < E; ++i) { mean += x[i]; }
        mean /= E;
        double var = 0.0;
        for (uint32_t i = 0; i < E; ++i) { double d = x[i] - mean; var += d * d; }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / E) + eps);
        for (uint32_t i = 0; i < E; ++i) {
            y[i] = (x[i] - static_cast<float>(mean)) * inv * w[i] + bias[i];
        }
    };
    const int32_t seq[5] = {2, 5, 9, 13, 7};
    constexpr uint32_t T = 5;
    auto run_ref = [&](bool fp16_gelu, std::vector<float> & out_p, std::vector<float> & out_d) {
        std::vector<float> h(T * E), tmp(std::max(E * 3, FF)), attn_o(E), ff_h(FF), ff_o(E);
        const float * te = td("token_embd.weight"), * pe = td("position_embd.weight");
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t i = 0; i < E; ++i) {
                h[t * E + i] = te[static_cast<size_t>(seq[t]) * E + i] + pe[t * E + i];
            }
        }
        std::vector<float> q(T * E), k(T * E), v(T * E), qkv(3 * E);
        for (uint32_t il = 0; il < L; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            for (uint32_t t = 0; t < T; ++t) {
                layernorm(&h[t * E], td(p + "attn_norm.weight"), td(p + "attn_norm.bias"), tmp.data());
                matvec(td(p + "attn_qkv.weight"), td(p + "attn_qkv.bias"), tmp.data(), E, 3 * E, qkv.data());
                std::copy_n(qkv.data(), E, &q[t * E]);
                std::copy_n(qkv.data() + E, E, &k[t * E]);
                std::copy_n(qkv.data() + 2 * E, E, &v[t * E]);
            }
            const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> ctx_v(E, 0.0f);
                for (uint32_t hh = 0; hh < H; ++hh) {
                    std::vector<float> sc(t + 1, 0.0f);
                    float mx = -1e30f;
                    for (uint32_t j = 0; j <= t; ++j) {
                        double dot = 0.0;
                        for (uint32_t d = 0; d < HD; ++d) { dot += q[t * E + hh * HD + d] * k[j * E + hh * HD + d]; }
                        sc[j] = static_cast<float>(dot) * scale;
                        mx = std::max(mx, sc[j]);
                    }
                    double sum = 0.0;
                    for (uint32_t j = 0; j <= t; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                    for (uint32_t j = 0; j <= t; ++j) {
                        const float w = static_cast<float>(sc[j] / sum);
                        for (uint32_t d = 0; d < HD; ++d) { ctx_v[hh * HD + d] += w * v[j * E + hh * HD + d]; }
                    }
                }
                matvec(td(p + "attn_output.weight"), td(p + "attn_output.bias"), ctx_v.data(), E, E, attn_o.data());
                for (uint32_t i = 0; i < E; ++i) { h[t * E + i] += attn_o[i]; }
                layernorm(&h[t * E], td(p + "ffn_norm.weight"), td(p + "ffn_norm.bias"), tmp.data());
                matvec(td(p + "ffn_up.weight"), td(p + "ffn_up.bias"), tmp.data(), E, FF, ff_h.data());
                for (uint32_t i = 0; i < FF; ++i) {
                    float x = ff_h[i];
                    if (fp16_gelu) {
                        if (x <= -10.0f) { ff_h[i] = 0.0f; continue; }
                        if (x >= 10.0f) { continue; }
                        x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
                    }
                    float g = 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
                    ff_h[i] = fp16_gelu ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(g)) : g;
                }
                matvec(td(p + "ffn_down.weight"), td(p + "ffn_down.bias"), ff_h.data(), FF, E, ff_o.data());
                for (uint32_t i = 0; i < E; ++i) { h[t * E + i] += ff_o[i]; }
            }
        }
        out_p.resize(V); out_d.resize(V);
        layernorm(&h[3 * E], td("output_norm.weight"), td("output_norm.bias"), tmp.data());
        matvec(td("output.weight"), td("output.bias"), tmp.data(), E, V, out_p.data());
        layernorm(&h[4 * E], td("output_norm.weight"), td("output_norm.bias"), tmp.data());
        matvec(td("output.weight"), td("output.bias"), tmp.data(), E, V, out_d.data());
    };
    std::vector<float> ref_p, ref_d, lut_p, lut_d;
    run_ref(false, ref_p, ref_d);
    run_ref(true, lut_p, lut_d);

    std::unique_ptr<NativeWeightModel> wm;
    auto mr = NativeWeightModel::load(path, WeightMaterializeOptions{}, wm);
    check(mr.ok, "gpt2_ref: load failed: " + mr.error);
    if (!mr.ok) { return; }
    std::vector<float> p_f32kv, d_f32kv, p_std, d_std, p_fa, d_fa;
    auto eval_gpt2 = [&](AttentionDispatch disp, ggml_type kt, std::vector<float> & pv, std::vector<float> & dv) {
        Qwen2ContextConfig cfg{};
        cfg.n_ctx = 32; cfg.n_ubatch = 16; cfg.n_threads = 2; cfg.n_threads_batch = 2;
        cfg.kv_offload = false; cfg.attn_dispatch = disp;
        cfg.kv_type_k = kt; cfg.kv_type_v = kt;
        std::unique_ptr<Qwen2Runner> runner;
        check(Qwen2Runner::create(*wm, cfg, runner).ok(), "gpt2_ref: create");
        check(runner->eval_tokens(seq, 4, 0, true).ok(), "gpt2_ref: prefill");
        pv.assign(runner->logits_data(-1), runner->logits_data(-1) + V);
        check(runner->eval_tokens(&seq[4], 1, 4, true).ok(), "gpt2_ref: decode");
        dv.assign(runner->logits_data(-1), runner->logits_data(-1) + V);
    };
    eval_gpt2(AttentionDispatch::Standard, GGML_TYPE_F32, p_f32kv, d_f32kv);
    eval_gpt2(AttentionDispatch::Standard, GGML_TYPE_F16, p_std, d_std);
    eval_gpt2(AttentionDispatch::FlashAttn, GGML_TYPE_F16, p_fa, d_fa);
    const float err_f32_p = max_abs_diff(ref_p.data(), p_f32kv.data(), V);
    const float err_f32_d = max_abs_diff(ref_d.data(), d_f32kv.data(), V);
    const float err_f32_lut_p = max_abs_diff(lut_p.data(), p_f32kv.data(), V);
    const float err_f32_lut_d = max_abs_diff(lut_d.data(), d_f32kv.data(), V);
    const float err_p = max_abs_diff(ref_p.data(), p_std.data(), V);
    const float err_d = max_abs_diff(ref_d.data(), d_std.data(), V);
    const float err_fa_p = max_abs_diff(p_std.data(), p_fa.data(), V);
    const float err_fa_d = max_abs_diff(d_std.data(), d_fa.data(), V);
    std::printf("[GPT2-REF] f32kv_vs_f32gelu=(%.3e, %.3e) f32kv_vs_lut=(%.3e, %.3e) f16kv_vs_f32gelu=(%.3e, %.3e) fa_vs_std=(%.3e, %.3e)\n",
                err_f32_p, err_f32_d, err_f32_lut_p, err_f32_lut_d, err_p, err_d, err_fa_p, err_fa_d);
    check(err_f32_lut_p < 1e-4f && err_f32_lut_d < 1e-4f, "gpt2_ref: F32-KV Standard matches GGML CPU FP16-LUT GELU reference");
    check(err_p < 2e-3f && err_d < 2e-3f, "gpt2_ref: F16-KV Standard within FP16-KV + LUT rounding of analytic F32 reference");
    check(err_fa_p < 5e-3f && err_fa_d < 5e-3f, "gpt2_ref: FlashAttn matches Standard");
}

void test_negative_controls() {
    auto expect_fail = [&](const std::string & tag, const std::string & path) {
        std::unique_ptr<NativeGgufModel> m;
        auto mr = NativeGgufModel::open(path, LoaderOptions{}, m);
        if (!mr.ok()) { check(false, tag + ": open failed"); return; }
        ModelArchDesc d;
        auto ar = extract_and_validate_arch(*m, d);
        check(!ar.ok, tag + ": should fail closed (got ok=" + std::string(ar.ok ? "true" : "false") + ")");
    };
    for (const char * arch : {"gptj", "graniteswitch", "hy_v4", "hy_v4_flash",
                              "deepseek32", "glm-dsa", "gemma3n", "bailingmoe3",
                              "kimi-k3", "mistral-large4"}) {
        GgufBuilder b;
        b.init_meta(arch, 2, 64, 64, 4, 2, 16, 64, 64);
        const std::string p = tmp_dir().file(std::string("neg_") + arch + ".gguf");
        if (b.write(p)) { expect_fail(std::string("neg_") + arch, p); }
    }
    // Missing xielu params in apertus
    {
        GgufBuilder b;
        b.init_meta("apertus", 1, 64, 64, 4, 2, 16, 64, 64);
        const std::string p = tmp_dir().file("neg_apertus_noxielu.gguf");
        if (b.write(p)) { expect_fail("neg_apertus_noxielu", p); }
    }
    // Invalid num_loops=0 in nanbeige
    {
        GgufBuilder b;
        b.init_meta("nanbeige", 1, 64, 64, 4, 2, 16, 64, 64);
        b.set_u32("nanbeige.num_loops", 0);
        const std::string p = tmp_dir().file("neg_nanbeige_loops0.gguf");
        if (b.write(p)) { expect_fail("neg_nanbeige_loops0", p); }
    }
    // Missing interleave_moe_layer_step in ernie4_5-moe
    {
        GgufBuilder b;
        b.init_meta("ernie4_5-moe", 2, 64, 64, 4, 2, 16, 64, 64);
        b.set_u32("ernie4_5-moe.expert_count", 4);
        b.set_u32("ernie4_5-moe.expert_used_count", 2);
        b.set_u32("ernie4_5-moe.expert_feed_forward_length", 32);
        const std::string p = tmp_dir().file("neg_ernie_nostep.gguf");
        if (b.write(p)) { expect_fail("neg_ernie_nostep", p); }
    }
    // Non-dividing experts_per_group in grovemoe
    {
        GgufBuilder b;
        b.init_meta("grovemoe", 1, 64, 64, 4, 2, 16, 64, 64);
        b.set_u32("grovemoe.expert_count", 6);
        b.set_u32("grovemoe.expert_used_count", 2);
        b.set_u32("grovemoe.expert_feed_forward_length", 32);
        b.set_u32("grovemoe.experts_per_group", 4);
        const std::string p = tmp_dir().file("neg_grovemoe_div.gguf");
        if (b.write(p)) { expect_fail("neg_grovemoe_div", p); }
    }
}

} // namespace

int main() {
    // 1. Standard dense families
    { GgufBuilder b; b.init_meta("ernie4_5", 2, 64, 64, 4, 2, 16, 64, 64); add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false);
      const auto p = tmp_dir().file("ernie4_5.gguf"); check(b.write(p), "write ernie4_5"); run_model_smoke("ernie4_5", p, 64); }

    { GgufBuilder b; b.init_meta("ernie4_5-moe", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("ernie4_5-moe.expert_count", 4); b.set_u32("ernie4_5-moe.expert_used_count", 2);
      b.set_u32("ernie4_5-moe.expert_feed_forward_length", 32); b.set_u32("ernie4_5-moe.expert_shared_feed_forward_length", 32);
      b.set_u32("ernie4_5-moe.interleave_moe_layer_step", 1); b.set_u32("ernie4_5-moe.leading_dense_block_count", 1);
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false, false, 0, true, 4, 32, true, true, 32);
      const auto p = tmp_dir().file("ernie4_5_moe.gguf"); check(b.write(p), "write ernie4_5-moe"); run_model_smoke("ernie4_5-moe", p, 64); }

    { GgufBuilder b; b.init_meta("seed_oss", 2, 64, 64, 4, 2, 16, 64, 64); add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, false, false, false, false, false, true, false, true);
      const auto p = tmp_dir().file("seed_oss.gguf"); check(b.write(p), "write seed_oss"); run_model_smoke("seed_oss", p, 64); }

    { GgufBuilder b; b.init_meta("jais2", 2, 64, 64, 4, 2, 16, 64, 64, true); add_globals(b, 64, 64, true);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, true, true, false, false, true, false, false, false, false, false, 0, false, 0, 0, false, false, 0, false, false, 0, 0, true);
      const auto p = tmp_dir().file("jais2.gguf"); check(b.write(p), "write jais2"); run_model_smoke("jais2", p, 64); }

    { GgufBuilder b; b.init_meta("arcee", 2, 64, 64, 4, 2, 16, 64, 64); add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, false, false, false, true, false, false, false, false);
      const auto p = tmp_dir().file("arcee.gguf"); check(b.write(p), "write arcee"); run_model_smoke("arcee", p, 64); }

    { GgufBuilder b; b.init_meta("minicpm", 2, 64, 64, 4, 2, 16, 64, 64); add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false);
      const auto p = tmp_dir().file("minicpm.gguf"); check(b.write(p), "write minicpm"); run_model_smoke("minicpm", p, 64); }

    { // minicpm3 non-absorbed MLA
      GgufBuilder b; b.init_meta("minicpm3", 2, 64, 64, 4, 4, 16, 64, 64);
      b.set_u32("minicpm3.attention.q_lora_rank", 16); b.set_u32("minicpm3.attention.kv_lora_rank", 16);
      b.set_u32("minicpm3.rope.dimension_count", 8);
      add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) {
          const std::string p = "blk." + std::to_string(i) + ".";
          b.add_f32(p + "attn_norm.weight", {64}, 0.1f, true);
          b.add_f32(p + "attn_q_a.weight", {64, 16}); b.add_f32(p + "attn_q_a_norm.weight", {16}, 0.1f, true);
          b.add_f32(p + "attn_q_b.weight", {16, 64});
          b.add_f32(p + "attn_kv_a_mqa.weight", {64, 24}); b.add_f32(p + "attn_kv_a_norm.weight", {16}, 0.1f, true);
          b.add_f32(p + "attn_kv_b.weight", {16, 4 * (8 + 16)});
          b.add_f32(p + "attn_output.weight", {64, 64});
          b.add_f32(p + "ffn_norm.weight", {64}, 0.1f, true);
          b.add_f32(p + "ffn_gate.weight", {64, 64}); b.add_f32(p + "ffn_up.weight", {64, 64}); b.add_f32(p + "ffn_down.weight", {64, 64});
      }
      const auto p = tmp_dir().file("minicpm3.gguf"); check(b.write(p), "write minicpm3"); run_model_smoke("minicpm3", p, 64); }

    { // granite_swa dense + MoE (fused ffn_up_shexp)
      GgufBuilder b; b.init_meta("granite_swa", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_f32("granite_swa.logit_scale", 2.0f); b.set_u32("granite_swa.attention.sliding_window", 4);
      b.set_arr_bool("granite_swa.attention.sliding_window_pattern", {1, 0});
      b.set_arr_bool("granite_swa.attention.rope_pattern", {1, 0});
      b.set_u32("granite_swa.expert_count", 4); b.set_u32("granite_swa.expert_used_count", 2);
      b.set_u32("granite_swa.expert_shared_feed_forward_length", 32);
      add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false, true, 0, true, 4, 64, false, true, 32, true);
      const auto p = tmp_dir().file("granite_swa_moe.gguf"); check(b.write(p), "write granite_swa_moe"); run_model_smoke("granite_swa_moe", p, 64); }

    { // cohere2moe
      GgufBuilder b; b.init_meta("cohere2moe", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_f32("cohere2moe.logit_scale", 0.5f); b.set_u32("cohere2moe.attention.sliding_window", 4);
      b.set_u32("cohere2moe.leading_dense_block_count", 1);
      b.set_u32("cohere2moe.expert_count", 4); b.set_u32("cohere2moe.expert_used_count", 2);
      b.set_u32("cohere2moe.expert_feed_forward_length", 32); b.set_u32("cohere2moe.expert_shared_feed_forward_length", 32);
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, true);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, true, false, 0, true, 4, 32, false, true, 32);
      const auto p = tmp_dir().file("cohere2moe.gguf"); check(b.write(p), "write cohere2moe"); run_model_smoke("cohere2moe", p, 64); }

    { // exaone-moe
      GgufBuilder b; b.init_meta("exaone-moe", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("exaone-moe.attention.sliding_window", 4); b.set_u32("exaone-moe.leading_dense_block_count", 1);
      b.set_u32("exaone-moe.expert_count", 4); b.set_u32("exaone-moe.expert_used_count", 2);
      b.set_u32("exaone-moe.expert_feed_forward_length", 32); b.set_u32("exaone-moe.expert_shared_feed_forward_length", 32);
      b.set_u32("exaone-moe.expert_gating_func", 2);
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false, false, 0, true, 4, 32, true, true, 32);
      const auto p = tmp_dir().file("exaone_moe.gguf"); check(b.write(p), "write exaone-moe"); run_model_smoke("exaone-moe", p, 64); }

    { // smallthinker (ReGlu + router from inpL + SWA)
      GgufBuilder b; b.init_meta("smallthinker", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("smallthinker.attention.sliding_window", 4096);
      b.set_u32("smallthinker.expert_count", 4); b.set_u32("smallthinker.expert_used_count", 2);
      b.set_u32("smallthinker.expert_feed_forward_length", 32);
      add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false, false, 0, true, 4, 32);
      const auto p = tmp_dir().file("smallthinker.gguf"); check(b.write(p), "write smallthinker"); run_model_smoke("smallthinker", p, 64); }

    { // dots1
      GgufBuilder b; b.init_meta("dots1", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("dots1.leading_dense_block_count", 1); b.set_u32("dots1.expert_count", 4);
      b.set_u32("dots1.expert_used_count", 2); b.set_u32("dots1.expert_feed_forward_length", 32);
      b.set_u32("dots1.expert_shared_count", 1);
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false, false, 0, true, 4, 32, false, true, 32);
      const auto p = tmp_dir().file("dots1.gguf"); check(b.write(p), "write dots1"); run_model_smoke("dots1", p, 64); }

    { // mimo2
      GgufBuilder b; b.init_meta("mimo2", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_arr_u32("mimo2.attention.head_count", {4, 4}); b.set_arr_u32("mimo2.attention.head_count_kv", {2, 2});
      b.set_u32("mimo2.attention.sliding_window", 4); b.set_arr_bool("mimo2.attention.sliding_window_pattern", {1, 0});
      b.set_f32("mimo2.attention.value_scale", 0.5f);
      b.set_u32("mimo2.expert_count", 4); b.set_u32("mimo2.expert_used_count", 2);
      b.set_u32("mimo2.expert_feed_forward_length", 32);
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false, true);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false, true, 0, true, 4, 32, true);
      const auto p = tmp_dir().file("mimo2.gguf"); check(b.write(p), "write mimo2"); run_model_smoke("mimo2", p, 64); }

    { // plamo3 (fused qkv + fused ffn_up + sandwich + SWA)
      GgufBuilder b; b.init_meta("plamo3", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("plamo3.attention.sliding_window", 4);
      add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, false, true, true, false, true, true, true, false);
      const auto p = tmp_dir().file("plamo3.gguf"); check(b.write(p), "write plamo3"); run_model_smoke("plamo3", p, 64); }

    { // qwen v1 (fused qkv + bias, n_ff/2)
      GgufBuilder b; b.init_meta("qwen", 2, 64, 64, 4, 4, 16, 128, 64);
      add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 4, 16, 64, false, false, true, false, false, false, false, false, false, false, 0, false, 0, 0, false, false, 0, false, false, 0, 0, false, true);
      const auto p = tmp_dir().file("qwen1.gguf"); check(b.write(p), "write qwen1"); run_model_smoke("qwen", p, 64); }

    { // apertus (xIELU + vocab_size_output padding)
      GgufBuilder b; b.init_meta("apertus", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_arr_f32("apertus.xielu.alpha_n", {0.8f, 0.7f}); b.set_arr_f32("apertus.xielu.alpha_p", {0.8f, 0.9f});
      b.set_f32("apertus.xielu.beta", 0.5f); b.set_f32("apertus.xielu.eps", -1e-6f);
      b.set_u32("apertus.vocab_size_output", 48);
      add_globals(b, 64, 64, false, 48);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, false, false, false, true, true, false, false, false);
      const auto p = tmp_dir().file("apertus.gguf"); check(b.write(p), "write apertus"); run_model_smoke("apertus", p, 64, 48); }

    { // maincoder (post-RoPE Q/K RMSNorm)
      GgufBuilder b; b.init_meta("maincoder", 2, 64, 64, 4, 2, 16, 64, 64); add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false);
      const auto p = tmp_dir().file("maincoder.gguf"); check(b.write(p), "write maincoder"); run_model_smoke("maincoder", p, 64); }

    { // hy_v3
      GgufBuilder b; b.init_meta("hy_v3", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("hy_v3.expert_count", 4); b.set_u32("hy_v3.expert_used_count", 2);
      b.set_u32("hy_v3.expert_feed_forward_length", 32); b.set_u32("hy_v3.expert_shared_feed_forward_length", 32);
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false, false, 0, true, 4, 32, true, true, 32);
      const auto p = tmp_dir().file("hy_v3.gguf"); check(b.write(p), "write hy_v3"); run_model_smoke("hy_v3", p, 64); }

    { // pangu-embedded (mandatory wo_b, ignore rope_freqs)
      GgufBuilder b; b.init_meta("pangu-embedded", 2, 64, 64, 4, 2, 16, 64, 64); add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, true, false, false, false, false, false, false, false);
      const auto p = tmp_dir().file("pangu_embedded.gguf"); check(b.write(p), "write pangu-embedded"); run_model_smoke("pangu-embedded", p, 64); }

    { // deci (mixed: std attn+ffn, linear attn, attn-free, ffn-free)
      GgufBuilder b; b.init_meta("deci", 4, 64, 64, 4, 2, 16, 64, 64);
      b.set_arr_u32("deci.attention.head_count", {4, 4, 0, 4});
      b.set_arr_u32("deci.attention.head_count_kv", {2, 0, 0, 2});
      b.set_arr_u32("deci.feed_forward_length", {64, 64, 64, 0});
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false);
      // blk.1: linear attn (attn_norm + wo [64,64]) + ffn
      b.add_f32("blk.1.attn_norm.weight", {64}, 0.1f, true); b.add_f32("blk.1.attn_output.weight", {64, 64});
      b.add_f32("blk.1.ffn_norm.weight", {64}, 0.1f, true);
      b.add_f32("blk.1.ffn_gate.weight", {64, 64}); b.add_f32("blk.1.ffn_up.weight", {64, 64}); b.add_f32("blk.1.ffn_down.weight", {64, 64});
      // blk.2: attn-free + ffn
      b.add_f32("blk.2.ffn_norm.weight", {64}, 0.1f, true);
      b.add_f32("blk.2.ffn_gate.weight", {64, 64}); b.add_f32("blk.2.ffn_up.weight", {64, 64}); b.add_f32("blk.2.ffn_down.weight", {64, 64});
      // blk.3: attn + ffn-free
      b.add_f32("blk.3.attn_norm.weight", {64}, 0.1f, true);
      b.add_f32("blk.3.attn_q.weight", {64, 64}); b.add_f32("blk.3.attn_k.weight", {64, 32});
      b.add_f32("blk.3.attn_v.weight", {64, 32}); b.add_f32("blk.3.attn_output.weight", {64, 64});
      const auto p = tmp_dir().file("deci.gguf"); check(b.write(p), "write deci"); run_model_smoke("deci", p, 64); }

    { // step35 (head-wise attn_gate + per-layer rope_dim + swiglu_clamp_exp/shexp)
      GgufBuilder b; b.init_meta("step35", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("step35.rope.dimension_count", 16);
      b.set_u32("step35.attention.sliding_window", 4); b.set_arr_bool("step35.attention.sliding_window_pattern", {1, 0});
      b.set_u32("step35.expert_count", 4); b.set_u32("step35.expert_used_count", 2);
      b.set_u32("step35.expert_feed_forward_length", 32); b.set_u32("step35.expert_shared_feed_forward_length", 32);
      b.set_f32("step35.swiglu_clamp_exp", 7.0f); b.set_f32("step35.swiglu_clamp_shexp", 7.0f);
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false, false, 1);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false, false, 1, true, 4, 32, true, true, 32);
      const auto p = tmp_dir().file("step35.gguf"); check(b.write(p), "write step35"); run_model_smoke("step35", p, 64); }

    { // afmoe (dim-wise attn_gate + sandwich norms + no_rope_layer_step + exp_probs_b)
      GgufBuilder b; b.init_meta("afmoe", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("afmoe.leading_dense_block_count", 1); b.set_u32("afmoe.attention.sliding_window", 4);
      b.set_u32("afmoe.attention.no_rope_layer_step", 2);
      b.set_u32("afmoe.expert_count", 4); b.set_u32("afmoe.expert_used_count", 2);
      b.set_u32("afmoe.expert_feed_forward_length", 32); b.set_u32("afmoe.expert_shared_count", 1);
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, true, true, true, false, false, 2);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, true, true, true, false, false, 2, true, 4, 32, true, true, 32);
      const auto p = tmp_dir().file("afmoe.gguf"); check(b.write(p), "write afmoe"); run_model_smoke("afmoe", p, 64); }

    { // nanbeige (looped weight-sharing Llama: 2 phys * 2 loops = 4 logical layers)
      GgufBuilder b; b.init_meta("nanbeige", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("nanbeige.num_loops", 2); b.set_bool("nanbeige.skip_loop_final_norm", false);
      add_globals(b, 64, 64);
      add_std_layers(b, "blk.0.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false);
      add_std_layers(b, "blk.1.", 64, 4, 2, 16, 64, false, false, false, false, false, false, false, false, false);
      const auto p = tmp_dir().file("nanbeige.gguf"); check(b.write(p), "write nanbeige"); run_model_smoke("nanbeige", p, 64); }

    { // grovemoe (routed experts + chunk experts)
      GgufBuilder b; b.init_meta("grovemoe", 2, 64, 64, 4, 2, 16, 64, 64);
      b.set_u32("grovemoe.expert_count", 4); b.set_u32("grovemoe.expert_used_count", 2);
      b.set_u32("grovemoe.expert_feed_forward_length", 32); b.set_u32("grovemoe.experts_per_group", 2);
      b.set_u32("grovemoe.expert_chunk_feed_forward_length", 16); b.set_f32("grovemoe.expert_group_scale", 0.5f);
      add_globals(b, 64, 64);
      for (int i = 0; i < 2; ++i) add_std_layers(b, "blk." + std::to_string(i) + ".", 64, 4, 2, 16, 64, false, false, false, false, false, true, false, false, false, false, 0, true, 4, 32, false, false, 0, false, true, 2, 16);
      const auto p = tmp_dir().file("grovemoe.gguf"); check(b.write(p), "write grovemoe"); run_model_smoke("grovemoe", p, 64); }

    // 2. Kimi-K2 merge-free pretokenizer
    test_kimi_k2_pretok();

    // 3. Empirical MXFP4 ggml_mul_mat_id parity test
    test_mxfp4_mul_mat_id_cpu();

    // 4. Fail-closed negative controls
    test_negative_controls();

    // 5. Step 1A regressions (OpenELM-270M varying heads + GPT-2 F32 reference parity)
    test_openelm_270m_hetero_heads();
    test_gpt2_reference_parity();

    std::printf("test_zwaan_arch_extra: archs_verified=%d PASS=%d FAIL=%d\n", g_arch_ok, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
