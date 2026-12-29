// Zwaan Z10-Final D-SUB-4 E2E C99 ABI & Unit Verification:
//   - lfm3, minimax-01, minimax-m1, inkling2, inkling2_loop, kimi-linear, kimi-k3, kimi-k31
//   - bitnet native I2_S (type 36) / TQ1_0 / TQ2_0 -> TQ2_0 / Q8_0 lossless conversion & memory accounting
//   - shared relative position buckets & causal distance sentinel gather (zwaan_rel_pos_ops)

#include "../../engine/src/zwaan_bitnet_i2s.h"
#include "zwaan_engine.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_qwen2_runner.h"
#include "../../engine/src/zwaan_rel_pos_ops.h"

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
    uint64_t s = 0xD6E8FEB86659FD93ULL;
    float next(float scale = 0.12f) {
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
        ggml_init_params gp{64ULL << 20, nullptr, false};
        c = ggml_init(gp);
    }
    ~GgufBuilder() {
        if (c) { ggml_free(c); }
        if (g) { gguf_free(g); }
    }
    void fill(ggml_tensor * t, float val, bool is_const) {
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = is_const ? val : rng.next(0.12f); }
    }
    void add1(const std::string & nm, int64_t n0, float val = 0.0f, bool is_const = false) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_F32, n0);
        ggml_set_name(t, nm.c_str()); fill(t, val, is_const); gguf_add_tensor(g, t);
    }
    void add2(const std::string & nm, int64_t n0, int64_t n1, float val = 0.0f, bool is_const = false) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, nm.c_str()); fill(t, val, is_const); gguf_add_tensor(g, t);
    }
    void add3(const std::string & nm, int64_t n0, int64_t n1, int64_t n2, float val = 0.0f, bool is_const = false) {
        ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, nm.c_str()); fill(t, val, is_const); gguf_add_tensor(g, t);
    }
    void set_arr_u32(const std::string & key, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void set_common(const std::string & p, int64_t n_layers, int64_t n_embd, int64_t n_vocab, int64_t n_ctx = 64) {
        gguf_set_val_str(g, "general.architecture", p.c_str());
        gguf_set_val_u32(g, (p + ".block_count").c_str(), static_cast<uint32_t>(n_layers));
        gguf_set_val_u32(g, (p + ".embedding_length").c_str(), static_cast<uint32_t>(n_embd));
        gguf_set_val_u32(g, (p + ".context_length").c_str(), static_cast<uint32_t>(n_ctx));
        gguf_set_val_u32(g, (p + ".vocab_size").c_str(), static_cast<uint32_t>(n_vocab));
        gguf_set_val_f32(g, (p + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
        std::vector<std::string> toks;
        std::vector<const char *> ptrs;
        for (int64_t i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
        for (const auto & tk : toks) { ptrs.push_back(tk.c_str()); }
        gguf_set_arr_str(g, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
        gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
        const char * dm[] = {"t0 t1"};
        gguf_set_arr_str(g, "tokenizer.ggml.merges", dm, 1);
        std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
        gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        std::vector<int32_t> tt(static_cast<size_t>(n_vocab), 1);
        gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
    }
    void write(const std::string & path) { gguf_write_to_file(g, path.c_str(), false); }
};

void run_c_abi_e2e(const std::string & path, const std::string & label, int32_t n_vocab_out, bool is_kv_only = false) {
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    zwaan_engine_t * eng = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng != nullptr, label + " engine_create");
    if (!eng) { return; }

    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * mdl = nullptr;
    const zwaan_status_t mst = zwaan_model_load(eng, path.c_str(), &mp, &mdl);
    check(mst == ZWAAN_STATUS_OK && mdl != nullptr,
          label + " model_load: " + (mst == ZWAAN_STATUS_OK ? "ok" : zwaan_last_error_message()));
    if (!mdl) { zwaan_engine_free(eng); return; }

    zwaan_model_info_t minfo{};
    check(zwaan_model_get_info(mdl, &minfo) == ZWAAN_STATUS_OK, label + " model_get_info");
    check(minfo.vocab_size == n_vocab_out, label + " vocab_size=" + std::to_string(minfo.vocab_size));

    const zwaan_token_t prompt[4] = {1, 2, 3, 4};
    const zwaan_token_t tok_next = 5;

    // 1. Native linear context: prefill -> decode -> seq_reset determinism -> uncheckpointed rollback denied.
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 32; cp.n_batch = 16; cp.n_ubatch = 16; cp.n_seq_max = 2;
    cp.kv_offload = false; cp.flash_attn = false; cp.kv_type_k = ZWAAN_KV_DTYPE_F32; cp.kv_type_v = ZWAAN_KV_DTYPE_F32;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    zwaan_context_t * ctx = nullptr;
    const zwaan_status_t cst = zwaan_context_create(mdl, &cp, &ctx);
    check(cst == ZWAAN_STATUS_OK && ctx != nullptr,
          label + " context_create: " + (cst == ZWAAN_STATUS_OK ? "ok" : zwaan_last_error_message()));
    if (ctx) {
        const zwaan_status_t pst = zwaan_eval_prefill(ctx, 0, prompt, 4, 0, true);
        check(pst == ZWAAN_STATUS_OK,
              label + " prefill: " + (pst == ZWAAN_STATUS_OK ? "ok" : zwaan_last_error_message()));
        zwaan_logits_view_t lv{};
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && lv.vocab_size == n_vocab_out,
              label + " logits_view prefill");
        check(finite_nonzero(lv.data, lv.vocab_size), label + " prefill logits finite & non-zero");

        std::vector<float> pre1(n_vocab_out, 0.0f);
        if (lv.data && lv.vocab_size == n_vocab_out) { std::memcpy(pre1.data(), lv.data, pre1.size() * sizeof(float)); }

        const zwaan_status_t dst = zwaan_eval_decode(ctx, 0, tok_next, 4, true);
        check(dst == ZWAAN_STATUS_OK,
              label + " decode: " + (dst == ZWAAN_STATUS_OK ? "ok" : zwaan_last_error_message()));
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && lv.vocab_size == n_vocab_out,
              label + " logits_view decode");
        check(finite_nonzero(lv.data, lv.vocab_size), label + " decode logits finite & non-zero");

        check(zwaan_seq_reset(ctx, 0) == ZWAAN_STATUS_OK, label + " seq_reset");
        check(zwaan_eval_prefill(ctx, 0, prompt, 4, 0, true) == ZWAAN_STATUS_OK, label + " re-prefill");
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && lv.vocab_size == n_vocab_out,
              label + " logits_view re-prefill");
        float max_diff = 0.0f;
        if (lv.data && lv.vocab_size == n_vocab_out) {
            for (int32_t i = 0; i < n_vocab_out; ++i) { max_diff = std::max(max_diff, std::fabs(lv.data[i] - pre1[static_cast<size_t>(i)])); }
        }
        check(max_diff < 1e-4f, label + " seq_reset deterministic max_diff=" + std::to_string(max_diff));
        check(zwaan_kv_rollback(ctx, 0, 2, -1) == (is_kv_only ? ZWAAN_STATUS_OK : ZWAAN_STATUS_UNSUPPORTED),
              label + (is_kv_only ? " kv-only rollback ok" : " uncheckpointed rollback fails closed"));
        zwaan_context_free(ctx);
    }

    // 2. Paged checkpoint seal / rollback / fork exact logits parity via Qwen2Runner.
    {
        zwaan::native::WeightMaterializeOptions wo{};
        wo.n_gpu_layers = 0; wo.use_mmap = false;
        std::unique_ptr<zwaan::native::NativeWeightModel> wm;
        auto mr = zwaan::native::NativeWeightModel::load(path, wo, wm);
        check(mr.ok && wm != nullptr, label + " NativeWeightModel::load(ckpt): " + mr.error);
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
            check(cr.ok() && runner != nullptr, label + " paged runner create: " + cr.error);
            if (cr.ok() && runner) {
                check(runner->seq_set_isolation_domain(0, "shared").ok(), label + " set domain(0)");
                check(runner->eval_seq_tokens(0, prompt, 4, 0, true).ok(), label + " paged prefill(4)");
                check(runner->seq_seal_prefix(0, 4).ok(), label + " seal checkpoint(4)");
                check(runner->eval_seq_tokens(0, &tok_next, 1, 4, true).ok(), label + " paged decode(4)");
                const float * p1 = runner->logits_data(-1);
                check(finite_nonzero(p1, n_vocab_out), label + " paged logits1");
                std::vector<float> lg1(n_vocab_out, 0.0f);
                if (p1) { std::memcpy(lg1.data(), p1, lg1.size() * sizeof(float)); }
                check(runner->kv_rollback_seq(0, 4, -1).ok(), label + " rollback(4)");
                check(runner->eval_seq_tokens(0, &tok_next, 1, 4, true).ok(), label + " paged re-decode(4)");
                const float * p2 = runner->logits_data(-1);
                check(finite_nonzero(p2, n_vocab_out), label + " paged logits2");
                float d = 0.0f;
                if (p2) {
                    for (int32_t i = 0; i < n_vocab_out; ++i) { d = std::max(d, std::fabs(p2[i] - lg1[static_cast<size_t>(i)])); }
                }
                check(d < 1e-4f, label + " checkpoint rollback parity diff=" + std::to_string(d));

                int32_t s1 = -1, reused = 0;
                check(runner->seq_create(1, s1).ok() && s1 == 1, label + " seq_create(1)");
                check(runner->kv_rollback_seq(0, 4, -1).ok(), label + " rollback(4) before fork");
                check(!runner->seq_fork_prefix(0, s1, 4, reused).ok(), label + " cross-domain fork denied");
                check(runner->seq_set_isolation_domain(s1, "shared").ok(), label + " set domain(1)");
                auto fr = runner->seq_fork_prefix(0, s1, 4, reused);
                check(fr.ok() && reused == 4, label + " fork prefix(4): " + fr.error);
                if (fr.ok() && reused == 4) {
                    check(runner->eval_seq_tokens(s1, &tok_next, 1, 4, true).ok(), label + " forked decode(4)");
                    const float * p3 = runner->logits_data(-1);
                    check(finite_nonzero(p3, n_vocab_out), label + " forked logits3");
                    float d2 = 0.0f;
                    if (p3) {
                        for (int32_t i = 0; i < n_vocab_out; ++i) { d2 = std::max(d2, std::fabs(p3[i] - lg1[static_cast<size_t>(i)])); }
                    }
                    check(d2 < 1e-4f, label + " forked parity diff=" + std::to_string(d2));
                }
            }
        }
    }
    zwaan_model_free(mdl);
    zwaan_engine_free(eng);
}

void write_lfm3_gguf(const std::string & path) {
    GgufBuilder b;
    const int64_t n_layers = 3, n_embd = 32, n_ff = 64, n_vocab = 24, nh = 4, hkv = 2, hd = 8, lc = 3;
    b.set_common("lfm3", n_layers, n_embd, n_vocab);
    gguf_set_val_u32(b.g, "lfm3.feed_forward_length", n_ff);
    gguf_set_val_u32(b.g, "lfm3.attention.head_count", nh);
    b.set_arr_u32("lfm3.attention.head_count_kv", {0, static_cast<uint32_t>(hkv), static_cast<uint32_t>(hkv)});
    gguf_set_val_u32(b.g, "lfm3.attention.key_length", hd);
    gguf_set_val_u32(b.g, "lfm3.attention.value_length", hd);
    gguf_set_val_u32(b.g, "lfm3.rope.dimension_count", hd);
    gguf_set_val_f32(b.g, "lfm3.rope.freq_base", 10000.0f);
    gguf_set_val_f32(b.g, "lfm3.rope.freq_base_swa", 1000.0f);
    gguf_set_val_u32(b.g, "lfm3.shortconv.l_cache", lc);
    gguf_set_val_u32(b.g, "lfm3.attention.sliding_window", 4);
    b.set_arr_u32("lfm3.attention.sliding_window_pattern", {0, 1, 0});

    b.add2("token_embd.weight", n_embd, n_vocab);
    b.add1("output_norm.weight", n_embd, 1.0f, true);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add1(p + "attn_norm.weight", n_embd, 1.0f, true);
        b.add1(p + "ffn_norm.weight", n_embd, 1.0f, true);
        b.add1(p + "post_attention_norm.weight", n_embd, 1.0f, true);
        b.add1(p + "post_ffw_norm.weight", n_embd, 1.0f, true);
        b.add2(p + "ffn_gate.weight", n_embd, n_ff);
        b.add2(p + "ffn_up.weight", n_embd, n_ff);
        b.add2(p + "ffn_down.weight", n_ff, n_embd);
        if (il == 0) {
            b.add2(p + "shortconv.conv.weight", lc, n_embd);
            b.add2(p + "shortconv.in_proj.weight", n_embd, 3 * n_embd);
            b.add2(p + "shortconv.out_proj.weight", n_embd, n_embd);
        } else {
            b.add2(p + "attn_q.weight", n_embd, nh * hd);
            b.add2(p + "attn_k.weight", n_embd, hkv * hd);
            b.add2(p + "attn_v.weight", n_embd, hkv * hd);
            b.add2(p + "attn_output.weight", nh * hd, n_embd);
            b.add1(p + "attn_q_norm.weight", hd, 1.0f, true);
            b.add1(p + "attn_k_norm.weight", hd, 1.0f, true);
            b.add2(p + "attn_gate.weight", n_embd, nh);
            if (il == 2) { b.add1(p + "rope_freqs.weight", hd / 2, 1.0f, true); }
        }
    }
    b.write(path);
}

void write_lightning_gguf(const std::string & path, const std::string & arch, bool moe) {
    GgufBuilder b;
    const int64_t n_layers = 2, n_embd = 32, n_ff = 64, n_vocab = 24, nh = 4, hkv = 2, hd = 8;
    const int64_t n_exp = 4, n_used = 2, n_ff_exp = 32;
    b.set_common(arch, n_layers, n_embd, n_vocab);
    gguf_set_val_u32(b.g, (arch + ".feed_forward_length").c_str(), n_ff);
    gguf_set_val_u32(b.g, (arch + ".attention.head_count").c_str(), nh);
    gguf_set_val_u32(b.g, (arch + ".attention.head_count_kv").c_str(), hkv);
    gguf_set_val_u32(b.g, (arch + ".attention.key_length").c_str(), hd);
    gguf_set_val_u32(b.g, (arch + ".attention.value_length").c_str(), hd);
    gguf_set_val_u32(b.g, (arch + ".rope.dimension_count").c_str(), hd);
    gguf_set_val_f32(b.g, (arch + ".residual_scale").c_str(), 0.5f);
    b.set_arr_u32(arch + ".attention.recurrent_layers", {1, 0});
    if (moe) {
        gguf_set_val_u32(b.g, (arch + ".expert_count").c_str(), n_exp);
        gguf_set_val_u32(b.g, (arch + ".expert_used_count").c_str(), n_used);
        gguf_set_val_u32(b.g, (arch + ".expert_feed_forward_length").c_str(), n_ff_exp);
    }

    b.add2("token_embd.weight", n_embd, n_vocab);
    b.add1("output_norm.weight", n_embd, 1.0f, true);
    b.add2("output.weight", n_embd, n_vocab);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add1(p + "attn_norm.weight", n_embd, 1.0f, true);
        b.add2(p + "attn_output.weight", nh * hd, n_embd);
        b.add1(p + "ffn_norm.weight", n_embd, 1.0f, true);
        if (il == 0) {
            b.add1(p + "attn_norm_2.weight", nh * hd, 1.0f, true);
            b.add2(p + "attn_qkv.weight", n_embd, 3 * nh * hd);
            b.add2(p + "attn_gate.weight", n_embd, nh * hd);
        } else {
            b.add2(p + "attn_q.weight", n_embd, nh * hd);
            b.add2(p + "attn_k.weight", n_embd, hkv * hd);
            b.add2(p + "attn_v.weight", n_embd, hkv * hd);
        }
        if (moe) {
            b.add2(p + "ffn_gate_inp.weight", n_embd, n_exp);
            b.add3(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_exp);
            b.add3(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_exp);
            b.add3(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_exp);
        } else {
            b.add2(p + "ffn_gate.weight", n_embd, n_ff);
            b.add2(p + "ffn_up.weight", n_embd, n_ff);
            b.add2(p + "ffn_down.weight", n_ff, n_embd);
        }
    }
    b.write(path);
}

void write_inkling_gguf(const std::string & path, bool is_loop) {
    GgufBuilder b;
    const std::string arch = is_loop ? "inkling2_loop" : "inkling2";
    const int64_t n_phys = is_loop ? 6 : 2;
    const int64_t n_embd = 32, nh = 4, hkv = 2, hd = 8, gqa = hkv * hd;
    const int64_t n_rel = 4, n_ext = 16, n_swa = 4, n_conv = 3, res_bs = 2;
    const int64_t n_exp = 4, n_used = 2, n_ff_exp = 16;
    const int64_t n_vocab_pad = 24, n_vocab_unpad = 20;
    const int64_t loop_s = 2, loop_e = 4, loop_cnt = 2, gate_r = 8;

    b.set_common(arch, n_phys, n_embd, n_vocab_pad);
    gguf_set_val_u32(b.g, (arch + ".vocab_size_unpadded").c_str(), n_vocab_unpad);
    gguf_set_val_u32(b.g, (arch + ".attention.head_count").c_str(), nh);
    gguf_set_val_u32(b.g, (arch + ".attention.head_count_kv").c_str(), hkv);
    gguf_set_val_u32(b.g, (arch + ".attention.key_length").c_str(), hd);
    gguf_set_val_u32(b.g, (arch + ".attention.value_length").c_str(), hd);
    gguf_set_val_u32(b.g, (arch + ".attention.relative_length").c_str(), n_rel);
    gguf_set_val_u32(b.g, (arch + ".attention.relative_extent").c_str(), n_ext);
    gguf_set_val_u32(b.g, (arch + ".attention.sliding_window").c_str(), n_swa);
    gguf_set_val_u32(b.g, (arch + ".attn_res_block_size").c_str(), res_bs);
    gguf_set_val_u32(b.g, (arch + ".shortconv.l_cache").c_str(), n_conv);
    gguf_set_val_u32(b.g, (arch + ".attention.log_scale_floor").c_str(), 4);
    gguf_set_val_f32(b.g, (arch + ".attention.log_scale_alpha").c_str(), 0.25f);
    gguf_set_val_f32(b.g, (arch + ".attention.qk_clip").c_str(), 4.0f);
    gguf_set_val_f32(b.g, (arch + ".attention.relative_clip").c_str(), 2.0f);
    gguf_set_val_f32(b.g, (arch + ".activation.situ_beta").c_str(), 2.0f);
    gguf_set_val_f32(b.g, (arch + ".activation.situ_linear_beta").c_str(), 4.0f);
    gguf_set_val_u32(b.g, (arch + ".expert_count").c_str(), n_exp);
    gguf_set_val_u32(b.g, (arch + ".expert_used_count").c_str(), n_used);
    gguf_set_val_u32(b.g, (arch + ".expert_feed_forward_length").c_str(), n_ff_exp);
    if (is_loop) {
        b.set_arr_u32(arch + ".attention.sliding_window_pattern", {1, 0, 1, 0, 1, 0});
        gguf_set_val_u32(b.g, (arch + ".loop.start").c_str(), loop_s);
        gguf_set_val_u32(b.g, (arch + ".loop.end").c_str(), loop_e);
        gguf_set_val_u32(b.g, (arch + ".loop.count").c_str(), loop_cnt);
        gguf_set_val_u32(b.g, (arch + ".loop.gate_rank").c_str(), gate_r);
    } else {
        b.set_arr_u32(arch + ".attention.sliding_window_pattern", {1, 0});
    }

    b.add2("token_embd.weight", n_embd, n_vocab_pad);
    b.add1("blk.0.token_embd_norm.weight", n_embd, 1.0f, true);
    b.add2("output.weight", n_embd, n_vocab_pad);
    b.add1("output_norm.weight", n_embd, 1.0f, true);
    b.add2("output_res_query.weight", n_embd, 1);

    for (int64_t il = 0; il < n_phys; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool is_swa = (il % 2) == 0;
        b.add2(p + "attn_q.weight", n_embd, nh * hd);
        b.add2(p + "attn_k.weight", n_embd, gqa);
        b.add2(p + "attn_v.weight", n_embd, gqa);
        b.add2(p + "attn_output.weight", nh * hd, n_embd);
        b.add2(p + "attn_gate.weight", n_embd, nh * hd);
        b.add2(p + "attn_q_clip.weight", hd, nh);
        b.add2(p + "attn_sink_proj.weight", n_embd, nh);
        b.add2(p + "attn_rel.weight", n_embd, n_rel * nh);
        b.add2(p + "attn_rel_bias.weight", n_rel, is_swa ? n_swa : n_ext);
        b.add2(p + "attn_rel_clip.weight", n_rel, nh);
        b.add2(p + "attn_k_conv.weight", n_conv, gqa);
        b.add2(p + "attn_v_conv.weight", n_conv, gqa);
        b.add2(p + "attn_post_conv.weight", n_conv, n_embd);
        b.add2(p + "ffn_post_conv.weight", n_conv, n_embd);
        if (is_swa) {
            b.add1(p + "attn_norm.weight", n_embd, 1.0f, true);
        } else {
            b.add1(p + "attn_q_inp_norm.weight", n_embd, 1.0f, true);
            b.add1(p + "attn_k_inp_norm.weight", n_embd, 1.0f, true);
            b.add1(p + "attn_v_inp_norm.weight", n_embd, 1.0f, true);
            b.add2(p + "attn_k_conv_proj.weight", n_embd, n_conv * hkv);
            b.add2(p + "attn_v_conv_proj.weight", n_embd, n_conv * hkv);
        }
        if (il > 0) { b.add2(p + "attn_res_query.weight", n_embd, is_swa ? 1 : 3); }
        b.add2(p + "ffn_res_query.weight", n_embd, 1);
        b.add1(p + "ffn_norm.weight", n_embd, 1.0f, true);
        b.add2(p + "ffn_gate_inp.weight", n_embd, n_exp);
        b.add1(p + "ffn_exp_probs_b.bias", n_exp, 0.0f, true);
        b.add3(p + "ffn_gate_up_exps.weight", n_embd, 2 * n_ff_exp, n_exp);
        b.add3(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_exp);
    }
    if (is_loop) {
        const char * dn[4] = {"loop_q_ctrl_down.weight", "loop_k_ctrl_down.weight", "loop_v_ctrl_down.weight", "loop_ffn_ctrl_down.weight"};
        const char * gn[4] = {"loop_q_ctrl_gain.weight", "loop_k_ctrl_gain.weight", "loop_v_ctrl_gain.weight", "loop_ffn_ctrl_gain.weight"};
        const char * fn[4] = {"loop_q_ctrl_forget.weight", "loop_k_ctrl_forget.weight", "loop_v_ctrl_forget.weight", "loop_ffn_ctrl_forget.weight"};
        for (int64_t il = loop_s; il < loop_e; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            b.add2(p + "loop_msg_query.weight", n_embd, 4);
            for (int c = 0; c < 4; ++c) {
                b.add2(p + dn[c], 2 * n_embd, gate_r);
                b.add2(p + gn[c], gate_r, n_embd);
                b.add2(p + fn[c], gate_r, n_embd);
            }
        }
    }
    b.write(path);
}

void write_kimi_gguf(const std::string & path, const std::string & arch) {
    GgufBuilder b;
    const bool is_k3  = (arch == "kimi-k3" || arch == "kimi-k31");
    const bool is_k31 = (arch == "kimi-k31");
    const int64_t n_layers = is_k31 ? 3 : 2;
    const int64_t n_embd = 32, n_ff = 48, n_vocab = 24;
    const int64_t nh = 4, kda_hd = 8, d_in = nh * kda_hd, d_conv = 3;
    const int64_t kv_lr = 16, q_lr = 16, nope_dim = 8, r_dim = 8, k_mla = nope_dim + r_dim, v_mla = 8;
    const int64_t n_exp = 4, n_used = 2, n_ff_exp = 16, n_ff_sh = 16, lat_dim = is_k3 ? 16 : n_embd;
    const int64_t idx_nh = 2, idx_hd = 8, idx_topk = 2;

    b.set_common(arch, n_layers, n_embd, n_vocab);
    gguf_set_val_u32(b.g, (arch + ".feed_forward_length").c_str(), n_ff);
    gguf_set_val_u32(b.g, (arch + ".attention.head_count").c_str(), nh);
    b.set_arr_u32(arch + ".attention.head_count_kv", is_k31 ? std::vector<uint32_t>{0, 1, 1} : std::vector<uint32_t>{0, 1});
    gguf_set_val_u32(b.g, (arch + ".ssm.conv_kernel").c_str(), d_conv);
    gguf_set_val_u32(b.g, (arch + ".kda.head_dim").c_str(), kda_hd);
    gguf_set_val_u32(b.g, (arch + ".attention.kv_lora_rank").c_str(), kv_lr);
    if (is_k3) { gguf_set_val_u32(b.g, (arch + ".attention.q_lora_rank").c_str(), q_lr); }
    gguf_set_val_u32(b.g, (arch + ".attention.key_length_mla").c_str(), k_mla);
    gguf_set_val_u32(b.g, (arch + ".attention.value_length_mla").c_str(), v_mla);
    gguf_set_val_u32(b.g, (arch + ".rope.dimension_count").c_str(), r_dim);
    gguf_set_val_u32(b.g, (arch + ".leading_dense_block_count").c_str(), 1);
    gguf_set_val_u32(b.g, (arch + ".expert_count").c_str(), n_exp);
    gguf_set_val_u32(b.g, (arch + ".expert_used_count").c_str(), n_used);
    gguf_set_val_u32(b.g, (arch + ".expert_feed_forward_length").c_str(), n_ff_exp);
    gguf_set_val_u32(b.g, (arch + ".expert_shared_feed_forward_length").c_str(), n_ff_sh);
    gguf_set_val_u32(b.g, (arch + ".expert_gating_func").c_str(), is_k3 ? 2 : 1);
    if (is_k3) {
        gguf_set_val_u32(b.g, (arch + ".attn_res_block_size").c_str(), 1);
        gguf_set_val_f32(b.g, (arch + ".kda.gate_lower_bound").c_str(), -5.0f);
        gguf_set_val_f32(b.g, (arch + ".activation.situ_beta").c_str(), 2.0f);
        gguf_set_val_f32(b.g, (arch + ".activation.situ_linear_beta").c_str(), 4.0f);
    }
    if (is_k31) {
        gguf_set_val_u32(b.g, (arch + ".attention.indexer.head_count").c_str(), idx_nh);
        gguf_set_val_u32(b.g, (arch + ".attention.indexer.key_length").c_str(), idx_hd);
        gguf_set_val_u32(b.g, (arch + ".attention.indexer.top_k").c_str(), idx_topk);
        b.set_arr_u32(arch + ".attention.indexer.types", {0, 1, 0});
    }

    b.add2("token_embd.weight", n_embd, n_vocab);
    b.add1("output_norm.weight", n_embd, 1.0f, true);
    b.add2("output.weight", n_embd, n_vocab);
    if (is_k3) { b.add1("output_res_score.weight", n_embd, 0.0f, true); }

    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add1(p + "attn_norm.weight", n_embd, 1.0f, true);
        b.add1(p + "ffn_norm.weight", n_embd, 1.0f, true);
        if (is_k3) {
            b.add1(p + "attn_res_score.weight", n_embd, 0.0f, true);
            b.add1(p + "ffn_res_score.weight", n_embd, 0.0f, true);
        }
        if (il == 0) {
            b.add2(p + "ssm_conv1d_q.weight", d_conv, d_in);
            b.add2(p + "ssm_conv1d_k.weight", d_conv, d_in);
            b.add2(p + "ssm_conv1d_v.weight", d_conv, d_in);
            b.add2(p + "attn_q.weight", n_embd, d_in);
            b.add2(p + "attn_k.weight", n_embd, d_in);
            b.add2(p + "attn_v.weight", n_embd, d_in);
            b.add2(p + "ssm_f_a.weight", n_embd, 8);
            b.add2(p + "ssm_f_b.weight", 8, d_in);
            b.add2(p + "ssm_beta.weight", n_embd, nh);
            b.add1(p + "ssm_a", nh, -0.5f, true);
            b.add1(p + "ssm_dt.bias", d_in, 0.0f, true);
            if (is_k3) {
                b.add2(p + "ssm_g.weight", n_embd, d_in);
            } else {
                b.add2(p + "ssm_g_a.weight", n_embd, 8);
                b.add2(p + "ssm_g_b.weight", 8, d_in);
            }
            b.add1(p + "ssm_norm.weight", kda_hd, 1.0f, true);
            b.add2(p + "attn_output.weight", d_in, n_embd);
        } else {
            if (is_k3) {
                b.add1(p + "attn_q_a_norm.weight", q_lr, 1.0f, true);
                b.add2(p + "attn_q_a.weight", n_embd, q_lr);
                b.add2(p + "attn_q_b.weight", q_lr, nh * k_mla);
                b.add2(p + "attn_gate.weight", n_embd, nh * v_mla);
            } else {
                b.add2(p + "attn_q.weight", n_embd, nh * k_mla);
            }
            b.add1(p + "attn_kv_a_norm.weight", kv_lr, 1.0f, true);
            b.add2(p + "attn_kv_a_mqa.weight", n_embd, kv_lr + r_dim);
            b.add3(p + "attn_k_b.weight", nope_dim, kv_lr, nh);
            b.add3(p + "attn_v_b.weight", kv_lr, v_mla, nh);
            if (is_k31 && il == 1) {
                b.add2(p + "indexer.attn_q_b.weight", q_lr, idx_nh * idx_hd);
                b.add2(p + "indexer.attn_k.weight", n_embd, idx_hd);
                b.add1(p + "indexer.k_norm.weight", idx_hd, 1.0f, true);
                b.add1(p + "indexer.k_norm.bias", idx_hd, 0.0f, true);
                b.add2(p + "indexer.proj.weight", n_embd, idx_nh);
            }
            b.add2(p + "attn_output.weight", nh * v_mla, n_embd);
        }
        if (il < 1) {
            b.add2(p + "ffn_gate.weight", n_embd, n_ff);
            b.add2(p + "ffn_up.weight", n_embd, n_ff);
            b.add2(p + "ffn_down.weight", n_ff, n_embd);
        } else {
            b.add2(p + "ffn_gate_inp.weight", n_embd, n_exp);
            b.add1(p + "ffn_exp_probs_b.bias", n_exp, 0.0f, true);
            b.add3(p + "ffn_gate_exps.weight", lat_dim, n_ff_exp, n_exp);
            b.add3(p + "ffn_up_exps.weight", lat_dim, n_ff_exp, n_exp);
            b.add3(p + "ffn_down_exps.weight", n_ff_exp, lat_dim, n_exp);
            if (is_k3) {
                b.add2(p + "ffn_routed_down.weight", n_embd, lat_dim);
                b.add2(p + "ffn_routed_up.weight", lat_dim, n_embd);
                b.add1(p + "ffn_routed_norm.weight", lat_dim, 1.0f, true);
            }
            b.add2(p + "ffn_gate_shexp.weight", n_embd, n_ff_sh);
            b.add2(p + "ffn_up_shexp.weight", n_embd, n_ff_sh);
            b.add2(p + "ffn_down_shexp.weight", n_ff_sh, n_embd);
        }
    }
    b.write(path);
}

void test_relpos() {
    using namespace zwaan::native::relpos;
    check(relative_position_bucket(5, 5, false, 32, 128) == 0, "relpos causal self=0");
    check(relative_position_bucket(5, 4, false, 32, 128) == 1, "relpos causal d=1");
    check(relative_position_bucket(5, 8, false, 32, 128) == 0, "relpos causal future clamped=0");
    const int32_t b_near = relative_position_bucket(32, 12, false, 32, 128);
    const int32_t b_far  = relative_position_bucket(128, 0, false, 32, 128);
    check(b_near >= 16 && b_near <= b_far && b_far == 31, "relpos causal log bucket monotonicity");
    check(relative_position_bucket(5, 7, true, 32, 128) >= 16, "relpos bidi future half >= 16");
    check(relative_position_bucket(7, 5, true, 32, 128) < 16, "relpos bidi past half < 16");

    const int32_t qp[2] = {2, 5};
    const int32_t kp[4] = {-1, 0, 2, 6};
    int32_t dst[8] = {};
    fill_causal_rel_distances(qp, 2, kp, 4, 4, dst);
    check(dst[0] == 4 && dst[1] == 2 && dst[2] == 0 && dst[3] == 4, "relpos dist row0 sentinel/valid");
    check(dst[4] == 4 && dst[5] == 4 && dst[6] == 3 && dst[7] == 4, "relpos dist row1 sentinel/range");
}

void test_bitnet_i2s() {
    using namespace zwaan::native::bitnet;
    constexpr int64_t N = 512;
    const float scale = 0.25f; // exact FP16
    check(i2s_payload_bytes(N) == static_cast<uint64_t>(N / 4 + 4), "bitnet i2s_payload_bytes");
    check(q8_0_payload_bytes(N) == static_cast<uint64_t>((N / 32) * 34), "bitnet q8_0_payload_bytes");
    check(estimate_bitnet_gpu_q8_0_bytes(N) == q8_0_payload_bytes(N), "bitnet estimate_gpu_q8_0_bytes");

    std::vector<float> src(N), x(N);
    DetRng rng;
    for (int64_t i = 0; i < N; ++i) {
        const int64_t r = i % 3;
        src[static_cast<size_t>(i)] = (r == 0 ? -1.0f : (r == 1 ? 0.0f : 1.0f)) * scale;
        x[static_cast<size_t>(i)] = rng.next(1.0f);
    }

    std::vector<uint8_t> i2s, tq2, q8_i2s, q8_tq2, q8_tq1;
    std::string err;
    check(encode_i2s_from_f32(src.data(), N, scale, i2s, &err), "bitnet encode_i2s: " + err);
    std::vector<float> dec;
    check(decode_i2s_to_f32(i2s.data(), i2s.size(), N, dec, &err) && dec.size() == N, "bitnet decode_i2s: " + err);
    float max_rt = 0.0f;
    for (int64_t i = 0; i < N; ++i) { max_rt = std::max(max_rt, std::fabs(dec[i] - src[i])); }
    check(max_rt == 0.0f, "bitnet i2s roundtrip exact");

    check(convert_i2s_to_tq2_0(i2s.data(), i2s.size(), N, tq2, &err), "bitnet i2s->tq2_0: " + err);
    const auto * tr_tq2 = ggml_get_type_traits(GGML_TYPE_TQ2_0);
    const auto * tr_tq1 = ggml_get_type_traits(GGML_TYPE_TQ1_0);
    const auto * tr_q8  = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<float> tq2_f32(N);
    tr_tq2->to_float(tq2.data(), tq2_f32.data(), N);
    float max_tq2 = 0.0f;
    for (int64_t i = 0; i < N; ++i) { max_tq2 = std::max(max_tq2, std::fabs(tq2_f32[i] - src[i])); }
    check(max_tq2 < 1e-6f, "bitnet i2s->tq2_0 exact parity max_abs=" + std::to_string(max_tq2));

    auto dot_parity = [&](const std::vector<float> & ref, const std::vector<uint8_t> & q8, const std::string & tag) {
        std::vector<float> q8f(N);
        tr_q8->to_float(q8.data(), q8f.data(), N);
        double dref = 0.0, dq8 = 0.0;
        float max_e = 0.0f;
        for (int64_t i = 0; i < N; ++i) {
            max_e = std::max(max_e, std::fabs(q8f[i] - ref[i]));
            dref += static_cast<double>(ref[i]) * static_cast<double>(x[i]);
            dq8  += static_cast<double>(q8f[i]) * static_cast<double>(x[i]);
        }
        check(max_e < 1e-5f && std::fabs(dref - dq8) < 1e-4, tag + " elem_err=" + std::to_string(max_e) + " dot_err=" + std::to_string(std::fabs(dref - dq8)));
    };

    check(convert_ternary_to_q8_0(kGgufTypeI2S, i2s.data(), i2s.size(), N, q8_i2s, &err), "bitnet i2s->q8_0: " + err);
    dot_parity(src, q8_i2s, "bitnet i2s->q8_0 parity");
    check(convert_ternary_to_q8_0(GGML_TYPE_TQ2_0, tq2.data(), tq2.size(), N, q8_tq2, &err), "bitnet tq2->q8_0: " + err);
    dot_parity(tq2_f32, q8_tq2, "bitnet tq2->q8_0 parity");

    std::vector<uint8_t> tq1(ggml_row_size(GGML_TYPE_TQ1_0, N));
    tr_tq1->from_float_ref(src.data(), tq1.data(), N);
    std::vector<float> tq1_f32(N);
    tr_tq1->to_float(tq1.data(), tq1_f32.data(), N);
    check(convert_ternary_to_q8_0(GGML_TYPE_TQ1_0, tq1.data(), tq1.size(), N, q8_tq1, &err), "bitnet tq1->q8_0: " + err);
    dot_parity(tq1_f32, q8_tq1, "bitnet tq1->q8_0 parity");

    // Negative controls
    std::vector<uint8_t> bad_i2s = i2s;
    bad_i2s[0] = 0xFFu; // code 3
    check(!decode_i2s_to_f32(bad_i2s.data(), bad_i2s.size(), N, dec), "bitnet reject invalid code 3");
    check(!convert_i2s_to_tq2_0(i2s.data(), i2s.size(), 128, tq2), "bitnet reject non-256 i2s->tq2_0");
    check(!convert_ternary_to_q8_0(kGgufTypeI2S, i2s.data(), 4, N, q8_i2s), "bitnet reject truncated payload");
    check(!convert_ternary_to_q8_0(99, i2s.data(), i2s.size(), N, q8_i2s), "bitnet reject unknown dtype");
}

void write_raw_bitnet_i2s_gguf(
        const std::string & path,
        int64_t             ne,
        int64_t             nf,
        bool                pad_32_tail,
        bool                truncate_last,
        const std::string & arch = "bitnet",
        bool                emit_relu_sqr = true) {
    struct RawT {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    DetRng rng;
    auto push_f32_1d = [&](std::vector<RawT> & ts, const std::string & nm, int64_t n0, float val) {
        std::vector<float> v(static_cast<size_t>(n0), val);
        std::vector<uint8_t> b(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        ts.push_back({nm, {static_cast<uint64_t>(n0)}, 0u /*F32*/, std::move(b)});
    };
    auto push_f32_2d = [&](std::vector<RawT> & ts, const std::string & nm, int64_t n0, int64_t n1) {
        std::vector<float> v(static_cast<size_t>(n0 * n1));
        for (auto & x : v) { x = rng.next(0.15f); }
        std::vector<uint8_t> b(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        ts.push_back({nm, {static_cast<uint64_t>(n0), static_cast<uint64_t>(n1)}, 0u /*F32*/, std::move(b)});
    };
    auto push_i2s_2d = [&](std::vector<RawT> & ts, const std::string & nm, int64_t n0, int64_t n1) {
        const int64_t n = n0 * n1;
        const float scale = 0.125f;
        std::vector<float> v(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const float tv = ((i % 3) == 0) ? -1.0f : (((i % 3) == 1) ? 0.0f : 1.0f);
            v[static_cast<size_t>(i)] = tv * scale;
        }
        std::vector<uint8_t> b;
        zwaan::native::bitnet::encode_i2s_from_f32(v.data(), n, scale, b);
        if (pad_32_tail) {
            // Match microsoft/bitnet-b1.58-2B-4T-gguf trailing 32-byte scale region.
            b.resize(static_cast<size_t>(n / 4 + 32), 0u);
        }
        ts.push_back({nm, {static_cast<uint64_t>(n0), static_cast<uint64_t>(n1)},
                      static_cast<uint32_t>(zwaan::native::bitnet::kGgufTypeI2S), std::move(b)});
    };

    const int64_t nh = 4, hkv = 2, hd = ne / nh, nv = 32;
    std::vector<RawT> ts;
    push_f32_2d(ts, "token_embd.weight", ne, nv);
    push_f32_1d(ts, "output_norm.weight", ne, 1.0f);
    push_f32_1d(ts, "blk.0.attn_norm.weight", ne, 1.0f);
    push_f32_1d(ts, "blk.0.attn_sub_norm.weight", ne, 1.0f);
    push_i2s_2d(ts, "blk.0.attn_q.weight", ne, nh * hd);
    push_i2s_2d(ts, "blk.0.attn_k.weight", ne, hkv * hd);
    push_i2s_2d(ts, "blk.0.attn_v.weight", ne, hkv * hd);
    push_i2s_2d(ts, "blk.0.attn_output.weight", nh * hd, ne);
    push_f32_1d(ts, "blk.0.ffn_norm.weight", ne, 1.0f);
    push_f32_1d(ts, "blk.0.ffn_sub_norm.weight", nf, 1.0f);
    push_i2s_2d(ts, "blk.0.ffn_gate.weight", ne, nf);
    push_i2s_2d(ts, "blk.0.ffn_up.weight", ne, nf);
    push_i2s_2d(ts, "blk.0.ffn_down.weight", nf, ne);

    std::vector<uint8_t> buf;
    auto put = [&](const void * p, size_t n) {
        const auto * b = static_cast<const uint8_t *>(p);
        buf.insert(buf.end(), b, b + n);
    };
    auto put_u32 = [&](uint32_t v) { put(&v, 4); };
    auto put_u64 = [&](uint64_t v) { put(&v, 8); };
    auto put_str = [&](const std::string & s) { put_u64(s.size()); put(s.data(), s.size()); };
    auto kv_str = [&](const std::string & k, const std::string & v) { put_str(k); put_u32(8u); put_str(v); };
    auto kv_u32 = [&](const std::string & k, uint32_t v) { put_str(k); put_u32(4u); put_u32(v); };
    auto kv_f32 = [&](const std::string & k, float v) { put_str(k); put_u32(6u); put(&v, 4); };
    auto kv_str_arr = [&](const std::string & k, const std::vector<std::string> & vs) {
        put_str(k); put_u32(9u); put_u32(8u); put_u64(vs.size());
        for (const auto & s : vs) { put_str(s); }
    };

    put("GGUF", 4);
    put_u32(3u);
    put_u64(ts.size());
    put_u64(emit_relu_sqr ? 14u : 13u);
    kv_str("general.architecture", arch);
    kv_u32(arch + ".block_count", 1u);
    kv_u32(arch + ".embedding_length", static_cast<uint32_t>(ne));
    kv_u32(arch + ".feed_forward_length", static_cast<uint32_t>(nf));
    kv_u32(arch + ".context_length", 64u);
    kv_u32(arch + ".vocab_size", static_cast<uint32_t>(nv));
    kv_u32(arch + ".attention.head_count", static_cast<uint32_t>(nh));
    kv_u32(arch + ".attention.head_count_kv", static_cast<uint32_t>(hkv));
    kv_u32(arch + ".attention.key_length", static_cast<uint32_t>(hd));
    kv_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
    if (emit_relu_sqr) { kv_u32(arch + ".use_relu_sqr", 1u); }
    kv_str("tokenizer.ggml.model", "gpt2");
    std::vector<std::string> toks(static_cast<size_t>(nv));
    for (int64_t i = 0; i < nv; ++i) { toks[static_cast<size_t>(i)] = "t" + std::to_string(i); }
    kv_str_arr("tokenizer.ggml.tokens", toks);
    kv_str_arr("tokenizer.ggml.merges", {});

    uint64_t off = 0;
    for (const auto & t : ts) {
        put_str(t.name);
        put_u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) { put_u64(d); }
        put_u32(t.type);
        put_u64(off);
        off += (t.data.size() + 31u) & ~uint64_t(31u);
    }
    while ((buf.size() % 32u) != 0u) { buf.push_back(0u); }
    for (size_t i = 0; i < ts.size(); ++i) {
        size_t ncopy = ts[i].data.size();
        if (truncate_last && i + 1 == ts.size()) { ncopy = 16u; }
        put(ts[i].data.data(), ncopy);
        if (!truncate_last) {
            while ((buf.size() % 32u) != 0u) { buf.push_back(0u); }
        }
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

void test_bitnet_i2s_raw_gguf_e2e(const std::string & dir) {
    const std::string p = dir + "/bitnet_i2s_raw.gguf";
    write_raw_bitnet_i2s_gguf(p, 256, 256, true, false);

    // 1. NativeGgufModel::open transcodes type 36 -> GGML_TYPE_TQ2_0 while keeping F32 tensors mmap'd.
    std::unique_ptr<zwaan::native::NativeGgufModel> gm;
    auto gr = zwaan::native::NativeGgufModel::open(p, {}, gm);
    check(gr.ok() && gm != nullptr, "bitnet raw I2_S GGUF open: " + gr.message);
    if (!gm) { return; }
    const auto * qd = gm->find_tensor("blk.0.attn_q.weight");
    const auto * td = gm->find_tensor("token_embd.weight");
    check(qd && qd->quant.type_id == static_cast<int32_t>(GGML_TYPE_TQ2_0) && gm->is_tensor_transcoded(*qd),
          "bitnet raw I2_S transcoded to TQ2_0");
    check(td && td->quant.type_id == static_cast<int32_t>(GGML_TYPE_F32) && !gm->is_tensor_transcoded(*td),
          "bitnet F32 token_embd stays zero-copy mmap");
    uint64_t qhash = 0;
    check(qd && gm->tensor_content_hash64(*qd, qhash).ok() && qhash != 0, "bitnet transcoded hash64");
    gm.reset();

    // 2. Full C99 ABI E2E load + prefill + decode + replay on CPU (both "bitnet" and "bitnet-b1.58").
    run_c_abi_e2e(p, "bitnet_i2s_raw", 32, true);
    const std::string pb158 = dir + "/bitnet_b158_i2s.gguf";
    write_raw_bitnet_i2s_gguf(pb158, 256, 256, true, false, "bitnet-b1.58", false);
    run_c_abi_e2e(pb158, "bitnet_b158_i2s", 32, true);

    // 3. Also verify 4-byte unpadded trailing scale I2_S layout opens cleanly.
    const std::string p4 = dir + "/bitnet_i2s_tail4.gguf";
    write_raw_bitnet_i2s_gguf(p4, 256, 256, false, false);
    check(zwaan::native::NativeGgufModel::open(p4, {}, gm).ok() && gm != nullptr, "bitnet I2_S 4-byte tail open");
    gm.reset();

    // 4. Negative controls: ne[0]=128 (not %256) and truncated I2_S payload fail closed.
    const std::string p128 = dir + "/bitnet_i2s_128.gguf";
    write_raw_bitnet_i2s_gguf(p128, 128, 256, true, false);
    check(!zwaan::native::NativeGgufModel::open(p128, {}, gm).ok(), "bitnet I2_S rejects ne[0]=128");
    const std::string ptrunc = dir + "/bitnet_i2s_trunc.gguf";
    write_raw_bitnet_i2s_gguf(ptrunc, 256, 256, true, true);
    check(!zwaan::native::NativeGgufModel::open(ptrunc, {}, gm).ok(), "bitnet I2_S rejects truncated payload");
}

void run_negative_controls(const std::string & dir) {
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    zwaan_engine_t * eng = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK, "neg engine_create");
    zwaan_model_params_t mp = zwaan_model_default_params(); mp.n_gpu_layers = 0;

    auto expect_fail = [&](const std::string & p, const std::string & lbl) {
        zwaan_model_t * m = nullptr;
        const zwaan_status_t st = zwaan_model_load(eng, p.c_str(), &mp, &m);
        check(st != ZWAAN_STATUS_OK && m == nullptr, "neg rejected: " + lbl);
        if (m) { zwaan_model_free(m); }
    };

    { GgufBuilder b; b.set_common("lfm3", 2, 32, 24);
      gguf_set_val_u32(b.g, "lfm3.feed_forward_length", 64);
      gguf_set_val_u32(b.g, "lfm3.shortconv.l_cache", 1);
      const std::string p = dir + "/bad_lfm3.gguf"; b.write(p); expect_fail(p, "lfm3 l_cache<2"); }

    { GgufBuilder b; b.set_common("inkling2_loop", 6, 32, 24);
      gguf_set_val_u32(b.g, "inkling2_loop.attn_res_block_size", 2);
      gguf_set_val_u32(b.g, "inkling2_loop.loop.start", 1);
      gguf_set_val_u32(b.g, "inkling2_loop.loop.end", 4);
      gguf_set_val_u32(b.g, "inkling2_loop.loop.count", 2);
      gguf_set_val_u32(b.g, "inkling2_loop.loop.gate_rank", 8);
      const std::string p = dir + "/bad_inkloop.gguf"; b.write(p); expect_fail(p, "inkling2_loop unaligned loop.start"); }

    { GgufBuilder b; b.set_common("kimi-k31", 2, 32, 24);
      gguf_set_val_u32(b.g, "kimi-k31.attention.head_count", 4);
      gguf_set_val_u32(b.g, "kimi-k31.ssm.conv_kernel", 3);
      gguf_set_val_u32(b.g, "kimi-k31.kda.head_dim", 8);
      gguf_set_val_u32(b.g, "kimi-k31.attention.kv_lora_rank", 16);
      gguf_set_val_u32(b.g, "kimi-k31.attention.key_length_mla", 16);
      gguf_set_val_u32(b.g, "kimi-k31.attention.value_length_mla", 8);
      gguf_set_val_u32(b.g, "kimi-k31.attention.indexer.head_count", 2);
      gguf_set_val_u32(b.g, "kimi-k31.attention.indexer.key_length", 8);
      gguf_set_val_u32(b.g, "kimi-k31.attention.indexer.top_k", 2);
      const std::string p = dir + "/bad_k31.gguf"; b.write(p); expect_fail(p, "kimi-k31 missing q_lora_rank"); }

    { GgufBuilder b; b.set_common("minimax-01", 2, 32, 24);
      const std::string p = dir + "/bad_mm01.gguf"; b.write(p); expect_fail(p, "minimax-01 missing head_count"); }

    zwaan_engine_free(eng);
}

void test_parity_trace_tok0_and_ec_env(const std::string & dir) {
    const std::string mp = dir + "/minimaxm1.gguf";
    const std::string logp = dir + "/trace_tok0.log";
    setenv("ZWAAN_PARITY_TRACE_LAYERS", "1", 1);
    setenv("ZWAAN_EXPERT_CACHE_MODE", "lfu", 1);
    setenv("ZWAAN_EXPERT_CACHE_SLOTS", "128", 1);

    zwaan_engine_params_t ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    zwaan_model_t * mdl = nullptr;
    zwaan_context_t * ctx = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng, "trace_tok0 engine_create");
    zwaan_model_params_t mpars = zwaan_model_default_params(); mpars.n_gpu_layers = 0;
    check(eng && zwaan_model_load(eng, mp.c_str(), &mpars, &mdl) == ZWAAN_STATUS_OK && mdl, "trace_tok0 model_load");
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 32; cp.n_batch = 16; cp.n_ubatch = 16; cp.n_seq_max = 1; cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.kv_offload = false; cp.flash_attn = false; cp.kv_type_k = ZWAAN_KV_DTYPE_F32; cp.kv_type_v = ZWAAN_KV_DTYPE_F32;
    check(mdl && zwaan_context_create(mdl, &cp, &ctx) == ZWAAN_STATUS_OK && ctx, "trace_tok0 ctx_create with EC env on CPU");

    if (ctx) {
        std::fflush(stderr);
        const int saved_fd = dup(STDERR_FILENO);
        FILE * tf = std::fopen(logp.c_str(), "w");
        if (tf) { dup2(fileno(tf), STDERR_FILENO); }
        const zwaan_token_t pr[2] = {1, 2};
        const zwaan_token_t bt[3] = {3, 4, 5};
        const zwaan_pos_t bp[3] = {2, 3, 4};
        const zwaan_seq_id_t bs[3] = {0, 0, 0};
        const uint8_t bm[3] = {1, 1, 1};
        check(zwaan_eval_prefill(ctx, 0, pr, 2, 0, true) == ZWAAN_STATUS_OK, "trace_tok0 prefill L1");
        check(zwaan_eval_decode(ctx, 0, bt[0], 2, true) == ZWAAN_STATUS_OK, "trace_tok0 decode L=1");
        check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK, "trace_tok0 reset");
        check(zwaan_eval_prefill(ctx, 0, pr, 2, 0, true) == ZWAAN_STATUS_OK, "trace_tok0 prefill L3");
        zwaan_batch_view_t bv{sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, bt, bp, bs, bm, 3};
        check(zwaan_eval_batch(ctx, &bv) == ZWAAN_STATUS_OK, "trace_tok0 batch L=3");
        std::fflush(stderr);
        if (saved_fd >= 0) { dup2(saved_fd, STDERR_FILENO); close(saved_fd); }
        if (tf) { std::fclose(tf); }

        auto parse_arr = [](const std::string & line, const std::string & key, std::vector<double> & out) -> bool {
            out.clear();
            const size_t p = line.find(key);
            if (p == std::string::npos) { return false; }
            const size_t e = line.find(']', p + key.size());
            if (e == std::string::npos) { return false; }
            const char * cur = line.c_str() + p + key.size();
            const char * end = line.c_str() + e;
            while (cur < end) {
                if (*cur == ',' || *cur == ' ') { ++cur; continue; }
                char * next = nullptr;
                const double v = std::strtod(cur, &next);
                if (next == cur) { break; }
                out.push_back(v);
                cur = next;
            }
            return true;
        };
        auto extract_trace = [&](const std::string & path, int want_nt, int want_il,
                                 double & out_l2, double & out_max, bool & has_tok0,
                                 std::vector<double> & topk, std::vector<double> & topw) -> bool {
            FILE * f = std::fopen(path.c_str(), "r"); if (!f) { return false; }
            char line[1024];
            const std::string needle = "\"nt\":" + std::to_string(want_nt) + ",\"tok_idx\":0,\"il\":" + std::to_string(want_il) + ",";
            bool found = false;
            while (std::fgets(line, sizeof(line), f)) {
                std::string s(line);
                if (s.find("\"layer_trace\"") != std::string::npos && s.find(needle) != std::string::npos) {
                    has_tok0 = true;
                    const size_t p1 = s.find("\"out_l2\":");
                    const size_t p2 = s.find("\"out_max_abs\":");
                    if (p1 != std::string::npos && p2 != std::string::npos) {
                        out_l2 = std::atof(s.c_str() + p1 + 9);
                        out_max = std::atof(s.c_str() + p2 + 14);
                        found = parse_arr(s, "\"topk\":[", topk) && parse_arr(s, "\"topw\":[", topw);
                    }
                }
            }
            std::fclose(f);
            return found;
        };
        double l2_1_0 = 0, mx_1_0 = 0, l2_3_0 = 0, mx_3_0 = 0, l2_1_1 = 0, mx_1_1 = 0;
        bool t1 = false, t3 = false, t11 = false;
        std::vector<double> tk1, tw1, tk3, tw3, tk11, tw11;
        check(extract_trace(logp, 1, 0, l2_1_0, mx_1_0, t1, tk1, tw1) &&
              extract_trace(logp, 3, 0, l2_3_0, mx_3_0, t3, tk3, tw3) && t1 && t3,
              "trace_tok0 emits tok_idx:0 for nt=1 and nt=3");
        check(tw1.size() == tk1.size() && tk3 == tk1 && tw3.size() == tk3.size(),
              "trace_tok0 topk and topw lengths match");
        bool tw_match = (tw1.size() == tw3.size());
        for (size_t j = 0; tw_match && j < tw1.size(); ++j) {
            tw_match = (std::fabs(tw1[j] - tw3[j]) < 1e-4);
        }
        check(tw_match, "trace_tok0 il=0 topw weights match between L=1 and L=3");
        check(std::fabs(l2_1_0 - l2_3_0) < 1e-4 && std::fabs(mx_1_0 - mx_3_0) < 1e-4,
              "trace_tok0 il=0 out_l2/out_max_abs match between L=1 and L=3");
        check(extract_trace(logp, 1, 1, l2_1_1, mx_1_1, t11, tk11, tw11) && std::fabs(l2_1_0 - l2_1_1) > 1e-4,
              "trace_tok0 il=0 and il=1 are distinct (non-aliased)");
        zwaan_context_free(ctx);
    }
    if (mdl) { zwaan_model_free(mdl); }
    if (eng) { zwaan_engine_free(eng); }
    unsetenv("ZWAAN_PARITY_TRACE_LAYERS");
    unsetenv("ZWAAN_EXPERT_CACHE_MODE");
    unsetenv("ZWAAN_EXPERT_CACHE_SLOTS");
}

} // namespace

int main() {
    test_relpos();
    test_bitnet_i2s();

    std::string tmpl = (std::filesystem::temp_directory_path() / "zwaan_dsub4_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back('\0');
    char * d = mkdtemp(buf.data());
    if (!d) { std::fprintf(stderr, "[FAIL] mkdtemp\n"); return 1; }
    const std::string dir(d);

    { const std::string p = dir + "/lfm3.gguf"; write_lfm3_gguf(p); run_c_abi_e2e(p, "lfm3", 24); }
    { const std::string p = dir + "/minimax01.gguf"; write_lightning_gguf(p, "minimax-01", false); run_c_abi_e2e(p, "minimax-01", 24); }
    { const std::string p = dir + "/minimaxm1.gguf"; write_lightning_gguf(p, "minimax-m1", true); run_c_abi_e2e(p, "minimax-m1", 24); }
    test_parity_trace_tok0_and_ec_env(dir);
    { const std::string p = dir + "/inkling2.gguf"; write_inkling_gguf(p, false); run_c_abi_e2e(p, "inkling2", 20); }
    { const std::string p = dir + "/inkling2_loop.gguf"; write_inkling_gguf(p, true); run_c_abi_e2e(p, "inkling2_loop", 20); }
    { const std::string p = dir + "/kimi_linear.gguf"; write_kimi_gguf(p, "kimi-linear"); run_c_abi_e2e(p, "kimi-linear", 24); }
    { const std::string p = dir + "/kimi_k3.gguf"; write_kimi_gguf(p, "kimi-k3"); run_c_abi_e2e(p, "kimi-k3", 24); }
    { const std::string p = dir + "/kimi_k31.gguf"; write_kimi_gguf(p, "kimi-k31"); run_c_abi_e2e(p, "kimi-k31", 24); }
    test_bitnet_i2s_raw_gguf_e2e(dir);

    run_negative_controls(dir);

    std::error_code ec; std::filesystem::remove_all(dir, ec);
    std::printf("[z10f_dsub4_internal] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
