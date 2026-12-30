// Zwaan Track C3 Verification Suite:
//   - C3a: qwen4exp batched-verify (n=4) vs single-token decode (n=1) parity across
//          DeltaNet + QSA pool boundaries and post-rollback replay (paged_kv={false,true}).
//   - HiddenTapId (-1 ResultNorm, -2 HyperConnResidual, -3 PreNormFinal, disabled zero-overhead).
//   - C3c: NativeMtpExecutor for SharedHead (n_nextn_layers=2, dense, ZwaanBufferPool reuse,
//          rollback/reset replay, admission reject, missing tensor fail-closed) and
//          Qwen4HyperConn (real captured -2 res_hc fed into MoE blk.4 MTP, mtp_vram_bytes==0,
//          trunk isolation, rollback/reset replay, multi-seq isolation).

#include "zwaan_arch_desc.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_spec_mtp.h"
#include "ggml.h"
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
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        std::printf("[FAIL] %s\n", msg.c_str());
    }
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

bool finite_nz(const float * a, size_t n) {
    bool nz = false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i])) { return false; }
        if (std::fabs(a[i]) > 1e-8f) { nz = true; }
    }
    return nz;
}

int32_t argmax_f32(const float * a, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (a[i] > a[best]) { best = i; }
    }
    return best;
}

struct DetRng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    float next_f32(float amp = 0.12f) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const uint64_t v = s * 2685821657736338717ULL;
        const float u = static_cast<float>(v >> 40) / static_cast<float>(1ULL << 24);
        return (u * 2.0f - 1.0f) * amp;
    }
};

void add_tok_meta(gguf_context * gc, int64_t n_vocab) {
    std::vector<std::string> toks;
    std::vector<const char *> ptrs;
    std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
    std::vector<int32_t> ttypes(static_cast<size_t>(n_vocab), 1);
    for (int64_t i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
    for (const auto & s : toks) { ptrs.push_back(s.c_str()); }
    gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", ptrs.data(), static_cast<size_t>(n_vocab));
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), static_cast<size_t>(n_vocab));
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), static_cast<size_t>(n_vocab));
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gc, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_bool(gc, "tokenizer.ggml.add_bos_token", false);
}

struct TensorBuilder {
    gguf_context * gc = nullptr;
    ggml_context * tc = nullptr;
    DetRng         rng;

    TensorBuilder() {
        gc = gguf_init_empty();
        tc = ggml_init({64ULL << 20, nullptr, false});
    }
    ~TensorBuilder() {
        if (tc) { ggml_free(tc); }
        if (gc) { gguf_free(gc); }
    }
    void add(const std::string & name, std::vector<int64_t> ne, float amp = 0.1f, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1)      { t = ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0]); }
        else if (ne.size() == 2) { t = ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]); }
        else                     { t = ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]); }
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = is_fill ? fill : rng.next_f32(amp); }
        gguf_add_tensor(gc, t);
    }
    void write(const std::string & path) { gguf_write_to_file(gc, path.c_str(), false); }
};

std::string write_qwen4_mtp_fixture(const std::string & path, bool omit_eh_proj = false, float mtp_scale = 1.0f) {
    TensorBuilder b;
    const int64_t n_embd = 64, n_head = 4, n_kv = 2, hd = 16, n_vocab = 64, n_ff = 128;
    const int64_t n_trunk = 4, n_nextn = 1, n_total = n_trunk + n_nextn;
    const int64_t hc = 4, hc_lr = 16, n_exp = 4, n_used = 2, n_ff_exp = 32;
    const int64_t idx_nh = 4, idx_dim = 16, top_k = 16, kpool = 4;
    const int64_t ssm_k = 4, ssm_d = 16, ssm_nv = 2, ssm_nk = 2;
    const int64_t key_dim = ssm_d * ssm_nk, val_dim = ssm_d * ssm_nv, conv_dim = 2 * key_dim + val_dim;

    gguf_set_val_str(b.gc, "general.architecture", "qwen4exp");
    gguf_set_val_str(b.gc, "general.name", "tiny-qwen4-mtp");
    gguf_set_val_u32(b.gc, "qwen4exp.block_count", n_total);
    gguf_set_val_u32(b.gc, "qwen4exp.nextn_predict_layers", n_nextn);
    gguf_set_val_u32(b.gc, "qwen4exp.context_length", 64);
    gguf_set_val_u32(b.gc, "qwen4exp.embedding_length", n_embd);
    gguf_set_val_u32(b.gc, "qwen4exp.feed_forward_length", n_ff);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.head_count", n_head);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.head_count_kv", n_kv);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.key_length", hd);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.value_length", hd);
    gguf_set_val_f32(b.gc, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.gc, "qwen4exp.rope.freq_base", 10000.0f);
    gguf_set_val_u32(b.gc, "qwen4exp.rope.dimension_count", hd);
    const uint32_t rsec[4] = {4, 4, 0, 0};
    gguf_set_arr_data(b.gc, "qwen4exp.rope.dimension_sections", GGUF_TYPE_UINT32, rsec, 4);
    gguf_set_val_u32(b.gc, "qwen4exp.vocab_size", n_vocab);
    gguf_set_val_u32(b.gc, "qwen4exp.expert_count", n_exp);
    gguf_set_val_u32(b.gc, "qwen4exp.expert_used_count", n_used);
    gguf_set_val_u32(b.gc, "qwen4exp.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(b.gc, "qwen4exp.expert_shared_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.conv_kernel", ssm_k);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.inner_size", val_dim);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.state_size", ssm_d);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.time_step_rank", ssm_nv);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.group_count", ssm_nk);
    gguf_set_val_u32(b.gc, "qwen4exp.full_attention_interval", 4);
    const int8_t rflags[4] = {1, 1, 1, 0};
    gguf_set_arr_data(b.gc, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, rflags, 4);
    gguf_set_val_u32(b.gc, "qwen4exp.hyper_connection.count", hc);
    gguf_set_val_u32(b.gc, "qwen4exp.hyper_connection.low_rank", hc_lr);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.indexer.head_count", idx_nh);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.indexer.key_length", idx_dim);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.indexer.top_k", top_k);
    const int32_t cr[4] = {0, 0, 0, kpool};
    gguf_set_arr_data(b.gc, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, cr, 4);
    add_tok_meta(b.gc, n_vocab);

    b.add("token_embd.weight", {n_embd, n_vocab}, 0.25f);
    b.add("output.weight", {n_embd, n_vocab}, 0.15f);
    b.add("output_hc_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
    b.add("output_hc_down.weight", {n_embd * hc, hc_lr}, 0.08f);
    b.add("output_hc_up.weight", {hc_lr, n_embd * hc}, 0.08f);

    for (int64_t il = 0; il < n_total; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const float sc = (il >= n_trunk) ? mtp_scale : 1.0f;
        b.add(p + "hc_attn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        b.add(p + "hc_attn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f * sc);
        b.add(p + "hc_attn_up.weight", {hc_lr, n_embd * hc}, 0.08f * sc);
        b.add(p + "hc_ffn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        b.add(p + "hc_ffn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f * sc);
        b.add(p + "hc_ffn_up.weight", {hc_lr, n_embd * hc}, 0.08f * sc);
        if (il < 3) {
            b.add(p + "attn_qkv_gate.weight", {n_embd, conv_dim + val_dim}, 0.08f);
            b.add(p + "ssm_conv1d.weight", {ssm_k, conv_dim}, 0.1f);
            b.add(p + "ssm_dt.bias", {ssm_nv}, 0.1f);
            b.add(p + "ssm_a", {ssm_nv}, 0.0f, -0.5f, true);
            b.add(p + "ssm_beta_alpha.weight", {n_embd, 2 * ssm_nv}, 0.08f);
            b.add(p + "ssm_norm.weight", {ssm_d}, 0.0f, 1.0f, true);
            b.add(p + "ssm_out.weight", {val_dim, n_embd}, 0.08f);
        } else {
            b.add(p + "attn_q.weight", {n_embd, n_head * hd * 2}, 0.08f * sc);
            b.add(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.08f * sc);
            b.add(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.08f * sc);
            b.add(p + "attn_output.weight", {n_head * hd, n_embd}, 0.08f * sc);
            b.add(p + "attn_q_norm.weight", {hd}, 0.0f, 1.0f, true);
            b.add(p + "attn_k_norm.weight", {hd}, 0.0f, 1.0f, true);
            if (il == 3) {
                b.add(p + "indexer.q_proj.weight", {n_embd, idx_nh * idx_dim}, 0.12f);
                b.add(p + "indexer.k_proj.weight", {n_embd, idx_dim}, 0.12f);
                b.add(p + "indexer.q_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
                b.add(p + "indexer.k_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
            }
        }
        if (il >= n_trunk) {
            b.add(p + "nextn.enorm.weight", {n_embd}, 0.0f, 1.0f, true);
            b.add(p + "nextn.hnorm.weight", {n_embd, hc}, 0.0f, 1.0f, true);
            if (!omit_eh_proj) {
                b.add(p + "nextn.eh_proj.weight", {2 * n_embd, n_embd}, 0.08f * sc);
            }
            b.add(p + "nextn.hc_head_norm.weight", {n_embd, hc}, 0.0f, 1.0f, true);
            b.add(p + "nextn.hc_head_down.weight", {n_embd * hc, hc_lr}, 0.08f * sc);
            b.add(p + "nextn.hc_head_up.weight", {hc_lr, n_embd * hc}, 0.08f * sc);
        }
        b.add(p + "ffn_gate_inp.weight", {n_embd, n_exp}, 0.12f * sc);
        b.add(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f * sc);
        b.add(p + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f * sc);
        b.add(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_exp}, 0.08f * sc);
        b.add(p + "ffn_gate_shexp.weight", {n_embd, n_ff_exp}, 0.08f * sc);
        b.add(p + "ffn_up_shexp.weight", {n_embd, n_ff_exp}, 0.08f * sc);
        b.add(p + "ffn_down_shexp.weight", {n_ff_exp, n_embd}, 0.08f * sc);
        b.add(p + "ffn_gate_inp_shexp.weight", {n_embd}, 0.08f * sc);
    }
    b.write(path);
    return path;
}

std::string write_qwen3_shared_mtp_fixture(const std::string & path, int64_t n_nextn, bool omit_eh_proj = false) {
    TensorBuilder b;
    const int64_t n_embd = 32, n_head = 4, n_kv = 2, hd = 8, n_vocab = 32, n_ff = 64;
    const int64_t n_trunk = 2, n_total = n_trunk + n_nextn;
    gguf_set_val_str(b.gc, "general.architecture", "qwen3");
    gguf_set_val_u32(b.gc, "qwen3.block_count", static_cast<uint32_t>(n_total));
    if (n_nextn > 0) {
        gguf_set_val_u32(b.gc, "qwen3.nextn_predict_layers", static_cast<uint32_t>(n_nextn));
    }
    gguf_set_val_u32(b.gc, "qwen3.context_length", 64);
    gguf_set_val_u32(b.gc, "qwen3.embedding_length", n_embd);
    gguf_set_val_u32(b.gc, "qwen3.feed_forward_length", n_ff);
    gguf_set_val_u32(b.gc, "qwen3.attention.head_count", n_head);
    gguf_set_val_u32(b.gc, "qwen3.attention.head_count_kv", n_kv);
    gguf_set_val_u32(b.gc, "qwen3.attention.key_length", hd);
    gguf_set_val_u32(b.gc, "qwen3.attention.value_length", hd);
    gguf_set_val_f32(b.gc, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.gc, "qwen3.rope.freq_base", 10000.0f);
    gguf_set_val_u32(b.gc, "qwen3.vocab_size", n_vocab);
    add_tok_meta(b.gc, n_vocab);

    b.add("token_embd.weight", {n_embd, n_vocab}, 0.25f);
    b.add("output_norm.weight", {n_embd}, 0.0f, 1.0f, true);
    b.add("output.weight", {n_embd, n_vocab}, 0.15f);

    for (int64_t il = 0; il < n_total; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add(p + "attn_norm.weight", {n_embd}, 0.0f, 1.0f, true);
        b.add(p + "attn_q.weight", {n_embd, n_head * hd}, 0.1f);
        b.add(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.1f);
        b.add(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.1f);
        b.add(p + "attn_output.weight", {n_head * hd, n_embd}, 0.1f);
        b.add(p + "attn_q_norm.weight", {hd}, 0.0f, 1.0f, true);
        b.add(p + "attn_k_norm.weight", {hd}, 0.0f, 1.0f, true);
        b.add(p + "ffn_norm.weight", {n_embd}, 0.0f, 1.0f, true);
        b.add(p + "ffn_gate.weight", {n_embd, n_ff}, 0.1f);
        b.add(p + "ffn_up.weight", {n_embd, n_ff}, 0.1f);
        b.add(p + "ffn_down.weight", {n_ff, n_embd}, 0.1f);
        if (il >= n_trunk) {
            b.add(p + "nextn.enorm.weight", {n_embd}, 0.0f, 1.0f, true);
            b.add(p + "nextn.hnorm.weight", {n_embd}, 0.0f, 1.0f, true);
            if (!omit_eh_proj) {
                b.add(p + "nextn.eh_proj.weight", {2 * n_embd, n_embd}, 0.1f);
            }
            b.add(p + "nextn.shared_head_norm.weight", {n_embd}, 0.0f, 1.0f, true);
            b.add(p + "nextn.shared_head_head.weight", {n_embd, n_vocab}, 0.15f);
        }
    }
    b.write(path);
    return path;
}

void test_c3a_qwen4_verify_parity(const std::string & model_path, bool paged_kv, bool flash_attn) {
    const std::string tag = std::string(paged_kv ? "paged" : "contig") + (flash_attn ? "_fa" : "_std");
    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = 0;
    auto mr = NativeWeightModel::load(model_path, wopt, wm);
    check(mr.ok && wm != nullptr, "c3a load " + tag + ": " + mr.error);
    if (!wm) { return; }
    check(wm->arch().n_layers == 4, "c3a trunk_layers==4 excludes blk.4 MTP " + tag);

    Qwen2ContextConfig rc{};
    rc.n_ctx = 64;
    rc.n_ubatch = 16;
    rc.n_seq_max = 2;
    rc.n_threads = 2;
    rc.n_threads_batch = 2;
    rc.paged_kv = paged_kv;
    rc.attn_dispatch = flash_attn ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;
    std::unique_ptr<Qwen2Runner> runner;
    auto cr = Qwen2Runner::create(*wm, rc, runner);
    check(cr.ok() && runner != nullptr, "c3a create " + tag + ": " + cr.error);
    if (!runner) { return; }

    const int32_t n_vocab = runner->vocab_size();
    const std::vector<int32_t> prefill = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59};
    check(runner->eval_seq_tokens(0, prefill.data(), static_cast<int32_t>(prefill.size()), 0, true).ok(),
          "c3a prefill(16) " + tag);

    float global_max_abs = 0.0f;
    float global_rb_max_abs = 0.0f;
    for (int32_t pos = 16; pos <= 22; ++pos) {
        const int32_t tok = (pos * 7 + 3) % n_vocab;
        const int32_t d0 = (pos * 5 + 1) % n_vocab;
        const int32_t d1 = (pos * 11 + 2) % n_vocab;
        const int32_t d2 = (pos * 13 + 4) % n_vocab;

        RecurrentStateSnapshot snap{};
        std::string serr;
        check(runner->save_recurrent_snapshot(0, snap, &serr) == RecurrentStatus::Ok,
              "c3a save snap pos=" + std::to_string(pos) + " " + tag);

        // Reference: single-token decode (n=1) at `pos`.
        auto r1 = runner->eval_seq_tokens(0, &tok, 1, pos, true);
        check(r1.ok(), "c3a n=1 pos=" + std::to_string(pos) + " " + tag);
        std::vector<float> ref(runner->logits_data(0), runner->logits_data(0) + n_vocab);

        // Roll back to `pos`, run batched verify (n=4: [tok, d0, d1, d2]) and compare j=0.
        check(runner->rollback_seq_with_recurrent_snapshot(0, pos, snap).ok(),
              "c3a rollback1 pos=" + std::to_string(pos) + " " + tag);
        const int32_t btoks[4] = {tok, d0, d1, d2};
        const int32_t bpos[4]  = {pos, pos + 1, pos + 2, pos + 3};
        const int32_t bseq[4]  = {0, 0, 0, 0};
        const uint8_t bout[4]  = {1, 1, 1, 1};
        auto r4 = runner->eval_batch(btoks, bpos, bseq, bout, 4);
        check(r4.ok(), "c3a n=4 pos=" + std::to_string(pos) + " " + tag + ": " + r4.error);
        const float * b0 = runner->logits_data(0);
        check(b0 != nullptr && finite_nz(b0, static_cast<size_t>(n_vocab)),
              "c3a n=4 logits[0] finite pos=" + std::to_string(pos) + " " + tag);
        const float diff = b0 ? max_abs_diff(ref.data(), b0, static_cast<size_t>(n_vocab))
                              : std::numeric_limits<float>::infinity();
        global_max_abs = std::max(global_max_abs, diff);
        check(diff <= 1e-4f && argmax_f32(ref.data(), n_vocab) == argmax_f32(b0, n_vocab),
              "c3a parity n=1 vs n=4[0] pos=" + std::to_string(pos) + " " + tag + " diff=" + std::to_string(diff));

        // Roll back again and replay single token `tok` to verify post-verify state recovery.
        check(runner->rollback_seq_with_recurrent_snapshot(0, pos, snap).ok(),
              "c3a rollback2 pos=" + std::to_string(pos) + " " + tag);
        auto rr = runner->eval_seq_tokens(0, &tok, 1, pos, true);
        check(rr.ok(), "c3a replay pos=" + std::to_string(pos) + " " + tag);
        const float rdiff = max_abs_diff(ref.data(), runner->logits_data(0), static_cast<size_t>(n_vocab));
        global_rb_max_abs = std::max(global_rb_max_abs, rdiff);
        check(rdiff <= 1e-5f, "c3a post-rb replay pos=" + std::to_string(pos) + " " + tag + " rdiff=" + std::to_string(rdiff));
    }
    std::printf("[c3a_%s] max_abs_n1_vs_n4=%.9g max_abs_post_rb=%.9g\n", tag.c_str(), global_max_abs, global_rb_max_abs);
}

void test_shared_head_mtp_and_hidden_taps(const std::string & dir) {
    const std::string p_no_mtp = write_qwen3_shared_mtp_fixture(dir + "/qwen3_no_mtp.gguf", 0);
    const std::string p_bad    = write_qwen3_shared_mtp_fixture(dir + "/qwen3_bad_mtp.gguf", 1, true);
    const std::string p_ok     = write_qwen3_shared_mtp_fixture(dir + "/qwen3_mtp2.gguf", 2);

    // 1. Verify nextn_predict_layers=0 fails closed.
    {
        std::unique_ptr<NativeGgufModel> g;
        check(NativeGgufModel::open(p_no_mtp, {}, g).ok() && g, "shared no_mtp open");
        ModelArchDesc desc{};
        check(extract_and_validate_arch(*g, desc).ok, "shared no_mtp arch");
        ZwaanBufferPool pool;
        std::unique_ptr<spec::NativeMtpExecutor> mtp;
        std::string err;
        check(spec::NativeMtpExecutor::load(*g, desc, {}, pool, mtp, err) == spec::MtpStatus::Unsupported,
              "shared no_mtp rejected as Unsupported");
    }

    // 2. Verify missing nextn.eh_proj.weight fails closed.
    {
        std::unique_ptr<NativeGgufModel> g;
        check(NativeGgufModel::open(p_bad, {}, g).ok() && g, "shared bad_mtp open");
        ModelArchDesc desc{};
        check(extract_and_validate_arch(*g, desc).ok, "shared bad_mtp arch");
        ZwaanBufferPool pool;
        std::unique_ptr<spec::NativeMtpExecutor> mtp;
        std::string err;
        check(spec::NativeMtpExecutor::load(*g, desc, {}, pool, mtp, err) == spec::MtpStatus::InvalidArgument &&
              err.find("eh_proj") != std::string::npos,
              "shared missing eh_proj fail-closed: " + err);
    }

    // 3. Valid 2-layer SharedHead MTP + PreNormFinal (-3) tap from Qwen2Runner + pool reuse + admission reject.
    std::unique_ptr<NativeGgufModel> g;
    check(NativeGgufModel::open(p_ok, {}, g).ok() && g, "shared mtp2 open");
    ModelArchDesc desc{};
    check(extract_and_validate_arch(*g, desc).ok && desc.n_layers == 2, "shared mtp2 trunk_layers==2");

    // Admission rejection check.
    {
        ZwaanBufferPool pool;
        spec::MtpConfig mcfg{};
        mcfg.n_ctx = 32;
        mcfg.max_mtp_ram_bytes = 16;
        std::unique_ptr<spec::NativeMtpExecutor> mtp;
        std::string err;
        check(spec::NativeMtpExecutor::load(*g, desc, mcfg, pool, mtp, err) == spec::MtpStatus::AdmissionRejected,
              "shared mtp2 admission reject tiny RAM budget");
    }

    // Capture PreNormFinal (-3) and ResultNorm (-1) from non-HC Qwen2Runner.
    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = 0;
    check(NativeWeightModel::load(p_ok, wopt, wm).ok && wm, "shared mtp2 weight load");
    Qwen2ContextConfig rc{};
    rc.n_ctx = 32; rc.n_ubatch = 8; rc.n_seq_max = 2; rc.n_threads = 2;
    std::unique_ptr<Qwen2Runner> runner;
    check(Qwen2Runner::create(*wm, rc, runner).ok() && runner, "shared mtp2 runner create");
    check(runner->hidden_capture_buffer_bytes() == 0, "hidden capture disabled uses 0 bytes");

    runner->set_hidden_capture_layers({
        static_cast<int32_t>(Qwen2Runner::HiddenTapId::ResultNorm),
        static_cast<int32_t>(Qwen2Runner::HiddenTapId::PreNormFinal),
    });
    const int32_t prompt[3] = {1, 5, 9};
    check(runner->eval_seq_tokens(0, prompt, 3, 0, true).ok(), "shared mtp2 prompt eval");
    int32_t ne1 = 0, nt1 = 0, ne3 = 0, nt3 = 0;
    const float * h_norm = runner->captured_hidden(static_cast<int32_t>(Qwen2Runner::HiddenTapId::ResultNorm), ne1, nt1);
    const float * h_pre  = runner->captured_hidden(static_cast<int32_t>(Qwen2Runner::HiddenTapId::PreNormFinal), ne3, nt3);
    check(h_norm != nullptr && ne1 == desc.n_embd && nt1 == 3 && runner->n_outputs() == 1 &&
              finite_nz(h_norm, static_cast<size_t>(ne1 * nt1)),
          "ResultNorm (-1) captured full prompt rows (nt=3) on qwen3");
    check(h_pre != nullptr && ne3 == desc.n_embd && nt3 == 3 && runner->n_outputs() == 1 &&
              finite_nz(h_pre, static_cast<size_t>(ne3 * nt3)),
          "PreNormFinal (-3) captured full prompt rows (nt=3) on qwen3");
    const std::vector<float> h_vec(
        h_pre + static_cast<size_t>(nt3 - 1) * static_cast<size_t>(ne3),
        h_pre + static_cast<size_t>(nt3) * static_cast<size_t>(ne3));
    const int32_t dec_tok = 7;
    check(runner->eval_seq_tokens(0, &dec_tok, 1, 3, true).ok(), "shared mtp2 1-tok decode eval");
    int32_t ned = 0, ntd = 0;
    const float * h_dec = runner->captured_hidden(static_cast<int32_t>(Qwen2Runner::HiddenTapId::PreNormFinal), ned, ntd);
    check(h_dec != nullptr && ned == desc.n_embd && ntd == 1 && finite_nz(h_dec, static_cast<size_t>(ned)),
          "PreNormFinal (-3) captured single row (nt=1) on 1-token decode");

    {
        ZwaanBufferPool pool;
        spec::MtpConfig mcfg{};
        mcfg.n_ctx = 32; mcfg.n_seq_max = 2; mcfg.n_threads = 2;
        std::unique_ptr<spec::NativeMtpExecutor> mtp;
        std::string err;
        check(spec::NativeMtpExecutor::load(*g, desc, mcfg, pool, mtp, err) == spec::MtpStatus::Ok && mtp,
              "shared mtp2 load: " + err);
        const auto & mi = mtp->info();
        check(mi.layout_kind == spec::MtpLayoutKind::SharedHead &&
              mi.trunk_layers == 2 && mi.n_nextn_layers == 2 &&
              mi.mtp_vram_bytes == 0 && mi.mtp_weight_bytes > 0 && !mi.has_moe_mtp,
              "shared mtp2 metadata invariants");

        const int32_t tok0 = 12, pos0 = 3;
        std::vector<float> lg0(static_cast<size_t>(mi.n_vocab), 0.0f);
        std::vector<float> h1(static_cast<size_t>(mi.n_embd), 0.0f);
        check(mtp->draft_step(0, 0, &tok0, &pos0, 1, h_vec.data(), ne3, lg0.data(), lg0.size(), h1.data(), h1.size(), err) == spec::MtpStatus::Ok,
              "shared draft_step off=0: " + err);
        check(finite_nz(lg0.data(), lg0.size()) && finite_nz(h1.data(), h1.size()), "shared off=0 finite nz");

        const int32_t tok1 = argmax_f32(lg0.data(), mi.n_vocab), pos1 = 4;
        std::vector<float> lg1(static_cast<size_t>(mi.n_vocab), 0.0f);
        check(mtp->draft_step(0, 1, &tok1, &pos1, 1, h1.data(), mi.n_embd, lg1.data(), lg1.size(), nullptr, 0, err) == spec::MtpStatus::Ok,
              "shared draft_step off=1: " + err);
        check(finite_nz(lg1.data(), lg1.size()), "shared off=1 finite nz");
        check(pool.stats().pool_hits >= 1, "shared mtp2 reused ZwaanBufferPool TempExecHost");

        // Rollback + replay parity + draft_chain(k=2) agreement.
        check(mtp->rollback_seq(0, 3) == spec::MtpStatus::Ok && mtp->seq_pos_max(0) == 2, "shared rollback_seq(3)");
        std::vector<int32_t> chain;
        check(mtp->draft_chain(0, tok0, pos0, h_vec.data(), 0, 2, chain, err) == spec::MtpStatus::InvalidArgument &&
              chain.empty(), "shared draft_chain rejects h_dim=0");
        check(mtp->draft_chain(0, tok0, pos0, h_vec.data(), -4, 2, chain, err) == spec::MtpStatus::InvalidArgument &&
              chain.empty(), "shared draft_chain rejects negative h_dim");
        check(mtp->draft_chain(0, tok0, pos0, h_vec.data(), ne3 + 1, 2, chain, err) == spec::MtpStatus::InvalidArgument &&
              chain.empty(), "shared draft_chain rejects mismatched h_dim");
        check(mtp->draft_chain(0, tok0, pos0, h_vec.data(), ne3, 2, chain, err) == spec::MtpStatus::Ok &&
              chain.size() == 2 && chain[0] == tok1 && chain[1] == argmax_f32(lg1.data(), mi.n_vocab),
              "shared draft_chain(2) matches chained draft_step replay");

        // Reset seq and verify exact bit-for-bit replay.
        mtp->reset_seq(0);
        std::vector<float> lg0_r(static_cast<size_t>(mi.n_vocab), 0.0f);
        check(mtp->draft_step(0, 0, &tok0, &pos0, 1, h_vec.data(), ne3, lg0_r.data(), lg0_r.size(), nullptr, 0, err) == spec::MtpStatus::Ok,
              "shared replay after reset");
        check(max_abs_diff(lg0.data(), lg0_r.data(), lg0.size()) == 0.0f, "shared reset replay exact");
    }
    runner->set_hidden_capture_layers({});
    check(!runner->hidden_capture_enabled() && runner->hidden_capture_buffer_bytes() == 0,
          "hidden capture disable frees buffer");
}

void test_qwen4_hc_mtp_and_trunk_isolation(const std::string & dir) {
    const std::string p_a   = write_qwen4_mtp_fixture(dir + "/qwen4_mtp_a.gguf", false, 1.0f);
    const std::string p_b   = write_qwen4_mtp_fixture(dir + "/qwen4_mtp_b.gguf", false, 3.5f);
    const std::string p_bad = write_qwen4_mtp_fixture(dir + "/qwen4_mtp_bad.gguf", true, 1.0f);

    // Verify trunk outputs are completely unaffected by poisoned/scaled blk.4 MTP weights.
    const int32_t prompt[4] = {1, 4, 7, 10};
    std::vector<float> lg_a, lg_b, h_hc_vec;
    int32_t hc_dim = 0, n_vocab = 0;

    auto run_trunk = [&](const std::string & p, std::vector<float> & out_lg, std::vector<float> * out_hc) {
        std::unique_ptr<NativeWeightModel> wm;
        WeightMaterializeOptions wopt{};
        wopt.n_gpu_layers = 0;
        check(NativeWeightModel::load(p, wopt, wm).ok && wm, "qwen4 trunk load");
        Qwen2ContextConfig rc{};
        rc.n_ctx = 64; rc.n_ubatch = 8; rc.n_seq_max = 2; rc.n_threads = 2;
        rc.attn_dispatch = AttentionDispatch::Standard;
        std::unique_ptr<Qwen2Runner> runner;
        check(Qwen2Runner::create(*wm, rc, runner).ok() && runner, "qwen4 trunk create");
        n_vocab = runner->vocab_size();
        if (out_hc) {
            runner->set_hidden_capture_layers({static_cast<int32_t>(Qwen2Runner::HiddenTapId::HyperConnResidual)});
        }
        check(runner->eval_seq_tokens(0, prompt, 4, 0, true).ok(), "qwen4 trunk prompt eval");
        out_lg.assign(runner->logits_data(0), runner->logits_data(0) + n_vocab);
        if (out_hc) {
            int32_t ne = 0, nt = 0;
            const float * h = runner->captured_hidden(static_cast<int32_t>(Qwen2Runner::HiddenTapId::HyperConnResidual), ne, nt);
            const int32_t expect_hc = static_cast<int32_t>(wm->arch().n_embd * wm->arch().hc.count);
            check(h != nullptr && ne == expect_hc && nt == 4 && runner->n_outputs() == 1 &&
                      finite_nz(h, static_cast<size_t>(ne * nt)),
                  "HyperConnResidual (-2) captured full prompt rows [n_embd*hc, 4]");
            if (h) {
                hc_dim = ne;
                out_hc->assign(
                    h + static_cast<size_t>(nt - 1) * static_cast<size_t>(ne),
                    h + static_cast<size_t>(nt) * static_cast<size_t>(ne));
            }
        }
        // Keep trunk kv_pos_max verification for isolation below when running MTP in parallel.
        if (out_hc) {
            std::unique_ptr<NativeGgufModel> g;
            check(NativeGgufModel::open(p, {}, g).ok() && g, "qwen4 mtp gguf open");
            ZwaanBufferPool pool;
            spec::MtpConfig mcfg{};
            mcfg.n_ctx = 64; mcfg.n_seq_max = 2; mcfg.n_threads = 2; mcfg.keep_moe_host_streaming = true;
            std::unique_ptr<spec::NativeMtpExecutor> mtp;
            std::string err;
            check(spec::NativeMtpExecutor::load(*g, wm->arch(), mcfg, pool, mtp, err) == spec::MtpStatus::Ok && mtp,
                  "qwen4 hc mtp load: " + err);
            const auto & mi = mtp->info();
            check(mi.layout_kind == spec::MtpLayoutKind::Qwen4HyperConn &&
                  mi.trunk_layers == 4 && mi.n_nextn_layers == 1 &&
                  mi.has_moe_mtp && mi.mtp_vram_bytes == 0 && mi.mtp_weight_bytes > 0,
                  "qwen4 hc mtp MoE host-streaming invariants (vram==0)");

            const int32_t kv_before = runner->kv_pos_max(0);
            const int32_t tok0 = 15, pos0 = 4;
            std::vector<float> mlg0(static_cast<size_t>(n_vocab), 0.0f);
            std::vector<float> mlg1(static_cast<size_t>(n_vocab), 0.0f);
            std::vector<float> hnext(static_cast<size_t>(hc_dim), 0.0f);
            check(mtp->draft_step(0, 0, &tok0, &pos0, 1, out_hc->data(), hc_dim,
                                  mlg0.data(), mlg0.size(), hnext.data(), hnext.size(), err) == spec::MtpStatus::Ok,
                  "qwen4 hc draft_step seq0: " + err);
            check(finite_nz(mlg0.data(), mlg0.size()) && finite_nz(hnext.data(), hnext.size()),
                  "qwen4 hc draft_step finite nz");
            // Multi-seq isolation: seq1 produces different output at pos0 with different token.
            const int32_t tok_s1 = 23;
            check(mtp->draft_step(1, 0, &tok_s1, &pos0, 1, out_hc->data(), hc_dim,
                                  mlg1.data(), mlg1.size(), nullptr, 0, err) == spec::MtpStatus::Ok,
                  "qwen4 hc draft_step seq1");
            check(max_abs_diff(mlg0.data(), mlg1.data(), mlg0.size()) > 1e-4f,
                  "qwen4 hc multi-seq distinct outputs");
            // Rollback seq0 and replay after seq1 must match exact bit-for-bit.
            check(mtp->rollback_seq(0, 4) == spec::MtpStatus::Ok, "qwen4 hc rollback seq0");
            std::vector<float> mlg0_r(static_cast<size_t>(n_vocab), 0.0f);
            check(mtp->draft_step(0, 0, &tok0, &pos0, 1, out_hc->data(), hc_dim,
                                  mlg0_r.data(), mlg0_r.size(), nullptr, 0, err) == spec::MtpStatus::Ok,
                  "qwen4 hc replay seq0");
            check(max_abs_diff(mlg0.data(), mlg0_r.data(), mlg0.size()) == 0.0f,
                  "qwen4 hc replay parity exact after seq1");
            check(pool.stats().pool_hits >= 2, "qwen4 hc reused ZwaanBufferPool TempExecHost");

            std::vector<int32_t> chain;
            mtp->rollback_seq(0, 4);
            check(mtp->draft_chain(0, tok0, pos0, out_hc->data(), hc_dim, 1, chain, err) == spec::MtpStatus::Ok &&
                  chain.size() == 1 && chain[0] == argmax_f32(mlg0.data(), n_vocab),
                  "qwen4 hc draft_chain(1) matches draft_step");
            check(runner->kv_pos_max(0) == kv_before, "qwen4 hc mtp never mutates trunk KV watermark");

            // Negative: missing eh_proj in qwen4exp MTP fails closed.
            std::unique_ptr<NativeGgufModel> gbad;
            check(NativeGgufModel::open(p_bad, {}, gbad).ok() && gbad, "qwen4 bad open");
            std::unique_ptr<spec::NativeMtpExecutor> bad_mtp;
            check(spec::NativeMtpExecutor::load(*gbad, wm->arch(), mcfg, pool, bad_mtp, err) == spec::MtpStatus::InvalidArgument &&
                  err.find("eh_proj") != std::string::npos,
                  "qwen4 missing eh_proj fail-closed");
        }
    };

    run_trunk(p_a, lg_a, &h_hc_vec);
    run_trunk(p_b, lg_b, nullptr);
    check(lg_a.size() == lg_b.size() && max_abs_diff(lg_a.data(), lg_b.data(), lg_a.size()) == 0.0f,
          "trunk logits bit-identical despite 3.5x scaled blk.4 MTP weights");
}

std::string write_qwen4_ple_nonqsa_fixture(const std::string & path) {
    TensorBuilder b;
    const int64_t n_embd = 64, n_head = 4, n_kv = 2, hd = 16, n_vocab = 64, n_ff = 128;
    const int64_t n_layers = 4, hc = 4, hc_lr = 16, n_exp = 4, n_used = 2, n_ff_exp = 32;
    const int64_t idx_nh = 4, idx_dim = 16, top_k = 256, kpool = 4;
    const int64_t ssm_k = 4, ssm_d = 16, ssm_nv = 2, ssm_nk = 2;
    const int64_t key_dim = ssm_d * ssm_nk, val_dim = ssm_d * ssm_nv, conv_dim = 2 * key_dim + val_dim;
    const int64_t ple_dim = 8, ple_ngram = 3, ple_hpn = 2, ple_k = 4;
    const int64_t ple_nh = (ple_ngram - 1) * ple_hpn, ple_rows = 256;

    gguf_set_val_str(b.gc, "general.architecture", "qwen4exp");
    gguf_set_val_str(b.gc, "general.name", "tiny-qwen4-ple-bug2");
    gguf_set_val_u32(b.gc, "qwen4exp.block_count", n_layers);
    gguf_set_val_u32(b.gc, "qwen4exp.context_length", 128);
    gguf_set_val_u32(b.gc, "qwen4exp.embedding_length", n_embd);
    gguf_set_val_u32(b.gc, "qwen4exp.feed_forward_length", n_ff);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.head_count", n_head);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.head_count_kv", n_kv);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.key_length", hd);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.value_length", hd);
    gguf_set_val_f32(b.gc, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.gc, "qwen4exp.rope.freq_base", 10000.0f);
    gguf_set_val_u32(b.gc, "qwen4exp.rope.dimension_count", hd);
    const uint32_t rsec[4] = {4, 4, 0, 0};
    gguf_set_arr_data(b.gc, "qwen4exp.rope.dimension_sections", GGUF_TYPE_UINT32, rsec, 4);
    gguf_set_val_u32(b.gc, "qwen4exp.vocab_size", n_vocab);
    gguf_set_val_u32(b.gc, "qwen4exp.expert_count", n_exp);
    gguf_set_val_u32(b.gc, "qwen4exp.expert_used_count", n_used);
    gguf_set_val_u32(b.gc, "qwen4exp.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(b.gc, "qwen4exp.expert_shared_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.conv_kernel", ssm_k);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.inner_size", val_dim);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.state_size", ssm_d);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.time_step_rank", ssm_nv);
    gguf_set_val_u32(b.gc, "qwen4exp.ssm.group_count", ssm_nk);
    gguf_set_val_u32(b.gc, "qwen4exp.full_attention_interval", 4);
    const int8_t rflags[4] = {1, 1, 1, 0};
    gguf_set_arr_data(b.gc, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, rflags, 4);
    gguf_set_val_u32(b.gc, "qwen4exp.hyper_connection.count", hc);
    gguf_set_val_u32(b.gc, "qwen4exp.hyper_connection.low_rank", hc_lr);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.indexer.head_count", idx_nh);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.indexer.key_length", idx_dim);
    gguf_set_val_u32(b.gc, "qwen4exp.attention.indexer.top_k", top_k);
    const int32_t cr[4] = {0, 0, 0, kpool};
    gguf_set_arr_data(b.gc, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, cr, 4);

    const int32_t ple_layers[1] = {1};
    const uint64_t ple_mult[3] = {1000003ULL, 1000033ULL, 1000037ULL};
    const uint64_t ple_off[4] = {0ULL, 64ULL, 128ULL, 192ULL};
    const uint64_t ple_vs[4] = {64ULL, 64ULL, 64ULL, 64ULL};
    gguf_set_arr_data(b.gc, "qwen4exp.ple.layers", GGUF_TYPE_INT32, ple_layers, 1);
    gguf_set_val_u32(b.gc, "qwen4exp.ple.ngram_size", ple_ngram);
    gguf_set_val_u32(b.gc, "qwen4exp.ple.heads_per_ngram", ple_hpn);
    gguf_set_val_u32(b.gc, "qwen4exp.ple.conv_kernel", ple_k);
    gguf_set_val_u32(b.gc, "qwen4exp.embedding_length_per_layer", ple_dim);
    gguf_set_val_u32(b.gc, "qwen4exp.ple.eos_token_id", 2);
    gguf_set_val_u32(b.gc, "qwen4exp.ple.image_token_id", 3);
    gguf_set_arr_data(b.gc, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64, ple_mult, 3);
    gguf_set_arr_data(b.gc, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, ple_off, 4);
    gguf_set_arr_data(b.gc, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, ple_vs, 4);
    add_tok_meta(b.gc, n_vocab);

    b.add("token_embd.weight", {n_embd, n_vocab}, 0.25f);
    b.add("output.weight", {n_embd, n_vocab}, 0.15f);
    b.add("output_hc_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
    b.add("output_hc_down.weight", {n_embd * hc, hc_lr}, 0.08f);
    b.add("output_hc_up.weight", {hc_lr, n_embd * hc}, 0.08f);
    b.add("per_layer_token_embd.weight", {ple_dim, ple_rows}, 0.15f);
    b.add("per_layer_token_embd.scale", {1}, 0.0f, 0.5f, true);

    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add(p + "hc_attn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        b.add(p + "hc_attn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f);
        b.add(p + "hc_attn_up.weight", {hc_lr, n_embd * hc}, 0.08f);
        b.add(p + "hc_ffn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        b.add(p + "hc_ffn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f);
        b.add(p + "hc_ffn_up.weight", {hc_lr, n_embd * hc}, 0.08f);
        if (il == 1) {
            b.add(p + "ple_key.weight", {ple_dim * ple_nh, n_embd * hc}, 0.08f);
            b.add(p + "ple_value.weight", {ple_dim * ple_nh, n_embd}, 0.08f);
            b.add(p + "ple_norm_key.weight", {n_embd * hc}, 0.0f, 1.0f, true);
            b.add(p + "ple_norm_query.weight", {n_embd * hc}, 0.0f, 1.0f, true);
            b.add(p + "ple_norm_conv.weight", {n_embd * hc}, 0.0f, 1.0f, true);
            b.add(p + "ple_conv1d.weight", {ple_k, n_embd * hc}, 0.08f);
        }
        if (il < 3) {
            b.add(p + "attn_qkv_gate.weight", {n_embd, conv_dim + val_dim}, 0.08f);
            b.add(p + "ssm_conv1d.weight", {ssm_k, conv_dim}, 0.1f);
            b.add(p + "ssm_dt.bias", {ssm_nv}, 0.1f);
            b.add(p + "ssm_a", {ssm_nv}, 0.0f, -0.5f, true);
            b.add(p + "ssm_beta_alpha.weight", {n_embd, 2 * ssm_nv}, 0.08f);
            b.add(p + "ssm_norm.weight", {ssm_d}, 0.0f, 1.0f, true);
            b.add(p + "ssm_out.weight", {val_dim, n_embd}, 0.08f);
        } else {
            b.add(p + "attn_q.weight", {n_embd, n_head * hd * 2}, 0.08f);
            b.add(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.08f);
            b.add(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.08f);
            b.add(p + "attn_output.weight", {n_head * hd, n_embd}, 0.08f);
            b.add(p + "attn_q_norm.weight", {hd}, 0.0f, 1.0f, true);
            b.add(p + "attn_k_norm.weight", {hd}, 0.0f, 1.0f, true);
            b.add(p + "indexer.q_proj.weight", {n_embd, idx_nh * idx_dim}, 0.12f);
            b.add(p + "indexer.k_proj.weight", {n_embd, idx_dim}, 0.12f);
            b.add(p + "indexer.q_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
            b.add(p + "indexer.k_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
        }
        b.add(p + "ffn_gate_inp.weight", {n_embd, n_exp}, 0.12f);
        b.add(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f);
        b.add(p + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f);
        b.add(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_exp}, 0.08f);
        b.add(p + "ffn_gate_shexp.weight", {n_embd, n_ff_exp}, 0.08f);
        b.add(p + "ffn_up_shexp.weight", {n_embd, n_ff_exp}, 0.08f);
        b.add(p + "ffn_down_shexp.weight", {n_ff_exp, n_embd}, 0.08f);
        b.add(p + "ffn_gate_inp_shexp.weight", {n_embd}, 0.08f);
    }
    b.write(path);
    return path;
}

void test_bug2_qwen4_ple_batch_lengths(const std::string & model_path, bool flash_attn) {
    const std::string tag = flash_attn ? "ple_fa" : "ple_std";
    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = 0;
    auto mr = NativeWeightModel::load(model_path, wopt, wm);
    check(mr.ok && wm != nullptr, "bug2 load " + tag + ": " + mr.error);
    if (!wm) { return; }

    Qwen2ContextConfig rc{};
    rc.n_ctx = 128;
    rc.n_ubatch = 32;
    rc.n_seq_max = 1;
    rc.n_threads = 2;
    rc.n_threads_batch = 2;
    rc.paged_kv = false;
    rc.attn_dispatch = flash_attn ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;
    std::unique_ptr<Qwen2Runner> runner;
    auto cr = Qwen2Runner::create(*wm, rc, runner);
    check(cr.ok() && runner != nullptr, "bug2 create " + tag + ": " + cr.error);
    if (!runner) { return; }
    check(!runner->qsa_active(), "bug2 qsa_active==false matches real n_ctx=512");

    const int32_t nv = runner->vocab_size();
    float mx_fresh = 0.0f, mx_rb = 0.0f, mx_multi = 0.0f;
    for (int32_t np : {26, 32}) {
        std::vector<int32_t> prompt(static_cast<size_t>(np));
        for (int32_t i = 0; i < np; ++i) { prompt[static_cast<size_t>(i)] = (i * 5 + 3) % nv; }
        check(runner->reset().ok(), "bug2 reset ref");
        check(runner->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok(), "bug2 prefill ref");
        const int32_t tok0 = argmax_f32(runner->logits_data(0), nv);
        check(runner->eval_seq_tokens(0, &tok0, 1, np, true).ok(), "bug2 n=1 ref");
        std::vector<float> ref(runner->logits_data(0), runner->logits_data(0) + nv);

        for (int32_t L : {2, 3, 4, 5, 6}) {
            std::vector<int32_t> bt(static_cast<size_t>(L)), bp(static_cast<size_t>(L)), bs(static_cast<size_t>(L), 0);
            std::vector<uint8_t> bm(static_cast<size_t>(L), 1u);
            bt[0] = tok0; bp[0] = np;
            for (int32_t j = 1; j < L; ++j) { bt[static_cast<size_t>(j)] = (j * 11 + np) % nv; bp[static_cast<size_t>(j)] = np + j; }
            check(runner->reset().ok(), "bug2 reset fresh L=" + std::to_string(L));
            check(runner->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok(), "bug2 prefill fresh");
            check(runner->eval_batch(bt.data(), bp.data(), bs.data(), bm.data(), static_cast<size_t>(L)).ok(),
                  "bug2 eval_batch fresh L=" + std::to_string(L));
            const float df = max_abs_diff(ref.data(), runner->logits_data(0), static_cast<size_t>(nv));
            mx_fresh = std::max(mx_fresh, df);
            check(df <= 1e-5f && argmax_f32(ref.data(), nv) == argmax_f32(runner->logits_data(0), nv),
                  "bug2 fresh " + tag + " np=" + std::to_string(np) + " L=" + std::to_string(L) + " diff=" + std::to_string(df));
        }

        // Multi-step verify + rollback + replay (logits_mask=0 for replay_len > 1) vs pure sequential decode.
        check(runner->reset().ok(), "bug2 reset seq");
        check(runner->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok(), "bug2 prefill seq");
        std::vector<int32_t> gold(18, 0);
        std::vector<std::vector<float>> gold_logits(18);
        gold[0] = argmax_f32(runner->logits_data(0), nv);
        gold_logits[0].assign(runner->logits_data(0), runner->logits_data(0) + nv);
        for (int32_t s = 1; s < 18; ++s) {
            check(runner->eval_seq_tokens(0, &gold[static_cast<size_t>(s - 1)], 1, np + s - 1, true).ok(), "bug2 gold step");
            gold[static_cast<size_t>(s)] = argmax_f32(runner->logits_data(0), nv);
            gold_logits[static_cast<size_t>(s)].assign(runner->logits_data(0), runner->logits_data(0) + nv);
        }
        check(runner->reset().ok(), "bug2 reset replay");
        check(runner->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok(), "bug2 prefill replay");
        int32_t cur_tok = argmax_f32(runner->logits_data(0), nv), cur_pos = np;
        int32_t step = 0;
        while (step < 17) {
            const int32_t L = (step % 3 == 0) ? 5 : 2;
            const int32_t acc = (step % 2 == 0) ? 0 : (L - 2);
            RecurrentStateSnapshot snap{};
            check(runner->save_recurrent_snapshot(0, snap) == RecurrentStatus::Ok, "bug2 save snap");
            std::vector<int32_t> bt(static_cast<size_t>(L)), bp(static_cast<size_t>(L)), bs(static_cast<size_t>(L), 0);
            std::vector<uint8_t> bm(static_cast<size_t>(L), 1u);
            bt[0] = cur_tok; bp[0] = cur_pos;
            for (int32_t j = 1; j < L; ++j) {
                bt[static_cast<size_t>(j)] = (j <= acc && step + j < 18) ? gold[static_cast<size_t>(step + j)] : ((step + j * 13) % nv);
                bp[static_cast<size_t>(j)] = cur_pos + j;
            }
            check(runner->eval_batch(bt.data(), bp.data(), bs.data(), bm.data(), static_cast<size_t>(L)).ok(), "bug2 verify");
            for (int32_t j = 0; j <= acc && step + j + 1 < 18; ++j) {
                const float dv = max_abs_diff(runner->logits_data(j), gold_logits[static_cast<size_t>(step + j + 1)].data(), static_cast<size_t>(nv));
                mx_multi = std::max(mx_multi, dv);
                const int32_t pred = argmax_f32(runner->logits_data(j), nv);
                check(dv <= 1e-5f && pred == gold[static_cast<size_t>(step + j + 1)],
                      "bug2 multi " + tag + " np=" + std::to_string(np) + " s=" + std::to_string(step + j + 1) + " diff=" + std::to_string(dv));
            }
            check(runner->rollback_seq_with_recurrent_snapshot(0, cur_pos, snap).ok(), "bug2 rb");
            const size_t rlen = static_cast<size_t>(1 + acc);
            if (rlen == 1u) {
                check(runner->eval_seq_tokens(0, bt.data(), 1, cur_pos, false).ok(), "bug2 replay1");
            } else {
                std::vector<uint8_t> zm(rlen, 0u);
                check(runner->eval_batch(bt.data(), bp.data(), bs.data(), zm.data(), rlen).ok(), "bug2 replayN mask=0");
            }
            const int32_t next_pos = cur_pos + static_cast<int32_t>(rlen);
            const int32_t next_t = (step + static_cast<int32_t>(rlen) < 18) ? gold[static_cast<size_t>(step + static_cast<int32_t>(rlen))] : gold.back();
            step += static_cast<int32_t>(rlen);
            cur_pos = next_pos;
            cur_tok = next_t;
            if (step < 17) {
                check(runner->eval_seq_tokens(0, &cur_tok, 1, cur_pos, true).ok(), "bug2 post-rb decode");
                const float dr = max_abs_diff(runner->logits_data(0), gold_logits[static_cast<size_t>(step + 1)].data(), static_cast<size_t>(nv));
                mx_rb = std::max(mx_rb, dr);
                check(dr <= 1e-5f && argmax_f32(runner->logits_data(0), nv) == gold[static_cast<size_t>(step + 1)],
                      "bug2 post-rb argmax " + tag + " np=" + std::to_string(np) + " s=" + std::to_string(step + 1) + " diff=" + std::to_string(dr));
                cur_tok = gold[static_cast<size_t>(step + 1)];
                cur_pos += 1;
                step += 1;
            }
        }
    }
    std::printf("[bug2_%s] max_abs_fresh_L2..6=%.9g max_abs_multi=%.9g max_abs_post_rb=%.9g\n",
                tag.c_str(), mx_fresh, mx_multi, mx_rb);
}

} // namespace

int main() {
    std::string tmpl = (std::filesystem::temp_directory_path() / "zwaan_c3_mtp_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char * d = mkdtemp(buf.data());
    if (!d) { std::fprintf(stderr, "[FAIL] mkdtemp\n"); return 1; }
    const std::string dir(d);

    const std::string p_q4 = write_qwen4_mtp_fixture(dir + "/qwen4_c3a.gguf");
    test_c3a_qwen4_verify_parity(p_q4, false, false);
    test_c3a_qwen4_verify_parity(p_q4, true, false);
    test_c3a_qwen4_verify_parity(p_q4, false, true);
    test_c3a_qwen4_verify_parity(p_q4, true, true);
    const std::string p_q4_ple = write_qwen4_ple_nonqsa_fixture(dir + "/qwen4_ple_bug2.gguf");
    test_bug2_qwen4_ple_batch_lengths(p_q4_ple, false);
    test_bug2_qwen4_ple_batch_lengths(p_q4_ple, true);
    test_shared_head_mtp_and_hidden_taps(dir);
    test_qwen4_hc_mtp_and_trunk_isolation(dir);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf("[z10f_c3_spec_mtp] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
