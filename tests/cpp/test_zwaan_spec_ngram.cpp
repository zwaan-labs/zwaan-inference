// Zwaan Wave 2.5b — Opt-In Prompt-Lookup N-gram Speculative Drafter Test Suite.
// Covers:
//   - Bounded suffix matcher unit tests (default-OFF, n_gram_min/max, window, most-recent, rejects)
//   - Synthetic 2-layer Llama GGUF E2E (default-OFF parity, enabled greedy parity, stop trim, KV rollback)
//   - Real SmolLM2-135M-Instruct-Q4_0.gguf CPU-only across all 4 workloads:
//       code, repetitive_text, natural_language, reasoning
//   - Zero-overhead default-OFF invariant and fail-closed error handling.

#include "zwaan_engine.h"
#include "zwaan_spec.h"
#include "../../engine/src/zwaan_native_abi_internal.h"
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
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

struct ScopedTmpDir {
    std::string path;
    ScopedTmpDir() {
        std::string t = (std::filesystem::temp_directory_path() / "zwaan_ngram_XXXXXX").string();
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

std::vector<zwaan_token_t> ref_greedy_generate(
        zwaan_context_t *                  ctx,
        zwaan_seq_id_t                     seq_id,
        const std::vector<zwaan_token_t> & prompt,
        size_t                             max_new,
        const std::vector<zwaan_token_t> & stops = {}) {
    std::vector<zwaan_token_t> out;
    if (zwaan_context_reset(ctx) != ZWAAN_STATUS_OK) { return out; }
    if (zwaan_eval_prefill(ctx, seq_id, prompt.data(), prompt.size(), 0, true) != ZWAAN_STATUS_OK) { return out; }
    zwaan_pos_t pos = static_cast<zwaan_pos_t>(prompt.size());
    for (size_t i = 0; i < max_new; ++i) {
        zwaan_logits_view_t lv{};
        if (zwaan_context_get_logits_view(ctx, -1, &lv) != ZWAAN_STATUS_OK || !lv.data) { break; }
        zwaan_token_t best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int32_t v = 0; v < lv.vocab_size; ++v) {
            const float x = lv.data[v];
            if (!std::isnan(x) && x > best_v) { best_v = x; best = v; }
        }
        out.push_back(best);
        bool stop = false;
        for (zwaan_token_t s : stops) { if (best == s) { stop = true; break; } }
        if (stop || i + 1 == max_new) { break; }
        if (zwaan_eval_decode(ctx, seq_id, best, pos++, true) != ZWAAN_STATUS_OK) { break; }
    }
    return out;
}

void test_matcher_unit() {
    zwaan_spec_ngram_params_t p = zwaan_spec_ngram_default_params();
    check(p.enabled == false && p.n_gram_min == 2 && p.n_gram_max == 4 && p.max_draft_tokens == 4,
          "default params are opt-in OFF (2..4, max_draft=4)");

    const std::vector<zwaan_token_t> hist = {10, 20, 30, 40, 50, 99, 10, 20, 77, 88, 10, 20};
    zwaan_token_t draft[8] = {0};
    size_t dlen = 99;
    check(zwaan_spec_ngram_draft(hist.data(), hist.size(), &p, draft, 8, &dlen) == ZWAAN_STATUS_OK && dlen == 0,
          "disabled draft returns 0 tokens");

    p.enabled = true;
    check(zwaan_spec_ngram_draft(hist.data(), hist.size(), &p, draft, 8, &dlen) == ZWAAN_STATUS_OK &&
          dlen == 4 && draft[0] == 77 && draft[1] == 88 && draft[2] == 10 && draft[3] == 20,
          "most-recent matching 2-gram wins and emits 4 continuation tokens");

    // Longer n-gram priority (3-gram match beats more recent 2-gram match).
    const std::vector<zwaan_token_t> hist3 = {1, 2, 3, 40, 50, 9, 2, 3, 99, 1, 2, 3};
    p.n_gram_min = 2; p.n_gram_max = 4; p.max_draft_tokens = 3;
    check(zwaan_spec_ngram_draft(hist3.data(), hist3.size(), &p, draft, 8, &dlen) == ZWAAN_STATUS_OK &&
          dlen == 3 && draft[0] == 40 && draft[1] == 50 && draft[2] == 9,
          "longer 3-gram match beats shorter 2-gram match");

    // Lookup window excludes distant match.
    p.max_lookup_window = 5;
    p.n_gram_min = 3;
    check(zwaan_spec_ngram_draft(hist3.data(), hist3.size(), &p, draft, 8, &dlen) == ZWAAN_STATUS_OK && dlen == 0,
          "max_lookup_window restricts scan range");

    // Validation & ABI mismatch rejects.
    p = zwaan_spec_ngram_default_params();
    p.enabled = true; p.n_gram_min = 5; p.n_gram_max = 2;
    check(zwaan_spec_ngram_draft(hist.data(), hist.size(), &p, draft, 8, &dlen) == ZWAAN_STATUS_INVALID_ARGUMENT,
          "n_gram_min > n_gram_max rejected");
    p = zwaan_spec_ngram_default_params();
    p.max_draft_tokens = 33;
    check(zwaan_spec_ngram_draft(hist.data(), hist.size(), &p, draft, 8, &dlen) == ZWAAN_STATUS_INVALID_ARGUMENT,
          "max_draft_tokens > 32 rejected");
    p = zwaan_spec_ngram_default_params();
    p.abi_version = 42u;
    check(zwaan_spec_ngram_draft(hist.data(), hist.size(), &p, draft, 8, &dlen) == ZWAAN_STATUS_ABI_MISMATCH,
          "bad abi_version rejected");
    check(zwaan_spec_ngram_draft(hist.data(), hist.size(), nullptr, draft, 8, nullptr) == ZWAAN_STATUS_INVALID_ARGUMENT,
          "null out_draft_len rejected");
    check(zwaan_spec_ngram_generate(nullptr, 0, hist.data(), 2, 4, nullptr, 0, nullptr, draft, 4, &dlen, nullptr) ==
          ZWAAN_STATUS_INVALID_ARGUMENT, "null ctx rejected");
}

std::string write_tiny_llama_gguf() {
    gguf_context * gctx = gguf_init_empty();
    ggml_init_params gp{16ULL << 20, nullptr, false};
    ggml_context * ctx = ggml_init(gp);
    uint64_t rng = 0x517cc1b727220a95ULL;
    auto next_f = [&](float scale) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return static_cast<float>((static_cast<double>(rng & 0xFFFFFFULL) / 0xFFFFFFULL * 2.0 - 1.0) * scale);
    };
    auto add_t = [&](const char * name, std::vector<int64_t> ne, bool norm = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0])
                                           : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name);
        float * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = norm ? (1.0f + next_f(0.05f)) : next_f(0.15f); }
        gguf_add_tensor(gctx, t);
    };

    const int64_t nv = 32, ne = 16, nff = 32;
    gguf_set_val_str(gctx, "general.architecture", "llama");
    gguf_set_val_u32(gctx, "llama.block_count", 2);
    gguf_set_val_u32(gctx, "llama.embedding_length", ne);
    gguf_set_val_u32(gctx, "llama.feed_forward_length", nff);
    gguf_set_val_u32(gctx, "llama.attention.head_count", 2);
    gguf_set_val_u32(gctx, "llama.attention.head_count_kv", 1);
    gguf_set_val_u32(gctx, "llama.attention.key_length", 8);
    gguf_set_val_u32(gctx, "llama.attention.value_length", 8);
    gguf_set_val_u32(gctx, "llama.context_length", 128);
    gguf_set_val_f32(gctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gctx, "llama.rope.freq_base", 10000.0f);
    std::vector<std::string> strs; std::vector<const char *> ptrs;
    for (int64_t i = 0; i < nv; ++i) { strs.push_back("t" + std::to_string(i)); }
    for (auto & s : strs) { ptrs.push_back(s.c_str()); }
    gguf_set_arr_str(gctx, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_val_str(gctx, "tokenizer.ggml.model", "gpt2");
    const char * dm[] = {"t0 t1"};
    gguf_set_arr_str(gctx, "tokenizer.ggml.merges", dm, 1);
    std::vector<float> scores(nv, 0.0f);
    gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), nv);
    std::vector<int32_t> tt(nv, 1);
    gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), nv);
    gguf_set_val_u32(gctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gctx, "tokenizer.ggml.eos_token_id", 2);

    add_t("token_embd.weight", {ne, nv});
    add_t("output_norm.weight", {ne}, true);
    add_t("output.weight", {ne, nv});
    for (int il = 0; il < 2; ++il) {
        std::string p = "blk." + std::to_string(il) + ".";
        add_t((p + "attn_norm.weight").c_str(), {ne}, true);
        add_t((p + "attn_q.weight").c_str(), {ne, 16});
        add_t((p + "attn_k.weight").c_str(), {ne, 8});
        add_t((p + "attn_v.weight").c_str(), {ne, 8});
        add_t((p + "attn_output.weight").c_str(), {16, ne});
        add_t((p + "ffn_norm.weight").c_str(), {ne}, true);
        add_t((p + "ffn_gate.weight").c_str(), {ne, nff});
        add_t((p + "ffn_up.weight").c_str(), {ne, nff});
        add_t((p + "ffn_down.weight").c_str(), {nff, ne});
    }
    const std::string path = tmp_dir().file("tiny_llama.gguf");
    gguf_write_to_file(gctx, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gctx);
    return path;
}

void test_synthetic_e2e(zwaan_engine_t * eng) {
    const std::string path = write_tiny_llama_gguf();
    zwaan_model_params_t mp = zwaan_model_default_params();
    zwaan_model_t * model = nullptr;
    check(zwaan_model_load(eng, path.c_str(), &mp, &model) == ZWAAN_STATUS_OK && model, "synth load ok");
    if (!model) { return; }

    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 128; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = 1; cp.n_threads_batch = 1; cp.kv_offload = false; cp.flash_attn = false;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F32; cp.kv_type_v = ZWAAN_KV_DTYPE_F32;
    zwaan_context_t * ctx = nullptr;
    check(zwaan_context_create(model, &cp, &ctx) == ZWAAN_STATUS_OK && ctx, "synth ctx ok");
    if (!ctx) { zwaan_model_free(model); return; }

    const std::vector<zwaan_token_t> prompt = {3, 4, 5, 6, 3, 4, 5, 6, 3, 4};
    const size_t max_new = 16;
    const auto ref = ref_greedy_generate(ctx, 0, prompt, max_new);
    check(ref.size() == max_new, "synth ref generated 16 toks");

    // Default-OFF parity & zero speculative overhead.
    zwaan_context_reset(ctx);
    std::vector<zwaan_token_t> off_out(max_new);
    size_t n_off = 0;
    zwaan_spec_ngram_params_t p_off = zwaan_spec_ngram_default_params();
    zwaan_spec_ngram_stats_t s_off{};
    check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), max_new, nullptr, 0,
                                    &p_off, off_out.data(), off_out.size(), &n_off, &s_off) == ZWAAN_STATUS_OK,
          "synth default-OFF ok");
    check(n_off == max_new && off_out == ref && s_off.draft_proposals == 0 && s_off.rollback_calls == 0 &&
          s_off.verify_steps == 0, "synth default-OFF exact parity & zero spec ops");

    // Enabled speculative parity & rollback integrity.
    zwaan_context_reset(ctx);
    std::vector<zwaan_token_t> on_out(max_new);
    size_t n_on = 0;
    zwaan_spec_ngram_params_t p_on = zwaan_spec_ngram_default_params();
    p_on.enabled = true; p_on.n_gram_min = 2; p_on.n_gram_max = 4; p_on.max_draft_tokens = 4;
    zwaan_spec_ngram_stats_t s_on{};
    check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), max_new, nullptr, 0,
                                    &p_on, on_out.data(), on_out.size(), &n_on, &s_on) == ZWAAN_STATUS_OK,
          "synth enabled ok");
    check(n_on == max_new && on_out == ref, "synth enabled exact greedy parity");
    check(s_on.acceptance_rate >= 0.0 && s_on.acceptance_rate <= 1.0 && s_on.effective_tok_s > 0.0,
          "synth stats well-formed");

    // Stop-token trim + KV rollback integrity check.
    zwaan_context_reset(ctx);
    const std::vector<zwaan_token_t> stops = {ref[5]};
    std::vector<zwaan_token_t> st_out(max_new);
    size_t n_st = 0;
    zwaan_spec_ngram_stats_t s_st{};
    check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), max_new, stops.data(), stops.size(),
                                    &p_on, st_out.data(), st_out.size(), &n_st, &s_st) == ZWAAN_STATUS_OK &&
          n_st == 6 && st_out[5] == ref[5], "synth stop-token trim exact");
    zwaan_pos_t pmax = -1;
    check(zwaan_kv_seq_pos_max(ctx, 0, &pmax) == ZWAAN_STATUS_OK && pmax >= 0, "synth kv_pos_max valid after stop trim");
    check(zwaan_kv_rollback(ctx, 0, static_cast<zwaan_pos_t>(prompt.size()), -1) == ZWAAN_STATUS_OK,
          "synth post-spec rollback ok");
    zwaan_pos_t pmax_rb = -1;
    check(zwaan_kv_seq_pos_max(ctx, 0, &pmax_rb) == ZWAAN_STATUS_OK &&
          pmax_rb == static_cast<zwaan_pos_t>(prompt.size() - 1), "synth kv_pos_max matches rollback target");

    // Undersized output buffer rejected fail-closed.
    check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), 8, nullptr, 0,
                                    &p_on, st_out.data(), 4, &n_st, &s_st) == ZWAAN_STATUS_BUFFER_TOO_SMALL,
          "undersized out_tokens rejected");

    zwaan_context_free(ctx);
    zwaan_model_free(model);
}

struct DetRngHyb {
    uint64_t s = 0x51a7c3d9e1f04285ULL;
    float next_f32(float amp = 0.12f) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const uint64_t v = s * 2685821657736338717ULL;
        const float u = static_cast<float>(v >> 40) / static_cast<float>(1ULL << 24);
        return (u * 2.0f - 1.0f) * amp;
    }
};

void add_std_tok_kv(gguf_context * gc, int64_t n_vocab) {
    std::vector<std::string> toks;
    std::vector<const char *> ptrs;
    std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
    std::vector<int32_t> tt(static_cast<size_t>(n_vocab), 1);
    for (int64_t i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
    for (auto & s : toks) { ptrs.push_back(s.c_str()); }
    gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);
}

std::string write_tiny_qwen35_gguf() {
    gguf_context * gc = gguf_init_empty();
    ggml_init_params gp{16ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    DetRngHyb rng;
    auto add_t = [&](const std::string & name, std::vector<int64_t> ne, float amp = 0.1f, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                                           : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        float * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = is_fill ? fill : rng.next_f32(amp); }
        gguf_add_tensor(gc, t);
    };
    const int64_t n_layers = 4, n_embd = 32, n_ff = 64, n_head = 4, n_kv = 2, hd = 8, n_vocab = 32;
    const int64_t ssm_k = 4, ssm_ss = 8, ssm_ng = 2, ssm_dt = 2;
    const int64_t key_d = ssm_ss * ssm_ng, val_d = ssm_ss * ssm_dt, conv_d = 2 * key_d + val_d, qkvz_d = 2 * key_d + 2 * val_d;
    gguf_set_val_str(gc, "general.architecture", "qwen35");
    gguf_set_val_u32(gc, "qwen35.block_count", n_layers);
    gguf_set_val_u32(gc, "qwen35.context_length", 128);
    gguf_set_val_u32(gc, "qwen35.embedding_length", n_embd);
    gguf_set_val_u32(gc, "qwen35.feed_forward_length", n_ff);
    gguf_set_val_u32(gc, "qwen35.attention.head_count", n_head);
    gguf_set_val_u32(gc, "qwen35.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gc, "qwen35.attention.key_length", hd);
    gguf_set_val_u32(gc, "qwen35.attention.value_length", hd);
    gguf_set_val_f32(gc, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen35.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen35.rope.dimension_count", hd);
    const uint32_t rsecs[4] = {2, 1, 1, 0};
    gguf_set_arr_data(gc, "qwen35.rope.dimension_sections", GGUF_TYPE_UINT32, rsecs, 4);
    gguf_set_val_u32(gc, "qwen35.vocab_size", n_vocab);
    gguf_set_val_u32(gc, "qwen35.ssm.conv_kernel", ssm_k);
    gguf_set_val_u32(gc, "qwen35.ssm.inner_size", val_d);
    gguf_set_val_u32(gc, "qwen35.ssm.state_size", ssm_ss);
    gguf_set_val_u32(gc, "qwen35.ssm.time_step_rank", ssm_dt);
    gguf_set_val_u32(gc, "qwen35.ssm.group_count", ssm_ng);
    gguf_set_val_u32(gc, "qwen35.full_attention_interval", 4);
    const int8_t rf[4] = {1, 1, 1, 0};
    gguf_set_arr_data(gc, "qwen35.attention.recurrent_layers", GGUF_TYPE_BOOL, rf, 4);
    add_std_tok_kv(gc, n_vocab);

    add_t("token_embd.weight", {n_embd, n_vocab}, 0.25f);
    add_t("output_norm.weight", {n_embd}, 0.0f, 1.0f, true);
    add_t("output.weight", {n_embd, n_vocab}, 0.15f);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_t(p + "attn_norm.weight", {n_embd}, 0.0f, 1.0f, true);
        add_t(p + "post_attention_norm.weight", {n_embd}, 0.0f, 1.0f, true);
        if (rf[il]) {
            add_t(p + "attn_qkv_gate.weight", {n_embd, qkvz_d}, 0.08f);
            add_t(p + "ssm_conv1d.weight", {ssm_k, conv_d}, 0.1f);
            add_t(p + "ssm_dt.bias", {ssm_dt}, 0.1f);
            add_t(p + "ssm_a", {ssm_dt}, 0.0f, -0.5f, true);
            add_t(p + "ssm_beta_alpha.weight", {n_embd, 2 * ssm_dt}, 0.08f);
            add_t(p + "ssm_norm.weight", {ssm_ss}, 0.0f, 1.0f, true);
            add_t(p + "ssm_out.weight", {val_d, n_embd}, 0.08f);
        } else {
            add_t(p + "attn_q.weight", {n_embd, n_head * hd * 2}, 0.08f);
            add_t(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.08f);
            add_t(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.08f);
            add_t(p + "attn_output.weight", {n_head * hd, n_embd}, 0.08f);
            add_t(p + "attn_q_norm.weight", {hd}, 0.0f, 1.0f, true);
            add_t(p + "attn_k_norm.weight", {hd}, 0.0f, 1.0f, true);
        }
        add_t(p + "ffn_gate.weight", {n_embd, n_ff}, 0.08f);
        add_t(p + "ffn_up.weight", {n_embd, n_ff}, 0.08f);
        add_t(p + "ffn_down.weight", {n_ff, n_embd}, 0.08f);
    }
    const std::string path = tmp_dir().file("tiny_qwen35.gguf");
    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

std::string write_tiny_qwen4exp_gguf() {
    gguf_context * gc = gguf_init_empty();
    ggml_init_params gp{32ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    DetRngHyb rng;
    auto add_t = [&](const std::string & name, std::vector<int64_t> ne, float amp = 0.1f, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = is_fill ? fill : rng.next_f32(amp); }
        gguf_add_tensor(gc, t);
    };
    const int64_t n_embd = 64, n_head = 4, n_kv = 2, n_vocab = 32, n_ff = 128;
    const int64_t n_layers = 4, hc = 4, hc_lr = 16, n_exp = 4, n_used = 2, n_ff_exp = 32;
    const int64_t hd = 16, idx_nh = 4, idx_dim = 16, top_k = 4, kpool = 2;
    const int64_t ssm_k = 4, ssm_d = 16, ssm_nv = 2, ssm_nk = 2;
    const int64_t key_dim = ssm_d * ssm_nk, val_dim = ssm_d * ssm_nv, conv_dim = 2 * key_dim + val_dim;

    gguf_set_val_str(gc, "general.architecture", "qwen4exp");
    gguf_set_val_u32(gc, "qwen4exp.block_count", n_layers);
    gguf_set_val_u32(gc, "qwen4exp.context_length", 128);
    gguf_set_val_u32(gc, "qwen4exp.embedding_length", n_embd);
    gguf_set_val_u32(gc, "qwen4exp.feed_forward_length", n_ff);
    gguf_set_val_u32(gc, "qwen4exp.attention.head_count", n_head);
    gguf_set_val_u32(gc, "qwen4exp.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gc, "qwen4exp.attention.key_length", hd);
    gguf_set_val_u32(gc, "qwen4exp.attention.value_length", hd);
    gguf_set_val_f32(gc, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen4exp.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen4exp.rope.dimension_count", hd);
    const uint32_t rsec[4] = {4, 4, 0, 0};
    gguf_set_arr_data(gc, "qwen4exp.rope.dimension_sections", GGUF_TYPE_UINT32, rsec, 4);
    gguf_set_val_u32(gc, "qwen4exp.vocab_size", n_vocab);
    gguf_set_val_u32(gc, "qwen4exp.expert_count", n_exp);
    gguf_set_val_u32(gc, "qwen4exp.expert_used_count", n_used);
    gguf_set_val_u32(gc, "qwen4exp.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gc, "qwen4exp.expert_shared_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gc, "qwen4exp.ssm.conv_kernel", ssm_k);
    gguf_set_val_u32(gc, "qwen4exp.ssm.inner_size", val_dim);
    gguf_set_val_u32(gc, "qwen4exp.ssm.state_size", ssm_d);
    gguf_set_val_u32(gc, "qwen4exp.ssm.time_step_rank", ssm_nv);
    gguf_set_val_u32(gc, "qwen4exp.ssm.group_count", ssm_nk);
    gguf_set_val_u32(gc, "qwen4exp.full_attention_interval", 4);
    const int8_t rflags[4] = {1, 1, 1, 0};
    gguf_set_arr_data(gc, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, rflags, 4);
    gguf_set_val_u32(gc, "qwen4exp.hyper_connection.count", hc);
    gguf_set_val_u32(gc, "qwen4exp.hyper_connection.low_rank", hc_lr);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.head_count", idx_nh);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.key_length", idx_dim);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.top_k", top_k);
    const int32_t cr[4] = {0, 0, 0, kpool};
    gguf_set_arr_data(gc, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, cr, 4);
    add_std_tok_kv(gc, n_vocab);

    add_t("token_embd.weight", {n_embd, n_vocab}, 0.25f);
    add_t("output.weight", {n_embd, n_vocab}, 0.15f);
    add_t("output_hc_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
    add_t("output_hc_down.weight", {n_embd * hc, hc_lr}, 0.08f);
    add_t("output_hc_up.weight", {hc_lr, n_embd * hc}, 0.08f);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_t(p + "hc_attn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        add_t(p + "hc_attn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f);
        add_t(p + "hc_attn_up.weight", {hc_lr, n_embd * hc}, 0.08f);
        add_t(p + "hc_ffn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        add_t(p + "hc_ffn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f);
        add_t(p + "hc_ffn_up.weight", {hc_lr, n_embd * hc}, 0.08f);
        if (il < 3) {
            add_t(p + "attn_qkv_gate.weight", {n_embd, conv_dim + val_dim}, 0.08f);
            add_t(p + "ssm_conv1d.weight", {ssm_k, conv_dim}, 0.1f);
            add_t(p + "ssm_dt.bias", {ssm_nv}, 0.1f);
            add_t(p + "ssm_a", {ssm_nv}, 0.0f, -0.5f, true);
            add_t(p + "ssm_beta_alpha.weight", {n_embd, 2 * ssm_nv}, 0.08f);
            add_t(p + "ssm_norm.weight", {ssm_d}, 0.0f, 1.0f, true);
            add_t(p + "ssm_out.weight", {val_dim, n_embd}, 0.08f);
        } else {
            add_t(p + "attn_q.weight", {n_embd, n_head * hd * 2}, 0.08f);
            add_t(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.08f);
            add_t(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.08f);
            add_t(p + "attn_output.weight", {n_head * hd, n_embd}, 0.08f);
            add_t(p + "attn_q_norm.weight", {hd}, 0.0f, 1.0f, true);
            add_t(p + "attn_k_norm.weight", {hd}, 0.0f, 1.0f, true);
            add_t(p + "indexer.q_proj.weight", {n_embd, idx_nh * idx_dim}, 0.12f);
            add_t(p + "indexer.k_proj.weight", {n_embd, idx_dim}, 0.12f);
            add_t(p + "indexer.q_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
            add_t(p + "indexer.k_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
        }
        add_t(p + "ffn_gate_inp.weight", {n_embd, n_exp}, 0.12f);
        add_t(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f);
        add_t(p + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f);
        add_t(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_exp}, 0.08f);
        add_t(p + "ffn_gate_shexp.weight", {n_embd, n_ff_exp}, 0.08f);
        add_t(p + "ffn_up_shexp.weight", {n_embd, n_ff_exp}, 0.08f);
        add_t(p + "ffn_down_shexp.weight", {n_ff_exp, n_embd}, 0.08f);
        add_t(p + "ffn_gate_inp_shexp.weight", {n_embd}, 0.08f);
    }
    const std::string path = tmp_dir().file("tiny_qwen4exp.gguf");
    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

std::string write_tiny_mamba_gguf() {
    gguf_context * gc = gguf_init_empty();
    ggml_init_params gp{16ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    DetRngHyb rng;
    auto add_t = [&](const std::string & name, std::vector<int64_t> ne, float amp = 0.12f, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                                           : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        float * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = is_fill ? fill : rng.next_f32(amp); }
        gguf_add_tensor(gc, t);
    };
    const int64_t n_layers = 2, n_embd = 32, n_vocab = 24, d_conv = 4, d_inner = 64, d_state = 8, dt_rank = 4;
    gguf_set_val_str(gc, "general.architecture", "mamba");
    gguf_set_val_u32(gc, "mamba.block_count", n_layers);
    gguf_set_val_u32(gc, "mamba.embedding_length", n_embd);
    gguf_set_val_u32(gc, "mamba.context_length", 128);
    gguf_set_val_u32(gc, "mamba.vocab_size", n_vocab);
    gguf_set_val_f32(gc, "mamba.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gc, "mamba.ssm.conv_kernel", d_conv);
    gguf_set_val_u32(gc, "mamba.ssm.inner_size", d_inner);
    gguf_set_val_u32(gc, "mamba.ssm.state_size", d_state);
    gguf_set_val_u32(gc, "mamba.ssm.time_step_rank", dt_rank);
    add_std_tok_kv(gc, n_vocab);
    add_t("token_embd.weight", {n_embd, n_vocab}, 0.25f);
    add_t("output_norm.weight", {n_embd}, 0.0f, 1.0f, true);
    add_t("output.weight", {n_embd, n_vocab}, 0.15f);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_t(p + "attn_norm.weight", {n_embd}, 0.0f, 1.0f, true);
        add_t(p + "ssm_in.weight", {n_embd, 2 * d_inner});
        add_t(p + "ssm_conv1d.weight", {d_conv, d_inner});
        add_t(p + "ssm_conv1d.bias", {d_inner}, 0.0f, 0.0f, true);
        add_t(p + "ssm_x.weight", {d_inner, dt_rank + 2 * d_state});
        add_t(p + "ssm_dt.weight", {dt_rank, d_inner});
        add_t(p + "ssm_dt.bias", {d_inner}, 0.0f, -1.0f, true);
        add_t(p + "ssm_a", {d_state, d_inner}, 0.0f, -0.5f, true);
        add_t(p + "ssm_d", {d_inner}, 0.0f, 0.5f, true);
        add_t(p + "ssm_out.weight", {d_inner, n_embd});
    }
    const std::string path = tmp_dir().file("tiny_mamba.gguf");
    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

void run_recurrent_spec_suite(
        zwaan_engine_t *    eng,
        const std::string & path,
        const std::string & name,
        bool                paged_kv,
        bool                expect_qsa) {
    const std::string tag = name + (paged_kv ? "[paged]" : "[contig]");
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * model = nullptr;
    if (zwaan_model_load(eng, path.c_str(), &mp, &model) != ZWAAN_STATUS_OK || !model) {
        check(false, tag + " model load failed: " + zwaan_last_error_message());
        return;
    }

    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 32; cp.n_ubatch = 32; cp.n_seq_max = 1;
    cp.n_threads = 1; cp.n_threads_batch = 1; cp.kv_offload = false; cp.flash_attn = false;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F32; cp.kv_type_v = ZWAAN_KV_DTYPE_F32;
    zwaan_context_t * ctx = nullptr;
    zwaan_model_t * raw_model_holder = nullptr;
    zwaan_status_t cst = ZWAAN_STATUS_INTERNAL_ERROR;
    if (paged_kv && expect_qsa) {
        // G3 C ABI blocks MoE paged KV (zwaan_paged_kv_caps.cpp:121); construct runner directly
        // with g3_abi_boundary=false so qwen4exp[paged] + shared QSA tail guard are still exercised.
        zwaan::native::Qwen2ContextConfig rc{};
        rc.n_ctx = cp.n_ctx; rc.n_ubatch = cp.n_ubatch; rc.n_seq_max = cp.n_seq_max;
        rc.n_threads = cp.n_threads; rc.n_threads_batch = cp.n_threads_batch;
        rc.kv_type_k = GGML_TYPE_F32; rc.kv_type_v = GGML_TYPE_F32;
        rc.kv_offload = false; rc.attn_dispatch = zwaan::native::AttentionDispatch::Standard;
        rc.paged_kv = true; rc.g3_abi_boundary = false;
        rc.paged_block_size = 16; rc.paged_host_blocks = 8;
        std::unique_ptr<zwaan::native::Qwen2Runner> runner;
        const auto cr = zwaan::native::Qwen2Runner::create(*model->weights, rc, runner);
        if (!cr.ok()) {
            check(false, tag + " runner create failed: " + cr.error);
            zwaan_model_free(model);
            return;
        }
        auto * c = new zwaan_context{};
        c->model = model;
        c->runner = std::move(runner);
        ctx = c;
        raw_model_holder = model;
        cst = ZWAAN_STATUS_OK;
    } else if (paged_kv) {
        zwaan_paged_kv_params_t pk = zwaan_paged_kv_default_params();
        pk.block_size = 16;
        pk.host_blocks = 8;
        cst = zwaan_context_create_paged(model, &cp, &pk, &ctx);
    } else {
        cst = zwaan_context_create(model, &cp, &ctx);
    }
    (void)raw_model_holder;
    if (cst != ZWAAN_STATUS_OK || !ctx) {
        check(false, tag + " context create failed: " + zwaan_last_error_message());
        zwaan_model_free(model);
        return;
    }
    check(ctx->runner->has_recurrent_state(), tag + " has_recurrent_state");
    if (expect_qsa) { check(ctx->runner->qsa_active(), tag + " qsa_active"); }

    const std::vector<zwaan_token_t> prompt = {3, 4, 5, 6, 3, 4, 5, 6, 3, 4};
    const size_t max_new = 14;
    const auto ref = ref_greedy_generate(ctx, 0, prompt, max_new);
    check(ref.size() == max_new, tag + " ref len ok");

    // 1. Default-OFF exact parity & zero spec overhead.
    zwaan_context_reset(ctx);
    zwaan_spec_ngram_params_t p_off = zwaan_spec_ngram_default_params();
    std::vector<zwaan_token_t> out_off(max_new);
    size_t n_off = 0;
    zwaan_spec_ngram_stats_t s_off{};
    check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), max_new, nullptr, 0,
                                    &p_off, out_off.data(), out_off.size(), &n_off, &s_off) == ZWAAN_STATUS_OK &&
          n_off == max_new && out_off == ref && s_off.draft_proposals == 0 && s_off.rollback_calls == 0 &&
          s_off.verify_steps == 0 && s_off.output_tokens == max_new,
          tag + " default-OFF exact parity & zero spec ops");

    // 2. Enabled speculative decode (n_gram_min=1..4, max_draft=4): exact greedy parity + verify stats.
    zwaan_context_reset(ctx);
    zwaan_spec_ngram_params_t p_on = zwaan_spec_ngram_default_params();
    p_on.enabled = true; p_on.n_gram_min = 1; p_on.n_gram_max = 4; p_on.max_draft_tokens = 4;
    std::vector<zwaan_token_t> out_on(max_new);
    size_t n_on = 0;
    zwaan_spec_ngram_stats_t s_on{};
    check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), max_new, nullptr, 0,
                                    &p_on, out_on.data(), out_on.size(), &n_on, &s_on) == ZWAAN_STATUS_OK &&
          n_on == max_new && out_on == ref && s_on.verify_steps > 0 && s_on.draft_proposals > 0 &&
          s_on.output_tokens == max_new && s_on.total_us > 0,
          tag + " enabled greedy parity & verify stats");

    // 2b. Force rollback+replay explicitly if prompt 1 happened to accept everything (e.g., mamba full-accept).
    uint64_t total_rb = s_on.rollback_calls;
    uint64_t total_acc = s_on.draft_accepted;
    uint64_t total_props = s_on.draft_proposals;
    if (total_rb == 0) {
        const std::vector<zwaan_token_t> p_alt = {
            ref[0], 11, 12, ref[0], 13, 14, ref[0], 15, 16, ref[0]
        };
        const auto ref_alt = ref_greedy_generate(ctx, 0, p_alt, 12);
        zwaan_context_reset(ctx);
        std::vector<zwaan_token_t> out_alt(12);
        size_t n_alt = 0;
        zwaan_spec_ngram_stats_t s_alt{};
        check(zwaan_spec_ngram_generate(ctx, 0, p_alt.data(), p_alt.size(), 12, nullptr, 0,
                                        &p_on, out_alt.data(), out_alt.size(), &n_alt, &s_alt) == ZWAAN_STATUS_OK &&
              n_alt == 12 && out_alt == ref_alt,
              tag + " alt rollback prompt greedy parity");
        total_rb += s_alt.rollback_calls;
        total_acc += s_alt.draft_accepted;
        total_props += s_alt.draft_proposals;
    }
    check(total_rb > 0 && total_props > 0, tag + " exercised verify + rollback/replay");
    // Re-run turn1 state cleanly before multi-turn continuation.
    zwaan_context_reset(ctx);
    check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), max_new, nullptr, 0,
                                    &p_on, out_on.data(), out_on.size(), &n_on, &s_on) == ZWAAN_STATUS_OK &&
          n_on == max_new && out_on == ref,
          tag + " turn1 re-run parity");

    // 3. Multi-turn continuation directly on seq_id=0 after speculative rollback/replay (no reset).
    zwaan_pos_t pmax_t1 = -1;
    check(zwaan_kv_seq_pos_max(ctx, 0, &pmax_t1) == ZWAAN_STATUS_OK && pmax_t1 >= static_cast<zwaan_pos_t>(prompt.size()),
          tag + " turn1 pos_max valid");
    const size_t t1_eval = static_cast<size_t>(pmax_t1 + 1) - prompt.size();
    const std::vector<zwaan_token_t> turn2_prompt = {7, 8, 9, 7, 8, 9, 7, 8};
    std::vector<zwaan_token_t> out_t2(8);
    size_t n_t2 = 0;
    zwaan_spec_ngram_stats_t s_t2{};
    check(zwaan_spec_ngram_generate(ctx, 0, turn2_prompt.data(), turn2_prompt.size(), 8, nullptr, 0,
                                    &p_on, out_t2.data(), out_t2.size(), &n_t2, &s_t2) == ZWAAN_STATUS_OK &&
          n_t2 == 8 && !zwaan_context_is_invalid(ctx),
          tag + " multi-turn continuation ok");
    std::vector<zwaan_token_t> combined_prompt = prompt;
    combined_prompt.insert(combined_prompt.end(), out_on.begin(),
                           out_on.begin() + static_cast<std::ptrdiff_t>(std::min(t1_eval, out_on.size())));
    combined_prompt.insert(combined_prompt.end(), turn2_prompt.begin(), turn2_prompt.end());
    const auto ref_t2 = ref_greedy_generate(ctx, 0, combined_prompt, 8);
    check(out_t2 == ref_t2, tag + " multi-turn continuation exact greedy parity");

    // 4. Stop-token trim parity & state validity.
    zwaan_context_reset(ctx);
    const std::vector<zwaan_token_t> stops = {ref[3]};
    std::vector<zwaan_token_t> out_st(max_new);
    size_t n_st = 0;
    zwaan_spec_ngram_stats_t s_st{};
    check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), max_new, stops.data(), stops.size(),
                                    &p_on, out_st.data(), out_st.size(), &n_st, &s_st) == ZWAAN_STATUS_OK &&
          n_st == 4 && out_st[3] == ref[3] && !zwaan_context_is_invalid(ctx),
          tag + " stop-token trim exact");

    // 5. Partial-accept / zero-accept replay coverage with max_draft_tokens=1..4 on second repeating prompt.
    zwaan_context_reset(ctx);
    const std::vector<zwaan_token_t> prompt_k1 = {2, 3, 4, 2, 3, 4, 2, 3};
    const auto ref_k1 = ref_greedy_generate(ctx, 0, prompt_k1, 10);
    zwaan_context_reset(ctx);
    zwaan_spec_ngram_params_t p_k1 = zwaan_spec_ngram_default_params();
    p_k1.enabled = true; p_k1.n_gram_min = 1; p_k1.n_gram_max = 2; p_k1.max_draft_tokens = 2;
    std::vector<zwaan_token_t> out_k1(10);
    size_t n_k1 = 0;
    zwaan_spec_ngram_stats_t s_k1{};
    check(zwaan_spec_ngram_generate(ctx, 0, prompt_k1.data(), prompt_k1.size(), 10, nullptr, 0,
                                    &p_k1, out_k1.data(), out_k1.size(), &n_k1, &s_k1) == ZWAAN_STATUS_OK &&
          n_k1 == 10 && out_k1 == ref_k1,
          tag + " k=2 repeating parity");

    // 6. Confirm zero leaked sequence slots (n_seq_max=1 -> OutOfMemory on BOTH KV and pure-recurrent !has_kv_).
    zwaan_seq_id_t extra_sid = -1;
    const zwaan_status_t slot_st = zwaan_seq_create(ctx, -1, &extra_sid);
    const std::string slot_err = zwaan_last_error_message();
    check(slot_st == ZWAAN_STATUS_OUT_OF_MEMORY &&
          extra_sid == -1 && slot_err.find("no free sequence slots") != std::string::npos,
          tag + " zero leaked seq slots (n_seq_max=1, OutOfMemory)");

    // 7. Healthy SharedImmutable QSA partial tail is now COW-safe (qsa_kpool copied atomically).
    if (expect_qsa && paged_kv) {
        zwaan_context_reset(ctx);
        const std::vector<zwaan_token_t> p5 = {3, 4, 5, 6, 7};
        check(zwaan_eval_prefill(ctx, 0, p5.data(), p5.size(), 0, true) == ZWAAN_STATUS_OK,
              tag + " qsa partial prefill ok");
        check(ctx->runner->seq_seal_prefix(0, 5).ok(), tag + " qsa seal partial tail ok");
        check(!ctx->runner->has_shared_qsa_partial_tail(0), tag + " healthy sealed QSA partial tail allowed");
        const std::vector<zwaan_token_t> p_ext = {3, 4, 5, 6, 3, 4};
        std::vector<zwaan_token_t> out_sh(6);
        size_t n_sh = 0;
        zwaan_spec_ngram_stats_t s_sh{};
        const zwaan_status_t sst = zwaan_spec_ngram_generate(
            ctx, 0, p_ext.data(), p_ext.size(), 6, nullptr, 0, &p_on, out_sh.data(), out_sh.size(), &n_sh, &s_sh);
        std::vector<zwaan_token_t> full_p = p5;
        full_p.insert(full_p.end(), p_ext.begin(), p_ext.end());
        const auto ref_sh = ref_greedy_generate(ctx, 0, full_p, 6);
        check(sst == ZWAAN_STATUS_OK && n_sh == 6 && out_sh == ref_sh && !zwaan_context_is_invalid(ctx),
              tag + " sealed QSA partial tail COW spec decode exact greedy parity");
    }

    std::printf("[SPEC-HYB] %-18s props=%llu acc=%llu verify=%llu rb=%llu tot_rb=%llu total_us=%llu\n",
                tag.c_str(),
                static_cast<unsigned long long>(s_on.draft_proposals),
                static_cast<unsigned long long>(s_on.draft_accepted),
                static_cast<unsigned long long>(s_on.verify_steps),
                static_cast<unsigned long long>(s_on.rollback_calls),
                static_cast<unsigned long long>(total_rb),
                static_cast<unsigned long long>(s_on.total_us));
    (void)total_acc;

    zwaan_context_free(ctx);
    zwaan_model_free(model);
}

void test_recurrent_hybrid_e2e(zwaan_engine_t * eng) {
    const std::string q35 = write_tiny_qwen35_gguf();
    run_recurrent_spec_suite(eng, q35, "qwen35", false, false);
    run_recurrent_spec_suite(eng, q35, "qwen35", true, false);

    const std::string q4e = write_tiny_qwen4exp_gguf();
    run_recurrent_spec_suite(eng, q4e, "qwen4exp", false, true);
    run_recurrent_spec_suite(eng, q4e, "qwen4exp", true, true);

    const std::string m1 = write_tiny_mamba_gguf();
    run_recurrent_spec_suite(eng, m1, "mamba", false, false);

    // Fix 1 + Fix 2 E2E: default empty-domain hybrid fork + partial-block QSA COW bit-exact logits!
    {
        zwaan_model_params_t mp = zwaan_model_default_params();
        mp.n_gpu_layers = 0;
        zwaan_model_t * model = nullptr;
        if (zwaan_model_load(eng, q4e.c_str(), &mp, &model) != ZWAAN_STATUS_OK || !model) {
            check(false, "q4e cow load failed");
            return;
        }
        zwaan::native::Qwen2ContextConfig rc{};
        rc.n_ctx = 64; rc.n_ubatch = 32; rc.n_seq_max = 2;
        rc.n_threads = 1; rc.n_threads_batch = 1;
        rc.kv_type_k = GGML_TYPE_F32; rc.kv_type_v = GGML_TYPE_F32;
        rc.kv_offload = false; rc.attn_dispatch = zwaan::native::AttentionDispatch::Standard;
        rc.paged_kv = true; rc.g3_abi_boundary = false;
        rc.paged_block_size = 16; rc.paged_host_blocks = 12;
        std::unique_ptr<zwaan::native::Qwen2Runner> runner;
        const auto cr = zwaan::native::Qwen2Runner::create(*model->weights, rc, runner);
        check(cr.ok() && runner && runner->qsa_active(), "q4e cow runner created with qsa_active");
        if (cr.ok() && runner) {
            const std::vector<int32_t> p9 = {3, 4, 5, 6, 7, 8, 9, 10, 11};
            const std::vector<int32_t> ext = {12, 13, 14, 15, 16};
            std::vector<int32_t> full_p = p9;
            full_p.insert(full_p.end(), ext.begin(), ext.end());
            // Baseline (no fork, no COW) logits.
            check(runner->eval_seq_tokens(0, full_p.data(), full_p.size(), 0, true).ok(), "q4e base eval ok");
            const float * bl_ptr = runner->logits_data(-1);
            const std::vector<float> bl(bl_ptr, bl_ptr + runner->vocab_size());
            // Fork partial tail block (9 % 16 != 0) with DEFAULT EMPTY isolation_domain!
            check(runner->reset().ok(), "q4e cow reset ok");
            check(runner->eval_seq_tokens(0, p9.data(), p9.size(), 0, false).ok(), "q4e cow p9 ok");
            int32_t s1 = -1, reused = 0;
            check(runner->seq_create(-1, s1).ok() && s1 == 1, "q4e cow seq1 create ok");
            check(runner->seq_fork_prefix(0, s1, 9, reused).ok() && reused == 9,
                  "default empty-domain hybrid fork_seq_prefix succeeds");
            // Both seq 0 and seq 1 trigger COW on the partial tail block (kpool=2 raw keys must be copied!).
            const uint64_t cow_before = runner->paged_kv_cache().stats().cow_copies;
            check(runner->eval_seq_tokens(0, ext.data(), ext.size(), 9, true).ok(), "q4e cow seq0 ext ok");
            const float * s0_ptr = runner->logits_data(-1);
            float mad0 = 0.0f;
            for (int32_t v = 0; v < runner->vocab_size(); ++v) {
                mad0 = std::max(mad0, std::fabs(s0_ptr[v] - bl[static_cast<size_t>(v)]));
            }
            check(runner->eval_seq_tokens(s1, ext.data(), ext.size(), 9, true).ok(), "q4e cow seq1 ext ok");
            const float * s1_ptr = runner->logits_data(-1);
            float mad1 = 0.0f;
            for (int32_t v = 0; v < runner->vocab_size(); ++v) {
                mad1 = std::max(mad1, std::fabs(s1_ptr[v] - bl[static_cast<size_t>(v)]));
            }
            const uint64_t cow_after = runner->paged_kv_cache().stats().cow_copies;
            char mbuf[96];
            std::snprintf(mbuf, sizeof(mbuf), "%.3e/%.3e", static_cast<double>(mad0), static_cast<double>(mad1));
            // Z77-FAOFF-01: Standard (F32, FA=OFF) slot relocation shifts reduction order by 1-2 ULPs (0x1p-24);
            // FA=ON F16 KV check below enforces strict bit-exact mad0 == 0.0f && mad1 == 0.0f.
            check(cow_after > cow_before && mad0 <= 2e-7f && mad1 <= 2e-7f,
                  std::string("q4e partial-block COW Standard(Z77-FAOFF-01) logits (mad=") + mbuf + ")");
            // Strict bit-exact FlashAttn (F16 KV) partial-block COW check.
#include "test_zwaan_spec_ngram_qsa_fa.inl"
            // Cross-tenant isolation MUST still deny mismatched explicit domains.
            check(runner->reset().ok(), "q4e iso reset ok");
            check(runner->seq_set_isolation_domain(0, "tenant_a").ok(), "q4e set tenant_a");
            check(runner->seq_set_isolation_domain(s1, "tenant_b").ok(), "q4e set tenant_b");
            check(runner->eval_seq_tokens(0, p9.data(), p9.size(), 0, false).ok(), "q4e iso p9 ok");
            check(!runner->seq_fork_prefix(0, s1, 9, reused).ok(), "q4e cross-tenant fork denied");
            check(runner->seq_destroy(s1).ok(), "q4e destroy s1 ok");
            // Explicit domain vs empty default domain MUST also be denied.
            int32_t s2 = -1;
            check(runner->seq_create(-1, s2).ok() && s2 == 1, "q4e create s2 ok");
            check(!runner->seq_fork_prefix(0, s2, 9, reused).ok(), "q4e explicit-vs-empty domain fork denied");
            check(runner->seq_destroy(s2).ok(), "q4e destroy s2 ok");
        }
        runner.reset();
        zwaan_model_free(model);
    }
}

void test_real_smollm2_workloads(zwaan_engine_t * eng) {
    const std::string model_path = "/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/models/z4-validation/SmolLM2-135M-Instruct-Q4_0.gguf";
    if (!std::filesystem::exists(model_path)) {
        std::printf("[SKIP] SmolLM2-135M not found locally\n");
        return;
    }

    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * model = nullptr;
    if (zwaan_model_load(eng, model_path.c_str(), &mp, &model) != ZWAAN_STATUS_OK || !model) {
        check(false, std::string("SmolLM2 load failed: ") + zwaan_last_error_message());
        return;
    }
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 128; cp.n_ubatch = 128; cp.n_seq_max = 1;
    cp.n_threads = 2; cp.n_threads_batch = 2; cp.kv_offload = false; cp.flash_attn = true;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(model, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx) {
        check(false, std::string("SmolLM2 ctx failed: ") + zwaan_last_error_message());
        zwaan_model_free(model);
        return;
    }

    struct Workload { const char * name; const char * text; size_t max_new; bool expect_accept; };
    const Workload workloads[] = {
        {"code",
         "def add(a, b):\n    return a + b\ndef sub(a, b):\n    return a - b\ndef mul(a, b):\n    return",
         24, false},
        {"repetitive_text",
         "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta",
         24, true},
        {"natural_language",
         "The capital of France is Paris, and the capital of Germany is Berlin. The capital of Italy is",
         20, false},
        {"reasoning",
         "Step 1: Compute 2 + 2 = 4. Step 2: Compute 4 + 2 = 6. Step 3: Compute 6 + 2 =",
         20, false},
    };

    for (const auto & wl : workloads) {
        zwaan_token_t pbuf[128] = {0};
        size_t n_prompt = 0;
        const zwaan_status_t tst = zwaan_tokenize(model, wl.text, std::strlen(wl.text), true, false, pbuf, 128, &n_prompt);
        check(tst == ZWAAN_STATUS_OK && n_prompt > 4, std::string("tokenize ") + wl.name);
        std::vector<zwaan_token_t> prompt(pbuf, pbuf + n_prompt);

        const auto ref = ref_greedy_generate(ctx, 0, prompt, wl.max_new);
        check(ref.size() == wl.max_new, std::string(wl.name) + " ref len ok");

        zwaan_context_reset(ctx);
        zwaan_spec_ngram_params_t p_off = zwaan_spec_ngram_default_params();
        std::vector<zwaan_token_t> out_off(wl.max_new);
        size_t n_off = 0;
        zwaan_spec_ngram_stats_t s_off{};
        check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), wl.max_new, nullptr, 0,
                                        &p_off, out_off.data(), out_off.size(), &n_off, &s_off) == ZWAAN_STATUS_OK &&
              n_off == wl.max_new && out_off == ref && s_off.draft_proposals == 0,
              std::string(wl.name) + " default-OFF parity & zero proposals");

        zwaan_context_reset(ctx);
        zwaan_spec_ngram_params_t p_on = zwaan_spec_ngram_default_params();
        p_on.enabled = true; p_on.n_gram_min = 2; p_on.n_gram_max = 4; p_on.max_draft_tokens = 4;
        std::vector<zwaan_token_t> out_on(wl.max_new);
        size_t n_on = 0;
        zwaan_spec_ngram_stats_t s_on{};
        check(zwaan_spec_ngram_generate(ctx, 0, prompt.data(), prompt.size(), wl.max_new, nullptr, 0,
                                        &p_on, out_on.data(), out_on.size(), &n_on, &s_on) == ZWAAN_STATUS_OK &&
              n_on == wl.max_new && out_on == ref,
              std::string(wl.name) + " enabled exact greedy parity");
        if (wl.expect_accept) {
            check(s_on.draft_proposals > 0 && s_on.draft_accepted > 0 && s_on.acceptance_rate > 0.0,
                  std::string(wl.name) + " achieves non-zero draft acceptance");
        }
        std::printf("[NGRAM-WL] %-16s prompt=%zu gen=%zu props=%llu acc=%llu rate=%.3f verify=%llu rb=%llu verify_us=%llu tok_s=%.1f off_tok_s=%.1f\n",
                    wl.name, n_prompt, n_on,
                    static_cast<unsigned long long>(s_on.draft_proposals),
                    static_cast<unsigned long long>(s_on.draft_accepted),
                    s_on.acceptance_rate,
                    static_cast<unsigned long long>(s_on.verify_steps),
                    static_cast<unsigned long long>(s_on.rollback_calls),
                    static_cast<unsigned long long>(s_on.verify_us),
                    s_on.effective_tok_s,
                    s_off.effective_tok_s);
    }

    zwaan_context_free(ctx);
    zwaan_model_free(model);
}

void test_unverified_identity_live_rollback() {
    using namespace zwaan::native;
    ZwaanBufferPool pool;
    RecurrentStoreConfig rc{};
    rc.schema.kind = RecurrentStateKind::DeltaNet;
    rc.schema.recurrent_layers = 1;
    rc.n_seq_max = 2;
    rc.offload_to_gpu = false;
    rc.compat.model_identity_verified = false;
    rc.compat.model_sha256.clear();
    rc.compat.model_sampled_fingerprint = "sampled-fp-v1:deadbeef";
    rc.compat.arch_name = "qwen4exp";
    rc.compat.arch_kind = "Qwen4Exp";
    RecurrentLayerSpec ls{};
    ls.layer_idx = 0; ls.is_recurrent = true; ls.conv_cols = 3; ls.conv_channels = 8; ls.ssm_elems = 16;
    rc.layers = {ls};

    RecurrentStateStore s1, s2;
    std::string err;
    check(s1.allocate(pool, nullptr, nullptr, nullptr, rc, &err) == RecurrentStatus::Ok, "unv alloc s1");
    check(s2.allocate(pool, nullptr, nullptr, nullptr, rc, &err) == RecurrentStatus::Ok, "unv alloc s2");
    int32_t seq1 = -1;
    check(s1.is_seq_active(0) && s1.create_seq(1, seq1, &err) == RecurrentStatus::Ok && s2.is_seq_active(0),
          "unv create seqs");
    check(s1.set_seq_isolation_domain(0, "domA") == RecurrentStatus::Ok &&
          s1.set_seq_isolation_domain(1, "domA") == RecurrentStatus::Ok &&
          s2.set_seq_isolation_domain(0, "domA") == RecurrentStatus::Ok, "unv set domA");

    RecurrentStateSnapshot snap{};
    check(s1.save_seq_snapshot(0, snap, &err) == RecurrentStatus::Ok && snap.valid, "unv save snap");
    StateCompatDescriptor cur = rc.compat;
    cur.isolation_domain = "domA";
    // Default (cross-context / checkpoint) MUST still fail closed!
    check(s1.restore_seq_snapshot(0, snap, cur, StateTransitionKind::ReuseInPlace, false, &err)
              == RecurrentStatus::IncompatibleState, "unv default allow=false rejected");
    check(!evaluate_state_compatibility(snap.compat, cur, StateTransitionKind::ReuseInPlace).compatible(),
          "unv eval_compat default rejected");
    // Exact same live store/seq/gen/domain/fingerprint/checksum MUST succeed with opt-in flag!
    check(s1.restore_seq_snapshot(0, snap, cur, StateTransitionKind::ReuseInPlace, false, &err, true)
              == RecurrentStatus::Ok, "unv live same-seq rollback ok: " + err);
    // Negative controls even with allow_unverified_same_seq_live=true:
    check(s2.restore_seq_snapshot(0, snap, cur, StateTransitionKind::ReuseInPlace, false, &err, true)
              == RecurrentStatus::IncompatibleState, "unv cross-store rejected");
    check(s1.restore_seq_snapshot(1, snap, cur, StateTransitionKind::ReuseInPlace, false, &err, true)
              == RecurrentStatus::IncompatibleState, "unv cross-seq same-domain rejected");
    check(s1.restore_seq_snapshot(0, snap, cur, StateTransitionKind::LosslessPhysicalMove, true, &err, true)
              == RecurrentStatus::IncompatibleState, "unv physical-move transition rejected");
    StateCompatDescriptor bad_fp = cur; bad_fp.model_sampled_fingerprint = "sampled-fp-v1:other";
    check(s1.restore_seq_snapshot(0, snap, bad_fp, StateTransitionKind::ReuseInPlace, false, &err, true)
              == RecurrentStatus::IncompatibleState, "unv fingerprint mismatch rejected");
    StateCompatDescriptor bad_dom = cur; bad_dom.isolation_domain = "domB";
    check(s1.restore_seq_snapshot(0, snap, bad_dom, StateTransitionKind::ReuseInPlace, false, &err, true)
              == RecurrentStatus::IncompatibleState, "unv domain mismatch rejected");
    StateCompatDescriptor mixed_v = cur; mixed_v.model_identity_verified = true;
    check(s1.restore_seq_snapshot(0, snap, mixed_v, StateTransitionKind::ReuseInPlace, false, &err, true)
              == RecurrentStatus::IncompatibleState, "unv mixed verified rejected");
    RecurrentStateSnapshot corrupt = snap; corrupt.checksum ^= 1ULL;
    check(s1.restore_seq_snapshot(0, corrupt, cur, StateTransitionKind::ReuseInPlace, false, &err, true)
              == RecurrentStatus::IntegrityMismatch, "unv corrupt checksum rejected");
    check(s1.reset_seq(0, &err) == RecurrentStatus::Ok, "unv reset seq0 bumps gen");
    check(s1.restore_seq_snapshot(0, snap, cur, StateTransitionKind::ReuseInPlace, false, &err, true)
              == RecurrentStatus::IncompatibleState, "unv stale seq_gen rejected");
}

} // namespace

int main() {
    test_matcher_unit();

    zwaan_engine_params_t ep = zwaan_engine_default_params();
    ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || !eng) {
        std::fprintf(stderr, "zwaan_engine_create failed: %s\n", zwaan_last_error_message());
        return 1;
    }
    test_synthetic_e2e(eng);
    test_recurrent_hybrid_e2e(eng);
    test_unverified_identity_live_rollback();
    test_real_smollm2_workloads(eng);
    zwaan_engine_free(eng);

    std::printf("[SPEC-NGRAM] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
