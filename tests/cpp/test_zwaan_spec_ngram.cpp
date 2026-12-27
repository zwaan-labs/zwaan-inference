// Zwaan Wave 2.5b — Opt-In Prompt-Lookup N-gram Speculative Drafter Test Suite.
// Covers:
//   - Bounded suffix matcher unit tests (default-OFF, n_gram_min/max, window, most-recent, rejects)
//   - Synthetic 2-layer Llama GGUF E2E (default-OFF parity, enabled greedy parity, stop trim, KV rollback)
//   - Real SmolLM2-135M-Instruct-Q4_0.gguf CPU-only across all 4 workloads:
//       code, repetitive_text, natural_language, reasoning
//   - Zero-overhead default-OFF invariant and fail-closed error handling.

#include "zwaan_engine.h"
#include "zwaan_spec.h"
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
    test_real_smollm2_workloads(eng);
    zwaan_engine_free(eng);

    std::printf("[SPEC-NGRAM] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
