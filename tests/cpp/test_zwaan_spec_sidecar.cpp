// Zwaan Z10-Final D-SUB-4(e) Speculative Sidecar Verification Test Suite.
// Covers: eagle3 (own + borrowed target weights + d2t vocab scatter), gemma4-assistant
// (mixed SWA/global + rope_freqs + nextn_proj_pre/post), opt-in zero-overhead hidden-state
// capture in Qwen2Runner, coordinated target+draft KV rollback, admission rejection,
// malformed GGUF rejects, and C99 POD ABI version/struct_size checks.

#include "zwaan_engine.h"
#include "zwaan_spec.h"
#include "zwaan_native_abi_internal.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s (spec='%s', eng='%s')\n",
                     msg.c_str(), zwaan_spec_last_error_message(), zwaan_last_error_message());
    }
}

bool finite_nondeg(const float * p, size_t n, bool allow_neg_inf = false) {
    if (!p || n == 0) { return false; }
    float mn = 1e30f, mx = -1e30f;
    size_t act = 0;
    for (size_t i = 0; i < n; ++i) {
        if (allow_neg_inf && p[i] == -std::numeric_limits<float>::infinity()) { continue; }
        if (!std::isfinite(p[i])) { return false; }
        mn = std::min(mn, p[i]);
        mx = std::max(mx, p[i]);
        ++act;
    }
    return act >= 2u && (mx - mn) > 1e-6f;
}

bool vec_close(const float * a, const float * b, size_t n, float eps = 1e-5f) {
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(a[i] - b[i]) > eps) { return false; }
    }
    return true;
}

struct SynTensor {
    ggml_tensor * t = nullptr;
    std::vector<uint8_t> data;
};

struct GgufBuilder {
    gguf_context * g = gguf_init_empty();
    ggml_context * c = ggml_init({ggml_tensor_overhead() * 256u + 4096u, nullptr, true});
    std::vector<SynTensor> tensors;
    std::mt19937 rng{0xE3A61E3u};

    ~GgufBuilder() {
        if (c) { ggml_free(c); }
        if (g) { gguf_free(g); }
    }

    void add_f32_2d(const char * name, int64_t ne0, int64_t ne1, float scale = 0.15f) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        std::normal_distribution<float> nd(0.0f, scale);
        std::vector<float> vals(static_cast<size_t>(ne0 * ne1));
        for (float & v : vals) { v = nd(rng); }
        SynTensor st{t, std::vector<uint8_t>(vals.size() * sizeof(float))};
        std::memcpy(st.data.data(), vals.data(), st.data.size());
        t->data = st.data.data();
        tensors.push_back(std::move(st));
        gguf_add_tensor(g, tensors.back().t);
    }

    void add_f32_1d(const char * name, int64_t ne0, float fill_val) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        std::vector<float> vals(static_cast<size_t>(ne0), fill_val);
        SynTensor st{t, std::vector<uint8_t>(vals.size() * sizeof(float))};
        std::memcpy(st.data.data(), vals.data(), st.data.size());
        t->data = st.data.data();
        tensors.push_back(std::move(st));
        gguf_add_tensor(g, tensors.back().t);
    }

    void add_i64_1d(const char * name, const std::vector<int64_t> & vals) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_I64, static_cast<int64_t>(vals.size()));
        ggml_set_name(t, name);
        SynTensor st{t, std::vector<uint8_t>(vals.size() * sizeof(int64_t))};
        std::memcpy(st.data.data(), vals.data(), st.data.size());
        t->data = st.data.data();
        tensors.push_back(std::move(st));
        gguf_add_tensor(g, tensors.back().t);
    }

    bool save(const std::string & path) {
        return gguf_write_to_file(g, path.c_str(), false);
    }
};

std::string make_tmp_path(const char * tag) {
    return "/tmp/zwaan_spec_" + std::string(tag) + "_" + std::to_string(::getpid()) + ".gguf";
}

void write_target_llama_gguf(const std::string & path, int64_t n_embd, int64_t n_vocab, int64_t n_layers) {
    GgufBuilder b;
    const int64_t n_head = 2, n_head_kv = 2, n_ff = n_embd * 2;
    gguf_set_val_str(b.g, "general.architecture", "llama");
    gguf_set_val_u32(b.g, "llama.block_count", static_cast<uint32_t>(n_layers));
    gguf_set_val_u32(b.g, "llama.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(b.g, "llama.feed_forward_length", static_cast<uint32_t>(n_ff));
    gguf_set_val_u32(b.g, "llama.context_length", 64);
    gguf_set_val_u32(b.g, "llama.attention.head_count", static_cast<uint32_t>(n_head));
    gguf_set_val_u32(b.g, "llama.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
    gguf_set_val_f32(b.g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(b.g, "llama.rope.freq_base", 10000.0f);
    std::vector<const char *> toks;
    std::vector<std::string> tok_s;
    std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
    std::vector<int32_t> ttypes(static_cast<size_t>(n_vocab), 1);
    tok_s.reserve(static_cast<size_t>(n_vocab));
    for (int64_t i = 0; i < n_vocab; ++i) {
        tok_s.push_back("t" + std::to_string(i));
        toks.push_back(tok_s.back().c_str());
    }
    gguf_set_val_str(b.g, "tokenizer.ggml.model", "gpt2");
    gguf_set_arr_str(b.g, "tokenizer.ggml.tokens", toks.data(), toks.size());
    const char * merges[1] = {"t0 t1"};
    gguf_set_arr_str(b.g, "tokenizer.ggml.merges", merges, 1);
    gguf_set_arr_data(b.g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(b.g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
    b.add_f32_2d("token_embd.weight", n_embd, n_vocab, 0.2f);
    b.add_f32_1d("output_norm.weight", n_embd, 1.0f);
    b.add_f32_2d("output.weight", n_embd, n_vocab, 0.2f);
    for (int64_t i = 0; i < n_layers; ++i) {
        auto p = [&](const char * s) { return "blk." + std::to_string(i) + "." + s; };
        b.add_f32_1d(p("attn_norm.weight").c_str(), n_embd, 1.0f);
        b.add_f32_2d(p("attn_q.weight").c_str(), n_embd, n_embd);
        b.add_f32_2d(p("attn_k.weight").c_str(), n_embd, n_embd);
        b.add_f32_2d(p("attn_v.weight").c_str(), n_embd, n_embd);
        b.add_f32_2d(p("attn_output.weight").c_str(), n_embd, n_embd);
        b.add_f32_1d(p("ffn_norm.weight").c_str(), n_embd, 1.0f);
        b.add_f32_2d(p("ffn_gate.weight").c_str(), n_embd, n_ff);
        b.add_f32_2d(p("ffn_up.weight").c_str(), n_embd, n_ff);
        b.add_f32_2d(p("ffn_down.weight").c_str(), n_ff, n_embd);
    }
    check(b.save(path), "save synthetic target llama GGUF");
}

void write_eagle3_gguf(
        const std::string & path,
        int64_t n_embd,
        int64_t n_embd_tgt,
        int64_t n_vocab,
        int64_t n_draft_vocab,
        bool include_own_embd,
        bool include_d2t,
        bool bad_d2t,
        bool bad_extract,
        bool drop_fc,
        bool norm_before_fc = true,
        bool norm_before_res = true,
        bool underscore_enc_norm = false,
        const char * rope_scaling_type = nullptr) {
    GgufBuilder b;
    gguf_set_val_str(b.g, "general.architecture", "eagle3");
    gguf_set_val_u32(b.g, "eagle3.block_count", 1);
    gguf_set_val_u32(b.g, "eagle3.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(b.g, "eagle3.target_hidden_size", static_cast<uint32_t>(n_embd_tgt));
    gguf_set_val_u32(b.g, "eagle3.feed_forward_length", static_cast<uint32_t>(n_embd * 2));
    gguf_set_val_u32(b.g, "eagle3.vocab_size", static_cast<uint32_t>(n_vocab));
    gguf_set_val_u32(b.g, "eagle3.attention.head_count", 2);
    gguf_set_val_u32(b.g, "eagle3.attention.head_count_kv", 2);
    gguf_set_val_f32(b.g, "eagle3.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(b.g, "eagle3.rope.freq_base", 10000.0f);
    gguf_set_val_bool(b.g, "eagle3.norm_before_fc", norm_before_fc);
    gguf_set_val_bool(b.g, "eagle3.norm_before_residual", norm_before_res);
    if (rope_scaling_type) {
        gguf_set_val_str(b.g, "eagle3.rope.scaling.type", rope_scaling_type);
        gguf_set_val_f32(b.g, "eagle3.rope.scaling.factor", 2.0f);
        gguf_set_val_u32(b.g, "eagle3.rope.scaling.original_context_length", 64);
    }
    const std::vector<int32_t> ext = bad_extract ? std::vector<int32_t>{0, 1} : std::vector<int32_t>{0, 1, 2};
    gguf_set_arr_data(b.g, "eagle3.extract_layers", GGUF_TYPE_INT32, ext.data(), ext.size());
    if (!drop_fc) {
        b.add_f32_2d("fc.weight", n_embd_tgt * 3, n_embd);
    }
    if (norm_before_fc) {
        b.add_f32_1d(underscore_enc_norm ? "enc_output_norm.weight" : "enc.output_norm.weight", n_embd_tgt * 3, 1.0f);
    }
    b.add_f32_1d("output_norm.weight", n_embd, 1.0f);
    if (include_own_embd) {
        b.add_f32_2d("token_embd.weight", n_embd, n_vocab, 0.2f);
        b.add_f32_2d("output.weight", n_embd, n_draft_vocab, 0.2f);
    }
    if (include_d2t) {
        std::vector<int64_t> d2t(static_cast<size_t>(n_draft_vocab));
        for (int64_t i = 0; i < n_draft_vocab; ++i) {
            d2t[static_cast<size_t>(i)] = bad_d2t ? (n_vocab + 5) : i;
        }
        b.add_i64_1d("d2t", d2t);
    }
    b.add_f32_1d("blk.0.attn_norm.weight", n_embd, 1.0f);
    b.add_f32_1d("blk.0.attn_norm_2.weight", n_embd, 1.0f);
    b.add_f32_2d("blk.0.attn_q.weight", n_embd * 2, n_embd);
    b.add_f32_2d("blk.0.attn_k.weight", n_embd * 2, n_embd);
    b.add_f32_2d("blk.0.attn_v.weight", n_embd * 2, n_embd);
    b.add_f32_2d("blk.0.attn_output.weight", n_embd, n_embd);
    b.add_f32_1d("blk.0.ffn_norm.weight", n_embd, 1.0f);
    b.add_f32_2d("blk.0.ffn_gate.weight", n_embd, n_embd * 2);
    b.add_f32_2d("blk.0.ffn_up.weight", n_embd, n_embd * 2);
    b.add_f32_2d("blk.0.ffn_down.weight", n_embd * 2, n_embd);
    check(b.save(path), "save synthetic eagle3 GGUF");
}

void write_gemma4_assistant_gguf(const std::string & path, int64_t n_embd, int64_t n_tgt, int64_t n_vocab, bool include_kv = true) {
    GgufBuilder b;
    gguf_set_val_str(b.g, "general.architecture", "gemma4-assistant");
    gguf_set_val_u32(b.g, "gemma4-assistant.block_count", 2);
    gguf_set_val_u32(b.g, "gemma4-assistant.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(b.g, "gemma4-assistant.embedding_length_out", static_cast<uint32_t>(n_tgt));
    gguf_set_val_u32(b.g, "gemma4-assistant.feed_forward_length", static_cast<uint32_t>(n_embd * 2));
    gguf_set_val_u32(b.g, "gemma4-assistant.vocab_size", static_cast<uint32_t>(n_vocab));
    gguf_set_val_u32(b.g, "gemma4-assistant.attention.head_count", 2);
    gguf_set_val_u32(b.g, "gemma4-assistant.attention.head_count_kv", 2);
    gguf_set_val_u32(b.g, "gemma4-assistant.attention.key_length", static_cast<uint32_t>(n_embd));       // global hd = 16
    gguf_set_val_u32(b.g, "gemma4-assistant.attention.key_length_swa", static_cast<uint32_t>(n_embd / 2)); // SWA hd = 8
    gguf_set_val_u32(b.g, "gemma4-assistant.attention.sliding_window", 4);
    const std::vector<int32_t> swa = {1, 0};
    gguf_set_arr_data(b.g, "gemma4-assistant.attention.sliding_window_pattern", GGUF_TYPE_INT32, swa.data(), swa.size());
    gguf_set_val_f32(b.g, "gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(b.g, "gemma4-assistant.rope.freq_base", 10000.0f);
    gguf_set_val_f32(b.g, "gemma4-assistant.rope.freq_base_swa", 1000.0f);
    b.add_f32_2d("token_embd.weight", n_embd, n_vocab, 0.2f);
    b.add_f32_1d("output_norm.weight", n_embd, 1.0f);
    b.add_f32_1d("rope_freqs.weight", n_embd / 2, 1.0f);
    b.add_f32_2d("nextn.pre_projection.weight", n_tgt * 2, n_embd);
    b.add_f32_2d("nextn.post_projection.weight", n_embd, n_tgt);
    for (int i = 0; i < 2; ++i) {
        const int64_t lhd = (i == 0) ? (n_embd / 2) : n_embd;
        const int64_t qdim = lhd * 2;
        auto p = [&](const char * s) { return "blk." + std::to_string(i) + "." + s; };
        b.add_f32_1d(p("attn_norm.weight").c_str(), n_embd, 1.0f);
        b.add_f32_2d(p("attn_q.weight").c_str(), n_embd, qdim);
        if (include_kv) {
            b.add_f32_2d(p("attn_k.weight").c_str(), n_embd, qdim);
            b.add_f32_2d(p("attn_v.weight").c_str(), n_embd, qdim);
        }
        b.add_f32_1d(p("attn_q_norm.weight").c_str(), lhd, 1.0f);
        b.add_f32_1d(p("post_attention_norm.weight").c_str(), n_embd, 1.0f);
        b.add_f32_2d(p("attn_output.weight").c_str(), qdim, n_embd);
        b.add_f32_1d(p("ffn_norm.weight").c_str(), n_embd, 1.0f);
        b.add_f32_2d(p("ffn_gate.weight").c_str(), n_embd, n_embd * 2);
        b.add_f32_2d(p("ffn_up.weight").c_str(), n_embd, n_embd * 2);
        b.add_f32_2d(p("ffn_down.weight").c_str(), n_embd * 2, n_embd);
        b.add_f32_1d(p("post_ffw_norm.weight").c_str(), n_embd, 1.0f);
        b.add_f32_1d(p("layer_output_scale.weight").c_str(), 1, 1.0f);
    }
    check(b.save(path), "save synthetic gemma4-assistant GGUF");
}

} // namespace

int main() {
    std::vector<std::string> cleanup;
    auto reg_tmp = [&](const char * tag) {
        std::string p = make_tmp_path(tag);
        cleanup.push_back(p);
        return p;
    };

    check(zwaan_spec_abi_version() == ZWAAN_SPEC_ABI_VERSION, "spec ABI version == 1");
    zwaan_spec_params_t dp = zwaan_spec_default_params();
    check(dp.struct_size == sizeof(zwaan_spec_params_t) && dp.abi_version == ZWAAN_SPEC_ABI_VERSION, "default params versioned");

    const std::string p_tgt = reg_tmp("tgt");
    const std::string p_e3_own = reg_tmp("e3_own");
    const std::string p_e3_bor = reg_tmp("e3_bor");
    const std::string p_g4a = reg_tmp("g4a");
    const std::string p_bad_ext = reg_tmp("bad_ext");
    const std::string p_bad_d2t = reg_tmp("bad_d2t");
    const std::string p_bad_fc = reg_tmp("bad_fc");
    const std::string p_e3_yarn = reg_tmp("e3_yarn");
    const std::string p_e3_badr = reg_tmp("e3_badr");
    const std::string p_e3_badn = reg_tmp("e3_badn");
    const std::string p_g4a_nokv = reg_tmp("g4a_nokv");

    write_target_llama_gguf(p_tgt, 32, 24, 4);
    write_eagle3_gguf(p_e3_own, 32, 32, 24, 16, true, true, false, false, false);
    write_eagle3_gguf(p_e3_bor, 32, 32, 24, 24, false, false, false, false, false);
    write_gemma4_assistant_gguf(p_g4a, 16, 32, 24, true);
    write_gemma4_assistant_gguf(p_g4a_nokv, 16, 32, 24, false);
    write_eagle3_gguf(p_bad_ext, 32, 32, 24, 16, true, false, false, true, false);
    write_eagle3_gguf(p_bad_d2t, 32, 32, 24, 16, true, true, true, false, false);
    write_eagle3_gguf(p_bad_fc, 32, 32, 24, 16, true, false, false, false, true);
    write_eagle3_gguf(p_e3_yarn, 32, 32, 24, 16, true, true, false, false, false, true, true, false, "yarn");
    write_eagle3_gguf(p_e3_badr, 32, 32, 24, 16, true, true, false, false, false, true, true, false, "bogus");
    write_eagle3_gguf(p_e3_badn, 32, 32, 24, 16, true, true, false, false, false, true, true, true, nullptr);

    // 1. Live target engine + zero-overhead hidden-capture off-path.
    zwaan_engine_t * eng = nullptr;
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng != nullptr, "target engine create");
    zwaan_model_t * mdl = nullptr;
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    check(zwaan_model_load(eng, p_tgt.c_str(), &mp, &mdl) == ZWAAN_STATUS_OK && mdl != nullptr, "target model load");
    zwaan_context_t * ctx = nullptr;
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    check(zwaan_context_create(mdl, &cp, &ctx) == ZWAAN_STATUS_OK && ctx != nullptr, "target context create");
    if (!ctx) {
        if (mdl) { zwaan_model_free(mdl); }
        zwaan_engine_free(eng);
        for (const auto & f : cleanup) { std::error_code ec; std::filesystem::remove(f, ec); }
        std::printf("test_zwaan_spec_sidecar: pass=%d fail=%d\n", g_pass, g_fail);
        return 1;
    }
    check(!ctx->runner->hidden_capture_enabled(), "hidden capture default OFF");
    check(ctx->runner->hidden_capture_buffer_bytes() == 0u, "hidden capture zero alloc when OFF");
    const zwaan_token_t ptoks[3] = {1, 2, 3};
    check(zwaan_eval_prefill(ctx, 0, ptoks, 3, 0, true) == ZWAAN_STATUS_OK, "target prefill with capture OFF");
    int32_t hne = 0, hnt = 0;
    check(ctx->runner->captured_hidden(0, hne, hnt) == nullptr, "captured_hidden null when OFF");
    check(ctx->runner->hidden_capture_buffer_bytes() == 0u, "hidden capture still zero alloc post-eval");

    // 2. EAGLE-3 own weights + d2t vocab scatter + ABI mismatch + admission cap.
    zwaan_spec_params_t sp = zwaan_spec_default_params();
    sp.n_ctx = 32;
    sp.n_seq_max = 2;
    sp.abi_version = 99u;
    zwaan_spec_context_t * bad_spec = nullptr;
    check(zwaan_spec_load(eng, p_e3_own.c_str(), ctx, &sp, &bad_spec) == ZWAAN_STATUS_ABI_MISMATCH, "ABI mismatch rejected");
    sp = zwaan_spec_default_params();
    sp.n_ctx = 32;
    sp.n_seq_max = 2;
    sp.max_draft_vram_bytes = 256u;
    check(zwaan_spec_load(eng, p_e3_own.c_str(), ctx, &sp, &bad_spec) == ZWAAN_STATUS_ADMISSION_REJECTED, "admission cap rejected");

    sp.max_draft_vram_bytes = 0;
    zwaan_spec_context_t * e3 = nullptr;
    check(zwaan_spec_load(eng, p_e3_own.c_str(), ctx, &sp, &e3) == ZWAAN_STATUS_OK && e3 != nullptr, "eagle3 own load");
    zwaan_spec_info_t info{};
    info.struct_size = sizeof(info);
    info.abi_version = ZWAAN_SPEC_ABI_VERSION;
    check(zwaan_spec_get_info(e3, &info) == ZWAAN_STATUS_OK && info.arch == ZWAAN_SPEC_ARCH_EAGLE3 &&
          info.has_d2t && info.n_draft_vocab == 16 && info.n_vocab == 24, "eagle3 info matches");

    // Draft-from-target fails closed while hidden capture is OFF.
    std::vector<float> lg(24 * 3, 0.0f), hn(32 * 3, 0.0f);
    const zwaan_pos_t pos3[3] = {0, 1, 2};
    check(zwaan_spec_draft_from_target(e3, ctx, 0, ptoks, pos3, 3, lg.data(), lg.size(), hn.data(), hn.size()) ==
          ZWAAN_STATUS_INVALID_ARGUMENT, "draft_from_target fails closed when capture OFF");

    // Enable hidden capture on upstream layer_inp [0, 1, 2] -> taps [-4, 0, 1] + result_norm (-1).
    ctx->runner->set_hidden_capture_layers({-4, 0, 1, -1});
    check(zwaan_kv_rollback(ctx, 0, 0, -1) == ZWAAN_STATUS_OK, "reset target before capture");
    check(zwaan_eval_prefill(ctx, 0, ptoks, 3, 0, true) == ZWAAN_STATUS_OK, "target prefill with capture ON");
    int32_t hne_m4 = 0, hnt_m4 = 0, hne_1 = 0, hnt_1 = 0;
    const float * h_m4 = ctx->runner->captured_hidden(-4, hne_m4, hnt_m4);
    const float * h_0  = ctx->runner->captured_hidden(0, hne, hnt);
    const float * h_1  = ctx->runner->captured_hidden(1, hne_1, hnt_1);
    check(h_m4 != nullptr && hne_m4 == 32 && hnt_m4 == 3 && finite_nondeg(h_m4, 32 * 3), "captured InputEmbd (-4) shape exact & finite");
    check(h_0 != nullptr && hne == 32 && hnt == 3 && finite_nondeg(h_0, 32 * 3), "captured layer 0 shape exact & finite");
    check(h_1 != nullptr && hne_1 == 32 && hnt_1 == 3 && finite_nondeg(h_1, 32 * 3), "captured layer 1 shape exact & finite");
    check(h_m4 != nullptr && h_0 != nullptr && !vec_close(h_m4, h_0, 32 * 3), "InputEmbd (-4) differs from l_out-0");
    check(h_0 != nullptr && h_1 != nullptr && !vec_close(h_0, h_1, 32 * 3), "l_out-0 differs from l_out-1 (non-aliased)");

    check(zwaan_spec_draft_from_target(e3, ctx, 0, ptoks, pos3, 3, lg.data(), lg.size(), hn.data(), hn.size()) ==
          ZWAAN_STATUS_OK, "eagle3 draft_from_target E2E");
    check(finite_nondeg(lg.data(), 24 * 3, true), "eagle3 d2t logits finite non-degenerate");
    check(lg[20] == -std::numeric_limits<float>::infinity(), "eagle3 d2t unmapped target vocab is -INF");
    check(finite_nondeg(hn.data(), 32 * 3), "eagle3 h_next finite non-degenerate");

    // Decode step 3 + determinism check after coordinated rollback.
    const zwaan_token_t t3 = 4;
    const zwaan_pos_t p3 = 3;
    std::vector<float> lg_a(24, 0.0f), lg_b(24, 0.0f), hn_step(32, 0.0f);
    zwaan_spec_draft_request_t req{};
    req.struct_size = sizeof(req);
    req.abi_version = ZWAAN_SPEC_ABI_VERSION;
    req.seq_id = 0;
    req.tokens = &t3;
    req.positions = &p3;
    req.n_tokens = 1;
    req.g_embd = hn.data() + 2 * 32;
    req.g_embd_len = 32;
    req.out_logits = lg_a.data();
    req.out_logits_len = lg_a.size();
    req.out_h_next = hn_step.data();
    req.out_h_next_len = hn_step.size();
    check(zwaan_spec_draft_step(e3, &req) == ZWAAN_STATUS_OK, "eagle3 step 3 run A");
    zwaan_pos_t dpos = -99;
    check(zwaan_spec_rollback(e3, ctx, 0, -1, &dpos) == ZWAAN_STATUS_INVALID_ARGUMENT, "negative rollback rejected");
    check(zwaan_spec_rollback(e3, ctx, 0, 3, &dpos) == ZWAAN_STATUS_OK && dpos == 2, "coordinated rollback -> pos_max=2");
    zwaan_pos_t tpos = -99;
    check(zwaan_kv_seq_pos_max(ctx, 0, &tpos) == ZWAAN_STATUS_OK && tpos == 2, "target kv_pos_max rolled back to 2");
    req.out_logits = lg_b.data();
    check(zwaan_spec_draft_step(e3, &req) == ZWAAN_STATUS_OK, "eagle3 step 3 replay after rollback");
    check(vec_close(lg_a.data(), lg_b.data(), 24), "eagle3 replay deterministic post-rollback");

    // 3. EAGLE-3 borrowing target tok_embd / output.
    zwaan_spec_context_t * e3b = nullptr;
    check(zwaan_spec_load(eng, p_e3_bor.c_str(), ctx, &sp, &e3b) == ZWAAN_STATUS_OK && e3b != nullptr, "eagle3 borrowed target load");
    check(zwaan_spec_draft_from_target(e3b, ctx, 0, ptoks, pos3, 3, lg.data(), lg.size(), hn.data(), hn.size()) ==
          ZWAAN_STATUS_OK, "eagle3 borrowed draft_from_target E2E");
    check(finite_nondeg(lg.data(), 24 * 3), "eagle3 borrowed logits finite non-degenerate");
    zwaan_spec_free(e3b);
    zwaan_spec_free(e3);

    // 4. Gemma-4 Assistant E2E (mixed SWA + global with rope_freqs, nextn_proj_pre/post).
    zwaan_spec_context_t * g4 = nullptr;
    check(zwaan_spec_load(eng, p_g4a.c_str(), ctx, &sp, &g4) == ZWAAN_STATUS_OK && g4 != nullptr, "gemma4-assistant load");
    check(zwaan_spec_get_info(g4, &info) == ZWAAN_STATUS_OK && info.arch == ZWAAN_SPEC_ARCH_GEMMA4_ASSISTANT &&
          info.n_layers == 2 && info.n_embd == 16 && info.n_embd_target == 32, "gemma4-assistant info matches");
    std::vector<float> g4_lg(24 * 3, 0.0f), g4_hn(32 * 3, 0.0f);
    // Re-prefill target for 3 tokens so result_norm has 3 rows.
    check(zwaan_kv_rollback(ctx, 0, 0, -1) == ZWAAN_STATUS_OK, "reset target for gemma4");
    check(zwaan_eval_prefill(ctx, 0, ptoks, 3, 0, true) == ZWAAN_STATUS_OK, "target prefill for gemma4");
    // result_norm only has 1 row when compute_last_logits=true on single output; pass 1-token draft_from_target.
    const zwaan_token_t t_last = 3;
    const zwaan_pos_t p_last = 2;
    check(zwaan_spec_draft_from_target(g4, ctx, 0, &t_last, &p_last, 1, g4_lg.data(), 24, g4_hn.data(), 32) ==
          ZWAAN_STATUS_OK, "gemma4-assistant draft_from_target E2E");
    check(finite_nondeg(g4_lg.data(), 24), "gemma4-assistant logits finite non-degenerate");
    check(finite_nondeg(g4_hn.data(), 32), "gemma4-assistant h_next finite non-degenerate");
    check(zwaan_spec_rollback(g4, nullptr, 0, 1, &dpos) == ZWAAN_STATUS_OK && dpos == 0, "gemma4 draft rollback");
    check(zwaan_spec_reset_seq(g4, -1) == ZWAAN_STATUS_OK, "gemma4 reset all seqs");

    // 5. NaN input + malformed GGUF rejects.
    std::vector<float> nan_in(32, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> dummy_out(32, 0.0f);
    check(zwaan_spec_encode_features(g4, 0, nan_in.data(), 1, 32, dummy_out.data(), dummy_out.size()) ==
          ZWAAN_STATUS_INVALID_ARGUMENT, "NaN target hidden rejected");
    zwaan_spec_free(g4);

    check(zwaan_spec_load(eng, p_bad_ext.c_str(), ctx, &sp, &bad_spec) == ZWAAN_STATUS_INVALID_ARGUMENT, "bad extract_layers rejected");
    check(zwaan_spec_load(eng, p_bad_d2t.c_str(), ctx, &sp, &bad_spec) == ZWAAN_STATUS_INVALID_ARGUMENT, "out-of-range d2t rejected");
    check(zwaan_spec_load(eng, p_bad_fc.c_str(), ctx, &sp, &bad_spec) == ZWAAN_STATUS_INVALID_ARGUMENT, "missing fc.weight rejected");
    check(zwaan_spec_load(eng, p_e3_badn.c_str(), ctx, &sp, &bad_spec) == ZWAAN_STATUS_INVALID_ARGUMENT, "underscore enc_output_norm typo rejected");
    check(zwaan_spec_load(eng, p_e3_badr.c_str(), ctx, &sp, &bad_spec) == ZWAAN_STATUS_UNSUPPORTED, "unsupported rope.scaling.type rejected");
    zwaan_spec_context_t * e3y = nullptr;
    check(zwaan_spec_load(eng, p_e3_yarn.c_str(), ctx, &sp, &e3y) == ZWAAN_STATUS_OK && e3y != nullptr, "eagle3 yarn rope scaling load");
    if (e3y) {
        check(zwaan_spec_draft_from_target(e3y, ctx, 0, ptoks, pos3, 3, lg.data(), lg.size(), hn.data(), hn.size()) == ZWAAN_STATUS_OK &&
              finite_nondeg(lg.data(), 24 * 3, true), "eagle3 yarn draft_from_target E2E");
        zwaan_spec_free(e3y);
    }
    zwaan_spec_context_t * g4nk = nullptr;
    check(zwaan_spec_load(eng, p_g4a_nokv.c_str(), ctx, &sp, &g4nk) == ZWAAN_STATUS_OK && g4nk != nullptr, "gemma4 shared-kv-only load");
    if (g4nk) {
        check(zwaan_spec_draft_from_target(g4nk, ctx, 0, &t_last, &p_last, 1, g4_lg.data(), 24, g4_hn.data(), 32) == ZWAAN_STATUS_UNSUPPORTED,
              "gemma4 shared-kv-only fails closed without target KV view");
        zwaan_spec_free(g4nk);
    }
    // 5b. Gemma-4 Assistant shared-KV via SpecSession (contiguous F32/F16 + paged multi-block + incompatible fail-closed).
    {
        auto write_g4_shared = [&](const std::string & path, int64_t hd_swa, int64_t hd_glob) {
            GgufBuilder b;
            const int64_t ne = 16, ntgt = 32, nv = 24;
            gguf_set_val_str(b.g, "general.architecture", "gemma4-assistant");
            gguf_set_val_u32(b.g, "gemma4-assistant.block_count", 2);
            gguf_set_val_u32(b.g, "gemma4-assistant.embedding_length", ne);
            gguf_set_val_u32(b.g, "gemma4-assistant.embedding_length_out", ntgt);
            gguf_set_val_u32(b.g, "gemma4-assistant.feed_forward_length", ne * 2);
            gguf_set_val_u32(b.g, "gemma4-assistant.vocab_size", nv);
            gguf_set_val_u32(b.g, "gemma4-assistant.attention.head_count", 2);
            gguf_set_val_u32(b.g, "gemma4-assistant.attention.head_count_kv", 2);
            gguf_set_val_u32(b.g, "gemma4-assistant.attention.key_length", static_cast<uint32_t>(hd_glob));
            gguf_set_val_u32(b.g, "gemma4-assistant.attention.key_length_swa", static_cast<uint32_t>(hd_swa));
            gguf_set_val_u32(b.g, "gemma4-assistant.attention.sliding_window", 4);
            const std::vector<int32_t> swa = {1, 0};
            gguf_set_arr_data(b.g, "gemma4-assistant.attention.sliding_window_pattern", GGUF_TYPE_INT32, swa.data(), swa.size());
            gguf_set_val_f32(b.g, "gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-5f);
            gguf_set_val_f32(b.g, "gemma4-assistant.rope.freq_base", 10000.0f);
            gguf_set_val_f32(b.g, "gemma4-assistant.rope.freq_base_swa", 1000.0f);
            b.add_f32_2d("token_embd.weight", ne, nv, 0.2f);
            b.add_f32_1d("output_norm.weight", ne, 1.0f);
            b.add_f32_1d("rope_freqs.weight", hd_glob / 2, 1.0f);
            b.add_f32_2d("nextn.pre_projection.weight", ntgt * 2, ne);
            b.add_f32_2d("nextn.post_projection.weight", ne, ntgt);
            for (int i = 0; i < 2; ++i) {
                const int64_t lhd = (i == 0) ? hd_swa : hd_glob;
                const int64_t qdim = lhd * 2;
                auto p = [&](const char * s) { return "blk." + std::to_string(i) + "." + s; };
                b.add_f32_1d(p("attn_norm.weight").c_str(), ne, 1.0f);
                b.add_f32_2d(p("attn_q.weight").c_str(), ne, qdim);
                b.add_f32_1d(p("attn_q_norm.weight").c_str(), lhd, 1.0f);
                b.add_f32_1d(p("post_attention_norm.weight").c_str(), ne, 1.0f);
                b.add_f32_2d(p("attn_output.weight").c_str(), qdim, ne);
                b.add_f32_1d(p("ffn_norm.weight").c_str(), ne, 1.0f);
                b.add_f32_2d(p("ffn_gate.weight").c_str(), ne, ne * 2);
                b.add_f32_2d(p("ffn_up.weight").c_str(), ne, ne * 2);
                b.add_f32_2d(p("ffn_down.weight").c_str(), ne * 2, ne);
                b.add_f32_1d(p("post_ffw_norm.weight").c_str(), ne, 1.0f);
                b.add_f32_1d(p("layer_output_scale.weight").c_str(), 1, 1.0f);
            }
            check(b.save(path), "save shared-kv gemma4-assistant GGUF");
        };
        const std::string p_g4_match = p_tgt + ".g4match.gguf";
        const std::string p_g4_bad   = p_tgt + ".g4bad.gguf";
        write_g4_shared(p_g4_match, 16, 16);
        write_g4_shared(p_g4_bad,   8,  16);
        cleanup.push_back(p_g4_match);
        cleanup.push_back(p_g4_bad);

        const zwaan_token_t pr[6] = {1, 2, 3, 4, 5, 6};
        for (int mode = 0; mode < 4; ++mode) {
            const bool paged = (mode >= 2);
            const bool f16_kv = (mode == 1 || mode == 3);
            const std::string mtag = paged
                ? (f16_kv ? "paged_f16" : "paged_f32")
                : (f16_kv ? "contig_f16" : "contig_f32");
            zwaan_context_params_t tcp = zwaan_context_default_params();
            tcp.n_ctx = 64; tcp.n_batch = 64; tcp.n_ubatch = 64; tcp.n_seq_max = 2;
            tcp.n_threads = 2; tcp.n_threads_batch = 2; tcp.kv_offload = false;
            tcp.flash_attn = f16_kv;
            tcp.kv_type_k = f16_kv ? ZWAAN_KV_DTYPE_F16 : ZWAAN_KV_DTYPE_F32;
            tcp.kv_type_v = f16_kv ? ZWAAN_KV_DTYPE_F16 : ZWAAN_KV_DTYPE_F32;
            zwaan_context_t * tref = nullptr;
            zwaan_context_t * tctx = nullptr;
            if (paged) {
                zwaan_paged_kv_params_t pk = zwaan_paged_kv_default_params();
                pk.block_size = 4; pk.host_blocks = 32; pk.enable_prefix_cache = false;
                check(zwaan_context_create_paged(mdl, &tcp, &pk, &tref) == ZWAAN_STATUS_OK && tref, mtag + " ref ctx");
                check(zwaan_context_create_paged(mdl, &tcp, &pk, &tctx) == ZWAAN_STATUS_OK && tctx, mtag + " spec ctx");
            } else {
                check(zwaan_context_create(mdl, &tcp, &tref) == ZWAAN_STATUS_OK && tref, mtag + " ref ctx");
                check(zwaan_context_create(mdl, &tcp, &tctx) == ZWAAN_STATUS_OK && tctx, mtag + " spec ctx");
            }
            if (!tref || !tctx) {
                if (tref) { zwaan_context_free(tref); }
                if (tctx) { zwaan_context_free(tctx); }
                continue;
            }
            // Baseline native greedy generation via SpecSession OFF.
            zwaan_spec_session_params_t sp_off = zwaan_spec_session_default_params();
            sp_off.mode = ZWAAN_SPEC_MODE_OFF;
            zwaan_spec_session_t * s_off = nullptr;
            std::vector<zwaan_token_t> o_ref(8), o_g4(8);
            size_t g_ref = 0, g_g4 = 0;
            check(zwaan_spec_session_create(tref, nullptr, &sp_off, &s_off) == ZWAAN_STATUS_OK && s_off, mtag + " off session");
            check(zwaan_spec_session_generate(s_off, 0, pr, 6, 8, nullptr, 0, o_ref.data(), o_ref.size(), &g_ref, nullptr) == ZWAAN_STATUS_OK, mtag + " off gen");
            zwaan_spec_session_free(s_off);

            // Gemma 4 Assistant FORCE mode borrowing live target KV (must draft > 0 and match greedy output).
            zwaan_spec_session_params_t sp_g4 = zwaan_spec_session_default_params();
            sp_g4.mode = ZWAAN_SPEC_MODE_FORCE;
            sp_g4.forced_method = ZWAAN_SPEC_METHOD_GEMMA4_ASSISTANT;
            sp_g4.disabled_mask = (1u << ZWAAN_SPEC_METHOD_NGRAM);
            sp_g4.max_draft_tokens = 2;
            sp_g4.n_ctx = 64;
            zwaan_spec_session_t * s_g4 = nullptr;
            zwaan_spec_session_stats_t gs{};
            check(zwaan_spec_session_create(tctx, p_g4_match.c_str(), &sp_g4, &s_g4) == ZWAAN_STATUS_OK && s_g4, mtag + " g4 shared-kv session");
            if (s_g4) {
                check(zwaan_spec_session_generate(s_g4, 0, pr, 6, 8, nullptr, 0, o_g4.data(), o_g4.size(), &g_g4, &gs) == ZWAAN_STATUS_OK, mtag + " g4 shared-kv gen");
                check(gs.draft_proposals > 0, mtag + " g4 shared-kv drafted tokens via live target KV");
                check(g_g4 == g_ref && std::equal(o_ref.begin(), o_ref.begin() + g_ref, o_g4.begin()), mtag + " g4 shared-kv greedy parity + rollback");
                zwaan_spec_session_free(s_g4);
            }
            // Mismatched target head_dim must fail closed (0 proposals, zero crash).
            check(zwaan_context_reset(tctx) == ZWAAN_STATUS_OK, mtag + " reset before mismatch");
            zwaan_spec_session_t * s_bad = nullptr;
            zwaan_spec_session_stats_t bs{};
            check(zwaan_spec_session_create(tctx, p_g4_bad.c_str(), &sp_g4, &s_bad) == ZWAAN_STATUS_OK && s_bad, mtag + " g4 bad-hd session");
            if (s_bad) {
                check(zwaan_spec_session_generate(s_bad, 0, pr, 6, 4, nullptr, 0, o_g4.data(), o_g4.size(), &g_g4, &bs) == ZWAAN_STATUS_OK &&
                      bs.draft_proposals == 0, mtag + " g4 bad-hd fails closed with 0 proposals");
                zwaan_spec_session_free(s_bad);
            }
            zwaan_context_free(tctx);
            zwaan_context_free(tref);
        }
    }
    // 5c. Full SpecSession C-ABI E2E: FORCE(EAGLE3) & AUTO(EAGLE3) greedy parity + reset determinism.
    {
        const zwaan_token_t pr1[1] = {2};
        const zwaan_token_t pr4[4] = {1, 2, 3, 4};
        for (int pcase = 0; pcase < 2; ++pcase) {
            const zwaan_token_t * pr = (pcase == 0) ? pr1 : pr4;
            const size_t npr = (pcase == 0) ? 1u : 4u;
            const std::string tag = (pcase == 0) ? "e3_p1" : "e3_p4";
            zwaan_context_reset(ctx);
            zwaan_spec_session_params_t spo = zwaan_spec_session_default_params();
            spo.mode = ZWAAN_SPEC_MODE_OFF; spo.max_draft_tokens = 3; spo.n_ctx = 64; spo.n_seq_max = 1; spo.n_threads = 2;
            zwaan_spec_session_t * soff = nullptr;
            std::vector<zwaan_token_t> oref(8), orun(8), orep(8);
            size_t gref = 0, grun = 0, grep = 0;
            check(zwaan_spec_session_create(ctx, nullptr, &spo, &soff) == ZWAAN_STATUS_OK && soff, tag + " OFF session");
            check(soff && zwaan_spec_session_generate(soff, 0, pr, npr, 8, nullptr, 0, oref.data(), oref.size(), &gref, nullptr) == ZWAAN_STATUS_OK && gref == 8,
                  tag + " OFF generate");
            if (soff) { zwaan_spec_session_free(soff); }

            for (uint32_t mode : {ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_MODE_AUTO}) {
                const std::string mtag = tag + ((mode == ZWAAN_SPEC_MODE_FORCE) ? "_force" : "_auto");
                zwaan_context_reset(ctx);
                zwaan_spec_session_params_t spe = spo;
                spe.mode = mode;
                spe.forced_method = (mode == ZWAAN_SPEC_MODE_FORCE) ? ZWAAN_SPEC_METHOD_EAGLE3 : ZWAAN_SPEC_METHOD_NONE;
                spe.disabled_mask = (1u << ZWAAN_SPEC_METHOD_NGRAM);
                zwaan_spec_session_t * se = nullptr;
                zwaan_spec_session_stats_t st1{}, st2{};
                check(zwaan_spec_session_create(ctx, p_e3_own.c_str(), &spe, &se) == ZWAAN_STATUS_OK && se, mtag + " session");
                if (se) {
                    check(zwaan_spec_session_generate(se, 0, pr, npr, 8, nullptr, 0, orun.data(), orun.size(), &grun, &st1) == ZWAAN_STATUS_OK, mtag + " gen1");
                    check(st1.draft_proposals > 0 && st1.fallback_events == 0, mtag + " drafted with 0 fallbacks");
                    check(grun == gref && orun == oref, mtag + " greedy parity == MODE_OFF");
                    zwaan_context_reset(ctx);
                    check(zwaan_spec_session_generate(se, 0, pr, npr, 8, nullptr, 0, orep.data(), orep.size(), &grep, &st2) == ZWAAN_STATUS_OK, mtag + " gen2");
                    check(st2.draft_proposals > 0 && grep == gref && orep == oref, mtag + " repeat deterministic");
                    zwaan_spec_session_free(se);
                }
            }
        }
        ctx->runner->set_hidden_capture_layers({});
    }
    // 5d. P0-3: EAGLE-3 chunked prefill (ubatch-1/ubatch/ubatch+1/2*ubatch+1), multi-turn stop/limit,
    // interleaved seq_id=0/1 & selective reset(0) preserving seq 1.
    {
        zwaan_context_t * cctx = nullptr;
        zwaan_context_params_t ccp = zwaan_context_default_params();
        ccp.n_ctx = 64; ccp.n_batch = 4; ccp.n_ubatch = 4; ccp.n_seq_max = 2; ccp.n_threads = 2; ccp.n_threads_batch = 2;
        check(zwaan_context_create(mdl, &ccp, &cctx) == ZWAAN_STATUS_OK && cctx, "e3_chunk ctx create");
        if (cctx) {
            auto run_turn = [&](zwaan_spec_session_t * s, zwaan_seq_id_t sid,
                                const std::vector<zwaan_token_t> & pr, size_t max_new,
                                const zwaan_token_t * stops, size_t n_stops,
                                std::vector<zwaan_token_t> & out, size_t & ng,
                                zwaan_spec_session_stats_t * st, zwaan_pos_t & pos_max) -> zwaan_status_t {
                out.assign(max_new, -1); ng = 0;
                const auto rc = zwaan_spec_session_generate(
                    s, sid, pr.data(), pr.size(), max_new, stops, n_stops, out.data(), out.size(), &ng, st);
                out.resize(ng);
                (void)zwaan_kv_seq_pos_max(cctx, sid, &pos_max);
                return rc;
            };
            zwaan_spec_session_params_t spo = zwaan_spec_session_default_params();
            spo.mode = ZWAAN_SPEC_MODE_OFF; spo.max_draft_tokens = 3; spo.n_ctx = 64; spo.n_seq_max = 2; spo.n_threads = 2;
            zwaan_spec_session_params_t spf = spo;
            spf.mode = ZWAAN_SPEC_MODE_FORCE; spf.forced_method = ZWAAN_SPEC_METHOD_EAGLE3;
            spf.disabled_mask = (1u << ZWAAN_SPEC_METHOD_NGRAM);
            zwaan_spec_session_params_t spa = spo;
            spa.mode = ZWAAN_SPEC_MODE_AUTO; spa.disabled_mask = (1u << ZWAAN_SPEC_METHOD_NGRAM);

            for (size_t plen : {size_t(3), size_t(4), size_t(5), size_t(9)}) {
                std::vector<zwaan_token_t> pr(plen);
                for (size_t i = 0; i < plen; ++i) { pr[i] = static_cast<zwaan_token_t>(1 + (i % 7)); }
                zwaan_spec_session_t * so = nullptr, * sf = nullptr, * sa = nullptr;
                std::vector<zwaan_token_t> oo, of, oa; size_t go = 0, gf = 0, ga = 0;
                zwaan_pos_t po = -1, pf = -1, pa = -1; zwaan_spec_session_stats_t stf{}, sta{};
                zwaan_context_reset(cctx);
                check(zwaan_spec_session_create(cctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so &&
                      run_turn(so, 0, pr, 8, nullptr, 0, oo, go, nullptr, po) == ZWAAN_STATUS_OK, "e3_chunk OFF plen=" + std::to_string(plen));
                if (so) { zwaan_spec_session_free(so); }
                zwaan_context_reset(cctx);
                check(zwaan_spec_session_create(cctx, p_e3_own.c_str(), &spf, &sf) == ZWAAN_STATUS_OK && sf &&
                      run_turn(sf, 0, pr, 8, nullptr, 0, of, gf, &stf, pf) == ZWAAN_STATUS_OK, "e3_chunk FORCE plen=" + std::to_string(plen));
                check(of == oo && pf == po && stf.draft_proposals > 0 && stf.fallback_events == 0,
                      "e3_chunk FORCE parity/pos/active plen=" + std::to_string(plen));
                if (sf) { zwaan_spec_session_free(sf); }
                zwaan_context_reset(cctx);
                check(zwaan_spec_session_create(cctx, p_e3_own.c_str(), &spa, &sa) == ZWAAN_STATUS_OK && sa &&
                      run_turn(sa, 0, pr, 8, nullptr, 0, oa, ga, &sta, pa) == ZWAAN_STATUS_OK, "e3_chunk AUTO plen=" + std::to_string(plen));
                check(oa == oo && pa == po && sta.fallback_events == 0,
                      "e3_chunk AUTO parity/pos plen=" + std::to_string(plen));
                if (sa) { zwaan_spec_session_free(sa); }
            }

            // Multi-turn without reset (both max_new_tokens limit AND stop-token exit) + interleaved seq 0/1.
            const std::vector<zwaan_token_t> t1 = {1, 2, 3, 4, 5}, t2 = {6, 7}, s1_p = {2, 4, 6};
            std::vector<zwaan_token_t> oo1, oo2, os1, of1, of2, osf1, osf1b;
            size_t go1 = 0, go2 = 0, gs1 = 0, gf1 = 0, gf2 = 0, gsf1 = 0, gsf1b = 0;
            zwaan_pos_t po1 = -1, po2 = -1, pos1 = -1, pf1 = -1, pf2 = -1, psf1 = -1, psf1b = -1;
            zwaan_spec_session_stats_t sf_st1{}, sf_st2{}, sf_sts{};
            zwaan_spec_session_t * so = nullptr, * sf = nullptr;
            zwaan_context_reset(cctx);
            zwaan_seq_id_t s1_id = -1;
            check(zwaan_seq_create(cctx, 1, &s1_id) == ZWAAN_STATUS_OK && s1_id == 1, "e3_mt OFF create seq1");
            check(zwaan_spec_session_create(cctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so, "e3_mt OFF sess");
            if (so) {
                check(run_turn(so, 0, t1, 6, nullptr, 0, oo1, go1, nullptr, po1) == ZWAAN_STATUS_OK &&
                      run_turn(so, 1, s1_p, 5, nullptr, 0, os1, gs1, nullptr, pos1) == ZWAAN_STATUS_OK &&
                      run_turn(so, 0, t2, 5, nullptr, 0, oo2, go2, nullptr, po2) == ZWAAN_STATUS_OK, "e3_mt OFF turns");
                zwaan_spec_session_free(so);
            }
            zwaan_context_reset(cctx);
            check(zwaan_spec_session_create(cctx, p_e3_own.c_str(), &spf, &sf) == ZWAAN_STATUS_OK && sf, "e3_mt FORCE sess");
            if (sf) {
                check(run_turn(sf, 0, t1, 6, nullptr, 0, of1, gf1, &sf_st1, pf1) == ZWAAN_STATUS_OK &&
                      run_turn(sf, 1, s1_p, 5, nullptr, 0, osf1, gsf1, &sf_sts, psf1) == ZWAAN_STATUS_OK &&
                      run_turn(sf, 0, t2, 5, nullptr, 0, of2, gf2, &sf_st2, pf2) == ZWAAN_STATUS_OK, "e3_mt FORCE turns");
                check(of1 == oo1 && pf1 == po1 && sf_st1.draft_proposals > 0 && sf_st1.fallback_events == 0, "e3_mt turn1 parity+pos");
                check(osf1 == os1 && psf1 == pos1 && sf_sts.fallback_events == 0, "e3_mt interleaved seq1 parity+pos");
                check(of2 == oo2 && pf2 == po2 && sf_st2.draft_proposals > 0 && sf_st2.fallback_events == 0, "e3_mt turn2 continuation parity+pos");
                // Selective reset(0) preserves seq 1.
                check(zwaan_seq_reset(cctx, 0) == ZWAAN_STATUS_OK &&
                      run_turn(sf, 1, t2, 4, nullptr, 0, osf1b, gsf1b, nullptr, psf1b) == ZWAAN_STATUS_OK &&
                      gsf1b == 4 && psf1b == psf1 + static_cast<zwaan_pos_t>(t2.size() + 3), "e3_mt reset(0) preserves seq1");
                zwaan_spec_session_free(sf);
            }
            // Stop-token exit followed by Turn 2 continuation.
            if (!oo1.empty() && oo1.size() >= 4) {
                const zwaan_token_t stop_tok = oo1[3];
                std::vector<zwaan_token_t> eos_o1, eos_o2, eos_f1, eos_f2;
                size_t ego1 = 0, ego2 = 0, egf1 = 0, egf2 = 0;
                zwaan_pos_t epo1 = -1, epo2 = -1, epf1 = -1, epf2 = -1;
                zwaan_spec_session_stats_t est1{}, est2{};
                zwaan_context_reset(cctx);
                check(zwaan_spec_session_create(cctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so, "e3_stop OFF sess");
                if (so) {
                    check(run_turn(so, 0, t1, 8, &stop_tok, 1, eos_o1, ego1, nullptr, epo1) == ZWAAN_STATUS_OK &&
                          run_turn(so, 0, t2, 5, nullptr, 0, eos_o2, ego2, nullptr, epo2) == ZWAAN_STATUS_OK, "e3_stop OFF turns");
                    zwaan_spec_session_free(so);
                }
                zwaan_context_reset(cctx);
                check(zwaan_spec_session_create(cctx, p_e3_own.c_str(), &spf, &sf) == ZWAAN_STATUS_OK && sf, "e3_stop FORCE sess");
                if (sf) {
                    check(run_turn(sf, 0, t1, 8, &stop_tok, 1, eos_f1, egf1, &est1, epf1) == ZWAAN_STATUS_OK &&
                          run_turn(sf, 0, t2, 5, nullptr, 0, eos_f2, egf2, &est2, epf2) == ZWAAN_STATUS_OK, "e3_stop FORCE turns");
                    check(eos_f1 == eos_o1 && epf1 == epo1 && eos_f2 == eos_o2 && epf2 == epo2 &&
                          est1.fallback_events == 0 && est2.fallback_events == 0, "e3_stop multi-turn parity+pos");
                    zwaan_spec_session_free(sf);
                }
            }
            zwaan_context_free(cctx);
        }
    }
    // S2 regression 1: Gemma 4 shared-KV target with ResultNorm (-1) capture keeps all prefill rows
    // in result_norm while lm_head still computes only n_outputs=1 row.
    {
        const std::string p_g4_tgt = make_tmp_path("g4_shared_tgt");
        cleanup.push_back(p_g4_tgt);
        GgufBuilder gb;
        const int64_t ne = 16, nv = 24, nl = 4, nh = 2, hkv = 2, hd = 8, nff = 32;
        gguf_set_val_str(gb.g, "general.architecture", "gemma4");
        gguf_set_val_u32(gb.g, "gemma4.block_count", nl);
        gguf_set_val_u32(gb.g, "gemma4.embedding_length", ne);
        gguf_set_val_u32(gb.g, "gemma4.feed_forward_length", nff);
        gguf_set_val_u32(gb.g, "gemma4.context_length", 64);
        gguf_set_val_u32(gb.g, "gemma4.attention.head_count", nh);
        gguf_set_val_u32(gb.g, "gemma4.attention.head_count_kv", hkv);
        gguf_set_val_u32(gb.g, "gemma4.attention.key_length", hd);
        gguf_set_val_u32(gb.g, "gemma4.attention.value_length", hd);
        gguf_set_val_u32(gb.g, "gemma4.attention.key_length_swa", hd);
        gguf_set_val_u32(gb.g, "gemma4.attention.value_length_swa", hd);
        gguf_set_val_u32(gb.g, "gemma4.attention.sliding_window", 8);
        const uint32_t swa_pat[4] = {1u, 0u, 1u, 0u};
        gguf_set_arr_data(gb.g, "gemma4.attention.sliding_window_pattern", GGUF_TYPE_UINT32, swa_pat, 4);
        gguf_set_val_u32(gb.g, "gemma4.attention.shared_kv_layers", 2);
        gguf_set_val_f32(gb.g, "gemma4.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_f32(gb.g, "gemma4.rope.freq_base", 10000.0f);
        gguf_set_val_f32(gb.g, "gemma4.rope.freq_base_swa", 1000.0f);
        std::vector<std::string> ts; std::vector<const char *> tp;
        ts.reserve(static_cast<size_t>(nv)); tp.reserve(static_cast<size_t>(nv));
        std::vector<float> sc(nv, 0.0f); std::vector<int32_t> tt(nv, 1);
        for (int64_t i = 0; i < nv; ++i) { ts.push_back("t" + std::to_string(i)); }
        for (const auto & s : ts) { tp.push_back(s.c_str()); }
        gguf_set_val_str(gb.g, "tokenizer.ggml.model", "gpt2");
        gguf_set_arr_str(gb.g, "tokenizer.ggml.tokens", tp.data(), tp.size());
        const char * mg[1] = {"t0 t1"}; gguf_set_arr_str(gb.g, "tokenizer.ggml.merges", mg, 1);
        gguf_set_arr_data(gb.g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, sc.data(), sc.size());
        gguf_set_arr_data(gb.g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        gb.add_f32_2d("token_embd.weight", ne, nv, 0.2f);
        gb.add_f32_1d("output_norm.weight", ne, 1.0f);
        gb.add_f32_2d("output.weight", ne, nv, 0.2f);
        for (int64_t il = 0; il < nl; ++il) {
            auto p = [&](const char * s) { return "blk." + std::to_string(il) + "." + s; };
            gb.add_f32_1d(p("attn_norm.weight").c_str(), ne, 1.0f);
            gb.add_f32_1d(p("post_attention_norm.weight").c_str(), ne, 1.0f);
            gb.add_f32_2d(p("attn_q.weight").c_str(), ne, nh * hd);
            gb.add_f32_1d(p("attn_q_norm.weight").c_str(), hd, 1.0f);
            if (il < 2) {
                gb.add_f32_2d(p("attn_k.weight").c_str(), ne, hkv * hd);
                gb.add_f32_2d(p("attn_v.weight").c_str(), ne, hkv * hd);
                gb.add_f32_1d(p("attn_k_norm.weight").c_str(), hd, 1.0f);
            }
            gb.add_f32_2d(p("attn_output.weight").c_str(), nh * hd, ne);
            gb.add_f32_1d(p("ffn_norm.weight").c_str(), ne, 1.0f);
            gb.add_f32_1d(p("post_ffw_norm.weight").c_str(), ne, 1.0f);
            gb.add_f32_2d(p("ffn_gate.weight").c_str(), ne, nff);
            gb.add_f32_2d(p("ffn_up.weight").c_str(), ne, nff);
            gb.add_f32_2d(p("ffn_down.weight").c_str(), nff, ne);
            gb.add_f32_1d(p("layer_output_scale.weight").c_str(), 1, 1.0f);
        }
        check(gb.save(p_g4_tgt), "save synthetic gemma4 shared-KV GGUF");
        zwaan_model_t * gmod = nullptr;
        zwaan_context_t * gctx = nullptr;
        auto mp = zwaan_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = ZWAAN_LOAD_MODE_MMAP;
        if (zwaan_model_load(eng, p_g4_tgt.c_str(), &mp, &gmod) == ZWAAN_STATUS_OK && gmod) {
            auto cp = zwaan_context_default_params();
            cp.n_ctx = 64; cp.n_batch = 32; cp.n_ubatch = 32; cp.n_seq_max = 1;
            cp.n_threads = 2; cp.n_threads_batch = 2; cp.kv_offload = false; cp.flash_attn = false;
            if (zwaan_context_create(gmod, &cp, &gctx) == ZWAAN_STATUS_OK && gctx && gctx->runner) {
                check(gctx->runner->set_hidden_capture_layers({-1}), "gemma4 enable ResultNorm capture");
                const zwaan_token_t pr[6] = {1, 2, 3, 4, 5, 6};
                check(zwaan_eval_prefill(gctx, 0, pr, 6, 0, true) == ZWAAN_STATUS_OK, "gemma4 ResultNorm prefill");
                int32_t c_ne = 0, c_nt = 0;
                const float * h = gctx->runner->captured_hidden(-1, c_ne, c_nt);
                check(h != nullptr && c_ne == ne && c_nt == 6 && finite_nondeg(h, static_cast<size_t>(c_ne * c_nt)),
                      "gemma4 ResultNorm captures all 6 prefill rows");
                check(gctx->runner->n_outputs() == 1, "gemma4 lm_head still outputs 1 row");
                zwaan_logits_view_t lv{};
                check(zwaan_context_get_logits_view(gctx, 0, &lv) == ZWAAN_STATUS_OK && lv.data &&
                      finite_nondeg(lv.data, static_cast<size_t>(lv.vocab_size)), "gemma4 logits finite");
                zwaan_context_free(gctx);
            } else {
                check(false, "gemma4 shared-KV context create");
            }
            zwaan_model_free(gmod);
        } else {
            check(false, "gemma4 shared-KV model load");
        }
    }

    // S2 regression 2: Z10F hybrid (LFM3) F32 attention mask hardening when flash_attn=true requested.
    {
        const std::string p_lfm = make_tmp_path("lfm3_f32_mask");
        cleanup.push_back(p_lfm);
        GgufBuilder lb;
        const int64_t nl = 3, ne = 32, nff = 64, nv = 24, nh = 4, hkv = 2, hd = 8, lc = 3;
        gguf_set_val_str(lb.g, "general.architecture", "lfm3");
        gguf_set_val_u32(lb.g, "lfm3.block_count", nl);
        gguf_set_val_u32(lb.g, "lfm3.context_length", 64);
        gguf_set_val_u32(lb.g, "lfm3.embedding_length", ne);
        gguf_set_val_u32(lb.g, "lfm3.feed_forward_length", nff);
        gguf_set_val_u32(lb.g, "lfm3.vocab_size", nv);
        gguf_set_val_u32(lb.g, "lfm3.attention.head_count", nh);
        const uint32_t hkvs[3] = {0u, static_cast<uint32_t>(hkv), static_cast<uint32_t>(hkv)};
        gguf_set_arr_data(lb.g, "lfm3.attention.head_count_kv", GGUF_TYPE_UINT32, hkvs, 3);
        gguf_set_val_u32(lb.g, "lfm3.attention.key_length", hd);
        gguf_set_val_u32(lb.g, "lfm3.attention.value_length", hd);
        gguf_set_val_u32(lb.g, "lfm3.rope.dimension_count", hd);
        gguf_set_val_f32(lb.g, "lfm3.rope.freq_base", 10000.0f);
        gguf_set_val_f32(lb.g, "lfm3.rope.freq_base_swa", 1000.0f);
        gguf_set_val_u32(lb.g, "lfm3.shortconv.l_cache", lc);
        gguf_set_val_u32(lb.g, "lfm3.attention.sliding_window", 4);
        const uint32_t lpat[3] = {0u, 1u, 0u};
        gguf_set_arr_data(lb.g, "lfm3.attention.sliding_window_pattern", GGUF_TYPE_UINT32, lpat, 3);
        std::vector<std::string> ts; std::vector<const char *> tp;
        ts.reserve(static_cast<size_t>(nv)); tp.reserve(static_cast<size_t>(nv));
        std::vector<float> sc(nv, 0.0f); std::vector<int32_t> tt(nv, 1);
        for (int64_t i = 0; i < nv; ++i) { ts.push_back("t" + std::to_string(i)); }
        for (const auto & s : ts) { tp.push_back(s.c_str()); }
        gguf_set_val_str(lb.g, "tokenizer.ggml.model", "gpt2");
        gguf_set_arr_str(lb.g, "tokenizer.ggml.tokens", tp.data(), tp.size());
        const char * mg[1] = {"t0 t1"}; gguf_set_arr_str(lb.g, "tokenizer.ggml.merges", mg, 1);
        gguf_set_arr_data(lb.g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, sc.data(), sc.size());
        gguf_set_arr_data(lb.g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        lb.add_f32_2d("token_embd.weight", ne, nv, 0.2f);
        lb.add_f32_1d("output_norm.weight", ne, 1.0f);
        for (int64_t il = 0; il < nl; ++il) {
            auto p = [&](const char * s) { return "blk." + std::to_string(il) + "." + s; };
            lb.add_f32_1d(p("attn_norm.weight").c_str(), ne, 1.0f);
            lb.add_f32_1d(p("ffn_norm.weight").c_str(), ne, 1.0f);
            lb.add_f32_1d(p("post_attention_norm.weight").c_str(), ne, 1.0f);
            lb.add_f32_1d(p("post_ffw_norm.weight").c_str(), ne, 1.0f);
            lb.add_f32_2d(p("ffn_gate.weight").c_str(), ne, nff);
            lb.add_f32_2d(p("ffn_up.weight").c_str(), ne, nff);
            lb.add_f32_2d(p("ffn_down.weight").c_str(), nff, ne);
            if (il == 0) {
                lb.add_f32_2d(p("shortconv.conv.weight").c_str(), lc, ne);
                lb.add_f32_2d(p("shortconv.in_proj.weight").c_str(), ne, 3 * ne);
                lb.add_f32_2d(p("shortconv.out_proj.weight").c_str(), ne, ne);
            } else {
                lb.add_f32_2d(p("attn_q.weight").c_str(), ne, nh * hd);
                lb.add_f32_2d(p("attn_k.weight").c_str(), ne, hkv * hd);
                lb.add_f32_2d(p("attn_v.weight").c_str(), ne, hkv * hd);
                lb.add_f32_2d(p("attn_output.weight").c_str(), nh * hd, ne);
                lb.add_f32_1d(p("attn_q_norm.weight").c_str(), hd, 1.0f);
                lb.add_f32_1d(p("attn_k_norm.weight").c_str(), hd, 1.0f);
                lb.add_f32_2d(p("attn_gate.weight").c_str(), ne, nh);
                if (il == 2) { lb.add_f32_1d(p("rope_freqs.weight").c_str(), hd / 2, 1.0f); }
            }
        }
        check(lb.save(p_lfm), "save synthetic lfm3 F32 mask GGUF");
        zwaan_model_t * lmod = nullptr;
        zwaan_context_t * lctx = nullptr;
        auto mp = zwaan_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = ZWAAN_LOAD_MODE_MMAP;
        if (zwaan_model_load(eng, p_lfm.c_str(), &mp, &lmod) == ZWAAN_STATUS_OK && lmod) {
            auto cp = zwaan_context_default_params();
            cp.n_ctx = 64; cp.n_batch = 32; cp.n_ubatch = 32; cp.n_seq_max = 1;
            cp.n_threads = 2; cp.n_threads_batch = 2; cp.kv_offload = false; cp.flash_attn = true;
            if (zwaan_context_create(lmod, &cp, &lctx) == ZWAAN_STATUS_OK && lctx) {
                const zwaan_token_t pr[5] = {1, 2, 3, 4, 5};
                check(zwaan_eval_prefill(lctx, 0, pr, 5, 0, true) == ZWAAN_STATUS_OK, "lfm3 fa=true multi-token prefill");
                zwaan_logits_view_t lv{};
                check(zwaan_context_get_logits_view(lctx, -1, &lv) == ZWAAN_STATUS_OK && lv.data &&
                      finite_nondeg(lv.data, static_cast<size_t>(lv.vocab_size)), "lfm3 prefill logits finite");
                check(zwaan_eval_decode(lctx, 0, 7, 5, true) == ZWAAN_STATUS_OK, "lfm3 fa=true decode");
                check(zwaan_context_get_logits_view(lctx, -1, &lv) == ZWAAN_STATUS_OK && lv.data &&
                      finite_nondeg(lv.data, static_cast<size_t>(lv.vocab_size)), "lfm3 decode logits finite");
                zwaan_context_free(lctx);
            } else {
                check(false, "lfm3 F32 mask context create");
            }
            zwaan_model_free(lmod);
        } else {
            check(false, "lfm3 F32 mask model load");
        }
    }

    check(zwaan_spec_load(eng, p_tgt.c_str(), ctx, &sp, &bad_spec) == ZWAAN_STATUS_UNSUPPORTED, "unsupported draft arch rejected");

    zwaan_context_free(ctx);
    zwaan_model_free(mdl);
    zwaan_engine_free(eng);
    for (const auto & f : cleanup) { std::error_code ec; std::filesystem::remove(f, ec); }
    std::printf("test_zwaan_spec_sidecar: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
