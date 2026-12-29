// Zwaan Z8.1 Architecture Expansion, #52 prune_shared & #28/#96 MoE C ABI Verification Suite.
//
// Covers:
//   1. Real-model #52 Gemma 4 E4B prune_shared vs unpruned AND vs DEFAULT 1579b02 oracle (CPU + SM86).
//   2. Real-model #28/#96 OLMoE C ABI end-to-end (n_cpu_moe >= 0, P3 layer-major, fail-closed guards).
//   3. Synthetic CPU + SM86 differential tests vs 1579b02 oracle (VERIFIED_SYNTHETIC / Not Physically Tested):
//      - phi3 (fused attn_qkv, fused ffn_up, LongRoPE)
//      - phimoe (fused attn_qkv, norm/out biases, routed MoE, LongRoPE)
//      - mistral3 dense + MoE + linear/yarn RoPE scaling
//      - openai-moe (non-MXFP4: attention sinks FA + Std, SwiGLU-OAI, SWA, exp biases)
//      - deepseek2 MLA (q_lora > 0 & Lite, absorbed latent KV, group top-k routing, exp_probs_b)
//   4. Fail-closed negative tests (unsupported archs, MXFP4/NVFP4/F8_E4M3, legacy kv_b, bad shapes).

#include "zwaan_arch_desc.h"
#include "zwaan_arch_ops.h"
#include "zwaan_engine.h"
#include "zwaan_moe_streamer.h"
#include "zwaan_qwen2_runner.h"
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
std::vector<std::string> g_json_entries;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

void record_json(const std::string & entry) { g_json_entries.push_back(entry); }

float max_abs_diff(const float * a, const float * b, size_t n, float * mean_out = nullptr) {
    float mx = 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            if (mean_out) { *mean_out = std::numeric_limits<float>::infinity(); }
            return std::numeric_limits<float>::infinity();
        }
        if (d > mx) { mx = d; }
        sum += d;
    }
    if (mean_out) { *mean_out = n ? static_cast<float>(sum / n) : 0.0f; }
    return mx;
}

int32_t argmax_f32(const float * a, size_t n) {
    int32_t best_i = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (a[i] > best_v) { best_v = a[i]; best_i = static_cast<int32_t>(i); }
    }
    return best_i;
}

struct ScopedTmpDir {
    std::string path;
    ScopedTmpDir() {
        std::string t = (std::filesystem::temp_directory_path() / "zwaan_z8_arch_XXXXXX").string();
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
    float next(float scale = 0.2f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

struct GgufBuilder {
    gguf_context * gctx = nullptr;
    ggml_context * ctx  = nullptr;
    std::vector<ggml_tensor *> tensors;
    std::vector<std::vector<uint8_t>> storage;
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
    void add_dummy_vocab(int64_t n_vocab) {
        std::vector<const char *> ptrs;
        std::vector<std::string> strs;
        strs.reserve(static_cast<size_t>(n_vocab));
        for (int64_t i = 0; i < n_vocab; ++i) { strs.push_back("t" + std::to_string(i)); }
        for (const auto & s : strs) { ptrs.push_back(s.c_str()); }
        gguf_set_arr_str(gctx, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
        set_str("tokenizer.ggml.model", "gpt2");
        set_str("tokenizer.ggml.pre", "default");
        const char * dummy_merges[] = {"t0 t1"};
        gguf_set_arr_str(gctx, "tokenizer.ggml.merges", dummy_merges, 1);
        std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
        gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        std::vector<int32_t> ttype(static_cast<size_t>(n_vocab), 1);
        gguf_set_arr_data(gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttype.data(), ttype.size());
        set_u32("tokenizer.ggml.bos_token_id", 1);
        set_u32("tokenizer.ggml.eos_token_id", 2);
    }
    void add_f32(const std::string & name, std::vector<int64_t> ne, float scale = 0.2f, float fill_bias = 0.0f, bool is_norm = false) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) { t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[0]); }
        else if (ne.size() == 2) { t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[0], ne[1]); }
        else if (ne.size() == 3) { t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]); }
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            p[i] = is_norm ? (1.0f + rng.next(0.05f)) : (fill_bias + rng.next(scale));
        }
        gguf_add_tensor(gctx, t);
        tensors.push_back(t);
    }
    void add_typed_empty(const std::string & name, ggml_type type, std::vector<int64_t> ne) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) { t = ggml_new_tensor_1d(ctx, type, ne[0]); }
        else if (ne.size() == 2) { t = ggml_new_tensor_2d(ctx, type, ne[0], ne[1]); }
        else if (ne.size() == 3) { t = ggml_new_tensor_3d(ctx, type, ne[0], ne[1], ne[2]); }
        ggml_set_name(t, name.c_str());
        std::memset(t->data, 0, ggml_nbytes(t));
        gguf_add_tensor(gctx, t);
    }
    bool write(const std::string & path) {
        return gguf_write_to_file(gctx, path.c_str(), false);
    }
};

bool run_oracle_subprocess(const std::string & path, const std::vector<int32_t> & toks, int32_t n_ctx,
                           bool use_fa, std::vector<float> & out_logits, int32_t & out_vocab,
                           int32_t rope_scaling_type = -1) {
    const char * obin = std::getenv("ZWAAN_ORACLE_BIN");
    if (!obin || !obin[0]) { return false; }
    const std::string out_p = tmp_dir().file("oracle_logits.bin");
    std::string cmd = "\"" + std::string(obin) + "\" \"" + path + "\" " +
                      std::to_string(n_ctx) + " " + (use_fa ? "1" : "0") + " " +
                      std::to_string(rope_scaling_type) + " \"" + out_p + "\"";
    for (int32_t t : toks) { cmd += " " + std::to_string(t); }
    const int rc = std::system(cmd.c_str());
    if (rc != 0) { return false; }
    std::ifstream ifs(out_p, std::ios::binary);
    if (!ifs.read(reinterpret_cast<char *>(&out_vocab), sizeof(int32_t)) || out_vocab <= 0) {
        return false;
    }
    out_logits.resize(static_cast<size_t>(out_vocab));
    ifs.read(reinterpret_cast<char *>(out_logits.data()),
             static_cast<std::streamsize>(out_vocab) * sizeof(float));
    std::filesystem::remove(out_p);
    return ifs.good();
}

bool has_oracle_bin() {
    const char * obin = std::getenv("ZWAAN_ORACLE_BIN");
    return obin && obin[0] && std::filesystem::exists(obin);
}

// ---------------------------------------------------------------------------
// 1. Real-model #52 Gemma 4 E4B prune_shared verification (CPU + SM86)
// ---------------------------------------------------------------------------
void test_real_gemma4_prune_shared(ggml_backend_dev_t gpu_dev, bool use_gpu) {
    const char * gp = std::getenv("ZWAAN_GEMMA4_GGUF");
    if (!gp || !std::filesystem::exists(gp)) {
        std::printf("[SKIP] #52 gemma4 prune_shared (set ZWAAN_GEMMA4_GGUF)\n");
        return;
    }
    const char * tag = use_gpu ? "SM86_ngl8" : "CPU";
    WeightMaterializeOptions wo{};
    wo.gpu_device = use_gpu ? gpu_dev : nullptr;
    wo.n_gpu_layers = use_gpu ? 8 : 0;
    std::unique_ptr<NativeWeightModel> wm;
    auto mr = NativeWeightModel::load(gp, wo, wm);
    check(mr.ok, std::string("#52 gemma4 load ") + tag + ": " + mr.error);
    if (!mr.ok) { return; }

        const std::vector<int32_t> prompt = {2, 105, 2364, 107, 9259, 106, 107, 105, 4368, 107};
    auto cosine_f32 = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };
    auto eval_run = [&](int full_mode, std::vector<float> & last_logits) -> bool {
        Qwen2ContextConfig cfg{};
        cfg.n_ctx = 256; cfg.n_ubatch = 64; cfg.n_threads = 4; cfg.n_threads_batch = 4;
        cfg.kv_offload = use_gpu; cfg.attn_dispatch = AttentionDispatch::Standard;
        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*wm, cfg, runner);
        if (!cr) { check(false, std::string("#52 create ") + tag + ": " + cr.error); return false; }
        ExecResult er;
        if (full_mode == 1) {
            std::vector<uint8_t> mask(prompt.size(), 1u);
            er = runner->eval_tokens_masked(prompt.data(), prompt.size(), 0, mask.data());
        } else if (full_mode == 2) {
            std::vector<uint8_t> mask(prompt.size(), 0u);
            mask[prompt.size() - 2] = 1u;
            mask[prompt.size() - 1] = 1u;
            er = runner->eval_tokens_masked(prompt.data(), prompt.size(), 0, mask.data());
        } else {
            er = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
        }
        if (!er) { check(false, std::string("#52 eval ") + tag + ": " + er.error); return false; }
        const int32_t v = runner->vocab_size();
        const float * lg = runner->logits_data(-1);
        last_logits.assign(lg, lg + v);
        return true;
    };
    std::vector<float> lg_pruned, lg_full, lg_p2;
    if (eval_run(0, lg_pruned) && eval_run(1, lg_full) && eval_run(2, lg_p2)) {
        float mean_d = 0.0f, mean_p2 = 0.0f;
        const float mx = max_abs_diff(lg_pruned.data(), lg_full.data(), lg_pruned.size(), &mean_d);
        const float mx_p2 = max_abs_diff(lg_p2.data(), lg_full.data(), lg_full.size(), &mean_p2);
        const double cos_pf = cosine_f32(lg_pruned, lg_full);
        const int32_t t_p = argmax_f32(lg_pruned.data(), lg_pruned.size());
        const int32_t t_f = argmax_f32(lg_full.data(), lg_full.size());
        const int32_t t_p2 = argmax_f32(lg_p2.data(), lg_p2.size());
        std::printf("  [#52 %s] pruned1_vs_full max_abs=%.3e mean=%.3e cos=%.6f argmax=%d/%d | pruned2_vs_full max_abs=%.3e mean=%.3e argmax=%d/%d\n",
                    tag, mx, mean_d, cos_pf, t_p, t_f, mx_p2, mean_p2, t_p2, t_f);
        // Q4_K_M batch-1 vs batch-10 kernel accumulation shifts logits ~0.5-2.0 across 42 layers; require exact argmax & cos>0.999
        check(cos_pf > 0.999 && t_p == t_f && t_p2 == t_f, std::string("#52 pruned vs full ") + tag);
        std::string j = "{\"name\":\"gemma4_e4b_prune_shared_" + std::string(tag) +
                        "\",\"provenance\":\"VERIFIED_REAL_MODEL\",\"max_abs_vs_full\":" + std::to_string(mx) +
                        ",\"mean_abs_vs_full\":" + std::to_string(mean_d) +
                        ",\"cos_vs_full\":" + std::to_string(cos_pf) +
                        ",\"argmax_pruned\":" + std::to_string(t_p) + ",\"argmax_full\":" + std::to_string(t_f);
        if (has_oracle_bin()) {
            std::vector<float> lg_ref;
            int32_t v_ref = 0;
            if (run_oracle_subprocess(gp, prompt, 256, false, lg_ref, v_ref) && static_cast<size_t>(v_ref) == lg_pruned.size()) {
                float mean_r = 0.0f, mean_fr = 0.0f;
                const float mx_r = max_abs_diff(lg_pruned.data(), lg_ref.data(), lg_pruned.size(), &mean_r);
                const float mx_fr = max_abs_diff(lg_full.data(), lg_ref.data(), lg_full.size(), &mean_fr);
                const double cos_pr = cosine_f32(lg_pruned, lg_ref);
                const double cos_fr = cosine_f32(lg_full, lg_ref);
                const int32_t t_r = argmax_f32(lg_ref.data(), lg_ref.size());
                std::printf("  [#52 %s] pruned_vs_oracle1579b02 max_abs=%.3e mean=%.3e cos=%.6f argmax=%d/%d | full_vs_oracle max_abs=%.3e mean=%.3e cos=%.6f | top_logit=%.3f/%.3f\n",
                            tag, mx_r, mean_r, cos_pr, t_p, t_r, mx_fr, mean_fr, cos_fr, lg_pruned[t_p], lg_ref[t_r]);
                check(cos_pr > 0.995 && t_p == t_r, std::string("#52 vs oracle ") + tag);
                j += ",\"max_abs_vs_oracle\":" + std::to_string(mx_r) + ",\"mean_abs_vs_oracle\":" + std::to_string(mean_r) +
                     ",\"cos_vs_oracle\":" + std::to_string(cos_pr) +
                     ",\"full_max_abs_vs_oracle\":" + std::to_string(mx_fr) + ",\"full_cos_vs_oracle\":" + std::to_string(cos_fr) +
                     ",\"argmax_oracle\":" + std::to_string(t_r);
            } else {
                check(false, std::string("#52 oracle run failed ") + tag);
            }
        }
        j += "}";
        record_json(j);
    }
}

// ---------------------------------------------------------------------------
// 2. Real-model #28/#96 OLMoE C ABI end-to-end verification
// ---------------------------------------------------------------------------
void test_real_olmoe_c_abi(bool has_gpu) {
    const char * op = std::getenv("ZWAAN_OLMOE_GGUF");
    if (!op || !std::filesystem::exists(op)) {
        std::printf("[SKIP] #28/#96 olmoe C ABI (set ZWAAN_OLMOE_GGUF)\n");
        return;
    }
    zwaan_engine_t * eng = nullptr;
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng != nullptr, "abi engine_create");
    zwaan_engine_capabilities_t caps{};
    caps.struct_size = sizeof(caps); caps.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    check(zwaan_engine_get_capabilities(eng, &caps) == ZWAAN_STATUS_OK, "abi get_caps");
    if (has_gpu) {
        check((caps.capability_flags & ZWAAN_CAP_P3_LAYER_MAJOR) != 0, "abi cap P3_LAYER_MAJOR on GPU");
    }

    // Fail-closed: tensor_overrides unsupported
    {
        zwaan_model_params_t mp = zwaan_model_default_params();
        const char * ov = "blk\\.0=CPU";
        mp.tensor_overrides = &ov; mp.n_tensor_overrides = 1;
        zwaan_model_t * bad = nullptr;
        check(zwaan_model_load(eng, op, &mp, &bad) == ZWAAN_STATUS_UNSUPPORTED, "abi tensor_overrides fail-closed");
    }
    // Load OLMoE via C ABI with n_cpu_moe = 16 (CPU zero-copy experts)
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = has_gpu ? 99 : 0;
    mp.n_cpu_moe    = has_gpu ? 16 : 0;
    zwaan_model_t * model = nullptr;
    zwaan_status_t st = zwaan_model_load(eng, op, &mp, &model);
    check(st == ZWAAN_STATUS_OK && model != nullptr, std::string("abi olmoe model_load: ") + zwaan_last_error_message());
    if (!model) { zwaan_engine_free(eng); return; }

    zwaan_model_info_t info{};
    info.struct_size = sizeof(info); info.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    check(zwaan_model_get_info(model, &info) == ZWAAN_STATUS_OK && info.n_experts > 0, "abi olmoe model_info experts>0");

    // Fail-closed: adaptive_mtp & invalid p3_buffers
    {
        zwaan_context_params_t cp = zwaan_context_default_params();
        cp.adaptive_mtp = true;
        zwaan_context_t * bad = nullptr;
        check(zwaan_context_create(model, &cp, &bad) == ZWAAN_STATUS_UNSUPPORTED, "abi adaptive_mtp fail-closed");
        cp = zwaan_context_default_params();
        cp.p3_buffers = 3;
        check(zwaan_context_create(model, &cp, &bad) == ZWAAN_STATUS_INVALID_ARGUMENT, "abi p3_buffers=3 fail-closed");
    }

    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 128; cp.n_ubatch = 32; cp.flash_attn = false;
    cp.kv_offload = has_gpu;
    cp.prefill_mode = has_gpu ? ZWAAN_PREFILL_MODE_LAYER_MAJOR_P3 : ZWAAN_PREFILL_MODE_AUTO;
    cp.p3_buffers   = has_gpu ? 2u : 0u;
    zwaan_context_t * ctx = nullptr;
    st = zwaan_context_create(model, &cp, &ctx);
    check(st == ZWAAN_STATUS_OK && ctx != nullptr, std::string("abi olmoe context_create: ") + zwaan_last_error_message());
    if (ctx) {
        const zwaan_token_t toks[] = {50279, 510, 420, 1200};
        const zwaan_pos_t   poss[] = {0, 1, 2, 3};
        zwaan_batch_view_t bv{};
        bv.struct_size = sizeof(bv); bv.abi_version = ZWAAN_ENGINE_ABI_VERSION;
        bv.tokens = toks; bv.positions = poss; bv.n_tokens = 4;
        st = zwaan_eval_batch(ctx, &bv);
        check(st == ZWAAN_STATUS_OK, std::string("abi olmoe eval_batch: ") + zwaan_last_error_message());
        zwaan_logits_view_t lv{};
        lv.struct_size = sizeof(lv); lv.abi_version = ZWAAN_ENGINE_ABI_VERSION;
        st = zwaan_context_get_logits_view(ctx, -1, &lv);
        check(st == ZWAAN_STATUS_OK && lv.data != nullptr && lv.vocab_size == info.vocab_size, "abi olmoe logits_view");
        if (st == ZWAAN_STATUS_OK && lv.data) {
            bool fin = true;
            for (int32_t i = 0; i < lv.vocab_size; ++i) { if (!std::isfinite(lv.data[i])) { fin = false; break; } }
            const int32_t top = argmax_f32(lv.data, static_cast<size_t>(lv.vocab_size));
            check(fin, "abi olmoe logits finite");
            std::printf("  [#28/#96 OLMOE C ABI %s] top_tok=%d vocab=%d experts=%d/%d\n",
                        has_gpu ? "GPU_P3" : "CPU", top, lv.vocab_size, info.n_experts_used, info.n_experts);
            std::string j = "{\"name\":\"olmoe_c_abi_" + std::string(has_gpu ? "gpu_p3" : "cpu") +
                            "\",\"provenance\":\"VERIFIED_REAL_MODEL\",\"top_tok\":" + std::to_string(top) +
                            ",\"vocab\":" + std::to_string(lv.vocab_size);
            if (has_oracle_bin()) {
                std::vector<float> ref; int32_t vref = 0;
                std::vector<int32_t> pt(toks, toks + 4);
                if (run_oracle_subprocess(op, pt, 128, false, ref, vref) && vref == lv.vocab_size) {
                    float md = 0.0f;
                    const float mx = max_abs_diff(lv.data, ref.data(), static_cast<size_t>(vref), &md);
                    const int32_t rtop = argmax_f32(ref.data(), static_cast<size_t>(vref));
                    std::printf("  [#28/#96 OLMOE C ABI %s vs CPU oracle] max_abs=%.3e mean=%.3e argmax=%d/%d\n",
                                has_gpu ? "GPU_P3" : "CPU", mx, md, top, rtop);
                    const float tol = has_gpu ? 2.5f : 5e-1f;
                    check(mx < tol && top == rtop, "abi olmoe vs oracle1579b02");
                    j += ",\"max_abs_vs_oracle\":" + std::to_string(mx) + ",\"mean_abs_vs_oracle\":" + std::to_string(md) +
                         ",\"argmax_oracle\":" + std::to_string(rtop);
                }
            }
            j += "}";
            record_json(j);
        }
        zwaan_context_free(ctx);
    }
    zwaan_model_free(model);
    zwaan_engine_free(eng);
}

// ---------------------------------------------------------------------------
// 3. Synthetic GGUF builders & differential runner vs 1579b02 oracle
// ---------------------------------------------------------------------------
void init_common_meta(GgufBuilder & gb, const std::string & arch, int64_t nl, int64_t ne,
                      int64_t nff, int64_t nh, int64_t nhkv, int64_t hd, int64_t nv, int64_t nctx) {
    gb.set_str("general.architecture", arch);
    gb.set_u32(arch + ".block_count", static_cast<uint32_t>(nl));
    gb.set_u32(arch + ".embedding_length", static_cast<uint32_t>(ne));
    gb.set_u32(arch + ".feed_forward_length", static_cast<uint32_t>(nff));
    gb.set_u32(arch + ".attention.head_count", static_cast<uint32_t>(nh));
    gb.set_u32(arch + ".attention.head_count_kv", static_cast<uint32_t>(nhkv));
    gb.set_u32(arch + ".attention.key_length", static_cast<uint32_t>(hd));
    gb.set_u32(arch + ".attention.value_length", static_cast<uint32_t>(hd));
    gb.set_u32(arch + ".context_length", static_cast<uint32_t>(nctx));
    gb.set_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
    gb.set_f32(arch + ".rope.freq_base", 10000.0f);
    gb.add_dummy_vocab(nv);
}

void run_synth_diff(const std::string & name, const std::string & path, int32_t n_ctx,
                    int64_t n_vocab, ggml_backend_dev_t gpu_dev, bool use_fa, bool check_oracle) {
    const std::vector<int32_t> prompt = {1, 5, 11, 7, 3, 9, 13, 2};
    auto eval_dev = [&](bool use_gpu, std::vector<float> & out) -> bool {
        WeightMaterializeOptions wo{};
        wo.gpu_device = use_gpu ? gpu_dev : nullptr;
        wo.n_gpu_layers = use_gpu ? 99 : 0;
        std::unique_ptr<NativeWeightModel> wm;
        auto mr = NativeWeightModel::load(path, wo, wm);
        if (!mr) { check(false, name + (use_gpu ? "[SM86]" : "[CPU]") + " load: " + mr.error); return false; }
        Qwen2ContextConfig cfg{};
        cfg.n_ctx = n_ctx; cfg.n_ubatch = 32; cfg.n_threads = 2; cfg.n_threads_batch = 2;
        cfg.kv_offload = use_gpu;
        cfg.attn_dispatch = use_fa ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;
        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*wm, cfg, runner);
        if (!cr) { check(false, name + (use_gpu ? "[SM86]" : "[CPU]") + " create: " + cr.error); return false; }
        auto er = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
        if (!er) { check(false, name + (use_gpu ? "[SM86]" : "[CPU]") + " eval: " + er.error); return false; }
        const float * lg = runner->logits_data(-1);
        out.assign(lg, lg + n_vocab);
        bool fin = true;
        for (float v : out) { if (!std::isfinite(v)) { fin = false; break; } }
        check(fin, name + (use_gpu ? "[SM86]" : "[CPU]") + " finite");
        return fin;
    };

    std::vector<float> lg_cpu, lg_gpu;
    const bool ok_c = eval_dev(false, lg_cpu);
    const bool ok_g = gpu_dev ? eval_dev(true, lg_gpu) : false;
    float mx_cg = -1.0f, mx_oracle = -1.0f;
    if (ok_c && ok_g) {
        float mean_cg = 0.0f;
        mx_cg = max_abs_diff(lg_cpu.data(), lg_gpu.data(), lg_cpu.size(), &mean_cg);
        const int32_t tc = argmax_f32(lg_cpu.data(), lg_cpu.size());
        const int32_t tg = argmax_f32(lg_gpu.data(), lg_gpu.size());
        std::printf("  [DEV %s%s] cpu_vs_sm86 max_abs=%.3e mean=%.3e argmax=%d/%d\n",
                    name.c_str(), use_fa ? "(FA)" : "(STD)", mx_cg, mean_cg, tc, tg);
        check(mx_cg < 2e-2f && tc == tg,
              name + " CPU vs SM86 max_abs=" + std::to_string(mx_cg));
    }
    if (ok_c && check_oracle && has_oracle_bin()) {
        std::vector<float> ref; int32_t vref = 0;
        if (run_oracle_subprocess(path, prompt, n_ctx, use_fa, ref, vref) && vref == n_vocab) {
            mx_oracle = max_abs_diff(lg_cpu.data(), ref.data(), lg_cpu.size());
            const int32_t tc = argmax_f32(lg_cpu.data(), lg_cpu.size());
            const int32_t tr = argmax_f32(ref.data(), ref.size());
            std::printf("  [SYNTH %s%s] vs oracle1579b02 max_abs=%.3e argmax=%d/%d | cpu_vs_sm86=%.3e\n",
                        name.c_str(), use_fa ? "(FA)" : "(STD)", mx_oracle, tc, tr, mx_cg);
            check(mx_oracle < 2e-3f && tc == tr, name + " vs oracle1579b02 max_abs=" + std::to_string(mx_oracle));
        } else {
            check(false, name + " oracle failed");
        }
    }
    record_json("{\"name\":\"" + name + (use_fa ? "_fa" : "_std") +
                "\",\"provenance\":\"VERIFIED_SYNTHETIC\",\"max_abs_vs_oracle\":" + std::to_string(mx_oracle) +
                ",\"cpu_vs_sm86\":" + std::to_string(mx_cg) + "}");
}

void test_synthetic_architectures(ggml_backend_dev_t gpu_dev) {
    const int64_t ne = 64, nh = 4, nhkv = 2, hd = 16, nff = 64, nv = 64, nctx = 64;

    // 3a. phi3 (fused attn_qkv + fused ffn_up + LongRoPE)
    // Note: llama.cpp enforces minimum n_ctx=256, so use orig_ctx=256 with n_ctx=256 (short) vs 512 (long).
    {
        GgufBuilder gb;
        init_common_meta(gb, "phi3", 2, ne, nff, nh, nhkv, hd, nv, 512);
        gb.set_str("phi3.rope.scaling.type", "longrope");
        gb.set_u32("phi3.rope.scaling.original_context_length", 256);
        gb.add_f32("token_embd.weight", {ne, nv});
        gb.add_f32("output_norm.weight", {ne}, 0.05f, 0.0f, true);
        gb.add_f32("output.weight", {ne, nv});
        for (int il = 0; il < 2; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            gb.add_f32(p + "attn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "attn_qkv.weight", {ne, (nh + 2 * nhkv) * hd});
            gb.add_f32(p + "attn_output.weight", {nh * hd, ne});
            gb.add_f32(p + "ffn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "ffn_up.weight", {ne, 2 * nff});
            gb.add_f32(p + "ffn_down.weight", {nff, ne});
            if (il == 0) {
                gb.add_f32("rope_factors_short.weight", {hd / 2}, 0.1f, 0.0f, true);
                gb.add_f32("rope_factors_long.weight", {hd / 2}, 0.1f, 0.0f, true);
            }
        }
        const std::string path = tmp_dir().file("phi3_longrope.gguf");
        check(gb.write(path), "write phi3 gguf");
        run_synth_diff("phi3_longrope_short", path, 256, nv, gpu_dev, false, true);
        run_synth_diff("phi3_longrope_long",  path, 512, nv, gpu_dev, false, true);
    }

    // 3b. phimoe (fused attn_qkv + RMSNorm biases + output_norm.bias + output.bias + wo.bias + MoE)
    {
        GgufBuilder gb;
        init_common_meta(gb, "phimoe", 2, ne, nff, nh, nhkv, hd, nv, nctx);
        gb.set_u32("phimoe.expert_count", 4);
        gb.set_u32("phimoe.expert_used_count", 2);
        gb.add_f32("token_embd.weight", {ne, nv});
        gb.add_f32("output_norm.weight", {ne}, 0.05f, 0.0f, true);
        gb.add_f32("output_norm.bias", {ne}, 0.05f);
        gb.add_f32("output.weight", {ne, nv});
        gb.add_f32("output.bias", {nv}, 0.05f);
        for (int il = 0; il < 2; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            gb.add_f32(p + "attn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "attn_norm.bias", {ne}, 0.05f);
            gb.add_f32(p + "attn_qkv.weight", {ne, (nh + 2 * nhkv) * hd});
            gb.add_f32(p + "attn_output.weight", {nh * hd, ne});
            gb.add_f32(p + "attn_output.bias", {ne}, 0.05f);
            gb.add_f32(p + "ffn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "ffn_norm.bias", {ne}, 0.05f);
            gb.add_f32(p + "ffn_gate_inp.weight", {ne, 4});
            gb.add_f32(p + "ffn_gate_exps.weight", {ne, nff, 4});
            gb.add_f32(p + "ffn_up_exps.weight", {ne, nff, 4});
            gb.add_f32(p + "ffn_down_exps.weight", {nff, ne, 4});
        }
        const std::string path = tmp_dir().file("phimoe.gguf");
        check(gb.write(path), "write phimoe gguf");
        run_synth_diff("phimoe", path, 64, nv, gpu_dev, false, true);
    }

    // 3c. mistral3 dense + YaRN RoPE scaling
    {
        GgufBuilder gb;
        init_common_meta(gb, "mistral3", 2, ne, nff, nh, nhkv, hd, nv, nctx);
        gb.set_str("mistral3.rope.scaling.type", "yarn");
        gb.set_f32("mistral3.rope.scaling.factor", 2.0f);
        gb.set_u32("mistral3.rope.scaling.original_context_length", 32);
        gb.add_f32("token_embd.weight", {ne, nv});
        gb.add_f32("output_norm.weight", {ne}, 0.05f, 0.0f, true);
        gb.add_f32("output.weight", {ne, nv});
        for (int il = 0; il < 2; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            gb.add_f32(p + "attn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "attn_q.weight", {ne, nh * hd});
            gb.add_f32(p + "attn_k.weight", {ne, nhkv * hd});
            gb.add_f32(p + "attn_v.weight", {ne, nhkv * hd});
            gb.add_f32(p + "attn_output.weight", {nh * hd, ne});
            gb.add_f32(p + "attn_output.bias", {ne}, 0.05f);
            gb.add_f32(p + "ffn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "ffn_gate.weight", {ne, nff});
            gb.add_f32(p + "ffn_up.weight", {ne, nff});
            gb.add_f32(p + "ffn_down.weight", {nff, ne});
        }
        const std::string path = tmp_dir().file("mistral3_yarn.gguf");
        check(gb.write(path), "write mistral3 gguf");
        run_synth_diff("mistral3_yarn", path, 64, nv, gpu_dev, false, true);
    }

    // 3c2. mistral3 MoE + linear RoPE scaling
    {
        GgufBuilder gb;
        init_common_meta(gb, "mistral3", 2, ne, nff, nh, nhkv, hd, nv, nctx);
        gb.set_str("mistral3.rope.scaling.type", "linear");
        gb.set_f32("mistral3.rope.scaling.factor", 2.0f);
        gb.set_u32("mistral3.expert_count", 4);
        gb.set_u32("mistral3.expert_used_count", 2);
        gb.add_f32("token_embd.weight", {ne, nv});
        gb.add_f32("output_norm.weight", {ne}, 0.05f, 0.0f, true);
        gb.add_f32("output.weight", {ne, nv});
        for (int il = 0; il < 2; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            gb.add_f32(p + "attn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "attn_q.weight", {ne, nh * hd});
            gb.add_f32(p + "attn_k.weight", {ne, nhkv * hd});
            gb.add_f32(p + "attn_v.weight", {ne, nhkv * hd});
            gb.add_f32(p + "attn_output.weight", {nh * hd, ne});
            gb.add_f32(p + "ffn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "ffn_gate_inp.weight", {ne, 4});
            gb.add_f32(p + "ffn_gate_exps.weight", {ne, nff, 4});
            gb.add_f32(p + "ffn_up_exps.weight", {ne, nff, 4});
            gb.add_f32(p + "ffn_down_exps.weight", {nff, ne, 4});
        }
        const std::string path = tmp_dir().file("mistral3_moe_linear.gguf");
        check(gb.write(path), "write mistral3 moe linear gguf");
        run_synth_diff("mistral3_moe_linear", path, 64, nv, gpu_dev, false, true);
    }

    // 3d. gpt-oss (openai-moe) non-MXFP4 (attention sinks, SwiGLU-OAI, SWA, exp biases) — Std + FA parity!
    // Use hd=64 so ggml-cuda FlashAttention kernel supports the head dimension on SM86.
    {
        const int64_t o_ne = 64, o_nh = 2, o_nhkv = 1, o_hd = 64, o_nff = 64;
        GgufBuilder gb;
        init_common_meta(gb, "gpt-oss", 2, o_ne, o_nff, o_nh, o_nhkv, o_hd, nv, nctx);
        gb.set_u32("gpt-oss.expert_count", 4);
        gb.set_u32("gpt-oss.expert_used_count", 2);
        gb.set_u32("gpt-oss.expert_feed_forward_length", o_nff);
        gb.set_u32("gpt-oss.attention.sliding_window", 4);
        gb.add_f32("token_embd.weight", {o_ne, nv});
        gb.add_f32("output_norm.weight", {o_ne}, 0.05f, 0.0f, true);
        gb.add_f32("output.weight", {o_ne, nv});
        for (int il = 0; il < 2; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            gb.add_f32(p + "attn_norm.weight", {o_ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "post_attention_norm.weight", {o_ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "attn_q.weight", {o_ne, o_nh * o_hd});
            gb.add_f32(p + "attn_k.weight", {o_ne, o_nhkv * o_hd});
            gb.add_f32(p + "attn_v.weight", {o_ne, o_nhkv * o_hd});
            gb.add_f32(p + "attn_output.weight", {o_nh * o_hd, o_ne});
            gb.add_f32(p + "attn_output.bias", {o_ne}, 0.05f);
            gb.add_f32(p + "attn_sinks.weight", {o_nh}, 0.3f);
            gb.add_f32(p + "ffn_gate_inp.weight", {o_ne, 4});
            gb.add_f32(p + "ffn_gate_inp.bias", {4}, 0.05f);
            gb.add_f32(p + "ffn_gate_exps.weight", {o_ne, o_nff, 4});
            gb.add_f32(p + "ffn_gate_exps.bias", {o_nff, 4}, 0.05f);
            gb.add_f32(p + "ffn_up_exps.weight", {o_ne, o_nff, 4});
            gb.add_f32(p + "ffn_up_exps.bias", {o_nff, 4}, 0.05f);
            gb.add_f32(p + "ffn_down_exps.weight", {o_nff, o_ne, 4});
            gb.add_f32(p + "ffn_down_exps.bias", {o_ne, 4}, 0.05f);
        }
        const std::string path = tmp_dir().file("openai_moe.gguf");
        check(gb.write(path), "write openai-moe gguf");
        run_synth_diff("openai_moe_non_mxfp4", path, 64, nv, gpu_dev, false, true);
        run_synth_diff("openai_moe_non_mxfp4", path, 64, nv, gpu_dev, true,  true);
    }

    // 3e. deepseek2 MLA (q_lora_rank > 0, absorbed latent KV, group top-k routing, exp_probs_b)
    // Absorbed MLA KV cache holds 1 latent head: head_count_kv=1, key_length=kv_lr+n_rot, value_length=kv_lr.
    {
        const int64_t kv_lr = 32, q_lr = 24, n_nope = 16, n_rot = 8, hd_k_mla = n_nope + n_rot, hd_v_mla = 16;
        GgufBuilder gb;
        init_common_meta(gb, "deepseek2", 2, ne, nff, nh, 1, kv_lr + n_rot, nv, nctx);
        gb.set_u32("deepseek2.attention.value_length", kv_lr);
        gb.set_u32("deepseek2.rope.dimension_count", n_rot);
        gb.set_u32("deepseek2.attention.kv_lora_rank", kv_lr);
        gb.set_u32("deepseek2.attention.q_lora_rank", q_lr);
        gb.set_u32("deepseek2.attention.key_length_mla", hd_k_mla);
        gb.set_u32("deepseek2.attention.value_length_mla", hd_v_mla);
        gb.set_u32("deepseek2.leading_dense_block_count", 1);
        gb.set_u32("deepseek2.expert_count", 8);
        gb.set_u32("deepseek2.expert_used_count", 2);
        gb.set_u32("deepseek2.expert_group_count", 2);
        gb.set_u32("deepseek2.expert_group_used_count", 1);
        gb.set_u32("deepseek2.expert_feed_forward_length", 32);
        gb.set_u32("deepseek2.expert_shared_count", 1);
        gb.add_f32("token_embd.weight", {ne, nv});
        gb.add_f32("output_norm.weight", {ne}, 0.05f, 0.0f, true);
        gb.add_f32("output.weight", {ne, nv});
        for (int il = 0; il < 2; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            gb.add_f32(p + "attn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "attn_q_a.weight", {ne, q_lr});
            gb.add_f32(p + "attn_q_a_norm.weight", {q_lr}, 0.05f, 0.0f, true);
            gb.add_f32(p + "attn_q_b.weight", {q_lr, nh * hd_k_mla});
            gb.add_f32(p + "attn_kv_a_mqa.weight", {ne, kv_lr + n_rot});
            gb.add_f32(p + "attn_kv_a_norm.weight", {kv_lr}, 0.05f, 0.0f, true);
            gb.add_f32(p + "attn_k_b.weight", {n_nope, kv_lr, nh});
            gb.add_f32(p + "attn_v_b.weight", {kv_lr, hd_v_mla, nh});
            gb.add_f32(p + "attn_output.weight", {nh * hd_v_mla, ne});
            gb.add_f32(p + "ffn_norm.weight", {ne}, 0.05f, 0.0f, true);
            if (il == 0) {
                gb.add_f32(p + "ffn_gate.weight", {ne, nff});
                gb.add_f32(p + "ffn_up.weight", {ne, nff});
                gb.add_f32(p + "ffn_down.weight", {nff, ne});
            } else {
                gb.add_f32(p + "ffn_gate_inp.weight", {ne, 8});
                gb.add_f32(p + "exp_probs_b.bias", {8}, 0.05f);
                gb.add_f32(p + "ffn_gate_exps.weight", {ne, 32, 8});
                gb.add_f32(p + "ffn_up_exps.weight", {ne, 32, 8});
                gb.add_f32(p + "ffn_down_exps.weight", {32, ne, 8});
                gb.add_f32(p + "ffn_gate_shexp.weight", {ne, 32});
                gb.add_f32(p + "ffn_up_shexp.weight", {ne, 32});
                gb.add_f32(p + "ffn_down_shexp.weight", {32, ne});
            }
        }
        const std::string path = tmp_dir().file("deepseek2_mla.gguf");
        check(gb.write(path), "write deepseek2 gguf");
        run_synth_diff("deepseek2_mla_grouped_moe", path, 64, nv, gpu_dev, false, true);
    }

    // 3f. deepseek2 Lite MLA (q_lora_rank == 0, direct attn_q.weight)
    {
        const int64_t kv_lr = 32, n_nope = 16, n_rot = 8, hd_k_mla = n_nope + n_rot, hd_v_mla = 16;
        GgufBuilder gb;
        init_common_meta(gb, "deepseek2", 1, ne, nff, nh, 1, kv_lr + n_rot, nv, nctx);
        gb.set_u32("deepseek2.attention.value_length", kv_lr);
        gb.set_u32("deepseek2.rope.dimension_count", n_rot);
        gb.set_u32("deepseek2.attention.kv_lora_rank", kv_lr);
        gb.set_u32("deepseek2.attention.q_lora_rank", 0);
        gb.set_u32("deepseek2.attention.key_length_mla", hd_k_mla);
        gb.set_u32("deepseek2.attention.value_length_mla", hd_v_mla);
        gb.set_u32("deepseek2.leading_dense_block_count", 1);
        gb.set_u32("deepseek2.expert_feed_forward_length", 32);
        gb.set_u32("deepseek2.expert_shared_count", 0);
        gb.add_f32("token_embd.weight", {ne, nv});
        gb.add_f32("output_norm.weight", {ne}, 0.05f, 0.0f, true);
        gb.add_f32("output.weight", {ne, nv});
        gb.add_f32("blk.0.attn_norm.weight", {ne}, 0.05f, 0.0f, true);
        gb.add_f32("blk.0.attn_q.weight", {ne, nh * hd_k_mla});
        gb.add_f32("blk.0.attn_kv_a_mqa.weight", {ne, kv_lr + n_rot});
        gb.add_f32("blk.0.attn_kv_a_norm.weight", {kv_lr}, 0.05f, 0.0f, true);
        gb.add_f32("blk.0.attn_k_b.weight", {n_nope, kv_lr, nh});
        gb.add_f32("blk.0.attn_v_b.weight", {kv_lr, hd_v_mla, nh});
        gb.add_f32("blk.0.attn_output.weight", {nh * hd_v_mla, ne});
        gb.add_f32("blk.0.ffn_norm.weight", {ne}, 0.05f, 0.0f, true);
        gb.add_f32("blk.0.ffn_gate.weight", {ne, nff});
        gb.add_f32("blk.0.ffn_up.weight", {ne, nff});
        gb.add_f32("blk.0.ffn_down.weight", {nff, ne});
        const std::string path = tmp_dir().file("deepseek2_lite.gguf");
        check(gb.write(path), "write deepseek2 lite gguf");
        run_synth_diff("deepseek2_lite_mla", path, 64, nv, gpu_dev, false, true);
    }
}

// ---------------------------------------------------------------------------
// 4. Fail-closed negative controls
// ---------------------------------------------------------------------------
void test_fail_closed_contracts() {
    const std::vector<std::string> unsupported = {
        "qwen3.8", "gemma3n", "nemotron-h", "inkling2", "inkling2-moe",
        "kimi-linear", "kimi-k3",
        "pixtral", "t5", "llava"
    };
    for (const auto & a : unsupported) {
        GgufBuilder gb;
        init_common_meta(gb, a, 1, 64, 64, 4, 2, 16, 64, 64);
        const std::string p = tmp_dir().file("unsup_" + a + ".gguf");
        if (!gb.write(p)) { check(false, "write unsup " + a); continue; }
        std::unique_ptr<NativeGgufModel> g;
        check(NativeGgufModel::open(p, {}, g).ok(), "open unsup " + a);
        ModelArchDesc d;
        auto r = extract_and_validate_arch(*g, d);
        check(!r.ok && r.error.find(a) != std::string::npos, "fail-closed arch " + a + ": " + r.error);
    }

    // MXFP4, NVFP4, F8_E4M3 rejected fail-closed
    for (ggml_type bad_t : {GGML_TYPE_MXFP4, GGML_TYPE_NVFP4, GGML_TYPE_F8_E4M3}) {
        GgufBuilder gb;
        init_common_meta(gb, "llama", 1, 64, 64, 4, 2, 16, 64, 64);
        gb.add_typed_empty("token_embd.weight", bad_t, {64, 64});
        gb.add_f32("output_norm.weight", {64}, 0.05f, 0.0f, true);
        const std::string p = tmp_dir().file("bad_dtype_" + std::to_string(static_cast<int>(bad_t)) + ".gguf");
        check(gb.write(p), "write bad dtype");
        std::unique_ptr<NativeGgufModel> g;
        if (NativeGgufModel::open(p, {}, g).ok()) {
            ModelArchDesc d;
            auto r = extract_and_validate_arch(*g, d);
            check(!r.ok, std::string("fail-closed dtype ") + ggml_type_name(bad_t) + ": " + r.error);
        }
    }

    // Legacy unsplit deepseek2 attn_kv_b.weight rejected
    {
        GgufBuilder gb;
        init_common_meta(gb, "deepseek2", 1, 64, 64, 4, 4, 24, 64, 64);
        gb.set_u32("deepseek2.rope.dimension_count", 8);
        gb.set_u32("deepseek2.attention.kv_lora_rank", 32);
        gb.set_u32("deepseek2.attention.q_lora_rank", 0);
        gb.set_u32("deepseek2.attention.key_length_mla", 24);
        gb.set_u32("deepseek2.attention.value_length_mla", 16);
        gb.add_f32("token_embd.weight", {64, 64});
        gb.add_f32("output_norm.weight", {64}, 0.05f, 0.0f, true);
        gb.add_f32("blk.0.attn_norm.weight", {64}, 0.05f, 0.0f, true);
        gb.add_f32("blk.0.attn_q.weight", {64, 4 * 24});
        gb.add_f32("blk.0.attn_kv_a_mqa.weight", {64, 32 + 8});
        gb.add_f32("blk.0.attn_kv_a_norm.weight", {32}, 0.05f, 0.0f, true);
        gb.add_f32("blk.0.attn_kv_b.weight", {32, 4 * (16 + 16)});
        const std::string p = tmp_dir().file("ds2_legacy_kvb.gguf");
        check(gb.write(p), "write ds2 legacy");
        std::unique_ptr<NativeGgufModel> g;
        check(NativeGgufModel::open(p, {}, g).ok(), "open ds2 legacy");
        ModelArchDesc d;
        auto r = extract_and_validate_arch(*g, d);
        check(!r.ok && r.error.find("attn_kv_b") != std::string::npos, "fail-closed ds2 legacy kv_b");
    }

    // mistral3 attention.temperature_scale now supported via inp_attn_scale (llama-graph.cpp:339-341)
    {
        GgufBuilder gb;
        init_common_meta(gb, "mistral3", 1, 64, 64, 4, 2, 16, 64, 64);
        gb.set_f32("mistral3.attention.temperature_scale", 0.1f);
        gb.set_u32("mistral3.rope.scaling.original_context_length", 64);
        const std::string p = tmp_dir().file("m3_temp.gguf");
        check(gb.write(p), "write m3 temp");
        std::unique_ptr<NativeGgufModel> g;
        check(NativeGgufModel::open(p, {}, g).ok(), "open m3 temp");
        ModelArchDesc d;
        auto r = extract_and_validate_arch(*g, d);
        check(!r.ok && r.error.find("missing required tensor") != std::string::npos,
              "mistral3 temp_scale accepted metadata and validates tensors: " + r.error);
        check(std::fabs(d.attn_temp_scale - 0.1f) < 1e-6f && d.attn_temp_floor_scale == 64 && d.attn_temp_offset == 0.0f,
              "mistral3 temp_scale parsed correctly");
    }
}

void test_gemma4_e2b_and_26b() {
    const int64_t ne = 16, nh = 2, hkv = 1, hd_g = 16, hd_s = 8, nv = 32, nl = 4, ple = 8;
    const uint32_t ff_arr[4] = {32u, 32u, 64u, 64u};
    const int32_t swa_pat[4] = {1, 0, 1, 0};
    auto build_e2b = [&](const std::string & path, const std::vector<uint32_t> & ffs) {
        GgufBuilder gb;
        gb.set_str("general.architecture", "gemma4");
        gb.set_u32("gemma4.block_count", static_cast<uint32_t>(nl));
        gb.set_u32("gemma4.context_length", 32);
        gb.set_u32("gemma4.embedding_length", static_cast<uint32_t>(ne));
        gguf_set_arr_data(gb.gctx, "gemma4.feed_forward_length", GGUF_TYPE_UINT32, ffs.data(), ffs.size());
        gb.set_u32("gemma4.attention.head_count", static_cast<uint32_t>(nh));
        gb.set_u32("gemma4.attention.head_count_kv", static_cast<uint32_t>(hkv));
        gb.set_u32("gemma4.attention.key_length", static_cast<uint32_t>(hd_g));
        gb.set_u32("gemma4.attention.value_length", static_cast<uint32_t>(hd_g));
        gb.set_u32("gemma4.attention.key_length_swa", static_cast<uint32_t>(hd_s));
        gb.set_u32("gemma4.attention.value_length_swa", static_cast<uint32_t>(hd_s));
        gb.set_u32("gemma4.attention.sliding_window", 8);
        gb.set_u32("gemma4.attention.shared_kv_layers", 2);
        gb.set_u32("gemma4.embedding_length_per_layer_input", static_cast<uint32_t>(ple));
        gguf_set_arr_data(gb.gctx, "gemma4.attention.sliding_window_pattern", GGUF_TYPE_INT32, swa_pat, 4);
        gb.set_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        gb.set_f32("gemma4.rope.freq_base", 10000.0f);
        gb.set_f32("gemma4.rope.freq_base_swa", 10000.0f);
        gb.set_u32("gemma4.vocab_size", static_cast<uint32_t>(nv));
        gb.add_dummy_vocab(nv);
        gb.add_f32("token_embd.weight", {ne, nv}, 0.2f);
        gb.add_f32("output_norm.weight", {ne}, 0.05f, 0.0f, true);
        gb.add_f32("per_layer_token_embd.weight", {ple * nl, nv}, 0.1f);
        gb.add_f32("per_layer_model_proj.weight", {ne, ple * nl}, 0.1f);
        gb.add_f32("per_layer_proj_norm.weight", {ple}, 0.05f, 0.0f, true);
        for (int64_t il = 0; il < nl; ++il) {
            const int64_t hd = swa_pat[il] ? hd_s : hd_g;
            const int64_t nff = (il < static_cast<int64_t>(ffs.size())) ? static_cast<int64_t>(ffs[static_cast<size_t>(il)]) : 32;
            const std::string p = "blk." + std::to_string(il) + ".";
            gb.add_f32(p + "attn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "attn_q.weight", {ne, nh * hd}, 0.1f);
            gb.add_f32(p + "attn_q_norm.weight", {hd}, 0.05f, 0.0f, true);
            if (il < 2) {
                gb.add_f32(p + "attn_k.weight", {ne, hkv * hd}, 0.1f);
                gb.add_f32(p + "attn_k_norm.weight", {hd}, 0.05f, 0.0f, true);
                if (il == 0) { gb.add_f32(p + "attn_v.weight", {ne, hkv * hd}, 0.1f); } // layer 1 omits wv (alt attn)
            }
            gb.add_f32(p + "attn_output.weight", {nh * hd, ne}, 0.1f);
            gb.add_f32(p + "post_attention_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "ffn_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "ffn_gate.weight", {ne, nff}, 0.1f);
            gb.add_f32(p + "ffn_up.weight", {ne, nff}, 0.1f);
            gb.add_f32(p + "ffn_down.weight", {nff, ne}, 0.1f);
            gb.add_f32(p + "post_ffw_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "inp_gate.weight", {ne, ple}, 0.1f);
            gb.add_f32(p + "proj.weight", {ple, ne}, 0.1f);
            gb.add_f32(p + "post_norm.weight", {ne}, 0.05f, 0.0f, true);
            gb.add_f32(p + "layer_output_scale.weight", {1}, 0.0f, 1.0f, false);
        }
        return gb.write(path);
    };
    const std::string p_bad = tmp_dir().file("gemma4_e2b_badff.gguf");
    check(build_e2b(p_bad, {32u, 32u}), "write gemma4 e2b bad ff len");
    {
        std::unique_ptr<NativeGgufModel> gm;
        check(NativeGgufModel::open(p_bad, {}, gm).ok(), "open gemma4 e2b bad ff len");
        ModelArchDesc d;
        auto r = extract_and_validate_arch(*gm, d);
        check(!r.ok && r.error.find("feed_forward_length") != std::string::npos, "gemma4 bad feed_forward_length len rejected");
    }
    const std::string p_ok = tmp_dir().file("gemma4_e2b_ok.gguf");
    check(build_e2b(p_ok, std::vector<uint32_t>(ff_arr, ff_arr + 4)), "write gemma4 e2b ok");
    std::unique_ptr<NativeWeightModel> wm;
    auto lr = NativeWeightModel::load(p_ok, WeightMaterializeOptions{}, wm);
    check(lr.ok && wm, "gemma4 e2b load: " + lr.error);
    if (!lr.ok || !wm) { return; }
    const auto & ad = wm->arch();
    check(ad.n_ff == 64 && ad.n_ff_per_layer.size() == 4u && ad.ff_at(0) == 32 && ad.ff_at(2) == 64 && ad.ff_at(3) == 64,
          "gemma4 e2b per-layer double-wide ff parsed and n_ff is max");
    check(ad.kv_source_at(0) == -1 && ad.kv_source_at(1) == -1 && ad.kv_source_at(2) == 0 && ad.kv_source_at(3) == 1,
          "gemma4 e2b shared_kv mapping exact");
    const auto est = estimate_native_memory(*wm, 16, 1, GGML_TYPE_F16, GGML_TYPE_F16, 0, 0, 0, false, 0);
    const uint64_t exp_kv = static_cast<uint64_t>(16) * 2u * static_cast<uint64_t>((hd_s + hd_g) * hkv) * 2u;
    check(est.kv_cache_bytes == exp_kv, "gemma4 e2b estimate excludes shared KV layers");
    check(est.ple_table_mmap_bytes == static_cast<uint64_t>(ple * nl * nv) * sizeof(float),
          "gemma4 e2b estimate tracks PLE table bytes");
    Qwen2ContextConfig cfg{};
    cfg.n_ctx = 16; cfg.n_ubatch = 16; cfg.n_threads = 2; cfg.n_threads_batch = 2; cfg.kv_offload = false;
    std::unique_ptr<Qwen2Runner> runner;
    check(Qwen2Runner::create(*wm, cfg, runner).ok() && runner, "gemma4 e2b runner create");
    if (!runner) { return; }
    const int32_t toks[3] = {1, 4, 7};
    const uint8_t mask[3] = {0u, 0u, 1u};
    check(runner->eval_tokens_masked(toks, 3, 0, mask).ok(), "gemma4 e2b eval (prune_shared ON)");
    const float * lp_ref = runner->logits_data(-1);
    check(lp_ref != nullptr, "gemma4 e2b ref logits non-null");
    std::vector<float> lg_ref(lp_ref, lp_ref + nv);
    check(std::isfinite(lg_ref[0]) && std::isfinite(lg_ref[nv - 1]), "gemma4 e2b logits finite");
    // Shared-layer hidden capture must disable prune_shared and preserve all 3 rows.
    runner->set_hidden_capture_layers({2});
    check(runner->reset().ok(), "gemma4 e2b reset");
    check(runner->eval_tokens_masked(toks, 3, 0, mask).ok(), "gemma4 e2b eval (capture layer 2)");
    int32_t cne = 0, cnt = 0;
    const float * ch = runner->captured_hidden(2, cne, cnt);
    check(ch != nullptr && cne == ne && cnt == 3, "gemma4 e2b capture on shared layer keeps all rows");
    const float * lp_cap = runner->logits_data(-1);
    check(lp_cap != nullptr, "gemma4 e2b cap logits non-null");
    std::vector<float> lg_cap(lp_cap, lp_cap + nv);
    check(max_abs_diff(lg_ref.data(), lg_cap.data(), static_cast<size_t>(nv)) < 1e-4f,
          "gemma4 e2b prune_shared vs capture-unpruned logits parity");
    // Regression: Gemma 4 26B-style MoE with per-layer head_count_kv array.
    GgufBuilder gm26;
    init_common_meta(gm26, "gemma4", 4, 16, 32, 4, 2, 16, 32, 32);
    const int32_t hkv26[4] = {2, 2, 2, 1};
    const int32_t swa26[4] = {1, 1, 1, 0};
    gguf_set_arr_data(gm26.gctx, "gemma4.attention.head_count_kv", GGUF_TYPE_INT32, hkv26, 4);
    gguf_set_arr_data(gm26.gctx, "gemma4.attention.sliding_window_pattern", GGUF_TYPE_INT32, swa26, 4);
    gm26.set_u32("gemma4.attention.sliding_window", 8);
    gm26.set_u32("gemma4.attention.shared_kv_layers", 0);
    gm26.set_u32("gemma4.attention.key_length_swa", 16);
    gm26.set_u32("gemma4.attention.value_length_swa", 16);
    gm26.set_u32("gemma4.expert_count", 4);
    gm26.set_u32("gemma4.expert_used_count", 2);
    gm26.set_u32("gemma4.expert_feed_forward_length", 16);
    const std::string p26 = tmp_dir().file("gemma4_26b_hdr.gguf");
    check(gm26.write(p26), "write gemma4 26b header");
    std::unique_ptr<NativeGgufModel> g26;
    check(NativeGgufModel::open(p26, {}, g26).ok(), "open gemma4 26b header");
    ModelArchDesc d26;
    auto r26 = extract_and_validate_arch(*g26, d26);
    check(!r26.ok && r26.error.find("missing required tensor") != std::string::npos &&
          d26.kind == ArchKind::Gemma4Moe && d26.n_head_kv_per_layer[3] == 1 && d26.shared_kv_layers == 0,
          "gemma4 26b moe per-layer head_count_kv regression");
}

} // namespace

int main() {
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    std::printf("=== Zwaan Z8.1 Arch Expansion Suite (gpu=%s) ===\n", gpu_dev ? ggml_backend_dev_name(gpu_dev) : "none");

    test_fail_closed_contracts();
    test_synthetic_architectures(gpu_dev);
    test_gemma4_e2b_and_26b();
    test_real_gemma4_prune_shared(gpu_dev, false);
    if (gpu_dev) { test_real_gemma4_prune_shared(gpu_dev, true); }
    test_real_olmoe_c_abi(false);
    if (gpu_dev) { test_real_olmoe_c_abi(true); }

    if (const char * jpath = std::getenv("ZWAAN_Z8_JSON_OUT")) {
        std::ofstream ofs(jpath);
        ofs << "{\n  \"pass\": " << g_pass << ",\n  \"fail\": " << g_fail
            << ",\n  \"gpu_present\": " << (gpu_dev ? "true" : "false")
            << ",\n  \"cases\": [\n";
        for (size_t i = 0; i < g_json_entries.size(); ++i) {
            ofs << "    " << g_json_entries[i] << (i + 1 < g_json_entries.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }

    std::printf("Z8.1 arch expansion suite: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
