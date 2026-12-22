// ARGUS G3-P P8 — Quantized KV Quality & Walsh-Hadamard Rotation Evaluation Harness.
// Zero libllama dependency (uses libargus_native_runtime + libargus_native_core directly).
//
// Evaluates all 5 KV configurations on the exact same model & corpora:
//   1. F16 KV (ground truth reference)
//   2. Q8_0 unrotated (ZWAAN_KV_ROT_DISABLE=1)
//   3. Q8_0 rotated   (ARGUS native Walsh-Hadamard FWHT)
//   4. Q4_0 unrotated (ZWAAN_KV_ROT_DISABLE=1)
//   5. Q4_0 rotated   (ARGUS native Walsh-Hadamard FWHT)
//
// Metrics per mode:
//   - Perplexity (PPL) on a 256-token technical passage (teacher-forced NLL)
//   - Mean & max KL divergence D_KL(P_F16 || P_KV)
//   - Logit RMSE & max_abs_diff vs F16 ground truth
//   - Top-5 overlap % & teacher-forced greedy agreement %
//   - 64-token free-running greedy agreement % & generation sample
//   - 1024-token needle-in-a-haystack retrieval pass/fail
//   - Prefill tok/s, Decode tok/s, KV + rotation VRAM bytes

#include "argus_qwen2_runner.h"
#include "argus_tokenizer.h"
#include "argus_weight_loader.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace argus::native;

namespace {

std::vector<double> softmax_f64(const float * logits, int64_t n) {
    double mx = -1e300;
    for (int64_t i = 0; i < n; ++i) {
        if (logits[i] > mx) { mx = logits[i]; }
    }
    std::vector<double> p(static_cast<size_t>(n));
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        p[static_cast<size_t>(i)] = std::exp(static_cast<double>(logits[i]) - mx);
        sum += p[static_cast<size_t>(i)];
    }
    const double inv = 1.0 / sum;
    for (int64_t i = 0; i < n; ++i) { p[static_cast<size_t>(i)] *= inv; }
    return p;
}

std::vector<int32_t> top_k_indices(const float * logits, int64_t n, int k) {
    std::vector<std::pair<float, int32_t>> best;
    best.reserve(static_cast<size_t>(k) + 1);
    for (int64_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (static_cast<int>(best.size()) < k || v > best.back().first) {
            best.emplace_back(v, static_cast<int32_t>(i));
            std::sort(best.begin(), best.end(), [](const auto & a, const auto & b) {
                return a.first > b.first;
            });
            if (static_cast<int>(best.size()) > k) { best.pop_back(); }
        }
    }
    std::vector<int32_t> ids;
    for (const auto & kv : best) { ids.push_back(kv.second); }
    return ids;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

struct ModeSpec {
    const char * name;
    ggml_type    kv_type;
    bool         rot_enable;
};

struct StepSnapshot {
    std::vector<float> logits;
    int32_t            top1 = -1;
};

} // namespace

int main(int argc, char ** argv) {
    const std::string model_path = (argc > 1)
        ? argv[1]
        : "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf";

    ggml_backend_load_all();
    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu_dev = d;
            break;
        }
    }
    if (!gpu_dev) {
        std::cerr << "No GPU device available for P8 KV quality evaluation\n";
        return 1;
    }

    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = 99;
    wopt.gpu_device   = gpu_dev;
    std::unique_ptr<NativeWeightModel> model;
    auto mr = NativeWeightModel::load(model_path, wopt, model);
    if (!mr) {
        std::cerr << "Model load failed: " << mr.error << "\n";
        return 1;
    }

    std::unique_ptr<ArgusTokenizer> tok_ptr;
    auto tr = ArgusTokenizer::load(model->gguf(), tok_ptr);
    if (!tr || !tok_ptr) {
        std::cerr << "Tokenizer load failed: " << tr.error << "\n";
        return 1;
    }
    ArgusTokenizer & tok = *tok_ptr;

    // 1. Technical passage for PPL + KL + RMSE + Top-5 (teacher-forced over 160 tokens after 64-tok prefix)
    const std::string ppl_text =
        "Modern large language model inference on consumer GPUs with limited VRAM is primarily "
        "constrained by memory bandwidth during autoregressive decoding and by KV cache capacity "
        "at longer context lengths. Quantizing key and value tensors from 16-bit floating point "
        "to 8-bit or 4-bit block formats cuts KV memory footprint by two to four times, enabling "
        "significantly larger context windows on 4 GB GPUs. However, transformer attention layers "
        "frequently exhibit massive channel-wise activation outliers in key projections caused by "
        "learned biases and rotary positional embeddings. Under naive per-block quantization, a "
        "single outlier channel expands the quantization scale across all 32 elements in its block, "
        "destroying precision in the remaining normal channels and severely inflating perplexity. "
        "Applying an orthogonal Walsh-Hadamard transform before key and value quantization spreads "
        "outlier energy uniformly across every coordinate while preserving inner products exactly "
        "because orthogonal matrices satisfy H^T H = I and H^2 = I. When combined with fast warp "
        "register butterfly kernels, the orthogonal transform adds minimal latency overhead while "
        "recovering almost all of the lost attention fidelity under aggressive 4-bit compression.";

    const auto ppl_ids = tok.encode(ppl_text, false, false);
    const size_t n_prefix = 64;
    const size_t n_eval_steps = std::min<size_t>(128, ppl_ids.size() > n_prefix + 1 ? (ppl_ids.size() - n_prefix - 1) : 0);

    // 2. Generation prompt (ChatML)
    std::string gen_prompt;
    tok.apply_chat_template(
        {{"user", "Explain in two concise sentences why memory bandwidth limits LLM decoding speed."}},
        true, "", gen_prompt);
    const auto gen_prompt_ids = tok.encode(gen_prompt, false, true);

    // 3. Long-context Needle-in-a-Haystack (~1024 tokens)
    std::string haystack = "System calibration log archive:\n";
    for (int i = 0; i < 24; ++i) {
        haystack += "Entry " + std::to_string(i + 1) +
            ": Thermal sensors nominal, PCIe link Gen4 x8 active, memory controller ECC clear, "
            "scheduler queue depth stable across compute lanes.\n";
    }
    haystack += "CRITICAL PASSKEY RECORD: The exact secret launch code is ALPHA-7392-OMEGA.\n";
    for (int i = 24; i < 48; ++i) {
        haystack += "Entry " + std::to_string(i + 1) +
            ": Thermal sensors nominal, PCIe link Gen4 x8 active, memory controller ECC clear, "
            "scheduler queue depth stable across compute lanes.\n";
    }
    std::string needle_prompt;
    tok.apply_chat_template(
        {{"user", haystack + "\nWhat is the exact secret launch code mentioned in the log above? Reply with only the code."}},
        true, "", needle_prompt);
    const auto needle_ids = tok.encode(needle_prompt, false, true);

    const ModeSpec modes[] = {
        {"f16",          GGML_TYPE_F16,  false},
        {"q8_0_unrot",   GGML_TYPE_Q8_0, false},
        {"q8_0_rot",     GGML_TYPE_Q8_0, true},
        {"q4_0_unrot",   GGML_TYPE_Q4_0, false},
        {"q4_0_rot",     GGML_TYPE_Q4_0, true},
    };

    const int64_t n_vocab = model->arch().n_vocab;
    std::vector<StepSnapshot> f16_snaps;
    std::vector<int32_t>      f16_gen_ids;

    std::cout << "{\n  \"model\": \"" << json_escape(model_path.substr(model_path.find_last_of('/') + 1)) << "\",\n"
              << "  \"ppl_prefix_tokens\": " << n_prefix << ",\n"
              << "  \"ppl_eval_tokens\": " << n_eval_steps << ",\n"
              << "  \"needle_prompt_tokens\": " << needle_ids.size() << ",\n"
              << "  \"modes\": [\n";

    for (size_t mi = 0; mi < 5; ++mi) {
        const auto & ms = modes[mi];
        if (ms.rot_enable) { ::unsetenv("ZWAAN_KV_ROT_DISABLE"); }
        else               { ::setenv("ZWAAN_KV_ROT_DISABLE", "1", 1); }

        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx         = 2048;
        ccfg.n_ubatch      = 512;
        ccfg.n_threads     = 4;
        ccfg.n_threads_batch = 4;
        ccfg.kv_type_k     = ms.kv_type;
        ccfg.kv_type_v     = ms.kv_type;
        ccfg.kv_offload    = true;
        ccfg.attn_dispatch = AttentionDispatch::FlashAttn;

        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*model, ccfg, runner);
        if (!cr) {
            std::cerr << "Runner create failed for " << ms.name << ": " << cr.error << "\n";
            return 1;
        }

        // Warmup 1 token + reset
        (void)runner->eval_tokens(ppl_ids.data(), 1, 0, true);
        (void)runner->reset();

        // A. Teacher-forced PPL + KL + RMSE + Top-5 vs F16
        auto r = runner->eval_tokens(ppl_ids.data(), n_prefix, 0, true);
        if (!r) { std::cerr << "PPL prefix failed: " << r.error << "\n"; return 1; }

        double nll_sum = 0.0;
        double kl_sum = 0.0, kl_max = 0.0;
        double sq_err_sum = 0.0, max_abs = 0.0;
        int64_t total_elems = 0;
        int top5_hits = 0, tf_greedy_hits = 0;

        for (size_t s = 0; s < n_eval_steps; ++s) {
            const float * lg = runner->logits_data(-1);
            const auto probs = softmax_f64(lg, n_vocab);
            const int32_t target_tok = ppl_ids[n_prefix + s];
            nll_sum += -std::log(std::max(probs[static_cast<size_t>(target_tok)], 1e-30));

            int32_t pred_tok = -1;
            runner->sample_greedy(-1, pred_tok);

            if (mi == 0) {
                StepSnapshot snap;
                snap.logits.assign(lg, lg + n_vocab);
                snap.top1 = pred_tok;
                f16_snaps.push_back(std::move(snap));
            } else {
                const auto & ref = f16_snaps[s];
                const auto p_ref = softmax_f64(ref.logits.data(), n_vocab);
                double kl = 0.0;
                for (int64_t v = 0; v < n_vocab; ++v) {
                    const double pr = p_ref[static_cast<size_t>(v)];
                    if (pr > 1e-12) {
                        kl += pr * std::log(pr / std::max(probs[static_cast<size_t>(v)], 1e-30));
                    }
                    const double d = std::abs(static_cast<double>(lg[v]) - static_cast<double>(ref.logits[static_cast<size_t>(v)]));
                    if (d > max_abs) { max_abs = d; }
                    sq_err_sum += d * d;
                }
                total_elems += n_vocab;
                kl_sum += kl;
                if (kl > kl_max) { kl_max = kl; }
                if (pred_tok == ref.top1) { tf_greedy_hits++; }

                const auto t5_ref = top_k_indices(ref.logits.data(), n_vocab, 5);
                const auto t5_cur = top_k_indices(lg, n_vocab, 5);
                for (int32_t id : t5_cur) {
                    if (std::find(t5_ref.begin(), t5_ref.end(), id) != t5_ref.end()) { top5_hits++; }
                }
            }

            if (s + 1 < n_eval_steps) {
                r = runner->eval_tokens(&target_tok, 1, static_cast<int32_t>(n_prefix + s), true);
                if (!r) { std::cerr << "PPL step failed: " << r.error << "\n"; return 1; }
            }
        }
        const double ppl = std::exp(nll_sum / static_cast<double>(n_eval_steps));
        const double mean_kl = (mi == 0) ? 0.0 : (kl_sum / static_cast<double>(n_eval_steps));
        const double rmse = (mi == 0 || total_elems == 0) ? 0.0 : std::sqrt(sq_err_sum / static_cast<double>(total_elems));
        const double top5_pct = (mi == 0) ? 100.0 : (100.0 * top5_hits / (5.0 * static_cast<double>(n_eval_steps)));
        const double tf_agree_pct = (mi == 0) ? 100.0 : (100.0 * tf_greedy_hits / static_cast<double>(n_eval_steps));

        // B. 64-token free-running generation + throughput measurement
        (void)runner->reset();
        const auto t_pf0 = std::chrono::steady_clock::now();
        r = runner->eval_tokens(gen_prompt_ids.data(), gen_prompt_ids.size(), 0, true);
        int32_t cur_tok = -1;
        runner->sample_greedy(-1, cur_tok);
        const auto t_pf1 = std::chrono::steady_clock::now();
        const double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

        std::vector<int32_t> gen_ids;
        gen_ids.push_back(cur_tok);
        int32_t pos = static_cast<int32_t>(gen_prompt_ids.size());
        const auto t_d0 = std::chrono::steady_clock::now();
        for (int g = 1; g < 64; ++g) {
            r = runner->eval_tokens(&cur_tok, 1, pos++, true);
            if (!r) { break; }
            runner->sample_greedy(-1, cur_tok);
            gen_ids.push_back(cur_tok);
        }
        const auto t_d1 = std::chrono::steady_clock::now();
        const double dec_ms = std::chrono::duration<double, std::milli>(t_d1 - t_d0).count();
        const double dec_tps = 63.0 * 1000.0 / dec_ms;
        const double pf_tps  = static_cast<double>(gen_prompt_ids.size()) * 1000.0 / pf_ms;

        if (mi == 0) { f16_gen_ids = gen_ids; }
        int free_agree = 0;
        for (size_t i = 0; i < gen_ids.size() && i < f16_gen_ids.size(); ++i) {
            if (gen_ids[i] == f16_gen_ids[i]) { free_agree++; }
        }
        const double free_agree_pct = 100.0 * free_agree / static_cast<double>(gen_ids.size());
        const std::string gen_text = tok.decode(gen_ids.data(), gen_ids.size(), true, false);

        // C. Long-context needle retrieval (~1024 tokens)
        (void)runner->reset();
        r = runner->eval_tokens(needle_ids.data(), needle_ids.size(), 0, true);
        int32_t nt = -1;
        runner->sample_greedy(-1, nt);
        std::vector<int32_t> ngen;
        ngen.push_back(nt);
        int32_t npos = static_cast<int32_t>(needle_ids.size());
        for (int g = 1; g < 24; ++g) {
            if (tok.is_eog(nt)) { break; }
            r = runner->eval_tokens(&nt, 1, npos++, true);
            if (!r) { break; }
            runner->sample_greedy(-1, nt);
            ngen.push_back(nt);
        }
        const std::string needle_out = tok.decode(ngen.data(), ngen.size(), true, false);
        const bool needle_pass = (needle_out.find("ALPHA-7392-OMEGA") != std::string::npos);

        const auto st = runner->stats();
        std::cout << std::fixed << std::setprecision(5)
                  << "    {\n"
                  << "      \"mode\": \"" << ms.name << "\",\n"
                  << "      \"n_rot_k\": " << runner->kv_cache().n_rot_k() << ",\n"
                  << "      \"n_rot_v\": " << runner->kv_cache().n_rot_v() << ",\n"
                  << "      \"kv_total_bytes\": " << st.kv_cache_bytes << ",\n"
                  << "      \"workspace_gpu_bytes\": " << st.compute_workspace_gpu << ",\n"
                  << "      \"ppl\": " << ppl << ",\n"
                  << "      \"mean_kl_vs_f16\": " << mean_kl << ",\n"
                  << "      \"max_kl_vs_f16\": " << kl_max << ",\n"
                  << "      \"logit_rmse_vs_f16\": " << rmse << ",\n"
                  << "      \"logit_max_abs_vs_f16\": " << max_abs << ",\n"
                  << "      \"top5_overlap_pct\": " << std::setprecision(2) << top5_pct << ",\n"
                  << "      \"teacher_forced_greedy_pct\": " << tf_agree_pct << ",\n"
                  << "      \"free_running_64_agree_pct\": " << free_agree_pct << ",\n"
                  << "      \"needle_1k_pass\": " << (needle_pass ? "true" : "false") << ",\n"
                  << "      \"needle_output\": \"" << json_escape(needle_out) << "\",\n"
                  << "      \"prefill_tok_s\": " << std::setprecision(1) << pf_tps << ",\n"
                  << "      \"decode_tok_s\": " << dec_tps << ",\n"
                  << "      \"gen_preview\": \"" << json_escape(gen_text.substr(0, 140)) << "\"\n"
                  << "    }" << (mi + 1 < 5 ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}
