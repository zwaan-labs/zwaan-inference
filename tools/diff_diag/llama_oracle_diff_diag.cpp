// Layer-level differential diagnostic harness for ARGUS (G0.1 / G1.7 / G3 native graph oracle).
// Captures intermediate GGML tensors via cb_eval, full sequence state (KV + recurrent + indexer),
// full step-0 logits, and multi-step top-20 logprobs/tokens for bit-exact / numerical comparison.
//
// Build example (from repo root):
//   c++ -std=c++17 -O2 -Iscratch/llama.cpp-v240/include -Iscratch/llama.cpp-v240/ggml/include \
//       tools/diff_diag/llama_oracle_diff_diag.cpp -Lscratch/llama.cpp-v240/build-cuda/bin \
//       -Wl,-rpath,'$ORIGIN/../scratch/llama.cpp-v240/build-cuda/bin' -lllama -lggml -lggml-base \
//       -o scratch/llama_oracle_diff_diag

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct CaptureCtx {
    fs::path out_dir;
    bool enabled = false;
    bool g3_golden = false;
    std::map<std::string, int> name_counts;
    std::vector<std::string> log_lines;
};

static uint64_t fnv1a_bytes(const uint8_t * data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static bool is_tok_embd_op(const struct ggml_tensor * t) {
    return t && t->op == GGML_OP_GET_ROWS && t->src[0] &&
           std::strcmp(t->src[0]->name, "token_embd.weight") == 0;
}

static bool want_tensor(const struct ggml_tensor * t, bool g3_golden) {
    if (!t) return false;
    if (g3_golden && is_tok_embd_op(t)) return true;
    const char * name = t->name;
    if (!name) return false;
    static const char * kExact[] = {"result_norm", "result_output", "hc_init", "ple_embd", "inp_embd"};
    for (const char * k : kExact) {
        if (std::strcmp(name, k) == 0) return true;
    }
    if (g3_golden) {
        static const char * kGoldenPrefix[] = {
            "attn_norm-", "Qcur-", "Kcur-", "Vcur-",
            "__fattn__-", "kqv_out-", "attn_out-",
            "ffn_inp-", "ffn_norm-", "ffn_out-", "l_out-",
        };
        for (const char * p : kGoldenPrefix) {
            if (std::strncmp(name, p, std::strlen(p)) == 0) return true;
        }
        return false;
    }
    static const char * kPrefix[] = {
        "l_out-", "l_last-", "ffn_out-", "attn_out-",
        "ple_conv_out-", "ple_gate-",
        "indexer_k_raw-", "indexer_k-", "indexer_score-", "indexer_top_k-", "indexer_sel-",
        "conv_state_at-",
    };
    for (const char * p : kPrefix) {
        if (std::strncmp(name, p, std::strlen(p)) == 0) return true;
    }
    return false;
}

static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = static_cast<CaptureCtx *>(user_data);
    if (!cap || !cap->enabled) return true;
    if (ask) {
        return want_tensor(t, cap->g3_golden);
    }
    const std::string name = (cap->g3_golden && is_tok_embd_op(t)) ? "inp_embd" : std::string(t->name);
    const int occ = cap->name_counts[name]++;
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(t, buf.data(), 0, nbytes);
    const uint64_t digest = fnv1a_bytes(buf.data(), nbytes);

    char fname[256];
    std::snprintf(fname, sizeof(fname), "%s__occ%d.bin", name.c_str(), occ);
    std::ofstream ofs(cap->out_dir / fname, std::ios::binary);
    int64_t hdr[5] = {
        static_cast<int64_t>(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3]
    };
    ofs.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(nbytes));

    double l2 = 0.0, max_abs = 0.0;
    std::string head_vals;
    if (t->type == GGML_TYPE_F32) {
        const float * f = reinterpret_cast<const float *>(buf.data());
        const size_t n = nbytes / sizeof(float);
        for (size_t i = 0; i < n; ++i) {
            const double v = f[i];
            l2 += v * v;
            if (std::fabs(v) > max_abs) max_abs = std::fabs(v);
        }
        l2 = std::sqrt(l2);
        const size_t show = std::min<size_t>(4, n);
        for (size_t i = 0; i < show; ++i) {
            char vbuf[32];
            std::snprintf(vbuf, sizeof(vbuf), "%s%.6g", i ? "," : "", f[i]);
            head_vals += vbuf;
        }
    }
    char line[640];
    std::snprintf(line, sizeof(line),
                  "%s occ=%d type=%d shape=[%lld,%lld,%lld,%lld] bytes=%zu fnv64=%016llx l2=%.6f max=%.6f head=[%s]",
                  name.c_str(), occ, static_cast<int>(t->type),
                  static_cast<long long>(t->ne[0]), static_cast<long long>(t->ne[1]),
                  static_cast<long long>(t->ne[2]), static_cast<long long>(t->ne[3]),
                  nbytes, static_cast<unsigned long long>(digest), l2, max_abs, head_vals.c_str());
    cap->log_lines.push_back(line);
    return true;
}

static std::string build_deterministic_prompt(int repeat_items) {
    const std::string unit =
        "Heterogeneous inference splits weights across discrete VRAM and host DDR memory. "
        "Recurrent blocks maintain fixed state while attention caches key-value projections. ";
    std::string out = "[DIFF_DIAG]\n";
    for (int i = 0; i < repeat_items; ++i) {
        out += "Item " + std::to_string(i) + ": " + unit;
    }
    out += "\n\nQuestion: What is the main topic of the text?\nAnswer:";
    return out;
}

static std::vector<llama_token> tokenize_exact(const llama_vocab * vocab, int target_tokens) {
    const int reps = std::max(16, target_tokens / 12 + 16);
    const std::string text = build_deterministic_prompt(reps);
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           toks.data(), static_cast<int32_t>(toks.size()), true, true);
    if (n < 0) {
        toks.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           toks.data(), static_cast<int32_t>(toks.size()), true, true);
    }
    toks.resize(static_cast<size_t>(n));
    const std::string suffix = "\n\nQuestion: What is the main topic of the text?\nAnswer:";
    std::vector<llama_token> suf(64);
    int ns = llama_tokenize(vocab, suffix.c_str(), static_cast<int32_t>(suffix.size()),
                            suf.data(), static_cast<int32_t>(suf.size()), false, false);
    suf.resize(static_cast<size_t>(std::max(ns, 0)));
    const size_t body_len = static_cast<size_t>(target_tokens) > suf.size()
        ? (static_cast<size_t>(target_tokens) - suf.size())
        : 0;
    std::vector<llama_token> res(toks.begin(), toks.begin() + static_cast<ptrdiff_t>(std::min(body_len, toks.size())));
    res.insert(res.end(), suf.begin(), suf.end());
    return res;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string out_dir;
    uint32_t n_ctx = 2048;
    uint32_t n_ubatch = 512;
    int target_tokens = 525;
    int n_decode_steps = 32;
    int n_gpu_layers = 99;
    int n_cpu_moe = 0;
    int gpu_moe_first_n = 0;
    int last_n_logits = 1;
    bool capture_tensors = true;
    bool g3_golden = false;
    std::string explicit_prompt;
    ggml_type kv_type = GGML_TYPE_Q8_0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) explicit_prompt = argv[++i];
        else if (a == "--g3-golden") g3_golden = true;
        else if (a == "--n-ctx" && i + 1 < argc) n_ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--n-ubatch" && i + 1 < argc) n_ubatch = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--tokens" && i + 1 < argc) target_tokens = std::stoi(argv[++i]);
        else if (a == "--decode" && i + 1 < argc) n_decode_steps = std::stoi(argv[++i]);
        else if (a == "--ngl" && i + 1 < argc) n_gpu_layers = std::stoi(argv[++i]);
        else if (a == "--ncmoe" && i + 1 < argc) n_cpu_moe = std::stoi(argv[++i]);
        else if (a == "--gpu-moe-first-n" && i + 1 < argc) gpu_moe_first_n = std::stoi(argv[++i]);
        else if (a == "--last-n-logits" && i + 1 < argc) last_n_logits = std::stoi(argv[++i]);
        else if (a == "--kv-type" && i + 1 < argc) {
            std::string kt = argv[++i];
            if (kt == "f16") kv_type = GGML_TYPE_F16;
            else if (kt == "q4_0") kv_type = GGML_TYPE_Q4_0;
            else kv_type = GGML_TYPE_Q8_0;
        }
        else if (a == "--no-tensors") capture_tensors = false;
    }

    if (model_path.empty() || out_dir.empty()) {
        std::fprintf(stderr, "Usage: llama_oracle_diff_diag --model <gguf> --out <dir> [--n-ctx N] [--n-ubatch N] [--tokens N] [--decode N] [--ngl N] [--ncmoe N] [--gpu-moe-first-n N] [--kv-type f16|q8_0|q4_0] [--no-tensors]\n");
        return 1;
    }

    fs::create_directories(out_dir);
    llama_backend_init();

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_type_t cpu_buft = cpu_dev ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
    std::vector<std::string> patterns;
    for (int il = gpu_moe_first_n; il < n_cpu_moe; ++il) {
        patterns.push_back("blk\\." + std::to_string(il) + "\\.ffn_.*_exps\\.weight");
    }
    std::vector<llama_model_tensor_buft_override> ovs;
    if (cpu_buft && !patterns.empty()) {
        for (const auto & p : patterns) {
            ovs.push_back({p.c_str(), cpu_buft});
        }
        ovs.push_back({nullptr, nullptr});
    }

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    if (!ovs.empty()) {
        mparams.tensor_buft_overrides = ovs.data();
    }

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    CaptureCtx cap;
    cap.out_dir = fs::path(out_dir) / "tensors";
    cap.g3_golden = g3_golden;
    if (capture_tensors) fs::create_directories(cap.out_dir);

    auto cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = std::max<uint32_t>(n_ctx, static_cast<uint32_t>(target_tokens) + 64);
    cparams.n_ubatch = n_ubatch;
    cparams.n_seq_max = 1;
    cparams.n_threads = 4;
    cparams.n_threads_batch = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = kv_type;
    cparams.type_v = kv_type;
    cparams.offload_kqv = true;
    cparams.cb_eval = capture_tensors ? eval_cb : nullptr;
    cparams.cb_eval_user_data = &cap;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create context\n");
        llama_model_free(model);
        return 2;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> prompt;
    if (!explicit_prompt.empty()) {
        prompt.resize(explicit_prompt.size() + 16);
        int n = llama_tokenize(vocab, explicit_prompt.c_str(), static_cast<int32_t>(explicit_prompt.size()),
                               prompt.data(), static_cast<int32_t>(prompt.size()), true, true);
        if (n < 0) {
            prompt.resize(static_cast<size_t>(-n));
            n = llama_tokenize(vocab, explicit_prompt.c_str(), static_cast<int32_t>(explicit_prompt.size()),
                               prompt.data(), static_cast<int32_t>(prompt.size()), true, true);
        }
        prompt.resize(static_cast<size_t>(std::max(n, 0)));
    } else {
        prompt = tokenize_exact(vocab, target_tokens);
    }
    {
        std::ofstream pf(fs::path(out_dir) / "prompt_ids.txt");
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (i) pf << ",";
            pf << prompt[i];
        }
        pf << "\n";
    }
    std::fprintf(stderr, "llama_oracle_diff_diag: prompt_tokens=%zu n_ctx=%u n_ubatch=%u ngl=%d ncmoe=%d\n",
                 prompt.size(), n_ctx, n_ubatch, n_gpu_layers, n_cpu_moe);

    llama_batch batch = llama_batch_init(static_cast<int32_t>(prompt.size()), 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        batch.token[i] = prompt[i];
        batch.pos[i] = static_cast<llama_pos>(i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + static_cast<size_t>(last_n_logits) >= prompt.size()) ? 1 : 0;
    }
    batch.n_tokens = static_cast<int32_t>(prompt.size());

    cap.enabled = capture_tensors;
    const int rc = llama_decode(ctx, batch);
    cap.enabled = false;
    llama_batch_free(batch);
    if (rc != 0) {
        std::fprintf(stderr, "ERROR: prefill llama_decode returned %d\n", rc);
        llama_free(ctx);
        llama_model_free(model);
        return 3;
    }

    {
        std::ofstream tf(fs::path(out_dir) / "tensor_log.txt");
        for (const auto & l : cap.log_lines) tf << l << "\n";
    }

    const float * logits0 = llama_get_logits_ith(ctx, -1);
    {
        std::ofstream lf(fs::path(out_dir) / "logits_step0.bin", std::ios::binary);
        lf.write(reinterpret_cast<const char *>(logits0),
                 static_cast<std::streamsize>(static_cast<size_t>(n_vocab) * sizeof(float)));
    }

    {
        const size_t st_sz = llama_state_seq_get_size(ctx, 0);
        std::vector<uint8_t> st(st_sz);
        const size_t written = llama_state_seq_get_data(ctx, st.data(), st.size(), 0);
        std::ofstream sf(fs::path(out_dir) / "state_post_prefill.bin", std::ios::binary);
        sf.write(reinterpret_cast<const char *>(st.data()), static_cast<std::streamsize>(written));
        std::fprintf(stderr, "llama_oracle_diff_diag: state_post_prefill bytes=%zu\n", written);
    }

    std::vector<int32_t> gen_ids;
    std::ofstream glf(fs::path(out_dir) / "gen_top20.txt");
    llama_pos cur_pos = static_cast<llama_pos>(prompt.size());

    auto argmax_and_log = [&](const float * l, int step) -> llama_token {
        int best = 0;
        float best_v = l[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (l[i] > best_v) { best_v = l[i]; best = i; }
        }
        double sum_exp = 0.0;
        for (int i = 0; i < n_vocab; ++i) sum_exp += std::exp(static_cast<double>(l[i] - best_v));
        const double lse = static_cast<double>(best_v) + std::log(sum_exp);
        std::vector<int> idx(n_vocab);
        for (int i = 0; i < n_vocab; ++i) idx[i] = i;
        const int top_k = std::min(20, n_vocab);
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                          [&](int a, int b) { return l[a] > l[b]; });
        glf << "step=" << step << " top1=" << best << " logit=" << best_v << " logprob=" << (best_v - lse);
        for (int k = 0; k < std::min(10, top_k); ++k) {
            int id = idx[k];
            glf << " " << id << ":" << l[id] << ":" << (l[id] - lse);
        }
        glf << "\n";
        return static_cast<llama_token>(best);
    };

    llama_token next_tok = argmax_and_log(logits0, 0);
    gen_ids.push_back(next_tok);

    for (int s = 1; s < n_decode_steps; ++s) {
        llama_batch db = llama_batch_init(1, 0, 1);
        db.token[0] = next_tok;
        db.pos[0] = cur_pos++;
        db.n_seq_id[0] = 1;
        db.seq_id[0][0] = 0;
        db.logits[0] = 1;
        db.n_tokens = 1;
        const int drc = llama_decode(ctx, db);
        llama_batch_free(db);
        if (drc != 0) {
            std::fprintf(stderr, "ERROR: decode step %d returned %d\n", s, drc);
            break;
        }
        const float * ls = llama_get_logits_ith(ctx, -1);
        next_tok = argmax_and_log(ls, s);
        gen_ids.push_back(next_tok);
    }

    std::string gen_text;
    for (int32_t tid : gen_ids) {
        char piece[256];
        int m = llama_token_to_piece(vocab, static_cast<llama_token>(tid), piece, sizeof(piece), 0, false);
        if (m > 0) gen_text.append(piece, static_cast<size_t>(m));
    }
    {
        std::ofstream idf(fs::path(out_dir) / "gen_ids.txt");
        for (size_t i = 0; i < gen_ids.size(); ++i) {
            if (i) idf << ",";
            idf << gen_ids[i];
        }
        idf << "\n" << gen_text << "\n";
    }
    std::fprintf(stderr, "llama_oracle_diff_diag: DONE (%zu tokens)\n", gen_ids.size());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
