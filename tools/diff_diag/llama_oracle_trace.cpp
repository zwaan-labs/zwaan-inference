// Separate libllama reference oracle tracer for G3 M4 (128-token free-running + multi-turn KV reuse).
// Strictly a test/oracle tool — NEVER linked into ARGUS native libraries or native binaries.

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<int32_t> parse_csv_i32(const std::string & csv) {
    std::vector<int32_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) { out.push_back(std::stoi(item)); }
    }
    return out;
}

static ggml_type parse_kv_type(const std::string & s) {
    if (s == "q8_0") { return GGML_TYPE_Q8_0; }
    if (s == "q4_0") { return GGML_TYPE_Q4_0; }
    if (s == "f32")  { return GGML_TYPE_F32; }
    return GGML_TYPE_F16;
}

static int32_t argmax(const float * logits, int32_t n) {
    int32_t best = 0;
    float bv = -1e30f;
    for (int32_t i = 0; i < n; ++i) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 9) {
        std::cerr << "Usage: llama_oracle_trace <model> <prompt_csv> <turn2_csv> <n_steps> <ngl> <use_fa> <kv_type> <out_dir>\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const auto prompt_ids        = parse_csv_i32(argv[2]);
    const auto turn2_ids         = parse_csv_i32(argv[3]);
    const int  n_steps           = std::atoi(argv[4]);
    const int  ngl               = std::atoi(argv[5]);
    const bool use_fa            = std::atoi(argv[6]) != 0;
    const ggml_type kv_t         = parse_kv_type(argv[7]);
    const std::string out_dir    = argv[8];

    fs::create_directories(out_dir);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::cerr << "FAIL ref model load\n"; return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 2048;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.type_k          = kv_t;
    cp.type_v          = kv_t;
    cp.offload_kqv     = (ngl > 0);
    cp.flash_attn_type = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); std::cerr << "FAIL ref ctx\n"; return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    auto eval_seq = [&](const std::vector<int32_t> & toks, int32_t pos0) -> bool {
        llama_batch b = llama_batch_init(static_cast<int32_t>(toks.size()), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            b.token[i]     = toks[i];
            b.pos[i]       = pos0 + static_cast<int32_t>(i);
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = (i + 1 == toks.size()) ? 1 : 0;
        }
        b.n_tokens = static_cast<int32_t>(toks.size());
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        return rc == 0;
    };

    auto save_logits = [&](const std::string & fn, const float * p) {
        std::ofstream f(out_dir + "/" + fn, std::ios::binary);
        f.write(reinterpret_cast<const char *>(p), static_cast<std::streamsize>(n_vocab * sizeof(float)));
    };

    if (!eval_seq(prompt_ids, 0)) { std::cerr << "FAIL ref prefill\n"; return 1; }
    const float * l0 = llama_get_logits_ith(ctx, -1);
    save_logits("free_logits_step0.bin", l0);

    std::vector<int32_t> free_ids;
    std::vector<float>   free_top1_logits;
    int32_t pos = static_cast<int32_t>(prompt_ids.size());
    for (int step = 0; step < n_steps; ++step) {
        const float * lp = llama_get_logits_ith(ctx, -1);
        const int32_t tok = argmax(lp, n_vocab);
        free_ids.push_back(tok);
        free_top1_logits.push_back(lp[tok]);
        if (step == 31) { save_logits("free_logits_step31.bin", lp); }
        if (step == n_steps - 1) { save_logits("free_logits_last.bin", lp); }
        if (step + 1 < n_steps) {
            if (!eval_seq({tok}, pos)) { std::cerr << "FAIL ref decode\n"; return 1; }
            ++pos;
        }
    }

    // Multi-turn context reuse matching native trace exactly!
    std::vector<int32_t> turn2_gen;
    if (!turn2_ids.empty()) {
        const int32_t turn1_keep = static_cast<int32_t>(prompt_ids.size()) + std::min<int32_t>(15, std::max<int32_t>(0, n_steps - 1));
        llama_memory_seq_rm(llama_get_memory(ctx), 0, turn1_keep, -1);
        if (!eval_seq(turn2_ids, turn1_keep)) { std::cerr << "FAIL ref turn2 prefill\n"; return 1; }
        save_logits("turn2_logits_step0.bin", llama_get_logits_ith(ctx, -1));
        int32_t t2_pos = turn1_keep + static_cast<int32_t>(turn2_ids.size());
        for (int s = 0; s < 32; ++s) {
            const float * lp = llama_get_logits_ith(ctx, -1);
            const int32_t tok = argmax(lp, n_vocab);
            turn2_gen.push_back(tok);
            if (s + 1 < 32) {
                if (!eval_seq({tok}, t2_pos)) { std::cerr << "FAIL ref turn2 decode\n"; return 1; }
                ++t2_pos;
            }
        }
    }

    std::ofstream jf(out_dir + "/trace.json");
    jf << std::setprecision(8);
    jf << "{\n  \"free_ids\": [";
    for (size_t i = 0; i < free_ids.size(); ++i) { jf << (i ? "," : "") << free_ids[i]; }
    jf << "],\n  \"free_top1_logits\": [";
    for (size_t i = 0; i < free_top1_logits.size(); ++i) { jf << (i ? "," : "") << free_top1_logits[i]; }
    jf << "],\n  \"turn2_ids\": [";
    for (size_t i = 0; i < turn2_gen.size(); ++i) { jf << (i ? "," : "") << turn2_gen[i]; }
    jf << "]\n}\n";

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::cout << "REF_TRACE ok: free=" << free_ids.size() << " turn2=" << turn2_gen.size()
              << " -> " << out_dir << "\n";
    return 0;
}
