// Zwaan Z4.1 Real-Model Differential Verifier & Performance Probe.
//
// Compares Zwaan's zero-libllama native runtime against pinned llama.cpp (1579b02)
// on any real GGUF model (qwen2, llama, qwen3, gemma2, gemma3, olmo2, MoE variants).
// Note: Only this standalone test binary links libllama as an independent reference oracle.
// libzwaan_native_{core,runtime,engine}.so itself has zero libllama dependency.

#include "zwaan_arch_desc.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace zwaan::native;

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct TopK {
    int32_t id = -1;
    float   val = -std::numeric_limits<float>::infinity();
};

std::vector<TopK> top5(const float * lg, int32_t n) {
    std::vector<TopK> t(5);
    for (int32_t i = 0; i < n; ++i) {
        const float v = lg[i];
        if (!std::isfinite(v)) { continue; }
        if (v > t.back().val) {
            t.back() = {i, v};
            for (int k = 4; k > 0 && t[k].val > t[k - 1].val; --k) {
                std::swap(t[k], t[k - 1]);
            }
        }
    }
    return t;
}

struct DiffStats {
    float   max_abs  = 0.0f;
    double  rms      = 0.0;
    double  rel_l2   = 0.0;
    int32_t top1_nat = -1;
    int32_t top1_ref = -1;
    float   margin_nat = 0.0f;
    float   margin_ref = 0.0f;
};

DiffStats compare_logits(const float * nat, const float * ref, int32_t n) {
    DiffStats d{};
    double sum_sq = 0.0, ref_sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const float a = nat[i], b = ref[i];
        const float df = std::fabs(a - b);
        if (df > d.max_abs) { d.max_abs = df; }
        sum_sq += static_cast<double>(df) * df;
        ref_sq += static_cast<double>(b) * b;
    }
    d.rms = std::sqrt(sum_sq / std::max(1, n));
    d.rel_l2 = (ref_sq > 0.0) ? std::sqrt(sum_sq / ref_sq) : 0.0;
    const auto tn = top5(nat, n);
    const auto tr = top5(ref, n);
    d.top1_nat = tn[0].id;
    d.top1_ref = tr[0].id;
    d.margin_nat = tn[0].val - tn[1].val;
    d.margin_ref = tr[0].val - tr[1].val;
    return d;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf> [--gpu] [--fa] [--no-repack] [--n-gen N] [--n-ctx N] [--trace-nodes] [--paged-diag]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    bool use_gpu = false;
    bool use_fa  = false;
    bool no_repack = false;
    bool trace_nodes = false;
    bool paged_diag = false;
    int32_t n_gen = 16;
    int32_t n_ctx = 512;
    int32_t n_gpu_layers = -1; // -1 = auto (99 if --gpu else 0)
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) { use_gpu = true; }
        else if (std::strcmp(argv[i], "--fa") == 0) { use_fa = true; }
        else if (std::strcmp(argv[i], "--no-repack") == 0) { no_repack = true; }
        else if (std::strcmp(argv[i], "--trace-nodes") == 0) { trace_nodes = true; }
        else if (std::strcmp(argv[i], "--paged-diag") == 0) { paged_diag = true; }
        else if (std::strcmp(argv[i], "--n-gen") == 0 && i + 1 < argc) { n_gen = std::atoi(argv[++i]); }
        else if (std::strcmp(argv[i], "--n-ctx") == 0 && i + 1 < argc) { n_ctx = std::atoi(argv[++i]); }
        else if (std::strcmp(argv[i], "--ngl") == 0 && i + 1 < argc) { n_gpu_layers = std::atoi(argv[++i]); }
    }
    const int32_t eff_ngl = use_gpu ? (n_gpu_layers >= 0 ? n_gpu_layers : 99) : 0;

    llama_backend_init();
    ensure_ggml_backends_loaded();

    // 1. Load pinned llama.cpp reference, tokenize, run prefill + greedy decode, then FREE before loading Zwaan
    //    so GPU VRAM admission and peak VRAM measurements are uncontended on 4 GB cards.
    const std::string prompt_text = "The capital of France is";
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = eff_ngl;
    mp.use_extra_bufts = !no_repack;
    llama_model * lm = llama_model_load_from_file(model_path.c_str(), mp);
    if (!lm) {
        std::fprintf(stderr, "REF: failed to load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(lm);
    std::vector<int32_t> prompt(256);
    int32_t n_tok = llama_tokenize(vocab, prompt_text.c_str(), static_cast<int32_t>(prompt_text.size()),
                                   prompt.data(), static_cast<int32_t>(prompt.size()), true, false);
    if (n_tok <= 0) {
        std::fprintf(stderr, "REF: tokenize failed\n");
        llama_model_free(lm);
        return 1;
    }
    prompt.resize(static_cast<size_t>(n_tok));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = use_gpu;
    cp.op_offload  = use_gpu;
    llama_context * lc = llama_init_from_model(lm, cp);
    if (!lc) {
        std::fprintf(stderr, "REF: init_from_model failed\n");
        llama_model_free(lm);
        return 1;
    }

    const int32_t ref_n_vocab = llama_vocab_n_tokens(vocab);
    llama_batch batch = llama_batch_init(128, 0, 1);
    for (int32_t i = 0; i < n_tok; ++i) {
        batch.token[i] = prompt[static_cast<size_t>(i)];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n_tok - 1) ? 1 : 0;
    }
    batch.n_tokens = n_tok;
    if (llama_decode(lc, batch) != 0) {
        std::fprintf(stderr, "REF: prefill failed\n");
        return 1;
    }
    std::vector<float> ref_pp_lg(static_cast<size_t>(ref_n_vocab));
    std::memcpy(ref_pp_lg.data(), llama_get_logits_ith(lc, -1), static_cast<size_t>(ref_n_vocab) * sizeof(float));

    std::vector<int32_t> ref_gen;
    int32_t ref_tok = top5(ref_pp_lg.data(), ref_n_vocab)[0].id;
    int32_t pos = n_tok;
    for (int32_t step = 0; step < n_gen; ++step) {
        ref_gen.push_back(ref_tok);
        if (step + 1 >= n_gen) { break; }
        batch.token[0] = ref_tok;
        batch.pos[0] = pos;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        batch.n_tokens = 1;
        if (llama_decode(lc, batch) != 0) { std::fprintf(stderr, "REF: decode failed\n"); return 1; }
        const float * rlg = llama_get_logits_ith(lc, -1);
        ref_tok = top5(rlg, ref_n_vocab)[0].id;
        pos++;
    }
    llama_batch_free(batch);
    llama_free(lc);
    llama_model_free(lm);
    llama_backend_free();

    // 2. Load Zwaan native runtime (uncontended VRAM/RAM)
    ggml_backend_dev_t gpu_dev = use_gpu ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    size_t vram_free_before = 0, vram_total = 0;
    if (gpu_dev) { ggml_backend_dev_memory(gpu_dev, &vram_free_before, &vram_total); }

    const auto t_load0 = std::chrono::steady_clock::now();
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = gpu_dev ? eff_ngl : 0;
    wopt.gpu_device   = gpu_dev;
    std::unique_ptr<NativeWeightModel> nm;
    auto mr = NativeWeightModel::load(model_path, wopt, nm);
    if (!mr) {
        std::fprintf(stderr, "NATIVE: load failed: %s\n", mr.error.c_str());
        return 1;
    }
    Qwen2ContextConfig rcfg{};
    rcfg.n_ctx = n_ctx;
    rcfg.n_ubatch = 128;
    rcfg.n_seq_max = 2;
    rcfg.n_threads = 4;
    rcfg.n_threads_batch = 4;
    rcfg.kv_offload = (gpu_dev != nullptr);
    rcfg.attn_dispatch = use_fa ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;
    std::unique_ptr<Qwen2Runner> runner;
    auto cr = Qwen2Runner::create(*nm, rcfg, runner);
    if (!cr) {
        std::fprintf(stderr, "NATIVE: runner create failed: %s\n", cr.error.c_str());
        return 1;
    }
    const double load_ms = ms_since(t_load0);
    size_t vram_free_after = 0;
    if (gpu_dev) { ggml_backend_dev_memory(gpu_dev, &vram_free_after, &vram_total); }
    const int32_t n_vocab = runner->vocab_size();

    // 3. Prefill comparison
    const auto t_pp0 = std::chrono::steady_clock::now();
    auto er = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
    const double ttft_ms = ms_since(t_pp0);
    if (!er) {
        std::fprintf(stderr, "NATIVE: prefill failed: %s\n", er.error.c_str());
        return 1;
    }
    std::vector<float> nat_pp_lg(static_cast<size_t>(n_vocab));
    std::memcpy(nat_pp_lg.data(), runner->logits_data(-1), static_cast<size_t>(n_vocab) * sizeof(float));
    const DiffStats pp_diff = compare_logits(nat_pp_lg.data(), ref_pp_lg.data(), std::min(n_vocab, ref_n_vocab));

    // 4. Greedy autoregressive decode comparison + speed
    std::vector<int32_t> nat_gen;
    int32_t first_div = -1;
    pos = n_tok;
    int32_t cur_tok = pp_diff.top1_nat;
    if (!ref_gen.empty() && cur_tok != ref_gen[0]) { first_div = 0; }

    double nat_dec_ms = 0.0;
    for (int32_t step = 0; step < n_gen; ++step) {
        nat_gen.push_back(cur_tok);
        if (step + 1 >= n_gen) { break; }

        const auto td0 = std::chrono::steady_clock::now();
        auto dr = runner->eval_tokens(&cur_tok, 1, pos, true);
        int32_t next_nat = -1;
        if (dr) { runner->sample_greedy(-1, next_nat); }
        nat_dec_ms += ms_since(td0);
        if (!dr) { std::fprintf(stderr, "NATIVE: decode failed at step %d: %s\n", step, dr.error.c_str()); return 1; }

        if (first_div < 0 && static_cast<size_t>(step + 1) < ref_gen.size() && next_nat != ref_gen[static_cast<size_t>(step + 1)]) {
            first_div = step + 1;
        }
        cur_tok = next_nat;
        pos++;
    }

    // 5. Paged KV parity check on identical prefill (+ optional matched-capacity diagnostic)
    rcfg.paged_kv = true;
    rcfg.paged_block_size = 16;
    std::unique_ptr<Qwen2Runner> prunner;
    float p_vs_c_max = -1.0f;
    int32_t p_top1 = -1;
    if (Qwen2Runner::create(*nm, rcfg, prunner) &&
        prunner->eval_tokens(prompt.data(), prompt.size(), 0, true)) {
        const float * plg = prunner->logits_data(-1);
        p_vs_c_max = compare_logits(plg, nat_pp_lg.data(), n_vocab).max_abs;
        p_top1 = top5(plg, n_vocab)[0].id;
    }
    if (paged_diag) {
        std::fprintf(stderr, "[PAGED_DIAG] contig_kv_padded=%d paged_tier_cap=%d n_ctx=%d fa=%d max_abs=%.6e\n",
                     runner->kv_cache().kv_size_padded(),
                     prunner ? prunner->paged_kv_cache().tier_slot_capacity(prunner->paged_kv_cache().default_exec_tier()) : -1,
                     n_ctx, runner->stats().using_flash_attn ? 1 : 0, p_vs_c_max);
        // Compare against paged with block_size=256 so active_kv_pad matches contig's kKvPadQuantum=256.
        Qwen2ContextConfig pcfg2 = rcfg;
        pcfg2.paged_kv = true;
        pcfg2.paged_block_size = 256;
        pcfg2.paged_gpu_blocks = static_cast<uint32_t>(runner->kv_cache().kv_size_padded() / 256);
        pcfg2.paged_host_blocks = 0;
        std::unique_ptr<Qwen2Runner> pr2;
        if (Qwen2Runner::create(*nm, pcfg2, pr2) && pr2->eval_tokens(prompt.data(), prompt.size(), 0, true)) {
            const auto d2 = compare_logits(pr2->logits_data(-1), nat_pp_lg.data(), n_vocab);
            std::fprintf(stderr, "[PAGED_DIAG] matched_bs256_nkv256 (cap=%d) max_abs=%.6e top1=%d/%d\n",
                         pr2->paged_kv_cache().tier_slot_capacity(pr2->paged_kv_cache().default_exec_tier()),
                         d2.max_abs, d2.top1_nat, d2.top1_ref);
        }
    }
    (void)trace_nodes;

    const auto rstats = runner->stats();
    const double prefill_tps = (ttft_ms > 0.0) ? (1000.0 * n_tok / ttft_ms) : 0.0;
    const double decode_tps  = (nat_dec_ms > 0.0 && n_gen > 1) ? (1000.0 * (n_gen - 1) / nat_dec_ms) : 0.0;
    const uint64_t vram_used_mib = (vram_free_before > vram_free_after) ? ((vram_free_before - vram_free_after) >> 20) : 0;

    std::printf("{\n");
    std::printf("  \"model\": \"%s\",\n", model_path.c_str());
    std::printf("  \"arch\": \"%s\",\n", nm->arch().arch_name.c_str());
    std::printf("  \"arch_kind\": \"%s\",\n", arch_kind_name(nm->arch().kind));
    std::printf("  \"backend\": \"%s\",\n", gpu_dev ? "cuda" : "cpu");
    std::printf("  \"flash_attn\": %s,\n", rstats.using_flash_attn ? "true" : "false");
    std::printf("  \"n_prompt_tokens\": %d,\n", n_tok);
    std::printf("  \"n_gen\": %d,\n", n_gen);
    std::printf("  \"n_ctx\": %d,\n", n_ctx);
    std::printf("  \"load_ms\": %.2f,\n", load_ms);
    std::printf("  \"ttft_ms\": %.2f,\n", ttft_ms);
    std::printf("  \"prefill_tok_s\": %.2f,\n", prefill_tps);
    std::printf("  \"decode_tok_s\": %.2f,\n", decode_tps);
    std::printf("  \"vram_delta_mib\": %llu,\n", static_cast<unsigned long long>(vram_used_mib));
    std::printf("  \"kv_cache_bytes\": %llu,\n", static_cast<unsigned long long>(rstats.kv_cache_bytes));
    std::printf("  \"workspace_gpu_bytes\": %llu,\n", static_cast<unsigned long long>(rstats.compute_workspace_gpu));
    std::printf("  \"workspace_cpu_bytes\": %llu,\n", static_cast<unsigned long long>(rstats.compute_workspace_cpu));
    std::printf("  \"prefill_max_abs\": %.6e,\n", pp_diff.max_abs);
    std::printf("  \"prefill_rms\": %.6e,\n", pp_diff.rms);
    std::printf("  \"prefill_rel_l2\": %.6e,\n", pp_diff.rel_l2);
    std::printf("  \"top1_nat\": %d,\n", pp_diff.top1_nat);
    std::printf("  \"top1_ref\": %d,\n", pp_diff.top1_ref);
    std::printf("  \"margin_nat\": %.6f,\n", pp_diff.margin_nat);
    std::printf("  \"margin_ref\": %.6f,\n", pp_diff.margin_ref);
    std::printf("  \"first_div_step\": %d,\n", first_div);
    std::printf("  \"paged_vs_contig_max_abs\": %.6e,\n", p_vs_c_max);
    std::printf("  \"paged_top1\": %d,\n", p_top1);
    std::printf("  \"paged_supported\": %s,\n", nm->arch().has_hetero_kv ? "false" : "true");
    std::printf("  \"ngl\": %d,\n", eff_ngl);
    std::printf("  \"nat_tokens\": [");
    for (size_t i = 0; i < nat_gen.size(); ++i) { std::printf("%s%d", i ? "," : "", nat_gen[i]); }
    std::printf("],\n  \"ref_tokens\": [");
    for (size_t i = 0; i < ref_gen.size(); ++i) { std::printf("%s%d", i ? "," : "", ref_gen[i]); }
    std::printf("]\n}\n");
    std::fflush(stdout);

    const bool paged_ok = nm->arch().has_hetero_kv ? (p_top1 == -1) : (p_top1 == pp_diff.top1_nat);
    return (pp_diff.top1_nat == pp_diff.top1_ref && paged_ok) ? 0 : 1;
}
