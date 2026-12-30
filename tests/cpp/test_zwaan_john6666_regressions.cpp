// John6666 Independent Beta.6 Review — P1 CPU & Synthetic Regression Reproducers.
// Source report:
//   https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2
//
// Zero GPU requirement. Exercises:
//   A. Adaptive op_offload cost model (pinned vs pageable H2D sensitivity, Qwen4-35B-A3B T4 params).
//   B. Synthetic MoE (qwen3moe) n_ctx=512 vs 2048 order-invariance, reset() determinism,
//      sample_greedy vs logits_data readback consistency, and ForceOff vs ForceOn CPU parity.
//   C. Public C ABI v1 zwaan_model_load() n_cpu_moe validation (-2 rejected; -1, 0, 1 accepted).

#include "zwaan_adaptive_exec.h"
#include "zwaan_backend_loader.h"
#include "zwaan_engine.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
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

int32_t manual_argmax(const float * logits, int32_t n_vocab) {
    int32_t best_id = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isnan(v) && v > best_v) {
            best_v = v;
            best_id = i;
        }
    }
    return best_id;
}

std::vector<int32_t> make_john6666_synthetic_prompt(int32_t n_tokens, int32_t n_vocab) {
    const int32_t vlim = std::max<int32_t>(128, std::min<int32_t>(n_vocab, 50000));
    std::vector<int32_t> ids(static_cast<size_t>(n_tokens));
    for (int32_t i = 0; i < n_tokens; ++i) {
        ids[static_cast<size_t>(i)] = 100 + ((97 * i + 17) % (vlim - 100));
    }
    return ids;
}

// Writes a small valid qwen3moe GGUF (n_vocab=256 so John6666's synthetic ID formula fits cleanly).
std::string write_synthetic_moe_gguf(const std::string & path) {
    gguf_context * gc = gguf_init_empty();
    const int64_t n_layers = 2, n_embd = 64, n_head = 4, n_kv = 2, hd = 16, n_vocab = 256;
    const int64_t n_exp = 8, n_used = 2, n_ff_exp = 64;

    gguf_set_val_str(gc, "general.architecture", "qwen3moe");
    gguf_set_val_str(gc, "general.name", "john6666_synth_qwen3moe");
    gguf_set_val_u32(gc, "qwen3moe.block_count", static_cast<uint32_t>(n_layers));
    gguf_set_val_u32(gc, "qwen3moe.context_length", 2048u);
    gguf_set_val_u32(gc, "qwen3moe.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(gc, "qwen3moe.feed_forward_length", static_cast<uint32_t>(n_ff_exp));
    gguf_set_val_u32(gc, "qwen3moe.attention.head_count", static_cast<uint32_t>(n_head));
    gguf_set_val_u32(gc, "qwen3moe.attention.head_count_kv", static_cast<uint32_t>(n_kv));
    gguf_set_val_u32(gc, "qwen3moe.attention.key_length", static_cast<uint32_t>(hd));
    gguf_set_val_u32(gc, "qwen3moe.attention.value_length", static_cast<uint32_t>(hd));
    gguf_set_val_f32(gc, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen3moe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen3moe.vocab_size", static_cast<uint32_t>(n_vocab));
    gguf_set_val_u32(gc, "qwen3moe.expert_count", static_cast<uint32_t>(n_exp));
    gguf_set_val_u32(gc, "qwen3moe.expert_used_count", static_cast<uint32_t>(n_used));
    gguf_set_val_u32(gc, "qwen3moe.expert_feed_forward_length", static_cast<uint32_t>(n_ff_exp));

    std::vector<std::string> toks;
    std::vector<const char *> tok_ptrs;
    std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
    std::vector<int32_t> ttypes(static_cast<size_t>(n_vocab), 1);
    toks.reserve(static_cast<size_t>(n_vocab));
    tok_ptrs.reserve(static_cast<size_t>(n_vocab));
    for (int64_t i = 0; i < n_vocab; ++i) {
        toks.push_back("t" + std::to_string(i));
        tok_ptrs.push_back(toks.back().c_str());
    }
    gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(gc, "tokenizer.ggml.pre", "default");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", tok_ptrs.data(), static_cast<size_t>(n_vocab));
    const char * merges[1] = {"t0 t1"};
    gguf_set_arr_str(gc, "tokenizer.ggml.merges", merges, 1);
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), static_cast<size_t>(n_vocab));
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), static_cast<size_t>(n_vocab));
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1u);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2u);
    gguf_set_val_bool(gc, "tokenizer.ggml.add_bos_token", false);

    ggml_init_params gp{32ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    uint64_t seed = 0xA6666B06C0DE1234ULL;
    auto next_f32 = [&](float amp) -> float {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * amp;
    };
    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne, float amp, bool ones = false) {
        ggml_tensor * t = (ne.size() == 1)
            ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
            : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            p[i] = ones ? 1.0f : next_f32(amp);
        }
        gguf_add_tensor(gc, t);
    };
    std::vector<std::vector<uint8_t>> qbufs;
    auto add_q3d = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, float amp) {
        ggml_tensor * t = ggml_new_tensor_3d(tc, GGML_TYPE_Q4_0, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        std::vector<float> src(static_cast<size_t>(ne0 * ne1 * ne2));
        for (auto & v : src) { v = next_f32(amp); }
        qbufs.emplace_back(ggml_nbytes(t));
        ggml_quantize_chunk(GGML_TYPE_Q4_0, src.data(), qbufs.back().data(), 0, ne1 * ne2, ne0, nullptr);
        std::memcpy(t->data, qbufs.back().data(), qbufs.back().size());
        gguf_add_tensor(gc, t);
    };

    add_f32("token_embd.weight", {n_embd, n_vocab}, 0.15f);
    add_f32("output_norm.weight", {n_embd}, 0.0f, true);
    add_f32("output.weight", {n_embd, n_vocab}, 0.10f);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_f32(p + "attn_norm.weight", {n_embd}, 0.0f, true);
        add_f32(p + "attn_q.weight", {n_embd, n_head * hd}, 0.08f);
        add_f32(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.08f);
        add_f32(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.08f);
        add_f32(p + "attn_output.weight", {n_head * hd, n_embd}, 0.08f);
        add_f32(p + "attn_q_norm.weight", {hd}, 0.0f, true);
        add_f32(p + "attn_k_norm.weight", {hd}, 0.0f, true);
        add_f32(p + "ffn_norm.weight", {n_embd}, 0.0f, true);
        add_f32(p + "ffn_gate_inp.weight", {n_embd, n_exp}, 0.12f);
        add_q3d(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_exp, 0.10f);
        add_q3d(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_exp, 0.10f);
        add_q3d(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_exp, 0.10f);
    }
    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

void test_suite_a_adaptive_op_offload_pinned_vs_pageable() {
    std::printf("--- Suite A: Adaptive op_offload pinned vs pageable H2D sensitivity ---\n");
    auto make_input = [](double pcie_bps, double cpu_gflops, int32_t n_tokens) {
        zwaan_policy_op_offload_input_c_t c{};
        c.n_tokens                    = n_tokens;
        c.n_moe_layers                = 40;
        c.n_experts                   = 256;
        c.n_experts_used              = 8;
        c.cpu_exp_bytes               = 24771559424ULL;
        c.max_single_exp_tensor_bytes = 250000000ULL;
        c.measured_ws_delta_bytes     = 0ULL;
        c.exp_bytes_per_param         = 0.5625;
        c.free_vram_bytes             = 8ULL << 30;
        c.vram_reserve_bytes          = 256ULL << 20;
        c.pcie_h2d_bps                = pcie_bps;
        c.ddr_bw_bps                  = 37.5e9;
        c.cpu_moe_gflops              = cpu_gflops;
        c.gpu_moe_gflops              = 5286.0;
        c.pcie_h2d_rel_iqr            = 0.03;
        c.cpu_moe_gflops_rel_iqr      = 0.03;
        c.gpu_moe_gflops_rel_iqr      = 0.03;
        c.repack_active               = 0u;
        c.currently_enabled           = 0u;
        return c;
    };
    auto to_cpp = [](const zwaan_policy_op_offload_input_c_t & c) {
        OpOffloadModelInput m{};
        m.n_tokens                    = c.n_tokens;
        m.n_moe_layers                = c.n_moe_layers;
        m.n_experts                   = c.n_experts;
        m.n_experts_used              = c.n_experts_used;
        m.cpu_exp_bytes               = c.cpu_exp_bytes;
        m.max_single_exp_tensor_bytes = c.max_single_exp_tensor_bytes;
        m.measured_ws_delta_bytes     = c.measured_ws_delta_bytes;
        m.exp_bytes_per_param         = c.exp_bytes_per_param;
        m.free_vram_bytes             = c.free_vram_bytes;
        m.vram_reserve_bytes          = c.vram_reserve_bytes;
        m.pcie_h2d_bps                = c.pcie_h2d_bps;
        m.ddr_bw_bps                  = c.ddr_bw_bps;
        m.cpu_moe_gflops              = c.cpu_moe_gflops;
        m.gpu_moe_gflops              = c.gpu_moe_gflops;
        m.pcie_h2d_rel_iqr            = c.pcie_h2d_rel_iqr;
        m.cpu_moe_gflops_rel_iqr      = c.cpu_moe_gflops_rel_iqr;
        m.gpu_moe_gflops_rel_iqr      = c.gpu_moe_gflops_rel_iqr;
        m.repack_active               = (c.repack_active != 0u);
        m.currently_enabled           = (c.currently_enabled != 0u);
        return m;
    };

    // Pinned H2D (11.9 GB/s, what zwaan_qwen2_eval.cpp currently feeds) flips across 4-thread jitter
    // (8-thread Phase D T4 measured 282.4 GF/s -> ~141 GF/s at 4 threads; cold dip to <=100 GF/s flips ON).
    const auto pin_hi = make_input(11.9e9, 145.0, 64);
    const auto pin_lo = make_input(11.9e9, 100.0, 64);
    zwaan_policy_op_offload_decision_c_t r_pin_hi{}, r_pin_lo{};
    check(zwaan_internal_estimate_op_offload(&pin_hi, &r_pin_hi) == 0, "Rust FFI eval pinned cpu=145 GF/s");
    check(zwaan_internal_estimate_op_offload(&pin_lo, &r_pin_lo) == 0, "Rust FFI eval pinned cpu=100 GF/s");

    const OpOffloadDecision c_pin_hi = estimate_op_offload(to_cpp(pin_hi));
    const OpOffloadDecision c_pin_lo = estimate_op_offload(to_cpp(pin_lo));
    check((r_pin_hi.enable_offload != 0u) == c_pin_hi.enable_offload, "C++/Rust parity pinned cpu=145 GF/s");
    check((r_pin_lo.enable_offload != 0u) == c_pin_lo.enable_offload, "C++/Rust parity pinned cpu=100 GF/s");
    std::printf(
        "  pinned(11.9 GB/s) cpu=145 GF/s -> enable=%u est_cpu=%.1fms est_gpu=%.1fms reason=%s\n",
        r_pin_hi.enable_offload, r_pin_hi.est_cpu_ms, r_pin_hi.est_gpu_offload_ms,
        r_pin_hi.reason ? r_pin_hi.reason : "");
    std::printf(
        "  pinned(11.9 GB/s) cpu=100 GF/s -> enable=%u est_cpu=%.1fms est_gpu=%.1fms reason=%s\n",
        r_pin_lo.enable_offload, r_pin_lo.est_cpu_ms, r_pin_lo.est_gpu_offload_ms,
        r_pin_lo.reason ? r_pin_lo.reason : "");
    check(r_pin_hi.enable_offload == 0u, "pinned 11.9 GB/s at cpu=145 GF/s keeps CPU offload off");
    check(r_pin_lo.enable_offload == 1u, "pinned 11.9 GB/s at cpu=100 GF/s flips op_offload ON (reproduces Block 0 vs 3)");

    // Pageable H2D (5.5 GB/s, true mmap transfer speed) remains stably OFF across 90..180 GF/s.
    bool all_pageable_off = true;
    double est_gpu_55 = 0.0;
    for (double gflops : {90.0, 115.0, 145.0, 180.0}) {
        const auto pg = make_input(5.5e9, gflops, 64);
        zwaan_policy_op_offload_decision_c_t r_pg{};
        check(zwaan_internal_estimate_op_offload(&pg, &r_pg) == 0, "Rust FFI eval pageable");
        est_gpu_55 = r_pg.est_gpu_offload_ms;
        if (r_pg.enable_offload != 0u) { all_pageable_off = false; }
    }
    std::printf("  pageable(5.5 GB/s) 90..180 GF/s -> all_off=%d est_gpu=%.1fms\n",
                all_pageable_off ? 1 : 0, est_gpu_55);
    check(all_pageable_off, "pageable 5.5 GB/s keeps op_offload OFF across 90..180 GF/s");
    check(est_gpu_55 >= 4200.0 && est_gpu_55 <= 5000.0,
          "pageable 5.5 GB/s est_gpu_offload_ms matches ~4.4-4.7s T4 prefill cost");

    // Single-token decode must always stay OFF (decode_sparse_routing).
    const auto dec = make_input(11.9e9, 90.0, 1);
    zwaan_policy_op_offload_decision_c_t r_dec{};
    check(zwaan_internal_estimate_op_offload(&dec, &r_dec) == 0, "Rust FFI eval decode n_tokens=1");
    check(r_dec.enable_offload == 0u, "n_tokens=1 disables op_offload");
    check(r_dec.reason && std::string(r_dec.reason) == "decode_sparse_routing",
          "n_tokens=1 reason is decode_sparse_routing");
}

struct TrialCapture {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> logits;
    std::vector<uint64_t> gens;
    int32_t splits_after_prefill = 0;
    int32_t splits_after_decode = 0;
    uint64_t ws_cpu_after_prefill = 0;
    uint64_t ws_cpu_after_decode = 0;
};

TrialCapture run_trial(Qwen2Runner & runner, const std::vector<int32_t> & prompt, int32_t n_gen, const std::string & label) {
    TrialCapture out{};
    const uint64_t g_before_reset = runner.logits_generation();
    check(runner.reset().ok(), label + ": reset ok");
    check(runner.logits_generation() > g_before_reset, label + ": reset increments logits_generation");

    const uint64_t g_before_pp = runner.logits_generation();
    check(runner.eval_tokens(prompt.data(), prompt.size(), 0, true).ok(), label + ": prefill ok");
    const uint64_t g_after_pp = runner.logits_generation();
    check(g_after_pp > g_before_pp, label + ": prefill increments logits_generation");
    out.gens.push_back(g_after_pp);

    const RunnerStats st_pp = runner.stats();
    out.splits_after_prefill = st_pp.last_sched_splits;
    out.ws_cpu_after_prefill = st_pp.compute_workspace_cpu;

    const int32_t nv = runner.vocab_size();
    int32_t tok = -1;
    check(runner.sample_greedy(-1, tok).ok(), label + ": sample_greedy after prefill ok");
    const float * lp0 = runner.logits_data(-1);
    check(lp0 != nullptr && nv > 0, label + ": logits_data valid after prefill");
    if (lp0) {
        check(manual_argmax(lp0, nv) == tok, label + ": prefill sample_greedy matches logits_data argmax");
        out.logits.emplace_back(lp0, lp0 + nv);
    }
    out.tokens.push_back(tok);

    int32_t pos = static_cast<int32_t>(prompt.size());
    uint64_t prev_gen = g_after_pp;
    for (int32_t step = 1; step < n_gen; ++step) {
        check(runner.eval_tokens(&tok, 1, pos++, true).ok(), label + ": decode ok");
        const uint64_t cur_gen = runner.logits_generation();
        check(cur_gen > prev_gen, label + ": decode increments logits_generation");
        prev_gen = cur_gen;
        out.gens.push_back(cur_gen);

        check(runner.sample_greedy(-1, tok).ok(), label + ": sample_greedy decode ok");
        const float * lp = runner.logits_data(-1);
        check(lp != nullptr, label + ": logits_data valid decode");
        if (lp) {
            check(manual_argmax(lp, nv) == tok, label + ": decode sample_greedy matches logits_data argmax");
            out.logits.emplace_back(lp, lp + nv);
        }
        out.tokens.push_back(tok);
    }
    const RunnerStats st_dec = runner.stats();
    out.splits_after_decode = st_dec.last_sched_splits;
    out.ws_cpu_after_decode = st_dec.compute_workspace_cpu;
    return out;
}

void compare_captures(const TrialCapture & a, const TrialCapture & b, const std::string & label) {
    check(a.tokens == b.tokens, label + ": identical greedy token sequence");
    check(a.logits.size() == b.logits.size(), label + ": matching logit step count");
    float worst = 0.0f;
    for (size_t i = 0; i < std::min(a.logits.size(), b.logits.size()); ++i) {
        worst = std::max(worst, max_abs_diff(a.logits[i].data(), b.logits[i].data(), a.logits[i].size()));
    }
    check(worst == 0.0f, label + ": bit-exact logits (max_abs_diff=" + std::to_string(worst) + ")");
}

void test_suite_b_synthetic_moe_cpu_parity(const std::string & gguf_path) {
    std::printf("--- Suite B: Synthetic MoE CPU n_ctx=512 vs 2048 order-invariance & reset determinism ---\n");
    ensure_ggml_backends_loaded();
    WeightMaterializeOptions wopt{};
    wopt.use_mmap = true;
    wopt.gpu_device = nullptr;
    wopt.n_gpu_layers = 0;
    wopt.offload_routed_experts = false;
    std::unique_ptr<NativeWeightModel> model;
    const MaterializeResult mr = NativeWeightModel::load(gguf_path, wopt, model);
    check(mr.ok && model != nullptr, "synthetic MoE model load (CPU mmap): " + mr.error);
    if (!model) { return; }

    const std::vector<int32_t> prompt = make_john6666_synthetic_prompt(64, static_cast<int32_t>(model->arch().n_vocab));
    constexpr int32_t kGen = 16;

    auto make_runner = [&](int32_t n_ctx, OpOffloadMode oo_mode) -> std::unique_ptr<Qwen2Runner> {
        Qwen2ContextConfig ccfg{};
        ccfg.n_ctx = n_ctx;
        ccfg.n_ubatch = 512;
        ccfg.n_seq_max = 1;
        ccfg.n_threads = 2;
        ccfg.n_threads_batch = 2;
        ccfg.kv_type_k = GGML_TYPE_F16;
        ccfg.kv_type_v = GGML_TYPE_F16;
        ccfg.kv_offload = false;
        ccfg.attn_dispatch = AttentionDispatch::Standard;
        ccfg.op_offload_mode = oo_mode;
        std::unique_ptr<Qwen2Runner> r;
        const ExecResult cr = Qwen2Runner::create(*model, ccfg, r);
        check(cr.ok() && r != nullptr, "create runner n_ctx=" + std::to_string(n_ctx) + ": " + cr.error);
        return r;
    };

    // Order 1: 2048 first, then 512.
    auto r1_2048 = make_runner(2048, OpOffloadMode::ForceOff);
    auto r1_512  = make_runner(512,  OpOffloadMode::ForceOff);
    if (!r1_2048 || !r1_512) { return; }

    const TrialCapture o1_2048 = run_trial(*r1_2048, prompt, kGen, "order1_ctx2048_A_fresh");
    const TrialCapture o1_512  = run_trial(*r1_512,  prompt, kGen, "order1_ctx512_A_fresh");
    compare_captures(o1_2048, o1_512, "order1 ctx2048 vs ctx512");

    // 3 resets on reused context A + fresh contexts B and C.
    for (int i = 1; i <= 3; ++i) {
        const TrialCapture reuse = run_trial(*r1_512, prompt, kGen, "order1_ctx512_A_reuse_" + std::to_string(i));
        compare_captures(o1_512, reuse, "ctx512 A fresh vs reuse " + std::to_string(i));
    }
    auto r_b = make_runner(512, OpOffloadMode::ForceOff);
    auto r_c = make_runner(512, OpOffloadMode::ForceOff);
    if (r_b && r_c) {
        compare_captures(o1_512, run_trial(*r_b, prompt, kGen, "ctx512_B_fresh"), "ctx512 A fresh vs B fresh");
        compare_captures(o1_512, run_trial(*r_c, prompt, kGen, "ctx512_C_fresh"), "ctx512 A fresh vs C fresh");
    }

    // Order 2: 512 first, then 2048.
    auto r2_512  = make_runner(512,  OpOffloadMode::ForceOff);
    auto r2_2048 = make_runner(2048, OpOffloadMode::ForceOff);
    if (r2_512 && r2_2048) {
        const TrialCapture o2_512  = run_trial(*r2_512,  prompt, kGen, "order2_ctx512");
        const TrialCapture o2_2048 = run_trial(*r2_2048, prompt, kGen, "order2_ctx2048");
        compare_captures(o1_512, o2_512, "order1 vs order2 ctx512");
        compare_captures(o1_2048, o2_2048, "order1 vs order2 ctx2048");
    }

    // Scheduler split / workspace reporting & ForceOff vs ForceOn parity on CPU.
    check(o1_512.splits_after_prefill > 0 && o1_512.splits_after_decode > 0, "CPU runner reports positive sched splits");
    check(o1_512.ws_cpu_after_prefill > 0 && o1_512.ws_cpu_after_decode > 0, "CPU runner reports positive CPU workspace");

    auto r_oo_on = make_runner(512, OpOffloadMode::ForceOn);
    if (r_oo_on) {
        const TrialCapture c_on = run_trial(*r_oo_on, prompt, kGen, "ctx512_ForceOn_cpu");
        compare_captures(o1_512, c_on, "CPU ForceOff vs ForceOn");
    }
}

void test_suite_c_c_abi_n_cpu_moe_validation(const std::string & gguf_path) {
    std::printf("--- Suite C: Public C ABI v1 n_cpu_moe validation ---\n");
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng != nullptr, "zwaan_engine_create ok");
    if (!eng) { return; }

    zwaan_model_params_t bad = zwaan_model_default_params();
    bad.n_gpu_layers = 0;
    bad.n_cpu_moe = -2;
    zwaan_model_t * m_bad = nullptr;
    const zwaan_status_t st_bad = zwaan_model_load(eng, gguf_path.c_str(), &bad, &m_bad);
    check(st_bad == ZWAAN_STATUS_INVALID_ARGUMENT && m_bad == nullptr,
          "zwaan_model_load rejects n_cpu_moe=-2 with ZWAAN_STATUS_INVALID_ARGUMENT");

    for (int32_t val : {-1, 0, 1}) {
        zwaan_model_params_t okp = zwaan_model_default_params();
        okp.n_gpu_layers = 0;
        okp.n_cpu_moe = val;
        zwaan_model_t * m = nullptr;
        const zwaan_status_t st = zwaan_model_load(eng, gguf_path.c_str(), &okp, &m);
        check(st == ZWAAN_STATUS_OK && m != nullptr,
              "zwaan_model_load accepts n_cpu_moe=" + std::to_string(val));
        zwaan_model_free(m);
    }
    zwaan_engine_free(eng);
}

} // namespace

int main() {
    const std::string gguf_path = "/tmp/zwaan_john6666_synth_moe.gguf";
    write_synthetic_moe_gguf(gguf_path);

    test_suite_a_adaptive_op_offload_pinned_vs_pageable();
    test_suite_b_synthetic_moe_cpu_parity(gguf_path);
    test_suite_c_c_abi_n_cpu_moe_validation(gguf_path);

    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);

    std::printf("test_zwaan_john6666_regressions: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
