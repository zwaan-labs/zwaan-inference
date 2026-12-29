#!/usr/bin/env python3
"""Embedded C++ probes and telemetry/parity helpers for Wave 3B-R2 (Qwen4-35B-A3B T4).

Kept separate from `colab_z10f_qwen4_t4.py` so both modules remain well below 600 lines.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Callable

REQUIRED_NGRAM_SYMBOLS: tuple[str, ...] = (
    "zwaan_spec_ngram_default_params",
    "zwaan_spec_ngram_draft",
    "zwaan_spec_ngram_generate",
)

EXPECTED_TRUNK_LAYERS = 40
EXPECTED_ACTIVE_EXPERTS_PER_TOK = 320.0

STAGE2_NGRAM_AUDIT: dict[str, Any] = {
    "status": "OPT_IN_DEFAULT_OFF_UNCONDITIONAL_EVAL",
    "api_surface": "include/zwaan_spec.h / libzwaan_native_ext (zwaan_spec_ngram_*)",
    "audit_note": (
        "ple_ngram is Qwen4's PLE embedding lookup, distinct from prompt-lookup N-gram "
        "speculative drafting; Stage 2 evaluates opt-in default-OFF prompt-lookup N-gram "
        "unconditionally with n_seq_max=1 (no 100 tok/s gate)."
    ),
    "workloads": ["code", "repetitive_text", "natural_language", "reasoning"],
    "zero_competitor_claims": True,
}

STAGE2_WORKLOADS: dict[str, str] = {
    "code": "def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n    return merge(merge_sort(xs[:mid]), merge_sort(xs[mid:]))\n",
    "repetitive_text": "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta ",
    "natural_language": "Explain how memory bandwidth and PCIe latency govern Mixture-of-Experts decode throughput on a single 16 GB GPU. ",
    "reasoning": "A box holds 3 red and 5 blue marbles. You draw two without replacement. Show step by step the probability both are red. ",
}

LLAMA_TIMING_PROBE_CPP = r"""#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

using Clk = std::chrono::steady_clock;
static double ms_between(Clk::time_point a, Clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
int main(int argc, char ** argv) {
    const char * mp = nullptr; int ngl = 99, n_ctx = 512, n_pp = 64, n_gen = 32, n_thr = 4, topk = 0;
    int op_offload_arg = -1, n_trials = 1;
    bool cpu_moe = false, do_warmup = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) mp = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pp") && i + 1 < argc) n_pp = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--gen") && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) n_thr = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--op-offload") && i + 1 < argc) op_offload_arg = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--dump-logits-topk") && i + 1 < argc) topk = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--trials") && i + 1 < argc) n_trials = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--warmup")) do_warmup = true;
        else if (!std::strcmp(argv[i], "--cpu-moe")) cpu_moe = true;
    }
    if (!mp) return 2;
    if (const char * bd = std::getenv("ZWAAN_BACKEND_DIR")) ggml_backend_load_all_from_path(bd);
    llama_backend_init();
    auto mpar = llama_model_default_params(); mpar.n_gpu_layers = ngl;
    llama_model_tensor_buft_override ovs[2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    if (cpu_moe) {
        ggml_backend_dev_t cdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_type_t cbuft = cdev ? ggml_backend_dev_buffer_type(cdev) : nullptr;
        if (cbuft) {
            ovs[0] = {"blk\\.\\d+\\.ffn_(up|down|gate|gate_up)_(ch|)exps", cbuft};
            mpar.tensor_buft_overrides = ovs;
        }
    }
    llama_model * mod = llama_model_load_from_file(mp, mpar);
    if (!mod) { std::fprintf(stderr, "llama load failed\n"); return 1; }
    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(mod));
    const int32_t vlim = std::max(128, std::min(nv, 50000));
    std::vector<int32_t> prompt((size_t)n_pp);
    for (int i = 0; i < n_pp; ++i) prompt[(size_t)i] = 100 + ((i * 97 + 17) % (vlim - 100));
    auto cpar = llama_context_default_params();
    cpar.n_ctx = (uint32_t)n_ctx; cpar.n_batch = (uint32_t)std::min(n_ctx, 512);
    cpar.n_ubatch = (uint32_t)std::min(n_ctx, 512); cpar.n_threads = n_thr;
    cpar.n_threads_batch = std::max(n_thr, 8); cpar.offload_kqv = (ngl > 0);
    cpar.type_k = GGML_TYPE_F16; cpar.type_v = GGML_TYPE_F16;
    if (op_offload_arg >= 0) cpar.op_offload = (op_offload_arg != 0);
    llama_context * ctx = llama_init_from_model(mod, cpar);
    if (!ctx) { std::fprintf(stderr, "llama ctx failed\n"); llama_model_free(mod); return 1; }
    auto get_topk = [&](const float * l) {
        std::vector<std::pair<float, int32_t>> v;
        if (topk > 0) {
            v.reserve((size_t)nv);
            for (int32_t i = 0; i < nv; ++i) if (std::isfinite(l[i])) v.emplace_back(l[i], i);
            const size_t k = std::min((size_t)topk, v.size());
            std::partial_sort(v.begin(), v.begin() + (std::ptrdiff_t)k, v.end(),
                              [](const auto & a, const auto & b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            v.resize(k);
        }
        return v;
    };
    struct PassRes {
        bool ok = false;
        double ttft_ms = 0.0, pp_tps = 0.0, dec_tps = 0.0;
        std::vector<int32_t> gen;
        std::vector<std::vector<std::pair<float, int32_t>>> topks;
    };
    auto argmax = [&](const float * l) -> int32_t {
        int32_t b = 0; float bv = -INFINITY;
        for (int32_t i = 0; i < nv; ++i) if (std::isfinite(l[i]) && l[i] > bv) { bv = l[i]; b = i; }
        return b;
    };
    auto run_pass = [&](const char * pass_lbl, bool capture_topk) -> PassRes {
        PassRes pr;
        llama_memory_clear(llama_get_memory(ctx), true);
        auto t0 = Clk::now();
        if (llama_decode(ctx, llama_batch_get_one(prompt.data(), n_pp)) != 0) return pr;
        auto t_pp = Clk::now();
        const float * l0 = llama_get_logits_ith(ctx, n_pp - 1);
        if (capture_topk && topk > 0) pr.topks.push_back(get_topk(l0));
        int32_t tok = argmax(l0);
        pr.gen.push_back(tok);
        auto td0 = Clk::now();
        for (int g = 1; g < n_gen; ++g) {
            if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) break;
            const float * lg = llama_get_logits_ith(ctx, 0);
            if (capture_topk && topk > 0) pr.topks.push_back(get_topk(lg));
            tok = argmax(lg); pr.gen.push_back(tok);
            if ((g % 16) == 0 || g + 1 == n_gen) {
                std::fprintf(stderr, "[llama_probe] pass=%s step=%d/%d\n", pass_lbl, g + 1, n_gen);
                std::fflush(stderr);
            }
        }
        auto td1 = Clk::now();
        pr.ttft_ms = ms_between(t0, t_pp);
        double dec_ms = ms_between(td0, td1);
        pr.pp_tps = (n_pp * 1000.0) / (pr.ttft_ms > 1e-6 ? pr.ttft_ms : 1e-6);
        pr.dec_tps = pr.gen.size() > 1 ? ((pr.gen.size() - 1) * 1000.0) / (dec_ms > 1e-6 ? dec_ms : 1e-6) : 0.0;
        pr.ok = true;
        std::fprintf(stderr, "[llama_probe] pass=%s done gen=%zu dec_tps=%.3f\n", pass_lbl, pr.gen.size(), pr.dec_tps);
        std::fflush(stderr);
        return pr;
    };
    PassRes cold_r;
    if (do_warmup) {
        cold_r = run_pass("cold_warmup", false);
        if (!cold_r.ok) { llama_free(ctx); llama_model_free(mod); llama_backend_free(); return 1; }
    }
    PassRes last_r;
    std::vector<double> trial_dec_tps, trial_pp_tps;
    std::vector<std::vector<int32_t>> trial_gens;
    double sum_ttft = 0.0, sum_pp = 0.0, sum_dec = 0.0;
    for (int t = 0; t < n_trials; ++t) {
        char plbl[32];
        std::snprintf(plbl, sizeof(plbl), "%s_%d", do_warmup ? "warm" : "cold", t);
        PassRes r = run_pass(plbl, t + 1 == n_trials);
        if (!r.ok) { llama_free(ctx); llama_model_free(mod); llama_backend_free(); return 1; }
        sum_ttft += r.ttft_ms; sum_pp += r.pp_tps; sum_dec += r.dec_tps;
        trial_dec_tps.push_back(r.dec_tps);
        trial_pp_tps.push_back(r.pp_tps);
        trial_gens.push_back(r.gen);
        last_r = std::move(r);
    }
    double ttft_ms = sum_ttft / (double)n_trials;
    double pp_tps = sum_pp / (double)n_trials;
    double dec_tps = sum_dec / (double)n_trials;
    std::printf("{\"status\":\"OK\",\"ctx\":%d,\"pp\":%d,\"gen\":%zu,\"op_offload\":%d,\"measurement_mode\":\"%s\",\"warmup\":%d,\"trials\":%d,\"ttft_ms\":%.3f,\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f,\"trial_decode_tok_s\":[",
                n_ctx, n_pp, last_r.gen.size(), cpar.op_offload ? 1 : 0, do_warmup ? "warm" : "cold", do_warmup ? 1 : 0, n_trials, ttft_ms, pp_tps, dec_tps);
    for (size_t i = 0; i < trial_dec_tps.size(); ++i) std::printf("%s%.3f", i ? "," : "", trial_dec_tps[i]);
    std::printf("],\"trial_prefill_tok_s\":[");
    for (size_t i = 0; i < trial_pp_tps.size(); ++i) std::printf("%s%.3f", i ? "," : "", trial_pp_tps[i]);
    std::printf("],\"trial_gen_tokens\":[");
    for (size_t t = 0; t < trial_gens.size(); ++t) {
        std::printf("%s[", t ? "," : "");
        for (size_t i = 0; i < trial_gens[t].size(); ++i) std::printf("%s%d", i ? "," : "", trial_gens[t][i]);
        std::printf("]");
    }
    std::printf("]");
    if (do_warmup) {
        const bool cwe = (cold_r.gen == last_r.gen);
        std::printf(",\"cold_ttft_ms\":%.3f,\"cold_prefill_tok_s\":%.3f,\"cold_decode_tok_s\":%.3f,\"cold_vs_warm_exact\":%s,\"cold_gen_tokens\":[",
                    cold_r.ttft_ms, cold_r.pp_tps, cold_r.dec_tps, cwe ? "true" : "false");
        for (size_t i = 0; i < cold_r.gen.size(); ++i) std::printf("%s%d", i ? "," : "", cold_r.gen[i]);
        std::printf("]");
    }
    std::printf(",\"prompt_ids\":[");
    for (size_t i = 0; i < prompt.size(); ++i) std::printf("%s%d", i ? "," : "", prompt[i]);
    std::printf("],\"gen_tokens\":[");
    for (size_t i = 0; i < last_r.gen.size(); ++i) std::printf("%s%d", i ? "," : "", last_r.gen[i]);
    std::printf("],\"logits_topk\":[");
    for (size_t s = 0; s < last_r.topks.size(); ++s) {
        std::printf("%s[", s ? "," : "");
        for (size_t j = 0; j < last_r.topks[s].size(); ++j)
            std::printf("%s[%d,%.6f]", j ? "," : "", last_r.topks[s][j].second, last_r.topks[s][j].first);
        std::printf("]");
    }
    std::printf("]}\n");
    llama_free(ctx); llama_model_free(mod); llama_backend_free();
    return 0;
}
"""

Q4_NGRAM_PROBE_CPP = r"""#include "zwaan_engine.h"
#include "zwaan_spec.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

static void print_json_escaped(const char * s) {
    if (!s) { std::printf("\"\""); return; }
    std::putchar('"');
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(s); *p; ++p) {
        if (*p == '"' || *p == '\\') { std::putchar('\\'); std::putchar(*p); }
        else if (*p == '\n') std::fputs("\\n", stdout);
        else if (*p == '\r') std::fputs("\\r", stdout);
        else if (*p == '\t') std::fputs("\\t", stdout);
        else if (*p < 0x20) std::printf("\\u%04x", *p);
        else std::putchar(*p);
    }
    std::putchar('"');
}

static std::string fnv1a_tokens_hex(const zwaan_token_t * toks, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = static_cast<uint32_t>(toks[i]);
        for (int b = 0; b < 4; ++b) { h ^= (v >> (b * 8)) & 0xFFu; h *= 1099511628211ULL; }
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

static void print_arm(const char * label, zwaan_status_t rc, const std::vector<zwaan_token_t> & toks,
                      size_t n_gen, const zwaan_spec_ngram_stats_t & st, const char * err_msg) {
    const std::string hx = (rc == ZWAAN_STATUS_OK && n_gen > 0) ? fnv1a_tokens_hex(toks.data(), n_gen) : "";
    std::printf("\"%s\":{\"rc\":%d,\"err\":", label, static_cast<int>(rc));
    print_json_escaped(err_msg ? err_msg : "");
    std::printf(",\"n_generated\":%zu,\"tokens_fnv1a\":\"%s\",\"tokens\":[", n_gen, hx.c_str());
    for (size_t i = 0; i < n_gen; ++i) std::printf("%s%d", i ? "," : "", toks[i]);
    std::printf("],\"draft_proposals\":%llu,\"draft_accepted\":%llu,\"acceptance_rate\":%.6f,"
                "\"verify_steps\":%llu,\"rollback_calls\":%llu,\"verify_us\":%llu,\"verify_overhead_ms\":%.3f,"
                "\"total_us\":%llu,\"total_ms\":%.3f,\"output_tokens\":%llu,\"effective_tok_s\":%.3f}",
                static_cast<unsigned long long>(st.draft_proposals),
                static_cast<unsigned long long>(st.draft_accepted), st.acceptance_rate,
                static_cast<unsigned long long>(st.verify_steps),
                static_cast<unsigned long long>(st.rollback_calls),
                static_cast<unsigned long long>(st.verify_us), st.verify_us / 1000.0,
                static_cast<unsigned long long>(st.total_us), st.total_us / 1000.0,
                static_cast<unsigned long long>(st.output_tokens), st.effective_tok_s);
}

int main(int argc, char ** argv) {
    const char * mp = nullptr; int ngl = 99, n_ctx = 512, n_thr = 4, max_new = 32;
    bool cpu_moe = false;
    std::vector<std::pair<std::string, std::string>> wls;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) mp = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) n_thr = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--cpu-moe")) cpu_moe = true;
        else if (!std::strcmp(argv[i], "--wl") && i + 2 < argc) { std::string n = argv[++i]; std::string t = argv[++i]; wls.emplace_back(n, t); }
    }
    if (!mp || wls.empty() || max_new <= 0) return 2;
    zwaan_spec_ngram_params_t p_def = zwaan_spec_ngram_default_params();
    const zwaan_token_t probe_h[4] = {1, 2, 1, 2}; zwaan_token_t probe_d[4] = {0}; size_t probe_dl = 99;
    const zwaan_status_t dis_rc = zwaan_spec_ngram_draft(probe_h, 4, &p_def, probe_d, 4, &probe_dl);
    if (!(!p_def.enabled && dis_rc == ZWAAN_STATUS_OK && probe_dl == 0 &&
          sizeof(zwaan_spec_ngram_params_t) == 32 && sizeof(zwaan_spec_ngram_stats_t) == 80)) {
        std::printf("{\"status\":\"ABI_CHECK_FAIL\",\"default_enabled\":%s,\"dis_rc\":%d,\"dis_len\":%zu,\"psz\":%zu,\"ssz\":%zu,\"err\":",
                    p_def.enabled ? "true" : "false", static_cast<int>(dis_rc), probe_dl,
                    sizeof(zwaan_spec_ngram_params_t), sizeof(zwaan_spec_ngram_stats_t));
        print_json_escaped(zwaan_spec_last_error_message()); std::printf("}\n"); return 1;
    }
    zwaan_engine_params_t ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || !eng) {
        std::printf("{\"status\":\"ENGINE_FAIL\",\"err\":"); print_json_escaped(zwaan_last_error_message()); std::printf("}\n"); return 1;
    }
    zwaan_model_params_t mpar = zwaan_model_default_params();
    mpar.n_gpu_layers = ngl; mpar.n_cpu_moe = cpu_moe ? 99 : -1; mpar.load_mode = ZWAAN_LOAD_MODE_MMAP;
    zwaan_model_t * mod = nullptr;
    if (zwaan_model_load(eng, mp, &mpar, &mod) != ZWAAN_STATUS_OK || !mod) {
        std::printf("{\"status\":\"LOAD_FAIL\",\"err\":"); print_json_escaped(zwaan_last_error_message()); std::printf("}\n");
        zwaan_engine_free(eng); return 1;
    }
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(n_ctx); cp.n_batch = static_cast<uint32_t>(std::min(n_ctx, 256));
    cp.n_ubatch = cp.n_batch; cp.n_seq_max = 1; cp.n_threads = n_thr;
    cp.n_threads_batch = std::max(n_thr, 8); cp.kv_offload = (ngl > 0); cp.flash_attn = true;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(mod, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx) {
        std::printf("{\"status\":\"CTX_FAIL\",\"err\":"); print_json_escaped(zwaan_last_error_message()); std::printf("}\n");
        zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }
    bool all_ok = true;
    for (const auto & wl : wls) {
        zwaan_token_t pbuf[256] = {0}; size_t n_prompt = 0;
        const zwaan_status_t tst = zwaan_tokenize(mod, wl.second.data(), wl.second.size(), true, false, pbuf, 256, &n_prompt);
        if (tst != ZWAAN_STATUS_OK || n_prompt == 0) {
            std::printf("{\"workload\":\"%s\",\"status\":\"TOKENIZE_FAIL\",\"rc\":%d,\"err\":", wl.first.c_str(), static_cast<int>(tst));
            print_json_escaped(zwaan_last_error_message()); std::printf("}\n"); all_ok = false; continue;
        }
        std::vector<zwaan_token_t> out_off(static_cast<size_t>(max_new)), out_on(static_cast<size_t>(max_new));
        size_t n_off = 0, n_on = 0; zwaan_spec_ngram_stats_t s_off{}, s_on{};
        zwaan_context_reset(ctx);
        zwaan_spec_ngram_params_t p_off = zwaan_spec_ngram_default_params();
        const zwaan_status_t rc_off = zwaan_spec_ngram_generate(ctx, 0, pbuf, n_prompt, static_cast<size_t>(max_new),
                                                                nullptr, 0, &p_off, out_off.data(), out_off.size(), &n_off, &s_off);
        const std::string err_off = zwaan_spec_last_error_message() ? zwaan_spec_last_error_message() : "";
        zwaan_context_reset(ctx);
        zwaan_spec_ngram_params_t p_on = zwaan_spec_ngram_default_params();
        p_on.enabled = true; p_on.n_gram_min = 2; p_on.n_gram_max = 4; p_on.max_draft_tokens = 4;
        const zwaan_status_t rc_on = zwaan_spec_ngram_generate(ctx, 0, pbuf, n_prompt, static_cast<size_t>(max_new),
                                                               nullptr, 0, &p_on, out_on.data(), out_on.size(), &n_on, &s_on);
        const std::string err_on = zwaan_spec_last_error_message() ? zwaan_spec_last_error_message() : "";
        const bool ok_off = (rc_off == ZWAAN_STATUS_OK && n_off > 0 && s_off.draft_proposals == 0);
        const bool ok_on = (rc_on == ZWAAN_STATUS_OK && n_on > 0);
        const bool exact = ok_off && ok_on && n_off == n_on &&
                           std::equal(out_off.begin(), out_off.begin() + static_cast<std::ptrdiff_t>(n_off), out_on.begin());
        if (!ok_off || !ok_on || !exact) all_ok = false;
        const double delta_tps = s_on.effective_tok_s - s_off.effective_tok_s;
        const double delta_pct = s_off.effective_tok_s > 1e-6 ? (delta_tps * 100.0 / s_off.effective_tok_s) : 0.0;
        std::printf("{\"workload\":\"%s\",\"status\":\"%s\",\"n_prompt\":%zu,\"max_new\":%d,\"n_seq_max\":1,\"greedy_token_exact\":%s,"
                    "\"delta_effective_tok_s\":%.3f,\"delta_effective_pct\":%.2f,",
                    wl.first.c_str(), (ok_off && ok_on && exact) ? "OK" : "FAIL", n_prompt, max_new,
                    exact ? "true" : "false", delta_tps, delta_pct);
        print_arm("native", rc_off, out_off, n_off, s_off, err_off.c_str());
        std::printf(",");
        print_arm("speculative", rc_on, out_on, n_on, s_on, err_on.c_str());
        std::printf("}\n");
    }
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    return all_ok ? 0 : 1;
}
"""


def prompt_sha256(ids: list[int] | None) -> str | None:
    if not isinstance(ids, list) or not ids:
        return None
    return hashlib.sha256(",".join(str(x) for x in ids).encode("ascii")).hexdigest()


def parse_prompt_ids(stdout: str) -> list[int] | None:
    for ln in (stdout or "").splitlines():
        if ln.startswith("prompt_ids=[") and ln.endswith("]"):
            body = ln[len("prompt_ids=["):-1].strip()
            return [int(x) for x in body.split(",") if x.strip()] if body else []
    return None


def compare_greedy_tokens(zw_toks: list[int] | None, ll_toks: list[int] | None) -> dict[str, Any]:
    if not isinstance(zw_toks, list) or not isinstance(ll_toks, list) or not zw_toks or not ll_toks:
        return {
            "greedy_exact_vs_llama": None,
            "prefix_exact_vs_llama": None,
            "full_sequence_exact_vs_llama": None,
            "zwaan_gen_len": len(zw_toks) if isinstance(zw_toks, list) else None,
            "llama_gen_len": len(ll_toks) if isinstance(ll_toks, list) else None,
            "compared_prefix_len": None,
            "matched_prefix_len": None,
            "first_mismatch_idx": None,
        }
    cmp_len = min(len(zw_toks), len(ll_toks))
    mp_len = next((i for i, (a, b) in enumerate(zip(zw_toks, ll_toks)) if a != b), cmp_len)
    prefix_exact = (mp_len == cmp_len)
    exact = zw_toks == ll_toks
    return {
        "greedy_exact_vs_llama": exact,
        "prefix_exact_vs_llama": prefix_exact,
        "full_sequence_exact_vs_llama": exact,
        "zwaan_gen_len": len(zw_toks),
        "llama_gen_len": len(ll_toks),
        "compared_prefix_len": cmp_len,
        "matched_prefix_len": mp_len,
        "first_mismatch_idx": None if exact else mp_len,
        "zwaan_warm_tokens_head_8": zw_toks[:8],
        "llama_tokens_head_8": ll_toks[:8],
    }


def check_trunk_layers(trial: dict[str, Any]) -> dict[str, Any]:
    n_layers = int(trial.get("n_layers") or 0)
    offloaded = int(trial.get("offloaded_layers") or 0)
    n_used = int(trial.get("n_experts_used") or 0)
    active_exp = float(n_layers * n_used)
    reasons: list[str] = []
    if n_layers != EXPECTED_TRUNK_LAYERS:
        reasons.append(f"n_layers={n_layers} != {EXPECTED_TRUNK_LAYERS}")
    if offloaded != EXPECTED_TRUNK_LAYERS:
        reasons.append(f"offloaded_layers={offloaded} != {EXPECTED_TRUNK_LAYERS}")
    if abs(active_exp - EXPECTED_ACTIVE_EXPERTS_PER_TOK) > 1e-6:
        reasons.append(f"active_cpu_experts_per_token={active_exp} != {EXPECTED_ACTIVE_EXPERTS_PER_TOK}")
    return {
        "n_layers": n_layers, "offloaded_layers": offloaded, "n_experts_used": n_used,
        "expected_trunk_layers": EXPECTED_TRUNK_LAYERS,
        "expected_active_cpu_experts_per_token": EXPECTED_ACTIVE_EXPERTS_PER_TOK,
        "active_cpu_experts_no_cache": active_exp, "passed": not reasons, "reasons": reasons,
    }


def summarize_expert_load(trial: dict[str, Any]) -> dict[str, Any]:
    """Separate host-resident expert bytes from active CPU load and capture heterogeneous EC fields."""
    total_host_bytes = int(float(trial.get("cpu_mmap_mib") or 0.0) * 1024.0 * 1024.0)
    n_layers = max(1, int(trial.get("n_layers") or 1))
    n_exp = max(1, int(trial.get("n_experts") or 1))
    n_used = max(0, int(trial.get("n_experts_used") or 0))
    hit_rate = float(trial.get("ec_hit_rate") or 0.0)
    miss_frac = max(0.0, min(1.0, 1.0 - hit_rate))
    active_cpu_exp_per_tok = round(n_layers * n_used * miss_frac, 3)
    total_exp_slots = n_layers * n_exp
    active_cpu_bytes_per_tok = int(total_host_bytes * (active_cpu_exp_per_tok / total_exp_slots)) if total_exp_slots > 0 else 0
    ec_keys = (
        "trial_phase",
        "ec_active", "ec_mode", "ec_reason", "ec_detail_reason", "ec_cap", "ec_res", "ec_arena_mib",
        "ec_groups", "ec_active_groups", "ec_cached_layers", "ec_fallback_cpu_layers",
        "ec_already_gpu_layers", "ec_dense_layers", "ec_unused_vram_mib", "ec_hit_rate",
        "ec_fill_ratio", "ec_byte_weighted_hit_rate", "ec_promo_amortization",
        "ec_hits", "ec_misses", "ec_hit_bytes", "ec_miss_bytes", "ec_allk", "ec_partial", "ec_zero",
        "ec_effective_promos_per_tok", "ec_promo_budget", "ec_promo_budget_mode",
        "ec_promo_bytes", "ec_promo_dma_ms", "ec_evict_wait_ms", "ec_promo_wait_evict_ms",
        "ec_null_sync_fallbacks", "ec_event_count_allocated", "ec_init_events_ms",
        "ec_free_vram_post_init_mib", "ec_vram_pressure_shrinks", "ec_owner_violations",
        "ec_group_stats", "ec_layer_hit_rates",
    )
    sd_keys = (
        "sd_total_ms", "sd_embd_ms", "sd_router_ms", "sd_d2h_ms", "sd_part_ms",
        "sd_gpu_launch_ms", "sd_gpu_serial_ms", "sd_cpu_miss_ms", "sd_join_ms",
        "sd_lm_head_ms", "sd_ov_eff_num_ms", "sd_ov_eff_den_ms", "sd_syncs",
        "hs_total_ms", "hs_ple_prefetch_ms", "hs_ple_wait_stall_ms",
        "hs_moe_hit_launches", "hs_moe_miss_launches", "hs_syncs",
    )
    out: dict[str, Any] = {
        "total_host_expert_bytes": total_host_bytes,
        "total_host_expert_basis": "cpu_mmap_mib_host_resident_weights",
        "active_cpu_experts_per_token": active_cpu_exp_per_tok,
        "active_cpu_expert_bytes_per_token": active_cpu_bytes_per_tok,
        "active_cpu_bytes_basis": "estimated_from_host_total_and_hit_rate",
    }
    for k in ec_keys:
        out[k] = trial.get(k)
    out["ec_hit_rate"] = hit_rate
    out["critical_path_ms"] = {k: trial.get(k) for k in sd_keys}
    return out


def _topk_at_step(raw_topk: Any, step: int | None) -> Any:
    if not isinstance(raw_topk, list) or not raw_topk:
        return None
    target = 0 if step is None else max(0, step)
    if isinstance(raw_topk[0], dict):
        for entry in raw_topk:
            if isinstance(entry, dict) and entry.get("step") == target:
                return entry
    return raw_topk[min(target, len(raw_topk) - 1)]


def run_parity_ablation(
    binary: Path, pbin: Path, zenv: dict[str, str], lenv: dict[str, str], model_p: Path, *,
    ctx_len: int, pp_len: int, ec_slots: int, threads: int,
    run_z5: Callable[..., dict[str, Any]], gen: int = 16,
) -> dict[str, Any]:
    """Compact single-shot diagnostic ablation separating EC off/on, repack, attn, paging, op_offload."""
    llama_arms: dict[str, dict[str, Any]] = {}
    for oo in (0, 1):
        lp = subprocess.run(
            [str(pbin), "--model", str(model_p), "--ngl", "99", "--cpu-moe", "--op-offload", str(oo),
             "--ctx", str(ctx_len), "--pp", str(pp_len), "--gen", str(gen), "--threads", str(threads),
             "--dump-logits-topk", "5"],
            env=lenv, text=True, errors="replace", capture_output=True, timeout=600, check=False,
        )
        lines = [ln for ln in (lp.stdout or "").splitlines() if ln.strip().startswith("{")]
        llama_arms[f"llama_op_offload_{oo}"] = json.loads(lines[-1]) if (lp.returncode == 0 and lines) else {"status": "FAIL", "rc": lp.returncode, "stderr_tail": (lp.stderr or "")[-240:]}

    configs = (
        ("ec_off_repack_native_fa_paged", "off", 0, "native", "fa", True),
        ("ec_on_repack_native_fa_paged", "lfu", ec_slots, "native", "fa", True),
        ("ec_on_repack_0_fa_paged", "lfu", ec_slots, "0", "fa", True),
        ("ec_on_repack_native_std_paged", "lfu", ec_slots, "native", "std", True),
        ("ec_on_repack_native_fa_contig", "lfu", ec_slots, "native", "fa", False),
    )
    zw_arms: list[dict[str, Any]] = []
    for lbl, ec_mode, slots, repack, attn, paged in configs:
        rec = run_z5(binary, zenv, model_p, f"abl_{ctx_len}_{lbl}", ctx_len, pp_len, gen,
                     ngl=99, ec_mode=ec_mode, ec_slots=slots, cold=False, threads=threads, trials=1,
                     repack=repack, attn=attn, paged_kv=paged, print_ids=True, dump_logits_topk=5)
        ztoks = rec.get("gen_tokens")
        tr = rec["trials"][-1] if rec.get("trials") else {}
        z_sha = rec.get("prompt_ids_sha256")
        cmp_map: dict[str, Any] = {}
        for lk, lv in llama_arms.items():
            c = compare_greedy_tokens(ztoks, lv.get("gen_tokens"))
            l_sha = prompt_sha256(lv.get("prompt_ids"))
            mm = c.get("first_mismatch_idx")
            cmp_map[lk] = {
                **c, "prompts_match": (z_sha == l_sha) if (z_sha and l_sha) else None,
                "zwaan_topk_at_mm": _topk_at_step(tr.get("logits_topk"), mm),
                "llama_topk_at_mm": _topk_at_step(lv.get("logits_topk"), mm),
            }
        zw_arms.append({
            "arm": lbl, "ec_mode": ec_mode, "ec_slots": slots, "repack": repack, "attn": attn, "paged_kv": paged,
            "status": rec.get("status"), "prompt_ids_sha256": z_sha,
            "decode_tok_s": tr.get("decode_tok_s"), "prefill_tok_s": tr.get("prefill_tok_s"),
            "ec_active": tr.get("ec_active"), "ec_cap": tr.get("ec_cap"), "ec_hit_rate": tr.get("ec_hit_rate"),
            "gen_tokens_head_8": (ztoks or [])[:8] if ztoks else None, "vs_llama": cmp_map,
        })
    return {
        "ctx": ctx_len, "pp": pp_len, "gen": gen,
        "llama_arms": {k: {fk: fv for fk, fv in v.items() if fk not in ("prompt_ids", "logits_topk")} | {"prompt_ids_sha256": prompt_sha256(v.get("prompt_ids"))} for k, v in llama_arms.items()},
        "zwaan_arms": zw_arms,
    }


def query_nvidia_smi_mem() -> dict[str, int] | None:
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free,memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True, errors="replace", capture_output=True, timeout=10, check=False,
    )
    if p.returncode != 0 or not (p.stdout or "").strip():
        return None
    parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 3:
        return None
    return {"free_mib": int(parts[0]), "used_mib": int(parts[1]), "total_mib": int(parts[2])}


def run_ec_diag_probes(binary: Path, zenv: dict[str, str], model_p: Path, *, threads: int,
                       run_z5: Callable[..., dict[str, Any]],
                       probes: tuple[tuple[str, str, int], ...] = (("off", "off", 0), ("0", "lfu", 0), ("1024", "lfu", 1024), ("2048", "lfu", 2048), ("4096", "lfu", 4096)),
                       on_step: Callable[[list[dict[str, Any]]], None] | None = None) -> list[dict[str, Any]]:
    """Controlled single-trial EC VRAM probes with nvidia-smi sampling and full telemetry."""
    import threading

    rows: list[dict[str, Any]] = []
    for lbl, ec_mode, slots in probes:
        vram_before = query_nvidia_smi_mem()
        samples: list[dict[str, int]] = []
        stop_ev = threading.Event()

        def _sampler() -> None:
            while not stop_ev.wait(2.0):
                s = query_nvidia_smi_mem()
                if s is not None:
                    samples.append(s)

        th = threading.Thread(target=_sampler, daemon=True)
        th.start()
        try:
            rec = run_z5(binary, zenv, model_p, f"ecdiag_{lbl}", 512, 64, 32,
                         ngl=99, ec_mode=ec_mode, ec_slots=slots, cold=False, threads=threads, trials=1, print_ids=False)
        finally:
            stop_ev.set()
            th.join(timeout=5.0)
        vram_after = query_nvidia_smi_mem()
        tr = rec["trials"][-1] if rec.get("trials") else {}
        phase_timers = {k: v for k, v in tr.items() if k.startswith("phase_")}
        min_free = min((s["free_mib"] for s in samples), default=None)
        max_used = max((s["used_mib"] for s in samples), default=None)
        rows.append({
            "label": lbl, "ec_mode": ec_mode, "requested_slots": slots, "status": rec.get("status"),
            "exit_code": rec.get("exit_code"), "decode_tok_s": tr.get("decode_tok_s"),
            "prefill_tok_s": tr.get("prefill_tok_s"), "ttft_ms": tr.get("ttft_ms"),
            "itl_p50_ms": tr.get("itl_p50_ms"), "itl_p95_ms": tr.get("itl_p95_ms"), "itl_p99_ms": tr.get("itl_p99_ms"),
            "rss_mib": tr.get("rss_mib"), "vram_delta_mib": tr.get("vram_delta_mib"), "swap_delta_mib": tr.get("swap_delta_mib"),
            "load_ms": tr.get("load_ms"), "phase_timers": phase_timers,
            "expert_load": summarize_expert_load(tr) if tr else None,
            "nvidia_smi": {"before": vram_before, "during_samples": len(samples), "during_min_free_mib": min_free,
                           "during_max_used_mib": max_used, "after": vram_after},
        })
        if on_step is not None:
            on_step(rows)
    return rows
