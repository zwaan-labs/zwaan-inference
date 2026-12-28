#!/usr/bin/env python3
"""Phase 2 Colab SM75 verifier (v2): matrix FIRST (Track 1A + cache warmup), then grouped ablation.

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`,
`zero_competitor_claims: true`). `100 tok/s` is a research target only.
Skips ModernBERT cosine and ec_slots A/B/A (immutable PASS in closure-phase-d-spec/).
Streams per-row JSONL with phase_mark timings and per-group stderr files + TimeoutExpired isolation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from colab_z10f_phase_d_bench import PHASE_D_WORKLOADS  # noqa: E402
from colab_z10f_phase_d_spec import DFLASH_COMPANION_PIN, _curl_download, _link_ext_bin  # noqa: E402
from colab_z10f_qwen4_t4 import COLAB_HIGH_RAM_FLAG, QWEN4_SHARDS, _download_shards, check_preflight_capacity  # noqa: E402
from colab_z10f_real_models import _sha256_file, _write_atomic  # noqa: E402

RESULT_FILENAME = "phase_d_spec_v2_result.json"
ROWS_FILENAME = "phase_d_spec_v2_rows.jsonl"
LOG_FILENAME = "phase_d_spec_v2.log"

# Grouped by env vars (repack, oo, d2d, ngl) to reuse zwaan_model_load across fa/tb flips.
ABLATION_GROUPS: tuple[dict[str, Any], ...] = (
    {"grp": "gpu_native_auto_d2d1", "ngl": 99, "repack": "native", "oo": "auto", "d2d": "1",
     "subs": ("gpu_base:1:8:1,2,3,4,5,6:1:1", "gpu_fa0:0:8:1,4,5:0:0", "gpu_tb4:1:4:1,4,5:0:0")},
    {"grp": "gpu_native_oo0_d2d1", "ngl": 99, "repack": "native", "oo": "0", "d2d": "1", "subs": ("gpu_oo0:1:8:1,4,5:0:0",)},
    {"grp": "gpu_native_auto_d2d0", "ngl": 99, "repack": "native", "oo": "auto", "d2d": "0", "subs": ("gpu_d2d0:1:8:1,4,5:0:0",)},
    {"grp": "gpu_repack0", "ngl": 99, "repack": "0", "oo": "auto", "d2d": "1", "subs": ("gpu_repack0:1:8:1,4,5:0:0",)},
    {"grp": "gpu_all_safe", "ngl": 99, "repack": "0", "oo": "0", "d2d": "0", "subs": ("gpu_all_safe:1:4:1,4,5:0:0",)},
    {"grp": "cpu_oracle_native", "ngl": 0, "repack": "native", "oo": "0", "d2d": "1", "subs": ("cpu_repack_native:0:8:1,4,5:0:0",)},
    {"grp": "cpu_oracle_repack0", "ngl": 0, "repack": "0", "oo": "0", "d2d": "1", "subs": ("cpu_repack_0:0:8:1,4,5:0:0",)},
)

SPEC_V2_CPP = r"""#include "zwaan_engine.h"
#include "zwaan_spec.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static FILE * g_jf = nullptr;
static auto g_t0 = std::chrono::steady_clock::now();
static long long elapsed_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - g_t0).count(); }
static void emit(const std::string & ln) {
    std::fputs(ln.c_str(), stdout); std::fputc('\n', stdout); std::fflush(stdout);
    if (g_jf) { std::fputs(ln.c_str(), g_jf); std::fputc('\n', g_jf); std::fflush(g_jf); }
}
static std::string jesc(const char * s) {
    if (!s) return "\"\"";
    std::string o("\"");
    for (const unsigned char * p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"' || *p == '\\') { o.push_back('\\'); o.push_back((char)*p); }
        else if (*p == '\n') o += "\\n"; else if (*p == '\r') o += "\\r"; else if (*p == '\t') o += "\\t";
        else if (*p < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", *p); o += b; }
        else o.push_back((char)*p);
    }
    o.push_back('"'); return o;
}
static void pmark(const char * grp, const char * stage, const std::string & extra = "") {
    emit("{\"type\":\"phase_mark\",\"grp\":" + jesc(grp) + ",\"stage\":" + jesc(stage) +
         ",\"t_ms\":" + std::to_string(elapsed_ms()) + (extra.empty() ? "" : ("," + extra)) + "}");
}
static long proc_kib(const char * key) {
    std::ifstream f("/proc/self/status"); std::string ln; size_t kl = std::strlen(key);
    while (std::getline(f, ln)) if (ln.compare(0, kl, key) == 0) {
        const char * p = ln.c_str() + kl; while (*p == ' ' || *p == '\t') ++p; return std::strtol(p, nullptr, 10);
    }
    return -1;
}
static std::string fnv1a(const zwaan_token_t * t, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { uint32_t v = (uint32_t)t[i]; for (int b = 0; b < 4; ++b) { h ^= (v >> (b * 8)) & 0xFFu; h *= 1099511628211ULL; } }
    char buf[17]; std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h); return buf;
}
static std::vector<std::pair<int32_t, float>> topk(const float * d, int32_t nv, int k) {
    std::vector<std::pair<int32_t, float>> v; if (!d || nv <= 0) return v; v.reserve((size_t)nv);
    for (int32_t i = 0; i < nv; ++i) if (std::isfinite(d[i])) v.emplace_back(i, d[i]);
    size_t kk = std::min((size_t)k, v.size());
    std::partial_sort(v.begin(), v.begin() + (std::ptrdiff_t)kk, v.end(),
                      [](const auto & a, const auto & b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    v.resize(kk); return v;
}
static std::string fmt_tk(const std::vector<std::pair<int32_t, float>> & v) {
    std::string s("["); char b[48];
    for (size_t i = 0; i < v.size(); ++i) { std::snprintf(b, sizeof(b), "%s[%d,%.6f]", i ? "," : "", v[i].first, v[i].second); s += b; }
    return s + "]";
}
static double max_abs_vec(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return -1.0;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) if (std::isfinite(a[i]) && std::isfinite(b[i])) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}
static std::vector<float> read_bin(const char * p) {
    std::vector<float> v; if (!p || !p[0]) return v; std::ifstream f(p, std::ios::binary); if (!f) return v;
    f.seekg(0, std::ios::end); auto sz = f.tellg(); if (sz <= 0 || (sz % 4) != 0) return v;
    v.resize((size_t)(sz / 4)); f.seekg(0, std::ios::beg); f.read((char *)v.data(), sz); return v;
}
static void write_bin(const char * p, const std::vector<float> & v) {
    if (!p || !p[0] || v.empty()) return;
    std::ofstream f(p, std::ios::binary);
    if (f) f.write((const char *)v.data(), (std::streamsize)(v.size() * 4));
}
static std::vector<std::string> split_ch(const std::string & s, char ch) {
    std::vector<std::string> out; std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, ch)) out.push_back(tok);
    return out;
}
static bool load_model_bundle(const char * grp, const char * mp, int ngl, zwaan_engine_t ** eng, zwaan_model_t ** mod) {
    pmark(grp, "model_load_start");
    auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    if (zwaan_engine_create(&ep, eng) != ZWAAN_STATUS_OK || !*eng) { emit("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return false; }
    auto mpar = zwaan_model_default_params(); mpar.n_gpu_layers = ngl; mpar.n_cpu_moe = (ngl > 0) ? 99 : -1; mpar.load_mode = ZWAAN_LOAD_MODE_MMAP;
    if (zwaan_model_load(*eng, mp, &mpar, mod) != ZWAAN_STATUS_OK || !*mod) { emit("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return false; }
    pmark(grp, "model_load_done"); return true;
}
static zwaan_context_t * make_ctx(const char * grp, zwaan_model_t * mod, int ngl, int n_ctx, int n_thr, int n_tb, bool fa) {
    auto cp = zwaan_context_default_params(); cp.n_ctx = (uint32_t)n_ctx; cp.n_batch = (uint32_t)std::min(n_ctx, 256); cp.n_ubatch = cp.n_batch;
    cp.n_seq_max = 1; cp.n_threads = n_thr; cp.n_threads_batch = n_tb; cp.kv_offload = (ngl > 0); cp.flash_attn = fa;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(mod, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx) { emit("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return nullptr; }
    pmark(grp, "ctx_done", "\"fa\":" + std::to_string(fa ? 1 : 0) + ",\"tb\":" + std::to_string(n_tb)); return ctx;
}
static int run_ablation_group(const char * mp, const char * grp, const char * text, int ngl, int n_thr,
                              const std::vector<std::string> & subs, const char * save_l1, const char * ref_l1) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model_bundle(grp, mp, ngl, &eng, &mod)) return 1;
    zwaan_token_t pbuf[256] = {0}; size_t np = 0;
    if (zwaan_tokenize(mod, text, std::strlen(text), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) return 1;
    const char * env_rp = std::getenv("ZWAAN_CPU_REPACK"); const char * env_oo = std::getenv("ZWAAN_SCHED_OP_OFFLOAD");
    const char * env_d2d = std::getenv("ZWAAN_RECR_D2D_BACKUP");
    std::vector<float> ext_ref = read_bin(ref_l1);
    for (const auto & spec : subs) {
        auto parts = split_ch(spec, ':'); if (parts.size() < 6) continue;
        const std::string & arm = parts[0]; bool fa = (std::atoi(parts[1].c_str()) != 0); int n_tb = std::atoi(parts[2].c_str());
        auto lens_s = split_ch(parts[3], ','); bool do_save = (parts[4] == "1"); bool do_nsnap = (parts[5] == "1");
        zwaan_context_t * ctx = make_ctx(arm.c_str(), mod, ngl, 512, n_thr, n_tb, fa);
        if (!ctx) { zwaan_model_free(mod); zwaan_engine_free(eng); return 1; }
        zwaan_context_reset(ctx);
        auto st0 = zwaan_eval_prefill(ctx, 0, pbuf, np, 0, true);
        zwaan_logits_view_t lv0{}; if (st0 == ZWAAN_STATUS_OK) st0 = zwaan_context_get_logits_view(ctx, -1, &lv0);
        auto t0 = topk(lv0.data, lv0.vocab_size, 5); zwaan_token_t tok0 = t0.empty() ? 0 : t0[0].first;
        std::vector<zwaan_token_t> hist(pbuf, pbuf + np); hist.push_back(tok0);
        auto npp = zwaan_spec_ngram_default_params(); npp.enabled = true; npp.max_draft_tokens = 4;
        zwaan_token_t dt[4] = {15, 15, 15, 15}; size_t dl = 0;
        zwaan_spec_ngram_draft(hist.data(), hist.size(), &npp, dt, 4, &dl);
        pmark(arm.c_str(), "prefill0_done", "\"tok0\":" + std::to_string(tok0) + ",\"dl\":" + std::to_string(dl));
        zwaan_token_t bt[6] = {tok0, dl > 0 ? dt[0] : 15, dl > 1 ? dt[1] : 15, dl > 2 ? dt[2] : 15, dl > 3 ? dt[3] : 15, 15};
        std::vector<float> arm_l1;
        for (const auto & ls : lens_s) {
            int L = std::atoi(ls.c_str()); if (L < 1 || L > 6) continue;
            zwaan_context_reset(ctx);
            auto st = zwaan_eval_prefill(ctx, 0, pbuf, np, 0, true);
            if (st == ZWAAN_STATUS_OK) {
                if (L == 1) st = zwaan_eval_decode(ctx, 0, tok0, (zwaan_pos_t)np, true);
                else {
                    zwaan_pos_t bp[6]; zwaan_seq_id_t bs[6] = {0, 0, 0, 0, 0, 0}; uint8_t bm[6] = {1, 1, 1, 1, 1, 1};
                    for (int i = 0; i < L; ++i) bp[i] = (zwaan_pos_t)(np + i);
                    zwaan_batch_view_t bv{sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, bt, bp, bs, bm, (size_t)L};
                    st = zwaan_eval_batch(ctx, &bv);
                }
            }
            zwaan_logits_view_t lv{}; if (st == ZWAAN_STATUS_OK) st = zwaan_context_get_logits_view(ctx, 0, &lv);
            std::vector<float> cur;
            if (st == ZWAAN_STATUS_OK && lv.data && lv.vocab_size > 0) cur.assign(lv.data, lv.data + lv.vocab_size);
            if (L == 1 && !cur.empty()) { arm_l1 = cur; if (do_save && save_l1 && save_l1[0]) { write_bin(save_l1, cur); ext_ref = cur; } }
            auto tk = topk(cur.data(), (int32_t)cur.size(), 5);
            zwaan_exec_stats_t es{}; es.struct_size = sizeof(es); es.abi_version = ZWAAN_ENGINE_ABI_VERSION;
            zwaan_context_get_exec_stats(ctx, &es);
            double l13 = (cur.size() > 13) ? cur[13] : NAN, l15 = (cur.size() > 15) ? cur[15] : NAN;
            char b[640];
            std::snprintf(b, sizeof(b),
                "{\"type\":\"ablation\",\"arm\":%s,\"ngl\":%d,\"fa\":%d,\"using_fa\":%s,\"tb\":%d,\"repack\":%s,\"oo\":%s,\"d2d\":%s,"
                "\"L\":%d,\"np\":%zu,\"tok0\":%d,\"draft_len\":%zu,\"draft\":[%d,%d,%d,%d],\"rc\":%d,\"top1\":%d,"
                "\"logit_13\":%.6f,\"logit_15\":%.6f,\"max_abs_vs_arm_L1\":%.6f,\"max_abs_vs_ref_L1\":%.6f,"
                "\"sched_splits\":%d,\"compute_us\":%llu,\"top5\":",
                jesc(arm.c_str()).c_str(), ngl, fa ? 1 : 0, es.using_flash_attn ? "true" : "false", n_tb,
                jesc(env_rp ? env_rp : "").c_str(), jesc(env_oo ? env_oo : "auto").c_str(), jesc(env_d2d ? env_d2d : "1").c_str(),
                L, np, tok0, dl, dt[0], dt[1], dt[2], dt[3], (int)st, tk.empty() ? -1 : tk[0].first,
                l13, l15, max_abs_vec(cur, arm_l1), max_abs_vec(cur, ext_ref), es.last_sched_splits, (unsigned long long)es.last_compute_us);
            emit(std::string(b) + fmt_tk(tk) + "}");
        }
        if (do_nsnap) {
            zwaan_context_reset(ctx); zwaan_token_t out[4] = {0}; size_t ng = 0; zwaan_spec_ngram_stats_t stn{};
            auto rc = zwaan_spec_ngram_generate(ctx, 0, pbuf, np, 2, nullptr, 0, &npp, out, 4, &ng, &stn);
            std::string s = "{\"type\":\"ngram_snap\",\"arm\":" + jesc(arm.c_str()) + ",\"rc\":" + std::to_string((int)rc) +
                ",\"ng\":" + std::to_string(ng) + ",\"tokens\":[";
            for (size_t i = 0; i < ng; ++i) s += (i ? "," : "") + std::to_string(out[i]);
            emit(s + "],\"proposals\":" + std::to_string((unsigned long long)stn.draft_proposals) +
                 ",\"rollbacks\":" + std::to_string((unsigned long long)stn.rollback_calls) + "}");
        }
        zwaan_context_free(ctx);
    }
    zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
}
static void emit_caps(zwaan_context_t * ctx, const char * lbl, const char * dp) {
    zwaan_spec_method_caps_t caps[8] = {}; size_t nc = 0;
    const auto st = zwaan_spec_probe_capabilities(ctx, dp, 0, 0, caps, 8, &nc);
    std::string s = "{\"type\":\"caps\",\"probe\":" + jesc(lbl) + ",\"rc\":" + std::to_string((int)st) +
        ",\"count\":" + std::to_string(nc) + ",\"err\":" + jesc(zwaan_spec_last_error_message()) + ",\"caps\":[";
    for (size_t i = 0; i < nc; ++i) {
        const auto & c = caps[i]; if (i) s.push_back(',');
        s += "{\"method\":" + std::to_string(c.method) + ",\"name\":" + jesc(c.name) +
             ",\"admitted\":" + (c.admitted ? "true" : "false") + ",\"has_pairwise_selector\":" + (c.has_pairwise_selector ? "true" : "false") +
             ",\"reject_reason\":" + jesc(c.reject_reason) + "}";
    }
    emit(s + "]}");
}
static void run_first_div_trace(zwaan_model_t * mod, zwaan_context_t * ctx, const std::string & wl_name,
                                const std::string & text, const std::vector<zwaan_token_t> & ref) {
    zwaan_token_t pbuf[256] = {0}; size_t np = 0;
    if (zwaan_tokenize(mod, text.data(), text.size(), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0 || ref.empty()) return;
    for (int k : {1, 4}) {
        std::vector<zwaan_token_t> hist(pbuf, pbuf + np); hist.push_back(ref[0]);
        auto npp = zwaan_spec_ngram_default_params(); npp.enabled = true; npp.max_draft_tokens = k;
        bool found = false;
        for (size_t pos = 1; pos < ref.size(); ++pos) {
            zwaan_token_t dt[4] = {15, 15, 15, 15}; size_t dl = 0;
            zwaan_spec_ngram_draft(hist.data(), hist.size(), &npp, dt, (size_t)k, &dl);
            zwaan_token_t bt[5] = {hist.back(), dt[0], dt[1], dt[2], dt[3]};
            zwaan_pos_t bp[5]; zwaan_seq_id_t bs[5] = {0, 0, 0, 0, 0}; uint8_t bm[5] = {1, 1, 1, 1, 1};
            size_t blen = 1 + dl; for (size_t i = 0; i < blen; ++i) bp[i] = (zwaan_pos_t)(hist.size() - 1 + i);
            zwaan_context_reset(ctx);
            auto st = zwaan_eval_prefill(ctx, 0, hist.data(), hist.size() - 1, 0, true);
            zwaan_batch_view_t bv{sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, bt, bp, bs, bm, blen};
            if (st == ZWAAN_STATUS_OK) st = zwaan_eval_batch(ctx, &bv);
            zwaan_logits_view_t lv{}; if (st == ZWAAN_STATUS_OK) st = zwaan_context_get_logits_view(ctx, 0, &lv);
            auto tk = topk(lv.data, lv.vocab_size, 3); int32_t got = tk.empty() ? -1 : tk[0].first;
            if (got != ref[pos]) {
                float lr = (lv.data && ref[pos] >= 0 && ref[pos] < lv.vocab_size) ? lv.data[ref[pos]] : NAN;
                float lg = (lv.data && got >= 0 && got < lv.vocab_size) ? lv.data[got] : NAN;
                float mg = (tk.size() >= 2) ? (tk[0].second - tk[1].second) : 0.0f;
                char b[384];
                std::snprintf(b, sizeof(b),
                    "{\"type\":\"first_div\",\"workload\":%s,\"k\":%d,\"blen\":%zu,\"pos\":%zu,\"draft_len\":%zu,"
                    "\"draft\":[%d,%d,%d,%d],\"ref_tok\":%d,\"got_tok\":%d,\"logit_ref\":%.6f,\"logit_got\":%.6f,\"top1_margin\":%.6f}",
                    jesc(wl_name.c_str()).c_str(), k, blen, pos, dl, dt[0], dt[1], dt[2], dt[3], ref[pos], got, lr, lg, mg);
                emit(b); found = true; break;
            }
            hist.push_back(ref[pos]);
        }
        if (!found) emit("{\"type\":\"first_div\",\"workload\":" + jesc(wl_name.c_str()) + ",\"k\":" + std::to_string(k) + ",\"pos\":null}");
    }
}
static int run_matrix(const char * mp, const char * dpath, int ngl, int n_ctx, int n_thr, int max_new, int repeats,
                      const std::vector<std::pair<std::string, std::string>> & wls) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model_bundle("matrix", mp, ngl, &eng, &mod)) return 1;
    zwaan_context_t * ctx = make_ctx("matrix", mod, ngl, n_ctx, n_thr, std::max(n_thr, 8), true);
    if (!ctx) { zwaan_model_free(mod); zwaan_engine_free(eng); return 1; }
    emit_caps(ctx, "null_draft", nullptr);
    if (dpath && dpath[0]) {
        emit_caps(ctx, "dflash_companion", dpath);
        auto sp = zwaan_spec_session_default_params(); sp.mode = ZWAAN_SPEC_MODE_FORCE; sp.forced_method = ZWAAN_SPEC_METHOD_DFLASH2;
        sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr; zwaan_spec_session_t * s = nullptr;
        auto sc = zwaan_spec_session_create(ctx, dpath, &sp, &s);
        emit("{\"type\":\"run\",\"workload\":\"code\",\"arm\":\"dflash2_force\",\"status\":\"FAIL_CLOSED_CHECK\",\"rc\":" +
             std::to_string((int)sc) + ",\"err\":" + jesc(zwaan_spec_last_error_message()) + "}");
        if (s) zwaan_spec_session_free(s);
    }
    struct ArmCfg { const char * name; uint32_t mode; uint32_t forced; bool pass_draft; bool only_div_wls; };
    const ArmCfg arms[] = {
        {"native_off", ZWAAN_SPEC_MODE_OFF, ZWAAN_SPEC_METHOD_NONE, false, false},
        {"adaptive_auto", ZWAAN_SPEC_MODE_AUTO, ZWAAN_SPEC_METHOD_NONE, true, false},
        {"ngram_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NGRAM, false, true},
        {"native_mtp_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NATIVE_MTP, false, true},
    };
    for (const auto & wl : wls) {
        const bool is_div = (wl.first == "natural_language" || wl.first == "editing");
        zwaan_token_t pbuf[256] = {0}; size_t np = 0;
        if (zwaan_tokenize(mod, wl.second.data(), wl.second.size(), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) continue;
        std::vector<zwaan_token_t> ref_toks;
        for (const auto & arm : arms) {
            if (arm.only_div_wls && !is_div) continue;
            auto sp = zwaan_spec_session_default_params(); sp.mode = arm.mode; sp.forced_method = arm.forced;
            sp.max_draft_tokens = 4; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
            zwaan_spec_session_t * sess = nullptr; const char * dp = (arm.pass_draft && dpath && dpath[0]) ? dpath : nullptr;
            const auto sc = zwaan_spec_session_create(ctx, dp, &sp, &sess);
            if (sc != ZWAAN_STATUS_OK || !sess) {
                emit("{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"arm\":" + jesc(arm.name) +
                     ",\"status\":\"SESSION_CREATE_FAIL\",\"rc\":" + std::to_string((int)sc) + ",\"err\":" + jesc(zwaan_spec_last_error_message()) + "}"); continue;
            }
            for (int rep = 0; rep < repeats; ++rep) {
                zwaan_context_reset(ctx); std::vector<zwaan_token_t> out((size_t)max_new); size_t ng = 0; zwaan_spec_session_stats_t st{};
                long r0 = proc_kib("VmRSS:"), s0 = proc_kib("VmSwap:");
                auto grc = zwaan_spec_session_generate(sess, 0, pbuf, np, (size_t)max_new, nullptr, 0, out.data(), out.size(), &ng, &st);
                long r1 = proc_kib("VmRSS:"), s1 = proc_kib("VmSwap:");
                if (grc == ZWAAN_STATUS_OK && rep == 0 && std::strcmp(arm.name, "native_off") == 0) ref_toks.assign(out.begin(), out.begin() + (std::ptrdiff_t)ng);
                std::string ln = "{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"arm\":" + jesc(arm.name) +
                    ",\"rep\":" + std::to_string(rep) + ",\"n_prompt\":" + std::to_string(np) + ",\"rc\":" + std::to_string((int)grc) +
                    ",\"err\":" + jesc(zwaan_spec_last_error_message()) + ",\"n_generated\":" + std::to_string(ng) +
                    ",\"tokens_fnv1a\":" + jesc(((grc == ZWAAN_STATUS_OK && ng > 0) ? fnv1a(out.data(), ng) : "").c_str()) + ",\"tokens\":[";
                for (size_t k = 0; k < ng; ++k) ln += (k ? "," : "") + std::to_string(out[k]);
                char tail[640];
                std::snprintf(tail, sizeof(tail),
                    "],\"active_method\":%u,\"active_k\":%d,\"output_tokens\":%llu,\"draft_proposals\":%llu,\"draft_accepted\":%llu,"
                    "\"verify_steps\":%llu,\"rollback_calls\":%llu,\"fallback_events\":%llu,\"method_switches\":%llu,\"composition_hits\":%llu,"
                    "\"draft_us\":%llu,\"verify_us\":%llu,\"rollback_us\":%llu,\"xfer_us\":%llu,\"total_us\":%llu,\"acceptance_rate\":%.6f,"
                    "\"committed_tok_s\":%.3f,\"native_baseline_tok_s\":%.3f,\"pool_hits\":%llu,\"pool_allocs\":%llu,"
                    "\"rss_kib_before\":%ld,\"rss_kib_after\":%ld,\"swap_kib_before\":%ld,\"swap_kib_after\":%ld}",
                    st.active_method, st.active_k, (unsigned long long)st.output_tokens, (unsigned long long)st.draft_proposals,
                    (unsigned long long)st.draft_accepted, (unsigned long long)st.verify_steps, (unsigned long long)st.rollback_calls,
                    (unsigned long long)st.fallback_events, (unsigned long long)st.method_switches, (unsigned long long)st.composition_hits,
                    (unsigned long long)st.draft_us, (unsigned long long)st.verify_us, (unsigned long long)st.rollback_us,
                    (unsigned long long)st.xfer_us, (unsigned long long)st.total_us, st.acceptance_rate, st.committed_tok_s,
                    st.native_baseline_tok_s, (unsigned long long)st.pool_hits, (unsigned long long)st.pool_allocs, r0, r1, s0, s1);
                emit(ln + tail);
            }
            zwaan_spec_session_free(sess);
        }
        if (is_div && !ref_toks.empty()) run_first_div_trace(mod, ctx, wl.first, wl.second, ref_toks);
    }
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
}
int main(int argc, char ** argv) {
    const char * mode = ""; const char * mp = nullptr; const char * dp = nullptr; const char * jo = nullptr;
    const char * grp = "grp"; const char * wlnl = ""; const char * save_l1 = ""; const char * ref_l1 = "";
    int ngl = 99, n_ctx = 512, thr = 4, max_new = 32, reps = 3;
    std::vector<std::string> subs; std::vector<std::pair<std::string, std::string>> wls;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!std::strcmp(argv[i], "--model") && i + 1 < argc) mp = argv[++i];
        else if (!std::strcmp(argv[i], "--draft") && i + 1 < argc) dp = argv[++i];
        else if (!std::strcmp(argv[i], "--jsonl-out") && i + 1 < argc) jo = argv[++i];
        else if (!std::strcmp(argv[i], "--grp") && i + 1 < argc) grp = argv[++i];
        else if (!std::strcmp(argv[i], "--wl-nl") && i + 1 < argc) wlnl = argv[++i];
        else if (!std::strcmp(argv[i], "--sub") && i + 1 < argc) subs.push_back(argv[++i]);
        else if (!std::strcmp(argv[i], "--save-l1") && i + 1 < argc) save_l1 = argv[++i];
        else if (!std::strcmp(argv[i], "--ref-l1") && i + 1 < argc) ref_l1 = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) thr = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--wl") && i + 2 < argc) { std::string k = argv[++i]; wls.emplace_back(k, argv[++i]); }
    }
    if (!mp) return 2;
    if (jo) g_jf = std::fopen(jo, "a");
    int rc = 2;
    if (!std::strcmp(mode, "ablation_group")) rc = run_ablation_group(mp, grp, wlnl, ngl, thr, subs, save_l1, ref_l1);
    else if (!std::strcmp(mode, "matrix")) rc = run_matrix(mp, dp, ngl, n_ctx, thr, max_new, reps, wls);
    if (g_jf) std::fclose(g_jf);
    return rc;
}
"""


def _parse_rows(rows_path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in rows_path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("{")]
    runs = [r for r in rows if r.get("type") == "run"]
    nat_ref = {r["workload"]: r.get("tokens") for r in runs if r.get("arm") == "native_off" and r.get("rep") == 0 and r.get("rc") == 0}
    for r in runs:
        ref = nat_ref.get(r.get("workload"))
        r["greedy_token_exact_vs_native"] = (r.get("tokens") == ref) if (ref is not None and r.get("rc") == 0 and "rep" in r) else None
    return {
        "caps_probes": [r for r in rows if r.get("type") == "caps"],
        "phase_marks": [r for r in rows if r.get("type") == "phase_mark"],
        "ablation": [r for r in rows if r.get("type") == "ablation"],
        "ngram_snaps": [r for r in rows if r.get("type") == "ngram_snap"],
        "first_div": [r for r in rows if r.get("type") == "first_div"],
        "runs": runs, "raw_row_count": len(rows),
    }


def _tail_file(p: Path, limit: int = 320) -> str:
    return p.read_text(encoding="utf-8", errors="replace")[-limit:] if p.is_file() else ""


def _remote_v2(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve(); os.environ["Z10B_REMOTE_DIR"] = str(work); sys.path.insert(0, str(work))
    out_path, rows_path = work / RESULT_FILENAME, work / ROWS_FILENAME
    rows_path.unlink(missing_ok=True)
    res: dict[str, Any] = {
        "schema_version": "zwaan.z10f.phase_d_spec_v2.v2",
        "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False, "zero_competitor_claims": True,
        "hw": None, "preflight_capacity": None, "shards_meta": None, "dflash_companion_dl": None,
        "matrix_rc": None, "ablation_rc": {}, "parsed": None, "status": "IN_PROGRESS",
    }
    try:
        import colab_z10b_worker as zw  # type: ignore

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "preflight", "alive": True})
        hw = zw._discover_hw(); cap_ok, cap_info = check_preflight_capacity(hw)
        res["hw"], res["preflight_capacity"] = hw, cap_info
        if not cap_ok:
            res["status"] = "BLOCKED"; _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 2, "status": "BLOCKED", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 2, "alive": False}); return 2
        _write_atomic(out_path, res)

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "c0_build", "alive": True})
        c0 = zw._stage_c0(expected_cand_sha=args.expected_cand_sha)
        if c0.get("status") != "PASS":
            res["status"] = "FAIL"; _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "phase": "c0", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False}); return 1

        bdir, ggml_dir = work / "build_cand", work / "ggml_backend"
        subprocess.check_call(["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", "zwaan_native_ext"], timeout=600)
        zenv, thr = zw._run_env(bdir, ggml_dir), max(1, (os.cpu_count() or 4) // 2)

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "download_qwen4", "alive": True})
        model_p, dl_meta = _download_shards(work / "models/qwen4", work / "closure_hb.json"); res["shards_meta"] = dl_meta
        if model_p is None:
            res["status"] = "DOWNLOAD_FAILED"; _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "status": "DOWNLOAD_FAILED", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False}); return 1

        df_pin = DFLASH_COMPANION_PIN; draft_p = work / "models/draft" / df_pin["local_name"]
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "download_dflash", "alive": True})
        df_dl = _curl_download(f"https://huggingface.co/{df_pin['repo']}/resolve/{df_pin['rev']}/{df_pin['filename']}", draft_p, max_bytes=df_pin["max_bytes"])
        res["dflash_companion_dl"] = {"pin": df_pin, **df_dl}
        if df_dl["status"] != "OK": draft_p = None
        _write_atomic(out_path, res)

        pbin = _link_ext_bin(work, bdir, ggml_dir, SPEC_V2_CPP, "pd2_v2")
        ref_l1 = Path("/tmp/pd2_v2_gpu_l1.bin")
        try:
            # 1) Run matrix FIRST to capture Track 1A evidence immediately and warm the OS page cache.
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "matrix_start", "alive": True})
            stop_ev = threading.Event()
            def _hb() -> None:
                while not stop_ev.wait(10.0):
                    n_ln = sum(1 for ln in rows_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()) if rows_path.is_file() else 0
                    _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"matrix_rows_{n_ln}", "alive": True})
            th = threading.Thread(target=_hb, daemon=True); th.start()
            try:
                cmd = [str(pbin), "--mode", "matrix", "--model", str(model_p), "--jsonl-out", str(rows_path),
                       "--ngl", "99", "--ctx", "512", "--threads", str(thr), "--max-new", "32", "--repeats", "3"]
                if draft_p is not None and draft_p.is_file(): cmd.extend(["--draft", str(draft_p)])
                for k, txt in PHASE_D_WORKLOADS.items(): cmd.extend(["--wl", k, txt])
                with (work / "spec_v2_stderr.log").open("w", encoding="utf-8") as se:
                    rp = subprocess.run(cmd, env={**zenv, "ZWAAN_CPU_REPACK": "native"}, stdout=subprocess.DEVNULL, stderr=se, timeout=600, check=False)
                res["matrix_rc"] = rp.returncode
            except subprocess.TimeoutExpired:
                res["matrix_rc"] = "TIMEOUT_600S"
            finally:
                stop_ev.set(); th.join(timeout=5.0)
            res["parsed"] = _parse_rows(rows_path) if rows_path.is_file() else None
            _write_atomic(out_path, res)

            # 2) Run grouped ablation AFTER matrix (warm page cache, stderr files, per-group timeout isolation).
            for g in ABLATION_GROUPS:
                _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"ablation_{g['grp']}", "alive": True})
                se_p = work / f"abl_{g['grp']}_stderr.log"
                env = {**zenv, "ZWAAN_CPU_REPACK": g["repack"], "ZWAAN_SCHED_OP_OFFLOAD": g["oo"], "ZWAAN_RECR_D2D_BACKUP": g["d2d"]}
                cmd = [str(pbin), "--mode", "ablation_group", "--model", str(model_p), "--grp", g["grp"],
                       "--wl-nl", PHASE_D_WORKLOADS["natural_language"], "--ngl", str(g["ngl"]),
                       "--threads", str(thr), "--jsonl-out", str(rows_path), "--save-l1", str(ref_l1)]
                if ref_l1.is_file(): cmd.extend(["--ref-l1", str(ref_l1)])
                for sub in g["subs"]: cmd.extend(["--sub", sub])
                try:
                    with se_p.open("w", encoding="utf-8") as se:
                        rp = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=se, timeout=240, check=False)
                    res["ablation_rc"][g["grp"]] = {"rc": rp.returncode, "stderr_tail": _tail_file(se_p) if rp.returncode != 0 else ""}
                except subprocess.TimeoutExpired:
                    res["ablation_rc"][g["grp"]] = {"rc": "TIMEOUT_240S", "stderr_tail": _tail_file(se_p)}
                res["parsed"] = _parse_rows(rows_path) if rows_path.is_file() else None
                _write_atomic(out_path, res)
        finally:
            Path("/tmp/pd2_v2.cpp").unlink(missing_ok=True); pbin.unlink(missing_ok=True); ref_l1.unlink(missing_ok=True)
            shutil.rmtree(work / "models/qwen4", ignore_errors=True); shutil.rmtree(work / "models/draft", ignore_errors=True)

        res["parsed"] = _parse_rows(rows_path) if rows_path.is_file() else None
        ok_abl = len(res["ablation_rc"]) == len(ABLATION_GROUPS) and all(v["rc"] == 0 for v in res["ablation_rc"].values())
        res["status"] = "PASS" if (ok_abl and res["matrix_rc"] == 0 and res["parsed"] and res["parsed"]["caps_probes"]) else "PARTIAL"
        _write_atomic(out_path, res); rc = 0 if res["status"] == "PASS" else 1
        _write_atomic(work / "closure_done.json", {"rc": rc, "status": res["status"], "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False}); return rc
    except Exception as exc:
        res["status"] = "FAIL"; res["error"] = str(exc); _write_atomic(out_path, res)
        _write_atomic(work / "closure_done.json", {"rc": 1, "mode": "phase_d_spec_v2_exception", "error": str(exc), "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False}); raise


def _host_launch(args: argparse.Namespace) -> int:
    from colab import invoke, invoke_retry  # noqa: E402
    from colab_substrate import parse_compute_units  # noqa: E402
    from colab_z10b_suite import BASE_SHA, _download_opt, _session_alive, _stop_with_retries  # noqa: E402

    out_dir, repo = args.out_dir.resolve(), args.repo.resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    cand_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    engine_tree_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD:engine"], text=True).strip()
    cand_tar, base_tar, src_meta_p = out_dir / "src_cand.tar.gz", out_dir / "src_base.tar.gz", out_dir / "src_meta.json"
    apaths = ("engine", "include", "tests/cpp", "tools")
    subprocess.check_call(["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(cand_tar), "HEAD", *apaths])
    subprocess.check_call(["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(base_tar), BASE_SHA, *apaths])
    _write_atomic(src_meta_p, {"cand_sha": cand_sha, "base_sha": BASE_SHA, "engine_tree_sha": engine_tree_sha,
                               "cand_tar_sha256": _sha256_file(cand_tar), "base_tar_sha256": _sha256_file(base_tar), "paths": list(apaths)})

    cu_before = parse_compute_units(invoke_retry(30, 3, 2.0, "usage"))
    started, outcome, err_msg = False, "INFRASTRUCTURE_ERROR", None
    try:
        for attempt in range(2):
            try:
                invoke(240, "start", "-s", args.session, "--gpu", args.gpu, COLAB_HIGH_RAM_FLAG); started = True; break
            except Exception as exc:
                print(f"[start] high-mem attempt {attempt + 1}/2 failed: {exc}", flush=True)
                _stop_with_retries(args.session, invoke, retries=2, timeout=30)
                if attempt == 1: raise
                time.sleep(5)
        with tempfile.TemporaryDirectory(prefix="z10f_pds2_") as td:
            mk = Path(td) / "mk.py"; mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for fn in ("colab_z10b_worker.py", "colab_z10f_real_models.py", "colab_z10f_ref_parity.py",
                       "colab_z10f_wave3.py", "colab_z10f_qwen4_probes.py", "colab_z10f_qwen4_t4.py",
                       "colab_z10f_phase_d_bench.py", "colab_z10f_phase_d_spec.py", "colab_z10f_phase_d_spec_v2.py"):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(SCRIPT_DIR / fn), f"/content/z10b/{fn}")
            for lp, rp in ((cand_tar, "/content/z10b/src_cand.tar.gz"), (base_tar, "/content/z10b/src_base.tar.gz"), (src_meta_p, "/content/z10b/src_meta.json")):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_phase_d_spec_v2.py", "--remote-v2", "--work-dir", "/content/z10b", "--expected-cand-sha", cand_sha]
            launch = Path(td) / "launch.py"
            launch.write_text(f"import subprocess, sys\np = subprocess.Popen([sys.executable, '-u', *{cmd_args!r}], stdin=subprocess.DEVNULL, stdout=open('/content/z10b/{LOG_FILENAME}','w'), stderr=subprocess.STDOUT, start_new_session=True)\nprint('PID=' + str(p.pid))\n", encoding="utf-8")
            print(invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(launch)).strip(), flush=True)
        t0, consec_fail, last_marker, last_prog = time.monotonic(), 0, None, time.monotonic()
        while (time.monotonic() - t0) < args.max_wait_s:
            time.sleep(args.poll_s); elapsed = int(time.monotonic() - t0); hb_p = out_dir / "closure_hb.json"
            if _download_opt(args.session, "/content/z10b/closure_hb.json", hb_p, 45, invoke):
                consec_fail = 0; hb = json.loads(hb_p.read_text(encoding="utf-8")); marker = (hb.get("ts"), hb.get("phase"))
                if marker != last_marker: last_marker, last_prog = marker, time.monotonic()
                print(f"[poll {elapsed}s] phase={hb.get('phase')} alive={hb.get('alive')}", flush=True)
                _download_opt(args.session, f"/content/z10b/{RESULT_FILENAME}", out_dir / RESULT_FILENAME, 60, invoke)
                _download_opt(args.session, f"/content/z10b/{ROWS_FILENAME}", out_dir / ROWS_FILENAME, 45, invoke)
                if hb.get("alive") is False: break
            else:
                consec_fail += 1
                if consec_fail >= 3 and _session_alive(args.session, invoke) is False: outcome, err_msg = "SESSION_DEAD", "session vanished"; break
                if consec_fail >= 12: outcome, err_msg = "TRANSPORT_FAILURE", "12 consecutive hb failures"; break
            if (time.monotonic() - last_prog) > 480: outcome, err_msg = "HEARTBEAT_STALL", "hb stalled >480s"; break
        else:
            outcome, err_msg = "TIMEOUT", f"exceeded max_wait_s={args.max_wait_s}"
    except Exception as exc:
        outcome, err_msg = "INFRASTRUCTURE_ERROR", str(exc)
    finally:
        if started:
            extra_logs = [f"abl_{g['grp']}_stderr.log" for g in ABLATION_GROUPS]
            for rname in ["closure_done.json", RESULT_FILENAME, ROWS_FILENAME, "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log", LOG_FILENAME, "spec_v2_stderr.log", *extra_logs]:
                _download_opt(args.session, f"/content/z10b/{rname}", out_dir / rname, 60, invoke)
            terminated = _stop_with_retries(args.session, invoke, retries=3, timeout=45)
        else:
            terminated = None
        cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage")) if started else cu_before
        if (out_dir / RESULT_FILENAME).is_file() and err_msg is None:
            outcome = str(json.loads((out_dir / RESULT_FILENAME).read_text(encoding="utf-8")).get("status", outcome))
        _write_atomic(out_dir / "host_outcome.json", {
            "outcome": outcome, "error": err_msg, "cand_sha": cand_sha, "engine_tree_sha": engine_tree_sha,
            "session": args.session, "session_terminated": terminated,
            "compute_units_before": cu_before, "compute_units_after": cu_after,
            "compute_units_delta": round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None,
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False, "zero_competitor_claims": True,
        })
        print(f"[cleanup] session={args.session} terminated={terminated} outcome={outcome} err={err_msg}", flush=True)
    return 0 if outcome in ("PASS", "BLOCKED") else 1


def _self_test() -> int:
    assert len(QWEN4_SHARDS) == 2 and len(ABLATION_GROUPS) == 7
    assert sum(len(g["subs"]) for g in ABLATION_GROUPS) == 9
    assert set(PHASE_D_WORKLOADS) == {"code", "repetitive_text", "natural_language", "reasoning", "editing"}
    for sym in ("run_ablation_group", "run_matrix", "run_first_div_trace", "pmark", "zwaan_spec_probe_capabilities", "dflash2_force", "adaptive_auto", "ngram_snap"):
        assert sym in SPEC_V2_CPP, f"missing {sym}"
    print(f"colab_z10f_phase_d_spec_v2 self-test PASS (groups={len(ABLATION_GROUPS)}, arms=9, workloads={len(PHASE_D_WORKLOADS)})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--remote-v2", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-phase-d-spec-v2-out"))
    p.add_argument("--session", default="zwaan-z10f-phase-d-spec-v2r-sm75")
    p.add_argument("--gpu", default="T4")
    p.add_argument("--poll-s", type=int, default=15)
    p.add_argument("--max-wait-s", type=int, default=900)
    args = p.parse_args()
    if args.self_test: return _self_test()
    if args.remote_v2: return _remote_v2(args)
    if args.host_launch: return _host_launch(args)
    p.error("specify --self-test, --remote-v2, or --host-launch"); return 2


if __name__ == "__main__":
    raise SystemExit(main())
