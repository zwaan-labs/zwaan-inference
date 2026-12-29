#!/usr/bin/env python3
"""Embedded C++ probe and build/download/llama-ref helpers for Phase S1 Colab SM75."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from colab_z10f_qwen4_probes import LLAMA_TIMING_PROBE_CPP
from colab_z10f_real_models import _write_atomic

S1_BATCH_METRIC_KEYS: tuple[str, ...] = (
    "batch_calls", "batch_tokens", "batch_hit_pairs",
    "batch_miss_pairs", "batch_unique_hits", "batch_unique_misses",
)

S1_PROBE_CPP = r"""#include "zwaan_engine.h"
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
static long long now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - g_t0).count(); }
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
static uint32_t method_from_name(const char * nm) {
    if (!nm) return ZWAAN_SPEC_METHOD_NONE;
    if (!std::strcmp(nm, "ngram")) return ZWAAN_SPEC_METHOD_NGRAM;
    if (!std::strcmp(nm, "native_mtp")) return ZWAAN_SPEC_METHOD_NATIVE_MTP;
    if (!std::strcmp(nm, "eagle3")) return ZWAAN_SPEC_METHOD_EAGLE3;
    if (!std::strcmp(nm, "gemma4_assistant")) return ZWAAN_SPEC_METHOD_GEMMA4_ASSISTANT;
    if (!std::strcmp(nm, "dflash2")) return ZWAAN_SPEC_METHOD_DFLASH2;
    return ZWAAN_SPEC_METHOD_NONE;
}
static bool load_model(const char * grp, const char * mp, int ngl, int cpu_moe, zwaan_engine_t ** eng, zwaan_model_t ** mod) {
    emit("{\"type\":\"phase_mark\",\"grp\":" + jesc(grp) + ",\"stage\":\"load_start\",\"t_ms\":" + std::to_string(now_ms()) + "}");
    auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    if (zwaan_engine_create(&ep, eng) != ZWAAN_STATUS_OK || !*eng) { emit("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return false; }
    auto mpar = zwaan_model_default_params(); mpar.n_gpu_layers = ngl; mpar.n_cpu_moe = (ngl > 0 && cpu_moe) ? 99 : -1; mpar.load_mode = ZWAAN_LOAD_MODE_MMAP;
    if (zwaan_model_load(*eng, mp, &mpar, mod) != ZWAAN_STATUS_OK || !*mod) { emit("{\"type\":\"load_fail\",\"grp\":" + jesc(grp) + ",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return false; }
    emit("{\"type\":\"phase_mark\",\"grp\":" + jesc(grp) + ",\"stage\":\"load_done\",\"t_ms\":" + std::to_string(now_ms()) + "}");
    return true;
}
static zwaan_context_t * make_ctx(zwaan_model_t * mod, int ngl, int n_ctx, int n_thr, int n_tb, bool fa) {
    auto cp = zwaan_context_default_params(); cp.n_ctx = (uint32_t)n_ctx; cp.n_batch = (uint32_t)std::min(n_ctx, 256);
    cp.n_ubatch = cp.n_batch; cp.n_seq_max = 1; cp.n_threads = n_thr; cp.n_threads_batch = n_tb;
    cp.kv_offload = (ngl > 0); cp.flash_attn = fa; cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(mod, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx) { emit("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return nullptr; }
    return ctx;
}
static void emit_caps(zwaan_context_t * ctx, const char * lbl, const char * dp) {
    zwaan_spec_method_caps_t caps[8] = {}; size_t nc = 0;
    const auto st = zwaan_spec_probe_capabilities(ctx, dp, 0, 0, caps, 8, &nc);
    std::string s = "{\"type\":\"caps\",\"probe\":" + jesc(lbl) + ",\"rc\":" + std::to_string((int)st) +
        ",\"count\":" + std::to_string(nc) + ",\"err\":" + jesc(zwaan_spec_last_error_message()) + ",\"caps\":[";
    for (size_t i = 0; i < nc; ++i) {
        const auto & c = caps[i]; if (i) s.push_back(',');
        s += "{\"method\":" + std::to_string(c.method) + ",\"name\":" + jesc(c.name) +
             ",\"admitted\":" + (c.admitted ? "true" : "false") +
             ",\"estimated_weight_bytes\":" + std::to_string((unsigned long long)c.estimated_weight_bytes) +
             ",\"estimated_kv_bytes\":" + std::to_string((unsigned long long)c.estimated_kv_bytes) +
             ",\"estimated_scratch_bytes\":" + std::to_string((unsigned long long)c.estimated_scratch_bytes) +
             ",\"reject_reason\":" + jesc(c.reject_reason) + "}";
    }
    emit(s + "]}");
}
static bool save_canonical_tokens(const char * p, const std::vector<zwaan_token_t> & pvec, zwaan_token_t tok0, const zwaan_token_t bt[6]) {
    if (!p || !p[0] || pvec.empty()) return false;
    std::ofstream f(p); if (!f) return false;
    f << pvec.size() << "\n";
    for (auto t : pvec) f << t << "\n";
    f << tok0 << "\n";
    for (int i = 0; i < 6; ++i) f << bt[i] << "\n";
    return f.good();
}
static bool load_canonical_tokens(const char * p, std::vector<zwaan_token_t> & pvec, zwaan_token_t & tok0, zwaan_token_t bt[6]) {
    if (!p || !p[0]) return false;
    std::ifstream f(p); if (!f) return false;
    size_t np = 0; if (!(f >> np) || np == 0 || np > 256) return false;
    pvec.resize(np);
    for (size_t i = 0; i < np; ++i) if (!(f >> pvec[i])) return false;
    if (!(f >> tok0)) return false;
    for (int i = 0; i < 6; ++i) if (!(f >> bt[i])) return false;
    return true;
}
static int run_ablation(const char * mp, const char * grp, const char * text, int ngl, int cpu_moe, int n_thr,
                        const std::vector<std::string> & subs, const char * save_l1, const char * ref_l1,
                        const char * save_toks, const char * load_toks) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model(grp, mp, ngl, cpu_moe, &eng, &mod)) return 1;
    std::vector<zwaan_token_t> pvec;
    zwaan_token_t tok0 = 0; zwaan_token_t bt[6] = {0, 15, 15, 15, 15, 15};
    bool have_canon = false;
    if (load_toks && load_toks[0]) {
        if (!load_canonical_tokens(load_toks, pvec, tok0, bt)) {
            emit("{\"type\":\"fatal\",\"grp\":" + jesc(grp) + ",\"err\":\"failed to load --load-tokens\"}");
            zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
        }
        have_canon = true;
    } else {
        zwaan_token_t pbuf[256] = {0}; size_t np = 0;
        if (zwaan_tokenize(mod, text, std::strlen(text), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) {
            emit("{\"type\":\"fatal\",\"grp\":" + jesc(grp) + ",\"err\":\"zwaan_tokenize failed\"}");
            zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
        }
        pvec.assign(pbuf, pbuf + np);
    }
    std::vector<float> ext_ref;
    if (ref_l1 && ref_l1[0]) {
        ext_ref = read_bin(ref_l1);
        if (ext_ref.empty()) {
            emit("{\"type\":\"fatal\",\"grp\":" + jesc(grp) + ",\"err\":\"failed to load --ref-l1\"}");
            zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
        }
    }
    const char * ec_mode = std::getenv("ZWAAN_EXPERT_CACHE_MODE") ? std::getenv("ZWAAN_EXPERT_CACHE_MODE") : "off";
    const char * ec_slots = std::getenv("ZWAAN_EXPERT_CACHE_SLOTS") ? std::getenv("ZWAAN_EXPERT_CACHE_SLOTS") : "0";
    for (const auto & spec : subs) {
        auto p = split_ch(spec, ':'); if (p.size() < 5) continue;
        bool fa = (std::atoi(p[1].c_str()) != 0); int tb = std::atoi(p[2].c_str()); bool do_save = (p[4] == "1");
        auto * ctx = make_ctx(mod, ngl, 512, n_thr, tb, fa); if (!ctx) return 1;
        if (!have_canon) {
            zwaan_context_reset(ctx);
            auto st0 = zwaan_eval_prefill(ctx, 0, pvec.data(), pvec.size(), 0, true);
            zwaan_logits_view_t lv0{}; if (st0 == ZWAAN_STATUS_OK) st0 = zwaan_context_get_logits_view(ctx, -1, &lv0);
            auto t0 = topk(lv0.data, lv0.vocab_size, 5); tok0 = t0.empty() ? 0 : t0[0].first;
            std::vector<zwaan_token_t> hist(pvec); hist.push_back(tok0);
            auto npp = zwaan_spec_ngram_default_params(); npp.enabled = true; npp.max_draft_tokens = 4;
            zwaan_token_t dt[4] = {15, 15, 15, 15}; size_t dl = 0;
            zwaan_spec_ngram_draft(hist.data(), hist.size(), &npp, dt, 4, &dl);
            bt[0] = tok0; for (int i = 0; i < 4; ++i) bt[i + 1] = ((size_t)i < dl) ? dt[i] : 15; bt[5] = 15;
            if (save_toks && save_toks[0]) save_canonical_tokens(save_toks, pvec, tok0, bt);
            have_canon = true;
        }
        std::string bt_json = "[";
        for (int i = 0; i < 6; ++i) bt_json += (i ? "," : "") + std::to_string(bt[i]);
        bt_json.push_back(']');
        const int pos0 = (int)pvec.size();
        std::vector<float> arm_l1;
        for (const auto & ls : split_ch(p[3], ',')) {
            int L = std::atoi(ls.c_str()); if (L < 1 || L > 6) continue;
            zwaan_context_reset(ctx); auto st = zwaan_eval_prefill(ctx, 0, pvec.data(), pvec.size(), 0, true);
            if (st == ZWAAN_STATUS_OK) {
                if (L == 1) st = zwaan_eval_decode(ctx, 0, tok0, (zwaan_pos_t)pos0, true);
                else {
                    zwaan_pos_t bp[6]; zwaan_seq_id_t bs[6] = {0}; uint8_t bm[6] = {1, 1, 1, 1, 1, 1};
                    for (int i = 0; i < L; ++i) bp[i] = (zwaan_pos_t)(pos0 + i);
                    zwaan_batch_view_t bv{sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, bt, bp, bs, bm, (size_t)L};
                    st = zwaan_eval_batch(ctx, &bv);
                }
            }
            zwaan_logits_view_t lv{}; if (st == ZWAAN_STATUS_OK) st = zwaan_context_get_logits_view(ctx, 0, &lv);
            std::vector<float> cur; if (st == ZWAAN_STATUS_OK && lv.data && lv.vocab_size > 0) cur.assign(lv.data, lv.data + lv.vocab_size);
            if (L == 1 && !cur.empty()) { arm_l1 = cur; if (do_save && save_l1 && save_l1[0]) { write_bin(save_l1, cur); ext_ref = cur; } }
            auto tk = topk(cur.data(), (int32_t)cur.size(), 5);
            char b[640];
            std::snprintf(b, sizeof(b),
                "{\"type\":\"ablation\",\"grp\":%s,\"arm\":%s,\"L\":%d,\"fa\":%d,\"tb\":%d,\"ngl\":%d,\"rc\":%d,"
                "\"prompt_len\":%d,\"pos0\":%d,\"tok0\":%d,\"bt\":%s,\"requested_ec_mode\":%s,\"requested_ec_slots\":%s,\"ec_mode\":%s,\"ec_slots\":%s,"
                "\"top1\":%d,\"logit_13\":%.6f,\"logit_15\":%.6f,\"max_abs_vs_arm_L1\":%.6f,\"max_abs_vs_ref_L1\":%.6f,"
                "\"hybrid_split\":%s,\"repack\":%s,\"oo\":%s,\"d2d\":%s,\"top5\":",
                jesc(grp).c_str(), jesc(p[0].c_str()).c_str(), L, fa ? 1 : 0, tb, ngl, (int)st,
                pos0, pos0, tok0, bt_json.c_str(), jesc(ec_mode).c_str(), jesc(ec_slots).c_str(), jesc(ec_mode).c_str(), jesc(ec_slots).c_str(),
                tk.empty() ? -1 : tk[0].first,
                cur.size() > 13 ? cur[13] : NAN, cur.size() > 15 ? cur[15] : NAN, max_abs_vec(cur, arm_l1), max_abs_vec(cur, ext_ref),
                jesc(std::getenv("ZWAAN_HYBRID_SPLIT") ? std::getenv("ZWAAN_HYBRID_SPLIT") : "").c_str(),
                jesc(std::getenv("ZWAAN_CPU_REPACK") ? std::getenv("ZWAAN_CPU_REPACK") : "").c_str(),
                jesc(std::getenv("ZWAAN_SCHED_OP_OFFLOAD") ? std::getenv("ZWAAN_SCHED_OP_OFFLOAD") : "auto").c_str(),
                jesc(std::getenv("ZWAAN_RECR_D2D_BACKUP") ? std::getenv("ZWAAN_RECR_D2D_BACKUP") : "1").c_str());
            emit(std::string(b) + fmt_tk(tk) + "}");
        }
        zwaan_context_free(ctx);
    }
    zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
}
static int run_spec_matrix(const char * mp, const char * dp, const char * comp_nm, int ngl, int cpu_moe, int n_ctx,
                           int n_thr, int max_new, int repeats, const std::vector<std::pair<std::string, std::string>> & wls) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model("spec_matrix", mp, ngl, cpu_moe, &eng, &mod)) return 1;
    auto * ctx = make_ctx(mod, ngl, n_ctx, n_thr, std::max(n_thr, 8), true);
    if (!ctx) { zwaan_model_free(mod); zwaan_engine_free(eng); return 1; }
    emit_caps(ctx, "null_draft", nullptr);
    if (dp && dp[0]) emit_caps(ctx, "companion_draft", dp);
    struct Arm { const char * name; uint32_t mode; uint32_t method; bool use_dp; };
    std::vector<Arm> arms = {
        {"native_off", ZWAAN_SPEC_MODE_OFF, ZWAAN_SPEC_METHOD_NONE, false},
        {"ngram_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NGRAM, false},
        {"native_mtp_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NATIVE_MTP, false},
        {"adaptive_auto", ZWAAN_SPEC_MODE_AUTO, ZWAAN_SPEC_METHOD_NONE, (dp && dp[0])},
    };
    if (dp && dp[0] && comp_nm && comp_nm[0]) arms.insert(arms.begin() + 3, {"companion_force", ZWAAN_SPEC_MODE_FORCE, method_from_name(comp_nm), true});
    for (const auto & wl : wls) {
        zwaan_token_t pbuf[256] = {0}; size_t np = 0;
        if (zwaan_tokenize(mod, wl.second.data(), wl.second.size(), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) continue;
        for (const auto & arm : arms) {
            auto sp = zwaan_spec_session_default_params(); sp.mode = arm.mode; sp.forced_method = arm.method;
            sp.max_draft_tokens = 4; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
            zwaan_spec_session_t * sess = nullptr;
            auto sc = zwaan_spec_session_create(ctx, arm.use_dp ? dp : nullptr, &sp, &sess);
            if (sc != ZWAAN_STATUS_OK || !sess) {
                emit("{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"arm\":" + jesc(arm.name) +
                     ",\"status\":\"SESSION_CREATE_FAIL\",\"rc\":" + std::to_string((int)sc) + ",\"err\":" + jesc(zwaan_spec_last_error_message()) + "}"); continue;
            }
            for (int rep = 0; rep < repeats; ++rep) {
                zwaan_context_reset(ctx); std::vector<zwaan_token_t> out((size_t)max_new); size_t ng = 0; zwaan_spec_session_stats_t st{};
                long r0 = proc_kib("VmRSS:"), s0 = proc_kib("VmSwap:");
                auto grc = zwaan_spec_session_generate(sess, 0, pbuf, np, (size_t)max_new, nullptr, 0, out.data(), out.size(), &ng, &st);
                long r1 = proc_kib("VmRSS:"), s1 = proc_kib("VmSwap:");
                std::string ln = "{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"arm\":" + jesc(arm.name) +
                    ",\"rep\":" + std::to_string(rep) + ",\"max_new\":" + std::to_string(max_new) + ",\"rc\":" + std::to_string((int)grc) +
                    ",\"err\":" + jesc(zwaan_spec_last_error_message()) + ",\"n_generated\":" + std::to_string(ng) +
                    ",\"tokens_fnv1a\":" + jesc(((grc == ZWAAN_STATUS_OK && ng > 0) ? fnv1a(out.data(), ng) : "").c_str()) + ",\"tokens\":[";
                for (size_t k = 0; k < ng; ++k) ln += (k ? "," : "") + std::to_string(out[k]);
                char tail[640];
                std::snprintf(tail, sizeof(tail),
                    "],\"active_method\":%u,\"active_k\":%d,\"output_tokens\":%llu,\"draft_proposals\":%llu,\"draft_accepted\":%llu,"
                    "\"verify_steps\":%llu,\"rollback_calls\":%llu,\"fallback_events\":%llu,\"method_switches\":%llu,\"composition_hits\":%llu,"
                    "\"draft_us\":%llu,\"verify_us\":%llu,\"rollback_us\":%llu,\"xfer_us\":%llu,\"total_us\":%llu,\"acceptance_rate\":%.6f,"
                    "\"committed_tok_s\":%.3f,\"native_baseline_tok_s\":%.3f,\"rss_kib_before\":%ld,\"rss_kib_after\":%ld,"
                    "\"swap_kib_before\":%ld,\"swap_kib_after\":%ld,\"draft_ngl\":%d}",
                    st.active_method, st.active_k, (unsigned long long)st.output_tokens, (unsigned long long)st.draft_proposals,
                    (unsigned long long)st.draft_accepted, (unsigned long long)st.verify_steps, (unsigned long long)st.rollback_calls,
                    (unsigned long long)st.fallback_events, (unsigned long long)st.method_switches, (unsigned long long)st.composition_hits,
                    (unsigned long long)st.draft_us, (unsigned long long)st.verify_us, (unsigned long long)st.rollback_us,
                    (unsigned long long)st.xfer_us, (unsigned long long)st.total_us, st.acceptance_rate, st.committed_tok_s,
                    st.native_baseline_tok_s, r0, r1, s0, s1, std::getenv("ZWAAN_DRAFT_NGL") ? std::atoi(std::getenv("ZWAAN_DRAFT_NGL")) : -1);
                emit(ln + tail);
            }
            zwaan_spec_session_free(sess);
        }
    }
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
}
static int run_eval_tasks(const char * mp, int ngl, int cpu_moe, int n_ctx, int n_thr, int max_new,
                          const std::vector<std::pair<std::string, std::string>> & wls) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model("eval_tasks", mp, ngl, cpu_moe, &eng, &mod)) return 1;
    auto * ctx = make_ctx(mod, ngl, n_ctx, n_thr, std::max(n_thr, 8), true);
    if (!ctx) { zwaan_model_free(mod); zwaan_engine_free(eng); return 1; }
    auto sp = zwaan_spec_session_default_params();
    sp.mode = ZWAAN_SPEC_MODE_OFF; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
    zwaan_spec_session_t * sess = nullptr;
    if (zwaan_spec_session_create(ctx, nullptr, &sp, &sess) != ZWAAN_STATUS_OK || !sess) {
        emit("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_spec_last_error_message()) + "}");
        zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }
    for (const auto & wl : wls) {
        zwaan_token_t pbuf[256] = {0}; size_t np = 0;
        if (zwaan_tokenize(mod, wl.second.data(), wl.second.size(), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) continue;
        zwaan_context_reset(ctx);
        std::vector<zwaan_token_t> out((size_t)max_new); size_t ng = 0; zwaan_spec_session_stats_t st{};
        auto rc = zwaan_spec_session_generate(sess, 0, pbuf, np, (size_t)max_new, nullptr, 0, out.data(), out.size(), &ng, &st);
        char txt[4096] = {0}; size_t tlen = 0;
        if (rc == ZWAAN_STATUS_OK && ng > 0) zwaan_detokenize(mod, out.data(), ng, true, false, txt, sizeof(txt) - 1, &tlen);
        std::string ln = "{\"type\":\"eval_task\",\"kind\":" + jesc(wl.first.c_str()) +
            ",\"rc\":" + std::to_string((int)rc) + ",\"n_generated\":" + std::to_string(ng) +
            ",\"total_us\":" + std::to_string((unsigned long long)st.total_us) +
            ",\"text\":" + jesc(txt) + ",\"tokens\":[";
        for (size_t k = 0; k < ng; ++k) ln += (k ? "," : "") + std::to_string(out[k]);
        emit(ln + "]}");
    }
    zwaan_spec_session_free(sess); zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
}
static int run_sched_lifecycle(const char * mp, const char * dp, const char * comp_nm, int ngl, int cpu_moe,
                               int n_ctx, int n_thr, int max_new, int cycles, const char * text) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model("sched_lifecycle", mp, ngl, cpu_moe, &eng, &mod)) return 1;
    auto * ctx = make_ctx(mod, ngl, n_ctx, n_thr, std::max(n_thr, 8), true);
    if (!ctx) { zwaan_model_free(mod); zwaan_engine_free(eng); return 1; }
    zwaan_token_t pbuf[256] = {0}; size_t np = 0;
    const char * ptxt = (text && text[0]) ? text : "Hello world, explain memory bandwidth briefly.";
    if (zwaan_tokenize(mod, ptxt, std::strlen(ptxt), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) {
        emit("{\"type\":\"fatal\",\"err\":\"sched_lifecycle tokenize failed\"}");
        zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }
    auto run_off = [&](std::vector<zwaan_token_t> & out, size_t & ng) -> zwaan_status_t {
        zwaan_context_reset(ctx);
        auto sp = zwaan_spec_session_default_params();
        sp.mode = ZWAAN_SPEC_MODE_OFF; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
        zwaan_spec_session_t * s = nullptr;
        auto sc = zwaan_spec_session_create(ctx, nullptr, &sp, &s);
        if (sc != ZWAAN_STATUS_OK || !s) return sc;
        out.assign((size_t)max_new, 0); ng = 0; zwaan_spec_session_stats_t st{};
        auto grc = zwaan_spec_session_generate(s, 0, pbuf, np, (size_t)max_new, nullptr, 0, out.data(), out.size(), &ng, &st);
        out.resize(ng); zwaan_spec_session_free(s); return grc;
    };
    std::vector<zwaan_token_t> ref_toks; size_t ref_ng = 0;
    if (run_off(ref_toks, ref_ng) != ZWAAN_STATUS_OK || ref_ng == 0) {
        emit("{\"type\":\"fatal\",\"err\":\"sched_lifecycle baseline failed\"}");
        zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }
    bool all_ok = true;
    for (int cyc = 0; cyc < std::max(1, cycles); ++cyc) {
        zwaan_context_reset(ctx);
        long r0 = proc_kib("VmRSS:"), s0 = proc_kib("VmSwap:");
        auto sp = zwaan_spec_session_default_params();
        sp.mode = (dp && dp[0]) ? ZWAAN_SPEC_MODE_FORCE : ZWAAN_SPEC_MODE_OFF;
        sp.forced_method = (dp && dp[0]) ? method_from_name(comp_nm) : static_cast<uint32_t>(ZWAAN_SPEC_METHOD_NONE);
        sp.max_draft_tokens = 4; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
        zwaan_spec_session_t * s = nullptr;
        auto sc = zwaan_spec_session_create(ctx, (dp && dp[0]) ? dp : nullptr, &sp, &s);
        std::vector<zwaan_token_t> got((size_t)max_new, 0); size_t ng = 0; zwaan_spec_session_stats_t st{};
        zwaan_status_t grc = sc;
        if (sc == ZWAAN_STATUS_OK && s) {
            grc = zwaan_spec_session_generate(s, 0, pbuf, np, (size_t)max_new, nullptr, 0, got.data(), got.size(), &ng, &st);
            got.resize(ng); zwaan_spec_session_free(s);
        }
        std::vector<zwaan_token_t> post_toks; size_t post_ng = 0;
        const auto prc = run_off(post_toks, post_ng);
        long r1 = proc_kib("VmRSS:"), s1 = proc_kib("VmSwap:");
        const bool exact_spec = (grc == ZWAAN_STATUS_OK && got == ref_toks);
        const bool exact_post = (prc == ZWAAN_STATUS_OK && post_toks == ref_toks);
        if (!exact_spec || !exact_post) all_ok = false;
        emit("{\"type\":\"sched_lifecycle\",\"cycle\":" + std::to_string(cyc) +
             ",\"rc_spec\":" + std::to_string((int)grc) + ",\"rc_post\":" + std::to_string((int)prc) +
             ",\"exact_spec\":" + (exact_spec ? "true" : "false") + ",\"exact_post\":" + (exact_post ? "true" : "false") +
             ",\"fallback_events\":" + std::to_string((unsigned long long)st.fallback_events) +
             ",\"rss_kib_before\":" + std::to_string(r0) + ",\"rss_kib_after\":" + std::to_string(r1) +
             ",\"swap_kib_before\":" + std::to_string(s0) + ",\"swap_kib_after\":" + std::to_string(s1) + "}");
    }
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    return all_ok ? 0 : 1;
}
int main(int argc, char ** argv) {
    const char * mode = ""; const char * mp = nullptr; const char * dp = nullptr; const char * comp_nm = "";
    const char * jo = nullptr; const char * grp = "grp"; const char * wlnl = ""; const char * save_l1 = ""; const char * ref_l1 = "";
    const char * save_toks = ""; const char * load_toks = "";
    int ngl = 99, cpu_moe = 1, n_ctx = 512, thr = 4, max_new = 128, reps = 3;
    std::vector<std::string> subs; std::vector<std::pair<std::string, std::string>> wls;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!std::strcmp(argv[i], "--model") && i + 1 < argc) mp = argv[++i];
        else if (!std::strcmp(argv[i], "--draft") && i + 1 < argc) dp = argv[++i];
        else if (!std::strcmp(argv[i], "--companion-method") && i + 1 < argc) comp_nm = argv[++i];
        else if (!std::strcmp(argv[i], "--jsonl-out") && i + 1 < argc) jo = argv[++i];
        else if (!std::strcmp(argv[i], "--grp") && i + 1 < argc) grp = argv[++i];
        else if (!std::strcmp(argv[i], "--wl-nl") && i + 1 < argc) wlnl = argv[++i];
        else if (!std::strcmp(argv[i], "--sub") && i + 1 < argc) subs.push_back(argv[++i]);
        else if (!std::strcmp(argv[i], "--save-l1") && i + 1 < argc) save_l1 = argv[++i];
        else if (!std::strcmp(argv[i], "--ref-l1") && i + 1 < argc) ref_l1 = argv[++i];
        else if (!std::strcmp(argv[i], "--save-tokens") && i + 1 < argc) save_toks = argv[++i];
        else if (!std::strcmp(argv[i], "--load-tokens") && i + 1 < argc) load_toks = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--cpu-moe") && i + 1 < argc) cpu_moe = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) thr = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--wl") && i + 2 < argc) { std::string k = argv[++i]; wls.emplace_back(k, argv[++i]); }
    }
    if (!mp) return 2;
    if (jo) g_jf = std::fopen(jo, "a");
    int rc = 2;
    if (!std::strcmp(mode, "ablation_group")) rc = run_ablation(mp, grp, wlnl, ngl, cpu_moe, thr, subs, save_l1, ref_l1, save_toks, load_toks);
    else if (!std::strcmp(mode, "spec_matrix")) rc = run_spec_matrix(mp, dp, comp_nm, ngl, cpu_moe, n_ctx, thr, max_new, reps, wls);
    else if (!std::strcmp(mode, "eval_tasks")) rc = run_eval_tasks(mp, ngl, cpu_moe, n_ctx, thr, max_new, wls);
    else if (!std::strcmp(mode, "sched_lifecycle")) rc = run_sched_lifecycle(mp, dp, comp_nm, ngl, cpu_moe, n_ctx, thr, max_new, reps, wlnl);
    if (g_jf) std::fclose(g_jf);
    return rc;
}
"""


def collect_build_fingerprint(cand_sha: str, engine_tree_sha: str, hw: dict[str, Any], cmake_config: str) -> dict[str, str]:
    return {
        "source_sha": cand_sha,
        "engine_tree_sha": engine_tree_sha,
        "compiler": str(hw.get("gxx_version") or "unknown"),
        "cuda_version": str(hw.get("nvcc_version") or "unknown"),
        "sm_arch": str((hw.get("gpu") or {}).get("compute_cap") or "unknown"),
        "cmake_config": cmake_config,
    }


def extract_batch_metrics(trial: dict[str, Any]) -> dict[str, Any]:
    return {k: trial.get(k) for k in S1_BATCH_METRIC_KEYS}


def _emit_hb(hb_path: Path | None, phase: str, **extra: Any) -> None:
    if hb_path is None:
        return
    _write_atomic(hb_path, {"ts": time.time(), "phase": phase, "alive": True, **extra})


def run_cmd_with_output_hb(
    cmd: list[str], *, hb_path: Path | None = None, phase: str = "",
    env: dict[str, str] | None = None, timeout: int = 600, poll_s: float = 10.0,
) -> None:
    """Run a command and update heartbeat ONLY when stdout/stderr produces new lines."""
    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", bufsize=1,
    )
    lock = threading.Lock()
    state = {"lines": 0}

    def _reader() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            sys.stdout.write(ln)
            sys.stdout.flush()
            with lock:
                state["lines"] += 1

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    t0 = time.monotonic()
    last_emit_lines = 0
    last_emit_t = t0
    _emit_hb(hb_path, phase, progress=0, pid=proc.pid)
    try:
        while proc.poll() is None:
            now = time.monotonic()
            if (now - t0) >= timeout:
                proc.kill()
                proc.wait(timeout=10)
                th.join(timeout=5)
                raise subprocess.TimeoutExpired(cmd, timeout)
            with lock:
                cur_lines = state["lines"]
            if cur_lines > last_emit_lines and (now - last_emit_t) >= poll_s:
                _emit_hb(hb_path, phase, progress=cur_lines, pid=proc.pid)
                last_emit_lines = cur_lines
                last_emit_t = now
            time.sleep(min(poll_s, 0.25))
        th.join(timeout=10)
        with lock:
            final_lines = state["lines"]
        if final_lines > last_emit_lines:
            _emit_hb(hb_path, phase, progress=final_lines, pid=proc.pid)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        th.join(timeout=5)


def run_subproc_with_file_hb(
    cmd: list[str], *, hb_path: Path | None = None, phase: str = "",
    env: dict[str, str] | None = None, stderr_path: Path | None = None,
    watch_paths: tuple[Path, ...] = (), timeout_s: int = 360, poll_s: float = 10.0,
) -> int | str:
    """Run a child process and update heartbeat ONLY when watched file sizes change."""
    se_fh = stderr_path.open("w", encoding="utf-8") if stderr_path is not None else None
    try:
        proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.DEVNULL,
            stderr=se_fh if se_fh is not None else subprocess.DEVNULL,
        )
        t0 = time.monotonic()
        jsonl_p = next((p for p in watch_paths if p.suffix == ".jsonl"), None)

        def _sig() -> tuple[int, ...]:
            return tuple(p.stat().st_size if p.is_file() else 0 for p in watch_paths)

        def _jsonl_lines() -> int:
            if jsonl_p is None or not jsonl_p.is_file():
                return 0
            return sum(1 for ln in jsonl_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())

        last_sig = _sig()
        last_emit_t = t0
        _emit_hb(hb_path, phase, progress=_jsonl_lines(), bytes=sum(last_sig), pid=proc.pid)
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if (now - t0) >= timeout_s:
                    proc.kill()
                    proc.wait(timeout=10)
                    return f"TIMEOUT_{timeout_s}S"
                cur_sig = _sig()
                if cur_sig != last_sig and (now - last_emit_t) >= poll_s:
                    _emit_hb(hb_path, phase, progress=_jsonl_lines(), bytes=sum(cur_sig), pid=proc.pid)
                    last_sig = cur_sig
                    last_emit_t = now
                time.sleep(min(poll_s, 0.25))
            cur_sig = _sig()
            if cur_sig != last_sig:
                _emit_hb(hb_path, phase, progress=_jsonl_lines(), bytes=sum(cur_sig), pid=proc.pid)
            return proc.returncode
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
    finally:
        if se_fh is not None:
            se_fh.close()


def download_pinned_file(
    spec: dict[str, Any], dst_dir: Path, *, timeout: int = 900,
    hb_path: Path | None = None, hb_phase: str = "", poll_s: float = 10.0,
) -> dict[str, Any]:
    dst = dst_dir / spec["filename"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['rev']}/{spec['path']}"
    cmd = [
        "curl", "-fSL", "--retry", "3", "--speed-limit", "65536", "--speed-time", "120",
        "-o", str(dst), url,
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    stderr_chunks: list[str] = []

    def _drain_err() -> None:
        assert proc.stderr is not None
        stderr_chunks.append(proc.stderr.read())

    th = threading.Thread(target=_drain_err, daemon=True)
    th.start()
    t0 = time.monotonic()
    last_bytes = 0
    last_emit_t = t0
    if hb_phase:
        _emit_hb(hb_path, f"{hb_phase}:dl", bytes=0, pid=proc.pid)
    timed_out = False
    try:
        while proc.poll() is None:
            now = time.monotonic()
            if (now - t0) >= timeout:
                proc.kill()
                proc.wait(timeout=10)
                timed_out = True
                break
            cur_bytes = dst.stat().st_size if dst.is_file() else 0
            if hb_phase and cur_bytes > last_bytes and (now - last_emit_t) >= poll_s:
                _emit_hb(hb_path, f"{hb_phase}:dl", bytes=cur_bytes, pid=proc.pid)
                last_bytes = cur_bytes
                last_emit_t = now
            time.sleep(min(poll_s, 0.5))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        th.join(timeout=10)
    rc = proc.returncode if proc.returncode is not None else -1
    stderr_tail = ("".join(stderr_chunks))[-240:]
    if timed_out or rc != 0 or not dst.is_file() or dst.stat().st_size == 0:
        dst.unlink(missing_ok=True)
        return {"status": "DOWNLOAD_FAIL", "spec": spec, "rc": "TIMEOUT" if timed_out else rc, "stderr_tail": stderr_tail}
    size_bytes = dst.stat().st_size
    if hb_phase and size_bytes > last_bytes:
        _emit_hb(hb_path, f"{hb_phase}:dl", bytes=size_bytes, pid=proc.pid)
    h = hashlib.sha256()
    hashed = 0
    next_hb = 1024 * 1024 * 1024
    with dst.open("rb") as fh:
        while True:
            buf = fh.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
            hashed += len(buf)
            if hb_phase and hashed >= next_hb:
                _emit_hb(hb_path, f"{hb_phase}:sha256", bytes=hashed)
                next_hb += 1024 * 1024 * 1024
    digest = h.hexdigest()
    size_ok = (size_bytes == spec["size_bytes"])
    exp_sha = spec.get("expected_sha256")
    sha_ok = (digest == exp_sha) if exp_sha else None
    ok = size_ok and (sha_ok is not False)
    return {
        "status": "OK" if ok else "PIN_MISMATCH",
        "path": str(dst), "repo": spec["repo"], "rev": spec["rev"],
        "size_bytes": size_bytes, "expected_size_bytes": spec["size_bytes"], "size_match": size_ok,
        "sha256": digest, "expected_sha256": exp_sha, "sha256_match": sha_ok,
    }


def validate_llama_ref_cache(
    lbin: Path, fp_path: Path, expected_spec: dict[str, Any], *, extra_files: tuple[Path, ...] = (),
) -> bool:
    if not lbin.is_file() or not fp_path.is_file():
        return False
    try:
        fp = json.loads(fp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    for k, v in expected_spec.items():
        if fp.get(k) != v:
            return False
    cur_bin = hashlib.sha256(lbin.read_bytes()).hexdigest()
    if fp.get("bin_sha256") != cur_bin:
        return False
    for ef in extra_files:
        if not ef.is_file():
            return False
        if fp.get(f"file:{ef.name}") != hashlib.sha256(ef.read_bytes()).hexdigest():
            return False
    return True


def build_llama_ref_once(
    work: Path, ggml_dir: Path, hw: dict[str, Any], *, hb_path: Path | None = None,
) -> tuple[Path, Path]:
    llama_src, lbuild = work / "llama_ggml", work / "build_llama_ref"
    lbin, fp_path = Path("/tmp/s1_llama_ref"), Path("/tmp/s1_llama_ref.fp.json")
    isa = hw["cpu_isa"]
    avx512 = "ON" if (isa.get("avx512f") and isa.get("avx512bw") and isa.get("avx512vl")) else "OFF"
    ggml_rev = "unknown"
    rp = subprocess.run(["git", "-C", str(llama_src), "rev-parse", "HEAD"], text=True, capture_output=True, check=False)
    if rp.returncode == 0 and rp.stdout.strip():
        ggml_rev = rp.stdout.strip()
    cuda_so = ggml_dir / "libggml-cuda.so"
    cuda_sha = hashlib.sha256(cuda_so.read_bytes()).hexdigest() if cuda_so.is_file() else "missing"
    spec = {
        "probe_src_sha256": hashlib.sha256(LLAMA_TIMING_PROBE_CPP.encode("utf-8")).hexdigest(),
        "ggml_rev": ggml_rev,
        "compiler": str(hw.get("gxx_version") or "unknown"),
        "avx512": avx512,
        "cuda_so_sha256": cuda_sha,
    }
    if validate_llama_ref_cache(lbin, fp_path, spec):
        return lbin, lbuild / "bin"
    lbin.unlink(missing_ok=True)
    fp_path.unlink(missing_ok=True)
    run_cmd_with_output_hb([
        "cmake", "-S", str(llama_src), "-B", str(lbuild), "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_BACKEND_DL=ON", "-DGGML_CUDA=OFF", "-DGGML_OPENMP=OFF", "-DGGML_NATIVE=OFF",
        f"-DGGML_AVX2={'ON' if isa.get('avx2') else 'OFF'}", f"-DGGML_FMA={'ON' if isa.get('fma') else 'OFF'}",
        f"-DGGML_F16C={'ON' if isa.get('f16c') else 'OFF'}", f"-DGGML_AVX512={avx512}",
        "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_APP=OFF",
    ], hb_path=hb_path, phase="llama_ref_cmake", timeout=300)
    run_cmd_with_output_hb([
        "cmake", "--build", str(lbuild), f"-j{max(1, hw.get('logical_cpus', 2))}", "--target", "llama", "ggml-cpu",
    ], hb_path=hb_path, phase="llama_ref_build", timeout=600)
    shutil.copy2(cuda_so, lbuild / "bin/libggml-cuda.so")
    lsrc = Path("/tmp/s1_llama_ref.cpp")
    lsrc.write_text(LLAMA_TIMING_PROBE_CPP, encoding="utf-8")
    run_cmd_with_output_hb([
        "g++", "-std=c++17", "-O2", f"-I{llama_src / 'include'}", f"-I{llama_src / 'ggml/include'}",
        str(lsrc), f"-L{lbuild / 'bin'}", f"-Wl,-rpath,{lbuild / 'bin'}", "-lllama", "-lggml", "-lggml-base", "-o", str(lbin),
    ], hb_path=hb_path, phase="llama_ref_link", timeout=120)
    lsrc.unlink(missing_ok=True)
    _write_atomic(fp_path, {**spec, "bin_sha256": hashlib.sha256(lbin.read_bytes()).hexdigest()})
    return lbin, lbuild / "bin"


def parse_expert_cache_runtime_stderr(stderr_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in (stderr_text or "").splitlines():
        s = ln.strip()
        if s.startswith("{") and '"expert_cache_runtime"' in s:
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "expert_cache_runtime":
                out.append(obj)
    return out


def parse_split_timers_stderr(stderr_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in (stderr_text or "").splitlines():
        s = ln.strip()
        if s.startswith("{") and '"hybrid_split_timers"' in s:
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "hybrid_split_timers":
                out.append({k: obj.get(k) for k in ("eval_tokens", "moe_hit_launches", "moe_miss_launches", "sync_calls", *S1_BATCH_METRIC_KEYS)})
    return out


def parse_layer_trace_diff(stderr_text: str, *, target_nt: int | None = None) -> dict[str, Any]:
    """Compare L=1 vs L>1 layer_trace stderr records (or per-path) to pinpoint first diverging layer."""
    by_nt: dict[int, dict[int, dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    for ln in (stderr_text or "").splitlines():
        s = ln.strip()
        if s.startswith("{") and '"layer_trace"' in s:
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "layer_trace" and isinstance(obj.get("il"), int) and isinstance(obj.get("nt"), int):
                all_rows.append(obj)
                # Keep latest occurrence per (nt, il) so prompt prefill with n_prompt == target_nt does not shadow L>1 batch trace.
                by_nt.setdefault(obj["nt"], {})[obj["il"]] = obj
    paths_by_nt = {
        str(nt): sorted({str(r.get("path") or "") for r in layers.values()})
        for nt, layers in sorted(by_nt.items())
    }
    nt1 = by_nt.get(1, {})
    cmp_nts = sorted(k for k in by_nt if k > 1)
    cmp_nt: int | None = None
    if target_nt is not None and target_nt in by_nt and target_nt > 1:
        cmp_nt = target_nt
    elif cmp_nts:
        cmp_nt = cmp_nts[0]
    first_div: dict[str, Any] | None = None
    if nt1 and cmp_nt is not None:
        other = by_nt[cmp_nt]
        for il in sorted(set(nt1) & set(other)):
            a, b = nt1[il], other[il]
            l2_diff = abs(float(a.get("out_l2", 0.0)) - float(b.get("out_l2", 0.0)))
            if a.get("topk") != b.get("topk") or l2_diff > 1e-3:
                first_div = {
                    "il": il, "nt_a": 1, "nt_b": cmp_nt, "path_a": a.get("path"), "path_b": b.get("path"),
                    "tok_idx_a": a.get("tok_idx"), "tok_idx_b": b.get("tok_idx"),
                    "topk_a": a.get("topk"), "topk_b": b.get("topk"),
                    "out_l2_a": a.get("out_l2"), "out_l2_b": b.get("out_l2"), "out_l2_abs_diff": round(l2_diff, 8),
                }
                break
    return {
        "trace_rows": len(all_rows), "nts_seen": sorted(by_nt), "compared_nt": cmp_nt,
        "paths_by_nt": paths_by_nt, "first_diverging_layer": first_div,
    }


def verify_hybrid_split_proof(
    timers: list[dict[str, Any]], ec_runtime: list[dict[str, Any]],
    trace_diff: dict[str, Any] | None = None, *, target_nt: int = 5,
) -> dict[str, Any]:
    reasons: list[str] = []
    ec_ok = any(int(r.get("active") or 0) == 1 and int(r.get("hybrid_split_active") or 0) == 1 for r in ec_runtime)
    if not ec_ok:
        reasons.append("expert_cache_runtime missing active=1 hybrid_split_active=1")
    tm_ok = any(
        int(r.get("eval_tokens") or 0) > 0 and (
            int(r.get("batch_calls") or 0) > 0 or
            int(r.get("moe_hit_launches") or 0) > 0 or
            int(r.get("moe_miss_launches") or 0) > 0
        )
        for r in timers
    )
    if not tm_ok:
        reasons.append("hybrid_split_timers missing non-zero execution counters")
    if trace_diff is not None:
        pbn = trace_diff.get("paths_by_nt") or {}
        p1 = pbn.get("1") or []
        pn = pbn.get(str(target_nt)) or []
        if "hybrid_split_tok" not in p1:
            reasons.append("trace nt=1 missing hybrid_split_tok")
        if "hybrid_split_batch" not in pn:
            reasons.append(f"trace nt={target_nt} missing hybrid_split_batch")
        if "monolithic" in p1 or "monolithic" in pn:
            reasons.append("monolithic fallback observed on hybrid_split run")
    return {"proved": not reasons, "ec_active_split": ec_ok, "timers_active": tm_ok, "reasons": reasons}


def parse_s1_rows(rows_path: Path) -> dict[str, Any]:
    if not rows_path.is_file():
        return {"caps_probes": [], "phase_marks": [], "ablation": [], "runs": [], "load_fails": [], "fatals": [], "raw_row_count": 0}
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
        "runs": runs,
        "load_fails": [r for r in rows if r.get("type") == "load_fail"],
        "fatals": [r for r in rows if r.get("type") == "fatal"],
        "raw_row_count": len(rows),
    }
