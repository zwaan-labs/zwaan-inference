#!/usr/bin/env python3
"""Phase D Step 2 Colab SM75 harness: ModernBERT cosine, EC A/B/A, and v2 spec matrix.

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`,
`zero_competitor_claims: true`). `100 tok/s` is a research target only.
Skips olmoe, llama_ref build, and ctx=512/2048/8192 native loop (~12-16 min target).
Streams per-row JSONL and downloads it on every poll so a drop loses zero completed rows.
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
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from colab_z10f_phase_d_bench import PHASE_D_WORKLOADS  # noqa: E402
from colab_z10f_qwen4_probes import check_trunk_layers, run_ec_diag_probes  # noqa: E402
from colab_z10f_qwen4_t4 import (  # noqa: E402
    COLAB_HIGH_RAM_FLAG, QWEN4_SHARDS, _download_shards, _run_z5_metrics, check_preflight_capacity,
)
from colab_z10f_real_models import _sha256_file, _write_atomic  # noqa: E402

RESULT_FILENAME = "phase_d_spec_result.json"
ROWS_FILENAME = "phase_d_spec_rows.jsonl"
LOG_FILENAME = "phase_d_spec.log"

MODERNBERT_PIN: dict[str, Any] = {
    "repo": "ChrisGVE/gte-modernbert-base-Q8_0-GGUF",
    "rev": "635457715e59347f0a2bb90c76ab665c90baca29",
    "filename": "gte-modernbert-base-Q8_0.gguf",
    "size_bytes": 160208064,
    "expected_sha256": "ddae471b78b3380e3e0db99b14ca588428b6592d3df9f6b3d571359087ae8c1f",
}
DFLASH_COMPANION_PIN: dict[str, Any] = {
    "repo": "unsloth/Qwen4-35B-A3B-GGUF",
    "rev": "b068eeccbecff93347583944ec4d42bca763b8ce",
    "filename": "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
    "local_name": "dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
    "max_bytes": 6 * 1024 * 1024 * 1024,
}
ABA_PROBES: tuple[tuple[str, str, int], ...] = (
    ("aba_1_2048", "lfu", 2048),
    ("aba_2_0", "lfu", 0),
    ("aba_3_2048", "lfu", 2048),
)

MODERNBERT_COSINE_PROBE_CPP = r"""#include "zwaan_encode.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static bool run_one(const char * path, int ngl, std::vector<float> & out, int & arch, int & cols,
                    bool & fin, double & norm, const char * tag) {
    auto p = zwaan_encode_default_params(); p.n_gpu_layers = ngl; p.n_threads = 4;
    zwaan_encode_context_t * ctx = nullptr;
    auto st = zwaan_encode_load(path, &p, &ctx);
    if (st != ZWAAN_STATUS_OK || !ctx) {
        std::printf("{\"status\":\"LOAD_FAIL\",\"side\":\"%s\",\"rc\":%d,\"err\":\"%s\"}\n", tag, (int)st, zwaan_encode_last_error_message());
        return false;
    }
    zwaan_encode_info_t info{}; info.struct_size = sizeof(info); info.abi_version = ZWAAN_ENCODE_ABI_VERSION;
    zwaan_encode_get_info(ctx, &info); arch = info.arch;
    zwaan_token_t toks[8] = {101, 102, 103, 104, 105, 106, 107, 108};
    for (int i = 0; i < 8; ++i) toks[i] = std::min(toks[i], std::max(1, info.n_vocab - 1));
    zwaan_encode_input_t inp{sizeof(zwaan_encode_input_t), ZWAAN_ENCODE_ABI_VERSION, toks, 8, nullptr, nullptr, -1, 1, 0};
    zwaan_encode_view_t vw{}; vw.struct_size = sizeof(vw); vw.abi_version = ZWAAN_ENCODE_ABI_VERSION;
    st = zwaan_encode_run(ctx, &inp, &vw);
    if (st != ZWAAN_STATUS_OK || !vw.data) {
        std::printf("{\"status\":\"RUN_FAIL\",\"side\":\"%s\",\"rc\":%d,\"err\":\"%s\"}\n", tag, (int)st, zwaan_encode_last_error_message());
        zwaan_encode_free(ctx); return false;
    }
    cols = vw.n_cols; const int cnt = vw.n_rows * vw.n_cols;
    out.assign(vw.data, vw.data + cnt); fin = (cnt > 0);
    double s2 = 0.0;
    for (int i = 0; i < cnt; ++i) { if (!std::isfinite(out[i])) fin = false; s2 += (double)out[i] * (double)out[i]; }
    norm = std::sqrt(s2); zwaan_encode_free(ctx); return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    std::vector<float> vc, vg; int ac = 0, ag = 0, cc = 0, cg = 0; bool fc = false, fg = false; double nc = 0.0, ng = 0.0;
    if (!run_one(argv[1], 0, vc, ac, cc, fc, nc, "cpu")) return 1;
    if (!run_one(argv[1], 99, vg, ag, cg, fg, ng, "gpu")) return 1;
    if (vc.size() != vg.size() || vc.empty()) {
        std::printf("{\"status\":\"SHAPE_MISMATCH\",\"cpu_len\":%zu,\"gpu_len\":%zu}\n", vc.size(), vg.size()); return 1;
    }
    double dot = 0.0, l2sq = 0.0, max_abs = 0.0; size_t max_idx = 0;
    for (size_t i = 0; i < vc.size(); ++i) {
        const double d = std::fabs((double)vc[i] - (double)vg[i]);
        dot += (double)vc[i] * (double)vg[i]; l2sq += d * d;
        if (d > max_abs) { max_abs = d; max_idx = i; }
    }
    const double cos_sim = (nc > 1e-12 && ng > 1e-12) ? (dot / (nc * ng)) : 0.0;
    std::printf("{\"status\":\"OK\",\"arch_cpu\":%d,\"arch_gpu\":%d,\"dim\":%zu,\"cols\":%d,"
                "\"finite_cpu\":%s,\"finite_gpu\":%s,\"norm_cpu\":%.6f,\"norm_gpu\":%.6f,"
                "\"cosine_sim\":%.8f,\"max_abs\":%.8f,\"max_abs_idx\":%zu,\"l2_diff\":%.8f,"
                "\"cpu_head4\":[%.6f,%.6f,%.6f,%.6f],\"gpu_head4\":[%.6f,%.6f,%.6f,%.6f]}\n",
                ac, ag, vc.size(), cc, fc ? "true" : "false", fg ? "true" : "false", nc, ng,
                cos_sim, max_abs, max_idx, std::sqrt(l2sq),
                vc[0], vc.size() > 1 ? vc[1] : 0.0f, vc.size() > 2 ? vc[2] : 0.0f, vc.size() > 3 ? vc[3] : 0.0f,
                vg[0], vg.size() > 1 ? vg[1] : 0.0f, vg.size() > 2 ? vg[2] : 0.0f, vg.size() > 3 ? vg[3] : 0.0f);
    return 0;
}
"""

PHASE_D_SPEC_SESSION2_CPP = r"""#include "zwaan_engine.h"
#include "zwaan_spec.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

static FILE * g_jf = nullptr;
static void emit_flush(const std::string & line) {
    std::fputs(line.c_str(), stdout); std::fputc('\n', stdout); std::fflush(stdout);
    if (g_jf) { std::fputs(line.c_str(), g_jf); std::fputc('\n', g_jf); std::fflush(g_jf); }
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
static long read_proc_kib(const char * key) {
    std::ifstream f("/proc/self/status"); std::string ln; size_t kl = std::strlen(key);
    while (std::getline(f, ln)) if (ln.compare(0, kl, key) == 0) {
        const char * p = ln.c_str() + kl; while (*p == ' ' || *p == '\t') ++p; return std::strtol(p, nullptr, 10);
    }
    return -1;
}
static std::string fnv1a_hex(const zwaan_token_t * t, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { uint32_t v = (uint32_t)t[i]; for (int b = 0; b < 4; ++b) { h ^= (v >> (b * 8)) & 0xFFu; h *= 1099511628211ULL; } }
    char buf[17]; std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h); return buf;
}
static std::vector<std::pair<int32_t, float>> topk_view(const zwaan_logits_view_t & lv, int k) {
    std::vector<std::pair<int32_t, float>> v;
    if (!lv.data || lv.vocab_size <= 0) return v;
    v.reserve((size_t)lv.vocab_size);
    for (int32_t i = 0; i < lv.vocab_size; ++i) if (std::isfinite(lv.data[i])) v.emplace_back(i, lv.data[i]);
    size_t kk = std::min((size_t)k, v.size());
    std::partial_sort(v.begin(), v.begin() + (std::ptrdiff_t)kk, v.end(),
                      [](const auto & a, const auto & b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    v.resize(kk); return v;
}
static std::string fmt_topk(const std::vector<std::pair<int32_t, float>> & v) {
    std::string s("["); char b[48];
    for (size_t i = 0; i < v.size(); ++i) { std::snprintf(b, sizeof(b), "%s[%d,%.6f]", i ? "," : "", v[i].first, v[i].second); s += b; }
    s.push_back(']'); return s;
}
static void probe_caps_emit(zwaan_context_t * ctx, const char * label, const char * dpath, bool & mtp_ok, bool & df_ok) {
    zwaan_spec_method_caps_t caps[8] = {}; size_t nc = 0;
    const auto st = zwaan_spec_probe_capabilities(ctx, dpath, 0, 0, caps, 8, &nc);
    std::string s = "{\"type\":\"caps\",\"probe\":" + jesc(label) + ",\"draft_path\":" + jesc(dpath ? dpath : "") +
        ",\"rc\":" + std::to_string((int)st) + ",\"count\":" + std::to_string(nc) +
        ",\"err\":" + jesc(zwaan_spec_last_error_message()) + ",\"caps\":[";
    for (size_t i = 0; i < nc; ++i) {
        const auto & c = caps[i];
        if (c.method == ZWAAN_SPEC_METHOD_NATIVE_MTP && c.admitted) mtp_ok = true;
        if (c.method == ZWAAN_SPEC_METHOD_DFLASH2 && c.admitted) df_ok = true;
        if (i) s.push_back(',');
        s += "{\"method\":" + std::to_string(c.method) + ",\"name\":" + jesc(c.name) +
             ",\"admitted\":" + (c.admitted ? "true" : "false") +
             ",\"requires_hidden_capture\":" + (c.requires_hidden_capture ? "true" : "false") +
             ",\"supports_recurrent_target\":" + (c.supports_recurrent_target ? "true" : "false") +
             ",\"requires_own_kv\":" + (c.requires_own_kv ? "true" : "false") +
             ",\"has_d2t\":" + (c.has_d2t ? "true" : "false") +
             ",\"has_pairwise_selector\":" + (c.has_pairwise_selector ? "true" : "false") +
             ",\"parallel_block_size\":" + std::to_string(c.parallel_block_size) +
             ",\"tap_layer_count\":" + std::to_string(c.tap_layer_count) + ",\"tap_layers\":[";
        for (int j = 0; j < std::min(c.tap_layer_count, 8); ++j) s += (j ? "," : "") + std::to_string(c.tap_layers[j]);
        s += "],\"estimated_weight_bytes\":" + std::to_string((unsigned long long)c.estimated_weight_bytes) +
             ",\"estimated_kv_bytes\":" + std::to_string((unsigned long long)c.estimated_kv_bytes) +
             ",\"estimated_scratch_bytes\":" + std::to_string((unsigned long long)c.estimated_scratch_bytes) +
             ",\"reject_reason\":" + jesc(c.reject_reason) + "}";
    }
    emit_flush(s + "]}");
}
static void run_nl_probe(zwaan_model_t * mod, zwaan_context_t * ctx, const std::string & text) {
    zwaan_token_t pbuf[256] = {0}; size_t np = 0;
    if (zwaan_tokenize(mod, text.data(), text.size(), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) {
        emit_flush("{\"type\":\"nl_margin_probe\",\"status\":\"TOKENIZE_FAIL\"}"); return;
    }
    zwaan_context_reset(ctx);
    auto st = zwaan_eval_prefill(ctx, 0, pbuf, np, 0, true);
    zwaan_logits_view_t lv0{}; if (st == ZWAAN_STATUS_OK) st = zwaan_context_get_logits_view(ctx, -1, &lv0);
    auto t0 = topk_view(lv0, 5); const zwaan_token_t tok0 = t0.empty() ? 0 : t0[0].first;
    if (st == ZWAAN_STATUS_OK) st = zwaan_eval_decode(ctx, 0, tok0, (zwaan_pos_t)np, true);
    zwaan_logits_view_t lv1d{}; if (st == ZWAAN_STATUS_OK) st = zwaan_context_get_logits_view(ctx, -1, &lv1d);
    auto td = topk_view(lv1d, 5);
    std::vector<zwaan_token_t> hist(pbuf, pbuf + np); hist.push_back(tok0);
    auto npp = zwaan_spec_ngram_default_params(); npp.enabled = true; npp.max_draft_tokens = 3;
    zwaan_token_t dt[3] = {15, 15, 15}; size_t dl = 0;
    zwaan_spec_ngram_draft(hist.data(), hist.size(), &npp, dt, 3, &dl);
    zwaan_token_t bt[4] = {tok0, dl > 0 ? dt[0] : 15, dl > 1 ? dt[1] : 15, dl > 2 ? dt[2] : 15};
    zwaan_pos_t bp[4] = {(zwaan_pos_t)np, (zwaan_pos_t)(np + 1), (zwaan_pos_t)(np + 2), (zwaan_pos_t)(np + 3)};
    zwaan_seq_id_t bs[4] = {0, 0, 0, 0}; uint8_t bm[4] = {1, 1, 1, 1};
    zwaan_batch_view_t bv{sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, bt, bp, bs, bm, 4};
    zwaan_context_reset(ctx);
    auto stb = zwaan_eval_prefill(ctx, 0, pbuf, np, 0, true);
    if (stb == ZWAAN_STATUS_OK) stb = zwaan_eval_batch(ctx, &bv);
    zwaan_logits_view_t lv1b{}; if (stb == ZWAAN_STATUS_OK) stb = zwaan_context_get_logits_view(ctx, 0, &lv1b);
    auto tb = topk_view(lv1b, 5);
    bool match = (!td.empty() && !tb.empty() && td[0].first == tb[0].first);
    double dm = td.size() >= 2 ? (double)(td[0].second - td[1].second) : 0.0;
    double bmv = tb.size() >= 2 ? (double)(tb[0].second - tb[1].second) : 0.0;
    double t1d = (!td.empty() && !tb.empty()) ? std::fabs((double)(td[0].second - tb[0].second)) : -1.0;
    char hdr[320];
    std::snprintf(hdr, sizeof(hdr),
        "{\"type\":\"nl_margin_probe\",\"status\":\"%s\",\"n_prompt\":%zu,\"tok0\":%d,\"draft_len\":%zu,"
        "\"step1_argmax_match\":%s,\"dec_margin\":%.6f,\"bat_margin\":%.6f,\"top1_logit_abs_diff\":%.6f,\"dec_top5\":",
        (st == ZWAAN_STATUS_OK && stb == ZWAAN_STATUS_OK) ? "OK" : "FAIL", np, tok0, dl, match ? "true" : "false", dm, bmv, t1d);
    emit_flush(std::string(hdr) + fmt_topk(td) + ",\"bat_top5\":" + fmt_topk(tb) + "}");
}
int main(int argc, char ** argv) {
    const char * mp = nullptr; const char * dpath = nullptr; const char * jout = nullptr;
    int ngl = 99, n_ctx = 512, n_thr = 4, max_new = 32, repeats = 3;
    std::vector<std::pair<std::string, std::string>> wls;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) mp = argv[++i];
        else if (!std::strcmp(argv[i], "--draft") && i + 1 < argc) dpath = argv[++i];
        else if (!std::strcmp(argv[i], "--jsonl-out") && i + 1 < argc) jout = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) n_thr = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--wl") && i + 2 < argc) { std::string k = argv[++i]; wls.emplace_back(k, argv[++i]); }
    }
    if (!mp || wls.empty()) return 2;
    if (jout) g_jf = std::fopen(jout, "a");
    auto ep = zwaan_engine_default_params(); ep.quiet_logs = true; zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || !eng) { emit_flush("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); if (g_jf) std::fclose(g_jf); return 1; }
    auto mpar = zwaan_model_default_params(); mpar.n_gpu_layers = ngl; mpar.n_cpu_moe = 99; mpar.load_mode = ZWAAN_LOAD_MODE_MMAP;
    zwaan_model_t * mod = nullptr;
    if (zwaan_model_load(eng, mp, &mpar, &mod) != ZWAAN_STATUS_OK || !mod) { emit_flush("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); zwaan_engine_free(eng); if (g_jf) std::fclose(g_jf); return 1; }
    auto cp = zwaan_context_default_params(); cp.n_ctx = (uint32_t)n_ctx; cp.n_batch = (uint32_t)std::min(n_ctx, 256); cp.n_ubatch = cp.n_batch;
    cp.n_seq_max = 1; cp.n_threads = n_thr; cp.n_threads_batch = std::max(n_thr, 8); cp.kv_offload = (ngl > 0); cp.flash_attn = true;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(mod, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx) { emit_flush("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); zwaan_model_free(mod); zwaan_engine_free(eng); if (g_jf) std::fclose(g_jf); return 1; }
    bool mtp_ok = false, df_ok = false, dummy_df = false, dummy_mtp = false;
    probe_caps_emit(ctx, "null_draft", nullptr, mtp_ok, dummy_df);
    if (dpath && dpath[0]) probe_caps_emit(ctx, "dflash_companion", dpath, dummy_mtp, df_ok);
    struct ArmCfg { const char * name; uint32_t mode; uint32_t forced; bool use_draft; bool req; };
    const ArmCfg arms[] = {
        {"native_off", ZWAAN_SPEC_MODE_OFF, ZWAAN_SPEC_METHOD_NONE, false, true},
        {"ngram_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NGRAM, false, true},
        {"native_mtp_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NATIVE_MTP, false, mtp_ok},
        {"dflash2_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_DFLASH2, true, df_ok},
        {"adaptive_auto", ZWAAN_SPEC_MODE_AUTO, ZWAAN_SPEC_METHOD_NONE, df_ok, true},
    };
    for (const auto & wl : wls) {
        if (wl.first == "natural_language") run_nl_probe(mod, ctx, wl.second);
        zwaan_token_t pbuf[256] = {0}; size_t np = 0;
        if (zwaan_tokenize(mod, wl.second.data(), wl.second.size(), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) {
            emit_flush("{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"status\":\"TOKENIZE_FAIL\"}"); continue;
        }
        for (const auto & arm : arms) {
            if (!arm.req) { emit_flush("{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"arm\":" + jesc(arm.name) + ",\"status\":\"SKIPPED_NOT_ADMITTED\"}"); continue; }
            auto sp = zwaan_spec_session_default_params(); sp.mode = arm.mode; sp.forced_method = arm.forced;
            sp.max_draft_tokens = 4; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
            zwaan_spec_session_t * sess = nullptr; const char * ad = (arm.use_draft && dpath && dpath[0]) ? dpath : nullptr;
            const auto sc = zwaan_spec_session_create(ctx, ad, &sp, &sess);
            if (sc != ZWAAN_STATUS_OK || !sess) {
                emit_flush("{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"arm\":" + jesc(arm.name) +
                    ",\"status\":\"SESSION_CREATE_FAIL\",\"rc\":" + std::to_string((int)sc) + ",\"err\":" + jesc(zwaan_spec_last_error_message()) + "}"); continue;
            }
            for (int rep = 0; rep < repeats; ++rep) {
                zwaan_context_reset(ctx); std::vector<zwaan_token_t> out((size_t)max_new); size_t ng = 0; zwaan_spec_session_stats_t st{};
                long r0 = read_proc_kib("VmRSS:"), s0 = read_proc_kib("VmSwap:");
                const auto grc = zwaan_spec_session_generate(sess, 0, pbuf, np, (size_t)max_new, nullptr, 0, out.data(), out.size(), &ng, &st);
                long r1 = read_proc_kib("VmRSS:"), s1 = read_proc_kib("VmSwap:");
                std::string ln = "{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"arm\":" + jesc(arm.name) +
                    ",\"rep\":" + std::to_string(rep) + ",\"n_prompt\":" + std::to_string(np) + ",\"rc\":" + std::to_string((int)grc) +
                    ",\"err\":" + jesc(zwaan_spec_last_error_message()) + ",\"n_generated\":" + std::to_string(ng) +
                    ",\"tokens_fnv1a\":" + jesc(((grc == ZWAAN_STATUS_OK && ng > 0) ? fnv1a_hex(out.data(), ng) : "").c_str()) + ",\"tokens\":[";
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
                emit_flush(ln + tail);
            }
            zwaan_spec_session_free(sess);
        }
    }
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); if (g_jf) std::fclose(g_jf); return 0;
}
"""


def _curl_download(url: str, dst: Path, *, max_bytes: int | None = None, timeout: int = 240) -> dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if max_bytes is not None:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "zwaan-phase-d-spec/1"}), timeout=20) as r:
                cl = int(r.headers.get("Content-Length") or 0)
            if cl > max_bytes:
                return {"status": "SKIPPED_TOO_LARGE", "content_length": cl, "max_bytes": max_bytes}
        except Exception:
            pass
    p = subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(dst), url], text=True, errors="replace", capture_output=True, timeout=timeout, check=False)
    if p.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        dst.unlink(missing_ok=True)
        return {"status": "DOWNLOAD_FAIL", "rc": p.returncode, "stderr_tail": (p.stderr or "")[-240:]}
    return {"status": "OK", "size_bytes": dst.stat().st_size, "sha256": _sha256_file(dst), "url": url}


def _link_ext_bin(work: Path, bdir: Path, ggml_dir: Path, src_text: str, stem: str) -> Path:
    psrc, pbin = Path(f"/tmp/{stem}.cpp"), Path(f"/tmp/{stem}")
    psrc.write_text(src_text, encoding="utf-8")
    subprocess.check_call([
        "g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(psrc),
        f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
        "-lzwaan_native_ext", "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(pbin),
    ], timeout=120)
    return pbin


def _run_2a_modernbert(work: Path, bdir: Path, ggml_dir: Path, zenv: dict[str, str]) -> dict[str, Any]:
    pin = MODERNBERT_PIN
    dst = work / "models_2a" / pin["filename"]
    dl = _curl_download(f"https://huggingface.co/{pin['repo']}/resolve/{pin['rev']}/{pin['filename']}", dst)
    if dl["status"] != "OK":
        return {"status": "DOWNLOAD_FAIL", "dl": dl}
    dl["sha256_match"] = (dl["sha256"] == pin["expected_sha256"])
    pbin = None
    try:
        pbin = _link_ext_bin(work, bdir, ggml_dir, MODERNBERT_COSINE_PROBE_CPP, "pd2_mb_cos")
        rp = subprocess.run([str(pbin), str(dst)], env=zenv, text=True, errors="replace", capture_output=True, timeout=180, check=False)
        lines = [ln for ln in (rp.stdout or "").splitlines() if ln.strip().startswith("{")]
        payload = json.loads(lines[-1]) if lines else {"status": "NO_JSON"}
        return {**payload, "exit_code": rp.returncode, "dl": dl, "stderr_tail": (rp.stderr or "")[-240:] if rp.returncode != 0 else ""}
    finally:
        Path("/tmp/pd2_mb_cos.cpp").unlink(missing_ok=True)
        if pbin is not None: pbin.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)


def _run_2b_aba(binary: Path, zenv: dict[str, str], model_p: Path, *, threads: int) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    extra: list[dict[str, Any]] = []
    trunk: dict[str, Any] | None = None

    def _wrapped(*a: Any, **kw: Any) -> dict[str, Any]:
        nonlocal trunk
        rec = _run_z5_metrics(*a, **kw)
        tr = rec["trials"][-1] if rec.get("trials") else {}
        extra.append({k: tr.get(k) for k in ("majflt", "minflt", "repack_fadv_mib", "repack_fadv_evicted_tensors", "repack_fadv_skipped_tensors", "repack_native_q40_tensors", "repack_native_q4k_tensors", "rss_mib", "hwm_mib", "swap_proc_mib")})
        if tr and trunk is None: trunk = check_trunk_layers(tr)
        return rec

    rows = run_ec_diag_probes(binary, zenv, model_p, threads=threads, run_z5=_wrapped, probes=ABA_PROBES)
    for row, ex in zip(rows, extra): row["loader_faults"] = ex
    return rows, trunk


def _parse_rows(rows_path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in rows_path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("{")]
    caps = [r for r in rows if r.get("type") == "caps"]
    nl_probe = next((r for r in rows if r.get("type") == "nl_margin_probe"), None)
    runs = [r for r in rows if r.get("type") == "run"]
    nat_ref = {r["workload"]: r.get("tokens") for r in runs if r.get("arm") == "native_off" and r.get("rep") == 0 and r.get("rc") == 0}
    for r in runs:
        ref = nat_ref.get(r.get("workload"))
        r["greedy_token_exact_vs_native"] = (r.get("tokens") == ref) if (ref is not None and r.get("rc") == 0) else None
    return {"caps_probes": caps, "nl_margin_probe": nl_probe, "runs": runs, "raw_row_count": len(rows)}


def _run_2c_spec(work: Path, bdir: Path, ggml_dir: Path, model_p: Path, draft_p: Path | None, zenv: dict[str, str], *, threads: int) -> dict[str, Any]:
    rows_path, stderr_path = work / ROWS_FILENAME, work / "spec_2c_stderr.log"
    rows_path.unlink(missing_ok=True)
    pbin = None
    try:
        pbin = _link_ext_bin(work, bdir, ggml_dir, PHASE_D_SPEC_SESSION2_CPP, "pd2_spec")
        cmd = [str(pbin), "--model", str(model_p), "--jsonl-out", str(rows_path), "--ngl", "99", "--ctx", "512", "--threads", str(threads), "--max-new", "32", "--repeats", "3"]
        if draft_p is not None and draft_p.is_file(): cmd.extend(["--draft", str(draft_p)])
        for k, txt in PHASE_D_WORKLOADS.items(): cmd.extend(["--wl", k, txt])
        run_env = {**zenv, "ZWAAN_CPU_REPACK": "native"}
        stop_ev = threading.Event()

        def _hb_tail() -> None:
            while not stop_ev.wait(10.0):
                n_ln = sum(1 for ln in rows_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()) if rows_path.is_file() else 0
                _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"sec_2c_spec_rows_{n_ln}", "alive": True})

        th = threading.Thread(target=_hb_tail, daemon=True); th.start()
        try:
            with stderr_path.open("w", encoding="utf-8") as se:
                rp = subprocess.run(cmd, env=run_env, stdout=subprocess.DEVNULL, stderr=se, timeout=780, check=False)
        finally:
            stop_ev.set(); th.join(timeout=5.0)
        parsed = _parse_rows(rows_path) if rows_path.is_file() else {"caps_probes": [], "nl_margin_probe": None, "runs": [], "raw_row_count": 0}
        err_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-400:] if stderr_path.is_file() else ""
        return {"status": "OK" if (rp.returncode == 0 and parsed["caps_probes"] and parsed["runs"]) else "PARTIAL",
                "exit_code": rp.returncode, "stderr_tail": err_tail if rp.returncode != 0 else "", **parsed}
    except Exception as exc:
        parsed = _parse_rows(rows_path) if rows_path.is_file() else {"caps_probes": [], "nl_margin_probe": None, "runs": [], "raw_row_count": 0}
        return {"status": "FAIL", "error": str(exc), **parsed}
    finally:
        Path("/tmp/pd2_spec.cpp").unlink(missing_ok=True)
        if pbin is not None: pbin.unlink(missing_ok=True)


def _remote_phase_d_spec(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve(); os.environ["Z10B_REMOTE_DIR"] = str(work); sys.path.insert(0, str(work))
    out_path = work / RESULT_FILENAME
    try:
        import colab_z10b_worker as zw  # type: ignore

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "preflight", "alive": True})
        hw = zw._discover_hw(); cap_ok, cap_info = check_preflight_capacity(hw)
        res: dict[str, Any] = {
            "schema_version": "zwaan.z10f.phase_d_spec.v1",
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False, "zero_competitor_claims": True,
            "hw": hw, "preflight_capacity": cap_info, "sec_2a_modernbert_cosine": None, "sec_2b_ec_aba": [],
            "trunk_layers_check": None, "shards_meta": None, "dflash_companion_dl": None,
            "sec_2c_spec_matrix": None, "status": "BLOCKED" if not cap_ok else "IN_PROGRESS",
        }
        _write_atomic(out_path, res)
        if not cap_ok:
            _write_atomic(work / "closure_done.json", {"rc": 2, "status": "BLOCKED", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 2, "alive": False}); return 2

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "c0_build", "alive": True})
        c0 = zw._stage_c0(expected_cand_sha=args.expected_cand_sha)
        if c0.get("status") != "PASS":
            res["status"] = "FAIL"; _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "phase": "c0", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False}); return 1

        bdir, ggml_dir = work / "build_cand", work / "ggml_backend"
        subprocess.check_call(["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", "zwaan_native_ext"], timeout=600)
        zenv, binary, thr = zw._run_env(bdir, ggml_dir), bdir / "z5_native_bench", max(1, (os.cpu_count() or 4) // 2)

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_2a_modernbert_cosine", "alive": True})
        res["sec_2a_modernbert_cosine"] = _run_2a_modernbert(work, bdir, ggml_dir, zenv); _write_atomic(out_path, res)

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

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_2b_ec_aba", "alive": True})
        res["sec_2b_ec_aba"], res["trunk_layers_check"] = _run_2b_aba(binary, zenv, model_p, threads=thr); _write_atomic(out_path, res)

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_2c_spec_matrix", "alive": True})
        res["sec_2c_spec_matrix"] = _run_2c_spec(work, bdir, ggml_dir, model_p, draft_p, zenv, threads=thr); _write_atomic(out_path, res)

        shutil.rmtree(work / "models/qwen4", ignore_errors=True); shutil.rmtree(work / "models/draft", ignore_errors=True)
        all_aba = len(res["sec_2b_ec_aba"]) == 3 and all(r.get("status") == "OK" for r in res["sec_2b_ec_aba"])
        res["status"] = "PASS" if ((res["sec_2a_modernbert_cosine"] or {}).get("status") == "OK" and all_aba and (res["sec_2c_spec_matrix"] or {}).get("status") == "OK") else "PARTIAL"
        _write_atomic(out_path, res); rc = 0 if res["status"] == "PASS" else 1
        _write_atomic(work / "closure_done.json", {"rc": rc, "status": res["status"], "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False}); return rc
    except Exception as exc:
        _write_atomic(work / "closure_done.json", {"rc": 1, "mode": "phase_d_spec_exception", "error": str(exc), "alive": False})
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
        with tempfile.TemporaryDirectory(prefix="z10f_pds_") as td:
            mk = Path(td) / "mk.py"; mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for fn in ("colab_z10b_worker.py", "colab_z10f_real_models.py", "colab_z10f_ref_parity.py",
                       "colab_z10f_wave3.py", "colab_z10f_qwen4_probes.py", "colab_z10f_qwen4_t4.py",
                       "colab_z10f_phase_d_bench.py", "colab_z10f_phase_d_spec.py"):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(SCRIPT_DIR / fn), f"/content/z10b/{fn}")
            for lp, rp in ((cand_tar, "/content/z10b/src_cand.tar.gz"), (base_tar, "/content/z10b/src_base.tar.gz"), (src_meta_p, "/content/z10b/src_meta.json")):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_phase_d_spec.py", "--remote-phase-d-spec", "--work-dir", "/content/z10b", "--expected-cand-sha", cand_sha]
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
            if (time.monotonic() - last_prog) > 600: outcome, err_msg = "HEARTBEAT_STALL", "hb stalled >600s"; break
        else:
            outcome, err_msg = "TIMEOUT", f"exceeded max_wait_s={args.max_wait_s}"
    except Exception as exc:
        outcome, err_msg = "INFRASTRUCTURE_ERROR", str(exc)
    finally:
        if started:
            for rname in ("closure_done.json", RESULT_FILENAME, ROWS_FILENAME, "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log", LOG_FILENAME, "spec_2c_stderr.log"):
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
    assert len(QWEN4_SHARDS) == 2 and [p[2] for p in ABA_PROBES] == [2048, 0, 2048]
    assert set(PHASE_D_WORKLOADS) == {"code", "repetitive_text", "natural_language", "reasoning", "editing"}
    for sym in ("cosine_sim", "max_abs", "l2_diff", "zwaan_encode_run"): assert sym in MODERNBERT_COSINE_PROBE_CPP
    for sym in ("zwaan_spec_probe_capabilities", "ZWAAN_SPEC_METHOD_DFLASH2", "ZWAAN_SPEC_METHOD_NATIVE_MTP", "dflash2_force", "native_mtp_force", "nl_margin_probe", "g_jf", "dflash_companion"):
        assert sym in PHASE_D_SPEC_SESSION2_CPP
    print(f"colab_z10f_phase_d_spec self-test PASS (workloads={len(PHASE_D_WORKLOADS)}, aba={len(ABA_PROBES)})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--remote-phase-d-spec", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-phase-d-spec-out"))
    p.add_argument("--session", default="zwaan-z10f-phase-d-spec-sm75")
    p.add_argument("--gpu", default="T4")
    p.add_argument("--poll-s", type=int, default=15)
    p.add_argument("--max-wait-s", type=int, default=1800)
    args = p.parse_args()
    if args.self_test: return _self_test()
    if args.remote_phase_d_spec: return _remote_phase_d_spec(args)
    if args.host_launch: return _host_launch(args)
    p.error("specify --self-test, --remote-phase-d-spec, or --host-launch"); return 2


if __name__ == "__main__":
    raise SystemExit(main())
