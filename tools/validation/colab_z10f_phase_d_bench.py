#!/usr/bin/env python3
"""Phase D Step 1 Colab SM75 harness: Competitive native + v2 speculative benchmark.

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`,
`zero_competitor_claims: true`). `100 tok/s` is a research target only.
Reuses helpers from `colab_z10b_worker.py`, `colab_z10f_qwen4_probes.py`,
`colab_z10f_qwen4_t4.py`, `colab_z10f_real_models.py`, and `colab_z10f_wave3.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from colab_z10f_qwen4_probes import (  # noqa: E402
    LLAMA_TIMING_PROBE_CPP, STAGE2_WORKLOADS, check_trunk_layers, run_ec_diag_probes, summarize_expert_load,
)
from colab_z10f_qwen4_t4 import (  # noqa: E402
    COLAB_HIGH_RAM_FLAG, QWEN4_SHARDS, _download_shards, _pick_r3_slots,
    _run_llama_ref_row, _run_z5_metrics, check_preflight_capacity,
)
from colab_z10f_real_models import (  # noqa: E402
    REAL_MODELS_MANIFEST, _download_model, _sha256_file, _strip_tokens, _write_atomic,
)

RESULT_FILENAME = "phase_d_result.json"
LOG_FILENAME = "phase_d.log"

PHASE_D_WORKLOADS: dict[str, str] = {
    **STAGE2_WORKLOADS,
    "editing": "Rewrite the following function to reject negative inputs:\ndef sqrt_pos(x):\n    return x ** 0.5\n\ndef sqrt_pos(x):\n",
}

HF_MODERNBERT_CANDIDATES: tuple[str, ...] = (
    "ChrisGVE/gte-modernbert-base-Q8_0-GGUF",
    "keisuke-miyako/modernbert-embed-base-gguf",
)

HF_COMPANION_QUERIES: tuple[tuple[str, str], ...] = (
    ("dflash2_repo", "https://huggingface.co/api/models/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF"),
    ("qwen4_repo", "https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF"),
    ("eagle3_search", "https://huggingface.co/api/models?search=eagle3+gguf&limit=10"),
    ("gemma4_asst_search", "https://huggingface.co/api/models?search=gemma4+assistant+gguf&limit=10"),
    ("qwen4_ple_search", "https://huggingface.co/api/models?search=qwen4+ple+gguf&limit=10"),
    ("modernbert_search", "https://huggingface.co/api/models?search=modernbert+gguf&limit=10"),
)

PHASE_D_SPEC_PROBE_CPP = r"""#include "zwaan_engine.h"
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

static void print_json_str(const char * s) {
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

static long read_proc_kib(const char * key) {
    std::ifstream f("/proc/self/status");
    std::string ln;
    const size_t klen = std::strlen(key);
    while (std::getline(f, ln)) {
        if (ln.compare(0, klen, key) == 0) {
            const char * p = ln.c_str() + klen;
            while (*p == ' ' || *p == '\t') ++p;
            return std::strtol(p, nullptr, 10);
        }
    }
    return -1;
}

static std::string fnv1a_hex(const zwaan_token_t * t, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = static_cast<uint32_t>(t[i]);
        for (int b = 0; b < 4; ++b) { h ^= (v >> (b * 8)) & 0xFFu; h *= 1099511628211ULL; }
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

static std::vector<std::pair<int32_t, float>> topk_from_view(const zwaan_logits_view_t & lv, int k) {
    std::vector<std::pair<int32_t, float>> v;
    if (!lv.data || lv.vocab_size <= 0) return v;
    v.reserve(static_cast<size_t>(lv.vocab_size));
    for (int32_t i = 0; i < lv.vocab_size; ++i) {
        if (std::isfinite(lv.data[i])) v.emplace_back(i, lv.data[i]);
    }
    const size_t kk = std::min(static_cast<size_t>(k), v.size());
    std::partial_sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(kk), v.end(),
                      [](const auto & a, const auto & b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    v.resize(kk);
    return v;
}

static void print_topk_json(const std::vector<std::pair<int32_t, float>> & v) {
    std::putchar('[');
    for (size_t i = 0; i < v.size(); ++i) std::printf("%s[%d,%.6f]", i ? "," : "", v[i].first, v[i].second);
    std::putchar(']');
}

static void run_nl_logit_probe(zwaan_model_t * mod, zwaan_context_t * ctx, const std::string & text) {
    zwaan_token_t pbuf[256] = {0};
    size_t n_prompt = 0;
    if (zwaan_tokenize(mod, text.data(), text.size(), true, false, pbuf, 256, &n_prompt) != ZWAAN_STATUS_OK || n_prompt == 0) {
        std::printf("{\"type\":\"nl_margin_probe\",\"status\":\"TOKENIZE_FAIL\"}\n");
        std::fflush(stdout);
        return;
    }
    zwaan_context_reset(ctx);
    auto st = zwaan_eval_prefill(ctx, 0, pbuf, n_prompt, 0, true);
    zwaan_logits_view_t lv0{};
    if (st == ZWAAN_STATUS_OK) st = zwaan_context_get_logits_view(ctx, -1, &lv0);
    auto t0 = topk_from_view(lv0, 5);
    const zwaan_token_t tok0 = t0.empty() ? 0 : t0[0].first;
    if (st == ZWAAN_STATUS_OK) st = zwaan_eval_decode(ctx, 0, tok0, static_cast<zwaan_pos_t>(n_prompt), true);
    zwaan_logits_view_t lv1d{};
    if (st == ZWAAN_STATUS_OK) st = zwaan_context_get_logits_view(ctx, -1, &lv1d);
    auto top_dec = topk_from_view(lv1d, 5);

    std::vector<zwaan_token_t> hist(pbuf, pbuf + n_prompt);
    hist.push_back(tok0);
    zwaan_spec_ngram_params_t np = zwaan_spec_ngram_default_params();
    np.enabled = true; np.max_draft_tokens = 3;
    zwaan_token_t dtoks[3] = {15, 15, 15};
    size_t dlen = 0;
    zwaan_spec_ngram_draft(hist.data(), hist.size(), &np, dtoks, 3, &dlen);
    zwaan_token_t btoks[4] = {tok0, dlen > 0 ? dtoks[0] : 15, dlen > 1 ? dtoks[1] : 15, dlen > 2 ? dtoks[2] : 15};
    zwaan_pos_t bpos[4] = {static_cast<zwaan_pos_t>(n_prompt), static_cast<zwaan_pos_t>(n_prompt + 1),
                           static_cast<zwaan_pos_t>(n_prompt + 2), static_cast<zwaan_pos_t>(n_prompt + 3)};
    zwaan_seq_id_t bsids[4] = {0, 0, 0, 0};
    uint8_t bmask[4] = {1, 1, 1, 1};
    zwaan_batch_view_t bv{sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, btoks, bpos, bsids, bmask, 4};

    zwaan_context_reset(ctx);
    auto stb = zwaan_eval_prefill(ctx, 0, pbuf, n_prompt, 0, true);
    if (stb == ZWAAN_STATUS_OK) stb = zwaan_eval_batch(ctx, &bv);
    zwaan_logits_view_t lv1b{};
    if (stb == ZWAAN_STATUS_OK) stb = zwaan_context_get_logits_view(ctx, 0, &lv1b);
    auto top_bat = topk_from_view(lv1b, 5);

    const bool match = (!top_dec.empty() && !top_bat.empty() && top_dec[0].first == top_bat[0].first);
    const double d_margin = top_dec.size() >= 2 ? static_cast<double>(top_dec[0].second - top_dec[1].second) : 0.0;
    const double b_margin = top_bat.size() >= 2 ? static_cast<double>(top_bat[0].second - top_bat[1].second) : 0.0;
    const double top1_diff = (!top_dec.empty() && !top_bat.empty()) ? std::fabs(static_cast<double>(top_dec[0].second - top_bat[0].second)) : -1.0;
    std::printf("{\"type\":\"nl_margin_probe\",\"status\":\"%s\",\"n_prompt\":%zu,\"tok0\":%d,\"draft_len\":%zu,"
                "\"step1_argmax_match\":%s,\"dec_margin\":%.6f,\"bat_margin\":%.6f,\"top1_logit_abs_diff\":%.6f,\"dec_top5\":",
                (st == ZWAAN_STATUS_OK && stb == ZWAAN_STATUS_OK) ? "OK" : "FAIL",
                n_prompt, tok0, dlen, match ? "true" : "false", d_margin, b_margin, top1_diff);
    print_topk_json(top_dec);
    std::printf(",\"bat_top5\":");
    print_topk_json(top_bat);
    std::printf("}\n");
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    const char * mp = nullptr;
    int ngl = 99, n_ctx = 512, n_thr = 4, max_new = 32, repeats = 3;
    bool cpu_moe = true;
    std::vector<std::pair<std::string, std::string>> wls;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) mp = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) n_thr = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--wl") && i + 2 < argc) { std::string k = argv[++i]; std::string v = argv[++i]; wls.emplace_back(k, v); }
    }
    if (!mp || wls.empty()) return 2;

    zwaan_engine_params_t ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || !eng) {
        std::printf("{\"type\":\"fatal\",\"err\":"); print_json_str(zwaan_last_error_message()); std::printf("}\n"); return 1;
    }
    zwaan_model_params_t mpar = zwaan_model_default_params();
    mpar.n_gpu_layers = ngl; mpar.n_cpu_moe = cpu_moe ? 99 : -1; mpar.load_mode = ZWAAN_LOAD_MODE_MMAP;
    zwaan_model_t * mod = nullptr;
    if (zwaan_model_load(eng, mp, &mpar, &mod) != ZWAAN_STATUS_OK || !mod) {
        std::printf("{\"type\":\"fatal\",\"err\":"); print_json_str(zwaan_last_error_message()); std::printf("}\n");
        zwaan_engine_free(eng); return 1;
    }
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(n_ctx); cp.n_batch = static_cast<uint32_t>(std::min(n_ctx, 256));
    cp.n_ubatch = cp.n_batch; cp.n_seq_max = 1; cp.n_threads = n_thr;
    cp.n_threads_batch = std::max(n_thr, 8); cp.kv_offload = (ngl > 0); cp.flash_attn = true;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(mod, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx) {
        std::printf("{\"type\":\"fatal\",\"err\":"); print_json_str(zwaan_last_error_message()); std::printf("}\n");
        zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }

    zwaan_spec_method_caps_t caps[8] = {};
    size_t n_caps = 0;
    const zwaan_status_t cst = zwaan_spec_probe_capabilities(ctx, nullptr, 0, 0, caps, 8, &n_caps);
    std::printf("{\"type\":\"caps\",\"rc\":%d,\"count\":%zu,\"err\":", static_cast<int>(cst), n_caps);
    print_json_str(zwaan_spec_last_error_message());
    std::printf(",\"caps\":[");
    for (size_t i = 0; i < n_caps; ++i) {
        const auto & c = caps[i];
        std::printf("%s{\"method\":%u,\"name\":", i ? "," : "", c.method);
        print_json_str(c.name);
        std::printf(",\"admitted\":%s,\"requires_hidden_capture\":%s,\"supports_recurrent_target\":%s,"
                    "\"requires_own_kv\":%s,\"tap_layer_count\":%d,\"tap_layers\":[",
                    c.admitted ? "true" : "false", c.requires_hidden_capture ? "true" : "false",
                    c.supports_recurrent_target ? "true" : "false", c.requires_own_kv ? "true" : "false", c.tap_layer_count);
        for (int j = 0; j < std::min(c.tap_layer_count, 8); ++j) std::printf("%s%d", j ? "," : "", c.tap_layers[j]);
        std::printf("],\"estimated_weight_bytes\":%llu,\"estimated_kv_bytes\":%llu,\"estimated_scratch_bytes\":%llu,\"reject_reason\":",
                    static_cast<unsigned long long>(c.estimated_weight_bytes),
                    static_cast<unsigned long long>(c.estimated_kv_bytes),
                    static_cast<unsigned long long>(c.estimated_scratch_bytes));
        print_json_str(c.reject_reason);
        std::putchar('}');
    }
    std::printf("]}\n");
    std::fflush(stdout);

    struct ArmCfg { const char * name; uint32_t mode; uint32_t forced; };
    const ArmCfg arms[] = {
        {"native_off", ZWAAN_SPEC_MODE_OFF, ZWAAN_SPEC_METHOD_NONE},
        {"ngram_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NGRAM},
        {"native_mtp_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NATIVE_MTP},
        {"adaptive_auto", ZWAAN_SPEC_MODE_AUTO, ZWAAN_SPEC_METHOD_NONE},
    };

    for (const auto & wl : wls) {
        if (wl.first == "natural_language") run_nl_logit_probe(mod, ctx, wl.second);
        zwaan_token_t pbuf[256] = {0}; size_t n_prompt = 0;
        const zwaan_status_t tst = zwaan_tokenize(mod, wl.second.data(), wl.second.size(), true, false, pbuf, 256, &n_prompt);
        if (tst != ZWAAN_STATUS_OK || n_prompt == 0) {
            std::printf("{\"type\":\"run\",\"workload\":\"%s\",\"status\":\"TOKENIZE_FAIL\",\"rc\":%d}\n", wl.first.c_str(), static_cast<int>(tst));
            std::fflush(stdout); continue;
        }
        for (const auto & arm : arms) {
            zwaan_spec_session_params_t sp = zwaan_spec_session_default_params();
            sp.mode = arm.mode; sp.forced_method = arm.forced; sp.max_draft_tokens = 4;
            sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
            zwaan_spec_session_t * sess = nullptr;
            const zwaan_status_t sc = zwaan_spec_session_create(ctx, nullptr, &sp, &sess);
            if (sc != ZWAAN_STATUS_OK || !sess) {
                std::printf("{\"type\":\"run\",\"workload\":\"%s\",\"arm\":\"%s\",\"status\":\"SESSION_CREATE_FAIL\",\"rc\":%d,\"err\":",
                            wl.first.c_str(), arm.name, static_cast<int>(sc));
                print_json_str(zwaan_spec_last_error_message()); std::printf("}\n"); std::fflush(stdout); continue;
            }
            for (int rep = 0; rep < repeats; ++rep) {
                zwaan_context_reset(ctx);
                std::vector<zwaan_token_t> out(static_cast<size_t>(max_new));
                size_t n_gen = 0; zwaan_spec_session_stats_t st{};
                const long rss0 = read_proc_kib("VmRSS:"), sw0 = read_proc_kib("VmSwap:");
                const zwaan_status_t grc = zwaan_spec_session_generate(sess, 0, pbuf, n_prompt, static_cast<size_t>(max_new),
                                                                       nullptr, 0, out.data(), out.size(), &n_gen, &st);
                const long rss1 = read_proc_kib("VmRSS:"), sw1 = read_proc_kib("VmSwap:");
                const std::string hx = (grc == ZWAAN_STATUS_OK && n_gen > 0) ? fnv1a_hex(out.data(), n_gen) : "";
                std::printf("{\"type\":\"run\",\"workload\":\"%s\",\"arm\":\"%s\",\"rep\":%d,\"n_prompt\":%zu,\"rc\":%d,\"err\":",
                            wl.first.c_str(), arm.name, rep, n_prompt, static_cast<int>(grc));
                print_json_str(zwaan_spec_last_error_message());
                std::printf(",\"n_generated\":%zu,\"tokens_fnv1a\":\"%s\",\"tokens\":[", n_gen, hx.c_str());
                for (size_t k = 0; k < n_gen; ++k) std::printf("%s%d", k ? "," : "", out[k]);
                std::printf("],\"active_method\":%u,\"active_k\":%d,\"output_tokens\":%llu,\"draft_proposals\":%llu,"
                            "\"draft_accepted\":%llu,\"verify_steps\":%llu,\"rollback_calls\":%llu,"
                            "\"fallback_events\":%llu,\"method_switches\":%llu,\"composition_hits\":%llu,"
                            "\"draft_us\":%llu,\"verify_us\":%llu,\"rollback_us\":%llu,\"xfer_us\":%llu,\"total_us\":%llu,"
                            "\"acceptance_rate\":%.6f,\"committed_tok_s\":%.3f,\"native_baseline_tok_s\":%.3f,"
                            "\"pool_hits\":%llu,\"pool_allocs\":%llu,\"rss_kib_before\":%ld,\"rss_kib_after\":%ld,"
                            "\"swap_kib_before\":%ld,\"swap_kib_after\":%ld}\n",
                            st.active_method, st.active_k,
                            static_cast<unsigned long long>(st.output_tokens),
                            static_cast<unsigned long long>(st.draft_proposals),
                            static_cast<unsigned long long>(st.draft_accepted),
                            static_cast<unsigned long long>(st.verify_steps),
                            static_cast<unsigned long long>(st.rollback_calls),
                            static_cast<unsigned long long>(st.fallback_events),
                            static_cast<unsigned long long>(st.method_switches),
                            static_cast<unsigned long long>(st.composition_hits),
                            static_cast<unsigned long long>(st.draft_us),
                            static_cast<unsigned long long>(st.verify_us),
                            static_cast<unsigned long long>(st.rollback_us),
                            static_cast<unsigned long long>(st.xfer_us),
                            static_cast<unsigned long long>(st.total_us),
                            st.acceptance_rate, st.committed_tok_s, st.native_baseline_tok_s,
                            static_cast<unsigned long long>(st.pool_hits),
                            static_cast<unsigned long long>(st.pool_allocs),
                            rss0, rss1, sw0, sw1);
                std::fflush(stdout);
            }
            zwaan_spec_session_free(sess);
        }
    }
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    return 0;
}
"""


def _hf_get_json(url: str, timeout: int = 15) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "zwaan-phase-d-probe/1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8", errors="replace"))
        return {"http": 200, "data": body}
    except urllib.error.HTTPError as exc:
        return {"http": exc.code, "error": str(exc)}
    except Exception as exc:
        return {"http": -1, "error": str(exc)}


def _probe_hf_companions() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, url in HF_COMPANION_QUERIES:
        r = _hf_get_json(url)
        if r.get("http") != 200:
            out[label] = {"url": url, "http": r.get("http"), "error": r.get("error")}
            continue
        data = r["data"]
        if isinstance(data, list):
            out[label] = {"url": url, "http": 200, "matches": [
                {"id": m.get("id"), "gated": m.get("gated"), "downloads": m.get("downloads")} for m in data[:10]
            ]}
        else:
            sibs = [s.get("rfilename") for s in (data.get("siblings") or []) if str(s.get("rfilename", "")).endswith(".gguf")]
            out[label] = {"url": url, "http": 200, "id": data.get("id"), "sha": data.get("sha"),
                          "gated": data.get("gated"), "gguf_files": sibs[:20]}
    return out


def _pick_and_test_modernbert(ebin: Path, zenv: dict[str, str], models_dir: Path) -> dict[str, Any]:
    from colab_z10f_ref_parity import _run_probe  # noqa: E402
    from colab_z10f_wave3 import WAVE3_EXTRA_MANIFEST  # noqa: E402

    res: dict[str, Any] = {"cstr_negative": None, "upstream_probe": [], "tested": None}
    c_entry = WAVE3_EXTRA_MANIFEST["modernbert"]
    mp, dl = _download_model(c_entry, models_dir)
    if mp is not None:
        res["cstr_negative"] = {"dl": dl, "cpu": _run_probe([str(ebin), "--kind", "encode", "--model", str(mp), "--ngl", "0"], zenv, timeout=180)}
        mp.unlink(missing_ok=True)
    for repo in HF_MODERNBERT_CANDIDATES:
        info = _hf_get_json(f"https://huggingface.co/api/models/{repo}")
        rec: dict[str, Any] = {"repo": repo, "http": info.get("http")}
        if info.get("http") == 200:
            data = info["data"]
            rec["gated"], rec["sha"] = data.get("gated"), data.get("sha")
            ggufs = [s["rfilename"] for s in (data.get("siblings") or []) if str(s.get("rfilename", "")).endswith(".gguf")]
            rec["ggufs"] = ggufs[:8]
            if not data.get("gated") and ggufs and res["tested"] is None and data.get("sha"):
                fn = next((g for g in ggufs if "q8_0" in g.lower() or "f16" in g.lower()), ggufs[0])
                dst = models_dir / fn
                url = f"https://huggingface.co/{repo}/resolve/{data['sha']}/{fn}"
                models_dir.mkdir(parents=True, exist_ok=True)
                p = subprocess.run(["curl", "-fSL", "--retry", "2", "-o", str(dst), url], text=True, errors="replace", capture_output=True, timeout=240, check=False)
                if p.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
                    sha = _sha256_file(dst)
                    cpu_r = _run_probe([str(ebin), "--kind", "encode", "--model", str(dst), "--ngl", "0"], zenv, timeout=180)
                    gpu_r = _run_probe([str(ebin), "--kind", "encode", "--model", str(dst), "--ngl", "99"], zenv, timeout=180)
                    res["tested"] = {"repo": repo, "rev": data["sha"], "filename": fn, "size_bytes": dst.stat().st_size, "sha256": sha, "cpu": cpu_r, "gpu": gpu_r}
                dst.unlink(missing_ok=True)
        res["upstream_probe"].append(rec)
    return res


def _run_phase_d_spec(work: Path, bdir: Path, ggml_dir: Path, model_p: Path, zenv: dict[str, str], *, threads: int) -> dict[str, Any]:
    psrc, pbin = Path("/tmp/phase_d_spec.cpp"), Path("/tmp/phase_d_spec")
    psrc.write_text(PHASE_D_SPEC_PROBE_CPP, encoding="utf-8")
    try:
        cp = subprocess.run([
            "g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(psrc),
            f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
            "-lzwaan_native_ext", "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(pbin),
        ], text=True, errors="replace", capture_output=True, timeout=120, check=False)
        if cp.returncode != 0:
            return {"status": "PROBE_BUILD_FAIL", "rc": cp.returncode, "stderr_tail": (cp.stderr or "")[-400:]}
        cmd = [str(pbin), "--model", str(model_p), "--ngl", "99", "--ctx", "512", "--threads", str(threads), "--max-new", "32", "--repeats", "3"]
        for k, txt in PHASE_D_WORKLOADS.items():
            cmd.extend(["--wl", k, txt])
        run_env = dict(zenv)
        run_env["ZWAAN_CPU_REPACK"] = "native"
        rp = subprocess.run(cmd, env=run_env, text=True, errors="replace", capture_output=True, timeout=900, check=False)
        rows = [json.loads(ln) for ln in (rp.stdout or "").splitlines() if ln.strip().startswith("{")]
        caps = next((r for r in rows if r.get("type") == "caps"), None)
        nl_probe = next((r for r in rows if r.get("type") == "nl_margin_probe"), None)
        runs = [r for r in rows if r.get("type") == "run"]
        # Attach greedy_token_exact vs native_off rep 0 per workload.
        nat_ref = {r["workload"]: r.get("tokens") for r in runs if r.get("arm") == "native_off" and r.get("rep") == 0 and r.get("rc") == 0}
        for r in runs:
            ref = nat_ref.get(r["workload"])
            r["greedy_token_exact_vs_native"] = (r.get("tokens") == ref) if (ref is not None and r.get("rc") == 0) else None
        return {
            "status": "OK" if (rp.returncode == 0 and caps and runs) else "PARTIAL",
            "exit_code": rp.returncode, "caps": caps, "nl_margin_probe": nl_probe, "runs": runs,
            "stderr_tail": (rp.stderr or "")[-320:] if rp.returncode != 0 else "",
        }
    except Exception as exc:
        return {"status": "FAIL", "error": str(exc)}
    finally:
        psrc.unlink(missing_ok=True); pbin.unlink(missing_ok=True)


def _remote_phase_d(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve()
    os.environ["Z10B_REMOTE_DIR"] = str(work)
    sys.path.insert(0, str(work))
    out_path = work / RESULT_FILENAME
    try:
        import colab_z10b_worker as zw  # type: ignore
        from colab_z10f_wave3 import EXT_PROBE_CPP  # noqa: E402

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "preflight", "alive": True})
        hw = zw._discover_hw()
        cap_ok, cap_info = check_preflight_capacity(hw)
        res: dict[str, Any] = {
            "schema_version": "zwaan.z10f.phase_d.v1",
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False, "zero_competitor_claims": True,
            "hw": hw, "preflight_capacity": cap_info, "sec_6c_hf_probe": _probe_hf_companions(),
            "sec_6a_olmoe": None, "sec_6a_modernbert": None, "sec_6a_ec_sweep": [],
            "selected_ec_slots": None, "selected_ec_reason": None, "trunk_layers_check": None,
            "sec_6a_qwen4_zwaan": [], "sec_6a_qwen4_llama": [], "sec_6b_spec_matrix": None,
            "status": "BLOCKED" if not cap_ok else "IN_PROGRESS",
        }
        _write_atomic(out_path, res)
        if not cap_ok:
            _write_atomic(work / "closure_done.json", {"rc": 2, "status": "BLOCKED", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 2, "alive": False})
            return 2

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "c0_build", "alive": True})
        c0 = zw._stage_c0(expected_cand_sha=args.expected_cand_sha)
        if c0.get("status") != "PASS":
            res["status"] = "FAIL"; _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "phase": "c0", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        bdir, ggml_dir = work / "build_cand", work / "ggml_backend"
        subprocess.check_call(["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", "zwaan_native_ext"], timeout=600)
        zenv, binary = zw._run_env(bdir, ggml_dir), bdir / "z5_native_bench"
        thr = max(1, (os.cpu_count() or 4) // 2)

        # 6a small checks (olmoe_q40 + ModernBERT).
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_6a_olmoe", "alive": True})
        ol_entry = next(e for e in REAL_MODELS_MANIFEST if e["key"] == "olmoe_q40")
        ol_p, ol_dl = _download_model(ol_entry, work / "models_6a")
        if ol_p is not None:
            ol_rec = _run_z5_metrics(binary, zenv, ol_p, "pd_olmoe_ec256", 512, 64, 32, ngl=99, ec_slots=256, cold=True, threads=thr, trials=1)
            res["sec_6a_olmoe"] = {"dl": ol_dl, "status": ol_rec.get("status"), "expert_load": summarize_expert_load(ol_rec["trials"][-1]) if ol_rec.get("trials") else None, **_strip_tokens(ol_rec)}
            ol_p.unlink(missing_ok=True)
        _write_atomic(out_path, res)

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_6a_modernbert", "alive": True})
        esrc, ebin = Path("/tmp/pd_ext.cpp"), Path("/tmp/pd_ext")
        esrc.write_text(EXT_PROBE_CPP, encoding="utf-8")
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(esrc),
                               f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
                               "-lzwaan_native_ext", "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(ebin)], timeout=120)
        res["sec_6a_modernbert"] = _pick_and_test_modernbert(ebin, zenv, work / "models_6a")
        esrc.unlink(missing_ok=True); ebin.unlink(missing_ok=True)
        _write_atomic(out_path, res)

        # Build llama.cpp 1579b02 ref.
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "build_llama_ref", "alive": True})
        llama_src, lbuild = work / "llama_ggml", work / "build_llama_ref"
        isa = c0["hw"]["cpu_isa"]
        avx512 = "ON" if (isa.get("avx512f") and isa.get("avx512bw") and isa.get("avx512vl")) else "OFF"
        subprocess.check_call([
            "cmake", "-S", str(llama_src), "-B", str(lbuild), "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
            "-DGGML_BACKEND_DL=ON", "-DGGML_CUDA=OFF", "-DGGML_OPENMP=OFF", "-DGGML_NATIVE=OFF",
            f"-DGGML_AVX2={'ON' if isa.get('avx2') else 'OFF'}", f"-DGGML_FMA={'ON' if isa.get('fma') else 'OFF'}",
            f"-DGGML_F16C={'ON' if isa.get('f16c') else 'OFF'}", f"-DGGML_AVX512={avx512}",
            "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_APP=OFF",
        ], timeout=300)
        subprocess.check_call(["cmake", "--build", str(lbuild), f"-j{os.cpu_count() or 2}", "--target", "llama", "ggml-cpu"], timeout=600)
        shutil.copy2(ggml_dir / "libggml-cuda.so", lbuild / "bin/libggml-cuda.so")
        lsrc, lbin = Path("/tmp/pd_llama.cpp"), Path("/tmp/pd_llama")
        lsrc.write_text(LLAMA_TIMING_PROBE_CPP, encoding="utf-8")
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{llama_src / 'include'}", f"-I{llama_src / 'ggml/include'}",
                               str(lsrc), f"-L{lbuild / 'bin'}", f"-Wl,-rpath,{lbuild / 'bin'}", "-lllama", "-lggml", "-lggml-base", "-o", str(lbin)], timeout=120)

        model_p, dl_meta = _download_shards(work / "models/qwen4", work / "closure_hb.json")
        res["shards_meta"] = dl_meta
        if model_p is None:
            res["status"] = "DOWNLOAD_FAILED"; _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "status": "DOWNLOAD_FAILED", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        lenv = zw._run_env(lbuild, lbuild / "bin")
        lenv["LD_LIBRARY_PATH"] = f"{lbuild / 'bin'}:{lenv['LD_LIBRARY_PATH']}"

        # 6a EC sweep (off, 0 auto, 2048).
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_6a_ec_sweep", "alive": True})
        def _save_sw(rows: list[dict[str, Any]]) -> None:
            res["sec_6a_ec_sweep"] = rows; _write_atomic(out_path, res)
        res["sec_6a_ec_sweep"] = run_ec_diag_probes(binary, zenv, model_p, threads=thr, run_z5=_run_z5_metrics,
                                                   probes=(("off", "off", 0), ("0", "lfu", 0), ("2048", "lfu", 2048)), on_step=_save_sw)
        best_slots, sel_reason = _pick_r3_slots(res["sec_6a_ec_sweep"])
        res["selected_ec_slots"], res["selected_ec_reason"] = best_slots, sel_reason
        _write_atomic(out_path, res)

        # 6a matched Qwen4 native vs llama.cpp (allocated_n_ctx vs real_filled_ctx_tokens separated).
        for ctx_len, pp_len in ((512, 64), (2048, 256), (8192, 512)):
            warm_tokens, warm_psha = None, None
            for temp_lbl, cold, trials in (("cold", True, 1), ("warm", False, 3)):
                _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"sec_6a_q4_{ctx_len}_{temp_lbl}", "alive": True})
                rec = _run_z5_metrics(binary, zenv, model_p, f"pd_{ctx_len}_{temp_lbl}", ctx_len, pp_len, 32, ngl=99, ec_slots=best_slots, cold=cold, threads=thr, trials=trials)
                exp_load = summarize_expert_load(rec["trials"][-1]) if rec.get("trials") else None
                if rec.get("trials") and res["trunk_layers_check"] is None:
                    res["trunk_layers_check"] = check_trunk_layers(rec["trials"][-1])
                if rec.get("status") == "OK" and not cold:
                    warm_tokens, warm_psha = rec.get("gen_tokens"), rec.get("prompt_ids_sha256")
                res["sec_6a_qwen4_zwaan"].append({"allocated_n_ctx": ctx_len, "real_filled_ctx_tokens": pp_len, "kind": temp_lbl, "ec_slots": best_slots, "expert_load": exp_load, **_strip_tokens(rec)})
                _write_atomic(out_path, res)
            arms = {f"op_offload_{oo}": _run_llama_ref_row(lbin, lenv, model_p, ctx_len, pp_len, thr, oo, warm_tokens, warm_psha) for oo in (0, 1)}
            res["sec_6a_qwen4_llama"].append({"allocated_n_ctx": ctx_len, "real_filled_ctx_tokens": pp_len, "arms": arms})
            _write_atomic(out_path, res)

        # 6b v2 speculative competitive matrix + natural_language step-1 margin probe.
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_6b_spec_matrix", "alive": True})
        res["sec_6b_spec_matrix"] = _run_phase_d_spec(work, bdir, ggml_dir, model_p, zenv, threads=thr)
        _write_atomic(out_path, res)

        shutil.rmtree(work / "models/qwen4", ignore_errors=True)
        lsrc.unlink(missing_ok=True); lbin.unlink(missing_ok=True)
        res["status"] = "PASS" if (all(r.get("status") == "OK" for r in res["sec_6a_qwen4_zwaan"]) and (res["sec_6b_spec_matrix"] or {}).get("status") == "OK") else "PARTIAL"
        _write_atomic(out_path, res)
        rc = 0 if res["status"] == "PASS" else 1
        _write_atomic(work / "closure_done.json", {"rc": rc, "status": res["status"], "selected_ec_slots": best_slots, "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False})
        return rc
    except Exception as exc:
        _write_atomic(work / "closure_done.json", {"rc": 1, "mode": "phase_d_exception", "error": str(exc), "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
        raise


def _host_launch(args: argparse.Namespace) -> int:
    from colab import invoke, invoke_retry  # noqa: E402
    from colab_substrate import parse_compute_units  # noqa: E402
    from colab_z10b_suite import BASE_SHA, _download_opt, _session_alive, _stop_with_retries  # noqa: E402

    out_dir, repo = args.out_dir.resolve(), args.repo.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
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
                invoke(240, "start", "-s", args.session, "--gpu", args.gpu, COLAB_HIGH_RAM_FLAG)
                started = True; break
            except Exception as exc:
                print(f"[start] high-mem attempt {attempt + 1}/2 failed: {exc}", flush=True)
                _stop_with_retries(args.session, invoke, retries=2, timeout=30)
                if attempt == 1: raise
                time.sleep(5)
        with tempfile.TemporaryDirectory(prefix="z10f_pd_") as td:
            mk = Path(td) / "mk.py"
            mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for fn in ("colab_z10b_worker.py", "colab_z10f_real_models.py", "colab_z10f_ref_parity.py",
                       "colab_z10f_wave3.py", "colab_z10f_qwen4_probes.py", "colab_z10f_qwen4_t4.py", "colab_z10f_phase_d_bench.py"):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(SCRIPT_DIR / fn), f"/content/z10b/{fn}")
            for lp, rp in ((cand_tar, "/content/z10b/src_cand.tar.gz"), (base_tar, "/content/z10b/src_base.tar.gz"), (src_meta_p, "/content/z10b/src_meta.json")):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_phase_d_bench.py", "--remote-phase-d", "--work-dir", "/content/z10b", "--expected-cand-sha", cand_sha]
            launch = Path(td) / "launch.py"
            launch.write_text(f"import subprocess, sys\np = subprocess.Popen([sys.executable, '-u', *{cmd_args!r}], stdin=subprocess.DEVNULL, stdout=open('/content/z10b/{LOG_FILENAME}','w'), stderr=subprocess.STDOUT, start_new_session=True)\nprint('PID=' + str(p.pid))\n", encoding="utf-8")
            print(invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(launch)).strip(), flush=True)
        t0, consec_fail, last_marker, last_prog = time.monotonic(), 0, None, time.monotonic()
        while (time.monotonic() - t0) < args.max_wait_s:
            time.sleep(args.poll_s)
            elapsed = int(time.monotonic() - t0)
            hb_p = out_dir / "closure_hb.json"
            if _download_opt(args.session, "/content/z10b/closure_hb.json", hb_p, 45, invoke):
                consec_fail = 0
                hb = json.loads(hb_p.read_text(encoding="utf-8"))
                marker = (hb.get("ts"), hb.get("phase"))
                if marker != last_marker: last_marker, last_prog = marker, time.monotonic()
                print(f"[poll {elapsed}s] phase={hb.get('phase')} alive={hb.get('alive')}", flush=True)
                _download_opt(args.session, f"/content/z10b/{RESULT_FILENAME}", out_dir / RESULT_FILENAME, 60, invoke)
                if hb.get("alive") is False: break
            else:
                consec_fail += 1
                if consec_fail >= 3 and _session_alive(args.session, invoke) is False:
                    outcome, err_msg = "SESSION_DEAD", "session vanished"; break
                if consec_fail >= 12:
                    outcome, err_msg = "TRANSPORT_FAILURE", "12 consecutive hb failures"; break
            if (time.monotonic() - last_prog) > 960:
                outcome, err_msg = "HEARTBEAT_STALL", "hb stalled >960s"; break
        else:
            outcome, err_msg = "TIMEOUT", f"exceeded max_wait_s={args.max_wait_s}"
    except Exception as exc:
        outcome, err_msg = "INFRASTRUCTURE_ERROR", str(exc)
    finally:
        if started:
            for rname in ("closure_done.json", RESULT_FILENAME, "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log", LOG_FILENAME):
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
    assert set(PHASE_D_WORKLOADS) == {"code", "repetitive_text", "natural_language", "reasoning", "editing"}
    assert len(QWEN4_SHARDS) == 2 and len(HF_MODERNBERT_CANDIDATES) == 2 and len(HF_COMPANION_QUERIES) == 6
    for sym in ("zwaan_spec_probe_capabilities", "zwaan_spec_session_create", "zwaan_spec_session_generate", "zwaan_spec_session_free", "ZWAAN_SPEC_METHOD_NATIVE_MTP", "ZWAAN_SPEC_MODE_AUTO", "nl_margin_probe"):
        assert sym in PHASE_D_SPEC_PROBE_CPP, f"missing {sym}"
    assert "native_off" in PHASE_D_SPEC_PROBE_CPP and "ngram_force" in PHASE_D_SPEC_PROBE_CPP and "native_mtp_force" in PHASE_D_SPEC_PROBE_CPP and "adaptive_auto" in PHASE_D_SPEC_PROBE_CPP
    print(f"colab_z10f_phase_d_bench self-test PASS (workloads={len(PHASE_D_WORKLOADS)}, companion_queries={len(HF_COMPANION_QUERIES)})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--remote-phase-d", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-phase-d-out"))
    p.add_argument("--session", default="zwaan-z10f-phase-d-sm75")
    p.add_argument("--gpu", default="T4")
    p.add_argument("--poll-s", type=int, default=20)
    p.add_argument("--max-wait-s", type=int, default=3600)
    args = p.parse_args()
    if args.self_test: return _self_test()
    if args.remote_phase_d: return _remote_phase_d(args)
    if args.host_launch: return _host_launch(args)
    p.error("specify --self-test, --remote-phase-d, or --host-launch")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
