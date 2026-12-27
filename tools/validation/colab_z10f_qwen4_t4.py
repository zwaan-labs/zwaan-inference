#!/usr/bin/env python3
"""Wave 3B Colab SM75 harness: Qwen4-35B-A3B Q4_K_M T4 16 GB scalability (PREP ONLY).

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`).
Zero GGML patches (unmodified `1579b02`). Enforces mandatory pre-flight RAM/disk gate
BEFORE downloading multi-shard weights. `100 tok/s` is a research target only (never
a pass/fail gate; zero competitor-superiority claims vs Basalt).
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
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from colab_z10f_real_models import (  # noqa: E402
    REAL_MODELS_MANIFEST, _download_model, _run_z5_once, _sha256_file, _strip_tokens, _write_atomic,
)

MIN_RAM_GIB = 40.0
MIN_DISK_GIB = 45.0
COLAB_HIGH_RAM_FLAG = "--high-mem"  # Verified via `colab start --help`.
EC_SLOT_SWEEP: tuple[int, ...] = (0, 512, 1024)  # 0 = dynamic VRAM-budgeted auto-sizing.
REQUIRED_NGRAM_SYMBOLS: tuple[str, ...] = ("zwaan_spec_ngram_default_params", "zwaan_spec_ngram_draft", "zwaan_spec_ngram_generate")
WAVE3A_FIX_KEYS: tuple[str, ...] = ("modernbert", "flan_t5_small", "qwen2vl_2b_mm", "bitnet_i2s", "mobilellm")

# Live-API-verified un-gated (gated=false) 2-shard Qwen4-35B-A3B UD-Q4_K_M (32.77 GiB total).
QWEN4_SHARDS: tuple[dict[str, Any], ...] = (
    {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        "path": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "filename": "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        "size_bytes": 23664328800,
        "sha256": "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
    },
    {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "rev": "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        "path": "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        "filename": "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        "size_bytes": 11520258240,
        "sha256": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    },
)

STAGE2_NGRAM_AUDIT: dict[str, Any] = {
    "status": "OPT_IN_DEFAULT_OFF_UNCONDITIONAL_EVAL",
    "api_surface": "include/zwaan_spec.h / libzwaan_native_ext (zwaan_spec_ngram_*)",
    "audit_note": "ple_ngram is Qwen4's PLE embedding lookup, distinct from prompt-lookup N-gram speculative drafting; Stage 2 evaluates opt-in default-OFF prompt-lookup N-gram unconditionally (no 100 tok/s gate).",
    "workloads": ["code", "repetitive_text", "natural_language", "reasoning"],
    "zero_competitor_claims": True,
}

STAGE2_WORKLOADS: dict[str, str] = {
    "code": "def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n    return merge(merge_sort(xs[:mid]), merge_sort(xs[mid:]))\n",
    "repetitive_text": "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta ",
    "natural_language": "Explain how memory bandwidth and PCIe latency govern Mixture-of-Experts decode throughput on a single 16 GB GPU. ",
    "reasoning": "A box holds 3 red and 5 blue marbles. You draw two without replacement. Show step by step the probability both are red. ",
}


def summarize_expert_load(trial: dict[str, Any]) -> dict[str, Any]:
    """Explicitly separate host-resident total expert bytes from active per-token CPU load."""
    total_host_bytes = int(float(trial.get("cpu_mmap_mib") or 0.0) * 1024.0 * 1024.0)
    n_layers = max(1, int(trial.get("n_layers") or 1))
    n_exp = max(1, int(trial.get("n_experts") or 1))
    n_used = max(0, int(trial.get("n_experts_used") or 0))
    hit_rate = float(trial.get("ec_hit_rate") or 0.0)
    miss_frac = max(0.0, min(1.0, 1.0 - hit_rate))
    active_cpu_exp_per_tok = round(n_layers * n_used * miss_frac, 3)
    total_exp_slots = n_layers * n_exp
    active_cpu_bytes_per_tok = int(total_host_bytes * (active_cpu_exp_per_tok / total_exp_slots)) if total_exp_slots > 0 else 0
    return {
        "total_host_expert_bytes": total_host_bytes,
        "total_host_expert_basis": "cpu_mmap_mib_host_resident_weights",
        "active_cpu_experts_per_token": active_cpu_exp_per_tok,
        "active_cpu_expert_bytes_per_token": active_cpu_bytes_per_tok,
        "active_cpu_bytes_basis": "estimated_from_host_total_and_hit_rate",
        "ec_cap": trial.get("ec_cap"),
        "ec_res": trial.get("ec_res"),
        "ec_arena_mib": trial.get("ec_arena_mib"),
        "ec_hit_rate": hit_rate,
        "ec_hits": trial.get("ec_hits"),
        "ec_misses": trial.get("ec_misses"),
        "ec_allk": trial.get("ec_allk"),
        "ec_partial": trial.get("ec_partial"),
        "ec_zero": trial.get("ec_zero"),
        "critical_path_ms": {
            "sd_total_ms": trial.get("sd_total_ms"),
            "sd_router_ms": trial.get("sd_router_ms"),
            "sd_d2h_ms": trial.get("sd_d2h_ms"),
            "sd_gpu_launch_ms": trial.get("sd_gpu_launch_ms"),
            "sd_gpu_serial_ms": trial.get("sd_gpu_serial_ms"),
            "sd_cpu_miss_ms": trial.get("sd_cpu_miss_ms"),
            "sd_join_ms": trial.get("sd_join_ms"),
            "sd_lm_head_ms": trial.get("sd_lm_head_ms"),
        },
    }

LLAMA_TIMING_PROBE_CPP = r"""#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Clk = std::chrono::steady_clock;
static double ms_between(Clk::time_point a, Clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
int main(int argc, char ** argv) {
    const char * mp = nullptr; int ngl = 99, n_ctx = 512, n_pp = 64, n_gen = 32, n_thr = 4;
    bool cpu_moe = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) mp = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pp") && i + 1 < argc) n_pp = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--gen") && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) n_thr = std::atoi(argv[++i]);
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
    llama_context * ctx = llama_init_from_model(mod, cpar);
    if (!ctx) { std::fprintf(stderr, "llama ctx failed\n"); llama_model_free(mod); return 1; }
    auto t0 = Clk::now();
    if (llama_decode(ctx, llama_batch_get_one(prompt.data(), n_pp)) != 0) return 1;
    auto t_pp = Clk::now();
    auto argmax = [&](const float * l) -> int32_t {
        int32_t b = 0; float bv = -INFINITY;
        for (int32_t i = 0; i < nv; ++i) if (std::isfinite(l[i]) && l[i] > bv) { bv = l[i]; b = i; }
        return b;
    };
    int32_t tok = argmax(llama_get_logits_ith(ctx, n_pp - 1));
    std::vector<int32_t> gen; gen.push_back(tok);
    auto td0 = Clk::now();
    for (int g = 1; g < n_gen; ++g) {
        if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) break;
        tok = argmax(llama_get_logits_ith(ctx, 0)); gen.push_back(tok);
    }
    auto td1 = Clk::now();
    double ttft_ms = ms_between(t0, t_pp), dec_ms = ms_between(td0, td1);
    double pp_tps = (n_pp * 1000.0) / (ttft_ms > 1e-6 ? ttft_ms : 1e-6);
    double dec_tps = gen.size() > 1 ? ((gen.size() - 1) * 1000.0) / (dec_ms > 1e-6 ? dec_ms : 1e-6) : 0.0;
    std::printf("{\"status\":\"OK\",\"ctx\":%d,\"pp\":%d,\"gen\":%zu,\"ttft_ms\":%.3f,\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f,\"gen_tokens\":[",
                n_ctx, n_pp, gen.size(), ttft_ms, pp_tps, dec_tps);
    for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
    std::printf("]}\n");
    llama_free(ctx); llama_model_free(mod); llama_backend_free();
    return 0;
}
"""


def check_preflight_capacity(hw: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Fail-closed RAM/disk gate checked strictly BEFORE downloading Qwen4-35B-A3B shards."""
    mem = hw.get("mem_mib") or {}
    mem_total_gib = round(float(mem.get("MemTotal") or 0.0) / 1024.0, 2)
    mem_avail_gib = round(float(mem.get("MemAvailable") or 0.0) / 1024.0, 2)
    disk_free_gib = float(hw.get("disk_free_gib") or 0.0)
    reasons: list[str] = []
    if mem_total_gib < MIN_RAM_GIB:
        reasons.append(f"MemTotal {mem_total_gib} GiB < {MIN_RAM_GIB} GiB")
    if disk_free_gib < MIN_DISK_GIB:
        reasons.append(f"disk_free {disk_free_gib} GiB < {MIN_DISK_GIB} GiB")
    info = {
        "mem_total_gib": mem_total_gib, "mem_avail_gib": mem_avail_gib,
        "disk_free_gib": disk_free_gib, "min_ram_gib": MIN_RAM_GIB,
        "min_disk_gib": MIN_DISK_GIB, "passed": not reasons, "reasons": reasons,
    }
    return (not reasons), info


def _download_shards(models_dir: Path, hb_path: Path | None = None) -> tuple[Path | None, list[dict[str, Any]]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    meta: list[dict[str, Any]] = []
    first: Path | None = None
    for idx, s in enumerate(QWEN4_SHARDS, 1):
        if hb_path is not None:
            _write_atomic(hb_path, {"ts": time.time(), "phase": f"download_qwen4_shard_{idx}", "alive": True})
        dst = models_dir / s["filename"]
        url = f"https://huggingface.co/{s['repo']}/resolve/{s['rev']}/{s['path']}"
        if not dst.is_file() or dst.stat().st_size != s["size_bytes"]:
            p = subprocess.run(["curl", "-fSL", "--retry", "3", "--retry-delay", "3", "-o", str(dst), url],
                               text=True, errors="replace", capture_output=True, timeout=900, check=False)
            if p.returncode != 0 or not dst.is_file() or dst.stat().st_size != s["size_bytes"]:
                dst.unlink(missing_ok=True)
                meta.append({"filename": s["filename"], "error": f"dl_rc_{p.returncode}", "stderr_tail": (p.stderr or "")[-240:]})
                return None, meta
        meta.append({"filename": s["filename"], "size_bytes": dst.stat().st_size, "expected_sha256": s["sha256"], "url": url})
        if first is None:
            first = dst
    return first, meta


def _run_z5_metrics(binary: Path, env: dict[str, str], model: Path, tag: str, ctx: int, pp: int, gen: int, *,
                    ngl: int, ec_slots: int, cold: bool, threads: int, trials: int = 3) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix=f"q4_{tag}_", suffix=".jsonl", delete=False) as tf:
        jout = Path(tf.name)
    run_env = dict(env)
    run_env["ZWAAN_CPU_REPACK"] = "native"
    cmd = [
        str(binary), "--model", str(model), "--mode", "moe-cpu", "--tag", tag,
        "--ngl", str(ngl), "--ctx", str(ctx), "--pp", str(pp), "--gen", str(gen),
        "--kv", "f16", "--paged-kv", "--threads", str(threads),
        "--threads-batch", str(max(threads, os.cpu_count() or 4)),
        "--trials", str(trials), "--expert-cache", "lfu", "--expert-cache-slots", str(ec_slots),
        *(["--no-warmup", "--expert-cache-cold"] if cold else []),
        "--phase-timers", "--json-out", str(jout),
    ]
    rows: list[dict[str, Any]] = []
    try:
        p = subprocess.run(cmd, env=run_env, text=True, errors="replace", capture_output=True, timeout=600, check=False)
        if jout.is_file():
            for ln in jout.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip().startswith("{"):
                    rows.append(json.loads(ln))
        return {
            "tag": tag, "exit_code": p.returncode, "status": "OK" if (p.returncode == 0 and rows) else "FAIL",
            "cmd": " ".join(cmd), "trials": [_strip_tokens(r) for r in rows],
            "gen_tokens_head_8": (rows[-1].get("gen_tokens") or [])[:8] if rows else None,
            "gen_tokens": rows[-1].get("gen_tokens") if rows else None,
            "stderr_tail": (p.stderr or "")[-320:] if p.returncode != 0 else "",
        }
    except Exception as exc:
        return {"tag": tag, "status": "FAIL", "error": str(exc), "cmd": " ".join(cmd), "trials": []}
    finally:
        jout.unlink(missing_ok=True)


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
                      size_t n_gen, const zwaan_spec_ngram_stats_t & st) {
    const std::string hx = (rc == ZWAAN_STATUS_OK && n_gen > 0) ? fnv1a_tokens_hex(toks.data(), n_gen) : "";
    std::printf("\"%s\":{\"rc\":%d,\"n_generated\":%zu,\"tokens_fnv1a\":\"%s\",\"tokens\":[",
                label, static_cast<int>(rc), n_gen, hx.c_str());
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
    const bool abi_ok = (!p_def.enabled && dis_rc == ZWAAN_STATUS_OK && probe_dl == 0 &&
                         sizeof(zwaan_spec_ngram_params_t) == 32 && sizeof(zwaan_spec_ngram_stats_t) == 80);
    if (!abi_ok) {
        std::printf("{\"status\":\"ABI_CHECK_FAIL\",\"default_enabled\":%s,\"dis_rc\":%d,\"dis_len\":%zu,\"psz\":%zu,\"ssz\":%zu}\n",
                    p_def.enabled ? "true" : "false", static_cast<int>(dis_rc), probe_dl,
                    sizeof(zwaan_spec_ngram_params_t), sizeof(zwaan_spec_ngram_stats_t));
        return 1;
    }
    zwaan_engine_params_t ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || !eng) {
        std::printf("{\"status\":\"ENGINE_FAIL\",\"err\":\"%s\"}\n", zwaan_last_error_message()); return 1;
    }
    zwaan_model_params_t mpar = zwaan_model_default_params();
    mpar.n_gpu_layers = ngl; mpar.n_cpu_moe = cpu_moe ? 99 : -1; mpar.load_mode = ZWAAN_LOAD_MODE_MMAP;
    zwaan_model_t * mod = nullptr;
    if (zwaan_model_load(eng, mp, &mpar, &mod) != ZWAAN_STATUS_OK || !mod) {
        std::printf("{\"status\":\"LOAD_FAIL\",\"err\":\"%s\"}\n", zwaan_last_error_message());
        zwaan_engine_free(eng); return 1;
    }
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(n_ctx); cp.n_batch = static_cast<uint32_t>(std::min(n_ctx, 256));
    cp.n_ubatch = cp.n_batch; cp.n_seq_max = 1; cp.n_threads = n_thr;
    cp.n_threads_batch = std::max(n_thr, 8); cp.kv_offload = (ngl > 0); cp.flash_attn = true;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(mod, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx) {
        std::printf("{\"status\":\"CTX_FAIL\",\"err\":\"%s\"}\n", zwaan_last_error_message());
        zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }
    bool all_ok = true;
    for (const auto & wl : wls) {
        zwaan_token_t pbuf[256] = {0}; size_t n_prompt = 0;
        const zwaan_status_t tst = zwaan_tokenize(mod, wl.second.data(), wl.second.size(), true, false, pbuf, 256, &n_prompt);
        if (tst != ZWAAN_STATUS_OK || n_prompt == 0) {
            std::printf("{\"workload\":\"%s\",\"status\":\"TOKENIZE_FAIL\",\"rc\":%d}\n", wl.first.c_str(), static_cast<int>(tst));
            all_ok = false; continue;
        }
        std::vector<zwaan_token_t> out_off(static_cast<size_t>(max_new)), out_on(static_cast<size_t>(max_new));
        size_t n_off = 0, n_on = 0;
        zwaan_spec_ngram_stats_t s_off{}, s_on{};
        zwaan_context_reset(ctx);
        zwaan_spec_ngram_params_t p_off = zwaan_spec_ngram_default_params();
        const zwaan_status_t rc_off = zwaan_spec_ngram_generate(ctx, 0, pbuf, n_prompt, static_cast<size_t>(max_new),
                                                                nullptr, 0, &p_off, out_off.data(), out_off.size(), &n_off, &s_off);
        zwaan_context_reset(ctx);
        zwaan_spec_ngram_params_t p_on = zwaan_spec_ngram_default_params();
        p_on.enabled = true; p_on.n_gram_min = 2; p_on.n_gram_max = 4; p_on.max_draft_tokens = 4;
        const zwaan_status_t rc_on = zwaan_spec_ngram_generate(ctx, 0, pbuf, n_prompt, static_cast<size_t>(max_new),
                                                               nullptr, 0, &p_on, out_on.data(), out_on.size(), &n_on, &s_on);
        const bool ok_off = (rc_off == ZWAAN_STATUS_OK && n_off > 0 && s_off.draft_proposals == 0);
        const bool ok_on = (rc_on == ZWAAN_STATUS_OK && n_on > 0);
        const bool exact = ok_off && ok_on && n_off == n_on &&
                           std::equal(out_off.begin(), out_off.begin() + static_cast<std::ptrdiff_t>(n_off), out_on.begin());
        if (!ok_off || !ok_on || !exact) all_ok = false;
        const double delta_tps = s_on.effective_tok_s - s_off.effective_tok_s;
        const double delta_pct = s_off.effective_tok_s > 1e-6 ? (delta_tps * 100.0 / s_off.effective_tok_s) : 0.0;
        std::printf("{\"workload\":\"%s\",\"status\":\"%s\",\"n_prompt\":%zu,\"max_new\":%d,\"greedy_token_exact\":%s,"
                    "\"delta_effective_tok_s\":%.3f,\"delta_effective_pct\":%.2f,",
                    wl.first.c_str(), (ok_off && ok_on && exact) ? "OK" : "FAIL", n_prompt, max_new,
                    exact ? "true" : "false", delta_tps, delta_pct);
        print_arm("native", rc_off, out_off, n_off, s_off);
        std::printf(",");
        print_arm("speculative", rc_on, out_on, n_on, s_on);
        std::printf("}\n");
    }
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    return all_ok ? 0 : 1;
}
"""


def _probe_stage2_ngram_symbols(ext_so: Path) -> list[str]:
    if not ext_so.is_file():
        return []
    p = subprocess.run(["nm", "-D", "--defined-only", str(ext_so)], text=True, errors="replace", capture_output=True, check=False)
    return sorted(ln.split()[-1] for ln in (p.stdout or "").splitlines() if " T zwaan_spec_ngram_" in ln)


def _run_stage2_ngram_spec(work: Path, bdir: Path, ggml_dir: Path, model_p: Path, zenv: dict[str, str], *,
                           threads: int, max_new: int = 32) -> dict[str, Any]:
    """Unconditional Stage 2 harness: keeps native and opt-in speculative strictly separated."""
    ext_so = bdir / "out/libzwaan_native_ext.so"
    syms = _probe_stage2_ngram_symbols(ext_so)
    missing = sorted(set(REQUIRED_NGRAM_SYMBOLS) - set(syms))
    if missing:
        return {
            "status": "PENDING_WAVE25B_SYMBOL", "ext_so_present": ext_so.is_file(),
            "detected_symbols": syms, "missing_symbols": missing,
            "workloads_configured": list(STAGE2_WORKLOADS),
        }
    psrc, pbin = Path("/tmp/q4_ngram_probe.cpp"), Path("/tmp/q4_ngram_probe")
    psrc.write_text(Q4_NGRAM_PROBE_CPP, encoding="utf-8")
    try:
        cp = subprocess.run([
            "g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(psrc),
            f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
            "-lzwaan_native_ext", "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(pbin),
        ], text=True, errors="replace", capture_output=True, timeout=120, check=False)
        if cp.returncode != 0:
            return {"status": "PROBE_BUILD_FAIL", "detected_symbols": syms, "rc": cp.returncode, "stderr_tail": (cp.stderr or "")[-400:]}
        cmd = [str(pbin), "--model", str(model_p), "--ngl", "99", "--cpu-moe", "--ctx", "512", "--threads", str(threads), "--max-new", str(max_new)]
        for k, txt in STAGE2_WORKLOADS.items():
            cmd.extend(["--wl", k, txt])
        run_env = dict(zenv)
        run_env["ZWAAN_CPU_REPACK"] = "native"
        rp = subprocess.run(cmd, env=run_env, text=True, errors="replace", capture_output=True, timeout=600, check=False)
        rows = [json.loads(ln) for ln in (rp.stdout or "").splitlines() if ln.strip().startswith("{")]
        wl_rows = [r for r in rows if "workload" in r]
        all_exact = bool(wl_rows) and len(wl_rows) == len(STAGE2_WORKLOADS) and all(r.get("greedy_token_exact") for r in wl_rows)
        all_ok = bool(wl_rows) and len(wl_rows) == len(STAGE2_WORKLOADS) and all(r.get("status") == "OK" for r in wl_rows)
        return {
            "status": "PASS" if (rp.returncode == 0 and all_ok and all_exact) else ("PARTIAL" if wl_rows else "FAIL"),
            "ext_so_present": True, "detected_symbols": syms, "exit_code": rp.returncode,
            "all_greedy_exact": all_exact, "max_new_tokens": max_new,
            "metric_basis": "zwaan_spec_ngram_stats_t.effective_tok_s (end-to-end incl. prefill; separate from Stage 1 decode_tok_s)",
            "workloads": {r["workload"]: r for r in wl_rows},
            "raw_rows": rows,
            "stderr_tail": (rp.stderr or "")[-320:] if rp.returncode != 0 else "",
        }
    except Exception as exc:
        return {"status": "FAIL", "detected_symbols": syms, "error": str(exc)}
    finally:
        psrc.unlink(missing_ok=True)
        pbin.unlink(missing_ok=True)


def _run_wave3a_fixes_retest(work: Path, bdir: Path, ggml_dir: Path, zenv: dict[str, str], binary: Path, models_dir: Path,
                             hb_path: Path, on_progress: Any) -> dict[str, Any]:
    """Re-verify the 5 Wave 3A loader/arch fixes + #39 mig_rc using colab_z10f_wave3 probes."""
    from colab_z10f_ref_parity import _run_probe  # noqa: E402
    from colab_z10f_wave3 import EXT_PROBE_CPP, KV_REUSE_PROBE_CPP, WAVE3_EXTRA_MANIFEST  # noqa: E402

    out: dict[str, Any] = {"status": "IN_PROGRESS", "checkpoints": [], "kv_reuse_39": None}
    esrc, ebin, ksrc, kbin = Path("/tmp/w3f_ext.cpp"), Path("/tmp/w3f_ext"), Path("/tmp/w3f_kv.cpp"), Path("/tmp/w3f_kv")
    esrc.write_text(EXT_PROBE_CPP, encoding="utf-8")
    ksrc.write_text(KV_REUSE_PROBE_CPP, encoding="utf-8")
    try:
        for src, bin_p, extra_libs in ((esrc, ebin, ("-lzwaan_native_ext",)), (ksrc, kbin, ())):
            subprocess.check_call([
                "g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(src),
                f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
                *extra_libs, "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(bin_p),
            ], timeout=120)
        for key in WAVE3A_FIX_KEYS:
            entry = WAVE3_EXTRA_MANIFEST[key]
            _write_atomic(hb_path, {"ts": time.time(), "phase": f"retest_{key}", "alive": True})
            mp, dl = _download_model(entry, models_dir)
            if mp is None:
                out["checkpoints"].append({"key": key, "kind": entry["kind"], "status": "DOWNLOAD_FAILED", "dl": dl})
            elif entry["kind"] in ("encode", "encdec", "mm"):
                cpu_r = _run_probe([str(ebin), "--kind", entry["kind"], "--model", str(mp), "--ngl", "0"], zenv, timeout=240)
                gpu_r = _run_probe([str(ebin), "--kind", entry["kind"], "--model", str(mp), "--ngl", "99"], zenv, timeout=240)
                out["checkpoints"].append({"key": key, "kind": entry["kind"], "repo": entry["repo"], "rev": entry["rev"], "dl": dl, "cpu": cpu_r, "gpu": gpu_r})
            else:
                gpu_r = _strip_tokens(_run_z5_once(binary, zenv, mp, f"w3f_{key}_gpu", "gpu", 99, 512, 64, 16))
                cpu_r = _strip_tokens(_run_z5_once(binary, zenv, mp, f"w3f_{key}_cpu", "cpu", 0, 512, 64, 16, timeout=300))
                out["checkpoints"].append({"key": key, "kind": "gen", "repo": entry["repo"], "rev": entry["rev"], "dl": dl, "gpu": gpu_r, "cpu": cpu_r})
            if mp is not None:
                mp.unlink(missing_ok=True)
            on_progress(out)
        q2_entry = next(e for e in REAL_MODELS_MANIFEST if e["key"] == "qwen2_q40")
        _write_atomic(hb_path, {"ts": time.time(), "phase": "retest_kv_39", "alive": True})
        q2_p, q2_dl = _download_model(q2_entry, models_dir)
        out["kv_reuse_39"] = {"dl": q2_dl, "result": _run_probe([str(kbin), str(q2_p)], zenv, timeout=180)} if q2_p else {"status": "DOWNLOAD_FAILED", "dl": q2_dl}
        if q2_p is not None:
            q2_p.unlink(missing_ok=True)
        ck_ok = all((c.get("cpu") or {}).get("status") == "OK" and (c.get("gpu") or {}).get("status") == "OK" for c in out["checkpoints"])
        kv_ok = ((out["kv_reuse_39"] or {}).get("result") or {}).get("status") == "OK"
        out["status"] = "PASS" if (ck_ok and kv_ok) else "PARTIAL"
        on_progress(out)
        return out
    except Exception as exc:
        out["status"] = "FAIL"
        out["error"] = str(exc)
        on_progress(out)
        return out
    finally:
        for fp in (esrc, ebin, ksrc, kbin):
            fp.unlink(missing_ok=True)


def _remote_qwen4_t4(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve()
    os.environ["Z10B_REMOTE_DIR"] = str(work)
    sys.path.insert(0, str(work))
    out_path = work / "qwen4_t4_result.json"
    try:
        import colab_z10b_worker as zw  # type: ignore

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "preflight", "alive": True})
        hw = zw._discover_hw()
        cap_ok, cap_info = check_preflight_capacity(hw)
        res: dict[str, Any] = {
            "schema_version": "zwaan.z10f.qwen4_t4.v2",
            "environment": "COLAB_INDEPENDENT_HW",
            "is_rtx_3050_ti": False,
            "hw": hw,
            "preflight_capacity": cap_info,
            "ec_slot_sweep": list(EC_SLOT_SWEEP),
            "stage1_zwaan": [],
            "stage1_llama_ref": [],
            "stage2_ngram_audit": STAGE2_NGRAM_AUDIT,
            "stage2_runs_unconditionally": True,
            "stage2_ngram_eval": None,
            "best_native_decode_tok_s": None,
            "status": "BLOCKED" if not cap_ok else "IN_PROGRESS",
        }
        _write_atomic(out_path, res)
        if not cap_ok:
            _write_atomic(work / "closure_done.json", {"rc": 2, "status": "BLOCKED", "reasons": cap_info["reasons"], "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 2, "alive": False})
            return 2

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "c0_build", "alive": True})
        c0 = zw._stage_c0(expected_cand_sha=args.expected_cand_sha)
        if c0.get("status") != "PASS":
            res["status"] = "FAIL"
            _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "phase": "c0", "error": c0.get("error"), "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        bdir, ggml_dir = work / "build_cand", work / "ggml_backend"
        subprocess.check_call(["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", "zwaan_native_ext"], timeout=600)
        zenv = zw._run_env(bdir, ggml_dir)
        binary = bdir / "z5_native_bench"
        thr = max(1, (os.cpu_count() or 4) // 2)
        if args.retest_wave3a_fixes:
            def _save_retest(val: dict[str, Any]) -> None:
                res["wave3a_fixes_retest"] = val
                _write_atomic(out_path, res)
            res["wave3a_fixes_retest"] = _run_wave3a_fixes_retest(work, bdir, ggml_dir, zenv, binary, work / "models_retest", work / "closure_hb.json", _save_retest)
            _write_atomic(out_path, res)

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
        psrc, pbin = Path("/tmp/q4_llama_timing.cpp"), Path("/tmp/q4_llama_timing")
        psrc.write_text(LLAMA_TIMING_PROBE_CPP, encoding="utf-8")
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{llama_src / 'include'}", f"-I{llama_src / 'ggml/include'}",
                               str(psrc), f"-L{lbuild / 'bin'}", f"-Wl,-rpath,{lbuild / 'bin'}", "-lllama", "-lggml", "-lggml-base", "-o", str(pbin)], timeout=120)

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "download_qwen4", "alive": True})
        model_p, dl_meta = _download_shards(work / "models/qwen4", work / "closure_hb.json")
        res["shards_meta"] = dl_meta
        if model_p is None:
            res["status"] = "DOWNLOAD_FAILED"
            _write_atomic(out_path, res)
            _write_atomic(work / "closure_done.json", {"rc": 1, "status": "DOWNLOAD_FAILED", "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        lenv = zw._run_env(lbuild, lbuild / "bin")
        lenv["LD_LIBRARY_PATH"] = f"{lbuild / 'bin'}:{lenv['LD_LIBRARY_PATH']}"
        # Dynamic VRAM-budgeted expert-cache slot sweep (0 = auto-sized from actual free T4 VRAM).
        slot_sweep_rows = []
        best_slots = 0
        best_sweep_dec = -1.0
        for cand_slots in EC_SLOT_SWEEP:
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"ec_sweep_{cand_slots}", "alive": True})
            sr = _run_z5_metrics(binary, zenv, model_p, f"q4_sweep_{cand_slots}", 512, 64, 16, ngl=99, ec_slots=cand_slots, cold=False, threads=thr, trials=1)
            sd = float(sr["trials"][-1].get("decode_tok_s") or 0.0) if sr.get("trials") else -1.0
            slot_sweep_rows.append({"requested_slots": cand_slots, "status": sr.get("status"), "decode_tok_s": sd,
                                    "expert_load": summarize_expert_load(sr["trials"][-1]) if sr.get("trials") else None})
            if sr.get("status") == "OK" and sd > best_sweep_dec:
                best_sweep_dec, best_slots = sd, cand_slots
        res["ec_slot_sweep_results"] = slot_sweep_rows
        res["selected_ec_slots"] = best_slots
        _write_atomic(out_path, res)

        best_dec = 0.0
        for ctx_len, pp_len in ((512, 64), (2048, 256), (8192, 512)):
            warm_tokens: list[int] | None = None
            for temp_lbl, cold, trials in (("cold", True, 1), ("warm", False, 3)):
                _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": f"stage1_{ctx_len}_{temp_lbl}", "alive": True})
                rec = _run_z5_metrics(binary, zenv, model_p, f"q4_{ctx_len}_{temp_lbl}", ctx_len, pp_len, 32, ngl=99, ec_slots=best_slots, cold=cold, threads=thr, trials=trials)
                exp_load = summarize_expert_load(rec["trials"][-1]) if rec.get("trials") else None
                if rec.get("status") == "OK" and not cold:
                    warm_tokens = rec.get("gen_tokens")
                    decs = [float(t.get("decode_tok_s") or 0.0) for t in rec["trials"]]
                    if decs:
                        best_dec = max(best_dec, sum(decs) / len(decs))
                res["stage1_zwaan"].append({"ctx": ctx_len, "pp": pp_len, "kind": temp_lbl, "ec_slots": best_slots, "expert_load": exp_load, **_strip_tokens(rec)})
                _write_atomic(out_path, res)
            lp = subprocess.run([str(pbin), "--model", str(model_p), "--ngl", "99", "--cpu-moe", "--ctx", str(ctx_len), "--pp", str(pp_len), "--gen", "32", "--threads", str(thr)],
                                env=lenv, text=True, errors="replace", capture_output=True, timeout=600, check=False)
            ll_row = json.loads([ln for ln in (lp.stdout or "").splitlines() if ln.strip().startswith("{")][-1]) if lp.returncode == 0 else {"status": "FAIL", "rc": lp.returncode, "stderr_tail": (lp.stderr or "")[-300:]}
            ll_toks = ll_row.get("gen_tokens")
            if isinstance(warm_tokens, list) and isinstance(ll_toks, list) and ll_toks:
                mp_len = next((i for i, (a, b) in enumerate(zip(warm_tokens, ll_toks)) if a != b), min(len(warm_tokens), len(ll_toks)))
                exact = warm_tokens == ll_toks
                ll_row["greedy_exact_vs_llama"] = exact
                ll_row["matched_prefix_len"] = mp_len
                ll_row["first_mismatch_idx"] = None if exact else mp_len
                ll_row["zwaan_warm_tokens_head_8"] = warm_tokens[:8]
            res["stage1_llama_ref"].append({"ctx": ctx_len, "pp": pp_len, **ll_row})
            _write_atomic(out_path, res)

        # Stage 2 runs UNCONDITIONALLY (decoupled from any 100 tok/s gate); keeps native & speculative separate.
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "stage2_ngram", "alive": True})
        res["stage2_ngram_eval"] = _run_stage2_ngram_spec(work, bdir, ggml_dir, model_p, zenv, threads=thr)
        _write_atomic(out_path, res)

        shutil.rmtree(work / "models/qwen4", ignore_errors=True)
        psrc.unlink(missing_ok=True)
        pbin.unlink(missing_ok=True)
        res["best_native_decode_tok_s"] = round(best_dec, 3) if best_dec > 0 else None
        res["status"] = "PASS" if all(r.get("status") == "OK" for r in res["stage1_zwaan"]) else "PARTIAL"
        _write_atomic(out_path, res)
        rc = 0 if res["status"] == "PASS" else 1
        _write_atomic(work / "closure_done.json", {"rc": rc, "status": res["status"], "selected_ec_slots": best_slots, "stage2_status": res["stage2_ngram_eval"]["status"], "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False})
        return rc
    except Exception as exc:
        _write_atomic(work / "closure_done.json", {"rc": 1, "mode": "qwen4_t4_exception", "error": str(exc), "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
        raise


def _host_launch(args: argparse.Namespace) -> int:
    from colab import invoke, invoke_retry  # noqa: E402
    from colab_substrate import parse_compute_units  # noqa: E402
    from colab_z10b_suite import BASE_SHA, _download_opt, _session_alive, _stop_with_retries  # noqa: E402

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo = args.repo.resolve()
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
                started = True
                break
            except Exception as exc:
                print(f"[start] high-mem attempt {attempt + 1}/2 failed: {exc}", flush=True)
                _stop_with_retries(args.session, invoke, retries=2, timeout=30)
                if attempt == 1:
                    raise
                time.sleep(5)
        with tempfile.TemporaryDirectory(prefix="z10f_q4_") as td:
            mk = Path(td) / "mk.py"
            mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for fn in ("colab_z10b_worker.py", "colab_z10f_real_models.py", "colab_z10f_ref_parity.py", "colab_z10f_wave3.py", "colab_z10f_qwen4_t4.py"):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(SCRIPT_DIR / fn), f"/content/z10b/{fn}")
            for lp, rp in ((cand_tar, "/content/z10b/src_cand.tar.gz"), (base_tar, "/content/z10b/src_base.tar.gz"), (src_meta_p, "/content/z10b/src_meta.json")):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_qwen4_t4.py", "--remote-qwen4-t4", "--work-dir", "/content/z10b", "--expected-cand-sha", cand_sha]
            if args.retest_wave3a_fixes:
                cmd_args.append("--retest-wave3a-fixes")
            launch = Path(td) / "launch.py"
            launch.write_text(f"import subprocess, sys\np = subprocess.Popen([sys.executable, '-u', *{cmd_args!r}], stdin=subprocess.DEVNULL, stdout=open('/content/z10b/qwen4_t4.log','w'), stderr=subprocess.STDOUT, start_new_session=True)\nprint('PID=' + str(p.pid))\n", encoding="utf-8")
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
                if marker != last_marker:
                    last_marker, last_prog = marker, time.monotonic()
                print(f"[poll {elapsed}s] phase={hb.get('phase')} alive={hb.get('alive')}", flush=True)
                _download_opt(args.session, "/content/z10b/qwen4_t4_result.json", out_dir / "qwen4_t4_result.json", 60, invoke)
                if hb.get("alive") is False:
                    break
            else:
                consec_fail += 1
                if consec_fail >= 3 and _session_alive(args.session, invoke) is False:
                    outcome, err_msg = "SESSION_DEAD", "session vanished"
                    break
                if consec_fail >= 12:
                    outcome, err_msg = "TRANSPORT_FAILURE", "12 consecutive hb failures"
                    break
            if (time.monotonic() - last_prog) > 900:
                outcome, err_msg = "HEARTBEAT_STALL", "hb stalled >900s"
                break
        else:
            outcome, err_msg = "TIMEOUT", f"exceeded max_wait_s={args.max_wait_s}"
    except Exception as exc:
        outcome, err_msg = "INFRASTRUCTURE_ERROR", str(exc)
    finally:
        if started:
            for rname in ("closure_done.json", "qwen4_t4_result.json", "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log", "qwen4_t4.log"):
                _download_opt(args.session, f"/content/z10b/{rname}", out_dir / rname, 60, invoke)
            terminated = _stop_with_retries(args.session, invoke, retries=3, timeout=45)
        else:
            terminated = None
        cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage")) if started else cu_before
        if (out_dir / "qwen4_t4_result.json").is_file() and err_msg is None:
            outcome = str(json.loads((out_dir / "qwen4_t4_result.json").read_text(encoding="utf-8")).get("status", outcome))
        _write_atomic(out_dir / "host_outcome.json", {
            "outcome": outcome, "error": err_msg, "cand_sha": cand_sha, "engine_tree_sha": engine_tree_sha,
            "session": args.session, "session_terminated": terminated,
            "compute_units_before": cu_before, "compute_units_after": cu_after,
            "compute_units_delta": round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None,
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False,
        })
        print(f"[cleanup] session={args.session} terminated={terminated} outcome={outcome} err={err_msg}", flush=True)
    return 0 if outcome in ("PASS", "BLOCKED") else 1


def _self_test() -> int:
    ok_low_ram, info_ram = check_preflight_capacity({"mem_mib": {"MemTotal": 12288, "MemAvailable": 10240}, "disk_free_gib": 200.0})
    assert not ok_low_ram and "MemTotal" in info_ram["reasons"][0]
    ok_low_disk, info_disk = check_preflight_capacity({"mem_mib": {"MemTotal": 52214, "MemAvailable": 50000}, "disk_free_gib": 30.0})
    assert not ok_low_disk and "disk_free" in info_disk["reasons"][0]
    ok_pass, _ = check_preflight_capacity({"mem_mib": {"MemTotal": 52214, "MemAvailable": 50000}, "disk_free_gib": 233.0})
    assert ok_pass
    assert len(QWEN4_SHARDS) == 2 and sum(s["size_bytes"] for s in QWEN4_SHARDS) > 30 * 1024 ** 3
    assert STAGE2_NGRAM_AUDIT["status"] == "OPT_IN_DEFAULT_OFF_UNCONDITIONAL_EVAL"
    assert set(STAGE2_WORKLOADS) == {"code", "repetitive_text", "natural_language", "reasoning"}
    assert EC_SLOT_SWEEP[0] == 0
    el = summarize_expert_load({"cpu_mmap_mib": 20000.0, "n_layers": 40, "n_experts": 256, "n_experts_used": 8, "ec_hit_rate": 0.75, "sd_cpu_miss_ms": 4.2})
    assert el["active_cpu_experts_per_token"] == 80.0 and 0 < el["active_cpu_expert_bytes_per_token"] < el["total_host_expert_bytes"]
    assert el["critical_path_ms"]["sd_cpu_miss_ms"] == 4.2
    for sym in REQUIRED_NGRAM_SYMBOLS:
        assert sym in Q4_NGRAM_PROBE_CPP, f"missing {sym}"
    for fld in ("zwaan_spec_ngram_params_t", "zwaan_spec_ngram_stats_t", "acceptance_rate", "verify_us", "rollback_calls", "effective_tok_s", "greedy_token_exact"):
        assert fld in Q4_NGRAM_PROBE_CPP, f"missing field {fld}"
    assert "n_cpu_moe" in Q4_NGRAM_PROBE_CPP and "--cpu-moe" in LLAMA_TIMING_PROBE_CPP
    assert WAVE3A_FIX_KEYS == ("modernbert", "flan_t5_small", "qwen2vl_2b_mm", "bitnet_i2s", "mobilellm")
    print(f"colab_z10f_qwen4_t4 self-test PASS (shards={len(QWEN4_SHARDS)}, total_gib={sum(s['size_bytes'] for s in QWEN4_SHARDS) / (1024**3):.2f}, retest_keys={len(WAVE3A_FIX_KEYS)})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--remote-qwen4-t4", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--retest-wave3a-fixes", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-qwen4-t4-out"))
    p.add_argument("--session", default="zwaan-z10f-qwen4-sm75")
    p.add_argument("--gpu", default="T4")
    p.add_argument("--poll-s", type=int, default=20)
    p.add_argument("--max-wait-s", type=int, default=3600)
    args = p.parse_args()
    if args.self_test:
        return _self_test()
    if args.remote_qwen4_t4:
        return _remote_qwen4_t4(args)
    if args.host_launch:
        return _host_launch(args)
    p.error("specify --self-test, --remote-qwen4-t4, or --host-launch")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
