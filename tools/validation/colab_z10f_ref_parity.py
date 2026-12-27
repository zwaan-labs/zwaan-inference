#!/usr/bin/env python3
"""Wave 1.3 Colab SM75 reference parity: unmodified llama.cpp (1579b02) vs Zwaan C99 ABI.

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`).
Compiles standalone /tmp probes only on the VM; never modifies Zwaan or GGML sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from colab_z10f_real_models import (  # noqa: E402
    REAL_MODELS_MANIFEST,
    _download_model,
    _sha256_file,
    _write_atomic,
)

PROMPT_TEXT = "The capital of France is"

LLAMA_PROBE_CPP = r"""#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> parse_ids(const char * s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    return out;
}

static void print_stats_json(const float * l, int32_t nv, const std::vector<int32_t> & gen,
                             const std::vector<int32_t> & prompt, const char * lout) {
    if (lout && l && nv > 0) {
        std::ofstream f(lout, std::ios::binary);
        f.write(reinterpret_cast<const char *>(l), static_cast<std::streamsize>(nv) * sizeof(float));
    }
    int64_t nf = 0; double mn = 0.0, mx = 0.0; bool has_fin = false, all_eq = true;
    float first_v = (l && nv > 0) ? l[0] : 0.0f;
    std::vector<std::pair<float, int32_t>> idx;
    if (l && nv > 0) idx.reserve(static_cast<size_t>(nv));
    for (int32_t i = 0; l && i < nv; ++i) {
        float v = l[i];
        if (!std::isfinite(v)) { ++nf; continue; }
        if (v != first_v) all_eq = false;
        if (!has_fin) { mn = mx = v; has_fin = true; } else { mn = std::min(mn, (double)v); mx = std::max(mx, (double)v); }
        idx.emplace_back(v, i);
    }
    std::partial_sort(idx.begin(), idx.begin() + std::min<size_t>(10, idx.size()), idx.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first; });
    std::printf("{\"status\":\"OK\",\"vocab\":%d,\"nonfinite\":%lld,\"all_equal\":%s,\"min\":%.6f,\"max\":%.6f,\"logit0\":%.6f,\"prompt_ids\":[",
                nv, (long long)nf, all_eq ? "true" : "false", mn, mx, (l && nv > 0 && std::isfinite(first_v)) ? first_v : 0.0f);
    for (size_t i = 0; i < prompt.size(); ++i) std::printf("%s%d", i ? "," : "", prompt[i]);
    std::printf("],\"gen_tokens\":[");
    for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
    std::printf("],\"topk\":[");
    for (size_t i = 0; i < std::min<size_t>(10, idx.size()); ++i)
        std::printf("%s{\"id\":%d,\"logit\":%.6f}", i ? "," : "", idx[i].second, idx[i].first);
    std::printf("]}\n");
}

int main(int argc, char ** argv) {
    const char * model_p = nullptr; const char * prompt_s = nullptr; const char * ids_s = nullptr; const char * lout = nullptr;
    int ngl = 0, n_gen = 16, n_ctx = 512, n_thr = 4;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_p = argv[++i];
        else if (!std::strcmp(argv[i], "--prompt") && i + 1 < argc) prompt_s = argv[++i];
        else if (!std::strcmp(argv[i], "--prompt-ids") && i + 1 < argc) ids_s = argv[++i];
        else if (!std::strcmp(argv[i], "--logits-out") && i + 1 < argc) lout = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--n-gen") && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) n_thr = std::atoi(argv[++i]);
    }
    if (!model_p) return 2;
    if (const char * bd = std::getenv("ZWAAN_BACKEND_DIR")) ggml_backend_load_all_from_path(bd);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_p, mp);
    if (!model) { std::fprintf(stderr, "llama load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t nv = llama_vocab_n_tokens(vocab);
    std::vector<int32_t> prompt;
    if (ids_s) {
        prompt = parse_ids(ids_s);
    } else {
        const char * txt = prompt_s ? prompt_s : "The capital of France is";
        prompt.resize(256);
        int32_t nt = llama_tokenize(vocab, txt, (int32_t)std::strlen(txt), prompt.data(), 256, true, false);
        if (nt <= 0) { std::fprintf(stderr, "tokenize failed nt=%d\n", nt); return 1; }
        prompt.resize((size_t)nt);
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)n_ctx; cp.n_batch = (uint32_t)n_ctx; cp.n_ubatch = (uint32_t)n_ctx;
    cp.n_threads = n_thr; cp.n_threads_batch = std::max(n_thr, 8);
    cp.offload_kqv = (ngl > 0); cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "llama ctx failed\n"); llama_model_free(model); return 1; }
    if (llama_decode(ctx, llama_batch_get_one(prompt.data(), (int32_t)prompt.size())) != 0) {
        std::fprintf(stderr, "llama prefill decode failed\n"); return 1;
    }
    float * l0 = llama_get_logits_ith(ctx, (int32_t)prompt.size() - 1);
    std::vector<float> first(l0, l0 + nv);
    std::vector<int32_t> gen;
    auto argmax_tok = [&](const float * l) -> int32_t {
        int32_t best = 0; float bv = -INFINITY; bool ok = false;
        for (int32_t i = 0; i < nv; ++i) {
            if (!std::isfinite(l[i])) return -1;
            if (!ok || l[i] > bv) { bv = l[i]; best = i; ok = true; }
        }
        return best;
    };
    int32_t tok = argmax_tok(first.data());
    if (tok >= 0) gen.push_back(tok);
    for (int g = 1; g < n_gen && tok >= 0; ++g) {
        if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) { std::fprintf(stderr, "llama decode failed g=%d\n", g); break; }
        tok = argmax_tok(llama_get_logits_ith(ctx, 0));
        if (tok >= 0) gen.push_back(tok);
    }
    print_stats_json(first.data(), nv, gen, prompt, lout);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
"""

ZWAAN_PROBE_CPP = r"""#include "zwaan_engine.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> parse_ids(const char * s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    return out;
}

int main(int argc, char ** argv) {
    const char * model_p = nullptr; const char * ids_s = nullptr; const char * lout = nullptr;
    int ngl = 0, n_gen = 16, n_ctx = 512, n_thr = 4;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_p = argv[++i];
        else if (!std::strcmp(argv[i], "--prompt-ids") && i + 1 < argc) ids_s = argv[++i];
        else if (!std::strcmp(argv[i], "--logits-out") && i + 1 < argc) lout = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--n-gen") && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) n_thr = std::atoi(argv[++i]);
    }
    if (!model_p || !ids_s) return 2;
    auto prompt = parse_ids(ids_s);
    zwaan_engine_params_t ep = zwaan_engine_default_params();
    ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK) { std::fprintf(stderr, "eng: %s\n", zwaan_last_error_message()); return 1; }
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = ngl;
    zwaan_model_t * mod = nullptr;
    if (zwaan_model_load(eng, model_p, &mp, &mod) != ZWAAN_STATUS_OK) { std::fprintf(stderr, "load: %s\n", zwaan_last_error_message()); return 1; }
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = (uint32_t)n_ctx; cp.n_batch = (uint32_t)n_ctx; cp.n_ubatch = (uint32_t)n_ctx;
    cp.n_seq_max = 1; cp.n_threads = n_thr; cp.n_threads_batch = std::max(n_thr, 8);
    cp.kv_offload = (ngl > 0); cp.flash_attn = true;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(mod, &cp, &ctx) != ZWAAN_STATUS_OK) { std::fprintf(stderr, "ctx: %s\n", zwaan_last_error_message()); return 1; }
    if (zwaan_eval_prefill(ctx, 0, prompt.data(), prompt.size(), 0, true) != ZWAAN_STATUS_OK) {
        std::fprintf(stderr, "prefill: %s\n", zwaan_last_error_message()); return 1;
    }
    zwaan_logits_view_t lv{};
    if (zwaan_context_get_logits_view(ctx, -1, &lv) != ZWAAN_STATUS_OK || !lv.data || lv.vocab_size <= 0) {
        std::fprintf(stderr, "logits: %s\n", zwaan_last_error_message()); return 1;
    }
    const int32_t nv = lv.vocab_size;
    std::vector<float> first(lv.data, lv.data + nv);
    if (lout) {
        std::ofstream f(lout, std::ios::binary);
        f.write(reinterpret_cast<const char *>(first.data()), static_cast<std::streamsize>(nv) * sizeof(float));
    }
    int64_t nf = 0; double mn = 0.0, mx = 0.0; bool has_fin = false, all_eq = true;
    float first_v = first[0];
    std::vector<std::pair<float, int32_t>> idx; idx.reserve((size_t)nv);
    for (int32_t i = 0; i < nv; ++i) {
        float v = first[i];
        if (!std::isfinite(v)) { ++nf; continue; }
        if (v != first_v) all_eq = false;
        if (!has_fin) { mn = mx = v; has_fin = true; } else { mn = std::min(mn, (double)v); mx = std::max(mx, (double)v); }
        idx.emplace_back(v, i);
    }
    std::partial_sort(idx.begin(), idx.begin() + std::min<size_t>(10, idx.size()), idx.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first; });
    std::vector<int32_t> gen;
    zwaan_sampling_params_t sp = zwaan_sampling_default_params(); sp.temperature = 0.0f;
    std::string samp_err;
    if (nf == 0) {
        zwaan_token_t tok = -1;
        zwaan_status_t st = zwaan_sample_next(ctx, -1, &sp, nullptr, 0, &tok);
        if (st == ZWAAN_STATUS_OK) {
            gen.push_back(tok);
            zwaan_pos_t pos = (zwaan_pos_t)prompt.size();
            for (int g = 1; g < n_gen; ++g) {
                if (zwaan_eval_decode(ctx, 0, tok, pos++, true) != ZWAAN_STATUS_OK) { samp_err = zwaan_last_error_message(); break; }
                if (zwaan_sample_next(ctx, -1, &sp, nullptr, 0, &tok) != ZWAAN_STATUS_OK) { samp_err = zwaan_last_error_message(); break; }
                gen.push_back(tok);
            }
        } else { samp_err = zwaan_last_error_message(); }
    } else { samp_err = "nonfinite_logits_at_prefill"; }
    std::printf("{\"status\":\"%s\",\"vocab\":%d,\"nonfinite\":%lld,\"all_equal\":%s,\"min\":%.6f,\"max\":%.6f,\"logit0\":%.6f,\"sample_err\":\"%s\",\"gen_tokens\":[",
                nf == 0 ? "OK" : "NONFINITE", nv, (long long)nf, all_eq ? "true" : "false", mn, mx,
                std::isfinite(first_v) ? first_v : 0.0f, samp_err.c_str());
    for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
    std::printf("],\"topk\":[");
    for (size_t i = 0; i < std::min<size_t>(10, idx.size()); ++i)
        std::printf("%s{\"id\":%d,\"logit\":%.6f}", i ? "," : "", idx[i].second, idx[i].first);
    std::printf("]}\n");
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    return 0;
}
"""


def _read_gguf_inventory(path: Path, max_tensors: int = 80) -> dict[str, Any]:
    """Minimal pure-stdlib GGUF v2/v3 header reader for metadata & tensor inventory."""
    def rstr(f: Any) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")
    def rval(f: Any, vt: int) -> Any:
        fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if vt in fmts:
            return struct.unpack(fmts[vt], f.read(struct.calcsize(fmts[vt])))[0]
        if vt == 8:
            return rstr(f)
        if vt == 9:
            at = struct.unpack("<I", f.read(4))[0]
            an = struct.unpack("<Q", f.read(8))[0]
            if an <= 16 and at in (*fmts, 8):
                return [rval(f, at) for _ in range(an)]
            for _ in range(an):
                rval(f, at)
            return f"<array type={at} len={an}>"
        raise ValueError(f"unknown gguf val type {vt}")
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return {"error": f"bad magic {magic!r}"}
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            k = rstr(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = rval(f, vt)
            if not k.startswith("tokenizer.ggml.tokens") and not k.startswith("tokenizer.ggml.merges") and not k.startswith("tokenizer.ggml.scores"):
                meta[k] = v
        tensors = []
        for i in range(n_tensors):
            nm = rstr(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            tt = struct.unpack("<I", f.read(4))[0]
            _off = struct.unpack("<Q", f.read(8))[0]
            if i < max_tensors or nm.startswith(("token_", "output", "blk.0.", "blk.1.")):
                tensors.append({"name": nm, "type_id": tt, "dims": dims})
    return {"version": ver, "n_tensors": n_tensors, "n_kv": n_kv, "metadata": meta, "tensors_sample": tensors}


def _compare_logits(pa: Path, pb: Path) -> dict[str, Any]:
    if not pa.is_file() or not pb.is_file():
        return {"error": "missing_logits_file"}
    ba, bb = pa.read_bytes(), pb.read_bytes()
    na, nb = len(ba) // 4, len(bb) // 4
    if na != nb or na == 0:
        return {"error": f"vocab_mismatch {na} vs {nb}"}
    va = struct.unpack(f"<{na}f", ba)
    vb = struct.unpack(f"<{nb}f", bb)
    dot = na2 = nb2 = max_d = sum_d = 0.0
    n_bad = 0
    for a, b in zip(va, vb):
        if not (math.isfinite(a) and math.isfinite(b)):
            n_bad += 1
            continue
        dot += a * b
        na2 += a * a
        nb2 += b * b
        d = abs(a - b)
        sum_d += d
        if d > max_d:
            max_d = d
    n_fin = na - n_bad
    cos = (dot / (math.sqrt(na2) * math.sqrt(nb2))) if (na2 > 0.0 and nb2 > 0.0) else None
    return {"vocab": na, "nonfinite_pairs": n_bad, "cosine": round(cos, 8) if cos is not None else None,
            "max_abs": round(max_d, 6), "mean_abs": round(sum_d / n_fin, 6) if n_fin else None}


def _run_probe(cmd: list[str], env: dict[str, str], timeout: int = 300) -> dict[str, Any]:
    try:
        p = subprocess.run(cmd, env=env, text=True, errors="replace", capture_output=True, timeout=timeout, check=False)
        lines = [ln.strip() for ln in (p.stdout or "").splitlines() if ln.strip().startswith("{")]
        if lines:
            d = json.loads(lines[-1])
            d["exit_code"] = p.returncode
            d["stderr_tail"] = (p.stderr or "")[-300:] if (p.returncode != 0 or d.get("nonfinite", 0) > 0) else ""
            return d
        return {"status": "FAIL", "exit_code": p.returncode, "stderr_tail": (p.stderr or "")[-400:]}
    except Exception as exc:
        return {"status": "FAIL", "error": str(exc)}


def _remote_ref_parity(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve()
    os.environ["Z10B_REMOTE_DIR"] = str(work)
    sys.path.insert(0, str(work))
    out_path = work / "ref_parity_result.json"
    entry_by_key = {e["key"]: e for e in REAL_MODELS_MANIFEST}
    try:
        import colab_z10b_worker as zw  # type: ignore

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "c0_build", "alive": True})
        c0 = zw._stage_c0(expected_cand_sha=args.expected_cand_sha)
        if c0.get("status") != "PASS":
            _write_atomic(work / "closure_done.json", {"rc": 1, "phase": "c0", "error": c0.get("error", "C0 failed"), "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "build_llama_ref", "alive": True})
        llama_src = work / "llama_ggml"
        lbuild = work / "build_llama_ref"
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
        shutil.copy2(work / "ggml_backend/libggml-cuda.so", lbuild / "bin/libggml-cuda.so")
        unmod_clean = subprocess.run(["git", "-C", str(llama_src), "status", "--short"], text=True, capture_output=True, check=False).stdout.strip() == ""

        lprobe_src, lprobe_bin = Path("/tmp/llama_ref_probe.cpp"), Path("/tmp/llama_ref_probe")
        zprobe_src, zprobe_bin = Path("/tmp/zwaan_ref_probe.cpp"), Path("/tmp/zwaan_ref_probe")
        lprobe_src.write_text(LLAMA_PROBE_CPP, encoding="utf-8")
        zprobe_src.write_text(ZWAAN_PROBE_CPP, encoding="utf-8")
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{llama_src / 'include'}", f"-I{llama_src / 'ggml/include'}",
                               str(lprobe_src), f"-L{lbuild / 'bin'}", f"-Wl,-rpath,{lbuild / 'bin'}", "-lllama", "-lggml", "-lggml-base", "-o", str(lprobe_bin)], timeout=120)
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}",
                               str(zprobe_src), f"-L{work / 'build_cand/out'}", f"-L{work / 'ggml_backend'}",
                               f"-Wl,-rpath,{work / 'build_cand/out'}", f"-Wl,-rpath,{work / 'ggml_backend'}",
                               "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(zprobe_bin)], timeout=120)

        lenv = zw._run_env(lbuild, lbuild / "bin")
        lenv["LD_LIBRARY_PATH"] = f"{lbuild / 'bin'}:{lenv['LD_LIBRARY_PATH']}"
        zenv = zw._run_env(work / "build_cand", work / "ggml_backend")

        res: dict[str, Any] = {
            "schema_version": "zwaan.z10f.ref_parity.v1",
            "environment": "COLAB_INDEPENDENT_HW",
            "is_rtx_3050_ti": False,
            "hw": c0["hw"],
            "ggml_rev": c0["ggml_rev"],
            "ggml_unmodified_clean": unmod_clean,
            "prompt_text": PROMPT_TEXT,
            "models": [],
            "plamo2_inventory": None,
            "status": "IN_PROGRESS",
        }
        _write_atomic(out_path, res)
        models_dir = work / "models"
        for key in ("plamo2", "gpt2", "falcon_h1", "lfm2"):
            entry = entry_by_key[key]
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "ref_dl", "last": key, "alive": True})
            mp, dl = _download_model(entry, models_dir)
            if mp is None:
                res["models"].append({"key": key, "dl": dl, "status": "DOWNLOAD_FAILED"})
                _write_atomic(out_path, res)
                continue
            if key == "plamo2":
                res["plamo2_inventory"] = _read_gguf_inventory(mp)
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "ref_run", "last": key, "alive": True})
            lp_c, lp_g = Path(f"/tmp/{key}_lc.f32"), Path(f"/tmp/{key}_lg.f32")
            zp_c, zp_g = Path(f"/tmp/{key}_zc.f32"), Path(f"/tmp/{key}_zg.f32")
            lc = _run_probe([str(lprobe_bin), "--model", str(mp), "--prompt", PROMPT_TEXT, "--ngl", "0", "--n-gen", "16", "--logits-out", str(lp_c)], lenv)
            pids = ",".join(str(x) for x in (lc.get("prompt_ids") or []))
            lg = _run_probe([str(lprobe_bin), "--model", str(mp), "--prompt-ids", pids, "--ngl", "99", "--n-gen", "16", "--logits-out", str(lp_g)], lenv) if pids else {"status": "SKIP"}
            zc = _run_probe([str(zprobe_bin), "--model", str(mp), "--prompt-ids", pids, "--ngl", "0", "--n-gen", "16", "--logits-out", str(zp_c)], zenv) if pids else {"status": "SKIP"}
            zg = _run_probe([str(zprobe_bin), "--model", str(mp), "--prompt-ids", pids, "--ngl", "99", "--n-gen", "16", "--logits-out", str(zp_g)], zenv) if pids else {"status": "SKIP"}
            comps = {
                "llama_cpu_vs_zwaan_cpu": _compare_logits(lp_c, zp_c),
                "llama_gpu_vs_zwaan_gpu": _compare_logits(lp_g, zp_g),
                "llama_cpu_vs_llama_gpu": _compare_logits(lp_c, lp_g),
                "zwaan_cpu_vs_zwaan_gpu": _compare_logits(zp_c, zp_g),
            }
            for fp in (lp_c, lp_g, zp_c, zp_g):
                fp.unlink(missing_ok=True)
            row: dict[str, Any] = {
                "key": key, "repo": entry["repo"], "rev": entry["rev"], "dl": dl,
                "arms": {"llama_cpu": lc, "llama_gpu": lg, "zwaan_cpu": zc, "zwaan_gpu": zg},
                "logits_cmp": comps,
                "tok_exact_cpu": bool(lc.get("gen_tokens") and lc.get("gen_tokens") == zc.get("gen_tokens")),
                "tok_exact_gpu": bool(lg.get("gen_tokens") and lg.get("gen_tokens") == zg.get("gen_tokens")),
                "tok_exact_llama_cg": bool(lc.get("gen_tokens") and lc.get("gen_tokens") == lg.get("gen_tokens")),
            }
            if key == "plamo2":
                # Also test Wave B synthetic 64-token IDs (100 + ((i*97+17) % (v-100))) against llama.cpp.
                nv = int(lc.get("vocab") or 32000)
                syn = ",".join(str(100 + ((i * 97 + 17) % max(1, nv - 100))) for i in range(64))
                row["plamo2_syn64_llama_cpu"] = _run_probe([str(lprobe_bin), "--model", str(mp), "--prompt-ids", syn, "--ngl", "0", "--n-gen", "16"], lenv)
                row["plamo2_syn64_llama_gpu"] = _run_probe([str(lprobe_bin), "--model", str(mp), "--prompt-ids", syn, "--ngl", "99", "--n-gen", "16"], lenv)
            res["models"].append(row)
            _write_atomic(out_path, res)
            mp.unlink(missing_ok=True)

        for fp in (lprobe_src, lprobe_bin, zprobe_src, zprobe_bin):
            fp.unlink(missing_ok=True)
        res["status"] = "PASS" if len(res["models"]) == 4 and all(m.get("arms") for m in res["models"]) else "PARTIAL"
        _write_atomic(out_path, res)
        rc = 0 if res["status"] == "PASS" else 1
        _write_atomic(work / "closure_done.json", {"rc": rc, "mode": "ref_parity", "ggml_unmodified_clean": unmod_clean, "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": rc, "alive": False})
        return rc
    except Exception as exc:
        _write_atomic(work / "closure_done.json", {"rc": 1, "mode": "ref_parity_exception", "error": str(exc), "alive": False})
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
                invoke(240, "start", "-s", args.session, "--gpu", args.gpu, "--high-mem")
                started = True
                break
            except Exception as exc:
                print(f"[start] high-mem attempt {attempt + 1}/2 failed: {exc}", flush=True)
                _stop_with_retries(args.session, invoke, retries=2, timeout=30)
                if attempt == 1:
                    raise
                time.sleep(5)
        with tempfile.TemporaryDirectory(prefix="z10f_rp_") as td:
            mk = Path(td) / "mk.py"
            mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for lp, rp in (
                (cand_tar, "/content/z10b/src_cand.tar.gz"), (base_tar, "/content/z10b/src_base.tar.gz"),
                (src_meta_p, "/content/z10b/src_meta.json"),
                (SCRIPT_DIR / "colab_z10b_worker.py", "/content/z10b/colab_z10b_worker.py"),
                (SCRIPT_DIR / "colab_z10f_real_models.py", "/content/z10b/colab_z10f_real_models.py"),
                (Path(__file__).resolve(), "/content/z10b/colab_z10f_ref_parity.py"),
            ):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_ref_parity.py", "--remote-ref-parity", "--work-dir", "/content/z10b", "--expected-cand-sha", cand_sha]
            launch = Path(td) / "launch.py"
            launch.write_text(
                f"import subprocess, sys\np = subprocess.Popen([sys.executable, '-u', *{cmd_args!r}], "
                "stdin=subprocess.DEVNULL, stdout=open('/content/z10b/ref_parity.log','w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
                "print(f'PID={p.pid}')\n", encoding="utf-8",
            )
            print(invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(launch)).strip(), flush=True)
        t0, consec_fail, last_marker, last_prog, synced = time.monotonic(), 0, None, time.monotonic(), False
        while (time.monotonic() - t0) < args.max_wait_s:
            time.sleep(args.poll_s)
            elapsed = int(time.monotonic() - t0)
            hb_p = out_dir / "closure_hb.json"
            if _download_opt(args.session, "/content/z10b/closure_hb.json", hb_p, 45, invoke):
                consec_fail = 0
                hb = json.loads(hb_p.read_text(encoding="utf-8"))
                marker = (hb.get("ts"), hb.get("phase"), hb.get("last"))
                if marker != last_marker:
                    last_marker, last_prog = marker, time.monotonic()
                print(f"[poll {elapsed}s] phase={hb.get('phase')} last={hb.get('last')} alive={hb.get('alive')}", flush=True)
                if not synced and hb.get("phase") not in ("c0_build", "build_llama_ref"):
                    for bname in ("c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log"):
                        _download_opt(args.session, f"/content/z10b/{bname}", out_dir / bname, 60, invoke)
                    synced = True
                _download_opt(args.session, "/content/z10b/ref_parity_result.json", out_dir / "ref_parity_result.json", 60, invoke)
                if hb.get("alive") is False:
                    break
            else:
                consec_fail += 1
                print(f"[poll {elapsed}s] hb download fail ({consec_fail}/12)", flush=True)
                if consec_fail >= 3 and _session_alive(args.session, invoke) is False:
                    outcome, err_msg = "SESSION_DEAD", "session vanished"
                    break
                if consec_fail >= 12:
                    outcome, err_msg = "TRANSPORT_FAILURE", "12 consecutive hb failures"
                    break
            if (time.monotonic() - last_prog) > 600:
                outcome, err_msg = "HEARTBEAT_STALL", "hb stalled >600s"
                break
        else:
            outcome, err_msg = "TIMEOUT", f"exceeded max_wait_s={args.max_wait_s}"
    except Exception as exc:
        outcome, err_msg = "INFRASTRUCTURE_ERROR", str(exc)
    finally:
        if started:
            for rname in ("closure_done.json", "ref_parity_result.json", "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log", "ref_parity.log"):
                _download_opt(args.session, f"/content/z10b/{rname}", out_dir / rname, 60, invoke)
            terminated = _stop_with_retries(args.session, invoke, retries=3, timeout=45)
        else:
            terminated = None
        cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage")) if started else cu_before
        rp = out_dir / "ref_parity_result.json"
        if rp.is_file() and err_msg is None:
            st = json.loads(rp.read_text(encoding="utf-8")).get("status")
            if st in ("PASS", "PARTIAL", "FAIL"):
                outcome = str(st)
        _write_atomic(out_dir / "host_outcome.json", {
            "outcome": outcome, "error": err_msg, "cand_sha": cand_sha, "engine_tree_sha": engine_tree_sha,
            "session": args.session, "session_terminated": terminated,
            "compute_units_before": cu_before, "compute_units_after": cu_after,
            "compute_units_delta": round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None,
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False,
        })
        print(f"[cleanup] session={args.session} terminated={terminated} outcome={outcome} err={err_msg}", flush=True)
    return 0 if outcome == "PASS" else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--remote-ref-parity", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-ref-parity-out"))
    p.add_argument("--session", default="zwaan-z10f-refparity-sm75")
    p.add_argument("--gpu", default="T4")
    p.add_argument("--poll-s", type=int, default=20)
    p.add_argument("--max-wait-s", type=int, default=2400)
    args = p.parse_args()
    if args.self_test:
        keys = {e["key"] for e in REAL_MODELS_MANIFEST}
        assert {"plamo2", "gpt2", "falcon_h1", "lfm2"} <= keys
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a.f32", Path(td) / "b.f32"
            a.write_bytes(struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
            b.write_bytes(struct.pack("<4f", 1.0, 2.0, 3.0, 5.0))
            cmp = _compare_logits(a, b)
            assert cmp["max_abs"] == 1.0 and cmp["cosine"] > 0.99
        print("colab_z10f_ref_parity self-test PASS")
        return 0
    if args.remote_ref_parity:
        return _remote_ref_parity(args)
    if args.host_launch:
        return _host_launch(args)
    p.error("specify --self-test, --remote-ref-parity, or --host-launch")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
