#!/usr/bin/env python3
"""Wave 3 Colab SM75 validation harness (PREP ONLY until Wave 2.5a lands).

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`).
Uses strictly unmodified upstream GGML `1579b02` (ZERO `pr33386` patches).
Reuses `colab.py`, `colab_substrate.py`, `colab_z10b_suite.py`, `colab_z10b_worker.py`,
`colab_z10f_real_models.py`, and `colab_z10f_ref_parity.py`.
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
    REAL_MODELS_MANIFEST,
    _download_model,
    _run_z5_once,
    _sha256_file,
    _strip_tokens,
    _write_atomic,
)
from colab_z10f_ref_parity import (  # noqa: E402
    LLAMA_PROBE_CPP,
    PROMPT_TEXT,
    ZWAAN_PROBE_CPP,
    _compare_logits,
    _run_probe,
)

# Live-API-verified un-gated HF checkpoints (gated=false, 40-char SHAs, verified 2026-12-27; zero local weights).
WAVE3_EXTRA_MANIFEST: dict[str, dict[str, Any]] = {
    "plamo2_q80": {"key": "plamo2_q80", "gguf_arch": "plamo2", "repo": "mmnga/plamo-2-1b-gguf", "rev": "aaaa8e55117b528f5633822bab0c5c41e5f09757", "filename": "plamo-2-1b-Q8_0.gguf", "size_bytes": 1375445056},
    "bge_small": {"key": "bge_small", "kind": "encode", "repo": "CompendiumLabs/bge-small-en-v1.5-gguf", "rev": "d32f8c040ea3b516330eeb75b72bcc2d3a780ab7", "filename": "bge-small-en-v1.5-q4_k_m.gguf", "size_bytes": 24808576},
    "nomic_embed": {"key": "nomic_embed", "kind": "encode", "repo": "nomic-ai/nomic-embed-text-v1.5-GGUF", "rev": "0188c9bf409793f810680a5a431e7b899c46104c", "filename": "nomic-embed-text-v1.5.Q4_0.gguf", "size_bytes": 77802880},
    "jina_small": {"key": "jina_small", "kind": "encode", "repo": "second-state/jina-embeddings-v2-small-en-GGUF", "rev": "ce1d7885a6c52267f47f4793bc312ae5f71e8aca", "filename": "jina-embeddings-v2-small-en-Q4_0.gguf", "size_bytes": 22973408},
    "modernbert": {"key": "modernbert", "kind": "encode", "repo": "cstr/gte-modernbert-base-GGUF", "rev": "3ab6878f7bdf655265a49adb56f48f73d3c640a9", "filename": "gte-modernbert-base-q8_0.gguf", "size_bytes": 159660096},
    "embeddinggemma": {"key": "embeddinggemma", "kind": "encode", "repo": "unsloth/embeddinggemma-300m-GGUF", "rev": "6661a6504c30d8304af13455cb4a5d4f5bc6011f", "filename": "embeddinggemma-300m-Q4_0.gguf", "size_bytes": 277852192},
    "flan_t5_small": {"key": "flan_t5_small", "kind": "encdec", "repo": "Felladrin/gguf-flan-t5-small", "rev": "d71c51f67519edd3154527c2d8f20288bdde9705", "filename": "flan-t5-small.Q4_0.gguf", "size_bytes": 91689728},
    "qwen2vl_2b_mm": {"key": "qwen2vl_2b_mm", "kind": "mm", "repo": "ggml-org/Qwen2-VL-2B-Instruct-GGUF", "rev": "bb307c036e8a1ed7b663bbd0c35b41c4c9294cfd", "filename": "mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf", "size_bytes": 709883360},
    "bitnet_i2s": {"key": "bitnet_i2s", "kind": "gen", "repo": "microsoft/bitnet-b1.58-2B-4T-gguf", "rev": "a1f2f1c765812aa8af3f6eda4a313707064bba15", "filename": "ggml-model-i2_s.gguf", "size_bytes": 1187801280},
    "mobilellm": {"key": "mobilellm", "kind": "gen", "repo": "DevQuasar/facebook.MobileLLM-R1-360M-GGUF", "rev": "e08f0fc33a581ba5f8be0d947f7a21ba5609b1ea", "filename": "facebook.MobileLLM-R1-360M.Q4_K_M.gguf", "size_bytes": 252022432},
    "lfm3": {"key": "lfm3", "kind": "gen", "repo": "LiquidAI/LFM3-1.7B-GGUF", "rev": "cd0c74c575b5c416f3011b5b4c298077f26ca8c2", "filename": "LFM3-1.7B-Q4_K_M.gguf", "size_bytes": 1099627808},
}

DEFERRED_NOTES: dict[str, str] = {
    "repack_env_note": "Engine exposes ZWAAN_CPU_REPACK={0,1,native} (engine/src/zwaan_repack_loader.cpp:88); ZWAAN_NATIVE_Q40_REPACK / ZWAAN_NATIVE_Q4K_REPACK do not exist.",
    "gptj": "ACCESS_BLOCKED: mradermacher/gpt-j-6b-GGUF and TheBloke/gpt-j-6B-GGUF returned HTTP 401.",
    "dream": "HARDWARE_BLOCKED_BUDGET: smallest un-gated Dream-v0-Instruct-7B.Q2_K.gguf is 3.02 GB (deferred for <15 min budget).",
    "llada": "HARDWARE_BLOCKED_BUDGET: smallest un-gated LLaDA-8B-Instruct.Q2_K.gguf is 3.16 GB (deferred for <15 min budget).",
}

EXT_PROBE_CPP = r"""#include "zwaan_encode.h"
#include "zwaan_encdec.h"
#include "zwaan_mm.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double vec_norm(const float * p, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)p[i] * (double)p[i];
    return std::sqrt(s);
}
static bool all_finite(const float * p, int n) {
    for (int i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return n > 0;
}

int main(int argc, char ** argv) {
    const char * kind = nullptr; const char * path = nullptr; int ngl = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--kind") && i + 1 < argc) kind = argv[++i];
        else if (!std::strcmp(argv[i], "--model") && i + 1 < argc) path = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
    }
    if (!kind || !path) return 2;
    if (!std::strcmp(kind, "encode")) {
        auto p = zwaan_encode_default_params(); p.n_gpu_layers = ngl; p.n_threads = 4;
        zwaan_encode_context_t * ctx = nullptr;
        auto st = zwaan_encode_load(path, &p, &ctx);
        if (st != ZWAAN_STATUS_OK) { std::printf("{\"status\":\"LOAD_FAIL\",\"rc\":%d,\"err\":\"%s\"}\n", st, zwaan_encode_last_error_message()); return 1; }
        zwaan_encode_info_t info{sizeof(zwaan_encode_info_t), ZWAAN_ENCODE_ABI_VERSION};
        zwaan_encode_get_info(ctx, &info);
        zwaan_token_t toks[8] = {101, 102, 103, 104, 105, 106, 107, 108};
        for (int i = 0; i < 8; ++i) toks[i] = std::min(toks[i], std::max(1, info.n_vocab - 1));
        zwaan_encode_input_t inp{sizeof(zwaan_encode_input_t), ZWAAN_ENCODE_ABI_VERSION, toks, 8, nullptr, nullptr, -1, 1, 0};
        zwaan_encode_view_t vw{sizeof(zwaan_encode_view_t), ZWAAN_ENCODE_ABI_VERSION};
        st = zwaan_encode_run(ctx, &inp, &vw);
        if (st != ZWAAN_STATUS_OK) { std::printf("{\"status\":\"RUN_FAIL\",\"rc\":%d,\"err\":\"%s\"}\n", st, zwaan_encode_last_error_message()); zwaan_encode_free(ctx); return 1; }
        int cnt = vw.n_rows * vw.n_cols;
        std::printf("{\"status\":\"OK\",\"arch\":%d,\"cols\":%d,\"finite\":%s,\"norm\":%.6f,\"e0\":%.6f,\"e1\":%.6f}\n",
                    info.arch, vw.n_cols, all_finite(vw.data, cnt) ? "true" : "false", vec_norm(vw.data, cnt),
                    cnt > 0 ? vw.data[0] : 0.0f, cnt > 1 ? vw.data[1] : 0.0f);
        zwaan_encode_free(ctx);
        return 0;
    }
    if (!std::strcmp(kind, "encdec")) {
        auto p = zwaan_encdec_default_params(); p.n_gpu_layers = ngl; p.n_threads = 4; p.n_ctx = 64;
        zwaan_encdec_context_t * ctx = nullptr;
        auto st = zwaan_encdec_load(path, &p, &ctx);
        if (st != ZWAAN_STATUS_OK) { std::printf("{\"status\":\"LOAD_FAIL\",\"rc\":%d,\"err\":\"%s\"}\n", st, zwaan_encdec_last_error_message()); return 1; }
        zwaan_encdec_info_t info{sizeof(zwaan_encdec_info_t), ZWAAN_ENCDEC_ABI_VERSION};
        zwaan_encdec_get_info(ctx, &info);
        zwaan_token_t enc[4] = {10, 20, 30, 1}, dec[2] = {info.dec_start_token_id, 5};
        st = zwaan_encdec_encode(ctx, 0, enc, 4);
        zwaan_encdec_logits_view_t lv{sizeof(zwaan_encdec_logits_view_t), ZWAAN_ENCDEC_ABI_VERSION};
        if (st == ZWAAN_STATUS_OK) st = zwaan_encdec_decode(ctx, 0, dec, 2, 0, 0, &lv);
        auto rb = (st == ZWAAN_STATUS_OK) ? zwaan_encdec_rollback_decoder(ctx, 0, 1) : st;
        std::printf("{\"status\":\"%s\",\"vocab\":%d,\"finite\":%s,\"rollback_rc\":%d,\"cross_kv_bytes\":%llu,\"err\":\"%s\"}\n",
                    (st == ZWAAN_STATUS_OK && rb == ZWAAN_STATUS_OK) ? "OK" : "RUN_FAIL",
                    info.n_vocab, (st == ZWAAN_STATUS_OK && all_finite(lv.data, lv.n_rows * lv.vocab_size)) ? "true" : "false",
                    rb, (unsigned long long)info.cross_kv_bytes, zwaan_encdec_last_error_message());
        zwaan_encdec_free(ctx);
        return (st == ZWAAN_STATUS_OK && rb == ZWAAN_STATUS_OK) ? 0 : 1;
    }
    if (!std::strcmp(kind, "mm")) {
        auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
        zwaan_engine_t * eng = nullptr;
        if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK) { std::printf("{\"status\":\"ENG_FAIL\"}\n"); return 1; }
        auto p_rej = zwaan_mm_default_params(); p_rej.max_media_vram_bytes = 4096u;
        zwaan_mm_context_t * ctx_rej = nullptr;
        auto rej_st = zwaan_mm_load(eng, path, &p_rej, &ctx_rej);
        if (ctx_rej) zwaan_mm_free(ctx_rej);
        auto p = zwaan_mm_default_params(); p.n_gpu_layers = ngl; p.n_threads = 4;
        zwaan_mm_context_t * ctx = nullptr;
        auto st = zwaan_mm_load(eng, path, &p, &ctx);
        if (st != ZWAAN_STATUS_OK) { std::printf("{\"status\":\"LOAD_FAIL\",\"admission_rej_rc\":%d,\"rc\":%d,\"err\":\"%s\"}\n", rej_st, st, zwaan_mm_last_error_message()); zwaan_engine_free(eng); return 1; }
        zwaan_mm_info_t info{sizeof(zwaan_mm_info_t), ZWAAN_MM_ABI_VERSION};
        zwaan_mm_get_info(ctx, &info);
        std::vector<uint8_t> rgb(3u * 224u * 224u, 128u);
        zwaan_media_desc_t md{sizeof(zwaan_media_desc_t), ZWAAN_MM_ABI_VERSION, ZWAAN_MEDIA_IMAGE_RGB8, 3, 224, 224, 1, 0, rgb.data(), rgb.size()};
        zwaan_media_embd_t * emb = nullptr;
        st = zwaan_mm_encode_media(ctx, &md, &emb);
        zwaan_media_embd_view_t ev{sizeof(zwaan_media_embd_view_t), ZWAAN_MM_ABI_VERSION};
        bool fin = false; int ntok = 0;
        if (st == ZWAAN_STATUS_OK && emb && zwaan_media_embd_get_view(emb, &ev) == ZWAAN_STATUS_OK) {
            ntok = ev.n_tokens; fin = all_finite(ev.data, ev.n_tokens * ev.n_embd);
        }
        std::printf("{\"status\":\"%s\",\"arch\":\"%s\",\"admission_rej_rc\":%d,\"media_tokens\":%d,\"finite\":%s,\"err\":\"%s\"}\n",
                    (st == ZWAAN_STATUS_OK && fin) ? "OK" : "RUN_FAIL", info.arch_name, rej_st, ntok, fin ? "true" : "false", zwaan_mm_last_error_message());
        if (emb) zwaan_media_embd_free(emb);
        zwaan_mm_free(ctx);
        zwaan_engine_free(eng);
        return (st == ZWAAN_STATUS_OK && fin) ? 0 : 1;
    }
    return 2;
}
"""

KV_REUSE_PROBE_CPP = r"""#include "zwaan_engine.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double max_abs_diff(const float * a, const float * b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    zwaan_engine_params_t ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK) return 1;
    zwaan_model_params_t mp = zwaan_model_default_params(); mp.n_gpu_layers = 99;
    zwaan_model_t * mod = nullptr;
    if (zwaan_model_load(eng, argv[1], &mp, &mod) != ZWAAN_STATUS_OK) return 1;
    zwaan_model_info_t mi = {sizeof(zwaan_model_info_t), ZWAAN_ENGINE_ABI_VERSION};
    zwaan_model_get_info(mod, &mi);
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 4; cp.kv_offload = true; cp.flash_attn = true;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_paged_kv_params_t pp = zwaan_paged_kv_default_params();
    pp.block_size = 16; pp.host_blocks = 32; pp.enable_prefix_cache = true; pp.enable_checksums = true; pp.use_pinned_host = true;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create_paged(mod, &cp, &pp, &ctx) != ZWAAN_STATUS_OK) {
        std::printf("{\"status\":\"FAIL\",\"err\":\"%s\"}\n", zwaan_last_error_message()); return 1;
    }
    int vlim = std::max(128, mi.vocab_size - 1);
    std::vector<zwaan_token_t> p1(128), p_alt(64);
    for (int i = 0; i < 128; ++i) p1[i] = 100 + ((i * 97 + 17) % (vlim - 100));
    for (int i = 0; i < 64; ++i) p_alt[i] = 100 + ((i * 53 + 29) % (vlim - 100));

    auto get_logits = [&](std::vector<float> & dst) -> bool {
        zwaan_logits_view_t lv = {sizeof(zwaan_logits_view_t), ZWAAN_ENGINE_ABI_VERSION};
        if (zwaan_context_get_logits_view(ctx, -1, &lv) != ZWAAN_STATUS_OK || !lv.data) return false;
        dst.assign(lv.data, lv.data + lv.vocab_size);
        return true;
    };
    zwaan_seq_id_t s1 = 1, s2 = 2, s3 = 3;
    zwaan_seq_create(ctx, 1, &s1); zwaan_seq_create(ctx, 2, &s2); zwaan_seq_create(ctx, 3, &s3);

    // 1. first (cold prefill seq 0)
    zwaan_eval_prefill(ctx, 0, p1.data(), 128, 0, true);
    std::vector<float> l_first, l_second, l_rep, l_part, l_mig;
    bool ok1 = get_logits(l_first);
    // 2. second (cold prefill seq 1)
    zwaan_eval_prefill(ctx, 1, p1.data(), 128, 0, true);
    bool ok2 = get_logits(l_second);
    // 3. repeated (full 128-tok prefix fork seq 0 -> seq 2 + 1 decode step)
    int32_t reused_full = 0;
    auto st3 = zwaan_seq_fork_prefix(ctx, 0, 2, 128, &reused_full);
    zwaan_eval_decode(ctx, 2, p1[127], 128, true);
    bool ok3 = (st3 == ZWAAN_STATUS_OK) && get_logits(l_rep);
    // 4. partial_mod (fork 64-tok prefix seq 0 -> seq 3, append 64 different tokens)
    int32_t reused_part = 0;
    auto st4 = zwaan_seq_fork_prefix(ctx, 0, 3, 64, &reused_part);
    zwaan_eval_prefill(ctx, 3, p_alt.data(), 64, 64, true);
    bool ok4 = (st4 == ZWAAN_STATUS_OK) && get_logits(l_part);
    // 5. incompatible (invalid prefix len & nonexistent src seq fail closed)
    int32_t dummy = 0;
    auto st5a = zwaan_seq_fork_prefix(ctx, 99, 2, 16, &dummy);
    auto st5b = zwaan_seq_fork_prefix(ctx, 0, 2, 9999, &dummy);
    // 6. host_vs_device_migrate (GPU -> host 0 -> GPU 1 lossless round-trip)
    auto m_d2h = zwaan_kv_migrate_seq(ctx, 0, 0);
    auto m_h2d = zwaan_kv_migrate_seq(ctx, 0, 1);
    zwaan_eval_decode(ctx, 0, p1[127], 128, true);
    bool ok6 = (m_d2h == ZWAAN_STATUS_OK && m_h2d == ZWAAN_STATUS_OK) && get_logits(l_mig);
    zwaan_paged_kv_stats_t st = {sizeof(zwaan_paged_kv_stats_t), ZWAAN_ENGINE_ABI_VERSION};
    zwaan_kv_get_paged_stats(ctx, &st);

    double d_12 = (ok1 && ok2) ? max_abs_diff(l_first.data(), l_second.data(), (int)l_first.size()) : -1.0;
    double d_rep_mig = (ok3 && ok6) ? max_abs_diff(l_rep.data(), l_mig.data(), (int)l_rep.size()) : -1.0;
    bool ok = ok1 && ok2 && ok3 && ok4 && ok6 && st5a != ZWAAN_STATUS_OK && st5b != ZWAAN_STATUS_OK;
    std::printf("{\"status\":\"%s\",\"first_vs_second_mad\":%.6e,\"reused_full\":%d,\"reused_part\":%d,"
                "\"incompat_rc\":[%d,%d],\"mig_rc\":[%d,%d],\"rep_vs_mig_mad\":%.6e,"
                "\"prefix_hits\":%llu,\"cow_copies\":%llu,\"mig_d2h\":%llu,\"mig_h2d\":%llu}\n",
                ok ? "OK" : "FAIL", d_12, reused_full, reused_part, (int)st5a, (int)st5b,
                (int)m_d2h, (int)m_h2d, d_rep_mig, (unsigned long long)st.prefix_hits,
                (unsigned long long)st.cow_copies, (unsigned long long)st.mig_d2h_count, (unsigned long long)st.mig_h2d_count);
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    return ok ? 0 : 1;
}
"""


def _remote_wave3(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve()
    os.environ["Z10B_REMOTE_DIR"] = str(work)
    sys.path.insert(0, str(work))
    out_path = work / "wave3_result.json"
    by_key = {e["key"]: e for e in REAL_MODELS_MANIFEST}
    try:
        import colab_z10b_worker as zw  # type: ignore

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "c0_build", "alive": True})
        c0 = zw._stage_c0(expected_cand_sha=args.expected_cand_sha)
        if c0.get("status") != "PASS":
            _write_atomic(work / "closure_done.json", {"rc": 1, "phase": "c0", "error": c0.get("error"), "alive": False})
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 1, "alive": False})
            return 1

        bdir, ggml_dir, llama_src = work / "build_cand", work / "ggml_backend", work / "llama_ggml"
        subprocess.check_call(["cmake", "--build", str(bdir), f"-j{os.cpu_count() or 2}", "--target", "zwaan_native_ext"], timeout=600)
        unmod_clean = subprocess.run(["git", "-C", str(llama_src), "status", "--short"], text=True, capture_output=True, check=False).stdout.strip() == ""

        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "build_probes", "alive": True})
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
        shutil.copy2(ggml_dir / "libggml-cuda.so", lbuild / "bin/libggml-cuda.so")

        ps = {k: Path(f"/tmp/w3_{k}.cpp") for k in ("llama", "zwaan", "ext", "kv")}
        pb = {k: Path(f"/tmp/w3_{k}") for k in ps}
        ps["llama"].write_text(LLAMA_PROBE_CPP, encoding="utf-8")
        ps["zwaan"].write_text(ZWAAN_PROBE_CPP, encoding="utf-8")
        ps["ext"].write_text(EXT_PROBE_CPP, encoding="utf-8")
        ps["kv"].write_text(KV_REUSE_PROBE_CPP, encoding="utf-8")
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{llama_src / 'include'}", f"-I{llama_src / 'ggml/include'}",
                               str(ps["llama"]), f"-L{lbuild / 'bin'}", f"-Wl,-rpath,{lbuild / 'bin'}", "-lllama", "-lggml", "-lggml-base", "-o", str(pb["llama"])], timeout=120)
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(ps["zwaan"]),
                               f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
                               "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(pb["zwaan"])], timeout=120)
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(ps["ext"]),
                               f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
                               "-lzwaan_native_ext", "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(pb["ext"])], timeout=120)
        subprocess.check_call(["g++", "-std=c++17", "-O2", f"-I{work / 'src_cand/include'}", str(ps["kv"]),
                               f"-L{bdir / 'out'}", f"-L{ggml_dir}", f"-Wl,-rpath,{bdir / 'out'}", f"-Wl,-rpath,{ggml_dir}",
                               "-lzwaan_native_engine", "-lggml", "-lggml-base", "-o", str(pb["kv"])], timeout=120)

        zenv = zw._run_env(bdir, ggml_dir)
        lenv = zw._run_env(lbuild, lbuild / "bin")
        lenv["LD_LIBRARY_PATH"] = f"{lbuild / 'bin'}:{lenv['LD_LIBRARY_PATH']}"
        binary, models_dir = bdir / "z5_native_bench", work / "models"

        res: dict[str, Any] = {
            "schema_version": "zwaan.z10f.wave3.v1",
            "environment": "COLAB_INDEPENDENT_HW",
            "is_rtx_3050_ti": False,
            "hw": c0["hw"],
            "ggml_rev": c0["ggml_rev"],
            "ggml_unmodified_clean": unmod_clean,
            "deferred_notes": DEFERRED_NOTES,
            "sec_a_regression": [],
            "sec_b_lfm2_ref": None,
            "sec_c_plamo2_q80_ref": None,
            "sec_d_new_archs": [],
            "sec_e_kv_reuse_6": None,
            "status": "IN_PROGRESS",
        }
        _write_atomic(out_path, res)

        # (a) Post-pr33386 removal regression + (e) #39 6-workload KV reuse on qwen2_q40.
        for key in ("qwen2_q40", "gemma3_q40", "qwen35_q40"):
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_a_dense", "last": key, "alive": True})
            mp, dl = _download_model(by_key[key], models_dir)
            if mp is None:
                res["sec_a_regression"].append({"key": key, "status": "DOWNLOAD_FAILED", "dl": dl})
                continue
            arms = {f"rp_{v}": _strip_tokens(_run_z5_once(binary, zenv, mp, f"w3a_{key}_{v}", "cpu", 0, 512, 64, 32, extra_env={"ZWAAN_CPU_REPACK": v}, timeout=420)) for v in ("0", "1")}
            res["sec_a_regression"].append({"key": key, "mode": "cpu", "dl": dl, "arms": arms})
            if key == "qwen2_q40":
                _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_e_kv_reuse", "last": key, "alive": True})
                res["sec_e_kv_reuse_6"] = _run_probe([str(pb["kv"]), str(mp)], zenv, timeout=180)
            _write_atomic(out_path, res)
            mp.unlink(missing_ok=True)

        for key in ("olmoe_q40", "olmoe_q4km"):
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_a_moe", "last": key, "alive": True})
            mp, dl = _download_model(by_key[key], models_dir)
            if mp is None:
                res["sec_a_regression"].append({"key": key, "status": "DOWNLOAD_FAILED", "dl": dl})
                continue
            for vlbl, vargs in (("no_ec", []), ("ec256", ["--expert-cache", "lfu", "--expert-cache-slots", "256", "--expert-cache-cold"])):
                arms = {f"rp_{v}": _strip_tokens(_run_z5_once(binary, zenv, mp, f"w3a_{key}_{vlbl}_{v}", "moe-cpu", 99, 512, 64, 32, extra_args=vargs, extra_env={"ZWAAN_CPU_REPACK": v}, timeout=420)) for v in ("0", "1", "native")}
                res["sec_a_regression"].append({"key": key, "variant": vlbl, "mode": "moe-cpu", "dl": dl, "arms": arms})
                _write_atomic(out_path, res)
            mp.unlink(missing_ok=True)

        # (b) lfm2 post-NeoX vs llama.cpp 1579b02 & (c) plamo2 Q8_0 + new plamo2 tokenizer vs llama.cpp 1579b02.
        for label, entry in (("sec_b_lfm2_ref", by_key["lfm2"]), ("sec_c_plamo2_q80_ref", WAVE3_EXTRA_MANIFEST["plamo2_q80"])):
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": label, "last": entry["key"], "alive": True})
            mp, dl = _download_model(entry, models_dir)
            if mp is None:
                res[label] = {"status": "DOWNLOAD_FAILED", "dl": dl}
                _write_atomic(out_path, res)
                continue
            f_lc, f_lg, f_zc, f_zg = (Path(f"/tmp/w3_{entry['key']}_{s}.f32") for s in ("lc", "lg", "zc", "zg"))
            lc = _run_probe([str(pb["llama"]), "--model", str(mp), "--prompt", PROMPT_TEXT, "--ngl", "0", "--n-gen", "16", "--logits-out", str(f_lc)], lenv)
            pids = ",".join(str(x) for x in (lc.get("prompt_ids") or []))
            lg = _run_probe([str(pb["llama"]), "--model", str(mp), "--prompt-ids", pids, "--ngl", "99", "--n-gen", "16", "--logits-out", str(f_lg)], lenv) if pids else {"status": "SKIP"}
            zc = _run_probe([str(pb["zwaan"]), "--model", str(mp), "--prompt-ids", pids, "--ngl", "0", "--n-gen", "16", "--logits-out", str(f_zc)], zenv) if pids else {"status": "SKIP"}
            zg = _run_probe([str(pb["zwaan"]), "--model", str(mp), "--prompt-ids", pids, "--ngl", "99", "--n-gen", "16", "--logits-out", str(f_zg)], zenv) if pids else {"status": "SKIP"}
            res[label] = {
                "repo": entry["repo"], "rev": entry["rev"], "filename": entry["filename"], "dl": dl,
                "arms": {"llama_cpu": lc, "llama_gpu": lg, "zwaan_cpu": zc, "zwaan_gpu": zg},
                "logits_cmp": {
                    "llama_cpu_vs_zwaan_cpu": _compare_logits(f_lc, f_zc),
                    "llama_gpu_vs_zwaan_gpu": _compare_logits(f_lg, f_zg),
                    "llama_cpu_vs_llama_gpu": _compare_logits(f_lc, f_lg),
                },
                "tok_exact_cpu": bool(lc.get("gen_tokens") and lc.get("gen_tokens") == zc.get("gen_tokens")),
                "tok_exact_gpu": bool(lg.get("gen_tokens") and lg.get("gen_tokens") == zg.get("gen_tokens")),
            }
            for fp in (f_lc, f_lg, f_zc, f_zg):
                fp.unlink(missing_ok=True)
            _write_atomic(out_path, res)
            mp.unlink(missing_ok=True)

        # (d) Real-checkpoint validation for newly implemented extension & W4 archs.
        for key in ("bge_small", "nomic_embed", "jina_small", "modernbert", "embeddinggemma", "flan_t5_small", "qwen2vl_2b_mm", "bitnet_i2s", "mobilellm", "lfm3"):
            entry = WAVE3_EXTRA_MANIFEST[key]
            _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "sec_d_new_archs", "last": key, "alive": True})
            mp, dl = _download_model(entry, models_dir)
            if mp is None:
                res["sec_d_new_archs"].append({"key": key, "kind": entry["kind"], "status": "DOWNLOAD_FAILED", "dl": dl})
                _write_atomic(out_path, res)
                continue
            if entry["kind"] in ("encode", "encdec", "mm"):
                rc_cpu = _run_probe([str(pb["ext"]), "--kind", entry["kind"], "--model", str(mp), "--ngl", "0"], zenv, timeout=240)
                rc_gpu = _run_probe([str(pb["ext"]), "--kind", entry["kind"], "--model", str(mp), "--ngl", "99"], zenv, timeout=240)
                res["sec_d_new_archs"].append({"key": key, "kind": entry["kind"], "repo": entry["repo"], "rev": entry["rev"], "dl": dl, "cpu": rc_cpu, "gpu": rc_gpu})
            else:
                g = _strip_tokens(_run_z5_once(binary, zenv, mp, f"w3d_{key}_gpu", "gpu", 99, 512, 64, 16))
                c = _strip_tokens(_run_z5_once(binary, zenv, mp, f"w3d_{key}_cpu", "cpu", 0, 512, 64, 16, timeout=300))
                res["sec_d_new_archs"].append({"key": key, "kind": "gen", "repo": entry["repo"], "rev": entry["rev"], "dl": dl, "gpu": g, "cpu": c})
            _write_atomic(out_path, res)
            mp.unlink(missing_ok=True)

        for fp in (*ps.values(), *pb.values()):
            fp.unlink(missing_ok=True)
        res["status"] = "DONE"
        _write_atomic(out_path, res)
        _write_atomic(work / "closure_done.json", {"rc": 0, "mode": "wave3", "ggml_unmodified_clean": unmod_clean, "alive": False})
        _write_atomic(work / "closure_hb.json", {"ts": time.time(), "phase": "done", "rc": 0, "alive": False})
        return 0
    except Exception as exc:
        _write_atomic(work / "closure_done.json", {"rc": 1, "mode": "wave3_exception", "error": str(exc), "alive": False})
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
        with tempfile.TemporaryDirectory(prefix="z10f_w3_") as td:
            mk = Path(td) / "mk.py"
            mk.write_text("import os\nos.makedirs('/content/z10b', exist_ok=True)\nprint('OK')\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            for fn in ("colab_z10b_worker.py", "colab_z10f_real_models.py", "colab_z10f_ref_parity.py", "colab_z10f_wave3.py"):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(SCRIPT_DIR / fn), f"/content/z10b/{fn}")
            for lp, rp in ((cand_tar, "/content/z10b/src_cand.tar.gz"), (base_tar, "/content/z10b/src_base.tar.gz"), (src_meta_p, "/content/z10b/src_meta.json")):
                invoke_retry(90, 4, 3.0, "upload", "-s", args.session, str(lp), rp)
            cmd_args = ["/content/z10b/colab_z10f_wave3.py", "--remote-wave3", "--work-dir", "/content/z10b", "--expected-cand-sha", cand_sha]
            launch = Path(td) / "launch.py"
            launch.write_text(f"import subprocess, sys\np = subprocess.Popen([sys.executable, '-u', *{cmd_args!r}], stdin=subprocess.DEVNULL, stdout=open('/content/z10b/wave3.log','w'), stderr=subprocess.STDOUT, start_new_session=True)\nprint('PID=' + str(p.pid))\n", encoding="utf-8")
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
                if not synced and hb.get("phase") not in ("c0_build", "build_probes"):
                    for bname in ("c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log"):
                        _download_opt(args.session, f"/content/z10b/{bname}", out_dir / bname, 60, invoke)
                    synced = True
                _download_opt(args.session, "/content/z10b/wave3_result.json", out_dir / "wave3_result.json", 60, invoke)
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
            for rname in ("closure_done.json", "wave3_result.json", "c0_result.json", "hw_fingerprint.json", "build_fingerprints.json", "worker.log", "wave3.log"):
                _download_opt(args.session, f"/content/z10b/{rname}", out_dir / rname, 60, invoke)
            terminated = _stop_with_retries(args.session, invoke, retries=3, timeout=45)
        else:
            terminated = None
        cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage")) if started else cu_before
        if (out_dir / "wave3_result.json").is_file() and err_msg is None:
            outcome = str(json.loads((out_dir / "wave3_result.json").read_text(encoding="utf-8")).get("status", outcome))
        _write_atomic(out_dir / "host_outcome.json", {
            "outcome": outcome, "error": err_msg, "cand_sha": cand_sha, "engine_tree_sha": engine_tree_sha,
            "session": args.session, "session_terminated": terminated,
            "compute_units_before": cu_before, "compute_units_after": cu_after,
            "compute_units_delta": round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None,
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False,
        })
        print(f"[cleanup] session={args.session} terminated={terminated} outcome={outcome} err={err_msg}", flush=True)
    return 0 if outcome in ("PASS", "DONE") else 1


def _self_test() -> int:
    import re
    sha_re = re.compile(r"^[0-9a-f]{40}$")
    for k, e in WAVE3_EXTRA_MANIFEST.items():
        assert e["key"] == k and sha_re.match(e["rev"]), f"bad rev on {k}"
        assert e["filename"].endswith(".gguf") and e["size_bytes"] > 0
    assert {"bge_small", "nomic_embed", "jina_small", "modernbert", "embeddinggemma", "flan_t5_small", "qwen2vl_2b_mm", "bitnet_i2s", "mobilellm", "lfm3", "plamo2_q80"} == set(WAVE3_EXTRA_MANIFEST)
    assert "zwaan_encode_run" in EXT_PROBE_CPP and "zwaan_encdec_decode" in EXT_PROBE_CPP and "zwaan_mm_encode_media" in EXT_PROBE_CPP
    assert "zwaan_seq_fork_prefix" in KV_REUSE_PROBE_CPP and "zwaan_kv_migrate_seq" in KV_REUSE_PROBE_CPP
    assert "pp.host_blocks = 32;" in KV_REUSE_PROBE_CPP
    assert "errors=\"replace\"" in (SCRIPT_DIR / "colab_z10f_ref_parity.py").read_text(encoding="utf-8")
    total_gb = sum(e["size_bytes"] for e in WAVE3_EXTRA_MANIFEST.values()) / (1024 ** 3)
    print(f"colab_z10f_wave3 self-test PASS (extra_ckpts={len(WAVE3_EXTRA_MANIFEST)}, total_extra_gib={total_gb:.2f})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--remote-wave3", action="store_true")
    p.add_argument("--host-launch", action="store_true")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--expected-cand-sha", default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    p.add_argument("--out-dir", type=Path, default=Path("z10f-wave3-out"))
    p.add_argument("--session", default="zwaan-z10f-wave3-sm75")
    p.add_argument("--gpu", default="T4")
    p.add_argument("--poll-s", type=int, default=20)
    p.add_argument("--max-wait-s", type=int, default=2400)
    args = p.parse_args()
    if args.self_test:
        return _self_test()
    if args.remote_wave3:
        return _remote_wave3(args)
    if args.host_launch:
        return _host_launch(args)
    p.error("specify --self-test, --remote-wave3, or --host-launch")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
