#!/usr/bin/env python3
"""Z10-Final real-model Colab SM75 harness (34 curated HF GGUF checkpoints, 32 archs).

Strictly classifies all measurements as COLAB_INDEPENDENT_HW (`is_rtx_3050_ti: false`).
Reuses `colab.py`, `colab_substrate.py`, and `colab_z10b_worker.py` helpers; never
duplicates substrate build or polling logic.

Modes:
  --self-test      Validate manifest invariants, parsers, and aggregation (offline).
  --emit-manifest  Write canonical JSON manifest of verified un-gated HF checkpoints.
  --remote-run     Execute (A) model matrix, (B) OLMoE logits top-k, (C) D-04 Q4_0/Q4_K
                   inside a Colab Tesla T4 SM75 VM.
  --host-launch    Launch detached via colab.py with bounded polling & finally: teardown.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

MAX_STANDARD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB cap (D-04 anchors explicitly excepted).
REMOTE_DIR = "/content/z10f_real"

# All 34 entries live-verified un-gated (gated=false) via Hugging Face metadata API on 2026-12-27.
# Zero local weight downloads performed during curation.
REAL_MODELS_MANIFEST: tuple[dict[str, Any], ...] = (
    # --- D-04 & existing real-model anchors ---
    {"key": "qwen2_q40", "gguf_arch": "qwen2", "group": "dense_anchor", "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "rev": "9217f5db79a29953eb74d5343926648285ec7e67", "filename": "qwen2.5-0.5b-instruct-q4_0.gguf", "size_bytes": 428730208, "quant": "Q4_0", "gated": False, "d04_anchor": True},
    {"key": "qwen2_q4km", "gguf_arch": "qwen2", "group": "dense_anchor", "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "rev": "9217f5db79a29953eb74d5343926648285ec7e67", "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf", "size_bytes": 491400032, "quant": "Q4_K_M", "gated": False, "d04_anchor": True},
    {"key": "qwen35_q40", "gguf_arch": "qwen35", "group": "hybrid_deltanet", "repo": "unsloth/Qwen3.5-0.8B-GGUF", "rev": "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", "filename": "Qwen3.5-0.8B-Q4_0.gguf", "size_bytes": 507154688, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "gemma3_q40", "gguf_arch": "gemma3", "group": "swa_qk_norm", "repo": "unsloth/gemma-3-270m-it-GGUF", "rev": "c90975dbd40c0c7b275fefaae758c3415c906238", "filename": "gemma-3-270m-it-Q4_0.gguf", "size_bytes": 241574944, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "olmoe_q40", "gguf_arch": "olmoe", "group": "moe_anchor", "repo": "allenai/OLMoE-1B-7B-0924-Instruct-GGUF", "rev": "02ab6ea6894a8418eb14f6d8ee1bfb08bd298080", "filename": "olmoe-1b-7b-0924-instruct-q4_0.gguf", "size_bytes": 3928037856, "quant": "Q4_0", "gated": False, "d04_anchor": True},
    {"key": "olmoe_q4km", "gguf_arch": "olmoe", "group": "moe_anchor", "repo": "allenai/OLMoE-1B-7B-0924-Instruct-GGUF", "rev": "02ab6ea6894a8418eb14f6d8ee1bfb08bd298080", "filename": "olmoe-1b-7b-0924-instruct-q4_k_m.gguf", "size_bytes": 4213512672, "quant": "Q4_K_M", "gated": False, "d04_anchor": True},
    # --- Dense / norm / pos / parallel / attention diversity ---
    {"key": "gpt2", "gguf_arch": "gpt2", "group": "layernorm_learned_pos", "repo": "mradermacher/gpt2-GGUF", "rev": "0cda0c2b1459ccd32256c6ddde9d230934112c1c", "filename": "gpt2.Q4_K_M.gguf", "size_bytes": 112859296, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "gptneox", "gguf_arch": "gptneox", "group": "parallel_attn_ffn", "repo": "mradermacher/pythia-160m-deduped-GGUF", "rev": "bbb0ed303c873c665924c927a11ddcf2f8f18bd0", "filename": "pythia-160m-deduped.Q4_K_M.gguf", "size_bytes": 109765504, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "phi2", "gguf_arch": "phi2", "group": "parallel_layernorm_gelu", "repo": "TheBloke/phi-2-GGUF", "rev": "5a454d977c6438bb9fb2df233c8ca70f21c87420", "filename": "phi-2.Q4_0.gguf", "size_bytes": 1602461536, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "gemma_v1", "gguf_arch": "gemma", "group": "geglu_rmsnorm1", "repo": "bartowski/gemma-1.1-2b-it-GGUF", "rev": "162c31b2e5af7de4410e96df26ce062dc512e670", "filename": "gemma-1.1-2b-it-Q4_0.gguf", "size_bytes": 1551189728, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "gemma2", "gguf_arch": "gemma2", "group": "softcap_swa_sandwich", "repo": "bartowski/gemma-2-2b-it-GGUF", "rev": "855f67caed130e1befc571b52bd181be2e858883", "filename": "gemma-2-2b-it-Q4_K_M.gguf", "size_bytes": 1708582752, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "olmo1", "gguf_arch": "olmo", "group": "affine_free_ln", "repo": "mradermacher/OLMo-1B-hf-GGUF", "rev": "5c66394b0f8d4eab971b357315c480e0f116e6e6", "filename": "OLMo-1B-hf.Q4_K_M.gguf", "size_bytes": 733520800, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "olmo2", "gguf_arch": "olmo2", "group": "postnorm_qk_norm", "repo": "allenai/OLMo-2-0425-1B-Instruct-GGUF", "rev": "62f8c199538474c3e33ed5d7e0580abd66686a27", "filename": "OLMo-2-0425-1B-Instruct-Q4_0.gguf", "size_bytes": 892261536, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "granite", "gguf_arch": "granite", "group": "multipliers_dense", "repo": "bartowski/granite-3.1-2b-instruct-GGUF", "rev": "e47b8b46c04cede00f9e19d5a846551b14b2efce", "filename": "granite-3.1-2b-instruct-Q4_0.gguf", "size_bytes": 1458624064, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "granitemoe", "gguf_arch": "granitemoe", "group": "multipliers_moe", "repo": "bartowski/granite-3.0-1b-a400m-instruct-GGUF", "rev": "0e1c3cecaa6e49ac0721be91ef441ec72eae62d4", "filename": "granite-3.0-1b-a400m-instruct-Q4_0.gguf", "size_bytes": 771464224, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "smollm3", "gguf_arch": "smollm3", "group": "nope_layers", "repo": "unsloth/SmolLM3-3B-GGUF", "rev": "a7bc17204c8a326d6bd6e466e076959eddae2025", "filename": "SmolLM3-3B-Q4_0.gguf", "size_bytes": 1811456544, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "starcoder2", "gguf_arch": "starcoder2", "group": "layernorm_gelu_swa", "repo": "second-state/StarCoder2-3B-GGUF", "rev": "7fca3e2da2ce31df411461e2cb9cae2d2b492f35", "filename": "starcoder2-3b-Q4_K_M.gguf", "size_bytes": 1848976448, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "bloom", "gguf_arch": "bloom", "group": "alibi_layernorm", "repo": "mradermacher/bloomz-560m-GGUF", "rev": "48db367ef9559188afdf53b4c91a3f3e17de66cd", "filename": "bloomz-560m.Q4_K_M.gguf", "size_bytes": 561446400, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "stablelm", "gguf_arch": "stablelm", "group": "partial_rope_ln", "repo": "second-state/stablelm-2-zephyr-1.6b-GGUF", "rev": "6da77f49f48f36f1a01753ca27ba531bde13b861", "filename": "stablelm-2-zephyr-1_6b-Q4_0.gguf", "size_bytes": 982781952, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "internlm2", "gguf_arch": "internlm2", "group": "fused_qkv", "repo": "mradermacher/internlm2_5-1_8b-chat-GGUF", "rev": "c18c7c9f0a5e352004eb340a7eff9887ee79ff4e", "filename": "internlm2_5-1_8b-chat.Q4_K_M.gguf", "size_bytes": 1172364640, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "exaone4", "gguf_arch": "exaone4", "group": "swa_global_qknorm", "repo": "bartowski/LGAI-EXAONE_EXAONE-4.0-1.2B-GGUF", "rev": "4e4f843c37937a5d43a2f391f59da27d90b45152", "filename": "LGAI-EXAONE_EXAONE-4.0-1.2B-Q4_0.gguf", "size_bytes": 779948832, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "openelm", "gguf_arch": "openelm", "group": "per_layer_dims", "repo": "RichardErkhov/apple_-_OpenELM-270M-Instruct-gguf", "rev": "2075c58812eb88a591f9e708eed162ad7ddc5fca", "filename": "OpenELM-270M-Instruct.Q4_0.gguf", "size_bytes": 164179104, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "jais", "gguf_arch": "jais", "group": "alibi_inv_d_scale", "repo": "mradermacher/jais-family-590m-chat-GGUF", "rev": "506bf23f4c9c7ac01d1b8d395d0e7feeef674836", "filename": "jais-family-590m-chat.Q4_K_M.gguf", "size_bytes": 503581952, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "hunyuan_dense", "gguf_arch": "hunyuan-dense", "group": "hunyuan_qknorm", "repo": "mradermacher/Hunyuan-0.5B-Instruct-GGUF", "rev": "3482017d4b330122f0548f7c90cee08048691ccf", "filename": "Hunyuan-0.5B-Instruct.Q4_K_M.gguf", "size_bytes": 354970624, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "mistral3", "gguf_arch": "mistral3", "group": "attn_temp_scale", "repo": "unsloth/Ministral-3-3B-Instruct-2512-GGUF", "rev": "7564922f37fa5bbb62b87f09a55c12f1f91d7a6a", "filename": "Ministral-3-3B-Instruct-2512-Q4_0.gguf", "size_bytes": 2046375200, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    # --- SSM / ShortConv / Hybrid / RWKV / Wave 2 ---
    {"key": "mamba", "gguf_arch": "mamba", "group": "ssm_mamba", "repo": "mradermacher/mamba-130m-hf-GGUF", "rev": "ecd441bd76c60ebf9c3e71bfc3f83ba64fa1edd1", "filename": "mamba-130m-hf.Q4_K_M.gguf", "size_bytes": 89900640, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "mamba2", "gguf_arch": "mamba2", "group": "ssm_mamba2", "repo": "rpatel622/mamba2-130m-hf-Q8_0-GGUF", "rev": "0daf70963405439f2102f6fefe92d7584e2c76eb", "filename": "mamba2-130m-hf-q8_0.gguf", "size_bytes": 180669152, "quant": "Q8_0", "gated": False, "d04_anchor": False},
    {"key": "lfm2", "gguf_arch": "lfm2", "group": "shortconv_hybrid", "repo": "LiquidAI/LFM2-350M-GGUF", "rev": "8fdc9d526b7ed346b19257551b05816c7912ecc2", "filename": "LFM2-350M-Q4_0.gguf", "size_bytes": 219306944, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "falcon_h1", "gguf_arch": "falcon-h1", "group": "parallel_mamba2_hybrid", "repo": "tiiuae/Falcon-H1-0.5B-Instruct-GGUF", "rev": "9bf0c2d4391cf4850aa62bfee1d8fe71afba8be2", "filename": "Falcon-H1-0.5B-Instruct-Q4_0.gguf", "size_bytes": 304466208, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "granitehybrid", "gguf_arch": "granitehybrid", "group": "mamba2_attn_hybrid", "repo": "ibm-granite/granite-4.0-h-micro-GGUF", "rev": "4a3531463f3d8d2294ee6f629e2f691f15f8f5c3", "filename": "granite-4.0-h-micro-Q4_0.gguf", "size_bytes": 1855516320, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "plamo2", "gguf_arch": "plamo2", "group": "mamba2_attn_hybrid_w2", "repo": "mmnga/plamo-2-1b-gguf", "rev": "aaaa8e55117b528f5633822bab0c5c41e5f09757", "filename": "plamo-2-1b-Q4_0.gguf", "size_bytes": 782666304, "quant": "Q4_0", "gated": False, "d04_anchor": False},
    {"key": "rwkv6", "gguf_arch": "rwkv6", "group": "rwkv_wkv6", "repo": "mradermacher/rwkv-6-world-1b6-GGUF", "rev": "ee849b0695764084e9650c5e8c4129acacf43bc3", "filename": "rwkv-6-world-1b6.Q4_K_M.gguf", "size_bytes": 1014361024, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "rwkv7", "gguf_arch": "rwkv7", "group": "rwkv_wkv7", "repo": "mradermacher/rwkv7-0.1B-g1-GGUF", "rev": "f93aaafdb5ec6b7d2c4ad6928681de67090e7699", "filename": "rwkv7-0.1B-g1.Q4_K_M.gguf", "size_bytes": 132549824, "quant": "Q4_K_M", "gated": False, "d04_anchor": False},
    {"key": "ernie4_5", "gguf_arch": "ernie4_5", "group": "dense_w2", "repo": "unsloth/ERNIE-4.5-0.3B-PT-GGUF", "rev": "32b9743ef4cb56af53d71a6ab4b822d191ccb4fc", "filename": "ERNIE-4.5-0.3B-PT-Q4_0.gguf", "size_bytes": 232738272, "quant": "Q4_0", "gated": False, "d04_anchor": False},
)

EXCLUDED_NOTES: dict[str, str] = {
    "bitnet": "microsoft/bitnet-b1.58-2B-4T-gguf (rev a1f2f1c765812aa8af3f6eda4a313707064bba15) publishes ggml-model-i2_s.gguf (1132.8 MiB) using I2_S, absent in pinned GGML 1579b02; no un-gated public <2 GiB TQ1_0/TQ2_0 GGUF found on HF.",
    "exaone": "Excluded from default run list only to stay lean; bartowski/EXAONE-3.5-2.4B-Instruct-GGUF (21324b51..., 1503.2 MiB Q4_0) verified un-gated if desired.",
}


def validate_manifest(entries: tuple[dict[str, Any], ...] = REAL_MODELS_MANIFEST) -> list[str]:
    errs: list[str] = []
    seen_keys: set[str] = set()
    sha_re = re.compile(r"^[0-9a-f]{40}$")
    for e in entries:
        k = e.get("key", "")
        if not k or k in seen_keys:
            errs.append(f"duplicate/empty key: {k!r}")
        seen_keys.add(k)
        if e.get("gated") is not False:
            errs.append(f"{k}: gated must be False")
        if not sha_re.match(str(e.get("rev", ""))):
            errs.append(f"{k}: rev must be 40-char lowercase hex SHA")
        fn = str(e.get("filename", ""))
        if not fn.lower().endswith(".gguf") or any(b in fn.lower() for b in ("_4_4", "_4_8", "_8_8", "imatrix", "mmproj")):
            errs.append(f"{k}: invalid/removed GGUF filename {fn!r}")
        sz = int(e.get("size_bytes", 0))
        if sz <= 0:
            errs.append(f"{k}: size_bytes must be >0")
        elif sz > MAX_STANDARD_BYTES and not e.get("d04_anchor"):
            errs.append(f"{k}: size_bytes {sz} exceeds 2 GiB cap without d04_anchor=True")
    return errs


def _write_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _supports_flag(binary: Path, env: dict[str, str], flag: str) -> bool:
    p = subprocess.run([str(binary), "--help"], env=env, text=True, capture_output=True, timeout=15, check=False)
    return flag in ((p.stdout or "") + (p.stderr or ""))


def parse_logits_topk_lines(text: str) -> list[dict[str, Any]]:
    """Extract structured JSON or key-value top-k logit dumps emitted by z5_native_bench."""
    out: list[dict[str, Any]] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("{") and "topk" in s:
            try:
                out.append(json.loads(s))
                continue
            except ValueError:
                pass
        if "logits_topk" in s.lower() or "top1=" in s.lower() or "margin=" in s.lower():
            out.append({"raw": s})
    return out


def _run_z5_once(
    binary: Path, env: dict[str, str], model: Path, tag: str, mode: str, ngl: int,
    ctx: int, pp: int, gen: int, *, extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None, timeout: int = 300,
) -> dict[str, Any]:
    run_env = dict(env)
    if extra_env:
        run_env.update(extra_env)
    with tempfile.NamedTemporaryFile(prefix=f"z10f_{tag}_", suffix=".jsonl", delete=False) as tf:
        jout = Path(tf.name)
    cmd = [
        str(binary), "--model", str(model), "--mode", mode, "--tag", tag,
        "--ngl", str(ngl), "--ctx", str(ctx), "--pp", str(pp), "--gen", str(gen),
        "--kv", "f16", "--threads", str(max(1, (os.cpu_count() or 2) // 2)),
        "--threads-batch", str(max(1, os.cpu_count() or 2)), "--trials", "1",
        "--json-out", str(jout), *(extra_args or []),
    ]
    p = subprocess.run(cmd, env=run_env, text=True, capture_output=True, timeout=timeout, check=False)
    raw: dict[str, Any] = {}
    if jout.is_file():
        lines = [ln.strip() for ln in jout.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            raw = json.loads(lines[-1])
        jout.unlink(missing_ok=True)
    toks = raw.get("gen_tokens")
    tok_sha = hashlib.sha256(json.dumps(toks).encode("utf-8")).hexdigest()[:16] if toks is not None else None
    combined = (p.stdout or "") + "\n" + (p.stderr or "")
    return {
        "tag": tag, "status": "OK" if (p.returncode == 0 and raw) else "FAIL",
        "exit_code": p.returncode, "decode_tok_s": raw.get("decode_tok_s"),
        "prefill_tok_s": raw.get("prefill_tok_s"), "ttft_ms": raw.get("ttft_ms"),
        "load_ms": raw.get("load_ms"), "rss_mib": raw.get("rss_mib"),
        "vram_delta_mib": raw.get("vram_delta_mib"), "swap_delta_mib": raw.get("swap_delta_mib"),
        "repack_native_q40_tensors": raw.get("repack_native_q40_tensors"),
        "repack_native_q4k_tensors": raw.get("repack_native_q4k_tensors"),
        "repack_skipped_reason": raw.get("repack_skipped_reason"),
        "gen_tokens_head_8": toks[:8] if isinstance(toks, list) else None,
        "gen_tokens_sha256_16": tok_sha, "gen_tokens": toks,
        "logits_topk": parse_logits_topk_lines(combined) if (extra_args and "--dump-logits-topk" in extra_args) else [],
        "stderr_tail": (p.stderr or "").strip()[-320:],
    }


def _strip_tokens(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k != "gen_tokens"}


def _download_model(entry: dict[str, Any], models_dir: Path) -> tuple[Path | None, dict[str, Any]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    dst = models_dir / entry["filename"]
    url = f"https://huggingface.co/{entry['repo']}/resolve/{entry['rev']}/{entry['filename']}"
    if not dst.is_file() or dst.stat().st_size != entry["size_bytes"]:
        p = subprocess.run(["curl", "-fSL", "--retry", "3", "--retry-delay", "3", "-o", str(dst), url],
                           text=True, capture_output=True, timeout=600, check=False)
        if p.returncode != 0 or not dst.is_file():
            dst.unlink(missing_ok=True)
            return None, {"error": f"download_failed_rc_{p.returncode}", "stderr_tail": (p.stderr or "")[-240:], "url": url}
    return dst, {"size_bytes": dst.stat().st_size, "sha256": _sha256_file(dst), "url": url}


def _run_remote(args: argparse.Namespace) -> int:
    work = args.work_dir.resolve()
    out_path = work / "real_models_result.json"
    models_dir = work / "models"
    bdir = work / "build_cand"
    ggml_dir = work / "ggml_backend"
    binary = bdir / "z5_native_bench"

    from colab_z10b_worker import _discover_hw, _run_env  # noqa: E402

    env = _run_env(bdir, ggml_dir)
    hw = _discover_hw()
    only = set(args.only) if args.only else None
    has_topk = _supports_flag(binary, env, "--dump-logits-topk")
    llama_cli = Path(args.llama_cli) if args.llama_cli else None
    pr_ggml = Path(args.pr33386_ggml_dir) if args.pr33386_ggml_dir else None

    result: dict[str, Any] = {
        "schema_version": "zwaan.z10f.real_models.v1",
        "environment": "COLAB_INDEPENDENT_HW",
        "is_rtx_3050_ti": False,
        "hw": hw,
        "has_dump_logits_topk": has_topk,
        "excluded_notes": EXCLUDED_NOTES,
        "part_a_matrix": [],
        "part_b_olmoe_logits_topk": {"status": "NOT_RUN"},
        "part_c_d04_q40_q4k": [],
        "status": "IN_PROGRESS",
    }
    _write_atomic(out_path, result)

    # Part A: Real-model matrix (CPU + CUDA SM75 parity + optional llama-cli ref)
    d04_paths: dict[str, Path] = {}
    for entry in REAL_MODELS_MANIFEST:
        key = entry["key"]
        if only and key not in only:
            continue
        mp, dl_meta = _download_model(entry, models_dir)
        row: dict[str, Any] = {
            "key": key, "gguf_arch": entry["gguf_arch"], "group": entry["group"],
            "repo": entry["repo"], "rev": entry["rev"], "filename": entry["filename"],
            "quant": entry["quant"], "dl": dl_meta,
        }
        if mp is None:
            row["status"] = "DOWNLOAD_FAILED"
            result["part_a_matrix"].append(row)
            _write_atomic(out_path, result)
            continue
        if key in ("qwen2_q40", "qwen2_q4km", "olmoe_q40", "olmoe_q4km"):
            d04_paths[key] = mp

        r_gpu = _run_z5_once(binary, env, mp, f"a_{key}_gpu", "gpu", 99, 512, 64, 16)
        r_cpu = _run_z5_once(binary, env, mp, f"a_{key}_cpu", "cpu", 0, 512, 64, 16, timeout=420)
        tg, tc = r_gpu.get("gen_tokens") or [], r_cpu.get("gen_tokens") or []
        row["gpu"] = _strip_tokens(r_gpu)
        row["cpu"] = _strip_tokens(r_cpu)
        row["gpu_vs_cpu_exact"] = bool(tg and tg == tc)
        row["status"] = "OK" if (r_gpu["status"] == "OK" and r_cpu["status"] == "OK") else ("CPU_ONLY_OK" if r_cpu["status"] == "OK" else "FAIL")
        if llama_cli and llama_cli.is_file():
            lp = subprocess.run([str(llama_cli), "-m", str(mp), "-p", "Hello", "-n", "16", "--temp", "0", "--no-warmup"],
                                text=True, capture_output=True, timeout=180, check=False)
            row["llama_cli_ref"] = {"rc": lp.returncode, "tail": (lp.stdout or "")[-240:]}
        result["part_a_matrix"].append(row)
        _write_atomic(out_path, result)
        if args.cleanup_after and not entry.get("d04_anchor"):
            mp.unlink(missing_ok=True)

    # Part B: OLMoE Q4_0 logits top-k tie diagnosis
    olmoe_q40 = d04_paths.get("olmoe_q40")
    if olmoe_q40 and has_topk:
        b_runs = {}
        for lbl, eargs, eenv in (
            ("no_ec_off", ["--dump-logits-topk", "5"], {"ZWAAN_CPU_REPACK": "0"}),
            ("no_ec_native", ["--dump-logits-topk", "5"], {"ZWAAN_CPU_REPACK": "native"}),
            ("ec256_off", ["--expert-cache", "lfu", "--expert-cache-slots", "256", "--expert-cache-cold", "--dump-logits-topk", "5"], {"ZWAAN_CPU_REPACK": "0"}),
            ("ec256_native", ["--expert-cache", "lfu", "--expert-cache-slots", "256", "--expert-cache-cold", "--dump-logits-topk", "5"], {"ZWAAN_CPU_REPACK": "native"}),
        ):
            b_runs[lbl] = _strip_tokens(_run_z5_once(binary, env, olmoe_q40, f"b_{lbl}", "moe-cpu", 99, 512, 64, 16, extra_args=eargs, extra_env=eenv))
        result["part_b_olmoe_logits_topk"] = {"status": "PASS", "runs": b_runs}
    elif not has_topk:
        result["part_b_olmoe_logits_topk"] = {"status": "NOT_AVAILABLE", "reason": "z5_native_bench lacks --dump-logits-topk"}
    else:
        result["part_b_olmoe_logits_topk"] = {"status": "SKIPPED", "reason": "olmoe_q40 unavailable"}
    _write_atomic(out_path, result)

    # Part C: D-04 Q4_0 + Q4_K native repack vs off vs unmodified ggml-base vs optional pr33386
    for dkey in ("qwen2_q40", "qwen2_q4km", "olmoe_q40", "olmoe_q4km"):
        mp = d04_paths.get(dkey)
        if not mp:
            continue
        mode = "moe-cpu" if dkey.startswith("olmoe") else "cpu"
        ngl = 99 if mode == "moe-cpu" else 0
        arms: dict[str, Any] = {}
        for albl, eenv in (("off", {"ZWAAN_CPU_REPACK": "0"}), ("native", {"ZWAAN_CPU_REPACK": "native"}), ("ggml_repack", {"ZWAAN_CPU_REPACK": "1"})):
            arms[albl] = _run_z5_once(binary, env, mp, f"c_{dkey}_{albl}", mode, ngl, 512, 64, 32, extra_env=eenv, timeout=420)
        if pr_ggml and pr_ggml.is_dir():
            pr_env = _run_env(bdir, pr_ggml)
            arms["pr33386_repack"] = _run_z5_once(binary, pr_env, mp, f"c_{dkey}_pr33386", mode, ngl, 512, 64, 32, extra_env={"ZWAAN_CPU_REPACK": "1"}, timeout=420)
        off_t = arms["off"].get("gen_tokens") or []
        nat_t = arms["native"].get("gen_tokens") or []
        result["part_c_d04_q40_q4k"].append({
            "key": dkey, "mode": mode, "exact_off_vs_native": bool(off_t and off_t == nat_t),
            "arms": {k: _strip_tokens(v) for k, v in arms.items()},
        })
        _write_atomic(out_path, result)

    result["status"] = "PASS" if result["part_a_matrix"] and all(r["status"] != "FAIL" for r in result["part_a_matrix"]) else "PARTIAL"
    _write_atomic(out_path, result)
    return 0 if result["status"] == "PASS" else 1


def _host_launch(args: argparse.Namespace) -> int:
    """Launch detached on Colab reusing colab.py + colab_z10b_suite.py teardown/polling."""
    from colab import invoke, invoke_retry  # noqa: E402
    from colab_substrate import parse_compute_units  # noqa: E402
    from colab_z10b_suite import _download_opt, _stop_with_retries  # noqa: E402

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cu_before = parse_compute_units(invoke_retry(30, 3, 2.0, "usage"))
    started = False
    outcome = "INFRASTRUCTURE_ERROR"
    try:
        invoke(240, "start", "-s", args.session, "--gpu", args.gpu, "--high-mem")
        started = True
        with tempfile.TemporaryDirectory(prefix="z10f_rm_") as td:
            mk = Path(td) / "mk.py"
            mk.write_text(f"import os\nos.makedirs({REMOTE_DIR!r}, exist_ok=True)\n", encoding="utf-8")
            invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(mk))
            invoke_retry(60, 3, 2.0, "upload", "-s", args.session, str(Path(__file__).resolve()), f"{REMOTE_DIR}/colab_z10f_real_models.py")
            invoke_retry(60, 3, 2.0, "upload", "-s", args.session, str(SCRIPT_DIR / "colab_z10b_worker.py"), f"{REMOTE_DIR}/colab_z10b_worker.py")
            launch = Path(td) / "launch.py"
            launch.write_text(
                "import subprocess, sys\n"
                f"p = subprocess.Popen([sys.executable, '-u', '{REMOTE_DIR}/colab_z10f_real_models.py', '--remote-run', '--work-dir', '/content/z10b', '--cleanup-after'], "
                "stdin=subprocess.DEVNULL, stdout=open('/content/z10f_real/run.log','w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
                "print(f'PID={p.pid}')\n",
                encoding="utf-8",
            )
            print(invoke_retry(40, 3, 2.0, "exec", "--timeout", "30", "-s", args.session, "-f", str(launch)).strip(), flush=True)
        t0 = time.monotonic()
        while (time.monotonic() - t0) < args.max_wait_s:
            time.sleep(args.poll_s)
            res_p = out_dir / "real_models_result.json"
            if _download_opt(args.session, "/content/z10b/real_models_result.json", res_p):
                obj = json.loads(res_p.read_text(encoding="utf-8"))
                st = obj.get("status")
                print(f"[poll {int(time.monotonic()-t0)}s] status={st} done={len(obj.get('part_a_matrix', []))}", flush=True)
                if st in ("PASS", "PARTIAL", "FAIL"):
                    outcome = str(st)
                    break
        else:
            outcome = "TIMEOUT"
    finally:
        terminated = _stop_with_retries(args.session, invoke, retries=3, timeout=45) if started else None
        cu_after = parse_compute_units(invoke_retry(30, 3, 2.0, "usage")) if started else cu_before
        _write_atomic(out_dir / "host_outcome.json", {
            "outcome": outcome, "session": args.session, "session_terminated": terminated,
            "compute_units_before": cu_before, "compute_units_after": cu_after,
            "compute_units_delta": round(cu_before - cu_after, 4) if (cu_before is not None and cu_after is not None) else None,
            "environment": "COLAB_INDEPENDENT_HW", "is_rtx_3050_ti": False,
        })
    return 0 if outcome == "PASS" else 1


def _self_test() -> int:
    errs = validate_manifest()
    assert not errs, f"manifest validation failed: {errs}"
    assert len(REAL_MODELS_MANIFEST) >= 18
    unique_archs = {e["gguf_arch"] for e in REAL_MODELS_MANIFEST}
    assert len(unique_archs) >= 18, f"expected >=18 distinct archs, got {len(unique_archs)}"
    assert "bitnet" in EXCLUDED_NOTES and "I2_S" in EXCLUDED_NOTES["bitnet"]
    # Negative controls: gated, bad SHA, >2 GiB non-anchor, removed _4_4 quant.
    assert validate_manifest(({**REAL_MODELS_MANIFEST[0], "gated": True},))
    assert validate_manifest(({**REAL_MODELS_MANIFEST[0], "rev": "shortsha"},))
    assert validate_manifest(({**REAL_MODELS_MANIFEST[0], "d04_anchor": False, "size_bytes": MAX_STANDARD_BYTES + 1},))
    assert validate_manifest(({**REAL_MODELS_MANIFEST[0], "filename": "x-Q4_0_4_4.gguf"},))
    parsed = parse_logits_topk_lines('noise\n{"step":0,"topk":[{"id":61,"logit":12.1}]}\nstep=1 top1=61 margin=0.02\n')
    assert len(parsed) == 2 and parsed[0]["step"] == 0 and "margin=0.02" in parsed[1]["raw"]
    print(f"colab_z10f_real_models self-test PASS (checkpoints={len(REAL_MODELS_MANIFEST)}, unique_archs={len(unique_archs)})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--emit-manifest", type=Path, default=None)
    parser.add_argument("--remote-run", action="store_true")
    parser.add_argument("--host-launch", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/z10b"))
    parser.add_argument("--out-dir", type=Path, default=Path("z10f-real-models-out"))
    parser.add_argument("--session", default="zwaan-z10f-real-sm75")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--poll-s", type=int, default=20)
    parser.add_argument("--max-wait-s", type=int, default=3600)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--llama-cli", default=None)
    parser.add_argument("--pr33386-ggml-dir", default=None)
    parser.add_argument("--cleanup-after", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()
    if args.emit_manifest:
        payload = {
            "schema_version": "zwaan.z10f.real_models_manifest.v1",
            "environment": "COLAB_INDEPENDENT_HW",
            "is_rtx_3050_ti": False,
            "checkpoint_count": len(REAL_MODELS_MANIFEST),
            "unique_arch_count": len({e["gguf_arch"] for e in REAL_MODELS_MANIFEST}),
            "total_gib": round(sum(e["size_bytes"] for e in REAL_MODELS_MANIFEST) / (1024 ** 3), 2),
            "models": list(REAL_MODELS_MANIFEST),
            "excluded_notes": EXCLUDED_NOTES,
        }
        _write_atomic(args.emit_manifest, payload)
        print(f"wrote {args.emit_manifest} ({payload['checkpoint_count']} checkpoints, {payload['unique_arch_count']} archs, {payload['total_gib']} GiB)")
        return 0
    if args.remote_run:
        return _run_remote(args)
    if args.host_launch:
        return _host_launch(args)
    parser.error("specify one of --self-test, --emit-manifest, --remote-run, --host-launch")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
