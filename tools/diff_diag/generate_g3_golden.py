#!/usr/bin/env python3
"""Deterministic G3 Golden Reference generator for Qwen2.5-0.5B-Instruct (G2.6).

Runs `llama_oracle_diff_diag --g3-golden` over F16, Q4_0, and Q4_K_M variants on a fixed
prompt, verifies every required forward-pass stage is captured (token IDs, embeddings,
RMSNorm, Q/K/V projections, RoPE, attention, FFN, residuals, final norm, logits, KV state,
greedy decode sequence), and emits a compact commit-safe JSON manifest (leaving raw .bin
tensor dumps strictly inside `scratch/`).
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

REQUIRED_STAGE_PATTERNS = {
    "embeddings": r"^inp_embd occ=0 ",
    "rms_norm_attn": r"^attn_norm-0 occ=0 ",
    "q_proj_raw": r"^Qcur-0 occ=0 ",
    "k_proj_raw": r"^Kcur-0 occ=0 ",
    "v_proj": r"^Vcur-0 occ=0 ",
    "q_rope": r"^Qcur-0 occ=1 ",
    "k_rope": r"^Kcur-0 occ=1 ",
    "attention_out": r"^(?:attn_out|kqv_out|__fattn__)-0 occ=0 ",
    "residual_attn": r"^ffn_inp-0 occ=0 ",
    "rms_norm_ffn": r"^ffn_norm-0 occ=0 ",
    "ffn_out": r"^ffn_out-0 occ=0 ",
    "residual_layer_out": r"^l_out-0 occ=0 ",
    "final_layer_out": r"^l_out-23 occ=0 ",
    "final_norm": r"^result_norm occ=0 ",
    "logits": r"^result_output occ=0 ",
}

DEFAULT_PROMPT = "Explain in one clear sentence why memory bandwidth limits LLM token generation:"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def parse_tensor_log(log_path: Path) -> list[dict]:
    entries = []
    pat = re.compile(
        r"^(?P<name>\S+) occ=(?P<occ>\d+) type=(?P<type>-?\d+) "
        r"shape=\[(?P<shape>[^\]]+)\] bytes=(?P<bytes>\d+) "
        r"fnv64=(?P<fnv64>[0-9a-f]+) l2=(?P<l2>[-+0-9.eE]+) "
        r"max=(?P<max>[-+0-9.eE]+) head=\[(?P<head>[^\]]*)\]"
    )
    for line in log_path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        entries.append({
            "name": m.group("name"),
            "occ": int(m.group("occ")),
            "type": int(m.group("type")),
            "shape": [int(x) for x in m.group("shape").split(",")],
            "bytes": int(m.group("bytes")),
            "fnv64": m.group("fnv64"),
            "l2": float(m.group("l2")),
            "max_abs": float(m.group("max")),
            "head": [float(x) for x in m.group("head").split(",") if x],
        })
    return entries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-bin", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dump-root", required=True, help="Local scratch dir for raw .bin tensor dumps (not committed)")
    ap.add_argument("--manifest-out", required=True, help="Compact JSON manifest output path")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--decode-steps", type=int, default=16)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--kv-type", default="f16")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    dump_root = Path(args.dump_root)
    dump_root.mkdir(parents=True, exist_ok=True)

    variants = [
        ("f16", model_dir / "qwen2.5-0.5b-instruct-fp16.gguf"),
        ("q4_0", model_dir / "qwen2.5-0.5b-instruct-q4_0.gguf"),
        ("q4_k_m", model_dir / "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    ]

    manifest = {
        "schema": "argus_g3_golden_manifest_v1",
        "model_family": "Qwen2.5-0.5B-Instruct",
        "source_repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "source_revision": "9217f5db79a29953eb74d5343926648285ec7e67",
        "prompt": args.prompt,
        "decode_steps": args.decode_steps,
        "ngl": args.ngl,
        "kv_type": args.kv_type,
        "variants": {},
    }

    for tag, mpath in variants:
        if not mpath.is_file():
            raise FileNotFoundError(f"missing Qwen2.5-0.5B variant: {mpath}")
        out_dir = dump_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            args.diag_bin,
            "--model", str(mpath),
            "--out", str(out_dir),
            "--prompt", args.prompt,
            "--n-ctx", "512",
            "--n-ubatch", "256",
            "--decode", str(args.decode_steps),
            "--ngl", str(args.ngl),
            "--kv-type", args.kv_type,
            "--g3-golden",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"llama_oracle_diff_diag failed for {tag}:\n{res.stderr[-2000:]}")

        log_text = (out_dir / "tensor_log.txt").read_text(encoding="utf-8")
        missing_stages = [
            stage for stage, regex in REQUIRED_STAGE_PATTERNS.items()
            if not re.search(regex, log_text, re.MULTILINE)
        ]
        entries = parse_tensor_log(out_dir / "tensor_log.txt")
        prompt_ids = [
            int(x) for x in (out_dir / "prompt_ids.txt").read_text(encoding="utf-8").strip().split(",") if x
        ]
        gen_lines = (out_dir / "gen_ids.txt").read_text(encoding="utf-8").splitlines()
        gen_ids = [int(x) for x in gen_lines[0].strip().split(",") if x]
        gen_text = "\n".join(gen_lines[1:])

        logits_path = out_dir / "logits_step0.bin"
        state_path = out_dir / "state_post_prefill.bin"
        key_stages = {}
        for e in entries:
            key = f"{e['name']}#occ{e['occ']}"
            if e["name"] in ("inp_embd", "result_norm", "result_output") or e["name"].endswith("-0") or e["name"].endswith("-23"):
                key_stages[key] = e

        manifest["variants"][tag] = {
            "filename": mpath.name,
            "file_bytes": mpath.stat().st_size,
            "sha256": sha256_file(mpath),
            "prompt_token_ids": prompt_ids,
            "greedy_token_ids": gen_ids,
            "greedy_text": gen_text,
            "logits_step0_bytes": logits_path.stat().st_size,
            "logits_step0_sha256": sha256_file(logits_path),
            "kv_state_bytes": state_path.stat().st_size,
            "kv_state_sha256": sha256_file(state_path),
            "total_captured_tensors": len(entries),
            "missing_required_stages": missing_stages,
            "key_stage_digests": key_stages,
        }
        print(
            f"[golden:{tag}] tensors={len(entries)} missing={missing_stages} "
            f"prompt_toks={len(prompt_ids)} gen_ids[:6]={gen_ids[:6]}"
        )

    out_path = Path(args.manifest_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote G3 golden manifest -> {out_path}")


if __name__ == "__main__":
    main()
