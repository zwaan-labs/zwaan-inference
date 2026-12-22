#!/usr/bin/env bash
# Community & maintainer macOS validation harness for Zwaan Inference (Z4.5).
#
# Generates a standardized, privacy-safe JSON report covering hardware
# capabilities (CPU/RAM/Metal/unified memory), inference correctness,
# prefill/decode throughput, TTFT, memory usage, and failures/unsupported ops.
#
# Privacy guarantees:
#   - NO usernames, hostnames, serial numbers, hardware UUIDs, or credentials.
#   - NO personal filesystem paths (model reported by basename only).
#   - NO private prompt contents (uses fixed built-in prompt).
#   - NO automatic network upload. Inspect the generated JSON before sharing.
set -euo pipefail

BACKEND="cpu"
PROFILE="quick"
MODEL_PATH=""
EXPECTED_SHA256=""
LIB_PATH=""
BACKEND_DIR=""
OUT_PATH="zwaan-macos-validation-report.json"
DRY_RUN=0
FLASH_ATTN="true"

usage() {
  cat <<'EOF'
Usage: validate-macos.sh [options]

Options:
  --backend cpu|metal       Explicit backend selection (default: cpu)
  --profile quick|full      Validation profile (default: quick)
  --flash-attn true|false   Explicit FlashAttention mode (default: true; no silent fallback)
  --model PATH              Path to local GGUF model (reported by basename only)
  --expected-sha256 SHA256  Optional SHA256 verification for --model
  --lib PATH                Path to libzwaan_native_engine.dylib
  --backend-dir PATH        Directory containing libggml-*.{so,dylib}
  --out PATH                Output JSON report path (default: zwaan-macos-validation-report.json)
  --dry-run                 Collect privacy-safe hardware inventory only (no model inference)
  -h, --help                Show this help text
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --flash-attn) FLASH_ATTN="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --expected-sha256) EXPECTED_SHA256="$2"; shift 2 ;;
    --lib) LIB_PATH="$2"; shift 2 ;;
    --backend-dir) BACKEND_DIR="$2"; shift 2 ;;
    --out) OUT_PATH="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$BACKEND" in
  cpu|metal) ;;
  *) echo "ERROR: --backend must be 'cpu' or 'metal', got '$BACKEND'" >&2; exit 2 ;;
esac

case "$PROFILE" in
  quick|full) ;;
  *) echo "ERROR: --profile must be 'quick' or 'full', got '$PROFILE'" >&2; exit 2 ;;
esac

case "$FLASH_ATTN" in
  true|false) ;;
  *) echo "ERROR: --flash-attn must be 'true' or 'false', got '$FLASH_ATTN'" >&2; exit 2 ;;
esac

if [ "$DRY_RUN" -eq 0 ] && [ -z "$MODEL_PATH" ]; then
  echo "ERROR: --model is required unless --dry-run is specified" >&2
  exit 2
fi

if [ -n "$LIB_PATH" ] && [ -z "$BACKEND_DIR" ]; then
  BACKEND_DIR="$(cd "$(dirname "$LIB_PATH")" && pwd)"
fi

if [ "$BACKEND" = "cpu" ]; then
  export ZWAAN_DISABLE_METAL=1
  export ZWAAN_DEVICE_BACKEND=cpu
else
  unset ZWAAN_DISABLE_METAL || true
  export ZWAAN_DEVICE_BACKEND=metal
fi

if [ -n "$BACKEND_DIR" ]; then
  export ZWAAN_BACKEND_DIR="$BACKEND_DIR"
  export DYLD_LIBRARY_PATH="${BACKEND_DIR}${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"
fi

export ZWAAN_VAL_BACKEND="$BACKEND"
export ZWAAN_VAL_PROFILE="$PROFILE"
export ZWAAN_VAL_FLASH_ATTN="$FLASH_ATTN"
export ZWAAN_VAL_MODEL="$MODEL_PATH"
export ZWAAN_VAL_EXPECTED_SHA="$EXPECTED_SHA256"
export ZWAAN_VAL_LIB="$LIB_PATH"
export ZWAAN_VAL_OUT="$OUT_PATH"
export ZWAAN_VAL_DRY_RUN="$DRY_RUN"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export ZWAAN_REPO_ROOT="$REPO_ROOT"

python3 - <<'PY'
import ctypes
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

repo_root = Path(os.environ["ZWAAN_REPO_ROOT"])
if repo_root.is_dir() and (repo_root / "zwaan").is_dir():
    sys.path.insert(0, str(repo_root))

backend = os.environ["ZWAAN_VAL_BACKEND"]
profile = os.environ["ZWAAN_VAL_PROFILE"]
flash_attn_enabled = os.environ.get("ZWAAN_VAL_FLASH_ATTN", "true") == "true"
model_raw = os.environ.get("ZWAAN_VAL_MODEL", "")
expected_sha = os.environ.get("ZWAAN_VAL_EXPECTED_SHA", "").strip().lower()
lib_raw = os.environ.get("ZWAAN_VAL_LIB", "")
out_path = Path(os.environ["ZWAAN_VAL_OUT"])
dry_run = os.environ.get("ZWAAN_VAL_DRY_RUN") == "1"

FIXED_PROMPT = "Explain in one clear sentence why memory bandwidth limits LLM token generation:"
DECODE_STEPS = 16 if profile == "quick" else 64
N_CTX = 512 if profile == "quick" else 2048


def run_cmd(args: list[str], timeout: int = 10) -> str:
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return res.stdout.strip() if res.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def sanitize_text(val: str) -> str:
    # Strip any accidental filesystem paths, usernames, or UUIDs.
    val = re.sub(r"/Users/[^/\s]+", "<home>", val)
    val = re.sub(r"/home/[^/\s]+", "<home>", val)
    val = re.sub(r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b", "<uuid>", val)
    return val.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_hardware() -> dict[str, object]:
    is_darwin = platform.system() == "Darwin"
    info: dict[str, object] = {
        "os": platform.system(),
        "os_version": platform.mac_ver()[0] if is_darwin else platform.release(),
        "arch": platform.machine(),
        "cpu_model": sanitize_text(
            run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
            or run_cmd(["sysctl", "-n", "hw.model"])
            or platform.machine()
        ),
        "logical_cores": os.cpu_count() or 0,
        "physical_cores": None,
        "perflevel0_cores": None,
        "perflevel1_cores": None,
        "total_memory_bytes": None,
        "memory_pressure_level": None,
        "is_apple_silicon": None,
        "metal_displays": [],
    }
    if is_darwin:
        for key, field in (
            ("hw.physicalcpu", "physical_cores"),
            ("hw.perflevel0.physicalcpu", "perflevel0_cores"),
            ("hw.perflevel1.physicalcpu", "perflevel1_cores"),
            ("hw.memsize", "total_memory_bytes"),
            ("kern.memorystatus_vm_pressure_level", "memory_pressure_level"),
        ):
            raw = run_cmd(["sysctl", "-n", key])
            if raw.isdigit():
                info[field] = int(raw)
        arm64_raw = run_cmd(["sysctl", "-n", "hw.optional.arm64"])
        info["is_apple_silicon"] = (arm64_raw == "1") if arm64_raw in ("0", "1") else (platform.machine() == "arm64")

        # Parse ONLY non-identifying GPU capability fields from system_profiler (no serial/UUID).
        sp_raw = run_cmd(["system_profiler", "SPDisplaysDataType", "-json"], timeout=15)
        if sp_raw:
            try:
                sp = json.loads(sp_raw)
                displays = []
                for item in sp.get("SPDisplaysDataType", []):
                    displays.append(
                        {
                            "model": sanitize_text(str(item.get("sppci_model", "unknown"))),
                            "cores": sanitize_text(str(item.get("sppci_cores", "unknown"))),
                            "metal_support": sanitize_text(str(item.get("spdisplays_mtlgpufamilysupport", "unknown"))),
                            "device_type": sanitize_text(str(item.get("sppci_device_type", "unknown"))),
                        }
                    )
                info["metal_displays"] = displays
            except ValueError:
                pass
    return info


report: dict[str, object] = {
    "schema": "zwaan_macos_validation_v1",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "privacy": {
        "contains_username": False,
        "contains_hostname": False,
        "contains_serial_numbers": False,
        "contains_personal_paths": False,
        "contains_prompt_contents": False,
        "auto_uploaded": False,
    },
    "zwaan": {
        "version": None,
        "git_sha": run_cmd(["git", "-C", str(repo_root), "rev-parse", "HEAD"]) or "unknown",
    },
    "request": {
        "backend": backend,
        "profile": profile,
        "flash_attn": flash_attn_enabled,
        "dry_run": dry_run,
        "n_ctx": N_CTX,
        "decode_steps": DECODE_STEPS,
    },
    "hardware": probe_hardware(),
    "engine": None,
    "model": None,
    "inference": None,
    "failures": [],
    "unsupported_capabilities": [],
    "status": "DRY_RUN" if dry_run else "NOT_TESTED",
}

if dry_run:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"DRY_RUN report written to {out_path} (inspect before sharing voluntarily).")
    sys.exit(0)

try:
    import zwaan
    from zwaan.native import NativeEngine, SamplingParams

    report["zwaan"]["version"] = zwaan.__version__  # type: ignore[index]
    model_path = Path(model_raw)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path.name}")
    model_sha = sha256_file(model_path)
    if expected_sha and model_sha.lower() != expected_sha:
        raise ValueError(f"Model SHA256 mismatch: got {model_sha}, expected {expected_sha}")
    report["model"] = {
        "filename": model_path.name,
        "file_bytes": model_path.stat().st_size,
        "sha256": model_sha,
    }

    lib_arg = lib_raw if lib_raw else None
    with NativeEngine(library_path=lib_arg) as eng:
        caps = eng.capabilities()
        devs = eng.devices()
        report["engine"] = {
            "implementation_name": caps.implementation_name,
            "backend_name": caps.backend_name,
            "capability_flags": caps.capability_flags,
            "devices": [
                {
                    "name": sanitize_text(d.name),
                    "device_kind": d.device_kind,
                    "backend_kind": d.backend_kind,
                    "free_memory_bytes": d.free_vram_bytes,
                    "total_memory_bytes": d.total_vram_bytes,
                    "note": (
                        "recommendedMaxWorkingSetSize (NOT guaranteed allocatable; shared with RAM on Apple Silicon)"
                        if d.backend_kind == "metal" and d.device_kind == "integrated_uma"
                        else None
                    ),
                }
                for d in devs
            ],
        }
        has_metal = any(d.backend_kind == "metal" for d in devs)
        if backend == "metal" and not has_metal:
            report["unsupported_capabilities"].append("metal_device_unavailable")  # type: ignore[attr-defined]
            raise RuntimeError("Requested Metal backend is unavailable on this host (refusing silent CPU fallback).")

        ngl = 99 if backend == "metal" else 0
        kv_offload = backend == "metal"
        t_load0 = time.perf_counter()
        with eng.load_model(str(model_path), n_gpu_layers=ngl) as model:
            load_ms = (time.perf_counter() - t_load0) * 1000.0
            mi = model.info()
            report["model"]["arch"] = mi.arch_name  # type: ignore[index]
            prompt_ids = model.tokenize(FIXED_PROMPT, add_special=False, parse_special=False)
            with model.create_context(
                n_ctx=N_CTX,
                n_ubatch=min(256, N_CTX),
                n_threads=max(1, min(4, os.cpu_count() or 1)),
                kv_type="f16",
                kv_offload=kv_offload,
                flash_attn=flash_attn_enabled,
            ) as ctx:
                t_p0 = time.perf_counter()
                ctx.prefill(prompt_ids, pos_start=0, compute_last_logits=True)
                ttft_ms = (time.perf_counter() - t_p0) * 1000.0
                sampling = SamplingParams(temperature=0.0)
                gen_ids: list[int] = []
                t_d0 = time.perf_counter()
                pos = len(prompt_ids)
                for step in range(DECODE_STEPS):
                    tok = ctx.sample_next(sampling, recent_tokens=prompt_ids + gen_ids)
                    gen_ids.append(tok)
                    if step + 1 < DECODE_STEPS:
                        ctx.decode(tok, pos=pos, compute_logits=True)
                        pos += 1
                decode_ms = (time.perf_counter() - t_d0) * 1000.0
                raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                peak_rss_bytes = raw_rss if platform.system() == "Darwin" else raw_rss * 1024
                report["inference"] = {
                    "prompt_tokens": len(prompt_ids),
                    "decoded_tokens": len(gen_ids),
                    "greedy_token_ids": gen_ids,
                    "load_ms": round(load_ms, 2),
                    "ttft_ms": round(ttft_ms, 2),
                    "prefill_tok_s": round((len(prompt_ids) / ttft_ms) * 1000.0, 2) if ttft_ms > 0 else 0.0,
                    "decode_ms": round(decode_ms, 2),
                    "decode_tok_s": round((len(gen_ids) / decode_ms) * 1000.0, 2) if decode_ms > 0 else 0.0,
                    "peak_rss_bytes": peak_rss_bytes,
                }
    report["status"] = "PASS"
except Exception as exc:
    report["status"] = "FAIL"
    msg = sanitize_text(f"{type(exc).__name__}: {exc}")
    if "flashattention requested but unsupported" in msg.lower():
        caps_missing = report["unsupported_capabilities"]  # type: ignore[assignment]
        if "flash_attn_unsupported" not in caps_missing:
            caps_missing.append("flash_attn_unsupported")
    report["failures"].append(msg)  # type: ignore[attr-defined]

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(f"STATUS={report['status']} REPORT={out_path}")
print("Please inspect the JSON report before voluntarily sharing it on GitHub Issues or Discussions.")
sys.exit(0 if report["status"] == "PASS" else 1)
PY
