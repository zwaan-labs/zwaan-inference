#!/usr/bin/env python3
"""Zwaan Z8.4 Automated Model Matrix Harness & 6-Label Diff Emitter (#61, stdlib-only).

Aligns with:
  - docs/roadmap/release-strategy-v3.md §5 (permanent external HW/arch validation gate)
  - docs/benchmarks/nootxlm-matched-comparison-protocol.md (P1-P4, Peak RAM/VRAM, honesty rules)
  - docs/architecture/z8-capability-matrix.md (exact 6-label taxonomy + NOT_RUN separation)

Strictly separates:
  VERIFIED_REAL_MODEL | VERIFIED_SYNTHETIC | IMPLEMENTED_UNVERIFIED |
  PARTIAL | EXPERIMENTAL | UNSUPPORTED | NOT_RUN
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "zwaan.z8.matrix.v1"
VALID_LABELS = (
    "VERIFIED_REAL_MODEL",
    "VERIFIED_SYNTHETIC",
    "IMPLEMENTED_UNVERIFIED",
    "PARTIAL",
    "EXPERIMENTAL",
    "UNSUPPORTED",
    "NOT_RUN",
)
TAXONOMY_6 = VALID_LABELS[:6]
REGISTRY_STATUSES = (
    "VERIFIED_REAL_MODEL", "PARTIAL", "VERIFIED_SYNTHETIC", "IMPLEMENTED_UNVERIFIED",
    "HARDWARE_BLOCKED", "ACCESS_BLOCKED", "UNSUPPORTED",
)
_STATUS_POS = {s: i for i, s in enumerate(REGISTRY_STATUSES)}
DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "docs/architecture/compatibility-registry.json"
LIBGOM_DELTA_NOTE = (
    "Cross-build CPU delta note: 1579b02 build-cuda/bin/libggml-cpu.so links libgomp.so.1 "
    "while z66-results/backend-base/libggml-cpu-*.so is zero-libgomp; minor FP reduction-order "
    "differences can occur on matched no-repack CPU runs (see verifier #27)."
)


def scrub_text(val: str) -> str:
    """Scrub absolute home paths, usernames, and PCI bus IDs (#40 privacy rule)."""
    home = str(Path.home())
    if home:
        val = val.replace(home, "<HOME>")
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    if user and len(user) >= 3:
        val = val.replace(f"/home/{user}", "/home/<USER>")
    val = re.sub(r"\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]\b", "<PCI>", val)
    return val


def read_meminfo_kib() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                out[parts[0][:-1]] = int(parts[1])
    except OSError:
        pass
    return out


def query_gpu_state() -> dict[str, Any]:
    info: dict[str, Any] = {"available": False, "name": None, "total_mib": None, "used_mib": None, "driver": None}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                info = {
                    "available": True,
                    "name": parts[0],
                    "total_mib": float(parts[1]),
                    "used_mib": float(parts[2]),
                    "driver": parts[3],
                }
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return info


def discover_host() -> dict[str, Any]:
    mem = read_meminfo_kib()
    cpu_model = "unknown"
    isa_flags: list[str] = []
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") and cpu_model == "unknown":
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("flags") and not isa_flags:
                fl = set(line.split(":", 1)[1].split())
                isa_flags = [k for k in ("avx2", "avx512f", "avx512_vnni", "fma", "f16c", "bf16") if k in fl]
    except OSError:
        pass
    gpu = query_gpu_state()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_isa_subset": isa_flags,
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gib": round(mem.get("MemTotal", 0) / (1024 * 1024), 2) if mem else None,
        "ram_available_gib": round(mem.get("MemAvailable", 0) / (1024 * 1024), 2) if mem else None,
        "swap_total_gib": round(mem.get("SwapTotal", 0) / (1024 * 1024), 2) if mem else None,
        "gpu": gpu,
        "cache_policy": "no_sudo_page_cache_drop (labeled warm_no_cache_drop or first_load_no_cache_drop)",
        "python_version": platform.python_version(),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class VramPoller:
    """100 ms nvidia-smi memory.used sampler (nootxlm protocol)."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.idle_mib: float | None = None
        self.peak_raw_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> float | None:
        st = query_gpu_state()
        return st["used_mib"] if st["available"] else None

    def start(self) -> None:
        self.idle_mib = self._sample()
        self.peak_raw_mib = self.idle_mib
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            v = self._sample()
            if v is not None and (self.peak_raw_mib is None or v > self.peak_raw_mib):
                self.peak_raw_mib = v

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        delta = None
        if self.peak_raw_mib is not None and self.idle_mib is not None:
            delta = round(max(0.0, self.peak_raw_mib - self.idle_mib), 2)
        return {
            "idle_mib": self.idle_mib,
            "peak_raw_mib": self.peak_raw_mib,
            "peak_delta_mib": delta,
            "sampling_interval_ms": int(self.interval_s * 1000),
            "caveat": "100 ms polling via nvidia-smi can miss shorter VRAM spikes.",
        }


def read_z8lg(path: Path) -> tuple[int, list[dict[str, Any]]]:
    entries: list[dict[str, Any]] = []
    with path.open("rb") as f:
        hdr = f.read(16)
        if len(hdr) < 16 or hdr[:4] != b"Z8LG":
            raise ValueError(f"invalid Z8LG header in {path}")
        ver, n_vocab, n_pos = struct.unpack("<IiI", hdr[4:16])
        if ver != 1:
            raise ValueError(f"unsupported Z8LG version {ver}")
        for _ in range(n_pos):
            meta = f.read(16)
            tag, chunk_idx, tok_pos, next_tok = struct.unpack("<iiii", meta)
            raw = f.read(n_vocab * 4)
            if len(raw) != n_vocab * 4:
                raise ValueError(f"truncated Z8LG payload in {path}")
            vals = struct.unpack(f"<{n_vocab}f", raw)
            entries.append({
                "tag": tag, "chunk_idx": chunk_idx, "tok_pos": tok_pos,
                "next_tok": next_tok, "logits": vals,
            })
    return n_vocab, entries


def _log_softmax_stats(vals: tuple[float, ...]) -> tuple[float, float, list[int], float]:
    max_v = max(vals)
    sum_exp = math.fsum(math.exp(x - max_v) for x in vals if math.isfinite(x))
    log_z = max_v + math.log(sum_exp)
    top5 = heapq.nlargest(5, enumerate(vals), key=lambda p: (p[1], -p[0]))
    margin = top5[0][1] - top5[1][1] if len(top5) > 1 else 0.0
    return max_v, log_z, [i for i, _ in top5], margin


def compare_logits_dumps(ref_path: Path, nat_path: Path) -> dict[str, Any]:
    nv_r, ent_r = read_z8lg(ref_path)
    nv_n, ent_n = read_z8lg(nat_path)
    nv = min(nv_r, nv_n)
    n_pos = min(len(ent_r), len(ent_n))
    if n_pos == 0:
        return {"n_positions": 0, "error": "no common dumped positions"}
    per_pos: list[dict[str, Any]] = []
    for idx in range(n_pos):
        er, en = ent_r[idx], ent_n[idx]
        vr = er["logits"][:nv]
        vn = en["logits"][:nv]
        max_abs = 0.0
        sum_abs = 0.0
        dot = 0.0
        nr2 = 0.0
        nn2 = 0.0
        finite_ok = True
        for a, b in zip(vr, vn):
            if not (math.isfinite(a) and math.isfinite(b)):
                finite_ok = False
                continue
            d = abs(a - b)
            if d > max_abs:
                max_abs = d
            sum_abs += d
            dot += a * b
            nr2 += a * a
            nn2 += b * b
        if not finite_ok or nr2 == 0.0 or nn2 == 0.0:
            per_pos.append({
                "tag": er["tag"], "chunk_idx": er["chunk_idx"], "tok_pos": er["tok_pos"],
                "finite": finite_ok, "error": "non-finite or zero-norm logits",
            })
            continue
        _, lzr, top5_r, marg_r = _log_softmax_stats(vr)
        _, lzn, top5_n, marg_n = _log_softmax_stats(vn)
        # KL(ref || nat) = sum p_ref * (log p_ref - log p_nat)
        kl = math.fsum(math.exp(a - lzr) * ((a - lzr) - (b - lzn)) for a, b in zip(vr, vn))
        kl = max(0.0, kl)
        cos = dot / math.sqrt(nr2 * nn2)
        t5_ov = len(set(top5_r) & set(top5_n)) / max(1, len(top5_r))
        per_pos.append({
            "tag": er["tag"], "chunk_idx": er["chunk_idx"], "tok_pos": er["tok_pos"],
            "finite": True,
            "kl_ref_nat": round(kl, 8),
            "max_abs": round(max_abs, 6),
            "mean_abs": round(sum_abs / nv, 6),
            "cosine": round(cos, 8),
            "top1_ref": top5_r[0], "top1_nat": top5_n[0],
            "top1_match": top5_r[0] == top5_n[0],
            "top5_overlap": round(t5_ov, 4),
            "margin_ref": round(marg_r, 4), "margin_nat": round(marg_n, 4),
        })
    valid = [p for p in per_pos if p.get("finite")]
    if not valid:
        return {"n_positions": n_pos, "valid_positions": 0, "positions": per_pos}
    return {
        "n_vocab_compared": nv,
        "vocab_match": nv_r == nv_n,
        "n_positions": n_pos,
        "valid_positions": len(valid),
        "kl_mean": round(math.fsum(p["kl_ref_nat"] for p in valid) / len(valid), 8),
        "kl_max": round(max(p["kl_ref_nat"] for p in valid), 8),
        "max_abs": round(max(p["max_abs"] for p in valid), 6),
        "mean_abs": round(math.fsum(p["mean_abs"] for p in valid) / len(valid), 6),
        "cosine_min": round(min(p["cosine"] for p in valid), 8),
        "cosine_mean": round(math.fsum(p["cosine"] for p in valid) / len(valid), 8),
        "top1_matches": sum(1 for p in valid if p["top1_match"]),
        "top1_total": len(valid),
        "top5_overlap_mean": round(math.fsum(p["top5_overlap"] for p in valid) / len(valid), 4),
        "positions": per_pos,
    }


def compare_prompts(ref_prompts: list[dict[str, Any]], nat_prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id_r = {p["id"]: p for p in ref_prompts}
    rows: list[dict[str, Any]] = []
    for np in nat_prompts:
        pid = np["id"]
        rp = by_id_r.get(pid)
        if not rp:
            continue
        pt_eq = rp["prompt_tokens"] == np["prompt_tokens"]
        rg = rp["gen_tokens"]
        ng = np["gen_tokens"]
        exact = (rg == ng)
        first_div = -1
        for i in range(max(len(rg), len(ng))):
            a = rg[i] if i < len(rg) else None
            b = ng[i] if i < len(ng) else None
            if a != b:
                first_div = i
                break
        rows.append({
            "id": pid,
            "prompt_tokens_match": pt_eq,
            "n_prompt": np["n_prompt"],
            "n_gen_nat": np["n_gen"],
            "n_gen_ref": rp["n_gen"],
            "exact_match": exact,
            "first_div_pos": first_div,
            "next20_nat": ng[first_div:first_div + 20] if first_div >= 0 else [],
            "next20_ref": rg[first_div:first_div + 20] if first_div >= 0 else [],
            "stopped_eog_nat": np["stopped_eog"],
            "stopped_eog_ref": rp["stopped_eog"],
            "ttft_ms_nat": np["ttft_ms"],
            "ttft_ms_ref": rp["ttft_ms"],
            "prefill_tok_s_nat": np["prefill_tok_s"],
            "prefill_tok_s_ref": rp["prefill_tok_s"],
            "sustained_span_nat": f"{np['sustained_span_start']}..{np['sustained_span_end']}",
            "sustained_tok_s_nat": np["sustained_tok_s"],
            "sustained_tok_s_ref": rp["sustained_tok_s"],
            "decode_all_tok_s_nat": np["decode_all_tok_s"],
            "decode_all_tok_s_ref": rp["decode_all_tok_s"],
        })
    return rows


def run_cmd_json(
    hw_lock: Path,
    worktree: Path,
    job_type: str,
    priority: int,
    gpu_idle_gate: bool,
    cmd: list[str],
    env: dict[str, str],
    timeout_s: int = 300,
    poll_vram: bool = False,
) -> tuple[int, dict[str, Any] | None, str, dict[str, Any] | None]:
    full = [str(hw_lock), "--swarm", "z8", "validator", job_type, str(priority), str(worktree)]
    if gpu_idle_gate:
        full.append("--gpu-idle-gate")
    full.append("--")
    full.extend(cmd)
    poller = VramPoller(0.1) if poll_vram else None
    if poller:
        poller.start()
    try:
        r = subprocess.run(full, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
    finally:
        vram_poll = poller.stop() if poller else None
    if r.returncode != 0:
        return r.returncode, None, scrub_text((r.stderr or r.stdout)[-1200:]), vram_poll
    # Parse last JSON object from stdout (GGML may emit info lines earlier).
    txt = r.stdout
    idx = txt.find("{")
    if idx < 0:
        return 1, None, "no JSON object in stdout: " + scrub_text(txt[-400:]), vram_poll
    try:
        parsed = json.loads(txt[idx:])
        return 0, parsed, "", vram_poll
    except json.JSONDecodeError as exc:
        return 1, None, f"json decode error: {exc}", vram_poll


def load_canonical_registry(registry_path: Path) -> dict[str, Any]:
    """Load and validate canonical compatibility-registry.json (never silent)."""
    if not registry_path.is_file():
        raise ValueError(f"canonical registry not found: {registry_path}")
    try:
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to load canonical registry {registry_path}: {exc}") from exc
    archs = reg.get("architectures") if isinstance(reg, dict) else None
    if not isinstance(archs, list):
        raise ValueError(f"invalid canonical registry {registry_path}: missing 'architectures' list")
    for idx, a in enumerate(archs):
        if not isinstance(a, dict) or not str(a.get("id", "")).strip() or a.get("status") not in _STATUS_POS:
            raise ValueError(f"invalid canonical registry {registry_path}: bad architectures[{idx}]")
    return reg


def _resolve_backend_key(entry: dict[str, Any], host: dict[str, Any]) -> str | None:
    be = str(entry.get("backend") or "").lower()
    if be.startswith("cpu") or be == "c_abi_cpu":
        return "cpu_x86_64"
    if "sm75" in be:
        return "cuda_sm75"
    if "sm86" in be:
        return "cuda_sm86"
    if "cuda" in be:
        gname = str((host.get("gpu") or {}).get("name") or "").lower() if isinstance(host, dict) else ""
        return "cuda_sm75" if ("t4" in gname or "sm75" in gname) else ("cuda_sm86" if ("3050" in gname or "sm86" in gname) else None)
    return None


def diff_against_registry(matrix_doc: dict[str, Any], reg: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Compare matrix entries deterministically against canonical compatibility-registry.json."""
    by_id = {str(a["id"]).lower(): a for a in reg["architectures"]}
    by_gguf: dict[str, list[dict[str, Any]]] = {}
    for a in reg["architectures"]:
        gg = a.get("gguf_arch")
        if isinstance(gg, str) and gg:
            for k in {gg.lower(), gg.lower().replace("-", "_")}:
                by_gguf.setdefault(k, []).append(a)
    host = matrix_doc.get("host") if isinstance(matrix_doc.get("host"), dict) else {}
    matched: list[dict[str, Any]] = []
    promoted: list[dict[str, Any]] = []
    drifted: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    not_run, skipped_kv, unmapped = [], [], []
    entries = matrix_doc.get("entries", [])
    weak_statuses = ("IMPLEMENTED_UNVERIFIED", "HARDWARE_BLOCKED", "ACCESS_BLOCKED", "UNSUPPORTED")
    for e in sorted(entries, key=lambda x: str(x.get("id", ""))):
        eid, label = str(e.get("id", "")), str(e.get("label", ""))
        if e.get("category") == "kv_drift":
            skipped_kv.append(eid)
            continue
        if label == "NOT_RUN":
            not_run.append(eid)
            continue
        raw_key = e.get("registry_id") or e.get("arch")
        if not isinstance(raw_key, str) or not raw_key.strip():
            unmapped.append(eid)
            continue
        key = raw_key.strip().lower()
        matches = [by_id[key]] if key in by_id else by_gguf.get(key, by_gguf.get(key.replace("-", "_"), []))
        if not matches:
            missing.append({"id": eid, "arch_key": key, "matrix_label": label})
            continue
        be_key = _resolve_backend_key(e, host)
        reg_statuses = {
            str((a.get("backends") or {}).get(be_key) or a["status"]) if be_key else str(a["status"])
            for a in matches
        }
        is_promo = (label == "VERIFIED_REAL_MODEL" and "VERIFIED_REAL_MODEL" not in reg_statuses) or (
            label == "VERIFIED_SYNTHETIC" and all(s in weak_statuses for s in reg_statuses)
        )
        kind = "matched" if label in reg_statuses else ("promoted" if is_promo else "drifted")
        row = {
            "id": eid, "arch_key": key, "registry_ids": sorted(str(a["id"]) for a in matches),
            "backend_checked": be_key or "top_level", "matrix_label": label,
            "registry_status": "|".join(sorted(reg_statuses, key=lambda s: (_STATUS_POS.get(s, 99), s))), "kind": kind,
        }
        {"matched": matched, "promoted": promoted, "drifted": drifted}[kind].append(row)
    result = {
        "registry_schema_version": reg.get("schema_version"), "registry_baseline_commit": reg.get("baseline_commit"),
        "total_matrix_entries": len(entries), "matched": matched, "promoted": promoted, "drifted": drifted,
        "missing_in_registry": missing, "not_run": not_run, "skipped_kv_drift": skipped_kv,
        "unmapped_entries": unmapped, "has_findings": bool(missing or drifted or promoted),
    }
    lines = [
        "## Canonical Registry Diff", "", f"- Baseline commit: `{result['registry_baseline_commit']}`",
        f"- Matched: {len(matched)} | Promoted: {len(promoted)} | Drifted: {len(drifted)} | Missing: {len(missing)}",
        f"- Non-arch / excluded: NOT_RUN={len(not_run)}, kv_drift={len(skipped_kv)}, unmapped={len(unmapped)}",
    ]
    if result["has_findings"]:
        lines.extend(["", "| ID | Arch | Kind | Backend | Matrix | Registry |", "| --- | --- | --- | --- | --- | --- |"])
        lines.extend(
            f"| `{r['id']}` | `{r['arch_key']}` | `{r['kind']}` | `{r['backend_checked']}` | `{r['matrix_label']}` | `{r['registry_status']}` |"
            for r in promoted + drifted
        )
        lines.extend(f"| `{r['id']}` | `{r['arch_key']}` | `missing_in_registry` | `-` | `{r['matrix_label']}` | `-` |" for r in missing)
    return result, "\n".join(lines) + "\n"


def diff_matrices(
    old_doc: dict[str, Any], new_doc: dict[str, Any], registry: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    old_map = {e["id"]: e for e in old_doc.get("entries", [])}
    new_map = {e["id"]: e for e in new_doc.get("entries", [])}
    changes: list[dict[str, Any]] = []
    for key in sorted(set(old_map) | set(new_map)):
        o, n = old_map.get(key), new_map.get(key)
        if o is None:
            changes.append({"id": key, "kind": "added", "old_label": None, "new_label": n["label"]})
        elif n is None:
            changes.append({"id": key, "kind": "removed", "old_label": o["label"], "new_label": None})
        elif o["label"] != n["label"]:
            changes.append({"id": key, "kind": "label_changed", "old_label": o["label"], "new_label": n["label"]})
    lines = ["# Z8 Matrix Diff", "", f"- Added: {sum(1 for c in changes if c['kind']=='added')}",
             f"- Removed: {sum(1 for c in changes if c['kind']=='removed')}",
             f"- Label changed: {sum(1 for c in changes if c['kind']=='label_changed')}", "",
             "| ID | Kind | Old Label | New Label |", "| --- | --- | --- | --- |"]
    for c in changes:
        lines.append(f"| `{c['id']}` | {c['kind']} | `{c['old_label']}` | `{c['new_label']}` |")
    out: dict[str, Any] = {"changes": changes, "total_changes": len(changes)}
    md = "\n".join(lines) + "\n"
    if registry is not None:
        reg_diff, reg_md = diff_against_registry(new_doc, registry)
        out["registry_diff"] = reg_diff
        md = md + "\n" + reg_md
    return out, md


def _make_entry(
    eid: str,
    category: str,
    label: str,
    backend: str,
    workload_kind: str,
    **kwargs: Any,
) -> dict[str, Any]:
    if label not in VALID_LABELS:
        raise ValueError(f"invalid taxonomy label: {label}")
    rec = {
        "id": eid,
        "category": category,
        "label": label,
        "backend": backend,
        "workload_kind": workload_kind,
    }
    rec.update(kwargs)
    return rec


def run_pair(
    cfg: dict[str, Any],
    env_nat: dict[str, str],
    env_ora: dict[str, str],
    worktree: Path,
    hw_lock: Path,
    build_dir: Path,
    tmp_dir: Path,
    cache_state: str,
) -> dict[str, Any]:
    """Run isolated oracle (1579b02) then native z8_eval_metrics sequentially & compare."""
    model_path: Path = cfg["path"]
    tag = cfg["id"]
    ngl = cfg["ngl"]
    is_gpu = ngl > 0
    if is_gpu:
        gst = query_gpu_state()
        if not gst["available"] or (gst["used_mib"] is not None and gst["used_mib"] > 25.0):
            return _make_entry(
                tag, cfg.get("category", "real_model"), "NOT_RUN", f"cuda_ngl_{ngl}", "hardware_only",
                model=model_path.name, not_run_reason="NOT_RUN_GPU_BUSY" if gst["available"] else "UNAVAILABLE_HARDWARE",
                gpu_used_mib=gst.get("used_mib"), metrics=None,
            )
    ref_dump = tmp_dir / f"{tag}.ref.z8lg"
    nat_dump = tmp_dir / f"{tag}.nat.z8lg"
    common_args = [
        "--model", str(model_path),
        "--ngl", str(ngl),
        "--fa", str(cfg.get("fa", 1)),
        "--kv-k", cfg.get("kv_k", "f16"),
        "--kv-v", cfg.get("kv_v", "f16"),
        "--n-ctx", str(cfg.get("n_ctx", 512)),
        "--ubatch", str(cfg.get("ubatch", 128)),
        "--chunk-len", str(cfg.get("chunk_len", 64)),
        "--n-threads", str(cfg.get("n_threads", 4)),
        "--n-gen", str(cfg.get("n_gen", 256)),
        "--eval-ppl", str(cfg.get("eval_ppl", 1)),
        "--eval-nootxlm", str(cfg.get("eval_nootxlm", 0)),
        "--eval-chat", str(cfg.get("eval_chat", 0)),
        "--smoke-pp", str(cfg.get("smoke_pp", 0)),
        "--dump-p4-last", str(cfg.get("dump_p4_last", 0)),
        "--max-chunks-lang", str(cfg.get("max_chunks_lang", 2)),
        "--cache-state", cache_state,
    ]
    prio = 6 if (is_gpu and cfg.get("eval_nootxlm", 0)) else 3
    ora_bin = str(build_dir / "z8_eval_metrics_oracle")
    nat_bin = str(build_dir / "z8_eval_metrics")

    rc_r, ora_j, err_r, _ = run_cmd_json(
        hw_lock, worktree, f"ora_{tag}"[:24], 3, is_gpu,
        [ora_bin, *common_args, "--dump-logits", str(ref_dump)], env_ora, timeout_s=420,
    )
    nat_extra = list(cfg.get("nat_extra", []))
    rc_n, nat_j, err_n, vram_poll = run_cmd_json(
        hw_lock, worktree, f"nat_{tag}"[:24], prio, is_gpu,
        [nat_bin, *common_args, *nat_extra, "--dump-logits", str(nat_dump)],
        env_nat, timeout_s=420, poll_vram=is_gpu,
    )
    if rc_n != 0 or nat_j is None:
        return _make_entry(
            tag, cfg.get("category", "real_model"), "PARTIAL", f"{'cuda' if is_gpu else 'cpu'}_ngl_{ngl}",
            "physical_gpu" if is_gpu else "physical_cpu",
            model=model_path.name, error=err_n or f"native rc={rc_n}", metrics=None,
        )
    logits_cmp = None
    if rc_r == 0 and ref_dump.exists() and nat_dump.exists():
        logits_cmp = compare_logits_dumps(ref_dump, nat_dump)
    prompts_cmp = compare_prompts(ora_j["prompts"], nat_j["prompts"]) if (ora_j and nat_j.get("prompts")) else []
    chat_match = None
    if cfg.get("eval_chat") and ora_j:
        chat_match = (ora_j.get("chat_ok") and nat_j.get("chat_ok") and
                      ora_j.get("chat_rendered") == nat_j.get("chat_rendered"))
    ppl_delta = None
    if ora_j and nat_j.get("ppl", {}).get("n_scored", 0) > 0 and ora_j.get("ppl", {}).get("n_scored", 0) > 0:
        ppl_delta = round(nat_j["ppl"]["ppl"] - ora_j["ppl"]["ppl"], 5)
    # Keep baseline dumps (fp16, q4km F16-KV) for cross-quant and KV drift KL comparisons.
    keep_dumps = set(cfg.get("keep_nat_dump_tags", ()))
    if tag not in keep_dumps:
        for p in (ref_dump, nat_dump):
            try:
                p.unlink()
            except OSError:
                pass
    else:
        try:
            ref_dump.unlink()
        except OSError:
            pass
    kv_label_override = cfg.get("label_override")
    if kv_label_override:
        label = kv_label_override
    elif logits_cmp and logits_cmp.get("valid_positions", 0) > 0 and logits_cmp.get("cosine_min", 0.0) > 0.98:
        label = "VERIFIED_REAL_MODEL"
    elif rc_r != 0:
        label = "PARTIAL"
    else:
        label = "PARTIAL"
    return _make_entry(
        tag, cfg.get("category", "real_model"), label,
        f"{'cuda' if is_gpu else 'cpu'}_ngl_{ngl}",
        "physical_gpu" if is_gpu else "physical_cpu",
        model=model_path.name,
        arch=nat_j.get("arch"),
        kv=f"{nat_j.get('kv_k')}/{nat_j.get('kv_v')}",
        flash_attn=nat_j.get("flash_attn"),
        n_ctx=nat_j.get("n_ctx"),
        cache_state=nat_j.get("cache_state"),
        oracle_ok=(rc_r == 0),
        oracle_err=(err_r if rc_r != 0 else None),
        oracle_use_extra_bufts=False if ora_j else None,
        native_ppl=nat_j.get("ppl"),
        oracle_ppl=ora_j.get("ppl") if ora_j else None,
        ppl_delta_nat_minus_ref=ppl_delta,
        logits_parity=logits_cmp,
        prompts_cmp=prompts_cmp,
        chat_match=chat_match,
        chat_ok_nat=nat_j.get("chat_ok"),
        chat_ok_ref=ora_j.get("chat_ok") if ora_j else None,
        telemetry={
            "load_ms_nat": nat_j.get("load_ms"),
            "load_ms_ref": ora_j.get("load_ms") if ora_j else None,
            "peak_rss_mib_nat": nat_j.get("peak_rss_mib"),
            "peak_rss_mib_ref": ora_j.get("peak_rss_mib") if ora_j else None,
            "vram_idle_mib_internal": nat_j.get("vram_idle_mib"),
            "vram_raw_peak_mib_internal": nat_j.get("vram_raw_peak_mib"),
            "vram_delta_mib_internal": nat_j.get("vram_delta_mib"),
            "vram_nvidia_smi_poll": vram_poll,
            "swap_delta_kib_nat": nat_j.get("swap_delta_kib"),
            "read_bytes_delta_nat": nat_j.get("read_bytes_delta"),
            "kv_cache_bytes": nat_j.get("kv_cache_bytes"),
            "kv_layers_promoted_f16": nat_j.get("kv_layers_promoted_f16"),
            "workspace_gpu_bytes": nat_j.get("workspace_gpu_bytes"),
            "workspace_cpu_bytes": nat_j.get("workspace_cpu_bytes"),
        },
        libgomp_note=(None if is_gpu else LIBGOM_DELTA_NOTE),
    )


def build_synthetic_and_notrun_entries(z8_results_root: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    arch_j = json.loads((z8_results_root / "arch" / "arch_results.json").read_text(encoding="utf-8"))
    for sc in arch_j.get("z8_arch_expansion_suite", {}).get("synthetic_cases_not_physically_tested", []):
        entries.append(_make_entry(
            f"synth_{sc['name']}", "synthetic_arch", "VERIFIED_SYNTHETIC", "cpu_sm86_synthetic", "synthetic_test",
            max_abs_vs_oracle=sc.get("max_abs_vs_oracle"),
            cpu_vs_sm86=sc.get("cpu_vs_sm86"),
            argmax=sc.get("argmax"),
            not_run_reason="No local real GGUF checkpoint available (Not Physically Tested).",
        ))
    # Synthetic-only quant & tokenizer coverage from Wave 1 verified JSONs.
    for eid, desc in (
        ("synth_mxfp4", "MXFP4 synthetic mul_mat/get_rows verified CPU+SM86; mul_mat_id unprobed; no real MXFP4 GGUF."),
        ("synth_tq1_0_tq2_0", "BitNet TQ1_0/TQ2_0 CPU verified; UNSUPPORTED on SM86 CUDA; no real BitNet GGUF."),
        ("synth_t5_ugm", "SentencePiece Unigram (t5) synthetic verified; no real T5 GGUF locally."),
        ("synth_pretok_non_local", "llama-bpe/deepseek-*/tekken*/glm4 pre-tokenizers synthetic-only (no real local GGUF)."),
    ):
        entries.append(_make_entry(eid, "synthetic_cap", "VERIFIED_SYNTHETIC", "synthetic", "synthetic_test", note=desc))
    for eid, reason in (
        ("notrun_qwen4_pp_gt_2048", "HARDWARE_BLOCKED (>=48 GB RAM required; host has 31 GiB DDR4)"),
        ("notrun_sm75_z8", "NOT_RUN on external Colab Tesla T4 SM75 for Z8 Wave 1-3 integrated build"),
        ("notrun_metal", "UNAVAILABLE_HARDWARE (physical Apple Metal GPU absent)"),
        ("notrun_rocm", "UNAVAILABLE_HARDWARE (physical AMD ROCm/HIP GPU absent)"),
        ("notrun_vulkan", "UNAVAILABLE_HARDWARE (physical Vulkan GPU validation absent)"),
        ("notrun_local_cuda_12_8", "NOT_RUN (local host runs CUDA 13.5.79; CI targets CUDA 12.8)"),
        ("notrun_real_deepseek2_gguf", "NO_LOCAL_MODEL (deepseek2 MLA real GGUF absent)"),
        ("notrun_real_gpt_oss_gguf", "NO_LOCAL_MODEL (gpt-oss / MXFP4 real GGUF absent)"),
        ("notrun_real_phi3_phimoe_gguf", "NO_LOCAL_MODEL (phi3/phimoe real GGUF absent)"),
        ("notrun_real_mistral3_gguf", "NO_LOCAL_MODEL (mistral3 real GGUF absent)"),
    ):
        entries.append(_make_entry(eid, "not_run_gate", "NOT_RUN", "unavailable", "hardware_only", not_run_reason=reason))
    return entries


def render_markdown_summary(doc: dict[str, Any], registry_md: str | None = None) -> str:
    counts: dict[str, int] = {k: 0 for k in VALID_LABELS}
    for e in doc["entries"]:
        counts[e["label"]] = counts.get(e["label"], 0) + 1
    lines = [
        "# Z8.4 Automated Matrix Summary",
        "",
        "## Taxonomy Counts",
        "",
        "| Label | Count |",
        "| --- | ---: |",
    ]
    for lbl in VALID_LABELS:
        lines.append(f"| `{lbl}` | {counts.get(lbl, 0)} |")
    lines.extend(["", "## Real-Model & Experimental Runs", "",
                  "| ID | Label | Backend | KV | PPL (Nat/Ref) | KL mean / max | Cos min | Top-1 | P1-P4 Exact | Peak RSS (MiB) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |"])
    for e in doc["entries"]:
        if e["category"] not in ("real_model", "kv_drift", "smoke", "c_abi_moe"):
            continue
        nppl = (e.get("native_ppl") or {}).get("ppl")
        oppl = (e.get("oracle_ppl") or {}).get("ppl")
        ppl_s = f"{nppl:.3f}/{oppl:.3f}" if (nppl and oppl) else (f"{nppl:.3f}/-" if nppl else "-")
        lp = e.get("logits_parity") or {}
        kl_s = f"{lp['kl_mean']:.2e}/{lp['kl_max']:.2e}" if "kl_mean" in lp else "-"
        cos_s = f"{lp['cosine_min']:.6f}" if "cosine_min" in lp else "-"
        t1_s = f"{lp['top1_matches']}/{lp['top1_total']}" if "top1_matches" in lp else "-"
        pc = e.get("prompts_cmp") or []
        pm_s = f"{sum(1 for p in pc if p['exact_match'])}/{len(pc)}" if pc else "-"
        rss = (e.get("telemetry") or {}).get("peak_rss_mib_nat")
        rss_s = f"{rss:.1f}" if rss is not None else "-"
        lines.append(f"| `{e['id']}` | `{e['label']}` | `{e['backend']}` | `{e.get('kv', '-')}` | {ppl_s} | {kl_s} | {cos_s} | {t1_s} | {pm_s} | {rss_s} |")
    if registry_md:
        lines.extend(["", registry_md.rstrip()])
    return "\n".join(lines) + "\n"


def run_campaign(args: argparse.Namespace) -> int:
    worktree = Path(args.worktree).resolve()
    build_dir = Path(args.build_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    models_root = Path(args.models_root).resolve()
    z8_results_root = Path(args.z8_results_root).resolve()
    hw_lock = Path(args.hw_lock).resolve()
    tmp_dir = out_dir / "tmp_dumps"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    backend_base = Path(args.backend_dir).resolve()
    llama_bin = Path(args.llama_bin).resolve()
    env_nat = dict(os.environ)
    env_nat["LD_LIBRARY_PATH"] = f"/opt/cuda/lib64:{build_dir / 'out'}:{backend_base}"
    env_nat["ZWAAN_BACKEND_DIR"] = str(backend_base)
    env_ora = dict(os.environ)
    env_ora["LD_LIBRARY_PATH"] = f"/opt/cuda/lib64:{llama_bin}"

    host = discover_host()
    entries: list[dict[str, Any]] = []

    q2_fp16 = models_root / "qwen2.5-0.5b" / "qwen2.5-0.5b-instruct-fp16.gguf"
    q2_q40 = models_root / "qwen2.5-0.5b" / "qwen2.5-0.5b-instruct-q4_0.gguf"
    q2_q4km = models_root / "qwen2.5-0.5b" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    smollm = models_root / "z4-validation" / "SmolLM2-135M-Instruct-Q4_0.gguf"
    qwen3 = models_root / "z4-validation" / "Qwen3-0.6B-Q4_0.gguf"
    qwen35 = models_root / "z4-validation" / "Qwen3.5-0.8B-Q4_0.gguf"
    gemma3 = models_root / "z4-validation" / "gemma-3-270m-it-Q4_0.gguf"
    olmoe = models_root / "z4-validation" / "olmoe-1b-7b-0924-instruct-q2_k.gguf"
    gemma4_e4b = models_root / "gemma-4-E4B-it-Q4_K_M.gguf"
    gemma4_26b = models_root / "gemma-4-26B_q4_0-it.gguf"
    qwen4_s1 = models_root / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"

    # 1. Fail-closed checks
    _, fc_j, fc_err, _ = run_cmd_json(
        hw_lock, worktree, "fail_closed", 3, False,
        [str(build_dir / "z8_eval_metrics"), "--mode", "fail-closed", "--model", str(q2_q40)],
        env_nat, timeout_s=60,
    )
    # 2. Qwen4 header-only 3-shard check
    _, q4_hdr, q4_err, _ = run_cmd_json(
        hw_lock, worktree, "qwen4_hdr", 3, False,
        [str(build_dir / "z8_eval_metrics"), "--mode", "header-only", "--model", str(qwen4_s1)],
        env_nat, timeout_s=60,
    )
    entries.append(_make_entry(
        "qwen4_35b_header_only", "real_model",
        "PARTIAL" if (q4_hdr and q4_hdr.get("ok")) else "UNSUPPORTED",
        "header_only_3_shards", "physical_cpu",
        model=qwen4_s1.name,
        header_check=q4_hdr if q4_hdr else {"error": q4_err},
        not_run_reason="pp > 2048 HARDWARE_BLOCKED (>=48 GB RAM required on this 31 GiB host).",
    ))

    # 3. Full suite (CPU + SM86) — note Qwen2.5 quant drift also compares Q4_0/Q4_K_M vs FP16 PPL!
    full_runs: list[dict[str, Any]] = [
        {"id": "qwen25_fp16_cpu", "path": q2_fp16, "ngl": 0, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1},
        {"id": "qwen25_fp16_sm86", "path": q2_fp16, "ngl": 99, "n_ctx": 2048, "eval_nootxlm": 1, "eval_chat": 1, "dump_p4_last": 1},
        {"id": "qwen25_q40_cpu", "path": q2_q40, "ngl": 0, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1},
        {"id": "qwen25_q40_sm86", "path": q2_q40, "ngl": 99, "n_ctx": 2048, "eval_nootxlm": 1, "eval_chat": 1, "dump_p4_last": 1},
        {"id": "qwen25_q4km_cpu", "path": q2_q4km, "ngl": 0, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1},
        {"id": "qwen25_q4km_sm86", "path": q2_q4km, "ngl": 99, "n_ctx": 2048, "eval_nootxlm": 1, "eval_chat": 1, "dump_p4_last": 1},
        {"id": "smollm2_135m_cpu", "path": smollm, "ngl": 0, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1},
        {"id": "smollm2_135m_sm86", "path": smollm, "ngl": 99, "n_ctx": 2048, "eval_nootxlm": 1, "eval_chat": 1, "dump_p4_last": 1},
        {"id": "qwen3_06b_cpu", "path": qwen3, "ngl": 0, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1},
        {"id": "qwen3_06b_sm86", "path": qwen3, "ngl": 99, "n_ctx": 2048, "eval_nootxlm": 1, "eval_chat": 1, "dump_p4_last": 1},
        {"id": "qwen35_08b_cpu", "path": qwen35, "ngl": 0, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1},
        {"id": "qwen35_08b_sm86", "path": qwen35, "ngl": 99, "n_ctx": 2048, "eval_nootxlm": 1, "eval_chat": 1, "dump_p4_last": 1},
        {"id": "gemma3_270m_cpu", "path": gemma3, "ngl": 0, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1},
        {"id": "gemma3_270m_sm86", "path": gemma3, "ngl": 99, "n_ctx": 2048, "eval_nootxlm": 1, "eval_chat": 1, "dump_p4_last": 1},
        {"id": "olmoe_1b7b_q2k_cpu", "path": olmoe, "ngl": 0, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1, "max_chunks_lang": 1, "chunk_len": 48},
        {"id": "olmoe_1b7b_q2k_sm86", "path": olmoe, "ngl": 99, "n_ctx": 2048, "eval_nootxlm": 1, "n_gen": 96, "eval_chat": 1, "max_chunks_lang": 1, "chunk_len": 48, "dump_p4_last": 1},
        {"id": "gemma4_e4b_cpu", "path": gemma4_e4b, "ngl": 0, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1, "max_chunks_lang": 1, "chunk_len": 32},
        {"id": "gemma4_e4b_sm86_ngl8", "path": gemma4_e4b, "ngl": 8, "n_ctx": 512, "eval_nootxlm": 0, "eval_chat": 1, "max_chunks_lang": 1, "chunk_len": 32},
        # #37 KV drift check on qwen2.5-0.5b-instruct-q4_k_m (keep Q4_0 KV EXPERIMENTAL!)
        {"id": "kv_qwen25_q4km_q8_0_sm86", "category": "kv_drift", "path": q2_q4km, "ngl": 99, "n_ctx": 2048,
         "kv_k": "q8_0", "kv_v": "q8_0", "eval_nootxlm": 1, "dump_p4_last": 1},
        {"id": "kv_qwen25_q4km_q4_0_sm86", "category": "kv_drift", "path": q2_q4km, "ngl": 99, "n_ctx": 2048,
         "kv_k": "q4_0", "kv_v": "q4_0", "eval_nootxlm": 1, "dump_p4_last": 1, "label_override": "EXPERIMENTAL"},
    ]
    keep_nat_dump_tags = ("qwen25_fp16_sm86", "qwen25_q40_sm86", "qwen25_q4km_sm86",
                          "kv_qwen25_q4km_q8_0_sm86", "kv_qwen25_q4km_q4_0_sm86")
    for cfg in full_runs:
        if not cfg["path"].exists():
            entries.append(_make_entry(cfg["id"], cfg.get("category", "real_model"), "NOT_RUN", "missing", "hardware_only",
                                       not_run_reason=f"missing model {cfg['path'].name}"))
            continue
        cfg["keep_nat_dump_tags"] = keep_nat_dump_tags
        print(f"[RUN] {cfg['id']} ...", flush=True)
        res = run_pair(cfg, env_nat, env_ora, worktree, hw_lock, build_dir, tmp_dir, "first_load_no_cache_drop")
        entries.append(res)
        print(f"  -> {res['label']} ppl={((res.get('native_ppl') or {}).get('ppl'))} "
              f"kl_mean={((res.get('logits_parity') or {}).get('kl_mean'))}", flush=True)

    # 4. OLMoE C ABI n_cpu_moe + P3 smoke check
    for tag, ngl, ncm, p3 in (("olmoe_c_abi_cpu", 0, -1, 0), ("olmoe_c_abi_sm86_p3", 99, 0, 1)):
        rc_c, cj, cerr, vp = run_cmd_json(
            hw_lock, worktree, tag[:24], 3, ngl > 0,
            [str(build_dir / "z8_eval_metrics"), "--model", str(olmoe), "--use-c-abi", "1",
             "--ngl", str(ngl), "--n-cpu-moe", str(ncm), "--p3", str(p3),
             "--n-ctx", "256", "--n-gen", "16", "--cache-state", "warm_no_cache_drop"],
            env_nat, timeout_s=180, poll_vram=(ngl > 0),
        )
        entries.append(_make_entry(
            tag, "c_abi_moe", "VERIFIED_REAL_MODEL" if (rc_c == 0 and cj) else "PARTIAL",
            f"c_abi_{'cuda_p3' if p3 else 'cpu'}", "physical_gpu" if ngl > 0 else "physical_cpu",
            model=olmoe.name, c_abi_result=cj, error=(cerr if rc_c != 0 else None), vram_poll=vp,
        ))

    # 5. RAM-guarded gemma-4-26B CPU smoke (pp<=32, n_ctx=256 only if MemAvailable > 18 GiB)
    mem_now = read_meminfo_kib()
    avail_gib = mem_now.get("MemAvailable", 0) / (1024 * 1024)
    if gemma4_26b.exists() and avail_gib > 18.0:
        print(f"[RUN] gemma4_26b_cpu_smoke (MemAvailable={avail_gib:.2f} GiB > 18 GiB) ...", flush=True)
        entries.append(run_pair(
            {"id": "gemma4_26b_cpu_smoke", "category": "smoke", "path": gemma4_26b, "ngl": 0,
             "n_ctx": 256, "ubatch": 64, "smoke_pp": 32, "eval_ppl": 0, "eval_nootxlm": 0, "n_gen": 1},
            env_nat, env_ora, worktree, hw_lock, build_dir, tmp_dir, "first_load_no_cache_drop",
        ))
    else:
        entries.append(_make_entry(
            "gemma4_26b_cpu_smoke", "smoke", "NOT_RUN", "cpu_ngl_0", "hardware_only",
            model=gemma4_26b.name, mem_available_gib=round(avail_gib, 2),
            not_run_reason="NOT_RUN_RAM_GUARD (MemAvailable <= 18 GiB or model absent)",
        ))

    # 6. Quantization & KV drift tables (relative to qwen2.5 FP16 / F16 KV)
    by_id = {e["id"]: e for e in entries}
    fp16_s = (by_id.get("qwen25_fp16_sm86") or {}).get("native_ppl") or {}
    q40_s = (by_id.get("qwen25_q40_sm86") or {}).get("native_ppl") or {}
    q4km_s = (by_id.get("qwen25_q4km_sm86") or {}).get("native_ppl") or {}
    q8kv = (by_id.get("kv_qwen25_q4km_q8_0_sm86") or {}).get("native_ppl") or {}
    q4kv = (by_id.get("kv_qwen25_q4km_q4_0_sm86") or {}).get("native_ppl") or {}
    def _cross_kl(ref_tag: str, nat_tag: str) -> dict[str, Any] | None:
        rp, np = tmp_dir / f"{ref_tag}.nat.z8lg", tmp_dir / f"{nat_tag}.nat.z8lg"
        if rp.exists() and np.exists():
            return compare_logits_dumps(rp, np)
        return None

    drift_summary = {
        "qwen25_weight_quant_vs_fp16_sm86": {
            "fp16_ppl": fp16_s.get("ppl"),
            "q4_0_ppl": q40_s.get("ppl"),
            "q4_0_delta_ppl": round(q40_s["ppl"] - fp16_s["ppl"], 5) if (q40_s.get("ppl") and fp16_s.get("ppl")) else None,
            "q4_0_vs_fp16_logits": _cross_kl("qwen25_fp16_sm86", "qwen25_q40_sm86"),
            "q4_k_m_ppl": q4km_s.get("ppl"),
            "q4_k_m_delta_ppl": round(q4km_s["ppl"] - fp16_s["ppl"], 5) if (q4km_s.get("ppl") and fp16_s.get("ppl")) else None,
            "q4_k_m_vs_fp16_logits": _cross_kl("qwen25_fp16_sm86", "qwen25_q4km_sm86"),
        },
        "qwen25_q4km_kv_quant_vs_f16_sm86": {
            "f16_kv_ppl": q4km_s.get("ppl"),
            "q8_0_kv_ppl": q8kv.get("ppl"),
            "q8_0_kv_delta_ppl": round(q8kv["ppl"] - q4km_s["ppl"], 5) if (q8kv.get("ppl") and q4km_s.get("ppl")) else None,
            "q8_0_kv_vs_f16_kv_logits": _cross_kl("qwen25_q4km_sm86", "kv_qwen25_q4km_q8_0_sm86"),
            "q4_0_kv_ppl": q4kv.get("ppl"),
            "q4_0_kv_delta_ppl": round(q4kv["ppl"] - q4km_s["ppl"], 5) if (q4kv.get("ppl") and q4km_s.get("ppl")) else None,
            "q4_0_kv_vs_f16_kv_logits": _cross_kl("qwen25_q4km_sm86", "kv_qwen25_q4km_q4_0_sm86"),
            "q4_0_kv_status": "EXPERIMENTAL (off by default)",
        },
    }
    for tag in keep_nat_dump_tags:
        try:
            (tmp_dir / f"{tag}.nat.z8lg").unlink()
        except OSError:
            pass

    # 7. Append synthetic-only and NOT_RUN entries strictly separated
    entries.extend(build_synthetic_and_notrun_entries(z8_results_root))

    # Model SHA-256 provenance map
    model_hashes: dict[str, dict[str, Any]] = {}
    for p in (q2_fp16, q2_q40, q2_q4km, smollm, qwen3, qwen35, gemma3, olmoe, gemma4_e4b, qwen4_s1):
        if p.exists():
            model_hashes[p.name] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    doc = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": host,
        "oracle_ref": "llama.cpp 1579b02 (mp.use_extra_bufts=false, cp.offload_kqv=cp.op_offload=(ngl>0))",
        "libgomp_note": LIBGOM_DELTA_NOTE,
        "model_hashes": model_hashes,
        "fail_closed_checks": fc_j if fc_j else {"error": fc_err},
        "drift_summary": drift_summary,
        "entries": entries,
    }
    reg = load_canonical_registry(Path(args.registry)) if args.registry else None
    reg_diff, reg_md = diff_against_registry(doc, reg) if reg is not None else (None, None)
    if reg_diff is not None:
        doc["registry_diff"] = reg_diff
    mat_path = out_dir / "matrix.json"
    md_path = out_dir / "summary.md"
    mat_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_summary(doc, registry_md=reg_md), encoding="utf-8")
    print(f"[DONE] wrote {mat_path} and {md_path}", flush=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Z8.4 automated model matrix harness (#61)")
    ap.add_argument("--worktree", default=".")
    ap.add_argument("--build-dir", required=False)
    ap.add_argument("--out-dir", required=False)
    ap.add_argument("--models-root", required=False)
    ap.add_argument("--z8-results-root", required=False)
    ap.add_argument("--backend-dir", required=False)
    ap.add_argument("--llama-bin", required=False)
    ap.add_argument("--hw-lock", required=False)
    ap.add_argument("--campaign", action="store_true")
    ap.add_argument("--diff", nargs=2, metavar=("OLD_JSON", "NEW_JSON"))
    ap.add_argument("--diff-registry", metavar="MATRIX_JSON")
    ap.add_argument("--registry", metavar="REGISTRY_JSON")
    ap.add_argument("--diff-out")
    ap.add_argument("--diff-md")
    args = ap.parse_args()
    if args.diff_registry or args.diff:
        try:
            reg = load_canonical_registry(Path(args.registry) if args.registry else DEFAULT_REGISTRY_PATH) if (args.diff_registry or args.registry) else None
            if args.diff_registry:
                mat_doc = json.loads(Path(args.diff_registry).read_text(encoding="utf-8"))
                if not isinstance(mat_doc, dict) or not isinstance(mat_doc.get("entries"), list):
                    raise ValueError(f"invalid matrix JSON {args.diff_registry}: missing 'entries' list")
                dj, dm = diff_against_registry(mat_doc, reg)
                rc = 1 if dj["has_findings"] else 0
            else:
                old_doc = json.loads(Path(args.diff[0]).read_text(encoding="utf-8"))
                new_doc = json.loads(Path(args.diff[1]).read_text(encoding="utf-8"))
                dj, dm = diff_matrices(old_doc, new_doc, registry=reg)
                rc = 0
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.diff_out:
            Path(args.diff_out).write_text(json.dumps(dj, indent=2) + "\n", encoding="utf-8")
        if args.diff_md:
            Path(args.diff_md).write_text(dm, encoding="utf-8")
        print(dm, end="")
        return rc
    if args.campaign:
        return run_campaign(args)
    ap.error("pass --campaign, --diff OLD NEW, or --diff-registry MATRIX_JSON")
    return 2


if __name__ == "__main__":
    sys.exit(main())
