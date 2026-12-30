#!/usr/bin/env python3
"""Per-trial performance variability & telemetry collectors (John6666 Section 3).

Source report:
  https://discuss.huggingface.co/t/running-35b-moe-models-on-consumer-hardware-zwaan-inference-beta-6-alpha-1/194901/2

Rules enforced:
- Missing/unreadable telemetry is returned as `None` (JSON `null`), strictly distinct from `0`.
- Host page residency (`mincore`) is strictly read-only; Linux page cache is never dropped.
- Separates host page cache effects from GPU expert cache occupancy/churn and clock jitter.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import mmap
import os
import resource
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import env_telemetry  # noqa: E402


def id_hash(ids: Sequence[int]) -> str:
    """Short 12-hex SHA-256 matching John6666's default Python JSON array hash."""
    return hashlib.sha256(json.dumps(list(ids)).encode("utf-8")).hexdigest()[:12]


def percentiles_ms(samples_ms: Sequence[float]) -> Dict[str, Optional[float]]:
    if not samples_ms:
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None}
    s = sorted(float(x) for x in samples_ms)

    def _pct(q: float) -> float:
        if len(s) == 1:
            return s[0]
        idx = (q / 100.0) * (len(s) - 1)
        lo = int(math.floor(idx))
        hi = min(lo + 1, len(s) - 1)
        frac = idx - lo
        return s[lo] * (1.0 - frac) + s[hi] * frac

    return {"p50_ms": _pct(50.0), "p95_ms": _pct(95.0), "p99_ms": _pct(99.0)}


def read_proc_self_io_read_bytes(proc_io_path: Path = Path("/proc/self/io")) -> Optional[int]:
    """Read Linux `/proc/self/io` `read_bytes`; returns `None` when unavailable."""
    try:
        for line in proc_io_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def delta_optional_int(start: Optional[int], end: Optional[int]) -> Optional[int]:
    if start is None or end is None or end < start:
        return None
    return int(end - start)


def read_rusage_faults() -> Dict[str, Optional[int]]:
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return {"minflt": int(ru.ru_minflt), "majflt": int(ru.ru_majflt)}
    except OSError:
        return {"minflt": None, "majflt": None}


def read_cpu_freq_mhz(sys_cpu_path: Path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")) -> Optional[float]:
    try:
        khz = float(sys_cpu_path.read_text(encoding="utf-8").strip())
        return khz / 1000.0 if khz > 0.0 else None
    except (OSError, ValueError):
        return None


def read_gpu_clocks_and_util() -> Dict[str, Optional[float]]:
    """Delegate to `env_telemetry.read_gpu_telemetry()`, preserving `None` when unavailable."""
    raw = env_telemetry.read_gpu_telemetry()
    if not raw.get("available"):
        return {
            "gpu_clock_sm_mhz": None,
            "gpu_clock_mem_mhz": None,
            "gpu_temp_c": None,
            "gpu_power_w": None,
        }
    return {
        "gpu_clock_sm_mhz": raw.get("sm_clock_mhz"),
        "gpu_clock_mem_mhz": raw.get("mem_clock_mhz"),
        "gpu_temp_c": raw.get("temperature_c"),
        "gpu_power_w": raw.get("power_draw_w"),
    }


def probe_file_mincore_residency(paths: Iterable[Path]) -> Optional[Dict[str, Any]]:
    """Read-only Linux `mincore(2)` page residency snapshot across one or more files.

    Maps files with `PROT_NONE` so it never faults in pages and never modifies OS page cache.
    """
    if sys.platform != "linux":
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        mmap_fn = libc.mmap
        mmap_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
        mmap_fn.restype = ctypes.c_void_p
        munmap_fn = libc.munmap
        munmap_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        munmap_fn.restype = ctypes.c_int
        mincore_fn = libc.mincore
        mincore_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        mincore_fn.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None

    page_sz = os.sysconf("SC_PAGESIZE")
    if page_sz <= 0:
        return None
    prot_none = getattr(mmap, "PROT_NONE", 0)
    map_failed = ctypes.c_void_p(-1).value

    per_file: List[Dict[str, Any]] = []
    total_bytes = 0
    total_resident = 0
    for raw_path in paths:
        p = Path(raw_path)
        try:
            fd = os.open(str(p), os.O_RDONLY)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            fsize = int(st.st_size)
            total_bytes += fsize
            if fsize == 0:
                per_file.append({"path": str(p), "size_bytes": 0, "resident_bytes": 0, "resident_mib": 0.0})
                continue
            addr = mmap_fn(None, fsize, prot_none, mmap.MAP_SHARED, fd, 0)
            if addr is None or addr == map_failed:
                return None
            try:
                n_pages = (fsize + page_sz - 1) // page_sz
                vec = ctypes.create_string_buffer(n_pages)
                if mincore_fn(ctypes.c_void_p(addr), fsize, vec) != 0:
                    return None
                res_pages = sum(1 for b in vec.raw if (b & 1) != 0)
            finally:
                munmap_fn(ctypes.c_void_p(addr), fsize)
            res_bytes = min(fsize, res_pages * page_sz)
            total_resident += res_bytes
            per_file.append(
                {
                    "path": str(p),
                    "size_bytes": fsize,
                    "resident_bytes": res_bytes,
                    "resident_mib": res_bytes / (1024.0 * 1024.0),
                }
            )
        except (OSError, ValueError):
            return None
        finally:
            os.close(fd)

    if not per_file:
        return None
    return {
        "total_bytes": total_bytes,
        "resident_bytes": total_resident,
        "resident_mib": total_resident / (1024.0 * 1024.0),
        "ratio": (total_resident / total_bytes) if total_bytes > 0 else 0.0,
        "shards": per_file,
    }


def classify_zero_read_variance(
    trial_a: Dict[str, Any],
    trial_b: Dict[str, Any],
    *,
    speed_rel_threshold: float = 0.05,
) -> Dict[str, Any]:
    """Analyze two trials with identical output hashes and zero charged storage reads.

    Specifically addresses John6666 Block 4 R1 vs R2 (18.738 vs 22.854 tok/s, same hash,
    `read_bytes == 0`), keeping missing telemetry (`None`) strictly distinct from `0`.
    """
    notes: List[str] = []
    out_a = trial_a.get("output_token_hash")
    out_b = trial_b.get("output_token_hash")
    if out_a is None or out_b is None:
        return {"classification": "inconclusive_missing_telemetry", "reasons": ["output_token_hash_missing"]}
    if out_a != out_b:
        return {"classification": "output_diverged", "reasons": [f"output_hash:{out_a}!={out_b}"]}

    if trial_a.get("degenerate_repetition") or trial_b.get("degenerate_repetition"):
        return {"classification": "invalid_degenerate_repetition", "reasons": ["degenerate_repetition_flagged"]}

    rb_a = trial_a.get("proc_io_read_bytes_decode")
    rb_b = trial_b.get("proc_io_read_bytes_decode")
    if rb_a is None or rb_b is None:
        return {"classification": "inconclusive_missing_telemetry", "reasons": ["proc_io_read_bytes_decode_missing"]}
    if rb_a != 0 or rb_b != 0:
        return {
            "classification": "storage_io_present",
            "reasons": [f"proc_io_read_bytes_decode:{rb_a},{rb_b}"],
        }

    tps_a = trial_a.get("decode_tok_s")
    tps_b = trial_b.get("decode_tok_s")
    if tps_a is None or tps_b is None or min(tps_a, tps_b) <= 0.0:
        return {"classification": "inconclusive_missing_telemetry", "reasons": ["decode_tok_s_missing_or_invalid"]}
    rel_diff = abs(float(tps_b) - float(tps_a)) / max(float(tps_a), float(tps_b))
    if rel_diff < speed_rel_threshold:
        return {"classification": "within_noise_threshold", "rel_speed_diff": rel_diff, "reasons": []}

    # Check placement / scheduler split changes first.
    for key in ("prefill_sched_splits", "decode_sched_splits", "op_offload_switches_trial"):
        va, vb = trial_a.get(key), trial_b.get(key)
        if va is not None and vb is not None and va != vb:
            notes.append(f"placement_change:{key}:{va}->{vb}")
    if notes:
        return {"classification": "placement_or_split_change", "rel_speed_diff": rel_diff, "reasons": notes}

    # Check GPU expert cache residency/churn (persists across reset()).
    ec_reasons: List[str] = []
    missing_ec = False
    for key in ("ec_res_start", "ec_trial_hits", "ec_trial_misses", "ec_trial_promos_done"):
        va, vb = trial_a.get(key), trial_b.get(key)
        if va is None or vb is None:
            missing_ec = True
            continue
        if va != vb:
            ec_reasons.append(f"{key}:{va}->{vb}")

    # Check CPU/GPU clocks and utilization.
    clock_reasons: List[str] = []
    missing_clocks = False
    for key in ("gpu_clock_sm_mhz", "cpu_freq_mhz", "gpu_util_pct"):
        va, vb = trial_a.get(key), trial_b.get(key)
        if va is None or vb is None:
            missing_clocks = True
            continue
        base = max(abs(float(va)), abs(float(vb)), 1.0)
        if abs(float(vb) - float(va)) / base >= 0.05:
            clock_reasons.append(f"{key}:{va}->{vb}")

    if ec_reasons and clock_reasons:
        return {
            "classification": "mixed_expert_cache_and_clock_shift",
            "rel_speed_diff": rel_diff,
            "reasons": ec_reasons + clock_reasons,
        }
    if ec_reasons:
        return {
            "classification": "gpu_expert_cache_state_or_churn_delta",
            "rel_speed_diff": rel_diff,
            "reasons": ec_reasons,
        }
    if clock_reasons:
        return {
            "classification": "clock_or_utilization_shift",
            "rel_speed_diff": rel_diff,
            "reasons": clock_reasons,
        }
    if missing_ec or missing_clocks:
        miss = []
        if missing_ec:
            miss.append("expert_cache_trial_counters_missing")
        if missing_clocks:
            miss.append("clock_or_util_telemetry_missing")
        return {
            "classification": "inconclusive_missing_telemetry",
            "rel_speed_diff": rel_diff,
            "reasons": miss,
        }
    return {
        "classification": "unattributed_host_or_driver_jitter",
        "rel_speed_diff": rel_diff,
        "reasons": ["zero_reads_same_hash_same_ec_same_clocks"],
    }
