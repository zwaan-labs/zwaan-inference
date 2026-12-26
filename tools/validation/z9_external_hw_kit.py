#!/usr/bin/env python3
"""Z9 external hardware discovery, nootxlm-compatible matrix planner, and Colab manifest CLI.

Pure Python 3 stdlib only. Zero third-party dependencies. Zero external network calls.
Zero PII emitted in JSON outputs (paths, usernames, hostnames, UUIDs, tokens, raw PCI BDFs scrubbed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION_DISCOVER = "zwaan.z9.hw_discovery.v1"
SCHEMA_VERSION_SERVING = "zwaan.nootxlm.serving.v1"
SCHEMA_VERSION_Z9_MATRIX = "zwaan.z9.external_matrix.v1"
SCHEMA_VERSION_COLAB = "zwaan.z9.colab_manifest.v1"
SAMPLING_CAVEAT = "Discrete polling outside decode hot path; sub-interval dips may go unobserved."
BASELINE_REF_Z6 = "d0ec16d6"

FLOATING_REFS = {"main", "master", "head", "origin/main", "origin/master", "latest", "nightly"}
ARCH_FAMILIES = ("dense", "moe", "hybrid", "recurrent", "ple")
COVERAGE_MODES = (
    "cpu_only",
    "full_gpu",
    "partial_gpu",
    "adaptive_placement",
    "quantization_sweep",
    "context_scaling",
)
SERVING_CHECKS = (
    "concurrency",
    "prefix_reuse",
    "cancellation",
    "model_switching",
    "failure_recovery",
)
SENSITIVE_KEYS = {
    "hostname",
    "host_name",
    "username",
    "user",
    "serial",
    "device_serial",
    "uuid",
    "gpu_uuid",
    "api_token",
    "authorization",
    "bearer_token",
    "raw_pci_bus_id",
}

_RE_UNIX_HOME = re.compile(r"/(?:home|Users)/[^/\s'\"\\:]+")
_RE_WIN_HOME = re.compile(r"[A-Za-z]:\\Users\\[^\\\s'\"]+")
_RE_GPU_UUID = re.compile(r"\b(?:GPU|MIG)-[0-9a-fA-F\-]{8,}\b")
_RE_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-+/=]+")
_RE_API_KEY = re.compile(r"\b(?:sk|hf|ghp|gho)_[A-Za-z0-9_\-]{10,}\b|\bsk-[A-Za-z0-9_\-]{12,}\b")
_RE_PCI_BDF = re.compile(r"\b(?:[0-9a-fA-F]{4,8}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b")
_RE_SAFE_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-+]*$")


def _anon_pci(raw: str) -> str:
    norm = normalize_pci_bus_id(raw)
    if not norm:
        return "pci-unknown"
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8]
    return f"pci-{digest}"


def normalize_pci_bus_id(raw: str) -> str:
    s = "".join(ch.lower() for ch in raw if not ch.isspace())
    if not s:
        return ""
    parts = s.split(":")
    if len(parts) == 2:
        return f"0000:{parts[0]}:{parts[1]}"
    if len(parts) == 3:
        dom = parts[0].lstrip("0") or "0"
        if len(dom) <= 4:
            dom = dom.zfill(4)
        return f"{dom}:{parts[1]}:{parts[2]}"
    return s


def scrub_text(value: str) -> str:
    out = _RE_UNIX_HOME.sub("/home/<redacted>", value)
    out = _RE_WIN_HOME.sub(r"C:\\Users\\<redacted>", out)
    out = _RE_GPU_UUID.sub("<redacted-gpu-uuid>", out)
    out = _RE_BEARER.sub("Bearer <redacted>", out)
    out = _RE_API_KEY.sub("<redacted-token>", out)
    out = _RE_PCI_BDF.sub(lambda m: _anon_pci(m.group(0)), out)
    return out


def scrub_pii(obj: Any) -> Any:
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in SENSITIVE_KEYS:
                cleaned[k] = "<redacted>"
            else:
                cleaned[k] = scrub_pii(v)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [scrub_pii(item) for item in obj]
    if isinstance(obj, str):
        return scrub_text(obj)
    return obj


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _parse_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    try:
        return int(raw.strip(), 0)
    except ValueError:
        return None


def _parse_cpu_list(raw: str) -> list[int]:
    ids: set[int] = set()
    for part in raw.strip().split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            try:
                lo, hi = int(a.strip()), int(b.strip())
            except ValueError:
                continue
            if 0 <= lo <= hi and (hi - lo) <= 4096:
                ids.update(range(lo, hi + 1))
        else:
            try:
                ids.add(int(p))
            except ValueError:
                continue
    return sorted(ids)


def _parse_speed_gts(raw: str | None) -> float:
    if not raw:
        return 0.0
    tok = raw.strip().split()[0]
    try:
        return float(tok)
    except ValueError:
        return 0.0


def _pcie_gen_to_gts(gen: int) -> float:
    return {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0}.get(gen, 0.0)


def estimate_pcie_bw_gbs(speed_gts: float, width: int) -> float:
    """Match rust/crates/zwaan-core/src/hw_discovery/gpu.rs:162-169."""
    if speed_gts <= 0.0 or width <= 0:
        return 0.0
    enc_eff = 0.80 if speed_gts < 7.0 else (128.0 / 130.0)
    raw_gbs = (speed_gts * float(width) * enc_eff) / 8.0
    return round(raw_gbs * 0.82, 1)


def _read_pcie_link(dev_dir: Path) -> tuple[float, int, float, int]:
    def _w(val: int | None) -> int:
        return val if val is not None and 0 < val <= 32 else 0

    ep_max_spd = _parse_speed_gts(_read_text(dev_dir / "max_link_speed"))
    ep_max_w = _w(_parse_int(_read_text(dev_dir / "max_link_width")))
    try:
        parent = dev_dir.resolve().parent
    except OSError:
        parent = dev_dir.parent
    p_max_spd = _parse_speed_gts(_read_text(parent / "max_link_speed"))
    p_max_w = _w(_parse_int(_read_text(parent / "max_link_width")))
    max_spd = min(ep_max_spd, p_max_spd) if (ep_max_spd > 0 and p_max_spd > 0) else ep_max_spd
    max_w = min(ep_max_w, p_max_w) if (ep_max_w > 0 and p_max_w > 0) else ep_max_w
    cur_spd = _parse_speed_gts(_read_text(dev_dir / "current_link_speed"))
    cur_w = _w(_parse_int(_read_text(dev_dir / "current_link_width")))
    return (max_spd, max_w, cur_spd, cur_w)


def _is_gpu_pci_class(cls_raw: str | None) -> bool:
    if not cls_raw:
        return False
    c = cls_raw.strip().lower()
    return c.startswith("0x0300") or c.startswith("0x0302") or c.startswith("0x0380")


def _classify_uma(dev_dir: Path, norm_bus: str, vendor_id: str, ded_vram_mib: float, spd: float, width: int) -> bool:
    if spd > 0.0 and width >= 4 and (
        (vendor_id == "0x1002" and ded_vram_mib >= 4096.0) or (vendor_id == "0x8086" and width >= 8)
    ):
        return False
    if vendor_id == "0x1002" and ded_vram_mib <= 512.0:
        gtt = _parse_int(_read_text(dev_dir / "mem_info_gtt_total")) or 0
        if gtt > 0:
            return True
    parts = norm_bus.split(":")
    return len(parts) == 3 and parts[1] == "00"


def _default_run_cmd(argv: list[str], timeout_s: float = 3.0) -> str | None:
    if not shutil.which(argv[0]):
        return None
    try:
        proc = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _discover_cpu(cpu_sysfs: Path, node_sysfs: Path, cpuinfo_path: Path) -> dict[str, Any]:
    cpu_ids: list[int] = []
    if cpu_sysfs.is_dir():
        for entry in sorted(cpu_sysfs.iterdir()):
            name = entry.name
            if name.startswith("cpu") and name[3:].isdigit():
                online = _read_text(entry / "online")
                if online != "0":
                    cpu_ids.append(int(name[3:]))
    cpu_ids.sort()
    logical = len(cpu_ids) if cpu_ids else (os.cpu_count() or 1)
    core_groups: set[tuple[int, ...]] = set()
    for cid in cpu_ids:
        base = cpu_sysfs / f"cpu{cid}" / "topology"
        sibs = _read_text(base / "core_cpus_list") or _read_text(base / "thread_siblings_list")
        if sibs:
            parsed = tuple(_parse_cpu_list(sibs))
            if parsed:
                core_groups.add(parsed)
                continue
        pkg = _parse_int(_read_text(base / "physical_package_id")) or 0
        core = _parse_int(_read_text(base / "core_id"))
        core_groups.add((pkg, core if core is not None else cid))
    physical = len(core_groups) if core_groups else max(1, logical // 2)

    numa_nodes: list[dict[str, Any]] = []
    if node_sysfs.is_dir():
        for entry in sorted(node_sysfs.iterdir()):
            if entry.name.startswith("node") and entry.name[4:].isdigit():
                clist = _parse_cpu_list(_read_text(entry / "cpulist") or "")
                if clist:
                    numa_nodes.append({"node_id": int(entry.name[4:]), "cpu_count": len(clist)})
    flags: set[str] = set()
    ci = _read_text(cpuinfo_path) or ""
    for line in ci.splitlines():
        if line.startswith(("flags", "Features")) and ":" in line:
            flags.update(line.split(":", 1)[1].strip().split())
    isa_keys = ("avx2", "avx512f", "avx512_vnni", "avx512_bf16", "amx_tile", "neon", "asimddp", "i8mm", "sve")
    return {
        "arch": platform.machine(),
        "logical_cores": logical,
        "physical_cores": physical,
        "numa_node_count": max(1, len(numa_nodes)),
        "numa_nodes": numa_nodes,
        "isa_flags": {k: (k in flags) for k in isa_keys},
        "ddr_bw": {
            "theoretical_gbs": None,
            "measured_gbs": None,
            "measured_bw_status": "NOT_TESTED",
        },
    }


def _discover_memory(meminfo_path: Path) -> dict[str, Any]:
    kv: dict[str, int] = {}
    for line in (_read_text(meminfo_path) or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            try:
                kv[parts[0][:-1]] = int(parts[1])
            except ValueError:
                pass
    tot = round(kv.get("MemTotal", 0) / 1024.0, 1) if "MemTotal" in kv else None
    avail = round(kv.get("MemAvailable", 0) / 1024.0, 1) if "MemAvailable" in kv else None
    sw_tot = round(kv.get("SwapTotal", 0) / 1024.0, 1) if "SwapTotal" in kv else None
    sw_free = round(kv.get("SwapFree", 0) / 1024.0, 1) if "SwapFree" in kv else None
    return {
        "ram_total_mib": tot,
        "ram_available_mib": avail,
        "swap_total_mib": sw_tot,
        "swap_free_mib": sw_free,
    }


def _parse_nvidia_smi_csv(text: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        bus = normalize_pci_bus_id(parts[0])
        try:
            tot = float(parts[1])
            free = float(parts[2])
            used = float(parts[3]) if parts[3] not in ("[N/A]", "") else max(0.0, tot - free)
        except ValueError:
            continue
        gen = _parse_int(parts[5]) if len(parts) > 5 else None
        width = _parse_int(parts[6]) if len(parts) > 6 else None
        drv = parts[4] if parts[4] not in ("[N/A]", "") else None
        result[bus] = {
            "total_vram_mib": round(tot, 1),
            "free_vram_mib": round(free, 1),
            "used_vram_mib": round(used, 1),
            "driver_version": drv,
            "pcie_max_speed_gts": _pcie_gen_to_gts(gen or 0),
            "pcie_max_width": width or 0,
        }
    return result


def parse_nvidia_topo_matrix(text: str, slot_by_gpu_idx: dict[str, str]) -> list[dict[str, Any]]:
    """Parse `nvidia-smi topo -m` into anonymized pairwise link descriptors."""
    rows: list[list[str]] = []
    headers: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        toks = line.split()
        if not headers and any(t.startswith("GPU") for t in toks):
            headers = [t for t in toks if t.startswith("GPU")]
            continue
        if toks[0].startswith("GPU") and len(toks) > len(headers):
            rows.append(toks[: 1 + len(headers)])
    links: list[dict[str, Any]] = []
    for row in rows:
        src = row[0]
        src_slot = slot_by_gpu_idx.get(src, src.lower())
        for j, dst in enumerate(headers):
            if src == dst or (j + 1) >= len(row):
                continue
            code = row[j + 1]
            dst_slot = slot_by_gpu_idx.get(dst, dst.lower())
            kind = "nvlink" if code.startswith("NV") else {
                "PIX": "pcie_switch_pix",
                "PXB": "pcie_bridge_pxb",
                "PHB": "pcie_host_bridge_phb",
                "NODE": "numa_node",
                "SYS": "cross_socket_sys",
            }.get(code, f"other:{code}")
            links.append({
                "src_slot": src_slot,
                "dst_slot": dst_slot,
                "topo_code": code,
                "kind": kind,
                "p2p_direct_accessible": "unknown",
                "theoretical_bw_gbs": None,
                "measured_bw_gbs": None,
                "measured_bw_status": "NOT_TESTED",
            })
    return links


def discover_hardware(
    *,
    pci_root: Path = Path("/sys/bus/pci/devices"),
    cpu_sysfs: Path = Path("/sys/devices/system/cpu"),
    node_sysfs: Path = Path("/sys/devices/system/node"),
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    meminfo_path: Path = Path("/proc/meminfo"),
    allow_wake: bool = False,
    run_cmd: Callable[[list[str]], str | None] = _default_run_cmd,
) -> dict[str, Any]:
    cpu = _discover_cpu(cpu_sysfs, node_sysfs, cpuinfo_path)
    memory = _discover_memory(meminfo_path)
    raw_devs: list[dict[str, Any]] = []
    active_nv_buses: list[str] = []

    if pci_root.is_dir():
        for dev in sorted(pci_root.iterdir()):
            if not _is_gpu_pci_class(_read_text(dev / "class")):
                continue
            vendor_id = (_read_text(dev / "vendor") or "").lower()
            device_id = (_read_text(dev / "device") or "").lower()
            norm_bus = normalize_pci_bus_id(dev.name)
            rstatus = (_read_text(dev / "power/runtime_status") or "unknown").lower()
            numa_raw = _parse_int(_read_text(dev / "numa_node"))
            numa_node = numa_raw if (numa_raw is not None and numa_raw >= 0) else None
            max_spd, max_w, cur_spd, cur_w = _read_pcie_link(dev)
            if vendor_id == "0x10de" and (rstatus == "active" or allow_wake):
                active_nv_buses.append(norm_bus)
            raw_devs.append({
                "dir": dev,
                "vendor_id": vendor_id,
                "device_id": device_id,
                "bus_norm": norm_bus,
                "bus_anon": _anon_pci(norm_bus),
                "runtime_status": rstatus,
                "numa_node": numa_node,
                "max_spd": max_spd,
                "max_w": max_w,
                "cur_spd": cur_spd,
                "cur_w": cur_w,
            })

    nv_map: dict[str, dict[str, Any]] = {}
    if active_nv_buses or not pci_root.is_dir():
        out = run_cmd([
            "nvidia-smi",
            "--query-gpu=pci.bus_id,memory.total,memory.free,memory.used,driver_version,pcie.link.gen.max,pcie.link.width.max",
            "--format=csv,noheader,nounits",
        ])
        if out:
            nv_map = _parse_nvidia_smi_csv(out)
    if not raw_devs and not pci_root.is_dir() and nv_map:
        for bus_norm, info in sorted(nv_map.items()):
            raw_devs.append({
                "dir": pci_root, "vendor_id": "0x10de", "device_id": "unknown",
                "bus_norm": bus_norm, "bus_anon": _anon_pci(bus_norm),
                "runtime_status": "active", "numa_node": None,
                "max_spd": info["pcie_max_speed_gts"], "max_w": info["pcie_max_width"],
                "cur_spd": info["pcie_max_speed_gts"], "cur_w": info["pcie_max_width"],
            })

    gpus: list[dict[str, Any]] = []
    active_nv_slots: dict[str, str] = {}
    active_amd_count = 0
    for idx, d in enumerate(raw_devs):
        slot = f"gpu{idx}"
        vid = d["vendor_id"]
        spd, width = d["max_spd"], d["max_w"]
        total_mib: float | None = None
        free_mib: float | None = None
        driver_ver: str | None = None
        backend = "unknown"
        usable = False
        is_uma = False
        if vid == "0x10de":
            backend = "cuda"
            info = nv_map.get(d["bus_norm"])
            if info:
                total_mib = info["total_vram_mib"]
                free_mib = info["free_vram_mib"]
                driver_ver = info["driver_version"]
                if spd <= 0.0:
                    spd = info["pcie_max_speed_gts"]
                if width <= 0:
                    width = info["pcie_max_width"]
                usable = (total_mib or 0.0) > 0.0
                if usable:
                    active_nv_slots[f"GPU{len(active_nv_slots)}"] = slot
        elif vid == "0x1002":
            backend = "rocm"
            vt = _parse_int(_read_text(d["dir"] / "mem_info_vram_total")) or 0
            vu = _parse_int(_read_text(d["dir"] / "mem_info_vram_used")) or 0
            total_mib = round(vt / 1_048_576.0, 1) if vt > 0 else None
            free_mib = round(max(0, vt - vu) / 1_048_576.0, 1) if vt > 0 else None
            is_uma = _classify_uma(d["dir"], d["bus_norm"], vid, total_mib or 0.0, spd, width)
            usable = d["runtime_status"] != "suspended" and (total_mib or 0.0) > 0.0
            if usable:
                active_amd_count += 1
        elif vid == "0x8086":
            backend = "vulkan"
            is_uma = _classify_uma(d["dir"], d["bus_norm"], vid, 0.0, spd, width)
            usable = False  # verified only when Vulkan ICD + runtime probe succeed

        theo_bw = estimate_pcie_bw_gbs(spd, width) if not is_uma else None
        gpus.append({
            "slot": slot,
            "bus_id_hash": d["bus_anon"],
            "vendor_id": vid,
            "device_id": d["device_id"],
            "backend_hint": backend,
            "runtime_status": d["runtime_status"],
            "usable": usable,
            "is_unified_memory": is_uma,
            "numa_node": d["numa_node"],
            "total_vram_mib": total_mib,
            "free_vram_mib": free_mib,
            "driver_version": driver_ver,
            "pcie_max_speed_gts": spd,
            "pcie_max_width": width,
            "pcie_current_speed_gts": d["cur_spd"],
            "pcie_current_width": d["cur_w"],
            "pcie_bw": {
                "theoretical_unidirectional_gbs": theo_bw if (theo_bw and theo_bw > 0) else None,
                "theoretical_basis": "pcie_link_encoding_x_0.82_dma_eff" if (theo_bw and theo_bw > 0) else "unavailable",
                "measured_h2d_gbs": None,
                "measured_d2h_gbs": None,
                "measured_bw_status": "NOT_TESTED",
            },
        })

    vk_summary = run_cmd(["vulkaninfo", "--summary"])
    rocm_topo_raw = run_cmd(["rocm-smi", "--showtoponuma", "--showtopohops"]) if active_amd_count >= 2 else None
    p2p_links: list[dict[str, Any]] = []
    p2p_status = "NOT_TESTED"
    if len(active_nv_slots) >= 2:
        topo_txt = run_cmd(["nvidia-smi", "topo", "-m"])
        if topo_txt:
            p2p_links = parse_nvidia_topo_matrix(topo_txt, active_nv_slots)
            p2p_status = "topology_probed_peer_copy_NOT_TESTED"
    elif rocm_topo_raw:
        p2p_status = "rocm_topo_probed_peer_copy_NOT_TESTED"

    backends_present = {
        "cuda": any(g["backend_hint"] == "cuda" and g["usable"] for g in gpus),
        "rocm": any(g["backend_hint"] == "rocm" and g["usable"] for g in gpus),
        "vulkan": bool(vk_summary),
        "metal": sys.platform == "darwin",
        "cpu": True,
    }
    usable_gpu_count = sum(1 for g in gpus if g["usable"])
    payload = {
        "schema_version": SCHEMA_VERSION_DISCOVER,
        "os": platform.system().lower(),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu": cpu,
        "memory": memory,
        "gpus": gpus,
        "usable_gpu_count": usable_gpu_count,
        "backends_present": backends_present,
        "p2p_matrix": {
            "status": p2p_status,
            "links": p2p_links,
            "note": "Topology probing does not verify runtime peer copy BW; run peer copy microbench on >=2 GPUs.",
        },
        "privacy": "scrubbed_no_pii_no_raw_pci_bdf_no_uuids",
    }
    return scrub_pii(payload)


def _empty_percentiles() -> dict[str, None]:
    return {"p50": None, "p95": None, "p99": None}


def build_plan_matrix(
    discovery: dict[str, Any],
    *,
    workload_kind: str = "hardware_only",
    model_sha256: str | None = None,
    clients: tuple[int, ...] = (1, 4, 8, 16, 32),
) -> dict[str, Any]:
    if workload_kind not in ("physical_gpu", "synthetic_test", "hardware_only"):
        raise ValueError(f"invalid workload_kind: {workload_kind}")
    usable_gpus = int(discovery.get("usable_gpu_count") or 0)
    backends = discovery.get("backends_present") or {}
    multi_gpu = usable_gpus >= 2

    def _conc_entry(c: int) -> dict[str, Any]:
        reason = (
            "NOT_TESTED: plan-only matrix emission; no live benchmark executed."
            if (c <= 4 or multi_gpu)
            else f"NOT_TESTED: clients={c} awaiting physical >=8-80 GB GPU external validation."
        )
        return {
            "clients": c,
            "status": "NOT_RUN",
            "not_run_reason": reason,
            "arrival_pattern": "closed_loop",
            "target_rps": None,
            "requests_total": 0,
            "requests_completed": 0,
            "requests_rejected_429": 0,
            "requests_cancelled": 0,
            "requests_timed_out_504": 0,
            "requests_failed": 0,
            "throughput_tok_s_total": None,
            "slo_config": {"ttft_p95_ms": None, "itl_p95_ms": None, "e2e_p99_ms": None},
            "slo_goodput_req_s": None,
            "slo_goodput_pct": None,
            "ttft_with_queue_ms": _empty_percentiles(),
            "ttft_without_queue_ms": _empty_percentiles(),
            "queue_wait_ms": _empty_percentiles(),
            "itl_ms": _empty_percentiles(),
            "e2e_ms": _empty_percentiles(),
            "prefix_cache": {
                "hits": 0,
                "misses": 0,
                "compatible_hits": 0,
                "reused_tokens": 0,
                "evictions": 0,
                "cow_copies": 0,
                "cow_bytes": 0,
                "lookup_us_mean": None,
                "restore_us_mean": None,
                "amortized_e2e_ratio_vs_cold": None,
            },
            "vram_headroom": {
                "measurement_phase": "pre_cuda_init",
                "pre_init_free_bytes": None,
                "post_init_free_bytes": None,
                "headroom_delta_bytes": None,
            },
            "safety_floors_ref": "benchmark.safety_floors",
        }

    serving_extension = {
        "schema_version": SCHEMA_VERSION_SERVING,
        "workload_kind": workload_kind,
        "status": "NOT_RUN",
        "not_run_reason": "NOT_TESTED: matrix generated offline; execute on target external host to populate measurements.",
        "matched_z6_single_req_gate": {
            "status": "NOT_RUN",
            "baseline_ref": BASELINE_REF_Z6,
            "model_sha256": model_sha256,
            "decode_span_tok_s_delta_pct": None,
            "prefill_tok_s_delta_pct": None,
            "peak_rss_delta_mib": None,
            "peak_vram_delta_mib": None,
            "logit_parity_ok": None,
            "not_run_reason": "NOT_TESTED: matched single-request comparison not executed in plan-matrix mode.",
        },
        "concurrency_matrix": [_conc_entry(c) for c in clients],
        "expert_residency_validation": {
            "status": "NOT_RUN",
            "not_run_reason": "NOT_TESTED: optional Benny Labs 4-way matched-capacity generalization backlog.",
            "attribution": "Benny Labs",
            "strategy": None,
            "cache_capacity_slots": None,
            "prefill_hit_rate": None,
            "decode_hit_rate": None,
            "profile_prompt_set_sha256": None,
            "eval_in_domain_sha256": None,
            "eval_out_of_domain_sha256": None,
            "h2d_bytes": None,
            "d2h_bytes": None,
            "transfer_ms": None,
            "saved_compute_ms": None,
        },
        "sampling_caveat": SAMPLING_CAVEAT,
    }

    topo_specs = [
        ("single_gpu_fast_path", usable_gpus >= 1, "requires >=1 usable GPU"),
        ("multi_gpu_pp_layer_split", multi_gpu, "requires >=2 usable physical GPUs"),
        ("multi_gpu_tp_tensor_split", multi_gpu, "requires >=2 usable physical GPUs + collective backend"),
        ("multi_gpu_ep_expert_split", multi_gpu, "requires >=2 usable physical GPUs + G4 MoE ABI"),
        ("multi_gpu_p2p_probe", multi_gpu, "requires >=2 usable physical GPUs"),
        ("hybrid_igpu_dgpu", usable_gpus >= 1 and any(g.get("is_unified_memory") for g in discovery.get("gpus", [])), "requires co-present iGPU + dGPU"),
        ("uma_unified", any(g.get("is_unified_memory") for g in discovery.get("gpus", [])), "requires UMA/Apple Silicon/APU host"),
        ("multi_node_distributed", False, "no real multi-node network transport shipped (RFC-Z9-DEP-01)"),
    ]
    z9_cells: list[dict[str, Any]] = []
    for name, present, req_note in topo_specs:
        z9_cells.append({
            "cell_id": f"topology:{name}",
            "category": "topology",
            "hardware_present": bool(present),
            "status": "NOT_TESTED",
            "reason": "eligible_not_executed" if present else f"hardware_or_runtime_absent: {req_note}",
            "measured_metrics": None,
        })
    for be_name in ("cuda", "rocm", "vulkan", "metal", "cpu"):
        present = bool(backends.get(be_name, False))
        z9_cells.append({
            "cell_id": f"backend:{be_name}",
            "category": "backend",
            "hardware_present": present,
            "status": "NOT_TESTED",
            "reason": "eligible_not_executed" if present else f"backend_absent: {be_name}",
            "measured_metrics": None,
        })
    for fam in ARCH_FAMILIES:
        z9_cells.append({
            "cell_id": f"arch:{fam}",
            "category": "architecture_family",
            "hardware_present": True,
            "status": "NOT_TESTED",
            "reason": "pending_external_model_run",
            "measured_metrics": None,
        })

    out = {
        "benchmark": {"serving_extension": serving_extension},
        "z9_external_matrix": {
            "schema_version": SCHEMA_VERSION_Z9_MATRIX,
            "workload_kind": workload_kind,
            "usable_gpu_count": usable_gpus,
            "cells": z9_cells,
            "honesty_rule": "Absent hardware/multi-GPU cells remain NOT_TESTED with null metrics; never substitute synthetic runs.",
        },
    }
    return scrub_pii(out)


def build_colab_manifest(release_ref: str, *, model_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    if "\n" in release_ref or "\r" in release_ref:
        raise ValueError(f"invalid control character in --release-ref {release_ref!r}")
    ref = release_ref.strip()
    if not ref or ref.lower() in FLOATING_REFS:
        raise ValueError(
            f"floating or empty --release-ref {release_ref!r} rejected; pass a pinned release tag/RC/SHA per release-strategy-v3.md §5.1"
        )
    if len(ref) > 128 or ".." in ref or not _RE_SAFE_REF.fullmatch(ref):
        raise ValueError(
            f"unsafe --release-ref {release_ref!r} rejected; allowed characters are [A-Za-z0-9._/-+] with no '..' segments"
        )
    manifest = {
        "schema_version": SCHEMA_VERSION_COLAB,
        "release_ref": ref,
        "ci_isolation_policy": "non_blocking_external_validation",
        "nootxlm_protocol_ref": "docs/benchmarks/nootxlm-matched-comparison-protocol.md",
        "release_gate_ref": "docs/roadmap/release-strategy-v3.md#5-permanent-external-hardware--architecture-validation-gate-pre-release--stable",
        "architecture_families": list(ARCH_FAMILIES),
        "coverage_modes": list(COVERAGE_MODES),
        "serving_checks": list(SERVING_CHECKS),
        "absent_hardware_policy": "NOT_TESTED",
        "dynamic_discovery_required": True,
        "hardcoded_host_assumptions": False,
        "package_sha256_inputs": {
            "cpu_wheel_sha256": None,
            "cuda_wheel_sha256": None,
            "model_sha256": model_sha256,
        },
        "export_artifacts": [
            "discovery.json",
            "plan_matrix.json",
            "results.json",
            "SHA256SUMS.txt",
        ],
        "status": "NOT_TESTED",
    }
    script = "\n".join([
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# Zwaan Z9 external/Colab validation runner (pinned ref: {ref})",
        "# Aligns with docs/roadmap/release-strategy-v3.md §5 (strictly isolated from mandatory CI).",
        'OUT_DIR="${1:-./z9-external-out}"',
        'mkdir -p "$OUT_DIR"',
        f'printf "%s\\n" {shlex.quote(f"release_ref={ref}")} > "$OUT_DIR/manifest_ref.txt"',
        'python3 tools/validation/z9_external_hw_kit.py discover > "$OUT_DIR/discovery.json"',
        'python3 tools/validation/z9_external_hw_kit.py plan-matrix --discovery-json "$OUT_DIR/discovery.json" --workload-kind hardware_only > "$OUT_DIR/plan_matrix.json"',
        'if command -v sha256sum >/dev/null 2>&1; then',
        '  (cd "$OUT_DIR" && sha256sum discovery.json plan_matrix.json manifest_ref.txt > SHA256SUMS.txt)',
        'fi',
        'echo "NOT_TESTED: install pinned Zwaan wheel for ref and run nootxlm protocol for physical metrics."',
        "",
    ])
    return scrub_pii(manifest), script


def _run_self_test() -> int:
    # 1. PCIe math parity with gpu.rs:162-169
    assert estimate_pcie_bw_gbs(8.0, 4) == 3.2, f"unexpected Gen3 x4 BW: {estimate_pcie_bw_gbs(8.0, 4)}"
    assert estimate_pcie_bw_gbs(16.0, 16) == 25.8, f"unexpected Gen4 x16 BW: {estimate_pcie_bw_gbs(16.0, 16)}"
    assert estimate_pcie_bw_gbs(32.0, 16) == 51.7, f"unexpected Gen5 x16 BW: {estimate_pcie_bw_gbs(32.0, 16)}"
    assert estimate_pcie_bw_gbs(5.0, 8) == 3.3, f"unexpected Gen2 x8 BW: {estimate_pcie_bw_gbs(5.0, 8)}"
    assert estimate_pcie_bw_gbs(0.0, 4) == 0.0

    # 2. Mock sysfs + D3cold guard + parent root-port clamping + theoretical vs measured separation
    with tempfile.TemporaryDirectory(prefix="z9-kit-test-") as tmp:
        root = Path(tmp)
        parent_port = root / "pci" / "0000:00:01.0"
        ep_nv_susp = parent_port / "0000:01:00.0"
        (ep_nv_susp / "power").mkdir(parents=True)
        (parent_port / "max_link_speed").write_text("8.0 GT/s PCIe\n", encoding="utf-8")
        (parent_port / "max_link_width").write_text("4\n", encoding="utf-8")
        (ep_nv_susp / "class").write_text("0x030000\n", encoding="utf-8")
        (ep_nv_susp / "vendor").write_text("0x10de\n", encoding="utf-8")
        (ep_nv_susp / "device").write_text("0x25a0\n", encoding="utf-8")
        (ep_nv_susp / "power" / "runtime_status").write_text("suspended\n", encoding="utf-8")
        (ep_nv_susp / "max_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
        (ep_nv_susp / "max_link_width").write_text("16\n", encoding="utf-8")

        pci_links = root / "pci_flat"
        pci_links.mkdir()
        (pci_links / "0000:01:00.0").symlink_to(ep_nv_susp)

        cpu_s = root / "cpu"
        (cpu_s / "cpu0" / "topology").mkdir(parents=True)
        (cpu_s / "cpu0" / "topology" / "core_cpus_list").write_text("0\n", encoding="utf-8")
        node_s = root / "node"
        (node_s / "node0").mkdir(parents=True)
        (node_s / "node0" / "cpulist").write_text("0\n", encoding="utf-8")
        cpuinfo = root / "cpuinfo"
        cpuinfo.write_text("flags : avx2 neon\n", encoding="utf-8")
        meminfo = root / "meminfo"
        meminfo.write_text("MemTotal: 32768000 kB\nMemAvailable: 24576000 kB\n", encoding="utf-8")

        calls: list[list[str]] = []

        def fake_cmd(argv: list[str]) -> str | None:
            calls.append(argv)
            return None

        disc = discover_hardware(
            pci_root=pci_links,
            cpu_sysfs=cpu_s,
            node_sysfs=node_s,
            cpuinfo_path=cpuinfo,
            meminfo_path=meminfo,
            allow_wake=False,
            run_cmd=fake_cmd,
        )
        assert not any(c[0] == "nvidia-smi" for c in calls), "D3cold guard violated: nvidia-smi invoked"
        g0 = disc["gpus"][0]
        assert g0["pcie_max_speed_gts"] == 8.0 and g0["pcie_max_width"] == 4, "parent PCIe clamping failed"
        assert g0["pcie_bw"]["theoretical_unidirectional_gbs"] == 3.2
        assert g0["pcie_bw"]["measured_h2d_gbs"] is None
        assert g0["pcie_bw"]["measured_bw_status"] == "NOT_TESTED"
        assert disc["p2p_matrix"]["status"] == "NOT_TESTED"

        # 3. `nvidia-smi topo -m` parser (2 active GPUs)
        topo_sample = "\tGPU0\tGPU1\tCPU Affinity\nGPU0\t X \tNV4\t0-7\nGPU1\tNV4\t X \t0-7\n"
        links = parse_nvidia_topo_matrix(topo_sample, {"GPU0": "gpu0", "GPU1": "gpu1"})
        assert len(links) == 2 and links[0]["kind"] == "nvlink" and links[0]["p2p_direct_accessible"] == "unknown"
        assert links[0]["measured_bw_gbs"] is None and links[0]["measured_bw_status"] == "NOT_TESTED"

        # 4. `plan-matrix` schema + NOT_TESTED honesty + null unmeasured metrics
        mat = build_plan_matrix(disc, workload_kind="synthetic_test")
        se = mat["benchmark"]["serving_extension"]
        assert se["schema_version"] == SCHEMA_VERSION_SERVING
        assert se["workload_kind"] == "synthetic_test"
        assert se["status"] == "NOT_RUN"
        assert se["matched_z6_single_req_gate"]["decode_span_tok_s_delta_pct"] is None
        assert all(e["throughput_tok_s_total"] is None and e["status"] == "NOT_RUN" for e in se["concurrency_matrix"])
        z9m = mat["z9_external_matrix"]
        assert z9m["usable_gpu_count"] == 0
        assert all(c["status"] == "NOT_TESTED" and c["measured_metrics"] is None for c in z9m["cells"])
        multi = [c for c in z9m["cells"] if c["cell_id"] == "topology:multi_gpu_pp_layer_split"][0]
        assert multi["hardware_present"] is False and multi["status"] == "NOT_TESTED"

        # 5. `colab-manifest` rejects floating & shell-injection refs and produces pinned manifest + script
        for bad_ref in (
            "main", "HEAD", "origin/main", "master", "",
            'v1.0"; id #', "v1.0$(whoami)", "v1.0`id`", "v1.0;rm -rf /",
            "v1.0\necho pwn", "../evil", "v1.0 with space", "-flag",
        ):
            try:
                build_colab_manifest(bad_ref)
                raise AssertionError(f"unsafe/floating ref should have failed: {bad_ref!r}")
            except ValueError:
                pass
        man, scr = build_colab_manifest("v0.1.0-beta.5+cu128")
        assert man["release_ref"] == "v0.1.0-beta.5+cu128"
        assert man["ci_isolation_policy"] == "non_blocking_external_validation"
        assert man["absent_hardware_policy"] == "NOT_TESTED"
        assert set(man["architecture_families"]) == set(ARCH_FAMILIES)
        assert "v0.1.0-beta.5+cu128" in scr and "set -euo pipefail" in scr
        assert f'printf "%s\\n" {shlex.quote("release_ref=v0.1.0-beta.5+cu128")}' in scr

        # 6. PII scrubbing (paths, usernames, hostnames, UUIDs, tokens, raw PCI BDFs)
        dirty = {
            "hostname": "alice-laptop",
            "username": "alice",
            "uuid": "GPU-12345678-aaaa-bbbb-cccc-123456789abc",
            "note": "ran /home/alice/mamba and /Users/bob/x and C:\\Users\\carol\\y on 0000:01:00.0 with Bearer secret12345 and sk-abcdefghijklmno",
            "nested": ["GPU-deadbeef-0000-1111-2222-333344445555", "hf_abcdefghijklmno"],
        }
        clean_txt = json.dumps(scrub_pii(dirty))
        for forbidden in ("alice", "bob", "carol", "GPU-12345678", "GPU-deadbeef", "secret12345", "sk-abcdef", "hf_abcdef", "0000:01:00.0"):
            assert forbidden not in clean_txt, f"PII leak detected: {forbidden}"
        assert "pci-" in clean_txt

        # 7. Non-sysfs fallback (Windows/macOS without /sys/bus/pci/devices)
        def fake_win_cmd(argv: list[str]) -> str | None:
            if argv[0] == "nvidia-smi" and "--query-gpu=" in " ".join(argv):
                return "00000000:01:00.0, 24576, 24000, 576, 560.00, 4, 16\n"
            return None

        disc_win = discover_hardware(
            pci_root=root / "missing_pci", cpu_sysfs=cpu_s, node_sysfs=node_s,
            cpuinfo_path=cpuinfo, meminfo_path=meminfo, run_cmd=fake_win_cmd,
        )
        assert disc_win["usable_gpu_count"] == 1
        assert disc_win["gpus"][0]["pcie_bw"]["theoretical_unidirectional_gbs"] == 25.8
        assert disc_win["gpus"][0]["pcie_bw"]["measured_bw_status"] == "NOT_TESTED"
        assert "00000000:01:00.0" not in json.dumps(disc_win)

    print("SELF_TEST_OK checks=7 workload_kind=synthetic_test")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run deterministic offline self-test suite.")
    sub = parser.add_subparsers(dest="cmd")

    p_disc = sub.add_parser("discover", help="Discover CPU/NUMA/PCIe/GPU/P2P topology (PII-scrubbed).")
    p_disc.add_argument("--allow-wake", action="store_true", help="Allow waking suspended D3cold NVIDIA GPUs.")
    p_disc.add_argument("--out", type=Path, help="Optional JSON output path.")

    p_mat = sub.add_parser("plan-matrix", help="Emit nootxlm-compatible JSON matrix with NOT_TESTED honesty.")
    p_mat.add_argument("--discovery-json", type=Path, help="Reuse output from `discover`.")
    p_mat.add_argument("--workload-kind", default="hardware_only", choices=("physical_gpu", "synthetic_test", "hardware_only"))
    p_mat.add_argument("--model-sha256", default=None)
    p_mat.add_argument("--out", type=Path, help="Optional JSON output path.")

    p_col = sub.add_parser("colab-manifest", help="Emit reproducible external/Colab manifest + runner script.")
    p_col.add_argument("--release-ref", required=True, help="Pinned release tag, RC, or commit SHA (never main/HEAD).")
    p_col.add_argument("--model-sha256", default=None)
    p_col.add_argument("--out-dir", type=Path, help="Write manifest.json and run_z9_external.sh into directory.")

    args = parser.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if args.cmd == "discover":
        data = discover_hardware(allow_wake=args.allow_wake)
        txt = json.dumps(data, indent=2) + "\n"
        if args.out:
            args.out.write_text(txt, encoding="utf-8")
        else:
            sys.stdout.write(txt)
        return 0
    if args.cmd == "plan-matrix":
        if args.discovery_json:
            disc = json.loads(args.discovery_json.read_text(encoding="utf-8"))
        else:
            disc = discover_hardware(allow_wake=False)
        data = build_plan_matrix(disc, workload_kind=args.workload_kind, model_sha256=args.model_sha256)
        txt = json.dumps(data, indent=2) + "\n"
        if args.out:
            args.out.write_text(txt, encoding="utf-8")
        else:
            sys.stdout.write(txt)
        return 0
    if args.cmd == "colab-manifest":
        try:
            manifest, script = build_colab_manifest(args.release_ref, model_sha256=args.model_sha256)
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            sh_path = args.out_dir / "run_z9_external.sh"
            sh_path.write_text(script, encoding="utf-8")
            sh_path.chmod(0o755)
        else:
            sys.stdout.write(json.dumps({"manifest": manifest, "runner_script": script}, indent=2) + "\n")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
