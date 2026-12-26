# Z9 External Hardware & Multi-GPU Validation Kit

- **Script:** [`tools/validation/z9_external_hw_kit.py`](../../tools/validation/z9_external_hw_kit.py)
- **Runtime requirements:** Python `>= 3.10`, **stdlib only** (zero third-party dependencies, zero external network calls, zero PII emitted).
- **Policy alignment:** [`docs/roadmap/release-strategy-v3.md §5`](../roadmap/release-strategy-v3.md#5-permanent-external-hardware--architecture-validation-gate-pre-release--stable) and [`docs/benchmarks/nootxlm-matched-comparison-protocol.md`](../benchmarks/nootxlm-matched-comparison-protocol.md).

---

## 1. Subcommands

### 1.1 `discover`
Probes local hardware dynamically with **no hardcoded device names** and **strict D3cold protection** (suspended NVIDIA GPUs are never woken unless `--allow-wake` is passed):
- **CPU / NUMA / ISA:** Reads `/sys/devices/system/cpu`, `/sys/devices/system/node`, and `/proc/cpuinfo` (physical/logical core count, NUMA nodes, ISA flags `avx2`, `avx512f`, `avx512_vnni`, `avx512_bf16`, `amx_tile`, `neon`, `asimddp`, `i8mm`, `sve`).
- **PCIe links & GPUs:** Walks `/sys/bus/pci/devices` (class `0x0300`/`0x0302`/`0x0380`), clamping endpoint `max_link_speed`/`max_link_width` to the parent root port (mirroring `rust/crates/zwaan-core/src/hw_discovery/gpu.rs:195-218`). Enriches via short-timeout (`<= 3s`) `nvidia-smi`, `rocm-smi`, and `vulkaninfo` only when present.
- **P2P matrix:** Runs `nvidia-smi topo -m` (or `rocm-smi --showtoponuma --showtopohops`) only when `>= 2` active GPUs exist; keeps `p2p_direct_accessible: "unknown"` until an actual runtime peer-copy benchmark verifies it.
- **Theoretical vs measured BW separation:**
  - `theoretical_unidirectional_gbs`: computed via `speed_gts * width * encoding_eff / 8 * 0.82` (`encoding_eff = 0.80` Gen1/2, `128/130` Gen3+; matching `gpu.rs:162-169`).
  - `measured_h2d_gbs` / `measured_d2h_gbs`: always `null` with `measured_bw_status: "NOT_TESTED"` during static discovery.

```bash
python3 tools/validation/z9_external_hw_kit.py discover --out discovery.json
```

### 1.2 `plan-matrix`
Emits a `zwaan.nootxlm.serving.v1`-compatible JSON (`benchmark.serving_extension`, using `status: "NOT_RUN"` and `null` unmeasured metrics to match `serving_ext.rs`) paired with `z9_external_matrix` listing explicit `"status": "NOT_TESTED"` cells across:
- **Topologies:** `single_gpu_fast_path`, `multi_gpu_pp_layer_split`, `multi_gpu_tp_tensor_split`, `multi_gpu_ep_expert_split`, `multi_gpu_p2p_probe`, `hybrid_igpu_dgpu`, `uma_unified`, `multi_node_distributed`.
- **Backends:** `cuda`, `rocm`, `vulkan`, `metal`, `cpu`.
- **Architecture families:** `dense`, `moe`, `hybrid`, `recurrent`, `ple`.

```bash
python3 tools/validation/z9_external_hw_kit.py plan-matrix \
  --discovery-json discovery.json \
  --workload-kind hardware_only \
  --out plan_matrix.json
```

### 1.3 `colab-manifest`
Generates a reproducible manifest JSON and standalone shell runner script (`run_z9_external.sh`) pinned to an **immutable release tag, RC, or commit SHA** (rejects floating refs `main`, `master`, `HEAD`, `origin/main`, `origin/master`, `latest`, `nightly` per `release-strategy-v3.md §5.1`). Strictly marks `ci_isolation_policy: "non_blocking_external_validation"`.

```bash
python3 tools/validation/z9_external_hw_kit.py colab-manifest \
  --release-ref v0.1.0-beta.5 \
  --out-dir ./z9-colab-bundle
```

### 1.4 `--self-test`
Deterministic offline verification (zero network, zero real GPUs required, temp dir only) covering PCIe clamping/BW math, D3cold guard, `nvidia-smi topo -m` parsing, `zwaan.nootxlm.serving.v1` schema + `NOT_TESTED` honesty, floating-ref rejection, and PII scrubbing.

```bash
python3 -m py_compile tools/validation/z9_external_hw_kit.py
python3 tools/validation/z9_external_hw_kit.py --self-test
```

---

## 2. Privacy & Honesty Guarantees
- **PII scrubbing (`scrub_pii`):** Redacts `/home/<user>`, `/Users/<user>`, `C:\Users\<user>`, `GPU-*`/`MIG-*` UUIDs, `Bearer ...` / `sk-*` / `hf_*` tokens, sensitive keys (`hostname`, `username`, `serial`, `uuid`, `api_token`), and hashes raw PCI BDF strings deterministically to `pci-<8hex>`.
- **No fabricated multi-GPU data:** Unexecuted or absent hardware cells emit `null` metrics with explicit `NOT_TESTED` (`NOT_RUN` inside strict `serving_extension` serde enum) and never substitute `synthetic_test` runs for `physical_gpu` claims.
- **Local reference host status:** Verified offline via `--self-test` only (`synthetic_test`). Physical multi-GPU, NVLink/xGMI, ROCm, Metal, Vulkan, and `8–80 GB` serving runs remain **`NOT_TESTED`**.
