# Z9.1 & Z9.2 Topology Model, Placement Planner & Cost Model

- **Baseline commit:** `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`sprint/z9-architecture-rfcs`)
- **Target Rust modules:** `rust/crates/zwaan-core/src/distributed/{topology,cost_model,placement,simulator}.rs`
- **Hardware validation status:** Local host has a single discrete `RTX 3050 Ti Laptop 4 GB` GPU (`i5-11300H`, `32 GB` DDR4, `CUDA 13.5.79`). All multi-GPU topologies and speedups are **`analytical_estimate_not_measured`** / **`synthetic_test`**; physical multi-GPU and P2P/NVLink measurements are **`NOT_TESTED`**.

---

## 1. Modular Topology & Capability Model (`distributed/topology.rs`)

Extends (never duplicates) existing `hw_discovery::{CpuTopology, GpuProfile, SystemHealth}` (`hw_discovery/mod.rs:105-155`, `hw_discovery/gpu.rs:110-147`) into an explicit multi-device graph without pooling VRAM or inferring capabilities from device marketing names.

### 1.1 Supported Device & Memory Classes

| Topology Class | Memory Ownership Rule | Interconnect Handling | Local Reserve Rule |
|---|---|---|---|
| **Discrete Multi-GPU** (homogeneous or heterogeneous VRAM/arch) | Strictly separate per-device `total_vram_bytes` / `free_vram_bytes`. **Never sum VRAM into a fake pooled buffer.** | Pairwise link matrix (`DeviceLink`) between every `(src, dst)` device pair. | Independent `vram_reserve_bytes` + `ctx_init_reserve_bytes` per GPU. |
| **iGPU + dGPU Hybrid** (e.g., Optimus / Intel+NVIDIA, AMD APU+dGPU) | dGPU stays `Discrete` with its own VRAM pool; iGPU stays `UnifiedUma` sharing host RAM (`safety_floor.rs:590-612`). | Host-RAM bounce path unless probed P2P exists (almost never on laptop muxless designs). | dGPU enforces `vram_reserve_bytes`; iGPU shares `host_available_floor_bytes`. |
| **UMA / Unified Memory** (Apple Silicon, Ryzen APU, Grace-Hopper coherent) | Shares host RAM pool; **never** double-count `free_ram + free_vram` (`safety_floor.rs:65-66,414-416`). | Zero PCIe H2D penalty when same unified pool; skip redundant pinned host mirrors (`zwaan_backend.h:554-559`). | Governed by `host_available_floor_bytes = clamp(6% eff_ram, 256 MiB, 2048 MiB)`. |
| **Asymmetric Devices** (e.g., 24 GB + 8 GB, Gen4 x16 + Gen3 x4, CUDA + CPU) | Each device carries its own compute estimate, memory BW, usable VRAM, backend kind, and supported op flags. | Directed edge bandwidths `bw_ab != bw_ba` allowed for asymmetric lanes/bridges. | Reserve scaled per device (desktop/display-attached GPU may carry larger reserve). |
| **Multi-Backend Alias Views** (same card via CUDA + Vulkan) | Deduplicated by canonical lowercase PCI BDF (`dddd:bb:dd.f`, `providers.rs:88-111`, `zwaan_backend.h:61-86`). Unknown-PCI entries carry `identity_confidence: Unverified` so VRAM is never silently double-counted. | N/A (merged into one `PhysicalDeviceNode` listing `supported_backends[]`). | One reserve per physical card. |

### 1.2 Core Data Structures (Design Contract)

```text
ClusterTopology (local host or multi-node)
├── nodes: Vec<HostNode>            // local node_id=0; remote nodes optional (Z9.4)
│   ├── cpu: CpuTopology            // physical/logical, P/E, ISA, caches, numa_nodes
│   ├── numa_domains: Vec<NumaDomain> // cpu_ids[], ram_total/avail_bytes, ddr_bw (measured|theoretical|unknown)
│   ├── devices: Vec<DeviceCapability>
│   │   ├── device_key              // canonical pci_bus_id or "cpu:numa<N>" (never index-only)
│   │   ├── backend_kinds[]         // cuda | rocm | vulkan | metal | sycl | cpu
│   │   ├── memory_kind             // Discrete | UnifiedUma | HostRam
│   │   ├── total_bytes, free_bytes, local_reserve_bytes, ctx_init_reserve_bytes
│   │   ├── vram_measurement_phase  // pre_cuda_init | post_cuda_init
│   │   ├── numa_node: Option<u32>
│   │   ├── pcie_max_speed_gts, pcie_max_width (clamped to parent root port, gpu.rs:195-218)
│   │   ├── pcie_cur_speed_gts, pcie_cur_width
│   │   ├── memory_bw: BandwidthMetric
│   │   ├── compute_tflops_fp16 / moe_gflops: Option<MeasuredOrEstimated>
│   │   ├── supports_async, supports_events, supports_pinned_host, supports_flash_attn
│   │   └── runtime_status          // active | suspended (D3cold) | unavailable
│   └── links: Vec<DeviceLink>      // directed edges (src_key -> dst_key)
│       ├── kind                    // NvLink | Xgmi | PcieP2p | PcieRootComplex | HostStaged | SameDevice | Network
│       ├── p2p_direct_accessible: P2pState // Verified | Unsupported | Unknown (NOT_TESTED)
│       ├── unidirectional_bw: BandwidthMetric
│       ├── latency_us: Option<MeasuredOrEstimated>
│       └── hop_count: Option<u8>   // e.g., same PCIe switch vs cross-CPU-socket
└── topology_fingerprint: String    // hashes ALL usable devices + links (fixes mod.rs:693 single-GPU gap)
```

### 1.3 Bandwidth Provenance: Measured vs Theoretical
Every bandwidth metric uses an explicit discriminated basis — missing probes remain `None` (`NOT_TESTED`), never fabricated or coerced to `0`:
- `measured_runtime`: empirical microbenchmark (e.g., pinned H2D/D2H, P2P copy, DDR sweep matching `hw_discovery/bandwidth.rs`). Includes `rel_iqr` uncertainty and timestamp.
- `theoretical_link`: analytical formula from link properties (reusing `estimate_pcie_bw_gbs()`, `gpu.rs:162-169`: `speed_gts * width * encoding_eff / 8 * 0.82` with `0.80` for Gen1/2 and `128/130` for Gen3+).
- `fallback_conservative`: coarse fallback constants used only when sysfs/CLI telemetry is absent (matching `planner/adaptive.rs` fallback conventions), always flagged in `explainability`.
- `unknown`: metric unavailable (`None`); planner either marks dependent strategies `Infeasible` or applies conservative host-staged fallback.

### 1.4 P2P, NVLink & xGMI Probing Policy (Zero Device-Name Heuristics)
- **Never** infer NVLink, xGMI, PCIe gen, VRAM bandwidth, or P2P support from GPU model strings (e.g., no `"if name.contains('A100')"` or `"if name.contains('RTX')"`).
- **Probe order (D3cold-safe — skip `runtime_status == "suspended"`):**
  1. Sysfs PCIe topology: walk canonical parent bridge paths to distinguish shared PCIe switch vs root complex vs cross-NUMA socket; read endpoint + parent `max_link_speed` / `max_link_width` (`gpu.rs:195-218`).
  2. Vendor topology tools (optional, short timeout, fail-soft): `nvidia-smi topo -m` (NVLink/NVSwitch/PIX/PXB/PHB/NODE/SYS matrix), `rocm-smi --showtoponuma` / `--showtopohops` (xGMI/PCIe).
  3. Runtime backend API probe (only when backend context is explicitly initialized): CUDA `cudaDeviceCanAccessPeer` / HIP `hipDeviceCanAccessPeer`, followed by an optional small ping-pong copy to measure effective `P2pState::Verified` vs `HostStaged` fallback.
  4. If probe fails or returns unavailable (including on 1-GPU hosts or virtualized environments), classify link as `P2pState::Unknown` -> planner conservatively assumes **`HostStaged`** bandwidth and latency (never assumes free NVLink).
- **NUMA locality:** Read `/sys/bus/pci/devices/<bdf>/numa_node` (treating `-1` as unknown/flat UMA), bind host-staged bounce buffers and CPU expert worker threads to the GPU's local NUMA node when `numa_nodes > 1`.

---

## 2. Placement Planner & Cost Model (`distributed/cost_model.rs`, `placement.rs`)

### 2.1 Fast-Path Short-Circuit & Explicit User Precedence
1. **Single-GPU / CPU fast path (zero overhead):** If `usable_active_devices.len() <= 1` (or the caller requests a single device and no peer offload is requested), `distributed::placement` delegates **directly** to existing `plan_native_placement_with_caps()` (`planner/native_plan.rs:276`). Zero multi-GPU candidate search, zero collective cost terms, zero behavior regression.
2. **Explicit user configuration ALWAYS wins (fail-closed):** Never silently mutate explicit user `num_ctx`, `n_gpu_layers`, `n_cpu_moe`, `kv_cache_type`, `kv_offload`, `pci_bus_id`, explicit device list, explicit split ratios, `vram_reserve_mib`, or `ram_reserve_mib`. If an explicit request exceeds per-device VRAM, host RAM, or runtime capability (`NativeRuntimeCaps`), return a typed `MemoryBudget` / `Unsupported` error with the exact rejecting device and constraint — never silently drop a GPU, shrink context, or downgrade KV dtype.
3. **Post-init reconciliation:** Extend `VramHeadroomReconciliation` (`planner/native_contract.rs:64-80`) from one scalar delta to a `Vec<DeviceHeadroomReconciliation>` keyed by `device_key`, because each discrete GPU initializes its own runtime/CUDA context reserve independently.

### 2.2 Splitting Strategies Evaluated

| Strategy | Applicability | How Work & State Partition | Key Constraint / Bottleneck |
|---|---|---|---|
| **SingleDevice** | Always checked first when model + KV + reserve fit 1 GPU (or CPU) | All weights & KV on one device | Fast-path winner whenever single GPU fits; eliminates inter-device sync. |
| **LayerSplit / PipelineSplit (PP)** | Dense, MoE, Hybrid across >=2 GPUs (homogeneous or asymmetric) | Contiguous layer ranges `L_0, L_1, ..., L_{D-1}` proportional to each device's usable VRAM and compute weight; activations sent across stage boundaries once per boundary | Minimal sync volume (hidden state `[n_tokens, n_embd]` per boundary); decode is serial across stages unless microbatch-pipelined (`batch >= D`). |
| **TensorSplit (TP)** | Dense / attention / FFN projections across fast P2P/NVLink/xGMI GPUs | Column/row-sharded matmuls within layers; all-reduce after attn and FFN | High sync frequency (`2 * n_layers` collectives per token). Cost model auto-rejects TP over slow PCIe/host-staged links unless memory/latency strictly dominates PP. |
| **ExpertSplit (EP)** | MoE routed experts (`*_exps`) across >=2 GPUs (+ optional CPU overflow) | Replicate cheap shared attn/router layers (or place on primary GPU); shard routed experts across peer GPUs (or GPU + CPU host RAM) | Communication scales with `top_k` active experts routed to remote peers; avoids replicating dense expert tensors. Requires uniform/compatible router dispatch. |
| **HybridCpuGpu** | Model exceeds sum of usable GPU VRAMs | Attention/hot layers/hot experts on GPUs; cold layers/experts on host mmap (NUMA-local) or storage-backed PLE | Bounded by host DDR BW (`ddr_peak_gbs * moe_ddr_efficiency`) and PCIe activation/expert DMA. |

### 2.3 Asymmetric Partitioning & Device-Aware KV Placement
- **Usable VRAM per device:**
  `U_d = max(0, free_bytes_d - local_reserve_d - ctx_init_reserve_d - scratch_d - kv_growth_d)`
- **Asymmetric layer assignment (PP / LayerSplit):** Assign contiguous layers `[l_start, l_end)` monotonically to maximize balance against both `U_d` and effective layer throughput score `score_d = alpha * bw_norm_d + (1 - alpha) * compute_norm_d`, subject to hard memory feasibility:
  `weights_bytes(L_d) + kv_bytes(L_d, n_ctx, n_seq_max) + recurrent_bytes(L_d, n_seq_max) + workspace_bytes(L_d) <= U_d`
  (Notice: **align head-vs-tail accounting** with `zwaan_weight_loader.cpp:280` so Rust planner and C++ loader agree byte-for-byte on asymmetric layers — fixing the audit discrepancy at `adaptive_cost.rs:417-422`.)
- **Device-aware KV placement:**
  - Each attention layer's KV cache lives on the **same device** owning that layer's weights (zero cross-device KV read per token).
  - Under TP, KV heads are sharded by `n_head_kv / D` (requiring `n_head_kv % D == 0`, else KV head replication or fallback to PP).
  - Under heterogeneous GPU+Host spillover (`PagedKvCache`), GPU slabs stay local to their layer's device `d`; overflow host slabs are allocated NUMA-locally to `device.numa_node`.
  - Hybrid recurrent/SSM/PLE-conv state for layer `l` stays co-located with layer `l`'s owner; cross-device migration preserves the **atomic joint KV+recurrent ownership invariant** (`z7-architecture-contracts.md §5.2`).
- **Saturated cgroup / unknown RAM:** Preserve `safety_floor.rs:690-724` rule: `avail == 0` with active cgroup limit = `CRITICAL` breach; missing telemetry = `UNAVAILABLE`, refusing unverified fit.

### 2.4 Analytical Cost Equations (`distributed/cost_model.rs`)

All outputs carry `performance_basis = "analytical_estimate_not_measured"`. Separate **prefill** (chunk size `B_p`) from **decode** (`B_d = active_batch_seqs`) because compute-bound prefill and bandwidth-bound decode invert optimal placement:

1. **Per-layer compute time on device `d` (phase `p ∈ {prefill, decode}`):**
   - Decode (memory-BW bound for small `B_d`):
     `T_comp_dec(l, d) = (W_active(l, d) + KV_read(l, d, L_kv, B_d)) / BW_mem(d)`
   - Prefill (roofline `max` of compute and BW for chunk `B_p`):
     `T_comp_pp(l, d) = max(FLOPs(l, d, B_p) / FLOPS_eff(d), (W_active(l, d) + KV_write(l, d, B_p)) / BW_mem(d))`
   - CPU-resident layer/expert penalty uses `BW_ddr(numa_node) * moe_ddr_efficiency` (default from `adaptive_cost.rs:37-45`) plus storage page-miss penalty `est_storage_penalty_ms()` (`adaptive_cost.rs:47-60`).

2. **Inter-device transfer time on directed link `(a -> b)`:**
   - Direct P2P (NVLink / xGMI / verified PCIe P2P):
     `T_xfer(bytes, a -> b) = lat_p2p(a, b) + bytes / BW_eff(a -> b)`
   - Host-staged fallback (unverified P2P / cross-root-complex / iGPU+dGPU):
     `T_xfer_staged(bytes, a -> b) = 2 * lat_pcie + bytes / BW_d2h(a) + bytes / BW_h2d(b) + T_host_copy`
     (reflects double-hop DMA through pinned host bounce buffers; doubles pressure on host DDR/PCIe).

3. **Synchronization & collective overhead:**
   - PP boundary: `T_sync_pp = sum_{b=0}^{D-2} (lat_launch_b + T_xfer(B * n_embd * sizeof(act), d_b -> d_{b+1}))`
   - TP all-reduce (ring / tree estimate, `2 * n_layers` collectives):
     `T_sync_tp(bytes_act) = 2 * n_layers * (alpha_coll(D) + 2 * ((D - 1) / D) * bytes_act / BW_min_ring)`
     (`bytes_act` grows linearly with `B_p` in prefill and `B_d` in decode).
   - EP dispatch/combine: `2 * n_moe_layers * sum_{remote pairs} T_xfer(tokens_to_peer * n_embd * sizeof(act), src -> dst)`.

4. **Overlap credit (never double-count overlapping DMA and compute):**
   Matching `adaptive_cost.rs:108-112`, subtract bounded overlap only when async streams + events are verified on both endpoints:
   `overlap_credit <= eta_overlap * min(T_compute_overlappable, T_xfer_prefetchable)` (with `eta_overlap = 0.0` when `supports_async == false || supports_events == false || p2p_direct == Unknown` unless double-buffered host staging is active).

5. **Residency & KV-growth feasibility term (hard gate + headroom score):**
   - `Mem_req(d, B_max, L_ctx) = W_res(d) + KV(d, L_ctx, B_max) + Recurrent(d, B_max) + Workspace(d, B_p, B_max) + Staging(d) + LocalReserve(d) + CtxInitReserve(d)`
   - **KV-growth check:** Reserve capacity for `n_seq_max * target_ctx` (or dynamic `kv_growth_reserve_bytes`) so batch concurrency `c > 1` cannot trigger mid-decode OOM.
   - **Infeasible** if `Mem_req(d) > free_bytes(d)` on **any** participating device `d`, or host RAM admission (`planner/mod.rs:516-555`) rejects host-side weights/KV/pinned staging.

6. **Batch concurrency & pipeline bubble factor:**
   - PP decode/prefill pipeline bubble across `M` microbatches and `D` stages:
     `T_pp_total = (M + D - 1) / M * max_d(sum_{l in L_d} T_comp(l, d)) + T_sync_pp`
     (At `B_d = 1` / `M = 1`, `PP` provides **zero** stage parallelism — decode latency sums across stages; cost model captures this honestly so single-GPU dominates whenever a model fits one card.)
   - Multi-objective ranking reuses `cmp_candidates_multi_objective()` (`planner/candidates.rs`) extended with `min_device_headroom_bytes`, `total_inter_gpu_bytes_per_tok`, and `decode_tok_s` / `prefill_tok_s` / `slo_goodput` objective weights.

### 2.5 Deterministic Topology Simulator (`distributed/simulator.rs`)
- Pure, offline, deterministic simulator accepting synthetic `ClusterTopology` fixtures (e.g., `2×4GB PCIe3 x4 host-staged`, `2×24GB PCIe4 x16 P2P`, `4×80GB NVLink`, `1×16GB dGPU + 1×iGPU UMA`, `24GB + 8GB asymmetric`, `1×4GB single-GPU fast-path`).
- Outputs structured candidate rankings, rejection reasons, bottleneck tags (`InterGpuLinkBound`, `CollectiveSyncBound`, `StageImbalanceBound`, `HostStagedBounceBound`, `VramInfeasible`), and explicit `"workload_kind": "synthetic_test"`, `"performance_basis": "analytical_estimate_not_measured"`.
- Zero network calls, zero GPU hardware required, zero claims of measured physical throughput.
