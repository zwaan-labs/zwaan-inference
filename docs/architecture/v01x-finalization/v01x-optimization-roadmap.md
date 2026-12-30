# `v0.1.x` Internal Optimization Roadmap & `v0.2.x` Research Backlog (Part D)

- **Baseline:** `origin/main` @ `bbc7204` (unmodified GGML `1579b02`, `47 + 57` C99 ABI frozen).
- **Guiding principle:** Extract remaining internal performance potential from the existing Rust-first + GGML architecture before introducing external engine ideas (`v0.2.x`). Do not re-do already-landed Z10-B optimizations or re-open proven `NO-GO` experiments.

---

## 1. Already Landed on `origin/main` (`bbc7204`) — Do Not Duplicate

Verified via source scan on `origin/main`:

| Z10-B ID | Optimization | Verified File (`bbc7204`) |
| --- | --- | --- |
| `Z10B-01` | `fair_rr` rotating layer promotion window | `engine/src/zwaan_expert_cache_lfu.cpp:189` (`lfu_fair_layer_rr=true`) |
| `Z10B-02` | `O(B)` chained prefix hash | `engine/src/zwaan_paged_kv_share.cpp:349` (`use_chained_hash`) |
| `Z10B-03` | Pinned `4 MiB` H2D/D2H + pageable + MT DDR probe | `engine/include_internal/zwaan_adaptive_exec.h:387-391,682`, `hw_discovery/bandwidth.rs:219` |
| `Z10B-04` | Flat/non-SMT `poll=5` fix + `workers[0]` affinity | `engine/include_internal/zwaan_cpu_threadpool.h:118-128,275` |
| `Z10B-06` | Reused NVML map (no double poll) + cached `hwmon` fd | `telemetry/gpu.rs:430`, `engine/include_internal/zwaan_platform.h:819` |
| `Z10B-14` | Lazy LFU decay + O(1) freelist + bounded `<=16` victim scan | `engine/src/zwaan_expert_cache_lfu.cpp:101-108,248-265` |
| `Z10B-15` | Rate-limited `ggml_backend_dev_memory` (16 steps) + monolithic `paged_delta` | `zwaan_qwen2_eval.cpp:276`, `zwaan_qwen2_eval_helpers.cpp:156` |
| `Z10B-21` | Reusable `PpBuffers` + `gpu_tmp_buf` + sparse `hS_nz_idx` reset | `engine/src/zwaan_moe_split_prefill.cpp:421-485,759-771` |
| `Z10B-22` | Consumer-aware `ZWAAN_PLE_CONT=auto` opt-in gate | `engine/src/zwaan_qwen2_graph.cpp:478-502` (default OFF) |
| `Z10B-25` | `256×64 B` graph bucket slots + error-910 circuit breaker | `zwaan_qwen2_create.cpp:739`, `policy/kernel_dispatch.rs:175` |

---

## 2. Ranked Remaining Internal Optimization Candidates (`O1–O15`)

Ranked by **expected impact / implementation effort** with existing evidence, risk, hardware needs, and target release:

| Rank | ID | Candidate & Location | Expected Benefit | Complexity | Risk | HW Req | Existing Evidence | Target |
| :---: | --- | --- | --- | :---: | :---: | --- | --- | --- |
| **1** | **O1** | **Transfer-source-aware H2D BW + split telemetry** (Draft PR #131, `#29`, `#126`) | Stops spurious `82 -> 121` split flips (`1.44s -> 4.41s` TTFT jump on `Qwen4-35B`) `[MEASURED]` | `S` (done in Draft) | `LOW` | T4 / CUDA | Repro in `john6666-beta6-feedback-investigation.md`; PR #131 CPU tests pass | `v0.1.1-alpha.2` |
| **2** | **O2** | **Context-cached `zwaan_internal_policy_v1_t`** (Audit A3: `zwaan_qwen2_eval.cpp:486`, `config_policy.rs:245`) | Removes `864 B` FFI copy + ~25 `env::var` heap `String` lookups per monolithic decode / graph build for Python/C99 callers | `XS` | `LOW` | CPU | `[VERIFIED-SOURCE]`; exact µs/tok `[NOT TESTED]` (Exp 2) | `v0.1.2` |
| **3** | **O3** | **Eliminate triple scheduler init on MoE context create + reuse Rust DDR curve** (Audit A1/A2: `zwaan_qwen2_create_subsystems.cpp:146-180`, `zwaan_qwen2_create.cpp:619`) | Cuts `2` redundant `n_ubatch` graph builds + `sched_reserve` passes & duplicate DDR sweep at startup | `M` | `LOW` | CPU/GPU | `[VERIFIED-SOURCE]`; `hw_probe_ms = 15.46s` SM75 (`Exp 3`) | `v0.1.2` |
| **4** | **O4** | **Zero-copy Python `generate_tokens_stream` history buffer & skip `recent_tokens` when penalties neutral** (Audit A4e: `zwaan/native.py:702,769-781`) | Removes `O(T^2)` per-token ctypes array allocation & redundant FFI copies in Python SDK | `XS` | `LOW` | CPU | `[VERIFIED-SOURCE]` (`Exp 5`) | `v0.1.2` |
| **5** | **O5** | **Split-decode zero-alloc & `paged_delta` mask** (Audit A4a/b: `zwaan_qwen2_eval.cpp:229`, `zwaan_qwen2_eval_split.cpp:65,93,131,261`) | Drops `std::function` `PlanGuard`, `embd_row` double copy, per-token `slots`/`prev_toks` allocs, and full `n_kv` paged mask fill | `S` | `LOW` | CPU/GPU | `[VERIFIED-SOURCE]`; mirrors existing `eval_helpers.cpp:156` (`Exp 4`) | `v0.1.2` |
| **6** | **O6** | **Zero-copy `c_moe_in_` alias + true sparse `hS` H2D scatter** (Audit A4c/d: `zwaan_moe_split_exec.cpp:757`, `zwaan_moe_split_prefill.cpp:774`) | Removes `30–40×/tok` `memcpy(c_moe_in_, h_moe_in_)` and dense `[n_hits, n_tokens]` 90%-zero H2D upload | `S–M` | `MEDIUM` | CUDA+CPU | `[VERIFIED-SOURCE]` (`Z10B-21` partial) | `v0.1.2` |
| **7** | **O7** | **Skip redundant `ggml_gallocr_alloc_graph` on immutable split subgraphs** (`zwaan_moe_split_exec.cpp:635,727,760`, `zwaan_moe_split_hybrid.cpp:257,337,357`) | Eliminates `~90–120×/tok` allocator checks on pre-built static subgraphs | `S` | `MEDIUM` | CUDA+CPU | `[VERIFIED-SOURCE]` (`Exp 6`); requires `memcheck` | `v0.1.2` |
| **8** | **O8** | **Cache NVML `dlsym` pointers + keep D3cold safety** (`hw_discovery/providers.rs:386-435`) | Eliminates `8×` `dlsym` lookups per poll while keeping `nvmlInit_v2`/`nvmlShutdown` D3cold-safe | `XS` | `LOW` | NVIDIA | `[VERIFIED-SOURCE]` (`Z10B-06` follow-up) | `v0.1.x` |
| **9** | **O9** | **Smart ABI/SDK default `n_threads` (`0` = auto `physical_cores` where callers opt in) + `n_threads_batch` SDK arg** (`zwaan/native.py:444-446`, `#128`) | Avoids pinning >4-core machines to `4` threads on CPU-bound MoE/prefill in Python SDK (keep C ABI default `4` frozen or document `0=auto`) | `XS` | `LOW` | CPU | `[VERIFIED-SOURCE]`; John6666 `n_threads=4` vs `8` | `v0.1.x` |
| **10** | **O10** | **Close `Qwen3.5-0.8B` SM86 decode gap (`Z10B-53`) & tiny P2/P3 TTFT (`Z10B-54`)** | Recovers `15–17%` decode (`162–166` vs `193–196 tok/s`) & `8–14 ms` vs `3–4 ms` tiny TTFT vs `1579b02` | `M` | `LOW` | SM86 | `[MEASURED]` Z8 PR #113 (`KL=0.0`, `cos=1.0`) | `v0.1.x` |
| **11** | **O11** | **Remove `promo_mu_` / `elastic_op_mu_` lock contention in adaptive/meta mode + non-evicting `shadow_scratch` prefetch** (`Z10B-32`, `zwaan_expert_cache_lfu.cpp:183,197,220`) | Protects warm VRAM experts when `residency < 0.55`; trims adaptive lock ops on decode thread | `S` | `MEDIUM` | CUDA | `[MODELED]` / `[VERIFIED-SOURCE]` | `v0.1.x` |
| **12** | **O12** | **Bounded `ARGETRC` / `PLE` `O_DIRECT` extension to cold MoE shards (`Z10B-33`) + native NUMA hint** | Prevents OS page-cache/swap storms when `model_bytes > avail_ram`; multi-socket BW | `M` | `MEDIUM` | `>=48 GB` / 2-socket | `[MODELED]`; probe btrfs CoW alignment first | `v0.1.x` |
| **13** | **O13** | **Adaptive speculative `xfer_us` & `AUTO` fallback tuning** (`#44`, `save_recurrent_snapshot` `2120–2714 ms` MTP snapshot) | Cuts speculative draft snapshot overhead; enables reliable fallback inside `32`-tok horizon | `M` | `MEDIUM` | T4 / GPU | `[MEASURED]` Z10-F Phase 2 SM75 (`15/15 rc=0`) | `v0.1.x` |
| **14** | **O14** | **Win `>64` CPU `SetThreadGroupAffinity`, macOS QoS, extended ISA + PGO/LTO (`#33`, `Z10B-44`)** | Fixes >64-LP Windows blindness; test PGO/LTO (`>=3%` win gate!) | `M` | `MEDIUM` | Win `>64` / Mac | `[VERIFIED-SOURCE]`; `-flto=auto` mixed on Ice Lake | `v0.1.x` |
| **15** | **O15** | **`Z10B-43` upstream `ggml-cpu` barrier PR (`Lane C`) + `Z10B-49` `cudaEventQuery` deadline** | `-25.0%` barrier `p50` (`0.32 -> 0.24 µs`), avoids `100%` CPU spin on long prefill stalls | `S` | `LOW` | CPU / CUDA | `[MEASURED]` barrier proto (`Z10-A 09 §2`) | `Lane C` (Upstream) |

*(Note: `Z10B-27` HTTP `isolation_domain` prefix-cache wiring stays tracked under open `#30`/`#45` pending API/security approval — zero-ABI internal win once approved.)*

---

## 3. Preserved `NO-GO` Registry (Do Not Re-Propose Without New Hardware Class)

Summary from `docs/research/z10a/11-ranked-optimization-backlog.md §4`:

- **Naive reactive dynamic LRU expert cache** (`-73.9 s` modeled loss on `gemma26` Gen3 x4).
- **QST split-tier co-execution** (excluded from production in `v0.1.1-alpha.1`).
- **Default-ON `ZWAAN_CPU_REPACK=1`** on `31 GiB` host (`11.96 GiB` anon dup, `swap_d=2.5 GiB`) and `Q2_K` repack (`SIGSEGV`).
- **Default-ON `Q4_0` KV cache** (`PPL 774.173` on `qwen2.5-q4_k_m` SM86 `FA=1`; remains opt-in `#37`/`#68`).
- **Unconditional `ZWAAN_PLE_CONT=1`** (`+0.431 ms` on `full_ngl99`); use `=auto` opt-in.
- **Standard MTP on 128-expert DDR4 MoE** (`-9.6%` to `-18.9%` birthday-paradox BW blowup).
- **`ARGUS_CUDA_GRAPH_EXT=1`**, **`GGML_CUDA_DISABLE_GRAPHS=1`**, **`GRAPH_OPT=1` on `<64` SM**, **`t=8 poll=5`**, **implicit lossy LM-head requant**, **unamortized PCIe Gen3 x4 full-expert streaming for `500+` prefill**, and **naive `cudaMemsetAsync` MMQ padding fix**.

---

## 4. `v0.2.x` Future Research & External Engine Evaluation Backlog

Consolidated from closed research/deferred GitHub issues (keep closed until actively scheduled):

| Source Issue | Topic | Preserved Artifacts on `origin/main` | Re-Open Trigger |
| :---: | --- | --- | --- |
| **`#31`** | Persistent KV & hybrid-state serialization with versioned compatibility manifest (`[ABI-APPROVAL-NEEDED #3]`) | Design notes in `#31` + `zwaan_state_compat.h` | After `v0.1.2` stable ABI & `#26/#27` semantics freeze |
| **`#35`** | Upstream `ggml-cuda` `fattn-mma-f16` `VKQ_C` FP16 accumulator ignores `GGML_PREC_F32` (`1.330e-03` drift) | `docs/research/ggml-fattn-fp16acc/` | Upstream GGML PR cycle or L4/A100 profiling |
| **`#36`** | Upstream `ggml-cuda` MMQ `src1_q8_1_padding` uninitialized reads (`18,540` / `38,800` `initcheck`) | `docs/research/ggml-mmq-initcheck/` | Upstream GGML PR cycle (`<=0.5%` in-kernel tail zero) |
| **`#50`** | Layer 3 digest-pinned `manylinux_2_28+cuda-12.8` GHCR builder image | `docker/Dockerfile.manylinux-cuda128` | Maintainer approval for GHCR publish & `@sha256` pin |
| **`#44` (sub-scope)** | Distributed / multi-node serving (`RFC-Z9-DEP-01`), structured outputs (grammar/JSON schema) | `zwaan_core::distributed`, `zwaan_mgpu_*` | Post-`v0.1.x` external engine evaluation phase |
| **`v0.2.x` eval** | External engine comparative architecture evaluation (FerrousLLM `#72` Linux/Win delta, `ik_llama.cpp`, FlashInfer/SGLang kernels) | `docs/research/z5-competitive-architecture-study.md` | After `v0.1.x` internal ceiling (`O1–O15`) measured |
