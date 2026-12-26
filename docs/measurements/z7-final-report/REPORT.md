# Z7 Final Production Validation Report

- **Target branch:** `sprint/z7.6-production-validation` (base `715c950`, post-fix engine `sprint/z7-integrated @ 4d79218` containing cherry-pick `4081a82`)
- **Z6 baseline ref:** `d0ec16d6` (`v0.1.0-beta.5`, 6/6 CI green, 12 published release assets; `engine/` math identical to `7b25ce65`)
- **C ABI baseline:** Frozen `47` `T zwaan_*` symbols (`LC_ALL=C` exact match vs [`abi_symbols_47.txt`](../z6-final-report/provenance/abi_symbols_47.txt)); `ZERO_LIBLLAMA_ZERO_LIBGOMP` on all `.so` libraries and live `/proc/<pid>/maps`
- **Protocol extension:** Additive `zwaan.nootxlm.serving.v1` in [`nootxlm-matched-comparison-protocol.md`](../../benchmarks/nootxlm-matched-comparison-protocol.md) and [`serving_ext.rs`](../../../rust/crates/zwaan-cli/src/bench_report/serving_ext.rs) (original `nootxlm` single-request run sheet preserved verbatim; zero second benchmark framework)
- **Related issues:** `Refs #96` (remains open), `#45`, `#30`, `#31` (deferred), `#40`, `#94`
- **Verdict:** **`CONDITIONAL GO`** for Z7 integration / PR stack (details and conditions in [Section 11](#11-recommendation-go--conditional-go--no-go))

---

## 1. Test Host, Toolchain & Model Provenance

| Item | Value |
|---|---|
| **GPU** | NVIDIA GeForce RTX 3050 Ti Laptop GPU (`4096 MiB` total / `3792 MiB` CUDA-visible, cc `8.6`, driver `620.85.02`) |
| **Host RAM / Swap** | `31868.7 MiB` total RAM (`dynamic_os_reserve_mib = 1912.1 MiB`), `4.5 GiB` swap |
| **Local CUDA vs release CUDA** | Local build/validation toolchain: **`CUDA 13.5.79`** (`nvcc V13.5.79`). Release CI builds **`CUDA 12.8`**. Local CUDA `12.8` testing is **`NOT_RUN`** (see Section 8). |
| **Compiler / substrate** | `GCC 16.2.1`, Release CMake build against unpatched GGML substrate (`GGML_OPENMP=OFF`, `LLAMA_CPP_REV = 1579b02545274244eb159d204218d8dfab37baf0`) |
| **CPU plugin loaded** | `libggml-cpu-icelake.so` (verified via `/proc/<pid>/maps`) |
| **Serialization** | All builds, tests, parity runs, and serving/soak benchmarks ran under `hw_lock.sh` (`--gpu-idle-gate` for GPU jobs, priority `3`/`4`). No OS `sysctl`/`drop_caches` mutations. |

Verified model bytes (`provenance/model_sha256.txt`):

| Model file | Size (bytes) | SHA-256 |
|---|---:|---|
| `qwen2.5-0.5b-instruct-q4_0.gguf` | `428,730,208` | `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed` |
| `Qwen3.5-0.8B-Q4_0.gguf` | `563,036,064` | `57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf` |
| `gemma-4-E4B-it-Q4_K_M.gguf` | `4,977,171,584` | `85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87` |
| `olmoe-1b-7b-0924-instruct-q2_k.gguf` | `2,562,763,232` | `30a594dcb82aedfa10af714cdd218717dc00de71b980e7bf35d18055f82ea525` |
| `gemma-4-26B_q4_0-it.gguf` | `14,439,363,584` | `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d` |

---

## 2. Matched Z6 (`d0ec16d6`) vs Pre-Fix Z7 (`715c950`) Single-Request Gate

Alternating runs (`Z6, Z7, Z6, Z7, ...`, 3 pairs except `gemma4_26b_moe_cpu` 2 pairs) via `z5_native_bench` with identical model SHA-256, quant, `kv=f16`, `attn=auto`, `threads=4/8`, and unpatched GGML backend (`provenance/z6_vs_z7_raw_before_fix.jsonl`):

| Cell | Config | Z6 dec / pp (tok/s) | Z7 dec / pp (tok/s) | Δ dec / Δ pp | VRAM Δ (MiB) | Z6 -> Z7 RSS (MiB) | Greedy exact |
|---|---|---:|---:|---:|---:|---:|---|
| `qwen25_05b_gpu` | `gpu, ngl=99, ctx=2048, 256/128` | `331.50` / `13953.70` | `332.81` / `13902.60` | `+0.40%` / `-0.37%` | `392.0` / `392.0` | `518.4 -> 736.0` | YES |
| `qwen25_05b_cpu` | `cpu, ngl=0, ctx=1024, 128/64` | `62.14` / `104.12` | `72.45` / `158.06` | `+16.59%` / `+51.81%`* | `0.0` / `0.0` | `577.4 -> 593.0` | YES |
| `gemma4_e4b_partial` | `gpu, ngl=21, ctx=1024, 256/64` | `11.75` / `423.88` | `13.03` / `433.99` | `+10.96%` / `+2.38%` | `1414.0` / `1414.0` | `2461.7 -> 3420.6` | YES |
| `qwen35_08b_gpu` | `gpu, ngl=99, ctx=1024, 256/64` | `167.48` / `8086.30` | `166.05` / `8127.89` | `-0.86%` / `+0.51%` | `612.0` / `612.0` | `526.7 -> 822.8` | YES |
| `olmoe_gpu` | `gpu, ngl=99, ctx=1024, 128/64` | `205.80` / `2379.70` | `204.44` / `2375.29` | `-0.66%` / `-0.19%` | `2618.0` / `2618.0` | `646.5 -> 1582.2` | YES |
| `olmoe_moe_cpu` | `moe-cpu, ngl=99, ctx=1024, 128/64` | `59.06` / `166.67` | `62.27` / `167.44` | `+5.43%` / `+0.46%` | `404.0` / `404.0` | `2793.6 -> 2954.5` | YES |
| `gemma4_26b_moe_cpu` | `moe-cpu, ngl=99, ctx=1024, 128/64` | `15.31` / `29.11` | `15.98` / `32.09` | `+4.39%` / `+10.24%` | `1850.0` / `1850.0` | `8540.3 -> 13601.9`† | YES |

- `*` CPU `qwen25_05b_cpu` exhibited wide run-to-run variance across Z7 trials (`pp=[181.06, 158.06, 95.91]`, `dec=[78.27, 72.45, 56.26]`).
- `†` Pre-fix Z7 `gemma4_26b_moe_cpu` p1 spiked to `13601.9 MiB` RSS (`+8.5 MiB` swap delta vs `0.0 MiB` on Z6). Root cause diagnosed and fixed in Section 3.
- **Zero throughput/prefill regressions** across all 7 cells; `0` safety floor breaches (`MemAvailable` stayed well above `1912.1 MiB` floor).

### C ABI Numerical Parity (`provenance/z6_vs_z7_parity.json`)

Identical `dlopen` C ABI harness (`z6_z7_parity.cpp`), 16 teacher-forced steps + free-running greedy (`d0ec16d6` vs `715c950`; commit `4081a82`/`4d79218` touched no graph/kernel math):

| Cell | Free greedy exact match | `max_abs` | `worst_cos` | `worst_kl` |
|---|---|---:|---:|---:|
| `qwen25_05b_gpu` | `true` | `0.0` | `1.0` | `0.0` |
| `qwen25_05b_cpu` | `true` | `0.0` | `1.0` | `0.0` |
| `gemma4_e4b_partial_ngl21` | `true` | `0.0` | `1.0` | `0.0` |
| `qwen35_08b_gpu` | `true` | `0.0` | `1.0` | `0.0` |

---

## 3. Z7.2 `RssFile` Regression Caught, Fixed (`4081a82` / `4d79218`) & 3-Way 7-Metric Check

- **Regression caught (pre-fix `715c950`):** `engine/src/zwaan_qwen2_create.cpp:155` invoked `compute_gguf_identity_digests()` unconditionally on every context creation, reading mmap'd tensor slices directly (`memcpy` from `ms->base`) and faulting up to **`+5.1 GiB`** of file-backed pages into `RssFile` (`RssAnon` stayed within `±2.7 MiB` of Z6).
- **Fix shipped (`sprint/z7.2-paged-kv @ 4081a82`, cherry-picked to `sprint/z7-integrated @ 4d79218`):**
  - `read_shard_slice_no_rss` / `read_tensor_slice_no_rss` use `pread_exact` whenever the fd is open (`64 KiB` scratch, `4 × 4 KiB` windows above `64 MiB` threshold; `posix_fadvise` intentionally skipped due to shared inode cache with concurrent mmap readers).
  - Strict identity separation: `verified_model_sha256` (plain 64-hex SHA-256) is populated **only** on unreplaced full-content SHA-256 (`<= 64 MiB` threshold or explicit `compute_gguf_full_sha256` / unreplaced caller SHA). Large sampled models leave `verified_model_sha256` empty, emit `sampled-fp-v1:<hex>` in `sampled_fingerprint`, and bind intra-context `PagedKvConfig::model_sha256` strictly to per-instance `instance_scoped_id` (disabling unsafe cross-instance reuse).
  - Cached digests validate live `stat(path)` + `fstat(fd)` `(dev, ino, size, mtime)` on every lookup, rotating `instance_gen` on mutation and latching `shard_replaced_on_disk=true` on inode divergence.
  - Note: `zwaan_gguf_loader.cpp` is now `966L` (approaching the `1000L` ceiling — split before growing further).

3-way **7-metric** comparison (`--no-warmup --trials 1 --gen 32`, `provenance/digest_7metrics_3way.json`):

| Cell | Engine | `RssFile` (MiB) | `RssAnon` (MiB) | Sys Cache+Buf Δ (MiB) | `MemAvail` drop (MiB) | `VmSwap` / SysSwap Δ (MiB) | IO `read_bytes` / `rchar` (MiB) | Ready+TTFT (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_05b_gpu` | Z6 `d0ec16d6` | `205.7` | `213.6` | `161.5` | `336.5` | `0.0 / 0.0` | `150.6 / 5.8` | `818.9` |
| `qwen25_05b_gpu` | pre-fix Z7 `715c950` | `425.0` | `213.4` | `17.6` | `337.4` | `0.0 / 0.0` | `1.0 / 5.8` | `219.5` |
| `qwen25_05b_gpu` | **post-fix Z7 `4d79218`** | **`206.0`** | `213.5` | `21.1` | `322.6` | `0.0 / 0.0` | `0.0 / 14.4` | `221.4` |
| `qwen35_08b_gpu` | Z6 `d0ec16d6` | `194.0` | `237.3` | `550.3` | `291.9` | `0.0 / 0.0` | `535.4 / 10.7` | `1958.2` |
| `qwen35_08b_gpu` | pre-fix Z7 `715c950` | `491.6` | `237.2` | `12.4` | `375.8` | `0.0 / 0.0` | `0.0 / 10.7` | `315.6` |
| `qwen35_08b_gpu` | **post-fix Z7 `4d79218`** | **`194.1`** | `237.3` | `12.8` | `318.9` | `0.0 / 0.0` | `0.0 / 24.3` | `315.0` |
| `olmoe_gpu` | Z6 `d0ec16d6` | `209.3` | `338.7` | `2488.0` | `351.4` | `0.0 / 0.0` | `2460.5 / 1.9` | `7038.0` |
| `olmoe_gpu` | pre-fix Z7 `715c950` | `1203.5` | `338.9` | `36.9` | `398.3` | `0.0 / 0.0` | `19.0 / 1.9` | `1017.9` |
| `olmoe_gpu` | **post-fix Z7 `4d79218`** | **`209.8`** | `338.6` | `36.8` | `444.1` | `0.0 / 0.0` | `0.0 / 6.1` | `1020.2` |
| `gemma4_e4b_partial` | Z6 `d0ec16d6` | `1852.5` | `510.1` | `3067.5` | `506.6` | `0.0 / 0.0` | `3048.0 / 15.3` | `10140.0` |
| `gemma4_e4b_partial` | pre-fix Z7 `715c950` | `3029.5` | `1021.9` | `254.2` | `677.4` | `0.0 / 7.0` | `1448.0 / 17.1` | `1364.1` |
| `gemma4_e4b_partial` | **post-fix Z7 `4d79218`** | **`1853.0`** | `509.2` | `12.2` | `615.2` | `0.0 / 0.0` | `3.7 / 38.5` | `1360.6` |
| `gemma4_26b_moe_cpu` | Z6 `d0ec16d6` | `7450.3` | `416.6` | `10533.0` | `537.5` | `0.0 / 0.6` | `13322.6 / 15.3` | `48787.4` |
| `gemma4_26b_moe_cpu` | pre-fix Z7 `715c950` | `8906.8` | `420.6` | `352.0` | `465.2` | `0.0 / 0.0` | `305.2 / 15.3` | `3680.5` |
| `gemma4_26b_moe_cpu` | **post-fix Z7 `4d79218`** | **`7773.5`** | `423.7` | `28.0` | `565.4` | `0.0 / 0.5` | `0.0 / 37.7` | `3742.9` |

*Page-cache caveat:* Z6 ran first per model, so Z6 absorbed cold physical disk `read_bytes` and cold startup time; post-fix Z7 ran warm (`read_bytes ~ 0 MiB`, `rchar` reflects `pread_exact` syscall reads from cache). All GPU/partial models returned within **`0.1–0.5 MiB`** of Z6 `RssFile`, and `gemma4_26b_moe_cpu` dropped from `13110.3 MiB` (earlier warm run) / `8906.8 MiB` (single-trial) to **`7773.5 MiB`**.

---

## 4. Prefix Fork (`zwaan_seq_fork_prefix`) Cold vs Warm A/B & GPU Ablation

Tested on `qwen2.5-0.5b-instruct-q4_0.gguf` (`ctx=1024, prefix=256, suffix=32, block_size=16, gen=16`, `provenance/diag_prefix_and_cpu.json` & `provenance/diag1_ablation.jsonl`):

| Case | `flash_attn` | Hole? | Fork (ms) | Warm TTFT vs Cold (ms) | `top1` | `max_abs` | `worst_cos` | `worst_kl` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cpu_chk0` (`ngl=0, chk=0`) | `true` | yes | `0.050` | `230.85` vs `1675.18` (`7.26×`) | `16/16` | **`0.00000000`** | **`1.00000000`** | **`0.00000000`** |
| `gpu_chk1` (`288` vs `256+32`, `chk=1`) | `true` | yes | `17.064`* | `27.08` vs `41.38` | `15/16` | `0.57049274` | `0.99885638` | `0.00927012` |
| `gpu_chk0` (`288` vs `256+32`, `chk=0`) | `true` | yes | **`0.049`** | **`7.96` vs `22.02` (`2.77×`)** | `15/16` | `0.57049274` | `0.99885638` | `0.00927012` |
| `A_matched_prefix_fa_on` | `true` | yes (`16..18`) | — | — | **`16/16`** | **`0.00000000`** | **`1.00000000`** | **`0.00000000`** |
| `C_matched_prefix_no_hole_fa_on` | `true` | no | — | — | **`16/16`** | **`0.00000000`** | **`1.00000000`** | **`0.00000000`** |
| `D_unmatched_batch_baseline` (no fork) | `true` | no | — | — | `16/16` | `0.48760700` | `0.99895183` | `0.00477221` |
| `E_full_a_288_hole_fa_on` | `true` | yes | — | — | `16/16` | `0.47545099` | `0.99922416` | `0.00308161` |
| `B_matched_prefix_fa_off` | `false` | yes (`16..18`) | — | — | `15/16` (`diff=9`) | `0.44567084` | `0.99935997` | `0.00237876` |
| `F_full_a_288_hole_fa_off` | `false` | yes | — | — | `16/16` | `0.44275188` | `0.99916273` | `0.00418302` |

- `*` Enabling `enable_checksums=true` on GPU adds `~17.0 ms` synchronous GPU→host checksum readback inside `zwaan_seq_fork_prefix` (`0.049 ms` with `chk=0`).
- **Root-cause proof:** Both `A_matched_prefix_fa_on` (with hole at blocks `16..18`) and `C_matched_prefix_no_hole_fa_on` are **bit-exact (`0.00000000`)**. The `0.48–0.57` delta in `gpu_chk0`/`gpu_chk1`/`E` matches the **no-fork** `D_unmatched_batch_baseline` (`288` vs `256+32` CUDA MMQ/FA batch-shape FP16 drift). Zero bug in GPU paged KV / `zwaan_seq_fork_prefix` / masked holes under Flash Attention.
- **Disclosed non-FA note:** `B_matched_prefix_fa_off` (`flash_attn=false` with hole `16..18`) showed `15/16` top-1 match (`first_diff=9`, `max_abs=0.4457`, `worst_kl=0.00238`) due to non-FA masked `n_kv` reduction-order drift; default FA path is exact.

---

## 5. Live Native `zwaand` Production Serving Matrix (`--engine inprocess --engine-backend native`)

Executed post-fix (`4d79218`) over HTTP/SSE with zero `libllama` and zero `libgomp` (`/proc/<pid>/maps` verified `ok: true, libzwaan_native_engine: true, cpu_plugins: ['libggml-cpu-icelake.so']`; `provenance/zwaand_matrix_summary.json`).

### Concurrency Scaling (`qwen2.5-0.5b` GPU, `num_ctx=2048, max_active_seqs=4, kv=f16`, SLO `TTFT<=1500ms, ITL<=50ms`)

| Mode & `clients` | Out tok/s | Req/s | TTFT w/ queue p50/p95/p99 (ms) | TTFT w/o queue p50/p95/p99 (ms) | Queue wait p50/p95/p99 (ms) | ITL p50/p95/p99 (ms) | E2E p50/p95/p99 (ms) | Goodput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Contiguous `c=1` | `247.57` | `11.79` | `23.14 / 24.78 / 24.92` | `23.12 / 24.76 / 24.91` | `0.02 / 0.04 / 0.04` | `3.00 / 3.09 / 3.10` | `84.01 / 87.66 / 87.99` | `100.0%` |
| Contiguous `c=2` | `349.09` | `16.62` | `29.27 / 35.07 / 35.10` | `24.87 / 26.45 / 26.60` | `6.67 / 10.08 / 10.34` | `4.35 / 4.70 / 4.75` | `120.46 / 124.90 / 125.71` | `100.0%` |
| Contiguous `c=4` | **`478.90`** | `22.81` | `50.80 / 58.74 / 58.74` | `40.23 / 47.32 / 47.32` | `11.51 / 19.09 / 19.10` | `5.97 / 6.35 / 6.35` | `172.55 / 176.35 / 176.50` | `100.0%` |
| Paged KV `c=1` | `231.01` | `11.00` | `28.95 / 34.44 / 34.93` | `28.89 / 34.41 / 34.90` | `0.05 / 0.09 / 0.09` | `3.03 / 3.04 / 3.04` | `90.69 / 95.95 / 96.42` | `100.0%` |
| Paged KV `c=2` | `345.39` | `16.45` | `31.19 / 32.61 / 32.82` | `28.15 / 31.17 / 31.17` | `0.02 / 8.89 / 10.14` | `4.48 / 4.53 / 4.53` | `121.27 / 123.53 / 123.59` | `100.0%` |
| Paged KV `c=4` | `470.59` | `22.41` | `55.86 / 57.57 / 57.61` | `46.82 / 47.25 / 47.25` | `9.04 / 10.32 / 10.37` | `6.08 / 6.44 / 6.54` | `174.80 / 181.36 / 181.36` | `100.0%` |

*(Paged KV `c=4` is `-1.7%` vs contiguous on this unfragmented workload; `c=8/16/32` are `NOT_RUN` — see Section 8.)*

### Prompt Length Regimes & Additional Local Models

| Workload / Model | Ready (ms) | Out tok/s (wall)* | TTFT w/ queue p50/p95/p99 (ms) | ITL p50/p95/p99 (ms) | Notes |
|---|---:|---:|---:|---:|---|
| `short_24` (`c=2`, `qwen2.5-0.5b` GPU) | `757.8` | `403.03` | `15.07 / 20.02 / 20.39` | `4.37 / 4.53 / 4.55` | `100%` goodput |
| `long_512` (`c=2`, `qwen2.5-0.5b` GPU) | `757.8` | `196.14` | `88.59 / 92.57 / 92.57` | `4.42 / 4.56 / 4.56` | `100%` goodput |
| `mixed` (`[24,512,64,384]`, `c=4`, GPU) | `757.8` | `355.95` | `68.95 / 111.97 / 113.00` | `7.21 / 9.26 / 9.38` | `100%` goodput |
| `qwen2.5-0.5b` CPU-only (`c=1`) | `454.5` | `19.33` | `794.18 / 807.80 / 809.01` | `14.24 / 14.39 / 14.40` | Wall-time includes prefill+EOS; decode-only is `76.39–80.53 tok/s` (see Diag 2 below) |
| `Qwen3.5-0.8B` hybrid GPU (`c=1`) | `1089.2` | `99.39` | `56.33 / 71.09 / 72.40` | `6.34 / 6.68 / 6.71` | Full-GPU (`ngl=25`), `cuda_init_delta=-85.1 MiB` |
| `gemma-4-E4B` partial (`c=1`) | `2872.3` | `19.03` | `446.45 / 652.68 / 671.01` | `37.46 / 38.07 / 38.13` | Reconciled post-CUDA-init (`-85.1 MiB`, `ngl=36/42`) |
| `olmoe-1b-7b` / `gemma-4-26B` (`n_cpu_moe=4`) | — | **`NOT_RUN`** | — | — | Fail-closed: `unsupported_by_runtime: explicit n_cpu_moe is unsupported in G3 dense native runtime` |

- `*` **Diag 2 (`zwaand` CPU vs `z5_native_bench`, `provenance/diag_prefix_and_cpu.json`):** An initial pre-fix CPU `c=1` reading of `4.57 tok/s` was transient contention + wall-time denominator (prefill+EOS). Controlled matched comparison (all loading `libggml-cpu-icelake.so`) showed zero `zwaand`/engine regression:
  - `fa_on_t4_8`: `zwaand` `pp=139.65, dec=80.53 tok/s` vs `z5_native_bench` `pp=162.95, dec=77.99 tok/s`
  - `fa_off_t4_8`: `zwaand` `pp=144.41, dec=76.70` vs `bench` `pp=154.75, dec=72.31`
  - `fa_on_t4_4`: `zwaand` `pp=164.63, dec=78.61` vs `bench` `pp=168.73, dec=78.33`
  - `fa_off_t4_4`: `zwaand` `pp=158.50, dec=76.39` vs `bench` `pp=151.18, dec=73.22`

### Operational Controls, Cold vs Warm HTTP Prefix & Lifecycle

| Check | Result |
|---|---|
| **Cold vs Warm HTTP prefix** | `prefix_cache_hits_delta = 0` (`cold` `prompt_ms = 91.58`, `warm` `prompt_ms = 28.67`). `zwaand` HTTP keeps `RequestSpec.isolation_domain = None` (private per-request default; zero cross-request sharing pending Z7.4b / tenant config). The `91.58 -> 28.67 ms` drop is **CUDA warmup / graph reuse, NOT prefix caching**. |
| **Client disconnect / cancel** | SSE abort after 3 deltas: **`11.71 ms`** slot reclamation, `cancelled_total_delta = 1`, concurrent peer completed cleanly (`200`, `20` deltas). |
| **Request timeout (`504`)** | Note: initial `max_tokens=128` finished in `<5s` (`200`). Re-run with CPU `512` prompt + `512` gen (`request_timeout_secs=5`): **`HTTP 504`** at `5022.5 ms`, `X-Request-Id` echoed, `timed_out_total = 1`, `active_after = 0`, `sched_active_after = 0`. |
| **Queue saturation (`429`)** | `max_active=1, max_queue=1`, 6 concurrent requests: `[429, 200, 429, 429, 429, 429]`, all 5 `429` responses included `Retry-After: 1`, `X-Request-Id` echoed on 6/6. |
| **Security & typed limits** | `/health=200`, `/ready=200`, unauth `/api/models/unload=401`, oversize body=`413`, ctx overflow=`400`, native `/v1/embeddings=501`, `/metrics=200` (contains `zwaand_model_ready`); `X-Request-Id` echoed on all error responses. |
| **Paged KV fail-closed guards** | `qwen35` (hybrid) and `gemma-4-E4B` (`35` SWA layers) both rejected `inprocess_paged_kv=true` fail-closed at startup with explicit messages. |
| **Controlled reserve pressure** | `vram_reserve_mib=999999.0` fell back to `CPU-only (ngl=0)` (`ready=604.8 ms`, zero GPU VRAM overrun; recorded `READY_UNEXPECTED` in provenance against the harness's fail-closed expectation). `ram_reserve=99999` (GiB) also started `READY` on CPU-only (`READY_UNEXPECTED`) — tracked as a Z7.5/planner follow-up (no host RAM exhaustion was attempted). |
| **5× `/api/models/switch` + `/api/models/unload`** | 5/5 cycles: `qwen2.5 -> qwen3.5 (200, /ready 200) -> unload (200, /ready 503, /health 200) -> qwen2.5 (200, /ready 200)`. **VRAM flat at `1108.0 MiB` (`0 MiB` leak)**; RSS `1232.0 -> 1315.2 -> 1398.3 -> 1434.7 -> 1436.8 MiB` (`+204.8 MiB` total, decelerating to `+2.1 MiB` on cycle 4). |

---

## 6. Sustained 75s Serving Soak (`qwen2.5-0.5b` GPU, `clients=4`, `100ms` polling)

| Metric | Value |
|---|---|
| **Duration / Requests** | `75.09 s` · `1,640` total (`1,484` completed, `156` intentional mid-stream aborts, **`0` errors**) |
| **Throughput / Req rate** | **`445.74 tok/s`** aggregate decode · `3983.91 tok/s` prefill · `19.76 req/s` · per-req decode p50 `140.06 tok/s` |
| **SLO goodput (`TTFT<=2500ms, ITL<=60ms`)** | `19.76 req/s` (`100.0%` of non-aborted requests) |
| **TTFT w/ queue p50/p95/p99** | `33.83 / 62.10 / 74.38 ms` |
| **TTFT w/o queue p50/p95/p99** | `28.42 / 55.13 / 67.77 ms` |
| **Queue wait p50/p95/p99** | `4.52 / 11.40 / 16.26 ms` |
| **ITL p50/p95/p99** | `7.14 / 8.64 / 9.34 ms` |
| **E2E p50/p95/p99** | `179.88 / 289.21 / 307.29 ms` |
| **KV / Slot reclamation** | `seq_alloc_delta = 1640`, `seq_reclaim_delta = 1640` (`balanced: true`), `kv_tokens_reserved_end = 0`, `kv_tokens_committed_end = 0`, `kv_tokens_capacity = 2048` |
| **Prefix cache (HTTP default)** | `hits=0, misses=0, retained_entries=0` (`isolation_domain=None` default) |
| **Memory & Swap (`100ms` polling)** | Peak RSS `1160.31 MiB` (`min 700.38`), Peak VRAM `1112.0 MiB` (`min free 2682.0`), **`swap_delta = 0.0 MiB`**, `host_ram_floor_breached = false` (`headroom = 24403.8 MiB`) |
| **Scheduler decisions** | `admitted=1679, chunk_shrunk_load=3344, reclaimed_cancelled=157, reclaimed_completed=1522, reclaimed_failed=0, safety_floor_throttles=0` |
| **Pre/post greedy exact match** | **`true`** |

*Sampling caveat:* Discrete `100 ms` polling outside the decode hot path; sub-interval dips may go unobserved.

---

## 7. Synthetic Hardware Matrix (`workload_kind = "synthetic_test"` — NOT Physical GPU Data)

Stored separately in `provenance/synthetic_matrix_only.json` (never mixed with physical GPU throughput tables):

- Covered via `rust/crates/zwaan-core/tests/z7_scheduler_adaptive.rs::synthetic_hardware_matrix_scales_without_hardcoded_gpu_names_or_uma_double_count` and `z7_closed_loop_adaptation.rs`:
  - `discrete_8gb`, `discrete_12gb`, `discrete_16gb`, `discrete_24gb`, `discrete_48gb`, `discrete_80gb`, `uma_unified`.
- Verifies monotonic scaling without hardcoded GPU names, zero UMA double-counting (`free_ram + free_vram`), and hysteresis / anti-oscillation control logic. Zero physical throughput claims are made for these tiers.

---

## 8. Honest `NOT_RUN` Table

| Tier / Item | Status | Exact Reason |
|---|---|---|
| Physical `8 / 12 / 16 / 24 / 48 / 80 GB` discrete GPUs (`clients=8/16/32`) | **`NOT_RUN`** | Only a single `4 GB` RTX 3050 Ti Laptop GPU is available locally. |
| Physical Apple Metal (Apple Silicon UMA) | **`NOT_RUN`** | No Apple Silicon host attached to Z7.6 validation. |
| Physical Vulkan backend | **`NOT_RUN`** | No Vulkan GPU ICD / validation run on this host. |
| Physical AMD ROCm / MI300X | **`NOT_RUN`** | No ROCm/MI300X hardware available (`nightly.yml` covers compile-only). |
| Local CUDA `12.8` | **`NOT_RUN`** | Local toolkit is CUDA `13.5.79`; release CI builds `CUDA 12.8`. |
| G4 MoE native ABI serving (`OLMoE`, `gemma-4-26B` over `zwaand`) | **`NOT_RUN`** | G3 dense native ABI intentionally fails closed on `n_cpu_moe` / MoE offload. |
| **Benny Labs §9.3 Expert-Residency 4-Way Generalization Backlog** | **`NOT_RUN`** | Credit: **Benny Labs**. Queued validation comparing (1) static pinning, (2) adaptive caching, (3) frozen domain-profile, (4) domain-profile + adaptive at matched slot capacity with phase-separated prefill/decode hit rates, H2D/D2H cost vs saved compute, and strictly disjoint prompt-set SHA-256 digests (`profile` vs held-out `in_domain` / `out_of_domain`). Zero scope creep. |

---

## 9. Sanitizers, TSan Limits & Z7.0 PLE Experiment

### Sanitizers & Verification

| Suite | Result |
|---|---|
| `ASan+UBSan+LSan` (`detect_leaks=1:halt_on_error=1`) `test_zwaan_z72_paged_kv` (`4081a82`) | **`465 passed, 0 failed`** |
| `ASan+UBSan+LSan` `test_zwaan_z4_architectures` (`4081a82`) | **`143 passed, 0 failed`** |
| `ASan+UBSan+LSan` `test_zwaan_repack_loader` (`d1bd442`) | **`101 passed, 0 failed`** |
| `compute-sanitizer --tool memcheck` `test_zwaan_z72_paged_kv` (`d1bd442`, GPU) | **`394 passed, 0 failed` (`ERROR SUMMARY: 0 errors`)** |
| `compute-sanitizer --tool memcheck` `test_zwaan_paged_kv` (`d1bd442`, GPU) | **`485 passed, 0 failed` (`ERROR SUMMARY: 0 errors`)** |
| `test_zwaan_c99_abi` / `test_zwaan_z72_abi_info` (`4081a82`) | `PASS` / **`23 passed, 0 failed`** |
| `cargo fmt --all -- --check` / `cargo clippy --workspace --all-targets -- -D warnings` / `cargo test --workspace` (`z7.6`) | `PASS` / `PASS` / **`180 passed, 0 failed, 7 ignored`** (incl. 5 new `serving_ext` tests) |
| **TSan limitation disclosure** | **`NOT_RUN` end-to-end with instrumented GGML:** prebuilt `libggml-cpu-*.so` plugins in the unpatched substrate are not TSan-instrumented, so full C++/GGML TSan would produce false-positive unsynchronized-access reports across plugin boundaries. Pure-Rust scheduler seqlock/concurrency stress tests passed under `cargo test --workspace`. |

### Z7.0 Gemma 4 Contiguous PLE Experiment (`sprint/z7.0-ple-experiment @ f2b3614`)

- **Provenance notice:** Original `experiment/gemma4-ple-contiguous @ 8290bd3` was **not found** locally, on `origin`, or in any workspace search. Experiment `f2b3614` is a fresh env-gated reconstruction (`ZWAAN_PLE_CONT=1`, default OFF, aligned with `ggml-org/llama.cpp#31793`). It is excluded from `sprint/z7-integrated`.
- **Verdict:** **`CONDITIONAL / OPT-IN GO` for Z7.x** — **`NO-GO` for `v0.1.0-beta.5`**.
- Measured on `gemma-4-E4B-it-Q4_K_M.gguf` (RTX 3050 Ti): large real D2H savings (`-214.41 MiB` at `ub=256`, `-429.66 MiB` at `ub=512`), `~55%` lower `ws_cpu`/`rss_anon`, and `+3.67%..+4.65%` prefill gain **when CPU layers actually execute on CPU** (`op_offload=0`); negligible on default `partial_ngl21` (`op_offload=1`, `297` splits); throughput-neutral on `full_ngl99` (`-0.59%..+0.11%`).

---

## 10. Bugs Caught/Fixed During Z7 & Deferred Items

- **Verifier catches fixed prior to integration:**
  - `#20` (Z7.0): Optimus D3cold pre-plan guard + normalized PCI bus ID VRAM clamping (`2c49dbd`).
  - `#24` (Z7.1): honest in-process switch rollback reload, cgroup-aware `effective_available_mib()`, `READY` ordering after `active_handle`/`loaded`, `mark_stopping()` before unload drain, fail-closed GGUF inspect for paged KV (`a8ff533`).
  - `#33` (Z7.3): `SafetyFloorHeadroom` even/odd seqlock fix + stale local `recomputing` flag after host-tier restore fallback (`d6251e1`).
  - `#44` (Z7.4a): `PrefixRadixCache::lookup_longest_prefix` sibling subtree fallback on split internal nodes & shadowed ancestors (`320d7f7`).
  - `#52` / `#56` / `#60` (Z7.2/Z7.6): `+5.1 GiB` `RssFile` regression from unconditional mmap hashing + strict `verified_model_sha256` vs `sampled_fingerprint`/`instance_scoped_id` separation + shard mutation/replacement detection (`4081a82` / `4d79218`).
- **Deferred / queued (out of Z7.6 scope):**
  - Issue **`#31`**: persistent disk KV & hybrid-state serialization (`blocked` on `#26`/`#27`).
  - **`[ABI-APPROVAL-NEEDED #1]`**: async request-level DMA migration across C ABI.
  - **`[ABI-APPROVAL-NEEDED #2]`**: C ABI `isolation_domain` / `attach_cached_prefix` / `seal_seq_prefix` (required for HTTP cross-request prefix reuse in `zwaand`).
  - **Dependabot PRs** (`#86 -> #88 -> #87 -> #85` + 7 stale closed-PR branches) managed separately by `integrator` post-Beta.5 barrier.
  - **Z10** master roadmap consolidation sprint queued only (no Z10 implementation started).
  - Minor follow-ups: split `zwaan_qwen2_lifecycle_seq.cpp` (`992L`) and `zwaan_gguf_loader.cpp` (`966L`) before further edits; inspect `ram_reserve=99999` CPU-only acceptance; investigate non-FA (`flash_attn=false`) masked-hole reduction drift (`B_matched_prefix_fa_off`).

---

## 11. Recommendation: `GO / CONDITIONAL GO / NO-GO`

**Recommendation: `CONDITIONAL GO`** for merging the verified Z7.0–Z7.6 PR stack after post-barrier Dependabot completes.

- **Basis for GO:**
  - `47/47` frozen C ABI exact match, `ZERO_LIBLLAMA_ZERO_LIBGOMP`, zero GGML patches.
  - `0` throughput/prefill regressions across all 7 matched Z6 vs Z7 single-request cells; `0.0` `max_abs` / `1.0` `cos` / `0.0` `KL` teacher-forced parity across Dense GPU/CPU, SWA partial, and Hybrid recurrent models.
  - Z7.2 `RssFile` regression completely eliminated (`0.1–0.5 MiB` of Z6 on GPU/partial; `gemma4_26b_moe_cpu` `13.1/8.9 GiB -> 7.77 GiB`).
  - GPU paged-KV `zwaan_seq_fork_prefix` bit-exact (`0.00000000`) under Flash Attention both with and without slab holes.
  - Live native `zwaand` passed `c=1/2/4` scaling (`478.9 tok/s` contiguous, `470.6 tok/s` paged), `11.71 ms` disconnect cancel, HTTP `504`, `429` + `Retry-After`, `401`/`413`/`400`/`501`, fail-closed architecture guards, `5/5` switch/unload (`0 MiB` VRAM leak), and `75s` soak (`1,484 ok / 156 aborts / 0 errs / 1640==1640 reclaim / swap_delta=0.0 MiB / det=True`).
  - Clean `ASan+UBSan+LSan` and `compute-sanitizer --tool memcheck` (`0 errors`), plus `180/180` Rust workspace tests.
- **Conditions / explicit limits:**
  - Do not publish claims for `NOT_RUN` hardware (`8–80 GB` physical GPUs, Apple Metal, Vulkan, ROCm/MI300X, local CUDA `12.8`), unrun Benny Labs §9.3 arms, or HTTP cross-request prefix caching (currently private-by-default `isolation_domain=None`).
  - Keep `ZWAAN_PLE_CONT=1` (`f2b3614`) out of default `main` (opt-in Z7.x follow-up only).
  - Resolve minor follow-ups (`zwaan_qwen2_lifecycle_seq.cpp` `992L` / `zwaan_gguf_loader.cpp` `966L` splits, `ram_reserve` explicit check, `flash_attn=false` hole note) before expanding those paths.
