# Z5.2 Phase 2 — `CPU_REPACK` Duplicate Residency & Memory Accounting

- **Date:** `2026-12-22`
- **Model:** `gemma-4-26B_q4_0-it.gguf` (SHA-256 `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d`, `12,251.3 MiB` routed experts)
- **Raw data:** [`phase2_repack_residency.jsonl`](phase2_repack_residency.jsonl) (compared against Z5 post-reboot baseline [`../z5-baseline-post-reboot/e4_post_reboot_pp256.jsonl`](../z5-baseline-post-reboot/e4_post_reboot_pp256.jsonl))
- **Hardware / CUDA disclosure:** RTX 3050 Ti (SM86), CUDA `13.5 V13.5.79`, driver `620.85.02`, local `libggml-cpu.so.1` linked with `libgomp` (NOT release CUDA `12.8` / `-DGGML_OPENMP=OFF`).

## Root Cause

`zwaan_weight_loader.cpp` inserts repacked expert tensors into `anon_host_names`, which `ResidencyController` classifies as `TensorMemoryDomain::AnonRepacked`. `reclaim_offloaded_file_pages()` only reclaimed `DeviceOffloaded` mappings, leaving `~12.25 GiB` of clean read-only file-backed source `mmap` pages resident alongside `~12.25 GiB` of anonymous `CPU_REPACK` buffers (`24.4–25.2 GiB` RSS, `26.3–26.4 GiB` HWM). Static grep verified zero runtime callers read `gguf_->tensor_data()` for `AnonRepacked` tensors after `ggml_backend_tensor_set()` completes.

## Fix

1. Exposed `reclaim_mapped_file_range()` (strictly interior whole pages, never evicts neighboring boundary tensors or anonymous buffers) and `probe_mapped_file_residency()` in `engine/include_internal/zwaan_residency.h`.
2. Added `ResidencyController::reclaim_repacked_file_sources()` and `ResidencySnapshot::repacked_source_mmap_resident_bytes` (kept outside disjoint `domain_sum`).
3. Reclaimed each repacked expert tensor's clean source `mmap` interior pages immediately after `ggml_backend_tensor_set()` in `zwaan_weight_loader.cpp` (evicting OS page cache via `POSIX_FADV_DONTNEED` when `pressure_level != NORMAL` or `eff_avail < 2 * total_repack + 4 GiB`). Added `WeightMaterializeOptions::reclaim_repacked_sources` (default `true`).
4. Split `NativeMemoryEstimate` telemetry into `exp_mmap_logical_bytes`, `exp_mmap_resident_bytes` (`mincore()`), and `exp_repack_anon_bytes`, and included `exp_repack_anon_bytes` in `total_ram_required()`.
5. Extended `z5_native_bench` JSONL with `pss_mib`, `rss_anon_mib`, `rss_file_mib`, `swap_proc_mib`, `exp_mmap_logical_mib`, `exp_mmap_resident_mib`, `exp_repack_anon_mib`, `repack_anon_mib`, `repack_reclaimed_mib`, and `host_reclaimed_mib`.

## Measured Before / After (`Gemma-4-26B pp=256, gen=16, f16 KV, t=4/tb=8, 3 trials`)

| Arm | `rss_mib` med | `hwm_mib` med | `pss_mib` | `rss_anon` | `rss_file` | `exp_mmap_res` | `exp_repack_anon` | `load_ms` | `pp` med (`tok/s`) | `dec` med (`tok/s`) | `majflt` | `swap_proc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Z5 `pr_oo0_rp0` | `8,379` | `8,379` | — | — | — | — | — | `5,856` | `47.30` | `20.32` | `0` | — |
| **Z5.2 `z52_oo0_rp0`** | `8,409` | `8,409` | `8,301` | `449` | `7,864` | `12,251.6` | `0` | `3,717` | `46.89` | `20.07` | `0` | `0` |
| Z5 `pr_oo0_rp1` | `24,458` | `26,301` | — | — | — | — | — | `15,132` | `67.40` | `22.59` | `0` | — |
| **Z5.2 `z52_oo0_rp1`** | **`12,995`** (`-46.9%`) | **`14,323`** (`-45.5%`) | `12,887` | `12,698` | `202` | **`7.55`** | `12,251.2` | `6,016` | **`68.05`** (max `71.64`) | `21.38` (max `23.34`) | `0` | `0` |
| Z5 `pr_oo1_rp1` | `25,244` | `26,438` | — | — | — | — | — | `7,274` | `66.24` | `22.08` | `0` | — |
| **Z5.2 `z52_oo1_rp1`*** | **`12,895`** (`-48.9%`) | **`12,895`** (`-51.2%`) | `12,809` | `12,699` | `101` | **`2.82`** | `12,251.2` | `59,728`* | `47.37`* | `17.63`* | `0` | `0` |

*\*Caveat:* `z52_oo1_rp1` ran immediately after `z52_oo0_rp1` evicted OS page cache via `POSIX_FADV_DONTNEED`, causing a cold SATA SSD read (`59.7 s`) while host swap reached `4,543 / 4,607 MiB` (likely background/zram pressure; `swap_proc_mib=0`, `majflt=0`, `MemAvailable` recovered to `23,256 MiB`).

## Verification

- `test_zwaan_resource_ownership scratch/models/z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf`:
  `PASS [z52_repack_source_reclaim] before_MiB=57.0586 after_MiB=0.308594 reclaimed_MiB=2223.81` (boundary pages preserved, disjoint `domain_sum == total_tensor_bytes()`).
- Greedy token output unchanged across all 3 arms (`z52_oo0_rp0`: `[67406,243371,24755,24852,...]`, `z52_oo0_rp1`/`z52_oo1_rp1`: `[100,236771,236772,236770,...]`).
- `Q2_K` repack remains disabled; `ZWAAN_CPU_REPACK=1` remains opt-in and fail-closed on `pressure_level != NORMAL` or `eff_avail == 0`.

## Phase A Hardening — Alignment, Alias Protection & Cold-Reload Follow-up

- **Raw follow-up data:** [`phase2h_cold_reload_check.jsonl`](phase2h_cold_reload_check.jsonl) (`phase2_repack_residency.jsonl` preserved verbatim).
- **Safety fixes:**
  1. `engine/src/zwaan_residency.cpp`: added power-of-two page-size and `UINTPTR_MAX`/`UINT64_MAX` overflow guards to `advise_mapped_file_range()`, `reclaim_mapped_file_range()`, and `probe_mapped_file_residency()`, plus live-tensor overlap/alias protection in `ResidencyController::reclaim_repacked_file_sources()` (skips any `AnonRepacked` MoE tensor overlapping a `FileBackedLazy`/`FileBackedStreaming` tensor on the same shard).
  2. `engine/src/zwaan_weight_loader.cpp`: added `overlaps_non_repacked()` guard against `std_cpu_list`; changed initial `evict_repack_os_cache` from `eff_avail < 2 * total_repack + 4 GiB` to `(pressure_level != NORMAL) || (eff_avail < kRepackReserveBytes)` with a per-tensor live `zwaan_probe_host_memory()` check before firing `POSIX_FADV_DONTNEED`. `MADV_DONTNEED` still always drops process PTEs immediately.
  3. `tests/cpp/test_zwaan_resource_ownership.cpp`: added sub-page/overflow guards, FNV-1a checksum preservation before/after reclaim, concurrent reader safety during `reclaim_repacked_file_sources(false)`, `evict_os_page_cache=true` `mincore()` drop test, `rss >= rss_anon`/`rss_file` + `pss > 0` accounting checks, and 5× repeated `NativeGgufModel::open` load/unload stress (`ALL PASSED`: `before_MiB=2224.19`, `after_evict_MiB=2.48828`, `reclaimed_MiB=2223.81`, `csum_ok=1`, `concurrent_ok=1`, `cycles=5 rss_delta_MiB=4.60156`, `majflt=0`, `pss_MiB=323.446`, `rss_MiB=409.926`).

### Matched Back-to-Back Reload Check (`Gemma-4-26B pp=256, gen=16, f16 KV, t=4/tb=8, 3 trials`)

| Arm | `load_ms` med | `rss_mib` med | `hwm_mib` med | `pss_mib` | `rss_anon` | `rss_file` | `exp_mmap_res` | `pp` med | `dec` med | `majflt` max | `swap_proc` max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `z52h_oo0_rp0` | `5,465.9` | `8,377.4` | `8,377.4` | `8,291.2` | `449.6` | `7,832.8` | `334.2` | `32.10` | `17.10` | `0` | `0` |
| `z52h_oo0_rp1` | `27,811.1` | `12,550.0` | `12,560.9` | `12,463.9` | `12,259.4` | `201.5` | `2,704.7` | `50.02` | `21.46` | `131` | `436.53` |
| `z52h_oo1_rp1` | `33,326.7` | `12,892.8` | `12,892.8` | `12,807.0` | `12,697.9` | `100.1` | `4.9` | `46.79` | `17.41` | `0` | `0.03` |

**Interpretation (unvarnished):** `z52h_oo0_rp0` started cold (`exp_mmap_res=334.2 MiB`), so `z52h_oo0_rp1` read ~`12.25 GiB` from SATA SSD. On this `31.8 GiB` host (`~7 GiB` OS/apps, swap `2,086 → 3,238 MiB` during run), `12.25 GiB` anon `CPU_REPACK` + source file cache still triggers real kernel pressure (`swap_proc=436.53 MiB`, `majflt=131` in `z52h_oo0_rp1`), flipping `live_h.pressure_level()` above `NORMAL` and engaging `POSIX_FADV_DONTNEED` (`exp_mmap_res` fell `2,704.7 → 4.9 MiB` in `z52h_oo1_rp1`, causing `load_ms=33.3 s`). Removing the aggressive `2 * total_repack + 4 GiB` pre-trigger avoids unnecessary eviction on hosts with ample RAM (not tested locally above `31.8 GiB`), while per-tensor pressure checks keep peak HWM `<= 12.89 GiB` (`-51.2%` vs Z5 `26.4 GiB`). `ZWAAN_CPU_REPACK=1` remains opt-in and `Q2_K` repack remains disabled.
