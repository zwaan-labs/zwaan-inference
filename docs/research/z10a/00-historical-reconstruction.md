# Z10-A.0 — Historical Reconstruction (Legacy ARGUS through Z0–Z7)

- **Snapshot:** `origin/main` @ `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`513` commits on `HEAD`; `30` `v*` tags + `2` `archive/*` tags)
- **Research worktree:** `scratch/wt-zwaan-z10a-research` (`sprint/z10a-architecture-intelligence`, read-only audit; zero production edits)
- **Pinned GGML / `llama.cpp` revision:** `1579b02545274244eb159d204218d8dfab37baf0` (`v1.1.1` / `b12977`)
- **Primary evidence sources:** `AGENTS.md`, git history (`v0.3.0`–`v2.6.0`, `v0.1.0-alpha.1`–`beta.5`, Z7 PR stack `#85`–`#88` / `#103`–`#109`), `docs/development/*`, `docs/measurements/{z5-baseline-post-reboot,z6-final-report,z7-final-report}/REPORT.md`, `docs/roadmap/post-alpha-backlog.md`, `docs/architecture/zwaan-legacy-retirement-policy.md`, `docs/research/{ggml-fattn-fp16acc,ggml-mmq-initcheck,project-zero-cpu-inference}.md`, archive `z0-z6-research-archive-2026-12-26.tar.zst`, and read-only Obsidian checkpoints under `~/agent-memory/projects/mamba-fix/`.
- **Hardware reference baseline:** Unless explicitly noted (e.g. Colab Tesla T4 SM75 or CI runners), local runtime measurements come from one laptop: Intel Core `i5-11300H` (`4C/8T`, `L3=8 MiB`, AVX-512 VNNI/VBMI, `~36.7 GB/s` 4T/8T DDR4), NVIDIA GeForce RTX 3050 Ti Laptop (`4096 MiB` nominal / `3792.56 MiB` CUDA-visible, SM `8.6`, GA107 single Copy Engine, PCIe Gen3 x4 `3.13 GB/s` H2D / `3.29 GB/s` D2H), `31.12 GiB` RAM, `4 GiB` zram + `512 MiB` swapfile, SATA SSD (`btrfs zstd:3`), local **CUDA `13.5.79`** vs release CI **CUDA `12.8`**.

> **Epistemic labels:** `[VERIFIED]` = directly observed in repo files, git objects, checksums, or cited reports; `[REPORTED-MEM]` = read from read-only Obsidian session checkpoints (primary raw logs outside this worktree); `[UNVERIFIED-IN-TREE]` = referenced historically but missing from git/archive.

---

## 1. Archive Integrity Verification & Selective Extraction

Archive path: `scratch/archives/z0-z6-research-archive-2026-12-26.tar.zst` (`91,452,264` bytes compressed; `209,426,298` bytes uncompressed; `851` staged files; `924` tar entries including directories; compression ratio `2.29×`; created `2026-12-26T09:39:09Z`).

### 1.1 Checksum Verification (`SHA256SUMS.txt` & `MANIFEST.json`)

| Artifact | Expected SHA-256 | Computed SHA-256 | Status |
|---|---|---|---|
| `z0-z6-research-archive-2026-12-26.tar.zst` | `2711311ae6e5494abfbaf8ed697c9447a3e810dac6073fb407308e6c4cd4d773` | `2711311ae6e5494abfbaf8ed697c9447a3e810dac6073fb407308e6c4cd4d773` | `PASS` `[VERIFIED]` |
| `z0-z6-research-archive-2026-12-26.MANIFEST.json` | `8e861f67972f358b8da1781031171425fd5548227ce503131e8aeb675e6fb08a` | `8e861f67972f358b8da1781031171425fd5548227ce503131e8aeb675e6fb08a` | `PASS` `[VERIFIED]` |

`sha256sum -c SHA256SUMS.txt` inside `scratch/archives/` returned `OK` (`Tamam`) on both entries.

### 1.2 Selective Extraction into `scratch/z10a-research/archive-extract/`

Extracted only targeted text summaries, diffs, bundles, patches, metadata, and small JSON/JSONL records; **excluded** large binary `.nsys-rep`, `.sqlite`, `.bin`, and `.f32` dumps.

| Archive Path (Manifest Key) | Manifest SHA-256 | Extracted? | Check |
|---|---|---|---|
| `dirty-worktrees/wt-zwaan-ab/changes.patch` (`3,538 B`, base `b644977`) | `f464fe29a0641a547bb8f4443fea4886b2ad557f310392ee5bc7e46da6128193` | Yes | `PASS` `[VERIFIED]` |
| `dirty-worktrees/wt-z0-validation/unique_commit_3bb0ddc59d.bundle` (parent `a911bab`) | `d38e19a3509d98ec8e993f0d74a48c8678dd60b64b3f5093eb3feaf68ecd8447` | Yes | `PASS` `[VERIFIED]` |
| `dirty-worktrees/wt-z0-validation/unique_commit_3bb0ddc59d.patch` | `e6052d873887809cd13f7d24003c1c30cefe92f66a6dad24fafb178b7b753310` | Yes | `PASS` `[VERIFIED]` |
| `dirty-worktrees/wt-z0-validation/working_tree_changes.patch` | `7f074e12c9a70f2e8c4fa316254dfd2b6be5a5b6308aa8b50482787cd20b4628` | Yes | `PASS` `[VERIFIED]` |
| `dirty-worktrees/wt-z0-validation/untracked/tools/validation/z02_kv_probe.cpp` | `710885bb1a55f530562f14698bc7305e75fe80b61ec175b75964181881253861` | Yes | `PASS` `[VERIFIED]` |
| `dirty-worktrees/wt-ggml-pr34944/changes.patch` (`3,689 B`, base `1579b02`) | `12f29431c5af2503eec962739e816df8a4e4a51b75c3e422e66b3e94e74b87dc` | Yes | `PASS` `[VERIFIED]` |
| `dirty-worktrees/wt-zwaan-z5/nsys/nsys_gemma26_moecpu.{nsys-rep,sqlite}` | `081e75f4...` / `c6b5787e...` | No (binary) | Manifest-only |
| `dirty-worktrees/wt-zwaan-z5/nsys/nsys_qwen35_08b_gpu.{nsys-rep,sqlite}` | `2f52ec0b...` / `f9c8e769...` | No (binary) | Manifest-only |
| `profiles-and-benchmarks/z6-profiles/profile_report.md` | — | Yes | Read |
| `profiles-and-benchmarks/z64-kernel/z64_kernel_report.md` | — | Yes | Read |
| `profiles-and-benchmarks/z62-results/pr34944.patch` | — | Yes | Read |
| `clean-worktree-extras/*` (`15` files incl. Z0.2 T4/CUDA/CPU JSONs & `test_legacy_compat.c`) | — | Yes | Extracted |
| `dirty-worktrees/*/{base_commit,status}.txt` | — | Yes | Read |

Additional manifest provenance: `llama.cpp-next` matched `v2.3.0:integrations/llama.cpp/argus.patch` byte-for-byte (`183,514 B`, base `5bacb7c8`); `z60_src_check` compared against `v0.1.0-beta.4` (`cab748d4`): `34` extra files, `83` modified files. Note `wt-zwaan-ab/changes.patch` contains the exact A2 `effective_free_bytes()` + `should_evict_repack_os_cache_during_repack()` patch that later evolved into `#95` (`72d65bdb`) and `#205` (`79471a2`).

---

## 2. Macro Era Timeline (Legacy ARGUS -> Zwaan Z0–Z7)

| Era / Tag | Key Commit(s) | Architectural Shift | Outcome |
|---|---|---|---|
| **ARGUS v0.1–v0.8.1** (`2026-05`–`2026-11`) | `e90cf95` -> `98141d3` | Python KV quantization & placement over stock/patched `llama.cpp` (`M1->K1->Z1->S1` census, PCIe Gen3 x4 `3.1 GB/s`). | Legacy superseded `[VERIFIED]` |
| **ARGUS v1.0–v2.6.0** (`2026-11`–`2026-12-15`) | `35a0321`..`54b1a48` | Unified `llama.cpp-next` (`5bacb7c` -> `1579b02`) + `libargus` (`argus.patch`), dynamic `moe_top_k`, P3 double-buffered DMA, Rust control plane cutover (`v2.2.0`), Qwen4 `mem_idx` fix & Parallel HEA (`v2.6.0`), 4 upstream backports (`2b6a7a0`). | Reference-backend peak; archived on retirement path `[VERIFIED]`/`[REPORTED-MEM]` |
| **v3 Pivot (Adım 0, Faz 0, Faz 1)** (`2026-12-16`) | `3877de5`, `faz0/engine-pivot` (`2f3121c`) | `-5,324` LOC WebUI/docs/web-search purge; Colab T4 gates (`Dynamic LRU` & `NVMe decode` NO-GO; `Lookahead` & `Quest` GO); Qwen4 narrow P3 prototype (`2.79×–3.02×`). | Strategic pivot to pure engine + `libggml` `[REPORTED-MEM]` |
| **G1–G3 & Namespace Migration** (`2026-12-17`–`18`) | `0c1af4c`, `24c3c40`, `45eebed`, `b8466d6`, `d68e3b9`, `v0.1.0-alpha.1` (`51f0200`) | Zero-`libllama` native GGUF loader (`G2`), `ZwaanBufferPool`, `ResidencyController`, C99 ABI v1 (`zwaan_*`), `argus_*` inverted to opt-in compat, ADR permanent retirement policy. | Foundation shipped `[VERIFIED]` |
| **Z0–Z3** (`2026-12-18`–`20`) | `a911bab`, `v0.1.0-alpha.2`–`alpha.5` (`515e696`) | Shared validation, SM86/SM75 KV parity, stochastic sampling, multi-seq batching, heterogeneous PagedKV (`Z2`, `46` ABI), continuous batching & scheduler (`Z3`, `47` ABI). | `COMPLETED` `[VERIFIED]` |
| **Z4.1–Z4.5** (`2026-12-20`–`22`) | `v0.1.0-beta.1` (`3dd4525`)..`beta.3` (`6033b69`) | Multi-arch (`qwen2/3`, `llama`, `gemma3`, `olmoe`, `gemma4`), hybrid DeltaNet/HC/QSA/PLE, opt-in MoE streaming, Windows x86_64 (`Z4.4`), macOS CPU + Metal compile-only (`Z4.5`), CUDA substrate cache (`#48`, `695dfd2`). | `COMPLETED` `[VERIFIED]` |
| **Z5 / Z5.1 / Z5.2** (`2026-12-22`–`23`) | `v0.1.0-beta.4` (`cab748d`), `dda7d56`, `3739fa7` | Adaptive planner + MT DDR sweep (`36.7 GB/s`), `E1` D2D shadow backup (`8.10×`), native-only cutover (`Z5.1`), CUDA Graph `910` RCA (`#34`), `zwaan doctor` (`#46`), native `bench --share` (`#40`), CI/CD closeout. | `COMPLETED` `[VERIFIED]` |
| **Z6 (Z6.1–Z6.7 + Closure)** (`2026-12-23`–`26`) | `#84`..`#100` (`293fc970`), `v0.1.0-beta.5` (`d0ec16d6`) | Expert cache (`LFU`), SWA ring, ISA probe + parallel `CPU_REPACK` + PR `#33386` patch (`#91`), storage-backed PLE + Qwen4 hybrid split (`#92`), A2 reclaim + `initcheck 280->0` (`#95`), safety floors (`#97`), persistent CPU thread pool (`#98`), multi-candidate planner (`#99`). | `COMPLETED` (`GO for Z7`) `[VERIFIED]` |
| **Z7 (Z7.0–Z7.6 + Dependabot)** (`2026-12-26`) | `#85`–`#88`, `#103`–`#109` (`6c909ff7`) | File splits, `#94` fix, G4 PagedKV + `RssFile` `4081a82` fix, hardened `zwaand` serving, adaptive scheduler, zero-ABI Radix prefix cache, closed-loop controller, `75s` soak (`445.74 tok/s`), `zwaan.nootxlm.serving.v1`. | `COMPLETED` (`CONDITIONAL GO`) `[VERIFIED]` |

---

## 3. Classification of All 12 Core Technical Areas

Status legend: **SUCCEEDED** (shipped & default ON) · **CONDITIONAL / OPT-IN** (shipped, gated OFF by default) · **DEFERRED** (unmerged/postponed) · **REJECTED / REVERTED** (proven harmful or dominated).

### 3.1 CPU Repacking (`CPU_REPACK`, PR `#33386`) — `CONDITIONAL / OPT-IN (default OFF)`
- **Legacy (`v2.1.0`):** Required `--load-mode none --no-host` because `llama-model.cpp` otherwise preferred `CUDA_Host` over `CPU_REPACK`. Reached `22.52/35.50/48.10 tok/s` (`K=8/4/2`, `balanced -ncmoe 30`) on Gemma-4-26B `[REPORTED-MEM]`.
- **Z5 E4 (`Q4_0`/`Q4_K` vs `Q2_K`):** `ZWAAN_CPU_REPACK=1` boosted Gemma-4-26B `Q4_0` `pp=64` (`38.4->59.0`, dec `20.27->22.16`, `+9.3%`) and `pp=256` (`34.6->59.6`, dec `13.86->22.62`, `+63%`), while **`OLMoE Q2_K`** regressed (`51.52->48.78`, `-5.3%`, RSS `+69%`) -> `Q2_K` disabled `[VERIFIED]`.
- **Z6.4 (`#91`, `078f9fe`, `95f7f11`):**
  - Replaced hardcoded `4 GiB` headroom with dynamic `max(dynamic_os_reserve_bytes(0), total_repack / 16)`; parallelized tensor repack across P-cores (`1T 372.70 ms -> 4T 213.90 ms`, `1.74×`; Gemma-4-26B `11.964 GiB` (`12,251.2 MiB` = `12.846 GB`) in `3.58s` warm / `6.35s` cold-partial) `[VERIFIED]`.
  - Fixed GGML `repack.cpp:5271` `.is_host = nullptr` bug (`95f7f11`/`b1a3769`) that caused `ExpertCache` `ec_cap=0` when `ZWAAN_CPU_REPACK=1` `[VERIFIED]`.
  - Found **`Q2_K` `q2_K_8x8` SIGSEGV (exit 139)** on `libggml-cpu-haswell.so` — double-confirms `Q2_K` exclusion `[VERIFIED]`.
  - Adapted upstream MIT **PR `#33386`** (`MrDiyaRoy`, `engine/patches/ggml-cpu-q40-repack-pr33386.patch`): raw upstream dropped `signextendlut` without inverting GGML `1579b02`'s pre-XOR `0x8888...` mask, giving `cos=-0.478, mad=5.459`; local 2-line `^0x08` nibble fix restored bit-exact `mad=0.0, cos=1.0`. Replaced unconditional heap `std::vector` in `gemm()` with fixed stack buffers (`512×16 int32_t`). Microbench (`icelake rp` vs `base-haswell rp`): `-13.3%` to `-31.0%` (`1.15×–1.45×`). Isolated `ec=0` Gemma-4-26B A/B (`#97`/`z6-final-report`): `20.51` vs `18.37` mean (`+11.6%`) `[VERIFIED]`.
- **Z6.6 / `#97` 5-Condition Matrix (why default stays `OFF`):** On `31.12 GiB` host (`vm.swappiness=100`, MGLRU `0x0007`), `11.964 GiB` (`12,251.2 MiB` = `12.846 GB`) anonymous repack RAM triggers severe cold/pressure trade-offs (note all `repack_on_a2` arms had unmatched `ec_cap=460` or `0` vs `repack_off`'s `400`, flagged `ec_cap_unmatched_vs_off=true`):
  - `normal`: `repack_off` load `1.61s` / `24.62` / `swap_d=0` vs `repack_on_a2` load `31.63s` / `32.83` / `swap_d=1,408.8 MiB` (`psi_full=15.08`).
  - `warm_cache`: `repack_off` `1.64s` / `30.96` vs `repack_on_a2` `17.47s` / `35.23` (`+13.8%` unmatched).
  - **`cold_fadvise`**: `repack_on_a2` **ABORTED** by swap watchdog (`swap_delta=2,507.4 >= 2,500.0 MiB`, `swap_free_floor BREACH`, `observed_min=26.3 MiB`), vs `repack_off` `21.77s` / `27.62` / `swap_d=0` `[VERIFIED]`.
  - `seq3`: `repack_on_a2` r1 `ec_cap=0` (`23.51`), r2 `95.30s` load (`swap_d=2,006.4 MiB`, `majflt=681,847`), r3 `72.61s` load (`swap_d=2,363.2 MiB`), `BREACH` on swap & readiness.
  - `high_pressure`: `repack_on_a2` `126.60s` load (`swap_d=1,622.3 MiB`, `32.15 GB` disk read).
  - **Verdict:** `ZWAAN_CPU_REPACK` stays **default OFF** (`repack_skipped_reason="not_requested"`). **Important CI discrepancy:** release workflows (`5cf7b9a` + `#91`) *do* apply `pr33386` at compile time to CPU plugins — see §3.12 and `10-license-and-provenance.md`.

### 3.2 A2 / A3 Memory Reclamation — `A2 SUCCEEDED` · `A3 REVERTED`
- **Legacy (`faz0` P0-4):** Fixed `argus_dynamic_ram.cpp` tracking only `sample_host_ptr` across multi-shard GGUF VMAs; fixing `MADV_RANDOM` default + dead-page reclaim recovered Qwen4 from `509.25s` TTFT / `1.6–2.5 tok/s` to `129.54s` / `18.69 tok/s` (cold) `[REPORTED-MEM]`.
- **Z6.6 Stabilization (`#95`, `981de9a`, `f5a5480`):**
  - `A0` (`b644977`): admitted `ec=1/490` only `3/5` (`load=3.56–66.77s`, `swap_d` up to `2,286.4 MiB`).
  - `A1` (`MADV_COLD` demotion): `5/5`, `swap_d=0.5–330.7 MiB`.
  - **`A2` (`A1 + MemFree < evict_reserve` gated `fadvise`, shipped in `#95`):** **`9/9` consecutive `swap_d=0.0 MiB`** (`5/5` Study A + `4/4` Study B) when `free_before >= ~12.7 GiB`; `f5a5480` also fixed transient read-in PSI self-eviction & trailing EWMA rejection. Residual limit: under heavy hot file-cache or `swap0=2.9 GiB`, `q8_0` still hit `swap_d=1,703.4 MiB` `[VERIFIED]`.
  - **`A3` (`948a9c8`, REVERTED before PR `#95`):** Aggressive `remaining_repack_bytes` + `gpu_list` reclaim evicted up to `9,392 MiB`, triggered `43.5 GiB` SSD reads, `51,278 ms` promo DMA (`load=83.66s`), `20,125 ms` DMA (`load=81.57s`), `majflt=742,143` (`load=86.49s`), while still hitting `swap_d=1,586–2,112 MiB` and `ec=0` on `2/4` runs `[VERIFIED]`.

### 3.3 Expert Cache Policies — `Decayed LFU SUCCEEDED` · `Dynamic LRU / --moe-cache-mib / Markov REJECTED`
- **Upstream `--moe-cache-mib`:** **Rejected twice** on PCIe Gen3 x4: `v1.0` (`512 MiB`: `1.70` vs `9.5 tok/s`, `5.6×` slower) and `v2.1.0` (`512 MiB, cpu-share=1.0`: `3,077 MiB` VRAM, `152` splits/tok, `-15%..-18%` across every `K`). Z5 `llama.cpp --moe-cache-mib 1024` (`33.1 / 21.56 tok/s`) also trailed Zwaan `E4 rp1` (`59.0 / 22.16 tok/s`) `[REPORTED-MEM]`/`[VERIFIED]`.
- **Faz 1 Colab T4 (`Exp 1A`, Granite 3B + OLMoE):** Router entropy `0.910–0.913`, working set `82.5–88.4%` in 64 tok / `95.6–97.1%` in 256 tok -> **NVMe decode streaming HARD NO-GO**. **Dynamic LRU (`5–10%` VRAM, `cap <= K`)**: `1.1–4.5%` / `2.1–12.0%` hit rate, `7.0–7.9` reloads/L/tok -> **HARD NO-GO**. Phase 4 replay (`14/14` SHA-256 disjoint): naive `dynamic_lru` regressed `-40%..-533%`; **`Perf-8` Markov prefetch** (`34–46%` hit) was `8.3×` too slow over PCIe Gen3 x4 (`1.07 ms` DMA vs `0.128 ms` CPU compute) -> **NO-GO**. `Perf-7` static hot-pin on 4 GB VRAM was `NO-GO` at `256–512 MiB`, `CONDITIONAL` only at larger GPUs (`>=8–12 GB`, `[TAHMİN]`) `[REPORTED-MEM]`.
- **Z6.2 Native `ExpertCache` (`#89`, `624f038`..`ec2e8ab`):** SoA **low-churn decayed LFU** (`decay=0.995`, `hysteresis=1.15`, `min_admit_score=1.5`, `cooldown_tokens=8`, `max_promos_per_tok=2`, `kDefaultExpertCacheAllocOverheadFrac=0.02`, `SingleThreadOwner`). Unlike naive dynamic LRU, hysteresis + async promotion avoids per-token thrashing:
  - `ec_cap=520` (`fresh_untouched_eval.txt`, `12M/2%`, `n=5`): `base=19.00±0.13`, `static_ov=27.04±0.84`, **`lfu_ov=31.40±1.05` span / `32.85` warm** (`hit=50.3%`).
  - `ec_cap=507` (`5ee3e98`, `56M/2%`): `31.15` span / `32.08` warm.
  - `ec_cap=494` (`extra_ws=96M`, closure): `33.15` span / `34.86` warm (`hit=47.4%`).
  - `ec_cap=400` (Z6.7 `rp=0, poll=5`): **`32.97–33.34` span (mean `33.110`) / `33.93–34.42` warm** (`hit=40.85%`).
  - `OLMoE moe-cpu` (`ec_cap=1024`): `50.08 -> 184.80` (`195.12` span, `3.69×`, `hit=99.9%`) `[VERIFIED]`.
- **Queued (`NOT_RUN`):** **Benny Labs §9.3** 4-way matched-capacity generalization backlog (static pinning vs adaptive vs frozen domain-profile vs domain-profile + adaptive, disjoint prompt SHA-256 digests) `[VERIFIED]`.

### 3.4 Adaptive Residency & Closed-Loop Control — `SUCCEEDED`
- **Legacy (`v1.0`):** `argus_dynamic_ram.cpp` looped-MoE priority RAM pinning (`inkling2_loop` `24/24L [loop-core]`, `784.3 MiB` reclaimed) `[REPORTED-MEM]`.
- **Native G2 (`24c3c40`):** Unified `ZwaanResourceBudget` + `ZwaanBufferPool` + `ResidencyController` `[VERIFIED]`.
- **Z6.1–Z6.2 (`#84`, `#89`):** Zram-aware swap accounting (`1cc811e`), reactive VRAM reserve shrinking (`f0d1472`), `release_buffers()` (`0B`) + `reacquire_buffers()` regrowth, safe monolithic fallback with `failed_arena_gen_` anti-thrash, decoupled `vram_reserve_decode_step_` `[VERIFIED]`.
- **Z6.6 (`#95`, `#97`):** Refault-PSI guard + `safety_floor.rs` dynamic floors (`clamp(6% effective_total_ram, 256 MiB, 2048 MiB)`, `swap_total / 8`, discrete `vram_reserve_bytes`). Note: `Z7.6` recorded `READY_UNEXPECTED` when `vram_reserve_mib=999999.0` and `ram_reserve=99999` fell back to CPU-only instead of refusing startup — queued for planner review `[VERIFIED]`.
- **Z6.7 / `#99` (`b91fcd8`, `7b25ce6`) & Z7.0 (`1eb7cb4`):** Shared multi-candidate planner (`planner/candidates.rs`), `plan_native_placement` == `bench --share`, Optimus D3cold pre-plan guard + `-85.1..-87.9 MiB` CUDA-init VRAM delta disclosure (`Gemma-4-E4B` `27` vs `25` layers pre/post-init) `[VERIFIED]`.
- **Z7.5 (`#108`, `57b5dee`):** Cross-OS commit/PSI/`majflt`/disk telemetry, `ClosedLoopController` hysteresis/dwell, `zwaand` post-init placement reconciliation & `ClosedLoopBridge`. Validated on synthetic `4–80 GB`/UMA matrix (`synthetic_test`); physical `8–80 GB` `NOT_RUN` `[VERIFIED]`.

### 3.5 PLE Storage & Contiguous PLE — `Storage-Backed SUCCEEDED` · `ZWAAN_PLE_CONT=1 DEFERRED (opt-in)`
- **Qwen4-35B-A3B layout (`qwen4_ram_check.json`, `ple_locality_results.json`):** `per_layer_token_embd.weight` (`IQ4_NL`, `72 B/row`) = **`10,986.57 MiB`** (`10.73 GiB`), shard-2 `abs_off=302,031,424` (`mod 4096=576`, `mod 72=64` — unaligned for `O_DIRECT`). Decode scatter hit `0 / 1,000` 4 KiB page collisions (16 distinct pages/step; `57.6×` read amplification). `Gemma-4-E4B` PLE is `1,848.0 MiB` (`Q5_K`) `[VERIFIED]`.
- **Z6.5 (`#92`, `a8cef81`, `3655e39`, `cd05e13`):** Storage-backed bounded PLE row cache, sorted `pread` / `O_DIRECT` I/O, and `MoESplitHybridExecutor`. Lifted `Qwen4-35B-A3B` from Z5 `0.53 tok/s` (`majflt=4,123,078`) to **`15.13 tok/s`** (`Z6.6`, `28.5×`, RSS `8,842.2 MiB` = **`-1,934.0 MiB`** vs `llama.cpp 1579b02`, warm `c4096_p512` `133.87 pp` / `4.89 MiB` SSD read) and **`16.10 tok/s`** warm (`Z6.7`). `c32768_p64` fails honestly with CUDA OOM (`154,648,960 B`) `[VERIFIED]`.
- **`sprint/z7.0-ple-experiment` (`de24c4c`, `f2b3614`) — Unmerged, Opt-in:**
  - **Missing-commit provenance:** Original `experiment/gemma4-ple-contiguous @ 8290bd3` was **NOT found** locally, on `origin`, in adjacent repos, patches, or bounded caches (`[VERIFIED]`). `de24c4c` is a fresh 6-line reconstruction aligned with upstream `ggml-org/llama.cpp#31793` (`54fa06524ec8853ea2cc82958872346e0e01a293`), gated by `ZWAAN_PLE_CONT=1` (default OFF).
  - **Measured on `gemma-4-E4B-it-Q4_K_M.gguf` (RTX 3050 Ti):** Huge D2H reduction when CPU layers actually execute on CPU (`partial_ngl21_oo0`): **`-214.41 MiB` (`-73.22 ms`)** at `ub=256`, **`-429.66 MiB` (`-150.10 ms`)** at `ub=512`, `ws_cpu`/`rss_anon` ~`55%` lower, `+3.67%..+4.65%` prefill gain. Negligible on default `partial_ngl21` (`op_offload=1`, `297` splits, only 1 crossing: `-10.21..-20.46 MiB`), neutral on `full_ngl99` (`-0.59%..+0.11%`).
  - **Verdict:** **`CONDITIONAL / OPT-IN GO` for Z7.x** — **`NO-GO` for `v0.1.0-beta.5`**; remains unmerged `[VERIFIED]`.

### 3.6 Persistent CPU Thread Pool (`Z6.7`) — `SUCCEEDED`
- **Root cause (`#182` Study B):** Entire Z6.2 vs Z6.6 `Gemma-4-26B` gap (`B4 33.31/35.61` vs `B5_rp0 28.42/30.03`) came from `-DGGML_OPENMP=OFF` spawning disposable `pthread_create`/`pthread_join` ~`90–120×`/token `[VERIFIED]`.
- **Implementation (`#98`, `e57ead51`):** Zero-GGML-patch per-context persistent `ggml_threadpool_t` resolved via `ggml_backend_reg_get_proc_address` (`GGML_SCHED_PRIO_NORMAL`, `strict_cpu=false` P-core `cpumask`, `ScopedThreadpoolPause`), keeping `-DGGML_OPENMP=OFF` and **zero `libgomp`** `[VERIFIED]`.
- **`poll` sweep (`Gemma-4-26B rp=0, ec_cap=400`):** `poll=0` `29.53–30.41` (`nvcsw 105k–109k`, `p99=132–182 ms`) · **`poll=5` (locked)** **`32.97–33.34` span / `33.93–34.42` warm** (`nvcsw 22.6k–23.6k`, `p99=42.5–46.1 ms`) · `poll=10` `32.91–32.97` · `poll=50` `32.78` (`p99=60.16 ms`) `[VERIFIED]`.
- **3-way matched (`T0` `OMP=OFF tp=NULL` vs `T2pr` `libgomp` vs `TP` `poll=5`):** Gemma-4-26B **`+33.2%` mean vs `T0`** (`24.855 -> 33.110`), **`+6.1%` vs `libgomp`** (`31.200`); OLMoE `moe-cpu` `49.67 -> 63.79/64.57` (`+28.4%` / `+6.7%`); Qwen4 warm `8.39 -> 16.10` (`sw_d=0`); Gemma-4-E4B GPU `44.38 -> 49.98` (`+12.6%`, `pp 184.1 -> 763.2`). Bit-exact `0.0` (`n_pos=1`) across `6/6` models `[VERIFIED]`.
- **Adaptive `poll=0` at `n >= logical_cores`:** Eliminated the **`t=8` `poll=5` oversubscription cliff (`7.48 t/s, p99=3,201 ms`)** -> **`19.20 / 19.04 t/s, p99=129.68 ms`**. Open backlog: dynamic SMT cap (`t=6`), flat/non-SMT CPU `poll=0` vs `poll=5`, `workers[0]` affinity persistence, `cond_broadcast` cache-line sharing, Windows >64 CPU & macOS affinity no-ops `[VERIFIED]`.

### 3.7 KV Placement, Dtypes, `RssFile` Fix & Prefix Cache — `Mixed SUCCEEDED` · `Q4_0 Experimental`
- **Legacy (`v1.0`–`v2.6`):** `S1` GPU KV mirror (`65,536/65,536` in `360 MiB`, `2.45×` Qwen3.6 64K), `~llama_io_read_*` mirror refresh fix, `k_rot`/`v_rot` on `CUDA0` (`87->62` splits), `v2.5.0` offline hot/cold KV policy **NO-GO**, `v2.6.0` custom mixed-KV **NO-GO**, `Parallel HEA + GPU LSE merge` (`+10.4%–24.1%` dense / `+4.4%–5.9%` 131K MoE) `[REPORTED-MEM]`.
- **Z2 / Z6.3 / Z7.2 Paged KV & SWA Ring:** Heterogeneous per-layer PagedKV (`#52`), opt-in synchronous `zwaan_kv_migrate_seq` (async DMA deferred `[ABI-APPROVAL-NEEDED #1]`), `Z6.3` SWA ring KV (`#90`: Gemma-4-26B `ctx=4096` saved `600 MiB`, `ec_cap 259->432`), `Z7.2` G4 caps/mixed-dtype/SWA reclaim/compaction/`model_info` (`cd4662c`). Live `zwaand` `c=4`: contiguous **`478.90 tok/s`** vs paged **`470.59 tok/s`** (`-1.7%`). `qwen35`/SWA reject `inprocess_paged_kv=true` fail-closed `[VERIFIED]`.
- **`Q8_0` vs `F16` vs `Q4_0`:**
  - `Q4_0` KV stays **experimental / opt-in only** (`#37`, `#68` `11dc50b` coerced absent legacy `q4_0` default back to `f16`).
  - `Z6.4` caught **`fa_q8_4096` (`hd=512, hkv=2`) `2.22×` regression** (`266.08` vs `119.70 us`, `2.53×` GDDR6 traffic) because `fattn-vec.cuh` caps `D <= 256` and falls through to full-cache `to_fp16` scratch. Fixed zero-patch via **mixed per-layer KV (`q8_mix`)**: `Q8_0` on `hd<=256`, `F16` on `hd>256` (`+37.5 MiB` at 4K, `-374.7 MiB` vs all-`F16`) `[VERIFIED]`.
  - `#99` policy-gates auto `q8_0` (`balanced_kv`/`fast_k`, `FA != off`, `hd%32==0`, `max_head_dim<=256`). Live KL/PPL (`4×512`): `Qwen3.5-0.8B` `kl=0.001101` (`-45.8%` KV, `-0.1..-0.8%` dec); `Qwen2.5-0.5B` `kl=0.021148` (`+3.89%` PPL, **`-20.6%` dec at 8K**); Gemma-4-26B `q8_mix` beats `q8_uni` on `rp0` PPL (`286.096` vs `302.297`) while `q8_uni` beats `q8_mix` on `rp1_ec` PPL (`279.674` vs `288.126`) `[VERIFIED]`.
- **Z7.2 `RssFile` `+5.1 GiB` Regression Fix (`32560cf` / `4081a82` / `4d79218`):** Unconditional mmap hashing in `zwaan_qwen2_create.cpp:155` faulted up to `+5.1 GiB` into `RssFile`. Switched to `pread_exact` (`64 KiB` scratch, `4×4 KiB` sampled windows >64 MiB), strictly separated `sampled-fp-v1:<hex>` + `instance_scoped_id` from `verified_model_sha256`, and verified `(dev,ino,size,mtime)` against disk replacement. GPU/partial returned within `0.1–0.5 MiB` of Z6 `RssFile`; `gemma4_26b_moe_cpu` dropped `13.1/8.9 GiB -> 7,773.5 MiB` `[VERIFIED]`.
- **Z7.4a Prefix Cache (`#107`, `2bd8e15`) & Fork Parity:** Zero-ABI `PrefixRadixCache` (12-field key, tenant isolation, split-node fallback fix). HTTP `zwaand` keeps `isolation_domain=None` (private default pending `[ABI-APPROVAL-NEEDED #2]`). `zwaan_seq_fork_prefix` under FA is **bit-exact (`0.00000000`)** both with holes (`16..18`) and without (`gpu_chk0` `0.049 ms`, `7.96` vs `22.02 ms`). Disclosed: non-FA (`flash_attn=false`) hole case `B_matched_prefix_fa_off` showed `15/16` top-1 (`max_abs=0.4457`, reduction-order drift) `[VERIFIED]`.

### 3.8 CPU/GPU Transfer Behavior — `P3 Double-Buf + E1 + E2 SUCCEEDED` · `COALESCE=0 Bug Fixed`
- **PCIe Gen3 x4 ceiling:** `3.13 GB/s` H2D pinned / `3.29 GB/s` D2H pinned (`Z5 pcie_bw.jsonl`).
- **`P3` Double-Buffered Async DMA (`v2.1.0`):** On single-Copy-Engine GA107, continuous `408 MiB` H2D starved tiny `copy_input` H2D (`137 ms`/layer); cooperative `argus_expert_cache_dma_pause` + `2×2 MiB` pinned bounce ring eliminated starvation (`450/439 tok/s` at 4.7K, `1.33×/1.76×`). Fixed CUDA `MATRIX_ROW_PADDING=512` offset bug via `ggml_backend_buft_get_alloc_size()` `[REPORTED-MEM]`.
- **`COALESCE=0` Bug (Phase 4 Suite 4 -> `v2.2.1`):** `server-context.cpp:4470` defaulted `ARGUS_P3_COALESCE=0`, triggering a wasted 2nd full P3 PCIe pass (**`+3.85..4.66s` Gemma-4, `+5.80..6.06s` Qwen 3.6**) on prompts `>=384/768`. Fixed default `1` in `v2.2.1` `[REPORTED-MEM]`.
- **`Z5 E1` GPU D2D Shadow Backup (accepted, default ON):** `nsys` revealed `Qwen3.5-0.8B` copied 18 recurrent layers D2H every step (`1,248` transfers, `678.2 MB`, `206.8 ms` vs `~11 ms` compute). Replaced with GPU D2D shadow rows: `pp 1,161.6 -> 4,691.4` (`4.04×`), **`dec 20.82 -> 168.56` (`8.10×`)**, `32/32` bit-exact, `memcheck=0` `[VERIFIED]`.
- **`Z5 E2` Hidden `op_offload` H2D:** `ggml_backend_sched_new(..., op_offload=true)` secretly issued **`26.5 GB` (`72.2s`) H2D** on short Gemma-4-26B `moe-cpu` prefills; gating `oo=0` yielded `15.5 -> 40.0 tok/s` (`2.6×`), `-5.0 GiB` RSS, crossover `pp ≈ 175` `[VERIFIED]`.
- **Z6.2 `nsys` Reality:** `s14` waits `31.0` syncs/tok (`9.62 ms/t`, GPU `pre/post/lm_head`, NOT D2H `0.25 ms/t`); `s15` H2D promos `1.93 ms/t` (`28.8%` overlapped); `lm_head Q6_K` = `3.24 ms/t` (`186.93 GB/s` = `97.3%` of `192 GB/s` GDDR6); `gallocr` debunked (`0.078 ms/t`) `[VERIFIED]`.

### 3.9 CUDA Graph — `Default ON SUCCEEDED` · `Perf-1 EXT REJECTED`
- **Legacy `Perf-1` (`ARGUS_CUDA_GRAPH_EXT=1`, Phase 4 Suite 2):** Cut `gpu_split_submit` `-0.71..-0.99 ms` but raised `d2h_sync` `+0.41..+0.55 ms`, net **`-0.83%`** (`-ncmoe 30` K2) and **`-5.29%`** (`-ncmoe 29` K2) -> **NO-GO** `[REPORTED-MEM]`.
- **Native `#34` Error `910` Recovery Analysis (`Z5`):** `test_zwaan_z4_hybrid --gpu` logged `3` recoverable `cudaErrorGraphExecUpdateFailure (910)` notices (`Multi-dimensional memcpy nodes cannot be updated`) inside upstream `libggml-cuda.so.1` (`ggml-cuda.cu:3296-3306` clears `cudaGetLastError()`, destroys exec, re-instantiates; `0` memory errors). On `Qwen3.5-0.8B` (`n_ctx=512, pp=256, gen=64`, 3 trials), steady-state had `0` retries:
  - Graphs **ON (default):** **`168.26–169.34 tok/s`** (`itl_p50=5.88–5.93 ms`), `memcheck 0 errors`.
  - **`GGML_CUDA_DISABLE_GRAPHS=1`:** **`155.45–156.04 tok/s`** (`itl_p50=6.39–6.42 ms`, **`-7.9%` to `-8.1%`**, `+0.50 ms/tok`).
  - Kept **ON by default**; dynamic-shape bucketization remains open in `#34` `[VERIFIED]`.

### 3.10 Prefill Batching, K-Aware Thresholds & MTP — `P3/Adaptive SUCCEEDED` · `MTP 128-Exp REJECTED`
- **P3 Layer-Major (`v3 pivot`, `faz0`):** Gemma-4-26B `32K q8_0` (`7,465` tok): `P3 OFF` `112.43s` (`66.4 t/s`) -> `buf=1` `16.40s` (`455.25 t/s`, `6.86×`) -> **`buf=2` `10.45s` (`714.45 t/s`, `10.76×`, `29/30` overlapped; `12.9×` vs hand-tuned upstream `571cefa`)**. Qwen4-35B narrow prototype (`2f3121c`, `16K q8_0`, `7,394` tok, RAM-resident): `59.13s` -> `21.21s` (`buf=1`, `2.79×`) / `19.94s` (`buf=2->1`, `2.97×`); **tight-RAM restart caveat**: `buf=1` regressed to `84.16s` inactive-LRU refaulting -> gated on `MemAvailable >= MoE + reserve` `[REPORTED-MEM]`.
- **K-aware `p3_min_tokens` (Phase 4 Suite 4):** Default `256` was `1.2–3.5×` slower than `CPU_REPACK` on short prompts; true 1-pass crossovers: Gemma-4 `~640/768/900`, Qwen 3.6 `~640/1050/1400` (`K8/K4/K2`) `[REPORTED-MEM]`.
- **MTP on 128-Expert DDR4 MoE (`2026-12-01`):** `mtp-gemma-4-26B-A4B-it.gguf` (`441 MB`, `--spec-type draft-mtp -ngld 99 --fit off`) slowed decode **`-9.6% / -18.9% / -11.1%` (`K=8/4/2`)** despite `50–61%` acceptance — birthday paradox reads `128*(1-(120/128)^4) ≈ 29.1` unique experts (`3.64×` DDR4 bandwidth) per 4-token verify batch `[REPORTED-MEM]`.
- **Native Z6.1/Z6.3/Z7.3:** `op_offload=auto` (`5`-sample median/`rel_iqr`, `[5%, 25%]` uncertainty margin, `pp=64` CPU `40.15`, `pp=512` `116.8 t/s`); `Z6.3` adaptive prefill & ExpertCache prefill reuse (`#90`); `Z7.3` dynamic chunking & aging fairness (`022a475`). Open gap: `OLMoE` `lfu` prefill (`262.4 t/s`) is **`10.9×` slower** than full-GPU (`2,862.0 t/s`) because prefill bypasses GPU-resident `ExpertCache` slots `[VERIFIED]`.

### 3.11 Native Loader & Zero-`libllama` Transition — `SUCCEEDED`
- **G2 Native Loader (`0c1af4c`, `24c3c40`, `45eebed`, `b8466d6`):** Replaced `libllama` model parsing/budgeting with standalone `zwaan_gguf_loader.cpp` + `ZwaanBufferPool` + `ResidencyController`. Buffered `pread` callback (`45eebed`) delivered **`8×` faster inspect** `[VERIFIED]`.
- **`mmap` vs `pread`:** `mmap` serves zero-copy runtime weights; **`pread_exact`** (`32560cf`/`4081a82`) is used for startup identity digests to avoid faulting `+5.1 GiB` into `RssFile`, intentionally skipping `posix_fadvise(DONTNEED)` because concurrent `mmap` readers share the inode cache. Note `zwaan_gguf_loader.cpp` is **`966L`** (`zwaan_qwen2_lifecycle_seq.cpp` is **`992L`**) — split watchlist before edits `[VERIFIED]`.
- **Z5.1 Cutover & Legacy Retirement ADR (`zwaan-legacy-retirement-policy.md`, `2026-12-18`):** Zero `libllama` compile/link/runtime dep in `-DZWAAN_BUILD_REFERENCE=OFF` (wheels, Dockerfiles, sdist); zero new `ARGUS_*` shims; `argus.patch` / `argus_cache/csrc` / `llama_ref_*` retained solely as isolated opt-in oracle/reference pending G5 (`#43`) `[VERIFIED]`.

### 3.12 GGML Integration, Upstream PRs & Inherited Defects — `Unpatched Substrate + CPU PR #33386 in Release CI`
- **Pin:** `1579b02545274244eb159d204218d8dfab37baf0` wrapped by standalone `engine/cmake/ggml_substrate/CMakeLists.txt` (physically deletes `llama.cpp` `src/`, `include/`, `common/`, `tools/`, `examples/`).
- **Important patch-status correction:** Z6/Z7 local measurement reports and `z6-sprint-summary.md`/`z7-sprint-summary.md` state "zero GGML patches" (accurate for the Z6/Z7 native benchmark builds `scratch/z66-results/ggml-base` and for `cuda-substrate-cache.yml`). However, **CPU release/CI workflows DO apply `engine/patches/ggml-cpu-q40-repack-pr33386.patch`** (`ci.yml:225,401`, `macos-ci.yml:173,584`, `publish-pypi.yml:114`, `release-macos.yml:174`, `release-windows.yml:112,281`, `windows-ci.yml:99`, commit `5cf7b9a`) `[VERIFIED]`.
- **Upstream PR tracking:**
  - **PR `#33386` (`MrDiyaRoy`, MIT):** Applied in CPU CI/release workflows with local `^0x08` nibble fix + stack buffer fix (see §3.1) `[VERIFIED]`.
  - **PR `#34944` (`fea8bb72`, `wt-ggml-pr34944/changes.patch`):** **DEFERRED** (`Z6.2`). Saved only `ws_gpu -2.219 MiB (oo=0) / -5.500 MiB (oo=1)` = **`+0` cache slots** (`cap=507` unchanged); ABBA tied (`31.78` vs `31.76`); revisit on next GGML rebase `[VERIFIED]`.
  - **PR `#31793` (`54fa0652`):** Reconstructed env-gated as `ZWAAN_PLE_CONT=1` (`de24c4c`/`f2b3614`, unmerged) `[VERIFIED]`.
- **Inherited upstream defects (unpatched in `1579b02`, reproduced standalone):**
  - **`#35` / `ggml-org/llama.cpp#35562` (`fattn-mma-f16.cuh`):** Hardcodes `T_C_VKQ` as `half2`, ignoring `GGML_PREC_F32`; shifting KV across 8-row MMA tile adds up to `1.330e-03` error (`SM75` & `SM86`, bit-identical drift; `perm_tile=8` still `6.299e-05`, `tile=16` `1.490e-08`). Still unfixed in upstream `d2413cefa` / `de66854` `[VERIFIED]`.
  - **`#36` (`mmq.cu` `src1_q8_1_padding`):** `38,800` uninitialized 4B global reads in `z3_native_live` (`18,540` standalone `B=17`; `14,332` in `0.1.0a4` wheel; `memcheck=0`, `0` numeric diffs across 7 fill patterns incl. `NaN`/`Inf`). **Naive `cudaMemsetAsync` fix REJECTED** (`+0.19..+0.56 ms`, `+2.4%..+10.3%` prefill). Still unfixed in upstream `5ceda6dfc` / `de66854` `[VERIFIED]`.
  - **`OLMoE Q2_K/Q3_K` `initcheck`:** `6,144` inherited reads (`z6.2`: `4096 Q2_K + 2048 Q3_K`) and `30,064` errors (`z6.6` `initcheck_olmoe_lfu_ov`, `100/100` frames in `libggml-cuda.so`) `[VERIFIED]`.
- **`-flto=auto` (Z6.4):** **NOT enabled** — mixed ABBA (`-8.1%` to `+11.6%`, no consistent `>2%` win); PGO deferred until PR `#33386 + ^0x08` lands upstream `[VERIFIED]`.

---

## 4. "Do-Not-Repeat Without New Mechanism" Table

| # | Experiment / Idea | Status | Ref / Commit SHA | Report / Source | Key Metric | Failure Mechanism |
|---|---|---|---|---|---|---|
| 1 | Upstream `--moe-cache-mib` (`512` / `1024`) on PCIe Gen3 x4 | **REJECTED** (×2) | `v1.0` (`35a0321`), `v2.1.0` (`8c5fd11`) | `argus-v100-revamp.md`, `argus-v210-hardware-efficiency.md` | `1.70` vs `9.5 tok/s` (`5.6×` slower); `152` splits/tok (`-15..-18%`) | Per-token reactive PCIe H2D transfers + extreme graph split fragmentation on `3.13 GB/s` bus. |
| 2 | Dynamic reactive LRU expert cache (`cap <= K`) | **REJECTED** | Faz 1 `Exp 1A`; Phase 4 Suite 3 | `argus-v3-pivot-faz0-1-ledger.md`, `argus-phase4-audit-2026-12-03.md` | `1.1–4.5%` / `2.1–12.0%` hit (`7.0–7.9` reloads/L/tok); `-40%..-533%` | Uniformly high router entropy (`0.910–0.913`) thrashes small caches without hysteresis/cooldown. |
| 3 | NVMe expert decode streaming | **REJECTED** | Faz 1 `Exp 1A` | `argus-v3-pivot-faz0-1-ledger.md` | `82.5–88.4%` working set in 64 tok (`95.6–97.1%` in 256 tok) | Random per-token expert reads saturate SATA/NVMe IOPS and latency by orders of magnitude. |
| 4 | Markov expert prefetch (`Perf-8`) over PCIe Gen3 x4 | **REJECTED** | Phase 4 Suite 3 | `argus-phase4-audit-2026-12-03.md` | `1.07 ms` DMA vs `0.128 ms` CPU compute (`8.3×` too slow) | Speculative miss fetches cost more PCIe bus time than DDR4 CPU execution saves. |
| 5 | Static hot-pin (`Perf-7`) at `<= 512 MiB` on 4 GB GPU | **REJECTED** (4 GB) | Phase 4 Suite 3 | `argus-phase4-audit-2026-12-03.md` | `256 MiB` = `0` experts; `512 MiB` = `+2.2..+6.9%` | Displaces KV/P3 headroom on 4 GB VRAM; viable only on `>= 8–12 GB` GPUs (untested). |
| 6 | Standard MTP (`draft-mtp`) on 128-exp DDR4 MoE | **REJECTED** | `2026-12-01` (`mtp-gemma-4-26B`) | `argus_dynamic_moe_topk_and_mtp.md` | `-9.6% / -18.9% / -11.1%` (`K=8/4/2`) despite `50–61%` accept | Birthday paradox: 4-tok verify reads `~29.1` unique experts (`3.64×` DDR4 BW). |
| 7 | `ARGUS_CUDA_GRAPH_EXT=1` (`Perf-1`) | **REJECTED** | Phase 4 Suite 2 | `argus-phase4-audit-2026-12-03.md` | `-0.83%` (`-ncmoe 30`), `-5.29%` (`-ncmoe 29`) | Submit saved `-0.71..-0.99 ms`, `d2h_sync` rose `+0.41..+0.55 ms`. |
| 8 | Disabling CUDA Graphs (`GGML_CUDA_DISABLE_GRAPHS=1`) | **REJECTED** (perf) | `Z5` (`#34`) | `z5-baseline-post-reboot/REPORT.md:168-171` | **`-7.9%` to `-8.1%`** (`168.8 -> 155.7 tok/s`, `+0.50 ms/t`) | Eliminates recoverable `910` notices at steady-state launch penalty; error `910` is safe. |
| 9 | `MADV_RANDOM` default on `mmap` MoE GGUF | **REVERTED** | `faz0` (`argus_config.h`) | `argus-v3-pivot-faz0-1-ledger.md` | `509.25s` TTFT / `1.60–2.52 tok/s` (`6×` slower) | Kills OS sequential readahead on multi-GB `mmap` weight scans. |
| 10 | `ARGUS_P3_COALESCE=0` default | **REVERTED** (bug) | `v2.2.1` (`server-context.cpp:4470`) | `argus-phase4-audit-2026-12-03.md` | `+3.85..4.66s` (Gemma-4), `+5.80..6.06s` (Qwen 3.6) | Split checkpoint offsets trigger redundant 2nd full P3 PCIe weight pass. |
| 11 | Aggressive `A3` repack file-cache reclaim | **REVERTED** | `948a9c8` (pre-`#95`) | `z6-final-report/REPORT.md:162` | `43.5 GiB` SSD read, `51.3s` promo DMA, `load=86.49s`, `2/4` `ec=0` | Over-evicted live `mmap` weights (`9,392 MiB`), causing severe thrash/refault storms. |
| 12 | `ZWAAN_CPU_REPACK=1` default ON (31 GiB host) | **REJECTED** (default) | `#97` (`7b25ce65`) | `z6-final-report/REPORT.md:129-156` | `cold_fadvise` **ABORT** (`swap_d=2,507.4M`), `seq3` `95.3s` load | `11.964 GiB` (`12,251.2 MiB` = `12.846 GB`) anon duplicate residency breaches swap/readiness under MGLRU `swappiness=100`. |
| 13 | `CPU_REPACK` on `Q2_K` (`q2_K_8x8`) | **REJECTED** | `Z5 E4`, `Z6.4` | `z5-baseline-post-reboot/REPORT.md:95`, `z64_kernel_report.md:82` | `-5.3%` decode (`+69%` RSS); **SIGSEGV (139)** on `haswell` | Inferior kernel + crash in pinned `1579b02` `q2_K_8x8` repack path. |
| 14 | Unpatched upstream PR `#33386` on `1579b02` | **REJECTED** (bug) | `Z6.4` (`pr33386.patch`) | `z64_kernel_report.md:69-70` | **`cos=-0.478, mad=5.459`** on every `Q4_0` shape | Dropped `signextendlut` without inverting `make_block_q4_0x8`'s pre-XOR `0x8888...` mask. |
| 15 | `t=8` persistent thread pool with `poll=5` | **REVERTED** (fixed) | `Z6.7` (`#98`, `e57ead51`) | `z6-final-report/REPORT.md:123` | **`7.48 t/s`, `p99=3,201 ms`** (fixed: `19.20 t/s` w/ `poll=0`) | Active spin-polling oversubscribes physical cores (`n >= logical_cores`) and starves OS/IRQ. |
| 16 | All-`Q8_0` KV on `hd=512` layers (`Gemma-4-26B`) | **REJECTED** | `Z6.4` (`#91`, `0d61f83`) | `z6-profiles/profile_report.md:64`, `z64_kernel_report.md:40-49` | `266.08` vs `119.70 us` (**`2.22×` slower**, `+1.012 ms/t`) | `fattn-vec.cuh` caps `D <= 256`; falls back to full-cache `to_fp16` scratch (`2.53×` GDDR6). |
| 17 | Naive `cudaMemsetAsync` for MMQ `initcheck` (`#36`) | **REJECTED** | `ggml-mmq-initcheck` | `docs/research/ggml-mmq-initcheck/README.md:54-64` | `+0.19..+0.56 ms` (**`+2.4%..+10.3%`** prefill) | Adds `168` extra kernel launches/pass; tail must be zeroed inside `quantize_mmq_q8_1`. |
| 18 | `-flto=auto` on `ggml-cpu-icelake` | **REJECTED** | `Z6.4` | `z64_kernel_report.md:89-91` | Mixed `-8.1%` to `+11.6%` (`q4k` regressed `+11.6%`) | No consistent `>2%` win; PGO deferred until PR `#33386 + ^0x08` lands upstream. |
| 19 | Implicit lossy `int4`/`int8` LM-head requantization | **REJECTED** | Project Zero audit (`ebb87b1`) | `project-zero-cpu-research.md:38`, `post-alpha-backlog.md:104` | `+4.42%..+17.07%` PPL loss; Mamba-130M `PPL 84.8` invalid | Unacceptable quality regression without explicit user opt-in and new quality proof. |
| 20 | `v2.5.0` hot/cold KV policy & `v2.6.0` custom mixed-KV | **REJECTED** | `v2.5.0` (`530f145`), `v2.6.0` (`77b83de`) | `argus-v250-*.md`, `argus-v260-*.md` | Offline comparator / bench `NO-GO` | Added complexity failed to beat simpler S1/contiguous baselines. |
| 21 | Unconditional mmap GGUF hashing on context create | **REVERTED** (bug) | Pre-fix `715c950` -> `4081a82` | `z7-final-report/REPORT.md:68-95` | **`+5.1 GiB` `RssFile`** spike on `gemma4_26b_moe_cpu` | `memcpy` from `ms->base` faults cold mmap pages; fixed via `pread_exact` sampled fingerprint. |
| 22 | Upstream GGML PR `#34944` (`GLU` in-place) | **DEFERRED** | `fea8bb72` (`wt-ggml-pr34944`) | `zwaan-z62-expert-residency-checkpoint.md:24` | `-2.2M (oo=0) / -5.5M (oo=1)` = **`+0` slots**, `31.78` vs `31.76` | Too small to unlock an extra Gemma-4 expert slot; avoid carrying extra patch until rebase. |
| 23 | `ZWAAN_PLE_CONT=1` default ON (`f2b3614`) | **DEFERRED** (opt-in) | `de24c4c` / `f2b3614` (`8290bd3` absent) | `gemma4-ple-contiguous-experiment.md` | `oo=1` `-10..-20 MiB` (`+0.4..+2.2%`); `oo=0` **`-214..-430 MiB`** | Only pays off when CPU layers execute on CPU; needs consumer-device gating before default. |
| 24 | Single-threaded 64 MiB DDR bandwidth probe | **SUPERSEDED** | Legacy `candidates.rs:72` -> `bandwidth.rs` | `project-zero-cpu-research.md:22-25`, `z5-baseline-post-reboot/REPORT.md:29-33` | `19.9 GB/s` vs real `36.7–38.7 GB/s` (`1.83–2.05×` off) | Understates multi-core DDR peak and fits inside server L3 caches (`>64 MiB`). |
| 25 | `Qwen4` `mmap` P3 auto-default without RAM guard | **NO-GO** (auto) | `faz0` `2f3121c` | `argus-v3-pivot-faz0-1-ledger.md:52-57` | Tight-RAM `buf=1` `84.16s` (`18.4 GiB` IO) vs `21.21s` clean | Inactive-LRU cyclic refaulting when `MemAvailable < MoE + reserve`. |
| 26 | `Gemma-4-26B` `40 t/s` / `500 t/s` stretch on 4 GB host | **UNMET** (stretch) | Z6 closure (`293fc970`) | `z6-final-report/REPORT.md:209` | Peak `33.34` span / `34.42` warm (`rp=0`), `35.23` (`rp=1` UM) | Hardware-bound by 4C DDR4 (`36.7 GB/s`), Gen3 x4 PCIe, and 4 GB VRAM `ec_cap`. |
| 27 | `OLMoE` G3 native `bench --share` (`hetero_moe`) | **DEFERRED** | Z6 `#99` / Z7 `#109` | `z6-final-report/REPORT.md:175`, `z7-final-report/REPORT.md:148` | Fail-closed refusal | G3 dense native ABI excludes `n_cpu_moe` / MoE offload (tracked for G4). |
| 28 | Cross-request HTTP prefix caching in `zwaand` | **DEFERRED** (ABI) | Z7.4a (`#107`) | `z7-final-report/REPORT.md:160,251` | `prefix_cache_hits_delta = 0` (`isolation_domain=None`) | Requires `[ABI-APPROVAL-NEEDED #2]` to expose `isolation_domain` / `seal_seq_prefix`. |

---

## 5. Key Historical Gaps & Watchlist Carried into Z10

- **Missing historical commit:** `experiment/gemma4-ple-contiguous @ 8290bd3` is absent locally, on `origin`, and in archived bundles; only reconstruction `f2b3614` (`de24c4c`) exists.
- **Unresolved `NOT_RUN` hardware tiers:** physical `8–80 GB` discrete GPUs (`c=8/16/32`), Apple Silicon Metal, Vulkan, AMD ROCm/MI300X, local CUDA `12.8`, Benny Labs §9.3 4-way expert-residency arms, and end-to-end TSan across uninstrumented GGML CPU plugins.
- **Minor open bugs & file-size watchlist:** `rust/crates/zwaand/src/lock.rs:15-87` (`InstanceLock` missing `Drop::flock(LOCK_UN)` race on macOS ARM64), `zwaan_qwen2_lifecycle_seq.cpp` (`992L`), `zwaan_gguf_loader.cpp` (`966L`), `ram_reserve=99999` / `vram_reserve_mib=999999.0` CPU-only acceptance, non-FA `B_matched_prefix_fa_off` masked-hole drift (`max_abs=0.4457`), and `40` open GitHub issues (`#96`, `#45`, `#30`, `#31`, `#34`–`#36`, `#68`, `#69`, `#71`, `#81`, `#18`).
- **Z10 design implication:** Do **not** revisit rejected entries in §4 (dynamic LRU, NVMe decode streaming, Gen3 x4 Markov prefetch, naive `cudaMemsetAsync`, unguarded `CPU_REPACK` default ON, or 128-exp DDR4 MTP) unless a fundamentally new hardware tier (e.g. PCIe Gen5 / NVLink / unified memory / `>= 64 GiB` RAM) or new algorithmic mechanism (e.g. kernel-fused tail zeroing, zero-cost cross-layer lookahead, or consumer-gated contiguous PLE) invalidates the recorded failure mechanism.
