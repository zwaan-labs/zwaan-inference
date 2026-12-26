# Z10-A Architecture Intelligence — Master Index & Executive Handoff

> **Status:** Complete & Verifier-Signed-Off (`P0=0, P1=0`) · **Z10-B is NOT started.**  
> **Audited Base:** `origin/main` @ `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b` (`0.1.0-beta.5`, C ABI v1 `47` frozen `T zwaan_*` symbols, GGML pin `1579b02545274244eb159d204218d8dfab37baf0`)  
> **Research Branch:** `sprint/z10a-architecture-intelligence` (`0166a2ef` Wave 1 · `a24cf28d` Wave 1 verifier fixes · `ed3ece2d` Wave 2 prototypes report · Wave 3 final commit)  
> **Prototype Branch (unmerged):** `sprint/z10a-prototypes` @ `8edfcea289c876d345b3ce63d06c20f27809e4c4` (`experiments/z10a/`, force-added; `.gitignore` covers `experiments/`)

---

## 1. Morning Executive Summary

Z10-A delivered a **100% read-only, evidence-grounded** audit of Zwaan's full stack (`94,229` LOC across Rust/Python/C++), reconstructed Z0–Z7 history and archive provenance, audited `21` competitive ecosystems, ran `4` isolated prototypes (`P1`–`P4`) + `PLE` branch re-evaluation, inventoried Apache-2.0/supply-chain hygiene, ranked **50 actionable Z10-B items** (plus `7` already fixed in Z7.7 PR-ready branches and `23` rejected/do-not-repeat entries), and drafted a gated **Z10-B Implementation Roadmap**.

**Headline takeaway:** Zwaan's architecture is fundamentally sound (`ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, `47/47` C ABI, decayed-LFU MoE split-tier winning `+24.5%..+31.5%` vs `llama.cpp`), **but Z10-A uncovered concrete, high-ROI zero-ABI/zero-GGML-patch wins** (`fair_rr` `+9.64 pp` cold / `-15.1%` H2D, `P4` prefix attach `687x–782x` at `32K`, `P3` unified probe fixing `2.37x` DDR underestimate, `P1` `w[0]` pin `-32.4%` MoE p99) **and one major policy contradiction** (`ggml-cpu-q40-repack-pr33386.patch` IS applied in all 6 CPU CI/release workflows while Z6/Z7 docs state "zero GGML patches").

---

## 2. Complete Deliverable Navigation Table

Maps all **12 required deliverables + `00-historical-reconstruction.md` + companion atlases/ledger** (exact `wc -l` counts verified on disk):

| # | Deliverable | Exact Repo Path | Lines | Status |
|---|---|---|---:|---|
| 0 | Historical Reconstruction (Legacy ARGUS -> Z0–Z7) | [`docs/research/z10a/00-historical-reconstruction.md`](00-historical-reconstruction.md) | `219` | Complete (`0166a2ef` / `a24cf28d`) |
| 1 | End-to-End Architecture Atlas (27 Subsystems, 47 ABI, Diagrams) | [`docs/research/z10a/01-architecture-atlas.md`](01-architecture-atlas.md) | `423` | Complete (`0166a2ef` / `a24cf28d`) |
| 1a | Companion Atlas — Control Plane & Serving (`52,250L`) | [`docs/research/z10a/01a-atlas-control-plane-and-serving.md`](01a-atlas-control-plane-and-serving.md) | `245` | Complete (`0166a2ef` / `a24cf28d`) |
| 1b | Companion Atlas — Native Engine & Backends (`41,979L`) | [`docs/research/z10a/01b-atlas-native-engine-and-backends.md`](01b-atlas-native-engine-and-backends.md) | `584` | Complete (`0166a2ef` / `a24cf28d`) |
| 2 | Algorithm Inventory (38 Algorithms, 11 Dimensions, `CROSS-REF-30-BLKTBL`) | [`docs/research/z10a/02-algorithm-inventory.md`](02-algorithm-inventory.md) | `619` | Complete (`0166a2ef` / `a24cf28d`) |
| 3 | Dead Code, 13 Antipatterns, `wc -l` Census & Consolidation | [`docs/research/z10a/03-dead-code-and-consolidation.md`](03-dead-code-and-consolidation.md) | `256` | Complete (`0166a2ef` / `a24cf28d`) |
| 4 | Competitive Architecture Comparison (21 Ecosystems, `#72` Delta) | [`docs/research/z10a/04-competitive-architecture-comparison.md`](04-competitive-architecture-comparison.md) | `177` | Complete (`0166a2ef` / `a24cf28d`) |
| 4a | Companion Competitive Findings Ledger (`CF-01..CF-22`, 12-field) | [`docs/research/z10a/04a-competitive-findings-ledger.md`](04a-competitive-findings-ledger.md) | `343` | Complete (`0166a2ef` / `a24cf28d`) |
| 5 | Hardware Capability & Kernel-Selection Matrix | [`docs/research/z10a/05-hardware-capability-matrix.md`](05-hardware-capability-matrix.md) | `140` | Complete (`0166a2ef` / `a24cf28d`) |
| 6 | Roofline, Critical-Path Bottleneck & Benny Labs Analysis | [`docs/research/z10a/06-roofline-and-bottleneck-analysis.md`](06-roofline-and-bottleneck-analysis.md) | `178` | Complete (`0166a2ef` / `a24cf28d`) |
| 7 | RFC: Adaptive Kernel Dispatch (Lanes A/B/C, 0 ABI) | [`docs/research/z10a/07-adaptive-kernel-dispatch-rfc.md`](07-adaptive-kernel-dispatch-rfc.md) | `131` | Complete (`0166a2ef` / `a24cf28d`) |
| 8 | RFC: Bounded, Reproducible Autotuning Framework (`zwaan.autotune.profile.v1`) | [`docs/research/z10a/08-autotuning-rfc.md`](08-autotuning-rfc.md) | `228` | Complete (`0166a2ef` / `a24cf28d`) |
| 9 | Experimental Prototype Results (`P1`–`P4` + `PLE` `f2b3614`) | [`docs/research/z10a/09-experimental-prototype-results.md`](09-experimental-prototype-results.md) | `289` | Complete (`ed3ece2d`) |
| 10 | License, Attribution & Technical Provenance Inventory | [`docs/research/z10a/10-license-and-provenance.md`](10-license-and-provenance.md) | `135` | Complete (`0166a2ef`) |
| 11 | Ranked Z10-B Optimization Backlog (50 items + Z7.7 + 23 NO-GO) | [`docs/research/z10a/11-ranked-optimization-backlog.md`](11-ranked-optimization-backlog.md) | `132` | Complete (Wave 3) |
| 12 | Phased Z10-B Implementation Roadmap (Gated, NOT started) | [`docs/plans/z10a-z10b-implementation-roadmap.md`](../../plans/z10a-z10b-implementation-roadmap.md) | `159` | Complete (Wave 3) |
| — | Master Index & Executive Handoff (this file) | [`docs/research/z10a/README.md`](README.md) | `86` | Complete (Wave 3) |

---

## 3. Top 10 Discoveries from Z10-A

1. **L0–L5 promotion starvation in `ExpertCache` (`09 §3`, `zwaan_expert_cache_lfu.cpp:160`):** Sequential early-return consumes all `2` promos/tok in L0–L5, starving `L24–29` to `0.0%–1.0%` (`L29=0.000`). A **4-line `fair_rr` rotating window** lifts real `gemma26` cold hit **`+9.64 pp`** (`0.2763→0.3727`), warm **`+1.09 pp`** (`0.4249→0.4358`), and cuts H2D **`-15.1%`**. `[MEASURED]`
2. **`attach_cached_prefix` quadratic stall (`09 §5`, `zwaan_paged_kv_share.cpp:496-511`):** Re-copies & re-hashes `0..lb` per block under `mu_`: **`187.904 ms`** at `N=32768` (`33.57M` tokens!). Chained `O(B·bs)` hashing drops this to **`0.240–0.273 ms` (`687x–782x`)**, `eq=1, mut_rej=1`. `[MEASURED]`
3. **`pr33386` GGML-patch contradiction (`10 §2.2`, `00 §3.12`, `01b:360`):** Z6/Z7 summaries state *"zero GGML patches"*, yet **all 6 CPU CI/release workflows + `scripts/build_backend.sh:162`** apply `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (MIT + local `^0x08` + stack fix; CUDA substrate cache remains unpatched). `[VERIFIED-DISK]`
4. **C++ `32 MiB 1T` DDR probe underestimates BW by `2.37x` (`09 §4`, `zwaan_adaptive_exec.h:206-267`):** Legacy `16.62 GB/s` vs `128 MiB` `4T/8T` **`38.57/39.40 GB/s`**; C++ probes H2D-only `16 MiB` (invisible to Rust). Unified `4 MiB` pinned+pageable H2D/D2H + `4 KiB` latency hits **`99.7%` H2D / `100.2%` D2H** in `<40 ms` warm. `[MEASURED]`
5. **Thread-pool barrier & flat-CPU `poll` findings (`09 §2`, `05 §2.3`, `zwaan_cpu_threadpool.h:55`):** `alignas(64)` + gated `notify_all` cuts barrier `p50` **`-25.0%`** (`0.32→0.24 us`); P-core `w[0]` pin cuts MoE `p99` **`-32.4%`** (`8.21→5.55 ms`); `eff_n >= logical_cores` wrongly sets `poll=0` on flat non-SMT CPUs (**`41.7x`** slower barrier). `[MEASURED]`
6. **`PLE` `ZWAAN_PLE_CONT=1` (`f2b3614`) is regime-dependent (`09 §1`, `de24c4c`):** Huge win on `partial_ngl21 oo=0` (**`-214.41..-429.66 MiB` D2H**, `+3.67%..+4.65%` pp, `-55%` `ws_cpu`/`rss_anon`), negligible on `oo=1` (`-10..-20 MiB`), pure `+0.431 ms` overhead on `full_ngl99`. Original `8290bd3` is missing. **Requires consumer-aware gate, NOT default ON.** `[VERIFIED-DISK]`
7. **5 contradictory controllers & split-brain thresholds (`03 §2.13`, `controller.rs:93-121` vs `zwaan_admission.h:135-170`):** Rust triggers `CRITICAL` at PSI `35/15` (margin `+25%/+50%`, delta swap, 5s/3s dwell) while C++ triggers at `45/20` (`+75%`, abs `VmSwap`, stateless instantaneous). Three `mmap` factors (`0.85`/`0.50`/`0.45`) coexist. `[VERIFIED-DISK]`
8. **Hard-ceiling & verified silent bugs (`03 §1.1`, `01a`, `01b`):** `engine/mod.rs` **`1200L`**, `zwaan-cli/src/main.rs` **`1000L`**, `5` files `954–992L`. Verified bugs beyond Z7.7: `zwaan_tokenizer.cpp:776-832` silent ChatML fallback, `zwaan_qwen2_runner.cpp:263` vs `create.cpp:134-145` mixed-KV conflict, `safety_floor.rs:400` Optimus `gpus.first()`, `hw_discovery/mod.rs:640` Windows `desktop_session=false`, `corrupt_seq_byte_for_test` in prod, `inprocess.rs:786` `isolation_domain=None` (HTTP prefix cache dead), `auth.rs:21-30` raw byte compare (no SHA-256), double NVML poll (`telemetry/gpu.rs:413,432`). `[VERIFIED-DISK]`
9. **Physics check on stretch targets (`06 §2.2, §4.2–4.3`):** On `Gemma-4-26B` (`33.11 tok/s` / `30.20 ms/tok`, `cpu_miss=18.58 ms` critical path, `lm_head=3.24 ms`), **`40 tok/s` (`25.0 ms`)** is a plausible stacked Path A stretch (`24.57 ms` `[MODELED]`, watch `95–98°C` throttle!). **`500 tok/s` prefill via PCIe Gen3 x4** hits a **`7.99 ms/tok` hard PCIe wall** (`4.0×` over `2.00 ms` budget — physically impossible via GPU streaming). `[MODELED]`
10. **License & supply-chain gaps (`10`, `04 §4.2`):** Clean Apache-2.0 core & `100%` SHA-pinned Actions + PyPI OIDC attestations, **but**: `0/348` SPDX headers, no `NOTICE` file, `0/32` signed tags, `208/513` unsigned commits, no SBOM or Release ZIP/tarball Sigstore attestations, `cargo-deny` missing from PR `ci.yml`, `MANIFEST.in` omits `engine/patches/`. `RustingStrata License 1.0` is `NON_OSI_LICENSE` (zero code copy!). `[VERIFIED-DISK]`

---

## 4. Explicit Decisions Needed From Maintainer

1. **`pr33386` CPU GGML-patch policy (`Z10B-40`):** Choose **(A)** formally allow & document narrow CPU-only MIT PR `#33386` (+ `^0x08` fix), **(B)** upstream & rebase GGML, or **(C)** remove patch from CPU CI/release workflows.
2. **Z7.7 PR-ready integration approval:** Review & authorize rebase-merge of `z77/stabilization @ 1f04b59` -> `z77/governance-roadmap @ 049fa39` (`integration-queue.json`).
3. **Z10-B start authorization:** Confirm **GO** (and phase scope, starting post-Z7.7/Z8/Z9 merge & re-audit delta) — Z10-B is **not** auto-started.
4. **ABI approval gates (`#1/#2/#3`):** Decide whether to stay frozen at `47` symbols or approve async DMA `zwaan_kv_migrate_seq` (`#1`), `isolation_domain`/prefix-cache HTTP wiring (`#2`), and post-Z8 persistent KV manifest (`#3`).
5. **`NOTICE` / SPDX / signing / legal counsel program (`Z10B-41`, `Z10B-42`):** Decide on `NOTICE` file, SPDX headers, `git tag -s`, ruleset `29885886` split, PR `cargo-deny`, SBOM/attestations, and counsel items (entity copyright, `MrDiyaRoy` MIT line, `cudart_static` check, DCO vs CLA, trademarks).
6. **`PLE` consumer-aware gate (`Z10B-22`):** Confirm keeping `ZWAAN_PLE_CONT=1` opt-in/env-gated until consumer detection + `PLE_STORAGE=1` repeat pass.
7. **Stretch-target framing & external HW slots (`Z10B-50`):** Confirm dropping `500 tok/s` PCIe Gen3 x4 prefill expectation on `Gemma-4-26B` (keep `40 tok/s` as `[ASPIRATIONAL]`); schedule `>=48 GB RAM` (`#28`), Win11 hybrid (`#69`), `@Alias4D` (`#96`), `8–80 GB`/multi-GPU (`#42/#45`), Metal/Vulkan/ROCm (`#71`).

---

## 5. Live Coordination Snapshot (`2026-12-26T15:50Z`)

| Swarm | Branch | Head SHA | State / Phase | Key Handoff / Queue Note |
|---|---|---|---|---|
| **`z77`** | `z77/stabilization`, `z77/governance-roadmap` | `1f04b59`, `049fa39` | `integrating` (`pr1_stabilization_ci`) | **User approved Z7.7 integration** (normal CI + rebase-merge). 2 PR-ready entries in `integration-queue.json` (`auto_merge_enabled: false`, `z77-verifier` PASS). Reconciled `40→36` issues (`#40/#46/#48/#67` closed). |
| **`z8`** | `sprint/z8-integrated` | `6c909ff7` (base; active Wave 1) | `active` (`wave1_bootstrap`) | Owns `#26–#28,#32,#37,#43,#51–#55,#59–#61,#96`. `z8-to-z77-cmake-001` approved deferred; `z9-to-z8-cmake-001-reply.json` & `z9-to-z8-moe-contract-handoff.json` posted. |
| **`z9`** | `sprint/z9-integrated` | `a05f0bf1` (`code: a0686222`) | `completed_pr_ready` (`z9_handoff_ready`) | **`CONDITIONAL GO`** (7 PR-ready commits, `142/142` mgpu, `15/15` synthetic topologies, `47/47` ABI). `z9-to-z77` & `z9-to-z8` handoffs posted; independently confirmed `zwaan_qwen2_runner.cpp:263` mixed-KV mismatch; `ABI-GATE-01/02/03` unchanged. |
| **`z10a`** | `sprint/z10a-architecture-intelligence` | Wave 3 final commit | `completed_awaiting_review` (`done_awaiting_user_review`) | Exclusive competitive-research owner (`#72` FerrousLLM). Unmerged prototypes on `sprint/z10a-prototypes @ 8edfcea2`. |

---

## 6. Hard Invariants & Safety Statement

- **Zero production edits** on `sprint/z10a-architecture-intelligence`: no changes to `engine/`, `rust/`, `zwaan/`, `include/zwaan_engine.h`, `docs/roadmap/*`, `~/agent-memory/`, or root repo.
- **Unmerged prototype isolation:** `sprint/z10a-prototypes @ 8edfcea289c876d345b3ce63d06c20f27809e4c4` holds standalone `experiments/z10a/` code only; production ABI (`47` `T zwaan_*`), `ZERO_LIBLLAMA`, `ZERO_LIBGOMP`, and pinned GGML `1579b02` are preserved by construction.
- **Zero `main` merges, zero pushes, zero tags/releases, zero PyPI publishes, zero HW lock held** by synthesizer. **Z10-B is NOT started.**
