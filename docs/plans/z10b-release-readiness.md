# Z10-B.8 — Release Candidate Readiness Matrix & Runbook (16 Mandatory Gates)

> [!CAUTION]
> **DO NOT BUMP VERSIONS, CREATE TAGS, PUBLISH RELEASES, OR POST ANNOUNCEMENTS** without explicit maintainer approval (`D-08`, `D-09`).  
> **Release blocker rule:** Zero release permitted with unresolved correctness or resource-safety blockers. Unavailable physical hardware must be marked **`NOT_TESTED` / `HARDWARE_BLOCKED`** — never guessed or skipped silently.  
> **Current evaluated tree:** `sprint/z10b-integrated` @ `466c4c1` / code `61c1824` (B.6 `152dfe01` & B.7 `2c077ec` verified `[PASS]`; independent B.8 final verdict: **`CONDITIONAL GO`** per verifier `#66`).

---

## 1. 16-Gate Release Readiness Checklist (`D-08` + `D-11`)

| # | Gate | Current Status | Evidence / Remaining Action |
| ---: | --- | --- | --- |
| 1 | Clean reproducible builds | `PASS` (Linux `x86_64`) | Integrated `61c1824` built `132/132` CMake (`0` err, unmodified `ggml-base`), `47/47` C ABI, `ZERO_LIBLLAMA`/`ZERO_LIBGOMP`, `cargo check/test` green, deterministic `generate_sbom.py` (`SOURCE_DATE_EPOCH`). |
| 2 | Linux, Windows & macOS package validation | `NOT_TESTED` (Win/macOS post-`beta.5`) | Linux wheel/CI verified pre-Z10-B; Windows `BCryptGenRandom`/CUDA 13.x diagnostics & macOS CI packages require full workflow run after PR merge. |
| 3 | CPU & available accelerator backend validation | `PASS` (Linux CPU+`SM86`) / `HARDWARE_BLOCKED` (others) | `20/20` C++ suites green (`cpu_threadpool 79/0`, `z10b_kernels 69/0` live GPU, `z10b_d04_d10 36/0`, `z2_boundary`, `z9_mgpu 142/0`, `z8_*`), `216/0` Rust. `>60W` bursts `0.543–0.771s` in B.0 (`>=1.0s` continuous `NOT_TESTED`). ROCm/Vulkan/Metal physical GPUs `HARDWARE_BLOCKED`/`NOT_TESTED`. |
| 4 | PyPI package validation | `NOT_TESTED` (RC cut pending) | `pyproject.toml` untouched (`0.1.0b5`, `dependencies=[]`). Pre-release: verify `MANIFEST.in` (`NOTICE`, `REUSE.toml`, `pr33386`), TestPyPI dry run, `0` runtime deps. |
| 5 | Installation, upgrade & uninstall testing | `NOT_TESTED` | Run §2 smoke procedure cleanly in fresh venv + upgrade from `0.1.0b5` + uninstall check before RC sign-off. |
| 6 | Artifact SHA-256 manifests | `NOT_TESTED` (RC cut pending) | Emit `.sha256` sidecars for Linux wheels, Windows ZIPs, macOS tarballs, and SBOM files at RC build time. |
| 7 | SBOM & provenance attestations | `PARTIAL` (local tools `PASS`) | `generate_sbom.py` (CycloneDX 1.5 + SPDX 2.3) & `verify_provenance.py` (`7/7`, `977` files on integrated `61c1824`; `929/929` at B.5 `e61f554f`) `PASS`. `actions/attest-build-provenance` wiring on Win/macOS release workflows awaits maintainer PR (`docs/security/b5-security-provenance-report.md §4`). |
| 8 | Signed release tag preparation | `USER_APPROVAL_GATED` | `0/32` existing tags signed. Maintainer must execute `git tag -s vX.Y.Z` & apply staged split rulesets replacing live ruleset `29885886`. |
| 9 | External hardware & Colab validation | `HARDWARE_BLOCKED` / `NOT_TESTED` | `SM75` Colab T4 post-Z8, `>=48 GB` RAM (`Qwen4 pp>2048`), Win11 `#69`/`#96`, `8–80 GB`/multi-GPU `#42`/`#45`, Metal/ROCm/Vulkan `#71`. Use `tools/validation/z9_external_hw_kit.py`. |
| 10 | Long-duration serving, resource-pressure & **formal `D-11` sequence-level resource safety gate (Experiments A–D)** | `PARTIAL` (`Exp C` thermal `FAIL`, `#5/#7 NOT_TESTED`, `#8 HARDWARE_BLOCKED`) | `61c1824` Stage 4: Exp A/B **`3/3 PASS`** (`sw_pk=0.0`, `viol=0/0`, `rec=0.06 ms`); Exp C **`1/3 FAIL`** (thermal `96°C` on `repack_off`/`repack_on`, `sw_d=0.0`, `0` mem/swap failure — `pr33386` stays `INTERIM_RETAINED`); Exp D `#1/#2/#3/#4/#6 PASS`, `#5/#7 NOT_TESTED`, `#8 HARDWARE_BLOCKED`. Watchdog audit + Options 2/3 bench hardening recorded in [`thermal-watchdog-audit-and-reconciliation.md`](../measurements/z10b-validation/thermal-watchdog-audit-and-reconciliation.md) (thresholds `95°C`/`90°C` unchanged; paused pending `2026-12-27` cooling maintenance). **Caveat:** *"A sampled measurement is not proof that a resource floor was continuously maintained."* |
| 11 | Security regression testing | `PASS` (local subset) / `NOT_TESTED` (tools) | `0` secrets, `0` telemetry SDKs, `ZWAAN_ENABLE_TEST_HOOKS` absent in prod `.so`s, `SIGTERM`/HTTP `400` fail-closed verified. `cargo-deny`/`reuse`/`syft`/`cosign` `NOT_TESTED` locally (`ci.yml` runs `cargo-deny`). |
| 12 | Model correctness & matched performance matrices | `PASS` (local GPU subset) / `NOT_TESTED` (thermal/external) | Stage 4 `61c1824` vs `b9894d9c`: `4/4` GPU A/B/A **parity-neutral / non-regressing** (`tok_eq=True`, `sw_d=0.0`, `ΔVRAM=0.0`; `z77_z9` vs `A1` `+1.83%/+4.72%`, `qwen35` vs `A1` `-0.38%/-0.64%`); `#39` `2K–32K` cold `OK` (`64K NOT_TESTED`); `BENNY-9.3` disjoint SHA-256 verified (live MoE-CPU `NOT_TESTED` under `95°C` gate; Core 0/2 cooling maintenance scheduled `2026-12-27`); `D-04` `pr33386` `INTERIM_RETAINED`. |
| 13 | Release notes & migration docs | `DRAFT_READY` | Docs drafted in `docs/guides/*` & `docs/visibility-drafts/*`; `CHANGELOG.md` and `docs/releases/vX.Y.Z.md` intentionally untouched until maintainer approves release cut. |
| 14 | Known limitations | `PASS` (drafted) | Full honest register in [`docs/guides/matrices-and-limitations.md §4`](../guides/matrices-and-limitations.md): `pr33386` interim, `Q4_0` KV `PPL 774.173`, legacy LRU `NO-GO`, `CPU>=95°C` aborts, `NOT_TESTED` HW, `Z10B-27`/`#43`. |
| 15 | Rollback procedure | `READY` (§3 below) | Documented binary/wheel/flag/config rollback steps with zero destructive OS steps. |
| 16 | Independent final verifier decision | **`CONDITIONAL GO`** (`#66`) | Zero P0 defects on tested Linux `x86_64` + RTX 3050 Ti surface (`47/47` ABI, `ZERO_LIBLLAMA`/`ZERO_LIBGOMP`, `132/132` CMake, `20/20` C++ suites, `216/0` Rust, `4/4` Stage 4 parity-neutral A/B/A, `D-11` Exp A/B `3/3 PASS`). **No release/tag/publish** until conditions close or maintainer waives: (1) thermal-aborted Stage 4 CPU/hybrid cells (`CPU>=95°C` gate; Core 0/2 cooling maintenance `2026-12-27`), Exp C (`1/3`, `sw_d=0.0`), live `BENNY-9.3` MoE-CPU, `>=1.0s` `>60W` boost; (2) `D-04` `pr33386` `INTERIM_RETAINED` (`ZwaanBlockQ4_0x8` graph wiring, `Q4_K`/`Q2_K`, real-model Exp C); (3) cross-platform/external HW/tooling `NOT_TESTED`/`HARDWARE_BLOCKED`; (4) maintainer-gated governance (`zero GGML patches` unowned docs, root `LICENSES/`, Gates 4–6/8, `Z10B-27`/`42`, G5 `#43`, 2 `>=1000L` test files). |

---

## 2. Install, Upgrade & Uninstall Verification Procedure (Gate #5)

Run in an isolated environment (never mutate system Python or OS settings):

```bash
# 1. Fresh install + ABI/doctor check
python3 -m venv .venv-rc && source .venv-rc/bin/activate
pip install --pre --no-cache-dir dist/zwaan_inference-*.whl
zwaan --version
zwaan doctor --json
python3 -c "import zwaan; e = zwaan.NativeEngine(); print(len(e.capabilities().__dict__), zwaan.__version__); e.close()"

# 2. Upgrade from previous release (0.1.0b5 -> RC)
pip install --pre "zwaan-inference==0.1.0b5"
pip install --pre --upgrade dist/zwaan_inference-*.whl
zwaan version --json

# 3. Clean uninstall check
pip uninstall -y zwaan-inference zwaan-inference-cuda
python3 -c "import importlib.util; assert importlib.util.find_spec('zwaan') is None"
```

---

## 3. Rollback Runbook (Gate #15)

1. **Runtime feature flag rollback (no reinstall):**
   - Fair-RR promotion window: disable via `lfu_fair_layer_rr=false`.
   - Meta-Adaptive Expert Cache (`Z10B-01b`): keep `meta_controller_enabled=false` (default).
   - Consumer-aware PLE (`Z10B-22`): unset `ZWAAN_PLE_CONT` (default OFF).
   - Shadow prefetch slots (`Z10B-32`): keep `shadow_scratch_slots=0` (default).
   - KV cache dtype: keep `ZWAAN_KV_CACHE_TYPE=f16` (never default `q4_0`).
   - GGML repack: unset `ZWAAN_CPU_REPACK`.
2. **Package rollback (Python / portable archives):**
   - Pin prior verified pre-release: `pip install --force-reinstall --pre "zwaan-inference==0.1.0b5" "zwaan-inference-cuda==0.1.0b5"`.
   - Windows/macOS: restore previous extracted archive directory and verify `.sha256`.
3. **Daemon / config rollback:**
   - Stop `zwaand` cleanly (`zwaan stop` — honors `SIGTERM` drain), restore prior `config.json` backup, confirm `zwaan status` and `zwaan ps` show zero stale processes, verify `zwaan doctor --json` passes.
4. **Git / release rollback (maintainer-only):**
   - Never force-push `main` or rewrite published tags; revert offending commit(s) via PR and yank broken PyPI wheel/release only with explicit maintainer sign-off.
