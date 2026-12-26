# Z10-B.8 — Release Candidate Readiness Matrix & Runbook (16 Mandatory Gates)

> [!CAUTION]
> **DO NOT BUMP VERSIONS, CREATE TAGS, PUBLISH RELEASES, OR POST ANNOUNCEMENTS** without explicit maintainer approval (`D-08`, `D-09`).  
> **Release blocker rule:** Zero release permitted with unresolved correctness or resource-safety blockers. Unavailable physical hardware must be marked **`NOT_TESTED` / `HARDWARE_BLOCKED`** — never guessed or skipped silently.  
> **Current evaluated tree:** `sprint/z10b-integrated` @ `61c1824` (awaiting integrated B.6 `#57` sign-off and final verifier `GO`/`CONDITIONAL GO`/`NO-GO`).

---

## 1. 16-Gate Release Readiness Checklist (`D-08` + `D-11`)

| # | Gate | Current Status | Evidence / Remaining Action |
| ---: | --- | --- | --- |
| 1 | Clean reproducible builds | `[PENDING_B6_INTEGRATED]` | Linux CMake `67/67` + `cargo check --workspace --release` passed on component branches; awaiting integrated `#57` build & `SOURCE_DATE_EPOCH` wheel/SBOM verification. |
| 2 | Linux, Windows & macOS package validation | `NOT_TESTED` (Win/macOS post-`beta.5`) | Linux wheel/CI verified pre-Z10-B; Windows `BCryptGenRandom`/CUDA 13.x diagnostics & macOS CI packages require full workflow run after PR merge. |
| 3 | CPU & available accelerator backend validation | `[PENDING_B6_INTEGRATED]` | Linux `x86_64` CPU (`ZERO_LIBGOMP`) + `SM86` RTX 3050 Ti (local CUDA `13.5.79`) active; ROCm/Vulkan/Metal physical GPUs `HARDWARE_BLOCKED`/`NOT_TESTED`. |
| 4 | PyPI package validation | `NOT_TESTED` (RC cut pending) | `pyproject.toml` untouched (`0.1.0b5`, `dependencies=[]`). Pre-release: verify `MANIFEST.in` (`NOTICE`, `REUSE.toml`, `pr33386`), TestPyPI dry run, `0` runtime deps. |
| 5 | Installation, upgrade & uninstall testing | `NOT_TESTED` | Run §2 smoke procedure cleanly in fresh venv + upgrade from `0.1.0b5` + uninstall check before RC sign-off. |
| 6 | Artifact SHA-256 manifests | `NOT_TESTED` (RC cut pending) | Emit `.sha256` sidecars for Linux wheels, Windows ZIPs, macOS tarballs, and SBOM files at RC build time. |
| 7 | SBOM & provenance attestations | `PARTIAL` (local tools `PASS`) | `generate_sbom.py` (CycloneDX 1.5 + SPDX 2.3) & `verify_provenance.py` (`929/929` files) `PASS`. `actions/attest-build-provenance` wiring on Win/macOS release workflows awaits maintainer PR (`docs/security/b5-security-provenance-report.md §4`). |
| 8 | Signed release tag preparation | `USER_APPROVAL_GATED` | `0/32` existing tags signed. Maintainer must execute `git tag -s vX.Y.Z` & apply staged split rulesets replacing live ruleset `29885886`. |
| 9 | External hardware & Colab validation | `HARDWARE_BLOCKED` / `NOT_TESTED` | `SM75` Colab T4 post-Z8, `>=48 GB` RAM (`Qwen4 pp>2048`), Win11 `#69`/`#96`, `8–80 GB`/multi-GPU `#42`/`#45`, Metal/ROCm/Vulkan `#71`. Use `tools/validation/z9_external_hw_kit.py`. |
| 10 | Long-duration serving, resource-pressure & **formal `D-11` sequence-level resource safety gate (Experiments A–D)** | `[PENDING_B6_INTEGRATED]` | Unit/boundary contract `PASS` (`215/0` Rust + C++ `actions=6/6, events=8/8`); Stage 3 `Exp A/B` archived (`INVALIDATED_ENV_TRANSITION`, `r3` thermal aborted `95–96°C`). Integrated Stage 4 `Exp A–D` + soak required before GA. **Caveat:** *"A sampled measurement is not proof that a resource floor was continuously maintained."* |
| 11 | Security regression testing | `PASS` (local subset) / `NOT_TESTED` (tools) | `0` secrets, `0` telemetry SDKs, `ZWAAN_ENABLE_TEST_HOOKS` absent in prod `.so`s, `SIGTERM`/HTTP `400` fail-closed verified. `cargo-deny`/`reuse`/`syft`/`cosign` `NOT_TESTED` locally (`ci.yml` runs `cargo-deny`). |
| 12 | Model correctness & matched performance matrices | `[PENDING_B6_INTEGRATED]` | Stage 4 `b9894d9c` `5/8 OK` (`3/8 THERMAL_ABORTED`); `cpp-engine` B.2 `qwen25`/`olmoe` GPU `PASS` (`tok_eq=True`); `ZwaanBlockQ4_0x8` synthetic `36/0` `PASS` (`mad=3.576e-07`); `D-04` `pr33386` stays **`INTERIM_RETAINED`**. Awaiting `#57` integrated matrix + `z8_eval_metrics` parity. |
| 13 | Release notes & migration docs | `DRAFT_READY` | Docs drafted in `docs/guides/*` & `docs/visibility-drafts/*`; `CHANGELOG.md` and `docs/releases/vX.Y.Z.md` intentionally untouched until maintainer approves release cut. |
| 14 | Known limitations | `PASS` (drafted) | Full honest register in [`docs/guides/matrices-and-limitations.md §4`](../guides/matrices-and-limitations.md): `pr33386` interim, `Q4_0` KV `PPL 774.173`, legacy LRU `NO-GO`, `CPU>=95°C` aborts, `NOT_TESTED` HW, `Z10B-27`/`#43`. |
| 15 | Rollback procedure | `READY` (§3 below) | Documented binary/wheel/flag/config rollback steps with zero destructive OS steps. |
| 16 | Independent final verifier decision | `PENDING` | Awaits `#57` completion, B.7 `[PENDING_B6_INTEGRATED]` fill-in, and `@verifier` final `GO` / `CONDITIONAL GO` / `NO-GO` post. |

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
