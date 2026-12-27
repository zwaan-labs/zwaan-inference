# Z10-Final `pr33386` Removal Plan (EXECUTED — Wave 1.1)

- **Patch Removed:** `engine/patches/ggml-cpu-q40-repack-pr33386.patch`
- **Historical SHA-256:** `9b1f8482839d0d8ec8a4fde5467b59a4d9e6818dd2c781d7bf3937d08be94fdb`
- **Current Status:** **`REMOVED`** (executed in Z10-Final Wave 1.1 on unmodified GGML `1579b02545274244eb159d204218d8dfab37baf0`).
- **Base Commit:** `1dd2329faad906e330368e60b2b33b63e10a56e4` (Wave B evidence: `07936c7d92cae92051dba5353333c31ddff46d94`; prior inventory: `fe29703`)
- **Policy Status:** `AGENTS.md:77` updated; active CI/release builds now use **zero GGML patches** on `1579b02545274244eb159d204218d8dfab37baf0`.

---

## 1. Preconditions & Gate Criteria Before Execution

| Gate | Requirement | Status at `0353a0b` |
|---|---|---|
| MoE `Q4_0` native replacement | `ZwaanBlockQ4_0x8` matches or beats `pr33386` on real MoE (`olmoe_q40`) | **MET** — Wave B unmodified GGML `1579b02` (`07936c7`): `no_ec` `134.59 pp / 49.62 dec` (`+68.0% pp / +48.6% dec`), `ec256` `132.46 pp / 57.41 dec` (`+63.3% pp / +23.9% dec`, `swap_d=0.0`); prior `+17.4–21.8% dec` vs `pr33386` *(precision note `#235`: `olmoe_q40` `Exact off==nat: False` — hashes `41d43009a7052924` / `cc1cc4c15e4c6907` / `e086efd3d7cec779` due to step-1 near-tie `+0.0301`; only `olmoe_q4km` `77e4d280e5e8412f` is bit-exact)* |
| MoE `Q4_K` native replacement | `ZwaanBlockQ4_Kx8` matches or beats `pr33386`/`ggml_repack`/`off` on real MoE (`olmoe_q4km`) bit-exactly | **MET** — Wave B unmodified GGML `1579b02` (`07936c7`): `no_ec` `107.40 pp / 42.18 dec` (`+47.4% pp / +9.8% dec`), `ec256` `107.37 pp / 41.79 dec` (`+39.5% pp / +10.3% dec`), bit-exact `77e4d280e5e8412f`, `swap_d=0.0` |
| Dense CPU `Q4_0` parity & perf | 2D dense `Q4_0` microbenchmark (`zwaan_dense_q40_bench`) + real dense CPU models confirm zero regression on unmodified GGML `1579b02` | **MET (Wave B, `07936c7`)** — `4096×4864 N=32`: `ZwaanBlockQ4_0x8` **`493.87`** vs `pr33386` `323.28 GF` (**`1.53×`**; `unmod` **`328.37`** vs `196.81 GF`, **`1.67×`**; `1.53–1.75×` / `1.67–1.92×` on largest shapes). Real dense CPU (`ngl=0`): `qwen2_q40` (`126b3d8cc5aef10e`), `gemma3_q40` (`29e1aac561e5fc60`), `qwen35_q40` (`1086d7aee46a8445`) **100% bit-exact** across `unmod_off`/`unmod_repack`/`pr33386_repack`, E2E deltas within noise (`-3.3%..+3.7% pp`, `-0.3%..+2.5% dec`). |
| Clean unmodified GGML sanitizer gate | `test_native_loader_asan`, `test_paged_kv_asan`, and `test_zwaan_expert_cache_asan` pass on unmodified `scratch/z66-results/backend-base` | **MET (Wave A3)** — `3/3` exit `0`, zero ASan/LSan/UBSan findings (`302/0` paged KV, `enq=267 done=267 fail=0` expert cache, `fds=6` loader; see `z10f-cicd-distribution-report.md` §2.10) |
| Explicit owner approval | Maintainer signs off on deleting the patch and invalidating/rebuilding downstream CPU+Windows caches | **MET (Wave 1.1 executed)** — removed in single linear commit |

---

## 2. Complete File-by-File Removal Inventory (`0353a0b`, unchanged from `fe29703`)

### 2.1 Patch Artifact & Build / CI Workflows

| File (line(s)) | Exact Change When Executing Removal |
|---|---|
| `engine/patches/ggml-cpu-q40-repack-pr33386.patch` | `git rm` the patch file. |
| `.github/workflows/ci.yml` (`L235`, `L411`) | Remove both `git -C ggml-substrate apply "$PWD/engine/patches/ggml-cpu-q40-repack-pr33386.patch"` lines (`native-independence`, `native-wheel-linux`). |
| `.github/workflows/macos-ci.yml` (`L173`, `L584`) | Remove `x86_64` patch apply block and `macos-parity-compare` patch apply line. |
| `.github/workflows/publish-pypi.yml` (`L114`) | Remove patch apply in `build-cpu`. *(Triggers new canonical `libggml-base.so.1` SHA-256 check pairing with unmodified `build-cuda`.)* |
| `.github/workflows/release-macos.yml` (`L174`) | Remove `x86_64` patch apply block. |
| `.github/workflows/release-windows.yml` (`L112`, `L281`) | Remove patch apply in `build-windows-cpu` and `build-windows-cuda`. *(Invalidates warm `win-v1` CUDA cache if patch touched any CUDA-built header/source; verify key before rollout.)* |
| `.github/workflows/windows-ci.yml` (`L99`, `L270`, `L389`) | Remove patch apply in `windows-cpu`, `linux-cpu-golden`, and `windows-cuda-dryrun`. |
| `scripts/build_backend.sh` (`L162–172`) | Remove `CPU_REPACK_PATCH` block applying/warning on `pr33386`. |
| `tests/test_ci_workflows.py` (`L501–502`) | Replace `test_windows_macos_ci_apply_pr33386_consistently` with an inverted negative guard asserting **zero** workflows apply `ggml-cpu-q40-repack-pr33386.patch`. |

### 2.2 Packaging, Provenance, SBOM & Validation Tooling

| File (line(s)) | Exact Change When Executing Removal |
|---|---|
| `MANIFEST.in` (`L16`) | Delete `include engine/patches/ggml-cpu-q40-repack-pr33386.patch`. |
| `tools/packaging/generate_sbom.py` (`L9, L31–32, L96–97, L114, L214–225, L370–374, L468`) | Remove `PR33386_REL`/`PR33386_UPSTREAM`, `pr33386_sha256` inventory key, CycloneDX `patch:ggml-cpu-q40-repack-pr33386@...` component, SPDX `SPDXRef-Patch-PR33386` file entry, and self-test output field (or emit `ggml_patches=0` explicitly). |
| `tools/packaging/verify_provenance.py` (`L22–23, L36, L68, L207–211`) | Remove `PR33386_REL`/`PR33386_SHA256` pin checks; add negative guard confirming `engine/patches/ggml-cpu-q40-repack-pr33386.patch` does not exist and zero workflows reference it. Update `--self-test` negative cases accordingly. |
| `tools/validation/colab_z10f_real_models.py` (`L238, L355, L359, L389–393, L430, L532, L535, L716`) | Remove or guard `--pr33386-ggml-dir` / `pr33386_repack` comparison arm (optional: keep `--legacy-ggml-dir` only if historical reproduction is desired). |

### 2.3 Engine Internal Headers (Zero Public C99 ABI Impact)

| File (line(s)) | Exact Change When Executing Removal |
|---|---|
| `engine/include_internal/zwaan_format_layer.h` (`L188, L198, L214, L262–269`) | Remove `ExecutionStrategyKind::GgmlCpuRepackInterim` and `interim_pr33386_active` branch (keep `ZwaanBlockQ4_0x8` / canonical CPU default). |
| `engine/include_internal/zwaan_tensor_layout.h` (`L21, L29`) | Remove `TensorLayoutKind::GgmlRepackLegacy` enum value and name switch arm (internal header only; `git grep` confirmed zero callers outside `zwaan_format_layer.h`). |
| `engine/include_internal/zwaan_native_q40.h` (`L8`) | Update historical comparison comment referencing PR `#33386` (no code change). |

*Public C99 ABI (`include/zwaan_engine.h`, `47/47` symbols, `ZWAAN_ENGINE_ABI_VERSION = 1u`): **0 changes required.***

### 2.4 Legal, REUSE & Living vs Historical Docs

| File(s) | Exact Change When Executing Removal |
|---|---|
| `NOTICE` (`L28–30`), `THIRD_PARTY_LICENSES.txt` (`L36–37`), `REUSE.toml` (`L56, L62–68`) | Remove active shipped-artifact attribution block for `engine/patches/ggml-cpu-q40-repack-pr33386.patch` **only after** `git rm` (preserve `LICENSES/MIT.txt` and GGML substrate MIT attribution!). |
| `AGENTS.md` (`L77`) | Update rule from "`INTERIM_RETAINED`" to verify unmodified upstream GGML `1579b02` with zero GGML patches (keeping the prohibition against introducing new GGML patches!). |
| Living docs (`README.md`, `README_TR.md`, `docs/installation/{linux,macos,windows,from-source}.md`, `docs/packaging/pypi-readme.md`, `docs/guides/matrices-and-limitations.md`, `docs/releases/v0.1.0-draft.md`, `docs/visibility-drafts/community-announcements.md`, `docs/security/z10f-security-licensing-audit.md`, `docs/security/counsel-checklist.md`) | Update `D-04` status from `INTERIM_RETAINED` to `REMOVED` (citing removal commit SHA + Wave B dense `Q4_0` verification); note `IP-02` applies to historical tags/archives only. |
| **Preserve UNTOUCHED (immutable historical evidence)** | `CHANGELOG.md` past release entries, `docs/measurements/**`, `docs/releases/v0.1.0-beta.5.md`, `docs/research/z10a/**`, `docs/research/z10b/**`, `docs/plans/z{7,8,9,10a,10b}*`, `docs/security/b5-security-provenance-report.md`. |

---

## 3. SBOM, Provenance, Cache & Rollback Impact

- **SBOM (`generate_sbom.py`):** Removes `SPDXRef-Patch-PR33386` (SPDX 2.3) and `patch:ggml-cpu-q40-repack-pr33386@<sha16>` (CycloneDX 1.5). Both SBOM digests change deterministically to reflect unmodified GGML `1579b02`. `verify_provenance.py` stops pinning `PR33386_SHA256` and instead enforces patch absence.
- **CI / Release Caches:**
  - `publish-pypi.yml` CPU `libggml-base.so.1` canonical SHA-256 must match `build-cuda` (both build unmodified `1579b02` -> byte-parity improves once both drop the patch).
  - `windows-ci.yml` / `release-windows.yml` `win-v1` CUDA key (`windows_cuda_build_config.json`) hashes `engine/cmake/ggml_substrate`, not `pr33386`; bump cache key version only if `ggml-cuda.dll` exports/symbols change (verify via `windows_cuda_cache.py verify`).
  - `macos-ci.yml` `macos-parity-compare` compares Linux vs macOS `x86_64` goldens; both drop `pr33386` in the same PR so goldens stay matched.
- **Licensing (`IP-02`):** Deleting `pr33386` eliminates the interim `MrDiyaRoy` MIT patch from **new** releases/wheels/ZIPs/tarballs. Keep `LICENSES/MIT.txt` and GGML MIT notices intact for upstream `1579b02`.
- **Execution Sequence & Verification:**
  1. Single atomic PR after owner sign-off and Wave B dense `Q4_0` pass.
  2. Run `verify_provenance.py --self-test`, `generate_sbom.py --self-test`, `uvx reuse lint`, full `pytest`, `sdist` + wheel build (`0` `pr33386` entries), `test_zwaan_c99_abi`, and `actionlint` on all 6 edited workflows.
  3. Trigger `ci.yml` + `windows-ci.yml` + `macos-ci.yml` (`workflow_dispatch`) to prove unmodified GGML `1579b02` parity across Linux, Windows, and macOS before tagging `v0.1.0`.
- **Rollback Plan:**
  - Because removal lands as **one linear commit**, rollback is a single `git revert <removal-sha>` (restores patch file, 11 workflow apply lines, `verify_provenance.py` SHA pin, `generate_sbom.py` emission, `MANIFEST.in`, `NOTICE`/`REUSE.toml`, and internal enum entries).
  - Re-run `ci.yml`, `windows-ci.yml`, and `macos-ci.yml` after revert; zero persistent database/schema or public C99 ABI migration is involved.
