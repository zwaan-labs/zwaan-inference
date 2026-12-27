# Z10-Final Whole-Repository Technical Debt & Consistency Audit

- **Evaluated tree:** `sprint/z10f-inventory` synced to `sprint/z10f-integrated` @ `f953b45ad4bf5604691e26c5f5ac10f6e90c2766` (`origin/main` `b9894d9c72d5bb536492a3b91015d87205f4bf1c`)
- **Mode:** Read-only audit (`0` source, test, patch, or historical measurement edits)
- **Hard invariants at `f953b45`:** `47/47` frozen C99 ABI (`ZWAAN_ENGINE_ABI_VERSION = 1u`, `0` missing in Python), **`0` code/doc files `>=1000L`**, `docs/measurements/**` and `integrations/llama.cpp/argus.patch` untouched, `verify_provenance.py` `7/7 PASS` (`files_checked=1156, errors=0`).

---

## 1. File-Size Census at `f953b45`

| Bucket | Count | Notes |
| --- | ---: | --- |
| Code / header / script / test / doc **`>=1000L`** | **`0`** | Down from `6` at `b9894d9c` and `2` at `e5c3b3f` (`0e3a4e3` split `v240_cross_vendor.rs` & `z3_scheduler_suite.rs`) |
| Code / doc **`950–999L`** (critical watchlist) | **`12`** | `serving_ext.rs` (`984L`), `z8_model_matrix_harness.py` (`982L`), `controller.rs` (`979L`), `policy.rs` (`976L`), `placement.rs` (`976L`), `z7_scheduler_adaptive.rs` (`971L`), `z9_distributed_foundations.rs` (`966L`), `colab_z10b_worker.py` (`961L`), `z9_external_hw_kit.py` (`958L`), `planner/mod.rs` (`954L`), `inprocess.rs` (`952L`), `z7_serving_integration.rs` (`950L`) |
| Code / doc **`800–949L`** | **`53`** | Measured via `git ls-files` at `f953b45` (top: `test_zwaan_arch_extra.cpp` `944L`, `zwaan_qwen2_eval.cpp` `943L`, `native_plan.rs` `936L`; up from `50` at `65af057` after Wave A1/A2/NeoX edits) |
| Raw measurement `*.json` **`>=1000L`** (non-code) | **`40`** | Verified verbatim via `git ls-files` newline count at `f953b45` *(note: coordinator brief `#220` referenced `39`; actual count is **`40`**)*, incl. `closure-recheck/real_models_result.json` (`1498L`) and `closure-pr33386-dense-val/wave_b_result.json` (`1161L`) |
| Other archival / lock / patch **`>=1000L`** (non-code) | **`2`** | `integrations/llama.cpp/argus.patch` (`5639L`), `rust/Cargo.lock` (`1466L`) |

---

## 2. Remediated Debt Items (`b9894d9c -> f953b45`)

| Debt Item | Fixed By | Verified Evidence |
| --- | --- | --- |
| `CODE/TEST >=1000L` (`6 -> 0`) | `04ccf3a`, `3830179`, `0e3a4e3` | `0` code/doc files `>=1000L` at `f953b45` |
| Rust `unsafe` missing `// SAFETY:` (`102/114`) | `5031112` | `114`+`9` `// SAFETY:` + `#![deny(clippy::undocumented_unsafe_blocks)]` |
| `nightly.yml` ASan/UBSan & `ci.yml` `EC_PROD_SRCS` | `fa5018e`, `803dbf8` | Clean unmodified GGML `1579b02` ASan/LSan/UBSan **`3/3` RC=0** (`native_loader fds=6`, `paged_kv 302/0`, `expert_cache enq=267 done=267 fail=0 parity=0.00e+00 max_eval_ns=999`) |
| `windows-ci.yml` `pr33386` parity & Docker hardening | `90dd94a`, `1f01bf4`, `fa5018e` | Aligned with `release-windows.yml`/`macos-ci.yml`; non-root `USER zwaan`, loopback `127.0.0.1:8090`, `Dockerfile.manylinux-cuda128` draft (`#50`) |
| `zwaan/native.py` hygiene & root `LICENSES/` | `9e5c69e`, `90dd94a` | `tests/test_import_hygiene.py`, `LICENSES/{Apache-2.0,MIT}.txt`, `uvx reuse lint` `1129/1129` |
| `Z10B-09`, `#14`, `Z10B-31`, `Z10B-07`/`17`, `Z10B-28` partial | `0e3a4e3`, `5031112`, `eab2490` | Loopback `zwaand` MoE HTTP E2E + hetero MoE `PagedKvCache` tests |
| `openelm` heads, `falcon-h1`/`plamo2`/`rwkv6`/`rwkv7` HF norms | `7f0a552`, `f2bc25d`, `7003a00` | SM75 `closure-recheck`: `33/34 OK`, `1/34 CPU_ONLY_OK` (`plamo2`) |
| `ZwaanBlockQ4_Kx8` & `Q4_0x8` SIMD + Wave B dense/MoE proof | `5031112`, `0454c16`, `53677cf`, `7003a00`, `07936c7` | `Q4_Kx8` bit-exact `77e4d280e5e8412f`; `Q4_0x8` `493.87` vs `pr33386` `323.28 GF` (`1.53x`), dense CPU `100%` bit-exact, unmod MoE `olmoe_q40` `134.59/49.62` & `132.46/57.41` |
| **`zwaan_qwen2_layer_major.cpp` scalar `arch.n_head`** | **`9b03439`** | **RESOLVED (Wave A2):** replaced all 4 sites (`415,425,462,473`) with `const int64_t nh_l = arch.head_at(il);` (verified by verifier `#202`) |
| **`tests/test_validation_runner.py` pytest 3-file leak** | **`803dbf8`** | **RESOLVED (Wave A3):** guarded fake `colab` mocks + `cwd=tmp_path` (`pytest 262 passed, 24 skipped, 4 subtests passed in 17.49s`, **`0` leaked files**) |
| **`z10f-security-licensing-audit.md:26` cosmetic `1091/1091`** | **`803dbf8`** | **RESOLVED (Wave A3):** updated to `1129/1129` |
| **`RopeMode::Neox` hybrid/SSM alignment (`llama.cpp-v240`)** | **`44bf69d`** | **RESOLVED (NeoX):** aligned `falcon-h1`, `lfm2`, `lfm2moe`, `bitnet`, `plamo2` (`test_zwaan_hybrid_e2e 429/0`, `arch_hybrid_ssm 225/0`, `z4_hybrid 327/0`, verifier `#215`) |
| **`pangu-embedded` / `eagle3` cross-doc drift** | **`17301f1`, `40b4d81`, `f953b45`** | **RESOLVED (Wave A1/A4/C1):** removed `pangu-embedded` from `D-ABI-1` `UNSUPPORTED` (`VERIFIED_SYNTHETIC`) & labeled `eagle3` sidecar-only in `z10f-subsystem-abi-escalations.md` (`278L`) and `z10f-unsupported-partial-grouping.md` (`133L`) |
| `test_zwaan_z8_arch_expansion` fail-closed list & unqualified `"zero GGML patches"` docs | `3c76b81`, `a1f804a`, `65af057` | `55 PASS, 0 FAIL`; `AGENTS.md:77` accurate |
| `#60` registry coverage, `#61` `--diff-registry`, `#41` PEP 503, `#49` shard, `#18` Risk 1+2 | `ec940cf`, `f099e33`, `1f01bf4`, `718613f` | `--diff-registry` RC=0 (`0` drift at `f953b45`); owner-gated publish/exec remaining |

---

## 3. Remaining Open Debt & Minor / Out-of-Scope Notes at `f953b45`

1. **`plamo2` GPU non-finite logits + CPU `[0]*16` (`PARTIAL`):** Wave B (`07936c7`) confirmed `17301f1` `GGML_PREC_F32` + defensive `ggml_cont` did **not** fix SM75 GPU (`rc=1`, `sample_greedy failed: non-finite logits encountered during greedy sampling`), and CPU emitted `[0]*16` (`sha16=90b44c0fdcab6576`, `25.05/15.74 tok/s`). Downgraded to `cpu_x86_64: PARTIAL` at `f953b45`; pending upstream `llama.cpp-v240` checkpoint check.
2. **`falcon-h1` / `lfm2` post-NeoX real-checkpoint re-check:** `44bf69d` aligned `RopeMode::Neox` synthetically (`429/0`); real-checkpoint post-NeoX re-check recommended before `v0.1.0` (alongside `plamo2`).
3. **`gpt2` CPU/GPU divergence (upstream GGML numerics):** Confirmed by Wave B (`07936c7`) pure-GGML `GGML_OP_UNARY(GELU)` SM75 probe (`n_points=1025`, `max_abs_cpu_vs_cuda=9.665489e-04`, `cpu_vs_tanh=9.666445e-04` FP16 LUT, `cuda_vs_tanh=5.045401e-06` `tanhf`), matching `7003a00` `f16==f32` KV finding.
4. **`cargo-deny 0.19.0` path-only workspace dep `bans` false-positive:** `cargo-audit 0.22.1` exits `0` (`149` crates / `1691` advisories, `0` vulnerabilities); `cargo-deny 0.19.0` reports `bug[unresolved-workspace-dependency]` on local path-only `zwaan-core.workspace = true` (`wildcards="deny"` preserved).
5. **Raw measurement `*.json >=1000L` (non-code):** **`40`** immutable benchmark JSONs at `f953b45` (incl. `closure-recheck/real_models_result.json` `1498L` and `closure-pr33386-dense-val/wave_b_result.json` `1161L`; excluded from `<1000L` code ceiling).
6. **Interim `pr33386` CPU patch (`D-04`):** `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (`11` workflow + `1` script apply lines across `6` workflows + `scripts/build_backend.sh:162` + `MANIFEST.in:16`) is now **`REMOVAL_CANDIDATE` across BOTH MoE and dense CPU `Q4_0`/`Q4_K`** after Wave B (`07936c7`). Removal plan drafted at `docs/plans/z10f-pr33386-removal-plan.md` (`83L`, `803dbf8`); patch kept `INTERIM_RETAINED` until owner approves removal PR.
7. **Legacy `ARGUS` surface (`#43`):** Active `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT`/CLI help strings and G5-gated `argus_cache/csrc/**`, `argus.patch`, `argus_abi_compat.cpp`, `llama_ref_*` await `#43` deprecation/approval; permanent negative guards & `"ARGETRC\0"` binary magic MUST stay.
8. **Maintainer / HW-gated backlog:** `n_tensor_overrides` & `adaptive_mtp` fail-closed (`zwaan_native_abi_lifecycle.cpp:348-351,530`), `DEFAULT_KV_CACHE_TYPE="q4_0"` schema-v3 (`#68`), unsigned tags (`0/32`), `actions/attest-build-provenance` on Win/macOS release workflows, ruleset `29885886` split, `#18`/`#31`/`#35`/`#36`/`#41`/`#43`/`#49`/`#50`, and local RTX 3050 Ti cooling maintenance.
