# Z10-Final Whole-Repository Technical Debt & Consistency Audit

- **Evaluated tree:** `sprint/z10f-inventory` synced to `sprint/z10f-integrated` @ `65af0573717dafb582442a9cd17ddd1931d7e572` (`origin/main` `b9894d9c72d5bb536492a3b91015d87205f4bf1c`)
- **Mode:** Read-only audit (`0` source, test, patch, or historical measurement edits)
- **Hard invariants at `65af057`:** `47/47` frozen C99 ABI (`ZWAAN_ENGINE_ABI_VERSION = 1u`, `0` missing in Python), **`0` code/doc files `>=1000L`**, `docs/measurements/**` and `integrations/llama.cpp/argus.patch` untouched.

---

## 1. File-Size Census at `65af057`

| Bucket | Count | Notes |
| --- | ---: | --- |
| Code / header / script / test / doc **`>=1000L`** | **`0`** | Down from `6` at `b9894d9c` and `2` at `e5c3b3f` (`0e3a4e3` split `v240_cross_vendor.rs` & `z3_scheduler_suite.rs`) |
| Code / doc **`950–999L`** (critical watchlist) | **`12`** | `serving_ext.rs` (`984L`), `z8_model_matrix_harness.py` (`982L`), `controller.rs` (`979L`), `policy.rs` (`976L`), `placement.rs` (`976L`), `z7_scheduler_adaptive.rs` (`971L`), `z9_distributed_foundations.rs` (`966L`), `colab_z10b_worker.py` (`961L`), `z9_external_hw_kit.py` (`958L`), `planner/mod.rs` (`954L`), `inprocess.rs` (`952L`), `z7_serving_integration.rs` (`950L`) |
| Code / doc **`800–949L`** | **`50`** | Includes `zwaan_qwen2_eval.cpp`, `zwaan_moe_split_hybrid.cpp`, `test_zwaan_z8_arch_expansion.cpp` (`828L`) |
| Raw measurement / lock / patch **`>=1000L`** (non-code) | **`33`** | `argus.patch` (`5639L`), `Cargo.lock` (`1466L`), `30` historical `docs/measurements/**` JSONs, plus **`docs/measurements/z10f-colab-sm75/closure-recheck/real_models_result.json` (`1498L`, raw measurement JSON, non-code)** |

---

## 2. Remediated Debt Items (`b9894d9c -> 65af057`)

| Debt Item | Fixed By | Verified Evidence |
| --- | --- | --- |
| `CODE/TEST >=1000L` (`6 -> 0`) | `04ccf3a`, `3830179`, `0e3a4e3` | `0` code/doc files `>=1000L` at `65af057` |
| Rust `unsafe` missing `// SAFETY:` comments (`102/114`) | `5031112` | `114`+`9` `// SAFETY:` comments + `#![deny(clippy::undocumented_unsafe_blocks)]` |
| `nightly.yml` ASan/UBSan paged KV link break | `fa5018e` | `test_paged_kv_asan` `302/0` clean under ASan/LSan/UBSan |
| `ci.yml` `EC_PROD_SRCS` stale source list | `fa5018e` | Synced with Z10-Final `.cpp` files |
| `windows-ci.yml` `pr33386` parity gap | `1f01bf4` | Aligned with `release-windows.yml` / `macos-ci.yml` |
| Docker root/remote/ignore hardening & CPU smoke | `90dd94a`, `1f01bf4`, `fa5018e` | Non-root `USER zwaan`, loopback `127.0.0.1:8090`, `.dockerignore`, `Dockerfile.manylinux-cuda128` draft (`#50`) |
| `zwaan/native.py` missing `import os` & `PagedKvParams` re-export | `9e5c69e`, `90dd94a` | Regression tests in `tests/test_import_hygiene.py` |
| Root `LICENSES/` for upstream `reuse lint` | `9e5c69e` | `LICENSES/{Apache-2.0,MIT}.txt` + `verify_provenance.py` `7/7 PASS` |
| `Z10B-09` (`runner.cpp:259`), `#14` SSE `content+text`, `Z10B-31`, `Z10B-07`/`17`, `Z10B-28` partial | `0e3a4e3`, `5031112`, `eab2490` | Loopback `zwaand` MoE HTTP E2E + hetero MoE `PagedKvCache` tests |
| `openelm` per-layer heads, `falcon-h1`/`plamo2`/`rwkv6`/`rwkv7` HF norms | `7f0a552`, `f2bc25d`, `7003a00` | SM75 `closure-recheck`: `openelm`, `falcon_h1`, `rwkv6`, `rwkv7` flipped `FAIL -> OK` (`33/34 OK`, `1/34 CPU_ONLY_OK`) |
| `ZwaanBlockQ4_Kx8` SIMD perf & overflow guard | `5031112`, `0454c16`, `53677cf`, `7003a00` | Bit-exact `77e4d280e5e8412f`; `no_ec 104.89/42.14` (`+65.2%/+32.4%`), `ec256 108.18/42.43` (`+67.7%/+40.6%`), beating `ggml_repack` & `pr33386` |
| `test_zwaan_z8_arch_expansion` stale fail-closed list | `65af057` | **`55 PASS, 0 FAIL`** (`nemotron-h` & genuinely unsupported archs preserved) |
| `6` unqualified `"zero GGML patches"` docs & stale `Z4.1b`/`Z8.1`/`repository.json`/`engine/types.rs` | `3c76b81`, `a1f804a`, `9e5c69e`, `0e3a4e3` | Verified cleared |
| `#60` registry coverage & `#61` `--diff-registry` | `f099e33`, `1f01bf4`, `718613f` | `compatibility-registry.json` (`34/64/10/51`) + deterministic drift check |
| `#41` PEP 503 index tool, `#49` sharded CUDA draft, `#18` Risk 1+2 | `ec940cf`, `1f01bf4` | Owner-gated execution/publish remaining |

---

## 3. Remaining Open Debt & Minor / Out-of-Scope Notes at `65af057`

1. **`zwaan_qwen2_layer_major.cpp:414,424,461` scalar `arch.n_head`:** Minor latent note; currently unreachable for dense `openelm` (only executed on layer-major MoE paths).
2. **`plamo2` GPU non-finite logits (`CPU_ONLY_OK`):** Fails closed cleanly (`g_rc=1`, `sample_greedy failed: non-finite logits encountered during greedy sampling`; CPU `c_rc=0`, `16.68/27.37 tok/s` on `mmnga/plamo-2-1b-gguf` SM75 `7003a00`). Needs root-cause investigation before promoting `plamo2` GPU support.
3. **`gpt2` CPU/GPU divergence (upstream GGML numerics):** `7003a00` `--dump-logits-topk 5` proved `f16` KV == `f32` KV identically on both CPU and GPU; token `69` shifts `>=0.96` logits (`-69.6161` GPU vs `<-70.5812` CPU), consistent with upstream `ggml-cpu/vec.h:46` `GGML_GELU_FP16` LUT vs CUDA `tanhf` F32 compounding over 12 `Q4_K_M` layers.
4. **`cargo-deny 0.19.0` path-only workspace dep `bans` false-positive:** `cargo-audit` exits `0` (`0` advisories); `cargo-deny 0.19.0` flags internal path-only workspace crate dependency under `bans`.
5. **Raw measurement JSON `>=1000L` (non-code):** `docs/measurements/z10f-colab-sm75/closure-recheck/real_models_result.json` is **`1498L`** (immutable raw benchmark artifact; excluded from code ceiling).
6. **Interim `pr33386` CPU patch (`D-04`):** `engine/patches/ggml-cpu-q40-repack-pr33386.patch` (`9` apply sites across `6` workflows + `scripts/build_backend.sh:162` + `MANIFEST.in:15`) is now a **`REMOVAL_CANDIDATE` for all MoE (`Q4_0`/`Q4_K`)** after `7003a00`; kept `INTERIM_RETAINED` solely until owner approves removal or checks dense non-MoE CPU `Q4_0` repack.
7. **Legacy `ARGUS` surface (`#43`):** Active `ARGUS_VOC_DIR`/`ARGUS_RS_GPU_OPT`/CLI help strings and G5-gated `argus_cache/csrc/**`, `argus.patch`, `argus_abi_compat.cpp`, `llama_ref_*` await `#43` deprecation/approval; permanent negative guards & `"ARGETRC\0"` binary magic MUST stay.
8. **Maintainer / HW-gated backlog:** `n_tensor_overrides` & `adaptive_mtp` fail-closed (`zwaan_native_abi_lifecycle.cpp:348,530`), `DEFAULT_KV_CACHE_TYPE="q4_0"` schema-v3 (`#68`), unsigned tags (`0/32`), `actions/attest-build-provenance` on Win/macOS release workflows, ruleset `29885886` split, `#18`/`#31`/`#35`/`#36`/`#41`/`#43`/`#49`/`#50`, and local RTX 3050 Ti cooling maintenance.
