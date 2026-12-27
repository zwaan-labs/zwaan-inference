# Z8 -> Z9 -> Z10a -> Z7.7 Final Handoff Notes

> **ARCHIVED SPRINT HANDOFF (Historical Snapshot).** Superseded by Z10-B/Z10-F integration (`e5c3b3f`). See [`docs/plans/z10f-documentation-audit.md`](z10f-documentation-audit.md).

> **Status:** `FINAL` (`2026-12-26`, `sprint/z8-integrated`, base `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b`)
> **Verdict:** **`CONDITIONAL GO`** (PR-ready pending `z77` CMake/CI reconciliation and user merge approval; zero main merge, push, release, or ABI change).

## 1. Z8 Integrated Tracks (All Independently Verified)

| Track | Source Branch & SHA | Key Deliverables | Independent Verification |
| --- | --- | --- | --- |
| `inventory` | `sprint/z8-inventory @ 3eb5cfd8` | `z8-capability-matrix.md`, `z8-format-quant-contract.md`, `compatibility-expansion-policy.md`, `models_inventory.json` (`18/18` GGUF v3) | `verifier` #13 `APPROVED` |
| `format` | `sprint/z8-format @ e94a3ea9` | Split `zwaan_gguf_loader.cpp` (`371L`) + `zwaan_gguf_shards.cpp` (`683L`), `zwaan_quant_caps.{h,cpp}`, `imatrix` extraction, `MXFP4`/`NVFP4`/`F8_E4M3`/`TQ*` probe, `test_zwaan_z8_format_quant.cpp` | `verifier` #17 `APPROVED` (`ASan+UBSan+LSan` `234/0`, loader PASS, `88/0`) |
| `tokenizer` | `sprint/z8-tokenizer @ bc392495` | Split tokenizer (`712L`) + `pretok` (`722L`) + `spm` (`579L`) + `chat_template` (`375L`), `test_zwaan_z8_tokenizer.cpp` | `verifier` #20 `APPROVED` (`ASan+UBSan+LSan` `321/0`, `257/0`, oracle `2026/0`) |
| `arch` | `sprint/z8-arch @ 87f5345d` | Split `zwaan_arch_desc.cpp`, `#52` `prune_shared`, `#28/#96` MoE C ABI (`n_cpu_moe`+`P3`), `phi3`/`phimoe`/`mistral3`/`openai-moe`/`deepseek2` MLA, `test_zwaan_z8_arch_expansion.cpp` | `verifier` #27 `APPROVED` (`126/0`, Z4/Z7.2/C99 PASS, `ASan+UBSan` `77/0`, `ABI_47_EXACT_MATCH`) |
| `validator` | `sprint/z8-validation @ 240f93cf` | `tools/validation/z8_eval_metrics.cpp` (`858L`), `tools/validation/z8_model_matrix_harness.py` (`846L`), `docs/measurements/z8-validation-report/` | `verifier` #33 `APPROVED` (`1,531/0` + C99, `6/6` SHA256, `41` pytest) |
| Host memcheck | `sprint/z8-integrated` | `/opt/cuda/bin/compute-sanitizer --tool memcheck` on `test_zwaan_z8_arch_expansion` (CUDA0 synthetic) | `86 PASS, 0 FAIL, 0 errors` |

## 2. Reconciliation Items for Global Integrator (`z77`)

- **Consolidated CMake & CI patch:** `scratch/z8-results/consolidated_cmake_patch.txt` (exact additive lines for `engine/CMakeLists.txt` — sequence after `z9` commit `2b58537` per `z9-to-z8-cmake-001-reply.json` — plus `tests/cpp/CMakeLists.txt` [untouched by `z9`] and `.github/workflows/ci.yml:291` `EC_PROD_SRCS`).
- **`#60` Phase B follow-up (outside Z8 claimed scope):** add weekly read-only `.github/workflows/compatibility-discovery.yml`, link `docs/architecture/compatibility-expansion-policy.md` from `docs/roadmap/*` and `AGENTS.md`.
- **Invariants preserved:** `47/47` frozen `T zwaan_*` C ABI symbols, `ZERO_LIBLLAMA_ZERO_LIBGOMP` on `libzwaan_native_{core,runtime,engine}.so` + `z8_eval_metrics` + all 8 native test binaries, zero `Co-Authored-By` trailers, zero edits to frozen/Z7.7 paths.

## 3. Compatibility Notes for Z9 (Reply to `z9-to-z8-moe-contract-handoff.json`)

- **`Z9-DEP-Z8-MOE` (`#28`, `#96`):** `n_cpu_moe >= 0` and `ZWAAN_PREFILL_MODE_LAYER_MAJOR_P3` are **now wired** in `engine/src/zwaan_native_abi_lifecycle.cpp` (`0` new ABI symbols; verified on real `olmoe-1b-7b-q2_k` CPU + SM86 P3 `198.77`/`192.14 t/s`). `n_tensor_overrides` and `adaptive_mtp` remain fail-closed (`ZWAAN_STATUS_UNSUPPORTED`). `zwaand` MoE HTTP E2E and `PagedKvCache` MoE expansion remain future verification items before multi-GPU expert parallelism behind `zwaand`.
- **`Z9-DEP-Z8-PERSISTENT-KV` (`#26`, `#27`, `#31`):** `RFC-Z9-ABI-03` **stays DEFERRED** until real-model checkpoints stabilize MLA (`deepseek2`), `phi3`/`phimoe`, `mistral3`, and `openai-moe` layouts. Persistent manifests must serialize: `verified_model_sha256` (never `sampled-fp-v1`), `tokenizer_sha256`, `arch_kind`, per-layer `kv_dtype_k/v`, `block_size`, `compat_digest`, `RecurrentStateStore` schema, and lossless-vs-lossy flag (`#32`).
- **`Z9-DEP-Z8-MODEL-IDENTITY`:** Z8 preserves strict separation between `verified_model_sha256` and `sampled-fp-v1` + per-instance `instance_scoped_id` (`4081a82`), matching Z9's 8-field `ModelIdentity`.
- **Chat template & tokenizer contract:** Multi-node/distributed serving can rely on `52/52` parity across all 9 local models; reject unsupported `normalizer.nfc=true` and arbitrary Jinja overrides fail-closed.

## 4. Optimization & Audit Candidates for Z10-A

1. **`Qwen3.5-0.8B` SM86 decode gap (`~15–17%`):** sustained decode `162.2–166.3 tok/s` vs `1579b02` `193.4–196.5 tok/s` despite `KL=0.0` and `4/4` exact `P1–P4` — prime DeltaNet/hybrid kernel & launch-overhead target.
2. **Tiny-prompt prefill TTFT overhead:** `P2`/`P3` `8–14 ms` vs `1579b02` `3–4 ms` (per-call launch/setup overhead).
3. **`engine/src/zwaan_qwen2_runner.cpp:263` mixed-KV mismatch (CONFIRMED read-only):** passes `cfg_.enable_mixed_kv_dtype && !cfg_.paged_kv` vs unconditional `hd>256` `F16` promotion in `zwaan_qwen2_create.cpp:146` and `zwaan_paged_kv_caps.cpp:81` (align in Z10/Z7.7).
4. **Watchlist remaining:** `engine/src/zwaan_qwen2_lifecycle_seq.cpp` (`992L`, untouched in Z8) — split before adding hybrid/recurrent state paths. (`zwaan_gguf_loader.cpp`, `zwaan_arch_desc.cpp`, and `zwaan_tokenizer.cpp` were all split cleanly `<750L` in Z8!)
5. **Chat-template parity nit:** `qwen2.5`/`SmolLM2` inject embedded default system prompt (matching HF Jinja, omitted by `1579b02`); `olmoe` emits trailing `\n` after `<|assistant|>`.
6. **Pre-existing GGML patch contradiction (`Z10B-40` acknowledged):** Z8 added zero GGML patches, and verified `scratch/z66-results/ggml-base` untouched; maintainer policy decision remains open regarding pre-existing `engine/patches/ggml-cpu-q40-repack-pr33386.patch` in CI/release workflows.
7. **External / absent hardware:** `#28` real `Qwen4-35B-A3B` `pp=2080 > 2048` (`>=48 GB` RAM host), `MXFP4` `ggml_mul_mat_id` + real checkpoints (`phi3`/`phimoe`/`mistral3`/`gpt-oss`/`deepseek2`), Colab T4 `SM75` Z8 integrated build, Metal/ROCm/Vulkan, local CUDA `12.8`.
