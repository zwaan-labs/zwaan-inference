# Z8 Model & Format Expansion — Morning Executive & Technical Handoff

> **ARCHIVED SPRINT HANDOFF (Historical Snapshot).** Z8 integrated in PR `#113`; current baseline is `e5c3b3f`. See [`docs/plans/z10f-documentation-audit.md`](z10f-documentation-audit.md) and [`docs/guides/matrices-and-limitations.md`](../guides/matrices-and-limitations.md).

> **Date:** `2026-12-26` (overnight autonomous run)
> **Branch:** `sprint/z8-integrated` (base `6c909ff7f98e293c7ae020b31b5ac0ac7cdaf79b`; root repo `faz0/engine-pivot` untouched)
> **Verdict:** **`CONDITIONAL GO`** (PR-ready for `z77` integration queue — **NO** main merge, push, release, tag, ABI change, or issue closure executed)
> **Worktree:** `scratch/wt-zwaan-z8-integrated` | **Checkpoint:** `scratch/z8-results/CHECKPOINT_MANIFEST.json`

## 1. Conditions on `CONDITIONAL GO`

1. `z77` sequences `z9` (`engine/CMakeLists.txt` `+4L`, `2b58537`) first, then applies `scratch/z8-results/consolidated_cmake_patch.txt` (`engine/CMakeLists.txt`, `tests/cpp/CMakeLists.txt`, `.github/workflows/ci.yml:291` `EC_PROD_SRCS`) and runs full CI.
2. Keep `Q4_0` KV strictly **`EXPERIMENTAL` and off default** (measured `+665.685 PPL` / `KL=3.7120` / `Top-1=1/9` collapse on `qwen2.5-q4_k_m`).
3. Keep `phi3`/`phimoe`/`mistral3`/`openai-moe`/`deepseek2` MLA and `MXFP4`/`TQ*`/`t5` UGM strictly labeled **`VERIFIED_SYNTHETIC` / `Not Physically Tested`** until real released GGUF checkpoints are tested.
4. Keep `MXFP4` fail-closed in `zwaan_arch_desc` until `ggml_mul_mat_id` and a real `MXFP4` checkpoint are verified.
5. Respect `NOT_RUN` hardware disclosures (`Qwen4-35B pp>2048` requires `>=48 GB` RAM; SM75 Z8, Metal, ROCm, Vulkan, local CUDA 12.8 unexecuted).

## 2. Linear PR-Ready Commit Stack (`6c909ff7..sprint/z8-integrated`)

- `fda6a81` `refactor(gguf): split loader into loader and shards modules (<750L)`
- `169dd85` `refactor(arch): split zwaan_arch_desc.cpp into core + dense/moe validator`
- `16227ee` `docs(z8): add 15-dimension capability matrix and local GGUF inventory`
- `7d4f9ee` `docs(z8): add Z8.2 format, quantization, and conversion contract`
- `65ef02b` `docs(z8): add #60 compatibility expansion policy and handoff skeleton`
- `8e83a98` `docs(z8): clarify GGUF alignment padding and on-disk dtype coverage`
- `65e5c5f` `feat(gemma4): prune non-output rows before shared KV layers (#52)`
- `430cc41` `feat(abi): wire n_cpu_moe and P3 layer-major prefill for MoE (#28, #96)`
- `f6d5cfc` `feat(quant): add capability matrix, KV policy, and anti-amplification guards`
- `2329d1f` `fix(gguf): harden v1/split validation, imatrix metadata, and Z8.2 tests`
- `1b52350` `feat(tokenizer): modularize pre-tokenizers, SPM/UGM, and chat templates`
- `3a581b5` `test(tokenizer): add Z8.3 parity, chat template, and fail-closed suite`
- `a97ed7e` `feat(arch): add phi3/phimoe, mistral3/RoPE scaling, gpt-oss, and deepseek2 MLA`
- `11e5292` `test(arch): add Z8.1 expansion, prune_shared, and MoE C ABI suite`
- `240f93c` `feat(validation): add Z8.4 metrics runner, #61 matrix harness, and real-model report`
- *(final docs commit on top — see `git log -1`)*

## 3. Capability Highlights & Real vs Synthetic Separation

- **Real-model verified (`22` matrix cells, `scratch/models/`):**
  - **Tokenizer (`52/52` exact enc/dec/dec_rm/stream, `0` EOG/CONTROL diffs vs `1579b02`):** ALL 9 local models incl. **`gemma-3-270m` SentencePiece**, `SmolLM2-135M` (`<reponame>` FIM-EOG fixed), `olmoe-1b-7b`, `Qwen3-0.6B`, `Qwen3.5-0.8B`, `Qwen4-35B-s1`, `gemma-4-{E4B,26B}`, `qwen2.5-0.5b` (English, Turkish, CJK, emoji, `<think>`, `<tool_call>`).
  - **Exact `KL=0.0`, `cos=1.0`, `P1–P4` `4/4` on SM86:** `qwen2.5` `FP16`/`Q4_0` (`313.8–326.7` vs `290.7–299.4 t/s`)/`Q4_K_M` (`278.1–284.0` vs `246.8–264.0 t/s`), `SmolLM2-135M`, `Qwen3-0.6B` (`239.4–285.6` vs `223.7–263.0 t/s`), `Qwen3.5-0.8B` (`162.2–166.3` vs `193.4–196.5 t/s`).
  - **`gemma-3-270m` SM86 (SPM):** `KL=2.18e-4`, `Top-1=9/9`, `403.2–440.1` vs `330.4–356.6 t/s` (`+20–26%`), `P1–P3` exact / `P4 fdiv=150`.
  - **`#52` `gemma-4-E4B` `prune_shared`:** scalar x64 `pruned_vs_full = 0.000e+00`, SM86 `ngl=8` `KL=4.05e-3`, `cos=0.9981`, `Top-1=4/4`.
  - **`#28/#96` `olmoe-1b-7b-q2_k` C ABI MoE + `P3`:** CPU `42.98 t/s`, SM86 P3 `198.77` pp / `192.14` dec `t/s` (`KL=0.0114`, `5/5`).
  - **`gemma-4-26B` CPU smoke (`pp=32`):** `load=945.1 ms` vs `56.5 s` oracle, `RSS=7875 MiB`, `Top-1=4/4`.
  - **GGUF hardening:** `18/18` GGUF v3 files (`tail=0`), `imatrix` extracted, `3`-shard `Qwen4-35B` header-only check (`mapped_bytes=0`, `882` tensors).
- **Synthetic-only (`13` cells — `Not Physically Tested`):** `phi3` (LongRoPE short/long), `phimoe`, `mistral3` (linear/YaRN + MoE), `openai-moe` (non-MXFP4, STD+FA), `deepseek2` MLA (grouped MoE + lite), `MXFP4` (`mul_mat`/`get_rows` CPU+SM86), `TQ1_0`/`TQ2_0` (CPU-only), `t5` UGM, `llama-bpe`/`deepseek-*`/`tekken*`/`glm4` pre-tokenizers.
- **Experimental (`1` cell):** `qwen2.5-q4_k_m` `Q4_0` KV (`PPL 774.173`, `dPPL +665.685`, `KL=3.7120`, `Top-1=1/9`).
- **Unsupported / Fail-closed (`10/10 PASS`):** `corrupt_gguf`, `mamba`, `NVFP4`/`F8_E4M3` non-scaled, `Q4_0` KV without opt-in (`zwaan_quant_caps`), `n_tensor_overrides`, `adaptive_mtp`, `Q4_0` KV non-FA, `normalizer.nfc=true`, arbitrary Jinja.
- **`NOT_RUN` (`10` items):** `Qwen4-35B pp>2048` (`HARDWARE_BLOCKED >=48 GB RAM`), Colab T4 `SM75` Z8 integrated, Apple Metal, AMD ROCm/HIP, Vulkan, local CUDA `12.8`, real GGUFs for `deepseek2`/`gpt-oss`/`phi3`/`phimoe`/`mistral3`.

## 4. Verification, ABI & Provenance

- **C ABI:** `47/47` exact `T zwaan_*` match vs `docs/measurements/z6-final-report/provenance/abi_symbols_47.txt`.
- **Linkage (`readelf -d`):** `ZERO_LIBLLAMA_ZERO_LIBGOMP` on `libzwaan_native_{core,runtime,engine}.so.1.0.0`, `z8_eval_metrics`, and all `8` native test binaries (`libllama.so.1` strictly isolated to oracle validation binaries).
- **Suites:** `1,531 PASS, 0 FAIL` across 7 numeric suites + `test_zwaan_c99_abi` PASS; `pytest` hygiene `41 passed`; `py_compile` OK.
- **Sanitizers:** `ASan+UBSan+LSan` PASS on `format` (`234/0`, loader, `88/0`), `tokenizer` (`321/0`, `257/0`, `g3_m5`), `arch` (`77/0` synthetic); host `/opt/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode=1` on `test_zwaan_z8_arch_expansion` (CUDA0 synthetic) **`86 PASS, 0 FAIL, 0 errors`**.
- **Checksums:** `docs/measurements/z8-validation-report/SHA256SUMS.txt` verified `6/6` OK (`first_load_no_cache_drop` / `warm_no_cache_drop` — zero `sudo` cache drops).
- **Artifacts:** [`z8-capability-matrix.md`](../architecture/z8-capability-matrix.md) · [`z8-format-quant-contract.md`](../architecture/z8-format-quant-contract.md) · [`compatibility-expansion-policy.md`](../architecture/compatibility-expansion-policy.md) · [`REPORT.md`](../measurements/z8-validation-report/REPORT.md) · [`z8-z9-z10a-handoff-notes.md`](z8-z9-z10a-handoff-notes.md).

## 5. Pending User-Approval Decisions

1. **Merge `sprint/z8-integrated` into `main`** (after `z77` sequences `z9` + applies `consolidated_cmake_patch.txt` and CI passes).
2. **Remote git push / release / tag** (none executed).
3. **GitHub issue updates/closures** (`#26, #27, #28, #32, #37, #51–#55, #59–#61, #96` — untouched).
4. **External hardware gates:** `>=48 GB` RAM host for `Qwen4-35B pp=2080` (`#28`); Colab T4 `SM75` Z8 run; real GGUFs for `phi3`/`mistral3`/`gpt-oss`/`deepseek2`.
5. **Maintainer policy decision (`Z10B-40`):** reconcile pre-existing CI `engine/patches/ggml-cpu-q40-repack-pr33386.patch` wording vs "zero GGML patches" docs (Z8 added zero GGML patches).
6. **`#60` Phase B workflow & roadmap links:** approve `z77` adding `.github/workflows/compatibility-discovery.yml` and links in `docs/roadmap/*` + `AGENTS.md`.
