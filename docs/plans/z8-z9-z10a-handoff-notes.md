# Z8 -> Z9 -> Z10a Handoff Notes (Wave 1 Skeleton)

> **Status:** `DRAFT SKELETON` (`2026-12-26`, `sprint/z8-inventory` @ base `6c909ff7`)
> **Finalization:** Populate exact commit SHAs, measured parity numbers, and remaining gaps after Z8 Wave 1 (`inventory`, `tokenizer`, `format`, `arch`) validation and integration complete.

## 1. Z8 Wave 1 Artifacts & Pending Merge Inputs

| Worker / Branch | Key Deliverables | Integration Notes |
| --- | --- | --- |
| `inventory` (`sprint/z8-inventory`) | `z8-capability-matrix.md`, `z8-format-quant-contract.md`, `compatibility-expansion-policy.md`, `scratch/z8-results/inventory/models_inventory.json` | Docs-only; zero `CMakeLists.txt` / ABI edits. |
| `tokenizer` (`sprint/z8-tokenizer`) | `zwaan_tokenizer.cpp` split + `zwaan_tokenizer_pretok.cpp` + `zwaan_tokenizer_spm.cpp` + `zwaan_chat_template.cpp`, `test_zwaan_z8_tokenizer.cpp` | `cmake_patch.txt` pending integration into `engine/CMakeLists.txt` (owned by `z9`). |
| `format` (`sprint/z8-format`) | `zwaan_gguf_loader.cpp` split + `zwaan_gguf_shards.cpp` + `zwaan_quant_caps.{h,cpp}`, empirical `MXFP4`/`TQ*`/`IQ*` probe, `test_zwaan_z8_format_quant.cpp` | `cmake_patch.txt` pending; updates `z8-format-quant-contract.md` §3/§5 after probe. |
| `arch` (`sprint/z8-arch`) | `zwaan_arch_desc.cpp` split + `zwaan_arch_dense_moe_desc.cpp` + `zwaan_arch_mla.cpp`, `#52` `prune_shared`, `#28`/`#96` G4 MoE C ABI wiring, `phi3`/`mistral3`/`openai-moe`/`deepseek2` | `cmake_patch.txt` + optional `zwaan_qwen2_eval_patch.txt` pending; preserve `47/47` `T zwaan_*` exports. |

## 2. Handoff to Z9 (Multi-GPU, Distributed & `#31` Persistent State)

- **`#31` Persistent KV & hybrid-state manifest (unblocked after Z8 hybrid/state stabilization):**
  - Bind manifest identity to Z7.2 `verified_model_sha256` vs `sampled_fingerprint` (`4081a82` — never cross-instance reuse on sampled fingerprints).
  - Record exact weight quant, per-layer KV dtype (post-Z6.4 promotion), `compat_digest`, `RecurrentStateStore` schema, tokenizer identity, and lossless-vs-lossy flag (`#32`).
- **`engine/CMakeLists.txt` consolidation:** Apply additive `cmake_patch.txt` snippets from `tokenizer`, `format`, and `arch` without introducing `libllama`/`libgomp` linkage.
- **G4 MoE C ABI (`#28`/`#96`):** Confirm `zwaan_native_abi_lifecycle.cpp` wiring preserves `47/47` frozen exports before multi-GPU/distributed MoE layers build on top.

## 3. Handoff to Z10a (Architecture Intelligence & Consolidation)

- **File-size watchlist status (check after Z8 merges):**
  - `engine/src/zwaan_qwen2_lifecycle_seq.cpp` (`992L` — **not** split in Wave 1; split before adding hybrid state paths per `#27`).
  - `engine/src/zwaan_gguf_loader.cpp` (`966L` -> split in `sprint/z8-format`).
  - `engine/src/zwaan_arch_desc.cpp` (`929L` -> split in `sprint/z8-arch`).
  - `engine/src/zwaan_tokenizer.cpp` (`834L` -> split in `sprint/z8-tokenizer`).
- **Capability / algorithm inventory seeds:** `z8-capability-matrix.md` and `z8-format-quant-contract.md` establish canonical per-layer/per-dtype truth for Z10.0–Z10.1 audits.
- **External HW / `z77` items:**
  - `#28` real `Qwen4-35B-A3B` `pp=2080 > 2048` QSA needle retrieval (`>=48 GB` RAM host).
  - `#26` real `Gemma-4-E4B`/`26B` & `Qwen4` on `SM75`/T4; `#96` `@Alias4D` Windows `v0.1.0-beta.5` confirmation.
  - `#60` `.github/workflows/compatibility-discovery.yml` + `docs/roadmap/*` / `AGENTS.md` cross-links (`z77`).
  - `#43` G5 retirement of `argus_cache/csrc/`, `integrations/llama.cpp/`, `llama_ref_*` only after independent oracles replace CI reference jobs.
