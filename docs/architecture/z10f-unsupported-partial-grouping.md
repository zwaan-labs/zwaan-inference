# Z10-Final `PARTIAL` & `UNSUPPORTED` Architecture Grouping (`2/2`)

> **Source of truth:** `docs/architecture/compatibility-registry.json` (`baseline_commit: 0f5fc9d81063004ca28bd060529245e03fd58dbb`, `159` total architectures: **`45 VERIFIED_REAL_MODEL`**, **`112 VERIFIED_SYNTHETIC`**, **`2 PARTIAL`**, **`0 UNSUPPORTED`**).
> **Enforced by:** `tests/test_compatibility_registry.py::test_unsupported_partial_grouping_matches_registry` (`2/2` exact set, status, and partition parity).
> **Substrate & ABI state at `0f5fc9d`:** unmodified GGML `1579b02` (`0` patches; `pr33386` removed in `f43162f`), **`47/47` core ABI** (`include/zwaan_engine.h`) + **`57/57` additive ext ABI** (`zwaan_encode.h:8`, `zwaan_encdec.h:10`, `zwaan_diffusion.h:8`, `zwaan_mm.h:11`, `zwaan_spec.h:20`), Engram/async-IO joint 3-tier budgeter (`6b9ba72`), and heterogeneous `ExpertCache` (`06ec6c2`, `8045408`, `63e1fc6`).

---

## Summary Tally

- **`PARTIAL`:** `2`
- **`UNSUPPORTED`:** `0`
- **Total non-complete entries accounted for:** **`2 / 2`** (zero omissions, zero duplicates across all three partitions)
- **Graduated since `44bf69d` (`61 -> 2`):**
  - **`+11` `VERIFIED_REAL_MODEL` (Colab Tesla T4 SM75, `COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`):** `bert` (`bge-small`), `nomic-bert` (`nomic-embed-text-v1.5`), `jina-bert-v2` (`jina-embeddings-v2-small-en`), `modern-bert` (`ChrisGVE/gte-modernbert-base-Q8_0-GGUF`, CPU-vs-GPU cosine `0.99276699`), `gemma-embedding` (`embeddinggemma-300m`), `t5` (`flan-t5-small`), `qwen2vl` (`Qwen2-VL-2B-Instruct`, `admission_rej_rc=5`, `media_tokens=400`), `bitnet` (CPU `I2_S->TQ2_0` `16.37 dec / 32.75 pp`, GPU fail-closed as designed), `mobilellm` (`MobileLLM-R1-360M`), `lfm3` (`LFM3-1.7B`), `qwen4exp` (`Qwen4-35B-A3B` + real `blk.40` `NativeMtpDrafter` `15/15 rc=0`, default-OFF opt-in).
  - **`+48` `VERIFIED_SYNTHETIC`:** `13` ZERO-ABI (`6f3971b`), `7` D-SUB-4 (`d14b1f0`), `12` extension ABI (`8630bb3`), `15` multimodal sidecar (`5491132`), `1` speculative sidecar (`gemma4-assistant`, `f936dd1`; `dflash2` & `eagle3` drafters also `VERIFIED_SYNTHETIC` — `unsloth` `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` cleanly fails closed identically in `probe()` & `load()` with `"missing DFlash2 tensor: enc_output_norm.weight"`).

---

## Dimension 1 — Shared Missing Primitives (`2 + 0 = 2`)

| Group | Primitive / Blocker | `PARTIAL` | `UNSUPPORTED` | Total |
| --- | --- | ---: | ---: | ---: |
| `P11` | Existing runner / HW-blocked / upstream checkpoint defect | 2 | 0 | 2 |
| **Sum** | | **2** | **0** | **2** |

---

## Dimension 2 — C ABI Requirements (`2 + 0 = 2`)

| Bucket | Requirement | `PARTIAL` | `UNSUPPORTED` | Total |
| --- | --- | ---: | ---: | ---: |
| `ZERO-ABI` | Zero C ABI v1/ext change (HW/thermal or valid checkpoint needed) | 2 | 0 | 2 |
| **Sum** | | **2** | **0** | **2** |

---

## Dimension 3 — Subsystem Dependencies (`2 + 0 = 2`)

| Subsystem | Required Runtime / Substrate Work | `PARTIAL` | `UNSUPPORTED` | Total |
| --- | --- | ---: | ---: | ---: |
| `Qwen2Runner-HW` | Existing `Qwen2Runner` + cooling-cleared SM86 / SM75 or valid non-degenerate real GGUF | 2 | 0 | 2 |
| **Sum** | | **2** | **0** | **2** |

---

## Canonical 2-Architecture Mapping (`2 PARTIAL` + `0 UNSUPPORTED`)

| ID | Status | Dim 1 | Dim 2 | Dim 3 | Key Blocker / Note |
| --- | --- | --- | --- | --- | --- |
| `gemma4-moe` | `PARTIAL` | `P11` | `ZERO-ABI` | `Qwen2Runner-HW` | CPU real OK; SM86 `cos=0.988668`; SM75 real untested; Stage 4 95°C thermal abort |
| `plamo2` | `PARTIAL` | `P11` | `ZERO-ABI` | `Qwen2Runner-HW` | Native `plamo2` tokenizer PASS (`8630bb3`); `mmnga/plamo-2-1b-gguf` (`Q4_0`/`Q8_0`) fails identically in unmodified `llama.cpp 1579b02` (`nonfinite=100,000/100,000` / `[0]*16`) |
