# Z10-Final Whole-Repository Technical Debt & Consistency Audit

- **Evaluated tree:** `sprint/z10f-inventory` synced to `sprint/z10f-integrated` @ `0f5fc9d81063004ca28bd060529245e03fd58dbb` (`origin/main` `b9894d9c72d5bb536492a3b91015d87205f4bf1c`)
- **Mode:** Read-only audit (`0` source, test, patch, or historical measurement edits)
- **Hard invariants at `0f5fc9d`:** **`47/47`** frozen core C99 ABI (`include/zwaan_engine.h`, `ZWAAN_ENGINE_ABI_VERSION = 1u`), **`57/57`** additive ext C99 ABI (`zwaan_encode.h: 8`, `zwaan_encdec.h: 10`, `zwaan_diffusion.h: 8`, `zwaan_mm.h: 11`, `zwaan_spec.h: 20`), unmodified GGML `1579b02` (**`0` patches**, `pr33386` removed `f43162f`), **`0` code/doc files `>=1000L`**, **`0` tracked `scratch/` files**, `docs/measurements/**` and `integrations/llama.cpp/argus.patch` untouched.

---

## 1. File-Size Census at `0f5fc9d` (`1,355` tracked files)

| Bucket | Count | Notes |
| --- | ---: | --- |
| Code / header / script / test / doc **`>=1000L`** | **`0`** | Down from `6` at `b9894d9c` and `2` at `e5c3b3f` |
| Code / doc **`950–999L`** (critical watchlist) | **`20`** | Top: `test_zwaan_spec_ngram.cpp` (`987L`), `serving_ext.rs` (`984L`), `zwaan_moe_split_hybrid.cpp` (`984L`), `z8_model_matrix_harness.py` (`982L`), `zwaan_expert_cache_lfu.cpp` (`982L`), `controller.rs` (`979L`), `zwaan_qwen2_create.cpp` (`979L`), `inprocess.rs` (`976L`), `policy.rs` (`976L`), `placement.rs` (`976L`), `test_zwaan_moe_split_groups.cpp` (`975L`), `test_zwaan_mm_sidecar.cpp` (`974L`), `z7_scheduler_adaptive.rs` (`971L`), `zwaan_qwen2_lifecycle_seq.cpp` (`968L`), `z9_distributed_foundations.rs` (`966L`), `colab_z10b_worker.py` (`961L`), `z9_external_hw_kit.py` (`958L`), `zwaan_moe_split_prefill.cpp` (`956L`), `planner/mod.rs` (`954L`), `z7_serving_integration.rs` (`950L`) |
| Code / doc **`800–949L`** | **`65`** | Up from `53` at `f953b45` following Waves 1.5–4B additions |
| Raw measurement `*.json` **`>=1000L`** (non-code) | **`48`** | Immutable benchmark JSONs (incl. `closure-wave3b-r3-native/qwen4_t4_r3_native_result.json` `7298L`, `closure-phase-d-competitive/phase_d_result.json` `6264L`) |
| Other archival / lock / patch **`>=1000L`** (non-code) | **`2`** | `integrations/llama.cpp/argus.patch` (`5639L`), `rust/Cargo.lock` (`1466L`) |
| Tracked `scratch/` files | **`0`** | `scratch/README.md` removed in `0678a37`; `.gitignore:23` ignores `scratch/` |

---

## 2. Remediated Debt Items (`b9894d9c -> 0f5fc9d`)

| Debt Item | Fixed By | Verified Evidence |
| --- | --- | --- |
| `CODE/TEST >=1000L` (`6 -> 0`) | `04ccf3a`, `3830179`, `0e3a4e3` | `0` code/doc files `>=1000L` across `1,355` tracked files at `0f5fc9d` |
| **Interim `pr33386` CPU patch (`D-04`)** | **`f43162f`** | **RESOLVED (Wave 1.1):** `git rm` patch + `11` workflow lines + `scripts/build_backend.sh`; unmodified GGML `1579b02` (`ggml_patches=0`), Wave 3A zero regression (`olmoe_q4km` `77e4d280e5e8412f`) |
| **Tracked `scratch/README.md`** | **`0678a37`** | **RESOLVED:** `git ls-files scratch/` is empty (`0` tracked files) |
| **`plamo2` GPU non-finite + CPU `[0]*16` root cause** | **`0d9cd27`, `e440ad4`** | **CONFIRMED UPSTREAM/CHECKPOINT:** unmodified `llama.cpp 1579b02` fails identically on `mmnga/plamo-2-1b-gguf` (`Q4_0`: CPU `[0]*16`, GPU `100k` NaN; `Q8_0`: all 4 arms `100k` NaN); `8630bb3` `plamo2` tokenizer passes |
| **`gpt2` & `falcon-h1` & `lfm2` `1579b02` ref parity** | **`44bf69d`, `0d9cd27`, `e440ad4`** | **RESOLVED:** `gpt2` `1.0/0.0` `16/16` CPU+GPU; `falcon_h1` `16/16` all 4 arms; `lfm2` `16/16` CPU `1.0/0.0` & GPU `0.99985414` |
| **`#39` `6`-workload live KV-reuse probe** | **`3f53262`, `2cf0e7c`** | **RESOLVED (SM75 `qwen2_q40`):** `mig_rc=[0,0]`, `rep_vs_mig_mad=0.0`, `mig_d2h=8`, `mig_h2d=8`, `reused_full=128`, `reused_part=64`, `incompat_rc=[1,1]` |
| **`ec_slots` `-28.4%` auto-regression mystery** | **`3a10f1a`** | **RESOLVED:** A/B/A order-controlled check proved OS page-cache coldness (`majflt=10801`), warm `aba_2_0` `16.68` vs `aba_3_2048` `17.17 tok/s` (`-2.9%`) |
| **`DFlash2` Bug #1 (`probe` vs `load` mismatch)** | **`af980fc`, `0f5fc9d`** | **RESOLVED:** Both `probe()` and `load()` fail closed verbatim with `"missing DFlash2 tensor: enc_output_norm.weight"`; `AUTO` `15/15 rc=0` |
| `layer_major` `head_at(il)`, pytest 3-file leak, ASan `3/3`, `// SAFETY:` | `5031112`, `9b03439`, `803dbf8` | Verified clean across prior audits; `z10f-security-licensing-audit.md` aligned (`@consolidator` Wave 4C refreshes final counts) |
| `modernbert` (`ChrisGVE`), `flan_t5_small`, `mobilellm`, `lfm3`, 4 embedders | `07a972b`, `9509e83`, `f4e949f`, `6f8c0f4`, `e440ad4`, `2cf0e7c`, `3a10f1a` | Real SM75 CPU+GPU verified (`modernbert` cos `0.99276699`; `lfm3` `121.22` GPU; `mobilellm` `242.98` GPU) |

---

## 3. Remaining Open Debt & `[UNVERIFIED]` Notes at `0f5fc9d`

1. **Phase 2 Adaptive Speculative `[UNVERIFIED]` gaps (default-OFF `ZWAAN_SPEC_MODE_OFF`):**
   - `ablation_groups` (`repack=0`/`oo=0`/`fa=0`/`CPU ngl=0`) on real `Qwen4-35B-A3B` SM75 not reached (`max_wait_s=900`).
   - `adaptive_auto` emitted `fallback_events=0` within the `32`-token horizon (`16×2=32` confirm window after warmup) despite `4.95–6.88` vs `14.82–15.60 tok/s`.
   - `editing k=1 (blen=1, draft_len=0) pos=29` & `nl k=4 pos=1` deterministic divergences (top-`k` MoE routing sensitivity under prefill/batching).
   - `save_recurrent_snapshot` `xfer_us` dominates speculative cost (`adaptive_auto` `672–946 ms`, `ngram_force` `399–803 ms`, `native_mtp_force` `2120–2714 ms`).
2. **Real-GGUF SM75 retests pending post-fix:**
   - `qwen2vl_2b_mm`: Wave 3B crashed (`SIGABRT` in `zwaan_mm_encode_media+0xf99`); `88cbff0` fixed legacy `ffn_up/down` swap + shape validation — SM75 retest pending.
   - `bitnet_i2s`: Wave 3B passed enum-36 `I2_S` intercept then hit `ARCH_UNSUPPORTED`; `182de89` added `bitnet-b1.58` alias — SM75 retest pending.
   - `cstr/gte-modernbert-base-GGUF`: non-standard `enc.0.*` / missing `feed_forward_length` stays expected negative (standard `ChrisGVE` passes).
3. **`docs/community/outreach-tracker.md:58` stale `pr33386` reference:** Still notes `D-04 (pr33386 INTERIM_RETAINED)` after `f43162f` removal (owned by `@docs-community` in Wave 4C).
4. **`20` code/doc files in `950–999L` critical watchlist:** Notably `test_zwaan_spec_ngram.cpp` (`987L`), `serving_ext.rs` (`984L`), `zwaan_moe_split_hybrid.cpp` (`984L`), `z8_model_matrix_harness.py` (`982L`), `zwaan_expert_cache_lfu.cpp` (`982L`) — watch before adding code.
5. **`cargo-deny 0.19.0` path-only workspace dep `bans` false-positive:** `cargo-audit 0.22.1` exits `0` (`0` vulnerabilities); `cargo-deny` flags local path-only `zwaan-core.workspace = true` (`wildcards="deny"` preserved).
6. **Raw measurement `*.json >=1000L` (`48`) & archival files (`2`):** Immutable evidence JSONs and `argus.patch` (`5639L`) / `Cargo.lock` (`1466L`); excluded from `<1000L` code ceiling.
7. **Legacy `ARGUS` (`#43`) & maintainer/HW gates:** `argus_cache/csrc/**`, `argus.patch`, `argus_abi_compat.cpp`, `llama_ref_*`, `#68` `DEFAULT_KV_CACHE_TYPE="q4_0"` schema-v3, unsigned tags (`0/32`), Win/macOS attestations, ruleset `29885886` split, `#18/#31/#35/#36/#41/#43/#49/#50`, `Qwen4 pp=2080` (`#28`), local RTX 3050 Ti thermal suspension.
