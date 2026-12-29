# Zwaan Inference Z10-Final — Swarm Kapanışı ve Manuel Devir Raporu

- **Durum:** `S2_REMEDIATION_READY_FOR_DELTA_REVIEW` (`2026-12-29`)
- **Amaç:** Z10-Final swarm tabanlı geliştirme/doğrulama sürecinin güvenli kapatılması ve bağımsız sohbetler üzerinden manuel koordinasyonla S2 bağımsız delta incelemesi -> fiziksel SM75 doğrulama dalgası -> S3 -> owner onaylı `v0.1.0` akışına kesintisiz devam edilmesi.
- **Kesin durum:** S2 bağımsız inceleme remediasyonu ve launch-gate mikro düzeltmeleri (`NEW-1..NEW-6`) tamamlandı (`494750c..HEAD`). Canlı Colab kontrolü (`2026-12-29`): `0` aktif oturum, `0.00/hr`, kayıtlı S0–S3 harcaması **`2.61 / 20.00 CU`** (kalan **`17.39 CU`**; canlı hesap bakiyesi `991.98 CU`, `ud35-p1` `SESSION_DEAD` sonrası `0.20 CU` gecikmeli uzlaşma/hesap farkı not edildi). `sprint/z10f-integrated @ 547cedc`, `docs/plans/z10f-final-audit.md` ve ZAEF worktree'lerine dokunulmadı.

---

## 0. S2 Bağımsız İnceleme Remediasyonu (`1b4f74d..HEAD`, `2026-12-29`)

- **Branch / Worktree:** `sprint/z10f-spec-closure` (`wt-zwaan-z10f-spec`)
- **İncelenen taban (NO-GO HEAD):** `1b4f74d8433ea7bfc475ff4968683f80a6de24d8`
- **Kod/test HEAD:** `a7584d4e5fed2dd68e0041a886a4be374231feef` (`engine` tree SHA: `b4fc4f70940689da385703325d8243570f91fd84`)
- **Atomik doğrusal commitler (0 merge, 0 `Co-authored-by`):**
  1. `ac5ca55dcf20c223b3db7f8d50759ee3a7f0fe18` — P0-1, P0-2, P2-2, P2-3 (`recreate_sched` transactional + sync-before-free + callback koruma + null `sched_` guard + EC/Auto/trace ölçüm grafı etiketleme + tap-switch buffer temizliği + strict EC env parsing + failure injection)
  2. `ea115fec23593dbe85abb0ddc2c86e1580077e98` — P0-4, P1-1, P1-6 (`res_hc` expand on `n_outputs=0` + full-row `ResultNorm` without `lm_head`, layer-major scoped fallback, monolithic `topw` `[1, n_used, n_tokens]`, `-2`/`-3` full `nt` hizalama, `Inkling2` loop visit_idx, `w4`/`eval_mixed_embeddings` fail-closed capture)
  3. `4f25ceaa10437d6cc66bbaa9ec90adcafa95dfd5` — P0-3, P2-1 (chunked prefill, DFlash2 non-contiguous/gap fail-closed + tail zeroing, stop-token/max_new_tokens commit hizalaması, multi-turn & interleaved `seq_id`, `sync_hidden_capture` ertelemesi `s_greedy_argmax` sonrasına alındı)
  4. `ff5a290c1e9bb98e393cd13d940d057ca8e746ff` — P1-3 (döngülü mimarilerde fiziksel/mantıksal `n_ff_per_layer` heap overread giderimi, `eff_ff_len` maksimum hesabı, negatif FFN ve negatif/aşırı Gemma 4 `shared_kv_layers` + `head_count_kv` sınır doğrulaması)
  5. `a7584d4e5fed2dd68e0041a886a4be374231feef` — P1-2, P1-4, P1-5, P2-4 ve §6 hazırlık (`z5_native_bench` `trial_phase`, `ensure_extracted_source` `.src_provenance.json` A->B->A cache, `/tmp/s1_llama_ref.fp.json`, fail-closed `--load-tokens`/`--ref-l1`, `cpu_oracle_rp0` yoksa erken abort, `paths_by_nt` her zaman + son `(nt, il)` kaydı, `effective_ec` ve `verify_hybrid_split_proof`, `LLAMA_TIMING_PROBE_CPP` `--warmup`/`--trials`/`llama_memory_clear`, `HOST_HB_STALL_S=660 > SUBPROC_TIMEOUT_S=600`, `cold_vs_warm_parity`, `sched_lifecycle` modu ve `check_active_sessions_for_conflict`)
- **Yerel CPU/offline doğrulama (tümü exit 0, termal yasak nedeniyle `-j2`):** `test_zwaan_recurrent_tx` `284/0`, `test_zwaan_hybrid_split_batch` `ALL PASSED`, `test_zwaan_spec_sidecar` `175/0`, `test_zwaan_spec_dflash2` `129/0`, `test_zwaan_spec_controller` `81/0`, `test_zwaan_z4_architectures` `150/0`, `test_zwaan_z8_arch_expansion` `70/0`, `test_zwaan_arch_dense_moe_expanded` `841/0`, `test_zwaan_arch_dsub4_internal` `401/0`, `test_zwaan_arch_zero_abi` `184/0`, `test_zwaan_ext_c99_abi` `PASS`, `z5_native_bench` derlendi, `pytest tests/test_colab_s1_harness.py` `18 passed`, 3 Python `--self-test` `PASS`, `S1_PROBE_CPP` `-Wall -Wextra -Werror` temiz.
- **Değişmezler:** Core ABI `47`, ext ABI `57`, `ldd` temiz (0 `libllama`/`libgomp`), `git diff 1b4f74d..HEAD -- include/` `0` byte, `engine/cmake/ggml_substrate` diff `0` byte, `engine/patches/` yok (`1579b02`), dokunulan en uzun dosya `991L` (`zwaan_qwen2_create.cpp`).
- **Çalıştırılmayanlar / kalan fiziksel kapılar:** Yerel termal yasak nedeniyle tam Release+ASan/UBSan/TSan suite ve yerel GPU koşusu yapılmadı. Fiziksel Colab SM75 dalgası (1: Qwen4 L=1..6 ablation & first-diverging-layer, 2: gerçek EC-aktif hybrid split, 3: LFM3 DFlash2, 4: Qwen3 EAGLE-3, 5: Qwen4 DFlash2 recurrent rollback, 6: Gemma 4 E2B+Assistant ve 26B regresyon, 7: UD3.5 IQ3_XXS/Q4_K_M/Q4_K_XL eşlenmiş 64-tok, 8: `--mode sched_lifecycle`, 9: adaptive 128–256 tok >=3 trial) bağımsız delta incelemesi GO sonrasında çalıştırılmalıdır.
- **Gemma 4 26B pin notu:** `google/gemma-4-26B-A4B-it-qat-q4_0-gguf @ d1c082be9cf3c8a514acf63b8761f4b41935842e` (`gemma-4-26B_q4_0-it.gguf`, `14439363584` B, SHA-256 `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d`, kamuya açık/ungated) doğrulandı ve `GEMMA4_26B_PIN` olarak manifeste eklendi.
- **Hazır yeni lifecycle komutu:**
  `python3 -u tools/validation/colab_z10f_s1_spec_ud35.py --host-launch --mode sched_lifecycle --companions lfm3_dflash2,qwen4_dflash2 --max-new 32 --repeats 3 --prior-cu-spent 2.61 --max-cu-session 1.5 --total-cu-ceiling 20.0 --max-wait-s 1500 --session zwaan-z10f-s2-sm75 --gpu T4`
  *(Tüm `--host-launch` çağrıları `check_active_sessions_for_conflict` ile ZAEF/aktif Colab oturumlarını kontrol eder.)*

---

## 1. Branch, Worktree, HEAD ve Immutable Checkpoint Durumu

| Worktree (`scratch/` altında veya kök) | Branch | HEAD SHA | Dirty | Durum / Not |
| --- | --- | --- | ---: | --- |
| `/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix` | `faz0/engine-pivot` | `5000a2eed85138e5e2907d35a213089672c4069f` | `6` | Kök repo dokunulmadı (`6` eski izlenmeyen girdi: `--cpu`, `--gpu`, `.vscode/`, `s1`, `sessions`, `usage`). |
| `wt-zwaan-z10f-integrated` | `sprint/z10f-integrated` | `547cedca2d303735fd8f85c3656b7bc4ca78b09f` | `0` | **IMMUTABLE F10v4 checkpoint.** `docs/plans/z10f-final-audit.md` (`127L`, `CONDITIONAL GO`). `origin/main @ b9894d9c` üstüne `163`, `e5c3b3f` üstüne `133`, `1dd2329` üstüne `71` doğrusal commit. |
| `wt-zwaan-z10f-spec` | `sprint/z10f-spec-closure` | `494750c68e8ab756bf989cb58c44022c87aa43a6` (+ launch-gate commiti) | `0` | **Aktif S0–S3 kapanış dalı.** `547cedc` üstüne S0+S1+S2 remediasyon commitleri (`engine` tree `b4fc4f70` -> launch-gate). |
| `wt-zwaan-z10f-colab` | `sprint/z10f-colab` | `daca6420e683d46e6d4197fa2924b2b3ee023635` | `0` | **2 adet henüz entegre edilmemiş commit içerir** (aşağıya bakın). |
| `wt-zwaan-z10f-arch-dense` | `sprint/z10f-arch-dense` | `b70ea8f6ac1f5964694c18984aee6864cfd726dd` | `0` | `git cherry`: `sprint/z10f-spec-closure` içinde `0` eksik commit. |
| `wt-zwaan-z10f-arch-hybrid` | `sprint/z10f-arch-hybrid` | `fac3680a6e45927a663a814e89370e53d9b5fa4d` | `0` | `git cherry`: `0` eksik commit. |
| `wt-zwaan-z10f-arch-mm` | `sprint/z10f-arch-mm` | `819ed780d8652155b69f1c5ab45b00e1dd30bd7e` | `0` | `git cherry`: `0` eksik commit. |
| `wt-zwaan-z10f-arch-reg` | `sprint/z10f-arch-reg` | `757bd06c348c2a2a1572438aaa8db4ce865e97e8` | `0` | `git cherry`: `0` eksik commit. |
| `wt-zwaan-z10f-consolidate` | `sprint/z10f-consolidate` | `64f5efeff92238820be7a827791d7885302c6248` | `0` | `git cherry`: `0` eksik commit. |
| `wt-zwaan-z10f-docs` | `sprint/z10f-docs` | `aa1856fd5adb44f0cceab8877b715c3b33fbeaec` | `0` | `git cherry`: `0` eksik commit. |
| `wt-zwaan-z10f-inventory` | `sprint/z10f-inventory` | `cd0e4803be3ab3dcd0be60436e1eb0b8acdce44b` | `0` | `git cherry`: `0` eksik commit. |
| `wt-zwaan-z10f-native-exec` | `sprint/z10f-native-exec` | `317226e868d1f88e260a851e818a09da35d78577` | `0` | `git cherry`: `0` eksik commit. |
| `wt-zwaan-z10f-verify` | `sprint/z10f-verify` | `547cedca2d303735fd8f85c3656b7bc4ca78b09f` | `0` | `git cherry`: `0` eksik commit. |

### Tamamlanmış Ancak Henüz Entegre Edilmemiş Commitler (`sprint/z10f-colab`)

Her iki commit yalnızca `wt-zwaan-z10f-colab` (`sprint/z10f-colab`) üzerinde durmaktadır; **onaylı entegrasyon ve bağımsız denetim yapılmamıştır**:

| Commit SHA | Mesaj | Değişen Kapsam | Doğrulama Durumu |
| --- | --- | --- | --- |
| `f1fab686c72745c247b4cff0dc5a7dbb82ece278` | `fix(colab): emit heartbeats inside S1 muse_glimmer, adaptive, and build_ext stages` | `tools/validation/colab_z10f_s1_spec_ud35.py` (`+12/-2`) | `SELF_TESTED_UNVERIFIED_INDEPENDENTLY / NOT_INTEGRATED` (`py_compile`, `--self-test`, `pytest tests/test_colab_s1_harness.py` `8 passed`, `task-1474` canlı koşuda kanıtlandı). |
| `daca6420e683d46e6d4197fa2924b2b3ee023635` | `docs(colab): persist S1 Batch 1 companions and muse_glimmer SM75 evidence` | `docs/measurements/z10f-colab-sm75/closure-s1-companions-muse/**` (`32` dosya, `+27033`) | `SELF_TESTED_UNVERIFIED_INDEPENDENTLY / NOT_INTEGRATED` (`23/23` JSON OK, `280+7` JSONL satırı OK, `verify_provenance.py --self-test` `1366/7`, eski ölçüm dizinlerine dokunulmadı). |

**Sıfır-dokunulmuş değişmezler (`547cedc` ve `715e9d0`):** `47/47` core C99 ABI (`include/zwaan_engine.h`, `libzwaan_native_engine.so`), `57/57` extension ABI (`libzwaan_native_ext.so`), yamasız GGML `1579b02545274244eb159d204218d8dfab37baf0` (`0` yama), yasaklı bağımlılık yok (`libllama`/`libmtmd`/`libgomp`/`libpython`/`liburing`), dondurulmuş sürüm `0.1.0b5` / `0.1.0-beta.5`, tüm kod/doküman dosyaları `< 1000L`, `0` `Co-Authored-By`.

---

## 2. S0 ve S0-E Tamamlanan İmplementasyonlar ve Kanıtlar (`14/14` Doğrulanmış, `0.00 CU`)

Tümü `sprint/z10f-spec-closure` (`547cedc..715e9d0`) üzerinde doğrusaldır ve temiz `git archive` üzerinde (`CUDA_VISIBLE_DEVICES=""`, `-j 2`, yamasız GGML `1579b02`) bağımsız `@verifier` **PASS** almıştır:

| # | SHA | Özet | Verifier & Başlıca Kanıt |
| ---: | --- | --- | --- |
| 1 | `1538cbe` | `docs(arch)`: UD3.5, companion drafter ve Muse mimari denetimleri (`z10f-unsloth-ud35-and-companion-audit.md` `134L`, `z10f-muse-architecture-audit.md` `112L`) | `#468 PASS` (`757bd06c`) — `verify_provenance` `1357/7`, upstream `llama.cpp-v240` satır eşleşmesi |
| 2 | `dfaea17` | `fix(spec)`: GPU-güvenli `read_tok_embd_rows()` + `project_external_output()`, VRAM-bütçeli `select_draft_backend()`, `128–256` ufuk varsayılanları (`window_tokens=12, explore_interval=16, fallback_cooldown=64, warmup_steps=3`) | `#474 PASS` (`3045093a`) — Rel+ASan `controller 51/0`, `dflash2 45/0`, `sidecar 52/0`, `mtp 747/0` |
| 3 | `c6cf70e` | `feat(colab)`: Modüler Phase S1 SM75 harness (`colab_z10f_s1_{manifests,probes,spec_ud35}.py`, `tests/test_colab_s1_harness.py`) | `#478 PASS` (`22108043`) — `pytest 6/6`, `--self-test` (`5/5/4`), `g++ -Werror rc=0`, `verify_provenance 1359/7` |
| 4 | `6c90ed7` | `perf(engine)`: Cihaz içi (D2D) recurrent tx (`RecurrentTxHandle`, `begin/commit/rollback_seq_tx`, `outer_tx_owned` çift-yedek kaldırma, `cached_decode_` koruma) + split `hidden_capture` fail-closed | `#480 PASS` (`5e745fde`) — Rel+ASan `recurrent_tx 257/0`, `ngram 141/0`, `mtp 747/0`, `z4_hybrid 327/0`, `paged_kv 297/0` |
| 5 | `83f1590` | `feat(moe-split)`: Genel `MoESplitHybridExecutor::run_batch()` (`2..8` tok, `ExpertCache`-aware, hit dedup `64/134 qwen35moe`, `126/246 qwen4exp`) + UD3.5 `8/9` quant `ExpertCache` denetimi | `#481 PASS` (`f7d92375`) — Rel+ASan `hybrid_split_batch` (`max_abs<1e-4`), `expert_cache`, `moe_split_groups`, `z4_hybrid 327/0`, `pytest test_ci_workflows 43/43` |
| 6 | `53a67a5` | `fix(spec)`: `zwaan_spec_dflash2_header.cpp`, `enc.output_norm.weight`, `mask_token_id`, `causal=false`/`sliding_window`/`rope.dimension_sections`, EAGLE-3 `GGML_ROPE_TYPE_NORMAL`, Gemma 4 Assistant 5 kanonik tensör + hetero `layer_head_dims` + sahte `k=slice(q)` kaldırma | `#483 PASS` (çifti `e01b758` ile onaylandı) |
| 7 | `e01b758` | `fix(spec)`: `#475` P1 YaRN `rope_attn_factor` düzeltmesi (`zwaan_arch_desc.cpp:606-627` birebir) + 3 P3 bounds kontrolü | `#483 PASS` (`8222145c`) — Rel+ASan `controller 51/0`, `dflash2 69/0`, `sidecar 62/0`, `mtp 747/0` |
| 8 | `eb832e7` | `feat(moe-split)`: `run_batch()` -> `try_eval_split_prefill()` bağlantısı, `HybridHiddenCaptureSpec` (tüm katmanlarda `ExpertCache` bypass kaldırma), non-hybrid `2..8` verify, `ZWAAN_PARITY_TRACE_LAYERS=1` + `ZWAAN_SPLIT_TIMERS=1` + `#481` P3 düzeltmeleri | `#495 PASS` (`83678641`) — Rel+ASan `hybrid_split_batch`, `recurrent_tx 257/0`, `mtp 747/0`, `ngram 141/0`, `z4_hybrid 327/0` |
| 9 | `375c635` | `feat(spec)`: `zwaan_spec_adapters.cpp` (`569L`) ayrıştırma + canlı GPU-güvenli `SharedKvProvider` (contiguous, SWA-ring, paged KV, `F32`/`F16`) + `is_mem_shared` `pos = cur_pos - 1` | `#499 PASS` (`da9cc97e`) — Rel+ASan `sidecar 108/0`, `dflash2 69/0`, `controller 51/0`, `recurrent_tx 257/0`, `mtp 747/0`, `ngram 141/0` |
| 10 | `d602184` | `feat(arch)`: `ArchKind::MuseGlimmer` ZERO-ABI / 0-GGML-patch metin omurgası (`RopeMode::Normal`, `attn_gate_kind=2`, `SandwichNorm`, `use_rope_layer=is_swa_layer`, `tok_norm_no_weight`, `post_norm_eps=1e-8f`, `llama4`/`inkling2` pretok) + `qwen4exp` `collapse_hc_stream_mean()` | `#500 PASS` (`21c339bd`) — Rel+ASan `dense_moe_expanded 841/0` (`muse_glimmer_exact diff=7.00e-05`), `mtp 747/0`, `z4_hybrid 327/0` |
| 11 | `28e6d99` | `fix(moe-split)`: Split `MoESplitHybridExecutor::{run_token,run_batch}` `LayerOut` yakalamasını `hc_stream_mean` ile hizalama | `#502 PASS` (`317226e8`) — Rel+ASan `hybrid_split_batch`, `z4_hybrid 327/0` |
| 12 | `ed99177` | `feat(colab)`: S1 harness pre-flight (split timer + layer trace stderr parser, Muse `llama.cpp` parity, UD3.5 deterministik `code`/`json`/`math` doğrulaması) | `#507 PASS` (`982bf7da`) — `pytest 8/8`, `g++ -Werror rc=0`, `verify_provenance 1366/7` |
| 13 | `d5e828e` | `test(recurrent-tx)`: `qwen4exp l_out-0` yakalamasında daraltılmış `n_embd` genişliğini (`256 -> 64`) bekleme | `#510 PASS` (`fac3680a`) — Rel+ASan `recurrent_tx 257/0` |
| 14 | `715e9d0` | `fix(spec)`: `select_draft_backend()` içinde Option A `ZWAAN_DRAFT_NGL=0` CPU-only zorlaması | `#513 PASS` (`b70ea8f6`) — Rel+ASan `dflash2 70/0`, `sidecar 108/0` |

Tüm 14 commit'in ortak kapıları: `REL_WARNINGS=0`, `ASAN_WARNINGS=0`, `nm_engine_zwaan=47`, `nm_ext_zwaan=57`, `LDD_CLEAN=OK`, `0` dosya `>=1000L`. *(Not: S0+S0-E testleri CPU sentetik; CUDA yolları S1 Batch 1/2 fiziksel T4 koşularıyla doğrulanır.)*

---

## 3. S1 Batch 1 Ham Fiziksel Sonuçları ve Muse Glimmer (`COLAB_INDEPENDENT_HW`, Unintegrated)

- **Donanım:** Tesla T4 (`SM 7.5`, `15360 MiB` VRAM), Intel Xeon @ 2.00 GHz (8 vCPU, AVX-512F/BW/VL), `50.99 GiB` RAM. **`is_rtx_3050_ti: false`**, `zero_competitor_claims: true`, `100 tok/s` yalnızca araştırma hedefidir.
- **Engine tree SHA:** `06be1afbdddd652fe6c74100d9d43dda8887723a` (unmodified GGML `1579b02`).
- **Kayıt dizini (commit `daca6420`, henüz bağımsız `@verifier` denetimi yok):**
  - `scratch/wt-zwaan-z10f-colab/docs/measurements/z10f-colab-sm75/closure-s1-companions-muse/{SUMMARY.md,cu_accounting.json,companions/*,muse/*,muse/attempt1-task1455/*}`
  - Ham scratch dizinleri: `scratch/z10f-results/{colab-sm75-s1-companions,colab-sm75-s1-muse,colab-sm75-s1-muse-r2}`

### 3.1 Koşu Muhasebesi (`1.39 CU <= 2.50 CU` Batch 1 tavanı)

| Run ID | Mode | Session | Runner SHA | Sonuç | `cu_before -> cu_after` | Delta | `session_terminated` |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| `task-1440` | `companions_real` | `zwaan-z10f-s1-comp-sm75` | `715e9d03` | **`PASS`** (`280` JSONL satırı) | `994.79 -> 994.12` | `0.67 CU` | `true` |
| `task-1455` | `muse_glimmer` (deneme 1) | `zwaan-z10f-s1-muse-sm75` | `715e9d03` | `HEARTBEAT_STALL` (`llama.cpp` build `%93`, stage HB eksikti; korundu) | `994.12 -> 993.83` | `0.29 CU` | `true` |
| `task-1474` | `muse_glimmer` (tekrar) | `zwaan-z10f-s1-muse-r2-sm75` | `f1fab686` | **`PASS`** (`6` JSONL + eşlenmiş `llama.cpp`) | `993.83 -> 993.40` | `0.43 CU` | `true` |

### 3.2 `companions_real` (`5` workload × `3` tekrar, `max_new=64`, tüm satırlarda `swap=0`)

*(Hedef modellerde gömülü MTP yok; `native_mtp_force` beklendiği gibi `rc=5` ile fail-closed döndü. `240/240 rc=0` ve `240/240` bit-exact greedy parity.)*

| Çift | `DRAFT_NGL` | `probe==load` | Arm | `rc=0` / Exact | `active_method` | Committed `tok/s` mean | `native_base` mean | `acc/prop` (`%`) | Avg `d/v/r/x ms` | `fb/sw` | Max RSS MiB |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- | ---: |
| `lfm3_dflash2` | `0` (CPU) | PASS | `native_off` | `15/15` / `15/15` | `[0]` | `113.01` | `126.27` | `0/0` (`0.0%`) | `0.0 / 2841.2 / 0.0 / 0.0` | `0/0` | `1633.7` |
| `lfm3_dflash2` | `0` (CPU) | PASS | `ngram_force` | `15/15` / `15/15` | `[1]` | **`184.07`** (`+62.9%`) | `97.70` | `435/600` (`72.5%`) | `0.0 / 412.9 / 36.2 / 0.7` | `0/0` | `1633.7` |
| `lfm3_dflash2` | `0` (CPU) | PASS | `companion_force` | `15/15` / `15/15` | `[5]` | `8.10` | `83.22` | **`0/3630` (`0.0%`)** | `5788.7 / 1369.8 / 711.6 / 5.8` | `0/0` | `1633.7` |
| `lfm3_dflash2` | `0` (CPU) | PASS | `adaptive_auto` | `15/15` / `15/15` | `[0, 1]` | `105.52` | `119.50` | `281/395` (`71.1%`) | `126.8 / 410.5 / 38.2 / 0.9` | **`6/4`** | `1633.7` |
| `lfm3_dflash2` | `99` (GPU) | PASS | `native_off` | `15/15` / `15/15` | `[0]` | `108.73` | `115.32` | `0/0` (`0.0%`) | `0.0 / 551.2 / 0.0 / 0.0` | `0/0` | `833.5` |
| `lfm3_dflash2` | `99` (GPU) | PASS | `ngram_force` | `15/15` / `15/15` | `[1]` | **`177.15`** (`+62.9%`) | `89.39` | `435/600` (`72.5%`) | `0.0 / 366.8 / 40.2 / 0.7` | `0/0` | `833.5` |
| `lfm3_dflash2` | `99` (GPU) | PASS | `companion_force` | `15/15` / `15/15` | `[5]` | `25.45` | `134.68` | **`3/3618` (`0.1%`)** | `1273.7 / 746.5 / 463.4 / 4.1` | `0/0` | `833.5` |
| `lfm3_dflash2` | `99` (GPU) | PASS | `adaptive_auto` | `15/15` / `15/15` | `[1]` | **`130.36`** (`+19.9%`) | `117.48` | `339/462` (`73.4%`) | `37.0 / 399.1 / 42.9 / 1.1` | `0/0` | `833.5` |
| `qwen3_8b_eagle3` | `0` (CPU) | PASS | `native_off` | `15/15` / `15/15` | `[0]` | `24.92` | `27.12` | `0/0` (`0.0%`) | `0.0 / 3485.3 / 0.0 / 0.0` | `0/0` | `4761.3` |
| `qwen3_8b_eagle3` | `0` (CPU) | PASS | `ngram_force` | `15/15` / `15/15` | `[1]` | **`37.77`** (`+51.6%`) | `28.34` | `345/504` (`68.5%`) | `0.1 / 1722.3 / 0.0 / 0.0` | `0/0` | `4761.3` |
| `qwen3_8b_eagle3` | `0` (CPU) | PASS | `companion_force` | `15/15` / `15/15` | `[3]` | `8.56` | `28.91` | **`267/2610` (`10.2%`)** | `3415.0 / 3455.2 / 0.4 / 0.0` | `0/0` | `4761.3` |
| `qwen3_8b_eagle3` | `0` (CPU) | PASS | `adaptive_auto` | `15/15` / `15/15` | `[1]` | `24.27` | `41.95` | `270/378` (`71.4%`) | `48.2 / 1162.8 / 0.1 / 0.0` | `0/0` | `4761.3` |
| `qwen3_8b_eagle3` | `99` (GPU) | PASS | `native_off` | `15/15` / `15/15` | `[0]` | `26.80` | `27.41` | `0/0` (`0.0%`) | `0.0 / 2286.2 / 0.0 / 0.0` | `0/0` | `2636.0` |
| `qwen3_8b_eagle3` | `99` (GPU) | PASS | `ngram_force` | `15/15` / `15/15` | `[1]` | **`39.96`** (`+49.1%`) | `29.18` | `345/504` (`68.5%`) | `0.1 / 1715.0 / 0.0 / 0.0` | `0/0` | `2636.0` |
| `qwen3_8b_eagle3` | `99` (GPU) | PASS | `companion_force` | `15/15` / `15/15` | `[3]` | `17.39` | `23.19` | **`267/2610` (`10.2%`)** | `709.7 / 2713.4 / 0.3 / 0.0` | `0/0` | `2636.0` |
| `qwen3_8b_eagle3` | `99` (GPU) | PASS | `adaptive_auto` | `15/15` / `15/15` | `[1]` | **`31.53`** (`+17.6%`) | `29.85` | `270/378` (`71.4%`) | `10.0 / 1760.7 / 0.0 / 0.0` | `0/0` | `2636.0` |
| `gemma4_e2b_assistant` | `0` & `99` | **`TARGET_LOAD_FAIL`** | n/a | `0` | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

- **Option A (`ZWAAN_DRAFT_NGL=0 -> 99`) canlı kanıt:** `lfm3_dflash2` `draft_us` `5788.7 -> 1273.7 ms` (`4.5x`, RSS `1633.7 -> 833.5 MiB`); `qwen3_8b_eagle3` `3415.0 -> 709.7 ms` (`4.8x`, RSS `4761.3 -> 2636.0 MiB`).
- **`AdaptiveSpecController` canlı fallback/switch:** `lfm3_dflash2` (`ngl=0`) `fallback_events=6, method_switches=4` (yavaş CPU DFlash2'den `ngram`/`native`'e döndü, `100%` bit-exact).

### 3.3 `muse_glimmer` (`unsloth/Muse-Glimmer-1.5-30B-GGUF @ 3fd47b68`, `UD-IQ3_XXS`)

- **Native vs `llama.cpp 1579b02` (`ctx=512, pp=64, gen=32, ngl=99, op_offload=0`):**
  - **`greedy_exact_vs_llama: true`** (`matched_prefix_len: 32/32`, `first_mismatch_idx: null`, `prompts_match: true`).
  - **Prefill:** Zwaan **`225.491 tok/s`** (`ttft=283.825 ms`) vs `llama.cpp` `101.2 tok/s` (`ttft=632.412 ms`) -> **`+122.8%` (`2.23x`)**.
  - **Decode:** Zwaan `8.7150 tok/s` (`itl_p50=114.655 ms, p95=117.319 ms`) vs `llama.cpp` `9.024 tok/s` (`-3.4%`).
  - **Bellek / yükleme:** `n_layers=52, n_embd=6656, vocab=202048, using_fa=1, paged_kv=1, gpu_alloc=11782.5 MiB, vram_delta=11958 MiB, rss=936.08 MiB, swap_delta=0, load_ms=3553.35 ms`.
- **`pre="inkling2"` v2 spec sanity (`natural_language, max_new=64, swap=0`):** `native_off` (`8.383 tok/s`), `ngram_force` (`8.526 tok/s, 1/8 acc, rb=16 us`), `adaptive_auto` (`8.397 tok/s, 1/4 acc, rb=6 us`) — hepsinde aynı `tokens_fnv1a: 86f3abcbfe4bcd2c`.

### 3.4 Hesaplanan 7 Artifact SHA-256

| Artifact | Repo @ Pinned Rev | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `LFM3-1.7B-Q4_K_M.gguf` | `LiquidAI/LFM3-1.7B-GGUF @ cd0c74c5` | `1099627808` | `3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4` |
| `LFM3-1.7B-DFlash2-Q4_K_M.gguf` | `LiquidAI/LFM3-1.7B-DFlash2-GGUF @ d061c25f` | `206208736` | `1cc8d1243dbf03d7c3e11e29293f809db664dc3f54724a3561e2c30373569204` |
| `Qwen3-8B-Q4_K_M.gguf` | `Qwen/Qwen3-8B-GGUF @ 7c41481f` | `5027783488` | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| `Qwen3-8B-speculator.eagle3-F16.gguf` | `williamliao/Qwen3-8B-EAGLE3-Speculator-GGUF @ 44480ff4` | `2049930400` | `d6cf1f3cf29e9cd72c02fb11f989f5192f2b24e142741fdc2de8cd590140f2f2` |
| `gemma-4-E2B-it-Q4_K_M.gguf` | `unsloth/gemma-4-E2B-it-GGUF @ 0314792d` | `3106738272` | `740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8` |
| `gemma-4-E2B-it-assistant.Q4_K_M.gguf` | `AtomicChat/gemma-4-E2B-it-assistant-GGUF @ c540008a` | `76788832` | `033e776be4bfc7e5687b1d318f5d53548d824f23a2adcde28fe34a00f8fda6c3` |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf` | `unsloth/Muse-Glimmer-1.5-30B-GGUF @ 3fd47b68` | `13124419872` | `918bf98a2073289dae48e07bfcd3de764140a68ae1fda41e472cc99328ad4de1` |

---

## 4. Açık Problemler — DFlash2, EAGLE-3 ve Gemma 4 Assistant

1. **Bug #A — `lfm3_dflash2` `%0.0–0.1` kabul (`0/3630` CPU, `3/3618` GPU; `100%` exact rollback):**
   - İlgili dosyalar: `engine/src/zwaan_spec_dflash2.cpp`, `zwaan_spec_dflash2_header.cpp`, `zwaan_spec_adapters.cpp`, `zwaan_arch_lfm3.cpp` (ve `qwen4exp` hedef hidden-capture kancaları).
   - İncelenecekler (upstream `llama.cpp 1579b02` `src/models/{dflash,dflash2,lfm2,qwen4exp}.cpp`, `common/speculative.cpp`): `Lfm3` hedefinin `capture_layer_out` yazıp yazmadığı; `t_layer_inp[il]` (katman girdisi) vs `l_out-<il>` (katman çıktısı) ve `0`-tabanlı vs `1`-tabanlı indeks; cross-attention K/V pozisyonları ve ömrü; RoPE tipi (`NEOX`/`NORM`/`MROPE`); `enc.output_norm` sırası; `1..bsz-1` mask token embedding vs `0` anchor token; tied `token_embd`/`output`; `dflash2_dp_path_walk` indekslemesi.
   - Eşzamanlı kontrol: `Qwen4-35B-A3B-DFlash2` (`t_layer_inp` / `hc_stream_mean` vs `gufo-org` `target_feature="hc_mixed"`). `qwen4_dflash2` S1 Batch 2 koşusunu **Bug #A çözülene kadar bekletin**.

2. **Bug #B — `qwen3_8b_eagle3` `%10.2` kabul (`267/2610`, CPU & GPU özdeş):**
   - İlgili dosyalar: `engine/src/zwaan_spec_steps.cpp`, `zwaan_spec_runner.cpp`, `zwaan_spec_adapters.cpp`.
   - **Kritik tuzak uyarısı:** `SUMMARY.md:71` eski not içeriyor — `zwaan_spec_steps.cpp:63` **zaten `GGML_ROPE_TYPE_NORMAL` kullanıyor**. Orada durmayın.
   - İncelenecekler: EAGLE-3 token vs hidden-state kayma hizalaması (`(embd(t_j), g_j) -> t_{j+1}` off-by-1 riski); kabul edilen token'larda KV cache ilerletme; `eagle3.target_layers` `0`- vs `1`-tabanlı indeks ve `fc` içine `[low, mid, high]` concat sırası; `norm_before_residual`/`hidden_norm` konumu; `[embd, g]` vs `[g, embd]` concat sırası; `d2t` remap formülü (`id + d2t[id]` vs `d2t[id]`).

3. **Bug #C — `gemma-4-E2B-it` hedef `LOAD_FAIL` (`gemma4-assistant` canlı testini blokladı):**
   - Hata metni: `"architecture validation failed: invalid or missing gemma4.feed_forward_length"`.
   - Doğrudan kaynak konumu: **`engine/src/zwaan_arch_desc.cpp:455-490`** (`kv_i64_array("<arch>.feed_forward_length")` şu an yalnızca `is_openelm` altında okunuyor).
   - İncelenecekler (`llama.cpp 1579b02` `src/models/gemma4-iswa.cpp`): `gemma4.feed_forward_length` katman bazlı dizi, `use_double_wide_mlp`, PLE (`embedding_length_per_layer_input`), `attention.shared_kv_layers`, `attention.head_count_kv` dizisi, `sliding_window_pattern`, `layer_scalar`, bellek/scratch tahmini ve `gemma4-assistant` canlı `SharedKvProvider` uyumluluğu. Genel çözüm yazılmalı (model adı hardcode edilmemeli; Gemma 4 26B / E4B / OpenELM regresyonu olmamalı).

---

## 5. S1 Batch 2 Hazır Harness, Komutlar, Model Pinleri ve Ablation Matrisi

- **Harness dosyaları:** `tools/validation/colab_z10f_s1_{manifests,probe_src,probes,spec_ud35}.py`, `colab_z10f_s2_modes.py`, `tests/test_colab_s1_harness.py` (not: `sprint/z10f-colab` üzerindeki `f1fab686` ve `daca6420` commitleri `8085531` + `f0867b5` + `a7584d4` ile zaten kapsanıp aşıldığından cherry-pick gerekmez).
- **Önemli P3 ölçüm uyarısı (`#507`):** `ZWAAN_PARITY_TRACE_LAYERS=1` çıktısındaki `out_l2` tüm `nt` token toplamıdır (`L=5` vs `L=1` arasında `~sqrt(5)` ölçeklenir). Parity için `topk` eşitliğini veya eşlenmiş `nt` altında `hybrid_split=1` vs `0` karşılaştırmasını kullanın.

### 5.1 Sabitlenmiş Model Revizyonları ve Hash'ler

| Rol | Repo @ 40-char Rev | Dosya(lar) (`size_bytes`) | SHA-256 |
| --- | --- | --- | --- |
| Qwen4 değişmez baseline (`UD-Q4_K_M`) | `unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d6f04ad2a5b227b1915b6a1d148140fad` | s1: `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (`23664328800`) | `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` |
| Qwen4 shard-2 (ortak `engram IQ4_NL`) | aynı / `e1bd2361...` | s2: `*-00002-of-00002.gguf` (`11520258240`) | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| UD3.5 `UD-IQ3_XXS` | `unsloth/Qwen4-35B-A3B-GGUF @ e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` | s1 (`17301864544`) + s2 (`11520258240`) | boyut pinli (`None`, indirme sonrası backfill) |
| UD3.5 `UD-Q4_K_XL` | `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` | s1 (`25096552544`, `tok/out: Q8_0`) + s2 | boyut pinli |
| UD3.5 `UD-Q3_K_XL` (opsiyonel) | `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` | s1 (`19360743520`) + s2 | boyut pinli |
| UD3.5 `UD-IQ3_S` (opsiyonel) | `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` | s1 (`18365120608`) + s2 | boyut pinli |
| `qwen4_dflash2` (Bug #A sonrası) | `unsloth/Qwen4-35B-A3B-GGUF @ b068eeccbecff93347583944ec4d42bca763b8ce` | `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`240357440`) | `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca` |

*(UD3.5 fark özeti: `UD-Q4_K_M` old==new bit-özdeş KV/role_dtypes; `UD-Q4_K_XL` yalnızca `token_embd: IQ4_NL->Q8_0` ve `output: Q6_K->Q8_0`, `+377 MB`; `UD-IQ3_XXS` `+86.9 MB`, `4` trunk pool; `UD-IQ3_S` `+76.2 MB`. `ExpertCache` hepsinde destekli — `IQ2`/`IQ1` `ImplementedUnverified`.)*

### 5.2 7 Gruplu `ABLATION_S1_GROUPS` ve Deterministik Eval Prompt'ları

- `gpu_split1_rp1_oo1_d2d1`: `ngl=99, hybrid_split=1, repack=native, oo=auto, d2d=1` (`base_fa1:1:8:1,2,3,4,5,6:1`, `fa0:0:8:1,4,5:0`)
- `gpu_split0_rp1_oo1_d2d1`: `ngl=99, hybrid_split=0, repack=native, oo=auto, d2d=1` (`split0:1:8:1,4,5:0`)
- `gpu_split1_rp0_oo1_d2d1`: `ngl=99, hybrid_split=1, repack=0, oo=auto, d2d=1` (`rp0:1:8:1,4,5:0`)
- `gpu_split1_rp1_oo0_d2d1`: `ngl=99, hybrid_split=1, repack=native, oo=0, d2d=1` (`oo0:1:8:1,4,5:0`)
- `gpu_split1_rp1_oo1_d2d0`: `ngl=99, hybrid_split=1, repack=native, oo=auto, d2d=0` (`d2d0:1:8:1,4,5:0`)
- `cpu_oracle_rp1`: `ngl=0, hybrid_split=0, repack=native, oo=0, d2d=1` (`cpu_rp1:0:8:1,4,5:0`)
- `cpu_oracle_rp0`: `ngl=0, hybrid_split=0, repack=0, oo=0, d2d=1` (`cpu_rp0:0:8:1,4,5:0`)
- `DETERMINISTIC_EVAL_PROMPTS` (`colab_z10f_s1_manifests.py:164-168`): `code` (`def add(a: int, b: int) -> int:\n    return `), `json` (`sum = 42`), `math` (`17 * 6 = 102`).

### 5.3 Hazır `--host-launch` Komutları (Şu An Çalıştırılmadı)

```bash
WT="/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/wt-zwaan-z10f-spec"

# 1) Qwen4 ablation_parity (D2D xfer_us düşüşü, run_batch sayaçları, ilk ayrışan katman il)
python3 -u "$WT/tools/validation/colab_z10f_s1_spec_ud35.py" --host-launch \
  --mode ablation_parity \
  --prior-cu-spent 2.61 --max-cu-session 1.5 --total-cu-ceiling 20.0 --max-wait-s 1500 \
  --repo "$WT" --out-dir "/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/z10f-results/colab-sm75-s2-closure/wave1-ablation" \
  --session zwaan-z10f-s2-sm75 --gpu T4 --poll-s 15 --keep-session --keep-models

# 2) UD3.5 eşlenmiş llama.cpp 1579b02 benchmark (--prior-cu-spent değerini önceki koşu sonrası güncelleyin)
python3 -u "$WT/tools/validation/colab_z10f_s1_spec_ud35.py" --host-launch \
  --mode ud35_matched \
  --ud35-variants ud_q4_k_m_3260a77d \
  --prior-cu-spent 2.61 --max-cu-session 2.0 --total-cu-ceiling 20.0 --max-wait-s 1500 \
  --repo "$WT" --out-dir "/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/z10f-results/colab-sm75-s2-closure/wave4a-q4km" \
  --session zwaan-z10f-s2-sm75 --gpu T4 --poll-s 15 --reuse-session --keep-session --keep-models
```

*(Not: `--dry-run` önce ağ/CU harcamadan doğrulama için kullanılabilir. Her koşu sonrası canlı `colab sessions` / `colab usage` ile `0.00/hr` kontrolü yapın.)*

---

## 6. S2 Düzeltme Kapsamı ve S3 Release Kabul Kriterleri

### S2 Kapsamı
- Bug #A (`dflash2` `0.0–0.1%` kabul), Bug #B (`eagle3` `10.2%` kabul), Bug #C (`gemma-4-E2B-it` `feed_forward_length` dizisi) kök neden düzeltmeleri + TDD regresyon testleri (Release + ASan/LSan/UBSan).
- S1 Batch 2 çıktılarındaki ilk ayrışan MoE `top-k` katmanının (`il`) kök neden düzeltmesi (tolerans gevşetme yasak).
- Profil kanıtlanırsa genel (sıfır hardcode) UD3.5 quant-aware `ExpertCache` residency/pacing iyileştirmesi.
- T4 üzerinde tekrar: `lfm3_dflash2`, `qwen3_8b_eagle3`, `gemma4_e2b_assistant`, `qwen4_dflash2`.
- Eşlenmiş `adaptive_matrix` (`max_new=128` ve bütçe uygunsa `256`, `5` workload, `repeats >= 3`, Native / Forced Speculative / Adaptive-Auto ayrı, `fallback_events` / `method_switches` / hysteresis canlı tetiklenmiş, eşlenmiş `llama.cpp`).
- Yalnızca kapanış dalında `docs/architecture/compatibility-registry.json` ve `generate_compat_docs.py` senkronizasyonu (`muse-glimmer` real, `muse-spark` `HARDWARE_BLOCKED`, companion ve UD3.5 dürüst durumlar).

### S3 ve `v0.1.0` Kabul Kriterleri (`docs/plans/z10f-final-audit-v5.md`)
- Yeni bağımsız temiz `git archive` denetimi **`docs/plans/z10f-final-audit-v5.md`** olarak yazılır (`docs/plans/z10f-final-audit.md` değişmez kalır).
- Değişmezler: `47/47` core + `57/57` ext ABI, `0` GGML yaması (`1579b02`), `0` yasaklı bağımlılık, `0` kod/doküman dosyası `>= 1000L`, `0` `Co-Authored-By`, `0` aktif Colab (`0.00/hr`, toplam S0–S3 `<= 20.00 CU`).
- REUSE (`1346/1346` güncellenmiş), SBOM (`py_runtime_deps=0`), provenance (`verify_provenance.py --self-test`), `generate_compat_docs.py --check`.
- Project #2 `views/1`, `views/2`, `views/3` senkron (`0` açık issue `Done`, `Auto-close issue` kapalı).
- Sürüm çıkışı öncesi README cilalama kuralı (`zwaan-release-readme-polish.md`).
- **Ayrı sahip onayı gereken eylemler (hiçbiri yapılmadı):** `git push`, `main` PR/merge, `0.1.0` sürüm artışı, `CHANGELOG.md` başlığı, imzalı `v0.1.0` tag, release CI, GitHub Release, PyPI yayını, `#60`/`#32`/`#61` issue kapatma, uzak branch temizliği, `community-announcements.md` paylaşımı, Z-Reset.

---

## 7. Test Matrisi: Tamamlanan / Tekrar Etme vs Gerekli Kalan Doğrulamalar

| Kategori | Durum | Kalemler |
| --- | --- | --- |
| **Tamamlandı & Doğrulandı (`547cedc` / F10v4) — etkilenen dosya değişmedikçe tekrar ETME** | `DONE` | Clean `git archive b98085c`: Release+ASan `0` uyarı, `47/47`+`57/57` ABI, `10/10` sanitizer suite, `pytest -q` `265 passed`, `verify_provenance 1355/7`, `generate_sbom` (`149` Rust, `0` py deps, `0` patches), `5/5` workflow `EXT_SYM_COUNT=57`, `uvx reuse 1346/1346` (carried `#446`), `sdist`/`wheel`/`twine`/`auditwheel` (carried `#446`), immutable `docs/measurements/z10f-colab-sm75/{closure-wave3b-*,closure-phase-d-*}`. |
| **Tamamlandı & Doğrulandı (`715e9d0` / S0+S0-E) — ilgili kod değişmedikçe tekrar ETME** | `DONE` | `controller 51/0`, `dflash2 70/0`, `sidecar 108/0`, `mtp 747/0`, `ngram 141/0`, `recurrent_tx 257/0`, `hybrid_split_batch`, `expert_cache`, `moe_split_groups`, `z4_hybrid 327/0`, `paged_kv 297/0`, `dense_moe_expanded 841/0`, `test_ci_workflows 43/43`, `test_colab_s1_harness 8/8` (Rel+ASan/LSan/UBSan `0` bulgu). |
| **Ham Colab Koşusu Bitti, Bağımsız Denetim/Entegrasyon Bekliyor** | `PENDING_AUDIT` | `f1fab686` + `daca6420` (`sprint/z10f-colab`, S1 Batch 1 `companions_real` + `muse_glimmer`). |
| **Gerçekten Gerekli Kalan Doğrulamalar** | `REQUIRED` | (1) `f1fab686`+`daca6420` doğrulama + cherry-pick; (2) S1 Batch 2 `ablation_parity` + `ud35_matched` (T4); (3) Bug #A/#B/#C TDD + Rel/ASan + T4 tekrarları (`lfm3_dflash2`, `qwen3_8b_eagle3`, `gemma4_e2b_assistant`, `qwen4_dflash2`); (4) S2 `adaptive_matrix` (`128–256` tok, `>=3` tekrar, matched `llama.cpp`); (5) S3 temiz `git archive` F10v5 denetimi (`z10f-final-audit-v5.md`); (6) Sürüm öncesi dış/CI kapıları: soğutma bakımı sonrası RTX 3050 Ti SM86, `cargo-audit`/`cargo-deny`/`syft`/`cosign`, Windows/macOS CI. |

---

## 8. Colab Bütçesi, Termal Yasak ve Remote Kısıtlar

- **Colab CU muhasebesi:** Önceki F1 `9.86 CU` + kayıtlı S0–S3 `cu_accounting.json` toplamı **`2.61 CU`** (`0.67 + 0.29 + 0.43 + 0.50 + 0.72 + 0.00`, `994.79 -> 992.18`). Canlı bakiye (`2026-12-29`): **`991.98 CU`** (`ud35-p1` `SESSION_DEAD` sonrası `0.20 CU` gecikmeli uzlaşma/hesap farkı not edildi). S0–S3 kapanış tavanı: **`20.00 CU`** (**`2.61 CU` kayıtlı harcama / `17.39 CU` kaldı**; tavan üst sınırdır, harcama hedefi değildir, aşmadan önce onay alın). Canlı kontrol: `No active sessions found on server.`, `Active assignments: 0`, `Usage rate: 0.00/hr`.
- **Termal yasak:** Fiziksel soğutma bakımı doğrulanana kadar yerel RTX 3050 Ti üzerinde ağır CPU/GPU benchmark **YASAK**.
- **Raporlama ve dürüstlük:** Colab = `COLAB_INDEPENDENT_HW` (`is_rtx_3050_ti: false`); rakip üstünlük iddiası yok; `100 tok/s` araştırma hedefidir; model/donanım bazlı performans hardcode'u yok; tolerans gevşeterek hata gizlemek yok; sentetik kanıtı gerçek model desteği diye sunmak yok.
- **Git & remote kısıtları:** Doğrusal geçmiş, `0` `Co-Authored-By`, `main` merge/push/bump/tag/release/PyPI/issue-kapatma/remote branch silme/Z-Reset **sahip onayı olmadan yasak**. Her senkronizasyonda Project #2 `views/1`, `views/2`, `views/3` güncellenir (`Auto-close issue` kapalı).

---

## 9. Yeni Sohbette Doğrudan Devam Etme Rehberi ve Dosya Yolları

1. Bu raporu + `scratch/z10f-coordination/checkpoint.json` + `~/agent-memory/projects/mamba-fix/zwaan-z10f-checkpoint.md` oku; `colab sessions` / `colab usage` ile `0.00/hr` teyit et.
2. `sprint/z10f-colab` üzerindeki `f1fab686` ve `daca6420` commitlerini gözden geçirip onaylıysa `sprint/z10f-spec-closure` dalına doğrusal cherry-pick et.
3. Önce yerel CPU'da Bug #C (`zwaan_arch_desc.cpp:455-490`), Bug #A (`zwaan_spec_dflash2.cpp` + `Lfm3`/`Qwen4Exp` hidden capture) ve Bug #B (`zwaan_spec_steps.cpp`/`zwaan_spec_runner.cpp`) kök neden düzeltmelerini yap (TDD + Rel/ASan) — veya doğrudan §5.3'teki `ablation_parity` + `ud35_matched` ile Batch 2'yi başlat (`qwen4_dflash2`'yi Bug #A sonrasına bırak).
4. S2'de düzeltilmiş companion'lar + `128–256` token `adaptive_matrix` + registry sync -> S3 `docs/plans/z10f-final-audit-v5.md` -> sahip onay paketi.

### Temel Mutlak Dosya Yolları

- **Kapanış worktree / dal (`sprint/z10f-spec-closure`):** `/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/wt-zwaan-z10f-spec`
- **Immutable F10v4 worktree / audit (`547cedc`):** `/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/wt-zwaan-z10f-integrated/docs/plans/z10f-final-audit.md`
- **Unintegrated S1 Batch 1 kanıtı (`daca6420`):** `/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/wt-zwaan-z10f-colab/docs/measurements/z10f-colab-sm75/closure-s1-companions-muse/SUMMARY.md`
- **S0-C mimari denetimleri:** `.../wt-zwaan-z10f-spec/docs/architecture/z10f-unsloth-ud35-and-companion-audit.md`, `.../z10f-muse-architecture-audit.md`
- **S1 harness:** `.../wt-zwaan-z10f-spec/tools/validation/colab_z10f_s1_{manifests,probes,spec_ud35}.py` (+ `f1fab686` kopyası `wt-zwaan-z10f-colab` içinde)
- **Bug #A/#B/#C kaynakları:** `.../wt-zwaan-z10f-spec/engine/src/{zwaan_spec_dflash2.cpp,zwaan_spec_dflash2_header.cpp,zwaan_spec_adapters.cpp,zwaan_spec_steps.cpp,zwaan_spec_runner.cpp,zwaan_arch_desc.cpp,zwaan_arch_lfm3.cpp}`
- **Koordinasyon & ham sonuçlar:** `/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/z10f-coordination/checkpoint.json`, `/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/z10f-results/`
- **Swarm plan / ortak hafıza:** `/home/zwannfrederick/.gemini/antigravity/brain/ff4b9608-bfbe-4748-8f4a-b3b30bf27967/.system_generated/swarm/plan.json`, `/home/zwannfrederick/agent-memory/projects/mamba-fix/zwaan-z10f-checkpoint.md`, `/home/zwannfrederick/agent-memory/projects/mamba-fix/MEMORY.md`
