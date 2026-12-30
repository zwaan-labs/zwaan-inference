<div align="center">

<img src="assets/branding/zwaan.png" width="160" alt="Zwaan Inference kuğu maskotu">

# Zwaan Inference

**Rust, C++ ve CUDA ile geliştirilmiş donanıma uyarlanabilir LLM çıkarım motoru — yerel GGUF yürütme ve heterojen bellek yönetimi.**

[![CI](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml)
[![Lisans: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Sürüm](https://img.shields.io/github/v/release/zwaan-labs/zwaan-inference?include_prereleases)](https://github.com/zwaan-labs/zwaan-inference/releases)
[![C99 ABI](https://img.shields.io/badge/C%20ABI-v1%20(libllama%20yok)-0a1633.svg)](include/zwaan_engine.h)

[Neden Zwaan?](#neden-zwaan) · [Hızlı Başlangıç](#hızlı-başlangıç) · [Donanım Matrisi](#donanım-destek-matrisi) · [Performans](#performans-özeti) · [Mimari](#mimari) · [Dokümantasyon](#dokümantasyon) · [Yol Haritası](#yol-haritası) · [English](README.md)

</div>

---

- **`libllama`'sız yerel motor (`47/47` dondurulmuş C99 ABI v1):** Bağımsız GGUF v2/v3 yükleyici (`split.*`, `quantize.imatrix.*`), bitişik (varsayılan) ve isteğe bağlı sayfalı KV önbellek (`O(B·bs)` ABA korumalı zincirli prefix attach, heterojen KV, COW, taşıma), hibrit DeltaNet/HC/QSA/PLE durumu, katman öncelikli MoE streaming (`n_cpu_moe` + `P3` bağlı), 9 yerel ailede `52/52` birebir tokenizer (`gemma3` SPM, `gemma4`, `olmoe`, `Qwen2/3/3.5/4`, `SmolLM2`), fail-closed chat template ve `D-11` dizi-farkındalıklı güvenlik (`zwaan.d11_boundary.v1`).
- **GGML yama şeffaflığı (`D-04`):** Değiştirilmemiş upstream GGML `1579b02` üzerinde **0 GGML yaması** — geçici CPU-yalnız `pr33386` yaması **`f43162f` ile kaldırıldı** (Wave 3A, `ZWAAN_CPU_REPACK={0,1,native}` ile yoğun CPU `qwen2_q40`/`gemma3_q40`/`qwen35_q40` ve MoE `olmoe_q40`/`olmoe_q4km`, bit-exact `77e4d280e5e8412f` üzerinde sıfır regresyon doğruladı). *(Tarihsel `v0.1.0-beta.5` arşivleri `pr33386` içeriyordu.)*
- **İsteğe bağlı uzantı ABI'si ve depolama (`0f5fc9d`):** Birleşik `libzwaan_native_ext`, `libzwaan_native_engine` (`47/47`) dondurulmuş kalırken **`57/57` ek C99 sembolü** sunar (`include/zwaan_{encode,encdec,mm,spec,diffusion}.h`; sıfır `libllama`/`libmtmd`/`libgomp`/`libpython`/`liburing`). **Engram/PLE 3-katmanlı bütçeleyici ve sınırlı asenkron IO halkası** (`6b9ba72`, isteğe bağlı `io_uring` varsayılan KAPALI, `pread` geri dönüşü) ve **varsayılan-KAPALI Uyarlanabilir Spekülatif çerçeve** (`ZWAAN_SPEC_MODE_OFF`; isteğe bağlı `AUTO`/`FORCE` — SM75 kısıtları aşağıda).
- **Aşama 4 doğrulanmış özet (`i5-11300H` + `RTX 3050 Ti` 4 GB, `no_turbo=0 @ 4.4 GHz`, Dynamic Boost `60–90 W`):** Değiştirilmemiş `b9894d9c` üzerinde **`344,0 tok/s`**'ye kadar `Qwen2.5-0.5B Q4_0` decode *(donanım farkı Aşama 1 `low-power`'a göre `+%2,19..+%8,15`; `>60W` anlık sıçramalar `0,543–0,771 s` / `3–4` örnek `73,48–84,22 W`, sürekli `>=1,0 s` `>60W` `NOT_TESTED`)*. Entegre Z10-B.6 (`61c1824` vs `b9894d9c` saf yazılım farkı): **parite-nötr / regresyonsuz (`4/4 PASS`, `tok_eq=True`, `sw_d=0.0 MiB`, `ΔVRAM=0.0 MiB`)**, `132/132` CMake, `20/20` C++ paketi, `216/0` Rust testi ([`b6-integrated-final-report.md`](docs/measurements/z10b-validation/b6-integrated-final-report.md)). Önceki `G3-P` ham `1579b02` karşılaştırması: `331,8` vs `297,5 tok/s` (`+%11,5`, test edilen `Q4` configlerde `~268 MiB` düşük tepe VRAM).
- **Tek komutla Linux `x86_64` kurulumu:** `pip install --pre "zwaan-inference==0.1.1a1"` (sıfır Python bağımlılığı, `ZERO_LIBGOMP`) veya `pip install --pre "zwaan-inference[cuda]==0.1.1a1"` (ayrık CUDA 12.8 eklentisi, gömülü NVIDIA ikilisi yok). *Apache-2.0 çekirdek — Free Engine, Paid Expertise; sıfır telemetri.*

<p align="center">
  <img src="assets/branding/benchmark-overview.svg" alt="Zwaan Native vs Vanilla llama.cpp 1579b02 Decode Hızı ve Tepe VRAM grafiği">
</p>

## Neden Zwaan?

Tüketici sınıfı ekran kartları (4–8 GB VRAM), kolayca sığan küçük modeller ile PCIe darboğazına veya OOM hatasına takılan büyük MoE / uzun bağlamlı modeller arasında sıkışır. Zwaan üç somut mühendislik problemine odaklanır:

- **Dinamik donanım farkındalıklı planlama:** Bellek ayırmadan önce GGUF meta verisini, fiziksel GPU topolojisini (CUDA/Vulkan arası PCI bus tekilleştirme), sistem RAM'ini, swap, cgroup limitlerini ve Linux PSI metriklerini okur; sığmayacak planları yükleme ortasında çökmek yerine gerekçeli bütçe raporuyla reddeder.
- **Yerel (native) yürütme kontrolü:** Kendi C99 ABI'sine ([`include/zwaan_engine.h`](include/zwaan_engine.h)), GGUF yükleyicisine, buffer pool'una, KV önbelleğine, BPE tokenizer'ına ve yürütme yaşam döngüsüne sahiptir; desteklenen modellerde `libllama` bağımlılığı olmadan doğrudan GGML hesaplama altyapısı üzerinde çalışır.
- **Düşük VRAM heterojen bellek optimizasyonları:** Kısıtlı VRAM'li GPU'larda büyük MoE modelleri için katman öncelikli çift tamponlu prefill (P3), dinamik RAM residency kontrolü ve kademeli host/GPU KV yerleşimi sunar.

## Hızlı Başlangıç

### 1. Linux `x86_64` Kurulumu (Yerel Wheel — `libllama` Yok)

Ön derlenmiş Linux `x86_64` `zwaan-inference` wheel paketi (`manylinux_2_28_x86_64`); `libzwaan_native_{core,runtime,engine}` C++/GGML CPU çalışma zamanını (`ZERO libllama`), `zwaan` CLI'ını, `zwaand` daemon'ını ve sıfır dış bağımlılıklı `NativeEngine` / `ZwaanClient` Python API'lerini tek pakette sunar:

```bash
pip install --pre "zwaan-inference==0.1.1a1"
zwaan --version
zwaan plan --model /yol/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

Python üzerinden doğrudan yerel (`libllama`'sız) Qwen2 çıkarımı (greedy argmax yanında tohumlu stokastik `SamplingParams` desteğiyle):

```python
from zwaan import NativeEngine, SamplingParams

with NativeEngine() as engine:
    with engine.load_model("/yol/qwen2.5-0.5b-instruct-q4_k_m.gguf") as model:
        print(model.generate("KV önbellek sayfalama mantığını 3 cümlede açıkla:", max_tokens=64, sampling=SamplingParams(temperature=0.0)))
```

Veya paketle gelen CLI üzerinden:

```bash
zwaan chat --engine inprocess --engine-backend native --model /yol/qwen2.5-0.5b-instruct-q4_k_m.gguf --temp 0 --max-tokens 64 "KV önbellek sayfalama mantığını 3 cümlede açıkla."
```

> **Platform ve CUDA kapsamı (`v0.1.1-alpha.1`):**
> - **Linux `x86_64` CPU (`v0.1.1-alpha.1`):** Varsayılan PyPI `manylinux_2_28_x86_64` wheel içinde gelir (`pip install --pre "zwaan-inference==0.1.1a1"`; `Apache-2.0` + GGML `MIT`, sıfır `libllama`, sıfır `libgomp`). Release wheel CI'da `-DGGML_OPENMP=OFF` ve `GGML_CPU_ALL_VARIANTS=ON` ile derlenir.
> - **Linux `x86_64` NVIDIA CUDA (`v0.1.1-alpha.1`):** Ayrı CUDA 12.8 eklenti paketi (`zwaan-inference-cuda==0.1.1a1`, yalnızca `zwaan_cuda/_lib/libggml-cuda.so`, NVIDIA ikilileri paketlenmez): `pip install --pre "zwaan-inference[cuda]==0.1.1a1"`. ZAEF GLM opt-in (`default-OFF`) ve Z10-F doğrulaması **Colab Tesla T4 (SM 7.5, CUDA `13.0`)** üzerinde koştu; release paketi **CUDA `12.8`** hedefler. RTX 3050 Ti (SM 8.6) `v0.1.1-alpha.1` için tekrarlanmadı.
> - **Windows `x86_64` (`v0.1.1-alpha.1`, GitHub Releases taşınabilir ZIP):** Ayrı CPU (yalnızca barındırılan CI) ve CUDA 12.8 (**yalnızca derleme CI**; `75-virtual;80-virtual;86-real;89-real`) taşınabilir ZIP arşivleri (PyPI Windows wheel yok). Önceki `v0.1.0-beta.2` fiziksel testi yalnızca **RTX 3050 Ti 4 GB (SM 8.6)** + `Qwen2.5-0.5B-Instruct Q4_0` kapsamındaydı (`SM 7.5`/`8.0`/`8.9`, Z6–Z10-F ve ZAEF GLM opt-in değişiklikleri Windows'ta fiziksel `NOT_TESTED`). Harici NVIDIA sürücüsü, `vc_redist.x64.exe` ve CUDA 12.8 runtime DLL'leri gerektirir. Bkz. [Windows Kurulumu](docs/installation/windows.md).
> - **macOS `arm64` ve `x86_64` (`v0.1.1-alpha.1`, deneysel — yalnızca barındırılan CI CPU):** GitHub Releases'ta imzasız, notarize edilmemiş taşınabilir `.tar.gz` arşivleri (macOS PyPI wheel yok). CPU `macos-15` ve `macos-15-intel` üzerinde doğrulandı (`x86_64` Linux GCC'ye karşı **bit-exact**; fiziksel Mac `NOT_TESTED`). Metal gömülü shader'larla derlenir ancak fiziksel Mac'lerde **yalnızca derleme / `NOT_TESTED`** durumundadır. Bkz. [macOS Kurulumu](docs/installation/macos.md) ve [macOS Uyumluluk Matrisi](docs/architecture/macos-compatibility-matrix.md).
> - **Linux ARM64, ROCm:** ön derlenmiş yerel ikililer desteklenmez — sdist kurulumu yalnızca saf Python `ZwaanClient` HTTP/SSE istemci SDK'sını kurar.

### 2. Kaynaktan Derleme (CUDA, Referans Backend veya Geliştirme)

```bash
git clone https://github.com/zwaan-labs/zwaan-inference.git
cd zwaan-inference
cargo build --manifest-path rust/Cargo.toml --release --bins
./scripts/install_zwaan.sh
```

Bağımsız yerel CUDA/CPU CMake derlemeleri ve isteğe bağlı geçici `llama.cpp` referans adaptörü için [Kaynaktan Derleme](docs/installation/building-from-source.md) rehberine bakın.

### 3. OpenAI Uyumlu Daemon (`zwaand`) ve HTTP/SSE İstemcisi

```bash
zwaan start --engine inprocess --engine-backend native --model /yol/qwen2.5-0.5b-instruct-q4_k_m.gguf --num-ctx 2048 --port 8090 --wait
```

```python
from zwaan import ZwaanClient

client = ZwaanClient("http://127.0.0.1:8090")
for ev in client.chat_stream([{"role": "user", "content": "KV önbellek sayfalama mantığını 3 cümlede açıkla."}], temperature=0.0):
    if ev.event == "token":
        print(ev.data["content"], end="", flush=True)
```

## Desteklenen Mimariler

Tam 15 boyutlu / 20 ailelik matris: [`docs/architecture/z8-capability-matrix.md`](docs/architecture/z8-capability-matrix.md) ve [`docs/guides/matrices-and-limitations.md`](docs/guides/matrices-and-limitations.md). *(Aşağıdaki işaretleyiciler Z10-F entegrasyonu sonrasında `tools/validation/generate_compat_docs.py` tarafından güncellenmek üzere ayrılmıştır.)*

<!-- GENERATED:COMPAT_TABLE_START -->
<!-- Generated from docs/architecture/compatibility-registry.json (rev 2026-12-28, baseline 0f5fc9d) -->

| Status | Count | Representative Architectures (`general.architecture`) |
| --- | ---: | --- |
| `VERIFIED_REAL_MODEL` | 45 | `olmo`, `olmo2`, `olmoe`, `openelm`, `ernie4_5`, `starcoder2`, `bloom`, `gptneox`, `bert`, `jina-bert-v2`, *(+35 more)* |
| `VERIFIED_SYNTHETIC` | 112 | `jamba`, `afmoe`, `arcee`, `nanbeige`, `baichuan`, `ernie4_5-moe`, `starcoder`, `seed_oss`, `codeshell`, `cohere2`, *(+102 more)* |
| `PARTIAL` | 2 | `gemma4-moe`, `plamo2` |

*Total tracked canonical entries: **159** (33 reusable primitives, 44 `ggml_type` enums from pinned GGML `1579b02`). Full matrix: [`docs/architecture/compatibility-registry.json`](docs/architecture/compatibility-registry.json).*
<!-- GENERATED:COMPAT_TABLE_END -->

> Yerel yürütme asla sessizce referans backend'e düşmez; kaynak model dosyaları her zaman salt okunurdur (`D-10`). Çoklu GPU (`zwaan_mgpu_*`) ve dağıtık (`zwaan_core::distributed`) modülleri **yalnızca `VERIFIED_SYNTHETIC`**'tir — fiziksel çoklu GPU **`HARDWARE_BLOCKED` / `NOT_TESTED`** durumundadır.

## Donanım Destek Matrisi

| Donanım / Backend | Durum | Doğrulama Kapsamı |
| --- | --- | --- |
| **NVIDIA CUDA (RTX 3050 Ti 4 GB, SM 8.6)** | **Destekleniyor (`VERIFIED`)** | Ana test GPU'su; yerel Qwen2 (Z0.2 + Z1.0/Z1.1 + PyPI wheel) + referans Gemma-4 / Qwen4 |
| **NVIDIA CUDA (Tesla T4 SM 7.5)** | **`VERIFIED` (`COLAB_INDEPENDENT_HW`, `is_rtx_3050_ti: false`)** | RTX 3050 Ti `SM86`'dan kesin olarak ayrı (toplam `9,86 CU`, `994,79 CU` kaldı, `session_terminated: true`, `0` aktif): **34-ckpt** `33/34 OK` (`1/34 CPU_ONLY_OK` `plamo2`; Wave 3A `mmnga/plamo-2-1b-gguf` `Q8_0` dosyasının upstream `llama.cpp 1579b02`'de de `nonfinite=100.000/100.000` ürettiğini doğruladı, `plamo2` tokenizer temiz yüklendi); Wave 3A `pr33386` sonrası (`f43162f`) sıfır regresyon, `lfm2` NeoX sonrası `16/16` birebir (`cos=1.0` CPU / `0.99985` GPU), `5/10` yeni HF OK (`bge_small`, `nomic_embed`, `jina_small`, `embeddinggemma`, `lfm3` `121,22 dec / 2.438,52 pp`), `#39` KV reuse (`mig_rc=[8,0]` GPU->host `UNSUPPORTED`); ModernBERT `ChrisGVE` kosinüs **`0.99276699`** (`>=0.99` PASS). `Qwen4-35B-A3B UD-Q4_K_M` (`ec_slots=2048`, `100 tok/s` yalnızca araştırma hedefidir): R3 `ctx=8192/512` `25,50 tok/s` tepe (`22,47` ort., `oo=0 13,135` ile `32/32`); Faz D Bölüm 1 (`6b`'de `SESSION_DEAD`) `oo=0`'a göre `+%24,1`/`-%11,2`/`+%42,7`; Adım 2 `ec_slots` A/B/A sıra etkisini çözdü (`16,68` vs `17,17`), gerçek `blk.40` `NativeMtpDrafter` `15/15 rc=0` (`%50,0–%100,0` kabul, daha yavaş `3,35–5,14`). Faz 2 (`0,83 CU`): `dflash2` `probe==load` düzeltildi (`"missing DFlash2 tensor: enc_output_norm.weight"`), `AUTO` `15/15 rc=0`, `save_recurrent_snapshot` `xfer_us` ortaya çıktı (`672–946` / `399–803` / `2.120–2.714 ms`). **`[UNVERIFIED]`:** `ablation_groups` `max_wait_s=900` sınırına takıldı, 32-tok ufkunda `fallback_events=0`, `editing k=1 (draft_len=0)` `pos=29` ve `nl k=4` `pos=1` MoE top-`k` sapmaları. Bkz. [`closure-phase-d-spec-v2/SUMMARY.md`](docs/measurements/z10f-colab-sm75/closure-phase-d-spec-v2/SUMMARY.md). |
| **NVIDIA CUDA (L4 SM 8.9 / A100 SM 8.0)** | **Çoklu mimari derlendi (fiziksel `NOT_TESTED`)** | CUDA 12.8 PTX/SASS hedeflerine dahil; fiziksel yerel matris **`HARDWARE_BLOCKED` / `NOT_TESTED`** (`#42`) |
| **CPU x86_64 (Linux, AVX2)** | **Destekleniyor (`VERIFIED`)** | Yerel GGUF yükleyici, tokenizer, Qwen2 CPU yürütme, Rust CI |
| **Windows x86_64 CPU (MSVC, AVX2)** | **`beta.2` sonrası `NOT_TESTED`** (barındırılan CI doğrulandı) | `windows-x86_64-cpu.zip` (GitHub Releases; PyPI Windows wheel yok). Önceki `v0.1.0-beta.2` Qwen2.5-0.5B `Q4_0` teacher-forced Linux CPU karşılaştırması: `15/16` (`fa=true`, tepe fark `0.675467`, adım-12 farkı `0.022440`), `16/16` (`fa=false`) |
| **Windows x86_64 CUDA 12.8 (RTX 3050 Ti SM 8.6)** | **`beta.2` sonrası `NOT_TESTED`** (derleme CI) | `windows-x86_64-cuda.zip` (harici sürücü + VC++ redist + CUDA 12.8 runtime DLL'leri; `beta.2`'de CUDA 13.5 birlikte kurulum ve `Qwen2.5-0.5B Q4_0` `16/16` teacher-forced doğrulandı). Gömülü `SM 7.5`/`8.0`/`8.9` ve Qwen2 dışı Windows koşuları `NOT_TESTED` |
| **Intel Dahili GPU (Vulkan UMA)** | **Deneysel (keşif `VERIFIED`)** | UMA sınıflandırma ve PCI tekilleştirme doğrulandı; P3/S1 RAM->RAM kopyaları kapalı |
| **AMD ROCm / HIP** | **Yalnızca derleme (donanımda `NOT TESTED`)** | HIP uyumluluk katmanı derleniyor; fiziksel donanım doğrulaması bekleniyor |
| **NVIDIA Blackwell (SM 10.0/12.0)** | **`NOT TESTED`** | Henüz fiziksel donanım erişimi yok |
| **Apple Silicon (`arm64` macOS CPU)** | **Deneysel (barındırılan CI CPU `VERIFIED`)** | `macos-15` (`Qwen2.5-0.5B Q4_0`, 47 ABI sembolü, sıfır `libllama`). Linux CPU'ya karşı: `12/13` teacher-forced (`fa=true`, adım-12 farkı `0.02244`, tepe fark `0.678622`), `16/16` (`fa=false`). İmzasız/notarize edilmemiş `.tar.gz`; fiziksel Mac `NOT_TESTED` |
| **Apple Silicon (`arm64` macOS Metal)** | **`EXPERIMENTAL` / `NOT_TESTED`** | Gömülü shader'larla (`libggml-metal.so`) derlenir; barındırılan CI'da `MTL0` `integrated_uma` keşfi doğrulandı (tavsiye edilen working set), `FlashAttention` (`GGML_PREC_F32`) paravirtual Metal'de fail-closed döndü. Fiziksel Apple Silicon doğrulaması aranıyor |
| **Intel macOS (`x86_64` CPU)** | **Deneysel (barındırılan CI CPU `VERIFIED`)** | `macos-15-intel` (AVX2 taşınabilir, `Qwen2.5-0.5B Q4_0`, sıfır `libllama`). Linux CPU'ya karşı `fa=true` ve `fa=false`'ta **bit-exact (`0.0`, `16/16`)**. İmzasız `.tar.gz`; fiziksel Mac `NOT_TESTED`; runner Ağu/Kas 2027'de kapanıyor |
| **Intel macOS (`x86_64` Metal)** | **`EXPERIMENTAL` / `NOT_TESTED`** | Gömülü shader'larla (`libggml-metal.so`) derlenir; paravirtual Metal `FlashAttention` (`GGML_PREC_F32`) üzerinde fail-closed döndü |

Ayrıntılar: [Donanım Uyumluluk Matrisi](docs/hardware/compatibility.md).

## Performans Özeti

Zwaan; **Yerel Motor**, **Yamalı Referans Motor** ve **Ham Upstream `llama.cpp`** sonuçlarını birbirine karıştırmadan, soğuk ve sıcak önbellek koşullarını ayrı raporlar. Aşağıdaki ölçümlerin tamamı **RTX 3050 Ti Laptop GPU (4 GB VRAM, SM 8.6), 32 GiB RAM, Linux x86_64** üzerinde alınmıştır.

### 1. Yerel Motor vs. Ham Upstream `llama.cpp` (`1579b02`) — `Qwen2.5-0.5B-Instruct` (`VERIFIED`)

Eşleştirilmiş karşılaştırma: **RTX 3050 Ti Laptop GPU (4 GB VRAM, SM 8.6), Intel i5-11300H (4 iş parçacığı), 32 GiB RAM, Linux x86_64**, `ngl=99`, `FlashAttention` AÇIK, kuantize KV'de simetrik Walsh-Hadamard rotasyonu, iş yükü başına `n=5` döndürülmüş ayna tekrar, sıcak ve soğuk page cache kesin olarak ayrı. Ham veriler: [`v3_integration_perf_gate.json`](docs/measurements/v3-integration/v3_integration_perf_gate.json) (`zwaan_engine.h` üzerinden entegre `libzwaan_native_engine.so`), [`c1_final_three_arm_matched.json`](docs/measurements/g3p-perf-sprint/c1_final_three_arm_matched.json) (tam 19 iş yüklü G3-P C1 matrisi) ve [`G3P_FINAL_REPORT.md`](docs/measurements/g3p-perf-sprint/G3P_FINAL_REPORT.md).

- **Doğrulanmış bulgular (yalnızca RTX 3050 Ti 4 GB üzerinde `Qwen2.5-0.5B-Instruct`, `n=5`, vs. ham `llama.cpp` `1579b02` kapsamındadır):**
  - Entegre yerel `Q4_0` (`256p`) decode medyanı **`331,8 tok/s`** — GPU-tarafı greedy argmax ile ham `llama.cpp` `1579b02`'ye (`297,5 tok/s`) göre **`+%11,5` daha hızlı** (G3-P C1 `15p`'de `332,7 tok/s`), her token'da tüm `608 KiB` kelime dağarcığı logitleri CPU'ya kopyalansa bile **`+%2,2` – `+%5,4`** daha hızlı (`Q4_0` `312,4` vs. `296,4`; `Q4_K_M` `275,5` vs. `264,0`; `F16` `140,6` vs. `137,5 tok/s`).
  - **Prefill şeffaflığı (Zwaan'ın ham `llama.cpp` gerisinde kaldığı yerler):** tek seferlik ilk çağrı sıcak prefill sürelerinde ilk cuBLAS/VMM başlatma maliyeti (`~4–14 ms`) nedeniyle ham `1579b02`'nin **`%3,7–%11,9` gerisinde** kalır (`F16` `3.123,5` vs. `3.287,9`; `Q4_0` `256p` `7.013,7` vs. `7.965,3`; `Q4_K_M` `256p` `4.448,9` vs. `4.892,8`; `Q4_0` `2048p` `12.175,7` vs. `12.656,6`; `Q4_K_M` `4096p` `10.507,1` vs. `10.910,0`; kararlı durum `Q4_0` `256p` `13.868–14.146 tok/s`); soğuk disk prefill ise tembel CPU `token_embd` mmap sayfa hataları nedeniyle daha yavaştır (`1.860,3` vs. `3.307,5 tok/s`).
  - Test edilen `Q4_0` / `Q4_K_M` (`n_ctx=2048`, `n_ubatch=512`) yapılandırmalarında **`~268 MiB` daha düşük tepe VRAM** (`408 / 450 MiB` vs. `676 / 718 MiB`). Ayırma düzeyinde kök neden: ham `llama.cpp` `sched_reserve` fonksiyonu `n_outputs = n_ubatch = 512` logit tamponu ayırırken (`305,77 MiB` compute buffer, 151.936 kelime dağarcıklı Qwen2.5), Zwaan Yerel `n_outputs = 1` ayırır (`34,01 MiB`, yalnızca çoklu çıktı `logits_mask` istendiğinde dinamik büyütür). Bu kazanç `~(n_ubatch - 1) × n_vocab × 4 B` ile ölçeklenir ve daha küçük kelime dağarcıklı modellere sabit bir kazanç olarak **genellenemez**.
  - **`1,30–1,55×` daha hızlı sıcak model yükleme** (`Q4_0` / `Q4_K_M` üzerinde `208–223 ms` vs. `310–324 ms`, B5 basınç-kapılı page-cache düzeltmesi sonrası) ve **`-%4,0` daha hızlı soğuk yükleme + TTFT** (`1.508,2 ms` vs. `1.571,1 ms` `Q4_K_M`).
  - **`7/7` entegre greedy çıktı hash eşliği** (G3-P C1'de `19/19` + `801/801` bit-birebir ara tensör + `72/72` KV tensörü + `22/22` tokenizer eşliği + `10/10` dikkat/KV matrisi) ve **sıfır `libllama` bağımlılığı**.

| İş Yükü (`Qwen2.5-0.5B-Instruct`, `n=5` medyan) | Ham `llama.cpp` (`1579b02`) Decode / Prefill | Zwaan Yerel (`libzwaan_native_engine`, `0` `libllama`) Decode / Prefill | Ham'a Göre Decode | Sıcak/Soğuk Yükleme (Ham → Zwaan) | Tepe VRAM (Ham → Zwaan) | Eşlik |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `F16` + `F16` KV, `256p/64d` (sıcak) | `138,1` / `3.287,9 tok/s` | **`144,2`** / `3.123,5 tok/s` | **`+%4,3`** (`+%2,2` tam logit) | `553,6` → **`427,0 ms`** | `1.304` → **`1.034 MiB`** | Birebir hash |
| `Q4_0` + `F16` KV, `256p/64d` (sıcak) | `297,5` / `7.965,3 tok/s` | **`331,8`** / `7.013,7 tok/s` | **`+%11,5`** (`+%5,4` tam logit) | `309,7` → **`208,5 ms`** | `676` → **`408 MiB`** | Birebir hash |
| `Q4_K_M` + `F16` KV, `256p/64d` (sıcak) | `266,4` / `4.892,8 tok/s` | **`291,9`** / `4.448,9 tok/s` | **`+%9,5`** (`+%4,3` tam logit) | `323,2` → **`222,2 ms`** | `718` → **`450 MiB`** | Birebir hash |
| `Q4_K_M` + `Q8_0` KV (rot), `256p/64d` (sıcak) | `256,7` / `4.608,1 tok/s` | **`280,6`** / `4.258,1 tok/s` | **`+%9,3`** | `322,6` → **`220,8 ms`** | `712` → **`444 MiB`** | Birebir hash |
| `Q4_0` + `F16` KV, `2048p/64d` (sıcak) | `280,4` / `12.656,6 tok/s` | **`311,4`** / `12.175,7 tok/s` | **`+%11,0`** | `312,8` → **`207,8 ms`** | `684` → **`414 MiB`** | Birebir hash |
| `Q4_K_M` + `F16` KV, `4096p/64d` (sıcak) | `242,6` / `10.910,0 tok/s` | **`264,4`** / `10.507,1 tok/s` | **`+%9,0`** | `324,2` → **`222,8 ms`** | `752` → **`482 MiB`** | Birebir hash |
| `Q4_K_M` + `F16` KV, `256p/64d` (**soğuk** disk) | `254,0` / `3.307,5 tok/s` | **`263,6`** / `1.860,3 tok/s`\* | **`+%3,8`** | `1.493,7` → **`1.370,6 ms`** | `718` → **`450 MiB`** | Birebir hash |

*\*Dürüst kapsam ve sınırlar:*
- **Genel olarak `llama.cpp`'den hızlı olma iddiası değildir:** Bu yerel ölçümler yalnızca RTX 3050 Ti 4 GB üzerinde `Qwen2.5-0.5B-Instruct` ve `llama.cpp` `1579b02` revizyonu için geçerlidir; daha büyük modellere, test edilmemiş GPU'lara veya daha yeni upstream sürümlere genellenemez.
- **Soğuk prefill vs. soğuk yükleme+TTFT:** Zwaan `token_embd` tensörünü CPU'da tembel `mmap` bıraktığından soğuk diskte ilk prefill sırasında sayfa hatası oluşur (`137,6 ms` vs. `77,4 ms` TTFT); toplam soğuk `yükleme + TTFT` **`1.508,2 ms` vs. `1.571,1 ms` (`-%4,0`)** ile daha kısadır. Kararlı durum sıcak `Q4_0` `256p` prefill hızı `13.868–14.146 tok/s`'dir.
- **`Q4_0` KV önbelleği deneyseldir (varsayılan değildir):** Yerel motor `F16` KV ile başlar; Walsh-Hadamard rotasyonlu `Q8_0` KV 0.5B modelde `%97,7` teacher-forced greedy eşliği verirken, `Q4_0` KV küçük model kalite kaybı nedeniyle deneysel kalır.

### 2. Düşük VRAM Heterojen MoE Prefill (Eski Yamalı Referans Motor — Yerel Motor DEĞİLDİR, `VERIFIED`)

> **Ayrım Notu:** Aşağıdaki tarihsel MoE sonuçları **geçici yamalı `llama.cpp` referans backend'i** üzerinde alınmıştır; `libllama`'sız yerel Zwaan motoru sonuçları **değildir** (yerel `olmoe`/`gemma4` MoE yürütmesi artık Z4–Z8 ile sunulmaktadır; `qwen4exp` `>=48 GB` RAM gerektirdiğinden `PARTIAL` durumundadır). Ölçümler **aynı yamalı referans ikilisinde P3 KAPALI vs. P3 AÇIK** karşılaştırmasıdır; ham upstream `llama.cpp` karşılaştırması değildir. Ham rapor: [`g0-paired-verification.md`](docs/measurements/g0-correctness-and-safety/g0-paired-verification.md).

| Model ve Yapılandırma (4 GB VRAM) | Önbellek | P3 KAPALI (Batch-Major) | P3 AÇIK (Layer-Major Oto) | Sıcak Decode | Tepe VRAM | Doğruluk |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Gemma-4-26B` `Q4_0`, `32K Q8_0` KV, `7.466p` | Sıcak | `115,52 s` (`64,7 tok/s`) | **`10,44 s`** (`715,7 tok/s`, **`11,07×`**) | `19,76–20,97 tok/s` | `2.924 MiB` | `5/5` hash eşliği |
| `Qwen4-35B-A3B` `Q4_K_M`, `16K Q8_0` GPU KV, `7.390p` | Sıcak | `59,17 s` (`125,0 tok/s`) | **`21,62 s`**\* (`342,0 tok/s`, **`2,74×`**) | `18,52–19,66 tok/s` | `3.594 MiB` | `7/7` hash eşliği |
| `Qwen4-35B-A3B` `Q4_K_M`, `16K Q8_0` GPU KV, `7.390p` | **Soğuk** | `78,23 s` (`94,5 tok/s`) | **`42,23 s`** (`175,1 tok/s`, **`1,85×`**) | `21,10 tok/s` | `3.594 MiB` | Birebir eşlik |

*\*Sıcak Qwen4 P3 koşularından 1/3'ü masaüstü swap olayı (`+445,9 MiB` swap artışı) nedeniyle `35,62 s` aykırı değer vermiştir; dar RAM stres testleri tamamlanana kadar Qwen4 P3 isteğe bağlı kalır.*

## Mimari

```mermaid
flowchart TD
    subgraph Consumers["Kullanıcı Arayüzleri"]
        CLI["zwaan CLI"]
        DAEMON["zwaand Daemon (OpenAI /v1/* + SSE)"]
        PY["zwaan Python SDK (yalnızca stdlib)"]
        CABI["C99 Açık ABI (include/zwaan_engine.h)"]
    end

    subgraph ControlPlane["Rust Kontrol Katmanı (rust/)"]
        HW["Donanım Keşfi (PCI tekilleştirme, VRAM/RAM/PSI/cgroup)"]
        PLAN["Yürütme ve Bellek Planlayıcı"]
        FFI["Güvenli RAII FFI Köprüsü (Send + !Sync)"]
        HW --> PLAN --> FFI
    end

    subgraph NativeEngine["Zwaan Yerel Motoru (libllama / libmtmd / liburing YOK)"]
        NABI["libzwaan_native_engine (47 dondurulmuş C ABI v1 sembolü)"]
        NEXT["libzwaan_native_ext (57 isteğe bağlı C ABI sembolü)"]
        NRT["libzwaan_native_runtime (Graf, KV, Tokenizer, Spec/Engram)"]
        NCORE["libzwaan_native_core (GGUF Yükleyici, BufferPool, Residency)"]
        NEXT -.-> NABI
        NABI --> NRT --> NCORE
    end

    subgraph Reference["Geçici Referans Adaptör"]
        REF["libzwaan_engine.so / llama-server (Doğrulama Referansı)"]
    end

    subgraph Substrate["Değiştirilebilir Hesaplama Altyapısı"]
        GGML["libggml (CUDA / CPU / Vulkan / HIP)"]
    end

    CLI --> ControlPlane
    DAEMON --> ControlPlane
    PY --> DAEMON
    CABI --> NABI
    FFI -->|"--engine-backend native"| NABI
    FFI -.->|"--engine-backend reference"| REF
    NRT --> GGML
    NCORE --> GGML
    REF --> GGML
```

Ayrıntılar: [Mimari Genel Bakış](docs/architecture/overview.md) ve [Bellek Planlaması](docs/architecture/memory-planning.md).

## Yerel ve Referans Yürütme

Yürütme **taşıma biçimi** (`--engine subprocess|inprocess`) ile motor **implementasyonu** (`--engine-backend reference|native`) birbirinden tamamen ayrıdır:

| Mod | Bayraklar | `libllama` Kullanır mı? | Rol |
| --- | --- | --- | --- |
| **Yerel In-Process** *(mevcut varsayılan)* | `--engine inprocess --engine-backend native` | **Hayır** (`readelf`/`ldd`/`nm` ile doğrulandı) | Bağımsız Zwaan motoru (9 doğrulanmış gerçek aile, `qwen4exp` kısmi, 12 sentetik aile; bkz. [Desteklenen Mimariler](#desteklenen-mimariler)) |
| **Referans In-Process** *(isteğe bağlı)* | `--engine inprocess --engine-backend reference` | Evet (`libzwaan_engine.so`) | Doğrudan C ABI geçiş yolu ve diferansiyel doğrulama |
| **Referans Subprocess** *(isteğe bağlı eski mod)* | `--engine subprocess --engine-backend reference` | Evet (`llama-server`) | Eski subprocess adaptörü (`event: token` burada `{"text": ...}`; yerel in-process `0e3a4e3` sonrası `{"content": d, "text": d}` döndürür) |

## Benchmark Metodolojisi

- Soğuk (temizlenmiş page cache) ve sıcak (RAM yerleşik page cache) koşular her zaman ayrı ölçülür ve raporlanır.
- Çoklu tekrarlarda medyan, aralık ve aykırı değerler gizlenmeden paylaşılır.
- Sayısal doğruluk (katman düzeyi fark, KV durumu, çıktı hash'i ve tokenizer eşliği) her performans iddiasının ön koşuludur.
- Ayrıntılar: [Benchmark Metodolojisi](docs/benchmarks/methodology.md) ve [`docs/measurements/`](docs/measurements/README.md).

## Kurulum ve Geliştirme

[Kaynaktan Derleme Rehberi](docs/installation/building-from-source.md) şunları kapsar:
- Yalnızca yerel derleme (`-DZWAAN_BUILD_REFERENCE=OFF`, `libllama` gerektirmez)
- Geçici referans backend derlemesi (sabitlenmiş `llama.cpp` revizyonu `1579b02545274244eb159d204218d8dfab37baf0`)
- Rust kontrol katmanı ve Python SDK geliştirici kurulumu (`pip install -e .`)
- Test çalıştırma: [Test Rehberi](docs/development/testing.md)

## Dokümantasyon

- **Z10-B Rehberleri:** [Mimari & Uyarlanabilir Kontrol (`D-02/D-10/D-11`)](docs/guides/architecture-and-adaptive-control.md) · [CLI, Python, C99 ABI & HTTP](docs/guides/cli-python-http-reference.md) · [Yapılandırma & Sorun Giderme](docs/guides/config-and-troubleshooting.md) · [Matrisler & `NOT_TESTED`](docs/guides/matrices-and-limitations.md) · [Benchmark, Güvenlik & Köken](docs/guides/benchmarks-security-and-contributing.md)
- **Kurulum ve Başlangıç:** [Hızlı Başlangıç](docs/getting-started/quickstart.md) · [Sorun Giderme](docs/getting-started/troubleshooting.md) · [Kaynaktan Derleme](docs/installation/building-from-source.md) · [Windows](docs/installation/windows.md) · [macOS](docs/installation/macos.md)
- **Teknik Şartnameler & Yönetim:** [Z8 Yetenek Matrisi](docs/architecture/z8-capability-matrix.md) · [Z8 Format/Quant Sözleşmesi](docs/architecture/z8-format-quant-contract.md) · [C99 ABI](docs/api/c-abi.md) · [`nootxlm` Protokolü](docs/benchmarks/nootxlm-matched-comparison-protocol.md) · [Z10-B Güvenlik & Köken](docs/security/b5-security-provenance-report.md) · [Z10-B Yol Haritası](docs/plans/z10a-z10b-implementation-roadmap.md) · [B.8 RC Hazırlığı](docs/plans/z10b-release-readiness.md)
- **Politikalar, Taslaklar ve Tarihçe:** [ARGUS'tan Geçiş](docs/development/migration-from-argus.md) · [v0.1.1-alpha.1 Notları](docs/releases/v0.1.1-alpha.1.md) · [v0.1.0-beta.6 Notları](docs/releases/v0.1.0-beta.6.md) · [v0.1.0-beta.5 Notları](docs/releases/v0.1.0-beta.5.md) · [v0.1.0 Sürüm Taslağı *(yayımlanmadı)*](docs/releases/v0.1.0-draft.md) · [Z10-F Dokümantasyon Denetimi](docs/plans/z10f-documentation-audit.md) · [AI Politikası](AI_POLICY.md) · [Ajan Rehberi](AGENTS.md) · [Güvenlik](SECURITY.md)

*Gözlemlenen vs. uygulanan güvenlik uyarısı (`D-11`):* "A sampled measurement is not proof that a resource floor was continuously maintained." *(Örneklenmiş bir ölçüm, bir kaynak tabanının sürekli korunduğunun kanıtı değildir.)*

## Yol Haritası

- **G0–G3 (Tamamlandı):** Doğruluk/güvenlik kapıları, backend-bağımsız C99 ABI, yerel GGUF yükleyici ve buffer pool, Qwen2 dense (`F16`/`Q4_0`/`Q4_K_M`) üzerinde ilk `libllama`-bağımsız yerel çıkarım.
- **G3-P (Tamamlandı):** Tek-bölümlü saf-GPU decode, sabitlenmiş asenkron aktarım, GPU-tarafı greedy argmax + tembel logitler, Walsh-Hadamard kuantize KV rotasyonu ve basınç-kapılı page-cache yönetimi (`Qwen2.5-0.5B-Instruct` üzerinde ham `1579b02`'ye göre `+%4,3` – `+%11,5` decode, `19/19` eşlik; bkz. [`G3P_FINAL_REPORT.md`](docs/measurements/g3p-perf-sprint/G3P_FINAL_REPORT.md)).
- **Z3 (`v0.1.0-alpha.5`, Tamamlandı, bağımsız denetlendi):** Sürekli batching ve uyarlanabilir istek zamanlayıcı (`zwaan_core::scheduler`, 8 durumlu yaşam döngüsü, nesil güvenli `SeqSlot`, parçalı prefill, karma/aşamalı batching, sınırlı çıkış tamponları, istek başına iptal), eklemeli salt-okunur `zwaan_context_get_exec_stats` (`47` C ABI v1 sembolü) ve CPU, SM 8.6 ve SM 7.5 üzerinde teacher-forced batch-order doğrulaması (`0` Z3-vs-`alpha.4` uyuşmazlığı). Belgelenmiş kısıtlar (GGML FA FP16 birikimi `#35`, MMQ `initcheck` `#36`, uzun prompt/staggered ödünleşimleri) için [`docs/releases/v0.1.0-alpha.5.md`](docs/releases/v0.1.0-alpha.5.md) dosyasına bakın.
- **Z4.1–Z4.3b (`v0.1.0-beta.1`, Tamamlandı ve Yayımlandı):** Çoklu mimari yerel graflar (`qwen2`, `qwen3`, `llama`, `gemma3`, `olmoe`, `gemma4` dense/MoE), hibrit DeltaNet/HC/QSA/PLE tekrarlayan durum (`qwen35`, `qwen4exp`), heterojen PagedKV (`#52`) ve isteğe bağlı katman öncelikli MoE streaming. Bkz. [`docs/releases/v0.1.0-beta.1.md`](docs/releases/v0.1.0-beta.1.md) ve [`docs/architecture/z4-architecture-matrix.md`](docs/architecture/z4-architecture-matrix.md).
- **Z4.4 (`v0.1.0-beta.2`, Tamamlandı ve Denetlendi):** Native Windows x86_64 CPU/CUDA 12.8 desteği, otomatik Windows CI ve taşınabilir ZIP release pipeline'ları, izole `win-v1` CUDA cache kimliği (`build_windows_cuda.cmd` dahil), sürüm/tag tutarlılık kontrolleri, teacher-forced parity ve top-1/top-2 marj raporlaması, GPU-impact sınıflandırıcısı ve doğrulama scripti. Takip: `#64` (ilgili `#42`). Bkz. [`docs/releases/v0.1.0-beta.2.md`](docs/releases/v0.1.0-beta.2.md).
- **Z4.5 (`v0.1.0-beta.3`, PR `#70`, `#67`):** Deneysel macOS `arm64`/`x86_64` CPU çalışma zamanı (barındırılan CI doğrulandı, `x86_64` Linux GCC'ye karşı bit-exact), deneysel Metal entegrasyonu (`MTL0` registry-name sınıflandırması ve Apple Silicon `integrated_uma` temeli; fiziksel Mac'lerde GPU çıkarımı `NOT_TESTED`), imzasız üç platformlu release otomasyonu, gizlilik güvenli `validate-macos.sh` topluluk testi ve küçük takipler (`#46`, `#68` Gap 2, `#69` L1/L3/L5). Bkz. [`docs/releases/v0.1.0-beta.3.md`](docs/releases/v0.1.0-beta.3.md) ve [`docs/architecture/macos-compatibility-matrix.md`](docs/architecture/macos-compatibility-matrix.md).
- **Z5 (`v0.1.0-beta.4`, PR `#74`, `#29`):** Çok iş parçacıklı DDR ölçümü destekli uyarlanabilir planlayıcı (`zwaan plan --adaptive`), E1 GPU D2D tekrarlayan durum gölge yedekleri (`Qwen3.5-0.8B` SM 8.6 CUDA `13.5`: `8.10×` decode / `4.04×` prefill, `32/32` bit-exact), isteğe bağlı E2 (`ZWAAN_SCHED_OP_OFFLOAD=0`) ve E4 (`ZWAAN_CPU_REPACK=1`, yalnızca `Q4_0`/`Q4_K`; `Q2_K` devre dışı), `#68` native `f16` KV varsayılan düzeltmesi, `#48` CUDA cache `--require-provenance`, hibrit çoklu dizi taşıma rollback (`690/690`) ve `#72` rekabet analizi. Bkz. [`docs/releases/v0.1.0-beta.4.md`](docs/releases/v0.1.0-beta.4.md) ve [`docs/measurements/z5-baseline-post-reboot/REPORT.md`](docs/measurements/z5-baseline-post-reboot/REPORT.md).
- **Z5.1 / Z5.2 (`beta.4` sonrası `main` üzerinde tamamlandı):** Yalnızca native geçiş (üretimden yamalı `llama.cpp` çıkarıldı, GGUF/GGML korundu), CUDA Graph `910` ofset gruplama (`#34`), canlı `zwaan doctor` (`#46`), native `zwaan bench --share` (`#40`), çapraz platform CI sağlamlaştırma.
- **Z6 (`v0.1.0-beta.5`, PR `#84`/`#89`/`#90`/`#91`/`#92`/`#95`/`#97`/`#98`/`#99`/`#100` @ `293fc970`):** Yamasız kalıcı CPU thread pool (`poll=5`, sıfır `libgomp`), VRAM hot-expert cache ve split-tier MoE decode, SWA ring KV, ISA probu ve P-core affinity, MIT PR `#33386` `Q4_0` repack yaması, depolama destekli PLE ve Qwen4 hibrit split decode, A2 repack geri kazanımı ve `initcheck` `280 -> 0`, dinamik güvenlik tabanı telemetrisi ve paylaşımlı çok adaylı uyarlanabilir yerleşim (`#96`). Bkz. [`docs/releases/v0.1.0-beta.5.md`](docs/releases/v0.1.0-beta.5.md) ve [`docs/measurements/z6-final-report/REPORT.md`](docs/measurements/z6-final-report/REPORT.md).
- **Z7–Z10-B (`sprint/z10b-integrated` @ `61c1824`):** Z7.7 (`#110`/`#111`), Z9 (`#112`, sentetik çoklu GPU/dağıtık temel), Z8 (`#113`, 9 gerçek aile, `52/52` birebir tokenizer, `n_cpu_moe`/`P3` C ABI, `prune_shared`) ve Z10-B.1–B.6 entegre edildi (`132/132` CMake, `20/20` C++ paketi, `216/0` Rust, `4/4` Aşama 4 parite-nötr A/B/A, `D-11` Deney A/B `3/3 PASS`, Deney C `1/3` termal iptal `96°C` / `sw_d=0.0`, Deney D `#1/#2/#3/#4/#6 PASS` / `#5/#7 NOT_TESTED` / `#8 HARDWARE_BLOCKED`). Bkz. [`docs/measurements/z10b-validation/b6-integrated-final-report.md`](docs/measurements/z10b-validation/b6-integrated-final-report.md), [`docs/plans/z10a-z10b-implementation-roadmap.md`](docs/plans/z10a-z10b-implementation-roadmap.md) ve [`docs/plans/z10b-release-readiness.md`](docs/plans/z10b-release-readiness.md).
- **ZAEF GLM Tier-B/C (`v0.1.1-alpha.1`, pre-release, opt-in deneysel `default-OFF`):** `v0.1.0-beta.6` (`4598e9d`) üzerine değiştirilmemiş upstream GGML `1579b02` (**`0` GGML yaması**), dondurulmuş C99 ABI `v1` (`47/47` çekirdek + `57/57` isteğe bağlı ext sembol; `include/` içinde `0`-bayt ABI farkı), `PagedKvCache` ile `ExpertCache` arasında tek sabit bipolar fiziksel slab paylaşımı (`backing_allocations: 2 -> 1`, yalnızca `enable_glm_elastic=true` veya `ZWAAN_GLM_ELASTIC=1` ile açılır) ve fail-closed dışlamalar (multi-group EC, UMA, heterojen CPU-KV/GPU-EC, `z10f_hybrid`, `SpecTx`). **QST araştırma amaçlı `NO-GO` olarak motora dahil edilmedi.** Tesla T4 (`sm_75`, CUDA `13.0.88`, motor `c58e508`): `compute-sanitizer` **`4/4`**, canlı GPU ownership **`218/218`**, kanonik OpenMP-free ASan/LSan/UBSan **`6/6`**, 2-thread TSan **`0` uyarı**, gerçek `OLMoE-1B-7B-0924-Instruct-Q4_0` **`24/24` tam parity** (`EC->KV 2 MiB`, `KV->EC 864 MiB`, `6` mid-decode resize). Dürüst ödünleşimler (performans optimizasyonu iddia edilmez): `driver_vram_returned_bytes=0`, `n_ctx=512, max_ec_slots=256`'da `+46,0 MiB` peak VRAM, `committed_tok_s` `28,30 -> 25,39` (`-10,3%`, `ITL p99 45,25 -> 170,34 ms`, `static_rebuilds 1 -> 5`). Bkz. [`docs/releases/v0.1.1-alpha.1.md`](docs/releases/v0.1.1-alpha.1.md).
- **Z10-Final (`v0.1.0-beta.6`, pre-release, `HEAD:engine = eabe6c3b`):** Değiştirilmemiş upstream GGML `1579b02` (**`0` GGML yaması**; geçici `pr33386` `f43162f`'de kaldırıldı), **`47/47` dondurulmuş çekirdek C99 ABI + `57/57` isteğe bağlı `libzwaan_native_ext` ABI** (sıfır `libllama`/`libmtmd`/`libgomp`/`libpython`/`liburing`), **transactional `recreate_sched` ve `gallocr` aliasing düzeltmesi**, Gemma 4 katman başına FFN / double-wide MLP / looped sınır güvenliği, tam satır `ResultNorm (-1)` yakalama, attention mask dtype sağlamlaştırma, CPU-only repack offload koruması + Z4K kernel telemetrisi ve **varsayılan-KAPALI** spekülatif çözümleme (`ZWAAN_SPEC_MODE_OFF`), `ZWAAN_CPU_REPACK=off`, `ExpertCacheMode::Off`. Colab Tesla T4 `SM 7.5` (`COLAB_INDEPENDENT_HW`, CUDA `13.0`, engine tree `de694bcb`; `eabe6c3b` yalnızca `zwaan_spec_mtp.cpp:624`'te 1 satırlık macOS `static_cast<uint64_t>` içerir): ASan/LSan/UBSan **`12/12`**, zero-suppression TSan **`8/8`**, Release GPU **`13/14`** (`test_zwaan_expert_cache_gpu` P2 `max_abs=3.1941`, 4-way probe ile SM 7.5 CUDA-vs-CPU `Q4_0` kaynaklı olduğu kanıtlandı: `gpu_ref_vs_cpu_ref=3.4550`, `ec_all_vs_gpu_ref` `48/48` argmax). Önceki `6915ff8` SM 7.5 eşleştirilmiş sıcak **medyanları** (`gen=64`, 3 warm trial): `Gemma-4-26B Q4_0` `21,36 / 20,86 tok/s` vs `llama.cpp 1579b02` `oo=0` `13,53 / 12,80`; `UD-Q4_K_M` `9,41 / 20,96 / 18,78`, `UD-IQ3_XXS` `13,29 / 15,43 / 11,49`, `UD-Q4_K_XL` `14,51 / 21,16 / 20,15`. Bkz. [`docs/releases/v0.1.0-beta.6.md`](docs/releases/v0.1.0-beta.6.md).

*Gelecek Zwaan Labs ekosistem fikirleri* (henüz aktif repo değildir): `Feather` (quantization), `Wing` (donanım kernelleri), `Beak` (tokenization/sampling), `Nest` (model depolama), `Flock` (dağıtık çıkarım), `Pond` (benchmark), `Glide` (hafif sunum), `Cygnet` (uç cihazlar). Bileşenler yalnızca yeniden kullanım ve bakım maliyeti gerekçelendirdiğinde ayrılacaktır.

## Katkıda Bulunma

Katkılar, donanım raporları ve tekrarlanabilir benchmark'lar memnuniyetle karşılanır. Başlamadan önce [CONTRIBUTING.md](CONTRIBUTING.md), [SUPPORT.md](SUPPORT.md), [ACCESSIBILITY.md](ACCESSIBILITY.md), [AI_POLICY.md](AI_POLICY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [GOVERNANCE.md](GOVERNANCE.md), [Topluluk Donanım Doğrulama Programı](docs/community/hardware-validation-program.md) ve [Topluluk Standartları ve Moderasyon Kontrol Listesi](docs/community/moderation-and-community-checklist.md) belgelerini inceleyin. AI destekli ve AI ile üretilmiş katkılar, insan yazımı kodla aynı teknik sorumluluk ve doğrulama standartları çerçevesinde açıkça kabul edilir (bkz. [AI_POLICY.md](AI_POLICY.md)).

## Topluluk ve Tartışmalar

Topluluk tartışmaları [GitHub Discussions](https://github.com/zwaan-labs/zwaan-inference/discussions) üzerinde yürütülür:
[Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) ·
[Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) ·
[Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) ·
[Contributor Coordination](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/contributor-coordination) ·
[Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features) ·
[Roadmap](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/roadmap) ·
[Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a).

Yayımlanan dış tartışmalar ve yazılar ([`docs/community/outreach-tracker.md`](docs/community/outreach-tracker.md); `v0.1.0` duyuru taslakları `D-08` onayı gelmeden yayımlanmaz):
- **Reddit:** [r/LocalAIStack (4 GB VRAM'de 26B MoE)](https://www.reddit.com/r/LocalAIStack/comments/1yux9vk/running_a_26b_moe_locally_with_just_4gb_vram/) · [r/LLMDevs (donanıma uyarlanabilir motor)](https://www.reddit.com/r/LLMDevs/comments/1yux9cq/building_a_hardwareadaptive_llm_inference_engine/) · [r/LocalLLM (4 GB GPU'da 34 tok/s 26B MoE)](https://www.reddit.com/r/LocalLLM/comments/1yux5vo/running_a_26b_moe_at_34_toks_on_a_4gb_gpu/)
- **DEV Community:** [Uyarlanabilir çıkarım dersleri (4 GB GPU'da 26B MoE)](https://dev.to/zwannfrederick/running-a-26b-moe-on-a-4gb-gpu-at-34-toks-what-building-zwaan-taught-me-about-adaptive-inference-3onm) · [4 GB VRAM dizüstünde açık kaynak motor](https://dev.to/zwannfrederick/building-an-open-source-llm-inference-engine-on-a-laptop-with-4-gb-of-vram-4fbn)
- **Hacker News:** [Öğe 51060326](https://news.ycombinator.com/item?id=51060326)
- **Hugging Face Forumları:** [Host bellek kullanımını %47 azaltma (konu 194459)](https://discuss.huggingface.co/t/running-a-26b-moe-on-a-4gb-gpu-reducing-host-memory-usage-by-47-with-zwaan-inference/194459) · [4 GB VRAM dizüstünde yerel motor (konu 194039)](https://discuss.huggingface.co/t/zwaan-inference-building-a-native-llm-inference-engine-on-a-4-gb-vram-laptop/194039)

## Teşekkürler

Zwaan Inference, yeniden kullanılabilir hesaplama altyapısı olarak [GGML](https://github.com/ggml-org/ggml) kullanır (yürütme mimarisi otoritesi değil — `D-10`) ve [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) uyumluluğunu korur. [llama.cpp](https://github.com/ggml-org/llama.cpp) (`1579b02`) yalıtılmış doğrulama referansıdır. Teşekkürler: **`nootxlm`** (eşleştirilmiş 6-oturumlu benchmark protokolü + `D-11` dizi-koşul hipotezi, kontrollü toparlanma deneyi ve gözlemlenen/uygulanan güvenlik ayrımı), **Benny Labs** (`BENNY-9.3`), **Shifu / `project-zero`** (MIT çalışması; GPL/LGPL `lut_mm` hariç), **`MrDiyaRoy`** (`f43162f`'de kaldırılan tarihsel PR `#33386` MIT `Q4_0` repack tabanı) ve **`@Alias4D`** (Windows `beta.5` 32K `q4_0` raporu, `#96`). Bkz. [`NOTICE`](NOTICE) ve [`THIRD_PARTY_LICENSES.txt`](THIRD_PARTY_LICENSES.txt).

## Lisans

[Apache License 2.0](LICENSE) ile lisanslanmıştır. Çekirdek motor ücretsiz ve kısıtlamasız kalır (*Free Engine, Paid Expertise*).
