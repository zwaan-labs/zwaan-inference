<div align="center">

<img src="assets/branding/zwaan.png" width="144" alt="Zwaan Inference kuğu maskotu">

# Zwaan Inference

**Rust, C++ ve CUDA ile geliştirilmiş donanıma uyarlanabilir LLM çıkarım motoru — yerel GGUF yürütme ve heterojen bellek yönetimi.**

[![CI](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/zwaan-labs/zwaan-inference/actions/workflows/ci.yml)
[![Lisans: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Sürüm](https://img.shields.io/github/v/release/zwaan-labs/zwaan-inference?include_prereleases)](https://github.com/zwaan-labs/zwaan-inference/releases)
[![C99 ABI](https://img.shields.io/badge/C%20ABI-v1%20(libllama%20yok)-0a1633.svg)](include/zwaan_engine.h)

[Neden Zwaan?](#neden-zwaan) · [Performans](#performans-özeti) · [Hızlı Başlangıç](#hızlı-başlangıç) · [Destek](#platform-ve-model-desteği) · [Dokümantasyon](#dokümantasyon) · [Sürümler](#sürümler-ve-deneysel-özellikler) · [English](README.md)

</div>

---

Zwaan Inference, değiştirilmemiş upstream GGML `1579b02` (`0` GGML yaması) üzerinde GGUF modellerini **sıfır `libllama` ve sıfır `libgomp` bağımlılığıyla** yerel olarak çalıştırır. **Rust kontrol katmanını** (`zwaan` CLI, OpenAI uyumlu `zwaand` daemon, Z3 sürekli batching zamanlayıcısı), dondurulmuş **C99 ABI v1** arkasındaki **C++17 yürütme motoru** (`47` çekirdek sembol + `57` isteğe bağlı uzantı sembolü) ve **sıfır bağımlılıklı Python SDK** ile birleştirir. *Apache-2.0 çekirdek — sıfır telemetri.*

## Neden Zwaan?

- **Dinamik donanım farkındalıklı planlama:** Bellek ayırmadan önce GPU topolojisini (PCI bus tekilleştirme ile), VRAM, RAM, swap, cgroup limitlerini ve Linux PSI metriklerini okur; sığmayacak planları yükleme ortasında çökmek yerine açık gerekçeyle reddeder.
- **Yerel yürütme kontrolü:** Kendi C99 ABI'sine, salt okunur GGUF v2/v3 yükleyicisine, buffer pool'una, bitişik ve isteğe bağlı sayfalı KV önbelleğine, tokenizer'ına ve zamanlama yaşam döngüsüne sahiptir; GGML'yi değiştirilebilir hesaplama altyapısı olarak kullanır.
- **Düşük VRAM heterojen bellek:** 4–8 GB tüketici GPU'larından daha büyük hızlandırıcılara kadar tembel logitler (`n_outputs = 1`), GPU greedy argmax, kuantize KV rotasyonu ve isteğe bağlı MoE önbellekleme/streaming modülleriyle çalışır.

## Performans Özeti

<p align="center">
  <img src="assets/branding/benchmark-overview.svg" alt="Zwaan Yerel vs Ham llama.cpp 1579b02 Decode Hızı ve Tepe VRAM grafiği">
</p>

**Yerel motor** (`libllama` yok) ile değiştirilmemiş upstream **`llama.cpp 1579b02`** arasında eşleştirilmiş sıcak medyanlar (`gen=64`):

| Donanım | Model ve Quant | Bağlam (`n_ctx/pp/gen`) | Zwaan Decode | Upstream `1579b02` | Tepe VRAM (Ham → Zwaan) |
| --- | --- | --- | ---: | ---: | ---: |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_0` | `2048 / 256 / 64` (sıcak, `n=5`) | **`331,8 tok/s`** | `297,5 tok/s` (`+%11,5`) | `676` → **`408 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (sıcak, `n=5`) | **`291,9 tok/s`** | `266,4 tok/s` (`+%9,5`) | `718` → **`450 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (**soğuk**, `n=5`) | **`263,6 tok/s`** | `254,0 tok/s` (`+%3,8`) | `718` → **`450 MiB`** |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Gemma-4-26B` `Q4_0` | `2048 / 256 / 64` (sıcak, `n=3`) | **`20,86 tok/s`** | `12,80` (`oo=0`) / `14,27` (`oo=1`) | — |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Qwen4-35B-A3B` `UD-Q4_K_XL` | `8192 / 512 / 64` (sıcak, `n=3`) | **`20,15 tok/s`** | `14,33` (`oo=0`) / `15,76` (`oo=1`) | — |

**Kapsam ve ödünleşimler:** Dense sonuçları yalnızca RTX 3050 Ti üzerinde `Qwen2.5-0.5B-Instruct` ve `1579b02` içindir; genel bir `llama.cpp` üstünlüğü iddiası değildir. İlk çağrı sıcak prefill, `~4–14 ms` cuBLAS/VMM başlatması nedeniyle ham `1579b02`'nin `%3,7–%11,9` gerisinde kalır; soğuk prefill tembel CPU `token_embd` mmap sayfa hataları nedeniyle daha yavaştır (toplam soğuk `yükleme + TTFT` `-%4,0` daha kısadır). `~268 MiB` VRAM farkı `n_ubatch = 512` yerine `n_outputs = 1` logit tamponu ayırmaktan gelir ve `n_vocab` ile ölçeklenir. Tüm tablolar, soğuk/sıcak ayrımları, parity kısıtları ve tarihsel yamalı-referans sonuçları için: [Performans ve Benchmark'lar](docs/benchmarks/README.md).

## Hızlı Başlangıç

### Linux `x86_64` Kurulumu (CPU / CUDA)

```bash
# Yalnızca CPU yerel wheel (libllama yok, libgomp yok, Python bağımlılığı yok)
pip install --pre "zwaan-inference==0.1.1a1"

# Ayrık CUDA 12.8 eklentisi ile (sistem CUDA 12.8 runtime veya nvidia-*-cu12 gerekir)
pip install --pre "zwaan-inference[cuda]==0.1.1a1"

zwaan plan --model /yol/qwen2.5-0.5b-instruct-q4_k_m.gguf
zwaan chat --engine inprocess --engine-backend native --model /yol/qwen2.5-0.5b-instruct-q4_k_m.gguf --temp 0 --max-tokens 64 "KV önbellek sayfalama mantığını 3 cümlede açıkla."
```

### Python (`NativeEngine`) ve OpenAI Uyumlu Daemon (`zwaand`)

```python
from zwaan import NativeEngine, SamplingParams

with NativeEngine() as engine:
    with engine.load_model("/yol/qwen2.5-0.5b-instruct-q4_k_m.gguf") as model:
        print(model.generate("KV önbellek sayfalama mantığını 3 cümlede açıkla:", max_tokens=64, sampling=SamplingParams(temperature=0.0)))
```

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

Windows taşınabilir ZIP'leri, deneysel macOS arşivleri ve kaynaktan derleme için [Başlangıç](docs/getting-started/README.md) ve [Kurulum](docs/installation/README.md) rehberlerine bakın.

## Platform ve Model Desteği

| Seviye | Platformlar / Backend'ler |
| --- | --- |
| **Fiziksel Doğrulandı** | Linux `x86_64` CPU (AVX2/AVX-512), Linux NVIDIA CUDA — RTX 3050 Ti SM 8.6 *(Z10-F/`v0.1.1-alpha.1` yerelde tekrarlanmadı)* ve Tesla T4 SM 7.5 *(Colab CUDA `13.0`)*; Windows `x86_64` CPU ve SM 8.6 *(tarihsel `v0.1.0-beta.2`, yalnızca `Qwen2.5-0.5B`)* |
| **Barındırılan CI** | Windows `x86_64` CPU, macOS `arm64` CPU, macOS `x86_64` CPU *(fiziksel donanım onayı yok)* |
| **Yalnızca Derleme** | Windows `x86_64` CUDA 12.8 ZIP, macOS `arm64`/`x86_64` Metal, Linux CUDA L4 (SM 8.9) ve A100 (SM 8.0), AMD ROCm/HIP |
| **Deneysel** | Intel Vulkan UMA (keşif doğrulandı), imzasız macOS `.tar.gz`, opt-in GLM Tier-B/C, sentetik çoklu GPU ve dağıtık modüller |
| **Desteklenmiyor** | Linux ARM64 hazır wheel'ler, Windows/macOS PyPI wheel'leri, NVIDIA Blackwell (SM 10.0/12.0), fiziksel çoklu GPU, QST |

**Mimari kaydı vs. doğrulanmış modeller:** [`compatibility-registry.json`](docs/architecture/compatibility-registry.json) **`159` kayıt** içerir (`45` `VERIFIED_REAL_MODEL`, `112` `VERIFIED_SYNTHETIC`, `2` `PARTIAL` [`gemma4-moe`, `plamo2`]). Kayıt sayısını fiziksel testlerle karıştırmayın: **`56` gerçek model checkpoint kaydı** `45` CPU, `43` SM 7.5 ve `7` SM 8.6 mimarisini kapsar (`metal`/`rocm`/`vulkan` `HARDWARE_BLOCKED`). Bkz. [Donanım ve Model Uyumluluğu](docs/hardware/README.md) ve [compatibility.md](docs/hardware/compatibility.md).

## Dokümantasyon

**[Dokümantasyon Merkezi (`docs/README.md`)](docs/README.md)** ile başlayın:

| Alan | Bağlantı | Alan | Bağlantı |
| --- | --- | --- | --- |
| Başlangıç | [docs/getting-started/](docs/getting-started/README.md) | Dağıtım | [docs/deployment/](docs/deployment/README.md) |
| Mimari | [docs/architecture/](docs/architecture/README.md) | Geliştirme ve Katkı | [docs/development/](docs/development/README.md) |
| Performans ve Benchmark | [docs/benchmarks/](docs/benchmarks/README.md) | Araştırma ve ZAEF | [docs/research/](docs/research/README.md) |
| Donanım ve Uyumluluk | [docs/hardware/](docs/hardware/README.md) | Sürüm Notları | [docs/releases/](docs/releases/README.md) |
| Yapılandırma | [docs/configuration/](docs/configuration/README.md) | Yol Haritası | [docs/roadmap/](docs/roadmap/README.md) |
| API Referansı | [docs/api/](docs/api/README.md) | Bileşen README'leri | [`engine/`](engine/README.md) · [`rust/`](rust/README.md) · [`zwaan/`](zwaan/README.md) · [`include/`](include/README.md) · [`tests/`](tests/README.md) · [`scripts/`](scripts/README.md) |

## Sürümler ve Deneysel Özellikler

- **Son ön sürüm:** [`v0.1.1-alpha.1`](docs/releases/v0.1.1-alpha.1.md) — [`v0.1.0-beta.6`](docs/releases/v0.1.0-beta.6.md) üzerine kurulu (`0` GGML yaması, dondurulmuş C99 ABI v1). Tüm geçmiş: [Sürüm Notları](docs/releases/README.md) · [CHANGELOG.md](CHANGELOG.md) · [Yol Haritası](docs/roadmap/README.md).
- **Opt-in deneysel (varsayılan KAPALI):**
  - **GLM Tier-B/C Elastic Memory ([ZAEF](docs/research/zaef/README.md)):** `enable_glm_elastic=true` veya `ZWAAN_GLM_ELASTIC=1` ile açılır. Yalnızca Tesla T4'te doğrulandı; ödünleşimler açıkça kayıtlıdır (`driver_vram_returned_bytes = 0`, `n_ctx=512`'de `+46,0 MiB` tepe VRAM, OLMoE probunda `-%10,3` committed tok/s). Performans artışı iddia edilmez.
  - **Diğer opt-in bayraklar:** Uyarlanabilir spekülatif çözümleme (`ZWAAN_SPEC_MODE_OFF`), `ExpertCacheMode::Off`, `ZWAAN_CPU_REPACK`, `Q4_0` KV önbelleği ve `ZWAAN_ENABLE_IO_URING`. Bkz. [Yapılandırma](docs/configuration/README.md).
- **Hariç tutulan araştırma (`NO-GO`):** **QST (Split-Tier Co-Execution)** doğrulanmış CUDA `Q8_1` / CPU `Q8_K` uyumsuzluğu nedeniyle yalnızca araştırma düzeyindedir ve motora dahil değildir.

## Topluluk, Katkı ve Lisans

- **Tartışmalar:** [Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) · [Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) · [Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) · [Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a) · [Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features)
- **Katkı ve Politikalar:** [CONTRIBUTING.md](CONTRIBUTING.md) · [SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [AI_POLICY.md](AI_POLICY.md) · [GOVERNANCE.md](GOVERNANCE.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [ACCESSIBILITY.md](ACCESSIBILITY.md) · [Donanım Doğrulama Programı](docs/community/hardware-validation-program.md)
- **Teşekkürler:** Hesaplama altyapısı olarak [GGML](https://github.com/ggml-org/ggml) kullanır ve [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) uyumluluğunu korur; [llama.cpp](https://github.com/ggml-org/llama.cpp) (`1579b02`) yalıtılmış doğrulama referansıdır. Teşekkürler: `nootxlm`, Benny Labs, Shifu (`project-zero`), `MrDiyaRoy` ve `@Alias4D` — bkz. [NOTICE](NOTICE) ve [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).
- **Lisans:** [Apache License 2.0](LICENSE) (*Free Engine, Paid Expertise*).
