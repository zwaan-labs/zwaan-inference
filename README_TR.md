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

Zwaan Inference, yerleşim ve yürütmeyi makinenizdeki mevcut CPU, GPU ve bellek kaynaklarına uyarlayarak kısıtlı donanımda daha büyük GGUF modellerini çalıştırmanızı sağlar. Yürütme motoru olarak `llama.cpp` (`libllama`) kullanmadan doğrudan GGML üzerinde yerel çıkarım yapar; Rust CLI ve OpenAI uyumlu daemon'ı (`zwaan`, `zwaand`), bir C++17 motoru ve bağımlılıksız Python SDK ile birleştirir. C99 ABI, zamanlayıcı ve GGML altyapı ayrıntıları için [Mimari](docs/architecture/README.md) belgesine bakın. *Apache-2.0 çekirdek — sıfır telemetri.*

## Neden Zwaan?

- **Donanım farkındalıklı bellek planlaması:** Bellek ayırmadan önce GPU topolojisini (PCI bus tekilleştirme ile), VRAM, RAM, swap, cgroup limitlerini ve Linux PSI verilerini okur. Sığmayacak planları yükleme ortasında çökmek yerine baştan gerekçesiyle reddeder.
- **`libllama` olmadan yerel yürütme:** Kendi C99 ABI'sine, salt okunur GGUF v2/v3 yükleyicisine, buffer pool'una, bitişik ve isteğe bağlı sayfalı KV önbelleğine, tokenizer'ına ve zamanlama yaşam döngüsüne sahiptir; değiştirilmemiş GGML üzerinde çalışır.
- **Kısıtlı GPU'lar için tasarım:** 4–8 GB tüketici GPU'larından daha büyük hızlandırıcılara kadar tembel logitler (`n_outputs = 1`), GPU greedy argmax, kuantize KV rotasyonu ve isteğe bağlı MoE önbellekleme/streaming modülleriyle çalışır.

## Performans Özeti

<p align="center">
  <img src="assets/branding/benchmark-overview.svg" alt="Zwaan Yerel vs Ham llama.cpp 1579b02 Decode Hızı ve Tepe VRAM grafiği">
</p>

Zwaan **yerel motoru** (`libllama` yok) ile değiştirilmemiş upstream **`llama.cpp 1579b02`** arasında eşleştirilmiş medyanlar (`gen=64`; sıcak ve soğuk koşular her satırda belirtilmiştir):

| Donanım | Model ve Quant | Bağlam (`n_ctx/pp/gen`) | Zwaan Decode | Upstream `1579b02` | Tepe VRAM (`1579b02` → Zwaan) |
| --- | --- | --- | ---: | ---: | ---: |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Gemma-4-26B` `Q4_0` | `2048 / 256 / 64` (sıcak, `n=3`) | **`20,86 tok/s`** | `12,80` (`oo=0`) / `14,27` (`oo=1`) | — |
| Tesla T4 `16 GB` (SM 7.5, Colab) | `Qwen4-35B-A3B` `UD-Q4_K_XL` | `8192 / 512 / 64` (sıcak, `n=3`) | **`20,15 tok/s`** | `14,33` (`oo=0`) / `15,76` (`oo=1`) | — |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_0` | `2048 / 256 / 64` (sıcak, `n=5`) | **`331,8 tok/s`** (`+%11,5` vs. `1579b02`) | `297,5 tok/s` | `676` → **`408 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (sıcak, `n=5`) | **`291,9 tok/s`** (`+%9,5` vs. `1579b02`) | `266,4 tok/s` | `718` → **`450 MiB`** |
| RTX 3050 Ti `4 GB` (SM 8.6) | `Qwen2.5-0.5B-Instruct` `Q4_K_M` | `2048 / 256 / 64` (**soğuk**, `n=5`) | **`263,6 tok/s`** (`+%3,8` vs. `1579b02`) | `254,0 tok/s` | `718` → **`450 MiB`** |

**Kapsam, sayısal eşitlik ve ödünleşimler:** MoE satırları Tesla T4 (`16 GB`, SM 7.5) üzerinde `llama.cpp 1579b02`'ye karşı (`oo=0`/`oo=1` = `--op-offload` kapalı/açık) ölçülmüştür ve gösterilen iki yapılandırmada `64/64` birebir soğuk/sıcak eşitliği sağlar; dense satırları yalnızca RTX 3050 Ti (`4 GB`, SM 8.6) üzerinde `Qwen2.5-0.5B-Instruct` için `1579b02`'ye karşı birebir greedy hash eşitliğiyle (`7/7` grafik koşusu) ölçülmüştür. Bu değerler genel bir `llama.cpp` üstünlüğü iddiası değildir. `Qwen2.5-0.5B` üzerinde ilk çağrı sıcak prefill `~4–14 ms` cuBLAS/VMM başlatması nedeniyle `1579b02`'nin `%3,7–%11,9` gerisinde kalır; soğuk prefill tembel CPU `token_embd` mmap sayfa hataları yüzünden daha yavaştır, ancak toplam soğuk `yükleme + TTFT` süresi `1579b02`'ye göre `%4,0` daha kısadır (`1.508,2` vs. `1.571,1 ms`). `~268 MiB` VRAM farkı `n_ubatch = 512` yerine `n_outputs = 1` logit tamponu ayırmaktan gelir ve `n_vocab` ile ölçeklenir. Tüm tablolar, soğuk/sıcak ayrımları, eşitlik kısıtları ve tarihsel yamalı-referans sonuçları [Performans ve Benchmark'lar](docs/benchmarks/README.md) sayfasındadır.

## Hızlı Başlangıç

### Linux `x86_64` Kurulumu (CPU / CUDA)

```bash
# Yalnızca CPU yerel wheel (libllama yok, libgomp yok, Python bağımlılığı yok)
pip install "zwaan-inference==0.1.2"

# Ayrık CUDA 12.8 eklentisi ile (zwaan-inference-cuda==0.1.2 ve NVIDIA CUDA 12 runtime wheel'larını kurar)
pip install "zwaan-inference[cuda]==0.1.2"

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
| **Deneysel** | Intel Vulkan UMA (keşif doğrulandı), imzasız macOS `.tar.gz`, sentetik çoklu GPU ve dağıtık modüller |
| **Desteklenmiyor** | Linux ARM64 hazır wheel'ler, Windows/macOS PyPI wheel'leri, NVIDIA Blackwell (SM 10.0/12.0), fiziksel çoklu GPU |

**Mimari kaydı vs. doğrulanmış modeller:** [`compatibility-registry.json`](docs/architecture/compatibility-registry.json) **`159` kayıt** içerir (`45` `VERIFIED_REAL_MODEL`, `112` `VERIFIED_SYNTHETIC`, `2` `PARTIAL` [`gemma4-moe`, `plamo2`]). Kayıt sayısını fiziksel testlerle karıştırmayın: **`56` gerçek model checkpoint kaydı** `45` CPU, `43` SM 7.5 ve `7` SM 8.6 mimarisini kapsar (`metal`/`rocm`/`vulkan` `HARDWARE_BLOCKED`). Deneysel ve yalnızca araştırma düzeyindeki `NO-GO` özellikler (GLM Tier-B/C ve QST gibi) desteklenmeyen donanımlardan ayrı olarak [Sürümler ve Deneysel Özellikler](#sürümler-ve-deneysel-özellikler) bölümünde listelenir. Bkz. [Donanım ve Model Uyumluluğu](docs/hardware/README.md) ve [compatibility.md](docs/hardware/compatibility.md).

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

- **Son kararlı sürüm:** [`v0.1.2`](docs/releases/v0.1.2.md) — Rust-first kontrol düzlemi ve yamasız GGML `1579b02` üzerinde yerel C++/CUDA motoru (`0` GGML yaması, dondurulmuş C99 ABI v1 `47+57`). Ölçülen Tesla T4 sonuçları (`OLMoE` `+%2,76` decode, `Qwen4-35B 2K` varsayılan `ov=0` `15.92 tok/s` vs `9.20` base; opt-in `ov=1` `24.69 tok/s`, varsayılan KAPALI) ve açık kısıtlamalar (`llama.cpp`'ye göre `~3,10×` 16K prefill açığı, `oo_pp=1` 16K'da `+5,3 GiB` host RAM artışı). Tüm geçmiş: [Sürüm Notları](docs/releases/README.md) · [CHANGELOG.md](CHANGELOG.md) · [Yol Haritası](docs/roadmap/README.md).
- **Opt-in deneysel (varsayılan KAPALI):**
  - **GLM Tier-B/C Elastic Memory ([ZAEF](docs/research/zaef/README.md)):** `enable_glm_elastic=true` veya `ZWAAN_GLM_ELASTIC=1` ile açılır. Yalnızca Tesla T4'te doğrulandı; ödünleşimler açıkça kayıtlıdır (`driver_vram_returned_bytes = 0`, `n_ctx=512`'de `+46,0 MiB` tepe VRAM, OLMoE probunda `-%10,3` committed tok/s). Performans artışı iddia edilmez.
  - **Diğer opt-in seçenekler (varsayılan KAPALI):** MoE uzman önbelleği (`ZWAAN_EXPERT_CACHE_MODE=lfu|static`), uyarlanabilir spekülatif çözümleme ([`include/zwaan_spec.h`](include/zwaan_spec.h) içindeki opsiyonel C uzantı ABI'sinde `ZWAAN_SPEC_MODE_AUTO` veya `ZWAAN_SPEC_MODE_FORCE` ile), `ZWAAN_CPU_REPACK`, `Q4_0` KV önbelleği ve `ZWAAN_ENABLE_IO_URING`. Bkz. [Yapılandırma](docs/configuration/README.md).
- **Yalnızca araştırma / hariç tutulan (`NO-GO`):** **QST (Split-Tier Co-Execution)** doğrulanmış CUDA `Q8_1` / CPU `Q8_K` uyumsuzluğu nedeniyle yalnızca araştırma düzeyindedir ve motora dahil değildir.

## Topluluk, Katkı ve Lisans

- **Tartışmalar:** [Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) · [Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) · [Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) · [Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a) · [Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features)
- **Katkı ve Politikalar:** [CONTRIBUTING.md](CONTRIBUTING.md) · [SUPPORT.md](SUPPORT.md) · [SECURITY.md](SECURITY.md) · [AI_POLICY.md](AI_POLICY.md) · [GOVERNANCE.md](GOVERNANCE.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [ACCESSIBILITY.md](ACCESSIBILITY.md) · [Donanım Doğrulama Programı](docs/community/hardware-validation-program.md)
- **Teşekkürler:** Hesaplama altyapısı olarak [GGML](https://github.com/ggml-org/ggml) kullanır ve [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) uyumluluğunu korur; [llama.cpp](https://github.com/ggml-org/llama.cpp) (`1579b02`) yalıtılmış doğrulama referansıdır. Teşekkürler: `nootxlm`, Benny Labs, Shifu (`project-zero`), `MrDiyaRoy` ve `@Alias4D` — bkz. [NOTICE](NOTICE) ve [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).
- **Lisans:** [Apache License 2.0](LICENSE) (*Free Engine, Paid Expertise*).
