# ARGUS `v2.1.x` → `v2.2.0` Geçiş Kılavuzu (Rust Control Plane)

> **ARŞİVLENMİŞ TARİHSEL BELGE.** `v2.1.x -> v2.2.0` dönemini belgeler (`argus`/`argusd` CLI, `argus_cache` ve `ev.data["text"]`). Güncel geçiş ve kullanım için [`docs/development/migration-from-argus.md`](development/migration-from-argus.md) ve [`README_TR.md`](../README_TR.md) dosyalarına bakın.

## Neler Değişti?

`v2.2.0` ile ARGUS kontrol düzlemi tamamen **native Rust (`argusd` + `argus` CLI)** üzerine taşındı; C++/CUDA hesaplama düzlemi (`llama-server` + `libargus`) sıfır-FFI sınırı korunarak olduğu gibi devam eder.

### Kaldırılan Eski Python Bileşenleri
- `argus_cache/webui/server.py`, `argus_cache/webui/__init__.py` → WebUI doğrudan `argusd` içine gömüldü (`rust/crates/argusd/assets/`).
- `argus_cache/chat_cli.py` → `argus chat` (Rust CLI).
- `scripts/argus_service.py`, `scripts/argus_systemd_llm.py`, `scripts/run_argus_llm.sh`, `scripts/run_argus_studio.sh` → `argus` + `argusd --manage-backend`.
- `scripts/systemd/{argus-llm.service,argus-studio.service,argus.target}` → tek servis: `scripts/systemd/argusd.service`.
- `pyproject.toml` içinden `fastapi`, `uvicorn`, `pydantic` bağımlılıkları ve Python sunucu console scriptleri kaldırıldı.

### Python Katmanında Kalanlar
- **`argus_cache.ArgusClient`** (`argus_cache/client.py`): Sıfır üçüncü parti bağımlılıklı (yalnızca stdlib `urllib`) ince HTTP/SSE SDK istemcisi.
- `argus_cache/csrc/`: `libargus` C++/CUDA kaynak kodları (PyPI sdist uyumluluğu).
- `argus_cache/adapters/` ve `argus_cache/voc.py`: Yalnızca Faz 3 GPU benchmark scriptlerinin (`benchmarks/`) geçiş süresince kullandığı isteğe bağlı yardımcı modüller; üretim servisini çalıştırmak için **Python veya NumPy gerekli değildir**.

---

## Linux Kurulum & Kaldırma (Sıfır Python)

### Kurulum
```bash
./scripts/install_argus.sh
# Opsiyonel systemd kullanıcı servisi ile:
ARGUS_INSTALL_SYSTEMD=1 ./scripts/install_argus.sh
```

> [!IMPORTANT]
> **Bağımlılık Şeffaflığı:** `argus` ve `argusd` Python gerektirmeden çalışan native Linux ikilileridir; ancak GPU üzerinde model çıkarımı için sistemde uyumlu NVIDIA sürücüsü / CUDA çalışma zamanı ve `libargus` ile derlenmiş `llama-server` ikilisi gereklidir. `argus doctor` eksik bileşenleri açıkça raporlar.

### Kaldırma
```bash
./scripts/uninstall_argus.sh
```

---

## Komut Eşlemesi

| `v2.1.x` | `v2.2.0` (Native Rust) |
|---|---|
| `./scripts/argus_ctl.sh start` | `argus start` (veya `./scripts/argus_ctl.sh start`) |
| `./scripts/argus_ctl.sh status` | `argus status [--json]` |
| `argus-chat` / `argus-studio` | `argusd --manage-backend` (WebUI `http://127.0.0.1:8090` üzerinde gömülü) |
| Terminal sohbet | `argus chat` (`/k`, `/lora`, `/voc`, `/status`, `/help`) |
| VRAM simülasyonu | `argus plan --model <gguf> --vram-profile balanced --json` |
| Sistem tanılama | `argus doctor [--json]` |
| Model / LoRA inceleme | `argus inspect <gguf\|npz> [--base-model <base.gguf>] [--json]` |
| Çalışan süreçler / loglar | `argus ps [--json]` · `argus logs [--service daemon\|backend]` |

## Konfigürasyon (`~/.argus_runtime/config.json`)
- Mevcut `v1`/sürümsüz `config.json` dosyaları otomatik okunur ve bir sonraki atomik kayıtta `schema_version: 2` şemasına yükseltilir.
- Varsayılan ağ bağlaması **`127.0.0.1:8090`** (yalnızca localhost). Harici erişim için hem `--allow-remote` hem de en az 16 karakterlik `--api-token` (`ARGUS_API_TOKEN`) zorunludur.

## İnce Python SDK Kullanımı
```python
from argus_cache import ArgusClient

client = ArgusClient("http://127.0.0.1:8090")
print(client.status()["model_name"])
for ev in client.chat_stream([{"role": "user", "content": "Merhaba"}], routing="fast"):
    if ev.event == "token":
        print(ev.data["text"], end="", flush=True)
```
