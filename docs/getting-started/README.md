# Getting Started

Run Zwaan Inference locally using prebuilt native packages or a source build.

## Choose an Install Path

- **Linux `x86_64` CPU / CUDA (PyPI wheels):** `pip install --pre "zwaan-inference==0.1.1a1"` or `pip install --pre "zwaan-inference[cuda]==0.1.1a1"` — see [quickstart.md](quickstart.md).
- **Windows `x86_64` (GitHub Releases portable ZIPs):** CPU (hosted CI) and CUDA 12.8 (compile-only CI) archives — see [../installation/windows.md](../installation/windows.md).
- **macOS `arm64` / `x86_64` (experimental GitHub Releases `.tar.gz`):** Unsigned, un-notarized, hosted CI CPU only; Metal is compile-only / `NOT_TESTED` — see [../installation/macos.md](../installation/macos.md).
- **Build from source:** Native-only (`-DZWAAN_BUILD_REFERENCE=OFF`, zero `libllama`) or optional reference oracle — see [../installation/building-from-source.md](../installation/building-from-source.md).

## Documents in This Section

- [quickstart.md](quickstart.md) — First CLI, Python (`NativeEngine`), and OpenAI-compatible daemon (`zwaand`) runs
- [troubleshooting.md](troubleshooting.md) — Common library path, admission rejection, CUDA runtime, and unsupported-backend errors

## Related Sections

- [Installation Guides](../installation/README.md) — Platform-specific installation and packaging details
- [Configuration](../configuration/README.md) — Environment variables, precedence, and default-OFF experimental knobs
- [Hardware & Model Compatibility](../hardware/README.md) — Platform verification tiers and supported architectures
- [Migration from ARGUS](../development/migration-from-argus.md) — Upgrading from legacy `argus` binaries and `~/.argus_runtime`
