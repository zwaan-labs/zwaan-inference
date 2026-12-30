# Installation

Platform-specific installation and source-build documentation for Zwaan Inference.

## Documents in This Section

- [building-from-source.md](building-from-source.md) — Building unmodified GGML `1579b02`, native C++ engine (`libzwaan_native_*`), Rust binaries (`zwaan`, `zwaand`), local Linux wheels, and the optional reference adapter
- [windows.md](windows.md) — Windows `x86_64` portable CPU/CUDA 12.8 ZIPs, external runtime DLL prerequisites, and validation scope
- [macos.md](macos.md) — Experimental macOS `arm64`/`x86_64` portable `.tar.gz` archives, Gatekeeper note, and Metal status

## Related Documents

- [Getting Started Quickstart](../getting-started/quickstart.md) — Fast path for Linux wheels, Windows ZIPs, and first inference commands
- [PyPI Package Description](../packaging/pypi-readme.md) — Package-level install notes shipped on PyPI (`pyproject.toml` `readme`)
- [Deployment](../deployment/README.md) — Systemd service, headless bootstrap, Docker recipes, and remote access security
- [Hardware Compatibility](../hardware/compatibility.md) — Which platforms are physically verified, hosted CI, compile-only, experimental, or unsupported
