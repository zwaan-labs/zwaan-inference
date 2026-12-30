# Deployment

Operational guide to prebuilt distributions, systemd services, headless environments, Docker recipes, and security boundaries for Zwaan Inference (`v0.1.1-alpha.1` pre-release).

## Prebuilt Distribution Channels

| Platform | Channel / Artifact | Status |
| --- | --- | --- |
| **Linux `x86_64` CPU** | PyPI `manylinux_2_28_x86_64`: `pip install --pre "zwaan-inference==0.1.1a1"` | OIDC Trusted Publishing; zero `libllama`, zero `libgomp` |
| **Linux `x86_64` CUDA 12.8** | PyPI plugin: `pip install --pre "zwaan-inference[cuda]==0.1.1a1"` | OIDC Trusted Publishing; zero bundled NVIDIA binaries |
| **Windows `x86_64` CPU** | GitHub Releases portable ZIP (`windows-x86_64-cpu.zip` + `.sha256`) | Hosted CI only; no Windows PyPI wheel |
| **Windows `x86_64` CUDA 12.8** | GitHub Releases portable ZIP (`windows-x86_64-cuda.zip` + `.sha256`) | Compile-only CI (`75-virtual;80-virtual;86-real;89-real`) |
| **macOS `arm64` / `x86_64` CPU** | GitHub Releases portable `.tar.gz` (+ `.sha256`) | Experimental, unsigned/un-notarized, hosted CI CPU only |
| **macOS `arm64` / `x86_64` Metal** | GitHub Releases portable `.tar.gz` (+ `.sha256`) | Experimental, compile-only / `NOT_TESTED` physically |

For checksums and exact asset names, see [v0.1.1-alpha.1 Release Notes](../releases/v0.1.1-alpha.1.md).

## Linux Systemd User Service

Install and manage `zwaand.service` (`scripts/systemd/zwaand.service`):

```bash
./scripts/install_systemd_service.sh
systemctl --user status zwaand.service
```

The unit runs `%h/.local/bin/zwaand --manage-backend` with `TimeoutStopSec=25` and retires legacy ARGUS v2.x units without deleting user models or configs. See [`scripts/README.md`](../../scripts/README.md).

## Headless & Cloud Bootstrap

For Linux containers or Google Colab without systemd, use [`scripts/setup_headless.sh`](../../scripts/setup_headless.sh) (builds `zwaan`/`zwaand` and the requested backend).

## Docker Recipes

Container build definitions live under [`docker/`](../../docker/):

| File | Target | Verification Status |
| --- | --- | --- |
| `docker/Dockerfile.cpu` | Native-only CPU build | Recipe in repo |
| `docker/Dockerfile.cuda` | Native-only CUDA build | Recipe in repo |
| `docker/Dockerfile.manylinux-cuda128` | Release `manylinux_2_28` CUDA 12.8 builder | Used in release packaging |
| `docker/Dockerfile.vulkan` | Native-only Vulkan build | `NOT_TESTED` (container build & GPU runtime) |
| `docker/Dockerfile.rocm` | Native-only ROCm/HIP build | `COMPILE_VERIFIED` / hardware `NOT_TESTED` |

All Dockerfiles pin base image digests and target unmodified GGML `1579b02545274244eb159d204218d8dfab37baf0`.

## Security & Network Exposure

- **Loopback default:** `zwaand` binds loopback unless `--allow-remote` (or `ZWAAN_ALLOW_REMOTE=1`) is explicitly set together with `ZWAAN_API_TOKEN`.
- **Legacy subprocess isolation:** When running `--manage-backend` over the legacy subprocess adapter, `zwaand` generates an ephemeral `0600` `backend.key` so direct requests bypassing `zwaand` return `401`.
- **Zero telemetry:** No analytics, crash uploads, or background phone-home requests.
- **External CUDA runtime:** CUDA packages never redistribute proprietary NVIDIA libraries; provide a system CUDA driver/toolkit or official NVIDIA `*-cu12` runtime packages.

## Related Documents

- [Installation Guides](../installation/README.md) — Windows, macOS, and source build instructions
- [Configuration](../configuration/README.md) — Runtime environment variables and safe defaults
- [OpenAI Compatibility](../openai-compatibility.md) — Auth, rate-limiting queue, and API behavior
- [Security Policy](../../SECURITY.md) & [Provenance Report](../security/b5-security-provenance-report.md)
