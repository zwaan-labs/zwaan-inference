# `rust/` — Rust Control Plane, Daemon & CLI

## Responsibility

Owns Zwaan Inference's zero-Python runtime control plane: hardware discovery, GGUF inspection, placement and memory planning, closed-loop resource safety, the authoritative Z3 continuous-batching scheduler, the OpenAI-compatible HTTP/SSE daemon, and the CLI.

## Main Submodules

Workspace defined in `Cargo.toml` (dependency license/advisory policy in `deny.toml`):

- **`crates/zwaan-core/`** — Tokio-free shared library:
  - `hw_discovery/`, `telemetry/` — D3cold-safe NVML/sysfs discovery, PCI dedup, PSI, cgroup v2, DDR probes.
  - `gguf.rs`, `capabilities.rs`, `model_registry.rs`, `lora.rs`, `npz.rs` — Metadata inspection and model planning inputs.
  - `planner/`, `vram_planner.rs`, `adaptive_control/`, `safety_floor.rs`, `calibration.rs`, `p3_profiles.rs` — Placement regimes, closed-loop `zwaan.d11_boundary.v1` safety, and auto-tuning storage.
  - `scheduler/` — Single authoritative Z3 8-state continuous-batching scheduler and `prefix_cache/` trie.
  - `engine/`, `ext_ffi.rs` — Safe RAII FFI wrappers (`Send + !Sync`) over `include/zwaan_engine.h` and optional extension headers.
  - `config/`, `command/`, `distributed/` *(synthetic-only)*.
- **`crates/zwaand/`** — Axum HTTP/SSE daemon with OS `flock` singleton guard, auth/backpressure queue, OpenAI `/v1/*` gateway (`openai.rs`, `openai_validate.rs`), `/api/*` endpoints, process supervisor, and dedicated `zwaan-sched` OS thread.
- **`crates/zwaan-cli/`** — `zwaan` CLI (`start`, `stop`, `restart`, `status`, `plan`, `tune`, `profile`, `bench`, `replay`, `doctor`, `inspect`, `chat`).

## Relationships

- Calls native libraries built from [`../engine/`](../engine/README.md) through the C99 ABI in [`../include/`](../include/README.md) (never duplicates C++ scheduling policy).
- Exposes HTTP/SSE consumed by [`../zwaan/`](../zwaan/README.md) (`ZwaanClient`) and OpenAI SDK clients.

## Build & Test

```bash
cargo build --manifest-path rust/Cargo.toml --release --bins
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --lib --bins -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace
```

## Documentation Links

- [Canonical Architecture Guide](../docs/architecture/README.md)
- [Configuration Hub](../docs/configuration/README.md)
- [OpenAI Compatibility](../docs/openai-compatibility.md)
- [Testing Guide](../docs/development/testing.md)
