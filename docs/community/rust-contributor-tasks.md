# Rust Contributor Tasks & *This Week in Rust* Eligibility Report

> **Status:** Prepared locally for maintainer review. **No external GitHub Issues or external `this-week-in-rust` PRs have been opened.**

---

## 1. *This Week in Rust* Call for Participation — Eligibility Audit (`2026-12-17`)

Verified against live `rust-lang/this-week-in-rust` documentation and editorial announcements:

- **`CFP - Projects` was officially discontinued in Issue #680 (published December 2, 2026; `rust-lang/this-week-in-rust#9074`)** because reviewing and curating individual project task PRs became unsustainable for the volunteer editors.
- **Implication for Zwaan Inference:** Do **not** submit a `CFP - Projects` pull request to `rust-lang/this-week-in-rust` — that section no longer accepts project issues.
- **Active *This Week in Rust* channels that remain eligible:**
  1. **`Updates from Rust Community`** — Accepts public, non-paywalled, human-authored technical engineering posts (e.g., an architecture deep dive on building a Rust control plane + zero-`libllama` C99 ABI / GGML inference runtime, or a `v0.1.0-alpha.1` release post once tagged). Unedited LLM-generated posts are discouraged.
  2. **`Crate of the Week`** — Eligible once `zwaan-core` / `zwaan-cli` / `zwaand` are renamed and published to `crates.io`.
  3. **`CFP - Events`** — Only for Rust-focused conferences/talks (not applicable to repo tasks).
- **Where to publish the 4 tasks below instead:** Open them directly on `zwaan-labs/zwaan-inference` GitHub Issues (`good first issue` / `help wanted`) and link them from [Discussions — Contributor Coordination](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/contributor-coordination). Zwaan Inference already meets all open-source contributor readiness baselines (OSI-approved `Apache-2.0` license, public issue tracker, `CONTRIBUTING.md`, `AI_POLICY.md`, `AGENTS.md`, difficulty labels).

---

## 2. Concrete, Independent Rust Contributor Tasks

Every task below addresses a verified gap in the current Rust workspace (`rust/crates/`).

### Task 1: Align CLI `clap` Environment Variables to `ZWAAN_*` Precedence (`COMPLETED`)

Completed on `refactor/zwaan-namespace-migration` in `rust/crates/zwaan-cli/src/{cli.rs,main.rs}` and `rust/crates/zwaand/src/main.rs`: CLI flags bind `ZWAAN_ENGINE_BACKEND` / `ZWAAN_API_TOKEN` directly with explicit `ARGUS_*` fallback.

---

### Task 2: Add Native Engine & CUDA Plugin Diagnostics to `zwaan doctor` (`COMPLETED`)

Completed post-`alpha.2` in `rust/crates/zwaan-cli/src/doctor.rs` (`discover_native_engine_backends`, structured `native_engine` check, CUDA `12/13` DLL diagnostics in Z10-B.1). Historical task details retained below for provenance.

- **Problem:** `rust/crates/zwaan-cli/src/doctor.rs` (lines `175–196`) only checks for a legacy `llama-server` subprocess binary (`backend_binary`) and sets `all_ok = false` when `llama-server` is absent. On Linux `x86_64` native wheel installs (`pip install zwaan-inference`, which intentionally ship **zero `llama-server`** and **zero `libllama`**), `zwaan doctor` reports failure even when `libzwaan_native_engine.so.1` is healthy and ready to run.
- **Motivation:** `zwaan doctor --json` is the primary first-line diagnostic command in our quickstart and troubleshooting guides. It should inspect the native engine (`libzwaan_native_engine.so`, discovered devices, backend name `cpu` vs `cuda`) independently from the optional legacy `llama-server` adapter.
- **Relevant files:**
  - `rust/crates/zwaan-cli/src/doctor.rs`
  - `rust/crates/zwaan-core/src/engine/mod.rs` (`NativeEngine::open_with_implementation`)
  - `rust/crates/zwaan-core/src/engine/ffi.rs`
- **Expected behavior:** Add a `native_engine` `DoctorCheck` that probes `libzwaan_native_engine` discovery/capabilities/devices safely (without crashing if absent or waking a sleeping D3cold GPU when `allow_wake == false`), and mark `llama-server` as `warn` (optional reference backend) rather than hard `fail` when the native engine check succeeds.
- **Acceptance criteria:**
  - `zwaan doctor --json` includes a structured `native_engine` check reporting found status, `implementation_name`, `backend_name`, and discovered device count.
  - On a native-only wheel installation (no `llama-server` on `PATH`), `doctor.ok` is `true` when `native_engine` passes.
  - Respects D3cold isolation (`allow_wake == false` does not invoke `nvidia-smi` or wake suspended GPUs unnecessarily).
  - Unit tests cover native-only, reference-only, and neither-available states.
- **Testing instructions:**
  ```bash
  cargo test --manifest-path rust/Cargo.toml --workspace
  cargo build --manifest-path rust/Cargo.toml --release --bins
  ./rust/target/release/zwaan doctor --json
  ```
- **Difficulty:** `easy` / `medium`
- **Suggested labels:** `good first issue`, `help wanted`, `area: rust-cli`, `area: hardware-discovery`

---

### Task 3: Support Native In-Process Model Benchmarks in `zwaan bench --share` (`COMPLETED`)

Completed in `rust/crates/zwaan-cli/src/bench_report/native.rs` (`native_inprocess` mode unified with `plan_native_placement`; Issue `#40` closed verified in Z7.7). Historical task details retained below for provenance.

- **Problem:** `rust/crates/zwaan-cli/src/bench_report/mod.rs` (lines `187–260`) supports `--hardware-only` offline probes and HTTP benchmarks against a running daemon or ephemeral `llama-server` subprocess (`TempServerGuard`). Users who install the Linux `x86_64` native wheel (zero `llama-server`) cannot run `zwaan bench --share --model <qwen2.gguf> --markdown` directly through `libzwaan_native_engine.so`.
- **Motivation:** Enables zero-friction, strictly local, zero-telemetry community benchmark submissions on diverse CPUs and NVIDIA GPUs directly from `pip install zwaan-inference` installations.
- **Relevant files:**
  - `rust/crates/zwaan-cli/src/bench_report/mod.rs`
  - `rust/crates/zwaan-cli/src/bench_report/sanitize.rs`
  - `rust/crates/zwaan-cli/src/cli.rs` (`Commands::Bench`)
  - `rust/crates/zwaan-core/src/engine/mod.rs` (`NativeEngine`)
- **Expected behavior:** Add `--engine inprocess --engine-backend native` support to `zwaan bench --share --model <path.gguf>` measuring cold/warm load latency, prefill `tok/s`, decode `tok/s`, TTFT, and peak RSS/VRAM through `zwaan_core::engine::NativeEngine`, rendered through the existing PII-stripping `sanitize.rs` pipeline (`zwaan.hardware_report.v1`).
- **Acceptance criteria:**
  - Runs end-to-end against a supported Qwen2 GGUF with zero `llama-server` binary on disk.
  - Explicitly labels execution as `zwaan_native` (never conflating native and `llama_ref` results) and returns a clear diagnostic error on unsupported native architectures.
  - Preserves 100% offline/no-upload behavior and passes all existing PII-sanitization tests in `sanitize.rs`.
- **Testing instructions:**
  ```bash
  cargo test --manifest-path rust/Cargo.toml -p zwaan-cli
  ```
- **Difficulty:** `medium`
- **Suggested labels:** `help wanted`, `area: rust-cli`, `area: benchmarks`

---

### Task 4: Rename Workspace Crates (`argus-core`, `argus-cli`, `argusd`) to `zwaan-*` (`COMPLETED`)

Completed on `refactor/zwaan-namespace-migration`: `rust/crates/{zwaan-core,zwaan-cli,zwaand}`, `rust/Cargo.toml`, internal `zwaan_core::` imports, `.github/` workflows/labeler, and canonical `zwaan_*` C ABI/FFI bindings.
