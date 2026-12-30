# Migrating from ARGUS to Zwaan Inference

> **Organization:** Zwaan Labs (`https://github.com/zwaan-labs`)  
> **Repository Transition:** `zwaan-labs/argus` (originally `Zwannfrederick/argus`) → `zwaan-labs/zwaan-inference`  
> **Product Version Reset:** `ARGUS 2.6.0` → **`Zwaan Inference 0.1.0-alpha.1`** (Git tag `v0.1.0-alpha.1`, Rust `0.1.0-alpha.1`, PyPI `0.1.0a1`; binary C ABI version `1` / SONAME `1.0.0` remains decoupled and unchanged)

This document is the authoritative **ARGUS → Zwaan Migration Manifest** and backward-compatibility guide. Every reference class in the repository was inventoried before making changes—no blind global search-and-replace was performed.

---

## 1. Official Naming Map

| Surface | Legacy (ARGUS `v2.x`) | Canonical (Zwaan Inference `v3.0`) | Compatibility Policy (`v3.0`) |
|---|---|---|---|
| Organization | `Zwannfrederick` / `Zwann Labs` | **Zwaan Labs** (`zwaan-labs`) | GitHub repo transfer preserves redirects |
| Repository | `argus` | **`zwaan-inference`** | In-place GitHub rename preserves history, tags, releases, stars, issues |
| CLI Binary | `argus` | **`zwaan`** | Single compiled binary (`zwaan`); optional `argus` symlink via `./scripts/install_zwaan.sh --with-legacy-aliases` |
| Daemon Binary | `argusd` | **`zwaand`** | Single compiled binary (`zwaand`); optional `argusd` symlink via `./scripts/install_zwaan.sh --with-legacy-aliases` |
| Public C ABI Header | `include/argus_engine.h` | **`include/zwaan_engine.h`** | Both headers coexist; `argus_engine.h` remains ABI-compatible v1 |
| Public C ABI Symbols | `argus_*` | **`zwaan_*`** | `libzwaan_native_engine.so` & `libzwaan_engine.so` export `zwaan_*` via thin zero-overhead shim |
| Native Shared Libraries | `libargus_native_{core,runtime,engine}.so` | **`libzwaan_native_{core,runtime,engine}.so`** | Loader checks `libzwaan_*` first, falls back to `libargus_*` (within same backend class; NEVER Native → Reference) |
| Reference Shared Library | `libargus_engine.so` | **`libzwaan_engine.so`** | Reference adapter remains temporary; `libargus_engine.so` fallback kept |
| Environment Variables | `ARGUS_*` | **`ZWAAN_*`** | `ZWAAN_*` takes strict precedence; `ARGUS_*` honored as legacy fallback |
| Config / Runtime Dir | `~/.argus_runtime` | **`~/.config/zwaan`** (or `$XDG_CONFIG_HOME/zwaan`) | Existing `~/.argus_runtime` is reused automatically if `~/.config/zwaan` does not exist; user data is **never** auto-moved or deleted |
| Cache Dir | `~/.argus_runtime` | **`~/.cache/zwaan`** (or `$XDG_CACHE_HOME/zwaan`) | Respects `$ZWAAN_CACHE_DIR` > `$XDG_CACHE_HOME/zwaan` > `~/.cache/zwaan` |
| Systemd User Unit | `argusd.service` | **`zwaand.service`** | Canonical `scripts/systemd/zwaand.service`; legacy `argusd.service` kept intact |
| Python Distribution | `argus-cache` (`argus_cache`) | **`zwaan-inference`** (PyPI Pending Trusted Publisher configured) | Clean break: `zwaan-inference` ships `zwaan` only (no `argus_cache` Python shim/alias) |
| Python Import | `from argus_cache import ArgusClient` | **`from zwaan import ZwaanClient`** | Migrate imports directly to `zwaan` (`ZwaanClient`, `ZwaanClientError`, `SseEvent`) |
| Rust Crates (Publish Target) | `argus-core`, `argus-cli`, `argusd` (`0.1.0-alpha.1`, shipping canonical `zwaan`/`zwaand` binaries) | **`zwaan-core`**, **`zwaan-cli`**, **`zwaand`** (verified HTTP 404 on crates.io 2026-12-17) | Planned as a dedicated standalone migration commit before `crates.io` publish (`151` internal `argus_core::` imports across workspace crates; deferred from `v0.1.0-alpha.1` PR to avoid wide refactor churn) |

---

## 2. Categorized Repository Inventory (`oss/zwaan-foundation` at `159b91b`)

| Category | Files | Matches | Action in `oss/zwaan-foundation` | Rationale |
|---|---:|---:|---|---|
| **Public C ABI** (`include/`) | 1 | 296 | **Additive** (`include/zwaan_engine.h` + `argus_engine.h`) | Zero breaking change for existing callers; clean C99 `zwaan_*` API |
| **Native Engine C++** (`engine/`) | 27 | 1,225 | **Minimal additive** (`zwaan_abi_shim.cpp` + `zwaan_*` CMake targets) | Avoids merge conflicts with active G3-P sprint on `faz0/engine-pivot` |
| **Legacy `libargus` C/CUDA** (`argus_cache/csrc/`) | 24 | 1,793 | **Preserved** | Coupled to `integrations/llama.cpp/argus.patch` contract |
| **Upstream Patches** (`integrations/llama.cpp/`) | 2 | 1,351 | **Preserved verbatim** | Never mechanically rename patch contents; preserves clean `git apply` against pinned `llama.cpp` `1579b02` |
| **Rust Control Plane** (`rust/crates/*`) | 65 | 1,156 | **Controlled migration** (`zwaan`/`zwaand` bins, `ZWAAN_*` > `ARGUS_*`, config/cache dir fallback, `libzwaan_*` > `libargus_*`, repo URL) | User-visible UX modernized with full backward compatibility |
| **Python SDK** (`zwaan/`) | 2 | 29 | **Migrated cleanly** (`zwaan/` only; legacy Python `argus_cache/{__init__,client}.py` removed) | Zero runtime deps, clean `zwaan-inference` wheel |
| **Packaging** (`pyproject.toml`, `MANIFEST.in`) | 2 | 21 | **Migrated** (`zwaan-inference`, `zwaan-inference-cuda`, `zwaan-labs/zwaan-inference` URLs) | Ready for `v0.1.0-alpha.1` packaging validation |
| **Systemd & Scripts** (`scripts/`) | 10 | 230 | **Additive** (`zwaand.service`, `install_zwaan.sh`) | Legacy scripts untouched until `v3.0.0` |
| **CI/CD** (`.github/`) | 2 | 38 | **Modernized** (`ci.yml`, `nightly.yml`, `pr-policy.yml`, `dependabot.yml`; `hardware-manual.yml` retired post-R2) | Eliminates duplicate jobs, adds Native Independence CI, SHA-pins actions |
| **Top-Level Docs** (`README.md`, `README_TR.md`, `CHANGELOG.md`) | 3 | 370 | **Redesigned** (`README.md`, `README_TR.md`); **`CHANGELOG.md` additive** | Preserves full `v2.x` release history |
| **Documentation** (`docs/` non-measurements) | 9 | 295 | **Preserved + modular `docs/` hierarchy added** | Zero broken internal links |
| **Historical Benchmarks** (`docs/measurements/`) | 150 | 2,050 | **Untouched (Frozen)** | Historical ARGUS evidence, raw JSONs, and commit hashes MUST remain unaltered |
| **Tests & Tools** (`tests/`, `tools/`, `benchmarks/`) | 47 | 1,235 | **Preserved + new Zwaan tests added** | Avoids G3-P conflicts while validating Zwaan C99 ABI, Python SDK, and Rust compat |
| **Dockerfiles** (`docker/`) | 4 | 76 | **Tracked for post-`v0.1.0-alpha.1`** | Avoids duplicating build images before G4 native parity lands |

---

## 3. Environment Variable & Directory Precedence

### Environment Variables
Every control-plane variable resolves strictly in order:
1. CLI flag (highest priority)
2. `ZWAAN_<NAME>` (canonical)
3. `ARGUS_<NAME>` (legacy fallback)
4. `config.json`
5. Built-in default (lowest priority)

Example: if both `ZWAAN_PORT=8095` and `ARGUS_PORT=8090` are set, `8095` wins. If only `ARGUS_PORT=8090` is set, `8090` is honored transparently.

### Configuration, Runtime & Cache Directories
- **Runtime / Config dir (`runtime_dir()`):**
  1. `$ZWAAN_RUNTIME_DIR` (if non-empty)
  2. `$ARGUS_RUNTIME_DIR` (if non-empty)
  3. `$XDG_CONFIG_HOME/zwaan` (or `~/.config/zwaan`) if it already exists
  4. `~/.argus_runtime` if it already exists (legacy reuse—**never auto-migrated or deleted**)
  5. `$XDG_CONFIG_HOME/zwaan` (or `~/.config/zwaan`) for new installations
- **Cache dir (`cache_dir()`):**
  1. `$ZWAAN_CACHE_DIR`
  2. `$XDG_CACHE_HOME/zwaan`
  3. `~/.cache/zwaan`
- **Existing models & LoRA adapters:** Any model directory or `~/.argus_runtime/loras` / `~/.config/zwaan/loras` continues to work without re-downloading models.

---

## 4. Python SDK Migration

`zwaan-inference` ships the canonical `zwaan` package directly without a legacy `argus_cache` Python compatibility shim. Update `v2.x` imports to `zwaan`:

```python
# Before (ARGUS v2.x)
# from argus_cache import ArgusClient, ArgusClientError

# After (Zwaan Inference v3.0 — canonical)
from zwaan import ZwaanClient, ZwaanClientError

client = ZwaanClient("http://127.0.0.1:8090")
print(client.health())
```

---

## 5. C ABI Migration

```c
/* Canonical Zwaan C99 API (zero llama_* or ggml_* types) */
#include "zwaan_engine.h"

zwaan_engine_params_t ep = zwaan_engine_default_params();
zwaan_engine_t *eng = NULL;
zwaan_status_t st = zwaan_engine_create(&ep, &eng);
```

- Shared libraries: link or `dlopen` `libzwaan_native_engine.so` (zero `libllama.so` dependency) or `libzwaan_engine.so` (temporary reference adapter).
- ABI v1 POD struct sizes and layouts are identical between `zwaan_engine.h` and `argus_engine.h` (verified by `tests/cpp/test_zwaan_c99_abi.c`).

---

## 6. G3-P Integration Conflict Analysis (`faz0/engine-pivot` vs `oss/zwaan-foundation`)

`oss/zwaan-foundation` branched cleanly from `faz0/engine-pivot` commit `159b91b`. To avoid disrupting the active G3-P sprint:

- **Zero-conflict zones (disjoint files):**
  - `README.md`, `README_TR.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `GOVERNANCE.md`, `SUPPORT.md`, `CHANGELOG.md`
  - `docs/{getting-started,installation,architecture,development,benchmarks,hardware,api,rfc,roadmap}/**`
  - `assets/branding/**`, `org-profile-zwaan-labs/**`, `tools/github/**`, `tools/branding/**`
  - `.github/**` (workflows, issue templates, PR template, CODEOWNERS, dependabot)
  - `zwaan/**`, `argus_cache/{__init__,client}.py`, `pyproject.toml`, `MANIFEST.in`
  - `include/zwaan_engine.h`, `engine/src/zwaan_abi_shim.cpp`, `tests/cpp/test_zwaan_c99_abi.c`
  - `rust/**` (G3-P operates on C++/CUDA `engine/` + `tools/bench/` + `benchmarks/`)
- **Low-risk merge touchpoints to inspect when merging G3-P + `oss/zwaan-foundation`:**
  1. `engine/CMakeLists.txt` — additive `zwaan_*` library targets appended cleanly at the bottom of `engine/CMakeLists.txt`; trivial merge if G3-P adds source files to `argus_native_runtime`.
  2. `README.md` / `README_TR.md` — once G3-P concludes, update the performance highlights table with verified final G3-P numbers and link the final G3-P report.
- **Explicitly untouched by `oss/zwaan-foundation`:** `engine/src/argus_*.cpp`, `engine/include_internal/*.h`, `tools/bench/*`, `tools/diff_diag/*`, `benchmarks/*`, `docs/measurements/**`, `integrations/llama.cpp/argus.patch`.
