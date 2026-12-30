# `scripts/` — Install, Service & Analysis Scripts

## Responsibility

Contains helper scripts for installing/uninstalling local binaries and systemd units, bootstrapping headless environments, building the optional legacy reference backend, and running offline evaluation utilities.

## Main Files

- **Install & lifecycle:** `install_zwaan.sh`, `uninstall_zwaan.sh`, `zwaan_ctl.sh`, `install_systemd_service.sh`, `systemd/zwaand.service`.
- **Environment & backend build:** `setup_headless.sh` (Linux/Colab without systemd), `build_backend.sh` (optional reference backend build).
- **Validation & offline analysis:** `compare_kv_tiers.py` (see [`docs/kv-tier-evidence.md`](../docs/kv-tier-evidence.md)), `eval_kat_paired_risk.py`, `rocm_headless_bench.sh` *(compile-only / hardware `NOT_TESTED`)*, `p3_local_qwen4_verify.py` *(legacy reference verification)*.

## Relationships

- Installs `zwaan` and `zwaand` built from [`../rust/`](../rust/README.md).
- `build_backend.sh` targets the pinned transition adapter documented in [`../integrations/llama.cpp/README.md`](../integrations/llama.cpp/README.md).
- Core CI/release packaging scripts live separately under `tools/packaging/` and `tools/validation/`.

## Usage & Checks

```bash
bash -n scripts/*.sh
python3 scripts/compare_kv_tiers.py --self-test
./scripts/install_zwaan.sh --help
```

## Documentation Links

- [Deployment Hub](../docs/deployment/README.md)
- [Building from Source](../docs/installation/building-from-source.md)
- [Getting Started Quickstart](../docs/getting-started/quickstart.md)
- [KV Tier Evidence](../docs/kv-tier-evidence.md)
