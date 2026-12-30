# `scripts/` — Install, Service & Analysis Scripts

## Responsibility

Contains helper scripts for installing/uninstalling local binaries and systemd units, bootstrapping headless environments, and running offline evaluation utilities.

## Main Files

- **Install & lifecycle:** `install_zwaan.sh`, `uninstall_zwaan.sh`, `zwaan_ctl.sh`, `install_systemd_service.sh`, `systemd/zwaand.service`.
- **Environment bootstrap:** `setup_headless.sh` (Linux/Colab without systemd; native Rust binaries `zwaan`/`zwaand`).
- **Offline analysis:** `eval_kat_paired_risk.py`.

## Relationships

- Installs `zwaan` and `zwaand` built from [`../rust/`](../rust/README.md).
- Core CI/release packaging scripts live separately under `tools/packaging/` and `tools/validation/`.

## Usage & Checks

```bash
bash -n scripts/*.sh
./scripts/install_zwaan.sh --help
```

## Documentation Links

- [Deployment Hub](../docs/deployment/README.md)
- [Building from Source](../docs/installation/building-from-source.md)
- [Getting Started Quickstart](../docs/getting-started/quickstart.md)
- [KV Tier Evidence](../docs/kv-tier-evidence.md)
