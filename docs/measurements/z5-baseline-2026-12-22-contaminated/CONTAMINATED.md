# CONTAMINATED — Do Not Use as Performance Baseline

**Status:** `CONTAMINATED` (overlapped host system package update on `2026-12-22T16:12–16:19+03:00`)

During this capture window, the host OS underwent a package update that may affect NVIDIA driver / userspace consistency and background CPU/disk I/O.

- `pcie_bw.CONTAMINATED.jsonl` — 1 probe record (`h2d_pinned_gbs` / `d2h_pinned_gbs` / pageable), taken immediately prior to update notification. **Re-run after reboot.**
- `native_small_med.CONTAMINATED.jsonl` — partial batch (13 records, stopped early at `qwen35_08b_q4_0` trial 0). **Discard for comparisons and re-run cleanly after reboot.**
- `env.txt` — pre-reboot environment snapshot (CUDA/driver versions must be revalidated after reboot).

No NVIDIA kernel modules were unloaded and no system drivers were modified.
