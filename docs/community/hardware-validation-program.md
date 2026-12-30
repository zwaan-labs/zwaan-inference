# Voluntary Community Hardware Validation Program

Zwaan Inference is developed primarily on constrained consumer hardware. Reports from GPUs, CPUs, operating systems, and cloud environments that maintainers do not own directly help verify portability honestly without guessing.

> **Privacy & Telemetry Guarantee:** Participation is **100% voluntary**. Zwaan contains **zero mandatory or hidden telemetry** and never uploads diagnostics automatically. All commands below run strictly locally; review and anonymize every output before pasting it into GitHub.

## 1. Priority Hardware & Environment Tiers

- **NVIDIA Turing (`SM75`):** Tesla T4 (including Colab), RTX 20xx
- **NVIDIA Ampere/Ada/Hopper/Blackwell (`>= 8 GB` VRAM):** L4, A100, H100, RTX 30/40/50 series
- **High-RAM Hosts (`>= 48 GB` RAM):** Large MoE and long-context (`> 2048` prefill) checks
- **Windows 11 (`x86_64` CPU / CUDA 12.x–13.x):** Tracked as `NOT TESTED` in [`compatibility.md`](../hardware/compatibility.md) *(prior issue `#69` closed)*
- **macOS (Apple Silicon Metal & Intel CPU):** Tracked as `NOT TESTED` in [`compatibility.md`](../hardware/compatibility.md) *(prior issues `#67` and `#71` closed)*
- **AMD ROCm / HIP, Vulkan, Linux ARM64, Multi-GPU:** Tracked as `NOT TESTED` in [`compatibility.md`](../hardware/compatibility.md) *(prior umbrella issue `#42` closed)*

See [`docs/hardware/compatibility.md`](../hardware/compatibility.md) and [`docs/guides/matrices-and-limitations.md`](../guides/matrices-and-limitations.md) for current verified vs. `NOT_TESTED` / `HARDWARE_BLOCKED` gaps.

## 2. Reproducible Benchmark & Hardware Reporting Instructions

Use existing repo tools — do not invent incompatible ad-hoc benchmark scripts:

1. **Anonymized hardware & doctor snapshot (all platforms):**
   ```bash
   zwaan doctor --json
   zwaan bench --share --hardware-only --markdown
   ```
2. **External hardware kit (Linux / Colab / high-RAM hosts):**
   ```bash
   python3 tools/validation/z9_external_hw_kit.py --help
   ```
3. **Platform-specific validation scripts:**
   - macOS: `bash tools/validation/validate-macos.sh`
   - Windows GPU: `powershell -ExecutionPolicy Bypass -File tools/validation/validate-windows-gpu.ps1`
4. **Matched engine comparisons & sequence safety:**
   - Follow [`docs/benchmarks/nootxlm-matched-comparison-protocol.md`](../benchmarks/nootxlm-matched-comparison-protocol.md) (`Z,R,Z,R,Z,R` 6-session alternating schedule).
   - Run D-11 sequence experiments (`A`–`D`) via `python3 tools/bench/nootxlm_sequence_harness.py --help`.
   - Follow statistical and correctness-gating rules in [`docs/benchmarks/methodology.md`](../benchmarks/methodology.md).

## 3. What to Submit & Where

| Report Type | Where to Submit |
| --- | --- |
| General hardware profile or non-bug benchmark run | [Discussions — Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) |
| Structured reproducible benchmark submission | [Issue Form — Benchmark Results](https://github.com/zwaan-labs/zwaan-inference/issues/new?template=benchmark_results.yml) |
| Hardware compatibility bug or missing backend support | [Issue Form — Hardware Compatibility Issue](https://github.com/zwaan-labs/zwaan-inference/issues/new?template=hardware_report.yml) |
| Measurable regression between commits/backends | [Issue Form — Performance Regression](https://github.com/zwaan-labs/zwaan-inference/issues/new?template=performance_regression.yml) |

## 4. Evidence & Attribution Standards

- **Separate regimes:** Never mix cold (page-cache dropped) and warm (RAM-resident) numbers, and never average across power profiles or thermal states.
- **Label honestly:** Tag results accurately (`VERIFIED_REAL_MODEL`, `VERIFIED_SYNTHETIC`, `NOT_TESTED`, `HARDWARE_BLOCKED`). Never present Colab or cloud GPU data as local reference-laptop measurements.
- **Disclose failures:** Keep failed, timed-out, thermally aborted, and outlier runs in your report.
- **Sanitize before posting:** Remove `/home/...` or `C:\Users\...` paths, tokens, hostnames, and proprietary prompts/models.
- **Community credit:** Contributors who submit reproducible reports are credited in release/validation notes when their evidence informs a verified support matrix entry (opt out anytime by noting it in the thread).
