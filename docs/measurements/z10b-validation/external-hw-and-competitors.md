# Z10-B.6 External Hardware & Competitive Target Readiness Inventory (`Z10B-37`)

> **Date:** `2026-12-26`  
> **Scope:** Read-only availability check on the reference laptop (RTX 3050 Ti Laptop 4 GB, CUDA `13.5.79`, driver `620.85.02`, `performance` profile + user-reported `maximum_fan_speed`). Zero external compute sessions were started, zero network fetches executed, and zero unverified external numbers are cited as measured.

## 1. Local & Remote Hardware Matrix

| Target | Status | Evidence / Reason |
|---|---|---|
| RTX 3050 Ti Laptop (`4096 MiB`, SM `8.6`, CUDA `13.5.79`) | `AVAILABLE` | Active B.0 / B.6 primary test host under `hw_lock.sh`. |
| Google Colab CLI (`tools/validation/colab.py`) | `NOT_TESTED` | `uvx --offline --from google-colab-cli colab` is installed locally; `~/.config/colab-cli/sessions.json` is empty (`2` bytes). No remote GPU session was provisioned or billed. |
| Physical multi-GPU (`2+` discrete GPUs) | `HARDWARE_BLOCKED` | Single discrete GPU on host (`Experiment D` transition #8 `multi_gpu_placement_change` stays `HARDWARE_BLOCKED`). |
| Discrete `8 / 12 / 16 / 24 / 48 / 80 GB` GPUs | `HARDWARE_BLOCKED` | Absent locally; requires Colab/external host via `tools/validation/z9_external_hw_kit.py`. |
| Physical Apple Metal / AMD ROCm / Vulkan | `HARDWARE_BLOCKED` | No Apple Silicon, ROCm/HIP, or Vulkan validation ICD on this host. |
| Local CUDA `12.8` toolkit | `NOT_TESTED` | Host toolchain is CUDA `13.5.79` (CI builds CUDA `12.8`). |
| `Qwen4-35B` `pp > 2048` | `HARDWARE_BLOCKED` | Exceeds safe `31 GiB` RAM / `4 GB` VRAM host envelope without swap storm. |

## 2. Competitive Targets (`Z10B-37` — Read-Only Local Check)

| Engine | Pin / Location | Build State | Status |
|---|---|---|---|
| `llama.cpp` (validation oracle, never linked) | `1579b02545274244eb159d204218d8dfab37baf0` (`scratch/llama.cpp-vanilla-v1.1.1`) | Prebuilt `build-cuda/bin/g3p_vanilla_bench` | `AVAILABLE` (ready for matched `nootxlm` runs under `hw_lock.sh`) |
| `FerrousLLM` (Apache-2.0, `#72`) | `e0fa06a` (`scratch/research/ferrous-llm`, grafted checkout) | Not built (`target/` absent) | `NOT_TESTED` (source present; upstream README numbers remain unverified external claims) |
| `ik_llama.cpp` | Not present locally | Absent | `NOT_TESTED` (requires pinned checkout + isolated build outside Zwaan) |
