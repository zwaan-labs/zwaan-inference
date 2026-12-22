# Zwaan Z5 Resumable Checkpoint (2026-12-22)

**Branch:** `sprint/z5-adaptive-execution` (worktree: `scratch/wt-zwaan-z5`, base: `origin/main` @ `6033b69` / `v0.1.0-beta.3`)  
**Reason paused:** Host system underwent a package update during Phase C1 baseline execution (`2026-12-22T16:19+03:00`). NVIDIA driver/userspace consistency may be affected. No NVIDIA kernel modules were unloaded and no system drivers were modified. All GPU benchmarks paused (`task-331` killed; zero stray benchmark processes verified).

## Completed Commits (Local, NOT Pushed)

| Commit | Scope | Notes |
| --- | --- | --- |
| `53e86fc` | Phase A1 | Platform-isolated CUDA cache keys (`platform/macos.cmake`, `target_os` scoping, symlink fail-closed, `patch_sha256`, provenance check). |
| `11dc50b` | Phase A2 (`#68`) | Native KV defaults coerced from absent legacy `q4_0` to `f16`; strict KV dtype parsing; explicit experimental opt-in preserved. |
| `b144b22` | Phase A4 | Split release-tag authorization policy (`GOVERNANCE.md`, `rulesets.json`; live rulesets untouched). |
| `215de0e` | Phase B (`#72`) | FerrousLLM (`e0fa06ac`) source-level architecture audit & competitive decision matrix (`docs/research/z5-competitive-architecture-study.md`). |
| *(this checkpoint commit)* | Phase C harness + Phase D foundation | `tools/bench/z5_native_bench.cpp` (compiled cleanly pre-update, zero `libllama`/`libargus`), `hw_discovery/bandwidth.rs` (multi-threaded L3-exceeding DDR probe), `planner/adaptive{,_cost,_tests}.rs` (D1-D5 checked-arithmetic adaptive planner + explainability + safe rejections, split under 800 lines), contaminated Phase C1 artifacts quarantined. |

## Quarantined / Contaminated Measurements

Directory: [`docs/measurements/z5-baseline-2026-12-22-contaminated/`](../measurements/z5-baseline-2026-12-22-contaminated/CONTAMINATED.md)

- `pcie_bw.CONTAMINATED.jsonl` (1 record) — **MUST rerun after reboot.**
- `native_small_med.CONTAMINATED.jsonl` (13 partial records, cancelled during `qwen35_08b_q4_0` trial 0) — **MUST discard & rerun after reboot.**
- `env.txt` — pre-reboot snapshot only; revalidate driver/CUDA post-reboot.

## Verified Model SHA256s (Static File Content — Unaffected by Package Update)

| Model | SHA256 |
| --- | --- |
| `qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf` | `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed` |
| `qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf` | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| `z4-validation/Qwen3.5-0.8B-Q4_0.gguf` | `57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf` |
| `z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf` | `30a594dcb82aedfa10af714cdd218717dc00de71b980e7bf35d18055f82ea525` |
| `gemma-4-E4B-it-Q4_K_M.gguf` | `85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87` |
| `gemma-4-26B_q4_0-it.gguf` | `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d` |
| `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |

## Pre-Update Build & Test State

- Python: `101 passed` (`test_cuda_substrate_cache`, `test_ci_workflows`, `test_macos_packaging`, `test_colab_substrate`, `test_python_client`, `test_import_hygiene`, `test_pr_policy`).
- Rust: full workspace passed on `11dc50b`; updated `zwaan-core` passed `cargo clippy -p zwaan-core --all-targets -- -D warnings` and `cargo test -p zwaan-core --lib` (`43/43`, including `9/9` new Z5 `bandwidth` + `adaptive` unit tests).
- Native CUDA engine: built in `build-native-cuda/` (untracked local dir) against `libggml` `1579b02` (`scratch/llama.cpp-v240/build-cuda/bin`). Phase A3 repros (`test_zwaan_z43_moe_qsa` 46/46, `#35` `repro_ggml_fattn_row_offset`, `#36` `repro_ggml_mmq_initcheck 18540`) verified prior to update. **Rebuild/re-verify after reboot if CUDA toolkit/driver updated.**

## Mandatory Post-Reboot Resume Checklist

1. Revalidate host GPU & toolchain before any GPU run:
   - `uname -r`, `nvidia-smi`, `nvcc --version`, `cat /proc/driver/nvidia/version`
   - Confirm driver kernel module version matches userspace `libcuda.so` / `nvidia-smi` (zero NVML mismatch).
   - Run `build-native-cuda/test_zwaan_c99_abi` with `LD_LIBRARY_PATH="scratch/llama.cpp-v240/build-cuda/bin"` (rebuild native engine + `z5_native_bench` if toolkit/glibc changed).
2. Resume **Phase C** into a fresh directory `docs/measurements/z5-baseline-post-reboot/`:
   - `--probe-bw` (PCIe pinned/pageable H2D/D2H).
   - Multi-threaded DDR bandwidth curve (`probe_ddr_bandwidth` exposed via CLI `--adaptive` / test harness).
   - Clean `>=3` trial baselines on `qwen2.5-0.5b` (`q4_0`, `q4_k_m`), `Qwen3.5-0.8B`, `OLMoE-1B-7B` (`gpu`, `moe-cpu`, `moe-stream`, `moe-mixed`), `Gemma-4-E4B`, `Gemma-4-26B`, and `Qwen4-35B-A3B` (guarding swap/RAM).
   - Separate `--profile-routing` + `nsys` decomposition (Phase C2) and matched `llama.cpp 1579b02` comparison.
3. Complete **Phase D** CLI integration (`zwaan plan --adaptive`, reuse `hw_discovery::bandwidth` in `tuner/candidates.rs`).
4. Execute **Phase E** targeted MoE optimizations driven by clean post-reboot bottlenecks:
   - Key code hotspots already inspected: `engine/src/zwaan_qwen2_layer_major.cpp:204-553` (per-layer `ggml_cgraph` rebuild/reset/alloc/sync + D2H/H2D `h_cur` round-trips + per-token `pkv_.seq_block_slots` lookup) and `engine/src/zwaan_arch_ops.cpp:164-280` (hook point for a separate `zwaan_expert_cache.{h,cpp}` Tier-0 VRAM hot-cache + CPU miss split; keep `zwaan_moe_streamer.cpp` under 1000 lines — currently 995).
5. Run full **Validation** (`cargo`, `pytest`, C99 ABI, C++ tests, ASan+UBSan, `compute-sanitizer --tool memcheck`, Colab T4 if available), update docs + GitHub Project #2, push `sprint/z5-adaptive-execution`, and open Draft PR(s).
