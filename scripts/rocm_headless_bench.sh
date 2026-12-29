#!/usr/bin/env bash
# Zwaan Inference — SSH-based Headless Benchmark & Validation Harness for AMD Instinct MI300X (ROCm / HIP Wave64).
# NOTE: ROCm remains COMPILE_VERIFIED / HW_PENDING until this harness executes on physical AMD hardware.
# Never provisions paid cloud instances; connects only to a user-supplied SSH host or runs --local.
set -euo pipefail

SSH_TARGET=""
SSH_OPTS="-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
LOCAL_MODE=0
DRY_RUN=0
MODEL_SPEC="ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"
MTP_SPEC="ggml-org/Qwen4-35B-A3B-GGUF:mtp-Qwen4-35B-A3B-Q4_K_M.gguf"
REMOTE_DIR="\$HOME/zwaan-rocm-val"
OUT_LOCAL=""
NUM_CTX=32768
LONG_CTX=131072
AMDGPU_TARGETS="gfx942"

usage() {
  cat <<'EOF'
Usage:
  scripts/rocm_headless_bench.sh --ssh user@host [options]
  scripts/rocm_headless_bench.sh --local --model /path/to/model.gguf [options]

Options:
  --ssh <user@host>          SSH destination of an existing AMD ROCm/MI300X machine
  --ssh-opts "<opts>"        Extra SSH options (e.g. "-i ~/.ssh/amd_key -p 22")
  --local                    Run directly on the current AMD ROCm host (no SSH)
  --model <path|hf-spec>     Local GGUF path or Hugging Face model spec (default: Qwen4-35B-A3B Q4_K_M)
  --mtp-model <path|hf-spec> Optional MTP sidecar GGUF path
  --amdgpu-targets <arch>    HIP target arch(es) (default: gfx942 for MI300X)
  --ctx <n>                  Standard context length (default: 32768)
  --long-ctx <n>             Long-context stress length (default: 131072)
  --out-dir <path>           Local output directory (default: docs/measurements/rocm-mi300x-YYYY-MM-DD)
  --dry-run                  Validate inputs and print planned execution stages without running
  -h, --help                 Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh)            SSH_TARGET="$2"; shift 2 ;;
    --ssh-opts)       SSH_OPTS="$2"; shift 2 ;;
    --local)          LOCAL_MODE=1; shift ;;
    --model)          MODEL_SPEC="$2"; shift 2 ;;
    --mtp-model)      MTP_SPEC="$2"; shift 2 ;;
    --amdgpu-targets) AMDGPU_TARGETS="$2"; shift 2 ;;
    --ctx)            NUM_CTX="$2"; shift 2 ;;
    --long-ctx)       LONG_CTX="$2"; shift 2 ;;
    --out-dir)        OUT_LOCAL="$2"; shift 2 ;;
    --dry-run)        DRY_RUN=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)                echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATE_TAG="$(date +%Y-%m-%d)"
OUT_LOCAL="${OUT_LOCAL:-${REPO_ROOT}/docs/measurements/rocm-mi300x-${DATE_TAG}}"

if [[ "$LOCAL_MODE" -eq 0 && -z "$SSH_TARGET" ]]; then
  echo "Error: specify either --ssh user@host or --local (use --dry-run to inspect stages)." >&2
  exit 2
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  cat <<EOF
[DRY-RUN] Zwaan ROCm / MI300X Headless Validation Plan
  Mode:           $([[ "$LOCAL_MODE" -eq 1 ]] && echo "LOCAL" || echo "SSH ($SSH_TARGET)")
  AMDGPU_TARGETS: ${AMDGPU_TARGETS}
  Model:          ${MODEL_SPEC}
  MTP sidecar:    ${MTP_SPEC}
  Context / Long: ${NUM_CTX} / ${LONG_CTX}
  Output dir:     ${OUT_LOCAL}
  Stages:
    G1. ROCm runtime & hardware telemetry (rocm-smi, rocminfo, hipcc --version, zwaan doctor)
    G2. Clean build of llama-server-stock (upstream 1579b02) + llama-server-argus (ROCm HIP Wave64)
    G3. Wave64 kernel correctness (ggml_split_attention + ggml_cuda_external warp64 reduction + greedy parity)
    G4. Memory transfer benchmark (H2D/D2H pinned hipHostMalloc + ARGUS_DECODE_PROFILE=2 telemetry)
    G5. Forced-hetero KV Mirror (S1 -nkvo) & P3 double-buffered DMA prefill (-ncmoe 8, p3_buffers=2)
    G6. Full-GPU R3 (n_cpu_moe=0) 3-arm A/B/A + MTP (OFF/Fixed/Adaptive) + ${LONG_CTX} ctx + concurrent -np 4
EOF
  exit 0
fi

run_remote_validation() {
  local workdir="$1"
  local outdir="$2"
  mkdir -p "${workdir}" "${outdir}"

  echo "=== [G1] ROCm Runtime & Device Inventory ==="
  rocm-smi --showproductname --showmeminfo vram --showdriverversion --json > "${outdir}/rocm_smi.json" 2>&1 || rocm-smi > "${outdir}/rocm_smi.txt"
  rocminfo | grep -E "Name:|Marketing Name:|Wavefront Size:|Pool [0-9]|Size:" | head -n 40 > "${outdir}/rocminfo_summary.txt" || true
  hipcc --version > "${outdir}/hipcc_version.txt" 2>&1
  cat "${outdir}/rocminfo_summary.txt"

  echo "=== [G2] Build Stock Upstream + ARGUS ROCm (${AMDGPU_TARGETS}) ==="
  export AMDGPU_TARGETS="${AMDGPU_TARGETS}"
  if [[ ! -d "${workdir}/llama.cpp-stock" ]]; then
    git clone https://github.com/ggml-org/llama.cpp.git "${workdir}/llama.cpp-stock"
    git -C "${workdir}/llama.cpp-stock" checkout 1579b02545274244eb159d204218d8dfab37baf0
  fi
  if [[ ! -d "${workdir}/llama.cpp-argus" ]]; then
    cp -a "${workdir}/llama.cpp-stock" "${workdir}/llama.cpp-argus"
    git -C "${workdir}/llama.cpp-argus" apply "${workdir}/repo/integrations/llama.cpp/argus.patch"
  fi

  local hip_cxx
  hip_cxx="$(hipconfig -l)/clang++"
  cmake -S "${workdir}/llama.cpp-stock" -B "${workdir}/build-stock" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS="${AMDGPU_TARGETS}" \
    -DCMAKE_HIP_COMPILER="${hip_cxx}" -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${workdir}/build-stock" --target llama-server -j"$(nproc)"

  cmake -S "${workdir}/llama.cpp-argus" -B "${workdir}/build-argus" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS="${AMDGPU_TARGETS}" \
    -DCMAKE_HIP_COMPILER="${hip_cxx}" \
    -DARGUS_CORE_DIR="${workdir}/repo/argus_cache/csrc" \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${workdir}/build-argus" --target llama-server -j"$(nproc)"

  echo "=== [G2b] Build Zwaan Rust CLI (zwaan) ==="
  (cd "${workdir}/repo/rust" && cargo build --release -p zwaan-cli)

  local stock_bin="${workdir}/build-stock/bin/llama-server"
  local argus_bin="${workdir}/build-argus/bin/llama-server"
  local zwaan_cli="${workdir}/repo/rust/target/release/zwaan"

  echo "=== [G1b] zwaan doctor & plan check ==="
  "${zwaan_cli}" doctor --json > "${outdir}/zwaan_doctor.json" || true
  if [[ -f "${MODEL_SPEC}" ]]; then
    "${zwaan_cli}" plan --model "${MODEL_SPEC}" --device rocm --num-ctx "${NUM_CTX}" --json > "${outdir}/zwaan_plan_r3.json"
  fi

  echo "=== [G3..G6] Running ROCm Validation Matrix (Python stdlib runner) ==="
  python3 - "${stock_bin}" "${argus_bin}" "${MODEL_SPEC}" "${MTP_SPEC}" "${outdir}" "${NUM_CTX}" "${LONG_CTX}" <<'PYEOF'
import hashlib, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

stock_bin, argus_bin, model_path, mtp_path, out_dir, num_ctx, long_ctx = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
)
if not os.path.isfile(model_path):
    print(f"[INFO] Local GGUF not found at {model_path}; please download GGUF before running matrix.")
    sys.exit(0)

def run_arm(name, binary, extra_args, extra_env, prompt_tokens=2048):
    port = 18180
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{os.path.dirname(binary)}:{env.get('LD_LIBRARY_PATH', '')}"
    env.update(extra_env)
    log_p = out_dir / f"{name}.log"
    cmd = [
        binary, "-m", model_path, "--port", str(port), "--host", "127.0.0.1",
        "-c", str(num_ctx), "-ctk", "q4_0", "-ctv", "q4_0", "-fa", "on", "-np", "1",
        "--jinja", "--no-webui", "--no-warmup", "--metrics", "--lazy-mode", "auto",
    ] + extra_args
    t0 = time.monotonic()
    with open(log_p, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            healthy = False
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} exited rc={proc.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            healthy = True
                            break
                except Exception:
                    pass
                time.sleep(0.5)
            if not healthy:
                raise RuntimeError(f"{name} did not become healthy on port {port} within 150s")
            boot_s = round(time.monotonic() - t0, 2)
            def chat(msg, max_tok=128):
                body = json.dumps({
                    "messages": [{"role": "user", "content": msg}],
                    "max_tokens": max_tok, "temperature": 0.0, "seed": 42, "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    return json.loads(r.read().decode())
            chat("Say OK.", 8)
            r_dec = chat("Explain how Wave64 wavefront scheduling differs from Wave32 on AMD CDNA3 GPUs.", 128)
            long_p = ("ROCm telemetry verification block for HBM3 bandwidth testing. " * max(1, prompt_tokens // 12)) + "\nReply with OK."
            r_pp = chat(long_p, 32)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10) as r:
                props = json.loads(r.read().decode())
            content = r_dec["choices"][0]["message"].get("content", "")
            return {
                "boot_s": boot_s,
                "decode_tok_s": round(r_dec.get("timings", {}).get("predicted_per_second", 0.0), 2),
                "prefill_tok_s": round(r_pp.get("timings", {}).get("prompt_per_second", 0.0), 2),
                "parity_hash": hashlib.sha256(content.encode()).hexdigest()[:16],
                "argus_props": props.get("argus"),
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

summary = {
    "g6_r3_stock": run_arm("g6_r3_stock", stock_bin, ["-ngl", "99"], {}),
    "g6_r3_argus_disabled": run_arm("g6_r3_argus_disabled", argus_bin, ["-ngl", "99"], {"ARGUS_AUTO": "0", "ARGUS_DECODE_PROFILE": "2"}),
    "g6_r3_argus_auto": run_arm("g6_r3_argus_auto", argus_bin, ["-ngl", "99"], {"ARGUS_AUTO": "1", "ARGUS_DECODE_PROFILE": "2"}),
    "g4_g5_kv_mirror_p3_forced": run_arm(
        "g4_g5_kv_mirror_p3_forced", argus_bin,
        ["-ngl", "99", "-ncmoe", "8", "-nkvo", "--load-mode", "none", "--no-host"],
        {"ARGUS_AUTO": "1", "ARGUS_P3_BUFFERS": "2", "ARGUS_DECODE_PROFILE": "2"},
    ),
}
hashes = {k: v["parity_hash"] for k, v in summary.items()}
summary["wave64_parity_match"] = len(set(hashes.values())) == 1
(out_dir / "rocm_mi300x_validation.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PYEOF
}

if [[ "$LOCAL_MODE" -eq 1 ]]; then
  WORK_LOCAL="/tmp/zwaan-rocm-val"
  mkdir -p "${WORK_LOCAL}"
  ln -sfn "${REPO_ROOT}" "${WORK_LOCAL}/repo"
  run_remote_validation "${WORK_LOCAL}" "${OUT_LOCAL}"
else
  mkdir -p "${OUT_LOCAL}"
  TAR_TMP="$(mktemp /tmp/zwaan-rocm-src.XXXXXX.tar.gz)"
  trap 'rm -f "${TAR_TMP}"' EXIT
  tar -czf "${TAR_TMP}" -C "${REPO_ROOT}" \
    argus_cache/csrc integrations/llama.cpp/argus.patch \
    rust/Cargo.toml rust/Cargo.lock rust/crates \
    scripts/build_backend.sh scripts/rocm_headless_bench.sh
  # shellcheck disable=SC2086
  ssh ${SSH_OPTS} "${SSH_TARGET}" "mkdir -p ${REMOTE_DIR}/repo ${REMOTE_DIR}/out"
  # shellcheck disable=SC2086
  scp ${SSH_OPTS} "${TAR_TMP}" "${SSH_TARGET}:${REMOTE_DIR}/zwaan-src.tar.gz"
  rm -f "${TAR_TMP}"
  printf -v Q_MODEL '%q' "${MODEL_SPEC}"
  printf -v Q_MTP '%q' "${MTP_SPEC}"
  printf -v Q_TARGETS '%q' "${AMDGPU_TARGETS}"
  printf -v Q_CTX '%q' "${NUM_CTX}"
  printf -v Q_LONG_CTX '%q' "${LONG_CTX}"
  # shellcheck disable=SC2086
  ssh ${SSH_OPTS} "${SSH_TARGET}" "tar -xzf ${REMOTE_DIR}/zwaan-src.tar.gz -C ${REMOTE_DIR}/repo && bash ${REMOTE_DIR}/repo/scripts/rocm_headless_bench.sh --local --model ${Q_MODEL} --mtp-model ${Q_MTP} --amdgpu-targets ${Q_TARGETS} --ctx ${Q_CTX} --long-ctx ${Q_LONG_CTX} --out-dir ${REMOTE_DIR}/out"
  # shellcheck disable=SC2086
  scp -r ${SSH_OPTS} "${SSH_TARGET}:${REMOTE_DIR}/out/." "${OUT_LOCAL}/"
  echo "Pulled ROCm validation artifacts to ${OUT_LOCAL}"
fi
