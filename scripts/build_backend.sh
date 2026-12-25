#!/usr/bin/env bash
# Unified cross-vendor llama.cpp + libargus builder (cpu | cuda | rocm | vulkan).
# Separates portable AVX2 release binaries (`--profile portable`) from host-tuned
# optimized builds (`--profile native`) and emits `argus_build_fingerprint.json`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

LLAMA_CPP_REV="1579b02545274244eb159d204218d8dfab37baf0"
BACKEND="auto"
PROFILE="${ZWAAN_BUILD_PROFILE:-${ZWAAN_BUILD_PROFILE:-native}}"
LLAMA_DIR="${ZWAAN_LLAMA_CPP_DIR:-${ZWAAN_LLAMA_CPP_DIR:-$REPO_ROOT/scratch/llama.cpp-v240}}"
JOBS="${ZWAAN_BUILD_JOBS:-${ZWAAN_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}}"
EXTRA_CMAKE_ARGS=()

usage() {
    cat <<EOF
Usage: $0 [auto|cpu|cuda|rocm|vulkan] [--profile portable|native] [-- extra cmake args...]

Build profiles:
  portable              Distributable binary: -DGGML_NATIVE=OFF, x86_64 AVX2 baseline
                        (AVX-512 explicitly OFF to prevent SIGILL on T4/AVX2 hosts),
                        portable multi-arch GPU targets (CUDA 75;80;86;89).
                        Output dir: <llama_dir>/build-<backend>-portable
  native (default)      Host-tuned binary: -DGGML_NATIVE=ON for the local machine.
                        Output dir: <llama_dir>/build-<backend>

Environment overrides:
  ZWAAN_BUILD_PROFILE   portable | native (default: native)
  ZWAAN_LLAMA_CPP_DIR   Target llama.cpp checkout directory (default: scratch/llama.cpp-v240)
  ZWAAN_BUILD_DIR       Explicit CMake build directory override
  ZWAAN_BUILD_JOBS      Parallel build jobs (default: nproc)
  ZWAAN_GGML_NATIVE     Explicit -DGGML_NATIVE=ON|OFF override
  ZWAAN_CUDA_ARCH       CMAKE_CUDA_ARCHITECTURES override (portable default: 75;80;86;89)
  ZWAAN_ROCM_TARGETS    GPU_TARGETS override (default: gfx942;gfx90a;gfx1100;gfx1101)
EOF
}

if [ "$#" -gt 0 ]; then
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        auto|cpu|cuda|rocm|vulkan)
            BACKEND="$1"
            shift
            ;;
    esac
fi

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --profile)
            if [ "$#" -lt 2 ]; then
                echo "Error: --profile requires portable or native" >&2
                exit 2
            fi
            PROFILE="$2"
            shift 2
            ;;
        --profile=*)
            PROFILE="${1#--profile=}"
            shift
            ;;
        --)
            shift
            EXTRA_CMAKE_ARGS+=("$@")
            break
            ;;
        *)
            EXTRA_CMAKE_ARGS+=("$1")
            shift
            ;;
    esac
done

case "$PROFILE" in
    portable|native) ;;
    *)
        echo "Error: unsupported build profile '$PROFILE' (expected: portable, native)" >&2
        usage >&2
        exit 2
        ;;
esac

detect_backend() {
    if command -v nvcc >/dev/null 2>&1 || [ -x /opt/cuda/bin/nvcc ] || [ -x /usr/local/cuda/bin/nvcc ]; then
        echo "cuda"
    elif command -v hipcc >/dev/null 2>&1 || [ -x /opt/rocm/bin/hipcc ]; then
        echo "rocm"
    elif command -v glslc >/dev/null 2>&1 && { [ -f /usr/include/vulkan/vulkan.h ] || pkg-config --exists vulkan 2>/dev/null; }; then
        echo "vulkan"
    else
        echo "cpu"
    fi
}

detect_host_cpu_isa() {
    local arch
    arch="$(uname -m 2>/dev/null || echo unknown)"
    if [ "$arch" = "x86_64" ] || [ "$arch" = "amd64" ]; then
        local flags=""
        if [ -r /proc/cpuinfo ]; then
            flags="$(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null || true)"
        fi
        if echo "$flags" | grep -qw avx512_vnni; then
            echo "avx512vnni"
        elif echo "$flags" | grep -qw avx512f; then
            echo "avx512f"
        elif echo "$flags" | grep -qw avx2; then
            echo "avx2"
        else
            echo "x86_64-scalar"
        fi
    elif [ "$arch" = "aarch64" ] || [ "$arch" = "arm64" ]; then
        echo "neon"
    else
        echo "$arch"
    fi
}

if [ "$BACKEND" = "auto" ]; then
    BACKEND="$(detect_backend)"
    echo "[argus] Auto-detected backend: $BACKEND"
fi

case "$BACKEND" in
    cpu|cuda|rocm|vulkan) ;;
    *)
        echo "Error: unsupported backend '$BACKEND' (expected: auto, cpu, cuda, rocm, vulkan)" >&2
        usage >&2
        exit 2
        ;;
esac

if [ ! -d "$LLAMA_DIR/.git" ]; then
    echo "[argus] Fetching pinned upstream llama.cpp ($LLAMA_CPP_REV) into $LLAMA_DIR..."
    mkdir -p "$LLAMA_DIR"
    git -C "$LLAMA_DIR" init -q
    git -C "$LLAMA_DIR" remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C "$LLAMA_DIR" fetch --depth 1 origin "$LLAMA_CPP_REV"
    git -C "$LLAMA_DIR" checkout -q FETCH_HEAD
fi

PATCH_FILE="$REPO_ROOT/integrations/llama.cpp/argus.patch"
if git -C "$LLAMA_DIR" apply --check "$PATCH_FILE" 2>/dev/null; then
    echo "[argus] Applying $PATCH_FILE..."
    git -C "$LLAMA_DIR" apply "$PATCH_FILE"
elif git -C "$LLAMA_DIR" apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "[argus] argus.patch is already applied in $LLAMA_DIR."
else
    echo "[argus] Warning: $LLAMA_DIR has local changes that differ from clean patch state; continuing build." >&2
fi

HOST_ARCH="$(uname -m 2>/dev/null || echo unknown)"
CPU_REPACK_PATCH="$REPO_ROOT/engine/patches/ggml-cpu-q40-repack-pr33386.patch"
if { [ "$HOST_ARCH" = "x86_64" ] || [ "$HOST_ARCH" = "amd64" ]; } && [ -f "$CPU_REPACK_PATCH" ]; then
    if git -C "$LLAMA_DIR" apply --check "$CPU_REPACK_PATCH" 2>/dev/null; then
        echo "[argus] Applying $CPU_REPACK_PATCH..."
        git -C "$LLAMA_DIR" apply "$CPU_REPACK_PATCH"
    elif git -C "$LLAMA_DIR" apply --reverse --check "$CPU_REPACK_PATCH" 2>/dev/null; then
        echo "[argus] ggml-cpu-q40-repack-pr33386.patch is already applied in $LLAMA_DIR."
    else
        echo "[argus] Warning: $LLAMA_DIR differs from clean PR #33386 patch state; continuing without repack patch." >&2
    fi
fi
if [ "$PROFILE" = "portable" ]; then
    NATIVE="${ZWAAN_GGML_NATIVE:-OFF}"
    DEFAULT_BUILD_DIR="$LLAMA_DIR/build-$BACKEND-portable"
    if [ "$HOST_ARCH" = "x86_64" ] || [ "$HOST_ARCH" = "amd64" ]; then
        TARGET_CPU_ISA="avx2-portable"
    else
        TARGET_CPU_ISA="${HOST_ARCH}-portable"
    fi
else
    NATIVE="${ZWAAN_GGML_NATIVE:-ON}"
    DEFAULT_BUILD_DIR="$LLAMA_DIR/build-$BACKEND"
    TARGET_CPU_ISA="$(detect_host_cpu_isa)"
fi
BUILD_DIR="${ZWAAN_BUILD_DIR:-$DEFAULT_BUILD_DIR}"

CMAKE_ARGS=(
    -S "$LLAMA_DIR"
    -B "$BUILD_DIR"
    -DCMAKE_BUILD_TYPE=Release
    -DGGML_NATIVE="$NATIVE"
    -DLLAMA_CURL=OFF
    -DARGUS_CORE_DIR="$REPO_ROOT/argus_cache/csrc"
)

if [ "$PROFILE" = "portable" ] && { [ "$HOST_ARCH" = "x86_64" ] || [ "$HOST_ARCH" = "amd64" ]; }; then
    CMAKE_ARGS+=(
        -DGGML_AVX=ON
        -DGGML_AVX2=ON
        -DGGML_FMA=ON
        -DGGML_F16C=ON
        -DGGML_AVX512=OFF
        -DGGML_AVX512_VBMI=OFF
        -DGGML_AVX512_VNNI=OFF
        -DGGML_AVX512_BF16=OFF
    )
fi

GPU_ARCH_TAG="cpu"
COMPILER_VER="$( (c++ --version 2>/dev/null || g++ --version 2>/dev/null || clang++ --version 2>/dev/null || echo unknown) | head -n1 )"
RUNTIME_VER="cpu"

case "$BACKEND" in
    cpu)
        GPU_ARCH_TAG="cpu"
        RUNTIME_VER="cpu"
        ;;
    cuda)
        NVCC_BIN="$(command -v nvcc || true)"
        if [ -z "$NVCC_BIN" ] && [ -x /opt/cuda/bin/nvcc ]; then
            NVCC_BIN="/opt/cuda/bin/nvcc"
        elif [ -z "$NVCC_BIN" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
            NVCC_BIN="/usr/local/cuda/bin/nvcc"
        fi
        if [ -z "$NVCC_BIN" ]; then
            echo "Error: nvcc not found; install CUDA Toolkit or build with 'cpu'." >&2
            exit 1
        fi
        CMAKE_ARGS+=(
            -DGGML_CUDA=ON
            -DCMAKE_CUDA_COMPILER="$NVCC_BIN"
            -DGGML_CUDA_FA=ON
            -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16"
        )
        CUDA_ARCH="${ZWAAN_CUDA_ARCH:-}"
        if [ -z "$CUDA_ARCH" ] && [ "$PROFILE" = "portable" ]; then
            CUDA_ARCH="75;80;86;89"
        fi
        if [ -n "$CUDA_ARCH" ]; then
            CMAKE_ARGS+=(-DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
            GPU_ARCH_TAG="cuda:${CUDA_ARCH}"
        else
            GPU_ARCH_TAG="cuda:native"
        fi
        RUNTIME_VER="$("$NVCC_BIN" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -n1 || echo cuda-unknown)"
        ;;
    rocm)
        ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
        if [ ! -x "$ROCM_PATH/bin/hipcc" ] && ! command -v hipcc >/dev/null 2>&1; then
            echo "Error: hipcc not found (checked $ROCM_PATH/bin/hipcc and PATH)." >&2
            exit 1
        fi
        ROCM_TARGETS="${ZWAAN_ROCM_TARGETS:-gfx942;gfx90a;gfx1100;gfx1101}"
        CMAKE_ARGS+=(
            -DGGML_HIP=ON
            -DGPU_TARGETS="$ROCM_TARGETS"
            -DAMDGPU_TARGETS="$ROCM_TARGETS"
            -DCMAKE_HIP_ARCHITECTURES="$ROCM_TARGETS"
            -DGGML_CUDA_FA=ON
            -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16"
        )
        if [ -x "$ROCM_PATH/llvm/bin/clang++" ]; then
            CMAKE_ARGS+=(
                -DCMAKE_C_COMPILER="$ROCM_PATH/llvm/bin/clang"
                -DCMAKE_CXX_COMPILER="$ROCM_PATH/llvm/bin/clang++"
            )
            COMPILER_VER="$("$ROCM_PATH/llvm/bin/clang++" --version 2>/dev/null | head -n1 || echo "$COMPILER_VER")"
        fi
        GPU_ARCH_TAG="rocm:${ROCM_TARGETS}"
        HIPCC_BIN="$(command -v hipcc || echo "$ROCM_PATH/bin/hipcc")"
        RUNTIME_VER="$("$HIPCC_BIN" --version 2>/dev/null | head -n1 || echo rocm-unknown)"
        ;;
    vulkan)
        if ! command -v glslc >/dev/null 2>&1; then
            echo "Error: glslc (shaderc) not found; install Vulkan SDK / shaderc + vulkan-headers." >&2
            exit 1
        fi
        CMAKE_ARGS+=(-DGGML_VULKAN=ON)
        GPU_ARCH_TAG="vulkan:spirv"
        RUNTIME_VER="$(glslc --version 2>/dev/null | head -n1 || echo vulkan-unknown)"
        ;;
esac

if [ "${#EXTRA_CMAKE_ARGS[@]}" -gt 0 ]; then
    CMAKE_ARGS+=("${EXTRA_CMAKE_ARGS[@]}")
fi

echo "[argus] Configuring $BACKEND ($PROFILE, cpu_isa=$TARGET_CPU_ISA, gpu_arch=$GPU_ARCH_TAG) in $BUILD_DIR..."
cmake "${CMAKE_ARGS[@]}"

echo "[argus] Building llama-server ($BACKEND/$PROFILE, -j$JOBS)..."
cmake --build "$BUILD_DIR" --target llama-server -j"$JOBS"

UPSTREAM_COMMIT="$(git -C "$LLAMA_DIR" rev-parse HEAD 2>/dev/null || echo "$LLAMA_CPP_REV")"
FP_CANONICAL="${PROFILE}|${TARGET_CPU_ISA}|${GPU_ARCH_TAG}|${BACKEND}|${COMPILER_VER}|${RUNTIME_VER}|${UPSTREAM_COMMIT}"
FP_HASH="$(printf '%s' "$FP_CANONICAL" | sha256sum | awk '{print $1}')"
FP_FILE="$BUILD_DIR/bin/argus_build_fingerprint.json"
mkdir -p "$BUILD_DIR/bin"
cat > "$FP_FILE" <<EOF
{
  "schema_version": 1,
  "profile": "${PROFILE}",
  "cpu_isa": "${TARGET_CPU_ISA}",
  "gpu_arch": "${GPU_ARCH_TAG}",
  "backend": "${BACKEND}",
  "compiler_version": "$(printf '%s' "$COMPILER_VER" | sed 's/"/\\"/g')",
  "runtime_version": "$(printf '%s' "$RUNTIME_VER" | sed 's/"/\\"/g')",
  "upstream_commit": "${UPSTREAM_COMMIT}",
  "fingerprint": "${FP_HASH}"
}
EOF

echo "[argus] Done: $BUILD_DIR/bin/llama-server"
echo "[argus] Build fingerprint: $FP_FILE ($FP_HASH)"
