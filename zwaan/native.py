"""Zero-dependency stdlib ctypes bindings to the Zwaan Native C99 ABI (`zwaan_engine.h`).

Loads `libzwaan_native_engine.so` (zero `libllama` dependency) from:
  1. Explicit `library_path` argument
  2. `ZWAAN_NATIVE_ENGINE_LIB` (fallback `ARGUS_NATIVE_ENGINE_LIB`)
  3. Bundled wheel payload `zwaan/_lib/libzwaan_native_engine.so`
  4. System dynamic linker search (`libzwaan_native_engine.so.1`)
"""

from __future__ import annotations

import codecs
import ctypes
import importlib.util
import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

ZWAAN_ENGINE_ABI_VERSION = 1

_KV_DTYPE_MAP = {
    "auto": 0,
    "f32": 1,
    "f16": 2,
    "bf16": 3,
    "q8_0": 4,
    "q5_0": 5,
    "q5_1": 6,
    "q4_0": 7,
    "q4_1": 8,
}

_DEVICE_KIND_NAMES = {0: "cpu", 1: "discrete_gpu", 2: "integrated_uma"}
_BACKEND_KIND_NAMES = {0: "cpu", 1: "cuda", 2: "rocm", 3: "vulkan", 4: "metal", 5: "unknown"}


class NativeEngineError(RuntimeError):
    """Error raised when loading or invoking the native Zwaan C ABI."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


class _EngineParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("quiet_logs", ctypes.c_bool),
        ("enable_timing", ctypes.c_bool),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class _EngineCapabilities(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("capability_flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("implementation_name", ctypes.c_char * 64),
        ("backend_name", ctypes.c_char * 32),
    ]


class _DeviceInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("device_kind", ctypes.c_uint32),
        ("backend_kind", ctypes.c_uint32),
        ("supports_async", ctypes.c_bool),
        ("supports_events", ctypes.c_bool),
        ("supports_pinned_host", ctypes.c_bool),
        ("supports_p3_async_dma", ctypes.c_bool),
        ("free_vram_bytes", ctypes.c_uint64),
        ("total_vram_bytes", ctypes.c_uint64),
        ("pci_bus_id", ctypes.c_char * 32),
        ("name", ctypes.c_char * 128),
    ]


class _ModelParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("n_gpu_layers", ctypes.c_int32),
        ("n_cpu_moe", ctypes.c_int32),
        ("load_mode", ctypes.c_uint32),
        ("lazy_mode", ctypes.c_uint32),
        ("no_host", ctypes.c_bool),
        ("use_mlock", ctypes.c_bool),
        ("_pad", ctypes.c_uint8 * 2),
        ("pci_bus_id", ctypes.c_char_p),
        ("tensor_overrides", ctypes.POINTER(ctypes.c_char_p)),
        ("n_tensor_overrides", ctypes.c_size_t),
    ]


class _ModelInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("vocab_size", ctypes.c_int32),
        ("n_layers", ctypes.c_int32),
        ("n_embd", ctypes.c_int32),
        ("n_ctx_train", ctypes.c_int32),
        ("n_experts", ctypes.c_int32),
        ("n_experts_used", ctypes.c_int32),
        ("bos_token", ctypes.c_int32),
        ("eos_token", ctypes.c_int32),
        ("has_chat_template", ctypes.c_bool),
        ("has_recurrent_state", ctypes.c_bool),
        ("has_sparse_indexer", ctypes.c_bool),
        ("has_per_layer_embd", ctypes.c_bool),
        ("model_size_bytes", ctypes.c_uint64),
        ("arch_name", ctypes.c_char * 64),
    ]


class _ContextParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("kv_offload", ctypes.c_bool),
        ("flash_attn", ctypes.c_bool),
        ("force_ubatch", ctypes.c_bool),
        ("p3_log", ctypes.c_bool),
        ("kv_type_k", ctypes.c_uint32),
        ("kv_type_v", ctypes.c_uint32),
        ("prefill_mode", ctypes.c_uint32),
        ("p3_buffers", ctypes.c_uint32),
        ("p3_min_tokens", ctypes.c_uint32),
        ("p3_chunk_mib", ctypes.c_uint32),
        ("vram_margin_bytes", ctypes.c_uint64),
        ("ram_reserve_bytes", ctypes.c_uint64),
        ("auto_policy", ctypes.c_bool),
        ("dynamic_ram", ctypes.c_bool),
        ("rs_gpu_opt", ctypes.c_bool),
        ("idx_gpu_opt", ctypes.c_bool),
        ("moe_split_opt", ctypes.c_bool),
        ("adaptive_mtp", ctypes.c_bool),
        ("_pad", ctypes.c_uint8 * 2),
        ("pci_bus_id", ctypes.c_char_p),
        ("p3_min_tokens_by_k", ctypes.c_char_p),
    ]


class _PagedKvParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
        ("block_size", ctypes.c_uint32), ("gpu_blocks", ctypes.c_uint32), ("host_blocks", ctypes.c_uint32),
        ("enable_prefix_cache", ctypes.c_bool), ("use_pinned_host", ctypes.c_bool), ("enable_checksums", ctypes.c_bool), ("_pad", ctypes.c_uint8),
        ("max_cached_blocks", ctypes.c_uint32), ("_pad2", ctypes.c_uint32),
        ("model_revision", ctypes.c_char_p), ("adapter_id", ctypes.c_char_p),
    ]


class _PagedKvStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
        ("block_size", ctypes.c_uint32), ("gpu_blocks_total", ctypes.c_uint32), ("gpu_blocks_used", ctypes.c_uint32), ("gpu_blocks_pinned", ctypes.c_uint32),
        ("host_blocks_total", ctypes.c_uint32), ("host_blocks_used", ctypes.c_uint32), ("host_blocks_pinned", ctypes.c_uint32),
        ("shared_blocks", ctypes.c_uint32), ("cached_unreferenced", ctypes.c_uint32), ("migrating_blocks", ctypes.c_uint32), ("_pad", ctypes.c_uint32),
        ("gpu_bytes_total", ctypes.c_uint64), ("host_bytes_total", ctypes.c_uint64),
        ("logical_kv_bytes", ctypes.c_uint64), ("physical_kv_bytes_used", ctypes.c_uint64),
        ("prefix_hits", ctypes.c_uint64), ("prefix_misses", ctypes.c_uint64),
        ("cow_copies", ctypes.c_uint64), ("cow_bytes", ctypes.c_uint64),
        ("mig_h2d_count", ctypes.c_uint64), ("mig_d2h_count", ctypes.c_uint64), ("mig_bytes", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64), ("reclaims", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class PagedKvParams:
    block_size: int = 16
    gpu_blocks: int = 0
    host_blocks: int = 0
    enable_prefix_cache: bool = True
    use_pinned_host: bool = True
    enable_checksums: bool = False
    max_cached_blocks: int = 0
    model_revision: Optional[str] = None
    adapter_id: Optional[str] = None


class _BatchView(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("tokens", ctypes.POINTER(ctypes.c_int32)),
        ("positions", ctypes.POINTER(ctypes.c_int32)),
        ("seq_ids", ctypes.POINTER(ctypes.c_int32)),
        ("logits_mask", ctypes.POINTER(ctypes.c_uint8)),
        ("n_tokens", ctypes.c_size_t),
    ]


class _SamplingParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("repeat_last_n", ctypes.c_int32),
        ("seed", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _SamplingExParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("base", _SamplingParams),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("stop_tokens", ctypes.POINTER(ctypes.c_int32)),
        ("n_stop_tokens", ctypes.c_size_t),
        ("out_stopped", ctypes.POINTER(ctypes.c_bool)),
    ]


@dataclass(frozen=True)
class SamplingParams:
    """Native per-request sampling & stopping configuration (greedy by default)."""

    temperature: float = 0.0
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.0
    repeat_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repeat_last_n: int = 64
    seed: int = 42
    stop_tokens: Tuple[int, ...] = ()
    stop_sequences: Tuple[str, ...] = ()


class _ChatMessage(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("content", ctypes.c_char_p),
    ]


@dataclass(frozen=True)
class EngineCapabilities:
    implementation_name: str
    backend_name: str
    capability_flags: int


@dataclass(frozen=True)
class DeviceInfo:
    name: str
    device_kind: str
    backend_kind: str
    pci_bus_id: str
    free_vram_bytes: int
    total_vram_bytes: int


@dataclass(frozen=True)
class ModelInfo:
    arch_name: str
    vocab_size: int
    n_layers: int
    n_embd: int
    n_ctx_train: int
    bos_token: int
    eos_token: int
    has_chat_template: bool
    model_size_bytes: int


_IS_WINDOWS = os.name == "nt" or platform.system().lower().startswith("win")
_IS_MACOS = platform.system().lower() == "darwin"
_NATIVE_LIB_NAMES: Tuple[str, ...] = (
    ("zwaan_native_engine.dll",)
    if _IS_WINDOWS
    else (
        ("libzwaan_native_engine.dylib", "libzwaan_native_engine.1.dylib")
        if _IS_MACOS
        else ("libzwaan_native_engine.so", "libzwaan_native_engine.so.1")
    )
)
_CUDA_PLUGIN_NAMES: Tuple[str, ...] = (
    ("ggml-cuda.dll",)
    if _IS_WINDOWS
    else (
        ()
        if _IS_MACOS
        else ("libggml-cuda.so", "libggml-cuda.so.1")
    )
)
_METAL_PLUGIN_NAMES: Tuple[str, ...] = ("libggml-metal.so", "libggml-metal.dylib") if _IS_MACOS else ()
_DLL_DIR_HANDLES: List[object] = []


def _add_dll_search_dir(path: Path) -> None:
    if not _IS_WINDOWS or not path.is_dir():
        return
    add_dir = getattr(os, "add_dll_directory", None)
    if add_dir is None:
        return
    try:
        _DLL_DIR_HANDLES.append(add_dir(str(path)))
    except OSError:
        pass


def _bundled_lib_dir() -> Path:
    return Path(__file__).resolve().parent / "_lib"


def native_library_path(explicit_path: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Return the first discovered path to the native engine library, or `None`."""
    if explicit_path is not None:
        return Path(explicit_path)
    for var in ("ZWAAN_NATIVE_ENGINE_LIB", "ARGUS_NATIVE_ENGINE_LIB"):
        val = os.environ.get(var, "").strip()
        if val:
            return Path(val)
    lib_dir = _bundled_lib_dir()
    for name in _NATIVE_LIB_NAMES:
        cand = lib_dir / name
        if cand.is_file():
            return cand
    return None


def _cuda_plugin_lib_dirs(lib_dir: Path) -> List[Path]:
    """Return directories that contain the GGML CUDA plugin (either bundled or `zwaan-inference-cuda`)."""
    if not _CUDA_PLUGIN_NAMES:
        return []
    dirs: List[Path] = []
    candidates: List[Path] = [lib_dir, lib_dir.parent.parent / "zwaan_cuda" / "_lib"]
    spec = importlib.util.find_spec("zwaan_cuda")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidates.append(Path(loc) / "_lib")
    for cand in candidates:
        if cand.is_dir() and cand not in dirs and any((cand / n).exists() for n in _CUDA_PLUGIN_NAMES):
            dirs.append(cand)
    return dirs


def _metal_plugin_lib_dirs(lib_dir: Path) -> List[Path]:
    """Return directories containing the GGML Metal backend plugin on macOS."""
    if not _METAL_PLUGIN_NAMES:
        return []
    dirs: List[Path] = []
    candidates: List[Path] = [lib_dir, lib_dir.parent.parent / "zwaan_metal" / "_lib"]
    for cand in candidates:
        if cand.is_dir() and cand not in dirs and any((cand / n).exists() for n in _METAL_PLUGIN_NAMES):
            dirs.append(cand)
    return dirs


_REQUIRED_CUDA12_DLLS: Tuple[str, ...] = (
    "cudart64_12.dll",
    "cublasLt64_12.dll",
    "cublas64_12.dll",
)


def _parse_cuda_version_tuple(dirname: str) -> Optional[Tuple[int, ...]]:
    """Parse directory names like 'v12.8' or 'v12.10.1' into numeric tuples."""
    raw = dirname.strip()
    if raw.startswith(("v", "V")):
        raw = raw[1:]
    parts = raw.split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def _has_required_cuda12_dlls(directory: Path) -> bool:
    return directory.is_dir() and all((directory / name).is_file() for name in _REQUIRED_CUDA12_DLLS)


def _discover_cuda_runtime_dirs(
    cuda_root: Optional[Path] = None,
    cuda_path_env: Optional[str] = None,
    path_env: Optional[str] = None,
) -> List[Path]:
    """Locate compatible user-installed NVIDIA CUDA runtime dirs.

    On Windows, strictly validates all required CUDA 12.x DLLs (cudart64_12.dll,
    cublasLt64_12.dll, cublas64_12.dll) so CUDA 13.x or incomplete directories
    are never added to AddDllDirectory/PATH.
    """
    search_dirs: List[Path] = []
    if _IS_WINDOWS:
        # 1. pip runtime wheels that ship CUDA 12 DLLs.
        for mod_name in ("nvidia.cuda_runtime", "nvidia.cublas"):
            try:
                spec = importlib.util.find_spec(mod_name)
            except ModuleNotFoundError:
                spec = None
            if spec and spec.submodule_search_locations:
                for loc in spec.submodule_search_locations:
                    cand = Path(loc) / "bin"
                    if (
                        cand.is_dir()
                        and any((cand / name).is_file() for name in _REQUIRED_CUDA12_DLLS)
                        and cand not in search_dirs
                    ):
                        search_dirs.append(cand)

        # 2. CUDA_PATH\bin only when all required CUDA 12 DLLs are present.
        env_cuda = (os.environ.get("CUDA_PATH", "") if cuda_path_env is None else cuda_path_env).strip()
        if env_cuda:
            cand = Path(env_cuda) / "bin"
            if _has_required_cuda12_dlls(cand) and cand not in search_dirs:
                search_dirs.append(cand)

        # 3. Valid CUDA 12 entries already on PATH.
        env_path = os.environ.get("PATH", "") if path_env is None else path_env
        for seg in env_path.split(";"):
            seg = seg.strip()
            if not seg:
                continue
            cand = Path(seg)
            if _has_required_cuda12_dlls(cand) and cand not in search_dirs:
                search_dirs.append(cand)

        # 4. Standard NVIDIA Toolkit install root: strictly v12.*, numeric descending.
        root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA") if cuda_root is None else cuda_root
        if root.is_dir():
            candidates: List[Tuple[Tuple[int, ...], Path]] = []
            for child in root.iterdir():
                if not child.is_dir():
                    continue
                ver = _parse_cuda_version_tuple(child.name)
                if ver is None or ver[0] != 12:
                    continue
                cand = child / "bin"
                if _has_required_cuda12_dlls(cand):
                    candidates.append((ver, cand))
            candidates.sort(key=lambda item: item[0], reverse=True)
            for _, cand in candidates:
                if cand not in search_dirs:
                    search_dirs.append(cand)
        return search_dirs

    for mod_name in ("nvidia.cuda_runtime", "nvidia.cublas"):
        try:
            spec = importlib.util.find_spec(mod_name)
        except ModuleNotFoundError:
            spec = None
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                cand = Path(loc) / "lib"
                if cand.is_dir() and cand not in search_dirs:
                    search_dirs.append(cand)
    for sys_dir in ("/usr/local/cuda/lib64", "/opt/cuda/lib64"):
        p = Path(sys_dir)
        if p.is_dir() and p not in search_dirs:
            search_dirs.append(p)
    return search_dirs


def _preload_optional_cuda_runtime(lib_dir: Path) -> None:
    """Best-effort preload of user-installed NVIDIA CUDA runtime libraries when ggml-cuda is present."""
    if not _cuda_plugin_lib_dirs(lib_dir):
        return
    search_dirs = _discover_cuda_runtime_dirs()
    if _IS_WINDOWS:
        for d in search_dirs:
            _add_dll_search_dir(d)
        for dll_name in _REQUIRED_CUDA12_DLLS:
            for d in search_dirs:
                cand = d / dll_name
                if cand.is_file():
                    try:
                        ctypes.CDLL(str(cand))
                        break
                    except OSError:
                        continue
        return
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    for lib_base in ("libcudart.so", "libcublasLt.so", "libcublas.so"):
        loaded = False
        for d in search_dirs:
            for cand in sorted(d.glob(f"{lib_base}.*"), reverse=True):
                if cand.is_file():
                    try:
                        ctypes.CDLL(str(cand), mode=rtld_global)
                        loaded = True
                        break
                    except OSError:
                        continue
            if loaded:
                break


def _bind_api(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    u32 = ctypes.c_uint32
    sz = ctypes.c_size_t
    cp = ctypes.c_char_p
    cb = ctypes.c_bool

    lib.zwaan_engine_abi_version.restype = u32
    lib.zwaan_status_name.argtypes = [i32]
    lib.zwaan_status_name.restype = cp
    lib.zwaan_last_error_message.restype = cp

    lib.zwaan_engine_default_params.restype = _EngineParams
    lib.zwaan_model_default_params.restype = _ModelParams
    lib.zwaan_context_default_params.restype = _ContextParams
    lib.zwaan_sampling_default_params.restype = _SamplingParams
    if hasattr(lib, "zwaan_sampling_ex_default_params"):
        lib.zwaan_sampling_ex_default_params.restype = _SamplingExParams

    lib.zwaan_engine_create.argtypes = [ctypes.POINTER(_EngineParams), ctypes.POINTER(vp)]
    lib.zwaan_engine_create.restype = i32
    lib.zwaan_engine_free.argtypes = [vp]
    lib.zwaan_engine_get_capabilities.argtypes = [vp, ctypes.POINTER(_EngineCapabilities)]
    lib.zwaan_engine_get_capabilities.restype = i32
    lib.zwaan_engine_discover_devices.argtypes = [vp, ctypes.POINTER(_DeviceInfo), sz, ctypes.POINTER(sz)]
    lib.zwaan_engine_discover_devices.restype = i32

    lib.zwaan_model_load.argtypes = [vp, cp, ctypes.POINTER(_ModelParams), ctypes.POINTER(vp)]
    lib.zwaan_model_load.restype = i32
    lib.zwaan_model_free.argtypes = [vp]
    lib.zwaan_model_get_info.argtypes = [vp, ctypes.POINTER(_ModelInfo)]
    lib.zwaan_model_get_info.restype = i32

    lib.zwaan_context_create.argtypes = [vp, ctypes.POINTER(_ContextParams), ctypes.POINTER(vp)]
    lib.zwaan_context_create.restype = i32
    lib.zwaan_context_free.argtypes = [vp]
    lib.zwaan_context_reset.argtypes = [vp]
    lib.zwaan_context_reset.restype = i32
    lib.zwaan_eval_prefill.argtypes = [vp, i32, ctypes.POINTER(i32), sz, i32, cb]
    lib.zwaan_eval_prefill.restype = i32
    lib.zwaan_eval_decode.argtypes = [vp, i32, i32, i32, cb]
    lib.zwaan_eval_decode.restype = i32
    lib.zwaan_eval_batch.argtypes = [vp, ctypes.POINTER(_BatchView)]
    lib.zwaan_eval_batch.restype = i32
    lib.zwaan_kv_rollback.argtypes = [vp, i32, i32, i32]
    lib.zwaan_kv_rollback.restype = i32
    lib.zwaan_kv_seq_pos_max.argtypes = [vp, i32, ctypes.POINTER(i32)]
    lib.zwaan_kv_seq_pos_max.restype = i32
    if hasattr(lib, "zwaan_seq_create"):
        lib.zwaan_seq_create.argtypes = [vp, i32, ctypes.POINTER(i32)]
        lib.zwaan_seq_create.restype = i32
    if hasattr(lib, "zwaan_seq_destroy"):
        lib.zwaan_seq_destroy.argtypes = [vp, i32]
        lib.zwaan_seq_destroy.restype = i32
    if hasattr(lib, "zwaan_seq_reset"):
        lib.zwaan_seq_reset.argtypes = [vp, i32]
        lib.zwaan_seq_reset.restype = i32
    if hasattr(lib, "zwaan_seq_set_seed"):
        lib.zwaan_seq_set_seed.argtypes = [vp, i32, u32]
        lib.zwaan_seq_set_seed.restype = i32
    if hasattr(lib, "zwaan_paged_kv_default_params"):
        lib.zwaan_paged_kv_default_params.restype = _PagedKvParams
        lib.zwaan_context_create_paged.argtypes = [vp, ctypes.POINTER(_ContextParams), ctypes.POINTER(_PagedKvParams), ctypes.POINTER(vp)]
        lib.zwaan_context_create_paged.restype = i32
        lib.zwaan_seq_fork_prefix.argtypes = [vp, i32, i32, i32, ctypes.POINTER(i32)]
        lib.zwaan_seq_fork_prefix.restype = i32
        lib.zwaan_kv_get_paged_stats.argtypes = [vp, ctypes.POINTER(_PagedKvStats)]
        lib.zwaan_kv_get_paged_stats.restype = i32
        lib.zwaan_kv_migrate_seq.argtypes = [vp, i32, u32]
        lib.zwaan_kv_migrate_seq.restype = i32
    lib.zwaan_sample_next.argtypes = [vp, i32, ctypes.POINTER(_SamplingParams), ctypes.POINTER(i32), sz, ctypes.POINTER(i32)]
    lib.zwaan_sample_next.restype = i32
    if hasattr(lib, "zwaan_sample_next_ex"):
        lib.zwaan_sample_next_ex.argtypes = [vp, i32, ctypes.POINTER(_SamplingExParams), ctypes.POINTER(i32), sz, ctypes.POINTER(i32)]
        lib.zwaan_sample_next_ex.restype = i32

    lib.zwaan_tokenize.argtypes = [vp, cp, sz, cb, cb, ctypes.POINTER(i32), sz, ctypes.POINTER(sz)]
    lib.zwaan_tokenize.restype = i32
    lib.zwaan_token_to_piece.argtypes = [vp, i32, cb, ctypes.c_char_p, sz, ctypes.POINTER(sz)]
    lib.zwaan_token_to_piece.restype = i32
    lib.zwaan_detokenize.argtypes = [vp, ctypes.POINTER(i32), sz, cb, cb, ctypes.c_char_p, sz, ctypes.POINTER(sz)]
    lib.zwaan_detokenize.restype = i32
    lib.zwaan_token_is_eog.argtypes = [vp, i32]
    lib.zwaan_token_is_eog.restype = cb
    lib.zwaan_apply_chat_template.argtypes = [
        vp, cp, ctypes.POINTER(_ChatMessage), sz, cb, ctypes.c_char_p, sz, ctypes.POINTER(sz)
    ]
    lib.zwaan_apply_chat_template.restype = i32
    return lib


def _check(lib: ctypes.CDLL, status: int, action: str) -> None:
    if status == 0:
        return
    st_name = (lib.zwaan_status_name(status) or b"UNKNOWN").decode("utf-8", "replace")
    detail = (lib.zwaan_last_error_message() or b"").decode("utf-8", "replace")
    msg = f"{action} failed ({st_name})" + (f": {detail}" if detail else "")
    raise NativeEngineError(msg, status=status)


class NativeEngine:
    """In-process Zwaan Native inference engine (`libzwaan_native_engine.so`, zero `libllama`)."""

    def __init__(
        self,
        *,
        library_path: Optional[Union[str, Path]] = None,
        quiet_logs: bool = True,
        enable_timing: bool = False,
    ) -> None:
        self._handle = ctypes.c_void_p()
        resolved = native_library_path(library_path)
        if resolved is not None:
            _add_dll_search_dir(resolved.parent)
            _preload_optional_cuda_runtime(resolved.parent)
            candidates = [str(resolved)]
        else:
            candidates = list(reversed(_NATIVE_LIB_NAMES))

        lib = None
        last_err: Optional[OSError] = None
        for cand in candidates:
            try:
                lib = ctypes.CDLL(cand)
                self.library_path = cand
                break
            except OSError as exc:
                last_err = exc
        if lib is None:
            sys_desc = f"{platform.system()} {platform.machine()}"
            expected = _NATIVE_LIB_NAMES[0]
            raise NativeEngineError(
                f"Unable to load {expected} on {sys_desc} ({last_err}). "
                "Prebuilt native wheels target Linux x86_64; portable releases are provided for "
                "Windows x86_64 (ZIP) and macOS (tar.gz). Build from source or set ZWAAN_NATIVE_ENGINE_LIB. See "
                "https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/installation/building-from-source.md"
            ) from last_err

        self._lib = _bind_api(lib)
        abi = int(self._lib.zwaan_engine_abi_version())
        if abi != ZWAAN_ENGINE_ABI_VERSION:
            raise NativeEngineError(f"ABI version mismatch: library reports {abi}, expected {ZWAAN_ENGINE_ABI_VERSION}")

        params = self._lib.zwaan_engine_default_params()
        params.quiet_logs = quiet_logs
        params.enable_timing = enable_timing
        _check(self._lib, self._lib.zwaan_engine_create(ctypes.byref(params), ctypes.byref(self._handle)), "zwaan_engine_create")

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.zwaan_engine_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "NativeEngine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def capabilities(self) -> EngineCapabilities:
        caps = _EngineCapabilities(struct_size=ctypes.sizeof(_EngineCapabilities), abi_version=ZWAAN_ENGINE_ABI_VERSION)
        _check(self._lib, self._lib.zwaan_engine_get_capabilities(self._handle, ctypes.byref(caps)), "zwaan_engine_get_capabilities")
        return EngineCapabilities(
            implementation_name=caps.implementation_name.decode("utf-8", "replace"),
            backend_name=caps.backend_name.decode("utf-8", "replace"),
            capability_flags=int(caps.capability_flags),
        )

    def devices(self) -> List[DeviceInfo]:
        max_devs = 16
        arr = (_DeviceInfo * max_devs)()
        for item in arr:
            item.struct_size = ctypes.sizeof(_DeviceInfo)
            item.abi_version = ZWAAN_ENGINE_ABI_VERSION
        count = ctypes.c_size_t(0)
        _check(self._lib, self._lib.zwaan_engine_discover_devices(self._handle, arr, max_devs, ctypes.byref(count)), "zwaan_engine_discover_devices")
        out: List[DeviceInfo] = []
        for i in range(min(int(count.value), max_devs)):
            d = arr[i]
            out.append(
                DeviceInfo(
                    name=d.name.decode("utf-8", "replace"),
                    device_kind=_DEVICE_KIND_NAMES.get(int(d.device_kind), "unknown"),
                    backend_kind=_BACKEND_KIND_NAMES.get(int(d.backend_kind), "unknown"),
                    pci_bus_id=d.pci_bus_id.decode("utf-8", "replace"),
                    free_vram_bytes=int(d.free_vram_bytes),
                    total_vram_bytes=int(d.total_vram_bytes),
                )
            )
        return out

    def load_model(
        self,
        model_path: Union[str, Path],
        *,
        n_gpu_layers: Union[int, str] = "auto",
        pci_bus_id: Optional[str] = None,
    ) -> "NativeModel":
        params = self._lib.zwaan_model_default_params()
        if n_gpu_layers == "auto":
            has_gpu = any(d.device_kind != "cpu" for d in self.devices())
            params.n_gpu_layers = 99 if has_gpu else 0
        else:
            params.n_gpu_layers = int(n_gpu_layers)
        pci_b = pci_bus_id.encode("utf-8") if pci_bus_id else None
        params.pci_bus_id = pci_b
        handle = ctypes.c_void_p()
        path_b = os.fsencode(str(model_path))
        _check(self._lib, self._lib.zwaan_model_load(self._handle, path_b, ctypes.byref(params), ctypes.byref(handle)), "zwaan_model_load")
        return NativeModel(self, handle)


class NativeModel:
    """Loaded GGUF model handle owned by a `NativeEngine`."""

    def __init__(self, engine: NativeEngine, handle: ctypes.c_void_p) -> None:
        self._engine = engine
        self._lib = engine._lib
        self._handle = handle

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.zwaan_model_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "NativeModel":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def info(self) -> ModelInfo:
        mi = _ModelInfo(struct_size=ctypes.sizeof(_ModelInfo), abi_version=ZWAAN_ENGINE_ABI_VERSION)
        _check(self._lib, self._lib.zwaan_model_get_info(self._handle, ctypes.byref(mi)), "zwaan_model_get_info")
        return ModelInfo(
            arch_name=mi.arch_name.decode("utf-8", "replace"),
            vocab_size=int(mi.vocab_size),
            n_layers=int(mi.n_layers),
            n_embd=int(mi.n_embd),
            n_ctx_train=int(mi.n_ctx_train),
            bos_token=int(mi.bos_token),
            eos_token=int(mi.eos_token),
            has_chat_template=bool(mi.has_chat_template),
            model_size_bytes=int(mi.model_size_bytes),
        )

    def tokenize(self, text: str, *, add_special: bool = True, parse_special: bool = False) -> List[int]:
        raw = text.encode("utf-8")
        need = ctypes.c_size_t(0)
        st = self._lib.zwaan_tokenize(self._handle, raw, len(raw), add_special, parse_special, None, 0, ctypes.byref(need))
        if st not in (0, 9):  # OK or BUFFER_TOO_SMALL
            _check(self._lib, st, "zwaan_tokenize")
        n = int(need.value)
        if n == 0:
            return []
        buf = (ctypes.c_int32 * n)()
        _check(self._lib, self._lib.zwaan_tokenize(self._handle, raw, len(raw), add_special, parse_special, buf, n, ctypes.byref(need)), "zwaan_tokenize")
        return [int(buf[i]) for i in range(int(need.value))]

    def token_to_bytes(self, token: int, *, special: bool = False) -> bytes:
        need = ctypes.c_size_t(0)
        buf = ctypes.create_string_buffer(256)
        st = self._lib.zwaan_token_to_piece(self._handle, int(token), special, buf, len(buf), ctypes.byref(need))
        if st == 9:
            buf = ctypes.create_string_buffer(int(need.value) + 1)
            st = self._lib.zwaan_token_to_piece(self._handle, int(token), special, buf, len(buf), ctypes.byref(need))
        _check(self._lib, st, "zwaan_token_to_piece")
        return buf.raw[: int(need.value)]

    def detokenize(self, tokens: Sequence[int], *, remove_special: bool = False, unparse_special: bool = False) -> str:
        if not tokens:
            return ""
        arr = (ctypes.c_int32 * len(tokens))(*tokens)
        need = ctypes.c_size_t(0)
        st = self._lib.zwaan_detokenize(self._handle, arr, len(tokens), remove_special, unparse_special, None, 0, ctypes.byref(need))
        if st not in (0, 9):
            _check(self._lib, st, "zwaan_detokenize")
        buf = ctypes.create_string_buffer(int(need.value) + 1)
        _check(self._lib, self._lib.zwaan_detokenize(self._handle, arr, len(tokens), remove_special, unparse_special, buf, len(buf), ctypes.byref(need)), "zwaan_detokenize")
        return buf.raw[: int(need.value)].decode("utf-8", "replace")

    def is_eog(self, token: int) -> bool:
        return bool(self._lib.zwaan_token_is_eog(self._handle, int(token)))

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        add_assistant: bool = True,
        template_override: Optional[str] = None,
    ) -> str:
        c_msgs = (_ChatMessage * len(messages))()
        keep: List[bytes] = []
        for i, m in enumerate(messages):
            rb = m["role"].encode("utf-8")
            cb = m["content"].encode("utf-8")
            keep.extend((rb, cb))
            c_msgs[i] = _ChatMessage(role=rb, content=cb)
        tmpl_b = template_override.encode("utf-8") if template_override is not None else None
        need = ctypes.c_size_t(0)
        st = self._lib.zwaan_apply_chat_template(self._handle, tmpl_b, c_msgs, len(messages), add_assistant, None, 0, ctypes.byref(need))
        if st not in (0, 9):
            _check(self._lib, st, "zwaan_apply_chat_template")
        buf = ctypes.create_string_buffer(int(need.value) + 1)
        _check(self._lib, self._lib.zwaan_apply_chat_template(self._handle, tmpl_b, c_msgs, len(messages), add_assistant, buf, len(buf), ctypes.byref(need)), "zwaan_apply_chat_template")
        return buf.raw[: int(need.value)].decode("utf-8", "replace")

    def create_context(
        self, *, n_ctx: int = 2048, n_ubatch: int = 512, n_seq_max: int = 1,
        n_threads: Optional[int] = None, kv_type: str = "f16", kv_offload: bool = True,
        flash_attn: bool = True, paged_kv: Optional[PagedKvParams] = None,
    ) -> "NativeContext":
        kv_code = _KV_DTYPE_MAP.get(kv_type.lower())
        if kv_code is None:
            raise ValueError(f"Unsupported kv_type {kv_type!r}; choose one of {sorted(_KV_DTYPE_MAP)}")
        params = self._lib.zwaan_context_default_params()
        params.n_ctx = int(n_ctx)
        params.n_batch = int(n_ctx)
        params.n_ubatch = int(min(n_ubatch, n_ctx))
        params.n_seq_max = int(n_seq_max)
        threads = int(n_threads) if n_threads is not None else max(1, min(4, os.cpu_count() or 1))
        params.n_threads = threads
        params.n_threads_batch = threads
        params.kv_offload = bool(kv_offload)
        params.flash_attn = bool(flash_attn)
        params.kv_type_k = kv_code
        params.kv_type_v = kv_code
        handle = ctypes.c_void_p()
        if paged_kv is not None:
            if not hasattr(self._lib, "zwaan_context_create_paged"):
                raise NativeEngineError("Loaded engine library does not export zwaan_context_create_paged")
            pk = self._lib.zwaan_paged_kv_default_params()
            pk.block_size = int(paged_kv.block_size)
            pk.gpu_blocks = int(paged_kv.gpu_blocks)
            pk.host_blocks = int(paged_kv.host_blocks)
            pk.enable_prefix_cache = bool(paged_kv.enable_prefix_cache)
            pk.use_pinned_host = bool(paged_kv.use_pinned_host)
            pk.enable_checksums = bool(paged_kv.enable_checksums)
            pk.max_cached_blocks = int(paged_kv.max_cached_blocks)
            rev_b = paged_kv.model_revision.encode("utf-8") if paged_kv.model_revision else None
            ad_b = paged_kv.adapter_id.encode("utf-8") if paged_kv.adapter_id else None
            pk.model_revision = rev_b
            pk.adapter_id = ad_b
            _check(self._lib, self._lib.zwaan_context_create_paged(self._handle, ctypes.byref(params), ctypes.byref(pk), ctypes.byref(handle)), "zwaan_context_create_paged")
        else:
            _check(self._lib, self._lib.zwaan_context_create(self._handle, ctypes.byref(params), ctypes.byref(handle)), "zwaan_context_create")
        return NativeContext(self, handle)

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        n_ctx: int = 2048,
        n_threads: Optional[int] = None,
        kv_type: str = "f16",
        add_special: bool = True,
        parse_special: bool = False,
        sampling: Optional[SamplingParams] = None,
    ) -> Iterator[str]:
        """Streaming generation directly on the native engine (greedy by default)."""
        tokens = self.tokenize(prompt, add_special=add_special, parse_special=parse_special)
        if not tokens:
            return
        with self.create_context(
            n_ctx=max(n_ctx, len(tokens) + max_tokens + 64),
            n_threads=n_threads,
            kv_type=kv_type,
        ) as ctx:
            yield from ctx.generate_tokens_stream(tokens, max_tokens=max_tokens, sampling=sampling)

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        n_ctx: int = 2048,
        n_threads: Optional[int] = None,
        kv_type: str = "f16",
        add_special: bool = True,
        parse_special: bool = False,
        sampling: Optional[SamplingParams] = None,
    ) -> str:
        """Text generation directly on the native engine (greedy by default)."""
        return "".join(
            self.generate_stream(
                prompt,
                max_tokens=max_tokens,
                n_ctx=n_ctx,
                n_threads=n_threads,
                kv_type=kv_type,
                add_special=add_special,
                parse_special=parse_special,
                sampling=sampling,
            )
        )


class NativeContext:
    """Mutable per-conversation execution context owned by a `NativeModel`."""

    def __init__(self, model: NativeModel, handle: ctypes.c_void_p) -> None:
        self._model = model
        self._lib = model._lib
        self._handle = handle

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.zwaan_context_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "NativeContext":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self) -> None:
        _check(self._lib, self._lib.zwaan_context_reset(self._handle), "zwaan_context_reset")

    def prefill(self, tokens: Sequence[int], *, pos_start: int = 0, seq_id: int = 0, compute_last_logits: bool = True) -> None:
        arr = (ctypes.c_int32 * len(tokens))(*tokens)
        _check(self._lib, self._lib.zwaan_eval_prefill(self._handle, seq_id, arr, len(tokens), pos_start, compute_last_logits), "zwaan_eval_prefill")

    def decode(self, token: int, *, pos: int, seq_id: int = 0, compute_logits: bool = True) -> None:
        _check(self._lib, self._lib.zwaan_eval_decode(self._handle, seq_id, int(token), pos, compute_logits), "zwaan_eval_decode")

    def seq_create(self, requested_seq_id: Optional[int] = None) -> int:
        if not hasattr(self._lib, "zwaan_seq_create"):
            raise NativeEngineError("Loaded engine library does not export zwaan_seq_create")
        out_id = ctypes.c_int32(-1)
        req = -1 if requested_seq_id is None else int(requested_seq_id)
        _check(self._lib, self._lib.zwaan_seq_create(self._handle, req, ctypes.byref(out_id)), "zwaan_seq_create")
        return int(out_id.value)

    def seq_destroy(self, seq_id: int) -> None:
        if not hasattr(self._lib, "zwaan_seq_destroy"):
            raise NativeEngineError("Loaded engine library does not export zwaan_seq_destroy")
        _check(self._lib, self._lib.zwaan_seq_destroy(self._handle, int(seq_id)), "zwaan_seq_destroy")

    def seq_reset(self, seq_id: int) -> None:
        if not hasattr(self._lib, "zwaan_seq_reset"):
            raise NativeEngineError("Loaded engine library does not export zwaan_seq_reset")
        _check(self._lib, self._lib.zwaan_seq_reset(self._handle, int(seq_id)), "zwaan_seq_reset")

    def seq_set_seed(self, seq_id: int, seed: int) -> None:
        if not hasattr(self._lib, "zwaan_seq_set_seed"):
            raise NativeEngineError("Loaded engine library does not export zwaan_seq_set_seed")
        _check(self._lib, self._lib.zwaan_seq_set_seed(self._handle, int(seq_id), int(seed)), "zwaan_seq_set_seed")

    def seq_fork_prefix(self, src_seq_id: int, dst_seq_id: int, prefix_len: int = -1) -> int:
        if not hasattr(self._lib, "zwaan_seq_fork_prefix"):
            raise NativeEngineError("Loaded engine library does not export zwaan_seq_fork_prefix")
        out = ctypes.c_int32(0)
        _check(self._lib, self._lib.zwaan_seq_fork_prefix(self._handle, int(src_seq_id), int(dst_seq_id), int(prefix_len), ctypes.byref(out)), "zwaan_seq_fork_prefix")
        return int(out.value)

    def kv_migrate_seq(self, seq_id: int, target_tier: Union[int, str]) -> None:
        if not hasattr(self._lib, "zwaan_kv_migrate_seq"):
            raise NativeEngineError("Loaded engine library does not export zwaan_kv_migrate_seq")
        tier = {"host": 0, "gpu": 1}.get(target_tier.lower()) if isinstance(target_tier, str) else int(target_tier)
        if tier not in (0, 1):
            raise ValueError(f"Invalid target_tier {target_tier!r}; expected 'host'/0 or 'gpu'/1")
        _check(self._lib, self._lib.zwaan_kv_migrate_seq(self._handle, int(seq_id), tier), "zwaan_kv_migrate_seq")

    def paged_kv_stats(self) -> Dict[str, int]:
        if not hasattr(self._lib, "zwaan_kv_get_paged_stats"):
            raise NativeEngineError("Loaded engine library does not export zwaan_kv_get_paged_stats")
        st = _PagedKvStats(struct_size=ctypes.sizeof(_PagedKvStats), abi_version=ZWAAN_ENGINE_ABI_VERSION)
        _check(self._lib, self._lib.zwaan_kv_get_paged_stats(self._handle, ctypes.byref(st)), "zwaan_kv_get_paged_stats")
        return {k: int(getattr(st, k)) for k, _ in _PagedKvStats._fields_ if not k.startswith("_") and k not in ("struct_size", "abi_version")}

    def kv_rollback(self, pos_min: int, pos_max: int = -1, *, seq_id: int = 0) -> None:
        _check(self._lib, self._lib.zwaan_kv_rollback(self._handle, int(seq_id), int(pos_min), int(pos_max)), "zwaan_kv_rollback")

    def kv_pos_max(self, seq_id: int = 0) -> int:
        out = ctypes.c_int32(-1)
        _check(self._lib, self._lib.zwaan_kv_seq_pos_max(self._handle, int(seq_id), ctypes.byref(out)), "zwaan_kv_seq_pos_max")
        return int(out.value)

    def eval_batch(
        self,
        tokens: Sequence[int],
        positions: Sequence[int],
        *,
        seq_ids: Optional[Sequence[int]] = None,
        logits_mask: Optional[Sequence[int]] = None,
    ) -> None:
        n = len(tokens)
        if len(positions) != n or (seq_ids is not None and len(seq_ids) != n) or (logits_mask is not None and len(logits_mask) != n):
            raise ValueError("eval_batch sequences must have matching length")
        t_arr = (ctypes.c_int32 * n)(*tokens)
        p_arr = (ctypes.c_int32 * n)(*positions)
        s_arr = (ctypes.c_int32 * n)(*seq_ids) if seq_ids is not None else None
        m_arr = (ctypes.c_uint8 * n)(*logits_mask) if logits_mask is not None else None
        view = _BatchView(
            struct_size=ctypes.sizeof(_BatchView),
            abi_version=ZWAAN_ENGINE_ABI_VERSION,
            tokens=t_arr,
            positions=p_arr,
            seq_ids=s_arr,
            logits_mask=m_arr,
            n_tokens=n,
        )
        _check(self._lib, self._lib.zwaan_eval_batch(self._handle, ctypes.byref(view)), "zwaan_eval_batch")

    def sample_next(
        self,
        sampling: Optional[SamplingParams] = None,
        *,
        output_index: int = -1,
        recent_tokens: Sequence[int] = (),
    ) -> int:
        cfg = sampling or SamplingParams()
        recent_arr = (ctypes.c_int32 * len(recent_tokens))(*recent_tokens) if recent_tokens else None
        out = ctypes.c_int32(-1)
        if (cfg.frequency_penalty != 0.0 or cfg.presence_penalty != 0.0 or cfg.stop_tokens) and hasattr(
            self._lib, "zwaan_sample_next_ex"
        ):
            ex = self._lib.zwaan_sampling_ex_default_params()
            ex.base.temperature = float(cfg.temperature)
            ex.base.top_k = int(cfg.top_k)
            ex.base.top_p = float(cfg.top_p)
            ex.base.min_p = float(cfg.min_p)
            ex.base.repeat_penalty = float(cfg.repeat_penalty)
            ex.base.repeat_last_n = int(cfg.repeat_last_n)
            ex.base.seed = int(cfg.seed)
            ex.frequency_penalty = float(cfg.frequency_penalty)
            ex.presence_penalty = float(cfg.presence_penalty)
            stop_arr = (ctypes.c_int32 * len(cfg.stop_tokens))(*cfg.stop_tokens) if cfg.stop_tokens else None
            ex.stop_tokens = stop_arr
            ex.n_stop_tokens = len(cfg.stop_tokens)
            _check(
                self._lib,
                self._lib.zwaan_sample_next_ex(
                    self._handle, int(output_index), ctypes.byref(ex), recent_arr, len(recent_tokens), ctypes.byref(out)
                ),
                "zwaan_sample_next_ex",
            )
            return int(out.value)
        sp = self._lib.zwaan_sampling_default_params()
        sp.temperature = float(cfg.temperature)
        sp.top_k = int(cfg.top_k)
        sp.top_p = float(cfg.top_p)
        sp.min_p = float(cfg.min_p)
        sp.repeat_penalty = float(cfg.repeat_penalty)
        sp.repeat_last_n = int(cfg.repeat_last_n)
        sp.seed = int(cfg.seed)
        _check(
            self._lib,
            self._lib.zwaan_sample_next(
                self._handle, int(output_index), ctypes.byref(sp), recent_arr, len(recent_tokens), ctypes.byref(out)
            ),
            "zwaan_sample_next",
        )
        return int(out.value)

    def sample_greedy(self, *, output_index: int = -1) -> int:
        return self.sample_next(SamplingParams(temperature=0.0), output_index=output_index)

    def generate_tokens_stream(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int = 64,
        sampling: Optional[SamplingParams] = None,
    ) -> Iterator[str]:
        cfg = sampling or SamplingParams()
        stops = [s for s in cfg.stop_sequences if s]
        stop_tok_set = set(cfg.stop_tokens)
        self.prefill(prompt_tokens, pos_start=0, compute_last_logits=True)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        history: List[int] = list(prompt_tokens)
        pending = ""
        pos = len(prompt_tokens)
        stopped_by_seq = False
        for step in range(max_tokens):
            tok = self.sample_next(cfg, recent_tokens=history)
            if self._model.is_eog(tok) or tok in stop_tok_set:
                break
            history.append(tok)
            piece = decoder.decode(self._model.token_to_bytes(tok), final=False)
            if piece:
                pending += piece
                if stops:
                    cut = min((idx for idx in (pending.find(s) for s in stops) if idx >= 0), default=-1)
                    if cut >= 0:
                        if cut > 0:
                            yield pending[:cut]
                        pending = ""
                        stopped_by_seq = True
                        break
                    hold = max(
                        (k for s in stops for k in range(1, min(len(pending), len(s) - 1) + 1) if pending.endswith(s[:k])),
                        default=0,
                    )
                    emit = len(pending) - hold
                    if emit > 0:
                        yield pending[:emit]
                        pending = pending[emit:]
                else:
                    yield pending
                    pending = ""
            if step + 1 < max_tokens:
                self.decode(tok, pos=pos, compute_logits=True)
                pos += 1
        if not stopped_by_seq:
            tail = pending + decoder.decode(b"", final=True)
            if tail:
                if stops:
                    cut = min((idx for idx in (tail.find(s) for s in stops) if idx >= 0), default=-1)
                    if cut >= 0:
                        tail = tail[:cut]
                if tail:
                    yield tail
