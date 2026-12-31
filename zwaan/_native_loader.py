"""Dynamic library discovery, Windows CUDA 12/13 diagnostics, and 47-symbol C ABI binding."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import re
from pathlib import Path
from typing import List, Optional, Tuple, Union

from ._native_abi import (
    _ABORT_CALLBACK_FN,
    _BatchView,
    _ChatMessage,
    _ContextParams,
    _DeviceInfo,
    _EngineCapabilities,
    _EngineParams,
    _ExecStats,
    _LogitsView,
    _ModelInfo,
    _ModelParams,
    _PagedKvParams,
    _PagedKvStats,
    _SamplingExParams,
    _SamplingParams,
    _Telemetry,
)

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
_CORE_LIB_NAMES: Tuple[str, ...] = (
    ("zwaan_native_core.dll",)
    if _IS_WINDOWS
    else (
        ("libzwaan_native_core.dylib", "libzwaan_native_core.1.dylib")
        if _IS_MACOS
        else ("libzwaan_native_core.so", "libzwaan_native_core.so.1")
    )
)
_CUDA_PLUGIN_NAMES: Tuple[str, ...] = (
    ("ggml-cuda.dll",)
    if _IS_WINDOWS
    else (() if _IS_MACOS else ("libggml-cuda.so", "libggml-cuda.so.1"))
)
_METAL_PLUGIN_NAMES: Tuple[str, ...] = (
    ("libggml-metal.so", "libggml-metal.dylib") if _IS_MACOS else ()
)
_DLL_DIR_HANDLES: List[object] = []

_REQUIRED_CUDA12_DLLS: Tuple[str, ...] = (
    "cudart64_12.dll",
    "cublasLt64_12.dll",
    "cublas64_12.dll",
)
_REQUIRED_CUDA13_DLLS: Tuple[str, ...] = (
    "cudart64_13.dll",
    "cublasLt64_13.dll",
    "cublas64_13.dll",
)
_DEFAULT_WIN_CUDA_ROOT = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
_LINUX_CUDART_SONAME_RE = re.compile(rb"libcudart\.so\.(\d+)\x00")


def _detect_linux_cuda_plugin_major(plugin_dirs: List[Path]) -> int:
    """Detect required CUDA major SONAME from Linux `libggml-cuda.so` `.dynstr` (defaults to 12)."""
    chunk_size = 1 << 20
    overlap = 64
    max_scan = 256 << 20
    for directory in plugin_dirs:
        for name in _CUDA_PLUGIN_NAMES:
            cand = directory / name
            if not cand.is_file():
                continue
            try:
                with cand.open("rb") as fh:
                    tail = b""
                    scanned = 0
                    while scanned < max_scan:
                        chunk = fh.read(chunk_size)
                        if not chunk:
                            break
                        scanned += len(chunk)
                        buf = tail + chunk
                        m = _LINUX_CUDART_SONAME_RE.search(buf)
                        if m:
                            return int(m.group(1))
                        tail = buf[-overlap:]
            except OSError:
                continue
    return 12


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
    env_val = os.environ.get("ZWAAN_NATIVE_ENGINE_LIB", "").strip()
    if env_val:
        return Path(env_val)
    lib_dir = _bundled_lib_dir()
    for name in _NATIVE_LIB_NAMES:
        cand = lib_dir / name
        if cand.is_file():
            return cand
    return None


def _cuda_plugin_lib_dirs(lib_dir: Path) -> List[Path]:
    """Return directories that contain the GGML CUDA plugin (bundled or `zwaan-inference-cuda`)."""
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


def _metal_plugin_lib_dirs(
    lib_dir: Path, *, plugin_names: Optional[Tuple[str, ...]] = None
) -> List[Path]:
    """Return directories containing the GGML Metal backend plugin on macOS."""
    names = _METAL_PLUGIN_NAMES if plugin_names is None else plugin_names
    if not names or os.environ.get("ZWAAN_DISABLE_METAL") == "1":
        return []
    dirs: List[Path] = []
    candidates: List[Path] = [lib_dir, lib_dir.parent.parent / "zwaan_metal" / "_lib"]
    for cand in candidates:
        if cand.is_dir() and cand not in dirs and any((cand / n).exists() for n in names):
            dirs.append(cand)
    return dirs


def _parse_cuda_version_tuple(dirname: str) -> Optional[Tuple[int, ...]]:
    """Parse directory names like 'v12.8' or 'v12.10.1' into numeric tuples."""
    raw = dirname.strip()
    if raw.startswith(("v", "V")):
        raw = raw[1:]
    parts = raw.split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def _has_dlls(directory: Path, dlls: Tuple[str, ...]) -> bool:
    return directory.is_dir() and all((directory / name).is_file() for name in dlls)


def _has_required_cuda12_dlls(directory: Path) -> bool:
    return _has_dlls(directory, _REQUIRED_CUDA12_DLLS)


def _detect_cuda13_runtime_dirs(
    cuda_root: Optional[Path] = None,
    cuda_path_env: Optional[str] = None,
    path_env: Optional[str] = None,
) -> List[Path]:
    """Detect Windows CUDA 13.x runtime directories (`bin\\x64` or `bin`) for diagnostics only."""
    found: List[Path] = []
    env_cuda = (os.environ.get("CUDA_PATH", "") if cuda_path_env is None else cuda_path_env).strip()
    if env_cuda:
        for rel in ("bin/x64", "bin"):
            cand = Path(env_cuda) / rel
            if _has_dlls(cand, _REQUIRED_CUDA13_DLLS) and cand not in found:
                found.append(cand)
    env_path = os.environ.get("PATH", "") if path_env is None else path_env
    for seg in env_path.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        cand = Path(seg)
        if _has_dlls(cand, _REQUIRED_CUDA13_DLLS) and cand not in found:
            found.append(cand)
    root = _DEFAULT_WIN_CUDA_ROOT if cuda_root is None else cuda_root
    if root.is_dir():
        cands: List[Tuple[Tuple[int, ...], Path]] = []
        for child in root.iterdir():
            if not child.is_dir():
                continue
            ver = _parse_cuda_version_tuple(child.name)
            if ver is None or ver[0] != 13:
                continue
            for rel in ("bin/x64", "bin"):
                cand = child / rel
                if _has_dlls(cand, _REQUIRED_CUDA13_DLLS):
                    cands.append((ver, cand))
                    break
        cands.sort(key=lambda item: item[0], reverse=True)
        for _, cand in cands:
            if cand not in found:
                found.append(cand)
    return found


def _diagnose_windows_cuda_runtime(
    cuda_root: Optional[Path] = None,
    cuda_path_env: Optional[str] = None,
    path_env: Optional[str] = None,
) -> Optional[str]:
    """Return explicit side-by-side CUDA 12/13 guidance when CUDA 12 DLLs are missing."""
    if _discover_cuda_runtime_dirs(cuda_root=cuda_root, cuda_path_env=cuda_path_env, path_env=path_env):
        return None
    cuda13_dirs = _detect_cuda13_runtime_dirs(cuda_root=cuda_root, cuda_path_env=cuda_path_env, path_env=path_env)
    if not cuda13_dirs:
        return None
    joined = ", ".join(str(d) for d in cuda13_dirs)
    return (
        f"CUDA 12.x DLLs not found, but CUDA 13.x (*_13.dll) was detected at: {joined}. "
        "Zwaan CUDA 12.8 builds are NOT binary-compatible with CUDA 13.x; install CUDA 12.8 "
        "side-by-side and point CUDA_PATH to the v12.8 directory."
    )


def _discover_cuda_runtime_dirs(
    cuda_root: Optional[Path] = None,
    cuda_path_env: Optional[str] = None,
    path_env: Optional[str] = None,
    cuda_major: int = 12,
    sys_cuda_root: Optional[Path] = None,
) -> List[Path]:
    """Locate compatible user-installed NVIDIA CUDA runtime dirs.

    On Windows, strictly validates all required CUDA 12.x DLLs so CUDA 13.x or incomplete
    directories are never added to AddDllDirectory/PATH. On Linux, prefers `nvidia.*` wheels,
    `CUDA_HOME`/`CUDA_PATH`, and versioned `cuda-{major}*` toolkit directories matching the
    plugin's `libcudart.so.<major>` SONAME.
    """
    search_dirs: List[Path] = []
    if _IS_WINDOWS:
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

        env_cuda = (os.environ.get("CUDA_PATH", "") if cuda_path_env is None else cuda_path_env).strip()
        if env_cuda:
            cand = Path(env_cuda) / "bin"
            if _has_required_cuda12_dlls(cand) and cand not in search_dirs:
                search_dirs.append(cand)

        env_path = os.environ.get("PATH", "") if path_env is None else path_env
        for seg in env_path.split(";"):
            seg = seg.strip()
            if not seg:
                continue
            cand = Path(seg)
            if _has_required_cuda12_dlls(cand) and cand not in search_dirs:
                search_dirs.append(cand)

        root = _DEFAULT_WIN_CUDA_ROOT if cuda_root is None else cuda_root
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
    if cuda_path_env is None:
        env_candidates = (os.environ.get("CUDA_HOME", ""), os.environ.get("CUDA_PATH", ""))
    else:
        env_candidates = (cuda_path_env,)
    for env_val in env_candidates:
        env_val = env_val.strip()
        if not env_val:
            continue
        cand = Path(env_val) / "lib64"
        if cand.is_dir() and cand not in search_dirs:
            search_dirs.append(cand)
    root = Path("/usr/local") if sys_cuda_root is None else sys_cuda_root
    if root.is_dir():
        versioned: List[Tuple[Tuple[int, ...], Path]] = []
        for child in root.iterdir():
            if not child.is_dir() or not child.name.startswith("cuda-"):
                continue
            ver = _parse_cuda_version_tuple(child.name[len("cuda-") :])
            if ver is None or ver[0] != cuda_major:
                continue
            cand = child / "lib64"
            if cand.is_dir():
                versioned.append((ver, cand))
        versioned.sort(key=lambda item: item[0], reverse=True)
        for _, cand in versioned:
            if cand not in search_dirs:
                search_dirs.append(cand)
    fallback_dirs = (
        (str(root / "cuda" / "lib64"),)
        if sys_cuda_root is not None
        else ("/usr/local/cuda/lib64", "/opt/cuda/lib64")
    )
    for sys_dir in fallback_dirs:
        p = Path(sys_dir)
        if p.is_dir() and p not in search_dirs:
            search_dirs.append(p)
    return search_dirs


def _cuda_soname_sort_key(path: Path, lib_base: str) -> Tuple[int, ...]:
    suffix = path.name[len(lib_base) + 1 :]
    ver = _parse_cuda_version_tuple(suffix)
    return ver if ver is not None else (0,)


_DEFAULT_CUDA_CACHE_MAXSIZE = "1073741824"  # 1 GiB prevents 256 MiB default evicting ~90 MiB SM75 JIT caches.


def _default_cuda_cache_path() -> Optional[Path]:
    explicit = os.environ.get("CUDA_CACHE_PATH", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    if _IS_WINDOWS:
        appdata = os.environ.get("APPDATA", "").strip()
        return (Path(appdata) / "NVIDIA" / "ComputeCache") if appdata else None
    home = os.environ.get("HOME", "").strip()
    return (Path(home) / ".nv" / "ComputeCache") if home else None


def cuda_jit_cache_status(cache_path: Optional[Path] = None) -> Dict[str, Any]:
    """Inspect persistent CUDA PTX JIT cache configuration without waking or initializing any GPU."""
    disabled = os.environ.get("CUDA_CACHE_DISABLE", "").strip() == "1"
    target = _default_cuda_cache_path() if cache_path is None else Path(cache_path)
    maxsize_raw = os.environ.get("CUDA_CACHE_MAXSIZE", "").strip()
    maxsize_bytes: Optional[int]
    if maxsize_raw.isdigit():
        maxsize_bytes = int(maxsize_raw)
    else:
        maxsize_bytes = None

    existing_files = 0
    existing_bytes = 0
    if target is not None and target.is_dir():
        for item in target.rglob("*"):
            if item.is_file():
                existing_files += 1
                try:
                    existing_bytes += item.stat().st_size
                except OSError:
                    continue

    return {
        "disabled": disabled,
        "cache_path": str(target) if target is not None else None,
        "cache_maxsize_bytes": maxsize_bytes,
        "existing_files": existing_files,
        "existing_bytes": existing_bytes,
        "default_applied": os.environ.get("CUDA_CACHE_MAXSIZE", "").strip() == _DEFAULT_CUDA_CACHE_MAXSIZE,
    }


def _apply_cuda_jit_cache_defaults(plugin_dirs: Sequence[Path]) -> bool:
    """Apply a safe 1 GiB default CUDA_CACHE_MAXSIZE when a CUDA plugin is present and unset."""
    if not plugin_dirs:
        return False
    if os.environ.get("CUDA_CACHE_DISABLE", "").strip() == "1":
        return False
    if os.environ.get("ZWAAN_NO_CUDA_CACHE_DEFAULTS", "").strip() == "1":
        return False
    if os.environ.get("CUDA_CACHE_MAXSIZE", "").strip():
        return False
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", _DEFAULT_CUDA_CACHE_MAXSIZE)
    return os.environ.get("CUDA_CACHE_MAXSIZE") == _DEFAULT_CUDA_CACHE_MAXSIZE


def _preload_optional_cuda_runtime(lib_dir: Path) -> None:
    """Best-effort preload of user-installed NVIDIA CUDA runtime libraries when ggml-cuda is present."""
    plugin_dirs = _cuda_plugin_lib_dirs(lib_dir)
    if not plugin_dirs:
        return
    _apply_cuda_jit_cache_defaults(plugin_dirs)
    if _IS_WINDOWS:
        search_dirs = _discover_cuda_runtime_dirs()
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
    cuda_major = _detect_linux_cuda_plugin_major(plugin_dirs)
    search_dirs = _discover_cuda_runtime_dirs(cuda_major=cuda_major)
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    for lib_base in ("libcudart.so", "libcublasLt.so", "libcublas.so"):
        loaded = False
        for d in search_dirs:
            exact = d / f"{lib_base}.{cuda_major}"
            candidates = [exact] if exact.is_file() else []
            candidates.extend(
                sorted(
                    d.glob(f"{lib_base}.{cuda_major}.*"),
                    key=lambda p: _cuda_soname_sort_key(p, lib_base),
                    reverse=True,
                )
            )
            for cand in candidates:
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
    """Bind all 47 frozen C ABI v1 symbols from `include/zwaan_engine.h`."""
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
    if hasattr(lib, "zwaan_clear_last_error"):
        lib.zwaan_clear_last_error.argtypes = []
        lib.zwaan_clear_last_error.restype = None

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
    if hasattr(lib, "zwaan_context_is_invalid"):
        lib.zwaan_context_is_invalid.argtypes = [vp]
        lib.zwaan_context_is_invalid.restype = cb
    lib.zwaan_context_reset.argtypes = [vp]
    lib.zwaan_context_reset.restype = i32
    if hasattr(lib, "zwaan_context_cancel"):
        lib.zwaan_context_cancel.argtypes = [vp]
        lib.zwaan_context_cancel.restype = None
    if hasattr(lib, "zwaan_context_reset_cancel"):
        lib.zwaan_context_reset_cancel.argtypes = [vp]
        lib.zwaan_context_reset_cancel.restype = None
    if hasattr(lib, "zwaan_context_set_abort_callback"):
        lib.zwaan_context_set_abort_callback.argtypes = [vp, _ABORT_CALLBACK_FN, vp]
        lib.zwaan_context_set_abort_callback.restype = i32

    lib.zwaan_eval_prefill.argtypes = [vp, i32, ctypes.POINTER(i32), sz, i32, cb]
    lib.zwaan_eval_prefill.restype = i32
    lib.zwaan_eval_decode.argtypes = [vp, i32, i32, i32, cb]
    lib.zwaan_eval_decode.restype = i32
    lib.zwaan_eval_batch.argtypes = [vp, ctypes.POINTER(_BatchView)]
    lib.zwaan_eval_batch.restype = i32
    if hasattr(lib, "zwaan_context_get_logits_view"):
        lib.zwaan_context_get_logits_view.argtypes = [vp, i32, ctypes.POINTER(_LogitsView)]
        lib.zwaan_context_get_logits_view.restype = i32
    if hasattr(lib, "zwaan_context_get_telemetry"):
        lib.zwaan_context_get_telemetry.argtypes = [vp, ctypes.POINTER(_Telemetry)]
        lib.zwaan_context_get_telemetry.restype = i32
    if hasattr(lib, "zwaan_context_get_exec_stats"):
        lib.zwaan_context_get_exec_stats.argtypes = [vp, ctypes.POINTER(_ExecStats)]
        lib.zwaan_context_get_exec_stats.restype = i32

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
        lib.zwaan_context_create_paged.argtypes = [
            vp,
            ctypes.POINTER(_ContextParams),
            ctypes.POINTER(_PagedKvParams),
            ctypes.POINTER(vp),
        ]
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
        vp,
        cp,
        ctypes.POINTER(_ChatMessage),
        sz,
        cb,
        ctypes.c_char_p,
        sz,
        ctypes.POINTER(sz),
    ]
    lib.zwaan_apply_chat_template.restype = i32
    return lib


def _bind_core_stream_filter_api(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind internal streaming UTF-8 + stop-sequence symbols from sibling `libzwaan_native_core`."""
    vp = ctypes.c_void_p
    sz = ctypes.c_size_t
    cp = ctypes.c_char_p
    u8 = ctypes.c_uint8
    i32 = ctypes.c_int32

    lib.zwaan_internal_stream_filter_create.argtypes = [
        ctypes.POINTER(cp),
        ctypes.POINTER(sz),
        sz,
    ]
    lib.zwaan_internal_stream_filter_create.restype = vp
    lib.zwaan_internal_stream_filter_destroy.argtypes = [vp]
    lib.zwaan_internal_stream_filter_destroy.restype = None
    lib.zwaan_internal_stream_filter_push.argtypes = [
        vp,
        cp,
        sz,
        ctypes.POINTER(vp),
        ctypes.POINTER(sz),
        ctypes.POINTER(u8),
    ]
    lib.zwaan_internal_stream_filter_push.restype = i32
    lib.zwaan_internal_stream_filter_finish.argtypes = [
        vp,
        ctypes.POINTER(vp),
        ctypes.POINTER(sz),
        ctypes.POINTER(u8),
    ]
    lib.zwaan_internal_stream_filter_finish.restype = i32
    return lib


def _load_sibling_core_lib(engine_lib_path: Union[str, Path]) -> Optional[ctypes.CDLL]:
    """Load sibling `libzwaan_native_core` next to `engine_lib_path` for Rust stream filtering."""
    p = Path(engine_lib_path)
    candidates: List[str] = []
    if p.parent != Path(".") or p.is_absolute():
        candidates.extend(str(p.parent / name) for name in _CORE_LIB_NAMES if (p.parent / name).is_file())
    if not candidates:
        candidates.extend(_CORE_LIB_NAMES)
    for cand in candidates:
        try:
            core = ctypes.CDLL(cand)
        except OSError:
            continue
        if not all(
            hasattr(core, sym)
            for sym in (
                "zwaan_internal_stream_filter_create",
                "zwaan_internal_stream_filter_destroy",
                "zwaan_internal_stream_filter_push",
                "zwaan_internal_stream_filter_finish",
            )
        ):
            continue
        return _bind_core_stream_filter_api(core)
    return None
