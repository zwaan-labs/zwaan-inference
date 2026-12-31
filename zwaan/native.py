"""Zero-dependency stdlib ctypes bindings to the Zwaan Native C99 ABI (`zwaan_engine.h`).

Loads `libzwaan_native_engine.so` (zero `libllama` dependency) from:
  1. Explicit `library_path` argument
  2. `ZWAAN_NATIVE_ENGINE_LIB`
  3. Bundled wheel payload `zwaan/_lib/libzwaan_native_engine.so`
  4. System dynamic linker search (`libzwaan_native_engine.so.1`)
"""

from __future__ import annotations

import codecs
import ctypes
import os
import platform
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

from ._native_abi import (
    ZWAAN_ENGINE_ABI_VERSION,
    _BACKEND_KIND_NAMES,
    _BatchView,
    _ChatMessage,
    _ContextParams,
    _DEVICE_KIND_NAMES,
    _DeviceInfo,
    _EngineCapabilities,
    _EngineParams,
    _ExecStats,
    _KV_DTYPE_MAP,
    _LogitsView,
    _ModelInfo,
    _ModelParams,
    _PagedKvParams,
    _PagedKvStats,
    _SamplingExParams,
    _SamplingParams,
    _Telemetry,
    DeviceInfo,
    EngineCapabilities,
    ModelInfo,
    NativeEngineError,
    PagedKvParams,
    SamplingParams,
)
from ._native_loader import (
    _CUDA_PLUGIN_NAMES,
    _IS_MACOS,
    _IS_WINDOWS,
    _METAL_PLUGIN_NAMES,
    _NATIVE_LIB_NAMES,
    _REQUIRED_CUDA12_DLLS,
    _REQUIRED_CUDA13_DLLS,
    _add_dll_search_dir,
    _bind_api,
    _bundled_lib_dir,
    _cuda_plugin_lib_dirs,
    _detect_cuda13_runtime_dirs,
    _diagnose_windows_cuda_runtime,
    _discover_cuda_runtime_dirs,
    _has_required_cuda12_dlls,
    _load_sibling_core_lib,
    _metal_plugin_lib_dirs as _loader_metal_plugin_lib_dirs,
    _parse_cuda_version_tuple,
    _preload_optional_cuda_runtime,
    native_library_path,
)


def _metal_plugin_lib_dirs(lib_dir: Path) -> List[Path]:
    return _loader_metal_plugin_lib_dirs(lib_dir, plugin_names=_METAL_PLUGIN_NAMES)

__all__ = [
    "ZWAAN_ENGINE_ABI_VERSION",
    "DeviceInfo",
    "EngineCapabilities",
    "ModelInfo",
    "NativeContext",
    "NativeEngine",
    "NativeEngineError",
    "NativeModel",
    "PagedKvParams",
    "SamplingParams",
    "native_library_path",
    "_BatchView",
    "_SamplingExParams",
    "_discover_cuda_runtime_dirs",
    "_diagnose_windows_cuda_runtime",
]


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
            cuda_hint = ""
            if _IS_WINDOWS:
                diag = _diagnose_windows_cuda_runtime()
                if diag:
                    cuda_hint = f" {diag}"
            raise NativeEngineError(
                f"Unable to load {expected} on {sys_desc} ({last_err}).{cuda_hint} "
                "Prebuilt native wheels target Linux x86_64; portable releases are provided for "
                "Windows x86_64 (ZIP) and macOS (tar.gz). Build from source or set ZWAAN_NATIVE_ENGINE_LIB. See "
                "https://github.com/zwaan-labs/zwaan-inference/blob/main/docs/installation/building-from-source.md"
            ) from last_err

        self._lib = _bind_api(lib)
        self._core_lib = _load_sibling_core_lib(self.library_path)
        abi = int(self._lib.zwaan_engine_abi_version())
        if abi != ZWAAN_ENGINE_ABI_VERSION:
            raise NativeEngineError(
                f"ABI version mismatch: library reports {abi}, expected {ZWAAN_ENGINE_ABI_VERSION}"
            )

        params = self._lib.zwaan_engine_default_params()
        params.quiet_logs = quiet_logs
        params.enable_timing = enable_timing
        _check(
            self._lib,
            self._lib.zwaan_engine_create(ctypes.byref(params), ctypes.byref(self._handle)),
            "zwaan_engine_create",
        )

    def clear_last_error(self) -> None:
        if hasattr(self._lib, "zwaan_clear_last_error"):
            self._lib.zwaan_clear_last_error()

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
        caps = _EngineCapabilities(
            struct_size=ctypes.sizeof(_EngineCapabilities),
            abi_version=ZWAAN_ENGINE_ABI_VERSION,
        )
        _check(
            self._lib,
            self._lib.zwaan_engine_get_capabilities(self._handle, ctypes.byref(caps)),
            "zwaan_engine_get_capabilities",
        )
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
        _check(
            self._lib,
            self._lib.zwaan_engine_discover_devices(
                self._handle, arr, max_devs, ctypes.byref(count)
            ),
            "zwaan_engine_discover_devices",
        )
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
        n_cpu_moe: int = -1,
        pci_bus_id: Optional[str] = None,
    ) -> "NativeModel":
        """Load a GGUF model via the native C ABI v1 loader (`zwaan_model_load`).

        Parameters
        ----------
        n_gpu_layers:
            `"auto"` offloads layers (`99`) when a non-CPU device is enumerated, else `0`.
        n_cpu_moe:
            Model-wide routed-MoE expert placement toggle (zero C ABI change; ABI v1 already
            carries `zwaan_model_params_t.n_cpu_moe`). Per the current native loader
            (`engine/src/zwaan_native_abi_lifecycle.cpp`):
            - `<= 0` (`-1` default or `0`): offload routed experts to GPU when a GPU is active.
            - `> 0` (any positive integer, e.g. `1`): keep **all** routed MoE experts model-wide
              on CPU mmap (not a per-layer count).
            - `< -1`: rejected (`ValueError` here; `ZWAAN_STATUS_INVALID_ARGUMENT` in C ABI).
        pci_bus_id:
            Optional canonical PCI bus ID to pin a physical GPU device.
        """
        n_cpu_moe_val = int(n_cpu_moe)
        if n_cpu_moe_val < -1:
            raise ValueError(
                "n_cpu_moe must be >= -1 (-1/0 enables GPU offload of routed experts; "
                ">0 keeps all routed MoE experts on CPU)"
            )
        params = self._lib.zwaan_model_default_params()
        if n_gpu_layers == "auto":
            has_gpu = any(d.device_kind != "cpu" for d in self.devices())
            params.n_gpu_layers = 99 if has_gpu else 0
        else:
            params.n_gpu_layers = int(n_gpu_layers)
        params.n_cpu_moe = n_cpu_moe_val
        pci_b = pci_bus_id.encode("utf-8") if pci_bus_id else None
        params.pci_bus_id = pci_b
        handle = ctypes.c_void_p()
        path_b = os.fsencode(str(model_path))
        _check(
            self._lib,
            self._lib.zwaan_model_load(
                self._handle, path_b, ctypes.byref(params), ctypes.byref(handle)
            ),
            "zwaan_model_load",
        )
        return NativeModel(self, handle)


class NativeModel:
    """Loaded GGUF model handle owned by a `NativeEngine`."""

    def __init__(self, engine: NativeEngine, handle: ctypes.c_void_p) -> None:
        self._engine = engine
        self._lib = engine._lib
        self._core_lib = getattr(engine, "_core_lib", None)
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
        mi = _ModelInfo(
            struct_size=ctypes.sizeof(_ModelInfo), abi_version=ZWAAN_ENGINE_ABI_VERSION
        )
        _check(
            self._lib,
            self._lib.zwaan_model_get_info(self._handle, ctypes.byref(mi)),
            "zwaan_model_get_info",
        )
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
            n_experts=int(mi.n_experts),
            n_experts_used=int(mi.n_experts_used),
            has_recurrent_state=bool(mi.has_recurrent_state),
            has_sparse_indexer=bool(mi.has_sparse_indexer),
            has_per_layer_embd=bool(mi.has_per_layer_embd),
        )

    def tokenize(
        self, text: str, *, add_special: bool = True, parse_special: bool = False
    ) -> List[int]:
        raw = text.encode("utf-8")
        need = ctypes.c_size_t(0)
        st = self._lib.zwaan_tokenize(
            self._handle, raw, len(raw), add_special, parse_special, None, 0, ctypes.byref(need)
        )
        if st not in (0, 9):
            _check(self._lib, st, "zwaan_tokenize")
        n = int(need.value)
        if n == 0:
            return []
        buf = (ctypes.c_int32 * n)()
        _check(
            self._lib,
            self._lib.zwaan_tokenize(
                self._handle, raw, len(raw), add_special, parse_special, buf, n, ctypes.byref(need)
            ),
            "zwaan_tokenize",
        )
        return [int(buf[i]) for i in range(int(need.value))]

    def token_to_bytes(self, token: int, *, special: bool = False) -> bytes:
        need = ctypes.c_size_t(0)
        buf = ctypes.create_string_buffer(256)
        st = self._lib.zwaan_token_to_piece(
            self._handle, int(token), special, buf, len(buf), ctypes.byref(need)
        )
        if st == 9:
            buf = ctypes.create_string_buffer(int(need.value) + 1)
            st = self._lib.zwaan_token_to_piece(
                self._handle, int(token), special, buf, len(buf), ctypes.byref(need)
            )
        _check(self._lib, st, "zwaan_token_to_piece")
        return buf.raw[: int(need.value)]

    def detokenize(
        self, tokens: Sequence[int], *, remove_special: bool = False, unparse_special: bool = False
    ) -> str:
        if not tokens:
            return ""
        arr = (ctypes.c_int32 * len(tokens))(*tokens)
        need = ctypes.c_size_t(0)
        st = self._lib.zwaan_detokenize(
            self._handle, arr, len(tokens), remove_special, unparse_special, None, 0, ctypes.byref(need)
        )
        if st not in (0, 9):
            _check(self._lib, st, "zwaan_detokenize")
        buf = ctypes.create_string_buffer(int(need.value) + 1)
        _check(
            self._lib,
            self._lib.zwaan_detokenize(
                self._handle, arr, len(tokens), remove_special, unparse_special, buf, len(buf), ctypes.byref(need)
            ),
            "zwaan_detokenize",
        )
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
        st = self._lib.zwaan_apply_chat_template(
            self._handle, tmpl_b, c_msgs, len(messages), add_assistant, None, 0, ctypes.byref(need)
        )
        if st not in (0, 9):
            _check(self._lib, st, "zwaan_apply_chat_template")
        buf = ctypes.create_string_buffer(int(need.value) + 1)
        _check(
            self._lib,
            self._lib.zwaan_apply_chat_template(
                self._handle, tmpl_b, c_msgs, len(messages), add_assistant, buf, len(buf), ctypes.byref(need)
            ),
            "zwaan_apply_chat_template",
        )
        return buf.raw[: int(need.value)].decode("utf-8", "replace")

    def create_context(
        self,
        *,
        n_ctx: int = 2048,
        n_ubatch: int = 512,
        n_seq_max: int = 1,
        n_threads: Optional[int] = None,
        n_threads_batch: Optional[int] = None,
        kv_type: str = "f16",
        kv_offload: bool = True,
        flash_attn: bool = True,
        paged_kv: Optional[PagedKvParams] = None,
    ) -> "NativeContext":
        kv_code = _KV_DTYPE_MAP.get(kv_type.lower())
        if kv_code is None:
            raise ValueError(f"Unsupported kv_type {kv_type!r}; choose one of {sorted(_KV_DTYPE_MAP)}")
        params = self._lib.zwaan_context_default_params()
        params.n_ctx = int(n_ctx)
        params.n_batch = int(n_ctx)
        params.n_ubatch = int(min(n_ubatch, n_ctx))
        params.n_seq_max = int(n_seq_max)
        # Explicit 0 passes through to native CpuThreadPolicy auto-tuning (zwaan_qwen2_create.cpp);
        # None preserves the conservative <=4 SDK default for backwards compatibility.
        threads = int(n_threads) if n_threads is not None else max(1, min(4, os.cpu_count() or 1))
        if threads < 0:
            raise ValueError(f"n_threads must be >= 0 (0 = native auto), got {threads}")
        batch_threads = int(n_threads_batch) if n_threads_batch is not None else threads
        if batch_threads < 0:
            raise ValueError(f"n_threads_batch must be >= 0 (0 = native auto), got {batch_threads}")
        params.n_threads = threads
        params.n_threads_batch = batch_threads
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
            pk.model_revision = paged_kv.model_revision.encode("utf-8") if paged_kv.model_revision else None
            pk.adapter_id = paged_kv.adapter_id.encode("utf-8") if paged_kv.adapter_id else None
            _check(
                self._lib,
                self._lib.zwaan_context_create_paged(
                    self._handle, ctypes.byref(params), ctypes.byref(pk), ctypes.byref(handle)
                ),
                "zwaan_context_create_paged",
            )
        else:
            _check(
                self._lib,
                self._lib.zwaan_context_create(
                    self._handle, ctypes.byref(params), ctypes.byref(handle)
                ),
                "zwaan_context_create",
            )
        return NativeContext(self, handle)

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        n_ctx: int = 2048,
        n_threads: Optional[int] = None,
        n_threads_batch: Optional[int] = None,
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
            n_threads_batch=n_threads_batch,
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
        n_threads_batch: Optional[int] = None,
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
                n_threads_batch=n_threads_batch,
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
        self._core_lib = getattr(model, "_core_lib", None)
        self._handle = handle
        self._recent_buf: Optional[ctypes.Array[ctypes.c_int32]] = None
        self._recent_cap: int = 0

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

    def is_invalid(self) -> bool:
        if not hasattr(self._lib, "zwaan_context_is_invalid"):
            raise NativeEngineError("Loaded engine library does not export zwaan_context_is_invalid")
        return bool(self._lib.zwaan_context_is_invalid(self._handle))

    def cancel(self) -> None:
        if hasattr(self._lib, "zwaan_context_cancel"):
            self._lib.zwaan_context_cancel(self._handle)

    def reset_cancel(self) -> None:
        if hasattr(self._lib, "zwaan_context_reset_cancel"):
            self._lib.zwaan_context_reset_cancel(self._handle)

    def reset(self) -> None:
        _check(self._lib, self._lib.zwaan_context_reset(self._handle), "zwaan_context_reset")

    def telemetry(self) -> Dict[str, Union[int, bool]]:
        if not hasattr(self._lib, "zwaan_context_get_telemetry"):
            raise NativeEngineError("Loaded engine library does not export zwaan_context_get_telemetry")
        st = _Telemetry(struct_size=ctypes.sizeof(_Telemetry), abi_version=ZWAAN_ENGINE_ABI_VERSION)
        _check(self._lib, self._lib.zwaan_context_get_telemetry(self._handle, ctypes.byref(st)), "zwaan_context_get_telemetry")
        return {
            k: getattr(st, k)
            for k, _ in _Telemetry._fields_
            if not k.startswith("_") and k not in ("struct_size", "abi_version")
        }

    def exec_stats(self) -> Dict[str, Union[int, bool]]:
        if not hasattr(self._lib, "zwaan_context_get_exec_stats"):
            raise NativeEngineError("Loaded engine library does not export zwaan_context_get_exec_stats")
        st = _ExecStats(struct_size=ctypes.sizeof(_ExecStats), abi_version=ZWAAN_ENGINE_ABI_VERSION)
        _check(self._lib, self._lib.zwaan_context_get_exec_stats(self._handle, ctypes.byref(st)), "zwaan_context_get_exec_stats")
        return {
            k: getattr(st, k)
            for k, _ in _ExecStats._fields_
            if not k.startswith("_") and k not in ("struct_size", "abi_version")
        }

    def logits_view(self, output_index: int = -1) -> Tuple[List[float], int]:
        if not hasattr(self._lib, "zwaan_context_get_logits_view"):
            raise NativeEngineError("Loaded engine library does not export zwaan_context_get_logits_view")
        view = _LogitsView(struct_size=ctypes.sizeof(_LogitsView), abi_version=ZWAAN_ENGINE_ABI_VERSION)
        _check(
            self._lib,
            self._lib.zwaan_context_get_logits_view(self._handle, int(output_index), ctypes.byref(view)),
            "zwaan_context_get_logits_view",
        )
        n = int(view.vocab_size)
        return ([float(view.data[i]) for i in range(n)], int(view.generation))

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

    @staticmethod
    def _penalties_active(cfg: SamplingParams) -> bool:
        return int(cfg.repeat_last_n) != 0 and (
            cfg.repeat_penalty != 1.0 or cfg.frequency_penalty != 0.0 or cfg.presence_penalty != 0.0
        )

    def _prepare_recent(self, cfg: SamplingParams, recent_tokens: Sequence[int]) -> Tuple[object, int]:
        if not self._penalties_active(cfg) or not recent_tokens:
            return (None, 0)
        total = len(recent_tokens)
        last_n = int(cfg.repeat_last_n)
        win_len = total if last_n < 0 else min(total, last_n)
        if win_len <= 0:
            return (None, 0)
        if self._recent_buf is None or self._recent_cap < win_len:
            new_cap = max(64, self._recent_cap * 2, win_len)
            self._recent_buf = (ctypes.c_int32 * new_cap)()
            self._recent_cap = new_cap
        start = total - win_len
        if isinstance(recent_tokens, (list, tuple)):
            self._recent_buf[:win_len] = recent_tokens[start:]
        else:
            for i in range(win_len):
                self._recent_buf[i] = int(recent_tokens[start + i])
        return (self._recent_buf, win_len)

    def _sample_next_raw(
        self,
        cfg: SamplingParams,
        *,
        output_index: int,
        recent_ptr: object,
        n_recent: int,
    ) -> int:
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
                    self._handle, int(output_index), ctypes.byref(ex), recent_ptr, n_recent, ctypes.byref(out)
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
                self._handle, int(output_index), ctypes.byref(sp), recent_ptr, n_recent, ctypes.byref(out)
            ),
            "zwaan_sample_next",
        )
        return int(out.value)

    def sample_next(
        self,
        sampling: Optional[SamplingParams] = None,
        *,
        output_index: int = -1,
        recent_tokens: Sequence[int] = (),
    ) -> int:
        cfg = sampling or SamplingParams()
        recent_ptr, n_recent = self._prepare_recent(cfg, recent_tokens)
        return self._sample_next_raw(cfg, output_index=output_index, recent_ptr=recent_ptr, n_recent=n_recent)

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
        core_lib = getattr(self, "_core_lib", None)
        if core_lib is None:
            raise NativeEngineError(
                "Sibling libzwaan_native_core with canonical Rust stream filter is unavailable"
            )
        self.prefill(prompt_tokens, pos_start=0, compute_last_logits=True)
        use_recent = self._penalties_active(cfg)
        hist_buf: Optional[ctypes.Array[ctypes.c_int32]] = None
        hist_cap = 0
        hist_len = 0
        last_n = int(cfg.repeat_last_n)
        elem_size = ctypes.sizeof(ctypes.c_int32)
        i32_ptr_t = ctypes.POINTER(ctypes.c_int32)
        if use_recent:
            hist_len = len(prompt_tokens)
            hist_cap = max(64, hist_len + max_tokens)
            hist_buf = (ctypes.c_int32 * hist_cap)()
            if hist_len > 0:
                if isinstance(prompt_tokens, (list, tuple)):
                    hist_buf[:hist_len] = prompt_tokens
                else:
                    for i, t in enumerate(prompt_tokens):
                        hist_buf[i] = int(t)
        pos = len(prompt_tokens)
        stopped_by_seq = False
        custom_sampler = type(self).sample_next is not NativeContext.sample_next
        history: List[int] = list(prompt_tokens) if (custom_sampler and use_recent) else []
        flt: Optional[_NativeStreamFilter] = _NativeStreamFilter(core_lib, stops) if stops else None
        utf8_dec = codecs.getincrementaldecoder("utf-8")("replace") if flt is None else None
        try:
            for step in range(max_tokens):
                if custom_sampler:
                    tok = self.sample_next(cfg, recent_tokens=history)
                elif use_recent and hist_buf is not None and hist_len > 0:
                    win_len = hist_len if last_n < 0 else min(hist_len, last_n)
                    start = hist_len - win_len
                    recent_ptr: object = (
                        hist_buf
                        if start == 0
                        else ctypes.cast(ctypes.addressof(hist_buf) + start * elem_size, i32_ptr_t)
                    )
                    tok = self._sample_next_raw(cfg, output_index=-1, recent_ptr=recent_ptr, n_recent=win_len)
                else:
                    tok = self._sample_next_raw(cfg, output_index=-1, recent_ptr=None, n_recent=0)
                if self._model.is_eog(tok) or tok in stop_tok_set:
                    break
                if custom_sampler and use_recent:
                    history.append(tok)
                elif use_recent and hist_buf is not None:
                    if hist_len >= hist_cap:
                        new_cap = max(64, hist_cap * 2)
                        grown = (ctypes.c_int32 * new_cap)()
                        ctypes.memmove(grown, hist_buf, hist_len * elem_size)
                        hist_buf = grown
                        hist_cap = new_cap
                    hist_buf[hist_len] = tok
                    hist_len += 1
                piece = self._model.token_to_bytes(tok)
                if flt is not None:
                    text, stopped_by_seq = flt.push(piece)
                else:
                    assert utf8_dec is not None
                    text = utf8_dec.decode(piece, final=False)
                if text:
                    yield text
                if stopped_by_seq:
                    break
                if step + 1 < max_tokens:
                    self.decode(tok, pos=pos, compute_logits=True)
                    pos += 1
            if not stopped_by_seq:
                if flt is not None:
                    tail, _ = flt.finish()
                else:
                    assert utf8_dec is not None
                    tail = utf8_dec.decode(b"", final=True)
                if tail:
                    yield tail
        finally:
            if flt is not None:
                flt.close()


class _NativeStreamFilter:
    """RAII wrapper over the canonical Rust stream filter in `libzwaan_native_core`."""

    def __init__(self, core_lib: object, stops: Sequence[str]) -> None:
        self._core = core_lib
        self._push_fn = core_lib.zwaan_internal_stream_filter_push  # type: ignore[attr-defined]
        self._finish_fn = core_lib.zwaan_internal_stream_filter_finish  # type: ignore[attr-defined]
        self._out_ptr = ctypes.c_void_p()
        self._out_len = ctypes.c_size_t(0)
        self._stopped = ctypes.c_uint8(0)
        stop_bytes = [s.encode("utf-8") for s in stops if s]
        c_stops = (ctypes.c_char_p * len(stop_bytes))(*stop_bytes) if stop_bytes else None
        c_lens = (ctypes.c_size_t * len(stop_bytes))(*(len(b) for b in stop_bytes)) if stop_bytes else None
        self._handle = self._core.zwaan_internal_stream_filter_create(  # type: ignore[attr-defined]
            c_stops, c_lens, len(stop_bytes)
        )
        if not self._handle:
            raise NativeEngineError("zwaan_internal_stream_filter_create returned NULL")

    def push(self, data: bytes) -> Tuple[str, bool]:
        self._out_ptr.value = None
        self._out_len.value = 0
        self._stopped.value = 0
        rc = int(
            self._push_fn(
                self._handle,
                data if data else None,
                len(data),
                ctypes.byref(self._out_ptr),
                ctypes.byref(self._out_len),
                ctypes.byref(self._stopped),
            )
        )
        if rc != 0:
            raise NativeEngineError(f"zwaan_internal_stream_filter_push failed ({rc})")
        text = (
            ctypes.string_at(self._out_ptr.value, int(self._out_len.value)).decode("utf-8")
            if self._out_ptr.value and self._out_len.value
            else ""
        )
        return text, bool(self._stopped.value)

    def finish(self) -> Tuple[str, bool]:
        self._out_ptr.value = None
        self._out_len.value = 0
        self._stopped.value = 0
        rc = int(
            self._finish_fn(
                self._handle,
                ctypes.byref(self._out_ptr),
                ctypes.byref(self._out_len),
                ctypes.byref(self._stopped),
            )
        )
        if rc != 0:
            raise NativeEngineError(f"zwaan_internal_stream_filter_finish failed ({rc})")
        text = (
            ctypes.string_at(self._out_ptr.value, int(self._out_len.value)).decode("utf-8")
            if self._out_ptr.value and self._out_len.value
            else ""
        )
        return text, bool(self._stopped.value)

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._handle = None
            self._core.zwaan_internal_stream_filter_destroy(handle)  # type: ignore[attr-defined]
