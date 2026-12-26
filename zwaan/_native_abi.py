"""Internal ctypes C99 ABI structures and data classes for `zwaan.native` (`zwaan_engine.h`)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Optional, Tuple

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
    n_experts: int = 0
    n_experts_used: int = 0
    has_recurrent_state: bool = False
    has_sparse_indexer: bool = False
    has_per_layer_embd: bool = False


class _LogitsView(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int32),
        ("_pad", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
    ]


class _Telemetry(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("eval_prefill_calls", ctypes.c_uint64),
        ("eval_decode_calls", ctypes.c_uint64),
        ("tokens_prefilled", ctypes.c_uint64),
        ("tokens_decoded", ctypes.c_uint64),
        ("last_eval_us", ctypes.c_uint64),
        ("last_logits_view_us", ctypes.c_uint64),
        ("last_cancel_us", ctypes.c_uint64),
        ("kv_mirror_cells", ctypes.c_uint64),
        ("kv_total_cells", ctypes.c_uint64),
        ("p3_calls", ctypes.c_uint64),
        ("p3_arena_bytes", ctypes.c_uint64),
        ("p3_buffers_active", ctypes.c_int32),
        ("p3_ready", ctypes.c_bool),
        ("context_invalid", ctypes.c_bool),
        ("_pad", ctypes.c_uint8 * 2),
        ("vram_free_bytes", ctypes.c_uint64),
        ("vram_total_bytes", ctypes.c_uint64),
    ]


class _ExecStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("graph_builds", ctypes.c_uint64),
        ("graph_allocs", ctypes.c_uint64),
        ("graph_reuses", ctypes.c_uint64),
        ("sync_calls", ctypes.c_uint64),
        ("last_graph_build_us", ctypes.c_uint64),
        ("last_graph_alloc_us", ctypes.c_uint64),
        ("last_compute_us", ctypes.c_uint64),
        ("last_logits_d2h_us", ctypes.c_uint64),
        ("compute_workspace_gpu", ctypes.c_uint64),
        ("compute_workspace_cpu", ctypes.c_uint64),
        ("kv_cache_bytes", ctypes.c_uint64),
        ("last_sched_splits", ctypes.c_int32),
        ("last_n_outputs", ctypes.c_uint32),
        ("using_flash_attn", ctypes.c_bool),
        ("using_gpu_argmax", ctypes.c_bool),
        ("using_pinned_host", ctypes.c_bool),
        ("paged_kv_active", ctypes.c_bool),
        ("_pad", ctypes.c_uint8 * 4),
    ]


_ABORT_CALLBACK_FN = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p)
