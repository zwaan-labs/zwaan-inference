"""Optional pure-stdlib ctypes wrapper binding 48 Python-exposed symbols from the 57-symbol `libzwaan_native_ext` C99 ABI."""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
from typing import Optional, Tuple, Union

ZWAAN_EXT_ABI_VERSION = 1

_c_u32, _c_i32, _c_u64, _c_f32 = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_float
_c_sz, _c_bool, _c_u8, _c_vp, _c_cp = ctypes.c_size_t, ctypes.c_bool, ctypes.c_uint8, ctypes.c_void_p, ctypes.c_char_p
_c_i32p, _c_f32p, _c_vpp = ctypes.POINTER(_c_i32), ctypes.POINTER(_c_f32), ctypes.POINTER(_c_vp)

_IS_WINDOWS = os.name == "nt" or platform.system().lower().startswith("win")
_IS_MACOS = platform.system().lower() == "darwin"
_EXT_LIB_NAMES: Tuple[str, ...] = (
    ("zwaan_native_ext.dll",) if _IS_WINDOWS
    else (("libzwaan_native_ext.dylib", "libzwaan_native_ext.1.dylib") if _IS_MACOS
          else ("libzwaan_native_ext.so", "libzwaan_native_ext.so.1"))
)


def _struct(name: str, fields: list[tuple[str, object]]) -> type[ctypes.Structure]:
    return type(name, (ctypes.Structure,), {"_fields_": fields})


_HDR = [("struct_size", _c_u32), ("abi_version", _c_u32)]

EncodeParams = _struct("EncodeParams", _HDR + [
    ("n_gpu_layers", _c_i32), ("n_threads", _c_i32), ("n_ctx_max", _c_i32),
    ("max_memory_bytes", _c_sz), ("reserved", _c_i32),
])
EncodeInfo = _struct("EncodeInfo", _HDR + [
    ("arch", _c_i32), ("default_pooling", _c_i32), ("n_layers", _c_i32), ("n_embd", _c_i32),
    ("n_embd_out", _c_i32), ("n_vocab", _c_i32), ("n_ctx_train", _c_i32),
    ("has_token_types", _c_i32), ("has_rank_head", _c_i32), ("has_task_lora", _c_i32),
    ("weight_bytes", _c_u64),
])
EncodeInput = _struct("EncodeInput", _HDR + [
    ("tokens", _c_i32p), ("n_tokens", _c_sz), ("token_type_ids", _c_i32p),
    ("attn_mask", ctypes.POINTER(_c_u8)), ("pooling_override", _c_i32),
    ("l2_normalize", _c_i32), ("reserved", _c_i32),
])
EncodeView = _struct("EncodeView", _HDR + [
    ("data", _c_f32p), ("n_rows", _c_i32), ("n_cols", _c_i32), ("pooling", _c_i32), ("normalized", _c_i32),
])
EncDecParams = _struct("EncDecParams", _HDR + [
    ("n_gpu_layers", _c_i32), ("n_threads", _c_i32), ("n_ctx", _c_i32),
    ("n_seq_max", _c_i32), ("max_memory_bytes", _c_sz),
])
EncDecInfo = _struct("EncDecInfo", _HDR + [
    ("n_enc_layers", _c_i32), ("n_dec_layers", _c_i32), ("n_embd", _c_i32), ("n_vocab", _c_i32),
    ("n_seq_max", _c_i32), ("n_ctx", _c_i32), ("dec_start_token_id", _c_i32), ("n_rel_buckets", _c_i32),
    ("weight_bytes", _c_u64), ("cross_kv_bytes", _c_u64), ("self_kv_bytes", _c_u64),
])
EncDecLogitsView = _struct("EncDecLogitsView", _HDR + [
    ("data", _c_f32p), ("n_rows", _c_i32), ("vocab_size", _c_i32), ("dec_pos_end", _c_i32), ("reserved", _c_i32),
])
DiffusionParams = _struct("DiffusionParams", _HDR + [
    ("n_gpu_layers", _c_i32), ("n_threads", _c_i32), ("max_memory_bytes", _c_sz), ("reserved", _c_i32),
])
DiffusionInfo = _struct("DiffusionInfo", _HDR + [
    ("arch", _c_i32), ("shift_logits", _c_i32), ("n_layers", _c_i32), ("n_embd", _c_i32),
    ("n_vocab", _c_i32), ("n_ctx_train", _c_i32), ("kv_cache_bytes", _c_i32), ("weight_bytes", _c_u64),
])
DiffusionStepParams = _struct("DiffusionStepParams", _HDR + [
    ("canvas_tokens", _c_i32p), ("out_confidence", _c_f32p), ("n_tokens", _c_sz),
    ("mask_token_id", _c_i32), ("unmask_count", _c_i32), ("temperature", _c_f32), ("seed", _c_u64),
])
DiffusionStepResult = _struct("DiffusionStepResult", _HDR + [
    ("unmasked_now", _c_i32), ("remaining_masks", _c_i32),
])
MmParams = _struct("MmParams", _HDR + [
    ("n_gpu_layers", _c_i32), ("n_threads", _c_i32), ("max_media_vram_bytes", _c_sz),
    ("max_tiles", _c_u32), ("enable_audio", _c_bool), ("_pad", _c_u8 * 3),
])
MmInfo = _struct("MmInfo", _HDR + [
    ("arch", _c_u32), ("projector", _c_u32), ("fusion", _c_u32),
    ("n_embd_vision", _c_i32), ("n_embd_out", _c_i32), ("n_embd_audio", _c_i32),
    ("patch_size", _c_i32), ("temporal_patch_size", _c_i32), ("spatial_merge", _c_i32),
    ("n_layers_vision", _c_i32), ("n_layers_audio", _c_i32), ("n_deepstack_layers", _c_i32),
    ("n_cross_kv_layers", _c_i32), ("vq_codebook_size", _c_i32),
    ("has_audio", _c_bool), ("supports_tiling", _c_bool), ("_pad", _c_u8 * 6),
    ("weight_bytes", _c_u64), ("arch_name", ctypes.c_char * 32),
])
MediaDesc = _struct("MediaDesc", _HDR + [
    ("kind", _c_u32), ("n_channels", _c_u32), ("width", _c_u32), ("height", _c_u32),
    ("depth", _c_u32), ("sample_rate", _c_u32), ("data", _c_vp), ("data_bytes", _c_sz),
])
MediaEmbdView = _struct("MediaEmbdView", _HDR + [
    ("data", _c_f32p), ("n_tokens", _c_i32), ("n_embd", _c_i32), ("n_deepstack_layers", _c_i32),
    ("grid_t", _c_i32), ("grid_h", _c_i32), ("grid_w", _c_i32),
    ("mrope_pos_thw", _c_i32p), ("vq_token_ids", _c_i32p), ("n_vq_tokens", _c_i32),
    ("has_cross_kv", _c_bool), ("is_vq_discrete", _c_bool), ("is_audio", _c_bool), ("_pad", _c_u8),
    ("cross_kv_bytes", _c_u64), ("generation", _c_u64),
])
MixedBatch = _struct("MixedBatch", _HDR + [
    ("tokens", _c_i32p), ("positions", _c_i32p), ("seq_ids", _c_i32p),
    ("media_spans", _c_vpp), ("media_offsets", ctypes.POINTER(_c_sz)),
    ("n_tokens", _c_sz), ("n_media", _c_sz), ("flags", _c_u32),
    ("seq_id", _c_i32), ("pos_start", _c_i32), ("_pad", _c_u32),
    ("mm_ctx", _c_vp), ("out_logits", _c_f32p), ("out_logits_len", _c_sz),
])
SpecParams = _struct("SpecParams", _HDR + [
    ("n_ctx", _c_i32), ("n_seq_max", _c_i32), ("n_threads", _c_i32),
    ("_pad", _c_u32), ("max_draft_vram_bytes", _c_sz),
])
SpecInfo = _struct("SpecInfo", _HDR + [
    ("arch", _c_u32), ("n_embd", _c_i32), ("n_embd_target", _c_i32), ("n_vocab", _c_i32),
    ("n_draft_vocab", _c_i32), ("n_layers", _c_i32), ("n_extract_layers", _c_i32),
    ("extract_layers", _c_i32 * 3), ("norm_before_residual", _c_bool), ("norm_before_fc", _c_bool),
    ("has_own_tok_embd", _c_bool), ("has_own_output", _c_bool), ("has_d2t", _c_bool),
    ("_pad", _c_u8 * 3), ("weight_bytes", _c_u64), ("kv_bytes", _c_u64),
    ("arch_name", ctypes.c_char * 32),
])
SpecDraftRequest = _struct("SpecDraftRequest", _HDR + [
    ("seq_id", _c_i32), ("_pad", _c_u32), ("tokens", _c_i32p), ("positions", _c_i32p),
    ("n_tokens", _c_sz), ("g_embd", _c_f32p), ("g_embd_len", _c_sz),
    ("out_logits", _c_f32p), ("out_logits_len", _c_sz), ("out_h_next", _c_f32p), ("out_h_next_len", _c_sz),
])

_SIGNATURES = {
    "zwaan_encode_abi_version": ([], _c_u32),
    "zwaan_encode_default_params": ([], EncodeParams),
    "zwaan_encode_last_error_message": ([], _c_cp),
    "zwaan_encode_load": ([_c_cp, ctypes.POINTER(EncodeParams), _c_vpp], _c_i32),
    "zwaan_encode_free": ([_c_vp], None),
    "zwaan_encode_get_info": ([_c_vp, ctypes.POINTER(EncodeInfo)], _c_i32),
    "zwaan_encode_set_task_lora": ([_c_vp, _c_cp, _c_f32], _c_i32),
    "zwaan_encode_run": ([_c_vp, ctypes.POINTER(EncodeInput), ctypes.POINTER(EncodeView)], _c_i32),
    "zwaan_encdec_abi_version": ([], _c_u32),
    "zwaan_encdec_default_params": ([], EncDecParams),
    "zwaan_encdec_last_error_message": ([], _c_cp),
    "zwaan_encdec_load": ([_c_cp, ctypes.POINTER(EncDecParams), _c_vpp], _c_i32),
    "zwaan_encdec_free": ([_c_vp], None),
    "zwaan_encdec_get_info": ([_c_vp, ctypes.POINTER(EncDecInfo)], _c_i32),
    "zwaan_encdec_encode": ([_c_vp, _c_i32, _c_i32p, _c_sz], _c_i32),
    "zwaan_encdec_decode": ([_c_vp, _c_i32, _c_i32p, _c_sz, _c_i32, _c_i32, ctypes.POINTER(EncDecLogitsView)], _c_i32),
    "zwaan_encdec_rollback_decoder": ([_c_vp, _c_i32, _c_i32], _c_i32),
    "zwaan_encdec_clear_encoder_state": ([_c_vp, _c_i32], _c_i32),
    "zwaan_diffusion_abi_version": ([], _c_u32),
    "zwaan_diffusion_default_params": ([], DiffusionParams),
    "zwaan_diffusion_last_error_message": ([], _c_cp),
    "zwaan_diffusion_load": ([_c_cp, ctypes.POINTER(DiffusionParams), _c_vpp], _c_i32),
    "zwaan_diffusion_free": ([_c_vp], None),
    "zwaan_diffusion_get_info": ([_c_vp, ctypes.POINTER(DiffusionInfo)], _c_i32),
    "zwaan_diffusion_logits": ([_c_vp, _c_i32p, _c_sz, _c_f32p, _c_sz], _c_i32),
    "zwaan_diffusion_step": ([_c_vp, ctypes.POINTER(DiffusionStepParams), ctypes.POINTER(DiffusionStepResult)], _c_i32),
    "zwaan_mm_abi_version": ([], _c_u32),
    "zwaan_mm_default_params": ([], MmParams),
    "zwaan_mm_last_error_message": ([], _c_cp),
    "zwaan_mm_load": ([_c_vp, _c_cp, ctypes.POINTER(MmParams), _c_vpp], _c_i32),
    "zwaan_mm_free": ([_c_vp], None),
    "zwaan_mm_get_info": ([_c_vp, ctypes.POINTER(MmInfo)], _c_i32),
    "zwaan_mm_encode_media": ([_c_vp, ctypes.POINTER(MediaDesc), _c_vpp], _c_i32),
    "zwaan_media_embd_free": ([_c_vp], None),
    "zwaan_media_embd_get_view": ([_c_vp, ctypes.POINTER(MediaEmbdView)], _c_i32),
    "zwaan_eval_mixed_batch": ([_c_vp, ctypes.POINTER(MixedBatch)], _c_i32),
    "zwaan_mm_rollback_media_spans": ([_c_vp, _c_vp, _c_i32, _c_i32, ctypes.POINTER(_c_sz)], _c_i32),
    "zwaan_spec_abi_version": ([], _c_u32),
    "zwaan_spec_default_params": ([], SpecParams),
    "zwaan_spec_last_error_message": ([], _c_cp),
    "zwaan_spec_load": ([_c_vp, _c_cp, _c_vp, ctypes.POINTER(SpecParams), _c_vpp], _c_i32),
    "zwaan_spec_free": ([_c_vp], None),
    "zwaan_spec_get_info": ([_c_vp, ctypes.POINTER(SpecInfo)], _c_i32),
    "zwaan_spec_encode_features": ([_c_vp, _c_i32, _c_f32p, _c_sz, _c_sz, _c_f32p, _c_sz], _c_i32),
    "zwaan_spec_draft_step": ([_c_vp, ctypes.POINTER(SpecDraftRequest)], _c_i32),
    "zwaan_spec_draft_from_target": ([_c_vp, _c_vp, _c_i32, _c_i32p, _c_i32p, _c_sz, _c_f32p, _c_sz, _c_f32p, _c_sz], _c_i32),
    "zwaan_spec_rollback": ([_c_vp, _c_vp, _c_i32, _c_i32, _c_i32p], _c_i32),
    "zwaan_spec_reset_seq": ([_c_vp, _c_i32], _c_i32),
}
ALL_EXT_SYMBOLS: Tuple[str, ...] = tuple(_SIGNATURES.keys())


def ext_library_path(explicit_path: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Return discovered `libzwaan_native_ext` path, or `None` when absent."""
    if explicit_path is not None:
        return Path(explicit_path)
    env_val = os.environ.get("ZWAAN_NATIVE_EXT_LIB", "").strip()
    if env_val:
        return Path(env_val)
    lib_dir = Path(__file__).resolve().parent / "_lib"
    for name in _EXT_LIB_NAMES:
        cand = lib_dir / name
        if cand.is_file():
            return cand
    return None


class ZwaanExtLibrary:
    """Thin handle around optional `libzwaan_native_ext`."""

    def __init__(self, path: Path, lib: ctypes.CDLL) -> None:
        self.path = path
        self.lib = lib

    def abi_versions(self) -> dict[str, int]:
        return {
            "encode": int(self.lib.zwaan_encode_abi_version()),
            "encdec": int(self.lib.zwaan_encdec_abi_version()),
            "diffusion": int(self.lib.zwaan_diffusion_abi_version()),
            "mm": int(self.lib.zwaan_mm_abi_version()),
            "spec": int(self.lib.zwaan_spec_abi_version()),
        }


def is_available(explicit_path: Optional[Union[str, Path]] = None) -> bool:
    p = ext_library_path(explicit_path)
    return p is not None and p.is_file()


def load_extension_library(explicit_path: Optional[Union[str, Path]] = None) -> ZwaanExtLibrary:
    """Load `libzwaan_native_ext` and bind the 48 Python-exposed symbols (of 57 exported C99 ABI symbols)."""
    path = ext_library_path(explicit_path)
    if path is None or not path.is_file():
        raise FileNotFoundError(
            "Optional native extension library `libzwaan_native_ext` not found; "
            "set ZWAAN_NATIVE_EXT_LIB or install the extension bundle."
        )
    lib = ctypes.CDLL(str(path))
    for sym_name, (argtypes, restype) in _SIGNATURES.items():
        fn = getattr(lib, sym_name)
        fn.argtypes = argtypes
        fn.restype = restype
    return ZwaanExtLibrary(path=path, lib=lib)
