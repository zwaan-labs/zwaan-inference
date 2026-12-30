//! Strictly internal `extern "C"` FFI entrypoints for `zwaan-engine-core::gguf`,
//! including direct Rust-to-Rust `zwaan_ec_tok_load_from_gguf`.

use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::slice;

use crate::capabilities::WEIGHT_CAPS_C;
use crate::ffi_guard;
use crate::gguf::parser::parse_shard;
use crate::gguf::shards::discover_gguf_shard_paths;
use crate::gguf::{
    GgufKvStore, GgufParseOptions, KvArray, KvValue, LoaderErrorCode, ParsedShard,
    GGUF_TYPE_FLOAT32, GGUF_TYPE_INT32, GGUF_TYPE_INT8, GGUF_TYPE_UINT8,
};
use crate::tokenizer::{Tokenizer, TokenizerLoadInput};

pub type PreadFn =
    Option<unsafe extern "C" fn(user: *mut c_void, offset: u64, dst: *mut u8, len: usize) -> i64>;
pub type EmitBytesFn = Option<unsafe extern "C" fn(user: *mut c_void, data: *const u8, len: usize)>;
pub type EmitI64Fn = Option<unsafe extern "C" fn(user: *mut c_void, data: *const i64, len: usize)>;
pub type EmitU64Fn = Option<unsafe extern "C" fn(user: *mut c_void, data: *const u64, len: usize)>;
pub type EmitF32Fn = Option<unsafe extern "C" fn(user: *mut c_void, data: *const f32, len: usize)>;
pub type EmitStrFn = Option<unsafe extern "C" fn(user: *mut c_void, data: *const u8, len: usize)>;

#[repr(C)]
pub struct GgufTensorC {
    pub name: *const u8,
    pub name_len: usize,
    pub n_dims: u32,
    pub ne: [i64; 4],
    pub type_id: i32,
    pub type_name: *const c_char,
    pub block_size: i64,
    pub type_size: usize,
    pub quantized: u8,
    pub is_i2s: u8,
    pub relative_offset: u64,
    pub file_offset: u64,
    pub nbytes: u64,
    pub n_elements: u64,
    pub raw_i2s_nbytes: u64,
}

#[repr(C)]
pub struct GgufShardMetaC {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub tensor_count: u64,
    pub tensor_bytes: u64,
    pub has_split_no: u8,
    pub split_no: u32,
    pub split_no_valid: u8,
    pub has_split_count: u8,
    pub split_count: u32,
    pub split_count_valid: u8,
    pub has_split_tensors_count: u8,
    pub split_tensors_count: u64,
    pub split_tensors_count_valid: u8,
    pub arch: *const u8,
    pub arch_len: usize,
}

pub struct GgufParseHandle {
    pub shard: ParsedShard,
    tensors_c: Vec<GgufTensorC>,
}

fn write_err(buf: *mut c_char, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    // SAFETY: Caller supplies writable buffer of capacity `cap`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
        *buf.add(n) = 0;
    }
}

unsafe fn key_bytes<'a>(k: *const u8, klen: usize) -> &'a [u8] {
    if k.is_null() || klen == 0 {
        &[]
    } else {
        slice::from_raw_parts(k, klen)
    }
}

/// # Safety
/// All pointers must remain valid for the duration of the call.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zwaan_ec_gguf_parse_shard(
    path: *const u8,
    path_len: usize,
    file_size: u64,
    shard_index: u32,
    max_kv_entries: u64,
    max_tensors: u64,
    max_header_bytes: u64,
    max_alignment: u32,
    keep_kv: u8,
    pread_cb: PreadFn,
    pread_user: *mut c_void,
    out_handle: *mut *mut GgufParseHandle,
    out_err_code: *mut i32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        let Some(cb) = pread_cb else {
            if !out_err_code.is_null() {
                *out_err_code = LoaderErrorCode::IoError as i32;
            }
            write_err(err_buf, err_cap, "null pread callback");
            return -1;
        };
        let Some(slot) = out_handle.as_mut() else {
            return -1;
        };
        *slot = ptr::null_mut();
        let path_str = String::from_utf8_lossy(key_bytes(path, path_len));
        let opts = GgufParseOptions {
            max_kv_entries,
            max_tensors,
            max_header_bytes,
            max_alignment,
            keep_kv: keep_kv != 0,
        };
        let mut reader = |off: u64, dst: &mut [u8]| -> Result<usize, ()> {
            let n = cb(pread_user, off, dst.as_mut_ptr(), dst.len());
            if n < 0 {
                Err(())
            } else {
                Ok(n as usize)
            }
        };
        match parse_shard(&path_str, file_size, shard_index, &opts, &mut reader) {
            Ok(shard) => {
                let tensors_c = shard
                    .tensors
                    .iter()
                    .map(|t| GgufTensorC {
                        name: t.name.as_ptr(),
                        name_len: t.name.len(),
                        n_dims: t.n_dims,
                        ne: t.ne,
                        type_id: t.type_id,
                        type_name: WEIGHT_CAPS_C[t.type_id as usize].name,
                        block_size: t.block_size,
                        type_size: t.type_size,
                        quantized: u8::from(t.quantized),
                        is_i2s: u8::from(t.is_i2s),
                        relative_offset: t.relative_offset,
                        file_offset: t.file_offset,
                        nbytes: t.nbytes,
                        n_elements: t.n_elements,
                        raw_i2s_nbytes: t.raw_i2s_nbytes,
                    })
                    .collect();
                *slot = Box::into_raw(Box::new(GgufParseHandle { shard, tensors_c }));
                if !out_err_code.is_null() {
                    *out_err_code = LoaderErrorCode::Ok as i32;
                }
                0
            }
            Err(e) => {
                if !out_err_code.is_null() {
                    *out_err_code = e.code as i32;
                }
                write_err(err_buf, err_cap, &e.message);
                -1
            }
        }
    })
}

/// # Safety
/// `h` must be valid; `out_meta` must be writable.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_parse_meta(
    h: *const GgufParseHandle,
    out_meta: *mut GgufShardMetaC,
) -> i32 {
    ffi_guard(-1, || {
        let (Some(hr), Some(m)) = (h.as_ref(), out_meta.as_mut()) else {
            return -1;
        };
        let s = &hr.shard;
        *m = GgufShardMetaC {
            version: s.version,
            alignment: s.alignment,
            data_offset: s.data_offset,
            tensor_count: s.tensor_count,
            tensor_bytes: s.tensor_bytes,
            has_split_no: u8::from(s.has_split_no),
            split_no: s.split_no,
            split_no_valid: u8::from(s.split_no_valid),
            has_split_count: u8::from(s.has_split_count),
            split_count: s.split_count,
            split_count_valid: u8::from(s.split_count_valid),
            has_split_tensors_count: u8::from(s.has_split_tensors_count),
            split_tensors_count: s.split_tensors_count,
            split_tensors_count_valid: u8::from(s.split_tensors_count_valid),
            arch: s.arch.as_ptr(),
            arch_len: s.arch.len(),
        };
        0
    })
}

/// # Safety
/// `h` must be valid; returned slice borrows from `h` until freed.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_parse_tensors(
    h: *const GgufParseHandle,
    out_count: *mut usize,
) -> *const GgufTensorC {
    ffi_guard(ptr::null(), || {
        let Some(hr) = h.as_ref() else {
            return ptr::null();
        };
        if !out_count.is_null() {
            *out_count = hr.tensors_c.len();
        }
        hr.tensors_c.as_ptr()
    })
}

/// Transfers ownership of the parsed KV store out of `h` (returns null if `keep_kv == 0`).
///
/// # Safety
/// `h` must be a live mutable pointer from `zwaan_ec_gguf_parse_shard`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_parse_take_kv(h: *mut GgufParseHandle) -> *mut GgufKvStore {
    ffi_guard(ptr::null_mut(), || {
        let Some(hr) = h.as_mut() else {
            return ptr::null_mut();
        };
        hr.shard
            .kv
            .take()
            .map_or(ptr::null_mut(), |kv| Box::into_raw(Box::new(kv)))
    })
}

/// # Safety
/// `h` must be null or a live pointer returned by `zwaan_ec_gguf_parse_shard`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_parse_free(h: *mut GgufParseHandle) {
    ffi_guard((), || {
        if !h.is_null() {
            drop(Box::from_raw(h));
        }
    });
}

/// # Safety
/// `kv` must be null or a live pointer returned by `zwaan_ec_gguf_parse_take_kv`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_free(kv: *mut GgufKvStore) {
    ffi_guard((), || {
        if !kv.is_null() {
            drop(Box::from_raw(kv));
        }
    });
}

/// # Safety
/// All pointers must remain valid for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_discover_shards(
    path: *const u8,
    path_len: usize,
    split_count_hint: u32,
    max_shards: u32,
    out_expected_count: *mut u32,
    out_is_split: *mut u8,
    emit: EmitStrFn,
    user: *mut c_void,
) -> i32 {
    ffi_guard(-1, || {
        let s = String::from_utf8_lossy(key_bytes(path, path_len));
        let (paths, exp, is_split) = discover_gguf_shard_paths(&s, split_count_hint, max_shards);
        if !out_expected_count.is_null() {
            *out_expected_count = exp;
        }
        if !out_is_split.is_null() {
            *out_is_split = u8::from(is_split);
        }
        if let Some(cb) = emit {
            for p in paths {
                cb(user, p.as_ptr(), p.len());
            }
        }
        0
    })
}

/// # Safety
/// `kv` and `key` must be valid for the call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_info(
    kv: *const GgufKvStore,
    out_version: *mut u32,
    out_alignment: *mut u64,
    out_total_kv: *mut u64,
) {
    ffi_guard((), || {
        let Some(k) = kv.as_ref() else {
            return;
        };
        if !out_version.is_null() {
            *out_version = k.version;
        }
        if !out_alignment.is_null() {
            *out_alignment = k.alignment;
        }
        if !out_total_kv.is_null() {
            *out_total_kv = k.total_kv_pairs;
        }
    });
}

/// # Safety
/// `kv` and `key` must be valid for the call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_has(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
) -> u8 {
    ffi_guard(0, || {
        kv.as_ref()
            .map_or(0, |k| u8::from(k.has_kv(key_bytes(key, key_len))))
    })
}

/// # Safety
/// `kv` and `key` must be valid; `emit` receives borrowed bytes synchronously.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_string(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    emit: EmitBytesFn,
    user: *mut c_void,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(v) = k.kv_bytes(key_bytes(key, key_len)) else {
            return 0;
        };
        if let Some(cb) = emit {
            cb(user, v.as_ptr(), v.len());
        }
        1
    })
}

/// # Safety
/// `kv`, `key`, and `out` must be valid for the call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_i64(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    out: *mut i64,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(v) = k.kv_i64(key_bytes(key, key_len)) else {
            return 0;
        };
        if !out.is_null() {
            *out = v;
        }
        1
    })
}

/// # Safety
/// `kv`, `key`, and `out` must be valid for the call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_u64(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    out: *mut u64,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(v) = k.kv_u64(key_bytes(key, key_len)) else {
            return 0;
        };
        if !out.is_null() {
            *out = v;
        }
        1
    })
}

/// # Safety
/// `kv`, `key`, and `out` must be valid for the call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_f64(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    out: *mut f64,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(v) = k.kv_f64(key_bytes(key, key_len)) else {
            return 0;
        };
        if !out.is_null() {
            *out = v;
        }
        1
    })
}

/// # Safety
/// `kv`, `key`, and `out` must be valid for the call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_bool(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    out: *mut u8,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(v) = k.kv_bool(key_bytes(key, key_len)) else {
            return 0;
        };
        if !out.is_null() {
            *out = u8::from(v);
        }
        1
    })
}

/// # Safety
/// `kv`, `key`, and `out` must be valid for the call.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_arr_len(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    out: *mut usize,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(n) = k.kv_arr_len(key_bytes(key, key_len)) else {
            return 0;
        };
        if !out.is_null() {
            *out = n;
        }
        1
    })
}

/// # Safety
/// `kv` and `key` must be valid; `emit` receives borrowed slice synchronously.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_i64_array(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    emit: EmitI64Fn,
    user: *mut c_void,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(v) = k.kv_i64_array(key_bytes(key, key_len)) else {
            return 0;
        };
        if let Some(cb) = emit {
            cb(user, v.as_ptr(), v.len());
        }
        1
    })
}

/// # Safety
/// `kv` and `key` must be valid; `emit` receives borrowed slice synchronously.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_u64_array(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    emit: EmitU64Fn,
    user: *mut c_void,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(v) = k.kv_u64_array(key_bytes(key, key_len)) else {
            return 0;
        };
        if let Some(cb) = emit {
            cb(user, v.as_ptr(), v.len());
        }
        1
    })
}

/// # Safety
/// `kv` and `key` must be valid; `emit` receives borrowed slice synchronously.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_f32_array(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    emit: EmitF32Fn,
    user: *mut c_void,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(v) = k.kv_f32_array(key_bytes(key, key_len)) else {
            return 0;
        };
        if let Some(cb) = emit {
            cb(user, v.as_ptr(), v.len());
        }
        1
    })
}

/// # Safety
/// `kv` and `key` must be valid; `emit` receives each string synchronously.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_kv_string_array(
    kv: *const GgufKvStore,
    key: *const u8,
    key_len: usize,
    emit: EmitStrFn,
    user: *mut c_void,
) -> u8 {
    ffi_guard(0, || {
        let Some(k) = kv.as_ref() else { return 0 };
        let Some(v) = k.kv_str_array(key_bytes(key, key_len)) else {
            return 0;
        };
        if let Some(cb) = emit {
            for s in v {
                cb(user, s.as_ptr(), s.len());
            }
        }
        1
    })
}

/// # Safety
/// `kv` must be valid; `emit` receives chunks synchronously.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_gguf_stream_tokenizer_kv(
    kv: *const GgufKvStore,
    emit: EmitBytesFn,
    user: *mut c_void,
) {
    ffi_guard((), || {
        let (Some(k), Some(cb)) = (kv.as_ref(), emit) else {
            return;
        };
        k.stream_tokenizer_kv(|chunk| {
            if !chunk.is_empty() {
                cb(user, chunk.as_ptr(), chunk.len());
            }
        });
    });
}

/// Direct Rust-to-Rust tokenizer construction from the primary shard `GgufKvStore`,
/// eliminating temporary `extract_raw_tokenizer_kv` in `zwaan_tokenizer.cpp`.
///
/// # Safety
/// `kv` and `out_handle` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_tok_load_from_gguf(
    kv: *const GgufKvStore,
    out_handle: *mut *mut Tokenizer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        let (Some(k), Some(slot)) = (kv.as_ref(), out_handle.as_mut()) else {
            write_err(err_buf, err_cap, "null kv or output handle");
            return -1;
        };
        *slot = ptr::null_mut();

        let tokens = match k.kv_str_array(b"tokenizer.ggml.tokens") {
            Some(arr) => arr.to_vec(),
            None => {
                write_err(err_buf, err_cap, "missing tokenizer.ggml.tokens");
                return -1;
            }
        };
        let merges = k.kv_str_array(b"tokenizer.ggml.merges").map(|a| a.to_vec());

        let (has_scores, scores_et, scores_vec) = match k.get(b"tokenizer.ggml.scores") {
            Some(KvValue::Array(KvArray::F32(v))) if v.len() <= 2_000_000 => {
                (true, GGUF_TYPE_FLOAT32, v.clone())
            }
            Some(KvValue::Array(KvArray::I32(v))) if v.len() <= 2_000_000 => {
                (true, GGUF_TYPE_INT32, v.iter().map(|&x| x as f32).collect())
            }
            Some(KvValue::Array(a)) => (true, a.elem_type(), Vec::new()),
            Some(_) => (true, 0, Vec::new()),
            None => (false, 0, Vec::new()),
        };

        let (has_ttypes, ttypes_et, ttypes_vec) = match k.get(b"tokenizer.ggml.token_type") {
            Some(KvValue::Array(KvArray::I32(v))) if v.len() <= 2_000_000 => {
                (true, GGUF_TYPE_INT32, v.clone())
            }
            Some(KvValue::Array(a)) => (true, a.elem_type(), Vec::new()),
            Some(_) => (true, 0, Vec::new()),
            None => (false, 0, Vec::new()),
        };

        let (has_charsmap, cm_et, cm_bytes): (bool, u32, Vec<u8>) =
            match k.get(b"tokenizer.ggml.precompiled_charsmap") {
                Some(KvValue::Array(KvArray::U8(v))) if v.len() <= (16 << 20) => {
                    (true, GGUF_TYPE_UINT8, v.clone())
                }
                Some(KvValue::Array(KvArray::I8(v))) if v.len() <= (16 << 20) => {
                    (true, GGUF_TYPE_INT8, v.iter().map(|&b| b as u8).collect())
                }
                Some(KvValue::Array(a)) => (true, a.elem_type(), Vec::new()),
                Some(_) => (true, 0, Vec::new()),
                None => (false, 0, Vec::new()),
            };

        let bos = k.kv_i64(b"tokenizer.ggml.bos_token_id");
        let eos = k.kv_i64(b"tokenizer.ggml.eos_token_id");
        let eot = k.kv_i64(b"tokenizer.ggml.eot_token_id");
        let eom = k.kv_i64(b"tokenizer.ggml.eom_token_id");
        let unk = k.kv_i64(b"tokenizer.ggml.unknown_token_id");
        let pad = k.kv_i64(b"tokenizer.ggml.padding_token_id");
        let inp = TokenizerLoadInput {
            tokenizer_model: k.kv_bytes(b"tokenizer.ggml.model").unwrap_or(&[]),
            pre_hint: k.kv_bytes(b"tokenizer.ggml.pre").unwrap_or(&[]),
            chat_template: k.kv_bytes(b"tokenizer.chat_template").unwrap_or(&[]),
            general_name: k.kv_bytes(b"general.name").unwrap_or(&[]),
            tokens,
            merges,
            has_scores,
            scores_elem_type: scores_et,
            scores: &scores_vec,
            has_token_types: has_ttypes,
            token_types_elem_type: ttypes_et,
            token_types: &ttypes_vec,
            has_charsmap,
            charsmap_elem_type: cm_et,
            precompiled_charsmap: &cm_bytes,
            add_space_prefix: k.kv_bool(b"tokenizer.ggml.add_space_prefix"),
            remove_extra_whitespaces: k.kv_bool(b"tokenizer.ggml.remove_extra_whitespaces"),
            clean_spaces: k.kv_bool(b"tokenizer.ggml.clean_spaces"),
            escape_whitespaces: k.kv_bool(b"tokenizer.ggml.escape_whitespaces"),
            treat_ws_as_suffix: k.kv_bool(b"tokenizer.ggml.treat_whitespace_as_suffix"),
            add_bos_token: k.kv_bool(b"tokenizer.ggml.add_bos_token"),
            add_eos_token: k.kv_bool(b"tokenizer.ggml.add_eos_token"),
            normalizer_nfc: k.kv_bool(b"tokenizer.ggml.normalizer.nfc"),
            metaspace_prepend_scheme: k.kv_bytes(b"tokenizer.ggml.metaspace_prepend_scheme"),
            bos_token_id: bos,
            eos_token_id: eos,
            eot_token_id: eot,
            eom_token_id: eom,
            unk_token_id: unk,
            pad_token_id: pad,
        };
        match Tokenizer::from_input(inp) {
            Ok(tok) => {
                *slot = Box::into_raw(Box::new(tok));
                0
            }
            Err(msg) => {
                write_err(err_buf, err_cap, &msg);
                -1
            }
        }
    })
}

/// Ensures `CStr` import stays used if tests need it without warnings.
#[allow(dead_code)]
fn _cstr_check(p: *const c_char) -> Option<&'static str> {
    if p.is_null() {
        None
    } else {
        // SAFETY: Helper only used for static strings.
        unsafe { CStr::from_ptr(p).to_str().ok() }
    }
}
