//! Strictly internal `extern "C"` FFI entrypoints for `zwaan-engine-core::safetensors`.

use std::ffi::{c_char, c_void};
use std::ptr;
use std::slice;

use crate::ffi_guard;
use crate::gguf::LoaderErrorCode;
use crate::safetensors::{detect_format_by_magic, parse_index_json, parse_safetensors_header};

pub type EmitKvFn = Option<
    unsafe extern "C" fn(user: *mut c_void, k: *const u8, klen: usize, v: *const u8, vlen: usize),
>;
pub type EmitStrFn = Option<unsafe extern "C" fn(user: *mut c_void, data: *const u8, len: usize)>;

#[repr(C)]
pub struct StTensorC {
    pub name: *const u8,
    pub name_len: usize,
    pub n_dims: u32,
    pub ne: [i64; 4],
    pub canonical_id: i32,
    pub canonical_name: *const u8,
    pub canonical_name_len: usize,
    pub elem_bytes: usize,
    pub rel_offset: u64,
    pub file_offset: u64,
    pub nbytes: u64,
    pub n_elements: u64,
}

fn write_err(buf: *mut c_char, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    // SAFETY: Caller supplies writable `buf` with capacity `cap`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
        *buf.add(n) = 0;
    }
}

/// # Safety
/// `head` must be readable for `head_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_detect_format_magic(
    head: *const u8,
    head_len: usize,
    file_size: u64,
) -> u8 {
    ffi_guard(0, || {
        if head.is_null() {
            return 0;
        }
        detect_format_by_magic(slice::from_raw_parts(head, head_len), file_size)
    })
}

/// # Safety
/// All pointers must remain valid for the duration of the call.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zwaan_ec_st_parse_index_json(
    json: *const u8,
    json_len: usize,
    max_shards: usize,
    emit: EmitStrFn,
    user: *mut c_void,
    out_err_code: *mut i32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        let data = if json.is_null() || json_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(json, json_len)
        };
        match parse_index_json(data, max_shards) {
            Ok(shards) => {
                if let Some(cb) = emit {
                    for s in shards {
                        cb(user, s.as_ptr(), s.len());
                    }
                }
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
/// All pointers must remain valid for the duration of the call.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zwaan_ec_st_parse_header(
    json: *const u8,
    json_len: usize,
    data_offset: u64,
    data_avail: u64,
    max_tensors: usize,
    out_tensor_bytes: *mut u64,
    emit_tensor: Option<unsafe extern "C" fn(user: *mut c_void, t: *const StTensorC)>,
    emit_meta: EmitKvFn,
    user: *mut c_void,
    out_err_code: *mut i32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        let data = if json.is_null() || json_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(json, json_len)
        };
        match parse_safetensors_header(data, data_offset, data_avail, max_tensors) {
            Ok(parsed) => {
                if !out_tensor_bytes.is_null() {
                    *out_tensor_bytes = parsed.tensor_bytes;
                }
                if let Some(cb) = emit_meta {
                    for (k, v) in &parsed.metadata {
                        cb(user, k.as_ptr(), k.len(), v.as_ptr(), v.len());
                    }
                }
                if let Some(cb) = emit_tensor {
                    for t in &parsed.tensors {
                        let tc = StTensorC {
                            name: t.name.as_ptr(),
                            name_len: t.name.len(),
                            n_dims: t.n_dims,
                            ne: t.ne,
                            canonical_id: t.canonical_id,
                            canonical_name: t.canonical_name.as_ptr(),
                            canonical_name_len: t.canonical_name.len(),
                            elem_bytes: t.elem_bytes,
                            rel_offset: t.rel_offset,
                            file_offset: t.file_offset,
                            nbytes: t.nbytes,
                            n_elements: t.n_elements,
                        };
                        cb(user, &tc);
                    }
                }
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
