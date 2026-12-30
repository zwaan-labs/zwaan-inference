//! Panic-firewalled `extern "C"` sampling & streaming stop-sequence filter entrypoints
//! exported strictly inside `libzwaan_native_core`.

use std::ffi::c_char;
use std::ptr;
use std::slice;

use crate::ffi_guard;
use crate::sampling::{sample_logits, Pcg32Rng, SamplerScratch, SamplingConfig};
use crate::stream_filter::StreamTextFilter;

fn write_err(err_buf: *mut c_char, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_cap - 1);
    // SAFETY: Caller provides writable `err_buf` of at least `err_cap` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf.cast::<u8>(), n);
        *err_buf.add(n) = 0;
    }
}

/// # Safety
/// `state` and `inc` must be non-null writable pointers.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_pcg32_seed(
    state: *mut u64,
    inc: *mut u64,
    seed_val: u64,
    stream_seq: u64,
) {
    ffi_guard((), || {
        if state.is_null() || inc.is_null() {
            return;
        }
        let rng = Pcg32Rng::new(seed_val, stream_seq);
        *state = rng.state;
        *inc = rng.inc;
    });
}

/// # Safety
/// `state` and `inc` must be non-null writable pointers.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_pcg32_next_u32(state: *mut u64, inc: *mut u64) -> u32 {
    ffi_guard(0, || {
        if state.is_null() || inc.is_null() {
            return 0;
        }
        let mut rng = Pcg32Rng {
            state: *state,
            inc: *inc,
        };
        let v = rng.next_u32();
        *state = rng.state;
        *inc = rng.inc;
        v
    })
}

/// # Safety
/// `cfg` must be null or valid; `err_buf` must be null or writable for `err_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_sampling_validate(
    cfg: *const SamplingConfig,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        let Some(c) = cfg.as_ref() else {
            write_err(err_buf, err_cap, "sampling config pointer is null");
            return -1;
        };
        match c.validate() {
            Ok(()) => 0,
            Err(msg) => {
                write_err(err_buf, err_cap, msg);
                -1
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn zwaan_ec_sampler_scratch_create() -> *mut SamplerScratch {
    ffi_guard(ptr::null_mut(), || {
        Box::into_raw(Box::new(SamplerScratch::default()))
    })
}

/// # Safety
/// `scratch` must be null or returned by `zwaan_ec_sampler_scratch_create` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_sampler_scratch_destroy(scratch: *mut SamplerScratch) {
    ffi_guard((), || {
        if !scratch.is_null() {
            drop(Box::from_raw(scratch));
        }
    });
}

/// # Safety
/// Pointer arguments must match their lengths and validity contracts; `scratch` may be null.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zwaan_ec_sample_logits(
    logits: *const f32,
    n_vocab: usize,
    cfg: *const SamplingConfig,
    recent: *const i32,
    n_recent: usize,
    rng_state: *mut u64,
    rng_inc: *mut u64,
    scratch: *mut SamplerScratch,
    out_token: *mut i32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        let (Some(c), Some(out_tok), Some(st), Some(inc)) = (
            cfg.as_ref(),
            out_token.as_mut(),
            rng_state.as_mut(),
            rng_inc.as_mut(),
        ) else {
            write_err(err_buf, err_cap, "null argument in sample_logits");
            return -1;
        };
        if logits.is_null() || n_vocab == 0 {
            write_err(err_buf, err_cap, "logits pointer null or n_vocab <= 0");
            return -1;
        }
        let logits_slice = slice::from_raw_parts(logits, n_vocab);
        let recent_slice = if recent.is_null() || n_recent == 0 {
            &[]
        } else {
            slice::from_raw_parts(recent, n_recent)
        };
        let mut rng = Pcg32Rng {
            state: *st,
            inc: *inc,
        };
        let mut temp_scratch;
        let sc = if let Some(existing) = scratch.as_mut() {
            existing
        } else {
            temp_scratch = SamplerScratch::default();
            &mut temp_scratch
        };
        match sample_logits(logits_slice, c, recent_slice, &mut rng, sc) {
            Ok(tok) => {
                *st = rng.state;
                *inc = rng.inc;
                *out_tok = tok;
                0
            }
            Err(msg) => {
                write_err(err_buf, err_cap, msg);
                -1
            }
        }
    })
}

pub struct StreamFilterFfi {
    inner: StreamTextFilter,
    last_emit: String,
}

/// # Safety
/// `stops` and `stop_lens` must be valid for `n_stops` elements when `n_stops > 0`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_stream_filter_create(
    stops: *const *const c_char,
    stop_lens: *const usize,
    n_stops: usize,
) -> *mut StreamFilterFfi {
    ffi_guard(ptr::null_mut(), || {
        let mut vec = Vec::new();
        if n_stops > 0 && !stops.is_null() && !stop_lens.is_null() {
            let ptrs = slice::from_raw_parts(stops, n_stops);
            let lens = slice::from_raw_parts(stop_lens, n_stops);
            vec.reserve(n_stops);
            for (&p, &l) in ptrs.iter().zip(lens.iter()) {
                if p.is_null() || l == 0 {
                    continue;
                }
                let raw = slice::from_raw_parts(p.cast::<u8>(), l);
                vec.push(String::from_utf8_lossy(raw).into_owned());
            }
        }
        Box::into_raw(Box::new(StreamFilterFfi {
            inner: StreamTextFilter::new(vec),
            last_emit: String::new(),
        }))
    })
}

/// # Safety
/// `h` must be null or returned by `zwaan_ec_stream_filter_create` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_stream_filter_destroy(h: *mut StreamFilterFfi) {
    ffi_guard((), || {
        if !h.is_null() {
            drop(Box::from_raw(h));
        }
    });
}

/// # Safety
/// `h` must be null or a valid live `StreamFilterFfi` handle.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_stream_filter_reset(h: *mut StreamFilterFfi) {
    ffi_guard((), || {
        if let Some(f) = h.as_mut() {
            f.inner.reset();
            f.last_emit.clear();
        }
    });
}

/// # Safety
/// `h`, `out_ptr`, `out_len`, and optional `out_stopped` must be valid pointers; `bytes` valid for `len`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_stream_filter_push(
    h: *mut StreamFilterFfi,
    bytes: *const u8,
    len: usize,
    out_ptr: *mut *const u8,
    out_len: *mut usize,
    out_stopped: *mut u8,
) -> i32 {
    ffi_guard(-1, || {
        let Some(f) = h.as_mut() else {
            return -1;
        };
        let input = if bytes.is_null() || len == 0 {
            &[]
        } else {
            slice::from_raw_parts(bytes, len)
        };
        f.last_emit = f.inner.push_bytes(input);
        if !out_ptr.is_null() {
            *out_ptr = f.last_emit.as_ptr();
        }
        if !out_len.is_null() {
            *out_len = f.last_emit.len();
        }
        if !out_stopped.is_null() {
            *out_stopped = u8::from(f.inner.is_stopped());
        }
        0
    })
}

/// # Safety
/// `h`, `out_ptr`, `out_len`, and optional `out_stopped` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_stream_filter_finish(
    h: *mut StreamFilterFfi,
    out_ptr: *mut *const u8,
    out_len: *mut usize,
    out_stopped: *mut u8,
) -> i32 {
    ffi_guard(-1, || {
        let Some(f) = h.as_mut() else {
            return -1;
        };
        f.last_emit = f.inner.finish();
        if !out_ptr.is_null() {
            *out_ptr = f.last_emit.as_ptr();
        }
        if !out_len.is_null() {
            *out_len = f.last_emit.len();
        }
        if !out_stopped.is_null() {
            *out_stopped = u8::from(f.inner.is_stopped());
        }
        0
    })
}

/// # Safety
/// `h` must be null or a valid live `StreamFilterFfi` handle.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_stream_filter_matched_stop(
    h: *const StreamFilterFfi,
    out_ptr: *mut *const u8,
    out_len: *mut usize,
) -> u8 {
    ffi_guard(0, || {
        let Some(f) = h.as_ref() else {
            return 0;
        };
        if let Some(s) = f.inner.matched_stop() {
            if !out_ptr.is_null() {
                *out_ptr = s.as_ptr();
            }
            if !out_len.is_null() {
                *out_len = s.len();
            }
            1
        } else {
            if !out_ptr.is_null() {
                *out_ptr = ptr::null();
            }
            if !out_len.is_null() {
                *out_len = 0;
            }
            0
        }
    })
}

/// # Safety
/// `h` must be null or a valid live `StreamFilterFfi` handle.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_stream_filter_has_pending(h: *const StreamFilterFfi) -> u8 {
    ffi_guard(0, || {
        h.as_ref().map_or(0, |f| u8::from(f.inner.has_pending()))
    })
}
