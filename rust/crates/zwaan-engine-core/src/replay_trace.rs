//! Canonical `ARGETRC` v1 binary expert-routing trace reader and profile loader.
//!
//! Shared by `zwaan-cli` (offline replay/analysis) and `libzwaan_native_core`
//! (runtime expert-cache warm-start via `zwaan_ec_argetrc_*`).

use std::ffi::c_char;
use std::fs;
use std::path::Path;
use std::ptr;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::ffi_guard;

pub const HEADER_SIZE: usize = 128;
pub const REC_SIZE: usize = 140;
pub const MAGIC: &[u8; 8] = b"ARGETRC\0";
pub const ENDIAN_MAGIC: u32 = 0x0102_0304;

pub const PHASE_PREFILL: u8 = 1;
pub const PHASE_DECODE: u8 = 2;
pub const PHASE_MIXED: u8 = 3;

pub const MAX_K: usize = 32;
pub const MAX_TOTAL_PAIRS: u64 = 1u64 << 24;

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TraceHeader {
    pub version: u32,
    pub n_layers: usize,
    pub n_experts: usize,
    pub max_k: usize,
    pub flags: u32,
    pub created_unix_s: u64,
    pub model_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceRecord {
    pub step: u32,
    pub layer: usize,
    pub k: usize,
    pub phase: u8,
    pub _n_tokens_batch: u16,
    pub backend_kind: u8,
    pub _flags: u8,
    pub ids: Vec<i32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArgetrcProfile {
    pub n_layers: u32,
    pub n_experts: u32,
    pub max_k: u32,
    pub decode_records: u64,
    pub model_fingerprint: String,
    pub counts: Vec<u64>,
    pub ranked_global: Vec<(u16, u16)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZwaanEcLayerExpertC {
    pub layer: u16,
    pub expert: u16,
}

#[inline]
fn u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn parse_header_bytes(raw: &[u8]) -> Result<TraceHeader, String> {
    if raw.len() < HEADER_SIZE {
        return Err("truncated ARGETRC header".to_string());
    }
    if &raw[0..8] != MAGIC {
        return Err("invalid ARGETRC v1 header".to_string());
    }
    let version = u32_le(raw, 8);
    let endian = u32_le(raw, 12);
    let hbytes = u32_le(raw, 16) as usize;
    let rbytes = u32_le(raw, 20) as usize;
    let n_layers = u32_le(raw, 24) as usize;
    let n_experts = u32_le(raw, 28) as usize;
    let max_k = u32_le(raw, 32) as usize;
    let flags = u32_le(raw, 36);
    let created_unix_s = u64_le(raw, 40);
    if version != 1 || endian != ENDIAN_MAGIC || hbytes != HEADER_SIZE || rbytes != REC_SIZE {
        return Err("invalid ARGETRC v1 header".to_string());
    }
    let fp_slice = &raw[48..112];
    let nul = fp_slice
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(fp_slice.len());
    let model_fingerprint = String::from_utf8_lossy(&fp_slice[..nul]).into_owned();
    Ok(TraceHeader {
        version,
        n_layers,
        n_experts,
        max_k,
        flags,
        created_unix_s,
        model_fingerprint,
    })
}

pub fn parse_trace_bytes(raw: &[u8]) -> Result<(TraceHeader, Vec<TraceRecord>), String> {
    let hdr = parse_header_bytes(raw)?;
    let n_recs = (raw.len() - HEADER_SIZE) / REC_SIZE;
    let mut recs = Vec::with_capacity(n_recs);
    let mut off = HEADER_SIZE;
    for _ in 0..n_recs {
        let step = u32_le(raw, off);
        let layer = u16_le(raw, off + 4) as usize;
        let k = (raw[off + 6] as usize).min(MAX_K);
        let phase = raw[off + 7];
        let n_tokens_batch = u16_le(raw, off + 8);
        let backend_kind = raw[off + 10];
        let rflags = raw[off + 11];
        let mut ids = Vec::with_capacity(k);
        for j in 0..k {
            ids.push(i32_le(raw, off + 12 + j * 4));
        }
        recs.push(TraceRecord {
            step,
            layer,
            k,
            phase,
            _n_tokens_batch: n_tokens_batch,
            backend_kind,
            _flags: rflags,
            ids,
        });
        off += REC_SIZE;
    }
    Ok((hdr, recs))
}

pub fn read_trace(path: &Path) -> Result<(TraceHeader, Vec<TraceRecord>), String> {
    let raw = fs::read(path).map_err(|e| format!("{}: okunamadı ({e})", path.display()))?;
    parse_trace_bytes(&raw).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn load_argetrc_v1_profile_bytes(
    raw: &[u8],
    expected_layers: u32,
    expected_experts: u32,
    expected_fingerprint: &str,
) -> Result<ArgetrcProfile, String> {
    let hdr = parse_header_bytes(raw)?;
    if expected_layers > 0 && hdr.n_layers != expected_layers as usize {
        return Err("ARGETRC n_layers mismatch".to_string());
    }
    if expected_experts > 0 && hdr.n_experts != expected_experts as usize {
        return Err("ARGETRC n_experts mismatch".to_string());
    }
    if !expected_fingerprint.is_empty() {
        if hdr.model_fingerprint.is_empty() {
            return Err("ARGETRC missing model_fingerprint".to_string());
        }
        let fp_b = hdr.model_fingerprint.as_bytes();
        let exp_b = expected_fingerprint.as_bytes();
        let cmp_len = fp_b.len().min(exp_b.len());
        if cmp_len < 8 || fp_b[..cmp_len] != exp_b[..cmp_len] {
            return Err("ARGETRC model_fingerprint mismatch".to_string());
        }
    }
    let total_pairs = (hdr.n_layers as u64).saturating_mul(hdr.n_experts as u64);
    if total_pairs == 0 || total_pairs > MAX_TOTAL_PAIRS {
        return Err("ARGETRC layer*expert count out of range".to_string());
    }

    let n_layers = hdr.n_layers as u32;
    let n_experts = hdr.n_experts as u32;
    let mut counts = vec![0u64; total_pairs as usize];
    let mut decode_records = 0u64;

    let n_recs = (raw.len() - HEADER_SIZE) / REC_SIZE;
    let mut off = HEADER_SIZE;
    for _ in 0..n_recs {
        let layer = u16_le(raw, off + 4) as u32;
        let k = (raw[off + 6] as usize).min(MAX_K);
        let phase = raw[off + 7];
        if phase == PHASE_DECODE && layer < n_layers {
            let row_base = (layer as usize) * (n_experts as usize);
            for j in 0..k {
                let eid = i32_le(raw, off + 12 + j * 4);
                if eid >= 0 && (eid as u32) < n_experts {
                    counts[row_base + eid as usize] += 1;
                }
            }
            decode_records += 1;
        }
        off += REC_SIZE;
    }
    if decode_records == 0 {
        return Err("ARGETRC profile has zero decode records".to_string());
    }

    let mut ranked_global = Vec::with_capacity(total_pairs as usize);
    for l in 0..n_layers {
        for e in 0..n_experts {
            ranked_global.push((l as u16, e as u16));
        }
    }
    let ne = n_experts as usize;
    ranked_global.sort_unstable_by(|a, b| {
        let ca = counts[(a.0 as usize) * ne + a.1 as usize];
        let cb = counts[(b.0 as usize) * ne + b.1 as usize];
        cb.cmp(&ca)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    Ok(ArgetrcProfile {
        n_layers,
        n_experts,
        max_k: (hdr.max_k as u32).min(MAX_K as u32),
        decode_records,
        model_fingerprint: hdr.model_fingerprint,
        counts,
        ranked_global,
    })
}

pub fn load_argetrc_v1_profile(
    path: &Path,
    expected_layers: u32,
    expected_experts: u32,
    expected_fingerprint: &str,
) -> Result<ArgetrcProfile, String> {
    if path.as_os_str().is_empty() {
        return Err("empty ARGETRC profile path".to_string());
    }
    let raw = fs::read(path)
        .map_err(|_| format!("failed to open ARGETRC profile: {}", path.display()))?;
    load_argetrc_v1_profile_bytes(
        &raw,
        expected_layers,
        expected_experts,
        expected_fingerprint,
    )
}

pub struct ZwaanEcArgetrcProfile {
    inner: ArgetrcProfile,
    ranked_c: Vec<ZwaanEcLayerExpertC>,
}

fn write_err(err_buf: *mut c_char, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_cap - 1);
    // SAFETY: Caller provides writable buffer of length `err_cap > 0`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf.cast::<u8>(), n);
        *err_buf.add(n) = 0;
    }
}

/// # Safety
/// Pointer arguments must be valid for their declared lengths; `out_handle` must be writable.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_argetrc_load_profile(
    path: *const u8,
    path_len: usize,
    expected_layers: u32,
    expected_experts: u32,
    expected_fp: *const u8,
    expected_fp_len: usize,
    out_handle: *mut *mut ZwaanEcArgetrcProfile,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    ffi_guard(-1, || {
        if out_handle.is_null() {
            write_err(err_buf, err_cap, "null out_handle");
            return -1;
        }
        *out_handle = ptr::null_mut();
        if path.is_null() || path_len == 0 {
            write_err(err_buf, err_cap, "empty ARGETRC profile path");
            return -1;
        }
        let path_bytes = std::slice::from_raw_parts(path, path_len);
        let Ok(path_str) = std::str::from_utf8(path_bytes) else {
            write_err(err_buf, err_cap, "invalid UTF-8 ARGETRC profile path");
            return -1;
        };
        let exp_fp = if expected_fp.is_null() || expected_fp_len == 0 {
            ""
        } else {
            let fp_bytes = std::slice::from_raw_parts(expected_fp, expected_fp_len);
            let Ok(s) = std::str::from_utf8(fp_bytes) else {
                write_err(err_buf, err_cap, "invalid UTF-8 expected fingerprint");
                return -1;
            };
            s
        };
        match load_argetrc_v1_profile(
            Path::new(path_str),
            expected_layers,
            expected_experts,
            exp_fp,
        ) {
            Ok(prof) => {
                let ranked_c = prof
                    .ranked_global
                    .iter()
                    .map(|&(layer, expert)| ZwaanEcLayerExpertC { layer, expert })
                    .collect();
                *out_handle = Box::into_raw(Box::new(ZwaanEcArgetrcProfile {
                    inner: prof,
                    ranked_c,
                }));
                0
            }
            Err(msg) => {
                write_err(err_buf, err_cap, &msg);
                -1
            }
        }
    })
}

/// # Safety
/// `h` must be null or a live pointer returned by `zwaan_ec_argetrc_load_profile`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_argetrc_profile_meta(
    h: *const ZwaanEcArgetrcProfile,
    out_n_layers: *mut u32,
    out_n_experts: *mut u32,
    out_max_k: *mut u32,
    out_decode_records: *mut u64,
    out_fp: *mut *const u8,
    out_fp_len: *mut usize,
) -> i32 {
    ffi_guard(-1, || {
        let Some(prof) = h.as_ref() else {
            return -1;
        };
        if !out_n_layers.is_null() {
            *out_n_layers = prof.inner.n_layers;
        }
        if !out_n_experts.is_null() {
            *out_n_experts = prof.inner.n_experts;
        }
        if !out_max_k.is_null() {
            *out_max_k = prof.inner.max_k;
        }
        if !out_decode_records.is_null() {
            *out_decode_records = prof.inner.decode_records;
        }
        if !out_fp.is_null() {
            *out_fp = prof.inner.model_fingerprint.as_ptr();
        }
        if !out_fp_len.is_null() {
            *out_fp_len = prof.inner.model_fingerprint.len();
        }
        0
    })
}

/// # Safety
/// `h` must be null or a live pointer returned by `zwaan_ec_argetrc_load_profile`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_argetrc_profile_counts(
    h: *const ZwaanEcArgetrcProfile,
    out_len: *mut usize,
) -> *const u64 {
    ffi_guard(ptr::null(), || {
        let Some(prof) = h.as_ref() else {
            return ptr::null();
        };
        if !out_len.is_null() {
            *out_len = prof.inner.counts.len();
        }
        prof.inner.counts.as_ptr()
    })
}

/// # Safety
/// `h` must be null or a live pointer returned by `zwaan_ec_argetrc_load_profile`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_argetrc_profile_ranked(
    h: *const ZwaanEcArgetrcProfile,
    out_len: *mut usize,
) -> *const ZwaanEcLayerExpertC {
    ffi_guard(ptr::null(), || {
        let Some(prof) = h.as_ref() else {
            return ptr::null();
        };
        if !out_len.is_null() {
            *out_len = prof.ranked_c.len();
        }
        prof.ranked_c.as_ptr()
    })
}

/// # Safety
/// `h` must be null or returned once by `zwaan_ec_argetrc_load_profile`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_argetrc_profile_free(h: *mut ZwaanEcArgetrcProfile) {
    ffi_guard((), || {
        if !h.is_null() {
            drop(Box::from_raw(h));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_trace(
        n_layers: u32,
        n_experts: u32,
        fp: &str,
        recs: &[(u32, u16, u8, &[i32])],
    ) -> Vec<u8> {
        let mut buf = vec![0u8; HEADER_SIZE + recs.len() * REC_SIZE];
        buf[0..8].copy_from_slice(MAGIC);
        buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        buf[12..16].copy_from_slice(&ENDIAN_MAGIC.to_le_bytes());
        buf[16..20].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&(REC_SIZE as u32).to_le_bytes());
        buf[24..28].copy_from_slice(&n_layers.to_le_bytes());
        buf[28..32].copy_from_slice(&n_experts.to_le_bytes());
        buf[32..36].copy_from_slice(&2u32.to_le_bytes());
        let fp_b = fp.as_bytes();
        let n = fp_b.len().min(64);
        buf[48..48 + n].copy_from_slice(&fp_b[..n]);
        for (idx, &(step, layer, phase, ids)) in recs.iter().enumerate() {
            let off = HEADER_SIZE + idx * REC_SIZE;
            buf[off..off + 4].copy_from_slice(&step.to_le_bytes());
            buf[off + 4..off + 6].copy_from_slice(&layer.to_le_bytes());
            buf[off + 6] = ids.len() as u8;
            buf[off + 7] = phase;
            for (j, &eid) in ids.iter().enumerate().take(MAX_K) {
                let p = off + 12 + j * 4;
                buf[p..p + 4].copy_from_slice(&eid.to_le_bytes());
            }
        }
        buf
    }

    #[test]
    fn parses_profile_and_ranks_deterministically() {
        let raw = make_trace(
            2,
            8,
            "3eca3b8f6d7baf21",
            &[
                (1, 0, PHASE_DECODE, &[3, 7]),
                (2, 0, PHASE_DECODE, &[3, 1]),
                (0, 1, PHASE_PREFILL, &[5, 5]),
                (3, 1, PHASE_DECODE, &[2, 2]),
                (4, 0, PHASE_DECODE, &[99, -1]),
            ],
        );
        let prof = load_argetrc_v1_profile_bytes(&raw, 2, 8, "3eca3b8f").unwrap();
        assert_eq!(prof.decode_records, 4);
        assert_eq!(prof.counts[3], 2);
        assert_eq!(prof.counts[8 + 2], 2);
        assert_eq!(prof.counts[8 + 5], 0);
        // Tie at count=2: layer 0 expert 3 comes before layer 1 expert 2.
        assert_eq!(prof.ranked_global[0], (0, 3));
        assert_eq!(prof.ranked_global[1], (1, 2));
        // Tie at count=1: layer 0 expert 1 before layer 0 expert 7.
        assert_eq!(prof.ranked_global[2], (0, 1));
        assert_eq!(prof.ranked_global[3], (0, 7));

        let (hdr, recs) = parse_trace_bytes(&raw).unwrap();
        assert_eq!(hdr.model_fingerprint, "3eca3b8f6d7baf21");
        assert_eq!(recs.len(), 5);
    }

    #[test]
    fn rejects_invalid_headers_and_mismatches() {
        assert!(load_argetrc_v1_profile_bytes(&[0u8; 16], 0, 0, "").is_err());
        let mut bad = make_trace(2, 8, "3eca3b8f6d7baf21", &[(1, 0, PHASE_DECODE, &[0])]);
        bad[0] = b'X';
        assert!(load_argetrc_v1_profile_bytes(&bad, 2, 8, "").is_err());
        let mut bad_ver = make_trace(2, 8, "3eca3b8f6d7baf21", &[(1, 0, PHASE_DECODE, &[0])]);
        bad_ver[8] = 2;
        assert!(load_argetrc_v1_profile_bytes(&bad_ver, 2, 8, "").is_err());
        let mut bad_end = make_trace(2, 8, "3eca3b8f6d7baf21", &[(1, 0, PHASE_DECODE, &[0])]);
        bad_end[12] = 9;
        assert!(load_argetrc_v1_profile_bytes(&bad_end, 2, 8, "").is_err());
        let mut bad_sz = make_trace(2, 8, "3eca3b8f6d7baf21", &[(1, 0, PHASE_DECODE, &[0])]);
        bad_sz[16] = 64;
        assert!(load_argetrc_v1_profile_bytes(&bad_sz, 2, 8, "").is_err());

        let ok = make_trace(2, 8, "3eca3b8f6d7baf21", &[(1, 0, PHASE_DECODE, &[0])]);
        assert!(load_argetrc_v1_profile_bytes(&ok, 4, 8, "").is_err());
        assert!(load_argetrc_v1_profile_bytes(&ok, 2, 16, "").is_err());
        assert!(load_argetrc_v1_profile_bytes(&ok, 2, 8, "deadbeef").is_err());
        assert!(load_argetrc_v1_profile_bytes(&ok, 2, 8, "3eca").is_err());

        let no_fp = make_trace(2, 8, "", &[(1, 0, PHASE_DECODE, &[0])]);
        assert!(load_argetrc_v1_profile_bytes(&no_fp, 2, 8, "3eca3b8f").is_err());

        let only_prefill = make_trace(2, 8, "3eca3b8f6d7baf21", &[(0, 0, PHASE_PREFILL, &[0])]);
        assert!(load_argetrc_v1_profile_bytes(&only_prefill, 2, 8, "").is_err());
    }
}
