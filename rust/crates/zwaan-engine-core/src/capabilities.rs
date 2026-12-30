//! Canonical GGML quantization capability matrix, anti-amplification guards, and
//! `general.file_type` naming owned by `zwaan-engine-core`.
//!
//! Shared directly by `zwaan-core` (`rlib`) and statically linked into
//! `libzwaan_native_core` (`staticlib`). Empirically grounded against pinned
//! GGML 1.2.0 (`1579b02`, `GGML_TYPE_COUNT == 44`).

use std::ffi::{c_char, CStr};
use std::ptr;

use crate::ffi_guard;

/// Canonical `ggml_type` numeric IDs (pinned GGML 1.2.0 `0..=43`).
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q8_1: u32 = 9;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_Q8_K: u32 = 15;
pub const GGML_TYPE_IQ2_XXS: u32 = 16;
pub const GGML_TYPE_IQ2_XS: u32 = 17;
pub const GGML_TYPE_IQ3_XXS: u32 = 18;
pub const GGML_TYPE_IQ1_S: u32 = 19;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ3_S: u32 = 21;
pub const GGML_TYPE_IQ2_S: u32 = 22;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_IQ1_M: u32 = 29;
pub const GGML_TYPE_BF16: u32 = 30;
pub const GGML_TYPE_TQ1_0: u32 = 34;
pub const GGML_TYPE_TQ2_0: u32 = 35;
pub const GGML_TYPE_MXFP4: u32 = 39;
pub const GGML_TYPE_NVFP4: u32 = 40;
pub const GGML_TYPE_Q1_0: u32 = 41;
pub const GGML_TYPE_Q2_0: u32 = 42;
pub const GGML_TYPE_F8_E4M3: u32 = 43;
pub const GGML_TYPE_COUNT: u32 = 44;

/// Human-readable short uppercase name for a `ggml_type` ID (`zwaan-core` display contract).
pub fn ggml_type_name(ttype: u32) -> &'static str {
    match ttype {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_Q4_0 => "Q4_0",
        GGML_TYPE_Q4_1 => "Q4_1",
        GGML_TYPE_Q5_0 => "Q5_0",
        GGML_TYPE_Q5_1 => "Q5_1",
        GGML_TYPE_Q8_0 => "Q8_0",
        GGML_TYPE_Q8_1 => "Q8_1",
        GGML_TYPE_Q2_K => "Q2_K",
        GGML_TYPE_Q3_K => "Q3_K",
        GGML_TYPE_Q4_K => "Q4_K",
        GGML_TYPE_Q5_K => "Q5_K",
        GGML_TYPE_Q6_K => "Q6_K",
        GGML_TYPE_Q8_K => "Q8_K",
        GGML_TYPE_IQ2_XXS => "IQ2_XXS",
        GGML_TYPE_IQ2_XS => "IQ2_XS",
        GGML_TYPE_IQ3_XXS => "IQ3_XXS",
        GGML_TYPE_IQ1_S => "IQ1_S",
        GGML_TYPE_IQ4_NL => "IQ4_NL",
        GGML_TYPE_IQ3_S => "IQ3_S",
        GGML_TYPE_IQ2_S => "IQ2_S",
        GGML_TYPE_IQ4_XS => "IQ4_XS",
        GGML_TYPE_IQ1_M => "IQ1_M",
        GGML_TYPE_BF16 => "BF16",
        GGML_TYPE_MXFP4 => "MXFP4",
        GGML_TYPE_Q1_0 => "Q1_0",
        _ => "OTHER",
    }
}

/// True if upstream `ggml-cpu/repack.cpp` supports `CPU_REPACK` for `ttype` on this ISA class.
pub fn ggml_type_repack_supported(ttype: u32, is_neon_only: bool) -> bool {
    if is_neon_only {
        matches!(
            ttype,
            GGML_TYPE_Q4_0
                | GGML_TYPE_Q8_0
                | GGML_TYPE_Q2_K
                | GGML_TYPE_Q4_K
                | GGML_TYPE_Q5_K
                | GGML_TYPE_Q6_K
                | GGML_TYPE_IQ4_NL
                | GGML_TYPE_MXFP4
                | GGML_TYPE_Q1_0
        )
    } else {
        matches!(
            ttype,
            GGML_TYPE_Q4_0 | GGML_TYPE_Q4_K | GGML_TYPE_Q2_K | GGML_TYPE_IQ4_NL | GGML_TYPE_MXFP4
        )
    }
}

/// True if ARGUS P3 streaming un-repacker supports streaming this repacked quant type to GPU.
pub fn ggml_type_p3_unrepack_supported(ttype: u32) -> bool {
    matches!(ttype, GGML_TYPE_Q4_0 | GGML_TYPE_Q4_K)
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantSupportStatus {
    Unsupported = 0,
    Experimental = 1,
    PolicyGated = 2,
    ImplementedUnverified = 3,
    Verified = 4,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantBackend {
    Cpu = 0,
    CudaSm86 = 1,
}

impl QuantBackend {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::CudaSm86,
            _ => Self::Cpu,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::CudaSm86 => "cuda_sm86",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WeightQuantCapC {
    pub type_id: i32,
    pub name: *const c_char,
    pub family: *const c_char,
    pub block_size: i64,
    pub type_size: usize,
    pub present_in_pinned_ggml: u8,
    pub is_quantized: u8,
    pub cpu_status: u8,
    pub cuda_sm86_status: u8,
    pub cpu_get_rows: u8,
    pub cuda_sm86_get_rows: u8,
    pub has_to_float: u8,
    pub reason: *const c_char,
}

// SAFETY: Every pointer in `WEIGHT_CAPS_C` references a `'static` NUL-terminated literal.
unsafe impl Sync for WeightQuantCapC {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvQuantCapC {
    pub type_id: i32,
    pub name: *const c_char,
    pub status: u8,
    pub requires_flash_attn: u8,
    pub is_lossless_default: u8,
    pub reason: *const c_char,
}

unsafe impl Sync for KvQuantCapC {}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ComputeDtypeCapC {
    pub type_id: i32,
    pub name: *const c_char,
    pub valid_activation_dtype: u8,
    pub forbid_silent_dequant_amplification: u8,
    pub reason: *const c_char,
}

unsafe impl Sync for ComputeDtypeCapC {}

macro_rules! cptr {
    ($s:literal) => {
        concat!($s, "\0").as_ptr().cast::<c_char>()
    };
}

macro_rules! wcap {
    ($id:expr, $name:literal, $fam:literal, $bs:expr, $ts:expr, $pres:expr, $q:expr, $cpu:ident, $cuda:ident, $cgr:expr, $ggr:expr, $tf:expr, $why:literal) => {
        WeightQuantCapC {
            type_id: $id,
            name: cptr!($name),
            family: cptr!($fam),
            block_size: $bs,
            type_size: $ts,
            present_in_pinned_ggml: $pres as u8,
            is_quantized: $q as u8,
            cpu_status: QuantSupportStatus::$cpu as u8,
            cuda_sm86_status: QuantSupportStatus::$cuda as u8,
            cpu_get_rows: $cgr as u8,
            cuda_sm86_get_rows: $ggr as u8,
            has_to_float: $tf as u8,
            reason: cptr!($why),
        }
    };
}

pub const WEIGHT_CAPS_C: [WeightQuantCapC; 44] = [
    wcap!(0, "f32", "dense", 1, 4, true, false, Verified, Verified, true, true, false, "dense FP32 baseline (CPU+SM86 verified; SM86 mm_n8 uses TF32 cuBLAS)"),
    wcap!(1, "f16", "dense", 1, 2, true, false, Verified, Verified, true, true, true, "dense FP16 baseline (CPU+SM86 verified)"),
    wcap!(2, "q4_0", "legacy", 32, 18, true, true, Verified, Verified, true, true, true, "legacy Q4_0 verified (synthetic + real models)"),
    wcap!(3, "q4_1", "legacy", 32, 20, true, true, Verified, Verified, true, true, true, "legacy Q4_1 verified (synthetic + real models)"),
    wcap!(4, "q4_2", "removed", 0, 0, false, false, Unsupported, Unsupported, false, false, false, "removed from pinned GGML"),
    wcap!(5, "q4_3", "removed", 0, 0, false, false, Unsupported, Unsupported, false, false, false, "removed from pinned GGML"),
    wcap!(6, "q5_0", "legacy", 32, 22, true, true, Verified, Verified, true, true, true, "legacy Q5_0 verified (synthetic + real models)"),
    wcap!(7, "q5_1", "legacy", 32, 24, true, true, Verified, Verified, true, true, true, "legacy Q5_1 verified"),
    wcap!(8, "q8_0", "legacy", 32, 34, true, true, Verified, Verified, true, true, true, "legacy Q8_0 verified (CPU/SM86 d=1.91e-06 + real models)"),
    wcap!(9, "q8_1", "internal", 32, 36, true, true, Unsupported, Unsupported, false, false, false, "internal activation dot-product format; no CUDA mul_mat or to_float"),
    wcap!(10, "q2_K", "k-quant", 256, 84, true, true, Verified, Verified, true, true, true, "K-quant Q2_K verified (synthetic + real olmoe)"),
    wcap!(11, "q3_K", "k-quant", 256, 110, true, true, Verified, Verified, true, true, true, "K-quant Q3_K verified (synthetic + real olmoe)"),
    wcap!(12, "q4_K", "k-quant", 256, 144, true, true, Verified, Verified, true, true, true, "K-quant Q4_K verified (synthetic + real models)"),
    wcap!(13, "q5_K", "k-quant", 256, 176, true, true, Verified, Verified, true, true, true, "K-quant Q5_K verified (synthetic + real gemma-4-E4B)"),
    wcap!(14, "q6_K", "k-quant", 256, 210, true, true, Verified, Verified, true, true, true, "K-quant Q6_K verified (synthetic + real models)"),
    wcap!(15, "q8_K", "internal", 256, 292, true, true, Unsupported, Unsupported, false, false, false, "internal activation dot-product format; no to_float or CUDA get_rows"),
    wcap!(16, "iq2_xxs", "i-quant", 256, 66, true, true, ImplementedUnverified, ImplementedUnverified, true, true, true, "kernels execute on CPU+SM86; no imatrix/real model validation locally"),
    wcap!(17, "iq2_xs", "i-quant", 256, 74, true, true, ImplementedUnverified, ImplementedUnverified, true, true, true, "kernels execute on CPU+SM86; no imatrix/real model validation locally"),
    wcap!(18, "iq3_xxs", "i-quant", 256, 98, true, true, Verified, Verified, true, true, true, "I-quant IQ3_XXS synthetic mul_mat/get_rows verified on CPU+SM86"),
    wcap!(19, "iq1_s", "i-quant", 256, 50, true, true, ImplementedUnverified, ImplementedUnverified, true, true, true, "kernels execute on CPU+SM86; no imatrix/real model validation locally"),
    wcap!(20, "iq4_nl", "i-quant", 32, 18, true, true, Verified, Verified, true, true, true, "I-quant IQ4_NL verified (CPU/SM86 d=1.43e-06 + real Qwen4 PLE header)"),
    wcap!(21, "iq3_s", "i-quant", 256, 110, true, true, Verified, Verified, true, true, true, "I-quant IQ3_S synthetic mul_mat/get_rows verified on CPU+SM86"),
    wcap!(22, "iq2_s", "i-quant", 256, 82, true, true, Verified, Verified, true, true, true, "I-quant IQ2_S synthetic mul_mat/get_rows verified on CPU+SM86"),
    wcap!(23, "iq4_xs", "i-quant", 256, 136, true, true, Verified, Verified, true, true, true, "I-quant IQ4_XS synthetic mul_mat/get_rows verified on CPU+SM86"),
    wcap!(24, "i8", "int", 1, 1, true, false, Unsupported, Unsupported, false, false, false, "integer tensor type (not a weight matmul dtype)"),
    wcap!(25, "i16", "int", 1, 2, true, false, Unsupported, Unsupported, false, false, false, "integer tensor type (not a weight matmul dtype)"),
    wcap!(26, "i32", "int", 1, 4, true, false, Unsupported, Unsupported, false, false, false, "integer index/ID tensor type (not a weight matmul dtype)"),
    wcap!(27, "i64", "int", 1, 8, true, false, Unsupported, Unsupported, false, false, false, "integer index/ID tensor type (not a weight matmul dtype)"),
    wcap!(28, "f64", "dense", 1, 8, true, false, Unsupported, Unsupported, false, false, false, "double tensor type (no CUDA mul_mat support)"),
    wcap!(29, "iq1_m", "i-quant", 256, 56, true, true, ImplementedUnverified, ImplementedUnverified, true, true, true, "kernels execute on CPU+SM86; no imatrix/real model validation locally"),
    wcap!(30, "bf16", "dense", 1, 2, true, false, Verified, Verified, true, true, true, "dense BF16 verified (synthetic + real Qwen4/gemma-4/mmproj)"),
    wcap!(31, "q4_0_4_4", "removed", 0, 0, false, false, Unsupported, Unsupported, false, false, false, "removed GGUF type; use Q4_0 with runtime repacking"),
    wcap!(32, "q4_0_4_8", "removed", 0, 0, false, false, Unsupported, Unsupported, false, false, false, "removed GGUF type; use Q4_0 with runtime repacking"),
    wcap!(33, "q4_0_8_8", "removed", 0, 0, false, false, Unsupported, Unsupported, false, false, false, "removed GGUF type; use Q4_0 with runtime repacking"),
    wcap!(34, "tq1_0", "ternary", 256, 54, true, true, Verified, Unsupported, true, false, true, "BitNet ternary TQ1_0: CPU mul_mat+get_rows verified; UNSUPPORTED on SM86 CUDA"),
    wcap!(35, "tq2_0", "ternary", 256, 66, true, true, Verified, Unsupported, true, false, true, "BitNet ternary TQ2_0: CPU mul_mat+get_rows verified; UNSUPPORTED on SM86 CUDA"),
    wcap!(36, "iq4_nl_4_4", "removed", 0, 0, false, false, Unsupported, Unsupported, false, false, false, "removed GGUF type; use IQ4_NL with runtime repacking"),
    wcap!(37, "iq4_nl_4_8", "removed", 0, 0, false, false, Unsupported, Unsupported, false, false, false, "removed GGUF type; use IQ4_NL with runtime repacking"),
    wcap!(38, "iq4_nl_8_8", "removed", 0, 0, false, false, Unsupported, Unsupported, false, false, false, "removed GGUF type; use IQ4_NL with runtime repacking"),
    wcap!(39, "mxfp4", "microscaling", 32, 17, true, true, Verified, Verified, true, true, true, "MXFP4 synthetic mul_mat(N=1/8)+get_rows verified CPU+SM86 (d=9.54e-07); no real MXFP4 model locally; mul_mat_id unprobed"),
    wcap!(40, "nvfp4", "microscaling", 64, 36, true, true, Unsupported, Unsupported, true, false, true, "ggml_needs_scale=true: plain ggml_mul_mat aborts (requires ggml_mul_mat_ext + scale tensor); SM86 lacks get_rows"),
    wcap!(41, "q1_0", "ternary", 128, 18, true, true, ImplementedUnverified, ImplementedUnverified, true, true, true, "synthetic mul_mat+get_rows execute CPU+SM86 (d<=1.91e-06); no real model validation locally"),
    wcap!(42, "q2_0", "ternary", 64, 18, true, true, ImplementedUnverified, ImplementedUnverified, true, true, true, "synthetic mul_mat+get_rows execute CPU+SM86 (d<=3.81e-06); no real model validation locally"),
    wcap!(43, "f8_e4m3", "fp8", 1, 1, true, false, Unsupported, Unsupported, true, true, true, "ggml_needs_scale=true: plain ggml_mul_mat aborts (requires ggml_mul_mat_ext + scale tensor); SM86 lacks FP8 MMA"),
];

pub const KV_CAPS_C: [KvQuantCapC; 4] = [
    KvQuantCapC {
        type_id: 1,
        name: cptr!("f16"),
        status: QuantSupportStatus::Verified as u8,
        requires_flash_attn: 0,
        is_lossless_default: 1,
        reason: cptr!("lossless default KV cache dtype"),
    },
    KvQuantCapC {
        type_id: 8,
        name: cptr!("q8_0"),
        status: QuantSupportStatus::PolicyGated as u8,
        requires_flash_attn: 0,
        is_lossless_default: 0,
        reason: cptr!("policy-gated KV quantization (enable via allow_q8_0)"),
    },
    KvQuantCapC {
        type_id: 2,
        name: cptr!("q4_0"),
        status: QuantSupportStatus::Experimental as u8,
        requires_flash_attn: 1,
        is_lossless_default: 0,
        reason: cptr!(
            "experimental opt-in only (requires allow_q4_0_experimental and flash_attn=true)"
        ),
    },
    KvQuantCapC {
        type_id: 0,
        name: cptr!("f32"),
        status: QuantSupportStatus::PolicyGated as u8,
        requires_flash_attn: 0,
        is_lossless_default: 0,
        reason: cptr!("allowed only when flash_attn=false (rejected by FlashAttention kernels)"),
    },
];

pub const COMPUTE_CAPS_C: [ComputeDtypeCapC; 3] = [
    ComputeDtypeCapC {
        type_id: 0,
        name: cptr!("f32"),
        valid_activation_dtype: 1,
        forbid_silent_dequant_amplification: 1,
        reason: cptr!("canonical FP32 activation/accumulation compute dtype"),
    },
    ComputeDtypeCapC {
        type_id: 1,
        name: cptr!("f16"),
        valid_activation_dtype: 1,
        forbid_silent_dequant_amplification: 1,
        reason: cptr!("FP16 compute dtype; silent dequantization of quantized weights into F16 RAM/VRAM is forbidden"),
    },
    ComputeDtypeCapC {
        type_id: 30,
        name: cptr!("bf16"),
        valid_activation_dtype: 1,
        forbid_silent_dequant_amplification: 1,
        reason: cptr!("BF16 compute dtype; silent dequantization of quantized weights into BF16 RAM/VRAM is forbidden"),
    },
];

pub fn gguf_file_type_name(file_type: u32) -> &'static str {
    match file_type {
        0 => "ALL_F32",
        1 => "MOSTLY_F16",
        2 => "MOSTLY_Q4_0",
        3 => "MOSTLY_Q4_1",
        7 => "MOSTLY_Q8_0",
        8 => "MOSTLY_Q5_0",
        9 => "MOSTLY_Q5_1",
        10 => "MOSTLY_Q2_K",
        11 => "MOSTLY_Q3_K_S",
        12 => "MOSTLY_Q3_K_M",
        13 => "MOSTLY_Q3_K_L",
        14 => "MOSTLY_Q4_K_S",
        15 => "MOSTLY_Q4_K_M",
        16 => "MOSTLY_Q5_K_S",
        17 => "MOSTLY_Q5_K_M",
        18 => "MOSTLY_Q6_K",
        19 => "MOSTLY_IQ2_XXS",
        20 => "MOSTLY_IQ2_XS",
        21 => "MOSTLY_Q2_K_S",
        22 => "MOSTLY_IQ3_XS",
        23 => "MOSTLY_IQ3_XXS",
        24 => "MOSTLY_IQ1_S",
        25 => "MOSTLY_IQ4_NL",
        26 => "MOSTLY_IQ3_S",
        27 => "MOSTLY_IQ3_M",
        28 => "MOSTLY_IQ2_S",
        29 => "MOSTLY_IQ2_M",
        30 => "MOSTLY_IQ4_XS",
        31 => "MOSTLY_IQ1_M",
        32 => "MOSTLY_BF16",
        36 => "MOSTLY_TQ1_0",
        37 => "MOSTLY_TQ2_0",
        38 => "MOSTLY_MXFP4_MOE",
        39 => "MOSTLY_NVFP4",
        40 => "MOSTLY_Q1_0",
        41 => "MOSTLY_Q2_0",
        42 => "MOSTLY_F8_E4M3",
        1024 => "GUESSED",
        _ => "UNKNOWN",
    }
}

#[inline]
fn c_str_to_str(p: *const c_char) -> &'static str {
    // SAFETY: Internal static table entries are valid UTF-8 NUL-terminated static literals.
    unsafe { CStr::from_ptr(p).to_str().unwrap_or("") }
}

#[inline]
fn status_allows_weight(st: u8) -> bool {
    st == QuantSupportStatus::Verified as u8
        || st == QuantSupportStatus::ImplementedUnverified as u8
}

#[inline]
fn is_dense_float_type(tid: i32) -> bool {
    tid == 0 || tid == 1 || tid == 30
}

#[inline]
fn bits_per_weight(cap: &WeightQuantCapC) -> f64 {
    if cap.block_size <= 0 || cap.type_size == 0 {
        0.0
    } else {
        (cap.type_size as f64 * 8.0) / cap.block_size as f64
    }
}

pub fn weight_dequant_amplification_ratio(weight_type_id: i32, target_dense_type_id: i32) -> f64 {
    if weight_type_id < 0
        || (weight_type_id as usize) >= WEIGHT_CAPS_C.len()
        || target_dense_type_id < 0
        || (target_dense_type_id as usize) >= WEIGHT_CAPS_C.len()
        || !is_dense_float_type(target_dense_type_id)
    {
        return 0.0;
    }
    let wb = bits_per_weight(&WEIGHT_CAPS_C[weight_type_id as usize]);
    let db = bits_per_weight(&WEIGHT_CAPS_C[target_dense_type_id as usize]);
    if wb <= 0.0 || db <= 0.0 {
        0.0
    } else {
        db / wb
    }
}

fn write_reason(buf: *mut c_char, cap: usize, msg: &str) {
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

pub fn validate_weight_quant(
    ggml_type_id: i32,
    backend: QuantBackend,
    require_get_rows: bool,
) -> (bool, u8, bool, String) {
    if ggml_type_id < 0 || (ggml_type_id as usize) >= WEIGHT_CAPS_C.len() {
        return (
            false,
            QuantSupportStatus::Unsupported as u8,
            false,
            format!("unknown ggml_type_id={ggml_type_id} (outside pinned GGML 0..43)"),
        );
    }
    let cap = &WEIGHT_CAPS_C[ggml_type_id as usize];
    let st = match backend {
        QuantBackend::CudaSm86 => cap.cuda_sm86_status,
        QuantBackend::Cpu => cap.cpu_status,
    };
    if !status_allows_weight(st) {
        return (
            false,
            st,
            false,
            format!(
                "weight dtype '{}' unsupported on {}: {}",
                c_str_to_str(cap.name),
                backend.as_str(),
                c_str_to_str(cap.reason)
            ),
        );
    }
    if require_get_rows {
        let has_gr = match backend {
            QuantBackend::CudaSm86 => cap.cuda_sm86_get_rows != 0,
            QuantBackend::Cpu => cap.cpu_get_rows != 0,
        };
        if !has_gr {
            return (
                false,
                QuantSupportStatus::Unsupported as u8,
                false,
                format!(
                    "weight dtype '{}' lacks get_rows support on {}",
                    c_str_to_str(cap.name),
                    backend.as_str()
                ),
            );
        }
    }
    (true, st, false, c_str_to_str(cap.reason).to_string())
}

pub fn validate_kv_quant(
    ggml_type_id: i32,
    allow_q8_0: bool,
    allow_q4_0_exp: bool,
    flash_attn: bool,
    allow_f32_non_fa: bool,
) -> (bool, u8, bool, String) {
    let Some(cap) = KV_CAPS_C.iter().find(|c| c.type_id == ggml_type_id) else {
        return (
            false,
            QuantSupportStatus::Unsupported as u8,
            false,
            format!(
                "KV cache dtype id={ggml_type_id} is unsupported (fail-closed; allowed set: F16 default, Q8_0 policy-gated, Q4_0 experimental opt-in, F32 non-FA)"
            ),
        );
    };
    match cap.type_id {
        1 => (
            true,
            QuantSupportStatus::Verified as u8,
            false,
            c_str_to_str(cap.reason).to_string(),
        ),
        8 => {
            if !allow_q8_0 {
                (
                    false,
                    QuantSupportStatus::PolicyGated as u8,
                    false,
                    "KV cache Q8_0 is policy-gated; pass allow_q8_0=true to opt in".into(),
                )
            } else {
                (
                    true,
                    QuantSupportStatus::PolicyGated as u8,
                    false,
                    c_str_to_str(cap.reason).to_string(),
                )
            }
        }
        2 => {
            if !allow_q4_0_exp {
                (
                    false,
                    QuantSupportStatus::Experimental as u8,
                    false,
                    "KV cache Q4_0 is experimental opt-in only; pass allow_q4_0_experimental=true"
                        .into(),
                )
            } else if !flash_attn {
                (
                    false,
                    QuantSupportStatus::Unsupported as u8,
                    false,
                    "KV cache Q4_0 requires flash_attn=true".into(),
                )
            } else {
                (
                    true,
                    QuantSupportStatus::Experimental as u8,
                    false,
                    c_str_to_str(cap.reason).to_string(),
                )
            }
        }
        0 => {
            if flash_attn || !allow_f32_non_fa {
                (
                    false,
                    QuantSupportStatus::PolicyGated as u8,
                    false,
                    "KV cache F32 is disallowed when flash_attn=true or allow_f32_non_fa=false"
                        .into(),
                )
            } else {
                (
                    true,
                    QuantSupportStatus::PolicyGated as u8,
                    false,
                    c_str_to_str(cap.reason).to_string(),
                )
            }
        }
        _ => (
            false,
            QuantSupportStatus::Unsupported as u8,
            false,
            c_str_to_str(cap.reason).to_string(),
        ),
    }
}

pub fn validate_compute_dtype(
    weight_type_id: i32,
    compute_type_id: i32,
    backend: QuantBackend,
    allow_explicit_dequant_override: bool,
) -> (bool, u8, bool, String) {
    if weight_type_id < 0 || (weight_type_id as usize) >= WEIGHT_CAPS_C.len() {
        return (
            false,
            QuantSupportStatus::Unsupported as u8,
            true,
            format!("unknown weight ggml_type_id={weight_type_id}; refusing silent dequantization"),
        );
    }
    let wcap = &WEIGHT_CAPS_C[weight_type_id as usize];
    if weight_type_id == compute_type_id {
        return validate_weight_quant(weight_type_id, backend, false);
    }
    let Some(ccap) = COMPUTE_CAPS_C.iter().find(|c| c.type_id == compute_type_id) else {
        return (
            false,
            QuantSupportStatus::Unsupported as u8,
            false,
            format!(
                "invalid compute dtype id={compute_type_id} (expected native weight dtype or F32/F16/BF16)"
            ),
        );
    };
    if ccap.valid_activation_dtype == 0 {
        return (
            false,
            QuantSupportStatus::Unsupported as u8,
            false,
            format!(
                "invalid compute dtype id={compute_type_id} (expected native weight dtype or F32/F16/BF16)"
            ),
        );
    }
    let (allowed, status, _, wreason) = validate_weight_quant(weight_type_id, backend, false);
    if !allowed {
        return (
            false,
            QuantSupportStatus::Unsupported as u8,
            true,
            format!(
                "anti-amplification guard: refused dequantizing unsupported weight dtype '{}' on {} into '{}' ({wreason})",
                c_str_to_str(wcap.name),
                backend.as_str(),
                c_str_to_str(ccap.name)
            ),
        );
    }
    let ratio = weight_dequant_amplification_ratio(weight_type_id, compute_type_id);
    if !allow_explicit_dequant_override && ratio > 1.0 + 1e-9 {
        return (
            false,
            QuantSupportStatus::PolicyGated as u8,
            true,
            format!(
                "anti-amplification guard: refused silent dequant/upcast of '{}' into '{}' ({ratio:.2}x RAM/VRAM expansion)",
                c_str_to_str(wcap.name),
                c_str_to_str(ccap.name)
            ),
        );
    }
    if wcap.is_quantized != 0 && wcap.has_to_float == 0 {
        return (
            false,
            QuantSupportStatus::Unsupported as u8,
            true,
            format!(
                "anti-amplification guard: weight dtype '{}' has no to_float dequantizer",
                c_str_to_str(wcap.name)
            ),
        );
    }
    (
        true,
        status,
        false,
        "explicit compute dtype conversion authorized".into(),
    )
}

/// # Safety
/// `out_count` may be null or writable.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_quant_weight_caps(
    out_count: *mut usize,
) -> *const WeightQuantCapC {
    ffi_guard(ptr::null(), || {
        if !out_count.is_null() {
            *out_count = WEIGHT_CAPS_C.len();
        }
        WEIGHT_CAPS_C.as_ptr()
    })
}

/// # Safety
/// `out_count` may be null or writable.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_quant_kv_caps(out_count: *mut usize) -> *const KvQuantCapC {
    ffi_guard(ptr::null(), || {
        if !out_count.is_null() {
            *out_count = KV_CAPS_C.len();
        }
        KV_CAPS_C.as_ptr()
    })
}

/// # Safety
/// `out_count` may be null or writable.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_quant_compute_caps(
    out_count: *mut usize,
) -> *const ComputeDtypeCapC {
    ffi_guard(ptr::null(), || {
        if !out_count.is_null() {
            *out_count = COMPUTE_CAPS_C.len();
        }
        COMPUTE_CAPS_C.as_ptr()
    })
}

/// # Safety
/// Output pointers may be null or valid writable pointers matching `reason_cap`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_quant_validate_weight(
    type_id: i32,
    backend: u8,
    require_get_rows: u8,
    out_status: *mut u8,
    out_blocked: *mut u8,
    reason_buf: *mut c_char,
    reason_cap: usize,
) -> u8 {
    ffi_guard(0, || {
        let (ok, st, blk, why) = validate_weight_quant(
            type_id,
            QuantBackend::from_u8(backend),
            require_get_rows != 0,
        );
        if !out_status.is_null() {
            *out_status = st;
        }
        if !out_blocked.is_null() {
            *out_blocked = u8::from(blk);
        }
        write_reason(reason_buf, reason_cap, &why);
        u8::from(ok)
    })
}

/// # Safety
/// Output pointers may be null or valid writable pointers matching `reason_cap`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zwaan_ec_quant_validate_kv(
    type_id: i32,
    allow_q8_0: u8,
    allow_q4_0_exp: u8,
    flash_attn: u8,
    allow_f32_non_fa: u8,
    out_status: *mut u8,
    out_blocked: *mut u8,
    reason_buf: *mut c_char,
    reason_cap: usize,
) -> u8 {
    ffi_guard(0, || {
        let (ok, st, blk, why) = validate_kv_quant(
            type_id,
            allow_q8_0 != 0,
            allow_q4_0_exp != 0,
            flash_attn != 0,
            allow_f32_non_fa != 0,
        );
        if !out_status.is_null() {
            *out_status = st;
        }
        if !out_blocked.is_null() {
            *out_blocked = u8::from(blk);
        }
        write_reason(reason_buf, reason_cap, &why);
        u8::from(ok)
    })
}

#[no_mangle]
pub extern "C" fn zwaan_ec_quant_amplification_ratio(
    weight_type_id: i32,
    target_dense_type_id: i32,
) -> f64 {
    ffi_guard(0.0, || {
        weight_dequant_amplification_ratio(weight_type_id, target_dense_type_id)
    })
}

/// # Safety
/// Output pointers may be null or valid writable pointers matching `reason_cap`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zwaan_ec_quant_validate_compute(
    weight_type_id: i32,
    compute_type_id: i32,
    backend: u8,
    allow_override: u8,
    out_status: *mut u8,
    out_blocked: *mut u8,
    reason_buf: *mut c_char,
    reason_cap: usize,
) -> u8 {
    ffi_guard(0, || {
        let (ok, st, blk, why) = validate_compute_dtype(
            weight_type_id,
            compute_type_id,
            QuantBackend::from_u8(backend),
            allow_override != 0,
        );
        if !out_status.is_null() {
            *out_status = st;
        }
        if !out_blocked.is_null() {
            *out_blocked = u8::from(blk);
        }
        write_reason(reason_buf, reason_cap, &why);
        u8::from(ok)
    })
}

#[no_mangle]
pub extern "C" fn zwaan_ec_quant_gguf_file_type_name(file_type: u32) -> *const c_char {
    ffi_guard(cptr!("UNKNOWN"), || match file_type {
        0 => cptr!("ALL_F32"),
        1 => cptr!("MOSTLY_F16"),
        2 => cptr!("MOSTLY_Q4_0"),
        3 => cptr!("MOSTLY_Q4_1"),
        7 => cptr!("MOSTLY_Q8_0"),
        8 => cptr!("MOSTLY_Q5_0"),
        9 => cptr!("MOSTLY_Q5_1"),
        10 => cptr!("MOSTLY_Q2_K"),
        11 => cptr!("MOSTLY_Q3_K_S"),
        12 => cptr!("MOSTLY_Q3_K_M"),
        13 => cptr!("MOSTLY_Q3_K_L"),
        14 => cptr!("MOSTLY_Q4_K_S"),
        15 => cptr!("MOSTLY_Q4_K_M"),
        16 => cptr!("MOSTLY_Q5_K_S"),
        17 => cptr!("MOSTLY_Q5_K_M"),
        18 => cptr!("MOSTLY_Q6_K"),
        19 => cptr!("MOSTLY_IQ2_XXS"),
        20 => cptr!("MOSTLY_IQ2_XS"),
        21 => cptr!("MOSTLY_Q2_K_S"),
        22 => cptr!("MOSTLY_IQ3_XS"),
        23 => cptr!("MOSTLY_IQ3_XXS"),
        24 => cptr!("MOSTLY_IQ1_S"),
        25 => cptr!("MOSTLY_IQ4_NL"),
        26 => cptr!("MOSTLY_IQ3_S"),
        27 => cptr!("MOSTLY_IQ3_M"),
        28 => cptr!("MOSTLY_IQ2_S"),
        29 => cptr!("MOSTLY_IQ2_M"),
        30 => cptr!("MOSTLY_IQ4_XS"),
        31 => cptr!("MOSTLY_IQ1_M"),
        32 => cptr!("MOSTLY_BF16"),
        36 => cptr!("MOSTLY_TQ1_0"),
        37 => cptr!("MOSTLY_TQ2_0"),
        38 => cptr!("MOSTLY_MXFP4_MOE"),
        39 => cptr!("MOSTLY_NVFP4"),
        40 => cptr!("MOSTLY_Q1_0"),
        41 => cptr!("MOSTLY_Q2_0"),
        42 => cptr!("MOSTLY_F8_E4M3"),
        1024 => cptr!("GUESSED"),
        _ => cptr!("UNKNOWN"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_caps_cover_all_44_ggml_types_in_order() {
        assert_eq!(WEIGHT_CAPS_C.len(), GGML_TYPE_COUNT as usize);
        for (idx, cap) in WEIGHT_CAPS_C.iter().enumerate() {
            assert_eq!(cap.type_id, idx as i32);
            assert!(!c_str_to_str(cap.name).is_empty());
        }
        assert!(validate_weight_quant(34, QuantBackend::Cpu, true).0);
        assert!(!validate_weight_quant(34, QuantBackend::CudaSm86, false).0);
        assert!(!validate_weight_quant(40, QuantBackend::CudaSm86, false).0);
        assert!(!validate_weight_quant(43, QuantBackend::Cpu, false).0);
        assert!(!validate_weight_quant(999, QuantBackend::Cpu, false).0);
    }

    #[test]
    fn kv_policy_and_anti_amplification_match_contract() {
        assert!(validate_kv_quant(1, false, false, true, true).0);
        assert!(!validate_kv_quant(8, false, false, true, true).0);
        assert!(validate_kv_quant(8, true, false, true, true).0);
        assert!(!validate_kv_quant(2, false, false, true, true).0);
        assert!(validate_kv_quant(2, false, true, true, true).0);
        assert!(!validate_kv_quant(2, false, true, false, true).0);
        assert!(validate_kv_quant(0, false, false, false, true).0);

        let ratio = weight_dequant_amplification_ratio(2, 1);
        assert!((ratio - (16.0 / 4.5)).abs() < 1e-6);
        let (ok, st, blk, why) = validate_compute_dtype(2, 1, QuantBackend::CudaSm86, false);
        assert!(!ok && st == QuantSupportStatus::PolicyGated as u8 && blk);
        assert!(why.contains("RAM/VRAM expansion"), "{why}");
        assert!(validate_compute_dtype(2, 1, QuantBackend::CudaSm86, true).0);
        assert!(!validate_compute_dtype(34, 0, QuantBackend::CudaSm86, true).0);
    }

    #[test]
    fn file_type_names_match_ffi_surface() {
        assert_eq!(gguf_file_type_name(15), "MOSTLY_Q4_K_M");
        assert_eq!(gguf_file_type_name(32), "MOSTLY_BF16");
        assert_eq!(gguf_file_type_name(1024), "GUESSED");
        assert_eq!(gguf_file_type_name(99), "UNKNOWN");
        let p = zwaan_ec_quant_gguf_file_type_name(15);
        assert_eq!(c_str_to_str(p), "MOSTLY_Q4_K_M");
    }
}
