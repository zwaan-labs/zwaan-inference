//! Canonical speculative decoding policy, prompt-lookup n-gram matching,
//! DFlash2 header validation, and Viterbi DP path walk.
//!
//! Linked statically into `libzwaan_native_core` (`zwaan_ec_spec_*`) and
//! forwarded to `libzwaan_native_ext` via `zwaan_internal_spec_*`.

pub mod controller;
pub mod dflash2;
pub mod ffi;
pub mod ngram;

pub const ZWAAN_SPEC_MODE_OFF: u32 = 0;
pub const ZWAAN_SPEC_MODE_AUTO: u32 = 1;
pub const ZWAAN_SPEC_MODE_FORCE: u32 = 2;

pub const ZWAAN_SPEC_METHOD_NONE: u8 = 0;
pub const ZWAAN_SPEC_METHOD_NGRAM: u8 = 1;
pub const ZWAAN_SPEC_METHOD_NATIVE_MTP: u8 = 2;
pub const ZWAAN_SPEC_METHOD_EAGLE3: u8 = 3;
pub const ZWAAN_SPEC_METHOD_GEMMA4_ASSISTANT: u8 = 4;
pub const ZWAAN_SPEC_METHOD_DFLASH2: u8 = 5;

pub const ZWAAN_SPEC_DEVICE_CPU: u8 = 0;
pub const ZWAAN_SPEC_DEVICE_GPU: u8 = 1;
pub const ZWAAN_SPEC_DEVICE_MATCH_TARGET: u8 = 2;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecStatus {
    Ok = 0,
    InvalidArgument = 1,
    Unsupported = 2,
    AdmissionRejected = 3,
    OutOfMemory = 4,
    InternalError = 5,
}
