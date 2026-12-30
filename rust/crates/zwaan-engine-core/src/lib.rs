//! Canonical, zero-default-dependency Rust engine core linked statically into
//! `libzwaan_native_core` (`staticlib`) and reused directly by `zwaan-core` (`rlib`).
//!
//! All `extern "C"` entrypoints are strictly internal to `libzwaan_native_core`
//! (never exported from the frozen public C99 ABI v1 `libzwaan_native_engine`
//! or extension `libzwaan_native_ext`) and are guarded against panics unwinding
//! across FFI.

use std::panic::{catch_unwind, AssertUnwindSafe};

pub mod capabilities;
pub mod chat_template;
pub mod gguf;
pub mod policy;
pub mod replay_trace;
pub mod safetensors;
pub mod sampling;
pub mod sampling_ffi;
pub mod sha256;
pub mod spec_policy;
pub mod stream_filter;
pub mod tokenizer;

pub const ZWAAN_EC_ABI_VERSION: u32 = 1;

/// Prevent Rust panics from unwinding across the `extern "C"` FFI boundary.
#[inline]
pub(crate) fn ffi_guard<T, F>(fallback: T, f: F) -> T
where
    F: FnOnce() -> T,
{
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// Internal staticlib handshake returning the internal engine-core ABI version.
#[no_mangle]
pub extern "C" fn zwaan_ec_abi_version() -> u32 {
    ffi_guard(0, || ZWAAN_EC_ABI_VERSION)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_is_one() {
        assert_eq!(zwaan_ec_abi_version(), 1);
    }

    #[test]
    fn ffi_guard_catches_panic_and_returns_fallback() {
        let got = ffi_guard(42u32, || panic!("synthetic panic"));
        assert_eq!(got, 42);
    }
}
