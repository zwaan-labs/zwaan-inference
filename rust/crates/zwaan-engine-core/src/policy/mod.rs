//! Canonical Rust policy modules owned by `zwaan-engine-core`.
//!
//! Linked statically into `libzwaan_native_core` (`staticlib`) and re-exported
//! by `zwaan-core` (`rlib`) so Rust, Python (`ctypes`), and direct C99 callers
//! execute the exact same policy code.

pub mod adaptive_cost;
pub mod admission;
pub mod config_policy;
pub mod ddr_curve;
pub mod ffi;
pub mod host_mem;
pub mod internal_abi;
pub mod memory_estimate;
pub mod zaef_glm;
