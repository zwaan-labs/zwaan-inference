//! Canonical Rust policy modules (R0–R2).
//!
//! Pure, deterministic policy, budgeting, dispatch, and autotune logic owned by
//! `zwaan-engine-core` (re-exported here) and `zwaan-core`. Execution engines
//! (C++/CUDA/GGML) execute the exact same Rust policy code via staticlib link.

pub use zwaan_engine_core::policy::{
    adaptive_cost, admission, config_policy, internal_abi, memory_estimate, zaef_glm,
};

pub mod autotune;
pub mod engram_budget;
pub mod kernel_dispatch;
