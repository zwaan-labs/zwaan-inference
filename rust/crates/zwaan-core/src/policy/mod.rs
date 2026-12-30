//! Canonical Rust policy modules (R0–R1).
//!
//! Pure, deterministic policy, budgeting, dispatch, and autotune logic owned by
//! `zwaan-core`. Execution engines (C++/CUDA/GGML) consume resolved policies
//! rather than duplicating these rules.

pub mod adaptive_cost;
pub mod admission;
pub mod autotune;
pub mod config_policy;
pub mod engram_budget;
pub mod internal_abi;
pub mod kernel_dispatch;
pub mod memory_estimate;
pub mod zaef_glm;
