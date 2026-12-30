//! Canonical Rust policy modules (R0–R1).
//!
//! Pure, deterministic policy, budgeting, dispatch, and autotune logic owned by
//! `zwaan-core`. Execution engines (C++/CUDA/GGML) consume resolved policies
//! rather than duplicating these rules.

pub mod autotune;
pub mod engram_budget;
pub mod kernel_dispatch;
