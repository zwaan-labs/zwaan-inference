#![deny(clippy::undocumented_unsafe_blocks)]

pub mod adaptive_control;
pub mod calibration;
pub mod capabilities;
pub mod command;
pub mod config;
pub mod distributed;
pub mod engine;
pub mod error;
pub mod ext_ffi;
pub mod gguf;
mod gguf_reader;
pub mod hw_discovery;
pub mod lora;
pub mod model_registry;
pub mod npz;
pub mod p3_profiles;
pub mod planner;
pub mod policy;
pub mod safety_floor;
pub mod scheduler;
pub mod telemetry;
pub mod vram_planner;

pub use error::{Result, ZwaanError};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
