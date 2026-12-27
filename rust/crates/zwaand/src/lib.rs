#![deny(clippy::undocumented_unsafe_blocks)]

pub mod api;
mod api_models;
mod api_ops;
pub mod auth;
pub mod body_limit;
pub mod cache;
pub mod chat_proxy;
pub mod inprocess;
mod inprocess_embeddings;
pub mod inprocess_http;
pub mod inprocess_plan;
pub mod lock;
pub mod metrics;
pub mod openai;
pub mod openai_validate;
pub mod request_id;
pub mod supervisor;

pub use api::{build_router, AppState, DaemonOptions};
