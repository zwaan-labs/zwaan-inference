//! Request body size limit middleware and typed JSON body parsing helpers.

use axum::body::{to_bytes, Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use serde_json::Value;

use crate::api::AppState;
use crate::openai_validate::openai_error;
use crate::request_id::typed_json_error;

pub const DEFAULT_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const DEFAULT_MAX_TOKENS_LIMIT: u32 = 32_768;

fn payload_too_large_response(path: &str, max_bytes: usize) -> Response {
    let msg = format!("Request body exceeds maximum allowed size of {max_bytes} bytes");
    if path.starts_with("/v1/") {
        openai_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "request_body_too_large",
            None,
            msg,
        )
    } else {
        typed_json_error(StatusCode::PAYLOAD_TOO_LARGE, "request_body_too_large", msg)
    }
}

/// Enforce `state.max_body_bytes` on payload-bearing HTTP methods for both declared
/// `Content-Length` and streaming/chunked transfer-encoded bodies.
pub async fn body_limit_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if !matches!(*req.method(), Method::POST | Method::PUT | Method::PATCH) {
        return next.run(req).await;
    }
    let max_bytes = state.max_body_bytes;
    let path = req.uri().path().to_string();

    if let Some(cl) = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        if cl > max_bytes {
            state.metrics.record_too_large();
            return payload_too_large_response(&path, max_bytes);
        }
    }

    let (parts, body) = req.into_parts();
    match to_bytes(body, max_bytes).await {
        Ok(bytes) => {
            let rebuilt = Request::from_parts(parts, Body::from(bytes));
            next.run(rebuilt).await
        }
        Err(_) => {
            state.metrics.record_too_large();
            payload_too_large_response(&path, max_bytes)
        }
    }
}

pub fn parse_json_value(bytes: &Bytes, is_v1: bool) -> Result<Value, Response> {
    serde_json::from_slice::<Value>(bytes).map_err(|e| {
        let msg = format!("Malformed JSON request body: {e}");
        if is_v1 {
            openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_json",
                None,
                msg,
            )
        } else {
            typed_json_error(StatusCode::BAD_REQUEST, "invalid_json", msg)
        }
    })
}
