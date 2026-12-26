//! Bearer API-key authentication middleware with constant-time comparison and fail-closed
//! non-loopback enforcement. Tokens are never logged or echoed in error payloads.

use std::hint::black_box;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use zwaan_core::config::is_loopback_host;

use crate::api::AppState;
use crate::openai_validate::openai_error;
use crate::request_id::typed_json_error;

const MIN_REMOTE_TOKEN_LEN: usize = 16;

/// Constant-time-style byte-slice equality over `0..max(a.len(), b.len())` with no early return.
/// Compares raw bytes directly (no SHA-256 hashing); uses `std::hint::black_box` to inhibit
/// short-circuiting. Note: loop iteration count tracks `max(a.len(), b.len())`.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff: u64 = (a.len() ^ b.len()) as u64;
    for i in 0..max_len {
        let x = black_box(a.get(i).copied().unwrap_or(0));
        let y = black_box(b.get(i).copied().unwrap_or(0));
        diff |= u64::from(black_box(x ^ y));
    }
    black_box(diff) == 0
}

/// Extract a single Bearer token from `Authorization`, matching scheme case-insensitively
/// and rejecting empty tokens or trailing whitespace.
pub fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, token) = raw.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    if token.is_empty() || token.bytes().any(|b| b.is_ascii_whitespace()) {
        return None;
    }
    Some(token)
}

fn unauthorized_response(path: &str, message: &str) -> Response {
    if path.starts_with("/v1/") {
        openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "invalid_api_key",
            None,
            message,
        )
    } else {
        typed_json_error(StatusCode::UNAUTHORIZED, "unauthorized", message)
    }
}

pub async fn api_auth_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let (host, configured_token) = {
        let cfg = state.config.read().await;
        (cfg.host.clone(), cfg.api_token.clone())
    };
    let expected = configured_token
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(ToOwned::to_owned);

    let is_remote = !is_loopback_host(&host);
    if is_remote
        && expected
            .as_ref()
            .is_none_or(|t| t.len() < MIN_REMOTE_TOKEN_LEN)
    {
        state.metrics.record_auth_reject();
        return unauthorized_response(
            req.uri().path(),
            "Remote access requires a configured Bearer token (minimum 16 characters)",
        );
    }

    if let Some(expected_tok) = expected {
        match extract_bearer_token(req.headers()) {
            Some(got) if constant_time_eq(got.as_bytes(), expected_tok.as_bytes()) => {}
            _ => {
                state.metrics.record_auth_reject();
                return unauthorized_response(req.uri().path(), "Missing or invalid Bearer token");
            }
        }
    }
    next.run(req).await
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;

    use super::*;

    #[test]
    fn constant_time_eq_handles_equal_mismatch_and_length_differences() {
        assert!(constant_time_eq(b"", b""));
        assert!(constant_time_eq(b"secret_token_1234", b"secret_token_1234"));
        assert!(!constant_time_eq(
            b"secret_token_1234",
            b"secret_token_1235"
        ));
        assert!(!constant_time_eq(b"secret_token_1234", b"secret_token_123"));
        assert!(!constant_time_eq(b"short", b"much_longer_secret_value"));
        assert!(!constant_time_eq(b"", b"a"));
    }

    #[test]
    fn bearer_parser_accepts_valid_and_rejects_malformed_headers() {
        let mut h = HeaderMap::new();
        assert_eq!(extract_bearer_token(&h), None);

        h.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer tok_abc_123"),
        );
        assert_eq!(extract_bearer_token(&h), Some("tok_abc_123"));

        h.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("bearer tok_lower"),
        );
        assert_eq!(extract_bearer_token(&h), Some("tok_lower"));

        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Basic abc"));
        assert_eq!(extract_bearer_token(&h), None);

        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer "));
        assert_eq!(extract_bearer_token(&h), None);

        h.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer tok extra"),
        );
        assert_eq!(extract_bearer_token(&h), None);
    }
}
