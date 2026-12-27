//! Unique HTTP request ID validation, generation, propagation, and task-local tracing context.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header::HeaderName, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use tracing::Instrument;

pub const X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
const MAX_REQUEST_ID_LEN: usize = 128;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);
static BOOT_TAG: OnceLock<u64> = OnceLock::new();

tokio::task_local! {
    static CURRENT_REQUEST_ID: String;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRequestId(pub String);

fn boot_tag() -> u64 {
    *BOOT_TAG.get_or_init(|| {
        let mut bytes = [0u8; 8];
        #[cfg(unix)]
        {
            use std::io::Read;
            if std::fs::File::open("/dev/urandom")
                .and_then(|mut f| f.read_exact(&mut bytes))
                .is_ok()
            {
                return u64::from_le_bytes(bytes);
            }
        }
        #[cfg(windows)]
        {
            #[link(name = "bcrypt")]
            extern "system" {
                fn BCryptGenRandom(
                    alg: *mut std::ffi::c_void,
                    buffer: *mut u8,
                    count: u32,
                    flags: u32,
                ) -> i32;
            }
            const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
            // SAFETY: `bytes` is a valid stack buffer writable for `bytes.len()` bytes and `BCRYPT_USE_SYSTEM_PREFERRED_RNG` allows a null algorithm handle.
            let status = unsafe {
                BCryptGenRandom(
                    std::ptr::null_mut(),
                    bytes.as_mut_ptr(),
                    bytes.len() as u32,
                    BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                )
            };
            if status == 0 {
                return u64::from_le_bytes(bytes);
            }
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        now ^ ((std::process::id() as u64) << 32) ^ 0x9E37_79B9_7F4A_7C15
    })
}

/// Strictly allow safe, single-line header/log identifiers (`[A-Za-z0-9._:-]`, 1..=128 bytes).
pub fn is_valid_request_id(raw: &str) -> bool {
    let len = raw.len();
    len > 0
        && len <= MAX_REQUEST_ID_LEN
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

pub fn generate_request_id() -> String {
    let seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tag = boot_tag() as u32;
    format!("req-{tag:08x}-{seq:06x}")
}

pub fn current_request_id() -> Option<String> {
    CURRENT_REQUEST_ID.try_with(Clone::clone).ok()
}

/// Typed JSON error response for `/api/*` and daemon control endpoints (includes `request_id`).
pub fn typed_json_error(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    let req_id = current_request_id();
    let mut body = json!({
        "error": code,
        "message": message.into(),
    });
    if let Some(id) = req_id {
        if let Some(obj) = body.as_object_mut() {
            obj.insert("request_id".into(), json!(id));
        }
    }
    (status, Json(body)).into_response()
}

/// Outermost HTTP middleware honoring safe incoming `X-Request-Id` or generating a unique ID,
/// binding a structured tracing span, exposing the ID via task-local, and setting the header on
/// every response (including auth/limit/error responses).
pub async fn request_id_middleware(mut req: Request<Body>, next: Next) -> Response {
    let id = req
        .headers()
        .get(&X_REQUEST_ID)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| is_valid_request_id(s))
        .map(ToOwned::to_owned)
        .unwrap_or_else(generate_request_id);

    req.extensions_mut().insert(HttpRequestId(id.clone()));

    let span = tracing::info_span!(
        "http_request",
        request_id = %id,
        method = %req.method(),
        path = %req.uri().path(),
    );

    let mut resp = CURRENT_REQUEST_ID
        .scope(id.clone(), next.run(req).instrument(span))
        .await;

    if let Ok(hv) = HeaderValue::from_str(&id) {
        resp.headers_mut().insert(X_REQUEST_ID, hv);
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_safe_request_ids_and_rejects_injection() {
        assert!(is_valid_request_id("req-abc_123.45:6"));
        assert!(!is_valid_request_id(""));
        assert!(!is_valid_request_id("bad\r\nheader"));
        assert!(!is_valid_request_id("has space"));
        assert!(!is_valid_request_id(&"a".repeat(MAX_REQUEST_ID_LEN + 1)));
    }

    #[test]
    fn generates_unique_monotonic_ids() {
        let a = generate_request_id();
        let b = generate_request_id();
        assert_ne!(a, b);
        assert!(is_valid_request_id(&a));
        assert!(is_valid_request_id(&b));
    }
}
