//! OpenAI-compatible `/v1/embeddings` handler backed by optional `zwaan_core::ext_ffi::EncodeContext`.

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use tokio::sync::OwnedSemaphorePermit;

use crate::api::AppState;
use crate::inprocess::InProcessRuntime;
use crate::openai_validate::openai_error;

pub(crate) fn parse_embedding_inputs(val: Option<&Value>) -> Result<Vec<String>, String> {
    match val {
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(arr)) if !arr.is_empty() => arr
            .iter()
            .map(|v| {
                v.as_str()
                    .map(ToOwned::to_owned)
                    .ok_or_else(|| "'input' array elements must be strings".to_string())
            })
            .collect(),
        _ => Err("'input' must be a string or non-empty array of strings".to_string()),
    }
}

pub(crate) fn base64_encode_f32_le(vals: &[f32]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(vals.len().saturating_mul(4));
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3).saturating_mul(4));
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = *chunk.get(1).unwrap_or(&0) as usize;
        let b2 = *chunk.get(2).unwrap_or(&0) as usize;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(LUT[(n >> 18) & 63] as char);
        out.push(LUT[(n >> 12) & 63] as char);
        out.push(if chunk.len() > 1 {
            LUT[(n >> 6) & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            LUT[n & 63] as char
        } else {
            '='
        });
    }
    out
}

pub(crate) async fn handle_inprocess_embeddings(
    state: AppState,
    attached: Arc<crate::inprocess::AttachedEncoder>,
    inputs: Vec<String>,
    as_base64: bool,
    _permit: OwnedSemaphorePermit,
) -> Response {
    let model_id = attached.model_id.clone();
    let res = tokio::task::spawn_blocking(move || {
        let mut rows = Vec::with_capacity(inputs.len());
        let mut total_tokens = 0usize;
        let mut enc = attached.encoder.lock().unwrap_or_else(|e| e.into_inner());
        for text in inputs {
            let toks = attached.codec.tokenize(&text, true, false)?;
            if toks.is_empty() {
                return Err("input tokenized to zero tokens".to_string());
            }
            total_tokens = total_tokens.saturating_add(toks.len());
            let out = enc.run_tokens(&toks, -1, true).map_err(|e| e.to_string())?;
            rows.push(out.values);
        }
        Ok::<_, String>((rows, total_tokens))
    })
    .await;
    match res {
        Ok(Ok((rows, total_tokens))) => {
            let data: Vec<Value> = rows
                .into_iter()
                .enumerate()
                .map(|(idx, vec)| {
                    let emb = if as_base64 {
                        Value::String(base64_encode_f32_le(&vec))
                    } else {
                        json!(vec)
                    };
                    json!({ "object": "embedding", "embedding": emb, "index": idx })
                })
                .collect();
            (
                StatusCode::OK,
                Json(json!({
                    "object": "list",
                    "data": data,
                    "model": model_id,
                    "usage": { "prompt_tokens": total_tokens, "total_tokens": total_tokens }
                })),
            )
                .into_response()
        }
        Ok(Err(msg)) => {
            state.metrics.record_failed();
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "embedding_failed",
                None,
                msg,
            )
        }
        Err(e) => {
            state.metrics.record_failed();
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "embedding_join_failed",
                None,
                e.to_string(),
            )
        }
    }
}

pub(crate) fn missing_encoder_response(state: &AppState, _rt: &InProcessRuntime) -> Response {
    state.metrics.record_invalid();
    openai_error(
        StatusCode::NOT_IMPLEMENTED,
        "server_error",
        "unsupported_endpoint",
        None,
        "/v1/embeddings is not supported in native in-process mode yet; use explicit --engine subprocess --engine-backend reference",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_f32_le_and_input_validation() {
        assert_eq!(base64_encode_f32_le(&[]), "");
        assert_eq!(base64_encode_f32_le(&[1.0_f32]), "AACAPw==");
        assert!(parse_embedding_inputs(Some(&json!("hi"))).is_ok());
        assert!(parse_embedding_inputs(Some(&json!(["a", "b"]))).is_ok());
        assert!(parse_embedding_inputs(Some(&json!([]))).is_err());
        assert!(parse_embedding_inputs(Some(&json!([1, 2]))).is_err());
    }
}
