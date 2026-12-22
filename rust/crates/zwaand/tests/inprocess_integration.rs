//! End-to-end HTTP/SSE integration tests for `zwaand --engine inprocess`.
//!
//! Run live GPU tests with:
//!   ZWAAN_LIVE_MODEL="scratch/models/gemma-4-E4B-it-Q4_K_M.gguf" \
//!     LD_LIBRARY_PATH="/opt/cuda/lib64" \
//!     cargo test --manifest-path rust/Cargo.toml -p zwaand --test inprocess_integration -- live_inprocess_http_sse_stop_and_disconnect_cancel_recovery --exact --ignored --nocapture

use std::path::PathBuf;
use std::time::Duration;

use serde_json::{json, Value};
use zwaan_core::config::ZwaanConfig;
use zwaan_core::telemetry::collect_host_telemetry;
use zwaand::{build_router, AppState, DaemonOptions};

#[tokio::test]
async fn inprocess_mode_never_enables_subprocess_supervisor() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ZwaanConfig::default();
    assert_eq!(cfg.engine_mode, "inprocess");
    assert_eq!(cfg.engine_backend, "native");
    let state = AppState::new(DaemonOptions {
        config: cfg,
        config_path: tmp.path().join("config.json"),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:1/v1".into(),
        manage_backend: true,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(5),
    });
    assert!(state.inprocess.is_some());
    assert!(!state.supervisor.is_managed());
}

#[tokio::test]
#[ignore = "requires ZWAAN_LIVE_MODEL and a built reference engine"]
async fn live_inprocess_http_sse_stop_and_disconnect_cancel_recovery() {
    let model_path = PathBuf::from(
        std::env::var_os("ZWAAN_LIVE_MODEL")
            .or_else(|| std::env::var_os("ARGUS_LIVE_MODEL"))
            .expect(
                "ZWAAN_LIVE_MODEL must point to a local GGUF when the live HTTP test is selected",
            ),
    );
    assert!(
        model_path.is_file(),
        "Model fixture missing: {}",
        model_path.display()
    );
    let ngl: i32 = std::env::var("ZWAAN_LIVE_NGL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let ncmoe: Option<usize> = std::env::var("ZWAAN_LIVE_NCMOE")
        .ok()
        .and_then(|v| v.parse().ok());

    let tmp = tempfile::tempdir().unwrap();
    let cfg = ZwaanConfig {
        engine_mode: "inprocess".into(),
        engine_backend: "reference".into(),
        llama_server_model: Some(model_path.to_string_lossy().into_owned()),
        num_ctx: 2048,
        kv_cache_type: "q8_0".into(),
        n_gpu_layers: Some(ngl),
        n_cpu_moe: ncmoe,
        ..Default::default()
    };

    let state = AppState::new(DaemonOptions {
        config: cfg.clone(),
        config_path: tmp.path().join("config.json"),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:1/v1".into(),
        manage_backend: true,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(30),
    });

    let tel = tokio::task::spawn_blocking(|| collect_host_telemetry(true))
        .await
        .unwrap();
    let rt = state.inprocess.clone().expect("inprocess runtime present");
    rt.load_from_config(
        &cfg,
        &tel.gpu,
        tel.ram.as_ref().map(|r| r.available_mib),
        None,
    )
    .await
    .expect("load model in-process");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let app = build_router(state.clone());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let client = reqwest::Client::new();

    // 1. /health, /api/status, /v1/models report inprocess ready without llama-server.
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["engine_mode"], "inprocess");

    let status: Value = client
        .get(format!("{base}/api/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["backend_ok"], true);
    assert_eq!(status["engine_mode"], "inprocess");

    let models: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(!models["data"].as_array().unwrap().is_empty());

    // 2. Non-streaming /v1/chat/completions greedy baseline.
    let chat_req = json!({
        "model": models["data"][0]["id"],
        "messages": [{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
        "temperature": 0.0,
        "max_tokens": 24,
        "seed": 42
    });
    let non_stream: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_req)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let baseline_text = non_stream["choices"][0]["message"]["content"]
        .as_str()
        .expect("non-stream content")
        .to_string();
    assert!(!baseline_text.is_empty());
    assert!(non_stream["usage"]["completion_tokens"].as_u64().unwrap() > 0);

    // 3. Streaming SSE parity against non-streaming greedy output + include_usage.
    let mut stream_req = chat_req.clone();
    stream_req["stream"] = json!(true);
    stream_req["stream_options"] = json!({"include_usage": true});
    let sse_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&stream_req)
        .send()
        .await
        .unwrap();
    assert!(sse_resp.status().is_success());
    let sse_body = sse_resp.text().await.unwrap();
    let mut streamed_text = String::new();
    let mut saw_done = false;
    let mut saw_usage = false;
    for line in sse_body.lines() {
        if let Some(raw) = line.strip_prefix("data:").map(str::trim) {
            if raw == "[DONE]" {
                saw_done = true;
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(raw) {
                if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                    streamed_text.push_str(c);
                }
                if v.get("usage").and_then(|u| u.as_object()).is_some() {
                    saw_usage = true;
                }
            }
        }
    }
    assert!(saw_done, "SSE must terminate with [DONE]");
    assert!(saw_usage, "include_usage must emit usage chunk");
    assert_eq!(
        streamed_text, baseline_text,
        "SSE streamed text must match non-streaming greedy output byte-for-byte"
    );

    // 4. Stop-sequence truncation check on /v1/completions.
    let stop_resp: Value = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({
            "prompt": "Numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10\nNumbers: 1, 2, ",
            "temperature": 0.0,
            "max_tokens": 32,
            "stop": ["5"]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let stop_text = stop_resp["choices"][0]["text"].as_str().unwrap_or("");
    assert!(
        !stop_text.contains('5'),
        "stop sequence '5' must not appear in emitted text: {stop_text:?}"
    );

    // 5. Real client-disconnect cancellation mid-prefill + recovery parity.
    let long_prompt = "The calibration telemetry sequence continues across layers. ".repeat(140);
    let cancel_client = reqwest::Client::new();
    let cancel_url = format!("{base}/v1/completions");
    let cancel_fut = cancel_client
        .post(&cancel_url)
        .json(&json!({
            "prompt": long_prompt,
            "temperature": 0.0,
            "max_tokens": 32,
            "stream": true
        }))
        .send();
    // Drop the client request early (triggers CancelOnDropStream / native abort).
    let _ = tokio::time::timeout(Duration::from_millis(80), cancel_fut).await;
    // Also exercise explicit /api/chat/stop endpoint.
    let stop_ack: Value = client
        .post(format!("{base}/api/chat/stop"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stop_ack["ok"], true);

    // Wait briefly and prove the context recovered cleanly with bit-exact greedy output!
    let recovered: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_req)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let recovered_text = recovered["choices"][0]["message"]["content"]
        .as_str()
        .expect("recovered content");
    assert_eq!(
        recovered_text, baseline_text,
        "post-cancel request must match baseline greedy output identically"
    );

    rt.unload().await;
    server.abort();
}
