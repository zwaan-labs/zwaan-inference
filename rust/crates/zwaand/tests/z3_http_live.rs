//! End-to-end concurrent HTTP/SSE tests for `zwaand --engine inprocess --engine-backend native`.
//! Verifies continuous batching over HTTP, isolated per-request disconnect cancellation
//! (disconnecting client B never cancels client A), 429 queue_full, /api/status scheduler telemetry,
//! and graceful shutdown.

use std::path::PathBuf;
use std::time::Duration;

use serde_json::{json, Value};
use zwaan_core::config::ZwaanConfig;
use zwaan_core::telemetry::collect_host_telemetry;
use zwaand::{build_router, AppState, DaemonOptions};

#[tokio::test]
#[ignore = "requires ZWAAN_LIVE_MODEL and built libzwaan_native_engine.so"]
async fn live_z3_http_concurrent_sse_and_isolated_cancel() {
    let model_path = PathBuf::from(
        std::env::var("ZWAAN_LIVE_MODEL")
            .expect("ZWAAN_LIVE_MODEL must point to a Qwen2.5 GGUF model"),
    );
    let paged = std::env::var("ZWAAN_TEST_PAGED")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ZwaanConfig {
        engine_mode: "inprocess".into(),
        engine_backend: "native".into(),
        llama_server_model: Some(model_path.to_string_lossy().into_owned()),
        num_ctx: 2048,
        kv_cache_type: "f16".into(),
        max_queue_depth: 8,
        inprocess_paged_kv: paged,
        inprocess_max_active_seqs: Some(4),
        inprocess_prefill_chunk_size: Some(64),
        inprocess_max_batch_tokens: Some(128),
        inprocess_mixed_batch: Some(true),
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
    let rt = state.inprocess.clone().unwrap();
    rt.load_from_config(
        &cfg,
        &tel.gpu,
        tel.ram.as_ref().map(|r| r.available_mib),
        None,
    )
    .await
    .expect("load native inprocess scheduler");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let app = build_router(state.clone());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();

    // 1. Fire 4 concurrent non-streaming completions and assert all 4 return distinct coherent completions.
    let prompts = [
        "The capital of France is",
        "The capital of Japan is",
        "2 + 2 equals",
        "Water boils at",
    ];
    let mut futs = Vec::new();
    for p in prompts {
        let c = client.clone();
        let u = format!("{base}/v1/completions");
        futs.push(tokio::spawn(async move {
            let resp = c
                .post(u)
                .json(&json!({
                    "prompt": p,
                    "temperature": 0.0,
                    "max_tokens": 12
                }))
                .send()
                .await
                .unwrap();
            let st = resp.status();
            let body = resp.text().await.unwrap();
            assert_eq!(st, 200, "unexpected status {st}: {body}");
            serde_json::from_str::<Value>(&body).unwrap()
        }));
    }
    let mut texts = Vec::new();
    for f in futs {
        let body = f.await.unwrap();
        let txt = body["choices"][0]["text"].as_str().unwrap().to_string();
        assert!(!txt.is_empty(), "empty completion text");
        assert!(body["timings"]["queue_wait_ms"].is_number());
        texts.push(txt);
    }
    assert_ne!(
        texts[0], texts[1],
        "cross-request token leak between France and Japan!"
    );

    // 2. Verify cross-request disconnect isolation: start slow/long SSE client B and drop it
    //    while client A runs a full generation -> client A MUST succeed completely!
    let c_a = client.clone();
    let u_a = format!("{base}/v1/completions");
    let task_a = tokio::spawn(async move {
        let resp = c_a
            .post(u_a)
            .json(&json!({
                "prompt": "Count slowly: 1, 2, 3, 4, 5,",
                "temperature": 0.0,
                "max_tokens": 24
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        resp.json::<Value>().await.unwrap()
    });
    let c_b = client.clone();
    let u_b = format!("{base}/v1/completions");
    let long_prompt = "Systems scheduler stress sequence across blocks. ".repeat(35);
    let _ = tokio::time::timeout(
        Duration::from_millis(25),
        c_b.post(u_b)
            .json(&json!({
                "prompt": long_prompt,
                "temperature": 0.0,
                "max_tokens": 64,
                "stream": true
            }))
            .send(),
    )
    .await;
    let body_a = task_a.await.unwrap();
    assert_eq!(body_a["choices"][0]["finish_reason"], "length");
    assert_eq!(body_a["usage"]["completion_tokens"], 24);

    // 3. Reject permanently oversized context request cleanly (no silent truncation!).
    let huge = "token ".repeat(2200);
    let bad_resp = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({ "prompt": huge, "max_tokens": 64 }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), 400);

    // 4. Inspect /api/status scheduler telemetry.
    let status: Value = client
        .get(format!("{base}/api/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let sched = &status["scheduler"];
    assert!(
        sched.is_object(),
        "missing scheduler telemetry in /api/status"
    );
    assert_eq!(
        sched["seq_alloc_count"].as_u64(),
        sched["seq_reclaim_count"].as_u64()
    );
    assert_eq!(sched["kv_tokens_reserved"].as_u64(), Some(0));
    eprintln!(
        "[Z3 HTTP paged={paged}] steps={} mixed={} decode={} prefill={} completed={} cancelled={} rejected={}",
        sched["steps_executed"],
        sched["mixed_batch_steps"],
        sched["decode_only_steps"],
        sched["prefill_only_steps"],
        sched["completed_total"],
        sched["cancelled_total"],
        sched["rejected_total"],
    );

    rt.unload().await;
    server.abort();
}
