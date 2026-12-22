use std::convert::Infallible;
#[cfg(unix)]
use std::fs;
use std::net::SocketAddr;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::sync::Mutex;
use tokio_stream::wrappers::ReceiverStream;
use zwaan_core::config::ZwaanConfig;
#[cfg(unix)]
use zwaand::supervisor::BackendState;
use zwaand::{build_router, AppState, DaemonOptions};

#[derive(Clone)]
struct MockUpstreamState {
    loras: Arc<Mutex<Vec<Value>>>,
    posted_chats: Arc<Mutex<Vec<Value>>>,
    slow_delay_ms: u64,
}

async fn spawn_mock_upstream(slow_delay_ms: u64) -> (SocketAddr, MockUpstreamState) {
    let st = MockUpstreamState {
        loras: Arc::new(Mutex::new(vec![
            json!({"id": 0, "path": "/loras/gemma4_kat_v1.gguf", "scale": 1.0}),
            json!({"id": 1, "path": "/loras/gemma4_hermes_v1.gguf", "scale": 0.0}),
        ])),
        posted_chats: Arc::new(Mutex::new(Vec::new())),
        slow_delay_ms,
    };

    let router = Router::new()
        .route(
            "/health",
            get(|| async { (StatusCode::OK, Json(json!({"status": "ok"}))) }),
        )
        .route(
            "/props",
            get(|| async {
                Json(json!({
                    "model_path": "/models/gemma-4-26B.gguf",
                    "default_generation_settings": {"n_ctx": 32768},
                    "modalities": {"vision": true},
                    "argus": {
                        "enabled": true,
                        "p3_ready": true,
                        "p3_buffers_active": 2,
                        "native_voc": false
                    }
                }))
            }),
        )
        .route(
            "/lora-adapters",
            get(|State(s): State<MockUpstreamState>| async move {
                Json(Value::Array(s.loras.lock().await.clone()))
            })
            .post(
                |State(s): State<MockUpstreamState>, Json(body): Json<Vec<Value>>| async move {
                    let mut loras = s.loras.lock().await;
                    for item in loras.iter_mut() {
                        let id = item.get("id").and_then(|v| v.as_i64()).unwrap_or(-1);
                        let new_scale = body
                            .iter()
                            .find(|b| b.get("id").and_then(|v| v.as_i64()) == Some(id))
                            .and_then(|b| b.get("scale").and_then(|v| v.as_f64()))
                            .unwrap_or(0.0);
                        item.as_object_mut()
                            .unwrap()
                            .insert("scale".into(), json!(new_scale));
                    }
                    Json(json!({"success": true}))
                },
            ),
        )
        .route(
            "/v1/chat/completions",
            post(
                |State(s): State<MockUpstreamState>, Json(body): Json<Value>| async move {
                    s.posted_chats.lock().await.push(body);
                    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(16);
                    let delay = s.slow_delay_ms;
                    tokio::spawn(async move {
                        if delay > 0 {
                            for idx in 0..20 {
                                tokio::time::sleep(Duration::from_millis(delay)).await;
                                let ev = Event::default().data(
                                json!({"choices":[{"delta":{"content": format!("tok{idx} ")}}]})
                                    .to_string(),
                            );
                                if tx.send(Ok(ev)).await.is_err() {
                                    return;
                                }
                            }
                        } else {
                            let _ = tx
                                .send(Ok(Event::default().data(
                                    json!({"choices":[{"delta":{"reasoning_content":"düşün"}}]})
                                        .to_string(),
                                )))
                                .await;
                            let _ = tx
                                .send(Ok(Event::default().data(
                                    json!({"choices":[{"delta":{"content":"Merhaba!"}}]})
                                        .to_string(),
                                )))
                                .await;
                            let _ = tx
                                .send(Ok(Event::default().data(
                                    json!({
                                        "choices":[{"delta":{}}],
                                        "timings":{
                                            "predicted_per_second": 48.1,
                                            "prompt_per_second": 440.0,
                                            "prompt_n": 10,
                                            "cache_n": 12,
                                            "predicted_n": 2
                                        }
                                    })
                                    .to_string(),
                                )))
                                .await;
                        }
                        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    });
                    Sse::new(ReceiverStream::new(rx))
                },
            ),
        )
        .with_state(st.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (addr, st)
}

async fn spawn_zwaand(opts: DaemonOptions) -> (SocketAddr, AppState) {
    let state = AppState::new(opts);
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, state)
}

#[tokio::test]
async fn sse_chat_lora_isolation_kv_invalidation_and_engine_index() {
    let tmp = TempDir::new().unwrap();
    let (up_addr, up_state) = spawn_mock_upstream(0).await;
    let cfg = ZwaanConfig {
        engine_mode: "subprocess".into(),
        engine_backend: "reference".into(),
        api_token: Some("super_secret_token_123456".into()),
        ..Default::default()
    };

    let (gw_addr, _gw_state) = spawn_zwaand(DaemonOptions {
        config: cfg,
        config_path: tmp.path().join("config.json"),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: format!("http://{up_addr}/v1"),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(5),
    })
    .await;

    let base = format!("http://{gw_addr}");
    let client = reqwest::Client::new();

    // 1. Engine root returns pure JSON discovery metadata (no embedded WebUI shell)
    let idx = client.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(idx.status(), StatusCode::OK);
    let idx_val: Value = idx.json().await.unwrap();
    assert_eq!(idx_val["engine"], "zwaan");
    assert_eq!(idx_val["openai_base"], "/v1");

    // 2. Auth enforcement on /api/*
    assert_eq!(
        client
            .get(format!("{base}/api/status"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::UNAUTHORIZED
    );
    let status = client
        .get(format!("{base}/api/status"))
        .bearer_auth("super_secret_token_123456")
        .send()
        .await
        .unwrap();
    assert_eq!(status.status(), StatusCode::OK);
    let status_val: Value = status.json().await.unwrap();
    assert_eq!(status_val["backend_ok"], true);
    assert_eq!(status_val["vram_profile"], "balanced");
    assert_eq!(status_val["zwaan"]["p3_buffers_active"], 2);

    // 3. Per-request lora_id=0 (KAT)
    let r1 = client
        .post(format!("{base}/api/chat"))
        .bearer_auth("super_secret_token_123456")
        .json(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "routing": "fast",
            "lora_id": 0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let body1 = r1.text().await.unwrap();
    assert!(body1.contains("event: meta"));
    assert!(body1.contains("\"lora\":\"gemma4_kat_v1\""));
    assert!(body1.contains("\"moe_top_k\":2"));
    assert!(body1.contains("event: thinking"));
    assert!(body1.contains("Merhaba!"));
    assert!(body1.contains("\"tok_s\":48.1"));

    // 4. Switch per-request to lora_id=1 (Hermes) -> must force cache_prompt=false without mutating global
    let r2 = client
        .post(format!("{base}/api/chat"))
        .bearer_auth("super_secret_token_123456")
        .json(&json!({
            "messages": [{"role": "user", "content": "hi2"}],
            "routing": "fast",
            "lora_id": 1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let body2 = r2.text().await.unwrap();
    assert!(body2.contains("\"kv_invalidated\":true"));

    // 5. Repeat lora_id=1 -> KV reuse preserved (cache_prompt not forced false)
    let r3 = client
        .post(format!("{base}/api/chat"))
        .bearer_auth("super_secret_token_123456")
        .json(&json!({
            "messages": [{"role": "user", "content": "hi3"}],
            "routing": "fast",
            "lora_id": 1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    let _ = r3.text().await.unwrap();

    let posted = up_state.posted_chats.lock().await;
    assert_eq!(posted.len(), 3);
    assert_eq!(posted[1]["cache_prompt"], false);
    assert!(posted[2].get("cache_prompt").is_none());
    // Global cassette scale on upstream must still be KAT=1.0 (unmutated by per-request isolation!)
    let global_loras = up_state.loras.lock().await;
    assert_eq!(global_loras[0]["scale"], 1.0);
    assert_eq!(global_loras[1]["scale"], 0.0);
}

#[tokio::test]
async fn backpressure_queue_limit_and_stop_cancellation() {
    let tmp = TempDir::new().unwrap();
    let (up_addr, _) = spawn_mock_upstream(120).await;
    let cfg = ZwaanConfig {
        engine_mode: "subprocess".into(),
        engine_backend: "reference".into(),
        max_queue_depth: 1,
        ..Default::default()
    };

    let (gw_addr, _) = spawn_zwaand(DaemonOptions {
        config: cfg,
        config_path: tmp.path().join("config.json"),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: format!("http://{up_addr}/v1"),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(5),
    })
    .await;

    let base = format!("http://{gw_addr}");
    let client = reqwest::Client::new();

    // Launch slow stream holding the single queue permit
    let base_clone = base.clone();
    let client_clone = client.clone();
    let req1_handle = tokio::spawn(async move {
        let resp = client_clone
            .post(format!("{base_clone}/api/chat"))
            .json(&json!({"messages": [{"role": "user", "content": "slow"}], "routing": "fast"}))
            .send()
            .await
            .unwrap();
        resp.text().await.unwrap()
    });

    tokio::time::sleep(Duration::from_millis(80)).await;

    // Second concurrent request must hit 429 backpressure immediately
    let r2 = client
        .post(format!("{base}/api/chat"))
        .json(&json!({"messages": [{"role": "user", "content": "burst"}], "routing": "fast"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::TOO_MANY_REQUESTS);

    // Stop cancels request 1 cleanly
    let stop = client
        .post(format!("{base}/api/chat/stop"))
        .send()
        .await
        .unwrap();
    assert_eq!(stop.status(), StatusCode::OK);

    let body1 = tokio::time::timeout(Duration::from_secs(3), req1_handle)
        .await
        .unwrap()
        .unwrap();
    assert!(body1.contains("\"cancelled\":true"));
}

#[cfg(unix)]
#[tokio::test]
async fn managed_switch_rollback_and_crash_backoff_limit() {
    let tmp = TempDir::new().unwrap();
    let failing_bin = tmp.path().join("fake-llama-server");
    fs::write(&failing_bin, "#!/bin/sh\nexit 1\n").unwrap();
    let mut perms = fs::metadata(&failing_bin).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&failing_bin, perms).unwrap();

    let model_a = tmp.path().join("model_a.gguf");
    let model_b = tmp.path().join("model_b.gguf");
    fs::write(
        &model_a,
        b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    )
    .unwrap();
    fs::write(
        &model_b,
        b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    )
    .unwrap();

    let cfg_path = tmp.path().join("config.json");
    let cfg = ZwaanConfig {
        engine_mode: "subprocess".into(),
        engine_backend: "reference".into(),
        llama_server_bin: Some(failing_bin.to_string_lossy().into_owned()),
        llama_server_model: Some(model_a.to_string_lossy().into_owned()),
        max_restarts: 2,
        backoff_initial_ms: 30,
        backoff_max_ms: 60,
        ..Default::default()
    };
    cfg.save_atomic(&cfg_path).unwrap();

    let (gw_addr, gw_state) = spawn_zwaand(DaemonOptions {
        config: cfg.clone(),
        config_path: cfg_path.clone(),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:19876/v1".into(),
        manage_backend: true,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(2),
    })
    .await;

    // 1. Model switch to model_b with failing binary must roll back config.json to model_a!
    let client = reqwest::Client::new();
    let sw = client
        .post(format!("http://{gw_addr}/api/models/switch"))
        .json(&json!({"model_path": model_b.to_string_lossy(), "vram_profile": "decode"}))
        .send()
        .await
        .unwrap();
    assert_eq!(sw.status(), StatusCode::BAD_GATEWAY);

    let restored = ZwaanConfig::load_or_default(&cfg_path).unwrap();
    assert_eq!(
        restored.llama_server_model.as_deref(),
        Some(model_a.to_string_lossy().as_ref())
    );
    assert_eq!(restored.vram_profile, "balanced");

    // 2. Crash watchdog hits restart cap cleanly and transitions to ERROR
    gw_state.supervisor.spawn_watchdog(
        gw_state.config.clone(),
        gw_state.telemetry.clone(),
        gw_state.client.clone(),
        gw_state.upstream_base.clone(),
        gw_state.switch_lock.clone(),
    );
    let plan = zwaan_core::command::plan_llama_server_launch(
        &cfg,
        &zwaan_core::telemetry::GpuTelemetry::cpu_only(),
        Some(16384.0),
        None,
    )
    .unwrap();
    let _ = gw_state.supervisor.spawn_from_plan(&plan, 0).await;

    let mut reached_error = false;
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(120)).await;
        let st = gw_state.supervisor.status().await;
        if st.state == BackendState::Error && st.restart_count > cfg.max_restarts {
            reached_error = true;
            break;
        }
    }
    gw_state.supervisor.shutdown().await;
    assert!(
        reached_error,
        "watchdog did not reach Error state after exceeding max_restarts"
    );
}
