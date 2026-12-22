use std::convert::Infallible;
use std::fs;
use std::net::SocketAddr;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::sync::Mutex;
use tokio_stream::wrappers::ReceiverStream;
use zwaan_core::config::ZwaanConfig;
use zwaand::{build_router, AppState, DaemonOptions};

#[derive(Clone)]
struct MockOaiUpstream {
    posted_chats: Arc<Mutex<Vec<Value>>>,
    posted_completions: Arc<Mutex<Vec<Value>>>,
    posted_embeddings: Arc<Mutex<Vec<Value>>>,
    loras: Arc<Mutex<Vec<Value>>>,
    slow_delay_ms: u64,
}

async fn spawn_mock_oai(slow_delay_ms: u64) -> (SocketAddr, MockOaiUpstream) {
    let st = MockOaiUpstream {
        posted_chats: Arc::new(Mutex::new(Vec::new())),
        posted_completions: Arc::new(Mutex::new(Vec::new())),
        posted_embeddings: Arc::new(Mutex::new(Vec::new())),
        loras: Arc::new(Mutex::new(vec![
            json!({"id": 0, "path": "/loras/kat.gguf", "scale": 1.0}),
            json!({"id": 1, "path": "/loras/hermes.gguf", "scale": 0.0}),
        ])),
        slow_delay_ms,
    };

    let router = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/props",
            get(|| async {
                Json(json!({
                    "model_path": "/models/gemma-4-26B_q4_0-it.gguf",
                    "default_generation_settings": {"n_ctx": 32768},
                    "argus": {"enabled": true, "native_voc": true}
                }))
            }),
        )
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{
                        "id": "gemma-4-26B_q4_0-it",
                        "object": "model",
                        "owned_by": "zwaan"
                    }]
                }))
            }),
        )
        .route(
            "/lora-adapters",
            get(|State(s): State<MockOaiUpstream>| async move {
                Json(Value::Array(s.loras.lock().await.clone()))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|State(s): State<MockOaiUpstream>, Json(body): Json<Value>| async move {
                let stream_mode = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                let has_tools = body.get("tools").is_some();
                s.posted_chats.lock().await.push(body);
                if !stream_mode {
                    let msg = if has_tools {
                        json!({
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": "{\"city\":\"Istanbul\"}"}
                            }]
                        })
                    } else {
                        json!({"role": "assistant", "content": "Paris."})
                    };
                    return Json(json!({
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "model": "gemma-4-26B_q4_0-it",
                        "choices": [{"index": 0, "message": msg, "finish_reason": if has_tools {"tool_calls"} else {"stop"}}],
                        "timings": {"prompt_n": 14, "cache_n": 0, "predicted_n": 3}
                    }))
                    .into_response();
                }

                let delay = s.slow_delay_ms;
                let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
                tokio::spawn(async move {
                    if delay > 0 {
                        for i in 0..25 {
                            tokio::time::sleep(Duration::from_millis(delay)).await;
                            let ev = Event::default().data(
                                json!({
                                    "id": "chatcmpl-stream",
                                    "object": "chat.completion.chunk",
                                    "model": "gemma-4-26B_q4_0-it",
                                    "choices": [{"index": 0, "delta": {"content": format!("w{i} ")}}]
                                })
                                .to_string(),
                            );
                            if tx.send(Ok(ev)).await.is_err() {
                                return;
                            }
                        }
                    } else {
                        let _ = tx
                            .send(Ok(Event::default().data(
                                json!({
                                    "id": "chatcmpl-stream",
                                    "object": "chat.completion.chunk",
                                    "model": "gemma-4-26B_q4_0-it",
                                    "choices": [{"index": 0, "delta": {"content": "Hello "}}]
                                })
                                .to_string(),
                            )))
                            .await;
                        let _ = tx
                            .send(Ok(Event::default().data(
                                json!({
                                    "id": "chatcmpl-stream",
                                    "object": "chat.completion.chunk",
                                    "model": "gemma-4-26B_q4_0-it",
                                    "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}],
                                    "timings": {"prompt_n": 10, "cache_n": 2, "predicted_n": 2}
                                })
                                .to_string(),
                            )))
                            .await;
                    }
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                });
                Sse::new(ReceiverStream::new(rx)).into_response()
            }),
        )
        .route(
            "/v1/completions",
            post(|State(s): State<MockOaiUpstream>, Json(body): Json<Value>| async move {
                let stream_mode = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                s.posted_completions.lock().await.push(body);
                if !stream_mode {
                    return Json(json!({
                        "id": "cmpl-test",
                        "object": "text_completion",
                        "model": "gemma-4-26B_q4_0-it",
                        "choices": [{"index": 0, "text": " 42", "finish_reason": "stop"}],
                        "timings": {"prompt_n": 5, "cache_n": 0, "predicted_n": 1}
                    }))
                    .into_response();
                }
                let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(8);
                tokio::spawn(async move {
                    let _ = tx
                        .send(Ok(Event::default().data(
                            json!({
                                "id": "cmpl-s",
                                "object": "text_completion",
                                "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}]
                            })
                            .to_string(),
                        )))
                        .await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                });
                Sse::new(ReceiverStream::new(rx)).into_response()
            }),
        )
        .route(
            "/v1/embeddings",
            post(|State(s): State<MockOaiUpstream>, Json(body): Json<Value>| async move {
                s.posted_embeddings.lock().await.push(body);
                Json(json!({
                    "object": "list",
                    "model": "gemma-4-26B_q4_0-it",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                    "usage": {"prompt_tokens": 4, "total_tokens": 4}
                }))
            }),
        )
        .with_state(st.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (addr, st)
}

async fn spawn_gw(opts: DaemonOptions) -> (SocketAddr, AppState) {
    let st = AppState::new(opts);
    let app = build_router(st.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, st)
}

#[tokio::test]
async fn openai_v1_endpoints_validation_usage_tools_and_isolation() {
    let tmp = TempDir::new().unwrap();
    let (up_addr, up) = spawn_mock_oai(0).await;
    let cfg = ZwaanConfig {
        engine_mode: "subprocess".into(),
        engine_backend: "reference".into(),
        api_token: Some("oai_secret_token_xyz".into()),
        ..Default::default()
    };
    let (gw_addr, _gw_state) = spawn_gw(DaemonOptions {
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
    let tok = "oai_secret_token_xyz";

    // 1. Auth returns OpenAI error envelope on /v1/*
    let unauth = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
    let unauth_json: Value = unauth.json().await.unwrap();
    assert_eq!(unauth_json["error"]["type"], "authentication_error");
    assert_eq!(unauth_json["error"]["code"], "invalid_api_key");

    // 2. GET /v1/models & /v1/models/{id}
    let models: Value = client
        .get(format!("{base}/v1/models"))
        .bearer_auth(tok)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "gemma-4-26B_q4_0-it");

    let not_found = client
        .get(format!("{base}/v1/models/does-not-exist"))
        .bearer_auth(tok)
        .send()
        .await
        .unwrap();
    assert_eq!(not_found.status(), StatusCode::NOT_FOUND);

    // 3. Explicit rejection (ZERO silent drops) for unsupported params
    for (endpoint, body, expected_param) in [
        (
            "/v1/chat/completions",
            json!({"model": "x", "messages": [{"role":"user","content":"hi"}], "n": 2}),
            "n",
        ),
        (
            "/v1/chat/completions",
            json!({"model": "x", "messages": [{"role":"user","content":"hi"}], "audio": {"voice":"alloy"}}),
            "audio",
        ),
        (
            "/v1/chat/completions",
            json!({"model": "x", "messages": [{"role":"user","content":"hi"}], "unknown_knob": true}),
            "unknown_knob",
        ),
        (
            "/v1/chat/completions",
            json!({"model": "x", "messages": [{"role":"user","content":"hi"}], "stream_options": {"bogus": 1}}),
            "stream_options",
        ),
        (
            "/v1/embeddings",
            json!({"model": "x", "input": "hello", "dimensions": 256}),
            "dimensions",
        ),
        (
            "/v1/completions",
            json!({"model": "x", "prompt": "hi", "best_of": 3}),
            "best_of",
        ),
    ] {
        let r = client
            .post(format!("{base}{endpoint}"))
            .bearer_auth(tok)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST, "endpoint={endpoint}");
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"]["code"], "unsupported_parameter");
        assert_eq!(v["error"]["param"], expected_param);
    }

    // 4. Non-streaming /v1/chat/completions with tools, tool_choice, response_format, stop, seed, LoRA isolation & usage synthesis
    let r_tools = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(tok)
        .json(&json!({
            "model": "gemma-4-26B_q4_0-it",
            "messages": [{"role": "user", "content": "Weather in Istanbul?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            "tool_choice": "auto",
            "response_format": {"type": "json_object"},
            "stop": ["\n\n"],
            "seed": 42,
            "max_completion_tokens": 64,
            "zwaan_routing": "fast",
            "lora_id": 0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_tools.status(), StatusCode::OK);
    let v_tools: Value = r_tools.json().await.unwrap();
    assert_eq!(
        v_tools["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(v_tools["usage"]["prompt_tokens"], 14);
    assert_eq!(v_tools["usage"]["completion_tokens"], 3);
    assert_eq!(v_tools["usage"]["total_tokens"], 17);

    // 5. Streaming /v1/chat/completions with stream_options.include_usage + LoRA switch (0 -> -1 Base must invalidate KV)
    let r_stream = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(tok)
        .json(&json!({
            "model": "gemma-4-26B_q4_0-it",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": {"include_usage": true},
            "lora_id": -1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_stream.status(), StatusCode::OK);
    let sse_text = r_stream.text().await.unwrap();
    assert!(sse_text.contains("Hello "));
    assert!(sse_text.contains("\"prompt_tokens\":12"));
    assert!(sse_text.contains("\"completion_tokens\":2"));
    assert!(sse_text.contains("data: [DONE]"));

    let posted = up.posted_chats.lock().await;
    assert_eq!(posted.len(), 2);
    assert_eq!(posted[0]["moe_top_k"], 2);
    assert_eq!(posted[0]["max_tokens"], 64);
    assert_eq!(posted[0]["seed"], 42);
    assert_eq!(posted[0]["lora"][0]["scale"], 1.0);
    assert_eq!(posted[1]["lora"][0]["scale"], 0.0);
    assert_eq!(posted[1]["cache_prompt"], false);

    // 6. /v1/completions & /v1/embeddings
    let r_cmp: Value = client
        .post(format!("{base}/v1/completions"))
        .bearer_auth(tok)
        .json(&json!({"model": "gemma-4-26B_q4_0-it", "prompt": "6*7=", "seed": 7, "stop": ["\n"]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_cmp["choices"][0]["text"], " 42");
    assert_eq!(r_cmp["usage"]["total_tokens"], 6);

    let r_emb: Value = client
        .post(format!("{base}/v1/embeddings"))
        .bearer_auth(tok)
        .json(
            &json!({"model": "gemma-4-26B_q4_0-it", "input": "hello", "encoding_format": "float"}),
        )
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_emb["data"][0]["embedding"][1], 0.2);
}

#[tokio::test]
async fn openai_backpressure_cancellation_and_internal_backend_key_isolation() {
    let tmp = TempDir::new().unwrap();
    let (up_addr, _up) = spawn_mock_oai(60).await;
    let cfg = ZwaanConfig {
        engine_mode: "subprocess".into(),
        engine_backend: "reference".into(),
        max_queue_depth: 1,
        ..Default::default()
    };
    let (gw_addr, _gw_state) = spawn_gw(DaemonOptions {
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
    let c1 = client.clone();
    let b1 = base.clone();
    let h1 = tokio::spawn(async move {
        let r = c1
            .post(format!("{b1}/v1/chat/completions"))
            .json(&json!({"model": "m", "messages": [{"role": "user", "content": "slow"}], "stream": true}))
            .send()
            .await
            .unwrap();
        r.text().await.unwrap()
    });
    tokio::time::sleep(Duration::from_millis(80)).await;

    // Queue depth = 1 -> second concurrent /v1/chat/completions gets 429 rate_limit_error
    let r2 = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "m", "messages": [{"role": "user", "content": "second"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::TOO_MANY_REQUESTS);
    let v2: Value = r2.json().await.unwrap();
    assert_eq!(v2["error"]["type"], "rate_limit_error");
    assert_eq!(v2["error"]["code"], "queue_full");

    // Cancel active /v1/chat/completions via /api/chat/stop
    let stop = client
        .post(format!("{base}/api/chat/stop"))
        .send()
        .await
        .unwrap();
    assert_eq!(stop.status(), StatusCode::OK);
    let text1 = h1.await.unwrap();
    assert!(!text1.contains("w24 "));

    // Managed supervisor must emit 0600 backend.key and pass --api-key-file to llama-server
    #[cfg(unix)]
    {
        let tmp_mgr = TempDir::new().unwrap();
        let args_out = tmp_mgr.path().join("captured_args.txt");
        let fake_bin = tmp_mgr.path().join("fake-llama-server");
        fs::write(
            &fake_bin,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\nsleep 10\n",
                args_out.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();

        let model_a = tmp_mgr.path().join("m.gguf");
        fs::write(
            &model_a,
            b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        .unwrap();
        let mcfg = ZwaanConfig {
            engine_mode: "subprocess".into(),
            engine_backend: "reference".into(),
            llama_server_bin: Some(fake_bin.to_string_lossy().into_owned()),
            llama_server_model: Some(model_a.to_string_lossy().into_owned()),
            ..Default::default()
        };
        let mgr_state = AppState::new(DaemonOptions {
            config: mcfg.clone(),
            config_path: tmp_mgr.path().join("config.json"),
            runtime_dir: tmp_mgr.path().to_path_buf(),
            repo_root: None,
            upstream_v1: "http://127.0.0.1:19991/v1".into(),
            manage_backend: true,
            disable_live_telemetry: true,
            switch_ready_timeout: Duration::from_secs(2),
        });
        let key = mgr_state
            .supervisor
            .backend_api_key()
            .expect("managed supervisor must generate internal backend key")
            .to_string();
        assert_eq!(key.len(), 64);

        let plan = zwaan_core::command::plan_llama_server_launch(
            &mcfg,
            &zwaan_core::telemetry::GpuTelemetry::cpu_only(),
            Some(16384.0),
            None,
        )
        .unwrap();
        mgr_state
            .supervisor
            .spawn_from_plan(&plan, 0)
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(120)).await;

        let key_file = mgr_state.supervisor.backend_key_path();
        assert!(key_file.is_file());
        let mode = fs::metadata(&key_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(fs::read_to_string(&key_file).unwrap().trim(), key);
        let captured = fs::read_to_string(&args_out).unwrap();
        assert!(captured.contains("--api-key-file"));
        assert!(captured.contains(&key_file.to_string_lossy().into_owned()));

        mgr_state.supervisor.shutdown().await;
        assert!(
            !key_file.exists(),
            "backend.key must be removed on shutdown"
        );
    }
}

fn write_synthetic_dense_gguf(path: &std::path::Path) {
    let mut buf = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    buf.extend_from_slice(&4u64.to_le_bytes()); // 4 KV pairs
                                                // general.architecture = "qwen2"
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "qwen2");
    // qwen2.block_count = 12
    push_str(&mut buf, "qwen2.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes());
    // qwen2.embedding_length = 1024
    push_str(&mut buf, "qwen2.embedding_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&1024u32.to_le_bytes());
    // qwen2.attention.head_count_kv = 4
    push_str(&mut buf, "qwen2.attention.head_count_kv");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    // 1 dense FFN tensor: blk.0.ffn_gate.weight
    push_str(&mut buf, "blk.0.ffn_gate.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&1024u64.to_le_bytes());
    buf.extend_from_slice(&2048u64.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
    buf.extend_from_slice(&0u64.to_le_bytes());
    // Align + dummy tensor payload so weight size is non-zero
    buf.resize(buf.len() + 4096, 0u8);
    fs::write(path, buf).unwrap();
}

#[tokio::test]
async fn non_moe_model_rejects_moe_params_with_http_400_and_reports_capabilities() {
    let tmp = TempDir::new().unwrap();
    let dense_model = tmp.path().join("dense-test.gguf");
    write_synthetic_dense_gguf(&dense_model);

    let (up_addr, up) = spawn_mock_oai(0).await;
    let cfg = ZwaanConfig {
        engine_mode: "subprocess".into(),
        engine_backend: "reference".into(),
        llama_server_model: Some(dense_model.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let (gw_addr, _gw_state) = spawn_gw(DaemonOptions {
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

    // 1. Non-MoE rejects moe_top_k, moe_top_k_layers, and MoE-only argus_routing with HTTP 400
    for (body, expected_param) in [
        (
            json!({"model": "dense", "messages": [{"role":"user","content":"hi"}], "moe_top_k": 4}),
            "moe_top_k",
        ),
        (
            json!({"model": "dense", "messages": [{"role":"user","content":"hi"}], "moe_top_k_layers": [4, 8]}),
            "moe_top_k_layers",
        ),
        (
            json!({"model": "dense", "messages": [{"role":"user","content":"hi"}], "argus_routing": "fast"}),
            "argus_routing",
        ),
    ] {
        let r = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"]["code"], "unsupported_for_model_architecture");
        assert_eq!(v["error"]["param"], expected_param);
    }

    // 2. Clean chat without MoE knobs succeeds and sends zero moe_top_k / voc upstream
    let ok = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "dense", "messages": [{"role":"user","content":"hi"}], "argus_routing": "auto"}))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
    let posted = up.posted_chats.lock().await;
    assert_eq!(posted.len(), 1);
    assert!(posted[0].get("moe_top_k").is_none());
    assert!(posted[0].get("voc").is_none());

    // 3. /api/status exposes model_capabilities (Dense, has_routed_moe=false) and hardware_profile
    let st: Value = client
        .get(format!("{base}/api/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st["model_capabilities"]["architecture_class"], "Dense");
    assert_eq!(st["model_capabilities"]["has_routed_moe"], false);
    assert!(st["hardware_profile"]["fingerprint"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    assert_eq!(
        st["supervisor"]["capabilities"]["supports_dynamic_k"],
        false
    );
}
