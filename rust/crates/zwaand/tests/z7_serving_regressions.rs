//! Targeted regression tests for Z7.1 verifier findings on `sprint/z7.1-native-serving`.

use std::fs;
use std::time::Duration;

use axum::http::StatusCode;
use serde_json::{json, Value};
use tempfile::TempDir;
use zwaan_core::config::ZwaanConfig;
use zwaan_core::hw_discovery::GpuBackendKind;
use zwaan_core::telemetry::{GpuTelemetry, RamMetrics};
use zwaand::{build_router, AppState, DaemonOptions};

fn write_minimal_dense_gguf(path: &std::path::Path, n_embd: u32, extra_pad: usize) {
    let mut buf = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    buf.extend_from_slice(&4u64.to_le_bytes());
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "qwen2");
    push_str(&mut buf, "qwen2.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "qwen2.embedding_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&n_embd.to_le_bytes());
    push_str(&mut buf, "qwen2.attention.head_count_kv");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    push_str(&mut buf, "blk.0.ffn_gate.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&(n_embd as u64).to_le_bytes());
    buf.extend_from_slice(&4096u64.to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.resize(buf.len() + extra_pad, 0u8);
    fs::write(path, buf).unwrap();
}

#[tokio::test]
async fn paged_kv_rejects_unreadable_gguf_fail_closed() {
    let tmp = TempDir::new().unwrap();
    let corrupt = tmp.path().join("corrupt.gguf");
    fs::write(&corrupt, b"NOT_A_GGUF_FILE").unwrap();

    let state = AppState::new(DaemonOptions {
        config: ZwaanConfig::default(),
        config_path: tmp.path().join("config.json"),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:1/v1".into(),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(2),
    });

    let cfg = ZwaanConfig {
        llama_server_model: Some(corrupt.to_string_lossy().into_owned()),
        inprocess_paged_kv: true,
        device_mode: "cpu".into(),
        ..Default::default()
    };
    let err = state
        .inprocess
        .as_ref()
        .unwrap()
        .preflight_config(&cfg, &GpuTelemetry::cpu_only(), Some(16_384.0), None)
        .await
        .unwrap_err();
    assert!(
        err.contains("readable GGUF metadata"),
        "expected fail-closed paged KV metadata error, got: {err}"
    );
}

#[tokio::test]
async fn switch_honors_cgroup_effective_ram_and_reports_honest_rollback() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("config.json");
    let model = tmp.path().join("dense.gguf");
    write_minimal_dense_gguf(&model, 1024, 65_536);

    // 1. Huge host available_mib (32 GiB), tiny cgroup_available_mib (16 MiB) -> switch must reject 422.
    let cfg = ZwaanConfig {
        device_mode: "cpu".into(),
        num_ctx: 2048,
        kv_cache_type: "f16".into(),
        kv_cache_type_explicit: true,
        ..Default::default()
    };
    cfg.save_atomic(&cfg_path).unwrap();
    let state = AppState::new(DaemonOptions {
        config: cfg.clone(),
        config_path: cfg_path.clone(),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:1/v1".into(),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(2),
    });
    {
        let mut tel = state.telemetry.write().await;
        tel.gpu = GpuTelemetry::simulated(0.0, GpuBackendKind::CpuOnly, false);
        tel.ram = Some(RamMetrics {
            total_mib: 32_768.0,
            available_mib: 32_768.0,
            cgroup_limit_mib: Some(128.0),
            cgroup_available_mib: Some(16.0),
            ..Default::default()
        });
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state.clone())).await;
    });
    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    let r_cg = client
        .post(format!("{base}/api/models/switch"))
        .json(&json!({"model_path": model.to_string_lossy(), "enable_vision": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_cg.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let v_cg: Value = r_cg.json().await.unwrap();
    assert_eq!(v_cg["rejected"], true);
    assert_eq!(v_cg["rolled_back"], false);

    server.abort();

    // 2. Honest rolled_back=false when prev_cfg has a model path that cannot be reloaded on failure.
    let prev_cfg = ZwaanConfig {
        llama_server_model: Some(model.to_string_lossy().into_owned()),
        device_mode: "cpu".into(),
        num_ctx: 2048,
        kv_cache_type: "f16".into(),
        kv_cache_type_explicit: true,
        ..Default::default()
    };
    prev_cfg.save_atomic(&cfg_path).unwrap();
    let state2 = AppState::new(DaemonOptions {
        config: prev_cfg,
        config_path: cfg_path.clone(),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:1/v1".into(),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(2),
    });
    {
        let mut tel = state2.telemetry.write().await;
        tel.gpu = GpuTelemetry::simulated(0.0, GpuBackendKind::CpuOnly, false);
        tel.ram = Some(RamMetrics {
            total_mib: 32_768.0,
            available_mib: 32_768.0,
            ..Default::default()
        });
    }
    let state2_srv = state2.clone();
    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let server2 = tokio::spawn(async move {
        let _ = axum::serve(listener2, build_router(state2_srv)).await;
    });
    let r_fail = client
        .post(format!("http://{addr2}/api/models/switch"))
        .json(&json!({"model_path": model.to_string_lossy(), "enable_vision": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_fail.status(), StatusCode::BAD_GATEWAY);
    let v_fail: Value = r_fail.json().await.unwrap();
    assert_eq!(
        v_fail["rolled_back"], false,
        "failed reload must report rolled_back=false honestly: {v_fail}"
    );
    assert!(!state2
        .backend_healthy
        .load(std::sync::atomic::Ordering::Acquire));

    server2.abort();
}

#[tokio::test]
async fn stopping_state_blocks_ready_and_api_chat_draining_includes_retry_after() {
    let tmp = TempDir::new().unwrap();
    let state = AppState::new(DaemonOptions {
        config: ZwaanConfig::default(),
        config_path: tmp.path().join("config.json"),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:1/v1".into(),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(2),
    });
    let rt = state.inprocess.as_ref().unwrap();
    rt.mark_stopping().await;

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    let r_ready = client.get(format!("{base}/ready")).send().await.unwrap();
    assert_eq!(r_ready.status(), StatusCode::SERVICE_UNAVAILABLE);
    let v_ready: Value = r_ready.json().await.unwrap();
    assert_eq!(v_ready["reason"], "model_unloading");

    let r_stopping_chat = client
        .post(format!("{base}/api/chat"))
        .json(&json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_stopping_chat.status(), StatusCode::SERVICE_UNAVAILABLE);
    let v_stopping: Value = r_stopping_chat.json().await.unwrap();
    assert_eq!(v_stopping["error"], "model_not_ready");

    state
        .draining
        .store(true, std::sync::atomic::Ordering::Release);
    let r_chat = client
        .post(format!("{base}/api/chat"))
        .json(&json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_chat.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        r_chat
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
        Some("5")
    );

    server.abort();
}
