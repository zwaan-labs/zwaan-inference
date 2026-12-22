use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::sync::Mutex;
use zwaan_core::config::ZwaanConfig;
use zwaand::{build_router, AppState, DaemonOptions};

fn minimal_gguf_bytes(block_count: u32, extra_pad: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());

    let write_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    write_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut buf, "llama");

    write_str(&mut buf, "llama.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&block_count.to_le_bytes());
    buf.extend(std::iter::repeat_n(0u8, extra_pad));
    buf
}

#[derive(Clone)]
struct CountingUpstream {
    model_path: Arc<Mutex<PathBuf>>,
    loras: Arc<Mutex<Vec<Value>>>,
    lora_get_count: Arc<AtomicUsize>,
}

async fn spawn_counting_upstream(initial_model: PathBuf) -> (SocketAddr, CountingUpstream) {
    let st = CountingUpstream {
        model_path: Arc::new(Mutex::new(initial_model)),
        loras: Arc::new(Mutex::new(vec![
            json!({"id": 0, "path": "/loras/a.gguf", "scale": 1.0}),
        ])),
        lora_get_count: Arc::new(AtomicUsize::new(0)),
    };

    let router = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route(
            "/props",
            get(|State(s): State<CountingUpstream>| async move {
                let mp = s.model_path.lock().await.to_string_lossy().into_owned();
                Json(json!({
                    "model_path": mp,
                    "default_generation_settings": {"n_ctx": 8192},
                }))
            }),
        )
        .route(
            "/lora-adapters",
            get(|State(s): State<CountingUpstream>| async move {
                s.lora_get_count.fetch_add(1, Ordering::SeqCst);
                Json(Value::Array(s.loras.lock().await.clone()))
            })
            .post(
                |State(s): State<CountingUpstream>, Json(body): Json<Value>| async move {
                    if let Some(arr) = body.as_array() {
                        let mut cur = s.loras.lock().await;
                        for upd in arr {
                            let id = upd.get("id").and_then(|v| v.as_i64()).unwrap_or(-1);
                            let sc = upd.get("scale").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            for item in cur.iter_mut() {
                                if item.get("id").and_then(|v| v.as_i64()) == Some(id) {
                                    item["scale"] = json!(sc);
                                }
                            }
                        }
                    }
                    Json(json!({"ok": true}))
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

#[tokio::test]
async fn caches_hit_and_invalidate_on_file_update_lora_mutation_and_model_switch() {
    let tmp = TempDir::new().unwrap();
    let model_a = tmp.path().join("model-a.gguf");
    let model_b = tmp.path().join("model-b.gguf");
    fs::write(&model_a, minimal_gguf_bytes(16, 0)).unwrap();
    fs::write(&model_b, minimal_gguf_bytes(32, 0)).unwrap();

    let (up_addr, upstream) = spawn_counting_upstream(model_a.clone()).await;

    let cfg = ZwaanConfig {
        engine_mode: "subprocess".into(),
        engine_backend: "reference".into(),
        llama_server_model: Some(model_a.to_string_lossy().into_owned()),
        llama_server_port: up_addr.port(),
        ..Default::default()
    };

    let state = AppState::new(DaemonOptions {
        config: cfg,
        config_path: tmp.path().join("config.json"),
        runtime_dir: tmp.path().join("rt"),
        repo_root: None,
        upstream_v1: format!("http://{up_addr}/v1"),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(5),
    });
    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();
    let base = format!("http://{gw_addr}");

    // First /api/status populates both GGUF and LoRA caches.
    let s1: Value = client
        .get(format!("{base}/api/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s1["n_layers"], 16);
    assert_eq!(upstream.lora_get_count.load(Ordering::SeqCst), 1);

    // Second /api/status + /api/loras must serve from cache (still 1 upstream fetch!).
    let s2: Value = client
        .get(format!("{base}/api/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s2["n_layers"], 16);
    let l1: Value = client
        .get(format!("{base}/api/loras"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(l1["adapters"][0]["scale"], 1.0);
    assert_eq!(upstream.lora_get_count.load(Ordering::SeqCst), 1);
    let (gguf_hits, gguf_misses, lora_hits, lora_misses) = state.cache.read().await.stats();
    assert_eq!((gguf_hits, gguf_misses), (1, 1));
    assert_eq!((lora_hits, lora_misses), (2, 1));

    // Update model-a.gguf on disk -> GGUF cache must auto-invalidate on len/mtime change.
    fs::write(&model_a, minimal_gguf_bytes(24, 64)).unwrap();
    let s3: Value = client
        .get(format!("{base}/api/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s3["n_layers"], 24);

    // Mutate LoRA scale via POST /api/loras -> LoRA cache must invalidate and re-fetch.
    let set_resp: Value = client
        .post(format!("{base}/api/loras"))
        .json(&json!({"adapters": [{"id": 0, "scale": 0.4}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(set_resp["ok"], true);
    assert_eq!(set_resp["adapters"][0]["scale"], 0.4);
    assert_eq!(upstream.lora_get_count.load(Ordering::SeqCst), 2);

    // Switch model -> all caches invalidated; next /api/status reflects model-b (32 layers).
    *upstream.model_path.lock().await = model_b.clone();
    let sw = client
        .post(format!("{base}/api/models/switch"))
        .json(&json!({"model_path": model_b.to_string_lossy(), "enable_vision": false}))
        .send()
        .await
        .unwrap();
    assert!(sw.status().is_success());

    let s4: Value = client
        .get(format!("{base}/api/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s4["n_layers"], 32);
    assert_eq!(upstream.lora_get_count.load(Ordering::SeqCst), 3);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn memory_fit_refusal_does_not_spawn_backend_process() {
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    use zwaan_core::hw_discovery::GpuBackendKind;
    use zwaan_core::telemetry::GpuTelemetry;
    use zwaand::supervisor::{BackendState, ProcessSupervisor};

    let tmp = TempDir::new().unwrap();
    let model = tmp.path().join("oversized.gguf");
    let marker = tmp.path().join("started");
    let fake_backend = tmp.path().join("llama-server");
    fs::write(
        &fake_backend,
        format!(
            "#!/bin/sh\nif [ \"$1\" = \"--model\" ]; then touch '{}'; fi\nexit 1\n",
            marker.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&fake_backend, fs::Permissions::from_mode(0o755)).unwrap();
    let put_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let mut hdr = b"GGUF".to_vec();
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes()); // tensor count
    hdr.extend_from_slice(&1u64.to_le_bytes()); // metadata count
    put_str(&mut hdr, "general.architecture");
    hdr.extend_from_slice(&8u32.to_le_bytes()); // string
    put_str(&mut hdr, "future_unknown");
    put_str(&mut hdr, "token_embd.weight");
    hdr.extend_from_slice(&1u32.to_le_bytes()); // one tensor dimension
    hdr.extend_from_slice(&600_000_000_000u64.to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes()); // F16
    hdr.extend_from_slice(&0u64.to_le_bytes()); // offset
    let mut sparse = fs::File::create(&model).unwrap();
    sparse.write_all(&hdr).unwrap();
    sparse.set_len(1_200_000_004_096).unwrap();
    drop(sparse);

    let sup = ProcessSupervisor::new(true, tmp.path().join("runtime"), None);
    let cfg = ZwaanConfig {
        engine_mode: "subprocess".into(),
        engine_backend: "reference".into(),
        llama_server_model: Some(model.to_string_lossy().into_owned()),
        llama_server_bin: Some(fake_backend.to_string_lossy().into_owned()),
        memory_fit_preflight: true,
        lora_auto_discover: false,
        device_mode: "cuda".into(),
        ..Default::default()
    };
    let gpu = GpuTelemetry::simulated(4096.0, GpuBackendKind::Cuda, false);
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let err = sup
        .launch_from_config(
            &cfg,
            &gpu,
            Some(32_768.0),
            &client,
            "http://127.0.0.1:9",
            Duration::from_secs(1),
        )
        .await
        .unwrap_err();
    assert!(
        err.contains("Memory Fit preflight rejected before launch"),
        "{err}"
    );
    let status = sup.status().await;
    assert_eq!(status.state, BackendState::Error);
    assert!(status.pid.is_none());
    assert!(
        !marker.exists(),
        "backend was started despite failed preflight"
    );

    // Positive control: legacy configuration reaches the stub on the same fixture.
    let legacy = ZwaanConfig {
        memory_fit_preflight: false,
        ..cfg
    };
    let legacy_res = sup
        .launch_from_config(
            &legacy,
            &gpu,
            Some(32_768.0),
            &client,
            "http://127.0.0.1:9",
            Duration::from_secs(5),
        )
        .await;
    assert!(
        marker.exists(),
        "instrumented legacy backend did not start: {legacy_res:?}"
    );
}
