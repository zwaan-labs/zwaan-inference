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

fn write_minimal_moe_gguf(path: &std::path::Path, n_embd: u32, n_exp: u32, n_used: u32) {
    let mut buf = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes()); // gate_exps, up_exps, down_exps
    buf.extend_from_slice(&6u64.to_le_bytes());
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "qwen2moe");
    for (k, v) in [
        ("qwen2moe.block_count", 4u32),
        ("qwen2moe.embedding_length", n_embd),
        ("qwen2moe.attention.head_count_kv", 2u32),
        ("qwen2moe.expert_count", n_exp),
        ("qwen2moe.expert_used_count", n_used),
    ] {
        push_str(&mut buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let mut offset = 0u64;
    for tname in [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
    ] {
        push_str(&mut buf, tname);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&u64::from(n_embd).to_le_bytes());
        buf.extend_from_slice(&u64::from(n_embd).to_le_bytes());
        buf.extend_from_slice(&u64::from(n_exp).to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // Q4_0
        buf.extend_from_slice(&offset.to_le_bytes());
        offset += 64;
    }
    buf.resize(buf.len() + 4096, 0u8);
    fs::write(path, buf).unwrap();
}

struct MoeMockCodec;

impl zwaand::inprocess::TextCodec for MoeMockCodec {
    fn tokenize(
        &self,
        text: &str,
        _add_special: bool,
        _parse_special: bool,
    ) -> Result<Vec<i32>, String> {
        let count = text.split_whitespace().count().max(1);
        Ok((0..count).map(|i| 20 + i as i32).collect())
    }

    fn token_to_piece_bytes(&self, token: i32, _special: bool) -> Result<Vec<u8>, String> {
        Ok(match token {
            100 => b"MoE ".to_vec(),
            101 => b"ok".to_vec(),
            _ => Vec::new(),
        })
    }

    fn apply_chat_template(
        &self,
        _tmpl_override: Option<&str>,
        messages: &[zwaan_core::engine::ChatMessage],
        add_assistant: bool,
    ) -> Result<String, String> {
        let mut s = String::new();
        for m in messages {
            s.push_str(&format!("<|{}:{}> ", m.role, m.content));
        }
        if add_assistant {
            s.push_str("<|assistant|>");
        }
        Ok(s)
    }
}

struct MoeMockEngine {
    seq_pos: std::collections::HashMap<i32, i32>,
    sample_idx: std::collections::HashMap<i32, usize>,
    next_seq: i32,
}

impl zwaan_core::scheduler::BatchEngine for MoeMockEngine {
    fn caps(&self) -> zwaan_core::scheduler::EngineCapsSnapshot {
        zwaan_core::scheduler::EngineCapsSnapshot {
            backend_name: "cpu".into(),
            n_ctx: 256,
            n_ubatch: 64,
            n_seq_max: 2,
            vocab_size: 512,
            kv_row_bytes_all_layers: 16,
            kv_token_capacity: 256,
            ..Default::default()
        }
    }

    fn seq_create(&mut self) -> zwaan_core::engine::EngineResult<i32> {
        let id = self.next_seq;
        self.next_seq += 1;
        self.seq_pos.insert(id, -1);
        self.sample_idx.insert(id, 0);
        Ok(id)
    }

    fn seq_destroy(&mut self, seq_id: i32) -> zwaan_core::engine::EngineResult<()> {
        self.seq_pos.remove(&seq_id);
        self.sample_idx.remove(&seq_id);
        Ok(())
    }

    fn seq_reset(&mut self, seq_id: i32) -> zwaan_core::engine::EngineResult<()> {
        self.seq_pos.insert(seq_id, -1);
        self.sample_idx.insert(seq_id, 0);
        Ok(())
    }

    fn seq_set_seed(&mut self, _seq_id: i32, _seed: u32) -> zwaan_core::engine::EngineResult<()> {
        Ok(())
    }

    fn seq_fork_prefix(
        &mut self,
        _src_seq_id: i32,
        _dst_seq_id: i32,
        _prefix_len: i32,
    ) -> zwaan_core::engine::EngineResult<i32> {
        Ok(0)
    }

    fn eval_batch(
        &mut self,
        _tokens: &[i32],
        positions: &[i32],
        seq_ids: &[i32],
        _logits_mask: &[u8],
    ) -> zwaan_core::engine::EngineResult<()> {
        for (&pos, &sid) in positions.iter().zip(seq_ids.iter()) {
            let e = self.seq_pos.entry(sid).or_insert(-1);
            *e = (*e).max(pos);
        }
        Ok(())
    }

    fn sample_next_ex(
        &mut self,
        _output_index: i32,
        _params: &zwaan_core::engine::SamplingExParams,
        _recent_tokens: &[i32],
    ) -> zwaan_core::engine::EngineResult<(i32, bool)> {
        let key = self.seq_pos.keys().next().copied().unwrap_or(0);
        let cnt = self.sample_idx.entry(key).or_insert(0);
        let tok = [100, 101, 2].get(*cnt).copied().unwrap_or(2);
        *cnt += 1;
        Ok((tok, tok == 2))
    }

    fn is_eog(&self, token: i32) -> bool {
        token == 2
    }

    fn is_invalid(&self) -> bool {
        false
    }

    fn kv_seq_pos_max(&self, seq_id: i32) -> zwaan_core::engine::EngineResult<i32> {
        Ok(*self.seq_pos.get(&seq_id).unwrap_or(&-1))
    }

    fn kv_rollback(
        &mut self,
        seq_id: i32,
        pos_min: i32,
        _pos_max: i32,
    ) -> zwaan_core::engine::EngineResult<()> {
        if let Some(p) = self.seq_pos.get_mut(&seq_id) {
            *p = (*p).min(pos_min - 1);
        }
        Ok(())
    }

    fn exec_stats(&self) -> zwaan_core::scheduler::ExecStatsSnapshot {
        zwaan_core::scheduler::ExecStatsSnapshot::default()
    }

    fn paged_stats(&self) -> Option<zwaan_core::engine::PagedKvStats> {
        None
    }

    fn reset_all(&mut self) -> zwaan_core::engine::EngineResult<()> {
        self.seq_pos.clear();
        Ok(())
    }

    fn recreate_context(&mut self) -> zwaan_core::engine::EngineResult<()> {
        self.seq_pos.clear();
        Ok(())
    }
}

#[tokio::test]
async fn moe_gguf_http_chat_and_api_chat_sse_and_fail_closed() {
    let tmp = TempDir::new().unwrap();
    let moe_path = tmp.path().join("tiny_qwen2moe.gguf");
    write_minimal_moe_gguf(&moe_path, 256, 4, 2);

    let cfg = ZwaanConfig {
        llama_server_model: Some(moe_path.to_string_lossy().into_owned()),
        device_mode: "cpu".into(),
        ..Default::default()
    };
    let state = AppState::new(DaemonOptions {
        config: cfg,
        config_path: tmp.path().join("config.json"),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:1/v1".into(),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(2),
    });

    // Real synthetic MoE GGUF layout must advertise routed MoE capability without dense downgrade.
    let layout = state
        .active_model_layout()
        .await
        .expect("synthetic MoE GGUF must parse");
    assert!(layout.capabilities.has_routed_moe());

    let eng = MoeMockEngine {
        seq_pos: std::collections::HashMap::new(),
        sample_idx: std::collections::HashMap::new(),
        next_seq: 0,
    };
    let worker = zwaan_core::scheduler::start_scheduler_worker(
        eng,
        zwaan_core::scheduler::SchedulerConfig {
            max_active_seqs: 2,
            max_batch_tokens: 64,
            prefill_chunk_size: 32,
            max_queue_depth: 8,
            output_buffer_capacity: 32,
            ..Default::default()
        },
    )
    .unwrap();
    let rt = state.inprocess.as_ref().unwrap();
    rt.attach_scheduler_for_test(
        "tiny-qwen2moe".into(),
        256,
        std::sync::Arc::new(MoeMockCodec),
        true,
        worker,
        32,
    )
    .await;
    state
        .backend_healthy
        .store(true, std::sync::atomic::Ordering::Release);

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. Non-streaming OpenAI /v1/chat/completions over synthetic MoE layout.
    let r_json = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "tiny-qwen2moe",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 8
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_json.status(), StatusCode::OK);
    let body_json: Value = r_json.json().await.unwrap();
    assert_eq!(body_json["choices"][0]["message"]["content"], "MoE ok");
    assert_eq!(body_json["usage"]["completion_tokens"], 3);

    // 2. Streaming SSE /v1/chat/completions emits delta + [DONE].
    let r_sse = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "tiny-qwen2moe",
            "messages": [{"role": "user", "content": "stream"}],
            "max_tokens": 8,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_sse.status(), StatusCode::OK);
    let sse_text = r_sse.text().await.unwrap();
    assert!(sse_text.contains("MoE "), "missing delta chunk: {sse_text}");
    assert!(
        sse_text.contains("data: [DONE]"),
        "missing [DONE] marker: {sse_text}"
    );

    // 3. Streaming /api/chat emits SSE token events and event: done.
    let r_api = client
        .post(format!("{base}/api/chat"))
        .json(&json!({
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_api.status(), StatusCode::OK);
    let api_text = r_api.text().await.unwrap();
    assert!(
        api_text.contains("event: done") && api_text.contains("\"finish_reason\":\"stop\""),
        "missing event: done in /api/chat response: {api_text}"
    );
    assert!(api_text.contains("MoE "), "missing MoE token: {api_text}");

    // 4. Unsupported in-process MoE knob (moe_top_k) still fails closed with HTTP 400 (Z10B-31).
    let r_bad = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "tiny-qwen2moe",
            "messages": [{"role": "user", "content": "hi"}],
            "moe_top_k": 1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad.status(), StatusCode::BAD_REQUEST);

    server.abort();
}
