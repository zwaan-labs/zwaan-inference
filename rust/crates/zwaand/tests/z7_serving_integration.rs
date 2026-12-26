//! Comprehensive end-to-end integration tests for Z7.1 native in-process serving in `zwaand`.
//!
//! Uses a real `build_router` TCP HTTP server + real `SchedulerWorker` backed by a deterministic
//! mock `BatchEngine` and `TextCodec` (zero GPU/GGUF/subprocess dependency).

use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use serde_json::{json, Value};
use tempfile::TempDir;
use zwaan_core::config::ZwaanConfig;
use zwaan_core::engine::{
    ChatMessage, EngineError, EngineResult, EngineStatus, PagedKvStats, SamplingExParams,
};
use zwaan_core::scheduler::{
    start_scheduler_worker, BatchEngine, EngineCapsSnapshot, ExecStatsSnapshot, SchedulerConfig,
};
use zwaand::inprocess::{
    extract_chat_messages, format_fallback_chat, render_chat_prompt, TextCodec,
};
use zwaand::{build_router, AppState, DaemonOptions};

struct MockCodec {
    fail_template: bool,
}

impl TextCodec for MockCodec {
    fn tokenize(
        &self,
        text: &str,
        _add_special: bool,
        _parse_special: bool,
    ) -> Result<Vec<i32>, String> {
        let count = text.split_whitespace().count().max(1);
        Ok((0..count).map(|i| 10 + (i as i32)).collect())
    }

    fn token_to_piece_bytes(&self, token: i32, _special: bool) -> Result<Vec<u8>, String> {
        let piece = match token {
            100 => "A ",
            101 => "B ",
            102 => "STOP ",
            103 => "C ",
            _ => "ok ",
        };
        Ok(piece.as_bytes().to_vec())
    }

    fn apply_chat_template(
        &self,
        _tmpl_override: Option<&str>,
        messages: &[ChatMessage],
        add_assistant: bool,
    ) -> Result<String, String> {
        if self.fail_template {
            return Err("template render error".into());
        }
        let mut out = String::new();
        for m in messages {
            out.push_str(&format!("<|{}|> {} ", m.role, m.content));
        }
        if add_assistant {
            out.push_str("<|assistant|>");
        }
        Ok(out)
    }
}

struct MockBatchEngine {
    n_ctx: usize,
    n_seq_max: usize,
    next_seq: i32,
    seq_pos: HashMap<i32, i32>,
    eval_delay: Duration,
    tokens_to_emit: Vec<i32>,
    eog_token: i32,
    sample_count: HashMap<i32, usize>,
    last_seq_eval: Option<i32>,
    active_seqs: Arc<AtomicUsize>,
    destroyed_seqs: Arc<AtomicUsize>,
}

impl MockBatchEngine {
    fn new(
        n_ctx: usize,
        n_seq_max: usize,
        eval_delay: Duration,
        tokens_to_emit: Vec<i32>,
    ) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let active = Arc::new(AtomicUsize::new(0));
        let destroyed = Arc::new(AtomicUsize::new(0));
        (
            Self {
                n_ctx,
                n_seq_max,
                next_seq: 0,
                seq_pos: HashMap::new(),
                eval_delay,
                tokens_to_emit,
                eog_token: 2,
                sample_count: HashMap::new(),
                last_seq_eval: None,
                active_seqs: Arc::clone(&active),
                destroyed_seqs: Arc::clone(&destroyed),
            },
            active,
            destroyed,
        )
    }
}

impl BatchEngine for MockBatchEngine {
    fn caps(&self) -> EngineCapsSnapshot {
        EngineCapsSnapshot {
            backend_name: "cpu".into(),
            n_ctx: self.n_ctx,
            n_ubatch: 128,
            n_seq_max: self.n_seq_max,
            vocab_size: 1024,
            kv_row_bytes_all_layers: 16,
            kv_token_capacity: self.n_ctx,
            ..Default::default()
        }
    }

    fn seq_create(&mut self) -> EngineResult<i32> {
        if self.seq_pos.len() >= self.n_seq_max {
            return Err(EngineError::Native {
                status: EngineStatus::InvalidArgument,
                message: "no free seq slots".into(),
            });
        }
        let id = self.next_seq;
        self.next_seq += 1;
        self.seq_pos.insert(id, -1);
        self.sample_count.insert(id, 0);
        self.active_seqs.fetch_add(1, Ordering::Relaxed);
        Ok(id)
    }

    fn seq_destroy(&mut self, seq_id: i32) -> EngineResult<()> {
        if self.seq_pos.remove(&seq_id).is_some() {
            self.sample_count.remove(&seq_id);
            self.active_seqs.fetch_sub(1, Ordering::Relaxed);
            self.destroyed_seqs.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn seq_reset(&mut self, seq_id: i32) -> EngineResult<()> {
        self.seq_pos.insert(seq_id, -1);
        self.sample_count.insert(seq_id, 0);
        Ok(())
    }

    fn seq_set_seed(&mut self, _seq_id: i32, _seed: u32) -> EngineResult<()> {
        Ok(())
    }

    fn seq_fork_prefix(
        &mut self,
        _src_seq_id: i32,
        _dst_seq_id: i32,
        _prefix_len: i32,
    ) -> EngineResult<i32> {
        Ok(0)
    }

    fn eval_batch(
        &mut self,
        _tokens: &[i32],
        positions: &[i32],
        seq_ids: &[i32],
        logits_mask: &[u8],
    ) -> EngineResult<()> {
        if !self.eval_delay.is_zero() {
            std::thread::sleep(self.eval_delay);
        }
        for (&pos, &sid) in positions.iter().zip(seq_ids.iter()) {
            let entry = self.seq_pos.entry(sid).or_insert(-1);
            if pos > *entry {
                *entry = pos;
            }
        }
        self.last_seq_eval = logits_mask
            .iter()
            .zip(seq_ids.iter())
            .rev()
            .find(|(&m, _)| m != 0)
            .map(|(_, &sid)| sid);
        Ok(())
    }

    fn sample_next_ex(
        &mut self,
        _output_index: i32,
        _params: &SamplingExParams,
        _recent_tokens: &[i32],
    ) -> EngineResult<(i32, bool)> {
        let sid = self.last_seq_eval.unwrap_or(0);
        let cnt = self.sample_count.entry(sid).or_insert(0);
        let idx = *cnt;
        *cnt += 1;
        if let Some(&tok) = self.tokens_to_emit.get(idx) {
            Ok((tok, tok == self.eog_token))
        } else {
            Ok((self.eog_token, true))
        }
    }

    fn is_eog(&self, token: i32) -> bool {
        token == self.eog_token
    }

    fn is_invalid(&self) -> bool {
        false
    }

    fn kv_seq_pos_max(&self, seq_id: i32) -> EngineResult<i32> {
        Ok(*self.seq_pos.get(&seq_id).unwrap_or(&-1))
    }

    fn kv_rollback(&mut self, seq_id: i32, pos_min: i32, _pos_max: i32) -> EngineResult<()> {
        if let Some(p) = self.seq_pos.get_mut(&seq_id) {
            *p = (*p).min(pos_min - 1);
        }
        Ok(())
    }

    fn exec_stats(&self) -> ExecStatsSnapshot {
        ExecStatsSnapshot::default()
    }

    fn paged_stats(&self) -> Option<PagedKvStats> {
        None
    }

    fn reset_all(&mut self) -> EngineResult<()> {
        self.seq_pos.clear();
        Ok(())
    }

    fn recreate_context(&mut self) -> EngineResult<()> {
        self.seq_pos.clear();
        Ok(())
    }
}

async fn spawn_server(state: AppState) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, task)
}

struct MockOpts<'a> {
    model_name: &'a str,
    n_ctx: usize,
    max_seqs: usize,
    eval_delay: Duration,
    tokens: Vec<i32>,
    fail_template: bool,
    has_chat_template: bool,
}

async fn attach_mock(state: &AppState, opts: MockOpts<'_>) -> (Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let (eng, active, destroyed) =
        MockBatchEngine::new(opts.n_ctx, opts.max_seqs, opts.eval_delay, opts.tokens);
    let sched_cfg = SchedulerConfig {
        max_active_seqs: opts.max_seqs,
        max_batch_tokens: 128,
        prefill_chunk_size: 64,
        max_queue_depth: 16,
        output_buffer_capacity: 64,
        ..Default::default()
    };
    let worker = start_scheduler_worker(eng, sched_cfg).unwrap();
    let rt = state.inprocess.as_ref().unwrap();
    rt.attach_scheduler_for_test(
        opts.model_name.to_string(),
        opts.n_ctx as u32,
        Arc::new(MockCodec {
            fail_template: opts.fail_template,
        }),
        opts.has_chat_template,
        worker,
        64,
    )
    .await;
    state.backend_healthy.store(true, Ordering::Release);
    (active, destroyed)
}

fn make_opts(tmp: &TempDir, cfg: ZwaanConfig) -> DaemonOptions {
    DaemonOptions {
        config: cfg,
        config_path: tmp.path().join("config.json"),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:1/v1".into(),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(2),
    }
}

fn write_synthetic_gguf(path: &std::path::Path, arch: &str, extra_kv: &[(&str, u32)]) {
    let mut buf = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&((1 + extra_kv.len()) as u64).to_le_bytes());
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, arch);
    for &(k, v) in extra_kv {
        push_str(&mut buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, buf).unwrap();
}

#[tokio::test]
async fn ready_transitions_unload_request_id_auth_and_metrics() {
    let tmp = TempDir::new().unwrap();
    let secret = "z7_super_secret_token_987654";
    let cfg = ZwaanConfig {
        api_token: Some(secret.into()),
        ..Default::default()
    };
    let state = AppState::new(make_opts(&tmp, cfg)).with_max_tokens_limit(256);
    let (addr, server) = spawn_server(state.clone()).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 1. /health is 200 unauthenticated; /ready is 503 unauthenticated when unloaded.
    let h = client.get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(h.status(), StatusCode::OK);
    let generated_rid = h
        .headers()
        .get("x-request-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(generated_rid.starts_with("req-"));

    let r_unloaded = client
        .get(format!("{base}/ready"))
        .header("x-request-id", "probe-123")
        .send()
        .await
        .unwrap();
    assert_eq!(r_unloaded.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        r_unloaded.headers().get("x-request-id").unwrap(),
        "probe-123"
    );
    let r_json: Value = r_unloaded.json().await.unwrap();
    assert_eq!(r_json["ready"], false);
    assert_eq!(r_json["reason"], "model_not_loaded");
    assert_eq!(r_json["request_id"], "probe-123");

    // 2. Invalid/injection X-Request-Id is replaced by a generated safe ID.
    let r_bad_id = client
        .get(format!("{base}/health"))
        .header("x-request-id", "bad header with spaces")
        .send()
        .await
        .unwrap();
    let safe_id = r_bad_id
        .headers()
        .get("x-request-id")
        .unwrap()
        .to_str()
        .unwrap();
    assert_ne!(safe_id, "bad header with spaces");
    assert!(safe_id.starts_with("req-"));

    // 3. Auth rejects missing/wrong token across /v1/*, /api/*, and /metrics without leaking secret.
    for ep in ["/v1/models", "/api/status", "/api/metrics", "/metrics"] {
        let resp = client
            .get(format!("{base}{ep}"))
            .bearer_auth("wrong_token")
            .header("x-request-id", "auth-check-1")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "ep={ep}");
        assert_eq!(resp.headers().get("x-request-id").unwrap(), "auth-check-1");
        let text = resp.text().await.unwrap();
        assert!(!text.contains(secret), "secret leaked on {ep}");
        let v: Value = serde_json::from_str(&text).unwrap();
        if ep.starts_with("/v1/") {
            assert_eq!(v["error"]["request_id"], "auth-check-1");
        } else {
            assert_eq!(v["request_id"], "auth-check-1");
        }
    }

    // 4. Attach mock native scheduler -> /ready returns 200, /v1/models & /v1/models/{id} work.
    attach_mock(
        &state,
        MockOpts {
            model_name: "z7-test-model",
            n_ctx: 128,
            max_seqs: 4,
            eval_delay: Duration::from_millis(0),
            tokens: vec![100, 101, 102, 103],
            fail_template: false,
            has_chat_template: true,
        },
    )
    .await;
    let r_ready = client.get(format!("{base}/ready")).send().await.unwrap();
    assert_eq!(r_ready.status(), StatusCode::OK);
    let r_ready_json: Value = r_ready.json().await.unwrap();
    assert_eq!(r_ready_json["ready"], true);
    assert_eq!(r_ready_json["model_name"], "z7-test-model");

    let m_ok = client
        .get(format!("{base}/v1/models/z7-test-model"))
        .bearer_auth(secret)
        .send()
        .await
        .unwrap();
    assert_eq!(m_ok.status(), StatusCode::OK);
    let m_404 = client
        .get(format!("{base}/v1/models/nope"))
        .bearer_auth(secret)
        .send()
        .await
        .unwrap();
    assert_eq!(m_404.status(), StatusCode::NOT_FOUND);

    // 5. /v1/embeddings fails closed with typed 501 (never proxies to dead subprocess URL).
    let emb = client
        .post(format!("{base}/v1/embeddings"))
        .bearer_auth(secret)
        .json(&json!({"input": "hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(emb.status(), StatusCode::NOT_IMPLEMENTED);
    let emb_json: Value = emb.json().await.unwrap();
    assert_eq!(emb_json["error"]["code"], "unsupported_endpoint");
    assert!(emb_json["error"]["request_id"].is_string());

    // 6. Non-stream & SSE chat completion + stop sequence + include_usage + exact prompt token parity.
    let msgs_json = json!([
        {"role": "system", "content": "Be concise"},
        {"role": "user", "content": "Say hi"}
    ]);
    let chat_resp: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(secret)
        .json(&json!({
            "messages": msgs_json,
            "max_tokens": 8,
            "stop": ["STOP"]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let expected_prompt_tokens = {
        let codec = MockCodec {
            fail_template: false,
        };
        let msgs = extract_chat_messages(msgs_json.as_array().unwrap());
        let (rendered, used_fb) = render_chat_prompt(&codec, true, &msgs, true).unwrap();
        assert!(!used_fb);
        codec.tokenize(&rendered, true, true).unwrap().len()
    };
    assert_eq!(chat_resp["usage"]["prompt_tokens"], expected_prompt_tokens);
    assert_eq!(chat_resp["choices"][0]["finish_reason"], "stop");
    let content = chat_resp["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    assert_eq!(content, "A B ");
    assert!(!content.contains("STOP"));

    let sse_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(secret)
        .json(&json!({
            "messages": msgs_json,
            "max_tokens": 2,
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text = sse_resp.text().await.unwrap();
    assert!(sse_text.contains("\"finish_reason\":\"length\""));
    assert!(sse_text.contains("\"completion_tokens\":2"));
    assert!(sse_text.contains("data: [DONE]"));

    // 7. Metrics JSON and Prometheus text reflect admitted/completed/rejected counts off hot path.
    let met_json: Value = client
        .get(format!("{base}/api/metrics"))
        .bearer_auth(secret)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(met_json["model_ready"], true);
    assert!(met_json["requests"]["completed_total"].as_u64().unwrap() >= 2);
    assert!(
        met_json["requests"]["rejected_auth_total"]
            .as_u64()
            .unwrap()
            >= 4
    );
    assert!(met_json["latency"]["e2e_ms"]["count"].as_u64().unwrap() >= 2);

    let prom = client
        .get(format!("{base}/metrics"))
        .bearer_auth(secret)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(prom.contains("zwaand_model_ready 1"));
    assert!(prom.contains("zwaand_requests_total{outcome=\"completed\"}"));
    assert!(prom.contains("zwaand_ttft_ms_bucket"));

    // 8. POST /api/models/unload releases model cleanly and transitions /ready -> 503.
    let unload = client
        .post(format!("{base}/api/models/unload"))
        .bearer_auth(secret)
        .send()
        .await
        .unwrap();
    assert_eq!(unload.status(), StatusCode::OK);
    let r_after = client.get(format!("{base}/ready")).send().await.unwrap();
    assert_eq!(r_after.status(), StatusCode::SERVICE_UNAVAILABLE);
    let r_after_json: Value = r_after.json().await.unwrap();
    assert_eq!(r_after_json["reason"], "model_unloaded");

    let st_after: Value = client
        .get(format!("{base}/api/status"))
        .bearer_auth(secret)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st_after["backend_ok"], false);
    assert_eq!(st_after["model_path"], "");

    server.abort();
}

#[tokio::test]
async fn remote_host_without_token_fails_closed() {
    let tmp = TempDir::new().unwrap();
    let cfg = ZwaanConfig {
        host: "0.0.0.0".into(),
        api_token: None,
        ..Default::default()
    };
    let state = AppState::new(make_opts(&tmp, cfg));
    let (addr, server) = spawn_server(state).await;
    let resp = reqwest::Client::new()
        .get(format!("http://{addr}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    server.abort();
}

#[tokio::test]
async fn body_limits_malformed_json_token_limits_and_backpressure_retry_after() {
    let tmp = TempDir::new().unwrap();
    let cfg = ZwaanConfig {
        max_queue_depth: 1,
        ..Default::default()
    };
    let state = AppState::new(make_opts(&tmp, cfg))
        .with_max_body_bytes(256)
        .with_max_tokens_limit(64);
    attach_mock(
        &state,
        MockOpts {
            model_name: "limits-model",
            n_ctx: 32,
            max_seqs: 2,
            eval_delay: Duration::from_millis(60),
            tokens: vec![100, 101, 103, 100, 101],
            fail_template: false,
            has_chat_template: false,
        },
    )
    .await;
    let (addr, server) = spawn_server(state.clone()).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 413 on oversized /v1/* body with typed OpenAI error + request_id.
    let big = json!({"prompt": "x".repeat(512), "max_tokens": 4});
    let r_413 = client
        .post(format!("{base}/v1/completions"))
        .header("x-request-id", "big-1")
        .json(&big)
        .send()
        .await
        .unwrap();
    assert_eq!(r_413.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let v_413: Value = r_413.json().await.unwrap();
    assert_eq!(v_413["error"]["code"], "request_body_too_large");
    assert_eq!(v_413["error"]["request_id"], "big-1");

    // 400 on malformed JSON, empty messages, max_tokens=0, max_tokens>limit, max_tokens>n_ctx.
    let r_bad_json = client
        .post(format!("{base}/v1/completions"))
        .header("content-type", "application/json")
        .body("{not valid json")
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad_json.status(), StatusCode::BAD_REQUEST);
    let v_bad: Value = r_bad_json.json().await.unwrap();
    assert_eq!(v_bad["error"]["code"], "invalid_json");

    let r_empty = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": [], "max_tokens": 4}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_empty.status(), StatusCode::BAD_REQUEST);

    for (max_tok, expected_code) in [
        (0, "invalid_value"),
        (99, "invalid_value"),
        (40, "context_length_exceeded"),
    ] {
        let r = client
            .post(format!("{base}/v1/completions"))
            .json(&json!({"prompt": "hi", "max_tokens": max_tok}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"]["code"], expected_code);
    }

    // prompt + max_tokens > n_ctx (32) rejected without silent truncation.
    let long_prompt = "w ".repeat(20);
    let r_ctx = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({"prompt": long_prompt, "max_tokens": 20}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ctx.status(), StatusCode::BAD_REQUEST);
    let v_ctx: Value = r_ctx.json().await.unwrap();
    assert_eq!(v_ctx["error"]["code"], "context_length_exceeded");

    // 429 + Retry-After when bounded queue is full.
    let c1 = client.clone();
    let b1 = base.clone();
    let slow = tokio::spawn(async move {
        c1.post(format!("{b1}/v1/completions"))
            .json(&json!({"prompt": "hello", "max_tokens": 4}))
            .send()
            .await
            .unwrap()
            .status()
    });
    tokio::time::sleep(Duration::from_millis(25)).await;
    let r_429 = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({"prompt": "second", "max_tokens": 4}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_429.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(r_429.headers().get("retry-after").is_some());
    let v_429: Value = r_429.json().await.unwrap();
    assert_eq!(v_429["error"]["code"], "queue_full");
    assert_eq!(slow.await.unwrap(), StatusCode::OK);

    server.abort();
}

#[tokio::test]
async fn timeout_disconnect_cancel_isolation_and_graceful_shutdown_drain() {
    let tmp = TempDir::new().unwrap();
    let cfg = ZwaanConfig {
        max_queue_depth: 4,
        ..Default::default()
    };
    let state = AppState::new(make_opts(&tmp, cfg)).with_request_timeout(Duration::from_millis(90));
    let (active_seqs, destroyed_seqs) = attach_mock(
        &state,
        MockOpts {
            model_name: "timeout-model",
            n_ctx: 128,
            max_seqs: 4,
            eval_delay: Duration::from_millis(45),
            tokens: vec![100; 20],
            fail_template: false,
            has_chat_template: false,
        },
    )
    .await;
    let (addr, server) = spawn_server(state.clone()).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 1. Non-stream timeout returns 504 with typed OpenAI error + request_id and reclaims slot.
    let r_to = client
        .post(format!("{base}/v1/completions"))
        .header("x-request-id", "timeout-1")
        .json(&json!({"prompt": "slow", "max_tokens": 10}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_to.status(), StatusCode::GATEWAY_TIMEOUT);
    let v_to: Value = r_to.json().await.unwrap();
    assert_eq!(v_to["error"]["code"], "request_timeout");
    assert_eq!(v_to["error"]["request_id"], "timeout-1");

    // 2. Streaming timeout emits request_timeout SSE error + [DONE].
    let sse_to = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({"prompt": "slow", "max_tokens": 10, "stream": true}))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(sse_to.contains("\"code\":\"request_timeout\""));
    assert!(sse_to.contains("data: [DONE]"));

    // 3. Non-stream client disconnect cancels request and reclaims sequence slot cleanly.
    let _ = tokio::time::timeout(
        Duration::from_millis(20),
        client
            .post(format!("{base}/v1/completions"))
            .json(&json!({"prompt": "drop-me", "max_tokens": 10}))
            .send(),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(active_seqs.load(Ordering::Relaxed), 0);
    assert!(destroyed_seqs.load(Ordering::Relaxed) >= 3);

    // 4. Graceful shutdown drain waits for in-flight request while rejecting new ones with 503.
    let state2 = AppState::new(make_opts(
        &tmp,
        ZwaanConfig {
            max_queue_depth: 4,
            ..Default::default()
        },
    ));
    attach_mock(
        &state2,
        MockOpts {
            model_name: "drain-model",
            n_ctx: 128,
            max_seqs: 2,
            eval_delay: Duration::from_millis(35),
            tokens: vec![100, 101],
            fail_template: false,
            has_chat_template: false,
        },
    )
    .await;
    let (addr2, server2) = spawn_server(state2.clone()).await;
    let base2 = format!("http://{addr2}");
    let c = client.clone();
    let b = base2.clone();
    let inflight = tokio::spawn(async move {
        c.post(format!("{b}/v1/completions"))
            .json(&json!({"prompt": "drain", "max_tokens": 2}))
            .send()
            .await
            .unwrap()
            .status()
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let drain_state = state2.clone();
    let drain_task = tokio::spawn(async move {
        drain_state
            .begin_shutdown_drain(Duration::from_secs(2))
            .await
    });
    tokio::time::sleep(Duration::from_millis(10)).await;

    let r_ready_drain = client.get(format!("{base2}/ready")).send().await.unwrap();
    assert_eq!(r_ready_drain.status(), StatusCode::SERVICE_UNAVAILABLE);
    let r_new = client
        .post(format!("{base2}/v1/completions"))
        .json(&json!({"prompt": "new", "max_tokens": 1}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_new.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(r_new.headers().get("retry-after").is_some());

    assert_eq!(inflight.await.unwrap(), StatusCode::OK);
    assert!(
        drain_task.await.unwrap(),
        "in-flight request should drain cleanly"
    );

    server.abort();
    server2.abort();
}

#[tokio::test]
async fn switch_preflight_rejection_preserves_live_model_and_chat_template_parity() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("config.json");
    let cfg = ZwaanConfig {
        embeddings: true,
        ..Default::default()
    };
    cfg.save_atomic(&cfg_path).unwrap();
    let state = AppState::new(DaemonOptions {
        config: cfg,
        config_path: cfg_path.clone(),
        runtime_dir: tmp.path().to_path_buf(),
        repo_root: None,
        upstream_v1: "http://127.0.0.1:1/v1".into(),
        manage_backend: false,
        disable_live_telemetry: true,
        switch_ready_timeout: Duration::from_secs(2),
    });
    attach_mock(
        &state,
        MockOpts {
            model_name: "live-model",
            n_ctx: 128,
            max_seqs: 2,
            eval_delay: Duration::from_millis(0),
            tokens: vec![100],
            fail_template: true,
            has_chat_template: true,
        },
    )
    .await;
    let (addr, server) = spawn_server(state.clone()).await;
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // Switching to unsupported native embeddings feature must return 422 and keep live-model READY.
    let bad_gguf = tmp.path().join("other.gguf");
    write_synthetic_gguf(&bad_gguf, "qwen2", &[("qwen2.block_count", 4)]);
    let sw = client
        .post(format!("{base}/api/models/switch"))
        .json(&json!({"model_path": bad_gguf.to_string_lossy(), "enable_vision": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(sw.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let sw_json: Value = sw.json().await.unwrap();
    assert_eq!(sw_json["rejected"], true);
    assert_eq!(sw_json["rolled_back"], false);
    assert_eq!(
        client
            .get(format!("{base}/ready"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );

    // Chat template failure on a model declaring has_chat_template=true fails closed (400), never silently falls back.
    let r_tmpl = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_tmpl.status(), StatusCode::BAD_REQUEST);

    // Direct helper parity: fallback formatter only runs when has_chat_template=false.
    let msgs = extract_chat_messages(&[
        json!({"role": "user", "content": [{"type": "text", "text": "hello"}]}),
    ]);
    let codec_fail = MockCodec {
        fail_template: true,
    };
    assert!(render_chat_prompt(&codec_fail, true, &msgs, true).is_err());
    let (fb, used_fb) = render_chat_prompt(&codec_fail, false, &msgs, true).unwrap();
    assert!(used_fb);
    assert_eq!(fb, format_fallback_chat(&msgs));

    // inprocess_paged_kv rejects SWA GGUF fail-closed during preflight.
    let swa_gguf = tmp.path().join("swa.gguf");
    write_synthetic_gguf(
        &swa_gguf,
        "gemma3",
        &[
            ("gemma3.block_count", 6),
            ("gemma3.attention.sliding_window", 512),
        ],
    );
    let swa_cfg = ZwaanConfig {
        llama_server_model: Some(swa_gguf.to_string_lossy().into_owned()),
        inprocess_paged_kv: true,
        device_mode: "cpu".into(),
        ..Default::default()
    };
    let err = state
        .inprocess
        .as_ref()
        .unwrap()
        .preflight_config(
            &swa_cfg,
            &zwaan_core::telemetry::GpuTelemetry::cpu_only(),
            Some(16_384.0),
            None,
        )
        .await
        .unwrap_err();
    assert!(err.contains("sliding-window"), "unexpected err: {err}");

    server.abort();
}
