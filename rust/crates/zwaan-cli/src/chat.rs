use std::io::{self, BufRead, Write};
use std::time::Instant;

use futures_util::StreamExt;
use serde_json::{json, Value};

pub struct ChatOptions {
    pub daemon_url: String,
    pub api_token: Option<String>,
    pub prompt: Vec<String>,
    pub system: Option<String>,
    pub temperature: f64,
    pub routing: String,
    pub moe_top_k: u32,
    pub lora_id: Option<i64>,
    pub thinking: bool,
    pub max_tokens: u32,
}

fn routing_for_k(k: u32, thinking: bool, auto_voc: bool) -> &'static str {
    if auto_voc && k == 0 {
        return "auto";
    }
    match k {
        2 => "fast",
        4 => "balanced",
        8 => "deep",
        _ if thinking => "balanced",
        _ => "auto",
    }
}

fn apply_auth(req: reqwest::RequestBuilder, token: &Option<String>) -> reqwest::RequestBuilder {
    if let Some(t) = token.as_deref().filter(|s| !s.is_empty()) {
        req.bearer_auth(t)
    } else {
        req
    }
}

async fn print_status_line(client: &reqwest::Client, url: &str, token: &Option<String>) {
    let req = apply_auth(client.get(format!("{url}/api/status")), token);
    match req.send().await {
        Ok(r) if r.status().is_success() => {
            if let Ok(v) = r.json::<Value>().await {
                let ok = v
                    .get("backend_ok")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false);
                let model = v.get("model_name").and_then(|x| x.as_str()).unwrap_or("—");
                let prof = v
                    .get("vram_profile")
                    .and_then(|x| x.as_str())
                    .unwrap_or("balanced");
                let vram_used = v.pointer("/vram/used_mib").and_then(|x| x.as_u64());
                let vram_tot = v.pointer("/vram/total_mib").and_then(|x| x.as_u64());
                let vram_s = match (vram_used, vram_tot) {
                    (Some(u), Some(t)) if t > 0 => format!("VRAM {u}/{t} MiB"),
                    _ => "VRAM uyku/CPU".into(),
                };
                println!(
                    "● Backend: {} | Model: {} | Profil: {} | {}",
                    if ok { "READY" } else { "OFF" },
                    model,
                    prof,
                    vram_s
                );
            }
        }
        Ok(r) => println!("! /api/status HTTP {}", r.status()),
        Err(e) => println!("! zwaand erişilemiyor ({url}): {e}"),
    }
}

struct TurnParams<'a> {
    url: &'a str,
    token: &'a Option<String>,
    routing: &'a str,
    temperature: f64,
    max_tokens: u32,
    thinking: bool,
    lora_id: Option<i64>,
}

async fn stream_turn(
    client: &reqwest::Client,
    params: &TurnParams<'_>,
    messages: &mut Vec<Value>,
    user_text: &str,
) -> Result<(), String> {
    messages.push(json!({"role": "user", "content": user_text}));
    let mut body = serde_json::Map::new();
    body.insert("messages".into(), json!(messages));
    body.insert("routing".into(), json!(params.routing));
    body.insert("think_k".into(), json!(4));
    body.insert("temperature".into(), json!(params.temperature));
    body.insert("max_tokens".into(), json!(params.max_tokens));
    body.insert("enable_thinking".into(), json!(params.thinking));
    if let Some(lid) = params.lora_id {
        body.insert("lora_id".into(), json!(lid));
    }

    let req = apply_auth(
        client
            .post(format!("{}/api/chat", params.url))
            .json(&Value::Object(body)),
        params.token,
    );
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Bağlantı hatası: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {code}: {text}"));
    }

    let t0 = Instant::now();
    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut ev_name = String::new();
    let mut reply = String::new();
    let mut stdout = io::stdout();

    while let Some(chunk_res) = stream.next().await {
        let bytes = chunk_res.map_err(|e| format!("Akış hatası: {e}"))?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim_end_matches('\r').to_string();
            buf.drain(..=nl);
            if let Some(ev) = line.strip_prefix("event:") {
                ev_name = ev.trim().to_string();
            } else if let Some(raw) = line.strip_prefix("data:") {
                let Ok(data) = serde_json::from_str::<Value>(raw.trim()) else {
                    continue;
                };
                match ev_name.as_str() {
                    "thinking" => {
                        if let Some(t) = data.get("text").and_then(|v| v.as_str()) {
                            let _ = write!(stdout, "\x1b[2m{t}\x1b[0m");
                            let _ = stdout.flush();
                        }
                    }
                    "token" => {
                        if let Some(t) = data.get("text").and_then(|v| v.as_str()) {
                            reply.push_str(t);
                            let _ = write!(stdout, "{t}");
                            let _ = stdout.flush();
                        }
                    }
                    "done" => {
                        let tps = data.get("tok_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let pps = data
                            .get("prompt_tok_s")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                        let cache = data.get("cached_n").and_then(|v| v.as_u64()).unwrap_or(0);
                        if tps > 0.0 {
                            let _ = write!(
                                stdout,
                                "\n\x1b[36m[⚡ {tps:.1} tok/s | pp {pps:.1} | cache {cache}]\x1b[0m"
                            );
                        } else {
                            let _ = write!(
                                stdout,
                                "\n\x1b[36m[✓ {:.2}s]\x1b[0m",
                                t0.elapsed().as_secs_f64()
                            );
                        }
                        let _ = stdout.flush();
                    }
                    "error" => {
                        let msg = data
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("bilinmeyen hata");
                        return Err(msg.to_string());
                    }
                    _ => {}
                }
            }
        }
    }
    println!("\n");
    messages.push(json!({"role": "assistant", "content": reply}));
    Ok(())
}

pub async fn run_chat(opts: ChatOptions) -> i32 {
    let base = opts.daemon_url.trim_end_matches('/').to_string();
    let client = reqwest::Client::new();
    let mut messages: Vec<Value> = Vec::new();
    if let Some(sys) = opts.system {
        messages.push(json!({"role": "system", "content": sys}));
    }

    let mut fixed_k = opts.moe_top_k;
    let mut auto_voc = opts.routing == "auto" && fixed_k == 0;
    let mut thinking = opts.thinking;
    let mut lora_id = opts.lora_id;

    let one_shot = opts.prompt.join(" ").trim().to_string();
    if !one_shot.is_empty() {
        let routing = routing_for_k(fixed_k, thinking, auto_voc);
        let params = TurnParams {
            url: &base,
            token: &opts.api_token,
            routing,
            temperature: opts.temperature,
            max_tokens: opts.max_tokens,
            thinking,
            lora_id,
        };
        if let Err(e) = stream_turn(&client, &params, &mut messages, &one_shot).await {
            eprintln!("Hata: {e}");
            return 1;
        }
        return 0;
    }

    println!("⚡ Zwaan Chat ({base}) — /help komutları gösterir.\n");
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let _ = write!(stdout, "\x1b[1;32msen>\x1b[0m ");
        let _ = stdout.flush();
        let Ok(raw_line) = line_res else {
            break;
        };
        let input = raw_line.trim();
        if input.is_empty() {
            continue;
        }
        if matches!(input, "/quit" | "/exit" | "quit" | "exit") {
            return 0;
        }
        if input == "/help" {
            println!("Komutlar:");
            println!("  /k <0|2|4|8>    Sabit MoE top-K seç (0 = otomatik)");
            println!("  /lora <id|off>  İstek bazlı LoRA kaseti seç (-1/off = Base)");
            println!("  /voc            Auto VoC yönlendirmeyi aç/kapat");
            println!("  /think          Düşünme modunu aç/kapat");
            println!("  /status         Canlı daemon ve donanım durumunu göster");
            println!("  /clear          Sohbet bağlamını temizle");
            println!("  /quit           Çıkış\n");
            continue;
        }
        if input == "/clear" {
            messages.retain(|m| m.get("role").and_then(|v| v.as_str()) == Some("system"));
            println!("Bağlam temizlendi.\n");
            continue;
        }
        if input == "/think" {
            thinking = !thinking;
            println!("Thinking: {}\n", if thinking { "AÇIK" } else { "KAPALI" });
            continue;
        }
        if input == "/voc" {
            auto_voc = !auto_voc;
            if auto_voc {
                fixed_k = 0;
            }
            println!(
                "VoC yönlendirme: {}\n",
                if auto_voc { "AÇIK" } else { "KAPALI" }
            );
            continue;
        }
        if input == "/status" {
            print_status_line(&client, &base, &opts.api_token).await;
            println!();
            continue;
        }
        if let Some(arg) = input.strip_prefix("/k").map(str::trim) {
            match arg.parse::<u32>() {
                Ok(v @ (0 | 2 | 4 | 8)) => {
                    fixed_k = v;
                    if v > 0 {
                        auto_voc = false;
                    }
                    println!("MoE K={fixed_k}\n");
                }
                _ => println!("Kullanım: /k <0|2|4|8>\n"),
            }
            continue;
        }
        if let Some(arg) = input.strip_prefix("/lora").map(str::trim) {
            if arg.eq_ignore_ascii_case("off") || arg.eq_ignore_ascii_case("base") {
                lora_id = Some(-1);
                println!("LoRA: Base (kapalı)\n");
            } else if arg.eq_ignore_ascii_case("global") || arg.is_empty() {
                lora_id = None;
                println!("LoRA: sunucu varsayılanı\n");
            } else if let Ok(id) = arg.parse::<i64>() {
                lora_id = Some(id);
                println!("LoRA kaset id={id}\n");
            } else {
                println!("Kullanım: /lora <id|off|global>\n");
            }
            continue;
        }

        let routing = routing_for_k(fixed_k, thinking, auto_voc);
        let params = TurnParams {
            url: &base,
            token: &opts.api_token,
            routing,
            temperature: opts.temperature,
            max_tokens: opts.max_tokens,
            thinking,
            lora_id,
        };
        if let Err(e) = stream_turn(&client, &params, &mut messages, input).await {
            eprintln!("\n❌ Hata: {e}\n");
        }
    }
    0
}

/// Direct one-shot in-process chat via `include/zwaan_engine.h` (spawns zero `llama-server` subprocesses).
pub fn run_chat_inprocess(
    cfg: &zwaan_core::config::ZwaanConfig,
    implementation: zwaan_core::engine::EngineImplementation,
    model_path: Option<std::path::PathBuf>,
    prompt: Vec<String>,
    system: Option<String>,
    temperature: f32,
    max_tokens: u32,
) -> i32 {
    use zwaan_core::config::AUTO_NUM_CTX;
    use zwaan_core::engine::{
        ChatMessage, ContextParams, EngineParams, KvDtype, ModelParams, NativeEngine,
        SamplingParams, StreamTextFilter,
    };

    let Some(path) = model_path else {
        eprintln!("In-process chat için --model <gguf> veya config.json içinde model gerekli.");
        return 1;
    };
    let user_text = prompt.join(" ");
    if user_text.trim().is_empty() {
        eprintln!("In-process chat için bir prompt metni verin.");
        return 1;
    }

    let engine = match NativeEngine::open_with_implementation(
        implementation,
        &EngineParams {
            quiet_logs: true,
            enable_timing: false,
        },
    ) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{} yüklenemedi: {e}", implementation.as_str());
            return 1;
        }
    };
    let caps = engine.capabilities().ok();
    let engine_devices = engine.discover_devices().unwrap_or_default();
    let engine_has_gpu = caps
        .as_ref()
        .is_some_and(|c| !c.backend_name.eq_ignore_ascii_case("cpu"))
        || engine_devices
            .iter()
            .any(|d| d.device_kind != zwaan_core::engine::DeviceKind::Cpu);

    let mut plan_cfg = cfg.clone();
    plan_cfg.llama_server_model = Some(path.to_string_lossy().into_owned());
    let tel = zwaan_core::telemetry::collect_host_telemetry(true);
    let launch_plan = zwaan_core::command::plan_llama_server_launch(
        &plan_cfg,
        &tel.gpu,
        tel.ram.as_ref().map(|r| r.available_mib),
        None,
    )
    .ok();
    let pl = launch_plan.as_ref().and_then(|lp| lp.placement.as_ref());
    let pci_bus_id = if engine_has_gpu {
        let host_pci = tel
            .gpu
            .select_gpu(plan_cfg.gpu_device.as_deref(), None)
            .map(|g| g.bus_id.clone())
            .filter(|s| !s.is_empty());
        // Only pin a PCI bus ID that the loaded native engine actually discovered.
        host_pci.filter(|id| {
            engine_devices.is_empty()
                || engine_devices
                    .iter()
                    .any(|d| d.pci_bus_id.eq_ignore_ascii_case(id))
        })
    } else {
        None
    };

    let n_gpu_layers = if engine_has_gpu {
        pl.map(|p| p.n_gpu_layers)
            .unwrap_or_else(|| cfg.n_gpu_layers.unwrap_or(99))
    } else {
        0
    };

    let model = match engine.load_model(
        &path,
        &ModelParams {
            n_gpu_layers,
            n_cpu_moe: pl
                .and_then(|p| p.n_cpu_moe)
                .map(|v| v as i32)
                .unwrap_or_else(|| cfg.n_cpu_moe.map(|v| v as i32).unwrap_or(-1)),
            no_host: pl.map(|p| p.no_host).unwrap_or(false),
            pci_bus_id: pci_bus_id.clone(),
            tensor_overrides: pl.map(|p| p.tensor_overrides.clone()).unwrap_or_default(),
            ..ModelParams::default()
        },
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Model yüklenemedi: {e}");
            return 1;
        }
    };
    let eff_kv = launch_plan
        .as_ref()
        .and_then(|lp| lp.effective_memory_config.as_ref())
        .map(|e| e.kv_cache_type.as_str())
        .unwrap_or(cfg.kv_cache_type.as_str());
    // Keep Q4_0 KV experimental on native (preserve explicit user opt-in; coerce absent legacy default to f16).
    let kv = if implementation == zwaan_core::engine::EngineImplementation::Native
        && launch_plan
            .as_ref()
            .and_then(|lp| lp.effective_memory_config.as_ref())
            .is_none()
    {
        match KvDtype::parse_strict(cfg.effective_native_kv_cache_type()) {
            Ok(dt) => dt,
            Err(err) => {
                eprintln!("Geçersiz KV cache türü: {err}");
                return 1;
            }
        }
    } else {
        match KvDtype::parse_strict(eff_kv) {
            Ok(dt) => dt,
            Err(err) => {
                eprintln!("Geçersiz KV cache türü: {err}");
                return 1;
            }
        }
    };
    let eff_ctx = launch_plan
        .as_ref()
        .and_then(|lp| lp.effective_memory_config.as_ref())
        .map(|e| e.num_ctx)
        .unwrap_or(if cfg.num_ctx == AUTO_NUM_CTX {
            8192
        } else {
            cfg.num_ctx.max(512)
        });
    let eff_ctx = if !engine_has_gpu
        && eff_ctx > 4096
        && cfg.num_ctx == zwaan_core::config::DEFAULT_NUM_CTX
    {
        4096
    } else {
        eff_ctx.max(512)
    };
    let mut ctx = match model.create_context(&ContextParams {
        n_ctx: eff_ctx,
        n_batch: cfg.batch_size.unwrap_or(eff_ctx.clamp(512, 4096)),
        n_ubatch: cfg.ubatch_size.unwrap_or(512),
        kv_offload: engine_has_gpu && pl.map(|p| p.kv_offload).unwrap_or(true),
        kv_type_k: kv,
        kv_type_v: kv,
        p3_buffers: if engine_has_gpu {
            pl.map(|p| u32::from(p.p3_buffers)).unwrap_or(0)
        } else {
            0
        },
        pci_bus_id,
        ..ContextParams::default()
    }) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Context oluşturulamadı: {e}");
            return 1;
        }
    };

    let mut msgs = Vec::new();
    if let Some(sys) = system.filter(|s| !s.trim().is_empty()) {
        msgs.push(ChatMessage {
            role: "system".into(),
            content: sys,
        });
    }
    msgs.push(ChatMessage {
        role: "user".into(),
        content: user_text,
    });
    let rendered = model
        .apply_chat_template(None, &msgs, true)
        .unwrap_or_else(|_| format!("user: {}\nassistant: ", msgs.last().unwrap().content));
    let toks = match model.tokenize(&rendered, true, true) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Tokenize hatası: {e}");
            return 1;
        }
    };
    if let Err(e) = ctx.eval_prefill(0, &toks, 0, true) {
        eprintln!("Prefill hatası: {e}");
        return 1;
    }

    let sp = SamplingParams {
        temperature,
        ..SamplingParams::default()
    };
    let mut filter = StreamTextFilter::default();
    let mut recent = Vec::new();
    let mut pos = toks.len() as i32;
    let t0 = Instant::now();
    for step in 0..max_tokens {
        let tok = match ctx.sample_next(-1, &sp, &recent) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("\nSample hatası: {e}");
                return 1;
            }
        };
        if model.is_eog(tok) {
            break;
        }
        recent.push(tok);
        if let Ok(bytes) = model.token_to_piece_bytes(tok, false) {
            let chunk = filter.push_bytes(&bytes);
            if !chunk.is_empty() {
                print!("{chunk}");
                let _ = io::stdout().flush();
            }
        }
        if step + 1 < max_tokens {
            if let Err(e) = ctx.eval_decode(0, tok, pos, true) {
                eprintln!("\nDecode hatası: {e}");
                return 1;
            }
            pos += 1;
        }
    }
    let tail = filter.finish();
    if !tail.is_empty() {
        print!("{tail}");
    }
    println!(
        "\n[inprocess: {} prompt + {} gen tok, {:.2}s]",
        toks.len(),
        recent.len(),
        t0.elapsed().as_secs_f64()
    );
    0
}
