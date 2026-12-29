//! Subcommand dispatch handlers extracted from `main.rs` (Z10B-20).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde_json::json;
use zwaan_core::config::{P3BuffersSetting, ZwaanConfig};
use zwaan_core::model_registry::{default_model_scan_dirs, list_local_models};
use zwaan_core::telemetry::collect_host_telemetry;

use crate::process::{read_live_pid, stop_pid_file, tail_file};
use crate::{bench, bench_report, chat, doctor, lifecycle, profile, replay};

pub(crate) fn detect_repo_root() -> Option<PathBuf> {
    if let Ok(r) = std::env::var("ZWAAN_REPO_ROOT") {
        let p = PathBuf::from(r);
        if p.is_dir() {
            return Some(p);
        }
    }
    let cwd = std::env::current_dir().ok()?;
    for anc in cwd.ancestors() {
        if anc.join("engine/CMakeLists.txt").is_file() || anc.join("rust/Cargo.toml").is_dir() {
            return Some(anc.to_path_buf());
        }
    }
    None
}

pub(crate) fn resolve_zwaand_binary() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let sibling = exe.with_file_name("zwaand");
        if sibling.is_file() {
            return sibling;
        }
        if exe.file_name().and_then(|s| s.to_str()) == Some("zwaan") {
            return PathBuf::from("zwaand");
        }
    }
    PathBuf::from("zwaand")
}

pub(crate) fn cmd_version(as_json: bool) -> i32 {
    if as_json {
        println!(
            "{}",
            json!({
                "name": "zwaan",
                "version": zwaan_core::VERSION,
                "protocol_version": 1,
                "arch": std::env::consts::ARCH,
                "os": std::env::consts::OS,
            })
        );
    } else {
        println!(
            "zwaan {} (protocol v1, {}-{})",
            zwaan_core::VERSION,
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    }
    0
}

pub(crate) fn cmd_list(cfg_path: &Path, repo_root: Option<&Path>, as_json: bool) -> i32 {
    let mut cfg = ZwaanConfig::load_or_default(cfg_path).unwrap_or_default();
    let _ = cfg.apply_env_overrides();
    let dirs = default_model_scan_dirs(repo_root, cfg.model_dirs.as_deref());
    let models = list_local_models(&dirs, cfg.llama_server_model.as_deref());
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({ "models": models })).unwrap()
        );
    } else if models.is_empty() {
        println!("Yerel GGUF modeli bulunamadı.");
    } else {
        for m in models {
            let mark = if m.active { "*" } else { " " };
            println!(
                "{mark} {:<36} {:>6.2} GiB  {:<12} {:>3}L  [{}]",
                m.name, m.size_gib, m.architecture, m.n_layers, m.architecture_class
            );
        }
    }
    0
}

pub(crate) async fn cmd_profile(
    cfg_path: &Path,
    url: Option<String>,
    api_token: Option<String>,
    reset: bool,
    reset_expert_stats: bool,
    as_json: bool,
) -> i32 {
    let mut cfg = ZwaanConfig::load_or_default(cfg_path).unwrap_or_default();
    let _ = cfg.apply_env_overrides();
    let target_url = url.unwrap_or_else(|| format!("http://{}:{}", cfg.host, cfg.port));
    profile::run_profile(profile::ProfileOptions {
        url: target_url,
        api_token: api_token.or(cfg.api_token),
        reset,
        reset_expert_stats,
        as_json,
    })
    .await
}

pub(crate) struct BenchCmdArgs {
    pub cfg_path: PathBuf,
    pub repo_root: Option<PathBuf>,
    pub url: Option<String>,
    pub api_token: Option<String>,
    pub model: Option<PathBuf>,
    pub mode: String,
    pub share: bool,
    pub hardware_only: bool,
    pub markdown: bool,
    pub num_ctx: Option<u32>,
    pub kv_cache_type: Option<String>,
    pub check_parity: bool,
    pub ks: Option<String>,
    pub repeats: usize,
    pub warmups: usize,
    pub prompt_tokens: usize,
    pub gen_tokens: u32,
    pub thinking: bool,
    pub cache_prompt: bool,
    pub p3_sweep: Option<String>,
    pub save_p3_profile: bool,
    pub load_mode: String,
    pub out: Option<PathBuf>,
    pub as_json: bool,
}

pub(crate) async fn cmd_bench(a: BenchCmdArgs) -> i32 {
    let mut cfg = ZwaanConfig::load_or_default(&a.cfg_path).unwrap_or_default();
    let _ = cfg.apply_env_overrides();
    let url_explicit = a.url.is_some();
    let target_url = a
        .url
        .unwrap_or_else(|| format!("http://{}:{}", cfg.host, cfg.port));
    if a.share || a.hardware_only || a.markdown {
        let ks_explicit: Option<Vec<u32>> = a.ks.as_deref().map(|raw| {
            raw.split(',')
                .filter_map(|s| s.trim().parse::<u32>().ok())
                .filter(|&k| k > 0)
                .collect()
        });
        bench_report::run_share_bench(bench_report::ShareBenchOptions {
            cfg_path: a.cfg_path,
            repo_root: a.repo_root,
            url: target_url,
            url_explicit,
            api_token: a.api_token.or(cfg.api_token),
            model_override: a.model,
            num_ctx: a.num_ctx,
            kv_cache_type: a.kv_cache_type,
            mode: a.mode,
            hardware_only: a.hardware_only,
            ks_explicit,
            repeats: a.repeats,
            warmups: a.warmups,
            prompt_tokens: a.prompt_tokens,
            gen_tokens: a.gen_tokens,
            thinking: a.thinking,
            cache_prompt: a.cache_prompt,
            check_parity: true,
            out_path: a.out,
            as_json: a.as_json,
            as_markdown: a.markdown,
        })
        .await
    } else {
        let ks_raw = a.ks.as_deref().unwrap_or("8,4,2");
        let parsed_ks: Vec<u32> = ks_raw
            .split(',')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .filter(|&k| k > 0)
            .collect();
        let parsed_sweep: Vec<usize> = a
            .p3_sweep
            .as_deref()
            .map(|raw| {
                raw.split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .collect()
            })
            .unwrap_or_default();
        bench::run_bench(bench::BenchOptions {
            url: target_url,
            api_token: a.api_token.or(cfg.api_token),
            model_path: a
                .model
                .or_else(|| cfg.llama_server_model.map(PathBuf::from)),
            mode: a.mode,
            check_parity: a.check_parity,
            ks: parsed_ks,
            repeats: a.repeats,
            warmups: a.warmups,
            prompt_tokens: a.prompt_tokens,
            gen_tokens: a.gen_tokens,
            thinking: a.thinking,
            cache_prompt: a.cache_prompt,
            p3_sweep: parsed_sweep,
            save_p3_profile: a.save_p3_profile,
            load_mode: a.load_mode,
            out_path: a.out,
            as_json: a.as_json,
        })
        .await
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_replay(
    train: PathBuf,
    eval: PathBuf,
    train_meta: Option<PathBuf>,
    eval_meta: Option<PathBuf>,
    expert_mib: f64,
    profile_json: PathBuf,
    budgets: String,
    compute_overhead_mib: f64,
    out: Option<PathBuf>,
) -> i32 {
    let parsed_budgets: Vec<usize> = budgets
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|&b| b > 0)
        .collect();
    replay::run_replay(replay::ReplayOptions {
        train_path: train,
        eval_path: eval,
        train_meta,
        eval_meta,
        expert_mib,
        profile_json,
        budgets_mib: parsed_budgets,
        compute_overhead_mib,
        out_path: out,
    })
}

pub(crate) fn cmd_doctor(
    cfg_path: &Path,
    model: Option<&Path>,
    repo_root: Option<&Path>,
    allow_wake: bool,
    as_json: bool,
) -> i32 {
    let report = doctor::run_doctor(cfg_path, model, repo_root, allow_wake);
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        for c in &report.checks {
            let badge = match c.status.as_str() {
                "ok" => "[OK]  ",
                "warn" => "[WARN]",
                _ => "[FAIL]",
            };
            println!("{badge} {:<18} {}", c.name, c.detail);
        }
    }
    if report.ok {
        0
    } else {
        1
    }
}

pub(crate) async fn cmd_ps(rt_dir: &Path, cfg_path: &Path, as_json: bool) -> i32 {
    let gw_pid = read_live_pid(&rt_dir.join("gateway.pid"));
    let be_pid = read_live_pid(&rt_dir.join("backend.pid"));
    let mut cfg = ZwaanConfig::load_or_default(cfg_path).unwrap_or_default();
    let _ = cfg.apply_env_overrides();
    let client = reqwest::Client::new();
    let mut req = client
        .get(format!("http://{}:{}/api/status", cfg.host, cfg.port))
        .timeout(Duration::from_millis(1200));
    if let Some(ref tok) = cfg.api_token {
        req = req.bearer_auth(tok);
    }
    let live = req.send().await.ok().filter(|r| r.status().is_success());
    let status_json = match live {
        Some(r) => r.json::<serde_json::Value>().await.ok(),
        None => None,
    };
    let out = json!({
        "gateway_pid": gw_pid,
        "backend_pid": be_pid,
        "gateway_url": format!("http://{}:{}", cfg.host, cfg.port),
        "status": status_json,
    });
    if as_json {
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
    } else {
        println!(
            "zwaand pid={:?} | llama-server pid={:?} | url=http://{}:{}",
            gw_pid, be_pid, cfg.host, cfg.port
        );
        if let Some(st) = out.get("status").and_then(|v| v.as_object()) {
            println!(
                "Model: {} | Backend: {}",
                st.get("model_name").and_then(|v| v.as_str()).unwrap_or("—"),
                if st
                    .get("backend_ok")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    "READY"
                } else {
                    "OFF"
                }
            );
        }
    }
    0
}

pub(crate) async fn cmd_status(rt_dir: &Path, cfg_path: &Path, as_json: bool) -> i32 {
    let mut cfg = ZwaanConfig::load_or_default(cfg_path).unwrap_or_default();
    let _ = cfg.apply_env_overrides();
    let gw_pid = read_live_pid(&rt_dir.join("gateway.pid"));
    let be_pid = read_live_pid(&rt_dir.join("backend.pid"));
    let url = format!("http://{}:{}/api/status", cfg.host, cfg.port);
    let client = reqwest::Client::new();
    let mut req = client.get(&url).timeout(Duration::from_millis(1500));
    if let Some(ref tok) = cfg.api_token {
        req = req.bearer_auth(tok);
    }
    match req.send().await {
        Ok(r) if r.status().is_success() => {
            let v = r
                .json::<serde_json::Value>()
                .await
                .unwrap_or_else(|_| json!({}));
            if as_json {
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
            } else {
                let ok = v
                    .get("backend_ok")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false);
                println!(
                    "Zwaan {} | zwaand={} | backend={} | model={} | profile={}",
                    if ok { "● READY" } else { "◐ STARTING" },
                    gw_pid
                        .map(|p| p.to_string())
                        .unwrap_or_else(|| "live".into()),
                    be_pid.map(|p| p.to_string()).unwrap_or_else(|| "-".into()),
                    v.get("model_name").and_then(|x| x.as_str()).unwrap_or("—"),
                    v.get("vram_profile")
                        .and_then(|x| x.as_str())
                        .unwrap_or("balanced"),
                );
            }
            0
        }
        _ => {
            let tel = collect_host_telemetry(false);
            let fallback = json!({
                "state": if gw_pid.is_some() { "STARTING" } else { "OFF" },
                "gateway_pid": gw_pid,
                "backend_pid": be_pid,
                "backend_ok": false,
                "gpu": tel.gpu,
                "ram": tel.ram,
            });
            if as_json {
                println!("{}", serde_json::to_string_pretty(&fallback).unwrap());
            } else {
                println!(
                    "Zwaan ● OFF (gateway={:?}, backend={:?}, gpu={})",
                    gw_pid, be_pid, tel.gpu.gpu_name
                );
            }
            0
        }
    }
}

pub(crate) fn cmd_logs(rt_dir: &Path, service: &str, lines: usize) -> i32 {
    match service {
        "daemon" | "gateway" => println!("{}", tail_file(&rt_dir.join("gateway.log"), lines)),
        "backend" | "llm" => println!("{}", tail_file(&rt_dir.join("llama-server.log"), lines)),
        _ => {
            println!("=== zwaand (gateway.log) ===");
            println!("{}", tail_file(&rt_dir.join("gateway.log"), lines));
            println!("\n=== llama-server (llama-server.log) ===");
            println!("{}", tail_file(&rt_dir.join("llama-server.log"), lines));
        }
    }
    0
}

pub(crate) struct ChatCmdArgs {
    pub cfg_path: PathBuf,
    pub prompt: Vec<String>,
    pub system: Option<String>,
    pub temp: f64,
    pub routing: String,
    pub moe_top_k: u32,
    pub lora: Option<i64>,
    pub think: bool,
    pub max_tokens: u32,
    pub url: Option<String>,
    pub api_token: Option<String>,
    pub engine: Option<String>,
    pub engine_backend: Option<String>,
    pub model: Option<PathBuf>,
}

pub(crate) async fn cmd_chat(a: ChatCmdArgs) -> i32 {
    let mut cfg = ZwaanConfig::load_or_default(&a.cfg_path).unwrap_or_default();
    let _ = cfg.apply_env_overrides();
    let eff_engine = a
        .engine
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| cfg.engine_mode.clone());
    let eff_backend_str = a
        .engine_backend
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| cfg.engine_backend.clone());
    let eff_impl = match zwaan_core::engine::EngineImplementation::parse(&eff_backend_str) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Geçersiz --engine-backend: {e}");
            std::process::exit(1);
        }
    };
    if eff_engine == "subprocess"
        && eff_impl == zwaan_core::engine::EngineImplementation::Native
        && a.url.is_none()
    {
        eprintln!(
            "Hata: --engine-backend native, --engine inprocess transport gerektirir (subprocess llama-server başlatır; sessiz fallback kapalı)."
        );
        std::process::exit(1);
    }
    if eff_engine == "inprocess" && a.url.is_none() {
        let model_path = a
            .model
            .or_else(|| cfg.llama_server_model.clone().map(PathBuf::from));
        chat::run_chat_inprocess(
            &cfg,
            eff_impl,
            model_path,
            a.prompt,
            a.system,
            a.temp as f32,
            a.max_tokens,
        )
    } else {
        let daemon_url = a
            .url
            .unwrap_or_else(|| format!("http://{}:{}", cfg.host, cfg.port));
        chat::run_chat(chat::ChatOptions {
            daemon_url,
            api_token: a.api_token.or(cfg.api_token),
            prompt: a.prompt,
            system: a.system,
            temperature: a.temp,
            routing: a.routing,
            moe_top_k: a.moe_top_k,
            lora_id: a.lora,
            thinking: a.think,
            max_tokens: a.max_tokens,
        })
        .await
    }
}

pub(crate) fn cmd_stop(rt_dir: &Path) -> i32 {
    let gw = stop_pid_file(&rt_dir.join("gateway.pid"));
    let be = stop_pid_file(&rt_dir.join("backend.pid"));
    if be {
        println!(
            "Zwaan durduruldu (zwaand={}, legacy-backend=stopped).",
            if gw { "stopped" } else { "not-running" }
        );
    } else {
        println!(
            "Zwaan durduruldu (zwaand={}).",
            if gw { "stopped" } else { "not-running" }
        );
    }
    0
}

pub(crate) fn cmd_restart(rt_dir: &Path, cfg_path: &Path) -> i32 {
    let _ = stop_pid_file(&rt_dir.join("gateway.pid"));
    let _ = stop_pid_file(&rt_dir.join("backend.pid"));
    let daemon_bin = resolve_zwaand_binary();
    match lifecycle::spawn_daemon_background(&daemon_bin, cfg_path, rt_dir) {
        Ok(child) => {
            println!("Zwaan yeniden başlatıldı (zwaand pid={}).", child.id());
            0
        }
        Err(e) => {
            eprintln!("Yeniden başlatma hatası: {e}");
            1
        }
    }
}

pub(crate) struct StartCmdArgs {
    pub rt_dir: PathBuf,
    pub cfg_path: PathBuf,
    pub model: Option<PathBuf>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub backend_port: Option<u16>,
    pub num_ctx: Option<u32>,
    pub kv_cache_type: Option<String>,
    pub vram_profile: Option<String>,
    pub vram_reserve_mib: Option<f64>,
    pub p3_buffers: Option<String>,
    pub load_mode: Option<String>,
    pub lazy_mode: Option<String>,
    pub no_host: Option<bool>,
    pub ubatch_size: Option<u32>,
    pub voc_dir: Option<String>,
    pub cuda_graph_ext: Option<bool>,
    pub adaptive_mtp: bool,
    pub decode_profile: Option<u8>,
    pub p3_unrepack_threads: Option<u32>,
    pub p3_coalesce: Option<bool>,
    pub dynamic_k_policy: Option<String>,
    pub device: Option<String>,
    pub gpu_device: Option<String>,
    pub ngl: Option<i32>,
    pub no_vision: bool,
    pub tuning_mode: Option<String>,
    pub quality_mode: Option<String>,
    pub allow_remote: bool,
    pub api_token: Option<String>,
    pub poll_secs: Option<u64>,
    pub wait: bool,
    pub wait_timeout: u64,
    pub foreground: bool,
    pub engine: Option<String>,
    pub engine_backend: Option<String>,
}

pub(crate) async fn cmd_start(a: StartCmdArgs) -> i32 {
    if let Some(existing_pid) = read_live_pid(&a.rt_dir.join("gateway.pid")) {
        eprintln!(
            "Zwaan zaten çalışıyor (zwaand pid={existing_pid}). Önce `zwaan stop` veya `zwaan restart` kullanın."
        );
        std::process::exit(1);
    }
    let backup = lifecycle::ConfigBackup::capture(&a.cfg_path);
    let mut cfg = match ZwaanConfig::load_or_default(&a.cfg_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Config hatası: {e}");
            std::process::exit(1);
        }
    };
    if let Err(e) = cfg.apply_env_overrides() {
        eprintln!("Env config hatası: {e}");
        std::process::exit(1);
    }
    if let Some(m) = a.model {
        cfg.mmproj = zwaan_core::model_registry::match_mmproj_for_model(&m);
        cfg.llama_server_model = Some(m.to_string_lossy().into_owned());
    }
    if let Some(h) = a.host {
        cfg.host = h;
    }
    if let Some(p) = a.port {
        cfg.port = p;
    }
    if let Some(bp) = a.backend_port {
        cfg.llama_server_port = bp;
    }
    if let Some(c) = a.num_ctx {
        cfg.num_ctx = c;
    }
    let kv_explicit = a.kv_cache_type.is_some() || cfg.kv_cache_type_explicit;
    if let Some(kv) = a.kv_cache_type {
        cfg.kv_cache_type = kv;
        cfg.kv_cache_type_explicit = true;
    }
    if let Some(vp) = a.vram_profile {
        cfg.vram_profile = vp;
    }
    if let Some(vr) = a.vram_reserve_mib {
        cfg.vram_reserve_mib = Some(vr);
    }
    if let Some(pb) = a.p3_buffers {
        cfg.p3_buffers = P3BuffersSetting::Text(pb);
    }
    if let Some(lm) = a.load_mode {
        cfg.load_mode = Some(lm);
    }
    if let Some(lz) = a.lazy_mode {
        cfg.lazy_mode = Some(lz);
    }
    if let Some(nh) = a.no_host {
        cfg.no_host = Some(nh);
    }
    if let Some(ub) = a.ubatch_size {
        cfg.ubatch_size = Some(ub);
    }
    if let Some(vd) = a.voc_dir {
        cfg.voc_dir = Some(vd);
    }
    if let Some(cg) = a.cuda_graph_ext {
        cfg.cuda_graph_ext = cg;
    }
    if a.adaptive_mtp {
        cfg.adaptive_mtp = true;
    }
    if let Some(dp) = a.decode_profile {
        cfg.decode_profile = dp;
    }
    if let Some(ut) = a.p3_unrepack_threads {
        cfg.p3_unrepack_threads = Some(ut);
    }
    if let Some(pc) = a.p3_coalesce {
        cfg.p3_coalesce = Some(pc);
    }
    if let Some(dk) = a.dynamic_k_policy {
        cfg.dynamic_k_policy = Some(dk);
    }
    if let Some(dev) = a.device {
        cfg.device_mode = dev;
    }
    if let Some(gd) = a.gpu_device {
        cfg.gpu_device = Some(gd);
    }
    if let Some(n) = a.ngl {
        cfg.n_gpu_layers = Some(n);
    }
    if a.no_vision {
        cfg.vision_enabled = false;
    }
    if let Some(tm) = a.tuning_mode {
        cfg.tuning_mode = tm;
    }
    if let Some(qm) = a.quality_mode {
        cfg.quality_mode = qm;
    }
    if a.allow_remote {
        cfg.allow_remote = true;
    }
    if let Some(tok) = a.api_token {
        cfg.api_token = Some(tok);
    }
    if let Some(ps) = a.poll_secs {
        cfg.telemetry_poll_secs = ps;
    }
    if let Some(eng) = a.engine {
        cfg.engine_mode = eng.to_ascii_lowercase();
    }
    if let Some(eb) = a.engine_backend {
        cfg.engine_backend = eb.to_ascii_lowercase();
    }
    // Keep Q4_0 KV experimental on native (never default from absent legacy v3 config).
    if cfg.engine_backend == "native" && !kv_explicit {
        cfg.kv_cache_type = cfg.effective_native_kv_cache_type().into();
    }
    if let Err(e) = cfg.validate() {
        eprintln!("Geçersiz yapılandırma: {e}");
        std::process::exit(1);
    }
    if let Err(e) = cfg.save_atomic(&a.cfg_path) {
        eprintln!("Config kaydedilemedi: {e}");
        std::process::exit(1);
    }

    let daemon_bin = resolve_zwaand_binary();
    if a.foreground {
        let mut cmd = Command::new(&daemon_bin);
        if cfg.engine_mode == "subprocess" {
            cmd.arg("--manage-backend");
        }
        let status = cmd
            .arg("--engine")
            .arg(&cfg.engine_mode)
            .arg("--engine-backend")
            .arg(&cfg.engine_backend)
            .arg("--config")
            .arg(&a.cfg_path)
            .arg("--runtime-dir")
            .arg(&a.rt_dir)
            .status();
        match status {
            Ok(s) => s.code().unwrap_or(0),
            Err(e) => {
                backup.restore(&a.cfg_path);
                eprintln!("zwaand başlatılamadı ({}): {e}", daemon_bin.display());
                1
            }
        }
    } else {
        match lifecycle::spawn_daemon_background(&daemon_bin, &a.cfg_path, &a.rt_dir) {
            Ok(mut child) => {
                if a.wait {
                    lifecycle::wait_for_ready_or_rollback(lifecycle::WaitReadyArgs {
                        host: &cfg.host,
                        port: cfg.port,
                        api_token: cfg.api_token.as_deref(),
                        expect_backend: cfg.llama_server_model.is_some(),
                        daemon: &mut child,
                        rt_dir: &a.rt_dir,
                        cfg_path: &a.cfg_path,
                        backup: &backup,
                        timeout_secs: a.wait_timeout,
                    })
                    .await
                } else {
                    println!(
                        "Zwaan başlatıldı (zwaand pid={}, WebUI http://{}:{}).",
                        child.id(),
                        cfg.host,
                        cfg.port
                    );
                    0
                }
            }
            Err(e) => {
                backup.restore(&a.cfg_path);
                eprintln!("Başlatma hatası: {e}");
                1
            }
        }
    }
}
