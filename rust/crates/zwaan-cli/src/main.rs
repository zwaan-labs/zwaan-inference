mod bench;
mod bench_report;
mod chat;
mod cli;
mod doctor;
mod inspect_plan;
mod lifecycle;
mod profile;
mod replay;
mod replay_trace;
mod tuner;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use clap::Parser;
use cli::{Cli, Commands};
use serde_json::json;
use zwaan_core::config::{default_config_path, runtime_dir, P3BuffersSetting, ZwaanConfig};
use zwaan_core::model_registry::{default_model_scan_dirs, list_local_models};
use zwaan_core::telemetry::collect_host_telemetry;

fn detect_repo_root() -> Option<PathBuf> {
    for key in ["ZWAAN_REPO_ROOT", "ARGUS_REPO_ROOT"] {
        if let Ok(r) = std::env::var(key) {
            let p = PathBuf::from(r);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    let cwd = std::env::current_dir().ok()?;
    for anc in cwd.ancestors() {
        if anc.join("argus_cache/csrc").is_dir() || anc.join("rust/Cargo.toml").is_dir() {
            return Some(anc.to_path_buf());
        }
    }
    None
}

fn resolve_zwaand_binary() -> PathBuf {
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

fn with_legacy_env(explicit: Option<String>, legacy_key: &str) -> Option<String> {
    explicit.or_else(|| {
        std::env::var(legacy_key)
            .ok()
            .filter(|v| !v.trim().is_empty())
    })
}

#[cfg(windows)]
mod win_proc {
    use std::ffi::c_void;

    type Handle = *mut c_void;
    const PROCESS_TERMINATE: u32 = 0x0001;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const STILL_ACTIVE: u32 = 259;

    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> Handle;
        fn GetExitCodeProcess(process: Handle, exit_code: *mut u32) -> i32;
        fn QueryFullProcessImageNameW(
            process: Handle,
            flags: u32,
            exe_name: *mut u16,
            size: *mut u32,
        ) -> i32;
        fn TerminateProcess(process: Handle, exit_code: u32) -> i32;
        fn WaitForSingleObject(handle: Handle, milliseconds: u32) -> u32;
        fn CloseHandle(handle: Handle) -> i32;
    }

    fn process_image_name(h: Handle) -> Option<String> {
        let mut buf = vec![0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = unsafe { QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut len) };
        if ok == 0 || len == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        Some(
            full.rsplit(['\\', '/'])
                .next()
                .unwrap_or(&full)
                .to_ascii_lowercase(),
        )
    }

    fn matches_expected_zwaan_exe(name: &str) -> bool {
        name.contains("zwaan") || name.contains("llama-server")
    }

    pub fn is_pid_alive(pid: u32) -> bool {
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return false;
            }
            let mut code: u32 = 0;
            let ok = GetExitCodeProcess(h, &mut code);
            let matched = process_image_name(h)
                .map(|n| matches_expected_zwaan_exe(&n))
                .unwrap_or(false);
            CloseHandle(h);
            ok != 0 && code == STILL_ACTIVE && matched
        }
    }

    /// Terminate only if executable identity matches zwaan/zwaand/llama-server.
    /// Returns true strictly when termination succeeded and the process exited.
    pub fn terminate_verified_pid(pid: u32, wait_ms: u32) -> bool {
        unsafe {
            let h = OpenProcess(
                PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE,
                0,
                pid,
            );
            if h.is_null() {
                return false;
            }
            let mut code: u32 = 0;
            if GetExitCodeProcess(h, &mut code) == 0 || code != STILL_ACTIVE {
                CloseHandle(h);
                return false;
            }
            let matched = process_image_name(h)
                .map(|n| matches_expected_zwaan_exe(&n))
                .unwrap_or(false);
            if !matched {
                CloseHandle(h);
                return false;
            }
            let term_ok = TerminateProcess(h, 1) != 0;
            let wait_res = WaitForSingleObject(h, wait_ms);
            CloseHandle(h);
            term_ok && wait_res == 0
        }
    }
}

pub(crate) fn read_live_pid(pid_file: &Path) -> Option<i32> {
    let raw = fs::read_to_string(pid_file).ok()?;
    let pid = raw.trim().parse::<i32>().ok()?;
    if pid <= 1 {
        let _ = fs::remove_file(pid_file);
        return None;
    }
    #[cfg(unix)]
    {
        if unsafe { libc::kill(pid, 0) == 0 } {
            Some(pid)
        } else {
            let _ = fs::remove_file(pid_file);
            None
        }
    }
    #[cfg(windows)]
    {
        if win_proc::is_pid_alive(pid as u32) {
            Some(pid)
        } else {
            let _ = fs::remove_file(pid_file);
            None
        }
    }
}

pub(crate) fn stop_pid_file(pid_file: &Path) -> bool {
    let Some(pid) = read_live_pid(pid_file) else {
        return false;
    };
    #[cfg(unix)]
    {
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
        for _ in 0..60 {
            std::thread::sleep(Duration::from_millis(100));
            if unsafe { libc::kill(pid, 0) != 0 } {
                let _ = fs::remove_file(pid_file);
                return true;
            }
        }
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
    }
    #[cfg(windows)]
    {
        if !win_proc::terminate_verified_pid(pid as u32, 5000) {
            return false;
        }
    }
    let _ = fs::remove_file(pid_file);
    true
}

pub(crate) fn tail_file(path: &Path, lines: usize) -> String {
    let Ok(content) = fs::read_to_string(path) else {
        return format!("(log dosyası bulunamadı: {})\n", path.display());
    };
    let all: Vec<&str> = content.lines().collect();
    let start = all.len().saturating_sub(lines);
    all[start..].join("\n")
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let rt_dir = cli.runtime_dir.unwrap_or_else(runtime_dir);
    let cfg_path = cli.config.unwrap_or_else(|| {
        if rt_dir != runtime_dir() {
            rt_dir.join("config.json")
        } else {
            default_config_path()
        }
    });
    let repo_root = detect_repo_root();

    let code = match cli.cmd {
        Commands::Version { json: as_json } => {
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

        Commands::List { json: as_json } => {
            let mut cfg = ZwaanConfig::load_or_default(&cfg_path).unwrap_or_default();
            let _ = cfg.apply_env_overrides();
            let dirs = default_model_scan_dirs(repo_root.as_deref(), cfg.model_dirs.as_deref());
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

        Commands::Inspect {
            path,
            shapes,
            base_model,
            json: as_json,
        } => inspect_plan::run_inspect(&path, shapes, base_model.as_deref(), as_json),

        Commands::Plan {
            model,
            vram_profile,
            vram_reserve_mib,
            p3_buffers,
            free_vram_mib,
            free_ram_mib,
            num_ctx,
            kv_cache_type,
            load_mode,
            lazy_mode,
            no_host,
            device,
            gpu_device,
            adaptive_mtp,
            ngl,
            no_vision,
            tuning_mode,
            quality_mode,
            adaptive,
            probe_ddr,
            pcie_h2d_gbs,
            target_decode_tok_s,
            json: as_json,
        } => inspect_plan::run_plan(
            &cfg_path,
            repo_root.as_deref(),
            inspect_plan::PlanArgs {
                model,
                vram_profile,
                vram_reserve_mib,
                p3_buffers,
                free_vram_mib,
                free_ram_mib,
                num_ctx,
                kv_cache_type,
                load_mode,
                lazy_mode,
                no_host,
                device,
                gpu_device,
                adaptive_mtp,
                ngl,
                no_vision,
                tuning_mode,
                quality_mode,
                adaptive,
                probe_ddr,
                pcie_h2d_gbs,
                target_decode_tok_s,
                as_json,
            },
        ),

        Commands::Tune {
            model,
            mode,
            quality_mode,
            num_ctx,
            kv_cache_type,
            vram_profile,
            device,
            no_vision,
            store_path,
            out,
            json: as_json,
        } => {
            tuner::run_tune(tuner::TuneOptions {
                cfg_path,
                repo_root,
                model,
                mode,
                quality_mode,
                num_ctx,
                kv_cache_type,
                vram_profile,
                device,
                no_vision,
                store_path,
                out_path: out,
                as_json,
            })
            .await
        }

        Commands::Profile {
            url,
            api_token,
            reset,
            reset_expert_stats,
            json: as_json,
        } => {
            let mut cfg = ZwaanConfig::load_or_default(&cfg_path).unwrap_or_default();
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

        Commands::Bench {
            url,
            api_token,
            model,
            mode,
            share,
            hardware_only,
            markdown,
            num_ctx,
            kv_cache_type,
            check_parity,
            ks,
            repeats,
            warmups,
            prompt_tokens,
            gen_tokens,
            thinking,
            cache_prompt,
            p3_sweep,
            save_p3_profile,
            load_mode,
            out,
            json: as_json,
        } => {
            let mut cfg = ZwaanConfig::load_or_default(&cfg_path).unwrap_or_default();
            let _ = cfg.apply_env_overrides();
            let url_explicit = url.is_some();
            let target_url = url.unwrap_or_else(|| format!("http://{}:{}", cfg.host, cfg.port));
            if share || hardware_only || markdown {
                let ks_explicit: Option<Vec<u32>> = ks.as_deref().map(|raw| {
                    raw.split(',')
                        .filter_map(|s| s.trim().parse::<u32>().ok())
                        .filter(|&k| k > 0)
                        .collect()
                });
                bench_report::run_share_bench(bench_report::ShareBenchOptions {
                    cfg_path,
                    repo_root,
                    url: target_url,
                    url_explicit,
                    api_token: with_legacy_env(api_token, "ARGUS_API_TOKEN").or(cfg.api_token),
                    model_override: model,
                    num_ctx,
                    kv_cache_type,
                    mode,
                    hardware_only,
                    ks_explicit,
                    repeats,
                    warmups,
                    prompt_tokens,
                    gen_tokens,
                    thinking,
                    cache_prompt,
                    check_parity: true,
                    out_path: out,
                    as_json,
                    as_markdown: markdown,
                })
                .await
            } else {
                let ks_raw = ks.as_deref().unwrap_or("8,4,2");
                let parsed_ks: Vec<u32> = ks_raw
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u32>().ok())
                    .filter(|&k| k > 0)
                    .collect();
                let parsed_sweep: Vec<usize> = p3_sweep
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
                    api_token: with_legacy_env(api_token, "ARGUS_API_TOKEN").or(cfg.api_token),
                    model_path: model.or_else(|| cfg.llama_server_model.map(PathBuf::from)),
                    mode,
                    check_parity,
                    ks: parsed_ks,
                    repeats,
                    warmups,
                    prompt_tokens,
                    gen_tokens,
                    thinking,
                    cache_prompt,
                    p3_sweep: parsed_sweep,
                    save_p3_profile,
                    load_mode,
                    out_path: out,
                    as_json,
                })
                .await
            }
        }

        Commands::Replay {
            train,
            eval,
            train_meta,
            eval_meta,
            expert_mib,
            profile_json,
            budgets,
            compute_overhead_mib,
            out,
        } => {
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

        Commands::Doctor {
            model,
            allow_wake,
            json: as_json,
        } => {
            let report = doctor::run_doctor(
                &cfg_path,
                model.as_deref(),
                repo_root.as_deref(),
                allow_wake,
            );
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

        Commands::Ps { json: as_json } => {
            let gw_pid = read_live_pid(&rt_dir.join("gateway.pid"));
            let be_pid = read_live_pid(&rt_dir.join("backend.pid"));
            let mut cfg = ZwaanConfig::load_or_default(&cfg_path).unwrap_or_default();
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

        Commands::Status { json: as_json } => {
            let mut cfg = ZwaanConfig::load_or_default(&cfg_path).unwrap_or_default();
            let _ = cfg.apply_env_overrides();
            let gw_pid = read_live_pid(&rt_dir.join("gateway.pid"));
            let be_pid = read_live_pid(&rt_dir.join("backend.pid"));
            let url = format!("http://{}:{}/api/status", cfg.host, cfg.port);
            let client = reqwest::Client::new();
            let mut req = client.get(&url).timeout(Duration::from_millis(1500));
            if let Some(ref tok) = cfg.api_token {
                req = req.bearer_auth(tok);
            }
            let resp = req.send().await;
            match resp {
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

        Commands::Logs { service, lines } => {
            match service.as_str() {
                "daemon" | "gateway" => {
                    println!("{}", tail_file(&rt_dir.join("gateway.log"), lines));
                }
                "backend" | "llm" => {
                    println!("{}", tail_file(&rt_dir.join("llama-server.log"), lines));
                }
                _ => {
                    println!("=== zwaand (gateway.log) ===");
                    println!("{}", tail_file(&rt_dir.join("gateway.log"), lines));
                    println!("\n=== llama-server (llama-server.log) ===");
                    println!("{}", tail_file(&rt_dir.join("llama-server.log"), lines));
                }
            }
            0
        }

        Commands::Chat {
            prompt,
            system,
            temp,
            routing,
            moe_top_k,
            lora,
            think,
            max_tokens,
            url,
            api_token,
            engine,
            engine_backend,
            model,
        } => {
            let mut cfg = ZwaanConfig::load_or_default(&cfg_path).unwrap_or_default();
            let _ = cfg.apply_env_overrides();
            let eff_engine = engine
                .as_deref()
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_else(|| cfg.engine_mode.clone());
            let eff_backend_str = with_legacy_env(engine_backend, "ARGUS_ENGINE_BACKEND")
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
                && url.is_none()
            {
                eprintln!(
                    "Hata: --engine-backend native, --engine inprocess transport gerektirir (subprocess llama-server başlatır; sessiz fallback kapalı)."
                );
                std::process::exit(1);
            }
            if eff_engine == "inprocess" && url.is_none() {
                let model_path =
                    model.or_else(|| cfg.llama_server_model.clone().map(PathBuf::from));
                chat::run_chat_inprocess(
                    &cfg,
                    eff_impl,
                    model_path,
                    prompt,
                    system,
                    temp as f32,
                    max_tokens,
                )
            } else {
                let daemon_url = url.unwrap_or_else(|| format!("http://{}:{}", cfg.host, cfg.port));
                chat::run_chat(chat::ChatOptions {
                    daemon_url,
                    api_token: with_legacy_env(api_token, "ARGUS_API_TOKEN").or(cfg.api_token),
                    prompt,
                    system,
                    temperature: temp,
                    routing,
                    moe_top_k,
                    lora_id: lora,
                    thinking: think,
                    max_tokens,
                })
                .await
            }
        }

        Commands::Stop => {
            let gw = stop_pid_file(&rt_dir.join("gateway.pid"));
            let be = stop_pid_file(&rt_dir.join("backend.pid"));
            println!(
                "Zwaan durduruldu (zwaand={}, llama-server={}).",
                if gw { "stopped" } else { "not-running" },
                if be { "stopped" } else { "not-running" }
            );
            0
        }

        Commands::Restart => {
            let _ = stop_pid_file(&rt_dir.join("gateway.pid"));
            let _ = stop_pid_file(&rt_dir.join("backend.pid"));
            let daemon_bin = resolve_zwaand_binary();
            match lifecycle::spawn_daemon_background(&daemon_bin, &cfg_path, &rt_dir) {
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

        Commands::Start {
            model,
            host,
            port,
            backend_port,
            num_ctx,
            kv_cache_type,
            vram_profile,
            vram_reserve_mib,
            p3_buffers,
            load_mode,
            lazy_mode,
            no_host,
            ubatch_size,
            voc_dir,
            cuda_graph_ext,
            adaptive_mtp,
            decode_profile,
            p3_unrepack_threads,
            p3_coalesce,
            dynamic_k_policy,
            device,
            gpu_device,
            ngl,
            no_vision,
            tuning_mode,
            quality_mode,
            allow_remote,
            api_token,
            poll_secs,
            wait,
            wait_timeout,
            foreground,
            engine,
            engine_backend,
        } => {
            if let Some(existing_pid) = read_live_pid(&rt_dir.join("gateway.pid")) {
                eprintln!(
                    "Zwaan zaten çalışıyor (zwaand pid={existing_pid}). Önce `zwaan stop` veya `zwaan restart` kullanın."
                );
                std::process::exit(1);
            }
            let backup = lifecycle::ConfigBackup::capture(&cfg_path);
            let mut cfg = match ZwaanConfig::load_or_default(&cfg_path) {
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
            if let Some(m) = model {
                cfg.mmproj = zwaan_core::model_registry::match_mmproj_for_model(&m);
                cfg.llama_server_model = Some(m.to_string_lossy().into_owned());
            }
            if let Some(h) = host {
                cfg.host = h;
            }
            if let Some(p) = port {
                cfg.port = p;
            }
            if let Some(bp) = backend_port {
                cfg.llama_server_port = bp;
            }
            if let Some(c) = num_ctx {
                cfg.num_ctx = c;
            }
            let kv_explicit = kv_cache_type.is_some() || cfg.kv_cache_type_explicit;
            if let Some(kv) = kv_cache_type {
                cfg.kv_cache_type = kv;
                cfg.kv_cache_type_explicit = true;
            }
            if let Some(vp) = vram_profile {
                cfg.vram_profile = vp;
            }
            if let Some(vr) = vram_reserve_mib {
                cfg.vram_reserve_mib = Some(vr);
            }
            if let Some(pb) = p3_buffers {
                cfg.p3_buffers = P3BuffersSetting::Text(pb);
            }
            if let Some(lm) = load_mode {
                cfg.load_mode = Some(lm);
            }
            if let Some(lz) = lazy_mode {
                cfg.lazy_mode = Some(lz);
            }
            if let Some(nh) = no_host {
                cfg.no_host = Some(nh);
            }
            if let Some(ub) = ubatch_size {
                cfg.ubatch_size = Some(ub);
            }
            if let Some(vd) = voc_dir {
                cfg.voc_dir = Some(vd);
            }
            if let Some(cg) = cuda_graph_ext {
                cfg.cuda_graph_ext = cg;
            }
            if adaptive_mtp {
                cfg.adaptive_mtp = true;
            }
            if let Some(dp) = decode_profile {
                cfg.decode_profile = dp;
            }
            if let Some(ut) = p3_unrepack_threads {
                cfg.p3_unrepack_threads = Some(ut);
            }
            if let Some(pc) = p3_coalesce {
                cfg.p3_coalesce = Some(pc);
            }
            if let Some(dk) = dynamic_k_policy {
                cfg.dynamic_k_policy = Some(dk);
            }
            if let Some(dev) = device {
                cfg.device_mode = dev;
            }
            if let Some(gd) = gpu_device {
                cfg.gpu_device = Some(gd);
            }
            if let Some(n) = ngl {
                cfg.n_gpu_layers = Some(n);
            }
            if no_vision {
                cfg.vision_enabled = false;
            }
            if let Some(tm) = tuning_mode {
                cfg.tuning_mode = tm;
            }
            if let Some(qm) = quality_mode {
                cfg.quality_mode = qm;
            }
            if allow_remote {
                cfg.allow_remote = true;
            }
            if let Some(tok) = with_legacy_env(api_token, "ARGUS_API_TOKEN") {
                cfg.api_token = Some(tok);
            }
            if let Some(ps) = poll_secs {
                cfg.telemetry_poll_secs = ps;
            }
            if let Some(eng) = engine {
                cfg.engine_mode = eng.to_ascii_lowercase();
            }
            if let Some(eb) = with_legacy_env(engine_backend, "ARGUS_ENGINE_BACKEND") {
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
            if let Err(e) = cfg.save_atomic(&cfg_path) {
                eprintln!("Config kaydedilemedi: {e}");
                std::process::exit(1);
            }

            let daemon_bin = resolve_zwaand_binary();
            if foreground {
                let status = Command::new(&daemon_bin)
                    .arg("--manage-backend")
                    .arg("--engine")
                    .arg(&cfg.engine_mode)
                    .arg("--engine-backend")
                    .arg(&cfg.engine_backend)
                    .arg("--config")
                    .arg(&cfg_path)
                    .arg("--runtime-dir")
                    .arg(&rt_dir)
                    .status();
                match status {
                    Ok(s) => s.code().unwrap_or(0),
                    Err(e) => {
                        backup.restore(&cfg_path);
                        eprintln!("zwaand başlatılamadı ({}): {e}", daemon_bin.display());
                        1
                    }
                }
            } else {
                match lifecycle::spawn_daemon_background(&daemon_bin, &cfg_path, &rt_dir) {
                    Ok(mut child) => {
                        if wait {
                            lifecycle::wait_for_ready_or_rollback(lifecycle::WaitReadyArgs {
                                host: &cfg.host,
                                port: cfg.port,
                                api_token: cfg.api_token.as_deref(),
                                expect_backend: cfg.llama_server_model.is_some(),
                                daemon: &mut child,
                                rt_dir: &rt_dir,
                                cfg_path: &cfg_path,
                                backup: &backup,
                                timeout_secs: wait_timeout,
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
                        backup.restore(&cfg_path);
                        eprintln!("Başlatma hatası: {e}");
                        1
                    }
                }
            }
        }
    };

    std::process::exit(code);
}
