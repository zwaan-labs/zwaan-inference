#![deny(clippy::undocumented_unsafe_blocks)]

use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use clap::Parser;
use tokio::sync::watch;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;
use zwaan_core::config::{default_config_path, runtime_dir, ZwaanConfig, DEFAULT_GATEWAY_PORT};
use zwaan_core::telemetry::collect_host_telemetry;
use zwaand::lock::InstanceLock;
use zwaand::supervisor::detect_repo_root;
use zwaand::{build_router, AppState, DaemonOptions};

#[derive(Debug, Parser)]
#[command(name = "zwaand", version = zwaan_core::VERSION, about = "Zwaan Inference daemon and OpenAI-compatible gateway")]
struct Cli {
    #[arg(long)]
    host: Option<String>,
    #[arg(long)]
    port: Option<u16>,
    #[arg(long)]
    upstream: Option<String>,
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    runtime_dir: Option<PathBuf>,
    /// Spawn and supervise `llama-server` directly from config.json.
    #[arg(long, default_value_t = false)]
    manage_backend: bool,
    /// Explicitly permit binding to a non-loopback address (requires --api-token or ZWAAN_API_TOKEN).
    #[arg(long, default_value_t = false)]
    allow_remote: bool,
    /// Bearer token required for /api/* when exposing remotely (or ZWAAN_API_TOKEN).
    #[arg(long)]
    api_token: Option<String>,
    /// Telemetry polling interval in seconds (off HTTP hot path).
    #[arg(long)]
    poll_secs: Option<u64>,
    /// Emit structured JSON logs.
    #[arg(long, default_value_t = false)]
    json_logs: bool,
    /// Execution engine transport (`inprocess` = direct C ABI [default], `subprocess` = explicit legacy llama-server).
    #[arg(long)]
    engine: Option<String>,
    /// Inference engine implementation (`native` = zero-libllama libzwaan_native_engine [default], `reference` = explicit legacy adapter).
    #[arg(long)]
    engine_backend: Option<String>,
}

fn init_tracing(json_logs: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    if json_logs {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .json()
            .init();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .compact()
            .init();
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    init_tracing(cli.json_logs);

    let rt_dir = cli.runtime_dir.unwrap_or_else(runtime_dir);
    let cfg_path = cli.config.unwrap_or_else(|| {
        if rt_dir != runtime_dir() {
            rt_dir.join("config.json")
        } else {
            default_config_path()
        }
    });
    fs::create_dir_all(&rt_dir)?;
    let _instance_lock = match InstanceLock::acquire(&rt_dir.join("zwaand.lock")) {
        Ok(lock) => lock,
        Err(msg) => {
            error!("{msg}");
            return Err(msg.into());
        }
    };

    let mut cfg = ZwaanConfig::load_or_default(&cfg_path)?;
    cfg.apply_env_overrides()?;
    if let Some(h) = cli.host {
        cfg.host = h;
    }
    if let Some(p) = cli.port {
        cfg.port = p;
    } else if cfg.port == 0 {
        cfg.port = DEFAULT_GATEWAY_PORT;
    }
    if cli.allow_remote {
        cfg.allow_remote = true;
    }
    if let Some(tok) = cli.api_token {
        cfg.api_token = Some(tok);
    }
    if let Some(ps) = cli.poll_secs {
        cfg.telemetry_poll_secs = ps;
    }
    if let Some(eng) = cli.engine {
        cfg.engine_mode = eng.to_ascii_lowercase();
    }
    if let Some(eb) = cli.engine_backend {
        cfg.engine_backend = eb.to_ascii_lowercase();
    }
    cfg.validate()?;

    let upstream_v1 = cli
        .upstream
        .unwrap_or_else(|| format!("http://127.0.0.1:{}/v1", cfg.llama_server_port));

    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;

    let pid_path = rt_dir.join("gateway.pid");
    fs::write(&pid_path, format!("{}\n", std::process::id()))?;

    let state = AppState::new(DaemonOptions {
        config: cfg.clone(),
        config_path: cfg_path,
        runtime_dir: rt_dir.clone(),
        repo_root: detect_repo_root(),
        upstream_v1,
        manage_backend: cli.manage_backend,
        disable_live_telemetry: false,
        switch_ready_timeout: Duration::from_secs(120),
    });

    let is_inprocess = cfg.engine_mode == "inprocess";
    if cli.manage_backend && !is_inprocess {
        state.supervisor.cleanup_orphan_pid();
    }

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    state.spawn_telemetry_poller(shutdown_rx.clone());

    if let Some(ref rt) = state.inprocess {
        if cfg.llama_server_model.is_some() {
            let boot_state = state.clone();
            let boot_rt = rt.clone();
            let boot_cfg = cfg.clone();
            let boot_shutdown = shutdown_rx.clone();
            tokio::spawn(async move {
                let _switch_guard = boot_state.switch_lock.lock().await;
                if *boot_shutdown.borrow() {
                    return;
                }
                let initial_tel = tokio::task::spawn_blocking(|| collect_host_telemetry(true))
                    .await
                    .unwrap_or_else(|_| zwaan_core::telemetry::HostTelemetry {
                        gpu: zwaan_core::telemetry::GpuTelemetry::cpu_only(),
                        ram: zwaan_core::telemetry::read_ram_metrics(),
                        cpu: zwaan_core::telemetry::detect_cpu_features(),
                    });
                *boot_state.telemetry.write().await = initial_tel.clone();
                match boot_rt
                    .load_from_config(
                        &boot_cfg,
                        &initial_tel.gpu,
                        initial_tel
                            .ram
                            .as_ref()
                            .map(|r| r.effective_available_mib()),
                        boot_state.repo_root.as_deref(),
                    )
                    .await
                {
                    Ok(summary) => info!(summary = %summary, "in-process engine ready"),
                    Err(err) => error!(error = %err, "initial in-process model load failed"),
                }
            });
        }
    } else if cli.manage_backend && cfg.llama_server_model.is_some() {
        state.supervisor.mark_starting().await;
        let boot_state = state.clone();
        let boot_cfg = cfg.clone();
        let boot_shutdown = shutdown_rx.clone();
        tokio::spawn(async move {
            let _switch_guard = boot_state.switch_lock.lock().await;
            if *boot_shutdown.borrow() {
                return;
            }
            let initial_tel = tokio::task::spawn_blocking(|| collect_host_telemetry(true))
                .await
                .unwrap_or_else(|_| zwaan_core::telemetry::HostTelemetry {
                    gpu: zwaan_core::telemetry::GpuTelemetry::cpu_only(),
                    ram: zwaan_core::telemetry::read_ram_metrics(),
                    cpu: zwaan_core::telemetry::detect_cpu_features(),
                });
            *boot_state.telemetry.write().await = initial_tel.clone();
            match boot_state
                .supervisor
                .launch_from_config(
                    &boot_cfg,
                    &initial_tel.gpu,
                    initial_tel
                        .ram
                        .as_ref()
                        .map(|r| r.effective_available_mib()),
                    &boot_state.client,
                    &boot_state.upstream_base,
                    Duration::from_secs(120),
                )
                .await
            {
                Ok(plan) => info!(summary = %plan.summary, "managed llama-server ready"),
                Err(err) => error!(error = %err, "initial managed llama-server launch failed"),
            }
            if !*boot_shutdown.borrow() {
                boot_state.supervisor.spawn_watchdog(
                    boot_state.config.clone(),
                    boot_state.telemetry.clone(),
                    boot_state.client.clone(),
                    boot_state.upstream_base.clone(),
                    boot_state.switch_lock.clone(),
                );
            }
        });
    }

    info!(%addr, version = zwaan_core::VERSION, managed = cli.manage_backend, "zwaand listening");

    let app = build_router(state.clone());
    let shutdown_state = state.clone();
    let shutdown_sig = async move {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        #[cfg(unix)]
        let terminate = async {
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(mut sig) => {
                    sig.recv().await;
                }
                Err(err) => {
                    error!(error = %err, "failed to install SIGTERM handler; falling back to Ctrl+C");
                    std::future::pending::<()>().await;
                }
            }
        };
        #[cfg(not(unix))]
        let terminate = std::future::pending::<()>();

        tokio::select! {
            _ = ctrl_c => {}
            _ = terminate => {}
        }
        warn!("received shutdown signal; draining active requests before stopping backend");
        let drained = shutdown_state
            .begin_shutdown_drain(shutdown_state.drain_timeout)
            .await;
        if drained {
            info!("all active requests drained cleanly");
        }
        let _ = shutdown_tx.send(true);
        if let Some(ref rt) = shutdown_state.inprocess {
            rt.unload().await;
        }
        shutdown_state.supervisor.shutdown().await;
    };

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_sig)
        .await?;

    let _ = fs::remove_file(&pid_path);
    Ok(())
}
