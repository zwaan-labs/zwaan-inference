//! Daemon lifecycle helpers for `zwaan start --wait`:
//! readiness polling, early-crash detection, timeout handling, and clean config/process rollback.

use std::fs::{self, OpenOptions};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::{stop_pid_file, tail_file};

pub fn spawn_daemon_background(
    daemon_bin: &Path,
    cfg_path: &Path,
    rt_dir: &Path,
) -> Result<Child, String> {
    fs::create_dir_all(rt_dir).map_err(|e| e.to_string())?;
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(rt_dir.join("gateway.log"))
        .map_err(|e| e.to_string())?;
    let err_log = log.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(daemon_bin);
    cmd.arg("--manage-backend")
        .arg("--config")
        .arg(cfg_path)
        .arg("--runtime-dir")
        .arg(rt_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(err_log));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // Detach from caller's console so Ctrl-C or closing the terminal does not kill zwaand.
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS);
    }
    cmd.spawn()
        .map_err(|e| format!("zwaand çalıştırılamadı ({}): {e}", daemon_bin.display()))
}

pub struct ConfigBackup {
    existed: bool,
    previous_bytes: Option<Vec<u8>>,
}

impl ConfigBackup {
    pub fn capture(cfg_path: &Path) -> Self {
        match fs::read(cfg_path) {
            Ok(bytes) => Self {
                existed: true,
                previous_bytes: Some(bytes),
            },
            Err(_) => Self {
                existed: false,
                previous_bytes: None,
            },
        }
    }

    pub fn restore(&self, cfg_path: &Path) {
        if self.existed {
            if let Some(ref bytes) = self.previous_bytes {
                let _ = fs::write(cfg_path, bytes);
            }
        } else {
            let _ = fs::remove_file(cfg_path);
        }
    }
}

pub struct WaitReadyArgs<'a> {
    pub host: &'a str,
    pub port: u16,
    pub api_token: Option<&'a str>,
    pub expect_backend: bool,
    pub daemon: &'a mut Child,
    pub rt_dir: &'a Path,
    pub cfg_path: &'a Path,
    pub backup: &'a ConfigBackup,
    pub timeout_secs: u64,
}

fn rollback_and_report(args: &mut WaitReadyArgs<'_>, reason: &str) -> i32 {
    eprintln!("Zwaan başlatma başarısız: {reason}");
    let _ = stop_pid_file(&args.rt_dir.join("gateway.pid"));
    let _ = stop_pid_file(&args.rt_dir.join("backend.pid"));
    if matches!(args.daemon.try_wait(), Ok(None)) {
        #[cfg(unix)]
        {
            let pid = args.daemon.id();
            // SAFETY: `args.daemon` is an owned child confirmed still running by `try_wait() == Ok(None)`.
            unsafe {
                libc::kill(pid as i32, libc::SIGTERM);
            }
            std::thread::sleep(Duration::from_millis(300));
        }
        if matches!(args.daemon.try_wait(), Ok(None)) {
            let _ = args.daemon.kill();
            let _ = args.daemon.wait();
        }
    }
    args.backup.restore(args.cfg_path);
    eprintln!("Önceki config.json geri yüklendi ve yarım kalan süreçler temizlendi.");
    let be_log = args.rt_dir.join("llama-server.log");
    if be_log.is_file() {
        eprintln!("\n--- llama-server.log (son 40 satır) ---");
        eprintln!("{}", tail_file(&be_log, 40));
    }
    let gw_log = args.rt_dir.join("gateway.log");
    if gw_log.is_file() {
        eprintln!("\n--- gateway.log (son 25 satır) ---");
        eprintln!("{}", tail_file(&gw_log, 25));
    }
    1
}

/// Wait until `zwaand` (and managed `llama-server` when `expect_backend` is true) becomes READY.
/// On early exit, supervisor ERROR state, or timeout, stops spawned processes, rolls back
/// `config.json`, prints diagnostic log tails, and returns exit code 1.
pub async fn wait_for_ready_or_rollback(mut args: WaitReadyArgs<'_>) -> i32 {
    let deadline = Instant::now() + Duration::from_secs(args.timeout_secs.max(1));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .expect("reqwest client");
    let status_url = format!("http://{}:{}/api/status", args.host, args.port);
    let health_url = format!("http://{}:{}/health", args.host, args.port);
    let daemon_pid = args.daemon.id();

    while Instant::now() < deadline {
        match args.daemon.try_wait() {
            Ok(Some(status)) => {
                return rollback_and_report(
                    &mut args,
                    &format!("zwaand (pid={daemon_pid}) hazır olmadan sonlandı ({status})"),
                );
            }
            Err(e) => {
                return rollback_and_report(
                    &mut args,
                    &format!("zwaand (pid={daemon_pid}) durumu okunamadı: {e}"),
                );
            }
            Ok(None) => {}
        }

        if !args.expect_backend {
            if let Ok(r) = client.get(&health_url).send().await {
                if r.status().is_success() {
                    println!(
                        "Zwaan ● READY (zwaand pid={daemon_pid}, http://{}:{})",
                        args.host, args.port
                    );
                    return 0;
                }
            }
        } else {
            let mut req = client.get(&status_url);
            if let Some(tok) = args.api_token.filter(|t| !t.trim().is_empty()) {
                req = req.bearer_auth(tok);
            }
            if let Ok(r) = req.send().await {
                if r.status().is_success() {
                    if let Ok(v) = r.json::<Value>().await {
                        let backend_ok = v
                            .get("backend_ok")
                            .and_then(|x| x.as_bool())
                            .unwrap_or(false);
                        let sup_state = v
                            .get("supervisor")
                            .and_then(|s| s.get("state"))
                            .and_then(|x| x.as_str())
                            .unwrap_or("");
                        if backend_ok {
                            let model = v
                                .get("model_name")
                                .and_then(|x| x.as_str())
                                .unwrap_or("model");
                            println!(
                                "Zwaan ● READY (zwaand pid={daemon_pid}, model={model}, http://{}:{})",
                                args.host, args.port
                            );
                            return 0;
                        }
                        if sup_state == "ERROR" {
                            let last_err = v
                                .get("supervisor")
                                .and_then(|s| s.get("last_error"))
                                .and_then(|x| x.as_str())
                                .unwrap_or("supervisor ERROR state");
                            return rollback_and_report(
                                &mut args,
                                &format!("llama-server başlatılamadı ({last_err})"),
                            );
                        }
                    }
                }
            }
        }

        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    let timeout_secs = args.timeout_secs.max(1);
    rollback_and_report(
        &mut args,
        &format!("zaman aşımı ({timeout_secs}s içinde hazır olmadı)"),
    )
}
