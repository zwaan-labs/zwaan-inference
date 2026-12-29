use std::fs::{self, OpenOptions};
#[cfg(unix)]
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::process::{Child, Command};
use tokio::sync::{watch, Mutex, RwLock};
use tracing::{error, info, warn};
use zwaan_core::command::{plan_llama_server_launch, BackendCapabilities, LaunchPlan};
use zwaan_core::config::ZwaanConfig;
use zwaan_core::telemetry::GpuTelemetry;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BackendState {
    Off,
    Starting,
    Ready,
    Restarting,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupervisorStatus {
    pub managed: bool,
    pub state: BackendState,
    pub pid: Option<u32>,
    pub restart_count: u32,
    pub last_error: Option<String>,
    pub launch_summary: Option<String>,
    #[serde(default)]
    pub calibrated: bool,
    pub capabilities: Option<BackendCapabilities>,
}

#[cfg(windows)]
struct WinJobGuard(usize);

#[cfg(windows)]
impl WinJobGuard {
    /// Creates a Windows Job Object with KILL_ON_JOB_CLOSE so child llama-server.exe
    /// cannot survive an abrupt zwaand crash.
    fn create_and_assign(pid: u32) -> Option<Self> {
        use std::ffi::c_void;
        type Handle = *mut c_void;
        const JOB_OBJECT_EXTENDED_LIMIT_INFO: i32 = 9;
        const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;
        const PROCESS_SET_QUOTA: u32 = 0x0100;
        const PROCESS_TERMINATE: u32 = 0x0001;
        #[repr(C)]
        struct IoCounters {
            read_op: u64,
            write_op: u64,
            other_op: u64,
            read_tr: u64,
            write_tr: u64,
            other_tr: u64,
        }
        #[repr(C)]
        struct BasicLimit {
            per_proc_user: i64,
            per_job_user: i64,
            limit_flags: u32,
            min_ws: usize,
            max_ws: usize,
            active_proc_limit: u32,
            affinity: usize,
            priority_class: u32,
            sched_class: u32,
        }
        #[repr(C)]
        struct ExtendedLimit {
            basic: BasicLimit,
            io: IoCounters,
            proc_mem_limit: usize,
            job_mem_limit: usize,
            peak_proc_mem: usize,
            peak_job_mem: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn CreateJobObjectW(attrs: *mut c_void, name: *const u16) -> Handle;
            fn SetInformationJobObject(
                job: Handle,
                info_class: i32,
                info: *const c_void,
                len: u32,
            ) -> i32;
            fn OpenProcess(desired: u32, inherit: i32, pid: u32) -> Handle;
            fn AssignProcessToJobObject(job: Handle, proc_h: Handle) -> i32;
            fn CloseHandle(h: Handle) -> i32;
        }
        // SAFETY: Win32 job/process handles are null-checked, `ExtendedLimit` is zero-initialized repr(C) POD, and handles are closed on error or transferred into `WinJobGuard`.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: ExtendedLimit = std::mem::zeroed();
            info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let set_ok = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFO,
                &info as *const _ as *const c_void,
                std::mem::size_of::<ExtendedLimit>() as u32,
            );
            if set_ok == 0 {
                CloseHandle(job);
                return None;
            }
            let proc_h = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid);
            if proc_h.is_null() {
                CloseHandle(job);
                return None;
            }
            let assigned = AssignProcessToJobObject(job, proc_h);
            CloseHandle(proc_h);
            if assigned == 0 {
                CloseHandle(job);
                return None;
            }
            Some(Self(job as usize))
        }
    }
}

#[cfg(windows)]
impl Drop for WinJobGuard {
    fn drop(&mut self) {
        use std::ffi::c_void;
        #[link(name = "kernel32")]
        extern "system" {
            fn CloseHandle(h: *mut c_void) -> i32;
        }
        if self.0 != 0 {
            // SAFETY: `self.0` holds the unique owned job handle created by `CreateJobObjectW` and `Drop` runs at most once.
            unsafe {
                CloseHandle(self.0 as *mut c_void);
            }
        }
    }
}

pub struct ProcessSupervisor {
    managed: bool,
    runtime_dir: PathBuf,
    repo_root: Option<PathBuf>,
    backend_api_key: Option<String>,
    child: Mutex<Option<Child>>,
    #[cfg(windows)]
    job: Mutex<Option<WinJobGuard>>,
    status: RwLock<SupervisorStatus>,
    shutdown_tx: watch::Sender<bool>,
}

fn fill_os_csprng(buf: &mut [u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(buf))
            .map_err(|e| format!("failed to read /dev/urandom: {e}"))
    }
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(
                alg: *mut std::ffi::c_void,
                buffer: *mut u8,
                count: u32,
                flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let len = u32::try_from(buf.len()).map_err(|_| "CSPRNG buffer too large".to_string())?;
        // SAFETY: `buf` is writable for `len` bytes and `BCRYPT_USE_SYSTEM_PREFERRED_RNG` allows a null algorithm handle.
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                len,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(format!(
                "BCryptGenRandom failed with NTSTATUS 0x{status:08x}"
            ))
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = buf;
        Err("no OS CSPRNG available on this platform".to_string())
    }
}

fn generate_ephemeral_backend_key() -> String {
    let mut bytes = [0u8; 32];
    if let Err(err) = fill_os_csprng(&mut bytes) {
        panic!("refusing to generate ephemeral backend API key without OS CSPRNG: {err}");
    }
    let mut hex = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

impl ProcessSupervisor {
    pub fn new(managed: bool, runtime_dir: PathBuf, repo_root: Option<PathBuf>) -> Arc<Self> {
        let (shutdown_tx, _) = watch::channel(false);
        let backend_api_key = managed.then(generate_ephemeral_backend_key);
        Arc::new(Self {
            managed,
            runtime_dir,
            repo_root,
            backend_api_key,
            child: Mutex::new(None),
            #[cfg(windows)]
            job: Mutex::new(None),
            status: RwLock::new(SupervisorStatus {
                managed,
                state: BackendState::Off,
                pid: None,
                restart_count: 0,
                last_error: None,
                launch_summary: None,
                calibrated: false,
                capabilities: None,
            }),
            shutdown_tx,
        })
    }

    pub fn is_managed(&self) -> bool {
        self.managed
    }

    pub fn backend_api_key(&self) -> Option<&str> {
        self.backend_api_key.as_deref()
    }

    pub fn backend_key_path(&self) -> PathBuf {
        self.runtime_dir.join("backend.key")
    }

    pub async fn status(&self) -> SupervisorStatus {
        self.status.read().await.clone()
    }

    pub async fn set_capabilities(&self, caps: BackendCapabilities) {
        self.status.write().await.capabilities = Some(caps);
    }

    pub async fn mark_starting(&self) {
        let mut st = self.status.write().await;
        st.state = BackendState::Starting;
        st.last_error = None;
    }

    pub fn backend_pid_path(&self) -> PathBuf {
        self.runtime_dir.join("backend.pid")
    }

    pub fn backend_log_path(&self) -> PathBuf {
        self.runtime_dir.join("llama-server.log")
    }

    /// Terminate any stale backend PID recorded from a previous unclean exit.
    pub fn cleanup_orphan_pid(&self) {
        let pid_file = self.backend_pid_path();
        let Ok(raw) = fs::read_to_string(&pid_file) else {
            return;
        };
        let Ok(pid) = raw.trim().parse::<i32>() else {
            let _ = fs::remove_file(&pid_file);
            return;
        };
        if pid <= 1 || pid == std::process::id() as i32 {
            let _ = fs::remove_file(&pid_file);
            return;
        }
        // Only terminate if the process actually looks like llama-server (avoid killing recycled PIDs).
        #[cfg(unix)]
        {
            #[cfg(target_os = "macos")]
            let is_llama = std::process::Command::new("ps")
                .args(["-p", &pid.to_string(), "-o", "command="])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).contains("llama-server"))
                .unwrap_or(false);
            #[cfg(not(target_os = "macos"))]
            let is_llama = fs::read_to_string(format!("/proc/{pid}/cmdline"))
                .map(|c| c.contains("llama-server"))
                .unwrap_or(false);
            if is_llama {
                warn!(
                    pid,
                    "cleaning up orphan llama-server process from previous session"
                );
                // SAFETY: `pid > 1` was verified as a `llama-server` process above.
                unsafe {
                    if libc::kill(-pid, libc::SIGTERM) != 0 {
                        libc::kill(pid, libc::SIGTERM);
                    }
                }
                for _ in 0..30 {
                    std::thread::sleep(Duration::from_millis(100));
                    // SAFETY: `pid > 1`; signal 0 probes existence without delivering a signal.
                    let alive = unsafe { libc::kill(pid, 0) == 0 };
                    if !alive {
                        break;
                    }
                }
                // SAFETY: `pid > 1`; signal 0 probes existence without side effects.
                if unsafe { libc::kill(pid, 0) == 0 } {
                    // SAFETY: `pid > 1` remained alive past grace timeout; force termination of its group/PID.
                    unsafe {
                        libc::kill(-pid, libc::SIGKILL);
                        libc::kill(pid, libc::SIGKILL);
                    }
                }
            }
        }
        #[cfg(windows)]
        {
            use std::ffi::c_void;
            type Handle = *mut c_void;
            const PROCESS_TERMINATE: u32 = 0x0001;
            const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
            const SYNCHRONIZE: u32 = 0x0010_0000;
            const STILL_ACTIVE: u32 = 259;
            #[link(name = "kernel32")]
            extern "system" {
                fn OpenProcess(desired: u32, inherit: i32, pid: u32) -> Handle;
                fn GetExitCodeProcess(proc_h: Handle, code: *mut u32) -> i32;
                fn QueryFullProcessImageNameW(
                    proc_h: Handle,
                    flags: u32,
                    buf: *mut u16,
                    size: *mut u32,
                ) -> i32;
                fn TerminateProcess(proc_h: Handle, exit_code: u32) -> i32;
                fn WaitForSingleObject(h: Handle, ms: u32) -> u32;
                fn CloseHandle(h: Handle) -> i32;
            }
            // SAFETY: Win32 handle from `OpenProcess` is null-checked, stack/vec buffers match passed sizes, and `CloseHandle` runs on every path.
            unsafe {
                let h = OpenProcess(
                    PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE,
                    0,
                    pid as u32,
                );
                if !h.is_null() {
                    let mut code: u32 = 0;
                    let alive = GetExitCodeProcess(h, &mut code) != 0 && code == STILL_ACTIVE;
                    let mut buf = vec![0u16; 1024];
                    let mut len = buf.len() as u32;
                    let is_llama = alive
                        && QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut len) != 0
                        && {
                            let full = String::from_utf16_lossy(&buf[..len as usize]);
                            full.rsplit(['\\', '/'])
                                .next()
                                .unwrap_or(&full)
                                .to_ascii_lowercase()
                                .contains("llama-server")
                        };
                    if is_llama {
                        warn!(
                            pid,
                            "cleaning up verified orphan llama-server process from previous session"
                        );
                        let term_ok = TerminateProcess(h, 1) != 0;
                        let waited = WaitForSingleObject(h, 5000);
                        if !term_ok || waited != 0 {
                            CloseHandle(h);
                            warn!(
                                pid,
                                "failed to terminate orphan llama-server; keeping PID file"
                            );
                            return;
                        }
                    }
                    CloseHandle(h);
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        let _ = pid;
        let _ = fs::remove_file(&pid_file);
    }

    /// Spawn `llama-server` directly (no shell) with `PR_SET_PDEATHSIG(SIGTERM)` and own process group.
    pub async fn spawn_from_plan(&self, plan: &LaunchPlan, nice_level: i32) -> Result<u32, String> {
        if !self.managed {
            return Err("supervisor is running in unmanaged (external upstream) mode".into());
        }
        self.stop_child().await;
        fs::create_dir_all(&self.runtime_dir)
            .map_err(|e| format!("failed creating runtime dir: {e}"))?;
        if let Some(idx) = plan.argv.iter().position(|a| a == "--slot-save-path") {
            if let Some(dir) = plan.argv.get(idx + 1) {
                let _ = fs::create_dir_all(dir);
            }
        }

        let log_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.backend_log_path())
            .map_err(|e| format!("failed opening llama-server.log: {e}"))?;
        let stderr_file = log_file
            .try_clone()
            .map_err(|e| format!("failed cloning log fd: {e}"))?;

        let mut cmd = Command::new(&plan.binary);
        if plan.argv.len() > 1 {
            cmd.args(&plan.argv[1..]);
        }
        // Prevent direct access to llama-server from bypassing argusd admission control,
        // queue limits, LoRA isolation, and auth by binding an ephemeral 0600 key file.
        if let Some(ref key) = self.backend_api_key {
            let has_key_arg = plan
                .argv
                .iter()
                .any(|a| a == "--api-key" || a == "--api-key-file");
            if !has_key_arg {
                let key_path = self.backend_key_path();
                let _ = fs::remove_file(&key_path);
                let mut opts = OpenOptions::new();
                opts.create(true).write(true).truncate(true);
                #[cfg(unix)]
                {
                    opts.mode(0o600);
                }
                let mut kf = opts
                    .open(&key_path)
                    .map_err(|e| format!("failed creating internal backend key file: {e}"))?;
                use std::io::Write;
                kf.write_all(format!("{key}\n").as_bytes())
                    .map_err(|e| format!("failed writing internal backend key file: {e}"))?;
                cmd.arg("--api-key-file").arg(&key_path);
            }
        }
        for (k, v) in &plan.env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(stderr_file));

        let nice_val = nice_level.clamp(0, 19);
        // SAFETY: Closure only invokes async-signal-safe OS calls (`setpgid`, `prctl`, `nice`) with zero allocations, locks, or unwinding.
        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(move || {
                // New process group for clean teardown + automatic SIGTERM if argusd dies.
                libc::setpgid(0, 0);
                #[cfg(target_os = "linux")]
                {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                }
                if nice_val > 0 {
                    libc::nice(nice_val);
                }
                Ok(())
            });
        }
        #[cfg(not(unix))]
        let _ = nice_val;

        let child = cmd
            .spawn()
            .map_err(|e| format!("failed spawning {:?}: {e}", plan.binary))?;
        let pid = child.id().unwrap_or(0);
        if pid > 0 {
            let _ = fs::write(self.backend_pid_path(), format!("{pid}\n"));
            #[cfg(windows)]
            {
                *self.job.lock().await = WinJobGuard::create_and_assign(pid);
            }
        }

        *self.child.lock().await = Some(child);
        {
            let mut st = self.status.write().await;
            st.state = BackendState::Starting;
            st.pid = (pid > 0).then_some(pid);
            st.last_error = None;
            st.launch_summary = Some(plan.summary.clone());
            st.calibrated = plan.calibrated;
        }
        info!(pid, summary = %plan.summary, "spawned managed llama-server");
        Ok(pid)
    }

    pub async fn stop_child(&self) {
        let mut guard = self.child.lock().await;
        if let Some(mut child) = guard.take() {
            #[cfg(unix)]
            if let Some(pid) = child.id() {
                info!(pid, "stopping managed llama-server");
                // SAFETY: `pid` is the live spawned child placed in its own process group by `setpgid(0, 0)`.
                unsafe {
                    // Send SIGTERM once to the dedicated process group (created by setpgid(0,0));
                    // sending twice triggers llama-server's immediate exit(1) signal handler.
                    if libc::kill(-(pid as i32), libc::SIGTERM) != 0 {
                        libc::kill(pid as i32, libc::SIGTERM);
                    }
                }
            }
            #[cfg(not(unix))]
            {
                let _ = child.kill().await;
            }
            let waited = tokio::time::timeout(Duration::from_secs(12), child.wait()).await;
            if waited.is_err() {
                warn!("managed llama-server did not exit cleanly; forcing termination");
                #[cfg(unix)]
                if let Some(pid) = child.id() {
                    // SAFETY: `pid` is the owned child still alive past shutdown timeout; `SIGKILL` forces group exit.
                    unsafe {
                        libc::kill(-(pid as i32), libc::SIGKILL);
                    }
                }
                let _ = child.kill().await;
                let _ = child.wait().await;
            }
        }
        let _ = fs::remove_file(self.backend_pid_path());
        let _ = fs::remove_file(self.backend_key_path());
        #[cfg(windows)]
        {
            *self.job.lock().await = None;
        }
        let mut st = self.status.write().await;
        st.state = BackendState::Off;
        st.pid = None;
    }

    pub async fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        self.stop_child().await;
    }

    /// Wait until upstream `/health` returns 200 or the managed process exits early.
    pub async fn wait_until_healthy(
        &self,
        client: &reqwest::Client,
        upstream_base: &str,
        timeout: Duration,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if *self.shutdown_tx.borrow() {
                return Err("shutdown requested while waiting for backend readiness".into());
            }
            if self.managed {
                let mut guard = self.child.lock().await;
                if let Some(child) = guard.as_mut() {
                    if let Ok(Some(exit)) = child.try_wait() {
                        *guard = None;
                        let _ = fs::remove_file(self.backend_pid_path());
                        let msg = format!("llama-server exited early with {exit}");
                        let mut st = self.status.write().await;
                        st.state = BackendState::Error;
                        st.pid = None;
                        st.last_error = Some(msg.clone());
                        return Err(msg);
                    }
                }
            }
            if let Ok(resp) = client
                .get(format!("{upstream_base}/health"))
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                if resp.status().is_success() {
                    let mut st = self.status.write().await;
                    st.state = BackendState::Ready;
                    st.last_error = None;
                    return Ok(());
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        let msg = format!(
            "backend did not become healthy within {}s",
            timeout.as_secs()
        );
        let mut st = self.status.write().await;
        st.state = BackendState::Error;
        st.last_error = Some(msg.clone());
        Err(msg)
    }

    /// Launch (or restart) from a config; used both on startup and during crash recovery.
    pub async fn launch_from_config(
        &self,
        cfg: &ZwaanConfig,
        gpu: &GpuTelemetry,
        free_ram_mib: Option<f64>,
        client: &reqwest::Client,
        upstream_base: &str,
        ready_timeout: Duration,
    ) -> Result<LaunchPlan, String> {
        let plan = match plan_llama_server_launch(cfg, gpu, free_ram_mib, self.repo_root.as_deref())
        {
            Ok(p) => p,
            Err(e) => {
                let msg = e.to_string();
                let mut st = self.status.write().await;
                st.state = BackendState::Error;
                st.last_error = Some(msg.clone());
                return Err(msg);
            }
        };
        if let Err(msg) = self.spawn_from_plan(&plan, cfg.nice_level).await {
            let mut st = self.status.write().await;
            st.state = BackendState::Error;
            st.last_error = Some(msg.clone());
            return Err(msg);
        }
        self.wait_until_healthy(client, upstream_base, ready_timeout)
            .await?;
        Ok(plan)
    }

    /// Background watchdog detecting unexpected child exits with exponential backoff & restart cap.
    pub fn spawn_watchdog(
        self: &Arc<Self>,
        cfg: Arc<RwLock<ZwaanConfig>>,
        telemetry: Arc<RwLock<zwaan_core::telemetry::HostTelemetry>>,
        client: reqwest::Client,
        upstream_base: String,
        switch_lock: Arc<Mutex<()>>,
    ) {
        if !self.managed {
            return;
        }
        let sup = Arc::clone(self);
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        tokio::spawn(async move {
            let mut healthy_since: Option<Instant> = None;
            let mut pending_recovery = false;
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = tokio::time::sleep(Duration::from_millis(200)) => {}
                }

                // Do not interfere while an explicit model switch is in progress.
                let Ok(_switch_guard) = switch_lock.try_lock() else {
                    continue;
                };

                let exited = {
                    let mut guard = sup.child.lock().await;
                    match guard.as_mut() {
                        Some(child) => match child.try_wait() {
                            Ok(Some(code)) => {
                                *guard = None;
                                Some(format!("backend exited unexpectedly ({code})"))
                            }
                            _ => None,
                        },
                        None => None,
                    }
                };

                let crash_reason = match exited {
                    Some(msg) => Some(msg),
                    None if pending_recovery => Some("previous recovery attempt failed".into()),
                    None => None,
                };

                let Some(reason) = crash_reason else {
                    if sup.status.read().await.state == BackendState::Ready {
                        let start = *healthy_since.get_or_insert_with(Instant::now);
                        if start.elapsed() >= Duration::from_secs(60) {
                            sup.status.write().await.restart_count = 0;
                        }
                    }
                    continue;
                };

                if *shutdown_rx.borrow() {
                    break;
                }
                healthy_since = None;
                let _ = fs::remove_file(sup.backend_pid_path());

                let cur_cfg = cfg.read().await.clone();
                let attempt = {
                    let mut st = sup.status.write().await;
                    st.pid = None;
                    st.restart_count += 1;
                    st.last_error = Some(reason);
                    if st.restart_count > cur_cfg.max_restarts {
                        st.state = BackendState::Error;
                        pending_recovery = false;
                        error!(
                            restarts = st.restart_count,
                            max = cur_cfg.max_restarts,
                            "backend crash restart limit exceeded; entering ERROR state"
                        );
                        continue;
                    }
                    st.state = BackendState::Restarting;
                    st.restart_count
                };

                let shift = (attempt - 1).min(10);
                let backoff_ms = cur_cfg
                    .backoff_initial_ms
                    .saturating_mul(1u64 << shift)
                    .min(cur_cfg.backoff_max_ms);
                warn!(
                    attempt,
                    max = cur_cfg.max_restarts,
                    backoff_ms,
                    "backend crashed; scheduling exponential-backoff restart"
                );
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                if *shutdown_rx.borrow() {
                    break;
                }

                let tel = telemetry.read().await.clone();
                let res = sup
                    .launch_from_config(
                        &cur_cfg,
                        &tel.gpu,
                        tel.ram.as_ref().map(|r| r.available_mib),
                        &client,
                        &upstream_base,
                        Duration::from_secs(60),
                    )
                    .await;
                match res {
                    Ok(_) => {
                        pending_recovery = false;
                    }
                    Err(err) => {
                        error!(attempt, error = %err, "backend recovery attempt failed");
                        sup.status.write().await.last_error = Some(err);
                        pending_recovery = true;
                    }
                }
            }
        });
    }
}

pub fn probe_capabilities_from_props(
    binary_path: String,
    props: &serde_json::Value,
    has_loras_endpoint: bool,
    is_moe: Option<bool>,
) -> BackendCapabilities {
    let argus = props.get("argus").and_then(|v| v.as_object());
    let libargus = argus.is_some();
    let moe_ok = is_moe.unwrap_or(true);
    let supports_native_voc = argus
        .and_then(|a| a.get("native_voc"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        && moe_ok;
    let vision = props
        .get("modalities")
        .and_then(|m| m.get("vision"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let backend_kind = argus
        .and_then(|a| a.get("backend"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let supports_adaptive_mtp = argus.and_then(|a| a.get("adaptive_mtp")).is_some();
    BackendCapabilities {
        protocol_version: 1,
        binary_path,
        libargus,
        supports_lora_adapters: has_loras_endpoint,
        supports_dynamic_k: libargus && moe_ok,
        supports_native_voc,
        supports_profile_reset: libargus,
        vision,
        backend_kind,
        supports_adaptive_mtp,
    }
}

pub fn detect_repo_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("ZWAAN_REPO_ROOT") {
        let p = PathBuf::from(env_root);
        if p.is_dir() {
            return Some(p);
        }
    }
    let cwd = std::env::current_dir().ok()?;
    for anc in cwd.ancestors() {
        if anc.join("engine/CMakeLists.txt").is_file() || anc.join("rust/Cargo.toml").is_file() {
            return Some(anc.to_path_buf());
        }
    }
    None
}

pub fn format_sse_event(event: &str, payload: &serde_json::Value) -> String {
    format!("event: {event}\ndata: {payload}\n\n")
}

pub fn ensure_valid_gguf_switch_path(raw: &str) -> Result<PathBuf, String> {
    zwaan_core::config::validate_safe_path_str(raw, "model_path", true)
        .map_err(|e| e.to_string())?;
    let p = Path::new(raw);
    let canon = fs::canonicalize(p).map_err(|_| format!("Geçersiz GGUF dosyası: {raw}"))?;
    if !canon.is_file()
        || !canon
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
    {
        return Err(format!("Geçersiz GGUF dosyası: {raw}"));
    }
    Ok(canon)
}
