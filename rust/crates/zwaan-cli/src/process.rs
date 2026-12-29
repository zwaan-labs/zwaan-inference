//! Platform PID lookup, safe process shutdown, and log-tail helpers for `zwaan` CLI.

use std::fs;
use std::path::Path;
#[cfg(unix)]
use std::time::Duration;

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
        // SAFETY: `h` is a valid process handle from `OpenProcess`, `buf` is writable for `buf.len()` UTF-16 elements, and `len` points to its initialized capacity.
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
        // SAFETY: Handle from `OpenProcess` is null-checked before use, output pointers are valid stack locals, and `CloseHandle` runs before return.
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
        // SAFETY: Handle from `OpenProcess` is null-checked before use, output pointers are valid stack locals, and `CloseHandle` runs on every path.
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
        // SAFETY: `pid > 1` was validated above; signal 0 probes existence without delivering a signal.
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
        // SAFETY: `pid > 1` was verified live by `read_live_pid`; `SIGTERM` requests clean exit.
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
        for _ in 0..60 {
            std::thread::sleep(Duration::from_millis(100));
            // SAFETY: `pid > 1`; signal 0 probes process existence without side effects.
            if unsafe { libc::kill(pid, 0) != 0 } {
                let _ = fs::remove_file(pid_file);
                return true;
            }
        }
        // SAFETY: `pid > 1` remained alive past the grace period; `SIGKILL` forces exit.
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
