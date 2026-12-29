//! Exclusive process singleton lock (`flock`) preventing concurrent `zwaand` instances
//! from racing over the same runtime directory, gateway port, or `llama-server` backend.

use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

/// Guard holding an exclusive OS-level advisory lock on `<runtime_dir>/zwaand.lock`.
/// Dropping this guard releases the lock automatically (including on process crash/SIGKILL).
#[derive(Debug)]
pub struct InstanceLock {
    _file: File,
    path: PathBuf,
}

impl InstanceLock {
    /// Acquire a non-blocking exclusive lock at `path` and record the current PID inside it.
    pub fn acquire(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating runtime dir {}: {e}", parent.display()))?;
        }

        let mut opts = OpenOptions::new();
        opts.create(true).read(true).write(true).truncate(false);
        #[cfg(windows)]
        {
            // share_mode(0) grants an exclusive OS-level handle lock released automatically on crash/exit.
            opts.share_mode(0);
        }
        let mut file = opts.open(path).map_err(|e| {
            #[cfg(windows)]
            {
                // ERROR_SHARING_VIOLATION (32) indicates another zwaand process holds the lock.
                if e.raw_os_error() == Some(32) {
                    return format!(
                        "another zwaand instance already holds {}; refusing to start duplicate daemon",
                        path.display()
                    );
                }
            }
            format!("failed opening lock file {}: {e}", path.display())
        })?;

        #[cfg(unix)]
        {
            // SAFETY: `file` is an open owned file descriptor for the duration of this call.
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                let holder = fs::read_to_string(path)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.raw_os_error() == Some(libc::EWOULDBLOCK)
                {
                    let detail = holder
                        .map(|pid| format!(" (holder pid={pid})"))
                        .unwrap_or_default();
                    return Err(format!(
                        "another zwaand instance already holds {}{detail}; refusing to start duplicate daemon",
                        path.display()
                    ));
                }
                return Err(format!("flock failed on {}: {err}", path.display()));
            }
        }

        let _ = file.set_len(0);
        let _ = file.seek(SeekFrom::Start(0));
        let _ = writeln!(file, "{}", std::process::id());
        let _ = file.sync_data();

        Ok(Self {
            _file: file,
            path: path.to_path_buf(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for InstanceLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            // Explicitly unlock the open file description before close() so a concurrent
            // fork()/posix_spawn() window in another thread cannot pin flock past Drop.
            let fd = self._file.as_raw_fd();
            loop {
                // SAFETY: `fd` is the owned open file descriptor held by `self._file` and not yet closed.
                let rc = unsafe { libc::flock(fd, libc::LOCK_UN) };
                if rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn exclusive_lock_blocks_second_acquire_until_dropped() {
        let tmp = TempDir::new().unwrap();
        let lock_path = tmp.path().join("zwaand.lock");

        let first = InstanceLock::acquire(&lock_path).expect("first acquire must succeed");
        assert_eq!(first.path(), lock_path.as_path());

        let second = InstanceLock::acquire(&lock_path);
        assert!(
            second.is_err(),
            "second concurrent acquire must be rejected"
        );
        let msg = second.unwrap_err();
        assert!(
            msg.contains("already holds"),
            "unexpected error message: {msg}"
        );

        drop(first);

        let third = InstanceLock::acquire(&lock_path)
            .expect("acquire must succeed cleanly after first guard drops");
        assert_eq!(third.path(), lock_path.as_path());
    }

    #[cfg(unix)]
    #[test]
    fn drop_unlocks_even_when_open_file_description_is_duplicated() {
        let tmp = TempDir::new().unwrap();
        let lock_path = tmp.path().join("zwaand.lock");

        let first = InstanceLock::acquire(&lock_path).expect("first acquire must succeed");
        // SAFETY: `first._file` is a valid open owned file descriptor; `F_GETFD` takes no pointer arguments.
        let fd_flags = unsafe { libc::fcntl(first._file.as_raw_fd(), libc::F_GETFD) };
        assert!(
            fd_flags >= 0 && (fd_flags & libc::FD_CLOEXEC) != 0,
            "lock file descriptor must carry FD_CLOEXEC (flags={fd_flags})"
        );
        // Simulate a concurrent fork() child briefly inheriting the open file description.
        let inherited = first
            ._file
            .try_clone()
            .expect("try_clone simulates inherited fd");

        assert!(InstanceLock::acquire(&lock_path).is_err());
        drop(first);

        let reacquired = InstanceLock::acquire(&lock_path)
            .expect("Drop must call LOCK_UN so duplicated fd cannot keep flock held");
        assert_eq!(reacquired.path(), lock_path.as_path());
        drop(inherited);
    }
}
