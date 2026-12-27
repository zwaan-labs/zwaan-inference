//! Opt-in portable thread-affinity helpers respecting OS/cgroup allowed CPU sets.
//!
//! Zero new crate dependencies: uses Linux `sched_getaffinity`/`sched_setaffinity`
//! on `pid = 0` (calling thread) and safe no-op `false` fallback on unsupported OSes.

use super::CpuTopology;

/// Pin the calling thread to the intersection of `cpu_ids` and the thread's
/// currently allowed CPU mask (respecting cgroup cpuset / `taskset`).
/// Returns `true` only if affinity was applied successfully.
pub fn pin_current_thread_to_cpus(cpu_ids: &[usize]) -> bool {
    if cpu_ids.is_empty() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        const CPU_SET_WORDS: usize = 16; // 1024 CPUs (standard glibc cpu_set_t = 128 B)
        const CPU_SET_BYTES: usize = CPU_SET_WORDS * std::mem::size_of::<u64>();
        extern "C" {
            fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u64) -> i32;
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
        }
        let mut allowed = [0u64; CPU_SET_WORDS];
        // SAFETY: `pid = 0` queries the calling thread; `allowed` is a valid writable 128-byte `cpu_set_t` buffer.
        if unsafe { sched_getaffinity(0, CPU_SET_BYTES, allowed.as_mut_ptr()) } != 0 {
            return false;
        }
        let mut target = [0u64; CPU_SET_WORDS];
        let mut added = 0usize;
        for &id in cpu_ids {
            let word = id / 64;
            let bit = id % 64;
            if word < CPU_SET_WORDS && (allowed[word] & (1u64 << bit)) != 0 {
                target[word] |= 1u64 << bit;
                added += 1;
            }
        }
        if added == 0 {
            return false;
        }
        // SAFETY: `pid = 0` targets the calling thread; `target` is a valid 128-byte initialized subset of `allowed`.
        unsafe { sched_setaffinity(0, CPU_SET_BYTES, target.as_ptr()) == 0 }
    }
    #[cfg(windows)]
    {
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadAffinityMask(h_thread: isize, dw_thread_affinity_mask: usize) -> usize;
        }
        let mut mask = 0usize;
        let bits = std::mem::size_of::<usize>() * 8;
        for &id in cpu_ids {
            if id < bits {
                mask |= 1usize << id;
            }
        }
        if mask == 0 {
            return false;
        }
        // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle and `mask` is non-zero.
        unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = cpu_ids;
        false
    }
}

/// Pin the calling thread to discovered physical P-cores (safe no-op if unavailable).
pub fn pin_current_thread_to_p_cores(topo: &CpuTopology) -> bool {
    pin_current_thread_to_cpus(&topo.p_core_logical_ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_and_out_of_range_masks() {
        assert!(!pin_current_thread_to_cpus(&[]));
        assert!(!pin_current_thread_to_cpus(&[65535]));
    }
}
