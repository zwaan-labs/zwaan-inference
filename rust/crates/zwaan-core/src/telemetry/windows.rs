//! Windows physical memory telemetry via `GlobalMemoryStatusEx`.

use super::{round1, RamMetrics};

pub(crate) fn read_ram_metrics_windows() -> Option<RamMetrics> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut ms = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `ms` is an initialized `MemoryStatusEx` with `dw_length` set to its exact struct size.
    if unsafe { GlobalMemoryStatusEx(&mut ms) } == 0 {
        return None;
    }
    let total_mib = (ms.ull_total_phys as f64) / (1024.0 * 1024.0);
    let avail_mib = (ms.ull_avail_phys as f64) / (1024.0 * 1024.0);
    let used_mib = (total_mib - avail_mib).max(0.0);
    Some(RamMetrics {
        total_mib: round1(total_mib),
        available_mib: round1(avail_mib),
        used_mib: round1(used_mib),
        total_gib: round1(total_mib / 1024.0),
        used_gib: round1(used_mib / 1024.0),
        // Windows ullTotalPageFile is commit limit (RAM + pagefile), not swap; keep swap 0.
        swap_total_mib: 0.0,
        swap_free_mib: 0.0,
        cgroup_limit_mib: None,
        cgroup_available_mib: None,
        psi_some_avg10: None,
        psi_full_avg10: None,
        available_is_estimated: None,
        memory_pressure_level: None,
        win_commit_total_mib: Some(round1((ms.ull_total_page_file as f64) / (1024.0 * 1024.0))),
        win_commit_avail_mib: Some(round1((ms.ull_avail_page_file as f64) / (1024.0 * 1024.0))),
        ..Default::default()
    })
}
