//! macOS memory and memory-pressure telemetry via Mach `host_statistics64` and `sysctl`.

use super::{round1, RamMetrics};

pub(crate) fn read_ram_metrics_macos() -> Option<RamMetrics> {
    const HOST_VM_INFO64: i32 = 4;
    const HOST_VM_INFO64_COUNT: u32 = 38;
    const KERN_SUCCESS: i32 = 0;
    extern "C" {
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(
            host_priv: u32,
            flavor: i32,
            host_info64_out: *mut u32,
            host_info64_out_cnt: *mut u32,
        ) -> i32;
    }

    let total_bytes = crate::hw_discovery::macos_cpu::sysctl_u64("hw.memsize")?;
    if total_bytes == 0 {
        return None;
    }

    let mut page_size: usize = 0;
    let mut avail_bytes: u64 = 0;
    // SAFETY: `mach_host_self` takes no pointer args and returns the host send right.
    let host = unsafe { mach_host_self() };
    // SAFETY: `page_size` is a valid writable stack local.
    if unsafe { host_page_size(host, &mut page_size) } == KERN_SUCCESS && page_size > 0 {
        let mut vm_buf = [0u32; 64];
        let mut count = HOST_VM_INFO64_COUNT;
        // SAFETY: `vm_buf` (64 u32s) exceeds `HOST_VM_INFO64_COUNT` (38 u32s), and `count` is a valid stack local.
        if unsafe { host_statistics64(host, HOST_VM_INFO64, vm_buf.as_mut_ptr(), &mut count) }
            == KERN_SUCCESS
        {
            // vm_statistics64 layout: [0]=free_count, [1]=active_count, [2]=inactive_count, [3]=wire_count.
            let free_pages = u64::from(vm_buf[0]);
            let inactive_pages = u64::from(vm_buf[2]);
            avail_bytes = (free_pages + inactive_pages).saturating_mul(page_size as u64);
        }
    }

    let raw_pressure_level =
        crate::hw_discovery::macos_cpu::sysctl_u64("kern.memorystatus_vm_pressure_level");
    let memory_pressure_level = raw_pressure_level.map(|level| match level {
        1 => "normal".to_string(),
        2 => "warn".to_string(),
        4 => "critical".to_string(),
        other => format!("unknown({other})"),
    });
    let memorystatus_pressure_level = raw_pressure_level.and_then(|l| u32::try_from(l).ok());

    let total_mib = (total_bytes as f64) / (1024.0 * 1024.0);
    let avail_mib = (avail_bytes as f64) / (1024.0 * 1024.0);
    let used_mib = (total_mib - avail_mib).max(0.0);
    Some(RamMetrics {
        total_mib: round1(total_mib),
        available_mib: round1(avail_mib),
        used_mib: round1(used_mib),
        total_gib: round1(total_mib / 1024.0),
        used_gib: round1(used_mib / 1024.0),
        swap_total_mib: 0.0,
        swap_free_mib: 0.0,
        cgroup_limit_mib: None,
        cgroup_available_mib: None,
        psi_some_avg10: None,
        psi_full_avg10: None,
        available_is_estimated: Some(true),
        memory_pressure_level,
        memorystatus_pressure_level,
        ..Default::default()
    })
}
