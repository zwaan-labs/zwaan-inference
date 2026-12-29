//! macOS CPU topology and `sysctlbyname` helpers.

pub(crate) fn sysctl_u64(name: &str) -> Option<u64> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut val: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    // SAFETY: `cname` is NUL-terminated, `val` is writable for `size` bytes, and `sysctlbyname` writes at most `size` bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            (&mut val as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 {
        // Handle 32-bit int sysctls cleanly on little-endian macOS hosts.
        if size == std::mem::size_of::<u32>() {
            Some(val & 0xFFFF_FFFF)
        } else {
            Some(val)
        }
    } else {
        None
    }
}

fn sysctl_string(name: &str) -> Option<String> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut size: libc::size_t = 0;
    // SAFETY: `cname` is NUL-terminated; passing null `oldp` safely queries required byte length into `size`.
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size == 0 || size > 4096 {
        return None;
    }
    let mut buf = vec![0u8; size];
    // SAFETY: `cname` is NUL-terminated and `buf` holds `size` writable bytes (`<= 4096`).
    let rc2 = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc2 != 0 {
        return None;
    }
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub(crate) fn discover_cpu_topology_macos() -> super::CpuTopology {
    use super::{detect_cpu_isa, CpuCacheHierarchy, CpuTopology};

    let logical_cores = sysctl_u64("hw.logicalcpu")
        .or_else(|| sysctl_u64("hw.ncpu"))
        .map(|v| v as usize)
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1)
        .max(1);
    let physical_cores = sysctl_u64("hw.physicalcpu")
        .map(|v| v as usize)
        .unwrap_or(logical_cores)
        .max(1);
    let smt_enabled = logical_cores > physical_cores;

    // Apple Silicon exposes perflevel0 (P-cores) and perflevel1 (E-cores) without hardcoding chip names.
    let perf0 = sysctl_u64("hw.perflevel0.physicalcpu").unwrap_or(0) as usize;
    let perf1 = sysctl_u64("hw.perflevel1.physicalcpu").unwrap_or(0) as usize;
    let is_hybrid_pe = perf0 > 0 && perf1 > 0;
    let p_phys = if is_hybrid_pe { perf0 } else { physical_cores };
    let caches = CpuCacheHierarchy {
        l1d_kib: sysctl_u64("hw.l1dcachesize").unwrap_or(0) / 1024,
        l1i_kib: sysctl_u64("hw.l1icachesize").unwrap_or(0) / 1024,
        l2_kib: sysctl_u64("hw.l2cachesize").unwrap_or(0) / 1024,
        l3_kib: sysctl_u64("hw.l3cachesize").unwrap_or(0) / 1024,
    };
    let model_name = sysctl_string("machdep.cpu.brand_string")
        .or_else(|| sysctl_string("hw.model"))
        .unwrap_or_else(|| std::env::consts::ARCH.to_string());

    CpuTopology {
        model_name,
        arch: std::env::consts::ARCH.to_string(),
        logical_cores,
        physical_cores,
        smt_enabled,
        is_hybrid_pe,
        p_core_logical_ids: Vec::new(),
        e_core_logical_ids: Vec::new(),
        numa_nodes: 1,
        caches,
        isa: detect_cpu_isa(),
        recommended_decode_threads: p_phys.max(1),
        recommended_batch_threads: if is_hybrid_pe {
            physical_cores.max(p_phys)
        } else {
            logical_cores.max(p_phys)
        },
        p_core_cpu_mask: None,
    }
}
