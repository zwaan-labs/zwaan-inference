//! Windows CPU topology discovery via Win32 `GetLogicalProcessorInformation` and x86 CPUID.

#[cfg(any(windows, test))]
pub(crate) fn parse_x86_cpuid_brand(leaves: &[[u32; 4]; 3]) -> Option<String> {
    let mut bytes = Vec::with_capacity(48);
    for leaf in leaves {
        for reg in leaf {
            bytes.extend_from_slice(&reg.to_le_bytes());
        }
    }
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let s = String::from_utf8_lossy(&bytes[..end]).trim().to_string();
    (!s.is_empty()).then_some(s)
}

#[cfg(all(windows, any(target_arch = "x86", target_arch = "x86_64")))]
fn detect_x86_cpuid_brand() -> Option<String> {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;

    // Older Rust toolchains mark __cpuid unsafe while newer ones make it safe.
    #[allow(unused_unsafe)]
    let max_ext = unsafe { __cpuid(0x8000_0000) }.eax;
    if max_ext < 0x8000_0004 {
        return None;
    }
    #[allow(unused_unsafe)]
    let l2 = unsafe { __cpuid(0x8000_0002) };
    #[allow(unused_unsafe)]
    let l3 = unsafe { __cpuid(0x8000_0003) };
    #[allow(unused_unsafe)]
    let l4 = unsafe { __cpuid(0x8000_0004) };
    parse_x86_cpuid_brand(&[
        [l2.eax, l2.ebx, l2.ecx, l2.edx],
        [l3.eax, l3.ebx, l3.ecx, l3.edx],
        [l4.eax, l4.ebx, l4.ecx, l4.edx],
    ])
}

#[cfg(windows)]
pub(crate) fn discover_cpu_topology_windows() -> super::CpuTopology {
    use super::{detect_cpu_isa, CpuCacheHierarchy, CpuTopology};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CacheDescriptor {
        level: u8,
        associativity: u8,
        line_size: u16,
        size: u32,
        cache_type: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    union ProcInfoUnion {
        flags: u8,
        node_number: u32,
        cache: CacheDescriptor,
        reserved: [u64; 2],
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SystemLogicalProcessorInformation {
        processor_mask: usize,
        relationship: u32,
        info: ProcInfoUnion,
    }
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<SystemLogicalProcessorInformation>() == 32);

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformation(
            buffer: *mut SystemLogicalProcessorInformation,
            returned_length: *mut u32,
        ) -> i32;
    }

    const REL_PROCESSOR_CORE: u32 = 0;
    const REL_NUMA_NODE: u32 = 1;
    const REL_CACHE: u32 = 2;
    const CACHE_INSTRUCTION: u32 = 1;
    const CACHE_DATA: u32 = 2;

    let mut logical_cores = 0usize;
    let mut physical_cores = 0usize;
    let mut numa_nodes = 0usize;
    let mut caches = CpuCacheHierarchy::default();

    let elem_size = std::mem::size_of::<SystemLogicalProcessorInformation>();
    let mut ret_len: u32 = 0;
    unsafe {
        let _ = GetLogicalProcessorInformation(std::ptr::null_mut(), &mut ret_len);
    }
    if ret_len > 0 && elem_size > 0 {
        let cap = (ret_len as usize).div_ceil(elem_size);
        let mut buf: Vec<SystemLogicalProcessorInformation> =
            vec![unsafe { std::mem::zeroed() }; cap];
        let mut actual_len = (buf.len() * elem_size) as u32;
        let ok = unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut actual_len) };
        if ok != 0 {
            let count = (actual_len as usize) / elem_size;
            for entry in &buf[..count] {
                match entry.relationship {
                    REL_PROCESSOR_CORE => {
                        physical_cores += 1;
                        logical_cores += entry.processor_mask.count_ones() as usize;
                    }
                    REL_NUMA_NODE => {
                        numa_nodes += 1;
                    }
                    REL_CACHE => {
                        let c = unsafe { entry.info.cache };
                        let kib = u64::from(c.size) / 1024;
                        match (c.level, c.cache_type) {
                            (1, CACHE_DATA) => caches.l1d_kib = caches.l1d_kib.max(kib),
                            (1, CACHE_INSTRUCTION) => caches.l1i_kib = caches.l1i_kib.max(kib),
                            (2, _) => caches.l2_kib = caches.l2_kib.max(kib),
                            (3, _) => caches.l3_kib = caches.l3_kib.max(kib),
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if logical_cores == 0 {
        logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
    }
    if physical_cores == 0 {
        physical_cores = (logical_cores / 2).max(1);
    }
    let smt_enabled = logical_cores > physical_cores;
    let numa_nodes = numa_nodes.max(1);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let model_name = detect_x86_cpuid_brand().unwrap_or_else(|| std::env::consts::ARCH.to_string());
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let model_name = std::env::consts::ARCH.to_string();

    CpuTopology {
        model_name,
        arch: std::env::consts::ARCH.to_string(),
        logical_cores,
        physical_cores,
        smt_enabled,
        is_hybrid_pe: false,
        p_core_logical_ids: (0..physical_cores).collect(),
        e_core_logical_ids: Vec::new(),
        numa_nodes,
        caches,
        isa: detect_cpu_isa(),
        recommended_decode_threads: physical_cores.max(1),
        recommended_batch_threads: logical_cores.max(physical_cores.max(1)),
        p_core_cpu_mask: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_x86_cpuid_brand_string() {
        let raw = b"  AMD Ryzen 7 6800H with Radeon Graphics\0\0\0\0\0\0\0\0";
        let mut leaves = [[0u32; 4]; 3];
        for (i, leaf) in leaves.iter_mut().enumerate() {
            for (j, word) in leaf.iter_mut().enumerate() {
                let off = i * 16 + j * 4;
                *word = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            }
        }
        assert_eq!(
            parse_x86_cpuid_brand(&leaves).as_deref(),
            Some("AMD Ryzen 7 6800H with Radeon Graphics")
        );
        assert_eq!(parse_x86_cpuid_brand(&[[0u32; 4]; 3]), None);
    }
}
