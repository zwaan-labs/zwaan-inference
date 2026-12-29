//! Windows CPU topology discovery via Win32 `GetLogicalProcessorInformationEx`
//! (detecting hybrid `EfficiencyClass` P/E cores) with legacy fallback and x86 CPUID.

#[cfg(any(windows, test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WinCoreRecord {
    pub efficiency_class: u8,
    pub logical_ids: Vec<usize>,
}

#[cfg(any(windows, test))]
pub(crate) fn classify_windows_hybrid_cores(
    records: &[WinCoreRecord],
) -> (bool, Vec<usize>, Vec<usize>, Option<String>) {
    if records.is_empty() {
        return (false, Vec::new(), Vec::new(), None);
    }
    let max_eff = records
        .iter()
        .map(|r| r.efficiency_class)
        .max()
        .unwrap_or(0);
    let min_eff = records
        .iter()
        .map(|r| r.efficiency_class)
        .min()
        .unwrap_or(0);
    let is_hybrid = max_eff > min_eff;
    let mut p_ids = Vec::new();
    let mut e_ids = Vec::new();
    for r in records {
        if !is_hybrid || r.efficiency_class == max_eff {
            p_ids.extend_from_slice(&r.logical_ids);
        } else {
            e_ids.extend_from_slice(&r.logical_ids);
        }
    }
    p_ids.sort_unstable();
    p_ids.dedup();
    e_ids.sort_unstable();
    e_ids.dedup();
    let mask = is_hybrid
        .then(|| super::format_cpu_mask_hex(&p_ids))
        .flatten();
    (is_hybrid, p_ids, e_ids, mask)
}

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
    // SAFETY: CPUID leaf 0x8000_0000 is universally supported on x86/x86_64.
    #[allow(unused_unsafe)]
    let max_ext = unsafe { __cpuid(0x8000_0000) }.eax;
    if max_ext < 0x8000_0004 {
        return None;
    }
    // SAFETY: Guarded by `max_ext >= 0x8000_0004`.
    #[allow(unused_unsafe)]
    let l2 = unsafe { __cpuid(0x8000_0002) };
    // SAFETY: Guarded by `max_ext >= 0x8000_0004`.
    #[allow(unused_unsafe)]
    let l3 = unsafe { __cpuid(0x8000_0003) };
    // SAFETY: Guarded by `max_ext >= 0x8000_0004`.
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
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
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
    let mut core_records: Vec<WinCoreRecord> = Vec::new();

    // Prefer GetLogicalProcessorInformationEx to capture Windows 10/11 EfficiencyClass P/E cores.
    #[cfg(target_pointer_width = "64")]
    {
        let mut ex_len: u32 = 0;
        // SAFETY: Passing null buffer with valid `&mut ex_len` queries required byte length per Win32 docs.
        unsafe {
            let _ = GetLogicalProcessorInformationEx(
                REL_PROCESSOR_CORE,
                std::ptr::null_mut(),
                &mut ex_len,
            );
        }
        if ex_len > 0 {
            let mut ex_buf = vec![0u8; ex_len as usize];
            // SAFETY: `ex_buf` is allocated and writable for `ex_len` bytes, updated with bytes written on return.
            if unsafe {
                GetLogicalProcessorInformationEx(
                    REL_PROCESSOR_CORE,
                    ex_buf.as_mut_ptr(),
                    &mut ex_len,
                )
            } != 0
            {
                let mut off = 0usize;
                while off + 48 <= ex_len as usize {
                    let rel = u32::from_le_bytes(ex_buf[off..off + 4].try_into().unwrap());
                    let sz =
                        u32::from_le_bytes(ex_buf[off + 4..off + 8].try_into().unwrap()) as usize;
                    if sz == 0 || off + sz > ex_len as usize {
                        break;
                    }
                    if rel == REL_PROCESSOR_CORE && sz >= 48 {
                        let eff = ex_buf[off + 9];
                        let group_count =
                            u16::from_le_bytes(ex_buf[off + 30..off + 32].try_into().unwrap());
                        let group =
                            u16::from_le_bytes(ex_buf[off + 40..off + 42].try_into().unwrap());
                        if group_count >= 1 && group == 0 {
                            let mask =
                                u64::from_le_bytes(ex_buf[off + 32..off + 40].try_into().unwrap());
                            let mut ids = Vec::new();
                            for bit in 0..64 {
                                if (mask & (1u64 << bit)) != 0 {
                                    ids.push(bit);
                                }
                            }
                            if !ids.is_empty() {
                                core_records.push(WinCoreRecord {
                                    efficiency_class: eff,
                                    logical_ids: ids,
                                });
                            }
                        }
                    }
                    off += sz;
                }
            }
        }
    }

    let elem_size = std::mem::size_of::<SystemLogicalProcessorInformation>();
    let mut ret_len: u32 = 0;
    // SAFETY: Passing null buffer with valid `&mut ret_len` queries required byte length per Win32 docs.
    unsafe {
        let _ = GetLogicalProcessorInformation(std::ptr::null_mut(), &mut ret_len);
    }
    if ret_len > 0 && elem_size > 0 {
        let cap = (ret_len as usize).div_ceil(elem_size);
        // SAFETY: `SystemLogicalProcessorInformation` is a `repr(C)` POD struct/union where all-zero bytes are valid.
        let mut buf: Vec<SystemLogicalProcessorInformation> =
            vec![unsafe { std::mem::zeroed() }; cap];
        let mut actual_len = (buf.len() * elem_size) as u32;
        // SAFETY: `buf` is writable for `actual_len` bytes matching `buf.len() * elem_size`.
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
                        // SAFETY: Win32 guarantees `entry.info.cache` is the active union variant when `relationship == REL_CACHE`.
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

    let (is_hybrid_pe, p_core_logical_ids, e_core_logical_ids, p_core_cpu_mask) =
        if !core_records.is_empty() {
            classify_windows_hybrid_cores(&core_records)
        } else {
            (false, (0..physical_cores).collect(), Vec::new(), None)
        };
    let p_phys = if is_hybrid_pe {
        let max_eff = core_records
            .iter()
            .map(|r| r.efficiency_class)
            .max()
            .unwrap_or(0);
        core_records
            .iter()
            .filter(|r| r.efficiency_class == max_eff)
            .count()
            .max(1)
    } else {
        physical_cores.max(1)
    };

    CpuTopology {
        model_name,
        arch: std::env::consts::ARCH.to_string(),
        logical_cores,
        physical_cores,
        smt_enabled,
        is_hybrid_pe,
        p_core_logical_ids,
        e_core_logical_ids,
        numa_nodes,
        caches,
        isa: detect_cpu_isa(),
        recommended_decode_threads: p_phys,
        recommended_batch_threads: if is_hybrid_pe {
            physical_cores.max(p_phys)
        } else {
            logical_cores.max(p_phys)
        },
        p_core_cpu_mask,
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

    #[test]
    fn classifies_windows_hybrid_efficiency_classes() {
        let recs = vec![
            WinCoreRecord {
                efficiency_class: 1,
                logical_ids: vec![0, 1],
            },
            WinCoreRecord {
                efficiency_class: 1,
                logical_ids: vec![2, 3],
            },
            WinCoreRecord {
                efficiency_class: 0,
                logical_ids: vec![4],
            },
            WinCoreRecord {
                efficiency_class: 0,
                logical_ids: vec![5],
            },
        ];
        let (hybrid, p, e, mask) = classify_windows_hybrid_cores(&recs);
        assert!(hybrid);
        assert_eq!(p, vec![0, 1, 2, 3]);
        assert_eq!(e, vec![4, 5]);
        assert_eq!(mask.as_deref(), Some("0xf"));
    }
}
