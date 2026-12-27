use super::*;
use tempfile::TempDir;

#[test]
fn parses_real_sysfs_hybrid_pe_cpu_numa_caches_and_psi() {
    let tmp = TempDir::new().unwrap();
    let cpu_root = tmp.path().join("cpu");
    let node_root = tmp.path().join("node");

    for (id, core_id, freq) in [
        (0usize, 0u32, 5000000u64),
        (1, 0, 5000000),
        (2, 1, 5000000),
        (3, 1, 5000000),
        (4, 2, 3200000),
        (5, 3, 3200000),
    ] {
        let d = cpu_root.join(format!("cpu{id}"));
        fs::create_dir_all(d.join("topology")).unwrap();
        fs::create_dir_all(d.join("cpufreq")).unwrap();
        fs::write(d.join("topology/physical_package_id"), "0\n").unwrap();
        fs::write(d.join("topology/core_id"), format!("{core_id}\n")).unwrap();
        fs::write(d.join("cpufreq/cpuinfo_max_freq"), format!("{freq}\n")).unwrap();
    }
    for (idx, level, ctype, sz) in [
        (0, "1", "Data", "48K"),
        (1, "1", "Instruction", "32K"),
        (2, "2", "Unified", "1280K"),
        (3, "3", "Unified", "12M"),
    ] {
        let cd = cpu_root.join(format!("cpu0/cache/index{idx}"));
        fs::create_dir_all(&cd).unwrap();
        fs::write(cd.join("level"), format!("{level}\n")).unwrap();
        fs::write(cd.join("type"), format!("{ctype}\n")).unwrap();
        fs::write(cd.join("size"), format!("{sz}\n")).unwrap();
    }
    fs::create_dir_all(node_root.join("node0")).unwrap();
    fs::write(node_root.join("node0/cpulist"), "0-5\n").unwrap();
    let cpuinfo = tmp.path().join("cpuinfo");
    fs::write(&cpuinfo, "model name\t: Test Hybrid CPU\n").unwrap();

    let topo = discover_cpu_topology_from(&cpu_root, &node_root, &cpuinfo);
    assert_eq!(topo.logical_cores, 6);
    assert_eq!(topo.physical_cores, 4);
    assert!(topo.smt_enabled);
    assert!(topo.is_hybrid_pe);
    assert_eq!(topo.p_core_logical_ids, vec![0, 1, 2, 3]);
    assert_eq!(topo.e_core_logical_ids, vec![4, 5]);
    assert_eq!(topo.recommended_decode_threads, 2);
    assert_eq!(topo.p_core_cpu_mask.as_deref(), Some("0xf"));
    assert_eq!(topo.caches.l1d_kib, 48);
    assert_eq!(topo.caches.l3_kib, 12 * 1024);
    assert_eq!(topo.numa_nodes, 1);

    let meminfo = tmp.path().join("meminfo");
    fs::write(
        &meminfo,
        "MemTotal: 32768000 kB\nMemAvailable: 24576000 kB\nSwapTotal: 4096000 kB\nSwapFree: 3072000 kB\n",
    )
    .unwrap();
    let psi = tmp.path().join("psi_mem");
    fs::write(
        &psi,
        "some avg10=1.25 avg60=0.50 avg300=0.10 total=100\nfull avg10=0.15 avg60=0.05 avg300=0.00 total=10\n",
    )
    .unwrap();
    let health = read_system_health_from(&meminfo, &psi);
    assert!((health.swap_used_mib - 1000.0).abs() < 0.2);
    assert_eq!(health.psi_some_avg10, Some(1.25));
    assert_eq!(health.psi_full_avg10, Some(0.15));
}

#[test]
fn discovers_cache_when_cpu0_is_offline_and_caps_system_health_by_cgroup() {
    let tmp = TempDir::new().unwrap();
    let cpu_root = tmp.path().join("cpu");
    let node_root = tmp.path().join("node");

    let d0 = cpu_root.join("cpu0");
    fs::create_dir_all(&d0).unwrap();
    fs::write(d0.join("online"), "0\n").unwrap();

    let d1 = cpu_root.join("cpu1");
    fs::create_dir_all(d1.join("topology")).unwrap();
    fs::create_dir_all(d1.join("cache/index0")).unwrap();
    fs::write(d1.join("online"), "1\n").unwrap();
    fs::write(d1.join("topology/physical_package_id"), "0\n").unwrap();
    fs::write(d1.join("topology/core_id"), "1\n").unwrap();
    fs::write(d1.join("cache/index0/level"), "1\n").unwrap();
    fs::write(d1.join("cache/index0/type"), "Data\n").unwrap();
    fs::write(d1.join("cache/index0/size"), "64K\n").unwrap();

    let topo = discover_cpu_topology_from(&cpu_root, &node_root, &tmp.path().join("cpuinfo"));
    assert_eq!(topo.logical_cores, 1);
    assert_eq!(topo.caches.l1d_kib, 64);

    #[cfg(target_os = "linux")]
    {
        let meminfo = tmp.path().join("meminfo");
        fs::write(
            &meminfo,
            "MemTotal: 32768000 kB\nMemAvailable: 24576000 kB\n",
        )
        .unwrap();
        let proc_cg = tmp.path().join("proc_cg");
        fs::write(&proc_cg, "0::/job\n").unwrap();
        let cg_root = tmp.path().join("cg");
        fs::create_dir_all(cg_root.join("job")).unwrap();
        fs::write(cg_root.join("job/memory.max"), format!("{}\n", 8u64 << 30)).unwrap();
        fs::write(
            cg_root.join("job/memory.current"),
            format!("{}\n", 2u64 << 30),
        )
        .unwrap();
        let health = read_system_health_with_cgroup(
            &meminfo,
            &tmp.path().join("no_psi"),
            &proc_cg,
            &cg_root,
        );
        assert!((health.ram_total_mib - 8192.0).abs() < 0.2);
        assert!((health.ram_available_mib - 6144.0).abs() < 0.2);

        // Nested cgroups: stricter parent (6 GiB) overrides looser child (12 GiB).
        let nested_cg = tmp.path().join("nested_cg");
        let child = nested_cg.join("parent/child");
        fs::create_dir_all(&child).unwrap();
        fs::write(
            nested_cg.join("parent/memory.max"),
            format!("{}\n", 6u64 << 30),
        )
        .unwrap();
        fs::write(
            nested_cg.join("parent/memory.current"),
            format!("{}\n", 4u64 << 30),
        )
        .unwrap();
        fs::write(child.join("memory.max"), format!("{}\n", 12u64 << 30)).unwrap();
        fs::write(child.join("memory.current"), format!("{}\n", 1u64 << 30)).unwrap();
        let proc_nested = tmp.path().join("proc_nested");
        fs::write(&proc_nested, "0::/parent/child\n").unwrap();
        let h_nested = read_system_health_with_cgroup(
            &meminfo,
            &tmp.path().join("no_psi"),
            &proc_nested,
            &nested_cg,
        );
        assert!((h_nested.ram_total_mib - 6144.0).abs() < 0.2);
        assert!((h_nested.ram_available_mib - 2048.0).abs() < 0.2);

        // Nested cgroups: stricter child headroom (1 GiB avail under 8 GiB max) overrides
        // looser parent headroom (5 GiB avail under 6 GiB max) independently of limit.
        let tight_child_cg = tmp.path().join("tight_child_cg");
        let tc = tight_child_cg.join("parent/child");
        fs::create_dir_all(&tc).unwrap();
        fs::write(
            tight_child_cg.join("parent/memory.max"),
            format!("{}\n", 6u64 << 30),
        )
        .unwrap();
        fs::write(
            tight_child_cg.join("parent/memory.current"),
            format!("{}\n", 1u64 << 30),
        )
        .unwrap();
        fs::write(tc.join("memory.max"), format!("{}\n", 8u64 << 30)).unwrap();
        fs::write(tc.join("memory.current"), format!("{}\n", 7u64 << 30)).unwrap();
        let h_tc = read_system_health_with_cgroup(
            &meminfo,
            &tmp.path().join("no_psi"),
            &proc_nested,
            &tight_child_cg,
        );
        assert!((h_tc.ram_total_mib - 6144.0).abs() < 0.2);
        assert!((h_tc.ram_available_mib - 1024.0).abs() < 0.2);

        // Unlimited ("max") preserves host /proc/meminfo limits.
        let max_cg = tmp.path().join("max_cg");
        fs::create_dir_all(max_cg.join("app")).unwrap();
        fs::write(max_cg.join("app/memory.max"), "max\n").unwrap();
        fs::write(max_cg.join("memory.max"), "max\n").unwrap();
        let proc_max = tmp.path().join("proc_max");
        fs::write(&proc_max, "0::/app\n").unwrap();
        let h_max = read_system_health_with_cgroup(
            &meminfo,
            &tmp.path().join("no_psi"),
            &proc_max,
            &max_cg,
        );
        assert!((h_max.ram_total_mib - 32000.0).abs() < 0.5);
        assert!((h_max.ram_available_mib - 24000.0).abs() < 0.5);

        // Constrained container with inactive_file reclaim + root cgroup over-limit saturation.
        let cont_cg = tmp.path().join("cont_cg");
        fs::create_dir_all(cont_cg.join("c")).unwrap();
        fs::write(cont_cg.join("c/memory.max"), format!("{}\n", 4u64 << 30)).unwrap();
        fs::write(
            cont_cg.join("c/memory.current"),
            format!("{}\n", 3u64 << 30),
        )
        .unwrap();
        fs::write(
            cont_cg.join("c/memory.stat"),
            format!("anon 100\ninactive_file {}\n", 512u64 << 20),
        )
        .unwrap();
        let proc_c = tmp.path().join("proc_c");
        fs::write(&proc_c, "0::/c\n").unwrap();
        let h_cont =
            read_system_health_with_cgroup(&meminfo, &tmp.path().join("no_psi"), &proc_c, &cont_cg);
        assert!((h_cont.ram_total_mib - 4096.0).abs() < 0.2);
        assert!((h_cont.ram_available_mib - 1536.0).abs() < 0.2);
        assert!((h_cont.ram_used_mib - 2560.0).abs() < 0.2);

        let over_cg = tmp.path().join("over_cg");
        fs::create_dir_all(&over_cg).unwrap();
        fs::write(over_cg.join("memory.max"), format!("{}\n", 2u64 << 30)).unwrap();
        fs::write(over_cg.join("memory.current"), format!("{}\n", 3u64 << 30)).unwrap();
        let proc_root = tmp.path().join("proc_root");
        fs::write(&proc_root, "0::/\n").unwrap();
        let h_over = read_system_health_with_cgroup(
            &meminfo,
            &tmp.path().join("no_psi"),
            &proc_root,
            &over_cg,
        );
        assert!((h_over.ram_total_mib - 2048.0).abs() < 0.2);
        assert_eq!(h_over.ram_available_mib, 0.0);
    }

    // OS-enabled XCR0 checks for AVX-512 BF16 and AMX tile state.
    assert!(xcr0_supports_avx512_state(0xE6));
    assert!(xcr0_supports_avx512_state(0x6_00E7));
    assert!(!xcr0_supports_avx512_state(0x06));
    assert!(!xcr0_supports_avx512_state(0xC6));
    assert!(!xcr0_supports_avx512_state(0xA6));
    assert!(!xcr0_supports_avx512_state(0x66));
    assert!(xcr0_supports_amx_state(0x6_0000));
    assert!(!xcr0_supports_amx_state(0x2_0000));

    assert_eq!(
        GpuBackendKind::parse_device_mode("mtl"),
        Some(GpuBackendKind::Metal)
    );
    assert_eq!(
        GpuBackendKind::parse_device_mode(" MTL "),
        Some(GpuBackendKind::Metal)
    );
    assert_eq!(
        GpuBackendKind::parse_device_mode("hip"),
        Some(GpuBackendKind::Rocm)
    );
    assert_eq!(
        GpuBackendKind::parse_device_mode("vk"),
        Some(GpuBackendKind::Vulkan)
    );
    assert_eq!(GpuBackendKind::parse_device_mode("hippo"), None);
}

#[test]
fn partial_smt_4p_8l_and_flat_non_smt_topologies() {
    let tmp = TempDir::new().unwrap();

    // 4 physical / 8 logical uniform SMT CPU (no P/E frequency asymmetry).
    let smt_cpu = tmp.path().join("smt_cpu");
    let smt_node = tmp.path().join("smt_node");
    for core_id in 0u32..4 {
        let sib_a = core_id as usize;
        let sib_b = (core_id + 4) as usize;
        let sibs = format!("{sib_a},{sib_b}\n");
        for id in [sib_a, sib_b] {
            let d = smt_cpu.join(format!("cpu{id}"));
            fs::create_dir_all(d.join("topology")).unwrap();
            fs::create_dir_all(d.join("cpufreq")).unwrap();
            fs::write(d.join("topology/physical_package_id"), "0\n").unwrap();
            fs::write(d.join("topology/core_id"), format!("{core_id}\n")).unwrap();
            fs::write(d.join("topology/core_cpus_list"), &sibs).unwrap();
            fs::write(d.join("cpufreq/cpuinfo_max_freq"), "4500000\n").unwrap();
        }
    }
    fs::create_dir_all(smt_node.join("node0")).unwrap();
    fs::write(smt_node.join("node0/cpulist"), "0-7\n").unwrap();
    let smt_info = tmp.path().join("smt_cpuinfo");
    fs::write(&smt_info, "model name\t: Test 4P/8L SMT CPU\n").unwrap();

    let smt = discover_cpu_topology_from(&smt_cpu, &smt_node, &smt_info);
    assert_eq!(smt.physical_cores, 4);
    assert_eq!(smt.logical_cores, 8);
    assert!(smt.smt_enabled);
    assert!(!smt.is_hybrid_pe);
    assert_eq!(smt.p_core_logical_ids, vec![0, 1, 2, 3]);
    assert!(smt.e_core_logical_ids.is_empty());
    assert_eq!(smt.recommended_decode_threads, 4);
    assert_eq!(smt.recommended_batch_threads, 8);
    // Partial SMT request (phys < n < logical, e.g., n = 6): strictly above physical core IDs
    // and strictly below full logical count, so caller must NOT assume P-core-only pinning covers n.
    let requested_partial_smt = 6usize;
    assert!(
        smt.p_core_logical_ids.len() < requested_partial_smt
            && requested_partial_smt < smt.logical_cores
    );

    // Flat 4 physical / 4 logical non-SMT CPU.
    let flat_cpu = tmp.path().join("flat_cpu");
    let flat_node = tmp.path().join("flat_node");
    for id in 0..4usize {
        let d = flat_cpu.join(format!("cpu{id}"));
        fs::create_dir_all(d.join("topology")).unwrap();
        fs::create_dir_all(d.join("cpufreq")).unwrap();
        fs::write(d.join("topology/physical_package_id"), "0\n").unwrap();
        fs::write(d.join("topology/core_id"), format!("{id}\n")).unwrap();
        fs::write(d.join("topology/core_cpus_list"), format!("{id}\n")).unwrap();
        fs::write(d.join("cpufreq/cpuinfo_max_freq"), "3800000\n").unwrap();
    }
    fs::create_dir_all(flat_node.join("node0")).unwrap();
    fs::write(flat_node.join("node0/cpulist"), "0-3\n").unwrap();
    let flat_info = tmp.path().join("flat_cpuinfo");
    fs::write(&flat_info, "model name\t: Test 4P/4L Flat CPU\n").unwrap();

    let flat = discover_cpu_topology_from(&flat_cpu, &flat_node, &flat_info);
    assert_eq!(flat.physical_cores, 4);
    assert_eq!(flat.logical_cores, 4);
    assert!(!flat.smt_enabled);
    assert!(!flat.is_hybrid_pe);
    assert_eq!(flat.p_core_logical_ids, vec![0, 1, 2, 3]);
    assert!(flat.e_core_logical_ids.is_empty());
    assert_eq!(flat.recommended_decode_threads, 4);
    assert_eq!(flat.recommended_batch_threads, 4);
    assert_eq!(flat.p_core_cpu_mask, None);
}

#[test]
fn fingerprint_selects_primary_discrete_gpu_regardless_of_slice_order() {
    let cpu = CpuTopology {
        model_name: "Test CPU".into(),
        arch: "x86_64".into(),
        logical_cores: 8,
        physical_cores: 4,
        smt_enabled: true,
        is_hybrid_pe: false,
        p_core_logical_ids: vec![0, 1, 2, 3],
        e_core_logical_ids: Vec::new(),
        numa_nodes: 1,
        caches: CpuCacheHierarchy::default(),
        isa: CpuIsaCapabilities::default(),
        recommended_decode_threads: 4,
        recommended_batch_threads: 8,
        p_core_cpu_mask: None,
    };
    let sys = SystemHealth {
        ram_total_mib: 16_384.0,
        ..Default::default()
    };
    let igpu = GpuProfile {
        index: 0,
        bus_id: "0000:00:02.0".into(),
        uuid: None,
        vendor_id: "0x8086".into(),
        device_id: "0x46a6".into(),
        vendor_name: "Intel".into(),
        name: "Test iGPU".into(),
        backend: GpuBackendKind::Vulkan,
        usable: true,
        cuda_usable: false,
        supported_backends: vec![GpuBackendKind::Vulkan],
        is_unified_memory: true,
        runtime_status: "active".into(),
        total_vram_mib: 4096.0,
        free_vram_mib: 4096.0,
        used_vram_mib: 0.0,
        driver_version: None,
        temperature_c: None,
        power_draw_w: None,
        power_limit_w: None,
        pcie_max_speed_gts: 0.0,
        pcie_max_width: 0,
        pcie_current_speed_gts: 0.0,
        pcie_current_width: 0,
        pcie_max_bw_gbs: 0.0,
    };
    let dgpu = GpuProfile {
        index: 1,
        bus_id: "0000:01:00.0".into(),
        uuid: None,
        vendor_id: "0x10de".into(),
        device_id: "0x25a0".into(),
        vendor_name: "NVIDIA".into(),
        name: "Test dGPU".into(),
        backend: GpuBackendKind::Cuda,
        usable: true,
        cuda_usable: true,
        supported_backends: vec![GpuBackendKind::Cuda],
        is_unified_memory: false,
        runtime_status: "active".into(),
        total_vram_mib: 4096.0,
        free_vram_mib: 4096.0,
        used_vram_mib: 0.0,
        driver_version: None,
        temperature_c: None,
        power_draw_w: None,
        power_limit_w: None,
        pcie_max_speed_gts: 16.0,
        pcie_max_width: 8,
        pcie_current_speed_gts: 16.0,
        pcie_current_width: 8,
        pcie_max_bw_gbs: 15.0,
    };
    let mut bad_dgpu = dgpu.clone();
    bad_dgpu.usable = false;

    let fp_ordered = compute_hardware_fingerprint(&cpu, &[dgpu.clone(), igpu.clone()], &sys);
    let fp_optimus = compute_hardware_fingerprint(&cpu, &[igpu.clone(), dgpu.clone()], &sys);
    let fp_igpu_only = compute_hardware_fingerprint(&cpu, std::slice::from_ref(&igpu), &sys);
    let fp_unusable_dgpu = compute_hardware_fingerprint(&cpu, &[bad_dgpu, igpu], &sys);

    assert_eq!(fp_optimus, fp_ordered);
    assert_ne!(fp_optimus, fp_igpu_only);
    assert_eq!(fp_unusable_dgpu, fp_igpu_only);
}
