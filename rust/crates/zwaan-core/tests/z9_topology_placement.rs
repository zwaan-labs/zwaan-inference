//! Deterministic tests for Z9 multi-GPU topology, cost model, placement planner, and simulator.

use zwaan_core::distributed::{
    canonical_synthetic_scenarios, plan_multi_device_placement, run_synthetic_matrix,
    BandwidthMetric, BandwidthSource, DeviceAllocatorSim, DeviceClass, DeviceId,
    DeviceMemoryDomain, DeviceNode, ExplicitPlacementOverrides, HardwareTopology, HostMemoryDomain,
    KvPlacementPolicy, ModelWorkloadSpec, PcieLinkInfo, PeerLink, PeerLinkKind, PlacementError,
    PlacementStrategy, TopologyError, BYTES_PER_GIB, BYTES_PER_MIB, COST_MODEL_BASIS,
    SYNTHETIC_MATRIX_SCHEMA_VERSION, SYNTHETIC_WORKLOAD_KIND,
};
use zwaan_core::hw_discovery::{
    CpuCacheHierarchy, CpuIsaCapabilities, CpuTopology, GpuBackendKind, GpuProfile,
    HardwareProfile, SystemHealth,
};

fn host(total_gib: u64, free_gib: u64, reserve_gib: u64, bw_gbs: f64) -> HostMemoryDomain {
    HostMemoryDomain {
        total_bytes: total_gib * BYTES_PER_GIB,
        free_bytes: free_gib * BYTES_PER_GIB,
        reserve_bytes: reserve_gib * BYTES_PER_GIB,
        numa_nodes: 1,
        measured_bw: BandwidthMetric::measured(bw_gbs),
    }
}

fn cpu(id: u32, h: &HostMemoryDomain) -> DeviceNode {
    DeviceNode {
        id: DeviceId(id),
        name: "Test CPU".into(),
        class: DeviceClass::Cpu,
        backend: GpuBackendKind::CpuOnly,
        pci_bus_id: None,
        numa_node: Some(0),
        compute_tflops_fp16: Some(1.0),
        mem_bw: h.measured_bw,
        pcie: None,
        memory: DeviceMemoryDomain {
            total_bytes: h.total_bytes,
            free_bytes: h.free_bytes,
            local_reserve_bytes: h.reserve_bytes,
            safety_floor_bytes: h.reserve_bytes,
            is_unified_with_host: true,
        },
        supports_async: false,
        supports_events: false,
        supports_pinned_host: false,
        available: true,
    }
}

fn dgpu(
    id: u32,
    name: &str,
    total_gib: u64,
    free_gib: u64,
    reserve_mib: u64,
    bw_gbs: f64,
) -> DeviceNode {
    DeviceNode {
        id: DeviceId(id),
        name: name.into(),
        class: DeviceClass::DiscreteGpu,
        backend: GpuBackendKind::Cuda,
        pci_bus_id: Some(format!("0000:0{}:00.0", id + 1)),
        numa_node: Some(0),
        compute_tflops_fp16: Some(40.0),
        mem_bw: BandwidthMetric::measured(bw_gbs),
        pcie: Some(PcieLinkInfo {
            gen: 4,
            width: 16,
            max_bw: BandwidthMetric::theoretical_derated(25.6),
            current_bw: BandwidthMetric::theoretical_derated(25.6),
        }),
        memory: DeviceMemoryDomain {
            total_bytes: total_gib * BYTES_PER_GIB,
            free_bytes: free_gib * BYTES_PER_GIB,
            local_reserve_bytes: reserve_mib * BYTES_PER_MIB,
            safety_floor_bytes: reserve_mib * BYTES_PER_MIB,
            is_unified_with_host: false,
        },
        supports_async: true,
        supports_events: true,
        supports_pinned_host: true,
        available: true,
    }
}

fn workload(
    n_layers: usize,
    weight_mib: u64,
    prompt: u32,
    gen: u32,
    batch: u32,
) -> ModelWorkloadSpec {
    ModelWorkloadSpec {
        n_layers,
        n_head_kv: 8,
        head_dim_k: 64,
        head_dim_v: 64,
        hidden_size: 4096,
        total_weight_bytes: weight_mib * BYTES_PER_MIB,
        per_layer_weight_bytes: Vec::new(),
        is_moe: false,
        n_experts: 0,
        active_experts: 0,
        expert_bytes_per_layer: 0,
        kv_bytes_per_token_per_layer: 0,
        prompt_tokens: prompt,
        gen_tokens: gen,
        batch_size: batch,
        concurrency: 1,
    }
}

fn sample_hw_profile(
    gpus: Vec<GpuProfile>,
    ram_total_mib: f64,
    ram_avail_mib: f64,
) -> HardwareProfile {
    HardwareProfile {
        os: "linux".into(),
        cpu: CpuTopology {
            model_name: "Test x86_64".into(),
            arch: "x86_64".into(),
            logical_cores: 16,
            physical_cores: 8,
            smt_enabled: true,
            is_hybrid_pe: false,
            p_core_logical_ids: (0..8).collect(),
            e_core_logical_ids: Vec::new(),
            numa_nodes: 2,
            caches: CpuCacheHierarchy::default(),
            isa: CpuIsaCapabilities::default(),
            recommended_decode_threads: 8,
            recommended_batch_threads: 16,
            p_core_cpu_mask: None,
        },
        gpus,
        primary_backend: GpuBackendKind::Cuda,
        cuda_gpu_count: 0,
        usable_gpu_count: 0,
        system: SystemHealth {
            ram_total_mib,
            ram_available_mib: ram_avail_mib,
            recommended_vram_reserve_mib: 512.0,
            recommended_ram_reserve_mib: 4096.0,
            ..Default::default()
        },
        fingerprint: "hw-test".into(),
    }
}

#[test]
fn bandwidth_metric_separates_measured_and_derated_theoretical() {
    let raw = BandwidthMetric::theoretical_raw(100.0);
    let (v, src) = raw.effective_gbs();
    assert_eq!(src, BandwidthSource::TheoreticalDerated);
    assert!((v.unwrap() - 82.0).abs() < 1e-6);

    let pre = BandwidthMetric::theoretical_derated(25.6);
    assert_eq!(
        pre.effective_gbs(),
        (Some(25.6), BandwidthSource::TheoreticalDerated)
    );

    let both = BandwidthMetric {
        theoretical_gbs: Some(100.0),
        measured_gbs: Some(64.5),
        theoretical_already_derated: false,
    };
    assert_eq!(
        both.effective_gbs(),
        (Some(64.5), BandwidthSource::Measured)
    );
    assert_eq!(
        BandwidthMetric::unknown().effective_gbs(),
        (None, BandwidthSource::Unknown)
    );
}

#[test]
fn never_infers_nvlink_or_p2p_from_device_names() {
    let gpu0 = GpuProfile {
        index: 0,
        bus_id: "0000:01:00.0".into(),
        uuid: None,
        vendor_id: "0x10de".into(),
        device_id: "0x2330".into(),
        vendor_name: "NVIDIA".into(),
        name: "NVIDIA H100 NVLink".into(),
        backend: GpuBackendKind::Cuda,
        usable: true,
        cuda_usable: true,
        supported_backends: vec![GpuBackendKind::Cuda],
        is_unified_memory: false,
        runtime_status: "active".into(),
        total_vram_mib: 81920.0,
        free_vram_mib: 80000.0,
        used_vram_mib: 1920.0,
        driver_version: Some("550.0".into()),
        temperature_c: None,
        power_draw_w: None,
        power_limit_w: None,
        pcie_max_speed_gts: 32.0,
        pcie_max_width: 16,
        pcie_current_speed_gts: 32.0,
        pcie_current_width: 16,
        pcie_max_bw_gbs: 51.2,
    };
    let mut gpu1 = gpu0.clone();
    gpu1.index = 1;
    gpu1.bus_id = "0000:02:00.0".into();

    let topo = HardwareTopology::from_hardware_profile(&sample_hw_profile(
        vec![gpu0, gpu1],
        131072.0,
        114688.0,
    ));
    topo.validate().expect("mapped topology must validate");
    assert!(topo
        .peer_links
        .iter()
        .all(|l| !l.nvlink_verified && !l.p2p_verified));
    let gpu_link = topo.peer_link(DeviceId(0), DeviceId(1)).unwrap();
    assert_eq!(gpu_link.kind, PeerLinkKind::HostStagedFallback);
    assert!(!gpu_link.has_verified_nvlink());

    // Pre-derated PCIe BW from GpuProfile must not be double-derated.
    let dev0 = topo.device(DeviceId(0)).unwrap();
    assert_eq!(
        dev0.pcie.unwrap().max_bw.effective_gbs(),
        (Some(51.2), BandwidthSource::TheoreticalDerated)
    );

    // Constructor must also reject unverified NVLink or direct P2P claims.
    assert!(PeerLink::new(
        DeviceId(0),
        DeviceId(1),
        PeerLinkKind::NvLink,
        true,
        false,
        BandwidthMetric::measured(450.0),
        Some(2.0),
        0
    )
    .is_err());
    assert!(PeerLink::new(
        DeviceId(0),
        DeviceId(1),
        PeerLinkKind::PcieDirectP2p,
        false,
        false,
        BandwidthMetric::measured(20.0),
        Some(8.0),
        0
    )
    .is_err());
}

#[test]
fn uma_double_count_and_invalid_topology_guards() {
    let h = host(32, 24, 4, 50.0);
    let uma_bad = DeviceNode {
        id: DeviceId(0),
        name: "Fake Inflated UMA".into(),
        class: DeviceClass::UmaSoc,
        backend: GpuBackendKind::Metal,
        pci_bus_id: None,
        numa_node: Some(0),
        compute_tflops_fp16: Some(12.0),
        mem_bw: BandwidthMetric::measured(100.0),
        pcie: None,
        memory: DeviceMemoryDomain {
            total_bytes: 48 * BYTES_PER_GIB, // exceeds host 32 GiB
            free_bytes: 20 * BYTES_PER_GIB,
            local_reserve_bytes: 4 * BYTES_PER_GIB,
            safety_floor_bytes: 4 * BYTES_PER_GIB,
            is_unified_with_host: true,
        },
        supports_async: true,
        supports_events: true,
        supports_pinned_host: false,
        available: true,
    };
    let bad_topo = HardwareTopology {
        host: h,
        devices: vec![uma_bad, cpu(1, &h)],
        peer_links: Vec::new(),
    };
    assert!(matches!(
        bad_topo.validate(),
        Err(TopologyError::UmaDoubleCount { .. })
    ));

    // from_hardware_profile clamps UMA memory strictly within host RAM.
    let igpu = GpuProfile {
        index: 0,
        bus_id: "0000:00:02.0".into(),
        uuid: None,
        vendor_id: "0x8086".into(),
        device_id: "0x9a49".into(),
        vendor_name: "Intel".into(),
        name: "UMA Graphics".into(),
        backend: GpuBackendKind::Vulkan,
        usable: true,
        cuda_usable: false,
        supported_backends: vec![GpuBackendKind::Vulkan],
        is_unified_memory: true,
        runtime_status: "active".into(),
        total_vram_mib: 65536.0,
        free_vram_mib: 60000.0,
        used_vram_mib: 5536.0,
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
    let mapped =
        HardwareTopology::from_hardware_profile(&sample_hw_profile(vec![igpu], 32768.0, 20480.0));
    mapped.validate().expect("clamped UMA must pass validation");
    assert_eq!(mapped.total_usable_discrete_vram_sum_informational(), 0);
    assert!(mapped.device(DeviceId(0)).unwrap().memory.total_bytes <= mapped.host.total_bytes);
}

#[test]
fn single_gpu_fast_path_beats_unverified_multi_gpu() {
    let h = host(64, 48, 6, 50.0);
    let topo = HardwareTopology {
        host: h,
        devices: vec![
            dgpu(0, "dGPU 16GB A", 16, 16, 512, 500.0),
            dgpu(1, "dGPU 16GB B", 16, 16, 512, 500.0),
            cpu(2, &h),
        ],
        peer_links: vec![
            PeerLink::new(
                DeviceId(0),
                DeviceId(1),
                PeerLinkKind::HostStagedFallback,
                false,
                false,
                BandwidthMetric::measured(6.0),
                Some(25.0),
                0,
            )
            .unwrap(),
            PeerLink::new(
                DeviceId(1),
                DeviceId(0),
                PeerLinkKind::HostStagedFallback,
                false,
                false,
                BandwidthMetric::measured(6.0),
                Some(25.0),
                0,
            )
            .unwrap(),
        ],
    };
    let wl = workload(32, 6144, 256, 64, 1);
    let plan =
        plan_multi_device_placement(&topo, &wl, &ExplicitPlacementOverrides::default()).unwrap();
    assert_eq!(plan.strategy, PlacementStrategy::SingleGpu);
    assert!(plan.single_gpu_fast_path);
    assert_eq!(plan.selected_reason, "single_gpu_faster_than_multi_gpu");
    assert_eq!(plan.cost.basis, COST_MODEL_BASIS);
    assert!(plan
        .rejected_candidates
        .iter()
        .any(|r| r.strategy != PlacementStrategy::SingleGpu));
}

#[test]
fn explicit_overrides_honored_and_fail_closed() {
    let h = host(64, 48, 6, 50.0);
    let topo = HardwareTopology {
        host: h,
        devices: vec![
            dgpu(0, "dGPU 8GB A", 8, 8, 512, 320.0),
            dgpu(1, "dGPU 8GB B", 8, 8, 512, 320.0),
            cpu(2, &h),
        ],
        peer_links: vec![
            PeerLink::new(
                DeviceId(0),
                DeviceId(1),
                PeerLinkKind::PcieDirectP2p,
                true,
                false,
                BandwidthMetric::measured(12.0),
                Some(10.0),
                0,
            )
            .unwrap(),
            PeerLink::new(
                DeviceId(1),
                DeviceId(0),
                PeerLinkKind::PcieDirectP2p,
                true,
                false,
                BandwidthMetric::measured(12.0),
                Some(10.0),
                0,
            )
            .unwrap(),
        ],
    };
    // Honored explicit override: force TensorParallel on [1, 0].
    let wl = workload(32, 8192, 256, 32, 1);
    let ov_ok = ExplicitPlacementOverrides {
        strategy: Some(PlacementStrategy::TensorParallel),
        forced_devices: Some(vec![DeviceId(1), DeviceId(0)]),
        ..Default::default()
    };
    let plan = plan_multi_device_placement(&topo, &wl, &ov_ok).unwrap();
    assert_eq!(plan.strategy, PlacementStrategy::TensorParallel);
    assert!(plan.explicit_override_honored);
    assert_eq!(
        plan.assignments
            .iter()
            .map(|a| a.device_id)
            .collect::<Vec<_>>(),
        vec![DeviceId(1), DeviceId(0)]
    );

    // Fail closed when forcing single GPU for a model larger than 1x 8 GiB.
    let wl_big = workload(40, 12288, 256, 32, 1);
    let ov_fail = ExplicitPlacementOverrides {
        force_single_gpu: true,
        ..Default::default()
    };
    assert!(matches!(
        plan_multi_device_placement(&topo, &wl_big, &ov_fail),
        Err(PlacementError::ExplicitConstraintUnsatisfied(_))
    ));

    // Fail closed on conflicting explicit overrides.
    let ov_bad = ExplicitPlacementOverrides {
        strategy: Some(PlacementStrategy::TensorParallel),
        force_single_gpu: true,
        ..Default::default()
    };
    assert!(matches!(
        plan_multi_device_placement(&topo, &wl, &ov_bad),
        Err(PlacementError::InvalidOverride(_))
    ));

    // Fail closed when kv_device_override targets a device outside single-GPU assignment.
    let ov_kv_mismatch = ExplicitPlacementOverrides {
        force_single_gpu: true,
        forced_devices: Some(vec![DeviceId(0)]),
        kv_device_override: Some(KvPlacementPolicy::SingleDevice(DeviceId(1))),
        ..Default::default()
    };
    assert!(matches!(
        plan_multi_device_placement(&topo, &workload(24, 3072, 256, 32, 1), &ov_kv_mismatch),
        Err(PlacementError::ExplicitConstraintUnsatisfied(_))
    ));
}

#[test]
fn canonical_15_scenario_synthetic_matrix_and_rollback_leak_zero() {
    let scenarios = canonical_synthetic_scenarios();
    assert_eq!(scenarios.len(), 15);
    for sc in &scenarios {
        sc.topology
            .validate()
            .unwrap_or_else(|e| panic!("scenario {} invalid topo: {e}", sc.name));
    }

    let report = run_synthetic_matrix();
    assert_eq!(report.schema_version, SYNTHETIC_MATRIX_SCHEMA_VERSION);
    assert_eq!(report.workload_kind, SYNTHETIC_WORKLOAD_KIND);
    assert_eq!(report.throughput_basis, COST_MODEL_BASIS);
    assert!(!report.physical_multi_gpu_verified);
    assert_eq!(report.scenario_count, 15);
    for s in &report.scenarios {
        assert!(s.all_checks_passed, "scenario {} failed: {:?}", s.name, s);
    }
    assert!(report.all_invariants_passed);

    let by_name = |n: &str| report.scenarios.iter().find(|s| s.name == n).unwrap();
    assert_eq!(
        by_name("cpu_only").selected_strategy,
        Some(PlacementStrategy::CpuOnly)
    );
    assert_eq!(
        by_name("single_4gb").selected_strategy,
        Some(PlacementStrategy::SingleGpu)
    );
    assert!(by_name("single_4gb").single_gpu_fast_path);
    assert_eq!(
        by_name("dual_4_4gb").selected_strategy,
        Some(PlacementStrategy::LayerSplitPipeline)
    );
    assert_eq!(
        by_name("asym_4_8gb").selected_strategy,
        Some(PlacementStrategy::AsymmetricLayerSplit)
    );
    assert_eq!(
        by_name("asym_8_12gb").selected_strategy,
        Some(PlacementStrategy::AsymmetricLayerSplit)
    );
    assert_eq!(
        by_name("asym_12_24gb").selected_strategy,
        Some(PlacementStrategy::AsymmetricLayerSplit)
    );
    assert_eq!(
        by_name("unequal_bandwidth").selected_strategy,
        Some(PlacementStrategy::AsymmetricLayerSplit)
    );
    assert_eq!(
        by_name("uma_128gb").selected_strategy,
        Some(PlacementStrategy::SingleGpu)
    );
    assert_eq!(
        by_name("igpu_plus_dgpu").selected_strategy,
        Some(PlacementStrategy::SingleGpu)
    );
    assert!(by_name("igpu_plus_dgpu").single_gpu_fast_path);
    assert_eq!(
        by_name("p2p_unavailable").selected_strategy,
        Some(PlacementStrategy::HybridCpuGpu)
    );
    assert_eq!(
        by_name("device_failure_and_rollback").rollback_leaked_bytes,
        Some(0)
    );

    // Confirm unequal_bandwidth gives more layers to faster GPU0 than slower GPU1.
    let ub = scenarios
        .iter()
        .find(|s| s.name == "unequal_bandwidth")
        .unwrap();
    let ub_plan = plan_multi_device_placement(&ub.topology, &ub.workload, &ub.overrides).unwrap();
    assert!(
        ub_plan.assignments[0].layer_indices.len() > ub_plan.assignments[1].layer_indices.len()
    );

    // Extra direct check on DeviceAllocatorSim rollback.
    let rb = scenarios
        .iter()
        .find(|s| s.name == "device_failure_and_rollback")
        .unwrap();
    let rb_plan = plan_multi_device_placement(&rb.topology, &rb.workload, &rb.overrides).unwrap();
    let mut sim = DeviceAllocatorSim::new(&rb.topology);
    let err = sim.allocate_plan(&rb_plan, Some(DeviceId(0))).unwrap_err();
    assert_eq!(err.leaked_bytes, 0);
    assert_eq!(sim.total_allocated_bytes(), 0);
}

#[test]
#[ignore = "writes synthetic_validation_matrix.json artifact into scratch/z9-results"]
fn write_synthetic_validation_matrix_json() {
    let report = run_synthetic_matrix();
    assert!(report.all_invariants_passed);
    let json = serde_json::to_string_pretty(&report).expect("serialize matrix JSON");
    let out_path = "/home/zwannfrederick/Masaüstü/Sektor/Coding/mamba fix/scratch/z9-results/synthetic_validation_matrix.json";
    if let Some(parent) = std::path::Path::new(out_path).parent() {
        std::fs::create_dir_all(parent).expect("create z9-results dir");
    }
    std::fs::write(out_path, format!("{json}\n")).expect("write synthetic matrix JSON");
}
