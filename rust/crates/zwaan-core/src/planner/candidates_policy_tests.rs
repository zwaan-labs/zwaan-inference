//! Policy guard, hybrid GPU selection, ranking determinism, and fail-safe tests.

use super::*;

#[test]
fn wide_head_dim_gemma_and_invalid_kv_and_flash_attn_guards() {
    // Wide head-dim Gemma-like model (hd=512) must exclude auto q8_0 even in balanced_kv / fast_k.
    let wide = make_dense_layout(24, 2400.0, 200.0, 512, 2, 32_768, 12, 512);
    let gate = evaluate_q8_0_auto_gate(&wide.capabilities, "on", true);
    assert!(gate.unwrap_err().contains("exceeds 256"));

    let hw = make_hw(3896.0, 16_000.0, 16_000.0, false, 3.1, 32.0, None);
    let rep = plan_adaptive_execution(
        &wide,
        &hw,
        &AdaptivePlanRequest {
            n_ctx: 0,
            auto_context: true,
            auto_kv: true,
            kv_type: "auto".into(),
            quality_mode: "balanced_kv".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.selected.unwrap().kv_type, "f16");
    assert!(rep
        .explainability
        .as_ref()
        .unwrap()
        .quality_policy_constraints
        .iter()
        .any(|c| c.contains("exceeds 256")));

    // flash_attn off excludes auto q8_0 and rejects explicit q8_0.
    assert!(evaluate_q8_0_auto_gate(
        &make_dense_layout(8, 500.0, 50.0, 128, 4, 8192, 0, 0).capabilities,
        "off",
        true
    )
    .is_err());
    let bad_fa = plan_adaptive_execution(
        &make_dense_layout(8, 500.0, 50.0, 128, 4, 8192, 0, 0),
        &hw,
        &AdaptivePlanRequest {
            n_ctx: 4096,
            kv_type: "q8_0".into(),
            kv_type_explicit: true,
            flash_attn: "off".into(),
            ..Default::default()
        },
    );
    assert!(bad_fa.is_err());

    // Unsupported/invalid KV codec rejected strictly.
    assert!(validate_explicit_kv_codec("bogus", true, true, false).is_err());
    assert!(validate_explicit_kv_codec("q2_k", true, true, false).is_err());
    assert!(validate_explicit_kv_codec("q4_0", true, false, false).is_err());
    assert!(validate_explicit_kv_codec("q4_0", true, true, false).is_err());
    assert_eq!(
        validate_explicit_kv_codec("q4_0", true, true, true).unwrap(),
        "q4_0"
    );
}

#[test]
fn hybrid_igpu_dgpu_selection_and_d3cold_refusal() {
    // Unsorted HardwareProfile with usable Intel iGPU FIRST and usable CUDA dGPU SECOND.
    let profile = HardwareProfile {
        os: "linux".into(),
        cpu: CpuTopology {
            model_name: "Test".into(),
            arch: "x86_64".into(),
            logical_cores: 8,
            physical_cores: 4,
            smt_enabled: true,
            is_hybrid_pe: false,
            p_core_logical_ids: vec![],
            e_core_logical_ids: vec![],
            numa_nodes: 1,
            caches: CpuCacheHierarchy::default(),
            isa: CpuIsaCapabilities::default(),
            recommended_decode_threads: 4,
            recommended_batch_threads: 4,
            p_core_cpu_mask: None,
        },
        gpus: vec![
            make_gpu_profile(
                0,
                "0000:00:02.0",
                GpuBackendKind::Vulkan,
                true,
                8192.0,
                true,
            ),
            make_gpu_profile(1, "0000:01:00.0", GpuBackendKind::Cuda, false, 4096.0, true),
        ],
        primary_backend: GpuBackendKind::Vulkan,
        cuda_gpu_count: 1,
        usable_gpu_count: 2,
        system: SystemHealth::default(),
        fingerprint: "test".into(),
    };
    assert_eq!(profile.primary_gpu().unwrap().bus_id, "0000:01:00.0");
    assert_eq!(profile.primary_gpu().unwrap().backend, GpuBackendKind::Cuda);

    // Same unsorted layout on GpuTelemetry + plan_native_placement must select CUDA dGPU (not Vulkan iGPU).
    let tmp = TempDir::new().unwrap();
    let gguf = write_alias4d_fixture_gguf(tmp.path());
    let tel = GpuTelemetry {
        available: true,
        all_suspended: false,
        source: "hybrid".into(),
        gpus: vec![
            GpuDeviceMetrics {
                index: 0,
                bus_id: "0000:00:02.0".into(),
                uuid: None,
                name: "iGPU".into(),
                backend: GpuBackendKind::Vulkan,
                supported_backends: vec![GpuBackendKind::Vulkan],
                is_unified_memory: true,
                runtime_status: "active".into(),
                used_mib: 0.0,
                free_mib: 8192.0,
                total_mib: 16_384.0,
                utilization_pct: 0.0,
                temperature_c: None,
                pcie_max_bw_gbs: 0.0,
            },
            GpuDeviceMetrics {
                index: 1,
                bus_id: "0000:01:00.0".into(),
                uuid: Some("GPU-DGPU-1".into()),
                name: "dGPU".into(),
                backend: GpuBackendKind::Cuda,
                supported_backends: vec![GpuBackendKind::Cuda],
                is_unified_memory: false,
                runtime_status: "active".into(),
                used_mib: 0.0,
                free_mib: 3896.0,
                total_mib: 4096.0,
                utilization_pct: 0.0,
                temperature_c: None,
                pcie_max_bw_gbs: 3.1,
            },
        ],
        used_mib: 0.0,
        free_mib: 8192.0,
        total_mib: 16_384.0,
        utilization_pct: 0.0,
        gpu_name: "iGPU".into(),
    };
    let np = plan_native_placement(
        &ZwaanConfig {
            llama_server_model: Some(gguf.to_string_lossy().into_owned()),
            num_ctx: 4096,
            kv_cache_type: "f16".into(),
            kv_cache_type_explicit: true,
            ..Default::default()
        },
        &tel,
        Some(16_000.0),
        &gguf,
    )
    .unwrap();
    assert_eq!(np.selected_gpu_bus_id.as_deref(), Some("0000:01:00.0"));
    assert!(np.summary.contains("CUDA"));

    // Explicit gpu_device targeting a suspended D3cold GPU must refuse even with device_mode=auto.
    let mut susp_tel = tel.clone();
    susp_tel.gpus[1].runtime_status = "suspended".into();
    susp_tel.gpus[1].free_mib = 0.0;
    let err = plan_native_placement(
        &ZwaanConfig {
            llama_server_model: Some(gguf.to_string_lossy().into_owned()),
            device_mode: "auto".into(),
            gpu_device: Some("GPU-DGPU-1".into()),
            num_ctx: 4096,
            ..Default::default()
        },
        &susp_tel,
        Some(16_000.0),
        &gguf,
    )
    .unwrap_err();
    assert!(err.to_string().contains("D3cold"));
}

#[test]
fn utility_band_never_drops_below_2k_just_for_speed_and_determinism() {
    // 4K PartialGpu beats 1K/512 FullGpu when >= 2K cannot fit in FullGpu.
    let partial_4k = CandidateRankMeta {
        ctx: 4096,
        kv_type: "f16".into(),
        strategy: ExecutionStrategy::PartialGpuOffload,
        kv_offload: true,
        p3_enabled: false,
        decode_ms_per_tok: 40.0,
        prefill_ms_per_tok: 2.0,
        headroom_bytes: 200 << 20,
    };
    let full_512 = CandidateRankMeta {
        ctx: 512,
        kv_type: "f16".into(),
        strategy: ExecutionStrategy::FullGpuResident,
        kv_offload: true,
        p3_enabled: false,
        decode_ms_per_tok: 12.0,
        prefill_ms_per_tok: 0.5,
        headroom_bytes: 500 << 20,
    };
    assert_eq!(
        cmp_candidates_multi_objective(&partial_4k, &full_512, 32_768),
        std::cmp::Ordering::Less
    );
    // 2K FullGpu DOES beat 4K PartialGpu.
    let full_2k = CandidateRankMeta {
        ctx: 2048,
        ..full_512.clone()
    };
    assert_eq!(
        cmp_candidates_multi_objective(&full_2k, &partial_4k, 32_768),
        std::cmp::Ordering::Less
    );

    // Tiny model (ctx_train=128) keeps 128 F16 FullGpu.
    let tiny = make_dense_layout(4, 100.0, 10.0, 64, 2, 128, 0, 0);
    let hw = make_hw(2048.0, 4096.0, 4096.0, false, 3.1, 32.0, None);
    let r1 = plan_adaptive_execution(
        &tiny,
        &hw,
        &AdaptivePlanRequest {
            n_ctx: 0,
            auto_context: true,
            auto_kv: true,
            kv_type: "auto".into(),
            quality_mode: "balanced_kv".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let r2 = plan_adaptive_execution(
        &tiny,
        &hw,
        &AdaptivePlanRequest {
            n_ctx: 0,
            auto_context: true,
            auto_kv: true,
            kv_type: "auto".into(),
            quality_mode: "balanced_kv".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        r1, r2,
        "planner selection and explainability must be deterministic"
    );
    assert_eq!(r1.model.n_ctx, 128);
    assert_eq!(r1.selected.unwrap().kv_type, "f16");
}

#[test]
fn low_ram_psi_moe_host_kv_spill_and_zero_safe_candidates_fail_safe() {
    // MoE non-P3 host-KV spill avoided via auto_context + PSI disables pinned DMA staging.
    // gpu_non_moe=1400 MiB pushes 32K F16 (1536 MiB KV) over 3896 MiB VRAM so auto_context sizes down to 16K F16 GPU KV.
    let mut moe = make_dense_layout(24, 1550.0, 150.0, 128, 4, 32_768, 0, 0);
    moe.moe_total_mib = 6000.0;
    moe.moe_layers_mib = vec![250.0; 24];
    moe.expert_count = 64;
    moe.expert_used_count = 8;
    moe.capabilities.experts = ExpertTopology {
        routed_moe_layers: 24,
        expert_count: 64,
        expert_used_default: 8,
        moe_total_mib: 6000.0,
        ..Default::default()
    };
    let psi_hw = make_hw(3896.0, 16_000.0, 32_000.0, false, 3.1, 36.0, Some(15.0));
    let rep_moe = plan_adaptive_execution(
        &moe,
        &psi_hw,
        &AdaptivePlanRequest {
            n_ctx: 0,
            auto_context: true,
            auto_kv: true,
            kv_type: "auto".into(),
            quality_mode: "exact".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let stream_rej = rep_moe
        .rejected
        .iter()
        .find(|c| c.strategy == ExecutionStrategy::NativeMoeStreamLayerMajor)
        .unwrap();
    assert_eq!(stream_rej.pinned_host_bytes, 0);
    assert_eq!(
        rep_moe.selected.as_ref().unwrap().strategy,
        ExecutionStrategy::NativeMoeCpuExperts
    );
    assert_eq!(rep_moe.selected.as_ref().unwrap().kv_placement, "gpu");
    assert_eq!(rep_moe.model.n_ctx, 16_384);

    // Explicit non-uniform layer + fixed lm_head geometry + PartialGpu transfer/sync cliff + overrides.
    let mut non_uniform = make_dense_layout(4, 1600.0, 300.0, 128, 4, 32_768, 0, 0);
    non_uniform.capabilities.layers[0].dense_ffn_bytes = 100 << 20;
    non_uniform.capabilities.layers[1].dense_ffn_bytes = 200 << 20;
    non_uniform.capabilities.layers[2].dense_ffn_bytes = 300 << 20;
    non_uniform.capabilities.layers[3].dense_ffn_bytes = 400 << 20;
    for l in &mut non_uniform.capabilities.layers {
        l.attn_bytes = 0;
    }
    let geom = DenseMemoryGeometry::from_layout(&non_uniform);
    assert!((geom.lm_head_gpu_mib - 300.0).abs() < 0.01);
    assert!((geom.embd_host_mib - 300.0).abs() < 0.01);
    assert_eq!(geom.pack_tail_layers(750.0).0, 2); // tail layers 3 (400) + 2 (300) = 700 MiB
    let hw_part = make_hw(2200.0, 16_000.0, 16_000.0, false, 3.1, 32.0, None);
    let rep_ovr = plan_adaptive_execution(
        &non_uniform,
        &hw_part,
        &AdaptivePlanRequest {
            n_ctx: 4096,
            kv_type: "f16".into(),
            kv_type_explicit: true,
            explicit_n_gpu_layers: Some(2),
            kv_offload: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    let sel_ovr = rep_ovr.selected.unwrap();
    assert_eq!(sel_ovr.strategy, ExecutionStrategy::PartialGpuOffload);
    assert_eq!(sel_ovr.n_gpu_layers, 2);
    assert_eq!(sel_ovr.kv_placement, "cpu");
    assert!(sel_ovr.cost.decode_transfer_ms > 0.0);
    assert!(sel_ovr.cost.decode_sync_ms > 0.165);

    // Zero safe candidates fail-safe: adaptive returns selected=None with explainability; native returns Err(MemoryBudget).
    let tiny_ram = make_hw(3896.0, 256.0, 512.0, false, 3.1, 24.0, None);
    let rep_none = plan_adaptive_execution(
        &moe,
        &tiny_ram,
        &AdaptivePlanRequest {
            n_ctx: 4096,
            kv_type: "f16".into(),
            kv_type_explicit: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(rep_none.selected.is_none());
    let exp_none = rep_none.explainability.as_ref().unwrap();
    assert_eq!(exp_none.selected_placement, "none");
    assert!(!exp_none.full_gpu_feasible);

    let tmp = TempDir::new().unwrap();
    let gguf = write_alias4d_fixture_gguf(tmp.path());
    let err = plan_native_placement(
        &ZwaanConfig {
            llama_server_model: Some(gguf.to_string_lossy().into_owned()),
            device_mode: "cpu".into(),
            num_ctx: 4096,
            kv_cache_type: "f16".into(),
            kv_cache_type_explicit: true,
            ..Default::default()
        },
        &GpuTelemetry::cpu_only(),
        Some(256.0),
        &gguf,
    );
    assert!(matches!(
        err,
        Err(crate::error::ZwaanError::MemoryBudget(_))
    ));
}
