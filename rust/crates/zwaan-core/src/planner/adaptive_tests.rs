use super::*;
use crate::capabilities::{
    AttentionTopology, ExpertTopology, ModelCapabilities, RecurrentTopology,
};

fn make_hw(
    vram_mib: f64,
    ram_avail_mib: f64,
    ram_tot_mib: f64,
    uma: bool,
    pcie_pin: f64,
    ddr_gbs: f64,
    psi_some: Option<f64>,
) -> AdaptiveHwSnapshot {
    AdaptiveHwSnapshot {
        os: "linux".into(),
        logical_cores: 8,
        physical_cores: 4,
        l3_kib: 8192,
        isa_summary: "avx512vnni+avx2".into(),
        ram_total_bytes: mib_to_bytes_checked(ram_tot_mib).unwrap(),
        ram_available_bytes: mib_to_bytes_checked(ram_avail_mib).unwrap(),
        swap_used_bytes: 0,
        psi_some_avg10: psi_some,
        psi_full_avg10: None,
        ddr_peak_gbs: ddr_gbs,
        ddr_optimal_threads: 4,
        ddr_bw_measured: true,
        moe_ddr_efficiency: None,
        storage_seq_read_gbs: 0.50,
        storage_is_rotational: Some(false),
        storage_bw_measured: false,
        gpu: (vram_mib > 0.0).then(|| AdaptiveGpuCapability {
            index: 0,
            name: "Test GPU".into(),
            bus_id: "0000:01:00.0".into(),
            backend: GpuBackendKind::Cuda,
            is_unified_memory: uma,
            total_vram_bytes: mib_to_bytes_checked(vram_mib).unwrap(),
            free_vram_bytes: mib_to_bytes_checked(vram_mib).unwrap(),
            est_vram_bw_gbs: if uma { 100.0 } else { 192.0 },
            pcie_h2d_pinned_gbs: pcie_pin,
            pcie_h2d_pageable_gbs: pcie_pin * 0.55,
            pcie_bw_measured: true,
        }),
    }
}

fn make_layout(
    layers: usize,
    non_moe_mib: f64,
    moe_layers: usize,
    moe_total_mib: f64,
    experts: u64,
    used: u64,
    kv_elems_tok: u64,
) -> GgufLayout {
    let per_layer_moe = if moe_layers > 0 {
        moe_total_mib / moe_layers as f64
    } else {
        0.0
    };
    GgufLayout {
        architecture: "test".into(),
        is_lora: false,
        block_count: layers,
        has_mtp: false,
        has_output_weight: true,
        moe_q4_0: false,
        moe_weight_types: vec![12],
        moe_repack_bytes_ratio: 1.0,
        moe_total_mib,
        non_moe_mib,
        gpu_non_moe_mib: non_moe_mib,
        ple_mib: 0.0,
        mtp_non_moe_mib: 0.0,
        mtp_moe_mib: 0.0,
        shard_count: 1,
        moe_layers_mib: vec![per_layer_moe; moe_layers],
        p3_arena_mib: 0.0,
        kv_elems_per_token: kv_elems_tok,
        swa_kv_elems_fixed: 0,
        sliding_window: 0,
        loop_start: 0,
        loop_end: 0,
        loop_count: 1,
        layer_exec_weights: vec![],
        expert_count: experts,
        expert_used_count: used,
        general_name: None,
        general_basename: None,
        base_model_name: None,
        base_model_repo_url: None,
        tensor_shapes: None,
        capabilities: ModelCapabilities {
            attention: AttentionTopology {
                full_attn_layers: layers,
                kv_elems_per_token: kv_elems_tok,
                ..Default::default()
            },
            experts: ExpertTopology {
                routed_moe_layers: moe_layers,
                expert_count: experts,
                expert_used_default: used,
                moe_total_mib,
                ..Default::default()
            },
            recurrent: RecurrentTopology::default(),
            ..Default::default()
        },
    }
}

#[test]
fn fits_olmoe_class_model_fully_in_4gb_vram() {
    let hw = make_hw(3784.0, 25_000.0, 32_000.0, false, 3.13, 38.5, None);
    let lay = make_layout(16, 186.0, 16, 2224.0, 64, 8, 2048);
    let req = AdaptivePlanRequest {
        n_ctx: 2048,
        ..Default::default()
    };
    let rep = plan_adaptive_execution(&lay, &hw, &req).unwrap();
    let sel = rep.selected.expect("should fit in 4 GB VRAM");
    assert_eq!(sel.strategy, ExecutionStrategy::FullGpuResident);
    assert_eq!(sel.cost.meets_target_decode_tok_s, Some(true));
    assert!(!rep.rejected.is_empty());
}

#[test]
fn large_moe_on_pcie_gen3_x4_avoids_full_layer_streaming_for_decode() {
    let hw = make_hw(3784.0, 25_000.0, 32_000.0, false, 3.13, 38.5, None);
    let lay = make_layout(40, 1200.0, 40, 30_000.0, 256, 8, 4096);
    let req = AdaptivePlanRequest {
        n_ctx: 4096,
        target_decode_tok_s: Some(40.0),
        ..Default::default()
    };
    let rep = plan_adaptive_execution(&lay, &hw, &req).unwrap();
    let sel = rep
        .selected
        .expect("executable cpu-experts fallback should fit");
    assert_ne!(sel.strategy, ExecutionStrategy::NativeMoeStreamLayerMajor);
    assert_eq!(sel.strategy, ExecutionStrategy::NativeMoeCpuExperts);
    assert_eq!(
        sel.implementation_status,
        ImplementationStatus::ImplementedExecutable
    );
    // Unimplemented Z6 hot-expert cache must never be selected as an executable plan.
    let hot = rep
        .rejected
        .iter()
        .find(|c| c.strategy == ExecutionStrategy::NativeMoeHybridHotCache)
        .expect("hot cache should appear in rejected/estimated list");
    assert!(!hot.feasible);
    assert_eq!(
        hot.implementation_status,
        ImplementationStatus::EstimatedUnimplemented
    );
    assert!(hot
        .rejection_reasons
        .iter()
        .any(|r| r.contains("not_implemented")));
    // Should honestly acknowledge it cannot hit 25 ms/tok when working set > avail RAM on SATA SSD.
    assert_eq!(sel.cost.meets_target_decode_tok_s, Some(false));
    assert!(sel.cost.decode_storage_ms > 0.0);
    // VRAM BW and storage BW are not live-probed, so confidence must not overclaim full calibration.
    assert_eq!(rep.confidence, "partially_calibrated_analytical");
}

#[test]
fn rejects_experimental_kv_without_explicit_opt_in() {
    let hw = make_hw(3784.0, 25_000.0, 32_000.0, false, 3.13, 38.5, None);
    let lay = make_layout(24, 400.0, 0, 0.0, 0, 0, 2048);
    let req = AdaptivePlanRequest {
        kv_type: "q4_0".into(),
        kv_type_explicit: false,
        allow_experimental_kv: false,
        ..Default::default()
    };
    assert!(plan_adaptive_execution(&lay, &hw, &req).is_err());
}

#[test]
fn rejects_impossible_fit_without_silent_context_truncation() {
    let hw = make_hw(3784.0, 1024.0, 2048.0, false, 3.13, 25.0, None);
    let lay = make_layout(40, 2000.0, 40, 30_000.0, 256, 8, 4096);
    let req = AdaptivePlanRequest {
        n_ctx: 32_768,
        ..Default::default()
    };
    let rep = plan_adaptive_execution(&lay, &hw, &req).unwrap();
    assert!(rep.selected.is_none());
    assert_eq!(rep.model.n_ctx, 32_768);
    assert_eq!(rep.model.kv_type, "f16");
    assert!(rep.explain_summary.contains("NOT silently lowered"));
}

#[test]
fn uma_and_psi_pressure_rules_enforced() {
    let uma_hw = make_hw(12_000.0, 12_000.0, 16_000.0, true, 0.0, 100.0, None);
    let lay = make_layout(30, 1500.0, 30, 13_000.0, 128, 8, 2048);
    let rep = plan_adaptive_execution(&lay, &uma_hw, &AdaptivePlanRequest::default()).unwrap();
    let stream_c = rep
        .rejected
        .iter()
        .find(|c| c.strategy == ExecutionStrategy::NativeMoeStreamLayerMajor)
        .expect("UMA should reject PCIe streaming");
    assert!(stream_c.rejection_reasons.iter().any(|r| r.contains("UMA")));

    let pressure_hw = make_hw(3784.0, 25_000.0, 32_000.0, false, 3.13, 38.5, Some(12.0));
    let rep_p =
        plan_adaptive_execution(&lay, &pressure_hw, &AdaptivePlanRequest::default()).unwrap();
    let stream_p = rep_p
        .rejected
        .iter()
        .find(|c| c.strategy == ExecutionStrategy::NativeMoeStreamLayerMajor)
        .unwrap();
    assert_eq!(stream_p.pinned_host_bytes, 0);
}

#[test]
fn checked_arithmetic_rejects_overflowing_kv() {
    let lay = make_layout(1, 100.0, 0, 0.0, 0, 0, u64::MAX / 2);
    assert!(build_model_resource_profile(&lay, 1024, 1, "f16").is_err());
}

#[test]
fn recurrent_shadow_and_unknown_ram_fail_closed() {
    let mut lay = make_layout(4, 200.0, 0, 0.0, 0, 0, 512);
    lay.capabilities.recurrent.state_bytes_per_seq = 128 * 1024 * 1024;
    let model = build_model_resource_profile(&lay, 512, 2, "f16").unwrap();
    assert_eq!(model.recurrent_shadow_bytes, model.recurrent_state_bytes);
    assert_eq!(model.recurrent_shadow_bytes, 256 * 1024 * 1024);

    // Unknown RAM (0 bytes) must fail closed rather than assuming infinite memory.
    let zero_ram_hw = make_hw(3784.0, 0.0, 0.0, false, 3.13, 38.5, None);
    let rep = plan_adaptive_execution(&lay, &zero_ram_hw, &AdaptivePlanRequest::default()).unwrap();
    assert!(rep.selected.is_none());
    assert!(rep
        .rejected
        .iter()
        .all(|c| c.rejection_reasons.iter().any(|r| r.contains("unknown"))));

    // Full GPU budget must include E1 recurrent shadow backup (2x state).
    let tight_vram_hw = make_hw(1300.0, 16_000.0, 32_000.0, false, 3.13, 38.5, None);
    let rep_fg = plan_adaptive_execution(
        &lay,
        &tight_vram_hw,
        &AdaptivePlanRequest {
            n_ctx: 512,
            n_seq_max: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let fg = rep_fg
        .rejected
        .iter()
        .find(|c| c.strategy == ExecutionStrategy::FullGpuResident)
        .expect("shadow backup should push FullGpuResident over 1300 MiB VRAM");
    assert!(!fg.feasible);
}

#[test]
fn moe_cpu_experts_cost_applies_measured_ddr_efficiency() {
    // Gemma-4-26B-class profile: ~1504 MiB non-MoE on GPU, ~12251 MiB routed experts (8/128 active => ~766 MiB/tok).
    let hw = make_hw(3784.0, 27_900.0, 31_868.0, false, 3.13, 36.7, None);
    let lay = make_layout(30, 1504.0, 30, 12_251.3, 128, 8, 2816);
    let req = AdaptivePlanRequest {
        n_ctx: 4096,
        ..Default::default()
    };
    let rep = plan_adaptive_execution(&lay, &hw, &req).unwrap();
    let sel = rep.selected.expect("should select native_moe_cpu_experts");
    assert_eq!(sel.strategy, ExecutionStrategy::NativeMoeCpuExperts);
    // At 36.7 GB/s peak * 0.50 efficiency = 18.35 GB/s, 803 MB active/tok should be ~43.7 ms/tok (>40 ms),
    // matching measured 44.3–46.8 ms/tok rather than the old optimistic 27.2 ms/tok.
    assert!(
        sel.cost.decode_expert_ms > 40.0 && sel.cost.decode_expert_ms < 52.0,
        "unexpected decode_expert_ms={}",
        sel.cost.decode_expert_ms
    );
    assert!(rep
        .limitations
        .iter()
        .any(|l| l.contains("per-tensor source mmap reclamation")));
    assert!(rep
        .limitations
        .iter()
        .any(|l| l.contains("empirical default 0.50")));
}

#[test]
fn moe_ddr_efficiency_sensitivity_and_validation() {
    let lay = make_layout(30, 1504.0, 30, 12_251.3, 128, 8, 2816);
    let req = AdaptivePlanRequest {
        n_ctx: 4096,
        ..Default::default()
    };

    // Sweep DDR bandwidths (laptop dual-channel -> workstation -> server) without overfitting.
    let mut prev_ms = f64::INFINITY;
    for ddr in [18.0, 36.7, 100.0, 400.0] {
        let hw = make_hw(3784.0, 27_900.0, 31_868.0, false, 3.13, ddr, None);
        let rep = plan_adaptive_execution(&lay, &hw, &req).unwrap();
        let sel = rep.selected.unwrap();
        assert!(
            sel.cost.decode_expert_ms < prev_ms,
            "ddr={ddr} must improve decode_expert_ms"
        );
        prev_ms = sel.cost.decode_expert_ms;
    }

    // Sweep explicit moe_ddr_efficiency overrides and verify invalid values fail loudly.
    let mut ms_by_eff = Vec::new();
    for eff in [0.25, 0.50, 0.85] {
        let mut hw = make_hw(3784.0, 27_900.0, 31_868.0, false, 3.13, 36.7, None);
        hw.moe_ddr_efficiency = Some(eff);
        let rep = plan_adaptive_execution(&lay, &hw, &req).unwrap();
        assert!(
            !rep.limitations
                .iter()
                .any(|l| l.contains("empirical default")),
            "override should clear empirical default warning"
        );
        ms_by_eff.push(rep.selected.unwrap().cost.decode_expert_ms);
    }
    assert!(ms_by_eff[0] > ms_by_eff[1] && ms_by_eff[1] > ms_by_eff[2]);

    for bad in [0.0, -0.5, 1.05, f64::NAN, f64::INFINITY] {
        let mut hw = make_hw(3784.0, 27_900.0, 31_868.0, false, 3.13, 36.7, None);
        hw.moe_ddr_efficiency = Some(bad);
        assert!(
            plan_adaptive_execution(&lay, &hw, &req).is_err(),
            "bad moe_ddr_efficiency={bad} must fail closed"
        );
    }

    // Higher VRAM system should still pick FullGpuResident over NativeMoeCpuExperts.
    let big_vram = make_hw(24_000.0, 64_000.0, 64_000.0, false, 12.0, 80.0, None);
    let rep_big = plan_adaptive_execution(&lay, &big_vram, &req).unwrap();
    assert_eq!(
        rep_big.selected.unwrap().strategy,
        ExecutionStrategy::FullGpuResident
    );
}

#[test]
fn qwen4_storage_backed_ple_avoids_storage_bound_misclassification() {
    // Exact Qwen4-35B-A3B shard-measured footprint (scratch/z6-profiles/qwen4_ram_check.json):
    // 17,280 MiB experts (40L x 256), 10,986.57 MiB PLE, 3,096.75 MiB non-MoE (~2,581.4 MiB GPU + ~515.3 MiB tok_embd CPU).
    let mut lay = make_layout(40, 3_096.75, 40, 17_280.0, 256, 8, 256);
    lay.gpu_non_moe_mib = 2_581.4;
    lay.ple_mib = 10_986.57;
    lay.capabilities.attention.full_attn_layers = 10;
    lay.capabilities.recurrent.kind = crate::capabilities::RecurrentKind::DeltaNet;
    lay.capabilities.recurrent.recurrent_layers = 30;
    lay.capabilities.recurrent.state_bytes_per_seq = 64 * 1024 * 1024;
    let req = AdaptivePlanRequest {
        n_ctx: 4096,
        ..Default::default()
    };

    // 31 GiB laptop (~25.5 GiB available): full PLE would hit 30+ GiB, so storage-backed PLE activates.
    let laptop_hw = make_hw(3_792.0, 25_500.0, 31_744.0, false, 3.13, 36.7, None);
    let rep = plan_adaptive_execution(&lay, &laptop_hw, &req).unwrap();
    let sel = rep
        .selected
        .expect("Qwen4 should fit on 31 GiB laptop with storage-backed PLE");
    assert_eq!(sel.strategy, ExecutionStrategy::NativeMoeCpuExperts);
    assert!(sel.ple_storage_backed);
    assert!(sel.ple_row_cache_bytes >= DEFAULT_PLE_ROW_CACHE_MIN_BYTES);
    assert!(sel.ple_row_cache_bytes <= DEFAULT_PLE_ROW_CACHE_MAX_BYTES);
    assert_ne!(sel.cost.bottleneck, BottleneckKind::StorageIoBound);
    assert_eq!(sel.cost.bottleneck, BottleneckKind::DdrBandwidthBound);
    assert!(
        sel.cost.decode_storage_ms > 0.3 && sel.cost.decode_storage_ms < 1.0,
        "expected residual PLE miss I/O ~0.47 ms/tok, got {}",
        sel.cost.decode_storage_ms
    );
    assert!(rep
        .limitations
        .iter()
        .any(|l| l.contains("pread_mt8_sorted_dontneed")));
    let hot = rep
        .rejected
        .iter()
        .find(|c| c.strategy == ExecutionStrategy::NativeMoeHybridHotCache)
        .unwrap();
    assert!(hot
        .rejection_reasons
        .iter()
        .any(|r| r.contains("zwaan_moe_split_hybrid")));

    // RAM-rich workstation (64 GiB, 56 GiB free): keeps full PLE resident in RAM.
    let ws_hw = make_hw(24_000.0, 56_000.0, 65_536.0, false, 12.0, 80.0, None);
    let rep_ws = plan_adaptive_execution(&lay, &ws_hw, &req).unwrap();
    let cpu_c = rep_ws
        .rejected
        .iter()
        .chain(rep_ws.selected.iter())
        .find(|c| c.strategy == ExecutionStrategy::NativeMoeCpuExperts)
        .expect("cpu-experts candidate present");
    assert!(!cpu_c.ple_storage_backed);
    assert_eq!(cpu_c.ple_row_cache_bytes, 0);

    // Oversubscribed RAM (spare == 0): monotonic 0-byte uncached read-through (never jumps to 64 MiB).
    let tight_hw = make_hw(3_792.0, 17_000.0, 31_744.0, false, 3.13, 36.7, None);
    let rep_tight = plan_adaptive_execution(&lay, &tight_hw, &req).unwrap();
    let cpu_tight = rep_tight
        .rejected
        .iter()
        .chain(rep_tight.selected.iter())
        .find(|c| c.strategy == ExecutionStrategy::NativeMoeCpuExperts)
        .expect("cpu-experts candidate present");
    assert!(cpu_tight.ple_storage_backed);
    assert_eq!(cpu_tight.ple_row_cache_bytes, 0);
}
