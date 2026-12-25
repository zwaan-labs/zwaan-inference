//! Synthetic regression matrix & Alias4D community hardware fixture tests for Issue #96.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use tempfile::TempDir;

use super::*;
use crate::capabilities::{
    AttentionTopology, DetectionConfidence, ExpertTopology, LayerWeightProfile, ModelCapabilities,
    ModelKind, StructuralTraits,
};
use crate::config::{ZwaanConfig, AUTO_NUM_CTX};
use crate::gguf::GgufLayout;
use crate::hw_discovery::{
    CpuCacheHierarchy, CpuIsaCapabilities, CpuTopology, GpuBackendKind, GpuProfile,
    HardwareProfile, SystemHealth,
};
use crate::planner::adaptive::{
    mib_to_bytes_checked, plan_adaptive_execution, AdaptiveGpuCapability, AdaptiveHwSnapshot,
    AdaptivePlanRequest, ExecutionStrategy,
};
use crate::planner::native_plan::plan_native_placement;
use crate::planner::PlacementMode;
use crate::telemetry::{GpuDeviceMetrics, GpuTelemetry};

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

enum TestKv<'a> {
    Str(&'a str),
    U32(u32),
}

fn write_sparse_gguf(
    path: &Path,
    kvs: &[(&str, TestKv<'_>)],
    tensors: &[(&str, &[u64], u32, u64)],
    min_file_bytes: u64,
) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_gguf_str(&mut buf, k);
        match v {
            TestKv::Str(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_gguf_str(&mut buf, s);
            }
            TestKv::U32(n) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&n.to_le_bytes());
            }
        }
    }
    for (name, dims, ttype, off) in tensors {
        push_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ttype.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .unwrap();
    f.write_all(&buf).unwrap();
    let target = (buf.len() as u64).saturating_add(min_file_bytes);
    f.set_len(target).unwrap();
}

/// Community hardware fixture modeled after @Alias4D's Windows report (Discussion #93):
/// qwen35-class hybrid recurrent dense model (32 layers: 8 full-attn + 24 DeltaNet),
/// ~2.46 GiB weights (250 MiB tied token_embd + 32 x 70.90625 MiB layers), ctx_train=262144.
/// NOTE: Hardware/geometry fixture for planner regression tests ONLY — NOT a native throughput guarantee.
fn write_alias4d_fixture_gguf(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("alias4d-qwen35-fixture.gguf");
    let kvs = [
        ("general.architecture", TestKv::Str("qwen35")),
        ("qwen35.block_count", TestKv::U32(32)),
        ("qwen35.embedding_length", TestKv::U32(2048)),
        ("qwen35.context_length", TestKv::U32(262_144)),
        ("qwen35.full_attention_interval", TestKv::U32(4)),
        ("qwen35.attention.head_count", TestKv::U32(8)),
        ("qwen35.attention.head_count_kv", TestKv::U32(4)),
        ("qwen35.attention.key_length", TestKv::U32(256)),
        ("qwen35.attention.value_length", TestKv::U32(256)),
        ("qwen35.ssm.conv_kernel", TestKv::U32(4)),
        ("qwen35.ssm.state_size", TestKv::U32(128)),
        ("qwen35.ssm.inner_size", TestKv::U32(4096)),
        ("qwen35.ssm.group_count", TestKv::U32(16)),
    ];
    let mut owned_names = Vec::new();
    let mut specs: Vec<(&str, &[u64], u32, u64)> = Vec::new();
    let mut offset = 0u64;
    let embd_bytes = 2048u64 * 32_000 * 4;
    owned_names.push((
        "token_embd.weight".to_string(),
        vec![2048u64, 32_000],
        offset,
    ));
    offset += embd_bytes;
    let layer_bytes = 2048u64 * 9076 * 4;
    for il in 0..32 {
        if (il + 1) % 4 == 0 {
            owned_names.push((format!("blk.{il}.attn_q.weight"), vec![2048, 9076], offset));
            offset += layer_bytes;
        } else {
            owned_names.push((format!("blk.{il}.ssm_beta.weight"), vec![2048, 1], offset));
            offset += 2048 * 4;
            owned_names.push((format!("blk.{il}.ssm_in.weight"), vec![2048, 9075], offset));
            offset += 2048 * 9075 * 4;
        }
    }
    for (name, dims, off) in &owned_names {
        specs.push((name.as_str(), dims.as_slice(), 0, *off));
    }
    write_sparse_gguf(&path, &kvs, &specs, offset + 1024);
    path
}

#[allow(clippy::too_many_arguments)]
fn make_dense_layout(
    layers: usize,
    total_mib: f64,
    embd_mib: f64,
    head_dim: u64,
    kv_heads: u64,
    ctx_train: u64,
    swa_layers: usize,
    head_dim_swa: u64,
) -> GgufLayout {
    let lm_head_mib = embd_mib;
    let layers_mib = (total_mib - embd_mib - lm_head_mib).max(0.0);
    let per_layer_bytes = ((layers_mib / layers.max(1) as f64) * 1_048_576.0).round() as u64;
    let full_layers = layers.saturating_sub(swa_layers);
    let kv_elems = (full_layers as u64) * kv_heads * (head_dim * 2);
    let swa_fixed = (swa_layers as u64) * 1024 * kv_heads * (head_dim_swa * 2);
    let layer_profiles = (0..layers)
        .map(|il| {
            let is_swa = il < swa_layers;
            LayerWeightProfile {
                layer_idx: il,
                attn_bytes: per_layer_bytes / 3,
                dense_ffn_bytes: per_layer_bytes - per_layer_bytes / 3,
                is_full_attn: !is_swa,
                is_swa,
                kv_elems_per_token: if is_swa { 0 } else { kv_heads * head_dim * 2 },
                swa_kv_elems_fixed: if is_swa {
                    1024 * kv_heads * head_dim_swa * 2
                } else {
                    0
                },
                exec_weight: 1,
                ..Default::default()
            }
        })
        .collect();
    GgufLayout {
        architecture: "dense_test".into(),
        is_lora: false,
        block_count: layers,
        has_mtp: false,
        has_output_weight: true,
        moe_q4_0: false,
        moe_weight_types: vec![],
        moe_repack_bytes_ratio: 0.0,
        moe_total_mib: 0.0,
        non_moe_mib: total_mib,
        gpu_non_moe_mib: total_mib - embd_mib,
        ple_mib: 0.0,
        mtp_non_moe_mib: 0.0,
        mtp_moe_mib: 0.0,
        shard_count: 1,
        moe_layers_mib: vec![],
        p3_arena_mib: 0.0,
        kv_elems_per_token: kv_elems,
        swa_kv_elems_fixed: swa_fixed,
        sliding_window: if swa_layers > 0 { 1024 } else { 0 },
        loop_start: 0,
        loop_end: 0,
        loop_count: 1,
        layer_exec_weights: vec![1; layers],
        expert_count: 0,
        expert_used_count: 0,
        general_name: None,
        general_basename: None,
        base_model_name: None,
        base_model_repo_url: None,
        tensor_shapes: None,
        capabilities: ModelCapabilities {
            arch_raw: "dense_test".into(),
            model_kind: ModelKind::CausalLm,
            n_layers: layers,
            detection_confidence: DetectionConfidence::Full,
            embd_mib,
            lm_head_mib,
            total_weight_mib: total_mib,
            structure: StructuralTraits {
                has_output_weight: true,
                context_length_train: ctx_train,
                vocab_size: 32_000,
                embd_dim: 2048,
                ..Default::default()
            },
            attention: AttentionTopology {
                full_attn_layers: full_layers,
                swa_layers,
                swa_window: if swa_layers > 0 { 1024 } else { 0 },
                head_count: kv_heads * 2,
                head_count_kv: kv_heads,
                head_dim_k: head_dim,
                head_dim_v: head_dim,
                head_dim_k_swa: head_dim_swa,
                head_dim_v_swa: head_dim_swa,
                kv_elems_per_token: kv_elems,
                swa_kv_elems_fixed: swa_fixed,
                ..Default::default()
            },
            layers: layer_profiles,
            ..Default::default()
        },
    }
}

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
        isa_summary: "avx2".into(),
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
            name: "Synthetic GPU".into(),
            bus_id: "0000:01:00.0".into(),
            backend: if uma {
                GpuBackendKind::Vulkan
            } else {
                GpuBackendKind::Cuda
            },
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

fn make_gpu_profile(
    index: usize,
    bus_id: &str,
    backend: GpuBackendKind,
    uma: bool,
    free_mib: f64,
    usable: bool,
) -> GpuProfile {
    GpuProfile {
        index,
        bus_id: bus_id.into(),
        uuid: None,
        vendor_id: if backend == GpuBackendKind::Cuda {
            "0x10de"
        } else {
            "0x8086"
        }
        .into(),
        device_id: "0x0001".into(),
        vendor_name: "Test".into(),
        name: format!("GPU {index}"),
        backend,
        usable,
        cuda_usable: backend == GpuBackendKind::Cuda && usable,
        supported_backends: if usable { vec![backend] } else { vec![] },
        is_unified_memory: uma,
        runtime_status: if usable { "active" } else { "suspended" }.into(),
        total_vram_mib: free_mib,
        free_vram_mib: free_mib,
        used_vram_mib: 0.0,
        driver_version: None,
        temperature_c: None,
        power_draw_w: None,
        power_limit_w: None,
        pcie_max_speed_gts: 8.0,
        pcie_max_width: 4,
        pcie_current_speed_gts: 8.0,
        pcie_current_width: 4,
        pcie_max_bw_gbs: 3.1,
    }
}

#[test]
fn alias4d_windows_community_fixture_native_and_adaptive() {
    // Community hardware fixture (4 GB discrete GPU, 15.7 GiB RAM, qwen35 32L 2.46 GiB).
    let tmp = TempDir::new().unwrap();
    let gguf = write_alias4d_fixture_gguf(tmp.path());
    let gpu = GpuTelemetry::simulated(3896.0, GpuBackendKind::Cuda, false);
    let ram_mib = 16_077.0;

    // 1. Explicit 32K F16 -> PartialGpu (23/32); explainability reports full_gpu_feasible alternatives.
    let cfg_32k_f16 = ZwaanConfig {
        llama_server_model: Some(gguf.to_string_lossy().into_owned()),
        num_ctx: 32_768,
        kv_cache_type: "f16".into(),
        kv_cache_type_explicit: true,
        quality_mode: "exact".into(),
        ..Default::default()
    };
    let np_32k = plan_native_placement(&cfg_32k_f16, &gpu, Some(ram_mib), &gguf).unwrap();
    assert_eq!(np_32k.placement.mode, PlacementMode::PartialGpu);
    assert_eq!(np_32k.placement.n_gpu_layers, 23);
    let exp_32k = np_32k.explainability.as_ref().unwrap();
    assert!(exp_32k.full_gpu_feasible);
    assert!(!exp_32k.full_gpu_feasible_under_policy);
    assert_eq!(exp_32k.performance_basis, PERFORMANCE_BASIS_ANALYTICAL);
    assert!(exp_32k.estimated_transfer_ms_per_tok > 0.0);
    assert!(exp_32k
        .rejected_candidates
        .iter()
        .any(|c| !c.policy_eligible && c.placement == "full_gpu"));

    // 2. Explicit 4K Q8_0 -> FullGpu (33/32).
    let cfg_4k_q8 = ZwaanConfig {
        num_ctx: 4096,
        kv_cache_type: "q8_0".into(),
        kv_cache_type_explicit: true,
        ..cfg_32k_f16.clone()
    };
    let np_4k_q8 = plan_native_placement(&cfg_4k_q8, &gpu, Some(ram_mib), &gguf).unwrap();
    assert_eq!(np_4k_q8.placement.mode, PlacementMode::FullGpu);
    assert_eq!(np_4k_q8.placement.n_gpu_layers, 33);
    assert_eq!(np_4k_q8.effective_kv_cache_type, "q8_0");

    // 3. Explicit 32K Q4_0 (explicit experimental opt-in) -> FullGpu (33/32).
    let cfg_32k_q4 = ZwaanConfig {
        num_ctx: 32_768,
        kv_cache_type: "q4_0".into(),
        kv_cache_type_explicit: true,
        ..cfg_32k_f16.clone()
    };
    let np_32k_q4 = plan_native_placement(&cfg_32k_q4, &gpu, Some(ram_mib), &gguf).unwrap();
    assert_eq!(np_32k_q4.placement.mode, PlacementMode::FullGpu);
    assert_eq!(np_32k_q4.placement.n_gpu_layers, 33);
    assert_eq!(np_32k_q4.effective_kv_cache_type, "q4_0");

    // 4. Auto ctx=auto, kv=auto, quality_mode=exact -> lossless F16 FullGpu (33/32) at >= 4K.
    let cfg_auto_exact = ZwaanConfig {
        num_ctx: AUTO_NUM_CTX,
        kv_cache_type: "auto".into(),
        kv_cache_type_explicit: true,
        quality_mode: "exact".into(),
        ..cfg_32k_f16.clone()
    };
    let np_exact = plan_native_placement(&cfg_auto_exact, &gpu, Some(ram_mib), &gguf).unwrap();
    assert_eq!(np_exact.placement.mode, PlacementMode::FullGpu);
    assert_eq!(np_exact.placement.n_gpu_layers, 33);
    assert_eq!(np_exact.effective_kv_cache_type, "f16");
    assert!(np_exact.effective_num_ctx >= 4096);
    assert_eq!(np_exact.effective_num_ctx, 8192);
    assert_eq!(
        np_exact.explainability.as_ref().unwrap().requested_ctx,
        "auto"
    );

    // 5. Auto ctx=auto, kv=auto, quality_mode=balanced_kv -> evaluates F16 + Q8_0 (never Q4_0), picks 16K Q8_0 FullGpu.
    let cfg_auto_bal = ZwaanConfig {
        quality_mode: "balanced_kv".into(),
        ..cfg_auto_exact.clone()
    };
    let np_bal = plan_native_placement(&cfg_auto_bal, &gpu, Some(ram_mib), &gguf).unwrap();
    assert_eq!(np_bal.placement.mode, PlacementMode::FullGpu);
    assert_eq!(np_bal.placement.n_gpu_layers, 33);
    assert_eq!(np_bal.effective_kv_cache_type, "q8_0");
    assert_eq!(np_bal.effective_num_ctx, 16_384);
    assert!(np_bal
        .explainability
        .as_ref()
        .unwrap()
        .rejected_candidates
        .iter()
        .all(|c| c.kv_type != "q4_0"));

    // 6. Explicit 32K, kv=auto, quality_mode=exact -> preserves 32K F16 PartialGpu (23/32), zero silent downgrade.
    let cfg_exp_32k_auto = ZwaanConfig {
        num_ctx: 32_768,
        kv_cache_type: "auto".into(),
        kv_cache_type_explicit: true,
        quality_mode: "exact".into(),
        ..cfg_32k_f16.clone()
    };
    let np_keep = plan_native_placement(&cfg_exp_32k_auto, &gpu, Some(ram_mib), &gguf).unwrap();
    assert_eq!(np_keep.placement.mode, PlacementMode::PartialGpu);
    assert_eq!(np_keep.placement.n_gpu_layers, 23);
    assert_eq!(np_keep.effective_num_ctx, 32_768);
    assert_eq!(np_keep.effective_kv_cache_type, "f16");
    let exp_keep = np_keep.explainability.as_ref().unwrap();
    assert!(exp_keep.full_gpu_feasible);
    assert!(!exp_keep.full_gpu_feasible_under_policy);
    assert!(exp_keep
        .rejected_candidates
        .iter()
        .filter(|c| c.kv_type == "q8_0")
        .all(|c| !c.policy_eligible));

    // Mirror key cases on plan_adaptive_execution directly using the parsed GGUF layout.
    let lay = crate::gguf::inspect_gguf_layout(&gguf, false).unwrap();
    let hw = make_hw(3896.0, ram_mib, ram_mib, false, 3.13, 36.7, None);
    let rep_exact = plan_adaptive_execution(
        &lay,
        &hw,
        &AdaptivePlanRequest {
            n_ctx: AUTO_NUM_CTX,
            auto_context: true,
            auto_kv: true,
            kv_type: "auto".into(),
            quality_mode: "exact".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let sel_e = rep_exact.selected.unwrap();
    assert_eq!(sel_e.strategy, ExecutionStrategy::FullGpuResident);
    assert_eq!(sel_e.kv_type, "f16");
    assert_eq!(rep_exact.model.n_ctx, 8192);

    let rep_bal = plan_adaptive_execution(
        &lay,
        &hw,
        &AdaptivePlanRequest {
            n_ctx: AUTO_NUM_CTX,
            auto_context: true,
            auto_kv: true,
            kv_type: "auto".into(),
            quality_mode: "balanced_kv".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let sel_b = rep_bal.selected.unwrap();
    assert_eq!(sel_b.strategy, ExecutionStrategy::FullGpuResident);
    assert_eq!(sel_b.kv_type, "q8_0");
    assert_eq!(rep_bal.model.n_ctx, 16_384);
    assert!(
        rep_bal
            .explainability
            .as_ref()
            .unwrap()
            .estimated_decode_tok_s
            > exp_32k.estimated_decode_tok_s
    );
}

#[test]
fn vram_tier_sweep_4_to_48gb_and_uma_and_cpu_only() {
    let lay = make_dense_layout(32, 2500.0, 200.0, 128, 4, 131_072, 0, 0);
    // 8 / 12 / 16 / 24 / 48 GB GPUs must stay at 32768 F16 FullGpu even under balanced_kv.
    for vram_mib in [8192.0, 12_288.0, 16_384.0, 24_576.0, 49_152.0] {
        let hw = make_hw(vram_mib, 32_000.0, 64_000.0, false, 12.0, 48.0, None);
        let rep = plan_adaptive_execution(
            &lay,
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
        let sel = rep.selected.unwrap();
        assert_eq!(
            sel.strategy,
            ExecutionStrategy::FullGpuResident,
            "vram={vram_mib}"
        );
        assert_eq!(
            sel.kv_type, "f16",
            "vram={vram_mib} must prefer lossless f16 at 32K"
        );
        assert_eq!(rep.model.n_ctx, 32_768, "vram={vram_mib}");
    }

    // 4 GB discrete GPU still fits FullGpu via auto context sizing.
    let hw_4g = make_hw(3896.0, 16_000.0, 16_000.0, false, 3.1, 32.0, None);
    let rep_4g = plan_adaptive_execution(
        &lay,
        &hw_4g,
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
    assert_eq!(
        rep_4g.selected.unwrap().strategy,
        ExecutionStrategy::FullGpuResident
    );

    // UMA keeps F16 FullGpu when memory fits.
    let hw_uma = make_hw(12_000.0, 16_000.0, 16_000.0, true, 0.0, 100.0, None);
    let rep_uma = plan_adaptive_execution(
        &lay,
        &hw_uma,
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
    assert_eq!(rep_uma.selected.unwrap().kv_type, "f16");
    assert_eq!(rep_uma.model.n_ctx, 32_768);

    // CPU-only never auto-selects q8_0 even in balanced_kv and keeps largest feasible context.
    let hw_cpu = make_hw(0.0, 16_000.0, 32_000.0, false, 0.0, 32.0, None);
    let rep_cpu = plan_adaptive_execution(
        &lay,
        &hw_cpu,
        &AdaptivePlanRequest {
            n_ctx: 0,
            auto_context: true,
            auto_kv: true,
            kv_type: "auto".into(),
            quality_mode: "balanced_kv".into(),
            cpu_only_requested: true,
            ..Default::default()
        },
    )
    .unwrap();
    let sel_cpu = rep_cpu.selected.unwrap();
    assert_eq!(sel_cpu.strategy, ExecutionStrategy::CpuOnly);
    assert_eq!(sel_cpu.kv_type, "f16");
    assert_eq!(rep_cpu.model.n_ctx, 32_768);
}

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
