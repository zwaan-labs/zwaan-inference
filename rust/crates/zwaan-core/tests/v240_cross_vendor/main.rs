//! Cross-vendor UMM (R0..R4), high-VRAM Full-GPU MoE, Intel UMA, sidecar MTP matching,
//! and Day-0 Qwen4-35B-A3B (`qwen4exp`) multi-shard + PLE + QSA + MTP golden fixtures.

use std::fs;

use tempfile::TempDir;
use zwaan_core::command::{
    build_llama_server_command, plan_llama_server_launch, ServerCommandParams,
};
use zwaan_core::config::ZwaanConfig;
use zwaan_core::gguf::inspect_gguf_layout;
use zwaan_core::hw_discovery::GpuBackendKind;
use zwaan_core::model_registry::{is_secondary_gguf_shard, match_mtp_for_model};
use zwaan_core::planner::{
    plan_universal_placement, MemoryRegime, MtpPlacement, PlacementMode, UniversalPlanRequest,
};
use zwaan_core::telemetry::GpuTelemetry;

mod fixture;
mod preflight;

use fixture::{build_qwen4_sharded_fixture, write_gguf, KvVal};

#[test]
fn golden_qwen4_multishard_ple_qsa_mtp_and_all_five_umm_regimes() {
    let tmp = TempDir::new().unwrap();
    let qwen4 = build_qwen4_sharded_fixture(tmp.path());

    // 1. Multi-shard GGUF layout, PLE exclusion, QSA indexer KV, and MTP accounting
    let lay = inspect_gguf_layout(&qwen4, false).unwrap();
    assert_eq!(lay.architecture, "qwen4exp");
    assert_eq!(lay.shard_count, 2);
    assert_eq!(lay.block_count, 40);
    assert!(lay.has_mtp);
    assert_eq!(lay.capabilities.attention.full_attn_layers, 10);
    assert_eq!(lay.capabilities.recurrent.recurrent_layers, 30);
    assert!(lay.capabilities.attention.has_sparse_indexer);
    // 10 QSA layers * 128 head_size * 2 (raw + pooled) = 2560 extra KV elems/token
    assert_eq!(lay.capabilities.attention.indexer_kv_elems_per_token, 2560);
    assert_eq!(lay.capabilities.structure.hyper_connection_count, 4);
    // PLE (~16384 MiB) MUST be tracked separately and excluded from gpu_non_moe_mib (~1900 MiB)!
    assert!(
        (lay.ple_mib - 16_384.0).abs() < 1.0,
        "ple_mib={}",
        lay.ple_mib
    );
    assert!(
        lay.gpu_non_moe_mib < 2500.0,
        "PLE leaked into gpu_non_moe_mib: {}",
        lay.gpu_non_moe_mib
    );
    assert!((lay.moe_total_mib - 18_000.0).abs() < 20.0);
    assert!((lay.mtp_non_moe_mib - 120.0).abs() < 1.0);
    assert!((lay.mtp_moe_mib - 450.0).abs() < 20.0);

    // 2. Regime R1 — constrained 4 GB discrete GPU (3,400 MiB free VRAM, 25 GiB free RAM) + embedded MTP
    let r1 = plan_universal_placement(
        Some(&lay),
        &UniversalPlanRequest {
            free_vram_mib: 3400.0,
            gpu_usable: true,
            backend_kind: GpuBackendKind::Cuda,
            pcie_max_bw_gbs: Some(3.2),
            free_ram_mib: Some(25_000.0),
            num_ctx: 32_768,
            kv_cache_type: "q4_0",
            has_ref_extensions: true,
            prefer_p3_prefill: true,
            mtp_requested: true,
            cpu_supports_repack: Some(true),
            is_neon_only: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r1.memory_regime, MemoryRegime::R1ConstrainedDiscrete);
    assert_eq!(r1.mode, PlacementMode::HeteroMoe);
    // P2 audit: qwen4exp is structurally excluded from P3 (4x HC wide residual, PLE token input,
    // QSA hybrid-idx cache without argus_seek); planner must match llama-context.cpp honestly!
    assert!(!r1.p3_enabled && r1.p3_buffers == 0);
    assert!(
        r1.remaining_prefill_vram_mib >= 512.0 - 1.0,
        "R1 must never breach 512 MiB VRAM reserve"
    );
    assert_eq!(r1.load_mode.as_deref(), Some("none"));
    assert!(
        r1.no_host,
        "CPU_REPACK should stay active because PLE is lazy!"
    );
    assert_eq!(r1.lazy_mode.as_deref(), Some("on"));
    assert_eq!(r1.mtp_placement, MtpPlacement::SplitExpertsCpu);
    assert!(
        r1.tensor_overrides
            .iter()
            .any(|o| o.contains("blk\\.40") && o.ends_with("=CPU")),
        "MTP experts must be offloaded to CPU on 4 GB VRAM: {:?}",
        r1.tensor_overrides
    );

    // 3. Regime R2 — Colab T4 16 GB (15,000 MiB VRAM, Gen3 x16 ~12.8 GB/s)
    let r2 = plan_universal_placement(
        Some(&lay),
        &UniversalPlanRequest {
            free_vram_mib: 15_000.0,
            gpu_usable: true,
            backend_kind: GpuBackendKind::Cuda,
            pcie_max_bw_gbs: Some(12.8),
            free_ram_mib: Some(40_000.0),
            num_ctx: 32_768,
            kv_cache_type: "q4_0",
            has_ref_extensions: true,
            prefer_p3_prefill: true,
            cpu_supports_repack: Some(true),
            is_neon_only: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r2.memory_regime, MemoryRegime::R2MidHighPartial);
    assert_eq!(r2.mode, PlacementMode::HeteroMoe);
    assert!(
        r2.kv_offload,
        "R2 16 GB must keep KV on GPU instead of forcing -nkvo!"
    );
    assert!(
        r2.gpu_moe_layers >= 20,
        "R2 16 GB should place >=20 MoE layers on GPU, got {}",
        r2.gpu_moe_layers
    );
    assert!(!r2.p3_enabled && r2.p3_buffers == 0);

    // 4. Regime R3 — AMD MI300X 192 GB ROCm (194,000 MiB VRAM) + MTP requested
    let r3 = plan_universal_placement(
        Some(&lay),
        &UniversalPlanRequest {
            free_vram_mib: 194_000.0,
            gpu_usable: true,
            backend_kind: GpuBackendKind::Rocm,
            pcie_max_bw_gbs: Some(50.0),
            free_ram_mib: Some(256_000.0),
            num_ctx: 65_536,
            kv_cache_type: "q8_0",
            has_ref_extensions: true,
            prefer_p3_prefill: true,
            mtp_requested: true,
            cpu_supports_repack: Some(true),
            is_neon_only: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r3.memory_regime, MemoryRegime::R3HighFullFit);
    assert_eq!(r3.mode, PlacementMode::FullGpu);
    assert_eq!(r3.n_cpu_moe, Some(0));
    assert_eq!(r3.gpu_moe_layers, 40);
    assert!(r3.kv_offload);
    assert!(!r3.p3_enabled);
    assert_eq!(r3.p3_buffers, 0);
    assert!(
        !r3.use_libauto_policy,
        "R3 full-fit must not force ARGUS_AUTO host-spill"
    );
    assert_eq!(r3.mtp_placement, MtpPlacement::FullGpu);

    // 5. Regime R4 — Intel Iris Xe UMA (12,000 MiB UMA budget, Vulkan)
    let r4 = plan_universal_placement(
        Some(&lay),
        &UniversalPlanRequest {
            free_vram_mib: 12_000.0,
            gpu_usable: true,
            backend_kind: GpuBackendKind::Vulkan,
            is_unified_memory: true,
            free_ram_mib: Some(24_000.0),
            num_ctx: 16_384,
            kv_cache_type: "q4_0",
            has_ref_extensions: true,
            prefer_p3_prefill: true,
            cpu_supports_repack: Some(true),
            is_neon_only: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r4.memory_regime, MemoryRegime::R4UnifiedUma);
    assert!(!r4.p3_enabled, "R4 UMA must never run P3 RAM->RAM copies");
    assert!(r4.kv_offload, "R4 UMA must never enable S1 RAM->RAM mirror");
    assert!(!r4.use_libauto_policy);
    assert!(!r4.no_host);

    // 6. Regime R0 — CPU-only
    let r0 = plan_universal_placement(
        Some(&lay),
        &UniversalPlanRequest {
            free_vram_mib: 3754.0,
            gpu_usable: true,
            device_mode: "cpu",
            free_ram_mib: Some(25_000.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r0.memory_regime, MemoryRegime::R0CpuOnly);
    assert_eq!(r0.mode, PlacementMode::CpuOnly);
    assert_eq!(r0.n_gpu_layers, 0);
    assert_eq!(r0.lazy_mode.as_deref(), Some("on"));
}

#[test]
fn golden_cross_vendor_argv_and_mtp_sidecar_matching() {
    let tmp = TempDir::new().unwrap();
    let d = tmp.path();
    let qwen_s1 = d.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf");
    let qwen_s2 = d.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf");
    fs::write(&qwen_s1, b"x").unwrap();
    fs::write(&qwen_s2, b"x").unwrap();
    fs::write(d.join("mtp-Qwen4-35B-A3B-Q8_0.gguf"), b"x").unwrap();
    fs::write(d.join("gemma-4-12B-Q4_K_M.gguf"), b"x").unwrap();

    assert!(!is_secondary_gguf_shard(
        "qwen4-35b-a3b-q4_k_m-00001-of-00002.gguf"
    ));
    assert!(is_secondary_gguf_shard(
        "qwen4-35b-a3b-q4_k_m-00002-of-00002.gguf"
    ));
    assert!(match_mtp_for_model(&qwen_s1)
        .unwrap()
        .ends_with("mtp-Qwen4-35B-A3B-Q8_0.gguf"));
    assert!(match_mtp_for_model(&d.join("gemma-4-12B-Q4_K_M.gguf")).is_none());

    let cmd = build_llama_server_command(&ServerCommandParams {
        model_path: "/models/qwen4.gguf",
        device: Some("ROCm0"),
        lazy_mode: Some("on"),
        ..Default::default()
    })
    .unwrap();
    assert!(cmd.windows(2).any(|w| w == ["--device", "ROCm0"]));
    assert!(cmd.windows(2).any(|w| w == ["--lazy-mode", "on"]));

    // End-to-end launch plan with simulated ROCm MI300X + Adaptive MTP opt-in
    let qwen_real = build_qwen4_sharded_fixture(&d.join("real"));
    let cfg = ZwaanConfig {
        llama_server_model: Some(qwen_real.to_string_lossy().into_owned()),
        device_mode: "rocm".into(),
        gpu_device: Some("ROCm0".into()),
        adaptive_mtp: true,
        ..Default::default()
    };
    let rocm_gpu = GpuTelemetry::simulated(194_000.0, GpuBackendKind::Rocm, false);
    let lp = plan_llama_server_launch(&cfg, &rocm_gpu, Some(256_000.0), None).unwrap();
    assert!(lp.summary.contains("ROCm"));
    assert!(lp.summary.contains("R3_high_full_fit"));
    assert!(lp
        .argv
        .windows(2)
        .any(|w| w == ["--spec-type", "draft-mtp"]));
    assert!(lp.argv.windows(2).any(|w| w == ["--device", "ROCm0"]));
    assert!(!lp.argv.contains(&"-nkvo".to_string()));
}

#[test]
fn calibrated_r2_gpu_moe_first_and_sidecar_mtp_vram_accounting() {
    let tmp = TempDir::new().unwrap();
    let d = tmp.path();

    // Build a realistic 1-shard Qwen4 base model WITHOUT embedded blk.40 (matches real HF Qwen4-35B-A3B
    // where MTP lives in sibling `mtp-Qwen4-35B-A3B-Q4_0.gguf`).
    let mib = 1024 * 1024u64;
    let base_model = d.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00001.gguf");
    let sidecar_mtp = d.join("mtp-Qwen4-35B-A3B-Q4_0.gguf");
    let compress: Vec<u32> = (0..40)
        .map(|il| if (il + 1) % 4 == 0 { 4 } else { 0 })
        .collect();
    let kvs = vec![
        ("general.architecture", KvVal::Str("qwen4exp")),
        ("qwen4exp.block_count", KvVal::U32(40)),
        ("qwen4exp.context_length", KvVal::U32(1_048_576)),
        ("qwen4exp.embedding_length", KvVal::U32(2048)),
        ("qwen4exp.embedding_length_per_layer", KvVal::U32(256)),
        ("qwen4exp.full_attention_interval", KvVal::U32(4)),
        ("qwen4exp.attention.head_count", KvVal::U32(16)),
        ("qwen4exp.attention.head_count_kv", KvVal::U32(2)),
        ("qwen4exp.attention.key_length", KvVal::U32(256)),
        ("qwen4exp.attention.value_length", KvVal::U32(256)),
        ("qwen4exp.attention.indexer.head_count", KvVal::U32(4)),
        ("qwen4exp.attention.indexer.key_length", KvVal::U32(128)),
        ("qwen4exp.attention.indexer.top_k", KvVal::U32(2048)),
        (
            "qwen4exp.attention.compress_ratios",
            KvVal::U32Arr(&compress),
        ),
        ("qwen4exp.hyper_connection.count", KvVal::U32(4)),
        ("qwen4exp.ssm.conv_kernel", KvVal::U32(4)),
        ("qwen4exp.ssm.inner_size", KvVal::U32(4096)),
        ("qwen4exp.ssm.state_size", KvVal::U32(128)),
        ("qwen4exp.ssm.time_step_rank", KvVal::U32(32)),
        ("qwen4exp.ssm.group_count", KvVal::U32(16)),
        ("qwen4exp.expert_count", KvVal::U32(256)),
        ("qwen4exp.expert_used_count", KvVal::U32(8)),
    ];
    let mut tensors: Vec<(String, Vec<u64>, u32, u64)> = vec![
        ("token_embd.weight".into(), vec![2048, 248320], 12, 0),
        ("output.weight".into(), vec![2048, 248320], 12, 300 * mib),
    ];
    let mut off = 600 * mib;
    for il in 0..40 {
        tensors.push((
            format!("blk.{il}.attn_qkv.weight"),
            vec![2048, 4096],
            12,
            off,
        ));
        off += 45 * mib;
        tensors.push((
            format!("blk.{il}.ffn_gate_up_exps.weight"),
            vec![2048, 1024, 256],
            12,
            off,
        ));
        off += 288 * mib;
        tensors.push((
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![512, 2048, 256],
            12,
            off,
        ));
        off += 144 * mib;
    }
    tensors.push((
        "per_layer_token_embd.weight".into(),
        vec![256, 33_554_432],
        8,
        off,
    ));
    off += 10_986 * mib;
    let t_refs: Vec<(&str, &[u64], u32, u64)> = tensors
        .iter()
        .map(|(n, dims, tt, o)| (n.as_str(), dims.as_slice(), *tt, *o))
        .collect();
    write_gguf(&base_model, &kvs, &t_refs, off + 8 * mib);

    // Sidecar MTP file (~1000 MiB file size, matching physical mtp-Qwen4-35B-A3B-Q4_0.gguf)
    write_gguf(
        &sidecar_mtp,
        &[
            ("general.architecture", KvVal::Str("qwen4exp")),
            ("qwen4exp.block_count", KvVal::U32(41)),
        ],
        &[],
        1003 * mib,
    );

    let lay = inspect_gguf_layout(&base_model, false).unwrap();
    assert!(!lay.has_mtp);

    // 1. P2 Qwen4 P3 honest exclusion + R2 T4 16 GB GPU-MoE-first calibration:
    //    On qwen4exp (P3 disabled), R2 places GPU MoE layers without reserving a phantom P3 slot.
    let r2_q4 = plan_universal_placement(
        Some(&lay),
        &UniversalPlanRequest {
            free_vram_mib: 14_913.0,
            gpu_usable: true,
            backend_kind: GpuBackendKind::Cuda,
            free_ram_mib: Some(11_526.0),
            num_ctx: 16_384,
            kv_cache_type: "q4_0",
            has_ref_extensions: true,
            prefer_p3_prefill: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r2_q4.memory_regime, MemoryRegime::R2MidHighPartial);
    assert!(r2_q4.kv_offload, "R2 must keep KV on GPU");
    assert!(!r2_q4.p3_enabled && r2_q4.p3_buffers == 0);
    assert!(r2_q4.gpu_moe_layers >= 24);

    // 1b. On a P3-eligible non-PLE MoE architecture (`qwen35moe`), R2 `balanced` places +1 GPU MoE
    //     layer over `prefill` (which reserves p3buf=2 first), and scales p3_chunk_mib by PCIe BW.
    let qwen35 = d.join("Qwen3.5-35B-A3B-Q4_K_M.gguf");
    let q35_kvs = vec![
        ("general.architecture", KvVal::Str("qwen35moe")),
        ("qwen35moe.block_count", KvVal::U32(40)),
        ("qwen35moe.embedding_length", KvVal::U32(2048)),
        ("qwen35moe.attention.head_count", KvVal::U32(16)),
        ("qwen35moe.attention.head_count_kv", KvVal::U32(2)),
        ("qwen35moe.attention.key_length", KvVal::U32(256)),
        ("qwen35moe.attention.value_length", KvVal::U32(256)),
        ("qwen35moe.expert_count", KvVal::U32(256)),
        ("qwen35moe.expert_used_count", KvVal::U32(8)),
    ];
    let q35_refs: Vec<(&str, &[u64], u32, u64)> = tensors
        .iter()
        .filter(|(n, _, _, _)| !n.contains("per_layer_token_embd"))
        .map(|(n, dims, tt, o)| (n.as_str(), dims.as_slice(), *tt, *o))
        .collect();
    write_gguf(&qwen35, &q35_kvs, &q35_refs, off - 10_986 * mib + 8 * mib);
    let q35_lay = inspect_gguf_layout(&qwen35, false).unwrap();
    let q35_req = UniversalPlanRequest {
        free_vram_mib: 14_913.0,
        gpu_usable: true,
        backend_kind: GpuBackendKind::Cuda,
        pcie_max_bw_gbs: Some(12.8),
        free_ram_mib: Some(40_000.0),
        num_ctx: 16_384,
        kv_cache_type: "q4_0",
        has_ref_extensions: true,
        prefer_p3_prefill: true,
        ..Default::default()
    };
    let q35_bal = plan_universal_placement(Some(&q35_lay), &q35_req).unwrap();
    let q35_pre = plan_universal_placement(
        Some(&q35_lay),
        &UniversalPlanRequest {
            profile: "prefill",
            ..q35_req
        },
    )
    .unwrap();
    assert!(q35_bal.p3_enabled && q35_bal.p3_buffers == 1);
    assert_eq!(q35_bal.p3_chunk_mib, Some(8));
    assert!(q35_pre.p3_enabled && q35_pre.p3_buffers == 2);
    assert_eq!(
        q35_bal.gpu_moe_layers,
        q35_pre.gpu_moe_layers + 1,
        "R2 balanced must place +1 GPU MoE layer instead of sacrificing it for p3buf=2"
    );

    // 2. Sidecar MTP auto-discovery & VRAM accounting on L4 24 GB at 32K ctx (default OFF vs opt-in ON)
    let l4_gpu = GpuTelemetry::simulated(22_564.0, GpuBackendKind::Cuda, false);
    let cfg_off = ZwaanConfig {
        llama_server_model: Some(base_model.to_string_lossy().into_owned()),
        device_mode: "cuda".into(),
        num_ctx: 32_768,
        adaptive_mtp: false,
        ..Default::default()
    };
    let lp_off = plan_llama_server_launch(&cfg_off, &l4_gpu, Some(52_000.0), None).unwrap();
    let pl_off = lp_off.placement.as_ref().unwrap();
    assert_eq!(pl_off.mtp_placement, MtpPlacement::Disabled);
    assert!(!lp_off.argv.contains(&"--spec-draft-model".to_string()));

    let cfg_on = ZwaanConfig {
        adaptive_mtp: true,
        ..cfg_off.clone()
    };
    let lp_on = plan_llama_server_launch(&cfg_on, &l4_gpu, Some(52_000.0), None).unwrap();
    let pl_on = lp_on.placement.as_ref().unwrap();
    assert_eq!(pl_on.memory_regime, MemoryRegime::R3HighFullFit);
    assert_eq!(pl_on.mtp_placement, MtpPlacement::FullGpu);
    assert!(lp_on
        .argv
        .windows(2)
        .any(|w| w == ["--spec-type", "draft-mtp"]));
    assert!(lp_on
        .argv
        .windows(2)
        .any(|w| w[0] == "--spec-draft-model" && w[1].ends_with("mtp-Qwen4-35B-A3B-Q4_0.gguf")));
    let vram_delta = pl_on.estimated_peak_prefill_vram_mib - pl_off.estimated_peak_prefill_vram_mib;
    assert!(
        (1000.0..=1150.0).contains(&vram_delta),
        "Sidecar MTP VRAM delta must reflect ~1067 MiB real footprint, got {vram_delta}"
    );

    // 3. R1 4 GB protection: never auto-attach a 1 GiB sidecar MTP onto a 4 GB discrete GPU
    let rtx3050_gpu = GpuTelemetry::simulated(3_750.0, GpuBackendKind::Cuda, false);
    let lp_r1 = plan_llama_server_launch(&cfg_on, &rtx3050_gpu, Some(24_000.0), None).unwrap();
    let pl_r1 = lp_r1.placement.as_ref().unwrap();
    assert_eq!(pl_r1.memory_regime, MemoryRegime::R1ConstrainedDiscrete);
    assert_eq!(pl_r1.mtp_placement, MtpPlacement::Disabled);
    assert!(!lp_r1.argv.contains(&"--spec-draft-model".to_string()));
}
