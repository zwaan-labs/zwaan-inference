//! Cross-vendor UMM (R0..R4), high-VRAM Full-GPU MoE, Intel UMA, sidecar MTP matching,
//! and Day-0 Qwen4-35B-A3B (`qwen4exp`) multi-shard + PLE + QSA + MTP golden fixtures.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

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

enum KvVal<'a> {
    Str(&'a str),
    U32(u32),
    U32Arr(&'a [u32]),
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_gguf(
    path: &Path,
    kvs: &[(&str, KvVal<'_>)],
    tensors: &[(&str, &[u64], u32, u64)],
    total_bytes: u64,
) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_gguf_str(&mut buf, k);
        match v {
            KvVal::Str(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_gguf_str(&mut buf, s);
            }
            KvVal::U32(n) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&n.to_le_bytes());
            }
            KvVal::U32Arr(items) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for it in *items {
                    buf.extend_from_slice(&it.to_le_bytes());
                }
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
    if total_bytes > buf.len() as u64 {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
            #[link(name = "kernel32")]
            extern "system" {
                fn DeviceIoControl(
                    device: *mut std::ffi::c_void,
                    control_code: u32,
                    in_buf: *mut std::ffi::c_void,
                    in_len: u32,
                    out_buf: *mut std::ffi::c_void,
                    out_len: u32,
                    bytes_returned: *mut u32,
                    overlapped: *mut std::ffi::c_void,
                ) -> i32;
            }
            let mut returned: u32 = 0;
            // Mark synthetic multi-GiB GGUF fixture sparse on NTFS so set_len() consumes ~0 disk bytes.
            unsafe {
                let ok = DeviceIoControl(
                    f.as_raw_handle(),
                    FSCTL_SET_SPARSE,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    &mut returned,
                    std::ptr::null_mut(),
                );
                if ok == 0 {
                    eprintln!(
                        "warn: DeviceIoControl(FSCTL_SET_SPARSE) failed for {}: {}",
                        path.display(),
                        std::io::Error::last_os_error()
                    );
                }
            }
        }
        f.set_len(total_bytes).unwrap();
    }
}

/// Build a realistic 2-shard synthetic Qwen4-35B-A3B (`qwen4exp`) GGUF:
/// - 40 trunk layers (30 DeltaNet + 10 QSA sparse attention with `compress_ratios=4`)
/// - 256 routed experts (top-8, Q4_K = type 12), ~450 MiB/layer (~18,000 MiB total MoE)
/// - 16 GiB lazy PLE N-gram table (`per_layer_token_embd.weight`) on shard 2
/// - Layer 40 MTP block (`blk.40.*`): 120 MiB non-MoE + 450 MiB MoE experts
fn build_qwen4_sharded_fixture(dir: &Path) -> std::path::PathBuf {
    let mib = 1024 * 1024u64;
    let shard1 = dir.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf");
    let shard2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf");

    let compress: Vec<u32> = (0..41)
        .map(|il| if il == 40 || (il + 1) % 4 == 0 { 4 } else { 0 })
        .collect();
    let kvs1 = vec![
        ("general.architecture", KvVal::Str("qwen4exp")),
        ("split.no", KvVal::U32(0)),
        ("split.count", KvVal::U32(2)),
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
        ("qwen4exp.nextn_predict_layers", KvVal::U32(1)),
    ];

    // Shard 1: token_embd + output + layers 0..20
    let mut s1_owned: Vec<(String, Vec<u64>, u32, u64)> = vec![
        ("token_embd.weight".into(), vec![2048, 248320], 12, 0),
        ("output.weight".into(), vec![2048, 248320], 12, 300 * mib),
    ];
    let mut off1 = 600 * mib;
    for il in 0..20 {
        if (il + 1) % 4 == 0 {
            s1_owned.push((
                format!("blk.{il}.attn_qkv.weight"),
                vec![2048, 4096],
                12,
                off1,
            ));
            off1 += 35 * mib;
            s1_owned.push((
                format!("blk.{il}.index_k_proj.weight"),
                vec![2048, 128],
                12,
                off1,
            ));
            off1 += 5 * mib;
        } else {
            s1_owned.push((
                format!("blk.{il}.ssm_conv1d.weight"),
                vec![4, 8192],
                0,
                off1,
            ));
            off1 += 20 * mib;
            s1_owned.push((
                format!("blk.{il}.ssm_beta_alpha_cat.weight"),
                vec![2048, 64],
                12,
                off1,
            ));
            off1 += 20 * mib;
        }
        s1_owned.push((
            format!("blk.{il}.ffn_gate_up_exps.weight"),
            vec![2048, 1024, 256],
            12,
            off1,
        ));
        off1 += 300 * mib;
        s1_owned.push((
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![512, 2048, 256],
            12,
            off1,
        ));
        off1 += 150 * mib;
    }
    let s1_refs: Vec<(&str, &[u64], u32, u64)> = s1_owned
        .iter()
        .map(|(n, d, t, o)| (n.as_str(), d.as_slice(), *t, *o))
        .collect();
    write_gguf(&shard1, &kvs1, &s1_refs, off1 + 16 * mib);

    // Shard 2: layers 20..40 + 16 GiB PLE table + layer 40 MTP block
    let kvs2 = vec![("split.no", KvVal::U32(1)), ("split.count", KvVal::U32(2))];
    let mut s2_owned: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
    let mut off2 = 0u64;
    for il in 20..40 {
        if (il + 1) % 4 == 0 {
            s2_owned.push((
                format!("blk.{il}.attn_qkv.weight"),
                vec![2048, 4096],
                12,
                off2,
            ));
            off2 += 35 * mib;
            s2_owned.push((
                format!("blk.{il}.index_k_proj.weight"),
                vec![2048, 128],
                12,
                off2,
            ));
            off2 += 5 * mib;
        } else {
            s2_owned.push((
                format!("blk.{il}.ssm_conv1d.weight"),
                vec![4, 8192],
                0,
                off2,
            ));
            off2 += 20 * mib;
            s2_owned.push((
                format!("blk.{il}.ssm_beta_alpha_cat.weight"),
                vec![2048, 64],
                12,
                off2,
            ));
            off2 += 20 * mib;
        }
        s2_owned.push((
            format!("blk.{il}.ffn_gate_up_exps.weight"),
            vec![2048, 1024, 256],
            12,
            off2,
        ));
        off2 += 300 * mib;
        s2_owned.push((
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![512, 2048, 256],
            12,
            off2,
        ));
        off2 += 150 * mib;
    }
    // 16 GiB lazy PLE table (16384 MiB)
    s2_owned.push((
        "per_layer_token_embd.weight".into(),
        vec![256, 33_554_432],
        8,
        off2,
    ));
    off2 += 16_384 * mib;
    // MTP block (layer 40): 120 MiB non-MoE + 450 MiB MoE experts
    s2_owned.push((
        "blk.40.nextn.eh_proj.weight".into(),
        vec![4096, 2048],
        12,
        off2,
    ));
    off2 += 120 * mib;
    s2_owned.push((
        "blk.40.ffn_gate_up_exps.weight".into(),
        vec![2048, 1024, 256],
        12,
        off2,
    ));
    off2 += 300 * mib;
    s2_owned.push((
        "blk.40.ffn_down_exps.weight".into(),
        vec![512, 2048, 256],
        12,
        off2,
    ));
    off2 += 150 * mib;

    let s2_refs: Vec<(&str, &[u64], u32, u64)> = s2_owned
        .iter()
        .map(|(n, d, t, o)| (n.as_str(), d.as_slice(), *t, *o))
        .collect();
    write_gguf(&shard2, &kvs2, &s2_refs, off2 + 16 * mib);

    shard1
}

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

#[test]
fn p0_hard_memory_admission_and_binary_cache_fingerprint_guards() {
    use zwaan_core::calibration::compute_runtime_fingerprint;
    use zwaan_core::command::{
        binary_build_fingerprint_matches_host, read_binary_build_fingerprint,
        BinaryBuildFingerprint,
    };
    use zwaan_core::hw_discovery::CpuIsaCapabilities;

    let tmp = TempDir::new().unwrap();
    let d = tmp.path();
    let qwen4 = build_qwen4_sharded_fixture(d);
    let lay = inspect_gguf_layout(&qwen4, false).unwrap();

    // 1. Joint Host RAM + VRAM Hard Admission Guard (calibrated to T4 12 GiB / Swap=0 OOM findings):
    //    - T4 16 GB with 11,526 MiB free RAM admits auto placement (~15 CPU MoE layers)
    let t4_gpu = GpuTelemetry::simulated(14_913.0, GpuBackendKind::Cuda, false);
    let t4_cfg_auto = ZwaanConfig {
        llama_server_model: Some(qwen4.to_string_lossy().into_owned()),
        device_mode: "cuda".into(),
        num_ctx: 16_384,
        ..Default::default()
    };
    assert!(plan_llama_server_launch(&t4_cfg_auto, &t4_gpu, Some(11_526.0), None).is_ok());

    //    - Explicit `-ncmoe 22` on T4 12 GiB RAM (~9.9 GiB host weights + 2.5 GiB runtime/OS margin > 11.5 GiB)
    //      MUST be hard-rejected BEFORE spawning llama-server!
    let t4_cfg_oom = ZwaanConfig {
        n_cpu_moe: Some(22),
        ..t4_cfg_auto.clone()
    };
    let err_ram = plan_llama_server_launch(&t4_cfg_oom, &t4_gpu, Some(11_526.0), None)
        .unwrap_err()
        .to_string();
    assert!(
        err_ram.contains("Host RAM OOM guard"),
        "expected Host RAM OOM guard error, got: {err_ram}"
    );

    //    - VRAM shortfall (2,000 MiB GPU cannot even hold base non-MoE weights) MUST be hard-rejected!
    let tiny_vram_err = plan_universal_placement(
        Some(&lay),
        &UniversalPlanRequest {
            free_vram_mib: 2_000.0,
            gpu_usable: true,
            backend_kind: GpuBackendKind::Cuda,
            free_ram_mib: Some(32_000.0),
            num_ctx: 16_384,
            ..Default::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        tiny_vram_err.contains("VRAM OOM guard"),
        "expected VRAM OOM guard error, got: {tiny_vram_err}"
    );

    //    - R4 UMA joint pool guard: 12 GiB total RAM cannot hold 18+ GiB model
    let uma_err = plan_universal_placement(
        Some(&lay),
        &UniversalPlanRequest {
            free_vram_mib: 8_000.0,
            gpu_usable: true,
            backend_kind: GpuBackendKind::Vulkan,
            is_unified_memory: true,
            free_ram_mib: Some(12_000.0),
            num_ctx: 16_384,
            ..Default::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        uma_err.contains("Host RAM OOM guard"),
        "expected UMA Host RAM OOM guard error, got: {uma_err}"
    );

    // 2. Binary cache fingerprint invalidates on CPU ISA, GPU arch, backend, compiler/runtime, and upstream commit
    let bin_dir = d.join("bin");
    fs::create_dir_all(&bin_dir).unwrap();
    let fake_bin = bin_dir.join("llama-server");
    fs::write(&fake_bin, b"#!/bin/sh\necho ok\n").unwrap();
    let fp_path = bin_dir.join("argus_build_fingerprint.json");

    let write_fp = |profile: &str, isa: &str, gpu: &str, comp: &str, rt: &str, rev: &str| {
        let bfp = BinaryBuildFingerprint {
            schema_version: 1,
            profile: profile.into(),
            cpu_isa: isa.into(),
            gpu_arch: gpu.into(),
            backend: "cuda".into(),
            compiler_version: comp.into(),
            runtime_version: rt.into(),
            upstream_commit: rev.into(),
            fingerprint: "deadbeef".into(),
        };
        fs::write(&fp_path, serde_json::to_string_pretty(&bfp).unwrap()).unwrap();
    };

    write_fp(
        "portable",
        "avx2-portable",
        "cuda:75;80;86;89",
        "g++ 13.2",
        "release 12.6",
        "1579b02545274244",
    );
    let fp_base = compute_runtime_fingerprint(&fake_bin, "cuda");
    let loaded = read_binary_build_fingerprint(&fake_bin).unwrap();
    assert_eq!(loaded.profile, "portable");

    write_fp(
        "native",
        "avx512vnni",
        "cuda:75;80;86;89",
        "g++ 13.2",
        "release 12.6",
        "1579b02545274244",
    );
    assert_ne!(fp_base, compute_runtime_fingerprint(&fake_bin, "cuda"));

    write_fp(
        "portable",
        "avx2-portable",
        "cuda:80",
        "g++ 13.2",
        "release 12.6",
        "1579b02545274244",
    );
    assert_ne!(fp_base, compute_runtime_fingerprint(&fake_bin, "cuda"));

    write_fp(
        "portable",
        "avx2-portable",
        "cuda:75;80;86;89",
        "g++ 14.1",
        "release 12.6",
        "1579b02545274244",
    );
    assert_ne!(fp_base, compute_runtime_fingerprint(&fake_bin, "cuda"));

    write_fp(
        "portable",
        "avx2-portable",
        "cuda:75;80;86;89",
        "g++ 13.2",
        "release 12.8",
        "1579b02545274244",
    );
    assert_ne!(fp_base, compute_runtime_fingerprint(&fake_bin, "cuda"));

    write_fp(
        "portable",
        "avx2-portable",
        "cuda:75;80;86;89",
        "g++ 13.2",
        "release 12.6",
        "9999999999999999",
    );
    assert_ne!(fp_base, compute_runtime_fingerprint(&fake_bin, "cuda"));

    // 3. CPU ISA host compatibility guard: AVX-512 native binary blocked on AVX2-only T4 host;
    //    avx2-portable passes on BOTH AVX2 and AVX-512 hosts!
    let t4_avx2_host = CpuIsaCapabilities {
        avx2: true,
        avx512f: false,
        avx512vnni: false,
        ..Default::default()
    };
    let a100_avx512_host = CpuIsaCapabilities {
        avx2: true,
        avx512f: true,
        avx512vnni: true,
        ..Default::default()
    };
    let avx512_fp = BinaryBuildFingerprint {
        schema_version: 1,
        profile: "native".into(),
        cpu_isa: "avx512vnni".into(),
        gpu_arch: "cuda:80".into(),
        backend: "cuda".into(),
        compiler_version: "g++ 13".into(),
        runtime_version: "12.6".into(),
        upstream_commit: "1579b0254527".into(),
        fingerprint: "abcd".into(),
    };
    assert!(binary_build_fingerprint_matches_host(&avx512_fp, &t4_avx2_host).is_err());
    assert!(binary_build_fingerprint_matches_host(&avx512_fp, &a100_avx512_host).is_ok());
    assert!(binary_build_fingerprint_matches_host(&loaded, &t4_avx2_host).is_ok());
    assert!(binary_build_fingerprint_matches_host(&loaded, &a100_avx512_host).is_ok());
}

#[cfg(target_os = "linux")]
#[test]
fn memory_fit_preflight_stops_oversized_unknown_gguf_before_backend_plan() {
    let tmp = TempDir::new().unwrap();
    let make_fixture = |name: &str, weight_bytes: u64| {
        let path = tmp.path().join(name);
        // Sparse F16 test tensor represents the weight bytes of a hypothetical model.
        // The 1.2 TB case models an illustrative packed 2.4T × 4-bit payload.
        write_gguf(
            &path,
            &[("general.architecture", KvVal::Str("future_unknown"))],
            &[("token_embd.weight", &[weight_bytes / 2], 1, 0)],
            weight_bytes + 4096,
        );
        path
    };
    let big = make_fixture("2_4t_class.gguf", 1_200_000_000_000);
    let small = make_fixture("small.gguf", 128 * 1024 * 1024);
    let gpu = GpuTelemetry::simulated(4096.0, GpuBackendKind::Cuda, false);
    let cfg = ZwaanConfig {
        llama_server_model: Some(big.to_string_lossy().into_owned()),
        device_mode: "cuda".into(),
        num_ctx: 4096,
        kv_cache_type: "q8_0".into(),
        ..Default::default()
    };
    assert!(
        plan_llama_server_launch(&cfg, &gpu, Some(32_768.0), None)
            .unwrap()
            .placement
            .unwrap()
            .use_upstream_fit
    );
    let safe_cfg = ZwaanConfig {
        memory_fit_preflight: true,
        ..cfg
    };
    let rejected = plan_llama_server_launch(&safe_cfg, &gpu, Some(32_768.0), None)
        .unwrap_err()
        .to_string();
    assert!(rejected.contains("rejected before launch"), "{rejected}");
    assert!(rejected.contains("32768 MiB available"), "{rejected}");
    assert!(rejected.contains("smaller GGUF"), "{rejected}");

    let small_cfg = ZwaanConfig {
        llama_server_model: Some(small.to_string_lossy().into_owned()),
        ..safe_cfg
    };
    let fit = plan_llama_server_launch(&small_cfg, &gpu, Some(32_768.0), None).unwrap();
    assert!(fit.argv.windows(2).any(|w| w == ["--fit", "on"]));
    assert!(fit.argv.windows(2).any(|w| w == ["-c", "4096"]));
    assert!(fit.argv.windows(2).any(|w| w == ["-ctk", "q8_0"]));
    assert!(plan_llama_server_launch(&small_cfg, &gpu, None, None)
        .unwrap_err()
        .to_string()
        .contains("RAM is unknown"));

    let medium = make_fixture("uma_shared_budget.gguf", 14 * 1024 * 1024 * 1024);
    let uma_gpu = GpuTelemetry::simulated(8192.0, GpuBackendKind::Vulkan, true);
    let uma_cfg = ZwaanConfig {
        llama_server_model: Some(medium.to_string_lossy().into_owned()),
        device_mode: "vulkan".into(),
        ..small_cfg.clone()
    };
    assert!(
        plan_llama_server_launch(&uma_cfg, &uma_gpu, Some(12_288.0), None)
            .unwrap_err()
            .to_string()
            .contains("0 MiB usable discrete VRAM")
    );

    let broken_cfg = ZwaanConfig {
        llama_server_model: Some(
            tmp.path()
                .join("missing.gguf")
                .to_string_lossy()
                .into_owned(),
        ),
        ..small_cfg
    };
    assert!(
        plan_llama_server_launch(&broken_cfg, &gpu, Some(32_768.0), None)
            .unwrap_err()
            .to_string()
            .contains("layout could not be read")
    );
}

#[test]
fn phase0_p0_fixes_d3cold_isolation_mmap_desktop_ram_and_qwen4_auto_gpu_kv() {
    use zwaan_core::config::AUTO_NUM_CTX;
    use zwaan_core::telemetry::GpuDeviceMetrics;

    let tmp = TempDir::new().unwrap();
    let qwen4 = build_qwen4_sharded_fixture(tmp.path());

    // 1. P0-1: Suspended CUDA dGPU + active Intel Vulkan UMA must NEVER plan CUDA with Intel's 8 GiB UMA!
    let hybrid_d3cold_gpu = GpuTelemetry {
        available: true,
        all_suspended: false,
        source: "vulkan-uma".into(),
        gpus: vec![
            GpuDeviceMetrics {
                index: 0,
                bus_id: "0000:00:02.0".into(),
                uuid: None,
                name: "Intel iGPU".into(),
                backend: GpuBackendKind::Vulkan,
                supported_backends: vec![GpuBackendKind::Vulkan],
                is_unified_memory: true,
                runtime_status: "active".into(),
                used_mib: 8_000.0,
                free_mib: 8_100.0,
                total_mib: 16_100.0,
                utilization_pct: 50.0,
                temperature_c: None,
                pcie_max_bw_gbs: 0.0,
            },
            GpuDeviceMetrics {
                index: 1,
                bus_id: "0000:01:00.0".into(),
                uuid: None,
                name: "NVIDIA GPU (0000:01:00.0) [D3cold]".into(),
                backend: GpuBackendKind::Cuda,
                supported_backends: Vec::new(),
                is_unified_memory: false,
                runtime_status: "suspended".into(),
                used_mib: 0.0,
                free_mib: 0.0,
                total_mib: 0.0,
                utilization_pct: 0.0,
                temperature_c: None,
                pcie_max_bw_gbs: 0.0,
            },
        ],
        used_mib: 8_000.0,
        free_mib: 8_100.0,
        total_mib: 16_100.0,
        utilization_pct: 50.0,
        gpu_name: "Intel iGPU".into(),
    };
    let cuda_cfg = ZwaanConfig {
        llama_server_model: Some(qwen4.to_string_lossy().into_owned()),
        device_mode: "cuda".into(),
        num_ctx: 16_384,
        kv_cache_type: "q8_0".into(),
        ..Default::default()
    };
    let d3cold_err = plan_llama_server_launch(&cuda_cfg, &hybrid_d3cold_gpu, Some(24_000.0), None)
        .unwrap_err()
        .to_string();
    assert!(
        d3cold_err.contains("D3cold"),
        "explicit --device cuda must refuse suspended dGPU instead of inheriting Intel UMA: {d3cold_err}"
    );

    // 2. P0-2 + P0-3: On constrained 4 GB discrete GPU + 18 GiB available RAM desktop with libargus,
    //    Qwen4 (mmap) MUST be admitted (not blocked by anonymous RAM guard) and `--num-ctx auto`
    //    MUST halve context to stay on fast GPU KV whenever 32K would spill to `-nkvo`!
    let fake_bin_dir = tmp.path().join("bin");
    fs::create_dir_all(&fake_bin_dir).unwrap();
    let fake_bin = fake_bin_dir.join("llama-server");
    let mut fake_bytes = b"#!/bin/sh\n# ARGUS_AUTO --lazy-mode\n".to_vec();
    fake_bytes.resize(4096, b' ');
    fs::write(&fake_bin, fake_bytes).unwrap();
    let lay = inspect_gguf_layout(&qwen4, false).unwrap();
    let kv_16k_q8 = (16_384.0 * (lay.kv_elems_per_token as f64) * 1.0625) / 1_048_576.0;
    let tight_vram = lay.gpu_non_moe_mib
        + 350.0
        + lay.capabilities.recurrent_state_mib(1)
        + kv_16k_q8
        + 512.0
        + 32.0;
    let rtx_tight = GpuTelemetry::simulated(tight_vram, GpuBackendKind::Cuda, false);
    let qwen4_auto_q8 = ZwaanConfig {
        llama_server_bin: Some(fake_bin.to_string_lossy().into_owned()),
        llama_server_model: Some(qwen4.to_string_lossy().into_owned()),
        device_mode: "cuda".into(),
        num_ctx: AUTO_NUM_CTX,
        kv_cache_type: "q8_0".into(),
        ..Default::default()
    };
    let plan_q8 = plan_llama_server_launch(&qwen4_auto_q8, &rtx_tight, Some(18_000.0), None)
        .expect("17.3 GiB mmap Qwen4 must boot on 18 GiB available desktop RAM");
    assert!(
        plan_q8.has_ref_extensions,
        "fake libargus binary must enable S1 tier path"
    );
    let pl_q8 = plan_q8.placement.as_ref().unwrap();
    assert!(
        pl_q8.kv_offload,
        "Qwen4 auto q8_0 must keep GPU KV (avoid -nkvo prefill trap)"
    );
    assert_eq!(pl_q8.load_mode.as_deref(), Some("mmap"));
    assert_eq!(
        plan_q8.effective_memory_config.as_ref().unwrap().num_ctx,
        16_384
    );

    let qwen4_auto_f16 = ZwaanConfig {
        kv_cache_type: "auto".into(),
        ..qwen4_auto_q8
    };
    let plan_f16 = plan_llama_server_launch(&qwen4_auto_f16, &rtx_tight, Some(18_000.0), None)
        .expect("Qwen4 auto f16 must halve ctx cleanly to GPU KV");
    assert!(
        plan_f16.placement.as_ref().unwrap().kv_offload,
        "Qwen4 auto f16 must halve ctx to stay on GPU KV instead of 5.8 tok/s -nkvo prefill"
    );
    assert_eq!(
        plan_f16.effective_memory_config.as_ref().unwrap().num_ctx,
        8_192
    );
}
