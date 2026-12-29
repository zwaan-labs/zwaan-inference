//! Permanent, Python-independent golden fixtures for GGUF layout, P1 VRAM/RAM planning,
//! Multi-LoRA compatibility, and llama-server command generation.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use tempfile::TempDir;
use zwaan_core::command::{build_llama_server_command, ServerCommandParams};
use zwaan_core::gguf::inspect_gguf_layout;
use zwaan_core::lora::{plan_multi_lora_scales, verify_lora_compatibility, MultiLoraPlanRequest};
use zwaan_core::vram_planner::{plan_vram_budget, VramPlanRequest};

enum KvVal<'a> {
    Str(&'a str),
    U32(u32),
    U32Arr(&'a [u32]),
    BoolArr(&'a [bool]),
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
            KvVal::BoolArr(items) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for &it in *items {
                    buf.push(u8::from(it));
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
            // Mark synthetic multi-GiB GGUF fixture sparse on NTFS so set_len() consumes ~0 disk bytes (#81).
            // SAFETY: `f` is an open owned file handle and `returned` is a valid writable `u32`.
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

fn build_gemma4_fixture(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("gemma-4-26B_q4_0-it.gguf");
    let swa: Vec<bool> = (0..30).map(|i| (i + 1) % 6 != 0).collect();
    let kvh: Vec<u32> = (0..30)
        .map(|i| if (i + 1) % 6 != 0 { 8 } else { 2 })
        .collect();
    let kvs = vec![
        ("general.architecture", KvVal::Str("gemma4")),
        ("general.type", KvVal::Str("model")),
        ("general.basename", KvVal::Str("gemma-4-26B-A4B")),
        ("gemma4.block_count", KvVal::U32(30)),
        ("gemma4.attention.head_count_kv", KvVal::U32Arr(&kvh)),
        (
            "gemma4.attention.sliding_window_pattern",
            KvVal::BoolArr(&swa),
        ),
        ("gemma4.attention.sliding_window", KvVal::U32(1024)),
        ("gemma4.attention.key_length", KvVal::U32(512)),
        ("gemma4.attention.value_length", KvVal::U32(512)),
        ("gemma4.attention.key_length_swa", KvVal::U32(256)),
        ("gemma4.attention.value_length_swa", KvVal::U32(256)),
        ("gemma4.expert_count", KvVal::U32(128)),
        ("gemma4.expert_used_count", KvVal::U32(8)),
    ];
    let mut names = Vec::new();
    for il in 0..30 {
        names.push(format!("blk.{il}.ffn_gate_exps.weight"));
    }
    let mut tensors: Vec<(&str, &[u64], u32, u64)> = vec![
        ("token_embd.weight", &[2816, 262144], 2, 0),
        ("blk.0.attn_q.weight", &[2816, 4096], 2, 577 * 1_048_576),
    ];
    let mut off = 1504 * 1_048_576u64;
    for name in &names {
        tensors.push((name.as_str(), &[2816, 704, 128], 2, off));
        off += 408 * 1_048_576;
    }
    write_gguf(&path, &kvs, &tensors, off + 1_048_576);
    path
}

#[test]
fn golden_gemma4_vram_profiles_and_simd_fallback() {
    let tmp = TempDir::new().unwrap();
    let model = build_gemma4_fixture(tmp.path());

    let layout = inspect_gguf_layout(&model, false).unwrap();
    assert_eq!(layout.architecture, "gemma4");
    assert_eq!(layout.block_count, 30);
    assert!(!layout.has_output_weight);
    assert!(layout.moe_q4_0);
    assert!((layout.gpu_non_moe_mib - 1504.0).abs() < 0.01);
    assert!((408.0..=409.1).contains(&layout.p3_arena_mib));

    // RTX 3050 Ti balanced (3754 MiB free VRAM, 25 GiB RAM): p3buf=2, -nkvo, CPU_REPACK, ncmoe=30
    let bal = plan_vram_budget(
        &model,
        &VramPlanRequest {
            free_vram_mib: 3754.0,
            free_ram_mib: Some(25_000.0),
            profile: "balanced",
            cpu_supports_repack: Some(true),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(bal.n_cpu_moe, Some(30));
    assert_eq!(bal.p3_buffers, 2);
    assert!(!bal.kv_offload);
    assert_eq!(bal.load_mode.as_deref(), Some("none"));
    assert!(bal.no_host);

    // Decode profile prioritizes 1 permanent GPU MoE layer (-ncmoe 29) + CPU_REPACK
    let dec = plan_vram_budget(
        &model,
        &VramPlanRequest {
            free_vram_mib: 3754.0,
            free_ram_mib: Some(25_000.0),
            profile: "decode",
            cpu_supports_repack: Some(true),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(dec.n_cpu_moe, Some(29));
    assert_eq!(dec.gpu_moe_layers, 1);
    assert_eq!(dec.p3_buffers, 1);
    assert_eq!(dec.load_mode.as_deref(), Some("none"));
    assert!(dec.no_host);

    // Coexist profile preserves 1024 MiB reserve, keeps all MoE on CPU with mmap + p3buf=1
    let coex = plan_vram_budget(
        &model,
        &VramPlanRequest {
            free_vram_mib: 3754.0,
            free_ram_mib: Some(25_000.0),
            profile: "coexist",
            cpu_supports_repack: Some(true),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(coex.n_cpu_moe, Some(30));
    assert_eq!(coex.p3_buffers, 1);
    assert_eq!(coex.load_mode.as_deref(), Some("mmap"));
    assert!(!coex.no_host);

    // Missing AVX2/AVX-512 SIMD MUST safely fall back to mmap even with ample RAM
    let no_simd = plan_vram_budget(
        &model,
        &VramPlanRequest {
            free_vram_mib: 3754.0,
            free_ram_mib: Some(25_000.0),
            profile: "balanced",
            cpu_supports_repack: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(no_simd.load_mode.as_deref(), Some("mmap"));
    assert!(!no_simd.no_host);
}

#[test]
fn golden_q4_k_repack_eligibility_uses_per_tensor_ratios_and_isa_safety() {
    let tmp = TempDir::new().unwrap();
    let mib = 1024 * 1024u64;

    // 1. Mixed Q4_K (90%) + Q5_K (10%), like Qwen3.6-35B Q4_K_S -> eligible on x86, NOT on NEON-only
    let qwen_q4k = tmp.path().join("opaque_name_no_quant_hint.gguf");
    let mut tensors = vec![
        (
            "token_embd.weight".to_string(),
            vec![2048, 248320],
            12u32,
            0u64,
        ),
        (
            "output.weight".to_string(),
            vec![2048, 248320],
            12u32,
            270 * mib,
        ),
    ];
    let mut off = 1400 * mib;
    for il in 0..10 {
        tensors.push((
            format!("blk.{il}.ffn_gate_exps.weight"),
            vec![2048, 512, 256],
            12,
            off,
        ));
        off += 150 * mib;
        tensors.push((
            format!("blk.{il}.ffn_up_exps.weight"),
            vec![2048, 512, 256],
            12,
            off,
        ));
        off += 150 * mib;
        // 9 layers Q4_K (12), 1 layer Q5_K (13)
        let down_t = if il == 0 { 13 } else { 12 };
        tensors.push((
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![512, 2048, 256],
            down_t,
            off,
        ));
        off += 150 * mib;
    }
    let refs: Vec<(&str, &[u64], u32, u64)> = tensors
        .iter()
        .map(|(n, d, t, o)| (n.as_str(), d.as_slice(), *t, *o))
        .collect();
    write_gguf(
        &qwen_q4k,
        &[
            ("general.architecture", KvVal::Str("qwen35moe")),
            ("qwen35moe.block_count", KvVal::U32(10)),
            ("qwen35moe.attention.head_count_kv", KvVal::U32(2)),
            ("qwen35moe.attention.key_length", KvVal::U32(256)),
            ("qwen35moe.expert_count", KvVal::U32(256)),
            ("qwen35moe.expert_used_count", KvVal::U32(8)),
        ],
        &refs,
        off + 16 * mib,
    );
    let layout = inspect_gguf_layout(&qwen_q4k, false).unwrap();
    assert!(!layout.moe_q4_0);
    assert!(layout.moe_repack_bytes_ratio > 0.95);
    assert!(layout.moe_repack_supported(false));
    assert!(!layout.moe_repack_supported(true)); // Q5_K is repacked on NEON without un-repacker

    let plan = plan_vram_budget(
        &qwen_q4k,
        &VramPlanRequest {
            free_vram_mib: 3754.0,
            free_ram_mib: Some(25_000.0),
            profile: "balanced",
            cpu_supports_repack: Some(true),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(plan.p3_buffers, 2);
    // On NEON-only hosts (e.g. Apple Silicon arm64), Q5_K lacks an un-repacker so the planner
    // safely falls back to mmap instead of enabling CPU repack.
    if zwaan_core::hw_discovery::detect_cpu_isa().is_neon_only() {
        assert_eq!(plan.load_mode.as_deref(), Some("mmap"));
        assert!(!plan.no_host);
    } else {
        assert_eq!(plan.load_mode.as_deref(), Some("none"));
        assert!(plan.no_host);
        assert!(plan.reason.contains("cpu_repack_q4_k"));
    }

    // 2. Mixed Q4_K (60%) + Q5_1 (40%) like Gemma4 UD-Q4_K_M -> ratio < 0.80 -> safe mmap fallback
    let mut mixed_layout = layout.clone();
    mixed_layout.moe_weight_types = vec![7, 8, 12];
    mixed_layout.moe_repack_bytes_ratio = 0.62;
    assert!(!mixed_layout.moe_repack_supported(false));

    // 3. Unsupported repacked type on x86 (IQ4_NL=20) -> MUST refuse even at 90% Q4_K
    let mut iq_layout = layout.clone();
    iq_layout.moe_weight_types = vec![12, 20];
    iq_layout.moe_repack_bytes_ratio = 0.90;
    assert!(!iq_layout.moe_repack_supported(false));
}

#[test]
fn golden_lora_verification_checks_shapes_and_base_fingerprint() {
    let tmp = TempDir::new().unwrap();
    let base = build_gemma4_fixture(tmp.path());

    let good = tmp.path().join("gemma4_kat_v1.gguf");
    write_gguf(
        &good,
        &[
            ("general.architecture", KvVal::Str("gemma4")),
            ("general.type", KvVal::Str("adapter")),
            ("adapter.type", KvVal::Str("lora")),
            (
                "general.base_model.0.name",
                KvVal::Str("google/gemma-4-26B-A4B-it"),
            ),
        ],
        &[
            ("blk.0.attn_q.weight.lora_a", &[2816, 16], 0, 0),
            ("blk.0.attn_q.weight.lora_b", &[16, 4096], 0, 4096),
        ],
        256 * 1024,
    );
    assert!(verify_lora_compatibility(&good, &base).compatible);

    // Wrong base model fingerprint MUST be rejected even if dims happen to match
    let wrong_base = tmp.path().join("gemma4_wrong_base.gguf");
    write_gguf(
        &wrong_base,
        &[
            ("general.architecture", KvVal::Str("gemma4")),
            ("general.type", KvVal::Str("adapter")),
            ("adapter.type", KvVal::Str("lora")),
            (
                "general.base_model.0.name",
                KvVal::Str("unrelated-model-99B"),
            ),
        ],
        &[
            ("blk.0.attn_q.weight.lora_a", &[2816, 16], 0, 0),
            ("blk.0.attn_q.weight.lora_b", &[16, 4096], 0, 4096),
        ],
        256 * 1024,
    );
    let ver = verify_lora_compatibility(&wrong_base, &base);
    assert!(!ver.compatible);
    assert!(ver.reason.contains("base model mismatch"));

    let planned = plan_multi_lora_scales(
        &base,
        &MultiLoraPlanRequest {
            free_vram_mib: Some(3800.0),
            extra_dirs: &[tmp.path().to_path_buf()],
            ..Default::default()
        },
    );
    assert_eq!(planned.len(), 1);
    assert_eq!(planned[0].1, 1.0);
}

#[test]
fn golden_llama_server_argv_builder() {
    let cmd = build_llama_server_command(&ServerCommandParams {
        model_path: "/models/gemma4.gguf",
        port: 8080,
        num_ctx: 32_768,
        kv_cache_type: "q4_0",
        binary: "/bin/llama-server",
        host: "127.0.0.1",
        spec_type: None,
        spec_draft_n_max: 2,
        draft_model: None,
        flash_attn: "on",
        load_mode: Some("none"),
        spec_draft_p_min: None,
        n_cpu_moe: Some(29),
        threads: Some(4),
        threads_batch: Some(6),
        webui: false,
        cache_ram: Some(1536),
        mmproj: Some("/models/mmproj.gguf"),
        no_mmproj_offload: true,
        lora_paths: &[],
        lora_scales: &[
            ("/loras/kat.gguf".into(), 1.0),
            ("/loras/a:b/standby.gguf".into(), 0.0),
        ],
        lora_init_without_apply: false,
        embeddings: true,
        pooling: Some("last"),
        no_warmup: true,
        batch_size: Some(512),
        tensor_overrides: &[],
        ubatch_size: None,
        no_op_offload: false,
        no_host: true,
        kv_offload: false,
        slot_save_path: Some("/tmp/slots"),
        sleep_idle_seconds: None,
        metrics: true,
        ..Default::default()
    })
    .unwrap();

    assert!(cmd.contains(&"--no-host".to_string()));
    assert!(cmd.contains(&"-nkvo".to_string()));
    assert!(cmd.contains(&"--no-mmproj-offload".to_string()));
    assert!(cmd.contains(&"--lora-init-without-apply".to_string()));
    assert!(cmd.contains(&"/loras/kat.gguf:1".to_string()));
}

#[test]
fn golden_universal_planner_dense_partial_hybrid_embedding_unknown_and_mmproj_gate() {
    use zwaan_core::planner::{
        plan_universal_placement, MmprojPlacement, PlacementMode, UniversalPlanRequest,
    };
    let tmp = TempDir::new().unwrap();
    let mib = 1024 * 1024u64;

    // 1. Medium Dense 4.6 GiB (42L, 5:1 SWA) on 4 GiB GPU -> PartialGpu -ngl k (NEVER -ngl 99 or --cpu-moe!)
    let dense_path = tmp.path().join("dense_4b.gguf");
    let swa: Vec<bool> = (0..42).map(|i| (i + 1) % 6 != 0).collect();
    let mut dtensors: Vec<(String, Vec<u64>, u32, u64)> =
        vec![("token_embd.weight".into(), vec![2560, 262144], 12, 0)];
    let mut off = 400 * mib;
    for il in 0..42 {
        dtensors.push((format!("blk.{il}.attn_q.weight"), vec![2560, 2560], 12, off));
        off += 25 * mib;
        dtensors.push((
            format!("blk.{il}.ffn_up.weight"),
            vec![2560, 10240],
            12,
            off,
        ));
        off += 75 * mib;
    }
    let drefs: Vec<(&str, &[u64], u32, u64)> = dtensors
        .iter()
        .map(|(n, d, t, o)| (n.as_str(), d.as_slice(), *t, *o))
        .collect();
    write_gguf(
        &dense_path,
        &[
            ("general.architecture", KvVal::Str("gemma4")),
            ("gemma4.block_count", KvVal::U32(42)),
            ("gemma4.attention.head_count", KvVal::U32(8)),
            ("gemma4.attention.head_count_kv", KvVal::U32(2)),
            ("gemma4.attention.key_length", KvVal::U32(256)),
            ("gemma4.attention.sliding_window", KvVal::U32(512)),
            (
                "gemma4.attention.sliding_window_pattern",
                KvVal::BoolArr(&swa),
            ),
        ],
        &drefs,
        off + mib,
    );
    let dense_lay = inspect_gguf_layout(&dense_path, false).unwrap();
    let dplan = plan_universal_placement(
        Some(&dense_lay),
        &UniversalPlanRequest {
            free_vram_mib: 3754.0,
            gpu_usable: true,
            free_ram_mib: Some(24_000.0),
            num_ctx: 16_384,
            kv_cache_type: "q4_0",
            has_ref_extensions: true,
            mmproj_size_mib: 946.0,
            vision_enabled: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(dplan.mode, PlacementMode::PartialGpu);
    assert!(dplan.n_gpu_layers > 0 && dplan.n_gpu_layers < 42);
    assert!(!dplan.emit_cpu_moe_flag);
    assert!(dplan.n_cpu_moe.is_none());
    assert!(!dplan.p3_enabled);
    assert_eq!(dplan.mmproj_placement, MmprojPlacement::CpuFallback);
    assert!(dplan.no_mmproj_offload);
    assert!(dplan.remaining_idle_vram_mib >= 512.0 - 1.0);

    // 2. MoE + 614 MiB mmproj on 4 GiB GPU MUST NOT degrade p3_buffers 2->1 or CPU_REPACK->mmap!
    let gemma_moe = build_gemma4_fixture(tmp.path());
    let moe_lay = inspect_gguf_layout(&gemma_moe, false).unwrap();
    let mplan = plan_universal_placement(
        Some(&moe_lay),
        &UniversalPlanRequest {
            free_vram_mib: 3754.0,
            gpu_usable: true,
            free_ram_mib: Some(25_000.0),
            num_ctx: 32_768,
            kv_cache_type: "q4_0",
            has_ref_extensions: true,
            prefer_p3_prefill: true,
            mmproj_size_mib: 614.0,
            vision_enabled: true,
            cpu_supports_repack: Some(true),
            is_neon_only: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(mplan.mode, PlacementMode::HeteroMoe);
    assert_eq!(mplan.p3_buffers, 2);
    assert_eq!(mplan.load_mode.as_deref(), Some("none"));
    assert!(mplan.no_host);
    assert_eq!(mplan.mmproj_placement, MmprojPlacement::CpuFallback);
    assert!(mplan.no_mmproj_offload);

    // 3. CPU-only device mode on any model -> -ngl 0, zero ARGUS_AUTO, zero P3
    let cpu_plan = plan_universal_placement(
        Some(&dense_lay),
        &UniversalPlanRequest {
            free_vram_mib: 3754.0,
            gpu_usable: true,
            device_mode: "cpu",
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(cpu_plan.mode, PlacementMode::CpuOnly);
    assert_eq!(cpu_plan.n_gpu_layers, 0);
    assert!(!cpu_plan.use_libauto_policy);
    assert!(!cpu_plan.p3_enabled);

    // 4. Unknown architecture -> UnknownUpstreamFit (--fit on, never errors)
    let unk_path = tmp.path().join("unknown_future.gguf");
    write_gguf(
        &unk_path,
        &[("general.architecture", KvVal::Str("alien_arch_v9"))],
        &[("weird.weight", &[64, 64], 1, 0)],
        16 * 1024,
    );
    let unk_lay = inspect_gguf_layout(&unk_path, false).unwrap();
    let uplan = plan_universal_placement(
        Some(&unk_lay),
        &UniversalPlanRequest {
            free_vram_mib: 3754.0,
            gpu_usable: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(uplan.mode, PlacementMode::UnknownUpstreamFit);
    assert!(uplan.use_upstream_fit);
    assert!(!uplan.use_libauto_policy);
    assert!(!uplan.p3_enabled);

    // 5. Partial-GPU Dense VRAM opportunity cost: large f16 KV (>=256 MiB) trades KV VRAM
    //    for +GPU dense layers via TieredHostMirror + S1/HEA, while FullGpu NEVER spills KV.
    let dense_large_kv = plan_universal_placement(
        Some(&dense_lay),
        &UniversalPlanRequest {
            free_vram_mib: 3754.0,
            gpu_usable: true,
            free_ram_mib: Some(24_000.0),
            num_ctx: 65_536,
            kv_cache_type: "f16",
            has_ref_extensions: true,
            vision_enabled: false,
            ..Default::default()
        },
    )
    .unwrap();
    let dense_forced_gpukv = plan_universal_placement(
        Some(&dense_lay),
        &UniversalPlanRequest {
            free_vram_mib: 3754.0,
            gpu_usable: true,
            free_ram_mib: Some(24_000.0),
            num_ctx: 65_536,
            kv_cache_type: "f16",
            kv_offload: Some(true),
            has_ref_extensions: true,
            vision_enabled: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(dense_large_kv.mode, PlacementMode::PartialGpu);
    assert_eq!(
        dense_large_kv.kv_placement,
        zwaan_core::planner::KvPlacement::TieredHostMirror
    );
    assert!(!dense_large_kv.kv_offload);
    assert!(dense_large_kv.use_libauto_policy);
    assert!(
        dense_large_kv.n_gpu_layers >= dense_forced_gpukv.n_gpu_layers + 2,
        "expected tiered KV to unlock >=2 extra GPU dense layers ({} vs {})",
        dense_large_kv.n_gpu_layers,
        dense_forced_gpukv.n_gpu_layers
    );

    // Full-GPU fit MUST NEVER spill KV to host just to force heterogeneity.
    let dense_full = plan_universal_placement(
        Some(&dense_lay),
        &UniversalPlanRequest {
            free_vram_mib: 16_384.0,
            gpu_usable: true,
            free_ram_mib: Some(24_000.0),
            num_ctx: 65_536,
            kv_cache_type: "f16",
            has_ref_extensions: true,
            vision_enabled: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(dense_full.mode, PlacementMode::FullGpu);
    assert_eq!(
        dense_full.kv_placement,
        zwaan_core::planner::KvPlacement::Gpu
    );
    assert!(dense_full.kv_offload);
}

#[test]
fn auto_memory_config_resolves_once_before_backend_argv_and_rejects_impossible_ram() {
    use zwaan_core::command::plan_llama_server_launch;
    use zwaan_core::config::{ZwaanConfig, AUTO_NUM_CTX};
    use zwaan_core::error::ZwaanError;
    use zwaan_core::telemetry::GpuTelemetry;

    let dir = TempDir::new().unwrap();
    let model = dir.path().join("tiny-context.gguf");
    let write_model = |context_length| {
        write_gguf(
            &model,
            &[
                ("general.architecture", KvVal::Str("llama")),
                ("llama.block_count", KvVal::U32(5)),
                ("llama.embedding_length", KvVal::U32(64)),
                ("llama.context_length", KvVal::U32(context_length)),
                ("llama.attention.head_count", KvVal::U32(8)),
                ("llama.attention.head_count_kv", KvVal::U32(4)),
                ("llama.attention.key_length", KvVal::U32(8)),
                ("llama.attention.value_length", KvVal::U32(8)),
            ],
            &[
                ("token_embd.weight", &[64, 2048], 0, 0),
                ("blk.0.attn_q.weight", &[64, 64], 0, 524288),
            ],
            1_185_376,
        );
    };
    write_model(128);

    let cfg = ZwaanConfig {
        llama_server_model: Some(model.to_string_lossy().into_owned()),
        num_ctx: AUTO_NUM_CTX,
        kv_cache_type: "auto".into(),
        device_mode: "cpu".into(),
        lora_auto_discover: false,
        ..Default::default()
    };
    let gpu = GpuTelemetry::cpu_only();
    let plan = plan_llama_server_launch(&cfg, &gpu, Some(2048.0), None).unwrap();
    let effective = plan.effective_memory_config.as_ref().unwrap();
    assert_eq!(effective.num_ctx, 128);
    assert_eq!(effective.kv_cache_type, "f16");
    assert_eq!(effective.attempted_contexts, [128]);
    for (flag, value) in [("-c", "128"), ("-ctk", "f16"), ("-ctv", "f16")] {
        assert!(plan.argv.windows(2).any(|pair| pair == [flag, value]));
    }

    write_model(32768);
    let reduced = plan_llama_server_launch(&cfg, &gpu, Some(520.0), None).unwrap();
    let e = reduced.effective_memory_config.unwrap();
    assert!(e.num_ctx < 32768 && e.num_ctx >= 512);
    assert_eq!(e.kv_cache_type, "f16");
    assert_eq!(e.attempted_contexts.last(), Some(&e.num_ctx));
    assert!(e.attempted_contexts.windows(2).all(|w| w[0] > w[1]));
    assert!(matches!(
        plan_llama_server_launch(&cfg, &gpu, Some(256.0), None),
        Err(ZwaanError::MemoryBudget(_))
    ));

    let explicit = ZwaanConfig {
        num_ctx: 32768,
        ..cfg.clone()
    };
    assert!(matches!(
        plan_llama_server_launch(&explicit, &gpu, Some(520.0), None),
        Err(ZwaanError::MemoryBudget(_))
    ));
    let legacy = ZwaanConfig {
        num_ctx: 128,
        kv_cache_type: "q4_0".into(),
        ..cfg
    };
    let legacy = plan_llama_server_launch(&legacy, &gpu, Some(2048.0), None).unwrap();
    assert!(legacy.effective_memory_config.is_none());
    assert!(legacy.argv.windows(2).any(|pair| pair == ["-ctk", "q4_0"]));

    // Oversized known-architecture GGUF (valid attention topology, ~60 GiB sparse tensor)
    // must be rejected with typed MemoryBudget before backend launch.
    let huge = dir.path().join("huge-known-llama.gguf");
    write_gguf(
        &huge,
        &[
            ("general.architecture", KvVal::Str("llama")),
            ("llama.block_count", KvVal::U32(80)),
            ("llama.embedding_length", KvVal::U32(8192)),
            ("llama.context_length", KvVal::U32(32768)),
            ("llama.attention.head_count", KvVal::U32(64)),
            ("llama.attention.head_count_kv", KvVal::U32(8)),
            ("llama.attention.key_length", KvVal::U32(128)),
            ("llama.attention.value_length", KvVal::U32(128)),
        ],
        &[
            ("token_embd.weight", &[8192, 128_000], 1, 0),
            ("blk.0.attn_q.weight", &[8192, 3_800_000], 1, 2_097_152_000),
        ],
        65_000_000_000,
    );
    let huge_cfg = ZwaanConfig {
        llama_server_model: Some(huge.to_string_lossy().into_owned()),
        num_ctx: AUTO_NUM_CTX,
        kv_cache_type: "auto".into(),
        device_mode: "cpu".into(),
        lora_auto_discover: false,
        ..Default::default()
    };
    let huge_err = plan_llama_server_launch(&huge_cfg, &gpu, Some(24_576.0), None).unwrap_err();
    assert!(
        matches!(huge_err, ZwaanError::MemoryBudget(_)),
        "expected MemoryBudget refusal, got {huge_err:?}"
    );
}
