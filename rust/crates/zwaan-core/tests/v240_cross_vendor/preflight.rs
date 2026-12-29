use std::fs;

use tempfile::TempDir;
use zwaan_core::command::plan_llama_server_launch;
use zwaan_core::config::ZwaanConfig;
use zwaan_core::gguf::inspect_gguf_layout;
use zwaan_core::hw_discovery::GpuBackendKind;
use zwaan_core::planner::{plan_universal_placement, UniversalPlanRequest};
use zwaan_core::telemetry::GpuTelemetry;

use super::fixture::build_qwen4_sharded_fixture;
#[cfg(target_os = "linux")]
use super::fixture::{write_gguf, KvVal};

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
