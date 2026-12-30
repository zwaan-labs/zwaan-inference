use super::*;

fn sample_hw() -> AutotuneHardwareFingerprint {
    AutotuneHardwareFingerprint {
        os: "linux".to_string(),
        arch: "x86_64".to_string(),
        physical_cores: 4,
        logical_cores: 8,
        ram_total_bucket_gib: 32,
        power_profile: "ac_perf".to_string(),
        gpus: vec![
            AutotuneGpuKey {
                backend: "cuda".to_string(),
                vendor_id: "0x10de".to_string(),
                device_id: "0x25a0".to_string(),
                sm_or_gfx_arch: "8.6".to_string(),
                sm_count: 20,
                vram_total_bucket_mib: 4096,
                is_unified_memory: false,
                pcie_eff_gts: 8.0,
                pcie_eff_width: 4,
            },
            AutotuneGpuKey {
                backend: "vulkan".to_string(),
                vendor_id: "0x8086".to_string(),
                device_id: "0x9a49".to_string(),
                sm_or_gfx_arch: "gen12".to_string(),
                sm_count: 0,
                vram_total_bucket_mib: 0,
                is_unified_memory: true,
                pcie_eff_gts: 0.0,
                pcie_eff_width: 0,
            },
        ],
        ..AutotuneHardwareFingerprint::default()
    }
}

#[test]
fn sha256_known_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn fingerprint_order_invariant_and_power_separated() {
    let hw1 = sample_hw();
    let mut hw2 = hw1.clone();
    hw2.gpus.swap(0, 1);
    assert_eq!(
        compute_hw_fingerprint_sha256(&hw1),
        compute_hw_fingerprint_sha256(&hw2)
    );
    hw2.power_profile = "battery".to_string();
    assert_ne!(
        compute_hw_fingerprint_sha256(&hw1),
        compute_hw_fingerprint_sha256(&hw2)
    );
}

#[test]
fn budgets_thermal_gates_and_guardrails_match_z10b26() {
    assert_eq!(
        budget_for_tier(AutotuneTier::T0MicroProbe, 0).max_wall_ms,
        250.0
    );
    assert_eq!(budget_for_tier(AutotuneTier::T1Quick, 0).max_candidates, 6);
    assert_eq!(budget_for_tier(AutotuneTier::T2Deep, 0).max_candidates, 16);

    assert!(thermal_can_start_tune(&AutotuneThermalSample {
        cpu_temp_c: 60.0,
        gpu_temp_c: 55.0,
        gpu_throttle_flag: false,
        gpu_clock_drop_frac: 0.0,
    }));
    assert!(!thermal_can_start_tune(&AutotuneThermalSample {
        cpu_temp_c: 75.0,
        gpu_temp_c: 55.0,
        gpu_throttle_flag: false,
        gpu_clock_drop_frac: 0.0,
    }));
    assert!(!thermal_can_start_tune(&AutotuneThermalSample {
        cpu_temp_c: 60.0,
        gpu_temp_c: 72.0,
        gpu_throttle_flag: false,
        gpu_clock_drop_frac: 0.0,
    }));
    assert!(thermal_sample_tainted(&AutotuneThermalSample {
        cpu_temp_c: 92.0,
        gpu_temp_c: 60.0,
        gpu_throttle_flag: false,
        gpu_clock_drop_frac: 0.0,
    }));
    assert!(thermal_sample_tainted(&AutotuneThermalSample {
        cpu_temp_c: 60.0,
        gpu_temp_c: 60.0,
        gpu_throttle_flag: false,
        gpu_clock_drop_frac: 0.15,
    }));

    assert_eq!(autotune_min_win_pct(0.01, true), 3.0);
    assert_eq!(autotune_min_win_pct(0.01, false), 6.0);
    assert_eq!(autotune_min_win_pct(0.04, true), 8.0);

    let mut q0 = AutotuneQualityMetrics {
        risk_class: QualityRiskClass::Class0Scheduling,
        nan_inf_count: 0,
        max_abs: 0.0,
        cosine_min: 1.0,
        kl_mean: 0.0,
        top1_match: 1.0,
        top5_overlap: 5.0,
        ppl_delta_pct: 0.0,
        has_ppl: false,
        needle_ok: true,
    };
    assert!(evaluate_quality_guardrail(&q0).is_ok());
    q0.max_abs = 1e-6;
    assert!(evaluate_quality_guardrail(&q0).is_err());

    let q1 = AutotuneQualityMetrics {
        risk_class: QualityRiskClass::Class1GraphLaunch,
        nan_inf_count: 0,
        max_abs: 1e-3,
        cosine_min: 0.99995,
        kl_mean: 0.0005,
        top1_match: 0.995,
        top5_overlap: 4.95,
        ppl_delta_pct: 0.0,
        has_ppl: false,
        needle_ok: true,
    };
    assert!(evaluate_quality_guardrail(&q1).is_ok());

    let mut q2 = AutotuneQualityMetrics {
        risk_class: QualityRiskClass::Class2PrecisionCodec,
        nan_inf_count: 0,
        max_abs: 0.1,
        cosine_min: 0.996,
        kl_mean: 0.01,
        top1_match: 0.92,
        top5_overlap: 4.5,
        ppl_delta_pct: 2.0,
        has_ppl: true,
        needle_ok: true,
    };
    assert!(evaluate_quality_guardrail(&q2).is_ok());
    q2.ppl_delta_pct = 74.8;
    assert!(evaluate_quality_guardrail(&q2).is_err());
}

#[test]
fn atomic_cache_lifecycle_and_quarantine() {
    let dir = std::env::temp_dir().join(format!(
        "zwaan_at_rs_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let hw1 = sample_hw();
    let mut hw2 = hw1.clone();
    hw2.power_profile = "battery".to_string();

    let compat = AutotuneRuntimeCompat {
        zwaan_version: "0.1.0-beta.5".to_string(),
        abi_version: 1,
        abi_symbols_sha256: "abc".to_string(),
        ggml_commit_sha: "1579b02".to_string(),
        cpu_plugin_variant: "icelake".to_string(),
        openmp_enabled: false,
        gpu_backend: "cuda".to_string(),
        gpu_driver_version: "620.85.02".to_string(),
        gpu_runtime_version: "13.5.79".to_string(),
        compiler_crt_tag: "gcc-16.2".to_string(),
    };
    let wl = AutotuneWorkloadKey {
        model_digest: "deadbeef".to_string(),
        arch_family: "gemma4_moe".to_string(),
        ..AutotuneWorkloadKey::default()
    };
    let def_k = AutotuneSelectedKnobs {
        decode_threads: 4,
        batch_threads: 4,
        threadpool_poll: 5,
        pin_decode_p_cores: true,
        prefill_chunk_tokens: 256,
        graph_opt: false,
        op_offload_margin: 0.06,
    };
    let mut prof = AutotuneProfile::from_parts(
        compute_profile_key_sha256(&hw1, &compat, &wl),
        compute_hw_fingerprint_sha256(&hw1),
        1000,
        2000,
        &compat,
        &AutotuneSelectedKnobs {
            decode_threads: 4,
            batch_threads: 6,
            threadpool_poll: 5,
            pin_decode_p_cores: true,
            prefill_chunk_tokens: 512,
            graph_opt: false,
            op_offload_margin: 0.08,
        },
    );
    prof.thermal_verified = true;
    prof.baseline_tok_s = 30.0;
    prof.winner_tok_s = 33.0;
    prof.delta_pct = 10.0;
    prof.quality_passed = true;

    save_autotune_profile_atomic(&dir, &prof).expect("atomic save");

    let hit = load_autotune_profile_decision(
        &dir,
        &hw1,
        &compat,
        &wl,
        def_k,
        &AutotuneKnobOverrides::default(),
        1500,
        &[],
    );
    assert_eq!(hit.status, AutotuneStatus::CachedProfile);
    assert_eq!(hit.knobs.batch_threads, 6);

    let ov = AutotuneKnobOverrides {
        batch_threads: Some(2),
        ..AutotuneKnobOverrides::default()
    };
    let ov_hit = load_autotune_profile_decision(&dir, &hw1, &compat, &wl, def_k, &ov, 1500, &[]);
    assert_eq!(ov_hit.status, AutotuneStatus::CachedProfile);
    assert_eq!(ov_hit.knobs.batch_threads, 2);

    let exp_miss = load_autotune_profile_decision(
        &dir,
        &hw1,
        &compat,
        &wl,
        def_k,
        &AutotuneKnobOverrides::default(),
        2500,
        &[],
    );
    assert_eq!(exp_miss.status, AutotuneStatus::AnalyticalFallback);
    assert_eq!(exp_miss.fallback_reason, "profile_ttl_expired");

    let drift_miss = load_autotune_profile_decision(
        &dir,
        &hw1,
        &compat,
        &wl,
        def_k,
        &AutotuneKnobOverrides::default(),
        1500,
        &[22.0, 21.5, 20.0],
    );
    assert_eq!(drift_miss.status, AutotuneStatus::AnalyticalFallback);
    assert_eq!(drift_miss.fallback_reason, "drift_revalidation_needed");

    let mut compat_drv = compat.clone();
    compat_drv.gpu_driver_version = "630.00.00".to_string();
    let drv_miss = load_autotune_profile_decision(
        &dir,
        &hw1,
        &compat_drv,
        &wl,
        def_k,
        &AutotuneKnobOverrides::default(),
        1500,
        &[],
    );
    assert_eq!(drv_miss.status, AutotuneStatus::AnalyticalFallback);

    let bad_key = compute_profile_key_sha256(&hw2, &compat, &wl);
    let bad_path = dir.join(format!("{bad_key}.json"));
    fs::write(&bad_path, "{corrupt").expect("write corrupt");
    let q_res = load_autotune_profile_decision(
        &dir,
        &hw2,
        &compat,
        &wl,
        def_k,
        &AutotuneKnobOverrides::default(),
        1500,
        &[],
    );
    assert_eq!(q_res.status, AutotuneStatus::AnalyticalFallback);
    assert!(dir.join(format!("{bad_key}.json.bad")).exists());
    assert!(!bad_path.exists());

    let _ = fs::remove_dir_all(&dir);
}
