use super::*;
use tempfile::TempDir;

#[test]
fn auto_memory_settings_are_opt_in_and_round_trip() {
    let legacy: ZwaanConfig = serde_json::from_str("{}").unwrap();
    assert!(!legacy.uses_auto_memory_config());
    assert_eq!(legacy.num_ctx, DEFAULT_NUM_CTX);
    assert_eq!(legacy.kv_cache_type, "q4_0");
    let explicit: ZwaanConfig =
        serde_json::from_str(r#"{"num_ctx":0,"kv_cache_type":"f32"}"#).unwrap();
    assert!(!explicit.uses_auto_memory_config());
    assert_eq!(serde_json::to_value(&explicit).unwrap()["num_ctx"], 0);

    let mut automatic: ZwaanConfig =
        serde_json::from_str(r#"{"num_ctx":"auto","kv_cache_type":"auto"}"#).unwrap();
    automatic.validate().unwrap();
    assert!(automatic.uses_auto_memory_config());
    assert_eq!(serde_json::to_value(&automatic).unwrap()["num_ctx"], "auto");
    assert_eq!(parse_num_ctx("auto"), Ok(AUTO_NUM_CTX));
    assert_eq!(parse_num_ctx("512"), Ok(512));
    assert!(parse_num_ctx("4294967295").is_err());
    automatic
        .apply_env_lookup(|key| (key == "ZWAAN_NUM_CTX").then(|| "256".to_string()))
        .unwrap();
    assert_eq!(automatic.num_ctx, 256);
    assert_eq!(automatic.kv_cache_type, "auto");
    assert_eq!(automatic.engine_mode, "inprocess");
    assert_eq!(automatic.engine_backend, "native");
}

#[test]
fn upgrades_v1_config_and_saves_atomically() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("config.json");
    fs::write(
        &path,
        r#"{"llama_server_model":"/tmp/m.gguf","num_ctx":32768,"kv_cache_type":"q4_0","p3_min_tokens":"auto","studio_port":8090,"sync_claude":false}"#,
    )
    .unwrap();

    let cfg = ZwaanConfig::load_or_default(&path).unwrap();
    assert_eq!(cfg.num_ctx, 32768);
    assert_eq!(cfg.vram_profile, "balanced");
    assert_eq!(
        cfg.p3_min_tokens
            .as_ref()
            .and_then(AutoOrU32::as_env_string)
            .as_deref(),
        Some("auto")
    );

    cfg.save_atomic(&path).unwrap();
    let reloaded = ZwaanConfig::load_or_default(&path).unwrap();
    assert_eq!(reloaded.schema_version, CONFIG_SCHEMA_VERSION);
    assert!(reloaded.kv_cache_type_explicit);
    assert_eq!(reloaded.effective_native_kv_cache_type(), "q4_0");

    // Absent kv_cache_type in legacy config stays schema-compatible while native defaults to f16.
    let absent_path = dir.path().join("legacy_absent_kv.json");
    fs::write(
        &absent_path,
        r#"{"engine_mode":"inprocess","engine_backend":"native"}"#,
    )
    .unwrap();
    let absent_cfg = ZwaanConfig::load_or_default(&absent_path).unwrap();
    assert!(!absent_cfg.kv_cache_type_explicit);
    assert_eq!(absent_cfg.kv_cache_type, "q4_0");
    assert_eq!(absent_cfg.effective_native_kv_cache_type(), "f16");

    // Saving a config whose kv_cache_type was absent must NOT turn legacy q4_0 into an explicit opt-in.
    let saved_default_path = dir.path().join("saved_default.json");
    ZwaanConfig::default()
        .save_atomic(&saved_default_path)
        .unwrap();
    let reloaded_default = ZwaanConfig::load_or_default(&saved_default_path).unwrap();
    assert!(!reloaded_default.kv_cache_type_explicit);
    assert_eq!(reloaded_default.effective_native_kv_cache_type(), "f16");

    // Env override marks kv_cache_type explicit so intentional experimental opt-in is preserved.
    let mut env_cfg = ZwaanConfig::default();
    assert_eq!(env_cfg.effective_native_kv_cache_type(), "f16");
    env_cfg
        .apply_env_lookup(|k| (k == "ZWAAN_KV_CACHE_TYPE").then(|| "q4_0".into()))
        .unwrap();
    assert!(env_cfg.kv_cache_type_explicit);
    assert_eq!(env_cfg.effective_native_kv_cache_type(), "q4_0");

    assert!(crate::engine::KvDtype::parse_strict("invalid_kv").is_err());
    assert_eq!(
        crate::engine::KvDtype::parse_strict("q4_0"),
        Ok(crate::engine::KvDtype::Q4_0)
    );
}

#[test]
fn rejects_unsafe_remote_bind_and_bad_inputs() {
    let mut cfg = ZwaanConfig {
        host: "0.0.0.0".into(),
        ..Default::default()
    };
    assert!(cfg.validate().is_err());

    cfg.allow_remote = true;
    cfg.api_token = Some("short".into());
    assert!(cfg.validate().is_err());

    cfg.api_token = Some("a_strong_secret_token_123456".into());
    assert!(cfg.validate().is_ok());

    cfg.kv_cache_type = "q3_k".into();
    assert!(cfg.validate().is_err());

    assert!(validate_safe_path_str("-evil-flag", "model", true).is_err());
    assert!(validate_safe_path_str("/tmp/../etc/passwd", "model", true).is_err());
    assert!(validate_safe_path_str("/tmp/bad\0path", "model", true).is_err());

    // Transport vs engine implementation orthogonality (zero silent fallback).
    let nat_sub = ZwaanConfig {
        engine_mode: "subprocess".into(),
        engine_backend: "native".into(),
        ..Default::default()
    };
    assert!(nat_sub.validate().is_err());

    let nat_inp = ZwaanConfig {
        engine_mode: "inprocess".into(),
        engine_backend: "native".into(),
        ..Default::default()
    };
    assert!(nat_inp.validate().is_ok());

    let nat_cands = crate::engine::ffi::candidate_library_paths_for(
        crate::engine::EngineImplementation::Native,
        None,
    );
    assert!(
        nat_cands.iter().all(|p| {
            let s = p.to_string_lossy();
            !s.contains("libargus_engine.so") && !s.contains("libzwaan_engine.so")
        }),
        "Native candidate search must NEVER fall back to reference engine libraries: {nat_cands:?}"
    );
}

#[test]
fn env_overrides_precedence_and_validation() {
    let mut cfg = ZwaanConfig {
        num_ctx: 16384,
        kv_cache_type: "q8_0".into(),
        ..Default::default()
    };
    assert!(!cfg.cuda_graph_ext);
    assert_eq!(cfg.decode_profile, 0);

    let env = std::collections::HashMap::from([
        ("ZWAAN_NUM_CTX", "32768"),
        ("ZWAAN_UBATCH_SIZE", "256"),
        ("ZWAAN_VOC_DIR", "/tmp/voc"),
        ("ZWAAN_CUDA_GRAPH_EXT", "off"),
        ("ZWAAN_DECODE_PROFILE", "2"),
        ("ZWAAN_P3_UNREPACK_THREADS", "4"),
        ("ZWAAN_P3_COALESCE", "false"),
        ("ZWAAN_DYNAMIC_K_POLICY", "balanced"),
    ]);
    cfg.apply_env_lookup(|k| env.get(k).map(|v| (*v).to_string()))
        .unwrap();
    assert_eq!(cfg.num_ctx, 32768);
    assert_eq!(cfg.kv_cache_type, "q8_0");
    assert_eq!(cfg.ubatch_size, Some(256));
    assert_eq!(cfg.voc_dir.as_deref(), Some("/tmp/voc"));
    assert!(!cfg.cuda_graph_ext);
    assert_eq!(cfg.decode_profile, 2);
    assert_eq!(cfg.p3_unrepack_threads, Some(4));
    assert_eq!(cfg.p3_coalesce, Some(false));
    assert_eq!(cfg.dynamic_k_policy.as_deref(), Some("balanced"));

    let mut bad = ZwaanConfig::default();
    assert!(bad
        .apply_env_lookup(|k| (k == "ZWAAN_DECODE_PROFILE").then(|| "9".into()))
        .is_err());
    let mut bad2 = ZwaanConfig::default();
    assert!(bad2
        .apply_env_lookup(|k| (k == "ZWAAN_DYNAMIC_K_POLICY").then(|| "turbo".into()))
        .is_err());
    let mut bad3 = ZwaanConfig::default();
    assert!(bad3
        .apply_env_lookup(|k| (k == "ZWAAN_UBATCH_SIZE").then(|| "8".into()))
        .is_err());
    let mut bad4 = ZwaanConfig::default();
    assert!(bad4
        .apply_env_lookup(|k| (k == "ZWAAN_CUDA_GRAPH_EXT").then(|| "maybe".into()))
        .is_err());

    // Legacy ARGUS_* env vars are ignored in Z5.1; canonical ZWAAN_* applies cleanly.
    let mut zcfg = ZwaanConfig::default();
    let zenv = std::collections::HashMap::from([
        ("ZWAAN_PORT", "9090"),
        ("ARGUS_PORT", "8099"),
        ("ZWAAN_NUM_CTX", "8192"),
        ("ARGUS_NUM_CTX", "16384"),
        ("ARGUS_VRAM_PROFILE", "decode"),
    ]);
    zcfg.apply_env_lookup(|k| zenv.get(k).map(|v| (*v).to_string()))
        .unwrap();
    assert_eq!(zcfg.port, 9090);
    assert_eq!(zcfg.num_ctx, 8192);
    assert_eq!(zcfg.vram_profile, DEFAULT_VRAM_PROFILE);

    let home_tmp = TempDir::new().unwrap();
    let hstr = home_tmp.path().to_string_lossy().to_string();
    #[cfg(not(windows))]
    {
        assert_eq!(
            resolve_runtime_dir_with(|k| (k == "HOME").then(|| hstr.clone())),
            home_tmp.path().join(".config").join("zwaan")
        );
        fs::create_dir_all(home_tmp.path().join(".argus_runtime")).unwrap();
        assert_eq!(
            resolve_runtime_dir_with(|k| (k == "HOME").then(|| hstr.clone())),
            home_tmp.path().join(".argus_runtime")
        );
        fs::create_dir_all(home_tmp.path().join(".config/zwaan")).unwrap();
        assert_eq!(
            resolve_runtime_dir_with(|k| (k == "HOME").then(|| hstr.clone())),
            home_tmp.path().join(".config").join("zwaan")
        );
    }
    #[cfg(windows)]
    {
        assert_eq!(
            resolve_runtime_dir_with(|k| (k == "LOCALAPPDATA").then(|| hstr.clone())),
            home_tmp.path().join("zwaan")
        );
        assert_eq!(
            resolve_runtime_dir_with(|k| (k == "USERPROFILE").then(|| hstr.clone())),
            home_tmp.path().join("zwaan")
        );
    }
}
