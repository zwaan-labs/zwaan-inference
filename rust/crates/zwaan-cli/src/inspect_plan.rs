use std::path::{Path, PathBuf};

use serde_json::json;
use zwaan_core::command::plan_llama_server_launch;
use zwaan_core::config::{P3BuffersSetting, ZwaanConfig};
use zwaan_core::gguf::inspect_gguf_layout;
use zwaan_core::lora::verify_lora_compatibility;
use zwaan_core::npz::inspect_npz_metadata;
use zwaan_core::telemetry::{collect_host_telemetry, read_ram_metrics, GpuTelemetry};
use zwaan_core::vram_planner::{plan_vram_budget, VramPlanRequest};

pub fn run_inspect(path: &Path, shapes: bool, base_model: Option<&Path>, as_json: bool) -> i32 {
    let is_npz = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("npz"))
        .unwrap_or(false);
    if is_npz {
        match inspect_npz_metadata(path) {
            Ok(entries) => {
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&entries).unwrap());
                } else {
                    for e in entries {
                        println!(
                            "{} (method={}, bytes={}, descr={:?}, shape={:?})",
                            e.name, e.compression_method, e.uncompressed_size, e.descr, e.shape
                        );
                    }
                }
                0
            }
            Err(e) => {
                eprintln!("NPZ inceleme hatası: {e}");
                1
            }
        }
    } else {
        match inspect_gguf_layout(path, shapes) {
            Ok(layout) => {
                let lora_compat = base_model.map(|bp| verify_lora_compatibility(path, bp));
                if as_json {
                    let mut val = serde_json::to_value(&layout).unwrap();
                    if let Some(lc) = lora_compat {
                        val.as_object_mut().unwrap().insert(
                            "lora_compatibility".into(),
                            json!({ "compatible": lc.compatible, "reason": lc.reason }),
                        );
                    }
                    println!("{}", serde_json::to_string_pretty(&val).unwrap());
                } else {
                    let c = &layout.capabilities;
                    let rs_mib = c.recurrent.state_bytes_per_seq as f64 / 1_048_576.0;
                    println!("Model: {}", path.display());
                    println!(
                        "Class: {} | Arch: {} | Kind: {:?} | Confidence: {:?}",
                        c.architecture_class_label(),
                        layout.architecture,
                        c.model_kind,
                        c.detection_confidence
                    );
                    println!(
                        "Layers: {} (full_attn={}, swa={}, recurrent={}, moe={}) | TiedEmbd: {}",
                        layout.block_count,
                        c.attention.full_attn_layers,
                        c.attention.swa_layers,
                        c.recurrent.recurrent_layers,
                        c.experts.routed_moe_layers,
                        !layout.has_output_weight
                    );
                    println!(
                        "Weights: non-MoE={:.1} MiB | MoE={:.1} MiB | PLE={:.1} MiB | MTP={:.1}+{:.1} MiB | P3 arena={:.1} MiB | Recurrent state={:.2} MiB | Shards={}",
                        layout.gpu_non_moe_mib,
                        layout.moe_total_mib,
                        layout.ple_mib,
                        layout.mtp_non_moe_mib,
                        layout.mtp_moe_mib,
                        layout.p3_arena_mib,
                        rs_mib,
                        layout.shard_count.max(1)
                    );
                    println!(
                        "Quants: {} (dense_repack={:.2}, moe_repack={:.2}, embedding_only={}, projector={})",
                        c.quants.signature(),
                        c.quants.dense_repackable_ratio(false),
                        c.quants.moe_exps.repackable_ratio(false),
                        c.embedding.is_embedding_only,
                        c.vision.is_projector_file
                    );
                    if let Some(lc) = lora_compat {
                        println!("LoRA uyumluluk: {} ({})", lc.compatible, lc.reason);
                    }
                }
                0
            }
            Err(e) => {
                eprintln!("GGUF inceleme hatası: {e}");
                1
            }
        }
    }
}

pub struct PlanArgs {
    pub model: Option<PathBuf>,
    pub vram_profile: Option<String>,
    pub vram_reserve_mib: Option<f64>,
    pub p3_buffers: Option<u8>,
    pub free_vram_mib: Option<f64>,
    pub free_ram_mib: Option<f64>,
    pub num_ctx: Option<u32>,
    pub kv_cache_type: Option<String>,
    pub load_mode: Option<String>,
    pub lazy_mode: Option<String>,
    pub no_host: Option<bool>,
    pub device: Option<String>,
    pub gpu_device: Option<String>,
    pub adaptive_mtp: bool,
    pub ngl: Option<i32>,
    pub no_vision: bool,
    pub tuning_mode: Option<String>,
    pub quality_mode: Option<String>,
    pub adaptive: bool,
    pub probe_ddr: bool,
    pub pcie_h2d_gbs: Option<f64>,
    pub target_decode_tok_s: Option<f64>,
    pub as_json: bool,
}

fn run_adaptive_plan(
    cfg: &ZwaanConfig,
    model_path: &Path,
    kv_explicit: bool,
    args: &PlanArgs,
) -> i32 {
    use zwaan_core::hw_discovery::{
        detect_storage_rotational, discover_hardware_profile, probe_ddr_bandwidth,
    };
    use zwaan_core::planner::adaptive::{
        plan_adaptive_execution, AdaptiveHwSnapshot, AdaptivePlanRequest, PcieBandwidthSample,
    };

    let layout = match inspect_gguf_layout(model_path, false) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("GGUF inceleme hatası: {e}");
            return 1;
        }
    };
    let force_cpu = cfg.device_mode.eq_ignore_ascii_case("cpu");
    let mut hw = discover_hardware_profile(!force_cpu);
    let explicit_backend =
        zwaan_core::hw_discovery::GpuBackendKind::parse_device_mode(&cfg.device_mode);
    if force_cpu {
        hw.gpus.clear();
    }
    let gpu_device_hint = cfg
        .gpu_device
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let target_idx = if force_cpu {
        None
    } else if let Some(hint) = gpu_device_hint {
        let norm_hint = zwaan_core::hw_discovery::providers::normalize_pci_bus_id(hint);
        let found = hw
            .gpus
            .iter()
            .find(|g| {
                g.uuid
                    .as_deref()
                    .is_some_and(|u| u.eq_ignore_ascii_case(hint))
                    || zwaan_core::hw_discovery::providers::normalize_pci_bus_id(&g.bus_id)
                        == norm_hint
            })
            .map(|g| g.index);
        if found.is_none() {
            eprintln!("Adaptif plan hatası: requested --gpu-device '{hint}' did not match any discovered GPU.");
            return 1;
        }
        found
    } else if let Some(b) =
        explicit_backend.filter(|&k| k != zwaan_core::hw_discovery::GpuBackendKind::CpuOnly)
    {
        hw.gpu_for_backend(b).map(|g| g.index)
    } else {
        hw.primary_gpu().map(|g| g.index)
    };
    if let Some(fv) = args.free_vram_mib {
        if let Some(idx) = target_idx {
            if let Some(g) = hw.gpus.iter_mut().find(|g| g.index == idx) {
                g.free_vram_mib = fv;
                g.usable = fv > 0.0;
                g.runtime_status = "active".into();
            }
        }
    }
    if let Some(idx) = target_idx {
        if let Some(sel) = hw.gpus.iter().find(|g| g.index == idx).cloned() {
            if explicit_backend != Some(zwaan_core::hw_discovery::GpuBackendKind::CpuOnly)
                && (explicit_backend.is_some() || cfg.gpu_device.is_some())
                && sel.runtime_status == "suspended"
            {
                eprintln!(
                    "Adaptif plan hatası: requested GPU '{}' is suspended (D3cold) with no live VRAM telemetry; wake the GPU or pass --free-vram-mib.",
                    sel.bus_id
                );
                return 1;
            }
            hw.gpus = vec![sel];
        }
    } else if let Some(b) =
        explicit_backend.filter(|&k| k != zwaan_core::hw_discovery::GpuBackendKind::CpuOnly)
    {
        if hw
            .gpus
            .iter()
            .any(|g| g.backend == b && g.runtime_status == "suspended")
        {
            eprintln!(
                "Adaptif plan hatası: requested backend '{}' GPU is suspended (D3cold) with no live VRAM telemetry; wake the GPU or pass --free-vram-mib.",
                b.as_str()
            );
            return 1;
        }
        hw.gpus.clear();
    }
    if let Some(fr) = args.free_ram_mib {
        hw.system.ram_available_mib = fr;
    }
    let ddr_curve = args.probe_ddr.then(|| {
        probe_ddr_bandwidth(
            &hw.cpu,
            (hw.system.ram_available_mib > 0.0).then_some(hw.system.ram_available_mib),
        )
    });
    let pcie_sample = args.pcie_h2d_gbs.map(|h2d| PcieBandwidthSample {
        h2d_pinned_gbs: h2d,
        d2h_pinned_gbs: h2d,
        h2d_pageable_gbs: h2d * 0.55,
        d2h_pageable_gbs: h2d * 0.55,
        measured: true,
    });
    let rotational = detect_storage_rotational(model_path);
    let snap = match AdaptiveHwSnapshot::from_profile(
        &hw,
        ddr_curve.as_ref(),
        pcie_sample.as_ref(),
        None,
        rotational,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Donanım modeli hatası: {e}");
            return 1;
        }
    };
    let is_native = cfg.engine_backend.eq_ignore_ascii_case("native");
    let auto_context = cfg.num_ctx == zwaan_core::config::AUTO_NUM_CTX;
    let auto_kv = cfg.kv_cache_type.eq_ignore_ascii_case("auto");
    let eff_kv = if auto_kv {
        "auto".to_string()
    } else if !kv_explicit && is_native {
        cfg.effective_native_kv_cache_type().to_string()
    } else {
        cfg.kv_cache_type.clone()
    };
    let req = AdaptivePlanRequest {
        n_ctx: if auto_context { 0 } else { cfg.num_ctx },
        n_seq_max: 1,
        kv_type: eff_kv.clone(),
        kv_type_explicit: kv_explicit,
        allow_experimental_kv: kv_explicit && eff_kv.eq_ignore_ascii_case("q4_0"),
        vram_reserve_bytes: cfg
            .vram_reserve_mib
            .map(|m| (m.max(0.0) * 1_048_576.0).round() as u64),
        target_decode_tok_s: args.target_decode_tok_s.or(Some(40.0)),
        cpu_only_requested: force_cpu,
        native_engine: is_native,
        auto_context,
        auto_kv,
        quality_mode: cfg.quality_mode.clone(),
        flash_attn: cfg.flash_attn.clone(),
        explicit_n_gpu_layers: cfg.n_gpu_layers,
        kv_offload: cfg.kv_offload.resolve_explicit(),
        ..Default::default()
    };
    match plan_adaptive_execution(&layout, &snap, &req) {
        Ok(rep) => {
            if args.as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "adaptive": rep,
                        "ddr_curve": ddr_curve,
                    }))
                    .unwrap()
                );
            } else {
                println!("Z5 Adaptif Plan: {}", rep.explain_summary);
                println!("Güven düzeyi: {}", rep.confidence);
                if let Some(ref c) = ddr_curve {
                    println!(
                        "DDR Eğrisi: peak={:.2} GB/s (@{} thr), single={:.2} GB/s (ratio={:.2}x), ws={:.1} MiB",
                        c.peak_gbs, c.optimal_threads, c.single_thread_gbs, c.mt_over_st_ratio, c.working_set_mib
                    );
                }
                if let Some(ref sel) = rep.selected {
                    println!(
                        "Seçilen: {} | VRAM={:.1} MiB | RAM={:.1} MiB | HotCache={:.1} MiB | pp={:.1} t/s | dec={:.2} t/s ({:.2} ms/tok)",
                        sel.strategy.as_str(),
                        sel.est_vram_required_bytes as f64 / 1_048_576.0,
                        sel.est_ram_required_bytes as f64 / 1_048_576.0,
                        sel.hot_expert_cache_bytes as f64 / 1_048_576.0,
                        sel.cost.prefill_tok_s,
                        sel.cost.decode_tok_s,
                        sel.cost.decode_ms_per_tok,
                    );
                    println!("  Gerekçe: {}", sel.rationale);
                }
                if let Some(ref exp) = rep.explainability {
                    println!(
                        "{}",
                        zwaan_core::planner::candidates::format_explainability_line(exp)
                    );
                }
                for rej in &rep.rejected {
                    println!(
                        "  Reddedilen [{}]: {}",
                        rej.strategy.as_str(),
                        rej.rejection_reasons.join("; ")
                    );
                }
            }
            if rep.selected.is_some() {
                0
            } else {
                2
            }
        }
        Err(e) => {
            eprintln!("Adaptif plan hatası: {e}");
            1
        }
    }
}

pub fn run_plan(cfg_path: &Path, repo_root: Option<&Path>, args: PlanArgs) -> i32 {
    let mut cfg = match ZwaanConfig::load_or_default(cfg_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Config hatası: {e}");
            return 1;
        }
    };
    if let Err(e) = cfg.apply_env_overrides() {
        eprintln!("Env config hatası: {e}");
        return 1;
    }
    if let Some(ref m) = args.model {
        cfg.mmproj = zwaan_core::model_registry::match_mmproj_for_model(m);
        cfg.llama_server_model = Some(m.to_string_lossy().into_owned());
    }
    if let Some(ref p) = args.vram_profile {
        cfg.vram_profile = p.clone();
    }
    if let Some(r) = args.vram_reserve_mib {
        cfg.vram_reserve_mib = Some(r);
    }
    if let Some(b) = args.p3_buffers {
        cfg.p3_buffers = P3BuffersSetting::Num(b);
    }
    if let Some(c) = args.num_ctx {
        cfg.num_ctx = c;
    }
    let mut kv_explicit = cfg.kv_cache_type_explicit;
    if let Some(kv) = args.kv_cache_type.clone() {
        cfg.kv_cache_type = kv;
        kv_explicit = true;
    }
    if let Some(ref lm) = args.load_mode {
        cfg.load_mode = Some(lm.clone());
    }
    if let Some(ref lz) = args.lazy_mode {
        cfg.lazy_mode = Some(lz.clone());
    }
    if let Some(nh) = args.no_host {
        cfg.no_host = Some(nh);
    }
    if let Some(ref dev) = args.device {
        cfg.device_mode = dev.clone();
    }
    if let Some(ref gd) = args.gpu_device {
        cfg.gpu_device = Some(gd.clone());
    }
    if args.adaptive_mtp {
        cfg.adaptive_mtp = true;
    }
    if let Some(n) = args.ngl {
        cfg.n_gpu_layers = Some(n);
    }
    if args.no_vision {
        cfg.vision_enabled = false;
    }
    if let Some(ref tm) = args.tuning_mode {
        cfg.tuning_mode = tm.clone();
    }
    if let Some(ref qm) = args.quality_mode {
        cfg.quality_mode = qm.clone();
    }

    let Some(model_str) = cfg.llama_server_model.clone() else {
        eprintln!("Plan için --model veya config.json içinde llama_server_model gerekli.");
        return 1;
    };
    if args.adaptive {
        return run_adaptive_plan(&cfg, Path::new(&model_str), kv_explicit, &args);
    }

    let gpu = if let Some(fv) = args.free_vram_mib {
        let sim_backend =
            zwaan_core::hw_discovery::GpuBackendKind::parse_device_mode(&cfg.device_mode)
                .unwrap_or(zwaan_core::hw_discovery::GpuBackendKind::Cuda);
        GpuTelemetry::simulated(fv, sim_backend, false)
    } else {
        let allow_wake = !cfg.device_mode.eq_ignore_ascii_case("cpu");
        collect_host_telemetry(allow_wake).gpu
    };
    let ram_mib = args
        .free_ram_mib
        .or_else(|| read_ram_metrics().map(|r| r.available_mib));

    let explicit_subprocess = cfg.engine_mode.eq_ignore_ascii_case("subprocess")
        || cfg.engine_backend.eq_ignore_ascii_case("reference");
    if !explicit_subprocess {
        match zwaan_core::planner::plan_native_placement(&cfg, &gpu, ram_mib, Path::new(&model_str))
        {
            Ok(np) => {
                if args.as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "budget": np.budget_plan,
                            "native_plan": np,
                            "placement": np.placement,
                            "summary": np.summary,
                        }))
                        .unwrap()
                    );
                } else {
                    let pl = &np.placement;
                    println!(
                        "Profil: {} | Calibrated: false | Özet: {}",
                        np.budget_plan.profile, np.summary
                    );
                    println!(
                        "Mod: {:?} ({}|{}) | ngl={}/{} | VRAM idle={:.1} MiB, peak={:.1} MiB, kalan={:.1} MiB | RS={:.1} MiB",
                        pl.mode,
                        pl.architecture_class,
                        pl.memory_regime.as_str(),
                        pl.n_gpu_layers,
                        pl.total_layers,
                        pl.estimated_idle_vram_mib,
                        pl.estimated_peak_prefill_vram_mib,
                        pl.remaining_idle_vram_mib,
                        pl.recurrent_state_mib,
                    );
                    println!(
                        "Detay: ncmoe={:?}, kv_offload={}, p3_buf={}, load_mode={:?}, lazy_mode={:?}, no_host={}",
                        pl.n_cpu_moe,
                        pl.kv_offload,
                        pl.p3_buffers,
                        pl.load_mode,
                        pl.lazy_mode,
                        pl.no_host,
                    );
                    if !pl.reason.is_empty() {
                        println!("  Gerekçe: {}", pl.reason);
                    }
                    if let Some(ref exp) = np.explainability {
                        println!(
                            "{}",
                            zwaan_core::planner::candidates::format_explainability_line(exp)
                        );
                        if pl.mode == zwaan_core::planner::PlacementMode::PartialGpu {
                            for alt in exp
                                .rejected_candidates
                                .iter()
                                .filter(|c| c.placement == "full_gpu")
                                .take(3)
                            {
                                println!(
                                    "  Alternatif [full_gpu]: ctx={} kv={} policy_eligible={} vram={:.1} MiB ({})",
                                    alt.ctx,
                                    alt.kv_type,
                                    alt.policy_eligible,
                                    alt.estimated_vram_required_bytes as f64 / 1_048_576.0,
                                    alt.reasons.join("; ")
                                );
                            }
                        }
                    }
                }
                return 0;
            }
            Err(e) => {
                eprintln!("Plan hatası: {e}");
                return 1;
            }
        }
    }

    let launch = plan_llama_server_launch(&cfg, &gpu, ram_mib, repo_root);
    let budget = if cfg.uses_auto_memory_config() {
        match &launch {
            Ok(lp) => lp.budget_plan.clone().ok_or_else(|| {
                zwaan_core::error::ZwaanError::Validation(
                    "auto plan did not produce a budget".into(),
                )
            }),
            Err(e) => {
                eprintln!("Plan hatası: {e}");
                return 1;
            }
        }
    } else {
        plan_vram_budget(
            Path::new(&model_str),
            &VramPlanRequest {
                free_vram_mib: gpu.free_mib,
                free_ram_mib: ram_mib,
                num_ctx: cfg.num_ctx,
                kv_cache_type: if cfg.engine_backend.eq_ignore_ascii_case("native") {
                    cfg.effective_native_kv_cache_type()
                } else {
                    cfg.kv_cache_type.as_str()
                },
                profile: &cfg.vram_profile,
                vram_reserve_mib: cfg.vram_reserve_mib,
                kv_offload: cfg.kv_offload.resolve_explicit(),
                prefer_p3_prefill: true,
                extra_vram_mib: 0.0,
                explicit_p3_buffers: cfg.p3_buffers.explicit(),
                explicit_load_mode: cfg.load_mode.as_deref(),
                explicit_no_host: cfg.no_host,
                cpu_supports_repack: None,
            },
        )
    };
    match (budget, launch) {
        (Ok(bp), Ok(lp)) => {
            if args.as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "budget": bp,
                        "launch": lp,
                    }))
                    .unwrap()
                );
            } else {
                println!(
                    "Profil: {} | Calibrated: {} | Özet: {}",
                    bp.profile, lp.calibrated, lp.summary
                );
                if let Some(ref pl) = lp.placement {
                    println!(
                        "Mod: {:?} ({}|{}) | ngl={}/{} | VRAM idle={:.1} MiB, peak={:.1} MiB, kalan={:.1} MiB | RS={:.1} MiB",
                        pl.mode,
                        pl.architecture_class,
                        pl.memory_regime.as_str(),
                        pl.n_gpu_layers,
                        pl.total_layers,
                        pl.estimated_idle_vram_mib,
                        pl.estimated_peak_prefill_vram_mib,
                        pl.remaining_idle_vram_mib,
                        pl.recurrent_state_mib,
                    );
                    println!(
                        "Detay: ncmoe={:?}, kv_offload={}, p3_buf={}, load_mode={:?}, lazy_mode={:?}, mtp={:?}, no_host={}, no_mmproj_offload={}",
                        pl.n_cpu_moe,
                        pl.kv_offload,
                        pl.p3_buffers,
                        pl.load_mode,
                        pl.lazy_mode,
                        pl.mtp_placement,
                        pl.no_host,
                        pl.no_mmproj_offload,
                    );
                    if !pl.reason.is_empty() {
                        println!("  Gerekçe: {}", pl.reason);
                    }
                }
            }
            0
        }
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("Plan hatası: {e}");
            1
        }
    }
}
