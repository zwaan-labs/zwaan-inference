use std::path::{Path, PathBuf};

use serde::Serialize;
use zwaan_core::calibration::{
    build_calibration_key_for_config, resolve_calibration_store_path, CalibrationStore,
};
use zwaan_core::command::{
    default_ref_llama_server, inspect_binary_backends, resolve_llama_server_binary,
};
use zwaan_core::config::ZwaanConfig;
use zwaan_core::engine::ffi::candidate_library_paths_for;
use zwaan_core::engine::EngineImplementation;
use zwaan_core::gguf::inspect_gguf_layout;
use zwaan_core::hw_discovery::{discover_hardware_profile, HardwareProfile};
use zwaan_core::lora::verify_lora_compatibility;
use zwaan_core::telemetry::collect_host_telemetry;

fn discover_native_engine_backends(lib_path: &Path) -> Vec<String> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("ZWAAN_BACKEND_DIR") {
        for seg in std::env::split_paths(&env_dir) {
            if seg.is_dir() && !dirs.contains(&seg) {
                dirs.push(seg);
            }
        }
    }
    if let Some(parent) = lib_path.parent() {
        if parent.is_dir() {
            let p = parent.to_path_buf();
            if !dirs.contains(&p) {
                dirs.push(p);
            }
            if let Some(root) = parent.parent().and_then(|p| p.parent()) {
                let cuda_dir = root.join("zwaan_cuda").join("_lib");
                if cuda_dir.is_dir() && !dirs.contains(&cuda_dir) {
                    dirs.push(cuda_dir);
                }
            }
        }
    }
    let mut backends = Vec::new();
    for d in dirs {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let tag = if name == "ggml-cuda.dll" || name.starts_with("libggml-cuda.so") {
                Some("cuda")
            } else if name == "ggml-cpu.dll" || name.starts_with("libggml-cpu.so") {
                Some("cpu")
            } else if name == "ggml-vulkan.dll" || name.starts_with("libggml-vulkan.so") {
                Some("vulkan")
            } else if name == "ggml-hip.dll" || name.starts_with("libggml-hip.so") {
                Some("rocm")
            } else {
                None
            };
            if let Some(t) = tag {
                if !backends.iter().any(|b: &String| b == t) {
                    backends.push(t.to_string());
                }
            }
        }
    }
    backends.sort();
    backends
}

fn find_native_engine_library() -> Option<PathBuf> {
    candidate_library_paths_for(EngineImplementation::Native, None)
        .into_iter()
        .find(|p| p.components().count() > 1 && p.is_file())
}

#[derive(Debug, Serialize)]
pub struct DoctorCheck {
    pub name: String,
    pub status: String, // "ok" | "warn" | "fail"
    pub detail: String,
}

#[derive(Debug, Serialize)]
pub struct DoctorReport {
    pub ok: bool,
    pub checks: Vec<DoctorCheck>,
    pub telemetry: zwaan_core::telemetry::HostTelemetry,
    pub hardware_profile: HardwareProfile,
}

pub fn run_doctor(
    cfg_path: &Path,
    explicit_model: Option<&Path>,
    repo_root: Option<&Path>,
    allow_wake: bool,
) -> DoctorReport {
    let mut checks = Vec::new();
    let mut all_ok = true;

    // 1. Config check
    let cfg = match ZwaanConfig::load_or_default(cfg_path) {
        Ok(c) => {
            checks.push(DoctorCheck {
                name: "config".into(),
                status: "ok".into(),
                detail: format!(
                    "schema v{}, host={}:{}, device={}, profile={}, kv={}, tuning={}, quality={}",
                    c.schema_version,
                    c.host,
                    c.port,
                    c.device_mode,
                    c.vram_profile,
                    c.kv_cache_type,
                    c.tuning_mode,
                    c.quality_mode
                ),
            });
            Some(c)
        }
        Err(e) => {
            all_ok = false;
            checks.push(DoctorCheck {
                name: "config".into(),
                status: "fail".into(),
                detail: e.to_string(),
            });
            None
        }
    };

    // 2. Universal HardwareProfile + HostTelemetry (D3cold-safe by default!)
    let hw = discover_hardware_profile(allow_wake);
    let tel = collect_host_telemetry(allow_wake);

    checks.push(DoctorCheck {
        name: "cpu_topology".into(),
        status: if hw.cpu.isa.supports_cpu_repack() {
            "ok"
        } else {
            "warn"
        }
        .into(),
        detail: format!(
            "{} | {}P/{}T (smt={}, hybrid_pe={}, numa={}) | L1d={}K L2={}K L3={}K | ISA={} | rec_t={}/{}",
            hw.cpu.model_name,
            hw.cpu.physical_cores,
            hw.cpu.logical_cores,
            hw.cpu.smt_enabled,
            hw.cpu.is_hybrid_pe,
            hw.cpu.numa_nodes,
            hw.cpu.caches.l1d_kib,
            hw.cpu.caches.l2_kib,
            hw.cpu.caches.l3_kib,
            hw.cpu.isa.summary_tag(),
            hw.cpu.recommended_decode_threads,
            hw.cpu.recommended_batch_threads,
        ),
    });

    checks.push(DoctorCheck {
        name: "memory_psi".into(),
        status: if hw.system.ram_available_mib >= 4096.0 {
            "ok"
        } else {
            "warn"
        }
        .into(),
        detail: if cfg!(windows) {
            format!(
                "RAM {:.1}/{:.1} GiB avail | swap=unsupported (Windows commit limit != swap) | PSI=unsupported (Linux-only) | desktop={}",
                hw.system.ram_available_mib / 1024.0,
                hw.system.ram_total_mib / 1024.0,
                hw.system.desktop_session,
            )
        } else {
            format!(
                "RAM {:.1}/{:.1} GiB avail | Swap {:.0}/{:.0} MiB used | PSI some10={:?} full10={:?} | desktop={}",
                hw.system.ram_available_mib / 1024.0,
                hw.system.ram_total_mib / 1024.0,
                hw.system.swap_used_mib,
                hw.system.swap_total_mib,
                hw.system.psi_some_avg10,
                hw.system.psi_full_avg10,
                hw.system.desktop_session,
            )
        },
    });

    if hw.gpus.is_empty() {
        checks.push(DoctorCheck {
            name: "gpu".into(),
            status: "warn".into(),
            detail: format!(
                "no GPUs detected (primary_backend={:?}, telemetry_source={}, allow_wake={})",
                hw.primary_backend, tel.gpu.source, allow_wake
            ),
        });
    } else {
        for g in &hw.gpus {
            let pcie = if g.pcie_max_width > 0 {
                format!(
                    "PCIe max={:.1}GT/sx{} (~{:.1} GB/s), cur={:.1}GT/sx{}",
                    g.pcie_max_speed_gts,
                    g.pcie_max_width,
                    g.pcie_max_bw_gbs,
                    g.pcie_current_speed_gts,
                    g.pcie_current_width
                )
            } else {
                "PCIe n/a".into()
            };
            let vram = if g.total_vram_mib > 0.0 {
                format!("{:.0}/{:.0} MiB", g.used_vram_mib, g.total_vram_mib)
            } else {
                "n/a".into()
            };
            let temp = g
                .temperature_c
                .map(|t| format!(" {t}C"))
                .unwrap_or_default();
            let d3cold_note = if cfg!(windows) {
                " d3cold_guard=unavailable_on_windows"
            } else {
                ""
            };
            checks.push(DoctorCheck {
                name: format!("gpu:{}", g.index),
                status: if g.usable || g.runtime_status == "suspended" {
                    "ok"
                } else {
                    "warn"
                }
                .into(),
                detail: format!(
                    "{} {} ({:?}, usable={}, uma={}, backends={:?}, status={}, telemetry_source={}) VRAM={} {pcie}{temp}{d3cold_note}",
                    g.vendor_name,
                    g.name,
                    g.backend,
                    g.usable,
                    g.is_unified_memory,
                    g.supported_backends,
                    g.runtime_status,
                    tel.gpu.source,
                    vram
                ),
            });
        }
    }

    // 3. Native engine & optional legacy reference backend binary check
    let native_lib = find_native_engine_library();
    let native_backends = native_lib
        .as_deref()
        .map(discover_native_engine_backends)
        .unwrap_or_default();
    let native_found = native_lib.is_some();
    let selected_native = cfg
        .as_ref()
        .map(|c| c.engine_backend == "native")
        .unwrap_or(false);
    let explicit_bin = cfg.as_ref().and_then(|c| c.llama_server_bin.as_deref());
    let bin = resolve_llama_server_binary(explicit_bin, repo_root);
    let bin_path = Path::new(&bin);
    let expected_argus = default_ref_llama_server(repo_root);
    let has_bin = bin_path.is_file()
        || std::process::Command::new(&bin)
            .arg("--version")
            .output()
            .is_ok();
    let bin_info = inspect_binary_backends(bin_path, expected_argus.as_deref());

    if native_found {
        let lib_disp = native_lib.as_ref().unwrap().display();
        checks.push(DoctorCheck {
            name: "native_engine".into(),
            status: "ok".into(),
            detail: format!(
                "{lib_disp} (found=true, active={}, backends={native_backends:?}, zero_libllama=true)",
                if selected_native || !has_bin { "selected" } else { "available" }
            ),
        });
    } else if selected_native {
        all_ok = false;
        checks.push(DoctorCheck {
            name: "native_engine".into(),
            status: "fail".into(),
            detail: "engine_backend=native selected, but native engine library not found".into(),
        });
    }

    let legacy_required = explicit_bin.is_some() || (!native_found && !selected_native);
    let legacy_status = if has_bin {
        "ok"
    } else if legacy_required {
        all_ok = false;
        "fail"
    } else {
        "ok"
    };
    let legacy_detail = if has_bin {
        format!(
            "{bin} (found=true, backends={:?}, libargus={}, lazy_mode={})",
            bin_info.compiled_backends, bin_info.has_ref_extensions, bin_info.supports_lazy_mode
        )
    } else if !legacy_required {
        format!(
            "{bin} not installed (optional legacy reference backend; not required in native-only mode)"
        )
    } else {
        format!(
            "{bin} (found=false, backends={:?}, libargus={}, lazy_mode={})",
            bin_info.compiled_backends, bin_info.has_ref_extensions, bin_info.supports_lazy_mode
        )
    };
    checks.push(DoctorCheck {
        name: "backend_binary".into(),
        status: legacy_status.into(),
        detail: legacy_detail,
    });

    // 4. Model capabilities, CalibrationStore, & LoRA compatibility check
    let model_path = explicit_model.map(|p| p.to_path_buf()).or_else(|| {
        cfg.as_ref()
            .and_then(|c| c.llama_server_model.as_deref())
            .map(std::path::PathBuf::from)
    });
    if let Some(mp) = model_path {
        match inspect_gguf_layout(&mp, false) {
            Ok(layout) => {
                let c = &layout.capabilities;
                let rs_mib = c.recurrent.state_bytes_per_seq as f64 / 1_048_576.0;
                checks.push(DoctorCheck {
                    name: "model".into(),
                    status: "ok".into(),
                    detail: format!(
                        "{} | class={} arch={} kind={:?} conf={:?} | L={} (attn={} swa={} rec={} moe={}) | rs={:.1}MiB | quants={}",
                        mp.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
                        c.architecture_class_label(),
                        layout.architecture,
                        c.model_kind,
                        c.detection_confidence,
                        layout.block_count,
                        c.attention.full_attn_layers,
                        c.attention.swa_layers,
                        c.recurrent.recurrent_layers,
                        c.experts.routed_moe_layers,
                        rs_mib,
                        c.quants.signature(),
                    ),
                });

                if let Some(ref cfg_ref) = cfg {
                    if let Some(store_path) = resolve_calibration_store_path(cfg_ref) {
                        let store = CalibrationStore::load_with_recovery(&store_path);
                        let vis = cfg_ref.vision_enabled && cfg_ref.mmproj.is_some();
                        let key = build_calibration_key_for_config(
                            cfg_ref, &hw, &mp, &layout, bin_path, vis, 0.0,
                        );
                        let hit = store.lookup(&key);
                        let detail = match hit {
                            Some(e) => format!(
                                "HIT ({}) mode={} decode={:?} tok/s noise_limited={} ({} total entries at {})",
                                key.canonical_id(),
                                e.tuning_mode,
                                e.measured_decode_tok_s,
                                e.noise_limited,
                                store.entries.len(),
                                store_path.display()
                            ),
                            None => format!(
                                "MISS -> Safe analytical fallback ({} entries in {})",
                                store.entries.len(),
                                store_path.display()
                            ),
                        };
                        checks.push(DoctorCheck {
                            name: "calibration".into(),
                            status: "ok".into(),
                            detail,
                        });
                    }
                    if let Some(ref scales) = cfg_ref.lora_scales {
                        for entry in scales {
                            let (lp, scale) = entry.as_pair();
                            let ver = verify_lora_compatibility(Path::new(lp), &mp);
                            if !ver.compatible {
                                all_ok = false;
                            }
                            checks.push(DoctorCheck {
                                name: format!("lora:{lp}"),
                                status: if ver.compatible { "ok" } else { "fail" }.into(),
                                detail: format!("scale={scale} ({})", ver.reason),
                            });
                        }
                    }
                }
            }
            Err(e) => {
                all_ok = false;
                checks.push(DoctorCheck {
                    name: "model".into(),
                    status: "fail".into(),
                    detail: format!("{}: {e}", mp.display()),
                });
            }
        }
    } else {
        checks.push(DoctorCheck {
            name: "model".into(),
            status: "warn".into(),
            detail: "no model configured yet (pass --model or configure config.json)".into(),
        });
    }

    DoctorReport {
        ok: all_ok,
        checks,
        telemetry: tel,
        hardware_profile: hw,
    }
}
