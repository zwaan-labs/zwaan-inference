//! Dense, Hybrid-Recurrent, Pure-SSM, Embedding, CPU-only, and Unknown-Upstream policies.

use crate::gguf::GgufLayout;

use super::candidates::DenseMemoryGeometry;
use super::{
    cuda_runtime_and_compute_mib, kv_bytes_per_elem, resolve_avail_ram, resolve_lazy_mode,
    resolve_reserve_mib, resolve_simd, round1, BackendExecutionCaps, KvPlacement, MemoryRegime,
    MmprojPlacement, MtpPlacement, PlacementMode, PlacementPlan, RecurrentStatePlacement,
    UniversalPlanRequest, CPU_REPACK_MIN_FREE_RAM_MIB, MID_VRAM_REGIME_THRESHOLD_MIB,
    MMPROJ_RUNTIME_OVERHEAD_MIB,
};

pub(crate) fn effective_mmproj_vram(req: &UniversalPlanRequest<'_>) -> f64 {
    if req.vision_enabled && req.mmproj_size_mib > 0.0 {
        req.mmproj_size_mib + MMPROJ_RUNTIME_OVERHEAD_MIB
    } else {
        0.0
    }
}

pub(crate) fn decide_mmproj_gate(
    req: &UniversalPlanRequest<'_>,
    available_surplus_vram_mib: f64,
    cpu_only: bool,
) -> (MmprojPlacement, bool, f64) {
    if !req.vision_enabled || req.mmproj_size_mib <= 0.0 {
        return (MmprojPlacement::Disabled, false, 0.0);
    }
    if cpu_only {
        return (MmprojPlacement::CpuFallback, true, 0.0);
    }
    if let Some(explicit_no_offload) = req.explicit_no_mmproj_offload {
        return if explicit_no_offload {
            (MmprojPlacement::CpuFallback, true, 0.0)
        } else {
            (MmprojPlacement::Gpu, false, effective_mmproj_vram(req))
        };
    }
    let need = effective_mmproj_vram(req);
    if need <= available_surplus_vram_mib {
        (MmprojPlacement::Gpu, false, need)
    } else {
        (MmprojPlacement::CpuFallback, true, 0.0)
    }
}

fn resolve_dense_load_mode(
    layout: Option<&GgufLayout>,
    host_weights_mib: f64,
    req: &UniversalPlanRequest<'_>,
) -> (Option<String>, bool, &'static str) {
    let (simd_ok, is_neon_only) = resolve_simd(req);
    let repack_ratio = layout
        .map(|l| l.capabilities.quants.dense_repackable_ratio(is_neon_only))
        .unwrap_or(0.0);
    let repack_eligible = simd_ok && repack_ratio >= 0.70;
    let avail_ram = resolve_avail_ram(req);
    let ram_ok = avail_ram
        .map(|r| (r - host_weights_mib) >= CPU_REPACK_MIN_FREE_RAM_MIB)
        .unwrap_or(false);

    match req.explicit_load_mode {
        Some(m) if m != "auto" => {
            let nh = req
                .explicit_no_host
                .unwrap_or(m == "none" && repack_eligible);
            (Some(m.to_string()), nh, "explicit_load_mode")
        }
        _ if req.allow_dense_repack_in_safe
            && repack_eligible
            && ram_ok
            && req.profile != "coexist"
            && host_weights_mib > 64.0 =>
        {
            (
                Some("none".into()),
                req.explicit_no_host.unwrap_or(true),
                "dense_cpu_repack",
            )
        }
        _ => (
            Some("mmap".into()),
            req.explicit_no_host.unwrap_or(false),
            "mmap",
        ),
    }
}

pub fn plan_cpu_only(layout: Option<&GgufLayout>, req: &UniversalPlanRequest<'_>) -> PlacementPlan {
    let caps = layout.map(|l| &l.capabilities);
    let total_layers = layout.map(|l| l.block_count).unwrap_or(0);
    let total_mib = caps
        .map(|c| c.total_weight_mib)
        .or_else(|| layout.map(|l| l.non_moe_mib + l.moe_total_mib))
        .unwrap_or(0.0);
    let bpe = kv_bytes_per_elem(req.kv_cache_type);
    let kv_mib = caps
        .map(|c| c.kv_cache_mib(req.num_ctx, bpe))
        .unwrap_or(0.0);
    let rec_mib = caps
        .map(|c| c.recurrent_state_mib(req.n_seq_max))
        .unwrap_or(0.0);
    let has_attn = caps.map(|c| c.has_attention()).unwrap_or(true);
    let has_rec = caps.map(|c| c.has_recurrent()).unwrap_or(false);
    let (load_mode, no_host, lm_reason) = resolve_dense_load_mode(layout, total_mib, req);
    let (mmproj_placement, no_mmproj_offload, _) = decide_mmproj_gate(req, 0.0, true);
    let avail_ram = resolve_avail_ram(req);
    let lazy_mode = resolve_lazy_mode(layout, avail_ram, total_mib, req.explicit_lazy_mode);
    let mtp_placement = if req.mtp_requested && layout.is_some_and(|l| l.has_mtp) {
        MtpPlacement::CpuOnly
    } else {
        MtpPlacement::Disabled
    };

    PlacementPlan {
        mode: PlacementMode::CpuOnly,
        memory_regime: MemoryRegime::R0CpuOnly,
        architecture_class: caps
            .map(|c| c.architecture_class_label())
            .unwrap_or_else(|| "Unknown".into()),
        profile: req.profile.to_string(),
        n_gpu_layers: 0,
        total_layers,
        use_upstream_fit: false,
        fit_target_mib: None,
        n_cpu_moe: None,
        emit_cpu_moe_flag: false,
        gpu_moe_layers: 0,
        total_moe_layers: layout.map(|l| l.moe_layers_mib.len()).unwrap_or(0),
        tensor_overrides: Vec::new(),
        kv_placement: if has_attn {
            KvPlacement::Cpu
        } else {
            KvPlacement::NotApplicable
        },
        kv_offload: true,
        recurrent_state_placement: if has_rec {
            RecurrentStatePlacement::Cpu
        } else {
            RecurrentStatePlacement::NotApplicable
        },
        rs_gpu_opt: has_rec.then_some(false),
        mmproj_placement,
        no_mmproj_offload,
        mtp_placement,
        p3_enabled: false,
        p3_buffers: 0,
        p3_chunk_mib: None,
        use_libauto_policy: false,
        embeddings_only: caps.map(|c| c.embedding.is_embedding_only).unwrap_or(false),
        default_pooling: caps
            .filter(|c| c.embedding.is_embedding_only)
            .map(|c| c.embedding.default_pooling.clone()),
        load_mode,
        lazy_mode,
        no_host,
        vram_reserve_mib: 0.0,
        kv_cache_mib: round1(kv_mib),
        recurrent_state_mib: round1(rec_mib),
        base_vram_mib: 0.0,
        persistent_vram_mib: 0.0,
        transient_p3_vram_mib: 0.0,
        estimated_idle_vram_mib: 0.0,
        estimated_peak_prefill_vram_mib: 0.0,
        remaining_idle_vram_mib: round1(req.free_vram_mib),
        remaining_prefill_vram_mib: round1(req.free_vram_mib),
        host_weights_mib: round1(total_mib),
        resource_budget: Default::default(),
        reason: format!("cpu_only,ngl=0,{lm_reason}"),
    }
}

pub fn plan_unknown_upstream(
    layout: Option<&GgufLayout>,
    req: &UniversalPlanRequest<'_>,
) -> PlacementPlan {
    let reserve = resolve_reserve_mib(req);
    let total_layers = layout.map(|l| l.block_count).unwrap_or(0);
    let (mmproj_placement, no_mmproj_offload, mmproj_used) =
        decide_mmproj_gate(req, (req.free_vram_mib * 0.25).max(0.0), false);
    let regime = if req.is_unified_memory {
        MemoryRegime::R4UnifiedUma
    } else if req.free_vram_mib >= MID_VRAM_REGIME_THRESHOLD_MIB {
        MemoryRegime::R2MidHighPartial
    } else {
        MemoryRegime::R1ConstrainedDiscrete
    };

    PlacementPlan {
        mode: PlacementMode::UnknownUpstreamFit,
        memory_regime: regime,
        architecture_class: "Unknown-Upstream".into(),
        profile: req.profile.to_string(),
        n_gpu_layers: -1,
        total_layers,
        use_upstream_fit: true,
        fit_target_mib: Some(reserve.round().max(256.0) as u32),
        n_cpu_moe: None,
        emit_cpu_moe_flag: false,
        gpu_moe_layers: 0,
        total_moe_layers: 0,
        tensor_overrides: Vec::new(),
        kv_placement: KvPlacement::Gpu,
        kv_offload: true,
        recurrent_state_placement: RecurrentStatePlacement::NotApplicable,
        rs_gpu_opt: None,
        mmproj_placement,
        no_mmproj_offload,
        mtp_placement: MtpPlacement::Disabled,
        p3_enabled: false,
        p3_buffers: 0,
        p3_chunk_mib: None,
        use_libauto_policy: false,
        embeddings_only: false,
        default_pooling: None,
        load_mode: Some("mmap".into()),
        lazy_mode: req.explicit_lazy_mode.map(str::to_string),
        no_host: false,
        vram_reserve_mib: round1(reserve),
        kv_cache_mib: 0.0,
        recurrent_state_mib: 0.0,
        base_vram_mib: round1(mmproj_used),
        persistent_vram_mib: round1(mmproj_used),
        transient_p3_vram_mib: 0.0,
        estimated_idle_vram_mib: round1(mmproj_used),
        estimated_peak_prefill_vram_mib: round1(mmproj_used),
        remaining_idle_vram_mib: round1(req.free_vram_mib - mmproj_used),
        remaining_prefill_vram_mib: round1(req.free_vram_mib - mmproj_used),
        host_weights_mib: 0.0,
        resource_budget: Default::default(),
        reason: format!(
            "unknown_arch_upstream_fit,target_mib={}",
            reserve.round() as u32
        ),
    }
}

pub fn plan_embedding(
    layout: &GgufLayout,
    req: &UniversalPlanRequest<'_>,
    force_cpu: bool,
) -> PlacementPlan {
    if force_cpu {
        return plan_cpu_only(Some(layout), req);
    }
    let caps = &layout.capabilities;
    let reserve = resolve_reserve_mib(req);
    let runtime_mib = 180.0;
    let needed_vram = caps.total_weight_mib + runtime_mib + reserve + req.extra_vram_mib.max(0.0);
    let pooling = if caps.embedding.default_pooling == "none" {
        "mean".to_string()
    } else {
        caps.embedding.default_pooling.clone()
    };

    if needed_vram <= req.free_vram_mib {
        let idle = caps.total_weight_mib + runtime_mib + req.extra_vram_mib.max(0.0);
        let regime = if req.is_unified_memory {
            MemoryRegime::R4UnifiedUma
        } else {
            MemoryRegime::R3HighFullFit
        };
        PlacementPlan {
            mode: PlacementMode::FullGpu,
            memory_regime: regime,
            architecture_class: "Embedding".into(),
            profile: req.profile.to_string(),
            n_gpu_layers: (layout.block_count as i32) + 1,
            total_layers: layout.block_count,
            use_upstream_fit: false,
            fit_target_mib: None,
            n_cpu_moe: None,
            emit_cpu_moe_flag: false,
            gpu_moe_layers: 0,
            total_moe_layers: 0,
            tensor_overrides: Vec::new(),
            kv_placement: KvPlacement::NotApplicable,
            kv_offload: true,
            recurrent_state_placement: RecurrentStatePlacement::NotApplicable,
            rs_gpu_opt: None,
            mmproj_placement: MmprojPlacement::Disabled,
            no_mmproj_offload: false,
            mtp_placement: MtpPlacement::Disabled,
            p3_enabled: false,
            p3_buffers: 0,
            p3_chunk_mib: None,
            use_libauto_policy: false,
            embeddings_only: true,
            default_pooling: Some(pooling),
            load_mode: Some("mmap".into()),
            lazy_mode: None,
            no_host: false,
            vram_reserve_mib: round1(reserve),
            kv_cache_mib: 0.0,
            recurrent_state_mib: 0.0,
            base_vram_mib: round1(idle),
            persistent_vram_mib: round1(idle),
            transient_p3_vram_mib: 0.0,
            estimated_idle_vram_mib: round1(idle),
            estimated_peak_prefill_vram_mib: round1(idle),
            remaining_idle_vram_mib: round1(req.free_vram_mib - idle),
            remaining_prefill_vram_mib: round1(req.free_vram_mib - idle),
            host_weights_mib: 0.0,
            resource_budget: Default::default(),
            reason: "embedding_full_gpu".into(),
        }
    } else {
        plan_cpu_only(Some(layout), req)
    }
}

/// Dense, Dense+SWA, Hybrid-Recurrent-Dense, and Pure-SSM placement (Full GPU or exact Partial `-ngl k`).
pub fn plan_dense_or_hybrid(layout: &GgufLayout, req: &UniversalPlanRequest<'_>) -> PlacementPlan {
    let caps = &layout.capabilities;
    let exec_caps = BackendExecutionCaps::resolve(
        req.backend_kind,
        req.has_ref_extensions,
        req.is_unified_memory,
    );
    let reserve = resolve_reserve_mib(req);
    let bpe = kv_bytes_per_elem(req.kv_cache_type);
    let has_attn = caps.has_attention();
    let has_rec = caps.has_recurrent();
    let kv_mib = caps.kv_cache_mib(req.num_ctx, bpe);
    let rec_mib = caps.recurrent_state_mib(req.n_seq_max);
    let runtime_mib =
        cuda_runtime_and_compute_mib(req.num_ctx, false, caps.structure.has_loop_layers);
    let geom = DenseMemoryGeometry::from_layout(layout);
    let n_layers = geom.total_layers;
    let lm_head_gpu_mib = geom.lm_head_gpu_mib;
    let all_layers_mib = geom.all_layers_mib;

    let mtp_vram = if req.mtp_requested && layout.has_mtp {
        layout.mtp_non_moe_mib
    } else {
        0.0
    };
    let budget_for_model = (req.free_vram_mib - reserve - req.extra_vram_mib.max(0.0)).max(0.0);

    // 1. Check Full GPU residency first (all layers + lm_head + KV + recurrent state + runtime).
    let full_gpu_need =
        runtime_mib + lm_head_gpu_mib + all_layers_mib + kv_mib + rec_mib + mtp_vram;
    let explicit_ngl = req.explicit_n_gpu_layers;
    let force_full = explicit_ngl.is_some_and(|n| n >= (n_layers as i32));

    if (explicit_ngl.is_none() && full_gpu_need <= budget_for_model) || force_full {
        let surplus = (budget_for_model - full_gpu_need).max(0.0);
        let (mmproj_placement, no_mmproj_offload, mmproj_used) =
            decide_mmproj_gate(req, surplus, false);
        let idle = full_gpu_need + req.extra_vram_mib.max(0.0) + mmproj_used;
        let host_mib = geom.embd_host_mib;
        let avail_ram = resolve_avail_ram(req);
        let lazy_mode =
            resolve_lazy_mode(Some(layout), avail_ram, host_mib, req.explicit_lazy_mode);
        let regime = if req.is_unified_memory {
            MemoryRegime::R4UnifiedUma
        } else {
            MemoryRegime::R3HighFullFit
        };
        return PlacementPlan {
            mode: PlacementMode::FullGpu,
            memory_regime: regime,
            architecture_class: caps.architecture_class_label(),
            profile: req.profile.to_string(),
            n_gpu_layers: (n_layers as i32) + 1,
            total_layers: n_layers,
            use_upstream_fit: false,
            fit_target_mib: None,
            n_cpu_moe: None,
            emit_cpu_moe_flag: false,
            gpu_moe_layers: 0,
            total_moe_layers: 0,
            tensor_overrides: Vec::new(),
            kv_placement: if has_attn {
                KvPlacement::Gpu
            } else {
                KvPlacement::NotApplicable
            },
            kv_offload: true,
            recurrent_state_placement: if has_rec {
                RecurrentStatePlacement::Gpu
            } else {
                RecurrentStatePlacement::NotApplicable
            },
            rs_gpu_opt: has_rec.then_some(true),
            mmproj_placement,
            no_mmproj_offload,
            mtp_placement: if mtp_vram > 0.0 {
                MtpPlacement::FullGpu
            } else {
                MtpPlacement::Disabled
            },
            p3_enabled: false,
            p3_buffers: 0,
            p3_chunk_mib: None,
            use_libauto_policy: false,
            embeddings_only: false,
            default_pooling: None,
            load_mode: Some("mmap".into()),
            lazy_mode,
            no_host: false,
            vram_reserve_mib: round1(reserve),
            kv_cache_mib: round1(kv_mib),
            recurrent_state_mib: round1(rec_mib),
            base_vram_mib: round1(idle),
            persistent_vram_mib: round1(idle),
            transient_p3_vram_mib: 0.0,
            estimated_idle_vram_mib: round1(idle),
            estimated_peak_prefill_vram_mib: round1(idle),
            remaining_idle_vram_mib: round1(req.free_vram_mib - idle),
            remaining_prefill_vram_mib: round1(req.free_vram_mib - idle),
            host_weights_mib: round1(host_mib),
            resource_budget: Default::default(),
            reason: format!(
                "full_gpu,{},ngl={}/{},mmproj={:?}",
                regime.as_str(),
                n_layers + 1,
                n_layers,
                mmproj_placement
            ),
        };
    }

    // 2. Partial GPU offload (`-ngl k`): pack highest-ROI fixed state + lm_head + last `k` layers.
    let rs_on_gpu = has_rec && (runtime_mib + rec_mib + lm_head_gpu_mib <= budget_for_model);
    let rs_vram = if rs_on_gpu { rec_mib } else { 0.0 };

    // On UMA (R4), host-mirror KV is a redundant RAM->RAM copy, so keep kv_offload=true.
    // On discrete GPUs with libargus S1/HEA, evaluate VRAM opportunity cost between holding full
    // allocated `-c` KV in VRAM vs spending that VRAM on dense GPU layers (which are read on 100%
    // of decode tokens) while S1 mirrors hot KV prefix and parallel HEA hides host overflow.
    let mut tiered_kv_for_layers_delta: usize = 0;
    let use_kv_offload = match req.kv_offload {
        Some(ex) => ex,
        None if !has_attn || req.is_unified_memory => true,
        None => {
            let fixed_no_kv = runtime_mib + lm_head_gpu_mib + rs_vram + mtp_vram;
            let fixed_with_gpu_kv = fixed_no_kv + kv_mib;
            let avg_layer_mib = if n_layers > 0 {
                geom.avg_layer_mib()
            } else {
                128.0
            };
            if exec_caps.supports_s1_kv_tier && kv_mib >= 256.0 && explicit_ngl.is_none() {
                let s1_hot_cushion_mib = kv_mib.min(128.0);
                let (k_gpu_kv, w_gpu_kv, _) =
                    geom.pack_tail_layers((budget_for_model - fixed_with_gpu_kv).max(0.0));
                let (k_tiered, w_tiered, _) = geom.pack_tail_layers(
                    (budget_for_model - fixed_no_kv - s1_hot_cushion_mib).max(0.0),
                );
                let delta_l = k_tiered.saturating_sub(k_gpu_kv);
                let delta_w = (w_tiered - w_gpu_kv).max(0.0);
                if delta_l >= 2 && delta_w >= 0.5 * kv_mib {
                    tiered_kv_for_layers_delta = delta_l;
                    false
                } else {
                    fixed_with_gpu_kv + 2.0 * avg_layer_mib <= budget_for_model
                }
            } else {
                kv_mib < 256.0 || (fixed_with_gpu_kv + 2.0 * avg_layer_mib <= budget_for_model)
            }
        }
    };
    let kv_vram = if has_attn && use_kv_offload {
        kv_mib
    } else if has_attn && tiered_kv_for_layers_delta > 0 {
        // Reserve a compact S1 hot-prefix mirror cushion so short prompts still hit 100% GPU KV.
        kv_mib.min(128.0)
    } else {
        0.0
    };

    let fixed_vram = runtime_mib + lm_head_gpu_mib + rs_vram + kv_vram + mtp_vram;
    let layer_budget = (budget_for_model - fixed_vram).max(0.0);

    let (k_layers, layers_vram_mib, cpu_layers_mib) =
        if let Some(ex_k) = explicit_ngl.filter(|&v| v > 0) {
            geom.split_tail_layers(ex_k as usize)
        } else {
            geom.pack_tail_layers(layer_budget)
        };

    if k_layers == 0 && explicit_ngl.is_none() {
        return plan_cpu_only(Some(layout), req);
    }

    let host_layers_mib = cpu_layers_mib + geom.embd_host_mib;
    let used_before_mmproj = fixed_vram + layers_vram_mib;
    let surplus_for_mmproj = (budget_for_model - used_before_mmproj).max(0.0);
    let (mmproj_placement, no_mmproj_offload, mmproj_used) =
        decide_mmproj_gate(req, surplus_for_mmproj, false);

    let (load_mode, no_host, lm_reason) =
        resolve_dense_load_mode(Some(layout), host_layers_mib, req);
    let avail_ram = resolve_avail_ram(req);
    let lazy_mode = resolve_lazy_mode(
        Some(layout),
        avail_ram,
        host_layers_mib,
        req.explicit_lazy_mode,
    );
    let idle = used_before_mmproj + req.extra_vram_mib.max(0.0) + mmproj_used;
    let kv_placement = if !has_attn {
        KvPlacement::NotApplicable
    } else if use_kv_offload {
        KvPlacement::Gpu
    } else if exec_caps.supports_s1_kv_tier {
        KvPlacement::TieredHostMirror
    } else {
        KvPlacement::Cpu
    };
    let use_libauto_policy =
        exec_caps.supports_s1_kv_tier && kv_placement == KvPlacement::TieredHostMirror;
    let regime = if req.is_unified_memory {
        MemoryRegime::R4UnifiedUma
    } else if req.free_vram_mib >= MID_VRAM_REGIME_THRESHOLD_MIB {
        MemoryRegime::R2MidHighPartial
    } else {
        MemoryRegime::R1ConstrainedDiscrete
    };

    PlacementPlan {
        mode: PlacementMode::PartialGpu,
        memory_regime: regime,
        architecture_class: caps.architecture_class_label(),
        profile: req.profile.to_string(),
        n_gpu_layers: k_layers as i32,
        total_layers: n_layers,
        use_upstream_fit: false,
        fit_target_mib: None,
        n_cpu_moe: None,
        emit_cpu_moe_flag: false,
        gpu_moe_layers: 0,
        total_moe_layers: 0,
        tensor_overrides: Vec::new(),
        kv_placement,
        kv_offload: use_kv_offload,
        recurrent_state_placement: if !has_rec {
            RecurrentStatePlacement::NotApplicable
        } else if rs_on_gpu {
            RecurrentStatePlacement::Gpu
        } else {
            RecurrentStatePlacement::Cpu
        },
        rs_gpu_opt: has_rec.then_some(rs_on_gpu),
        mmproj_placement,
        no_mmproj_offload,
        mtp_placement: if mtp_vram > 0.0 {
            MtpPlacement::FullGpu
        } else {
            MtpPlacement::Disabled
        },
        p3_enabled: false,
        p3_buffers: 0,
        p3_chunk_mib: None,
        use_libauto_policy,
        embeddings_only: false,
        default_pooling: None,
        load_mode,
        lazy_mode,
        no_host,
        vram_reserve_mib: round1(reserve),
        kv_cache_mib: round1(kv_mib),
        recurrent_state_mib: round1(rec_mib),
        base_vram_mib: round1(fixed_vram + req.extra_vram_mib.max(0.0) + mmproj_used),
        persistent_vram_mib: round1(idle),
        transient_p3_vram_mib: 0.0,
        estimated_idle_vram_mib: round1(idle),
        estimated_peak_prefill_vram_mib: round1(idle),
        remaining_idle_vram_mib: round1(req.free_vram_mib - idle),
        remaining_prefill_vram_mib: round1(req.free_vram_mib - idle),
        host_weights_mib: round1(host_layers_mib),
        resource_budget: Default::default(),
        reason: if tiered_kv_for_layers_delta > 0 {
            format!(
                "partial_gpu,{},ngl={k_layers}/{n_layers},tiered_kv_for_gpu_layers(+{tiered_kv_for_layers_delta}L),{lm_reason},mmproj={:?}",
                regime.as_str(),
                mmproj_placement
            )
        } else {
            format!(
                "partial_gpu,{},ngl={k_layers}/{n_layers},{lm_reason},mmproj={:?}",
                regime.as_str(),
                mmproj_placement
            )
        },
    }
}
