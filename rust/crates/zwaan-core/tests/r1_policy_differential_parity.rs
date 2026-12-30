//! Differential parity suite between canonical Rust policy (`zwaan-core::policy` +
//! `zwaan-core::adaptive_control`) and the C++ transitional engine implementations.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

use serde_json::Value;
use zwaan_core::adaptive_control::{
    BoundaryEventKind, ClosedLoopController, ControllerConfig, RuntimeControlObservation,
    SequenceLifecycleEvent, SequenceResourceContext,
};
use zwaan_core::engine::ffi::InternalPolicyBridge;
use zwaan_core::policy::adaptive_cost::{estimate_op_offload, OpOffloadModelInput};
use zwaan_core::policy::admission::{
    dynamic_vram_floor, evaluate_p3_admission, plan_separated_vram_budget,
    validate_resource_budget, ExecutionPlanKind, P3AdmissionInput, ResourceBudget,
};
use zwaan_core::policy::config_policy::resolve_internal_policy_from_lookup;
use zwaan_core::policy::engram_budget::{HostMemorySnapshot, PleResidencyPolicy};
use zwaan_core::policy::internal_abi::{
    read_c_buf, write_c_buf, ZwaanInternalPolicyV1, ZWAAN_POLICY_SOURCE_RUST_CANONICAL,
    ZWAAN_POLICY_TRISTATE_OFF, ZWAAN_POLICY_TRISTATE_ON,
};
use zwaan_core::policy::memory_estimate::{
    compute_ple_memory_footprint, estimate_kv_cache_bytes, estimate_qsa_kpool_bytes, KvLayerSpec,
};
use zwaan_core::policy::zaef_glm::{
    estimate_glm_sched_ws_bytes, plan_glm_bipolar_slab, GlmBipolarInput,
};
use zwaan_core::scheduler::PressureBand;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn sample_env_map() -> HashMap<&'static str, &'static str> {
    HashMap::from([
        ("ZWAAN_CPU_TP_POLL", "12"),
        ("ZWAAN_PLE_CACHE_MIB", "256"),
        ("ZWAAN_ROUTING_RING_CAP", "1024"),
        ("ZWAAN_GLM_KV_RESERVE_MIN_CHUNKS", "8"),
        ("ZWAAN_GLM_BORROW_QUANTUM", "6"),
        ("ZWAAN_GLM_ELASTIC", "1"),
        ("ZWAAN_HYBRID_SPLIT", "0"),
        ("ZWAAN_MIXED_KV_DTYPE", "1"),
        ("ZWAAN_PIN_P_CORES", "0"),
        ("ZWAAN_DEVICE_BACKEND", "vulkan"),
        ("ZWAAN_EXPERT_CACHE_MODE", "lfu"),
    ])
}

fn eval_rust_parity_vectors() -> Value {
    let env_map = sample_env_map();
    let env_p = resolve_internal_policy_from_lookup(|k| env_map.get(k).map(|s| (*s).to_string()));

    let vf_exp = dynamic_vram_floor(8 * GIB, 16 * GIB, 256, 2, 128 * MIB, true);
    let vf_8g = dynamic_vram_floor(4 * GIB, 8 * GIB, 256, 2, 0, false);
    let vf_free = dynamic_vram_floor(2 * GIB, 0, 256, 1, 0, false);
    let sep_kv =
        plan_separated_vram_budget(4 * GIB, 8 * GIB, 512 * MIB, 3 * GIB, 256, 2 * GIB, false);
    let sep_exp =
        plan_separated_vram_budget(4 * GIB, 8 * GIB, 512 * MIB, 3 * GIB, 256, 2 * GIB, true);

    let a_dbl = P3AdmissionInput {
        free_vram_bytes: 8 * GIB,
        total_vram_bytes: 12 * GIB,
        p3_slot_bytes: 512 * MIB,
        has_async_dma: true,
        n_moe_layers: 24,
        n_tokens: 2048,
        n_ubatch: 512,
        host_mem: HostMemorySnapshot {
            mem_total_bytes: 32 * GIB,
            mem_available_bytes: 24 * GIB,
            ..HostMemorySnapshot::default()
        },
        ..P3AdmissionInput::default()
    };
    let d_dbl = evaluate_p3_admission(&a_dbl);
    let d_sng = evaluate_p3_admission(&P3AdmissionInput {
        explicit_p3_buffers: 1,
        ..a_dbl
    });
    let mut a_psi = a_dbl;
    a_psi.host_mem.psi_available = true;
    a_psi.host_mem.psi_full_avg10 = 20.0;
    let d_psi = evaluate_p3_admission(&a_psi);
    let d_rej = evaluate_p3_admission(&P3AdmissionInput {
        free_vram_bytes: 64 * MIB,
        compute_workspace_batch_bytes: 512 * MIB,
        ..a_dbl
    });

    let h_ok = HostMemorySnapshot {
        mem_total_bytes: 32 * GIB,
        mem_available_bytes: 16 * GIB,
        ..HostMemorySnapshot::default()
    };
    let r_uma_ok = validate_resource_budget(
        &ResourceBudget {
            is_unified_memory: true,
            gpu_weights_bytes: 4 * GIB,
            kv_cache_bytes: 2 * GIB,
            file_backed_tensor_bytes: 4 * GIB,
            ..ResourceBudget::default()
        },
        0,
        0,
        &h_ok,
    );
    let r_disc_fail = validate_resource_budget(
        &ResourceBudget {
            gpu_weights_bytes: 6 * GIB,
            kv_cache_bytes: GIB,
            resident_model_weights_bytes: 4 * GIB,
            ..ResourceBudget::default()
        },
        4 * GIB,
        8 * GIB,
        &h_ok,
    );

    let oo_dec = OpOffloadModelInput {
        cpu_exp_bytes: 10 * GIB,
        n_moe_layers: 24,
        n_experts: 64,
        n_experts_used: 8,
        n_tokens: 1,
        ..OpOffloadModelInput::default()
    };
    let o_dec = estimate_op_offload(&oo_dec);
    let oo_gpu = OpOffloadModelInput {
        n_tokens: 512,
        free_vram_bytes: 8 * GIB,
        max_single_exp_tensor_bytes: 256 * MIB,
        pcie_h2d_bps: 20e9,
        ddr_bw_bps: 20e9,
        cpu_moe_gflops: 100.0,
        gpu_moe_gflops: 5000.0,
        ..oo_dec
    };
    let o_gpu = estimate_op_offload(&oo_gpu);
    let o_nop = estimate_op_offload(&OpOffloadModelInput {
        pcie_h2d_bps: 0.0,
        ..oo_gpu
    });

    let mut ctrl = ClosedLoopController::new(ControllerConfig::default()).expect("valid cfg");
    let bobs = RuntimeControlObservation {
        timestamp_ms: 1000,
        is_unified_memory: false,
        has_discrete_vram: true,
        host_available_bytes: Some(2 * GIB),
        host_floor_bytes: Some(GIB),
        vram_free_bytes: Some(2 * GIB),
        vram_floor_bytes: Some(512 * MIB),
        ..RuntimeControlObservation::default()
    };
    let d11_frag = ctrl.evaluate_boundary(
        BoundaryEventKind::PreLargeAlloc,
        &bobs,
        &SequenceResourceContext {
            allocator_fragmentation_ratio: Some(0.5),
            next_workload_peak_host_bytes: Some(1800 * MIB),
            optional_cache_host_bytes: 1000 * MIB,
            reclaimable_engine_host_bytes: 512 * MIB,
            ..Default::default()
        },
    );
    ctrl.sequence_tracker_mut()
        .record_lifecycle_event(SequenceLifecycleEvent {
            event: BoundaryEventKind::PostReclaim,
            timestamp_ms: 2000,
            latency_ms: Some(9000),
            ..Default::default()
        });
    let d11_to = ctrl.evaluate_boundary(
        BoundaryEventKind::PreWorkloadAdmit,
        &bobs,
        &SequenceResourceContext {
            residual_pressure_band: PressureBand::Elevated,
            reclaim_timeout_ms: 5000,
            next_workload_peak_host_bytes: Some(256 * MIB),
            ..Default::default()
        },
    );

    let h_rich = HostMemorySnapshot {
        mem_total_bytes: 64 * GIB,
        mem_available_bytes: 56 * GIB,
        ..HostMemorySnapshot::default()
    };
    let ple_rich = compute_ple_memory_footprint(&h_rich, GIB, 2 * GIB, 4 * GIB, 0);
    let h_crowd = HostMemorySnapshot {
        mem_total_bytes: 16 * GIB,
        mem_available_bytes: 12 * GIB,
        ..HostMemorySnapshot::default()
    };
    let ple_crowd = compute_ple_memory_footprint(&h_crowd, 8 * GIB, 2 * GIB, 6 * GIB, 0);

    let ple_code = |p: PleResidencyPolicy| match p {
        PleResidencyPolicy::RamResident => 0u64,
        PleResidencyPolicy::StorageBackedBoundedCache => 1u64,
    };

    serde_json::json!({
        "env": {
            "cpu_tp_poll": env_p.cpu_tp_poll,
            "ple_cache_bytes": env_p.ple_cache_bytes,
            "routing_ring_cap": env_p.routing_ring_cap,
            "glm_kv_reserve_min_chunks": env_p.glm_kv_reserve_min_chunks,
            "glm_borrow_quantum": env_p.glm_borrow_quantum,
            "glm_elastic": env_p.glm_elastic,
            "hybrid_split_disable": env_p.hybrid_split_disable,
            "mixed_kv_dtype_mode": env_p.mixed_kv_dtype_mode,
            "pin_p_cores_mode": env_p.pin_p_cores_mode,
            "device_backend": read_c_buf(&env_p.device_backend),
            "expert_cache_mode": read_c_buf(&env_p.expert_cache_mode),
        },
        "vram_floor": {
            "explicit": vf_exp,
            "eight_gib": vf_8g,
            "free_only": vf_free,
        },
        "separated_budget": {
            "kv_expand": sep_kv,
            "explicit": sep_exp,
        },
        "p3": {
            "double": {"plan": d_dbl.plan as i32, "buffers": d_dbl.admitted_buffers, "reason": d_dbl.reason},
            "single": {"plan": d_sng.plan as i32, "buffers": d_sng.admitted_buffers, "reason": d_sng.reason},
            "psi": {"plan": d_psi.plan as i32, "buffers": d_psi.admitted_buffers, "reason": d_psi.reason},
            "reject": {"plan": d_rej.plan as i32, "buffers": d_rej.admitted_buffers, "reason": d_rej.reason},
        },
        "budget": {
            "uma_ok": {"admitted": r_uma_ok.admitted, "ram_req": r_uma_ok.ram_required_bytes, "reason": r_uma_ok.reason},
            "disc_fail": {"admitted": r_disc_fail.admitted, "vram_req": r_disc_fail.vram_required_bytes, "reason": r_disc_fail.reason},
        },
        "op_offload": {
            "decode": {"enable": o_dec.enable_offload, "reason": o_dec.reason},
            "gpu": {"enable": o_gpu.enable_offload, "reason": o_gpu.reason},
            "no_probe": {"enable": o_nop.enable_offload, "reason": o_nop.reason},
        },
        "d11": {
            "frag": {
                "action": d11_frag.action as u8,
                "reason": d11_frag.reason as u8,
                "trim_host": d11_frag.suggested_trim_cache_host_bytes,
                "reclaim_host": d11_frag.suggested_reclaim_host_bytes,
            },
            "timeout": {
                "action": d11_to.action as u8,
                "reason": d11_to.reason as u8,
            },
        },
        "ple": {
            "rich": {
                "policy": ple_code(ple_rich.decision.policy),
                "cache": ple_rich.decision.cache_budget_bytes,
                "eff_req": ple_rich.effective_ram_required_bytes,
                "reason": ple_rich.decision.reason,
            },
            "crowd": {
                "policy": ple_code(ple_crowd.decision.policy),
                "cache": ple_crowd.decision.cache_budget_bytes,
                "eff_req": ple_crowd.effective_ram_required_bytes,
                "reason": ple_crowd.decision.reason,
            },
        },
    })
}

#[test]
fn golden_policy_vectors_hold_without_native_binary() {
    let v = eval_rust_parity_vectors();
    assert_eq!(v["env"]["cpu_tp_poll"], 12);
    assert_eq!(v["env"]["ple_cache_bytes"], 256 * MIB);
    assert_eq!(v["env"]["mixed_kv_dtype_mode"], ZWAAN_POLICY_TRISTATE_ON);
    assert_eq!(v["env"]["pin_p_cores_mode"], ZWAAN_POLICY_TRISTATE_OFF);
    assert_eq!(v["vram_floor"]["explicit"], 128 * MIB);
    assert_eq!(
        v["p3"]["double"]["plan"],
        ExecutionPlanKind::P3Double as i32
    );
    assert_eq!(
        v["p3"]["single"]["plan"],
        ExecutionPlanKind::P3Single as i32
    );
    assert_eq!(v["p3"]["psi"]["plan"], ExecutionPlanKind::BatchMajor as i32);
    assert_eq!(v["p3"]["reject"]["plan"], ExecutionPlanKind::Reject as i32);
    assert_eq!(v["budget"]["uma_ok"]["admitted"], true);
    assert_eq!(v["budget"]["disc_fail"]["admitted"], false);
    assert_eq!(v["op_offload"]["decode"]["enable"], false);
    assert_eq!(v["op_offload"]["gpu"]["enable"], true);
    assert_eq!(v["op_offload"]["no_probe"]["enable"], false);
    assert_eq!(v["d11"]["frag"]["trim_host"], 750 * MIB);
    assert_eq!(v["d11"]["frag"]["reclaim_host"], 26 * MIB);
    assert_eq!(v["d11"]["timeout"]["action"], 5);
    assert_eq!(v["d11"]["timeout"]["reason"], 9);
    assert_eq!(v["ple"]["rich"]["policy"], 0);
    assert_eq!(v["ple"]["crowd"]["policy"], 1);
}

#[test]
fn live_cpp_rust_differential_parity_when_binary_present() {
    let Ok(bin) = std::env::var("ZWAAN_R1_CPP_PARITY_BIN") else {
        eprintln!("skipping live C++ parity: ZWAAN_R1_CPP_PARITY_BIN unset");
        return;
    };
    if !Path::new(&bin).is_file() {
        eprintln!("skipping live C++ parity: binary missing at {bin}");
        return;
    }
    let out = Command::new(&bin)
        .arg("--emit-json")
        .output()
        .expect("execute C++ parity binary");
    assert!(
        out.status.success(),
        "C++ parity binary failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cpp: Value = serde_json::from_slice(&out.stdout).expect("parse C++ JSON");
    let rust = eval_rust_parity_vectors();
    assert_eq!(rust, cpp, "Rust vs C++ policy parity drift detected");
}

#[test]
fn live_internal_policy_bridge_round_trip_when_lib_present() {
    let Ok(eng_lib) = std::env::var("ZWAAN_NATIVE_ENGINE_LIB") else {
        eprintln!("skipping live FFI policy bridge test: ZWAAN_NATIVE_ENGINE_LIB unset");
        return;
    };
    let eng_path = Path::new(&eng_lib).to_path_buf();
    if !eng_path.is_file() {
        eprintln!("skipping live FFI policy bridge test: lib missing at {eng_lib}");
        return;
    }
    let bridge = InternalPolicyBridge::try_load_sibling(&eng_path)
        .expect("sibling libzwaan_native_core should expose internal policy ABI");
    let mut custom = ZwaanInternalPolicyV1 {
        policy_source: ZWAAN_POLICY_SOURCE_RUST_CANONICAL,
        cpu_tp_poll: 19,
        ple_cache_bytes: 128 * MIB,
        glm_has_rust_budget_plan: 1,
        glm_rust_max_slab_bytes: 512 * MIB,
        rust_op_offload_decided: ZWAAN_POLICY_TRISTATE_ON,
        ..bridge.defaults()
    };
    write_c_buf(&mut custom.device_backend, "cuda");
    {
        let _guard = bridge.push_scoped(&custom).expect("push scoped policy");
        let eff = bridge.resolve_effective().expect("resolve effective");
        assert_eq!(eff.policy_source, ZWAAN_POLICY_SOURCE_RUST_CANONICAL);
        assert_eq!(eff.cpu_tp_poll, 19);
        assert_eq!(eff.ple_cache_bytes, 128 * MIB);
        assert_eq!(eff.glm_has_rust_budget_plan, 1);
        assert_eq!(eff.glm_rust_max_slab_bytes, 512 * MIB);
        assert_eq!(eff.rust_op_offload_decided, ZWAAN_POLICY_TRISTATE_ON);
        assert_eq!(read_c_buf(&eff.device_backend), "cuda");
    }
    let after = bridge.resolve_effective().expect("resolve after pop");
    assert_eq!(after.policy_source, ZWAAN_POLICY_SOURCE_RUST_CANONICAL);
    assert_ne!(after.cpu_tp_poll, 19);

    // Worker threads keep independent policy stacks through the live Rust->C->Rust bridge.
    let _outer = bridge.push_scoped(&custom).expect("outer push");
    let worker_ok = std::thread::spawn(move || {
        let b2 = InternalPolicyBridge::try_load_sibling(&eng_path).expect("reload sibling");
        let base = b2.resolve_effective().expect("worker resolve");
        assert_eq!(base.policy_source, ZWAAN_POLICY_SOURCE_RUST_CANONICAL);
        assert_ne!(base.cpu_tp_poll, 19);
        let child = ZwaanInternalPolicyV1 {
            cpu_tp_poll: 41,
            ..b2.defaults()
        };
        let _g = b2.push_scoped(&child).expect("worker push");
        let eff = b2.resolve_effective().expect("worker eff");
        assert_eq!(eff.cpu_tp_poll, 41);
        drop(_g);
        assert_ne!(
            b2.resolve_effective().expect("worker post-pop").cpu_tp_poll,
            41
        );
        true
    })
    .join()
    .expect("worker thread join");
    assert!(worker_ok);
    assert_eq!(
        bridge.resolve_effective().expect("main intact").cpu_tp_poll,
        19
    );
}

#[test]
fn zaef_glm_bipolar_policy_covers_admit_and_fail_closed_declines() {
    let ws_fa = estimate_glm_sched_ws_bytes(4096, 32, 32000, 128, 128, 11008, 512, 4096, 1, true);
    let ws_nofa =
        estimate_glm_sched_ws_bytes(4096, 32, 32000, 128, 128, 11008, 512, 4096, 1, false);
    assert!(ws_fa > 0 && ws_nofa > ws_fa);
    assert_eq!(ws_fa % 4096, 0);

    let base = GlmBipolarInput {
        requested: true,
        has_kv: true,
        paged_kv: true,
        is_z10f_hybrid: false,
        is_uma: false,
        on_gpu: true,
        kv_offload: true,
        allow_host_slab_fallback: false,
        expert_cache_enabled: true,
        moe_enabled: true,
        ec_group_count: 1,
        base_kv_blocks: 64,
        kv_reserved_min_chunks: 4,
        kv_block_bytes: 2 * MIB,
        ec_total_experts: 32,
        ec_max_slots_cap: 16,
        ec_slot_bytes: 16 * MIB,
        align_lcm: 4096,
        rough_tail_bytes: 64 * 1024,
        rough_scale_bytes: 0,
        max_slab_bytes: 0,
        avail_free_vram_bytes: 4 * GIB,
        reserved_vram_bytes: 512 * MIB,
        alloc_overhead_frac: 0.05,
    };
    let ok = plan_glm_bipolar_slab(&base);
    assert!(ok.admitted);
    assert_eq!(ok.reason, "admitted_bipolar_physical");
    assert!(ok.max_kv_blocks >= 4 && ok.max_ec_slots > 0 && ok.init_ec_slots > 0);

    let uma = plan_glm_bipolar_slab(&GlmBipolarInput {
        is_uma: true,
        ..base
    });
    assert!(!uma.admitted && uma.reason == "uma_backend_declined");

    let mg = plan_glm_bipolar_slab(&GlmBipolarInput {
        ec_group_count: 2,
        ..base
    });
    assert!(!mg.admitted && mg.reason == "multi_group_ec_declined");

    let oom = plan_glm_bipolar_slab(&GlmBipolarInput {
        avail_free_vram_bytes: 256 * MIB,
        ..base
    });
    assert!(!oom.admitted && oom.reason == "insufficient_vram_for_bipolar_slab");
}

#[test]
fn kv_and_qsa_memory_estimation_skips_recurrent_and_shared_layers() {
    let layers = [
        KvLayerSpec {
            is_recurrent: false,
            kv_source_layer: -1,
            n_head_kv: 8,
            head_dim_k: 128,
            head_dim_v: 128,
        },
        KvLayerSpec {
            is_recurrent: true,
            kv_source_layer: -1,
            n_head_kv: 8,
            head_dim_k: 128,
            head_dim_v: 128,
        },
        KvLayerSpec {
            is_recurrent: false,
            kv_source_layer: 0,
            n_head_kv: 8,
            head_dim_k: 128,
            head_dim_v: 128,
        },
    ];
    // Layer 0 only: 1024 * ((1024/1)*2 + (1024/1)*2) = 4 MiB.
    assert_eq!(estimate_kv_cache_bytes(&layers, 1024, 1, 2, 1, 2), 4 * MIB);
    assert_eq!(
        estimate_qsa_kpool_bytes(true, 4, 64, 64, &[4, 0, 8], 1024, 512),
        2 * 2 * 64 * 4 * 1024
    );
    assert_eq!(
        estimate_qsa_kpool_bytes(false, 4, 64, 64, &[4], 1024, 512),
        0
    );
}
