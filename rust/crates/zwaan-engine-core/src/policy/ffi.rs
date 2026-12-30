//! Panic-firewalled `extern "C"` policy entrypoints exported strictly inside
//! `libzwaan_native_core` (never part of the public C99 ABI v1).

use std::ffi::c_char;

use crate::ffi_guard;

use super::adaptive_cost::{
    compute_ddr_working_set_bytes, estimate_op_offload, OpOffloadModelInput,
};
use super::admission::{
    dynamic_vram_floor, evaluate_p3_admission, plan_separated_vram_budget,
    validate_resource_budget, P3AdmissionInput, ResourceBudget,
};
use super::config_policy::{
    invalidate_policy_cache, policy_revision, pop_thread_policy, push_thread_policy,
    resolve_effective_policy, thread_policy_depth,
};
use super::host_mem::{HostMemorySnapshot, PleResidencyPolicy};
use super::internal_abi::{ZwaanInternalPolicyV1, ZWAAN_INTERNAL_POLICY_ABI_VERSION};
use super::memory_estimate::compute_ple_memory_footprint;
use super::zaef_glm::{estimate_glm_sched_ws_bytes, plan_glm_bipolar_slab, GlmBipolarInput};

fn static_reason_cstr(reason: &str) -> *const c_char {
    let bytes: &'static [u8] = match reason {
        "unset" => b"unset\0",
        "no_cpu_moe_experts" => b"no_cpu_moe_experts\0",
        "decode_sparse_routing" => b"decode_sparse_routing\0",
        "vram_insufficient_for_offload" => b"vram_insufficient_for_offload\0",
        "probe_unavailable_fail_safe" => b"probe_unavailable_fail_safe\0",
        "cost_model_keep_gpu_offload" => b"cost_model_keep_gpu_offload\0",
        "cost_model_cpu_faster" => b"cost_model_cpu_faster\0",
        "cost_model_gpu_offload_faster" => b"cost_model_gpu_offload_faster\0",
        "cost_model_keep_cpu" => b"cost_model_keep_cpu\0",
        "disabled" => b"disabled\0",
        "paged_kv_disabled" => b"paged_kv_disabled\0",
        "z10f_hybrid_declined" => b"z10f_hybrid_declined\0",
        "uma_backend_declined" => b"uma_backend_declined\0",
        "hetero_cpu_kv_gpu_ec_declined" => b"hetero_cpu_kv_gpu_ec_declined\0",
        "cpu_only_host_slab_disabled" => b"cpu_only_host_slab_disabled\0",
        "expert_cache_disabled_or_non_moe" => b"expert_cache_disabled_or_non_moe\0",
        "no_cpu_moe_layers" => b"no_cpu_moe_layers\0",
        "multi_group_ec_declined" => b"multi_group_ec_declined\0",
        "bipolar_geometry_invalid" => b"bipolar_geometry_invalid\0",
        "no_ec_slots_requested" => b"no_ec_slots_requested\0",
        "bipolar_size_overflow" => b"bipolar_size_overflow\0",
        "insufficient_vram_for_bipolar_slab" => b"insufficient_vram_for_bipolar_slab\0",
        "bipolar_budget_below_minimum" => b"bipolar_budget_below_minimum\0",
        "admitted_bipolar_physical" => b"admitted_bipolar_physical\0",
        "no_host_moe_slot" => b"no_host_moe_slot\0",
        "batch_major_vram_insufficient" => b"batch_major_vram_insufficient\0",
        "batch_major_ram_insufficient" => b"batch_major_ram_insufficient\0",
        "admitted_p3_double" => b"admitted_p3_double\0",
        "admitted_p3_single_explicit" => b"admitted_p3_single_explicit\0",
        "admitted_p3_single_no_async_dma" => b"admitted_p3_single_no_async_dma\0",
        "admitted_p3_single_few_layers" => b"admitted_p3_single_few_layers\0",
        "admitted_p3_single_slot1_vram_tight" => b"admitted_p3_single_slot1_vram_tight\0",
        "admitted_p3_single_ram_tight" => b"admitted_p3_single_ram_tight\0",
        "admitted_p3_single_low_overlap_benefit" => b"admitted_p3_single_low_overlap_benefit\0",
        "fallback_batch_major_psi_pressure" => b"fallback_batch_major_psi_pressure\0",
        "fallback_batch_major_ram_pressure" => b"fallback_batch_major_ram_pressure\0",
        "fallback_batch_major_vram_tight" => b"fallback_batch_major_vram_tight\0",
        "fallback_batch_major_ram_tight" => b"fallback_batch_major_ram_tight\0",
        "reject_vram_and_ram_exhausted" => b"reject_vram_and_ram_exhausted\0",
        "reject_vram_exhausted" => b"reject_vram_exhausted\0",
        "reject_ram_or_cgroup_exhausted" => b"reject_ram_or_cgroup_exhausted\0",
        "uma_shared_memory_exceeded" => b"uma_shared_memory_exceeded\0",
        "admitted_uma" => b"admitted_uma\0",
        "discrete_vram_exceeded" => b"discrete_vram_exceeded\0",
        "discrete_host_ram_exceeded" => b"discrete_host_ram_exceeded\0",
        "admitted_discrete" => b"admitted_discrete\0",
        "explicit_cache_budget" => b"explicit_cache_budget\0",
        "no_ple_table" => b"no_ple_table\0",
        "ram_availability_unknown" => b"ram_availability_unknown\0",
        "ram_rich_resident" => b"ram_rich_resident\0",
        "oversubscribed_uncached" => b"oversubscribed_uncached\0",
        "host_memory_pressure" => b"host_memory_pressure\0",
        "ple_would_crowd_experts" => b"ple_would_crowd_experts\0",
        _ => b"unknown\0",
    };
    bytes.as_ptr().cast::<c_char>()
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanHostMemC {
    pub mem_total_bytes: u64,
    pub mem_free_bytes: u64,
    pub mem_available_bytes: u64,
    pub file_cached_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_free_bytes: u64,
    pub swap_breakdown_available: u8,
    pub zram_swap_total_bytes: u64,
    pub zram_swap_free_bytes: u64,
    pub zram_compr_bytes: u64,
    pub disk_swap_total_bytes: u64,
    pub disk_swap_free_bytes: u64,
    pub proc_vmswap_bytes: u64,
    pub cgroup_limit_bytes: u64,
    pub cgroup_current_bytes: u64,
    pub cgroup_inactive_file_bytes: u64,
    pub win_commit_limit_bytes: u64,
    pub win_commit_avail_bytes: u64,
    pub darwin_pressure_level: i32,
    pub psi_some_avg10: f64,
    pub psi_full_avg10: f64,
    pub psi_available: u8,
}

impl From<&ZwaanHostMemC> for HostMemorySnapshot {
    fn from(c: &ZwaanHostMemC) -> Self {
        Self {
            mem_total_bytes: c.mem_total_bytes,
            mem_free_bytes: c.mem_free_bytes,
            mem_available_bytes: c.mem_available_bytes,
            file_cached_bytes: c.file_cached_bytes,
            swap_total_bytes: c.swap_total_bytes,
            swap_free_bytes: c.swap_free_bytes,
            swap_breakdown_available: c.swap_breakdown_available != 0,
            zram_swap_total_bytes: c.zram_swap_total_bytes,
            zram_swap_free_bytes: c.zram_swap_free_bytes,
            zram_compr_bytes: c.zram_compr_bytes,
            disk_swap_total_bytes: c.disk_swap_total_bytes,
            disk_swap_free_bytes: c.disk_swap_free_bytes,
            proc_vmswap_bytes: c.proc_vmswap_bytes,
            cgroup_limit_bytes: c.cgroup_limit_bytes,
            cgroup_current_bytes: c.cgroup_current_bytes,
            cgroup_inactive_file_bytes: c.cgroup_inactive_file_bytes,
            win_commit_limit_bytes: c.win_commit_limit_bytes,
            win_commit_avail_bytes: c.win_commit_avail_bytes,
            darwin_pressure_level: c.darwin_pressure_level,
            psi_some_avg10: c.psi_some_avg10,
            psi_full_avg10: c.psi_full_avg10,
            psi_available: c.psi_available != 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanOpOffloadInputC {
    pub n_tokens: i32,
    pub n_moe_layers: i32,
    pub n_experts: i32,
    pub n_experts_used: i32,
    pub cpu_exp_bytes: u64,
    pub max_single_exp_tensor_bytes: u64,
    pub measured_ws_delta_bytes: u64,
    pub exp_bytes_per_param: f64,
    pub free_vram_bytes: u64,
    pub vram_reserve_bytes: u64,
    pub pcie_h2d_bps: f64,
    pub ddr_bw_bps: f64,
    pub cpu_moe_gflops: f64,
    pub gpu_moe_gflops: f64,
    pub pcie_h2d_rel_iqr: f64,
    pub cpu_moe_gflops_rel_iqr: f64,
    pub gpu_moe_gflops_rel_iqr: f64,
    pub repack_active: u8,
    pub currently_enabled: u8,
    pub observed_cpu_ms_per_tok: f64,
    pub observed_gpu_ms_per_tok: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanOpOffloadDecisionC {
    pub enable_offload: u8,
    pub reason: *const c_char,
    pub active_expert_frac: f64,
    pub est_cpu_ms: f64,
    pub est_gpu_offload_ms: f64,
    pub uncertainty_margin: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanGlmBipolarInputC {
    pub requested: u8,
    pub has_kv: u8,
    pub paged_kv: u8,
    pub is_z10f_hybrid: u8,
    pub is_uma: u8,
    pub on_gpu: u8,
    pub kv_offload: u8,
    pub allow_host_slab_fallback: u8,
    pub expert_cache_enabled: u8,
    pub moe_enabled: u8,
    pub ec_group_count: u64,
    pub base_kv_blocks: u32,
    pub kv_reserved_min_chunks: u32,
    pub kv_block_bytes: u64,
    pub ec_total_experts: u32,
    pub ec_max_slots_cap: u32,
    pub ec_slot_bytes: u64,
    pub align_lcm: u64,
    pub rough_tail_bytes: u64,
    pub rough_scale_bytes: u64,
    pub max_slab_bytes: u64,
    pub avail_free_vram_bytes: u64,
    pub reserved_vram_bytes: u64,
    pub alloc_overhead_frac: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanGlmBipolarPlanC {
    pub admitted: u8,
    pub shared_bytes: u64,
    pub max_kv_blocks: u32,
    pub max_ec_slots: u32,
    pub init_ec_slots: u32,
    pub kv_reserved_min_blocks: u32,
    pub reason: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanP3AdmissionInputC {
    pub free_vram_bytes: u64,
    pub total_vram_bytes: u64,
    pub buft_alignment: u64,
    pub configured_vram_margin: u64,
    pub vram_margin_explicit: u8,
    pub persistent_kv_bytes: u64,
    pub p3_slot_bytes: u64,
    pub slot0_already_backed: u8,
    pub slot1_already_backed: u8,
    pub compute_workspace_p3_bytes: u64,
    pub compute_workspace_batch_bytes: u64,
    pub has_async_dma: u8,
    pub explicit_p3_buffers: i32,
    pub n_moe_layers: i32,
    pub n_tokens: u32,
    pub n_ubatch: u32,
    pub host_mem: ZwaanHostMemC,
    pub explicit_ram_reserve_bytes: u64,
    pub moe_host_total_bytes: u64,
    pub moe_is_file_mapped: u8,
    pub moe_residency_frac: f64,
    pub ple_active_bytes: u64,
    pub hidden_state_staging_bytes: u64,
    pub pinned_dma_bytes: u64,
    pub temp_unrepack_bytes: u64,
    pub batch_major_ram_delta_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanP3AdmissionDecisionC {
    pub plan: i32,
    pub admitted_buffers: i32,
    pub fallback_budget_valid: u8,
    pub vram_required_bytes: u64,
    pub vram_floor_bytes: u64,
    pub ram_required_bytes: u64,
    pub ram_effective_avail: u64,
    pub ram_os_reserve: u64,
    pub reason: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanResourceBudgetC {
    pub is_unified_memory: u8,
    pub kv_on_gpu: u8,
    pub recurrent_on_gpu: u8,
    pub file_residency_frac: f64,
    pub resident_model_weights_bytes: u64,
    pub file_backed_tensor_bytes: u64,
    pub gpu_weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub recurrent_state_bytes: u64,
    pub compute_workspace_bytes: u64,
    pub transient_p3_arena_bytes: u64,
    pub dma_staging_bytes: u64,
    pub pinned_host_bytes: u64,
    pub allocation_overhead_bytes: u64,
    pub os_user_reserve_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanBudgetValidationC {
    pub admitted: u8,
    pub vram_required_bytes: u64,
    pub vram_available_bytes: u64,
    pub ram_required_bytes: u64,
    pub ram_available_bytes: u64,
    pub reason: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZwaanPleFootprintC {
    pub policy: i32,
    pub os_reserve_bytes: u64,
    pub spare_ram_bytes: u64,
    pub cache_budget_bytes: u64,
    pub reason: *const c_char,
    pub ple_table_bytes: u64,
    pub non_ple_ram_bytes: u64,
    pub moe_expert_ram_bytes: u64,
    pub ram_required_resident_bytes: u64,
    pub ram_required_storage_bytes: u64,
    pub effective_ram_required_bytes: u64,
}

#[no_mangle]
pub extern "C" fn zwaan_ec_policy_defaults() -> ZwaanInternalPolicyV1 {
    ffi_guard(
        ZwaanInternalPolicyV1::default(),
        ZwaanInternalPolicyV1::default,
    )
}

/// # Safety
/// `policy` must be null or point to a valid initialized `ZwaanInternalPolicyV1`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_policy_push_thread(policy: *const ZwaanInternalPolicyV1) -> i32 {
    ffi_guard(-1, || {
        let Some(p) = policy.as_ref() else {
            return -1;
        };
        push_thread_policy(p)
    })
}

#[no_mangle]
pub extern "C" fn zwaan_ec_policy_pop_thread() -> i32 {
    ffi_guard(-1, pop_thread_policy)
}

#[no_mangle]
pub extern "C" fn zwaan_ec_policy_revision() -> u64 {
    ffi_guard(0, policy_revision)
}

#[no_mangle]
pub extern "C" fn zwaan_ec_policy_thread_depth() -> u32 {
    ffi_guard(0, thread_policy_depth)
}

#[no_mangle]
pub extern "C" fn zwaan_ec_policy_invalidate_cache() -> u64 {
    ffi_guard(0, invalidate_policy_cache)
}

/// # Safety
/// `out_policy` must be null or point to a valid writable `ZwaanInternalPolicyV1`.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_policy_resolve_effective(
    out_policy: *mut ZwaanInternalPolicyV1,
) -> i32 {
    ffi_guard(-1, || {
        let Some(out) = out_policy.as_mut() else {
            return -1;
        };
        if out.struct_size != 0
            && out.struct_size as usize != std::mem::size_of::<ZwaanInternalPolicyV1>()
        {
            return -1;
        }
        if out.abi_version != 0 && out.abi_version != ZWAAN_INTERNAL_POLICY_ABI_VERSION {
            return -1;
        }
        *out = resolve_effective_policy();
        0
    })
}

/// # Safety
/// `input` and `out` must be null or point to valid aligned structs.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_policy_estimate_op_offload(
    input: *const ZwaanOpOffloadInputC,
    out: *mut ZwaanOpOffloadDecisionC,
) -> i32 {
    ffi_guard(-1, || {
        let (Some(i), Some(o)) = (input.as_ref(), out.as_mut()) else {
            return -1;
        };
        let dec = estimate_op_offload(&OpOffloadModelInput {
            n_tokens: i.n_tokens,
            n_moe_layers: i.n_moe_layers,
            n_experts: i.n_experts,
            n_experts_used: i.n_experts_used,
            cpu_exp_bytes: i.cpu_exp_bytes,
            max_single_exp_tensor_bytes: i.max_single_exp_tensor_bytes,
            measured_ws_delta_bytes: i.measured_ws_delta_bytes,
            exp_bytes_per_param: i.exp_bytes_per_param,
            free_vram_bytes: i.free_vram_bytes,
            vram_reserve_bytes: i.vram_reserve_bytes,
            pcie_h2d_bps: i.pcie_h2d_bps,
            ddr_bw_bps: i.ddr_bw_bps,
            cpu_moe_gflops: i.cpu_moe_gflops,
            gpu_moe_gflops: i.gpu_moe_gflops,
            pcie_h2d_rel_iqr: i.pcie_h2d_rel_iqr,
            cpu_moe_gflops_rel_iqr: i.cpu_moe_gflops_rel_iqr,
            gpu_moe_gflops_rel_iqr: i.gpu_moe_gflops_rel_iqr,
            repack_active: i.repack_active != 0,
            currently_enabled: i.currently_enabled != 0,
            observed_cpu_ms_per_tok: i.observed_cpu_ms_per_tok,
            observed_gpu_ms_per_tok: i.observed_gpu_ms_per_tok,
        });
        *o = ZwaanOpOffloadDecisionC {
            enable_offload: u8::from(dec.enable_offload),
            reason: static_reason_cstr(dec.reason),
            active_expert_frac: dec.active_expert_frac,
            est_cpu_ms: dec.est_cpu_ms,
            est_gpu_offload_ms: dec.est_gpu_offload_ms,
            uncertainty_margin: dec.uncertainty_margin,
        };
        0
    })
}

#[no_mangle]
pub extern "C" fn zwaan_ec_policy_compute_ddr_ws_bytes(l3_bytes: u64, avail_ram_bytes: u64) -> u64 {
    ffi_guard(0, || {
        compute_ddr_working_set_bytes(l3_bytes, avail_ram_bytes)
    })
}

#[no_mangle]
pub extern "C" fn zwaan_ec_policy_estimate_glm_sched_ws(
    n_embd: i64,
    n_head: i64,
    n_vocab: i64,
    head_dim_k: i64,
    head_dim_v: i64,
    n_ff: i64,
    n_ubatch: i32,
    est_max_kv: i32,
    n_seq_max: i32,
    use_flash_attn: u8,
) -> u64 {
    ffi_guard(0, || {
        estimate_glm_sched_ws_bytes(
            n_embd,
            n_head,
            n_vocab,
            head_dim_k,
            head_dim_v,
            n_ff,
            n_ubatch,
            est_max_kv,
            n_seq_max,
            use_flash_attn != 0,
        )
    })
}

/// # Safety
/// `input` and `out` must be null or point to valid aligned structs.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_policy_plan_glm_bipolar(
    input: *const ZwaanGlmBipolarInputC,
    out: *mut ZwaanGlmBipolarPlanC,
) -> i32 {
    ffi_guard(-1, || {
        let (Some(i), Some(o)) = (input.as_ref(), out.as_mut()) else {
            return -1;
        };
        let plan = plan_glm_bipolar_slab(&GlmBipolarInput {
            requested: i.requested != 0,
            has_kv: i.has_kv != 0,
            paged_kv: i.paged_kv != 0,
            is_z10f_hybrid: i.is_z10f_hybrid != 0,
            is_uma: i.is_uma != 0,
            on_gpu: i.on_gpu != 0,
            kv_offload: i.kv_offload != 0,
            allow_host_slab_fallback: i.allow_host_slab_fallback != 0,
            expert_cache_enabled: i.expert_cache_enabled != 0,
            moe_enabled: i.moe_enabled != 0,
            ec_group_count: i.ec_group_count as usize,
            base_kv_blocks: i.base_kv_blocks,
            kv_reserved_min_chunks: i.kv_reserved_min_chunks,
            kv_block_bytes: i.kv_block_bytes,
            ec_total_experts: i.ec_total_experts,
            ec_max_slots_cap: i.ec_max_slots_cap,
            ec_slot_bytes: i.ec_slot_bytes,
            align_lcm: i.align_lcm,
            rough_tail_bytes: i.rough_tail_bytes,
            rough_scale_bytes: i.rough_scale_bytes,
            max_slab_bytes: i.max_slab_bytes,
            avail_free_vram_bytes: i.avail_free_vram_bytes,
            reserved_vram_bytes: i.reserved_vram_bytes,
            alloc_overhead_frac: i.alloc_overhead_frac,
        });
        *o = ZwaanGlmBipolarPlanC {
            admitted: u8::from(plan.admitted),
            shared_bytes: plan.shared_bytes,
            max_kv_blocks: plan.max_kv_blocks,
            max_ec_slots: plan.max_ec_slots,
            init_ec_slots: plan.init_ec_slots,
            kv_reserved_min_blocks: plan.kv_reserved_min_blocks,
            reason: static_reason_cstr(plan.reason),
        };
        0
    })
}

#[no_mangle]
pub extern "C" fn zwaan_ec_policy_dynamic_vram_floor(
    free_vram: u64,
    total_vram: u64,
    buft_alignment: u64,
    n_allocs: u64,
    configured_margin: u64,
    margin_explicit: u8,
) -> u64 {
    ffi_guard(0, || {
        dynamic_vram_floor(
            free_vram,
            total_vram,
            buft_alignment,
            n_allocs,
            configured_margin,
            margin_explicit != 0,
        )
    })
}

#[no_mangle]
pub extern "C" fn zwaan_ec_policy_plan_separated_vram_budget(
    free_vram: u64,
    total_vram: u64,
    shared_expert_bytes: u64,
    full_kv_bytes: u64,
    buft_alignment: u64,
    configured_margin: u64,
    margin_explicit: u8,
) -> u64 {
    ffi_guard(0, || {
        plan_separated_vram_budget(
            free_vram,
            total_vram,
            shared_expert_bytes,
            full_kv_bytes,
            buft_alignment,
            configured_margin,
            margin_explicit != 0,
        )
    })
}

/// # Safety
/// `input` and `out` must be null or point to valid aligned structs.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_policy_evaluate_p3_admission(
    input: *const ZwaanP3AdmissionInputC,
    out: *mut ZwaanP3AdmissionDecisionC,
) -> i32 {
    ffi_guard(-1, || {
        let (Some(i), Some(o)) = (input.as_ref(), out.as_mut()) else {
            return -1;
        };
        let dec = evaluate_p3_admission(&P3AdmissionInput {
            free_vram_bytes: i.free_vram_bytes,
            total_vram_bytes: i.total_vram_bytes,
            buft_alignment: i.buft_alignment,
            configured_vram_margin: i.configured_vram_margin,
            vram_margin_explicit: i.vram_margin_explicit != 0,
            persistent_kv_bytes: i.persistent_kv_bytes,
            p3_slot_bytes: i.p3_slot_bytes,
            slot0_already_backed: i.slot0_already_backed != 0,
            slot1_already_backed: i.slot1_already_backed != 0,
            compute_workspace_p3_bytes: i.compute_workspace_p3_bytes,
            compute_workspace_batch_bytes: i.compute_workspace_batch_bytes,
            has_async_dma: i.has_async_dma != 0,
            explicit_p3_buffers: i.explicit_p3_buffers,
            n_moe_layers: i.n_moe_layers,
            n_tokens: i.n_tokens,
            n_ubatch: i.n_ubatch,
            host_mem: HostMemorySnapshot::from(&i.host_mem),
            explicit_ram_reserve_bytes: i.explicit_ram_reserve_bytes,
            moe_host_total_bytes: i.moe_host_total_bytes,
            moe_is_file_mapped: i.moe_is_file_mapped != 0,
            moe_residency_frac: i.moe_residency_frac,
            ple_active_bytes: i.ple_active_bytes,
            hidden_state_staging_bytes: i.hidden_state_staging_bytes,
            pinned_dma_bytes: i.pinned_dma_bytes,
            temp_unrepack_bytes: i.temp_unrepack_bytes,
            batch_major_ram_delta_bytes: i.batch_major_ram_delta_bytes,
        });
        *o = ZwaanP3AdmissionDecisionC {
            plan: dec.plan as i32,
            admitted_buffers: dec.admitted_buffers,
            fallback_budget_valid: u8::from(dec.fallback_budget_valid),
            vram_required_bytes: dec.vram_required_bytes,
            vram_floor_bytes: dec.vram_floor_bytes,
            ram_required_bytes: dec.ram_required_bytes,
            ram_effective_avail: dec.ram_effective_avail,
            ram_os_reserve: dec.ram_os_reserve,
            reason: static_reason_cstr(dec.reason),
        };
        0
    })
}

/// # Safety
/// `budget`, `host`, and `out` must be null or point to valid aligned structs.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_policy_validate_resource_budget(
    budget: *const ZwaanResourceBudgetC,
    free_vram: u64,
    total_vram: u64,
    host: *const ZwaanHostMemC,
    out: *mut ZwaanBudgetValidationC,
) -> i32 {
    ffi_guard(-1, || {
        let (Some(b), Some(h), Some(o)) = (budget.as_ref(), host.as_ref(), out.as_mut()) else {
            return -1;
        };
        let v = validate_resource_budget(
            &ResourceBudget {
                is_unified_memory: b.is_unified_memory != 0,
                kv_on_gpu: b.kv_on_gpu != 0,
                recurrent_on_gpu: b.recurrent_on_gpu != 0,
                file_residency_frac: b.file_residency_frac,
                resident_model_weights_bytes: b.resident_model_weights_bytes,
                file_backed_tensor_bytes: b.file_backed_tensor_bytes,
                gpu_weights_bytes: b.gpu_weights_bytes,
                kv_cache_bytes: b.kv_cache_bytes,
                recurrent_state_bytes: b.recurrent_state_bytes,
                compute_workspace_bytes: b.compute_workspace_bytes,
                transient_p3_arena_bytes: b.transient_p3_arena_bytes,
                dma_staging_bytes: b.dma_staging_bytes,
                pinned_host_bytes: b.pinned_host_bytes,
                allocation_overhead_bytes: b.allocation_overhead_bytes,
                os_user_reserve_bytes: b.os_user_reserve_bytes,
            },
            free_vram,
            total_vram,
            &HostMemorySnapshot::from(h),
        );
        *o = ZwaanBudgetValidationC {
            admitted: u8::from(v.admitted),
            vram_required_bytes: v.vram_required_bytes,
            vram_available_bytes: v.vram_available_bytes,
            ram_required_bytes: v.ram_required_bytes,
            ram_available_bytes: v.ram_available_bytes,
            reason: static_reason_cstr(v.reason),
        };
        0
    })
}

/// # Safety
/// `host` and `out` must be null or point to valid aligned structs.
#[no_mangle]
pub unsafe extern "C" fn zwaan_ec_policy_compute_ple_footprint(
    host: *const ZwaanHostMemC,
    ple_table_bytes: u64,
    non_ple_ram_bytes: u64,
    moe_expert_ram_bytes: u64,
    explicit_cache_budget_bytes: u64,
    out: *mut ZwaanPleFootprintC,
) -> i32 {
    ffi_guard(-1, || {
        let (Some(h), Some(o)) = (host.as_ref(), out.as_mut()) else {
            return -1;
        };
        let fp = compute_ple_memory_footprint(
            &HostMemorySnapshot::from(h),
            ple_table_bytes,
            non_ple_ram_bytes,
            moe_expert_ram_bytes,
            explicit_cache_budget_bytes,
        );
        let policy_i32 = match fp.decision.policy {
            PleResidencyPolicy::RamResident => 0,
            PleResidencyPolicy::StorageBackedBoundedCache => 1,
        };
        *o = ZwaanPleFootprintC {
            policy: policy_i32,
            os_reserve_bytes: fp.decision.os_reserve_bytes,
            spare_ram_bytes: fp.decision.spare_ram_bytes,
            cache_budget_bytes: fp.decision.cache_budget_bytes,
            reason: static_reason_cstr(fp.decision.reason),
            ple_table_bytes: fp.ple_table_bytes,
            non_ple_ram_bytes: fp.non_ple_ram_bytes,
            moe_expert_ram_bytes: fp.moe_expert_ram_bytes,
            ram_required_resident_bytes: fp.ram_required_resident_bytes,
            ram_required_storage_bytes: fp.ram_required_storage_bytes,
            effective_ram_required_bytes: fp.effective_ram_required_bytes,
        };
        0
    })
}
