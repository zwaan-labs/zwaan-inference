//! Canonical VRAM/Host-RAM admission and 11-bucket resource budget evaluator
//! (single owner across Rust and C++ engine).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use super::host_mem::{HostMemorySnapshot, HostPressureLevel, PSI_FULL_CRIT_ENTER};

pub const DEFAULT_FILE_RESIDENCY_FRAC: f64 = 0.85;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[repr(i32)]
pub enum ExecutionPlanKind {
    Reject = -1,
    #[default]
    BatchMajor = 0,
    P3Single = 1,
    P3Double = 2,
}

pub fn dynamic_vram_floor(
    free_vram: u64,
    total_vram: u64,
    buft_alignment: u64,
    n_allocs: u64,
    configured_margin: u64,
    margin_explicit: bool,
) -> u64 {
    if margin_explicit {
        return configured_margin;
    }
    const MIN_DRIVER_FLOOR: u64 = 32u64 << 20;
    const MAX_DRIVER_FLOOR: u64 = 512u64 << 20;
    let align_pad = n_allocs.saturating_mul(buft_alignment.max(2u64 << 20));
    let proportional = if total_vram > 0 {
        (total_vram / 1000).saturating_mul(35)
    } else if free_vram > 0 {
        (free_vram / 100).saturating_mul(12)
    } else {
        0
    };
    let dynamic_floor = proportional
        .saturating_add(align_pad)
        .clamp(MIN_DRIVER_FLOOR, MAX_DRIVER_FLOOR);
    if configured_margin > 0 {
        configured_margin.min(dynamic_floor)
    } else {
        dynamic_floor
    }
}

pub fn plan_separated_vram_budget(
    free_vram: u64,
    total_vram: u64,
    shared_expert_bytes: u64,
    full_kv_bytes: u64,
    buft_alignment: u64,
    configured_margin: u64,
    margin_explicit: bool,
) -> u64 {
    let base_budget = free_vram.saturating_sub(configured_margin);
    if margin_explicit {
        return base_budget;
    }
    let kv_floor = dynamic_vram_floor(
        free_vram,
        total_vram,
        buft_alignment,
        2,
        configured_margin,
        false,
    );
    if full_kv_bytes > base_budget && free_vram >= full_kv_bytes.saturating_add(kv_floor) {
        return full_kv_bytes.max(shared_expert_bytes);
    }
    let transient_floor = dynamic_vram_floor(
        free_vram,
        total_vram,
        buft_alignment,
        1,
        configured_margin,
        false,
    );
    if shared_expert_bytes > base_budget
        && free_vram >= shared_expert_bytes.saturating_add(transient_floor)
    {
        return shared_expert_bytes;
    }
    base_budget
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct P3AdmissionInput {
    pub free_vram_bytes: u64,
    pub total_vram_bytes: u64,
    pub buft_alignment: u64,
    pub configured_vram_margin: u64,
    pub vram_margin_explicit: bool,
    pub persistent_kv_bytes: u64,
    pub p3_slot_bytes: u64,
    pub slot0_already_backed: bool,
    pub slot1_already_backed: bool,
    pub compute_workspace_p3_bytes: u64,
    pub compute_workspace_batch_bytes: u64,
    pub has_async_dma: bool,
    pub explicit_p3_buffers: i32,
    pub n_moe_layers: i32,
    pub n_tokens: u32,
    pub n_ubatch: u32,
    pub host_mem: HostMemorySnapshot,
    pub explicit_ram_reserve_bytes: u64,
    pub moe_host_total_bytes: u64,
    pub moe_is_file_mapped: bool,
    pub moe_residency_frac: f64,
    pub ple_active_bytes: u64,
    pub hidden_state_staging_bytes: u64,
    pub pinned_dma_bytes: u64,
    pub temp_unrepack_bytes: u64,
    pub batch_major_ram_delta_bytes: u64,
}

impl Default for P3AdmissionInput {
    fn default() -> Self {
        Self {
            free_vram_bytes: 0,
            total_vram_bytes: 0,
            buft_alignment: 256,
            configured_vram_margin: 256u64 << 20,
            vram_margin_explicit: false,
            persistent_kv_bytes: 0,
            p3_slot_bytes: 0,
            slot0_already_backed: false,
            slot1_already_backed: false,
            compute_workspace_p3_bytes: 0,
            compute_workspace_batch_bytes: 0,
            has_async_dma: true,
            explicit_p3_buffers: 0,
            n_moe_layers: 0,
            n_tokens: 0,
            n_ubatch: 512,
            host_mem: HostMemorySnapshot::default(),
            explicit_ram_reserve_bytes: 0,
            moe_host_total_bytes: 0,
            moe_is_file_mapped: false,
            moe_residency_frac: 1.0,
            ple_active_bytes: 0,
            hidden_state_staging_bytes: 0,
            pinned_dma_bytes: 32u64 << 20,
            temp_unrepack_bytes: 0,
            batch_major_ram_delta_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct P3AdmissionDecision {
    pub plan: ExecutionPlanKind,
    pub admitted_buffers: i32,
    pub fallback_budget_valid: bool,
    pub vram_required_bytes: u64,
    pub vram_floor_bytes: u64,
    pub ram_required_bytes: u64,
    pub ram_effective_avail: u64,
    pub ram_os_reserve: u64,
    pub reason: &'static str,
}

pub fn evaluate_p3_admission(input: &P3AdmissionInput) -> P3AdmissionDecision {
    let eff_ram_avail = input.host_mem.effective_available_bytes();
    let os_reserve = input
        .host_mem
        .dynamic_os_reserve_bytes(input.explicit_ram_reserve_bytes);
    let ram_pressure = input
        .host_mem
        .pressure_level(input.explicit_ram_reserve_bytes);

    let slot0_inc = if input.slot0_already_backed {
        0
    } else {
        input.p3_slot_bytes
    };
    let slot1_inc = if input.slot1_already_backed {
        0
    } else {
        input.p3_slot_bytes
    };

    let vram_floor_1 = dynamic_vram_floor(
        input.free_vram_bytes,
        input.total_vram_bytes,
        input.buft_alignment,
        1,
        input.configured_vram_margin,
        input.vram_margin_explicit,
    );
    let vram_floor_2 = dynamic_vram_floor(
        input.free_vram_bytes,
        input.total_vram_bytes,
        input.buft_alignment,
        2,
        input.configured_vram_margin,
        input.vram_margin_explicit,
    );

    let clamped_res = input.moe_residency_frac.clamp(0.0, 1.0);
    let non_resident_moe = if input.moe_is_file_mapped {
        ((1.0 - clamped_res) * input.moe_host_total_bytes as f64).round() as u64
    } else {
        0
    };
    let streaming_window = if input.moe_is_file_mapped {
        non_resident_moe.min(input.p3_slot_bytes.saturating_mul(2))
    } else {
        0
    };
    let p3_ram_single = input
        .hidden_state_staging_bytes
        .saturating_add(input.temp_unrepack_bytes)
        .saturating_add(input.ple_active_bytes)
        .saturating_add(streaming_window);
    let p3_ram_double = p3_ram_single.saturating_add(input.pinned_dma_bytes);

    let ram_fits = |needed: u64| -> bool {
        if eff_ram_avail == 0 {
            return true;
        }
        eff_ram_avail >= os_reserve.saturating_add(needed)
    };
    let vram_fits = |needed: u64, floor: u64| -> bool {
        if input.total_vram_bytes == 0 && input.free_vram_bytes == 0 {
            return true;
        }
        input.free_vram_bytes >= needed.saturating_add(floor)
    };

    let batch_extra_vram = input
        .compute_workspace_batch_bytes
        .saturating_sub(input.compute_workspace_p3_bytes);
    let batch_vram_ok = vram_fits(batch_extra_vram, vram_floor_1);
    let batch_ram_ok = ram_fits(
        input
            .batch_major_ram_delta_bytes
            .saturating_add(input.ple_active_bytes),
    );
    let fallback_budget_valid = batch_vram_ok && batch_ram_ok;

    if input.p3_slot_bytes == 0 {
        return if fallback_budget_valid {
            P3AdmissionDecision {
                plan: ExecutionPlanKind::BatchMajor,
                admitted_buffers: 0,
                fallback_budget_valid,
                vram_required_bytes: 0,
                vram_floor_bytes: 0,
                ram_required_bytes: 0,
                ram_effective_avail: eff_ram_avail,
                ram_os_reserve: os_reserve,
                reason: "no_host_moe_slot",
            }
        } else {
            P3AdmissionDecision {
                plan: ExecutionPlanKind::Reject,
                admitted_buffers: 0,
                fallback_budget_valid,
                vram_required_bytes: 0,
                vram_floor_bytes: 0,
                ram_required_bytes: 0,
                ram_effective_avail: eff_ram_avail,
                ram_os_reserve: os_reserve,
                reason: if !batch_vram_ok {
                    "batch_major_vram_insufficient"
                } else {
                    "batch_major_ram_insufficient"
                },
            }
        };
    }

    let severe_psi_thrash =
        input.host_mem.psi_available && input.host_mem.psi_full_avg10 >= PSI_FULL_CRIT_ENTER;
    let p3_staging_risky_under_pressure = (ram_pressure == HostPressureLevel::Critical)
        && (severe_psi_thrash
            || !ram_fits(p3_ram_single)
            || (eff_ram_avail > 0 && input.hidden_state_staging_bytes > eff_ram_avail / 4));

    if !p3_staging_risky_under_pressure {
        let want_double =
            (input.explicit_p3_buffers != 1) && input.has_async_dma && (input.n_moe_layers >= 2);
        let vram_need_2 = slot0_inc.saturating_add(slot1_inc);
        let vram_ok_2 = vram_fits(vram_need_2, vram_floor_2);
        let ram_ok_2 = ram_fits(p3_ram_double) && (ram_pressure != HostPressureLevel::Critical);

        let single_ubatch_tiny =
            input.n_tokens > 0 && input.n_ubatch > 0 && input.n_tokens <= input.n_ubatch;
        let tight_after_slot1 = (input.total_vram_bytes > 0)
            && (input.free_vram_bytes < vram_need_2.saturating_add(vram_floor_2.saturating_mul(2)));
        let double_beneficial =
            (input.explicit_p3_buffers == 2) || !(single_ubatch_tiny && tight_after_slot1);

        if want_double && vram_ok_2 && ram_ok_2 && double_beneficial {
            return P3AdmissionDecision {
                plan: ExecutionPlanKind::P3Double,
                admitted_buffers: 2,
                fallback_budget_valid,
                vram_required_bytes: vram_need_2,
                vram_floor_bytes: vram_floor_2,
                ram_required_bytes: p3_ram_double,
                ram_effective_avail: eff_ram_avail,
                ram_os_reserve: os_reserve,
                reason: "admitted_p3_double",
            };
        }

        let vram_ok_1 = vram_fits(slot0_inc, vram_floor_1);
        let ram_ok_1 = ram_fits(p3_ram_single);
        if vram_ok_1 && ram_ok_1 {
            let reason = if !want_double {
                if input.explicit_p3_buffers == 1 {
                    "admitted_p3_single_explicit"
                } else if !input.has_async_dma {
                    "admitted_p3_single_no_async_dma"
                } else {
                    "admitted_p3_single_few_layers"
                }
            } else if !vram_ok_2 {
                "admitted_p3_single_slot1_vram_tight"
            } else if !ram_ok_2 {
                "admitted_p3_single_ram_tight"
            } else {
                "admitted_p3_single_low_overlap_benefit"
            };
            return P3AdmissionDecision {
                plan: ExecutionPlanKind::P3Single,
                admitted_buffers: 1,
                fallback_budget_valid,
                vram_required_bytes: slot0_inc,
                vram_floor_bytes: vram_floor_1,
                ram_required_bytes: p3_ram_single,
                ram_effective_avail: eff_ram_avail,
                ram_os_reserve: os_reserve,
                reason,
            };
        }
    }

    if fallback_budget_valid {
        let reason = if p3_staging_risky_under_pressure {
            if severe_psi_thrash {
                "fallback_batch_major_psi_pressure"
            } else {
                "fallback_batch_major_ram_pressure"
            }
        } else if !vram_fits(slot0_inc, vram_floor_1) {
            "fallback_batch_major_vram_tight"
        } else {
            "fallback_batch_major_ram_tight"
        };
        return P3AdmissionDecision {
            plan: ExecutionPlanKind::BatchMajor,
            admitted_buffers: 0,
            fallback_budget_valid,
            vram_required_bytes: batch_extra_vram,
            vram_floor_bytes: vram_floor_1,
            ram_required_bytes: input
                .batch_major_ram_delta_bytes
                .saturating_add(input.ple_active_bytes),
            ram_effective_avail: eff_ram_avail,
            ram_os_reserve: os_reserve,
            reason,
        };
    }

    let reason = if !batch_vram_ok && !batch_ram_ok {
        "reject_vram_and_ram_exhausted"
    } else if !batch_vram_ok {
        "reject_vram_exhausted"
    } else {
        "reject_ram_or_cgroup_exhausted"
    };
    P3AdmissionDecision {
        plan: ExecutionPlanKind::Reject,
        admitted_buffers: 0,
        fallback_budget_valid,
        vram_required_bytes: slot0_inc.min(batch_extra_vram),
        vram_floor_bytes: vram_floor_1,
        ram_required_bytes: input
            .batch_major_ram_delta_bytes
            .saturating_add(input.ple_active_bytes),
        ram_effective_avail: eff_ram_avail,
        ram_os_reserve: os_reserve,
        reason,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ResourceBudget {
    pub is_unified_memory: bool,
    pub kv_on_gpu: bool,
    pub recurrent_on_gpu: bool,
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

impl Default for ResourceBudget {
    fn default() -> Self {
        Self {
            is_unified_memory: false,
            kv_on_gpu: true,
            recurrent_on_gpu: true,
            file_residency_frac: DEFAULT_FILE_RESIDENCY_FRAC,
            resident_model_weights_bytes: 0,
            file_backed_tensor_bytes: 0,
            gpu_weights_bytes: 0,
            kv_cache_bytes: 0,
            recurrent_state_bytes: 0,
            compute_workspace_bytes: 0,
            transient_p3_arena_bytes: 0,
            dma_staging_bytes: 0,
            pinned_host_bytes: 0,
            allocation_overhead_bytes: 0,
            os_user_reserve_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BudgetValidation {
    pub admitted: bool,
    pub vram_required_bytes: u64,
    pub vram_available_bytes: u64,
    pub ram_required_bytes: u64,
    pub ram_available_bytes: u64,
    pub reason: &'static str,
}

pub fn validate_resource_budget(
    b: &ResourceBudget,
    free_vram_bytes: u64,
    total_vram_bytes: u64,
    host_mem: &HostMemorySnapshot,
) -> BudgetValidation {
    let eff_ram = host_mem.effective_available_bytes();
    let os_res = host_mem.dynamic_os_reserve_bytes(b.os_user_reserve_bytes);
    let f_frac = b.file_residency_frac.clamp(0.0, 1.0);
    let file_working = (f_frac * b.file_backed_tensor_bytes as f64).round() as u64;

    if b.is_unified_memory {
        let shared_need = b
            .resident_model_weights_bytes
            .saturating_add(file_working)
            .saturating_add(b.gpu_weights_bytes)
            .saturating_add(b.kv_cache_bytes)
            .saturating_add(b.recurrent_state_bytes)
            .saturating_add(b.compute_workspace_bytes)
            .saturating_add(b.transient_p3_arena_bytes)
            .saturating_add(b.dma_staging_bytes)
            .saturating_add(b.allocation_overhead_bytes);
        let ram_required = shared_need.saturating_add(os_res);
        if eff_ram > 0 && ram_required > eff_ram {
            return BudgetValidation {
                admitted: false,
                vram_required_bytes: 0,
                vram_available_bytes: 0,
                ram_required_bytes: ram_required,
                ram_available_bytes: eff_ram,
                reason: "uma_shared_memory_exceeded",
            };
        }
        return BudgetValidation {
            admitted: true,
            vram_required_bytes: 0,
            vram_available_bytes: 0,
            ram_required_bytes: ram_required,
            ram_available_bytes: eff_ram,
            reason: "admitted_uma",
        };
    }

    let vram_need = b
        .gpu_weights_bytes
        .saturating_add(if b.kv_on_gpu { b.kv_cache_bytes } else { 0 })
        .saturating_add(if b.recurrent_on_gpu {
            b.recurrent_state_bytes
        } else {
            0
        })
        .saturating_add(b.compute_workspace_bytes)
        .saturating_add(b.transient_p3_arena_bytes)
        .saturating_add(b.allocation_overhead_bytes);
    let vram_floor = dynamic_vram_floor(
        free_vram_bytes,
        total_vram_bytes,
        256,
        2,
        b.os_user_reserve_bytes,
        b.os_user_reserve_bytes > 0,
    );
    let ram_need = b
        .resident_model_weights_bytes
        .saturating_add(file_working)
        .saturating_add(if !b.kv_on_gpu { b.kv_cache_bytes } else { 0 })
        .saturating_add(if !b.recurrent_on_gpu {
            b.recurrent_state_bytes
        } else {
            0
        })
        .saturating_add(b.dma_staging_bytes)
        .saturating_add(b.pinned_host_bytes);

    let vram_required = vram_need.saturating_add(if vram_need > 0 { vram_floor } else { 0 });
    let ram_required = ram_need.saturating_add(os_res);

    if vram_need > 0
        && (total_vram_bytes > 0 || free_vram_bytes > 0)
        && vram_required > free_vram_bytes
    {
        return BudgetValidation {
            admitted: false,
            vram_required_bytes: vram_required,
            vram_available_bytes: free_vram_bytes,
            ram_required_bytes: ram_required,
            ram_available_bytes: eff_ram,
            reason: "discrete_vram_exceeded",
        };
    }
    if ram_need > 0 && eff_ram > 0 && ram_required > eff_ram {
        return BudgetValidation {
            admitted: false,
            vram_required_bytes: vram_required,
            vram_available_bytes: free_vram_bytes,
            ram_required_bytes: ram_required,
            ram_available_bytes: eff_ram,
            reason: "discrete_host_ram_exceeded",
        };
    }
    BudgetValidation {
        admitted: true,
        vram_required_bytes: vram_required,
        vram_available_bytes: free_vram_bytes,
        ram_required_bytes: ram_required,
        ram_available_bytes: eff_ram,
        reason: "admitted_discrete",
    }
}
