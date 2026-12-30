//! Joint Host RAM + VRAM 3-tier Engram/PLE budget planner
//! (ported from `engine/src/zwaan_engram_budget.cpp`).
//!
//! Arbitration order:
//! - VRAM: non-EC required -> ExpertCache -> optional Tier 0 hot-row surplus
//! - RAM:  OS/KV/non-PLE/MoE/ring floors -> Tier 1 RAM-head (swap/zram/PSI/commit/fault guarded)
//!   -> Tier 2 SSD-tail CLOCK cache

use serde::{Deserialize, Serialize};

use crate::adaptive_control::{
    PSI_FULL_CRIT_ENTER, PSI_FULL_ELEV_ENTER, PSI_SOME_CRIT_ENTER, PSI_SOME_ELEV_ENTER,
    RESERVE_ELEV_ENTER_RATIO,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[repr(i32)]
pub enum HostPressureLevel {
    #[default]
    Normal = 0,
    Elevated = 1,
    Critical = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PleResidencyPolicy {
    RamResident,
    #[default]
    StorageBackedBoundedCache,
}

/// Host memory snapshot mirroring `ZwaanHostMemorySnapshot`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HostMemorySnapshot {
    pub mem_total_bytes: u64,
    pub mem_free_bytes: u64,
    pub mem_available_bytes: u64,
    pub file_cached_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_free_bytes: u64,
    pub swap_breakdown_available: bool,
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
    pub psi_available: bool,
}

impl Default for HostMemorySnapshot {
    fn default() -> Self {
        Self {
            mem_total_bytes: 0,
            mem_free_bytes: 0,
            mem_available_bytes: 0,
            file_cached_bytes: 0,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
            swap_breakdown_available: false,
            zram_swap_total_bytes: 0,
            zram_swap_free_bytes: 0,
            zram_compr_bytes: 0,
            disk_swap_total_bytes: 0,
            disk_swap_free_bytes: 0,
            proc_vmswap_bytes: 0,
            cgroup_limit_bytes: 0,
            cgroup_current_bytes: 0,
            cgroup_inactive_file_bytes: 0,
            win_commit_limit_bytes: 0,
            win_commit_avail_bytes: 0,
            darwin_pressure_level: -1,
            psi_some_avg10: 0.0,
            psi_full_avg10: 0.0,
            psi_available: false,
        }
    }
}

impl HostMemorySnapshot {
    pub fn effective_available_bytes(&self) -> u64 {
        let mut avail = self.mem_available_bytes;
        if self.cgroup_limit_bytes > 0 {
            let cg_free = self
                .cgroup_limit_bytes
                .saturating_sub(self.cgroup_current_bytes);
            let cg_avail = self
                .cgroup_limit_bytes
                .min(cg_free.saturating_add(self.cgroup_inactive_file_bytes));
            avail = if avail > 0 {
                avail.min(cg_avail)
            } else {
                cg_avail
            };
        }
        avail
    }

    pub fn dynamic_os_reserve_bytes(&self, explicit_reserve_bytes: u64) -> u64 {
        if explicit_reserve_bytes > 0 {
            return explicit_reserve_bytes;
        }
        let mut effective_total = self.mem_total_bytes;
        if self.cgroup_limit_bytes > 0
            && (effective_total == 0 || self.cgroup_limit_bytes < effective_total)
        {
            effective_total = self.cgroup_limit_bytes;
        }
        const MIN_RESERVE: u64 = 256u64 << 20;
        const MAX_RESERVE: u64 = 2048u64 << 20;
        if effective_total == 0 {
            return MIN_RESERVE;
        }
        ((effective_total / 100).saturating_mul(6)).clamp(MIN_RESERVE, MAX_RESERVE)
    }

    pub fn pressure_level(&self, explicit_reserve_bytes: u64) -> HostPressureLevel {
        let eff_avail = self.effective_available_bytes();
        let reserve = self.dynamic_os_reserve_bytes(explicit_reserve_bytes);
        let elev_enter_bytes =
            reserve.saturating_add((reserve as f64 * RESERVE_ELEV_ENTER_RATIO) as u64);
        let psi_crit = self.psi_available
            && (self.psi_full_avg10 >= PSI_FULL_CRIT_ENTER
                || self.psi_some_avg10 >= PSI_SOME_CRIT_ENTER);
        let psi_elev = self.psi_available
            && (self.psi_full_avg10 >= PSI_FULL_ELEV_ENTER
                || self.psi_some_avg10 >= PSI_SOME_ELEV_ENTER);
        let swap_crit = if self.swap_breakdown_available {
            let disk_swap_crit = self.disk_swap_total_bytes > 0
                && self.disk_swap_free_bytes < (self.disk_swap_total_bytes / 8);
            let zram_ram_crit =
                self.mem_total_bytes > 0 && self.zram_compr_bytes > (self.mem_total_bytes / 4);
            let zram_slot_crit = self.zram_swap_total_bytes > 0
                && self.zram_swap_free_bytes < (256u64 << 20).min(self.zram_swap_total_bytes / 16);
            disk_swap_crit || zram_ram_crit || zram_slot_crit
        } else {
            self.swap_total_bytes > 0 && self.swap_free_bytes < (self.swap_total_bytes / 8)
        };
        let swap_elev_thresh = if self.mem_total_bytes > 0 {
            (32u64 << 20).max(self.mem_total_bytes / 256)
        } else {
            64u64 << 20
        };
        let swap_elev = self.proc_vmswap_bytes > swap_elev_thresh;
        let commit_crit = self.win_commit_limit_bytes > 0 && self.win_commit_avail_bytes < reserve;
        let commit_elev =
            self.win_commit_limit_bytes > 0 && self.win_commit_avail_bytes < elev_enter_bytes;
        let darwin_crit = self.darwin_pressure_level >= 4;
        let darwin_elev = self.darwin_pressure_level == 2;

        if psi_crit
            || swap_crit
            || commit_crit
            || darwin_crit
            || (eff_avail > 0 && eff_avail < reserve)
        {
            HostPressureLevel::Critical
        } else if psi_elev
            || swap_elev
            || commit_elev
            || darwin_elev
            || (eff_avail > 0 && eff_avail < elev_enter_bytes)
        {
            HostPressureLevel::Elevated
        } else {
            HostPressureLevel::Normal
        }
    }
}

fn is_swap_thrash_risk(h: &HostMemorySnapshot, reserve: u64) -> bool {
    if h.psi_available && h.psi_full_avg10 >= PSI_FULL_CRIT_ENTER {
        return true;
    }
    if h.mem_total_bytes > 0 && h.zram_compr_bytes > (h.mem_total_bytes / 4) {
        return true;
    }
    if h.swap_breakdown_available {
        if h.disk_swap_total_bytes > 0 && h.disk_swap_free_bytes < (h.disk_swap_total_bytes / 8) {
            return true;
        }
    } else if h.swap_total_bytes > 0 && h.swap_free_bytes < (h.swap_total_bytes / 8) {
        return true;
    }
    if h.win_commit_limit_bytes > 0 && h.win_commit_avail_bytes < reserve.saturating_add(reserve) {
        return true;
    }
    h.darwin_pressure_level >= 4
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EngramTierInput {
    pub host_mem: HostMemorySnapshot,
    pub free_vram_bytes: u64,
    pub total_vram_bytes: u64,
    pub non_ple_host_bytes: u64,
    pub moe_expert_host_bytes: u64,
    pub kv_host_reserve_bytes: u64,
    pub vram_non_ec_required_bytes: u64,
    pub expert_cache_demand_bytes: u64,
    pub engram_table_bytes: u64,
    pub ring_slab_bytes: u64,
    pub explicit_head_bytes: u64,
    pub explicit_cache_bytes: u64,
    pub explicit_vram_bytes: u64,
    pub min_cache_bytes: u64,
    pub max_cache_bytes: u64,
    pub min_vram_hot_bytes: u64,
    pub major_faults_delta: u64,
    pub major_faults_demote_thresh: u64,
    pub gpu_supports_raw_quant: bool,
    pub pressure_override: Option<HostPressureLevel>,
}

impl Default for EngramTierInput {
    fn default() -> Self {
        Self {
            host_mem: HostMemorySnapshot::default(),
            free_vram_bytes: 0,
            total_vram_bytes: 0,
            non_ple_host_bytes: 0,
            moe_expert_host_bytes: 0,
            kv_host_reserve_bytes: 0,
            vram_non_ec_required_bytes: 0,
            expert_cache_demand_bytes: 0,
            engram_table_bytes: 0,
            ring_slab_bytes: 0,
            explicit_head_bytes: 0,
            explicit_cache_bytes: 0,
            explicit_vram_bytes: 0,
            min_cache_bytes: 64u64 << 20,
            max_cache_bytes: 512u64 << 20,
            min_vram_hot_bytes: 16u64 << 20,
            major_faults_delta: 0,
            major_faults_demote_thresh: 1024,
            gpu_supports_raw_quant: false,
            pressure_override: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramTierPlan {
    pub policy: PleResidencyPolicy,
    pub os_reserve_bytes: u64,
    pub spare_ram_bytes: u64,
    pub vram_expert_cache_bytes: u64,
    pub vram_engram_hot_bytes: u64,
    pub ram_head_bytes: u64,
    pub ssd_cache_bytes: u64,
    pub ring_slab_bytes: u64,
    pub swap_blocked_tier1: bool,
    pub major_fault_demoted: bool,
    pub reason: &'static str,
}

pub fn plan_joint_host_vram_tiers(input: &EngramTierInput) -> EngramTierPlan {
    let os_reserve_bytes = input.host_mem.dynamic_os_reserve_bytes(0);
    let mut out = EngramTierPlan {
        policy: PleResidencyPolicy::StorageBackedBoundedCache,
        os_reserve_bytes,
        spare_ram_bytes: 0,
        vram_expert_cache_bytes: 0,
        vram_engram_hot_bytes: 0,
        ram_head_bytes: 0,
        ssd_cache_bytes: 0,
        ring_slab_bytes: input.ring_slab_bytes,
        swap_blocked_tier1: false,
        major_fault_demoted: false,
        reason: "uninitialized",
    };

    let vram_after_base = input
        .free_vram_bytes
        .saturating_sub(input.vram_non_ec_required_bytes);
    out.vram_expert_cache_bytes = vram_after_base.min(input.expert_cache_demand_bytes);
    let vram_surplus = vram_after_base.saturating_sub(out.vram_expert_cache_bytes);
    let ec_fully_served = out.vram_expert_cache_bytes >= input.expert_cache_demand_bytes;
    if input.engram_table_bytes > 0
        && input.gpu_supports_raw_quant
        && ec_fully_served
        && vram_surplus >= input.min_vram_hot_bytes
    {
        let want_v = if input.explicit_vram_bytes > 0 {
            input.explicit_vram_bytes.min(input.engram_table_bytes)
        } else {
            (vram_surplus / 2).min(input.engram_table_bytes)
        };
        if want_v >= input.min_vram_hot_bytes && want_v <= vram_surplus {
            out.vram_engram_hot_bytes = want_v;
        }
    }

    let eff_avail = input.host_mem.effective_available_bytes();
    let host_floor = input
        .non_ple_host_bytes
        .saturating_add(input.moe_expert_host_bytes)
        .saturating_add(input.kv_host_reserve_bytes)
        .saturating_add(input.ring_slab_bytes)
        .saturating_add(os_reserve_bytes);
    out.spare_ram_bytes = eff_avail.saturating_sub(host_floor);

    if input.engram_table_bytes == 0 {
        out.policy = PleResidencyPolicy::RamResident;
        out.reason = "no_engram_table";
        return out;
    }

    let pressure = input
        .pressure_override
        .unwrap_or_else(|| input.host_mem.pressure_level(0));
    let mf_demote = input.major_faults_demote_thresh > 0
        && input.major_faults_delta >= input.major_faults_demote_thresh;
    out.major_fault_demoted = mf_demote;
    out.swap_blocked_tier1 = is_swap_thrash_risk(&input.host_mem, os_reserve_bytes);

    if pressure == HostPressureLevel::Critical {
        out.policy = PleResidencyPolicy::StorageBackedBoundedCache;
        out.reason = "host_pressure_critical_uncached";
        return out;
    }
    if eff_avail == 0 {
        out.policy = PleResidencyPolicy::StorageBackedBoundedCache;
        out.ssd_cache_bytes = if input.explicit_cache_bytes > 0 {
            input.explicit_cache_bytes.min(input.engram_table_bytes)
        } else {
            0
        };
        out.reason = "ram_availability_unknown";
        return out;
    }

    let headroom_for_tiers = out.spare_ram_bytes.saturating_sub(os_reserve_bytes);
    if pressure == HostPressureLevel::Normal
        && !out.swap_blocked_tier1
        && !mf_demote
        && headroom_for_tiers >= input.engram_table_bytes
        && input.explicit_head_bytes == 0
        && input.explicit_cache_bytes == 0
    {
        out.policy = PleResidencyPolicy::RamResident;
        out.ram_head_bytes = input.engram_table_bytes;
        out.reason = "ram_rich_resident";
        return out;
    }

    let mut max_head_room = headroom_for_tiers;
    if input.host_mem.win_commit_limit_bytes > 0 {
        let commit_margin = os_reserve_bytes.saturating_add(os_reserve_bytes);
        let commit_spare = input
            .host_mem
            .win_commit_avail_bytes
            .saturating_sub(commit_margin);
        max_head_room = max_head_room.min(commit_spare);
    }
    let allow_tier1 =
        pressure == HostPressureLevel::Normal && !out.swap_blocked_tier1 && !mf_demote;
    let min_t2 = input.min_cache_bytes.min(input.engram_table_bytes);
    if allow_tier1 && max_head_room > min_t2 {
        let avail_for_head = max_head_room.saturating_sub(min_t2);
        let want_head = if input.explicit_head_bytes > 0 {
            input.explicit_head_bytes.min(input.engram_table_bytes)
        } else {
            (avail_for_head / 2).min(input.engram_table_bytes)
        };
        out.ram_head_bytes = want_head.min(avail_for_head);
    }

    let rem_table = input.engram_table_bytes.saturating_sub(out.ram_head_bytes);
    let rem_spare = out.spare_ram_bytes.saturating_sub(out.ram_head_bytes);
    let hi = input.min_cache_bytes.max(input.max_cache_bytes);
    let mut t2 = if input.explicit_cache_bytes > 0 {
        input.explicit_cache_bytes.min(rem_table)
    } else if rem_spare >= input.min_cache_bytes {
        (rem_spare / 16).clamp(input.min_cache_bytes, hi)
    } else if rem_spare > 0 {
        hi.min(rem_spare / 2)
    } else {
        0
    };
    if pressure == HostPressureLevel::Elevated {
        t2 /= 2;
    }
    out.ssd_cache_bytes = t2.min(rem_table);
    out.policy = PleResidencyPolicy::StorageBackedBoundedCache;
    out.reason = if mf_demote {
        "major_fault_demoted_tier1"
    } else if out.swap_blocked_tier1 {
        "swap_guard_blocked_tier1"
    } else if pressure == HostPressureLevel::Elevated {
        "host_pressure_elevated_shrunk"
    } else if out.ram_head_bytes > 0 {
        "ram_head_plus_ssd_tail"
    } else if out.ssd_cache_bytes > 0 {
        "ssd_tail_bounded_cache"
    } else {
        "oversubscribed_uncached"
    };
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn joint_tier_planner_matches_engram_async_io_contract() {
        // 1. RAM-rich -> RamResident + optional VRAM Tier 0 ONLY after EC demand satisfied.
        let mut rich = EngramTierInput {
            host_mem: HostMemorySnapshot {
                mem_total_bytes: 64 * GIB,
                mem_available_bytes: 56 * GIB,
                ..HostMemorySnapshot::default()
            },
            free_vram_bytes: 12 * GIB,
            total_vram_bytes: 16 * GIB,
            vram_non_ec_required_bytes: 4 * GIB,
            expert_cache_demand_bytes: 6 * GIB,
            engram_table_bytes: GIB,
            gpu_supports_raw_quant: true,
            ..EngramTierInput::default()
        };
        let p = plan_joint_host_vram_tiers(&rich);
        assert_eq!(p.policy, PleResidencyPolicy::RamResident);
        assert_eq!(p.ram_head_bytes, GIB);
        assert_eq!(p.vram_expert_cache_bytes, 6 * GIB);
        assert_eq!(p.vram_engram_hot_bytes, GIB);

        rich.expert_cache_demand_bytes = 10 * GIB;
        let p_ec = plan_joint_host_vram_tiers(&rich);
        assert_eq!(p_ec.vram_expert_cache_bytes, 8 * GIB);
        assert_eq!(p_ec.vram_engram_hot_bytes, 0);

        rich.expert_cache_demand_bytes = 6 * GIB;
        rich.gpu_supports_raw_quant = false;
        assert_eq!(plan_joint_host_vram_tiers(&rich).vram_engram_hot_bytes, 0);

        // 2. Partial RAM -> RAM-head + SSD-tail split.
        let partial = EngramTierInput {
            host_mem: HostMemorySnapshot {
                mem_total_bytes: 32 * GIB,
                mem_available_bytes: 24 * GIB,
                ..HostMemorySnapshot::default()
            },
            moe_expert_host_bytes: 12 * GIB,
            engram_table_bytes: 11 * GIB,
            ring_slab_bytes: 8 * MIB,
            ..EngramTierInput::default()
        };
        let pp = plan_joint_host_vram_tiers(&partial);
        assert_eq!(pp.policy, PleResidencyPolicy::StorageBackedBoundedCache);
        assert!(pp.ram_head_bytes > 0 && pp.ram_head_bytes < partial.engram_table_bytes);
        assert!(pp.ssd_cache_bytes >= 64 * MIB && pp.ssd_cache_bytes <= 512 * MIB);
        assert!(!pp.swap_blocked_tier1 && !pp.major_fault_demoted);

        // 3. Swap / zram / Win32 commit / major-fault guards block Tier 1 cleanly.
        let check_tier1_blocked =
            |mut input: EngramTierInput, expect_swap: bool, expect_mf: bool| {
                input.moe_expert_host_bytes = 4 * GIB;
                input.engram_table_bytes = 20 * GIB;
                let res = plan_joint_host_vram_tiers(&input);
                assert_eq!(res.ram_head_bytes, 0);
                if expect_swap {
                    assert!(res.swap_blocked_tier1);
                }
                if expect_mf {
                    assert!(res.major_fault_demoted);
                }
            };
        check_tier1_blocked(
            EngramTierInput {
                host_mem: HostMemorySnapshot {
                    mem_total_bytes: 32 * GIB,
                    mem_available_bytes: 24 * GIB,
                    zram_compr_bytes: 9 * GIB,
                    ..HostMemorySnapshot::default()
                },
                ..EngramTierInput::default()
            },
            true,
            false,
        );
        check_tier1_blocked(
            EngramTierInput {
                host_mem: HostMemorySnapshot {
                    mem_total_bytes: 32 * GIB,
                    mem_available_bytes: 24 * GIB,
                    swap_breakdown_available: true,
                    disk_swap_total_bytes: 4 * GIB,
                    disk_swap_free_bytes: 256 * MIB,
                    ..HostMemorySnapshot::default()
                },
                ..EngramTierInput::default()
            },
            true,
            false,
        );
        check_tier1_blocked(
            EngramTierInput {
                host_mem: HostMemorySnapshot {
                    mem_total_bytes: 32 * GIB,
                    mem_available_bytes: 24 * GIB,
                    win_commit_limit_bytes: 32 * GIB,
                    win_commit_avail_bytes: 512 * MIB,
                    ..HostMemorySnapshot::default()
                },
                ..EngramTierInput::default()
            },
            true,
            false,
        );
        check_tier1_blocked(
            EngramTierInput {
                host_mem: HostMemorySnapshot {
                    mem_total_bytes: 32 * GIB,
                    mem_available_bytes: 24 * GIB,
                    ..HostMemorySnapshot::default()
                },
                major_faults_delta: 2048,
                major_faults_demote_thresh: 1024,
                ..EngramTierInput::default()
            },
            false,
            true,
        );

        // 4. Critical zeroes both Tier 1 and Tier 2; Elevated shrinks Tier 2.
        let mut press = EngramTierInput {
            host_mem: HostMemorySnapshot {
                mem_total_bytes: 32 * GIB,
                mem_available_bytes: 24 * GIB,
                ..HostMemorySnapshot::default()
            },
            moe_expert_host_bytes: 4 * GIB,
            engram_table_bytes: 24 * GIB,
            pressure_override: Some(HostPressureLevel::Normal),
            ..EngramTierInput::default()
        };
        let pn = plan_joint_host_vram_tiers(&press);
        press.pressure_override = Some(HostPressureLevel::Elevated);
        let pe = plan_joint_host_vram_tiers(&press);
        press.pressure_override = Some(HostPressureLevel::Critical);
        let pc = plan_joint_host_vram_tiers(&press);
        assert_eq!(pn.policy, PleResidencyPolicy::StorageBackedBoundedCache);
        assert!(pn.ram_head_bytes > 0);
        assert_eq!(pe.ram_head_bytes, 0);
        assert!(pe.ssd_cache_bytes > 0 && pe.ssd_cache_bytes < pn.ssd_cache_bytes);
        assert_eq!(pc.ram_head_bytes, 0);
        assert_eq!(pc.ssd_cache_bytes, 0);
    }
}
