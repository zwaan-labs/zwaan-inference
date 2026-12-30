//! Canonical host-memory snapshot & pressure thresholds shared across
//! `zwaan-engine-core` and `zwaan-core` (synchronized 1:1 with `zwaan_admission.h`).

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

pub const PSI_SOME_ELEV_ENTER: f64 = 15.0;
pub const PSI_SOME_ELEV_EXIT: f64 = 10.0;
pub const PSI_FULL_ELEV_ENTER: f64 = 5.0;
pub const PSI_FULL_ELEV_EXIT: f64 = 3.0;
pub const PSI_SOME_CRIT_ENTER: f64 = 35.0;
pub const PSI_SOME_CRIT_EXIT: f64 = 15.0;
pub const PSI_FULL_CRIT_ENTER: f64 = 15.0;
pub const PSI_FULL_CRIT_EXIT: f64 = 5.0;
pub const RESERVE_ELEV_ENTER_RATIO: f64 = 0.25;
pub const RESERVE_ELEV_EXIT_RATIO: f64 = 0.50;
pub const RESERVE_CRIT_EXIT_RATIO: f64 = 0.25;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[repr(i32)]
pub enum HostPressureLevel {
    #[default]
    Normal = 0,
    Elevated = 1,
    Critical = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum PleResidencyPolicy {
    RamResident,
    #[default]
    StorageBackedBoundedCache,
}

/// Host memory snapshot mirroring `ZwaanHostMemorySnapshot`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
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
