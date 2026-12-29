//! Hardware-adaptive scheduler policy, dynamic chunk sizing, and lock-free safety-floor headroom (Z7.3).
//!
//! Zero hardcoded GPU model names. Zero UMA double-counting: when `is_unified_memory == true`,
//! host RAM and GPU VRAM share one pool and are never summed. Explicit user overrides always win
//! and conflicting hard invariants fail closed instead of silently mutating settings.

use std::sync::atomic::{fence, AtomicBool, AtomicI64, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use super::preemption::PreemptionMode;
use super::types::SchedulerConfig;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const HOST_MIN_FLOOR_BYTES: u64 = 256 * MIB;
const HOST_MAX_FLOOR_BYTES: u64 = 2048 * MIB;
const DISCRETE_MIN_VRAM_FLOOR_BYTES: u64 = 256 * MIB;
const DISCRETE_MAX_VRAM_FLOOR_BYTES: u64 = 2048 * MIB;
const UNKNOWN_HEADROOM: i64 = i64::MIN;

/// Three-band memory pressure state shared with Z7.5 closed-loop resource adaptation.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PressureBand {
    #[default]
    Normal = 0,
    Elevated = 1,
    Critical = 2,
}

impl PressureBand {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Elevated,
            2 => Self::Critical,
            _ => Self::Normal,
        }
    }

    pub fn chunk_scale_pct(self) -> usize {
        match self {
            Self::Normal => 100,
            Self::Elevated => 50,
            Self::Critical => 25,
        }
    }
}

/// Immutable Copy snapshot of live `SafetyFloorTracker` headroom read lock-free in admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SafetyFloorHeadroomSnapshot {
    pub pressure_band: PressureBand,
    pub host_headroom_bytes: Option<i64>,
    pub vram_headroom_bytes: Option<i64>,
    pub swap_headroom_bytes: Option<i64>,
    pub is_unified_memory: bool,
    pub has_discrete_vram: bool,
    pub update_seq: u64,
}

impl SafetyFloorHeadroomSnapshot {
    /// True when live safety-floor headroom permits admitting a new request.
    /// UMA never checks discrete `vram_headroom_bytes` separately and never sums host + VRAM.
    #[inline]
    pub fn allows_admission(&self) -> bool {
        if self.pressure_band == PressureBand::Critical {
            return false;
        }
        if self.host_headroom_bytes.is_some_and(|h| h < 0) {
            return false;
        }
        if !self.is_unified_memory
            && self.has_discrete_vram
            && self.vram_headroom_bytes.is_some_and(|v| v < 0)
        {
            return false;
        }
        if self.swap_headroom_bytes.is_some_and(|s| s < 0) {
            return false;
        }
        true
    }
}

/// Wait-free reader / mutex-serialized writer seqlock headroom bridge allowing
/// `SafetyFloorTracker` updates outside the hot loop to throttle scheduler admission
/// and chunk sizing without holding any mutex on the read path or returning torn snapshots.
pub struct SafetyFloorHeadroom {
    writer_lock: Mutex<()>,
    pressure_band: AtomicU8,
    host_headroom: AtomicI64,
    vram_headroom: AtomicI64,
    swap_headroom: AtomicI64,
    is_unified_memory: AtomicBool,
    has_discrete_vram: AtomicBool,
    /// Even = committed snapshot, odd = write in progress.
    update_seq: AtomicU64,
}

impl Default for SafetyFloorHeadroom {
    fn default() -> Self {
        Self::new()
    }
}

impl SafetyFloorHeadroom {
    pub fn new() -> Self {
        Self {
            writer_lock: Mutex::new(()),
            pressure_band: AtomicU8::new(PressureBand::Normal as u8),
            host_headroom: AtomicI64::new(UNKNOWN_HEADROOM),
            vram_headroom: AtomicI64::new(UNKNOWN_HEADROOM),
            swap_headroom: AtomicI64::new(UNKNOWN_HEADROOM),
            is_unified_memory: AtomicBool::new(false),
            has_discrete_vram: AtomicBool::new(false),
            update_seq: AtomicU64::new(0),
        }
    }

    /// Publish a coherent headroom snapshot. Caller-supplied `snap.update_seq` is ignored;
    /// `snapshot().update_seq` returns the monotonic committed seqlock generation (`seq >> 1`).
    pub fn update(&self, snap: SafetyFloorHeadroomSnapshot) {
        let vram_val = if snap.is_unified_memory || !snap.has_discrete_vram {
            UNKNOWN_HEADROOM
        } else {
            encode_headroom(snap.vram_headroom_bytes)
        };
        let _guard = self.writer_lock.lock().unwrap_or_else(|e| e.into_inner());
        let seq = self.update_seq.load(Ordering::Relaxed);
        // Transition even -> odd before writing payload so concurrent readers retry cleanly.
        self.update_seq
            .store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.is_unified_memory
            .store(snap.is_unified_memory, Ordering::Relaxed);
        self.has_discrete_vram.store(
            snap.has_discrete_vram && !snap.is_unified_memory,
            Ordering::Relaxed,
        );
        self.host_headroom
            .store(encode_headroom(snap.host_headroom_bytes), Ordering::Relaxed);
        self.vram_headroom.store(vram_val, Ordering::Relaxed);
        self.swap_headroom
            .store(encode_headroom(snap.swap_headroom_bytes), Ordering::Relaxed);
        self.pressure_band
            .store(snap.pressure_band as u8, Ordering::Relaxed);
        // Transition odd -> even with Release to publish all payload updates atomically.
        self.update_seq
            .store(seq.wrapping_add(2), Ordering::Release);
    }

    /// Update directly from raw `(available, floor)` byte pairs matching `SafetyFloorTracker`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_from_floors(
        &self,
        band: PressureBand,
        host_available_bytes: Option<u64>,
        host_floor_bytes: Option<u64>,
        vram_free_bytes: Option<u64>,
        vram_floor_bytes: Option<u64>,
        swap_free_bytes: Option<u64>,
        swap_floor_bytes: Option<u64>,
        is_unified_memory: bool,
        has_discrete_vram: bool,
    ) {
        let diff = |avail: Option<u64>, floor: Option<u64>| match (avail, floor) {
            (Some(a), Some(f)) => {
                let d = (a as i128 - f as i128).clamp((i64::MIN + 1) as i128, i64::MAX as i128);
                Some(d as i64)
            }
            _ => None,
        };
        // On UMA, VRAM shares host RAM — never track discrete VRAM floor or sum pools.
        let vram_hd = if is_unified_memory || !has_discrete_vram {
            None
        } else {
            diff(vram_free_bytes, vram_floor_bytes)
        };
        self.update(SafetyFloorHeadroomSnapshot {
            pressure_band: band,
            host_headroom_bytes: diff(host_available_bytes, host_floor_bytes),
            vram_headroom_bytes: vram_hd,
            swap_headroom_bytes: diff(swap_free_bytes, swap_floor_bytes),
            is_unified_memory,
            has_discrete_vram: has_discrete_vram && !is_unified_memory,
            // Ignored by `update()`; committed generation is assigned by the seqlock.
            update_seq: 0,
        });
    }

    #[inline]
    pub fn snapshot(&self) -> SafetyFloorHeadroomSnapshot {
        loop {
            let seq1 = self.update_seq.load(Ordering::Acquire);
            if (seq1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let is_uma = self.is_unified_memory.load(Ordering::Relaxed);
            let has_disc = self.has_discrete_vram.load(Ordering::Relaxed) && !is_uma;
            let host_hd = decode_headroom(self.host_headroom.load(Ordering::Relaxed));
            let vram_raw = self.vram_headroom.load(Ordering::Relaxed);
            let swap_hd = decode_headroom(self.swap_headroom.load(Ordering::Relaxed));
            let band = PressureBand::from_u8(self.pressure_band.load(Ordering::Relaxed));
            fence(Ordering::Acquire);
            let seq2 = self.update_seq.load(Ordering::Relaxed);
            if seq1 == seq2 {
                return SafetyFloorHeadroomSnapshot {
                    pressure_band: band,
                    host_headroom_bytes: host_hd,
                    vram_headroom_bytes: if has_disc {
                        decode_headroom(vram_raw)
                    } else {
                        None
                    },
                    swap_headroom_bytes: swap_hd,
                    is_unified_memory: is_uma,
                    has_discrete_vram: has_disc,
                    update_seq: seq1 >> 1,
                };
            }
            std::hint::spin_loop();
        }
    }

    #[inline]
    pub fn allows_admission(&self) -> bool {
        self.snapshot().allows_admission()
    }
}

#[inline]
fn encode_headroom(v: Option<i64>) -> i64 {
    match v {
        None => UNKNOWN_HEADROOM,
        Some(n) => n.max(i64::MIN + 1),
    }
}

#[inline]
fn decode_headroom(raw: i64) -> Option<i64> {
    (raw != UNKNOWN_HEADROOM).then_some(raw)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeTier {
    CpuOnly,
    ConstrainedDiscrete,
    MidDiscrete,
    HighDiscrete,
    UnifiedMemory,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SloTargets {
    pub target_ttft_ms: Option<f64>,
    pub target_itl_ms: Option<f64>,
}

/// Explicit user-configured scheduler overrides; never silently mutated by adaptive sizing.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SchedulerOverrides {
    pub max_active_seqs: Option<usize>,
    pub max_batch_tokens: Option<usize>,
    pub prefill_chunk_size: Option<usize>,
    pub n_ubatch: Option<usize>,
    pub enable_mixed_batch: Option<bool>,
    pub conservative_output_reservation: Option<bool>,
    pub preemption_enabled: Option<bool>,
    pub max_preemptions_per_request: Option<u32>,
    pub preemption_mode: Option<PreemptionMode>,
    pub max_queue_depth: Option<usize>,
    pub max_hol_skips: Option<usize>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyOverrideFlags {
    pub max_active_seqs: bool,
    pub max_batch_tokens: bool,
    pub prefill_chunk_size: bool,
    pub n_ubatch: bool,
    pub enable_mixed_batch: bool,
    pub conservative_output_reservation: bool,
    pub preemption_enabled: bool,
    pub max_queue_depth: bool,
    pub max_hol_skips: bool,
}

/// Hardware, model, workload, and SLO inputs for `derive_adaptive_policy`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HardwarePolicyInput {
    pub backend_name: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub gpu_compute_units: Option<u32>,
    pub is_unified_memory: bool,
    pub has_discrete_vram: bool,
    pub gpu_free_vram_bytes: Option<u64>,
    pub gpu_total_vram_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub host_total_bytes: Option<u64>,
    pub vram_floor_bytes: Option<u64>,
    pub host_floor_bytes: Option<u64>,
    pub overhead_already_allocated: bool,
    pub model_weight_gpu_bytes: u64,
    pub model_weight_host_bytes: u64,
    pub compute_workspace_gpu_bytes: u64,
    pub compute_workspace_cpu_bytes: u64,
    pub expert_cache_gpu_bytes: u64,
    pub recurrent_state_gpu_bytes: u64,
    pub recurrent_state_host_bytes: u64,
    pub kv_row_bytes_all_layers: u64,
    pub kv_token_capacity: Option<usize>,
    pub kv_fragmentation_overhead_ratio: f64,
    pub pcie_link_bw_gbs: Option<f64>,
    pub pcie_transfer_cost_weight: f64,
    pub n_ctx: usize,
    pub n_seq_max: usize,
    pub target_context_len: usize,
    pub active_seqs_hint: usize,
    pub prefill_ratio_hint: f64,
    pub is_hybrid_recurrent: bool,
    pub hybrid_checkpoint_verified: bool,
    pub paged_kv: bool,
    pub paged_block_size: u32,
    pub paged_host_blocks: usize,
    pub slo: SloTargets,
    pub overrides: SchedulerOverrides,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptivePolicyRecommendation {
    pub config: SchedulerConfig,
    pub recommended_n_ubatch: usize,
    pub effective_pool_bytes: u64,
    pub effective_kv_budget_bytes: u64,
    pub derived_kv_token_capacity: usize,
    pub pcie_penalty_factor: f64,
    pub host_floor_bytes: u64,
    pub vram_floor_bytes: Option<u64>,
    pub compute_tier: ComputeTier,
    pub applied_overrides: PolicyOverrideFlags,
}

/// Mirror `safety_floor.rs`: `clamp(6% total, 256 MiB, 2048 MiB)`.
fn derive_host_floor(total: Option<u64>, explicit: Option<u64>) -> u64 {
    if let Some(f) = explicit {
        return f;
    }
    match total.filter(|&b| b > 0) {
        Some(t) => ((t / 100).saturating_mul(6)).clamp(HOST_MIN_FLOOR_BYTES, HOST_MAX_FLOOR_BYTES),
        None => HOST_MIN_FLOOR_BYTES,
    }
}

fn derive_vram_floor(total: Option<u64>, explicit: Option<u64>, is_discrete: bool) -> Option<u64> {
    if !is_discrete {
        return None;
    }
    if let Some(f) = explicit {
        return Some(f);
    }
    let derived = match total.filter(|&b| b > 0) {
        Some(t) => ((t / 100).saturating_mul(6))
            .clamp(DISCRETE_MIN_VRAM_FLOOR_BYTES, DISCRETE_MAX_VRAM_FLOOR_BYTES),
        None => DISCRETE_MIN_VRAM_FLOOR_BYTES,
    };
    Some(derived)
}

fn pcie_bw_factor(pcie_link_bw_gbs: Option<f64>) -> f64 {
    match pcie_link_bw_gbs.filter(|b| b.is_finite() && *b > 0.0) {
        Some(bw) if bw < 8.0 => 1.5,
        Some(bw) if bw < 16.0 => 1.25,
        Some(bw) if bw < 32.0 => 1.1,
        _ => 1.0,
    }
}

fn compute_pcie_penalty(input: &HardwarePolicyInput, is_cpu: bool) -> f64 {
    if is_cpu || input.is_unified_memory {
        return 1.0;
    }
    let w = if input.pcie_transfer_cost_weight.is_finite() && input.pcie_transfer_cost_weight > 0.0
    {
        input.pcie_transfer_cost_weight.min(4.0)
    } else {
        0.0
    };
    let bw_factor = pcie_bw_factor(input.pcie_link_bw_gbs);
    if w > 0.0 {
        (1.0 + w * 0.5 * bw_factor).clamp(1.0, 3.0)
    } else {
        1.0
    }
}

fn sanitize_ratio(raw: f64, max: f64) -> f64 {
    if raw.is_finite() {
        raw.clamp(0.0, max)
    } else {
        0.0
    }
}

/// Derive safe, hardware-adaptive scheduler sizing from discovered capabilities and SLO targets.
/// Explicit user overrides always take precedence and conflicting bounds return `Err` instead of
/// silently mutating configuration values.
pub fn derive_adaptive_policy(
    input: &HardwarePolicyInput,
) -> Result<AdaptivePolicyRecommendation, String> {
    let is_cpu = input.backend_name.eq_ignore_ascii_case("cpu")
        || (!input.has_discrete_vram && !input.is_unified_memory);
    let is_uma = input.is_unified_memory && !input.backend_name.eq_ignore_ascii_case("cpu");
    let is_discrete = !is_cpu && !is_uma && input.has_discrete_vram;

    let frag_ratio = sanitize_ratio(input.kv_fragmentation_overhead_ratio, 0.95);
    let prefill_ratio = sanitize_ratio(input.prefill_ratio_hint, 1.0);
    let host_floor_bytes = derive_host_floor(input.host_total_bytes, input.host_floor_bytes);
    let vram_floor_bytes = derive_vram_floor(
        input.gpu_total_vram_bytes,
        input.vram_floor_bytes,
        is_discrete,
    );

    let gpu_overhead = input
        .model_weight_gpu_bytes
        .saturating_add(input.compute_workspace_gpu_bytes)
        .saturating_add(input.expert_cache_gpu_bytes)
        .saturating_add(input.recurrent_state_gpu_bytes);
    let host_overhead = input
        .model_weight_host_bytes
        .saturating_add(input.compute_workspace_cpu_bytes)
        .saturating_add(input.recurrent_state_host_bytes);

    // UMA invariant: never sum host_available_bytes + gpu_free_vram_bytes!
    let (effective_pool_bytes, effective_kv_budget_bytes, pool_ref_total_bytes, tier) = if is_uma {
        let single_pool = match (input.host_available_bytes, input.gpu_free_vram_bytes) {
            (Some(h), Some(g)) => h.min(g),
            (Some(h), None) => h,
            (None, Some(g)) => g,
            (None, None) => 0,
        };
        let after_floor = single_pool.saturating_sub(host_floor_bytes);
        let after_overhead = if input.overhead_already_allocated {
            after_floor
        } else {
            after_floor
                .saturating_sub(gpu_overhead)
                .saturating_sub(host_overhead)
        };
        let kv_bytes = ((after_overhead as f64) * (1.0 - frag_ratio)).floor() as u64;
        let ref_total = input
            .host_total_bytes
            .or(input.gpu_total_vram_bytes)
            .unwrap_or(single_pool);
        (after_floor, kv_bytes, ref_total, ComputeTier::UnifiedMemory)
    } else if is_discrete {
        let vram_free = input.gpu_free_vram_bytes.unwrap_or(0);
        let vram_floor = vram_floor_bytes.unwrap_or(DISCRETE_MIN_VRAM_FLOOR_BYTES);
        let after_floor = vram_free.saturating_sub(vram_floor);
        let after_overhead = if input.overhead_already_allocated {
            after_floor
        } else {
            after_floor.saturating_sub(gpu_overhead)
        };
        let kv_bytes = ((after_overhead as f64) * (1.0 - frag_ratio)).floor() as u64;
        let ref_total = input.gpu_total_vram_bytes.unwrap_or(vram_free);
        let tier = if ref_total <= 6 * GIB {
            ComputeTier::ConstrainedDiscrete
        } else if ref_total <= 18 * GIB {
            ComputeTier::MidDiscrete
        } else {
            ComputeTier::HighDiscrete
        };
        (after_floor, kv_bytes, ref_total, tier)
    } else {
        let host_free = input.host_available_bytes.unwrap_or(0);
        let after_floor = host_free.saturating_sub(host_floor_bytes);
        let after_overhead = if input.overhead_already_allocated {
            after_floor
        } else {
            after_floor.saturating_sub(host_overhead)
        };
        let kv_bytes = ((after_overhead as f64) * (1.0 - frag_ratio)).floor() as u64;
        let ref_total = input.host_total_bytes.unwrap_or(host_free);
        (after_floor, kv_bytes, ref_total, ComputeTier::CpuOnly)
    };

    // Derive usable KV token capacity strictly from bytes/fragmentation when not pre-supplied.
    let raw_kv_cap = match input.kv_token_capacity {
        Some(cap) => ((cap as f64) * (1.0 - frag_ratio)).floor() as usize,
        None if input.kv_row_bytes_all_layers > 0 => {
            (effective_kv_budget_bytes / input.kv_row_bytes_all_layers) as usize
        }
        None => input.n_ctx,
    };
    let derived_kv_token_capacity = raw_kv_cap;
    let target_ctx = if input.target_context_len > 0 {
        input.target_context_len
    } else {
        input.n_ctx.clamp(1, 2048)
    };
    let kv_seq_cap = if target_ctx > 0 && derived_kv_token_capacity > 0 {
        (derived_kv_token_capacity / target_ctx).max(1)
    } else {
        1
    };

    let pcie_penalty_factor = compute_pcie_penalty(input, is_cpu);
    let cores = input.physical_cores.max(1);
    let engine_seq_cap = if input.n_seq_max > 0 {
        input.n_seq_max.min(64)
    } else {
        64
    };

    // Tier-proportional compute concurrency ceiling (no hardcoded GPU names).
    let compute_seq_cap = match tier {
        ComputeTier::CpuOnly => (cores / 4).clamp(1, 4),
        ComputeTier::ConstrainedDiscrete => {
            let by_gib = (pool_ref_total_bytes / GIB).max(1) as usize;
            by_gib.clamp(1, 4)
        }
        ComputeTier::MidDiscrete => {
            let by_gib = (pool_ref_total_bytes / GIB).max(1) as usize;
            let cu_bonus = input
                .gpu_compute_units
                .map(|c| (c / 16) as usize)
                .unwrap_or(0);
            by_gib.saturating_add(cu_bonus.min(4)).clamp(4, 24)
        }
        ComputeTier::HighDiscrete => {
            let by_gib = (pool_ref_total_bytes / GIB).max(1) as usize;
            let cu_scale = input
                .gpu_compute_units
                .map(|c| (c / 2) as usize)
                .unwrap_or(64);
            by_gib.min(cu_scale.max(24)).clamp(16, 64)
        }
        ComputeTier::UnifiedMemory => {
            let usable_gib = (pool_ref_total_bytes / GIB).max(1) as usize;
            (usable_gib / 2).clamp(1, 32)
        }
    };

    // On discrete hybrid CPU/GPU runs, also bound concurrency by host-side recurrent/workspace headroom.
    let host_seq_cap = if is_discrete
        && input.host_available_bytes.is_some()
        && input.recurrent_state_host_bytes > 0
    {
        let host_free = input
            .host_available_bytes
            .unwrap_or(0)
            .saturating_sub(host_floor_bytes);
        let host_after = if input.overhead_already_allocated {
            host_free
        } else {
            host_free.saturating_sub(host_overhead)
        };
        let per_seq_host = input.recurrent_state_host_bytes.max(1);
        ((host_after / per_seq_host) as usize).max(1)
    } else {
        64
    };

    let auto_max_active_seqs = compute_seq_cap
        .min(kv_seq_cap)
        .min(host_seq_cap)
        .min(engine_seq_cap)
        .clamp(1, 64);

    // Derive recommended n_ubatch / max_batch_tokens / prefill_chunk_size monotonically with tier.
    let (auto_ubatch, auto_base_chunk) = match tier {
        ComputeTier::CpuOnly => {
            let ub = if cores >= 16 { 512 } else { 256 };
            let ch = if cores >= 16 && effective_pool_bytes >= 8 * GIB {
                128
            } else {
                64
            };
            (ub, ch)
        }
        ComputeTier::ConstrainedDiscrete => (
            256usize,
            if pool_ref_total_bytes >= 4 * GIB {
                128
            } else {
                64
            },
        ),
        ComputeTier::MidDiscrete => {
            let ub = if pool_ref_total_bytes >= 16 * GIB {
                1024
            } else {
                512
            };
            let ch = if pool_ref_total_bytes >= 12 * GIB {
                256
            } else {
                128
            };
            (ub, ch)
        }
        ComputeTier::HighDiscrete => {
            let ub = if pool_ref_total_bytes >= 64 * GIB {
                4096
            } else if pool_ref_total_bytes >= 40 * GIB {
                2048
            } else {
                1024
            };
            let ch = if pool_ref_total_bytes >= 64 * GIB {
                2048
            } else if pool_ref_total_bytes >= 40 * GIB {
                1024
            } else {
                512
            };
            (ub, ch)
        }
        ComputeTier::UnifiedMemory => {
            let ub = if pool_ref_total_bytes >= 32 * GIB {
                1024
            } else {
                512
            };
            let ch = if pool_ref_total_bytes >= 32 * GIB {
                256
            } else {
                128
            };
            (ub, ch)
        }
    };

    let auto_ubatch = if input.n_ctx > 0 {
        auto_ubatch.min(input.n_ctx).max(1)
    } else {
        auto_ubatch
    };
    let auto_max_batch_tokens = auto_ubatch.clamp(1, 8192);
    let mut auto_chunk = auto_base_chunk.min(auto_max_batch_tokens).max(1);

    // Apply PCIe transfer cost weight and active decode / SLO hints to auto chunk size only.
    if pcie_penalty_factor > 1.0 {
        auto_chunk = ((auto_chunk as f64) / pcie_penalty_factor).round() as usize;
    }
    if let Some(target_itl) = input
        .slo
        .target_itl_ms
        .filter(|v| v.is_finite() && *v > 0.0)
    {
        if target_itl <= 20.0 {
            auto_chunk /= 2;
        } else if target_itl <= 40.0 {
            auto_chunk = (auto_chunk * 3) / 4;
        }
    }
    if input.active_seqs_hint >= 4 {
        auto_chunk /= 2;
    } else if input.active_seqs_hint <= 1
        && prefill_ratio > 0.7
        && input
            .slo
            .target_ttft_ms
            .is_some_and(|v| v.is_finite() && v > 0.0)
    {
        auto_chunk = auto_chunk.saturating_mul(2).min(auto_max_batch_tokens);
    }
    auto_chunk = auto_chunk.clamp(16.min(auto_max_batch_tokens).max(1), auto_max_batch_tokens);

    // Apply explicit overrides verbatim — fail closed on hard invariant conflicts, never silently mutate.
    let ov = input.overrides;
    let flags = PolicyOverrideFlags {
        max_active_seqs: ov.max_active_seqs.is_some(),
        max_batch_tokens: ov.max_batch_tokens.is_some(),
        prefill_chunk_size: ov.prefill_chunk_size.is_some(),
        n_ubatch: ov.n_ubatch.is_some(),
        enable_mixed_batch: ov.enable_mixed_batch.is_some(),
        conservative_output_reservation: ov.conservative_output_reservation.is_some(),
        preemption_enabled: ov.preemption_enabled.is_some(),
        max_queue_depth: ov.max_queue_depth.is_some(),
        max_hol_skips: ov.max_hol_skips.is_some(),
    };

    let recommended_n_ubatch = ov.n_ubatch.unwrap_or(auto_ubatch);
    if recommended_n_ubatch == 0 || recommended_n_ubatch > 8192 {
        return Err(format!(
            "explicit n_ubatch ({recommended_n_ubatch}) must be in 1..=8192"
        ));
    }
    let max_batch_tokens = ov
        .max_batch_tokens
        .unwrap_or_else(|| auto_max_batch_tokens.min(recommended_n_ubatch));
    if max_batch_tokens > recommended_n_ubatch {
        return Err(format!(
            "max_batch_tokens ({max_batch_tokens}) exceeds n_ubatch ({recommended_n_ubatch}); refusing silent clamp"
        ));
    }
    let prefill_chunk_size = ov
        .prefill_chunk_size
        .unwrap_or_else(|| auto_chunk.min(max_batch_tokens));
    if prefill_chunk_size > max_batch_tokens {
        return Err(format!(
            "prefill_chunk_size ({prefill_chunk_size}) exceeds max_batch_tokens ({max_batch_tokens}); refusing silent clamp"
        ));
    }

    let preemption_enabled = ov.preemption_enabled.unwrap_or(false);
    if preemption_enabled && input.is_hybrid_recurrent && !input.hybrid_checkpoint_verified {
        return Err(
            "preemption_enabled cannot be set on hybrid/recurrent model without verified checkpoint support"
                .to_string(),
        );
    }

    let max_active_seqs = ov.max_active_seqs.unwrap_or(auto_max_active_seqs);
    let max_queue_depth = ov
        .max_queue_depth
        .unwrap_or_else(|| (max_active_seqs.saturating_mul(4)).clamp(16, 128));
    let config = SchedulerConfig {
        max_active_seqs,
        max_batch_tokens,
        prefill_chunk_size,
        decode_priority: true,
        enable_mixed_batch: ov.enable_mixed_batch.unwrap_or(true),
        max_decode_consecutive_steps: if tier == ComputeTier::ConstrainedDiscrete {
            4
        } else {
            6
        },
        max_prefill_consecutive_steps: 2,
        max_queue_depth,
        max_hol_skips: ov.max_hol_skips.unwrap_or(2),
        output_buffer_capacity: 64,
        paged_kv: input.paged_kv,
        paged_block_size: if input.paged_block_size > 0 {
            input.paged_block_size
        } else {
            16
        },
        conservative_output_reservation: ov.conservative_output_reservation.unwrap_or(true),
        target_itl_ms: input.slo.target_itl_ms,
        target_ttft_ms: input.slo.target_ttft_ms,
        preemption_enabled,
        max_preemptions_per_request: ov.max_preemptions_per_request.unwrap_or(2),
        preemption_mode: ov
            .preemption_mode
            .unwrap_or(PreemptionMode::RecomputeFromPrefix),
        is_hybrid_recurrent: input.is_hybrid_recurrent,
        hybrid_checkpoint_verified: input.hybrid_checkpoint_verified,
        paged_host_blocks: input.paged_host_blocks,
        pcie_transfer_cost_weight: input.pcie_transfer_cost_weight,
        kv_fragmentation_overhead_ratio: frag_ratio,
        ..SchedulerConfig::default()
    };
    config.validate()?;

    Ok(AdaptivePolicyRecommendation {
        config,
        recommended_n_ubatch,
        effective_pool_bytes,
        effective_kv_budget_bytes,
        derived_kv_token_capacity,
        pcie_penalty_factor,
        host_floor_bytes,
        vram_floor_bytes,
        compute_tier: tier,
        applied_overrides: flags,
    })
}

/// Zero-allocation reason returned alongside dynamic prefill chunk size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkShrinkCause {
    None,
    ItlSlo,
    DecodeLoad,
    PressureBand,
}

/// Pure, zero-allocation per-step dynamic prefill chunk sizing protecting decode ITL, headroom,
/// and low-bandwidth PCIe links (`bw_factor` aligned with `compute_pcie_penalty`, Z10B-19).
#[allow(clippy::too_many_arguments)]
pub fn compute_dynamic_prefill_chunk_with_bw(
    base_chunk: usize,
    max_batch_tokens: usize,
    active_decodes: usize,
    rolling_itl_ms: Option<f64>,
    target_itl_ms: Option<f64>,
    pressure_band: PressureBand,
    pcie_transfer_cost_weight: f64,
    pcie_link_bw_gbs: Option<f64>,
) -> (usize, ChunkShrinkCause) {
    let ceiling = base_chunk.min(max_batch_tokens).max(1);
    let min_chunk = 16.min(ceiling).max(1);
    let mut chunk = ceiling;
    let mut cause = ChunkShrinkCause::None;

    if active_decodes >= 16 {
        chunk /= 4;
        cause = ChunkShrinkCause::DecodeLoad;
    } else if active_decodes >= 8 {
        chunk = (chunk * 3) / 8;
        cause = ChunkShrinkCause::DecodeLoad;
    } else if active_decodes >= 4 {
        chunk /= 2;
        cause = ChunkShrinkCause::DecodeLoad;
    } else if active_decodes >= 2 {
        chunk = (chunk * 3) / 4;
        cause = ChunkShrinkCause::DecodeLoad;
    }

    if let (Some(itl), Some(target)) = (rolling_itl_ms, target_itl_ms) {
        if itl.is_finite() && target.is_finite() && target > 0.0 {
            let ratio = itl / target;
            if ratio >= 1.0 {
                chunk /= 2;
                cause = ChunkShrinkCause::ItlSlo;
            } else if ratio >= 0.80 {
                chunk = (chunk * 3) / 4;
                cause = ChunkShrinkCause::ItlSlo;
            }
        }
    }

    if pressure_band != PressureBand::Normal {
        chunk = (chunk * pressure_band.chunk_scale_pct()) / 100;
        if cause == ChunkShrinkCause::None {
            cause = ChunkShrinkCause::PressureBand;
        }
    }

    if pcie_transfer_cost_weight.is_finite() && pcie_transfer_cost_weight > 0.0 {
        let bw_factor = pcie_bw_factor(pcie_link_bw_gbs);
        let factor = (1.0 + pcie_transfer_cost_weight.min(4.0) * 0.5 * bw_factor).clamp(1.0, 3.0);
        chunk = ((chunk as f64) / factor).round() as usize;
        if cause == ChunkShrinkCause::None && chunk < ceiling {
            cause = ChunkShrinkCause::DecodeLoad;
        }
    }

    let final_chunk = chunk.clamp(min_chunk, ceiling);
    if final_chunk >= ceiling {
        (ceiling, ChunkShrinkCause::None)
    } else {
        (final_chunk, cause)
    }
}

/// Backward-compatible overload of [`compute_dynamic_prefill_chunk_with_bw`] without link BW.
#[allow(clippy::too_many_arguments)]
pub fn compute_dynamic_prefill_chunk(
    base_chunk: usize,
    max_batch_tokens: usize,
    active_decodes: usize,
    rolling_itl_ms: Option<f64>,
    target_itl_ms: Option<f64>,
    pressure_band: PressureBand,
    pcie_transfer_cost_weight: f64,
) -> (usize, ChunkShrinkCause) {
    compute_dynamic_prefill_chunk_with_bw(
        base_chunk,
        max_batch_tokens,
        active_decodes,
        rolling_itl_ms,
        target_itl_ms,
        pressure_band,
        pcie_transfer_cost_weight,
        None,
    )
}

/// Gate translating a D-11 `SequenceAdmissionAction` into scheduler admission/chunk directives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequencePolicyGate {
    pub admit: bool,
    pub prefill_chunk_size: usize,
    pub cause: ChunkShrinkCause,
    pub trim_optional_caches: bool,
    pub reclaim_engine_resources: bool,
}

/// Apply a D-11 OS-safe sequence action to scheduler admission and prefill chunk sizing.
pub fn derive_sequence_policy_gate(
    base_chunk: usize,
    max_batch_tokens: usize,
    action: crate::adaptive_control::SequenceAdmissionAction,
) -> SequencePolicyGate {
    use crate::adaptive_control::SequenceAdmissionAction as A;
    let ceiling = base_chunk.min(max_batch_tokens).max(1);
    match action {
        A::ProceedNormal => SequencePolicyGate {
            admit: true,
            prefill_chunk_size: ceiling,
            cause: ChunkShrinkCause::None,
            trim_optional_caches: false,
            reclaim_engine_resources: false,
        },
        A::LowerMemoryStrategy => SequencePolicyGate {
            admit: true,
            prefill_chunk_size: (ceiling / 2).max(16.min(ceiling)),
            cause: ChunkShrinkCause::PressureBand,
            trim_optional_caches: false,
            reclaim_engine_resources: false,
        },
        A::TrimOptionalCaches => SequencePolicyGate {
            admit: false,
            prefill_chunk_size: (ceiling / 2).max(16.min(ceiling)),
            cause: ChunkShrinkCause::PressureBand,
            trim_optional_caches: true,
            reclaim_engine_resources: false,
        },
        A::DeferAdmission => SequencePolicyGate {
            admit: false,
            prefill_chunk_size: 0,
            cause: ChunkShrinkCause::PressureBand,
            trim_optional_caches: false,
            reclaim_engine_resources: false,
        },
        A::ReclaimEngineResources => SequencePolicyGate {
            admit: false,
            prefill_chunk_size: 0,
            cause: ChunkShrinkCause::PressureBand,
            trim_optional_caches: true,
            reclaim_engine_resources: true,
        },
        A::RejectWithDiagnostics => SequencePolicyGate {
            admit: false,
            prefill_chunk_size: 0,
            cause: ChunkShrinkCause::PressureBand,
            trim_optional_caches: false,
            reclaim_engine_resources: false,
        },
    }
}

#[cfg(test)]
mod bw_tests {
    use super::*;

    #[test]
    fn dynamic_prefill_chunk_applies_pcie_bw_factor() {
        let (gen3, cause3) = compute_dynamic_prefill_chunk_with_bw(
            256,
            512,
            1,
            None,
            None,
            PressureBand::Normal,
            1.0,
            Some(3.1),
        );
        let (gen5, _) = compute_dynamic_prefill_chunk_with_bw(
            256,
            512,
            1,
            None,
            None,
            PressureBand::Normal,
            1.0,
            Some(64.0),
        );
        assert_eq!(cause3, ChunkShrinkCause::DecodeLoad);
        assert!(
            gen3 < gen5,
            "gen3={gen3} should be smaller than gen5={gen5}"
        );
    }
}
