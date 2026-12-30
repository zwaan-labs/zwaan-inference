//! Modular adaptive kernel & graph dispatch policy (ported from `zwaan_kernel_dispatch.cpp`).
//!
//! Precedence: Explicit user override > Safety/Quality gate > Autotune profile > Analytical default.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExtendedCpuIsaCaps {
    pub avx512_bf16: bool,
    pub amx_tile: bool,
    pub amx_int8: bool,
    pub amx_bf16: bool,
    pub arm_sve: bool,
    pub arm_sve_vl_bytes: u32,
    pub exec_verified: bool,
    pub os_xcomp_perm_amx: bool,
    pub supports_amx_prefill: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DispatchBackendKind {
    #[default]
    CpuOnly,
    Cuda,
    Rocm,
    Vulkan,
    Metal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum QualityDispatchMode {
    #[default]
    Exact,
    BalancedKv,
    StrictF32Acc,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchHardwareCaps {
    pub backend: DispatchBackendKind,
    pub is_unified_memory: bool,
    pub is_rocm_apu: bool,
    pub sm_count: i32,
    pub compute_cap_major: i32,
    pub compute_cap_minor: i32,
    pub vram_free_bytes: u64,
    pub vram_total_bytes: u64,
    pub supports_fa: bool,
    pub supports_block_table_fa: bool,
    pub supports_vulkan_fp16: bool,
    pub supports_vulkan_coopmat: bool,
    pub physical_cores: i32,
    pub logical_cores: i32,
    pub cpu_is_hybrid: bool,
    pub ext_isa: ExtendedCpuIsaCaps,
}

impl Default for DispatchHardwareCaps {
    fn default() -> Self {
        Self {
            backend: DispatchBackendKind::CpuOnly,
            is_unified_memory: false,
            is_rocm_apu: false,
            sm_count: 0,
            compute_cap_major: 0,
            compute_cap_minor: 0,
            vram_free_bytes: 0,
            vram_total_bytes: 0,
            supports_fa: true,
            supports_block_table_fa: false,
            supports_vulkan_fp16: false,
            supports_vulkan_coopmat: false,
            physical_cores: 1,
            logical_cores: 1,
            cpu_is_hybrid: false,
            ext_isa: ExtendedCpuIsaCaps::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchWorkloadDesc {
    pub n_tokens: i32,
    pub n_kv: i32,
    pub head_dim_max: i32,
    pub paged_kv: bool,
    pub has_paged_holes: bool,
    pub is_serving_daemon: bool,
    pub has_routed_moe: bool,
    pub quality_mode: QualityDispatchMode,
}

impl Default for DispatchWorkloadDesc {
    fn default() -> Self {
        Self {
            n_tokens: 1,
            n_kv: 0,
            head_dim_max: 128,
            paged_kv: false,
            has_paged_holes: false,
            is_serving_daemon: false,
            has_routed_moe: false,
            quality_mode: QualityDispatchMode::Exact,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchUserOverrides {
    pub graph_opt: Option<bool>,
    pub flash_attn: Option<bool>,
    pub mixed_batch: Option<bool>,
    pub warmup_prefill: Option<bool>,
    pub disable_adaptive: bool,
}

impl Default for DispatchUserOverrides {
    fn default() -> Self {
        Self {
            graph_opt: None,
            flash_attn: None,
            mixed_batch: None,
            warmup_prefill: None,
            disable_adaptive: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelDispatchPlan {
    pub use_flash_attn: bool,
    pub use_strict_f32_acc: bool,
    pub use_indirect_bt_fa: bool,
    pub enable_cuda_graphs: bool,
    pub enable_graph_opt: bool,
    pub enable_mixed_batch: bool,
    pub enable_amx_prefill: bool,
    pub warmup_prefill: bool,
    pub skip_pcie_promoter: bool,
    pub use_std_fa_fallback: bool,
    pub bucket_n_tokens: u32,
    pub bucket_n_kv: u32,
    pub fa_off_hole_warning: bool,
    pub reason: &'static str,
    pub diagnostic: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShapeBucketResult {
    pub bucket_n_tokens: i32,
    pub bucket_n_kv: i32,
    pub tokens_padded: bool,
    pub pad_overhead: f64,
}

pub fn canonicalize_graph_shape_bucket(
    n_tokens: i32,
    n_kv: i32,
    mask_hides_tail: bool,
    max_pad_frac: f64,
) -> ShapeBucketResult {
    const TOKEN_BUCKETS: [i32; 10] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
    let eff_tok = n_tokens.max(1);
    let eff_kv = n_kv.max(1);
    let bucket_n_kv = eff_kv.saturating_add(255) / 256 * 256;
    let mut out = ShapeBucketResult {
        bucket_n_tokens: eff_tok,
        bucket_n_kv,
        tokens_padded: false,
        pad_overhead: 0.0,
    };
    for &b in &TOKEN_BUCKETS {
        if b < eff_tok {
            continue;
        }
        let overhead = (b - eff_tok) as f64 / eff_tok as f64;
        if b == eff_tok || mask_hides_tail || overhead <= max_pad_frac {
            out.bucket_n_tokens = b;
            out.tokens_padded = b > eff_tok;
            out.pad_overhead = overhead;
        }
        break;
    }
    out
}

/// Fixed-size zero-allocation CUDA Graph error-910 circuit breaker.
#[derive(Debug, Clone)]
pub struct CudaGraphCircuitBreaker {
    ring: [u8; Self::WINDOW_STEPS],
    pos: usize,
    trip_after_gt: u32,
    cooldown_steps: u32,
    cooldown_rem: u32,
    total_trips: u32,
    tripped: bool,
}

impl CudaGraphCircuitBreaker {
    pub const WINDOW_STEPS: usize = 64;
    pub const DEFAULT_TRIP_COUNT: u32 = 3;
    pub const DEFAULT_COOLDOWN_STEPS: u32 = 128;

    pub fn new(trip_after_gt: u32, cooldown_steps: u32) -> Self {
        Self {
            ring: [0; Self::WINDOW_STEPS],
            pos: 0,
            trip_after_gt,
            cooldown_steps,
            cooldown_rem: 0,
            total_trips: 0,
            tripped: false,
        }
    }

    pub fn record_step(&mut self, had_error_910: bool, had_bucket_wraparound: bool) -> bool {
        self.ring[self.pos] = u8::from(had_error_910 || had_bucket_wraparound);
        self.pos = (self.pos + 1) % Self::WINDOW_STEPS;

        if self.tripped {
            if had_error_910 {
                self.cooldown_rem = self.cooldown_steps;
            } else {
                self.cooldown_rem = self.cooldown_rem.saturating_sub(1);
                if self.cooldown_rem == 0 && self.recent_error_910_count() == 0 {
                    self.tripped = false;
                }
            }
            return self.tripped;
        }

        if self.recent_error_910_count() > self.trip_after_gt {
            self.tripped = true;
            self.cooldown_rem = self.cooldown_steps;
            self.total_trips = self.total_trips.saturating_add(1);
        }
        self.tripped
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped
    }

    pub fn total_trips(&self) -> u32 {
        self.total_trips
    }

    pub fn recent_error_910_count(&self) -> u32 {
        self.ring.iter().map(|&v| u32::from(v)).sum()
    }

    pub fn reset(&mut self) {
        self.ring = [0; Self::WINDOW_STEPS];
        self.pos = 0;
        self.cooldown_rem = 0;
        self.tripped = false;
    }
}

impl Default for CudaGraphCircuitBreaker {
    fn default() -> Self {
        Self::new(Self::DEFAULT_TRIP_COUNT, Self::DEFAULT_COOLDOWN_STEPS)
    }
}

pub fn resolve_kernel_dispatch(
    hw: &DispatchHardwareCaps,
    wl: &DispatchWorkloadDesc,
    ov: &DispatchUserOverrides,
    autotune_graph_opt: bool,
    breaker: Option<&CudaGraphCircuitBreaker>,
) -> KernelDispatchPlan {
    let sb = canonicalize_graph_shape_bucket(wl.n_tokens, wl.n_kv.max(1), false, 0.05);
    let skip_pcie_promoter = hw.is_unified_memory
        || hw.backend == DispatchBackendKind::Metal
        || (hw.backend == DispatchBackendKind::Rocm && hw.is_rocm_apu)
        || hw.backend == DispatchBackendKind::CpuOnly;

    let mut p = KernelDispatchPlan {
        use_flash_attn: true,
        use_strict_f32_acc: false,
        use_indirect_bt_fa: false,
        enable_cuda_graphs: true,
        enable_graph_opt: false,
        enable_mixed_batch: true,
        enable_amx_prefill: false,
        warmup_prefill: false,
        skip_pcie_promoter,
        use_std_fa_fallback: false,
        bucket_n_tokens: sb.bucket_n_tokens as u32,
        bucket_n_kv: sb.bucket_n_kv as u32,
        fa_off_hole_warning: false,
        reason: "analytical_default",
        diagnostic: String::new(),
    };

    if ov.disable_adaptive {
        p.use_flash_attn = ov.flash_attn.unwrap_or(hw.supports_fa);
        p.enable_cuda_graphs = hw.backend == DispatchBackendKind::Cuda;
        p.enable_graph_opt = ov.graph_opt.unwrap_or(false);
        p.enable_mixed_batch = ov.mixed_batch.unwrap_or(true);
        p.warmup_prefill = ov.warmup_prefill.unwrap_or(false);
        p.reason = "adaptive_dispatch_disabled";
        return p;
    }

    let mut want_fa = ov.flash_attn.unwrap_or(hw.supports_fa);
    if hw.backend == DispatchBackendKind::Vulkan && !hw.supports_fa {
        want_fa = false;
    }
    if wl.quality_mode == QualityDispatchMode::StrictF32Acc
        && hw.backend == DispatchBackendKind::Cuda
        && (hw.compute_cap_major == 7
            || (hw.compute_cap_major == 8 && hw.compute_cap_minor == 6))
    {
        p.use_strict_f32_acc = true;
        p.use_std_fa_fallback = true;
        want_fa = false;
        p.diagnostic =
            "strict_f32_acc bypasses SM75/SM86 MMA_F16 FA accumulation drift (#35)".to_string();
    }
    if !want_fa && wl.paged_kv && wl.has_paged_holes {
        p.fa_off_hole_warning = true;
        if !p.diagnostic.is_empty() {
            p.diagnostic.push_str("; ");
        }
        p.diagnostic.push_str(
            "Z77-FAOFF-01 warning: non-FA attention on paged KV with holes risks logit drift",
        );
    }
    p.use_flash_attn = want_fa;
    p.use_indirect_bt_fa = want_fa && hw.supports_block_table_fa;

    p.enable_cuda_graphs = hw.backend == DispatchBackendKind::Cuda
        || (hw.backend == DispatchBackendKind::Rocm && !hw.is_rocm_apu);
    p.enable_graph_opt = if let Some(v) = ov.graph_opt {
        v
    } else {
        hw.backend == DispatchBackendKind::Cuda && hw.sm_count >= 64 && autotune_graph_opt
    };

    if let Some(v) = ov.mixed_batch {
        p.enable_mixed_batch = v;
    } else if breaker.is_some_and(CudaGraphCircuitBreaker::is_tripped) {
        p.enable_mixed_batch = false;
        p.reason = "error_910_circuit_breaker_fallback";
    } else {
        p.enable_mixed_batch = true;
    }

    p.enable_amx_prefill = hw.ext_isa.supports_amx_prefill && wl.n_tokens >= 16;
    p.warmup_prefill = ov.warmup_prefill.unwrap_or(false);
    if p.reason == "analytical_default" {
        p.reason = if p.enable_graph_opt {
            "autotuned_graph_opt_sm64"
        } else {
            "adaptive_analytical"
        };
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_buckets_match_z10b25_contract() {
        let b_exact = canonicalize_graph_shape_bucket(16, 100, false, 0.05);
        assert_eq!(b_exact.bucket_n_tokens, 16);
        assert!(!b_exact.tokens_padded);
        assert_eq!(b_exact.bucket_n_kv, 256);

        let b_nopad = canonicalize_graph_shape_bucket(17, 300, false, 0.05);
        assert_eq!(b_nopad.bucket_n_tokens, 17);
        assert!(!b_nopad.tokens_padded);
        assert_eq!(b_nopad.bucket_n_kv, 512);

        let b_pad = canonicalize_graph_shape_bucket(17, 300, true, 0.05);
        assert_eq!(b_pad.bucket_n_tokens, 32);
        assert!(b_pad.tokens_padded);

        let b_small_pad = canonicalize_graph_shape_bucket(245, 512, false, 0.05);
        assert_eq!(b_small_pad.bucket_n_tokens, 256);
        assert!(b_small_pad.tokens_padded);
    }

    #[test]
    fn circuit_breaker_trips_and_recovers() {
        let mut cb = CudaGraphCircuitBreaker::new(3, 4);
        assert!(!cb.record_step(true, false));
        assert!(!cb.record_step(true, false));
        assert!(!cb.record_step(true, false));
        assert!(cb.record_step(true, false));
        assert!(cb.is_tripped());
        assert_eq!(cb.total_trips(), 1);
        for _ in 0..64 {
            let _ = cb.record_step(false, false);
        }
        assert!(!cb.is_tripped());
    }

    #[test]
    fn resolve_dispatch_gates_match_z10b25_contract() {
        let sm86 = DispatchHardwareCaps {
            backend: DispatchBackendKind::Cuda,
            sm_count: 20,
            compute_cap_major: 8,
            compute_cap_minor: 6,
            ..DispatchHardwareCaps::default()
        };
        let wl = DispatchWorkloadDesc {
            n_tokens: 32,
            n_kv: 512,
            paged_kv: true,
            has_paged_holes: true,
            ..DispatchWorkloadDesc::default()
        };
        let ov = DispatchUserOverrides::default();

        let p20 = resolve_kernel_dispatch(&sm86, &wl, &ov, true, None);
        assert!(!p20.enable_graph_opt);
        assert!(p20.use_flash_attn);
        assert!(!p20.skip_pcie_promoter);

        let sm80 = DispatchHardwareCaps {
            sm_count: 108,
            ..sm86.clone()
        };
        let p108 = resolve_kernel_dispatch(&sm80, &wl, &ov, true, None);
        assert!(p108.enable_graph_opt);

        let wl_strict = DispatchWorkloadDesc {
            quality_mode: QualityDispatchMode::StrictF32Acc,
            ..wl.clone()
        };
        let p_strict = resolve_kernel_dispatch(&sm86, &wl_strict, &ov, false, None);
        assert!(p_strict.use_strict_f32_acc);
        assert!(!p_strict.use_flash_attn);
        assert!(p_strict.fa_off_hole_warning);

        let metal = DispatchHardwareCaps {
            backend: DispatchBackendKind::Metal,
            is_unified_memory: true,
            ..DispatchHardwareCaps::default()
        };
        let pm = resolve_kernel_dispatch(&metal, &wl, &ov, false, None);
        assert!(pm.skip_pcie_promoter);
        assert!(!pm.enable_cuda_graphs);

        let mut cb = CudaGraphCircuitBreaker::new(0, 4);
        let _ = cb.record_step(true, false);
        let p_cb = resolve_kernel_dispatch(&sm86, &wl, &ov, false, Some(&cb));
        assert!(!p_cb.enable_mixed_batch);
        assert_eq!(p_cb.reason, "error_910_circuit_breaker_fallback");
    }
}
