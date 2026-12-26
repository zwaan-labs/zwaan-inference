//! Canonical native runtime capability gate and pre- vs post-CUDA-ctx-init VRAM
//! headroom reconciliation contract shared across `zwaan plan`, `zwaan bench --share`,
//! and `zwaand` native in-process serving (`Refs #96`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::{ZwaanConfig, AUTO_NUM_CTX};
use crate::engine::{EngineError, EngineStatus};
use crate::error::{Result, ZwaanError};
use crate::planner::adaptive::mib_to_bytes_checked;
use crate::planner::native_plan::{plan_native_placement_with_caps, NativeExecutionPlan};
use crate::planner::{PlacementMode, PlacementPlan};
use crate::telemetry::GpuTelemetry;

/// Runtime execution capabilities supported by the active native ABI backend.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeRuntimeCaps {
    pub supports_moe_cpu_offload: bool,
    pub supports_tensor_overrides: bool,
    pub supports_p3_layer_major: bool,
    pub supports_adaptive_mtp: bool,
}

impl NativeRuntimeCaps {
    /// Current G3 dense native ABI contract (`engine/src/zwaan_native_abi_lifecycle.cpp:342-345,498`).
    pub const fn g3_dense_native() -> Self {
        Self {
            supports_moe_cpu_offload: false,
            supports_tensor_overrides: false,
            supports_p3_layer_major: false,
            supports_adaptive_mtp: false,
        }
    }
}

impl Default for NativeRuntimeCaps {
    fn default() -> Self {
        Self::g3_dense_native()
    }
}

/// Explicitly distinguishes driver VRAM sampled before vs after backend/CUDA context init.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum VramMeasurementPhase {
    #[default]
    PreCudaInit,
    PostCudaInit,
}

impl VramMeasurementPhase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PreCudaInit => "pre_cuda_init",
            Self::PostCudaInit => "post_cuda_init",
        }
    }
}

/// Pre- vs post-CUDA-ctx-init VRAM headroom reconciliation (`REPORT.md:174`, Gemma E4B `-87.9 MiB`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VramHeadroomReconciliation {
    pub vram_measurement_phase: VramMeasurementPhase,
    pub cuda_ctx_init_reserve_bytes: u64,
    pub cuda_ctx_init_reserve_basis: String,
    pub pre_init_free_vram_bytes: Option<u64>,
    pub post_init_free_vram_bytes: Option<u64>,
    /// `post_init_free_vram_bytes - pre_init_free_vram_bytes` (negative when ctx init reserves VRAM).
    pub headroom_delta_bytes: Option<i64>,
    pub pre_init_placement_mode: String,
    pub post_init_placement_mode: String,
    pub pre_init_n_gpu_layers: i32,
    pub post_init_n_gpu_layers: i32,
    pub pre_init_full_gpu_feasible: bool,
    pub post_init_full_gpu_feasible: bool,
    pub placement_changed: bool,
    pub reason: String,
}

fn unsupported_native(msg: impl Into<String>) -> ZwaanError {
    ZwaanError::Engine(EngineError::Native {
        status: EngineStatus::Unsupported,
        message: msg.into(),
    })
}

/// Reject explicit overrides or planned placements unsupported by `caps` (never silently mutates).
pub fn validate_native_runtime_support(
    placement: &PlacementPlan,
    explicit_n_cpu_moe: Option<usize>,
    explicit_tensor_overrides: &[String],
    caps: NativeRuntimeCaps,
) -> Result<()> {
    if !caps.supports_moe_cpu_offload && explicit_n_cpu_moe.is_some() {
        return Err(unsupported_native(
            "unsupported_by_runtime: explicit n_cpu_moe is unsupported in G3 dense native runtime",
        ));
    }
    if !caps.supports_tensor_overrides && !explicit_tensor_overrides.is_empty() {
        return Err(unsupported_native(
            "unsupported_by_runtime: regex tensor overrides are unsupported in G3 dense native runtime",
        ));
    }
    if !caps.supports_moe_cpu_offload
        && (placement.mode == PlacementMode::HeteroMoe
            || placement.n_cpu_moe.is_some_and(|n| n > 0))
    {
        return Err(unsupported_native(
            "unsupported_by_runtime: g3_dense_native (MoE CPU offload is unsupported in G3 dense native runtime)",
        ));
    }
    if !caps.supports_tensor_overrides && !placement.tensor_overrides.is_empty() {
        return Err(unsupported_native(
            "unsupported_by_runtime: g3_dense_native (regex tensor overrides are unsupported in G3 dense native runtime)",
        ));
    }
    if !caps.supports_p3_layer_major && placement.p3_enabled {
        return Err(unsupported_native(
            "unsupported_by_runtime: g3_dense_native (P3 layer-major MoE prefill is unsupported in G3 dense native runtime)",
        ));
    }
    Ok(())
}

/// Canonical admission reconciliation after backend/CUDA context initialization.
///
/// - Re-runs `plan_native_placement_with_caps` on live `post_init_gpu` telemetry.
/// - Attaches `VramHeadroomReconciliation` exposing the exact pre- vs post-init VRAM delta.
/// - Under explicit user `num_ctx`, `n_gpu_layers`, `kv_cache_type`, or `vram_reserve_mib`,
///   fails closed if post-init headroom no longer satisfies the plan (never silently shrinks).
pub fn reconcile_native_placement_after_init(
    cfg: &ZwaanConfig,
    pre_init_plan: Option<&NativeExecutionPlan>,
    post_init_gpu: &GpuTelemetry,
    free_ram_mib: Option<f64>,
    model_path: &Path,
    caps: NativeRuntimeCaps,
) -> Result<NativeExecutionPlan> {
    let mut post_plan = plan_native_placement_with_caps(
        cfg,
        post_init_gpu,
        free_ram_mib,
        model_path,
        caps,
        VramMeasurementPhase::PostCudaInit,
    )?;

    let pre_bytes = pre_init_plan
        .and_then(|p| p.planned_free_vram_mib)
        .and_then(|v| mib_to_bytes_checked(v).ok());
    let post_bytes = post_plan
        .planned_free_vram_mib
        .and_then(|v| mib_to_bytes_checked(v).ok());
    let delta_bytes = pre_bytes.zip(post_bytes).map(|(pre, post)| {
        (post as i128 - pre as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64
    });
    let init_reserve_bytes = delta_bytes
        .filter(|&d| d < 0)
        .map(|d| d.unsigned_abs())
        .unwrap_or(0);
    let basis = if delta_bytes.is_some() {
        "measured"
    } else {
        "none"
    };

    if let Some(pre) = pre_init_plan {
        let placement_changed = pre.placement.mode != post_plan.placement.mode
            || pre.placement.n_gpu_layers != post_plan.placement.n_gpu_layers
            || pre.effective_num_ctx != post_plan.effective_num_ctx
            || pre.effective_kv_cache_type != post_plan.effective_kv_cache_type;
        let explicit_ctx_violated =
            cfg.num_ctx != AUTO_NUM_CTX && post_plan.effective_num_ctx != pre.effective_num_ctx;
        let explicit_ngl_violated = cfg.n_gpu_layers.is_some()
            && post_plan.placement.n_gpu_layers != pre.placement.n_gpu_layers;
        let explicit_kv_violated = cfg.kv_cache_type_explicit
            && post_plan.effective_kv_cache_type != pre.effective_kv_cache_type;
        let explicit_reserve_violated = cfg.vram_reserve_mib.is_some_and(|r| {
            post_plan.placement.mode != PlacementMode::CpuOnly
                && post_plan.placement.remaining_prefill_vram_mib + 0.1 < r
        });

        if delta_bytes.is_some_and(|d| d < 0)
            && (explicit_ctx_violated
                || explicit_ngl_violated
                || explicit_kv_violated
                || explicit_reserve_violated)
        {
            return Err(ZwaanError::MemoryBudget(format!(
                "Post-CUDA-init VRAM headroom dropped by {:.1} MiB ({:.1} -> {:.1} MiB), invalidating explicit placement ({} ngl={} ctx={} kv={} -> {} ngl={} ctx={} kv={}); refusing silent mutation.",
                init_reserve_bytes as f64 / 1_048_576.0,
                pre.planned_free_vram_mib.unwrap_or(0.0),
                post_plan.planned_free_vram_mib.unwrap_or(0.0),
                pre.placement.mode.as_str(),
                pre.placement.n_gpu_layers,
                pre.effective_num_ctx,
                pre.effective_kv_cache_type,
                post_plan.placement.mode.as_str(),
                post_plan.placement.n_gpu_layers,
                post_plan.effective_num_ctx,
                post_plan.effective_kv_cache_type,
            )));
        }

        post_plan.vram_reconciliation = Some(VramHeadroomReconciliation {
            vram_measurement_phase: VramMeasurementPhase::PostCudaInit,
            cuda_ctx_init_reserve_bytes: init_reserve_bytes,
            cuda_ctx_init_reserve_basis: basis.into(),
            pre_init_free_vram_bytes: pre_bytes,
            post_init_free_vram_bytes: post_bytes,
            headroom_delta_bytes: delta_bytes,
            pre_init_placement_mode: pre.placement.mode.as_str().into(),
            post_init_placement_mode: post_plan.placement.mode.as_str().into(),
            pre_init_n_gpu_layers: pre.placement.n_gpu_layers,
            post_init_n_gpu_layers: post_plan.placement.n_gpu_layers,
            pre_init_full_gpu_feasible: pre
                .explainability
                .as_ref()
                .is_some_and(|e| e.full_gpu_feasible),
            post_init_full_gpu_feasible: post_plan
                .explainability
                .as_ref()
                .is_some_and(|e| e.full_gpu_feasible),
            placement_changed,
            reason: if placement_changed {
                "reconciled_post_cuda_init".into()
            } else {
                "post_cuda_init_confirmed".into()
            },
        });
    } else if post_bytes.is_some() {
        let fg = post_plan
            .explainability
            .as_ref()
            .is_some_and(|e| e.full_gpu_feasible);
        post_plan.vram_reconciliation = Some(VramHeadroomReconciliation {
            vram_measurement_phase: VramMeasurementPhase::PostCudaInit,
            cuda_ctx_init_reserve_bytes: 0,
            cuda_ctx_init_reserve_basis: "none".into(),
            pre_init_free_vram_bytes: None,
            post_init_free_vram_bytes: post_bytes,
            headroom_delta_bytes: None,
            pre_init_placement_mode: post_plan.placement.mode.as_str().into(),
            post_init_placement_mode: post_plan.placement.mode.as_str().into(),
            pre_init_n_gpu_layers: post_plan.placement.n_gpu_layers,
            post_init_n_gpu_layers: post_plan.placement.n_gpu_layers,
            pre_init_full_gpu_feasible: fg,
            post_init_full_gpu_feasible: fg,
            placement_changed: false,
            reason: "post_cuda_init_only".into(),
        });
    }

    Ok(post_plan)
}

#[cfg(test)]
mod tests {
    use std::fs::{self, OpenOptions};
    use std::io::Write;

    use tempfile::TempDir;

    use super::*;
    use crate::hw_discovery::GpuBackendKind;
    use crate::planner::native_plan::plan_native_placement;

    enum KvVal<'a> {
        Str(&'a str),
        U32(u32),
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_gguf(
        path: &Path,
        kvs: &[(&str, KvVal<'_>)],
        tensors: &[(&str, &[u64], u32, u64)],
        min_file_bytes: u64,
    ) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            push_str(&mut buf, k);
            match v {
                KvVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut buf, s);
                }
                KvVal::U32(n) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&n.to_le_bytes());
                }
            }
        }
        for (name, dims, ttype, off) in tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in *dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ttype.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .unwrap();
        f.write_all(&buf).unwrap();
        f.set_len((buf.len() as u64).saturating_add(min_file_bytes))
            .unwrap();
    }

    fn write_olmoe_fixture(dir: &Path) -> std::path::PathBuf {
        let p = dir.join("olmoe_fixture.gguf");
        let n_layers = 16u32;
        let kvs = vec![
            ("general.architecture", KvVal::Str("olmoe")),
            ("olmoe.block_count", KvVal::U32(n_layers)),
            ("olmoe.context_length", KvVal::U32(4096)),
            ("olmoe.embedding_length", KvVal::U32(2048)),
            ("olmoe.attention.head_count", KvVal::U32(16)),
            ("olmoe.attention.head_count_kv", KvVal::U32(16)),
            ("olmoe.attention.key_length", KvVal::U32(128)),
            ("olmoe.attention.value_length", KvVal::U32(128)),
            ("olmoe.expert_count", KvVal::U32(64)),
            ("olmoe.expert_used_count", KvVal::U32(8)),
        ];
        // Build tensor entries producing ~2.4 GiB MoE + ~200 MiB non-MoE (fits full GPU at 4 GiB,
        // forces HeteroMoe at ~2.2 GiB free VRAM).
        let mut tensors: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
        let mut off = 0u64;
        // output + token_embd (f16=1 -> 2 bytes/elem)
        tensors.push(("token_embd.weight".into(), vec![2048, 32768], 1, off));
        off += 2048 * 32768 * 2;
        for il in 0..n_layers {
            tensors.push((format!("blk.{il}.attn_q.weight"), vec![2048, 2048], 1, off));
            off += 2048 * 2048 * 2;
            // q2_k/q4_0-like size ~140 MiB per layer using F16 dimensions [1024, 71680] ~140 MiB
            tensors.push((
                format!("blk.{il}.ffn_gate_exps.weight"),
                vec![2048, 12800],
                1,
                off,
            ));
            off += 2048 * 12800 * 2;
            tensors.push((
                format!("blk.{il}.ffn_up_exps.weight"),
                vec![2048, 12800],
                1,
                off,
            ));
            off += 2048 * 12800 * 2;
            tensors.push((
                format!("blk.{il}.ffn_down_exps.weight"),
                vec![2048, 12800],
                1,
                off,
            ));
            off += 2048 * 12800 * 2;
        }
        let tref: Vec<(&str, &[u64], u32, u64)> = tensors
            .iter()
            .map(|(n, d, t, o)| (n.as_str(), d.as_slice(), *t, *o))
            .collect();
        write_gguf(&p, &kvs, &tref, 1024);
        p
    }

    fn write_dense_e4b_like_fixture(dir: &Path) -> std::path::PathBuf {
        let p = dir.join("e4b_like.gguf");
        let n_layers = 42u32;
        let kvs = vec![
            ("general.architecture", KvVal::Str("gemma3")),
            ("gemma3.block_count", KvVal::U32(n_layers)),
            ("gemma3.context_length", KvVal::U32(8192)),
            ("gemma3.embedding_length", KvVal::U32(2560)),
            ("gemma3.attention.head_count", KvVal::U32(8)),
            ("gemma3.attention.head_count_kv", KvVal::U32(2)),
            ("gemma3.attention.key_length", KvVal::U32(256)),
            ("gemma3.attention.value_length", KvVal::U32(256)),
        ];
        let mut tensors: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
        let mut off = 0u64;
        tensors.push(("token_embd.weight".into(), vec![2560, 16384], 1, off));
        off += 2560 * 16384 * 2;
        for il in 0..n_layers {
            // ~80 MiB per layer (F16) -> 42 * 80 = 3360 MiB total layers (partial fit at 3783 / 3695 MiB).
            tensors.push((format!("blk.{il}.ffn_up.weight"), vec![2560, 8192], 1, off));
            off += 2560 * 8192 * 2;
            tensors.push((
                format!("blk.{il}.ffn_down.weight"),
                vec![2560, 8192],
                1,
                off,
            ));
            off += 2560 * 8192 * 2;
        }
        let tref: Vec<(&str, &[u64], u32, u64)> = tensors
            .iter()
            .map(|(n, d, t, o)| (n.as_str(), d.as_slice(), *t, *o))
            .collect();
        write_gguf(&p, &kvs, &tref, 1024);
        p
    }

    #[test]
    fn g3_native_rejects_hetero_moe_and_explicit_moe_overrides() {
        let tmp = TempDir::new().unwrap();
        let olmoe = write_olmoe_fixture(tmp.path());
        // 2200 MiB free VRAM cannot fit ~2.4 GiB MoE fully -> planner produces HeteroMoe -> fail closed!
        let gpu_tight = GpuTelemetry::simulated(2200.0, GpuBackendKind::Cuda, false);
        let cfg = ZwaanConfig {
            llama_server_model: Some(olmoe.to_string_lossy().into_owned()),
            device_mode: "cuda".into(),
            num_ctx: 4096,
            kv_cache_type: "f16".into(),
            kv_cache_type_explicit: true,
            ..Default::default()
        };
        let err = plan_native_placement(&cfg, &gpu_tight, Some(24_000.0), &olmoe).unwrap_err();
        assert!(
            matches!(
                err,
                ZwaanError::Engine(EngineError::Native {
                    status: EngineStatus::Unsupported,
                    ..
                })
            ),
            "expected Unsupported for G3 HeteroMoe, got {err:?}"
        );
        assert!(err.to_string().contains("g3_dense_native"));

        // Explicit n_cpu_moe must also fail closed even on CPU-only.
        let cfg_exp = ZwaanConfig {
            llama_server_model: Some(olmoe.to_string_lossy().into_owned()),
            device_mode: "cpu".into(),
            n_cpu_moe: Some(4),
            num_ctx: 2048,
            ..Default::default()
        };
        let err_exp =
            plan_native_placement(&cfg_exp, &GpuTelemetry::cpu_only(), Some(24_000.0), &olmoe)
                .unwrap_err();
        assert!(matches!(
            err_exp,
            ZwaanError::Engine(EngineError::Native {
                status: EngineStatus::Unsupported,
                ..
            })
        ));
    }

    #[test]
    fn reconcile_surfaces_cuda_ctx_init_delta_and_protects_explicit_settings() {
        let tmp = TempDir::new().unwrap();
        let dense = write_dense_e4b_like_fixture(tmp.path());
        let pre_gpu = GpuTelemetry::simulated(3783.1, GpuBackendKind::Cuda, false);
        let post_gpu = GpuTelemetry::simulated(3695.2, GpuBackendKind::Cuda, false);
        let auto_cfg = ZwaanConfig {
            llama_server_model: Some(dense.to_string_lossy().into_owned()),
            device_mode: "cuda".into(),
            num_ctx: AUTO_NUM_CTX,
            kv_cache_type: "f16".into(),
            ..Default::default()
        };
        let pre = plan_native_placement(&auto_cfg, &pre_gpu, Some(24_000.0), &dense).unwrap();
        assert_eq!(
            pre.vram_measurement_phase,
            Some(VramMeasurementPhase::PreCudaInit)
        );
        let post = reconcile_native_placement_after_init(
            &auto_cfg,
            Some(&pre),
            &post_gpu,
            Some(24_000.0),
            &dense,
            NativeRuntimeCaps::g3_dense_native(),
        )
        .unwrap();
        let rec = post.vram_reconciliation.as_ref().unwrap();
        assert_eq!(
            rec.vram_measurement_phase,
            VramMeasurementPhase::PostCudaInit
        );
        assert_eq!(rec.cuda_ctx_init_reserve_basis, "measured");
        let delta_mib = rec.headroom_delta_bytes.unwrap() as f64 / 1_048_576.0;
        assert!(
            (delta_mib + 87.9).abs() < 0.2,
            "expected ~ -87.9 MiB delta, got {delta_mib:.2}"
        );
        assert!(rec.cuda_ctx_init_reserve_bytes as f64 / 1_048_576.0 >= 87.7);

        // Explicit n_gpu_layers matching pre_init cannot be silently lowered after -87.9 MiB drop.
        let exp_cfg = ZwaanConfig {
            llama_server_model: Some(dense.to_string_lossy().into_owned()),
            device_mode: "cuda".into(),
            num_ctx: 4096,
            n_gpu_layers: Some(pre.placement.n_gpu_layers),
            kv_cache_type: "f16".into(),
            kv_cache_type_explicit: true,
            ..Default::default()
        };
        let pre_exp = plan_native_placement(&exp_cfg, &pre_gpu, Some(24_000.0), &dense).unwrap();
        let mut post_lower = post_gpu.clone();
        // Force a clear drop below pre_exp's explicit n_gpu_layers budget.
        post_lower.free_mib = 2000.0;
        post_lower.gpus[0].free_mib = 2000.0;
        let err = reconcile_native_placement_after_init(
            &exp_cfg,
            Some(&pre_exp),
            &post_lower,
            Some(24_000.0),
            &dense,
            NativeRuntimeCaps::g3_dense_native(),
        )
        .unwrap_err();
        assert!(matches!(err, ZwaanError::MemoryBudget(_)), "got {err:?}");
    }
}
