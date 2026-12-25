use serde::{Deserialize, Serialize};

use crate::capabilities::{DetectionConfidence, ModelCapabilities, ModelKind};
use crate::config::{ZwaanConfig, AUTO_NUM_CTX};
use crate::error::{Result, ZwaanError};

const AUTO_CONTEXT_CEILING: u32 = 32_768;
const AUTO_CONTEXT_FLOOR: u32 = 512;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EffectiveMemoryConfig {
    pub auto_context: bool,
    pub auto_kv: bool,
    pub num_ctx: u32,
    pub kv_cache_type: String,
    /// Candidates in descending order, including the accepted context.
    pub attempted_contexts: Vec<u32>,
    pub reason: String,
}

pub(crate) fn resolve_inputs(
    cfg: &ZwaanConfig,
    caps: &ModelCapabilities,
    free_ram_mib: Option<f64>,
) -> Result<(ZwaanConfig, Vec<u32>)> {
    const EXPLICIT: &str = "Choose explicit context and KV settings for this model.";
    if caps.detection_confidence != DetectionConfidence::Full
        || caps.model_kind != ModelKind::CausalLm
        || !caps.has_attention()
        || !caps.total_weight_mib.is_finite()
        || caps.total_weight_mib <= 0.0
    {
        return Err(ZwaanError::InvalidConfig(format!(
            "Auto Memory Config requires a supported GGUF causal model with validated attention and resident-weight metadata. {EXPLICIT}"
        )));
    }
    if !free_ram_mib.is_some_and(|r| r.is_finite() && r > 0.0) {
        return Err(ZwaanError::InvalidConfig(
            "Auto Memory Config requires current available system RAM telemetry.".into(),
        ));
    }

    let attn = &caps.attention;
    let dims = [
        (attn.full_attn_layers > 0).then_some((attn.head_dim_k, attn.head_dim_v)),
        (attn.swa_layers > 0).then_some((attn.head_dim_k_swa, attn.head_dim_v_swa)),
    ];
    if attn.head_count_kv == 0 || dims.iter().flatten().any(|&(k, v)| k == 0 || v == 0) {
        return Err(ZwaanError::InvalidConfig(format!(
            "Auto Memory Config could not validate K/V head dimensions. {EXPLICIT}"
        )));
    }

    let mut effective = cfg.clone();
    if cfg.kv_cache_type == "auto" {
        // Stock llama.cpp's unquantized KV baseline; never fall back to lossy cache codecs.
        effective.kv_cache_type = "f16".into();
    } else if !matches!(cfg.kv_cache_type.as_str(), "f32" | "f16" | "bf16") {
        // The allowed quantized codecs in config all use 32-element GGML blocks.
        if dims
            .iter()
            .flatten()
            .any(|&(k, v)| k % 32 != 0 || v % 32 != 0)
            || cfg.flash_attn == "off"
        {
            return Err(ZwaanError::InvalidConfig(format!(
                "Auto Memory Config cannot use explicit KV codec {} with this model's head dimensions or Flash Attention disabled. The requested codec was not changed.",
                cfg.kv_cache_type
            )));
        }
    }

    let contexts = if cfg.num_ctx == AUTO_NUM_CTX {
        let trained = caps.structure.context_length_train;
        if trained == 0 {
            return Err(ZwaanError::InvalidConfig(format!(
                "Auto Memory Config requires a known GGUF training context. {EXPLICIT}"
            )));
        }
        context_candidates(trained)
    } else if cfg.num_ctx == 0 {
        return Err(ZwaanError::InvalidConfig(
            "Auto Memory Config cannot budget the upstream context sentinel 0; use a positive context or 'auto'.".into(),
        ));
    } else {
        vec![cfg.num_ctx]
    };
    Ok((effective, contexts))
}

pub(crate) fn context_candidates(trained: u64) -> Vec<u32> {
    let mut ctx = trained.min(u64::from(AUTO_CONTEXT_CEILING)) as u32;
    let floor = ctx.min(AUTO_CONTEXT_FLOOR);
    let mut out = vec![ctx];
    while ctx > floor {
        ctx = (ctx / 2).max(floor);
        out.push(ctx);
    }
    out
}

pub(crate) fn try_contexts<T>(
    auto_context: bool,
    candidates: Vec<u32>,
    mut plan: impl FnMut(u32) -> Result<T>,
) -> Result<(T, Vec<u32>)> {
    let mut attempted = Vec::new();
    let count = candidates.len();
    for ctx in candidates {
        attempted.push(ctx);
        match plan(ctx) {
            Ok(plan) => return Ok((plan, attempted)),
            Err(ZwaanError::MemoryBudget(_)) if auto_context && attempted.len() < count => {}
            Err(ZwaanError::MemoryBudget(message)) if auto_context => {
                return Err(ZwaanError::MemoryBudget(format!(
                    "Auto Memory Config exhausted context candidates {attempted:?} without changing the KV codec. {message}"
                )));
            }
            Err(e) => return Err(e),
        }
    }
    Err(ZwaanError::InvalidConfig(
        "Auto Memory Config generated no context candidate.".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::{AttentionTopology, StructuralTraits};

    fn tiny_caps() -> ModelCapabilities {
        ModelCapabilities {
            model_kind: ModelKind::CausalLm,
            detection_confidence: DetectionConfidence::Full,
            total_weight_mib: 1.2,
            structure: StructuralTraits {
                context_length_train: 128,
                ..Default::default()
            },
            attention: AttentionTopology {
                full_attn_layers: 5,
                head_count: 8,
                head_count_kv: 4,
                head_dim_k: 8,
                head_dim_v: 8,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn tiny_geometry_receives_f16_and_trained_context() {
        let cfg = ZwaanConfig {
            num_ctx: AUTO_NUM_CTX,
            kv_cache_type: "auto".into(),
            ..Default::default()
        };
        let (resolved, tries) = resolve_inputs(&cfg, &tiny_caps(), Some(2048.0)).unwrap();
        assert_eq!(resolved.kv_cache_type, "f16");
        assert_eq!(tries, [128]);
        assert_eq!(cfg.kv_cache_type, "auto");
        assert_eq!(cfg.num_ctx, AUTO_NUM_CTX);
    }

    #[test]
    fn explicit_axes_are_never_replaced() {
        let cfg = ZwaanConfig {
            num_ctx: 173,
            kv_cache_type: "auto".into(),
            ..Default::default()
        };
        assert_eq!(
            resolve_inputs(&cfg, &tiny_caps(), Some(2048.0)).unwrap().1,
            [173]
        );
        let bad_kv = ZwaanConfig {
            num_ctx: AUTO_NUM_CTX,
            kv_cache_type: "q4_0".into(),
            ..Default::default()
        };
        assert!(resolve_inputs(&bad_kv, &tiny_caps(), Some(2048.0))
            .unwrap_err()
            .to_string()
            .contains("was not changed"));
        let full_kv = ZwaanConfig {
            kv_cache_type: "f32".into(),
            ..bad_kv
        };
        assert_eq!(
            resolve_inputs(&full_kv, &tiny_caps(), Some(2048.0))
                .unwrap()
                .0
                .kv_cache_type,
            "f32"
        );
    }

    #[test]
    fn only_typed_budget_errors_retry() {
        let candidates = context_candidates(1_000_000);
        assert_eq!(candidates, [32768, 16384, 8192, 4096, 2048, 1024, 512]);
        let (picked, attempts) = try_contexts(true, candidates.clone(), |n| {
            if n > 8192 {
                Err(ZwaanError::MemoryBudget("fixture".into()))
            } else {
                Ok(n)
            }
        })
        .unwrap();
        assert_eq!((picked, attempts), (8192, vec![32768, 16384, 8192]));
        let mut seen = 0;
        assert!(matches!(
            try_contexts::<()>(true, candidates.clone(), |_| {
                seen += 1;
                Err(ZwaanError::InvalidConfig("not memory".into()))
            }),
            Err(ZwaanError::InvalidConfig(_))
        ));
        assert_eq!(seen, 1);
        let denied = try_contexts::<()>(true, candidates, |_| {
            Err(ZwaanError::MemoryBudget("fixture".into()))
        });
        assert!(denied
            .unwrap_err()
            .to_string()
            .contains("without changing the KV codec"));
    }

    #[test]
    fn unsupported_metadata_and_missing_ram_are_not_guessed() {
        let cfg = ZwaanConfig {
            num_ctx: AUTO_NUM_CTX,
            kv_cache_type: "auto".into(),
            ..Default::default()
        };
        let mut caps = tiny_caps();
        assert!(resolve_inputs(&cfg, &caps, None).is_err());
        caps.detection_confidence = DetectionConfidence::UnknownUpstream;
        assert!(resolve_inputs(&cfg, &caps, Some(2048.0)).is_err());
        caps.detection_confidence = DetectionConfidence::Full;
        caps.attention.head_dim_v = 0;
        assert!(resolve_inputs(&cfg, &caps, Some(2048.0)).is_err());
    }
}
