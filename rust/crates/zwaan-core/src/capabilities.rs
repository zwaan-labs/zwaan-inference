//! Composable model capability representation derived from GGUF metadata and tensor topology.
//!
//! Architecture family names (`gemma4`, `qwen35`, `llama`, ...) are kept strictly for display
//! and diagnostics — NEVER as hardcoded optimization switches. Every planner and gateway
//! decision inspects these composable traits instead.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub use zwaan_engine_core::capabilities::{
    ggml_type_name, ggml_type_p3_unrepack_supported, ggml_type_repack_supported, GGML_TYPE_BF16,
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4, GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    #[default]
    CausalLm,
    Embedding,
    MultimodalProjector,
    LoraAdapter,
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum DetectionConfidence {
    #[default]
    Full,
    PartialFallback,
    UnknownUpstream,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RecurrentKind {
    #[default]
    None,
    SsmMamba,
    DeltaNet,
    Rwkv,
    ShortConv,
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct AttentionTopology {
    pub full_attn_layers: usize,
    pub swa_layers: usize,
    pub swa_window: u64,
    pub head_count: u64,
    pub head_count_kv: u64,
    pub head_dim_k: u64,
    pub head_dim_v: u64,
    pub head_dim_k_swa: u64,
    pub head_dim_v_swa: u64,
    pub full_attention_interval: usize,
    pub has_kv_sharing: bool,
    #[serde(default)]
    pub has_sparse_indexer: bool,
    #[serde(default)]
    pub indexer_head_size: u64,
    #[serde(default)]
    pub indexer_top_k: u64,
    #[serde(default)]
    pub indexer_kv_elems_per_token: u64,
    pub kv_elems_per_token: u64,
    pub swa_kv_elems_fixed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct RecurrentTopology {
    pub kind: RecurrentKind,
    pub recurrent_layers: usize,
    pub conv_kernel: u64,
    pub state_size: u64,
    pub inner_size: u64,
    pub group_count: u64,
    pub time_step_rank: u64,
    pub wkv_head_size: u64,
    pub token_shift_count: u64,
    pub shortconv_l_cache: u64,
    /// Exact O(1) recurrent state bytes per sequence across all recurrent layers (independent of `num_ctx`).
    pub state_bytes_per_seq: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ExpertTopology {
    pub routed_moe_layers: usize,
    pub expert_count: u64,
    pub expert_used_default: u64,
    pub has_shared_expert: bool,
    pub has_shared_dense_mlp: bool,
    pub moe_total_mib: f64,
    pub p3_arena_mib: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct StructuralTraits {
    pub has_loop_layers: bool,
    pub loop_start: i64,
    pub loop_end: i64,
    pub loop_count: u64,
    pub has_per_layer_embd: bool,
    #[serde(default)]
    pub ple_mib: f64,
    #[serde(default)]
    pub hyper_connection_count: u64,
    pub has_mtp_nextn: bool,
    #[serde(default)]
    pub mtp_non_moe_mib: f64,
    #[serde(default)]
    pub mtp_moe_mib: f64,
    #[serde(default)]
    pub shard_count: usize,
    pub has_output_weight: bool,
    pub context_length_train: u64,
    pub vocab_size: u64,
    pub embd_dim: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingCapability {
    pub is_embedding_only: bool,
    pub default_pooling: String,
    pub causal_attn: bool,
}

impl Default for EmbeddingCapability {
    fn default() -> Self {
        Self {
            is_embedding_only: false,
            default_pooling: "none".into(),
            causal_attn: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct VisionCapability {
    pub is_projector_file: bool,
    pub has_vision_encoder: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projector_type: Option<String>,
    pub projection_dim: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_mmproj_path: Option<String>,
    pub mmproj_size_mib: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct QuantGroupHistogram {
    pub bytes_by_type: BTreeMap<u32, u64>,
    pub total_bytes: u64,
}

impl QuantGroupHistogram {
    pub fn record(&mut self, ttype: u32, bytes: u64) {
        if bytes == 0 {
            return;
        }
        *self.bytes_by_type.entry(ttype).or_insert(0) += bytes;
        self.total_bytes = self.total_bytes.saturating_add(bytes);
    }

    pub fn primary_type(&self) -> Option<u32> {
        self.bytes_by_type
            .iter()
            .max_by_key(|(_, &b)| b)
            .map(|(&t, _)| t)
    }

    pub fn repackable_ratio(&self, is_neon_only: bool) -> f64 {
        if self.total_bytes == 0 {
            return 0.0;
        }
        let rep: u64 = self
            .bytes_by_type
            .iter()
            .filter(|(&t, _)| ggml_type_repack_supported(t, is_neon_only))
            .map(|(_, &b)| b)
            .sum();
        (rep as f64) / (self.total_bytes as f64)
    }

    pub fn has_p3_incompatible_repack(&self, is_neon_only: bool) -> bool {
        self.bytes_by_type.keys().any(|&t| {
            ggml_type_repack_supported(t, is_neon_only) && !ggml_type_p3_unrepack_supported(t)
        })
    }

    pub fn summary_tag(&self) -> String {
        if self.bytes_by_type.is_empty() {
            return "none".into();
        }
        let mut pairs: Vec<(u32, u64)> = self.bytes_by_type.iter().map(|(&t, &b)| (t, b)).collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        pairs
            .into_iter()
            .take(3)
            .map(|(t, _)| ggml_type_name(t))
            .collect::<Vec<_>>()
            .join("+")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct QuantInventory {
    pub attn: QuantGroupHistogram,
    pub dense_ffn: QuantGroupHistogram,
    pub moe_exps: QuantGroupHistogram,
    pub shared_ffn: QuantGroupHistogram,
    pub ssm: QuantGroupHistogram,
    pub embd: QuantGroupHistogram,
    pub lm_head: QuantGroupHistogram,
    pub other: QuantGroupHistogram,
}

impl QuantInventory {
    pub fn primary_weight_tag(&self) -> String {
        let dominant = [
            &self.moe_exps,
            &self.dense_ffn,
            &self.attn,
            &self.ssm,
            &self.shared_ffn,
        ]
        .into_iter()
        .max_by_key(|h| h.total_bytes);
        dominant
            .filter(|h| h.total_bytes > 0)
            .map(QuantGroupHistogram::summary_tag)
            .unwrap_or_else(|| "unknown".into())
    }

    pub fn signature(&self) -> String {
        format!(
            "attn={}|ffn={}|moe={}|ssm={}|lm={}",
            self.attn.summary_tag(),
            self.dense_ffn.summary_tag(),
            self.moe_exps.summary_tag(),
            self.ssm.summary_tag(),
            self.lm_head.summary_tag(),
        )
    }

    /// Fraction of Dense + Attention + SSM + Shared FFN weight bytes eligible for `CPU_REPACK`.
    pub fn dense_repackable_ratio(&self, is_neon_only: bool) -> f64 {
        let mut total = 0u64;
        let mut rep = 0u64;
        for hist in [&self.attn, &self.dense_ffn, &self.shared_ffn, &self.ssm] {
            total = total.saturating_add(hist.total_bytes);
            for (&t, &b) in &hist.bytes_by_type {
                if ggml_type_repack_supported(t, is_neon_only) {
                    rep = rep.saturating_add(b);
                }
            }
        }
        if total == 0 {
            0.0
        } else {
            (rep as f64) / (total as f64)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct LayerWeightProfile {
    pub layer_idx: usize,
    pub attn_bytes: u64,
    pub dense_ffn_bytes: u64,
    pub moe_bytes: u64,
    pub shared_bytes: u64,
    pub ssm_bytes: u64,
    pub other_bytes: u64,
    pub is_full_attn: bool,
    pub is_swa: bool,
    pub is_recurrent: bool,
    pub has_routed_moe: bool,
    pub kv_elems_per_token: u64,
    pub swa_kv_elems_fixed: u64,
    pub rec_state_bytes_per_seq: u64,
    pub exec_weight: u64,
}

impl LayerWeightProfile {
    pub fn total_bytes(&self) -> u64 {
        self.attn_bytes
            .saturating_add(self.dense_ffn_bytes)
            .saturating_add(self.moe_bytes)
            .saturating_add(self.shared_bytes)
            .saturating_add(self.ssm_bytes)
            .saturating_add(self.other_bytes)
    }

    pub fn non_moe_bytes(&self) -> u64 {
        self.total_bytes().saturating_sub(self.moe_bytes)
    }

    pub fn total_mib(&self) -> f64 {
        (self.total_bytes() as f64) / 1_048_576.0
    }

    pub fn non_moe_mib(&self) -> f64 {
        (self.non_moe_bytes() as f64) / 1_048_576.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ModelCapabilities {
    pub arch_raw: String,
    pub model_kind: ModelKind,
    pub n_layers: usize,
    pub attention: AttentionTopology,
    pub recurrent: RecurrentTopology,
    pub experts: ExpertTopology,
    pub structure: StructuralTraits,
    pub embedding: EmbeddingCapability,
    pub vision: VisionCapability,
    pub quants: QuantInventory,
    pub layers: Vec<LayerWeightProfile>,
    pub detection_confidence: DetectionConfidence,
    pub embd_mib: f64,
    pub lm_head_mib: f64,
    pub total_weight_mib: f64,
}

impl ModelCapabilities {
    pub fn has_attention(&self) -> bool {
        self.attention.full_attn_layers > 0 || self.attention.swa_layers > 0
    }

    pub fn has_recurrent(&self) -> bool {
        self.recurrent.recurrent_layers > 0 || self.recurrent.kind != RecurrentKind::None
    }

    pub fn has_routed_moe(&self) -> bool {
        self.experts.routed_moe_layers > 0
    }

    pub fn is_dense(&self) -> bool {
        self.model_kind == ModelKind::CausalLm && !self.has_routed_moe()
    }

    pub fn is_pure_recurrent(&self) -> bool {
        self.has_recurrent() && !self.has_attention()
    }

    pub fn is_hybrid_recurrent(&self) -> bool {
        self.has_recurrent() && self.has_attention()
    }

    /// Replaces hardcoded architecture-name lists (`inkling2`/`inkling2_loop`) with structural traits:
    /// looped transformer stacks multiply intermediate KQ buffer pressure and need conservative ubatching.
    pub fn requires_conservative_ubatch(&self) -> bool {
        self.structure.has_loop_layers
    }

    /// O(1) recurrent state memory in MiB for `n_seq_max` concurrent sequences (independent of `num_ctx`).
    pub fn recurrent_state_mib(&self, n_seq_max: u32) -> f64 {
        let seqs = u64::from(n_seq_max.max(1));
        ((self.recurrent.state_bytes_per_seq.saturating_mul(seqs)) as f64) / 1_048_576.0
    }

    /// O(n_ctx) full-attention KV + sparse indexer KV + fixed SWA KV memory in MiB (`0.0` on pure SSM/Recurrent models).
    pub fn kv_cache_mib(&self, num_ctx: u32, kv_bytes_per_elem: f64) -> f64 {
        if !self.has_attention() {
            return 0.0;
        }
        let per_tok = self
            .attention
            .kv_elems_per_token
            .saturating_add(self.attention.indexer_kv_elems_per_token);
        let elems =
            (f64::from(num_ctx) * (per_tok as f64)) + (self.attention.swa_kv_elems_fixed as f64);
        (elems * kv_bytes_per_elem) / 1_048_576.0
    }

    /// Human-readable composable architecture class label for CLI, API, and WebUI.
    pub fn architecture_class_label(&self) -> String {
        match self.model_kind {
            ModelKind::Embedding => return "Embedding".into(),
            ModelKind::MultimodalProjector => return "Vision-Projector".into(),
            ModelKind::LoraAdapter => return "LoRA-Adapter".into(),
            ModelKind::Unknown => return "Unknown".into(),
            ModelKind::CausalLm => {}
        }
        if self.detection_confidence == DetectionConfidence::UnknownUpstream {
            return "Unknown-Upstream".into();
        }
        let mut parts: Vec<&str> = Vec::new();
        if self.is_pure_recurrent() {
            parts.push("Pure-Recurrent");
        } else if self.is_hybrid_recurrent() {
            parts.push("Hybrid-Recurrent");
        } else if self.attention.swa_layers > 0 && self.attention.full_attn_layers > 0 {
            parts.push("Attn+SWA");
        } else if self.attention.swa_layers > 0 {
            parts.push("SWA");
        }

        if self.has_routed_moe() {
            parts.push("MoE");
        } else {
            parts.push("Dense");
        }
        if self.structure.has_loop_layers {
            parts.push("Looped");
        }
        parts.join("-")
    }

    /// Stable canonical fingerprint of this model's topology (used in `CalibrationStore` key).
    pub fn capabilities_signature(&self) -> String {
        let raw = format!(
            "kind={:?}|conf={:?}|L={}|fa={}|swa={}:{}|rec={:?}:{}|moe={}:{}/{}|loop={}|emb={}:{}|q={}",
            self.model_kind,
            self.detection_confidence,
            self.n_layers,
            self.attention.full_attn_layers,
            self.attention.swa_layers,
            self.attention.swa_window,
            self.recurrent.kind,
            self.recurrent.recurrent_layers,
            self.experts.routed_moe_layers,
            self.experts.expert_count,
            self.experts.expert_used_default,
            self.structure.has_loop_layers,
            self.embedding.is_embedding_only,
            self.embedding.default_pooling,
            self.quants.signature(),
        );
        // 64-bit FNV-1a hex digest (zero external crates).
        let mut h: u64 = 0xcbf29ce484222325;
        for b in raw.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
        format!("{h:016x}")
    }
}

/// Compute exact per-layer recurrent state bytes (F32 conv + F32 SSM/WKV state), matching
/// `llama_hparams::n_embd_r()` + `llama_hparams::n_embd_s()` in upstream `llama.cpp`.
pub fn compute_recurrent_layer_state_bytes(embd_dim: u64, rec: &RecurrentTopology) -> u64 {
    let n_r = if rec.wkv_head_size > 0 {
        rec.token_shift_count.max(2).saturating_mul(embd_dim)
    } else if rec.shortconv_l_cache > 1 {
        embd_dim.saturating_mul(rec.shortconv_l_cache - 1)
    } else if rec.conv_kernel > 1 {
        let conv_channels = rec.inner_size.saturating_add(
            2u64.saturating_mul(rec.group_count)
                .saturating_mul(rec.state_size),
        );
        (rec.conv_kernel - 1).saturating_mul(conv_channels)
    } else {
        0
    };

    let n_s = if rec.wkv_head_size > 0 {
        embd_dim.saturating_mul(rec.wkv_head_size)
    } else {
        rec.state_size.saturating_mul(rec.inner_size)
    };

    // llama_memory_recurrent allocates state tensors as GGML_TYPE_F32 (4 bytes/element).
    n_r.saturating_add(n_s).saturating_mul(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurrent_state_is_o1_and_pure_ssm_has_zero_kv_cache() {
        // Mamba-2.8B style params: d_inner=5120, d_conv=4, d_state=16, 64 layers
        let mut rec = RecurrentTopology {
            kind: RecurrentKind::SsmMamba,
            recurrent_layers: 64,
            conv_kernel: 4,
            state_size: 16,
            inner_size: 5120,
            group_count: 1,
            ..Default::default()
        };
        let per_layer = compute_recurrent_layer_state_bytes(2560, &rec);
        assert_eq!(per_layer, (3 * (5120 + 32) + 16 * 5120) * 4);
        rec.state_bytes_per_seq = per_layer * 64;

        let caps = ModelCapabilities {
            arch_raw: "mamba".into(),
            model_kind: ModelKind::CausalLm,
            n_layers: 64,
            recurrent: rec,
            ..Default::default()
        };
        assert!(caps.is_pure_recurrent());
        assert!(!caps.has_attention());
        assert_eq!(caps.kv_cache_mib(131_072, 2.0), 0.0);
        let rs_1 = caps.recurrent_state_mib(1);
        let rs_4 = caps.recurrent_state_mib(4);
        assert!((rs_1 - 23.77).abs() < 0.1, "got {rs_1}");
        assert!((rs_4 - rs_1 * 4.0).abs() < 0.01);
        assert_eq!(caps.architecture_class_label(), "Pure-Recurrent-Dense");
    }

    #[test]
    fn quant_inventory_tracks_repack_and_p3_compatibility() {
        let mut q = QuantInventory::default();
        q.dense_ffn.record(GGML_TYPE_Q4_K, 800);
        q.dense_ffn.record(GGML_TYPE_Q6_K, 200);
        assert!((q.dense_repackable_ratio(false) - 0.8).abs() < 1e-6);
        assert!((q.dense_repackable_ratio(true) - 1.0).abs() < 1e-6);

        q.moe_exps.record(GGML_TYPE_Q4_K, 900);
        q.moe_exps.record(GGML_TYPE_Q5_K, 100);
        assert!(!q.moe_exps.has_p3_incompatible_repack(false)); // x86 doesn't repack Q5_K
        assert!(q.moe_exps.has_p3_incompatible_repack(true)); // ARM NEON repacks Q5_K without P3 unrepacker
    }
}
