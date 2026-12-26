//! Types, compatibility key, capability guard, config, and telemetry for Z7.4a prefix cache.

use serde::{Deserialize, Serialize};

use super::super::types::{RequestId, SeqSlot};

/// Reserved internal prefix rejected fail-closed from all callers.
pub const RESERVED_PRIVATE_SEQ_PREFIX: &str = "__private_seq_";

/// Errors returned by prefix-cache validation and operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PrefixCacheError {
    #[error("isolation_domain uses reserved prefix '{RESERVED_PRIVATE_SEQ_PREFIX}': {0}")]
    ReservedIsolationDomain(String),
    #[error("conflicting isolation_domain between request ({request}) and compat key ({compat})")]
    ConflictingIsolationDomain { request: String, compat: String },
    #[error("invalid prefix cache config: {0}")]
    InvalidConfig(String),
}

/// Explicit capability gate ensuring unsupported architectures fall back to uncached prefill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefixCacheSupport {
    Supported,
    Unsupported { reason: String },
}

impl PrefixCacheSupport {
    pub fn is_supported(&self) -> bool {
        matches!(self, Self::Supported)
    }

    pub fn unsupported_reason(&self) -> Option<&str> {
        match self {
            Self::Supported => None,
            Self::Unsupported { reason } => Some(reason.as_str()),
        }
    }
}

/// Evaluate whether automatic Z7.4a prefix caching is safe for the active engine configuration.
pub fn evaluate_prefix_cache_support(
    paged_kv: bool,
    is_hybrid_recurrent: bool,
    hybrid_checkpoint_verified: bool,
    has_swa_non_paged: bool,
) -> PrefixCacheSupport {
    if !paged_kv {
        return PrefixCacheSupport::Unsupported {
            reason: "paged_kv disabled; contiguous KV cannot COW-fork prefixes safely".to_string(),
        };
    }
    if is_hybrid_recurrent && !hybrid_checkpoint_verified {
        return PrefixCacheSupport::Unsupported {
            reason: "hybrid/recurrent architecture lacks verified checkpoint boundary".to_string(),
        };
    }
    if has_swa_non_paged {
        return PrefixCacheSupport::Unsupported {
            reason: "sliding-window attention lacks verified paged ring block support".to_string(),
        };
    }
    PrefixCacheSupport::Supported
}

/// Full exact compatibility key required before reusing any cached token prefix.
/// Every single field must match element-wise; hashes only accelerate lookup buckets.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrefixCacheCompatKey {
    pub isolation_domain: String,
    pub model_sha256: String,
    pub model_revision: String,
    pub tokenizer_sha256: String,
    pub arch_kind: String,
    pub adapter_id: String,
    pub rope_config_digest: String,
    pub kv_dtype_k: String,
    pub kv_dtype_v: String,
    pub exec_config_digest: String,
    pub block_size: u32,
    pub position_semantics: String,
}

impl PrefixCacheCompatKey {
    /// Returns the name of the first mismatched field, or `None` when all 12 fields match.
    pub fn first_mismatch(&self, other: &Self) -> Option<&'static str> {
        if self.isolation_domain != other.isolation_domain {
            Some("isolation_domain")
        } else if self.model_sha256 != other.model_sha256 {
            Some("model_sha256")
        } else if self.model_revision != other.model_revision {
            Some("model_revision")
        } else if self.tokenizer_sha256 != other.tokenizer_sha256 {
            Some("tokenizer_sha256")
        } else if self.arch_kind != other.arch_kind {
            Some("arch_kind")
        } else if self.adapter_id != other.adapter_id {
            Some("adapter_id")
        } else if self.rope_config_digest != other.rope_config_digest {
            Some("rope_config_digest")
        } else if self.kv_dtype_k != other.kv_dtype_k {
            Some("kv_dtype_k")
        } else if self.kv_dtype_v != other.kv_dtype_v {
            Some("kv_dtype_v")
        } else if self.exec_config_digest != other.exec_config_digest {
            Some("exec_config_digest")
        } else if self.block_size != other.block_size {
            Some("block_size")
        } else if self.position_semantics != other.position_semantics {
            Some("position_semantics")
        } else {
            None
        }
    }

    pub fn validate_domain(&self) -> Result<(), PrefixCacheError> {
        validate_isolation_domain(Some(self.isolation_domain.as_str()))
    }
}

/// Fail-closed check rejecting any caller-supplied `"__private_seq_"` prefix.
pub fn validate_isolation_domain(domain: Option<&str>) -> Result<(), PrefixCacheError> {
    if let Some(d) = domain {
        if d.starts_with(RESERVED_PRIVATE_SEQ_PREFIX)
            || d.trim_start().starts_with(RESERVED_PRIVATE_SEQ_PREFIX)
        {
            return Err(PrefixCacheError::ReservedIsolationDomain(d.to_string()));
        }
    }
    Ok(())
}

/// Configuration for `PrefixRadixCache` (disabled by default for backward compatibility).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefixCacheConfig {
    pub enabled: bool,
    pub max_retained_entries: usize,
    pub max_cached_blocks: usize,
    pub align_to_block_size: bool,
    pub retain_completed_seqs: bool,
    pub min_prefix_tokens: usize,
}

impl Default for PrefixCacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_retained_entries: 64,
            max_cached_blocks: 256,
            align_to_block_size: true,
            retain_completed_seqs: true,
            min_prefix_tokens: 1,
        }
    }
}

impl PrefixCacheConfig {
    pub fn validate(&self) -> Result<(), PrefixCacheError> {
        if self.min_prefix_tokens == 0 {
            return Err(PrefixCacheError::InvalidConfig(
                "min_prefix_tokens must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Cold vs warm prefix-cache telemetry (additive `#[serde(default)]` on `SchedulerSnapshot`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixCacheTelemetry {
    pub hits: u64,
    pub misses: u64,
    pub compatible_hits: u64,
    pub incompatible_rejections: u64,
    pub hash_collisions: u64,
    pub reused_tokens: u64,
    pub saved_prefill_tokens: u64,
    pub evictions: u64,
    pub cow_forks: u64,
    pub lookup_us_total: u64,
    pub restore_us_total: u64,
    pub retained_entries: u64,
    pub retained_tokens: u64,
    #[serde(default)]
    pub cold_requests: u64,
    #[serde(default)]
    pub warm_requests: u64,
    #[serde(default)]
    pub cold_prefill_tokens: u64,
    #[serde(default)]
    pub warm_prefill_tokens: u64,
    #[serde(default)]
    pub cold_prefill_us_total: u64,
    #[serde(default)]
    pub warm_prefill_us_total: u64,
    #[serde(default)]
    pub cold_ttft_us_total: u64,
    #[serde(default)]
    pub warm_ttft_us_total: u64,
    #[serde(default)]
    pub unsupported_fallbacks: u64,
}

/// Result returned when `lookup_longest_prefix` finds a compatible live prefix entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixLookupHit {
    pub entry_id: u64,
    pub matched_len: usize,
    pub source_req_id: Option<RequestId>,
    pub source_slot: SeqSlot,
    pub retained_by_cache: bool,
}
