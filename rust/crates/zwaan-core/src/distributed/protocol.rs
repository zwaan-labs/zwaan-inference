//! Distributed execution protocol types, identity validation, and capability negotiation.
//!
//! Pure deterministic Rust with zero network I/O. Every compatibility check inspects all
//! identity fields element-wise and fails closed on the first mismatch.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::scheduler::prefix_cache::{
    validate_isolation_domain, PrefixCacheError, RESERVED_PRIVATE_SEQ_PREFIX,
};

/// Wire-schema version for Z9 distributed coordination messages.
pub const DISTRIBUTED_PROTOCOL_VERSION: u32 = 1;

/// Explicit boundary separating single-host multi-device execution from multi-node clusters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionScope {
    LocalMultiDevice,
    MultiNodeDistributed,
}

impl ExecutionScope {
    pub fn requires_network_transport(self) -> bool {
        matches!(self, Self::MultiNodeDistributed)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalMultiDevice => "local_multi_device",
            Self::MultiNodeDistributed => "multi_node_distributed",
        }
    }
}

/// Stable identifier for a distributed execution worker endpoint.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WorkerId(pub String);

impl WorkerId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

impl fmt::Display for WorkerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Monotonic identifier for a distributed inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RequestId(pub u64);

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "req-{}", self.0)
    }
}

/// Validated tenant isolation domain; rejects empty values and the reserved internal prefix.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IsolationDomain(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum ProtocolError {
    #[error("isolation_domain uses reserved prefix '{RESERVED_PRIVATE_SEQ_PREFIX}': {0}")]
    ReservedIsolationDomain(String),
    #[error("isolation_domain must not be empty or whitespace-only")]
    EmptyIsolationDomain,
}

impl IsolationDomain {
    pub fn new(domain: impl Into<String>) -> Result<Self, ProtocolError> {
        let candidate = domain.into();
        Self::validate_str(&candidate)?;
        Ok(Self(candidate))
    }

    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    pub fn validate(&self) -> Result<(), ProtocolError> {
        Self::validate_str(&self.0)
    }

    pub fn validate_optional(domain: Option<&str>) -> Result<(), ProtocolError> {
        if let Some(d) = domain {
            Self::validate_str(d)?;
        }
        Ok(())
    }

    fn validate_str(domain: &str) -> Result<(), ProtocolError> {
        validate_isolation_domain(Some(domain)).map_err(|err| match err {
            PrefixCacheError::ReservedIsolationDomain(raw) => {
                ProtocolError::ReservedIsolationDomain(raw)
            }
            PrefixCacheError::ConflictingIsolationDomain { request, .. }
            | PrefixCacheError::InvalidConfig(request) => {
                ProtocolError::ReservedIsolationDomain(request)
            }
        })?;
        if domain.trim().is_empty() {
            return Err(ProtocolError::EmptyIsolationDomain);
        }
        Ok(())
    }
}

/// Exact field mismatch reported when comparing two [`ModelIdentity`] descriptors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum CompatMismatchReason {
    #[error("model_sha256 mismatch (expected {expected}, actual {actual})")]
    ModelSha256 { expected: String, actual: String },
    #[error("tokenizer_sha256 mismatch (expected {expected}, actual {actual})")]
    TokenizerSha256 { expected: String, actual: String },
    #[error("arch_kind mismatch (expected {expected}, actual {actual})")]
    ArchKind { expected: String, actual: String },
    #[error("kv_dtype_k mismatch (expected {expected}, actual {actual})")]
    KvDtypeK { expected: String, actual: String },
    #[error("kv_dtype_v mismatch (expected {expected}, actual {actual})")]
    KvDtypeV { expected: String, actual: String },
    #[error("block_size mismatch (expected {expected}, actual {actual})")]
    BlockSize { expected: u32, actual: u32 },
    #[error("compat_digest mismatch (expected {expected}, actual {actual})")]
    CompatDigest { expected: String, actual: String },
    #[error("quant_format mismatch (expected {expected}, actual {actual})")]
    QuantFormat { expected: String, actual: String },
}

impl CompatMismatchReason {
    pub fn field_name(&self) -> &'static str {
        match self {
            Self::ModelSha256 { .. } => "model_sha256",
            Self::TokenizerSha256 { .. } => "tokenizer_sha256",
            Self::ArchKind { .. } => "arch_kind",
            Self::KvDtypeK { .. } => "kv_dtype_k",
            Self::KvDtypeV { .. } => "kv_dtype_v",
            Self::BlockSize { .. } => "block_size",
            Self::CompatDigest { .. } => "compat_digest",
            Self::QuantFormat { .. } => "quant_format",
        }
    }
}

/// Full execution-compatibility identity for a loaded model artifact and KV layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelIdentity {
    pub model_sha256: String,
    pub tokenizer_sha256: String,
    pub arch_kind: String,
    pub kv_dtype_k: String,
    pub kv_dtype_v: String,
    pub block_size: u32,
    pub compat_digest: String,
    pub quant_format: String,
}

impl ModelIdentity {
    /// Rejects blank identity fields or zero KV block sizes before compatibility checks.
    pub fn validate(&self) -> Result<(), String> {
        let checks = [
            ("model_sha256", self.model_sha256.as_str()),
            ("tokenizer_sha256", self.tokenizer_sha256.as_str()),
            ("arch_kind", self.arch_kind.as_str()),
            ("kv_dtype_k", self.kv_dtype_k.as_str()),
            ("kv_dtype_v", self.kv_dtype_v.as_str()),
            ("compat_digest", self.compat_digest.as_str()),
            ("quant_format", self.quant_format.as_str()),
        ];
        for (field, value) in checks {
            if value.trim().is_empty() {
                return Err(format!("{field} must not be empty"));
            }
        }
        if self.block_size == 0 {
            return Err("block_size must be >= 1".to_string());
        }
        Ok(())
    }

    /// Compares every compatibility field individually; never relies on `compat_digest` alone.
    pub fn verify_compatible(&self, other: &Self) -> Result<(), CompatMismatchReason> {
        if self.model_sha256 != other.model_sha256 {
            return Err(CompatMismatchReason::ModelSha256 {
                expected: self.model_sha256.clone(),
                actual: other.model_sha256.clone(),
            });
        }
        if self.tokenizer_sha256 != other.tokenizer_sha256 {
            return Err(CompatMismatchReason::TokenizerSha256 {
                expected: self.tokenizer_sha256.clone(),
                actual: other.tokenizer_sha256.clone(),
            });
        }
        if self.arch_kind != other.arch_kind {
            return Err(CompatMismatchReason::ArchKind {
                expected: self.arch_kind.clone(),
                actual: other.arch_kind.clone(),
            });
        }
        if self.kv_dtype_k != other.kv_dtype_k {
            return Err(CompatMismatchReason::KvDtypeK {
                expected: self.kv_dtype_k.clone(),
                actual: other.kv_dtype_k.clone(),
            });
        }
        if self.kv_dtype_v != other.kv_dtype_v {
            return Err(CompatMismatchReason::KvDtypeV {
                expected: self.kv_dtype_v.clone(),
                actual: other.kv_dtype_v.clone(),
            });
        }
        if self.block_size != other.block_size {
            return Err(CompatMismatchReason::BlockSize {
                expected: self.block_size,
                actual: other.block_size,
            });
        }
        if self.compat_digest != other.compat_digest {
            return Err(CompatMismatchReason::CompatDigest {
                expected: self.compat_digest.clone(),
                actual: other.compat_digest.clone(),
            });
        }
        if self.quant_format != other.quant_format {
            return Err(CompatMismatchReason::QuantFormat {
                expected: self.quant_format.clone(),
                actual: other.quant_format.clone(),
            });
        }
        Ok(())
    }
}

/// Capabilities advertised by a worker during registration and negotiation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerCapabilities {
    pub worker_id: WorkerId,
    pub scope: ExecutionScope,
    pub device_count: u32,
    pub total_usable_vram_bytes: u64,
    pub max_concurrent_requests: u32,
    pub supports_paged_kv: bool,
    pub supports_prefix_sharing: bool,
    pub protocol_version: u32,
    pub loaded_model: Option<ModelIdentity>,
    pub transport_rtt_us: Option<u64>,
}

/// Coordinator requirements a worker must satisfy before admission to the active pool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityRequirements {
    pub required_scope: Option<ExecutionScope>,
    pub min_protocol_version: u32,
    pub max_protocol_version: u32,
    pub required_model: ModelIdentity,
    pub require_paged_kv: bool,
    pub require_prefix_sharing: bool,
    pub min_usable_vram_bytes: u64,
}

/// Accepted worker capability contract produced by [`CapabilityNegotiator::negotiate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NegotiationSummary {
    pub worker_id: WorkerId,
    pub agreed_protocol_version: u32,
    pub scope: ExecutionScope,
    pub device_count: u32,
    pub usable_vram_bytes: u64,
    pub max_concurrent_requests: u32,
    pub supports_paged_kv: bool,
    pub supports_prefix_sharing: bool,
    pub transport_rtt_us: Option<u64>,
}

/// Fail-closed rejection returned when worker capabilities violate coordinator requirements.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
pub enum NegotiationError {
    #[error("invalid protocol version range: min={min} > max={max}")]
    InvalidProtocolRange { min: u32, max: u32 },
    #[error(
        "protocol version {worker_version} outside allowed range [{min_required}, {max_allowed}]"
    )]
    ProtocolVersionMismatch {
        worker_version: u32,
        min_required: u32,
        max_allowed: u32,
    },
    #[error("execution scope mismatch: required {required:?}, actual {actual:?}")]
    ScopeMismatch {
        required: ExecutionScope,
        actual: ExecutionScope,
    },
    #[error("worker has zero {field}")]
    ZeroCapacity { field: String },
    #[error("invalid model identity: {0}")]
    InvalidModelIdentity(String),
    #[error("worker has no model loaded")]
    NoModelLoaded,
    #[error("model identity incompatible: {0}")]
    ModelIncompatible(#[from] CompatMismatchReason),
    #[error("insufficient usable VRAM: required {required_bytes} bytes, available {available_bytes} bytes")]
    InsufficientVram {
        required_bytes: u64,
        available_bytes: u64,
    },
    #[error("worker does not support required paged KV")]
    MissingPagedKv,
    #[error("worker does not support required prefix sharing")]
    MissingPrefixSharing,
}

/// Stateless, fail-closed capability negotiator.
pub struct CapabilityNegotiator;

impl CapabilityNegotiator {
    pub fn negotiate(
        req: &CapabilityRequirements,
        caps: &WorkerCapabilities,
    ) -> Result<NegotiationSummary, NegotiationError> {
        if req.min_protocol_version > req.max_protocol_version {
            return Err(NegotiationError::InvalidProtocolRange {
                min: req.min_protocol_version,
                max: req.max_protocol_version,
            });
        }
        if caps.protocol_version < req.min_protocol_version
            || caps.protocol_version > req.max_protocol_version
        {
            return Err(NegotiationError::ProtocolVersionMismatch {
                worker_version: caps.protocol_version,
                min_required: req.min_protocol_version,
                max_allowed: req.max_protocol_version,
            });
        }
        if let Some(required_scope) = req.required_scope {
            if caps.scope != required_scope {
                return Err(NegotiationError::ScopeMismatch {
                    required: required_scope,
                    actual: caps.scope,
                });
            }
        }
        if caps.device_count == 0 {
            return Err(NegotiationError::ZeroCapacity {
                field: "device_count".to_string(),
            });
        }
        if caps.max_concurrent_requests == 0 {
            return Err(NegotiationError::ZeroCapacity {
                field: "max_concurrent_requests".to_string(),
            });
        }
        req.required_model
            .validate()
            .map_err(NegotiationError::InvalidModelIdentity)?;
        let Some(loaded_model) = caps.loaded_model.as_ref() else {
            return Err(NegotiationError::NoModelLoaded);
        };
        loaded_model
            .validate()
            .map_err(NegotiationError::InvalidModelIdentity)?;
        req.required_model.verify_compatible(loaded_model)?;
        if caps.total_usable_vram_bytes < req.min_usable_vram_bytes {
            return Err(NegotiationError::InsufficientVram {
                required_bytes: req.min_usable_vram_bytes,
                available_bytes: caps.total_usable_vram_bytes,
            });
        }
        if req.require_paged_kv && !caps.supports_paged_kv {
            return Err(NegotiationError::MissingPagedKv);
        }
        if req.require_prefix_sharing && !caps.supports_prefix_sharing {
            return Err(NegotiationError::MissingPrefixSharing);
        }
        Ok(NegotiationSummary {
            worker_id: caps.worker_id.clone(),
            agreed_protocol_version: caps.protocol_version,
            scope: caps.scope,
            device_count: caps.device_count,
            usable_vram_bytes: caps.total_usable_vram_bytes,
            max_concurrent_requests: caps.max_concurrent_requests,
            supports_paged_kv: caps.supports_paged_kv,
            supports_prefix_sharing: caps.supports_prefix_sharing,
            transport_rtt_us: caps.transport_rtt_us,
        })
    }
}
