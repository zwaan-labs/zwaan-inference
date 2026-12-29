#pragma once
// Zwaan Saved-State Compatibility Contract (Z4.1 — integrates Benny Labs HF topic 194039 #15/#17).
//
// Zero llama.cpp dependencies.
// Separates:
//   1. Logical & numerical execution compatibility (invalidates saved KV/recurrent state on mismatch).
//   2. Lossless physical relocation (checksum-verified byte-copy GPU<->Host preserves validity).
//
// Never uses batch shape alone as proof of compatibility.

#include "ggml.h"

#include <cstdint>
#include <string>

namespace zwaan::native {

enum class AttentionImplKind : uint8_t {
    Unknown    = 0,
    FlashAttn  = 1,
    Standard   = 2,
};

enum class AccumPrecision : uint8_t {
    Unknown = 0,
    F16     = 1,
    F32     = 2,
};

enum class RecurrentStateKind : uint8_t {
    None      = 0,
    SsmMamba  = 1,
    DeltaNet  = 2,
    Rwkv6     = 3,
    Rwkv7     = 4,
    ShortConv = 5,
    Other     = 6,
};

// Explicit effective attention execution semantics.
// Changes to kernel implementation, version, accumulation precision, or numerical settings
// invalidate saved states unless explicitly cleared by a separate verified policy.
struct AttentionExecSemantics {
    AttentionImplKind impl            = AttentionImplKind::Unknown;
    std::string       backend_name;       // e.g. "cpu", "cuda"
    std::string       device_arch;        // e.g. "sm_86", "sm_75", "x86_64"
    std::string       kernel_version;     // e.g. "ggml-1579b02"
    AccumPrecision    effective_accum = AccumPrecision::Unknown;
    bool              flash_attn_on   = false;
    bool              kv_rotation_on  = false;
    bool              swa_enabled     = false;
    bool              qsa_enabled     = false;
    std::string       numerical_flags;    // canonical sorted key=val string for extra knobs

    bool operator==(const AttentionExecSemantics & o) const {
        return impl == o.impl &&
               backend_name == o.backend_name &&
               device_arch == o.device_arch &&
               kernel_version == o.kernel_version &&
               effective_accum == o.effective_accum &&
               flash_attn_on == o.flash_attn_on &&
               kv_rotation_on == o.kv_rotation_on &&
               swa_enabled == o.swa_enabled &&
               qsa_enabled == o.qsa_enabled &&
               numerical_flags == o.numerical_flags;
    }
    bool operator!=(const AttentionExecSemantics & o) const { return !(*this == o); }
};

// Explicit O(1) recurrent + convolutional (+ optional PLE dilated conv / HC / QSA) state schema.
struct RecurrentStateSchema {
    RecurrentStateKind kind               = RecurrentStateKind::None;
    uint32_t           state_layout_ver   = 1;
    ggml_type          state_dtype        = GGML_TYPE_F32;
    uint32_t           recurrent_layers   = 0;
    uint64_t           conv_kernel        = 0;
    uint64_t           state_size         = 0;
    uint64_t           inner_size         = 0;
    uint64_t           group_count        = 0;
    uint64_t           time_step_rank     = 0;
    uint64_t           wkv_head_size      = 0;
    uint64_t           shortconv_l_cache  = 0;
    uint32_t           ple_layers         = 0;
    uint64_t           ple_conv_kernel    = 0;
    uint64_t           ple_ngram_size     = 0;
    uint64_t           hc_count           = 0;
    uint64_t           qsa_kpool          = 0;
    uint64_t           qsa_top_k          = 0;
    uint64_t           conv_bytes_seq     = 0;
    uint64_t           ssm_bytes_seq      = 0;
    uint64_t           ple_hist_bytes_seq = 0;
    uint64_t           state_bytes_seq    = 0;
    uint64_t           layer_map_digest   = 0; // FNV-1a of per-layer recurrent/PLE/KV ownership map

    bool active() const { return kind != RecurrentStateKind::None && recurrent_layers > 0; }

    bool operator==(const RecurrentStateSchema & o) const {
        return kind == o.kind &&
               state_layout_ver == o.state_layout_ver &&
               state_dtype == o.state_dtype &&
               recurrent_layers == o.recurrent_layers &&
               conv_kernel == o.conv_kernel &&
               state_size == o.state_size &&
               inner_size == o.inner_size &&
               group_count == o.group_count &&
               time_step_rank == o.time_step_rank &&
               wkv_head_size == o.wkv_head_size &&
               shortconv_l_cache == o.shortconv_l_cache &&
               ple_layers == o.ple_layers &&
               ple_conv_kernel == o.ple_conv_kernel &&
               ple_ngram_size == o.ple_ngram_size &&
               hc_count == o.hc_count &&
               qsa_kpool == o.qsa_kpool &&
               qsa_top_k == o.qsa_top_k &&
               conv_bytes_seq == o.conv_bytes_seq &&
               ssm_bytes_seq == o.ssm_bytes_seq &&
               ple_hist_bytes_seq == o.ple_hist_bytes_seq &&
               state_bytes_seq == o.state_bytes_seq &&
               layer_map_digest == o.layer_map_digest;
    }
    bool operator!=(const RecurrentStateSchema & o) const { return !(*this == o); }
};

struct StateCompatDescriptor {
    std::string            isolation_domain;
    std::string            model_sha256; // verified full-content SHA-256 ONLY (empty when unverified)
    std::string            model_sampled_fingerprint;
    bool                   model_identity_verified = true;
    std::string            tokenizer_sha256;
    std::string            model_revision;
    std::string            arch_name;
    std::string            arch_kind;
    std::string            rope_config;
    std::string            adapter_id;
    ggml_type              kv_type_k          = GGML_TYPE_F16;
    ggml_type              kv_type_v          = GGML_TYPE_F16;
    uint32_t               kv_block_size      = 0;
    uint32_t               kv_layout_ver      = 1;
    bool                   has_hetero_kv      = false;
    bool                   has_latent_kv      = false;
    uint32_t               n_attn_layers      = 0;
    uint32_t               n_shared_kv_layers = 0;
    uint32_t               n_latent_layers    = 0;
    uint64_t               kv_layout_digest   = 0;
    uint64_t               kv_geometry_digest = 0;
    AttentionExecSemantics attn_semantics;
    RecurrentStateSchema   recurrent_schema;
};

enum class StateTransitionKind : uint8_t {
    ReuseInPlace         = 0,
    LosslessPhysicalMove = 1, // e.g. checksum-verified GPU<->Host byte copy
    ByteChangingMove     = 2, // e.g. precision, layout, or quantization conversion
};

enum class StateCompatVerdict : uint8_t {
    Compatible           = 0,
    IncompatibleIdentity = 1,
    IncompatibleKvFormat = 2,
    IncompatibleAttention = 3,
    IncompatibleRecurrent = 4,
    IncompatibleByteChange = 5,
    UnverifiedPhysicalMove = 6,
};

struct StateCompatResult {
    StateCompatVerdict verdict = StateCompatVerdict::Compatible;
    std::string        reason;

    bool compatible() const { return verdict == StateCompatVerdict::Compatible; }
    explicit operator bool() const { return compatible(); }
};

inline StateCompatResult evaluate_state_compatibility(
        const StateCompatDescriptor & saved,
        const StateCompatDescriptor & current,
        StateTransitionKind           transition,
        bool                          physical_move_checksum_verified = false,
        bool                          allow_unverified_same_seq_live = false) {
    if (transition == StateTransitionKind::ByteChangingMove) {
        return {StateCompatVerdict::IncompatibleByteChange,
                "byte-changing transition (precision/layout/quantization) invalidates saved state"};
    }
    if (transition == StateTransitionKind::LosslessPhysicalMove && !physical_move_checksum_verified) {
        return {StateCompatVerdict::UnverifiedPhysicalMove,
                "lossless physical migration requires verified checksum integrity"};
    }
    const bool id_verified_ok =
        (saved.model_identity_verified && current.model_identity_verified) ||
        (allow_unverified_same_seq_live &&
         !saved.model_identity_verified && !current.model_identity_verified);
    if (saved.isolation_domain != current.isolation_domain ||
        !id_verified_ok ||
        saved.model_sha256 != current.model_sha256 ||
        saved.model_sampled_fingerprint != current.model_sampled_fingerprint ||
        saved.tokenizer_sha256 != current.tokenizer_sha256 ||
        saved.model_revision != current.model_revision ||
        saved.arch_name != current.arch_name ||
        saved.arch_kind != current.arch_kind ||
        saved.rope_config != current.rope_config ||
        saved.adapter_id != current.adapter_id) {
        return {StateCompatVerdict::IncompatibleIdentity,
                "model, architecture, RoPE, isolation domain, or adapter identity mismatch"};
    }
    if (saved.kv_type_k != current.kv_type_k ||
        saved.kv_type_v != current.kv_type_v ||
        saved.kv_block_size != current.kv_block_size ||
        saved.kv_layout_ver != current.kv_layout_ver ||
        saved.has_hetero_kv != current.has_hetero_kv ||
        saved.has_latent_kv != current.has_latent_kv ||
        saved.n_attn_layers != current.n_attn_layers ||
        saved.n_shared_kv_layers != current.n_shared_kv_layers ||
        saved.n_latent_layers != current.n_latent_layers ||
        saved.kv_layout_digest != current.kv_layout_digest ||
        saved.kv_geometry_digest != current.kv_geometry_digest) {
        return {StateCompatVerdict::IncompatibleKvFormat,
                "KV precision, block size, heterogeneity, or physical layout mismatch"};
    }
    if (saved.attn_semantics != current.attn_semantics) {
        return {StateCompatVerdict::IncompatibleAttention,
                "effective attention implementation, kernel version, accumulation precision, or numerical settings mismatch"};
    }
    if (saved.recurrent_schema != current.recurrent_schema) {
        return {StateCompatVerdict::IncompatibleRecurrent,
                "recurrent/convolutional state schema mismatch"};
    }
    return {StateCompatVerdict::Compatible, {}};
}

} // namespace zwaan::native
