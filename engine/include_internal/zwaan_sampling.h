#pragma once
// Zwaan Native Sampling & Per-Sequence Stop State (Z1.0 / Z1.1).
//
// Thin C++ RAII adapter over the canonical Rust implementation in
// `zwaan-engine-core` (linked statically into `libzwaan_native_core`).
// - Portable, reproducible per-request PCG32 PRNG (bit-exact across compilers/OSes).
// - Strict parameter range validation + safe NaN / +/-Inf logit handling.
// - Deterministic tie-breaking (lowest token ID wins equal logits, incl. -0.0/+0.0).
// - Streaming-safe UTF-8 + stop-token / stop-sequence state per sequence.

#include "zwaan_internal_sampling_abi.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

class Pcg32Rng {
public:
    explicit Pcg32Rng(uint64_t seed_val = 42u, uint64_t stream_seq = 1u) {
        seed(seed_val, stream_seq);
    }

    void seed(uint64_t seed_val, uint64_t stream_seq = 1u);
    uint32_t next_u32();
    // Uniform value in [0.0, 1.0) with 32 bits of precision.
    double next_f01();

    uint64_t state() const { return state_; }
    uint64_t inc() const { return inc_; }
    void set_raw_state(uint64_t s, uint64_t i) { state_ = s; inc_ = i; }

private:
    uint64_t state_ = 0;
    uint64_t inc_   = 0;
};

struct SamplingConfig {
    float    temperature       = 0.0f;  // 0.0f => deterministic greedy
    int32_t  top_k             = 40;    // <= 0 => disabled; 1 => greedy
    float    top_p             = 0.95f; // (0.0f, 1.0f], 1.0f => disabled
    float    min_p             = 0.0f;  // [0.0f, 1.0f], 0.0f => disabled
    float    repeat_penalty    = 1.0f;  // > 0.0f, 1.0f => disabled
    float    frequency_penalty = 0.0f;  // finite, 0.0f => disabled
    float    presence_penalty  = 0.0f;  // finite, 0.0f => disabled
    int32_t  repeat_last_n     = 64;    // < 0 => all recent tokens; 0 => disabled
    uint32_t seed              = 42u;

    bool validate(std::string * err_out = nullptr) const;
    bool has_penalties() const;
    bool is_greedy() const;
};

struct SamplerCandidate {
    int32_t id    = 0;
    float   logit = 0.0f;
};

// Move-only RAII per-sequence mutable sampling state (RNG + stop rules + Rust scratch/filter handles).
class SequenceSamplerState {
public:
    SequenceSamplerState() = default;
    ~SequenceSamplerState();

    SequenceSamplerState(const SequenceSamplerState &) = delete;
    SequenceSamplerState & operator=(const SequenceSamplerState &) = delete;
    SequenceSamplerState(SequenceSamplerState && other) noexcept;
    SequenceSamplerState & operator=(SequenceSamplerState && other) noexcept;

    void reset(uint32_t seed, uint64_t stream_seq = 1u);
    void set_explicit_seed(uint32_t seed, uint64_t stream_seq = 1u);
    void ensure_seeded(uint32_t seed, uint64_t stream_seq = 1u);

    Pcg32Rng & rng() { return rng_; }
    const Pcg32Rng & rng() const { return rng_; }

    void set_stop_tokens(std::vector<int32_t> tokens);
    void set_stop_sequences(std::vector<std::string> sequences);
    const std::vector<int32_t> & stop_tokens() const { return stop_tokens_; }
    const std::vector<std::string> & stop_sequences() const { return stop_sequences_; }

    bool is_stop_token(int32_t token) const;
    bool stopped_by_sequence() const { return stopped_by_seq_; }
    const std::string & matched_stop_sequence() const { return matched_stop_seq_; }

    // Incremental UTF-8 + stop-sequence filter delegated to Rust `zwaan-engine-core`.
    std::string push_bytes(const char * data, size_t len);
    std::string finish_stream();
    void clear_stream_state();

    zwaan_sampler_scratch_t * native_scratch();
    std::vector<SamplerCandidate> & scratch() { return scratch_; }

private:
    void ensure_filter();
    void sync_matched_stop();

    bool                          seeded_         = false;
    bool                          explicit_seed_  = false;
    uint32_t                      last_seed_      = 0;
    Pcg32Rng                      rng_;
    std::vector<int32_t>          stop_tokens_;
    std::vector<std::string>      stop_sequences_;
    zwaan_stream_filter_t *       filter_handle_  = nullptr;
    zwaan_sampler_scratch_t *     scratch_handle_ = nullptr;
    bool                          stopped_by_seq_ = false;
    std::string                   matched_stop_seq_;
    std::vector<SamplerCandidate> scratch_;
};

// Preferred overload reusing the canonical Rust `zwaan_sampler_scratch_t`.
bool sample_logits(
    const float *             logits,
    int32_t                   n_vocab,
    const SamplingConfig &    cfg,
    const int32_t *           recent_tokens,
    size_t                    n_recent_tokens,
    Pcg32Rng &                rng,
    zwaan_sampler_scratch_t * scratch,
    int32_t &                 out_token,
    std::string &             err_out);

// Compatibility overload (delegates to the Rust implementation with one-shot scratch).
bool sample_logits(
    const float *                   logits,
    int32_t                         n_vocab,
    const SamplingConfig &          cfg,
    const int32_t *                 recent_tokens,
    size_t                          n_recent_tokens,
    Pcg32Rng &                      rng,
    std::vector<SamplerCandidate> & scratch,
    int32_t &                       out_token,
    std::string &                   err_out);

} // namespace zwaan::native
