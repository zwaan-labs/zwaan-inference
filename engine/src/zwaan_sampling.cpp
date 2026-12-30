// Thin C++ RAII adapter delegating PCG32 sampling & streaming UTF-8 stop-sequence
// filtering to canonical Rust implementations in `zwaan-engine-core` (R2c).

#include "zwaan_sampling.h"

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace zwaan::native {

static_assert(std::is_standard_layout_v<SamplingConfig>);
static_assert(sizeof(SamplingConfig) == sizeof(zwaan_sampling_config_c_t),
              "SamplingConfig size must match zwaan_sampling_config_c_t");
static_assert(offsetof(SamplingConfig, temperature) == offsetof(zwaan_sampling_config_c_t, temperature));
static_assert(offsetof(SamplingConfig, top_k) == offsetof(zwaan_sampling_config_c_t, top_k));
static_assert(offsetof(SamplingConfig, top_p) == offsetof(zwaan_sampling_config_c_t, top_p));
static_assert(offsetof(SamplingConfig, min_p) == offsetof(zwaan_sampling_config_c_t, min_p));
static_assert(offsetof(SamplingConfig, repeat_penalty) == offsetof(zwaan_sampling_config_c_t, repeat_penalty));
static_assert(offsetof(SamplingConfig, frequency_penalty) == offsetof(zwaan_sampling_config_c_t, frequency_penalty));
static_assert(offsetof(SamplingConfig, presence_penalty) == offsetof(zwaan_sampling_config_c_t, presence_penalty));
static_assert(offsetof(SamplingConfig, repeat_last_n) == offsetof(zwaan_sampling_config_c_t, repeat_last_n));
static_assert(offsetof(SamplingConfig, seed) == offsetof(zwaan_sampling_config_c_t, seed));

namespace {

inline const zwaan_sampling_config_c_t * as_c_cfg(const SamplingConfig & cfg) {
    return reinterpret_cast<const zwaan_sampling_config_c_t *>(&cfg);
}

zwaan_stream_filter_t * create_native_filter(const std::vector<std::string> & stops) {
    std::vector<const char *> ptrs;
    std::vector<size_t> lens;
    ptrs.reserve(stops.size());
    lens.reserve(stops.size());
    for (const auto & s : stops) {
        if (!s.empty()) {
            ptrs.push_back(s.data());
            lens.push_back(s.size());
        }
    }
    return zwaan_internal_stream_filter_create(
        ptrs.empty() ? nullptr : ptrs.data(),
        lens.empty() ? nullptr : lens.data(),
        ptrs.size());
}

} // namespace

void Pcg32Rng::seed(uint64_t seed_val, uint64_t stream_seq) {
    zwaan_internal_pcg32_seed(&state_, &inc_, seed_val, stream_seq);
}

uint32_t Pcg32Rng::next_u32() {
    return zwaan_internal_pcg32_next_u32(&state_, &inc_);
}

double Pcg32Rng::next_f01() {
    return static_cast<double>(next_u32()) * (1.0 / 4294967296.0);
}

bool SamplingConfig::validate(std::string * err_out) const {
    char err_buf[256] = {};
    const int32_t rc = zwaan_internal_sampling_validate(as_c_cfg(*this), err_buf, sizeof(err_buf));
    if (rc == 0) {
        return true;
    }
    if (err_out) {
        *err_out = (err_buf[0] != '\0') ? err_buf : "invalid sampling config";
    }
    return false;
}

bool SamplingConfig::has_penalties() const {
    return (repeat_last_n != 0) &&
           (repeat_penalty != 1.0f || frequency_penalty != 0.0f || presence_penalty != 0.0f);
}

bool SamplingConfig::is_greedy() const {
    return (temperature <= 0.0f) || (top_k == 1);
}

SequenceSamplerState::~SequenceSamplerState() {
    zwaan_internal_stream_filter_destroy(filter_handle_);
    zwaan_internal_sampler_scratch_destroy(scratch_handle_);
}

SequenceSamplerState::SequenceSamplerState(SequenceSamplerState && other) noexcept
    : seeded_(other.seeded_),
      explicit_seed_(other.explicit_seed_),
      last_seed_(other.last_seed_),
      rng_(other.rng_),
      stop_tokens_(std::move(other.stop_tokens_)),
      stop_sequences_(std::move(other.stop_sequences_)),
      filter_handle_(std::exchange(other.filter_handle_, nullptr)),
      scratch_handle_(std::exchange(other.scratch_handle_, nullptr)),
      stopped_by_seq_(other.stopped_by_seq_),
      matched_stop_seq_(std::move(other.matched_stop_seq_)),
      scratch_(std::move(other.scratch_)) {}

SequenceSamplerState & SequenceSamplerState::operator=(SequenceSamplerState && other) noexcept {
    if (this != &other) {
        zwaan_internal_stream_filter_destroy(filter_handle_);
        zwaan_internal_sampler_scratch_destroy(scratch_handle_);
        seeded_           = other.seeded_;
        explicit_seed_    = other.explicit_seed_;
        last_seed_        = other.last_seed_;
        rng_              = other.rng_;
        stop_tokens_      = std::move(other.stop_tokens_);
        stop_sequences_   = std::move(other.stop_sequences_);
        filter_handle_    = std::exchange(other.filter_handle_, nullptr);
        scratch_handle_   = std::exchange(other.scratch_handle_, nullptr);
        stopped_by_seq_   = other.stopped_by_seq_;
        matched_stop_seq_ = std::move(other.matched_stop_seq_);
        scratch_          = std::move(other.scratch_);
    }
    return *this;
}

void SequenceSamplerState::reset(uint32_t seed, uint64_t stream_seq) {
    rng_.seed(seed, stream_seq);
    last_seed_     = seed;
    seeded_        = true;
    explicit_seed_ = false;
    clear_stream_state();
}

void SequenceSamplerState::set_explicit_seed(uint32_t seed, uint64_t stream_seq) {
    rng_.seed(seed, stream_seq);
    last_seed_     = seed;
    seeded_        = true;
    explicit_seed_ = true;
}

void SequenceSamplerState::ensure_seeded(uint32_t seed, uint64_t stream_seq) {
    if (!seeded_) {
        rng_.seed(seed, stream_seq);
        last_seed_     = seed;
        seeded_        = true;
        explicit_seed_ = false;
        return;
    }
    if (explicit_seed_ && seed == 0u) {
        return;
    }
    if (last_seed_ != seed) {
        rng_.seed(seed, stream_seq);
        last_seed_     = seed;
        seeded_        = true;
        explicit_seed_ = false;
    }
}

void SequenceSamplerState::set_stop_tokens(std::vector<int32_t> tokens) {
    stop_tokens_ = std::move(tokens);
}

void SequenceSamplerState::set_stop_sequences(std::vector<std::string> sequences) {
    stop_sequences_.clear();
    for (auto & s : sequences) {
        if (!s.empty()) {
            stop_sequences_.push_back(std::move(s));
        }
    }
    zwaan_internal_stream_filter_destroy(filter_handle_);
    filter_handle_ = create_native_filter(stop_sequences_);
    stopped_by_seq_ = false;
    matched_stop_seq_.clear();
}

bool SequenceSamplerState::is_stop_token(int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) != stop_tokens_.end();
}

void SequenceSamplerState::ensure_filter() {
    if (!filter_handle_) {
        filter_handle_ = create_native_filter(stop_sequences_);
    }
}

void SequenceSamplerState::sync_matched_stop() {
    if (!stopped_by_seq_ || !filter_handle_) {
        return;
    }
    const uint8_t * ptr = nullptr;
    size_t len = 0;
    if (zwaan_internal_stream_filter_matched_stop(filter_handle_, &ptr, &len) != 0 && ptr && len > 0) {
        matched_stop_seq_.assign(reinterpret_cast<const char *>(ptr), len);
    }
}

void SequenceSamplerState::clear_stream_state() {
    if (filter_handle_) {
        zwaan_internal_stream_filter_reset(filter_handle_);
    }
    stopped_by_seq_ = false;
    matched_stop_seq_.clear();
}

std::string SequenceSamplerState::push_bytes(const char * data, size_t len) {
    if (stopped_by_seq_ || !data || len == 0) {
        return {};
    }
    ensure_filter();
    if (!filter_handle_) {
        return {};
    }
    const uint8_t * out_ptr = nullptr;
    size_t out_len = 0;
    uint8_t stopped = 0;
    const int32_t rc = zwaan_internal_stream_filter_push(
        filter_handle_,
        reinterpret_cast<const uint8_t *>(data),
        len,
        &out_ptr,
        &out_len,
        &stopped);
    if (rc != 0) {
        return {};
    }
    if (stopped != 0) {
        stopped_by_seq_ = true;
        sync_matched_stop();
    }
    if (!out_ptr || out_len == 0) {
        return {};
    }
    return std::string(reinterpret_cast<const char *>(out_ptr), out_len);
}

std::string SequenceSamplerState::finish_stream() {
    if (stopped_by_seq_) {
        if (filter_handle_) {
            zwaan_internal_stream_filter_reset(filter_handle_);
        }
        return {};
    }
    if (!filter_handle_) {
        return {};
    }
    const uint8_t * out_ptr = nullptr;
    size_t out_len = 0;
    uint8_t stopped = 0;
    const int32_t rc = zwaan_internal_stream_filter_finish(
        filter_handle_, &out_ptr, &out_len, &stopped);
    if (rc != 0) {
        return {};
    }
    if (stopped != 0) {
        stopped_by_seq_ = true;
        sync_matched_stop();
    }
    if (!out_ptr || out_len == 0) {
        return {};
    }
    return std::string(reinterpret_cast<const char *>(out_ptr), out_len);
}

zwaan_sampler_scratch_t * SequenceSamplerState::native_scratch() {
    if (!scratch_handle_) {
        scratch_handle_ = zwaan_internal_sampler_scratch_create();
    }
    return scratch_handle_;
}

bool sample_logits(
        const float *             logits,
        int32_t                   n_vocab,
        const SamplingConfig &    cfg,
        const int32_t *           recent_tokens,
        size_t                    n_recent_tokens,
        Pcg32Rng &                rng,
        zwaan_sampler_scratch_t * scratch,
        int32_t &                 out_token,
        std::string &             err_out) {
    if (!logits || n_vocab <= 0) {
        err_out = "logits pointer null or n_vocab <= 0";
        return false;
    }
    uint64_t st  = rng.state();
    uint64_t inc = rng.inc();
    char err_buf[256] = {};
    const int32_t rc = zwaan_internal_sample_logits(
        logits,
        static_cast<size_t>(n_vocab),
        as_c_cfg(cfg),
        recent_tokens,
        n_recent_tokens,
        &st,
        &inc,
        scratch,
        &out_token,
        err_buf,
        sizeof(err_buf));
    if (rc != 0) {
        err_out = (err_buf[0] != '\0') ? err_buf : "sample_logits failed";
        return false;
    }
    rng.set_raw_state(st, inc);
    return true;
}

bool sample_logits(
        const float *                   logits,
        int32_t                         n_vocab,
        const SamplingConfig &          cfg,
        const int32_t *                 recent_tokens,
        size_t                          n_recent_tokens,
        Pcg32Rng &                      rng,
        std::vector<SamplerCandidate> & /*scratch*/,
        int32_t &                       out_token,
        std::string &                   err_out) {
    return sample_logits(
        logits, n_vocab, cfg, recent_tokens, n_recent_tokens, rng,
        static_cast<zwaan_sampler_scratch_t *>(nullptr), out_token, err_out);
}

} // namespace zwaan::native
