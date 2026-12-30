// Deterministic FIPS 180-4 SHA-256 and GGUF model/tokenizer identity digests.
// Zero external dependencies (zero libllama, zero OpenMP, zero GGML patches).

#include "zwaan_gguf_digest.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>
#if defined(_WIN32)
#  include <process.h>
#else
#  include <unistd.h>
#endif

namespace zwaan::native {

namespace {

extern "C" {
struct ZwaanEcSha256;
ZwaanEcSha256 * zwaan_ec_sha256_new();
void zwaan_ec_sha256_update(ZwaanEcSha256 * ctx, const void * data, size_t len);
void zwaan_ec_sha256_finalize_bytes(const ZwaanEcSha256 * ctx, uint8_t * out_digest);
int32_t zwaan_ec_sha256_finalize_hex(const ZwaanEcSha256 * ctx, char * out_hex, size_t cap);
void zwaan_ec_sha256_free(ZwaanEcSha256 * ctx);
}

void hash_sink(void * user, const void * data, size_t len) {
    static_cast<Sha256 *>(user)->update(data, len);
}

constexpr uint64_t kSampleWindowBytes       = 4ULL << 10;
constexpr uint64_t kSampleWindows           = 4ULL;
constexpr uint64_t kFullSampleThresholdBytes = kSampleWindowBytes * kSampleWindows; // 16 KiB
constexpr size_t   kScratchBufferBytes      = 64ULL << 10; // 64 KiB

uint64_t current_pid_u64() {
#if defined(_WIN32)
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(getpid());
#endif
}

std::string build_stat_sig_hex(const std::vector<NativeGgufModel::ShardFileStat> & stats, bool replaced) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix(replaced ? 1u : 0u);
    mix(static_cast<uint64_t>(stats.size()));
    for (const auto & st : stats) {
        mix(st.dev);
        mix(st.ino);
        mix(st.file_size);
        mix(static_cast<uint64_t>(st.mtime_sec));
        mix(static_cast<uint64_t>(st.mtime_nsec));
    }
    char buf[17]{};
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

std::string build_instance_scoped_id(
        uint64_t                                              instance_id,
        uint64_t                                              instance_gen,
        const std::vector<NativeGgufModel::ShardFileStat> &   stats,
        bool                                                  replaced,
        const std::string &                                   fp_tag) {
    return "instance-scoped:" + std::to_string(current_pid_u64()) +
           ":" + std::to_string(instance_id) + "-g" + std::to_string(instance_gen) +
           ":" + build_stat_sig_hex(stats, replaced) +
           ":" + fp_tag;
}

void inspect_live_shard_stats(
        const NativeGgufModel &                       model,
        std::vector<NativeGgufModel::ShardFileStat> & out_stats,
        bool &                                        out_all_valid,
        bool &                                        out_replaced,
        bool &                                        out_changed_vs_cached,
        const std::vector<NativeGgufModel::ShardFileStat> * cached_stats) {
    const size_t n = model.shards().size();
    out_stats.clear();
    out_stats.reserve(n);
    out_all_valid = true;
    out_replaced = false;
    out_changed_vs_cached = (cached_stats != nullptr && cached_stats->size() != n);

    for (size_t i = 0; i < n; ++i) {
        bool is_open = false, fd_ok = false, path_ok = false;
        NativeGgufModel::ShardFileStat fd_st{}, path_st{};
        model.query_shard_file_stat(static_cast<uint32_t>(i), is_open, fd_st, fd_ok, path_st, path_ok);
        const bool have_cached = (cached_stats != nullptr && i < cached_stats->size());
        if (is_open) {
            if (!fd_ok || !path_ok) {
                out_all_valid = false;
                out_replaced = true;
                out_changed_vs_cached = true;
            } else {
                if (fd_st.dev != path_st.dev || fd_st.ino != path_st.ino) {
                    out_replaced = true;
                    out_changed_vs_cached = true;
                } else if (fd_st != path_st) {
                    out_changed_vs_cached = true;
                }
                if (have_cached && fd_st != (*cached_stats)[i]) {
                    out_changed_vs_cached = true;
                    if (fd_st.dev != (*cached_stats)[i].dev || fd_st.ino != (*cached_stats)[i].ino) {
                        out_replaced = true;
                    }
                }
            }
            out_stats.push_back(fd_ok ? fd_st : path_st);
        } else {
            // Closed shard handle (e.g. after unmap()): validate cached snapshot via stat(path).
            if (!path_ok) {
                out_all_valid = false;
                out_replaced = true;
                out_changed_vs_cached = true;
            } else if (have_cached && path_st != (*cached_stats)[i]) {
                out_changed_vs_cached = true;
                out_replaced = true;
            }
            out_stats.push_back(path_st);
        }
    }
}

LoaderError compute_gguf_digests_impl(
        const NativeGgufModel & model,
        bool                    want_full,
        GgufIdentityDigests &   out_digests) {
    out_digests = GgufIdentityDigests{};
    auto & cache = model.digest_cache();

    std::vector<NativeGgufModel::ShardFileStat> pre_stats;
    bool pre_all_valid = false;
    bool pre_replaced = false;
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        bool changed = false;
        inspect_live_shard_stats(model, pre_stats, pre_all_valid, pre_replaced, changed,
                                 cache.valid ? &cache.shard_stats : nullptr);
        if (cache.valid && changed) {
            cache.valid = false;
            cache.digests = NativeGgufModel::CachedGgufDigests{};
            cache.shard_stats.clear();
            ++cache.instance_gen;
        }
        if (pre_replaced) {
            cache.shard_replaced_on_disk = true;
        }
        if (cache.valid && !cache.shard_replaced_on_disk &&
            (!want_full || cache.digests.is_full_sha256)) {
            out_digests.kind = cache.digests.is_full_sha256
                ? ModelIdentityKind::VerifiedFullSha256
                : ModelIdentityKind::SampledFingerprint;
            out_digests.verified_model_sha256  = cache.digests.verified_model_sha256;
            out_digests.sampled_fingerprint    = cache.digests.sampled_fingerprint;
            out_digests.tokenizer_sha256       = cache.digests.tokenizer_sha256;
            out_digests.instance_scoped_id     = cache.digests.instance_scoped_id;
            out_digests.shard_replaced_on_disk = false;
            return {};
        }
    }

    // 1. Canonical tokenizer metadata SHA-256 (sorted "tokenizer.*" KV entries).
    Sha256 tok_h;
    const std::string tok_domain = "zwaan-gguf-tok-v1";
    tok_h.update_str_lp(tok_domain);
    model.stream_tokenizer_kv(&hash_sink, &tok_h);
    const std::string tok_hex = tok_h.finalize_hex();

    // 2. Canonical model SHA-256 / sampled fingerprint over shard headers, descriptors & weights.
    Sha256 mod_h;
    const std::string mod_domain = "zwaan-gguf-model-v1";
    mod_h.update_str_lp(mod_domain);
    mod_h.update_str_lp(tok_hex);
    const auto & shards = model.shards();
    mod_h.update_le64(static_cast<uint64_t>(shards.size()));
    mod_h.update_le64(model.total_tensor_bytes());

    // Positional reads via pread_exact avoid faulting mmap pages into process RssFile.
    // Intentionally skips posix_fadvise(DONTNEED/RANDOM) because the fd/inode cache is shared
    // with concurrent mmap readers and subsequent weight loading, and bounded 4x4 KiB sampling
    // keeps large-model digest I/O small (< 8 MiB on typical ~500-tensor models).
    std::vector<uint8_t> scratch(kScratchBufferBytes);
    for (size_t si = 0; si < shards.size(); ++si) {
        const auto & sh = shards[si];
        mod_h.update_le32(sh.split_no);
        mod_h.update_le32(sh.version);
        mod_h.update_le64(sh.file_size);
        mod_h.update_le64(sh.alignment);
        mod_h.update_le64(sh.data_offset);
        mod_h.update_le64(sh.tensor_count);
        mod_h.update_le64(sh.tensor_bytes);

        uint64_t off = 0;
        while (off < sh.data_offset) {
            const size_t chunk = static_cast<size_t>(
                std::min<uint64_t>(sh.data_offset - off, scratch.size()));
            LoaderError err = model.read_shard_slice_no_rss(static_cast<uint32_t>(si), off, chunk, scratch.data());
            if (!err.ok()) {
                return err;
            }
            mod_h.update(scratch.data(), chunk);
            off += chunk;
        }
    }

    const auto & tensors = model.tensors();
    std::vector<size_t> order(tensors.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return tensors[a].name < tensors[b].name;
    });

    mod_h.update_le64(static_cast<uint64_t>(tensors.size()));
    for (size_t idx : order) {
        const auto & td = tensors[idx];
        mod_h.update_str_lp(td.name);
        mod_h.update_le32(td.shard_index);
        mod_h.update_le32(td.n_dims);
        for (int d = 0; d < 4; ++d) {
            mod_h.update_le64(static_cast<uint64_t>(td.ne[static_cast<size_t>(d)]));
        }
        mod_h.update_le32(static_cast<uint32_t>(td.quant.type_id));
        mod_h.update_le64(td.relative_offset);
        mod_h.update_le64(td.nbytes);

        if (td.nbytes == 0) { continue; }
        const bool hash_full = want_full || (td.nbytes <= kFullSampleThresholdBytes);
        mod_h.update_u8(hash_full ? 1u : 2u);
        if (hash_full) {
            uint64_t off = 0;
            while (off < td.nbytes) {
                const size_t chunk = static_cast<size_t>(
                    std::min<uint64_t>(td.nbytes - off, scratch.size()));
                LoaderError err = model.read_tensor_slice_no_rss(td, off, chunk, scratch.data());
                if (!err.ok()) {
                    return err;
                }
                mod_h.update(scratch.data(), chunk);
                off += chunk;
            }
        } else {
            const uint64_t max_off = td.nbytes - kSampleWindowBytes;
            for (uint64_t w = 0; w < kSampleWindows; ++w) {
                const uint64_t off = (w + 1u == kSampleWindows)
                    ? max_off
                    : (max_off / (kSampleWindows - 1u)) * w;
                LoaderError err = model.read_tensor_slice_no_rss(td, off, kSampleWindowBytes, scratch.data());
                if (!err.ok()) {
                    return err;
                }
                mod_h.update_le64(off);
                mod_h.update(scratch.data(), static_cast<size_t>(kSampleWindowBytes));
            }
        }
    }

    const std::string mod_hex = mod_h.finalize_hex();

    std::vector<NativeGgufModel::ShardFileStat> post_stats;
    bool post_all_valid = false;
    bool post_replaced = false;
    bool changed_during_read = false;
    inspect_live_shard_stats(model, post_stats, post_all_valid, post_replaced, changed_during_read,
                             pre_all_valid ? &pre_stats : nullptr);

    std::lock_guard<std::mutex> lock(cache.mu);
    if (pre_replaced || post_replaced) {
        cache.shard_replaced_on_disk = true;
    }
    if (changed_during_read) {
        ++cache.instance_gen;
    }
    const bool replaced = cache.shard_replaced_on_disk;
    const bool can_verify = want_full && !replaced && !changed_during_read && pre_all_valid && post_all_valid;

    out_digests.tokenizer_sha256       = tok_hex;
    out_digests.shard_replaced_on_disk = replaced;
    if (can_verify) {
        out_digests.kind = ModelIdentityKind::VerifiedFullSha256;
        out_digests.verified_model_sha256 = mod_hex;
        out_digests.sampled_fingerprint.clear();
    } else {
        out_digests.kind = ModelIdentityKind::SampledFingerprint;
        out_digests.verified_model_sha256.clear();
        out_digests.sampled_fingerprint = "sampled-fp-v1:" + mod_hex;
    }
    out_digests.instance_scoped_id = build_instance_scoped_id(
        cache.instance_id, cache.instance_gen, post_stats, replaced,
        can_verify ? out_digests.verified_model_sha256 : out_digests.sampled_fingerprint);

    if (!replaced && !changed_during_read && pre_all_valid && post_all_valid &&
        (!cache.valid || (!cache.digests.is_full_sha256 && can_verify))) {
        cache.digests.is_full_sha256         = can_verify;
        cache.digests.verified_model_sha256  = out_digests.verified_model_sha256;
        cache.digests.sampled_fingerprint    = out_digests.sampled_fingerprint;
        cache.digests.tokenizer_sha256       = out_digests.tokenizer_sha256;
        cache.digests.instance_scoped_id     = out_digests.instance_scoped_id;
        cache.digests.shard_replaced_on_disk = false;
        cache.shard_stats                    = std::move(post_stats);
        cache.valid                          = true;
    }
    return {};
}

} // namespace

Sha256::Sha256() : state_(zwaan_ec_sha256_new()) {}

Sha256::~Sha256() {
    if (state_) {
        zwaan_ec_sha256_free(static_cast<ZwaanEcSha256 *>(state_));
        state_ = nullptr;
    }
}

Sha256::Sha256(Sha256 && other) noexcept : state_(other.state_) {
    other.state_ = nullptr;
}

Sha256 & Sha256::operator=(Sha256 && other) noexcept {
    if (this != &other) {
        if (state_) { zwaan_ec_sha256_free(static_cast<ZwaanEcSha256 *>(state_)); }
        state_ = other.state_;
        other.state_ = nullptr;
    }
    return *this;
}

void Sha256::update(const void * data, size_t len) {
    if (state_ && data && len > 0) {
        zwaan_ec_sha256_update(static_cast<ZwaanEcSha256 *>(state_), data, len);
    }
}

void Sha256::update_le32(uint32_t v) {
    const uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    update(b, sizeof(b));
}

void Sha256::update_le64(uint64_t v) {
    const uint8_t b[8] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
        static_cast<uint8_t>((v >> 32) & 0xFFu),
        static_cast<uint8_t>((v >> 40) & 0xFFu),
        static_cast<uint8_t>((v >> 48) & 0xFFu),
        static_cast<uint8_t>((v >> 56) & 0xFFu),
    };
    update(b, sizeof(b));
}

void Sha256::update_str_lp(const std::string & s) {
    update_le64(static_cast<uint64_t>(s.size()));
    if (!s.empty()) { update(s.data(), s.size()); }
}

std::array<uint8_t, 32> Sha256::finalize() {
    std::array<uint8_t, 32> digest{};
    if (state_) {
        zwaan_ec_sha256_finalize_bytes(static_cast<const ZwaanEcSha256 *>(state_), digest.data());
    }
    return digest;
}

std::string Sha256::finalize_hex() {
    char buf[65]{};
    if (state_ && zwaan_ec_sha256_finalize_hex(
            static_cast<const ZwaanEcSha256 *>(state_), buf, sizeof(buf)) == 0) {
        return std::string(buf, 64);
    }
    return {};
}

LoaderError compute_gguf_identity_digests(
        const NativeGgufModel & model,
        GgufIdentityDigests &   out_digests,
        uint64_t                full_model_threshold_bytes) {
    const bool want_full = (model.total_tensor_bytes() <= full_model_threshold_bytes);
    return compute_gguf_digests_impl(model, want_full, out_digests);
}

LoaderError compute_gguf_full_sha256(
        const NativeGgufModel & model,
        GgufIdentityDigests &   out_digests) {
    return compute_gguf_digests_impl(model, true, out_digests);
}

} // namespace zwaan::native
