#pragma once
// Zwaan Native GGUF Loader & Tensor Registry (G2.1 / G2.2).
//
// Zero llama.cpp dependencies (builds and runs without libllama).
// Public data structures expose only Zwaan-owned types — no llama_* or ggml_* types leak
// across this header boundary. Reuses libggml-base's GGUF reader internally with bounded
// pre-flight DoS guards, full layout/alignment validation, multi-shard consistency checks,
// and deterministic RAII lazy mmap lifecycle.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native {

enum class LoaderErrorCode : int32_t {
    Ok = 0,
    IoError,
    TruncatedFile,
    InvalidMagicOrVersion,
    HeaderLimitExceeded,
    InvalidMetadata,
    InvalidAlignment,
    InvalidDimensions,
    UnsupportedQuantization,
    InvalidTensorOffset,
    IntegerOverflow,
    DuplicateTensor,
    OutOfBoundsLayout,
    MissingShard,
    InconsistentShardMetadata,
    MappingFailed,
};

struct LoaderError {
    LoaderErrorCode code = LoaderErrorCode::Ok;
    std::string     message;

    bool ok() const { return code == LoaderErrorCode::Ok; }
    explicit operator bool() const { return ok(); }
};

struct LoaderOptions {
    bool     map_tensors       = true;              // true = lazy mmap shards; false = metadata + tensor registry only
    bool     advise_random     = false;             // optional MADV_RANDOM on mapped shard ranges
    uint64_t max_kv_entries    = 1'000'000ULL;      // DoS cap on GGUF n_kv
    uint64_t max_tensors       = 1'000'000ULL;      // DoS cap on GGUF n_tensors
    uint64_t max_header_bytes  = 256ULL << 20;      // 256 MiB cap on header+KV+tensor-info bytes read per shard
    uint32_t max_alignment     = 1u << 20;          // 1 MiB max power-of-2 alignment
    uint32_t max_shards        = 64u;               // max split GGUF shards
};

// Backend-independent tensor quantization & element descriptor.
struct QuantInfo {
    int32_t     type_id    = -1; // numeric GGUF/GGML dtype enum value
    std::string type_name;       // e.g. "f32", "f16", "q4_0", "q4_K", "q8_0"
    int64_t     block_size = 0;  // elements per quantization block (1 for dense floats/ints)
    size_t      type_size  = 0;  // bytes per quantization block
    bool        quantized  = false;
};

struct TensorDesc {
    std::string           name;
    uint32_t              shard_index     = 0;
    uint32_t              n_dims          = 0;
    std::array<int64_t, 4> ne             = {1, 1, 1, 1};
    QuantInfo             quant           = {};
    uint64_t              relative_offset = 0; // byte offset inside shard's tensor data section
    uint64_t              file_offset     = 0; // absolute byte offset inside shard file (data_offset + relative_offset)
    uint64_t              nbytes          = 0; // exact unpadded tensor byte size
    uint64_t              n_elements      = 0;
};

struct ShardInfo {
    std::string path;
    uint32_t    split_no       = 0;
    uint32_t    version        = 0;
    uint64_t    file_size      = 0;
    uint64_t    alignment      = 32;
    uint64_t    data_offset    = 0;
    uint64_t    tensor_count   = 0;
    uint64_t    tensor_bytes   = 0;
    uint64_t    mapped_bytes   = 0;
    bool        is_mapped      = false;
};

// Optional quantization importance-matrix provenance extracted from `quantize.imatrix.*`.
struct ImatrixMetadata {
    bool        present           = false;
    std::string file;
    std::string dataset;
    uint64_t    entries_count     = 0;
    uint64_t    chunks_count      = 0;
    bool        has_entries_count = false;
    bool        has_chunks_count  = false;
};

// Architecture-neutral model metadata extracted strictly from GGUF KV pairs.
struct ModelMetadata {
    std::string          architecture;
    std::string          general_name;
    std::string          general_type;
    std::string          chat_template;
    uint32_t             gguf_version       = 0;
    uint64_t             alignment          = 32;
    uint32_t             file_type          = 0;
    uint32_t             quant_version      = 0;
    uint32_t             split_count        = 1;
    int64_t              block_count        = 0;
    int64_t              nextn_predict_layers = 0;
    int64_t              embedding_length   = 0;
    int64_t              feed_forward_length = 0;
    int64_t              context_length     = 0;
    int64_t              vocab_size         = 0;
    int64_t              head_count         = 0;
    int64_t              head_count_kv      = 0;
    std::vector<int64_t> head_count_kv_per_layer;
    int64_t              key_length         = 0;
    int64_t              value_length       = 0;
    int64_t              key_length_swa     = 0;
    int64_t              value_length_swa   = 0;
    int64_t              sliding_window     = 0;
    std::vector<int64_t> sliding_window_pattern;
    int64_t              shared_kv_layers   = 0;
    int64_t              expert_count       = 0;
    int64_t              expert_used_count  = 0;
    int64_t              expert_ffn_length  = 0;
    int64_t              expert_shared_ffn_length = 0;
    int64_t              expert_group_count = 0;
    int64_t              expert_group_used_count = 0;
    float                expert_weights_scale = 0.0f;
    bool                 has_expert_weights_norm = false;
    bool                 expert_weights_norm = true;
    int64_t              expert_gating_func = 0;
    int64_t              leading_dense_block_count = 0;
    int64_t              kv_lora_rank       = 0;
    int64_t              q_lora_rank        = 0;
    int64_t              bos_token_id       = -1;
    int64_t              eos_token_id       = -1;
    float                rms_norm_eps       = 0.0f;
    float                layer_norm_eps     = 0.0f;
    float                rope_freq_base     = 0.0f;
    float                rope_freq_base_swa = 0.0f;
    int64_t              rope_dim_count     = 0;
    int64_t              rope_dim_count_swa = 0;
    float                attn_logit_softcap = 0.0f;
    float                final_logit_softcap = 0.0f;
    int64_t              embd_length_per_layer = 0;
    bool                 has_recurrent      = false;
    bool                 has_sparse_indexer = false;
    bool                 has_per_layer_embd = false;
    // Hybrid / SSM / DeltaNet / Conv / HyperConn / SparseIdx / PLE metadata (Z4.2)
    int64_t              ssm_conv_kernel    = 0;
    int64_t              ssm_inner_size     = 0;
    int64_t              ssm_state_size     = 0;
    int64_t              ssm_time_step_rank = 0;
    int64_t              ssm_group_count    = 0;
    int64_t              full_attention_interval = 0;
    std::vector<int64_t> recurrent_layers;
    std::vector<int64_t> rope_dimension_sections;
    int64_t              hc_count           = 0;
    int64_t              hc_low_rank        = 0;
    int64_t              indexer_head_count = 0;
    int64_t              indexer_key_length = 0;
    int64_t              indexer_top_k      = 0;
    std::vector<int64_t> compress_ratios;
    std::vector<int64_t> ple_layers;
    int64_t              ple_ngram_size     = 0;
    int64_t              ple_heads_per_ngram = 0;
    int64_t              ple_conv_kernel    = 0;
    int64_t              ple_eos_token_id   = 0;
    int64_t              ple_image_token_id = 0;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;
    int64_t              shortconv_l_cache  = 0;
    int64_t              wkv_head_size      = 0;
    int64_t              pad_token_id       = -1;
    uint64_t             total_kv_pairs     = 0;
    bool                 has_file_type      = false;
    bool                 has_quant_version  = false;
    ImatrixMetadata      imatrix;
};

struct MappedShard;

// Owns parsed metadata, tensor registry, and (optionally) RAII lazy mmap handles across all shards.
class NativeGgufModel {
public:
    NativeGgufModel();
    ~NativeGgufModel();

    NativeGgufModel(NativeGgufModel && other) noexcept;
    NativeGgufModel & operator=(NativeGgufModel && other) noexcept;
    NativeGgufModel(const NativeGgufModel &) = delete;
    NativeGgufModel & operator=(const NativeGgufModel &) = delete;

    // Load a single-file or multi-shard GGUF model (or inspect metadata/tensors only when map_tensors=false).
    // On any failure, all partially mapped shards and file descriptors are deterministically released.
    static LoaderError open(
        const std::string &                  path,
        const LoaderOptions &                options,
        std::unique_ptr<NativeGgufModel> &   out_model);

    const ModelMetadata &              metadata() const { return meta_; }
    const std::vector<ShardInfo> &     shards() const { return shards_; }
    const std::vector<TensorDesc> &    tensors() const { return tensors_; }
    size_t                             tensor_count() const { return tensors_.size(); }
    uint64_t                           total_tensor_bytes() const { return total_tensor_bytes_; }
    uint64_t                           total_mapped_bytes() const { return total_mapped_bytes_; }
    bool                               is_mapped() const { return mapped_; }

    const TensorDesc * find_tensor(const std::string & name) const;

    // Zero-copy pointer into the lazily mmap'd shard (or transcoded RAM buffer) for `desc`.
    const uint8_t * tensor_data(const TensorDesc & desc) const;
    bool            is_tensor_transcoded(const TensorDesc & desc) const;
    const uint8_t * shard_base(uint32_t shard_index) const;
    int             shard_fd(uint32_t shard_index) const;

    // Read full tensor bytes or a sub-range even when opened with map_tensors=false
    // (uses cross-platform FileMapping::pread_exact) or from mmap when mapped.
    LoaderError read_tensor_bytes(const TensorDesc & desc, void * dst, size_t max_bytes) const;
    LoaderError read_tensor_slice(const TensorDesc & desc, uint64_t offset, uint64_t nbytes, void * dst) const;
    LoaderError read_shard_slice(uint32_t shard_index, uint64_t offset, uint64_t nbytes, void * dst) const;

    // Positional reads that bypass mmap (`pread_exact`) whenever the shard handle is open,
    // preventing cold hashing/inspection from faulting file-backed pages into process RssFile.
    // Falls back to mmap memcpy only if the OS file handle is closed.
    LoaderError read_tensor_slice_no_rss(const TensorDesc & desc, uint64_t offset, uint64_t nbytes, void * dst) const;
    LoaderError read_shard_slice_no_rss(uint32_t shard_index, uint64_t offset, uint64_t nbytes, void * dst) const;

    // Live OS metadata for validating cached GGUF digests across mutations/atomic replacements.
    struct ShardFileStat {
        std::string path;
        uint64_t    file_size  = 0;
        int64_t     mtime_sec  = 0;
        int64_t     mtime_nsec = 0;
        uint64_t    dev        = 0;
        uint64_t    ino        = 0;
        bool operator==(const ShardFileStat & o) const {
            return path == o.path && file_size == o.file_size &&
                   mtime_sec == o.mtime_sec && mtime_nsec == o.mtime_nsec &&
                   dev == o.dev && ino == o.ino;
        }
        bool operator!=(const ShardFileStat & o) const { return !(*this == o); }
    };
    struct CachedGgufDigests {
        bool        is_full_sha256         = false;
        std::string verified_model_sha256;
        std::string sampled_fingerprint;
        std::string tokenizer_sha256;
        std::string instance_scoped_id;
        bool        shard_replaced_on_disk = false;
    };
    struct DigestCacheState {
        mutable std::mutex         mu;
        bool                       valid                  = false;
        bool                       shard_replaced_on_disk = false;
        uint64_t                   instance_id            = 0;
        uint64_t                   instance_gen           = 1;
        CachedGgufDigests          digests;
        std::vector<ShardFileStat> shard_stats;
    };
    bool query_shard_file_stat(
        uint32_t        shard_index,
        bool &          out_is_open,
        ShardFileStat & out_fd_stat,
        bool &          out_fd_ok,
        ShardFileStat & out_path_stat,
        bool &          out_path_ok) const;
    DigestCacheState & digest_cache() const { return digest_cache_; }

    // Stream sorted "tokenizer.*" KV metadata entries (keys, types, values, arrays) into `sink`.
    void stream_tokenizer_kv(void (*sink)(void * user, const void * data, size_t len), void * user) const;

    // Compute FNV-1a 64-bit content digest of a tensor (works in both mapped and inspect-only modes).
    LoaderError tensor_content_hash64(const TensorDesc & desc, uint64_t & out_hash) const;

    // Typed KV queries over the primary (shard 0) GGUF metadata without exposing gguf_context.
    bool has_kv(const std::string & key) const;
    std::optional<std::string>          kv_string(const std::string & key) const;
    std::optional<int64_t>              kv_i64(const std::string & key) const;
    std::optional<uint64_t>             kv_u64(const std::string & key) const;
    std::optional<double>               kv_f64(const std::string & key) const;
    std::optional<bool>                      kv_bool(const std::string & key) const;
    std::optional<std::vector<int64_t>>      kv_i64_array(const std::string & key) const;
    std::optional<std::vector<float>>        kv_f32_array(const std::string & key) const;
    std::optional<std::vector<std::string>>  kv_string_array(const std::string & key) const;
    // Opaque pointer to canonical Rust `GgufKvStore` (internal use inside `libzwaan_native_core`).
    const void * kv_store_raw() const;

    // Release shard mmap regions deterministically while preserving metadata/tensor registry.
    void unmap();

private:
    struct KvStore;
    struct TranscodedStore;
    ModelMetadata                          meta_;
    std::vector<ShardInfo>                 shards_;
    std::vector<TensorDesc>                tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
    std::vector<std::unique_ptr<MappedShard>> mappings_;
    std::unique_ptr<KvStore>               kv_store_;
    std::unique_ptr<TranscodedStore>       transcoded_store_;
    uint64_t                               total_tensor_bytes_ = 0;
    uint64_t                               total_mapped_bytes_ = 0;
    bool                                   mapped_ = false;
    mutable DigestCacheState               digest_cache_;
};

// Discover expected shard paths for a single-file or split GGUF (`*-00001-of-0000N.gguf`).
// Sets `out_expected_count > 1` when filename indicates a multi-shard sequence.
std::vector<std::string> discover_gguf_shard_paths(
    const std::string & path,
    uint32_t            split_count_hint,
    uint32_t            max_shards,
    uint32_t &          out_expected_count,
    bool &              out_is_split_pattern);

} // namespace zwaan::native
