// Thin C++ OS file/mmap driver over canonical Rust `zwaan-engine-core::gguf` (R4a).
// Retains OS mmap/pread lifecycle and `zwaan_bitnet_i2s` transcoding (zero gguf.h / libllama).

#include "zwaan_gguf_internal.h"
#include "zwaan_bitnet_i2s.h"
#include "zwaan_platform.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_set>

namespace {

struct ZwaanEcGgufParseHandle;

struct ZwaanEcGgufTensorC {
    const uint8_t * name;
    size_t          name_len;
    uint32_t        n_dims;
    int64_t         ne[4];
    int32_t         type_id;
    const char *    type_name;
    int64_t         block_size;
    size_t          type_size;
    uint8_t         quantized;
    uint8_t         is_i2s;
    uint64_t        relative_offset;
    uint64_t        file_offset;
    uint64_t        nbytes;
    uint64_t        n_elements;
    uint64_t        raw_i2s_nbytes;
};

struct ZwaanEcGgufShardMetaC {
    uint32_t        version;
    uint64_t        alignment;
    uint64_t        data_offset;
    uint64_t        tensor_count;
    uint64_t        tensor_bytes;
    uint8_t         has_split_no;
    uint32_t        split_no;
    uint8_t         split_no_valid;
    uint8_t         has_split_count;
    uint32_t        split_count;
    uint8_t         split_count_valid;
    uint8_t         has_split_tensors_count;
    uint64_t        split_tensors_count;
    uint8_t         split_tensors_count_valid;
    const uint8_t * arch;
    size_t          arch_len;
};

extern "C" {
using ZwaanEcPreadFn   = int64_t (*)(void * user, uint64_t offset, uint8_t * dst, size_t len);
using ZwaanEcEmitStrFn = void (*)(void * user, const uint8_t * data, size_t len);

int32_t zwaan_ec_gguf_parse_shard(
    const uint8_t * path, size_t path_len, uint64_t file_size, uint32_t shard_index,
    uint64_t max_kv_entries, uint64_t max_tensors, uint64_t max_header_bytes,
    uint32_t max_alignment, uint8_t keep_kv, ZwaanEcPreadFn pread_cb, void * pread_user,
    ZwaanEcGgufParseHandle ** out_handle, int32_t * out_err_code, char * err_buf, size_t err_cap);
int32_t zwaan_ec_gguf_parse_meta(const ZwaanEcGgufParseHandle * h, ZwaanEcGgufShardMetaC * out_meta);
const ZwaanEcGgufTensorC * zwaan_ec_gguf_parse_tensors(const ZwaanEcGgufParseHandle * h, size_t * out_count);
ZwaanEcGgufKv * zwaan_ec_gguf_parse_take_kv(ZwaanEcGgufParseHandle * h);
void zwaan_ec_gguf_parse_free(ZwaanEcGgufParseHandle * h);
int32_t zwaan_ec_gguf_discover_shards(
    const uint8_t * path, size_t path_len, uint32_t split_count_hint, uint32_t max_shards,
    uint32_t * out_expected_count, uint8_t * out_is_split, ZwaanEcEmitStrFn emit, void * user);
}

struct ParseHandleDeleter {
    void operator()(ZwaanEcGgufParseHandle * h) const noexcept {
        if (h) { zwaan_ec_gguf_parse_free(h); }
    }
};
using UniqueParse = std::unique_ptr<ZwaanEcGgufParseHandle, ParseHandleDeleter>;

int64_t file_pread_cb(void * user, uint64_t offset, uint8_t * dst, size_t len) {
    auto * fm = static_cast<zwaan::native::platform::FileMapping *>(user);
    return fm ? fm->pread_exact(dst, len, offset) : -1;
}

void collect_str_cb(void * user, const uint8_t * data, size_t len) {
    static_cast<std::vector<std::string> *>(user)->emplace_back(
        reinterpret_cast<const char *>(data), len);
}

} // namespace

namespace zwaan::native {

struct MappedShard : platform::FileMapping {};

namespace {

LoaderError make_err(LoaderErrorCode code, std::string msg) {
    return LoaderError{code, std::move(msg)};
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

LoaderError open_and_validate_shard(
        const std::string &                                    path,
        uint32_t                                               shard_index,
        const LoaderOptions &                                  options,
        bool                                                   keep_kv,
        UniqueRustGgufKv &                                     out_kv,
        ZwaanEcGgufShardMetaC &                                out_meta,
        std::string &                                          out_arch,
        ShardInfo &                                            out_info,
        std::vector<TensorDesc> &                              out_tensors,
        std::unique_ptr<MappedShard> &                         out_mapping,
        std::unordered_map<std::string, std::vector<uint8_t>> & out_transcoded) {
    out_kv.reset();
    out_meta = {};
    out_arch.clear();
    out_tensors.clear();
    out_mapping.reset();
    out_transcoded.clear();
    out_info = ShardInfo{};
    out_info.path = path;

    auto mapping = std::make_unique<MappedShard>();
    uint64_t file_size = 0;
    bool is_regular = false;
    std::string io_err;
    if (!mapping->open_readonly(path, file_size, is_regular, io_err)) {
        return make_err(LoaderErrorCode::IoError, std::move(io_err));
    }
    if (!is_regular) {
        return make_err(LoaderErrorCode::IoError, "path is not a regular file: '" + path + "'");
    }
    out_info.file_size = file_size;

    ZwaanEcGgufParseHandle * raw_h = nullptr;
    int32_t err_code = 0;
    char err_buf[512] = {};
    const int32_t rc = zwaan_ec_gguf_parse_shard(
        reinterpret_cast<const uint8_t *>(path.data()), path.size(),
        file_size, shard_index,
        options.max_kv_entries, options.max_tensors, options.max_header_bytes, options.max_alignment,
        keep_kv ? 1u : 0u,
        &file_pread_cb, mapping.get(),
        &raw_h, &err_code, err_buf, sizeof(err_buf));
    UniqueParse h(raw_h);
    if (rc != 0 || !h) {
        return make_err(static_cast<LoaderErrorCode>(err_code),
                        err_buf[0] ? err_buf : ("failed parsing GGUF shard '" + path + "'"));
    }

    if (zwaan_ec_gguf_parse_meta(h.get(), &out_meta) != 0) {
        return make_err(LoaderErrorCode::InvalidMetadata, "failed extracting GGUF shard metadata");
    }
    if (out_meta.arch && out_meta.arch_len > 0) {
        out_arch.assign(reinterpret_cast<const char *>(out_meta.arch), out_meta.arch_len);
    }

    size_t n_tensors = 0;
    const ZwaanEcGgufTensorC * raws = zwaan_ec_gguf_parse_tensors(h.get(), &n_tensors);
    out_tensors.reserve(n_tensors);
    std::vector<uint8_t> raw_i2s;
    for (size_t i = 0; i < n_tensors; ++i) {
        const auto & rt = raws[i];
        std::string tname(reinterpret_cast<const char *>(rt.name), rt.name_len);
        if (rt.is_i2s != 0) {
            raw_i2s.resize(static_cast<size_t>(rt.raw_i2s_nbytes));
            uint64_t rd = 0;
            while (rd < rt.raw_i2s_nbytes) {
                const int64_t got = mapping->pread_exact(
                    raw_i2s.data() + rd, static_cast<size_t>(rt.raw_i2s_nbytes - rd), rt.file_offset + rd);
                if (got <= 0) {
                    return make_err(LoaderErrorCode::IoError, "failed reading I2_S tensor '" + tname + "'");
                }
                rd += static_cast<uint64_t>(got);
            }
            std::vector<uint8_t> tq2;
            std::string cerr;
            if (!bitnet::convert_i2s_to_tq2_0(
                    raw_i2s.data(), raw_i2s.size(), static_cast<int64_t>(rt.n_elements), tq2, &cerr)) {
                return make_err(LoaderErrorCode::UnsupportedQuantization,
                                "I2_S->TQ2_0 conversion failed for '" + tname + "': " + cerr);
            }
            out_transcoded.emplace(tname, std::move(tq2));
        }

        TensorDesc desc{};
        desc.name            = std::move(tname);
        desc.shard_index     = shard_index;
        desc.n_dims          = rt.n_dims;
        for (int d = 0; d < 4; ++d) { desc.ne[d] = rt.ne[d]; }
        desc.quant.type_id    = rt.type_id;
        desc.quant.type_name  = rt.type_name ? rt.type_name : "";
        desc.quant.block_size = rt.block_size;
        desc.quant.type_size  = rt.type_size;
        desc.quant.quantized  = rt.quantized != 0;
        desc.relative_offset = rt.relative_offset;
        desc.file_offset     = rt.file_offset;
        desc.nbytes          = rt.nbytes;
        desc.n_elements      = rt.n_elements;
        out_tensors.push_back(std::move(desc));
    }

    if (options.map_tensors && file_size > 0 && n_tensors > 0) {
        if (file_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return make_err(LoaderErrorCode::MappingFailed, "shard exceeds virtual address space");
        }
        std::string map_err;
        if (!mapping->map_readonly(file_size, map_err)) {
            return make_err(LoaderErrorCode::MappingFailed, "mmap failed for '" + path + "': " + map_err);
        }
#if defined(__linux__) || defined(__APPLE__)
        if (options.advise_random) {
            (void) posix_madvise(mapping->base, mapping->length, POSIX_MADV_RANDOM);
        }
#endif
        out_info.mapped_bytes = file_size;
        out_info.is_mapped    = true;
    }

    if (out_meta.has_split_no != 0 && out_meta.split_no_valid == 0) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
                        "invalid split.no value/type in '" + path + "'");
    }
    out_info.version      = out_meta.version;
    out_info.alignment    = out_meta.alignment;
    out_info.data_offset  = out_meta.data_offset;
    out_info.tensor_count = out_meta.tensor_count;
    out_info.tensor_bytes = out_meta.tensor_bytes;
    out_info.split_no     = (out_meta.has_split_no != 0) ? out_meta.split_no : shard_index;

    if (keep_kv) {
        out_kv.reset(zwaan_ec_gguf_parse_take_kv(h.get()));
    }
    out_mapping = std::move(mapping);
    return {};
}

} // namespace

std::vector<std::string> discover_gguf_shard_paths(
        const std::string & path,
        uint32_t            split_count_hint,
        uint32_t            max_shards,
        uint32_t &          out_expected_count,
        bool &              out_is_split_pattern) {
    uint8_t is_split = 0;
    std::vector<std::string> out;
    (void)zwaan_ec_gguf_discover_shards(
        reinterpret_cast<const uint8_t *>(path.data()), path.size(),
        split_count_hint, max_shards, &out_expected_count, &is_split, &collect_str_cb, &out);
    out_is_split_pattern = is_split != 0;
    return out;
}

LoaderError NativeGgufModel::open(
        const std::string &                path,
        const LoaderOptions &              options,
        std::unique_ptr<NativeGgufModel> & out_model) {
    out_model.reset();
    if (path.empty()) {
        return make_err(LoaderErrorCode::IoError, "model path is empty");
    }

    uint32_t expected_shards = 1;
    bool is_split_pattern = false;
    std::vector<std::string> shard_paths = discover_gguf_shard_paths(
        path, 0, options.max_shards, expected_shards, is_split_pattern);
    if (expected_shards > options.max_shards) {
        return make_err(LoaderErrorCode::HeaderLimitExceeded,
                        "split shard count " + std::to_string(expected_shards) + " exceeds cap " +
                        std::to_string(options.max_shards));
    }

    UniqueRustGgufKv primary_kv;
    ZwaanEcGgufShardMetaC first_meta{};
    std::string primary_arch;
    ShardInfo first_info{};
    std::vector<TensorDesc> first_tensors;
    std::unique_ptr<MappedShard> first_map;
    std::unordered_map<std::string, std::vector<uint8_t>> first_tx;
    LoaderError err = open_and_validate_shard(
        shard_paths[0], 0, options, true, primary_kv, first_meta, primary_arch,
        first_info, first_tensors, first_map, first_tx);
    if (!err.ok()) {
        if (is_split_pattern && err.code == LoaderErrorCode::IoError) {
            return make_err(LoaderErrorCode::MissingShard,
                            "missing or unreadable primary shard '" + shard_paths[0] + "': " + err.message);
        }
        return err;
    }

    if (is_split_pattern && shard_paths.size() == 1 && shard_paths[0] == path && expected_shards > 1u) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
                        "invalid split shard filename index in '" + path + "'");
    }

    if (first_meta.has_split_count != 0 && first_meta.split_count_valid == 0) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
                        "invalid split.count value/type in '" + shard_paths[0] + "'");
    }
    if (first_meta.has_split_tensors_count != 0 && first_meta.split_tensors_count_valid == 0) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
                        "invalid split.tensors.count value/type in '" + shard_paths[0] + "'");
    }

    const uint32_t kv_split_count = (first_meta.has_split_count != 0) ? first_meta.split_count : 1u;
    const uint32_t kv_split_no    = (first_meta.has_split_no != 0) ? first_meta.split_no : 0u;
    const std::optional<uint64_t> kv_split_tensors_total =
        (first_meta.has_split_tensors_count != 0) ? std::optional<uint64_t>(first_meta.split_tensors_count) : std::nullopt;

    if (kv_split_count == 0u || kv_split_count > options.max_shards) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
                        "invalid split.count=" + std::to_string(kv_split_count));
    }
    if (is_split_pattern && kv_split_count != expected_shards) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
                        "filename declares " + std::to_string(expected_shards) +
                        " shards but split.count=" + std::to_string(kv_split_count));
    }
    if (!is_split_pattern && kv_split_count > 1u) {
        return make_err(LoaderErrorCode::MissingShard,
                        "GGUF declares split.count=" + std::to_string(kv_split_count) +
                        " but path '" + path + "' has no sibling shard naming pattern");
    }
    if ((kv_split_count > 1u || first_meta.has_split_no != 0) && kv_split_no != 0u) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
                        "primary shard '" + shard_paths[0] + "' has split.no=" +
                        std::to_string(kv_split_no) + " (expected 0)");
    }

    auto model = std::make_unique<NativeGgufModel>();
    model->kv_store_ = std::make_unique<KvStore>();
    if (!first_tx.empty()) {
        model->transcoded_store_ = std::make_unique<TranscodedStore>();
        for (auto & [k, v] : first_tx) {
            model->transcoded_store_->payloads.emplace(k, TranscodedStore::AlignedBytes::from_vec(v));
            std::vector<uint8_t>().swap(v);
        }
    }
    detail::populate_model_metadata(primary_kv.get(), kv_split_count, model->meta_);
    const std::string & p_arch = model->meta_.architecture;

    model->shards_.reserve(kv_split_count);
    model->mappings_.reserve(kv_split_count);
    model->shards_.push_back(first_info);
    model->mappings_.push_back(std::move(first_map));
    model->total_tensor_bytes_ = first_info.tensor_bytes;
    model->total_mapped_bytes_ = first_info.mapped_bytes;
    for (auto & td : first_tensors) {
        if (!model->tensor_index_.emplace(td.name, model->tensors_.size()).second) {
            return make_err(LoaderErrorCode::DuplicateTensor, "duplicate tensor '" + td.name + "'");
        }
        model->tensors_.push_back(std::move(td));
    }

    std::unordered_set<uint32_t> seen_split_nos;
    seen_split_nos.insert(0u);

    for (uint32_t s = 1; s < kv_split_count; ++s) {
        if (s >= shard_paths.size()) {
            return make_err(LoaderErrorCode::MissingShard,
                            "missing shard index " + std::to_string(s + 1) + " of " + std::to_string(kv_split_count));
        }
        UniqueRustGgufKv unused_kv;
        ZwaanEcGgufShardMetaC smeta{};
        std::string sarch;
        ShardInfo sinfo{};
        std::vector<TensorDesc> stensors;
        std::unique_ptr<MappedShard> smap;
        std::unordered_map<std::string, std::vector<uint8_t>> stx;
        LoaderError serr = open_and_validate_shard(
            shard_paths[s], s, options, false, unused_kv, smeta, sarch, sinfo, stensors, smap, stx);
        if (!serr.ok()) {
            if (serr.code == LoaderErrorCode::IoError) {
                return make_err(LoaderErrorCode::MissingShard,
                                "missing or unreadable shard '" + shard_paths[s] + "': " + serr.message);
            }
            return serr;
        }
        if (smeta.has_split_count == 0 || smeta.split_count_valid == 0 || smeta.split_count != kv_split_count) {
            return make_err(LoaderErrorCode::InconsistentShardMetadata,
                            "shard '" + shard_paths[s] + "' split.count mismatch (expected " +
                            std::to_string(kv_split_count) + ")");
        }
        if (smeta.has_split_no == 0 || smeta.split_no_valid == 0 ||
            smeta.split_no != s || !seen_split_nos.insert(smeta.split_no).second) {
            return make_err(LoaderErrorCode::InconsistentShardMetadata,
                            "shard '" + shard_paths[s] + "' split.no mismatch (expected " +
                            std::to_string(s) + ")");
        }
        if (!sarch.empty() && !p_arch.empty() && sarch != p_arch) {
            return make_err(LoaderErrorCode::InconsistentShardMetadata,
                            "shard '" + shard_paths[s] + "' architecture '" + sarch +
                            "' != primary '" + p_arch + "'");
        }
        if (smeta.has_split_tensors_count != 0) {
            if (smeta.split_tensors_count_valid == 0 ||
                (kv_split_tensors_total && smeta.split_tensors_count != *kv_split_tensors_total)) {
                return make_err(LoaderErrorCode::InconsistentShardMetadata,
                                "shard '" + shard_paths[s] + "' split.tensors.count mismatch");
            }
            if (!kv_split_tensors_total) {
                return make_err(LoaderErrorCode::InconsistentShardMetadata,
                                "shard '" + shard_paths[s] + "' declares split.tensors.count=" +
                                std::to_string(smeta.split_tensors_count) + " but primary shard omits it");
            }
        }

        uint64_t new_tb = 0, new_mb = 0;
        if (!checked_add_u64(model->total_tensor_bytes_, sinfo.tensor_bytes, new_tb) ||
            !checked_add_u64(model->total_mapped_bytes_, sinfo.mapped_bytes, new_mb)) {
            return make_err(LoaderErrorCode::IntegerOverflow, "aggregate multi-shard byte size overflow");
        }
        model->total_tensor_bytes_ = new_tb;
        model->total_mapped_bytes_ = new_mb;

        for (auto & td : stensors) {
            if (!model->tensor_index_.emplace(td.name, model->tensors_.size()).second) {
                return make_err(LoaderErrorCode::DuplicateTensor,
                                "duplicate tensor '" + td.name + "' across shard " + std::to_string(s));
            }
            model->tensors_.push_back(std::move(td));
        }
        if (!stx.empty()) {
            if (!model->transcoded_store_) { model->transcoded_store_ = std::make_unique<TranscodedStore>(); }
            for (auto & [k, v] : stx) {
                model->transcoded_store_->payloads.emplace(k, TranscodedStore::AlignedBytes::from_vec(v));
                std::vector<uint8_t>().swap(v);
            }
        }
        model->shards_.push_back(sinfo);
        model->mappings_.push_back(std::move(smap));
    }

    if (kv_split_tensors_total && model->tensors_.size() != *kv_split_tensors_total) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
                        "merged tensor count " + std::to_string(model->tensors_.size()) +
                        " != split.tensors.count " + std::to_string(*kv_split_tensors_total));
    }

    model->kv_store_->primary = std::move(primary_kv);
    model->mapped_ = options.map_tensors && (model->total_mapped_bytes_ > 0);
    out_model = std::move(model);
    return {};
}

} // namespace zwaan::native
