// Thin C++ OS file/mmap wrapper over canonical Rust `zwaan-engine-core::safetensors` (R4a).
// Zero gguf.h / libllama / third-party JSON dependencies.

#include "zwaan_format_layer.h"
#include "zwaan_platform.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>

namespace {

struct ZwaanEcStTensorC {
    const uint8_t * name;
    size_t          name_len;
    uint32_t        n_dims;
    int64_t         ne[4];
    int32_t         canonical_id;
    const uint8_t * canonical_name;
    size_t          canonical_name_len;
    size_t          elem_bytes;
    uint64_t        rel_offset;
    uint64_t        file_offset;
    uint64_t        nbytes;
    uint64_t        n_elements;
};

extern "C" {
using ZwaanEcStEmitStrFn    = void (*)(void * user, const uint8_t * data, size_t len);
using ZwaanEcStEmitKvFn     = void (*)(void * user, const uint8_t * k, size_t klen, const uint8_t * v, size_t vlen);
using ZwaanEcStEmitTensorFn = void (*)(void * user, const ZwaanEcStTensorC * t);

uint8_t zwaan_ec_detect_format_magic(const uint8_t * head, size_t head_len, uint64_t file_size);
int32_t zwaan_ec_st_parse_index_json(
    const uint8_t * json, size_t json_len, size_t max_shards,
    ZwaanEcStEmitStrFn emit, void * user, int32_t * out_err_code, char * err_buf, size_t err_cap);
int32_t zwaan_ec_st_parse_header(
    const uint8_t * json, size_t json_len, uint64_t data_offset, uint64_t data_avail,
    size_t max_tensors, uint64_t * out_tensor_bytes,
    ZwaanEcStEmitTensorFn emit_tensor, ZwaanEcStEmitKvFn emit_meta, void * user,
    int32_t * out_err_code, char * err_buf, size_t err_cap);
}

} // namespace

namespace zwaan::native {

struct MappedSafeTensorsShard : platform::FileMapping {};

namespace {

LoaderError st_err(LoaderErrorCode code, std::string msg) {
    return LoaderError{code, std::move(msg)};
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

uint64_t read_le64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) { v |= static_cast<uint64_t>(p[i]) << (i * 8); }
    return v;
}

void emit_shard_cb(void * user, const uint8_t * data, size_t len) {
    static_cast<std::vector<std::string> *>(user)->emplace_back(
        reinterpret_cast<const char *>(data), len);
}

struct ParseShardCtx {
    uint32_t                                        shard_idx;
    std::vector<TensorDesc> *                       tensors;
    std::unordered_map<std::string, std::string> *  meta;
};

void emit_meta_cb(void * user, const uint8_t * k, size_t klen, const uint8_t * v, size_t vlen) {
    auto * ctx = static_cast<ParseShardCtx *>(user);
    if (ctx->shard_idx == 0 && ctx->meta) {
        (*ctx->meta)[std::string(reinterpret_cast<const char *>(k), klen)] =
            std::string(reinterpret_cast<const char *>(v), vlen);
    }
}

void emit_tensor_cb(void * user, const ZwaanEcStTensorC * tc) {
    auto * ctx = static_cast<ParseShardCtx *>(user);
    TensorDesc td{};
    td.name.assign(reinterpret_cast<const char *>(tc->name), tc->name_len);
    td.shard_index      = ctx->shard_idx;
    td.n_dims           = tc->n_dims;
    for (int i = 0; i < 4; ++i) { td.ne[i] = tc->ne[i]; }
    td.quant.type_id    = tc->canonical_id;
    td.quant.type_name.assign(reinterpret_cast<const char *>(tc->canonical_name), tc->canonical_name_len);
    td.quant.block_size = 1;
    td.quant.type_size  = tc->elem_bytes;
    td.quant.quantized  = false;
    td.relative_offset  = tc->rel_offset;
    td.file_offset      = tc->file_offset;
    td.nbytes           = tc->nbytes;
    td.n_elements       = tc->n_elements;
    ctx->tensors->push_back(std::move(td));
}

LoaderError parse_index_json_shards(
        const std::string &        index_path,
        const LoaderOptions &      options,
        std::vector<std::string> & out_shards) {
    out_shards.clear();
    platform::FileMapping fm;
    uint64_t fsz = 0;
    bool is_reg = false;
    std::string io_err;
    if (!fm.open_readonly(index_path, fsz, is_reg, io_err)) {
        return st_err(LoaderErrorCode::IoError, io_err);
    }
    if (!is_reg) {
        return st_err(LoaderErrorCode::IoError, "index path is not a regular file: " + index_path);
    }
    if (fsz == 0 || fsz > std::min<uint64_t>(options.max_header_bytes, 64ULL << 20)) {
        return st_err(LoaderErrorCode::HeaderLimitExceeded, "safetensors index.json size out of bounds");
    }
    std::string buf(static_cast<size_t>(fsz), '\0');
    if (fm.pread_exact(buf.data(), static_cast<size_t>(fsz), 0) != static_cast<int64_t>(fsz)) {
        return st_err(LoaderErrorCode::TruncatedFile, "failed reading safetensors index.json");
    }
    std::vector<std::string> fnames;
    int32_t err_code = 0;
    char err_buf[512] = {};
    if (zwaan_ec_st_parse_index_json(
            reinterpret_cast<const uint8_t *>(buf.data()), buf.size(), options.max_shards,
            &emit_shard_cb, &fnames, &err_code, err_buf, sizeof(err_buf)) != 0) {
        return st_err(static_cast<LoaderErrorCode>(err_code),
                      err_buf[0] ? err_buf : "invalid safetensors index.json");
    }
    const std::filesystem::path dir = std::filesystem::path(index_path).parent_path();
    for (const auto & fn : fnames) {
        out_shards.push_back((dir / fn).string());
    }
    return {};
}

LoaderError open_safetensors_shard(
        const std::string &                            path,
        uint32_t                                       shard_idx,
        const LoaderOptions &                          options,
        ShardInfo &                                    out_info,
        std::vector<TensorDesc> &                      out_tensors,
        std::unordered_map<std::string, std::string> & out_meta,
        std::unique_ptr<MappedSafeTensorsShard> &      out_map) {
    out_tensors.clear();
    out_map.reset();
    out_info = ShardInfo{};
    out_info.path = path;
    out_info.split_no = shard_idx;
    out_info.alignment = 1;

    auto mapping = std::make_unique<MappedSafeTensorsShard>();
    uint64_t fsz = 0;
    bool is_reg = false;
    std::string io_err;
    if (!mapping->open_readonly(path, fsz, is_reg, io_err)) {
        return st_err(LoaderErrorCode::IoError, std::move(io_err));
    }
    if (!is_reg) {
        return st_err(LoaderErrorCode::IoError, "safetensors path is not a regular file: " + path);
    }
    if (fsz < 8) {
        return st_err(LoaderErrorCode::TruncatedFile, "safetensors file < 8 bytes: " + path);
    }
    uint8_t hdr_len_bytes[8]{};
    if (mapping->pread_exact(hdr_len_bytes, 8, 0) != 8) {
        return st_err(LoaderErrorCode::TruncatedFile, "failed reading safetensors header length");
    }
    const uint64_t hdr_len = read_le64(hdr_len_bytes);
    if (hdr_len == 0 || hdr_len > options.max_header_bytes) {
        return st_err(LoaderErrorCode::HeaderLimitExceeded, "safetensors header length out of bounds");
    }
    uint64_t data_offset = 0;
    if (!checked_add_u64(8ULL, hdr_len, data_offset) || data_offset > fsz) {
        return st_err(LoaderErrorCode::TruncatedFile, "safetensors header exceeds file size");
    }
    std::string json(static_cast<size_t>(hdr_len), '\0');
    if (mapping->pread_exact(json.data(), static_cast<size_t>(hdr_len), 8) != static_cast<int64_t>(hdr_len)) {
        return st_err(LoaderErrorCode::TruncatedFile, "failed reading safetensors JSON header");
    }

    uint64_t shard_bytes = 0;
    ParseShardCtx ctx{shard_idx, &out_tensors, &out_meta};
    int32_t err_code = 0;
    char err_buf[512] = {};
    if (zwaan_ec_st_parse_header(
            reinterpret_cast<const uint8_t *>(json.data()), json.size(),
            data_offset, fsz - data_offset, static_cast<size_t>(options.max_tensors),
            &shard_bytes, &emit_tensor_cb, &emit_meta_cb, &ctx,
            &err_code, err_buf, sizeof(err_buf)) != 0) {
        return st_err(static_cast<LoaderErrorCode>(err_code),
                      err_buf[0] ? err_buf : "invalid safetensors header");
    }

    out_info.file_size    = fsz;
    out_info.data_offset  = data_offset;
    out_info.tensor_count = out_tensors.size();
    out_info.tensor_bytes = shard_bytes;
    if (options.map_tensors) {
        std::string map_err;
        if (!mapping->map_readonly(fsz, map_err)) {
            return st_err(LoaderErrorCode::MappingFailed, std::move(map_err));
        }
        out_info.is_mapped    = true;
        out_info.mapped_bytes = fsz;
    }
    out_map = std::move(mapping);
    return {};
}

} // namespace

ModelFormatKind detect_model_format_by_magic(const std::string & path, std::string * out_err) {
    platform::FileMapping fm;
    uint64_t fsz = 0;
    bool is_reg = false;
    std::string io_err;
    if (!fm.open_readonly(path, fsz, is_reg, io_err)) {
        if (out_err) { *out_err = io_err; }
        return ModelFormatKind::Unknown;
    }
    if (!is_reg || fsz < 9) {
        if (out_err) { *out_err = "file too small or not regular"; }
        return ModelFormatKind::Unknown;
    }
    uint8_t head[9]{};
    if (fm.pread_exact(head, 9, 0) != 9) {
        if (out_err) { *out_err = "short read sniffing model format"; }
        return ModelFormatKind::Unknown;
    }
    const uint8_t kind = zwaan_ec_detect_format_magic(head, sizeof(head), fsz);
    if (kind == 1) { return ModelFormatKind::Gguf; }
    if (kind == 2) { return ModelFormatKind::SafeTensors; }
    return ModelFormatKind::Unknown;
}

SafeTensorsModel::SafeTensorsModel() = default;
SafeTensorsModel::~SafeTensorsModel() { unmap(); }
SafeTensorsModel::SafeTensorsModel(SafeTensorsModel && other) noexcept = default;
SafeTensorsModel & SafeTensorsModel::operator=(SafeTensorsModel && other) noexcept = default;

void SafeTensorsModel::unmap() {
    for (size_t i = 0; i < mappings_.size(); ++i) {
        if (mappings_[i]) { mappings_[i]->release(); }
        if (i < shards_.size()) {
            shards_[i].is_mapped = false;
            shards_[i].mapped_bytes = 0;
        }
    }
    mapped_ = false;
}

LoaderError SafeTensorsModel::open(
        const std::string &                path,
        const LoaderOptions &              options,
        std::unique_ptr<SafeTensorsModel> & out_model) {
    out_model.reset();
    std::vector<std::string> shard_paths;
    const bool is_index = (path.size() >= 11 && path.compare(path.size() - 11, 11, ".index.json") == 0);
    if (is_index) {
        LoaderError ierr = parse_index_json_shards(path, options, shard_paths);
        if (!ierr) { return ierr; }
    } else {
        shard_paths.push_back(path);
    }
    auto model = std::make_unique<SafeTensorsModel>();
    bool all_mapped = options.map_tensors;
    for (size_t si = 0; si < shard_paths.size(); ++si) {
        ShardInfo sinfo{};
        std::vector<TensorDesc> stensors;
        std::unique_ptr<MappedSafeTensorsShard> smap;
        LoaderError err = open_safetensors_shard(
            shard_paths[si], static_cast<uint32_t>(si), options,
            sinfo, stensors, model->header_meta_, smap);
        if (!err) {
            model->unmap();
            return err;
        }
        all_mapped = all_mapped && sinfo.is_mapped;
        for (auto & td : stensors) {
            if (model->tensor_index_.find(td.name) != model->tensor_index_.end()) {
                model->unmap();
                return st_err(LoaderErrorCode::DuplicateTensor,
                              "duplicate tensor across safetensors shards: " + td.name);
            }
            if (!checked_add_u64(model->total_tensor_bytes_, td.nbytes, model->total_tensor_bytes_)) {
                model->unmap();
                return st_err(LoaderErrorCode::IntegerOverflow, "total safetensors byte sum overflow");
            }
            model->tensor_index_[td.name] = model->tensors_.size();
            model->tensors_.push_back(std::move(td));
        }
        model->shards_.push_back(std::move(sinfo));
        model->mappings_.push_back(std::move(smap));
    }
    model->mapped_ = all_mapped;
    out_model = std::move(model);
    return {};
}

const TensorDesc * SafeTensorsModel::find_tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    return (it == tensor_index_.end()) ? nullptr : &tensors_[it->second];
}

const uint8_t * SafeTensorsModel::tensor_data(const TensorDesc & desc) const {
    if (desc.shard_index >= mappings_.size()) { return nullptr; }
    const auto * ms = mappings_[desc.shard_index].get();
    if (!ms || !ms->base || desc.file_offset > ms->length || desc.nbytes > ms->length - desc.file_offset) {
        return nullptr;
    }
    return ms->base + desc.file_offset;
}

LoaderError SafeTensorsModel::read_tensor_slice(
        const TensorDesc & desc,
        uint64_t           offset,
        uint64_t           nbytes,
        void *             dst) const {
    if (!dst) { return st_err(LoaderErrorCode::IoError, "destination buffer is NULL"); }
    if (offset > desc.nbytes || nbytes > desc.nbytes - offset) {
        return st_err(LoaderErrorCode::OutOfBoundsLayout, "safetensors slice out of bounds: " + desc.name);
    }
    if (nbytes == 0) { return {}; }
    if (const uint8_t * ptr = tensor_data(desc)) {
        std::memcpy(dst, ptr + offset, static_cast<size_t>(nbytes));
        return {};
    }
    if (desc.shard_index >= mappings_.size() || !mappings_[desc.shard_index] ||
        !mappings_[desc.shard_index]->is_open()) {
        return st_err(LoaderErrorCode::IoError, "safetensors shard handle closed");
    }
    uint64_t abs_off = 0;
    if (!checked_add_u64(desc.file_offset, offset, abs_off)) {
        return st_err(LoaderErrorCode::IntegerOverflow, "safetensors slice offset overflow");
    }
    auto * out = static_cast<uint8_t *>(dst);
    uint64_t done = 0;
    while (done < nbytes) {
        const size_t chunk = static_cast<size_t>(
            std::min<uint64_t>(nbytes - done, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
        const int64_t n = mappings_[desc.shard_index]->pread_exact(out + done, chunk, abs_off + done);
        if (n < 0) { return st_err(LoaderErrorCode::IoError, "positional read failed for " + desc.name); }
        if (n == 0) { return st_err(LoaderErrorCode::TruncatedFile, "unexpected EOF reading " + desc.name); }
        done += static_cast<uint64_t>(n);
    }
    return {};
}

std::string SafeTensorsModel::metadata_string(const std::string & key) const {
    auto it = header_meta_.find(key);
    return (it == header_meta_.end()) ? std::string{} : it->second;
}

} // namespace zwaan::native
