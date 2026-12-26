// Zwaan Native GGUF Loader & Tensor Registry implementation (G2.1 / G2.2).
// Links ONLY against libggml-base (ZERO libllama dependency).

#include "zwaan_gguf_internal.h"
#include "zwaan_platform.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace zwaan::native {

struct MappedShard : platform::FileMapping {};

namespace {
using namespace detail;

LoaderError make_err(LoaderErrorCode code, std::string msg) {
    return LoaderError{code, std::move(msg)};
}

bool is_power_of_two(uint64_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

uint32_t read_le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_le64(const uint8_t * p) {
    return static_cast<uint64_t>(read_le32(p))
         | (static_cast<uint64_t>(read_le32(p + 4)) << 32);
}

struct PreadState {
    const platform::FileMapping * mapping = nullptr;
    uint64_t file_size     = 0;
    uint64_t max_bytes     = 0;
    uint64_t bytes_read    = 0;
    bool     hit_cap       = false;
    bool     io_error      = false;
    // 64 KiB read-ahead cache eliminates ~500k per-token positional read syscalls on 262K vocabs.
    uint64_t cache_off     = 0;
    size_t   cache_len     = 0;
    uint8_t  cache_buf[65536]{};
};

size_t pread_callback(void * userdata, void * output, uint64_t offset, size_t len) {
    auto * st = static_cast<PreadState *>(userdata);
    if (!st || !st->mapping || !st->mapping->is_open() || !output || len == 0) {
        return 0;
    }
    if (offset >= st->file_size) {
        return 0;
    }
    if (offset >= st->max_bytes || len > st->max_bytes - offset) {
        st->hit_cap = true;
        return 0;
    }
    const uint64_t avail = std::min<uint64_t>(st->file_size - offset, st->max_bytes - offset);
    const size_t to_read = static_cast<size_t>(std::min<uint64_t>(len, avail));
    size_t done = 0;
    auto * dst = static_cast<uint8_t *>(output);

    while (done < to_read) {
        const uint64_t cur = offset + done;
        const size_t rem = to_read - done;
        if (cur >= st->cache_off && cur < st->cache_off + st->cache_len) {
            const size_t off_in = static_cast<size_t>(cur - st->cache_off);
            const size_t take = std::min(rem, st->cache_len - off_in);
            std::memcpy(dst + done, st->cache_buf + off_in, take);
            done += take;
            continue;
        }
        if (rem >= sizeof(st->cache_buf)) {
            const int64_t n = st->mapping->pread_exact(dst + done, rem, cur);
            if (n < 0) {
                st->io_error = true;
                return done;
            }
            if (n == 0) { break; }
            done += static_cast<size_t>(n);
        } else {
            const size_t fill_want = static_cast<size_t>(
                std::min<uint64_t>(sizeof(st->cache_buf), st->file_size - cur));
            const int64_t n = st->mapping->pread_exact(st->cache_buf, fill_want, cur);
            if (n < 0) {
                st->io_error = true;
                return done;
            }
            if (n == 0) { break; }
            st->cache_off = cur;
            st->cache_len = static_cast<size_t>(n);
        }
    }
    st->bytes_read += done;
    return done;
}

// Parse & strictly validate a single GGUF shard file via bounded pre-flight + libggml-base callback.
LoaderError open_and_validate_shard(
        const std::string &   path,
        uint32_t              shard_index,
        const LoaderOptions & options,
        UniqueGguf &          out_gguf,
        ShardInfo &           out_info,
        std::vector<TensorDesc> & out_tensors,
        std::unique_ptr<MappedShard> & out_mapping) {
    out_gguf.reset();
    out_tensors.clear();
    out_mapping.reset();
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
    if (file_size < 24) {
        return make_err(LoaderErrorCode::TruncatedFile,
            "GGUF file '" + path + "' truncated (" + std::to_string(file_size) + " < 24 bytes)");
    }
    out_info.file_size = file_size;

    // Step 1: Bounded 24-byte header pre-flight BEFORE handing untrusted bytes to libggml.
    uint8_t hdr[24]{};
    if (mapping->pread_exact(hdr, sizeof(hdr), 0) != static_cast<int64_t>(sizeof(hdr))) {
        return make_err(LoaderErrorCode::TruncatedFile, "failed to read 24-byte GGUF header from '" + path + "'");
    }
    if (std::memcmp(hdr, "GGUF", 4) != 0) {
        return make_err(LoaderErrorCode::InvalidMagicOrVersion, "invalid GGUF magic in '" + path + "'");
    }
    const uint32_t version = read_le32(hdr + 4);
    if (version != 2u && version != 3u) {
        return make_err(LoaderErrorCode::InvalidMagicOrVersion,
            "unsupported GGUF version " + std::to_string(version) + " in '" + path + "'");
    }
    const uint64_t raw_n_tensors = read_le64(hdr + 8);
    const uint64_t raw_n_kv      = read_le64(hdr + 16);
    if (raw_n_tensors > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) || raw_n_tensors > options.max_tensors) {
        return make_err(LoaderErrorCode::HeaderLimitExceeded,
            "GGUF n_tensors " + std::to_string(raw_n_tensors) + " exceeds safety cap " + std::to_string(options.max_tensors));
    }
    if (raw_n_kv > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) || raw_n_kv > options.max_kv_entries) {
        return make_err(LoaderErrorCode::HeaderLimitExceeded,
            "GGUF n_kv " + std::to_string(raw_n_kv) + " exceeds safety cap " + std::to_string(options.max_kv_entries));
    }

    // Step 2: Reuse libggml-base's GGUF parser through our bounded pread callback.
    PreadState pst{};
    pst.mapping   = mapping.get();
    pst.file_size = file_size;
    pst.max_bytes = std::min<uint64_t>(file_size, std::max<uint64_t>(options.max_header_bytes, 4096ULL));

    gguf_init_params gparams{};
    gparams.no_alloc = true;
    gparams.ctx      = nullptr;

    UniqueGguf gctx(gguf_init_from_callback(pread_callback, &pst, 1ULL << 20, pst.max_bytes, gparams));
    if (!gctx) {
        if (pst.io_error) {
            return make_err(LoaderErrorCode::IoError, "I/O error reading GGUF header from '" + path + "'");
        }
        if (pst.hit_cap) {
            return make_err(LoaderErrorCode::HeaderLimitExceeded,
                "GGUF metadata/header exceeded cap (" + std::to_string(options.max_header_bytes) + " bytes) in '" + path + "'");
        }
        return make_err(LoaderErrorCode::InvalidMetadata,
            "libggml GGUF header/tensor validation failed for '" + path + "' (truncated, bad dims/quant/offset, or duplicate entry)");
    }

    // Step 3: Strict post-parse validation covering gaps left by libggml's no_alloc mode.
    const uint64_t alignment = gguf_get_alignment(gctx.get());
    if (!is_power_of_two(alignment) || alignment > options.max_alignment) {
        return make_err(LoaderErrorCode::InvalidAlignment,
            "invalid GGUF alignment " + std::to_string(alignment) + " in '" + path + "'");
    }

    const int64_t n_tensors = gguf_get_n_tensors(gctx.get());
    const uint64_t data_offset = gguf_get_data_offset(gctx.get());
    if (data_offset > file_size) {
        return make_err(LoaderErrorCode::TruncatedFile,
            "GGUF data_offset (" + std::to_string(data_offset) + ") exceeds file size (" + std::to_string(file_size) + ")");
    }
    if (n_tensors > 0 && (data_offset % alignment) != 0) {
        return make_err(LoaderErrorCode::InvalidAlignment,
            "GGUF data_offset " + std::to_string(data_offset) + " is not aligned to " + std::to_string(alignment));
    }

    const uint64_t data_section_avail = file_size - data_offset;
    out_tensors.reserve(static_cast<size_t>(n_tensors));
    std::unordered_set<std::string> shard_seen;
    shard_seen.reserve(static_cast<size_t>(n_tensors));

    uint64_t shard_tensor_bytes = 0;
    uint64_t expected_min_offset = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * cname = gguf_get_tensor_name(gctx.get(), i);
        if (!cname || !*cname) {
            return make_err(LoaderErrorCode::InvalidMetadata, "empty tensor name at index " + std::to_string(i));
        }
        std::string tname(cname);
        if (!shard_seen.insert(tname).second) {
            return make_err(LoaderErrorCode::DuplicateTensor, "duplicate tensor '" + tname + "' in '" + path + "'");
        }

        const enum ggml_type gtype = gguf_get_tensor_type(gctx.get(), i);
        const int32_t type_id = static_cast<int32_t>(gtype);
        if (type_id < 0 || type_id >= static_cast<int32_t>(GGML_TYPE_COUNT)) {
            return make_err(LoaderErrorCode::UnsupportedQuantization,
                "unsupported ggml_type " + std::to_string(type_id) + " on tensor '" + tname + "'");
        }
        const int64_t blck_size = ggml_blck_size(gtype);
        const size_t  type_size = ggml_type_size(gtype);
        const char *  type_name = ggml_type_name(gtype);
        if (blck_size <= 0 || type_size == 0 || !type_name) {
            return make_err(LoaderErrorCode::UnsupportedQuantization,
                "invalid/unsupported quantization type " + std::to_string(type_id) + " on tensor '" + tname + "'");
        }

        const int64_t * ne_ptr = gguf_get_tensor_ne(gctx.get(), i);
        if (!ne_ptr) {
            return make_err(LoaderErrorCode::InvalidDimensions, "missing shape for tensor '" + tname + "'");
        }
        std::array<int64_t, 4> ne = {ne_ptr[0], ne_ptr[1], ne_ptr[2], ne_ptr[3]};
        uint32_t eff_dims = 1;
        uint64_t n_elems = 1;
        for (int d = 0; d < 4; ++d) {
            if (ne[d] <= 0) {
                return make_err(LoaderErrorCode::InvalidDimensions,
                    "tensor '" + tname + "' has non-positive dim[" + std::to_string(d) + "]=" + std::to_string(ne[d]));
            }
            if (ne[d] > 1) { eff_dims = static_cast<uint32_t>(d + 1); }
            if (!checked_mul_u64(n_elems, static_cast<uint64_t>(ne[d]), n_elems)) {
                return make_err(LoaderErrorCode::IntegerOverflow, "element count overflow on tensor '" + tname + "'");
            }
        }
        if ((ne[0] % blck_size) != 0) {
            return make_err(LoaderErrorCode::InvalidAlignment,
                "tensor '" + tname + "' ne[0]=" + std::to_string(ne[0]) +
                " not divisible by block size " + std::to_string(blck_size));
        }

        const uint64_t row_blocks = static_cast<uint64_t>(ne[0] / blck_size);
        uint64_t row_bytes = 0;
        if (!checked_mul_u64(row_blocks, static_cast<uint64_t>(type_size), row_bytes)) {
            return make_err(LoaderErrorCode::IntegerOverflow, "row byte overflow on tensor '" + tname + "'");
        }
        uint64_t n_rows = 1;
        if (!checked_mul_u64(static_cast<uint64_t>(ne[1]), static_cast<uint64_t>(ne[2]), n_rows) ||
            !checked_mul_u64(n_rows, static_cast<uint64_t>(ne[3]), n_rows)) {
            return make_err(LoaderErrorCode::IntegerOverflow, "row count overflow on tensor '" + tname + "'");
        }
        uint64_t nbytes = 0;
        if (!checked_mul_u64(row_bytes, n_rows, nbytes) || nbytes == 0) {
            return make_err(LoaderErrorCode::IntegerOverflow, "byte size overflow on tensor '" + tname + "'");
        }
        const uint64_t gguf_sz = static_cast<uint64_t>(gguf_get_tensor_size(gctx.get(), i));
        if (gguf_sz != nbytes) {
            return make_err(LoaderErrorCode::InvalidDimensions,
                "tensor '" + tname + "' size mismatch: computed " + std::to_string(nbytes) +
                " vs gguf " + std::to_string(gguf_sz));
        }

        const uint64_t rel_off = static_cast<uint64_t>(gguf_get_tensor_offset(gctx.get(), i));
        if ((rel_off % alignment) != 0) {
            return make_err(LoaderErrorCode::InvalidTensorOffset,
                "tensor '" + tname + "' offset " + std::to_string(rel_off) +
                " is not aligned to " + std::to_string(alignment));
        }
        if (rel_off < expected_min_offset) {
            return make_err(LoaderErrorCode::InvalidTensorOffset,
                "tensor '" + tname + "' overlaps previous tensor (offset " + std::to_string(rel_off) +
                " < " + std::to_string(expected_min_offset) + ")");
        }
        uint64_t rel_end = 0;
        if (!checked_add_u64(rel_off, nbytes, rel_end)) {
            return make_err(LoaderErrorCode::IntegerOverflow, "tensor end offset overflow on '" + tname + "'");
        }
        if (rel_off > data_section_avail || nbytes > data_section_avail - rel_off) {
            return make_err(LoaderErrorCode::OutOfBoundsLayout,
                "tensor '" + tname + "' [" + std::to_string(data_offset + rel_off) + ".." +
                std::to_string(data_offset + rel_off) + "+" + std::to_string(nbytes) +
                "] exceeds file size " + std::to_string(file_size));
        }
        uint64_t abs_off = 0;
        if (!checked_add_u64(data_offset, rel_off, abs_off)) {
            return make_err(LoaderErrorCode::IntegerOverflow, "absolute file offset overflow on '" + tname + "'");
        }
        uint64_t padded_nbytes = 0;
        if (!checked_add_u64(nbytes, alignment - 1, padded_nbytes)) {
            return make_err(LoaderErrorCode::IntegerOverflow, "padded tensor size overflow on '" + tname + "'");
        }
        padded_nbytes &= ~(alignment - 1);
        if (!checked_add_u64(rel_off, padded_nbytes, expected_min_offset)) {
            return make_err(LoaderErrorCode::IntegerOverflow, "next tensor offset overflow on '" + tname + "'");
        }
        if (!checked_add_u64(shard_tensor_bytes, nbytes, shard_tensor_bytes)) {
            return make_err(LoaderErrorCode::IntegerOverflow, "shard total tensor bytes overflow");
        }

        TensorDesc desc{};
        desc.name            = std::move(tname);
        desc.shard_index     = shard_index;
        desc.n_dims          = eff_dims;
        desc.ne              = ne;
        desc.quant.type_id    = type_id;
        desc.quant.type_name  = type_name;
        desc.quant.block_size = blck_size;
        desc.quant.type_size  = type_size;
        desc.quant.quantized  = ggml_is_quantized(gtype);
        desc.relative_offset = rel_off;
        desc.file_offset     = abs_off;
        desc.nbytes          = nbytes;
        desc.n_elements      = n_elems;
        out_tensors.push_back(std::move(desc));
    }

    // Step 4: Optional lazy mmap (zero eager page touch until tensor_data() is read).
    if (options.map_tensors && file_size > 0 && n_tensors > 0) {
        if (file_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return make_err(LoaderErrorCode::MappingFailed, "shard exceeds virtual address space");
        }
        std::string map_err;
        if (!mapping->map_readonly(file_size, map_err)) {
            return make_err(LoaderErrorCode::MappingFailed,
                "mmap failed for '" + path + "': " + map_err);
        }
#if defined(__linux__) || defined(__APPLE__)
        if (options.advise_random) {
            (void) posix_madvise(mapping->base, mapping->length, POSIX_MADV_RANDOM);
        }
#endif
        out_info.mapped_bytes = file_size;
        out_info.is_mapped    = true;
    }

    out_info.version      = gguf_get_version(gctx.get());
    out_info.alignment    = alignment;
    out_info.data_offset  = data_offset;
    out_info.tensor_count = static_cast<uint64_t>(n_tensors);
    out_info.tensor_bytes = shard_tensor_bytes;
    if (auto sp_no = safe_kv_u64(gctx.get(), "split.no")) {
        out_info.split_no = static_cast<uint32_t>(*sp_no);
    } else {
        out_info.split_no = shard_index;
    }

    out_gguf    = std::move(gctx);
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
    out_expected_count   = std::max<uint32_t>(1u, split_count_hint);
    out_is_split_pattern = false;

    const size_t slash = path.find_last_of("/\\");
    const std::string dir   = (slash == std::string::npos) ? std::string() : path.substr(0, slash + 1);
    const std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);

    std::string lower = fname;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const size_t ext_pos = lower.rfind(".gguf");
    if (ext_pos == std::string::npos) {
        return {path};
    }
    const std::string stem = fname.substr(0, ext_pos);
    const std::string ext  = fname.substr(ext_pos);

    // Match canonical llama.cpp split suffix: `<prefix>-00001-of-0000N.gguf`
    const size_t of_pos = stem.rfind("-of-");
    if (of_pos == std::string::npos || of_pos < 6) {
        return {path};
    }
    const std::string total_s = stem.substr(of_pos + 4);
    const size_t idx_dash = stem.rfind('-', of_pos - 1);
    if (idx_dash == std::string::npos) {
        return {path};
    }
    const std::string idx_s = stem.substr(idx_dash + 1, of_pos - idx_dash - 1);
    auto all_digits = [](const std::string & s) {
        return s.size() == 5 && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
    };
    if (!all_digits(idx_s) || !all_digits(total_s)) {
        return {path};
    }

    const uint32_t total_from_name = static_cast<uint32_t>(std::strtoul(total_s.c_str(), nullptr, 10));
    const uint32_t total = (split_count_hint > 1u) ? split_count_hint : total_from_name;
    if (total <= 1u) {
        return {path};
    }
    out_expected_count   = total;
    out_is_split_pattern = true;
    const uint32_t capped = std::min(total, std::max<uint32_t>(1u, max_shards));
    const std::string prefix = stem.substr(0, idx_dash);

    std::vector<std::string> out;
    out.reserve(capped);
    for (uint32_t i = 1; i <= capped; ++i) {
        char buf[32]{};
        std::snprintf(buf, sizeof(buf), "-%05u-of-%05u", i, total);
        out.push_back(dir + prefix + buf + ext);
    }
    return out;
}

namespace {

std::atomic<uint64_t> g_next_model_instance_id{1};

void move_model_fields_locked(NativeGgufModel & dst, NativeGgufModel & src,
        std::vector<ShardInfo> & ds, std::vector<ShardInfo> & ss,
        std::vector<TensorDesc> & dt, std::vector<TensorDesc> & st,
        std::unordered_map<std::string, size_t> & dti, std::unordered_map<std::string, size_t> & sti,
        std::vector<std::unique_ptr<MappedShard>> & dm, std::vector<std::unique_ptr<MappedShard>> & sm,
        ModelMetadata & dmeta, ModelMetadata & smeta,
        uint64_t & dtb, uint64_t & stb, uint64_t & dmb, uint64_t & smb,
        bool & dmap, bool & smap,
        NativeGgufModel::DigestCacheState & dc, NativeGgufModel::DigestCacheState & sc) noexcept {
    (void) dst; (void) src;
    dmeta = std::move(smeta); ds = std::move(ss); dt = std::move(st);
    dti = std::move(sti); dm = std::move(sm);
    dtb = stb; dmb = smb; dmap = smap; stb = 0; smb = 0; smap = false;
    dc.valid = sc.valid; dc.shard_replaced_on_disk = sc.shard_replaced_on_disk;
    dc.instance_id = sc.instance_id; dc.instance_gen = sc.instance_gen;
    dc.digests = std::move(sc.digests); dc.shard_stats = std::move(sc.shard_stats);
    sc.valid = false; sc.shard_replaced_on_disk = false;
    sc.instance_id = g_next_model_instance_id.fetch_add(1u, std::memory_order_relaxed);
    sc.instance_gen = 1u;
}

} // namespace

NativeGgufModel::NativeGgufModel() {
    digest_cache_.instance_id = g_next_model_instance_id.fetch_add(1u, std::memory_order_relaxed);
}
NativeGgufModel::~NativeGgufModel() { unmap(); }

NativeGgufModel::NativeGgufModel(NativeGgufModel && other) noexcept {
    std::lock_guard<std::mutex> lock(other.digest_cache_.mu);
    kv_store_ = std::move(other.kv_store_);
    move_model_fields_locked(*this, other, shards_, other.shards_, tensors_, other.tensors_,
        tensor_index_, other.tensor_index_, mappings_, other.mappings_, meta_, other.meta_,
        total_tensor_bytes_, other.total_tensor_bytes_, total_mapped_bytes_, other.total_mapped_bytes_,
        mapped_, other.mapped_, digest_cache_, other.digest_cache_);
}

NativeGgufModel & NativeGgufModel::operator=(NativeGgufModel && other) noexcept {
    if (this == &other) { return *this; }
    std::scoped_lock lock(digest_cache_.mu, other.digest_cache_.mu);
    unmap();
    kv_store_ = std::move(other.kv_store_);
    move_model_fields_locked(*this, other, shards_, other.shards_, tensors_, other.tensors_,
        tensor_index_, other.tensor_index_, mappings_, other.mappings_, meta_, other.meta_,
        total_tensor_bytes_, other.total_tensor_bytes_, total_mapped_bytes_, other.total_mapped_bytes_,
        mapped_, other.mapped_, digest_cache_, other.digest_cache_);
    return *this;
}

void NativeGgufModel::unmap() {
    for (size_t i = 0; i < mappings_.size(); ++i) {
        if (mappings_[i]) {
            mappings_[i]->release();
        }
        if (i < shards_.size()) {
            shards_[i].is_mapped = false;
            shards_[i].mapped_bytes = 0;
        }
    }
    total_mapped_bytes_ = 0;
    mapped_ = false;
}

LoaderError NativeGgufModel::open(
        const std::string &                path,
        const LoaderOptions &              options,
        std::unique_ptr<NativeGgufModel> & out_model) {
    out_model.reset();
    if (path.empty()) {
        return make_err(LoaderErrorCode::IoError, "model path is empty");
    }

    // Discover shard layout from filename first; if single-file, we also re-check `split.count` in KV.
    uint32_t expected_shards = 1;
    bool is_split_pattern = false;
    std::vector<std::string> shard_paths = discover_gguf_shard_paths(
        path, 0, options.max_shards, expected_shards, is_split_pattern);
    if (expected_shards > options.max_shards) {
        return make_err(LoaderErrorCode::HeaderLimitExceeded,
            "split shard count " + std::to_string(expected_shards) + " exceeds cap " + std::to_string(options.max_shards));
    }

    // Open shard 0 first (if filename was split, shard_paths[0] is always *-00001-of-NNNNN.gguf).
    UniqueGguf primary_gguf;
    ShardInfo first_info{};
    std::vector<TensorDesc> first_tensors;
    std::unique_ptr<MappedShard> first_map;
    LoaderError err = open_and_validate_shard(
        shard_paths[0], 0, options, primary_gguf, first_info, first_tensors, first_map);
    if (!err.ok()) {
        if (is_split_pattern && err.code == LoaderErrorCode::IoError) {
            return make_err(LoaderErrorCode::MissingShard,
                "missing or unreadable primary shard '" + shard_paths[0] + "': " + err.message);
        }
        return err;
    }

    const uint32_t kv_split_count = static_cast<uint32_t>(
        safe_kv_u64(primary_gguf.get(), "split.count").value_or(1ULL));
    const uint32_t kv_split_no = static_cast<uint32_t>(
        safe_kv_u64(primary_gguf.get(), "split.no").value_or(0ULL));
    const std::optional<uint64_t> kv_split_tensors_total =
        safe_kv_u64(primary_gguf.get(), "split.tensors.count");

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
        // File claims to be a split shard, but does not follow split naming so siblings cannot be located.
        return make_err(LoaderErrorCode::MissingShard,
            "GGUF declares split.count=" + std::to_string(kv_split_count) +
            " but path '" + path + "' has no sibling shard naming pattern");
    }
    if (kv_split_count > 1u && kv_split_no != 0u) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
            "primary shard '" + shard_paths[0] + "' has split.no=" + std::to_string(kv_split_no) + " (expected 0)");
    }

    auto model = std::make_unique<NativeGgufModel>();
    model->kv_store_ = std::make_unique<KvStore>();
    populate_model_metadata(primary_gguf.get(), kv_split_count, model->meta_);
    const std::string primary_arch = model->meta_.architecture;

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

    // Load and validate shards 1 .. kv_split_count-1. On ANY failure, `model` destructor
    // deterministically unmaps and closes all previously opened shards!
    std::unordered_set<uint32_t> seen_split_nos;
    seen_split_nos.insert(0u);

    for (uint32_t s = 1; s < kv_split_count; ++s) {
        if (s >= shard_paths.size()) {
            return make_err(LoaderErrorCode::MissingShard,
                "missing shard index " + std::to_string(s + 1) + " of " + std::to_string(kv_split_count));
        }
        UniqueGguf sg;
        ShardInfo sinfo{};
        std::vector<TensorDesc> stensors;
        std::unique_ptr<MappedShard> smap;
        LoaderError serr = open_and_validate_shard(shard_paths[s], s, options, sg, sinfo, stensors, smap);
        if (!serr.ok()) {
            if (serr.code == LoaderErrorCode::IoError) {
                return make_err(LoaderErrorCode::MissingShard,
                    "missing or unreadable shard '" + shard_paths[s] + "': " + serr.message);
            }
            return serr;
        }

        const auto sc = safe_kv_u64(sg.get(), "split.count");
        const auto sno = safe_kv_u64(sg.get(), "split.no");
        if (!sc || *sc != kv_split_count) {
            return make_err(LoaderErrorCode::InconsistentShardMetadata,
                "shard '" + shard_paths[s] + "' split.count mismatch (expected " + std::to_string(kv_split_count) + ")");
        }
        if (!sno || *sno != s || !seen_split_nos.insert(static_cast<uint32_t>(*sno)).second) {
            return make_err(LoaderErrorCode::InconsistentShardMetadata,
                "shard '" + shard_paths[s] + "' split.no mismatch (expected " + std::to_string(s) + ")");
        }
        if (auto sarch = safe_kv_str(sg.get(), "general.architecture")) {
            if (!primary_arch.empty() && *sarch != primary_arch) {
                return make_err(LoaderErrorCode::InconsistentShardMetadata,
                    "shard '" + shard_paths[s] + "' architecture '" + *sarch + "' != primary '" + primary_arch + "'");
            }
        }
        if (auto stot = safe_kv_u64(sg.get(), "split.tensors.count")) {
            if (kv_split_tensors_total && *stot != *kv_split_tensors_total) {
                return make_err(LoaderErrorCode::InconsistentShardMetadata,
                    "shard '" + shard_paths[s] + "' split.tensors.count mismatch");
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

        model->shards_.push_back(sinfo);
        model->mappings_.push_back(std::move(smap));
        // Secondary shard gguf_context (`sg`) is freed immediately here — zero duplicate KV retention.
    }

    if (kv_split_tensors_total && model->tensors_.size() != *kv_split_tensors_total) {
        return make_err(LoaderErrorCode::InconsistentShardMetadata,
            "merged tensor count " + std::to_string(model->tensors_.size()) +
            " != split.tensors.count " + std::to_string(*kv_split_tensors_total));
    }

    model->kv_store_->primary = std::move(primary_gguf);
    model->mapped_ = options.map_tensors && (model->total_mapped_bytes_ > 0);
    out_model = std::move(model);
    return {};
}

const TensorDesc * NativeGgufModel::find_tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) { return nullptr; }
    return &tensors_[it->second];
}

const uint8_t * NativeGgufModel::tensor_data(const TensorDesc & desc) const {
    if (desc.shard_index >= mappings_.size()) { return nullptr; }
    const MappedShard * ms = mappings_[desc.shard_index].get();
    if (!ms || !ms->base) { return nullptr; }
    if (desc.file_offset > ms->length || desc.nbytes > ms->length - desc.file_offset) { return nullptr; }
    return ms->base + desc.file_offset;
}

const uint8_t * NativeGgufModel::shard_base(uint32_t shard_index) const {
    if (shard_index >= mappings_.size() || !mappings_[shard_index]) { return nullptr; }
    return mappings_[shard_index]->base;
}

int NativeGgufModel::shard_fd(uint32_t shard_index) const {
    if (shard_index >= mappings_.size() || !mappings_[shard_index]) { return -1; }
    return mappings_[shard_index]->compat_fd();
}

LoaderError NativeGgufModel::read_tensor_bytes(const TensorDesc & desc, void * dst, size_t max_bytes) const {
    if (!dst) {
        return make_err(LoaderErrorCode::IoError, "destination buffer is NULL");
    }
    if (max_bytes < desc.nbytes) {
        return make_err(LoaderErrorCode::OutOfBoundsLayout, "destination buffer smaller than tensor nbytes");
    }
    return read_tensor_slice(desc, 0, desc.nbytes, dst);
}

namespace {

LoaderError pread_shard_range(
        const MappedShard * ms,
        uint64_t            offset,
        uint64_t            nbytes,
        void *              dst,
        const char *        what) {
    auto * out = static_cast<uint8_t *>(dst);
    uint64_t done = 0;
    while (done < nbytes) {
        const size_t chunk = static_cast<size_t>(
            std::min<uint64_t>(nbytes - done, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
        const int64_t n = ms->pread_exact(out + done, chunk, offset + done);
        if (n < 0) {
            return make_err(LoaderErrorCode::IoError, std::string("positional read failed for ") + what);
        }
        if (n == 0) {
            return make_err(LoaderErrorCode::TruncatedFile, std::string("unexpected EOF reading ") + what);
        }
        done += static_cast<uint64_t>(n);
    }
    return {};
}

} // namespace

LoaderError NativeGgufModel::read_shard_slice(
        uint32_t shard_index,
        uint64_t offset,
        uint64_t nbytes,
        void *   dst) const {
    if (!dst) {
        return make_err(LoaderErrorCode::IoError, "destination buffer is NULL");
    }
    if (shard_index >= shards_.size() || shard_index >= mappings_.size()) {
        return make_err(LoaderErrorCode::OutOfBoundsLayout, "shard index out of range");
    }
    const uint64_t fsz = shards_[shard_index].file_size;
    if (offset > fsz || nbytes > fsz - offset) {
        return make_err(LoaderErrorCode::OutOfBoundsLayout, "shard slice out of bounds");
    }
    if (nbytes == 0) {
        return {};
    }
    const MappedShard * ms = mappings_[shard_index].get();
    if (ms && ms->base && offset <= ms->length && nbytes <= ms->length - offset) {
        std::memcpy(dst, ms->base + offset, static_cast<size_t>(nbytes));
        return {};
    }
    if (!ms || !ms->is_open()) {
        return make_err(LoaderErrorCode::IoError, "shard handle closed; cannot read shard bytes");
    }
    return pread_shard_range(ms, offset, nbytes, dst, "shard header");
}

LoaderError NativeGgufModel::read_shard_slice_no_rss(
        uint32_t shard_index,
        uint64_t offset,
        uint64_t nbytes,
        void *   dst) const {
    if (!dst) {
        return make_err(LoaderErrorCode::IoError, "destination buffer is NULL");
    }
    if (shard_index >= shards_.size() || shard_index >= mappings_.size()) {
        return make_err(LoaderErrorCode::OutOfBoundsLayout, "shard index out of range");
    }
    const uint64_t fsz = shards_[shard_index].file_size;
    if (offset > fsz || nbytes > fsz - offset) {
        return make_err(LoaderErrorCode::OutOfBoundsLayout, "shard slice out of bounds");
    }
    if (nbytes == 0) {
        return {};
    }
    const MappedShard * ms = mappings_[shard_index].get();
    if (ms && ms->is_open()) {
        return pread_shard_range(ms, offset, nbytes, dst, "shard slice");
    }
    if (ms && ms->base && offset <= ms->length && nbytes <= ms->length - offset) {
        std::memcpy(dst, ms->base + offset, static_cast<size_t>(nbytes));
        return {};
    }
    return make_err(LoaderErrorCode::IoError, "shard handle closed; cannot read shard bytes");
}

LoaderError NativeGgufModel::read_tensor_slice_no_rss(
        const TensorDesc & desc,
        uint64_t           offset,
        uint64_t           nbytes,
        void *             dst) const {
    if (!dst) {
        return make_err(LoaderErrorCode::IoError, "destination buffer is NULL");
    }
    if (offset > desc.nbytes || nbytes > desc.nbytes - offset) {
        return make_err(LoaderErrorCode::OutOfBoundsLayout, "tensor slice out of bounds for '" + desc.name + "'");
    }
    if (nbytes == 0) {
        return {};
    }
    if (desc.file_offset > std::numeric_limits<uint64_t>::max() - offset) {
        return make_err(LoaderErrorCode::IntegerOverflow, "tensor slice file offset overflow for '" + desc.name + "'");
    }
    return read_shard_slice_no_rss(desc.shard_index, desc.file_offset + offset, nbytes, dst);
}

bool NativeGgufModel::query_shard_file_stat(
        uint32_t        shard_index,
        bool &          out_is_open,
        ShardFileStat & out_fd_stat,
        bool &          out_fd_ok,
        ShardFileStat & out_path_stat,
        bool &          out_path_ok) const {
    out_is_open = false;
    out_fd_ok = false;
    out_path_ok = false;
    out_fd_stat = ShardFileStat{};
    out_path_stat = ShardFileStat{};
    if (shard_index >= shards_.size() || shard_index >= mappings_.size()) {
        return false;
    }
    const std::string & path = shards_[shard_index].path;
    const MappedShard * ms = mappings_[shard_index].get();
    out_is_open = (ms != nullptr && ms->is_open());
#if defined(_WIN32)
    auto fill = [](HANDLE h, const std::string & p, ShardFileStat & out) -> bool {
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h, &info)) { return false; }
        out.path      = p;
        out.file_size = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        out.dev       = static_cast<uint64_t>(info.dwVolumeSerialNumber);
        out.ino       = (static_cast<uint64_t>(info.nFileIndexHigh) << 32) | info.nFileIndexLow;
        const uint64_t ft = (static_cast<uint64_t>(info.ftLastWriteTime.dwHighDateTime) << 32) |
                            info.ftLastWriteTime.dwLowDateTime;
        out.mtime_sec  = static_cast<int64_t>(ft / 10000000ULL);
        out.mtime_nsec = static_cast<int64_t>((ft % 10000000ULL) * 100ULL);
        return true;
    };
    if (out_is_open) { out_fd_ok = fill(ms->file_handle, path, out_fd_stat); }
    const std::wstring wpath = platform::to_win32_extended_path(platform::utf8_to_wide(path));
    if (!wpath.empty()) {
        HANDLE ph = CreateFileW(wpath.c_str(), FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (ph != INVALID_HANDLE_VALUE) {
            out_path_ok = fill(ph, path, out_path_stat);
            (void) CloseHandle(ph);
        }
    }
#else
    auto fill = [](const struct stat & st, const std::string & p, ShardFileStat & out) {
        out.path      = p;
        out.file_size = static_cast<uint64_t>(st.st_size);
        out.dev       = static_cast<uint64_t>(st.st_dev);
        out.ino       = static_cast<uint64_t>(st.st_ino);
#if defined(__APPLE__)
        out.mtime_sec  = static_cast<int64_t>(st.st_mtimespec.tv_sec);
        out.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
        out.mtime_sec  = static_cast<int64_t>(st.st_mtim.tv_sec);
        out.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
    };
    struct stat st{};
    if (out_is_open && fstat(ms->fd, &st) == 0) { fill(st, path, out_fd_stat); out_fd_ok = true; }
    if (stat(path.c_str(), &st) == 0) { fill(st, path, out_path_stat); out_path_ok = true; }
#endif
    return true;
}

LoaderError NativeGgufModel::read_tensor_slice(
        const TensorDesc & desc,
        uint64_t           offset,
        uint64_t           nbytes,
        void *             dst) const {
    if (!dst) {
        return make_err(LoaderErrorCode::IoError, "destination buffer is NULL");
    }
    if (offset > desc.nbytes || nbytes > desc.nbytes - offset) {
        return make_err(LoaderErrorCode::OutOfBoundsLayout, "tensor slice out of bounds for '" + desc.name + "'");
    }
    if (nbytes == 0) {
        return {};
    }
    if (const uint8_t * ptr = tensor_data(desc)) {
        std::memcpy(dst, ptr + offset, static_cast<size_t>(nbytes));
        return {};
    }
    if (desc.shard_index >= mappings_.size() || !mappings_[desc.shard_index] || !mappings_[desc.shard_index]->is_open()) {
        return make_err(LoaderErrorCode::IoError, "shard handle closed; cannot read tensor bytes");
    }
    if (desc.file_offset > std::numeric_limits<uint64_t>::max() - offset) {
        return make_err(LoaderErrorCode::IntegerOverflow, "tensor slice file offset overflow for '" + desc.name + "'");
    }
    const MappedShard * ms = mappings_[desc.shard_index].get();
    auto * out = static_cast<uint8_t *>(dst);
    const uint64_t base_off = desc.file_offset + offset;
    uint64_t done = 0;
    while (done < nbytes) {
        const size_t chunk = static_cast<size_t>(
            std::min<uint64_t>(nbytes - done, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
        const int64_t n = ms->pread_exact(out + done, chunk, base_off + done);
        if (n < 0) {
            return make_err(LoaderErrorCode::IoError, "positional read failed for tensor '" + desc.name + "'");
        }
        if (n == 0) {
            return make_err(LoaderErrorCode::TruncatedFile, "unexpected EOF reading tensor '" + desc.name + "'");
        }
        done += static_cast<uint64_t>(n);
    }
    return {};
}

LoaderError NativeGgufModel::tensor_content_hash64(const TensorDesc & desc, uint64_t & out_hash) const {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const uint8_t * data, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(data[i]);
            h *= 1099511628211ULL;
        }
    };
    if (const uint8_t * ptr = tensor_data(desc)) {
        mix(ptr, static_cast<size_t>(desc.nbytes));
        out_hash = h;
        return {};
    }
    if (desc.shard_index >= mappings_.size() || !mappings_[desc.shard_index] || !mappings_[desc.shard_index]->is_open()) {
        return make_err(LoaderErrorCode::IoError, "shard handle unavailable for tensor hash");
    }
    const MappedShard * ms = mappings_[desc.shard_index].get();
    std::vector<uint8_t> chunk(1ULL << 20);
    uint64_t remaining = desc.nbytes;
    uint64_t off = desc.file_offset;
    while (remaining > 0) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, chunk.size()));
        size_t got = 0;
        while (got < want) {
            const int64_t n = ms->pread_exact(chunk.data() + got, want - got, off + got);
            if (n < 0) {
                return make_err(LoaderErrorCode::IoError, "positional read failed during hash for tensor '" + desc.name + "'");
            }
            if (n == 0) {
                return make_err(LoaderErrorCode::TruncatedFile, "unexpected EOF hashing tensor '" + desc.name + "'");
            }
            got += static_cast<size_t>(n);
        }
        mix(chunk.data(), got);
        off += got;
        remaining -= got;
    }
    out_hash = h;
    return {};
}

} // namespace zwaan::native
