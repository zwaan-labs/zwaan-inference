// Zwaan Native GGUF Loader lifecycle, tensor lookup, and read/hash accessors (G2.1 / G2.2).
// Shard discovery, pre-flight validation, and NativeGgufModel::open() live in zwaan_gguf_shards.cpp.
// Links ONLY against libggml-base (ZERO libllama dependency).

#include "zwaan_gguf_internal.h"
#include "zwaan_platform.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>

namespace zwaan::native {

struct MappedShard : platform::FileMapping {};

namespace {

LoaderError make_err(LoaderErrorCode code, std::string msg) {
    return LoaderError{code, std::move(msg)};
}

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

NativeGgufModel::NativeGgufModel() {
    digest_cache_.instance_id = g_next_model_instance_id.fetch_add(1u, std::memory_order_relaxed);
}
NativeGgufModel::~NativeGgufModel() { unmap(); }

NativeGgufModel::NativeGgufModel(NativeGgufModel && other) noexcept {
    std::lock_guard<std::mutex> lock(other.digest_cache_.mu);
    kv_store_ = std::move(other.kv_store_);
    transcoded_store_ = std::move(other.transcoded_store_);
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
    transcoded_store_ = std::move(other.transcoded_store_);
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

const TensorDesc * NativeGgufModel::find_tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) { return nullptr; }
    return &tensors_[it->second];
}

bool NativeGgufModel::is_tensor_transcoded(const TensorDesc & desc) const {
    return transcoded_store_ && transcoded_store_->payloads.find(desc.name) != transcoded_store_->payloads.end();
}

const uint8_t * NativeGgufModel::tensor_data(const TensorDesc & desc) const {
    if (transcoded_store_) {
        auto it = transcoded_store_->payloads.find(desc.name);
        if (it != transcoded_store_->payloads.end() && desc.nbytes <= it->second.size) {
            return it->second.data();
        }
    }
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
    if (transcoded_store_) {
        auto it = transcoded_store_->payloads.find(desc.name);
        if (it != transcoded_store_->payloads.end()) {
            if (offset > it->second.size || nbytes > it->second.size - offset) {
                return make_err(LoaderErrorCode::OutOfBoundsLayout, "transcoded tensor slice out of bounds for '" + desc.name + "'");
            }
            std::memcpy(dst, it->second.data() + offset, static_cast<size_t>(nbytes));
            return {};
        }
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
    constexpr size_t kStackScratchBytes = 65536u;
    constexpr uint64_t kMaxHeapScratchBytes = 1ULL << 20;
    uint8_t stack_buf[kStackScratchBytes];
    std::vector<uint8_t> heap_buf;
    uint8_t * scratch = stack_buf;
    size_t scratch_cap = kStackScratchBytes;
    if (desc.nbytes > kStackScratchBytes) {
        scratch_cap = static_cast<size_t>(std::min<uint64_t>(desc.nbytes, kMaxHeapScratchBytes));
        heap_buf.resize(scratch_cap);
        scratch = heap_buf.data();
    }
    uint64_t remaining = desc.nbytes;
    uint64_t off = desc.file_offset;
    while (remaining > 0) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(remaining, scratch_cap));
        size_t got = 0;
        while (got < want) {
            const int64_t n = ms->pread_exact(scratch + got, want - got, off + got);
            if (n < 0) {
                return make_err(LoaderErrorCode::IoError, "positional read failed during hash for tensor '" + desc.name + "'");
            }
            if (n == 0) {
                return make_err(LoaderErrorCode::TruncatedFile, "unexpected EOF hashing tensor '" + desc.name + "'");
            }
            got += static_cast<size_t>(n);
        }
        mix(scratch, got);
        off += got;
        remaining -= got;
    }
    out_hash = h;
    return {};
}

} // namespace zwaan::native
