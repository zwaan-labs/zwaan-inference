// Zwaan D-10 Read-Only SafeTensors Container Loader (Z10B-40b).
//
// Zero llama.cpp dependencies, zero new third-party dependencies (strict stdlib JSON parser).
// Strictly read-only: never mutates source model files.
// Enforces:
//   - Bounded header length (<= max_header_bytes, rejecting < 8 or truncated files)
//   - Strict JSON validation (duplicate keys, invalid types, nesting limit, NaN/Inf reject)
//   - Exact dtype mapping to canonical GGML numeric IDs (unsupported types preserved fail-closed)
//   - Full overflow, non-monotonic, overlapping, and out-of-bounds offset checks
//   - Single-file .safetensors and multi-shard model.safetensors.index.json support

#include "zwaan_format_layer.h"
#include "zwaan_platform.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <unordered_set>

namespace zwaan::native {

struct MappedSafeTensorsShard : platform::FileMapping {};

namespace {

LoaderError st_err(LoaderErrorCode code, std::string msg) {
    return LoaderError{code, std::move(msg)};
}

uint64_t read_le64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0 || b == 0) { out = 0; return true; }
    if (a > std::numeric_limits<uint64_t>::max() / b) { return false; }
    out = a * b;
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

struct StDtypeSpec {
    const char * st_name;
    int32_t      canonical_id; // matches ggml_type numeric IDs where exact, -1 otherwise
    const char * canonical_name;
    size_t       elem_bytes;
    bool         supported_by_caps;
};

const StDtypeSpec * map_safetensors_dtype(const std::string & dt) {
    static constexpr StDtypeSpec kTable[] = {
        {"F32",     0,  "f32",     4, true},
        {"F16",     1,  "f16",     2, true},
        {"I8",      24, "i8",      1, true},
        {"I16",     25, "i16",     2, true},
        {"I32",     26, "i32",     4, true},
        {"I64",     27, "i64",     8, true},
        {"F64",     28, "f64",     8, true},
        {"BF16",    30, "bf16",    2, true},
        {"F8_E4M3", 43, "f8_e4m3", 1, true},
        {"F8_E5M2", -1, "f8_e5m2", 1, false},
        {"F8_E8M0", -1, "f8_e8m0", 1, false},
        {"U8",      -1, "u8",      1, false},
        {"U16",     -1, "u16",     2, false},
        {"U32",     -1, "u32",     4, false},
        {"U64",     -1, "u64",     8, false},
        {"BOOL",    -1, "bool",    1, false},
    };
    for (const auto & s : kTable) {
        if (dt == s.st_name) { return &s; }
    }
    return nullptr;
}

// Minimal hardened recursive-descent JSON parser for SafeTensors headers & index.json.
class StrictJsonParser {
public:
    explicit StrictJsonParser(const char * data, size_t len) : p_(data), end_(data + len) {}

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) { ++p_; }
    }

    bool consume(char c) {
        skip_ws();
        if (p_ < end_ && *p_ == c) { ++p_; return true; }
        return false;
    }

    char peek() {
        skip_ws();
        return (p_ < end_) ? *p_ : '\0';
    }

    bool parse_string(std::string & out) {
        out.clear();
        if (!consume('"')) { return false; }
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') { return true; }
            if (static_cast<unsigned char>(c) < 0x20u) { return false; }
            if (c == '\\') {
                if (p_ >= end_) { return false; }
                const char e = *p_++;
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (end_ - p_ < 4) { return false; }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = *p_++;
                            uint32_t d = 0;
                            if (h >= '0' && h <= '9') { d = static_cast<uint32_t>(h - '0'); }
                            else if (h >= 'a' && h <= 'f') { d = static_cast<uint32_t>(10 + h - 'a'); }
                            else if (h >= 'A' && h <= 'F') { d = static_cast<uint32_t>(10 + h - 'A'); }
                            else { return false; }
                            cp = (cp << 4) | d;
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_u64(uint64_t & out) {
        skip_ws();
        if (p_ >= end_ || !std::isdigit(static_cast<unsigned char>(*p_))) { return false; }
        if (*p_ == '0' && (p_ + 1 < end_) && std::isdigit(static_cast<unsigned char>(p_[1]))) {
            return false;
        }
        uint64_t v = 0;
        while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) {
            const uint64_t d = static_cast<uint64_t>(*p_++ - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) { return false; }
            v = v * 10ULL + d;
        }
        if (p_ < end_ && (*p_ == '.' || *p_ == 'e' || *p_ == 'E')) { return false; }
        out = v;
        return true;
    }

    bool skip_value(int depth = 0) {
        if (depth > 32) { return false; }
        const char c = peek();
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++p_;
            if (consume('}')) { return true; }
            for (;;) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1)) { return false; }
                if (consume('}')) { return true; }
                if (!consume(',')) { return false; }
            }
        }
        if (c == '[') {
            ++p_;
            if (consume(']')) { return true; }
            for (;;) {
                if (!skip_value(depth + 1)) { return false; }
                if (consume(']')) { return true; }
                if (!consume(',')) { return false; }
            }
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) { p_ += 4; return true; }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) { p_ += 5; return true; }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) { p_ += 4; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            if (*p_ == '-') { ++p_; }
            if (p_ >= end_ || !std::isdigit(static_cast<unsigned char>(*p_))) { return false; }
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) { ++p_; }
            if (p_ < end_ && *p_ == '.') {
                ++p_;
                if (p_ >= end_ || !std::isdigit(static_cast<unsigned char>(*p_))) { return false; }
                while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) { ++p_; }
            }
            if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
                ++p_;
                if (p_ < end_ && (*p_ == '+' || *p_ == '-')) { ++p_; }
                if (p_ >= end_ || !std::isdigit(static_cast<unsigned char>(*p_))) { return false; }
                while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) { ++p_; }
            }
            return true;
        }
        return false;
    }

    bool at_end() {
        skip_ws();
        return p_ == end_;
    }

private:
    const char * p_;
    const char * end_;
};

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
    StrictJsonParser jp(buf.data(), buf.size());
    if (!jp.consume('{')) {
        return st_err(LoaderErrorCode::InvalidMetadata, "safetensors index.json must be a JSON object");
    }
    std::unordered_set<std::string> unique_files;
    std::vector<std::string> ordered_files;
    bool found_weight_map = false;
    std::unordered_set<std::string> top_keys;
    if (!jp.consume('}')) {
        for (;;) {
            std::string k;
            if (!jp.parse_string(k) || !jp.consume(':')) {
                return st_err(LoaderErrorCode::InvalidMetadata, "malformed key in safetensors index.json");
            }
            if (!top_keys.insert(k).second) {
                return st_err(LoaderErrorCode::InvalidMetadata, "duplicate key in safetensors index.json: " + k);
            }
            if (k == "weight_map") {
                found_weight_map = true;
                if (!jp.consume('{')) {
                    return st_err(LoaderErrorCode::InvalidMetadata, "weight_map must be an object");
                }
                std::unordered_set<std::string> seen_tensors;
                if (!jp.consume('}')) {
                    for (;;) {
                        std::string tname, fname;
                        if (!jp.parse_string(tname) || !jp.consume(':') || !jp.parse_string(fname)) {
                            return st_err(LoaderErrorCode::InvalidMetadata, "malformed weight_map entry");
                        }
                        if (!seen_tensors.insert(tname).second) {
                            return st_err(LoaderErrorCode::DuplicateTensor, "duplicate tensor in index weight_map: " + tname);
                        }
                        if (fname.empty() || fname.find("..") != std::string::npos ||
                            fname.find('/') != std::string::npos || fname.find('\\') != std::string::npos) {
                            return st_err(LoaderErrorCode::InvalidMetadata, "invalid shard filename in weight_map: " + fname);
                        }
                        if (unique_files.insert(fname).second) {
                            ordered_files.push_back(fname);
                        }
                        if (jp.consume('}')) { break; }
                        if (!jp.consume(',')) {
                            return st_err(LoaderErrorCode::InvalidMetadata, "expected ',' or '}' in weight_map");
                        }
                    }
                }
            } else if (!jp.skip_value()) {
                return st_err(LoaderErrorCode::InvalidMetadata, "invalid value in safetensors index.json");
            }
            if (jp.consume('}')) { break; }
            if (!jp.consume(',')) {
                return st_err(LoaderErrorCode::InvalidMetadata, "expected ',' or '}' in safetensors index.json");
            }
        }
    }
    if (!jp.at_end()) {
        return st_err(LoaderErrorCode::InvalidMetadata, "trailing garbage in safetensors index.json");
    }
    if (!found_weight_map || ordered_files.empty()) {
        return st_err(LoaderErrorCode::InvalidMetadata, "safetensors index.json missing non-empty weight_map");
    }
    if (ordered_files.size() > options.max_shards) {
        return st_err(LoaderErrorCode::HeaderLimitExceeded, "safetensors shard count exceeds max_shards");
    }
    std::sort(ordered_files.begin(), ordered_files.end());
    const std::filesystem::path dir = std::filesystem::path(index_path).parent_path();
    for (const auto & fn : ordered_files) {
        out_shards.push_back((dir / fn).string());
    }
    return {};
}

LoaderError open_safetensors_shard(
        const std::string &                       path,
        uint32_t                                  shard_idx,
        const LoaderOptions &                     options,
        ShardInfo &                               out_info,
        std::vector<TensorDesc> &                 out_tensors,
        std::unordered_map<std::string, std::string> & out_meta,
        std::unique_ptr<MappedSafeTensorsShard> & out_map) {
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
    const uint64_t data_avail = fsz - data_offset;
    std::string json(static_cast<size_t>(hdr_len), '\0');
    if (mapping->pread_exact(json.data(), static_cast<size_t>(hdr_len), 8) != static_cast<int64_t>(hdr_len)) {
        return st_err(LoaderErrorCode::TruncatedFile, "failed reading safetensors JSON header");
    }

    StrictJsonParser jp(json.data(), json.size());
    if (!jp.consume('{')) {
        return st_err(LoaderErrorCode::InvalidMagicOrVersion, "safetensors header is not a JSON object");
    }
    struct Span { uint64_t beg; uint64_t end; std::string name; };
    std::vector<Span> spans;
    std::unordered_set<std::string> seen;

    if (!jp.consume('}')) {
        for (;;) {
            std::string key;
            if (!jp.parse_string(key) || !jp.consume(':')) {
                return st_err(LoaderErrorCode::InvalidMetadata, "malformed key in safetensors header");
            }
            if (!seen.insert(key).second) {
                return st_err(LoaderErrorCode::DuplicateTensor, "duplicate key in safetensors header: " + key);
            }
            if (key == "__metadata__") {
                if (!jp.consume('{')) {
                    return st_err(LoaderErrorCode::InvalidMetadata, "__metadata__ must be an object");
                }
                if (!jp.consume('}')) {
                    for (;;) {
                        std::string mk, mv;
                        if (!jp.parse_string(mk) || !jp.consume(':') || !jp.parse_string(mv)) {
                            return st_err(LoaderErrorCode::InvalidMetadata, "malformed __metadata__ entry");
                        }
                        if (shard_idx == 0) { out_meta[mk] = mv; }
                        if (jp.consume('}')) { break; }
                        if (!jp.consume(',')) {
                            return st_err(LoaderErrorCode::InvalidMetadata, "expected ',' or '}' in __metadata__");
                        }
                    }
                }
            } else {
                if (out_tensors.size() >= options.max_tensors) {
                    return st_err(LoaderErrorCode::HeaderLimitExceeded, "safetensors tensor count exceeds max_tensors");
                }
                if (!jp.consume('{')) {
                    return st_err(LoaderErrorCode::InvalidMetadata, "tensor entry must be an object: " + key);
                }
                std::string dtype_str;
                std::vector<int64_t> shape;
                uint64_t off_beg = 0, off_end = 0;
                bool has_dtype = false, has_shape = false, has_off = false;
                std::unordered_set<std::string> entry_keys;
                if (!jp.consume('}')) {
                    for (;;) {
                        std::string fk;
                        if (!jp.parse_string(fk) || !jp.consume(':')) {
                            return st_err(LoaderErrorCode::InvalidMetadata, "malformed tensor field: " + key);
                        }
                        if (!entry_keys.insert(fk).second) {
                            return st_err(LoaderErrorCode::InvalidMetadata, "duplicate tensor field: " + fk);
                        }
                        if (fk == "dtype") {
                            if (!jp.parse_string(dtype_str)) {
                                return st_err(LoaderErrorCode::InvalidMetadata, "dtype must be a string: " + key);
                            }
                            has_dtype = true;
                        } else if (fk == "shape") {
                            if (!jp.consume('[')) {
                                return st_err(LoaderErrorCode::InvalidDimensions, "shape must be an array: " + key);
                            }
                            if (!jp.consume(']')) {
                                for (;;) {
                                    uint64_t d = 0;
                                    if (!jp.parse_u64(d) || d == 0 ||
                                        d > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                                        return st_err(LoaderErrorCode::InvalidDimensions, "invalid dimension in tensor: " + key);
                                    }
                                    shape.push_back(static_cast<int64_t>(d));
                                    if (shape.size() > 4) {
                                        return st_err(LoaderErrorCode::InvalidDimensions, "tensor exceeds 4D limit: " + key);
                                    }
                                    if (jp.consume(']')) { break; }
                                    if (!jp.consume(',')) {
                                        return st_err(LoaderErrorCode::InvalidDimensions, "malformed shape array: " + key);
                                    }
                                }
                            }
                            has_shape = true;
                        } else if (fk == "data_offsets") {
                            if (!jp.consume('[') || !jp.parse_u64(off_beg) || !jp.consume(',') ||
                                !jp.parse_u64(off_end) || !jp.consume(']')) {
                                return st_err(LoaderErrorCode::InvalidTensorOffset, "invalid data_offsets: " + key);
                            }
                            has_off = true;
                        } else if (!jp.skip_value()) {
                            return st_err(LoaderErrorCode::InvalidMetadata, "unknown field value in tensor: " + key);
                        }
                        if (jp.consume('}')) { break; }
                        if (!jp.consume(',')) {
                            return st_err(LoaderErrorCode::InvalidMetadata, "expected ',' or '}' in tensor entry: " + key);
                        }
                    }
                }
                if (!has_dtype || !has_shape || !has_off) {
                    return st_err(LoaderErrorCode::InvalidMetadata, "missing dtype/shape/data_offsets for tensor: " + key);
                }
                const StDtypeSpec * spec = map_safetensors_dtype(dtype_str);
                if (!spec) {
                    return st_err(LoaderErrorCode::UnsupportedQuantization, "unsupported safetensors dtype '" + dtype_str + "' for " + key);
                }
                if (off_end < off_beg || off_end > data_avail) {
                    return st_err(LoaderErrorCode::OutOfBoundsLayout, "data_offsets out of bounds for tensor: " + key);
                }
                uint64_t n_elems = 1;
                for (int64_t d : shape) {
                    if (!checked_mul_u64(n_elems, static_cast<uint64_t>(d), n_elems)) {
                        return st_err(LoaderErrorCode::IntegerOverflow, "element count overflow for tensor: " + key);
                    }
                }
                uint64_t expected_bytes = 0;
                if (!checked_mul_u64(n_elems, spec->elem_bytes, expected_bytes)) {
                    return st_err(LoaderErrorCode::IntegerOverflow, "byte size overflow for tensor: " + key);
                }
                if (off_end - off_beg != expected_bytes) {
                    return st_err(LoaderErrorCode::OutOfBoundsLayout,
                        "data_offsets span mismatch for tensor '" + key + "'");
                }
                uint64_t abs_off = 0;
                if (!checked_add_u64(data_offset, off_beg, abs_off)) {
                    return st_err(LoaderErrorCode::IntegerOverflow, "file offset overflow for tensor: " + key);
                }

                TensorDesc td{};
                td.name            = key;
                td.shard_index     = shard_idx;
                td.n_dims          = static_cast<uint32_t>(shape.size());
                // SafeTensors stores shapes outer-to-inner (row-major [rows, cols]); reverse to GGML ne[0]=inner.
                for (size_t i = 0; i < shape.size(); ++i) {
                    td.ne[i] = shape[shape.size() - 1u - i];
                }
                td.quant.type_id    = spec->canonical_id;
                td.quant.type_name  = spec->canonical_name;
                td.quant.block_size = 1;
                td.quant.type_size  = spec->elem_bytes;
                td.quant.quantized  = false;
                td.relative_offset  = off_beg;
                td.file_offset      = abs_off;
                td.nbytes           = expected_bytes;
                td.n_elements       = n_elems;
                out_tensors.push_back(std::move(td));
                spans.push_back(Span{off_beg, off_end, key});
            }
            if (jp.consume('}')) { break; }
            if (!jp.consume(',')) {
                return st_err(LoaderErrorCode::InvalidMetadata, "expected ',' or '}' in safetensors header");
            }
        }
    }
    if (!jp.at_end()) {
        return st_err(LoaderErrorCode::InvalidMetadata, "trailing garbage after safetensors JSON header");
    }
    // Check for overlapping tensor byte ranges.
    std::sort(spans.begin(), spans.end(), [](const Span & a, const Span & b) {
        return (a.beg != b.beg) ? (a.beg < b.beg) : (a.end < b.end);
    });
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].beg < spans[i - 1].end) {
            return st_err(LoaderErrorCode::OutOfBoundsLayout,
                "overlapping safetensors ranges: '" + spans[i - 1].name + "' and '" + spans[i].name + "'");
        }
    }

    uint64_t shard_bytes = 0;
    for (const auto & td : out_tensors) {
        if (!checked_add_u64(shard_bytes, td.nbytes, shard_bytes)) {
            return st_err(LoaderErrorCode::IntegerOverflow, "shard tensor byte sum overflow");
        }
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
    if (std::memcmp(head, "GGUF", 4) == 0) {
        return ModelFormatKind::Gguf;
    }
    const uint64_t hdr_len = read_le64(head);
    if (hdr_len > 0 && hdr_len <= (256ULL << 20) && hdr_len <= fsz - 8 && head[8] == '{') {
        return ModelFormatKind::SafeTensors;
    }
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
                return st_err(LoaderErrorCode::DuplicateTensor, "duplicate tensor across safetensors shards: " + td.name);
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
