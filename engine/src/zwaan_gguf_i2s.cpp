// Raw GGUF v2/v3 header scanner & lossless BitNet I2_S (type 36) -> TQ2_0 (type 35) rewriter.
// Links ONLY against libggml-base + zwaan_bitnet_i2s (zero libllama, zero GGML patches).

#include "zwaan_gguf_i2s.h"
#include "zwaan_bitnet_i2s.h"

#include "ggml.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native::i2s {

namespace {

LoaderError make_err(LoaderErrorCode code, std::string msg) {
    return LoaderError{code, std::move(msg)};
}

bool is_pow2(uint64_t v) { return v > 0 && (v & (v - 1)) == 0; }

bool mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0 || b == 0) { out = 0; return true; }
    if (a > std::numeric_limits<uint64_t>::max() / b) { return false; }
    out = a * b;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) { return false; }
    out = a + b;
    return true;
}

uint64_t pad_up(uint64_t v, uint64_t align) {
    if (align <= 1) { return v; }
    const uint64_t rem = v % align;
    if (rem == 0) { return v; }
    const uint64_t add = align - rem;
    return v > std::numeric_limits<uint64_t>::max() - add ? v : v + add;
}

uint32_t le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t le64(const uint8_t * p) {
    return static_cast<uint64_t>(le32(p))
         | (static_cast<uint64_t>(le32(p + 4)) << 32);
}

void put_le32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void put_le64(uint8_t * p, uint64_t v) {
    put_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    put_le32(p + 4, static_cast<uint32_t>(v >> 32));
}

struct BufReader {
    const platform::FileMapping & map;
    uint64_t file_size = 0;
    uint64_t max_bytes = 0;
    uint64_t pos       = 0;
    uint64_t c_off     = 0;
    size_t   c_len     = 0;
    uint8_t  cbuf[65536]{};
    bool     io_err    = false;
    bool     hit_cap   = false;
    bool     record    = false;
    std::vector<uint8_t> * rec = nullptr;

    bool read_bytes(void * dst, size_t n) {
        if (n == 0) { return true; }
        if (pos > max_bytes || n > max_bytes - pos) { hit_cap = true; return false; }
        if (pos > file_size || n > file_size - pos) { return false; }
        auto * out = static_cast<uint8_t *>(dst);
        size_t done = 0;
        while (done < n) {
            const uint64_t cur = pos + done;
            const size_t rem = n - done;
            if (cur >= c_off && cur < c_off + c_len) {
                const size_t in = static_cast<size_t>(cur - c_off);
                const size_t take = std::min(rem, c_len - in);
                std::memcpy(out + done, cbuf + in, take);
                done += take;
                continue;
            }
            if (rem >= sizeof(cbuf)) {
                const int64_t got = map.pread_exact(out + done, rem, cur);
                if (got < 0) { io_err = true; return false; }
                if (got == 0) { return false; }
                done += static_cast<size_t>(got);
            } else {
                const size_t want = static_cast<size_t>(std::min<uint64_t>(sizeof(cbuf), max_bytes - cur));
                const int64_t got = map.pread_exact(cbuf, want, cur);
                if (got < 0) { io_err = true; return false; }
                if (got == 0) { return false; }
                c_off = cur;
                c_len = static_cast<size_t>(got);
            }
        }
        if (record && rec) { rec->insert(rec->end(), out, out + n); }
        pos += n;
        return true;
    }

    bool skip_bytes(uint64_t n) {
        if (n == 0) { return true; }
        if (pos > max_bytes || n > max_bytes - pos) { hit_cap = true; return false; }
        if (pos > file_size || n > file_size - pos) { return false; }
        if (record && rec) {
            uint8_t tmp[4096];
            uint64_t rem = n;
            while (rem > 0) {
                const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, sizeof(tmp)));
                if (!read_bytes(tmp, take)) { return false; }
                rem -= take;
            }
            return true;
        }
        pos += n;
        return true;
    }

    bool read_u32(uint32_t & v) { uint8_t b[4]; if (!read_bytes(b, 4)) { return false; } v = le32(b); return true; }
    bool read_u64(uint64_t & v) { uint8_t b[8]; if (!read_bytes(b, 8)) { return false; } v = le64(b); return true; }
    bool read_str(std::string & s, uint64_t cap = 64ULL << 20) {
        uint64_t len = 0;
        if (!read_u64(len) || len > cap || pos > max_bytes || len > max_bytes - pos ||
            pos > file_size || len > file_size - pos) {
            return false;
        }
        s.resize(static_cast<size_t>(len));
        return len == 0 || read_bytes(s.data(), static_cast<size_t>(len));
    }
};

uint64_t scalar_kv_bytes(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1; // U8, I8, BOOL
        case 2: case 3:         return 2; // U16, I16
        case 4: case 5: case 6: return 4; // U32, I32, F32
        case 10: case 11: case 12: return 8; // U64, I64, F64
        default: return 0;
    }
}

bool skip_kv_value(BufReader & r, uint32_t kv_type, const std::string & key, uint64_t & alignment_out, bool & bad_align) {
    if (kv_type == 8) { // STRING
        uint64_t len = 0;
        return r.read_u64(len) && r.skip_bytes(len);
    }
    if (kv_type == 9) { // ARRAY
        uint32_t et = 0;
        uint64_t n = 0;
        if (!r.read_u32(et) || !r.read_u64(n)) { return false; }
        if (et == 8) {
            for (uint64_t i = 0; i < n; ++i) {
                uint64_t sl = 0;
                if (!r.read_u64(sl) || !r.skip_bytes(sl)) { return false; }
            }
            return true;
        }
        const uint64_t eb = scalar_kv_bytes(et);
        uint64_t nb = 0;
        if (eb == 0 || !mul_u64(eb, n, nb)) { return false; }
        return r.skip_bytes(nb);
    }
    const uint64_t eb = scalar_kv_bytes(kv_type);
    if (eb == 0) { return false; }
    if (key == "general.alignment") {
        uint8_t b[8]{};
        if (!r.read_bytes(b, static_cast<size_t>(eb))) { return false; }
        uint64_t av = 0;
        if (eb == 4) { av = le32(b); }
        else if (eb == 8) { av = le64(b); }
        else if (eb == 2) { av = static_cast<uint64_t>(b[0]) | (static_cast<uint64_t>(b[1]) << 8); }
        else { av = b[0]; }
        if (!is_pow2(av)) { bad_align = true; return false; }
        alignment_out = av;
        return true;
    }
    return r.skip_bytes(eb);
}

struct RawTensor {
    std::string name;
    uint32_t    n_dims = 0;
    int64_t     ne[4]  = {1, 1, 1, 1};
    int32_t     type   = -1;
    uint64_t    rel_off = 0;
    uint64_t    n_elems = 1;
    size_t      type_patch_off = 0;
    size_t      off_patch_off  = 0;
};

} // namespace

LoaderError rewrite_shard_header_if_i2s(
        const platform::FileMapping & mapping,
        uint64_t                      file_size,
        const std::string &           path,
        const LoaderOptions &         options,
        RewriteResult &               out) {
    out = RewriteResult{};
    if (file_size < 24) { return {}; }

    // Pass 1: Quick scan recording nothing; bail immediately with zero copy if no type-36 tensor exists.
    // Record KV+header bytes directly so we only read the header once when I2_S is found (negligible
    // for non-I2_S files only if deferred; wait — skip recording until needed by using seek? No, simply
    // re-reading small headers is only executed when has_i2s == true, so Pass 1 allocates 0 bytes!).
    BufReader r{mapping, file_size, std::min<uint64_t>(file_size, std::max<uint64_t>(options.max_header_bytes, 4096ULL))};
    uint8_t hdr[24]{};
    if (!r.read_bytes(hdr, 24)) { return {}; }
    if (std::memcmp(hdr, "GGUF", 4) != 0) { return {}; }
    const uint32_t ver = le32(hdr + 4);
    if (ver != 2u && ver != 3u) { return {}; }
    const uint64_t n_tensors = le64(hdr + 8);
    const uint64_t n_kv      = le64(hdr + 16);
    if (n_tensors == 0 || n_tensors > options.max_tensors || n_kv > options.max_kv_entries) { return {}; }

    uint64_t alignment = 32;
    bool bad_align = false;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t kt = 0;
        if (!r.read_str(key) || !r.read_u32(kt) || !skip_kv_value(r, kt, key, alignment, bad_align)) {
            return {}; // Let standard libggml-base path emit canonical error diagnostics.
        }
    }
    if (alignment > options.max_alignment) { return {}; }

    const uint64_t ti_start = r.pos;
    bool any_i2s = false;
    std::vector<RawTensor> rts;
    rts.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawTensor rt{};
        if (!r.read_str(rt.name) || !r.read_u32(rt.n_dims) || rt.n_dims == 0 || rt.n_dims > 4) { return {}; }
        for (uint32_t d = 0; d < rt.n_dims; ++d) {
            uint64_t dv = 0;
            if (!r.read_u64(dv) || dv == 0 || dv > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return {}; }
            rt.ne[d] = static_cast<int64_t>(dv);
            if (!mul_u64(rt.n_elems, dv, rt.n_elems)) { return {}; }
        }
        uint32_t raw_t = 0;
        if (!r.read_u32(raw_t) || !r.read_u64(rt.rel_off)) { return {}; }
        rt.type = static_cast<int32_t>(raw_t);
        if (rt.type == bitnet::kGgufTypeI2S) { any_i2s = true; }
        rts.push_back(std::move(rt));
    }
    if (!any_i2s) { return {}; }

    // Validate original data_offset, alignment, ordering, and bounds in the real shard file.
    const uint64_t orig_data_off = pad_up(r.pos, alignment);
    if (orig_data_off > file_size) {
        return make_err(LoaderErrorCode::TruncatedFile, "I2_S GGUF data_offset exceeds file size in '" + path + "'");
    }
    const uint64_t avail_data = file_size - orig_data_off;
    uint64_t min_orig_off = 0;
    std::vector<uint64_t> orig_min_bytes(rts.size(), 0);
    for (size_t i = 0; i < rts.size(); ++i) {
        const auto & rt = rts[i];
        if ((rt.rel_off % alignment) != 0) {
            return make_err(LoaderErrorCode::InvalidTensorOffset,
                "I2_S GGUF tensor '" + rt.name + "' offset not aligned to " + std::to_string(alignment));
        }
        if (rt.rel_off < min_orig_off) {
            return make_err(LoaderErrorCode::InvalidTensorOffset,
                "I2_S GGUF tensor '" + rt.name + "' overlaps previous tensor");
        }
        if (rt.type == bitnet::kGgufTypeI2S) {
            if ((rt.ne[0] % 256) != 0 || (rt.n_elems % 256) != 0 ||
                rt.n_elems > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return make_err(LoaderErrorCode::UnsupportedQuantization,
                    "I2_S tensor '" + rt.name + "' ne[0]=" + std::to_string(rt.ne[0]) +
                    " / n_elems=" + std::to_string(rt.n_elems) + " not divisible by 256 for lossless TQ2_0 conversion");
            }
            const uint64_t need = bitnet::i2s_payload_bytes(static_cast<int64_t>(rt.n_elems));
            const uint64_t slot_end = (i + 1 < rts.size()) ? rts[i + 1].rel_off : avail_data;
            if (need == 0 || rt.rel_off > slot_end || need > slot_end - rt.rel_off ||
                rt.rel_off > avail_data || need > avail_data - rt.rel_off) {
                return make_err(LoaderErrorCode::TruncatedFile,
                    "I2_S tensor '" + rt.name + "' payload truncated in '" + path + "'");
            }
            orig_min_bytes[i] = need;
            uint64_t end = 0;
            if (!add_u64(rt.rel_off, pad_up(need, alignment), end)) {
                return make_err(LoaderErrorCode::IntegerOverflow, "I2_S tensor offset overflow");
            }
            min_orig_off = end;
        } else {
            if (rt.type < 0 || rt.type >= static_cast<int32_t>(GGML_TYPE_COUNT)) {
                return make_err(LoaderErrorCode::UnsupportedQuantization,
                    "unsupported ggml_type " + std::to_string(rt.type) + " on tensor '" + rt.name + "'");
            }
            const auto gt = static_cast<ggml_type>(rt.type);
            const int64_t bs = ggml_blck_size(gt);
            const size_t ts  = ggml_type_size(gt);
            if (bs <= 0 || ts == 0 || (rt.ne[0] % bs) != 0) {
                return make_err(LoaderErrorCode::UnsupportedQuantization,
                    "invalid quant type " + std::to_string(rt.type) + " on tensor '" + rt.name + "'");
            }
            uint64_t rb = 0, nrows = 1, nb = 0;
            if (!mul_u64(static_cast<uint64_t>(rt.ne[0] / bs), static_cast<uint64_t>(ts), rb) ||
                !mul_u64(static_cast<uint64_t>(rt.ne[1]), static_cast<uint64_t>(rt.ne[2]), nrows) ||
                !mul_u64(nrows, static_cast<uint64_t>(rt.ne[3]), nrows) ||
                !mul_u64(rb, nrows, nb) || rt.rel_off > avail_data || nb > avail_data - rt.rel_off) {
                return make_err(LoaderErrorCode::OutOfBoundsLayout,
                    "tensor '" + rt.name + "' out of bounds in I2_S GGUF '" + path + "'");
            }
            orig_min_bytes[i] = nb;
            uint64_t end = 0;
            if (!add_u64(rt.rel_off, pad_up(nb, alignment), end)) {
                return make_err(LoaderErrorCode::IntegerOverflow, "tensor offset overflow");
            }
            min_orig_off = end;
        }
    }

    // Copy original header [0 .. r.pos) verbatim, then patch type 36 -> GGML_TYPE_TQ2_0 and pack
    // synthetic contiguous offsets so unmodified libggml-base validates header consistency cleanly.
    const uint64_t raw_hdr_len = r.pos;
    const uint64_t padded_hdr_len = pad_up(raw_hdr_len, alignment);
    out.patched_header.assign(static_cast<size_t>(padded_hdr_len), 0u);
    uint64_t copied = 0;
    while (copied < raw_hdr_len) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(raw_hdr_len - copied, 1ULL << 20));
        const int64_t got = mapping.pread_exact(out.patched_header.data() + copied, take, copied);
        if (got <= 0) {
            return make_err(LoaderErrorCode::IoError, "failed reading raw header bytes for I2_S rewrite in '" + path + "'");
        }
        copied += static_cast<uint64_t>(got);
    }

    size_t cur = static_cast<size_t>(ti_start);
    uint64_t synth_off = 0;
    out.orig_rel_offsets.reserve(rts.size());
    std::vector<uint8_t> raw_i2s;
    for (size_t i = 0; i < rts.size(); ++i) {
        const auto & rt = rts[i];
        out.orig_rel_offsets.push_back(rt.rel_off);
        const uint64_t name_len = le64(out.patched_header.data() + cur);
        cur += 8u + static_cast<size_t>(name_len);
        const uint32_t nd = le32(out.patched_header.data() + cur);
        cur += 4u + static_cast<size_t>(nd) * 8u;
        const size_t type_off = cur;
        const size_t off_off  = cur + 4u;
        cur += 12u;

        put_le64(out.patched_header.data() + off_off, synth_off);
        uint64_t synth_nb = orig_min_bytes[i];
        if (rt.type == bitnet::kGgufTypeI2S) {
            put_le32(out.patched_header.data() + type_off, static_cast<uint32_t>(GGML_TYPE_TQ2_0));
            const uint64_t need = orig_min_bytes[i];
            raw_i2s.resize(static_cast<size_t>(need));
            uint64_t abs_off = 0;
            if (!add_u64(orig_data_off, rt.rel_off, abs_off)) {
                return make_err(LoaderErrorCode::IntegerOverflow, "I2_S abs offset overflow");
            }
            uint64_t rd = 0;
            while (rd < need) {
                const int64_t got = mapping.pread_exact(raw_i2s.data() + rd, static_cast<size_t>(need - rd), abs_off + rd);
                if (got <= 0) {
                    return make_err(LoaderErrorCode::IoError, "failed reading I2_S tensor '" + rt.name + "'");
                }
                rd += static_cast<uint64_t>(got);
            }
            std::vector<uint8_t> tq2;
            std::string cerr;
            if (!bitnet::convert_i2s_to_tq2_0(raw_i2s.data(), raw_i2s.size(), static_cast<int64_t>(rt.n_elems), tq2, &cerr)) {
                return make_err(LoaderErrorCode::UnsupportedQuantization,
                    "I2_S->TQ2_0 conversion failed for '" + rt.name + "': " + cerr);
            }
            synth_nb = static_cast<uint64_t>(tq2.size());
            out.transcoded_tq2.emplace(rt.name, std::move(tq2));
        }
        uint64_t next_synth = 0;
        if (!add_u64(synth_off, pad_up(synth_nb, alignment), next_synth)) {
            return make_err(LoaderErrorCode::IntegerOverflow, "synthetic header offset overflow");
        }
        synth_off = next_synth;
    }

    out.orig_data_offset = orig_data_off;
    out.has_i2s = true;
    return {};
}

} // namespace zwaan::native::i2s
