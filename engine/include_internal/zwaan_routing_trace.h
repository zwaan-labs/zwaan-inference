#pragma once
// Zwaan Native Opt-In Routing Ring Buffer (Z6.1 Phase A.1).
//
// Zero llama.cpp dependencies. Fixed-capacity, overwrite-oldest ring storing
// ARGETRC v1-compatible top-k expert selections without eval_callback so
// ggml-cuda kernel fusion stays enabled.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

namespace zwaan::native {

constexpr uint32_t kRoutingRingDefaultCap = 4096u;
constexpr uint32_t kRoutingRingMaxCap     = 1048576u;

constexpr uint8_t kRoutingPhasePrefill = 1u;
constexpr uint8_t kRoutingPhaseDecode  = 2u;

#pragma pack(push, 1)
struct RoutingRingEntry {
    uint32_t step           = 0;
    uint16_t layer          = 0;
    uint8_t  k              = 0;
    uint8_t  phase          = 0;
    uint16_t n_tokens_batch = 0;
    uint8_t  backend_kind   = 0; // 0=CPU experts, 1=GPU experts
    uint8_t  flags          = 0;
    int32_t  ids[32]        = {};
};

struct RoutingTraceFileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t endian_magic;
    uint32_t header_bytes;
    uint32_t record_bytes;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t max_k;
    uint32_t flags;
    uint64_t created_unix_s;
    char     model_fingerprint[64];
    uint8_t  reserved[16];
};
#pragma pack(pop)

static_assert(sizeof(RoutingRingEntry) == 140, "RoutingRingEntry must match ARGETRC v1 140-byte record");
static_assert(sizeof(RoutingTraceFileHeader) == 128, "RoutingTraceFileHeader must match ARGETRC v1 128-byte header");

class RoutingRingBuffer {
public:
    RoutingRingBuffer() = default;

    static uint32_t clamp_capacity(uint32_t requested) {
        return std::max<uint32_t>(1u, std::min<uint32_t>(requested, kRoutingRingMaxCap));
    }

    void reserve(uint32_t capacity) {
        const uint32_t c = clamp_capacity(capacity);
        if (buf_.size() == c) { return; }
        buf_.assign(c, RoutingRingEntry{});
        head_    = 0;
        count_   = 0;
        pushed_  = 0;
        dropped_ = 0;
    }

    void release() {
        buf_.clear();
        buf_.shrink_to_fit();
        head_    = 0;
        count_   = 0;
        pushed_  = 0;
        dropped_ = 0;
    }

    void clear() {
        head_    = 0;
        count_   = 0;
        pushed_  = 0;
        dropped_ = 0;
    }

    void push(const RoutingRingEntry & entry) {
        if (buf_.empty()) { return; }
        buf_[head_] = entry;
        head_ = (head_ + 1u) % buf_.size();
        if (count_ == buf_.size()) {
            dropped_++;
        } else {
            count_++;
        }
        pushed_++;
    }

    size_t snapshot(std::vector<RoutingRingEntry> & out) const {
        out.clear();
        if (count_ == 0 || buf_.empty()) { return 0; }
        out.reserve(count_);
        const size_t cap = buf_.size();
        const size_t start = (count_ == cap) ? head_ : 0u;
        for (size_t i = 0; i < count_; ++i) {
            out.push_back(buf_[(start + i) % cap]);
        }
        return out.size();
    }

    size_t drain(std::vector<RoutingRingEntry> & out) {
        const size_t n = snapshot(out);
        head_  = 0;
        count_ = 0;
        return n;
    }

    size_t   capacity() const { return buf_.size(); }
    size_t   size() const { return count_; }
    uint64_t pushed() const { return pushed_; }
    uint64_t dropped() const { return dropped_; }
    uint64_t bytes_allocated() const { return static_cast<uint64_t>(buf_.size()) * sizeof(RoutingRingEntry); }

    bool write_argetrc_v1(
            const std::string & path,
            uint32_t            n_layers,
            uint32_t            n_experts,
            uint32_t            max_k,
            const std::string & model_fingerprint,
            uint32_t            flags = 0) const {
        std::ofstream fb(path, std::ios::binary);
        if (!fb) { return false; }
        RoutingTraceFileHeader hdr{};
        std::memcpy(hdr.magic, "ARGETRC\0", 8);
        hdr.version        = 1u;
        hdr.endian_magic   = 0x01020304u;
        hdr.header_bytes   = sizeof(RoutingTraceFileHeader);
        hdr.record_bytes   = sizeof(RoutingRingEntry);
        hdr.n_layers       = n_layers;
        hdr.n_experts      = n_experts;
        hdr.max_k          = std::min<uint32_t>(max_k, 32u);
        hdr.flags          = flags;
        hdr.created_unix_s = static_cast<uint64_t>(std::time(nullptr));
        std::strncpy(hdr.model_fingerprint, model_fingerprint.c_str(), sizeof(hdr.model_fingerprint) - 1);
        fb.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        std::vector<RoutingRingEntry> entries;
        snapshot(entries);
        if (!entries.empty()) {
            fb.write(reinterpret_cast<const char *>(entries.data()),
                     static_cast<std::streamsize>(entries.size() * sizeof(RoutingRingEntry)));
        }
        return fb.good();
    }

private:
    std::vector<RoutingRingEntry> buf_;
    size_t                        head_    = 0;
    size_t                        count_   = 0;
    uint64_t                      pushed_  = 0;
    uint64_t                      dropped_ = 0;
};

} // namespace zwaan::native
