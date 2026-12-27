#pragma once
// Private internal helpers shared strictly between zwaan_gguf_loader.cpp and zwaan_gguf_kv.cpp.
// Links ONLY against libggml-base (ZERO libllama dependency).

#include "zwaan_gguf_loader.h"
#include "gguf.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native {

struct GgufDeleter {
    void operator()(gguf_context * ctx) const noexcept {
        if (ctx) { gguf_free(ctx); }
    }
};
using UniqueGguf = std::unique_ptr<gguf_context, GgufDeleter>;

struct NativeGgufModel::KvStore {
    UniqueGguf primary;
};

struct NativeGgufModel::TranscodedStore {
    struct AlignedDelete {
        void operator()(uint8_t * p) const noexcept {
            if (p) { ::operator delete[](p, std::align_val_t{64}); }
        }
    };
    struct AlignedBytes {
        std::unique_ptr<uint8_t[], AlignedDelete> ptr;
        size_t size = 0;
        const uint8_t * data() const noexcept { return ptr.get(); }
        static AlignedBytes from_vec(const std::vector<uint8_t> & src) {
            AlignedBytes ab;
            if (!src.empty()) {
                ab.ptr.reset(static_cast<uint8_t *>(::operator new[](src.size(), std::align_val_t{64})));
                std::memcpy(ab.ptr.get(), src.data(), src.size());
                ab.size = src.size();
            }
            return ab;
        }
    };
    std::unordered_map<std::string, AlignedBytes> payloads;
};

namespace detail {

std::optional<std::string>          safe_kv_str(const gguf_context * ctx, const char * key);
std::optional<int64_t>              safe_kv_i64(const gguf_context * ctx, const char * key);
std::optional<uint64_t>             safe_kv_u64(const gguf_context * ctx, const char * key);
std::optional<double>               safe_kv_f64(const gguf_context * ctx, const char * key);
std::optional<bool>                 safe_kv_bool(const gguf_context * ctx, const char * key);
std::optional<std::vector<int64_t>>     safe_kv_i64_array(const gguf_context * ctx, const char * key);
std::optional<std::vector<std::string>> safe_kv_str_array(const gguf_context * ctx, const char * key);
void populate_model_metadata(const gguf_context * gctx, uint32_t split_count, ModelMetadata & m);

} // namespace detail
} // namespace zwaan::native
