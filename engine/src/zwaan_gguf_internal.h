#pragma once
// Private internal helpers shared strictly across zwaan_gguf_{loader,shards,kv}.cpp.
// Backed by canonical Rust `zwaan-engine-core::gguf` (zero gguf.h / libllama dependency).

#include "zwaan_gguf_loader.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
struct ZwaanEcGgufKv;
void zwaan_ec_gguf_kv_free(ZwaanEcGgufKv * kv);
}

namespace zwaan::native {

struct RustGgufKvDeleter {
    void operator()(ZwaanEcGgufKv * kv) const noexcept {
        if (kv) { zwaan_ec_gguf_kv_free(kv); }
    }
};
using UniqueRustGgufKv = std::unique_ptr<ZwaanEcGgufKv, RustGgufKvDeleter>;

struct NativeGgufModel::KvStore {
    UniqueRustGgufKv primary;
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

void populate_model_metadata(const ZwaanEcGgufKv * kv, uint32_t split_count, ModelMetadata & m);

} // namespace detail
} // namespace zwaan::native
