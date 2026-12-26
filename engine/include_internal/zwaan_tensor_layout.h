#pragma once
// Zwaan D-10 Layer 3: Hardware-Adaptive Internal Tensor Layout Descriptor (Z10B-40b).
//
// Strictly decoupled from serialization (GGUF / SafeTensors) and quantization semantics.
// Guarantees:
//   - Source model files remain strictly read-only (`source_file_readonly == true`).
//   - Explicit buffer ownership, alignment, byte amplification, and file-backed vs
//     anonymous residency accounting for D-04 11-axis evaluation and D-11 admission.
//   - Zero llama.cpp / GGML header leakage.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace zwaan::native {

enum class TensorLayoutKind : uint8_t {
    CanonicalRowMajor = 0, // unmodified source layout (zero-copy mmap or flat row-major)
    ZwaanQ4_0_8x8_U4,      // Zwaan-owned 8-row interleaved unsigned Q4_0 nibbles (no XOR-8 in hot loop)
    GgmlRepackLegacy,      // interim upstream GGML CPU_REPACK (pre-XORed Q4_0x8; requires pr33386 patch)
    DeviceOpaque,          // GPU backend buffer (opaque driver/runtime layout)
};

inline const char * tensor_layout_kind_name(TensorLayoutKind k) {
    switch (k) {
        case TensorLayoutKind::CanonicalRowMajor: return "canonical_row_major";
        case TensorLayoutKind::ZwaanQ4_0_8x8_U4:  return "zwaan_q4_0_8x8_u4";
        case TensorLayoutKind::GgmlRepackLegacy:  return "ggml_repack_legacy";
        case TensorLayoutKind::DeviceOpaque:      return "device_opaque";
    }
    return "unknown";
}

enum class TensorMemoryBacking : uint8_t {
    FileBackedMmap = 0, // clean reclaimable page-cache view of read-only source file
    HostAnonymous,      // private heap / aligned alloc (counts against non-reclaimable RSS/swap)
    HostPinned,         // DMA-pinned host memory
    DeviceVram,         // discrete GPU VRAM
    UnifiedZeroCopy,    // UMA shared host/device memory
};

inline const char * tensor_memory_backing_name(TensorMemoryBacking b) {
    switch (b) {
        case TensorMemoryBacking::FileBackedMmap:  return "file_backed_mmap";
        case TensorMemoryBacking::HostAnonymous:   return "host_anonymous";
        case TensorMemoryBacking::HostPinned:      return "host_pinned";
        case TensorMemoryBacking::DeviceVram:      return "device_vram";
        case TensorMemoryBacking::UnifiedZeroCopy: return "unified_zero_copy";
    }
    return "unknown";
}

enum class TensorLifetimeKind : uint8_t {
    BorrowedSourceMapping = 0, // valid only while source reader mapping stays open
    OwnedImmutableWeight,      // released deterministically on model teardown
    OwnedTransientScratch,     // reusable workspace / staging buffer
};

struct TensorLayoutDesc {
    std::string            name;
    int32_t                quant_type_id        = -1;
    std::array<int64_t, 4> logical_ne           = {1, 1, 1, 1};
    uint32_t               n_dims               = 0;
    TensorLayoutKind       layout               = TensorLayoutKind::CanonicalRowMajor;
    TensorMemoryBacking    backing              = TensorMemoryBacking::FileBackedMmap;
    TensorLifetimeKind     lifetime             = TensorLifetimeKind::BorrowedSourceMapping;
    size_t                 alignment_bytes      = 32;
    uint64_t               source_nbytes        = 0;
    uint64_t               runtime_nbytes       = 0; // padded/repacked runtime allocation size
    uint32_t               tile_rows            = 1;
    uint32_t               tile_cols            = 1;
    bool                   source_file_readonly = true;
    bool                   reclaimable_clean    = true;
    bool                   lossless_repack      = true;

    double amplification_ratio() const {
        if (source_nbytes == 0) { return 0.0; }
        return static_cast<double>(runtime_nbytes) / static_cast<double>(source_nbytes);
    }
};

// Pure helper constructing canonical zero-copy layout descriptor (1.0x amplification).
inline TensorLayoutDesc make_canonical_layout(
        std::string            name,
        int32_t                quant_type_id,
        uint32_t               n_dims,
        std::array<int64_t, 4> ne,
        uint64_t               source_nbytes,
        bool                   file_backed_mmap,
        size_t                 alignment = 32) {
    TensorLayoutDesc d{};
    d.name                 = std::move(name);
    d.quant_type_id        = quant_type_id;
    d.n_dims               = n_dims;
    d.logical_ne           = ne;
    d.layout               = TensorLayoutKind::CanonicalRowMajor;
    d.backing              = file_backed_mmap ? TensorMemoryBacking::FileBackedMmap
                                              : TensorMemoryBacking::HostAnonymous;
    d.lifetime             = file_backed_mmap ? TensorLifetimeKind::BorrowedSourceMapping
                                              : TensorLifetimeKind::OwnedImmutableWeight;
    d.alignment_bytes      = alignment;
    d.source_nbytes        = source_nbytes;
    d.runtime_nbytes       = source_nbytes;
    d.tile_rows            = 1;
    d.tile_cols            = 1;
    d.source_file_readonly = true;
    d.reclaimable_clean    = file_backed_mmap;
    d.lossless_repack      = true;
    return d;
}

// Pure helper constructing Zwaan-owned Q4_0_8x8 unsigned layout descriptor (D-04).
// Exact 144 B per 8x32 block => 1.0x payload size (aligned up to 64 B cache line).
inline TensorLayoutDesc make_zwaan_q40_8x8_layout(
        std::string            name,
        uint32_t               n_dims,
        std::array<int64_t, 4> ne,
        uint64_t               source_nbytes) {
    const uint64_t padded = (source_nbytes + 63ULL) & ~63ULL;
    TensorLayoutDesc d{};
    d.name                 = std::move(name);
    d.quant_type_id        = 2; // canonical GGML_TYPE_Q4_0 numeric ID
    d.n_dims               = n_dims;
    d.logical_ne           = ne;
    d.layout               = TensorLayoutKind::ZwaanQ4_0_8x8_U4;
    d.backing              = TensorMemoryBacking::HostAnonymous;
    d.lifetime             = TensorLifetimeKind::OwnedImmutableWeight;
    d.alignment_bytes      = 64;
    d.source_nbytes        = source_nbytes;
    d.runtime_nbytes       = padded;
    d.tile_rows            = 8;
    d.tile_cols            = 32;
    d.source_file_readonly = true;
    d.reclaimable_clean    = false;
    d.lossless_repack      = true;
    return d;
}

} // namespace zwaan::native
