// Zwaan BitNet Native I2_S (type 36) & Lossless Ternary->Q8_0 GPU Upload (Z10-Final D-SUB-4g).
// Zero llama.cpp dependencies (reuses libggml-base type traits + exact bit packing).
#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native::bitnet {

// Microsoft bitnet.cpp GGUF tensor type ID for I2_S (collides with removed IQ4_NL_4_4 in ggml-1579b02).
constexpr int32_t kGgufTypeI2S = 36;
constexpr int64_t kI2SBlockSize = 128;

// Byte size of an I2_S tensor payload: n_elements/4 packed 2-bit bytes + 1 trailing float32 scale.
uint64_t i2s_payload_bytes(int64_t n_elements);

// Byte size of a Q8_0 buffer storing n_elements (rounded to 32-elem blocks).
uint64_t q8_0_payload_bytes(int64_t n_elements);

// Encode ternary floats ({-s, 0, +s}) into Microsoft bitnet.cpp I2_S layout (4x2-bit interleaved,
// shift = 6 - 2*l over [0,32,64,96], 0=-1, 1=0, 2=+1, trailing float32 scale).
bool encode_i2s_from_f32(
    const float * src,
    int64_t       n_elements,
    float         scale,
    std::vector<uint8_t> & out_bytes,
    std::string * err_out = nullptr);

// Decode I2_S payload back to float32.
bool decode_i2s_to_f32(
    const uint8_t * src,
    size_t          src_bytes,
    int64_t         n_elements,
    std::vector<float> & out_f32,
    std::string *   err_out = nullptr);

// Losslessly convert I2_S payload to GGML_TYPE_TQ2_0 (CPU execution through pinned ggml-1579b02).
// Requires n_elements % 256 == 0.
bool convert_i2s_to_tq2_0(
    const uint8_t * src,
    size_t          src_bytes,
    int64_t         n_elements,
    std::vector<uint8_t> & out_tq2,
    std::string *   err_out = nullptr);

// Losslessly convert GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0, or I2_S (type 36) to GGML_TYPE_Q8_0
// for GPU execution on unmodified ggml-cuda 1579b02 (which lacks TQ1_0/TQ2_0/I2_S kernels).
// Requires n_elements % 32 == 0 (and % 256 == 0 for TQ1_0/TQ2_0, % 128 == 0 for I2_S).
bool convert_ternary_to_q8_0(
    int32_t         src_type,
    const uint8_t * src,
    size_t          src_bytes,
    int64_t         n_elements,
    std::vector<uint8_t> & out_q8,
    std::string *   err_out = nullptr);

// Exact memory delta helper for estimate_native_memory(): Q8_0 bytes required on GPU for n_elements.
uint64_t estimate_bitnet_gpu_q8_0_bytes(int64_t n_elements);

} // namespace zwaan::native::bitnet
