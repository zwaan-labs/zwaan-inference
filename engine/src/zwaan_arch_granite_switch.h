#pragma once
// Zwaan GraniteSwitch Native Adapter-Switched Transformer Support.
// Zero llama.cpp dependencies (pure libggml compute ops).
// Grounded in llama.cpp v240 src/models/granite-switch.cpp.

#include "zwaan_w4_dense.h"

namespace zwaan::native::granite_switch {

ArchValidationResult validate_arch(
    const NativeGgufModel & model,
    ModelArchDesc &         d);

MaterializeResult register_weights(
    const NativeGgufModel &          gguf,
    const ModelArchDesc &            arch,
    int64_t                          gpu_layers,
    bool                             offload_output,
    bool                             offload_tok,
    const W4TensorRegistrar &        reg,
    ggml_tensor *&                   tok_embd,
    ggml_tensor *&                   output_norm,
    ggml_tensor *&                   output,
    std::vector<Qwen2LayerWeights> & base_layers,
    Z10fW4Weights &                  w4,
    bool &                           out_tied);

bool build_graph(
    ggml_context *               ctx,
    ggml_cgraph *                gf,
    const NativeWeightModel &    model,
    const Z10fW4RunnerState &    state,
    int32_t                      n_tokens,
    int32_t                      n_kv,
    const std::vector<int32_t> & out_ids,
    Z10fW4GraphHandles &         out_h);

} // namespace zwaan::native::granite_switch
