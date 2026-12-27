// Zwaan Kimi-Linear, Kimi-K3 & Kimi-K3.1 Architecture (Z10-Final D-SUB-4a / #51 / #53).
// Matches llama.cpp-v240/src/models/{kimi-linear,kimi-k3,kimi-k31}.cpp.
// Zero llama.cpp dependencies (pure libggml + RecurrentStateStore + asymmetric MLA KvCache).
#pragma once

#include "zwaan_arch_desc.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_hybrid_dispatch.h"

#include <string>
#include <vector>

namespace zwaan::native::kimi {

ArchValidationResult validate_kimi_arch(const NativeGgufModel & model, ModelArchDesc & d);

MaterializeResult register_kimi_weights(
    const NativeGgufModel &          gguf,
    const ModelArchDesc &            arch,
    int64_t                          gpu_layers,
    bool                             offload_output,
    bool                             offload_tok,
    const HybridRegisterFn &         reg,
    ggml_tensor *&                   tok_embd,
    ggml_tensor *&                   output_norm,
    ggml_tensor *&                   output,
    std::vector<Qwen2LayerWeights> & base_layers,
    Z10fHybridExtraWeights &         extra,
    bool &                           tied_output_out);

bool build_kimi_graph(
    ggml_context *                     ctx,
    ggml_cgraph *                      gf,
    const NativeWeightModel &          model,
    const Z10fHybridExtraWeights &     extra,
    RecurrentStateStore &              recr,
    const std::vector<ggml_tensor *> & k_layers,
    const std::vector<ggml_tensor *> & v_layers,
    int32_t                            n_tokens,
    int32_t                            n_seq_tokens,
    int32_t                            n_seqs,
    int32_t                            n_kv,
    Z10fHybridGraphInputs &            out);

} // namespace zwaan::native::kimi
