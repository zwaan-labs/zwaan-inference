// Zwaan Inkling2 & Inkling2-Loop Architecture (Z10-Final D-SUB-4d / #53 / #55).
// Matches llama.cpp-v240/src/models/inkling2.cpp and inkling2-loop.cpp.
// Zero llama.cpp dependencies (pure libggml + RecurrentStateStore + KvCache).
#pragma once

#include "zwaan_arch_desc.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_hybrid_dispatch.h"

#include <string>
#include <vector>

namespace zwaan::native::inkling {

ArchValidationResult validate_inkling_arch(const NativeGgufModel & model, ModelArchDesc & d);

MaterializeResult register_inkling_weights(
    const NativeGgufModel &          gguf,
    const ModelArchDesc &            arch,
    int64_t                          gpu_layers,
    bool                             offload_output,
    bool                             offload_tok,
    const HybridRegisterFn &         reg,
    ggml_tensor *&                   tok_embd,
    ggml_tensor *&                   tok_norm,
    ggml_tensor *&                   output_norm,
    ggml_tensor *&                   output,
    std::vector<Qwen2LayerWeights> & base_layers,
    Z10fHybridExtraWeights &         extra,
    bool &                           tied_output_out);

bool build_inkling_graph(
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

} // namespace zwaan::native::inkling
