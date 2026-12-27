// Zwaan LFM3 Hybrid ISWA + ShortConv + Gated Attention Architecture (Z10-Final D-SUB-4b).
// Matches llama.cpp-v240/src/models/lfm3.cpp (causal serving path).
// Zero llama.cpp dependencies (pure libggml + Zwaan RecurrentStateStore / KvCache).
#pragma once

#include "zwaan_arch_desc.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_hybrid_dispatch.h"

#include <string>
#include <vector>

namespace zwaan::native::lfm3 {

ArchValidationResult validate_lfm3_arch(const NativeGgufModel & model, ModelArchDesc & d);

MaterializeResult register_lfm3_weights(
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

bool build_lfm3_graph(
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

} // namespace zwaan::native::lfm3
