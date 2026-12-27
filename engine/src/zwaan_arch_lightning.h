// Zwaan MiniMax-01 / MiniMax-M1 Lightning Attention Hybrid (Z10-Final D-SUB-4c).
// Matches llama.cpp-v240/src/models/minimax-01.cpp using pure libggml ops + host decay inputs
// (zero GGML patch; works on both CPU and CUDA with full RecurrentStateStore rollback/checkpoint).
#pragma once

#include "zwaan_arch_desc.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_hybrid_dispatch.h"

#include <string>
#include <vector>

namespace zwaan::native::lightning {

ArchValidationResult validate_lightning_arch(const NativeGgufModel & model, ModelArchDesc & d);

MaterializeResult register_lightning_weights(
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

void fill_lightning_decay_inputs(
    int64_t         n_head,
    int32_t         n_seq_tokens,
    int32_t         n_seqs,
    const int32_t * positions,
    float *         out_slopes,
    float *         out_q_decay,
    float *         out_k_decay,
    float *         out_diag_decay);

bool build_lightning_graph(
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

} // namespace zwaan::native::lightning
