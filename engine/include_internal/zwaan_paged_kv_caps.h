#pragma once
// Explicit G4 Paged KV Architecture Capability Matrix & Fail-Closed Dispatch Policy (Z7.2a).
// Zero llama.cpp dependencies, zero C ABI surface changes.
//
// Strictly separates:
//   - GGML quant block alignment along head_dim (ne[0]): head_dim % ggml_blck_size == 0,
//     quantized V requires flash_attn=true, F32 forbids flash_attn=true.
//   - Logical token page size (block_size, ne[1] axis, 1..=1024).

#include "zwaan_arch_desc.h"
#include "ggml.h"

#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

enum class PagedKvArchFamily : uint8_t {
    Unsupported     = 0,
    DenseFullAttn   = 1,
    Moe             = 2,
    SwaHetero       = 3,
    HybridRecurrent = 4,
};

const char * paged_kv_arch_family_name(PagedKvArchFamily family);

struct PagedKvCapRequest {
    const ModelArchDesc * arch                        = nullptr;
    ggml_type             type_k                      = GGML_TYPE_F16;
    ggml_type             type_v                      = GGML_TYPE_F16;
    bool                  flash_attn                  = true;
    uint32_t              block_size                  = 16;
    bool                  kv_offload                  = true;
    bool                  has_gpu                     = false;
    int32_t               n_seq_max                   = 1;
    bool                  explicit_paged_request      = true;
    bool                  g3_abi_boundary             = false;
    bool                  enable_mixed_kv_dtype       = true;
    bool                  enable_swa_reclaim          = true;
    bool                  enable_recurrent_tx_backups = true;
};

struct PagedKvCapDecision {
    bool                   allowed                   = false;
    PagedKvArchFamily      family                    = PagedKvArchFamily::Unsupported;
    bool                   all_kv_owners_swa         = false;
    bool                   swa_reclaim_supported     = false;
    bool                   mixed_kv_dtype_supported  = false;
    bool                   requires_joint_recurrent_tx = false;
    bool                   fallback_to_contiguous    = false;
    uint32_t               promoted_mixed_layers     = 0;
    std::vector<ggml_type> eff_type_k;
    std::vector<ggml_type> eff_type_v;
    std::string            reason;
};

PagedKvCapDecision evaluate_paged_kv_capabilities(const PagedKvCapRequest & req);

} // namespace zwaan::native
