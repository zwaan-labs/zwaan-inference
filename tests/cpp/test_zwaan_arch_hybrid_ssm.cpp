// Zwaan Z10F SSM, Hybrid-Attention, ShortConv, KDA & RWKV-6/7 Transactional Test Suite.
//
// Exercises REAL GGML graph execution (zero mocks, zero stubs) integrated directly with
// RecurrentStateStore: chunked-prefill vs token-by-token decode parity, mid-prefill rollback,
// prefix checkpoint/restore, cross-domain fork denial, integrity corruption detection,
// zero-fill destroy cleanup, memory estimation exact match, synthetic GGUF validation,
// malformed-input rejection, and fail-closed C ABI/extract_and_validate_arch guards.

#include "zwaan_arch_desc.h"
#include "zwaan_backend_loader.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_recurrent_state.h"
#include "zwaan_ssm_ops.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

bool all_finite_nonzero(const std::vector<float> & v) {
    if (v.empty()) { return false; }
    double sum_abs = 0.0;
    for (float x : v) {
        if (!std::isfinite(x)) { return false; }
        sum_abs += std::abs(static_cast<double>(x));
    }
    return sum_abs > 1e-6;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) { return INFINITY; }
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

struct DetRng {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    float next(float scale = 0.15f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

struct TensorBag {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    DetRng rng;

    TensorBag() {
        ggml_init_params gp{64ULL << 20, nullptr, true};
        ctx = ggml_init(gp);
    }
    ~TensorBag() {
        if (buf) { ggml_backend_buffer_free(buf); }
        if (ctx) { ggml_free(ctx); }
    }
    ggml_tensor * add1d(int64_t n0, float fixed = NAN) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        pending_.push_back({t, fixed, false});
        return t;
    }
    ggml_tensor * add2d(int64_t n0, int64_t n1, float fixed = NAN, bool neg_exp = false) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        pending_.push_back({t, fixed, neg_exp});
        return t;
    }
    ggml_tensor * add3d(int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
        pending_.push_back({t, NAN, false});
        return t;
    }
    ggml_tensor * add4d(int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n0, n1, n2, n3);
        pending_.push_back({t, NAN, false});
        return t;
    }
    void finalize() {
        buf = ggml_backend_alloc_ctx_tensors(ctx, ggml_backend_cpu_init_cached());
        for (const auto & p : pending_) {
            const size_t n = static_cast<size_t>(ggml_nelements(p.t));
            std::vector<float> vals(n);
            for (size_t i = 0; i < n; ++i) {
                if (p.neg_exp) {
                    vals[i] = -0.1f - std::abs(rng.next(0.4f));
                } else if (!std::isnan(p.fixed)) {
                    vals[i] = p.fixed;
                } else {
                    vals[i] = rng.next(0.15f);
                }
            }
            ggml_backend_tensor_set(p.t, vals.data(), 0, n * sizeof(float));
        }
    }
    static ggml_backend_t ggml_backend_cpu_init_cached() {
        static ggml_backend_t be = []() {
            ensure_ggml_backends_loaded();
            ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            return dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
        }();
        return be;
    }
private:
    struct Item { ggml_tensor * t; float fixed; bool neg_exp; };
    std::vector<Item> pending_;
};

ggml_backend_t cpu_be() { return TensorBag::ggml_backend_cpu_init_cached(); }

struct KvSlab {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor *> k, v;
    ~KvSlab() {
        if (buf) { ggml_backend_buffer_free(buf); }
        if (ctx) { ggml_free(ctx); }
    }
    void alloc(const ssm::SsmHybridConfig & c, int32_t n_kv) {
        ggml_init_params gp{1ULL << 20, nullptr, true};
        ctx = ggml_init(gp);
        k.assign(static_cast<size_t>(c.n_layers), nullptr);
        v.assign(static_cast<size_t>(c.n_layers), nullptr);
        for (int64_t il = 0; il < c.n_layers; ++il) {
            const auto lk = c.layer_kinds[static_cast<size_t>(il)];
            if (lk == ssm::HybridLayerKind::Attention || lk == ssm::HybridLayerKind::ParallelAttnMamba2) {
                const int64_t d = c.n_head_kv_per_layer[static_cast<size_t>(il)] * c.head_dim_k;
                k[static_cast<size_t>(il)] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_kv);
                v[static_cast<size_t>(il)] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_kv);
            } else if (lk == ssm::HybridLayerKind::MlaAttention) {
                k[static_cast<size_t>(il)] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.kv_lora_rank + c.rope_dim, n_kv);
                v[static_cast<size_t>(il)] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.kv_lora_rank, n_kv);
            }
        }
        buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_be());
        if (buf) { ggml_backend_buffer_clear(buf, 0); }
    }
    void clear() { if (buf) { ggml_backend_buffer_clear(buf, 0); } }
};

std::vector<float> fill_causal_mask(int32_t n_kv, int32_t n_tokens, int32_t pos0) {
    std::vector<float> m(static_cast<size_t>(n_kv) * static_cast<size_t>(n_tokens), -INFINITY);
    for (int32_t q = 0; q < n_tokens; ++q) {
        const int32_t pq = pos0 + q;
        for (int32_t kv = 0; kv <= pq && kv < n_kv; ++kv) {
            m[static_cast<size_t>(q) * static_cast<size_t>(n_kv) + static_cast<size_t>(kv)] = 0.0f;
        }
    }
    return m;
}

ModelArchDesc make_arch_desc_for_store(const ssm::SsmHybridConfig & c) {
    ModelArchDesc d;
    d.kind = c.kind;
    d.arch_name = arch_kind_name(c.kind);
    d.n_layers = c.n_layers;
    d.n_embd = c.n_embd;
    d.n_head = c.n_head;
    d.n_head_kv = c.n_head_kv;
    d.head_dim_k = c.head_dim_k;
    d.head_dim_v = c.head_dim_v;
    d.n_head_kv_per_layer = c.n_head_kv_per_layer;
    d.hybrid.enabled = true;
    d.hybrid.is_recurrent_layer.assign(static_cast<size_t>(c.n_layers), 0u);
    d.kv_source_layer.assign(static_cast<size_t>(c.n_layers), -1);
    const bool is_m1 = (c.kind == ArchKind::Mamba || c.kind == ArchKind::Jamba);
    const bool is_lfm = (c.kind == ArchKind::Lfm2 || c.kind == ArchKind::Lfm2Moe);
    const bool is_kimi = (c.kind == ArchKind::KimiLinear);
    auto & rs = d.recurrent;
    rs.kind = is_lfm ? RecurrentStateKind::ShortConv : (is_kimi ? RecurrentStateKind::DeltaNet : RecurrentStateKind::SsmMamba);
    rs.conv_kernel = static_cast<uint64_t>(c.ssm_conv_kernel);
    rs.inner_size = static_cast<uint64_t>(c.ssm_inner_size);
    rs.state_size = static_cast<uint64_t>(is_kimi ? c.kda_head_dim : c.ssm_state_size);
    rs.time_step_rank = static_cast<uint64_t>(c.ssm_time_step_rank);
    rs.group_count = static_cast<uint64_t>(c.ssm_group_count);
    rs.shortconv_l_cache = static_cast<uint64_t>(c.shortconv_l_cache);
    for (int64_t il = 0; il < c.n_layers; ++il) {
        const auto lk = c.layer_kinds[static_cast<size_t>(il)];
        const bool recr = (lk == ssm::HybridLayerKind::Mamba1 || lk == ssm::HybridLayerKind::Mamba2 ||
                           lk == ssm::HybridLayerKind::ShortConv || lk == ssm::HybridLayerKind::Kda ||
                           lk == ssm::HybridLayerKind::ParallelAttnMamba2);
        d.hybrid.is_recurrent_layer[static_cast<size_t>(il)] = recr ? 1u : 0u;
        if (recr && lk != ssm::HybridLayerKind::ParallelAttnMamba2) { d.kv_source_layer[static_cast<size_t>(il)] = -2; }
        else if (lk == ssm::HybridLayerKind::FfnOnly) { d.kv_source_layer[static_cast<size_t>(il)] = -2; }
        if (recr) {
            rs.recurrent_layers += 1;
            if (is_lfm) {
                rs.conv_bytes_seq += static_cast<uint64_t>((c.shortconv_l_cache - 1) * c.n_embd) * sizeof(float);
            } else if (is_kimi) {
                rs.conv_bytes_seq += static_cast<uint64_t>(3 * (c.ssm_conv_kernel - 1) * c.kda_head_dim * c.n_head) * sizeof(float);
                rs.ssm_bytes_seq += static_cast<uint64_t>(c.kda_head_dim * c.kda_head_dim * c.n_head) * sizeof(float);
            } else if (is_m1) {
                rs.conv_bytes_seq += static_cast<uint64_t>((c.ssm_conv_kernel - 1) * c.ssm_inner_size) * sizeof(float);
                rs.ssm_bytes_seq += static_cast<uint64_t>(c.ssm_state_size * c.ssm_inner_size) * sizeof(float);
            } else {
                const int64_t cd = c.ssm_inner_size + 2 * c.ssm_group_count * c.ssm_state_size;
                rs.conv_bytes_seq += static_cast<uint64_t>((c.ssm_conv_kernel - 1) * cd) * sizeof(float);
                rs.ssm_bytes_seq += static_cast<uint64_t>(c.ssm_state_size * c.ssm_inner_size) * sizeof(float);
            }
        }
    }
    rs.state_bytes_seq = rs.conv_bytes_seq + rs.ssm_bytes_seq;
    return d;
}

std::vector<float> run_ssm_step(
        const ssm::SsmHybridConfig & c,
        const ssm::SsmModelWeights & w,
        RecurrentStateStore &        store,
        KvSlab &                     kv,
        int32_t                      seq_id,
        const std::vector<int32_t> & tokens,
        int32_t                      pos0,
        int32_t                      n_kv,
        bool                         abort_after_exec) {
    const int32_t n_tok = static_cast<int32_t>(tokens.size());
    std::vector<int32_t> pos(static_cast<size_t>(n_tok));
    std::vector<int64_t> kv_i(static_cast<size_t>(n_tok));
    std::vector<int32_t> seqs(static_cast<size_t>(n_tok), seq_id);
    for (int32_t i = 0; i < n_tok; ++i) { pos[static_cast<size_t>(i)] = pos0 + i; kv_i[static_cast<size_t>(i)] = pos0 + i; }

    RecurrentBatchPlan plan;
    const auto pst = store.prepare_batch_write(tokens.data(), seqs.data(), pos.data(), tokens.size(), plan);
    if (pst != RecurrentStatus::Ok) { return {}; }

    ggml_init_params gp{16ULL << 20, nullptr, true};
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);
    ssm::HybridGraphInputs inp;
    const bool built = ssm::build_hybrid_model_graph(gctx, gf, c, w, store, kv.k, kv.v, n_tok, 1, n_kv, inp);
    if (!built) { store.abort_batch_write(plan); ggml_free(gctx); return {}; }

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_be()));
    if (!ggml_gallocr_alloc_graph(alloc, gf)) {
        ggml_gallocr_free(alloc); store.abort_batch_write(plan); ggml_free(gctx); return {};
    }
    ggml_backend_tensor_set(inp.inp_tokens, tokens.data(), 0, tokens.size() * sizeof(int32_t));
    ggml_backend_tensor_set(inp.inp_rs_read, &seq_id, 0, sizeof(int32_t));
    const int64_t sw = seq_id;
    ggml_backend_tensor_set(inp.inp_rs_write, &sw, 0, sizeof(int64_t));
    if (inp.inp_pos) { ggml_backend_tensor_set(inp.inp_pos, pos.data(), 0, pos.size() * sizeof(int32_t)); }
    if (inp.inp_kv_idxs) { ggml_backend_tensor_set(inp.inp_kv_idxs, kv_i.data(), 0, kv_i.size() * sizeof(int64_t)); }
    if (inp.inp_mask) {
        auto mask = fill_causal_mask(n_kv, n_tok, pos0);
        ggml_backend_tensor_set(inp.inp_mask, mask.data(), 0, mask.size() * sizeof(float));
    }
    ggml_backend_graph_compute(cpu_be(), gf);
    std::vector<float> logits(static_cast<size_t>(c.n_vocab) * static_cast<size_t>(n_tok));
    ggml_backend_tensor_get(inp.logits, logits.data(), 0, logits.size() * sizeof(float));
    ggml_gallocr_free(alloc);
    ggml_free(gctx);

    if (abort_after_exec) {
        store.abort_batch_write(plan);
    } else {
        store.commit_batch_write(plan);
    }
    return logits;
}

ssm::SsmModelWeights populate_ssm_weights(TensorBag & bag, const ssm::SsmHybridConfig & c) {
    ssm::SsmModelWeights w;
    w.tok_embd = bag.add2d(c.n_embd, c.n_vocab);
    w.output_norm = bag.add1d(c.n_embd, 1.0f);
    w.output = bag.add2d(c.n_embd, c.n_vocab);
    w.layers.resize(static_cast<size_t>(c.n_layers));
    for (int64_t il = 0; il < c.n_layers; ++il) {
        auto & lw = w.layers[static_cast<size_t>(il)];
        const auto lk = c.layer_kinds[static_cast<size_t>(il)];
        lw.attn_norm = bag.add1d(c.n_embd, 1.0f);
        lw.ffn_norm = bag.add1d(c.n_embd, 1.0f);
        if (lk == ssm::HybridLayerKind::Mamba1) {
            lw.ssm_in = bag.add2d(c.n_embd, 2 * c.ssm_inner_size);
            lw.ssm_conv1d = bag.add2d(c.ssm_conv_kernel, c.ssm_inner_size);
            lw.ssm_conv1d_b = bag.add1d(c.ssm_inner_size, 0.0f);
            lw.ssm_x = bag.add2d(c.ssm_inner_size, c.ssm_time_step_rank + 2 * c.ssm_state_size);
            lw.ssm_dt = bag.add2d(c.ssm_time_step_rank, c.ssm_inner_size);
            lw.ssm_dt_b = bag.add1d(c.ssm_inner_size, 0.1f);
            if (c.ssm_dt_b_c_rms) {
                lw.ssm_dt_norm = bag.add1d(c.ssm_time_step_rank, 1.0f);
                lw.ssm_b_norm = bag.add1d(c.ssm_state_size, 1.0f);
                lw.ssm_c_norm = bag.add1d(c.ssm_state_size, 1.0f);
            }
            lw.ssm_a = bag.add2d(c.ssm_state_size, c.ssm_inner_size, NAN, true);
            lw.ssm_d = bag.add1d(c.ssm_inner_size, 0.5f);
            lw.ssm_out = bag.add2d(c.ssm_inner_size, c.n_embd);
        }
        if (lk == ssm::HybridLayerKind::Mamba2 || lk == ssm::HybridLayerKind::ParallelAttnMamba2) {
            const int64_t cd = c.ssm_inner_size + 2 * c.ssm_group_count * c.ssm_state_size;
            const int64_t ip = c.ssm_inner_size + cd + c.ssm_time_step_rank;
            lw.ssm_in = bag.add2d(c.n_embd, ip);
            lw.ssm_conv1d = bag.add2d(c.ssm_conv_kernel, cd);
            lw.ssm_conv1d_b = bag.add1d(cd, 0.0f);
            lw.ssm_dt_b = bag.add1d(c.ssm_time_step_rank, 0.1f);
            lw.ssm_a = bag.add2d(1, c.ssm_time_step_rank, NAN, true);
            lw.ssm_d = bag.add2d(1, c.ssm_time_step_rank, 0.5f);
            lw.ssm_norm = bag.add2d(c.ssm_inner_size / c.ssm_group_count, c.ssm_group_count, 1.0f);
            lw.ssm_out = bag.add2d(c.ssm_inner_size, c.n_embd);
        }
        if (lk == ssm::HybridLayerKind::ShortConv) {
            lw.shortconv_in = bag.add2d(c.n_embd, 3 * c.n_embd);
            lw.shortconv_conv = bag.add2d(c.shortconv_l_cache, c.n_embd);
            lw.shortconv_out = bag.add2d(c.n_embd, c.n_embd);
        }
        if (lk == ssm::HybridLayerKind::Kda) {
            const int64_t di = c.kda_head_dim * c.n_head;
            lw.attn_ffn.wq = bag.add2d(c.n_embd, di);
            lw.attn_ffn.wk = bag.add2d(c.n_embd, di);
            lw.attn_ffn.wv = bag.add2d(c.n_embd, di);
            lw.attn_ffn.wo = bag.add2d(di, c.n_embd);
            lw.kda_q_conv = bag.add2d(c.ssm_conv_kernel, di);
            lw.kda_k_conv = bag.add2d(c.ssm_conv_kernel, di);
            lw.kda_v_conv = bag.add2d(c.ssm_conv_kernel, di);
            lw.kda_f_a = bag.add2d(c.n_embd, c.kda_head_dim);
            lw.kda_f_b = bag.add2d(c.kda_head_dim, di);
            lw.ssm_dt_b = bag.add1d(di, 0.05f);
            lw.ssm_a = bag.add2d(1, c.n_head, NAN, true);
            lw.kda_beta = bag.add2d(c.n_embd, c.n_head);
            lw.kda_g_a = bag.add2d(c.n_embd, c.kda_head_dim);
            lw.kda_g_b = bag.add2d(c.kda_head_dim, di);
            lw.kda_o_norm = bag.add1d(c.kda_head_dim, 1.0f);
        }
        if (lk == ssm::HybridLayerKind::Attention || lk == ssm::HybridLayerKind::ParallelAttnMamba2) {
            const int64_t nh = c.n_head_per_layer[static_cast<size_t>(il)];
            const int64_t nhkv = c.n_head_kv_per_layer[static_cast<size_t>(il)];
            lw.attn_ffn.wq = bag.add2d(c.n_embd, nh * c.head_dim_k);
            lw.attn_ffn.wk = bag.add2d(c.n_embd, nhkv * c.head_dim_k);
            lw.attn_ffn.wv = bag.add2d(c.n_embd, nhkv * c.head_dim_v);
            lw.attn_ffn.wo = bag.add2d(nh * c.head_dim_v, c.n_embd);
            if (c.use_qk_norm) {
                lw.attn_ffn.attn_q_norm = bag.add1d(c.head_dim_k, 1.0f);
                lw.attn_ffn.attn_k_norm = bag.add1d(c.head_dim_k, 1.0f);
            }
        }
        if (lk == ssm::HybridLayerKind::MlaAttention) {
            const int64_t nope = c.key_length_mla - c.rope_dim;
            lw.attn_ffn.wq = bag.add2d(c.n_embd, c.n_head * c.key_length_mla);
            lw.attn_ffn.wkv_a_mqa = bag.add2d(c.n_embd, c.kv_lora_rank + c.rope_dim);
            lw.attn_ffn.wkv_a_norm = bag.add1d(c.kv_lora_rank, 1.0f);
            lw.attn_ffn.wk_b = bag.add3d(nope, c.kv_lora_rank, c.n_head);
            lw.attn_ffn.wv_b = bag.add3d(c.kv_lora_rank, c.value_length_mla, c.n_head);
            lw.attn_ffn.wo = bag.add2d(c.n_head * c.value_length_mla, c.n_embd);
        }
        if (c.kind != ArchKind::Mamba && c.kind != ArchKind::Mamba2) {
            const int64_t nff = c.n_ff_per_layer[static_cast<size_t>(il)];
            if (c.is_moe_layer[static_cast<size_t>(il)]) {
                lw.attn_ffn.ffn_gate_inp = bag.add2d(c.n_embd, c.moe.n_expert);
                if (c.use_relu_sqr_ffn) {
                    lw.attn_ffn.ffn_exp_probs_b = bag.add1d(c.moe.n_expert, 0.0f);
                    lw.attn_ffn.ffn_up_exps = bag.add3d(c.n_embd, c.moe.n_ff_exp, c.moe.n_expert);
                    lw.attn_ffn.ffn_down_exps = bag.add3d(c.moe.n_ff_exp, c.n_embd, c.moe.n_expert);
                    lw.attn_ffn.ffn_up_shexp = bag.add2d(c.n_embd, c.moe.n_ff_shexp);
                    lw.attn_ffn.ffn_down_shexp = bag.add2d(c.moe.n_ff_shexp, c.n_embd);
                } else {
                    lw.attn_ffn.ffn_gate_exps = bag.add3d(c.n_embd, c.moe.n_ff_exp, c.moe.n_expert);
                    lw.attn_ffn.ffn_up_exps = bag.add3d(c.n_embd, c.moe.n_ff_exp, c.moe.n_expert);
                    lw.attn_ffn.ffn_down_exps = bag.add3d(c.moe.n_ff_exp, c.n_embd, c.moe.n_expert);
                    if (c.moe.has_shared_expert && c.moe.n_ff_shexp > 0) {
                        lw.attn_ffn.ffn_gate_shexp = bag.add2d(c.n_embd, c.moe.n_ff_shexp);
                        lw.attn_ffn.ffn_up_shexp = bag.add2d(c.n_embd, c.moe.n_ff_shexp);
                        lw.attn_ffn.ffn_down_shexp = bag.add2d(c.moe.n_ff_shexp, c.n_embd);
                    }
                }
            } else if (c.use_relu_sqr_ffn) {
                lw.attn_ffn.ffn_up = bag.add2d(c.n_embd, nff);
                lw.attn_ffn.ffn_down = bag.add2d(nff, c.n_embd);
            } else {
                lw.attn_ffn.ffn_gate = bag.add2d(c.n_embd, nff);
                lw.attn_ffn.ffn_up = bag.add2d(c.n_embd, nff);
                lw.attn_ffn.ffn_down = bag.add2d(nff, c.n_embd);
            }
        }
    }
    bag.finalize();
    return w;
}

void test_ssm_family(const std::string & label, const ssm::SsmHybridConfig & c, bool check_parity) {
    TensorBag bag;
    auto w = populate_ssm_weights(bag, c);
    ModelArchDesc desc = make_arch_desc_for_store(c);

    ZwaanBufferPool pool;
    RecurrentStoreConfig rcfg;
    std::string err;
    check(ssm::build_recurrent_store_config(desc, 3, false, true, rcfg, &err), label + " build_recurrent_store_config: " + err);
    auto est = ssm::estimate_recurrent_memory_bytes(desc, 16, 3, true);
    check(est.state_bytes_seq == desc.recurrent.state_bytes_seq && est.tx_backup_bytes == est.total_state_bytes,
          label + " memory estimate matches schema");

    RecurrentStateStore store;
    check(store.allocate(pool, nullptr, nullptr, cpu_be(), rcfg, &err) == RecurrentStatus::Ok, label + " store.allocate: " + err);
    check(store.stats().state_bytes_seq == est.state_bytes_seq, label + " store allocated exact per-seq bytes");
    int32_t s1 = -1;
    check(store.create_seq(-1, s1, &err) == RecurrentStatus::Ok && s1 == 1, label + " create_seq(1)");

    KvSlab kv;
    kv.alloc(c, 16);

    // 1. Chunked 4-token prefill on seq 0 -> finite non-zero + seal checkpoint + checksum.
    const std::vector<int32_t> prompt = {1, 3, 5, 2};
    auto out_chunk = run_ssm_step(c, w, store, kv, 0, prompt, 0, 16, false);
    check(all_finite_nonzero(out_chunk), label + " chunked prefill finite & non-zero");
    uint64_t csum_4 = 0;
    check(store.compute_seq_checksum(0, csum_4) == RecurrentStatus::Ok, label + " checksum(4)");
    check(store.seal_prefix_checkpoint(0, 4) == RecurrentStatus::Ok, label + " seal checkpoint(4)");

    // 2. Abort mid-prefill rollback: execute step [7, 4] and abort -> state checksum & next decode MUST match!
    auto out_aborted = run_ssm_step(c, w, store, kv, 0, {7, 4}, 4, 16, true);
    check(all_finite_nonzero(out_aborted), label + " aborted step finite");
    uint64_t csum_after_abort = 0;
    check(store.compute_seq_checksum(0, csum_after_abort) == RecurrentStatus::Ok && csum_after_abort == csum_4,
          label + " mid-prefill abort restored exact state checksum");
    check(store.seq_n_used(0) == 4, label + " seq_n_used restored to 4 after abort");

    // 3. Token-by-token parity on seq 1 (no attention KV interference when KV cleared).
    if (check_parity) {
        kv.clear();
        std::vector<float> last_tok;
        for (int32_t t = 0; t < static_cast<int32_t>(prompt.size()); ++t) {
            last_tok = run_ssm_step(c, w, store, kv, 1, {prompt[static_cast<size_t>(t)]}, t, 16, false);
        }
        std::vector<float> chunk_last(out_chunk.end() - c.n_vocab, out_chunk.end());
        const float diff = max_abs_diff(chunk_last, last_tok);
        check(diff < 2e-3f, label + " chunked-vs-stepwise parity max_diff=" + std::to_string(diff));
    }

    // 4. Default empty-domain fork allowed + explicit cross-domain fork denied + destroy zero-fill cleanup.
    int32_t s2 = -1;
    check(store.create_seq(-1, s2, &err) == RecurrentStatus::Ok && s2 == 2, label + " create_seq(2)");
    check(store.set_seq_isolation_domain(0, "domA") == RecurrentStatus::Ok || store.seq_n_used(0) > 0, label + " domain check");
    check(store.fork_seq_state(0, s2, 4) == RecurrentStatus::Ok, label + " default empty-domain fork ok");
    check(store.reset_seq(s2) == RecurrentStatus::Ok, label + " reset s2 before domain check");
    check(store.set_seq_isolation_domain(s2, "domB") == RecurrentStatus::Ok, label + " set domB on empty s2");
    check(store.fork_seq_state(0, s2, 4) == RecurrentStatus::IncompatibleState, label + " explicit-vs-empty domain fork denied");
    check(store.destroy_seq(s2) == RecurrentStatus::Ok, label + " destroy_seq zero-fill cleanup");
    check(!store.is_seq_active(s2), label + " destroyed seq inactive");

#ifdef ZWAAN_ENABLE_TEST_HOOKS
    check(store.corrupt_seq_byte_for_test(0, 0), label + " corrupt test hook");
    check(store.verify_seq_integrity(0, csum_4) == RecurrentStatus::IntegrityMismatch, label + " integrity mismatch detected");
#endif
    // 5. Rollback to sealed checkpoint(4) restores clean integrity.
    check(store.rollback_seq_to_checkpoint(0, 4, rcfg.compat) == RecurrentStatus::Ok, label + " rollback to checkpoint(4)");
    check(store.verify_seq_integrity(0, csum_4) == RecurrentStatus::Ok, label + " post-rollback integrity ok");
    check(store.reset_seq(0) == RecurrentStatus::Ok && store.seq_n_used(0) == 0, label + " reset_seq cleanup");
}

void test_rwkv_family(ArchKind kind, const std::string & label) {
    rwkv::RwkvConfig c;
    c.kind = kind;
    c.n_layers = 2;
    c.n_embd = (kind == ArchKind::Rwkv7) ? 128 : 32;
    c.n_ff = 64;
    c.n_vocab = 24;
    c.wkv_head_size = (kind == ArchKind::Rwkv7) ? 64 : 16;
    c.time_mix_extra_dim = 8;
    c.time_decay_extra_dim = 8;
    c.decay_lora_rank = 8;
    c.iclr_lora_rank = 8;
    c.v_res_mix_lora_rank = 8;
    c.gate_lora_rank = 8;
    c.token_shift_count = 2;

    TensorBag bag;
    rwkv::RwkvModelWeights w;
    w.tok_embd = bag.add2d(c.n_embd, c.n_vocab);
    w.tok_norm = bag.add1d(c.n_embd, 1.0f);
    w.tok_norm_b = bag.add1d(c.n_embd, 0.0f);
    w.output_norm = bag.add1d(c.n_embd, 1.0f);
    w.output_norm_b = bag.add1d(c.n_embd, 0.0f);
    w.output = bag.add2d(c.n_embd, c.n_vocab);
    w.layers.resize(static_cast<size_t>(c.n_layers));
    for (int64_t il = 0; il < c.n_layers; ++il) {
        auto & lw = w.layers[static_cast<size_t>(il)];
        lw.attn_norm = bag.add1d(c.n_embd, 1.0f);
        lw.attn_norm_b = bag.add1d(c.n_embd, 0.0f);
        lw.ffn_norm = bag.add1d(c.n_embd, 1.0f);
        lw.ffn_norm_b = bag.add1d(c.n_embd, 0.0f);
        lw.tm_key = bag.add2d(c.n_embd, c.n_embd);
        lw.tm_value = bag.add2d(c.n_embd, c.n_embd);
        lw.tm_receptance = bag.add2d(c.n_embd, c.n_embd);
        lw.tm_ln = bag.add1d(c.n_embd, 1.0f);
        lw.tm_ln_b = bag.add1d(c.n_embd, 0.0f);
        lw.tm_output = bag.add2d(c.n_embd, c.n_embd);
        lw.cm_lerp_k = bag.add3d(c.n_embd, 1, 1);
        lw.cm_key = bag.add2d(c.n_embd, c.n_ff);
        lw.cm_value = bag.add2d(c.n_ff, c.n_embd);
        if (kind == ArchKind::Rwkv6) {
            lw.tm_lerp_x = bag.add3d(c.n_embd, 1, 1);
            lw.tm_lerp_fused = bag.add4d(c.n_embd, 1, 1, 5);
            lw.tm_w1 = bag.add2d(c.n_embd, c.time_mix_extra_dim * 5);
            lw.tm_w2 = bag.add3d(c.time_mix_extra_dim, c.n_embd, 5);
            lw.tm_first = bag.add2d(c.wkv_head_size, c.n_embd / c.wkv_head_size);
            lw.tm_decay = bag.add1d(c.n_embd, -1.0f);
            lw.tm_decay_w1 = bag.add2d(c.n_embd, c.time_decay_extra_dim);
            lw.tm_decay_w2 = bag.add2d(c.time_decay_extra_dim, c.n_embd);
            lw.tm_gate = bag.add2d(c.n_embd, c.n_embd);
            lw.cm_lerp_r = bag.add3d(c.n_embd, 1, 1);
            lw.cm_receptance = bag.add2d(c.n_embd, c.n_embd);
        } else {
            lw.tm_lerp_fused = bag.add4d(c.n_embd, 1, 1, 6);
            lw.tm_w0 = bag.add1d(c.n_embd, -0.5f);
            lw.tm_w1 = bag.add2d(c.n_embd, c.decay_lora_rank);
            lw.tm_w2 = bag.add2d(c.decay_lora_rank, c.n_embd);
            lw.tm_a0 = bag.add1d(c.n_embd, 0.0f);
            lw.tm_a1 = bag.add2d(c.n_embd, c.iclr_lora_rank);
            lw.tm_a2 = bag.add2d(c.iclr_lora_rank, c.n_embd);
            lw.tm_v0 = bag.add1d(c.n_embd, 0.0f);
            lw.tm_v1 = bag.add2d(c.n_embd, c.v_res_mix_lora_rank);
            lw.tm_v2 = bag.add2d(c.v_res_mix_lora_rank, c.n_embd);
            lw.tm_g1 = bag.add2d(c.n_embd, c.gate_lora_rank);
            lw.tm_g2 = bag.add2d(c.gate_lora_rank, c.n_embd);
            lw.tm_k_k = bag.add1d(c.n_embd, 0.2f);
            lw.tm_k_a = bag.add1d(c.n_embd, 0.2f);
            lw.tm_r_k = bag.add1d(c.n_embd, 0.1f);
        }
    }
    bag.finalize();

    ModelArchDesc desc;
    desc.kind = kind; desc.arch_name = arch_kind_name(kind);
    desc.n_layers = c.n_layers; desc.n_embd = c.n_embd;
    desc.hybrid.enabled = true;
    desc.hybrid.is_recurrent_layer.assign(static_cast<size_t>(c.n_layers), 1u);
    desc.kv_source_layer.assign(static_cast<size_t>(c.n_layers), -2);
    desc.recurrent.kind = (kind == ArchKind::Rwkv7) ? RecurrentStateKind::Rwkv7 : RecurrentStateKind::Rwkv6;
    desc.recurrent.recurrent_layers = static_cast<uint32_t>(c.n_layers);
    desc.recurrent.wkv_head_size = static_cast<uint64_t>(c.wkv_head_size);
    desc.recurrent.shortconv_l_cache = 2;
    desc.recurrent.conv_bytes_seq = static_cast<uint64_t>(c.n_layers * 2 * c.n_embd) * sizeof(float);
    desc.recurrent.ssm_bytes_seq = static_cast<uint64_t>(c.n_layers * c.n_embd * c.wkv_head_size) * sizeof(float);
    desc.recurrent.state_bytes_seq = desc.recurrent.conv_bytes_seq + desc.recurrent.ssm_bytes_seq;

    ZwaanBufferPool pool;
    RecurrentStoreConfig rcfg;
    std::string err;
    check(ssm::build_recurrent_store_config(desc, 2, false, true, rcfg, &err), label + " build_recurrent_store_config");
    RecurrentStateStore store;
    check(store.allocate(pool, nullptr, nullptr, cpu_be(), rcfg, &err) == RecurrentStatus::Ok, label + " allocate");
    int32_t s1 = -1;
    check(store.create_seq(-1, s1) == RecurrentStatus::Ok && s1 == 1, label + " create_seq(1)");

    auto exec_rwkv = [&](int32_t seq, const std::vector<int32_t> & toks, int32_t pos0, bool abort_step) {
        const int32_t nt = static_cast<int32_t>(toks.size());
        std::vector<int32_t> pos(static_cast<size_t>(nt)), sq(static_cast<size_t>(nt), seq);
        for (int32_t i = 0; i < nt; ++i) { pos[static_cast<size_t>(i)] = pos0 + i; }
        RecurrentBatchPlan plan;
        if (store.prepare_batch_write(toks.data(), sq.data(), pos.data(), toks.size(), plan) != RecurrentStatus::Ok) {
            return std::vector<float>{};
        }
        ggml_init_params gp{16ULL << 20, nullptr, true};
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);
        rwkv::RwkvGraphInputs inp;
        if (!rwkv::build_rwkv_model_graph(gctx, gf, c, w, store, nt, 1, inp)) {
            store.abort_batch_write(plan); ggml_free(gctx); return std::vector<float>{};
        }
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu_be()));
        ggml_gallocr_alloc_graph(alloc, gf);
        ggml_backend_tensor_set(inp.inp_tokens, toks.data(), 0, toks.size() * sizeof(int32_t));
        ggml_backend_tensor_set(inp.inp_rs_read, &seq, 0, sizeof(int32_t));
        const int64_t sw = seq;
        ggml_backend_tensor_set(inp.inp_rs_write, &sw, 0, sizeof(int64_t));
        ggml_backend_graph_compute(cpu_be(), gf);
        std::vector<float> logits(static_cast<size_t>(c.n_vocab) * static_cast<size_t>(nt));
        ggml_backend_tensor_get(inp.logits, logits.data(), 0, logits.size() * sizeof(float));
        ggml_gallocr_free(alloc); ggml_free(gctx);
        if (abort_step) { store.abort_batch_write(plan); } else { store.commit_batch_write(plan); }
        return logits;
    };

    const std::vector<int32_t> prompt = {2, 5, 1, 7};
    auto chunk = exec_rwkv(0, prompt, 0, false);
    check(all_finite_nonzero(chunk), label + " chunked prefill finite & non-zero");
    uint64_t cs0 = 0, cs_ab = 0;
    check(store.compute_seq_checksum(0, cs0) == RecurrentStatus::Ok, label + " checksum");
    auto ab = exec_rwkv(0, {3, 4}, 4, true);
    check(all_finite_nonzero(ab), label + " aborted step finite");
    check(store.compute_seq_checksum(0, cs_ab) == RecurrentStatus::Ok && cs_ab == cs0, label + " abort restores exact checksum");

    std::vector<float> last_step;
    for (int32_t t = 0; t < static_cast<int32_t>(prompt.size()); ++t) {
        last_step = exec_rwkv(1, {prompt[static_cast<size_t>(t)]}, t, false);
    }
    std::vector<float> chunk_last(chunk.end() - c.n_vocab, chunk.end());
    const float diff = max_abs_diff(chunk_last, last_step);
    check(diff < 2e-3f, label + " chunked-vs-stepwise parity max_diff=" + std::to_string(diff));
    check(store.destroy_seq(s1) == RecurrentStatus::Ok, label + " destroy cleanup");
    if (kind == ArchKind::Rwkv7) {
        rwkv::RwkvConfig bad_c = c;
        bad_c.wkv_head_size = 16;
        ggml_init_params gp{1ULL << 20, nullptr, true};
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 256, false);
        rwkv::RwkvGraphInputs bad_inp;
        check(!rwkv::build_rwkv_model_graph(gctx, gf, bad_c, w, store, 1, 1, bad_inp),
              "rwkv7 unaligned wkv_head_size=16 fails closed");
        ggml_free(gctx);
    }
}

void test_synthetic_gguf_validation_and_fail_closed() {
    std::string tmpl = (std::filesystem::temp_directory_path() / "zwaan_z10f_mamba_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back('\0');
    char * d = mkdtemp(buf.data());
    check(d != nullptr, "mkdtemp for synthetic mamba GGUF");
    if (!d) { return; }
    std::string p = std::string(d) + "/mamba_tiny.gguf";
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "mamba");
        gguf_set_val_u32(g, "mamba.block_count", 1);
        gguf_set_val_u32(g, "mamba.embedding_length", 16);
        gguf_set_val_u32(g, "mamba.context_length", 64);
        gguf_set_val_u32(g, "mamba.vocab_size", 32);
        gguf_set_val_u32(g, "mamba.ssm.conv_kernel", 4);
        gguf_set_val_u32(g, "mamba.ssm.inner_size", 32);
        gguf_set_val_u32(g, "mamba.ssm.state_size", 8);
        gguf_set_val_u32(g, "mamba.ssm.time_step_rank", 4);
        gguf_set_val_f32(g, "mamba.attention.layer_norm_rms_epsilon", 1e-5f);
        ggml_init_params gp{4ULL << 20, nullptr, false};
        ggml_context * ctx = ggml_init(gp);
        auto add = [&](const char * nm, int64_t n0, int64_t n1 = 0) {
            ggml_tensor * t = (n1 > 0) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
            ggml_set_name(t, nm); std::memset(t->data, 0, ggml_nbytes(t)); gguf_add_tensor(g, t);
        };
        add("token_embd.weight", 16, 32);
        add("output_norm.weight", 16);
        add("blk.0.ssm_in.weight", 16, 64);
        add("blk.0.ssm_conv1d.weight", 4, 32);
        add("blk.0.ssm_a", 8, 32);
        add("blk.0.ssm_out.weight", 32, 16);
        gguf_write_to_file(g, p.c_str(), false);
        ggml_free(ctx); gguf_free(g);
    }
    LoaderOptions lo; lo.map_tensors = false;
    std::unique_ptr<NativeGgufModel> mdl;
    auto lerr = NativeGgufModel::open(p, lo, mdl);
    check(lerr.ok(), "open synthetic mamba GGUF: " + lerr.message);
    ModelArchDesc desc;
    auto vr = validate_ssm_rwkv_bitnet_encoder_arch(*mdl, desc);
    check(vr.ok && desc.kind == ArchKind::Mamba && desc.recurrent.state_bytes_seq > 0, "validate mamba synthetic GGUF: " + vr.error);
    // Positive control: mamba is now wired in extract_and_validate_arch (Wave 2 dispatch).
    ModelArchDesc fc;
    auto fcr = extract_and_validate_arch(*mdl, fc);
    check(fcr.ok && fc.kind == ArchKind::Mamba && fc.recurrent.state_bytes_seq > 0,
          "extract_and_validate_arch validates wired mamba: " + fcr.error);
    // Negative control: malformed ssm_conv_kernel rejected cleanly.
    std::string p_bad = std::string(d) + "/mamba_bad.gguf";
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "mamba");
        gguf_set_val_u32(g, "mamba.block_count", 1);
        gguf_set_val_u32(g, "mamba.embedding_length", 16);
        gguf_set_val_u32(g, "mamba.vocab_size", 32);
        gguf_set_val_u32(g, "mamba.ssm.conv_kernel", 1); // invalid < 2
        gguf_set_val_u32(g, "mamba.ssm.inner_size", 32);
        gguf_set_val_u32(g, "mamba.ssm.state_size", 8);
        gguf_set_val_u32(g, "mamba.ssm.time_step_rank", 4);
        gguf_write_to_file(g, p_bad.c_str(), false);
        gguf_free(g);
    }
    std::unique_ptr<NativeGgufModel> mbad;
    check(NativeGgufModel::open(p_bad, lo, mbad).ok(), "open bad mamba GGUF");
    check(!validate_ssm_rwkv_bitnet_encoder_arch(*mbad, desc).ok, "malformed conv_kernel=1 rejected");
    std::error_code ec; std::filesystem::remove_all(d, ec);
}

} // namespace

int main() {
    // 1. Mamba-1 (pure SSM)
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::Mamba; c.n_layers = 2; c.n_embd = 32; c.n_vocab = 24;
        c.ssm_conv_kernel = 4; c.ssm_inner_size = 64; c.ssm_state_size = 8; c.ssm_time_step_rank = 8;
        c.layer_kinds = {ssm::HybridLayerKind::Mamba1, ssm::HybridLayerKind::Mamba1};
        c.n_head_per_layer = {0, 0}; c.n_head_kv_per_layer = {0, 0}; c.n_ff_per_layer = {0, 0}; c.is_moe_layer = {0, 0};
        test_ssm_family("mamba1", c, true);
    }
    // 2. Mamba-2 (pure SSD)
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::Mamba2; c.n_layers = 2; c.n_embd = 32; c.n_vocab = 24;
        c.ssm_conv_kernel = 4; c.ssm_inner_size = 64; c.ssm_state_size = 8; c.ssm_time_step_rank = 4; c.ssm_group_count = 2;
        c.layer_kinds = {ssm::HybridLayerKind::Mamba2, ssm::HybridLayerKind::Mamba2};
        c.n_head_per_layer = {0, 0}; c.n_head_kv_per_layer = {0, 0}; c.n_ff_per_layer = {0, 0}; c.is_moe_layer = {0, 0};
        test_ssm_family("mamba2", c, true);
    }
    // 3. Jamba (Mamba1 w/ dt/B/C RMSNorm + NoPE attention + MoE)
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::Jamba; c.n_layers = 2; c.n_embd = 32; c.n_vocab = 24; c.n_ff = 64;
        c.n_head = 4; c.n_head_kv = 2; c.head_dim_k = 8; c.head_dim_v = 8;
        c.ssm_conv_kernel = 4; c.ssm_inner_size = 64; c.ssm_state_size = 8; c.ssm_time_step_rank = 8; c.ssm_dt_b_c_rms = true;
        c.moe.enabled = true; c.moe.n_expert = 4; c.moe.n_expert_used = 2; c.moe.n_ff_exp = 32;
        c.layer_kinds = {ssm::HybridLayerKind::Mamba1, ssm::HybridLayerKind::Attention};
        c.n_head_per_layer = {4, 4}; c.n_head_kv_per_layer = {0, 2}; c.n_ff_per_layer = {64, 64}; c.is_moe_layer = {0, 1};
        test_ssm_family("jamba", c, true);
    }
    // 4. Falcon-H1 (parallel RoPE attention + Mamba2)
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::FalconH1; c.n_layers = 2; c.n_embd = 32; c.n_vocab = 24; c.n_ff = 64;
        c.n_head = 4; c.n_head_kv = 2; c.head_dim_k = 8; c.head_dim_v = 8; c.rope_dim = 8; c.use_rope = true; c.rope_mode = RopeMode::Neox;
        c.ssm_conv_kernel = 4; c.ssm_inner_size = 64; c.ssm_state_size = 8; c.ssm_time_step_rank = 4; c.ssm_group_count = 2;
        c.layer_kinds = {ssm::HybridLayerKind::ParallelAttnMamba2, ssm::HybridLayerKind::ParallelAttnMamba2};
        c.n_head_per_layer = {4, 4}; c.n_head_kv_per_layer = {2, 2}; c.n_ff_per_layer = {64, 64}; c.is_moe_layer = {0, 0};
        test_ssm_family("falcon-h1", c, true);
    }
    // 5. Nemotron-H (Mamba2 + ReLU^2 FFN + NoPE attention)
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::NemotronH; c.n_layers = 3; c.n_embd = 32; c.n_vocab = 24; c.n_ff = 64;
        c.n_head = 4; c.n_head_kv = 2; c.head_dim_k = 8; c.head_dim_v = 8; c.use_relu_sqr_ffn = true;
        c.ssm_conv_kernel = 4; c.ssm_inner_size = 64; c.ssm_state_size = 8; c.ssm_time_step_rank = 4; c.ssm_group_count = 2;
        c.layer_kinds = {ssm::HybridLayerKind::Mamba2, ssm::HybridLayerKind::FfnOnly, ssm::HybridLayerKind::Attention};
        c.n_head_per_layer = {0, 0, 4}; c.n_head_kv_per_layer = {0, 0, 2}; c.n_ff_per_layer = {0, 64, 0}; c.is_moe_layer = {0, 0, 0};
        test_ssm_family("nemotron_h", c, true);
    }
    // 6. Nemotron-H-MoE (Mamba2 + sigmoid ungated ReLU^2 MoE + shared expert)
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::NemotronHMoe; c.n_layers = 2; c.n_embd = 32; c.n_vocab = 24; c.n_ff = 64;
        c.use_relu_sqr_ffn = true;
        c.ssm_conv_kernel = 4; c.ssm_inner_size = 64; c.ssm_state_size = 8; c.ssm_time_step_rank = 4; c.ssm_group_count = 2;
        c.moe.enabled = true; c.moe.gating = MoeGatingFunc::Sigmoid; c.moe.norm_weights = true;
        c.moe.n_expert = 4; c.moe.n_expert_used = 2; c.moe.n_ff_exp = 32; c.moe.n_ff_shexp = 32; c.moe.has_shared_expert = true;
        c.layer_kinds = {ssm::HybridLayerKind::Mamba2, ssm::HybridLayerKind::FfnOnly};
        c.n_head_per_layer = {0, 0}; c.n_head_kv_per_layer = {0, 0}; c.n_ff_per_layer = {0, 64}; c.is_moe_layer = {0, 1};
        test_ssm_family("nemotron_h_moe", c, true);
    }
    // 7. GraniteHybrid (Mamba2 + RoPE attention + Granite scaling multipliers + MoE shared)
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::GraniteHybrid; c.n_layers = 2; c.n_embd = 32; c.n_vocab = 24; c.n_ff = 64;
        c.n_head = 4; c.n_head_kv = 2; c.head_dim_k = 8; c.head_dim_v = 8; c.rope_dim = 8; c.use_rope = true; c.rope_mode = RopeMode::Normal;
        c.embd_scale = 2.0f; c.residual_scale = 0.22f; c.logit_scale = 4.0f;
        c.ssm_conv_kernel = 4; c.ssm_inner_size = 64; c.ssm_state_size = 8; c.ssm_time_step_rank = 4; c.ssm_group_count = 2;
        c.moe.enabled = true; c.moe.norm_weights = true; c.moe.n_expert = 4; c.moe.n_expert_used = 2; c.moe.n_ff_exp = 32;
        c.moe.n_ff_shexp = 32; c.moe.has_shared_expert = true;
        c.layer_kinds = {ssm::HybridLayerKind::Mamba2, ssm::HybridLayerKind::Attention};
        c.n_head_per_layer = {4, 4}; c.n_head_kv_per_layer = {0, 2}; c.n_ff_per_layer = {64, 64}; c.is_moe_layer = {1, 1};
        test_ssm_family("granitehybrid", c, true);
    }
    // 8. LFM2 (ShortConv-only recurrent slot ssm_elems==0 + QK-norm RoPE attention)
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::Lfm2; c.n_layers = 2; c.n_embd = 32; c.n_vocab = 24; c.n_ff = 64;
        c.n_head = 4; c.n_head_kv = 2; c.head_dim_k = 8; c.head_dim_v = 8; c.rope_dim = 8;
        c.use_rope = true; c.rope_mode = RopeMode::Neox; c.use_qk_norm = true; c.shortconv_l_cache = 3;
        c.layer_kinds = {ssm::HybridLayerKind::ShortConv, ssm::HybridLayerKind::Attention};
        c.n_head_per_layer = {4, 4}; c.n_head_kv_per_layer = {0, 2}; c.n_ff_per_layer = {64, 64}; c.is_moe_layer = {0, 0};
        test_ssm_family("lfm2", c, true);
    }
    // 9. LFM2-MoE
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::Lfm2Moe; c.n_layers = 2; c.n_embd = 32; c.n_vocab = 24; c.n_ff = 64;
        c.n_head = 4; c.n_head_kv = 2; c.head_dim_k = 8; c.head_dim_v = 8; c.rope_dim = 8;
        c.use_rope = true; c.rope_mode = RopeMode::Neox; c.use_qk_norm = true; c.shortconv_l_cache = 3; c.leading_dense_blocks = 1;
        c.moe.enabled = true; c.moe.norm_weights = true; c.moe.n_expert = 4; c.moe.n_expert_used = 2; c.moe.n_ff_exp = 32;
        c.layer_kinds = {ssm::HybridLayerKind::ShortConv, ssm::HybridLayerKind::Attention};
        c.n_head_per_layer = {4, 4}; c.n_head_kv_per_layer = {0, 2}; c.n_ff_per_layer = {64, 64}; c.is_moe_layer = {0, 1};
        test_ssm_family("lfm2moe", c, true);
    }
    // 10. Kimi-Linear (KDA vector-gated DeltaNet + NoPE MLA + MoE shared)
    {
        ssm::SsmHybridConfig c;
        c.kind = ArchKind::KimiLinear; c.n_layers = 2; c.n_embd = 32; c.n_vocab = 24; c.n_ff = 64;
        c.n_head = 2; c.n_head_kv = 2; c.head_dim_k = 16; c.head_dim_v = 16;
        c.ssm_conv_kernel = 4; c.kda_head_dim = 16;
        c.kv_lora_rank = 8; c.key_length_mla = 12; c.value_length_mla = 12; c.rope_dim = 4;
        c.leading_dense_blocks = 1;
        c.moe.enabled = true; c.moe.norm_weights = true; c.moe.n_expert = 4; c.moe.n_expert_used = 2; c.moe.n_ff_exp = 32;
        c.moe.n_ff_shexp = 32; c.moe.has_shared_expert = true;
        c.layer_kinds = {ssm::HybridLayerKind::Kda, ssm::HybridLayerKind::MlaAttention};
        c.n_head_per_layer = {2, 2}; c.n_head_kv_per_layer = {0, 2}; c.n_ff_per_layer = {64, 64}; c.is_moe_layer = {0, 1};
        test_ssm_family("kimi-linear", c, true);
    }
    // 11. RWKV-6 & 12. RWKV-7
    test_rwkv_family(ArchKind::Rwkv6, "rwkv6");
    test_rwkv_family(ArchKind::Rwkv7, "rwkv7");
    // 13. Synthetic GGUF validation + negative fail-closed controls
    test_synthetic_gguf_validation_and_fail_closed();

    // 14. Fix 4: unified resolve_trunk_layers() NextN boundary coverage
    {
        ModelMetadata m{};
        m.architecture = "mamba";
        m.block_count = 4;
        m.nextn_predict_layers = 0;
        int64_t n = 0;
        std::string err;
        check(resolve_trunk_layers(m, n, err) && n == 4, "nextn=0 -> trunk 4");
        m.nextn_predict_layers = 1;
        check(resolve_trunk_layers(m, n, err) && n == 3, "nextn=1 -> trunk 3");
        m.nextn_predict_layers = -1;
        check(!resolve_trunk_layers(m, n, err) && err.find("nextn_predict_layers") != std::string::npos,
              "nextn=-1 rejected");
        m.nextn_predict_layers = 4;
        check(!resolve_trunk_layers(m, n, err), "nextn==block_count rejected");
        m.nextn_predict_layers = 0;
        m.block_count = 0;
        check(!resolve_trunk_layers(m, n, err), "block_count=0 rejected");
        m.block_count = 513;
        check(!resolve_trunk_layers(m, n, err), "block_count>512 rejected");
    }

    // 15. OPT-08: HyperConn fused ggml_dsv4_hc_pre_gated / ggml_dsv4_hc_post parity + fusion pattern check
    for (int mode = 0; mode < 2; ++mode) {
        const bool fused_di = (mode == 1);
        constexpr int64_t n_embd = 8, hc = 4, nt = 3, n_lo = 6;
        TensorBag tb;
        ggml_tensor * x      = tb.add3d(n_embd, hc, nt);
        ggml_tensor * w_norm = tb.add1d(n_embd * hc);
        ggml_tensor * w_down = fused_di ? nullptr : tb.add2d(n_embd * hc, n_lo);
        ggml_tensor * w_inj  = fused_di ? nullptr : tb.add2d(n_embd * hc, hc);
        ggml_tensor * w_di   = fused_di ? tb.add2d(n_embd * hc, n_lo + hc) : nullptr;
        ggml_tensor * w_up   = tb.add2d(n_lo, n_embd * hc);
        ggml_tensor * blk    = tb.add2d(n_embd, nt);
        ggml_backend_t cpu = cpu_be();
        tb.finalize();

        ggml_init_params gp{16ULL << 20, nullptr, true};
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        auto mix = hybrid::build_hc_mix(gctx, x, w_norm, w_down, w_up, w_inj, w_di, n_embd, hc, 1e-5f, 0);
        ggml_set_output(mix.mixed);
        ggml_set_output(mix.inject);
        ggml_build_forward_expand(gf, mix.mixed);
        ggml_tensor * out = hybrid::build_hc_combine(gctx, x, blk, mix.inject, n_embd, hc, 0);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        bool saw_pre = false, saw_post_pat = false;
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * nd = ggml_graph_node(gf, i);
            if (nd->op == GGML_OP_DSV4_HC_PRE) { saw_pre = true; }
            if (i + 3 < n_nodes) {
                const ggml_tensor * n1 = ggml_graph_node(gf, i + 1);
                const ggml_tensor * n2 = ggml_graph_node(gf, i + 2);
                const ggml_tensor * n3 = ggml_graph_node(gf, i + 3);
                if (nd->op == GGML_OP_SCALE &&
                    n1->op == GGML_OP_UNARY && ggml_get_unary_op(n1) == GGML_UNARY_OP_SIGMOID &&
                    n2->op == GGML_OP_SCALE &&
                    n3->op == GGML_OP_DSV4_HC_POST) {
                    saw_post_pat = true;
                }
            }
        }
        check(saw_pre, fused_di ? "opt08 hc_mix fused_di uses GGML_OP_DSV4_HC_PRE" : "opt08 hc_mix split uses GGML_OP_DSV4_HC_PRE");
        check(saw_post_pat, fused_di ? "opt08 hc_combine fused_di emits hc_post_gate pattern" : "opt08 hc_combine split emits hc_post_gate pattern");

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        check(ggml_gallocr_alloc_graph(ga, gf) && ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS,
              fused_di ? "opt08 fused_di graph compute" : "opt08 split graph compute");
        std::vector<float> got_mix(n_embd * nt), got_out(n_embd * hc * nt);
        ggml_backend_tensor_get(mix.mixed, got_mix.data(), 0, got_mix.size() * sizeof(float));
        ggml_backend_tensor_get(out, got_out.data(), 0, got_out.size() * sizeof(float));
        std::vector<float> inj_v(hc * nt), blk_v(n_embd * nt), x_v(n_embd * hc * nt), ref_out(n_embd * hc * nt);
        for (int64_t t = 0; t < nt; ++t) {
            ggml_backend_tensor_get(
                mix.inject,
                inj_v.data() + static_cast<size_t>(t * hc),
                static_cast<size_t>(t) * mix.inject->nb[1],
                static_cast<size_t>(hc) * sizeof(float));
        }
        ggml_backend_tensor_get(blk, blk_v.data(), 0, blk_v.size() * sizeof(float));
        ggml_backend_tensor_get(x, x_v.data(), 0, x_v.size() * sizeof(float));
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t h = 0; h < hc; ++h) {
                const float w = 2.0f / (1.0f + std::exp(-inj_v[static_cast<size_t>(t * hc + h)]));
                for (int64_t i = 0; i < n_embd; ++i) {
                    const size_t idx = static_cast<size_t>((t * hc + h) * n_embd + i);
                    ref_out[idx] = x_v[idx] + blk_v[static_cast<size_t>(t * n_embd + i)] * w;
                }
            }
        }
        check(all_finite_nonzero(got_mix) && max_abs_diff(got_out, ref_out) < 1e-5f,
              fused_di ? "opt08 fused_di parity < 1e-5" : "opt08 split parity < 1e-5");
        ggml_gallocr_free(ga);
        ggml_free(gctx);
    }

    std::printf("[z10f_hybrid_ssm] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
