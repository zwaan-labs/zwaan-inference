// Zwaan Modular Hybrid MoE Split-Tier Small-Batch Verify Executor (Z10F S0-B).
// Zero llama.cpp dependencies (pure libggml + existing hybrid/qsa/ops primitives).
// Runs contiguous single-sequence small batches (2 <= n_tokens <= 8) via the same
// ExpertCache GPU/CPU split as run_token(), deduplicating unique GPU hit experts per
// layer so each cached expert matrix is read once per batch across all backends.

#include "zwaan_arch_ops.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_moe_split_hybrid.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace zwaan::native {

namespace {

inline uint64_t now_us_hyb_b() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline size_t align_up_hb(size_t v, size_t a) {
    return (a <= 1 || (v % a) == 0) ? v : (v + (a - (v % a)));
}

inline bool ensure_reusable_hb_buf(
        ggml_backend_buffer_type_t buft,
        ggml_backend_buffer_t &    buf,
        size_t &                   cap,
        size_t                     need,
        size_t                     align) {
    if (need == 0) { return true; }
    if (buf && cap >= need) { return true; }
    const size_t old_cap = cap;
    if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; cap = 0; }
    const size_t alloc_sz = align_up_hb(std::max(need, old_cap + old_cap / 2u), align);
    buf = ggml_backend_buft_alloc_buffer(buft, alloc_sz);
    if (!buf) { return false; }
    cap = alloc_sz;
    return true;
}

inline ggml_context * init_hb_ctx(std::vector<uint8_t> & scratch, size_t meta_bytes) {
    if (scratch.size() < meta_bytes) { scratch.resize(meta_bytes); }
    return ggml_init({meta_bytes, scratch.data(), true});
}

inline bool is_seq_0_to_m(const std::vector<int32_t> & toks, int32_t nt) {
    if (static_cast<int32_t>(toks.size()) != nt) { return false; }
    for (int32_t i = 0; i < nt; ++i) {
        if (toks[static_cast<size_t>(i)] != i) { return false; }
    }
    return true;
}

struct MissPair { int32_t eid; int32_t tok; float w; };
struct UniqueHit { int32_t slot = 0; std::vector<int32_t> toks; std::vector<float> ws; };

inline uint64_t sort_and_pack_misses(
        std::vector<MissPair> & misses,
        std::vector<int32_t> &  out_tok,
        std::vector<int32_t> &  out_eid,
        std::vector<float> &    out_w) {
    std::sort(misses.begin(), misses.end(), [](const MissPair & a, const MissPair & b) {
        return (a.eid != b.eid) ? (a.eid < b.eid) : (a.tok < b.tok);
    });
    int32_t prev = std::numeric_limits<int32_t>::min();
    uint64_t uniq = 0;
    for (const auto & mp : misses) {
        out_tok.push_back(mp.tok);
        out_eid.push_back(mp.eid);
        out_w.push_back(mp.w);
        if (uniq == 0 || mp.eid != prev) { prev = mp.eid; ++uniq; }
    }
    return uniq;
}

inline bool validate_qsa_batch_plan(const qsa::QsaKpoolPlan * qp, int32_t nt, bool pm_f16) {
    if (!qp || qp->kpool < 2 || qp->n_pool == 0 || qp->n_new == 0 ||
        qp->n_tokens != static_cast<uint32_t>(nt) ||
        qp->pool_cells.size() < qp->n_pool ||
        qp->pool_idxs.size() < static_cast<size_t>(qp->kpool) * qp->n_pool ||
        qp->tail_idxs.size() < static_cast<size_t>(qp->kpool - 1) * static_cast<size_t>(nt) ||
        qp->new_pool_idxs.size() < static_cast<size_t>(qp->kpool) * qp->n_new ||
        qp->new_pool_rep.size() < qp->n_new ||
        qp->new_pool_pos.size() < static_cast<size_t>(4) * qp->n_new) {
        return false;
    }
    const size_t need_pm = static_cast<size_t>(qp->n_pool) * static_cast<size_t>(nt);
    return pm_f16 ? (qp->pool_mask_f16.size() >= need_pm) : (qp->pool_mask_f32.size() >= need_pm);
}

inline void add_weighted_moe_sum(
        ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * down,
        ggml_tensor * weights_3d, int32_t n_embd, int32_t nt, int32_t n_used, ggml_tensor * dst) {
    down = ggml_mul(ctx, down, weights_3d);
    ggml_tensor * out = ggml_view_2d(ctx, down, n_embd, nt, down->nb[2], 0);
    for (int32_t j = 1; j < n_used; ++j) {
        out = ggml_add(ctx, out, ggml_view_2d(ctx, down, n_embd, nt, down->nb[2], static_cast<size_t>(j) * down->nb[1]));
    }
    ggml_build_forward_expand(gf, ggml_cpy(ctx, out, dst));
}

} // namespace

struct MoESplitHybridExecutor::HybridBatchScratch {
    int32_t shape_nt = 0, shape_nkv = 0, shape_nout = 0, shape_qnp = 0, shape_qnn = 0;
    bool shape_want_hid = false, shape_use_sub = false, shape_fa = true, shape_cap_lout = false;

    ggml_context * io_ctx = nullptr;
    ggml_backend_buffer_t io_buf = nullptr, gpu_tmp_buf = nullptr, cpu_tmp_buf = nullptr;
    size_t io_buf_cap = 0, gpu_tmp_cap = 0, cpu_tmp_cap = 0;
    ggml_gallocr_t gpu_pre_galloc = nullptr, gpu_branch_galloc = nullptr, cpu_galloc = nullptr;

    ggml_tensor * hc_state = nullptr, * ffn_inject = nullptr, * moe_in = nullptr;
    ggml_tensor * topk = nullptr, * weights = nullptr, * mlp_out = nullptr;
    ggml_tensor * hit_sum = nullptr, * miss_sum = nullptr, * zero_vec = nullptr;
    ggml_tensor * pos = nullptr, * kv_idx = nullptr, * rs_read = nullptr, * rs_write = nullptr;
    ggml_tensor * mask = nullptr, * ple_raw = nullptr;
    ggml_tensor * qsa_pool_cells = nullptr, * qsa_pool_idxs = nullptr, * qsa_pool_mask = nullptr;
    ggml_tensor * qsa_tail_idxs = nullptr, * qsa_new_idxs = nullptr, * qsa_new_rep = nullptr, * qsa_new_pos = nullptr;
    ggml_tensor * out_ids = nullptr, * hidden_out = nullptr, * cap_lout = nullptr, * logits = nullptr, * argmax = nullptr, * logits_sum = nullptr;

    std::vector<uint8_t> meta_pre, meta_branch, meta_cpu, ple_raw_host;
    std::vector<float> h_hc_init, h_weights, h_moe_in, h_miss_sum, h_logits_sum, ple_f32_host, h_cap_lout, h_hidden_tmp;
    std::vector<int32_t> h_pos, h_topk, h_argmax, ple_rows, ple_missing_prev;
    std::vector<int32_t> eid_to_slot, uniq_acq, tok_hits, miss_tok, miss_eid;
    std::vector<float> miss_w;

    void clear_io_ptrs() {
        hc_state = ffn_inject = moe_in = topk = weights = mlp_out = nullptr;
        hit_sum = miss_sum = zero_vec = pos = kv_idx = rs_read = rs_write = nullptr;
        mask = ple_raw = qsa_pool_cells = qsa_pool_idxs = qsa_pool_mask = nullptr;
        qsa_tail_idxs = qsa_new_idxs = qsa_new_rep = qsa_new_pos = nullptr;
        out_ids = hidden_out = cap_lout = logits = argmax = logits_sum = nullptr;
    }

    bool ensure_io(
            ggml_backend_buffer_type_t gpu_buft, size_t align,
            int32_t n_embd, int64_t hc, int32_t n_vocab, int32_t n_used,
            int32_t n_pos_tok, int32_t nt, int32_t n_kv, int32_t eff_n_out,
            bool has_attn, bool has_ple, int64_t ple_hd, int64_t ple_nh,
            bool use_qsa, int32_t q_kp, int32_t q_np, int32_t q_nn, bool pm_f16,
            bool use_sub, bool want_hid, bool use_fa, bool need_cap_lout, std::string & err) {
        if (io_ctx && io_buf && gpu_pre_galloc && gpu_branch_galloc && cpu_galloc &&
            shape_nt == nt && shape_nkv == n_kv && shape_nout == eff_n_out &&
            shape_qnp == q_np && shape_qnn == q_nn &&
            shape_want_hid == want_hid && shape_use_sub == use_sub &&
            shape_fa == use_fa && shape_cap_lout == need_cap_lout) {
            return true;
        }
        if (io_ctx) { ggml_free(io_ctx); io_ctx = nullptr; }
        clear_io_ptrs();
        io_ctx = ggml_init({ggml_tensor_overhead() * 48u + 4096u, nullptr, true});
        if (!io_ctx) { release(); err = "failed allocating hybrid batch IO ctx"; return false; }

        hc_state = ggml_new_tensor_3d(io_ctx, GGML_TYPE_F32, n_embd, hc, nt);
        ffn_inject = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, hc, nt);
        moe_in = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, n_embd, nt);
        topk = ggml_new_tensor_2d(io_ctx, GGML_TYPE_I32, n_used, nt);
        weights = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, n_used, nt);
        mlp_out = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, n_embd, nt);
        hit_sum = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, n_embd, nt);
        miss_sum = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, n_embd, nt);
        zero_vec = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, n_embd, 1);
        pos = ggml_new_tensor_1d(io_ctx, GGML_TYPE_I32, n_pos_tok * nt);
        kv_idx = ggml_new_tensor_1d(io_ctx, GGML_TYPE_I64, nt);
        rs_read = ggml_new_tensor_1d(io_ctx, GGML_TYPE_I32, 1);
        rs_write = ggml_new_tensor_1d(io_ctx, GGML_TYPE_I64, 1);
        if (has_attn) { mask = ggml_new_tensor_4d(io_ctx, use_fa ? GGML_TYPE_F16 : GGML_TYPE_F32, n_kv, nt, 1, 1); }
        if (has_ple) { ple_raw = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, ple_hd, ple_nh * nt); }
        if (use_qsa) {
            const ggml_type pm_t = pm_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
            qsa_pool_cells = ggml_new_tensor_1d(io_ctx, GGML_TYPE_I32, q_np);
            qsa_pool_idxs = ggml_new_tensor_2d(io_ctx, GGML_TYPE_I32, q_kp, q_np);
            qsa_pool_mask = ggml_new_tensor_2d(io_ctx, pm_t, q_np, nt);
            qsa_tail_idxs = ggml_new_tensor_2d(io_ctx, GGML_TYPE_I32, q_kp - 1, nt);
            qsa_new_idxs = ggml_new_tensor_2d(io_ctx, GGML_TYPE_I32, q_kp, q_nn);
            qsa_new_rep = ggml_new_tensor_1d(io_ctx, GGML_TYPE_I64, q_nn);
            qsa_new_pos = ggml_new_tensor_1d(io_ctx, GGML_TYPE_I32, 4 * q_nn);
        }
        if (use_sub) { out_ids = ggml_new_tensor_1d(io_ctx, GGML_TYPE_I32, eff_n_out); }
        if (want_hid) { hidden_out = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, n_embd, eff_n_out); }
        if (need_cap_lout) { cap_lout = ggml_new_tensor_3d(io_ctx, GGML_TYPE_F32, n_embd, hc, nt); }
        logits = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, n_vocab, eff_n_out);
        argmax = ggml_new_tensor_1d(io_ctx, GGML_TYPE_I32, eff_n_out);
        logits_sum = ggml_new_tensor_2d(io_ctx, GGML_TYPE_F32, 1, eff_n_out);

        ggml_tensor * all_t[] = {
            hc_state, ffn_inject, moe_in, topk, weights, mlp_out, hit_sum, miss_sum, zero_vec,
            pos, kv_idx, rs_read, rs_write, mask, ple_raw,
            qsa_pool_cells, qsa_pool_idxs, qsa_pool_mask, qsa_tail_idxs,
            qsa_new_idxs, qsa_new_rep, qsa_new_pos, out_ids, hidden_out, cap_lout, logits, argmax, logits_sum,
        };
        constexpr size_t kN = sizeof(all_t) / sizeof(all_t[0]);
        size_t offs[kN]{};
        size_t cur = 0;
        for (size_t i = 0; i < kN; ++i) {
            if (!all_t[i]) { continue; }
            offs[i] = align_up_hb(cur, align);
            cur = offs[i] + static_cast<size_t>(ggml_backend_buft_get_alloc_size(gpu_buft, all_t[i]));
        }
        if (!ensure_reusable_hb_buf(gpu_buft, io_buf, io_buf_cap, align_up_hb(cur, align), align)) {
            release(); err = "failed allocating hybrid batch IO GPU buffer"; return false;
        }
        ggml_backend_buffer_clear(io_buf, 0);
        if (!gpu_pre_galloc) { gpu_pre_galloc = ggml_gallocr_new(gpu_buft); }
        if (!gpu_branch_galloc) { gpu_branch_galloc = ggml_gallocr_new(gpu_buft); }
        if (!cpu_galloc) { cpu_galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type()); }
        if (!gpu_pre_galloc || !gpu_branch_galloc || !cpu_galloc) {
            release(); err = "failed allocating hybrid batch gallocr"; return false;
        }
        uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(io_buf));
        for (size_t i = 0; i < kN; ++i) {
            if (all_t[i] && ggml_backend_tensor_alloc(io_buf, all_t[i], base + offs[i]) != GGML_STATUS_SUCCESS) {
                release(); err = "failed binding hybrid batch IO GPU tensors"; return false;
            }
        }
        shape_nt = nt; shape_nkv = n_kv; shape_nout = eff_n_out;
        shape_qnp = q_np; shape_qnn = q_nn;
        shape_want_hid = want_hid; shape_use_sub = use_sub; shape_fa = use_fa; shape_cap_lout = need_cap_lout;
        return true;
    }

    void release() {
        if (gpu_pre_galloc) { ggml_gallocr_free(gpu_pre_galloc); gpu_pre_galloc = nullptr; }
        if (gpu_branch_galloc) { ggml_gallocr_free(gpu_branch_galloc); gpu_branch_galloc = nullptr; }
        if (cpu_galloc) { ggml_gallocr_free(cpu_galloc); cpu_galloc = nullptr; }
        if (io_ctx) { ggml_free(io_ctx); io_ctx = nullptr; }
        if (io_buf) { ggml_backend_buffer_free(io_buf); io_buf = nullptr; io_buf_cap = 0; }
        if (gpu_tmp_buf) { ggml_backend_buffer_free(gpu_tmp_buf); gpu_tmp_buf = nullptr; gpu_tmp_cap = 0; }
        if (cpu_tmp_buf) { ggml_backend_buffer_free(cpu_tmp_buf); cpu_tmp_buf = nullptr; cpu_tmp_cap = 0; }
        clear_io_ptrs();
        shape_nt = shape_nkv = shape_nout = shape_qnp = shape_qnn = 0;
        shape_want_hid = shape_use_sub = shape_cap_lout = false;
        shape_fa = true;
    }

    ~HybridBatchScratch() { release(); }
};

MoESplitHybridExecutor::MoESplitHybridExecutor() = default;
MoESplitHybridExecutor::~MoESplitHybridExecutor() { dump_split_timers_if_env(); destroy(); }

void MoESplitHybridExecutor::free_batch_scratch() { batch_scratch_.reset(); free_capture_io(); }

ggml_tensor * MoESplitHybridExecutor::last_batch_logits_tensor() const {
    return batch_scratch_ ? batch_scratch_->logits : nullptr;
}

HybridSplitBatchResult MoESplitHybridExecutor::run_batch(const HybridSplitBatchInput & inp) {
    HybridSplitBatchResult res{};
    auto fail_fb = [&](const char * msg) -> HybridSplitBatchResult {
        res.fallback_monolithic = true;
        res.error = msg;
        return res;
    };
    SingleThreadOwner::ScopedGuard guard(decode_owner_);
    if (!guard) { res.error = "concurrent decode-thread violation in MoESplitHybridExecutor::run_batch"; return res; }
    if (!ready_ || !model_) { return fail_fb("hybrid split executor not initialized"); }
    if (inp.cancel_flag && inp.cancel_flag->load(std::memory_order_acquire)) {
        res.aborted = true; res.error = "cancelled"; return res;
    }
    if (inp.n_tokens < 2 || inp.n_tokens > kMaxHybridVerifyBatchTokens) {
        return fail_fb("hybrid split run_batch supports 2 <= n_tokens <= 8");
    }
    const bool use_sub_out = (inp.out_ids != nullptr);
    if (use_sub_out) {
        if (inp.n_out <= 0 || inp.n_out > inp.n_tokens) { return fail_fb("invalid out_ids/n_out in hybrid split run_batch"); }
        for (int32_t i = 0; i < inp.n_out; ++i) {
            if (inp.out_ids[i] < 0 || inp.out_ids[i] >= inp.n_tokens) { return fail_fb("out_ids entry out of range in hybrid split run_batch"); }
        }
    } else if (inp.n_out != 0) {
        return fail_fb("n_out must be 0 when out_ids is null in hybrid split run_batch");
    }
    if (!cache_ || !cache_->active() || !gpu_dev_ || !gpu_backend_ || !cpu_backend_ ||
        !inp.embd_host_f32 || !inp.positions || !inp.kv_slots || !inp.recr_store ||
        (!inp.kv_contig && !inp.kv_paged) || inp.n_kv <= 0 || inp.n_kv > max_mask_nkv_) {
        return fail_fb("hybrid split run_batch missing live runner bindings");
    }
    if (plan_.has_ple_ngram && !inp.token_ids) { return fail_fb("hybrid split run_batch missing token_ids for PLE-ngram"); }

    const int32_t nt = inp.n_tokens;
    const int32_t n_kv = inp.n_kv;
    const int32_t eff_n_out = use_sub_out ? inp.n_out : nt;
    const auto & arch = model_->arch();
    const bool use_qsa = (qsa_active_ && plan_.n_qsa_layers > 0);
    const bool pm_f16 = (use_flash_attn_ && qsa_use_li_op_);
    if (use_qsa && !validate_qsa_batch_plan(inp.qsa_plan, nt, pm_f16)) {
        return fail_fb("QSA plan missing or invalid for hybrid split run_batch");
    }
    const bool has_attn = (plan_.n_qsa_layers > 0 || plan_.n_full_attn_layers > 0);
    if (has_attn && inp.mask_global &&
        inp.mask_global_bytes != static_cast<size_t>(n_kv) * static_cast<size_t>(nt) * (use_flash_attn_ ? 2u : 4u)) {
        return fail_fb("mask bytes mismatch hybrid split run_batch mask shape");
    }

    ExpertCache::ScopedDecodeOwner ec_owner = cache_->acquire_decode_owner();
    if (!ec_owner) { res.error = "concurrent decode-thread violation in ExpertCache"; return res; }

    uint64_t step_syncs = 0;
    const uint64_t cur_gen = cache_->arena_generation();
    if (built_arena_gen_ != cur_gen) {
        if (has_failed_arena_gen_ && failed_arena_gen_ == cur_gen) {
            return fail_fb("hybrid split subgraph rebuild previously failed for current arena generation");
        }
        ggml_backend_synchronize(gpu_backend_);
        step_syncs++;
        if (!build_static_subgraphs()) {
            has_failed_arena_gen_ = true; failed_arena_gen_ = cur_gen; release_buffers();
            res.sync_calls = step_syncs;
            return fail_fb("failed rebuilding hybrid split static subgraphs");
        }
        has_failed_arena_gen_ = false; failed_arena_gen_ = 0;
    }

    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    if (!gpu_buft) { return fail_fb("null GPU buffer type in hybrid split run_batch"); }
    if (!batch_scratch_) { batch_scratch_ = std::make_unique<HybridBatchScratch>(); }
    HybridBatchScratch & bs = *batch_scratch_;
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(gpu_buft), 256u);
    const int32_t q_np = use_qsa ? static_cast<int32_t>(inp.qsa_plan->n_pool) : 0;
    const int32_t q_nn = use_qsa ? static_cast<int32_t>(inp.qsa_plan->n_new) : 0;
    const int32_t q_kp = use_qsa ? static_cast<int32_t>(inp.qsa_plan->kpool) : 0;
    const int32_t n_used = plan_.n_expert_used;
    const int32_t n_pos_tok = (arch.rope_mode == RopeMode::Imrope) ? 4 : 1;
    const bool do_trace = parity_trace_enabled();
    bool cap_want_resnorm = false, need_cap_lout = do_trace;
    if (inp.hidden_capture) {
        for (const auto & sp : *inp.hidden_capture) {
            if (!sp.dst) { continue; }
            if (sp.layer == -1) { cap_want_resnorm = true; }
            else if (sp.layer >= 0 || sp.layer == -2 || sp.layer == -3) { need_cap_lout = true; }
        }
    }
    const bool want_hid = (inp.hidden_out_host != nullptr) || cap_want_resnorm;

    std::string io_err;
    if (!bs.ensure_io(gpu_buft, align, n_embd_, hc_, n_vocab_, n_used, n_pos_tok, nt, n_kv, eff_n_out,
                      has_attn, plan_.has_ple_ngram, arch.ple_ngram.head_dim, arch.ple_ngram.n_heads,
                      use_qsa, q_kp, q_np, q_nn, pm_f16, use_sub_out, want_hid, use_flash_attn_, need_cap_lout, io_err)) {
        return fail_fb(io_err.c_str());
    }

    const uint64_t t0 = now_us_hyb_b();
    const size_t ne = static_cast<size_t>(n_embd_), nu = static_cast<size_t>(n_used), nts = static_cast<size_t>(nt);
    const size_t embd_b = ne * sizeof(float);
    const size_t ple_raw_total_b = static_cast<size_t>(plan_.ple_compact_bytes) * nts;
    bool ple_prefetched = false;

    auto drain_ple = [&](std::string * err_out) -> bool {
        if (!ple_prefetched) { return true; }
        ple_prefetched = false;
        const uint64_t tw0 = now_us_hyb_b();
        const bool ok = ple_table_->wait_and_gather(bs.ple_raw_host.data(), ple_raw_total_b, err_out);
        timers_.ple_wait_stall_us += (now_us_hyb_b() - tw0);
        return ok;
    };
    if (plan_.has_ple_ngram) {
        bs.ple_raw_host.resize(ple_raw_total_b);
        bs.ple_f32_host.resize(static_cast<size_t>(arch.ple_ngram.head_dim) * static_cast<size_t>(arch.ple_ngram.n_heads) * nts);
        const int64_t n_prev = std::max<int64_t>(0, arch.ple_ngram.ngram_size - 1);
        const int32_t * prev_ptr = inp.prev_tokens;
        if (!prev_ptr && n_prev > 0) {
            bs.ple_missing_prev.assign(static_cast<size_t>(n_prev) * nts, -1);
            prev_ptr = bs.ple_missing_prev.data();
        }
        hybrid::compute_qwen4_ple_rows(arch.ple_ngram, inp.token_ids, prev_ptr, nt, bs.ple_rows);
        if (ple_table_ && ple_table_->is_open() && plan_.ple_layer_idx > 0) {
            const uint64_t tp0 = now_us_hyb_b();
            if (!ple_table_->prefetch_async_i32(bs.ple_rows.data(), bs.ple_rows.size(), &res.error)) {
                res.fallback_monolithic = true; return res;
            }
            timers_.ple_prefetch_us += (now_us_hyb_b() - tp0);
            ple_prefetched = true;
        }
    }

    bool gpu_submitted = false, state_mutated = false;
    bs.uniq_acq.clear();
    auto fail_batch = [&](bool aborted, const std::string & msg) -> HybridSplitBatchResult {
        (void)drain_ple(nullptr);
        if (gpu_submitted && gpu_backend_) { ggml_backend_synchronize(gpu_backend_); step_syncs++; }
        if (!bs.uniq_acq.empty()) {
            cache_->release_acquired_slots(bs.uniq_acq.data(), static_cast<int32_t>(bs.uniq_acq.size()), nullptr, inp.step_id, false);
            bs.uniq_acq.clear();
        }
        timers_.sync_calls += step_syncs; split_timers_.sync_calls += step_syncs;
        res.ok = false; res.aborted = aborted; res.state_mutated = state_mutated;
        res.fallback_monolithic = !state_mutated && !aborted;
        res.sync_calls = step_syncs; res.error = msg;
        return res;
    };

    auto upload_ple_batch = [&](std::string & err) -> bool {
        if (!plan_.has_ple_ngram || !bs.ple_raw) { return true; }
        if (ple_prefetched) {
            if (!drain_ple(&err)) { return false; }
        } else if (ple_table_ && ple_table_->is_open()) {
            if (!ple_table_->gather_batch_i32(bs.ple_rows.data(), bs.ple_rows.size(), bs.ple_raw_host.data(), ple_raw_total_b, false, &err)) { return false; }
        } else {
            const ggml_tensor * t = model_->per_layer_tok_embd();
            if (!t || !t->data) { err = "per_layer_tok_embd data null without PleStorageTable"; return false; }
            const size_t rb = static_cast<size_t>(plan_.ple_row_bytes);
            const uint8_t * raw_base = static_cast<const uint8_t *>(t->data);
            for (size_t i = 0; i < bs.ple_rows.size(); ++i) {
                const int32_t rid = bs.ple_rows[i];
                if (rid < 0 || static_cast<int64_t>(rid) >= t->ne[1]) { err = "PLE batch row index out of bounds"; return false; }
                std::memcpy(bs.ple_raw_host.data() + i * rb, raw_base + static_cast<size_t>(rid) * rb, rb);
            }
        }
        const ggml_tensor * pt = model_->per_layer_tok_embd();
        if (!pt) { err = "missing per_layer_tok_embd"; return false; }
        const int64_t n_elems = static_cast<int64_t>(bs.ple_f32_host.size());
        if (pt->type == GGML_TYPE_F32) {
            const size_t need_b = static_cast<size_t>(n_elems) * sizeof(float);
            if (bs.ple_raw_host.size() < need_b) { err = "PLE raw host buffer too small"; return false; }
            std::memcpy(bs.ple_f32_host.data(), bs.ple_raw_host.data(), need_b);
        } else {
            const ggml_type_traits * tr = ggml_get_type_traits(pt->type);
            if (!tr || !tr->to_float) { err = std::string("missing CPU dequantizer for PLE type ") + ggml_type_name(pt->type); return false; }
            tr->to_float(bs.ple_raw_host.data(), bs.ple_f32_host.data(), n_elems);
        }
        ggml_backend_tensor_set_async(gpu_backend_, bs.ple_raw, bs.ple_f32_host.data(), 0, bs.ple_f32_host.size() * sizeof(float));
        return true;
    };

    // Upload initial HyperConn state [n_embd, hc, nt] and batch metadata once.
    bs.h_hc_init.resize(ne * static_cast<size_t>(hc_) * nts);
    for (int32_t t = 0; t < nt; ++t) {
        const float * src = inp.embd_host_f32 + static_cast<size_t>(t) * ne;
        for (int64_t c = 0; c < hc_; ++c) {
            std::memcpy(bs.h_hc_init.data() + (static_cast<size_t>(t) * static_cast<size_t>(hc_) + static_cast<size_t>(c)) * ne, src, embd_b);
        }
    }
    if (inp.hidden_capture) {
        for (auto & sp : *inp.hidden_capture) {
            if (sp.dst && sp.layer == -4) {
                sp.n_embd = n_embd_; sp.n_tokens = nt;
                sp.dst->assign(inp.embd_host_f32, inp.embd_host_f32 + nts * ne);
            }
        }
    }
    bs.h_pos.resize(static_cast<size_t>(n_pos_tok) * nts);
    for (int32_t t = 0; t < nt; ++t) {
        if (n_pos_tok == 4) {
            // IMRoPE expects plane-major [t_0..t_{nt-1}, y_0..y_{nt-1}, x_0..x_{nt-1}, e_0..e_{nt-1}].
            const size_t ti = static_cast<size_t>(t);
            bs.h_pos[ti] = bs.h_pos[nts + ti] = bs.h_pos[2u * nts + ti] = inp.positions[t];
            bs.h_pos[3u * nts + ti] = 0;
        } else { bs.h_pos[static_cast<size_t>(t)] = inp.positions[t]; }
    }
    gpu_submitted = true;
    ggml_backend_tensor_set_async(gpu_backend_, bs.hc_state, bs.h_hc_init.data(), 0, bs.h_hc_init.size() * sizeof(float));
    ggml_backend_tensor_set_async(gpu_backend_, bs.pos, bs.h_pos.data(), 0, bs.h_pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set_async(gpu_backend_, bs.kv_idx, inp.kv_slots, 0, nts * sizeof(int64_t));
    ggml_backend_tensor_set_async(gpu_backend_, bs.rs_read, &inp.rs_read_slot, 0, sizeof(int32_t));
    ggml_backend_tensor_set_async(gpu_backend_, bs.rs_write, &inp.rs_write_slot, 0, sizeof(int64_t));
    if (bs.mask && inp.mask_global && inp.mask_global_bytes > 0) {
        ggml_backend_tensor_set_async(gpu_backend_, bs.mask, inp.mask_global, 0, inp.mask_global_bytes);
    }
    if (use_sub_out) {
        ggml_backend_tensor_set_async(gpu_backend_, bs.out_ids, inp.out_ids, 0, static_cast<size_t>(eff_n_out) * sizeof(int32_t));
    }
    if (use_qsa) {
        const auto & qp = *inp.qsa_plan;
        ggml_backend_tensor_set_async(gpu_backend_, bs.qsa_pool_cells, qp.pool_cells.data(), 0, static_cast<size_t>(q_np) * sizeof(int32_t));
        ggml_backend_tensor_set_async(gpu_backend_, bs.qsa_pool_idxs, qp.pool_idxs.data(), 0, static_cast<size_t>(q_kp) * static_cast<size_t>(q_np) * sizeof(int32_t));
        if (pm_f16) { ggml_backend_tensor_set_async(gpu_backend_, bs.qsa_pool_mask, qp.pool_mask_f16.data(), 0, static_cast<size_t>(q_np) * nts * sizeof(uint16_t)); }
        else        { ggml_backend_tensor_set_async(gpu_backend_, bs.qsa_pool_mask, qp.pool_mask_f32.data(), 0, static_cast<size_t>(q_np) * nts * sizeof(float)); }
        ggml_backend_tensor_set_async(gpu_backend_, bs.qsa_tail_idxs, qp.tail_idxs.data(), 0, static_cast<size_t>(q_kp - 1) * nts * sizeof(int32_t));
        ggml_backend_tensor_set_async(gpu_backend_, bs.qsa_new_idxs, qp.new_pool_idxs.data(), 0, static_cast<size_t>(q_kp) * static_cast<size_t>(q_nn) * sizeof(int32_t));
        ggml_backend_tensor_set_async(gpu_backend_, bs.qsa_new_rep, qp.new_pool_rep.data(), 0, static_cast<size_t>(q_nn) * sizeof(int64_t));
        ggml_backend_tensor_set_async(gpu_backend_, bs.qsa_new_pos, qp.new_pool_pos.data(), 0, static_cast<size_t>(4) * static_cast<size_t>(q_nn) * sizeof(int32_t));
    }

    bs.h_topk.resize(nu * nts); bs.h_weights.resize(nu * nts);
    bs.h_moe_in.resize(ne * nts); bs.h_miss_sum.resize(ne * nts); bs.tok_hits.resize(nts);
    cache_->begin_decode_step(inp.step_id);
    const int32_t n_layers = plan_.n_layers;

    for (int32_t il = 0; il < n_layers; ++il) {
        if (inp.cancel_flag && inp.cancel_flag->load(std::memory_order_acquire)) {
            return fail_batch(true, "hybrid split run_batch cancelled");
        }
        const size_t li = static_cast<size_t>(il);
        const auto & lw = model_->layers()[li];
        const uint8_t lmode = (li < layer_mode_.size()) ? layer_mode_[li] : 1u;
        const int32_t gid = (li < layer_group_id_.size()) ? layer_group_id_[li] : -1;
        const bool is_dense = (lmode == 0u);
        const bool has_sh = (!is_dense && li < layer_has_shared_ffn_.size() && layer_has_shared_ffn_[li] != 0);
        if (arch.is_recurrent_at(il)) { timers_.gdn_layers_exec++; }
        else if (use_qsa) { timers_.qsa_layers_exec++; }
        if (plan_.has_hyperconn) { timers_.hc_mix_ops += 2; }
        if (plan_.has_ple_ngram && il == plan_.ple_layer_idx && bs.ple_raw) {
            std::string perr;
            if (!upload_ple_batch(perr)) { return fail_batch(false, perr.empty() ? "PLE batch gather/dequant failed" : perr); }
        }

        // 1. Pre-MoE attention / GDN / PLE + HC mix + router over all nt tokens.
        {
            const size_t cap = 512u;
            ggml_context * ctx = init_hb_ctx(bs.meta_pre, ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 16384u);
            if (!ctx) { return fail_batch(false, "hybrid batch pre_moe ctx alloc failed"); }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            ggml_tensor * cur_hc = bs.hc_state;
            if (arch.is_ple_at(il) && bs.ple_raw && inp.recr_store->ple_conv_layer(il)) {
                ggml_tensor * ple_emb = (bs.ple_raw->type == GGML_TYPE_F32) ? bs.ple_raw : ggml_cast(ctx, bs.ple_raw, GGML_TYPE_F32);
                if (model_->per_layer_tok_embd_scale()) { ple_emb = ggml_mul(ctx, ple_emb, model_->per_layer_tok_embd_scale()); }
                ple_emb = ggml_reshape_2d(ctx, ple_emb, arch.ple_ngram.head_dim * arch.ple_ngram.n_heads, nt);
                cur_hc = hybrid::build_ple_ngram_conv(ctx, gf, ple_emb, cur_hc, lw, arch, inp.recr_store->ple_conv_layer(il), bs.rs_read, bs.rs_write, nt, 1, il);
            }
            ggml_tensor * cur_2d = arch.hc.enabled ? nullptr : ggml_reshape_2d(ctx, cur_hc, n_embd_, nt);
            ggml_tensor * attn_in = nullptr, * attn_inj = nullptr;
            if (arch.hc.enabled) {
                auto mix = hybrid::build_hc_mix(ctx, cur_hc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, lw.hc_attn_down_inj, n_embd_, hc_, arch.norm_eps, il);
                attn_in = mix.mixed; attn_inj = mix.inject;
            } else {
                attn_in = ops::build_norm(ctx, cur_2d, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps);
            }
            ggml_build_forward_expand(gf, attn_in);
            ggml_tensor * attn_out = nullptr;
            if (arch.is_recurrent_at(il)) {
                ggml_tensor * cs = inp.recr_store->conv_layer(il), * ss = inp.recr_store->ssm_layer(il);
                if (!cs || !ss) { ggml_free(ctx); return fail_batch(false, "missing GDN state slab"); }
                attn_out = hybrid::build_gated_delta_net_layer(ctx, gf, attn_in, lw, arch, cs, ss, bs.rs_read, bs.rs_write, nt, 1, il);
            } else {
                const KvTier tier = inp.kv_paged ? inp.kv_paged->default_exec_tier() : KvTier::Gpu;
                ggml_tensor * kc = inp.kv_paged ? inp.kv_paged->k_layer(il, tier) : inp.kv_contig->k_layer(il);
                ggml_tensor * vc = inp.kv_paged ? inp.kv_paged->v_layer(il, tier) : inp.kv_contig->v_layer(il);
                ggml_tensor * kr = inp.kv_paged ? inp.kv_paged->build_k_read_view(ctx, il, tier, n_kv) : inp.kv_contig->build_k_read_view(ctx, il, n_kv);
                ggml_tensor * vr = inp.kv_paged ? inp.kv_paged->build_v_read_view(ctx, il, tier, n_kv) : inp.kv_contig->build_v_read_view(ctx, il, n_kv);
                ggml_tensor * krot = inp.kv_paged ? inp.kv_paged->k_rot_at(il) : inp.kv_contig->k_rot_at(il);
                ggml_tensor * vrot = inp.kv_paged ? inp.kv_paged->v_rot_at(il) : inp.kv_contig->v_rot_at(il);
                ggml_tensor * qsa_sel = nullptr;
                if (use_qsa && lw.indexer_q_proj && inp.recr_store->qsa_kpool_layer(il)) {
                    qsa::QsaGraphInputs qi{bs.qsa_pool_cells, bs.qsa_pool_idxs, bs.qsa_pool_mask, bs.qsa_tail_idxs,
                        bs.qsa_new_idxs, ggml_reshape_1d(ctx, bs.qsa_new_idxs, static_cast<int64_t>(q_kp) * q_nn),
                        bs.qsa_new_rep, bs.qsa_new_pos, n_kv, q_np, q_nn, q_kp,
                        std::min<int32_t>(q_np, static_cast<int32_t>(arch.indexer.top_k) / q_kp)};
                    qsa_sel = qsa::build_qsa_sel_mask(ctx, gf, attn_in, bs.pos, bs.kv_idx, inp.recr_store->qsa_kpool_layer(il),
                                                      qi, lw, arch, use_flash_attn_, qsa_use_li_op_, qsa_use_topk_mask_op_, nt, il);
                }
                attn_out = hybrid::build_qwen_gated_attention(ctx, gf, attn_in, lw, arch, bs.pos, bs.kv_idx, bs.mask, kc, vc, kr, vr, krot, vrot, use_flash_attn_, nt, il, qsa_sel);
            }
            ggml_tensor * res_after = arch.hc.enabled ? hybrid::build_hc_combine(ctx, cur_hc, attn_out, attn_inj, n_embd_, hc_, il) : ggml_add(ctx, cur_2d, attn_out);
            emit_io_copy(ctx, gf, arch.hc.enabled ? res_after : ggml_reshape_3d(ctx, res_after, n_embd_, 1, nt), bs.hc_state);
            ggml_tensor * moe_in = nullptr;
            if (arch.hc.enabled) {
                auto ffn_mix = hybrid::build_hc_mix(ctx, res_after, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, lw.hc_ffn_down_inj, n_embd_, hc_, arch.norm_eps, il);
                moe_in = ffn_mix.mixed;
                emit_io_copy(ctx, gf, ffn_mix.inject, bs.ffn_inject);
            } else {
                moe_in = ops::build_norm(ctx, res_after, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
            }
            emit_io_copy(ctx, gf, moe_in, bs.moe_in);
            if (!is_dense) {
                ggml_tensor * logits = ggml_mul_mat(ctx, lw.ffn_gate_inp, moe_in);
                if (lw.ffn_gate_inp_b) { logits = ggml_add(ctx, logits, lw.ffn_gate_inp_b); }
                ggml_tensor * probs = (arch.moe.gating == MoeGatingFunc::Softmax) ? ggml_soft_max(ctx, logits)
                                    : (arch.moe.gating == MoeGatingFunc::Sigmoid) ? ggml_sigmoid(ctx, logits)
                                    : (arch.moe.gating == MoeGatingFunc::SqrtSoftplus) ? ggml_sqrt(ctx, ggml_softplus(ctx, logits)) : logits;
                ggml_tensor * sel = ggml_argsort_top_k(ctx, probs, n_used);
                ggml_tensor * p3 = ggml_reshape_3d(ctx, probs, 1, lw.ffn_gate_inp->ne[1], nt);
                ggml_tensor * w2 = ggml_reshape_2d(ctx, ggml_get_rows(ctx, p3, sel), n_used, nt);
                if (arch.moe.gating == MoeGatingFunc::SoftmaxWeight) { w2 = ggml_soft_max(ctx, w2); }
                if (arch.moe.norm_weights) { w2 = ggml_div(ctx, w2, ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY)); }
                if (arch.moe.weights_scale != 0.0f && arch.moe.weights_scale != 1.0f) { w2 = ggml_scale(ctx, w2, arch.moe.weights_scale); }
                emit_io_copy(ctx, gf, sel, bs.topk);
                emit_io_copy(ctx, gf, w2, bs.weights);
            }
            if (!ggml_gallocr_alloc_graph(bs.gpu_pre_galloc, gf)) { ggml_free(ctx); return fail_batch(false, "hybrid batch pre_moe gallocr failed"); }
            state_mutated = true;
            if (ggml_backend_graph_compute_async(gpu_backend_, gf) != GGML_STATUS_SUCCESS) { ggml_free(ctx); return fail_batch(false, "hybrid batch pre_moe GPU compute failed"); }
            if (lmode == 1u || lmode == 3u || (do_trace && lmode == 2u)) {
                ggml_backend_tensor_get_async(gpu_backend_, bs.topk, bs.h_topk.data(), 0, nu * nts * sizeof(int32_t));
                ggml_backend_tensor_get_async(gpu_backend_, bs.weights, bs.h_weights.data(), 0, nu * nts * sizeof(float));
                if (lmode == 1u || lmode == 3u) {
                    ggml_backend_tensor_get_async(gpu_backend_, bs.moe_in, bs.h_moe_in.data(), 0, ne * nts * sizeof(float));
                }
            }
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
            ggml_free(ctx);
        }

        // 2. Deduplicate unique hit slots / miss eids across all nt tokens.
        std::vector<UniqueHit> uniq_hits;
        std::vector<MissPair> misses_s;
        uint64_t n_hit_pairs = 0, n_miss_pairs = 0;
        bs.miss_tok.clear(); bs.miss_eid.clear(); bs.miss_w.clear(); bs.uniq_acq.clear();
        if (lmode == 1u && gid >= 0) {
            const uint32_t layer_ne = cache_->layer_n_experts(il);
            bs.eid_to_slot.assign(layer_ne, -1);
            std::fill(bs.tok_hits.begin(), bs.tok_hits.end(), 0);
            misses_s.reserve(nu * nts);
            for (int32_t t = 0; t < nt; ++t) {
                for (int32_t j = 0; j < n_used; ++j) {
                    const size_t idx = static_cast<size_t>(t) * nu + static_cast<size_t>(j);
                    const int32_t eid = bs.h_topk[idx];
                    const float w = bs.h_weights[idx];
                    if (eid < 0 || static_cast<uint32_t>(eid) >= layer_ne) { misses_s.push_back({eid, t, w}); continue; }
                    int32_t mapped = bs.eid_to_slot[static_cast<size_t>(eid)];
                    if (mapped == -1) {
                        const int32_t gl_slot = cache_->lookup_and_acquire(il, eid, true);
                        if (gl_slot >= 0) {
                            bs.uniq_acq.push_back(gl_slot);
                            mapped = static_cast<int32_t>(cache_->arena_slot_index(gl_slot));
                        } else { mapped = -2; }
                        bs.eid_to_slot[static_cast<size_t>(eid)] = mapped;
                    }
                    if (mapped >= 0) {
                        auto it = std::find_if(uniq_hits.begin(), uniq_hits.end(), [&](const UniqueHit & u) { return u.slot == mapped; });
                        if (it == uniq_hits.end()) { uniq_hits.push_back(UniqueHit{mapped, {t}, {w}}); }
                        else { it->toks.push_back(t); it->ws.push_back(w); }
                        bs.tok_hits[static_cast<size_t>(t)]++; n_hit_pairs++;
                    } else { misses_s.push_back({eid, t, w}); }
                }
            }
            std::sort(uniq_hits.begin(), uniq_hits.end(), [](const UniqueHit & a, const UniqueHit & b) { return a.slot < b.slot; });
            n_miss_pairs = misses_s.size();
            res.hits += n_hit_pairs; res.misses += n_miss_pairs;
            res.unique_hit_experts += uniq_hits.size();
            res.unique_miss_experts += sort_and_pack_misses(misses_s, bs.miss_tok, bs.miss_eid, bs.miss_w);
        } else if (lmode == 2u) {
            n_hit_pairs = nu * nts; res.hits += n_hit_pairs;
        } else if (lmode == 3u) {
            misses_s.reserve(nu * nts);
            for (int32_t t = 0; t < nt; ++t) {
                for (int32_t j = 0; j < n_used; ++j) {
                    const size_t idx = static_cast<size_t>(t) * nu + static_cast<size_t>(j);
                    misses_s.push_back({bs.h_topk[idx], t, bs.h_weights[idx]});
                }
            }
            n_miss_pairs = misses_s.size(); res.misses += n_miss_pairs;
            res.unique_miss_experts += sort_and_pack_misses(misses_s, bs.miss_tok, bs.miss_eid, bs.miss_w);
        }

        // 2a. GPU branch (dense FFN / direct GPU MoE / shared FFN + unique-expert arena hits).
        bool launched_gpu_branch = false;
        if (lmode == 0u || lmode == 2u || has_sh || !uniq_hits.empty()) {
            const size_t cap = std::max<size_t>(256u, uniq_hits.size() * 24u + static_cast<size_t>(n_hit_pairs) * 8u + 160u);
            ggml_context * ctx = init_hb_ctx(bs.meta_branch, ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 16384u);
            if (!ctx) { return fail_batch(false, "hybrid batch gpu branch ctx alloc failed"); }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            if (lmode == 0u) {
                emit_io_copy(ctx, gf, ops::build_dense_ffn(ctx, bs.moe_in, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b, lw.ffn_down, lw.ffn_down_b, arch.ffn_act, il), bs.mlp_out);
            } else {
                if (has_sh) {
                    ggml_tensor * mlp = ops::build_dense_ffn(ctx, bs.moe_in, lw.ffn_gate_shexp, nullptr, lw.ffn_up_shexp, nullptr, lw.ffn_down_shexp, nullptr, arch.ffn_act, il);
                    if (lw.ffn_gate_inp_shexp) { mlp = ggml_mul(ctx, mlp, ggml_sigmoid(ctx, ggml_mul_mat(ctx, lw.ffn_gate_inp_shexp, bs.moe_in))); }
                    emit_io_copy(ctx, gf, mlp, bs.mlp_out);
                }
                if (lmode == 2u) {
                    ggml_tensor * cur3 = ggml_reshape_3d(ctx, bs.moe_in, n_embd_, 1, nt);
                    ggml_tensor * gate = nullptr, * up = nullptr;
                    if (lw.ffn_gate_up_exps) {
                        ggml_tensor * gu = ggml_mul_mat_id(ctx, lw.ffn_gate_up_exps, cur3, bs.topk);
                        const int64_t n_ff = gu->ne[0] / 2;
                        gate = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                        up = ggml_view_3d(ctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
                    } else {
                        gate = ggml_mul_mat_id(ctx, lw.ffn_gate_exps, cur3, bs.topk);
                        up = ggml_mul_mat_id(ctx, lw.ffn_up_exps, cur3, bs.topk);
                    }
                    ggml_tensor * act = ops::build_gated_activation(ctx, gate, up, arch.ffn_act);
                    ggml_tensor * down = lw.ffn_down_exps_s
                        ? ggml_mul_mat_id_ext(ctx, lw.ffn_down_exps, act, bs.topk, lw.ffn_down_exps_s, nullptr)
                        : ggml_mul_mat_id(ctx, lw.ffn_down_exps, act, bs.topk);
                    add_weighted_moe_sum(ctx, gf, down, ggml_reshape_3d(ctx, bs.weights, 1, n_used, nt), n_embd_, nt, n_used, bs.hit_sum);
                    timers_.moe_hit_launches++;
                } else if (!uniq_hits.empty()) {
                    const ExpertArenaTensors ar = cache_->arena_for_group(gid);
                    std::vector<ggml_tensor *> u_tok_t(uniq_hits.size(), nullptr), u_w_t(uniq_hits.size(), nullptr), u_sid_t(uniq_hits.size(), nullptr);
                    std::vector<size_t> o_tok(uniq_hits.size(), 0), o_w(uniq_hits.size(), 0), o_sid(uniq_hits.size(), 0);
                    size_t tmp_cur = 0;
                    for (size_t ui = 0; ui < uniq_hits.size(); ++ui) {
                        const int32_t m = static_cast<int32_t>(uniq_hits[ui].toks.size());
                        if (m > 1 && !is_seq_0_to_m(uniq_hits[ui].toks, nt)) {
                            u_tok_t[ui] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, m);
                            o_tok[ui] = align_up_hb(tmp_cur, align);
                            tmp_cur = o_tok[ui] + static_cast<size_t>(ggml_backend_buft_get_alloc_size(gpu_buft, u_tok_t[ui]));
                        }
                        u_w_t[ui] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, m);
                        o_w[ui] = align_up_hb(tmp_cur, align);
                        tmp_cur = o_w[ui] + static_cast<size_t>(ggml_backend_buft_get_alloc_size(gpu_buft, u_w_t[ui]));
                        if (ar.down_scale) {
                            u_sid_t[ui] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, m);
                            o_sid[ui] = align_up_hb(tmp_cur, align);
                            tmp_cur = o_sid[ui] + static_cast<size_t>(ggml_backend_buft_get_alloc_size(gpu_buft, u_sid_t[ui]));
                        }
                    }
                    if (!ensure_reusable_hb_buf(gpu_buft, bs.gpu_tmp_buf, bs.gpu_tmp_cap, align_up_hb(tmp_cur, align), align)) {
                        ggml_free(ctx); return fail_batch(false, "hybrid batch hit tmp alloc failed");
                    }
                    uint8_t * tb = static_cast<uint8_t *>(ggml_backend_buffer_get_base(bs.gpu_tmp_buf));
                    auto bind_up = [&](ggml_tensor * t, size_t off, const void * src, size_t nb) -> bool {
                        if (!t) { return true; }
                        if (ggml_backend_tensor_alloc(bs.gpu_tmp_buf, t, tb + off) != GGML_STATUS_SUCCESS) { return false; }
                        ggml_backend_tensor_set_async(gpu_backend_, t, src, 0, nb);
                        return true;
                    };
                    for (size_t ui = 0; ui < uniq_hits.size(); ++ui) {
                        const auto & u = uniq_hits[ui];
                        std::vector<int32_t> sids(u_sid_t[ui] ? u.toks.size() : 0u, u.slot);
                        if (!bind_up(u_tok_t[ui], o_tok[ui], u.toks.data(), u.toks.size() * sizeof(int32_t)) ||
                            !bind_up(u_w_t[ui], o_w[ui], u.ws.data(), u.ws.size() * sizeof(float)) ||
                            !bind_up(u_sid_t[ui], o_sid[ui], sids.data(), sids.size() * sizeof(int32_t))) {
                            ggml_free(ctx); return fail_batch(false, "hybrid batch hit tmp bind failed");
                        }
                    }
                    std::vector<ggml_tensor *> tok_acc(nts, nullptr);
                    for (size_t ui = 0; ui < uniq_hits.size(); ++ui) {
                        const auto & u = uniq_hits[ui];
                        const int32_t m = static_cast<int32_t>(u.toks.size());
                        const size_t s_off = static_cast<size_t>(u.slot);
                        ggml_tensor * x_u = (m == 1) ? ggml_view_2d(ctx, bs.moe_in, n_embd_, 1, bs.moe_in->nb[1], static_cast<size_t>(u.toks[0]) * bs.moe_in->nb[1])
                                          : (!u_tok_t[ui] ? bs.moe_in : ggml_get_rows(ctx, bs.moe_in, u_tok_t[ui]));
                        ggml_tensor * gate = nullptr, * up = nullptr;
                        if (ar.fused) {
                            ggml_tensor * gu = ggml_mul_mat(ctx, ggml_view_2d(ctx, ar.gate_up, ar.gate_up->ne[0], ar.gate_up->ne[1], ar.gate_up->nb[1], s_off * ar.gate_up->nb[2]), x_u);
                            const int64_t n_ff = gu->ne[0] / 2;
                            gate = ggml_view_2d(ctx, gu, n_ff, m, gu->nb[1], 0);
                            up = ggml_view_2d(ctx, gu, n_ff, m, gu->nb[1], static_cast<size_t>(n_ff) * gu->nb[0]);
                        } else {
                            gate = ggml_mul_mat(ctx, ggml_view_2d(ctx, ar.gate, ar.gate->ne[0], ar.gate->ne[1], ar.gate->nb[1], s_off * ar.gate->nb[2]), x_u);
                            up = ggml_mul_mat(ctx, ggml_view_2d(ctx, ar.up, ar.up->ne[0], ar.up->ne[1], ar.up->nb[1], s_off * ar.up->nb[2]), x_u);
                        }
                        ggml_tensor * act = ops::build_gated_activation(ctx, gate, up, arch.ffn_act);
                        ggml_tensor * down = ar.down_scale
                            ? ggml_reshape_2d(ctx, ggml_mul_mat_id_ext(ctx, ar.down, ggml_reshape_3d(ctx, act, act->ne[0], 1, m), u_sid_t[ui], ar.down_scale, nullptr), n_embd_, m)
                            : ggml_mul_mat(ctx, ggml_view_2d(ctx, ar.down, ar.down->ne[0], ar.down->ne[1], ar.down->nb[1], s_off * ar.down->nb[2]), act);
                        down = ggml_mul(ctx, down, u_w_t[ui]);
                        for (int32_t k = 0; k < m; ++k) {
                            ggml_tensor * col = ggml_view_2d(ctx, down, n_embd_, 1, down->nb[1], static_cast<size_t>(k) * down->nb[1]);
                            const size_t ti = static_cast<size_t>(u.toks[static_cast<size_t>(k)]);
                            tok_acc[ti] = tok_acc[ti] ? ggml_add(ctx, tok_acc[ti], col) : col;
                        }
                    }
                    ggml_tensor * zcol = ggml_view_2d(ctx, bs.zero_vec, n_embd_, 1, bs.zero_vec->nb[1], 0);
                    ggml_tensor * out = tok_acc[0] ? tok_acc[0] : zcol;
                    for (int32_t t = 1; t < nt; ++t) { out = ggml_concat(ctx, out, tok_acc[static_cast<size_t>(t)] ? tok_acc[static_cast<size_t>(t)] : zcol, 1); }
                    emit_io_copy(ctx, gf, out, bs.hit_sum);
                    timers_.moe_hit_launches++;
                }
            }
            if (!ggml_gallocr_alloc_graph(bs.gpu_branch_galloc, gf) ||
                ggml_backend_graph_compute_async(gpu_backend_, gf) != GGML_STATUS_SUCCESS) {
                ggml_free(ctx); return fail_batch(false, "hybrid batch GPU branch compute failed");
            }
            launched_gpu_branch = true;
            if (!overlap_cpu_gpu_) { ggml_backend_synchronize(gpu_backend_); step_syncs++; }
            ggml_free(ctx);
        }

        // 2b. CPU misses (sorted by eid for locality, preserving _z40/_z4k native repack kernels).
        if (n_miss_pairs > 0) {
            const int32_t nm = static_cast<int32_t>(n_miss_pairs);
            std::fill(bs.h_miss_sum.begin(), bs.h_miss_sum.end(), 0.0f);
            ggml_context * cctx = init_hb_ctx(bs.meta_cpu, ggml_tensor_overhead() * 96u + ggml_graph_overhead_custom(96, false) + 4096u);
            if (!cctx) { return fail_batch(false, "hybrid batch cpu miss ctx alloc failed"); }
            ggml_cgraph * cgf = ggml_new_graph_custom(cctx, 96, false);
            ggml_tensor * c_in = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, n_embd_, nt);
            ggml_tensor * c_mtok = ggml_new_tensor_1d(cctx, GGML_TYPE_I32, nm);
            ggml_tensor * c_mid = ggml_new_tensor_2d(cctx, GGML_TYPE_I32, 1, nm);
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
            const size_t c1 = align_up_hb(ggml_backend_buft_get_alloc_size(cpu_buft, c_in), 64u);
            const size_t c2 = align_up_hb(ggml_backend_buft_get_alloc_size(cpu_buft, c_mtok), 64u);
            const size_t c3 = align_up_hb(ggml_backend_buft_get_alloc_size(cpu_buft, c_mid), 64u);
            if (!ensure_reusable_hb_buf(cpu_buft, bs.cpu_tmp_buf, bs.cpu_tmp_cap, c1 + c2 + c3, 64u)) {
                ggml_free(cctx); return fail_batch(false, "hybrid batch cpu miss tmp alloc failed");
            }
            uint8_t * cb = static_cast<uint8_t *>(ggml_backend_buffer_get_base(bs.cpu_tmp_buf));
            if (ggml_backend_tensor_alloc(bs.cpu_tmp_buf, c_in, cb) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(bs.cpu_tmp_buf, c_mtok, cb + c1) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(bs.cpu_tmp_buf, c_mid, cb + c1 + c2) != GGML_STATUS_SUCCESS) {
                ggml_free(cctx); return fail_batch(false, "hybrid batch cpu miss tmp bind failed");
            }
            std::memcpy(c_in->data, bs.h_moe_in.data(), ne * nts * sizeof(float));
            std::memcpy(c_mtok->data, bs.miss_tok.data(), static_cast<size_t>(nm) * sizeof(int32_t));
            std::memcpy(c_mid->data, bs.miss_eid.data(), static_cast<size_t>(nm) * sizeof(int32_t));
            ggml_tensor * b_miss = ggml_reshape_3d(cctx, ggml_get_rows(cctx, c_in, c_mtok), n_embd_, 1, nm);
            ggml_tensor * gate = nullptr, * up = nullptr;
            if (lw.ffn_gate_up_exps) {
                ggml_tensor * gu = ops::build_moe_proj_id(cctx, lw.ffn_gate_up_exps, lw.ffn_gate_up_exps_z40, b_miss, c_mid, nullptr, lw.ffn_gate_up_exps_z4k);
                const int64_t n_ff = gu->ne[0] / 2;
                gate = ggml_view_3d(cctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                up = ggml_view_3d(cctx, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], static_cast<size_t>(n_ff) * gu->nb[0]);
            } else {
                gate = ops::build_moe_proj_id(cctx, lw.ffn_gate_exps, lw.ffn_gate_exps_z40, b_miss, c_mid, nullptr, lw.ffn_gate_exps_z4k);
                up = ops::build_moe_proj_id(cctx, lw.ffn_up_exps, lw.ffn_up_exps_z40, b_miss, c_mid, nullptr, lw.ffn_up_exps_z4k);
            }
            ggml_tensor * down = ops::build_moe_proj_id(cctx, lw.ffn_down_exps, lw.ffn_down_exps_z40, ops::build_gated_activation(cctx, gate, up, arch.ffn_act), c_mid, lw.ffn_down_exps_s, lw.ffn_down_exps_z4k);
            ggml_build_forward_expand(cgf, down);
            const bool cok = ggml_gallocr_alloc_graph(bs.cpu_galloc, cgf) && (ggml_backend_graph_compute(cpu_backend_, cgf) == GGML_STATUS_SUCCESS);
            if (cok) {
                const float * dptr = static_cast<const float *>(down->data);
                for (int32_t m = 0; m < nm; ++m) {
                    const float w = bs.miss_w[static_cast<size_t>(m)];
                    float * dst = bs.h_miss_sum.data() + static_cast<size_t>(bs.miss_tok[static_cast<size_t>(m)]) * ne;
                    const float * src = dptr + static_cast<size_t>(m) * ne;
                    for (size_t d = 0; d < ne; ++d) { dst[d] += w * src[d]; }
                }
            }
            ggml_free(cctx);
            if (!cok) { return fail_batch(false, "hybrid batch CPU miss compute failed"); }
            timers_.moe_miss_launches++;
        }

        if (!bs.uniq_acq.empty()) {
            cache_->release_acquired_slots(bs.uniq_acq.data(), static_cast<int32_t>(bs.uniq_acq.size()), nullptr, inp.step_id, true);
            bs.uniq_acq.clear();
        }
        if (launched_gpu_branch && overlap_cpu_gpu_) { ggml_backend_synchronize(gpu_backend_); step_syncs++; }
        if (lmode == 1u || lmode == 3u) {
            for (int32_t t = 0; t < nt; ++t) {
                cache_->observe_layer_decode(il, bs.h_topk.data() + static_cast<size_t>(t) * nu, n_used, (lmode == 1u) ? bs.tok_hits[static_cast<size_t>(t)] : 0, inp.step_id);
            }
        }
        if (n_miss_pairs > 0) {
            ggml_backend_tensor_set_async(gpu_backend_, bs.miss_sum, bs.h_miss_sum.data(), 0, ne * nts * sizeof(float));
        }

        // 3. Post-MoE combine (+ head stage on final layer).
        {
            const bool is_last = (il + 1 == n_layers);
            bool cap_il_lout = do_trace;
            if (inp.hidden_capture) {
                for (const auto & sp : *inp.hidden_capture) {
                    if (sp.dst && (sp.layer == il || (is_last && ((sp.layer == -2 && arch.hc.enabled) || (sp.layer == -3 && !arch.hc.enabled))))) {
                        cap_il_lout = true;
                    }
                }
            }
            const size_t cap = is_last ? 168u : 72u;
            ggml_context * ctx = init_hb_ctx(bs.meta_branch, ggml_tensor_overhead() * cap + ggml_graph_overhead_custom(cap, false) + 8192u);
            if (!ctx) { return fail_batch(false, "hybrid batch post_moe ctx alloc failed"); }
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap, false);
            ggml_tensor * moe = is_dense ? bs.mlp_out
                              : (n_hit_pairs == 0) ? bs.miss_sum
                              : (n_miss_pairs == 0) ? bs.hit_sum
                              : ggml_add(ctx, bs.hit_sum, bs.miss_sum);
            ggml_tensor * cur = (!is_dense && has_sh) ? ggml_add(ctx, moe, bs.mlp_out) : moe;
            ggml_tensor * h_next = arch.hc.enabled ? hybrid::build_hc_combine(ctx, bs.hc_state, cur, bs.ffn_inject, n_embd_, hc_, il) : ggml_add(ctx, cur, ggml_reshape_2d(ctx, bs.hc_state, n_embd_, nt));
            if (cap_il_lout && bs.cap_lout) {
                emit_io_copy(ctx, gf, arch.hc.enabled ? h_next : ggml_reshape_3d(ctx, h_next, n_embd_, 1, nt), bs.cap_lout);
            }
            if (!is_last) {
                emit_io_copy(ctx, gf, arch.hc.enabled ? h_next : ggml_reshape_3d(ctx, h_next, n_embd_, 1, nt), bs.hc_state);
            } else {
                ggml_tensor * h_sel = h_next;
                if (use_sub_out) {
                    ggml_tensor * hs = ggml_get_rows(ctx, ggml_reshape_2d(ctx, h_next, n_embd_ * hc_, nt), bs.out_ids);
                    h_sel = arch.hc.enabled ? ggml_reshape_3d(ctx, hs, n_embd_, hc_, eff_n_out) : hs;
                }
                ggml_tensor * normed = arch.hc.enabled
                    ? hybrid::build_hc_mix(ctx, h_sel, model_->hc_head_norm(), model_->hc_head_down(), model_->hc_head_up(), nullptr, nullptr, n_embd_, hc_, arch.norm_eps, -1).mixed
                    : ops::build_norm(ctx, h_sel, model_->output_norm(), nullptr, arch.norm_kind, arch.norm_eps);
                if (want_hid && bs.hidden_out) { emit_io_copy(ctx, gf, normed, bs.hidden_out); }
                ggml_tensor * lg = ggml_mul_mat(ctx, model_->output(), normed);
                if (model_->output_b()) { lg = ggml_add(ctx, lg, model_->output_b()); }
                if (arch.final_logit_softcap > 0.0f) { lg = ops::build_softcap(ctx, lg, arch.final_logit_softcap); }
                emit_io_copy(ctx, gf, lg, bs.logits);
                if (inp.want_gpu_argmax) {
                    emit_io_copy(ctx, gf, ggml_argmax(ctx, lg), bs.argmax);
                    emit_io_copy(ctx, gf, ggml_sum_rows(ctx, lg), bs.logits_sum);
                }
            }
            if (!ggml_gallocr_alloc_graph(bs.gpu_branch_galloc, gf) ||
                ggml_backend_graph_compute_async(gpu_backend_, gf) != GGML_STATUS_SUCCESS) {
                ggml_free(ctx); return fail_batch(false, "hybrid batch post_moe GPU compute failed");
            }
            const size_t lout_elems = ne * static_cast<size_t>(hc_) * nts;
            if (cap_il_lout && bs.cap_lout) {
                bs.h_cap_lout.resize(lout_elems);
                ggml_backend_tensor_get_async(gpu_backend_, bs.cap_lout, bs.h_cap_lout.data(), 0, lout_elems * sizeof(float));
            }
            float * hid_dst = nullptr;
            if (is_last) {
                if (inp.logits_host_out) { ggml_backend_tensor_get_async(gpu_backend_, bs.logits, inp.logits_host_out, 0, static_cast<size_t>(eff_n_out) * static_cast<size_t>(n_vocab_) * sizeof(float)); }
                if (want_hid && bs.hidden_out) {
                    if (inp.hidden_out_host) { hid_dst = inp.hidden_out_host; }
                    else { bs.h_hidden_tmp.resize(static_cast<size_t>(eff_n_out) * ne); hid_dst = bs.h_hidden_tmp.data(); }
                    ggml_backend_tensor_get_async(gpu_backend_, bs.hidden_out, hid_dst, 0, static_cast<size_t>(eff_n_out) * ne * sizeof(float));
                }
                if (inp.want_gpu_argmax) {
                    bs.h_argmax.resize(static_cast<size_t>(eff_n_out)); bs.h_logits_sum.resize(static_cast<size_t>(eff_n_out));
                    ggml_backend_tensor_get_async(gpu_backend_, bs.argmax, bs.h_argmax.data(), 0, static_cast<size_t>(eff_n_out) * sizeof(int32_t));
                    ggml_backend_tensor_get_async(gpu_backend_, bs.logits_sum, bs.h_logits_sum.data(), 0, static_cast<size_t>(eff_n_out) * sizeof(float));
                }
            }
            ggml_backend_synchronize(gpu_backend_);
            step_syncs++;
            ggml_free(ctx);
            if (cap_il_lout && bs.cap_lout) {
                if (inp.hidden_capture) {
                    for (auto & sp : *inp.hidden_capture) {
                        if (!sp.dst) { continue; }
                        const bool m_hc = (is_last && sp.layer == -2 && arch.hc.enabled);
                        const bool m_pn = (is_last && sp.layer == -3 && !arch.hc.enabled);
                        if (sp.layer == il || m_hc || m_pn) {
                            const bool collapse = (sp.layer == il && arch.hc.enabled && hc_ > 1);
                            const int32_t w = (collapse || m_pn) ? n_embd_ : (n_embd_ * static_cast<int32_t>(hc_));
                            sp.n_embd = w;
                            if (collapse) {
                                sp.n_tokens = nt;
                                sp.dst->assign(nts * ne, 0.0f);
                                const float inv = 1.0f / static_cast<float>(hc_);
                                for (int32_t t = 0; t < nt; ++t) {
                                    float * dst = sp.dst->data() + static_cast<size_t>(t) * ne;
                                    for (int64_t c = 0; c < hc_; ++c) {
                                        const float * src = bs.h_cap_lout.data() + (static_cast<size_t>(t) * static_cast<size_t>(hc_) + static_cast<size_t>(c)) * ne;
                                        for (size_t d = 0; d < ne; ++d) { dst[d] += inv * src[d]; }
                                    }
                                }
                            } else if ((m_hc || m_pn) && use_sub_out) {
                                sp.n_tokens = eff_n_out;
                                sp.dst->resize(static_cast<size_t>(eff_n_out) * static_cast<size_t>(w));
                                for (int32_t oi = 0; oi < eff_n_out; ++oi) {
                                    std::memcpy(sp.dst->data() + static_cast<size_t>(oi) * static_cast<size_t>(w),
                                                bs.h_cap_lout.data() + static_cast<size_t>(inp.out_ids[oi]) * static_cast<size_t>(w),
                                                static_cast<size_t>(w) * sizeof(float));
                                }
                            } else {
                                sp.n_tokens = nt;
                                *sp.dst = bs.h_cap_lout;
                            }
                        }
                    }
                }
                if (do_trace) {
                    const size_t t_off = static_cast<size_t>(nt - 1) * nu;
                    emit_layer_trace_json("hybrid_split_batch", nt, il,
                                          is_dense ? nullptr : (bs.h_topk.data() + t_off),
                                          is_dense ? nullptr : (bs.h_weights.data() + t_off),
                                          is_dense ? 0 : n_used, bs.h_cap_lout.data(), lout_elems);
                }
            }
            if (is_last && cap_want_resnorm && hid_dst && inp.hidden_capture) {
                for (auto & sp : *inp.hidden_capture) {
                    if (sp.dst && sp.layer == -1) {
                        sp.n_embd = n_embd_; sp.n_tokens = eff_n_out;
                        sp.dst->assign(hid_dst, hid_dst + static_cast<size_t>(eff_n_out) * ne);
                    }
                }
            }
        }
    }

    (void)drain_ple(nullptr);
    if (inp.want_gpu_argmax) {
        if (inp.argmax_host_out) { std::memcpy(inp.argmax_host_out, bs.h_argmax.data(), static_cast<size_t>(eff_n_out) * sizeof(int32_t)); }
        if (inp.logits_sum_host_out) { std::memcpy(inp.logits_sum_host_out, bs.h_logits_sum.data(), static_cast<size_t>(eff_n_out) * sizeof(float)); }
        res.argmax_token = bs.h_argmax.back();
        res.logits_sum = bs.h_logits_sum.back();
    }
    const uint64_t total_dt = now_us_hyb_b() - t0;
    timers_.sync_calls += step_syncs; split_timers_.sync_calls += step_syncs;
    timers_.total_decode_us += total_dt;
    timers_.batch_calls++; timers_.batch_tokens += nts;
    timers_.batch_hit_pairs += res.hits; timers_.batch_miss_pairs += res.misses;
    timers_.batch_unique_hits += res.unique_hit_experts; timers_.batch_unique_misses += res.unique_miss_experts;
    res.sync_calls = step_syncs; res.ok = true; res.state_mutated = true;
    return res;
}

} // namespace zwaan::native
