// Zwaan Native Speculative Draft Sidecar Runner (EAGLE-3 & Gemma-4 Assistant) — D-SUB-4(e).
// Implements pure-libggml encoder fusion, persistent per-seq draft KV cache, and rollback.

#include "zwaan_spec_runner.h"
#include "zwaan_admission.h"
#include "zwaan_backend_loader.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace zwaan::native::spec {

namespace {

std::string kv_key(const std::string & arch, const char * suffix) {
    return arch + "." + suffix;
}

bool get_u32_any(const NativeGgufModel & g, const std::string & k, uint32_t & out) {
    if (auto u = g.kv_u64(k)) {
        if (*u <= std::numeric_limits<uint32_t>::max()) {
            out = static_cast<uint32_t>(*u);
            return true;
        }
        return false;
    }
    if (auto v = g.kv_i64(k)) {
        if (*v >= 0 && *v <= std::numeric_limits<uint32_t>::max()) {
            out = static_cast<uint32_t>(*v);
            return true;
        }
    }
    return false;
}

bool get_f32_any(const NativeGgufModel & g, const std::string & k, float & out) {
    if (auto v = g.kv_f64(k)) {
        out = static_cast<float>(*v);
        return true;
    }
    return false;
}

bool get_bool_any(const NativeGgufModel & g, const std::string & k, bool & out) {
    if (auto v = g.kv_bool(k)) {
        out = *v;
        return true;
    }
    return false;
}

} // namespace

namespace detail {

bool check_finite(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
    }
    return true;
}

ggml_tensor * rms_norm_op(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    return w ? ggml_mul(ctx, n, w) : n;
}

bool tensor_on_host(const ggml_tensor * t) {
    return t && (!t->buffer || ggml_backend_buffer_is_host(t->buffer));
}

bool tensor_matches_backend(const ggml_tensor * t, ggml_backend_t be) {
    if (!t || !be) { return false; }
    ggml_backend_dev_t bdev = ggml_backend_get_device(be);
    if (!bdev) { return false; }
    const bool be_cpu = (ggml_backend_dev_type(bdev) == GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!t->buffer) { return be_cpu; }
    if (be_cpu && ggml_backend_buffer_is_host(t->buffer)) { return true; }
    ggml_backend_dev_t tdev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    return tdev != nullptr && tdev == bdev;
}

bool select_draft_backend(
        uint64_t             weight_bytes,
        uint64_t             kv_bytes,
        uint64_t             scratch_bytes,
        size_t               max_draft_vram_bytes,
        int32_t              n_threads,
        ggml_backend_dev_t   cpu_dev,
        ggml_backend_t       cpu_be,
        ggml_backend_dev_t & out_dev,
        ggml_backend_t &     out_be,
        bool &               out_on_gpu,
        bool &               out_owns_be) {
    out_dev = cpu_dev;
    out_be = cpu_be;
    out_on_gpu = false;
    out_owns_be = false;

    const char * dngl = std::getenv("ZWAAN_DRAFT_NGL");
    if (dngl && std::strcmp(dngl, "0") == 0) { return false; }

    ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gdev) { gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU); }
    if (!gdev) { return false; }

    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(gdev, &free_vram, &total_vram);
    const uint64_t umax = std::numeric_limits<uint64_t>::max();
    if (free_vram == 0 || total_vram == 0 ||
        weight_bytes > umax - kv_bytes || weight_bytes + kv_bytes > umax - scratch_bytes) {
        return false;
    }
    const uint64_t total_need = weight_bytes + kv_bytes + scratch_bytes;
    const size_t reserve = zwaan_dynamic_vram_floor(free_vram, total_vram, 256u, 3u, 0u, false);
    if (free_vram <= reserve || total_need > static_cast<uint64_t>(free_vram - reserve)) {
        return false;
    }
    if (max_draft_vram_bytes > 0 && total_need > static_cast<uint64_t>(max_draft_vram_bytes)) {
        return false;
    }
    ggml_backend_t gbe = ggml_backend_dev_init(gdev, nullptr);
    if (!gbe) { return false; }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gdev);
    auto set_nt = reg ? reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads")) : nullptr;
    if (set_nt && n_threads > 0) { set_nt(gbe, n_threads); }
    out_dev = gdev;
    out_be = gbe;
    out_on_gpu = true;
    out_owns_be = true;
    return true;
}

bool read_tok_embd_rows(
        const ggml_tensor * embd_t,
        const int32_t *     tokens,
        size_t              n_tokens,
        int32_t             n_embd,
        std::vector<float> & out,
        std::string &       err_out) {
    if (!embd_t || (!embd_t->buffer && !embd_t->data)) {
        err_out = "token embedding tensor missing or unallocated";
        return false;
    }
    if (n_embd <= 0 || embd_t->ne[0] != n_embd) {
        err_out = "token embedding width mismatch vs draft n_embd_target/n_embd";
        return false;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(embd_t->type);
    if (embd_t->type != GGML_TYPE_F32 && (!tr || !tr->to_float)) {
        err_out = "unsupported token embedding dtype in draft sidecar";
        return false;
    }
    const bool is_host = tensor_on_host(embd_t);
    if (is_host && !embd_t->data) {
        err_out = "host token embedding tensor has null data pointer";
        return false;
    }
    out.resize(n_tokens * static_cast<size_t>(n_embd));
    const size_t row_bytes = ggml_row_size(embd_t->type, n_embd);
    const size_t tot_bytes = ggml_nbytes(embd_t);
    if (row_bytes == 0 || row_bytes > tot_bytes) {
        err_out = "invalid token embedding row size";
        return false;
    }
    std::vector<uint8_t> row_tmp;
    if (!is_host) { row_tmp.resize(row_bytes); }
    const auto * base = is_host ? static_cast<const uint8_t *>(embd_t->data) : nullptr;
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t tid = tokens[i];
        if (tid < 0 || tid >= embd_t->ne[1]) {
            err_out = "draft token ID out of embedding vocab bounds";
            return false;
        }
        const size_t row_idx = static_cast<size_t>(tid);
        if (row_idx > tot_bytes / row_bytes || row_idx * row_bytes > tot_bytes - row_bytes) {
            err_out = "token embedding row offset out of bounds";
            return false;
        }
        const size_t off = row_idx * row_bytes;
        const uint8_t * src = nullptr;
        if (is_host) {
            src = base + off;
        } else {
            ggml_backend_tensor_get(embd_t, row_tmp.data(), off, row_bytes);
            src = row_tmp.data();
        }
        float * dst = out.data() + i * static_cast<size_t>(n_embd);
        if (embd_t->type == GGML_TYPE_F32) {
            std::memcpy(dst, src, static_cast<size_t>(n_embd) * sizeof(float));
        } else {
            tr->to_float(src, dst, n_embd);
        }
    }
    return true;
}

bool project_external_output(
        const ggml_tensor * out_w,
        const float *       rn_host,
        int32_t             n_embd,
        size_t              n_tokens,
        float *             out_logits,
        ggml_backend_t      cpu_be,
        ggml_backend_t      ext_out_be,
        ZwaanBufferPool *   pool,
        std::string &       err_out) {
    if (!out_w || !rn_host || !out_logits || n_embd <= 0 || n_tokens == 0 || out_w->ne[0] != n_embd || out_w->ne[1] <= 0) {
        err_out = "invalid args to project_external_output";
        return false;
    }
    const int64_t n_vocab = out_w->ne[1];
    // Path 1 / 2: execute directly on owning backend (CPU host or borrowed GPU device backend).
    ggml_backend_t direct_be = nullptr;
    if (tensor_matches_backend(out_w, cpu_be)) { direct_be = cpu_be; }
    else if (ext_out_be && tensor_matches_backend(out_w, ext_out_be)) { direct_be = ext_out_be; }
    if (direct_be) {
        ggml_context * c = ggml_init({ggml_tensor_overhead() * 16u + 4096u, nullptr, true});
        if (!c) { err_out = "ggml_init failed for external output projection"; return false; }
        ggml_tensor * xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_embd, static_cast<int64_t>(n_tokens));
        ggml_tensor * lg = ggml_mul_mat(c, const_cast<ggml_tensor *>(out_w), xt);
        std::vector<float> xv(rn_host, rn_host + n_tokens * static_cast<size_t>(n_embd));
        const bool ok = compute_and_extract(direct_be, c, lg, {{xt, std::move(xv)}}, {{lg, out_logits}}, err_out, pool);
        ggml_free(c);
        return ok;
    }
    // Path 3: non-host tensor without dedicated backend handle -> chunked staging via ZwaanBufferPool.
    if (!out_w->buffer) {
        err_out = "external output tensor lacks buffer backing";
        return false;
    }
    const size_t row_bytes = ggml_row_size(out_w->type, n_embd);
    if (row_bytes == 0) {
        err_out = "invalid external output row size";
        return false;
    }
    constexpr size_t kChunkBudget = size_t(16) << 20;
    const int64_t max_rows = std::max<int64_t>(1, std::min<int64_t>(n_vocab, static_cast<int64_t>(kChunkBudget / row_bytes)));
    const size_t max_bytes = static_cast<size_t>(max_rows) * row_bytes;
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu_be);
    BufferHandle stage{};
    std::vector<uint8_t> raw_fb;
    uint8_t * stage_ptr = nullptr;
    if (pool) {
        stage = pool->acquire(BufferClass::TempExecHost, cpu_buft, max_bytes, cpu_be, true, &err_out);
        if (stage.valid()) { stage_ptr = static_cast<uint8_t *>(stage.base); }
    }
    if (!stage_ptr) {
        raw_fb.resize(max_bytes);
        stage_ptr = raw_fb.data();
    }
    std::vector<float> lg_chunk;
    bool ok = true;
    for (int64_t r0 = 0; r0 < n_vocab && ok; r0 += max_rows) {
        const int64_t cr = std::min<int64_t>(max_rows, n_vocab - r0);
        const size_t cbytes = static_cast<size_t>(cr) * row_bytes;
        ggml_backend_tensor_get(out_w, stage_ptr, static_cast<size_t>(r0) * row_bytes, cbytes);
        lg_chunk.resize(static_cast<size_t>(cr) * n_tokens);
        ggml_context * c = ggml_init({ggml_tensor_overhead() * 16u + 4096u, nullptr, true});
        if (!c) { err_out = "ggml_init failed for chunked external output"; ok = false; break; }
        ggml_tensor * cw = ggml_new_tensor_2d(c, out_w->type, n_embd, cr);
        ggml_tensor * xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_embd, static_cast<int64_t>(n_tokens));
        ggml_tensor * lg = ggml_mul_mat(c, cw, xt);
        ggml_backend_buffer_t ab = ggml_backend_alloc_ctx_tensors(c, cpu_be);
        ggml_context * gc = ggml_init({ggml_tensor_overhead() * 16u + ggml_graph_overhead() + 4096u, nullptr, true});
        if (ab && gc) {
            ggml_backend_tensor_set(cw, stage_ptr, 0, cbytes);
            ggml_backend_tensor_set(xt, rn_host, 0, n_tokens * static_cast<size_t>(n_embd) * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(gc);
            ggml_build_forward_expand(gf, lg);
            if (ggml_backend_graph_compute(cpu_be, gf) == GGML_STATUS_SUCCESS) {
                ggml_backend_tensor_get(lg, lg_chunk.data(), 0, lg_chunk.size() * sizeof(float));
                for (size_t t = 0; t < n_tokens; ++t) {
                    std::memcpy(out_logits + t * static_cast<size_t>(n_vocab) + static_cast<size_t>(r0),
                                lg_chunk.data() + t * static_cast<size_t>(cr),
                                static_cast<size_t>(cr) * sizeof(float));
                }
            } else {
                err_out = "chunked external output compute failed";
                ok = false;
            }
        } else {
            err_out = "chunked external output alloc failed";
            ok = false;
        }
        if (gc) { ggml_free(gc); }
        if (ab) { ggml_backend_buffer_free(ab); }
        ggml_free(c);
    }
    if (stage.valid()) { pool->release(stage, cpu_be); }
    return ok;
}

bool compute_and_extract(
        ggml_backend_t                       be,
        ggml_context *                       ctx,
        ggml_tensor *                        root,
        const std::vector<std::pair<ggml_tensor *, std::vector<float>>> & inputs,
        const std::vector<std::pair<ggml_tensor *, float *>> &            outputs,
        std::string &                        err_out,
        ZwaanBufferPool *                    pool) {
    ggml_backend_buffer_t fallback_buf = nullptr;
    BufferHandle pooled{};
    ggml_backend_buffer_t buf = nullptr;
    if (pool) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(be);
        const size_t align = std::max<size_t>(64u, ggml_backend_buft_get_alignment(buft));
        size_t req = align;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (!t->view_src) {
                req += ggml_backend_buft_get_alloc_size(buft, t) + align;
            }
        }
        const BufferClass bcls = ggml_backend_buft_is_host(buft)
            ? BufferClass::TempExecHost : BufferClass::TempExecGpu;
        pooled = pool->acquire(bcls, buft, req, be, true, &err_out);
        if (pooled.valid() && pooled.buffer) {
            ggml_tallocr ta = ggml_tallocr_new(pooled.buffer);
            bool alloc_ok = true;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                if (!t->view_src && !t->data) {
                    if (ggml_tallocr_alloc(&ta, t) != GGML_STATUS_SUCCESS) {
                        alloc_ok = false;
                        break;
                    }
                }
            }
            if (alloc_ok) {
                // Resolve view tensors after base allocations (views can chain).
                bool progress = true;
                while (progress) {
                    progress = false;
                    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                        if (t->view_src && !t->data && t->view_src->data) {
                            if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                                alloc_ok = false;
                                break;
                            }
                            progress = true;
                        }
                    }
                    if (!alloc_ok) { break; }
                }
            }
            if (alloc_ok) {
                buf = pooled.buffer;
            } else {
                pool->release(pooled, be);
                pooled = {};
            }
        }
    }
    if (!buf) {
        fallback_buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        buf = fallback_buf;
    }
    if (!buf) {
        if (pooled.valid()) { pool->release(pooled, be); }
        err_out = "ggml_backend_alloc_ctx_tensors failed for draft graph";
        return false;
    }
    for (const auto & kv : inputs) {
        if (kv.first && !kv.second.empty()) {
            ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(float));
        }
    }
    ggml_context * gctx = ggml_init({ggml_tensor_overhead() * 16u + ggml_graph_overhead() + 4096u, nullptr, true});
    if (!gctx) {
        if (fallback_buf) { ggml_backend_buffer_free(fallback_buf); }
        if (pooled.valid()) { pool->release(pooled, be); }
        err_out = "ggml_init failed for draft cgraph";
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph(gctx);
    if (root) { ggml_build_forward_expand(gf, root); }
    for (const auto & kv : outputs) {
        if (kv.first) { ggml_build_forward_expand(gf, kv.first); }
    }
    const ggml_status st = ggml_backend_graph_compute(be, gf);
    if (st == GGML_STATUS_SUCCESS) {
        for (const auto & kv : outputs) {
            if (kv.first && kv.second) {
                const size_t nbytes = static_cast<size_t>(ggml_nelements(kv.first)) * sizeof(float);
                ggml_backend_tensor_get(kv.first, kv.second, 0, nbytes);
            }
        }
    } else {
        err_out = "ggml_backend_graph_compute failed for draft graph";
    }
    ggml_free(gctx);
    if (fallback_buf) { ggml_backend_buffer_free(fallback_buf); }
    if (pooled.valid()) { pool->release(pooled, be); }
    return st == GGML_STATUS_SUCCESS;
}

bool build_causal_mask_f32(
        size_t               n_tokens,
        const int32_t *      positions,
        int32_t              n_kv_total,
        int32_t              swa_window,
        std::vector<float> & mask_out) {
    mask_out.assign(static_cast<size_t>(n_kv_total) * n_tokens, -INFINITY);
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t p = positions[i];
        const int32_t p_min = (swa_window > 0) ? std::max<int32_t>(0, p - swa_window + 1) : 0;
        const int32_t p_max = std::min<int32_t>(p, n_kv_total - 1);
        for (int32_t c = p_min; c <= p_max; ++c) {
            mask_out[i * static_cast<size_t>(n_kv_total) + static_cast<size_t>(c)] = 0.0f;
        }
    }
    return true;
}

} // namespace detail

SpecDraftRunner::~SpecDraftRunner() {
    free_resources();
}

void SpecDraftRunner::free_resources() {
    pool_.destroy_all();
    if (wbuf_) { ggml_backend_buffer_free(wbuf_); wbuf_ = nullptr; }
    if (wctx_) { ggml_free(wctx_); wctx_ = nullptr; }
    if (owns_exec_be_ && exec_be_) { ggml_backend_free(exec_be_); }
    exec_be_ = nullptr;
    exec_dev_ = nullptr;
    owns_exec_be_ = false;
    use_gpu_ = false;
    if (ext_out_be_) { ggml_backend_free(ext_out_be_); ext_out_be_ = nullptr; }
    if (cpu_be_) { ggml_backend_free(cpu_be_); cpu_be_ = nullptr; }
    cpu_dev_ = nullptr;
    gguf_.reset();
    tok_embd_ = output_ = output_norm_ = enc_output_norm_ = fc_ = d2t_ = nullptr;
    top_rope_freqs_ = nextn_proj_pre_ = nextn_proj_post_ = nullptr;
    ext_tok_embd_ = ext_output_ = nullptr;
    d2t_host_.clear();
    layers_.clear();
    seqs_.clear();
}

bool SpecDraftRunner::fetch_tensor(const char * name, bool required, ggml_tensor * & out, std::string & err_out) {
    out = nullptr;
    const TensorDesc * meta = gguf_->find_tensor(name);
    if (!meta) {
        if (required) {
            err_out = std::string("missing required draft tensor: ") + name;
            return false;
        }
        return true;
    }
    ggml_tensor * t = ggml_new_tensor(
        wctx_,
        static_cast<ggml_type>(meta->quant.type_id),
        static_cast<int>(meta->n_dims),
        meta->ne.data());
    if (!t) {
        err_out = std::string("ggml_new_tensor failed for ") + name;
        return false;
    }
    ggml_set_name(t, name);
    out = t;
    return true;
}

SpecStatus SpecDraftRunner::load(
        const std::string &                gguf_path,
        const SpecConfig &                 cfg,
        const ggml_tensor *                target_tok_embd,
        const ggml_tensor *                target_output,
        std::unique_ptr<SpecDraftRunner> & out,
        std::string &                      err_out) {
    out.reset();
    if (gguf_path.empty()) {
        err_out = "empty draft GGUF path";
        return SpecStatus::InvalidArgument;
    }
    ensure_ggml_backends_loaded();
    auto runner = std::make_unique<SpecDraftRunner>();
    runner->cfg_.n_ctx = cfg.n_ctx > 0 ? cfg.n_ctx : 512;
    runner->cfg_.n_seq_max = cfg.n_seq_max > 0 ? cfg.n_seq_max : 1;
    runner->cfg_.n_threads = cfg.n_threads > 0 ? cfg.n_threads : 2;
    runner->cfg_.max_draft_vram_bytes = cfg.max_draft_vram_bytes;
    runner->ext_tok_embd_ = target_tok_embd;
    runner->ext_output_ = target_output;

    LoaderOptions lopt{};
    lopt.map_tensors = true;
    LoaderError lerr = NativeGgufModel::open(gguf_path, lopt, runner->gguf_);
    if (!lerr.ok() || !runner->gguf_) {
        err_out = "failed to open draft GGUF: " + lerr.message;
        return SpecStatus::InvalidArgument;
    }
    const auto & g = *runner->gguf_;
    const auto arch_opt = g.kv_string("general.architecture");
    if (!arch_opt || arch_opt->empty()) {
        err_out = "draft GGUF missing general.architecture";
        return SpecStatus::InvalidArgument;
    }
    const std::string arch_s = *arch_opt;
    auto & info = runner->info_;
    info.arch_name = arch_s;
    if (arch_s == "eagle3") {
        info.arch = ZWAAN_SPEC_ARCH_EAGLE3;
    } else if (arch_s == "gemma4-assistant" || arch_s == "gemma4_assistant") {
        info.arch = ZWAAN_SPEC_ARCH_GEMMA4_ASSISTANT;
    } else {
        err_out = "unsupported speculative draft architecture: " + arch_s;
        return SpecStatus::Unsupported;
    }

    uint32_t n_embd = 0, n_layer = 0, n_head = 0, n_head_kv = 0, n_ff = 0, head_dim = 0;
    if (!get_u32_any(g, kv_key(arch_s, "embedding_length"), n_embd) || n_embd == 0 ||
        !get_u32_any(g, kv_key(arch_s, "block_count"), n_layer) || n_layer == 0 ||
        !get_u32_any(g, kv_key(arch_s, "attention.head_count"), n_head) || n_head == 0) {
        err_out = "draft GGUF missing required geometry metadata";
        return SpecStatus::InvalidArgument;
    }
    if (!get_u32_any(g, kv_key(arch_s, "attention.head_count_kv"), n_head_kv) || n_head_kv == 0) {
        n_head_kv = n_head;
    }
    if (!get_u32_any(g, kv_key(arch_s, "attention.key_length"), head_dim) || head_dim == 0) {
        head_dim = n_embd / n_head;
    }
    if (head_dim == 0 || (n_head % n_head_kv) != 0) {
        err_out = "invalid draft attention head geometry";
        return SpecStatus::InvalidArgument;
    }
    if (!get_u32_any(g, kv_key(arch_s, "feed_forward_length"), n_ff) || n_ff == 0) {
        n_ff = n_embd * 4u;
    }
    info.n_embd = static_cast<int32_t>(n_embd);
    info.n_layers = static_cast<int32_t>(n_layer);
    info.n_head = static_cast<int32_t>(n_head);
    info.n_head_kv = static_cast<int32_t>(n_head_kv);
    info.head_dim = static_cast<int32_t>(head_dim);
    info.n_ff = static_cast<int32_t>(n_ff);
    get_f32_any(g, kv_key(arch_s, "attention.layer_norm_rms_epsilon"), info.rms_eps);
    get_f32_any(g, kv_key(arch_s, "rope.freq_base"), info.rope_freq_base);
    if (!get_f32_any(g, kv_key(arch_s, "rope.freq_base_swa"), info.rope_freq_base_swa)) {
        info.rope_freq_base_swa = info.rope_freq_base;
    }
    uint32_t rdim = 0;
    get_u32_any(g, kv_key(arch_s, "rope.dimension_count"), rdim);
    if (rdim > 0 && (rdim > head_dim || (rdim % 2u) != 0u)) {
        err_out = "invalid draft rope.dimension_count (must be even and <= head_dim)";
        return SpecStatus::InvalidArgument;
    }
    info.rope_dim = (rdim > 0) ? static_cast<int32_t>(rdim) : info.head_dim;
    const std::string rsp = kv_key(arch_s, "rope.scaling.");
    const std::string rtype = g.kv_string(rsp + "type").value_or("");
    if (rtype == "yarn") {
        const float factor = static_cast<float>(g.kv_f64(rsp + "factor").value_or(0.0));
        if (!(factor > 0.0f)) { err_out = "draft yarn rope scaling requires factor > 0"; return SpecStatus::InvalidArgument; }
        info.rope_freq_scale = 1.0f / factor;
        uint32_t orig_ctx = 0;
        if (!get_u32_any(g, rsp + "original_context_length", orig_ctx) || orig_ctx == 0) {
            get_u32_any(g, kv_key(arch_s, "context_length"), orig_ctx);
        }
        info.rope_n_ctx_orig = static_cast<int32_t>(orig_ctx);
        const float raw_ext = static_cast<float>(g.kv_f64(rsp + "yarn_ext_factor").value_or(-1.0));
        info.rope_ext_factor = (raw_ext >= 0.0f) ? raw_ext : 1.0f;
        const float log_mul = static_cast<float>(g.kv_f64(rsp + "yarn_log_multiplier").value_or(0.0));
        const float raw_yaf = static_cast<float>(g.kv_f64(rsp + "yarn_attn_factor").value_or(-1.0));
        const float base_af = static_cast<float>(g.kv_f64(rsp + "attn_factor").value_or(1.0));
        auto get_mscale = [](float s, float ms) {
            return s <= 1.0f ? 1.0f : (0.1f * ms * std::log(s) + 1.0f);
        };
        float yaf = 1.0f;
        if (info.rope_ext_factor == 0.0f) {
            yaf = (raw_yaf >= 0.0f) ? raw_yaf : 1.0f;
        } else if (log_mul != 0.0f) {
            yaf = get_mscale(factor, 1.0f) / get_mscale(factor, log_mul);
        } else {
            yaf = get_mscale(factor, 1.0f);
        }
        // Cancel ggml_rope_ext's internal (1 + 0.1*log(factor)) per zwaan_arch_desc.cpp:623-627.
        if (info.rope_ext_factor != 0.0f) {
            yaf *= 1.0f / (1.0f + 0.1f * std::log(factor));
        }
        info.rope_attn_factor = yaf * base_af;
        info.rope_beta_fast = static_cast<float>(g.kv_f64(rsp + "yarn_beta_fast").value_or(32.0));
        info.rope_beta_slow = static_cast<float>(g.kv_f64(rsp + "yarn_beta_slow").value_or(1.0));
    } else if (!rtype.empty() && rtype != "none") {
        err_out = "unsupported draft rope.scaling.type: " + rtype;
        return SpecStatus::Unsupported;
    }

    if (info.arch == ZWAAN_SPEC_ARCH_EAGLE3) {
        if (info.n_layers != 1) {
            err_out = "EAGLE3 requires block_count == 1";
            return SpecStatus::InvalidArgument;
        }
        // Match upstream llama.cpp 1579b02 (%s.target_layers) first, fallback to legacy extract_layers.
        auto ext_l = g.kv_i64_array(kv_key(arch_s, "target_layers"));
        if (ext_l) {
            info.extract_layers_source = "target_layers";
        } else {
            ext_l = g.kv_i64_array(kv_key(arch_s, "extract_layers"));
            if (ext_l) { info.extract_layers_source = "extract_layers"; }
        }
        if (!ext_l || ext_l->size() != 3u) {
            err_out = "EAGLE3 requires exactly 3 entries in target_layers (or legacy extract_layers)";
            return SpecStatus::InvalidArgument;
        }
        info.n_extract_layers = 3;
        for (int i = 0; i < 3; ++i) {
            if ((*ext_l)[static_cast<size_t>(i)] < 0) {
                err_out = "EAGLE3 extract_layers entry must be non-negative";
                return SpecStatus::InvalidArgument;
            }
            info.extract_layers[i] = static_cast<int32_t>((*ext_l)[static_cast<size_t>(i)]);
        }
        uint32_t n_tgt = 0;
        if (!get_u32_any(g, kv_key(arch_s, "target_hidden_size"), n_tgt) || n_tgt == 0) {
            n_tgt = n_embd;
        }
        info.n_embd_target = static_cast<int32_t>(n_tgt);
        get_bool_any(g, kv_key(arch_s, "norm_before_residual"), info.norm_before_residual);
        get_bool_any(g, kv_key(arch_s, "norm_before_fc"), info.norm_before_fc);
        info.is_swa_layer.assign(n_layer, 0u);
        info.layer_head_dims.assign(n_layer, info.head_dim);
    } else {
        uint32_t n_out = 0;
        if (!get_u32_any(g, kv_key(arch_s, "embedding_length_out"), n_out) || n_out == 0 || n_out == n_embd) {
            err_out = "gemma4-assistant requires embedding_length_out != embedding_length";
            return SpecStatus::InvalidArgument;
        }
        info.n_embd_target = static_cast<int32_t>(n_out);
        uint32_t swa = 0, hd_swa = 0;
        get_u32_any(g, kv_key(arch_s, "attention.sliding_window"), swa);
        info.sliding_window = static_cast<int32_t>(swa);
        if (!get_u32_any(g, kv_key(arch_s, "attention.key_length_swa"), hd_swa) || hd_swa == 0) {
            hd_swa = head_dim;
        }
        info.head_dim_swa = static_cast<int32_t>(hd_swa);
        const auto swa_pat = g.kv_i64_array(kv_key(arch_s, "attention.sliding_window_pattern"));
        if (swa_pat && swa_pat->size() == n_layer) {
            info.is_swa_layer.resize(n_layer, 0u);
            for (size_t i = 0; i < n_layer; ++i) {
                info.is_swa_layer[i] = (*swa_pat)[i] != 0 ? 1u : 0u;
            }
        } else {
            info.is_swa_layer.assign(n_layer, 0u);
        }
        info.layer_head_dims.resize(n_layer);
        for (size_t i = 0; i < n_layer; ++i) {
            info.layer_head_dims[i] = info.is_swa_layer[i] ? info.head_dim_swa : info.head_dim;
        }
    }

    // Saturating memory admission check before allocating any weight or KV buffers.
    uint64_t wbytes = 0;
    for (const auto & tm : g.tensors()) {
        if (wbytes > std::numeric_limits<uint64_t>::max() - tm.nbytes) {
            err_out = "draft weight byte calculation overflow";
            return SpecStatus::AdmissionRejected;
        }
        wbytes += tm.nbytes;
    }
    uint64_t kv_per_seq = 0;
    for (int32_t il = 0; il < info.n_layers; ++il) {
        const uint64_t lhd = static_cast<uint64_t>(info.layer_head_dims[static_cast<size_t>(il)]);
        const uint64_t lkv = 2u * static_cast<uint64_t>(runner->cfg_.n_ctx) * static_cast<uint64_t>(info.n_head_kv) * lhd * sizeof(float);
        if (kv_per_seq > std::numeric_limits<uint64_t>::max() - lkv) {
            err_out = "draft KV byte calculation overflow";
            return SpecStatus::AdmissionRejected;
        }
        kv_per_seq += lkv;
    }
    if (kv_per_seq > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(runner->cfg_.n_seq_max)) {
        err_out = "draft KV byte calculation overflow";
        return SpecStatus::AdmissionRejected;
    }
    const uint64_t kv_total = kv_per_seq * static_cast<uint64_t>(runner->cfg_.n_seq_max);
    info.weight_bytes = wbytes;
    info.kv_bytes = kv_total;
    if (runner->cfg_.max_draft_vram_bytes > 0 &&
        (wbytes > runner->cfg_.max_draft_vram_bytes ||
         kv_total > runner->cfg_.max_draft_vram_bytes - wbytes)) {
        err_out = "draft model exceeds max_draft_vram_bytes admission cap";
        return SpecStatus::AdmissionRejected;
    }

    runner->cpu_dev_ = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    runner->cpu_be_ = runner->cpu_dev_ ? ggml_backend_dev_init(runner->cpu_dev_, nullptr) : nullptr;
    if (!runner->cpu_be_) {
        err_out = "failed to initialize GGML CPU backend for draft sidecar";
        return SpecStatus::InternalError;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(runner->cpu_dev_);
    auto set_nt = reg ? reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads")) : nullptr;
    if (set_nt) { set_nt(runner->cpu_be_, runner->cfg_.n_threads); }
    const uint64_t scratch_est = static_cast<uint64_t>(info.n_embd) * 64u * sizeof(float);
    detail::select_draft_backend(
        wbytes, kv_total, scratch_est, runner->cfg_.max_draft_vram_bytes, runner->cfg_.n_threads,
        runner->cpu_dev_, runner->cpu_be_, runner->exec_dev_, runner->exec_be_,
        runner->use_gpu_, runner->owns_exec_be_);

    const size_t n_tensors = g.tensors().size() + 8u;
    runner->wctx_ = ggml_init({ggml_tensor_overhead() * n_tensors + 4096u, nullptr, true});
    if (!runner->wctx_) {
        err_out = "ggml_init failed for draft weights";
        return SpecStatus::OutOfMemory;
    }

    auto need = [&](const char * name, bool req, ggml_tensor * & t) {
        return runner->fetch_tensor(name, req, t, err_out);
    };
    if (!need("output_norm.weight", true, runner->output_norm_) ||
        !need("token_embd.weight", info.arch == ZWAAN_SPEC_ARCH_GEMMA4_ASSISTANT, runner->tok_embd_) ||
        !need("output.weight", false, runner->output_)) {
        return SpecStatus::InvalidArgument;
    }
    if (info.arch == ZWAAN_SPEC_ARCH_EAGLE3) {
        if (!need("fc.weight", true, runner->fc_) ||
            !need("enc.output_norm.weight", info.norm_before_fc, runner->enc_output_norm_) ||
            !need("d2t", false, runner->d2t_)) {
            return SpecStatus::InvalidArgument;
        }
        if (runner->fc_->ne[0] != static_cast<int64_t>(info.n_embd_target) * 3 ||
            runner->fc_->ne[1] != info.n_embd) {
            err_out = "EAGLE3 fc.weight shape mismatch vs 3*target_hidden_size -> n_embd";
            return SpecStatus::InvalidArgument;
        }
    } else {
        if (!need("nextn.pre_projection.weight", false, runner->nextn_proj_pre_)) {
            return SpecStatus::InvalidArgument;
        }
        if (!runner->nextn_proj_pre_ && !need("blk.0.nextn.pre_projection.weight", true, runner->nextn_proj_pre_)) {
            return SpecStatus::InvalidArgument;
        }
        if (!need("nextn.post_projection.weight", true, runner->nextn_proj_post_) ||
            !need("rope_freqs.weight", false, runner->top_rope_freqs_)) {
            return SpecStatus::InvalidArgument;
        }
        if (!runner->output_) { runner->output_ = runner->tok_embd_; }
    }

    info.has_own_tok_embd = (runner->tok_embd_ != nullptr);
    info.has_own_output = (runner->output_ != nullptr);
    info.has_d2t = (runner->d2t_ != nullptr);

    runner->layers_.resize(static_cast<size_t>(info.n_layers));
    info.layer_has_own_kv.assign(static_cast<size_t>(info.n_layers), 0u);
    char nb[96];
    for (int i = 0; i < info.n_layers; ++i) {
        auto & lw = runner->layers_[static_cast<size_t>(i)];
        auto tn = [&](const char * suf) -> const char * {
            std::snprintf(nb, sizeof(nb), "blk.%d.%s", i, suf);
            return nb;
        };
        const bool is_e3 = (info.arch == ZWAAN_SPEC_ARCH_EAGLE3);
        if (!need(tn("attn_norm.weight"), true, lw.attn_norm) ||
            !need(tn("attn_norm_2.weight"), is_e3, lw.attn_norm_2) ||
            !need(tn("attn_q_norm.weight"), !is_e3, lw.attn_q_norm) ||
            !need(tn("post_attention_norm.weight"), !is_e3, lw.attn_post_norm) ||
            !need(tn("attn_q.weight"), true, lw.wq) ||
            !need(tn("attn_k.weight"), is_e3, lw.wk) ||
            !need(tn("attn_v.weight"), is_e3, lw.wv) ||
            !need(tn("attn_output.weight"), true, lw.wo) ||
            !need(tn("rope_freqs.weight"), false, lw.rope_freqs) ||
            !need(tn("ffn_norm.weight"), true, lw.ffn_norm) ||
            !need(tn("ffn_gate.weight"), true, lw.ffn_gate) ||
            !need(tn("ffn_up.weight"), true, lw.ffn_up) ||
            !need(tn("ffn_down.weight"), true, lw.ffn_down) ||
            !need(tn("post_ffw_norm.weight"), !is_e3, lw.ffn_post_norm) ||
            !need(tn("layer_output_scale.weight"), !is_e3, lw.out_scale)) {
            return SpecStatus::InvalidArgument;
        }
        if (!lw.rope_freqs && !is_e3) { lw.rope_freqs = runner->top_rope_freqs_; }
        info.layer_has_own_kv[static_cast<size_t>(i)] = (lw.wk && lw.wv) ? 1u : 0u;
        if (is_e3 && lw.wq->ne[0] != static_cast<int64_t>(info.n_embd) * 2) {
            err_out = "EAGLE3 blk.0.attn_q.weight input width must equal 2 * n_embd";
            return SpecStatus::InvalidArgument;
        }
        if (!is_e3) {
            const int64_t exp_q = static_cast<int64_t>(info.layer_head_dims[static_cast<size_t>(i)]) * info.n_head;
            if (lw.wq->ne[1] != exp_q) {
                err_out = "gemma4-assistant attn_q.weight shape mismatch vs layer head_dim";
                return SpecStatus::InvalidArgument;
            }
        }
    }

    runner->wbuf_ = ggml_backend_alloc_ctx_tensors(runner->wctx_, runner->exec_be_);
    if (!runner->wbuf_) {
        err_out = "failed to allocate draft weight buffer";
        return SpecStatus::OutOfMemory;
    }
    if (!runner->output_ && runner->ext_output_ &&
        !detail::tensor_matches_backend(runner->ext_output_, runner->exec_be_) &&
        !detail::tensor_on_host(runner->ext_output_) && runner->ext_output_->buffer) {
        ggml_backend_dev_t odev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(runner->ext_output_->buffer));
        if (odev) { runner->ext_out_be_ = ggml_backend_dev_init(odev, nullptr); }
    }
    for (ggml_tensor * t = ggml_get_first_tensor(runner->wctx_); t; t = ggml_get_next_tensor(runner->wctx_, t)) {
        const TensorDesc * meta = g.find_tensor(t->name);
        if (!meta) { continue; }
        const size_t nbytes = ggml_nbytes(t);
        std::vector<uint8_t> raw(nbytes);
        LoaderError rerr = g.read_tensor_bytes(*meta, raw.data(), raw.size());
        if (!rerr.ok()) {
            err_out = std::string("failed to read draft tensor bytes: ") + t->name + " (" + rerr.message + ")";
            return SpecStatus::InvalidArgument;
        }
        ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
    }

    const ggml_tensor * eff_out = runner->output_ ? runner->output_ : runner->ext_output_;
    info.n_draft_vocab = eff_out ? static_cast<int32_t>(eff_out->ne[1]) : 0;
    uint32_t meta_vocab = 0;
    get_u32_any(g, kv_key(arch_s, "vocab_size"), meta_vocab);
    info.n_vocab = meta_vocab > 0 ? static_cast<int32_t>(meta_vocab) : info.n_draft_vocab;

    if (runner->d2t_) {
        if (runner->d2t_->type != GGML_TYPE_I64 || runner->d2t_->ne[0] != info.n_draft_vocab) {
            err_out = "EAGLE3 d2t must be I64[n_draft_vocab]";
            return SpecStatus::InvalidArgument;
        }
        runner->d2t_host_.resize(static_cast<size_t>(info.n_draft_vocab));
        ggml_backend_tensor_get(runner->d2t_, runner->d2t_host_.data(), 0,
                                runner->d2t_host_.size() * sizeof(int64_t));
        if (info.n_vocab < info.n_draft_vocab) {
            err_out = "EAGLE3 vocab_size smaller than d2t draft_vocab_size";
            return SpecStatus::InvalidArgument;
        }
        for (int64_t idx : runner->d2t_host_) {
            if (idx < 0 || idx >= info.n_vocab) {
                err_out = "EAGLE3 d2t index out of target vocab range";
                return SpecStatus::InvalidArgument;
            }
        }
    }

    runner->seqs_.resize(static_cast<size_t>(runner->cfg_.n_seq_max));
    for (auto & s : runner->seqs_) {
        s.k.resize(static_cast<size_t>(info.n_layers));
        s.v.resize(static_cast<size_t>(info.n_layers));
        for (int32_t il = 0; il < info.n_layers; ++il) {
            if (!info.layer_has_own_kv[static_cast<size_t>(il)]) { continue; }
            const size_t kv_elems = static_cast<size_t>(runner->cfg_.n_ctx) *
                static_cast<size_t>(info.n_head_kv) * static_cast<size_t>(info.layer_head_dims[static_cast<size_t>(il)]);
            s.k[static_cast<size_t>(il)].assign(kv_elems, 0.0f);
            s.v[static_cast<size_t>(il)].assign(kv_elems, 0.0f);
        }
    }
    out = std::move(runner);
    return SpecStatus::Ok;
}

SpecStatus SpecDraftRunner::encode_features(
        int32_t       seq_id,
        const float * target_hidden,
        size_t        n_tokens,
        size_t        n_embd_in,
        float *       out_g_embd,
        size_t        out_g_len,
        std::string & err_out) {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max || !target_hidden || !out_g_embd || n_tokens == 0) {
        err_out = "invalid arguments to SpecDraftRunner::encode_features";
        return SpecStatus::InvalidArgument;
    }
    if (info_.arch == ZWAAN_SPEC_ARCH_GEMMA4_ASSISTANT) {
        const size_t exp = static_cast<size_t>(info_.n_embd_target);
        if (n_embd_in != exp || out_g_len < n_tokens * exp) {
            err_out = "gemma4-assistant encode_features shape mismatch";
            return SpecStatus::InvalidArgument;
        }
        if (!detail::check_finite(target_hidden, n_tokens * exp)) {
            err_out = "non-finite target hidden features";
            return SpecStatus::InvalidArgument;
        }
        std::memcpy(out_g_embd, target_hidden, n_tokens * exp * sizeof(float));
        return SpecStatus::Ok;
    }
    const size_t exp_in = static_cast<size_t>(info_.n_embd_target) * 3u;
    const size_t exp_out = static_cast<size_t>(info_.n_embd);
    if (n_embd_in != exp_in || out_g_len < n_tokens * exp_out) {
        err_out = "EAGLE3 encode_features shape mismatch";
        return SpecStatus::InvalidArgument;
    }
    if (!detail::check_finite(target_hidden, n_tokens * exp_in)) {
        err_out = "non-finite target hidden features";
        return SpecStatus::InvalidArgument;
    }
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 32u + 4096u, nullptr, true});
    if (!ctx) { err_out = "ggml_init failed"; return SpecStatus::OutOfMemory; }
    ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, static_cast<int64_t>(exp_in), static_cast<int64_t>(n_tokens));
    ggml_tensor * cur = info_.norm_before_fc ? detail::rms_norm_op(ctx, inp, enc_output_norm_, info_.rms_eps) : inp;
    cur = ggml_mul_mat(ctx, fc_, cur);
    std::vector<float> in_vec(target_hidden, target_hidden + n_tokens * exp_in);
    const bool ok = detail::compute_and_extract(exec_be_, ctx, cur, {{inp, std::move(in_vec)}}, {{cur, out_g_embd}}, err_out, &pool_);
    ggml_free(ctx);
    if (!ok) { return SpecStatus::InternalError; }
    if (!detail::check_finite(out_g_embd, n_tokens * exp_out)) {
        err_out = "non-finite EAGLE3 encoder output";
        return SpecStatus::InternalError;
    }
    return SpecStatus::Ok;
}

SpecStatus SpecDraftRunner::draft_step(
        int32_t                  seq_id,
        const int32_t *          tokens,
        const int32_t *          positions,
        size_t                   n_tokens,
        const float *            g_embd,
        size_t                   g_embd_len,
        float *                  out_logits,
        size_t                   out_logits_len,
        float *                  out_h_next,
        size_t                   out_h_next_len,
        std::string &            err_out,
        const SharedKvProvider * shared_kv) {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max || !tokens || !positions || !g_embd || n_tokens == 0) {
        err_out = "invalid arguments to SpecDraftRunner::draft_step";
        return SpecStatus::InvalidArgument;
    }
    const size_t exp_g = (info_.arch == ZWAAN_SPEC_ARCH_EAGLE3)
        ? static_cast<size_t>(info_.n_embd)
        : static_cast<size_t>(info_.n_embd_target);
    if (g_embd_len < n_tokens * exp_g || !detail::check_finite(g_embd, n_tokens * exp_g)) {
        err_out = "invalid or non-finite g_embd input to draft_step";
        return SpecStatus::InvalidArgument;
    }
    SeqKv & skv = seqs_[static_cast<size_t>(seq_id)];
    return (info_.arch == ZWAAN_SPEC_ARCH_EAGLE3)
        ? run_eagle3_step(skv, tokens, positions, n_tokens, g_embd, out_logits, out_logits_len, out_h_next, out_h_next_len, err_out)
        : run_gemma4_step(skv, tokens, positions, n_tokens, g_embd, out_logits, out_logits_len, out_h_next, out_h_next_len, err_out, shared_kv);
}

SpecStatus SpecDraftRunner::rollback_seq(int32_t seq_id, int32_t n_past, int32_t * out_pos_max, std::string & err_out) {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max || n_past < 0) {
        err_out = "invalid seq_id or negative n_past in draft rollback";
        return SpecStatus::InvalidArgument;
    }
    SeqKv & skv = seqs_[static_cast<size_t>(seq_id)];
    if (n_past < skv.n_used) {
        for (int il = 0; il < info_.n_layers; ++il) {
            if (skv.k[static_cast<size_t>(il)].empty()) { continue; }
            const int32_t lhd = info_.layer_head_dims[static_cast<size_t>(il)];
            const size_t kv_stride = static_cast<size_t>(info_.n_head_kv) * static_cast<size_t>(lhd);
            const size_t beg = static_cast<size_t>(n_past) * kv_stride;
            const size_t end = static_cast<size_t>(skv.n_used) * kv_stride;
            std::fill(skv.k[static_cast<size_t>(il)].begin() + static_cast<std::ptrdiff_t>(beg),
                      skv.k[static_cast<size_t>(il)].begin() + static_cast<std::ptrdiff_t>(end), 0.0f);
            std::fill(skv.v[static_cast<size_t>(il)].begin() + static_cast<std::ptrdiff_t>(beg),
                      skv.v[static_cast<size_t>(il)].begin() + static_cast<std::ptrdiff_t>(end), 0.0f);
        }
        skv.n_used = n_past;
    }
    if (out_pos_max) { *out_pos_max = skv.n_used - 1; }
    return SpecStatus::Ok;
}

SpecStatus SpecDraftRunner::reset_seq(int32_t seq_id, std::string & err_out) {
    if (seq_id == -1) {
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            rollback_seq(s, 0, nullptr, err_out);
        }
        return SpecStatus::Ok;
    }
    return rollback_seq(seq_id, 0, nullptr, err_out);
}

int32_t SpecDraftRunner::seq_pos_max(int32_t seq_id) const {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max) { return -1; }
    return seqs_[static_cast<size_t>(seq_id)].n_used - 1;
}

} // namespace zwaan::native::spec
