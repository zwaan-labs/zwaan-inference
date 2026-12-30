// Zwaan Native Hybrid Recurrent, Convolution, PLE-Conv & QSA K-Pool State Store (Z4.2 / #27).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_checked_math.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_recurrent_state.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace zwaan::native {

namespace {

inline bool set_err(std::string * err_out, const std::string & msg) {
    if (err_out) { *err_out = msg; }
    return false;
}

inline uint32_t next_gen(uint32_t g) {
    const uint32_t ng = g + 1u;
    return ng == 0u ? 1u : ng;
}

inline uint64_t fnv1a_update(uint64_t h, const void * data, size_t len) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool d2d_backup_env_enabled() {
    return zwaan_effective_policy().recr_d2d_backup_disable == 0u;
}

} // namespace

const char * recurrent_status_name(RecurrentStatus st) {
    switch (st) {
        case RecurrentStatus::Ok:                return "ok";
        case RecurrentStatus::InvalidArgument:   return "invalid_argument";
        case RecurrentStatus::InactiveSequence:  return "inactive_sequence";
        case RecurrentStatus::OutOfMemory:       return "out_of_memory";
        case RecurrentStatus::Unsupported:       return "unsupported";
        case RecurrentStatus::IncompatibleState: return "incompatible_state";
        case RecurrentStatus::IntegrityMismatch: return "integrity_mismatch";
        case RecurrentStatus::NoCheckpoint:      return "no_checkpoint";
        case RecurrentStatus::TransferFailed:    return "transfer_failed";
        case RecurrentStatus::IntegerOverflow:   return "integer_overflow";
        case RecurrentStatus::InternalError:     return "internal_error";
        default:                                 return "unknown";
    }
}

RecurrentStateStore::~RecurrentStateStore() {
    destroy();
}

void RecurrentStateStore::sync_gpu_locked() const {
    if (active_tier_ == KvTier::Gpu && gpu_backend_) {
        ggml_backend_synchronize(gpu_backend_);
    }
}

void RecurrentStateStore::destroy_locked() {
    // Ensure queued async D2D shadow copies complete before buffers are released to the pool.
    sync_gpu_locked();
    if (pool_) {
        for (const auto & h : handles_) {
            if (h.valid()) { pool_->release(h, nullptr); }
        }
    }
    handles_.clear();
    layers_.clear();
    if (ggml_ctx_) {
        ggml_free(ggml_ctx_);
        ggml_ctx_ = nullptr;
    }
    pool_ = nullptr;
    gpu_dev_ = nullptr;
    gpu_backend_ = nullptr;
    cpu_backend_ = nullptr;
    allocated_ = false;
    has_gpu_ = false;
    d2d_backup_active_ = false;
    active_tier_ = KvTier::Host;
    tier_bytes_ = 0;
    qsa_bytes_ = 0;
    conv_seq_bytes_ = 0;
    ssm_seq_bytes_ = 0;
    ple_seq_bytes_ = 0;
    seqs_.clear();
    tx_owns_gpu_shadow_.clear();
    tx_active_gen_.clear();
    tx_active_epoch_.clear();
    shadow_meta_scratch_.clear();
    checkpoints_.clear();
    checkpoint_bytes_ = 0;
    counters_ = {};
}

void RecurrentStateStore::destroy() {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();
}

std::string RecurrentStateStore::default_domain_locked(int32_t seq_id, uint32_t gen) const {
    return "__private_seq_" + std::to_string(seq_id) + "_g" + std::to_string(gen);
}

bool RecurrentStateStore::allocate_tier_buffers_locked(
        KvTier                    tier,
        std::vector<LayerBufs> &  out_layers,
        std::vector<BufferHandle> & out_handles,
        ggml_context *&           out_ctx,
        uint64_t &                out_bytes,
        std::string *             err_out,
        bool *                    out_has_shadow,
        bool                      allow_gpu_shadow) {
    out_layers.assign(cfg_.layers.size(), LayerBufs{});
    out_handles.clear();
    out_ctx = nullptr;
    out_bytes = 0;
    if (out_has_shadow) { *out_has_shadow = false; }

    const bool use_gpu = (tier == KvTier::Gpu);
    if (use_gpu && !gpu_dev_) {
        return set_err(err_out, "GPU device unavailable for recurrent state tier");
    }
    ggml_backend_buffer_type_t buft = use_gpu
        ? ggml_backend_dev_buffer_type(gpu_dev_)
        : ggml_backend_cpu_buffer_type();
    BufferClass cls = use_gpu ? BufferClass::ContextMutableGpu : BufferClass::ContextMutableHost;
    if (!use_gpu && gpu_dev_ && cfg_.use_pinned_host) {
        if (ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(gpu_dev_)) {
            buft = pinned;
        }
    }
    if (!buft) {
        return set_err(err_out, "null buffer type for recurrent state allocation");
    }

    const bool use_gpu_shadow = allow_gpu_shadow && use_gpu && cfg_.enable_tx_backups && gpu_backend_ && d2d_backup_env_enabled();
    size_t n_tensors = 0;
    for (const auto & ls : cfg_.layers) {
        if (ls.is_recurrent) {
            if (ls.conv_cols * ls.conv_channels > 0) { n_tensors += use_gpu_shadow ? 2 : 1; }
            if (ls.ssm_elems > 0)                     { n_tensors += use_gpu_shadow ? 2 : 1; }
        }
        if (ls.is_ple_conv)  { n_tensors += use_gpu_shadow ? 2 : 1; }
        if (ls.is_qsa_kpool) { n_tensors += 1; }
    }
    ggml_init_params gp{};
    gp.mem_size   = ggml_tensor_overhead() * (n_tensors + 8) + 4096;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = true;
    out_ctx       = ggml_init(gp);
    if (!out_ctx) {
        return set_err(err_out, "ggml_init failed for recurrent state metadata");
    }

    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 32);
    size_t total = 0;
    struct BindItem { ggml_tensor * t; size_t off; };
    std::vector<BindItem> binds;
    binds.reserve(n_tensors);
    char name_buf[64];
    const char * tag = use_gpu ? "g" : "h";

    auto push_tensor = [&](ggml_tensor * t) -> bool {
        if (!t) { return set_err(err_out, "ggml_new_tensor failed for recurrent state"); }
        size_t off = 0;
        const size_t sz = ggml_backend_buft_get_alloc_size(buft, t);
        if (!checked_align_up(total, align, off) ||
            sz > std::numeric_limits<size_t>::max() - off ||
            !checked_align_up(off + sz, align, total)) {
            return set_err(err_out, "recurrent state buffer byte overflow");
        }
        binds.push_back({t, off});
        return true;
    };

    for (size_t i = 0; i < cfg_.layers.size(); ++i) {
        const auto & ls = cfg_.layers[i];
        auto & lb = out_layers[i];
        if (ls.is_recurrent) {
            const int64_t conv_row = ls.conv_cols * ls.conv_channels;
            if (conv_row < 0 || ls.ssm_elems < 0 || (conv_row == 0 && ls.ssm_elems == 0)) {
                ggml_free(out_ctx); out_ctx = nullptr;
                return set_err(err_out, "invalid recurrent layer dimensions at layer " + std::to_string(ls.layer_idx));
            }
            if (conv_row > 0) {
                lb.conv = ggml_new_tensor_2d(out_ctx, GGML_TYPE_F32, conv_row, cfg_.n_seq_max);
                std::snprintf(name_buf, sizeof(name_buf), "zwaan_rc_%s-%d", tag, ls.layer_idx);
                ggml_set_name(lb.conv, name_buf);
                lb.conv_row_bytes = static_cast<size_t>(conv_row) * sizeof(float);
                if (!push_tensor(lb.conv)) { ggml_free(out_ctx); out_ctx = nullptr; return false; }
            }
            if (ls.ssm_elems > 0) {
                lb.ssm = ggml_new_tensor_2d(out_ctx, GGML_TYPE_F32, ls.ssm_elems, cfg_.n_seq_max);
                std::snprintf(name_buf, sizeof(name_buf), "zwaan_rs_%s-%d", tag, ls.layer_idx);
                ggml_set_name(lb.ssm, name_buf);
                lb.ssm_row_bytes = static_cast<size_t>(ls.ssm_elems) * sizeof(float);
                if (!push_tensor(lb.ssm)) { ggml_free(out_ctx); out_ctx = nullptr; return false; }
            }
            if (use_gpu_shadow) {
                if (lb.conv) {
                    lb.conv_bak = ggml_new_tensor_2d(out_ctx, GGML_TYPE_F32, conv_row, cfg_.n_seq_max);
                    std::snprintf(name_buf, sizeof(name_buf), "zwaan_rcb_%s-%d", tag, ls.layer_idx);
                    ggml_set_name(lb.conv_bak, name_buf);
                    if (!push_tensor(lb.conv_bak)) { ggml_free(out_ctx); out_ctx = nullptr; return false; }
                }
                if (lb.ssm) {
                    lb.ssm_bak = ggml_new_tensor_2d(out_ctx, GGML_TYPE_F32, ls.ssm_elems, cfg_.n_seq_max);
                    std::snprintf(name_buf, sizeof(name_buf), "zwaan_rsb_%s-%d", tag, ls.layer_idx);
                    ggml_set_name(lb.ssm_bak, name_buf);
                    if (!push_tensor(lb.ssm_bak)) { ggml_free(out_ctx); out_ctx = nullptr; return false; }
                }
            }
        }
        if (ls.is_ple_conv) {
            const int64_t ple_row = ls.ple_hist_cols * ls.ple_channels;
            if (ple_row <= 0) {
                ggml_free(out_ctx); out_ctx = nullptr;
                return set_err(err_out, "invalid PLE conv state dimensions at layer " + std::to_string(ls.layer_idx));
            }
            lb.ple_conv = ggml_new_tensor_2d(out_ctx, GGML_TYPE_F32, ple_row, cfg_.n_seq_max);
            std::snprintf(name_buf, sizeof(name_buf), "zwaan_rp_%s-%d", tag, ls.layer_idx);
            ggml_set_name(lb.ple_conv, name_buf);
            lb.ple_row_bytes = static_cast<size_t>(ple_row) * sizeof(float);
            if (!push_tensor(lb.ple_conv)) { ggml_free(out_ctx); out_ctx = nullptr; return false; }

            if (use_gpu_shadow) {
                lb.ple_bak = ggml_new_tensor_2d(out_ctx, GGML_TYPE_F32, ple_row, cfg_.n_seq_max);
                std::snprintf(name_buf, sizeof(name_buf), "zwaan_rpb_%s-%d", tag, ls.layer_idx);
                ggml_set_name(lb.ple_bak, name_buf);
                if (!push_tensor(lb.ple_bak)) { ggml_free(out_ctx); out_ctx = nullptr; return false; }
            }
        }
        if (ls.is_qsa_kpool) {
            if (ls.qsa_kpool_dim <= 0 || cfg_.n_ctx <= 0) {
                ggml_free(out_ctx); out_ctx = nullptr;
                return set_err(err_out, "invalid QSA k-pool cache dimensions at layer " + std::to_string(ls.layer_idx));
            }
            lb.qsa_kpool = ggml_new_tensor_2d(out_ctx, GGML_TYPE_F32, ls.qsa_kpool_dim, cfg_.n_ctx);
            std::snprintf(name_buf, sizeof(name_buf), "zwaan_qkpool_%s-%d", tag, ls.layer_idx);
            ggml_set_name(lb.qsa_kpool, name_buf);
            if (!push_tensor(lb.qsa_kpool)) { ggml_free(out_ctx); out_ctx = nullptr; return false; }
        }
    }

    if (total == 0) {
        return true;
    }

    std::vector<BatchAllocSpec> spec(1);
    spec[0].cls = cls;
    spec[0].buft = buft;
    spec[0].size_bytes = total;
    spec[0].label = use_gpu ? "recurrent_state_gpu" : "recurrent_state_host";
    std::string berr;
    if (!pool_->acquire_batch(spec, out_handles, &berr)) {
        if (!use_gpu && gpu_dev_ && cfg_.use_pinned_host && buft != ggml_backend_cpu_buffer_type()) {
            // Same tier (Host), pageable fallback only if pinned host alloc failed.
            spec[0].buft = ggml_backend_cpu_buffer_type();
            if (!pool_->acquire_batch(spec, out_handles, &berr)) {
                ggml_free(out_ctx); out_ctx = nullptr;
                return set_err(err_out, "recurrent state alloc failed: " + berr);
            }
        } else {
            ggml_free(out_ctx); out_ctx = nullptr;
            return set_err(err_out, "recurrent state alloc failed: " + berr);
        }
    }

    ggml_backend_buffer_clear(out_handles[0].buffer, 0);
    uint8_t * base = static_cast<uint8_t *>(out_handles[0].base);
    for (const auto & bi : binds) {
        if (ggml_backend_tensor_alloc(out_handles[0].buffer, bi.t, base + bi.off) != GGML_STATUS_SUCCESS) {
            pool_->release(out_handles[0], nullptr);
            out_handles.clear();
            ggml_free(out_ctx); out_ctx = nullptr;
            return set_err(err_out, "ggml_backend_tensor_alloc failed for recurrent state");
        }
    }
    out_bytes = out_handles[0].capacity;
    if (out_has_shadow) { *out_has_shadow = use_gpu_shadow; }
    if (use_gpu_shadow && tier == active_tier_ && !out_has_shadow) {
        d2d_backup_active_ = true;
    }
    return true;
}

bool RecurrentStateStore::copy_seq_shadow_locked(
        int32_t seq_id, bool save_to_shadow, std::string * err_out, bool sync_ops) {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max) {
        return set_err(err_out, "seq_id out of range for shadow copy");
    }
    if (!gpu_backend_ || !d2d_backup_active_) {
        return set_err(err_out, "GPU shadow backup not active");
    }
    // Reusable header-only arena for per-row views (zero per-step heap or device allocation).
    const size_t n_views = layers_.size() * 6u + 4u;
    const size_t meta_need = ggml_tensor_overhead() * n_views + 1024u;
    if (shadow_meta_scratch_.size() < meta_need) {
        shadow_meta_scratch_.resize(meta_need);
    }
    ggml_init_params gp{meta_need, shadow_meta_scratch_.data(), true};
    ggml_context * vctx = ggml_init(gp);
    if (!vctx) {
        return set_err(err_out, "ggml_init failed for recurrent shadow view");
    }
    auto copy_pair = [&](ggml_tensor * live, ggml_tensor * bak, size_t row_bytes) {
        if (!live || !bak || !live->data || !bak->data || row_bytes == 0) { return; }
        const size_t row_off = static_cast<size_t>(seq_id) * row_bytes;
        const int64_t ne0 = live->ne[0];
        ggml_tensor * s_live = ggml_view_1d(vctx, live, ne0, row_off);
        ggml_tensor * s_bak  = ggml_view_1d(vctx, bak, ne0, row_off);
        s_live->buffer = live->buffer;
        s_bak->buffer  = bak->buffer;
        if (save_to_shadow) {
            ggml_backend_tensor_copy_async(gpu_backend_, gpu_backend_, s_live, s_bak);
        } else {
            ggml_backend_tensor_copy_async(gpu_backend_, gpu_backend_, s_bak, s_live);
        }
    };
    if (!save_to_shadow && sync_ops) {
        ggml_backend_synchronize(gpu_backend_);
    }
    for (const auto & lb : layers_) {
        copy_pair(lb.conv, lb.conv_bak, lb.conv_row_bytes);
        copy_pair(lb.ssm, lb.ssm_bak, lb.ssm_row_bytes);
        copy_pair(lb.ple_conv, lb.ple_bak, lb.ple_row_bytes);
    }
    if (!save_to_shadow && sync_ops) {
        ggml_backend_synchronize(gpu_backend_);
    }
    ggml_free(vctx);
    return true;
}

RecurrentStatus RecurrentStateStore::allocate(
        ZwaanBufferPool &            pool,
        ggml_backend_dev_t           gpu_device,
        ggml_backend_t               gpu_backend,
        ggml_backend_t               cpu_backend,
        const RecurrentStoreConfig & cfg,
        std::string *                err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();

    if (cfg.n_seq_max <= 0 || cfg.n_seq_max > 256) {
        set_err(err_out, "recurrent store n_seq_max must be in [1, 256]");
        return RecurrentStatus::InvalidArgument;
    }
    if (cfg.layers.empty()) {
        set_err(err_out, "recurrent store requires layer specs");
        return RecurrentStatus::InvalidArgument;
    }

    uint64_t conv_seq = 0, ssm_seq = 0, ple_seq = 0, qsa_tot = 0;
    for (const auto & ls : cfg.layers) {
        if (ls.is_recurrent) {
            uint64_t ce = 0, cb = 0, sb = 0;
            if (!checked_mul_u64(static_cast<uint64_t>(ls.conv_cols), static_cast<uint64_t>(ls.conv_channels), ce) ||
                !checked_mul_u64(ce, sizeof(float), cb) ||
                !checked_mul_u64(static_cast<uint64_t>(ls.ssm_elems), sizeof(float), sb) ||
                conv_seq > std::numeric_limits<uint64_t>::max() - cb ||
                ssm_seq > std::numeric_limits<uint64_t>::max() - sb) {
                set_err(err_out, "recurrent state byte calculation overflow");
                return RecurrentStatus::IntegerOverflow;
            }
            conv_seq += cb;
            ssm_seq += sb;
        }
        if (ls.is_ple_conv) {
            uint64_t pe = 0, pb = 0;
            if (!checked_mul_u64(static_cast<uint64_t>(ls.ple_hist_cols), static_cast<uint64_t>(ls.ple_channels), pe) ||
                !checked_mul_u64(pe, sizeof(float), pb) ||
                ple_seq > std::numeric_limits<uint64_t>::max() - pb) {
                set_err(err_out, "PLE conv state byte calculation overflow");
                return RecurrentStatus::IntegerOverflow;
            }
            ple_seq += pb;
        }
        if (ls.is_qsa_kpool) {
            uint64_t qe = 0, qb = 0;
            if (!checked_mul_u64(static_cast<uint64_t>(ls.qsa_kpool_dim), static_cast<uint64_t>(std::max<int32_t>(0, cfg.n_ctx)), qe) ||
                !checked_mul_u64(qe, sizeof(float), qb) ||
                qsa_tot > std::numeric_limits<uint64_t>::max() - qb) {
                set_err(err_out, "QSA k-pool cache byte calculation overflow");
                return RecurrentStatus::IntegerOverflow;
            }
            qsa_tot += qb;
        }
    }

    cfg_         = cfg;
    pool_        = &pool;
    has_gpu_     = (gpu_device != nullptr) && cfg.offload_to_gpu;
    gpu_dev_     = gpu_device;
    gpu_backend_ = gpu_backend;
    cpu_backend_ = cpu_backend;
    active_tier_ = has_gpu_ ? KvTier::Gpu : KvTier::Host;
    conv_seq_bytes_ = static_cast<size_t>(conv_seq);
    ssm_seq_bytes_  = static_cast<size_t>(ssm_seq);
    ple_seq_bytes_  = static_cast<size_t>(ple_seq);
    qsa_bytes_      = qsa_tot;

    std::string aerr;
    bool has_shadow = false;
    if (!allocate_tier_buffers_locked(active_tier_, layers_, handles_, ggml_ctx_, tier_bytes_, &aerr, &has_shadow, /*allow_gpu_shadow=*/true)) {
        const bool can_retry_no_shadow =
            active_tier_ == KvTier::Gpu && cfg_.enable_tx_backups && gpu_backend_ && d2d_backup_env_enabled() &&
            aerr.find("overflow") == std::string::npos;
        if (!can_retry_no_shadow ||
            !allocate_tier_buffers_locked(active_tier_, layers_, handles_, ggml_ctx_, tier_bytes_, &aerr, &has_shadow, /*allow_gpu_shadow=*/false)) {
            destroy_locked();
            set_err(err_out, aerr);
            return aerr.find("overflow") != std::string::npos
                ? RecurrentStatus::IntegerOverflow
                : RecurrentStatus::OutOfMemory;
        }
    }
    d2d_backup_active_ = has_shadow;

    seqs_.resize(static_cast<size_t>(cfg_.n_seq_max));
    tx_owns_gpu_shadow_.assign(static_cast<size_t>(cfg_.n_seq_max), 0u);
    tx_active_gen_.assign(static_cast<size_t>(cfg_.n_seq_max), 0u);
    tx_active_epoch_.assign(static_cast<size_t>(cfg_.n_seq_max), 0u);
    seqs_[0].active = true;
    seqs_[0].gen    = 1;
    seqs_[0].n_used = 0;
    allocated_      = true;
    return RecurrentStatus::Ok;
}

void RecurrentStateStore::set_compat_descriptor(const StateCompatDescriptor & desc) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.compat = desc;
}

ggml_tensor * RecurrentStateStore::conv_layer(int32_t il) const {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size()) { return nullptr; }
    return layers_[static_cast<size_t>(il)].conv;
}
ggml_tensor * RecurrentStateStore::ssm_layer(int32_t il) const {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size()) { return nullptr; }
    return layers_[static_cast<size_t>(il)].ssm;
}
ggml_tensor * RecurrentStateStore::ple_conv_layer(int32_t il) const {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size()) { return nullptr; }
    return layers_[static_cast<size_t>(il)].ple_conv;
}
ggml_tensor * RecurrentStateStore::qsa_kpool_layer(int32_t il) const {
    if (il < 0 || static_cast<size_t>(il) >= layers_.size()) { return nullptr; }
    return layers_[static_cast<size_t>(il)].qsa_kpool;
}

bool RecurrentStateStore::zero_seq_slot_locked(int32_t seq_id, std::string * err_out) {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max) {
        return set_err(err_out, "seq_id out of range");
    }
    sync_gpu_locked();
    std::vector<uint8_t> zeros;
    for (const auto & lb : layers_) {
        if (lb.conv && lb.conv_row_bytes > 0) {
            if (zeros.size() < lb.conv_row_bytes) { zeros.assign(lb.conv_row_bytes, 0); }
            ggml_backend_tensor_set(lb.conv, zeros.data(), static_cast<size_t>(seq_id) * lb.conv_row_bytes, lb.conv_row_bytes);
        }
        if (lb.ssm && lb.ssm_row_bytes > 0) {
            if (zeros.size() < lb.ssm_row_bytes) { zeros.assign(lb.ssm_row_bytes, 0); }
            ggml_backend_tensor_set(lb.ssm, zeros.data(), static_cast<size_t>(seq_id) * lb.ssm_row_bytes, lb.ssm_row_bytes);
        }
        if (lb.ple_conv && lb.ple_row_bytes > 0) {
            if (zeros.size() < lb.ple_row_bytes) { zeros.assign(lb.ple_row_bytes, 0); }
            ggml_backend_tensor_set(lb.ple_conv, zeros.data(), static_cast<size_t>(seq_id) * lb.ple_row_bytes, lb.ple_row_bytes);
        }
    }
    return true;
}

bool RecurrentStateStore::read_seq_bytes_locked(
        int32_t                seq_id,
        std::vector<uint8_t> & conv_out,
        std::vector<uint8_t> & ssm_out,
        std::vector<uint8_t> & ple_out,
        std::string *          err_out) const {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max) {
        return set_err(err_out, "seq_id out of range");
    }
    sync_gpu_locked();
    conv_out.resize(conv_seq_bytes_);
    ssm_out.resize(ssm_seq_bytes_);
    ple_out.resize(ple_seq_bytes_);
    size_t co = 0, so = 0, po = 0;
    for (const auto & lb : layers_) {
        if (lb.conv && lb.conv_row_bytes > 0) {
            ggml_backend_tensor_get(lb.conv, conv_out.data() + co, static_cast<size_t>(seq_id) * lb.conv_row_bytes, lb.conv_row_bytes);
            co += lb.conv_row_bytes;
        }
        if (lb.ssm && lb.ssm_row_bytes > 0) {
            ggml_backend_tensor_get(lb.ssm, ssm_out.data() + so, static_cast<size_t>(seq_id) * lb.ssm_row_bytes, lb.ssm_row_bytes);
            so += lb.ssm_row_bytes;
        }
        if (lb.ple_conv && lb.ple_row_bytes > 0) {
            ggml_backend_tensor_get(lb.ple_conv, ple_out.data() + po, static_cast<size_t>(seq_id) * lb.ple_row_bytes, lb.ple_row_bytes);
            po += lb.ple_row_bytes;
        }
    }
    return true;
}

bool RecurrentStateStore::write_seq_bytes_locked(
        int32_t                      seq_id,
        const std::vector<uint8_t> & conv_in,
        const std::vector<uint8_t> & ssm_in,
        const std::vector<uint8_t> & ple_in,
        std::string *                err_out) {
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max) {
        return set_err(err_out, "seq_id out of range");
    }
    if (conv_in.size() != conv_seq_bytes_ || ssm_in.size() != ssm_seq_bytes_ || ple_in.size() != ple_seq_bytes_) {
        return set_err(err_out, "recurrent snapshot payload byte size mismatch");
    }
    sync_gpu_locked();
    size_t co = 0, so = 0, po = 0;
    for (const auto & lb : layers_) {
        if (lb.conv && lb.conv_row_bytes > 0) {
            ggml_backend_tensor_set(lb.conv, conv_in.data() + co, static_cast<size_t>(seq_id) * lb.conv_row_bytes, lb.conv_row_bytes);
            co += lb.conv_row_bytes;
        }
        if (lb.ssm && lb.ssm_row_bytes > 0) {
            ggml_backend_tensor_set(lb.ssm, ssm_in.data() + so, static_cast<size_t>(seq_id) * lb.ssm_row_bytes, lb.ssm_row_bytes);
            so += lb.ssm_row_bytes;
        }
        if (lb.ple_conv && lb.ple_row_bytes > 0) {
            ggml_backend_tensor_set(lb.ple_conv, ple_in.data() + po, static_cast<size_t>(seq_id) * lb.ple_row_bytes, lb.ple_row_bytes);
            po += lb.ple_row_bytes;
        }
    }
    return true;
}

uint64_t RecurrentStateStore::hash_seq_payload_locked(
        const std::vector<uint8_t> & conv_b,
        const std::vector<uint8_t> & ssm_b,
        const std::vector<uint8_t> & ple_b) const {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, conv_b.data(), conv_b.size());
    h = fnv1a_update(h, ssm_b.data(), ssm_b.size());
    h = fnv1a_update(h, ple_b.data(), ple_b.size());
    return h;
}

RecurrentStatus RecurrentStateStore::create_seq(int32_t requested_seq_id, int32_t & out_seq_id, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    out_seq_id = -1;
    if (!allocated_) { set_err(err_out, "recurrent store not allocated"); return RecurrentStatus::InternalError; }
    int32_t target = requested_seq_id;
    if (target < 0) {
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            if (!seqs_[static_cast<size_t>(s)].active) { target = s; break; }
        }
        if (target < 0) { set_err(err_out, "no free sequence slots in recurrent store"); return RecurrentStatus::OutOfMemory; }
    } else if (target >= cfg_.n_seq_max) {
        set_err(err_out, "requested seq_id out of range"); return RecurrentStatus::InvalidArgument;
    } else if (seqs_[static_cast<size_t>(target)].active) {
        set_err(err_out, "seq_id already active"); return RecurrentStatus::InvalidArgument;
    }
    if (!zero_seq_slot_locked(target, err_out)) { return RecurrentStatus::InternalError; }
    auto & sq = seqs_[static_cast<size_t>(target)];
    sq.active = true;
    sq.gen = next_gen(sq.gen);
    sq.n_used = 0;
    sq.isolation_domain.clear();
    sq.token_ids.clear();
    out_seq_id = target;
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::destroy_seq(int32_t seq_id, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "inactive or invalid seq_id"); return RecurrentStatus::InactiveSequence;
    }
    if (!zero_seq_slot_locked(seq_id, err_out)) { return RecurrentStatus::InternalError; }
    auto & sq = seqs_[static_cast<size_t>(seq_id)];
    sq.active = false;
    sq.gen = next_gen(sq.gen);
    sq.n_used = 0;
    sq.isolation_domain.clear();
    sq.token_ids.clear();
    tx_owns_gpu_shadow_[static_cast<size_t>(seq_id)] = 0u;
    tx_active_gen_[static_cast<size_t>(seq_id)] = 0u;
    tx_active_epoch_[static_cast<size_t>(seq_id)] = 0u;
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::reset_seq(int32_t seq_id, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "inactive or invalid seq_id"); return RecurrentStatus::InactiveSequence;
    }
    if (!zero_seq_slot_locked(seq_id, err_out)) { return RecurrentStatus::InternalError; }
    auto & sq = seqs_[static_cast<size_t>(seq_id)];
    sq.gen = next_gen(sq.gen);
    sq.n_used = 0;
    sq.token_ids.clear();
    tx_owns_gpu_shadow_[static_cast<size_t>(seq_id)] = 0u;
    tx_active_gen_[static_cast<size_t>(seq_id)] = 0u;
    tx_active_epoch_[static_cast<size_t>(seq_id)] = 0u;
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::clear_all(std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) { return RecurrentStatus::Ok; }
    sync_gpu_locked();
    for (const auto & h : handles_) {
        if (h.valid() && h.buffer) {
            ggml_backend_buffer_clear(h.buffer, 0);
        }
    }
    for (size_t s = 0; s < seqs_.size(); ++s) {
        seqs_[s].n_used = 0;
        seqs_[s].token_ids.clear();
        seqs_[s].gen = next_gen(seqs_[s].gen);
    }
    std::fill(tx_owns_gpu_shadow_.begin(), tx_owns_gpu_shadow_.end(), uint8_t{0});
    std::fill(tx_active_gen_.begin(), tx_active_gen_.end(), uint32_t{0});
    std::fill(tx_active_epoch_.begin(), tx_active_epoch_.end(), uint64_t{0});
    (void)err_out;
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::set_seq_isolation_domain(int32_t seq_id, const std::string & domain, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) {
        set_err(err_out, "inactive or invalid seq_id"); return RecurrentStatus::InactiveSequence;
    }
    auto & sq = seqs_[static_cast<size_t>(seq_id)];
    const std::string cur_dom = sq.isolation_domain.empty() ? default_domain_locked(seq_id, sq.gen) : sq.isolation_domain;
    if (sq.n_used != 0 && domain != cur_dom) {
        set_err(err_out, "cannot relabel isolation domain on non-empty recurrent sequence");
        return RecurrentStatus::InvalidArgument;
    }
    sq.isolation_domain = domain;
    return RecurrentStatus::Ok;
}

std::string RecurrentStateStore::seq_isolation_domain(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) { return {}; }
    const auto & sq = seqs_[static_cast<size_t>(seq_id)];
    return sq.isolation_domain.empty() ? default_domain_locked(seq_id, sq.gen) : sq.isolation_domain;
}

bool RecurrentStateStore::is_seq_active(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_ && seq_id >= 0 && seq_id < cfg_.n_seq_max && seqs_[static_cast<size_t>(seq_id)].active;
}

int32_t RecurrentStateStore::seq_n_used(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) { return 0; }
    return seqs_[static_cast<size_t>(seq_id)].n_used;
}

std::vector<int32_t> RecurrentStateStore::seq_tokens(int32_t seq_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (seq_id < 0 || seq_id >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(seq_id)].active) { return {}; }
    return seqs_[static_cast<size_t>(seq_id)].token_ids;
}

RecurrentStatus RecurrentStateStore::prepare_batch_write(
        const int32_t *      tokens,
        const int32_t *      seq_ids,
        const int32_t *      positions,
        size_t               n_tokens,
        RecurrentBatchPlan & plan,
        bool                 skip_tx_backups) {
    std::lock_guard<std::mutex> lk(mu_);
    plan = RecurrentBatchPlan{};
    if (!allocated_) {
        plan.error = "recurrent store not allocated";
        return RecurrentStatus::InternalError;
    }
    if (n_tokens == 0) { plan.ok = true; return RecurrentStatus::Ok; }
    if (!tokens || !positions) {
        plan.error = "null tokens or positions pointer in recurrent batch";
        return RecurrentStatus::InvalidArgument;
    }

    std::unordered_map<int32_t, size_t> seq_idx;
    std::vector<int32_t> expected_pos(static_cast<size_t>(cfg_.n_seq_max), 0);
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t s = seq_ids ? seq_ids[i] : 0;
        const int32_t p = positions[i];
        if (s < 0 || s >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(s)].active) {
            plan.error = "inactive or out-of-range seq_id " + std::to_string(s);
            return RecurrentStatus::InactiveSequence;
        }
        auto it = seq_idx.find(s);
        if (it == seq_idx.end()) {
            const int32_t cur_used = seqs_[static_cast<size_t>(s)].n_used;
            if (p != cur_used) {
                plan.is_overwrite = (p < cur_used);
                plan.error = "recurrent state requires contiguous append at pos=" +
                             std::to_string(cur_used) + ", got pos=" + std::to_string(p);
                return RecurrentStatus::Unsupported;
            }
            seq_idx[s] = plan.touched_seqs.size();
            plan.touched_seqs.push_back(s);
            plan.touched_gens.push_back(seqs_[static_cast<size_t>(s)].gen);
            plan.appended_tokens.emplace_back();
            expected_pos[static_cast<size_t>(s)] = cur_used;
        }
        if (p != expected_pos[static_cast<size_t>(s)]) {
            plan.error = "non-contiguous token positions within recurrent batch for seq_id " + std::to_string(s);
            return RecurrentStatus::InvalidArgument;
        }
        expected_pos[static_cast<size_t>(s)] += 1;
        plan.appended_tokens[seq_idx[s]].push_back(tokens[i]);
    }

    if (cfg_.enable_tx_backups && !skip_tx_backups) {
        const bool gpu_shadow = (active_tier_ == KvTier::Gpu && d2d_backup_active_ && gpu_backend_);
        plan.backups.reserve(plan.touched_seqs.size());
        for (int32_t s : plan.touched_seqs) {
            const size_t su = static_cast<size_t>(s);
            RecurrentBatchBackup bk;
            bk.seq_id = s;
            bk.prev_n_used = seqs_[su].n_used;
            bk.prev_tok_len = seqs_[su].token_ids.size();
            const bool outer_owns_tx =
                su < tx_active_gen_.size() &&
                tx_active_gen_[su] == seqs_[su].gen &&
                tx_active_epoch_[su] == tier_epoch_ &&
                (gpu_shadow ? (tx_owns_gpu_shadow_[su] != 0u) : (tx_owns_gpu_shadow_[su] == 0u));
            if (outer_owns_tx) {
                bk.outer_tx_owned = true;
                plan.backups.push_back(std::move(bk));
                continue;
            }
            std::string rerr;
            if (gpu_shadow) {
                if (!copy_seq_shadow_locked(s, /*save_to_shadow=*/true, &rerr, /*sync_ops=*/false)) {
                    sync_gpu_locked();
                    plan.backups.clear();
                    plan.error = rerr;
                    return RecurrentStatus::InternalError;
                }
                bk.on_gpu_shadow = true;
            } else {
                if (!read_seq_bytes_locked(s, bk.conv_bytes, bk.ssm_bytes, bk.ple_bytes, &rerr)) {
                    plan.error = rerr;
                    return RecurrentStatus::InternalError;
                }
                bk.checksum = hash_seq_payload_locked(bk.conv_bytes, bk.ssm_bytes, bk.ple_bytes);
            }
            plan.backups.push_back(std::move(bk));
            counters_.tx_backups += 1;
        }
        plan.has_backups = true;
    }

    plan.tier_epoch = tier_epoch_;
    plan.ok = true;
    return RecurrentStatus::Ok;
}

void RecurrentStateStore::commit_batch_write(RecurrentBatchPlan & plan) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!plan.ok || plan.committed || plan.aborted) { return; }
    for (size_t i = 0; i < plan.touched_seqs.size(); ++i) {
        const int32_t s = plan.touched_seqs[i];
        if (s < 0 || s >= cfg_.n_seq_max || !seqs_[static_cast<size_t>(s)].active) { continue; }
        auto & sq = seqs_[static_cast<size_t>(s)];
        if (i < plan.touched_gens.size() && sq.gen != plan.touched_gens[i]) { continue; }
        const auto & toks = plan.appended_tokens[i];
        sq.token_ids.insert(sq.token_ids.end(), toks.begin(), toks.end());
        sq.n_used = static_cast<int32_t>(sq.token_ids.size());
    }
    plan.backups.clear();
    plan.committed = true;
}

RecurrentStatus RecurrentStateStore::abort_batch_write(RecurrentBatchPlan & plan, std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!plan.ok || plan.committed || plan.aborted) { return RecurrentStatus::Ok; }
    plan.aborted = true;
    if (!plan.has_backups) {
        set_err(err_out, "recurrent batch aborted without pre-step backup; context must be invalidated");
        return RecurrentStatus::InternalError;
    }
    if (plan.tier_epoch != tier_epoch_) {
        set_err(err_out, "recurrent tier migrated during active batch; shadow backup invalidated");
        return RecurrentStatus::InternalError;
    }
    for (size_t i = 0; i < plan.backups.size(); ++i) {
        const auto & bk = plan.backups[i];
        if (bk.seq_id < 0 || bk.seq_id >= cfg_.n_seq_max) {
            set_err(err_out, "invalid seq_id in recurrent batch backup");
            return RecurrentStatus::InternalError;
        }
        auto & sq = seqs_[static_cast<size_t>(bk.seq_id)];
        if (i < plan.touched_gens.size() && (!sq.active || sq.gen != plan.touched_gens[i])) {
            set_err(err_out, "stale sequence generation during recurrent batch rollback");
            return RecurrentStatus::InternalError;
        }
        if (bk.outer_tx_owned) {
            continue;
        }
        if (bk.on_gpu_shadow) {
            if (!copy_seq_shadow_locked(bk.seq_id, /*save_to_shadow=*/false, err_out, /*sync_ops=*/true)) {
                return RecurrentStatus::InternalError;
            }
        } else if (!write_seq_bytes_locked(bk.seq_id, bk.conv_bytes, bk.ssm_bytes, bk.ple_bytes, err_out)) {
            return RecurrentStatus::InternalError;
        }
        sq.n_used = bk.prev_n_used;
        if (sq.token_ids.size() > bk.prev_tok_len) {
            sq.token_ids.resize(bk.prev_tok_len);
        }
        counters_.tx_rollbacks += 1;
    }
    plan.backups.clear();
    return RecurrentStatus::Ok;
}

bool RecurrentStateStore::has_qsa_kpool_capacity(uint64_t required_rows) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!allocated_) { return false; }
    bool any_qsa = false;
    for (const auto & lb : layers_) {
        if (!lb.qsa_kpool) { continue; }
        any_qsa = true;
        if (lb.qsa_kpool->ne[1] < 0 || required_rows > static_cast<uint64_t>(lb.qsa_kpool->ne[1])) {
            return false;
        }
    }
    return any_qsa || required_rows == 0;
}

RecurrentStatus RecurrentStateStore::copy_qsa_kpool_rows_locked(
        uint32_t      src_row_start,
        uint32_t      dst_row_start,
        uint32_t      n_rows,
        std::string * err_out) {
    if (n_rows == 0 || src_row_start == dst_row_start) { return RecurrentStatus::Ok; }
    if (!allocated_) {
        set_err(err_out, "recurrent store not allocated for QSA k-pool copy");
        return RecurrentStatus::InternalError;
    }
    const uint64_t src_end = static_cast<uint64_t>(src_row_start) + n_rows;
    const uint64_t dst_end = static_cast<uint64_t>(dst_row_start) + n_rows;
    for (const auto & lb : layers_) {
        if (!lb.qsa_kpool) { continue; }
        const uint64_t cap = lb.qsa_kpool->ne[1] > 0 ? static_cast<uint64_t>(lb.qsa_kpool->ne[1]) : 0u;
        if (src_end > cap || dst_end > cap) {
            set_err(err_out, "QSA k-pool COW copy row range out of bounds");
            return RecurrentStatus::InvalidArgument;
        }
    }
    sync_gpu_locked();
    ggml_context * vctx = nullptr;
    std::vector<uint8_t> meta;
    if (active_tier_ == KvTier::Gpu && gpu_backend_) {
        const size_t n_views = layers_.size() * 2u + 4u;
        meta.resize(ggml_tensor_overhead() * n_views + 1024u);
        ggml_init_params gp{meta.size(), meta.data(), true};
        vctx = ggml_init(gp);
        if (!vctx) {
            set_err(err_out, "ggml_init failed for QSA k-pool GPU COW copy");
            return RecurrentStatus::InternalError;
        }
    }
    std::vector<uint8_t> bounce;
    for (const auto & lb : layers_) {
        if (!lb.qsa_kpool) { continue; }
        const size_t row_bytes = lb.qsa_kpool->nb[1];
        const size_t src_off = static_cast<size_t>(src_row_start) * row_bytes;
        const size_t dst_off = static_cast<size_t>(dst_row_start) * row_bytes;
        const size_t nbytes  = static_cast<size_t>(n_rows) * row_bytes;
        if (active_tier_ == KvTier::Host && lb.qsa_kpool->data) {
            auto * base = static_cast<uint8_t *>(lb.qsa_kpool->data);
            std::memmove(base + dst_off, base + src_off, nbytes);
        } else if (vctx && gpu_backend_ && lb.qsa_kpool->buffer &&
                   !ggml_backend_buffer_is_host(lb.qsa_kpool->buffer)) {
            ggml_tensor * sv = ggml_view_2d(vctx, lb.qsa_kpool, lb.qsa_kpool->ne[0], n_rows, row_bytes, src_off);
            ggml_tensor * dv = ggml_view_2d(vctx, lb.qsa_kpool, lb.qsa_kpool->ne[0], n_rows, row_bytes, dst_off);
            sv->buffer = lb.qsa_kpool->buffer;
            dv->buffer = lb.qsa_kpool->buffer;
            ggml_backend_tensor_copy_async(gpu_backend_, gpu_backend_, sv, dv);
        } else {
            bounce.resize(nbytes);
            ggml_backend_tensor_get(lb.qsa_kpool, bounce.data(), src_off, nbytes);
            ggml_backend_tensor_set(lb.qsa_kpool, bounce.data(), dst_off, nbytes);
        }
    }
    if (vctx && gpu_backend_) {
        ggml_backend_synchronize(gpu_backend_);
        ggml_free(vctx);
    }
    return RecurrentStatus::Ok;
}

RecurrentStatus RecurrentStateStore::copy_qsa_kpool_rows(
        uint32_t      src_row_start,
        uint32_t      dst_row_start,
        uint32_t      n_rows,
        std::string * err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    return copy_qsa_kpool_rows_locked(src_row_start, dst_row_start, n_rows, err_out);
}


} // namespace zwaan::native
