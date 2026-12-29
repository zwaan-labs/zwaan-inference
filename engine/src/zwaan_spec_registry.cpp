// Zwaan Speculative Capability Registry, Sidecar Adapter & Session Loop (Track C2).
// Zero libllama / libgomp / libpython dependencies.
// Default mode OFF (zero capture/snapshot overhead); AUTO/FORCE opt-in with safe rollback.

#include "zwaan_spec_framework.h"
#include "zwaan_spec_mtp.h"
#include "zwaan_native_abi_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

namespace zwaan::native::spec {

namespace {

std::mutex          g_mtp_mu;
MtpDrafterFactoryFn g_mtp_factory;

inline uint64_t s_elapsed_us(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

inline bool s_is_stop(zwaan_token_t tok, const zwaan_token_t * stops, size_t n_stops) {
    if (!stops || n_stops == 0) { return false; }
    for (size_t i = 0; i < n_stops; ++i) {
        if (stops[i] == tok) { return true; }
    }
    return false;
}

bool s_greedy_argmax(
        const zwaan_context_t * ctx,
        int32_t                 output_index,
        zwaan_token_t &         out_tok,
        zwaan_status_t &        out_st,
        std::string &           err_out) {
    zwaan_logits_view_t lv{};
    out_st = zwaan_context_get_logits_view(ctx, output_index, &lv);
    if (out_st != ZWAAN_STATUS_OK || !lv.data || lv.vocab_size <= 0) {
        err_out = std::string("zwaan_context_get_logits_view failed: ") + zwaan_last_error_message();
        if (out_st == ZWAAN_STATUS_OK) { out_st = ZWAAN_STATUS_INTERNAL_ERROR; }
        return false;
    }
    zwaan_token_t best_id = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < lv.vocab_size; ++i) {
        const float v = lv.data[i];
        if (!std::isnan(v) && v > best_v) { best_v = v; best_id = i; }
    }
    if (!std::isfinite(best_v)) {
        out_st = ZWAAN_STATUS_INTERNAL_ERROR;
        err_out = "non-finite logits encountered during speculative session";
        return false;
    }
    out_tok = best_id;
    return true;
}

class SidecarDrafter final : public ISpecDrafter {
public:
    explicit SidecarDrafter(std::unique_ptr<SpecDraftRunner> runner) : runner_(std::move(runner)) {
        const auto & info = runner_->info();
        caps_.method = (info.arch == ZWAAN_SPEC_ARCH_EAGLE3)
            ? SpecMethodId::Eagle3 : SpecMethodId::Gemma4Assistant;
        caps_.tap_kind = (info.arch == ZWAAN_SPEC_ARCH_EAGLE3)
            ? SpecTapKind::LayerOut : SpecTapKind::ResultNorm;
        caps_.device_affinity           = SpecDeviceAffinity::Cpu;
        caps_.requires_hidden_capture   = true;
        caps_.supports_recurrent_target = true;
        caps_.requires_own_kv           = true;
        caps_.has_d2t                   = info.has_d2t;
        caps_.parallel_block_size       = 1;
        if (info.arch == ZWAAN_SPEC_ARCH_EAGLE3) {
            caps_.tap_layer_ids.assign(info.extract_layers, info.extract_layers + info.n_extract_layers);
        } else {
            caps_.tap_layer_ids = {-1};
        }
        caps_.estimated_weight_bytes  = info.weight_bytes;
        caps_.estimated_kv_bytes      = info.kv_bytes;
        caps_.estimated_scratch_bytes = static_cast<uint64_t>(std::max(1, info.n_embd)) * 64u * sizeof(float);
        caps_.admitted                = true;
    }

    const SpecCapabilities & capabilities() const override { return caps_; }

    SpecAdmissionResult admit(
            const ZwaanResourceBudget &, const ZwaanHostMemorySnapshot & host_mem,
            size_t free_vram, size_t total_vram) const override {
        return check_draft_budget_admission(caps_, runner_->config().max_draft_vram_bytes, 0,
                                            host_mem, free_vram, total_vram);
    }

    SpecStatus on_target_commit(
            int32_t seq_id, const int32_t * tokens, const int32_t * positions, size_t n_tokens,
            const float * target_hidden, size_t width, std::string & err_out) override {
        if (!tokens || !positions || !target_hidden || n_tokens == 0) {
            return SpecStatus::Ok;
        }
        const auto & info = runner_->info();
        const size_t gw = (info.arch == ZWAAN_SPEC_ARCH_EAGLE3)
            ? static_cast<size_t>(info.n_embd) : static_cast<size_t>(info.n_embd_target);
        g_last_.resize(n_tokens * gw);
        SpecStatus st = runner_->encode_features(seq_id, target_hidden, n_tokens, width, g_last_.data(), g_last_.size(), err_out);
        if (st != SpecStatus::Ok) { return st; }
        const size_t out_v = info.has_d2t ? static_cast<size_t>(info.n_vocab) : static_cast<size_t>(info.n_draft_vocab);
        std::vector<float> lg(out_v * n_tokens);
        std::vector<float> hnext(static_cast<size_t>(info.arch == ZWAAN_SPEC_ARCH_EAGLE3 ? info.n_embd : info.n_embd_target) * n_tokens);
        st = runner_->draft_step(seq_id, tokens, positions, n_tokens, g_last_.data(), g_last_.size(),
                                 lg.data(), lg.size(), hnext.data(), hnext.size(), err_out);
        if (st == SpecStatus::Ok) {
            last_h_.assign(hnext.end() - static_cast<std::ptrdiff_t>(hnext.size() / n_tokens), hnext.end());
        }
        return st;
    }

    SpecStatus propose(
            int32_t seq_id, const std::vector<int32_t> &, int32_t next_tok, int32_t cur_pos,
            size_t max_k, std::vector<int32_t> & out_draft, std::string & err_out) override {
        const auto t0 = std::chrono::steady_clock::now();
        out_draft.clear();
        if (last_h_.empty() || max_k == 0) {
            last_draft_us_ = s_elapsed_us(t0, std::chrono::steady_clock::now());
            return SpecStatus::Ok;
        }
        const auto & info = runner_->info();
        const size_t out_v = info.has_d2t ? static_cast<size_t>(info.n_vocab) : static_cast<size_t>(info.n_draft_vocab);
        std::vector<float> lg(out_v);
        std::vector<float> hcur = last_h_;
        std::vector<float> hnext(last_h_.size());
        int32_t tok = next_tok;
        for (size_t i = 0; i < max_k; ++i) {
            const int32_t pos = cur_pos + static_cast<int32_t>(i);
            if (pos >= runner_->config().n_ctx) { break; }
            SpecStatus st = runner_->draft_step(
                seq_id, &tok, &pos, 1u, hcur.data(), hcur.size(),
                lg.data(), lg.size(), hnext.data(), hnext.size(), err_out);
            if (st != SpecStatus::Ok) { return st; }
            int32_t best = 0;
            for (size_t v = 1; v < out_v; ++v) {
                if (lg[v] > lg[static_cast<size_t>(best)]) { best = static_cast<int32_t>(v); }
            }
            out_draft.push_back(best);
            tok = best;
            hcur.swap(hnext);
        }
        last_draft_us_ = s_elapsed_us(t0, std::chrono::steady_clock::now());
        return SpecStatus::Ok;
    }

    SpecStatus rollback(int32_t seq_id, int32_t n_past, std::string & err_out) override {
        return runner_->rollback_seq(seq_id, n_past, nullptr, err_out);
    }

    void reset_seq(int32_t seq_id) override {
        std::string ignored;
        runner_->reset_seq(seq_id, ignored);
        last_h_.clear();
    }

    uint64_t last_draft_us() const override { return last_draft_us_; }
    BufferPoolStats pool_stats() const override { return runner_->pool_stats(); }

private:
    std::unique_ptr<SpecDraftRunner> runner_;
    SpecCapabilities   caps_{};
    std::vector<float> g_last_;
    std::vector<float> last_h_;
    uint64_t           last_draft_us_ = 0;
};

class NativeMtpDrafter final : public ISpecDrafter {
public:
    NativeMtpDrafter() = default;

    static SpecStatus create(
            const NativeGgufModel &         gguf,
            const ModelArchDesc &           trunk_arch,
            const MtpConfig &               cfg,
            std::unique_ptr<ISpecDrafter> & out_drafter,
            std::string &                   err_out) {
        out_drafter.reset();
        auto d = std::make_unique<NativeMtpDrafter>();
        const MtpStatus mst = NativeMtpExecutor::load(gguf, trunk_arch, cfg, d->pool_, d->exec_, err_out);
        if (mst != MtpStatus::Ok || !d->exec_) {
            switch (mst) {
                case MtpStatus::InvalidArgument:   return SpecStatus::InvalidArgument;
                case MtpStatus::Unsupported:       return SpecStatus::Unsupported;
                case MtpStatus::AdmissionRejected: return SpecStatus::AdmissionRejected;
                case MtpStatus::OutOfMemory:       return SpecStatus::OutOfMemory;
                default:                           return SpecStatus::InternalError;
            }
        }
        const auto & info = d->exec_->info();
        const bool is_hc = (info.layout_kind == MtpLayoutKind::Qwen4HyperConn);
        d->expected_h_dim_ = is_hc ? (info.n_embd * info.hc_count) : info.n_embd;
        d->caps_.method                    = SpecMethodId::NativeMtp;
        d->caps_.tap_kind                  = is_hc ? SpecTapKind::HyperConnResidual : SpecTapKind::PreNormFinal;
        d->caps_.device_affinity           = SpecDeviceAffinity::Cpu; // zero-copy mmap host-streaming (mtp_vram_bytes=0)
        d->caps_.requires_hidden_capture   = true;
        d->caps_.supports_recurrent_target = true;
        d->caps_.requires_own_kv           = true;
        d->caps_.parallel_block_size       = 1;
        d->caps_.tap_layer_ids = {static_cast<int32_t>(
            is_hc ? Qwen2Runner::HiddenTapId::HyperConnResidual : Qwen2Runner::HiddenTapId::PreNormFinal)};
        d->caps_.estimated_weight_bytes  = 0; // file-backed mmap, never steals ExpertCache VRAM
        d->caps_.estimated_kv_bytes      = info.kv_bytes;
        d->caps_.estimated_scratch_bytes = info.scratch_pool_bytes;
        d->caps_.admitted                = true;
        out_drafter = std::move(d);
        return SpecStatus::Ok;
    }

    const SpecCapabilities & capabilities() const override { return caps_; }

    SpecAdmissionResult admit(
            const ZwaanResourceBudget &, const ZwaanHostMemorySnapshot & host_mem,
            size_t free_vram, size_t total_vram) const override {
        return check_draft_budget_admission(
            caps_, 0, static_cast<size_t>(exec_->config().max_mtp_ram_bytes),
            host_mem, free_vram, total_vram);
    }

    SpecStatus on_target_commit(
            int32_t, const int32_t *, const int32_t *, size_t n_tokens,
            const float * target_hidden, size_t width, std::string & err_out) override {
        if (!target_hidden || n_tokens == 0) { return SpecStatus::Ok; }
        if (expected_h_dim_ <= 0 || width != static_cast<size_t>(expected_h_dim_)) {
            err_out = "NativeMtpDrafter target_hidden width mismatch";
            return SpecStatus::InvalidArgument;
        }
        const float * last_row = target_hidden + (n_tokens - 1u) * width;
        last_h_.assign(last_row, last_row + width);
        return SpecStatus::Ok;
    }

    SpecStatus propose(
            int32_t seq_id, const std::vector<int32_t> &, int32_t next_tok, int32_t cur_pos,
            size_t max_k, std::vector<int32_t> & out_draft, std::string & err_out) override {
        out_draft.clear();
        if (last_h_.empty() || max_k == 0) {
            last_draft_us_ = 0;
            return SpecStatus::Ok;
        }
        const MtpStatus mst = exec_->draft_chain(
            seq_id, next_tok, cur_pos, last_h_.data(), static_cast<int32_t>(last_h_.size()),
            static_cast<int32_t>(max_k), out_draft, err_out);
        last_draft_us_ = exec_->info().last_draft_us;
        if (mst != MtpStatus::Ok) {
            out_draft.clear();
            return (mst == MtpStatus::InvalidArgument) ? SpecStatus::InvalidArgument : SpecStatus::InternalError;
        }
        return SpecStatus::Ok;
    }

    SpecStatus rollback(int32_t seq_id, int32_t n_past, std::string &) override {
        return (exec_->rollback_seq(seq_id, n_past) == MtpStatus::Ok)
            ? SpecStatus::Ok : SpecStatus::InvalidArgument;
    }

    void reset_seq(int32_t seq_id) override {
        if (exec_) { exec_->reset_seq(seq_id); }
        last_h_.clear();
    }

    uint64_t last_draft_us() const override { return last_draft_us_; }
    BufferPoolStats pool_stats() const override { return pool_.stats(); }

private:
    ZwaanBufferPool                    pool_{0}; // strictly outlives exec_
    std::unique_ptr<NativeMtpExecutor> exec_;
    SpecCapabilities                   caps_{};
    int32_t                            expected_h_dim_ = 0;
    std::vector<float>                 last_h_;
    uint64_t                           last_draft_us_ = 0;
};

} // namespace

std::unique_ptr<ISpecDrafter> make_sidecar_drafter(std::unique_ptr<SpecDraftRunner> runner) {
    return std::make_unique<SidecarDrafter>(std::move(runner));
}

void SpecCapabilityRegistry::set_mtp_factory(MtpDrafterFactoryFn factory) {
    std::lock_guard<std::mutex> lk(g_mtp_mu);
    g_mtp_factory = std::move(factory);
}

MtpDrafterFactoryFn SpecCapabilityRegistry::mtp_factory() {
    std::lock_guard<std::mutex> lk(g_mtp_mu);
    return g_mtp_factory;
}

SpecStatus SpecCapabilityRegistry::probe(
        zwaan_context_t *               ctx,
        const char *                    draft_gguf_path,
        size_t                          max_extra_vram_bytes,
        size_t                          max_extra_ram_bytes,
        std::vector<SpecCapabilities> & out_caps,
        std::string &                   err_out) {
    out_caps.clear();
    if (!ctx || !ctx->runner) {
        err_out = "null target context in SpecCapabilityRegistry::probe";
        return SpecStatus::InvalidArgument;
    }
    const auto host_mem = zwaan_probe_host_memory();

    // 1. Prompt-Lookup N-gram (always available, 0 B extra memory).
    SpecCapabilities ng{};
    ng.method                    = SpecMethodId::Ngram;
    ng.tap_kind                  = SpecTapKind::None;
    ng.device_affinity           = SpecDeviceAffinity::Cpu;
    ng.supports_recurrent_target = true;
    ng.parallel_block_size       = 1;
    ng.admitted                  = true;
    out_caps.push_back(ng);

    // 2. Embedded Native MTP / NextN detection from target model metadata (never run as trunk).
    if (ctx->model && ctx->model->weights) {
        const auto & gguf = ctx->model->weights->gguf();
        const auto & meta = gguf.metadata();
        const auto & arch = ctx->model->weights->arch();
        if (meta.nextn_predict_layers > 0) {
            const bool is_hc = (meta.architecture == "qwen4exp");
            SpecCapabilities mtp{};
            mtp.method                    = SpecMethodId::NativeMtp;
            mtp.tap_kind                  = is_hc ? SpecTapKind::HyperConnResidual : SpecTapKind::PreNormFinal;
            mtp.tap_layer_ids             = {static_cast<int32_t>(
                is_hc ? Qwen2Runner::HiddenTapId::HyperConnResidual : Qwen2Runner::HiddenTapId::PreNormFinal)};
            mtp.device_affinity           = SpecDeviceAffinity::Cpu; // zero-copy mmap host-streaming (mtp_vram_bytes=0)
            mtp.requires_hidden_capture   = true;
            mtp.supports_recurrent_target = true;
            mtp.requires_own_kv           = true;
            mtp.parallel_block_size       = 1;
            const std::string eh_key = "blk." + std::to_string(arch.n_layers) + ".nextn.eh_proj.weight";
            const int64_t n_ctx_p = std::max<int64_t>(1, ctx->runner->config().n_ctx);
            const uint64_t kv_est = static_cast<uint64_t>(meta.nextn_predict_layers) * 2u *
                static_cast<uint64_t>(n_ctx_p) *
                static_cast<uint64_t>(std::max<int64_t>(1, arch.n_embd_k_gqa)) * sizeof(float);
            mtp.estimated_weight_bytes  = 0; // file-backed mmap
            mtp.estimated_kv_bytes      = kv_est;
            mtp.estimated_scratch_bytes = static_cast<uint64_t>(std::max<int64_t>(1, arch.n_embd)) * 64u * sizeof(float);

            if (arch.mla.present) {
                mtp.admitted = false;
                mtp.reject_reason = "MLA NativeMtp is unsupported";
            } else if (!gguf.find_tensor(eh_key)) {
                mtp.admitted = false;
                mtp.reject_reason = "missing MTP tensor: " + eh_key;
            } else {
                const auto adm = check_draft_budget_admission(
                    mtp, 0, max_extra_ram_bytes, host_mem, 0, 0);
                mtp.admitted = adm.admitted;
                mtp.reject_reason = adm.reason;
            }
            out_caps.push_back(mtp);
        }
    }

    // 3. Optional companion GGUF header inspection (no tensor payload loaded).
    if (draft_gguf_path && *draft_gguf_path) {
        std::unique_ptr<NativeGgufModel> dg;
        LoaderOptions lopt{};
        lopt.map_tensors = false;
        auto lerr = NativeGgufModel::open(draft_gguf_path, lopt, dg);
        if (!lerr.ok() || !dg) {
            err_out = "failed to inspect companion draft GGUF: " + lerr.message;
            return SpecStatus::InvalidArgument;
        }
        const std::string arch = dg->kv_string("general.architecture").value_or("");
        SpecCapabilities sc{};
        sc.device_affinity           = SpecDeviceAffinity::Cpu;
        sc.requires_hidden_capture   = true;
        sc.supports_recurrent_target = true;
        sc.requires_own_kv           = true;
        uint64_t wbytes = 0;
        for (const auto & tm : dg->tensors()) { wbytes += tm.nbytes; }
        sc.estimated_weight_bytes = wbytes;

        if (arch == "dflash" && dg->find_tensor("selector_hidden.weight")) {
            DFlash2Info di{};
            std::string derr;
            if (inspect_dflash2_header(*dg, di, derr) != SpecStatus::Ok) {
                sc.method = SpecMethodId::DFlash2;
                sc.admitted = false;
                sc.reject_reason = derr;
            } else {
                sc.method                = SpecMethodId::DFlash2;
                sc.tap_kind              = SpecTapKind::LayerOut;
                sc.has_d2t               = di.has_d2t;
                sc.has_pairwise_selector = true;
                sc.parallel_block_size   = di.block_size;
                sc.tap_layer_ids         = di.target_layers;
                sc.estimated_scratch_bytes = di.scratch_bytes;
                const auto adm = check_draft_budget_admission(
                    sc, max_extra_vram_bytes, max_extra_ram_bytes, host_mem, 0, 0);
                sc.admitted = adm.admitted;
                sc.reject_reason = adm.reason;
            }
            out_caps.push_back(sc);
        } else if (arch == "eagle3" || arch == "gemma4-assistant" || arch == "gemma4_assistant") {
            const bool is_e3 = (arch == "eagle3");
            sc.method   = is_e3 ? SpecMethodId::Eagle3 : SpecMethodId::Gemma4Assistant;
            sc.tap_kind = is_e3 ? SpecTapKind::LayerOut : SpecTapKind::ResultNorm;
            sc.has_d2t  = (dg->find_tensor("d2t") != nullptr);
            sc.parallel_block_size = 1;
            if (is_e3) {
                auto tl = dg->kv_i64_array("eagle3.target_layers");
                if (!tl) { tl = dg->kv_i64_array("eagle3.extract_layers"); }
                if (tl) {
                    for (int64_t id : *tl) { sc.tap_layer_ids.push_back(static_cast<int32_t>(id)); }
                }
            } else {
                sc.tap_layer_ids = {-1};
            }
            const auto adm = check_draft_budget_admission(
                sc, max_extra_vram_bytes, max_extra_ram_bytes, host_mem, 0, 0);
            sc.admitted = adm.admitted;
            sc.reject_reason = adm.reason;
            out_caps.push_back(sc);
        } else {
            err_out = "unsupported companion draft architecture: " + arch;
            return SpecStatus::Unsupported;
        }
    }
    return SpecStatus::Ok;
}

SpecSession::~SpecSession() {
    if (ctx_ && ctx_->runner) {
        ctx_->runner->set_hidden_capture_layers({});
    }
}

ISpecDrafter * SpecSession::find_drafter(SpecMethodId id) const {
    for (const auto & d : drafters_) {
        if (d && d->capabilities().method == id) { return d.get(); }
    }
    return nullptr;
}

SpecStatus SpecSession::create(
        zwaan_context_t *                   ctx,
        const char *                        draft_gguf_path,
        const zwaan_spec_session_params_t & params,
        std::unique_ptr<SpecSession> &      out_session,
        std::string &                       err_out) {
    out_session.reset();
    if (!ctx || !ctx->runner) {
        err_out = "null target context in SpecSession::create";
        return SpecStatus::InvalidArgument;
    }
    if (params.mode > ZWAAN_SPEC_MODE_FORCE) {
        err_out = "invalid speculative session mode";
        return SpecStatus::InvalidArgument;
    }
    if (params.max_draft_tokens < 1 || params.max_draft_tokens > 32) {
        err_out = "max_draft_tokens must be in [1, 32]";
        return SpecStatus::InvalidArgument;
    }

    auto sess = std::make_unique<SpecSession>();
    sess->ctx_    = ctx;
    sess->params_ = params;
    sess->stats_.struct_size = sizeof(zwaan_spec_session_stats_t);
    sess->stats_.abi_version = ZWAAN_SPEC_SESSION_ABI_VERSION;

    AdaptiveSpecConfig ac{};
    ac.mode              = params.mode;
    ac.forced_method     = params.forced_method;
    ac.disabled_mask     = params.disabled_mask;
    ac.max_draft_tokens  = params.max_draft_tokens;
    ac.hysteresis_pct    = params.hysteresis_pct > 0 ? params.hysteresis_pct : 5;
    ac.allow_composition = params.allow_composition;
    sess->controller_    = AdaptiveSpecController(ac);

    // OFF mode: zero drafter allocation, zero hidden capture, zero overhead.
    if (params.mode == ZWAAN_SPEC_MODE_OFF) {
        out_session = std::move(sess);
        return SpecStatus::Ok;
    }

    std::vector<SpecMethodId> admitted_ids;
    if ((params.disabled_mask & (1u << ZWAAN_SPEC_METHOD_NGRAM)) == 0u) {
        sess->drafters_.push_back(make_ngram_drafter(params.max_draft_tokens));
        admitted_ids.push_back(SpecMethodId::Ngram);
    }

    if ((params.disabled_mask & (1u << ZWAAN_SPEC_METHOD_NATIVE_MTP)) == 0u &&
        ctx->model && ctx->model->weights &&
        ctx->model->weights->gguf().metadata().nextn_predict_layers > 0) {
        std::string merr;
        std::unique_ptr<ISpecDrafter> md;
        SpecStatus mst = SpecStatus::Unsupported;
        if (auto fac = SpecCapabilityRegistry::mtp_factory()) {
            SpecConfig sc{};
            sc.n_ctx                = params.n_ctx > 0 ? params.n_ctx : 512;
            sc.n_seq_max            = params.n_seq_max > 0 ? params.n_seq_max : 1;
            sc.n_threads            = params.n_threads > 0 ? params.n_threads : 2;
            sc.max_draft_vram_bytes = params.max_extra_vram_bytes;
            md = fac(ctx->runner.get(), sc, merr);
            mst = md ? SpecStatus::Ok : SpecStatus::AdmissionRejected;
        } else {
            MtpConfig mc{};
            mc.n_ctx                   = params.n_ctx > 0 ? params.n_ctx : ctx->runner->config().n_ctx;
            mc.n_seq_max               = params.n_seq_max > 0 ? params.n_seq_max : 1;
            mc.n_threads               = params.n_threads > 0 ? params.n_threads : 2;
            mc.max_mtp_ram_bytes       = params.max_extra_ram_bytes;
            mc.max_mtp_vram_bytes      = 0;
            mc.keep_moe_host_streaming = true;
            mst = NativeMtpDrafter::create(
                ctx->model->weights->gguf(), ctx->model->weights->arch(), mc, md, merr);
        }
        if (mst == SpecStatus::Ok && md) {
            admitted_ids.push_back(SpecMethodId::NativeMtp);
            sess->drafters_.push_back(std::move(md));
        } else if (params.mode == ZWAAN_SPEC_MODE_FORCE &&
                   params.forced_method == ZWAAN_SPEC_METHOD_NATIVE_MTP) {
            err_out = merr.empty() ? "NativeMtp load rejected" : merr;
            return mst;
        }
    }

    if (draft_gguf_path && *draft_gguf_path) {
        const ggml_tensor * tgt_e = (ctx->model && ctx->model->weights) ? ctx->model->weights->tok_embd() : nullptr;
        const ggml_tensor * tgt_o = (ctx->model && ctx->model->weights) ? ctx->model->weights->output() : nullptr;
        std::unique_ptr<NativeGgufModel> hdr;
        LoaderOptions lo{};
        lo.map_tensors = false;
        auto lerr = NativeGgufModel::open(draft_gguf_path, lo, hdr);
        if (!lerr.ok() || !hdr) {
            err_out = "failed to open draft GGUF: " + lerr.message;
            return SpecStatus::InvalidArgument;
        }
        const std::string arch = hdr->kv_string("general.architecture").value_or("");
        auto skip_opt = [&](SpecStatus st, const std::string & msg) -> bool {
            return params.mode == ZWAAN_SPEC_MODE_AUTO &&
                (st == SpecStatus::Unsupported || st == SpecStatus::AdmissionRejected ||
                 (st == SpecStatus::InvalidArgument && msg.find("missing") != std::string::npos));
        };
        if (arch == "dflash" && hdr->find_tensor("selector_hidden.weight")) {
            if ((params.disabled_mask & (1u << ZWAAN_SPEC_METHOD_DFLASH2)) == 0u) {
                DFlash2Config dc{};
                dc.n_ctx                = params.n_ctx > 0 ? params.n_ctx : 512;
                dc.n_seq_max            = params.n_seq_max > 0 ? params.n_seq_max : 1;
                dc.n_threads            = params.n_threads > 0 ? params.n_threads : 2;
                dc.max_draft_vram_bytes = params.max_extra_vram_bytes;
                dc.max_draft_ram_bytes  = params.max_extra_ram_bytes;
                std::unique_ptr<ISpecDrafter> dd;
                std::string derr;
                SpecStatus dst = make_dflash2_drafter(draft_gguf_path, dc, tgt_e, tgt_o, dd, derr);
                if (dst == SpecStatus::Ok && dd) {
                    admitted_ids.push_back(SpecMethodId::DFlash2);
                    sess->drafters_.push_back(std::move(dd));
                } else if (!skip_opt(dst, derr)) {
                    err_out = derr;
                    return dst;
                }
            }
        } else {
            const bool is_e3 = (arch == "eagle3");
            const uint32_t mb = is_e3 ? ZWAAN_SPEC_METHOD_EAGLE3 : ZWAAN_SPEC_METHOD_GEMMA4_ASSISTANT;
            const bool known_sidecar = is_e3 || arch == "gemma4-assistant" || arch == "gemma4_assistant";
            if (!known_sidecar || (params.disabled_mask & (1u << mb)) == 0u) {
                SpecConfig sc{};
                sc.n_ctx                = params.n_ctx > 0 ? params.n_ctx : 512;
                sc.n_seq_max            = params.n_seq_max > 0 ? params.n_seq_max : 1;
                sc.n_threads            = params.n_threads > 0 ? params.n_threads : 2;
                sc.max_draft_vram_bytes = params.max_extra_vram_bytes > 0
                    ? params.max_extra_vram_bytes : params.max_extra_ram_bytes;
                std::unique_ptr<SpecDraftRunner> sr;
                std::string serr;
                SpecStatus sst = SpecDraftRunner::load(draft_gguf_path, sc, tgt_e, tgt_o, sr, serr);
                if (sst == SpecStatus::Ok && sr) {
                    const auto mid = (sr->info().arch == ZWAAN_SPEC_ARCH_EAGLE3)
                        ? SpecMethodId::Eagle3 : SpecMethodId::Gemma4Assistant;
                    admitted_ids.push_back(mid);
                    sess->drafters_.push_back(make_sidecar_drafter(std::move(sr)));
                } else if (!skip_opt(sst, serr)) {
                    err_out = serr;
                    return sst;
                }
            }
        }
    }

    if (params.mode == ZWAAN_SPEC_MODE_FORCE) {
        const auto fm = static_cast<SpecMethodId>(params.forced_method);
        if (fm != SpecMethodId::None &&
            std::find(admitted_ids.begin(), admitted_ids.end(), fm) == admitted_ids.end()) {
            err_out = std::string("forced speculative method unavailable or rejected: ") + spec_method_name(fm);
            return SpecStatus::AdmissionRejected;
        }
    }
    sess->controller_.set_admitted_methods(admitted_ids);
    std::vector<int32_t> tap_layers;
    for (const auto & d : sess->drafters_) {
        if (!d || !d->capabilities().requires_hidden_capture) { continue; }
        for (int32_t lid : d->capabilities().tap_layer_ids) {
            if (std::find(tap_layers.begin(), tap_layers.end(), lid) == tap_layers.end()) {
                tap_layers.push_back(lid);
            }
        }
    }
    if (!tap_layers.empty()) {
        ctx->runner->set_hidden_capture_layers(tap_layers);
    }
    out_session = std::move(sess);
    return SpecStatus::Ok;
}

zwaan_status_t SpecSession::generate(
        zwaan_seq_id_t               seq_id,
        const zwaan_token_t *        prompt_tokens,
        size_t                       n_prompt,
        size_t                       max_new_tokens,
        const zwaan_token_t *        stop_tokens,
        size_t                       n_stop_tokens,
        zwaan_token_t *              out_tokens,
        size_t                       out_tokens_cap,
        size_t *                     out_n_generated,
        zwaan_spec_session_stats_t * out_stats,
        std::string &                err_out) {
    if (!ctx_ || !ctx_->runner || !prompt_tokens || n_prompt == 0 || !out_n_generated) {
        err_out = "invalid args to SpecSession::generate";
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (max_new_tokens > 0 && (!out_tokens || out_tokens_cap < max_new_tokens)) {
        err_out = "out_tokens buffer too small";
        return ZWAAN_STATUS_BUFFER_TOO_SMALL;
    }

    const auto t_start = std::chrono::steady_clock::now();
    *out_n_generated = 0;
    size_t generated = 0;
    stats_ = {};
    stats_.struct_size = sizeof(zwaan_spec_session_stats_t);
    stats_.abi_version = ZWAAN_SPEC_SESSION_ABI_VERSION;
    controller_.reset_runtime();

    struct FlushGuard {
        std::chrono::steady_clock::time_point t0;
        SpecSession & self;
        const size_t & gen;
        zwaan_spec_session_stats_t * out;
        ~FlushGuard() {
            auto & st = self.stats_;
            st.total_us      = s_elapsed_us(t0, std::chrono::steady_clock::now());
            st.output_tokens = gen;
            st.active_method = static_cast<uint32_t>(self.controller_.active_method());
            st.active_k      = self.controller_.active_k();
            st.fallback_events = self.controller_.fallback_events();
            st.method_switches = self.controller_.method_switches();
            st.native_baseline_tok_s = self.controller_.native_baseline_tok_s();
            st.acceptance_rate = (st.draft_proposals > 0)
                ? (static_cast<double>(st.draft_accepted) / static_cast<double>(st.draft_proposals)) : 0.0;
            st.committed_tok_s = (st.total_us > 0)
                ? (static_cast<double>(gen) * 1e6 / static_cast<double>(st.total_us)) : 0.0;
            uint64_t ph = 0, pa = 0;
            for (const auto & d : self.drafters_) {
                if (d) { auto ps = d->pool_stats(); ph += ps.pool_hits; pa += ps.backing_allocations; }
            }
            st.pool_hits = ph;
            st.pool_allocs = pa;
            if (out) { *out = st; }
        }
    } guard{t_start, *this, generated, out_stats};

    auto * runner = ctx_->runner.get();
    const bool is_recurrent = runner->has_recurrent_state();
    zwaan_pos_t pos_max = -1;
    zwaan_status_t st = zwaan_kv_seq_pos_max(ctx_, seq_id, &pos_max);
    if (st != ZWAAN_STATUS_OK) {
        err_out = std::string("zwaan_kv_seq_pos_max failed: ") + zwaan_last_error_message();
        return st;
    }
    if (params_.mode != ZWAAN_SPEC_MODE_OFF && is_recurrent && runner->has_shared_qsa_partial_tail(seq_id)) {
        err_out = "speculative session unsupported on QSA sequence with unrecoverable shared partial tail";
        return ZWAAN_STATUS_UNSUPPORTED;
    }
    zwaan_pos_t cur_pos = (pos_max >= 0) ? (pos_max + 1) : 0;

    st = zwaan_eval_prefill(ctx_, seq_id, prompt_tokens, n_prompt, cur_pos, max_new_tokens > 0);
    if (st != ZWAAN_STATUS_OK) {
        err_out = std::string("zwaan_eval_prefill failed: ") + zwaan_last_error_message();
        return st;
    }
    cur_pos += static_cast<zwaan_pos_t>(n_prompt);
    auto feed_hidden_drafters = [&](const zwaan_token_t * toks, const zwaan_pos_t * pos, size_t n_tok) {
        if (!runner->hidden_capture_enabled() || n_tok == 0) { return; }
        for (auto & d : drafters_) {
            if (!d || !d->capabilities().requires_hidden_capture) { continue; }
            const auto & taps = d->capabilities().tap_layer_ids;
            if (taps.empty()) { continue; }
            int32_t ne0 = 0, nt0 = 0;
            if (!runner->captured_hidden(taps[0], ne0, nt0) || ne0 <= 0 || nt0 <= 0) { continue; }
            const bool sliced_tail = (static_cast<size_t>(nt0) < n_tok);
            const size_t eff_n = sliced_tail ? static_cast<size_t>(nt0) : n_tok;
            const size_t tok_off = sliced_tail ? (n_tok - eff_n) : 0u;
            const size_t w = taps.size() * static_cast<size_t>(ne0);
            std::vector<float> packed(eff_n * w, 0.0f);
            bool ok = true;
            for (size_t li = 0; li < taps.size(); ++li) {
                int32_t ne = 0, nt = 0;
                const float * h = runner->captured_hidden(taps[li], ne, nt);
                if (!h || ne != ne0 || static_cast<size_t>(nt) < eff_n) { ok = false; break; }
                const size_t src_off = sliced_tail ? (static_cast<size_t>(nt) - eff_n) : 0u;
                for (size_t t = 0; t < eff_n; ++t) {
                    const size_t st_i = src_off + t;
                    std::memcpy(packed.data() + t * w + li * static_cast<size_t>(ne0),
                                h + st_i * static_cast<size_t>(ne0),
                                static_cast<size_t>(ne0) * sizeof(float));
                }
            }
            if (!ok) { continue; }
            std::string cerr;
            d->on_target_commit(seq_id, toks + tok_off, pos + tok_off, eff_n, packed.data(), w, cerr);
        }
    };

    std::vector<zwaan_pos_t> prompt_pos(n_prompt);
    for (size_t i = 0; i < n_prompt; ++i) {
        prompt_pos[i] = cur_pos - static_cast<zwaan_pos_t>(n_prompt) + static_cast<zwaan_pos_t>(i);
    }
    feed_hidden_drafters(prompt_tokens, prompt_pos.data(), n_prompt);

    if (max_new_tokens == 0) { return ZWAAN_STATUS_OK; }

    std::vector<zwaan_token_t> history(prompt_tokens, prompt_tokens + n_prompt);
    std::vector<int32_t> draft;
    std::vector<zwaan_token_t> v_toks;
    std::vector<zwaan_pos_t> v_pos;
    std::vector<zwaan_seq_id_t> v_sids;
    std::vector<uint8_t> v_mask;
    RecurrentTxHandle recr_tx{};

    zwaan_token_t next_tok = 0;
    if (!s_greedy_argmax(ctx_, -1, next_tok, st, err_out)) { return st; }

    while (generated < max_new_tokens) {
        out_tokens[generated++] = next_tok;
        history.push_back(next_tok);
        if (s_is_stop(next_tok, stop_tokens, n_stop_tokens) || generated == max_new_tokens) {
            break;
        }
        const size_t remaining = max_new_tokens - generated;
        const int32_t ctx_room = std::max<int32_t>(0, runner->config().n_ctx - cur_pos - 1);
        const int32_t max_k_cap = std::min({
            params_.max_draft_tokens,
            static_cast<int32_t>(remaining),
            std::max<int32_t>(0, runner->config().n_ubatch - 1),
            ctx_room
        });
        const AdaptiveDecision dec = controller_.choose(static_cast<int32_t>(remaining), max_k_cap);

        StepCostTelemetry cost{};
        bool used_comp = false;
        draft.clear();
        if (dec.method != SpecMethodId::None && dec.k > 0) {
            if (dec.compose_ngram_first) {
                if (auto * ng = find_drafter(SpecMethodId::Ngram)) {
                    std::string derr;
                    if (ng->propose(seq_id, history, next_tok, cur_pos, static_cast<size_t>(dec.k), draft, derr) == SpecStatus::Ok && !draft.empty()) {
                        cost.draft_us += ng->last_draft_us();
                        used_comp = true;
                        stats_.composition_hits++;
                    }
                }
            }
            if (draft.empty()) {
                if (auto * d = find_drafter(dec.method)) {
                    std::string derr;
                    if (d->propose(seq_id, history, next_tok, cur_pos, static_cast<size_t>(dec.k), draft, derr) == SpecStatus::Ok) {
                        cost.draft_us += d->last_draft_us();
                        cost.xfer_us  += d->last_xfer_us();
                    } else {
                        draft.clear();
                    }
                }
            }
        }
        stats_.draft_us += cost.draft_us;
        stats_.xfer_us  += cost.xfer_us;

        if (draft.empty()) {
            const auto tv0 = std::chrono::steady_clock::now();
            st = zwaan_eval_decode(ctx_, seq_id, next_tok, cur_pos, true);
            cost.verify_us = s_elapsed_us(tv0, std::chrono::steady_clock::now());
            stats_.verify_us += cost.verify_us;
            if (st != ZWAAN_STATUS_OK) {
                err_out = std::string("zwaan_eval_decode failed: ") + zwaan_last_error_message();
                return st;
            }
            feed_hidden_drafters(&next_tok, &cur_pos, 1u);
            cur_pos += 1;
            controller_.on_native_step(1u, cost.total_us());
            if (!s_greedy_argmax(ctx_, -1, next_tok, st, err_out)) { return st; }
            continue;
        }

        const size_t k = draft.size();
        const size_t len = k + 1u;
        v_toks.resize(len);
        v_pos.resize(len);
        v_sids.assign(len, seq_id);
        v_mask.assign(len, 1u);
        v_toks[0] = next_tok;
        v_pos[0]  = cur_pos;
        for (size_t j = 0; j < k; ++j) {
            v_toks[j + 1u] = draft[j];
            v_pos[j + 1u]  = cur_pos + static_cast<zwaan_pos_t>(j + 1u);
        }

        if (is_recurrent) {
            const auto ts0 = std::chrono::steady_clock::now();
            std::string serr;
            const auto rst = runner->begin_recurrent_tx(seq_id, recr_tx, &serr);
            const uint64_t tx_us = s_elapsed_us(ts0, std::chrono::steady_clock::now());
            cost.xfer_us += tx_us;
            stats_.xfer_us += tx_us;
            if (rst != RecurrentStatus::Ok) {
                err_out = std::string("begin_recurrent_tx failed: ") + serr;
                return (rst == RecurrentStatus::Unsupported) ? ZWAAN_STATUS_UNSUPPORTED : ZWAAN_STATUS_INTERNAL_ERROR;
            }
        }
        struct TxGuard {
            Qwen2Runner * r; RecurrentTxHandle & t; zwaan_pos_t pos; bool active;
            ~TxGuard() { if (active) { (void)r->rollback_recurrent_tx(t, pos); } }
        } tx_guard{runner, recr_tx, cur_pos, is_recurrent};

        zwaan_batch_view_t bv{};
        bv.struct_size = sizeof(zwaan_batch_view_t);
        bv.abi_version = ZWAAN_ENGINE_ABI_VERSION;
        bv.tokens      = v_toks.data();
        bv.positions   = v_pos.data();
        bv.seq_ids     = v_sids.data();
        bv.logits_mask = v_mask.data();
        bv.n_tokens    = len;

        const auto tv0 = std::chrono::steady_clock::now();
        st = zwaan_eval_batch(ctx_, &bv);
        cost.verify_us = s_elapsed_us(tv0, std::chrono::steady_clock::now());
        stats_.verify_us += cost.verify_us;
        stats_.verify_steps++;
        if (st != ZWAAN_STATUS_OK) {
            err_out = std::string("zwaan_eval_batch verify failed: ") + zwaan_last_error_message();
            return st;
        }

        size_t n_acc = 0;
        bool stopped = false;
        zwaan_token_t corr_tok = 0;
        for (size_t j = 0; j < k; ++j) {
            zwaan_token_t tgt = 0;
            if (!s_greedy_argmax(ctx_, static_cast<int32_t>(j), tgt, st, err_out)) { return st; }
            if (tgt == draft[j]) {
                out_tokens[generated++] = draft[j];
                history.push_back(draft[j]);
                n_acc++;
                if (s_is_stop(draft[j], stop_tokens, n_stop_tokens) || generated == max_new_tokens) {
                    stopped = true;
                    break;
                }
            } else {
                corr_tok = tgt;
                break;
            }
        }
        stats_.draft_proposals += k;
        stats_.draft_accepted  += n_acc;

        auto do_rb = [&](size_t acc_n) -> zwaan_status_t {
            const auto tr0 = std::chrono::steady_clock::now();
            const zwaan_pos_t rb_pos = cur_pos + static_cast<zwaan_pos_t>(1u + acc_n);
            zwaan_status_t rbs = ZWAAN_STATUS_OK;
            if (!is_recurrent) {
                rbs = zwaan_kv_rollback(ctx_, seq_id, rb_pos, -1);
            } else {
                tx_guard.active = false;
                const auto rr = runner->rollback_recurrent_tx(recr_tx, cur_pos);
                if (!rr.ok()) {
                    err_out = rr.error;
                    rbs = zwaan_native_abi_detail::map_exec_status(rr.status);
                } else {
                    const size_t rlen = 1u + acc_n;
                    if (rlen == 1u) {
                        rbs = zwaan_eval_decode(ctx_, seq_id, v_toks[0], cur_pos, false);
                    } else {
                        v_mask.assign(rlen, 0u);
                        zwaan_batch_view_t rbv{sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION,
                                               v_toks.data(), v_pos.data(), v_sids.data(), v_mask.data(), rlen};
                        rbs = zwaan_eval_batch(ctx_, &rbv);
                    }
                }
            }
            if (rbs == ZWAAN_STATUS_OK) {
                stats_.rollback_calls++;
                for (auto & d : drafters_) {
                    if (d && d->capabilities().requires_own_kv) {
                        std::string derr;
                        d->rollback(seq_id, rb_pos, derr);
                    }
                }
            }
            cost.rollback_us += s_elapsed_us(tr0, std::chrono::steady_clock::now());
            stats_.rollback_us += cost.rollback_us;
            return rbs;
        };

        if (stopped) {
            if (n_acc < k) {
                st = do_rb(n_acc);
                if (st != ZWAAN_STATUS_OK) { return st; }
            } else if (is_recurrent) {
                runner->commit_recurrent_tx(recr_tx);
                tx_guard.active = false;
            }
            controller_.on_spec_step(dec.method, static_cast<int32_t>(k), n_acc, k, cost, used_comp);
            break;
        }
        if (n_acc == k) {
            feed_hidden_drafters(v_toks.data(), v_pos.data(), k + 1u);
            if (!s_greedy_argmax(ctx_, static_cast<int32_t>(k), next_tok, st, err_out)) { return st; }
            if (is_recurrent) {
                runner->commit_recurrent_tx(recr_tx);
                tx_guard.active = false;
            }
            cur_pos += static_cast<zwaan_pos_t>(k + 1u);
        } else {
            st = do_rb(n_acc);
            if (st != ZWAAN_STATUS_OK) { return st; }
            feed_hidden_drafters(v_toks.data(), v_pos.data(), 1u + n_acc);
            next_tok = corr_tok;
            cur_pos += static_cast<zwaan_pos_t>(1u + n_acc);
        }
        controller_.on_spec_step(dec.method, static_cast<int32_t>(k), n_acc, k, cost, used_comp);
    }
    *out_n_generated = generated;
    return ZWAAN_STATUS_OK;
}

void SpecSession::get_stats(zwaan_spec_session_stats_t & out_stats) const {
    out_stats = stats_;
    out_stats.struct_size = sizeof(zwaan_spec_session_stats_t);
    out_stats.abi_version = ZWAAN_SPEC_SESSION_ABI_VERSION;
}

} // namespace zwaan::native::spec
