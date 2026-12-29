// Zwaan Native Multimodal Sidecar: C99 ABI Entrypoints & Exception Firewall (D-ABI-2).
// Zero libmtmd / libllama / libgomp / libpython dependencies.

#include "zwaan_mm_internal.h"
#include "zwaan_backend_loader.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

namespace zwaan::mm {

namespace {
thread_local std::string g_mm_last_error;
}

void         mm_set_last_error(const std::string & msg) { g_mm_last_error = msg; }
void         mm_clear_last_error() { g_mm_last_error.clear(); }
const char * mm_last_error_cstr() { return g_mm_last_error.c_str(); }

namespace {

template <typename T>
bool validate_mm_pod_in(const T * p, const char * name) {
    if (!p) { return true; }
    if (p->abi_version != ZWAAN_MM_ABI_VERSION || p->struct_size < sizeof(T)) {
        mm_set_last_error(std::string("MM ABI mismatch in ") + name +
                          " (abi=" + std::to_string(p->abi_version) +
                          ", size=" + std::to_string(p->struct_size) +
                          ", expected>=" + std::to_string(sizeof(T)) + ")");
        return false;
    }
    return true;
}

template <typename T>
bool validate_mm_pod_out(T * p, const char * name) {
    if (!p) {
        mm_set_last_error(std::string("null output struct pointer: ") + name);
        return false;
    }
    if (p->abi_version != 0 && p->abi_version != ZWAAN_MM_ABI_VERSION) {
        mm_set_last_error(std::string("MM ABI version mismatch in output ") + name);
        return false;
    }
    if (p->struct_size != 0 && p->struct_size < sizeof(T)) {
        mm_set_last_error(std::string("struct_size too small in output ") + name);
        return false;
    }
    return true;
}

void copy_mm_cstr(char * dst, size_t cap, const std::string & src) {
    if (!dst || cap == 0) { return; }
    const size_t n = std::min(src.size(), cap - 1);
    if (n > 0) { std::memcpy(dst, src.data(), n); }
    dst[n] = '\0';
}

} // namespace

} // namespace zwaan::mm

zwaan_mm_context::~zwaan_mm_context() {
    model.reset();
    if (cpu_backend) {
        ggml_backend_free(cpu_backend);
        cpu_backend = nullptr;
    }
}

using namespace zwaan::mm;

extern "C" {

ZWAAN_EXT_API uint32_t zwaan_mm_abi_version(void) {
    return ZWAAN_MM_ABI_VERSION;
}

ZWAAN_EXT_API zwaan_mm_params_t zwaan_mm_default_params(void) {
    zwaan_mm_params_t p{};
    p.struct_size          = sizeof(zwaan_mm_params_t);
    p.abi_version          = ZWAAN_MM_ABI_VERSION;
    p.n_gpu_layers         = 0;
    p.n_threads            = 2;
    p.max_media_vram_bytes = 0;
    p.max_tiles            = 4;
    p.enable_audio         = true;
    return p;
}

ZWAAN_EXT_API const char * zwaan_mm_last_error_message(void) {
    return mm_last_error_cstr();
}

ZWAAN_EXT_API zwaan_status_t zwaan_mm_load(
        zwaan_engine_t *          eng,
        const char *              mmproj_path,
        const zwaan_mm_params_t * mp,
        zwaan_mm_context_t **     out_mm) {
    (void) eng;
    mm_clear_last_error();
    try {
        if (!out_mm) { mm_set_last_error("out_mm is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        *out_mm = nullptr;
        if (!validate_mm_pod_in(mp, "zwaan_mm_params_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        const zwaan_mm_params_t eff = mp ? *mp : zwaan_mm_default_params();
        if (!mmproj_path || mmproj_path[0] == '\0') {
            mm_set_last_error("mmproj_path is null or empty");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }

        zwaan::native::ensure_ggml_backends_loaded();
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!cpu) {
            mm_set_last_error("failed to initialize GGML CPU backend for multimodal sidecar");
            return ZWAAN_STATUS_INTERNAL_ERROR;
        }

        auto mm = std::make_unique<zwaan_mm_context>();
        mm->cpu_backend          = cpu;
        mm->max_media_vram_bytes = eff.max_media_vram_bytes;
        mm->n_threads            = eff.n_threads > 0 ? eff.n_threads : 2;
        mm->max_tiles            = eff.max_tiles > 0 ? eff.max_tiles : 4;
        mm->enable_audio         = eff.enable_audio;

        auto lr = load_mmproj_model(mmproj_path, eff, mm->model, mm->cpu_backend);
        if (!lr) {
            mm_set_last_error(lr.error);
            return lr.status;
        }

        *out_mm = mm.release();
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        mm_set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        mm_set_last_error("unknown C++ exception in zwaan_mm_load");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API void zwaan_mm_free(zwaan_mm_context_t * mm) {
    if (!mm) { return; }
    try {
        delete mm;
    } catch (...) {
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_mm_get_info(
        const zwaan_mm_context_t * mm,
        zwaan_mm_info_t *          out_info) {
    mm_clear_last_error();
    try {
        if (!mm || !mm->model) { mm_set_last_error("invalid mm context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_mm_pod_out(out_info, "zwaan_mm_info_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        const auto & c = mm->model->cfg;
        *out_info = zwaan_mm_info_t{};
        out_info->struct_size         = sizeof(zwaan_mm_info_t);
        out_info->abi_version         = ZWAAN_MM_ABI_VERSION;
        out_info->arch                = static_cast<uint32_t>(c.abi_arch);
        out_info->projector           = static_cast<uint32_t>(c.projector);
        out_info->fusion              = static_cast<uint32_t>(c.fusion);
        out_info->n_embd_vision       = static_cast<int32_t>(c.n_embd_vis);
        out_info->n_embd_out          = static_cast<int32_t>(c.n_embd_out);
        out_info->n_embd_audio        = static_cast<int32_t>(c.n_embd_aud);
        out_info->patch_size          = static_cast<int32_t>(c.patch_size);
        out_info->temporal_patch_size = static_cast<int32_t>(c.temporal_patch_size);
        out_info->spatial_merge       = static_cast<int32_t>(c.spatial_merge);
        out_info->n_layers_vision     = static_cast<int32_t>(c.n_layers_vis);
        out_info->n_layers_audio      = static_cast<int32_t>(c.n_layers_aud);
        out_info->n_deepstack_layers  = static_cast<int32_t>(c.n_deepstack_layers);
        out_info->n_cross_kv_layers   = static_cast<int32_t>(c.n_cross_kv_layers);
        out_info->vq_codebook_size    = static_cast<int32_t>(c.vq_codebook_size);
        out_info->has_audio           = c.has_audio;
        out_info->supports_tiling     = c.supports_tiling;
        out_info->weight_bytes        = mm->model->weight_bytes;
        copy_mm_cstr(out_info->arch_name, sizeof(out_info->arch_name), c.arch_name);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        mm_set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        mm_set_last_error("unknown C++ exception in zwaan_mm_get_info");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_mm_encode_media(
        zwaan_mm_context_t *       mm,
        const zwaan_media_desc_t * desc,
        zwaan_media_embd_t **      out_embd) {
    mm_clear_last_error();
    try {
        if (!out_embd) { mm_set_last_error("out_embd is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        *out_embd = nullptr;
        if (!mm || !mm->model) { mm_set_last_error("invalid mm context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!desc) { mm_set_last_error("media desc is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (!validate_mm_pod_in(desc, "zwaan_media_desc_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }

        std::lock_guard<std::mutex> lk(mm->mu);
        auto embd = std::make_unique<zwaan_media_embd_handle>();
        MmResult er{};
        if (desc->kind == ZWAAN_MEDIA_IMAGE_RGB8 || desc->kind == ZWAAN_MEDIA_VIDEO_RGB8) {
            er = encode_vision_or_video(mm, *desc, *embd);
        } else if (desc->kind == ZWAAN_MEDIA_AUDIO_PCM_F32) {
            er = encode_audio_conformer(mm, *desc, *embd);
        } else {
            mm_set_last_error("unsupported zwaan_media_kind_t: " + std::to_string(desc->kind));
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
        if (!er) {
            mm_set_last_error(er.error);
            return er.status;
        }
        embd->owner      = mm;
        embd->media_id   = mm->next_media_id++;
        embd->generation = mm->generation++;
        *out_embd = embd.release();
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        mm_set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        mm_set_last_error("unknown C++ exception in zwaan_mm_encode_media");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API void zwaan_media_embd_free(zwaan_media_embd_t * embd) {
    if (!embd) { return; }
    try {
        delete embd;
    } catch (...) {
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_media_embd_get_view(
        const zwaan_media_embd_t * embd,
        zwaan_media_embd_view_t *  out_view) {
    mm_clear_last_error();
    try {
        if (!embd) { mm_set_last_error("invalid media_embd handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_mm_pod_out(out_view, "zwaan_media_embd_view_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        *out_view = zwaan_media_embd_view_t{};
        out_view->struct_size        = sizeof(zwaan_media_embd_view_t);
        out_view->abi_version        = ZWAAN_MM_ABI_VERSION;
        out_view->data               = embd->data.empty() ? nullptr : embd->data.data();
        out_view->n_tokens           = embd->n_tokens;
        out_view->n_embd             = embd->n_embd;
        out_view->n_deepstack_layers = embd->n_deepstack_layers;
        out_view->grid_t             = embd->grid_t;
        out_view->grid_h             = embd->grid_h;
        out_view->grid_w             = embd->grid_w;
        out_view->mrope_pos_thw      = embd->mrope_pos_thw.empty() ? nullptr : embd->mrope_pos_thw.data();
        out_view->vq_token_ids       = embd->vq_token_ids.empty() ? nullptr : embd->vq_token_ids.data();
        out_view->n_vq_tokens        = static_cast<int32_t>(embd->vq_token_ids.size());
        out_view->has_cross_kv       = embd->has_cross_kv;
        out_view->is_vq_discrete     = embd->is_vq_discrete;
        out_view->is_audio           = embd->is_audio;
        out_view->cross_kv_bytes     = static_cast<uint64_t>(embd->cross_k.size() + embd->cross_v.size()) * sizeof(float);
        out_view->generation         = embd->generation;
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        mm_set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        mm_set_last_error("unknown C++ exception in zwaan_media_embd_get_view");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_eval_mixed_batch(
        zwaan_context_t *           ctx,
        const zwaan_mixed_batch_t * batch) {
    mm_clear_last_error();
    try {
        if (!batch) { mm_set_last_error("mixed batch pointer is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        if (!validate_mm_pod_in(batch, "zwaan_mixed_batch_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        auto r = eval_mixed_batch_fusion(ctx, *batch);
        if (!r) {
            mm_set_last_error(r.error);
            return r.status;
        }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        mm_set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        mm_set_last_error("unknown C++ exception in zwaan_eval_mixed_batch");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_EXT_API zwaan_status_t zwaan_mm_rollback_media_spans(
        zwaan_mm_context_t * mm,
        zwaan_context_t *    ctx,
        zwaan_seq_id_t       seq_id,
        zwaan_pos_t          n_past,
        size_t *             out_invalidated) {
    mm_clear_last_error();
    try {
        if (!mm) { mm_set_last_error("invalid mm context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (n_past < 0) { mm_set_last_error("n_past must be >= 0"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        std::lock_guard<std::mutex> lk(mm->mu);
        const size_t n = rollback_media_spans_impl(mm, ctx, seq_id, n_past);
        if (out_invalidated) { *out_invalidated = n; }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        mm_set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        mm_set_last_error("unknown C++ exception in zwaan_mm_rollback_media_spans");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
