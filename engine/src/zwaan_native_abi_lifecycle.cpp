// Zwaan Native C ABI v1: Engine, Model & Context Lifecycle + Device Discovery (G3.9).
// Zero libllama dependency.

#include "zwaan_native_abi_internal.h"
#include "zwaan_backend.h"
#include "ggml-backend.h"

#include <cstdio>
#include <exception>
#include <mutex>

using namespace zwaan::native;
using namespace zwaan_native_abi_detail;

namespace zwaan_native_abi_detail {
namespace {
thread_local std::string g_last_error;
}
void set_last_error(const std::string & msg) { g_last_error = msg; }
void clear_last_error_impl() { g_last_error.clear(); }
const char * last_error_cstr() { return g_last_error.c_str(); }
} // namespace zwaan_native_abi_detail

namespace {
bool map_kv_dtype(uint32_t abi_dtype, ggml_type & out_type, std::string & err) {
    switch (static_cast<zwaan_kv_dtype_t>(abi_dtype)) {
        case ZWAAN_KV_DTYPE_AUTO:
        case ZWAAN_KV_DTYPE_F16:  out_type = GGML_TYPE_F16;  return true;
        case ZWAAN_KV_DTYPE_F32:  out_type = GGML_TYPE_F32;  return true;
        case ZWAAN_KV_DTYPE_Q8_0: out_type = GGML_TYPE_Q8_0; return true;
        case ZWAAN_KV_DTYPE_Q4_0: out_type = GGML_TYPE_Q4_0; return true;
        default:
            err = "unsupported KV dtype enum " + std::to_string(abi_dtype) +
                  " in native runtime (supported: F16 [default], Q8_0, F32; experimental opt-in: Q4_0; unsupported: BF16, Q5_0, Q5_1, Q4_1)";
            return false;
    }
}

uint32_t map_backend_kind(const char * backend_name) {
    if (!backend_name) { return ZWAAN_BACKEND_KIND_UNKNOWN; }
    if (std::strstr(backend_name, "CUDA") || std::strstr(backend_name, "cuda"))     { return ZWAAN_BACKEND_KIND_CUDA; }
    if (std::strstr(backend_name, "ROCm") || std::strstr(backend_name, "HIP"))      { return ZWAAN_BACKEND_KIND_ROCM; }
    if (std::strstr(backend_name, "Vulkan") || std::strstr(backend_name, "vulkan")) { return ZWAAN_BACKEND_KIND_VULKAN; }
    if (std::strstr(backend_name, "Metal") || std::strstr(backend_name, "metal") ||
        std::strstr(backend_name, "MTL")   || std::strstr(backend_name, "mtl"))     { return ZWAAN_BACKEND_KIND_METAL; }
    if (std::strstr(backend_name, "CPU") || std::strstr(backend_name, "cpu"))       { return ZWAAN_BACKEND_KIND_CPU; }
    return ZWAAN_BACKEND_KIND_UNKNOWN;
}

ggml_backend_dev_t select_gpu_device_dynamic(const char * pci_bus_id) {
    const size_t n = ggml_backend_dev_count();
    const char * req_backend = std::getenv("ZWAAN_DEVICE_BACKEND");
    const bool filter_backend = (req_backend && req_backend[0] != '\0' &&
                                 std::strcmp(req_backend, "auto") != 0 &&
                                 std::strcmp(req_backend, "gpu") != 0);
    std::vector<ZwaanBackendCandidate> cands;
    cands.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (d && zwaan_backend_is_gpu_dev(d)) {
            auto caps = zwaan_backend_classify_dev(d);
            if (filter_backend && std::strcmp(caps.name, req_backend) != 0) {
                continue;
            }
            cands.push_back({i, std::move(caps)});
        }
    }
    if (cands.empty()) { return nullptr; }
    const std::string want_pci = (pci_bus_id && pci_bus_id[0]) ? zwaan_normalize_pci_bus_id(pci_bus_id) : "";
    if (!want_pci.empty()) {
        for (const auto & c : zwaan_dedup_physical_gpus(cands)) {
            if (c.caps.pci_bus_id == want_pci) {
                return ggml_backend_dev_get(c.orig_index);
            }
        }
        return nullptr;
    }
    const size_t chosen = zwaan_select_primary_gpu_index(cands, nullptr);
    return (chosen < n) ? ggml_backend_dev_get(chosen) : nullptr;
}

void quiet_ggml_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= GGML_LOG_LEVEL_ERROR && text) {
        std::fputs(text, stderr);
    }
}

std::mutex g_init_mu;
int g_engine_refcount = 0;

} // namespace

extern "C" {

ZWAAN_API zwaan_engine_params_t zwaan_engine_default_params(void) {
    zwaan_engine_params_t p{};
    p.struct_size   = sizeof(zwaan_engine_params_t);
    p.abi_version   = ZWAAN_ENGINE_ABI_VERSION;
    p.quiet_logs    = false;
    p.enable_timing = false;
    return p;
}

ZWAAN_API zwaan_model_params_t zwaan_model_default_params(void) {
    zwaan_model_params_t p{};
    p.struct_size  = sizeof(zwaan_model_params_t);
    p.abi_version  = ZWAAN_ENGINE_ABI_VERSION;
    p.n_gpu_layers = 99;
    p.n_cpu_moe    = -1;
    p.load_mode    = ZWAAN_LOAD_MODE_AUTO;
    p.lazy_mode    = ZWAAN_LAZY_MODE_AUTO;
    return p;
}

ZWAAN_API zwaan_context_params_t zwaan_context_default_params(void) {
    zwaan_context_params_t p{};
    p.struct_size     = sizeof(zwaan_context_params_t);
    p.abi_version     = ZWAAN_ENGINE_ABI_VERSION;
    p.n_ctx           = 2048;
    p.n_batch         = 512;
    p.n_ubatch        = 512;
    p.n_seq_max       = 1;
    p.n_threads       = 4;
    p.n_threads_batch = 4;
    p.kv_offload      = true;
    p.flash_attn      = true;
    p.kv_type_k       = ZWAAN_KV_DTYPE_F16;
    p.kv_type_v       = ZWAAN_KV_DTYPE_F16;
    p.prefill_mode    = ZWAAN_PREFILL_MODE_AUTO;
    return p;
}

ZWAAN_API zwaan_sampling_params_t zwaan_sampling_default_params(void) {
    zwaan_sampling_params_t p{};
    p.struct_size    = sizeof(zwaan_sampling_params_t);
    p.abi_version    = ZWAAN_ENGINE_ABI_VERSION;
    p.temperature    = 0.0f;
    p.top_k          = 0;
    p.top_p          = 1.0f;
    p.min_p          = 0.0f;
    p.repeat_penalty = 1.0f;
    p.repeat_last_n  = 0;
    p.seed           = 0;
    return p;
}

ZWAAN_API zwaan_sampling_ex_params_t zwaan_sampling_ex_default_params(void) {
    zwaan_sampling_ex_params_t p{};
    p.struct_size       = sizeof(zwaan_sampling_ex_params_t);
    p.abi_version       = ZWAAN_ENGINE_ABI_VERSION;
    p.base              = zwaan_sampling_default_params();
    p.frequency_penalty = 0.0f;
    p.presence_penalty  = 0.0f;
    p.stop_tokens       = nullptr;
    p.n_stop_tokens     = 0;
    p.out_stopped       = nullptr;
    return p;
}

ZWAAN_API uint32_t zwaan_engine_abi_version(void) {
    return ZWAAN_ENGINE_ABI_VERSION;
}

ZWAAN_API const char * zwaan_status_name(zwaan_status_t status) {
    switch (status) {
        case ZWAAN_STATUS_OK:                 return "ZWAAN_STATUS_OK";
        case ZWAAN_STATUS_INVALID_ARGUMENT:   return "ZWAAN_STATUS_INVALID_ARGUMENT";
        case ZWAAN_STATUS_INVALID_HANDLE:     return "ZWAAN_STATUS_INVALID_HANDLE";
        case ZWAAN_STATUS_ABI_MISMATCH:       return "ZWAAN_STATUS_ABI_MISMATCH";
        case ZWAAN_STATUS_OUT_OF_MEMORY:      return "ZWAAN_STATUS_OUT_OF_MEMORY";
        case ZWAAN_STATUS_ADMISSION_REJECTED: return "ZWAAN_STATUS_ADMISSION_REJECTED";
        case ZWAAN_STATUS_CANCELLED:          return "ZWAAN_STATUS_CANCELLED";
        case ZWAAN_STATUS_CONTEXT_INVALID:    return "ZWAAN_STATUS_CONTEXT_INVALID";
        case ZWAAN_STATUS_UNSUPPORTED:        return "ZWAAN_STATUS_UNSUPPORTED";
        case ZWAAN_STATUS_BUFFER_TOO_SMALL:   return "ZWAAN_STATUS_BUFFER_TOO_SMALL";
        case ZWAAN_STATUS_INTERNAL_ERROR:     return "ZWAAN_STATUS_INTERNAL_ERROR";
    }
    return "ZWAAN_STATUS_UNKNOWN";
}

ZWAAN_API const char * zwaan_last_error_message(void) {
    return last_error_cstr();
}

ZWAAN_API void zwaan_clear_last_error(void) {
    clear_last_error_impl();
}

ZWAAN_API zwaan_status_t zwaan_engine_create(
        const zwaan_engine_params_t * params,
        zwaan_engine_t **             out_engine) {
    clear_last_error_impl();
    try {
        if (!out_engine) { set_last_error("out_engine is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        *out_engine = nullptr;
        if (!validate_pod_in(params, "zwaan_engine_params_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        const zwaan_engine_params_t eff = params ? *params : zwaan_engine_default_params();

        {
            std::lock_guard<std::mutex> lk(g_init_mu);
            if (eff.quiet_logs) {
                ggml_log_set(quiet_ggml_log_cb, nullptr);
            }
            if (g_engine_refcount == 0) {
                zwaan::native::ensure_ggml_backends_loaded();
            }
            ++g_engine_refcount;
        }

        auto eng = std::make_unique<zwaan_engine>();
        eng->quiet_logs    = eff.quiet_logs;
        eng->enable_timing = eff.enable_timing;
        eng->capability_flags = ZWAAN_CAP_FLASH_ATTN
                              | ZWAAN_CAP_TOKENIZER
                              | ZWAAN_CAP_CHAT_TEMPLATE
                              | ZWAAN_CAP_MID_PREFILL_ABORT;

        ggml_backend_dev_t gpu = select_gpu_device_dynamic(nullptr);
        if (gpu) {
            const auto gpu_caps = zwaan_backend_classify_dev(gpu);
            switch (gpu_caps.kind) {
                case ZWAAN_BACKEND_CUDA:   eng->primary_backend_name = "cuda"; break;
                case ZWAAN_BACKEND_ROCM:   eng->primary_backend_name = "rocm"; break;
                case ZWAAN_BACKEND_VULKAN: eng->primary_backend_name = "vulkan"; break;
                case ZWAAN_BACKEND_METAL:  eng->primary_backend_name = "metal"; break;
                default: {
                    const uint32_t bk = map_backend_kind(ggml_backend_dev_name(gpu));
                    switch (bk) {
                        case ZWAAN_BACKEND_KIND_CUDA:   eng->primary_backend_name = "cuda"; break;
                        case ZWAAN_BACKEND_KIND_ROCM:   eng->primary_backend_name = "rocm"; break;
                        case ZWAAN_BACKEND_KIND_VULKAN: eng->primary_backend_name = "vulkan"; break;
                        case ZWAAN_BACKEND_KIND_METAL:  eng->primary_backend_name = "metal"; break;
                        default:                        eng->primary_backend_name = "gpu"; break;
                    }
                    break;
                }
            }
        } else {
            eng->primary_backend_name = "cpu";
        }
        *out_engine = eng.release();
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown C++ exception in zwaan_engine_create");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API void zwaan_engine_free(zwaan_engine_t * engine) {
    if (!engine) { return; }
    try {
        delete engine;
        std::lock_guard<std::mutex> lk(g_init_mu);
        if (g_engine_refcount > 0) { --g_engine_refcount; }
    } catch (...) {}
}

ZWAAN_API zwaan_status_t zwaan_engine_get_capabilities(
        const zwaan_engine_t *        engine,
        zwaan_engine_capabilities_t * out_caps) {
    clear_last_error_impl();
    try {
        if (!engine) { set_last_error("null engine handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_caps, "zwaan_engine_capabilities_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        std::memset(out_caps, 0, sizeof(*out_caps));
        out_caps->struct_size      = sizeof(zwaan_engine_capabilities_t);
        out_caps->abi_version      = ZWAAN_ENGINE_ABI_VERSION;
        out_caps->capability_flags = engine->capability_flags;
        copy_cstr(out_caps->implementation_name, sizeof(out_caps->implementation_name), "zwaan_native");
        copy_cstr(out_caps->backend_name, sizeof(out_caps->backend_name), engine->primary_backend_name);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_engine_get_capabilities");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_engine_discover_devices(
        const zwaan_engine_t * engine,
        zwaan_device_info_t *  out_devices,
        size_t                 max_devices,
        size_t *               out_count) {
    clear_last_error_impl();
    try {
        if (!engine) { set_last_error("null engine handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!out_count) { set_last_error("out_count is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
        const size_t total_devs = ggml_backend_dev_count();
        std::vector<ZwaanBackendCandidate> gpu_cands;
        std::vector<size_t> cpu_indices;
        for (size_t i = 0; i < total_devs; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (!d) { continue; }
            if (zwaan_backend_is_gpu_dev(d)) {
                gpu_cands.push_back({i, zwaan_backend_classify_dev(d)});
            } else if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                cpu_indices.push_back(i);
            }
        }
        const auto dedup_gpus = zwaan_dedup_physical_gpus(gpu_cands);
        const size_t total_physical = dedup_gpus.size() + cpu_indices.size();
        *out_count = total_physical;
        if (!out_devices || max_devices == 0) { return ZWAAN_STATUS_OK; }

        size_t pos = 0;
        for (const auto & c : dedup_gpus) {
            if (pos >= max_devices) { break; }
            ggml_backend_dev_t d = ggml_backend_dev_get(c.orig_index);
            auto & o = out_devices[pos++];
            std::memset(&o, 0, sizeof(o));
            o.struct_size          = sizeof(zwaan_device_info_t);
            o.abi_version          = ZWAAN_ENGINE_ABI_VERSION;
            o.device_kind          = c.caps.is_uma ? ZWAAN_DEVICE_INTEGRATED_UMA : ZWAAN_DEVICE_DISCRETE_GPU;
            o.backend_kind         = static_cast<uint32_t>(c.caps.kind);
            o.supports_async       = c.caps.supports_async;
            o.supports_events      = c.caps.supports_events;
            o.supports_pinned_host = c.caps.supports_pinned_host;
            o.supports_p3_async_dma = c.caps.has_async_p3_dma;
            o.free_vram_bytes      = c.caps.free_mem;
            o.total_vram_bytes     = c.caps.total_mem;
            copy_cstr(o.pci_bus_id, sizeof(o.pci_bus_id), c.caps.pci_bus_id);
            const char * desc = ggml_backend_dev_description(d);
            const char * nm   = ggml_backend_dev_name(d);
            copy_cstr(o.name, sizeof(o.name), (desc && desc[0]) ? desc : (nm ? nm : "gpu"));
        }
        for (size_t idx : cpu_indices) {
            if (pos >= max_devices) { break; }
            ggml_backend_dev_t d = ggml_backend_dev_get(idx);
            const auto caps = zwaan_backend_classify_dev(d);
            auto & o = out_devices[pos++];
            std::memset(&o, 0, sizeof(o));
            o.struct_size      = sizeof(zwaan_device_info_t);
            o.abi_version      = ZWAAN_ENGINE_ABI_VERSION;
            o.device_kind      = ZWAAN_DEVICE_CPU;
            o.backend_kind     = ZWAAN_BACKEND_KIND_CPU;
            o.free_vram_bytes  = caps.free_mem;
            o.total_vram_bytes = caps.total_mem;
            const char * desc = ggml_backend_dev_description(d);
            copy_cstr(o.name, sizeof(o.name), (desc && desc[0]) ? desc : "CPU");
        }
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_engine_discover_devices");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_model_load(
        zwaan_engine_t *             engine,
        const char *                 model_path,
        const zwaan_model_params_t * params,
        zwaan_model_t **             out_model) {
    clear_last_error_impl();
    try {
        if (!engine) { set_last_error("null engine handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!model_path || !model_path[0] || !out_model) {
            set_last_error("invalid model_path or out_model");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }
        *out_model = nullptr;
        if (!validate_pod_in(params, "zwaan_model_params_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        const zwaan_model_params_t eff = params ? *params : zwaan_model_default_params();

        if (eff.n_cpu_moe >= 0 || eff.n_tensor_overrides > 0) {
            set_last_error("MoE CPU offload / regex tensor overrides are unsupported in G3 dense native runtime");
            return ZWAAN_STATUS_UNSUPPORTED;
        }

        ggml_backend_dev_t gpu_dev = nullptr;
        const char * req_backend = std::getenv("ZWAAN_DEVICE_BACKEND");
        const bool explicit_gpu_backend = (req_backend && req_backend[0] != '\0' &&
                                           std::strcmp(req_backend, "auto") != 0 &&
                                           std::strcmp(req_backend, "cpu") != 0);
        if (eff.n_gpu_layers > 0) {
            gpu_dev = select_gpu_device_dynamic(eff.pci_bus_id);
            if (eff.pci_bus_id && eff.pci_bus_id[0] && !gpu_dev) {
                set_last_error(std::string("requested PCI GPU device not found: ") + eff.pci_bus_id);
                return ZWAAN_STATUS_INVALID_ARGUMENT;
            }
            if (explicit_gpu_backend && !gpu_dev) {
                set_last_error(std::string("requested backend '") + req_backend + "' is unavailable (refusing silent CPU fallback)");
                return ZWAAN_STATUS_UNSUPPORTED;
            }
        } else if (explicit_gpu_backend) {
            set_last_error(std::string("explicit backend '") + req_backend + "' conflicts with n_gpu_layers=0");
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }

        WeightMaterializeOptions wopt{};
        wopt.n_gpu_layers = eff.n_gpu_layers;
        wopt.gpu_device   = gpu_dev;
        wopt.use_mmap     = (eff.load_mode != ZWAAN_LOAD_MODE_NONE);

        std::unique_ptr<NativeWeightModel> weights;
        auto wres = NativeWeightModel::load(model_path, wopt, weights);
        if (!wres.ok) {
            set_last_error(wres.error);
            if (wres.error.find("unsupported") != std::string::npos ||
                wres.error.find("outside G3") != std::string::npos) {
                return ZWAAN_STATUS_UNSUPPORTED;
            }
            if (wres.error.find("admission rejected") != std::string::npos) {
                return ZWAAN_STATUS_ADMISSION_REJECTED;
            }
            if (wres.error.find("allocation failed") != std::string::npos) {
                return ZWAAN_STATUS_OUT_OF_MEMORY;
            }
            return ZWAAN_STATUS_INVALID_ARGUMENT;
        }

        std::unique_ptr<ZwaanTokenizer> tok;
        auto tres = ZwaanTokenizer::load(weights->gguf(), tok);
        if (!tres.ok) {
            set_last_error(tres.error);
            return (tres.error.find("unsupported") != std::string::npos)
                ? ZWAAN_STATUS_UNSUPPORTED : ZWAAN_STATUS_INVALID_ARGUMENT;
        }

        auto m = std::make_unique<zwaan_model>();
        m->engine     = engine;
        m->weights    = std::move(weights);
        m->tokenizer  = std::move(tok);
        if (eff.pci_bus_id && eff.pci_bus_id[0]) {
            m->pci_bus_id = zwaan_normalize_pci_bus_id(eff.pci_bus_id);
        }
        *out_model = m.release();
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_model_load");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API void zwaan_model_free(zwaan_model_t * model) {
    if (!model) { return; }
    try { delete model; } catch (...) {}
}

ZWAAN_API zwaan_status_t zwaan_model_get_info(
        const zwaan_model_t * model,
        zwaan_model_info_t *  out_info) {
    clear_last_error_impl();
    try {
        if (!model || !model->weights) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        if (!validate_pod_out(out_info, "zwaan_model_info_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
        const auto & a = model->weights->arch();
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->struct_size         = sizeof(zwaan_model_info_t);
        out_info->abi_version         = ZWAAN_ENGINE_ABI_VERSION;
        out_info->vocab_size          = static_cast<int32_t>(a.n_vocab);
        out_info->n_layers            = static_cast<int32_t>(a.n_layers);
        out_info->n_embd              = static_cast<int32_t>(a.n_embd);
        out_info->n_ctx_train         = static_cast<int32_t>(a.n_ctx_train);
        out_info->n_experts           = 0;
        out_info->n_experts_used      = 0;
        out_info->bos_token           = a.bos_token_id;
        out_info->eos_token           = a.eos_token_id;
        out_info->has_chat_template   = model->tokenizer && model->tokenizer->has_chat_template();
        out_info->has_recurrent_state = false;
        out_info->has_sparse_indexer  = false;
        out_info->has_per_layer_embd  = false;
        out_info->model_size_bytes    = model->weights->gguf().total_tensor_bytes();
        copy_cstr(out_info->arch_name, sizeof(out_info->arch_name), a.arch_name);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_model_get_info");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_paged_kv_params_t zwaan_paged_kv_default_params(void) {
    zwaan_paged_kv_params_t p{};
    p.struct_size         = sizeof(zwaan_paged_kv_params_t);
    p.abi_version         = ZWAAN_ENGINE_ABI_VERSION;
    p.block_size          = 16;
    p.gpu_blocks          = 0;
    p.host_blocks         = 0;
    p.enable_prefix_cache = true;
    p.use_pinned_host     = true;
    p.enable_checksums    = false;
    p.max_cached_blocks   = 0;
    p.model_revision      = nullptr;
    p.adapter_id          = nullptr;
    return p;
}

static zwaan_status_t create_context_impl(
        zwaan_model_t *                 model,
        const zwaan_context_params_t *  params,
        const zwaan_paged_kv_params_t * paged_params,
        zwaan_context_t **              out_ctx) {
    if (!model || !model->weights) { set_last_error("null model handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
    if (!out_ctx) { set_last_error("out_ctx is null"); return ZWAAN_STATUS_INVALID_ARGUMENT; }
    *out_ctx = nullptr;
    if (!validate_pod_in(params, "zwaan_context_params_t")) { return ZWAAN_STATUS_ABI_MISMATCH; }
    if (paged_params && !validate_pod_in(paged_params, "zwaan_paged_kv_params_t")) {
        return ZWAAN_STATUS_ABI_MISMATCH;
    }
    const zwaan_context_params_t eff = params ? *params : zwaan_context_default_params();

    if (eff.prefill_mode == ZWAAN_PREFILL_MODE_LAYER_MAJOR_P3) {
        set_last_error("P3 layer-major MoE prefill is unsupported in G3 dense native runtime");
        return ZWAAN_STATUS_UNSUPPORTED;
    }
    if (eff.adaptive_mtp) {
        set_last_error("adaptive_mtp is unsupported in G3 native runtime");
        return ZWAAN_STATUS_UNSUPPORTED;
    }

    ggml_type tk = GGML_TYPE_F16, tv = GGML_TYPE_F16;
    std::string kverr;
    if (!map_kv_dtype(eff.kv_type_k, tk, kverr) || !map_kv_dtype(eff.kv_type_v, tv, kverr)) {
        set_last_error(kverr);
        return ZWAAN_STATUS_UNSUPPORTED;
    }

    Qwen2ContextConfig cfg{};
    cfg.n_ctx           = eff.n_ctx > 0 ? static_cast<int32_t>(eff.n_ctx) : 2048;
    cfg.n_ubatch        = eff.n_ubatch > 0 ? static_cast<int32_t>(eff.n_ubatch) : 512;
    cfg.n_seq_max       = eff.n_seq_max > 0 ? static_cast<int32_t>(eff.n_seq_max) : 1;
    cfg.n_threads       = eff.n_threads > 0 ? eff.n_threads : 4;
    cfg.n_threads_batch = eff.n_threads_batch > 0 ? eff.n_threads_batch : cfg.n_threads;
    cfg.kv_type_k       = tk;
    cfg.kv_type_v       = tv;
    cfg.kv_offload      = eff.kv_offload;
    cfg.attn_dispatch   = eff.flash_attn ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;

    if (paged_params) {
        cfg.paged_kv                = true;
        cfg.paged_block_size        = paged_params->block_size > 0 ? paged_params->block_size : 16u;
        cfg.paged_gpu_blocks        = paged_params->gpu_blocks;
        cfg.paged_host_blocks       = paged_params->host_blocks;
        cfg.paged_prefix_cache      = paged_params->enable_prefix_cache;
        cfg.paged_pinned_host       = paged_params->use_pinned_host;
        cfg.paged_checksums         = paged_params->enable_checksums;
        cfg.paged_max_cached_blocks = paged_params->max_cached_blocks;
        if (paged_params->model_revision) { cfg.model_revision = paged_params->model_revision; }
        if (paged_params->adapter_id)     { cfg.adapter_id = paged_params->adapter_id; }
    }

    std::unique_ptr<Qwen2Runner> runner;
    auto r = Qwen2Runner::create(*model->weights, cfg, runner);
    if (!r.ok()) {
        set_last_error(r.error);
        return map_exec_status(r.status);
    }

    auto ctx = std::make_unique<zwaan_context>();
    ctx->model         = model;
    ctx->runner        = std::move(runner);
    ctx->enable_timing = model->engine ? model->engine->enable_timing : false;
    *out_ctx = ctx.release();
    return ZWAAN_STATUS_OK;
}

ZWAAN_API zwaan_status_t zwaan_context_create(
        zwaan_model_t *                model,
        const zwaan_context_params_t * params,
        zwaan_context_t **             out_ctx) {
    clear_last_error_impl();
    try {
        return create_context_impl(model, params, nullptr, out_ctx);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_context_create");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API zwaan_status_t zwaan_context_create_paged(
        zwaan_model_t *                 model,
        const zwaan_context_params_t *  params,
        const zwaan_paged_kv_params_t * paged_params,
        zwaan_context_t **              out_ctx) {
    clear_last_error_impl();
    try {
        if (paged_params && !validate_pod_in(paged_params, "zwaan_paged_kv_params_t")) {
            return ZWAAN_STATUS_ABI_MISMATCH;
        }
        const zwaan_paged_kv_params_t eff = paged_params ? *paged_params : zwaan_paged_kv_default_params();
        return create_context_impl(model, params, &eff, out_ctx);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_context_create_paged");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API void zwaan_context_free(zwaan_context_t * ctx) {
    if (!ctx) { return; }
    try { delete ctx; } catch (...) {}
}

ZWAAN_API bool zwaan_context_is_invalid(const zwaan_context_t * ctx) {
    if (!ctx || !ctx->runner) { return true; }
    return ctx->runner->is_invalid();
}

ZWAAN_API zwaan_status_t zwaan_context_reset(zwaan_context_t * ctx) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        auto r = ctx->runner->reset();
        if (!r.ok()) { set_last_error(r.error); }
        return map_exec_status(r.status);
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_context_reset");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

ZWAAN_API void zwaan_context_cancel(zwaan_context_t * ctx) {
    if (!ctx || !ctx->runner) { return; }
    ctx->runner->cancel();
}

ZWAAN_API void zwaan_context_reset_cancel(zwaan_context_t * ctx) {
    if (!ctx || !ctx->runner) { return; }
    ctx->runner->reset_cancel();
}

ZWAAN_API zwaan_status_t zwaan_context_set_abort_callback(
        zwaan_context_t *       ctx,
        zwaan_abort_callback_fn callback,
        void *                  user_data) {
    clear_last_error_impl();
    try {
        if (!ctx || !ctx->runner) { set_last_error("null context handle"); return ZWAAN_STATUS_INVALID_HANDLE; }
        ctx->runner->set_abort_callback(callback, user_data);
        return ZWAAN_STATUS_OK;
    } catch (const std::exception & e) {
        set_last_error(e.what());
        return ZWAAN_STATUS_INTERNAL_ERROR;
    } catch (...) {
        set_last_error("unknown exception in zwaan_context_set_abort_callback");
        return ZWAAN_STATUS_INTERNAL_ERROR;
    }
}

} // extern "C"
