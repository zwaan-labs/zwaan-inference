// Zwaan Native Multimodal Sidecar: GGUF mmproj Loader & Admission Estimator (D-ABI-2).
// Zero libmtmd / libllama / libgomp / libpython dependencies (pure libggml + zwaan_native_core).

#include "zwaan_mm_internal.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace zwaan::mm {

using zwaan::native::ArchKind;
using zwaan::native::LoaderOptions;
using zwaan::native::NativeGgufModel;
using zwaan::native::TensorDesc;

MmLoadedModel::~MmLoadedModel() {
    if (weights_buf) {
        ggml_backend_buffer_free(weights_buf);
        weights_buf = nullptr;
    }
    if (weights_ctx) {
        ggml_free(weights_ctx);
        weights_ctx = nullptr;
    }
}

uint64_t mm_sat_add(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
        ? std::numeric_limits<uint64_t>::max()
        : (a + b);
}

uint64_t mm_sat_mul(uint64_t a, uint64_t b) {
    return (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
        ? std::numeric_limits<uint64_t>::max()
        : (a * b);
}

void mm_set_cpu_threads(ggml_backend_t backend, int32_t n_threads) {
    if (!backend || n_threads <= 0) { return; }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) { return; }
    auto fn = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (fn) { fn(backend, n_threads); }
}

const char * mm_arch_kind_name(ArchKind kind) {
    switch (kind) {
        case ArchKind::MmLlava:        return "llava";
        case ArchKind::MmPixtral:      return "pixtral";
        case ArchKind::MmQwen2Vl:      return "qwen2vl";
        case ArchKind::MmQwen3Vl:      return "qwen3vl";
        case ArchKind::MmQwen3VlMoe:   return "qwen3vlmoe";
        case ArchKind::MmMiniCpmV:     return "minicpmv";
        case ArchKind::MmInternVl:     return "internvl";
        case ArchKind::MmMoondream:    return "moondream";
        case ArchKind::MmClipMmproj:   return "clip-mmproj";
        case ArchKind::MmCogVlm:       return "cogvlm";
        case ArchKind::MmHunyuanVl:    return "hunyuan_vl";
        case ArchKind::MmDeepSeek2Ocr: return "deepseek2-ocr";
        case ArchKind::MmPaddleOcr:    return "paddleocr";
        case ArchKind::MmGemma3n:      return "gemma3n";
        case ArchKind::MmMllama:       return "mllama";
        case ArchKind::MmChameleon:    return "chameleon";
        default:                       return "unknown";
    }
}

namespace {

MmResult fail_mm(zwaan_status_t st, const std::string & msg) {
    return MmResult{st, msg};
}

bool match_arch_string(const std::string & s, ArchKind & kind, zwaan_mm_arch_t & abi) {
    if (s == "llava" || s == "mlp" || s == "mlp_norm" || s == "ldp" || s == "ldpv2") {
        kind = ArchKind::MmLlava; abi = ZWAAN_MM_ARCH_LLAVA; return true;
    }
    if (s == "pixtral") {
        kind = ArchKind::MmPixtral; abi = ZWAAN_MM_ARCH_PIXTRAL; return true;
    }
    if (s == "qwen2vl" || s == "qwen2vl_merger" || s == "qwen25vl" || s == "qwen2.5vl" || s == "qwen2.5vl_merger") {
        kind = ArchKind::MmQwen2Vl; abi = ZWAAN_MM_ARCH_QWEN2VL; return true;
    }
    if (s == "qwen3vl" || s == "qwen3vl_merger") {
        kind = ArchKind::MmQwen3Vl; abi = ZWAAN_MM_ARCH_QWEN3VL; return true;
    }
    if (s == "qwen3vlmoe" || s == "qwen3vl_moe") {
        kind = ArchKind::MmQwen3VlMoe; abi = ZWAAN_MM_ARCH_QWEN3VLMOE; return true;
    }
    if (s == "minicpmv" || s == "minicpmo" || s == "resampler" ||
        s == "minicpmv4_6" || s == "minicpmv4_7" || s == "minicpm_ocr_1_0") {
        kind = ArchKind::MmMiniCpmV; abi = ZWAAN_MM_ARCH_MINICPMV; return true;
    }
    if (s == "internvl") {
        kind = ArchKind::MmInternVl; abi = ZWAAN_MM_ARCH_INTERNVL; return true;
    }
    if (s == "moondream" || s == "moondream2") {
        kind = ArchKind::MmMoondream; abi = ZWAAN_MM_ARCH_MOONDREAM; return true;
    }
    if (s == "clip-mmproj" || s == "siglip" || s == "gemma3") {
        kind = ArchKind::MmClipMmproj; abi = ZWAAN_MM_ARCH_CLIP_MMPROJ; return true;
    }
    if (s == "cogvlm") {
        kind = ArchKind::MmCogVlm; abi = ZWAAN_MM_ARCH_COGVLM; return true;
    }
    if (s == "hunyuan_vl" || s == "hunyuan-vl" || s == "hunyuanvl") {
        kind = ArchKind::MmHunyuanVl; abi = ZWAAN_MM_ARCH_HUNYUAN_VL; return true;
    }
    if (s == "deepseek2-ocr" || s == "deepseek2ocr" || s == "deepseekocr" || s == "deepseekocr2") {
        kind = ArchKind::MmDeepSeek2Ocr; abi = ZWAAN_MM_ARCH_DEEPSEEK2_OCR; return true;
    }
    if (s == "paddleocr") {
        kind = ArchKind::MmPaddleOcr; abi = ZWAAN_MM_ARCH_PADDLEOCR; return true;
    }
    if (s == "gemma3n" || s == "gemma3nv" || s == "gemma3na") {
        kind = ArchKind::MmGemma3n; abi = ZWAAN_MM_ARCH_GEMMA3N; return true;
    }
    if (s == "mllama" || s == "llama3.2-vision") {
        kind = ArchKind::MmMllama; abi = ZWAAN_MM_ARCH_MLLAMA; return true;
    }
    if (s == "chameleon") {
        kind = ArchKind::MmChameleon; abi = ZWAAN_MM_ARCH_CHAMELEON; return true;
    }
    return false;
}

bool valid_mm_dtype(int32_t tid) {
    if (tid < 0 || tid >= static_cast<int32_t>(GGML_TYPE_COUNT)) { return false; }
    const auto t = static_cast<ggml_type>(tid);
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 ||
           t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
}

struct TensorLoadSpec {
    std::string   name;
    ggml_tensor **dst = nullptr;
    bool          required = false;
    bool          force_f32 = false;
};

int64_t kv_i64_any(const NativeGgufModel & g, const char * k1, const char * k2, int64_t def) {
    if (auto v = g.kv_i64(k1)) { return *v; }
    if (k2) { if (auto v = g.kv_i64(k2)) { return *v; } }
    return def;
}

double kv_f64_any(const NativeGgufModel & g, const char * k1, const char * k2, double def) {
    if (auto v = g.kv_f64(k1)) { return *v; }
    if (k2) { if (auto v = g.kv_f64(k2)) { return *v; } }
    return def;
}

bool kv_bool_any(const NativeGgufModel & g, const char * k1, const char * k2, bool def) {
    if (auto v = g.kv_bool(k1)) { return *v; }
    if (k2) { if (auto v = g.kv_bool(k2)) { return *v; } }
    return def;
}

void assign_arch_defaults(MmConfig & c) {
    c.fusion = ZWAAN_MM_FUSION_SOFT_TOKEN;
    switch (c.arch_kind) {
        case ArchKind::MmLlava:
            c.projector = ZWAAN_MM_PROJ_MLP;
            c.use_cls_token = true;
            c.drop_cls_after_vit = true;
            break;
        case ArchKind::MmPixtral:
            c.projector = ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP;
            c.use_rms_norm_vis = true;
            c.use_silu_ffn = true;
            c.use_2d_rope = true;
            break;
        case ArchKind::MmQwen2Vl:
            c.projector = ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP;
            c.fusion = ZWAAN_MM_FUSION_MROPE_3D;
            c.use_2d_rope = true;
            break;
        case ArchKind::MmQwen3Vl:
            c.projector = ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP;
            c.fusion = ZWAAN_MM_FUSION_MROPE_3D_DEEPSTACK;
            c.use_2d_rope = true;
            break;
        case ArchKind::MmQwen3VlMoe:
            c.projector = ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP;
            c.fusion = ZWAAN_MM_FUSION_MROPE_3D_DEEPSTACK;
            c.use_2d_rope = true;
            break;
        case ArchKind::MmMiniCpmV:
            c.projector = ZWAAN_MM_PROJ_RESAMPLER;
            c.supports_tiling = true;
            break;
        case ArchKind::MmInternVl:
            c.projector = ZWAAN_MM_PROJ_PIXEL_SHUFFLE_MLP;
            c.use_cls_token = true;
            c.drop_cls_after_vit = true;
            c.supports_tiling = true;
            break;
        case ArchKind::MmMoondream:
            c.projector = ZWAAN_MM_PROJ_MLP;
            break;
        case ArchKind::MmClipMmproj:
            c.projector = ZWAAN_MM_PROJ_AVG_POOL_PROJ;
            break;
        case ArchKind::MmCogVlm:
            c.projector = ZWAAN_MM_PROJ_MLP;
            c.use_cls_token = true;
            c.drop_cls_after_vit = true;
            break;
        case ArchKind::MmHunyuanVl:
            c.projector = ZWAAN_MM_PROJ_CONV2D_PERCEIVER;
            break;
        case ArchKind::MmDeepSeek2Ocr:
            c.projector = ZWAAN_MM_PROJ_CONV2D_PERCEIVER;
            break;
        case ArchKind::MmPaddleOcr:
            c.projector = ZWAAN_MM_PROJ_PIXEL_SHUFFLE_MLP;
            c.fusion = ZWAAN_MM_FUSION_MROPE_3D;
            c.use_2d_rope = true;
            break;
        case ArchKind::MmGemma3n:
            c.projector = ZWAAN_MM_PROJ_AVG_POOL_PROJ;
            c.fusion = ZWAAN_MM_FUSION_GEMMA3N_ALTUP_PLE;
            break;
        case ArchKind::MmMllama:
            c.projector = ZWAAN_MM_PROJ_CROSS_KV_PROJ;
            c.fusion = ZWAAN_MM_FUSION_CROSS_KV;
            c.use_cls_token = true;
            c.drop_cls_after_vit = true;
            break;
        case ArchKind::MmChameleon:
            c.projector = ZWAAN_MM_PROJ_VQ_CODEBOOK;
            c.fusion = ZWAAN_MM_FUSION_VQ_DISCRETE;
            break;
        default:
            break;
    }
}

bool tensor_bytes_finite_f32(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
    }
    return true;
}

MmResult copy_tensor_payload(
        const NativeGgufModel & gguf,
        const TensorDesc &      td,
        ggml_tensor *           dst) {
    const auto src_type = static_cast<ggml_type>(td.quant.type_id);
    const uint8_t * src_ptr = gguf.tensor_data(td);
    std::vector<uint8_t> tmp;
    if (!src_ptr) {
        tmp.resize(static_cast<size_t>(td.nbytes));
        auto r = gguf.read_tensor_bytes(td, tmp.data(), tmp.size());
        if (!r) { return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "failed reading tensor " + td.name + ": " + r.message); }
        src_ptr = tmp.data();
    }
    if (dst->type == src_type) {
        const size_t nb = ggml_nbytes(dst);
        if (nb != td.nbytes) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "byte size mismatch on tensor " + td.name);
        }
        std::memcpy(dst->data, src_ptr, nb);
        if (dst->type == GGML_TYPE_F32 &&
            !tensor_bytes_finite_f32(static_cast<const float *>(dst->data), static_cast<size_t>(ggml_nelements(dst)))) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "non-finite F32 values in tensor " + td.name);
        }
        return {};
    }
    // Upcast to F32 for conv/norm/bias tensors when backend ops expect F32.
    if (dst->type == GGML_TYPE_F32) {
        const ggml_type_traits * tr = ggml_get_type_traits(src_type);
        if (!tr || !tr->to_float) {
            return fail_mm(ZWAAN_STATUS_UNSUPPORTED, "cannot dequantize tensor " + td.name + " to F32");
        }
        const int64_t ne = ggml_nelements(dst);
        tr->to_float(src_ptr, static_cast<float *>(dst->data), ne);
        if (!tensor_bytes_finite_f32(static_cast<const float *>(dst->data), static_cast<size_t>(ne))) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "non-finite values after dequant on tensor " + td.name);
        }
        return {};
    }
    return fail_mm(ZWAAN_STATUS_UNSUPPORTED, "incompatible dtype conversion on tensor " + td.name);
}

} // namespace

MmMemoryEstimate estimate_mm_memory(
        const MmConfig & cfg,
        uint64_t         weight_bytes,
        int64_t          n_patches_x,
        int64_t          n_patches_y,
        int64_t          n_tiles,
        int64_t          n_audio_frames,
        int64_t          text_n_tokens) {
    MmMemoryEstimate e{};
    e.weight_bytes = weight_bytes;

    const uint64_t px = static_cast<uint64_t>(std::max<int64_t>(0, n_patches_x));
    const uint64_t py = static_cast<uint64_t>(std::max<int64_t>(0, n_patches_y));
    const uint64_t tiles = static_cast<uint64_t>(std::max<int64_t>(1, n_tiles));
    const uint64_t np = mm_sat_add(mm_sat_mul(px, py), cfg.use_cls_token ? 1u : 0u);
    const uint64_t embd = static_cast<uint64_t>(std::max<int64_t>(0, cfg.n_embd_vis));
    const uint64_t ff = static_cast<uint64_t>(std::max<int64_t>(0, cfg.n_ff_vis));
    const uint64_t n_head = static_cast<uint64_t>(std::max<int64_t>(0, cfg.n_head_vis));
    const uint64_t embd_out = static_cast<uint64_t>(std::max<int64_t>(0, cfg.n_embd_out));
    const uint64_t merge = static_cast<uint64_t>(std::max<int64_t>(1, cfg.spatial_merge));

    if (np > 0 && embd > 0) {
        // Hidden activations + QKV + non-causal attn matrix [np * np * n_head] + FFN + projector buffer.
        const uint64_t hidden = mm_sat_mul(mm_sat_mul(np, embd), sizeof(float));
        const uint64_t qkv = mm_sat_mul(hidden, 3u);
        const uint64_t attn_scores = mm_sat_mul(mm_sat_mul(mm_sat_mul(np, np), n_head), sizeof(float));
        const uint64_t ffn_act = mm_sat_mul(mm_sat_mul(np, ff), sizeof(float));
        const uint64_t patch_in = mm_sat_mul(
            mm_sat_mul(np, static_cast<uint64_t>(std::max<int64_t>(1, cfg.patch_size * cfg.patch_size * cfg.n_channels))),
            sizeof(float));
        const uint64_t ds_layers = static_cast<uint64_t>(std::max<int64_t>(0, cfg.n_deepstack_layers));
        const uint64_t proj_out = mm_sat_mul(
            mm_sat_mul(std::max<uint64_t>(1, np / mm_sat_mul(merge, merge)),
                       mm_sat_mul(embd_out, mm_sat_add(1u, ds_layers))),
            sizeof(float));
        const uint64_t per_tile = mm_sat_add(
            mm_sat_add(mm_sat_add(hidden * 2u, qkv), attn_scores),
            mm_sat_add(ffn_act, mm_sat_add(patch_in, proj_out)));
        e.vision_activation_bytes = mm_sat_mul(per_tile, tiles);
    }

    if (cfg.has_audio && n_audio_frames > 0 && cfg.n_embd_aud > 0) {
        const uint64_t nf = static_cast<uint64_t>(n_audio_frames);
        const uint64_t ae = static_cast<uint64_t>(cfg.n_embd_aud);
        const uint64_t af = static_cast<uint64_t>(std::max<int64_t>(ae, cfg.n_ff_aud));
        const uint64_t ah = static_cast<uint64_t>(std::max<int64_t>(1, cfg.n_head_aud));
        const uint64_t a_scores = mm_sat_mul(mm_sat_mul(mm_sat_mul(nf, nf), ah), sizeof(float));
        const uint64_t a_ffn = mm_sat_mul(mm_sat_mul(nf, mm_sat_add(ae * 4u, af)), sizeof(float));
        e.audio_activation_bytes = mm_sat_add(a_scores, a_ffn);
    }

    if (cfg.arch_kind == ArchKind::MmMllama && cfg.n_cross_kv_layers > 0 && np > 0) {
        const uint64_t n_vis_out = std::max<uint64_t>(1, mm_sat_mul(px, py) / mm_sat_mul(merge, merge));
        const uint64_t kv_dim = mm_sat_mul(static_cast<uint64_t>(std::max<int64_t>(1, cfg.n_cross_head_kv)),
                                           static_cast<uint64_t>(std::max<int64_t>(1, cfg.cross_head_dim)));
        e.cross_kv_bytes = mm_sat_mul(
            mm_sat_mul(2u, static_cast<uint64_t>(cfg.n_cross_kv_layers)),
            mm_sat_mul(mm_sat_mul(n_vis_out, kv_dim), sizeof(float)));
    }

    if (text_n_tokens > 0 && embd_out > 0) {
        const uint64_t nt = static_cast<uint64_t>(text_n_tokens);
        uint64_t mult = 2u;
        if (cfg.arch_kind == ArchKind::MmGemma3n && cfg.n_altup > 1) {
            mult = mm_sat_add(mult, static_cast<uint64_t>(cfg.n_altup) * 2u);
        }
        e.fusion_scratch_bytes = mm_sat_mul(mm_sat_mul(nt, embd_out), mm_sat_mul(mult, sizeof(float)));
    }

    e.total_bytes = mm_sat_add(
        mm_sat_add(e.weight_bytes, e.vision_activation_bytes),
        mm_sat_add(mm_sat_add(e.audio_activation_bytes, e.cross_kv_bytes), e.fusion_scratch_bytes));
    return e;
}

MmResult load_mmproj_model(
        const char *                     path,
        const zwaan_mm_params_t &        params,
        std::unique_ptr<MmLoadedModel> & out_model,
        ggml_backend_t                   cpu_backend) {
    out_model.reset();
    if (!path || path[0] == '\0') {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "mmproj_path is null or empty");
    }

    LoaderOptions opts{};
    opts.map_tensors = true;
    std::unique_ptr<NativeGgufModel> gguf;
    auto open_err = NativeGgufModel::open(path, opts, gguf);
    if (!open_err) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "failed to parse mmproj GGUF: " + open_err.message);
    }

    auto loaded = std::make_unique<MmLoadedModel>();
    MmConfig & c = loaded->cfg;

    const std::string arch_str = gguf->kv_string("general.architecture").value_or("");
    const std::string proj_str = gguf->kv_string("clip.projector_type")
        .value_or(gguf->kv_string("clip.vision.projector_type").value_or(""));
    if (arch_str.empty()) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "mmproj missing general.architecture");
    }

    bool matched = false;
    if (arch_str == "clip" && !proj_str.empty()) {
        matched = match_arch_string(proj_str, c.arch_kind, c.abi_arch);
        if (!matched) {
            return fail_mm(ZWAAN_STATUS_UNSUPPORTED, "unsupported clip.projector_type '" + proj_str + "'");
        }
    } else if (arch_str == "clip") {
        c.arch_kind = ArchKind::MmClipMmproj;
        c.abi_arch  = ZWAAN_MM_ARCH_CLIP_MMPROJ;
        matched = true;
    } else {
        matched = match_arch_string(arch_str, c.arch_kind, c.abi_arch);
    }
    if (!matched) {
        return fail_mm(ZWAAN_STATUS_UNSUPPORTED, "unsupported multimodal architecture '" + arch_str + "'");
    }
    c.arch_name = mm_arch_kind_name(c.arch_kind);
    assign_arch_defaults(c);

    // Parse vision metadata strictly from GGUF KV.
    c.n_embd_vis          = kv_i64_any(*gguf, "clip.vision.embedding_length", "mm.vision.embedding_length", 0);
    c.n_embd_out          = kv_i64_any(*gguf, "clip.vision.projection_dim", "mm.projection_dim", 0);
    c.n_ff_vis            = kv_i64_any(*gguf, "clip.vision.feed_forward_length", "mm.vision.feed_forward_length", 0);
    c.n_head_vis          = kv_i64_any(*gguf, "clip.vision.attention.head_count", "mm.vision.attention.head_count", 0);
    c.n_layers_vis        = kv_i64_any(*gguf, "clip.vision.block_count", "mm.vision.block_count", 0);
    c.patch_size          = kv_i64_any(*gguf, "clip.vision.patch_size", "mm.vision.patch_size", 0);
    c.temporal_patch_size = kv_i64_any(*gguf, "clip.vision.temporal_patch_size", "mm.vision.temporal_patch_size", 1);
    c.image_size          = kv_i64_any(*gguf, "clip.vision.image_size", "mm.vision.image_size", 0);
    c.spatial_merge       = kv_i64_any(*gguf, "clip.vision.spatial_merge_size", "mm.vision.spatial_merge_size",
                                       (c.arch_kind == ArchKind::MmQwen2Vl || c.arch_kind == ArchKind::MmQwen3Vl ||
                                        c.arch_kind == ArchKind::MmQwen3VlMoe || c.arch_kind == ArchKind::MmInternVl ||
                                        c.arch_kind == ArchKind::MmPaddleOcr) ? 2 : 1);
    c.n_deepstack_layers  = kv_i64_any(*gguf, "clip.vision.deepstack_layers", "qwen3vl.num_deepstack_layers", 0);
    c.resampler_queries   = kv_i64_any(*gguf, "clip.vision.resampler_query_num", "mm.resampler.query_num", 4);
    c.window_attn_pattern = kv_i64_any(*gguf, "clip.vision.n_wa_pattern", nullptr, 0);
    c.norm_eps            = static_cast<float>(kv_f64_any(*gguf, "clip.vision.attention.layer_norm_epsilon", nullptr, 1e-5));
    c.rope_theta          = static_cast<float>(kv_f64_any(*gguf, "clip.vision.rope_theta", nullptr, 10000.0));
    if (proj_str == "qwen2.5vl_merger" || proj_str == "qwen25vl" || proj_str == "qwen2.5vl" ||
        arch_str == "qwen25vl" || arch_str == "qwen2.5vl") {
        c.use_rms_norm_vis = true; // tools/mtmd/models/qwen2vl.cpp:13-15
    }
    c.use_rms_norm_vis    = kv_bool_any(*gguf, "clip.vision.use_rms_norm", nullptr, c.use_rms_norm_vis);
    c.use_gelu_quick      = kv_bool_any(*gguf, "clip.use_gelu", nullptr, false) == false &&
                            gguf->kv_bool("clip.use_quick_gelu").value_or(false);
    c.use_silu_ffn        = kv_bool_any(*gguf, "clip.use_silu", nullptr, c.use_silu_ffn);
    c.supports_tiling     = kv_bool_any(*gguf, "clip.vision.supports_tiling", nullptr, c.supports_tiling);
    c.tile_size           = kv_i64_any(*gguf, "clip.vision.tile_size", nullptr, c.image_size);
    c.swin_norm           = kv_bool_any(*gguf, "chameleon.swin_norm", nullptr, false);

    if (c.n_embd_vis <= 0 || c.n_embd_out <= 0 || c.n_ff_vis <= 0 || c.n_head_vis <= 0 ||
        c.n_layers_vis <= 0 || c.n_layers_vis > 128 || c.patch_size <= 0 ||
        c.temporal_patch_size <= 0 || c.image_size <= 0 || c.spatial_merge <= 0) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "invalid or missing vision metadata dimensions in mmproj");
    }
    if ((c.n_embd_vis % c.n_head_vis) != 0) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "vision embedding_length not divisible by head_count");
    }
    if ((c.image_size % c.patch_size) != 0) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "vision image_size not divisible by patch_size");
    }
    if (!(c.norm_eps > 0.0f) || !std::isfinite(c.norm_eps)) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "invalid vision norm_eps");
    }
    c.head_dim_vis = c.n_embd_vis / c.n_head_vis;
    if (c.use_2d_rope && (c.head_dim_vis < 4 || (c.head_dim_vis % 4) != 0)) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "2D Vision RoPE requires head_dim divisible by 4");
    }
    if (c.spatial_merge > 1 && ((c.image_size / c.patch_size) % c.spatial_merge) != 0) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "vision patch grid not divisible by spatial_merge");
    }
    if (proj_str == "mlp_norm") {
        c.projector = ZWAAN_MM_PROJ_MLP_NORM;
    }

    // Optional audio Conformer metadata.
    c.has_audio = kv_bool_any(*gguf, "clip.has_audio_encoder", "mm.has_audio_encoder", false);
    if (c.has_audio) {
        c.n_embd_aud        = kv_i64_any(*gguf, "clip.audio.embedding_length", nullptr, 0);
        c.n_ff_aud          = kv_i64_any(*gguf, "clip.audio.feed_forward_length", nullptr, 0);
        c.n_head_aud        = kv_i64_any(*gguf, "clip.audio.attention.head_count", nullptr, 0);
        c.n_layers_aud      = kv_i64_any(*gguf, "clip.audio.block_count", nullptr, 0);
        c.n_mel_bins        = kv_i64_any(*gguf, "clip.audio.num_mel_bins", nullptr, 16);
        c.audio_conv_kernel = kv_i64_any(*gguf, "clip.audio.conv_kernel", nullptr, 3);
        if (c.n_embd_aud <= 0 || c.n_ff_aud <= 0 || c.n_head_aud <= 0 ||
            c.n_layers_aud <= 0 || (c.n_embd_aud % c.n_head_aud) != 0 || c.n_mel_bins <= 0) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "invalid audio Conformer metadata in mmproj");
        }
        c.head_dim_aud = c.n_embd_aud / c.n_head_aud;
    }

    // Architecture-specific fusion metadata.
    if (c.arch_kind == ArchKind::MmMllama) {
        c.n_cross_kv_layers = kv_i64_any(*gguf, "mllama.cross_attention_layers", nullptr, 1);
        c.n_cross_head_kv   = kv_i64_any(*gguf, "mllama.cross_head_count_kv", nullptr, 1);
        c.cross_head_dim    = kv_i64_any(*gguf, "mllama.cross_head_dim", nullptr, c.n_embd_out);
        if (c.n_cross_kv_layers <= 0 || c.n_cross_head_kv <= 0 || c.cross_head_dim <= 0) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "invalid mllama cross-KV metadata");
        }
    }
    if (c.arch_kind == ArchKind::MmChameleon) {
        c.vq_codebook_size = kv_i64_any(*gguf, "chameleon.vq_codebook_size", nullptr, 0);
        c.vq_token_offset  = kv_i64_any(*gguf, "chameleon.vq_token_offset", nullptr, 4);
        c.vq_latent_dim    = kv_i64_any(*gguf, "chameleon.vq_latent_dim", nullptr, c.n_embd_out);
        if (c.vq_codebook_size <= 0 || c.vq_latent_dim <= 0) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "invalid chameleon VQ metadata");
        }
    }
    if (c.arch_kind == ArchKind::MmGemma3n) {
        c.n_altup         = kv_i64_any(*gguf, "gemma3n.altup.num_inputs", nullptr, 2);
        c.i_altup_act     = kv_i64_any(*gguf, "gemma3n.altup.active_idx", nullptr, 0);
        c.laurel_rank     = kv_i64_any(*gguf, "gemma3n.laurel_rank", nullptr, 0);
        c.n_embd_altup    = kv_i64_any(*gguf, "gemma3n.embedding_length_per_layer", nullptr, 0);
        c.n_fusion_layers = kv_i64_any(*gguf, "gemma3n.block_count", nullptr, 0);
        c.fusion_vocab_size = kv_i64_any(*gguf, "gemma3n.vocab_size", nullptr, 0);
        c.matformer_ff_dim  = kv_i64_any(*gguf, "gemma3n.matformer_ff_dim", nullptr, 0);
        if (c.n_altup < 2 || c.i_altup_act < 0 || c.i_altup_act >= c.n_altup) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "invalid gemma3n AltUp metadata");
        }
    }

    // Build tensor load manifest & compute pre-allocation weight byte count.
    std::vector<TensorLoadSpec> specs;
    auto push = [&](const std::string & name, ggml_tensor ** dst, bool req, bool force_f32) {
        specs.push_back(TensorLoadSpec{name, dst, req, force_f32});
    };

    push("v.patch_embd.weight", &loaded->patch_embd_w, true, true);
    push("v.patch_embd.bias", &loaded->patch_embd_b, false, true);
    push("v.class_embd", &loaded->cls_embd, c.use_cls_token, true);
    push("v.position_embd.weight", &loaded->pos_embd, !c.use_2d_rope, true);
    push("v.pre_ln.weight", &loaded->pre_ln_w, false, true);
    push("v.pre_ln.bias", &loaded->pre_ln_b, false, true);
    push("v.post_ln.weight", &loaded->post_ln_w, false, true);
    push("v.post_ln.bias", &loaded->post_ln_b, false, true);

    loaded->vis_layers.resize(static_cast<size_t>(c.n_layers_vis));
    for (int64_t il = 0; il < c.n_layers_vis; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        auto & l = loaded->vis_layers[static_cast<size_t>(il)];
        push(p + "ln1.weight", &l.ln1_w, true, true);
        push(p + "ln1.bias", &l.ln1_b, false, true);
        const bool has_qkv = (gguf->find_tensor(p + "attn_qkv.weight") != nullptr);
        if (has_qkv) {
            push(p + "attn_qkv.weight", &l.qkv_w, true, false);
            push(p + "attn_qkv.bias", &l.qkv_b, false, true);
        } else {
            push(p + "attn_q.weight", &l.q_w, true, false);
            push(p + "attn_q.bias", &l.q_b, false, true);
            push(p + "attn_k.weight", &l.k_w, true, false);
            push(p + "attn_k.bias", &l.k_b, false, true);
            push(p + "attn_v.weight", &l.v_w, true, false);
            push(p + "attn_v.bias", &l.v_b, false, true);
        }
        push(p + "attn_out.weight", &l.o_w, true, false);
        push(p + "attn_out.bias", &l.o_b, false, true);
        push(p + "ln2.weight", &l.ln2_w, true, true);
        push(p + "ln2.bias", &l.ln2_b, false, true);
        push(p + "ffn_gate.weight", &l.ff_gate_w, false, false);
        push(p + "ffn_gate.bias", &l.ff_gate_b, false, true);
        push(p + "ffn_up.weight", &l.ff_up_w, true, false);
        push(p + "ffn_up.bias", &l.ff_up_b, false, true);
        push(p + "ffn_down.weight", &l.ff_down_w, true, false);
        push(p + "ffn_down.bias", &l.ff_down_b, false, true);
        if (c.n_deepstack_layers > 0 && il < c.n_deepstack_layers) {
            push(p + "deepstack_norm.weight", &l.ds_norm_w, true, true);
            push(p + "deepstack_norm.bias", &l.ds_norm_b, false, true);
            push(p + "deepstack_fc1.weight", &l.ds_fc1_w, true, false);
            push(p + "deepstack_fc1.bias", &l.ds_fc1_b, false, true);
            push(p + "deepstack_fc2.weight", &l.ds_fc2_w, true, false);
            push(p + "deepstack_fc2.bias", &l.ds_fc2_b, false, true);
        }
    }

    // Projector tensors
    const bool need_mlp = (c.projector == ZWAAN_MM_PROJ_MLP || c.projector == ZWAAN_MM_PROJ_MLP_NORM ||
                           c.projector == ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP ||
                           c.projector == ZWAAN_MM_PROJ_PIXEL_SHUFFLE_MLP);
    if (need_mlp) {
        push("mm.input_norm.weight", &loaded->mm_pre_norm_w, false, true);
        push("mm.input_norm.bias", &loaded->mm_pre_norm_b, false, true);
        push("mm.patch_merger.weight", &loaded->mm_patch_merger_w, false, false);
        push("mm.0.weight", &loaded->mm_0_w, true, false);
        push("mm.0.bias", &loaded->mm_0_b, false, true);
        push("mm.1.weight", &loaded->mm_1_w, false, false);
        push("mm.1.bias", &loaded->mm_1_b, false, true);
        push("mm.2.weight", &loaded->mm_2_w, false, true);
        push("mm.2.bias", &loaded->mm_2_b, false, true);
        push("mm.post_norm.weight", &loaded->mm_post_norm_w, false, true);
        push("mm.post_norm.bias", &loaded->mm_post_norm_b, false, true);
        push("mm.img_break", &loaded->mm_img_break, false, true);
    } else if (c.projector == ZWAAN_MM_PROJ_RESAMPLER) {
        push("mm.resampler.query", &loaded->resampler_query, true, true);
        push("mm.resampler.kv_proj.weight", &loaded->resampler_kv_proj, true, false);
        push("mm.resampler.ln_q.weight", &loaded->resampler_ln_q_w, true, true);
        push("mm.resampler.ln_q.bias", &loaded->resampler_ln_q_b, false, true);
        push("mm.resampler.ln_kv.weight", &loaded->resampler_ln_kv_w, true, true);
        push("mm.resampler.ln_kv.bias", &loaded->resampler_ln_kv_b, false, true);
        push("mm.resampler.attn_q.weight", &loaded->resampler_q_w, true, false);
        push("mm.resampler.attn_q.bias", &loaded->resampler_q_b, false, true);
        push("mm.resampler.attn_k.weight", &loaded->resampler_k_w, true, false);
        push("mm.resampler.attn_k.bias", &loaded->resampler_k_b, false, true);
        push("mm.resampler.attn_v.weight", &loaded->resampler_v_w, true, false);
        push("mm.resampler.attn_v.bias", &loaded->resampler_v_b, false, true);
        push("mm.resampler.attn_o.weight", &loaded->resampler_o_w, true, false);
        push("mm.resampler.attn_o.bias", &loaded->resampler_o_b, false, true);
        push("mm.resampler.ln_post.weight", &loaded->resampler_ln_post_w, true, true);
        push("mm.resampler.ln_post.bias", &loaded->resampler_ln_post_b, false, true);
        push("mm.resampler.proj.weight", &loaded->resampler_proj, true, false);
    } else if (c.projector == ZWAAN_MM_PROJ_CONV2D_PERCEIVER) {
        push("mm.input_norm.weight", &loaded->mm_pre_norm_w, false, true);
        push("mm.0.weight", &loaded->mm_0_w, true, true); // conv2d kernel
        push("mm.0.bias", &loaded->mm_0_b, false, true);
        push("mm.1.weight", &loaded->mm_1_w, true, true); // conv2d 1x1 kernel
        push("mm.1.bias", &loaded->mm_1_b, false, true);
        push("mm.2.weight", &loaded->mm_2_w, true, false); // linear proj to LLM
        push("mm.2.bias", &loaded->mm_2_b, false, true);
        push("mm.img_newline", &loaded->mm_img_newline, false, true);
        push("mm.img_begin", &loaded->mm_img_begin, false, true);
        push("mm.img_end", &loaded->mm_img_end, false, true);
        push("mm.post_norm.weight", &loaded->mm_post_norm_w, false, true);
    } else if (c.projector == ZWAAN_MM_PROJ_AVG_POOL_PROJ) {
        push("mm.input_norm.weight", &loaded->mm_pre_norm_w, false, true);
        push("mm.0.weight", &loaded->mm_0_w, true, false);
        push("mm.0.bias", &loaded->mm_0_b, false, true);
    } else if (c.projector == ZWAAN_MM_PROJ_CROSS_KV_PROJ) {
        loaded->cross_k_proj.resize(static_cast<size_t>(c.n_cross_kv_layers), nullptr);
        loaded->cross_v_proj.resize(static_cast<size_t>(c.n_cross_kv_layers), nullptr);
        for (int64_t il = 0; il < c.n_cross_kv_layers; ++il) {
            push("mm.cross." + std::to_string(il) + ".k.weight", &loaded->cross_k_proj[static_cast<size_t>(il)], true, false);
            push("mm.cross." + std::to_string(il) + ".v.weight", &loaded->cross_v_proj[static_cast<size_t>(il)], true, false);
        }
    } else if (c.projector == ZWAAN_MM_PROJ_VQ_CODEBOOK) {
        push("mm.vq.enc_proj.weight", &loaded->vq_enc_proj, true, false);
        push("mm.vq.codebook.weight", &loaded->vq_codebook, true, true);
    }

    // Optional Conformer audio encoder
    if (c.has_audio) {
        push("a.sub.conv.weight", &loaded->aud_sub_w, true, true);
        push("a.sub.conv.bias", &loaded->aud_sub_b, false, true);
        push("a.sub.proj.weight", &loaded->aud_proj_w, true, false);
        push("a.sub.proj.bias", &loaded->aud_proj_b, false, true);
        loaded->aud_layers.resize(static_cast<size_t>(c.n_layers_aud));
        for (int64_t il = 0; il < c.n_layers_aud; ++il) {
            const std::string p = "a.blk." + std::to_string(il) + ".";
            auto & l = loaded->aud_layers[static_cast<size_t>(il)];
            push(p + "ff1_norm.weight", &l.ff1_norm_w, true, true);
            push(p + "ff1_norm.bias", &l.ff1_norm_b, false, true);
            push(p + "ff1_up.weight", &l.ff1_up_w, true, false);
            push(p + "ff1_up.bias", &l.ff1_up_b, false, true);
            push(p + "ff1_down.weight", &l.ff1_down_w, true, false);
            push(p + "ff1_down.bias", &l.ff1_down_b, false, true);
            push(p + "attn_norm.weight", &l.attn_norm_w, true, true);
            push(p + "attn_norm.bias", &l.attn_norm_b, false, true);
            push(p + "attn_q.weight", &l.q_w, true, false);
            push(p + "attn_q.bias", &l.q_b, false, true);
            push(p + "attn_k.weight", &l.k_w, true, false);
            push(p + "attn_k.bias", &l.k_b, false, true);
            push(p + "attn_v.weight", &l.v_w, true, false);
            push(p + "attn_v.bias", &l.v_b, false, true);
            push(p + "attn_out.weight", &l.o_w, true, false);
            push(p + "attn_out.bias", &l.o_b, false, true);
            push(p + "conv_norm.weight", &l.conv_norm_w, true, true);
            push(p + "conv_norm.bias", &l.conv_norm_b, false, true);
            push(p + "conv_pw1.weight", &l.conv_pw1_w, true, false);
            push(p + "conv_pw1.bias", &l.conv_pw1_b, false, true);
            push(p + "conv_dw.weight", &l.conv_dw_w, true, true);
            push(p + "conv_dw.bias", &l.conv_dw_b, false, true);
            push(p + "conv_pw2.weight", &l.conv_pw2_w, true, false);
            push(p + "conv_pw2.bias", &l.conv_pw2_b, false, true);
            push(p + "ff2_norm.weight", &l.ff2_norm_w, true, true);
            push(p + "ff2_norm.bias", &l.ff2_norm_b, false, true);
            push(p + "ff2_up.weight", &l.ff2_up_w, true, false);
            push(p + "ff2_up.bias", &l.ff2_up_b, false, true);
            push(p + "ff2_down.weight", &l.ff2_down_w, true, false);
            push(p + "ff2_down.bias", &l.ff2_down_b, false, true);
            push(p + "out_norm.weight", &l.out_norm_w, true, true);
            push(p + "out_norm.bias", &l.out_norm_b, false, true);
        }
        push("a.mm.0.weight", &loaded->aud_mm_0_w, true, false);
        push("a.mm.0.bias", &loaded->aud_mm_0_b, false, true);
        push("a.mm.1.weight", &loaded->aud_mm_1_w, false, false);
        push("a.mm.1.bias", &loaded->aud_mm_1_b, false, true);
    }

    // Optional Gemma3n AltUp/Laurel/PLE fusion tensors
    if (c.arch_kind == ArchKind::MmGemma3n && c.n_fusion_layers > 0 && c.n_embd_altup > 0) {
        auto & g3 = loaded->gemma3n;
        push("gemma3n.altup_proj.weight", &g3.altup_proj, true, true);
        push("gemma3n.altup_unembd_proj.weight", &g3.altup_unembd_proj, true, true);
        push("gemma3n.per_layer_token_embd.weight", &g3.per_layer_tok_embd, true, true);
        push("gemma3n.per_layer_model_proj.weight", &g3.per_layer_model_proj, true, false);
        push("gemma3n.per_layer_proj_norm.weight", &g3.per_layer_proj_norm, true, true);
        g3.layers.resize(static_cast<size_t>(c.n_fusion_layers));
        for (int64_t il = 0; il < c.n_fusion_layers; ++il) {
            const std::string p = "gemma3n.blk." + std::to_string(il) + ".";
            auto & l = g3.layers[static_cast<size_t>(il)];
            push(p + "per_layer_inp_gate.weight", &l.per_layer_inp_gate, true, false);
            push(p + "per_layer_proj.weight", &l.per_layer_proj, true, false);
            push(p + "per_layer_post_norm.weight", &l.per_layer_post_norm, true, true);
            push(p + "altup_correct_coef.weight", &l.altup_correct_coef, true, false);
            push(p + "altup_correct_scale.weight", &l.altup_correct_scale, true, true);
            push(p + "altup_predict_coef.weight", &l.altup_predict_coef, true, false);
            push(p + "altup_router.weight", &l.altup_router, true, false);
            push(p + "altup_router_norm.weight", &l.altup_router_norm, true, true);
            push(p + "laurel_l.weight", &l.laurel_l, true, false);
            push(p + "laurel_r.weight", &l.laurel_r, true, false);
            push(p + "laurel_post_norm.weight", &l.laurel_post_norm, true, true);
        }
    }

    push("mm.fusion_out_norm.weight", &loaded->fusion_out_norm, false, true);
    push("mm.fusion_lm_head.weight", &loaded->fusion_lm_head, false, false);

    // Validate required tensors, dtypes, and sum exact pre-allocation weight bytes.
    uint64_t est_weight_bytes = 0;
    size_t n_present = 0;
    for (const auto & sp : specs) {
        const TensorDesc * td = gguf->find_tensor(sp.name);
        if (!td) {
            if (sp.required) {
                return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "missing required mmproj tensor '" + sp.name + "'");
            }
            continue;
        }
        if (!valid_mm_dtype(td->quant.type_id)) {
            return fail_mm(ZWAAN_STATUS_UNSUPPORTED, "unsupported dtype '" + td->quant.type_name + "' on tensor '" + sp.name + "'");
        }
        const uint64_t nb = sp.force_f32
            ? mm_sat_mul(td->n_elements, sizeof(float))
            : td->nbytes;
        est_weight_bytes = mm_sat_add(est_weight_bytes, nb);
        n_present++;
    }

    // Fail-closed memory admission BEFORE allocating GGML weight buffers!
    const int64_t base_patches = c.image_size / c.patch_size;
    const auto est = estimate_mm_memory(c, est_weight_bytes, base_patches, base_patches, 1, 0, 0);
    if (params.max_media_vram_bytes > 0 && est.total_bytes > params.max_media_vram_bytes) {
        return fail_mm(
            ZWAAN_STATUS_ADMISSION_REJECTED,
            "mmproj admission rejected: estimated " + std::to_string(est.total_bytes) +
            " bytes (weights=" + std::to_string(est.weight_bytes) +
            ", vis_act=" + std::to_string(est.vision_activation_bytes) +
            ", cross_kv=" + std::to_string(est.cross_kv_bytes) +
            ") exceeds cap " + std::to_string(params.max_media_vram_bytes));
    }

    // Allocate GGML tensor metadata context & CPU backend buffer.
    const size_t ctx_bytes = std::max<size_t>(64ULL << 10, (n_present + 16) * ggml_tensor_overhead());
    ggml_init_params gp{ctx_bytes, nullptr, /*no_alloc=*/true};
    loaded->weights_ctx = ggml_init(gp);
    if (!loaded->weights_ctx) {
        return fail_mm(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to allocate mmproj ggml_context");
    }

    std::vector<std::pair<const TensorDesc *, ggml_tensor *>> to_copy;
    to_copy.reserve(n_present);
    for (const auto & sp : specs) {
        const TensorDesc * td = gguf->find_tensor(sp.name);
        if (!td) { continue; }
        const ggml_type dst_t = sp.force_f32 ? GGML_TYPE_F32 : static_cast<ggml_type>(td->quant.type_id);
        int64_t ne[4] = {td->ne[0], td->ne[1], td->ne[2], td->ne[3]};
        for (uint32_t d = td->n_dims; d < 4; ++d) { ne[d] = 1; }
        ggml_tensor * t = ggml_new_tensor(loaded->weights_ctx, dst_t, static_cast<int>(std::max<uint32_t>(1, td->n_dims)), ne);
        if (!t) {
            return fail_mm(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to create tensor metadata for " + sp.name);
        }
        ggml_set_name(t, sp.name.c_str());
        if (sp.dst) { *sp.dst = t; }
        to_copy.emplace_back(td, t);
    }

    // Sanity check patch embedding & position embedding shapes before buffer allocation.
    if (!loaded->patch_embd_w || ggml_n_dims(loaded->patch_embd_w) < 2) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "v.patch_embd.weight must be >= 2D");
    }
    const ggml_tensor * pw = loaded->patch_embd_w;
    const bool pw_3d = (c.temporal_patch_size > 1 && ggml_n_dims(pw) == 4 &&
                        pw->ne[0] == c.patch_size && pw->ne[1] == c.patch_size &&
                        pw->ne[2] == c.temporal_patch_size && pw->ne[3] == c.n_embd_vis * c.n_channels);
    const bool pw_2d = (ggml_n_dims(pw) == 4 && pw->ne[0] == c.patch_size && pw->ne[1] == c.patch_size &&
                        pw->ne[2] == c.n_channels && pw->ne[3] == c.n_embd_vis);
    const bool pw_lin = (ggml_is_contiguous(pw) &&
                         ggml_nelements(pw) == c.patch_size * c.patch_size * c.n_channels * c.n_embd_vis);
    if (!pw_3d && !pw_2d && !pw_lin) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT,
                       "v.patch_embd.weight shape mismatch [" + std::to_string(pw->ne[0]) + "," +
                       std::to_string(pw->ne[1]) + "," + std::to_string(pw->ne[2]) + "," +
                       std::to_string(pw->ne[3]) + "]");
    }
    if (loaded->pos_embd && loaded->pos_embd->ne[0] != c.n_embd_vis) {
        return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "v.position_embd.weight ne[0] mismatch vs embedding_length");
    }
    if (loaded->pos_embd) {
        c.n_pos_embd_rows = loaded->pos_embd->ne[1];
    }

    // Legacy GGUF exports (e.g. Qwen2-VL, LLaVA, MiniCPM-V, Gemma3) swap ffn_up/ffn_down (mtmd-model.cpp:1736-1765).
    const bool allow_ffn_swap = (c.arch_kind == ArchKind::MmLlava || c.arch_kind == ArchKind::MmQwen2Vl ||
                                 c.arch_kind == ArchKind::MmMiniCpmV || c.arch_kind == ArchKind::MmClipMmproj);
    auto chk_mat = [&](const ggml_tensor * w, const ggml_tensor * b, int64_t in_d, int64_t out_d, const char * tag) -> MmResult {
        if (!w) { return {}; }
        if (w->ne[0] != in_d || (out_d > 0 && w->ne[1] != out_d)) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, std::string(tag) + " shape mismatch [" +
                           std::to_string(w->ne[0]) + "," + std::to_string(w->ne[1]) + "] expected [" +
                           std::to_string(in_d) + "," + std::to_string(out_d) + "]");
        }
        if (b && b->ne[0] != w->ne[1]) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, std::string(tag) + " bias shape mismatch");
        }
        return {};
    };
    for (size_t il = 0; il < loaded->vis_layers.size(); ++il) {
        auto & l = loaded->vis_layers[il];
        if (allow_ffn_swap && l.ff_up_w && l.ff_down_w &&
            l.ff_down_w->ne[0] == c.n_embd_vis && l.ff_up_w->ne[0] != c.n_embd_vis) {
            std::swap(l.ff_up_w, l.ff_down_w);
            std::swap(l.ff_up_b, l.ff_down_b);
        }
        if (l.ln1_w && l.ln1_w->ne[0] != c.n_embd_vis) { return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "ln1.weight shape mismatch"); }
        if (l.ln2_w && l.ln2_w->ne[0] != c.n_embd_vis) { return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "ln2.weight shape mismatch"); }
        if (auto r = chk_mat(l.qkv_w, l.qkv_b, c.n_embd_vis, 3 * c.n_embd_vis, "attn_qkv.weight"); !r) { return r; }
        if (auto r = chk_mat(l.q_w, l.q_b, c.n_embd_vis, c.n_embd_vis, "attn_q.weight"); !r) { return r; }
        if (auto r = chk_mat(l.k_w, l.k_b, c.n_embd_vis, c.n_embd_vis, "attn_k.weight"); !r) { return r; }
        if (auto r = chk_mat(l.v_w, l.v_b, c.n_embd_vis, c.n_embd_vis, "attn_v.weight"); !r) { return r; }
        if (auto r = chk_mat(l.o_w, l.o_b, c.n_embd_vis, c.n_embd_vis, "attn_out.weight"); !r) { return r; }
        if (auto r = chk_mat(l.ff_up_w, l.ff_up_b, c.n_embd_vis, 0, "ffn_up.weight"); !r) { return r; }
        if (l.ff_up_w) {
            if (auto r = chk_mat(l.ff_gate_w, l.ff_gate_b, c.n_embd_vis, l.ff_up_w->ne[1], "ffn_gate.weight"); !r) { return r; }
            if (auto r = chk_mat(l.ff_down_w, l.ff_down_b, l.ff_up_w->ne[1], c.n_embd_vis, "ffn_down.weight"); !r) { return r; }
        }
    }
    if (need_mlp && loaded->mm_0_w) {
        const bool merged_proj = (c.projector == ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP ||
                                  c.projector == ZWAAN_MM_PROJ_PIXEL_SHUFFLE_MLP);
        const int64_t mm_in = merged_proj
            ? ((c.arch_kind == ArchKind::MmPixtral && loaded->mm_patch_merger_w)
                ? loaded->mm_patch_merger_w->ne[1]
                : (c.n_embd_vis * c.spatial_merge * c.spatial_merge))
            : c.n_embd_vis;
        if (auto r = chk_mat(loaded->mm_0_w, loaded->mm_0_b, mm_in, 0, "mm.0.weight"); !r) { return r; }
        int64_t cur_d = loaded->mm_0_w->ne[1];
        if (loaded->mm_1_w) {
            if (c.projector == ZWAAN_MM_PROJ_MLP_NORM) {
                if (loaded->mm_1_w->ne[0] != cur_d) { return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "mm.1.weight norm shape mismatch"); }
            } else {
                if (auto r = chk_mat(loaded->mm_1_w, loaded->mm_1_b, cur_d, 0, "mm.1.weight"); !r) { return r; }
                cur_d = loaded->mm_1_w->ne[1];
            }
        }
        if (loaded->mm_2_w) {
            if (auto r = chk_mat(loaded->mm_2_w, loaded->mm_2_b, cur_d, c.n_embd_out, "mm.2.weight"); !r) { return r; }
            cur_d = loaded->mm_2_w->ne[1];
        }
        if (cur_d != c.n_embd_out) {
            return fail_mm(ZWAAN_STATUS_INVALID_ARGUMENT, "projector output dim mismatch vs clip.vision.projection_dim");
        }
    }

    if (!cpu_backend) {
        return fail_mm(ZWAAN_STATUS_INTERNAL_ERROR, "CPU backend unavailable during mmproj load");
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(cpu_backend);
    loaded->weights_buf = ggml_backend_alloc_ctx_tensors_from_buft(loaded->weights_ctx, buft);
    if (!loaded->weights_buf) {
        return fail_mm(ZWAAN_STATUS_OUT_OF_MEMORY, "failed to allocate mmproj weight buffer");
    }
    ggml_backend_buffer_set_usage(loaded->weights_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (const auto & [td, dst] : to_copy) {
        auto cr = copy_tensor_payload(*gguf, *td, dst);
        if (!cr) { return cr; }
    }

    loaded->weight_bytes = est_weight_bytes;
    loaded->gguf = std::move(gguf);
    out_model = std::move(loaded);
    return {};
}

} // namespace zwaan::mm
