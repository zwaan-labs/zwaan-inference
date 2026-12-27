// Zwaan Z10-Final D-ABI-2 Native Multimodal Sidecar Verification Test Suite.
// Covers ALL 16 multimodal architectures end-to-end with synthetic GGUFs,
// zero libmtmd / libllama / libgomp / libpython, pure libggml CPU compute,
// 3D M-RoPE, DeepStack, dynamic tiling, Conformer audio, mllama cross-KV,
// chameleon VQ discrete fusion, gemma3n AltUp/Laurel/MatFormer/PLE,
// paired frozen C99 ABI v1 zwaan_context_t* rollback invalidation,
// 4 GB VRAM budget ADMISSION_REJECTED, malformed mmproj, and ABI guards.

#include "zwaan_engine.h"
#include "zwaan_mm.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        std::fprintf(stderr, "[FAIL] %s (mm_err='%s', eng_err='%s')\n",
                     msg.c_str(), zwaan_mm_last_error_message(), zwaan_last_error_message());
    }
}

bool finite_nondegenerate(const float * p, int32_t n, bool allow_neg_flt_max = false) {
    if (!p || n <= 0) { return false; }
    float mn = 1e30f, mx = -1e30f;
    int32_t active = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) { return false; }
        if (allow_neg_flt_max && p[i] <= -FLT_MAX * 0.5f) { continue; }
        mn = std::min(mn, p[i]);
        mx = std::max(mx, p[i]);
        active++;
    }
    return active >= 2 && (mx - mn) > 1e-6f;
}

bool vec_equal_eps(const float * a, const float * b, size_t n, float eps = 1e-5f) {
    for (size_t i = 0; i < n; ++i) {
        if (std::fabs(a[i] - b[i]) > eps) { return false; }
    }
    return true;
}

struct DetRng {
    uint64_t s = 0xD1B54A32D192ED03ULL;
    float next(float scale = 0.25f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * scale);
    }
};

struct GgufWriter {
    gguf_context * g = nullptr;
    ggml_context * c = nullptr;
    DetRng rng;

    GgufWriter() {
        g = gguf_init_empty();
        ggml_init_params gp{64ULL << 20, nullptr, false};
        c = ggml_init(gp);
    }
    ~GgufWriter() {
        if (c) { ggml_free(c); }
        if (g) { gguf_free(g); }
    }
    void fill(ggml_tensor * t, float val, bool is_const) {
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = is_const ? val : rng.next(0.25f); }
    }
    void add1(const std::string & nm, int64_t n0, float val = 1.0f, bool is_const = false) {
        ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_F32, n0);
        ggml_set_name(t, nm.c_str()); fill(t, val, is_const); gguf_add_tensor(g, t);
    }
    void add2(const std::string & nm, int64_t n0, int64_t n1, float val = 0.0f, bool is_const = false) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, nm.c_str()); fill(t, val, is_const); gguf_add_tensor(g, t);
    }
    void add3(const std::string & nm, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, nm.c_str()); fill(t, 0.0f, false); gguf_add_tensor(g, t);
    }
    void add4(const std::string & nm, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
        ggml_tensor * t = ggml_new_tensor_4d(c, GGML_TYPE_F32, n0, n1, n2, n3);
        ggml_set_name(t, nm.c_str()); fill(t, 0.0f, false); gguf_add_tensor(g, t);
    }
    bool write(const std::string & path) {
        return gguf_write_to_file(g, path.c_str(), false);
    }
};

struct MmFixtureSpec {
    const char * arch_name;
    zwaan_mm_arch_t abi_arch;
    zwaan_mm_projector_t proj;
    zwaan_mm_fusion_t fusion;
    bool use_clip_alias = false;
    bool use_2d_rope    = false;
    bool use_cls        = false;
    bool use_3d_conv    = false;
    bool has_deepstack  = false;
    bool has_audio      = false;
    bool supports_tiling = false;
    bool has_img_break  = false;
    bool is_mlp_norm    = false;
    bool is_mllama      = false;
    bool is_chameleon   = false;
    bool is_gemma3n     = false;
    int64_t merge       = 1;
    int64_t n_embd_vis  = 16;
    int64_t n_embd_out  = 16;
    int64_t n_head      = 2; // head_dim = 8 (divisible by 4 for 2D RoPE)
    int64_t patch_sz    = 4;
    int64_t img_sz      = 8; // 2x2 patches (divisible by merge=2)
    int64_t temporal_ps = 1;
    int64_t window_pat  = 0;
};

std::string temp_gguf_path(const std::string & tag) {
    return "/tmp/zwaan_mm_test_" + std::to_string(::getpid()) + "_" + tag + ".gguf";
}

bool write_synthetic_mmproj(const std::string & path, const MmFixtureSpec & s, bool inject_nan = false, bool skip_patch = false, const char * proj_override = nullptr) {
    GgufWriter w;
    const bool use_clip = s.use_clip_alias || proj_override != nullptr;
    gguf_set_val_str(w.g, "general.architecture", use_clip ? "clip" : s.arch_name);
    if (use_clip) {
        gguf_set_val_str(w.g, "clip.projector_type", proj_override ? proj_override : (s.is_mlp_norm ? "mlp_norm" : s.arch_name));
    }
    const int64_t E = s.n_embd_vis;
    const int64_t O = s.n_embd_out;
    const int64_t FF = E * 2;
    const int64_t P = s.patch_sz;
    const int64_t IS = s.img_sz;
    const int64_t M = s.merge;
    const int64_t n_spatial = (IS / P) * (IS / P);
    const int64_t n_pos = n_spatial + (s.use_cls ? 1 : 0);

    gguf_set_val_i64(w.g, "clip.vision.embedding_length", E);
    gguf_set_val_i64(w.g, "clip.vision.projection_dim", O);
    gguf_set_val_i64(w.g, "clip.vision.feed_forward_length", FF);
    gguf_set_val_i64(w.g, "clip.vision.attention.head_count", s.n_head);
    gguf_set_val_i64(w.g, "clip.vision.block_count", 2);
    gguf_set_val_i64(w.g, "clip.vision.patch_size", P);
    gguf_set_val_i64(w.g, "clip.vision.temporal_patch_size", s.temporal_ps);
    gguf_set_val_i64(w.g, "clip.vision.image_size", IS);
    gguf_set_val_i64(w.g, "clip.vision.spatial_merge_size", M);
    gguf_set_val_f32(w.g, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_bool(w.g, "clip.vision.supports_tiling", s.supports_tiling);
    gguf_set_val_i64(w.g, "clip.vision.tile_size", IS);
    if (s.window_pat > 0) { gguf_set_val_i64(w.g, "clip.vision.n_wa_pattern", s.window_pat); }
    if (s.has_deepstack) { gguf_set_val_i64(w.g, "clip.vision.deepstack_layers", 1); }

    if (!skip_patch) {
        if (s.use_3d_conv && s.temporal_ps > 1) {
            w.add4("v.patch_embd.weight", P, P, s.temporal_ps, 3 * E);
        } else {
            w.add4("v.patch_embd.weight", P, P, 3, E);
        }
    }
    w.add1("v.patch_embd.bias", E, 0.0f, true);
    if (s.use_cls) { w.add1("v.class_embd", E); }
    if (!s.use_2d_rope) { w.add2("v.position_embd.weight", E, n_pos); }
    w.add1("v.pre_ln.weight", E, 1.0f, true);
    w.add1("v.post_ln.weight", E, 1.0f, true);

    for (int il = 0; il < 2; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        w.add1(p + "ln1.weight", E, 1.0f, true);
        w.add1(p + "ln1.bias", E, 0.0f, true);
        if (il == 0) {
            w.add2(p + "attn_qkv.weight", E, 3 * E);
            w.add1(p + "attn_qkv.bias", 3 * E, 0.0f, true);
        } else {
            w.add2(p + "attn_q.weight", E, E);
            w.add2(p + "attn_k.weight", E, E);
            w.add2(p + "attn_v.weight", E, E);
        }
        w.add2(p + "attn_out.weight", E, E);
        w.add1(p + "attn_out.bias", E, 0.0f, true);
        w.add1(p + "ln2.weight", E, 1.0f, true);
        w.add1(p + "ln2.bias", E, 0.0f, true);
        w.add2(p + "ffn_up.weight", E, FF);
        w.add1(p + "ffn_up.bias", FF, 0.0f, true);
        w.add2(p + "ffn_down.weight", FF, E);
        w.add1(p + "ffn_down.bias", E, 0.0f, true);
        if (s.has_deepstack && il == 0) {
            w.add1(p + "deepstack_norm.weight", E * M * M, 1.0f, true);
            w.add2(p + "deepstack_fc1.weight", E * M * M, O);
            w.add2(p + "deepstack_fc2.weight", O, O);
        }
    }

    if (s.proj == ZWAAN_MM_PROJ_MLP || s.proj == ZWAAN_MM_PROJ_MLP_NORM) {
        w.add2("mm.0.weight", E, O);
        w.add1("mm.0.bias", O, 0.0f, true);
        if (s.is_mlp_norm) {
            w.add1("mm.1.weight", O, 1.0f, true);
            w.add2("mm.2.weight", O, O);
            w.add1("mm.2.bias", O, 0.0f, true);
        } else {
            w.add2("mm.1.weight", O, O);
            w.add1("mm.1.bias", O, 0.0f, true);
        }
    } else if (s.proj == ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP || s.proj == ZWAAN_MM_PROJ_PIXEL_SHUFFLE_MLP) {
        w.add1("mm.input_norm.weight", E, 1.0f, true);
        w.add2("mm.0.weight", E * M * M, O);
        w.add1("mm.0.bias", O, 0.0f, true);
        w.add2("mm.1.weight", O, O);
        w.add1("mm.1.bias", O, 0.0f, true);
        if (s.has_img_break) { w.add1("mm.img_break", O, 0.05f, true); }
    } else if (s.proj == ZWAAN_MM_PROJ_RESAMPLER) {
        gguf_set_val_i64(w.g, "clip.vision.resampler_query_num", 4);
        w.add2("mm.resampler.query", O, 4);
        w.add2("mm.resampler.kv_proj.weight", E, O);
        w.add1("mm.resampler.ln_q.weight", O, 1.0f, true);
        w.add1("mm.resampler.ln_kv.weight", O, 1.0f, true);
        w.add2("mm.resampler.attn_q.weight", O, O);
        w.add2("mm.resampler.attn_k.weight", O, O);
        w.add2("mm.resampler.attn_v.weight", O, O);
        w.add2("mm.resampler.attn_o.weight", O, O);
        w.add1("mm.resampler.ln_post.weight", O, 1.0f, true);
        w.add2("mm.resampler.proj.weight", O, O);
    } else if (s.proj == ZWAAN_MM_PROJ_CONV2D_PERCEIVER) {
        const int64_t mid = E * 2;
        w.add1("mm.input_norm.weight", E, 1.0f, true);
        w.add4("mm.0.weight", M, M, E, mid);
        w.add1("mm.0.bias", mid, 0.0f, true);
        w.add4("mm.1.weight", 1, 1, mid, mid);
        w.add1("mm.1.bias", mid, 0.0f, true);
        w.add2("mm.2.weight", mid, O);
        w.add1("mm.2.bias", O, 0.0f, true);
        w.add1("mm.img_newline", mid, 0.02f, true);
        w.add1("mm.img_begin", O, 0.01f, true);
        w.add1("mm.img_end", O, -0.01f, true);
        w.add1("mm.post_norm.weight", O, 1.0f, true);
    } else if (s.proj == ZWAAN_MM_PROJ_AVG_POOL_PROJ) {
        w.add1("mm.input_norm.weight", E, 1.0f, true);
        w.add2("mm.0.weight", E, O);
        w.add1("mm.0.bias", O, 0.0f, true);
    } else if (s.proj == ZWAAN_MM_PROJ_CROSS_KV_PROJ) {
        gguf_set_val_i64(w.g, "mllama.cross_attention_layers", 2);
        gguf_set_val_i64(w.g, "mllama.cross_head_count_kv", 2);
        gguf_set_val_i64(w.g, "mllama.cross_head_dim", O / 2);
        for (int il = 0; il < 2; ++il) {
            w.add2("mm.cross." + std::to_string(il) + ".k.weight", E, O);
            w.add2("mm.cross." + std::to_string(il) + ".v.weight", E, O);
        }
    } else if (s.proj == ZWAAN_MM_PROJ_VQ_CODEBOOK) {
        gguf_set_val_i64(w.g, "chameleon.vq_codebook_size", 16);
        gguf_set_val_i64(w.g, "chameleon.vq_token_offset", 4);
        gguf_set_val_i64(w.g, "chameleon.vq_latent_dim", O);
        w.add2("mm.vq.enc_proj.weight", E, O);
        w.add2("mm.vq.codebook.weight", O, 16);
    }

    if (s.has_audio) {
        const int64_t AE = 16, AFF = 32, AH = 2, MEL = 8;
        gguf_set_val_bool(w.g, "clip.has_audio_encoder", true);
        gguf_set_val_i64(w.g, "clip.audio.embedding_length", AE);
        gguf_set_val_i64(w.g, "clip.audio.feed_forward_length", AFF);
        gguf_set_val_i64(w.g, "clip.audio.attention.head_count", AH);
        gguf_set_val_i64(w.g, "clip.audio.block_count", 1);
        gguf_set_val_i64(w.g, "clip.audio.num_mel_bins", MEL);
        gguf_set_val_i64(w.g, "clip.audio.conv_kernel", 3);
        w.add4("a.sub.conv.weight", 3, 3, 1, 2);
        w.add1("a.sub.conv.bias", 2, 0.0f, true);
        w.add2("a.sub.proj.weight", MEL * 2, AE);
        w.add1("a.sub.proj.bias", AE, 0.0f, true);
        const std::string p = "a.blk.0.";
        w.add1(p + "ff1_norm.weight", AE, 1.0f, true);
        w.add2(p + "ff1_up.weight", AE, AFF);
        w.add2(p + "ff1_down.weight", AFF, AE);
        w.add1(p + "attn_norm.weight", AE, 1.0f, true);
        w.add2(p + "attn_q.weight", AE, AE);
        w.add2(p + "attn_k.weight", AE, AE);
        w.add2(p + "attn_v.weight", AE, AE);
        w.add2(p + "attn_out.weight", AE, AE);
        w.add1(p + "conv_norm.weight", AE, 1.0f, true);
        w.add2(p + "conv_pw1.weight", AE, AE * 2);
        w.add2(p + "conv_dw.weight", 3, AE);
        w.add2(p + "conv_pw2.weight", AE, AE);
        w.add1(p + "ff2_norm.weight", AE, 1.0f, true);
        w.add2(p + "ff2_up.weight", AE, AFF);
        w.add2(p + "ff2_down.weight", AFF, AE);
        w.add1(p + "out_norm.weight", AE, 1.0f, true);
        w.add2("a.mm.0.weight", AE, O);
        w.add2("a.mm.1.weight", O, O);
    }

    if (s.is_gemma3n) {
        const int64_t n_altup = 2, laurel_r = 4, n_ple = 8, n_fl = 1, nv = 32;
        gguf_set_val_i64(w.g, "gemma3n.altup.num_inputs", n_altup);
        gguf_set_val_i64(w.g, "gemma3n.altup.active_idx", 0);
        gguf_set_val_i64(w.g, "gemma3n.laurel_rank", laurel_r);
        gguf_set_val_i64(w.g, "gemma3n.embedding_length_per_layer", n_ple);
        gguf_set_val_i64(w.g, "gemma3n.block_count", n_fl);
        gguf_set_val_i64(w.g, "gemma3n.vocab_size", nv);
        gguf_set_val_i64(w.g, "gemma3n.matformer_ff_dim", O / 2);
        w.add3("gemma3n.altup_proj.weight", O, O, n_altup - 1);
        w.add3("gemma3n.altup_unembd_proj.weight", O, O, n_altup - 1);
        w.add2("gemma3n.per_layer_token_embd.weight", n_ple * n_fl, nv);
        w.add2("gemma3n.per_layer_model_proj.weight", O, n_ple * n_fl);
        w.add1("gemma3n.per_layer_proj_norm.weight", n_ple, 1.0f, true);
        const std::string p = "gemma3n.blk.0.";
        w.add2(p + "per_layer_inp_gate.weight", O, n_ple);
        w.add2(p + "per_layer_proj.weight", n_ple, O);
        w.add1(p + "per_layer_post_norm.weight", O, 1.0f, true);
        w.add2(p + "altup_correct_coef.weight", n_altup, n_altup);
        w.add1(p + "altup_correct_scale.weight", O, 1.0f, true);
        w.add2(p + "altup_predict_coef.weight", n_altup, n_altup * n_altup);
        w.add2(p + "altup_router.weight", O, n_altup);
        w.add1(p + "altup_router_norm.weight", O, 1.0f, true);
        w.add2(p + "laurel_l.weight", O, laurel_r);
        w.add2(p + "laurel_r.weight", laurel_r, O);
        w.add1(p + "laurel_post_norm.weight", O, 1.0f, true);
    }

    w.add1("mm.fusion_out_norm.weight", O, 1.0f, true);
    w.add2("mm.fusion_lm_head.weight", O, 32);

    if (inject_nan) {
        ggml_tensor * t = ggml_get_tensor(w.c, "v.pre_ln.weight");
        if (t) { static_cast<float *>(t->data)[0] = std::numeric_limits<float>::quiet_NaN(); }
    }
    return w.write(path);
}

bool write_synthetic_qwen2_text(const std::string & path, int64_t n_embd = 16, int64_t vocab = 32,
                                int64_t n_layers = 6, float last_ffn_down_scale = 1.0f) {
    GgufWriter w;
    gguf_set_val_str(w.g, "general.architecture", "qwen2");
    gguf_set_val_i64(w.g, "qwen2.block_count", n_layers);
    gguf_set_val_i64(w.g, "qwen2.embedding_length", n_embd);
    gguf_set_val_i64(w.g, "qwen2.feed_forward_length", n_embd * 2);
    gguf_set_val_i64(w.g, "qwen2.context_length", 64);
    gguf_set_val_i64(w.g, "qwen2.attention.head_count", 2);
    gguf_set_val_i64(w.g, "qwen2.attention.head_count_kv", 2);
    gguf_set_val_f32(w.g, "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(w.g, "qwen2.rope.freq_base", 10000.0f);
    std::vector<const char *> toks;
    std::vector<std::string> tok_strs(static_cast<size_t>(vocab));
    for (int64_t i = 0; i < vocab; ++i) {
        tok_strs[static_cast<size_t>(i)] = "t" + std::to_string(i);
        toks.push_back(tok_strs[static_cast<size_t>(i)].c_str());
    }
    gguf_set_arr_str(w.g, "tokenizer.ggml.tokens", toks.data(), static_cast<size_t>(vocab));
    const char * merges[1] = {"t0 t1"};
    gguf_set_arr_str(w.g, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_str(w.g, "tokenizer.ggml.model", "gpt2");
    w.add2("token_embd.weight", n_embd, vocab);
    w.add1("output_norm.weight", n_embd, 1.0f, true);
    w.add2("output.weight", n_embd, vocab);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        w.add1(p + "attn_norm.weight", n_embd, 1.0f, true);
        w.add2(p + "attn_q.weight", n_embd, n_embd);
        w.add2(p + "attn_k.weight", n_embd, n_embd);
        w.add2(p + "attn_v.weight", n_embd, n_embd);
        w.add2(p + "attn_output.weight", n_embd, n_embd);
        w.add1(p + "ffn_norm.weight", n_embd, 1.0f, true);
        w.add2(p + "ffn_gate.weight", n_embd, n_embd * 2);
        w.add2(p + "ffn_up.weight", n_embd, n_embd * 2);
        const std::string fd = p + "ffn_down.weight";
        w.add2(fd, n_embd * 2, n_embd);
        if (il == n_layers - 1 && last_ffn_down_scale != 1.0f) {
            ggml_tensor * t = ggml_get_tensor(w.c, fd.c_str());
            if (t) {
                float * ptr = static_cast<float *>(t->data);
                for (int64_t k = 0; k < ggml_nelements(t); ++k) { ptr[k] *= last_ffn_down_scale; }
            }
        }
    }
    return w.write(path);
}

std::vector<uint8_t> make_rgb8(uint32_t w, uint32_t h, uint8_t seed = 17) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3u;
            img[i + 0] = static_cast<uint8_t>((x * 29u + y * 13u + seed) & 0xFFu);
            img[i + 1] = static_cast<uint8_t>((x * 11u + y * 37u + seed * 3u) & 0xFFu);
            img[i + 2] = static_cast<uint8_t>((x * 43u + y * 7u + seed * 5u) & 0xFFu);
        }
    }
    return img;
}

std::vector<float> make_pcm(uint32_t n) {
    std::vector<float> pcm(n);
    for (uint32_t i = 0; i < n; ++i) {
        pcm[i] = 0.5f * std::sin(0.18f * static_cast<float>(i)) + 0.25f * std::cos(0.41f * static_cast<float>(i));
    }
    return pcm;
}

} // namespace

int main() {
    check(zwaan_mm_abi_version() == ZWAAN_MM_ABI_VERSION, "mm abi version == 1");
    zwaan_mm_free(nullptr);
    zwaan_media_embd_free(nullptr);

    // 1. ALL 16 Multimodal Architectures end-to-end (synthetic GGUFs + pure libggml).
    const std::vector<MmFixtureSpec> archs = {
        {"llava",         ZWAAN_MM_ARCH_LLAVA,         ZWAAN_MM_PROJ_MLP,               ZWAAN_MM_FUSION_SOFT_TOKEN,         true,  false, true,  false, false, false, false, false, false, false, false, false, 1},
        {"pixtral",       ZWAAN_MM_ARCH_PIXTRAL,       ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP, ZWAAN_MM_FUSION_SOFT_TOKEN,         false, true,  false, false, false, false, false, true,  false, false, false, false, 2},
        {"qwen2vl",       ZWAAN_MM_ARCH_QWEN2VL,       ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP, ZWAAN_MM_FUSION_MROPE_3D,           false, true,  false, true,  false, false, false, false, false, false, false, false, 2, 16, 16, 2, 4, 8, 2, 2},
        {"qwen3vl",       ZWAAN_MM_ARCH_QWEN3VL,       ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP, ZWAAN_MM_FUSION_MROPE_3D_DEEPSTACK, false, true,  false, true,  true,  false, false, false, false, false, false, false, 2, 16, 16, 2, 4, 8, 2, 0},
        {"qwen3vlmoe",    ZWAAN_MM_ARCH_QWEN3VLMOE,    ZWAAN_MM_PROJ_SPATIAL_MERGE_MLP, ZWAAN_MM_FUSION_MROPE_3D_DEEPSTACK, false, true,  false, true,  true,  true,  false, false, false, false, false, false, 2, 16, 16, 2, 4, 8, 2, 0},
        {"minicpmv",      ZWAAN_MM_ARCH_MINICPMV,      ZWAAN_MM_PROJ_RESAMPLER,         ZWAAN_MM_FUSION_SOFT_TOKEN,         false, false, false, false, false, true,  true,  false, false, false, false, false, 1},
        {"internvl",      ZWAAN_MM_ARCH_INTERNVL,      ZWAAN_MM_PROJ_PIXEL_SHUFFLE_MLP, ZWAAN_MM_FUSION_SOFT_TOKEN,         false, false, true,  false, false, false, true,  false, false, false, false, false, 2},
        {"moondream",     ZWAAN_MM_ARCH_MOONDREAM,     ZWAAN_MM_PROJ_MLP,               ZWAAN_MM_FUSION_SOFT_TOKEN,         false, false, false, false, false, false, false, false, false, false, false, false, 1},
        {"clip-mmproj",   ZWAAN_MM_ARCH_CLIP_MMPROJ,   ZWAAN_MM_PROJ_AVG_POOL_PROJ,     ZWAAN_MM_FUSION_SOFT_TOKEN,         true,  false, false, false, false, false, false, false, false, false, false, false, 2},
        {"cogvlm",        ZWAAN_MM_ARCH_COGVLM,        ZWAAN_MM_PROJ_MLP,               ZWAAN_MM_FUSION_SOFT_TOKEN,         false, false, true,  false, false, false, false, false, false, false, false, false, 1},
        {"hunyuan_vl",    ZWAAN_MM_ARCH_HUNYUAN_VL,    ZWAAN_MM_PROJ_CONV2D_PERCEIVER,  ZWAAN_MM_FUSION_SOFT_TOKEN,         false, false, false, false, false, false, false, false, false, false, false, false, 2},
        {"deepseek2-ocr", ZWAAN_MM_ARCH_DEEPSEEK2_OCR, ZWAAN_MM_PROJ_CONV2D_PERCEIVER,  ZWAAN_MM_FUSION_SOFT_TOKEN,         false, false, false, false, false, false, false, false, false, false, false, false, 2},
        {"paddleocr",     ZWAAN_MM_ARCH_PADDLEOCR,     ZWAAN_MM_PROJ_PIXEL_SHUFFLE_MLP, ZWAAN_MM_FUSION_MROPE_3D,           false, true,  false, false, false, false, false, false, false, false, false, false, 2},
        {"gemma3n",       ZWAAN_MM_ARCH_GEMMA3N,       ZWAAN_MM_PROJ_AVG_POOL_PROJ,     ZWAAN_MM_FUSION_GEMMA3N_ALTUP_PLE,  false, false, false, false, false, true,  false, false, false, false, false, true,  2},
        {"mllama",        ZWAAN_MM_ARCH_MLLAMA,        ZWAAN_MM_PROJ_CROSS_KV_PROJ,     ZWAAN_MM_FUSION_CROSS_KV,           false, false, true,  false, false, false, false, false, false, true,  false, false, 1},
        {"chameleon",     ZWAAN_MM_ARCH_CHAMELEON,     ZWAAN_MM_PROJ_VQ_CODEBOOK,       ZWAAN_MM_FUSION_VQ_DISCRETE,        false, false, false, false, false, false, false, false, false, false, true,  false, 1},
    };
    check(archs.size() == 16u, "exactly 16 multimodal arch fixtures");

    const auto img8 = make_rgb8(8, 8, 19);
    const auto img_big = make_rgb8(16, 16, 41);
    const auto vid8 = make_rgb8(8, 16, 73); // 2 stacked 8x8 frames
    const auto pcm = make_pcm(160);
    const zwaan_token_t prompt_toks[3] = {1, 5, 9};
    const size_t media_off[1] = {1};

    for (const auto & s : archs) {
        const std::string tag(s.arch_name);
        const std::string p = temp_gguf_path(tag);
        check(write_synthetic_mmproj(p, s), tag + ": write synthetic mmproj");

        zwaan_mm_params_t mp = zwaan_mm_default_params();
        mp.n_gpu_layers = 0;
        mp.n_threads = 2;
        mp.max_media_vram_bytes = 64ULL << 20;
        zwaan_mm_context_t * mm = nullptr;
        check(zwaan_mm_load(nullptr, p.c_str(), &mp, &mm) == ZWAAN_STATUS_OK && mm != nullptr, tag + ": zwaan_mm_load");
        if (!mm) { std::filesystem::remove(p); continue; }

        zwaan_mm_info_t info{};
        check(zwaan_mm_get_info(mm, &info) == ZWAAN_STATUS_OK, tag + ": zwaan_mm_get_info");
        check(info.arch == static_cast<uint32_t>(s.abi_arch), tag + ": arch id match");
        check(info.projector == static_cast<uint32_t>(s.proj), tag + ": projector match");
        check(info.fusion == static_cast<uint32_t>(s.fusion), tag + ": fusion match");
        check(std::string(info.arch_name) == tag, tag + ": arch_name match");
        check(info.weight_bytes > 0, tag + ": weight_bytes > 0");

        // Encode image twice and verify finite non-degenerate deterministic output.
        zwaan_media_desc_t desc{};
        desc.struct_size = sizeof(desc);
        desc.abi_version = ZWAAN_MM_ABI_VERSION;
        desc.kind = ZWAAN_MEDIA_IMAGE_RGB8;
        desc.n_channels = 3;
        desc.width = 8;
        desc.height = 8;
        desc.depth = 1;
        desc.data = img8.data();
        desc.data_bytes = img8.size();

        zwaan_media_embd_t * e1 = nullptr;
        zwaan_media_embd_t * e2 = nullptr;
        check(zwaan_mm_encode_media(mm, &desc, &e1) == ZWAAN_STATUS_OK && e1 != nullptr, tag + ": encode #1");
        check(zwaan_mm_encode_media(mm, &desc, &e2) == ZWAAN_STATUS_OK && e2 != nullptr, tag + ": encode #2");

        zwaan_media_embd_view_t v1{}, v2{};
        check(zwaan_media_embd_get_view(e1, &v1) == ZWAAN_STATUS_OK, tag + ": get_view #1");
        check(zwaan_media_embd_get_view(e2, &v2) == ZWAAN_STATUS_OK, tag + ": get_view #2");
        const int32_t tot_el = v1.n_tokens * v1.n_embd * (1 + v1.n_deepstack_layers);
        check(v1.n_tokens > 0 && v1.n_embd == s.n_embd_out, tag + ": embd shape valid");
        check(finite_nondegenerate(v1.data, tot_el), tag + ": finite non-degenerate image embds");
        check(v1.n_tokens == v2.n_tokens && vec_equal_eps(v1.data, v2.data, static_cast<size_t>(tot_el)),
              tag + ": deterministic image encoding");

        if (s.has_deepstack) {
            check(v1.n_deepstack_layers == 1, tag + ": deepstack layers == 1");
        }
        if (s.fusion == ZWAAN_MM_FUSION_MROPE_3D || s.fusion == ZWAAN_MM_FUSION_MROPE_3D_DEEPSTACK) {
            check(v1.mrope_pos_thw != nullptr, tag + ": mrope_pos_thw populated");
        }
        if (s.is_mllama) {
            check(v1.has_cross_kv && v1.cross_kv_bytes > 0, tag + ": mllama cross-KV populated");
        }
        if (s.is_chameleon) {
            check(v1.is_vq_discrete && v1.n_vq_tokens == v1.n_tokens && v1.vq_token_ids != nullptr,
                  tag + ": chameleon VQ IDs populated");
            bool range_ok = true;
            for (int32_t i = 0; i < v1.n_vq_tokens; ++i) {
                if (v1.vq_token_ids[i] < 4 || v1.vq_token_ids[i] >= 20) { range_ok = false; }
            }
            check(range_ok, tag + ": chameleon VQ IDs within [offset, offset+K)");
        }

        // Mixed-batch fusion (standalone) + repeatability check.
        const zwaan_media_embd_t * spans[1] = {e1};
        float logits1[32]{}, logits2[32]{};
        zwaan_mixed_batch_t b{};
        b.struct_size = sizeof(b);
        b.abi_version = ZWAAN_MM_ABI_VERSION;
        b.tokens = prompt_toks;
        b.media_spans = spans;
        b.media_offsets = media_off;
        b.n_tokens = 3;
        b.n_media = 1;
        b.seq_id = 0;
        b.pos_start = 0;
        b.mm_ctx = mm;
        b.out_logits = logits1;
        b.out_logits_len = 32;
        if (s.fusion == ZWAAN_MM_FUSION_MROPE_3D || s.fusion == ZWAAN_MM_FUSION_MROPE_3D_DEEPSTACK) {
            b.flags |= ZWAAN_MIXED_BATCH_FLAG_MROPE_3D;
        }
        if (s.is_mllama) { b.flags |= ZWAAN_MIXED_BATCH_FLAG_CROSS_KV; }
        if (s.is_chameleon) { b.flags |= ZWAAN_MIXED_BATCH_FLAG_VQ_DISCRETE; }
        if (s.is_gemma3n) { b.flags |= ZWAAN_MIXED_BATCH_FLAG_GEMMA3N_PLE; }

        check(zwaan_eval_mixed_batch(nullptr, &b) == ZWAAN_STATUS_OK, tag + ": eval_mixed_batch #1");
        check(finite_nondegenerate(logits1, 32, s.is_chameleon), tag + ": finite non-degenerate fusion logits");
        if (s.is_chameleon) {
            bool masked = true;
            for (int i = 4; i < 20; ++i) { if (logits1[i] > -FLT_MAX * 0.5f) { masked = false; } }
            check(masked, "chameleon: image VQ logits suppressed during text decode");
            // Regression: place VQ span at end of batch so final logits directly reflect codebook vector (non-zero!).
            zwaan_mixed_batch_t vb = b;
            const zwaan_token_t one_tok[1] = {1};
            const size_t end_off[1] = {1};
            float vq_logits[32]{};
            vb.tokens = one_tok;
            vb.n_tokens = 1;
            vb.media_offsets = end_off;
            vb.out_logits = vq_logits;
            check(zwaan_eval_mixed_batch(nullptr, &vb) == ZWAAN_STATUS_OK, "chameleon: trailing VQ span fusion");
            check(finite_nondegenerate(vq_logits, 32, true),
                  "chameleon: trailing VQ codebook vector drives non-zero non-degenerate logits");
            bool any_text_nz = false;
            for (int i = 0; i < 32; ++i) {
                if (i >= 4 && i < 20) { continue; }
                if (std::fabs(vq_logits[i]) > 1e-5f) { any_text_nz = true; }
            }
            check(any_text_nz, "chameleon: trailing VQ text logits strictly non-zero");
            // Also confirm a distinct inverted image alters VQ codebook embeddings/logits (or codebook rows match).
            std::vector<uint8_t> inv_img(img8.size());
            for (size_t i = 0; i < img8.size(); ++i) { inv_img[i] = static_cast<uint8_t>(255u - img8[i]); }
            zwaan_media_desc_t desc_inv = desc;
            desc_inv.data = inv_img.data();
            zwaan_media_embd_t * e_inv = nullptr;
            check(zwaan_mm_encode_media(mm, &desc_inv, &e_inv) == ZWAAN_STATUS_OK && e_inv != nullptr,
                  "chameleon: encode inverted image");
            if (e_inv) {
                zwaan_media_embd_view_t v_inv{};
                check(zwaan_media_embd_get_view(e_inv, &v_inv) == ZWAAN_STATUS_OK, "chameleon: inverted view");
                const zwaan_media_embd_t * sp_inv[1] = {e_inv};
                float inv_logits[32]{};
                vb.media_spans = sp_inv;
                vb.out_logits = inv_logits;
                check(zwaan_eval_mixed_batch(nullptr, &vb) == ZWAAN_STATUS_OK, "chameleon: inverted VQ fusion");
                check(!vec_equal_eps(v1.data, v_inv.data, static_cast<size_t>(v1.n_tokens * v1.n_embd), 1e-6f) ||
                      v1.vq_token_ids[v1.n_vq_tokens - 1] == v_inv.vq_token_ids[v_inv.n_vq_tokens - 1],
                      "chameleon: VQ codebook vectors consistent with selected IDs");
                if (v1.vq_token_ids[v1.n_vq_tokens - 1] != v_inv.vq_token_ids[v_inv.n_vq_tokens - 1]) {
                    check(!vec_equal_eps(vq_logits, inv_logits, 32, 1e-6f),
                          "chameleon: distinct VQ codebook IDs alter output logits");
                }
                zwaan_media_embd_free(e_inv);
            }
        }
        b.out_logits = logits2;
        check(zwaan_eval_mixed_batch(nullptr, &b) == ZWAAN_STATUS_OK, tag + ": eval_mixed_batch #2");
        check(vec_equal_eps(logits1, logits2, 32), tag + ": deterministic fusion logits");

        // Follow-up text decode reusing mllama persistent cross-KV + rollback invalidation check.
        if (s.is_mllama) {
            zwaan_mixed_batch_t tb = b;
            tb.media_spans = nullptr;
            tb.media_offsets = nullptr;
            tb.n_media = 0;
            tb.pos_start = 4;
            check(zwaan_eval_mixed_batch(nullptr, &tb) == ZWAAN_STATUS_OK, "mllama: text decode reuses cross-KV");
            size_t inv = 0;
            check(zwaan_mm_rollback_media_spans(mm, nullptr, 0, 0, &inv) == ZWAAN_STATUS_OK && inv >= 1,
                  "mllama: rollback invalidates cross-KV span");
            check(zwaan_mm_rollback_media_spans(mm, nullptr, 0, 0, &inv) == ZWAAN_STATUS_OK && inv == 0,
                  "mllama: repeated rollback yields 0");
        }

        // Dynamic tiling check (internvl, minicpmv).
        if (s.supports_tiling) {
            zwaan_media_desc_t bd = desc;
            bd.width = 16; bd.height = 16; bd.data = img_big.data(); bd.data_bytes = img_big.size();
            zwaan_media_embd_t * et = nullptr;
            check(zwaan_mm_encode_media(mm, &bd, &et) == ZWAAN_STATUS_OK && et != nullptr, tag + ": tiled encode");
            if (et) {
                zwaan_media_embd_view_t vt{};
                check(zwaan_media_embd_get_view(et, &vt) == ZWAAN_STATUS_OK, tag + ": tiled view");
                check(vt.grid_t >= 2 && vt.n_tokens > v1.n_tokens, tag + ": dynamic tiling splits image");
                check(finite_nondegenerate(vt.data, vt.n_tokens * vt.n_embd), tag + ": tiled embds finite");
                zwaan_media_embd_free(et);
            }
        }

        // Video 3D temporal patch conv check (qwen2vl, qwen3vl).
        if (s.use_3d_conv && s.temporal_ps > 1 && !s.has_audio) {
            zwaan_media_desc_t vd = desc;
            vd.kind = ZWAAN_MEDIA_VIDEO_RGB8;
            vd.depth = 2;
            vd.data = vid8.data();
            vd.data_bytes = vid8.size();
            zwaan_media_embd_t * ev = nullptr;
            check(zwaan_mm_encode_media(mm, &vd, &ev) == ZWAAN_STATUS_OK && ev != nullptr, tag + ": video 3D encode");
            if (ev) {
                zwaan_media_embd_view_t vv{};
                check(zwaan_media_embd_get_view(ev, &vv) == ZWAAN_STATUS_OK, tag + ": video view");
                check(finite_nondegenerate(vv.data, vv.n_tokens * vv.n_embd * (1 + vv.n_deepstack_layers)),
                      tag + ": video embds finite");
                zwaan_media_embd_free(ev);
            }
        }

        // Conformer audio check (minicpmv, qwen3vlmoe, gemma3n).
        if (s.has_audio) {
            zwaan_media_desc_t ad{};
            ad.struct_size = sizeof(ad);
            ad.abi_version = ZWAAN_MM_ABI_VERSION;
            ad.kind = ZWAAN_MEDIA_AUDIO_PCM_F32;
            ad.n_channels = 1;
            ad.width = static_cast<uint32_t>(pcm.size());
            ad.height = 1;
            ad.sample_rate = 16000;
            ad.data = pcm.data();
            ad.data_bytes = pcm.size() * sizeof(float);
            zwaan_media_embd_t * ea = nullptr;
            check(zwaan_mm_encode_media(mm, &ad, &ea) == ZWAAN_STATUS_OK && ea != nullptr, tag + ": audio Conformer encode");
            if (ea) {
                zwaan_media_embd_view_t va{};
                check(zwaan_media_embd_get_view(ea, &va) == ZWAAN_STATUS_OK && va.is_audio, tag + ": audio view");
                check(va.n_tokens > 0 && finite_nondegenerate(va.data, va.n_tokens * va.n_embd),
                      tag + ": audio embds finite non-degenerate");
                zwaan_media_embd_free(ea);
            }
        }

        zwaan_media_embd_free(e1);
        zwaan_media_embd_free(e2);
        zwaan_mm_free(mm);
        std::filesystem::remove(p);
    }

    // 2. Paired live frozen C99 ABI v1 zwaan_context_t* test (6-layer Qwen2 + FFN sensitivity + KV continuation + rollback).
    {
        const std::string text_p  = temp_gguf_path("qwen2_6l_a");
        const std::string text_p2 = temp_gguf_path("qwen2_6l_ffn_mut");
        const std::string mm_p    = temp_gguf_path("qwen3vl_paired");
        const std::string ml_p    = temp_gguf_path("mllama_paired");
        const std::string ch_p    = temp_gguf_path("chameleon_paired");
        check(write_synthetic_qwen2_text(text_p, 16, 32, 6, 1.0f), "paired: write 6-layer qwen2");
        check(write_synthetic_qwen2_text(text_p2, 16, 32, 6, 8.0f), "paired: write 6-layer qwen2 mutated blk.5.ffn_down");
        check(write_synthetic_mmproj(mm_p, archs[3]), "paired: write qwen3vl mmproj");
        check(write_synthetic_mmproj(ml_p, archs[14]), "paired: write mllama mmproj");
        check(write_synthetic_mmproj(ch_p, archs[15]), "paired: write chameleon mmproj");

        zwaan_engine_params_t ep = zwaan_engine_default_params();
        ep.quiet_logs = true;
        zwaan_engine_t * eng = nullptr;
        check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng != nullptr, "paired: zwaan_engine_create");

        zwaan_model_params_t mmp = zwaan_model_default_params(); mmp.n_gpu_layers = 0;
        zwaan_context_params_t cp = zwaan_context_default_params();
        cp.n_ctx = 64; cp.n_threads = 2; cp.kv_offload = false;
        zwaan_model_t * model = nullptr, * model2 = nullptr;
        zwaan_context_t * ctx = nullptr, * ctx2 = nullptr;
        check(zwaan_model_load(eng, text_p.c_str(), &mmp, &model) == ZWAAN_STATUS_OK && model, "paired: load model 6L");
        check(zwaan_model_load(eng, text_p2.c_str(), &mmp, &model2) == ZWAAN_STATUS_OK && model2, "paired: load model 6L mut");
        check(zwaan_context_create(model, &cp, &ctx) == ZWAAN_STATUS_OK && ctx, "paired: ctx 6L");
        check(zwaan_context_create(model2, &cp, &ctx2) == ZWAAN_STATUS_OK && ctx2, "paired: ctx 6L mut");

        zwaan_mm_params_t mp = zwaan_mm_default_params(); mp.n_gpu_layers = 0;
        zwaan_mm_context_t * mm = nullptr, * mm_ml = nullptr, * mm_ch = nullptr;
        check(zwaan_mm_load(eng, mm_p.c_str(), &mp, &mm) == ZWAAN_STATUS_OK && mm, "paired: load qwen3vl");
        check(zwaan_mm_load(eng, ml_p.c_str(), &mp, &mm_ml) == ZWAAN_STATUS_OK && mm_ml, "paired: load mllama");
        check(zwaan_mm_load(eng, ch_p.c_str(), &mp, &mm_ch) == ZWAAN_STATUS_OK && mm_ch, "paired: load chameleon");

        zwaan_media_desc_t desc{sizeof(desc), ZWAAN_MM_ABI_VERSION, ZWAAN_MEDIA_IMAGE_RGB8, 3, 8, 8, 1, 0, img8.data(), img8.size()};
        zwaan_media_embd_t * embd = nullptr, * embd_ml = nullptr, * embd_ch = nullptr;
        check(zwaan_mm_encode_media(mm, &desc, &embd) == ZWAAN_STATUS_OK && embd, "paired: encode qwen3vl");
        check(zwaan_mm_encode_media(mm_ml, &desc, &embd_ml) == ZWAAN_STATUS_OK && embd_ml, "paired: encode mllama");
        check(zwaan_mm_encode_media(mm_ch, &desc, &embd_ch) == ZWAAN_STATUS_OK && embd_ch, "paired: encode chameleon");

        zwaan_media_embd_view_t ev{};
        check(zwaan_media_embd_get_view(embd, &ev) == ZWAAN_STATUS_OK, "paired: qwen3vl view");
        const int32_t expected_total = 3 + ev.n_tokens;
        const zwaan_media_embd_t * spans[1] = {embd};
        float logits_a[32]{}, logits_b[32]{};
        zwaan_mixed_batch_t b{};
        b.struct_size = sizeof(b); b.abi_version = ZWAAN_MM_ABI_VERSION;
        b.tokens = prompt_toks; b.media_spans = spans; b.media_offsets = media_off;
        b.n_tokens = 3; b.n_media = 1; b.flags = ZWAAN_MIXED_BATCH_FLAG_MROPE_3D;
        b.seq_id = 0; b.pos_start = 0; b.mm_ctx = mm; b.out_logits = logits_a; b.out_logits_len = 32;
        check(zwaan_eval_mixed_batch(ctx, &b) == ZWAAN_STATUS_OK, "paired: eval_mixed_batch 6L");
        check(finite_nondegenerate(logits_a, 32), "paired: 6L fused logits finite non-degenerate");

        // Verify runner's logits_view directly (also works when out_logits == nullptr) and layer-5 FFN sensitivity!
        zwaan_logits_view_t lv{};
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && lv.vocab_size == 32 &&
              vec_equal_eps(logits_a, lv.data, 32), "paired: runner logits_view matches eval_mixed_batch");
        b.out_logits = logits_b;
        check(zwaan_eval_mixed_batch(ctx2, &b) == ZWAAN_STATUS_OK, "paired: eval_mixed_batch 6L mutated");
        check(!vec_equal_eps(logits_a, logits_b, 32, 1e-5f),
              "paired: mutating blk.5.ffn_down strictly alters logits (all 6 layers + FFN active)");

        // Verify real KV-cache write & seamless continuation into zwaan_eval_decode()!
        zwaan_pos_t pm = -1;
        check(zwaan_kv_seq_pos_max(ctx, 0, &pm) == ZWAAN_STATUS_OK && pm == expected_total - 1,
              "paired: kv_seq_pos_max reflects mixed text+media KV length");
        check(zwaan_eval_decode(ctx, 0, 7, expected_total, true) == ZWAAN_STATUS_OK,
              "paired: zwaan_eval_decode continues cleanly from mixed-batch KV");
        check(zwaan_kv_seq_pos_max(ctx, 0, &pm) == ZWAAN_STATUS_OK && pm == expected_total,
              "paired: kv_seq_pos_max incremented after decode");
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && finite_nondegenerate(lv.data, 32),
              "paired: decode continuation logits finite non-degenerate");

        // Rollback past media span invalidates span & allows deterministic replay!
        check(zwaan_kv_rollback(ctx, 0, 1, -1) == ZWAAN_STATUS_OK, "paired: kv rollback past media");
        size_t invalidated = 0;
        check(zwaan_mm_rollback_media_spans(mm, ctx, 0, 1, &invalidated) == ZWAAN_STATUS_OK && invalidated == 1,
              "paired: rollback invalidates media span past n_past=1");
        check(zwaan_kv_rollback(ctx, 0, 0, -1) == ZWAAN_STATUS_OK, "paired: reset kv to 0");
        b.out_logits = nullptr;
        check(zwaan_eval_mixed_batch(ctx, &b) == ZWAAN_STATUS_OK, "paired: replay w/ out_logits=null");
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && vec_equal_eps(logits_a, lv.data, 32),
              "paired: deterministic replay matches original logits");

        // Live ctx verification of mllama cross-KV and chameleon VQ suppression via eval_mixed_embeddings().
        check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK, "paired: reset ctx for mllama/chameleon");
        const zwaan_media_embd_t * sp_ml[1] = {embd_ml};
        zwaan_mixed_batch_t bm = b; bm.mm_ctx = mm_ml; bm.media_spans = sp_ml; bm.flags = ZWAAN_MIXED_BATCH_FLAG_CROSS_KV;
        check(zwaan_eval_mixed_batch(ctx, &bm) == ZWAAN_STATUS_OK, "paired: mllama live ctx eval");
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && finite_nondegenerate(lv.data, 32),
              "paired: mllama live logits finite");
        check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK, "paired: reset ctx for chameleon");
        const zwaan_media_embd_t * sp_ch[1] = {embd_ch};
        zwaan_mixed_batch_t bc = b; bc.mm_ctx = mm_ch; bc.media_spans = sp_ch; bc.flags = ZWAAN_MIXED_BATCH_FLAG_VQ_DISCRETE;
        check(zwaan_eval_mixed_batch(ctx, &bc) == ZWAAN_STATUS_OK, "paired: chameleon live ctx eval");
        check(zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && finite_nondegenerate(lv.data, 32, true),
              "paired: chameleon live logits finite");

        zwaan_media_embd_free(embd); zwaan_media_embd_free(embd_ml); zwaan_media_embd_free(embd_ch);
        zwaan_mm_free(mm); zwaan_mm_free(mm_ml); zwaan_mm_free(mm_ch);
        zwaan_context_free(ctx); zwaan_context_free(ctx2);
        zwaan_model_free(model); zwaan_model_free(model2);
        zwaan_engine_free(eng);
        std::filesystem::remove(text_p); std::filesystem::remove(text_p2);
        std::filesystem::remove(mm_p); std::filesystem::remove(ml_p); std::filesystem::remove(ch_p);
    }

    // 3. 4 GB VRAM budget ADMISSION_REJECTED fail-closed tests (load cap + tiling activation spike cap).
    {
        const std::string p = temp_gguf_path("admission_internvl");
        MmFixtureSpec is = archs[6]; // internvl (supports_tiling=true)
        check(write_synthetic_mmproj(p, is), "admission: write internvl fixture");

        zwaan_mm_params_t tight = zwaan_mm_default_params();
        tight.max_media_vram_bytes = 256; // way below weights + patch activations
        zwaan_mm_context_t * mm = nullptr;
        check(zwaan_mm_load(nullptr, p.c_str(), &tight, &mm) == ZWAAN_STATUS_ADMISSION_REJECTED && mm == nullptr,
              "admission: load rejected cleanly when weights+act exceed cap");

        // Load with cap just above single-tile budget, then verify 4x tiled encode fails closed.
        zwaan_mm_params_t single = zwaan_mm_default_params();
        single.max_media_vram_bytes = 64ULL << 20;
        check(zwaan_mm_load(nullptr, p.c_str(), &single, &mm) == ZWAAN_STATUS_OK && mm != nullptr,
              "admission: load succeeds under generous cap");
        zwaan_mm_info_t info{};
        check(zwaan_mm_get_info(mm, &info) == ZWAAN_STATUS_OK, "admission: get_info");
        zwaan_mm_free(mm); mm = nullptr;

        // Cap between 1-tile (~2.5 KiB act) and 4-tile (~10 KiB act): load & 1-tile encode succeed, 4-tile fails closed.
        single.max_media_vram_bytes = static_cast<size_t>(info.weight_bytes + 4096u);
        check(zwaan_mm_load(nullptr, p.c_str(), &single, &mm) == ZWAAN_STATUS_OK && mm != nullptr,
              "admission: load succeeds near 1-tile cap");
        if (mm) {
            zwaan_media_desc_t sd{sizeof(sd), ZWAAN_MM_ABI_VERSION, ZWAAN_MEDIA_IMAGE_RGB8, 3, 8, 8, 1, 0, img8.data(), img8.size()};
            zwaan_media_embd_t * e1 = nullptr;
            check(zwaan_mm_encode_media(mm, &sd, &e1) == ZWAAN_STATUS_OK && e1 != nullptr,
                  "admission: single-tile encode succeeds within cap");
            zwaan_media_embd_free(e1);
            zwaan_media_desc_t bd{sizeof(bd), ZWAAN_MM_ABI_VERSION, ZWAAN_MEDIA_IMAGE_RGB8, 3, 16, 16, 1, 0, img_big.data(), img_big.size()};
            zwaan_media_embd_t * et = nullptr;
            check(zwaan_mm_encode_media(mm, &bd, &et) == ZWAAN_STATUS_ADMISSION_REJECTED && et == nullptr,
                  "admission: multi-tile activation spike rejected cleanly");
            zwaan_mm_free(mm);
        }
        std::filesystem::remove(p);
    }

    // 4. Malformed mmproj & ABI negative validation guards.
    {
        zwaan_mm_context_t * mm = nullptr;
        check(zwaan_mm_load(nullptr, "/tmp/does_not_exist_zwaan_mm.gguf", nullptr, &mm) == ZWAAN_STATUS_INVALID_ARGUMENT,
              "malformed: missing file rejected");

        const std::string bad_magic = temp_gguf_path("bad_magic");
        { std::ofstream f(bad_magic, std::ios::binary); f << "NOTGGUF1234567890"; }
        check(zwaan_mm_load(nullptr, bad_magic.c_str(), nullptr, &mm) == ZWAAN_STATUS_INVALID_ARGUMENT,
              "malformed: bad magic rejected");
        std::filesystem::remove(bad_magic);

        const std::string bad_arch = temp_gguf_path("bad_arch");
        {
            GgufWriter w;
            gguf_set_val_str(w.g, "general.architecture", "unknown_vlm_xyz");
            w.add1("dummy", 4);
            w.write(bad_arch);
        }
        check(zwaan_mm_load(nullptr, bad_arch.c_str(), nullptr, &mm) == ZWAAN_STATUS_UNSUPPORTED,
              "malformed: unknown arch rejected");
        std::filesystem::remove(bad_arch);

        const std::string missing_t = temp_gguf_path("missing_patch");
        check(write_synthetic_mmproj(missing_t, archs[0], false, true), "malformed: write missing patch fixture");
        check(zwaan_mm_load(nullptr, missing_t.c_str(), nullptr, &mm) == ZWAAN_STATUS_INVALID_ARGUMENT,
              "malformed: missing required v.patch_embd.weight rejected");
        std::filesystem::remove(missing_t);

        const std::string nan_t = temp_gguf_path("nan_weight");
        check(write_synthetic_mmproj(nan_t, archs[0], true, false), "malformed: write NaN fixture");
        check(zwaan_mm_load(nullptr, nan_t.c_str(), nullptr, &mm) == ZWAAN_STATUS_INVALID_ARGUMENT,
              "malformed: NaN weight rejected");
        std::filesystem::remove(nan_t);

        zwaan_mm_params_t bad_abi = zwaan_mm_default_params();
        bad_abi.abi_version = 99u;
        check(zwaan_mm_load(nullptr, "/tmp/x.gguf", &bad_abi, &mm) == ZWAAN_STATUS_ABI_MISMATCH,
              "abi: bad abi_version rejected");
        bad_abi = zwaan_mm_default_params();
        bad_abi.struct_size = 4u;
        check(zwaan_mm_load(nullptr, "/tmp/x.gguf", &bad_abi, &mm) == ZWAAN_STATUS_ABI_MISMATCH,
              "abi: undersized struct_size rejected");

        zwaan_mixed_batch_t bad_b{};
        bad_b.struct_size = 4u;
        bad_b.abi_version = ZWAAN_MM_ABI_VERSION;
        check(zwaan_eval_mixed_batch(nullptr, &bad_b) == ZWAAN_STATUS_ABI_MISMATCH,
              "abi: undersized mixed_batch rejected");
    }

    // 5. Wave 3A regression: canonical upstream clip.projector_type aliases (mtmd-impl.h:643-743) + admission order.
    {
        struct ProjAliasCase { const char * proj_type; size_t arch_idx; };
        const std::vector<ProjAliasCase> aliases = {
            {"qwen2vl_merger",   2}, {"qwen2.5vl_merger", 2},
            {"qwen3vl_merger",   3}, {"resampler",        5},
            {"ldpv2",            0}, {"deepseekocr",     11},
            {"gemma3nv",        13},
        };
        for (const auto & ac : aliases) {
            const auto & s = archs[ac.arch_idx];
            const std::string tag = std::string("alias_") + ac.proj_type;
            const std::string p = temp_gguf_path(tag);
            check(write_synthetic_mmproj(p, s, false, false, ac.proj_type), tag + ": write fixture");
            zwaan_mm_context_t * mm = nullptr;
            if (std::string(ac.proj_type) == "qwen2vl_merger") {
                zwaan_mm_params_t tight = zwaan_mm_default_params();
                tight.max_media_vram_bytes = 256;
                check(zwaan_mm_load(nullptr, p.c_str(), &tight, &mm) == ZWAAN_STATUS_ADMISSION_REJECTED && !mm,
                      "alias_qwen2vl_merger: admission cap fires cleanly (not UNSUPPORTED)");
            }
            zwaan_mm_params_t mp = zwaan_mm_default_params();
            mp.n_gpu_layers = 0; mp.max_media_vram_bytes = 64ULL << 20;
            check(zwaan_mm_load(nullptr, p.c_str(), &mp, &mm) == ZWAAN_STATUS_OK && mm != nullptr,
                  tag + ": zwaan_mm_load");
            if (mm) {
                zwaan_mm_info_t info{};
                check(zwaan_mm_get_info(mm, &info) == ZWAAN_STATUS_OK &&
                      info.arch == static_cast<uint32_t>(s.abi_arch), tag + ": mapped arch matches");
                zwaan_media_desc_t d{sizeof(d), ZWAAN_MM_ABI_VERSION, ZWAAN_MEDIA_IMAGE_RGB8, 3, 8, 8, 1, 0, img8.data(), img8.size()};
                zwaan_media_embd_t * e = nullptr;
                check(zwaan_mm_encode_media(mm, &d, &e) == ZWAAN_STATUS_OK && e != nullptr, tag + ": encode");
                zwaan_media_embd_free(e);
                zwaan_mm_free(mm);
            }
            std::filesystem::remove(p);
        }

        // Wave 3B crash-safety regression: real Qwen2-VL-2B layout (swapped ffn_up/ffn_down + mm.0/mm.2 without mm.1
        // + 32-layer ViT) must encode cleanly, and malformed layer shapes must fail closed (never SIGABRT).
        {
            const std::string p_swap = temp_gguf_path("qwen2vl_swapped_32l");
            const std::string p_bad  = temp_gguf_path("qwen2vl_bad_shape");
            const int64_t E = 16, O = 16, FF = 32, P = 4, IS = 8, M = 2;
            auto make_qwen2vl_mm = [&](const std::string & path, bool swap_ffn, bool bad_o_shape, int n_layers) {
                GgufWriter w;
                gguf_set_val_str(w.g, "general.architecture", "clip");
                gguf_set_val_str(w.g, "clip.projector_type", "qwen2vl_merger");
                gguf_set_val_i64(w.g, "clip.vision.embedding_length", E);
                gguf_set_val_i64(w.g, "clip.vision.projection_dim", O);
                gguf_set_val_i64(w.g, "clip.vision.feed_forward_length", FF);
                gguf_set_val_i64(w.g, "clip.vision.attention.head_count", 2);
                gguf_set_val_i64(w.g, "clip.vision.block_count", n_layers);
                gguf_set_val_i64(w.g, "clip.vision.patch_size", P);
                gguf_set_val_i64(w.g, "clip.vision.temporal_patch_size", 2);
                gguf_set_val_i64(w.g, "clip.vision.image_size", IS);
                gguf_set_val_i64(w.g, "clip.vision.spatial_merge_size", M);
                w.add4("v.patch_embd.weight", P, P, 3, E);
                for (int il = 0; il < n_layers; ++il) {
                    const std::string p = "v.blk." + std::to_string(il) + ".";
                    w.add1(p + "ln1.weight", E, 1.0f, true);
                    w.add2(p + "attn_qkv.weight", E, 3 * E);
                    w.add2(p + "attn_out.weight", bad_o_shape ? (E / 2) : E, E);
                    w.add1(p + "ln2.weight", E, 1.0f, true);
                    if (swap_ffn) {
                        w.add2(p + "ffn_up.weight", FF, E); w.add1(p + "ffn_up.bias", E, 0.0f, true);
                        w.add2(p + "ffn_down.weight", E, FF); w.add1(p + "ffn_down.bias", FF, 0.0f, true);
                    } else {
                        w.add2(p + "ffn_up.weight", E, FF); w.add2(p + "ffn_down.weight", FF, E);
                    }
                }
                w.add2("mm.0.weight", E * M * M, E * M * M); w.add1("mm.0.bias", E * M * M, 0.0f, true);
                w.add2("mm.2.weight", E * M * M, O); w.add1("mm.2.bias", O, 0.0f, true);
                return w.write(path);
            };
            check(make_qwen2vl_mm(p_swap, true, false, 32), "qwen2vl_swap32: write fixture");
            check(make_qwen2vl_mm(p_bad, false, true, 2), "qwen2vl_badshape: write fixture");
            zwaan_mm_params_t mp = zwaan_mm_default_params();
            mp.n_gpu_layers = 0; mp.max_media_vram_bytes = 64ULL << 20;
            zwaan_mm_context_t * mm = nullptr;
            check(zwaan_mm_load(nullptr, p_swap.c_str(), &mp, &mm) == ZWAAN_STATUS_OK && mm, "qwen2vl_swap32: load ok");
            if (mm) {
                zwaan_media_desc_t d{sizeof(d), ZWAAN_MM_ABI_VERSION, ZWAAN_MEDIA_IMAGE_RGB8, 3, 224, 224, 1, 0, nullptr, 0};
                std::vector<uint8_t> rgb224(3u * 224u * 224u, 128u);
                d.data = rgb224.data(); d.data_bytes = rgb224.size();
                zwaan_media_embd_t * e = nullptr;
                check(zwaan_mm_encode_media(mm, &d, &e) == ZWAAN_STATUS_OK && e, "qwen2vl_swap32: encode ok (no SIGABRT)");
                if (e) {
                    zwaan_media_embd_view_t ev{};
                    check(zwaan_media_embd_get_view(e, &ev) == ZWAAN_STATUS_OK &&
                          finite_nondegenerate(ev.data, ev.n_tokens * ev.n_embd), "qwen2vl_swap32: finite non-degenerate");
                    zwaan_media_embd_free(e);
                }
                zwaan_mm_free(mm); mm = nullptr;
            }
            check(zwaan_mm_load(nullptr, p_bad.c_str(), &mp, &mm) == ZWAAN_STATUS_INVALID_ARGUMENT && !mm,
                  "qwen2vl_badshape: rejected cleanly (no SIGABRT)");
            std::filesystem::remove(p_swap); std::filesystem::remove(p_bad);
        }
    }

    std::printf("[SUMMARY] test_zwaan_mm_sidecar: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
