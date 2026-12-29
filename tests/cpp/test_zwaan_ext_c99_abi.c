/*
 * Strict C99 -pedantic ABI & dlopen verification for unified libzwaan_native_ext.
 *
 * Includes all 5 extension public headers together to catch macro/typedef collisions,
 * resolves all 57 exported zwaan_* symbols, checks ABI_MISMATCH handling on every API,
 * and confirms zero libllama / libmtmd / libgomp / libpython linkage in-process.
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#  define _GNU_SOURCE
#endif

#include "zwaan_encode.h"
#include "zwaan_encdec.h"
#include "zwaan_mm.h"
#include "zwaan_spec.h"
#include "zwaan_diffusion.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
typedef HMODULE ext_dl_t;
static ext_dl_t ext_open(const char * p) { return LoadLibraryA(p); }
static void * ext_sym(ext_dl_t h, const char * n) { return (void *) GetProcAddress(h, n); }
static void ext_close(ext_dl_t h) { if (h) FreeLibrary(h); }
static const char * ext_err(void) { return "LoadLibraryA failed"; }
#else
#  include <dlfcn.h>
#  if defined(__linux__)
#    include <link.h>
#  endif
typedef void * ext_dl_t;
static ext_dl_t ext_open(const char * p) { return dlopen(p, RTLD_NOW | RTLD_LOCAL); }
static void * ext_sym(ext_dl_t h, const char * n) { return dlsym(h, n); }
static void ext_close(ext_dl_t h) { if (h) dlclose(h); }
static const char * ext_err(void) { const char * e = dlerror(); return e ? e : "dlopen failed"; }
#endif

static const char * const k_ext_symbols[57] = {
    /* encode (8) */
    "zwaan_encode_abi_version",
    "zwaan_encode_default_params",
    "zwaan_encode_last_error_message",
    "zwaan_encode_load",
    "zwaan_encode_free",
    "zwaan_encode_get_info",
    "zwaan_encode_set_task_lora",
    "zwaan_encode_run",
    /* encdec (10) */
    "zwaan_encdec_abi_version",
    "zwaan_encdec_default_params",
    "zwaan_encdec_last_error_message",
    "zwaan_encdec_load",
    "zwaan_encdec_free",
    "zwaan_encdec_get_info",
    "zwaan_encdec_encode",
    "zwaan_encdec_decode",
    "zwaan_encdec_rollback_decoder",
    "zwaan_encdec_clear_encoder_state",
    /* diffusion (8) */
    "zwaan_diffusion_abi_version",
    "zwaan_diffusion_default_params",
    "zwaan_diffusion_last_error_message",
    "zwaan_diffusion_load",
    "zwaan_diffusion_free",
    "zwaan_diffusion_get_info",
    "zwaan_diffusion_logits",
    "zwaan_diffusion_step",
    /* mm (11) */
    "zwaan_mm_abi_version",
    "zwaan_mm_default_params",
    "zwaan_mm_last_error_message",
    "zwaan_mm_load",
    "zwaan_mm_free",
    "zwaan_mm_get_info",
    "zwaan_mm_encode_media",
    "zwaan_media_embd_free",
    "zwaan_media_embd_get_view",
    "zwaan_eval_mixed_batch",
    "zwaan_mm_rollback_media_spans",
    /* spec (11) */
    "zwaan_spec_abi_version",
    "zwaan_spec_default_params",
    "zwaan_spec_last_error_message",
    "zwaan_spec_load",
    "zwaan_spec_free",
    "zwaan_spec_get_info",
    "zwaan_spec_encode_features",
    "zwaan_spec_draft_step",
    "zwaan_spec_draft_from_target",
    "zwaan_spec_rollback",
    "zwaan_spec_reset_seq",
    /* spec ngram (3) */
    "zwaan_spec_ngram_default_params",
    "zwaan_spec_ngram_draft",
    "zwaan_spec_ngram_generate",
    /* spec session v2 additive (6) */
    "zwaan_spec_probe_capabilities",
    "zwaan_spec_session_default_params",
    "zwaan_spec_session_create",
    "zwaan_spec_session_free",
    "zwaan_spec_session_generate",
    "zwaan_spec_session_get_stats"
};

#if defined(__linux__)
static int check_no_forbidden_phdr(struct dl_phdr_info * info, size_t size, void * data) {
    int * bad = (int *) data;
    const char * name = info && info->dlpi_name ? info->dlpi_name : "";
    (void) size;
    if (strstr(name, "libllama") || strstr(name, "libmtmd") ||
        strstr(name, "libgomp") || strstr(name, "libpython")) {
        fprintf(stderr, "FAIL: forbidden dependency loaded: %s\n", name);
        *bad = 1;
    }
    return 0;
}
#endif

static int check_static_headers(void) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4127)
#endif
    if (ZWAAN_ENGINE_ABI_VERSION != 1u || ZWAAN_ENCODE_ABI_VERSION != 1u ||
        ZWAAN_ENCDEC_ABI_VERSION != 1u || ZWAAN_MM_ABI_VERSION != 1u ||
        ZWAAN_SPEC_ABI_VERSION != 1u || ZWAAN_SPEC_SESSION_ABI_VERSION != 2u ||
        ZWAAN_DIFFUSION_ABI_VERSION != 1u) {
        fprintf(stderr, "FAIL: unexpected ABI version constant\n");
        return 1;
    }
#if defined(__LP64__) || defined(_WIN64)
    if (sizeof(zwaan_encode_params_t) != 40u || sizeof(zwaan_encode_info_t) != 56u ||
        sizeof(zwaan_encode_input_t) != 56u || sizeof(zwaan_encode_view_t) != 32u ||
        sizeof(zwaan_encdec_params_t) != 32u || sizeof(zwaan_encdec_info_t) != 64u ||
        sizeof(zwaan_encdec_logits_view_t) != 32u || sizeof(zwaan_diffusion_params_t) != 32u ||
        sizeof(zwaan_diffusion_info_t) != 48u || sizeof(zwaan_diffusion_step_params_t) != 56u ||
        sizeof(zwaan_diffusion_step_result_t) != 16u || sizeof(zwaan_mm_params_t) != 32u ||
        sizeof(zwaan_mm_info_t) != 112u || sizeof(zwaan_media_desc_t) != 48u ||
        sizeof(zwaan_media_embd_view_t) != 80u || sizeof(zwaan_mixed_batch_t) != 104u ||
        sizeof(zwaan_spec_params_t) != 32u || sizeof(zwaan_spec_info_t) != 104u ||
        sizeof(zwaan_spec_draft_request_t) != 88u ||
        sizeof(zwaan_spec_ngram_params_t) != 32u || sizeof(zwaan_spec_ngram_stats_t) != 80u) {
        fprintf(stderr, "FAIL: extension POD struct size mismatch on LP64\n");
        return 1;
    }
#endif
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return 0;
}

typedef uint32_t (*fn_u32_v)(void);
typedef zwaan_encode_params_t (*fn_enc_def)(void);
typedef zwaan_status_t (*fn_enc_load)(const char *, const zwaan_encode_params_t *, zwaan_encode_context_t **);
typedef zwaan_encdec_params_t (*fn_ed_def)(void);
typedef zwaan_status_t (*fn_ed_load)(const char *, const zwaan_encdec_params_t *, zwaan_encdec_context_t **);
typedef zwaan_diffusion_params_t (*fn_diff_def)(void);
typedef zwaan_status_t (*fn_diff_load)(const char *, const zwaan_diffusion_params_t *, zwaan_diffusion_context_t **);
typedef zwaan_mm_params_t (*fn_mm_def)(void);
typedef zwaan_status_t (*fn_mm_load)(zwaan_engine_t *, const char *, const zwaan_mm_params_t *, zwaan_mm_context_t **);
typedef zwaan_spec_params_t (*fn_spec_def)(void);
typedef zwaan_status_t (*fn_spec_load)(zwaan_engine_t *, const char *, zwaan_context_t *, const zwaan_spec_params_t *, zwaan_spec_context_t **);
typedef zwaan_spec_ngram_params_t (*fn_ng_def)(void);
typedef zwaan_status_t (*fn_ng_draft)(const zwaan_token_t *, size_t, const zwaan_spec_ngram_params_t *, zwaan_token_t *, size_t, size_t *);

static int load_fn(ext_dl_t h, const char * name, void * out_fn_ptr, size_t fn_size) {
    void * sym = ext_sym(h, name);
    if (!sym) {
        fprintf(stderr, "FAIL: missing symbol %s\n", name);
        return 1;
    }
    memcpy(out_fn_ptr, &sym, fn_size);
    return 0;
}

int main(int argc, char ** argv) {
    if (check_static_headers() != 0) { return 1; }
    if (argc < 2) {
        printf("PASS: static 5-header C99 -pedantic ABI check ok (no library arg)\n");
        return 0;
    }

    ext_dl_t h = ext_open(argv[1]);
    if (!h) {
        fprintf(stderr, "FAIL: dlopen(%s): %s\n", argv[1], ext_err());
        return 1;
    }

    int rc = 0;
    size_t i;
    for (i = 0; i < 57u; ++i) {
        if (!ext_sym(h, k_ext_symbols[i])) {
            fprintf(stderr, "FAIL: missing exported symbol [%lu]: %s\n",
                    (unsigned long) i, k_ext_symbols[i]);
            rc = 1;
        }
    }

    fn_u32_v enc_ver = NULL, ed_ver = NULL, diff_ver = NULL, mm_ver = NULL, spec_ver = NULL;
    fn_enc_def enc_def = NULL; fn_enc_load enc_load = NULL;
    fn_ed_def ed_def = NULL; fn_ed_load ed_load = NULL;
    fn_diff_def diff_def = NULL; fn_diff_load diff_load = NULL;
    fn_mm_def mm_def = NULL; fn_mm_load mm_load = NULL;
    fn_spec_def spec_def = NULL; fn_spec_load spec_load = NULL;
    fn_ng_def ng_def = NULL; fn_ng_draft ng_draft = NULL;

    rc |= load_fn(h, "zwaan_encode_abi_version", &enc_ver, sizeof(enc_ver));
    rc |= load_fn(h, "zwaan_encode_default_params", &enc_def, sizeof(enc_def));
    rc |= load_fn(h, "zwaan_encode_load", &enc_load, sizeof(enc_load));
    rc |= load_fn(h, "zwaan_encdec_abi_version", &ed_ver, sizeof(ed_ver));
    rc |= load_fn(h, "zwaan_encdec_default_params", &ed_def, sizeof(ed_def));
    rc |= load_fn(h, "zwaan_encdec_load", &ed_load, sizeof(ed_load));
    rc |= load_fn(h, "zwaan_diffusion_abi_version", &diff_ver, sizeof(diff_ver));
    rc |= load_fn(h, "zwaan_diffusion_default_params", &diff_def, sizeof(diff_def));
    rc |= load_fn(h, "zwaan_diffusion_load", &diff_load, sizeof(diff_load));
    rc |= load_fn(h, "zwaan_mm_abi_version", &mm_ver, sizeof(mm_ver));
    rc |= load_fn(h, "zwaan_mm_default_params", &mm_def, sizeof(mm_def));
    rc |= load_fn(h, "zwaan_mm_load", &mm_load, sizeof(mm_load));
    rc |= load_fn(h, "zwaan_spec_abi_version", &spec_ver, sizeof(spec_ver));
    rc |= load_fn(h, "zwaan_spec_default_params", &spec_def, sizeof(spec_def));
    rc |= load_fn(h, "zwaan_spec_load", &spec_load, sizeof(spec_load));
    rc |= load_fn(h, "zwaan_spec_ngram_default_params", &ng_def, sizeof(ng_def));
    rc |= load_fn(h, "zwaan_spec_ngram_draft", &ng_draft, sizeof(ng_draft));

    if (rc == 0) {
        if (enc_ver() != 1u || ed_ver() != 1u || diff_ver() != 1u ||
            mm_ver() != 1u || spec_ver() != 1u) {
            fprintf(stderr, "FAIL: abi_version() != 1u\n");
            rc = 1;
        }

        /* Encode ABI mismatch */
        zwaan_encode_params_t ep = enc_def();
        zwaan_encode_context_t * ec = NULL;
        if (ep.struct_size != sizeof(ep) || ep.abi_version != 1u) { rc = 1; }
        ep.struct_size = 4u;
        if (enc_load("x.gguf", &ep, &ec) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: encode size\n"); rc = 1; }
        ep = enc_def(); ep.abi_version = 99u;
        if (enc_load("x.gguf", &ep, &ec) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: encode ver\n"); rc = 1; }

        /* EncDec ABI mismatch */
        zwaan_encdec_params_t dp = ed_def();
        zwaan_encdec_context_t * dc = NULL;
        if (dp.struct_size != sizeof(dp) || dp.abi_version != 1u) { rc = 1; }
        dp.struct_size = 4u;
        if (ed_load("x.gguf", &dp, &dc) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: encdec size\n"); rc = 1; }
        dp = ed_def(); dp.abi_version = 99u;
        if (ed_load("x.gguf", &dp, &dc) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: encdec ver\n"); rc = 1; }

        /* Diffusion ABI mismatch */
        zwaan_diffusion_params_t fp = diff_def();
        zwaan_diffusion_context_t * fc = NULL;
        if (fp.struct_size != sizeof(fp) || fp.abi_version != 1u) { rc = 1; }
        fp.struct_size = 4u;
        if (diff_load("x.gguf", &fp, &fc) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: diff size\n"); rc = 1; }
        fp = diff_def(); fp.abi_version = 99u;
        if (diff_load("x.gguf", &fp, &fc) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: diff ver\n"); rc = 1; }

        /* Multimodal ABI mismatch */
        zwaan_mm_params_t mp = mm_def();
        zwaan_mm_context_t * mc = NULL;
        if (mp.struct_size != sizeof(mp) || mp.abi_version != 1u) { rc = 1; }
        mp.struct_size = 4u;
        if (mm_load(NULL, "x.gguf", &mp, &mc) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: mm size\n"); rc = 1; }
        mp = mm_def(); mp.abi_version = 99u;
        if (mm_load(NULL, "x.gguf", &mp, &mc) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: mm ver\n"); rc = 1; }

        /* Speculative ABI mismatch */
        zwaan_spec_params_t sp = spec_def();
        zwaan_spec_context_t * sc = NULL;
        if (sp.struct_size != sizeof(sp) || sp.abi_version != 1u) { rc = 1; }
        sp.struct_size = 4u;
        if (spec_load(NULL, "x.gguf", NULL, &sp, &sc) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: spec size\n"); rc = 1; }
        sp = spec_def(); sp.abi_version = 99u;
        if (spec_load(NULL, "x.gguf", NULL, &sp, &sc) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: spec ver\n"); rc = 1; }

        /* Spec ngram default-OFF & ABI mismatch */
        zwaan_spec_ngram_params_t np = ng_def();
        size_t ng_len = 99u;
        zwaan_token_t ng_tok = 1, ng_out[4] = {0};
        if (np.enabled != false || np.struct_size != sizeof(np) || np.abi_version != 1u) { fprintf(stderr, "FAIL: ngram default\n"); rc = 1; }
        if (ng_draft(&ng_tok, 1u, &np, ng_out, 4u, &ng_len) != ZWAAN_STATUS_OK || ng_len != 0u) { fprintf(stderr, "FAIL: ngram off\n"); rc = 1; }
        np.struct_size = 4u;
        if (ng_draft(&ng_tok, 1u, &np, ng_out, 4u, &ng_len) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: ngram size\n"); rc = 1; }
        np = ng_def(); np.abi_version = 99u;
        if (ng_draft(&ng_tok, 1u, &np, ng_out, 4u, &ng_len) != ZWAAN_STATUS_ABI_MISMATCH) { fprintf(stderr, "FAIL: ngram ver\n"); rc = 1; }
    }

#if defined(__linux__)
    dl_iterate_phdr(check_no_forbidden_phdr, &rc);
#endif

    ext_close(h);
    if (rc == 0) {
        printf("PASS: zwaan_native_ext C99 -pedantic ABI ok (57/57 symbols, 5/5+ngram ABI_MISMATCH, zero forbidden deps)\n");
    }
    return rc;
}
