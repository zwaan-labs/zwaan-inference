/*
 * Strict C99 public ABI contract & optional runtime dlopen smoke test for
 * include/zwaan_engine.h.
 *
 * Compile check:
 *   cc -std=c99 -Wall -Wextra -Werror -Iinclude tests/cpp/test_zwaan_c99_abi.c -ldl -o test_zwaan_c99_abi
 *
 * Runtime smoke test (optional arg = path to libzwaan_native_engine.so):
 *   ./test_zwaan_c99_abi /path/to/libzwaan_native_engine.so
 */

#include "zwaan_engine.h"

#include <stdio.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
typedef HMODULE zwaan_dl_handle_t;
static char g_win32_err[128];
static void zwaan_register_backend_dirs_win32(void) {
    /* Register explicit ZWAAN_BACKEND_DIR entries so LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
     * resolves split build-dir deps (e.g. ggml-base.dll) without weakening CWD isolation. */
    wchar_t buf[32768];
    DWORD n = GetEnvironmentVariableW(L"ZWAAN_BACKEND_DIR", buf, 32768);
    if (n == 0 || n >= 32768) return;
    wchar_t * cur = buf;
    while (*cur != L'\0') {
        wchar_t * sep = wcschr(cur, L';');
        if (sep) *sep = L'\0';
        if (*cur != L'\0') {
            wchar_t full[4096];
            DWORD fl = GetFullPathNameW(cur, 4096, full, NULL);
            if (fl > 0 && fl < 4096) {
                (void) AddDllDirectory(full);
            }
        }
        if (!sep) break;
        cur = sep + 1;
    }
}

static zwaan_dl_handle_t zwaan_dl_open_wide(const wchar_t * wpath) {
    /* LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR requires a fully qualified path (else error 87). */
    wchar_t full[4096];
    DWORD full_len = GetFullPathNameW(wpath, 4096, full, NULL);
    if (full_len == 0 || full_len >= 4096) {
        DWORD err = GetLastError();
        (void) _snprintf_s(g_win32_err, sizeof(g_win32_err), _TRUNCATE,
                           "GetFullPathNameW failed (Win32 error %lu)", (unsigned long) err);
        return NULL;
    }
    zwaan_register_backend_dirs_win32();
    /* Deterministic DLL search: resolve sibling deps from DLL dir + ZWAAN_BACKEND_DIR without untrusted CWD. */
    HMODULE h = LoadLibraryExW(
        full, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!h) {
        DWORD err = GetLastError();
        (void) _snprintf_s(g_win32_err, sizeof(g_win32_err), _TRUNCATE,
                           "LoadLibraryExW failed (Win32 error %lu)", (unsigned long) err);
    }
    return h;
}
static zwaan_dl_handle_t zwaan_dl_open(const char * path) {
    int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (needed <= 0) {
        (void) _snprintf_s(g_win32_err, sizeof(g_win32_err), _TRUNCATE, "invalid UTF-8 DLL path");
        return NULL;
    }
    wchar_t wpath[4096];
    if (needed > 4096) {
        (void) _snprintf_s(g_win32_err, sizeof(g_win32_err), _TRUNCATE, "DLL path too long");
        return NULL;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wpath, needed) != needed) {
        (void) _snprintf_s(g_win32_err, sizeof(g_win32_err), _TRUNCATE, "UTF-8 conversion failed");
        return NULL;
    }
    return zwaan_dl_open_wide(wpath);
}
static void * zwaan_dl_sym(zwaan_dl_handle_t h, const char * name) {
    return (void *) GetProcAddress(h, name);
}
static void zwaan_dl_close(zwaan_dl_handle_t h) {
    if (h) FreeLibrary(h);
}
static const char * zwaan_dl_error(void) {
    return g_win32_err[0] ? g_win32_err : "LoadLibraryExW failed";
}
#else
#  include <dlfcn.h>
typedef void * zwaan_dl_handle_t;
static zwaan_dl_handle_t zwaan_dl_open(const char * path) {
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}
static void * zwaan_dl_sym(zwaan_dl_handle_t h, const char * name) {
    return dlsym(h, name);
}
static void zwaan_dl_close(zwaan_dl_handle_t h) {
    if (h) dlclose(h);
}
static const char * zwaan_dl_error(void) {
    const char * e = dlerror();
    return e ? e : "dlopen failed";
}
#endif

typedef uint32_t (*fn_abi_version)(void);
typedef const char * (*fn_status_name)(zwaan_status_t);
typedef zwaan_engine_params_t (*fn_engine_default_params)(void);
typedef zwaan_status_t (*fn_engine_create)(const zwaan_engine_params_t *, zwaan_engine_t **);
typedef void (*fn_engine_free)(zwaan_engine_t *);
typedef zwaan_status_t (*fn_engine_get_caps)(const zwaan_engine_t *, zwaan_engine_capabilities_t *);
typedef zwaan_status_t (*fn_discover_devices)(const zwaan_engine_t *, zwaan_device_info_t *, size_t, size_t *);

static int check_static_abi(void) {
    zwaan_engine_params_t ep;
    zwaan_model_params_t mp;
    zwaan_context_params_t cp;
    zwaan_sampling_params_t sp;
    zwaan_sampling_ex_params_t sep;
    zwaan_batch_view_t bv;
    zwaan_logits_view_t lv;
    zwaan_telemetry_t tel;
    zwaan_paged_kv_params_t pkp;
    zwaan_paged_kv_stats_t pks;
    zwaan_exec_stats_t exs;

    memset(&ep, 0, sizeof(ep));
    memset(&mp, 0, sizeof(mp));
    memset(&cp, 0, sizeof(cp));
    memset(&sp, 0, sizeof(sp));
    memset(&sep, 0, sizeof(sep));
    memset(&bv, 0, sizeof(bv));
    memset(&lv, 0, sizeof(lv));
    memset(&tel, 0, sizeof(tel));
    memset(&pkp, 0, sizeof(pkp));
    memset(&pks, 0, sizeof(pks));
    memset(&exs, 0, sizeof(exs));

    ep.struct_size = (uint32_t) sizeof(ep);
    ep.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    sep.struct_size = (uint32_t) sizeof(sep);
    sep.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    pkp.struct_size = (uint32_t) sizeof(pkp);
    pkp.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    pks.struct_size = (uint32_t) sizeof(pks);
    pks.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    exs.struct_size = (uint32_t) sizeof(exs);
    exs.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    if (ep.struct_size == 0 || ep.abi_version != 1u || sep.struct_size <= sizeof(sp) ||
        pkp.struct_size == 0 || pks.struct_size == 0 || exs.struct_size != 112u) {
        fprintf(stderr, "FAIL: invalid engine_params ABI header\n");
        return 1;
    }
    if (strcmp(ZWAAN_PRODUCT_VERSION, "0.1.1-alpha.1") != 0) {
        fprintf(stderr, "FAIL: unexpected ZWAAN_PRODUCT_VERSION: %s\n", ZWAAN_PRODUCT_VERSION);
        return 1;
    }
    const int s_ok = (int) ZWAAN_STATUS_OK;
    const int s_abi = (int) ZWAAN_STATUS_ABI_MISMATCH;
    const int s_inv = (int) ZWAAN_STATUS_CONTEXT_INVALID;
    if (s_ok != 0 || s_abi != 3 || s_inv != 7) {
        fprintf(stderr, "FAIL: enum ordinals drifted\n");
        return 1;
    }
    return 0;
}

static int check_runtime_dlopen(const char * lib_path) {
    zwaan_dl_handle_t h = zwaan_dl_open(lib_path);
    if (!h) {
        fprintf(stderr, "FAIL: load(%s): %s\n", lib_path, zwaan_dl_error());
        return 1;
    }

    fn_abi_version p_abi = (fn_abi_version) zwaan_dl_sym(h, "zwaan_engine_abi_version");
    fn_status_name p_name = (fn_status_name) zwaan_dl_sym(h, "zwaan_status_name");
    fn_engine_default_params p_def = (fn_engine_default_params) zwaan_dl_sym(h, "zwaan_engine_default_params");
    fn_engine_create p_create = (fn_engine_create) zwaan_dl_sym(h, "zwaan_engine_create");
    fn_engine_free p_free = (fn_engine_free) zwaan_dl_sym(h, "zwaan_engine_free");
    fn_engine_get_caps p_caps = (fn_engine_get_caps) zwaan_dl_sym(h, "zwaan_engine_get_capabilities");
    fn_discover_devices p_disc = (fn_discover_devices) zwaan_dl_sym(h, "zwaan_engine_discover_devices");
    void * p_sex_def = zwaan_dl_sym(h, "zwaan_sampling_ex_default_params");
    void * p_sex_next = zwaan_dl_sym(h, "zwaan_sample_next_ex");
    void * p_seq_create = zwaan_dl_sym(h, "zwaan_seq_create");
    void * p_seq_destroy = zwaan_dl_sym(h, "zwaan_seq_destroy");
    void * p_seq_reset = zwaan_dl_sym(h, "zwaan_seq_reset");
    void * p_seq_seed = zwaan_dl_sym(h, "zwaan_seq_set_seed");
    void * p_pkv_def = zwaan_dl_sym(h, "zwaan_paged_kv_default_params");
    void * p_ctx_paged = zwaan_dl_sym(h, "zwaan_context_create_paged");
    void * p_seq_fork = zwaan_dl_sym(h, "zwaan_seq_fork_prefix");
    void * p_pkv_stats = zwaan_dl_sym(h, "zwaan_kv_get_paged_stats");
    void * p_kv_mig = zwaan_dl_sym(h, "zwaan_kv_migrate_seq");
    void * p_exec_stats = zwaan_dl_sym(h, "zwaan_context_get_exec_stats");

    if (!p_abi || !p_name || !p_def || !p_create || !p_free || !p_caps || !p_disc ||
        !p_sex_def || !p_sex_next || !p_seq_create || !p_seq_destroy || !p_seq_reset || !p_seq_seed ||
        !p_pkv_def || !p_ctx_paged || !p_seq_fork || !p_pkv_stats || !p_kv_mig || !p_exec_stats) {
        fprintf(stderr, "FAIL: missing canonical zwaan_* ABI symbols in %s\n", lib_path);
        zwaan_dl_close(h);
        return 1;
    }

    if (p_abi() != ZWAAN_ENGINE_ABI_VERSION) {
        fprintf(stderr, "FAIL: abi version mismatch: got %u\n", p_abi());
        zwaan_dl_close(h);
        return 1;
    }
    if (strcmp(p_name(ZWAAN_STATUS_OK), "ZWAAN_STATUS_OK") != 0) {
        fprintf(stderr, "FAIL: status name unexpected: %s\n", p_name(ZWAAN_STATUS_OK));
        zwaan_dl_close(h);
        return 1;
    }

    /* Verify ABI mismatch rejection on bad version */
    zwaan_engine_params_t bad = p_def();
    bad.abi_version = 999u;
    zwaan_engine_t * eng = NULL;
    if (p_create(&bad, &eng) != ZWAAN_STATUS_ABI_MISMATCH || eng != NULL) {
        fprintf(stderr, "FAIL: bad abi_version was not rejected\n");
        zwaan_dl_close(h);
        return 1;
    }

    /* Verify valid create -> caps -> discover -> free lifecycle */
    zwaan_engine_params_t good = p_def();
    good.quiet_logs = true;
    zwaan_status_t st = p_create(&good, &eng);
    if (st != ZWAAN_STATUS_OK || eng == NULL) {
        fprintf(stderr, "FAIL: zwaan_engine_create returned %d\n", (int) st);
        zwaan_dl_close(h);
        return 1;
    }

    zwaan_engine_capabilities_t caps;
    memset(&caps, 0, sizeof(caps));
    caps.struct_size = (uint32_t) sizeof(caps);
    caps.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    st = p_caps(eng, &caps);
    if (st != ZWAAN_STATUS_OK || caps.implementation_name[0] == '\0') {
        fprintf(stderr, "FAIL: zwaan_engine_get_capabilities returned %d\n", (int) st);
        p_free(eng);
        zwaan_dl_close(h);
        return 1;
    }

    size_t n_devs = 0;
    zwaan_device_info_t devs[8];
    for (size_t i = 0; i < 8; ++i) {
        memset(&devs[i], 0, sizeof(devs[i]));
        devs[i].struct_size = (uint32_t) sizeof(devs[i]);
        devs[i].abi_version = ZWAAN_ENGINE_ABI_VERSION;
    }
    st = p_disc(eng, devs, 8, &n_devs);
    if (st != ZWAAN_STATUS_OK) {
        fprintf(stderr, "FAIL: zwaan_engine_discover_devices returned %d\n", (int) st);
        p_free(eng);
        zwaan_dl_close(h);
        return 1;
    }

    printf("PASS: zwaan C99 ABI runtime check ok (impl=%s backend=%s devices=%zu)\n",
           caps.implementation_name, caps.backend_name, n_devs);

    p_free(eng);
    zwaan_dl_close(h);
    return 0;
}

#if defined(_WIN32)
int wmain(int argc, wchar_t ** argv) {
    if (check_static_abi() != 0) {
        return 1;
    }
    if (argc >= 2 && argv[1][0] != L'\0') {
        char utf8_buf[4096];
        int n = WideCharToMultiByte(CP_UTF8, 0, argv[1], -1, utf8_buf, (int) sizeof(utf8_buf), NULL, NULL);
        if (n <= 0) {
            fprintf(stderr, "FAIL: WideCharToMultiByte failed for argv[1]\n");
            return 1;
        }
        return check_runtime_dlopen(utf8_buf);
    }
    printf("PASS: zwaan C99 static ABI check ok\n");
    return 0;
}
#else
int main(int argc, char ** argv) {
    if (check_static_abi() != 0) {
        return 1;
    }
    if (argc >= 2 && argv[1][0] != '\0') {
        return check_runtime_dlopen(argv[1]);
    }
    printf("PASS: zwaan C99 static ABI check ok\n");
    return 0;
}
#endif
