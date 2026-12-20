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

#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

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
    if (strcmp(ZWAAN_PRODUCT_VERSION, "0.1.0-alpha.5") != 0) {
        fprintf(stderr, "FAIL: unexpected ZWAAN_PRODUCT_VERSION: %s\n", ZWAAN_PRODUCT_VERSION);
        return 1;
    }
    if (ZWAAN_STATUS_OK != 0 || ZWAAN_STATUS_ABI_MISMATCH != 3 || ZWAAN_STATUS_CONTEXT_INVALID != 7) {
        fprintf(stderr, "FAIL: enum ordinals drifted\n");
        return 1;
    }
    return 0;
}

static int check_runtime_dlopen(const char * lib_path) {
    void * h = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "FAIL: dlopen(%s): %s\n", lib_path, dlerror());
        return 1;
    }

    fn_abi_version p_abi = (fn_abi_version) dlsym(h, "zwaan_engine_abi_version");
    fn_status_name p_name = (fn_status_name) dlsym(h, "zwaan_status_name");
    fn_engine_default_params p_def = (fn_engine_default_params) dlsym(h, "zwaan_engine_default_params");
    fn_engine_create p_create = (fn_engine_create) dlsym(h, "zwaan_engine_create");
    fn_engine_free p_free = (fn_engine_free) dlsym(h, "zwaan_engine_free");
    fn_engine_get_caps p_caps = (fn_engine_get_caps) dlsym(h, "zwaan_engine_get_capabilities");
    fn_discover_devices p_disc = (fn_discover_devices) dlsym(h, "zwaan_engine_discover_devices");
    void * p_sex_def = dlsym(h, "zwaan_sampling_ex_default_params");
    void * p_sex_next = dlsym(h, "zwaan_sample_next_ex");
    void * p_seq_create = dlsym(h, "zwaan_seq_create");
    void * p_seq_destroy = dlsym(h, "zwaan_seq_destroy");
    void * p_seq_reset = dlsym(h, "zwaan_seq_reset");
    void * p_seq_seed = dlsym(h, "zwaan_seq_set_seed");
    void * p_pkv_def = dlsym(h, "zwaan_paged_kv_default_params");
    void * p_ctx_paged = dlsym(h, "zwaan_context_create_paged");
    void * p_seq_fork = dlsym(h, "zwaan_seq_fork_prefix");
    void * p_pkv_stats = dlsym(h, "zwaan_kv_get_paged_stats");
    void * p_kv_mig = dlsym(h, "zwaan_kv_migrate_seq");
    void * p_exec_stats = dlsym(h, "zwaan_context_get_exec_stats");

    if (!p_abi || !p_name || !p_def || !p_create || !p_free || !p_caps || !p_disc ||
        !p_sex_def || !p_sex_next || !p_seq_create || !p_seq_destroy || !p_seq_reset || !p_seq_seed ||
        !p_pkv_def || !p_ctx_paged || !p_seq_fork || !p_pkv_stats || !p_kv_mig || !p_exec_stats) {
        fprintf(stderr, "FAIL: missing canonical zwaan_* ABI symbols in %s\n", lib_path);
        dlclose(h);
        return 1;
    }

    if (p_abi() != ZWAAN_ENGINE_ABI_VERSION) {
        fprintf(stderr, "FAIL: abi version mismatch: got %u\n", p_abi());
        dlclose(h);
        return 1;
    }
    if (strcmp(p_name(ZWAAN_STATUS_OK), "ZWAAN_STATUS_OK") != 0) {
        fprintf(stderr, "FAIL: status name unexpected: %s\n", p_name(ZWAAN_STATUS_OK));
        dlclose(h);
        return 1;
    }

    /* Verify ABI mismatch rejection on bad version */
    zwaan_engine_params_t bad = p_def();
    bad.abi_version = 999u;
    zwaan_engine_t * eng = NULL;
    if (p_create(&bad, &eng) != ZWAAN_STATUS_ABI_MISMATCH || eng != NULL) {
        fprintf(stderr, "FAIL: bad abi_version was not rejected\n");
        dlclose(h);
        return 1;
    }

    /* Verify valid create -> caps -> discover -> free lifecycle */
    zwaan_engine_params_t good = p_def();
    good.quiet_logs = true;
    zwaan_status_t st = p_create(&good, &eng);
    if (st != ZWAAN_STATUS_OK || eng == NULL) {
        fprintf(stderr, "FAIL: zwaan_engine_create returned %d\n", (int) st);
        dlclose(h);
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
        dlclose(h);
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
        dlclose(h);
        return 1;
    }

    printf("PASS: zwaan C99 ABI runtime check ok (impl=%s backend=%s devices=%zu)\n",
           caps.implementation_name, caps.backend_name, n_devs);

    p_free(eng);
    dlclose(h);
    return 0;
}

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
