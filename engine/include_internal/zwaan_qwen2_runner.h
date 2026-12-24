#pragma once
// Zwaan Native Qwen2 Dense Graph Execution Context (G3.4 / G3.5 / G3.7 / G3.8 / G3.10 / G3-P).
//
// Zero llama.cpp dependencies.
// Owns per-context execution state:
//   - GGML backend streams (optional GPU + CPU) and ggml_backend_sched_t with pre-reserved workspace
//   - Context-scoped ZwaanBufferPool + NativeKvCache
//   - Reusable compute metadata arena + pinned host staging/output buffers (zero per-decode heap alloc)
//   - Single-split pure-GPU decode fast path (host-side 1-row embedding lookup into pinned staging)
//   - Optional node observation hook for layer-level differential verification (zero overhead when null)
//   - Atomic cancellation + abort callback teardown barrier + context invalidation contract

#include "zwaan_adaptive_exec.h"
#include "zwaan_backend.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_expert_cache.h"
#include "zwaan_kv_cache.h"
#include "zwaan_moe_split_exec.h"
#include "zwaan_moe_streamer.h"
#include "zwaan_paged_kv.h"
#include "zwaan_platform.h"
#include "zwaan_qsa_ops.h"
#include "zwaan_recurrent_state.h"
#include "zwaan_routing_trace.h"
#include "zwaan_sampling.h"
#include "zwaan_state_compat.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>
#if !defined(_WIN32)
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace zwaan::native {

// Loads GGML dynamic backends (CPU / CUDA / etc.) from:
//   1. `ZWAAN_BACKEND_DIR` (supports `;` on Windows / `:` on POSIX)
//   2. The shared library's own directory (e.g. site-packages/zwaan/_lib)
//   3. Sibling CUDA plugin package (<lib_dir>/../../zwaan_cuda/_lib/{ggml-cuda.dll,libggml-cuda.so})
// so GGML_BACKEND_DL=ON split CPU + CUDA layouts work without LD_LIBRARY_PATH/PATH hacks.
#if defined(_WIN32)
inline bool dir_contains_file_win32(const std::wstring & dir, const wchar_t * filename) {
    if (dir.empty()) { return false; }
    std::wstring path = dir;
    if (path.back() != L'\\' && path.back() != L'/') {
        path.push_back(L'\\');
    }
    path += filename;
    const DWORD attrs = GetFileAttributesW(path.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

// Parse directory names like L"v12.8" or L"v12.10.1" into numeric (major, minor, patch).
inline bool parse_cuda_version_win32(const std::wstring & name, uint32_t & maj, uint32_t & min, uint32_t & pat) {
    maj = min = pat = 0;
    size_t i = 0;
    if (i < name.size() && (name[i] == L'v' || name[i] == L'V')) { ++i; }
    if (i >= name.size()) { return false; }
    uint32_t parts[3]{};
    int count = 0;
    while (i < name.size() && count < 3) {
        if (name[i] < L'0' || name[i] > L'9') { return false; }
        uint64_t val = 0;
        while (i < name.size() && name[i] >= L'0' && name[i] <= L'9') {
            val = val * 10 + static_cast<uint64_t>(name[i] - L'0');
            if (val > 999999ULL) { return false; }
            ++i;
        }
        parts[count++] = static_cast<uint32_t>(val);
        if (i < name.size()) {
            if (name[i] != L'.') { return false; }
            ++i;
            if (i >= name.size()) { return false; }
        }
    }
    if (i != name.size() || count == 0) { return false; }
    maj = parts[0];
    min = parts[1];
    pat = parts[2];
    return true;
}

inline bool has_required_cuda12_dlls_win32(const std::wstring & dir) {
    return dir_contains_file_win32(dir, L"cudart64_12.dll") &&
           dir_contains_file_win32(dir, L"cublas64_12.dll") &&
           dir_contains_file_win32(dir, L"cublasLt64_12.dll");
}

// Discover a CUDA 12.x bin directory that actually contains cudart64_12.dll,
// cublas64_12.dll, and cublasLt64_12.dll (never trusts CUDA_PATH blindly or
// selects CUDA 13.x when both coexist).
inline std::wstring find_cuda12_bin_dir_win32(
    const wchar_t * cuda_root_override = nullptr,
    const wchar_t * cuda_path_override = nullptr,
    const wchar_t * path_override = nullptr) {
    const wchar_t * env_cuda = cuda_path_override ? cuda_path_override : _wgetenv(L"CUDA_PATH");
    if (env_cuda && env_cuda[0] != L'\0') {
        std::wstring cand(env_cuda);
        if (cand.back() != L'\\' && cand.back() != L'/') { cand.push_back(L'\\'); }
        cand += L"bin";
        if (has_required_cuda12_dlls_win32(cand)) { return cand; }
    }
    const wchar_t * env_path = path_override ? path_override : _wgetenv(L"PATH");
    if (env_path && env_path[0] != L'\0') {
        std::wstring all(env_path);
        size_t start = 0;
        while (start <= all.size()) {
            const size_t sep = all.find(L';', start);
            std::wstring seg = (sep == std::wstring::npos)
                ? all.substr(start)
                : all.substr(start, sep - start);
            if (!seg.empty() && has_required_cuda12_dlls_win32(seg)) { return seg; }
            if (sep == std::wstring::npos) { break; }
            start = sep + 1;
        }
    }
    const std::wstring root = cuda_root_override
        ? std::wstring(cuda_root_override)
        : std::wstring(L"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA");
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW((root + L"\\v12.*").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        struct VerCand {
            uint32_t maj, min, pat;
            std::wstring bin;
        };
        std::vector<VerCand> matches;
        do {
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) { continue; }
            uint32_t maj = 0, min = 0, pat = 0;
            if (!parse_cuda_version_win32(fd.cFileName, maj, min, pat) || maj != 12) { continue; }
            std::wstring cand = root + L"\\" + fd.cFileName + L"\\bin";
            if (has_required_cuda12_dlls_win32(cand)) {
                matches.push_back({maj, min, pat, std::move(cand)});
            }
        } while (FindNextFileW(h, &fd) != 0);
        FindClose(h);
        if (!matches.empty()) {
            std::sort(matches.begin(), matches.end(), [](const VerCand & a, const VerCand & b) {
                if (a.maj != b.maj) return a.maj > b.maj;
                if (a.min != b.min) return a.min > b.min;
                return a.pat > b.pat;
            });
            return matches.front().bin;
        }
    }
    return {};
}

// Permanent, 8.3-independent Unicode DLL backend loader for Windows:
// bypasses GGML's narrow ANSI std::filesystem::path conversion by enumerating
// via FindFirstFileW, registering the CUDA 12.x bin dir via AddDllDirectory,
// and loading via LoadLibraryExW + ggml_backend_register.
inline void load_ggml_backend_dll_win32(const std::wstring & full_path) {
    using init_fn = ggml_backend_reg_t (*)(void);
    using score_fn = int (*)(void);

    // Canonicalize path and reject empty or relative paths.
    if (full_path.empty()) { return; }
    wchar_t canon[32768]{};
    const DWORD canon_len = GetFullPathNameW(full_path.c_str(), 32768, canon, nullptr);
    if (canon_len == 0 || canon_len >= 32768) { return; }
    const std::wstring key(canon, canon_len);
    const size_t slash = key.find_last_of(L"\\/");
    const std::wstring fname = (slash == std::wstring::npos) ? key : key.substr(slash + 1);

    // Track loaded paths, registered DLL directories, HMODULEs, and AddDllDirectory
    // cookies for process lifetime (prevents double init / duplicate cookies / premature unload).
    static std::mutex s_mod_mu;
    static std::vector<std::wstring> s_loaded_paths;
    static std::vector<std::wstring> s_registered_dirs;
    static std::vector<HMODULE> s_loaded_mods;
    static std::vector<DLL_DIRECTORY_COOKIE> s_dll_dir_cookies;
    static bool s_cuda_dir_registered = false;
    auto register_dir_once = [&](const std::wstring & dir) -> bool {
        if (dir.empty()) { return false; }
        std::lock_guard<std::mutex> lk(s_mod_mu);
        for (const auto & d : s_registered_dirs) {
            if (_wcsicmp(d.c_str(), dir.c_str()) == 0) { return true; }
        }
        DLL_DIRECTORY_COOKIE cookie = AddDllDirectory(dir.c_str());
        if (!cookie) { return false; }
        s_registered_dirs.push_back(dir);
        s_dll_dir_cookies.push_back(cookie);
        return true;
    };
    {
        std::lock_guard<std::mutex> lk(s_mod_mu);
        for (const auto & p : s_loaded_paths) {
            if (_wcsicmp(p.c_str(), key.c_str()) == 0) { return; }
        }
    }

    const bool is_cuda = (_wcsicmp(fname.c_str(), L"ggml-cuda.dll") == 0);
    if (is_cuda) {
        bool need_cuda_dir = false;
        {
            std::lock_guard<std::mutex> lk(s_mod_mu);
            need_cuda_dir = !s_cuda_dir_registered;
        }
        if (need_cuda_dir) {
            const std::wstring cuda_bin = find_cuda12_bin_dir_win32();
            if (!cuda_bin.empty() && register_dir_once(cuda_bin)) {
                std::lock_guard<std::mutex> lk(s_mod_mu);
                s_cuda_dir_registered = true;
            }
        }
    }

    // Also register the DLL's own directory once so sibling ggml-base.dll resolves deterministically.
    if (slash != std::wstring::npos && slash > 0) {
        (void) register_dir_once(key.substr(0, slash));
    }

    HMODULE mod = LoadLibraryExW(
        key.c_str(),
        nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!mod) {
        const DWORD err = GetLastError();
        if (is_cuda) {
            std::fprintf(
                stderr,
                "zwaan: failed to load CUDA backend '%s' (Win32 error %lu: %s). "
                "Verify CUDA 12.x runtime DLLs (cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll) "
                "and Visual C++ Redistributable (vcruntime140.dll, msvcp140.dll) are installed.\n",
                platform::wide_to_utf8(key).c_str(),
                static_cast<unsigned long>(err),
                platform::last_error_string(err).c_str());
        } else {
            std::fprintf(
                stderr,
                "zwaan: failed to load backend '%s' (Win32 error %lu: %s).\n",
                platform::wide_to_utf8(key).c_str(),
                static_cast<unsigned long>(err),
                platform::last_error_string(err).c_str());
        }
        return;
    }
    if (auto * score = reinterpret_cast<score_fn>(GetProcAddress(mod, "ggml_backend_score"))) {
        if (score() == 0) {
            FreeLibrary(mod);
            return;
        }
    }
    auto * init = reinterpret_cast<init_fn>(GetProcAddress(mod, "ggml_backend_init"));
    if (!init) {
        FreeLibrary(mod);
        return;
    }
    ggml_backend_reg_t reg = init();
    if (!reg) {
        FreeLibrary(mod);
        return;
    }
    const char * name = ggml_backend_reg_name(reg);
    if (!name || ggml_backend_reg_by_name(name)) {
        FreeLibrary(mod);
        return;
    }
    ggml_backend_register(reg);
    {
        std::lock_guard<std::mutex> lk(s_mod_mu);
        s_loaded_paths.push_back(key);
        s_loaded_mods.push_back(mod);
    }
}

inline void load_ggml_backends_dir_win32(
        const std::string &              utf8_dir,
        bool                             skip_metal,
        std::unordered_set<std::string> & seen_keys) {
    const std::wstring wdir = platform::utf8_to_wide(utf8_dir);
    if (wdir.empty()) { return; }
    std::wstring pattern = wdir;
    if (pattern.back() != L'\\' && pattern.back() != L'/') {
        pattern.push_back(L'\\');
    }
    const std::wstring base = pattern;
    pattern += L"ggml-*.dll";
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW(pattern.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) { return; }
    std::vector<std::string> entries;
    do {
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) { continue; }
        entries.push_back(platform::wide_to_utf8(fd.cFileName));
    } while (FindNextFileW(h, &fd) != 0);
    FindClose(h);
    for (const std::string & fname : zwaan_select_ggml_backend_plugins(entries, true, skip_metal, seen_keys)) {
        load_ggml_backend_dll_win32(base + platform::utf8_to_wide(fname));
    }
}
#else
inline std::string canonical_path_posix(const std::string & path) {
    if (path.empty()) { return {}; }
    char * resolved = ::realpath(path.c_str(), nullptr);
    if (!resolved) { return {}; }
    std::string out(resolved);
    std::free(resolved);
    return out;
}
#endif

inline void ensure_ggml_backends_loaded() {
    static std::once_flag once;
    std::call_once(once, []() {
        const char * disable_metal_env = std::getenv("ZWAAN_DISABLE_METAL");
        const bool skip_metal = (disable_metal_env && std::strcmp(disable_metal_env, "1") == 0);
        std::unordered_set<std::string> visited_dirs;
        std::unordered_set<std::string> visited_canonical_paths;
        std::unordered_set<std::string> visited_plugin_keys;
        auto try_load_dir = [&](const std::string & raw_dir) {
            if (raw_dir.empty()) { return; }
#if defined(_WIN32)
            load_ggml_backends_dir_win32(raw_dir, skip_metal, visited_plugin_keys);
#else
            const std::string canon_dir = canonical_path_posix(raw_dir);
            if (canon_dir.empty() || !visited_dirs.insert(canon_dir).second) { return; }
#if defined(__APPLE__)
            // On macOS, honor ZWAAN_DISABLE_METAL=1 so CPU-only operation never touches Metal.framework.
            // Filter strictly to legitimate unversioned GGML backend plugins so libggml-base*.dylib
            // (which triggers GGML_ASSERT when dereferenced as regular files) is never passed to dlopen.
            if (skip_metal) {
                DIR * dp = opendir(canon_dir.c_str());
                if (!dp) { return; }
                std::vector<std::string> entries;
                while (struct dirent * ent = readdir(dp)) {
                    entries.emplace_back(ent->d_name);
                }
                closedir(dp);
                std::sort(entries.begin(), entries.end());
                for (const std::string & name : entries) {
                    const std::string key = zwaan_ggml_backend_plugin_key(name, false, true);
                    if (key.empty()) { continue; }
                    const std::string full = canon_dir + "/" + name;
                    const std::string canon_file = canonical_path_posix(full);
                    if (canon_file.empty() || !visited_canonical_paths.insert(canon_file).second) {
                        continue;
                    }
                    if (!visited_plugin_keys.insert(key).second) { continue; }
                    ggml_backend_load(canon_file.c_str());
                }
            } else {
                ggml_backend_load_all_from_path(canon_dir.c_str());
            }
#else
            (void) skip_metal;
            ggml_backend_load_all_from_path(canon_dir.c_str());
#endif
#endif
        };
        if (const char * env_dir = std::getenv("ZWAAN_BACKEND_DIR"); env_dir && env_dir[0] != '\0') {
            std::string dirs(env_dir);
            size_t start = 0;
            while (start <= dirs.size()) {
                const size_t sep = dirs.find(platform::kPathListSep, start);
                const std::string item = (sep == std::string::npos)
                    ? dirs.substr(start)
                    : dirs.substr(start, sep - start);
                try_load_dir(item);
                if (sep == std::string::npos) break;
                start = sep + 1;
            }
        }
        const std::string dir = platform::module_dir_from_address(
            reinterpret_cast<const void *>(&ensure_ggml_backends_loaded));
        if (!dir.empty()) {
            try_load_dir(dir);
#if defined(_WIN32)
            const std::string cuda_plugin = dir + "\\..\\..\\zwaan_cuda\\_lib\\ggml-cuda.dll";
            if (platform::path_exists_utf8(cuda_plugin) && !ggml_backend_reg_by_name("CUDA")) {
                load_ggml_backend_dll_win32(platform::utf8_to_wide(cuda_plugin));
            }
#elif defined(__APPLE__)
            if (!skip_metal && !ggml_backend_reg_by_name("Metal")) {
                for (const char * rel : { "/../../zwaan_metal/_lib/libggml-metal.so",
                                          "/../../zwaan_metal/_lib/libggml-metal.dylib" }) {
                    const std::string metal_plugin = dir + rel;
                    const std::string canon_file = canonical_path_posix(metal_plugin);
                    if (!canon_file.empty() && visited_canonical_paths.insert(canon_file).second &&
                        visited_plugin_keys.insert("metal").second) {
                        ggml_backend_load(canon_file.c_str());
                        break;
                    }
                }
            }
#else
            const std::string cuda_plugin = dir + "/../../zwaan_cuda/_lib/libggml-cuda.so";
            if (!ggml_backend_reg_by_name("CUDA")) {
                const std::string canon_file = canonical_path_posix(cuda_plugin);
                if (!canon_file.empty() && visited_canonical_paths.insert(canon_file).second &&
                    visited_plugin_keys.insert("cuda").second) {
                    ggml_backend_load(canon_file.c_str());
                }
            }
#endif
        }
        if (ggml_backend_reg_count() == 0) {
#if !defined(_WIN32)
            if (!skip_metal) {
                ggml_backend_load_all();
            }
#endif
        }
    });
}

enum class AttentionDispatch : uint8_t {
    Auto       = 0,
    FlashAttn  = 1,
    Standard   = 2,
};

struct Qwen2ContextConfig {
    int32_t           n_ctx             = 2048;
    int32_t           n_ubatch          = 512;
    int32_t           n_seq_max         = 1;
    int32_t           n_threads         = 4;
    int32_t           n_threads_batch   = 4;
    ggml_type         kv_type_k         = GGML_TYPE_F16;
    ggml_type         kv_type_v         = GGML_TYPE_F16;
    bool              kv_offload        = true;
    AttentionDispatch attn_dispatch     = AttentionDispatch::Auto;
    uint64_t          pool_budget_bytes = 0; // 0 = unlimited (governed by live VRAM admission)
    // Opt-in Z2 heterogeneous paged KV cache (contiguous NativeKvCache remains default oracle).
    bool              paged_kv           = false;
    uint32_t          paged_block_size   = 16;
    uint32_t          paged_gpu_blocks   = 0; // 0 = auto from n_ctx when GPU active
    uint32_t          paged_host_blocks  = 0; // 0 = auto from n_ctx (host tier)
    bool              paged_prefix_cache = true;
    bool              paged_pinned_host  = true;
    bool              paged_checksums    = false;
    uint32_t          paged_max_cached_blocks = 0;
    std::string       model_sha256;
    std::string       model_revision;
    std::string       adapter_id;
    // Z4.2 hybrid recurrent/conv state transaction & checkpoint options.
    bool              enable_recurrent_tx_backups    = true;
    uint64_t          recurrent_max_checkpoint_bytes = 256ULL << 20;
    uint32_t          recurrent_max_checkpoints      = 16;
    // Z4.3 native layer-major MoE streaming options.
    MoEPlacementPolicy moe_policy                    = MoEPlacementPolicy::Default;
    uint64_t          moe_vram_stage_budget_bytes    = 0;
    uint64_t          moe_host_pin_budget_bytes      = 0;
    uint32_t          moe_ring_slots                 = 2;
    bool              moe_async_prefetch             = true;
    bool              moe_enforce_swap_guard         = true;
    uint64_t          vram_reserve_bytes             = 256ULL << 20;
    // Z6.1 Phase A opt-in instrumentation (zero overhead / zero graph change when false).
    bool              enable_routing_trace           = false;
    uint32_t          routing_ring_capacity          = kRoutingRingDefaultCap;
    bool              enable_phase_timers            = false;
    // Z6.1 Phase B.1 adaptive op_offload mode (Auto uses live cost model when CPU MoE experts exist).
    OpOffloadMode     op_offload_mode                = OpOffloadMode::Auto;
    // Z6.2 expert residency cache (off by default; validated in docs/development/z6.2-expert-residency.md).
    ExpertCacheConfig expert_cache{};
};

enum class ExecStatus : int32_t {
    Ok              = 0,
    InvalidArgument = 1,
    Unsupported     = 2,
    OutOfMemory     = 3,
    ContextOverflow = 4,
    Cancelled       = 5,
    ContextInvalid  = 6,
    InternalError   = 7,
};

struct ExecResult {
    ExecStatus  status = ExecStatus::Ok;
    std::string error;

    bool ok() const { return status == ExecStatus::Ok; }
    explicit operator bool() const { return ok(); }
};

struct RunnerStats {
    uint64_t eval_prefill_calls    = 0;
    uint64_t eval_decode_calls     = 0;
    uint64_t tokens_prefilled      = 0;
    uint64_t tokens_decoded        = 0;
    uint64_t graph_builds          = 0;
    uint64_t graph_allocs          = 0;
    uint64_t graph_reuses          = 0;
    uint64_t graph_bucket_wraparounds = 0;
    uint32_t graph_bucket_count    = 0;
    uint64_t sync_calls            = 0;
    uint64_t last_graph_build_us   = 0;
    uint64_t last_graph_alloc_us   = 0;
    uint64_t last_compute_us       = 0;
    uint64_t last_logits_d2h_us    = 0;
    uint64_t last_cancel_us        = 0;
    uint64_t compute_workspace_gpu = 0;
    uint64_t compute_workspace_cpu = 0;
    uint64_t kv_cache_bytes        = 0;
    uint64_t recurrent_bytes_total = 0;
    uint64_t recurrent_bytes_seq   = 0;
    int32_t  last_sched_splits     = 0;
    uint32_t last_n_outputs        = 0;
    bool     using_flash_attn      = false;
    bool     using_pinned_host     = false;
    bool     using_gpu_argmax      = false;
    bool     context_invalid       = false;
    // Z6.1 Phase A.1 routing ring stats (zero when disabled).
    uint64_t routing_ring_pushed    = 0;
    uint64_t routing_ring_dropped   = 0;
    uint64_t routing_ring_bytes     = 0;
    // Z6.1 Phase A.3 cumulative opt-in per-phase execution timers (microseconds).
    uint64_t phase_host_prep_us       = 0;
    uint64_t phase_graph_build_us     = 0;
    uint64_t phase_graph_alloc_us     = 0;
    uint64_t phase_compute_sync_us    = 0;
    uint64_t phase_logits_d2h_us      = 0;
    uint64_t phase_routing_capture_us = 0;
    uint64_t phase_eval_count         = 0;
    // Z6.1 Phase B.1 adaptive op_offload observability.
    bool     last_op_offload_enabled  = true;
    bool     last_prefill_op_offload_enabled = true;
    uint32_t op_offload_switches      = 0;
    const char * last_op_offload_reason = "init";
    const char * last_prefill_op_offload_reason = "init";
    double   hw_pcie_h2d_gbs          = 0.0;
    double   hw_ddr_bw_gbs            = 0.0;
    double   hw_cpu_moe_gflops        = 0.0;
    double   hw_gpu_moe_gflops        = 0.0;
    double   hw_pcie_h2d_rel_iqr      = 0.0;
    double   hw_cpu_moe_rel_iqr       = 0.0;
    double   hw_gpu_moe_rel_iqr       = 0.0;
    double   hw_probe_ms              = 0.0;
    uint32_t hw_probe_samples_cpu     = 0;
    // Z6.1 Phase B.2 hardware-aware thread selection observability.
    int32_t  resolved_n_threads       = 0;
    int32_t  resolved_n_threads_batch = 0;
    int32_t  hw_cpu_phys_cores        = 0;
    int32_t  hw_cpu_logical_cores     = 0;
    int32_t  hw_ddr_opt_threads       = 0;
    double   hw_cpu_temp_c            = -1.0;
    const char * thread_policy_reason = "explicit";
};

// Lightweight RAII pinned host buffer backed by ggml_backend_dev_host_buffer_type (CUDA_Host etc.)
// with transparent fallback to pageable std::vector<uint8_t> on CPU-only backends.
class PinnedHostBuf {
public:
    PinnedHostBuf() = default;
    ~PinnedHostBuf() { release(); }

    PinnedHostBuf(const PinnedHostBuf &) = delete;
    PinnedHostBuf & operator=(const PinnedHostBuf &) = delete;

    void set_host_buft(ggml_backend_buffer_type_t buft) { host_buft_ = buft; }

    bool ensure_bytes(size_t nbytes) {
        if (nbytes <= cap_) { return true; }
        release();
        if (nbytes == 0) { return true; }
        if (nbytes > std::numeric_limits<size_t>::max() - 4095u) { return false; }
        // Round up to 4 KiB pages for clean pinned allocation.
        const size_t alloc_sz = ((nbytes + 4095u) / 4096u) * 4096u;
        if (host_buft_) {
            buf_ = ggml_backend_buft_alloc_buffer(host_buft_, alloc_sz);
            if (buf_) {
                ptr_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf_));
                cap_ = alloc_sz;
                pinned_ = true;
                return true;
            }
        }
        fallback_.resize(alloc_sz);
        ptr_ = fallback_.data();
        cap_ = alloc_sz;
        pinned_ = false;
        return true;
    }

    void release() {
        if (buf_) {
            ggml_backend_buffer_free(buf_);
            buf_ = nullptr;
        }
        fallback_.clear();
        fallback_.shrink_to_fit();
        ptr_ = nullptr;
        cap_ = 0;
        pinned_ = false;
    }

    uint8_t * data() { return ptr_; }
    const uint8_t * data() const { return ptr_; }
    template <typename T> T * as() { return reinterpret_cast<T *>(ptr_); }
    template <typename T> const T * as() const { return reinterpret_cast<const T *>(ptr_); }
    size_t capacity() const { return cap_; }
    bool is_pinned() const { return pinned_; }

private:
    ggml_backend_buffer_type_t host_buft_ = nullptr;
    ggml_backend_buffer_t      buf_       = nullptr;
    std::vector<uint8_t>       fallback_;
    uint8_t *                  ptr_       = nullptr;
    size_t                     cap_       = 0;
    bool                       pinned_    = false;
};

using NodeObserverFn = std::function<void(const std::string & name, const ggml_tensor * t)>;
using NodeFilterFn   = std::function<bool(const std::string & name)>;
using NativeAbortCallbackFn = bool (*)(void * user_data);

// Thread-ownership contract:
//   - At most ONE thread may execute eval_*/reset at a time. Sequential thread migration
//     (Thread A completes -> Thread B resumes) is supported; concurrent overlapping eval/reset
//     calls fail closed and increment owner_violations().
//   - Cross-thread cancel(), reset_cancel(), set_abort_callback(), is_invalid(), stats() remain allowed.
class Qwen2Runner {
public:
    Qwen2Runner() = default;
    ~Qwen2Runner();

    Qwen2Runner(const Qwen2Runner &) = delete;
    Qwen2Runner & operator=(const Qwen2Runner &) = delete;

    static ExecResult create(
        const NativeWeightModel &      model,
        const Qwen2ContextConfig &     cfg,
        std::unique_ptr<Qwen2Runner> & out_runner);

    ExecResult eval_tokens(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        bool            compute_last_logits);

    ExecResult eval_seq_tokens(
        int32_t         seq_id,
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        bool            compute_last_logits);

    ExecResult eval_tokens_masked(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        const uint8_t * logits_mask);

    ExecResult eval_batch(
        const int32_t * tokens,
        const int32_t * positions,
        const int32_t * seq_ids,
        const uint8_t * logits_mask,
        size_t          n_tokens);

    const float * logits_data(int32_t output_index = -1) const;
    int32_t       n_outputs() const { return n_outputs_; }
    int32_t       vocab_size() const { return static_cast<int32_t>(model_->arch().n_vocab); }
    uint64_t      logits_generation() const { return logits_generation_; }

    ExecResult sample_greedy(int32_t output_index, int32_t & out_token) const;
    ExecResult sample_next(
        int32_t                output_index,
        const SamplingConfig & cfg,
        const int32_t *        recent_tokens,
        size_t                 n_recent_tokens,
        int32_t &              out_token) const;

    bool       is_invalid() const { return invalidated_.load(std::memory_order_acquire); }
    ExecResult reset();
    ExecResult kv_rollback(int32_t pos_min, int32_t pos_max);
    ExecResult kv_rollback_seq(int32_t seq_id, int32_t pos_min, int32_t pos_max);
    int32_t    kv_pos_max(int32_t seq_id = 0) const {
        return cfg_.paged_kv ? pkv_.seq_pos_max(seq_id) : kv_.seq_pos_max(seq_id);
    }
    int32_t    kv_n_used() const;
    bool       is_seq_active(int32_t seq_id) const {
        return cfg_.paged_kv ? pkv_.is_seq_active(seq_id) : kv_.is_seq_active(seq_id);
    }
    int32_t    seq_n_used(int32_t seq_id) const {
        return cfg_.paged_kv ? pkv_.seq_n_used(seq_id) : kv_.seq_n_used(seq_id);
    }

    ExecResult seq_create(int32_t requested_seq_id, int32_t & out_seq_id);
    ExecResult seq_destroy(int32_t seq_id);
    ExecResult seq_reset(int32_t seq_id);
    ExecResult seq_set_seed(int32_t seq_id, uint32_t seed);
    ExecResult seq_fork_prefix(int32_t src_seq_id, int32_t dst_seq_id, int32_t prefix_len, int32_t & out_reused_tokens);
    ExecResult seq_set_isolation_domain(int32_t seq_id, const std::string & domain);
    ExecResult seq_seal_prefix(int32_t seq_id, int32_t prefix_len);
    ExecResult seq_attach_prefix(int32_t seq_id, const std::vector<int32_t> & tokens, int32_t & out_reused_tokens);
    ExecResult kv_migrate_seq(int32_t seq_id, KvTier dst_tier, bool async_transfer = false);

    void cancel();
    void reset_cancel();
    void set_abort_callback(NativeAbortCallbackFn cb, void * user_data);
    void set_node_observer(NodeObserverFn observer, NodeFilterFn filter = {});
    void set_routing_trace_enabled(bool enabled);
    bool routing_trace_enabled() const { return routing_trace_enabled_; }
    size_t drain_routing_ring(std::vector<RoutingRingEntry> & out);
    size_t snapshot_routing_ring(std::vector<RoutingRingEntry> & out) const;
    void clear_routing_ring();
    bool write_routing_trace_argetrc_v1(
        const std::string & path,
        const std::string & model_fingerprint,
        uint32_t            flags = 0) const;
    void reset_phase_timers();

    bool                       uses_paged_kv() const { return cfg_.paged_kv; }
    bool                       has_recurrent_state() const { return is_hybrid_; }
    bool                       qsa_active() const { return qsa_active_; }
    bool                       qsa_uses_f16_mask() const { return qsa_active_ && use_flash_attn_ && qsa_use_li_op_; }
    NativeMoEStreamer *        moe_streamer() { return moe_streamer_.get(); }
    const NativeMoEStreamer *  moe_streamer() const { return moe_streamer_.get(); }
    ExpertCache *              expert_cache() { return expert_cache_.get(); }
    const ExpertCache *        expert_cache() const { return expert_cache_.get(); }
    MoESplitDecodeExecutor *   split_executor() { return split_exec_.get(); }
    const MoESplitDecodeExecutor * split_executor() const { return split_exec_.get(); }
    uint64_t                   owner_violations() const { return decode_owner_.violations(); }
    NativeMemoryEstimate       memory_estimate() const;
    const NativeKvCache &      kv_cache() const { return kv_; }
    const PagedKvCache &       paged_kv_cache() const { return pkv_; }
    PagedKvCache &             paged_kv_cache() { return pkv_; }
    const RecurrentStateStore & recurrent_state() const { return recr_; }
    RecurrentStateStore &       recurrent_state() { return recr_; }
    const StateCompatDescriptor & state_compat() const { return compat_desc_; }
    const ZwaanBufferPool &    buffer_pool() const { return pool_; }
    const Qwen2ContextConfig & config() const { return cfg_; }
    RunnerStats                stats() const;

private:
    struct GraphHandles {
        ggml_context * gctx          = nullptr;
        ggml_cgraph *  gf            = nullptr;
        ggml_tensor *  inp_tokens    = nullptr;
        ggml_tensor *  inp_embd      = nullptr; // used when host_embd == true (zero CPU split!)
        ggml_tensor *  inp_pos       = nullptr;
        ggml_tensor *  inp_kv_idxs   = nullptr;
        ggml_tensor *  inp_mask      = nullptr;
        ggml_tensor *  inp_mask_swa  = nullptr;
        ggml_tensor *  inp_out_id    = nullptr;
        ggml_tensor *  inp_rs_read   = nullptr; // [n_seqs] I32 for recurrent get_rows
        ggml_tensor *  inp_rs_write  = nullptr; // [n_seqs] I64 for recurrent set_rows
        ggml_tensor *  inp_ple_rows  = nullptr; // [ple_n_heads * n_tokens] I32
        qsa::QsaGraphInputs qsa{};
        ggml_tensor *  logits        = nullptr;
        ggml_tensor *  argmax        = nullptr; // GPU greedy argmax [1] I32
        ggml_tensor *  logits_sum    = nullptr; // GPU finite guard [1] F32 (catches NaN/Inf)
        struct TopkNodeRef {
            uint16_t      layer = 0;
            ggml_tensor * node  = nullptr;
        };
        std::vector<TopkNodeRef> topk_nodes;
        int32_t        n_tokens      = 0;
        int32_t        n_seq_tokens  = 0;
        int32_t        n_seqs        = 0;
        int32_t        n_kv          = 0;
        int32_t        n_outputs     = 0;
        bool           host_embd     = false;
        bool           gpu_argmax    = false;
        bool           valid         = false;
    };

    void invalidate_cached_graph();
    void release_last_temp_graph();
    void release_split_exec_buffers();
    void enforce_expert_cache_vram_reserve();
    void ensure_host_logits() const;
    bool resolve_attention_dispatch(std::string & err_out);
    bool can_use_host_embd(bool need_eval_cb) const;
    bool dequant_tokens_to_host(const int32_t * tokens, int32_t n_tokens, float * dst) const;
    bool build_graph(
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        bool                         use_host_embd,
        bool                         use_gpu_argmax,
        GraphHandles &               out_h,
        int32_t                      n_seqs = 1,
        const qsa::QsaKpoolPlan *    qsa_plan = nullptr);
    void pin_graph_inputs_to_gpu(const GraphHandles & gh);
    ExecResult eval_ubatch(
        const int32_t *              tokens,
        const int32_t *              positions,
        const int32_t *              seq_ids,
        int32_t                      n_tokens,
        const std::vector<int32_t> & out_ids,
        int32_t                      n_seqs = 1,
        const int32_t *              rs_slots = nullptr,
        bool                         skip_tx_backups = false);
    ExecResult eval_ubatch_layer_major(
        const int32_t *              tokens,
        const int32_t *              positions,
        const int32_t *              seq_ids,
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        int32_t                      n_seqs,
        const int32_t *              rs_slots,
        const qsa::QsaKpoolPlan *    qsa_plan);
    void collect_qsa_seq_cells(
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        int32_t                      n_tokens,
        std::vector<std::vector<std::pair<int32_t, int32_t>>> & out_cells) const;
    void set_cpu_threads(int32_t n_threads);
    bool recreate_sched(bool op_offload);
    bool check_aborted() const;
    KvTier active_exec_tier() const { return cfg_.paged_kv ? pkv_.default_exec_tier() : (kv_.on_gpu() ? KvTier::Gpu : KvTier::Host); }
    ggml_tensor * kv_k_rot() const { return cfg_.paged_kv ? pkv_.k_rot() : kv_.k_rot(); }
    ggml_tensor * kv_v_rot() const { return cfg_.paged_kv ? pkv_.v_rot() : kv_.v_rot(); }
    ggml_tensor * kv_k_layer(int32_t il) const { return cfg_.paged_kv ? pkv_.k_layer(il, pkv_.default_exec_tier()) : kv_.k_layer(il); }
    ggml_tensor * kv_v_layer(int32_t il) const { return cfg_.paged_kv ? pkv_.v_layer(il, pkv_.default_exec_tier()) : kv_.v_layer(il); }
    ggml_tensor * kv_build_k_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const {
        return cfg_.paged_kv ? pkv_.build_k_read_view(ctx, il, pkv_.default_exec_tier(), n_kv) : kv_.build_k_read_view(ctx, il, n_kv);
    }
    ggml_tensor * kv_build_v_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const {
        return cfg_.paged_kv ? pkv_.build_v_read_view(ctx, il, pkv_.default_exec_tier(), n_kv) : kv_.build_v_read_view(ctx, il, n_kv);
    }
    int32_t kv_tier_row_capacity() const {
        return cfg_.paged_kv ? pkv_.tier_slot_capacity(pkv_.default_exec_tier()) : kv_.kv_size_padded();
    }

    static bool ggml_abort_trampoline(void * data);
    static bool ggml_eval_observe_trampoline(ggml_tensor * t, bool ask, void * user_data);

    const NativeWeightModel * model_           = nullptr;
    Qwen2ContextConfig        cfg_{};
    bool                      use_flash_attn_  = true;
    bool                      host_embd_cap_   = false;
    bool                      gpu_argmax_cap_  = false;

    ggml_backend_t            gpu_backend_     = nullptr;
    ggml_backend_t            cpu_backend_     = nullptr;
    ggml_backend_sched_t      sched_           = nullptr;
    ggml_backend_set_n_threads_t set_n_threads_fn_ = nullptr;
    ggml_backend_set_abort_callback_t cpu_abort_fn_ = nullptr;
    ggml_backend_set_abort_callback_t gpu_abort_fn_ = nullptr;

    ZwaanBufferPool           pool_;
    NativeKvCache             kv_;
    PagedKvCache              pkv_;
    RecurrentStateStore       recr_;
    StateCompatDescriptor     compat_desc_{};
    bool                      is_hybrid_       = false;
    bool                      has_global_attn_ = true;
    bool                      qsa_active_      = false;
    bool                      qsa_use_li_op_   = false;
    bool                      qsa_use_topk_mask_op_ = false;
    bool                      qsa_dirty_       = false;
    std::unique_ptr<NativeMoEStreamer>      moe_streamer_;
    std::unique_ptr<ExpertCache>            expert_cache_;
    std::unique_ptr<MoESplitDecodeExecutor> split_exec_;
    uint64_t                                split_step_id_ = 1;
    uint64_t                                vram_reserve_decode_step_ = 0;
    SingleThreadOwner                       decode_owner_;
    mutable std::vector<SequenceSamplerState> samplers_;
    std::vector<int32_t>      output_seq_ids_;
    std::vector<std::vector<uint32_t>> pkv_slot_cache_;
    std::vector<uint8_t>      pkv_slot_cached_;
    static constexpr size_t   kGraphBucketSlots  = 256;
    static constexpr size_t   kGraphBucketStride = 64;
    static_assert(kGraphBucketStride % alignof(std::max_align_t) == 0,
                  "graph bucket stride must preserve max_align_t alignment");
    struct GraphShapeKey {
        int32_t n_tokens       = 0;
        int32_t n_seqs         = 0;
        int32_t n_kv           = 0;
        int32_t n_out          = 0;
        int32_t qsa_n_pool     = 0;
        int32_t qsa_n_new      = 0;
        int32_t qsa_kpool      = 0;
        int32_t qsa_n_top_pool = 0;
        uint8_t flags          = 0; // bit0=host_embd, bit1=gpu_argmax, bit2=qsa_active, bit3=paged_kv, bit4=qsa_plan, bit5=qsa_f16_mask
        bool operator==(const GraphShapeKey & o) const {
            return n_tokens == o.n_tokens && n_seqs == o.n_seqs &&
                   n_kv == o.n_kv && n_out == o.n_out &&
                   qsa_n_pool == o.qsa_n_pool && qsa_n_new == o.qsa_n_new &&
                   qsa_kpool == o.qsa_kpool && qsa_n_top_pool == o.qsa_n_top_pool &&
                   flags == o.flags;
        }
    };
    struct GraphBucketSlot {
        GraphShapeKey key{};
        uint64_t      last_used_ns = 0;
    };
    size_t graph_bucket_slot(const GraphShapeKey & key);
    std::vector<GraphBucketSlot> graph_buckets_;
    uint64_t                  graph_bucket_wraparounds_ = 0;
    size_t                    graph_meta_min_bytes_ = 0;
    std::vector<uint8_t>      graph_meta_buf_;
    GraphHandles              cached_decode_{};
    GraphHandles              last_temp_gh_{};

    // Pinned host staging buffers (CUDA_Host when GPU present; pageable fallback on CPU-only).
    mutable PinnedHostBuf     pinned_logits_;
    PinnedHostBuf             pinned_embd_;
    PinnedHostBuf             pinned_tokens_;
    PinnedHostBuf             pinned_pos_;
    PinnedHostBuf             pinned_kv_idxs_;
    PinnedHostBuf             pinned_out_ids_;
    PinnedHostBuf             pinned_mask_;
    PinnedHostBuf             pinned_mask_swa_;
    PinnedHostBuf             pinned_rs_read_;
    PinnedHostBuf             pinned_rs_write_;
    PinnedHostBuf             pinned_ple_rows_;
    PinnedHostBuf             pinned_qsa_pool_cells_;
    PinnedHostBuf             pinned_qsa_pool_idxs_;
    PinnedHostBuf             pinned_qsa_pool_mask_;
    PinnedHostBuf             pinned_qsa_tail_idxs_;
    PinnedHostBuf             pinned_qsa_new_idxs_;
    PinnedHostBuf             pinned_qsa_new_rep_;
    PinnedHostBuf             pinned_qsa_new_pos_;
    PinnedHostBuf             pinned_scalars_; // [0..3]=int32 argmax, [4..7]=float logits_sum
    int32_t                   cached_mask_pos_ = -2;
    int32_t                   cached_mask_nkv_ = 0;

    // Lazy full-logits / GPU greedy argmax state (zero 608 KB D2H unless caller asks for logits!)
    mutable bool              logits_host_valid_  = false;
    ggml_tensor *             last_logits_tensor_ = nullptr;
    bool                      gpu_argmax_ready_   = false;
    int32_t                   gpu_argmax_token_   = -1;
    float                     gpu_logits_sum_     = 0.0f;

    int32_t                   n_outputs_         = 0;
    uint64_t                  logits_generation_ = 0;
    int32_t                   cur_threads_       = 0;
    bool                      last_eval_cb_      = false;
    bool                      cur_op_offload_    = true;
    size_t                    graph_nodes_cap_   = 0;
    uint64_t                  cpu_exp_bytes_     = 0;
    uint64_t                  max_cpu_exp_tensor_bytes_ = 0;
    ggml_type                 cpu_exp_type_      = GGML_TYPE_Q4_0;
    double                    cpu_exp_bpp_       = 0.5625;
    AdaptiveHardwareProfile   hw_prof_{};
    bool                      auto_threads_decode_ = false;
    int32_t                   cpu_phys_cores_      = 1;
    int32_t                   cpu_logical_cores_   = 1;
    uint32_t                  thermal_check_ctr_   = 0;
    bool                      thermal_throttled_   = false;

    std::atomic<bool>         invalidated_{false};
    std::atomic<bool>         cancel_flag_{false};
    std::atomic<bool>         eval_aborted_{false};

    mutable std::mutex        cb_mu_;
    NativeAbortCallbackFn     abort_cb_          = nullptr;
    void *                    abort_ud_          = nullptr;
    mutable std::atomic<int32_t> cb_inflight_{0};

    NodeObserverFn            node_observer_;
    NodeFilterFn              node_filter_;
    bool                      routing_trace_enabled_ = false;
    bool                      phase_timers_enabled_  = false;
    uint32_t                  routing_step_          = 0;
    RoutingRingBuffer         routing_ring_;
    std::vector<int32_t>      topk_scratch_;
    RunnerStats               stats_{};
};

} // namespace zwaan::native
