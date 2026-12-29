#pragma once
// Zwaan GGML dynamic backend plugin discovery & Windows Unicode DLL loader.
// Extracted from zwaan_qwen2_runner.h to keep headers cohesive and <850 lines.

#include "zwaan_backend.h"
#include "zwaan_platform.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
// Portable CUDA 12.x / 13.x runtime DLL layout classifier for diagnostics (Z10B-12 / Z10B-25).
enum class CudaToolkitDllKind : uint8_t {
    None = 0,
    Cuda12Only,
    Cuda13Only,
    SideBySide12And13,
    Incomplete,
};

struct CudaDllDiagnostic {
    CudaToolkitDllKind kind          = CudaToolkitDllKind::None;
    bool               has_cudart_12 = false;
    bool               has_cublas_12 = false;
    bool               has_lt_12     = false;
    bool               has_cudart_13 = false;
    bool               has_cublas_13 = false;
    bool               has_lt_13     = false;
    std::string        guidance;
};

inline CudaDllDiagnostic diagnose_cuda_dll_entries(const std::vector<std::string> & filenames) {
    CudaDllDiagnostic d{};
    auto eq_ci = [](const std::string & a, const char * b) -> bool {
        size_t i = 0;
        for (; i < a.size() && b[i] != '\0'; ++i) {
            char ca = a[i];
            if (ca >= 'A' && ca <= 'Z') { ca = static_cast<char>(ca - 'A' + 'a'); }
            char cb = b[i];
            if (cb >= 'A' && cb <= 'Z') { cb = static_cast<char>(cb - 'A' + 'a'); }
            if (ca != cb) { return false; }
        }
        return i == a.size() && b[i] == '\0';
    };
    for (const auto & fn : filenames) {
        if (eq_ci(fn, "cudart64_12.dll"))   { d.has_cudart_12 = true; }
        if (eq_ci(fn, "cublas64_12.dll"))   { d.has_cublas_12 = true; }
        if (eq_ci(fn, "cublaslt64_12.dll")) { d.has_lt_12     = true; }
        if (eq_ci(fn, "cudart64_13.dll"))   { d.has_cudart_13 = true; }
        if (eq_ci(fn, "cublas64_13.dll"))   { d.has_cublas_13 = true; }
        if (eq_ci(fn, "cublaslt64_13.dll")) { d.has_lt_13     = true; }
    }
    const bool full_12 = d.has_cudart_12 && d.has_cublas_12 && d.has_lt_12;
    const bool full_13 = d.has_cudart_13 && d.has_cublas_13 && d.has_lt_13;
    const bool any_12  = d.has_cudart_12 || d.has_cublas_12 || d.has_lt_12;
    const bool any_13  = d.has_cudart_13 || d.has_cublas_13 || d.has_lt_13;
    if (full_12 && full_13) {
        d.kind = CudaToolkitDllKind::SideBySide12And13;
        d.guidance = "CUDA 12.x and 13.x DLLs detected side-by-side; ggml-cuda.dll binds strictly to the major version it was built against (never mix *_12.dll and *_13.dll).";
    } else if (full_12) {
        d.kind = CudaToolkitDllKind::Cuda12Only;
        d.guidance = "Complete CUDA 12.x runtime DLL set found (cudart64_12, cublas64_12, cublasLt64_12).";
    } else if (full_13) {
        d.kind = CudaToolkitDllKind::Cuda13Only;
        d.guidance = "Only CUDA 13.x runtime DLLs found (cudart64_13, cublas64_13, cublasLt64_13). If ggml-cuda.dll targets CUDA 12.x, install CUDA 12.x runtime side-by-side (bin) or use a CUDA 13.x-built plugin (bin\\x64).";
    } else if (any_12 || any_13) {
        d.kind = CudaToolkitDllKind::Incomplete;
        d.guidance = "Incomplete CUDA runtime DLL set detected; verify cudart64_{12,13}.dll, cublas64_{12,13}.dll, and cublasLt64_{12,13}.dll are all present in the matching toolkit bin/bin\\x64 folder.";
    } else {
        d.kind = CudaToolkitDllKind::None;
        d.guidance = "No CUDA 12.x/13.x runtime DLLs detected on search paths; install CUDA Toolkit (12.x bin or 13.x bin\\x64) matching ggml-cuda.dll.";
    }
    return d;
}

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

inline bool has_required_cuda13_dlls_win32(const std::wstring & dir) {
    return dir_contains_file_win32(dir, L"cudart64_13.dll") &&
           dir_contains_file_win32(dir, L"cublas64_13.dll") &&
           dir_contains_file_win32(dir, L"cublasLt64_13.dll");
}

inline std::wstring find_cuda13_bin_dir_win32(
    const wchar_t * cuda_root_override = nullptr,
    const wchar_t * cuda_path_override = nullptr) {
    const wchar_t * env_cuda = cuda_path_override ? cuda_path_override : _wgetenv(L"CUDA_PATH");
    if (env_cuda && env_cuda[0] != L'\0') {
        std::wstring base(env_cuda);
        if (base.back() != L'\\' && base.back() != L'/') { base.push_back(L'\\'); }
        for (const wchar_t * sub : { L"bin\\x64", L"bin" }) {
            std::wstring cand = base + sub;
            if (has_required_cuda13_dlls_win32(cand)) { return cand; }
        }
    }
    const std::wstring root = cuda_root_override
        ? std::wstring(cuda_root_override)
        : std::wstring(L"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA");
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW((root + L"\\v13.*").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) { continue; }
            for (const wchar_t * sub : { L"\\bin\\x64", L"\\bin" }) {
                std::wstring cand = root + L"\\" + fd.cFileName + sub;
                if (has_required_cuda13_dlls_win32(cand)) {
                    FindClose(h);
                    return cand;
                }
            }
        } while (FindNextFileW(h, &fd) != 0);
        FindClose(h);
    }
    return {};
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
            const std::wstring c13_bin = find_cuda13_bin_dir_win32();
            const std::wstring c12_bin = find_cuda12_bin_dir_win32();
            std::fprintf(
                stderr,
                "zwaan: failed to load CUDA backend '%s' (Win32 error %lu: %s). "
                "Detected CUDA 12.x bin='%s', CUDA 13.x bin='%s'. "
                "Verify matching CUDA runtime DLLs (12.x: cudart64_12/cublas64_12/cublasLt64_12 in bin; "
                "13.x: *_13.dll in bin\\x64 — do not mix majors) and Visual C++ Redistributable "
                "(vcruntime140.dll, msvcp140.dll).\n",
                platform::wide_to_utf8(key).c_str(),
                static_cast<unsigned long>(err),
                platform::last_error_string(err).c_str(),
                c12_bin.empty() ? "<none>" : platform::wide_to_utf8(c12_bin).c_str(),
                c13_bin.empty() ? "<none>" : platform::wide_to_utf8(c13_bin).c_str());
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

} // namespace zwaan::native
