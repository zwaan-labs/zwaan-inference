#pragma once
// Small, reusable OS platform abstraction shared across Linux, macOS, and Windows.
// Isolates Win32 vs POSIX/Darwin file I/O (64-bit offsets, UTF-8/Unicode paths),
// read-only memory mapping, process/host memory probes, and shared library path lookup.
// Zero llama.cpp dependencies.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <psapi.h>
#else
#  include <cerrno>
#  include <cstring>
#  include <dlfcn.h>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/resource.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  if defined(__linux__)
#    include <dirent.h>
#    include <pthread.h>
#    include <sched.h>
#  endif
#  if defined(__APPLE__)
#    include <mach/mach.h>
#    include <mach/mach_host.h>
#    include <sys/sysctl.h>
#  endif
#endif

namespace zwaan::native::platform {

// Cross-platform extended-length Windows path normalization (unit-testable on POSIX too).
// Pass `resolved_full_path` for relative inputs; Win32 wraps this with GetFullPathNameW.
inline std::wstring zwaan_win32_extend_path(
        const std::wstring & wpath,
        const std::wstring & resolved_full_path = {}) {
    if (wpath.empty()) { return {}; }
    if (wpath.rfind(L"\\\\?\\", 0) == 0 || wpath.rfind(L"\\\\.\\", 0) == 0) {
        return wpath;
    }
    auto normalize_slashes = [](std::wstring s) {
        for (wchar_t & ch : s) {
            if (ch == L'/') { ch = L'\\'; }
        }
        return s;
    };
    std::wstring norm = normalize_slashes(wpath);
    const bool is_unc = (norm.rfind(L"\\\\", 0) == 0);
    const bool is_abs_drive = (norm.size() >= 3 && norm[1] == L':' && norm[2] == L'\\');
    if (!is_unc && !is_abs_drive) {
        if (resolved_full_path.empty()) { return norm; }
        norm = normalize_slashes(resolved_full_path);
        if (norm.rfind(L"\\\\?\\", 0) == 0 || norm.rfind(L"\\\\.\\", 0) == 0) {
            return norm;
        }
    }
    if (norm.size() < 248) { return norm; }
    if (norm.rfind(L"\\\\", 0) == 0) {
        return L"\\\\?\\UNC\\" + norm.substr(2);
    }
    if (norm.size() >= 3 && norm[1] == L':' && norm[2] == L'\\') {
        return L"\\\\?\\" + norm;
    }
    return norm;
}

#if defined(_WIN32)
inline constexpr char kPathListSep = ';';
inline constexpr char kPathSep = '\\';

inline std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) { return {}; }
    if (s.size() > static_cast<size_t>(std::numeric_limits<int>::max())) { return {}; }
    // MB_ERR_INVALID_CHARS rejects malformed UTF-8 instead of silently substituting U+FFFD.
    const int needed = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) { return {}; }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    const int written = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), out.data(), needed);
    if (written != needed) { return {}; }
    return out;
}

inline std::string wide_to_utf8(const std::wstring & ws) {
    if (ws.empty()) { return {}; }
    const int needed = WideCharToMultiByte(
        CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
    if (needed <= 0) { return {}; }
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(
        CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), needed, nullptr, nullptr);
    return out;
}

inline std::string last_error_string(DWORD code) {
    LPSTR buf = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER |
                        FORMAT_MESSAGE_FROM_SYSTEM |
                        FORMAT_MESSAGE_IGNORE_INSERTS;
    const DWORD n = FormatMessageA(
        flags, nullptr, code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&buf), 0, nullptr);
    std::string msg;
    if (n > 0 && buf) {
        msg.assign(buf, n);
        while (!msg.empty() && (msg.back() == '\r' || msg.back() == '\n' || msg.back() == ' ')) {
            msg.pop_back();
        }
        LocalFree(buf);
    } else {
        msg = "Win32 error " + std::to_string(code);
    }
    return msg;
}

// Extend Windows paths whose resolved length is >= 248 UTF-16 chars with \\?\ so CreateFileW
// succeeds even when LongPathsEnabled=0 (including relative paths inside a long cwd).
inline std::wstring to_win32_extended_path(const std::wstring & wpath) {
    if (wpath.empty()) { return {}; }
    if (wpath.rfind(L"\\\\?\\", 0) == 0 || wpath.rfind(L"\\\\.\\", 0) == 0) {
        return wpath;
    }
    // Resolve non-prefixed paths (including absolute paths with '.'/'..') before adding the
    // extended-length prefix because \\?\ bypasses Win32 dot-segment normalization.
    const DWORD needed = GetFullPathNameW(wpath.c_str(), 0, nullptr, nullptr);
    if (needed == 0) { return zwaan_win32_extend_path(wpath); }
    std::wstring full(needed, L'\0');
    const DWORD written = GetFullPathNameW(wpath.c_str(), needed, full.data(), nullptr);
    if (written == 0 || written >= needed) { return zwaan_win32_extend_path(wpath); }
    full.resize(written);
    return zwaan_win32_extend_path(wpath, full);
}

inline bool path_exists_utf8(const std::string & path) {
    const std::wstring w = to_win32_extended_path(utf8_to_wide(path));
    if (w.empty()) { return false; }
    return GetFileAttributesW(w.c_str()) != INVALID_FILE_ATTRIBUTES;
}

inline std::string module_dir_from_address(const void * addr) {
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(addr), &mod) || !mod) {
        return {};
    }
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(mod, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) { return {}; }
        if (n < buf.size() - 1) {
            buf.resize(n);
            break;
        }
        if (buf.size() >= 32768) { return {}; }
        buf.resize(buf.size() * 2);
    }
    const size_t slash = buf.find_last_of(L"\\/");
    if (slash == std::wstring::npos || slash == 0) { return {}; }
    return wide_to_utf8(buf.substr(0, slash));
}

inline size_t page_size() {
    static const size_t ps = []() -> size_t {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize > 0 ? static_cast<size_t>(si.dwPageSize) : 4096u;
    }();
    return ps;
}

struct FileMapping {
    HANDLE           file_handle = INVALID_HANDLE_VALUE;
    HANDLE           map_handle  = nullptr;
    uint8_t *        base        = nullptr;
    size_t           length      = 0;
    // Serializes synchronous Win32 OVERLAPPED positional reads (which update the kernel
    // file pointer) so concurrent pread_exact() calls on one handle remain race-free
    // without allocating per-read kernel event handles.
    mutable SRWLOCK  read_lock   = SRWLOCK_INIT;

    FileMapping() = default;
    ~FileMapping() { release(); }

    FileMapping(const FileMapping &) = delete;
    FileMapping & operator=(const FileMapping &) = delete;

    bool is_open() const { return file_handle != INVALID_HANDLE_VALUE; }
    int  compat_fd() const { return -1; }

    void release() {
        if (base) {
            (void) UnmapViewOfFile(base);
            base = nullptr;
        }
        length = 0;
        if (map_handle) {
            (void) CloseHandle(map_handle);
            map_handle = nullptr;
        }
        if (file_handle != INVALID_HANDLE_VALUE) {
            (void) CloseHandle(file_handle);
            file_handle = INVALID_HANDLE_VALUE;
        }
    }

    // Opens a regular disk file for read-only access (supports UTF-8/Unicode paths and >4 GiB files).
    bool open_readonly(const std::string & path, uint64_t & out_size, bool & out_is_regular, std::string & out_err) {
        release();
        out_size = 0;
        out_is_regular = false;
        const std::wstring wpath = to_win32_extended_path(utf8_to_wide(path));
        if (wpath.empty()) {
            out_err = "invalid UTF-8 path: '" + path + "'";
            return false;
        }
        HANDLE h = CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            out_err = "failed to open GGUF shard '" + path + "': " + last_error_string(GetLastError());
            return false;
        }
        const DWORD ftype = GetFileType(h);
        if (ftype != FILE_TYPE_DISK) {
            (void) CloseHandle(h);
            out_is_regular = false;
            out_err = "path is not a regular file: '" + path + "'";
            return false;
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0) {
            const DWORD code = GetLastError();
            (void) CloseHandle(h);
            out_err = "GetFileSizeEx failed for '" + path + "': " + last_error_string(code);
            return false;
        }
        file_handle = h;
        out_size = static_cast<uint64_t>(sz.QuadPart);
        out_is_regular = true;
        return true;
    }

    // Thread-safe positional read with 64-bit offset (serialized via SRWLOCK on Windows
    // because synchronous ReadFile with OVERLAPPED mutates the handle's file pointer).
    int64_t pread_exact(void * dst, size_t len, uint64_t offset) const {
        if (file_handle == INVALID_HANDLE_VALUE || !dst || len == 0) { return 0; }
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>((offset >> 32) & 0xFFFFFFFFULL);
        const DWORD chunk = len > 0x7FFFFFFFU ? 0x7FFFFFFFU : static_cast<DWORD>(len);
        DWORD read_bytes = 0;
        AcquireSRWLockExclusive(&read_lock);
        const BOOL ok = ReadFile(file_handle, dst, chunk, &read_bytes, &ov);
        const DWORD err = ok ? ERROR_SUCCESS : GetLastError();
        ReleaseSRWLockExclusive(&read_lock);
        if (!ok) {
            if (err == ERROR_HANDLE_EOF) { return 0; }
            return -1;
        }
        return static_cast<int64_t>(read_bytes);
    }

    bool map_readonly(uint64_t file_size, std::string & out_err) {
        if (file_handle == INVALID_HANDLE_VALUE) {
            out_err = "cannot map unopened file";
            return false;
        }
        if (file_size == 0) {
            out_err = "cannot map 0-byte file";
            return false;
        }
        if (file_size > static_cast<uint64_t>(std::numeric_limits<SIZE_T>::max())) {
            out_err = "file exceeds process virtual address space";
            return false;
        }
        HANDLE mh = CreateFileMappingW(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mh) {
            out_err = "CreateFileMappingW failed: " + last_error_string(GetLastError());
            return false;
        }
        void * ptr = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, static_cast<SIZE_T>(file_size));
        if (!ptr) {
            const DWORD code = GetLastError();
            (void) CloseHandle(mh);
            out_err = "MapViewOfFile failed: " + last_error_string(code);
            return false;
        }
        map_handle = mh;
        base       = static_cast<uint8_t *>(ptr);
        length     = static_cast<size_t>(file_size);
        return true;
    }
};

struct ProcessMemoryInfo {
    uint64_t rss_bytes      = 0;
    uint64_t rss_anon_bytes = 0;
    uint64_t rss_file_bytes = 0;
    uint64_t pss_bytes      = 0;
    uint64_t swap_bytes     = 0;
    uint64_t minor_faults   = 0;
    uint64_t major_faults   = 0;
};

inline ProcessMemoryInfo probe_process_memory() {
    ProcessMemoryInfo out{};
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(),
                                reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc),
                                sizeof(pmc))) {
        // Windows semantics differ from Linux /proc/self/smaps_rollup & getrusage:
        // - WorkingSetSize includes shared pages (true PSS is not exposed by Win32).
        // - PrivateUsage is private committed virtual bytes (not strictly resident anon).
        // - PageFaultCount combines soft (minor) and hard (major) page faults.
        // - Do NOT treat (PrivateUsage - WorkingSetSize) as swap; keep swap_bytes = 0.
        out.rss_bytes      = static_cast<uint64_t>(pmc.WorkingSetSize);
        out.pss_bytes      = static_cast<uint64_t>(pmc.WorkingSetSize);
        out.rss_anon_bytes = static_cast<uint64_t>(pmc.PrivateUsage);
        out.swap_bytes     = 0;
        out.major_faults   = static_cast<uint64_t>(pmc.PageFaultCount);
    }
    return out;
}

struct HostMemoryInfo {
    uint64_t total_phys_bytes   = 0;
    uint64_t avail_phys_bytes   = 0;
    uint64_t total_commit_bytes = 0; // ullTotalPageFile = RAM + pagefile commit limit (NOT swap)
    uint64_t avail_commit_bytes = 0; // ullAvailPageFile = remaining commit headroom
    bool     valid              = false;
};

inline HostMemoryInfo probe_host_memory() {
    HostMemoryInfo out{};
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out.total_phys_bytes   = static_cast<uint64_t>(ms.ullTotalPhys);
        out.avail_phys_bytes   = static_cast<uint64_t>(ms.ullAvailPhys);
        out.total_commit_bytes = static_cast<uint64_t>(ms.ullTotalPageFile);
        out.avail_commit_bytes = static_cast<uint64_t>(ms.ullAvailPageFile);
        out.valid              = true;
    }
    return out;
}

#else // POSIX (Linux / macOS)

inline constexpr char kPathListSep = ':';
inline constexpr char kPathSep = '/';

#if defined(__APPLE__)
struct ProcessMemoryInfo {
    uint64_t rss_bytes      = 0;
    uint64_t rss_anon_bytes = 0; // Not separated by Mach task_info; remains 0 (unmeasured).
    uint64_t rss_file_bytes = 0; // Not separated by Mach task_info; remains 0 (unmeasured).
    uint64_t pss_bytes      = 0; // True PSS is unavailable on macOS; remains 0 (unmeasured).
    uint64_t swap_bytes     = 0; // Per-process swap unavailable via task_info; remains 0.
    uint64_t minor_faults   = 0;
    uint64_t major_faults   = 0;
};

inline ProcessMemoryInfo probe_process_memory() {
    ProcessMemoryInfo out{};
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        out.rss_bytes = static_cast<uint64_t>(info.resident_size);
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        out.minor_faults = static_cast<uint64_t>(ru.ru_minflt);
        out.major_faults = static_cast<uint64_t>(ru.ru_majflt);
    }
    return out;
}

struct HostMemoryInfo {
    uint64_t total_phys_bytes      = 0;
    uint64_t avail_phys_bytes      = 0; // Estimated (free + inactive VM pages); NOT guaranteed allocatable.
    bool     avail_is_estimated    = true;
    int      memory_pressure_level = -1; // Darwin kern.memorystatus_vm_pressure_level (1=normal,2=warn,4=critical,-1=n/a).
    bool     valid                 = false;
};

inline HostMemoryInfo probe_host_memory() {
    HostMemoryInfo out{};
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 && memsize > 0) {
        out.total_phys_bytes = memsize;
        out.valid = true;
    }
    vm_size_t vm_page_size = 0;
    mach_port_t host = mach_host_self();
    if (host_page_size(host, &vm_page_size) == KERN_SUCCESS && vm_page_size > 0) {
        vm_statistics64_data_t vm_stat{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(host, HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
            const uint64_t est_pages = static_cast<uint64_t>(vm_stat.free_count)
                                     + static_cast<uint64_t>(vm_stat.inactive_count);
            out.avail_phys_bytes = est_pages * static_cast<uint64_t>(vm_page_size);
            out.avail_is_estimated = true;
        }
    }
    int pressure = 0;
    size_t plen = sizeof(pressure);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &plen, nullptr, 0) == 0) {
        out.memory_pressure_level = pressure;
    }
    return out;
}

// Capability-based check for Apple Silicon arm64 unified memory SoCs without hardcoding chip names.
inline bool is_apple_silicon_host() {
    int is_arm64 = 0;
    size_t len = sizeof(is_arm64);
    if (sysctlbyname("hw.optional.arm64", &is_arm64, &len, nullptr, 0) == 0) {
        return is_arm64 == 1;
    }
#if defined(__arm64__) || defined(__aarch64__)
    return true;
#else
    return false;
#endif
}
#endif

inline bool path_exists_utf8(const std::string & path) {
    return access(path.c_str(), R_OK) == 0;
}

inline std::string module_dir_from_address(const void * addr) {
    Dl_info info{};
    if (dladdr(addr, &info) == 0 || !info.dli_fname || info.dli_fname[0] == '\0') {
        return {};
    }
    std::string path(info.dli_fname);
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) { return {}; }
    return path.substr(0, slash);
}

inline size_t page_size() {
    static const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    return ps > 0 ? ps : 4096u;
}

struct FileMapping {
    int       fd     = -1;
    uint8_t * base   = nullptr;
    size_t    length = 0;

    FileMapping() = default;
    ~FileMapping() { release(); }

    FileMapping(const FileMapping &) = delete;
    FileMapping & operator=(const FileMapping &) = delete;

    bool is_open() const { return fd >= 0; }
    int  compat_fd() const { return fd; }

    void release() {
        if (base && base != MAP_FAILED && length > 0) {
            (void) munmap(base, length);
        }
        base = nullptr;
        length = 0;
        if (fd >= 0) {
            (void) close(fd);
            fd = -1;
        }
    }

    bool open_readonly(const std::string & path, uint64_t & out_size, bool & out_is_regular, std::string & out_err) {
        release();
        out_size = 0;
        out_is_regular = false;
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            out_err = "failed to open GGUF shard '" + path + "': " + std::strerror(errno);
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            out_err = "fstat failed for '" + path + "': " + std::strerror(errno);
            release();
            return false;
        }
        if (!S_ISREG(st.st_mode)) {
            out_err = "path is not a regular file: '" + path + "'";
            release();
            return false;
        }
        out_is_regular = true;
        out_size = static_cast<uint64_t>(st.st_size);
        return true;
    }

    int64_t pread_exact(void * dst, size_t len, uint64_t offset) const {
        if (fd < 0 || !dst || len == 0) { return 0; }
        if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
            len > static_cast<size_t>(std::numeric_limits<ssize_t>::max())) {
            errno = EINVAL;
            return -1;
        }
        for (;;) {
            const ssize_t n = pread(fd, dst, len, static_cast<off_t>(offset));
            if (n < 0 && errno == EINTR) { continue; }
            return static_cast<int64_t>(n);
        }
    }

    bool map_readonly(uint64_t file_size, std::string & out_err) {
        void * ptr = mmap(nullptr, static_cast<size_t>(file_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            out_err = std::string("mmap failed: ") + std::strerror(errno);
            return false;
        }
        base   = static_cast<uint8_t *>(ptr);
        length = static_cast<size_t>(file_size);
        return true;
    }
};

#endif

// Offline-safe hardware CPU topology & package thermal probes (read-only; never mutates OS settings).
inline int32_t cpu_logical_cores() {
#if defined(_WIN32)
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    if (si.dwNumberOfProcessors > 0) { return static_cast<int32_t>(si.dwNumberOfProcessors); }
#else
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) { return static_cast<int32_t>(n); }
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<int32_t>(hc) : 1;
}

struct CpuCoreTopology {
    int32_t              logical_cores  = 1;
    int32_t              physical_cores = 1;
    bool                 is_hybrid      = false;
    std::vector<int32_t> p_core_ids;     // one primary logical ID per physical P-core
    std::vector<int32_t> e_core_ids;     // one primary logical ID per physical E-core (if hybrid)
    std::vector<int32_t> smt_siblings;   // secondary SMT sibling logical IDs
};

// Parse Linux sysfs CPU list syntax ("0,2-3,5") into sorted unique logical IDs.
inline std::vector<int32_t> parse_cpu_list_text(const std::string & raw) {
    std::vector<int32_t> out;
    std::istringstream iss(raw);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        const size_t b = tok.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) { continue; }
        const size_t e = tok.find_last_not_of(" \t\r\n");
        const std::string part = tok.substr(b, e - b + 1);
        const size_t dash = part.find('-');
        if (dash != std::string::npos) {
            char * end1 = nullptr;
            char * end2 = nullptr;
            const long s = std::strtol(part.c_str(), &end1, 10);
            const long hi = std::strtol(part.c_str() + dash + 1, &end2, 10);
            if (end1 == part.c_str() + dash && end2 && *end2 == '\0' && s >= 0 && hi >= s && hi < 4096) {
                for (long id = s; id <= hi; ++id) { out.push_back(static_cast<int32_t>(id)); }
            }
        } else {
            char * end = nullptr;
            const long id = std::strtol(part.c_str(), &end, 10);
            if (end && *end == '\0' && id >= 0 && id < 4096) { out.push_back(static_cast<int32_t>(id)); }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// Dynamic physical-core, SMT sibling, and P-core/E-core topology discovery respecting OS affinity.
inline CpuCoreTopology cpu_core_topology() {
    CpuCoreTopology topo{};
    topo.logical_cores = cpu_logical_cores();
#if defined(__linux__)
    cpu_set_t allowed{};
    CPU_ZERO(&allowed);
    const bool have_mask = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    auto read_line = [](const std::string & p) -> std::string {
        std::ifstream f(p);
        std::string s;
        return std::getline(f, s) ? s : std::string{};
    };
    std::map<std::vector<int32_t>, int64_t> core_perf;
    int32_t allowed_logical = 0;
    if (DIR * dir = opendir("/sys/devices/system/cpu")) {
        while (struct dirent * ent = readdir(dir)) {
            if (std::strncmp(ent->d_name, "cpu", 3) != 0) { continue; }
            if (ent->d_name[3] < '0' || ent->d_name[3] > '9') { continue; }
            char * end = nullptr;
            const long cid = std::strtol(ent->d_name + 3, &end, 10);
            if (!end || *end != '\0' || cid < 0 || cid >= CPU_SETSIZE) { continue; }
            if (have_mask && !CPU_ISSET(static_cast<int>(cid), &allowed)) { continue; }
            const std::string base = std::string("/sys/devices/system/cpu/") + ent->d_name + "/";
            const std::string online_s = read_line(base + "online");
            if (!online_s.empty() && online_s[0] == '0') { continue; }
            ++allowed_logical;
            std::vector<int32_t> sibs = parse_cpu_list_text(read_line(base + "topology/core_cpus_list"));
            if (sibs.empty()) {
                sibs = parse_cpu_list_text(read_line(base + "topology/thread_siblings_list"));
            }
            if (sibs.empty()) {
                sibs.push_back(static_cast<int32_t>(cid));
            }
            if (have_mask) {
                sibs.erase(std::remove_if(sibs.begin(), sibs.end(), [&](int32_t s) {
                    return s < 0 || s >= CPU_SETSIZE || !CPU_ISSET(s, &allowed);
                }), sibs.end());
            }
            if (sibs.empty()) { continue; }
            int64_t perf = 0;
            const std::string cap_s = read_line(base + "cpu_capacity");
            if (!cap_s.empty()) {
                perf = std::strtoll(cap_s.c_str(), nullptr, 10);
            } else {
                const std::string freq_s = read_line(base + "cpufreq/cpuinfo_max_freq");
                if (!freq_s.empty()) { perf = std::strtoll(freq_s.c_str(), nullptr, 10); }
            }
            auto it = core_perf.find(sibs);
            if (it == core_perf.end()) { core_perf.emplace(sibs, perf); }
            else if (perf > it->second) { it->second = perf; }
        }
        closedir(dir);
    }
    if (!core_perf.empty()) {
        topo.logical_cores = std::max<int32_t>(1, allowed_logical);
        topo.physical_cores = static_cast<int32_t>(core_perf.size());
        int64_t max_p = 0, min_p = std::numeric_limits<int64_t>::max();
        for (const auto & [sibs, perf] : core_perf) {
            (void) sibs;
            if (perf > 0) {
                max_p = std::max(max_p, perf);
                min_p = std::min(min_p, perf);
            }
        }
        const bool hybrid = (max_p > 0 && min_p > 0 && min_p < max_p &&
                             static_cast<double>(max_p - min_p) / static_cast<double>(max_p) >= 0.10);
        const int64_t thresh = static_cast<int64_t>(static_cast<double>(max_p) * 0.90);
        topo.is_hybrid = hybrid;
        for (const auto & [sibs, perf] : core_perf) {
            if (!hybrid || perf <= 0 || perf >= thresh) {
                topo.p_core_ids.push_back(sibs[0]);
            } else {
                topo.e_core_ids.push_back(sibs[0]);
            }
            for (size_t i = 1; i < sibs.size(); ++i) {
                topo.smt_siblings.push_back(sibs[i]);
            }
        }
        return topo;
    }
#elif defined(_WIN32)
    DWORD len = 0;
    (void) GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            struct CoreRec { int32_t first_id; std::vector<int32_t> sibs; uint8_t eff; };
            std::vector<CoreRec> recs;
            uint8_t max_eff = 0, min_eff = 255;
            size_t off = 0;
            int32_t log_count = 0;
            constexpr size_t kMinHeaderSize = 8; // Relationship (DWORD) + Size (DWORD)
            constexpr size_t kMinCoreRecSize =
                offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor.GroupMask) + sizeof(GROUP_AFFINITY);
            constexpr int kAffBits = static_cast<int>(sizeof(KAFFINITY) * 8);
            while (off + kMinHeaderSize <= len) {
                auto * info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (info->Size < kMinHeaderSize || info->Size > len - off) { break; }
                if (info->Relationship == RelationProcessorCore && info->Size >= kMinCoreRecSize &&
                    info->Processor.GroupCount >= 1) {
                    const auto & gm = info->Processor.GroupMask[0];
                    if (gm.Group == 0) {
                        CoreRec rec{-1, {}, info->Processor.EfficiencyClass};
                        for (int bit = 0; bit < kAffBits; ++bit) {
                            if ((gm.Mask & (KAFFINITY{1} << bit)) != 0) {
                                if (rec.first_id < 0) { rec.first_id = bit; }
                                rec.sibs.push_back(bit);
                                ++log_count;
                            }
                        }
                        if (!rec.sibs.empty()) {
                            max_eff = std::max(max_eff, rec.eff);
                            min_eff = std::min(min_eff, rec.eff);
                            recs.push_back(std::move(rec));
                        }
                    }
                }
                off += info->Size;
            }
            if (!recs.empty()) {
                topo.logical_cores = std::max<int32_t>(1, log_count);
                topo.physical_cores = static_cast<int32_t>(recs.size());
                topo.is_hybrid = (max_eff > min_eff);
                for (const auto & r : recs) {
                    if (!topo.is_hybrid || r.eff == max_eff) { topo.p_core_ids.push_back(r.first_id); }
                    else { topo.e_core_ids.push_back(r.first_id); }
                    for (size_t i = 1; i < r.sibs.size(); ++i) { topo.smt_siblings.push_back(r.sibs[i]); }
                }
                return topo;
            }
        }
    }
#elif defined(__APPLE__)
    int phys = 0, perf0 = 0, perf1 = 0;
    size_t sz = sizeof(int);
    if (sysctlbyname("hw.physicalcpu", &phys, &sz, nullptr, 0) == 0 && phys > 0) {
        topo.physical_cores = phys;
    } else {
        topo.physical_cores = std::max<int32_t>(1, topo.logical_cores > 1 ? topo.logical_cores / 2 : 1);
    }
    sz = sizeof(int);
    const bool has_p0 = (sysctlbyname("hw.perflevel0.physicalcpu", &perf0, &sz, nullptr, 0) == 0 && perf0 > 0);
    sz = sizeof(int);
    const bool has_p1 = (sysctlbyname("hw.perflevel1.physicalcpu", &perf1, &sz, nullptr, 0) == 0 && perf1 > 0);
    topo.is_hybrid = has_p0 && has_p1;
    const int32_t pcount = topo.is_hybrid ? perf0 : topo.physical_cores;
    for (int32_t i = 0; i < pcount; ++i) { topo.p_core_ids.push_back(i); }
    if (topo.is_hybrid) {
        for (int32_t i = 0; i < perf1; ++i) { topo.e_core_ids.push_back(pcount + i); }
    }
    return topo;
#endif
    topo.physical_cores = std::max<int32_t>(1, topo.logical_cores > 1 ? topo.logical_cores / 2 : 1);
    for (int32_t i = 0; i < topo.physical_cores; ++i) { topo.p_core_ids.push_back(i); }
    return topo;
}

inline int32_t cpu_physical_cores() {
    return cpu_core_topology().physical_cores;
}

// Opt-in portable thread affinity helper. Intersects requested IDs with OS/cgroup allowed set;
// safely returns false (no-op) on unsupported platforms or empty/disallowed masks.
inline bool set_current_thread_affinity(const std::vector<int32_t> & cpu_ids) {
    if (cpu_ids.empty()) { return false; }
#if defined(__linux__)
    cpu_set_t allowed{};
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) { return false; }
    cpu_set_t target{};
    CPU_ZERO(&target);
    int added = 0;
    for (int32_t id : cpu_ids) {
        if (id >= 0 && id < CPU_SETSIZE && CPU_ISSET(id, &allowed)) {
            CPU_SET(id, &target);
            ++added;
        }
    }
    if (added == 0) { return false; }
    return pthread_setaffinity_np(pthread_self(), sizeof(target), &target) == 0;
#elif defined(_WIN32)
    DWORD_PTR mask = 0;
    for (int32_t id : cpu_ids) {
        if (id >= 0 && id < static_cast<int32_t>(sizeof(DWORD_PTR) * 8)) {
            mask |= (DWORD_PTR{1} << id);
        }
    }
    if (mask == 0) { return false; }
    return SetThreadAffinityMask(GetCurrentThread(), mask) != 0;
#else
    (void) cpu_ids;
    return false;
#endif
}

inline bool pin_current_thread_to_p_cores() {
    const auto topo = cpu_core_topology();
    return set_current_thread_affinity(topo.p_core_ids);
}

inline double cpu_package_temp_c() {
#if defined(__linux__)
    struct CachedTempFd {
        std::mutex mu;
        int        fd     = -1;
        bool       probed = false;
        ~CachedTempFd() {
            if (fd >= 0) { ::close(fd); fd = -1; }
        }
    };
    static CachedTempFd cache;

    auto read_fd_mc = [](int fd) -> double {
        if (fd < 0) { return -1.0; }
        char buf[32];
        const ssize_t n = ::pread(fd, buf, sizeof(buf) - 1, 0);
        if (n <= 0) { return -1.0; }
        buf[n] = '\0';
        char * end = nullptr;
        const long mc = std::strtol(buf, &end, 10);
        if (end == buf || mc <= 0 || mc >= 150000) { return -1.0; }
        return static_cast<double>(mc) / 1000.0;
    };
    auto discover_fd = []() -> int {
        auto read_trimmed = [](const std::string & p) -> std::string {
            std::ifstream f(p);
            std::string s;
            if (!std::getline(f, s)) { return {}; }
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) { s.pop_back(); }
            return s;
        };
        if (DIR * dir = opendir("/sys/class/hwmon")) {
            int found_fd = -1;
            while (struct dirent * ent = readdir(dir)) {
                if (ent->d_name[0] == '.') { continue; }
                const std::string base = std::string("/sys/class/hwmon/") + ent->d_name + "/";
                const std::string name = read_trimmed(base + "name");
                if (name == "coretemp" || name == "k10temp" || name == "zenpower") {
                    const std::string tp = base + "temp1_input";
                    const int fd = ::open(tp.c_str(), O_RDONLY | O_CLOEXEC);
                    if (fd >= 0) { found_fd = fd; break; }
                }
            }
            closedir(dir);
            if (found_fd >= 0) { return found_fd; }
        }
        if (DIR * dir = opendir("/sys/class/thermal")) {
            int found_fd = -1;
            while (struct dirent * ent = readdir(dir)) {
                if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) { continue; }
                const std::string base = std::string("/sys/class/thermal/") + ent->d_name + "/";
                const std::string type = read_trimmed(base + "type");
                if (type == "x86_pkg_temp" || type == "TCPU") {
                    const std::string tp = base + "temp";
                    const int fd = ::open(tp.c_str(), O_RDONLY | O_CLOEXEC);
                    if (fd >= 0) { found_fd = fd; break; }
                }
            }
            closedir(dir);
            if (found_fd >= 0) { return found_fd; }
        }
        return -1;
    };

    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.fd >= 0) {
        const double tc = read_fd_mc(cache.fd);
        if (tc >= 0.0) { return tc; }
        ::close(cache.fd);
        cache.fd = -1;
        cache.probed = false;
    }
    if (!cache.probed) {
        cache.fd = discover_fd();
        cache.probed = true;
        return read_fd_mc(cache.fd);
    }
#endif
    return -1.0;
}

} // namespace zwaan::native::platform
