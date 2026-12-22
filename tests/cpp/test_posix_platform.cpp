// Portable POSIX (Linux / macOS) platform abstraction unit tests.
// Verifies UTF-8/Unicode + whitespace paths, positional reads, read-only mmap,
// host/process memory probes, Darwin memory pressure rules, and UMA budget accounting.

#include "zwaan_admission.h"
#include "zwaan_platform.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

static int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

int main() {
    using namespace zwaan::native::platform;

    CHECK(kPathListSep == ':', "POSIX kPathListSep must be ':'");
    CHECK(kPathSep == '/', "POSIX kPathSep must be '/'");
    CHECK(page_size() >= 4096u, "page_size must be >= 4096");

    // Unicode + whitespace directory and file fixture.
    const fs::path base = fs::temp_directory_path() / "zwaan posix test — café 日本語";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);
    CHECK(!ec, "create Unicode+space temp dir");

    const fs::path file_path = base / "fixture model — v1.bin";
    const std::string payload = "ZWAAN_POSIX_PLATFORM_FIXTURE_0123456789ABCDEF";
    {
        std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    CHECK(path_exists_utf8(file_path.string()), "path_exists_utf8 must find Unicode+space file");

    // Reject directory as non-regular file.
    {
        FileMapping fm;
        uint64_t sz = 0;
        bool is_reg = true;
        std::string err;
        const bool ok = fm.open_readonly(base.string(), sz, is_reg, err);
        CHECK(!ok && !is_reg && !err.empty(), "open_readonly must reject directories");
    }

    // Open regular file, positional reads, and read-only mmap.
    {
        FileMapping fm;
        uint64_t sz = 0;
        bool is_reg = false;
        std::string err;
        CHECK(fm.open_readonly(file_path.string(), sz, is_reg, err), "open_readonly regular file");
        CHECK(is_reg, "is_reg must be true");
        CHECK(sz == payload.size(), "file size mismatch");

        char buf[16]{};
        const int64_t n1 = fm.pread_exact(buf, 10, 6);
        CHECK(n1 == 10 && std::memcmp(buf, payload.data() + 6, 10) == 0, "pread_exact at offset 6");
        const int64_t n2 = fm.pread_exact(buf, 6, 0);
        CHECK(n2 == 6 && std::memcmp(buf, payload.data(), 6) == 0, "pread_exact at offset 0");
        const int64_t eof_n = fm.pread_exact(buf, 8, payload.size() + 16);
        CHECK(eof_n == 0, "pread_exact past EOF must return 0");

        CHECK(fm.map_readonly(sz, err), "map_readonly regular file");
        CHECK(fm.base != nullptr && fm.length == payload.size(), "mapping bounds");
        CHECK(std::memcmp(fm.base, payload.data(), payload.size()) == 0, "mapped content matches");

        fm.release();
        CHECK(!fm.is_open() && fm.base == nullptr && fm.length == 0, "release resets handle/map");
    }

    // Host memory & process memory probes.
    const ZwaanHostMemorySnapshot snap = zwaan_probe_host_memory();
    CHECK(snap.mem_total_bytes > 0, "zwaan_probe_host_memory mem_total_bytes > 0");
    CHECK(snap.proc_rss_bytes > 0, "zwaan_probe_host_memory proc_rss_bytes > 0");

#if defined(__APPLE__)
    const auto host = probe_host_memory();
    CHECK(host.valid && host.total_phys_bytes > 0, "macOS sysctl hw.memsize valid");
    CHECK(host.avail_is_estimated, "macOS avail_phys_bytes must be marked estimated");
    const auto pm = probe_process_memory();
    CHECK(pm.rss_bytes > 0, "macOS mach task_info resident_size > 0");
    CHECK(pm.pss_bytes == 0, "macOS pss_bytes must remain 0 (unmeasured)");
    CHECK(!snap.psi_available, "macOS must not fabricate Linux PSI");
#endif

    // Darwin pressure level rules (unit-testable on all POSIX hosts).
    {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 16ULL << 30;
        s.mem_available_bytes = 8ULL << 30;
        s.darwin_pressure_level = 1;
        CHECK(s.pressure_level() == ZWAAN_PRESSURE_NORMAL, "darwin pressure 1 == NORMAL");
        s.darwin_pressure_level = 2;
        CHECK(s.pressure_level() == ZWAAN_PRESSURE_ELEVATED, "darwin pressure 2 == ELEVATED");
        s.darwin_pressure_level = 4;
        CHECK(s.pressure_level() == ZWAAN_PRESSURE_CRITICAL, "darwin pressure 4 == CRITICAL");
    }

    // Unified memory budget must NOT double-count shared RAM+VRAM pool.
    {
        ZwaanHostMemorySnapshot s{};
        s.mem_total_bytes = 16ULL << 30;
        s.mem_available_bytes = 10ULL << 30;
        ZwaanResourceBudget b{};
        b.is_unified_memory = true;
        b.gpu_weights_bytes = 6ULL << 30;
        b.kv_cache_bytes = 2ULL << 30;
        b.os_user_reserve_bytes = 1ULL << 30;
        const auto res = zwaan_validate_resource_budget(b, 12ULL << 30, 12ULL << 30, s);
        CHECK(res.admitted, "UMA 6+2+1 GiB must fit in 10 GiB shared pool");
        CHECK(res.vram_required_bytes == 0 && res.vram_available_bytes == 0,
              "UMA must not report separate discrete VRAM budget");
        CHECK(res.ram_required_bytes == (9ULL << 30), "UMA shared pool total == 9 GiB");

        b.gpu_weights_bytes = 8ULL << 30;
        const auto reject = zwaan_validate_resource_budget(b, 12ULL << 30, 12ULL << 30, s);
        CHECK(!reject.admitted && reject.reason == "uma_shared_memory_exceeded",
              "UMA 8+2+1 GiB must fail against 10 GiB shared pool");
    }

    // Cross-platform Win32 extended-length path normalization cases.
    {
        const std::wstring short_abs = L"C:\\models\\qwen.gguf";
        CHECK(zwaan_win32_extend_path(short_abs) == short_abs, "short abs path unchanged");
        const std::wstring prefixed = L"\\\\?\\C:\\" + std::wstring(260, L'a');
        CHECK(zwaan_win32_extend_path(prefixed) == prefixed, "already \\\\?\\ prefixed unchanged");
        const std::wstring device = L"\\\\.\\pipe\\zwaan";
        CHECK(zwaan_win32_extend_path(device) == device, "already \\\\.\\ prefixed unchanged");
        const std::wstring long_abs = L"C:/models/" + std::wstring(250, L'x') + L"/m.gguf";
        const std::wstring long_abs_out = zwaan_win32_extend_path(long_abs);
        CHECK(long_abs_out.rfind(L"\\\\?\\C:\\models\\", 0) == 0 &&
                  long_abs_out.find(L'/') == std::wstring::npos,
              "long abs path normalized and prefixed");
        const std::wstring long_unc = L"//fileserver/share/" + std::wstring(250, L'u') + L".gguf";
        CHECK(zwaan_win32_extend_path(long_unc).rfind(L"\\\\?\\UNC\\fileserver\\share\\", 0) == 0,
              "long UNC path prefixed with \\\\?\\UNC\\");
        const std::wstring long_uni = L"C:\\Masa\u00fcst\u00fc\\\u6a21\u578b\\" + std::wstring(240, L'\u00e9') + L".gguf";
        CHECK(zwaan_win32_extend_path(long_uni) == L"\\\\?\\" + long_uni,
              "long Unicode path preserves UTF-16 code units");
        const std::wstring rel = L"models/a.gguf";
        const std::wstring rel_long_full = L"C:\\" + std::wstring(250, L'd') + L"\\models\\a.gguf";
        CHECK(zwaan_win32_extend_path(rel, rel_long_full) == L"\\\\?\\" + rel_long_full,
              "relative path with long resolved cwd prefixed");
        const std::wstring rel_short_full = L"C:\\work\\models\\a.gguf";
        CHECK(zwaan_win32_extend_path(rel, rel_short_full) == rel_short_full,
              "relative path with short resolved cwd unprefixed");
    }

    fs::remove_all(base, ec);

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_posix_platform ok\n");
    return 0;
}
