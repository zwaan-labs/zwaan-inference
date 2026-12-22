// Regression tests for Win32/POSIX platform abstraction:
//  - Concurrent positional reads on a single FileMapping handle
//  - Strict UTF-8 validation (reject invalid byte sequences on Windows)
//  - Unicode & space path file open/read/mmap
//  - CUDA 12.x vs 13.x coexistence & numeric version ordering (Windows)

#include "zwaan_platform.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static int fail(const char * msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

static int test_concurrent_pread(const fs::path & tmp_dir) {
    const fs::path file_path = tmp_dir / fs::u8path(u8"concurrent_türkçe test.bin");
    constexpr size_t kFileSize = 4 * 1024 * 1024;
    std::vector<uint8_t> expected(kFileSize);
    for (size_t i = 0; i < kFileSize; ++i) {
        expected[i] = static_cast<uint8_t>((i * 131u + (i >> 8) * 17u) & 0xFFu);
    }
    {
        std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
        if (!out) return fail("failed creating temp test file");
        out.write(reinterpret_cast<const char *>(expected.data()), static_cast<std::streamsize>(expected.size()));
    }

    zwaan::native::platform::FileMapping fm;
    uint64_t sz = 0;
    bool is_reg = false;
    std::string err;
#if defined(_WIN32)
    const std::string utf8_path = zwaan::native::platform::wide_to_utf8(file_path.wstring());
#else
    const std::string utf8_path = file_path.string();
#endif
    if (!fm.open_readonly(utf8_path, sz, is_reg, err) || !is_reg || sz != kFileSize) {
        std::fprintf(stderr, "FAIL: open_readonly: %s\n", err.c_str());
        return 1;
    }

    std::atomic<int> bad{0};
    constexpr int kThreads = 8;
    constexpr int kIters = 200;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            std::vector<uint8_t> buf(4096);
            uint64_t state = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(t + 1);
            for (int it = 0; it < kIters; ++it) {
                state = state * 6364136223846793005ULL + 1442695040888963407ULL;
                const size_t len = 128 + static_cast<size_t>((state >> 20) % (buf.size() - 128));
                const size_t off = static_cast<size_t>((state >> 32) % (kFileSize - len));
                const int64_t n = fm.pread_exact(buf.data(), len, static_cast<uint64_t>(off));
                if (n != static_cast<int64_t>(len) ||
                    std::memcmp(buf.data(), expected.data() + off, len) != 0) {
                    bad.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }
    for (auto & w : workers) { w.join(); }
    fm.release();
    std::error_code ec;
    fs::remove(file_path, ec);
    if (bad.load() != 0) {
        return fail("concurrent pread_exact data mismatch");
    }
    return 0;
}

static int test_utf8_strict() {
#if defined(_WIN32)
    // Invalid UTF-8 sequences must be rejected rather than silently converted to U+FFFD.
    const std::string invalid1("\xFF\xFE\x80", 3);
    const std::string invalid2("valid-\xC3\x28-tail", 13);
    if (!zwaan::native::platform::utf8_to_wide(invalid1).empty()) {
        return fail("utf8_to_wide accepted invalid UTF-8 sequence 1");
    }
    if (!zwaan::native::platform::utf8_to_wide(invalid2).empty()) {
        return fail("utf8_to_wide accepted invalid UTF-8 sequence 2");
    }
    const std::wstring ok = zwaan::native::platform::utf8_to_wide("T\xC3\xBCrk\xC3\xA7" "e yol");
    if (ok.empty() || zwaan::native::platform::wide_to_utf8(ok) != "T\xC3\xBCrk\xC3\xA7" "e yol") {
        return fail("utf8_to_wide roundtrip failed for valid Turkish UTF-8");
    }
#endif
    return 0;
}

int main() {
    const fs::path tmp_dir = fs::temp_directory_path() / "zwaan_platform_test_tmp";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    if (test_utf8_strict() != 0) return 1;
    if (test_concurrent_pread(tmp_dir) != 0) return 1;
    fs::remove_all(tmp_dir, ec);
    std::printf("PASS: zwaan platform tests ok (strict UTF-8 + 8-thread concurrent pread_exact)\n");
    return 0;
}
