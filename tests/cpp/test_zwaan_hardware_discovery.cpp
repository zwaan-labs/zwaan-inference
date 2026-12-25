// G0.5 Dynamic hardware discovery, PCI bus ID normalization, multi-backend physical-GPU
// deduplication (zero double-budgeting), and capability-based selection independent of enum order.
#include "zwaan_adaptive_exec.h"
#include "zwaan_admission.h"
#include "zwaan_backend.h"
#include "zwaan_repack_loader.h"

#include <cassert>
#include <clocale>
#include <cstdio>
#include <vector>

static constexpr size_t GiB = size_t(1) << 30;

int main() {
    // 1. Canonical PCI bus ID normalization (NVML 8-hex domain vs sysfs/GGML 4-hex domain vs short form)
    assert(zwaan_normalize_pci_bus_id("00000000:01:00.0") == "0000:01:00.0");
    assert(zwaan_normalize_pci_bus_id("0000:01:00.0") == "0000:01:00.0");
    assert(zwaan_normalize_pci_bus_id("01:00.0") == "0000:01:00.0");
    assert(zwaan_normalize_pci_bus_id("  0000:C1:00.0 \n") == "0000:c1:00.0");

    // 2. Multi-backend deduplication: Vulkan0 + CUDA0 exposing the SAME physical GPU ("0000:01:00.0")
    //    must collapse to ONE physical GPU (retaining higher-capability CUDA view) so VRAM is never doubled!
    ZwaanBackendCandidate igpu{};
    igpu.orig_index = 0; // Deliberately at index 0 to verify enumeration order NEVER wins!
    igpu.caps.kind = ZWAAN_BACKEND_VULKAN;
    igpu.caps.name = "vulkan";
    igpu.caps.pci_bus_id = "0000:00:02.0";
    igpu.caps.is_gpu = true;
    igpu.caps.is_uma = true;
    igpu.caps.supports_async = true;
    igpu.caps.free_mem = 12 * GiB;
    igpu.caps.total_mem = 16 * GiB;

    ZwaanBackendCandidate vk_dgpu{};
    vk_dgpu.orig_index = 1;
    vk_dgpu.caps.kind = ZWAAN_BACKEND_VULKAN;
    vk_dgpu.caps.name = "vulkan";
    vk_dgpu.caps.pci_bus_id = "0000:01:00.0";
    vk_dgpu.caps.is_gpu = true;
    vk_dgpu.caps.is_uma = false;
    vk_dgpu.caps.supports_async = true;
    vk_dgpu.caps.free_mem = 3 * GiB;
    vk_dgpu.caps.total_mem = 4 * GiB;

    ZwaanBackendCandidate cuda_dgpu{};
    cuda_dgpu.orig_index = 2;
    cuda_dgpu.caps.kind = ZWAAN_BACKEND_CUDA;
    cuda_dgpu.caps.name = "cuda";
    cuda_dgpu.caps.pci_bus_id = zwaan_normalize_pci_bus_id("00000000:01:00.0");
    cuda_dgpu.caps.is_gpu = true;
    cuda_dgpu.caps.is_uma = false;
    cuda_dgpu.caps.supports_async = true;
    cuda_dgpu.caps.supports_events = true;
    cuda_dgpu.caps.supports_pinned_host = true;
    cuda_dgpu.caps.has_custom_s1_kernels = true;
    cuda_dgpu.caps.has_async_p3_dma = true;
    cuda_dgpu.caps.free_mem = 3 * GiB;
    cuda_dgpu.caps.total_mem = 4 * GiB;

    const std::vector<ZwaanBackendCandidate> all = {igpu, vk_dgpu, cuda_dgpu};
    const auto dedup = zwaan_dedup_physical_gpus(all);
    assert(dedup.size() == 2); // 2 physical GPUs, NOT 3!
    size_t unique_vram = 0;
    for (const auto & c : dedup) { unique_vram += c.caps.total_mem; }
    assert(unique_vram == 20 * GiB); // 16 GiB iGPU + 4 GiB dGPU (NOT 24 GiB!)

    // 3. Capability-based default selection picks discrete async-DMA CUDA view (orig_index=2), NOT index 0!
    assert(zwaan_select_primary_gpu_index(all, nullptr) == 2);

    // 4. Explicit PCI bus ID selection overrides capability ranking (works with 8-hex NVML format too!)
    //    and fails closed when missing, malformed, or whitespace-only (never silently falls back).
    assert(zwaan_select_primary_gpu_index(all, "0000:00:02.0") == 0);
    assert(zwaan_select_primary_gpu_index(all, "00000000:01:00.0") == 2);
    assert(zwaan_select_primary_gpu_index(all, "0000:99:00.0") == static_cast<size_t>(-1));
    assert(zwaan_select_primary_gpu_index(all, "not-a-pci-id") == static_cast<size_t>(-1));
    assert(zwaan_select_primary_gpu_index(all, "   ") == static_cast<size_t>(-1));
    assert(zwaan_select_primary_gpu_index(all, "") == 2);

    // 5. Two equal-capability discrete GPUs: larger free VRAM wins regardless of enumeration index!
    ZwaanBackendCandidate dgpu_small = cuda_dgpu;
    dgpu_small.orig_index = 0;
    dgpu_small.caps.pci_bus_id = "0000:01:00.0";
    dgpu_small.caps.free_mem = 4 * GiB;
    dgpu_small.caps.total_mem = 4 * GiB;

    ZwaanBackendCandidate dgpu_big = cuda_dgpu;
    dgpu_big.orig_index = 1;
    dgpu_big.caps.pci_bus_id = "0000:65:00.0";
    dgpu_big.caps.free_mem = 20 * GiB;
    dgpu_big.caps.total_mem = 24 * GiB;

    assert(zwaan_select_primary_gpu_index({dgpu_small, dgpu_big}, nullptr) == 1);
    assert(zwaan_select_primary_gpu_index({dgpu_small, dgpu_big}, "0000:01:00.0") == 0);

    // 6. Case-insensitive Metal plugin filename matching for ZWAAN_DISABLE_METAL=1 filtering
    assert(zwaan_is_metal_plugin_filename("libggml-metal.so"));
    assert(zwaan_is_metal_plugin_filename("libggml-Metal.dylib"));
    assert(zwaan_is_metal_plugin_filename("LIBGGML-METAL.SO"));
    assert(!zwaan_is_metal_plugin_filename("libggml-cpu.so"));
    assert(!zwaan_is_metal_plugin_filename("libggml-blas.so"));

    // 7. Strict backend kind/name mapping and env request normalization across HAL and C ABI lifecycle
    assert(zwaan_backend_kind_from_name("CUDA0") == ZWAAN_BACKEND_CUDA);
    assert(zwaan_backend_kind_from_name("  cuda1  ") == ZWAAN_BACKEND_CUDA);
    assert(zwaan_backend_kind_from_name("ROCm0") == ZWAAN_BACKEND_ROCM);
    assert(zwaan_backend_kind_from_name("HIP") == ZWAAN_BACKEND_ROCM);
    assert(zwaan_backend_kind_from_name("hip0") == ZWAAN_BACKEND_ROCM);
    assert(zwaan_backend_kind_from_name("Vulkan0") == ZWAAN_BACKEND_VULKAN);
    assert(zwaan_backend_kind_from_name("vk") == ZWAAN_BACKEND_VULKAN);
    assert(zwaan_backend_kind_from_name("MTL0") == ZWAAN_BACKEND_METAL);
    assert(zwaan_backend_kind_from_name("Metal") == ZWAAN_BACKEND_METAL);
    assert(zwaan_backend_kind_from_name("CPU") == ZWAAN_BACKEND_CPU);
    assert(zwaan_backend_kind_from_name("hippo") == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name("chipset") == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name("notcuda") == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name("nonmetal") == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name("subcpu") == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name("CUDA0abc") == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name("auto") == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name("gpu") == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name("   ") == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name(nullptr) == ZWAAN_BACKEND_UNKNOWN);
    assert(zwaan_backend_kind_from_name("") == ZWAAN_BACKEND_UNKNOWN);
    assert(std::string(zwaan_backend_kind_name(ZWAAN_BACKEND_METAL)) == "metal");
    assert(std::string(zwaan_backend_kind_name(ZWAAN_BACKEND_UNKNOWN)) == "unknown");

    assert(zwaan_parse_backend_request(nullptr).mode == ZWAAN_BE_REQ_AUTO);
    assert(zwaan_parse_backend_request("").mode == ZWAAN_BE_REQ_AUTO);
    assert(zwaan_parse_backend_request(" AUTO ").mode == ZWAAN_BE_REQ_AUTO);
    assert(zwaan_parse_backend_request("CPU").mode == ZWAAN_BE_REQ_CPU);
    assert(zwaan_parse_backend_request(" GPU ").mode == ZWAAN_BE_REQ_ANY_GPU);
    assert(zwaan_parse_backend_request("CUDA").mode == ZWAAN_BE_REQ_SPECIFIC);
    assert(zwaan_parse_backend_request("CUDA").kind == ZWAAN_BACKEND_CUDA);
    assert(zwaan_parse_backend_request("  hip ").kind == ZWAAN_BACKEND_ROCM);
    assert(zwaan_parse_backend_request("MTL0").kind == ZWAAN_BACKEND_METAL);
    assert(zwaan_parse_backend_request("vk").kind == ZWAAN_BACKEND_VULKAN);
    assert(zwaan_parse_backend_request("   ").mode == ZWAAN_BE_REQ_INVALID);
    assert(zwaan_parse_backend_request("hippo").mode == ZWAAN_BE_REQ_INVALID);
    assert(zwaan_parse_backend_request("opencl").mode == ZWAAN_BE_REQ_INVALID);

    // Locale independence: Turkish locale must not break ASCII folding of 'I' in "HIP".
    if (std::setlocale(LC_ALL, "tr_TR.UTF-8") != nullptr) {
        assert(zwaan_backend_kind_from_name("HIP") == ZWAAN_BACKEND_ROCM);
        assert(zwaan_parse_backend_request("HIP").mode == ZWAAN_BE_REQ_SPECIFIC);
        assert(zwaan_parse_backend_request("HIP").kind == ZWAAN_BACKEND_ROCM);
        std::setlocale(LC_ALL, "C");
    }

    // 8. Attention capability negotiation matrix (strict modes never silently override)
    // Strict FlashAttn
    assert(zwaan_resolve_attention_policy(ZWAAN_ATTN_FLASH_ATTN, true, false).ok);
    assert(zwaan_resolve_attention_policy(ZWAAN_ATTN_FLASH_ATTN, true, false).use_flash_attn);
    assert(zwaan_resolve_attention_policy(ZWAAN_ATTN_FLASH_ATTN, true, true).ok);
    assert(!zwaan_resolve_attention_policy(ZWAAN_ATTN_FLASH_ATTN, false, false).ok);
    assert(std::string(zwaan_resolve_attention_policy(ZWAAN_ATTN_FLASH_ATTN, false, false).reason) == "flash_attn_unsupported");
    assert(!zwaan_resolve_attention_policy(ZWAAN_ATTN_FLASH_ATTN, false, true).ok);
    // Strict Standard
    assert(zwaan_resolve_attention_policy(ZWAAN_ATTN_STANDARD, true, false).ok);
    assert(!zwaan_resolve_attention_policy(ZWAAN_ATTN_STANDARD, true, false).use_flash_attn);
    assert(zwaan_resolve_attention_policy(ZWAAN_ATTN_STANDARD, false, false).ok);
    assert(!zwaan_resolve_attention_policy(ZWAAN_ATTN_STANDARD, false, false).fell_back_to_std);
    assert(!zwaan_resolve_attention_policy(ZWAAN_ATTN_STANDARD, true, true).ok);
    assert(!zwaan_resolve_attention_policy(ZWAAN_ATTN_STANDARD, false, true).ok);
    // Auto (capability-aware fallback only when V is non-quantized)
    assert(zwaan_resolve_attention_policy(ZWAAN_ATTN_AUTO, true, false).use_flash_attn);
    assert(!zwaan_resolve_attention_policy(ZWAAN_ATTN_AUTO, true, false).fell_back_to_std);
    assert(zwaan_resolve_attention_policy(ZWAAN_ATTN_AUTO, true, true).use_flash_attn);
    const auto auto_fb = zwaan_resolve_attention_policy(ZWAAN_ATTN_AUTO, false, false);
    assert(auto_fb.ok && !auto_fb.use_flash_attn && auto_fb.fell_back_to_std);
    assert(!zwaan_resolve_attention_policy(ZWAAN_ATTN_AUTO, false, true).ok);

    // 9. GGML backend plugin allowlist, core/support exclusion, versioned-alias rejection,
    //    disabled-Metal filtering, and deterministic deduplication across POSIX and Windows.
    // Core/support libraries (must NEVER be passed to ggml_backend_load / LoadLibraryExW)
    for (const char * excl : {
        "libggml.dylib", "libggml.1.dylib", "libggml.1.2.0.dylib",
        "libggml.so", "libggml.so.1", "libggml.so.1.2.0",
        "libggml-base.dylib", "libggml-base.1.dylib", "libggml-base.1.2.0.dylib",
        "libggml-base.so", "libggml-base.so.1", "libggml-base.so.1.2.0",
        "libggml-common.so", "libggml-compat.dylib", "libggml-notabackend.so",
        "libggml-foo-metal.so", "libzwaan_native_engine.dylib",
        // Versioned backend aliases and malformed names
        "libggml-cpu.1.dylib", "libggml-cpu.1.2.0.dylib",
        "libggml-cpu.so.1", "libggml-cpu.so.1.2.0", "libggml-cpu-1.2.0.so", "libggml-cpu-.so",
        "libggml-cuda.so.12", "libggml-cuda.12.dylib", "libggml-metal.1.dylib",
        "libggml-metal.so.1", "libggml-blas.so.1", "libggml-vulkan.so.1",
        "libggml-hip.so.1", "../libggml-cpu.so", "sub/libggml-cpu.so",
        "libggml-cpu.so.bak", "ggml-cpu.dll",
    }) {
        assert(zwaan_ggml_backend_plugin_key(excl, false, false).empty());
        assert(zwaan_ggml_backend_plugin_key(excl, false, true).empty());
    }
    for (const char * excl_win : {
        "ggml.dll", "ggml-base.dll", "ggml-base.1.dll", "ggml-base-1.dll",
        "ggml-common.dll", "ggml-cuda.dll.1", "ggml-cuda.1.dll", "ggml-cuda-1.dll",
        "ggml-cpu-.dll", "libggml-cpu.so", "sub\\ggml-cuda.dll",
    }) {
        assert(zwaan_ggml_backend_plugin_key(excl_win, true, false).empty());
    }
    // Legitimate plugins preserved across CPU, CUDA, Vulkan, ROCm/HIP, BLAS, and Metal
    assert(zwaan_ggml_backend_plugin_key("libggml-cpu.so", false, true) == "cpu");
    assert(zwaan_ggml_backend_plugin_key("libggml-cpu-haswell.so", false, true) == "cpu-haswell");
    assert(zwaan_ggml_backend_plugin_key("libggml-cpu-armv8.2_1.so", false, true) == "cpu-armv8.2_1");
    assert(zwaan_ggml_backend_plugin_key("libggml-blas.so", false, true) == "blas");
    assert(zwaan_ggml_backend_plugin_key("libggml-cuda.so", false, true) == "cuda");
    assert(zwaan_ggml_backend_plugin_key("libggml-hip.so", false, true) == "hip");
    assert(zwaan_ggml_backend_plugin_key("libggml-vulkan.so", false, true) == "vulkan");
    assert(zwaan_ggml_backend_plugin_key("libggml-metal.so", false, false) == "metal");
    assert(zwaan_ggml_backend_plugin_key("libggml-Metal.dylib", false, false) == "metal");
    assert(zwaan_ggml_backend_plugin_key("libggml-metal-v2.so", false, false) == "metal-v2");
    assert(zwaan_ggml_backend_plugin_key("libggml-metal.so", false, true).empty());
    assert(zwaan_ggml_backend_plugin_key("libggml-Metal.dylib", false, true).empty());
    assert(zwaan_ggml_backend_plugin_key("libggml-metal-v2.so", false, true).empty());
    assert(zwaan_ggml_backend_plugin_key("ggml-cpu.dll", true, false) == "cpu");
    assert(zwaan_ggml_backend_plugin_key("ggml-cpu-alderlake.dll", true, false) == "cpu-alderlake");
    assert(zwaan_ggml_backend_plugin_key("ggml-cuda.dll", true, false) == "cuda");
    assert(zwaan_ggml_backend_plugin_key("ggml-hip.dll", true, false) == "hip");
    assert(zwaan_ggml_backend_plugin_key("ggml-vulkan.dll", true, false) == "vulkan");
    assert(zwaan_ggml_backend_plugin_key("ggml-blas.dll", true, false) == "blas");
    assert(zwaan_ggml_backend_plugin_key("ggml-metal.dll", true, true).empty());

    // Deterministic ordering + deduplication across duplicate aliases and repeated directories
    {
        std::unordered_set<std::string> seen;
        const std::vector<std::string> dir_files = {
            "libggml-base.1.2.0.dylib",
            "libggml-base.1.dylib",
            "libggml-base.dylib",
            "libggml.1.2.0.dylib",
            "libggml-metal.so",
            "libggml-cpu.so",
            "libggml-cpu.dylib",
            "libggml-cpu.1.dylib",
            "libggml-cpu-haswell.so",
            "libggml-cpu-avx2.so",
            "libggml-blas.so",
            "libggml-cuda.so",
            "libggml-hip.so",
            "libggml-vulkan.so",
        };
        const auto pick1 = zwaan_select_ggml_backend_plugins(dir_files, false, true, seen);
        assert((pick1 == std::vector<std::string>{
            "libggml-blas.so",
            "libggml-cpu-avx2.so",
            "libggml-cpu-haswell.so",
            "libggml-cpu.dylib",
            "libggml-cuda.so",
            "libggml-hip.so",
            "libggml-vulkan.so",
        }));
        const auto pick2 = zwaan_select_ggml_backend_plugins(dir_files, false, false, seen);
        assert((pick2 == std::vector<std::string>{ "libggml-metal.so" }));
    }

    // 10. zram-aware swap & memory pressure accounting (Linux /proc/swaps + mm_stat fixtures)
    {
        const std::string meminfo_32g =
            "MemTotal: 32768000 kB\nMemAvailable: 26214400 kB\nSwapTotal: 4718592 kB\nSwapFree: 524288 kB\n";
        const std::string swaps_healthy_zram =
            "Filename\tType\tSize\tUsed\tPriority\n"
            "/dev/zram0 partition 4194304 3735552 100\n" // 4 GiB total, ~448 MiB free virtual slots
            "/swap/swapfile file 524288 102400 -1\n";    // 512 MiB total, 412 MiB free disk swap
        // orig=1.2 GiB, compr=329 MiB, mem_used_total=347 MiB (well below 25% of 32 GiB).
        const std::vector<std::pair<std::string, std::string>> mm_healthy = {
            {"zram0", "1215418368 329771967 346914816 0 354123776 0 0 0 0\n"}
        };
        ZwaanHostMemorySnapshot s{};
        zwaan_parse_meminfo_text(meminfo_32g, s);
        zwaan_parse_proc_swaps_text(swaps_healthy_zram, mm_healthy, s);
        assert(s.swap_breakdown_available);
        assert(s.zram_compr_bytes == 346914816u);
        assert(s.pressure_level() == ZWAAN_PRESSURE_NORMAL);
        assert(!should_evict_repack_os_cache(s, uint64_t(4) << 30));

        // Missing mm_stat must fail closed back to legacy SwapFree < SwapTotal/8 rule.
        ZwaanHostMemorySnapshot s_nomm{};
        zwaan_parse_meminfo_text(meminfo_32g, s_nomm);
        zwaan_parse_proc_swaps_text(swaps_healthy_zram, {}, s_nomm);
        assert(!s_nomm.swap_breakdown_available);
        assert(s_nomm.pressure_level() == ZWAAN_PRESSURE_CRITICAL);

        // Disk swap exhausted (< 1/8 of 512 MiB) must fail closed CRITICAL even with plenty of RAM.
        const std::string swaps_disk_full =
            "Filename\tType\tSize\tUsed\tPriority\n"
            "/dev/zram0 partition 4194304 1048576 100\n"
            "/swap/swapfile file 524288 491520 -1\n";
        ZwaanHostMemorySnapshot s_df{};
        zwaan_parse_meminfo_text(meminfo_32g, s_df);
        zwaan_parse_proc_swaps_text(swaps_disk_full, mm_healthy, s_df);
        assert(s_df.swap_breakdown_available);
        assert(s_df.pressure_level() == ZWAAN_PRESSURE_CRITICAL);

        // zram virtual slot exhaustion (< min(256 MiB, zram_total/16)) must fail closed CRITICAL.
        const std::string swaps_zram_full =
            "Filename\tType\tSize\tUsed\tPriority\n"
            "/dev/zram0 partition 4194304 4063232 100\n" // 128 MiB free < 256 MiB
            "/swap/swapfile file 524288 0 -1\n";
        ZwaanHostMemorySnapshot s_zf{};
        zwaan_parse_meminfo_text(meminfo_32g, s_zf);
        zwaan_parse_proc_swaps_text(swaps_zram_full, mm_healthy, s_zf);
        assert(s_zf.pressure_level() == ZWAAN_PRESSURE_CRITICAL);

        // zram compressed RAM > 25% of physical RAM must fail closed CRITICAL.
        const std::string swaps_zram_ok_slots =
            "Filename\tType\tSize\tUsed\tPriority\n"
            "/dev/zram0 partition 4194304 1048576 100\n"
            "/swap/swapfile file 524288 0 -1\n";
        const std::vector<std::pair<std::string, std::string>> mm_huge = {
            {"zram0", "16000000000 9000000000 9663676416 0 9663676416 0 0 0 0\n"} // 9 GiB > 32/4 = 8 GiB
        };
        ZwaanHostMemorySnapshot s_zr{};
        zwaan_parse_meminfo_text(meminfo_32g, s_zr);
        zwaan_parse_proc_swaps_text(swaps_zram_ok_slots, mm_huge, s_zr);
        assert(s_zr.pressure_level() == ZWAAN_PRESSURE_CRITICAL);
        assert(should_evict_repack_os_cache(s_zr, uint64_t(4) << 30));

        // PSI critical must still fail closed even when zram and disk swap are healthy.
        ZwaanHostMemorySnapshot s_psi = s;
        zwaan_parse_psi_memory_text("some avg10=50.00\nfull avg10=25.00\n", s_psi);
        assert(s_psi.pressure_level() == ZWAAN_PRESSURE_CRITICAL);
    }

    // 11. Cost-model op_offload invariants (no hardcoded prompt-length crossover)
    {
        zwaan::native::OpOffloadModelInput mi{};
        mi.n_moe_layers = 30; mi.n_experts = 128; mi.n_experts_used = 8;
        mi.cpu_exp_bytes = 12418ULL * 1024 * 1024;
        mi.max_single_exp_tensor_bytes = 210ULL * 1024 * 1024;
        mi.exp_bytes_per_param = 0.5625;
        mi.free_vram_bytes = 2000ULL * 1024 * 1024;
        mi.vram_reserve_bytes = 256ULL * 1024 * 1024;
        mi.pcie_h2d_bps = 3.12e9;
        mi.ddr_bw_bps = 43.2e9;
        mi.cpu_moe_gflops = 135.0;
        mi.gpu_moe_gflops = 2500.0;

        mi.n_tokens = 1;
        assert(!zwaan::native::estimate_op_offload(mi).enable_offload);
        mi.n_tokens = 64;
        assert(!zwaan::native::estimate_op_offload(mi).enable_offload);
        mi.n_tokens = 512;
        assert(zwaan::native::estimate_op_offload(mi).enable_offload);

        // Tight VRAM must fail safe to CPU.
        mi.free_vram_bytes = 300ULL * 1024 * 1024;
        assert(!zwaan::native::estimate_op_offload(mi).enable_offload);

        // Higher CPU matmul throughput (e.g. CPU_REPACK) must favor CPU longer.
        mi.free_vram_bytes = 2000ULL * 1024 * 1024;
        mi.n_tokens = 256;
        mi.cpu_moe_gflops = 135.0;
        const bool oo_slow_cpu = zwaan::native::estimate_op_offload(mi).enable_offload;
        mi.cpu_moe_gflops = 240.0;
        const bool oo_fast_cpu = zwaan::native::estimate_op_offload(mi).enable_offload;
        assert(oo_slow_cpu && !oo_fast_cpu);

        // Zero CPU MoE bytes preserves offload=true default.
        mi.cpu_exp_bytes = 0;
        assert(zwaan::native::estimate_op_offload(mi).enable_offload);
    }

    // 12. Hardware-aware CPU thread selection invariants (no hardcoded 4-thread rule)
    {
        using zwaan::native::CpuThreadPolicyInput;
        using zwaan::native::select_cpu_threads;
        const std::vector<std::pair<int32_t, double>> z60_sweep = {
            {1, 21.31}, {2, 36.52}, {3, 43.15}, {4, 35.18}, {6, 40.72}, {8, 42.01}
        };
        // Explicit thread count is always preserved verbatim.
        assert(select_cpu_threads({5, 4, 8, false, 60.0, z60_sweep}).threads == 5);
        // Auto decode selects physical_cores (avoiding both SMT contention and under-provisioned
        // pure-streaming DDR dips), while still reporting ddr_opt_threads for telemetry.
        const auto d_cool = select_cpu_threads({0, 4, 8, false, 60.0, z60_sweep});
        assert(d_cool.threads == 4 && d_cool.ddr_opt_threads == 3);
        const std::vector<std::pair<int32_t, double>> smt_peak = {{1, 20.0}, {2, 34.0}, {4, 38.0}, {8, 41.0}};
        assert(select_cpu_threads({0, 4, 8, false, 59.0, smt_peak}).threads == 4);
        assert(select_cpu_threads({0, 8, 16, false, 60.0, {}}).threads == 8);
        // Auto batch uses logical cores when cool, caps to phys at >=85C, caps to phys-1 at >=92C.
        assert(select_cpu_threads({0, 4, 8, true, 65.0, z60_sweep}).threads == 8);
        assert(select_cpu_threads({0, 4, 8, true, 87.0, z60_sweep}).threads == 4);
        assert(select_cpu_threads({0, 4, 8, true, 94.0, z60_sweep}).threads == 3);
        // Live topology probe sanity.
        const int32_t phys = zwaan::native::platform::cpu_physical_cores();
        const int32_t log  = zwaan::native::platform::cpu_logical_cores();
        assert(phys >= 1 && log >= phys);
    }

    // 13. Robust probe sample aggregation & uncertainty-aware op_offload margin
    {
        using zwaan::native::estimate_op_offload;
        using zwaan::native::OpOffloadModelInput;
        using zwaan::native::summarize_probe_samples;

        const auto empty = summarize_probe_samples({0.0, -5.0, std::numeric_limits<double>::quiet_NaN()});
        assert(empty.n_samples == 0 && empty.median == 0.0 && empty.rel_iqr == 0.0);

        // Outlier resistance: single turbo spike (500) must not pull median far above [120..125].
        const auto rob = summarize_probe_samples({120.0, 125.0, 122.0, 121.0, 500.0});
        assert(rob.n_samples == 5 && rob.median == 122.0 && rob.p25 == 121.0 && rob.p75 == 125.0);
        assert(rob.rel_iqr > 0.03 && rob.rel_iqr < 0.04);

        // Marginal speedup switches when probe uncertainty is tight, stays on CPU when noisy.
        OpOffloadModelInput mi{};
        mi.n_moe_layers = 30; mi.n_experts = 128; mi.n_experts_used = 8;
        mi.cpu_exp_bytes = 12418ULL * 1024 * 1024;
        mi.max_single_exp_tensor_bytes = 210ULL * 1024 * 1024;
        mi.exp_bytes_per_param = 0.5625;
        mi.free_vram_bytes = 2000ULL * 1024 * 1024;
        mi.vram_reserve_bytes = 256ULL * 1024 * 1024;
        mi.pcie_h2d_bps = 3.12e9; mi.ddr_bw_bps = 43.2e9;
        mi.cpu_moe_gflops = 140.0; mi.gpu_moe_gflops = 4000.0;
        mi.n_tokens = 220;
        mi.cpu_moe_gflops_rel_iqr = 0.02;
        const auto d_tight = estimate_op_offload(mi);
        mi.cpu_moe_gflops_rel_iqr = 0.40;
        const auto d_noisy = estimate_op_offload(mi);
        assert(d_noisy.uncertainty_margin > d_tight.uncertainty_margin);
        assert(d_tight.enable_offload && !d_noisy.enable_offload);

        // Decisive win (n=512) still switches to GPU offload even under maximum uncertainty margin.
        mi.n_tokens = 512;
        assert(estimate_op_offload(mi).enable_offload);
    }

    // 14. MemFree parsing, effective_free_bytes(), and MemFree-gated repack reclaim policy
    {
        using zwaan::native::should_evict_repack_os_cache_during_repack;
        const std::string meminfo_low_free =
            "MemTotal: 33554432 kB\nMemFree: 524288 kB\nMemAvailable: 20971520 kB\nCached: 18874368 kB\n"
            "SwapTotal: 4194304 kB\nSwapFree: 4194304 kB\n";
        ZwaanHostMemorySnapshot s_lf{};
        zwaan_parse_meminfo_text(meminfo_low_free, s_lf);
        assert(s_lf.mem_free_bytes == (512u << 20));
        assert(s_lf.effective_free_bytes() == (512u << 20));
        assert(s_lf.pressure_level() == ZWAAN_PRESSURE_NORMAL);
        // High MemAvailable (20 GiB) but low MemFree (512 MiB < 2 GiB reserve) -> proactively evict.
        assert(should_evict_repack_os_cache_during_repack(s_lf, uint64_t(2) << 30));
        // Ample MemFree (4 GiB >= 2 GiB reserve) + transient refault PSI stall -> keep warm cache.
        ZwaanHostMemorySnapshot s_ok = s_lf;
        s_ok.mem_free_bytes = 4 * GiB;
        zwaan_parse_psi_memory_text("some avg10=50.00\nfull avg10=25.00\n", s_ok);
        assert(s_ok.effective_free_bytes() == 4 * GiB);
        assert(!should_evict_repack_os_cache_during_repack(s_ok, uint64_t(2) << 30));
        // Unknown MemFree (0, e.g. Win32 / synthetic fixture) preserves existing MemAvailable rule.
        ZwaanHostMemorySnapshot s_unk = s_lf;
        s_unk.mem_free_bytes = 0;
        assert(s_unk.effective_free_bytes() == 0);
        assert(!should_evict_repack_os_cache_during_repack(s_unk, uint64_t(2) << 30));
        assert(should_evict_repack_os_cache_during_repack(s_unk, uint64_t(24) << 30));
        // Cgroup v2 excludes inactive_file from effective_free_bytes() (unlike effective_available_bytes()).
        ZwaanHostMemorySnapshot s_cg = s_ok;
        s_cg.cgroup_limit_bytes = 8 * GiB;
        s_cg.cgroup_current_bytes = 7 * GiB;
        s_cg.cgroup_inactive_file_bytes = 4 * GiB;
        assert(s_cg.effective_free_bytes() == 1 * GiB);
        assert(should_evict_repack_os_cache_during_repack(s_cg, uint64_t(2) << 30));
        // Real pressure (low RAM / swap / zram / cgroup exhaustion) still evicts even with ample MemFree.
        ZwaanHostMemorySnapshot s_sw = s_ok;
        s_sw.swap_free_bytes = 0;
        assert(should_evict_repack_os_cache_during_repack(s_sw, uint64_t(2) << 30));
        ZwaanHostMemorySnapshot s_zram = s_ok;
        s_zram.swap_breakdown_available = true;
        s_zram.zram_swap_total_bytes = 4 * GiB;
        s_zram.zram_swap_free_bytes = 64u << 20;
        assert(should_evict_repack_os_cache_during_repack(s_zram, uint64_t(2) << 30));
        ZwaanHostMemorySnapshot s_cg_full{};
        s_cg_full.cgroup_limit_bytes = 8 * GiB;
        s_cg_full.cgroup_current_bytes = 8 * GiB;
        assert(should_evict_repack_os_cache_during_repack(s_cg_full, uint64_t(2) << 30));
        ZwaanHostMemorySnapshot s_low_ram = s_ok;
        s_low_ram.mem_available_bytes = 512u << 20;
        assert(should_evict_repack_os_cache_during_repack(s_low_ram, uint64_t(2) << 30));
    }

    std::printf("test_zwaan_hardware_discovery: ALL 14 CASES PASS\n");
    return 0;
}
