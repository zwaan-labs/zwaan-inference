cmake_minimum_required(VERSION 3.18)
# Product release version (SemVer) is strictly decoupled from the C ABI SONAME/SOVERSION (1.0.0 / 1).
project(zwaan_engine VERSION 0.1.1 LANGUAGES C CXX)
set(ZWAAN_PRODUCT_VERSION "0.1.1-alpha.1")
set(ZWAAN_ABI_SO_VERSION "1.0.0")
set(ZWAAN_ABI_SOVERSION "1")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(ZWAAN_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
option(ZWAAN_BUILD_REFERENCE "Build optional legacy llama.cpp reference adapter libraries (oracle/transition only)" OFF)
option(ZWAAN_BUILD_LEGACY_ARGUS_LIBS "Build legacy libargus_* compatibility shared libraries" OFF)
option(ZWAAN_BUILD_TESTS "Build standalone C++ verification tests and benches with header dep tracking" OFF)
option(ZWAAN_ENABLE_IO_URING "Enable optional Linux io_uring runtime probe for Engram/PLE I/O (zero liburing link dep)" OFF)

set(ZWAAN_RUST_STATICLIB "" CACHE FILEPATH "Optional prebuilt zwaan-engine-core staticlib (.a/.lib); when unset, CMake invokes cargo")
set(ZWAAN_RUST_TARGET_DIR "${CMAKE_BINARY_DIR}/rust-target" CACHE PATH "Cargo target directory for building zwaan-engine-core staticlib")
set(ZWAAN_RUST_TARGET "" CACHE STRING "Optional Rust target triple for zwaan-engine-core staticlib")

set(ZWAAN_GGML_INCLUDE_DIR "" CACHE PATH "Path to isolated GGML headers (zero llama.h required)")
set(ZWAAN_GGML_LIB_DIR "" CACHE PATH "Path to built libggml shared libraries")
set(ZWAAN_GGML_IMPORT_LIB_DIR "" CACHE PATH "Path to MSVC .lib import libraries (defaults to ZWAAN_GGML_LIB_DIR or sibling ../lib)")
set(ZWAAN_OUTPUT_DIR "${CMAKE_BINARY_DIR}/out" CACHE PATH "Output directory for built shared libraries")

if(ZWAAN_BUILD_REFERENCE)
    message(WARNING "ZWAAN_BUILD_REFERENCE=ON enables the deprecated llama.cpp oracle/transition adapter (non-production).")
    set(ZWAAN_LLAMA_SRC "${ZWAAN_REPO_ROOT}/scratch/llama.cpp-v240" CACHE PATH "Path to isolated reference llama.cpp source tree")
    set(ZWAAN_LLAMA_BIN "${ZWAAN_LLAMA_SRC}/build-cuda/bin" CACHE PATH "Path to built libllama/libggml shared libraries")
    if(NOT ZWAAN_GGML_INCLUDE_DIR)
        set(ZWAAN_GGML_INCLUDE_DIR "${ZWAAN_LLAMA_SRC}/ggml/include")
    endif()
    if(NOT ZWAAN_GGML_LIB_DIR)
        set(ZWAAN_GGML_LIB_DIR "${ZWAAN_LLAMA_BIN}")
    endif()
else()
    message(STATUS "Zwaan build mode: native-only (zero libllama compile/link/runtime dependency)")
    if(NOT ZWAAN_GGML_INCLUDE_DIR)
        message(FATAL_ERROR "Native-only build requires -DZWAAN_GGML_INCLUDE_DIR=/path/to/ggml/include (pass -DZWAAN_BUILD_REFERENCE=ON only for isolated oracle builds).")
    endif()
    if(NOT ZWAAN_GGML_LIB_DIR)
        message(FATAL_ERROR "Native-only build requires -DZWAAN_GGML_LIB_DIR=/path/to/ggml/lib-dir.")
    endif()
endif()
if(NOT EXISTS "${ZWAAN_GGML_INCLUDE_DIR}/ggml.h")
    message(FATAL_ERROR "ggml.h not found under ZWAAN_GGML_INCLUDE_DIR='${ZWAAN_GGML_INCLUDE_DIR}'.")
endif()

if(NOT ZWAAN_GGML_IMPORT_LIB_DIR)
    if(EXISTS "${ZWAAN_GGML_LIB_DIR}/ggml-base.lib")
        set(ZWAAN_GGML_IMPORT_LIB_DIR "${ZWAAN_GGML_LIB_DIR}")
    elseif(EXISTS "${ZWAAN_GGML_LIB_DIR}/../lib/ggml-base.lib")
        get_filename_component(ZWAAN_GGML_IMPORT_LIB_DIR "${ZWAAN_GGML_LIB_DIR}/../lib" ABSOLUTE)
    else()
        set(ZWAAN_GGML_IMPORT_LIB_DIR "${ZWAAN_GGML_LIB_DIR}")
    endif()
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Platform compiler/linker defaults (preserve Linux flags; add MSVC compatibility).
if(MSVC)
    set(ZWAAN_WARN_FLAGS /W4 /utf-8 /permissive-)
    set(ZWAAN_ABI_VIS_FLAGS /W4 /utf-8 /permissive-)
    add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    set(ZWAAN_WARN_FLAGS -Wall -Wextra)
    set(ZWAAN_ABI_VIS_FLAGS -Wall -Wextra -fvisibility=hidden)
endif()

# ---------- Shared Object Libraries (compile once, ZERO argus_cache/csrc dependency) ----------

add_library(zwaan_native_core_objs OBJECT
    src/zwaan_gguf_loader.cpp
    src/zwaan_gguf_shards.cpp
    src/zwaan_bitnet_i2s.cpp
    src/zwaan_gguf_kv.cpp
    src/zwaan_gguf_digest.cpp
    src/zwaan_quant_caps.cpp
    src/zwaan_buffer_pool.cpp
    src/zwaan_cpu_isa.cpp
    src/zwaan_residency.cpp
    src/zwaan_safetensors_loader.cpp
    src/zwaan_internal_policy.cpp
    src/zwaan_internal_spec.cpp
)
target_compile_definitions(zwaan_native_core_objs PRIVATE ZWAAN_INTERNAL_POLICY_BUILD=1)
target_compile_options(zwaan_native_core_objs PRIVATE ${ZWAAN_WARN_FLAGS})
target_include_directories(zwaan_native_core_objs
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
    PRIVATE
        "${ZWAAN_GGML_INCLUDE_DIR}"
)

add_library(zwaan_native_runtime_objs OBJECT
    src/zwaan_arch_desc.cpp
    src/zwaan_arch_dense_moe_desc.cpp
# [Z10F-DENSE-BEGIN]
    src/zwaan_arch_catalog_dense.cpp
    src/zwaan_arch_catalog_moe.cpp
# [Z10F-DENSE-END]
# [Z10F-C2-DENSE-BEGIN]
    src/zwaan_arch_catalog_extra.cpp
# [Z10F-C2-DENSE-END]
# [Z10F-W4-DENSE-BEGIN]
    src/zwaan_hc_ops.cpp
    src/zwaan_sparse_indexer.cpp
    src/zwaan_arch_granite_switch.cpp
    src/zwaan_arch_catalog_mla_next.cpp
    src/zwaan_w4_state.cpp
    src/zwaan_w4_eval.cpp
    src/zwaan_arch_mla_next_graph.cpp
# [Z10F-W4-DENSE-END]
    src/zwaan_arch_hybrid_desc.cpp
    src/zwaan_arch_mla.cpp
    src/zwaan_arch_ops.cpp
    src/zwaan_hybrid_ops.cpp
    src/zwaan_qsa_ops.cpp
# [Z10F-HYBRID-BEGIN]
    src/zwaan_ssm_ops.cpp
    src/zwaan_rwkv_ops.cpp
    src/zwaan_encoder_ops.cpp
    src/zwaan_hybrid_weights.cpp
    src/zwaan_hybrid_dispatch.cpp
# [Z10F-HYBRID-END]
# [Z10F-HYBRID-C3-BEGIN]
    src/zwaan_hidden_capture.cpp
    src/zwaan_spec_mtp.cpp
# [Z10F-HYBRID-C3-END]
# [Z10F-W4-HYBRID-BEGIN]
    src/zwaan_rel_pos_ops.cpp
    src/zwaan_arch_lfm3.cpp
    src/zwaan_arch_lightning.cpp
    src/zwaan_arch_inkling.cpp
    src/zwaan_arch_kimi.cpp
# [Z10F-W4-HYBRID-END]
# [Z10F-W4-HYBRID-EXT-BEGIN]
# [Z10F-W4-HYBRID-EXT-END]
    src/zwaan_memory_estimate.cpp
    src/zwaan_ple_io_platform.cpp
    src/zwaan_ple_io.cpp
    src/zwaan_ple_cache.cpp
    src/zwaan_ple_storage.cpp
    src/zwaan_engram_io_ring.cpp
    src/zwaan_moe_streamer.cpp
    src/zwaan_expert_cache.cpp
    src/zwaan_expert_cache_groups.cpp
    src/zwaan_expert_cache_lfu.cpp
    src/zwaan_glm_elastic.cpp
    src/zwaan_glm_fence.cpp
    src/zwaan_glm_bipolar.cpp
    src/zwaan_expert_cache_elastic.cpp
    src/zwaan_expert_cache_bipolar.cpp
    src/zwaan_moe_split_exec.cpp
    src/zwaan_moe_split_graphs.cpp
    src/zwaan_moe_split_prefill.cpp
    src/zwaan_moe_split_hybrid.cpp
    src/zwaan_moe_split_hybrid_init.cpp
    src/zwaan_moe_split_hybrid_graphs.cpp
    src/zwaan_moe_split_hybrid_batch.cpp
    src/zwaan_repack_loader.cpp
    src/zwaan_native_q40.cpp
    src/zwaan_native_q40_simd.cpp
# [Z10F-C2-NATIVE-BEGIN]
    src/zwaan_native_q4k.cpp
    src/zwaan_native_q4k_simd.cpp
# [Z10F-C2-NATIVE-END]
    src/zwaan_weight_loader.cpp
    src/zwaan_kv_cache.cpp
    src/zwaan_recurrent_state.cpp
    src/zwaan_recurrent_checkpoint.cpp
    src/zwaan_paged_kv_alloc.cpp
# [Z10F-W4-NATIVE-BEGIN]
    src/zwaan_paged_kv_latent.cpp
# [Z10F-W4-NATIVE-END]
    src/zwaan_paged_kv_seq.cpp
    src/zwaan_paged_kv_share.cpp
    src/zwaan_paged_kv_migrate.cpp
    src/zwaan_paged_kv_compact.cpp
    src/zwaan_paged_kv_caps.cpp
    src/zwaan_paged_kv_glm.cpp
    src/zwaan_qwen2_glm.cpp
    src/zwaan_qwen2_graph.cpp
    src/zwaan_qwen2_layer_major.cpp
    src/zwaan_qwen2_runner.cpp
    src/zwaan_qwen2_create.cpp
    src/zwaan_qwen2_create_subsystems.cpp
    src/zwaan_qwen2_eval.cpp
# [Z10F-W4-NATIVE-EXT-BEGIN]
    src/zwaan_qwen2_eval_helpers.cpp
# [Z10F-W4-NATIVE-EXT-END]
    src/zwaan_qwen2_eval_split.cpp
    src/zwaan_qwen2_lifecycle_seq.cpp
    src/zwaan_sampling.cpp
    src/zwaan_tokenizer.cpp
    src/zwaan_mgpu_topology.cpp
    src/zwaan_mgpu_transfer.cpp
    src/zwaan_mgpu_exec.cpp
)
target_compile_options(zwaan_native_runtime_objs PRIVATE ${ZWAAN_WARN_FLAGS})
if(ZWAAN_ENABLE_IO_URING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(zwaan_native_runtime_objs PRIVATE ZWAAN_ENABLE_IO_URING=1)
endif()
target_include_directories(zwaan_native_runtime_objs
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
    PRIVATE
        "${ZWAAN_GGML_INCLUDE_DIR}"
)

add_library(zwaan_native_abi_objs OBJECT
    src/zwaan_native_abi_lifecycle.cpp
    src/zwaan_native_abi_exec.cpp
)
target_compile_definitions(zwaan_native_abi_objs PRIVATE ZWAAN_ENGINE_BUILD=1)
target_compile_options(zwaan_native_abi_objs PRIVATE ${ZWAAN_ABI_VIS_FLAGS})
target_include_directories(zwaan_native_abi_objs
    PUBLIC
        "${ZWAAN_REPO_ROOT}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ZWAAN_GGML_INCLUDE_DIR}"
)

# ---------- Rust zwaan-engine-core staticlib (canonical policy, sampling & stream filter) ----------

if(APPLE AND NOT ZWAAN_RUST_TARGET AND CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _zwaan_osx_arch_count)
    if(_zwaan_osx_arch_count EQUAL 1)
        if(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
            set(ZWAAN_RUST_TARGET "aarch64-apple-darwin")
        elseif(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
            set(ZWAAN_RUST_TARGET "x86_64-apple-darwin")
        endif()
    endif()
endif()

if(WIN32)
    set(ZWAAN_ENGINE_CORE_LIB_NAME "zwaan_engine_core.lib")
    set(ZWAAN_RUST_SYS_LIBS ws2_32 advapi32 userenv bcrypt ntdll dbghelp synchronization)
elseif(APPLE)
    set(ZWAAN_ENGINE_CORE_LIB_NAME "libzwaan_engine_core.a")
    set(ZWAAN_RUST_SYS_LIBS iconv)
else()
    set(ZWAAN_ENGINE_CORE_LIB_NAME "libzwaan_engine_core.a")
    set(ZWAAN_RUST_SYS_LIBS pthread ${CMAKE_DL_LIBS} m)
endif()

set(ZWAAN_ENGINE_CORE_BUILT_BY_CARGO FALSE)
if(ZWAAN_RUST_STATICLIB)
    if(NOT EXISTS "${ZWAAN_RUST_STATICLIB}")
        message(FATAL_ERROR "ZWAAN_RUST_STATICLIB='${ZWAAN_RUST_STATICLIB}' does not exist.")
    endif()
    set(ZWAAN_ENGINE_CORE_LIB "${ZWAAN_RUST_STATICLIB}")
else()
    find_program(ZWAAN_CARGO_EXECUTABLE cargo
        HINTS "$ENV{CARGO_HOME}/bin" "$ENV{HOME}/.cargo/bin" "$ENV{USERPROFILE}/.cargo/bin")
    if(NOT ZWAAN_CARGO_EXECUTABLE)
        message(FATAL_ERROR "cargo not found; install Rust or pass -DZWAAN_RUST_STATICLIB=/path/to/${ZWAAN_ENGINE_CORE_LIB_NAME}.")
    endif()
    set(_zwaan_cargo_cmd "")
    if(APPLE AND CMAKE_OSX_DEPLOYMENT_TARGET)
        list(APPEND _zwaan_cargo_cmd "${CMAKE_COMMAND}" -E env "MACOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    endif()
    list(APPEND _zwaan_cargo_cmd
        "${ZWAAN_CARGO_EXECUTABLE}" build
        --manifest-path "${ZWAAN_REPO_ROOT}/rust/Cargo.toml"
        --package zwaan-engine-core
        --lib
        --release
        --target-dir "${ZWAAN_RUST_TARGET_DIR}"
    )
    if(ZWAAN_RUST_TARGET)
        list(APPEND _zwaan_cargo_cmd --target "${ZWAAN_RUST_TARGET}")
        set(ZWAAN_ENGINE_CORE_LIB "${ZWAAN_RUST_TARGET_DIR}/${ZWAAN_RUST_TARGET}/release/${ZWAAN_ENGINE_CORE_LIB_NAME}")
    else()
        set(ZWAAN_ENGINE_CORE_LIB "${ZWAAN_RUST_TARGET_DIR}/release/${ZWAAN_ENGINE_CORE_LIB_NAME}")
    endif()
    add_custom_target(zwaan_engine_core_rust ALL
        COMMAND ${_zwaan_cargo_cmd}
        BYPRODUCTS "${ZWAAN_ENGINE_CORE_LIB}"
        COMMENT "Building Rust zwaan-engine-core staticlib"
        USES_TERMINAL
    )
    set(ZWAAN_ENGINE_CORE_BUILT_BY_CARGO TRUE)
endif()

add_library(zwaan_engine_core_static STATIC IMPORTED GLOBAL)
set_target_properties(zwaan_engine_core_static PROPERTIES IMPORTED_LOCATION "${ZWAAN_ENGINE_CORE_LIB}")
if(ZWAAN_ENGINE_CORE_BUILT_BY_CARGO)
    add_dependencies(zwaan_engine_core_static zwaan_engine_core_rust)
endif()

# ---------- Canonical Zwaan Native Shared Libraries (ZERO libllama dependency) ----------

set(ZWAAN_PLATFORM_LIBS "")
if(WIN32)
    list(APPEND ZWAAN_PLATFORM_LIBS psapi)
endif()

function(zwaan_hide_rust_staticlib_symbols target_name)
    if(APPLE)
        target_link_options(${target_name} PRIVATE
            -Wl,-unexported_symbol,_zwaan_ec_*
            -Wl,-unexported_symbol,_rust_*
            -Wl,-unexported_symbol,___rust_*
            -Wl,-unexported_symbol,___rdl_*
            -Wl,-unexported_symbol,__RN*
            -Wl,-unexported_symbol,__ZN3std*
            -Wl,-unexported_symbol,__ZN4core*
            -Wl,-unexported_symbol,__ZN5alloc*
            -Wl,-unexported_symbol,__ZN9hashbrown*
            -Wl,-unexported_symbol,__ZN11panic_unwind*
            -Wl,-unexported_symbol,__ZN11rustc_demangle*
            -Wl,-unexported_symbol,__ZN6object*
            -Wl,-unexported_symbol,__ZN9addr2line*
            -Wl,-unexported_symbol,__ZN5gimli*
            -Wl,-unexported_symbol,__ZN5miniz*
        )
    elseif(NOT MSVC)
        target_link_options(${target_name} PRIVATE
            -Wl,--exclude-libs,${ZWAAN_ENGINE_CORE_LIB_NAME}
            -Wl,--as-needed
        )
    endif()
endfunction()

function(zwaan_configure_shared_target target_name export_all)
    if(WIN32)
        set_target_properties(${target_name} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
            ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
            LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
            WINDOWS_EXPORT_ALL_SYMBOLS ${export_all}
        )
    elseif(APPLE)
        set_target_properties(${target_name} PROPERTIES
            VERSION ${ZWAAN_ABI_SO_VERSION}
            SOVERSION ${ZWAAN_ABI_SOVERSION}
            LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
            MACOSX_RPATH ON
            INSTALL_NAME_DIR "@rpath"
            BUILD_RPATH "@loader_path"
            INSTALL_RPATH "@loader_path"
            BUILD_WITH_INSTALL_RPATH TRUE
        )
    else()
        set_target_properties(${target_name} PROPERTIES
            VERSION ${ZWAAN_ABI_SO_VERSION}
            SOVERSION ${ZWAAN_ABI_SOVERSION}
            LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
            BUILD_WITH_INSTALL_RPATH TRUE
        )
    endif()
endfunction()

add_library(zwaan_native_core SHARED $<TARGET_OBJECTS:zwaan_native_core_objs>)
target_link_directories(zwaan_native_core PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
target_link_libraries(zwaan_native_core PRIVATE zwaan_engine_core_static ggml-base ${ZWAAN_RUST_SYS_LIBS} ${ZWAAN_PLATFORM_LIBS})
if(ZWAAN_ENGINE_CORE_BUILT_BY_CARGO)
    add_dependencies(zwaan_native_core zwaan_engine_core_rust)
endif()
zwaan_hide_rust_staticlib_symbols(zwaan_native_core)
zwaan_configure_shared_target(zwaan_native_core TRUE)

add_library(zwaan_native_runtime SHARED $<TARGET_OBJECTS:zwaan_native_runtime_objs>)
target_link_directories(zwaan_native_runtime PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
target_link_libraries(zwaan_native_runtime PUBLIC zwaan_native_core PRIVATE ggml ggml-base ${CMAKE_DL_LIBS} ${ZWAAN_PLATFORM_LIBS})
zwaan_configure_shared_target(zwaan_native_runtime TRUE)

add_library(zwaan_native_engine SHARED $<TARGET_OBJECTS:zwaan_native_abi_objs>)
if(NOT MSVC AND NOT APPLE)
    target_link_options(zwaan_native_engine PRIVATE -Wl,--allow-shlib-undefined)
endif()
target_link_directories(zwaan_native_engine PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
target_link_libraries(zwaan_native_engine PRIVATE zwaan_native_runtime zwaan_native_core ggml ggml-base ${CMAKE_DL_LIBS} ${ZWAAN_PLATFORM_LIBS})
zwaan_configure_shared_target(zwaan_native_engine FALSE)

# [Z10F-W4-MM-BEGIN]
target_sources(zwaan_native_runtime_objs PRIVATE src/zwaan_qwen2_eval_mixed.cpp)

add_library(zwaan_mm_objs OBJECT
    src/zwaan_mm_loader.cpp
    src/zwaan_mm_vision.cpp
    src/zwaan_mm_fusion.cpp
    src/zwaan_mm_abi.cpp
)
target_compile_definitions(zwaan_mm_objs PRIVATE ZWAAN_EXT_BUILD=1)
target_compile_options(zwaan_mm_objs PRIVATE ${ZWAAN_ABI_VIS_FLAGS})
target_include_directories(zwaan_mm_objs
    PUBLIC
        "${ZWAAN_REPO_ROOT}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
)
# [Z10F-W4-MM-END]
# [Z10F-W4-NATIVE-EXT-BEGIN]
add_library(zwaan_spec_objs OBJECT
    src/zwaan_spec_runner.cpp
    src/zwaan_spec_steps.cpp
    src/zwaan_spec_ngram.cpp
    src/zwaan_ext_abi_spec.cpp
# [Z10F-SPEC-C2-BEGIN]
    src/zwaan_spec_controller.cpp
    src/zwaan_spec_registry.cpp
    src/zwaan_spec_dflash2_header.cpp
    src/zwaan_spec_dflash2.cpp
# [Z10F-HYBRID-BEGIN]
    src/zwaan_spec_adapters.cpp
# [Z10F-HYBRID-END]
# [Z10F-SPEC-C2-END]
)
target_compile_definitions(zwaan_spec_objs PRIVATE ZWAAN_EXT_BUILD=1)
target_compile_options(zwaan_spec_objs PRIVATE ${ZWAAN_ABI_VIS_FLAGS})
target_include_directories(zwaan_spec_objs
    PUBLIC
        "${ZWAAN_REPO_ROOT}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
)
# [Z10F-W4-NATIVE-EXT-END]

# ---------- Legacy ARGUS Compatibility Shared Libraries (transition) ----------

if(ZWAAN_BUILD_LEGACY_ARGUS_LIBS)
    message(DEPRECATION "ZWAAN_BUILD_LEGACY_ARGUS_LIBS=ON is deprecated and scheduled for removal in R5; migrate consumers to libzwaan_native_engine (zwaan_engine.h).")
    add_library(argus_abi_compat_objs OBJECT
        src/argus_abi_compat.cpp
    )
    target_compile_definitions(argus_abi_compat_objs PRIVATE ARGUS_ENGINE_BUILD=1 ZWAAN_ENGINE_BUILD=1)
    target_compile_options(argus_abi_compat_objs PRIVATE -Wall -Wextra -fvisibility=hidden)
    target_include_directories(argus_abi_compat_objs
        PUBLIC
            "${ZWAAN_REPO_ROOT}/include"
    )

    add_library(argus_native_core SHARED $<TARGET_OBJECTS:zwaan_native_core_objs>)
    target_link_directories(argus_native_core PRIVATE "${ZWAAN_GGML_LIB_DIR}")
    target_link_libraries(argus_native_core PRIVATE zwaan_engine_core_static ggml-base ${ZWAAN_RUST_SYS_LIBS} ${ZWAAN_PLATFORM_LIBS})
    if(ZWAAN_ENGINE_CORE_BUILT_BY_CARGO)
        add_dependencies(argus_native_core zwaan_engine_core_rust)
    endif()
    zwaan_hide_rust_staticlib_symbols(argus_native_core)
    set_target_properties(argus_native_core PROPERTIES
        VERSION ${ZWAAN_ABI_SO_VERSION}
        SOVERSION ${ZWAAN_ABI_SOVERSION}
        LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )

    add_library(argus_native_runtime SHARED $<TARGET_OBJECTS:zwaan_native_runtime_objs>)
    target_link_directories(argus_native_runtime PRIVATE "${ZWAAN_GGML_LIB_DIR}")
    target_link_libraries(argus_native_runtime PUBLIC argus_native_core PRIVATE ggml ggml-base ${CMAKE_DL_LIBS})
    set_target_properties(argus_native_runtime PROPERTIES
        VERSION ${ZWAAN_ABI_SO_VERSION}
        SOVERSION ${ZWAAN_ABI_SOVERSION}
        LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )

    add_library(argus_native_engine SHARED
        $<TARGET_OBJECTS:zwaan_native_abi_objs>
        $<TARGET_OBJECTS:argus_abi_compat_objs>
    )
    target_link_options(argus_native_engine PRIVATE -Wl,--allow-shlib-undefined)
    target_link_directories(argus_native_engine PRIVATE "${ZWAAN_GGML_LIB_DIR}")
    target_link_libraries(argus_native_engine PRIVATE argus_native_runtime argus_native_core ggml ggml-base ${CMAKE_DL_LIBS})
    set_target_properties(argus_native_engine PROPERTIES
        VERSION ${ZWAAN_ABI_SO_VERSION}
        SOVERSION ${ZWAAN_ABI_SOVERSION}
        LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )
endif()

# ---------- Optional Temporary Reference Adapter (llama.cpp) ----------

if(ZWAAN_BUILD_REFERENCE)
    add_library(zwaan_ref_objs OBJECT
        src/llama_ref_lifecycle.cpp
        src/llama_ref_exec.cpp
    )
    target_compile_definitions(zwaan_ref_objs PRIVATE ZWAAN_ENGINE_BUILD=1)
    if(EXISTS "${ZWAAN_LLAMA_BIN}/libggml-cuda.so")
        target_compile_definitions(zwaan_ref_objs PRIVATE ARGUS_CUDA=1)
    elseif(EXISTS "${ZWAAN_LLAMA_BIN}/libggml-hip.so")
        target_compile_definitions(zwaan_ref_objs PRIVATE ARGUS_HIP=1)
    elseif(EXISTS "${ZWAAN_LLAMA_BIN}/libggml-vulkan.so")
        target_compile_definitions(zwaan_ref_objs PRIVATE ARGUS_VULKAN=1)
    elseif(EXISTS "${ZWAAN_LLAMA_BIN}/libggml-metal.dylib")
        target_compile_definitions(zwaan_ref_objs PRIVATE ARGUS_METAL=1)
    endif()
    target_compile_options(zwaan_ref_objs PRIVATE -Wall -Wextra -fvisibility=hidden)
    target_include_directories(zwaan_ref_objs
        PUBLIC
            "${ZWAAN_REPO_ROOT}/include"
        PRIVATE
            "${ZWAAN_REPO_ROOT}/argus_cache/csrc"
            "${ZWAAN_LLAMA_SRC}/include"
            "${ZWAAN_GGML_INCLUDE_DIR}"
    )

    add_library(zwaan_engine SHARED $<TARGET_OBJECTS:zwaan_ref_objs>)
    target_link_options(zwaan_engine PRIVATE -Wl,--allow-shlib-undefined)
    target_link_directories(zwaan_engine PRIVATE "${ZWAAN_LLAMA_BIN}")
    target_link_libraries(zwaan_engine PRIVATE llama ggml ggml-base)
    set_target_properties(zwaan_engine PROPERTIES
        VERSION ${ZWAAN_ABI_SO_VERSION}
        SOVERSION ${ZWAAN_ABI_SOVERSION}
        LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
    )

    if(ZWAAN_BUILD_LEGACY_ARGUS_LIBS)
        add_library(argus_engine SHARED
            $<TARGET_OBJECTS:zwaan_ref_objs>
            $<TARGET_OBJECTS:argus_abi_compat_objs>
        )
        target_link_options(argus_engine PRIVATE -Wl,--allow-shlib-undefined)
        target_link_directories(argus_engine PRIVATE "${ZWAAN_LLAMA_BIN}")
        target_link_libraries(argus_engine PRIVATE llama ggml ggml-base)
        set_target_properties(argus_engine PROPERTIES
            VERSION ${ZWAAN_ABI_SO_VERSION}
            SOVERSION ${ZWAAN_ABI_SOVERSION}
            LIBRARY_OUTPUT_DIRECTORY "${ZWAAN_OUTPUT_DIR}"
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()
endif()

# [Z10F-W4-HYBRID-EXT-BEGIN]
add_library(zwaan_ext_hybrid_objs OBJECT
    src/zwaan_encoder_runner.cpp
    src/zwaan_ext_abi_encode.cpp
    src/zwaan_encdec_runner.cpp
    src/zwaan_ext_abi_encdec.cpp
    src/zwaan_diffusion_runner.cpp
    src/zwaan_ext_abi_diffusion.cpp
)
set_target_properties(zwaan_ext_hybrid_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(zwaan_ext_hybrid_objs PRIVATE ZWAAN_EXT_BUILD=1)
target_include_directories(zwaan_ext_hybrid_objs PRIVATE
    "${ZWAAN_REPO_ROOT}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ZWAAN_GGML_INCLUDE_DIR}"
)
if(NOT MSVC)
    target_compile_options(zwaan_ext_hybrid_objs PRIVATE ${ZWAAN_WARN_FLAGS} -fvisibility=hidden)
endif()
# [Z10F-W4-HYBRID-EXT-END]

# [Z10F-W4-NATIVE-EXT-BEGIN]
# Unified optional extension library exporting 57 C99 symbols (encode 8 + encdec 10 + diffusion 8 + mm 11 + spec 20).
add_library(zwaan_native_ext SHARED
    $<TARGET_OBJECTS:zwaan_ext_hybrid_objs>
    $<TARGET_OBJECTS:zwaan_mm_objs>
    $<TARGET_OBJECTS:zwaan_spec_objs>
)
if(NOT MSVC AND NOT APPLE)
    target_link_options(zwaan_native_ext PRIVATE -Wl,--allow-shlib-undefined)
endif()
target_link_directories(zwaan_native_ext PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
target_link_libraries(zwaan_native_ext PRIVATE zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${CMAKE_DL_LIBS} ${ZWAAN_PLATFORM_LIBS})
zwaan_configure_shared_target(zwaan_native_ext FALSE)
# [Z10F-W4-NATIVE-EXT-END]

if(ZWAAN_BUILD_TESTS)
    include("${ZWAAN_REPO_ROOT}/tests/cpp/CMakeLists.txt")
    zwaan_add_native_cpp_test(test_zwaan_z72_paged_kv "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_zwaan_z72_paged_kv.cpp")
    zwaan_add_native_cpp_test(test_zwaan_engram_async_io "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_engram_async_io.cpp")
    zwaan_add_native_cpp_test(test_zwaan_z9_mgpu "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_zwaan_z9_mgpu.cpp")
    add_executable(test_zwaan_z8_format_quant
        "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z8_format_quant.cpp"
    )
    target_include_directories(test_zwaan_z8_format_quant PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_z8_format_quant PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_z8_format_quant PRIVATE zwaan_native_core ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT WIN32)
        target_compile_options(test_zwaan_z8_format_quant PRIVATE ${ZWAAN_WARN_FLAGS})
        set_target_properties(test_zwaan_z8_format_quant PROPERTIES
            BUILD_RPATH "${ZWAAN_OUTPUT_DIR};${ZWAAN_GGML_LIB_DIR}"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()
    add_executable(test_zwaan_z72_abi_info "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_zwaan_z72_abi_info.cpp")
    target_include_directories(test_zwaan_z72_abi_info PRIVATE "${ZWAAN_REPO_ROOT}/include")
    target_link_libraries(test_zwaan_z72_abi_info PRIVATE ${CMAKE_DL_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_z72_abi_info PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
    zwaan_add_native_cpp_test(test_zwaan_paged_kv "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_paged_kv.cpp")
    zwaan_add_native_cpp_test(test_zwaan_z2_boundary "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z2_boundary.cpp")
    zwaan_add_native_cpp_test(test_zwaan_z2_integration "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z2_integration.cpp")
# [Z10F-HYBRID-BEGIN]
    zwaan_add_native_cpp_test(test_zwaan_arch_hybrid_ssm "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_arch_hybrid_ssm.cpp")
    zwaan_add_native_cpp_test(test_zwaan_hybrid_split_batch "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_hybrid_split_batch.cpp")
    zwaan_add_native_cpp_test(test_zwaan_arch_encoder_embed "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_arch_encoder_embed.cpp")
    add_executable(test_zwaan_hybrid_e2e "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_hybrid_e2e.cpp")
    target_include_directories(test_zwaan_hybrid_e2e PRIVATE "${ZWAAN_REPO_ROOT}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include_internal" "${ZWAAN_GGML_INCLUDE_DIR}")
    target_link_directories(test_zwaan_hybrid_e2e PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_hybrid_e2e PRIVATE zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_hybrid_e2e PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
# [Z10F-HYBRID-END]
# [Z10F-HYBRID-C3-BEGIN]
    add_executable(test_zwaan_spec_mtp "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_spec_mtp.cpp")
    target_include_directories(test_zwaan_spec_mtp PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_spec_mtp PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_spec_mtp PRIVATE zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_spec_mtp PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
# [Z10F-HYBRID-C3-END]
# [Z10F-W4-HYBRID-BEGIN]
    add_executable(test_zwaan_arch_dsub4_internal "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_arch_dsub4_internal.cpp")
    target_include_directories(test_zwaan_arch_dsub4_internal PRIVATE "${ZWAAN_REPO_ROOT}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include_internal" "${ZWAAN_GGML_INCLUDE_DIR}")
    target_link_directories(test_zwaan_arch_dsub4_internal PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_arch_dsub4_internal PRIVATE zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_arch_dsub4_internal PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
# [Z10F-W4-HYBRID-END]
# [Z10F-W4-HYBRID-EXT-BEGIN]
    add_executable(test_zwaan_ext_encode_encdec_diff
        "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_ext_encode_encdec_diff.cpp"
    )
    target_include_directories(test_zwaan_ext_encode_encdec_diff PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_ext_encode_encdec_diff PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_ext_encode_encdec_diff PRIVATE zwaan_native_ext zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_ext_encode_encdec_diff PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
# [Z10F-W4-HYBRID-EXT-END]
# [Z10F-W4-MM-BEGIN]
    add_executable(test_zwaan_mm_sidecar "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_mm_sidecar.cpp")
    target_include_directories(test_zwaan_mm_sidecar PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_mm_sidecar PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_mm_sidecar PRIVATE zwaan_native_ext zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_mm_sidecar PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
# [Z10F-W4-MM-END]
# [Z10F-W4-NATIVE-EXT-BEGIN]
    add_executable(test_zwaan_spec_sidecar "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_spec_sidecar.cpp")
    target_include_directories(test_zwaan_spec_sidecar PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_spec_sidecar PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_spec_sidecar PRIVATE zwaan_native_ext zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_spec_sidecar PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
    add_executable(test_zwaan_spec_ngram "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_spec_ngram.cpp")
    target_include_directories(test_zwaan_spec_ngram PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_spec_ngram PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_spec_ngram PRIVATE zwaan_native_ext zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_spec_ngram PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
    add_executable(test_zwaan_ext_c99_abi "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_ext_c99_abi.c")
    set_target_properties(test_zwaan_ext_c99_abi PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
    target_include_directories(test_zwaan_ext_c99_abi PRIVATE "${ZWAAN_REPO_ROOT}/include")
    target_link_libraries(test_zwaan_ext_c99_abi PRIVATE ${CMAKE_DL_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_ext_c99_abi PRIVATE -Wall -Wextra -Werror -pedantic)
    endif()
# [Z10F-SPEC-C2-BEGIN]
    add_executable(test_zwaan_spec_controller
        "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_spec_controller.cpp"
        $<TARGET_OBJECTS:zwaan_spec_objs>
    )
    target_include_directories(test_zwaan_spec_controller PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_spec_controller PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_spec_controller PRIVATE zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_spec_controller PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
    add_executable(test_zwaan_spec_dflash2
        "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_spec_dflash2.cpp"
        $<TARGET_OBJECTS:zwaan_spec_objs>
    )
    target_include_directories(test_zwaan_spec_dflash2 PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_spec_dflash2 PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_spec_dflash2 PRIVATE zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_spec_dflash2 PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
# [Z10F-SPEC-C2-END]
# [Z10F-HYBRID-BEGIN]
    add_executable(test_zwaan_recurrent_tx "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_recurrent_tx.cpp")
    target_include_directories(test_zwaan_recurrent_tx PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_recurrent_tx PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_recurrent_tx PRIVATE zwaan_native_ext zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_recurrent_tx PRIVATE ${ZWAAN_WARN_FLAGS})
    endif()
# [Z10F-HYBRID-END]
    add_executable(test_zwaan_glm_elastic "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_glm_elastic.cpp")
    target_include_directories(test_zwaan_glm_elastic PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_glm_elastic PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_glm_elastic PRIVATE zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_glm_elastic PRIVATE ${ZWAAN_WARN_FLAGS} -pthread)
    endif()
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_zwaan_glm_elastic PRIVATE pthread)
    endif()
    add_executable(test_zwaan_glm_integration "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_glm_integration.cpp")
    target_include_directories(test_zwaan_glm_integration PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_glm_integration PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_glm_integration PRIVATE zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_glm_integration PRIVATE ${ZWAAN_WARN_FLAGS} -pthread)
    endif()
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_zwaan_glm_integration PRIVATE pthread)
    endif()
    add_executable(test_zwaan_glm_ownership "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_glm_ownership.cpp")
    target_include_directories(test_zwaan_glm_ownership PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_glm_ownership PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_glm_ownership PRIVATE zwaan_native_ext zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_glm_ownership PRIVATE ${ZWAAN_WARN_FLAGS} -pthread)
    endif()
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_zwaan_glm_ownership PRIVATE pthread)
    endif()
# [Z10F-W4-NATIVE-EXT-END]
    add_executable(test_zwaan_john6666_regressions "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_john6666_regressions.cpp")
    target_include_directories(test_zwaan_john6666_regressions PRIVATE
        "${ZWAAN_REPO_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_john6666_regressions PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_john6666_regressions PRIVATE zwaan_native_engine zwaan_native_runtime zwaan_native_core ggml ggml-base ${ZWAAN_PLATFORM_LIBS})
    if(NOT MSVC)
        target_compile_options(test_zwaan_john6666_regressions PRIVATE ${ZWAAN_WARN_FLAGS} -pthread)
    endif()
    if(UNIX AND NOT APPLE)
        target_link_libraries(test_zwaan_john6666_regressions PRIVATE pthread)
    endif()
endif()
