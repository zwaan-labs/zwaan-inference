# Optional C++ verification & benchmark targets (enabled with -DZWAAN_BUILD_TESTS=ON).
# Ensures Ninja/Make automatically tracks internal header/struct layout changes and rebuilds tests.

function(zwaan_add_native_cpp_test target_name src_file)
    add_executable(${target_name} "${src_file}")
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ZWAAN_REPO_ROOT}/include"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(${target_name} PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(${target_name} PRIVATE zwaan_native_runtime zwaan_native_core ggml ggml-base ${CMAKE_DL_LIBS} ${ZWAAN_PLATFORM_LIBS})
    target_compile_options(${target_name} PRIVATE ${ZWAAN_WARN_FLAGS})
    if(NOT WIN32)
        set_target_properties(${target_name} PROPERTIES
            BUILD_RPATH "${ZWAAN_OUTPUT_DIR};${ZWAAN_GGML_LIB_DIR}"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()
endfunction()

zwaan_add_native_cpp_test(test_zwaan_z4_hybrid "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z4_hybrid.cpp")
zwaan_add_native_cpp_test(test_zwaan_z43_moe_qsa "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z43_moe_qsa.cpp")
zwaan_add_native_cpp_test(test_zwaan_z4_hetero_kv "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z4_hetero_kv.cpp")
zwaan_add_native_cpp_test(test_zwaan_z4_architectures "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z4_architectures.cpp")
zwaan_add_native_cpp_test(test_zwaan_cuda_graph_stress "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_cuda_graph_stress.cpp")
zwaan_add_native_cpp_test(test_zwaan_expert_cache "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_expert_cache.cpp")
zwaan_add_native_cpp_test(test_zwaan_moe_split_groups "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_moe_split_groups.cpp")
zwaan_add_native_cpp_test(test_zwaan_swa_ring "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_swa_ring.cpp")
zwaan_add_native_cpp_test(test_zwaan_prefill_opt "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_prefill_opt.cpp")
zwaan_add_native_cpp_test(test_zwaan_expert_cache_gpu "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_expert_cache_gpu.cpp")
zwaan_add_native_cpp_test(test_zwaan_expert_cache_hardening_gpu "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_expert_cache_hardening_gpu.cpp")
zwaan_add_native_cpp_test(test_zwaan_cpu_isa "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_cpu_isa.cpp")
zwaan_add_native_cpp_test(test_zwaan_cpu_threadpool "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_cpu_threadpool.cpp")
zwaan_add_native_cpp_test(test_zwaan_z10b_kernels "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z10b_kernels.cpp")
zwaan_add_native_cpp_test(test_zwaan_z10b_d04_d10 "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z10b_d04_d10.cpp")
# [Z10F-NATIVE-BEGIN]
zwaan_add_native_cpp_test(test_zwaan_z10f_adaptive_serving "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z10f_adaptive_serving.cpp")
zwaan_add_native_cpp_test(test_zwaan_r1_policy_parity_vectors "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_r1_policy_parity_vectors.cpp")
zwaan_add_native_cpp_test(test_zwaan_r2_policy_concurrency "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_r2_policy_concurrency.cpp")
target_link_libraries(test_zwaan_r2_policy_concurrency PRIVATE zwaan_native_engine)
zwaan_add_native_cpp_test(test_zwaan_o3_o5_perf "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_o3_o5_perf.cpp")
zwaan_add_native_cpp_test(test_zwaan_reset_determinism "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_reset_determinism.cpp")
if(UNIX AND NOT APPLE)
    target_link_libraries(test_zwaan_r2_policy_concurrency PRIVATE pthread)
endif()
# [Z10F-NATIVE-END]
zwaan_add_native_cpp_test(test_zwaan_repack_loader "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_repack_loader.cpp")
target_include_directories(test_zwaan_repack_loader PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(test_zwaan_repack_loader PRIVATE zwaan_native_engine)
zwaan_add_native_cpp_test(test_zwaan_mixed_kv_dtype "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_mixed_kv_dtype.cpp")
zwaan_add_native_cpp_test(test_zwaan_ple_storage "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_ple_storage.cpp")
if(NOT WIN32)
    zwaan_add_native_cpp_test(test_zwaan_z8_tokenizer "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z8_tokenizer.cpp")
    zwaan_add_native_cpp_test(test_zwaan_z8_arch_expansion "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_z8_arch_expansion.cpp")
    target_link_libraries(test_zwaan_z8_arch_expansion PRIVATE zwaan_native_engine)
# [Z10F-DENSE-BEGIN]
    zwaan_add_native_cpp_test(test_zwaan_arch_dense_moe_expanded "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_arch_dense_moe_expanded.cpp")
    target_link_libraries(test_zwaan_arch_dense_moe_expanded PRIVATE zwaan_native_engine)
# [Z10F-DENSE-END]
# [Z10F-C2-DENSE-BEGIN]
    zwaan_add_native_cpp_test(test_zwaan_arch_extra "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_arch_extra.cpp")
    target_link_libraries(test_zwaan_arch_extra PRIVATE zwaan_native_engine)
# [Z10F-C2-DENSE-END]
# [Z10F-W4-DENSE-BEGIN]
    zwaan_add_native_cpp_test(test_zwaan_arch_zero_abi "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_arch_zero_abi.cpp")
    target_link_libraries(test_zwaan_arch_zero_abi PRIVATE zwaan_native_engine)
# [Z10F-W4-DENSE-END]
    zwaan_add_native_cpp_test(z8_eval_metrics "${ZWAAN_REPO_ROOT}/tools/validation/z8_eval_metrics.cpp")
    target_link_libraries(z8_eval_metrics PRIVATE zwaan_native_engine)
endif()
if(UNIX AND NOT APPLE)
    add_executable(test_zwaan_repack_rollback
        "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_repack_rollback.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/zwaan_weight_loader.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/zwaan_repack_loader.cpp"
    )
    target_include_directories(test_zwaan_repack_rollback PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include_internal"
        "${ZWAAN_REPO_ROOT}/include"
        "${ZWAAN_GGML_INCLUDE_DIR}"
    )
    target_link_directories(test_zwaan_repack_rollback PRIVATE "${ZWAAN_GGML_LIB_DIR}" "${ZWAAN_GGML_IMPORT_LIB_DIR}")
    target_link_libraries(test_zwaan_repack_rollback PRIVATE zwaan_native_runtime zwaan_native_core ggml ggml-base ${CMAKE_DL_LIBS} ${ZWAAN_PLATFORM_LIBS})
    target_link_options(test_zwaan_repack_rollback PRIVATE "-Wl,--wrap=ggml_backend_tensor_alloc")
    target_compile_options(test_zwaan_repack_rollback PRIVATE ${ZWAAN_WARN_FLAGS})
    set_target_properties(test_zwaan_repack_rollback PROPERTIES
        BUILD_RPATH "${ZWAAN_OUTPUT_DIR};${ZWAAN_GGML_LIB_DIR}"
        INSTALL_RPATH "$ORIGIN"
    )
endif()
zwaan_add_native_cpp_test(z5_native_bench "${ZWAAN_REPO_ROOT}/tools/bench/z5_native_bench.cpp")
zwaan_add_native_cpp_test(z10f_s2_diag "${ZWAAN_REPO_ROOT}/tools/validation/z10f_s2_diag.cpp")
target_include_directories(z10f_s2_diag PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(z10f_s2_diag PRIVATE zwaan_native_ext zwaan_native_engine)
# [Z10F-C3-NATIVE-BEGIN]
zwaan_add_native_cpp_test(test_zwaan_kv_codec_eval "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_kv_codec_eval.cpp")
# [Z10F-C3-NATIVE-END]
# [Z10F-A2-NATIVE-BEGIN]
zwaan_add_native_cpp_test(zwaan_dense_q40_bench "${ZWAAN_REPO_ROOT}/tools/bench/zwaan_dense_q40_bench.cpp")
# [Z10F-A2-NATIVE-END]
# [Z10F-W4-NATIVE-BEGIN]
zwaan_add_native_cpp_test(test_zwaan_latent_paged_kv "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_latent_paged_kv.cpp")
# [Z10F-W4-NATIVE-END]

add_executable(test_zwaan_c99_abi "${ZWAAN_REPO_ROOT}/tests/cpp/test_zwaan_c99_abi.c")
set_target_properties(test_zwaan_c99_abi PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
target_include_directories(test_zwaan_c99_abi PRIVATE "${ZWAAN_REPO_ROOT}/include")
target_link_libraries(test_zwaan_c99_abi PRIVATE ${CMAKE_DL_LIBS})
if(NOT MSVC)
    target_compile_options(test_zwaan_c99_abi PRIVATE -Wall -Wextra -Werror)
endif()
