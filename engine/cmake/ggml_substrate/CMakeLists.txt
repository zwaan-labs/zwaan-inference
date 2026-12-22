cmake_minimum_required(VERSION 3.18)
# Standalone wrapper so ggml/ embedded inside llama.cpp builds cleanly with
# GGML_STANDALONE=OFF (no tests/, examples/, ggml.pc.in, or llama.cpp sources).
project(zwaan_ggml_substrate LANGUAGES C CXX)

set(ZWAAN_GGML_SRC_DIR "" CACHE PATH "Path to isolated ggml/ directory")
if(NOT EXISTS "${ZWAAN_GGML_SRC_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Set -DZWAAN_GGML_SRC_DIR=/path/to/ggml")
endif()

# Emit core libggml*.so and GGML_BACKEND_DL plugins (libggml-cpu.so, libggml-cuda.so)
# into a single directory so $ORIGIN RPATH and wheel packaging never split libraries.
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# Ensure split CUDA plugin wheels (`zwaan_cuda/_lib/libggml-cuda.so`) can also resolve
# `zwaan/_lib/libggml-base.so.1` via relative $ORIGIN RPATH without duplicating libggml-base.
if(GGML_CUDA AND CMAKE_INSTALL_RPATH STREQUAL "$ORIGIN")
    set(CMAKE_INSTALL_RPATH "$ORIGIN:$ORIGIN/../../zwaan/_lib")
endif()

# On macOS, use relocatable @rpath / @loader_path install names instead of Linux $ORIGIN.
if(APPLE)
    set(CMAKE_MACOSX_RPATH ON)
    set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
    set(CMAKE_INSTALL_NAME_DIR "@rpath")
    if(NOT CMAKE_INSTALL_RPATH OR CMAKE_INSTALL_RPATH STREQUAL "$ORIGIN")
        set(CMAKE_INSTALL_RPATH "@loader_path")
    endif()
endif()

add_subdirectory("${ZWAAN_GGML_SRC_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ggml")
