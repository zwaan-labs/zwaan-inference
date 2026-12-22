# On macOS, use relocatable @rpath / @loader_path install names instead of Linux $ORIGIN.
# Isolated here so Apple-only substrate edits do not invalidate Linux or Windows CUDA cache keys.
set(CMAKE_MACOSX_RPATH ON)
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
set(CMAKE_INSTALL_NAME_DIR "@rpath")
if(NOT CMAKE_INSTALL_RPATH OR CMAKE_INSTALL_RPATH STREQUAL "$ORIGIN")
    set(CMAKE_INSTALL_RPATH "@loader_path")
endif()
