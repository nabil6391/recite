# The Flutter tooling requires that developers have CMake 3.10 or later
# installed. You should not increase this version, as doing so will cause
# the plugin to fail to compile for some customers of the plugin.
cmake_minimum_required(VERSION 3.10)

set(PROJECT_NAME "recite_flutter")
project(${PROJECT_NAME} LANGUAGES C)

# Bundle the prebuilt native library if present in linux/librecite_core.so.
# Built via `tool/build_native.sh linux` (or `host` on Linux).
set(RECITE_CORE_LIB "${CMAKE_CURRENT_SOURCE_DIR}/librecite_core.so")
if(EXISTS "${RECITE_CORE_LIB}")
  set(recite_flutter_bundled_libraries
    "${RECITE_CORE_LIB}"
    PARENT_SCOPE
  )
else()
  set(recite_flutter_bundled_libraries
    ""
    PARENT_SCOPE
  )
endif()
