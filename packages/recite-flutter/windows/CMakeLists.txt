# The Flutter tooling requires that developers have a version of Visual Studio
# installed that includes CMake 3.14 or later. You should not increase this
# version, as doing so will cause the plugin to fail to compile for some
# customers of the plugin.
cmake_minimum_required(VERSION 3.14)

set(PROJECT_NAME "recite_flutter")
project(${PROJECT_NAME} LANGUAGES C)

# Bundle the prebuilt native library if present in windows/recite_core.dll.
# Built via `tool/build_native.sh windows` (or `host` on Windows).
set(RECITE_CORE_DLL "${CMAKE_CURRENT_SOURCE_DIR}/recite_core.dll")
if(EXISTS "${RECITE_CORE_DLL}")
  set(recite_flutter_bundled_libraries
    "${RECITE_CORE_DLL}"
    PARENT_SCOPE
  )
else()
  set(recite_flutter_bundled_libraries
    ""
    PARENT_SCOPE
  )
endif()
