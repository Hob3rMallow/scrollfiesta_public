# The global close-up engine of record (global_closeup_20261214_preserved_565f185d, "Global 5"), built as its record
# was: the development tree's CMake targets of 2026-12-14 (global_closeup, global_closeup_pixels, global_closeup_layers) over
# the solver libraries of VesSolvers.cmake. engines/build.py stages this recipe and runs it; on Windows x64 with
# VS 2022 every object compiles identical to the record build's own, apart from the source paths compiled into it
# (docs/GLOBAL_CLOSEUP.md).
cmake_minimum_required(VERSION 3.21)
project(global_closeup_record LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
foreach(cfg "" _RELEASE _DEBUG _RELWITHDEBINFO _MINSIZEREL)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY${cfg} ${CMAKE_BINARY_DIR}/bin)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY${cfg} ${CMAKE_BINARY_DIR}/bin)
endforeach()
if(MSVC)
  add_compile_options(/MP)
endif()

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
if(NOT RECORD_MODULES)
  message(FATAL_ERROR "Configure through engines/build.py global_closeup (it passes RECORD_MODULES)")
endif()
include(${RECORD_MODULES}/VesSolvers.cmake)

set(S ${PROJECT_SOURCE_DIR}/src)
set(_c_common ${S}/common/arena.c ${S}/common/except.c ${S}/common/ves_platform.c)
function(ves_c_tool name)
  add_executable(${name} ${ARGN})
  target_include_directories(${name} PRIVATE ${S} ${PROJECT_SOURCE_DIR}/deps/include)
  if(MSVC)
    target_compile_definitions(${name} PRIVATE NDEBUG _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE WIN32 _WINDOWS)
    target_compile_options(${name} PRIVATE /W4)
  else()
    # the C tools' POSIX branches (src/common/ves_platform.h); MSVC's /fp:precise contracts nothing, so neither
    # does GCC
    target_compile_definitions(${name} PRIVATE NDEBUG _POSIX_C_SOURCE=200809L _DEFAULT_SOURCE _FILE_OFFSET_BITS=64)
    target_compile_options(${name} PRIVATE -ffp-contract=off)
    target_link_libraries(${name} PRIVATE m ${CMAKE_DL_LIBS} Threads::Threads)
  endif()
endfunction()

# Parallelism is across independent close-ups. Do not nest the fitter's OpenMP loops.
ves_c_tool(global_closeup ${S}/tools/global_closeup/fit.cpp ${S}/tools/global_closeup/mesh_io.c
  ${S}/flatten/closeup_surface.c ${S}/flatten/slim_refine.c ${S}/flatten/sparse_solve.c
  ${S}/remesh/intersection_cleanup.c
  ${S}/common/mesh_bin.c ${S}/common/zarr_u8.c ${S}/common/strip_layout.c ${_c_common})
target_link_libraries(global_closeup PRIVATE ves_taucs)
target_compile_definitions(global_closeup PRIVATE VES_MESH_BIN_IO_LIMIT=8388608)
# Pixel contacts of two charts (global_closeup_join_sides.py, the preserved-joins verifier).
add_library(global_closeup_pixels SHARED EXCLUDE_FROM_ALL ${S}/tools/global_closeup/pixel_contacts.cpp)
target_link_libraries(global_closeup_pixels PRIVATE OpenMP::OpenMP_CXX)
target_compile_features(global_closeup_pixels PRIVATE cxx_std_17)
add_dependencies(global_closeup global_closeup_pixels)
if(MSVC)
  target_compile_options(global_closeup_pixels PRIVATE /fp:precise)
  target_sources(global_closeup PRIVATE ${S}/tools/global_closeup/heap.manifest)
  target_link_options(global_closeup PRIVATE /NODEFAULTLIB:LIBCMT)
  # The native layer renderer for global atlases, x64 Windows only.
  if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM")
    add_library(global_closeup_layers SHARED EXCLUDE_FROM_ALL ${S}/tools/global_closeup/layers.cpp)
    add_dependencies(global_closeup global_closeup_layers)
    target_link_libraries(global_closeup_layers PRIVATE OpenMP::OpenMP_CXX)
    target_compile_options(global_closeup_layers PRIVATE /arch:AVX2 /fp:precise)
  endif()
endif()
