# VesDeps.cmake -- the toolchain's third-party libraries from deps/src (docs/toolchain-port.md).
#
# One build on Windows and Linux (toolchain port, 2026-10-13). Before it, a new machine built tiff.lib and zs.lib by
# hand with the libraries' own CMake, which fails on a fresh clone: the vendored zlib (taken from zlib's git) ships
# only zconf.h.in, and libtiff's CMake wants a build/ folder the repo's build/ ignore rule kept out of git. So the
# libraries are compiled here directly, with configuration headers generated into the build tree:
#
#   ves_zlib    zlib 1.3.x                     (VES_SYSTEM_DEPS: the system ZLIB::ZLIB instead, where found)
#   ves_tiff    libtiff 4.7.1: deflate, LZW, PackBits, CCITT, LogLuv, NeXT, ThunderScan; no JPEG/LZMA/ZSTD/WebP
#               (VES_SYSTEM_DEPS: the system TIFF::TIFF instead, where found)
#   ves_imgui   Dear ImGui 1.91.5 core; the platform backends are added by the GUI targets
#
# VES_SYSTEM_DEPS = OFF (vendored, the Windows default), ON (system packages, required) or AUTO (system where found,
# else vendored: the Linux default; the worker has zlib but no libtiff headers).

include(CheckIncludeFile)
include(CheckSymbolExists)

set(VES_SRC_DEPS ${PROJECT_SOURCE_DIR}/deps/src)

# ------------------------------------------------------------------------------------------------------------ zlib
set(_ves_zlib_system OFF)
if(NOT VES_SYSTEM_DEPS STREQUAL "OFF")
  find_package(ZLIB QUIET)
  if(ZLIB_FOUND)
    set(_ves_zlib_system ON)
  elseif(VES_SYSTEM_DEPS STREQUAL "ON")
    message(FATAL_ERROR "VES_SYSTEM_DEPS=ON but no system zlib (Debian/Ubuntu: zlib1g-dev)")
  endif()
endif()
if(_ves_zlib_system)
  add_library(ves_zlib INTERFACE)
  target_link_libraries(ves_zlib INTERFACE ZLIB::ZLIB)
  message(STATUS "zlib: system (${ZLIB_LIBRARIES})")
else()
  set(_z ${VES_SRC_DEPS}/zlib)
  # zlib's release tarballs ship zconf.h; its git (our copy) ships zconf.h.in, the same text
  configure_file(${_z}/zconf.h.in ${CMAKE_CURRENT_BINARY_DIR}/ves_zlib/zconf.h COPYONLY)
  add_library(ves_zlib STATIC
    ${_z}/adler32.c ${_z}/compress.c ${_z}/crc32.c ${_z}/deflate.c ${_z}/gzclose.c ${_z}/gzlib.c ${_z}/gzread.c
    ${_z}/gzwrite.c ${_z}/infback.c ${_z}/inffast.c ${_z}/inflate.c ${_z}/inftrees.c ${_z}/trees.c ${_z}/uncompr.c
    ${_z}/zutil.c)
  target_include_directories(ves_zlib PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/ves_zlib ${_z})
  if(MSVC)
    target_compile_definitions(ves_zlib PRIVATE _CRT_SECURE_NO_DEPRECATE _CRT_NONSTDC_NO_DEPRECATE)
    target_compile_options(ves_zlib PRIVATE /W0)
  else()
    target_compile_definitions(ves_zlib PRIVATE HAVE_UNISTD_H _LARGEFILE64_SOURCE=1)
    target_compile_options(ves_zlib PRIVATE -w)
  endif()
  message(STATUS "zlib: vendored (deps/src/zlib)")
endif()

# ------------------------------------------------------------------------------------------------------------ libtiff
set(_ves_tiff_system OFF)
if(NOT VES_SYSTEM_DEPS STREQUAL "OFF")
  find_package(TIFF QUIET)
  if(TIFF_FOUND)
    set(_ves_tiff_system ON)
  elseif(VES_SYSTEM_DEPS STREQUAL "ON")
    message(FATAL_ERROR "VES_SYSTEM_DEPS=ON but no system libtiff (Debian/Ubuntu: libtiff-dev)")
  endif()
endif()
if(_ves_tiff_system)
  add_library(ves_tiff INTERFACE)
  target_link_libraries(ves_tiff INTERFACE TIFF::TIFF)
  message(STATUS "libtiff: system (${TIFF_LIBRARIES})")
else()
  set(_t ${VES_SRC_DEPS}/tiff-4.7.1/libtiff)
  set(_tb ${CMAKE_CURRENT_BINARY_DIR}/ves_tiff)
  # tif_config.h and tiffconf.h from libtiff's own templates. tif_config.h includes "tiffconf.h" from its own folder
  # (this build tree), so libtiff compiles against the generated one; a consumer's tiff.h finds the checked-in
  # tiffconf.h beside it, which must agree on the public types (TIFF_SSIZE_T: 64-bit on 64-bit targets)
  check_include_file(unistd.h HAVE_UNISTD_H)
  check_include_file(strings.h HAVE_STRINGS_H)
  check_include_file(io.h HAVE_IO_H)
  check_include_file(fcntl.h HAVE_FCNTL_H)
  check_include_file(sys/types.h HAVE_SYS_TYPES_H)
  check_include_file(assert.h HAVE_ASSERT_H)
  if(NOT WIN32)
    set(HAVE_FSEEKO 1)
    set(HAVE_MMAP 1)
  else()
    set(USE_WIN32_FILEIO 1)
    set(HAVE_SETMODE 1)
  endif()
  set(PACKAGE_NAME "LibTIFF Software")
  set(PACKAGE_BUGREPORT "tiff@lists.osgeo.org")
  set(PACKAGE_TARNAME "tiff")
  set(PACKAGE_URL "https://libtiff.gitlab.io/libtiff/")
  math(EXPR SIZEOF_SIZE_T "${CMAKE_SIZEOF_VOID_P}")
  set(STRIP_SIZE_DEFAULT 8192)
  set(TIFF_MAX_DIR_COUNT 1048576)
  set(LIBJPEG_12_PATH "")
  foreach(b 8 16 32 64)
    set(TIFF_INT${b}_T int${b}_t)
    set(TIFF_UINT${b}_T uint${b}_t)
  endforeach()
  if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(TIFF_SSIZE_T int64_t)
  else()
    set(TIFF_SSIZE_T int32_t)
  endif()
  set(HAVE_IEEEFP 1)
  set(HOST_BIG_ENDIAN 0)
  foreach(v CCITT_SUPPORT LOGLUV_SUPPORT LZW_SUPPORT NEXT_SUPPORT PACKBITS_SUPPORT THUNDER_SUPPORT ZIP_SUPPORT
            STRIPCHOP_DEFAULT SUBIFD_SUPPORT DEFAULT_EXTRASAMPLE_AS_ALPHA CHECK_JPEG_YCBCR_SUBSAMPLING MDI_SUPPORT)
    set(${v} 1)
  endforeach()
  configure_file(${_t}/tif_config.h.cmake.in ${_tb}/tif_config.h @ONLY)
  configure_file(${_t}/tiffconf.h.cmake.in ${_tb}/tiffconf.h @ONLY)
  set(_tsrc tif_aux tif_close tif_codec tif_color tif_compress tif_dir tif_dirinfo tif_dirread tif_dirwrite
            tif_dumpmode tif_error tif_extension tif_fax3 tif_fax3sm tif_flush tif_getimage tif_hash_set tif_luv tif_lzw
            tif_next tif_open tif_packbits tif_predict tif_print tif_read tif_strip tif_swab tif_thunder tif_tile
            tif_version tif_warning tif_write tif_zip)
  if(WIN32)
    list(APPEND _tsrc tif_win32)
  else()
    list(APPEND _tsrc tif_unix)
  endif()
  list(TRANSFORM _tsrc PREPEND ${_t}/)
  list(TRANSFORM _tsrc APPEND .c)
  add_library(ves_tiff STATIC ${_tsrc})
  target_include_directories(ves_tiff PRIVATE ${_tb} PUBLIC ${_t})
  target_link_libraries(ves_tiff PUBLIC ves_zlib)
  if(MSVC)
    target_compile_definitions(ves_tiff PRIVATE _CRT_SECURE_NO_DEPRECATE _CRT_NONSTDC_NO_DEPRECATE)
    target_compile_options(ves_tiff PRIVATE /W0)
  else()
    target_compile_options(ves_tiff PRIVATE -w)
    target_link_libraries(ves_tiff PUBLIC m)
  endif()
  message(STATUS "libtiff: vendored (deps/src/tiff-4.7.1)")
endif()

# --------------------------------------------------------------------------------------------------------- Clipper2
# polygon booleans for the hole fill (src/holefill/clipper2_wrap.cpp); Clipper2Z = the same with a Z per point
# (USINGZ). The mesher's vcxprojs link Clipper2.lib / Clipper2Z.lib: ves_msbuild_deps copies these there.
set(_cl ${VES_SRC_DEPS}/Clipper2/CPP/Clipper2Lib)
set(_cl_src ${_cl}/src/clipper.engine.cpp ${_cl}/src/clipper.offset.cpp ${_cl}/src/clipper.rectclip.cpp
            ${_cl}/src/clipper.triangulation.cpp)
foreach(_v ves_clipper2 ves_clipper2z)
  add_library(${_v} STATIC ${_cl_src})
  target_include_directories(${_v} PUBLIC ${_cl}/include)
  target_compile_features(${_v} PUBLIC cxx_std_17)
  if(MSVC)
    target_compile_options(${_v} PRIVATE /W0)
  else()
    target_compile_options(${_v} PRIVATE -w)
  endif()
endforeach()
target_compile_definitions(ves_clipper2z PUBLIC USINGZ)

# ------------------------------------------------------------------------------------------------------------ ImGui
set(_im ${VES_SRC_DEPS}/imgui-1.91.5)
add_library(ves_imgui STATIC ${_im}/imgui.cpp ${_im}/imgui_draw.cpp ${_im}/imgui_tables.cpp ${_im}/imgui_widgets.cpp)
target_include_directories(ves_imgui PUBLIC ${_im} ${_im}/backends)
target_compile_features(ves_imgui PUBLIC cxx_std_17)
