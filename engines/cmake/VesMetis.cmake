# VesMetis.cmake -- METIS 5.2.1 and GKlib from the vendored, unmodified sources in deps/src (pinned by
# deps/material_metis_vendor.json; scripts/assemble/vendor_material_metis.py --verify checks every byte).
#
# sheet_assemble orders its large SPD systems by nested dissection (src/flatten/sparse_solve.c, SPARSE_ORDER_ND; 2026-11-19,
# lqa24). Its .vcxproj links metis.lib and gklib.lib from deps/lib/win64/Release, where ves_msbuild_deps copies these
# targets; the Linux engine build maps the two names to them (cmake/VesVcxproj.cmake). The settings are the material
# hierarchy pilot's (scripts/assemble/material_hierarchy_pilot/metis.cmake on its branch): 64-bit indices and reals, handed
# to every user of ves_metis; GKlib's own random generator; on MSVC GKlib's regex and __declspec(thread), on Linux the
# system regex. Linux compiles them as the engines are compiled (no FMA contraction, signed char, wrapping overflow).
include_guard(GLOBAL)

set(_ves_metis ${CMAKE_CURRENT_LIST_DIR}/../../deps/src/metis-5.2.1)
set(_ves_gklib ${CMAKE_CURRENT_LIST_DIR}/../../deps/src/gklib-3b7d61b)
file(GLOB _ves_gklib_src ${_ves_gklib}/src/*.c)
file(GLOB _ves_metis_src ${_ves_metis}/libmetis/*.c)
# (2026-11-19, lqa25) GKlib's random.c keeps the generator's state in one static array, the only GKlib state METIS shares
# between threads; src/flatten/metis_random_tls.c is the same code with the state per thread, so sheet_assemble's worker
# threads can order their systems concurrently (src/flatten/sparse_solve.c). The vendored file stays unmodified.
list(REMOVE_ITEM _ves_gklib_src ${_ves_gklib}/src/random.c)
list(APPEND _ves_gklib_src ${CMAKE_CURRENT_LIST_DIR}/../../src/flatten/metis_random_tls.c)

add_library(ves_gklib STATIC ${_ves_gklib_src})
target_include_directories(ves_gklib PUBLIC ${_ves_gklib}/include)
target_compile_definitions(ves_gklib PRIVATE USE_GKRAND NDEBUG NDEBUG2 _CRT_SECURE_NO_WARNINGS)
if(MSVC)
  target_compile_definitions(ves_gklib PUBLIC "__thread=__declspec(thread)" USE_GKREGEX)
else()
  target_compile_definitions(ves_gklib PRIVATE LINUX HAVE_GETLINE HAVE_REGEX_H)
  target_link_libraries(ves_gklib PUBLIC m)
endif()

add_library(ves_metis STATIC ${_ves_metis_src})
target_include_directories(ves_metis PUBLIC ${_ves_metis}/include PRIVATE ${_ves_metis}/libmetis)
target_compile_definitions(ves_metis PUBLIC IDXTYPEWIDTH=64 REALTYPEWIDTH=64 PRIVATE NDEBUG NDEBUG2 _CRT_SECURE_NO_WARNINGS)
target_link_libraries(ves_metis PUBLIC ves_gklib)

foreach(t ves_gklib ves_metis)
  if(MSVC)
    target_compile_options(${t} PRIVATE /W0)
  else()
    target_compile_options(${t} PRIVATE -w -ffp-contract=off -fsigned-char -fno-strict-aliasing -fwrapv)
  endif()
endforeach()
