# VesSolvers.cmake -- TAUCS on CLAPACK / BLAS / f2c from the tracked sources (docs/toolchain-port.md).
#
# The close-up tools solve with TAUCS (src/flatten/sparse_solve.{h,c}: CLAUDE.md's solver doctrine). On Windows they
# linked clapack_nowrap.lib, BLAS_nowrap.lib and libf2c.lib, built once by hand from deps/clapack (the CLAPACK
# 3.1.1 Windows release) and never in git. Here they are built from the same sources with the "Release without
# wrap|x64" settings of deps/clapack's own projects, so a Linux build runs the same f2c arithmetic as SPICYBOY's
# records.
#
#   ves_f2c      F2CLIBS/libf2c: the projects' 154 files (the directory less arithchk, ftell64_, pow_qq, qbitbits,
#                qbitshft)
#   ves_blas     BLAS/SRC: the project's 142 files (less csrot, drotm, drotmg, dsdot, sdsdot, srotm, srotmg, zdrot)
#   ves_clapack  SRC: all 1,357 files
#   ves_taucs    deps/taucs: the wrappers ink_closeup.vcxproj lists, genmmd, the stubs
#
# 64-bit Linux: f2c's integer is `long` in CLAPACK 3.1.1, 64 bits under LP64 while TAUCS passes int*. The tracked
# f2c.h copies (identical, five of them, found by quoted includes) and libf2c's arith.h select 32-bit types under
# __LP64__ (2026-10-13); MSVC (LLP64) never defines it, so the Windows build is unchanged.
include_guard(GLOBAL)

set(_cl ${PROJECT_SOURCE_DIR}/deps/clapack)

file(GLOB _f2c_src ${_cl}/F2CLIBS/libf2c/*.c)
list(FILTER _f2c_src EXCLUDE REGEX "/(arithchk|ftell64_|pow_qq|qbitbits|qbitshft)\\.c$")
file(GLOB _blas_src ${_cl}/BLAS/SRC/*.c)
list(FILTER _blas_src EXCLUDE REGEX "/(csrot|drotm|drotmg|dsdot|sdsdot|srotm|srotmg|zdrot)\\.c$")
file(GLOB _lapack_src ${_cl}/SRC/*.c)

set(_cl_defs USE_CLOCK NO_ONEXIT)
if(WIN32)
  list(APPEND _cl_defs MSDOS)
endif()

add_library(ves_f2c STATIC ${_f2c_src})
target_include_directories(ves_f2c PUBLIC ${_cl}/INCLUDE PRIVATE ${_cl}/F2CLIBS)
target_compile_definitions(ves_f2c PRIVATE ${_cl_defs})

add_library(ves_blas STATIC ${_blas_src})
target_include_directories(ves_blas PUBLIC ${_cl}/INCLUDE)
target_compile_definitions(ves_blas PRIVATE ${_cl_defs} NO_BLAS_WRAP)
target_link_libraries(ves_blas PUBLIC ves_f2c)

add_library(ves_clapack STATIC ${_lapack_src})
target_include_directories(ves_clapack PUBLIC ${_cl}/INCLUDE)
target_compile_definitions(ves_clapack PRIVATE ${_cl_defs} NO_BLAS_WRAP)
target_link_libraries(ves_clapack PUBLIC ves_blas ves_f2c)

foreach(t ves_f2c ves_blas ves_clapack)
  if(MSVC)
    target_compile_definitions(${t} PRIVATE _CRT_SECURE_NO_DEPRECATE _CRT_NONSTDC_NO_DEPRECATE)
    target_compile_options(${t} PRIVATE /W0)
    # the static CRT (/MT), as the *_nowrap libraries SPICYBOY linked were built (hence ink_closeup's
    # /NODEFAULTLIB:LIBCMT); under /MD the UCRT's dllimport isatty clashes with libf2c's own declaration (fio.h)
    set_property(TARGET ${t} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
  else()
    # f2c output: no warnings worth reading; keep the arithmetic as MSVC compiles it (no FMA contraction)
    target_compile_options(${t} PRIVATE -w -ffp-contract=off)
    target_link_libraries(${t} PUBLIC m)
  endif()
endforeach()

set(_tc ${PROJECT_SOURCE_DIR}/deps/taucs)
set(_tw ${_tc}/build/wrap)
add_library(ves_taucs STATIC
  ${_tw}/taucs_complex_GEN.c ${_tw}/taucs_complex_D.c ${_tw}/taucs_logging_GEN.c ${_tw}/taucs_timer_GEN.c
  ${_tw}/taucs_malloc_GEN.c ${_tw}/taucs_ccs_base_GEN.c ${_tw}/taucs_ccs_base_D.c ${_tw}/taucs_vec_base_GEN.c
  ${_tw}/taucs_vec_base_D.c ${_tw}/taucs_ccs_ops_GEN.c ${_tw}/taucs_ccs_ops_D.c ${_tw}/taucs_ccs_order_GEN.c
  ${_tw}/taucs_sn_llt_GEN.c ${_tw}/taucs_sn_llt_D.c ${_tw}/taucs_ccs_factor_llt_GEN.c ${_tw}/taucs_ccs_factor_llt_D.c
  ${_tw}/taucs_ccs_solve_llt_GEN.c ${_tw}/taucs_ccs_solve_llt_D.c ${_tw}/taucs_iter_D.c ${_tw}/taucs_linsolve_GEN.c
  ${_tc}/external/src/genmmd.c ${_tc}/build/taucs_stubs.c)
target_include_directories(ves_taucs PUBLIC ${_tc}/src ${_tc}/build ${_tc}/external/src)
target_link_libraries(ves_taucs PUBLIC ves_clapack ves_blas ves_f2c)
if(MSVC)
  target_compile_definitions(ves_taucs PRIVATE _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
  target_compile_options(ves_taucs PRIVATE /W0)
else()
  target_compile_options(ves_taucs PRIVATE -w -ffp-contract=off)
endif()
