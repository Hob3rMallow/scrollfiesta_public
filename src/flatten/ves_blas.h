#ifndef VES_BLAS_INCLUDED
#define VES_BLAS_INCLUDED

/* ves_blas.c defines the BLAS symbols dgemm_, dtrsm_, dsyrk_ and dgemv_ (f2c
 * calling convention) for TAUCS, bit-identical to deps/clapack/TS and faster.
 * Bitwise comparison against that reference: 0 on pass. */
int VesBlas_selftest(void);

#endif
