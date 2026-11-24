/* Two independent FP64 lanes for the exact BLAS kernels. The build disables
 * contraction so a vector multiply followed by an add rounds twice. */
#ifndef VES_BLAS_SIMD_H
#define VES_BLAS_SIMD_H

#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define VES_BLAS_SIMD2 1
typedef __m128d VbDouble2;
#define vb_load2   _mm_loadu_pd
#define vb_store2  _mm_storeu_pd
#define vb_add2    _mm_add_pd
#define vb_sub2    _mm_sub_pd
#define vb_mul2    _mm_mul_pd
#define vb_splat2  _mm_set1_pd
#define vb_zero2   _mm_setzero_pd
#define vb_hilo2   _mm_set_pd
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define VES_BLAS_SIMD2 1
typedef float64x2_t VbDouble2;
#define vb_load2   vld1q_f64
#define vb_store2  vst1q_f64
#define vb_add2    vaddq_f64
#define vb_sub2    vsubq_f64
#define vb_mul2    vmulq_f64
#define vb_splat2  vdupq_n_f64
#define vb_zero2() vdupq_n_f64(0.)
static inline VbDouble2 vb_hilo2(double hi, double lo)
{
    return vsetq_lane_f64(hi, vdupq_n_f64(lo), 1);
}
#else
#define VES_BLAS_SIMD2 0
#endif

#endif
