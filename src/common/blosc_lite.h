#ifndef BLOSC_LITE_INCLUDED
#define BLOSC_LITE_INCLUDED

#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * blosc_lite.h -- a decoder for the Blosc frames numcodecs writes into zarr v2 chunks (c-blosc 1.x format: the
 * 16-byte header, block starts, per-block streams split by typesize unless the header says otherwise, LZ4 or
 * stored blocks, byte shuffle). The close-up renders' layers zarrs are written this way (cname lz4); other
 * compressors (blosclz, zstd, zlib, snappy) and bit shuffle are refused, never misread. No dependency: the LZ4
 * block format is decoded here. 2026-10-28 (the close-up stage's append in C; c-blosc2 is not vendored).
 * ==========================================================================*/

/* The decoded size a frame declares (its header), or -1 when it is no Blosc frame. */
int BloscLite_nbytes(const uint8_t *src, size_t srclen, size_t *nbytes);

/* Decode one frame into dst (dstcap bytes, at least the declared size). 0, or -1 for a corrupt, truncated or
 * unsupported frame (*why: a static reason when not NULL). */
int BloscLite_decode(const uint8_t *src, size_t srclen, uint8_t *dst, size_t dstcap, const char **why);

int BloscLite_selftest(void);

#endif
