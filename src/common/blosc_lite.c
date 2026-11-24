/* blosc_lite.c -- Blosc (c-blosc 1.x frames, as numcodecs writes them) decoding: LZ4 blocks and byte shuffle.
 * See blosc_lite.h. Header layout (c-blosc README_HEADER): version, versionlz, flags, typesize, nbytes, blocksize,
 * cbytes (little-endian int32s); flags bit 0 byte shuffle, bit 1 stored (memcpyed), bit 2 bit shuffle, bit 4 the
 * blocks' streams are not split by typesize, bits 5-7 the compressor (1 = LZ4). */
#include "blosc_lite.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BL_HEADER 16
#define BL_SHUFFLE 0x1
#define BL_MEMCPYED 0x2
#define BL_BITSHUFFLE 0x4
#define BL_DONT_SPLIT 0x10
#define BL_LZ4 1

static uint32_t bl_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int bl_fail(const char **why, const char *msg)
{
    if (why) *why = msg;
    return -1;
}

/* one LZ4 block (the raw block format, no frame) into exactly dlen bytes */
static int bl_lz4(const uint8_t *src, size_t slen, uint8_t *dst, size_t dlen)
{
    const uint8_t *ip = src, *iend = src + slen;
    uint8_t *op = dst, *oend = dst + dlen;
    while (ip < iend) {
        unsigned token = *ip++;
        size_t lit = token >> 4;
        if (lit == 15) {
            unsigned b = 255;
            while (b == 255) {
                if (ip >= iend) return -1;
                b = *ip++;
                lit += b;
            }
        }
        if ((size_t)(iend - ip) < lit || (size_t)(oend - op) < lit) return -1;
        memcpy(op, ip, lit);
        ip += lit;
        op += lit;
        if (ip == iend) break;                           /* the last sequence holds literals only */
        if (iend - ip < 2) return -1;
        size_t off = (size_t)ip[0] | ((size_t)ip[1] << 8);
        ip += 2;
        if (!off || off > (size_t)(op - dst)) return -1;
        size_t ml = token & 15u;
        if (ml == 15) {
            unsigned b = 255;
            while (b == 255) {
                if (ip >= iend) return -1;
                b = *ip++;
                ml += b;
            }
        }
        ml += 4;
        if ((size_t)(oend - op) < ml) return -1;
        const uint8_t *m = op - off;
        if (off >= ml) memcpy(op, m, ml);
        else for (size_t k = 0; k < ml; k++) op[k] = m[k];  /* overlapping: a run */
        op += ml;
    }
    return op == oend ? 0 : -1;
}

int BloscLite_nbytes(const uint8_t *src, size_t srclen, size_t *nbytes)
{
    if (!src || srclen < BL_HEADER || src[0] < 1 || src[0] > 2) return -1;
    *nbytes = bl_u32(src + 4);
    return 0;
}

int BloscLite_decode(const uint8_t *src, size_t srclen, uint8_t *dst, size_t dstcap, const char **why)
{
    size_t nbytes = 0;
    if (BloscLite_nbytes(src, srclen, &nbytes)) return bl_fail(why, "not a Blosc frame (c-blosc 1.x header)");
    unsigned flags = src[2], typesize = src[3];
    size_t blocksize = bl_u32(src + 8), cbytes = bl_u32(src + 12);
    if (!typesize || cbytes > srclen) return bl_fail(why, "truncated Blosc frame");
    if (nbytes > dstcap) return bl_fail(why, "Blosc frame larger than its buffer");
    if (flags & BL_MEMCPYED) {
        if (srclen - BL_HEADER < nbytes) return bl_fail(why, "truncated stored Blosc frame");
        memcpy(dst, src + BL_HEADER, nbytes);
        return 0;
    }
    if (flags & BL_BITSHUFFLE) return bl_fail(why, "Blosc bit shuffle is not supported");
    if ((flags >> 5) != BL_LZ4) return bl_fail(why, "Blosc compressor other than LZ4 is not supported");
    if (!nbytes) return 0;
    if (!blocksize) return bl_fail(why, "Blosc frame without a block size");
    size_t leftover = nbytes % blocksize, nblocks = nbytes / blocksize + (leftover ? 1 : 0);
    if (nblocks > (srclen - BL_HEADER) / 4) return bl_fail(why, "truncated Blosc block table");
    uint8_t *tmp = NULL;
    if ((flags & BL_SHUFFLE) && typesize > 1 && !(tmp = malloc(blocksize))) return bl_fail(why, "out of memory");
    int rc = 0;
    for (size_t j = 0; j < nblocks && !rc; j++) {
        int last = j + 1 == nblocks && leftover;
        size_t bsize = last ? leftover : blocksize, at = bl_u32(src + BL_HEADER + 4 * j);
        size_t nsplits = !(flags & BL_DONT_SPLIT) && !last ? typesize : 1, neblock = bsize / nsplits;
        uint8_t *out = tmp ? tmp : dst + j * blocksize;
        if (neblock * nsplits != bsize) { rc = bl_fail(why, "Blosc block does not split into its streams"); break; }
        for (size_t k = 0; k < nsplits && !rc; k++) {
            if (at > srclen || srclen - at < 4) { rc = bl_fail(why, "truncated Blosc stream"); break; }
            size_t cs = bl_u32(src + at);
            at += 4;
            if (cs > srclen - at) { rc = bl_fail(why, "truncated Blosc stream"); break; }
            if (cs == neblock) memcpy(out + k * neblock, src + at, neblock);
            else if (bl_lz4(src + at, cs, out + k * neblock, neblock)) rc = bl_fail(why, "corrupt LZ4 stream in a Blosc frame");
            at += cs;
        }
        if (rc || !tmp) continue;
        /* byte unshuffle (c-blosc unshuffle_generic): element i's byte b sat at b * (bsize / typesize) + i; the
         * bytes past the last whole element stay as they are */
        size_t ne = bsize / typesize, rem = bsize % typesize;
        uint8_t *d = dst + j * blocksize;
        for (size_t i = 0; i < ne; i++)
            for (size_t b = 0; b < typesize; b++) d[i * typesize + b] = tmp[b * ne + i];
        memcpy(d + (bsize - rem), tmp + (bsize - rem), rem);
    }
    free(tmp);
    return rc;
}

/* ------------------------------------------------------------------------------------------------- selftest */

#include "blosc_lite_vectors.inc"

/* the data scripts/first_letters/blosc_lite_vectors.py encoded */
static void bl_test_data(int kind, uint8_t *out, size_t n)
{
    uint32_t s = 12345u;
    for (size_t i = 0; i < n; i++) {
        if (kind == 0) out[i] = (uint8_t)((i * 7 + i / 13) % 256);
        else if (kind == 1) out[i] = (uint8_t)((i / 3) % 256);
        else { s = s * 1103515245u + 12345u; out[i] = (uint8_t)((s >> 16) & 255u); }
    }
}

static int bl_hex(const char *h, uint8_t *out, size_t cap, size_t *n)
{
    size_t k = 0;
    for (; h[0] && h[1]; h += 2) {
        unsigned v = 0;
        if (k == cap || sscanf(h, "%2x", &v) != 1) return -1;
        out[k++] = (uint8_t)v;
    }
    *n = k;
    return 0;
}

int BloscLite_selftest(void)
{
    int fails = 0;
    size_t nv = sizeof BL_VECTORS / sizeof *BL_VECTORS;
    for (size_t v = 0; v < nv; v++) {
        size_t hl = strlen(BL_VECTORS[v].hex), n = BL_VECTORS[v].n, len = 0, declared = 0;
        uint8_t *frame = malloc(hl / 2 + 1), *want = malloc(n), *got = malloc(n);
        const char *why = NULL;
        if (!frame || !want || !got || bl_hex(BL_VECTORS[v].hex, frame, hl / 2 + 1, &len)) {
            fprintf(stderr, "  FAIL blosc vector %zu: setup\n", v);
            fails++;
        } else {
            bl_test_data(BL_VECTORS[v].kind, want, n);
            if (BloscLite_nbytes(frame, len, &declared) || declared != n || BloscLite_decode(frame, len, got, n, &why) ||
                memcmp(got, want, n)) {
                fprintf(stderr, "  FAIL blosc %s: %s\n", BL_VECTORS[v].name, why ? why : "decoded bytes differ");
                fails++;
            }
            /* truncations and a corrupt stream are refused, never misread */
            if (len > 40 && (BloscLite_decode(frame, len - 7, got, n, NULL) == 0 || BloscLite_decode(frame, 15, got, n, NULL) == 0)) {
                fprintf(stderr, "  FAIL blosc %s: a truncated frame decoded\n", BL_VECTORS[v].name);
                fails++;
            }
            if (BloscLite_decode(frame, len, got, n - 1, NULL) == 0) {
                fprintf(stderr, "  FAIL blosc %s: decoded into a short buffer\n", BL_VECTORS[v].name);
                fails++;
            }
        }
        free(frame);
        free(want);
        free(got);
    }
    uint8_t zst[BL_HEADER] = {2, 1, (uint8_t)(0x1 | (4u << 5)), 1, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0}, out[16];
    if (BloscLite_decode(zst, sizeof zst, out, sizeof out, NULL) == 0) { fprintf(stderr, "  FAIL blosc: zstd accepted\n"); fails++; }
    fprintf(stderr, "[selftest] blosc lite: %zu numcodecs frames (lz4, shuffle, split streams, stored, 6 blocks), refusals: %s "
                    "(%d failures)\n", nv, fails ? "FAIL" : "PASS", fails);
    return fails != 0;
}
