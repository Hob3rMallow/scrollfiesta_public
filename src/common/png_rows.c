/* Bounded-memory row reader of grayscale PNG masks (png_rows.h). */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "png_rows.h"
#include "ves_platform.h"
#include "zlib.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PR_IN = 1 << 16 };

typedef struct PrChunk { uint64_t offset; uint32_t length; } PrChunk;

struct PngRows {
    FILE *fp;
    int w, h, depth, y;
    size_t row_bytes;                 /* the filtered row without its filter byte */
    PrChunk *idat;
    size_t n_idat, next_idat;
    uint32_t left;                    /* bytes of the current IDAT chunk not yet handed to the inflater */
    z_stream z;
    int z_open;
    unsigned char *in, *raw, *cur, *prev;
};

static uint32_t pr_be32(const unsigned char *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static int pr_seek(FILE *fp, uint64_t offset)
{
#ifdef _WIN32
    return _fseeki64(fp, (long long)offset, SEEK_SET);
#else
    return fseeko(fp, (off_t)offset, SEEK_SET);
#endif
}

static int pr_paeth(int a, int b, int c)
{
    int p = a + b - c, pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/* One pass over the chunks: the header (first), every CRC, IEND; *n_idat counts the image data chunks and, when
 * idat is given, their offsets are recorded. */
static int pr_scan(FILE *fp, unsigned char *buf, unsigned char ihdr[13], PrChunk *idat, size_t *n_idat)
{
    static const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    unsigned char head[8], tail[4];
    uint64_t pos = 8;
    size_t n = 0;
    int first = 1, header = 0;
    if (pr_seek(fp, 0) || fread(head, 1, 8, fp) != 8 || memcmp(head, sig, 8)) return -1;
    for (;;) {
        if (fread(head, 1, 8, fp) != 8) return -1;                      /* no IEND */
        uint32_t len = pr_be32(head), left = len;
        if (len > 0x7fffffffu) return -1;
        uLong crc = crc32(0L, head + 4, 4);
        int is_ihdr = !memcmp(head + 4, "IHDR", 4), is_idat = !memcmp(head + 4, "IDAT", 4);
        if (first != is_ihdr) return -1;                                 /* IHDR first, and only first */
        while (left) {
            uint32_t k = left < (uint32_t)PR_IN ? left : (uint32_t)PR_IN;
            if (fread(buf, 1, k, fp) != k) return -1;
            if (is_ihdr && left == len) {
                if (len != 13) return -1;
                memcpy(ihdr, buf, 13);
                header = 1;
            }
            crc = crc32(crc, buf, (uInt)k);
            left -= k;
        }
        if (fread(tail, 1, 4, fp) != 4 || pr_be32(tail) != (uint32_t)crc) return -1;
        if (is_idat) {
            if (idat) { idat[n].offset = pos + 8; idat[n].length = len; }
            n++;
        }
        first = 0;
        pos += 12 + (uint64_t)len;
        if (!memcmp(head + 4, "IEND", 4)) break;
    }
    *n_idat = n;
    return header && n ? 0 : -1;
}

int PngRows_open(Arena_T arena, const char *path, PngRows *out, int *w, int *h)
{
    *out = NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    unsigned char *buf = ARENA_ALLOC(arena, PR_IN), ihdr[13];
    size_t n = 0;
    if (pr_scan(fp, buf, ihdr, NULL, &n)) { fclose(fp); return -1; }
    uint32_t width = pr_be32(ihdr), height = pr_be32(ihdr + 4);
    int depth = ihdr[8];
    if (!width || !height || width > (uint32_t)INT_MAX / 2 || height > (uint32_t)INT_MAX || (depth != 1 && depth != 8) ||
        ihdr[9] != 0 || ihdr[10] != 0 || ihdr[11] != 0 || ihdr[12] != 0) {     /* gray, deflate, adaptive, progressive */
        fclose(fp);
        return -1;
    }
    PngRows r = ARENA_CALLOC(arena, 1, sizeof *r);
    r->idat = ARENA_CALLOC(arena, n, sizeof *r->idat);
    if (pr_scan(fp, buf, ihdr, r->idat, &r->n_idat) || r->n_idat != n) { fclose(fp); return -1; }
    r->fp = fp;
    r->w = (int)width;
    r->h = (int)height;
    r->depth = depth;
    r->row_bytes = depth == 8 ? (size_t)width : ((size_t)width + 7) / 8;
    r->in = buf;
    r->raw = ARENA_ALLOC(arena, r->row_bytes + 1);
    r->cur = ARENA_CALLOC(arena, r->row_bytes, 1);
    r->prev = ARENA_CALLOC(arena, r->row_bytes, 1);                     /* the row above the first is zero */
    if (inflateInit(&r->z) != Z_OK) { fclose(fp); r->fp = NULL; return -1; }
    r->z_open = 1;
    *out = r;
    *w = r->w;
    *h = r->h;
    return 0;
}

int PngRows_row(const PngRows r)
{
    return r ? r->y : -1;
}

int PngRows_next(PngRows r, uint8_t *row)
{
    if (!r || !r->fp || r->y >= r->h) return -1;
    size_t need = r->row_bytes + 1, filled = 0;
    while (filled < need) {
        while (r->z.avail_in == 0 && (r->left > 0 || r->next_idat < r->n_idat)) {
            if (r->left == 0) {
                const PrChunk *c = &r->idat[r->next_idat++];
                if (pr_seek(r->fp, c->offset)) return -1;
                r->left = c->length;
                continue;                                               /* a zero-length chunk: the next one */
            }
            uint32_t k = r->left < (uint32_t)PR_IN ? r->left : (uint32_t)PR_IN;
            if (fread(r->in, 1, k, r->fp) != k) return -1;
            r->left -= k;
            r->z.next_in = r->in;
            r->z.avail_in = (uInt)k;
        }
        r->z.next_out = r->raw + filled;
        r->z.avail_out = (uInt)(need - filled);
        int rc = inflate(&r->z, Z_NO_FLUSH);
        size_t got = (need - filled) - (size_t)r->z.avail_out;
        filled += got;
        if (rc == Z_STREAM_END) {
            if (filled < need) return -1;
        } else if (rc == Z_BUF_ERROR) {
            if (!got && r->z.avail_in == 0 && r->left == 0 && r->next_idat >= r->n_idat) return -1;
        } else if (rc != Z_OK) {
            return -1;
        }
    }
    const unsigned char *src = r->raw + 1, *up = r->prev;
    unsigned char *cur = r->cur;
    size_t nb = r->row_bytes;
    switch (r->raw[0]) {                                                /* one byte per pixel step for 1- and 8-bit */
    case 0: memcpy(cur, src, nb); break;
    case 1:
        cur[0] = src[0];
        for (size_t x = 1; x < nb; x++) cur[x] = (unsigned char)(src[x] + cur[x - 1]);
        break;
    case 2:
        for (size_t x = 0; x < nb; x++) cur[x] = (unsigned char)(src[x] + up[x]);
        break;
    case 3:
        cur[0] = (unsigned char)(src[0] + up[0] / 2);
        for (size_t x = 1; x < nb; x++) cur[x] = (unsigned char)(src[x] + (cur[x - 1] + up[x]) / 2);
        break;
    case 4:
        cur[0] = (unsigned char)(src[0] + pr_paeth(0, up[0], 0));
        for (size_t x = 1; x < nb; x++) cur[x] = (unsigned char)(src[x] + pr_paeth(cur[x - 1], up[x], up[x - 1]));
        break;
    default: return -1;
    }
    if (r->depth == 8) {
        memcpy(row, cur, (size_t)r->w);
    } else {
        for (int x = 0; x < r->w; x++) row[x] = (uint8_t)((cur[x >> 3] >> (7 - (x & 7))) & 1);
    }
    r->cur = r->prev;
    r->prev = cur;
    r->y++;
    return 0;
}

void PngRows_close(PngRows r)
{
    if (!r) return;
    if (r->z_open) inflateEnd(&r->z);
    r->z_open = 0;
    if (r->fp) fclose(r->fp);
    r->fp = NULL;
}

/* ------------------------------------------------------------------------------------------------------- selftest */

static void pr_put32(unsigned char *p, uint32_t v)
{
    p[0] = (unsigned char)(v >> 24); p[1] = (unsigned char)(v >> 16); p[2] = (unsigned char)(v >> 8); p[3] = (unsigned char)v;
}

static int pr_chunk(FILE *fp, const char *type, const unsigned char *data, uint32_t len, int corrupt)
{
    unsigned char b[4];
    pr_put32(b, len);
    uLong crc = crc32(0L, (const Bytef *)type, 4);
    if (len) crc = crc32(crc, data, (uInt)len);              /* crc32(c, NULL, 0) restarts: IEND has no data */
    int ok = fwrite(b, 1, 4, fp) == 4 && fwrite(type, 1, 4, fp) == 4 && (!len || fwrite(data, 1, len, fp) == len);
    pr_put32(b, (uint32_t)crc ^ (corrupt ? 1u : 0u));
    return ok && fwrite(b, 1, 4, fp) == 4 ? 0 : -1;
}

/* A test PNG of `px` (one byte per pixel: 0/1 for depth 1), row y filtered with type y % 5, its data cut into IDAT
 * chunks of `split` bytes (0 = one) with an empty IDAT and a tEXt chunk between them; `corrupt` flips the CRC of the
 * first IDAT, `drop` leaves that many trailing bytes of the image data out. */
static int pr_write(const char *path, const uint8_t *px, int w, int h, int depth, size_t split, int corrupt, size_t drop)
{
    size_t nb = depth == 8 ? (size_t)w : ((size_t)w + 7) / 8, fl = (nb + 1) * (size_t)h;
    unsigned char *rows = calloc(nb * 2, 1), *filt = malloc(fl), *zbuf = NULL;
    uLongf zn = compressBound((uLong)fl);
    zbuf = malloc(zn);
    int rc = -1;
    if (!rows || !filt || !zbuf) goto done;
    unsigned char *prev = rows, *cur = rows + nb;
    for (int y = 0; y < h; y++) {
        memset(cur, 0, nb);
        for (int x = 0; x < w; x++) {
            uint8_t v = px[(size_t)y * (size_t)w + (size_t)x];
            if (depth == 8) cur[x] = v;
            else if (v) cur[x >> 3] |= (unsigned char)(0x80 >> (x & 7));
        }
        int ft = y % 5;
        unsigned char *f = filt + (size_t)y * (nb + 1);
        f[0] = (unsigned char)ft;
        for (size_t x = 0; x < nb; x++) {
            int a = x ? cur[x - 1] : 0, b = prev[x], c = x ? prev[x - 1] : 0;
            int pred = ft == 1 ? a : ft == 2 ? b : ft == 3 ? (a + b) / 2 : ft == 4 ? pr_paeth(a, b, c) : 0;
            f[x + 1] = (unsigned char)(cur[x] - pred);
        }
        unsigned char *t = prev; prev = cur; cur = t;
    }
    if (compress2(zbuf, &zn, filt, (uLong)fl, 6) != Z_OK) goto done;
    if (drop) {
        uLongf part = (uLongf)(fl > drop ? fl - drop : 0);
        zn = compressBound((uLong)part);
        if (compress2(zbuf, &zn, filt, (uLong)part, 6) != Z_OK) goto done;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) goto done;
    static const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    unsigned char ihdr[13] = {0};
    pr_put32(ihdr, (uint32_t)w); pr_put32(ihdr + 4, (uint32_t)h);
    ihdr[8] = (unsigned char)depth;
    int ok = fwrite(sig, 1, 8, fp) == 8 && !pr_chunk(fp, "IHDR", ihdr, 13, 0);
    size_t step = split ? split : (size_t)zn, at = 0, k = 0;
    while (ok && at < (size_t)zn) {
        size_t m = (size_t)zn - at < step ? (size_t)zn - at : step;
        ok = !pr_chunk(fp, "IDAT", zbuf + at, (uint32_t)m, corrupt && k == 0);
        if (ok && k == 0) ok = !pr_chunk(fp, "IDAT", zbuf, 0, 0) && !pr_chunk(fp, "tEXt", (const unsigned char *)"a\0b", 3, 0);
        at += m; k++;
    }
    ok = ok && !pr_chunk(fp, "IEND", NULL, 0, 0);
    if (fclose(fp)) ok = 0;
    rc = ok ? 0 : -1;
done:
    free(rows); free(filt); free(zbuf);
    return rc;
}

static int pr_check(const char *path, const uint8_t *px, int w, int h)
{
    Arena_T arena = Arena_new();
    PngRows r = NULL;
    int W = 0, H = 0, bad = PngRows_open(arena, path, &r, &W, &H) != 0 || W != w || H != h;
    uint8_t *row = ARENA_ALLOC(arena, (size_t)w);
    for (int y = 0; y < h && !bad; y++)
        bad = PngRows_row(r) != y || PngRows_next(r, row) != 0 || memcmp(row, px + (size_t)y * (size_t)w, (size_t)w) != 0;
    if (!bad) bad = PngRows_next(r, row) == 0;                          /* nothing past the last row */
    PngRows_close(r);
    Arena_dispose(&arena);
    return bad;
}

int PngRows_selftest(void)
{
    char dir[1024], path[1200];
    int fails = 0;
    if (ves_selftest_dir(dir, sizeof dir, "png_rows")) return 1;
    snprintf(path, sizeof path, "%s/mask.png", dir);
    const int w = 37, h = 23;
    uint8_t *g8 = malloc((size_t)w * h), *g1 = malloc((size_t)w * h);
    if (!g8 || !g1) { free(g8); free(g1); return 1; }
    unsigned s = 12345u;
    for (int i = 0; i < w * h; i++) {
        s = s * 1103515245u + 12345u;
        g8[i] = (uint8_t)(s >> 16);
        g1[i] = (uint8_t)((s >> 20) & 1);
    }
    /* every filter type (rows cycle 0..4), one IDAT and data cut into 13-byte IDATs, both depths */
    size_t splits[2] = {0, 13};
    for (int k = 0; k < 2; k++) {
        fails += pr_write(path, g8, w, h, 8, splits[k], 0, 0) != 0 || pr_check(path, g8, w, h) != 0;
        fails += pr_write(path, g1, w, h, 1, splits[k], 0, 0) != 0 || pr_check(path, g1, w, h) != 0;
    }
    /* a corrupt CRC is refused at open; short image data fails at the rows it lacks */
    Arena_T arena = Arena_new();
    PngRows r = NULL;
    int W = 0, H = 0;
    fails += pr_write(path, g8, w, h, 8, 13, 1, 0) != 0 || PngRows_open(arena, path, &r, &W, &H) == 0;
    PngRows_close(r);
    r = NULL;
    uint8_t row[64];
    if (pr_write(path, g8, w, h, 8, 0, 0, (size_t)(w + 1) * 3) != 0 || PngRows_open(arena, path, &r, &W, &H) != 0) {
        fails++;
    } else {
        int y = 0;
        while (y < h && PngRows_next(r, row) == 0) y++;
        fails += y != h - 3;
    }
    PngRows_close(r);
    Arena_dispose(&arena);
    free(g8); free(g1);
    fprintf(stderr, "[selftest] png rows: every filter, 1- and 8-bit, split IDATs, corrupt and short data: %s (%d failures)\n",
            fails ? "FAIL" : "PASS", fails);
    if (!fails) ves_selftest_clean(dir);
    return fails != 0;
}
