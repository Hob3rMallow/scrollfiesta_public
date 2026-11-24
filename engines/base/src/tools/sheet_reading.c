/* sheet_reading -- a reading view of a sheet image.
 *
 *   sheet_reading <in.tif> <handedness.json> <out_stem> [--strip <ledger.json>] [--reading <geometry.zarr> z-low|z-high]
 *   sheet_reading --selftest
 *
 * <in.tif> is an 8-bit gray image (stripped or tiled) on the big sheet's grid (the review bake / sheet_layers
 * grid: a CT sheet, an ink map), or with --strip a strip page of that sheet (sheet_strip's <stem>.tif, CT or
 * --texture) together with its ledger.  <handedness.json> is sheet_layers' <id>_handedness.json for the same
 * sheet: per piece (a run of painted columns) the pixels showing the recto in the handedness of the team's
 * reading canvases and those showing it mirror-imaged.  The review layouts place some pieces with the scroll
 * axis running up the rows and others down, which is exactly the mirror: every piece with more mirror-imaged
 * than team-handed pixels is flipped top to bottom -- on the sheet grid within its own painted rows
 * [row0, row1), on a strip page within each of its fragments' page rectangles (page pixel (x, y) of fragment f
 * on line l shows source (f.sx0 + x - margin - f.dx, f.sy0 + y - l.dy)).  Pixels only move.  Without --reading,
 * which way is up (0 or 180 degrees) is not decided.
 *
 * --reading (2026-10-04): every piece the right way round.  <geometry.zarr> is sheet_layers --geometry for the same
 * sheet (float32 [6, H, W]: z, y, x, nz, ny, nx per pixel); z-low / z-high names the end of the scan's z axis that is
 * the scroll's TOP (the catalog's z_direction_is_top_to_bottom true -> z-low; PHerc0343 20250521140437: z-high).  A
 * piece's rows run toward the scroll's bottom or top by the sign of its median dz/drow (SHEET_READING_*); with its
 * handedness that gives one of four transforms -- team & toward: none, team & away: rot180, mirror & toward:
 * flip_lr, mirror & away: flip_ud (measured on PHerc0343_c, _r2 and PHerc0211 with blind letter tests, 2026-10-03).
 * When the pieces needing a half turn (rot180, flip_ud) hold most of the area the page is turned first -- the
 * winding ribbons run +col outward, so the turned page also reads left to right from the outer end -- and every
 * piece then gets its remaining transform in its turned rectangle.  A sheet-grid image turns whole; a strip page
 * turns its main lines and its tray lines each as a block within the flow area, so the tray of small pieces stays
 * below the text.  Pixels only move within their fragment's rectangle, so a piece split over several fragments
 * whose remaining transform reverses columns keeps its fragments' order (counted in the report).  A piece without a
 * measurable row direction is left as is (and listed).
 * Writes <out_stem>.tif, <out_stem>.png (downsampled to fit the PNG writer) and <out_stem>.json. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/arena.h"
#include "../common/json_read.h"
#include "../common/pipeline_constants.h"
#include "../common/strip_layout.h"
#include "../common/tiff_io.h"
#include "../common/ves_platform.h"
#include "../common/ves_png.h"

#include "tiffio.h"

typedef struct { long col0, col1, row0, row1, team, mirror; } Piece;

enum { T_NONE = 0, T_ROT180 = 1, T_FLIP_LR = 2, T_FLIP_UD = 3 };
static const char *const T_NAME[4] = { "none", "rot180", "flip_lr", "flip_ud" };

/* Single-page 8-bit gray TIFF, stripped (TiffIO_load) or tiled (libtiff tiles), as sheet_strip reads textures. */
static int load_gray_any(Arena_T arena, const char *path, uint8_t **img, int *H, int *W)
{
    TIFF *tif = TIFFOpen(path, "r");
    uint32_t w = 0, h = 0, tw = 0, th = 0, x = 0, y = 0, r = 0;
    uint16_t bps = 0, spp = 0;
    uint8_t *out = NULL, *tile = NULL;
    if (tif == NULL) { fprintf(stderr, "sheet_reading: cannot open %s\n", path); return -1; }
    if (!TIFFIsTiled(tif)) {
        int D = 0;
        TIFFClose(tif);
        if (TiffIO_load(arena, path, img, &D, H, W) != 0 || D != 1) {
            fprintf(stderr, "sheet_reading: cannot load a single-page 8-bit TIFF %s\n", path);
            return -1;
        }
        return 0;
    }
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
    TIFFGetField(tif, TIFFTAG_TILELENGTH, &th);
    if (w == 0 || h == 0 || w > INT32_MAX || h > INT32_MAX || bps != 8 || spp != 1 || tw == 0 || th == 0 ||
        TIFFNumberOfDirectories(tif) != 1) {
        fprintf(stderr, "sheet_reading: %s is not a single-page 8-bit gray TIFF\n", path);
        TIFFClose(tif);
        return -1;
    }
    out = (uint8_t *)ARENA_CALLOC(arena, (size_t)w * (size_t)h, 1);
    tile = (uint8_t *)ARENA_ALLOC(arena, (size_t)TIFFTileSize(tif));
    for (y = 0; y < h; y += th)
        for (x = 0; x < w; x += tw) {
            uint32_t cw = w - x < tw ? w - x : tw, ch = h - y < th ? h - y : th;
            if (TIFFReadTile(tif, tile, x, y, 0, 0) < 0) {
                fprintf(stderr, "sheet_reading: tile read failed in %s at (%u, %u)\n", path, x, y);
                TIFFClose(tif);
                return -1;
            }
            for (r = 0; r < ch; r++) memcpy(out + (size_t)(y + r) * w + x, tile + (size_t)r * tw, cw);
        }
    TIFFClose(tif);
    *img = out; *H = (int)h; *W = (int)w;
    return 0;
}

/* Reverse the rows [y0, y1) of columns [x0, x1) of a W-wide image in place. */
static void flip_rows(uint8_t *img, size_t W, long x0, long x1, long y0, long y1, uint8_t *tmp)
{
    long a = y0, b = y1 - 1;
    size_t n = (size_t)(x1 - x0);
    for (; a < b; a++, b--) {
        uint8_t *ra = img + (size_t)a * W + (size_t)x0, *rb = img + (size_t)b * W + (size_t)x0;
        memcpy(tmp, ra, n); memcpy(ra, rb, n); memcpy(rb, tmp, n);
    }
}

/* Reverse every row [y0, y1) over columns [x0, x1) of a W-wide image in place. */
static void flip_cols(uint8_t *img, size_t W, long x0, long x1, long y0, long y1)
{
    long y = 0;
    for (y = y0; y < y1; y++) {
        uint8_t *row = img + (size_t)y * W;
        long a = x0, b = x1 - 1;
        for (; a < b; a++, b--) { uint8_t t = row[a]; row[a] = row[b]; row[b] = t; }
    }
}

/* One transform within the rectangle [x0, x1) x [y0, y1). */
static void apply_t(uint8_t *img, size_t W, long x0, long x1, long y0, long y1, int t, uint8_t *tmp)
{
    if (t == T_ROT180 || t == T_FLIP_UD) flip_rows(img, W, x0, x1, y0, y1, tmp);
    if (t == T_ROT180 || t == T_FLIP_LR) flip_cols(img, W, x0, x1, y0, y1);
}

/* The whole image turned half round in place (row-major: the pixel order reversed). */
static void turn_page(uint8_t *img, size_t n)
{
    size_t a = 0, b = n ? n - 1 : 0;
    for (; a < b; a++, b--) { uint8_t t = img[a]; img[a] = img[b]; img[b] = t; }
}

/* What is left of a piece's transform once its page has been turned half round: t = r o rot180, so r = t o rot180. */
static int after_turn(int t)
{
    static const int r[4] = { T_ROT180, T_NONE, T_FLIP_UD, T_FLIP_LR };
    return r[t];
}

/* The reading transform of one piece from its handedness and its rows' run in z (dir > 0: z grows down the rows,
 * dir == 0: unmeasured -> as is); top_is_zlow: the scroll's top is the scan's low-z end. */
static int decide_t(const Piece *p, int dir, int top_is_zlow)
{
    int toward = top_is_zlow ? dir > 0 : dir < 0, mirrored = p->mirror > p->team;
    if (dir == 0) return T_NONE;
    if (!mirrored) return toward ? T_NONE : T_ROT180;
    return toward ? T_FLIP_LR : T_FLIP_UD;
}

static int read_pieces(Arena_T arena, const char *path, long *gh, long *gw, Piece **out, size_t *n)
{
    const char *err = NULL;
    const JsonValue *j = Json_parse_file(arena, path, &err), *pl = NULL, *g = NULL;
    size_t i = 0, k = 0;
    Piece *p = NULL;
    if (j == NULL) { fprintf(stderr, "sheet_reading: %s: %s\n", path, err ? err : "parse error"); return -1; }
    g = Json_object_get(j, "grid_hw");
    pl = Json_object_get(j, "pieces");
    if (g == NULL || Json_array_len(g) != 2 || pl == NULL || Json_type(pl) != JSON_ARRAY) {
        fprintf(stderr, "sheet_reading: %s is not a sheet-handedness file\n", path);
        return -1;
    }
    *gh = Json_as_long(Json_array_get(g, 0), -1);
    *gw = Json_as_long(Json_array_get(g, 1), -1);
    *n = Json_array_len(pl);
    p = (Piece *)ARENA_CALLOC(arena, *n ? *n : 1, sizeof *p);
    for (i = 0; i < *n; i++) {
        const JsonValue *e = Json_array_get(pl, i);
        long v[6] = { 0, 0, 0, 0, 0, 0 };
        if (Json_array_len(e) != 6) { fprintf(stderr, "sheet_reading: bad piece %zu in %s\n", i, path); return -1; }
        for (k = 0; k < 6; k++) v[k] = Json_as_long(Json_array_get(e, k), -1);
        p[i].col0 = v[0]; p[i].col1 = v[1]; p[i].row0 = v[2]; p[i].row1 = v[3]; p[i].team = v[4]; p[i].mirror = v[5];
    }
    *out = p;
    return 0;
}

/* The piece whose columns meet [c0, c1) (pieces are disjoint column runs), or -1. */
static long piece_meeting(const Piece *p, size_t n, long c0, long c1)
{
    size_t i = 0;
    for (i = 0; i < n; i++)
        if (p[i].col0 < c1 && p[i].col1 > c0) return (long)i;
    return -1;
}

typedef struct {
    size_t done;        /* pieces (sheet) or fragments (strip) changed in place after any turn */
    size_t frags;       /* fragments on the strip page */
    size_t blocks;      /* blocks turned half round: the page (sheet), the main and tray lines (strip) */
    size_t split_rev;   /* strip: pieces over several fragments whose remaining transform reverses columns */
} ViewStats;

/* Every piece's transform t[i] in place; turned != 0: the page is first turned half round and each piece gets
 * after_turn(t[i]) in its turned rectangle.  ledger == NULL: img is on the sheet grid (gh x gw) and the whole page
 * turns; else img is that sheet's strip page, the main lines and the tray lines turn each as a block within the flow
 * area [margin, margin + flow_width) (the tray stays below the text; interleaved blocks turn as one), widened to the
 * farthest fragment when a piece wider than a whole line hangs out past the flow width (strip_layout's overhang rule,
 * 2026-11-02), and each fragment gets its piece's transform within its page rectangle.  Fragments only move within their own rectangles,
 * so a piece split over several fragments that still needs its columns reversed keeps its fragments' order
 * (st->split_rev).  0 = ok. */
static int apply_view(Arena_T arena, uint8_t *img, int H, int W, const Piece *p, size_t n, long gh, long gw,
                      const char *ledger, const int *t, int turned, ViewStats *st)
{
    uint8_t *tmp = (uint8_t *)ARENA_ALLOC(arena, (size_t)W);
    size_t i = 0;
    memset(st, 0, sizeof *st);
    if (ledger == NULL) {
        if (H != gh || W != gw) {
            fprintf(stderr, "sheet_reading: image %dx%d is not the sheet grid %ldx%ld\n", W, H, gw, gh);
            return -1;
        }
        if (turned) { turn_page(img, (size_t)W * (size_t)H); st->blocks = 1; }
        for (i = 0; i < n; i++) {
            int ti = turned ? after_turn(t[i]) : t[i];
            long x0 = p[i].col0, x1 = p[i].col1, y0 = p[i].row0, y1 = p[i].row1;
            if (ti == T_NONE) continue;
            if (x0 < 0 || x1 > W || y0 < 0 || y1 > H || x0 >= x1) return -1;
            if (turned) { long a = W - x1, b = W - x0, c = H - y1, d = H - y0; x0 = a; x1 = b; y0 = c; y1 = d; }
            apply_t(img, (size_t)W, x0, x1, y0, y1, ti, tmp);
            st->done++;
        }
        return 0;
    } else {
        const char *err = NULL;
        const JsonValue *j = Json_parse_file(arena, ledger, &err), *fl = NULL, *ll = NULL;
        long margin = 0, sw = 0, sh = 0, fw = 0, bx0 = 0, bx1 = W, by[2][2] = { { -1, -1 }, { -1, -1 } };
        long *fragc = NULL;
        size_t nl = 0, b = 0;
        int one = 0;
        if (j == NULL) { fprintf(stderr, "sheet_reading: %s: %s\n", ledger, err ? err : "parse error"); return -1; }
        margin = Json_member_long(j, "margin", -1);
        sw = Json_member_long(j, "source_w", -1);
        sh = Json_member_long(j, "source_h", -1);
        fw = Json_member_long(j, "flow_width", -1);
        fl = Json_object_get(j, "fragment_list");
        ll = Json_object_get(j, "line_list");
        if (margin < 0 || fl == NULL || ll == NULL || Json_member_long(j, "page_w", -1) != W ||
            Json_member_long(j, "page_h", -1) != H || sw != gw || sh != gh) {
            fprintf(stderr, "sheet_reading: ledger %s does not describe this page of this sheet\n", ledger);
            return -1;
        }
        if (fw > 0) {
            bx0 = margin; bx1 = margin + fw;
            for (i = 0; i < Json_array_len(fl); i++) {   /* an overhanging line reaches past the flow width */
                const JsonValue *f = Json_array_get(fl, i);
                long e = margin + Json_as_long(Json_array_get(f, 6), -1) +
                         (Json_as_long(Json_array_get(f, 3), -1) - Json_as_long(Json_array_get(f, 2), -1));
                if (e > bx1) bx1 = e;
            }
        }
        if (bx1 > W) return -1;
        nl = Json_array_len(ll);
        for (i = 0; i < nl; i++) {                       /* the rows of the main lines (0) and the tray lines (1) */
            const JsonValue *l = Json_array_get(ll, i);
            long dy = Json_as_long(Json_array_get(l, 0), -1), h = Json_as_long(Json_array_get(l, 1), -1);
            size_t tr = Json_array_len(l) > 2 && Json_as_long(Json_array_get(l, 2), 0) != 0;
            if (dy < 0 || h < 0 || dy + h > H) return -1;
            if (by[tr][0] < 0 || dy < by[tr][0]) by[tr][0] = dy;
            if (dy + h > by[tr][1]) by[tr][1] = dy + h;
        }
        if (by[0][0] >= 0 && by[1][0] >= 0 && by[0][0] < by[1][1] && by[1][0] < by[0][1]) {
            one = 1;
            if (by[1][0] < by[0][0]) by[0][0] = by[1][0];
            if (by[1][1] > by[0][1]) by[0][1] = by[1][1];
            by[1][0] = by[1][1] = -1;
        }
        if (turned)
            for (b = 0; b < 2; b++)
                if (by[b][0] >= 0) { apply_t(img, (size_t)W, bx0, bx1, by[b][0], by[b][1], T_ROT180, tmp); st->blocks++; }
        fragc = (long *)ARENA_CALLOC(arena, n ? n : 1, sizeof *fragc);
        st->frags = Json_array_len(fl);
        for (i = 0; i < st->frags; i++) {
            const JsonValue *f = Json_array_get(fl, i), *l = NULL;
            long line = Json_as_long(Json_array_get(f, 1), -1), sx0 = Json_as_long(Json_array_get(f, 2), -1);
            long sx1 = Json_as_long(Json_array_get(f, 3), -1), sy0 = Json_as_long(Json_array_get(f, 4), -1);
            long sy1 = Json_as_long(Json_array_get(f, 5), -1), dx = Json_as_long(Json_array_get(f, 6), -1);
            long dy = 0, x0 = 0, y0 = 0, pc = 0, w = 0, h = 0;
            size_t tr = 0;
            int ti = T_NONE;
            if (line < 0 || (size_t)line >= nl || sx0 < 0 || sx1 <= sx0 || sy0 < 0 || sy1 < sy0) return -1;
            if ((pc = piece_meeting(p, n, sx0, sx1)) < 0) continue;
            fragc[pc]++;
            ti = turned ? after_turn(t[pc]) : t[pc];
            if (ti == T_NONE) continue;
            l = Json_array_get(ll, (size_t)line);
            dy = Json_as_long(Json_array_get(l, 0), -1);
            tr = one ? 0 : (Json_array_len(l) > 2 && Json_as_long(Json_array_get(l, 2), 0) != 0);
            x0 = margin + dx; y0 = dy; w = sx1 - sx0; h = sy1 - sy0;
            if (dy < 0 || x0 < bx0 || x0 + w > bx1 || y0 + h > H) return -1;
            if (turned) { x0 = bx0 + bx1 - (x0 + w); y0 = by[tr][0] + by[tr][1] - (y0 + h); }
            apply_t(img, (size_t)W, x0, x0 + w, y0, y0 + h, ti, tmp);
            st->done++;
        }
        for (i = 0; i < n; i++) {
            int ti = turned ? after_turn(t[i]) : t[i];
            st->split_rev += fragc[i] > 1 && (ti == T_ROT180 || ti == T_FLIP_LR);
        }
        return 0;
    }
}

/* Per piece, the median dz/drow over vertically adjacent pixels of the sheet's geometry volume (sheet_layers
 * --geometry: zarr v2, little-endian float32 [C, H, W] with z first, chunks [C, ch, cw], uncompressed, NaN =
 * unpainted, absent chunk = all unpainted); dir[i] = its sign when the piece has at least SHEET_READING_MIN_PAIRS
 * pairs, else 0.  Pairs that straddle a chunk row are not counted.  0 = ok. */
static int piece_row_dirs(Arena_T arena, const char *gdir, long gh, long gw, const Piece *p, size_t n, int *dir,
                          double *med, long *pairs)
{
    char path[2600];
    const char *err = NULL, *dt = NULL, *sp = NULL;
    const JsonValue *j = NULL, *shp = NULL, *ck = NULL;
    long C = 0, ch = 0, cw = 0, a = 0, b = 0, na = 0, nb = 0, c = 0;
    long nbin = (long)floor(2.0 * SHEET_READING_DZ_MAX / SHEET_READING_DZ_BIN + 0.5) + 1;
    long *colp = NULL;
    uint32_t *hist = NULL;
    float *buf = NULL;
    char sep = '.';
    size_t i = 0;
    snprintf(path, sizeof path, "%s/0/.zarray", gdir);
    j = Json_parse_file(arena, path, &err);
    if (j == NULL) { fprintf(stderr, "sheet_reading: %s: %s\n", path, err ? err : "parse error"); return -1; }
    shp = Json_object_get(j, "shape");
    ck = Json_object_get(j, "chunks");
    dt = Json_as_string(Json_object_get(j, "dtype"));
    sp = Json_as_string(Json_object_get(j, "dimension_separator"));
    if (Json_array_len(shp) != 3 || Json_array_len(ck) != 3 || dt == NULL || strcmp(dt, "<f4") != 0 ||
        Json_type(Json_object_get(j, "compressor")) != JSON_NULL) {
        fprintf(stderr, "sheet_reading: %s is not an uncompressed float32 [C, H, W] geometry array\n", path);
        return -1;
    }
    C = Json_as_long(Json_array_get(shp, 0), -1);
    ch = Json_as_long(Json_array_get(ck, 1), -1);
    cw = Json_as_long(Json_array_get(ck, 2), -1);
    if (C < 1 || Json_as_long(Json_array_get(shp, 1), -1) != gh || Json_as_long(Json_array_get(shp, 2), -1) != gw ||
        Json_as_long(Json_array_get(ck, 0), -1) != C || ch < 2 || cw < 1) {
        fprintf(stderr, "sheet_reading: %s is not the geometry of this %ldx%ld sheet\n", path, gw, gh);
        return -1;
    }
    if (sp != NULL && sp[0]) sep = sp[0];
    colp = (long *)ARENA_ALLOC(arena, (size_t)gw * sizeof *colp);
    for (c = 0; c < gw; c++) colp[c] = -1;
    for (i = 0; i < n; i++)
        for (c = p[i].col0 < 0 ? 0 : p[i].col0; c < p[i].col1 && c < gw; c++) colp[c] = (long)i;
    hist = (uint32_t *)ARENA_CALLOC(arena, (n ? n : 1) * (size_t)nbin, sizeof *hist);
    buf = (float *)ARENA_ALLOC(arena, (size_t)ch * (size_t)cw * sizeof *buf);
    na = (gh + ch - 1) / ch;
    nb = (gw + cw - 1) / cw;
    for (a = 0; a < na; a++)
        for (b = 0; b < nb; b++) {
            FILE *fp = NULL;
            long r = 0;
            snprintf(path, sizeof path, "%s/0/0%c%ld%c%ld", gdir, sep, a, sep, b);
            fp = fopen(path, "rb");
            if (fp == NULL) continue;
            if (fread(buf, sizeof *buf, (size_t)ch * (size_t)cw, fp) != (size_t)ch * (size_t)cw) {
                fclose(fp);
                fprintf(stderr, "sheet_reading: truncated geometry chunk %s\n", path);
                return -1;
            }
            fclose(fp);
            for (c = 0; c < cw; c++) {
                long gc = b * cw + c, pi = 0;
                if (gc >= gw || (pi = colp[gc]) < 0) continue;
                for (r = 0; r + 1 < ch && a * ch + r + 1 < gh; r++) {
                    float z0 = buf[(size_t)r * (size_t)cw + (size_t)c], z1 = buf[(size_t)(r + 1) * (size_t)cw + (size_t)c];
                    double dz = 0.0;
                    long k = 0;
                    if (!isfinite(z0) || !isfinite(z1)) continue;
                    dz = (double)z1 - (double)z0;
                    if (fabs(dz) > SHEET_READING_DZ_MAX) continue;
                    k = (long)floor((dz + SHEET_READING_DZ_MAX) / SHEET_READING_DZ_BIN + 0.5);
                    if (k < 0) k = 0;
                    if (k >= nbin) k = nbin - 1;
                    hist[(size_t)pi * (size_t)nbin + (size_t)k]++;
                }
            }
        }
    for (i = 0; i < n; i++) {
        uint64_t tot = 0, acc = 0;
        long k = 0;
        for (k = 0; k < nbin; k++) tot += hist[i * (size_t)nbin + (size_t)k];
        pairs[i] = (long)tot; med[i] = 0.0; dir[i] = 0;
        if (tot < (uint64_t)SHEET_READING_MIN_PAIRS) continue;
        for (k = 0; k < nbin; k++) {
            acc += hist[i * (size_t)nbin + (size_t)k];
            if (2 * acc >= tot) break;
        }
        med[i] = (double)k * SHEET_READING_DZ_BIN - SHEET_READING_DZ_MAX;
        dir[i] = med[i] > 0.0 ? 1 : med[i] < 0.0 ? -1 : 0;
    }
    return 0;
}

/* A [C, H, W] float32 geometry zarr (z channel = rows, the rest 0) for the selftest: chunks [C, ch, cw]. */
static int write_test_geometry(const char *dir, int C, int H, int W, int ch, int cw, const float *z)
{
    char path[512];
    FILE *fp = NULL;
    int a = 0, b = 0, q = 0, r = 0, c = 0;
    snprintf(path, sizeof path, "%s/0/.zarray", dir);
    if (ves_ensure_parent_dir(path) != 0 || (fp = fopen(path, "wb")) == NULL) return -1;
    fprintf(fp, "{\"zarr_format\": 2, \"shape\": [%d, %d, %d], \"chunks\": [%d, %d, %d], \"dtype\": \"<f4\", "
                "\"compressor\": null, \"fill_value\": \"NaN\", \"order\": \"C\", \"filters\": null, "
                "\"dimension_separator\": \".\"}\n", C, H, W, C, ch, cw);
    fclose(fp);
    for (a = 0; a < (H + ch - 1) / ch; a++)
        for (b = 0; b < (W + cw - 1) / cw; b++) {
            snprintf(path, sizeof path, "%s/0/0.%d.%d", dir, a, b);
            if ((fp = fopen(path, "wb")) == NULL) return -1;
            for (q = 0; q < C; q++)
                for (r = 0; r < ch; r++)
                    for (c = 0; c < cw; c++) {
                        int y = a * ch + r, x = b * cw + c;
                        float v = q == 0 && y < H && x < W ? z[y * W + x] : (q == 0 ? NAN : 0.0f);
                        fwrite(&v, sizeof v, 1, fp);
                    }
            fclose(fp);
        }
    return 0;
}

static void remove_test_geometry(const char *dir, int H, int W, int ch, int cw)
{
    char path[512];
    int a = 0, b = 0;
    for (a = 0; a < (H + ch - 1) / ch; a++)
        for (b = 0; b < (W + cw - 1) / cw; b++) {
            snprintf(path, sizeof path, "%s/0/0.%d.%d", dir, a, b);
            remove(path);
        }
    snprintf(path, sizeof path, "%s/0/.zarray", dir); remove(path);
}

/* A selftest ledger file; 0 = written. */
static int write_text(const char *path, const char *text)
{
    FILE *fp = fopen(path, "wb");
    if (fp == NULL) return -1;
    fputs(text, fp);
    fclose(fp);
    return 0;
}

/* selftest scratch: selftest/sheet_reading_<pid>/<name> (ves_selftest_dir), made on first use, removed after a
 * pass */
static char srd_st_dir[256];

static const char *srd_scratch(char *buf, size_t len, const char *name)
{
    if (srd_st_dir[0] == '\0')
        (void)ves_selftest_dir(srd_st_dir, sizeof srd_st_dir, "sheet_reading");
    snprintf(buf, len, "%s/%s", srd_st_dir, name);
    return buf;
}

static int selftest(void)
{
    int fails = 0;
    Arena_T arena = Arena_new();
    const int W = 12, H = 8;
    uint8_t img[12 * 8], orig[12 * 8];
    Piece p[2];
    int tl[2] = { T_NONE, T_FLIP_UD };
    ViewStats vs;
    int x = 0, y = 0, bad = 0;
    long sum0 = 0, sum1 = 0;
    char ledger_buf[320];
    const char *ledger = srd_scratch(ledger_buf, sizeof ledger_buf, "ledger.json");
    /* sheet grid: piece 0 cols [0,4) rows [1,7) team-handed; piece 1 cols [6,10) rows [0,8) mirror-imaged */
    for (y = 0; y < H; y++)
        for (x = 0; x < W; x++) { img[y * W + x] = (uint8_t)(10 * y + x); sum0 += img[y * W + x]; }
    memcpy(orig, img, sizeof img);
    p[0].col0 = 0; p[0].col1 = 4; p[0].row0 = 1; p[0].row1 = 7; p[0].team = 20; p[0].mirror = 1;
    p[1].col0 = 6; p[1].col1 = 10; p[1].row0 = 0; p[1].row1 = 8; p[1].team = 2; p[1].mirror = 30;
    if (apply_view(arena, img, H, W, p, 2, H, W, NULL, tl, 0, &vs) != 0 || vs.done != 1 || vs.blocks != 0) fails++;
    for (y = 0; y < H; y++)
        for (x = 0; x < W; x++) {
            int want = (x >= 6 && x < 10) ? orig[(H - 1 - y) * W + x] : orig[y * W + x];
            if (img[y * W + x] != want) bad++;
            sum1 += img[y * W + x];
        }
    if (bad || sum1 != sum0) { fprintf(stderr, "  FAIL: sheet-grid flip (%d wrong px)\n", bad); fails++; }
    /* strip page 20 x 10, margin 1, one line at dy 1: fragment of piece 0 (source cols 0-3, rows 1-6) at dx 0,
     * fragment of piece 1 (source cols 6-9, rows 0-7) at dx 6 -> page cols 7-10, rows 1-8 flip */
    if (write_text(ledger, "{\"schema\":\"vesuvius-sheet-strip-v1\",\"source_w\":12,\"source_h\":8,\"page_w\":20,"
                           "\"page_h\":10,\"margin\":1,\"line_list\":[[1,8,0]],"
                           "\"fragment_list\":[[0,0,0,4,1,7,0],[1,0,6,10,0,8,6]]}\n") != 0) fails++;
    else {
        uint8_t page[20 * 10], pg0[20 * 10];
        for (y = 0; y < 10; y++) for (x = 0; x < 20; x++) page[y * 20 + x] = (uint8_t)(y * 20 + x);
        memcpy(pg0, page, sizeof page);
        if (apply_view(arena, page, 10, 20, p, 2, H, W, ledger, tl, 0, &vs) != 0 || vs.done != 1 || vs.frags != 2) fails++;
        bad = 0;
        for (y = 0; y < 10; y++)
            for (x = 0; x < 20; x++) {
                int in = x >= 7 && x < 11 && y >= 1 && y < 9;
                int want = in ? pg0[(1 + 8 - 1 - (y - 1)) * 20 + x] : pg0[y * 20 + x];
                if (page[y * 20 + x] != want) bad++;
            }
        if (bad) { fprintf(stderr, "  FAIL: strip-page flip (%d wrong px)\n", bad); fails++; }
        /* the reading transform on the strip page: the line block (rows 1-8, no flow width -> all columns) turned,
         * piece 0 (rot180) as turned, piece 1 (none) turned back; rows 0 and 9 are outside every line */
        {
            int tr[2] = { T_ROT180, T_NONE };
            memcpy(page, pg0, sizeof page);
            if (apply_view(arena, page, 10, 20, p, 2, H, W, ledger, tr, 1, &vs) != 0 || vs.done != 1 || vs.blocks != 1)
                fails++;
            bad = 0;
            for (y = 0; y < 10; y++)
                for (x = 0; x < 20; x++) {
                    /* block pixel (x, y) after the turn shows (19 - x, 9 - y); piece 1's fragment (page cols 7-10,
                     * rows 1-8 before the turn) lands at cols 9-12, rows 1-8 and is turned back there */
                    int sx = 19 - x, sy = 9 - y, want = 0;
                    if (y == 0 || y == 9) { sx = x; sy = y; }
                    if (x >= 9 && x < 13 && y >= 1 && y < 9) { sx = 7 + (x - 9); sy = 1 + (y - 1); }
                    want = pg0[sy * 20 + sx];
                    if (page[y * 20 + x] != want) bad++;
                }
            if (bad) { fprintf(stderr, "  FAIL: strip-page reading turn (%d wrong px)\n", bad); fails++; }
        }
        /* a ledger of another page size is refused */
        if (apply_view(arena, page, 9, 20, p, 2, H, W, ledger, tl, 0, &vs) == 0) {
            fprintf(stderr, "  FAIL: mismatched ledger accepted\n");
            fails++;
        }
        remove(ledger);
    }
    /* strip page 22 x 14, margin 1, flow width 20: main line at dy 1 (h 8), tray line at dy 10 (h 3) holding piece 2
     * (source cols 10-11, rows 0-2) at dx 0.  Turned: each block within cols [1, 21) of its own rows, the tray stays
     * below; piece 1 (none) is turned back, pieces 0 and 2 (rot180) stay turned; margins never move. */
    if (write_text(ledger, "{\"schema\":\"vesuvius-sheet-strip-v1\",\"source_w\":12,\"source_h\":8,\"page_w\":22,"
                           "\"page_h\":14,\"margin\":1,\"flow_width\":20,\"line_list\":[[1,8,0],[10,3,1]],"
                           "\"fragment_list\":[[0,0,0,4,1,7,0],[1,0,6,10,0,8,6],[2,1,10,12,0,3,0]]}\n") != 0) fails++;
    else {
        uint8_t page[22 * 14], pg0[22 * 14];
        Piece q[3];
        int tr[3] = { T_ROT180, T_NONE, T_ROT180 };
        q[0] = p[0]; q[1] = p[1];
        q[2].col0 = 10; q[2].col1 = 12; q[2].row0 = 0; q[2].row1 = 3; q[2].team = 5; q[2].mirror = 1;
        for (y = 0; y < 14; y++) for (x = 0; x < 22; x++) page[y * 22 + x] = (uint8_t)(y * 22 + x);
        memcpy(pg0, page, sizeof page);
        if (apply_view(arena, page, 14, 22, q, 3, H, W, ledger, tr, 1, &vs) != 0 || vs.done != 1 || vs.blocks != 2 ||
            vs.frags != 3 || vs.split_rev != 0)
            fails++;
        bad = 0;
        for (y = 0; y < 14; y++)
            for (x = 0; x < 22; x++) {
                int sx = x, sy = y;
                if (x >= 1 && x < 21 && y >= 1 && y < 9) { sx = 21 - x; sy = 9 - y; }
                if (x >= 1 && x < 21 && y >= 10 && y < 13) { sx = 21 - x; sy = 22 - y; }
                /* piece 1's fragment (cols 7-10, rows 1-8) turns to cols 11-14 and is turned back there */
                if (x >= 11 && x < 15 && y >= 1 && y < 9) { sx = 7 + (x - 11); sy = y; }
                if (page[y * 22 + x] != pg0[sy * 22 + sx]) bad++;
            }
        if (bad) { fprintf(stderr, "  FAIL: strip-page block turn (%d wrong px)\n", bad); fails++; }
        remove(ledger);
    }
    /* a piece split over two fragments that still needs its columns reversed after the turn is counted */
    if (write_text(ledger, "{\"schema\":\"vesuvius-sheet-strip-v1\",\"source_w\":12,\"source_h\":8,\"page_w\":20,"
                           "\"page_h\":22,\"margin\":1,\"line_list\":[[1,8,0],[11,8,0]],"
                           "\"fragment_list\":[[0,0,0,4,1,7,0],[1,0,6,8,0,8,6],[1,1,8,10,0,8,0]]}\n") != 0) fails++;
    else {
        uint8_t page[20 * 22];
        int tr[2] = { T_ROT180, T_NONE };
        memset(page, 7, sizeof page);
        if (apply_view(arena, page, 22, 20, p, 2, H, W, ledger, tr, 1, &vs) != 0 || vs.done != 2 || vs.split_rev != 1) {
            fprintf(stderr, "  FAIL: split piece count (done %zu, split_rev %zu)\n", vs.done, vs.split_rev);
            fails++;
        }
        remove(ledger);
    }
    /* strip page 6 x 17, margin 1, flow width 3 (strip_layout's overhang rule, 2026-11-02): both pieces are wider than
     * a line, so each hangs out on a line of its own past the flow width -- piece 1 (source cols 6-9, rows 0-7) on
     * line 0 at dy 1 (page cols 1-4, rows 1-8), piece 0 (source cols 0-3, rows 1-6) on line 1 at dy 10 (rows 10-15).
     * The flow area reaches the farthest fragment (cols [1, 5)), so the page is accepted, unturned and turned. */
    if (write_text(ledger, "{\"schema\":\"vesuvius-sheet-strip-v1\",\"source_w\":12,\"source_h\":8,\"page_w\":6,"
                           "\"page_h\":17,\"margin\":1,\"flow_width\":3,\"line_list\":[[1,8,0],[10,6,0]],"
                           "\"fragment_list\":[[1,0,6,10,0,8,0],[0,1,0,4,1,7,0]]}\n") != 0) fails++;
    else {
        uint8_t page[6 * 17], pg0[6 * 17];
        int tr[2] = { T_ROT180, T_NONE };
        for (y = 0; y < 17; y++) for (x = 0; x < 6; x++) page[y * 6 + x] = (uint8_t)(y * 6 + x);
        memcpy(pg0, page, sizeof page);
        /* unturned: piece 1 (flip_ud) flips within its page rectangle, cols 1-4 rows 1-8, past the flow width */
        if (apply_view(arena, page, 17, 6, p, 2, H, W, ledger, tl, 0, &vs) != 0 || vs.done != 1 || vs.frags != 2) {
            fprintf(stderr, "  FAIL: overhanging line refused unturned\n");
            fails++;
        }
        bad = 0;
        for (y = 0; y < 17; y++)
            for (x = 0; x < 6; x++) {
                int in = x >= 1 && x < 5 && y >= 1 && y < 9;
                if (page[y * 6 + x] != (in ? pg0[(9 - y) * 6 + x] : pg0[y * 6 + x])) bad++;
            }
        if (bad) { fprintf(stderr, "  FAIL: overhanging line flip (%d wrong px)\n", bad); fails++; }
        /* turned: the main block cols [1, 5) rows [1, 16) turns as one; piece 1 (none) is turned back in its turned
         * rectangle (cols 1-4, rows 8-15), piece 0 (rot180) stays turned (rows 1-6); the right margin never moves */
        memcpy(page, pg0, sizeof page);
        if (apply_view(arena, page, 17, 6, p, 2, H, W, ledger, tr, 1, &vs) != 0 || vs.done != 1 || vs.blocks != 1 ||
            vs.frags != 2 || vs.split_rev != 0) {
            fprintf(stderr, "  FAIL: overhanging line refused turned\n");
            fails++;
        }
        bad = 0;
        for (y = 0; y < 17; y++)
            for (x = 0; x < 6; x++) {
                int sx = x, sy = y;
                if (x >= 1 && x < 5 && y >= 1 && y < 16) { sx = 5 - x; sy = 16 - y; }
                if (x >= 1 && x < 5 && y >= 8 && y < 16) { sx = x; sy = y - 7; }
                if (page[y * 6 + x] != pg0[sy * 6 + sx]) bad++;
            }
        if (bad) { fprintf(stderr, "  FAIL: overhanging line block turn (%d wrong px)\n", bad); fails++; }
        remove(ledger);
    }
    /* the sheet grid must match the handedness grid */
    if (apply_view(arena, img, H, W - 1, p, 2, H, W, NULL, tl, 0, &vs) == 0) {
        fprintf(stderr, "  FAIL: mismatched grid accepted\n");
        fails++;
    }
    {   /* the four-way rule, both scan orientations, and an unmeasured piece */
        Piece team = { 0, 1, 0, 1, 9, 1 }, mir = { 0, 1, 0, 1, 1, 9 };
        int ok = decide_t(&team, 1, 1) == T_NONE && decide_t(&team, -1, 1) == T_ROT180 &&
                 decide_t(&mir, 1, 1) == T_FLIP_LR && decide_t(&mir, -1, 1) == T_FLIP_UD &&
                 decide_t(&team, 1, 0) == T_ROT180 && decide_t(&team, -1, 0) == T_NONE &&
                 decide_t(&mir, 1, 0) == T_FLIP_UD && decide_t(&mir, -1, 0) == T_FLIP_LR &&
                 decide_t(&team, 0, 0) == T_NONE && decide_t(&mir, 0, 1) == T_NONE;
        int k = 0;
        for (k = 0; k < 4; k++) ok = ok && after_turn(after_turn(k)) == k;
        if (!ok) { fprintf(stderr, "  FAIL: reading transform rule\n"); fails++; }
    }
    {   /* sheet grid, page turn: piece 0 needs rot180 (turned with the page), piece 1 needs none (turned back) */
        int tr[2] = { T_ROT180, T_NONE };
        memcpy(img, orig, sizeof img);
        if (apply_view(arena, img, H, W, p, 2, H, W, NULL, tr, 1, &vs) != 0 || vs.done != 1 || vs.blocks != 1) fails++;
        bad = 0;
        for (y = 0; y < H; y++)
            for (x = 0; x < W; x++) {
                /* after the turn piece 1 (cols 6-9, rows 0-7) sits at cols 2-5 and is turned back in place */
                int sx = W - 1 - x, sy = H - 1 - y;
                if (x >= 2 && x < 6) { sx = 6 + (x - 2); sy = y; }
                if (img[y * W + x] != orig[sy * W + sx]) bad++;
            }
        if (bad) { fprintf(stderr, "  FAIL: sheet-grid reading turn (%d wrong px)\n", bad); fails++; }
    }
    {   /* per-piece row direction from a geometry zarr: piece 0 z grows down its rows, piece 1 shrinks */
        const char *gdir = "sheet_reading_selftest_geometry.zarr";
        enum { GH = 16, GW = 24 };
        float z[GH * GW];
        Piece g[2] = { { 0, 10, 0, 16, 50, 1 }, { 12, 22, 0, 16, 1, 50 } };
        int dir[2] = { 0, 0 };
        double md[2] = { 0.0, 0.0 };
        long pr[2] = { 0, 0 };
        for (y = 0; y < GH; y++)
            for (x = 0; x < GW; x++)
                z[y * GW + x] = x < 10 ? 100.0f + 0.9f * (float)y : (x >= 12 && x < 22 ? 200.0f - 0.9f * (float)y : NAN);
        if (write_test_geometry(gdir, 6, GH, GW, 8, 12, z) != 0 ||
            piece_row_dirs(arena, gdir, GH, GW, g, 2, dir, md, pr) != 0) {
            fprintf(stderr, "  FAIL: geometry zarr read\n");
            fails++;
        } else if (dir[0] != 1 || dir[1] != -1 || fabs(md[0] - 0.9) > 0.006 || fabs(md[1] + 0.9) > 0.006 ||
                   pr[0] != 140 || pr[1] != 140 || decide_t(&g[0], dir[0], 0) != T_ROT180 ||
                   decide_t(&g[1], dir[1], 0) != T_FLIP_LR) {
            fprintf(stderr, "  FAIL: row directions %d %d (median %.3f %.3f, pairs %ld %ld)\n", dir[0], dir[1],
                    md[0], md[1], pr[0], pr[1]);
            fails++;
        }
        remove_test_geometry(gdir, GH, GW, 8, 12);
    }
    Arena_dispose(&arena);
    if (!fails) (void)ves_selftest_clean(srd_st_dir);
    fprintf(stderr, "[selftest] sheet_reading %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv)
{
    const char *in = NULL, *hand = NULL, *stem = NULL, *ledger = NULL, *geom = NULL, *top = NULL;
    char path[2400];
    Arena_T arena = NULL;
    uint8_t *img = NULL;
    int H = 0, W = 0, i = 0, rc = 1, f = 0, png_f = 0, turned = 0;
    int *t = NULL, *dir = NULL;
    double *med = NULL, area_turn = 0.0, area_all = 0.0;
    long gh = 0, gw = 0, *pairs = NULL;
    Piece *p = NULL;
    size_t n = 0, k = 0, mp = 0, count[4] = { 0, 0, 0, 0 }, unmeasured = 0;
    ViewStats vs;
    double t0 = ves_clock_sec();
    FILE *fp = NULL;

    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) return selftest();
    if (argc < 4) {
        fprintf(stderr, "usage: sheet_reading <in.tif> <handedness.json> <out_stem> [--strip <ledger.json>]"
                        " [--reading <geometry.zarr> z-low|z-high]\n"
                        "       sheet_reading --selftest\n");
        return 1;
    }
    in = argv[1]; hand = argv[2]; stem = argv[3];
    for (i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--strip") == 0 && i + 1 < argc) ledger = argv[++i];
        else if (strcmp(argv[i], "--reading") == 0 && i + 2 < argc) { geom = argv[++i]; top = argv[++i]; }
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    if (top != NULL && strcmp(top, "z-low") != 0 && strcmp(top, "z-high") != 0) {
        fprintf(stderr, "sheet_reading: --reading needs z-low or z-high (the scan's z end at the scroll's top)\n");
        return 1;
    }
    arena = Arena_new();
    if (read_pieces(arena, hand, &gh, &gw, &p, &n) != 0 || load_gray_any(arena, in, &img, &H, &W) != 0) goto out;
    t = (int *)ARENA_CALLOC(arena, n ? n : 1, sizeof *t);
    dir = (int *)ARENA_CALLOC(arena, n ? n : 1, sizeof *dir);
    med = (double *)ARENA_CALLOC(arena, n ? n : 1, sizeof *med);
    pairs = (long *)ARENA_CALLOC(arena, n ? n : 1, sizeof *pairs);
    for (k = 0; k < n; k++) mp += p[k].mirror > p[k].team;
    if (geom == NULL) {
        for (k = 0; k < n; k++) t[k] = p[k].mirror > p[k].team ? T_FLIP_UD : T_NONE;
    } else {
        if (piece_row_dirs(arena, geom, gh, gw, p, n, dir, med, pairs) != 0) goto out;
        for (k = 0; k < n; k++) {
            double a = (double)(p[k].team + p[k].mirror);
            t[k] = decide_t(&p[k], dir[k], strcmp(top, "z-low") == 0);
            count[t[k]]++;
            unmeasured += dir[k] == 0;
            area_all += a;
            if (t[k] == T_ROT180 || t[k] == T_FLIP_UD) area_turn += a;
        }
        turned = 2.0 * area_turn > area_all;
    }
    if (apply_view(arena, img, H, W, p, n, gh, gw, ledger, t, turned, &vs) != 0) {
        fprintf(stderr, "ERROR: reading view failed (grid, ledger or piece bounds)\n");
        goto out;
    }
    snprintf(path, sizeof path, "%s.tif", stem);
    if (ves_ensure_parent_dir(path) != 0 || TiffIO_save(path, img, 1, H, W) != 0) {
        fprintf(stderr, "ERROR: cannot write %s\n", path);
        goto out;
    }
    for (f = 1; f <= 16 && png_f == 0; f *= 2) {       /* PNG at full size, or the smallest power-of-2 downsample */
        Arena_Mark mark = Arena_save(arena);
        int32_t ow = 0, oh = 0;
        uint8_t *small = (uint8_t *)ARENA_ALLOC(arena, (size_t)((W + f - 1) / f) * (size_t)((H + f - 1) / f));
        if (StripLayout_downsample(img, W, H, f, small, &ow, &oh) == 0) {
            snprintf(path, sizeof path, "%s.png", stem);
            if (VesPng_write_gray(path, small, ow, oh) == 0) png_f = f;
        }
        Arena_restore(arena, mark);
    }
    snprintf(path, sizeof path, "%s.json", stem);
    fp = fopen(path, "wb");
    if (fp == NULL) { fprintf(stderr, "ERROR: cannot write %s\n", path); goto out; }
    fprintf(fp, "{\"schema\":\"sheet-reading-v1\",\"input\":\"");
    for (k = 0; in[k]; k++) fprintf(fp, in[k] == '\\' ? "/" : "%c", in[k]);
    if (geom == NULL) {
        fprintf(fp, "\",\"mode\":\"%s\",\"pieces\":%zu,\"mirrored_pieces\":%zu,\"flipped\":%zu,\"fragments\":%zu,"
                    "\"png_downsample\":%d,\"meaning\":\"mirror-imaged pieces flipped top to bottom; which way is up "
                    "is not decided\"}\n", ledger ? "strip" : "sheet", n, mp, vs.done, vs.frags, png_f);
    } else {
        fprintf(fp, "\",\"mode\":\"%s\",\"reading\":true,\"scroll_top\":\"%s\",\"page_turned\":%s,\"pieces\":%zu,"
                    "\"mirrored_pieces\":%zu,\"transforms\":{\"none\":%zu,\"rot180\":%zu,\"flip_lr\":%zu,\"flip_ud\":%zu},"
                    "\"unmeasured\":%zu,\"changed_in_place\":%zu,\"fragments\":%zu,\"turned_blocks\":%zu,"
                    "\"split_pieces_order_kept\":%zu,\"png_downsample\":%d,"
                    "\"meaning\":\"every piece the right way round: handedness x rows' run in z x the scroll's top end; "
                    "a page mostly needing a half turn is turned first (a strip page's main and tray lines each as a "
                    "block), then every piece gets its remaining transform in place\",\n\"piece_fields\":[\"col0\",\"col1\","
                    "\"row0\",\"row1\",\"px_team\",\"px_mirror\",\"median_dz_per_row\",\"pairs\",\"transform\"],\n"
                    "\"piece_list\":[", ledger ? "strip" : "sheet", top, turned ? "true" : "false", n, mp, count[T_NONE],
                count[T_ROT180], count[T_FLIP_LR], count[T_FLIP_UD], unmeasured, vs.done, vs.frags, vs.blocks,
                vs.split_rev, png_f);
        for (k = 0; k < n; k++)
            fprintf(fp, "%s[%ld,%ld,%ld,%ld,%ld,%ld,%.3f,%ld,\"%s\"]", k ? ",\n" : "\n", p[k].col0, p[k].col1, p[k].row0,
                    p[k].row1, p[k].team, p[k].mirror, med[k], pairs[k], T_NAME[t[k]]);
        fprintf(fp, "]}\n");
    }
    fclose(fp);
    if (geom == NULL)
        fprintf(stderr, "[sheet_reading] %s: %zu of %zu pieces mirror-imaged; flipped %zu %s; %dx%d, png 1/%d, %.1f s\n",
                stem, mp, n, vs.done, ledger ? "fragments" : "pieces", W, H, png_f, ves_clock_sec() - t0);
    else
        fprintf(stderr, "[sheet_reading] %s: reading orientation (scroll top = %s): %zu pieces -> none %zu, rot180 %zu, "
                        "flip_lr %zu, flip_ud %zu (unmeasured %zu); %zu block(s) turned half round; %zu %s changed in "
                        "place (%zu split pieces keep their fragment order); %dx%d, png 1/%d, %.1f s\n", stem, top, n,
                count[T_NONE], count[T_ROT180], count[T_FLIP_LR], count[T_FLIP_UD], unmeasured, vs.blocks, vs.done,
                ledger ? "fragments" : "pieces", vs.split_rev, W, H, png_f, ves_clock_sec() - t0);
    rc = 0;
out:
    if (arena != NULL) Arena_dispose(&arena);
    return rc;
}
