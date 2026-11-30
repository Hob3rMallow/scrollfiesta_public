#include "pred_extent.h"
#include "arena.h"
#include "tiff_io.h"
#include "ves_platform.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tiffio.h>

enum { PE_CUBE = 128, PE_PATH = 2048 };
#define PE_VOXELS ((size_t)PE_CUBE * PE_CUBE * PE_CUBE)

/* "z#####_y#####_x#####", 128-aligned, non-negative */
static int pe_parse_id(const char *id, long o[3])
{
    long z = 0, y = 0, x = 0;
    char tail = 0;
    if (id == NULL || strlen(id) != 20 || id[0] != 'z' || id[6] != '_' || id[7] != 'y' || id[13] != '_' || id[14] != 'x')
        return -1;
    for (int i = 1; i < 20; i++)
        if (i != 6 && i != 7 && i != 13 && i != 14 && (id[i] < '0' || id[i] > '9')) return -1;
    if (sscanf(id, "z%5ld_y%5ld_x%5ld%c", &z, &y, &x, &tail) != 3) return -1;
    if (z % PE_CUBE || y % PE_CUBE || x % PE_CUBE) return -1;
    o[0] = z; o[1] = y; o[2] = x;
    return 0;
}

/* per axis, the cube's local indices inside the band; 1 when any voxel of the cube is in it */
static int pe_axis_masks(const long o[3], const long shape[3], int band, uint8_t m[3][PE_CUBE], size_t *count)
{
    size_t in_axis[3] = { 0, 0, 0 };
    for (int a = 0; a < 3; a++)
        for (int i = 0; i < PE_CUBE; i++) {
            const long c = o[a] + i;
            m[a][i] = (uint8_t)(c < band || c >= shape[a] - band);
            in_axis[a] += m[a][i];
        }
    /* the voxels with any axis in the band: all of them less those with no axis in it */
    *count = PE_VOXELS - (size_t)(PE_CUBE - in_axis[0]) * (PE_CUBE - in_axis[1]) * (PE_CUBE - in_axis[2]);
    return *count > 0;
}

static int pe_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;
    fclose(f);
    return 1;
}

/* the temporary written beside a file, replacing it in one step (a hard link to the old file keeps the old data) */
static int pe_replace(const char *tmp, const char *path)
{
#ifdef _WIN32
    return MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : -1;
#else
    return rename(tmp, path);
#endif
}

/* F0's float16 probability cube: PE_CUBE pages of PE_CUBE x PE_CUBE IEEE half words, kept as raw 16-bit words */
static int pe_load_f16(const char *path, uint16_t *out)
{
    TIFF *tif = TIFFOpen(path, "r");
    int page = 0, rc = 0;
    if (tif == NULL) return -1;
    do {
        uint32_t w = 0, h = 0;
        uint16_t bps = 0, fmt = 0, spp = 1;
        TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
        TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
        TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps);
        TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &fmt);
        TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
        if (w != PE_CUBE || h != PE_CUBE || bps != 16 || fmt != SAMPLEFORMAT_IEEEFP || spp != 1 || page >= PE_CUBE) {
            rc = -1;
            break;
        }
        for (uint32_t y = 0; y < h && rc == 0; y++)
            if (TIFFReadScanline(tif, out + ((size_t)page * PE_CUBE + y) * PE_CUBE, y, 0) < 0) rc = -1;
        page++;
    } while (rc == 0 && TIFFReadDirectory(tif));
    TIFFClose(tif);
    return rc == 0 && page == PE_CUBE ? 0 : -1;
}

static int pe_save_f16(const char *path, const uint16_t *in)
{
    uint16_t row[PE_CUBE];
    TIFF *tif = TIFFOpen(path, "w");
    if (tif == NULL) return -1;
    for (int z = 0; z < PE_CUBE; z++) {
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, PE_CUBE);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, PE_CUBE);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 16);
        TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, PE_CUBE);
        TIFFSetField(tif, TIFFTAG_SUBFILETYPE, FILETYPE_PAGE);
        TIFFSetField(tif, TIFFTAG_PAGENUMBER, z, PE_CUBE);
        for (int y = 0; y < PE_CUBE; y++) {
            memcpy(row, in + ((size_t)z * PE_CUBE + (size_t)y) * PE_CUBE, sizeof row);
            if (TIFFWriteScanline(tif, row, (uint32_t)y, 0) < 0) { TIFFClose(tif); return -1; }
        }
        if (!TIFFWriteDirectory(tif)) { TIFFClose(tif); return -1; }
    }
    TIFFClose(tif);
    return 0;
}

/* zero the band's words / bytes of one cube; returns how many were nonzero */
static size_t pe_zero_u8(uint8_t *v, const uint8_t m[3][PE_CUBE])
{
    size_t n = 0;
    for (int z = 0; z < PE_CUBE; z++)
        for (int y = 0; y < PE_CUBE; y++) {
            uint8_t *row = v + ((size_t)z * PE_CUBE + (size_t)y) * PE_CUBE;
            const int whole = m[0][z] | m[1][y];
            for (int x = 0; x < PE_CUBE; x++)
                if ((whole | m[2][x]) && row[x]) { row[x] = 0; n++; }
        }
    return n;
}

static size_t pe_zero_u16(uint16_t *v, const uint8_t m[3][PE_CUBE])
{
    size_t n = 0;
    for (int z = 0; z < PE_CUBE; z++)
        for (int y = 0; y < PE_CUBE; y++) {
            uint16_t *row = v + ((size_t)z * PE_CUBE + (size_t)y) * PE_CUBE;
            const int whole = m[0][z] | m[1][y];
            for (int x = 0; x < PE_CUBE; x++)
                if ((whole | m[2][x]) && row[x]) { row[x] = 0; n++; }
        }
    return n;
}

static int pe_mask_u8(const char *path, const uint8_t m[3][PE_CUBE], Arena_T scratch, PredExtentStats *st)
{
    char tmp[PE_PATH];
    uint8_t *v = NULL, *back = NULL;
    int d = 0, h = 0, w = 0, d2 = 0, h2 = 0, w2 = 0;
    size_t n;
    if (!pe_exists(path)) { st->files_missing++; return 0; }
    if (TiffIO_load(scratch, path, &v, &d, &h, &w) || d != PE_CUBE || h != PE_CUBE || w != PE_CUBE) {
        fprintf(stderr, "[pred extent] %s: not a uint8 %d^3 cube\n", path, PE_CUBE);
        return -1;
    }
    n = pe_zero_u8(v, m);
    if (n == 0) return 0;                                   /* nothing in the band: the file is not rewritten */
    snprintf(tmp, sizeof tmp, "%s.extent-%d.tmp", path, ves_getpid());
    if (TiffIO_save(tmp, v, PE_CUBE, PE_CUBE, PE_CUBE) || TiffIO_load(scratch, tmp, &back, &d2, &h2, &w2) ||
        d2 != PE_CUBE || h2 != PE_CUBE || w2 != PE_CUBE || memcmp(v, back, PE_VOXELS) != 0 || pe_replace(tmp, path)) {
        fprintf(stderr, "[pred extent] %s: write / read-back / replace failed\n", path);
        (void)ves_unlink(tmp);
        return -1;
    }
    st->files_rewritten++;
    st->pred_voxels_zeroed += n;
    return 0;
}

static int pe_mask_f16(const char *path, const uint8_t m[3][PE_CUBE], uint16_t *v, uint16_t *back, PredExtentStats *st)
{
    char tmp[PE_PATH];
    size_t n;
    if (!pe_exists(path)) { st->files_missing++; return 0; }
    if (pe_load_f16(path, v)) {
        fprintf(stderr, "[pred extent] %s: not a float16 %d^3 cube\n", path, PE_CUBE);
        return -1;
    }
    n = pe_zero_u16(v, m);
    if (n == 0) return 0;
    snprintf(tmp, sizeof tmp, "%s.extent-%d.tmp", path, ves_getpid());
    if (pe_save_f16(tmp, v) || pe_load_f16(tmp, back) || memcmp(v, back, PE_VOXELS * sizeof *v) != 0 ||
        pe_replace(tmp, path)) {
        fprintf(stderr, "[pred extent] %s: write / read-back / replace failed\n", path);
        (void)ves_unlink(tmp);
        return -1;
    }
    st->files_rewritten++;
    st->prob_voxels_zeroed += n;
    return 0;
}

int PredExtent_mask(const char *grid, const char *const *ids, size_t n_ids, const long shape[3], int band,
                    PredExtentStats *st)
{
    char path[PE_PATH];
    uint16_t *f16 = NULL, *back = NULL;
    Arena_T scratch = NULL;
    int rc = 0;
    if (st == NULL) return -1;
    memset(st, 0, sizeof *st);
    if (grid == NULL || (ids == NULL && n_ids) || shape == NULL || band < 0 || strlen(grid) > 1024) return -1;
    for (int a = 0; a < 3; a++)
        if (shape[a] < 1) return -1;
    f16 = (uint16_t *)malloc(PE_VOXELS * sizeof *f16);
    back = (uint16_t *)malloc(PE_VOXELS * sizeof *back);
    scratch = Arena_new();
    if (f16 == NULL || back == NULL) rc = -1;
    for (size_t i = 0; i < n_ids && rc == 0; i++) {
        long o[3];
        uint8_t m[3][PE_CUBE];
        size_t count = 0;
        st->cubes_listed++;
        if (pe_parse_id(ids[i], o)) {
            fprintf(stderr, "[pred extent] not a cube id: %s\n", ids[i] ? ids[i] : "(null)");
            rc = -1;
            break;
        }
        if (!pe_axis_masks(o, shape, band, m, &count)) continue;      /* no voxel in the band: untouched */
        st->cubes_in_band++;
        st->band_voxels += count;
        snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", grid, ids[i]);
        if (pe_mask_u8(path, m, scratch, st)) { rc = -1; break; }
        snprintf(path, sizeof path, "%s/probability/%s.tif", grid, ids[i]);
        if (pe_mask_f16(path, m, f16, back, st)) { rc = -1; break; }
        Arena_free(scratch);
    }
    free(f16);
    free(back);
    if (scratch) Arena_dispose(&scratch);
    return rc;
}

/* a path as a JSON string body: backslashes and quotes escaped (Windows paths; dc_ledger.c's json_path) */
static const char *pe_json_str(const char *s, char *buf, size_t cap)
{
    size_t o = 0;
    for (; *s && o + 2 < cap; s++) {
        if (*s == '\\' || *s == '"') buf[o++] = '\\';
        buf[o++] = *s;
    }
    buf[o] = 0;
    return buf;
}

int PredExtent_run(const char *grid, const char *list_path, const long shape[3], int band)
{
    char line[256], path[PE_PATH], esc[2 * PE_PATH];
    char **ids = NULL;
    size_t n = 0, cap = 0;
    PredExtentStats st;
    int rc = -1;
    FILE *f = fopen(list_path, "r");
    if (f == NULL) { fprintf(stderr, "[pred extent] cannot read %s\n", list_path); return -1; }
    while (fgets(line, sizeof line, f)) {
        size_t len = strcspn(line, "\r\n");
        line[len] = 0;
        if (len == 0 || line[0] == '#') continue;
        if (n == cap) {
            char **g = (char **)realloc(ids, (cap ? cap * 2 : 256) * sizeof *ids);
            if (g == NULL) goto done;
            ids = g;
            cap = cap ? cap * 2 : 256;
        }
        ids[n] = (char *)malloc(len + 1);
        if (ids[n] == NULL) goto done;
        memcpy(ids[n], line, len + 1);
        n++;
    }
    if (PredExtent_mask(grid, (const char *const *)ids, n, shape, band, &st) != 0) goto done;
    snprintf(path, sizeof path, "%s/extent_mask.json", grid);
    {
        FILE *r = fopen(path, "w");
        int bad;
        if (r == NULL) goto done;
        bad = fprintf(r, "{\n  \"schema\":\"f0-extent-mask-v1\",\n  \"list\":\"%s\",\n  \"volume_shape_zyx\":[%ld,%ld,%ld],\n"
                         "  \"band_vox\":%d,\n  \"cubes_listed\":%zu,\n  \"cubes_in_band\":%zu,\n  \"files_rewritten\":%zu,\n"
                         "  \"files_missing\":%zu,\n  \"band_voxels\":%zu,\n  \"pred_voxels_zeroed\":%zu,\n"
                         "  \"prob_voxels_zeroed\":%zu,\n  \"policy\":\"F0's prediction (binary and float16 probability) "
                         "zeroed within band_vox voxels of the volume's extent planes and past them; other voxels and "
                         "cubes unchanged; a changed file written beside and renamed over the original\"\n}\n",
                      pe_json_str(list_path, esc, sizeof esc), shape[0], shape[1], shape[2], band, st.cubes_listed, st.cubes_in_band,
                      st.files_rewritten, st.files_missing, st.band_voxels, st.pred_voxels_zeroed,
                      st.prob_voxels_zeroed) < 0;
        if (fclose(r)) bad = 1;
        if (bad) goto done;
    }
    fprintf(stderr, "[pred extent] %zu cubes listed, %zu in the band: %zu files rewritten, %zu binary and %zu probability "
                    "voxels zeroed (band %d vox, volume %ld x %ld x %ld)\n", st.cubes_listed, st.cubes_in_band,
            st.files_rewritten, st.pred_voxels_zeroed, st.prob_voxels_zeroed, band, shape[0], shape[1], shape[2]);
    rc = 0;
done:
    fclose(f);
    for (size_t i = 0; i < n; i++) free(ids[i]);
    free(ids);
    return rc;
}

/* ---- selftest -------------------------------------------------------------------------------------------------- */

static uint8_t pet_u8(long z, long y, long x) { return (uint8_t)(((z * 7 + y * 3 + x) % 5 == 0) ? 255 : 0); }
static uint16_t pet_f16(long z, long y, long x) { return (uint16_t)(((z + y + x) % 11 == 0) ? 0 : 0x3000 + (z + 2 * y + x) % 97); }

static int pet_write(const char *base, const char *id, const long o[3])
{
    char path[PE_PATH];
    uint8_t *u = (uint8_t *)malloc(PE_VOXELS);
    uint16_t *f = (uint16_t *)malloc(PE_VOXELS * sizeof *f);
    int rc = (u == NULL || f == NULL) ? -1 : 0;
    for (long z = 0; rc == 0 && z < PE_CUBE; z++)
        for (long y = 0; y < PE_CUBE; y++)
            for (long x = 0; x < PE_CUBE; x++) {
                const size_t i = ((size_t)z * PE_CUBE + (size_t)y) * PE_CUBE + (size_t)x;
                u[i] = pet_u8(o[0] + z, o[1] + y, o[2] + x);
                f[i] = pet_f16(o[0] + z, o[1] + y, o[2] + x);
            }
    if (rc == 0) {
        snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", base, id);
        rc = TiffIO_save(path, u, PE_CUBE, PE_CUBE, PE_CUBE);
    }
    if (rc == 0) {
        snprintf(path, sizeof path, "%s/probability/%s.tif", base, id);
        rc = pe_save_f16(path, f);
    }
    free(u);
    free(f);
    return rc;
}

/* every voxel: the band's zero, the pattern elsewhere; *band_nz_u8 / _f16 = the pattern's nonzero count in the band */
static int pet_check(const char *base, const char *id, const long o[3], const long shape[3], int band, int masked,
                     Arena_T arena, size_t *band_nz_u8, size_t *band_nz_f16)
{
    char path[PE_PATH];
    uint8_t *u = NULL;
    uint16_t *f = (uint16_t *)malloc(PE_VOXELS * sizeof *f);
    int d = 0, h = 0, w = 0, ok = f != NULL;
    snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", base, id);
    ok = ok && TiffIO_load(arena, path, &u, &d, &h, &w) == 0 && d == PE_CUBE && h == PE_CUBE && w == PE_CUBE;
    snprintf(path, sizeof path, "%s/probability/%s.tif", base, id);
    ok = ok && pe_load_f16(path, f) == 0;
    for (long z = 0; ok && z < PE_CUBE; z++)
        for (long y = 0; ok && y < PE_CUBE; y++)
            for (long x = 0; ok && x < PE_CUBE; x++) {
                const long g[3] = { o[0] + z, o[1] + y, o[2] + x };
                const size_t i = ((size_t)z * PE_CUBE + (size_t)y) * PE_CUBE + (size_t)x;
                int in = 0;
                for (int a = 0; a < 3; a++) in |= g[a] < band || g[a] >= shape[a] - band;
                in &= masked;
                if (in) {
                    *band_nz_u8 += pet_u8(g[0], g[1], g[2]) != 0;
                    *band_nz_f16 += pet_f16(g[0], g[1], g[2]) != 0;
                }
                if (u[i] != (in ? 0 : pet_u8(g[0], g[1], g[2])) || f[i] != (in ? 0 : pet_f16(g[0], g[1], g[2]))) ok = 0;
            }
    free(f);
    return ok;
}

static int pet_link(const char *existing, const char *to)
{
#ifdef _WIN32
    return CreateHardLinkA(to, existing, NULL) ? 0 : -1;
#else
    return link(existing, to);
#endif
}

int PredExtent_selftest(void)
{
    char base[PE_PATH], path[PE_PATH], sub[PE_PATH], keep[PE_PATH];
    const long shape[3] = { 400, 400, 400 };      /* the last cubes (384) hold 16 voxels; the band: [0,8) and [392,..) */
    const int band = 8;
    const char *ids[] = { "z00128_y00128_x00128",   /* interior: untouched */
                          "z00000_y00128_x00128",   /* the z- face */
                          "z00384_y00128_x00128",   /* the partial last z cube: 8 voxels in the band, 112 past */
                          "z00000_y00384_x00384",   /* a corner: three faces */
                          "z00384_y00384_x00000" }; /* in the band, its files absent (a listed-empty cube) */
    long o[5][3];
    PredExtentStats st;
    Arena_T arena = Arena_new();
    int fails = 0;
    size_t nz_u8 = 0, nz_f16 = 0;
#define PET_CHECK(expr, what) do { if (!(expr)) { fprintf(stderr, "[pred extent selftest] FAIL %s\n", what); fails++; } } while (0)
    if (ves_selftest_dir(base, sizeof base, "pred_extent")) { Arena_dispose(&arena); return 1; }
    snprintf(sub, sizeof sub, "%s/cubes_PRED", base);
    PET_CHECK(ves_mkdir(sub) == 0, "mkdir cubes_PRED");
    snprintf(sub, sizeof sub, "%s/probability", base);
    PET_CHECK(ves_mkdir(sub) == 0, "mkdir probability");
    for (int i = 0; i < 5; i++) PET_CHECK(pe_parse_id(ids[i], o[i]) == 0, "parse a cube id");
    for (int i = 0; i < 4; i++) PET_CHECK(pet_write(base, ids[i], o[i]) == 0, "write a fixture cube");
    /* the F0 band's own output: a hard link to the z- face cube's binary file must keep F0's bytes */
    snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", base, ids[1]);
    snprintf(keep, sizeof keep, "%s/band_link.tif", base);
    PET_CHECK(pet_link(path, keep) == 0, "hard link fixture");
    PET_CHECK(PredExtent_mask(base, ids, 5, shape, band, &st) == 0, "mask the listed cubes");
    PET_CHECK(st.cubes_listed == 5 && st.cubes_in_band == 4 && st.files_rewritten == 6 && st.files_missing == 2,
              "stats: 5 listed, 4 in the band, 6 files rewritten, 2 absent");
    PET_CHECK(pet_check(base, ids[0], o[0], shape, band, 0, arena, &nz_u8, &nz_f16), "interior cube unchanged");
    for (int i = 1; i < 4; i++)
        PET_CHECK(pet_check(base, ids[i], o[i], shape, band, 1, arena, &nz_u8, &nz_f16),
                  "band and past zero, every other voxel and word unchanged");
    PET_CHECK(st.pred_voxels_zeroed == nz_u8 && st.prob_voxels_zeroed == nz_f16, "zeroed counts = the band's nonzero");
    {
        uint8_t *u = NULL;
        int d = 0, h = 0, w = 0, ok = TiffIO_load(arena, keep, &u, &d, &h, &w) == 0 && d == PE_CUBE;
        for (long z = 0; ok && z < PE_CUBE; z++)
            for (long y = 0; ok && y < PE_CUBE; y++)
                for (long x = 0; ok && x < PE_CUBE; x++)
                    if (u[((size_t)z * PE_CUBE + (size_t)y) * PE_CUBE + (size_t)x] != pet_u8(o[1][0] + z, o[1][1] + y, o[1][2] + x))
                        ok = 0;
        PET_CHECK(ok, "the hard-linked original keeps F0's cube (written beside, renamed over)");
    }
    /* a second pass changes nothing: every band voxel is already zero */
    PET_CHECK(PredExtent_mask(base, ids, 5, shape, band, &st) == 0 && st.files_rewritten == 0, "a second pass rewrites nothing");
    /* the run's record: a JSON string even for a Windows path (backslashes escaped) */
    {
        char list[PE_PATH], text[4096] = { 0 };
        FILE *lf;
        size_t got;
        snprintf(list, sizeof list, "%s/list.txt", base);
#ifdef _WIN32
        for (char *s = list; *s; s++) if (*s == '/') *s = '\\';
#endif
        lf = fopen(list, "w");
        if (lf) { fputs("# the list\nz00000_y00128_x00128\n", lf); fclose(lf); }
        PET_CHECK(lf && PredExtent_run(base, list, shape, band) == 0, "run from a list file");
        snprintf(path, sizeof path, "%s/extent_mask.json", base);
        lf = fopen(path, "rb");
        got = lf ? fread(text, 1, sizeof text - 1, lf) : 0;
        if (lf) fclose(lf);
#ifdef _WIN32
        PET_CHECK(got > 0 && strstr(text, "\\\\list.txt\"") != NULL && strstr(text, "\"cubes_listed\":1") != NULL,
                  "the record escapes the list path and counts the list");
#else
        PET_CHECK(got > 0 && strstr(text, "/list.txt\"") != NULL && strstr(text, "\"cubes_listed\":1") != NULL,
                  "the record names the list and counts it");
#endif
    }
    /* refusals */
    {
        const char *bad_id[] = { "z00128_y00128_x0012" };
        const char *bad_al[] = { "z00100_y00128_x00128" };
        const char *small[] = { "z00000_y00000_x00000" };
        uint8_t tiny[8 * 8 * 8];
        memset(tiny, 1, sizeof tiny);
        PET_CHECK(PredExtent_mask(base, bad_id, 1, shape, band, &st) != 0, "a malformed id refused");
        PET_CHECK(PredExtent_mask(base, bad_al, 1, shape, band, &st) != 0, "an unaligned id refused");
        snprintf(path, sizeof path, "%s/cubes_PRED/%s.tif", base, small[0]);
        PET_CHECK(TiffIO_save(path, tiny, 8, 8, 8) == 0, "write a malformed cube");
        PET_CHECK(PredExtent_mask(base, small, 1, shape, band, &st) != 0, "a cube that is not 128^3 refused");
    }
#undef PET_CHECK
    Arena_dispose(&arena);
    if (!fails && ves_selftest_clean(base) != 0) {
        fprintf(stderr, "[pred extent selftest] could not remove %s\n", base);
        fails++;
    }
    fprintf(stderr, "[pred extent selftest] %s (%d failures)%s%s\n", fails ? "FAIL" : "PASS", fails,
            fails ? "; scratch kept: " : "", fails ? base : "");
    return fails;
}
