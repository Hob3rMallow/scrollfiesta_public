#include "sheet_merge.h"
#include "arena.h"
#include "json_read.h"
#include "ves_platform.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

/* The array format both sides share: shape (D, H, W), chunks (D, C, C). */
typedef struct {
    size_t depth, height, width, chunk;
} SmArray;

/* One block chunk the merge must write column-wise (merge_block's `todo`). */
typedef struct {
    size_t cy, b0, b1;           /* chunk row; the block columns [b0, b1) it carries */
    const char *name;            /* its file name in the block array */
} SmItem;

/* An item's part inside one sheet chunk: the sheet chunk (cy, gx), the global columns [s0, s1). */
typedef struct {
    size_t cy, gx, order, s0, s1;
    const SmItem *item;
} SmUnit;

/* ---------------------------------------------------------------- metadata */

static int sm_string_is(const JsonValue *v, const char *want)
{
    const char *s = v ? Json_as_string(v) : NULL;
    return s && strcmp(s, want) == 0;
}

static int sm_size(const JsonValue *v, size_t *out)
{
    double d = Json_as_double(v, -1.0);
    if (Json_type(v) != JSON_NUMBER || d < 0.0 || d > 9.0e15 || d != (double)(size_t)d) return -1;
    *out = (size_t)d;
    return 0;
}

/* <dir>/.zarray of the sheet-volume format, or -1 with a message. */
static int sm_meta(const char *dir, SmArray *a)
{
    char path[2400];
    const char *err = NULL;
    const JsonValue *m = NULL, *shape = NULL, *chunks = NULL, *v = NULL;
    size_t c0 = 0, c1 = 0, c2 = 0;
    int rc = -1;
    Arena_T arena = Arena_new_sized(1 << 16);
    snprintf(path, sizeof path, "%s/.zarray", dir);
    m = Json_parse_file(arena, path, &err);
    if (!m || Json_type(m) != JSON_OBJECT) {
        fprintf(stderr, "[sheet_merge] %s: unreadable Zarr v2 metadata (%s)\n", path, err ? err : "not an object");
        goto done;
    }
    shape = Json_object_get(m, "shape");
    chunks = Json_object_get(m, "chunks");
    v = Json_object_get(m, "dimension_separator");
    if (Json_member_long(m, "zarr_format", 0) != 2 || !sm_string_is(Json_object_get(m, "dtype"), "|u1") ||
        Json_type(Json_object_get(m, "compressor")) != JSON_NULL ||
        (Json_object_get(m, "filters") && Json_type(Json_object_get(m, "filters")) != JSON_NULL) ||
        (Json_object_get(m, "order") && !sm_string_is(Json_object_get(m, "order"), "C")) ||
        (v && Json_type(v) != JSON_NULL && !sm_string_is(v, ".")) ||
        Json_array_len(shape) != 3 || Json_array_len(chunks) != 3 ||
        sm_size(Json_array_get(shape, 0), &a->depth) || sm_size(Json_array_get(shape, 1), &a->height) ||
        sm_size(Json_array_get(shape, 2), &a->width) || sm_size(Json_array_get(chunks, 0), &c0) ||
        sm_size(Json_array_get(chunks, 1), &c1) || sm_size(Json_array_get(chunks, 2), &c2) ||
        c0 != a->depth || c1 != c2 || c1 == 0 || a->depth == 0) {
        fprintf(stderr, "[sheet_merge] %s: not an uncompressed uint8 '.'-keyed (D, H, W) array with whole-depth "
                        "square chunks\n", path);
        goto done;
    }
    a->chunk = c1;
    rc = 0;
done:
    Arena_dispose(&arena);
    return rc;
}

/* ---------------------------------------------------------------- files */

static int sm_exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0;
}

/* Exactly `bytes` bytes of a chunk file, or -1 (missing, short or long). */
static int sm_read(const char *path, uint8_t *buf, size_t bytes)
{
    FILE *f = fopen(path, "rb");
    int extra = 0, rc = -1;
    if (!f) {
        fprintf(stderr, "[sheet_merge] cannot read %s\n", path);
        return -1;
    }
    if (fread(buf, 1, bytes, f) == bytes) {
        extra = fgetc(f);
        rc = extra == EOF ? 0 : -1;
    }
    fclose(f);
    if (rc) fprintf(stderr, "[sheet_merge] %s is not a chunk of %zu bytes\n", path, bytes);
    return rc;
}

/* A fresh file at path with these bytes (a sibling temporary renamed over it: an existing file -- perhaps a hard
 * link to a block's chunk -- is replaced, never written through). */
static int sm_write_replace(const char *path, const uint8_t *buf, size_t bytes)
{
    char tmp[2448];
    FILE *f = NULL;
    int ok = 0;
    snprintf(tmp, sizeof tmp, "%s.merge.partial", path);
    f = fopen(tmp, "wb");
    if (f) {
        ok = fwrite(buf, 1, bytes, f) == bytes;
        ok = (fclose(f) == 0) && ok;
    }
#ifdef _WIN32
    ok = ok && MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING) != 0;
#else
    ok = ok && rename(tmp, path) == 0;
#endif
    if (!ok) {
        fprintf(stderr, "[sheet_merge] cannot write %s\n", path);
        remove(tmp);
        return -1;
    }
    return 0;
}

/* 0 linked; 1 copied (no link possible and nothing at dst); 2 refused (dst exists); -1 error. */
static int sm_link_or_copy(const char *src, const char *dst)
{
#ifdef _WIN32
    if (CreateHardLinkA(dst, src, NULL)) return 0;
    if (sm_exists(dst)) return 2;
    if (CopyFileA(src, dst, TRUE)) return 1;
#else
    if (link(src, dst) == 0) return 0;
    if (sm_exists(dst)) return 2;
    {
        int in = open(src, O_RDONLY), out = -1, ok = 0;
        char buf[1 << 16];
        if (in >= 0) out = open(dst, O_WRONLY | O_CREAT | O_EXCL, 0644);
        if (in >= 0 && out >= 0) {
            ssize_t n = 0;
            ok = 1;
            while (ok && (n = read(in, buf, sizeof buf)) > 0) ok = write(out, buf, (size_t)n) == n;
            ok = ok && n == 0;
        }
        if (out >= 0 && close(out) != 0) ok = 0;
        if (in >= 0) close(in);
        if (ok) return 1;
        if (out >= 0) remove(dst);
    }
#endif
    fprintf(stderr, "[sheet_merge] cannot link or copy %s -> %s\n", src, dst);
    return -1;
}

static int sm_name_cmp(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* The names of an array directory's chunk files (every entry not starting with '.'), sorted as merge_block's
 * sorted(iterdir()) sorts them (code point order; the names are digits and dots). */
static int sm_list(Arena_T arena, const char *dir, const char ***out, size_t *n_out)
{
    size_t cap = 1024, n = 0;
    const char **names = ARENA_ALLOC(arena, cap * sizeof *names);
    int rc = 0;
#ifdef _WIN32
    char pattern[2400];
    WIN32_FIND_DATAA fd;
    HANDLE h;
    snprintf(pattern, sizeof pattern, "%s/*", dir);
    h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[sheet_merge] cannot list %s\n", dir);
        return -1;
    }
    do {
        const char *name = fd.cFileName;
#else
    DIR *d = opendir(dir);
    struct dirent *e = NULL;
    if (!d) {
        fprintf(stderr, "[sheet_merge] cannot list %s\n", dir);
        return -1;
    }
    while ((e = readdir(d)) != NULL) {
        const char *name = e->d_name;
#endif
        size_t len = strlen(name);
        char *copy = NULL;
        if (name[0] == '.') continue;
        if (n == cap) {
            const char **grown = ARENA_ALLOC(arena, 2 * cap * sizeof *grown);
            memcpy(grown, names, n * sizeof *names);
            names = grown;
            cap *= 2;
        }
        copy = ARENA_ALLOC(arena, len + 1);
        memcpy(copy, name, len + 1);
        names[n++] = copy;
#ifdef _WIN32
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    }
    closedir(d);
#endif
    qsort(names, n, sizeof *names, sm_name_cmp);
    *out = names;
    *n_out = n;
    return rc;
}

/* "<a>.<cy>.<cx>" with three decimal fields, as the converter names its chunks. */
static int sm_parse_key(const char *name, size_t *cy, size_t *cx)
{
    size_t v[3] = {0, 0, 0}, k = 0, digits = 0;
    for (const char *p = name;; p++) {
        if (*p >= '0' && *p <= '9') {
            if (v[k] > (SIZE_MAX - 9) / 10) return -1;
            v[k] = v[k] * 10 + (size_t)(*p - '0');
            digits++;
        } else if ((*p == '.' || *p == '\0') && digits > 0) {
            if (*p == '\0') {
                if (k != 2) return -1;
                *cy = v[1];
                *cx = v[2];
                return 0;
            }
            if (++k > 2) return -1;
            digits = 0;
        } else {
            return -1;
        }
    }
}

static int sm_unit_cmp(const void *pa, const void *pb)
{
    const SmUnit *a = pa, *b = pb;
    if (a->cy != b->cy) return a->cy < b->cy ? -1 : 1;
    if (a->gx != b->gx) return a->gx < b->gx ? -1 : 1;
    return a->order < b->order ? -1 : a->order > b->order ? 1 : 0;
}

/* Does the part (columns [c0, c1) of every (layer, row)) of a D x C x C chunk hold a nonzero value? */
static int sm_part_any(const uint8_t *blk, size_t depth, size_t c, size_t c0, size_t c1)
{
    for (size_t r = 0; r < depth * c; r++) {
        const uint8_t *row = blk + r * c;
        for (size_t x = c0; x < c1; x++)
            if (row[x]) return 1;
    }
    return 0;
}

/* ---------------------------------------------------------------- merge */

int SheetMerge_block(const char *block_array, const char *sheet_array, size_t col0, size_t width,
                     SheetMergeStats *stats)
{
    SmArray ba, sa;
    Arena_T arena = NULL;
    const char **names = NULL;
    size_t n_names = 0, n_link = 0, n_todo = 0, n_units = 0, C = 0, bytes = 0, copied = 0, linked = 0;
    size_t written = 0, n_groups = 0;
    SmItem *todo = NULL, *links = NULL;
    signed char *link_rc = NULL;
    SmUnit *units = NULL;
    size_t *group_start = NULL;
    int failed = 0;
    if (stats) stats->written = stats->linked = 0;
    if (!block_array || !sheet_array || sm_meta(block_array, &ba) || sm_meta(sheet_array, &sa)) return -1;
    if (ba.depth != sa.depth || ba.chunk != sa.chunk || ba.height > sa.height || col0 > sa.width ||
        width > sa.width - col0 || width > ba.width) {
        fprintf(stderr, "[sheet_merge] %s (D %zu, C %zu, %zu x %zu) does not fit %s (D %zu, C %zu, %zu x %zu) at "
                        "columns [%zu, %zu)\n", block_array, ba.depth, ba.chunk, ba.height, ba.width, sheet_array,
                sa.depth, sa.chunk, sa.height, sa.width, col0, col0 + width);
        return -1;
    }
    C = ba.chunk;
    bytes = ba.depth * C * C;
    arena = Arena_new();
    if (sm_list(arena, block_array, &names, &n_names)) {
        Arena_dispose(&arena);
        return -1;
    }
    /* merge_block's classification, before anything is written: a whole sheet chunk of this block alone is a link,
     * the rest is merged column-wise */
    todo = ARENA_ALLOC(arena, (n_names + 1) * sizeof *todo);
    links = ARENA_ALLOC(arena, (n_names + 1) * sizeof *links);
    for (size_t i = 0; i < n_names && !failed; i++) {
        size_t cy = 0, bx = 0, b0 = 0, b1 = 0;
        char path[2400];
        if (sm_parse_key(names[i], &cy, &bx) || bx > SIZE_MAX / C) {
            fprintf(stderr, "[sheet_merge] %s/%s is not a chunk key 0.<cy>.<cx>\n", block_array, names[i]);
            failed = 1;
            break;
        }
        b0 = bx * C;
        b1 = b0 + C < width ? b0 + C : width;
        if (b1 <= b0) continue;                                  /* past the block's own columns */
        snprintf(path, sizeof path, "%s/0.%zu.%zu", sheet_array, cy, (col0 + b0) / C);
        if (col0 % C == 0 && b1 - b0 == C && !sm_exists(path)) {
            links[n_link].cy = cy; links[n_link].b0 = b0; links[n_link].b1 = b1; links[n_link].name = names[i];
            n_link++;
        } else {
            todo[n_todo].cy = cy; todo[n_todo].b0 = b0; todo[n_todo].b1 = b1; todo[n_todo].name = names[i];
            n_todo++;
        }
    }
    if (failed) {
        Arena_dispose(&arena);
        return -1;
    }
    link_rc = ARENA_CALLOC(arena, n_link + 1, sizeof *link_rc);
    {
        int64_t i = 0;
        const int64_t n = (int64_t)n_link;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(|:failed)
#endif
        for (i = 0; i < n; i++) {
            char src[2400], dst[2400];
            const SmItem *it = &links[i];
            int r = 0;
            snprintf(src, sizeof src, "%s/%s", block_array, it->name);
            snprintf(dst, sizeof dst, "%s/0.%zu.%zu", sheet_array, it->cy, (col0 + it->b0) / C);
            r = sm_link_or_copy(src, dst);
            link_rc[i] = (signed char)r;
            if (r < 0) failed = 1;
        }
    }
    for (size_t i = 0; i < n_link; i++) {
        if (link_rc[i] == 0) linked++;
        else if (link_rc[i] == 1) copied++;
        else if (link_rc[i] == 2) todo[n_todo++] = links[i];  /* a sheet chunk appeared there: merged instead */
    }
    if (failed) {
        Arena_dispose(&arena);
        return -1;
    }
    /* each item's parts per sheet chunk; a sheet chunk's parts in the Python's order (its todo order) */
    units = ARENA_ALLOC(arena, (2 * n_todo + 1) * sizeof *units);
    for (size_t i = 0; i < n_todo; i++) {
        const size_t g0 = col0 + todo[i].b0, g1 = col0 + todo[i].b1;
        for (size_t gx = g0 / C; gx <= (g1 - 1) / C; gx++) {
            const size_t s0 = g0 > gx * C ? g0 : gx * C, s1 = g1 < gx * C + C ? g1 : gx * C + C;
            if (s1 <= s0) continue;
            units[n_units].cy = todo[i].cy; units[n_units].gx = gx; units[n_units].order = i;
            units[n_units].s0 = s0; units[n_units].s1 = s1; units[n_units].item = &todo[i];
            n_units++;
        }
    }
    qsort(units, n_units, sizeof *units, sm_unit_cmp);
    group_start = ARENA_ALLOC(arena, (n_units + 1) * sizeof *group_start);
    for (size_t u = 0; u < n_units; u++)
        if (u == 0 || units[u].cy != units[u - 1].cy || units[u].gx != units[u - 1].gx) group_start[n_groups++] = u;
    group_start[n_groups] = n_units;
#ifdef _OPENMP
#pragma omp parallel reduction(+:written) reduction(|:failed)
#endif
    {
        uint8_t *cur = (uint8_t *)malloc(bytes), *blk = (uint8_t *)malloc(bytes);
        int64_t g = 0;
        const int64_t ng = (int64_t)n_groups;
        if (!cur || !blk) {
            fprintf(stderr, "[sheet_merge] out of memory for two %zu-byte chunks\n", bytes);
            failed = 1;
        }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (g = 0; g < ng; g++) {
            const SmUnit *first = &units[group_start[g]];
            char dst[2400], src[2400];
            int exists = 0, have = 0, dirty = 0;
            if (failed || !cur || !blk) continue;
            snprintf(dst, sizeof dst, "%s/0.%zu.%zu", sheet_array, first->cy, first->gx);
            exists = sm_exists(dst);
            for (size_t u = group_start[g]; u < group_start[g + 1]; u++) {
                const SmUnit *un = &units[u];
                const size_t g0 = col0 + un->item->b0, a = un->s0 - g0, len = un->s1 - un->s0;
                const size_t at = un->s0 - un->gx * C;
                snprintf(src, sizeof src, "%s/%s", block_array, un->item->name);
                if (sm_read(src, blk, bytes)) { failed = 1; break; }
                if (exists) {
                    if (!have && sm_read(dst, cur, bytes)) { failed = 1; break; }
                } else {
                    if (!sm_part_any(blk, ba.depth, C, a, a + len)) continue;   /* nothing to create a chunk for */
                    memset(cur, 0, bytes);
                    exists = 1;
                }
                have = 1;
                for (size_t r = 0; r < ba.depth * C; r++) memcpy(cur + r * C + at, blk + r * C + a, len);
                dirty = 1;
                written++;                                     /* merge_block writes the chunk once per part */
            }
            if (!failed && dirty && sm_write_replace(dst, cur, bytes)) failed = 1;
        }
        free(cur);
        free(blk);
    }
    if (stats) {
        stats->written = written + copied;
        stats->linked = linked;
    }
    Arena_dispose(&arena);
    return failed ? -1 : 0;
}

int SheetMerge_run_list(const char *sheet_array, const char *list_path, FILE *out)
{
    FILE *f = fopen(list_path, "rb");
    char line[4200];
    size_t n = 0;
    double t0 = ves_clock_sec();
    int rc = 0;
    if (!f) {
        fprintf(stderr, "[sheet_merge] cannot read the block list %s\n", list_path);
        return 1;
    }
    fprintf(out, "{\"blocks\": [");
    while (fgets(line, sizeof line, f)) {
        char *p = line, *end = NULL, *path = NULL;
        unsigned long long col0 = 0, width = 0;
        size_t len = strlen(line);
        SheetMergeStats st = {0, 0};
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        while (*p == ' ' || *p == '\t') p++;
        if (!*p) continue;
        col0 = strtoull(p, &end, 10);
        if (end == p || (*end != ' ' && *end != '\t')) { rc = 1; break; }
        p = end;
        width = strtoull(p, &end, 10);
        if (end == p || (*end != ' ' && *end != '\t')) { rc = 1; break; }
        path = end;
        while (*path == ' ' || *path == '\t') path++;
        if (!*path || col0 > SIZE_MAX || width > SIZE_MAX ||
            SheetMerge_block(path, sheet_array, (size_t)col0, (size_t)width, &st)) {
            rc = 1;
            break;
        }
        fprintf(out, "%s{\"written\": %zu, \"linked\": %zu}", n ? ", " : "", st.written, st.linked);
        fflush(out);
        n++;
    }
    fclose(f);
    if (rc) fprintf(stderr, "[sheet_merge] %s: block %zu failed or is not \"<col0> <width> <block_array>\"\n",
                    list_path, n);
    fprintf(out, "], \"seconds\": %.1f}\n", ves_clock_sec() - t0);
    return rc;
}

/* ---------------------------------------------------------------- selftest */

#define SM_TEST_D 3
#define SM_TEST_C 4

static int sm_write_meta(const char *dir, size_t h, size_t w)
{
    char path[1100];
    FILE *f = NULL;
    snprintf(path, sizeof path, "%s/.zarray", dir);
    if (ves_ensure_parent_dir(path)) return -1;
    f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "{\n  \"zarr_format\": 2,\n  \"shape\": [%d, %zu, %zu],\n  \"chunks\": [%d, %d, %d],\n"
               "  \"dtype\": \"|u1\",\n  \"compressor\": null,\n  \"fill_value\": 0,\n  \"order\": \"C\",\n"
               "  \"filters\": null,\n  \"dimension_separator\": \".\"\n}\n",
            SM_TEST_D, h, w, SM_TEST_D, SM_TEST_C, SM_TEST_C);
    return fclose(f);
}

/* A block of h x w columns written as the converter would, chunk by chunk; value(d, y, x) of the block's own
 * column x, or 0 for an all-zero chunk (zero_cx); chunk columns past w hold padding 0. */
static int sm_write_block(const char *dir, size_t h, size_t w, int seed, long zero_cx)
{
    uint8_t chunk[SM_TEST_D * SM_TEST_C * SM_TEST_C];
    if (sm_write_meta(dir, h, w)) return -1;
    for (size_t cy = 0; cy * SM_TEST_C < h; cy++)
        for (size_t cx = 0; cx * SM_TEST_C < w; cx++) {
            char path[1100];
            for (size_t d = 0; d < SM_TEST_D; d++)
                for (size_t y = 0; y < SM_TEST_C; y++)
                    for (size_t x = 0; x < SM_TEST_C; x++) {
                        const size_t gy = cy * SM_TEST_C + y, gx = cx * SM_TEST_C + x;
                        const int inside = gy < h && gx < w && (long)cx != zero_cx;
                        chunk[(d * SM_TEST_C + y) * SM_TEST_C + x] =
                            (uint8_t)(inside ? 1 + (seed * 37 + (int)(d * 11 + gy * 5 + gx * 3)) % 250 : 0);
                    }
            snprintf(path, sizeof path, "%s/0.%zu.%zu", dir, cy, cx);
            if (sm_write_replace(path, chunk, sizeof chunk)) return -1;
        }
    return 0;
}

/* The merged sheet value at (d, y, x), 0 for an absent chunk. */
static int sm_value(const char *dir, size_t d, size_t y, size_t x, int *v)
{
    uint8_t chunk[SM_TEST_D * SM_TEST_C * SM_TEST_C];
    char path[1100];
    snprintf(path, sizeof path, "%s/0.%zu.%zu", dir, y / SM_TEST_C, x / SM_TEST_C);
    if (!sm_exists(path)) { *v = 0; return 0; }
    if (sm_read(path, chunk, sizeof chunk)) return -1;
    *v = chunk[(d * SM_TEST_C + y % SM_TEST_C) * SM_TEST_C + x % SM_TEST_C];
    return 0;
}

int SheetMerge_selftest(void)
{
    char dir[512], sheet[700], b1[700], b2[700], b3[700], path[1100];
    SheetMergeStats s1 = {0, 0}, s2 = {0, 0}, s3 = {0, 0};
    const size_t H = 6, W = 22;
    int fails = 0, v = 0;
    if (ves_selftest_dir(dir, sizeof dir, "sheet_merge")) return 1;
    snprintf(sheet, sizeof sheet, "%s/sheet/0", dir);
    snprintf(b1, sizeof b1, "%s/b1/0", dir);
    snprintf(b2, sizeof b2, "%s/b2/0", dir);
    snprintf(b3, sizeof b3, "%s/b3/0", dir);
    /* blocks [0, 8) (aligned: two whole chunks, links), [8, 13) (aligned, a 1-column tail chunk), [13, 22)
     * (unaligned: every chunk straddles two sheet chunks; its chunk 1 is all zero) */
    if (sm_write_meta(sheet, H, W) || sm_write_block(b1, H, 8, 1, -1) || sm_write_block(b2, H, 5, 2, -1) ||
        sm_write_block(b3, H, 9, 3, 1)) {
        fprintf(stderr, "  FAIL: sheet_merge: cannot write the test arrays\n");
        return 1;
    }
    if (SheetMerge_block(b1, sheet, 0, 8, &s1) || SheetMerge_block(b2, sheet, 8, 5, &s2) ||
        SheetMerge_block(b3, sheet, 13, 9, &s3)) {
        fprintf(stderr, "  FAIL: sheet_merge: a merge failed\n");
        fails++;
    }
    /* merge_block's counts: b1 links its 2 x 2 whole chunks; b2 links its 2 whole chunks and writes its 2 tail
     * chunks; b3's chunks cx 0..2 cover sheet columns 13-16, 17-20, 21: units (cy, gx) per chunk row: cx0 -> gx3
     * (exists: b2's tail, write), gx4 (absent, nonzero: write); cx1 (all zero) -> gx4 (exists now: write), gx5
     * (absent, zero: skipped); cx2 -> gx5 (absent, nonzero: write) */
    if (s1.linked != 4 || s1.written != 0 || s2.linked != 2 || s2.written != 2 || s3.linked != 0 ||
        s3.written != 8) {
        fprintf(stderr, "  FAIL: sheet_merge: counts b1 %zu/%zu b2 %zu/%zu b3 %zu/%zu (written/linked)\n",
                s1.written, s1.linked, s2.written, s2.linked, s3.written, s3.linked);
        fails++;
    }
    for (size_t d = 0; d < SM_TEST_D && !fails; d++)
        for (size_t y = 0; y < H && !fails; y++)
            for (size_t x = 0; x < W && !fails; x++) {
                const int seed = x < 8 ? 1 : x < 13 ? 2 : 3;
                const size_t bx = x < 8 ? x : x < 13 ? x - 8 : x - 13;
                const int zero = seed == 3 && bx / SM_TEST_C == 1;
                const int want = zero ? 0 : 1 + (seed * 37 + (int)(d * 11 + y * 5 + bx * 3)) % 250;
                if (sm_value(sheet, d, y, x, &v) || v != want) {
                    fprintf(stderr, "  FAIL: sheet_merge: (%zu, %zu, %zu) = %d, want %d\n", d, y, x, v, want);
                    fails++;
                }
            }
    /* a linked chunk is the block's own file; a merged one never wrote through a link into its block */
    snprintf(path, sizeof path, "%s/0.0.0", b1);
    if (!fails && (sm_value(b1, 0, 0, 0, &v) || v != 1 + (37 + 0) % 250)) {
        fprintf(stderr, "  FAIL: sheet_merge: block b1 changed\n");
        fails++;
    }
    snprintf(path, sizeof path, "%s/0.0.5", sheet);
    if (!fails && !sm_exists(path)) {
        fprintf(stderr, "  FAIL: sheet_merge: the last chunk was not created\n");
        fails++;
    }
    /* malformed: a chunk key that is not 0.<cy>.<cx>, and a block wider than the sheet */
    snprintf(path, sizeof path, "%s/0.0.x", b2);
    if (!fails) {
        FILE *f = fopen(path, "wb");
        if (f) fclose(f);
        if (SheetMerge_block(b2, sheet, 8, 5, &s2) == 0) {
            fprintf(stderr, "  FAIL: sheet_merge: accepted a bad chunk key\n");
            fails++;
        }
        remove(path);
        if (SheetMerge_block(b2, sheet, 20, 5, &s2) == 0) {
            fprintf(stderr, "  FAIL: sheet_merge: accepted a block past the sheet\n");
            fails++;
        }
    }
    if (fails == 0) ves_selftest_clean(dir);
    fprintf(stderr, "  sheet_merge: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
