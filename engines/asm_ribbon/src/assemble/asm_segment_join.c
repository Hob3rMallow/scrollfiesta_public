#include "asm_segment_join.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/arena.h"
#include "../common/mesh_bin.h"
#include "../common/mesh_pile.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"
#include "asm_field.h"
#include "asm_store.h"
#include "asm_types.h"

/* ============================================================================
 * asm_segment_join.c -- cross-segment assembly (see asm_segment_join.h; 2026-11-05, vesuvius-c-4c).
 *
 * Verified premise (0358 C4, its bottom-up and grow-join exports, output/cross_segment_assembly_20261105/key_*.py): every
 * vertex of stage6_repaired carries its pile cube and its index in that cube's final mesh, and lands bit-exactly on that
 * mesh vertex; the grow-join drops its grown and filled charts from this export; a key repeats only along cuts, in two or
 * three charts at the same 3-D point. Two independent meshings of one cube differ (F0 box edges, the decoupler's clipped
 * halos), so segments must read the same mesh files for their shared rows; the join re-checks that per vertex.
 * ==========================================================================*/

#if ASM_SEGJOIN_SHARED_ROWS < 1 || ASM_SEGJOIN_SHARED_ROWS > 4
#error "ASM_SEGJOIN_SHARED_ROWS must be 1..4: the band header holds four rows"
#endif

#define ASJ_MAX_ROWS 4
#define ASJ_BLOCK ((size_t)1 << 20)          /* vertices per streamed block of an assembly export */
#define ASJ_MAX_SEGMENTS 64                  /* a component's segments are a 64-bit mask */

enum { ASJ_LOWER = 0, ASJ_UPPER = 1 };
enum { ASJ_JOINED = 0, ASJ_TOO_FEW, ASJ_DEGENERATE, ASJ_RMS, ASJ_P95, ASJ_STRAINED, ASJ_VERDICTS };
static const char *const asj_verdict_name[ASJ_VERDICTS] = {"joined", "too_few_matches", "degenerate", "rms", "p95", "strained"};
#define ASJ_JOINS(v) ((v) == ASJ_JOINED || (v) == ASJ_STRAINED)
static const char *const asj_band_file[2] = {"band_lower.bin", "band_upper.bin"};

/* ---- records ---------------------------------------------------------------------------------------------------- */

typedef struct AsjVertex {          /* the band file's record */
    int32_t oz, oy, ox, vid;        /* the key: the cube's origin (vox) and the vertex's index in that cube's final mesh */
    int32_t chart, piece, parity;   /* the segment's chart, its protected region (region_pack.csv), +1 / -1 (mirrored) */
    float   xyz[3];                 /* world (z, y, x): bit-identical in every segment that reads the same mesh file */
    double  uv[2];                  /* the segment's final sheet coordinates */
} AsjVertex;
typedef char asj_vertex_record_is_56_bytes[sizeof(AsjVertex) == 56 ? 1 : -1];

typedef struct AsjBandHeader {      /* ahead of a band's records */
    char     magic[8];              /* "ASJBAND1" */
    uint32_t version, side;         /* 1; ASJ_LOWER or ASJ_UPPER */
    uint32_t n_rows;                /* the band's rows: ASM_SEGJOIN_SHARED_ROWS, or fewer in a shorter segment */
    int32_t  row_z[ASJ_MAX_ROWS];   /* their cube z origins, ascending; unused entries INT32_MIN */
    int32_t  segment_z[2];          /* the segment pile's lowest and highest cube z origins */
    int32_t  reserved;
    double   cube_size;
    uint64_t n;                     /* records */
} AsjBandHeader;
typedef char asj_band_header_is_64_bytes[sizeof(AsjBandHeader) == 64 ? 1 : -1];

typedef struct AsjCube { int32_t oz, oy, ox, pile; } AsjCube;

/* A matched vertex pair across a boundary. */
typedef struct AsjMatch {
    int32_t  pa, pb;                /* the piece in the lower segment, in the upper segment */
    int32_t  parity;                /* relative: +1 the sheets relate by a rotation, -1 by a reflection */
    int32_t  row;                   /* the key's row in the band */
    int32_t  cut;                   /* 1: the key is held by two pieces of one segment (it lies on that segment's cut) */
    int32_t  reserved;
    uint64_t order;                 /* merge (key) order: the fit's summation order */
    double   a[2], b[2];            /* the vertex's sheet point in the lower segment and in the upper segment */
} AsjMatch;

/* A piece pair's rigid fit, b = M a + t, M = [m0 m1; m2 m3] orthogonal with det = parity. */
typedef struct AsjFit {
    size_t  n;                      /* matches of the fitted parity */
    size_t  interior;               /* of them, held by one piece on each side (off every cut line) */
    int32_t parity;
    double  m[4], t[2];
    double  rms, p95, max, extent;  /* residuals, vox; extent = sqrt(12 lambda_min) of the lower side's points */
    double  rms_row[ASJ_MAX_ROWS];
    size_t  n_row[ASJ_MAX_ROWS];
    double  abar[2], bbar[2], q, k[4];   /* centred sufficient statistics: q = sum |a-abar|^2 + |b-bbar|^2,
                                          * k[2i+j] = sum (b-bbar)_i (a-abar)_j: the RMS of any rigid motion */
} AsjFit;

typedef struct AsjEdge {
    int32_t boundary, seg_a, piece_a, seg_b, piece_b;
    size_t  matches, parity_conflicts;
    int     verdict, tree, tear;
    double  evidence, composed_rms;
    AsjFit  fit;
} AsjEdge;

/* ---- small helpers ---------------------------------------------------------------------------------------------- */

static int asj_seek(FILE *fp, uint64_t offset)
{
#ifdef _WIN32
    return _fseeki64(fp, (long long)offset, SEEK_SET) ? -1 : 0;
#else
    return fseeko(fp, (off_t)offset, SEEK_SET) ? -1 : 0;
#endif
}

static int asj_file_bytes(const char *path, uint64_t *bytes)
{
    FILE *fp = fopen(path, "rb");
    int rc = -1;
    if (!fp) return -1;
#ifdef _WIN32
    if (!_fseeki64(fp, 0, SEEK_END)) { long long n = _ftelli64(fp); if (n >= 0) { *bytes = (uint64_t)n; rc = 0; } }
#else
    if (!fseeko(fp, 0, SEEK_END)) { off_t n = ftello(fp); if (n >= 0) { *bytes = (uint64_t)n; rc = 0; } }
#endif
    fclose(fp);
    return rc;
}

static int asj_publish(const char *tmp, const char *path)
{
    remove(path);
    return rename(tmp, path) ? -1 : 0;
}

static void asj_json_string(FILE *fp, const char *s)
{
    fputc('"', fp);
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') { fputc('\\', fp); fputc((int)ch, fp); }
        else if (ch < 0x20) fprintf(fp, "\\u%04x", (unsigned)ch);
        else fputc((int)ch, fp);
    }
    fputc('"', fp);
}

static int asj_key_cmp(const AsjVertex *a, const AsjVertex *b)
{
    if (a->oz != b->oz) return a->oz < b->oz ? -1 : 1;
    if (a->oy != b->oy) return a->oy < b->oy ? -1 : 1;
    if (a->ox != b->ox) return a->ox < b->ox ? -1 : 1;
    if (a->vid != b->vid) return a->vid < b->vid ? -1 : 1;
    return 0;
}

static int asj_same_cube(const AsjVertex *a, const AsjVertex *b)
{
    return a->oz == b->oz && a->oy == b->oy && a->ox == b->ox;
}

static int asj_vertex_order(const void *pa, const void *pb)
{
    const AsjVertex *a = pa, *b = pb;
    int c = asj_key_cmp(a, b);
    if (c) return c;
    return (a->chart > b->chart) - (a->chart < b->chart);
}

static int asj_cube_order(const void *pa, const void *pb)
{
    const AsjCube *a = pa, *b = pb;
    if (a->oz != b->oz) return a->oz < b->oz ? -1 : 1;
    if (a->oy != b->oy) return a->oy < b->oy ? -1 : 1;
    if (a->ox != b->ox) return a->ox < b->ox ? -1 : 1;
    return 0;
}

static int asj_int_order(const void *pa, const void *pb)
{
    int32_t a = *(const int32_t *)pa, b = *(const int32_t *)pb;
    return (a > b) - (a < b);
}

static int asj_double_order(const void *pa, const void *pb)
{
    double a = *(const double *)pa, b = *(const double *)pb;
    return (a > b) - (a < b);
}

static int asj_match_order(const void *pa, const void *pb)
{
    const AsjMatch *a = pa, *b = pb;
    if (a->pa != b->pa) return a->pa < b->pa ? -1 : 1;
    if (a->pb != b->pb) return a->pb < b->pb ? -1 : 1;
    return (a->order > b->order) - (a->order < b->order);
}

/* ---- the fit ---------------------------------------------------------------------------------------------------- */

/* The rigid motion b = M a + t (M a rotation, or a rotation after the reflection v -> -v when parity is -1) of the
 * matches of that parity, in closed form (2-D Procrustes), summed in the matches' order; their residuals and the
 * centred sufficient statistics. scratch holds n doubles. */
static void asj_fit(const AsjMatch *m, size_t n, int32_t parity, uint32_t n_rows, double *scratch, AsjFit *f)
{
    memset(f, 0, sizeof *f);
    f->parity = parity;
    double sa0 = 0.0, sa1 = 0.0, sb0 = 0.0, sb1 = 0.0;
    size_t used = 0;
    for (size_t k = 0; k < n; k++) if (m[k].parity == parity) {
        sa0 += m[k].a[0]; sa1 += m[k].a[1]; sb0 += m[k].b[0]; sb1 += m[k].b[1]; used++;
        if (!m[k].cut) f->interior++;
    }
    f->n = used;
    f->m[0] = 1.0; f->m[3] = (double)parity;
    if (!used) return;
    double inv = 1.0 / (double)used, p = (double)parity;
    double a0 = sa0 * inv, a1 = sa1 * inv, b0 = sb0 * inv, b1 = sb1 * inv;
    double sc = 0.0, ss = 0.0, c00 = 0.0, c01 = 0.0, c11 = 0.0, q = 0.0, k00 = 0.0, k01 = 0.0, k10 = 0.0, k11 = 0.0;
    for (size_t k = 0; k < n; k++) if (m[k].parity == parity) {
        double da0 = m[k].a[0] - a0, da1 = m[k].a[1] - a1, db0 = m[k].b[0] - b0, db1 = m[k].b[1] - b1;
        double x0 = da0, x1 = p * da1;
        sc += x0 * db0 + x1 * db1;
        ss += x0 * db1 - x1 * db0;
        c00 += da0 * da0; c01 += da0 * da1; c11 += da1 * da1;
        q += da0 * da0 + da1 * da1 + db0 * db0 + db1 * db1;
        k00 += db0 * da0; k01 += db0 * da1; k10 += db1 * da0; k11 += db1 * da1;
    }
    double theta = atan2(ss, sc), c = cos(theta), s = sin(theta);
    f->m[0] = c; f->m[1] = -s * p; f->m[2] = s; f->m[3] = c * p;
    f->t[0] = b0 - (f->m[0] * a0 + f->m[1] * a1);
    f->t[1] = b1 - (f->m[2] * a0 + f->m[3] * a1);
    f->abar[0] = a0; f->abar[1] = a1; f->bbar[0] = b0; f->bbar[1] = b1;
    f->q = q; f->k[0] = k00; f->k[1] = k01; f->k[2] = k10; f->k[3] = k11;
    double sum = 0.0, row_sum[ASJ_MAX_ROWS] = {0.0, 0.0, 0.0, 0.0};
    size_t r = 0;
    for (size_t k = 0; k < n; k++) if (m[k].parity == parity) {
        double da0 = m[k].a[0] - a0, da1 = m[k].a[1] - a1, db0 = m[k].b[0] - b0, db1 = m[k].b[1] - b1;
        double e0 = f->m[0] * da0 + f->m[1] * da1 - db0, e1 = f->m[2] * da0 + f->m[3] * da1 - db1;
        double e2 = e0 * e0 + e1 * e1, e = sqrt(e2);
        scratch[r++] = e;
        sum += e2;
        if (e > f->max) f->max = e;
        if (m[k].row >= 0 && (uint32_t)m[k].row < n_rows && m[k].row < ASJ_MAX_ROWS) {
            row_sum[m[k].row] += e2; f->n_row[m[k].row]++;
        }
    }
    f->rms = sqrt(sum * inv);
    for (int k = 0; k < ASJ_MAX_ROWS; k++) f->rms_row[k] = f->n_row[k] ? sqrt(row_sum[k] / (double)f->n_row[k]) : 0.0;
    qsort(scratch, used, sizeof *scratch, asj_double_order);
    size_t at = (size_t)ceil(0.95 * (double)used);
    f->p95 = scratch[(at ? at : 1) - 1];
    double tr = (c00 + c11) * inv, det = (c00 * c11 - c01 * c01) * inv * inv, half = 0.5 * tr;
    double lambda = half - sqrt(fmax(half * half - det, 0.0));
    f->extent = sqrt(12.0 * fmax(lambda, 0.0));
}

/* The RMS over a fit's matches of another rigid motion (M, t), from the sufficient statistics. */
static double asj_rms_under(const AsjFit *f, const double m[4], const double t[2])
{
    if (!f->n) return 0.0;
    double n = (double)f->n;
    double d0 = m[0] * f->abar[0] + m[1] * f->abar[1] + t[0] - f->bbar[0];
    double d1 = m[2] * f->abar[0] + m[3] * f->abar[1] + t[1] - f->bbar[1];
    double cross = m[0] * f->k[0] + m[1] * f->k[1] + m[2] * f->k[2] + m[3] * f->k[3];
    double sum = f->q - 2.0 * cross + n * (d0 * d0 + d1 * d1);
    return sqrt(sum > 0.0 ? sum / n : 0.0);
}

static int asj_verdict(const AsjFit *f)
{
    if (f->n < (size_t)ASM_SEGJOIN_MIN_MATCHES) return ASJ_TOO_FEW;
    if (f->interior < (size_t)ASM_SEGJOIN_MIN_MATCHES || !(f->extent >= ASM_SEGJOIN_MIN_EXTENT_VOX)) return ASJ_DEGENERATE;
    if (!(f->rms <= ASM_SEAM_TOLERANCE_VOX)) return ASM_SEGJOIN_JOIN_STRAINED ? ASJ_STRAINED : ASJ_RMS;
    if (!(f->p95 <= ASM_SEGJOIN_P95_FACTOR * ASM_SEAM_TOLERANCE_VOX)) return ASM_SEGJOIN_JOIN_STRAINED ? ASJ_STRAINED : ASJ_P95;
    return ASJ_JOINED;
}

/* ---- the export ------------------------------------------------------------------------------------------------- */

typedef struct AsjBand { AsjVertex *v; size_t n, cap; } AsjBand;

static int asj_band_push(AsjBand *b, const AsjVertex *x)
{
    if (b->n == b->cap) {
        size_t cap = b->cap ? 2 * b->cap : (size_t)1 << 16;
        AsjVertex *v = realloc(b->v, cap * sizeof *v);
        if (!v) return -1;
        b->v = v;
        b->cap = cap;
    }
    b->v[b->n++] = *x;
    return 0;
}

typedef struct AsjPieceStat {
    uint64_t vertices, band[2];
    uint32_t charts;
    int32_t  z_lo, z_hi;
    double   box[4];                /* u min, u max, v min, v max */
} AsjPieceStat;

typedef struct AsjCertify {
    size_t cubes, certified, uncertified_cubes, uncertified, mismatched;
    char   first_bad[24];
} AsjCertify;

typedef struct AsjExportStats {
    size_t        vertices, unlabelled, unlabelled_band, pieces, charts, pile_cubes, rows;
    size_t        refined, refined_band;   /* (lqa26) vertices with no cube-mesh vertex (source -1), their band memberships */
    AsjBandHeader band[2];
    AsjCertify    certify[2];
} AsjExportStats;

/* chart -> protected_region from region_pack.csv (its first two columns); -1 for a chart without a row */
static int asj_read_regions(Arena_T arena, const char *path, int32_t **lut_out, size_t *n_out)
{
    FILE *fp = fopen(path, "rb");
    char line[4096];
    size_t n = 0, rows = 0;
    int rc = -1;
    int32_t *lut = NULL;
    if (!fp) return -1;
    if (!fgets(line, sizeof line, fp) || strncmp(line, "chart,", 6)) goto done;
    while (fgets(line, sizeof line, fp)) {
        char *end = NULL;
        long long c = strtoll(line, &end, 10);
        if (end == line || *end != ',' || c < 0 || c >= INT32_MAX) goto done;
        if ((size_t)c + 1 > n) n = (size_t)c + 1;
        rows++;
    }
    if (!rows) goto done;
    lut = ARENA_ALLOC(arena, n * sizeof *lut);
    for (size_t i = 0; i < n; i++) lut[i] = -1;
    if (fseek(fp, 0, SEEK_SET) || !fgets(line, sizeof line, fp)) goto done;
    while (fgets(line, sizeof line, fp)) {
        char *end = NULL;
        long long c = strtoll(line, &end, 10);
        long long r = strtoll(end + 1, &end, 10);
        if (r < 0 || r >= INT32_MAX || (*end != ',' && *end != '\n' && *end != '\r' && *end != 0)) goto done;
        if (lut[c] != -1) goto done;                                   /* a chart in two rows */
        lut[c] = (int32_t)r;
    }
    *lut_out = lut;
    *n_out = n;
    rc = 0;
done:
    fclose(fp);
    return rc;
}

/* Every band vertex against its cube's final mesh file: the vertex at its index must be the same 3-D point, bit for
 * bit. A pile path this machine cannot read leaves its cube uncertified (counted); a different point is an error. */
static int asj_certify(Arena_T arena, const AsjVertex *v, size_t n, const MeshPileEntry *pile, const AsjCube *cubes,
                       size_t n_cubes, AsjCertify *out)
{
    memset(out, 0, sizeof *out);
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && asj_same_cube(v + j, v + i)) j++;
        out->cubes++;
        AsjCube key = {v[i].oz, v[i].oy, v[i].ox, 0};
        const AsjCube *hit = bsearch(&key, cubes, n_cubes, sizeof *cubes, asj_cube_order);
        char path[MESH_PILE_MAX_PATH + 16];
        MeshBinHeader h;
        memset(&h, 0, sizeof h);
        int readable = hit && !MeshBin_companion_path(pile[hit->pile].path, path, sizeof path) && !MeshBin_header(path, &h);
        if (readable) {
            Arena_Mark mark = Arena_save(arena);
            float *xyz = ARENA_ALLOC(arena, (size_t)h.nv * 3 * sizeof *xyz);
            FILE *fp = fopen(path, "rb");
            readable = fp && !asj_seek(fp, h.vertices_offset) && fread(xyz, 3 * sizeof *xyz, (size_t)h.nv, fp) == (size_t)h.nv;
            if (fp) fclose(fp);
            if (readable) {
                for (size_t k = i; k < j; k++) {
                    if (v[k].vid >= 0 && (uint64_t)v[k].vid < h.nv &&
                        !memcmp(v[k].xyz, xyz + 3 * (size_t)v[k].vid, sizeof v[k].xyz)) out->certified++;
                    else {
                        if (!out->mismatched) snprintf(out->first_bad, sizeof out->first_bad, "%s", pile[hit->pile].cube_id);
                        out->mismatched++;
                    }
                }
            }
            Arena_restore(arena, mark);
        }
        if (!readable) { out->uncertified_cubes++; out->uncertified += j - i; }
        i = j;
    }
    return out->mismatched ? -1 : 0;
}

static int asj_write_band(const char *dir, const AsjBandHeader *h, const AsjVertex *v)
{
    char path[2048], tmp[2100];
    snprintf(path, sizeof path, "%s/%s", dir, asj_band_file[h->side]);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    int ok = fwrite(h, sizeof *h, 1, fp) == 1;
    if (ok && h->n) ok = fwrite(v, sizeof *v, (size_t)h->n, fp) == (size_t)h->n;
    if (fclose(fp)) ok = 0;
    if (!ok) { remove(tmp); return -1; }
    return asj_publish(tmp, path);
}

static int asj_read_header(const char *path, AsjBandHeader *h)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    int ok = fread(h, sizeof *h, 1, fp) == 1 && !memcmp(h->magic, "ASJBAND1", 8) && h->version == 1 && h->side <= 1 &&
             h->n_rows >= 1 && h->n_rows <= ASJ_MAX_ROWS;
    uint64_t bytes = 0;
    fclose(fp);
    if (ok) ok = !asj_file_bytes(path, &bytes) && bytes == sizeof *h + h->n * sizeof(AsjVertex);
    return ok ? 0 : -1;
}

/* A band's records (malloc'd; NULL when empty). */
static int asj_read_band(const char *path, AsjBandHeader *h, AsjVertex **out)
{
    *out = NULL;
    if (asj_read_header(path, h)) return -1;
    if (!h->n) return 0;
    if (h->n > SIZE_MAX / sizeof(AsjVertex)) return -1;
    AsjVertex *v = malloc((size_t)h->n * sizeof *v);
    FILE *fp = fopen(path, "rb");
    int ok = v && fp && !asj_seek(fp, sizeof *h) && fread(v, sizeof *v, (size_t)h->n, fp) == (size_t)h->n;
    if (fp) fclose(fp);
    for (size_t k = 1; ok && k < (size_t)h->n; k++) if (asj_vertex_order(v + k - 1, v + k) >= 0) ok = 0;   /* sorted, no repeats */
    if (!ok) { free(v); return -1; }
    *out = v;
    return 0;
}

static int asj_export(const char *assembly_dir, const char *checkpoint, const char *out_dir, AsjExportStats *st)
{
    double started = ves_clock_sec();
    Arena_T arena = Arena_new();
    int rc = -1;
    FILE *fp[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    AsjBand band[2] = {{NULL, 0, 0}, {NULL, 0, 0}};
    char path[2048];
    MeshPileEntry *pile = NULL;
    size_t n_cubes = 0, n_lut = 0;
    double cube_size = 0.0;
    int32_t *lut = NULL;
    memset(st, 0, sizeof *st);
    if (AsmStore_read_pile(checkpoint, arena, &pile, &n_cubes, &cube_size)) {
        fprintf(stderr, "[segment export] cannot read the pile of %s\n", checkpoint);
        goto done;
    }
    st->pile_cubes = n_cubes;
    /* the pile's cubes in (z, y, x) order and its rows; the bands are its lowest and highest rows */
    AsjCube *cubes = ARENA_ALLOC(arena, n_cubes * sizeof *cubes);
    int32_t *rows = ARENA_ALLOC(arena, n_cubes * sizeof *rows);
    for (size_t c = 0; c < n_cubes; c++) {
        if (!pile[c].has_id) { fprintf(stderr, "[segment export] pile entry %zu has no cube id\n", c); goto done; }
        cubes[c].oz = pile[c].oz; cubes[c].oy = pile[c].oy; cubes[c].ox = pile[c].ox; cubes[c].pile = (int32_t)c;
        rows[c] = pile[c].oz;
    }
    qsort(cubes, n_cubes, sizeof *cubes, asj_cube_order);
    for (size_t c = 1; c < n_cubes; c++) if (!asj_cube_order(cubes + c - 1, cubes + c)) {
        fprintf(stderr, "[segment export] the pile holds cube %s twice\n", pile[cubes[c].pile].cube_id);
        goto done;
    }
    qsort(rows, n_cubes, sizeof *rows, asj_int_order);
    size_t n_rows = 0;
    for (size_t c = 0; c < n_cubes; c++) if (!n_rows || rows[n_rows - 1] != rows[c]) rows[n_rows++] = rows[c];
    st->rows = n_rows;
    size_t take = n_rows < (size_t)ASM_SEGJOIN_SHARED_ROWS ? n_rows : (size_t)ASM_SEGJOIN_SHARED_ROWS;
    for (int side = 0; side < 2; side++) {
        AsjBandHeader *h = st->band + side;
        memcpy(h->magic, "ASJBAND1", 8);
        h->version = 1; h->side = (uint32_t)side; h->n_rows = (uint32_t)take;
        for (int r = 0; r < ASJ_MAX_ROWS; r++) h->row_z[r] = INT32_MIN;
        for (size_t r = 0; r < take; r++) h->row_z[r] = rows[side == ASJ_LOWER ? r : n_rows - take + r];
        h->segment_z[0] = rows[0]; h->segment_z[1] = rows[n_rows - 1];
        h->cube_size = cube_size;
    }
    uint8_t *in_band = ARENA_CALLOC(arena, n_cubes, 1);
    for (size_t c = 0; c < n_cubes; c++) for (int side = 0; side < 2; side++)
        for (size_t r = 0; r < take; r++) if (pile[c].oz == st->band[side].row_z[r]) in_band[c] = (uint8_t)(in_band[c] | (1u << side));
    snprintf(path, sizeof path, "%s/region_pack.csv", assembly_dir);
    if (asj_read_regions(arena, path, &lut, &n_lut)) { fprintf(stderr, "[segment export] cannot read %s\n", path); goto done; }
    st->charts = n_lut;
    int32_t n_pieces = 0;
    for (size_t c = 0; c < n_lut; c++) if (lut[c] + 1 > n_pieces) n_pieces = lut[c] + 1;
    st->pieces = (size_t)n_pieces;
    AsjPieceStat *ps = ARENA_CALLOC(arena, (size_t)n_pieces + 1, sizeof *ps);
    for (int32_t p = 0; p < n_pieces; p++) {
        ps[p].z_lo = INT32_MAX; ps[p].z_hi = INT32_MIN;
        ps[p].box[0] = ps[p].box[2] = INFINITY; ps[p].box[1] = ps[p].box[3] = -INFINITY;
    }
    for (size_t c = 0; c < n_lut; c++) if (lut[c] >= 0) ps[lut[c]].charts++;
    /* the assembly export, streamed */
    MeshBinHeader mh;
    memset(&mh, 0, sizeof mh);
    snprintf(path, sizeof path, "%s/stage6_repaired.vmesh", assembly_dir);
    if (MeshBin_header(path, &mh) || !(mh.flags & MESH_BIN_HAS_UV) || !(mh.flags & MESH_BIN_UV_F64) || !mh.nv) {
        fprintf(stderr, "[segment export] %s is not a complete float64-UV mesh\n", path);
        goto done;
    }
    st->vertices = (size_t)mh.nv;
    fp[0] = fopen(path, "rb"); fp[1] = fopen(path, "rb");
    if (!fp[0] || !fp[1] || asj_seek(fp[0], mh.vertices_offset) || asj_seek(fp[1], mh.uv_offset)) goto done;
    {
        const char *names[4] = {"chart", "cube", "source_vertex", "parity"};
        for (int k = 0; k < 4; k++) {
            uint64_t bytes = 0;
            snprintf(path, sizeof path, "%s/stage6_repaired_%s.i32", assembly_dir, names[k]);
            if (asj_file_bytes(path, &bytes) || bytes != 4 * mh.nv || !(fp[2 + k] = fopen(path, "rb"))) {
                fprintf(stderr, "[segment export] %s is missing or not one int32 per vertex\n", path);
                goto done;
            }
        }
    }
    {
        float *xyz = ARENA_ALLOC(arena, 3 * ASJ_BLOCK * sizeof *xyz);
        double *uv = ARENA_ALLOC(arena, 2 * ASJ_BLOCK * sizeof *uv);
        int32_t *chart = ARENA_ALLOC(arena, ASJ_BLOCK * sizeof *chart), *cube = ARENA_ALLOC(arena, ASJ_BLOCK * sizeof *cube);
        int32_t *vid = ARENA_ALLOC(arena, ASJ_BLOCK * sizeof *vid), *parity = ARENA_ALLOC(arena, ASJ_BLOCK * sizeof *parity);
        double said = started;
        for (size_t start = 0; start < st->vertices;) {
            size_t take_v = st->vertices - start < ASJ_BLOCK ? st->vertices - start : ASJ_BLOCK;
            if (fread(xyz, 3 * sizeof *xyz, take_v, fp[0]) != take_v || fread(uv, 2 * sizeof *uv, take_v, fp[1]) != take_v ||
                fread(chart, sizeof *chart, take_v, fp[2]) != take_v || fread(cube, sizeof *cube, take_v, fp[3]) != take_v ||
                fread(vid, sizeof *vid, take_v, fp[4]) != take_v || fread(parity, sizeof *parity, take_v, fp[5]) != take_v) {
                fprintf(stderr, "[segment export] short read of the assembly export at vertex %zu\n", start);
                goto done;
            }
            for (size_t k = 0; k < take_v; k++) {
                int32_t c = cube[k], ch = chart[k];
                if (c < 0 || (size_t)c >= n_cubes || (parity[k] != 1 && parity[k] != -1) || vid[k] < -1) {
                    fprintf(stderr, "[segment export] vertex %zu: pile index %d, parity %d, source vertex %d out of range\n",
                            start + k, c, parity[k], vid[k]);
                    goto done;
                }
                int32_t piece = ch >= 0 && (size_t)ch < n_lut ? lut[ch] : -1;
                if (piece < 0) { st->unlabelled++; if (in_band[c]) st->unlabelled_band++; continue; }
                AsjPieceStat *s = ps + piece;
                double u = uv[2 * k], w = uv[2 * k + 1];
                s->vertices++;
                if (u < s->box[0]) s->box[0] = u;
                if (u > s->box[1]) s->box[1] = u;
                if (w < s->box[2]) s->box[2] = w;
                if (w > s->box[3]) s->box[3] = w;
                if (pile[c].oz < s->z_lo) s->z_lo = pile[c].oz;
                if (pile[c].oz > s->z_hi) s->z_hi = pile[c].oz;
                /* (2026-11-19, lqa26) a vertex exact refinement added (lqa10) has no cube-mesh vertex: its source vertex is -1.
                 * It belongs to its piece's layout (counted above) but has no key, so it stays out of the bands -- counted,
                 * not refused; its chart's original vertices keep their keys and certification. */
                if (vid[k] == -1) {
                    st->refined++;
                    st->refined_band += (size_t)((in_band[c] & 1u) != 0) + (size_t)((in_band[c] & 2u) != 0);
                    continue;
                }
                if (!in_band[c]) continue;
                AsjVertex x;
                x.oz = pile[c].oz; x.oy = pile[c].oy; x.ox = pile[c].ox; x.vid = vid[k];
                x.chart = ch; x.piece = piece; x.parity = parity[k];
                memcpy(x.xyz, xyz + 3 * k, sizeof x.xyz);
                x.uv[0] = u; x.uv[1] = w;
                for (int side = 0; side < 2; side++) if (in_band[c] & (1u << side)) {
                    if (asj_band_push(band + side, &x)) { fprintf(stderr, "[segment export] out of memory\n"); goto done; }
                    s->band[side]++;
                }
            }
            start += take_v;
            double now = ves_clock_sec();
            if (now - said >= 10.0) {
                fprintf(stderr, "[segment export] %zu / %zu vertices read, bands %zu + %zu, %.1f s\n", start, st->vertices,
                        band[0].n, band[1].n, now - started);
                said = now;
            }
        }
    }
    for (int side = 0; side < 2; side++) {
        if (band[side].n > 1) qsort(band[side].v, band[side].n, sizeof *band[side].v, asj_vertex_order);
        for (size_t k = 1; k < band[side].n; k++) if (!asj_vertex_order(band[side].v + k - 1, band[side].v + k)) {
            fprintf(stderr, "[segment export] chart %d holds the vertex (%d, %d, %d) #%d twice\n", band[side].v[k].chart,
                    band[side].v[k].oz, band[side].v[k].oy, band[side].v[k].ox, band[side].v[k].vid);
            goto done;
        }
        st->band[side].n = band[side].n;
        if (asj_certify(arena, band[side].v, band[side].n, pile, cubes, n_cubes, st->certify + side)) {
            fprintf(stderr, "[segment export] REFUSED: %zu %s-band vertices differ from their cube mesh files (first in "
                            "cube %s): the export does not match the meshes its pile names\n", st->certify[side].mismatched,
                    side ? "upper" : "lower", st->certify[side].first_bad);
            goto done;
        }
    }
    ves_mkdir(out_dir);
    for (int side = 0; side < 2; side++) if (asj_write_band(out_dir, st->band + side, band[side].v)) goto done;
    {
        char tmp[2100];
        snprintf(path, sizeof path, "%s/pieces.csv", out_dir);
        snprintf(tmp, sizeof tmp, "%s.tmp", path);
        FILE *out = fopen(tmp, "wb");
        if (!out) goto done;
        int ok = fputs("piece,charts,vertices,lower_band_vertices,upper_band_vertices,u_min,u_max,v_min,v_max,z_lo,z_hi\n",
                       out) >= 0;
        for (int32_t p = 0; p < n_pieces && ok; p++) {
            const AsjPieceStat *s = ps + p;
            if (s->vertices)
                ok = fprintf(out, "%d,%u,%llu,%llu,%llu,%.17g,%.17g,%.17g,%.17g,%d,%d\n", p, s->charts,
                             (unsigned long long)s->vertices, (unsigned long long)s->band[0], (unsigned long long)s->band[1],
                             s->box[0], s->box[1], s->box[2], s->box[3], s->z_lo, s->z_hi) >= 0;
            else ok = fprintf(out, "%d,%u,0,0,0,0,0,0,0,0,0\n", p, s->charts) >= 0;
        }
        if (fclose(out)) ok = 0;
        if (!ok || asj_publish(tmp, path)) goto done;
        snprintf(path, sizeof path, "%s/segment_export.json", out_dir);
        snprintf(tmp, sizeof tmp, "%s.tmp", path);
        if (!(out = fopen(tmp, "wb"))) goto done;
        fputs("{\"schema\":\"asm-segment-export-v1\",\"assembly_dir\":", out);
        asj_json_string(out, assembly_dir);
        fputs(",\"checkpoint\":", out);
        asj_json_string(out, checkpoint);
        fprintf(out, ",\"pile_cubes\":%zu,\"cube_size\":%.17g,\"rows\":%zu,\"segment_z\":[%d,%d],\"vertices\":%zu,"
                     "\"unlabelled_vertices\":%zu,\"unlabelled_band_vertices\":%zu,\"refined_vertices\":%zu,"
                     "\"refined_band_memberships\":%zu,\"charts\":%zu,\"pieces\":%zu,"
                     "\"shared_rows\":%d,\"bands\":[", n_cubes, cube_size, n_rows, st->band[0].segment_z[0],
                st->band[0].segment_z[1], st->vertices, st->unlabelled, st->unlabelled_band, st->refined, st->refined_band,
                st->charts, st->pieces, (int)ASM_SEGJOIN_SHARED_ROWS);
        for (int side = 0; side < 2; side++) {
            const AsjBandHeader *h = st->band + side;
            const AsjCertify *cf = st->certify + side;
            fprintf(out, "%s{\"side\":\"%s\",\"rows\":[", side ? "," : "", side ? "upper" : "lower");
            for (uint32_t r = 0; r < h->n_rows; r++) fprintf(out, "%s%d", r ? "," : "", h->row_z[r]);
            fprintf(out, "],\"vertices\":%llu,\"cubes\":%zu,\"certified_vertices\":%zu,\"uncertified_cubes\":%zu,"
                         "\"uncertified_vertices\":%zu}", (unsigned long long)h->n, cf->cubes, cf->certified,
                    cf->uncertified_cubes, cf->uncertified);
        }
        ok = fprintf(out, "],\"seconds\":%.3f}\n", ves_clock_sec() - started) >= 0;
        if (fclose(out)) ok = 0;
        if (!ok || asj_publish(tmp, path)) goto done;
    }
    fprintf(stderr, "[segment export] %s: rows z %d..%d (%zu), %zu vertices (%zu without a piece, %zu refined: no cube-mesh "
                    "vertex, not keyed), %zu pieces; bands "
                    "%llu + %llu vertices, certified %zu + %zu (%zu + %zu cubes unreadable); %.1f s\n", out_dir,
            st->band[0].segment_z[0], st->band[0].segment_z[1], n_rows, st->vertices, st->unlabelled, st->refined, st->pieces,
            (unsigned long long)st->band[0].n, (unsigned long long)st->band[1].n, st->certify[0].certified,
            st->certify[1].certified, st->certify[0].uncertified_cubes, st->certify[1].uncertified_cubes,
            ves_clock_sec() - started);
    rc = 0;
done:
    for (int k = 0; k < 6; k++) if (fp[k]) fclose(fp[k]);
    free(band[0].v);
    free(band[1].v);
    Arena_dispose(&arena);
    return rc;
}

int AsmSegJoin_export_case(const char *assembly_dir, const char *checkpoint, const char *out_dir)
{
    AsjExportStats st;
    if (!assembly_dir || !checkpoint || !out_dir) return -1;
    return asj_export(assembly_dir, checkpoint, out_dir, &st);
}

/* ---- the join --------------------------------------------------------------------------------------------------- */

typedef struct AsjSegment {
    const char    *dir;
    AsjBandHeader  band[2];
    size_t         n_pieces, node0;
    uint64_t      *piece_vertices;
} AsjSegment;

typedef struct AsjBoundary {
    size_t   lower, upper;          /* segment indices (z order) */
    uint64_t vertices[2], cubes[2], common_cubes, matched_keys, matched[2], mismatched[2], cube_absent[2], vertex_absent[2];
    uint64_t mismatch_pairs, mismatch_cubes, verdicts[ASJ_VERDICTS];
    size_t   edge0, n_edges;
} AsjBoundary;

typedef struct AsjSidePiece { uint64_t band, matched, mismatched, cube_absent, vertex_absent; } AsjSidePiece;

typedef struct AsjEdges { AsjEdge *e; size_t n, cap; } AsjEdges;

static int asj_edge_push(AsjEdges *l, const AsjEdge *e)
{
    if (l->n == l->cap) {
        size_t cap = l->cap ? 2 * l->cap : 256;
        AsjEdge *x = realloc(l->e, cap * sizeof *x);
        if (!x) return -1;
        l->e = x;
        l->cap = cap;
    }
    l->e[l->n++] = *e;
    return 0;
}

/* What the selftest inspects; NULL in production. */
typedef struct AsjJoinResult {
    AsjEdge     *edges;             /* malloc'd copy */
    size_t       n_edges, n_tears, n_components, n_nodes, n_segments, n_boundaries;
    double      *transform;         /* malloc'd [n_nodes][6]: m0 m1 m2 m3 tu tv into the component's frame */
    int32_t     *component;         /* malloc'd [n_nodes] */
    size_t      *node0;             /* malloc'd [n_segments] */
    AsjBoundary  boundary[4];       /* the first four boundaries */
} AsjJoinResult;

static void asj_result_free(AsjJoinResult *r)
{
    free(r->edges); free(r->transform); free(r->component); free(r->node0);
    memset(r, 0, sizeof *r);
}

static int asj_read_pieces(Arena_T arena, const char *path, size_t *n_out, uint64_t **vertices)
{
    FILE *fp = fopen(path, "rb");
    char line[4096];
    size_t n = 0;
    int rc = -1;
    if (!fp) return -1;
    if (!fgets(line, sizeof line, fp) || strncmp(line, "piece,charts,vertices,", 22)) goto done;
    while (fgets(line, sizeof line, fp)) n++;
    *vertices = ARENA_CALLOC(arena, n ? n : 1, sizeof **vertices);
    if (fseek(fp, 0, SEEK_SET) || !fgets(line, sizeof line, fp)) goto done;
    for (size_t k = 0; k < n; k++) {
        char *end = NULL;
        if (!fgets(line, sizeof line, fp)) goto done;
        long long piece = strtoll(line, &end, 10);
        if (piece != (long long)k || *end != ',') goto done;
        strtoll(end + 1, &end, 10);                                       /* charts */
        if (*end != ',') goto done;
        long long v = strtoll(end + 1, &end, 10);
        if (v < 0 || *end != ',') goto done;
        (*vertices)[k] = (uint64_t)v;
    }
    *n_out = n;
    rc = 0;
done:
    fclose(fp);
    return rc;
}

static int asj_segment_order(const void *pa, const void *pb)
{
    const AsjSegment *a = pa, *b = pb;
    if (a->band[0].segment_z[0] != b->band[0].segment_z[0]) return a->band[0].segment_z[0] < b->band[0].segment_z[0] ? -1 : 1;
    if (a->band[0].segment_z[1] != b->band[0].segment_z[1]) return a->band[0].segment_z[1] < b->band[0].segment_z[1] ? -1 : 1;
    return 0;
}

static int asj_same_rows(const AsjBandHeader *a, const AsjBandHeader *b)
{
    if (a->n_rows != b->n_rows || !a->n_rows) return 0;
    for (uint32_t r = 0; r < a->n_rows; r++) if (a->row_z[r] != b->row_z[r]) return 0;
    return 1;
}

/* The unique cubes of a sorted band, for the absent-cube test. */
static AsjCube *asj_band_cubes(Arena_T arena, const AsjVertex *v, size_t n, size_t *n_out)
{
    size_t k = 0;
    for (size_t i = 0; i < n; i++) if (!i || !asj_same_cube(v + i, v + i - 1)) k++;
    AsjCube *c = ARENA_ALLOC(arena, (k ? k : 1) * sizeof *c);
    k = 0;
    for (size_t i = 0; i < n; i++) if (!i || !asj_same_cube(v + i, v + i - 1)) {
        c[k].oz = v[i].oz; c[k].oy = v[i].oy; c[k].ox = v[i].ox; c[k].pile = 0; k++;
    }
    *n_out = k;
    return c;
}

/* One boundary: the lower segment's upper band against the upper segment's lower band. Appends its piece pairs to
 * edges and its pieces' rows to boundary_pieces.csv. */
static int asj_boundary(Arena_T arena, const AsjSegment *seg, AsjBoundary *bd, int32_t index, AsjEdges *edges, FILE *bp)
{
    const AsjSegment *sa = seg + bd->lower, *sb = seg + bd->upper;
    AsjBandHeader ha, hb;
    AsjVertex *va = NULL, *vb = NULL;
    AsjMatch *match = NULL;
    double *scratch = NULL;
    uint8_t *fa = NULL, *fb = NULL;
    int rc = -1;
    char path[2048];
    Arena_Mark mark = Arena_save(arena);
    snprintf(path, sizeof path, "%s/%s", sa->dir, asj_band_file[ASJ_UPPER]);
    if (asj_read_band(path, &ha, &va)) { fprintf(stderr, "[segment join] cannot read %s\n", path); goto done; }
    snprintf(path, sizeof path, "%s/%s", sb->dir, asj_band_file[ASJ_LOWER]);
    if (asj_read_band(path, &hb, &vb)) { fprintf(stderr, "[segment join] cannot read %s\n", path); goto done; }
    size_t na = (size_t)ha.n, nb = (size_t)hb.n, nca = 0, ncb = 0;
    bd->vertices[0] = na; bd->vertices[1] = nb;
    AsjCube *ca = asj_band_cubes(arena, va, na, &nca), *cb = asj_band_cubes(arena, vb, nb, &ncb);
    bd->cubes[0] = nca; bd->cubes[1] = ncb;
    for (size_t i = 0; i < nca; i++) if (bsearch(ca + i, cb, ncb, sizeof *cb, asj_cube_order)) bd->common_cubes++;
    fa = calloc(na ? na : 1, 1);
    fb = calloc(nb ? nb : 1, 1);
    if (!fa || !fb) goto done;
    /* two passes over the sort-merge: count, then fill */
    size_t nm = 0;
    for (int fill = 0; fill < 2; fill++) {
        size_t i = 0, j = 0, at = 0;
        int32_t last_bad[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
        if (fill) {
            match = malloc((nm ? nm : 1) * sizeof *match);
            scratch = malloc((nm ? nm : 1) * sizeof *scratch);
            if (!match || !scratch) { fprintf(stderr, "[segment join] out of memory for %zu matches\n", nm); goto done; }
        }
        while (i < na && j < nb) {
            int c = asj_key_cmp(va + i, vb + j);
            if (c < 0) { i++; continue; }
            if (c > 0) { j++; continue; }
            size_t i2 = i + 1, j2 = j + 1;
            while (i2 < na && !asj_key_cmp(va + i2, va + i)) i2++;
            while (j2 < nb && !asj_key_cmp(vb + j2, vb + j)) j2++;
            int32_t row = 0, cut = 0;
            while ((uint32_t)row < ha.n_rows && ha.row_z[row] != va[i].oz) row++;
            for (size_t p = i + 1; p < i2; p++) cut |= va[p].piece != va[i].piece;
            for (size_t q = j + 1; q < j2; q++) cut |= vb[q].piece != vb[j].piece;
            if (fill) bd->matched_keys++;
            for (size_t p = i; p < i2; p++) for (size_t q = j; q < j2; q++) {
                if (!memcmp(va[p].xyz, vb[q].xyz, sizeof va[p].xyz)) {
                    if (fill) {
                        AsjMatch *x = match + at;
                        x->pa = va[p].piece; x->pb = vb[q].piece; x->parity = va[p].parity * vb[q].parity; x->row = row;
                        x->cut = cut; x->reserved = 0;
                        x->order = at; x->a[0] = va[p].uv[0]; x->a[1] = va[p].uv[1]; x->b[0] = vb[q].uv[0]; x->b[1] = vb[q].uv[1];
                        fa[p] = (uint8_t)(fa[p] | 1u); fb[q] = (uint8_t)(fb[q] | 1u);
                    }
                    at++;
                } else if (fill) {
                    fa[p] = (uint8_t)(fa[p] | 2u); fb[q] = (uint8_t)(fb[q] | 2u); bd->mismatch_pairs++;
                    if (va[p].oz != last_bad[0] || va[p].oy != last_bad[1] || va[p].ox != last_bad[2]) {
                        bd->mismatch_cubes++;
                        last_bad[0] = va[p].oz; last_bad[1] = va[p].oy; last_bad[2] = va[p].ox;
                    }
                }
            }
            i = i2; j = j2;
        }
        nm = at;
    }
    /* each band vertex: matched, a different 3-D point (the segments read different mesh files), its cube absent from
     * the other band, or its vertex absent there (cleaned, ejected or dropped by the other segment's assembly) */
    AsjSidePiece *sp[2];
    sp[0] = ARENA_CALLOC(arena, sa->n_pieces + 1, sizeof *sp[0]);
    sp[1] = ARENA_CALLOC(arena, sb->n_pieces + 1, sizeof *sp[1]);
    for (int side = 0; side < 2; side++) {
        const AsjVertex *v = side ? vb : va;
        const uint8_t *flag = side ? fb : fa;
        const AsjCube *other = side ? ca : cb;
        size_t n = side ? nb : na, n_other = side ? nca : ncb, n_pieces = side ? sb->n_pieces : sa->n_pieces;
        for (size_t k = 0; k < n; k++) {
            if (v[k].piece < 0 || (size_t)v[k].piece >= n_pieces) {
                fprintf(stderr, "[segment join] a band vertex names piece %d of %zu\n", v[k].piece, n_pieces);
                goto done;
            }
            AsjSidePiece *s = sp[side] + v[k].piece;
            s->band++;
            if (flag[k] & 1u) { s->matched++; bd->matched[side]++; }
            else if (flag[k] & 2u) { s->mismatched++; bd->mismatched[side]++; }
            else {
                AsjCube key = {v[k].oz, v[k].oy, v[k].ox, 0};
                if (bsearch(&key, other, n_other, sizeof *other, asj_cube_order)) { s->vertex_absent++; bd->vertex_absent[side]++; }
                else { s->cube_absent++; bd->cube_absent[side]++; }
            }
        }
    }
    /* the piece pairs, each fitted */
    if (nm > 1) qsort(match, nm, sizeof *match, asj_match_order);
    bd->edge0 = edges->n;
    for (size_t g = 0; g < nm;) {
        size_t h = g + 1, plus = 0, minus = 0;
        while (h < nm && match[h].pa == match[g].pa && match[h].pb == match[g].pb) h++;
        for (size_t k = g; k < h; k++) { if (match[k].parity > 0) plus++; else minus++; }
        AsjEdge e;
        memset(&e, 0, sizeof e);
        e.boundary = index;
        e.seg_a = (int32_t)bd->lower; e.piece_a = match[g].pa; e.seg_b = (int32_t)bd->upper; e.piece_b = match[g].pb;
        e.matches = h - g;
        int32_t parity = minus > plus ? -1 : 1;
        e.parity_conflicts = parity > 0 ? minus : plus;
        asj_fit(match + g, h - g, parity, ha.n_rows, scratch, &e.fit);
        e.verdict = asj_verdict(&e.fit);
        e.evidence = (double)e.fit.n / fmax(e.fit.rms, ASM_SEGJOIN_RMS_FLOOR_VOX);
        e.composed_rms = e.fit.rms;
        bd->verdicts[e.verdict]++;
        if (asj_edge_push(edges, &e)) goto done;
        g = h;
    }
    bd->n_edges = edges->n - bd->edge0;
    /* the boundary's pieces, side by side, with their partners */
    for (int side = 0; side < 2; side++) {
        size_t n_pieces = side ? sb->n_pieces : sa->n_pieces;
        uint32_t *joined = ARENA_CALLOC(arena, n_pieces + 1, sizeof *joined), *refused = ARENA_CALLOC(arena, n_pieces + 1, sizeof *refused);
        int32_t *best = ARENA_ALLOC(arena, (n_pieces + 1) * sizeof *best);
        size_t *best_n = ARENA_CALLOC(arena, n_pieces + 1, sizeof *best_n);
        int *best_v = ARENA_CALLOC(arena, n_pieces + 1, sizeof *best_v);
        for (size_t p = 0; p < n_pieces; p++) best[p] = -1;
        for (size_t k = bd->edge0; k < edges->n; k++) {
            const AsjEdge *e = edges->e + k;
            int32_t mine = side ? e->piece_b : e->piece_a, other = side ? e->piece_a : e->piece_b;
            if (ASJ_JOINS(e->verdict)) joined[mine]++; else refused[mine]++;
            if (e->matches > best_n[mine]) { best_n[mine] = e->matches; best[mine] = other; best_v[mine] = e->verdict; }
        }
        const AsjSegment *s = side ? sb : sa;
        for (size_t p = 0; p < n_pieces; p++) {
            const AsjSidePiece *x = sp[side] + p;
            if (!x->band) continue;
            if (fprintf(bp, "%d,%d,%s,%zu,%llu,%llu,%llu,%llu,%llu,%u,%u,%d,%zu,%s\n", index, s->band[0].segment_z[0],
                        side ? "upper" : "lower", p, (unsigned long long)x->band, (unsigned long long)x->matched,
                        (unsigned long long)x->mismatched, (unsigned long long)x->cube_absent,
                        (unsigned long long)x->vertex_absent, joined[p], refused[p], best[p], best_n[p],
                        best[p] >= 0 ? asj_verdict_name[best_v[p]] : "") < 0) goto done;
        }
    }
    rc = 0;
done:
    free(va); free(vb); free(match); free(scratch); free(fa); free(fb);
    Arena_restore(arena, mark);
    return rc;
}

static size_t asj_find(size_t *parent, size_t x)
{
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
}

typedef struct AsjRank { double evidence; size_t edge; } AsjRank;
static int asj_rank_order(const void *pa, const void *pb)
{
    const AsjRank *a = pa, *b = pb;
    if (a->evidence > b->evidence) return -1;
    if (a->evidence < b->evidence) return 1;
    return (a->edge > b->edge) - (a->edge < b->edge);
}

/* M = A B and the inverse-transpose helpers for 2x2 row-major matrices */
static void asj_mul(const double a[4], const double b[4], double out[4])
{
    double r0 = a[0] * b[0] + a[1] * b[2], r1 = a[0] * b[1] + a[1] * b[3];
    double r2 = a[2] * b[0] + a[3] * b[2], r3 = a[2] * b[1] + a[3] * b[3];
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

static void asj_transpose(const double a[4], double out[4])
{
    double r1 = a[2], r2 = a[1];
    out[0] = a[0]; out[1] = r1; out[2] = r2; out[3] = a[3];
}

static int asj_join(const char *out_dir, int n_exports, const char *const *dirs, AsjJoinResult *res)
{
    double started = ves_clock_sec();
    if (res) memset(res, 0, sizeof *res);
    if (!out_dir || n_exports < 1 || n_exports > ASJ_MAX_SEGMENTS || !dirs) {
        fprintf(stderr, "[segment join] needs 1..%d segment exports\n", ASJ_MAX_SEGMENTS);
        return -1;
    }
    Arena_T arena = Arena_new();
    int rc = -1;
    char path[2048];
    FILE *bp = NULL;
    AsjEdges edges = {NULL, 0, 0};
    size_t ns = (size_t)n_exports;
    AsjSegment *seg = ARENA_CALLOC(arena, ns, sizeof *seg);
    for (size_t s = 0; s < ns; s++) {
        seg[s].dir = dirs[s];
        snprintf(path, sizeof path, "%s/segment_export.json", dirs[s]);
        FILE *done_marker = fopen(path, "rb");
        if (!done_marker) { fprintf(stderr, "[segment join] %s is not a complete segment export\n", dirs[s]); goto done; }
        fclose(done_marker);
        for (int side = 0; side < 2; side++) {
            snprintf(path, sizeof path, "%s/%s", dirs[s], asj_band_file[side]);
            if (asj_read_header(path, seg[s].band + side) || seg[s].band[side].side != (uint32_t)side) {
                fprintf(stderr, "[segment join] cannot read %s\n", path);
                goto done;
            }
        }
        snprintf(path, sizeof path, "%s/pieces.csv", dirs[s]);
        if (asj_read_pieces(arena, path, &seg[s].n_pieces, &seg[s].piece_vertices)) {
            fprintf(stderr, "[segment join] cannot read %s\n", path);
            goto done;
        }
    }
    qsort(seg, ns, sizeof *seg, asj_segment_order);
    for (size_t s = 1; s < ns; s++) if (!asj_segment_order(seg + s - 1, seg + s)) {
        fprintf(stderr, "[segment join] %s and %s are the same segment (z %d..%d)\n", seg[s - 1].dir, seg[s].dir,
                seg[s].band[0].segment_z[0], seg[s].band[0].segment_z[1]);
        goto done;
    }
    size_t n_nodes = 0;
    for (size_t s = 0; s < ns; s++) { seg[s].node0 = n_nodes; n_nodes += seg[s].n_pieces; }
    /* the boundaries: an upper band and a lower band over the same rows */
    AsjBoundary *bd = ARENA_CALLOC(arena, ns, sizeof *bd);
    size_t nb = 0;
    uint8_t *paired = ARENA_CALLOC(arena, 2 * ns, 1);
    for (size_t i = 0; i < ns; i++) for (size_t j = 0; j < ns; j++) {
        if (i == j || !asj_same_rows(seg[i].band + ASJ_UPPER, seg[j].band + ASJ_LOWER)) continue;
        if (seg[j].band[0].segment_z[0] <= seg[i].band[0].segment_z[0]) continue;      /* the upper segment lies above */
        if (paired[2 * i + ASJ_UPPER] || paired[2 * j + ASJ_LOWER]) {
            fprintf(stderr, "[segment join] ambiguous boundary at rows z %d..: a band faces two others\n", seg[i].band[ASJ_UPPER].row_z[0]);
            goto done;
        }
        paired[2 * i + ASJ_UPPER] = paired[2 * j + ASJ_LOWER] = 1;
        bd[nb].lower = i; bd[nb].upper = j; nb++;
    }
    ves_mkdir(out_dir);
    snprintf(path, sizeof path, "%s/boundary_pieces.csv", out_dir);
    if (!(bp = fopen(path, "wb"))) goto done;
    if (fputs("boundary,segment,side,piece,band_vertices,matched,mismatched,cube_absent,vertex_absent,joined_partners,"
              "refused_partners,best_partner,best_partner_matches,best_partner_verdict\n", bp) < 0) goto done;
    for (size_t b = 0; b < nb; b++) {
        if (asj_boundary(arena, seg, bd + b, (int32_t)b, &edges, bp)) goto done;
        fprintf(stderr, "[segment join] boundary %zu (z %d..%d | z %d..%d, rows from z %d): %llu + %llu band vertices, "
                        "%llu matched keys, %llu 3-D mismatches in %llu cubes, %zu piece pairs (%llu joined, %llu strained); %.1f s\n", b,
                seg[bd[b].lower].band[0].segment_z[0], seg[bd[b].lower].band[0].segment_z[1],
                seg[bd[b].upper].band[0].segment_z[0], seg[bd[b].upper].band[0].segment_z[1],
                seg[bd[b].lower].band[ASJ_UPPER].row_z[0], (unsigned long long)bd[b].vertices[0],
                (unsigned long long)bd[b].vertices[1], (unsigned long long)bd[b].matched_keys,
                (unsigned long long)bd[b].mismatch_pairs, (unsigned long long)bd[b].mismatch_cubes, bd[b].n_edges,
                (unsigned long long)(bd[b].verdicts[ASJ_JOINED] + bd[b].verdicts[ASJ_STRAINED]),
                (unsigned long long)bd[b].verdicts[ASJ_STRAINED], ves_clock_sec() - started);
    }
    if (fclose(bp)) { bp = NULL; goto done; }
    bp = NULL;
    /* the layout: a maximum spanning forest of the joins by evidence; each component in its root piece's frame */
    size_t *parent = ARENA_ALLOC(arena, (n_nodes ? n_nodes : 1) * sizeof *parent);
    uint8_t *rank = ARENA_CALLOC(arena, n_nodes ? n_nodes : 1, 1);
    for (size_t v = 0; v < n_nodes; v++) parent[v] = v;
    AsjRank *order = ARENA_ALLOC(arena, (edges.n ? edges.n : 1) * sizeof *order);
    size_t n_joined = 0;
    for (size_t k = 0; k < edges.n; k++) if (ASJ_JOINS(edges.e[k].verdict)) {
        order[n_joined].evidence = edges.e[k].evidence;
        order[n_joined++].edge = k;
    }
    qsort(order, n_joined, sizeof *order, asj_rank_order);
    size_t n_tree = 0;
    for (size_t k = 0; k < n_joined; k++) {
        AsjEdge *e = edges.e + order[k].edge;
        size_t a = asj_find(parent, seg[e->seg_a].node0 + (size_t)e->piece_a);
        size_t b = asj_find(parent, seg[e->seg_b].node0 + (size_t)e->piece_b);
        if (a == b) continue;
        if (rank[a] < rank[b]) { size_t t = a; a = b; b = t; }
        parent[b] = a;
        if (rank[a] == rank[b]) rank[a]++;
        e->tree = 1;
        n_tree++;
    }
    /* roots: the most vertices, then the lowest node */
    size_t *root = ARENA_ALLOC(arena, (n_nodes ? n_nodes : 1) * sizeof *root);
    uint64_t *vertices = ARENA_ALLOC(arena, (n_nodes ? n_nodes : 1) * sizeof *vertices);
    int32_t *seg_of = ARENA_ALLOC(arena, (n_nodes ? n_nodes : 1) * sizeof *seg_of);
    for (size_t s = 0; s < ns; s++) for (size_t p = 0; p < seg[s].n_pieces; p++) {
        vertices[seg[s].node0 + p] = seg[s].piece_vertices[p];
        seg_of[seg[s].node0 + p] = (int32_t)s;
    }
    for (size_t v = 0; v < n_nodes; v++) root[v] = SIZE_MAX;
    for (size_t v = 0; v < n_nodes; v++) {
        size_t r = asj_find(parent, v);
        if (root[r] == SIZE_MAX || vertices[v] > vertices[root[r]]) root[r] = v;
    }
    /* the tree's adjacency (two passes: degrees, then fill), each row by neighbour */
    size_t *deg = ARENA_CALLOC(arena, n_nodes + 1, sizeof *deg);
    for (size_t k = 0; k < edges.n; k++) if (edges.e[k].tree) {
        deg[seg[edges.e[k].seg_a].node0 + (size_t)edges.e[k].piece_a + 1]++;
        deg[seg[edges.e[k].seg_b].node0 + (size_t)edges.e[k].piece_b + 1]++;
    }
    for (size_t v = 0; v < n_nodes; v++) deg[v + 1] += deg[v];
    size_t *adj_node = ARENA_ALLOC(arena, (2 * n_tree + 1) * sizeof *adj_node), *adj_edge = ARENA_ALLOC(arena, (2 * n_tree + 1) * sizeof *adj_edge);
    size_t *fillp = ARENA_ALLOC(arena, (n_nodes + 1) * sizeof *fillp);
    memcpy(fillp, deg, (n_nodes + 1) * sizeof *fillp);
    for (size_t k = 0; k < edges.n; k++) if (edges.e[k].tree) {
        size_t a = seg[edges.e[k].seg_a].node0 + (size_t)edges.e[k].piece_a, b = seg[edges.e[k].seg_b].node0 + (size_t)edges.e[k].piece_b;
        adj_node[fillp[a]] = b; adj_edge[fillp[a]++] = k;
        adj_node[fillp[b]] = a; adj_edge[fillp[b]++] = k;
    }
    for (size_t v = 0; v < n_nodes; v++) for (size_t x = deg[v] + 1; x < deg[v + 1]; x++)       /* insertion sort by node */
        for (size_t y = x; y > deg[v] && adj_node[y - 1] > adj_node[y]; y--) {
            size_t tn = adj_node[y], te = adj_edge[y];
            adj_node[y] = adj_node[y - 1]; adj_edge[y] = adj_edge[y - 1]; adj_node[y - 1] = tn; adj_edge[y - 1] = te;
        }
    double *tm = ARENA_ALLOC(arena, 6 * (n_nodes ? n_nodes : 1) * sizeof *tm);
    int32_t *comp = ARENA_ALLOC(arena, (n_nodes ? n_nodes : 1) * sizeof *comp);
    int32_t *depth = ARENA_CALLOC(arena, n_nodes ? n_nodes : 1, sizeof *depth);
    size_t *queue = ARENA_ALLOC(arena, (n_nodes ? n_nodes : 1) * sizeof *queue);
    for (size_t v = 0; v < n_nodes; v++) comp[v] = -1;
    int32_t n_comp = 0;
    for (size_t v = 0; v < n_nodes; v++) {
        if (comp[v] >= 0 || !vertices[v] || root[asj_find(parent, v)] != v) continue;   /* region ids are sparse */
        size_t head = 0, tail = 0;
        double *g = tm + 6 * v;
        g[0] = 1.0; g[1] = 0.0; g[2] = 0.0; g[3] = 1.0; g[4] = 0.0; g[5] = 0.0;
        comp[v] = n_comp;
        queue[tail++] = v;
        while (head < tail) {
            size_t x = queue[head++];
            const double *gx = tm + 6 * x;
            for (size_t k = deg[x]; k < deg[x + 1]; k++) {
                size_t y = adj_node[k];
                if (comp[y] >= 0) continue;
                const AsjEdge *e = edges.e + adj_edge[k];
                double *gy = tm + 6 * y, mm[4];
                size_t a = seg[e->seg_a].node0 + (size_t)e->piece_a;
                if (y == a) {                       /* y is the lower piece: G_y = G_x o T, T maps it into x's frame */
                    asj_mul(gx, e->fit.m, mm);
                    gy[4] = gx[0] * e->fit.t[0] + gx[1] * e->fit.t[1] + gx[4];
                    gy[5] = gx[2] * e->fit.t[0] + gx[3] * e->fit.t[1] + gx[5];
                } else {                            /* y is the upper piece: G_y = G_x o T^-1, T^-1(b) = M^T (b - t) */
                    double mt[4], tt0, tt1;
                    asj_transpose(e->fit.m, mt);
                    asj_mul(gx, mt, mm);
                    tt0 = mm[0] * e->fit.t[0] + mm[1] * e->fit.t[1];
                    tt1 = mm[2] * e->fit.t[0] + mm[3] * e->fit.t[1];
                    gy[4] = gx[4] - tt0;
                    gy[5] = gx[5] - tt1;
                }
                gy[0] = mm[0]; gy[1] = mm[1]; gy[2] = mm[2]; gy[3] = mm[3];
                comp[y] = n_comp;
                depth[y] = depth[x] + 1;
                queue[tail++] = y;
            }
        }
        n_comp++;
    }
    /* joins off the tree: consistent with the layout, or a tear */
    size_t n_tears = 0;
    for (size_t k = 0; k < edges.n; k++) {
        AsjEdge *e = edges.e + k;
        if (!ASJ_JOINS(e->verdict) || e->tree) continue;
        const double *ga = tm + 6 * (seg[e->seg_a].node0 + (size_t)e->piece_a), *gb = tm + 6 * (seg[e->seg_b].node0 + (size_t)e->piece_b);
        double mbt[4], m[4], t[2];
        asj_transpose(gb, mbt);
        asj_mul(mbt, ga, m);                    /* T' = G_b^-1 o G_a: M' = M_b^T M_a, t' = M_b^T (t_a - t_b) */
        t[0] = mbt[0] * (ga[4] - gb[4]) + mbt[1] * (ga[5] - gb[5]);
        t[1] = mbt[2] * (ga[4] - gb[4]) + mbt[3] * (ga[5] - gb[5]);
        double det = m[0] * m[3] - m[1] * m[2];
        e->composed_rms = asj_rms_under(&e->fit, m, t);
        if ((det < 0.0) != (e->fit.parity < 0)) { e->tear = 2; n_tears++; }
        else if (!(e->composed_rms - e->fit.rms <= ASM_SEAM_TOLERANCE_VOX)) { e->tear = 1; n_tears++; }   /* beyond its own fit */
    }
    /* the tables */
    {
        FILE *out = NULL;
        int ok = 1;
        snprintf(path, sizeof path, "%s/cross_joins.csv", out_dir);
        if (!(out = fopen(path, "wb"))) goto done;
        ok &= fputs("boundary,lower_segment,lower_piece,upper_segment,upper_piece,matches,interior_matches,parity_conflicts,parity,extent_vox,"
                    "theta_deg,m00,m01,m10,m11,tu,tv,rms,p95,max,rms_row0,rms_row1,rms_row2,rms_row3,evidence,verdict,tree,"
                    "tear,composed_rms\n", out) >= 0;
        for (size_t k = 0; k < edges.n && ok; k++) {
            const AsjEdge *e = edges.e + k;
            const AsjFit *f = &e->fit;
            ok &= fprintf(out, "%d,%d,%d,%d,%d,%zu,%zu,%zu,%d,%.6f,%.6f,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.6f,%.6f,%.6f,%.6f,"
                               "%.6f,%.6f,%.6f,%.6f,%s,%d,%s,%.6f\n", e->boundary, seg[e->seg_a].band[0].segment_z[0], e->piece_a,
                          seg[e->seg_b].band[0].segment_z[0], e->piece_b, e->matches, f->interior, e->parity_conflicts, f->parity, f->extent,
                          atan2(f->m[2], f->m[0]) * 180.0 / 3.14159265358979323846, f->m[0], f->m[1], f->m[2], f->m[3], f->t[0],
                          f->t[1], f->rms, f->p95, f->max, f->rms_row[0], f->rms_row[1], f->rms_row[2], f->rms_row[3], e->evidence,
                          asj_verdict_name[e->verdict], e->tree, e->tear == 2 ? "parity" : e->tear == 1 ? "inconsistent" : "",
                          e->composed_rms) >= 0;
        }
        if (fclose(out)) ok = 0;
        snprintf(path, sizeof path, "%s/tears.csv", out_dir);
        if (!ok || !(out = fopen(path, "wb"))) goto done;
        ok &= fputs("boundary,lower_segment,lower_piece,upper_segment,upper_piece,matches,edge_rms,composed_rms,reason\n", out) >= 0;
        for (size_t k = 0; k < edges.n && ok; k++) {
            const AsjEdge *e = edges.e + k;
            if (!e->tear) continue;
            ok &= fprintf(out, "%d,%d,%d,%d,%d,%zu,%.6f,%.6f,%s\n", e->boundary, seg[e->seg_a].band[0].segment_z[0], e->piece_a,
                          seg[e->seg_b].band[0].segment_z[0], e->piece_b, e->matches, e->fit.rms, e->composed_rms,
                          e->tear == 2 ? "parity" : "inconsistent") >= 0;
        }
        if (fclose(out)) ok = 0;
        snprintf(path, sizeof path, "%s/layout.csv", out_dir);
        if (!ok || !(out = fopen(path, "wb"))) goto done;
        ok &= fputs("segment,segment_top,piece,component,root,depth,vertices,m00,m01,m10,m11,tu,tv\n", out) >= 0;
        for (size_t v = 0; v < n_nodes && ok; v++) {
            const AsjSegment *s = seg + seg_of[v];
            const double *g = tm + 6 * v;
            if (comp[v] < 0) continue;                                    /* a region id without vertices */
            ok &= fprintf(out, "%d,%d,%zu,%d,%d,%d,%llu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", s->band[0].segment_z[0],
                          s->band[0].segment_z[1], v - s->node0, comp[v], root[asj_find(parent, v)] == v, depth[v],
                          (unsigned long long)vertices[v], g[0], g[1], g[2], g[3], g[4], g[5]) >= 0;
        }
        if (fclose(out)) ok = 0;
        /* components: pieces, segments, vertices, tree joins, consistent extra joins, tears */
        uint64_t *c_mask = ARENA_CALLOC(arena, (size_t)n_comp + 1, sizeof *c_mask), *c_vert = ARENA_CALLOC(arena, (size_t)n_comp + 1, sizeof *c_vert);
        size_t *c_pieces = ARENA_CALLOC(arena, (size_t)n_comp + 1, sizeof *c_pieces), *c_root = ARENA_ALLOC(arena, ((size_t)n_comp + 1) * sizeof *c_root);
        size_t *c_edges = ARENA_CALLOC(arena, 3 * ((size_t)n_comp + 1), sizeof *c_edges);
        for (size_t v = 0; v < n_nodes; v++) {
            if (comp[v] < 0) continue;
            c_mask[comp[v]] |= (uint64_t)1 << seg_of[v];
            c_vert[comp[v]] += vertices[v];
            c_pieces[comp[v]]++;
            if (root[asj_find(parent, v)] == v) c_root[comp[v]] = v;
        }
        for (size_t k = 0; k < edges.n; k++) {
            const AsjEdge *e = edges.e + k;
            if (!ASJ_JOINS(e->verdict)) continue;
            int32_t c = comp[seg[e->seg_a].node0 + (size_t)e->piece_a];
            c_edges[3 * (size_t)c + (e->tree ? 0 : e->tear ? 2 : 1)]++;
        }
        /* the most pieces one segment contributes: more than one = pieces a segment kept apart that a neighbour joins
         * (a sheet curving out through the boundary and back, or the two segments disagreeing about a cut) */
        uint32_t *per = ARENA_CALLOC(arena, (size_t)n_comp + 1, sizeof *per), *most = ARENA_CALLOC(arena, (size_t)n_comp + 1, sizeof *most);
        for (size_t s = 0; s < ns; s++) {
            size_t v0 = seg[s].node0, v1 = seg[s].node0 + seg[s].n_pieces;
            for (size_t v = v0; v < v1; v++) if (comp[v] >= 0) per[comp[v]]++;
            for (size_t v = v0; v < v1; v++) if (comp[v] >= 0 && per[comp[v]] > most[comp[v]]) most[comp[v]] = per[comp[v]];
            for (size_t v = v0; v < v1; v++) if (comp[v] >= 0) per[comp[v]] = 0;
        }
        snprintf(path, sizeof path, "%s/components.csv", out_dir);
        if (!ok || !(out = fopen(path, "wb"))) goto done;
        ok &= fputs("component,root_segment,root_piece,pieces,segments,max_pieces_one_segment,vertices,tree_joins,"
                    "consistent_extra_joins,tears\n", out) >= 0;
        size_t multi = 0, rejoined = 0;
        for (int32_t c = 0; c < n_comp && ok; c++) {
            int segs = 0;
            for (size_t s = 0; s < ns; s++) segs += (int)((c_mask[c] >> s) & 1u);
            multi += segs > 1;
            rejoined += most[c] > 1;
            const AsjSegment *s = seg + seg_of[c_root[c]];
            ok &= fprintf(out, "%d,%d,%zu,%zu,%d,%u,%llu,%zu,%zu,%zu\n", c, s->band[0].segment_z[0], c_root[c] - s->node0,
                          c_pieces[c], segs, most[c], (unsigned long long)c_vert[c], c_edges[3 * (size_t)c],
                          c_edges[3 * (size_t)c + 1], c_edges[3 * (size_t)c + 2]) >= 0;
        }
        if (fclose(out)) ok = 0;
        snprintf(path, sizeof path, "%s/boundaries.csv", out_dir);
        if (!ok || !(out = fopen(path, "wb"))) goto done;
        ok &= fputs("boundary,lower_segment,upper_segment,rows,lower_band_vertices,upper_band_vertices,lower_cubes,upper_cubes,"
                    "common_cubes,matched_keys,lower_matched,upper_matched,lower_mismatched,upper_mismatched,lower_cube_absent,"
                    "upper_cube_absent,lower_vertex_absent,upper_vertex_absent,mismatch_pairs,mismatch_cubes,piece_pairs,joined,"
                    "too_few_matches,degenerate,rms,p95,strained\n", out) >= 0;
        for (size_t b = 0; b < nb && ok; b++) {
            const AsjBoundary *x = bd + b;
            const AsjBandHeader *h = seg[x->lower].band + ASJ_UPPER;
            ok &= fprintf(out, "%zu,%d,%d,", b, seg[x->lower].band[0].segment_z[0], seg[x->upper].band[0].segment_z[0]) >= 0;
            for (uint32_t r = 0; r < h->n_rows; r++) ok &= fprintf(out, "%s%d", r ? ";" : "", h->row_z[r]) >= 0;
            ok &= fprintf(out, ",%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%zu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                          (unsigned long long)x->vertices[0], (unsigned long long)x->vertices[1], (unsigned long long)x->cubes[0],
                          (unsigned long long)x->cubes[1], (unsigned long long)x->common_cubes, (unsigned long long)x->matched_keys,
                          (unsigned long long)x->matched[0], (unsigned long long)x->matched[1], (unsigned long long)x->mismatched[0],
                          (unsigned long long)x->mismatched[1], (unsigned long long)x->cube_absent[0], (unsigned long long)x->cube_absent[1],
                          (unsigned long long)x->vertex_absent[0], (unsigned long long)x->vertex_absent[1],
                          (unsigned long long)x->mismatch_pairs, (unsigned long long)x->mismatch_cubes, x->n_edges,
                          (unsigned long long)x->verdicts[ASJ_JOINED], (unsigned long long)x->verdicts[ASJ_TOO_FEW],
                          (unsigned long long)x->verdicts[ASJ_DEGENERATE], (unsigned long long)x->verdicts[ASJ_RMS],
                          (unsigned long long)x->verdicts[ASJ_P95], (unsigned long long)x->verdicts[ASJ_STRAINED]) >= 0;
        }
        if (fclose(out)) ok = 0;
        /* the summary, last: the run's completion marker */
        char tmp[2100];
        snprintf(path, sizeof path, "%s/segment_join.json", out_dir);
        snprintf(tmp, sizeof tmp, "%s.tmp", path);
        if (!ok || !(out = fopen(tmp, "wb"))) goto done;
        fputs("{\"schema\":\"asm-segment-join-v1\",\"segments\":[", out);
        for (size_t s = 0; s < ns; s++) {
            fprintf(out, "%s{\"export\":", s ? "," : "");
            asj_json_string(out, seg[s].dir);
            fprintf(out, ",\"z\":[%d,%d],\"pieces\":%zu,\"lower_band_paired\":%s,\"upper_band_paired\":%s}",
                    seg[s].band[0].segment_z[0], seg[s].band[0].segment_z[1], seg[s].n_pieces,
                    paired[2 * s] ? "true" : "false", paired[2 * s + 1] ? "true" : "false");
        }
        size_t joined = 0, strained = 0;
        for (size_t k = 0; k < edges.n; k++) { joined += ASJ_JOINS(edges.e[k].verdict); strained += edges.e[k].verdict == ASJ_STRAINED; }
        ok &= fprintf(out, "],\"boundaries\":%zu,\"piece_pairs\":%zu,\"joined\":%zu,\"strained\":%zu,\"tree_joins\":%zu,\"tears\":%zu,"
                           "\"components\":%d,\"multi_segment_components\":%zu,\"components_rejoining_a_segment\":%zu,"
                           "\"constants\":{\"shared_rows\":%d,"
                           "\"min_matches\":%d,\"min_extent_vox\":%g,\"rms_vox\":%g,\"p95_vox\":%g,\"rms_floor_vox\":%g,"
                           "\"join_strained\":%d},"
                           "\"seconds\":%.3f}\n", nb, edges.n, joined, strained, n_tree, n_tears, n_comp, multi, rejoined,
                      (int)ASM_SEGJOIN_SHARED_ROWS, (int)ASM_SEGJOIN_MIN_MATCHES, (double)ASM_SEGJOIN_MIN_EXTENT_VOX,
                      (double)ASM_SEAM_TOLERANCE_VOX, (double)(ASM_SEGJOIN_P95_FACTOR * ASM_SEAM_TOLERANCE_VOX),
                      (double)ASM_SEGJOIN_RMS_FLOOR_VOX, (int)ASM_SEGJOIN_JOIN_STRAINED, ves_clock_sec() - started) >= 0;
        if (fclose(out)) ok = 0;
        if (!ok || asj_publish(tmp, path)) goto done;
        fprintf(stderr, "[segment join] %zu segments, %zu boundaries: %zu piece pairs, %zu joined (%zu strained), %zu in the "
                        "layout's trees, %zu tears; %d components (%zu across segments, %zu joining pieces one segment kept "
                        "apart); %.1f s\n", ns, nb, edges.n, joined, strained, n_tree, n_tears, n_comp, multi, rejoined,
                ves_clock_sec() - started);
    }
    if (res) {
        res->n_edges = edges.n; res->n_tears = n_tears; res->n_components = (size_t)n_comp; res->n_nodes = n_nodes;
        res->n_segments = ns; res->n_boundaries = nb;
        for (size_t b = 0; b < nb && b < 4; b++) res->boundary[b] = bd[b];
        res->edges = malloc((edges.n ? edges.n : 1) * sizeof *res->edges);
        res->transform = malloc(6 * (n_nodes ? n_nodes : 1) * sizeof *res->transform);
        res->component = malloc((n_nodes ? n_nodes : 1) * sizeof *res->component);
        res->node0 = malloc(ns * sizeof *res->node0);
        if (!res->edges || !res->transform || !res->component || !res->node0) { asj_result_free(res); goto done; }
        if (edges.n) memcpy(res->edges, edges.e, edges.n * sizeof *res->edges);
        if (n_nodes) { memcpy(res->transform, tm, 6 * n_nodes * sizeof *tm); memcpy(res->component, comp, n_nodes * sizeof *comp); }
        for (size_t s = 0; s < ns; s++) res->node0[s] = seg[s].node0;
    }
    rc = 0;
done:
    if (bp) fclose(bp);
    free(edges.e);
    Arena_dispose(&arena);
    return rc;
}

int AsmSegJoin_join_case(const char *out_dir, int n_exports, const char *const *export_dirs)
{
    return asj_join(out_dir, n_exports, export_dirs, NULL);
}

/* ---- selftest --------------------------------------------------------------------------------------------------- */

/* The fit in closed form: a rotation and a reflection recovered exactly from noiseless points, the sufficient
 * statistics reproduce the residuals of any rigid motion, and points on a line have no extent. */
static int asj_fit_selftest(void)
{
    enum { N = 300 };
    AsjMatch m[N];
    double scratch[N];
    uint32_t rng = 7u;
    int bad = 0;
    for (int refl = 0; refl < 2; refl++) {
        double th = refl ? 2.2 : -0.6, c = cos(th), s = sin(th), p = refl ? -1.0 : 1.0, t0 = 1234.5, t1 = -87.25;
        for (int k = 0; k < N; k++) {
            rng = rng * 1664525u + 1013904223u;
            double a0 = 5000.0 + (double)(rng >> 16) / 650.0;
            rng = rng * 1664525u + 1013904223u;
            double a1 = -300.0 + (double)(rng >> 16) / 1600.0;
            m[k].pa = 0; m[k].pb = 0; m[k].parity = refl ? -1 : 1; m[k].row = k % 2; m[k].cut = 0; m[k].reserved = 0;
            m[k].order = (uint64_t)k;
            m[k].a[0] = a0; m[k].a[1] = a1;
            m[k].b[0] = c * a0 - s * p * a1 + t0;
            m[k].b[1] = s * a0 + c * p * a1 + t1;
        }
        AsjFit f;
        asj_fit(m, N, refl ? -1 : 1, 2, scratch, &f);
        double err = fabs(f.m[0] - c) + fabs(f.m[1] + s * p) + fabs(f.m[2] - s) + fabs(f.m[3] - c * p) +
                     fabs(f.t[0] - t0) * 1e-3 + fabs(f.t[1] - t1) * 1e-3;
        bad |= !(err < 1e-9) || !(f.rms < 1e-6) || f.n != N || !(f.extent > 16.0);
        double other[4] = {1.0, 0.0, 0.0, 1.0}, shift[2] = {f.t[0] + 3.0, f.t[1] - 4.0};
        bad |= !(fabs(asj_rms_under(&f, f.m, shift) - 5.0) < 1e-6);   /* the fit moved by (3, -4): every residual is 5 */
        double direct = 0.0;
        for (int k = 0; k < N; k++) {
            double e0 = m[k].a[0] + 10.0 - m[k].b[0], e1 = m[k].a[1] - m[k].b[1];
            direct += e0 * e0 + e1 * e1;
        }
        double t10[2] = {10.0, 0.0};
        bad |= !(fabs(asj_rms_under(&f, other, t10) - sqrt(direct / N)) < 1e-6 * sqrt(direct / N));
    }
    for (int k = 0; k < N; k++) { m[k].a[1] = 7.0; m[k].b[0] = m[k].a[0]; m[k].b[1] = 7.0; m[k].parity = 1; }
    AsjFit line;
    asj_fit(m, N, 1, 2, scratch, &line);
    bad |= !(line.extent < 1e-6) || asj_verdict(&line) != ASJ_DEGENERATE;
    for (int k = 0; k < N; k++) { m[k].a[1] = (double)(k % 40); m[k].b[1] = m[k].a[1]; m[k].cut = k >= 20; }
    AsjFit edge;                                         /* an area, but all except 20 on a cut line: degenerate */
    asj_fit(m, N, 1, 2, scratch, &edge);
    bad |= edge.interior != 20 || asj_verdict(&edge) != ASJ_DEGENERATE;
    for (int k = 0; k < N; k++) { m[k].cut = 0; m[k].b[1] = m[k].a[1] + (k % 2 ? 7.0 : -7.0); }   /* every residual 7 vox */
    AsjFit strained;
    asj_fit(m, N, 1, 2, scratch, &strained);
    bad |= !(strained.rms > 6.5 && strained.rms <= 7.0 + 1e-9) || asj_verdict(&strained) != (ASM_SEGJOIN_JOIN_STRAINED ? ASJ_STRAINED : ASJ_RMS);
    fprintf(stderr, "  segment join fit: rotation and reflection exact, any motion's RMS from the sums, a line and a cut-line "
                    "contact degenerate, a 7-vox misfit strained: %s\n",
            bad ? "FAIL" : "ok");
    return bad;
}

/* Two synthetic segments end to end: cube meshes, assembly exports and checkpoints, the export, the join. */
#define ASJT_CUBE 16
#define ASJT_COLS 15
#define ASJT_SHEETS 3
#define ASJT_CUBE_VERTS (ASJT_SHEETS * ASJT_CUBE * ASJT_CUBE)

typedef struct AsjtPiece {
    int    region, sheet, u0, u1, v0, v1, mirror;
    double theta, tu, tv;           /* layout: uv = R(theta) F (u, v) + (tu, tv), F the reflection v -> -v if mirror */
    int    shift_from;              /* from this u on the layout's v moves by shift_dv (a piece's own inconsistency) */
    double shift_dv;
} AsjtPiece;

typedef struct AsjtSegment {
    int row0, row1;                 /* cube rows, inclusive */
    int absent_row, absent_col;     /* a cube left out of the pile */
    int perturb_row, perturb_col;   /* a cube whose mesh this segment reads differently (x + 0.5) */
    const AsjtPiece *pieces;
    int n_pieces;
} AsjtSegment;

static double asjt_noise(uint32_t *state)
{
    *state = *state * 1664525u + 1013904223u;
    return ((double)(*state >> 8) / 16777216.0 - 0.5) * 0.1;
}

static void asjt_point(const AsjtPiece *p, int u, int v, uint32_t *rng, double out[2])
{
    double x0 = (double)u, x1 = p->mirror ? -(double)v : (double)v, c = cos(p->theta), s = sin(p->theta);
    out[0] = c * x0 - s * x1 + p->tu + asjt_noise(rng);
    out[1] = s * x0 + c * x1 + p->tv + asjt_noise(rng);
    if (p->shift_from >= 0 && u >= p->shift_from) out[1] += p->shift_dv;
}

static void asjt_xyz(int sheet, int u, int v, int perturbed, float out[3])
{
    out[0] = (float)v;
    out[1] = (float)u;
    out[2] = (float)(1 + 5 * sheet) + (perturbed ? 0.5f : 0.0f);
}

static int asjt_cube_mesh(const char *path, int row, int col, int perturbed, double dx)
{
    float xyz[3 * ASJT_CUBE_VERTS];
    int32_t face[3] = {0, 1, 2};
    for (int sheet = 0; sheet < ASJT_SHEETS; sheet++)
        for (int dv = 0; dv < ASJT_CUBE; dv++) for (int du = 0; du < ASJT_CUBE; du++) {
            float *x = xyz + 3 * (size_t)((sheet * ASJT_CUBE + dv) * ASJT_CUBE + du);
            asjt_xyz(sheet, ASJT_CUBE * col + du, ASJT_CUBE * row + dv, perturbed, x);
            x[2] += (float)dx;
        }
    return MeshBin_write(path, xyz, ASJT_CUBE_VERTS, face, 1, NULL);
}

static int asjt_segment(const char *dir, const AsjtSegment *s, uint32_t seed)
{
    Arena_T arena = Arena_new();
    int rc = -1;
    char path[1400], mesh_dir[1200];
    snprintf(mesh_dir, sizeof mesh_dir, "%s/mesh", dir);
    ves_mkdir(dir);
    ves_mkdir(mesh_dir);
    size_t rows = (size_t)(s->row1 - s->row0 + 1), n_cubes = 0, n_charts = 0, cap = (size_t)s->n_pieces * rows * ASJT_COLS;
    MeshPileEntry *pile = ARENA_CALLOC(arena, rows * ASJT_COLS, sizeof *pile);
    int32_t *pile_of = ARENA_ALLOC(arena, rows * ASJT_COLS * sizeof *pile_of);
    AsmChart *charts = ARENA_CALLOC(arena, cap, sizeof *charts);
    int32_t *region = ARENA_ALLOC(arena, cap * sizeof *region);
    uint32_t rng = seed;
    for (int r = s->row0; r <= s->row1; r++) for (int c = 0; c < ASJT_COLS; c++) {
        size_t slot = (size_t)(r - s->row0) * ASJT_COLS + (size_t)c;
        pile_of[slot] = -1;
        if (r == s->absent_row && c == s->absent_col) continue;
        MeshPileEntry *e = pile + n_cubes;
        snprintf(e->cube_id, sizeof e->cube_id, "z%05d_y%05d_x%05d", ASJT_CUBE * r, ASJT_CUBE * c, 0);
        snprintf(e->path, sizeof e->path, "%s/%s.vmesh", mesh_dir, e->cube_id);
        e->oz = ASJT_CUBE * r; e->oy = ASJT_CUBE * c; e->ox = 0; e->has_id = 1;
        if (asjt_cube_mesh(e->path, r, c, r == s->perturb_row && c == s->perturb_col, 0.0)) goto done;
        pile_of[slot] = (int32_t)n_cubes++;
    }
    for (int k = 0; k < s->n_pieces; k++) {
        const AsjtPiece *p = s->pieces + k;
        for (int r = s->row0; r <= s->row1; r++) for (int c = 0; c < ASJT_COLS; c++) {
            int32_t cube = pile_of[(size_t)(r - s->row0) * ASJT_COLS + (size_t)c];
            int ua = p->u0 > ASJT_CUBE * c ? p->u0 : ASJT_CUBE * c, ub = p->u1 < ASJT_CUBE * c + ASJT_CUBE - 1 ? p->u1 : ASJT_CUBE * c + ASJT_CUBE - 1;
            int va = p->v0 > ASJT_CUBE * r ? p->v0 : ASJT_CUBE * r, vb = p->v1 < ASJT_CUBE * r + ASJT_CUBE - 1 ? p->v1 : ASJT_CUBE * r + ASJT_CUBE - 1;
            if (cube < 0 || ub - ua < 1 || vb - va < 1) continue;
            size_t w = (size_t)(ub - ua + 1), h = (size_t)(vb - va + 1), nv = w * h, nf = 2 * (w - 1) * (h - 1);
            int perturbed = r == s->perturb_row && c == s->perturb_col;
            AsmChart *ch = charts + n_charts;
            ch->id = (int32_t)n_charts; ch->cube = cube; ch->comp = 0; ch->parent = -1; ch->component = 0;
            ch->flags = p->mirror ? ASM_CHART_MIRROR : 0u;
            ch->placed = 1; ch->placement_state = ASM_PLACE_ROOT; ch->placement_group = -1; ch->placement_parent = -1;
            ch->nv = nv; ch->nf = nf; ch->area3d = (double)nf * 0.5;
            ch->vid = ARENA_ALLOC(arena, nv * sizeof *ch->vid);
            ch->xyz = ARENA_ALLOC(arena, 3 * nv * sizeof *ch->xyz);
            ch->uv = ARENA_ALLOC(arena, 2 * nv * sizeof *ch->uv);
            ch->placed_uv = ARENA_ALLOC(arena, 2 * nv * sizeof *ch->placed_uv);
            ch->faces = ARENA_ALLOC(arena, 3 * nf * sizeof *ch->faces);
            for (int v = va; v <= vb; v++) for (int u = ua; u <= ub; u++) {
                size_t i = (size_t)(v - va) * w + (size_t)(u - ua);
                asjt_xyz(p->sheet, u, v, perturbed, ch->xyz + 3 * i);
                ch->vid[i] = (int32_t)((p->sheet * ASJT_CUBE + (v - ASJT_CUBE * r)) * ASJT_CUBE + (u - ASJT_CUBE * c));
                asjt_point(p, u, v, &rng, ch->placed_uv + 2 * i);
                ch->uv[2 * i] = (float)ch->placed_uv[2 * i];
                ch->uv[2 * i + 1] = (float)ch->placed_uv[2 * i + 1];
            }
            size_t f = 0;
            for (size_t y = 0; y + 1 < h; y++) for (size_t x = 0; x + 1 < w; x++) {
                int32_t k00 = (int32_t)(y * w + x), k10 = k00 + 1, k01 = k00 + (int32_t)w, k11 = k01 + 1;
                int32_t *t = ch->faces + 6 * f++;
                t[0] = k00; t[1] = k10; t[2] = k11; t[3] = k00; t[4] = k11; t[5] = k01;
            }
            region[n_charts++] = p->region;
        }
    }
    AsmRun run;
    memset(&run, 0, sizeof run);
    run.arena = arena; run.pile = pile; run.n_cubes = n_cubes; run.charts = charts; run.n_charts = run.cap_charts = n_charts;
    run.cube_size = ASJT_CUBE;
    if (AsmField_write_run(&run, dir)) goto done;
    snprintf(path, sizeof path, "%s/proposal.asr", dir);
    if (AsmStore_write_run(path, &run)) goto done;
    {
        MeshPileEntry *back = NULL;
        size_t n_back = 0;
        double size_back = 0.0;
        if (AsmStore_read_pile(path, arena, &back, &n_back, &size_back) || n_back != n_cubes || size_back != ASJT_CUBE ||
            memcmp(back, pile, n_cubes * sizeof *pile)) goto done;
    }
    snprintf(path, sizeof path, "%s/region_pack.csv", dir);
    FILE *fp = fopen(path, "wb");
    if (!fp) goto done;
    int ok = fputs("chart,protected_region,du,dv\n", fp) >= 0;
    for (size_t c = 0; c < n_charts && ok; c++) ok = fprintf(fp, "%zu,%d,0,0\n", c, region[c]) >= 0;
    if (fclose(fp)) ok = 0;
    if (ok) rc = 0;
done:
    Arena_dispose(&arena);
    return rc;
}

static int asjt_same_file(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = fa && fb;
    while (same) {
        int ca = fgetc(fa), cb = fgetc(fb);
        if (ca != cb) same = 0;
        if (ca == EOF) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

static const AsjEdge *asjt_edge(const AsjJoinResult *r, int seg_a, int pa, int pb)
{
    for (size_t k = 0; k < r->n_edges; k++)
        if (r->edges[k].seg_a == seg_a && r->edges[k].piece_a == pa && r->edges[k].piece_b == pb) return r->edges + k;
    return NULL;
}

static int asjt_end_to_end(void)
{
    /* Sheet 0 (x = 1), sheet 1 (x = 6) and sheet 2 (x = 11), each the grid z = v, y = u; cubes 16 vox; A holds rows
     * 0-2, B rows 1-3, sharing rows z 16 and 32. In A: piece 0 = sheet 0 in two charts per cube where they meet at u 60
     * (a cut inside a piece); pieces 1 (mirrored) and 2 = sheet 1 cut at u 120; piece 3 = a strip of sheet 2. In B:
     * piece 0 = sheet 0; pieces 1 and 2 = sheet 1 cut at v 32, piece 2's layout jumping 12 vox from u 120 on (so the
     * four joins of sheet 1 form a cycle the layout cannot satisfy); piece 3 = a two-vertex sliver of sheet 0 at v 40
     * (a pair matched along a line); piece 4 = a 5 x 8 patch of sheet 2 (too few matches). B lacks cube (row 1, col 14)
     * and reads cube (row 2, col 0) from a different mesh. */
    static const AsjtPiece pa[] = {
        {0, 0, 0, 60, 0, 47, 0, 0.5, 100.0, -50.0, -1, 0.0},
        {0, 0, 60, 239, 0, 47, 0, 0.5, 100.0, -50.0, -1, 0.0},
        {1, 1, 0, 120, 0, 47, 1, -0.3, 500.0, 20.0, -1, 0.0},
        {2, 1, 120, 239, 0, 47, 0, 1.1, -300.0, 80.0, -1, 0.0},
        {3, 2, 0, 9, 0, 47, 0, 0.0, 0.0, 0.0, -1, 0.0},
    };
    static const AsjtPiece pb[] = {
        {0, 0, 0, 239, 16, 63, 0, -0.7, 40.0, 900.0, -1, 0.0},
        {1, 1, 0, 239, 16, 31, 0, 0.2, 1000.0, -100.0, -1, 0.0},
        {2, 1, 0, 239, 32, 63, 0, 2.0, -50.0, -60.0, 120, 12.0},
        {3, 0, 0, 239, 40, 41, 0, -0.7, 40.0, 900.0, -1, 0.0},
        {4, 2, 0, 4, 16, 23, 0, 0.4, 7.0, 7.0, -1, 0.0},
    };
    const AsjtSegment sa = {0, 2, -1, -1, -1, -1, pa, (int)(sizeof pa / sizeof *pa)};
    const AsjtSegment sb = {1, 3, 1, 14, 2, 0, pb, (int)(sizeof pb / sizeof *pb)};
    char base[1024], a[1100], b[1100], ea[1100], eb[1100], j1[1100], j2[1100], x1[1300], x2[1300], tampered[1300];
    AsjJoinResult r1, r2;
    AsjExportStats st[2];
    int bad = ves_selftest_dir(base, sizeof base, "segment_join") != 0;
    memset(&r1, 0, sizeof r1);
    memset(&r2, 0, sizeof r2);
    snprintf(a, sizeof a, "%s/seg_a", base); snprintf(b, sizeof b, "%s/seg_b", base);
    snprintf(ea, sizeof ea, "%s/export_a", base); snprintf(eb, sizeof eb, "%s/export_b", base);
    snprintf(j1, sizeof j1, "%s/join_ab", base); snprintf(j2, sizeof j2, "%s/join_ba", base);
    if (!bad) bad = asjt_segment(a, &sa, 11u) || asjt_segment(b, &sb, 23u);
    if (!bad) {
        snprintf(x1, sizeof x1, "%s/proposal.asr", a);
        snprintf(x2, sizeof x2, "%s/proposal.asr", b);
        bad = asj_export(a, x1, ea, st) || asj_export(b, x2, eb, st + 1);
    }
    /* every band vertex certified against its mesh; the bands are rows z 0,16 / 16,32 (A) and 16,32 / 32,48 (B) */
    if (!bad) bad = st[0].certify[1].certified != st[0].band[1].n || st[1].certify[0].certified != st[1].band[0].n ||
                    st[0].certify[1].uncertified || st[0].band[1].row_z[0] != 16 || st[0].band[1].row_z[1] != 32 ||
                    st[1].band[0].row_z[0] != 16 || st[1].band[0].row_z[1] != 32 || st[0].band[0].row_z[0] != 0 ||
                    st[1].band[1].row_z[1] != 48 || st[0].unlabelled || st[1].unlabelled;
    const char *in_ab[2] = {ea, eb}, *in_ba[2] = {eb, ea};
    if (!bad) bad = asj_join(j1, 2, in_ab, &r1) || asj_join(j2, 2, in_ba, &r2);
    if (!bad) {
        /* the seven piece pairs, their verdicts and match counts (A 0 = the lower segment) */
        static const struct { int pa, pb, verdict, parity; size_t matches; } want[] = {
            {0, 0, ASJ_JOINED, 1, 7200}, {0, 3, ASJ_DEGENERATE, 1, 450}, {1, 1, ASJ_JOINED, -1, 1936},
            {1, 2, ASJ_JOINED, -1, 1680}, {2, 1, ASJ_JOINED, 1, 1664}, {2, 2, ASJ_JOINED, 1, 1920},
            {3, 4, ASJ_TOO_FEW, 1, 40},
        };
        bad |= r1.n_edges != sizeof want / sizeof *want || r1.n_boundaries != 1;
        for (size_t k = 0; k < sizeof want / sizeof *want && !bad; k++) {
            const AsjEdge *e = asjt_edge(&r1, 0, want[k].pa, want[k].pb);
            if (!e || e->verdict != want[k].verdict || e->matches != want[k].matches || e->fit.parity != want[k].parity) {
                fprintf(stderr, "  segment join pair (%d, %d): %s, %zu matches, parity %d (want %s, %zu, %d)\n", want[k].pa,
                        want[k].pb, e ? asj_verdict_name[e->verdict] : "missing", e ? e->matches : 0, e ? e->fit.parity : 0,
                        asj_verdict_name[want[k].verdict], want[k].matches, want[k].parity);
                bad = 1;
            }
            /* a fit's own RMS from its sums */
            if (e && e->fit.n && !(fabs(asj_rms_under(&e->fit, e->fit.m, e->fit.t) - e->fit.rms) <= 1e-6 * (1.0 + e->fit.rms))) bad = 1;
        }
        /* the one tear: sheet 1's cycle closes on (1, 2), 12 vox off */
        const AsjEdge *tear = asjt_edge(&r1, 0, 1, 2);
        bad |= r1.n_tears != 1 || !tear || tear->tear != 1 || tear->tree || !(tear->composed_rms > 8.0);
        /* (0, 0) recovers B0's frame from A0's: b = R(-0.7) R(0.5)^T (a - t_A) + t_B */
        const AsjEdge *e00 = asjt_edge(&r1, 0, 0, 0);
        if (e00) {
            double th = -0.7 - 0.5, c = cos(th), s = sin(th), ta0 = 100.0, ta1 = -50.0;
            double t0 = 40.0 - (c * ta0 - s * ta1), t1 = 900.0 - (s * ta0 + c * ta1);
            double err = fabs(e00->fit.m[0] - c) + fabs(e00->fit.m[1] + s) + fabs(e00->fit.m[2] - s) + fabs(e00->fit.m[3] - c);
            bad |= !(err < 1e-3) || !(fabs(e00->fit.t[0] - t0) < 0.05) || !(fabs(e00->fit.t[1] - t1) < 0.05) || !(e00->fit.rms < 0.2);
        }
        /* components: {A0, B0}, {A1, A2, B1, B2}, and A3, B3, B4 alone */
        bad |= r1.n_components != 5 || r1.component[r1.node0[0] + 1] != r1.component[r1.node0[1] + 2] ||
               r1.component[r1.node0[0] + 2] != r1.component[r1.node0[1] + 1] ||
               r1.component[r1.node0[0] + 0] != r1.component[r1.node0[1] + 0] ||
               r1.component[r1.node0[0] + 0] == r1.component[r1.node0[1] + 3];
        /* the layout puts A0 and B0 on each other: a point of B0 mapped into the component frame is where A0's copy of it
         * lies (to the noise) */
        {
            const double *ga = r1.transform + 6 * r1.node0[0], *gb = r1.transform + 6 * r1.node0[1];
            const AsjtPiece *qa = pa, *qb = pb;
            int u = 200, v = 30;
            double pa_uv[2], pb_uv[2];
            double ca = cos(qa->theta), sa_ = sin(qa->theta), cb = cos(qb->theta), sb_ = sin(qb->theta);
            pa_uv[0] = ca * u - sa_ * v + qa->tu; pa_uv[1] = sa_ * u + ca * v + qa->tv;
            pb_uv[0] = cb * u - sb_ * v + qb->tu; pb_uv[1] = sb_ * u + cb * v + qb->tv;
            double xa0 = ga[0] * pa_uv[0] + ga[1] * pa_uv[1] + ga[4], xa1 = ga[2] * pa_uv[0] + ga[3] * pa_uv[1] + ga[5];
            double xb0 = gb[0] * pb_uv[0] + gb[1] * pb_uv[1] + gb[4], xb1 = gb[2] * pb_uv[0] + gb[3] * pb_uv[1] + gb[5];
            bad |= !(hypot(xa0 - xb0, xa1 - xb1) < 0.1);
        }
        /* the boundary's accounting */
        const AsjBoundary *x = r1.boundary;
        bad |= x->mismatch_cubes != 1 || x->mismatch_pairs != 544 || x->cube_absent[0] != 512 || x->vertex_absent[0] != 280 ||
               x->mismatched[0] != 512 || x->cube_absent[1] != 0 || x->vertex_absent[1] != 0 || x->vertices[1] != 15368;
        if (bad) fprintf(stderr, "  segment join boundary: mismatch %llu pairs in %llu cubes, cube absent %llu/%llu, vertex absent "
                                 "%llu/%llu, mismatched %llu, upper band %llu\n", (unsigned long long)x->mismatch_pairs,
                         (unsigned long long)x->mismatch_cubes, (unsigned long long)x->cube_absent[0],
                         (unsigned long long)x->cube_absent[1], (unsigned long long)x->vertex_absent[0],
                         (unsigned long long)x->vertex_absent[1], (unsigned long long)x->mismatched[0],
                         (unsigned long long)x->vertices[1]);
        /* the inputs in either order: the same bytes */
        static const char *const tables[] = {"cross_joins.csv", "boundaries.csv", "boundary_pieces.csv", "layout.csv",
                                             "components.csv", "tears.csv"};
        for (size_t k = 0; k < sizeof tables / sizeof *tables; k++) {
            snprintf(x1, sizeof x1, "%s/%s", j1, tables[k]);
            snprintf(x2, sizeof x2, "%s/%s", j2, tables[k]);
            if (!asjt_same_file(x1, x2)) { fprintf(stderr, "  segment join: %s differs with the inputs swapped\n", tables[k]); bad = 1; }
        }
    }
    /* (2026-11-19, lqa26) refined vertices: every 7th of A's vertices given source vertex -1 (as exact refinement marks the
     * vertices it adds) exports unkeyed -- counted, out of the bands, every band membership either keyed or counted -- and A0
     * still joins B0; a source vertex of -2 is still refused.  A's labels are put back for the check below. */
    if (!bad) {
        char svp[1300], er[1300], ex[1300], j3[1300];
        snprintf(svp, sizeof svp, "%s/stage6_repaired_source_vertex.i32", a);
        snprintf(er, sizeof er, "%s/export_a_refined", base);
        snprintf(ex, sizeof ex, "%s/export_a_negative", base);
        snprintf(j3, sizeof j3, "%s/join_refined", base);
        snprintf(x1, sizeof x1, "%s/proposal.asr", a);
        FILE *f = fopen(svp, "rb");
        long bytes = -1;
        if (f && !fseek(f, 0, SEEK_END)) bytes = ftell(f);
        size_t n = bytes > 0 ? (size_t)bytes / sizeof(int32_t) : 0, marked = 0;
        int32_t *orig = n ? (int32_t *)malloc(n * sizeof *orig) : NULL, *sv = n ? (int32_t *)malloc(n * sizeof *sv) : NULL;
        int refined_ok = 0, refusal_ok = 0, restored = 0;
        if (f && orig && sv && !fseek(f, 0, SEEK_SET) && fread(orig, sizeof *orig, n, f) == n) {
            fclose(f); f = NULL;
            memcpy(sv, orig, n * sizeof *sv);
            for (size_t k = 0; k < n; k += 7) { sv[k] = -1; marked++; }
            FILE *w = fopen(svp, "wb");
            int wrote = w && fwrite(sv, sizeof *sv, n, w) == n;
            if (w && fclose(w)) wrote = 0;
            AsjExportStats t;
            memset(&t, 0, sizeof t);
            if (wrote && !asj_export(a, x1, er, &t))
                refined_ok = t.refined == marked && t.refined_band > 0 &&
                             t.band[0].n + t.band[1].n + t.refined_band == st[0].band[0].n + st[0].band[1].n &&
                             t.certify[0].certified == t.band[0].n && t.certify[1].certified == t.band[1].n;
            if (refined_ok) {
                AsjJoinResult r3;
                memset(&r3, 0, sizeof r3);
                const char *in3[2] = {er, eb};
                refined_ok = !asj_join(j3, 2, in3, &r3);
                const AsjEdge *e = refined_ok ? asjt_edge(&r3, 0, 0, 0) : NULL;
                refined_ok = refined_ok && e && e->verdict == ASJ_JOINED;
                asj_result_free(&r3);
            }
            sv[0] = -2;
            w = fopen(svp, "wb");
            wrote = w && fwrite(sv, sizeof *sv, n, w) == n;
            if (w && fclose(w)) wrote = 0;
            AsjExportStats t2;
            refusal_ok = wrote && asj_export(a, x1, ex, &t2) != 0;
            w = fopen(svp, "wb");
            restored = w && fwrite(orig, sizeof *orig, n, w) == n;
            if (w && fclose(w)) restored = 0;
            fprintf(stderr, "  segment join refined vertices (2026-11-19, lqa26): %zu of %zu vertices marked -1 exported unkeyed "
                            "(%zu, %zu band memberships counted), A0 and B0 still joined %s; a source vertex of -2 refused %s\n",
                    marked, n, t.refined, t.refined_band, refined_ok ? "ok" : "FAIL", refusal_ok ? "ok" : "FAIL");
        }
        if (f) fclose(f);
        free(orig); free(sv);
        bad = !refined_ok || !refusal_ok || !restored;
    }
    /* a mesh file changed after the assembly: the export refuses */
    if (!bad) {
        snprintf(tampered, sizeof tampered, "%s/mesh/z00016_y00080_x00000.vmesh", a);
        snprintf(x1, sizeof x1, "%s/proposal.asr", a);
        snprintf(x2, sizeof x2, "%s/export_a_tampered", base);
        AsjExportStats t;
        bad = asjt_cube_mesh(tampered, 1, 5, 0, 1.0) || !asj_export(a, x1, x2, &t);
    }
    asj_result_free(&r1);
    asj_result_free(&r2);
    if (!bad) ves_selftest_clean(base);
    fprintf(stderr, "  segment join end to end (export, certification, match, fits, tear, layout, input order, (lqa26) refined "
                    "vertices unkeyed, a changed mesh refused): %s\n", bad ? "FAIL" : "ok");
    return bad;
}

#include "asm_assembly_merge.inc"

int AsmSegJoin_selftest(void)
{
    int fails = asj_fit_selftest();
    fails += asjt_end_to_end();
    fails += AsmMerge_selftest();
    return fails;
}
