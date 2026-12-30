/* roll_cut.c -- cut the pieces of a packed strip where they change layer (see roll_cut.h). */

#include "roll_cut.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/kdtree.h"
#include "../common/pipeline_constants.h"
#include "../common/tile_pyramid.h"
#include "roll_table.h"

enum { CELL = UNROLL_CELL_PX, STRIPE = 4 * PLAN_TILE };

static int fail(const char *what)
{
    fprintf(stderr, "roll_cut: %s\n", what);
    return -1;
}

/* ---------------------------------------------------------------- the parts */

/* A piece of the new table: which part of which old piece it is, and its number. */
typedef struct Part { int32_t old, part, turn; } Part;

typedef struct Parts {
    Part      *part;                    /* the old pieces, each its largest part, then the other parts */
    int32_t    n;
    int32_t   *count;                   /* per old piece: its parts */
    RollPatch *patch;                   /* as in the table, with their new piece and its number */
    int32_t   *of;                      /* per measured point: its new piece */
} Parts;

typedef struct Known { int32_t piece, angle, height, turn; float psi, z; } Known;       /* a patch */

static int by_cell(const void *pa, const void *pb)
{
    const Known *a = pa, *b = pb;
    if (a->piece != b->piece) return a->piece < b->piece ? -1 : 1;
    if (a->angle != b->angle) return a->angle < b->angle ? -1 : 1;
    return a->height < b->height ? -1 : a->height > b->height;
}

/* The number at a point of a piece: that of its cell, or where the cell has no patch that of the piece's nearest patch. */
static int32_t number_at(const Known *k, size_t n, int32_t piece, float psi, float z)
{
    const Known at = {piece, (int32_t)floor(psi * ROLL_TURNS_CELLS), (int32_t)floor(z / ROLL_TURNS_CELL_VOX), 0, psi, z};
    const Known *same = bsearch(&at, k, n, sizeof *k, by_cell);
    size_t lo = 0, hi = n;
    double least = INFINITY;
    if (same) return same->turn;
    while (lo < hi) {                                       /* the first patch of the piece */
        const size_t mid = lo + (hi - lo) / 2;
        if (k[mid].piece < piece) lo = mid + 1;
        else hi = mid;
    }
    int32_t turn = ROLL_NO_TURN;
    for (; lo < n && k[lo].piece == piece; lo++) {
        const double a = (k[lo].psi - psi) * ROLL_TURNS_CELLS, h = (k[lo].z - z) / ROLL_TURNS_CELL_VOX, d = a * a + h * h;
        if (d < least) {
            least = d;
            turn = k[lo].turn;
        }
    }
    return turn;
}

/* The cells of a piece with one number. */
typedef struct Share { int32_t piece, turn; double area; int32_t shown, index; } Share;         /* shown: a measured point lies there */

static int by_share(const void *pa, const void *pb)
{
    const Share *a = pa, *b = pb;
    if (a->piece != b->piece) return a->piece < b->piece ? -1 : 1;
    if (a->turn != b->turn) return a->turn < b->turn ? -1 : 1;
    return a->area < b->area ? -1 : a->area > b->area;      /* a fixed order, so sums do not depend on the sort */
}

static int32_t share_with(const Share *s, const int32_t *first, int32_t piece, int32_t turn)
{
    int32_t i = first[piece];
    while (s[i].turn != turn) i++;
    return i;
}

/* Parts of the pieces by the numbers of their patches.  Cells without a number, or that no measured point shows, stay with the
 * largest part. */
static int find_parts(Arena_T arena, const PlanInput *in, const int32_t *turn, Parts *out)
{
    const int32_t n_pieces = (int32_t)in->n_pieces, n_patches = (int32_t)in->n_patches;
    int32_t n = 0;
    Known *k = ARENA_ALLOC(arena, (in->n_patches + 1) * sizeof *k);
    Share *s = ARENA_ALLOC(arena, (in->n_patches + 1) * sizeof *s);
    int32_t *first = ARENA_CALLOC(arena, in->n_pieces + 1, sizeof *first);
    out->of = ARENA_ALLOC(arena, (in->n_samples + 1) * sizeof *out->of);
    out->patch = ARENA_ALLOC(arena, (in->n_patches + 1) * sizeof *out->patch);
    out->part = ARENA_CALLOC(arena, in->n_pieces + in->n_patches, sizeof *out->part);
    out->count = ARENA_CALLOC(arena, in->n_pieces, sizeof *out->count);
    out->n = n_pieces;
    for (int32_t i = 0; i < n_patches; i++) {
        const RollPatch *a = &in->patch[i];
        k[i] = (Known){a->piece, (int32_t)floor(a->psi * ROLL_TURNS_CELLS), (int32_t)floor(a->z / ROLL_TURNS_CELL_VOX), turn[i], a->psi, a->z};
        s[i] = (Share){a->piece, turn[i], a->area, 0, 0};
    }
    qsort(k, in->n_patches, sizeof *k, by_cell);
    qsort(s, in->n_patches, sizeof *s, by_share);
    for (int32_t i = 0; i < n_patches; i++) {
        if (n > 0 && s[n - 1].piece == s[i].piece && s[n - 1].turn == s[i].turn) s[n - 1].area += s[i].area;
        else s[n++] = s[i];
    }
    for (int32_t i = 0; i < n; i++) first[s[i].piece + 1]++;
    for (int32_t i = 0; i < n_pieces; i++) {
        if (first[i + 1] == 0) return fail("a piece without a patch");
        first[i + 1] += first[i];
    }
    const int64_t n_samples = (int64_t)in->n_samples;
    int64_t at = 0;
#pragma omp parallel for schedule(static) num_threads(TILE_PYRAMID_THREADS)
    for (at = 0; at < n_samples; at++) {
        const size_t i = (size_t)at;
        const PlanSample *a = &in->sample[i];
        out->of[i] = share_with(s, first, a->piece, number_at(k, in->n_patches, a->piece, a->psi, a->z));
    }
    for (size_t i = 0; i < in->n_samples; i++) s[out->of[i]].shown = s[out->of[i]].turn != ROLL_NO_TURN;
    for (int32_t i = 0; i < n_pieces; i++) {
        int32_t largest = first[i];
        for (int32_t j = first[i] + 1; j < first[i + 1]; j++)
            if (s[j].shown > s[largest].shown || (s[j].shown == s[largest].shown && s[j].area > s[largest].area)) largest = j;
        out->part[i] = (Part){i, 0, s[largest].turn};
        out->count[i] = 1;
        for (int32_t j = first[i]; j < first[i + 1]; j++) {
            s[j].index = i;
            if (j == largest || !s[j].shown) continue;
            out->part[out->n] = (Part){i, out->count[i]++, s[j].turn};
            s[j].index = out->n++;
        }
    }
    for (size_t i = 0; i < in->n_samples; i++) out->of[i] = s[out->of[i]].index;
    for (int32_t i = 0; i < n_patches; i++) {
        out->patch[i] = in->patch[i];
        out->patch[i].piece = s[share_with(s, first, in->patch[i].piece, turn[i])].index;
        out->patch[i].own = out->part[out->patch[i].piece].turn;
    }
    return 0;
}

/* ---------------------------------------------------------------- where on a piece its parts lie */

typedef struct Raster {                 /* the parts of a piece in cells of UNROLL_CELL_PX of the piece as shown */
    double   u0, v0, co, si;            /* its corner; how the piece stands on the old strip */
    int32_t  w, h;
    int32_t *index;                     /* piece in the new table; NULL = the piece stays whole */
} Raster;

static int32_t part_at(const Raster *r, double u, double v)
{
    const double x = floor((u - r->u0) / CELL), y = floor((v - r->v0) / CELL);
    const int32_t i = x < 0.0 ? 0 : x >= r->w ? r->w - 1 : (int32_t)x, j = y < 0.0 ? 0 : y >= r->h ? r->h - 1 : (int32_t)y;
    return r->index[(size_t)j * (size_t)r->w + (size_t)i];
}

/* Samples s[order[0..n)] of one piece, of which index[] says to which new piece they go. */
static void draw_raster(Arena_T arena, const PlanSample *s, const int32_t *order, size_t n, const int32_t *index, Raster *r)
{
    double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
    for (size_t i = 0; i < n; i++) {
        const double q[2] = {s[order[i]].u, s[order[i]].v};
        for (int d = 0; d < 2; d++) {
            if (q[d] < lo[d]) lo[d] = q[d];
            if (q[d] > hi[d]) hi[d] = q[d];
        }
    }
    r->u0 = lo[0];
    r->v0 = lo[1];
    r->w = (int32_t)floor((hi[0] - lo[0]) / CELL) + 1;
    r->h = (int32_t)floor((hi[1] - lo[1]) / CELL) + 1;
    r->index = ARENA_ALLOC(arena, (size_t)r->w * (size_t)r->h * sizeof *r->index);
    const Arena_Mark mark = Arena_save(arena);
    float *point = ARENA_ALLOC(arena, 3 * n * sizeof *point);
    for (size_t i = 0; i < n; i++) {
        point[3 * i] = (float)(s[order[i]].u - lo[0]);
        point[3 * i + 1] = (float)(s[order[i]].v - lo[1]);
        point[3 * i + 2] = 0.0f;
    }
    const KDTree_T tree = KDTree_new(arena, point, n);
    const int32_t rows = r->h;
    int32_t y = 0;
#pragma omp parallel for schedule(static) num_threads(TILE_PYRAMID_THREADS)
    for (y = 0; y < rows; y++)
        for (int32_t x = 0; x < r->w; x++) {
            const float q[3] = {((float)x + 0.5f) * CELL, ((float)y + 0.5f) * CELL, 0.0f};
            float d = 0.0f;
            r->index[(size_t)y * (size_t)r->w + (size_t)x] = index[order[KDTree_nearest(tree, q, &d)]];
        }
    Arena_restore(arena, mark);
}

/* A raster for every piece that is cut. */
static Raster *draw_rasters(Arena_T arena, const PlanInput *in, const Parts *p)
{
    Raster *r = ARENA_CALLOC(arena, in->n_pieces, sizeof *r);
    int32_t *order = ARENA_ALLOC(arena, (in->n_samples + 1) * sizeof *order);
    size_t *first = ARENA_CALLOC(arena, in->n_pieces + 2, sizeof *first);
    for (size_t i = 0; i < in->n_samples; i++) first[in->sample[i].piece + 2]++;
    for (size_t i = 0; i < in->n_pieces; i++) first[i + 2] += first[i + 1];
    for (size_t i = 0; i < in->n_samples; i++) order[first[in->sample[i].piece + 1]++] = (int32_t)i;    /* leaves first[piece] at its start */
    for (size_t i = 0; i < in->n_pieces; i++) {
        if (p->count[i] == 1) continue;
        draw_raster(arena, in->sample, order + first[i], first[i + 1] - first[i], p->of, &r[i]);
        r[i].co = cos(in->piece[i].angle);
        r[i].si = sin(in->piece[i].angle);
    }
    return r;
}

/* ---------------------------------------------------------------- the owner page */

typedef struct Page {
    const PlanInput *in;
    const Raster    *raster;
    const Part      *part;
    int32_t   row_h, width;
    size_t   *slot;                     /* per code of a piece that is cut: the count of its pixels on part 0, then 1 ... */
    uint64_t *count;
    int       bad;
    int32_t   top;                      /* second pass: the lines from here on */
    uint16_t *line;
} Page;

static int own_code(const PlanInput *in, int32_t code) { return in->owner[code].id == in->piece[in->owner[code].piece].id; }

static const PlanRow *row_at(const Page *p, int32_t y)
{
    for (size_t r = 0; r < p->in->n_rows; r++) if (y >= p->in->row[r].top && y < p->in->row[r].top + p->row_h) return &p->in->row[r];
    return NULL;
}

/* The new piece of a pixel of old piece i. */
static int32_t part_of_pixel(const Page *p, int32_t i, const PlanRow *row, int32_t x, int32_t y)
{
    const PlanPiece *a = &p->in->piece[i];
    const Raster *r = &p->raster[i];
    const double dx = (double)x + 0.5 - row->left + row->start - a->x, dy = (double)y + 0.5 - row->top - a->y;
    return part_at(r, a->u + r->co * dx + r->si * dy, a->v - r->si * dx + r->co * dy);
}

static void add_run(Page *p, size_t at, uint64_t run)
{
    if (run == 0) return;
#pragma omp atomic
    p->count[at] += run;
}

/* First pass: how much of every code lies on which part; of the piece's own papyrus only what is measured. */
static void count_tile(void *ctx, int32_t x, int32_t y, int32_t w, int32_t h, const uint8_t *const *px)
{
    Page *p = ctx;
    const uint16_t *v = (const uint16_t *)(const void *)px[0];
    int bad = 0;
    for (int32_t j = 0; j < h; j++) {
        const PlanRow *row = row_at(p, y + j);
        size_t at = 0;
        uint64_t run = 0;
        for (int32_t i = 0; i < w; i++) {
            const uint16_t c = v[(size_t)j * PLAN_TILE + (size_t)i];
            const int32_t code = c & PLAN_CODE_MASK, known = c != 0 && row && (size_t)code < p->in->n_owners && p->in->owner[code].piece >= 0;
            if (c == 0) continue;
            if (!known) {
                bad = 1;
                continue;
            }
            const int32_t piece = p->in->owner[code].piece;
            if (!p->raster[piece].index || (own_code(p->in, code) && c >> PLAN_CLASS_SHIFT != PLAN_MEASURED)) continue;
            const size_t now = p->slot[code] + (size_t)p->part[part_of_pixel(p, piece, row, x + i, y + j)].part;
            if (now != at) {
                add_run(p, at, run);
                at = now;
                run = 0;
            }
            run++;
        }
        add_run(p, at, run);
    }
    if (bad) {
#pragma omp atomic
        p->bad += 1;
    }
}

/* Second pass: the other parts get codes of their own, after the old ones. */
static void recode_tile(void *ctx, int32_t x, int32_t y, int32_t w, int32_t h, const uint8_t *const *px)
{
    const Page *p = ctx;
    const uint16_t *v = (const uint16_t *)(const void *)px[0];
    for (int32_t j = 0; j < h; j++) {
        const PlanRow *row = row_at(p, y + j);
        uint16_t *out = p->line + (size_t)(y + j - p->top) * (size_t)p->width + (size_t)x;
        for (int32_t i = 0; i < w; i++) {
            uint16_t c = v[(size_t)j * PLAN_TILE + (size_t)i];
            const int32_t code = c & PLAN_CODE_MASK, piece = c ? p->in->owner[code].piece : 0;
            if (c && p->raster[piece].index && own_code(p->in, code)) {
                const int32_t to = part_of_pixel(p, piece, row, x + i, y + j);
                if (to != piece) c = (uint16_t)((size_t)to - p->in->n_pieces + p->in->n_owners + ((size_t)(c >> PLAN_CLASS_SHIFT) << PLAN_CLASS_SHIFT));
            }
            out[i] = c;
        }
    }
}

static int recode_page(Arena_T arena, Page *p, const char *owner_page, const char *out, int32_t height, FILE *log)
{
    TilePyramid_T t = NULL;
    int ok = TilePyramid_open(arena, out, p->width, height, 2, PLAN_TILE, "", &t) == 0;
    p->line = ARENA_ALLOC(arena, (size_t)STRIPE * (size_t)p->width * sizeof *p->line);
    for (int32_t y = 0; ok && y < height; y += STRIPE) {
        const int32_t end = y + STRIPE < height ? y + STRIPE : height;
        p->top = y;
        ok = TilePyramid_each(&owner_page, 1, y, end, recode_tile, p) == 0 &&
             TilePyramid_lines(t, (const uint8_t *)p->line, end - y, (size_t)p->width * sizeof *p->line) == 0;
        if (log && y / STRIPE % 8 == 0) {
            fprintf(log, "[orch] status owner page line %d of %d\n", end, height);
            fflush(log);
        }
    }
    if (t && TilePyramid_close(&t) != 0) ok = 0;
    return ok ? 0 : fail("the new owner page cannot be written");
}

/* ---------------------------------------------------------------- the new table */

/* The largest part keeps the centre of its piece; that of another part is the middle of its points. */
static PlanPiece *new_pieces(Arena_T arena, const PlanInput *in, const Parts *p, const Page *page)
{
    PlanPiece *out = ARENA_ALLOC(arena, (size_t)p->n * sizeof *out);
    double (*sum)[3] = ARENA_CALLOC(arena, p->n, sizeof *sum), *all = ARENA_CALLOC(arena, in->n_pieces, sizeof *all);
    size_t *own = ARENA_CALLOC(arena, in->n_pieces, sizeof *own);
    for (size_t c = 0; c < in->n_owners; c++) if (in->owner[c].piece >= 0 && own_code(in, (int32_t)c)) own[in->owner[c].piece] = page->slot[c];
    for (size_t i = 0; i < in->n_samples; i++) {
        double *s = sum[p->of[i]];
        s[0] += in->sample[i].u;
        s[1] += in->sample[i].v;
        s[2] += 1.0;
    }
    for (int32_t i = 0; i < p->n; i++) all[p->part[i].old] += (double)page->count[own[p->part[i].old] + (size_t)p->part[i].part];
    for (int32_t i = 0; i < p->n; i++) {
        const int32_t old = p->part[i].old;
        const PlanPiece *a = &in->piece[old];
        out[i] = *a;
        if (p->count[old] == 1) continue;
        if (all[old] > 0.0) out[i].area = (float)(a->area * (double)page->count[own[old] + (size_t)p->part[i].part] / all[old]);
        if (i == old) continue;
        const Raster *r = &page->raster[old];
        const double u = sum[i][0] / sum[i][2], v = sum[i][1] / sum[i][2], du = u - a->u, dv = v - a->v;
        out[i].u = (float)u;
        out[i].v = (float)v;
        out[i].x = (float)(a->x + r->co * du - r->si * dv);
        out[i].y = (float)(a->y + r->si * du + r->co * dv);
    }
    return out;
}

/* The codes of the new page: a body that is attached goes with the part that has most of it. */
static PlanOwner *new_owners(Arena_T arena, const PlanInput *in, const Parts *p, const Page *page)
{
    PlanOwner *out = ARENA_ALLOC(arena, (in->n_owners + (size_t)p->n - in->n_pieces) * sizeof *out);
    int32_t *next = ARENA_ALLOC(arena, (size_t)p->n * sizeof *next), *head = ARENA_ALLOC(arena, in->n_pieces * sizeof *head);
    memcpy(out, in->owner, in->n_owners * sizeof *out);
    for (size_t i = 0; i < in->n_pieces; i++) head[i] = -1;
    for (int32_t i = p->n - 1; i >= 0; i--) {               /* the parts of every old piece, in order */
        next[i] = head[p->part[i].old];
        head[p->part[i].old] = i;
        if ((size_t)i >= in->n_pieces) out[in->n_owners + (size_t)i - in->n_pieces] = (PlanOwner){in->piece[p->part[i].old].id, i};
    }
    for (size_t c = 0; c < in->n_owners; c++) {
        const int32_t old = in->owner[c].piece;
        if (old < 0 || p->count[old] == 1 || own_code(in, (int32_t)c)) continue;
        uint64_t most = 0;
        for (int32_t i = head[old]; i >= 0; i = next[i]) {
            const uint64_t n = page->count[page->slot[c] + (size_t)p->part[i].part];
            if (n <= most) continue;
            most = n;
            out[c].piece = i;
        }
    }
    return out;
}

/* ---------------------------------------------------------------- what was cut */

typedef struct Seam { int32_t piece, a, b, joins; double length, z0, z1, psi0, psi1; } Seam;    /* between two new pieces */

static int by_seam(const void *pa, const void *pb)
{
    const Seam *a = pa, *b = pb;
    if (a->piece != b->piece) return a->piece < b->piece ? -1 : 1;
    if (a->a != b->a) return a->a < b->a ? -1 : 1;
    if (a->b != b->b) return a->b < b->b ? -1 : 1;
    return a->length < b->length ? -1 : a->length > b->length;
}

/* One line for every two parts that were joined. */
static int write_list(Arena_T arena, const char *path, const PlanInput *in, const Parts *p, const RollTorn *torn, size_t n)
{
    Seam *s = ARENA_ALLOC(arena, (n + 1) * sizeof *s);
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        const RollPatch *a = &p->patch[torn[i].a], *b = &p->patch[torn[i].b];
        const int swap = p->part[a->piece].part > p->part[b->piece].part;
        const double z = 0.5 * ((double)a->z + b->z), psi = 0.5 * ((double)a->psi + b->psi);
        s[i] = (Seam){p->part[a->piece].old, swap ? b->piece : a->piece, swap ? a->piece : b->piece, 1, torn[i].length, z, z, psi, psi};
    }
    qsort(s, n, sizeof *s, by_seam);
    for (size_t i = 0; i < n; i++) {
        Seam *o = &s[m ? m - 1 : 0];
        if (m == 0 || o->a != s[i].a || o->b != s[i].b) {
            s[m++] = s[i];
            continue;
        }
        o->joins++;
        o->length += s[i].length;
        if (s[i].z0 < o->z0) o->z0 = s[i].z0;
        if (s[i].z1 > o->z1) o->z1 = s[i].z1;
        if (s[i].psi0 < o->psi0) o->psi0 = s[i].psi0;
        if (s[i].psi1 > o->psi1) o->psi1 = s[i].psi1;
    }
    FILE *f = fopen(path, "w");
    if (!f) return fail("the list of cuts cannot be written");
    fprintf(f, "id,part,whole_turns,next_part,next_whole_turns,joins_cut,length_vox,z_from,z_to,angle_from,angle_to\n");
    for (size_t i = 0; i < m; i++) {
        const Part *a = &p->part[s[i].a], *b = &p->part[s[i].b];
        fprintf(f, "%d,%d,%d,%d,%d,%d,%.0f,%.0f,%.0f,%.3f,%.3f\n", in->piece[s[i].piece].id, a->part, a->turn, b->part, b->turn, s[i].joins,
                s[i].length, s[i].z0, s[i].z1, s[i].psi0, s[i].psi1);
    }
    return fclose(f) == 0 ? 0 : fail("the list of cuts cannot be written");
}

/* The joins of the mesh inside the old pieces of which the ends came apart. */
static RollTorn *find_torn(Arena_T arena, const PlanInput *in, const Parts *p, RollCutReport *rep)
{
    RollTorn *t = ARENA_ALLOC(arena, (in->n_joins + 1) * sizeof *t);
    for (size_t i = 0; i < in->n_joins; i++) {
        const RollJoin *j = &in->join[i];
        if (j->kind != ROLL_JOIN_MESH || in->patch[j->a].piece != in->patch[j->b].piece) continue;
        rep->joins++;
        rep->length += j->length;
        if (p->patch[j->a].piece == p->patch[j->b].piece) continue;
        t[rep->torn++] = (RollTorn){j->a, j->b, j->length};
        rep->torn_length += j->length;
    }
    for (size_t i = 0; i < in->n_patches; i++) {
        rep->area += in->patch[i].area;
        rep->apart += p->part[p->patch[i].piece].part ? in->patch[i].area : 0.0;
    }
    rep->pieces = (int32_t)in->n_pieces;
    rep->parts = p->n;
    for (size_t i = 0; i < in->n_pieces; i++) rep->cut += p->count[i] > 1;
    return t;
}

int RollCut_turns(Arena_T arena, const char *table, double hold_area, const char *out, FILE *log, RollTurnsReport *report)
{
    PlanInput in;
    if (UnrollPlan_load(arena, table, &in) != 0) return -1;
    int32_t *turn = ARENA_ALLOC(arena, (in.n_patches + 1) * sizeof *turn);
    if (RollTurns_solve(arena, (int32_t)in.n_pieces, in.patch, (int32_t)in.n_patches, in.join, in.n_joins, in.layer, in.n_layers, hold_area, log, turn, report) != 0)
        return fail("the turn fit failed");
    const RollSection s = {"patch", sizeof *turn, in.n_patches, turn};
    return RollTable_save(out, &s, 1) == 0 ? 0 : fail("the numbers cannot be written");
}

int RollCut_make(Arena_T arena, const char *table, const char *owner_page, double hold_area, const char *prefix, FILE *log, RollCutReport *report)
{
    char path[3][1024];
    static const char *const end[3] = {".tab", "_owner.tif", ".csv"};
    RollCutReport rep;
    PlanInput in;
    TilePageInfo info;
    memset(&rep, 0, sizeof rep);
    if (report) *report = rep;
    for (int k = 0; k < 3; k++) if (snprintf(path[k], sizeof path[k], "%s%s", prefix, end[k]) >= (int)sizeof path[k]) return fail("the name is too long");
    if (UnrollPlan_load(arena, table, &in) != 0) return -1;
    if (in.part) return fail("the table was cut before");
    if (TilePyramid_info(owner_page, &info) != 0 || info.bytes != 2 || info.tile != PLAN_TILE) return fail("the owner page cannot be read");

    /* the parts */
    Parts parts;
    int32_t *turn = ARENA_ALLOC(arena, (in.n_patches + 1) * sizeof *turn);
    if (RollTurns_solve(arena, (int32_t)in.n_pieces, in.patch, (int32_t)in.n_patches, in.join, in.n_joins, in.layer, in.n_layers, hold_area, log, turn, &rep.turns) != 0)
        return fail("the turn fit failed");
    if (find_parts(arena, &in, turn, &parts) != 0) return -1;
    const RollTorn *torn = find_torn(arena, &in, &parts, &rep);
    if (in.n_owners + (size_t)parts.n - in.n_pieces > PLAN_CODE_MASK + 1u) return fail("more parts than the owner page has codes");

    /* where they lie on the page */
    const int32_t row_h = in.n_rows > 1 ? in.row[1].top - in.row[0].top - UNROLL_ROW_SPACE_PX : info.h;
    Page page = {&in, draw_rasters(arena, &in, &parts), parts.part, row_h, info.w, ARENA_CALLOC(arena, in.n_owners + 1, sizeof *page.slot), NULL, 0, 0, NULL};
    size_t n_slots = 0;
    for (size_t c = 0; c < in.n_owners; c++) {
        page.slot[c] = n_slots;
        if (in.owner[c].piece >= 0) n_slots += (size_t)parts.count[in.owner[c].piece];
    }
    page.count = ARENA_CALLOC(arena, n_slots + 1, sizeof *page.count);
    if (TilePyramid_each(&owner_page, 1, 0, info.h, count_tile, &page) != 0) return fail("the owner page cannot be read");
    if (page.bad) return fail("a pixel of the owner page belongs to no piece");
    if (recode_page(arena, &page, owner_page, path[1], info.h, log) != 0) return -1;

    /* the new table */
    PlanSample *sample = ARENA_ALLOC(arena, (in.n_samples + 1) * sizeof *sample);
    PlanContact *contact = ARENA_ALLOC(arena, (in.n_contacts + 1) * sizeof *contact);
    int32_t *part = ARENA_ALLOC(arena, (size_t)parts.n * sizeof *part);
    for (size_t i = 0; i < in.n_samples; i++) {
        sample[i] = in.sample[i];
        sample[i].piece = parts.of[i];
    }
    for (size_t i = 0; i < in.n_contacts; i++) {
        PlanContact *c = &contact[i];
        *c = in.contact[i];
        if (page.raster[c->p].index) c->p = part_at(&page.raster[c->p], c->pu, c->pv);
        if (page.raster[c->q].index) c->q = part_at(&page.raster[c->q], c->qu, c->qv);
    }
    for (int32_t i = 0; i < parts.n; i++) part[i] = parts.part[i].part;
    const PlanPiece *piece = new_pieces(arena, &in, &parts, &page);
    const PlanOwner *owner = new_owners(arena, &in, &parts, &page);
    const RollSection s[11] = {{"piece", sizeof *piece, (size_t)parts.n, piece}, {"patch", sizeof *parts.patch, in.n_patches, parts.patch},
                               {"join", sizeof *in.join, in.n_joins, in.join}, {"layer", sizeof *in.layer, in.n_layers, in.layer},
                               {"sample", sizeof *sample, in.n_samples, sample}, {"contact", sizeof *contact, in.n_contacts, contact},
                               {"owner", sizeof *owner, in.n_owners + (size_t)parts.n - in.n_pieces, owner}, {"row", sizeof *in.row, in.n_rows, in.row},
                               {"box", sizeof *in.box, in.n_box, in.box}, {"part", sizeof *part, (size_t)parts.n, part},
                               {"torn", sizeof *torn, rep.torn, torn}};
    if (RollTable_save(path[0], s, 11) != 0) return fail("the new table cannot be written");
    if (write_list(arena, path[2], &in, &parts, torn, rep.torn) != 0) return -1;
    if (report) *report = rep;
    return 0;
}
