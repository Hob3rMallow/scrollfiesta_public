/* unroll_page.c -- the comparison page with its top rows laid out by a plan (see unroll_page.h). */

#include "unroll_page.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <tiffio.h>

#include "../common/pipeline_constants.h"
#include "../common/tile_pyramid.h"
#include "roll_cut.h"
#include "roll_table.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

enum { RGB = 3, CELL_BYTES = 4, MAX_ROWS = 16, STRIPE = PLAN_TILE };

static int fail(const char *what)
{
    fprintf(stderr, "unroll_page: %s\n", what);
    return -1;
}

/* The pixels of one piece in one row of the old page: R, G, B, class + 1 (0 = nothing). */
typedef struct Block {
    int32_t  piece, row;
    int32_t  x0, y0, x1, y1;            /* on the old page, x1 / y1 exclusive */
    uint8_t *px;                        /* NULL = not in memory */
} Block;

typedef struct Scene {
    const PlanPiece *piece;
    const PlanOwner *owner;
    const PlanRow   *row;               /* the old rows */
    const PlanPlace *to;
    const int32_t   *cut;
    int32_t  n_pieces, n_owners, n_rows, width, row_h;
    Block   *block;                     /* n_pieces * n_rows */
    uint8_t *turned;                    /* per piece: 1 = the plan turns it */
} Scene;

typedef struct Counts { uint64_t n[PLAN_CLASSES]; } Counts;

typedef struct Tally { Counts moved, turned; } Tally;   /* pixels of the pieces that only move; of those that are turned */

static int32_t row_of_line(const Scene *s, int32_t y)
{
    for (int32_t r = 0; r < s->n_rows; r++) if (y >= s->row[r].top && y < s->row[r].top + s->row_h) return r;
    return -1;
}

/* ---- first pass: the box of every piece on the old page */

enum { NEAR = 16 };                     /* boxes a tile keeps at hand */

typedef struct Bounds {
    Scene   *s;
    Tally    source;
    uint64_t loose, dark;               /* coloured without an owner; owned but black */
    int      bad_owner;
} Bounds;

static void join_box(Block *b, const Block *a)
{
    if (a->x0 < b->x0) b->x0 = a->x0;
    if (a->y0 < b->y0) b->y0 = a->y0;
    if (a->x1 > b->x1) b->x1 = a->x1;
    if (a->y1 > b->y1) b->y1 = a->y1;
}

static void bound_tile(void *ctx, int32_t x, int32_t y, int32_t w, int32_t h, const uint8_t *const *px)
{
    Bounds *out = ctx;
    Scene *s = out->s;
    const uint16_t *own = (const uint16_t *)(const void *)px[0];
    Block near[NEAR];                                       /* piece -1 = free */
    Tally source = {{{0}}, {{0}}};
    uint64_t loose = 0, dark = 0;
    int bad = 0;
    for (int k = 0; k < NEAR; k++) near[k].piece = -1;
    for (int32_t j = 0; j < h; j++) {
        const int32_t r = row_of_line(s, y + j);
        for (int32_t i = 0; i < w; i++) {
            const size_t at = (size_t)j * PLAN_TILE + (size_t)i;
            const uint8_t *c = px[1] + at * RGB;
            const int lit = (c[0] | c[1] | c[2]) != 0;
            const uint16_t v = own[at];
            if (v == 0) {
                loose += (uint64_t)lit;
                continue;
            }
            const int32_t code = v & PLAN_CODE_MASK, kind = v >> PLAN_CLASS_SHIFT;
            if (r < 0 || code >= s->n_owners || s->owner[code].piece < 0 || kind >= PLAN_CLASSES) {
                bad = 1;
                continue;
            }
            if (!lit) {
                dark++;
                continue;
            }
            const int32_t p = s->owner[code].piece;
            (s->turned[p] ? &source.turned : &source.moved)->n[kind]++;
            Block *b = &near[p % NEAR];
            const Block one = {p, r, x + i, y + j, x + i + 1, y + j + 1, NULL};
            if (b->piece == p && b->row == r) {
                join_box(b, &one);
                continue;
            }
            if (b->piece >= 0) {
#pragma omp critical(unroll_page_box)
                join_box(&s->block[(size_t)b->piece * (size_t)s->n_rows + (size_t)b->row], b);
            }
            *b = one;
        }
    }
#pragma omp critical(unroll_page_box)
    {
        for (int k = 0; k < NEAR; k++)
            if (near[k].piece >= 0) join_box(&s->block[(size_t)near[k].piece * (size_t)s->n_rows + (size_t)near[k].row], &near[k]);
        for (int k = 0; k < PLAN_CLASSES; k++) {
            out->source.moved.n[k] += source.moved.n[k];
            out->source.turned.n[k] += source.turned.n[k];
        }
        out->loose += loose;
        out->dark += dark;
        out->bad_owner |= bad;
    }
}

/* ---- second pass: the pixels of the pieces of one new row */

static void lift_tile(void *ctx, int32_t x, int32_t y, int32_t w, int32_t h, const uint8_t *const *px)
{
    const Scene *s = ctx;
    const uint16_t *own = (const uint16_t *)(const void *)px[0];
    for (int32_t j = 0; j < h; j++) {
        const int32_t r = row_of_line(s, y + j);
        if (r < 0) continue;
        for (int32_t i = 0; i < w; i++) {
            const size_t at = (size_t)j * PLAN_TILE + (size_t)i;
            const uint16_t v = own[at];
            if (v == 0) continue;
            const Block *b = &s->block[(size_t)s->owner[v & PLAN_CODE_MASK].piece * (size_t)s->n_rows + (size_t)r];
            if (!b->px) continue;
            const uint8_t *c = px[1] + at * RGB;
            if ((c[0] | c[1] | c[2]) == 0) continue;
            uint8_t *d = b->px + ((size_t)(y + j - b->y0) * (size_t)(b->x1 - b->x0) + (size_t)(x + i - b->x0)) * CELL_BYTES;
            d[0] = c[0];
            d[1] = c[1];
            d[2] = c[2];
            d[3] = (uint8_t)((v >> PLAN_CLASS_SHIFT) + 1);
        }
    }
}

/* A block on the new strip: old page px (x, y) -> new strip px (y from the top of the row). */
typedef struct Move {
    double  co, si, ox, oy, nx, ny;     /* new = n + R (old - o) */
    int     turned;
    int32_t dx, dy;                     /* turned = 0: whole pixels */
    int32_t x0, y0, x1, y1;             /* its box there, exclusive ends */
} Move;

static Move move_of(const Scene *s, const Block *b)
{
    const PlanPiece *p = &s->piece[b->piece];
    const PlanPlace *t = &s->to[b->piece];
    const PlanRow *r = &s->row[b->row];
    const double spin = UnrollPlan_spin(p, t);
    Move m;
    memset(&m, 0, sizeof m);
    m.co = cos(spin);
    m.si = sin(spin);
    m.ox = (double)p->x - r->start + r->left;               /* the piece's centre on the old page */
    m.oy = (double)p->y + r->top;
    m.nx = t->x;
    m.ny = t->y;
    m.turned = spin != 0.0;
    if (!m.turned) {
        m.dx = (int32_t)lrint(m.nx - m.ox);
        m.dy = (int32_t)lrint(m.ny - m.oy);
        m.x0 = b->x0 + m.dx;
        m.x1 = b->x1 + m.dx;
        m.y0 = b->y0 + m.dy;
        m.y1 = b->y1 + m.dy;
        return m;
    }
    double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
    for (int k = 0; k < 4; k++) {
        const double x = (k & 1 ? b->x1 : b->x0) - m.ox, y = (k & 2 ? b->y1 : b->y0) - m.oy;
        const double q[2] = {m.nx + m.co * x - m.si * y, m.ny + m.si * x + m.co * y};
        for (int d = 0; d < 2; d++) {
            if (q[d] < lo[d]) lo[d] = q[d];
            if (q[d] > hi[d]) hi[d] = q[d];
        }
    }
    m.x0 = (int32_t)floor(lo[0]);
    m.y0 = (int32_t)floor(lo[1]);
    m.x1 = (int32_t)ceil(hi[0]) + 1;
    m.y1 = (int32_t)ceil(hi[1]) + 1;
    return m;
}

typedef struct Canvas {
    uint8_t *top, *low;                 /* one new row, RGB; low may be NULL */
    int32_t  left;                      /* page column of the row's first strip column */
    int32_t  from, to;                  /* strip columns of the row */
} Canvas;

/* Keep the two pixels with the smallest keys. */
static void lay(uint16_t key, const uint8_t *c, uint16_t *top_key, uint16_t *low_key, uint8_t *top, uint8_t *low)
{
    if (*top_key == 0 || key < *top_key) {
        if (*top_key != 0) {
            *low_key = *top_key;
            if (low) memcpy(low, top, RGB);
        }
        *top_key = key;
        memcpy(top, c, RGB);
    } else if (*low_key == 0 || key < *low_key) {
        *low_key = key;
        if (low) memcpy(low, c, RGB);
    }
}

/* Draw strip columns [a, b) of the row; counts what is drawn, shown and directly covered. */
static void draw_stripe(const Scene *s, const Canvas *cv, const Block *const *list, const Move *move, int32_t n, int32_t a, int32_t b,
                        uint16_t *top_key, uint16_t *low_key, Tally *drawn, Counts *shown, Counts *covered)
{
    const int32_t wide = b - a;
    const size_t cells = (size_t)wide * (size_t)s->row_h;
    memset(top_key, 0, cells * sizeof *top_key);
    memset(low_key, 0, cells * sizeof *low_key);
    for (int32_t k = 0; k < n; k++) {
        const Block *q = list[k];
        const Move *m = &move[k];
        const int32_t x0 = m->x0 > a ? m->x0 : a, x1 = m->x1 < b ? m->x1 : b, y0 = m->y0 > 0 ? m->y0 : 0, y1 = m->y1 < s->row_h ? m->y1 : s->row_h;
        const int32_t bw = q->x1 - q->x0, bh = q->y1 - q->y0;
        const int32_t rank = s->to[q->piece].rank;
        Counts *mine = m->turned ? &drawn->turned : &drawn->moved;
        for (int32_t y = y0; y < y1; y++) {
            const size_t line = (size_t)(y * (int64_t)wide), page = ((size_t)y * (size_t)s->width + (size_t)(cv->left + a - cv->from)) * RGB;
            for (int32_t x = x0; x < x1; x++) {
                int32_t ox, oy;
                if (m->turned) {
                    const double dx = x + 0.5 - m->nx, dy = y + 0.5 - m->ny;
                    ox = (int32_t)floor(m->ox + m->co * dx + m->si * dy) - q->x0;
                    oy = (int32_t)floor(m->oy - m->si * dx + m->co * dy) - q->y0;
                    if (ox < 0 || oy < 0 || ox >= bw || oy >= bh) continue;
                } else {
                    ox = x - m->dx - q->x0;
                    oy = y - m->dy - q->y0;
                }
                const uint8_t *c = q->px + ((size_t)oy * (size_t)bw + (size_t)ox) * CELL_BYTES;
                if (c[3] == 0) continue;
                const int32_t kind = c[3] - 1;
                const size_t i = (size_t)(x - a);
                mine->n[kind]++;
                lay((uint16_t)(1 + kind * s->n_pieces + rank), c, &top_key[line + i], &low_key[line + i], cv->top + page + i * RGB,
                    cv->low ? cv->low + page + i * RGB : NULL);
            }
        }
    }
    for (size_t i = 0; i < cells; i++) {
        if (top_key[i]) shown->n[(top_key[i] - 1) / s->n_pieces]++;
        if (low_key[i]) covered->n[(low_key[i] - 1) / s->n_pieces]++;
    }
}

static int by_rank(const void *pa, const void *pb)
{
    const Block *a = *(const Block *const *)pa, *b = *(const Block *const *)pb;
    if (a->piece != b->piece) return a->piece < b->piece ? -1 : 1;
    return a->row < b->row ? -1 : a->row > b->row;
}

/* The pieces of one new row onto the canvas. */
static int make_row(Arena_T arena, Scene *s, int32_t r, const char *owner_page, const char *old_page, Canvas *cv, Tally *drawn, Counts *shown,
                    Counts *covered)
{
    const int32_t all = s->n_pieces * s->n_rows;
    const Block **list = ARENA_ALLOC(arena, (size_t)all * sizeof *list);
    Move *move = ARENA_ALLOC(arena, (size_t)all * sizeof *move);
    int32_t n = 0;
    cv->from = s->cut[r];
    cv->to = s->cut[r + 1];
    cv->left = (s->width - (cv->to - cv->from)) / 2;
    for (int32_t i = 0; i < all; i++) {
        Block *b = &s->block[i];
        b->px = NULL;
        if (b->x1 <= b->x0) continue;
        const Move m = move_of(s, b);
        if (m.x1 <= cv->from || m.x0 >= cv->to) continue;
        b->px = ARENA_CALLOC(arena, (size_t)(b->x1 - b->x0) * (size_t)(b->y1 - b->y0), CELL_BYTES);
        list[n++] = b;
    }
    const char *const pages[2] = {owner_page, old_page};
    if (TilePyramid_each(pages, 2, 0, s->row[s->n_rows - 1].top + s->row_h, lift_tile, s) != 0) return fail("the old page cannot be read");
    qsort(list, (size_t)n, sizeof *list, by_rank);
    for (int32_t k = 0; k < n; k++) move[k] = move_of(s, list[k]);
    const size_t row_bytes = (size_t)s->width * (size_t)s->row_h * RGB;
    memset(cv->top, 0, row_bytes);
    if (cv->low) memset(cv->low, 0, row_bytes);
    const int32_t stripes = (cv->to - cv->from + STRIPE - 1) / STRIPE;
    struct Part { Tally drawn; Counts shown, covered; } *part = ARENA_CALLOC(arena, (size_t)stripes + 1, sizeof *part);
#pragma omp parallel num_threads(TILE_PYRAMID_THREADS)
    {
        Arena_T mine = Arena_new();
        uint16_t *keys = ARENA_ALLOC(mine, 2 * (size_t)STRIPE * (size_t)s->row_h * sizeof *keys);
        int32_t i;
#pragma omp for schedule(dynamic, 1)
        for (i = 0; i < stripes; i++) {
            const int32_t a = cv->from + i * STRIPE, b = a + STRIPE < cv->to ? a + STRIPE : cv->to;
            draw_stripe(s, cv, list, move, n, a, b, keys, keys + (size_t)STRIPE * (size_t)s->row_h, &part[i].drawn, &part[i].shown,
                        &part[i].covered);
        }
        Arena_dispose(&mine);
    }
    for (int32_t i = 0; i < stripes; i++)
        for (int k = 0; k < PLAN_CLASSES; k++) {
            drawn->moved.n[k] += part[i].drawn.moved.n[k];
            drawn->turned.n[k] += part[i].drawn.turned.n[k];
            shown->n[k] += part[i].shown.n[k];
            covered->n[k] += part[i].covered.n[k];
        }
    for (int32_t i = 0; i < all; i++) s->block[i].px = NULL;
    return 0;
}

/* ---- the rows below: line by line from the old page */

typedef struct Lines { uint8_t *px; int32_t y0, y1, w; } Lines;

static void copy_tile(void *ctx, int32_t x, int32_t y, int32_t w, int32_t h, const uint8_t *const *px)
{
    const Lines *l = ctx;
    for (int32_t j = 0; j < h; j++) {
        if (y + j < l->y0 || y + j >= l->y1) continue;
        memcpy(l->px + ((size_t)(y + j - l->y0) * (size_t)l->w + (size_t)x) * RGB, px[0] + (size_t)j * PLAN_TILE * RGB, (size_t)w * RGB);
    }
}

static uint64_t coloured(const uint8_t *px, size_t n)
{
    uint64_t c = 0;
    for (size_t i = 0; i < n; i++) c += (px[3 * i] | px[3 * i + 1] | px[3 * i + 2]) != 0;
    return c;
}

/* File name without its folders. */
static const char *base_name(const char *path)
{
    const char *a = path;
    for (const char *c = path; *c; c++) if (*c == '/' || *c == '\\') a = c + 1;
    return a;
}

/* How the page is laid out, as JSON; the rows below the plan's keep their old columns, counted on from the plan's last. */
static char *describe(Arena_T arena, const Scene *s, int32_t h, const char *shows, const char *old_page, const char *plan)
{
    enum { ROW_BYTES = 128, HEAD_BYTES = 2048 };
    const size_t size = HEAD_BYTES + (size_t)s->n_rows * ROW_BYTES;
    char *text = ARENA_ALLOC(arena, size);
    int at = snprintf(text, size,
                      "{\"axes\": \"YXS\", \"shape\": [%d, %d, 3], \"schema\": \"strip-unroll-page-v1\", \"width\": %d, \"height\": %d, "
                      "\"row_height\": %d, \"shows\": \"%s\", \"old_page\": \"%.500s\", \"plan\": \"%.500s\", \"rows\": [",
                      h, s->width, s->width, h, s->row_h, shows, base_name(old_page), base_name(plan));
    for (int32_t r = 0; r < s->n_rows; r++)
        at += snprintf(text + at, size - (size_t)at, "%s{\"start\": %d, \"end\": %d, \"left\": %d, \"top\": %d}", r ? ", " : "", s->cut[r],
                       s->cut[r + 1], (s->width - (s->cut[r + 1] - s->cut[r])) / 2, s->row[r].top);
    snprintf(text + at, size - (size_t)at, "], \"candidate\": true}");
    return text;
}

int UnrollPage_make(Arena_T arena, const char *table, const char *plan, const char *owner_page, const char *old_page,
                    const char *out_page, const char *covered_page, const char *description, FILE *log, PageReport *report)
{
    PageReport rep;
    Scene s;
    RollTable_T t = NULL, q = NULL;
    TilePageInfo own, old;
    size_t n = 0, n_to = 0, n_own = 0, n_rows = 0, n_cut = 0;
    memset(&rep, 0, sizeof rep);
    memset(&s, 0, sizeof s);
    if (report) *report = rep;
    if (RollTable_load(arena, table, &t) != 0 || RollTable_load(arena, plan, &q) != 0) return fail("the table or the plan cannot be read");
    s.piece = RollTable_get(t, "piece", sizeof *s.piece, &n);
    s.owner = RollTable_get(t, "owner", sizeof *s.owner, &n_own);
    s.row = RollTable_get(t, "row", sizeof *s.row, &n_rows);
    s.to = RollTable_get(q, "place", sizeof *s.to, &n_to);
    s.cut = RollTable_get(q, "cut", sizeof *s.cut, &n_cut);
    if (!s.piece || !s.owner || !s.row || !s.to || !s.cut || n != n_to || n == 0 || n_rows == 0 || n_rows > MAX_ROWS || n_cut != n_rows + 1 ||
        PLAN_CLASSES * n + 1 > UINT16_MAX)
        return fail("the table and the plan do not fit together");
    if (TilePyramid_info(owner_page, &own) != 0 || TilePyramid_info(old_page, &old) != 0 || own.bytes != 2 || old.bytes != RGB ||
        own.tile != PLAN_TILE || old.tile != PLAN_TILE || own.w != old.w || own.h > old.h)
        return fail("the owner page does not fit the old page");
    s.n_pieces = (int32_t)n;
    s.n_owners = (int32_t)n_own;
    s.n_rows = (int32_t)n_rows;
    s.width = old.w;
    s.row_h = n_rows > 1 ? s.row[1].top - s.row[0].top - UNROLL_ROW_SPACE_PX : own.h;
    for (int32_t r = 0; r < s.n_rows; r++)
        if (s.row[r].top < 0 || s.row[r].top + s.row_h > own.h || s.cut[r + 1] < s.cut[r] || s.cut[r + 1] - s.cut[r] > s.width)
            return fail("a row does not fit on the page");
    for (int32_t i = 0; i < s.n_pieces; i++)
        if (s.to[i].id != s.piece[i].id || s.to[i].rank < 0 || s.to[i].rank >= s.n_pieces) return fail("the plan belongs to other pieces");

    s.block = ARENA_ALLOC(arena, n * n_rows * sizeof *s.block);
    for (int32_t i = 0; i < s.n_pieces * s.n_rows; i++) s.block[i] = (Block){i / s.n_rows, i % s.n_rows, INT32_MAX, INT32_MAX, 0, 0, NULL};
    s.turned = ARENA_ALLOC(arena, n);
    for (int32_t i = 0; i < s.n_pieces; i++) s.turned[i] = UnrollPlan_spin(&s.piece[i], &s.to[i]) != 0.0;
    Bounds bounds;
    memset(&bounds, 0, sizeof bounds);
    bounds.s = &s;
    const char *const pages[2] = {owner_page, old_page};
    if (TilePyramid_each(pages, 2, 0, own.h, bound_tile, &bounds) != 0) return fail("the old page cannot be read");
    if (bounds.bad_owner) return fail("a pixel of the owner page belongs to no piece or lies between two rows");
    rep.no_owner = bounds.loose;
    rep.owned_black = bounds.dark;

    TilePyramid_T out = NULL, low = NULL;
    const size_t line = (size_t)s.width * RGB;
    Canvas cv = {ARENA_ALLOC(arena, line * (size_t)s.row_h), covered_page ? ARENA_ALLOC(arena, line * (size_t)s.row_h) : NULL, 0, 0, 0};
    uint8_t *blank = ARENA_CALLOC(arena, line, 1);
    if (TilePyramid_open(arena, out_page, old.w, old.h, RGB, PLAN_TILE,
                         description ? description : describe(arena, &s, old.h, "the pieces by turn and angle", old_page, plan), &out) != 0)
        return fail("the new page cannot be written");
    if (covered_page && TilePyramid_open(arena, covered_page, old.w, own.h, RGB, PLAN_TILE,
                                         describe(arena, &s, own.h, "papyrus directly under another piece", old_page, plan), &low) != 0) {
        TilePyramid_close(&out);
        return fail("the second page cannot be written");
    }
    Tally drawn = {{{0}}, {{0}}};
    Counts shown = {{0}}, covered = {{0}};
    int status = 0;
    int32_t y = 0;                                          /* lines written */
    for (int32_t r = 0; r < s.n_rows && status == 0; r++) {
        Arena_T mine = Arena_new();                         /* the row's pixels: given back at once */
        status = make_row(mine, &s, r, owner_page, old_page, &cv, &drawn, &shown, &covered);
        Arena_dispose(&mine);
        for (; y < s.row[r].top && status == 0; y++) status = TilePyramid_lines(out, blank, 1, line) || (low && TilePyramid_lines(low, blank, 1, line));
        if (status == 0) status = TilePyramid_lines(out, cv.top, s.row_h, line) || (low && TilePyramid_lines(low, cv.low, s.row_h, line));
        y += s.row_h;
        if (log) {
            fprintf(log, "[orch] status row %d of %d laid out: %.0f million pixels shown so far\n", r + 1, s.n_rows,
                    1e-6 * (double)(shown.n[0] + shown.n[1] + shown.n[2]));
            fflush(log);
        }
    }
    for (int32_t k = y; k < own.h && low && status == 0; k++) status = TilePyramid_lines(low, blank, 1, line);
    while (y < old.h && status == 0) {                      /* from here on the old page */
        Lines l = {cv.top, y, y / PLAN_TILE * PLAN_TILE + 8 * PLAN_TILE, old.w};
        if (l.y1 > old.h) l.y1 = old.h;
        if (l.y1 - y > s.row_h) l.y1 = y + s.row_h;
        status = TilePyramid_each(&old_page, 1, l.y0, l.y1, copy_tile, &l);
        if (status == 0) status = TilePyramid_lines(out, l.px, l.y1 - l.y0, line);
        rep.rest += coloured(l.px, (size_t)(l.y1 - l.y0) * (size_t)old.w);
        y = l.y1;
    }
    status |= TilePyramid_close(&out);
    if (low) status |= TilePyramid_close(&low);
    if (status != 0) return fail("a page could not be finished");

    for (int k = 0; k < PLAN_CLASSES; k++) {
        rep.pixels[k] = bounds.source.moved.n[k] + bounds.source.turned.n[k];
        rep.shown[k] = shown.n[k];
        rep.covered[k] = covered.n[k];
        rep.deeper[k] = drawn.moved.n[k] + drawn.turned.n[k] - shown.n[k] - covered.n[k];
        rep.outside[k] = bounds.source.moved.n[k] - drawn.moved.n[k];       /* moved by whole pixels: each is drawn once or outside */
        rep.turned += bounds.source.turned.n[k];
        rep.turning += (int64_t)drawn.turned.n[k] - (int64_t)bounds.source.turned.n[k];
    }
    if (report) *report = rep;
    return 0;
}

/* ---------------------------------------------------------------- selftest: plan and page together */

/* A roll of 3 turns, 8 pieces a turn (4 along, 2 down), packed three deep on the two rows of an old page, across its row
 * break too.  Piece ODD is shown turned by 90 degrees, piece TWIN lies on another one, nothing is known of piece LOST,
 * piece SLIP is joined to the sheet outside it (wrongly), only the layers around it know better.  The two largest pieces
 * bring the right turn number, the others useless ones.
 * Piece SWAP and the one under it have swapped their right halves, as a mesh does that changes layer; they must be cut there.  SWAP
 * also stood turned by 90 degrees on the old page.
 * Every piece has a hole with an attached patch and a grown fringe that its neighbour covers.  The colour of a pixel
 * says where on the sheet it belongs. */
enum { ALONG = 4, TURNS = 3, WHOLE = 2 * ALONG * TURNS, TWIN = WHOLE, LOST, DRAWN_PIECES, ODD = 9, UNDER = 13, SLIP = 20, SWAP = 6, FRINGE = 6, NEAR_CUT = 48,
       PAGE_W = 8 * PLAN_TILE, ROW_H = 3 * PLAN_TILE - UNROLL_ROW_SPACE_PX, REST = 70, PAGE_H = 6 * PLAN_TILE + REST, OLD_ROW = 2700,
       POINTS = 150, HEIGHT = 768 };

typedef struct Drawn { double t0, t1; int32_t x0, y0, w, h, mid, n, ox, oy; } Drawn;   /* a place on the sheet (mid: where its right
                                 * half begins), its number; the corner of piece i on the old strip */

static uint32_t rnd(uint32_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

static double unit(uint32_t *s) { return (double)(rnd(s) % 100000u) / 100000.0; }

static double roll_px(double t) { return 2.0 * M_PI * (330.0 * t - 8.5 * t * t) + 40.0; }

/* The place that half k (0 left, 1 right) of piece i shows, and the piece that shows half k of place i. */
static int32_t other(int32_t i, int k)
{
    return k && i == SWAP ? SWAP + 2 * ALONG : k && i == SWAP + 2 * ALONG ? (int32_t)SWAP : i;
}

/* A point of the sheet on half k of piece i as shown (its own px). */
static void as_shown(const Drawn *d, int32_t i, int k, double x, double y, double *u, double *v)
{
    const Drawn *a = &d[i];
    const double along = x - (k ? d[other(i, k)].mid - a->mid : 0) - a->x0;
    *u = i == ODD ? a->h - (y - a->y0) : along;
    *v = i == ODD ? along : y - a->y0;
}

static int write_owner(const char *path, const uint16_t *own)
{
    TIFF *t = TIFFOpen(path, "w");
    int ok = t != NULL;
    if (!t) return -1;
    TIFFSetField(t, TIFFTAG_IMAGEWIDTH, PAGE_W);
    TIFFSetField(t, TIFFTAG_IMAGELENGTH, 6 * PLAN_TILE);
    TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 16);
    TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(t, TIFFTAG_TILEWIDTH, PLAN_TILE);
    TIFFSetField(t, TIFFTAG_TILELENGTH, PLAN_TILE);
    Arena_T arena = Arena_new();
    uint16_t *tile = ARENA_ALLOC(arena, (size_t)PLAN_TILE * PLAN_TILE * sizeof *tile);
    for (int32_t y = 0; y < 6 * PLAN_TILE; y += PLAN_TILE)
        for (int32_t x = 0; x < PAGE_W; x += PLAN_TILE) {
            for (int32_t j = 0; j < PLAN_TILE; j++)
                memcpy(tile + (size_t)j * PLAN_TILE, own + (size_t)(y + j) * PAGE_W + (size_t)x, PLAN_TILE * sizeof *tile);
            ok = ok && TIFFWriteEncodedTile(t, TIFFComputeTile(t, (uint32_t)x, (uint32_t)y, 0, 0), tile, (tmsize_t)(PLAN_TILE * PLAN_TILE * sizeof *tile)) >= 0;
        }
    Arena_dispose(&arena);
    TIFFClose(t);
    return ok ? 0 : -1;
}

/* Draw one sheet pixel of half k of piece i on the old page. */
static void put(const Drawn *d, int32_t i, int k, int32_t x, int32_t y, uint16_t code, uint16_t *own, uint8_t *rgb)
{
    double u, v;
    as_shown(d, i, k, x + 0.5, y + 0.5, &u, &v);
    const int32_t sx = d[i].ox + (int32_t)floor(i == SWAP ? d[i].h - v : u), sy = d[i].oy + (int32_t)floor(i == SWAP ? u : v), r = sx >= OLD_ROW;
    const size_t at = (size_t)(sy + r * 3 * PLAN_TILE) * PAGE_W + (size_t)(sx - r * OLD_ROW + (PAGE_W - OLD_ROW) / 2);
    own[at] = code;
    rgb[3 * at] = (uint8_t)(x & 255);
    rgb[3 * at + 1] = (uint8_t)(128 | x >> 8 | y >> 8 << 5);
    rgb[3 * at + 2] = (uint8_t)(y & 255);
}

/* The hole of piece i; in the two that must be cut it lies across the cut, two thirds of it on the left. */
static int in_hole(const Drawn *d, int32_t i, int k, int32_t x, int32_t y)
{
    const int32_t u = x - (k ? d[other(i, k)].mid - d[i].mid : 0) - d[i].x0, from = other(i, 1) != i ? d[i].mid - d[i].x0 - 40 : 100;
    return u >= from && u < from + 60 && y - d[i].y0 >= 100 && y - d[i].y0 < 160;
}

/* The table of the drawn roll. */
static int write_roll(Arena_T arena, const char *path, const Drawn *d, uint32_t *q)
{
    PlanPiece *piece = ARENA_CALLOC(arena, DRAWN_PIECES, sizeof *piece);
    RollPatch *patch = ARENA_CALLOC(arena, 2 * DRAWN_PIECES, sizeof *patch);
    RollJoin *join = ARENA_CALLOC(arena, 8 * DRAWN_PIECES, sizeof *join);
    RollLayer *layer = ARENA_CALLOC(arena, 2 * DRAWN_PIECES, sizeof *layer);
    PlanSample *s = ARENA_CALLOC(arena, (size_t)DRAWN_PIECES * POINTS, sizeof *s);
    PlanContact *c = ARENA_CALLOC(arena, (size_t)DRAWN_PIECES * 80, sizeof *c);
    PlanOwner *owner = ARENA_CALLOC(arena, 1 + 3 * DRAWN_PIECES, sizeof *owner);
    const PlanRow row[2] = {{0, OLD_ROW, (PAGE_W - OLD_ROW) / 2, 0}, {OLD_ROW, 2 * OLD_ROW, (PAGE_W - OLD_ROW) / 2, 3 * PLAN_TILE}};
    const double box = HEIGHT;
    size_t nj = 0, nl = 0, ns = 0, nc = 0;
    owner[0] = (PlanOwner){0, -1};
    for (int32_t i = 0; i < DRAWN_PIECES; i++) {
        const Drawn *a = &d[i];
        const int32_t w = i == ODD ? a->h : a->w, h = i == ODD ? a->w : a->h;
        piece[i] = (PlanPiece){100 + i, 0.5f * (float)w, 0.5f * (float)h, (float)a->ox + 0.5f * (float)(i == SWAP ? h : w),
                               (float)a->oy + 0.5f * (float)(i == SWAP ? w : h), i == SWAP ? (float)(0.5 * M_PI) : 0.0f, (float)w * (float)h};
        for (int k = 0; k < 3; k++) owner[1 + 3 * i + k] = (PlanOwner){k ? 1000 * k + i : 100 + i, i};
        for (int k = 0; k < 2; k++) {                       /* a left and a right half */
            const Drawn *b = &d[other(i, k)];
            const double t = b->t0 + (0.25 + 0.5 * k) * (b->t1 - b->t0);
            patch[2 * i + k] = (RollPatch){i, i < 2 ? a->n : i % 5 == 1 ? ROLL_NO_TURN : a->n + 3 + i % 2, (float)(t - b->n),
                                           (float)(a->y0 + a->h / 2), 0.5f * (float)w * (float)h};
        }
        join[nj++] = (RollJoin){2 * i, 2 * i + 1, 0, 1, 4.0f, (float)a->h};
        for (int k = 0; k < POINTS; k++) {
            const double part = unit(q), y = a->y0 + unit(q) * a->h;
            const int right = part >= 0.5;
            const Drawn *b = &d[other(i, right)];
            const double t = b->t0 + part * (b->t1 - b->t0);
            double u, v;
            as_shown(d, i, right, roll_px(t), y, &u, &v);
            s[ns++] = (PlanSample){i, (float)(t - b->n), (float)y, (float)(330.0 - 17.0 * t), (float)u, (float)v};
        }
        if (i == SLIP) for (int k = 0; k < 2; k++) join[nj++] = (RollJoin){2 * (SLIP - 2 * ALONG) + k, 2 * SLIP + k, 0, 0, 6.0f, 300.0f};
        if (i == TWIN) join[nj++] = (RollJoin){2 * UNDER, 2 * TWIN, 0, 0, 3.0f, 100.0f};
        if (i >= WHOLE) continue;
        const int32_t next[2] = {i + 2, i % 2 ? WHOLE : i + 1};
        for (int k = 0; k < 2; k++) {                       /* the piece further along, the piece below */
            const int32_t j = next[k];
            if (j >= WHOLE) continue;
            if (i != SLIP && j != SLIP) join[nj++] = (RollJoin){k ? 2 * i : 2 * other(i, 1) + 1, 2 * j, d[j].n - a->n, 0, 3.0f, 300.0f};
            if (i != SLIP && j != SLIP && k) join[nj++] = (RollJoin){2 * other(i, 1) + 1, 2 * other(j, 1) + 1, d[j].n - a->n, 0, 3.0f, 300.0f};
            for (int m = 0; m < 40; m++) {
                const double x = k ? a->x0 + (m + 0.5) / 40.0 * a->w : a->x0 + a->w, y = k ? a->y0 + a->h : a->y0 + (m + 0.5) / 40.0 * a->h;
                const int side = k == 0 || x >= a->mid, far_side = k && x >= d[j].mid;
                const int32_t from = other(i, side), to = other(j, far_side);
                double pu, pv, qu, qv;
                as_shown(d, from, side, x, y, &pu, &pv);
                as_shown(d, to, far_side, x, y, &qu, &qv);
                c[nc++] = (PlanContact){from, to, d[j].n - a->n, (float)pu, (float)pv, (float)qu, (float)qv, 0.0f, 0.0f};
            }
        }
        for (int k = 0; k < 2 && i + 2 * ALONG < WHOLE; k++)
            layer[nl++] = (RollLayer){2 * other(i, k) + k, 2 * other(i + 2 * ALONG, k) + k, 0, 1, 900.0f, {0.0f, 0.95f, 0.05f}};
    }
    const RollSection out[9] = {{"piece", sizeof *piece, DRAWN_PIECES, piece}, {"patch", sizeof *patch, 2 * DRAWN_PIECES, patch},
                                {"join", sizeof *join, nj, join}, {"layer", sizeof *layer, nl, layer}, {"sample", sizeof *s, ns, s},
                                {"contact", sizeof *c, nc, c}, {"owner", sizeof *owner, 1 + 3 * DRAWN_PIECES, owner}, {"row", sizeof *row, 2, row},
                                {"box", sizeof box, 1, &box}};
    return RollTable_save(path, out, 9);
}

static int whole_page(const char *path, uint8_t *px, int32_t h)
{
    Lines l = {px, 0, h, PAGE_W};
    return TilePyramid_each(&path, 1, 0, h, copy_tile, &l);
}

/* The new page: how far every pixel is from its place on the sheet (one shift for all), and what lies in the band.  Close to a cut the
 * nearest measured point may lie on the other side. */
static int check_page(const Drawn *d, const uint8_t *px, const int32_t *cut, double band, uint64_t *in_band, double *worst)
{
    double mean[2] = {0.0, 0.0}, n = 0.0;
    *in_band = 0;
    *worst = 0.0;
    for (int pass = 0; pass < 2; pass++)
        for (int32_t r = 0; r < 2; r++) {
            const int32_t left = (PAGE_W - (cut[r + 1] - cut[r])) / 2;
            for (int32_t y = 0; y < ROW_H; y++)
                for (int32_t x = 0; x < PAGE_W; x++) {
                    const uint8_t *c = px + ((size_t)(y + r * 3 * PLAN_TILE) * PAGE_W + (size_t)x) * RGB;
                    if (c[1] == 0) continue;
                    if (y >= band) {
                        *in_band += (uint64_t)pass;
                        continue;
                    }
                    const int32_t sx = c[0] | (c[1] & 31) << 8, sy = c[2] | (c[1] >> 5 & 3) << 8;
                    if (sy < HEIGHT / 2 && (abs(sx - d[SWAP].mid) < NEAR_CUT || abs(sx - d[SWAP + 2 * ALONG].mid) < NEAR_CUT)) continue;
                    const double dx = x - left + cut[r] - sx, dy = y - sy;
                    if (pass == 0) {
                        mean[0] += dx;
                        mean[1] += dy;
                        n += 1.0;
                    } else {
                        const double e = hypot(dx - mean[0] / n, dy - mean[1] / n);
                        if (e > *worst) *worst = e;
                    }
                }
        }
    return n > 0.0 ? 0 : -1;
}

/* The drawn roll after the cut: both halves of every piece have the number of their place, the two that swapped halves and no others
 * are in two parts, the patch across a cut went with its larger side, and the contacts, all of them true, meet by the numbers but for
 * the few right at a cut. */
static int check_cut(Arena_T arena, const Drawn *d, const char *path, const RollCutReport *r)
{
    RollTable_T t = NULL;
    size_t n = 0, m = 0, k = 0, c = 0, l = 0, apart = 0;
    int32_t number[DRAWN_PIECES + 2];
    if (RollTable_load(arena, path, &t) != 0) return 1;
    const RollPatch *patch = RollTable_get(t, "patch", sizeof *patch, &n);
    const int32_t *part = RollTable_get(t, "part", sizeof *part, &m);
    const RollTorn *torn = RollTable_get(t, "torn", sizeof *torn, &k);
    const PlanOwner *owner = RollTable_get(t, "owner", sizeof *owner, &c);
    const PlanContact *contact = RollTable_get(t, "contact", sizeof *contact, &l);
    if (!patch || !part || !torn || !owner || !contact || n != 2 * DRAWN_PIECES || m != DRAWN_PIECES + 2 || k != 2 || c != 3 + 3 * DRAWN_PIECES) return 1;
    int bad = r->turns.held != 2 || r->cut != 2 || r->parts != DRAWN_PIECES + 2 || r->torn != 2 || r->joins != DRAWN_PIECES;
    for (int32_t i = 0; i < WHOLE; i++) {
        for (int h = 0; h < 2; h++) bad += patch[2 * i + h].own != d[other(i, h)].n;
        bad += (patch[2 * i].piece == patch[2 * i + 1].piece) != (other(i, 1) == i);
    }
    for (int32_t i = 0; i < (int32_t)m; i++) bad += part[i] != (i >= DRAWN_PIECES);
    for (int32_t i = SWAP; i <= SWAP + 2 * ALONG; i += 2 * ALONG) bad += owner[1 + 3 * i + PLAN_ATTACHED].piece != patch[2 * i].piece;
    bad += patch[2 * LOST].own != ROLL_NO_TURN;
    for (size_t i = 0; i < n; i++) number[patch[i].piece] = patch[i].own;
    for (size_t i = 0; i < l; i++) apart += number[contact[i].q] - number[contact[i].p] != contact[i].step;
    bad += l == 0 || apart > 8;
    if (bad) fprintf(stderr, "  unroll_page: cut %d of %d pieces (2) at %zu joins (2), held %d (2), %zu of %zu contacts apart\n", (int)r->cut, (int)r->pieces, r->torn,
                     (int)r->turns.held, apart, l);
    return bad;
}

int UnrollPage_selftest(const char *dir)
{
    Arena_T arena = Arena_new();
    const size_t page = (size_t)PAGE_W * PAGE_H;
    uint8_t *rgb = ARENA_CALLOC(arena, page, RGB), *now = ARENA_ALLOC(arena, page * RGB);
    uint16_t *own = ARENA_CALLOC(arena, page, sizeof *own);
    char path[10][1024];
    static const char *const name[10] = {"roll.tab", "owner.tif", "old.tif", "plan", "new.tif", "covered.tif", "cut", "cut.tab", "cut_owner.tif", "cut.csv"};
    Drawn d[DRAWN_PIECES];
    int32_t order[DRAWN_PIECES];
    uint32_t q = 77u;
    int bad = 0;
    for (int k = 0; k < 10; k++) bad += snprintf(path[k], sizeof path[k], "%s/unroll_%s", dir, name[k]) >= (int)sizeof path[k];
    for (int32_t i = 0; i < DRAWN_PIECES; i++) {
        order[i] = i;
        d[i].t0 = (double)(i / 2) / ALONG;
        d[i].t1 = d[i].t0 + 1.0 / ALONG;
        d[i].y0 = i % 2 * (HEIGHT / 2);
        d[i].h = HEIGHT / 2;
        d[i].n = i / 2 / ALONG - TURNS;
        if (i >= WHOLE) {                                   /* small ones: inside another piece; of unknown place */
            d[i].t0 = d[UNDER].t0 + 0.06;
            d[i].t1 = d[i].t0 + 0.12;
            d[i].y0 = d[UNDER].y0 + 170;
            d[i].h = 180;
            d[i].n = d[UNDER].n;
        }
        d[i].x0 = (int32_t)roll_px(d[i].t0);
        d[i].w = (int32_t)roll_px(d[i].t1) - d[i].x0;
        d[i].mid = (int32_t)roll_px(0.5 * (d[i].t0 + d[i].t1));
    }
    for (int32_t i = DRAWN_PIECES - 1; i > 0; i--) {
        const int32_t j = (int32_t)(rnd(&q) % (uint32_t)(i + 1)), k = order[i];
        order[i] = order[j];
        order[j] = k;
    }
    for (int32_t k = 0; k < DRAWN_PIECES; k++) {            /* three deep; columns of 545 px cross the old row break */
        Drawn *a = &d[order[k]];
        a->ox = 20 + k / 3 * 545;
        a->oy = 20 + k % 3 * 505;
    }
    uint64_t want[PLAN_CLASSES] = {0}, small = 0;
    for (int32_t i = 0; i < DRAWN_PIECES; i++)
        for (int k = 0; k < 2; k++) {
            const Drawn *b = &d[other(i, k)];
            for (int32_t y = b->y0; y < b->y0 + b->h; y++)
                for (int32_t x = k ? b->mid : b->x0 - FRINGE; x < (k ? b->x0 + b->w : b->mid); x++) {
                    const int kind = x < b->x0 ? PLAN_GROWN : i < WHOLE && in_hole(d, i, k, x, y) ? PLAN_ATTACHED : PLAN_MEASURED;
                    put(d, i, k, x, y, (uint16_t)(1 + 3 * i + kind + (kind << PLAN_CLASS_SHIFT)), own, rgb);
                    want[kind]++;
                    small += i >= WHOLE;
                }
        }
    for (size_t i = (size_t)PAGE_W * 6 * PLAN_TILE; i < page; i++) rgb[3 * i + i % 3] = (uint8_t)(rnd(&q) & 255u);     /* the rows below */

    TilePyramid_T p = NULL;
    PlanReport plan;
    PageReport rep;
    RollCutReport cuts;
    memset(&cuts, 0, sizeof cuts);
    memset(&plan, 0, sizeof plan);
    memset(&rep, 0, sizeof rep);
    bad += write_roll(arena, path[0], d, &q) != 0 || write_owner(path[1], own) != 0;
    bad += TilePyramid_open(arena, path[2], PAGE_W, PAGE_H, RGB, PLAN_TILE, "", &p) != 0;
    if (p) bad += TilePyramid_lines(p, rgb, PAGE_H, (size_t)PAGE_W * RGB) != 0 || TilePyramid_close(&p) != 0;
    double worst = 0.0;
    uint64_t in_band = 0, sum = 0;
    if (!bad) bad += RollCut_make(arena, path[0], path[1], 0.99 * d[0].w * d[0].h, path[6], NULL, &cuts) != 0;
    if (!bad) bad += check_cut(arena, d, path[7], &cuts);
    if (!bad) bad += UnrollPlan_make(arena, path[7], path[8], path[3], NULL, &plan) != 0;
    if (plan.parked != 2 || plan.unknown != 1 || plan.turned != 1)
        fprintf(stderr, "  unroll_page: parked %d (2), unknown %d (1), turned %d (1)\n", plan.parked, plan.unknown, plan.turned);
    if (!bad) {
        char tab[1040];
        RollTable_T t = NULL;
        size_t n = 0;
        snprintf(tab, sizeof tab, "%s.tab", path[3]);
        bad += plan.parked != 2 || plan.unknown != 1 || plan.turned != 1 || plan.gaps != 0;
        bad += UnrollPage_make(arena, path[7], tab, path[8], path[2], path[4], path[5], NULL, NULL, &rep) != 0 || RollTable_load(arena, tab, &t) != 0;
        const int32_t *cut = t ? RollTable_get(t, "cut", sizeof *cut, &n) : NULL;
        const PlanPlace *to = t ? RollTable_get(t, "place", sizeof *to, &n) : NULL;
        if (!bad && cut && to && whole_page(path[4], now, PAGE_H) == 0) {
            for (int32_t i = 0; i < WHOLE; i++) bad += (other(i, 1) == i && to[i].turn != d[i].n) || to[i].parked != 0;
            bad += to[TWIN].parked != 1 || to[LOST].parked != 2 || n != DRAWN_PIECES + 2;
            for (size_t i = DRAWN_PIECES; i < n; i++) bad += to[i].parked != 0;
            bad += check_page(d, now, cut, plan.offset_y + 1.02 * HEIGHT + 100.0, &in_band, &worst) != 0 || worst > 6.0;
            bad += in_band != small;                        /* the parked pieces, whole */
            bad += memcmp(now + (size_t)PAGE_W * 6 * PLAN_TILE * RGB, rgb + (size_t)PAGE_W * 6 * PLAN_TILE * RGB, (size_t)PAGE_W * REST * RGB) != 0;
            for (int k = 0; k < PLAN_CLASSES; k++) {
                bad += rep.pixels[k] != want[k] || rep.outside[k] != 0;
                sum += rep.shown[k] + rep.covered[k] + rep.deeper[k];
            }
            bad += (int64_t)sum != (int64_t)(want[0] + want[1] + want[2]) + rep.turning || rep.no_owner != 0 || rep.owned_black != 0;
            bad += coloured(now, (size_t)PAGE_W * 6 * PLAN_TILE) != rep.shown[0] + rep.shown[1] + rep.shown[2];
            bad += whole_page(path[5], now, 6 * PLAN_TILE) != 0;
            bad += coloured(now, (size_t)PAGE_W * 6 * PLAN_TILE) != rep.covered[0] + rep.covered[1] + rep.covered[2] || rep.covered[PLAN_GROWN] == 0;
        } else {
            bad++;
        }
        remove(tab);
        snprintf(tab, sizeof tab, "%s.csv", path[3]);
        remove(tab);
    }
    for (int k = 0; k < 10; k++) remove(path[k]);
    Arena_dispose(&arena);
    fprintf(stderr, "  unroll_page: %d pieces packed at random and laid out again, worst pixel %.1f px off\n", DRAWN_PIECES, worst);
    fprintf(stderr, "  unroll_page selftest: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
