/* unroll_plan.c -- where the pieces of a packed strip belong when it follows the roll (see unroll_plan.h). */

#include "unroll_plan.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../common/pipeline_constants.h"
#include "../common/tile_pyramid.h"
#include "../common/union_find.h"
#include "roll_table.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

enum { CELL = UNROLL_CELL_PX, MAX_ROWS = 16 };

double UnrollPlan_spin(const PlanPiece *piece, const PlanPlace *to)
{
    const double a = to->angle - piece->angle, d = a - 2.0 * M_PI * floor(a / (2.0 * M_PI) + 0.5);
    return fabs(d) < 1e-6 ? 0.0 : d;
}

typedef struct Input {
    const PlanPiece   *piece;
    const RollPatch   *patch;
    const RollJoin    *join;
    const RollLayer   *layer;
    const PlanSample  *sample;
    const PlanContact *contact;
    const PlanOwner   *owner;
    const PlanRow     *row;
    const double      *box;
    size_t n_pieces, n_patches, n_joins, n_layers, n_samples, n_contacts, n_owners, n_rows, n_box;
} Input;

static int fail(const char *what)
{
    fprintf(stderr, "unroll_plan: %s\n", what);
    return -1;
}

static int load(Arena_T arena, const char *path, Input *in)
{
    RollTable_T t = NULL;
    memset(in, 0, sizeof *in);
    if (RollTable_load(arena, path, &t) != 0) return fail("the table cannot be read");
    in->piece = RollTable_get(t, "piece", sizeof *in->piece, &in->n_pieces);
    in->patch = RollTable_get(t, "patch", sizeof *in->patch, &in->n_patches);
    in->join = RollTable_get(t, "join", sizeof *in->join, &in->n_joins);
    in->layer = RollTable_get(t, "layer", sizeof *in->layer, &in->n_layers);
    in->sample = RollTable_get(t, "sample", sizeof *in->sample, &in->n_samples);
    in->contact = RollTable_get(t, "contact", sizeof *in->contact, &in->n_contacts);
    in->owner = RollTable_get(t, "owner", sizeof *in->owner, &in->n_owners);
    in->row = RollTable_get(t, "row", sizeof *in->row, &in->n_rows);
    in->box = RollTable_get(t, "box", sizeof *in->box, &in->n_box);
    if (!in->piece || !in->patch || !in->join || !in->layer || !in->sample || !in->contact || !in->owner || !in->row || !in->box)
        return fail("a section of the table is missing or has another layout");
    if (in->n_pieces == 0 || in->n_pieces > INT32_MAX / 4 || in->n_patches > INT32_MAX || in->n_rows == 0 || in->n_rows > MAX_ROWS ||
        in->n_box != 1 || !(in->box[0] > 0.0) || in->n_owners > PLAN_CODE_MASK + 1u)
        return fail("the table's counts make no sense");
    for (size_t i = 0; i < in->n_samples; i++)
        if (in->sample[i].piece < 0 || (size_t)in->sample[i].piece >= in->n_pieces) return fail("a point of an unknown piece");
    for (size_t i = 0; i < in->n_contacts; i++)
        if (in->contact[i].p < 0 || in->contact[i].q < 0 || (size_t)in->contact[i].p >= in->n_pieces ||
            (size_t)in->contact[i].q >= in->n_pieces || in->contact[i].p == in->contact[i].q)
            return fail("a contact of an unknown piece");
    for (size_t i = 0; i < in->n_owners; i++)
        if (in->owner[i].piece < -1 || in->owner[i].piece >= (int32_t)in->n_pieces) return fail("an owner code of an unknown piece");
    return 0;
}

typedef struct KeyedContact { uint64_t key; double dx, dy; } KeyedContact;

static int by_pair(const void *pa, const void *pb)
{
    const KeyedContact *a = pa, *b = pb;
    if (a->key != b->key) return a->key < b->key ? -1 : 1;
    if (a->dx != b->dx) return a->dx < b->dx ? -1 : 1;      /* a fixed order, so sums do not depend on the sort */
    return a->dy < b->dy ? -1 : a->dy > b->dy;
}

/* Contacts at which the numbers make two pieces meet: per pair the mean offset of their centres, turned as they are. */
static UnrollContact *meet(Arena_T arena, const Input *in, const int32_t *turn, const double *angle, size_t *n_out)
{
    KeyedContact *k = ARENA_ALLOC(arena, (in->n_contacts + 1) * sizeof *k);
    size_t n = 0, pairs = 0;
    for (size_t i = 0; i < in->n_contacts; i++) {
        const PlanContact *c = &in->contact[i];
        if (turn[c->q] - turn[c->p] != c->step) continue;
        const PlanPiece *p = &in->piece[c->p], *q = &in->piece[c->q];
        const double pu = (double)c->pu + c->gap_u - p->u, pv = (double)c->pv + c->gap_v - p->v, qu = (double)c->qu - q->u, qv = (double)c->qv - q->v;
        const double cp = cos(angle[c->p]), sp = sin(angle[c->p]), cq = cos(angle[c->q]), sq = sin(angle[c->q]);
        k[n].key = (uint64_t)c->p << 32 | (uint32_t)c->q;
        k[n].dx = cp * pu - sp * pv - (cq * qu - sq * qv);
        k[n++].dy = sp * pu + cp * pv - (sq * qu + cq * qv);
    }
    qsort(k, n, sizeof *k, by_pair);
    for (size_t i = 0; i < n; i++) pairs += i == 0 || k[i].key != k[i - 1].key;
    UnrollContact *out = ARENA_ALLOC(arena, (pairs + 1) * sizeof *out);
    pairs = 0;
    for (size_t i = 0; i < n;) {
        size_t e = i;
        double x = 0.0, y = 0.0, s = 0.0;
        for (; e < n && k[e].key == k[i].key; e++) {
            x += k[e].dx;
            y += k[e].dy;
        }
        const double m = (double)(e - i);
        x /= m;
        y /= m;
        for (size_t j = i; j < e; j++) s += (k[j].dx - x) * (k[j].dx - x) + (k[j].dy - y) * (k[j].dy - y);
        out[pairs++] = (UnrollContact){(int32_t)(k[i].key >> 32), (int32_t)(k[i].key & UINT32_MAX), (float)x, (float)y,
                                       (float)sqrt(s / m), (float)m};
        i = e;
    }
    *n_out = pairs;
    return out;
}

static double wrap_angle(double a) { return a - 2.0 * M_PI * floor(a / (2.0 * M_PI) + 0.5); }

/* Place all pieces; turn the ones that stand wrong and place again until none gains by a further turn. */
static int place_all(Arena_T arena, const Input *in, const int32_t *turn, FILE *log, double *angle, UnrollPlace *place, UnrollReport *rep)
{
    const int32_t n = (int32_t)in->n_pieces;
    UnrollSample *s = ARENA_ALLOC(arena, (in->n_samples + 1) * sizeof *s);
    for (size_t i = 0; i < in->n_samples; i++) {
        const PlanSample *a = &in->sample[i];
        s[i] = (UnrollSample){a->piece, a->psi + (float)turn[a->piece], a->z, a->radius, a->u, a->v};
    }
    StripUnroll_upright(arena, n, s, in->n_samples, angle);
    for (int32_t i = 0; i < n; i++) if (fabs(angle[i]) < UNROLL_TURN_START_DEG * M_PI / 180.0) angle[i] = 0.0;
    for (int round = 0;; round++) {
        const Arena_Mark mark = Arena_save(arena);
        size_t nc = 0;
        int32_t more = 0, turned = 0;
        for (size_t i = 0; i < in->n_samples; i++) {        /* points about the piece's centre, turned as it stands */
            const PlanSample *a = &in->sample[i];
            const double c = cos(angle[a->piece]), e = sin(angle[a->piece]), u = (double)a->u - in->piece[a->piece].u, v = (double)a->v - in->piece[a->piece].v;
            s[i].u = (float)(c * u - e * v);
            s[i].v = (float)(e * u + c * v);
        }
        const UnrollContact *ct = meet(arena, in, turn, angle, &nc);
        const int status = StripUnroll_place(arena, n, s, in->n_samples, ct, nc, in->box[0], place, rep);
        Arena_restore(arena, mark);
        if (status != 0) return fail("the position fit failed");
        for (int32_t i = 0; i < n; i++) {
            turned += angle[i] != 0.0;
            more += place[i].misfit - place[i].misfit_turned > UNROLL_TURN_GAIN_PX;
        }
        if (log) {
            fprintf(log, "[orch] status placed %d pieces: %d turned, %d more to turn; contacts %.0f px apart (90%%: %.0f), %d rounds%s\n", n,
                    turned, more, rep->contact_median, rep->contact_p90, rep->rounds, rep->converged ? "" : " (work limit)");
            fflush(log);
        }
        if (!rep->converged) return fail("the position fit did not settle within its work limit");
        if (more == 0 || round == UNROLL_TURN_ROUNDS) return 0;
        for (int32_t i = 0; i < n; i++)
            if (place[i].misfit - place[i].misfit_turned > UNROLL_TURN_GAIN_PX) angle[i] = wrap_angle(angle[i] + place[i].angle);
    }
}

/* ---------------------------------------------------------------- the pieces at the scale of the decisions */

typedef struct Cells {                  /* the owner page at one pixel per cell, one block per row of the old page */
    const PlanRow *row;
    int32_t  n_rows, w, h;              /* cells per row block */
    uint16_t *owner;
} Cells;

static void sample_tile(void *ctx, int32_t x, int32_t y, int32_t w, int32_t h, const uint8_t *const *px)
{
    const Cells *c = ctx;
    const uint16_t *v = (const uint16_t *)(const void *)px[0];
    for (int32_t r = 0; r < c->n_rows; r++) {
        const int32_t top = c->row[r].top;
        for (int32_t py = y; py < y + h; py++) {
            const int32_t ly = py - top;
            if (ly < 0 || ly / CELL >= c->h || ly % CELL != CELL / 2) continue;
            for (int32_t px_ = x + (CELL + CELL / 2 - x % CELL) % CELL; px_ < x + w; px_ += CELL)
                if (px_ / CELL < c->w)
                    c->owner[((size_t)r * (size_t)c->h + (size_t)(ly / CELL)) * (size_t)c->w + (size_t)(px_ / CELL)] =
                        v[(size_t)(py - y) * PLAN_TILE + (size_t)(px_ - x)];
        }
    }
}

typedef struct Shape {                  /* a piece on the new strip, in cells */
    UnrollMask mask;                    /* on = measured papyrus */
    uint8_t   *column;                  /* mask.w: 1 = any of its pixels, grown ones too, in this column */
    int32_t    lo[MAX_ROWS][2], hi[MAX_ROWS][2];    /* its cells on the old page, per row; hi < lo = none */
    uint32_t   cells;
} Shape;

/* Old strip px of the centre of a cell of the new strip. */
static void old_point(const PlanPiece *p, const PlanPlace *to, double nx, double ny, double *x, double *y)
{
    const double a = UnrollPlan_spin(p, to), c = cos(a), s = sin(a), dx = nx - to->x, dy = ny - to->y;
    *x = p->x + c * dx + s * dy;
    *y = p->y - s * dx + c * dy;
}

static int32_t code_at(const Cells *c, int32_t r, double x, double y)
{
    const double px = floor((x - c->row[r].start + c->row[r].left) / CELL), py = floor(y / CELL);
    if (px < 0.0 || py < 0.0 || px >= c->w || py >= c->h) return 0;
    return c->owner[((size_t)r * (size_t)c->h + (size_t)py) * (size_t)c->w + (size_t)px];
}

static void shape_piece(Arena_T arena, const Input *in, const Cells *c, int32_t i, const PlanPlace *to, Shape *s)
{
    const PlanPiece *p = &in->piece[i];
    const double a = UnrollPlan_spin(p, to), co = cos(a), si = sin(a);
    double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
    for (int32_t r = 0; r < c->n_rows; r++) {
        if (s->hi[r][0] < s->lo[r][0]) continue;
        for (int k = 0; k < 4; k++) {                       /* corners of its cells on the old strip -> new strip */
            const double x = (double)CELL * (k & 1 ? s->hi[r][0] + 1 : s->lo[r][0]) - c->row[r].left + c->row[r].start - p->x;
            const double y = (double)CELL * (k & 2 ? s->hi[r][1] + 1 : s->lo[r][1]) - p->y;
            const double q[2] = {to->x + co * x - si * y, to->y + si * x + co * y};
            for (int d = 0; d < 2; d++) {
                if (q[d] < lo[d]) lo[d] = q[d];
                if (q[d] > hi[d]) hi[d] = q[d];
            }
        }
    }
    if (!(hi[0] >= lo[0])) lo[0] = hi[0] = lo[1] = hi[1] = 0.0;     /* no pixel at all */
    const int32_t x0 = (int32_t)floor(lo[0] / CELL), y0 = (int32_t)floor(lo[1] / CELL);
    s->mask.x = x0;
    s->mask.y = y0;
    s->mask.w = (int32_t)ceil(hi[0] / CELL) - x0 + 1;
    s->mask.h = (int32_t)ceil(hi[1] / CELL) - y0 + 1;
    uint8_t *on = ARENA_CALLOC(arena, (size_t)s->mask.w * (size_t)s->mask.h, 1);
    s->column = ARENA_CALLOC(arena, s->mask.w, 1);
    s->mask.on = on;
    s->cells = 0;
    for (int32_t y = 0; y < s->mask.h; y++)
        for (int32_t x = 0; x < s->mask.w; x++) {
            double ox, oy;
            old_point(p, to, ((double)(x0 + x) + 0.5) * CELL, ((double)(y0 + y) + 0.5) * CELL, &ox, &oy);
            for (int32_t r = 0; r < c->n_rows; r++) {
                if (s->hi[r][0] < s->lo[r][0]) continue;
                const int32_t v = code_at(c, r, ox, oy);
                if (v == 0 || in->owner[v & PLAN_CODE_MASK].piece != i) continue;
                s->column[x] = 1;
                if (v >> PLAN_CLASS_SHIFT == PLAN_MEASURED && !on[(size_t)y * (size_t)s->mask.w + (size_t)x]) {
                    on[(size_t)y * (size_t)s->mask.w + (size_t)x] = 1;
                    s->cells++;
                }
            }
        }
}

typedef struct Weighted { double v, w; int32_t i; } Weighted;

static int by_value(const void *pa, const void *pb)
{
    const Weighted *a = pa, *b = pb;
    if (a->v != b->v) return a->v < b->v ? -1 : 1;
    return a->i < b->i ? -1 : a->i > b->i;
}

static int write_plan(const char *prefix, const Input *in, const PlanPlace *to, const int32_t *cut, int32_t n_rows, const PlanGap *gap, int32_t n_gaps)
{
    char path[1024];
    const RollSection s[3] = {{"place", sizeof *to, in->n_pieces, to}, {"cut", sizeof *cut, (size_t)n_rows + 1, cut},
                              {"gap", sizeof *gap, (size_t)n_gaps, gap}};
    if (snprintf(path, sizeof path, "%s.tab", prefix) >= (int)sizeof path || RollTable_save(path, s, 3) != 0) return fail("the plan cannot be written");
    snprintf(path, sizeof path, "%s.csv", prefix);
    FILE *f = fopen(path, "w");
    if (!f) return fail("the plan's list cannot be written");
    fprintf(f, "id,whole_turns,strip_x,row_y,row,turned_deg,parked,rank,papyrus_px,hidden_share,misfit_px,old_strip_x,old_y,old_turned_deg\n");
    for (size_t i = 0; i < in->n_pieces; i++) {
        int32_t r = 0;
        while (r + 1 < n_rows && to[i].x >= cut[r + 1]) r++;
        fprintf(f, "%d,%d,%.1f,%.1f,%d,%.2f,%d,%d,%.0f,%.4f,%.1f,%.1f,%.1f,%.2f\n", to[i].id, to[i].turn, to[i].x, to[i].y, r + 1,
                to[i].angle * 180.0 / M_PI, to[i].parked, to[i].rank, in->piece[i].area, to[i].cells ? (double)to[i].hidden / to[i].cells : 0.0,
                to[i].misfit, in->piece[i].x, in->piece[i].y, in->piece[i].angle * 180.0 / M_PI);
    }
    return fclose(f) == 0 ? 0 : fail("the plan's list cannot be written");
}

/* Everything that follows from the numbers: places, shapes, what lies on what. */
typedef struct Layout {
    int32_t    *turn;                   /* whole turns, per piece */
    uint8_t    *unknown, *parked;
    double     *angle;
    UnrollPlace *place;
    UnrollReport fit;
    PlanPlace  *to;
    Shape      *shape;
    int32_t    *rank;                   /* pieces, largest first */
    uint32_t   *hidden;
    int32_t     right;                  /* cells from the first to the last papyrus */
    double      offset_y, hidden_before, cells;
} Layout;

/* The box of every piece's cells on the old page. */
static int bound_shapes(const Input *in, const Cells *c, Shape *shape)
{
    for (size_t i = 0; i < in->n_pieces; i++)
        for (int32_t r = 0; r < c->n_rows; r++) {
            shape[i].lo[r][0] = shape[i].lo[r][1] = INT32_MAX;
            shape[i].hi[r][0] = shape[i].hi[r][1] = -1;
        }
    for (int32_t r = 0; r < c->n_rows; r++)
        for (int32_t y = 0; y < c->h; y++)
            for (int32_t x = 0; x < c->w; x++) {
                const uint16_t v = c->owner[((size_t)r * (size_t)c->h + (size_t)y) * (size_t)c->w + (size_t)x];
                if (v == 0) continue;
                const uint32_t code = v & PLAN_CODE_MASK;
                if (code >= in->n_owners || in->owner[code].piece < 0) return fail("a pixel of the owner page belongs to no piece");
                Shape *s = &shape[in->owner[code].piece];
                if (x < s->lo[r][0]) s->lo[r][0] = x;
                if (y < s->lo[r][1]) s->lo[r][1] = y;
                if (x > s->hi[r][0]) s->hi[r][0] = x;
                if (y > s->hi[r][1]) s->hi[r][1] = y;
            }
    return 0;
}

static int32_t band_top_of(const Input *in, const Layout *l)
{
    return (int32_t)ceil((l->offset_y + in->box[0] * l->fit.rise + UNROLL_BAND_GAP_PX) / CELL);
}

static int lay_out(Arena_T arena, const Input *in, const Cells *c, const Shape *bounds, FILE *log, Layout *l)
{
    const int32_t n = (int32_t)in->n_pieces;
    l->angle = ARENA_CALLOC(arena, n, sizeof *l->angle);
    l->place = ARENA_ALLOC(arena, in->n_pieces * sizeof *l->place);
    if (place_all(arena, in, l->turn, log, l->angle, l->place, &l->fit) != 0) return -1;

    Weighted *w = ARENA_ALLOC(arena, in->n_pieces * sizeof *w);
    l->to = ARENA_CALLOC(arena, n, sizeof *l->to);
    l->parked = ARENA_CALLOC(arena, n, 1);
    for (int32_t i = 0; i < n; i++) {
        PlanPlace *t = &l->to[i];
        t->id = in->piece[i].id;
        t->turn = l->turn[i];
        t->angle = l->angle[i];
        t->misfit = l->place[i].misfit;
        t->x = l->place[i].x;
        t->y = l->place[i].y;
        if (l->place[i].samples == 0) l->unknown[i] = 1;
        if (l->unknown[i]) {                                /* nothing tells where it belongs: at the end, below */
            t->x = l->fit.length;
            l->parked[i] = 1;
        }
        if (UnrollPlan_spin(&in->piece[i], t) == 0.0) {     /* it only moves: by whole pixels */
            t->x = in->piece[i].x + rint(t->x - in->piece[i].x);
            t->y = in->piece[i].y + rint(t->y - in->piece[i].y);
        }
    }

    /* the pieces at the scale of the decisions; the strip starts with its first pixel, and as high as the papyrus allows: what
     * is left below the roll is room for the parked pieces */
    l->shape = ARENA_ALLOC(arena, in->n_pieces * sizeof *l->shape);
    memcpy(l->shape, bounds, in->n_pieces * sizeof *l->shape);
    int32_t left = INT32_MAX, top = INT32_MAX;
    for (int32_t i = 0; i < n; i++) {
        shape_piece(arena, in, c, i, &l->to[i], &l->shape[i]);
        if (l->parked[i] || l->shape[i].cells == 0) continue;
        if (l->shape[i].mask.x < left) left = l->shape[i].mask.x;
        if (l->shape[i].mask.y < top) top = l->shape[i].mask.y;
    }
    if (left == INT32_MAX) return fail("no piece can be placed");
    const int32_t down = UNROLL_ROW_MARGIN_PX / CELL - top;
    l->offset_y = (double)down * CELL;
    l->right = 0;
    l->cells = 0.0;
    for (int32_t i = 0; i < n; i++) {
        UnrollMask *m = &l->shape[i].mask;
        m->x -= left;
        m->y += down;
        l->to[i].x -= (double)left * CELL;
        l->to[i].y += (double)down * CELL;
        if (!l->parked[i] && m->x + m->w > l->right) l->right = m->x + m->w;
        w[i] = (Weighted){-(double)l->shape[i].cells, 1.0, i};
        l->cells += l->shape[i].cells;
    }
    qsort(w, in->n_pieces, sizeof *w, by_value);

    /* what lies on what */
    UnrollMask *mask = ARENA_ALLOC(arena, in->n_pieces * sizeof *mask);
    uint8_t *none = ARENA_ALLOC(arena, in->n_pieces);
    double under = 0.0;
    l->rank = ARENA_ALLOC(arena, in->n_pieces * sizeof *l->rank);
    l->hidden = ARENA_ALLOC(arena, in->n_pieces * sizeof *l->hidden);
    for (int32_t k = 0; k < n; k++) {
        l->rank[k] = w[k].i;
        l->to[l->rank[k]].rank = k;
        l->to[k].cells = l->shape[k].cells;
        mask[k] = l->shape[k].mask;
        none[k] = l->parked[k];
    }
    StripUnroll_overlaps(arena, mask, n, l->rank, l->right, c->h, 2.0, l->right, c->h, none, l->hidden);    /* with nothing parked */
    for (int32_t i = 0; i < n; i++) under += l->hidden[i];
    l->hidden_before = l->cells > 0.0 ? under / l->cells : 0.0;
    StripUnroll_overlaps(arena, mask, n, l->rank, l->right, c->h, UNROLL_HIDDEN_MAX, c->w, c->h - band_top_of(in, l), l->parked, l->hidden);
    return 0;
}

int UnrollPlan_turns(Arena_T arena, const char *table, const char *out, FILE *log, RollTurnsReport *report)
{
    Input in;
    if (load(arena, table, &in) != 0) return -1;
    int32_t *turn = ARENA_ALLOC(arena, in.n_pieces * sizeof *turn);
    if (RollTurns_solve(arena, (int32_t)in.n_pieces, in.patch, (int32_t)in.n_patches, in.join, in.n_joins, in.layer, in.n_layers, ROLL_TURNS_HOLD_AREA, log, turn, NULL, report) != 0)
        return fail("the turn fit failed");
    const RollSection s = {"piece", sizeof *turn, in.n_pieces, turn};
    return RollTable_save(out, &s, 1) == 0 ? 0 : fail("the numbers cannot be written");
}

int UnrollPlan_make(Arena_T arena, const char *table, const char *owner_page, double hold_area, const char *prefix, FILE *log, PlanReport *report)
{
    PlanReport rep;
    Input in;
    TilePageInfo page;
    Layout l;
    memset(&rep, 0, sizeof rep);
    memset(&l, 0, sizeof l);
    if (report) *report = rep;
    if (load(arena, table, &in) != 0) return -1;
    if (TilePyramid_info(owner_page, &page) != 0 || page.bytes != 2 || page.tile != PLAN_TILE) return fail("the owner page cannot be read");
    const int32_t n = (int32_t)in.n_pieces, n_rows = (int32_t)in.n_rows;
    const int32_t row_h = n_rows > 1 ? in.row[1].top - in.row[0].top - UNROLL_ROW_SPACE_PX : page.h;
    rep.pieces = n;

    Cells c = {in.row, n_rows, page.w / CELL, row_h / CELL, NULL};
    c.owner = ARENA_CALLOC(arena, (size_t)n_rows * (size_t)c.w * (size_t)c.h, sizeof *c.owner);
    if (TilePyramid_each(&owner_page, 1, 0, page.h, sample_tile, &c) != 0) return fail("the owner page cannot be read");
    Shape *bounds = ARENA_CALLOC(arena, n, sizeof *bounds);
    if (bound_shapes(&in, &c, bounds) != 0) return -1;

    l.turn = ARENA_ALLOC(arena, in.n_pieces * sizeof *l.turn);
    l.unknown = ARENA_ALLOC(arena, in.n_pieces);
    if (RollTurns_solve(arena, n, in.patch, (int32_t)in.n_patches, in.join, in.n_joins, in.layer, in.n_layers, hold_area, log, l.turn, l.unknown,
                        &rep.turns) != 0)
        return fail("the turn fit failed");
    for (int32_t i = 0; i < n; i++) l.unknown[i] = !l.unknown[i];
    if (lay_out(arena, &in, &c, bounds, log, &l) != 0) return -1;

    rep.place = l.fit;
    rep.offset_y = l.offset_y;
    rep.hidden_before = l.hidden_before;

    /* shorten the empty stretches where the strip would not fit, then break it into rows */
    UnrollMask *mask = ARENA_ALLOC(arena, in.n_pieces * sizeof *mask);
    uint32_t *papyrus = ARENA_CALLOC(arena, (size_t)l.right + 1, sizeof *papyrus);
    for (int32_t i = 0; i < n; i++) {
        mask[i] = l.shape[i].mask;
        for (int32_t x = 0; x < mask[i].w && !l.parked[i]; x++) {
            uint32_t m = l.shape[i].column[x];              /* 1 = something is there, so the column is not empty */
            for (int32_t y = 0; y < mask[i].h; y++) m += mask[i].on[(size_t)y * (size_t)mask[i].w + (size_t)x];
            papyrus[mask[i].x + x] += m;
        }
    }
    int32_t *moved = ARENA_ALLOC(arena, ((size_t)l.right + 1) * sizeof *moved);
    const int fits = l.right <= n_rows * (c.w - UNROLL_ROW_REACH_PX / CELL);
    const int32_t columns = StripUnroll_shorten(papyrus, l.right, fits ? l.right + 1 : UNROLL_EMPTY_MAX_PX / CELL, moved);
    uint32_t *after = ARENA_CALLOC(arena, (size_t)columns + 1, sizeof *after);
    PlanGap *gap = ARENA_ALLOC(arena, ((size_t)l.right + 1) * sizeof *gap);
    for (int32_t x = 0; x < l.right; x++) {
        if (papyrus[x]) after[moved[x]] = papyrus[x];
        const int32_t skip = x + 1 - moved[x + 1] - (x - moved[x]);
        if (skip <= 0) continue;
        if (rep.gaps > 0 && gap[rep.gaps - 1].at == moved[x + 1] * CELL) gap[rep.gaps - 1].taken += skip * CELL;
        else gap[rep.gaps++] = (PlanGap){moved[x + 1] * CELL, skip * CELL};
    }
    rep.columns = columns * CELL;
    rep.taken = (l.right - columns) * CELL;
    int32_t cut[MAX_ROWS + 1];
    if (StripUnroll_rows(after, columns, c.w, n_rows, UNROLL_ROW_REACH_PX / CELL, cut) != 0) return fail("the strip does not fit into the rows");
    for (int32_t i = 0; i < n; i++) {
        /* a piece that stays has papyrus in no column that is taken out: all of it moves with its first full column */
        int32_t at = mask[i].x + (l.parked[i] ? mask[i].w / 2 : 0);
        if (!l.parked[i]) while (at + 1 < l.right && !l.shape[i].column[at - mask[i].x] && at - mask[i].x + 1 < mask[i].w) at++;
        at = at < 0 ? 0 : at > l.right ? l.right : at;
        const int32_t d = moved[at] - at;
        PlanPlace *t = &l.to[i];
        mask[i].x += d;
        t->x += (double)d * CELL;
        t->hidden = l.parked[i] ? 0u : l.hidden[i];
        t->parked = !l.parked[i] ? 0 : l.unknown[i] ? 2 : 1;
        rep.parked += l.parked[i];
        rep.unknown += l.unknown[i];
        rep.turned += t->angle != 0.0;
        rep.parked_area += l.parked[i] ? t->cells : 0.0;
        rep.turned_area += t->angle != 0.0 ? t->cells : 0.0;
        rep.hidden += t->hidden;
    }
    if (l.cells > 0.0) {
        rep.parked_area /= l.cells;
        rep.turned_area /= l.cells;
        rep.hidden /= l.cells;
    }
    const UnrollMask *was = memcpy(ARENA_ALLOC(arena, in.n_pieces * sizeof *mask), mask, in.n_pieces * sizeof *mask);
    if (StripUnroll_park(arena, mask, n, l.rank, columns, c.h, band_top_of(&in, &l), c.h, cut, n_rows, l.parked) != 0)
        return fail("there is no room below the strip for a parked piece");
    for (int32_t i = 0; i < n; i++) {
        l.to[i].x += (double)(mask[i].x - was[i].x) * CELL;
        l.to[i].y += (double)(mask[i].y - was[i].y) * CELL;
    }
    for (int32_t r = 0; r <= n_rows; r++) cut[r] *= CELL;
    if (write_plan(prefix, &in, l.to, cut, n_rows, gap, rep.gaps) != 0) return -1;
    if (report) *report = rep;
    return 0;
}
