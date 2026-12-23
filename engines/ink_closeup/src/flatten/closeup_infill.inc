/* Cartesian thin-plate continuation. Unlike the cylindrical ribbon solve,
 * this operates on the actual sheet frame, in all three world coordinates.
 * The first pass is anchored only to observations. A second pass closes
 * enclosed gaps in already generated surface without moving its collar or
 * relabelling generated geometry as observed papyrus. */
#define CS_INFILL_MAX_NODES 65536u

typedef struct CsInfillSystem {
    const CloseupGrid *g;
    const double *uv;
    const int32_t *index;
    const int32_t *owner;          /* with owner: index is fixed for every hole; a node is this hole's when owner says */
    int32_t region;
    int32_t component;
    int fill_collar;
    int n, nt, cap, dimensions;
    int *rows, *cols;
    double *values, *rhs;
    double origin[5];
} CsInfillSystem;

/* The node's unknown in this hole's system, or -1. */
static int32_t cs_infill_idx(const CsInfillSystem *s, size_t at)
{
    if (s->owner != NULL && s->owner[at] != s->region) return -1;
    return s->index[at];
}

/* A hole solved off the grid (the observation-collar pass's workers): the solution and the gate's verdict, applied and
 * printed in the hole's turn. */
typedef struct CsInfillOut {
    float *pos, *tu, *tv;          /* [3 count] when kept */
    int gate;                      /* refused with the gate's line due */
    const char *reason;
    size_t failed_at;
    double failed_lo, failed_hi, failed_dot, failed_det;
} CsInfillOut;

/* The hole passes' log (2026-12-11).  A completion step's fits each refuse thousands of small enclosed holes, and their
 * two lines a hole were 99% of the step's log (10-194 MB a close-up, ~600k lines), which the step's wrapper writes and
 * flushes line by line while the solver waits on the pipe.  By default a pass prints one tally of its holes by verdict;
 * VESUVIUS_CLOSEUP_INFILL_LOG=1 prints every hole's lines as before (and the tally). */
enum { CS_GATE_EQUATIONS, CS_GATE_FACTOR, CS_GATE_UV, CS_GATE_NONFINITE, CS_GATE_DEGENERATE, CS_GATE_ORIENTATION,
       CS_GATE_COMPRESSION, CS_GATE_STRETCH, CS_GATE_OTHER, CS_GATE_N };
static const char *const cs_gate_names[CS_GATE_N] = {
    "equations", "factor", "uv-orientation", "nonfinite", "world-degenerate", "orientation", "compression", "stretch",
    "other" };

typedef struct CsInfillTally {
    int verbose;                   /* every hole's lines, as before */
    size_t gate[CS_GATE_N];        /* solved and refused, by the gate's reason */
    size_t refused;                /* every refused hole (gated, or never solved) */
    size_t mixed, beyond;          /* refused unsolved: mixed components; beyond reach */
    size_t reused, solved;         /* solves taken from the hole record (CsHoleMemo); solves run */
} CsInfillTally;

static int cs_infill_verbose(void)
{
    const char *e = getenv("VESUVIUS_CLOSEUP_INFILL_LOG");
    return e != NULL && e[0] != '\0' && strcmp(e, "0") != 0;
}

/* A refused solve's line, or its count.  t == NULL: the line, as always. */
static void cs_infill_gate_note(CsInfillTally *t, const char *reason, size_t x0, size_t y0, size_t x1, size_t y1,
                                size_t ax, size_t ay, double lo, double hi, double dot, double det)
{
    int k = 0;
    if (t == NULL || t->verbose)
        fprintf(stderr,"    Cartesian infill gate: %s box=%zu,%zu..%zu,%zu at=%zu,%zu "
                "squared-scales=%.8g,%.8g orientation=%.8g uv-det=%.8g\n",reason,x0,y0,x1,y1,ax,ay,lo,hi,dot,det);
    if (t == NULL) return;
    while (k < CS_GATE_OTHER && strcmp(reason, cs_gate_names[k]) != 0) k++;
    t->gate[k]++;
}

/* A refused hole's line, or its count. */
static void cs_infill_refused_note(CsInfillTally *t, const char *collar, size_t count, size_t x0, size_t y0, size_t x1,
                                   size_t y1, int mixed, int beyond)
{
    if (t == NULL || t->verbose)
        fprintf(stderr,"  Cartesian infill refused: collar=%s nodes=%zu box=%zu,%zu..%zu,%zu mixed=%d beyond-reach=%d\n",
                collar,count,x0,y0,x1,y1,mixed,beyond);
    if (t == NULL) return;
    t->refused++;
    if (mixed) t->mixed++;
    else if (beyond) t->beyond++;
}

/* The pass's tally, one line. */
static void cs_infill_tally_print(const CsInfillTally *t, const char *collar, size_t holes, size_t filled,
                                  size_t filled_nodes)
{
    char line[640];
    size_t gated = 0, k = 0;
    int at = 0, listed = 0;
    for (k = 0; k < CS_GATE_N; k++) gated += t->gate[k];
    at += snprintf(line + at, sizeof line - (size_t)at, "  [holes] collar=%s: %zu enclosed, %zu filled (%zu nodes), "
                   "%zu refused: %zu by the gate", collar, holes, filled, filled_nodes, t->refused, gated);
    for (k = 0; k < CS_GATE_N && at > 0 && (size_t)at < sizeof line; k++)
        if (t->gate[k]) {
            at += snprintf(line + at, sizeof line - (size_t)at, "%s%s %zu", listed ? ", " : " (", cs_gate_names[k],
                           t->gate[k]);
            listed = 1;
        }
    if (at > 0 && (size_t)at < sizeof line)
        snprintf(line + at, sizeof line - (size_t)at, "%s, mixed %zu, beyond reach %zu, other %zu; solves %zu run, %zu "
                 "from the hole record\n", listed ? ")" : "", t->mixed, t->beyond,
                 t->refused - gated - t->mixed - t->beyond, t->solved, t->reused);
    fputs(line, stderr);
}

/* The holes of the fits of one grid (2026-12-11).  A completion pass refits its grid after each adopt round, and the
 * refit keeps every node its new observations cannot reach bit for bit (CloseupFitCache); the surface-collar pass
 * nevertheless solved every enclosed hole again, ~99% of them to be refused again (measured on 29 PHerc1545 close-ups:
 * the hole passes were 10-58% of a completion step).  A hole's verdict and fill are functions of the grid in its box
 * grown by 2 nodes, its window: the thin-plate rows (a node and its neighbours, around every node of the box grown by
 * 1), the local origin, the gate's triangles, the collar's components and reference normals and the region's own nodes
 * and distances all lie inside.  The pass meets its holes in scan order, after the earlier holes' fills, as before; a
 * hole met with the same first node, size and box as in the last fit, whose window holds the same bytes as when it was
 * solved, takes that solve's verdict and fill.  Any other hole is solved as always.  Exact by construction: the bytes
 * compared are every value the solve reads (state, component, pos, the reference normal, dist). */
#define CS_HOLE_WINDOW_NODE_BYTES 33u              /* state 1, component 4, pos 12, nrm 12, dist 4 */
#define CS_HOLE_MEMO_MAX_BYTES ((size_t)1 << 30)  /* past this a fit's record stops growing (its holes solve as always) */

typedef struct CsHoleRec {
    size_t start, count, x0, y0, x1, y1;   /* the hole: its first node in the scan, its size and box */
    size_t wx0, wy0, wx1, wy1;             /* its window: the box grown by 2 nodes, inside the grid */
    size_t snap, sol;                      /* its window's bytes in snap; kept: pos, tu, tv of its nodes in sol */
    int kept, gate;                        /* the verdict; gate: the refused solve's line (with its values below) */
    const char *reason;
    size_t failed_at;
    double lo, hi, dot, det;
} CsHoleRec;

typedef struct CsHoleTable {
    CsHoleRec *rec;
    size_t n, cap;
    uint8_t *snap;
    size_t nsnap, capsnap;
    float *sol;
    size_t nsol, capsol;
} CsHoleTable;

typedef struct CsHoleMemo {
    int valid;
    size_t ni, nj;
    double u0, v0, h, reach;
    CsHoleTable cur, next;                 /* the last fit's holes; this fit's, as the pass meets them */
    size_t reused, solved;                 /* the last pass's holes taken from the record; solved */
} CsHoleMemo;

static void cs_hole_table_free(CsHoleTable *t)
{
    free(t->rec); free(t->snap); free(t->sol);
    memset(t, 0, sizeof *t);
}

static void cs_hole_memo_free(CsHoleMemo *m)
{
    if (m == NULL) return;
    cs_hole_table_free(&m->cur);
    cs_hole_table_free(&m->next);
    memset(m, 0, sizeof *m);
}

/* Room for one more record, nsnap more window bytes and nsol more floats; 0, or -1 (no memory, or past the bound). */
static int cs_hole_table_reserve(CsHoleTable *t, size_t nsnap, size_t nsol)
{
    if (t->nsnap + nsnap + (t->nsol + nsol) * sizeof(float) > CS_HOLE_MEMO_MAX_BYTES) return -1;
    if (t->n == t->cap) {
        size_t cap = t->cap ? 2 * t->cap : 1024;
        CsHoleRec *r = (CsHoleRec *)realloc(t->rec, cap * sizeof *r);
        if (r == NULL) return -1;
        t->rec = r; t->cap = cap;
    }
    if (t->nsnap + nsnap > t->capsnap) {
        size_t cap = t->capsnap ? t->capsnap : ((size_t)1 << 20);
        uint8_t *s = NULL;
        while (cap < t->nsnap + nsnap) cap *= 2;
        s = (uint8_t *)realloc(t->snap, cap);
        if (s == NULL) return -1;
        t->snap = s; t->capsnap = cap;
    }
    if (t->nsol + nsol > t->capsol) {
        size_t cap = t->capsol ? t->capsol : ((size_t)1 << 16);
        float *s = NULL;
        while (cap < t->nsol + nsol) cap *= 2;
        s = (float *)realloc(t->sol, cap * sizeof *s);
        if (s == NULL) return -1;
        t->sol = s; t->capsol = cap;
    }
    return 0;
}

/* The window's bytes, row by row: each row's state, component, pos, nrm and dist runs. */
static void cs_hole_window_copy(const CloseupGrid *g, size_t wx0, size_t wy0, size_t wx1, size_t wy1, uint8_t *dst)
{
    const size_t w = wx1 - wx0 + 1;
    size_t j = 0;
    for (j = wy0; j <= wy1; j++) {
        const size_t a = j * g->ni + wx0;
        memcpy(dst, g->state + a, w); dst += w;
        memcpy(dst, g->component + a, w * sizeof *g->component); dst += w * sizeof *g->component;
        memcpy(dst, g->pos + 3 * a, 3 * w * sizeof *g->pos); dst += 3 * w * sizeof *g->pos;
        memcpy(dst, g->nrm + 3 * a, 3 * w * sizeof *g->nrm); dst += 3 * w * sizeof *g->nrm;
        memcpy(dst, g->dist + a, w * sizeof *g->dist); dst += w * sizeof *g->dist;
    }
}

static int cs_hole_window_same(const CloseupGrid *g, size_t wx0, size_t wy0, size_t wx1, size_t wy1, const uint8_t *src)
{
    const size_t w = wx1 - wx0 + 1;
    size_t j = 0;
    for (j = wy0; j <= wy1; j++) {
        const size_t a = j * g->ni + wx0;
        if (memcmp(src, g->state + a, w) != 0) return 0;
        src += w;
        if (memcmp(src, g->component + a, w * sizeof *g->component) != 0) return 0;
        src += w * sizeof *g->component;
        if (memcmp(src, g->pos + 3 * a, 3 * w * sizeof *g->pos) != 0) return 0;
        src += 3 * w * sizeof *g->pos;
        if (memcmp(src, g->nrm + 3 * a, 3 * w * sizeof *g->nrm) != 0) return 0;
        src += 3 * w * sizeof *g->nrm;
        if (memcmp(src, g->dist + a, w * sizeof *g->dist) != 0) return 0;
        src += w * sizeof *g->dist;
    }
    return 1;
}

/* A hole's window: its box grown by 2 nodes, inside the grid (w = wx0, wy0, wx1, wy1); its bytes. */
static size_t cs_hole_window(const CloseupGrid *g, size_t x0, size_t y0, size_t x1, size_t y1, size_t w[4])
{
    w[0] = x0 >= 2 ? x0-2 : 0; w[1] = y0 >= 2 ? y0-2 : 0;
    w[2] = x1+2 < g->ni ? x1+2 : g->ni-1; w[3] = y1+2 < g->nj ? y1+2 : g->nj-1;
    return (w[2]-w[0]+1)*(w[3]-w[1]+1)*CS_HOLE_WINDOW_NODE_BYTES;
}

/* A pass begins: the last fit's record holds when it was taken on this grid with this reach. */
static void cs_hole_memo_begin(CsHoleMemo *m, const CloseupGrid *g, double reach)
{
    if (!(m->valid && m->ni == g->ni && m->nj == g->nj && m->u0 == g->u0 && m->v0 == g->v0 && m->h == g->h &&
          m->reach == reach)) {
        m->cur.n = m->cur.nsnap = m->cur.nsol = 0;
    }
    m->next.n = m->next.nsnap = m->next.nsol = 0;
    m->valid = 0;                          /* until this pass's record is complete */
}

/* A pass ended: its record becomes the next fit's.  ok == 0: nothing is kept. */
static void cs_hole_memo_end(CsHoleMemo *m, const CloseupGrid *g, double reach, int ok)
{
    CsHoleTable t = m->cur;
    m->cur = m->next; m->next = t;
    m->next.n = m->next.nsnap = m->next.nsol = 0;
    m->ni = g->ni; m->nj = g->nj; m->u0 = g->u0; m->v0 = g->v0; m->h = g->h; m->reach = reach;
    m->valid = ok;
}

static double cs_infill_coordinate(const CloseupGrid *g, const double *uv, size_t at, int d)
{
    return d < 3 ? g->pos[3*at+(size_t)d] : uv[2*at+(size_t)(d-3)];
}

static int cs_infill_known(const CloseupGrid *g, size_t at, int fill_collar)
{
    return g->state[at] == CLOSEUP_NODE_DATA ||
           (fill_collar && g->state[at] == CLOSEUP_NODE_FILL);
}

static void cs_infill_row(CsInfillSystem *s, const size_t *nodes, const double *weights, int count)
{
    if (s->nt < 0) return;
    int active = 0;
    double fixed[5] = {0};
    for (int k = 0; k < count; k++) {
        size_t at = nodes[k];
        if (cs_infill_idx(s, at) >= 0) { active++; continue; }
        if (!cs_infill_known(s->g,at,s->fill_collar) || s->g->component[at] != s->component) return;
        for (int d = 0; d < s->dimensions; d++) {
            double p = cs_infill_coordinate(s->g,s->uv,at,d);
            if (!isfinite(p)) return;
            fixed[d] += weights[k]*(p-s->origin[d]);
        }
    }
    if (!active) return;
    for (int k = 0; k < count; k++) {
        int a = cs_infill_idx(s, nodes[k]); if (a < 0) continue;
        for (int d = 0; d < s->dimensions; d++) s->rhs[(size_t)d*(size_t)s->n+(size_t)a] -= weights[k]*fixed[d];
        for (int j = 0; j <= k; j++) {
            int b = cs_infill_idx(s, nodes[j]); if (b < 0) continue;
            if (s->nt >= s->cap) { s->nt = -1; return; }
            s->rows[s->nt] = a > b ? a : b;
            s->cols[s->nt] = a > b ? b : a;
            s->values[s->nt++] = weights[k]*weights[j];
        }
    }
}

static double cs_infill_point(const CsInfillSystem *s, const double *solution, size_t at, int d)
{
    const int32_t a = cs_infill_idx(s, at);
    if (a < 0) return cs_infill_coordinate(s->g,s->uv,at,d);
    double value = solution[(size_t)d*(size_t)s->n+(size_t)a]+s->origin[d];
    /* The gates inspect the same float world points that will be exported. */
    return d < 3 ? (double)(float)value : value;
}

/* owner == NULL: index is set for the hole's nodes and cleared after, and a kept solution is written to the grid.
 * owner: index already holds every hole's numbering (owner[at] = its hole), and the solution and the gate's verdict
 * go to out (the grid is only read: several holes may solve at once).
 * The written path's refusal is noted on tally (cs_infill_gate_note), and its values given to verdict when asked. */
static int cs_infill_solve(CloseupGrid *g, const int32_t *nodes, size_t count, int32_t *index,
                            size_t x0, size_t y0, size_t x1, size_t y1, int32_t component,
                            const double normal[3], int fill_collar, int preserve_faces,
                            int provisional, double *uv, const int32_t *owner, int32_t region, CsInfillOut *out,
                            CsInfillTally *tally, CsInfillOut *verdict)
{
    size_t box = (x1-x0+3)*(y1-y0+3);
    if (count > CS_INFILL_MAX_NODES || box > 4*CS_INFILL_MAX_NODES) return 0;
    CsInfillSystem s = {0}; SparseFactor_T factor = NULL; double *solution = NULL;
    int kept = 0;
    const char *reason = "equations";
    size_t failed_at = 0;
    double failed_lo = 0, failed_hi = 0, failed_dot = 0, failed_det = 0;
    s.g = g; s.index = index; s.owner = owner; s.region = region; s.component = component; s.fill_collar = fill_collar;
    s.uv = uv; s.dimensions = uv ? 5 : 3;
    s.n = (int)count; s.cap = (int)(22*box);
    s.rows = (int *)malloc((size_t)s.cap*sizeof(int)); s.cols = (int *)malloc((size_t)s.cap*sizeof(int));
    s.values = (double *)malloc((size_t)s.cap*sizeof(double));
    s.rhs = (double *)calloc((size_t)s.dimensions*count,sizeof(double));
    solution = (double *)malloc((size_t)s.dimensions*count*sizeof(double));
    if (!s.rows || !s.cols || !s.values || !s.rhs || !solution) { kept = -1; goto done; }
    /* Local world origin avoids cancellation at large scan coordinates. */
    for (size_t j = y0-1; j <= y1+1; j++) for (size_t i = x0-1; i <= x1+1; i++) {
        size_t at = j*g->ni+i;
        if (cs_infill_known(g,at,fill_collar)) {
            for (int d = 0; d < s.dimensions; d++) s.origin[d] = cs_infill_coordinate(g,uv,at,d);
            goto origin_found;
        }
    }
origin_found:
    if (owner == NULL) for (size_t k = 0; k < count; k++) index[(size_t)nodes[k]] = (int32_t)k;
    for (size_t j = y0-1; j <= y1+1; j++) for (size_t i = x0-1; i <= x1+1; i++) {
        size_t at = j*g->ni+i;
        const double second[3] = {1,-2,1};
        const double mixed[4] = {.3535533905932738,-.3535533905932738,-.3535533905932738,.3535533905932738};
        /* ||X_uu||^2 + 2||X_uv||^2 + ||X_vv||^2, with a fixed two-row collar. */
        if (i > 0 && i+1 < g->ni) {
            size_t row[3] = {at-1,at,at+1}; cs_infill_row(&s,row,second,3);
        }
        if (j > 0 && j+1 < g->nj) {
            size_t row[3] = {at-g->ni,at,at+g->ni}; cs_infill_row(&s,row,second,3);
        }
        if (i > 0 && i+1 < g->ni && j > 0 && j+1 < g->nj) {
            size_t row[4] = {at-g->ni-1,at-g->ni+1,at+g->ni-1,at+g->ni+1};
            cs_infill_row(&s,row,mixed,4);
        }
        if (s.nt < 0) goto done;
    }
    reason = "factor";
    if (!s.nt || Sparse_factor_spd(s.n,s.nt,s.rows,s.cols,s.values,&factor) ||
        Sparse_factor_solve_multi(factor,s.rhs,solution,s.dimensions)) goto done;
    /* Test every triangle touching this hole, including its diagonal and
     * boundary edges. A folded or stretched solution is refused as a whole. */
    for (size_t j = y0-1; j <= y1; j++) for (size_t i = x0-1; i <= x1; i++) {
        size_t a = j*g->ni+i, corners[4] = {a,a+1,a+g->ni,a+g->ni+1};
        int tri[2][3] = {{0,1,3},{0,3,2}};
        if (preserve_faces) {
            int unknown = 0, missing = -1;
            for (int k = 0; k < 4; k++) if (cs_infill_idx(&s, corners[k]) >= 0) { unknown++; missing = k; }
            /* A retained three-corner face owns its old diagonal. Inserting
             * the fourth corner adds its complement, never retriangulates or
             * overlaps that face. The exporter must use the same topology. */
            if (unknown == 1 && (missing == 0 || missing == 3)) {
                tri[0][0] = 0; tri[0][1] = 1; tri[0][2] = 2;
                tri[1][0] = 1; tri[1][1] = 3; tri[1][2] = 2;
            }
        }
        for (int t = 0; t < 2; t++) {
            size_t v[3]; int active = 0, valid = 1;
            double e[3], f[3], cross[3], ee = 0, ff = 0, ef = 0, dot = 0;
            for (int k = 0; k < 3; k++) {
                v[k] = corners[tri[t][k]]; active += cs_infill_idx(&s, v[k]) >= 0;
                if (cs_infill_idx(&s, v[k]) < 0 && (!cs_infill_known(g,v[k],fill_collar) || g->component[v[k]] != component)) valid = 0;
            }
            if (!active || !valid) continue;
            double au = g->h*((double)(v[1]%g->ni)-(double)(v[0]%g->ni));
            double av = g->h*((double)(v[1]/g->ni)-(double)(v[0]/g->ni));
            double bu = g->h*((double)(v[2]%g->ni)-(double)(v[0]%g->ni));
            double bv = g->h*((double)(v[2]/g->ni)-(double)(v[0]/g->ni));
            if (uv) {
                au = cs_infill_point(&s,solution,v[1],3)-cs_infill_point(&s,solution,v[0],3);
                av = cs_infill_point(&s,solution,v[1],4)-cs_infill_point(&s,solution,v[0],4);
                bu = cs_infill_point(&s,solution,v[2],3)-cs_infill_point(&s,solution,v[0],3);
                bv = cs_infill_point(&s,solution,v[2],4)-cs_infill_point(&s,solution,v[0],4);
            }
            double det = au*bv-av*bu;
            if (!(det > 0) || !isfinite(det)) {
                reason = "uv-orientation"; failed_at = a; failed_det = det; goto done;
            }
            for (int d = 0; d < 3; d++) {
                double p = cs_infill_point(&s,solution,v[0],d);
                double edge = cs_infill_point(&s,solution,v[1],d)-p;
                double across = cs_infill_point(&s,solution,v[2],d)-p;
                e[d] = (edge*bv-across*av)/det;
                f[d] = (across*au-edge*bu)/det;
                ee += e[d]*e[d]; ff += f[d]*f[d]; ef += e[d]*f[d];
            }
            for (int d = 0; d < 3; d++) {
                cross[d] = e[(d+1)%3]*f[(d+2)%3]-e[(d+2)%3]*f[(d+1)%3];
                dot += cross[d]*normal[d];
            }
            double disc = hypot(ee-ff,2*ef), hi = .5*(ee+ff+disc);
            double area2 = cross[0]*cross[0]+cross[1]*cross[1]+cross[2]*cross[2];
            double lo = hi > 0 ? area2/hi : 0;
            if (!isfinite(hi) || !isfinite(lo) || !(lo > 0) || !(dot > 0) ||
                (!provisional && (lo < .25 || hi > 4))) {
                reason = !isfinite(hi) || !isfinite(lo) ? "nonfinite" : !(lo > 0) ? "world-degenerate" :
                         !(dot > 0) ? "orientation" : lo < .25 ? "compression" : "stretch";
                failed_at = a; failed_lo = lo; failed_hi = hi; failed_dot = dot; failed_det = det;
                goto done;
            }
        }
    }
    if (out != NULL) {          /* the same values, for the hole's turn (cs_fill_holes_observed) */
        out->pos = (float *)malloc(3*count*sizeof(float)); out->tu = (float *)malloc(3*count*sizeof(float));
        out->tv = (float *)malloc(3*count*sizeof(float));
        if (!out->pos || !out->tu || !out->tv) { kept = -1; goto done; }
        for (size_t k = 0; k < count; k++) {
            size_t at = (size_t)nodes[k];
            for (int d = 0; d < 3; d++) {
                out->pos[3*k+(size_t)d] = (float)cs_infill_point(&s,solution,at,d);
                out->tu[3*k+(size_t)d] = (float)((cs_infill_point(&s,solution,at+1,d)-
                    cs_infill_point(&s,solution,at-1,d))/(2*g->h));
                out->tv[3*k+(size_t)d] = (float)((cs_infill_point(&s,solution,at+g->ni,d)-
                    cs_infill_point(&s,solution,at-g->ni,d))/(2*g->h));
            }
        }
        kept = 1;
        goto done;
    }
    for (size_t k = 0; k < count; k++) {
        size_t at = (size_t)nodes[k];
        for (int d = 0; d < 3; d++) {
            g->pos[3*at+(size_t)d] = (float)cs_infill_point(&s,solution,at,d);
            g->tu[3*at+(size_t)d] = (float)((cs_infill_point(&s,solution,at+1,d)-
                cs_infill_point(&s,solution,at-1,d))/(2*g->h));
            g->tv[3*at+(size_t)d] = (float)((cs_infill_point(&s,solution,at+g->ni,d)-
                cs_infill_point(&s,solution,at-g->ni,d))/(2*g->h));
        }
        if (uv) for (int d = 0; d < 2; d++) uv[2*at+(size_t)d] = cs_infill_point(&s,solution,at,d+3);
        g->state[at] = CLOSEUP_NODE_FILL; g->chart[at] = -1; g->component[at] = component;
        g->support[at] = 0; cs_set_normal(g,at);
    }
    kept = 1;
done:
    if (!kept && out != NULL) {
        out->gate = 1; out->reason = reason; out->failed_at = failed_at;
        out->failed_lo = failed_lo; out->failed_hi = failed_hi; out->failed_dot = failed_dot; out->failed_det = failed_det;
    } else if (!kept) {
        if (verdict != NULL) {
            verdict->gate = 1; verdict->reason = reason; verdict->failed_at = failed_at;
            verdict->failed_lo = failed_lo; verdict->failed_hi = failed_hi; verdict->failed_dot = failed_dot;
            verdict->failed_det = failed_det;
        }
        cs_infill_gate_note(tally,reason,x0,y0,x1,y1,failed_at%g->ni,failed_at/g->ni,failed_lo,failed_hi,failed_dot,
                            failed_det);
    }
    if (owner == NULL) for (size_t k = 0; k < count; k++) index[(size_t)nodes[k]] = -1;
    Sparse_factor_free(&factor); free(s.rows); free(s.cols); free(s.values); free(s.rhs); free(solution);
    return kept;
}

/* The hole passes' exterior regions (2026-12-11).  A pass scans the grid for the regions of unknown nodes (8-connected)
 * and skips each one that reaches the grid's border, after walking all of it node by node with the bookkeeping of a
 * hole: on a completion grid that walk was most of the pass (~0.1-0.25 s a pass, two passes a fit).  This marks every
 * unknown node 8-connected to the border seen first, by spans: a row's run at a time, one seed a run in the rows
 * above and below (the run's span + 1 node each side).  The scan then meets only the enclosed holes, in the same order,
 * and walks each as before.  Returns the number of exterior regions (one per flood from a border node not yet seen),
 * which the pass's log counts as before.  stack: room for ni*nj entries.  cs_hole_exterior_flood 0 (the selftest's
 * comparison only): the passes walk the exterior as before. */
static int cs_hole_exterior_flood = 1;

static size_t cs_mark_exterior(const CloseupGrid *g, int fill_collar, uint8_t *seen, int32_t *stack)
{
    const size_t ni = g->ni, nj = g->nj;
    size_t regions = 0, y = 0;
    if (ni == 0 || nj == 0) return 0;
    for (y = 0; y < nj; y++) {
        const int full = y == 0 || y + 1 == nj;
        size_t e = 0;
        for (e = 0; e < (full ? ni : (ni > 1 ? 2 : 1)); e++) {
            const size_t x = full || e == 0 ? e : ni - 1, b = y * ni + x;
            size_t sp = 0;
            if (seen[b] || cs_infill_known(g, b, fill_collar)) continue;
            regions++;
            seen[b] = 1; stack[sp++] = (int32_t)b;
            while (sp > 0) {
                const size_t at = (size_t)stack[--sp], ay = at / ni, row = ay * ni;
                size_t xl = at % ni, xr = xl;
                int d = 0;
                while (xl > 0 && !seen[row+xl-1] && !cs_infill_known(g, row+xl-1, fill_collar)) { xl--; seen[row+xl] = 1; }
                while (xr+1 < ni && !seen[row+xr+1] && !cs_infill_known(g, row+xr+1, fill_collar)) { xr++; seen[row+xr] = 1; }
                for (d = -1; d <= 1; d += 2) {
                    size_t nrow = 0, xx = 0;
                    const size_t lo = xl > 0 ? xl-1 : 0, hi = xr+1 < ni ? xr+1 : ni-1;
                    int run = 0;
                    if ((d < 0 && ay == 0) || (d > 0 && ay+1 == nj)) continue;
                    nrow = (d < 0 ? ay-1 : ay+1) * ni;
                    for (xx = lo; xx <= hi; xx++) {
                        const size_t n = nrow + xx;
                        if (seen[n] || cs_infill_known(g, n, fill_collar)) { run = 0; continue; }
                        if (!run) { seen[n] = 1; stack[sp++] = (int32_t)n; run = 1; }
                    }
                }
            }
        }
    }
    return regions;
}

/* memo (the plain pass only: no patch_ids, no uv): the holes of the last fit of this grid (CsHoleMemo); NULL: none. */
static int cs_fill_holes_pass(CloseupGrid *g, double max_distance_px, CloseupFitStats *st,
                               int fill_collar, int require_fill, int preserve_faces,
                               int provisional, int32_t *patch_ids,
                               const float *reference_normal, double *uv, CsHoleMemo *memo)
{
    if (!g || !st || !(max_distance_px > 0) || !isfinite(max_distance_px) || !(g->h > 0) ||
        !g->ni || !g->nj || g->ni > INT32_MAX/g->nj) return -1;
    size_t nn = g->ni*g->nj;
    uint8_t *seen = (uint8_t *)calloc(nn,1);
    int32_t *queue = (int32_t *)malloc(nn*sizeof(int32_t)), *index = (int32_t *)malloc(nn*sizeof(int32_t));
    int rc = -1;
    double t_pass = ves_clock_sec(), t_solve = 0;
    size_t n_solve = 0, n_solve_nodes = 0, n_regions = 0, n_holes = 0, n_filled = 0, n_filled_nodes = 0, cur = 0;
    CsInfillTally tally;
    memset(&tally, 0, sizeof tally);
    tally.verbose = cs_infill_verbose();
    if (patch_ids != NULL || uv != NULL) memo = NULL;
    if (memo != NULL) cs_hole_memo_begin(memo, g, max_distance_px);
    if (!seen || !queue || !index) goto done;
    for (size_t k = 0; k < nn; k++) index[k] = -1;
    if (cs_hole_exterior_flood) n_regions += cs_mark_exterior(g, fill_collar, seen, queue);
    for (size_t start = 0; start < nn; start++) {
        if (seen[start] || cs_infill_known(g,start,fill_collar)) continue;
        size_t count = 1, x0 = g->ni, x1 = 0, y0 = g->nj, y1 = 0, added = 0;
        int exterior = 0, mixed = 0, beyond_limit = 0, has_fill = 0;
        int32_t component = -1; double normal[3] = {0};
        seen[start] = 1; queue[0] = (int32_t)start;
        for (size_t head = 0; head < count; head++) {
            size_t at = (size_t)queue[head], x = at%g->ni, y = at/g->ni;
            if (!x || !y || x+1 == g->ni || y+1 == g->nj) exterior = 1;
            if (x < x0) x0 = x; if (x > x1) x1 = x;
            if (y < y0) y0 = y; if (y > y1) y1 = y;
            beyond_limit |= !(g->dist[at] <= max_distance_px);
            added += g->state[at] != CLOSEUP_NODE_FILL;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                if ((!dx && !dy) || (dx < 0 && !x) || (dy < 0 && !y) ||
                    (dx > 0 && x+1 == g->ni) || (dy > 0 && y+1 == g->nj)) continue;
                size_t other = (size_t)((int64_t)at+(int64_t)dy*(int64_t)g->ni+dx);
                if (cs_infill_known(g,other,fill_collar)) {
                    has_fill |= g->state[other] == CLOSEUP_NODE_FILL;
                    int32_t c = g->component[other];
                    if (c < 0) mixed = 1;
                    if (component < 0) component = c; else if (component != c) mixed = 1;
                    for (int d = 0; d < 3; d++) normal[d] += reference_normal[3*other+(size_t)d];
                } else if (!seen[other]) { seen[other] = 1; queue[count++] = (int32_t)other; }
            }
        }
        n_regions++;
        if (exterior || (require_fill && !has_fill)) continue;
        st->variational_holes++;
        n_holes++;
        int result = 0;
        if (!mixed && !beyond_limit && component >= 0 && count <= CS_INFILL_MAX_NODES) {
            double ts = ves_clock_sec();
            const CsHoleRec *old = NULL;
            CsHoleRec *rec = NULL;
            size_t wbytes = 0;
            if (memo != NULL && (x1-x0+3)*(y1-y0+3) <= 4*CS_INFILL_MAX_NODES) {
                const size_t wx0 = x0 >= 2 ? x0-2 : 0, wy0 = y0 >= 2 ? y0-2 : 0;
                const size_t wx1 = x1+2 < g->ni ? x1+2 : g->ni-1, wy1 = y1+2 < g->nj ? y1+2 : g->nj-1;
                wbytes = (wx1-wx0+1)*(wy1-wy0+1)*CS_HOLE_WINDOW_NODE_BYTES;
                while (cur < memo->cur.n && memo->cur.rec[cur].start < start) cur++;
                if (cur < memo->cur.n) {
                    const CsHoleRec *r = &memo->cur.rec[cur];
                    if (r->start == start && r->count == count && r->x0 == x0 && r->y0 == y0 && r->x1 == x1 &&
                        r->y1 == y1 && cs_hole_window_same(g,wx0,wy0,wx1,wy1,memo->cur.snap+r->snap)) old = r;
                }
                /* this fit's record of the hole: its window as the solve reads it (before the solve writes) */
                if (cs_hole_table_reserve(&memo->next, wbytes, 9*count) == 0) {
                    rec = &memo->next.rec[memo->next.n];
                    memset(rec, 0, sizeof *rec);
                    rec->start = start; rec->count = count; rec->x0 = x0; rec->y0 = y0; rec->x1 = x1; rec->y1 = y1;
                    rec->wx0 = wx0; rec->wy0 = wy0; rec->wx1 = wx1; rec->wy1 = wy1;
                    rec->snap = memo->next.nsnap; rec->sol = memo->next.nsol;
                    if (old != NULL) memcpy(memo->next.snap+rec->snap, memo->cur.snap+old->snap, wbytes);
                    else cs_hole_window_copy(g, wx0, wy0, wx1, wy1, memo->next.snap+rec->snap);
                }
            }
            if (old != NULL) {     /* the recorded solve's verdict and fill, written as cs_infill_solve writes them */
                result = old->kept;
                if (result) {
                    const float *sv = memo->cur.sol+old->sol;
                    for (size_t k = 0; k < count; k++) {
                        size_t at = (size_t)queue[k];
                        memcpy(&g->pos[3*at], sv+9*k, 3*sizeof(float));
                        memcpy(&g->tu[3*at], sv+9*k+3, 3*sizeof(float));
                        memcpy(&g->tv[3*at], sv+9*k+6, 3*sizeof(float));
                        g->state[at] = CLOSEUP_NODE_FILL; g->chart[at] = -1; g->component[at] = component;
                        g->support[at] = 0; cs_set_normal(g,at);
                    }
                } else if (old->gate) {
                    cs_infill_gate_note(&tally,old->reason,x0,y0,x1,y1,old->failed_at%g->ni,old->failed_at/g->ni,
                                        old->lo,old->hi,old->dot,old->det);
                }
                if (rec != NULL) {
                    rec->kept = old->kept; rec->gate = old->gate; rec->reason = old->reason;
                    rec->failed_at = old->failed_at; rec->lo = old->lo; rec->hi = old->hi; rec->dot = old->dot;
                    rec->det = old->det;
                }
                tally.reused++;
            } else {
                CsInfillOut verdict;
                memset(&verdict, 0, sizeof verdict);
                result = cs_infill_solve(g,queue,count,index,x0,y0,x1,y1,component,normal,
                                        fill_collar,preserve_faces,provisional,uv,NULL,0,NULL,&tally,&verdict);
                if (rec != NULL) {
                    rec->kept = result > 0; rec->gate = verdict.gate; rec->reason = verdict.reason;
                    rec->failed_at = verdict.failed_at; rec->lo = verdict.failed_lo; rec->hi = verdict.failed_hi;
                    rec->dot = verdict.failed_dot; rec->det = verdict.failed_det;
                }
                tally.solved++; n_solve++; n_solve_nodes += count;
            }
            if (rec != NULL && result >= 0) {
                if (result > 0) {  /* the fill as written: pos, tu, tv of its nodes in the scan's order */
                    float *sv = memo->next.sol+rec->sol;
                    for (size_t k = 0; k < count; k++) {
                        size_t at = (size_t)queue[k];
                        memcpy(sv+9*k, &g->pos[3*at], 3*sizeof(float));
                        memcpy(sv+9*k+3, &g->tu[3*at], 3*sizeof(float));
                        memcpy(sv+9*k+6, &g->tv[3*at], 3*sizeof(float));
                    }
                    memo->next.nsol += 9*count;
                }
                memo->next.nsnap += wbytes;
                memo->next.n++;
            }
            t_solve += ves_clock_sec() - ts;
        }
        if (result < 0) goto done;
        if (result) {
            if (patch_ids) for (size_t k = 0; k < count; k++) patch_ids[(size_t)queue[k]] = (int32_t)st->variational_filled;
            st->variational_filled++; st->variational_nodes += count; st->fill_nodes += added;
            n_filled++; n_filled_nodes += count;
        }
        else {
            st->variational_refused++;
            cs_infill_refused_note(&tally,fill_collar?"surface":"observations",count,x0,y0,x1,y1,mixed,beyond_limit);
        }
    }
    rc = 0;
done:
    if (memo != NULL) {
        cs_hole_memo_end(memo, g, max_distance_px, rc == 0);
        memo->reused = tally.reused; memo->solved = tally.solved;
    }
    fprintf(stderr, "  [holes-timing] collar=%d regions %zu solves %zu (%zu nodes) reused %zu solve %.2fs pass %.2fs\n",
            fill_collar, n_regions, n_solve, n_solve_nodes, tally.reused, t_solve, ves_clock_sec() - t_pass);
    cs_infill_tally_print(&tally, fill_collar ? "surface" : "observations", n_holes, n_filled, n_filled_nodes);
    free(seen); free(queue); free(index); return rc;
}

/* cs_fill_holes_pass(g, max, st, 0, 0, 0, 0, NULL, reference_normal, NULL) with its holes solved on all threads.
 * With the observations alone as collar no hole reads another: a hole's rows and gates read only DATA nodes and its
 * own, and a filled hole is FILL, which this pass does not count as known.  So the holes are found in the scan's order,
 * solved at once off the grid, then applied and logged in that order: the same grid, counts and log.
 * memo (reference_normal == g->nrm): the holes of the last fit of this grid (CsHoleMemo), as in the surface pass.  Every
 * solve here reads the grid as the pass found it, so a hole's window is recorded before the fills are applied; a hole
 * whose start, size, box and window bytes (state, component, pos, nrm, dist of its box + 2) are those recorded has the
 * same scan order, normal and system, and takes the recorded verdict and fill instead of a solve. */
typedef struct CsHole {
    size_t first, count, x0, y0, x1, y1, added;
    int exterior, mixed, beyond, solvable;
    int32_t component;
    double normal[3];
} CsHole;

static int cs_fill_holes_observed(CloseupGrid *g, double max_distance_px, CloseupFitStats *st,
                                  const float *reference_normal, CsHoleMemo *memo)
{
    if (!g || !st || !(max_distance_px > 0) || !isfinite(max_distance_px) || !(g->h > 0) ||
        !g->ni || !g->nj || g->ni > INT32_MAX/g->nj) return -1;
    if (reference_normal != g->nrm) memo = NULL;      /* the window records nrm: only that normal field */
    if (memo != NULL) cs_hole_memo_begin(memo, g, max_distance_px);
    size_t nn = g->ni*g->nj, used = 0, nh = 0, caph = 1024;
    uint8_t *seen = (uint8_t *)calloc(nn,1);
    int32_t *nodes = (int32_t *)malloc(nn*sizeof(int32_t)), *index = (int32_t *)malloc(nn*sizeof(int32_t));
    int32_t *owner = (int32_t *)malloc(nn*sizeof(int32_t));
    CsHole *holes = (CsHole *)malloc(caph*sizeof *holes);
    CsInfillOut *res = NULL;
    int *kept = NULL, rc = -1, bad = 0;
    uint8_t *reuse = NULL;
    long r = 0;
    double t_pass = ves_clock_sec(), t_scan = 0, t_solve = 0;
    size_t n_solve = 0, n_solve_nodes = 0, n_holes = 0, n_filled = 0, n_filled_nodes = 0, n_reused = 0, n_exterior = 0;
    CsInfillTally tally;
    memset(&tally, 0, sizeof tally);
    tally.verbose = cs_infill_verbose();
    if (!seen || !nodes || !index || !owner || !holes) goto done;
    for (size_t k = 0; k < nn; k++) { index[k] = -1; owner[k] = -1; }
    if (cs_hole_exterior_flood) n_exterior = cs_mark_exterior(g, 0, seen, nodes);
    for (size_t start = 0; start < nn; start++) {   /* the holes, as the serial scan meets them */
        if (seen[start] || cs_infill_known(g,start,0)) continue;
        CsHole h;
        memset(&h, 0, sizeof h);
        h.first = used; h.count = 1; h.x0 = g->ni; h.y0 = g->nj; h.component = -1;
        seen[start] = 1; nodes[used] = (int32_t)start;
        for (size_t head = 0; head < h.count; head++) {
            size_t at = (size_t)nodes[used+head], x = at%g->ni, y = at/g->ni;
            if (!x || !y || x+1 == g->ni || y+1 == g->nj) h.exterior = 1;
            if (x < h.x0) h.x0 = x; if (x > h.x1) h.x1 = x;
            if (y < h.y0) h.y0 = y; if (y > h.y1) h.y1 = y;
            h.beyond |= !(g->dist[at] <= max_distance_px);
            h.added += g->state[at] != CLOSEUP_NODE_FILL;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                if ((!dx && !dy) || (dx < 0 && !x) || (dy < 0 && !y) ||
                    (dx > 0 && x+1 == g->ni) || (dy > 0 && y+1 == g->nj)) continue;
                size_t other = (size_t)((int64_t)at+(int64_t)dy*(int64_t)g->ni+dx);
                if (cs_infill_known(g,other,0)) {
                    int32_t c = g->component[other];
                    if (c < 0) h.mixed = 1;
                    if (h.component < 0) h.component = c; else if (h.component != c) h.mixed = 1;
                    for (int d = 0; d < 3; d++) h.normal[d] += reference_normal[3*other+(size_t)d];
                } else if (!seen[other]) { seen[other] = 1; nodes[used+h.count++] = (int32_t)other; }
            }
        }
        used += h.count;
        h.solvable = !h.exterior && !h.mixed && !h.beyond && h.component >= 0 && h.count <= CS_INFILL_MAX_NODES;
        if (nh == caph) {
            CsHole *grown = (CsHole *)realloc(holes, 2*caph*sizeof *holes);
            if (!grown) goto done;
            holes = grown; caph *= 2;
        }
        holes[nh++] = h;
    }
    t_scan = ves_clock_sec() - t_pass;
    res = (CsInfillOut *)calloc(nh ? nh : 1, sizeof *res);
    kept = (int *)calloc(nh ? nh : 1, sizeof *kept);
    reuse = (uint8_t *)calloc(nh ? nh : 1, 1);
    if (!res || !kept || !reuse) goto done;
    if (memo != NULL) {    /* the recorded holes whose windows are unchanged: their verdict and fill, as a solve's */
        size_t cur = 0;
        for (size_t h = 0; h < nh; h++) {
            const CsHole *o = &holes[h];
            const size_t start = (size_t)nodes[o->first];
            const CsHoleRec *rr = NULL;
            size_t w[4];
            if (!o->solvable || (o->x1-o->x0+3)*(o->y1-o->y0+3) > 4*CS_INFILL_MAX_NODES) continue;
            while (cur < memo->cur.n && memo->cur.rec[cur].start < start) cur++;
            if (cur >= memo->cur.n) break;
            rr = &memo->cur.rec[cur];
            (void)cs_hole_window(g, o->x0, o->y0, o->x1, o->y1, w);
            if (rr->start != start || rr->count != o->count || rr->x0 != o->x0 || rr->y0 != o->y0 || rr->x1 != o->x1 ||
                rr->y1 != o->y1 || !cs_hole_window_same(g, w[0], w[1], w[2], w[3], memo->cur.snap+rr->snap)) continue;
            kept[h] = rr->kept;
            res[h].gate = rr->gate; res[h].reason = rr->reason; res[h].failed_at = rr->failed_at;
            res[h].failed_lo = rr->lo; res[h].failed_hi = rr->hi; res[h].failed_dot = rr->dot; res[h].failed_det = rr->det;
            if (rr->kept) {
                const float *sv = memo->cur.sol+rr->sol;
                res[h].pos = (float *)malloc(3*o->count*sizeof(float)); res[h].tu = (float *)malloc(3*o->count*sizeof(float));
                res[h].tv = (float *)malloc(3*o->count*sizeof(float));
                if (!res[h].pos || !res[h].tu || !res[h].tv) goto done;
                for (size_t k = 0; k < o->count; k++) {
                    memcpy(&res[h].pos[3*k], sv+9*k, 3*sizeof(float));
                    memcpy(&res[h].tu[3*k], sv+9*k+3, 3*sizeof(float));
                    memcpy(&res[h].tv[3*k], sv+9*k+6, 3*sizeof(float));
                }
            }
            reuse[h] = 1; n_reused++;
        }
    }
    for (size_t h = 0; h < nh; h++) {
        if (!holes[h].solvable || reuse[h]) continue;     /* another hole's nodes are never this one's (owner) */
        for (size_t k = 0; k < holes[h].count; k++) {
            index[nodes[holes[h].first+k]] = (int32_t)k;
            owner[nodes[holes[h].first+k]] = (int32_t)h;
        }
        n_solve++; n_solve_nodes += holes[h].count;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(| : bad)
#endif
    for (r = 0; r < (long)nh; r++) {
        const CsHole *h = &holes[r];
        if (!h->solvable || reuse[r]) continue;
        kept[r] = cs_infill_solve(g,nodes+h->first,h->count,index,h->x0,h->y0,h->x1,h->y1,h->component,h->normal,
                                  0,0,0,NULL,owner,(int32_t)r,&res[r],NULL,NULL);
        if (kept[r] < 0) bad |= 1;
    }
    t_solve = ves_clock_sec() - t_pass - t_scan;
    tally.solved = n_solve; tally.reused = n_reused;
    if (bad) goto done;
    if (memo != NULL) {    /* this fit's record, before the fills land: each window as every solve here read it */
        for (size_t h = 0; h < nh; h++) {
            const CsHole *o = &holes[h];
            CsHoleRec *rec = NULL;
            size_t w[4], wbytes = 0;
            if (!o->solvable || (o->x1-o->x0+3)*(o->y1-o->y0+3) > 4*CS_INFILL_MAX_NODES) continue;
            wbytes = cs_hole_window(g, o->x0, o->y0, o->x1, o->y1, w);
            if (cs_hole_table_reserve(&memo->next, wbytes, 9*o->count) != 0) continue;
            rec = &memo->next.rec[memo->next.n];
            memset(rec, 0, sizeof *rec);
            rec->start = (size_t)nodes[o->first]; rec->count = o->count;
            rec->x0 = o->x0; rec->y0 = o->y0; rec->x1 = o->x1; rec->y1 = o->y1;
            rec->wx0 = w[0]; rec->wy0 = w[1]; rec->wx1 = w[2]; rec->wy1 = w[3];
            rec->snap = memo->next.nsnap; rec->sol = memo->next.nsol;
            cs_hole_window_copy(g, w[0], w[1], w[2], w[3], memo->next.snap+rec->snap);
            rec->kept = kept[h] > 0; rec->gate = res[h].gate; rec->reason = res[h].reason;
            rec->failed_at = res[h].failed_at; rec->lo = res[h].failed_lo; rec->hi = res[h].failed_hi;
            rec->dot = res[h].failed_dot; rec->det = res[h].failed_det;
            if (rec->kept) {
                float *sv = memo->next.sol+rec->sol;
                for (size_t k = 0; k < o->count; k++) {
                    memcpy(sv+9*k, &res[h].pos[3*k], 3*sizeof(float));
                    memcpy(sv+9*k+3, &res[h].tu[3*k], 3*sizeof(float));
                    memcpy(sv+9*k+6, &res[h].tv[3*k], 3*sizeof(float));
                }
                memo->next.nsol += 9*o->count;
            }
            memo->next.nsnap += wbytes;
            memo->next.n++;
        }
    }
    for (size_t h = 0; h < nh; h++) {   /* their turns: the serial pass's writes, counts and log */
        const CsHole *o = &holes[h];
        if (o->exterior) continue;
        st->variational_holes++;
        n_holes++;
        if (o->solvable && !kept[h] && res[h].gate)
            cs_infill_gate_note(&tally,res[h].reason,o->x0,o->y0,o->x1,o->y1,res[h].failed_at%g->ni,
                                res[h].failed_at/g->ni,res[h].failed_lo,res[h].failed_hi,res[h].failed_dot,
                                res[h].failed_det);
        if (o->solvable && kept[h]) {
            for (size_t k = 0; k < o->count; k++) {
                size_t at = (size_t)nodes[o->first+k];
                memcpy(&g->pos[3*at], &res[h].pos[3*k], 3*sizeof(float));
                memcpy(&g->tu[3*at], &res[h].tu[3*k], 3*sizeof(float));
                memcpy(&g->tv[3*at], &res[h].tv[3*k], 3*sizeof(float));
                g->state[at] = CLOSEUP_NODE_FILL; g->chart[at] = -1; g->component[at] = o->component;
                g->support[at] = 0; cs_set_normal(g,at);
            }
            st->variational_filled++; st->variational_nodes += o->count; st->fill_nodes += o->added;
            n_filled++; n_filled_nodes += o->count;
        } else {
            st->variational_refused++;
            cs_infill_refused_note(&tally,"observations",o->count,o->x0,o->y0,o->x1,o->y1,o->mixed,o->beyond);
        }
    }
    rc = 0;
done:
    if (memo != NULL) {
        cs_hole_memo_end(memo, g, max_distance_px, rc == 0);
        memo->reused = n_reused; memo->solved = n_solve;
    }
    fprintf(stderr, "  [holes-timing] collar=0 (parallel) regions %zu solves %zu (%zu nodes) reused %zu scan %.2fs "
            "solve %.2fs pass %.2fs\n", nh + n_exterior, n_solve, n_solve_nodes, n_reused, t_scan, t_solve,
            ves_clock_sec() - t_pass);
    cs_infill_tally_print(&tally, "observations", n_holes, n_filled, n_filled_nodes);
    if (res) for (size_t h = 0; h < nh; h++) { free(res[h].pos); free(res[h].tu); free(res[h].tv); }
    free(seen); free(nodes); free(index); free(owner); free(holes); free(res); free(kept); free(reuse);
    return rc;
}

int CloseupSurface_fill_holes(CloseupGrid *g, double max_distance_px, CloseupFitStats *st)
{
    if (!g) return -1;
    int rc=cs_fill_holes_observed(g,max_distance_px,st,g->nrm,NULL);
    return rc?rc:cs_fill_holes_pass(g,max_distance_px,st,1,1,0,0,NULL,g->nrm,NULL,NULL);
}

/* CloseupSurface_fill_holes with both passes' holes recorded for the next fit of this grid (CsHoleMemo: obs for the
 * observation collar, surf for the surface collar): the same grid, counts and verdicts. */
static int cs_fill_holes_memo(CloseupGrid *g, double max_distance_px, CloseupFitStats *st, CsHoleMemo *obs,
                              CsHoleMemo *surf)
{
    if (!g) return -1;
    int rc=cs_fill_holes_observed(g,max_distance_px,st,g->nrm,obs);
    return rc?rc:cs_fill_holes_pass(g,max_distance_px,st,1,1,0,0,NULL,g->nrm,NULL,surf);
}

/* Importers retain their real face-component labels. Mere grid adjacency must
 * never merge two wraps. The geometric orientation reference is separate from
 * the stored shading normals, which may have been turned inward. */
static void cs_infill_reference_triangle(const CloseupGrid *g, size_t a, size_t b, size_t c,
                                          float *reference)
{
    if (!g->state[a] || !g->state[b] || !g->state[c] || g->component[a] < 0 ||
        g->component[a] != g->component[b] || g->component[a] != g->component[c]) return;
    double e[3], f[3], n[3], length = 0;
    for (int d = 0; d < 3; d++) {
        e[d] = (double)g->pos[3*b+(size_t)d]-g->pos[3*a+(size_t)d];
        f[d] = (double)g->pos[3*c+(size_t)d]-g->pos[3*a+(size_t)d];
    }
    for (int d = 0; d < 3; d++) {
        n[d] = e[(d+1)%3]*f[(d+2)%3]-e[(d+2)%3]*f[(d+1)%3];
        length += n[d]*n[d];
    }
    if (!(length > 0) || !isfinite(length)) return;
    /* Unit triangle votes keep one stretched retained face from deciding the
     * sign of a whole hole. This reference never changes retained geometry. */
    length = sqrt(length);
    for (int d = 0; d < 3; d++) {
        float value = (float)(n[d]/length);
        reference[3*a+(size_t)d] += value;
        reference[3*b+(size_t)d] += value;
        reference[3*c+(size_t)d] += value;
    }
}

static int cs_complete_fixed(CloseupGrid *g, double *uv_nodes, double max_distance_px,
                               CloseupFitStats *st, int provisional, int32_t *patch_ids)
{
    if (!g || !st || !g->ni || !g->nj || g->ni > INT32_MAX/g->nj || !(g->h > 0) ||
        !(max_distance_px > 0) || !isfinite(max_distance_px)) return -1;
    size_t nn = g->ni*g->nj;
    uint8_t *seed = (uint8_t *)calloc(nn,1), *was_valid = (uint8_t *)calloc(nn,1);
    float *d2 = (float *)malloc(nn*sizeof(float)), *reference = (float *)calloc(3*nn,sizeof(float));
    int32_t *nearest = (int32_t *)malloc(nn*sizeof(int32_t));
    int rc = -1;
    if (!seed || !was_valid || !d2 || !reference || !nearest) goto done;
    for (size_t k = 0; k < nn; k++) {
        if (!g->state[k]) continue;
        if ((g->state[k] != CLOSEUP_NODE_DATA && g->state[k] != CLOSEUP_NODE_FILL) || g->component[k] < 0)
            goto done;
        for (int d = 0; d < 3; d++) if (!isfinite(g->pos[3*k+(size_t)d])) goto done;
        if (uv_nodes && (!isfinite(uv_nodes[2*k]) || !isfinite(uv_nodes[2*k+1]))) goto done;
        was_valid[k] = 1; seed[k] = g->state[k] == CLOSEUP_NODE_DATA;
    }
    if (cs_edt2d(seed,g->ni,g->nj,d2,nearest)) goto done;
    for (size_t k = 0; k < nn; k++) if (!was_valid[k])
        g->dist[k] = d2[k] < CS_INF ? (float)(g->h*sqrt((double)d2[k])) : INFINITY;
    for (size_t j = 0; j+1 < g->nj; j++) for (size_t i = 0; i+1 < g->ni; i++) {
        size_t a = j*g->ni+i, b = a+1, c = a+g->ni, d = c+1;
        if (g->state[a] && g->state[b] && g->state[c] && g->state[d]) {
            cs_infill_reference_triangle(g,a,b,d,reference); cs_infill_reference_triangle(g,a,d,c,reference);
        } else if (g->state[a] && g->state[b] && g->state[c]) cs_infill_reference_triangle(g,a,b,c,reference);
        else if (g->state[b] && g->state[d] && g->state[c]) cs_infill_reference_triangle(g,b,d,c,reference);
        else if (g->state[a] && g->state[d] && g->state[c]) cs_infill_reference_triangle(g,a,d,c,reference);
        else if (g->state[a] && g->state[b] && g->state[d]) cs_infill_reference_triangle(g,a,b,d,reference);
    }
    for (size_t k = 0; k < nn; k++) {
        double length = hypot(hypot(reference[3*k],reference[3*k+1]),reference[3*k+2]);
        if (length > 0) for (int d = 0; d < 3; d++) reference[3*k+(size_t)d] = (float)(reference[3*k+(size_t)d]/length);
    }
    rc = cs_fill_holes_pass(g,max_distance_px,st,1,0,1,provisional,patch_ids,reference,uv_nodes,NULL);
    /* Newly synthesized shading normals inherit the saved surface's inward
     * sign; the orientation gate itself uses UV-oriented geometry. */
    for (size_t k = 0; k < nn; k++) {
        if (was_valid[k] || !g->state[k] || nearest[k] < 0) continue;
        size_t q = (size_t)nearest[k]; double dot = 0;
        for (int d = 0; d < 3; d++) dot += (double)g->nrm[3*q+(size_t)d]*reference[3*q+(size_t)d];
        if (dot < 0) for (int d = 0; d < 3; d++) g->nrm[3*k+(size_t)d] = -g->nrm[3*k+(size_t)d];
    }
done:
    free(seed); free(was_valid); free(d2); free(reference); free(nearest);
    return rc;
}

int CloseupSurface_complete_fixed(CloseupGrid *g, double max_distance_px, CloseupFitStats *st)
{
    return CloseupSurface_complete_fixed_uv(g,NULL,max_distance_px,st);
}

int CloseupSurface_complete_fixed_uv(CloseupGrid *g, double *uv_nodes, double max_distance_px, CloseupFitStats *st)
{
    return cs_complete_fixed(g,uv_nodes,max_distance_px,st,0,NULL);
}

#include "closeup_provisional.inc"
#include "closeup_rebuild.inc"

static int cs_selftest_fixed_infill(void)
{
    int fails = 0;
    for (int test = 0; test < 7; test++) {
        CloseupGrid g = {0}; CloseupFitStats st = {0};
        if (CloseupGrid_alloc(&g,-40,40,-40,40,2)) return 1;
        size_t nn = g.ni*g.nj, hole = 0, filled = 0;
        float *saved = (float *)malloc(14*nn*sizeof(float));
        int32_t *labels = (int32_t *)malloc(2*nn*sizeof(int32_t));
        uint8_t *state = (uint8_t *)malloc(nn);
        double *uv = (double *)malloc(4*nn*sizeof(double));
        if (!saved || !labels || !state || !uv) {
            free(saved); free(labels); free(state); free(uv); CloseupGrid_free(&g); return 1;
        }
        for (size_t k = 0; k < nn; k++) {
            double u = g.u0+g.h*(double)(k%g.ni), v = g.v0+g.h*(double)(k/g.ni);
            double scale = test == 3 || test == 5 ? .05 : 1;
            g.pos[3*k] = (float)(12000+scale*u); g.pos[3*k+1] = (float)(8000+scale*v);
            g.pos[3*k+2] = (float)(4000+.02*sin(u/10)*sin(v/7));
            g.tu[3*k] = (float)scale; g.tv[3*k+1] = (float)scale;
            g.tu[3*k+2] = (float)(.002*cos(u/10)*sin(v/7));
            g.tv[3*k+2] = (float)(.02/7*sin(u/10)*cos(v/7));
            cs_set_normal(&g,k);
            if (test == 1) for (int d = 0; d < 3; d++) g.nrm[3*k+(size_t)d] = -g.nrm[3*k+(size_t)d];
            g.state[k] = test != 0 && fabs(u)<32 && fabs(v)<32 ? CLOSEUP_NODE_FILL : CLOSEUP_NODE_DATA;
            g.component[k] = test == 2 && u>0 ? 2 : 1;
            g.chart[k] = g.state[k] == CLOSEUP_NODE_DATA ? 17 : -1;
            g.dist[k] = g.state[k] == CLOSEUP_NODE_DATA ? 0 : 6;
            g.support[k] = g.state[k] == CLOSEUP_NODE_DATA ? 12 : 0;
            uv[2*k] = 1e6+(test == 6 ? -1 : scale)*u;
            uv[2*k+1] = 2e6+scale*v;
            if ((fabs(u)<8 && fabs(v)<10) || (u>30 && fabs(v)<6)) {
                g.state[k] = CLOSEUP_NODE_NONE; g.component[k] = -1; g.chart[k] = -1;
                for (int d = 0; d < 3; d++) g.pos[3*k+(size_t)d] = NAN;
                uv[2*k] = uv[2*k+1] = NAN;
                if (fabs(u)<8) hole++;
            }
        }
        float *arrays[6] = {g.pos,g.nrm,g.tu,g.tv,g.dist,g.support};
        const size_t widths[6] = {3,3,3,3,1,1}; size_t offset = 0;
        for (int a = 0; a < 6; a++) {
            memcpy(saved+offset,arrays[a],widths[a]*nn*sizeof(float)); offset += widths[a]*nn;
        }
        memcpy(labels,g.chart,nn*sizeof(int32_t)); memcpy(labels+nn,g.component,nn*sizeof(int32_t));
        memcpy(state,g.state,nn);
        memcpy(uv+2*nn,uv,2*nn*sizeof(double));
        if (test >= 5 ? CloseupSurface_complete_fixed_uv(&g,uv,64,&st) :
                       CloseupSurface_complete_fixed(&g,test == 4 ? 2 : 64,&st)) fails++;
        for (size_t k = 0; k < nn; k++) {
            if (state[k]) {
                if (g.state[k] != state[k] || g.chart[k] != labels[k] || g.component[k] != labels[nn+k]) fails++;
                if (memcmp(uv+2*k,uv+2*nn+2*k,2*sizeof(double))) fails++;
                offset = 0;
                for (int a = 0; a < 6; a++) {
                    if (memcmp(arrays[a]+widths[a]*k,saved+offset+widths[a]*k,widths[a]*sizeof(float))) fails++;
                    offset += widths[a]*nn;
                }
            } else {
                double u = g.u0+g.h*(double)(k%g.ni), v = g.v0+g.h*(double)(k/g.ni);
                int should_fill = (test<2 || test == 5) && fabs(u)<8 && fabs(v)<10;
                if (should_fill) {
                    filled += g.state[k] == CLOSEUP_NODE_FILL;
                    if (g.state[k] != CLOSEUP_NODE_FILL || (test == 1 ? g.nrm[3*k+2] >= 0 : g.nrm[3*k+2] <= 0)) fails++;
                    double scale = test == 5 ? .05 : 1;
                    if (fabs((double)g.pos[3*k]-(12000+scale*u))>.01 ||
                        fabs((double)g.pos[3*k+1]-(8000+scale*v))>.01) fails++;
                    if (test == 5 && (fabs(uv[2*k]-(1e6+.05*u))>1e-7 || fabs(uv[2*k+1]-(2e6+.05*v))>1e-7)) fails++;
                } else {
                    if (g.state[k]) fails++;
                    if (memcmp(uv+2*k,uv+2*nn+2*k,2*sizeof(double))) fails++;
                }
            }
        }
        if (test<2 || test == 5 ? filled != hole || st.variational_filled != 1 || st.variational_nodes != hole :
                     st.variational_filled != 0 || st.variational_refused != 1) fails++;
        fprintf(stderr,"  Fixed Cartesian infill case %d: %zu filled, %zu refused; retained arrays exact\n",
                test,st.variational_filled,st.variational_refused);
        free(saved); free(labels); free(state); free(uv); CloseupGrid_free(&g);
    }
    fprintf(stderr,"  Fixed Cartesian infill: %s (%d failures)\n",fails ? "FAIL" : "ok",fails);
    return fails != 0;
}

/* The parallel observation-collar pass against the serial one on copies of a sheet with ~300 holes: small and large,
 * kept and gated, mixed components, beyond reach, at the border; every array and counter must agree. */
static int cs_selftest_infill_parallel(void)
{
    CloseupGrid ga = {0}, gb = {0};
    CloseupFitStats sa = {0}, sb = {0};
    uint32_t rng = 0x3c6ef372u;
    size_t nn = 0, k = 0, bad = 0;
    int fails = 0, h = 0;
    if (CloseupGrid_alloc(&ga,0,600,0,400,2) || CloseupGrid_alloc(&gb,0,600,0,400,2)) {
        CloseupGrid_free(&ga); CloseupGrid_free(&gb); return 1;
    }
    nn = ga.ni*ga.nj;
    for (k = 0; k < nn; k++) {
        double u = ga.u0+ga.h*(double)(k%ga.ni), v = ga.v0+ga.h*(double)(k/ga.ni);
        ga.pos[3*k] = (float)(9000+u); ga.pos[3*k+1] = (float)(7000+v);
        ga.pos[3*k+2] = (float)(3000+.02*u*v/40+3*sin(u/37));
        ga.tu[3*k] = 1; ga.tv[3*k+1] = 1;
        ga.tu[3*k+2] = (float)(.02*v/40+3*cos(u/37)/37); ga.tv[3*k+2] = (float)(.02*u/40);
        cs_set_normal(&ga,k);
        ga.state[k] = CLOSEUP_NODE_DATA; ga.component[k] = u > 400 ? 2 : 1; ga.chart[k] = 5; ga.dist[k] = 0;
        ga.support[k] = 3;
    }
    for (h = 0; h < 300; h++) {        /* rectangles of 1..12 x 1..9 nodes; some stretched by a bump */
        size_t x0 = 0, y0 = 0, w = 0, hh = 0, x = 0, y = 0;
        rng = rng*1664525u+1013904223u; x0 = (rng >> 8) % ga.ni;
        rng = rng*1664525u+1013904223u; y0 = (rng >> 8) % ga.nj;
        rng = rng*1664525u+1013904223u; w = 1 + (rng >> 28) % 12; hh = 1 + (rng >> 24) % 9;
        for (y = y0; y < y0+hh && y < ga.nj; y++) for (x = x0; x < x0+w && x < ga.ni; x++) {
            size_t at = y*ga.ni+x;
            ga.state[at] = (rng >> 20) % 5 == 0 ? CLOSEUP_NODE_FILL : CLOSEUP_NODE_NONE;
            ga.component[at] = ga.state[at] == CLOSEUP_NODE_FILL ? ga.component[at] : -1;
            ga.dist[at] = (rng >> 16) % 23 == 0 ? 1000.0f : 4.0f;
            if (ga.state[at] == CLOSEUP_NODE_NONE) ga.pos[3*at] = ga.pos[3*at+1] = ga.pos[3*at+2] = NAN;
            if ((rng >> 12) % 7 == 0) ga.pos[3*at+2] += 30.0f;
        }
    }
    gb.ni = ga.ni; gb.nj = ga.nj; gb.u0 = ga.u0; gb.v0 = ga.v0; gb.h = ga.h;
    memcpy(gb.pos,ga.pos,3*nn*sizeof(float)); memcpy(gb.tu,ga.tu,3*nn*sizeof(float)); memcpy(gb.tv,ga.tv,3*nn*sizeof(float));
    memcpy(gb.nrm,ga.nrm,3*nn*sizeof(float)); memcpy(gb.dist,ga.dist,nn*sizeof(float));
    memcpy(gb.support,ga.support,nn*sizeof(float)); memcpy(gb.chart,ga.chart,nn*sizeof(int32_t));
    memcpy(gb.component,ga.component,nn*sizeof(int32_t)); memcpy(gb.state,ga.state,nn);
    if (cs_fill_holes_pass(&ga,64,&sa,0,0,0,0,NULL,ga.nrm,NULL,NULL) || cs_fill_holes_observed(&gb,64,&sb,gb.nrm,NULL)) fails++;
    for (k = 0; k < nn; k++)
        if (ga.state[k] != gb.state[k] || ga.chart[k] != gb.chart[k] || ga.component[k] != gb.component[k] ||
            memcmp(&ga.pos[3*k],&gb.pos[3*k],3*sizeof(float)) || memcmp(&ga.tu[3*k],&gb.tu[3*k],3*sizeof(float)) ||
            memcmp(&ga.tv[3*k],&gb.tv[3*k],3*sizeof(float)) || memcmp(&ga.nrm[3*k],&gb.nrm[3*k],3*sizeof(float)) ||
            memcmp(&ga.support[k],&gb.support[k],sizeof(float))) bad++;
    if (sa.variational_holes != sb.variational_holes || sa.variational_filled != sb.variational_filled ||
        sa.variational_refused != sb.variational_refused || sa.variational_nodes != sb.variational_nodes ||
        sa.fill_nodes != sb.fill_nodes) bad++;
    if (bad || sa.variational_filled == 0 || sa.variational_refused == 0) fails++;
    fprintf(stderr,"  parallel observation-collar holes vs the serial pass: %zu holes, %zu filled, %zu refused, %zu "
            "differences: %s\n",sa.variational_holes,sa.variational_filled,sa.variational_refused,bad,fails ? "FAIL" : "ok");
    CloseupGrid_free(&ga); CloseupGrid_free(&gb);
    return fails;
}

static void cs_selftest_grid_copy(CloseupGrid *d, const CloseupGrid *s)
{
    const size_t nn = s->ni*s->nj;
    d->ni = s->ni; d->nj = s->nj; d->u0 = s->u0; d->v0 = s->v0; d->h = s->h;
    memcpy(d->pos,s->pos,3*nn*sizeof(float)); memcpy(d->tu,s->tu,3*nn*sizeof(float)); memcpy(d->tv,s->tv,3*nn*sizeof(float));
    memcpy(d->nrm,s->nrm,3*nn*sizeof(float)); memcpy(d->dist,s->dist,nn*sizeof(float));
    memcpy(d->support,s->support,nn*sizeof(float)); memcpy(d->chart,s->chart,nn*sizeof(int32_t));
    memcpy(d->component,s->component,nn*sizeof(int32_t)); memcpy(d->state,s->state,nn);
}

static size_t cs_selftest_grid_diff(const CloseupGrid *a, const CloseupGrid *b, const CloseupFitStats *sa,
                                    const CloseupFitStats *sb)
{
    const size_t nn = a->ni*a->nj;
    size_t bad = 0;
    bad += memcmp(a->state,b->state,nn) != 0;
    bad += memcmp(a->chart,b->chart,nn*sizeof(int32_t)) != 0;
    bad += memcmp(a->component,b->component,nn*sizeof(int32_t)) != 0;
    bad += memcmp(a->pos,b->pos,3*nn*sizeof(float)) != 0;
    bad += memcmp(a->tu,b->tu,3*nn*sizeof(float)) != 0;
    bad += memcmp(a->tv,b->tv,3*nn*sizeof(float)) != 0;
    bad += memcmp(a->nrm,b->nrm,3*nn*sizeof(float)) != 0;
    bad += memcmp(a->support,b->support,nn*sizeof(float)) != 0;
    bad += memcmp(a->dist,b->dist,nn*sizeof(float)) != 0;
    bad += sa->variational_holes != sb->variational_holes || sa->variational_filled != sb->variational_filled ||
           sa->variational_refused != sb->variational_refused || sa->variational_nodes != sb->variational_nodes ||
           sa->fill_nodes != sb->fill_nodes;
    return bad;
}

/* The exterior flood (cs_mark_exterior) against a breadth-first labelling of the unknown regions, for both collars, on a
 * ragged sheet: specks (holes, some on the FILL band), a straight channel and a diagonal one (nodes joined only at their
 * corners) from the border into the sheet.  DATA walls along the right and bottom borders cut the exterior into six
 * regions: the ring round the sheet, two strip pieces each, the corner; one touches only the right border (seeded from
 * the side column), one only the bottom border (seeded from the last row).  Then the whole fill (both passes) with the
 * flood against the fill without it: the same grid and counts. */
static int cs_selftest_exterior_flood(void)
{
    CloseupGrid g = {0}, ga = {0}, gb = {0};
    CloseupFitStats sa, sb;
    uint32_t rng = 0x85ebca6bu;
    size_t nn = 0, k = 0, bad = 0, ext[2] = {0, 0}, ref[2] = {0, 0}, enclosed[2] = {0, 0};
    uint8_t *seen = NULL, *mark = NULL;
    int32_t *queue = NULL;
    int fails = 0, collar = 0;
    memset(&sa, 0, sizeof sa); memset(&sb, 0, sizeof sb);
    if (CloseupGrid_alloc(&g,0,600,0,400,2) || CloseupGrid_alloc(&ga,0,600,0,400,2) ||
        CloseupGrid_alloc(&gb,0,600,0,400,2)) { fails = 1; goto done; }
    nn = g.ni*g.nj;
    seen = (uint8_t *)calloc(nn,1); mark = (uint8_t *)calloc(nn,1); queue = (int32_t *)malloc(nn*sizeof *queue);
    if (!seen || !mark || !queue) { fails = 1; goto done; }
    for (k = 0; k < nn; k++) {
        const double x = (double)(k%g.ni), y = (double)(k/g.ni), cx = .5*(double)g.ni, cy = .5*(double)g.nj;
        const double u = g.u0+g.h*x, v = g.v0+g.h*y;
        const double r = hypot((x-cx)/cx, (y-cy)/cy) + .08*sin(x/3.0)*cos(y/4.0);
        uint32_t z = 0;
        rng = rng*1664525u+1013904223u; z = rng >> 8;
        g.pos[3*k] = (float)(9000+u); g.pos[3*k+1] = (float)(7000+v);
        g.pos[3*k+2] = (float)(3000+.02*u*v/40+3*sin(u/37));
        g.tu[3*k] = 1; g.tv[3*k+1] = 1;
        g.tu[3*k+2] = (float)(.02*v/40+3*cos(u/37)/37); g.tv[3*k+2] = (float)(.02*u/40);
        cs_set_normal(&g,k);
        g.state[k] = r < .7 ? CLOSEUP_NODE_DATA : r < .8 ? CLOSEUP_NODE_FILL : CLOSEUP_NODE_NONE;
        if (r < .8 && z % 11 == 0) g.state[k] = CLOSEUP_NODE_NONE;
        else if (g.state[k] == CLOSEUP_NODE_DATA && z % 13 == 0) g.state[k] = CLOSEUP_NODE_FILL;
        if ((size_t)y == g.nj/3 && x < cx) g.state[k] = CLOSEUP_NODE_NONE;              /* a channel from the left */
        if (k%g.ni == k/g.ni + g.ni/2 && x > cx) g.state[k] = CLOSEUP_NODE_NONE;        /* corners only, to the top */
        if ((k%g.ni+8 >= g.ni && k%g.ni+5 < g.ni) || (k/g.ni+8 >= g.nj && k/g.ni+5 < g.nj) ||    /* the walls */
            (k%g.ni+5 >= g.ni && k/g.ni >= 60 && k/g.ni <= 63) || (k/g.ni+5 >= g.nj && k%g.ni >= 100 && k%g.ni <= 103))
            g.state[k] = CLOSEUP_NODE_DATA;
        if (g.state[k] == CLOSEUP_NODE_FILL && z % 7 == 0) g.pos[3*k+2] += 30.0f;       /* refused fills */
        g.component[k] = g.state[k] == CLOSEUP_NODE_NONE ? -1 : u > 400 ? 2 : 1;
        g.chart[k] = g.state[k] == CLOSEUP_NODE_DATA ? 5 : -1;
        g.dist[k] = g.state[k] == CLOSEUP_NODE_DATA ? 0.0f : 4.0f; g.support[k] = 3;
        if (g.state[k] == CLOSEUP_NODE_NONE) g.pos[3*k] = g.pos[3*k+1] = g.pos[3*k+2] = NAN;
    }
    for (collar = 0; collar < 2; collar++) {
        size_t start = 0;
        memset(mark, 0, nn); memset(seen, 0, nn);
        for (start = 0; start < nn; start++) {      /* the reference: every region walked, marked 2 if it is exterior */
            size_t head = 0, count = 1;
            int exterior = 0;
            if (mark[start] || cs_infill_known(&g,start,collar)) continue;
            mark[start] = 1; queue[0] = (int32_t)start;
            for (head = 0; head < count; head++) {
                const size_t at = (size_t)queue[head], x = at%g.ni, y = at/g.ni;
                int dx = 0, dy = 0;
                if (!x || !y || x+1 == g.ni || y+1 == g.nj) exterior = 1;
                for (dy = -1; dy <= 1; dy++) for (dx = -1; dx <= 1; dx++) {
                    size_t o = 0;
                    if ((!dx && !dy) || (dx < 0 && !x) || (dy < 0 && !y) || (dx > 0 && x+1 == g.ni) ||
                        (dy > 0 && y+1 == g.nj)) continue;
                    o = (size_t)((int64_t)at+(int64_t)dy*(int64_t)g.ni+dx);
                    if (!mark[o] && !cs_infill_known(&g,o,collar)) { mark[o] = 1; queue[count++] = (int32_t)o; }
                }
            }
            if (exterior) { ref[collar]++; for (head = 0; head < count; head++) mark[queue[head]] = 2; }
            else enclosed[collar]++;
        }
        ext[collar] = cs_mark_exterior(&g, collar, seen, queue);
        for (k = 0; k < nn; k++) bad += (seen[k] != 0) != (mark[k] == 2);
        bad += ext[collar] != ref[collar];
    }
    cs_selftest_grid_copy(&ga,&g); cs_selftest_grid_copy(&gb,&g);
    cs_hole_exterior_flood = 0;
    if (CloseupSurface_fill_holes(&ga,64,&sa)) fails = 1;
    cs_hole_exterior_flood = 1;
    if (CloseupSurface_fill_holes(&gb,64,&sb)) fails = 1;
    bad += cs_selftest_grid_diff(&ga,&gb,&sa,&sb);
    if (bad || ref[0] != 6 || ref[1] != 6 || enclosed[0] == 0 || enclosed[1] == 0 || sa.variational_filled == 0 ||
        sa.variational_refused == 0) fails = 1;
done:
    cs_hole_exterior_flood = 1;
    fprintf(stderr,"  exterior flood vs the walked regions: observation collar %zu exterior (reference %zu) + %zu enclosed; "
            "surface collar %zu (reference %zu) + %zu enclosed; the fill with it vs without: %zu holes, %zu filled, %zu "
            "refused; %zu differences: %s\n",ext[0],ref[0],enclosed[0],ext[1],ref[1],enclosed[1],sb.variational_holes,
            sb.variational_filled,sb.variational_refused,bad,fails ? "FAIL" : "ok");
    free(seen); free(mark); free(queue);
    CloseupGrid_free(&g); CloseupGrid_free(&ga); CloseupGrid_free(&gb);
    return fails;
}

/* The hole record (CsHoleMemo) against the plain surface-collar pass: six fits of a sheet with ~300 holes, kept and
 * gated, whose collar changes a little between fits as an adopt round's refit changes it (a block of nodes moved, a
 * hole opened, a hole closed), then a fit of another grid.  Every array and counter must agree with the plain pass,
 * and the later fits of the grid must take holes from the record. */
static int cs_selftest_hole_memo(void)
{
    CloseupGrid base = {0}, ga = {0}, gb = {0}, gc = {0}, gd = {0};
    CsHoleMemo memo, mobs, msurf;
    uint32_t rng = 0x9e3779b9u;
    size_t nn = 0, k = 0, bad = 0, reused = 0, solved = 0, holes = 0;
    size_t bad2 = 0, reused_obs = 0, solved_obs = 0, reused_surf = 0, kept_obs = 0, refused_obs = 0;
    int fails = 0, h = 0, round = 0;
    memset(&memo, 0, sizeof memo); memset(&mobs, 0, sizeof mobs); memset(&msurf, 0, sizeof msurf);
    if (CloseupGrid_alloc(&base,0,600,0,400,2) || CloseupGrid_alloc(&ga,0,600,0,400,2) ||
        CloseupGrid_alloc(&gb,0,600,0,400,2) || CloseupGrid_alloc(&gc,0,600,0,400,2) ||
        CloseupGrid_alloc(&gd,0,600,0,400,2)) {
        CloseupGrid_free(&base); CloseupGrid_free(&ga); CloseupGrid_free(&gb); CloseupGrid_free(&gc);
        CloseupGrid_free(&gd); return 1;
    }
    nn = base.ni*base.nj;
    for (k = 0; k < nn; k++) {
        double u = base.u0+base.h*(double)(k%base.ni), v = base.v0+base.h*(double)(k/base.ni);
        base.pos[3*k] = (float)(9000+u); base.pos[3*k+1] = (float)(7000+v);
        base.pos[3*k+2] = (float)(3000+.02*u*v/40+3*sin(u/37));
        base.tu[3*k] = 1; base.tv[3*k+1] = 1;
        base.tu[3*k+2] = (float)(.02*v/40+3*cos(u/37)/37); base.tv[3*k+2] = (float)(.02*u/40);
        cs_set_normal(&base,k);
        base.state[k] = CLOSEUP_NODE_DATA; base.component[k] = u > 400 ? 2 : 1; base.chart[k] = 5; base.dist[k] = 0;
        base.support[k] = 3;
    }
    for (h = 0; h < 300; h++) {        /* holes: NONE nodes among FILL ones (the surface collar), some stretched */
        size_t x0 = 0, y0 = 0, w = 0, hh = 0, x = 0, y = 0;
        rng = rng*1664525u+1013904223u; x0 = (rng >> 8) % base.ni;
        rng = rng*1664525u+1013904223u; y0 = (rng >> 8) % base.nj;
        rng = rng*1664525u+1013904223u; w = 2 + (rng >> 28) % 12; hh = 2 + (rng >> 24) % 9;
        for (y = y0; y < y0+hh && y < base.nj; y++) for (x = x0; x < x0+w && x < base.ni; x++) {
            size_t at = y*base.ni+x;
            int edge = x == x0 || y == y0 || x+1 == x0+w || y+1 == y0+hh;
            base.state[at] = edge || (rng >> 20) % 5 == 0 ? CLOSEUP_NODE_FILL : CLOSEUP_NODE_NONE;
            base.chart[at] = -1;
            base.dist[at] = (rng >> 16) % 23 == 0 ? 1000.0f : 4.0f;
            if (base.state[at] == CLOSEUP_NODE_NONE) {
                base.component[at] = -1;
                base.pos[3*at] = base.pos[3*at+1] = base.pos[3*at+2] = NAN;
            } else if ((rng >> 12) % 7 == 0) base.pos[3*at+2] += 30.0f;
        }
        if (h % 4 == 0 && x0 > 0 && y0 > 0 && base.state[(y0-1)*base.ni+x0-1] == CLOSEUP_NODE_DATA)
            base.pos[3*((y0-1)*base.ni+x0-1)+2] += 30.0f;   /* an observation-collar hole the gate refuses */
    }
    for (round = 0; round < 7; round++) {
        CloseupFitStats sa, sb;
        memset(&sa, 0, sizeof sa); memset(&sb, 0, sizeof sb);
        if (round > 0 && round < 6) {   /* the refit's change: a block moved; one hole opened, one closed */
            size_t x0 = 0, y0 = 0, x = 0, y = 0;
            rng = rng*1664525u+1013904223u; x0 = (rng >> 8) % base.ni;
            rng = rng*1664525u+1013904223u; y0 = (rng >> 8) % base.nj;
            for (y = y0; y < y0+24 && y < base.nj; y++) for (x = x0; x < x0+36 && x < base.ni; x++) {
                size_t at = y*base.ni+x;
                if (base.state[at] != CLOSEUP_NODE_NONE) base.pos[3*at+2] += 0.25f;
            }
            rng = rng*1664525u+1013904223u; x0 = 2 + (rng >> 8) % (base.ni-8);
            rng = rng*1664525u+1013904223u; y0 = 2 + (rng >> 8) % (base.nj-8);
            for (y = y0; y < y0+3; y++) for (x = x0; x < x0+3; x++) {   /* opened (its ring becomes FILL) */
                size_t at = y*base.ni+x;
                base.state[at] = CLOSEUP_NODE_NONE; base.component[at] = -1; base.chart[at] = -1; base.dist[at] = 4.0f;
                base.pos[3*at] = base.pos[3*at+1] = base.pos[3*at+2] = NAN;
            }
            for (k = 0; k < nn; k++) if (base.state[k] == CLOSEUP_NODE_NONE && k % 97 == (size_t)round) {   /* closed */
                double u = base.u0+base.h*(double)(k%base.ni), v = base.v0+base.h*(double)(k/base.ni);
                base.state[k] = CLOSEUP_NODE_FILL; base.component[k] = u > 400 ? 2 : 1;
                base.pos[3*k] = (float)(9000+u); base.pos[3*k+1] = (float)(7000+v);
                base.pos[3*k+2] = (float)(3000+.02*u*v/40+3*sin(u/37));
                break;
            }
        }
        if (round == 6) {   /* another grid: the record must not apply */
            CloseupGrid_free(&base); CloseupGrid_free(&ga); CloseupGrid_free(&gb); CloseupGrid_free(&gc);
            CloseupGrid_free(&gd);
            if (CloseupGrid_alloc(&base,0,604,0,400,2) || CloseupGrid_alloc(&ga,0,604,0,400,2) ||
                CloseupGrid_alloc(&gb,0,604,0,400,2) || CloseupGrid_alloc(&gc,0,604,0,400,2) ||
                CloseupGrid_alloc(&gd,0,604,0,400,2)) { fails++; break; }
            nn = base.ni*base.nj;
            for (k = 0; k < nn; k++) {
                double u = base.u0+base.h*(double)(k%base.ni), v = base.v0+base.h*(double)(k/base.ni);
                base.pos[3*k] = (float)(9000+u); base.pos[3*k+1] = (float)(7000+v);
                base.pos[3*k+2] = (float)(3000+.01*u*v/40);
                base.tu[3*k] = 1; base.tv[3*k+1] = 1;
                base.tu[3*k+2] = (float)(.01*v/40); base.tv[3*k+2] = (float)(.01*u/40);
                cs_set_normal(&base,k);
                base.state[k] = CLOSEUP_NODE_DATA; base.component[k] = 1; base.chart[k] = 5; base.dist[k] = 0;
                base.support[k] = 3;
                if ((k%base.ni)%40 < 4 && (k/base.ni)%30 < 4) {
                    int edge = (k%base.ni)%40 == 0 || (k%base.ni)%40 == 3 || (k/base.ni)%30 == 0 || (k/base.ni)%30 == 3;
                    base.state[k] = edge ? CLOSEUP_NODE_FILL : CLOSEUP_NODE_NONE; base.chart[k] = -1; base.dist[k] = 4.0f;
                    if (!edge) { base.component[k] = -1; base.pos[3*k] = base.pos[3*k+1] = base.pos[3*k+2] = NAN; }
                }
            }
        }
        cs_selftest_grid_copy(&ga,&base); cs_selftest_grid_copy(&gb,&base);
        if (cs_fill_holes_pass(&ga,64,&sa,1,1,0,0,NULL,ga.nrm,NULL,NULL) ||
            cs_fill_holes_pass(&gb,64,&sb,1,1,0,0,NULL,gb.nrm,NULL,&memo)) fails++;
        bad += cs_selftest_grid_diff(&ga,&gb,&sa,&sb);
        if (round > 0 && round < 6) { reused += memo.reused; solved += memo.solved; holes += sb.variational_holes; }
        if (round == 6 && memo.reused != 0) bad++;
        if (round == 0 && (sa.variational_filled == 0 || sa.variational_refused == 0)) fails++;
        {   /* both passes, as a fit runs them: the plain fill against the one recording both collars */
            CloseupFitStats sc, sd;
            memset(&sc, 0, sizeof sc); memset(&sd, 0, sizeof sd);
            cs_selftest_grid_copy(&gc,&base); cs_selftest_grid_copy(&gd,&base);
            if (CloseupSurface_fill_holes(&gc,64,&sc) || cs_fill_holes_memo(&gd,64,&sd,&mobs,&msurf)) fails++;
            bad2 += cs_selftest_grid_diff(&gc,&gd,&sc,&sd);
            if (round > 0 && round < 6) { reused_obs += mobs.reused; solved_obs += mobs.solved; reused_surf += msurf.reused; }
            if (round == 6 && (mobs.reused != 0 || msurf.reused != 0)) bad2++;
            if (round == 0)
                for (k = 0; k < mobs.cur.n; k++) { if (mobs.cur.rec[k].kept) kept_obs++; else refused_obs++; }
        }
    }
    if (bad || reused == 0 || solved == 0) fails++;
    fprintf(stderr,"  hole record vs the plain surface-collar pass: 6 fits + another grid, %zu holes over fits 2-6, %zu "
            "from the record, %zu solved; %zu differences: %s\n",holes,reused,solved,bad,fails ? "FAIL" : "ok");
    {
        int f2 = bad2 || reused_obs == 0 || solved_obs == 0 || reused_surf == 0 || kept_obs == 0 || refused_obs == 0;
        fprintf(stderr,"  hole records vs the plain fill (both collars): observation collar %zu kept + %zu refused on fit "
                "1, fits 2-6 %zu from the record, %zu solved; surface collar %zu from the record; %zu differences: %s\n",
                kept_obs,refused_obs,reused_obs,solved_obs,reused_surf,bad2,f2 ? "FAIL" : "ok");
        fails += f2;
    }
    cs_hole_memo_free(&memo); cs_hole_memo_free(&mobs); cs_hole_memo_free(&msurf);
    CloseupGrid_free(&base); CloseupGrid_free(&ga); CloseupGrid_free(&gb); CloseupGrid_free(&gc); CloseupGrid_free(&gd);
    return fails;
}

static int cs_selftest_infill(void)
{
    int fails = 0;
    for (int test = 0; test < 7; test++) {
        CloseupGrid g = {0}; CloseupFitStats st = {0};
        if (CloseupGrid_alloc(&g,-64,64,-64,64,2)) return 1;
        size_t nn = g.ni*g.nj, hole = 0; double worst = 0;
        float *truth = (float *)malloc(3*nn*sizeof(float));
        if (!truth) { CloseupGrid_free(&g); return 1; }
        for (size_t k = 0; k < nn; k++) {
            double u = g.u0+g.h*(double)(k%g.ni), v = g.v0+g.h*(double)(k/g.ni);
            double z = test == 1 ? 70*cos(u/70) : .003*u*u-.002*v*v;
            double x = test == 1 ? 70*sin(u/70) : u, scale = test == 3 || test == 6 ? .05 : 1;
            /* A proper world rotation plus a large scan translation. */
            g.pos[3*k] = (float)(12000+scale*(.8*z+.6*x));
            g.pos[3*k+1] = (float)(8000+scale*v);
            g.pos[3*k+2] = (float)(4000+scale*(-.6*z+.8*x));
            double zu = test == 1 ? -sin(u/70) : .006*u;
            double xu = test == 1 ? cos(u/70) : 1, zv = test == 1 ? 0 : -.004*v;
            g.tu[3*k] = (float)(scale*(.8*zu+.6*xu)); g.tu[3*k+1] = 0;
            g.tu[3*k+2] = (float)(scale*(-.6*zu+.8*xu));
            g.tv[3*k] = (float)(scale*.8*zv); g.tv[3*k+1] = (float)scale;
            g.tv[3*k+2] = (float)(-scale*.6*zv); cs_set_normal(&g,k);
            g.state[k] = test>=4 && fabs(u)<62 && fabs(v)<62 ? CLOSEUP_NODE_FILL : CLOSEUP_NODE_DATA;
            g.component[k] = (test == 2 || test == 5) && u > 0 ? 2 : 1;
            g.dist[k] = 0;
        }
        memcpy(truth,g.pos,3*nn*sizeof(float));
        for (size_t k = 0; k < nn; k++) {
            double u = g.u0+g.h*(double)(k%g.ni), v = g.v0+g.h*(double)(k/g.ni);
            if ((fabs(u) < 14 && fabs(v) < 18) || (u > 50 && fabs(v) < 10)) {
                g.state[k] = CLOSEUP_NODE_NONE; g.component[k] = -1; g.dist[k] = 16;
                g.pos[3*k] = g.pos[3*k+1] = g.pos[3*k+2] = NAN;
                if (fabs(u) < 14) hole++;
            }
        }
        if (CloseupSurface_fill_holes(&g,64,&st)) fails++;
        for (size_t k = 0; k < nn; k++) {
            double u = g.u0+g.h*(double)(k%g.ni), v = g.v0+g.h*(double)(k/g.ni);
            if (fabs(u) < 14 && fabs(v) < 18) {
                if (test < 2 || test == 4) {
                    if (g.state[k] != CLOSEUP_NODE_FILL) { fails++; continue; }
                    double e = 0;
                    for (int d = 0; d < 3; d++) {
                        double diff = g.pos[3*k+(size_t)d]-truth[3*k+(size_t)d]; e += diff*diff;
                    }
                    worst = fmax(worst,sqrt(e));
                } else if (g.state[k] != CLOSEUP_NODE_NONE) fails++;
            } else if (u > 50 && fabs(v) < 10) {
                if (g.state[k] != CLOSEUP_NODE_NONE) fails++;
            } else if (memcmp(g.pos+3*k,truth+3*k,3*sizeof(float))) fails++;
        }
        if (test < 2 || test == 4 ? st.variational_filled != 1 || st.variational_nodes != hole || worst > .1 :
                       st.variational_filled != 0 || st.variational_refused != 1) fails++;
        fprintf(stderr,"  Cartesian infill case %d: %zu holes filled, %zu refused, withheld error %.6f vox\n",
                test,st.variational_filled,st.variational_refused,worst);
        free(truth); CloseupGrid_free(&g);
    }
    fails += cs_selftest_infill_parallel();
    fails += cs_selftest_hole_memo();
    fails += cs_selftest_exterior_flood();
    fails += cs_selftest_fixed_infill();
    fails += cs_selftest_provisional();
    fails += cs_selftest_rebuild();
    fprintf(stderr,"  Cartesian infill: %s (%d failures)\n",fails ? "FAIL" : "ok",fails);
    return fails != 0;
}
