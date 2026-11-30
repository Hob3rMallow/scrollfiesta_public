/* Seam-matched remeshing of chart slivers (2026-10-29); see asm_seam_remesh.h. */
#include "asm_seam_remesh.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asm_continuity.h"
#include "../common/uv_guard.h"
#include "../common/ves_platform.h"
#include "../common/mesh_types.h"
#include "../remesh/weld_cleanup.h"

void AsmSeamRemesh_default_params(AsmSeamRemeshParams *p)
{
    p->sliver_alt = .25; p->max_collapse_vox = 1.5; p->match_vox = 2.0; p->normal_dot = .5;
}

/* the working state of one chart: faces killed by collapses, the survivor of each collapsed vertex, witnesses per vertex */
typedef struct SrChart {
    AsmChart *ch;
    uint8_t *dead;      /* [nf] */
    int32_t *alias;     /* [nv] -1, or the vertex it collapsed into */
    int32_t *witness;   /* [nv] correspondences anchored at the vertex */
    int changed;
} SrChart;

static int sr_has(const int32_t *f, int32_t v) { return f[0] == v || f[1] == v || f[2] == v; }

static int32_t sr_resolve(const SrChart *S, int32_t v)
{
    while (v >= 0 && S->alias[v] >= 0) v = S->alias[v];
    return v;
}

static void sr_xyz(const AsmChart *c, int32_t v, double p[3])
{ for (int q = 0; q < 3; q++) p[q] = c->xyz[3*(size_t)v+(size_t)q]; }

static void sr_cross(const double a[3], const double b[3], double out[3])
{ out[0] = a[1]*b[2]-a[2]*b[1]; out[1] = a[2]*b[0]-a[0]*b[2]; out[2] = a[0]*b[1]-a[1]*b[0]; }

static void sr_normal(const AsmChart *c, const int32_t *f, double n[3])
{
    double a[3], b[3], o[3], e[3], g[3];
    sr_xyz(c, f[0], o); sr_xyz(c, f[1], a); sr_xyz(c, f[2], b);
    for (int q = 0; q < 3; q++) { e[q] = a[q]-o[q]; g[q] = b[q]-o[q]; }
    sr_cross(e, g, n);
}

/* the smallest altitude of a face in 3-D and its shortest edge (corner k: the edge from vertex k to k+1) */
static double sr_altitude(const AsmChart *c, const int32_t *f, int *short_edge)
{
    double p[3][3], len[3], n[3]; for (int k = 0; k < 3; k++) sr_xyz(c, f[k], p[k]);
    for (int k = 0; k < 3; k++) {
        double s = 0; for (int q = 0; q < 3; q++) { double d = p[(k+1)%3][q]-p[k][q]; s += d*d; }
        len[k] = sqrt(s);
    }
    sr_normal(c, f, n);
    double area2 = sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]), lmax = fmax(len[0], fmax(len[1], len[2]));
    int k = 0; for (int q = 1; q < 3; q++) if (len[q] < len[k]) k = q;
    if (short_edge) *short_edge = k;
    return lmax > 0 ? area2/lmax : 0;
}

static double sr_edge_len(const AsmChart *c, int32_t a, int32_t b)
{
    double p[3], q[3]; sr_xyz(c, a, p); sr_xyz(c, b, q);
    return sqrt((p[0]-q[0])*(p[0]-q[0])+(p[1]-q[1])*(p[1]-q[1])+(p[2]-q[2])*(p[2]-q[2]));
}

/* alive faces holding both a and b */
static size_t sr_edge_faces(const SrChart *S, int32_t a, int32_t b)
{
    size_t n = 0; const AsmChart *c = S->ch;
    for (size_t t = 0; t < c->nf; t++) n += !S->dead[t] && sr_has(c->faces+3*t, a) && sr_has(c->faces+3*t, b);
    return n;
}

static size_t sr_neighbours(const SrChart *S, int32_t u, int32_t *out, size_t cap)
{
    size_t n = 0; const AsmChart *c = S->ch;
    for (size_t t = 0; t < c->nf; t++) {
        const int32_t *f = c->faces+3*t;
        if (S->dead[t] || !sr_has(f, u)) continue;
        for (int k = 0; k < 3; k++) {
            if (f[k] == u) continue;
            size_t q = 0; while (q < n && out[q] != f[k]) q++;
            if (q == n && n < cap) out[n++] = f[k];
        }
    }
    return n;
}

static int sr_on_boundary(const SrChart *S, int32_t u)
{
    int32_t nb[64]; size_t n = sr_neighbours(S, u, nb, 64);
    for (size_t q = 0; q < n; q++) if (sr_edge_faces(S, u, nb[q]) == 1) return 1;
    return 0;
}

/* the half-edge collapse r -> s: the link condition, no pinch across the interior, and every re-pointed face keeps its
 * 3-D orientation (normal_dot) and its orientation in the chart's layout */
static int sr_collapse_ok(const SrChart *S, int32_t r, int32_t s, double normal_dot)
{
    const AsmChart *c = S->ch; int32_t nr[64], ns[64], opp[2]; size_t no = 0;
    size_t a = sr_neighbours(S, r, nr, 64), b = sr_neighbours(S, s, ns, 64);
    if (a >= 64 || b >= 64) return 0;
    for (size_t t = 0; t < c->nf; t++) {
        const int32_t *f = c->faces+3*t;
        if (S->dead[t] || !sr_has(f, r) || !sr_has(f, s)) continue;
        if (no == 2) return 0;
        opp[no++] = f[0] != r && f[0] != s ? f[0] : f[1] != r && f[1] != s ? f[1] : f[2];
    }
    if (!no) return 0;
    size_t common = 0;
    for (size_t i = 0; i < a; i++) for (size_t j = 0; j < b; j++) if (nr[i] == ns[j]) {
        int in = 0; for (size_t q = 0; q < no; q++) in |= opp[q] == nr[i];
        if (!in) return 0;
        common++;
    }
    if (common != no) return 0;
    if (sr_on_boundary(S, r) && sr_on_boundary(S, s) && sr_edge_faces(S, r, s) != 1) return 0;
    for (size_t t = 0; t < c->nf; t++) {
        const int32_t *f = c->faces+3*t;
        if (S->dead[t] || !sr_has(f, r) || sr_has(f, s)) continue;
        int32_t g[3] = {f[0] == r ? s : f[0], f[1] == r ? s : f[1], f[2] == r ? s : f[2]};
        double n0[3], n1[3]; sr_normal(c, f, n0); sr_normal(c, g, n1);
        double l0 = sqrt(n0[0]*n0[0]+n0[1]*n0[1]+n0[2]*n0[2]), l1 = sqrt(n1[0]*n1[0]+n1[1]*n1[1]+n1[2]*n1[2]);
        if (!(l1 > 1e-12) || !((n0[0]*n1[0]+n0[1]*n1[1]+n0[2]*n1[2]) >= normal_dot*l0*l1)) return 0;
        if (c->placed_uv && !UvGuard_positive(c->placed_uv, g)) return 0;
    }
    return 1;
}

static void sr_collapse(SrChart *S, int32_t r, int32_t s)
{
    AsmChart *c = S->ch;
    for (size_t t = 0; t < c->nf; t++) {
        int32_t *f = c->faces+3*t;
        if (S->dead[t] || !sr_has(f, r)) continue;
        if (sr_has(f, s)) { S->dead[t] = 1; continue; }
        for (int k = 0; k < 3; k++) if (f[k] == r) f[k] = s;
    }
    S->alias[r] = s; S->witness[s] += S->witness[r]; S->witness[r] = 0; S->changed = 1;
}

/* the partner's vertex for an end x of a collapsing edge on chart A across relation rel: the witness at x, else the
 * partner's alive boundary vertex nearest x within match_vox; -1 when none */
static int32_t sr_counterpart(const AsmRun *run, const SrChart *A, const SrChart *B, size_t rel, int a_is_a, int32_t x, double match_vox)
{
    const AsmRelation *R = run->rels+rel;
    for (int32_t k = 0; k < R->corr_count; k++) {
        const AsmCorr *cr = run->corr+(size_t)R->corr_first+(size_t)k;
        int32_t va = sr_resolve(a_is_a ? A : B, cr->va), vb = sr_resolve(a_is_a ? B : A, cr->vb);
        if ((a_is_a ? va : vb) == x) return a_is_a ? vb : va;
    }
    double px[3], best = match_vox; int32_t got = -1; sr_xyz(A->ch, x, px);
    const AsmChart *b = B->ch;
    for (size_t v = 0; v < b->nv; v++) {
        if (B->alias[v] >= 0 || !b->boundary || !b->boundary[v]) continue;
        double q[3]; sr_xyz(b, (int32_t)v, q);
        double d = sqrt((px[0]-q[0])*(px[0]-q[0])+(px[1]-q[1])*(px[1]-q[1])+(px[2]-q[2])*(px[2]-q[2]));
        if (d < best) { best = d; got = (int32_t)v; }
    }
    return got;
}

/* does relation rel run along the edge (x, y) of chart A: one of its witnesses on A lies within match_vox of either end */
static int sr_relation_here(const AsmRun *run, const SrChart *A, size_t rel, int a_is_a, int32_t x, int32_t y, double match_vox)
{
    const AsmRelation *R = run->rels+rel; double px[3], py[3]; sr_xyz(A->ch, x, px); sr_xyz(A->ch, y, py);
    for (int32_t k = 0; k < R->corr_count; k++) {
        const AsmCorr *cr = run->corr+(size_t)R->corr_first+(size_t)k;
        int32_t v = sr_resolve(A, a_is_a ? cr->va : cr->vb); if (v < 0) continue;
        double q[3]; sr_xyz(A->ch, v, q);
        double dx = sqrt((px[0]-q[0])*(px[0]-q[0])+(px[1]-q[1])*(px[1]-q[1])+(px[2]-q[2])*(px[2]-q[2]));
        double dy = sqrt((py[0]-q[0])*(py[0]-q[0])+(py[1]-q[1])*(py[1]-q[1])+(py[2]-q[2])*(py[2]-q[2]));
        if (dx <= match_vox || dy <= match_vox) return 1;
    }
    return 0;
}

static void sr_finish_chart(SrChart *S)
{
    AsmChart *c = S->ch; size_t m = 0;
    for (size_t t = 0; t < c->nf; t++) if (!S->dead[t]) {
        if (m != t) memcpy(c->faces+3*m, c->faces+3*t, 3*sizeof *c->faces);
        m++;
    }
    c->nf = m;
    /* boundary flags and area from the faces as they now are */
    if (c->boundary) {
        memset(c->boundary, 0, c->nv);
        for (size_t t = 0; t < c->nf; t++) for (int k = 0; k < 3; k++) {
            int32_t a = c->faces[3*t+(size_t)k], b = c->faces[3*t+(size_t)((k+1)%3)]; size_t n = 0;
            for (size_t g = 0; g < c->nf && n < 2; g++) n += sr_has(c->faces+3*g, a) && sr_has(c->faces+3*g, b);
            if (n == 1) c->boundary[a] = c->boundary[b] = 1;
        }
    }
    double area = 0;
    for (size_t t = 0; t < c->nf; t++) { double n[3]; sr_normal(c, c->faces+3*t, n); area += .5*sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]); }
    c->area3d = area;
}

int AsmSeamRemesh_charts(Arena_T arena, AsmRun *run, const uint8_t *member, const uint8_t *real_seam,
                         const AsmSeamRemeshParams *p, AsmSeamRemeshStats *st)
{
    double started = ves_clock_sec(); memset(st, 0, sizeof *st);
    if (!run || !member || !p) return -1;
    size_t nc = run->n_charts;
    Arena_Mark mark = Arena_save(arena);
    SrChart *S = ARENA_CALLOC(arena, nc ? nc : 1, sizeof *S);
    for (size_t c = 0; c < nc; c++) {
        if (!member[c] || !AsmChart_in_layout(run->charts+c)) continue;
        AsmChart *ch = run->charts+c; S[c].ch = ch;
        S[c].dead = ARENA_CALLOC(arena, ch->nf ? ch->nf : 1, 1);
        S[c].alias = ARENA_ALLOC(arena, (ch->nv ? ch->nv : 1)*sizeof *S[c].alias);
        S[c].witness = ARENA_CALLOC(arena, ch->nv ? ch->nv : 1, sizeof *S[c].witness);
        for (size_t v = 0; v < ch->nv; v++) S[c].alias[v] = -1;
        for (size_t t = 0; t < ch->nf; t++) st->slivers_before += sr_altitude(ch, ch->faces+3*t, NULL) < p->sliver_alt;
    }
    /* the relations of each member chart that are real seams to another member chart */
    size_t *rel_first = ARENA_CALLOC(arena, nc+1, sizeof *rel_first);
    for (size_t r = 0; r < run->n_rels; r++) {
        const AsmRelation *R = run->rels+r;
        if (R->a < 0 || R->b < 0 || R->a == R->b || R->corr_first < 0 || R->corr_count <= 0) continue;
        if ((size_t)R->a >= nc || (size_t)R->b >= nc || !S[R->a].ch || !S[R->b].ch) continue;
        if (real_seam && !real_seam[r]) continue;
        rel_first[R->a+1]++; rel_first[R->b+1]++;
        for (int32_t k = 0; k < R->corr_count; k++) {
            const AsmCorr *cr = run->corr+(size_t)R->corr_first+(size_t)k;
            if (cr->va >= 0 && (size_t)cr->va < S[R->a].ch->nv) S[R->a].witness[cr->va]++;
            if (cr->vb >= 0 && (size_t)cr->vb < S[R->b].ch->nv) S[R->b].witness[cr->vb]++;
        }
    }
    for (size_t c = 0; c < nc; c++) rel_first[c+1] += rel_first[c];
    size_t *rel_list = ARENA_ALLOC(arena, (rel_first[nc] ? rel_first[nc] : 1)*sizeof *rel_list), *fill = ARENA_CALLOC(arena, nc ? nc : 1, sizeof *fill);
    for (size_t r = 0; r < run->n_rels; r++) {
        const AsmRelation *R = run->rels+r;
        if (R->a < 0 || R->b < 0 || R->a == R->b || R->corr_first < 0 || R->corr_count <= 0) continue;
        if ((size_t)R->a >= nc || (size_t)R->b >= nc || !S[R->a].ch || !S[R->b].ch) continue;
        if (real_seam && !real_seam[r]) continue;
        rel_list[rel_first[R->a]+fill[R->a]++] = r; rel_list[rel_first[R->b]+fill[R->b]++] = r;
    }
    /* the sliver collapses, a few passes */
    for (int pass = 0; pass < 4; pass++) {
        size_t done = 0;
        for (size_t c = 0; c < nc; c++) {
            SrChart *A = S+c; if (!A->ch) continue;
            AsmChart *ch = A->ch;
            for (size_t t = 0; t < ch->nf; t++) {
                if (A->dead[t]) continue;
                int k = 0; if (sr_altitude(ch, ch->faces+3*t, &k) >= p->sliver_alt) continue;
                int32_t x = ch->faces[3*t+(size_t)k], y = ch->faces[3*t+(size_t)((k+1)%3)];
                if (sr_edge_len(ch, x, y) > p->max_collapse_vox) continue;
                int bx = sr_on_boundary(A, x), by = sr_on_boundary(A, y);
                int32_t s = x, r = y;
                if (bx && by) {
                    if (sr_edge_faces(A, x, y) != 1) continue;          /* two boundary vertices across the interior */
                    if (A->witness[y] > A->witness[x] || (A->witness[y] == A->witness[x] && y < x)) { s = y; r = x; }
                    /* the partners across every real seam running along this edge must follow */
                    int ok = 1; size_t n_partner = 0; int32_t pb[8], pr[8], ps[8]; int identical[8];
                    for (size_t i = rel_first[c]; i < rel_first[c+1] && ok; i++) {
                        size_t rel = rel_list[i]; const AsmRelation *R = run->rels+rel; int a_is_a = (size_t)R->a == c;
                        if (!sr_relation_here(run, A, rel, a_is_a, s, r, p->match_vox)) continue;
                        if (n_partner == 8) { ok = 0; break; }
                        int32_t other = a_is_a ? R->b : R->a; SrChart *B = S+other;
                        int32_t bs = sr_counterpart(run, A, B, rel, a_is_a, s, p->match_vox);
                        int32_t br = sr_counterpart(run, A, B, rel, a_is_a, r, p->match_vox);
                        pb[n_partner] = other; ps[n_partner] = bs; pr[n_partner] = br; identical[n_partner] = 0;
                        if (bs < 0 || br < 0 || bs == br) { n_partner++; continue; }   /* quasi: one partner vertex there */
                        if (sr_edge_faces(B, bs, br) != 1 || sr_edge_len(B->ch, bs, br) > p->max_collapse_vox ||
                            !sr_collapse_ok(B, br, bs, p->normal_dot)) { ok = 0; break; }
                        identical[n_partner++] = 1;
                    }
                    if (!ok || !sr_collapse_ok(A, r, s, p->normal_dot)) { st->boundary_skipped++; continue; }
                    sr_collapse(A, r, s);
                    for (size_t q = 0; q < n_partner; q++) {
                        if (identical[q]) { sr_collapse(S+pb[q], pr[q], ps[q]); st->boundary_identical++; st->collapses++; }
                        else st->boundary_quasi++;
                    }
                    st->collapses++; done++;
                    continue;
                }
                if (bx != by) { s = bx ? x : y; r = bx ? y : x; }         /* an interior vertex into the boundary one */
                else if (A->witness[y] > A->witness[x]) { s = y; r = x; }
                if (A->witness[r] && !(bx || by)) continue;               /* never an anchored vertex into the interior */
                if (!sr_collapse_ok(A, r, s, p->normal_dot)) continue;
                sr_collapse(A, r, s); st->interior++; st->collapses++; done++;
            }
        }
        if (!done) break;
    }
    /* the charts' faces, boundary and area; the correspondences onto the survivors */
    uint8_t *changed = ARENA_CALLOC(arena, nc ? nc : 1, 1);
    for (size_t c = 0; c < nc; c++) if (S[c].ch && S[c].changed) { sr_finish_chart(S+c); changed[c] = 1; st->charts_changed++; }
    for (size_t r = 0; r < run->n_rels; r++) {
        const AsmRelation *R = run->rels+r;
        if (R->a < 0 || R->b < 0 || (size_t)R->a >= nc || (size_t)R->b >= nc || R->corr_first < 0) continue;
        if (!changed[R->a] && !changed[R->b]) continue;
        for (int32_t k = 0; k < R->corr_count; k++) {
            AsmCorr *cr = run->corr+(size_t)R->corr_first+(size_t)k;
            int32_t va = changed[R->a] ? sr_resolve(S+R->a, cr->va) : cr->va, vb = changed[R->b] ? sr_resolve(S+R->b, cr->vb) : cr->vb;
            st->corr_moved += va != cr->va || vb != cr->vb;
            cr->va = va; cr->vb = vb;
        }
    }
    /* the interior: the mesher's post-weld pass on the changed charts (no vertex moves; boundary vertices survive) */
    for (size_t c = 0; c < nc; c++) {
        if (!changed[c]) continue;
        AsmChart *ch = run->charts+c;
        Arena_Mark m2 = Arena_save(arena);
        ComponentMesh cm; memset(&cm, 0, sizeof cm);
        cm.verts = ch->xyz; cm.nv = ch->nv; cm.nf = ch->nf; cm.vert_normals = ch->nrm; cm.self = &cm;
        cm.faces = ARENA_ALLOC(arena, (ch->nf ? 3*ch->nf : 3)*sizeof *cm.faces); memcpy(cm.faces, ch->faces, 3*ch->nf*sizeof *cm.faces);
        WeldCleanupParams wp; WeldCleanup_default_params(&wp); wp.sliver_min_alt = p->sliver_alt; wp.max_collapse_len = p->max_collapse_vox;
        WeldCleanupStats ws; memset(&ws, 0, sizeof ws);
        int ok = !WeldCleanup_process(arena, &cm, &wp, &ws) && cm.nf <= ch->nf;
        for (size_t t = 0; t < cm.nf && ok && ch->placed_uv; t++) ok = UvGuard_positive(ch->placed_uv, cm.faces+3*t);
        if (ok && (ws.n_flips || ws.n_collapses)) {
            memcpy(ch->faces, cm.faces, 3*cm.nf*sizeof *ch->faces); ch->nf = cm.nf;
            SrChart tmp = S[c]; memset(tmp.dead, 0, ch->nf); sr_finish_chart(&tmp);
            st->weld_flips += ws.n_flips; st->weld_collapses += ws.n_collapses;
        }
        Arena_restore(arena, m2);
    }
    for (size_t c = 0; c < nc; c++) if (S[c].ch) for (size_t t = 0; t < S[c].ch->nf; t++)
        st->slivers_after += sr_altitude(S[c].ch, S[c].ch->faces+3*t, NULL) < p->sliver_alt;
    int rc = 0;
    if (st->charts_changed) rc = AsmContinuity_retrim(arena, run, changed, &st->trims);
    Arena_restore(arena, mark);
    st->seconds = ves_clock_sec()-started;
    return rc ? -1 : 0;
}

/* ---- selftest ------------------------------------------------------------------------------------------------ */

/* two unit grids side by side across a seam at x = W-1 (chart a's last column, chart b's first, 0.4 vox apart), each with
 * the same sliver on the seam: row j0's seam vertex split into two vertices 0.05 vox apart along the seam.  The remesh
 * must collapse both seam edges as an identical pair, keep every correspondence on a live vertex, leave no sliver, and
 * keep both layouts oriented. */
int AsmSeamRemesh_selftest(void)
{
    enum { W = 5 };
    int fails = 0;
    Arena_T arena = Arena_new();
    AsmRun run; memset(&run, 0, sizeof run);
    AsmChart ch[2]; memset(ch, 0, sizeof ch);
    size_t nvc = W*W+1;   /* the grid and the split seam vertex */
    for (int side = 0; side < 2; side++) {
        AsmChart *c = ch+side; c->id = side; c->nv = nvc;
        c->xyz = ARENA_CALLOC(arena, 3*nvc, sizeof *c->xyz); c->nrm = ARENA_CALLOC(arena, 3*nvc, sizeof *c->nrm);
        c->uv = ARENA_CALLOC(arena, 2*nvc, sizeof *c->uv); c->placed_uv = ARENA_CALLOC(arena, 2*nvc, sizeof *c->placed_uv);
        c->boundary = ARENA_CALLOC(arena, nvc, 1);
        c->faces = ARENA_ALLOC(arena, 3*(2*(W-1)*(W-1)+1)*sizeof *c->faces);
        double x0 = side ? (W-1)+.4 : 0;
        for (int j = 0; j < W; j++) for (int i = 0; i < W; i++) {
            size_t v = (size_t)(j*W+i);
            c->xyz[3*v] = 0; c->xyz[3*v+1] = (float)j; c->xyz[3*v+2] = (float)(x0+i);
            c->nrm[3*v] = 1;
            c->uv[2*v] = (float)(x0+i); c->uv[2*v+1] = (float)j; c->placed_uv[2*v] = x0+i; c->placed_uv[2*v+1] = j;
        }
        /* the extra seam vertex: 0.05 above row 2's seam vertex, on the seam column */
        int seam_i = side ? 0 : W-1; size_t extra = W*W, base = (size_t)(2*W+seam_i);
        c->xyz[3*extra] = 0; c->xyz[3*extra+1] = 2.05f; c->xyz[3*extra+2] = (float)(x0+seam_i); c->nrm[3*extra] = 1;
        c->uv[2*extra] = (float)(x0+seam_i); c->uv[2*extra+1] = 2.05f; c->placed_uv[2*extra] = x0+seam_i; c->placed_uv[2*extra+1] = 2.05;
        size_t f = 0;
        for (int j = 0; j+1 < W; j++) for (int i = 0; i+1 < W; i++) {
            int32_t a = j*W+i, b = a+1, cc = a+W+1, d = a+W, tri[2][3] = {{a, b, cc}, {a, cc, d}};
            for (int q = 0; q < 2; q++) { for (int k = 0; k < 3; k++) c->faces[3*f+(size_t)k] = tri[q][k]; f++; }
        }
        /* split the seam edge (row 2 -> row 3) at the extra vertex: the face holding it becomes two, one a sliver */
        int32_t lo = (int32_t)base, hi = (int32_t)(base+W), ex = (int32_t)extra;
        for (size_t t = 0; t < f; t++) {
            int32_t *g = c->faces+3*t;
            if (!(sr_has(g, lo) && sr_has(g, hi))) continue;
            int32_t o = g[0] != lo && g[0] != hi ? g[0] : g[1] != lo && g[1] != hi ? g[1] : g[2];
            /* keep the face's winding: replace hi by ex in it, then add (ex, hi, o) in the same order */
            int32_t copy[3] = {g[0], g[1], g[2]};
            for (int k = 0; k < 3; k++) if (g[k] == hi) g[k] = ex;
            for (int k = 0; k < 3; k++) { c->faces[3*f+(size_t)k] = copy[k] == lo ? ex : copy[k]; }
            (void)o; f++;
            break;
        }
        c->nf = f;
        for (size_t t = 0; t < c->nf; t++) for (int k = 0; k < 3; k++) {
            int32_t a = c->faces[3*t+(size_t)k], b = c->faces[3*t+(size_t)((k+1)%3)]; size_t n = 0;
            for (size_t g = 0; g < c->nf; g++) n += sr_has(c->faces+3*g, a) && sr_has(c->faces+3*g, b);
            if (n == 1) c->boundary[a] = c->boundary[b] = 1;
        }
    }
    /* correspondences: every seam row's pair, and the two extra vertices */
    AsmCorr *corr = ARENA_CALLOC(arena, W+1, sizeof *corr); size_t ncorr = 0;
    for (int j = 0; j < W; j++) { corr[ncorr].va = j*W+(W-1); corr[ncorr].vb = j*W; ncorr++; }
    corr[ncorr].va = W*W; corr[ncorr].vb = W*W; ncorr++;
    AsmRelation rel; memset(&rel, 0, sizeof rel); rel.a = 0; rel.b = 1; rel.corr_first = 0; rel.corr_count = (int32_t)ncorr;
    run.charts = ch; run.n_charts = 2; run.rels = &rel; run.n_rels = 1; run.corr = corr; run.n_corr = ncorr;
    uint8_t member[2] = {1, 1};
    AsmSeamRemeshParams p; AsmSeamRemesh_default_params(&p);
    AsmSeamRemeshStats st;
    int rc = AsmSeamRemesh_charts(arena, &run, member, NULL, &p, &st);
    size_t slivers = 0, inverted = 0;
    for (int side = 0; side < 2; side++) for (size_t t = 0; t < ch[side].nf; t++) {
        slivers += sr_altitude(ch+side, ch[side].faces+3*t, NULL) < p.sliver_alt;
        inverted += !UvGuard_positive(ch[side].placed_uv, ch[side].faces+3*t);
    }
    int corr_live = 1;
    for (size_t k = 0; k < ncorr; k++) {
        int la = 0, lb = 0;
        for (size_t t = 0; t < ch[0].nf; t++) la |= sr_has(ch[0].faces+3*t, corr[k].va);
        for (size_t t = 0; t < ch[1].nf; t++) lb |= sr_has(ch[1].faces+3*t, corr[k].vb);
        corr_live &= la && lb;
    }
    int ok = rc == 0 && st.slivers_before >= 2 && slivers == 0 && st.boundary_identical == 1 && !inverted && corr_live &&
             ch[0].nf == 2*(W-1)*(W-1) && ch[1].nf == 2*(W-1)*(W-1);
    if (!ok) fails++;
    fprintf(stderr, "  seam remesh: slivers %zu -> %zu, %zu collapses (%zu identical seam pairs, %zu quasi, %zu skipped), faces %zu + %zu, "
                    "%zu correspondences moved, %zu trims, inverted %zu, correspondences live %d: %s\n", st.slivers_before, slivers,
            st.collapses, st.boundary_identical, st.boundary_quasi, st.boundary_skipped, ch[0].nf, ch[1].nf, st.corr_moved, st.trims,
            inverted, corr_live, ok ? "ok" : "FAIL");
    Arena_dispose(&arena);
    return fails;
}
