/* Exact 1 -> 4 refinement of a chart (2026-11-16, lqa10); see asm_refine.h. */
#include "asm_refine.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

int AsmRefine_level(const AsmChart *ch)
{
    return (int)((ch->flags & ASM_CHART_REFINED_MASK) >> ASM_CHART_REFINED_SHIFT);
}

/* the edge table of one level: open addressing over (min, max) vertex pairs; uses = faces using the edge */
typedef struct ArEdge { int32_t a, b, mid, uses; } ArEdge;

static size_t ar_slot(const ArEdge *t, size_t mask, int32_t a, int32_t b)
{
    uint64_t k = ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
    k ^= k >> 33; k *= UINT64_C(0xff51afd7ed558ccd); k ^= k >> 33;
    size_t s = (size_t)k & mask;
    while (t[s].a >= 0 && (t[s].a != a || t[s].b != b)) s = (s+1) & mask;
    return s;
}

static float ar_mid(float a, float b)
{
    return (float)(((double)a + (double)b) * .5);
}

/* One level, in place: the chart's arrays are replaced by new ones from `arena`.  0 = done, -1 = overflow. */
static int ar_level(Arena_T arena, AsmChart *c)
{
    size_t nv = c->nv, nf = c->nf;
    if (nf > (size_t)INT32_MAX/12 || nv > (size_t)INT32_MAX/2) return -1;
    size_t cap = 16; while (cap < 6*nf) cap <<= 1;
    ArEdge *t = ARENA_ALLOC(arena, cap*sizeof *t);
    for (size_t s = 0; s < cap; s++) { t[s].a = t[s].b = t[s].mid = -1; t[s].uses = 0; }
    size_t edges = 0;
    for (size_t f = 0; f < nf; f++)
        for (int k = 0; k < 3; k++) {
            int32_t a = c->faces[3*f+(size_t)k], b = c->faces[3*f+(size_t)((k+1)%3)];
            if (a > b) { int32_t x = a; a = b; b = x; }
            size_t s = ar_slot(t, cap-1, a, b);
            if (t[s].a < 0) { t[s].a = a; t[s].b = b; edges++; }
            t[s].uses++;
        }
    size_t nv2 = nv+edges, nf2 = 4*nf;
    if (nv2 > (size_t)INT32_MAX) return -1;
    float *xyz = ARENA_ALLOC(arena, 3*nv2*sizeof *xyz);
    int32_t *vid = ARENA_ALLOC(arena, nv2*sizeof *vid), *faces = ARENA_ALLOC(arena, 3*nf2*sizeof *faces);
    float *nrm = c->nrm ? ARENA_ALLOC(arena, 3*nv2*sizeof *nrm) : NULL;
    float *uv = c->uv ? ARENA_ALLOC(arena, 2*nv2*sizeof *uv) : NULL;
    double *placed = c->placed_uv ? ARENA_ALLOC(arena, 2*nv2*sizeof *placed) : NULL;
    uint8_t *boundary = c->boundary ? ARENA_ALLOC(arena, nv2) : NULL;
    uint8_t *repaired = c->repaired ? ARENA_ALLOC(arena, nv2) : NULL;
    memcpy(xyz, c->xyz, 3*nv*sizeof *xyz);
    if (c->vid) memcpy(vid, c->vid, nv*sizeof *vid); else for (size_t v = 0; v < nv; v++) vid[v] = -1;
    if (nrm) memcpy(nrm, c->nrm, 3*nv*sizeof *nrm);
    if (uv) memcpy(uv, c->uv, 2*nv*sizeof *uv);
    if (placed) memcpy(placed, c->placed_uv, 2*nv*sizeof *placed);
    if (boundary) memcpy(boundary, c->boundary, nv);
    if (repaired) memcpy(repaired, c->repaired, nv);
    int32_t next = (int32_t)nv;
    for (size_t f = 0; f < nf; f++) {
        int32_t m[3];
        for (int k = 0; k < 3; k++) {
            int32_t a = c->faces[3*f+(size_t)k], b = c->faces[3*f+(size_t)((k+1)%3)], lo = a < b ? a : b, hi = a < b ? b : a;
            ArEdge *e = t+ar_slot(t, cap-1, lo, hi);
            if (e->mid < 0) {
                size_t w = (size_t)next, A = (size_t)a, B = (size_t)b; e->mid = next++;
                for (int d = 0; d < 3; d++) xyz[3*w+(size_t)d] = ar_mid(xyz[3*A+(size_t)d], xyz[3*B+(size_t)d]);
                vid[w] = -1;
                if (nrm) {
                    double n[3], len = 0;
                    for (int d = 0; d < 3; d++) { n[d] = (double)nrm[3*A+(size_t)d]+(double)nrm[3*B+(size_t)d]; len += n[d]*n[d]; }
                    len = sqrt(len);
                    for (int d = 0; d < 3; d++) nrm[3*w+(size_t)d] = len > 1e-20 ? (float)(n[d]/len) : nrm[3*A+(size_t)d];
                }
                if (uv) for (int d = 0; d < 2; d++) uv[2*w+(size_t)d] = ar_mid(uv[2*A+(size_t)d], uv[2*B+(size_t)d]);
                if (placed) for (int d = 0; d < 2; d++) placed[2*w+(size_t)d] = (placed[2*A+(size_t)d]+placed[2*B+(size_t)d])*.5;
                if (boundary) boundary[w] = (uint8_t)(e->uses == 1);
                if (repaired) repaired[w] = (uint8_t)(repaired[A] || repaired[B]);
            }
            m[k] = e->mid;
        }
        int32_t a = c->faces[3*f], b = c->faces[3*f+1], cc = c->faces[3*f+2], ab = m[0], bc = m[1], ca = m[2];
        int32_t kids[12] = {a, ab, ca,  ab, b, bc,  ca, bc, cc,  ab, bc, ca};
        memcpy(faces+12*f, kids, sizeof kids);
    }
    c->nv = nv2; c->nf = nf2; c->xyz = xyz; c->vid = vid; c->faces = faces; c->nrm = nrm; c->uv = uv; c->placed_uv = placed;
    c->boundary = boundary; c->repaired = repaired;
    return 0;
}

int AsmRefine_chart(Arena_T arena, const AsmChart *in, int levels, AsmChart *out)
{
    if (!in || !out || levels < 1 || levels > ASM_REFINE_MAX_LEVELS || AsmRefine_level(in) != 0 || !in->xyz || !in->faces ||
        in->nv < 3 || !in->nf) return -1;
    for (size_t k = 0; k < 3*in->nf; k++) if (in->faces[k] < 0 || (size_t)in->faces[k] >= in->nv) return -1;
    *out = *in;
    for (int l = 0; l < levels; l++) if (ar_level(arena, out)) return -1;
    out->flags = (in->flags & ~(uint32_t)ASM_CHART_REFINED_MASK) | ((uint32_t)levels << ASM_CHART_REFINED_SHIFT);
    return 0;
}

int AsmRefine_verify(Arena_T arena, const AsmChart *r, size_t *nv0, size_t *nf0, int32_t **faces0)
{
    int k = AsmRefine_level(r);
    if (k < 1 || k > ASM_REFINE_MAX_LEVELS || !r->vid || !r->faces || !r->xyz) return 0;
    size_t n0 = 0; while (n0 < r->nv && r->vid[n0] >= 0) n0++;
    for (size_t v = n0; v < r->nv; v++) if (r->vid[v] >= 0) return 0;
    size_t p = (size_t)1 << (2*k), off = (p-1)/3;
    if (n0 < 3 || r->nf % p) return 0;
    size_t m = r->nf/p;
    int32_t *f0 = ARENA_ALLOC(arena, 3*(m ? m : 1)*sizeof *f0);
    for (size_t j = 0; j < m; j++) {
        f0[3*j] = r->faces[3*(j*p)]; f0[3*j+1] = r->faces[3*(j*p+off)+1]; f0[3*j+2] = r->faces[3*(j*p+2*off)+2];
        for (int q = 0; q < 3; q++) if (f0[3*j+(size_t)q] < 0 || (size_t)f0[3*j+(size_t)q] >= n0) return 0;
    }
    AsmChart base; memset(&base, 0, sizeof base);
    base.nv = n0; base.nf = m; base.xyz = r->xyz; base.vid = r->vid; base.faces = f0; base.flags = 0;
    AsmChart g;
    if (AsmRefine_chart(arena, &base, k, &g) || g.nv != r->nv || g.nf != r->nf ||
        memcmp(g.faces, r->faces, 3*r->nf*sizeof *r->faces) || memcmp(g.xyz, r->xyz, 3*r->nv*sizeof *r->xyz) ||
        memcmp(g.vid, r->vid, r->nv*sizeof *r->vid)) return 0;
    if (nv0) *nv0 = n0;
    if (nf0) *nf0 = m;
    if (faces0) *faces0 = f0;
    return 1;
}

/* ---- selftest ------------------------------------------------------------------------------------------------------- */

static double ar_area3(const float *x, const int32_t *f)
{
    double a[3], b[3], c[3];
    for (int d = 0; d < 3; d++) { a[d] = (double)x[3*(size_t)f[1]+(size_t)d]-x[3*(size_t)f[0]+(size_t)d]; b[d] = (double)x[3*(size_t)f[2]+(size_t)d]-x[3*(size_t)f[0]+(size_t)d]; }
    c[0] = a[1]*b[2]-a[2]*b[1]; c[1] = a[2]*b[0]-a[0]*b[2]; c[2] = a[0]*b[1]-a[1]*b[0];
    return .5*sqrt(c[0]*c[0]+c[1]*c[1]+c[2]*c[2]);
}

static double ar_signed_uv(const double *u, const int32_t *f)
{
    double ax = u[2*(size_t)f[1]]-u[2*(size_t)f[0]], ay = u[2*(size_t)f[1]+1]-u[2*(size_t)f[0]+1];
    double bx = u[2*(size_t)f[2]]-u[2*(size_t)f[0]], by = u[2*(size_t)f[2]+1]-u[2*(size_t)f[0]+1];
    return .5*(ax*by-ay*bx);
}

/* A unit square of two faces (one diagonal), refined once and twice; a bent fan of five faces with coordinates whose
 * midpoints round in float, refined three times; the audit's proof on each, and on tampered copies. */
int AsmRefine_selftest(void)
{
    Arena_T arena = Arena_new(); int fails = 0;
    float sq[12] = {0,0,0, 1,0,0, 0,1,0, 1,1,0}, sqn[12] = {0,0,1, 0,0,1, 0,0,1, 0,0,1};
    int32_t sqf[6] = {0,1,2, 1,3,2}, sqv[4] = {10,11,12,13}; uint8_t sqb[4] = {1,1,1,1};
    double squv[8] = {0,0, 1,0, 0,1, 1,1};
    AsmChart in; memset(&in, 0, sizeof in);
    in.nv = 4; in.nf = 2; in.xyz = sq; in.nrm = sqn; in.faces = sqf; in.vid = sqv; in.boundary = sqb; in.placed_uv = squv;
    in.flags = ASM_CHART_SUSPECT; in.area3d = 1.0;
    AsmChart r1, r2;
    int one = !AsmRefine_chart(arena, &in, 1, &r1) && r1.nv == 9 && r1.nf == 8 && AsmRefine_level(&r1) == 1 &&
              (r1.flags & ASM_CHART_SUSPECT) && !memcmp(r1.xyz, sq, sizeof sq) && !memcmp(r1.vid, sqv, sizeof sqv);
    size_t on_boundary = 0, unsourced = 0; double area = 0; int positive = 1;
    if (one) {
        for (size_t v = 4; v < r1.nv; v++) { on_boundary += r1.boundary[v]; unsourced += r1.vid[v] < 0; }
        for (size_t f = 0; f < r1.nf; f++) { area += ar_area3(r1.xyz, r1.faces+3*f); positive &= ar_signed_uv(r1.placed_uv, r1.faces+3*f) > 0; }
    }
    one = one && on_boundary == 4 && unsourced == 5 && fabs(area-1) < 1e-12 && positive;
    int two = !AsmRefine_chart(arena, &in, 2, &r2) && r2.nv == 25 && r2.nf == 32 && AsmRefine_level(&r2) == 2;
    size_t nv0 = 0, nf0 = 0; int32_t *f0 = NULL;
    int proof = AsmRefine_verify(arena, &r2, &nv0, &nf0, &f0) && nv0 == 4 && nf0 == 2 && f0 && !memcmp(f0, sqf, sizeof sqf) &&
                AsmRefine_verify(arena, &r1, NULL, NULL, NULL) && !AsmRefine_verify(arena, &in, NULL, NULL, NULL);
    /* a bent fan: a centre vertex and five rim vertices off any plane, coordinates whose midpoints round */
    float fan[18] = {.1f,.2f,.3f, 1.37f,.11f,.29f, .53f,1.21f,.47f, -.71f,.93f,.61f, -.89f,-.37f,.13f, .41f,-1.13f,.77f};
    int32_t fanf[15] = {0,1,2, 0,2,3, 0,3,4, 0,4,5, 0,5,1}, fanv[6] = {3,4,5,6,7,8};
    AsmChart fin; memset(&fin, 0, sizeof fin); fin.nv = 6; fin.nf = 5; fin.xyz = fan; fin.faces = fanf; fin.vid = fanv;
    AsmChart r3; double a0 = 0, a3 = 0;
    for (size_t f = 0; f < 5; f++) a0 += ar_area3(fan, fanf+3*f);
    int three = !AsmRefine_chart(arena, &fin, 3, &r3) && r3.nf == 5*64 && AsmRefine_verify(arena, &r3, &nv0, &nf0, &f0) &&
                nv0 == 6 && nf0 == 5 && !memcmp(f0, fanf, sizeof fanf);
    if (three) for (size_t f = 0; f < r3.nf; f++) a3 += ar_area3(r3.xyz, r3.faces+3*f);
    three = three && fabs(a3-a0) < 1e-5*a0;
    /* tampering: a moved midpoint, a rewired face, a source id on a new vertex, a refined chart refined again, 4 levels */
    int tamper = 1;
    if (three) {
        AsmChart t = r3; float *x = ARENA_ALLOC(arena, 3*r3.nv*sizeof *x); memcpy(x, r3.xyz, 3*r3.nv*sizeof *x);
        x[3*(r3.nv-1)] += 1e-3f; t.xyz = x; tamper &= !AsmRefine_verify(arena, &t, NULL, NULL, NULL);
        t = r3; int32_t *ff = ARENA_ALLOC(arena, 3*r3.nf*sizeof *ff); memcpy(ff, r3.faces, 3*r3.nf*sizeof *ff);
        int32_t sw = ff[3*7+1]; ff[3*7+1] = ff[3*7+2]; ff[3*7+2] = sw; t.faces = ff; tamper &= !AsmRefine_verify(arena, &t, NULL, NULL, NULL);
        t = r3; int32_t *vv = ARENA_ALLOC(arena, r3.nv*sizeof *vv); memcpy(vv, r3.vid, r3.nv*sizeof *vv);
        vv[r3.nv-1] = 9; t.vid = vv; tamper &= !AsmRefine_verify(arena, &t, NULL, NULL, NULL);
        AsmChart again; tamper &= AsmRefine_chart(arena, &r3, 1, &again) == -1 && AsmRefine_chart(arena, &fin, 4, &again) == -1;
    }
    fails += !one+!two+!proof+!three+!tamper;
    fprintf(stderr, "  exact chart refinement (2026-11-16, lqa10): a square refined once (9 vertices, 8 faces, 4 boundary midpoints, "
            "area kept, winding kept) %s, twice (25, 32) %s, the audit's proof recovers the source faces %s, a bent fan refined "
            "three times proved with area kept %s, a moved midpoint / a rewired face / a source id on a new vertex / a second "
            "refinement / 4 levels refused %s\n", one ? "ok" : "FAIL", two ? "ok" : "FAIL", proof ? "ok" : "FAIL",
            three ? "ok" : "FAIL", tamper ? "ok" : "FAIL");
    Arena_dispose(&arena);
    return fails;
}
