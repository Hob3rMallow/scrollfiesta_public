#include "asm_boundary.h"
#include "asm_continuity.h"
#include "../common/csr.h"
#include "../common/pipeline_constants.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct AbLinks { int32_t neighbour[2]; double length[2]; } AbLinks;
typedef struct AbStart { int32_t index, va, vb; int priority; } AbStart;

static double ab_distance(const AsmChart *c, int32_t a, int32_t b)
{
    double squared = 0;
    for (size_t k = 0; k < 3; k++) {
        double delta = (double)c->xyz[3*(size_t)a+k] - (double)c->xyz[3*(size_t)b+k];
        squared += delta*delta;
    }
    return sqrt(squared);
}

static int32_t ab_slot(const int32_t *off, const int32_t *col, int32_t a, int32_t b)
{
    int32_t lo = off[a], hi = off[(size_t)a+1];
    while (lo < hi) {
        int32_t mid = lo + (hi-lo)/2;
        if (col[mid] < b) lo = mid+1; else hi = mid;
    }
    return lo < off[(size_t)a+1] && col[lo] == b ? lo : -1;
}

static void ab_add_link(AbLinks *links, int32_t a, int32_t b, double length, double max_step)
{
    if (a == b || length > max_step) return;
    int ka = links[a].neighbour[0] < 0 ? 0 : 1;
    int kb = links[b].neighbour[0] < 0 ? 0 : 1;
    assert(links[a].neighbour[ka] < 0 && links[b].neighbour[kb] < 0);
    links[a].neighbour[ka] = b; links[a].length[ka] = length;
    links[b].neighbour[kb] = a; links[b].length[kb] = length;
}

/* Only the boundary CSR slots participate. Walk through unsampled original
 * vertices, accumulating physical length; never bridge two separate loops.
 * Links longer than max_step are not made. mean_edge (optional) receives the
 * chart's mean boundary edge length over all its loops. */
static int ab_chart_links(Arena_T arena, const AsmChart *c, const int32_t *sample_at, AbLinks *links, double *point_mass,
                          double max_step, double *mean_edge)
{
    double boundary_length = 0; size_t boundary_vertices = 0;
    Arena_Mark mark = Arena_save(arena);
    int status = -1;
    CSR_T graph = CSR_from_faces(arena,c->faces,c->nf,c->nv);
    const int32_t *off = CSR_offset(graph), *col = CSR_target(graph);
    size_t nnz = (size_t)CSR_nnz(graph);
    uint8_t *incidence = ARENA_CALLOC(arena,nnz,1);
    int32_t *boundary = ARENA_ALLOC(arena,2*c->nv*sizeof *boundary);
    uint8_t *degree = ARENA_CALLOC(arena,c->nv,1), *seen = ARENA_CALLOC(arena,c->nv,1);
    for (size_t i = 0; i < 2*c->nv; i++) boundary[i] = -1;
    for (size_t face = 0; face < c->nf; face++) {
        const int32_t *f = c->faces+3*face;
        /* Repeated-index zero faces supply neither a frame nor an edge. */
        if (f[0] == f[1] || f[0] == f[2] || f[1] == f[2]) continue;
        for (size_t k = 0; k < 3; k++) {
            int32_t a = f[k], b = f[(k+1)%3];
            int32_t ka = ab_slot(off,col,a,b), kb = ab_slot(off,col,b,a);
            if (ka < 0 || kb < 0 || incidence[ka] == 2 || incidence[kb] == 2) goto done;
            incidence[ka]++; incidence[kb]++;
        }
    }
    for (size_t v = 0; v < c->nv; v++) {
        for (int32_t k = off[v]; k < off[v+1]; k++) if (incidence[k] == 1) {
            if (degree[v] == 2) goto done;
            boundary[2*v+degree[v]] = col[k]; degree[v]++;
        }
        if (degree[v] == 1 || (sample_at[v] >= 0 && degree[v] != 2)) goto done;
        if (point_mass && sample_at[v] >= 0)
            point_mass[sample_at[v]] = .5*(ab_distance(c,(int32_t)v,boundary[2*v])+
                                           ab_distance(c,(int32_t)v,boundary[2*v+1]));
    }
    for (size_t start = 0; start < c->nv; start++) {
        if (!degree[start] || seen[start]) continue;
        int32_t current = (int32_t)start, previous = -1, first_sample = -1, last_sample = -1;
        double length = 0, first_position = 0, last_position = 0;
        size_t observations = 0;
        while (!seen[current]) {
            seen[current] = 1;
            int32_t sample = sample_at[current];
            if (sample >= 0) {
                if (first_sample < 0) { first_sample = sample; first_position = length; }
                if (last_sample >= 0) ab_add_link(links,last_sample,sample,length-last_position,max_step);
                last_sample = sample; last_position = length; observations++;
            }
            int32_t next = boundary[2*(size_t)current];
            if (next == previous) next = boundary[2*(size_t)current+1];
            double step = ab_distance(c,current,next);
            if (!(step > 0) || !isfinite(step)) goto done;
            length += step; previous = current; current = next; boundary_vertices++;
        }
        if (current != (int32_t)start) goto done;
        boundary_length += length;
        if (observations >= 3) ab_add_link(links,last_sample,first_sample,length-last_position+first_position,max_step);
        else if (observations == 2) {
            /* Two observations do not identify which arc of a cycle they
             * represent. Keep the point obligations without inventing a run. */
            links[first_sample].neighbour[0] = links[first_sample].neighbour[1] = -1;
            links[last_sample].neighbour[0] = links[last_sample].neighbour[1] = -1;
        }
    }
    if (mean_edge) *mean_edge = boundary_vertices ? boundary_length/(double)boundary_vertices : 0;
    status = 0;
done:
    Arena_restore(arena,mark); return status;
}

static int ab_start_compare(const void *one, const void *two)
{
    const AbStart *a = one, *b = two;
    if (a->priority != b->priority) return a->priority < b->priority ? -1 : 1;
    if (a->va != b->va) return a->va < b->va ? -1 : 1;
    if (a->vb != b->vb) return a->vb < b->vb ? -1 : 1;
    return (a->index > b->index) - (a->index < b->index);
}

/* scaled: the step cap and the length tolerance follow the two charts' mean
 * boundary edge e (ASM_CONT_RUN_STEP_EDGES / ASM_CONT_RUN_ERROR_EDGES; never
 * below the absolute limits); unscaled is the original absolute rule. */
static int ab_order(Arena_T arena, const AsmChart *a, const AsmChart *b,
                    AsmCorr *samples, size_t count, AsmBoundaryStats *stats, int scaled)
{
    assert(arena && a && b && stats && (samples || !count));
    memset(stats,0,sizeof *stats);
    if (!count) return 0;
    if (count > INT32_MAX || a->nv > INT32_MAX || b->nv > INT32_MAX ||
        a->nf > INT32_MAX/6 || b->nf > INT32_MAX/6) return -1;
    const AsmChart *charts[2] = {a,b};
    for (size_t side = 0; side < 2; side++) {
        const AsmChart *c = charts[side];
        if (!c->nv || !c->nf || !c->xyz || !c->faces) return -1;
        for (size_t k = 0; k < 3*c->nf; k++)
            if (c->faces[k] < 0 || (size_t)c->faces[k] >= c->nv) return -1;
    }
    Arena_Mark mark = Arena_save(arena);
    int status = -1;
    int32_t *at_a = ARENA_ALLOC(arena,a->nv*sizeof *at_a), *at_b = ARENA_ALLOC(arena,b->nv*sizeof *at_b);
    uint8_t *active = ARENA_CALLOC(arena,count,1), *seen = ARENA_CALLOC(arena,count,1);
    AbLinks *left = ARENA_CALLOC(arena,count,sizeof *left), *right = ARENA_CALLOC(arena,count,sizeof *right);
    AbLinks *joint = ARENA_CALLOC(arena,count,sizeof *joint);
    AbStart *starts = ARENA_ALLOC(arena,count*sizeof *starts);
    AsmCorr *ordered = ARENA_ALLOC(arena,count*sizeof *ordered);
    for (size_t i = 0; i < a->nv; i++) at_a[i] = -1;
    for (size_t i = 0; i < b->nv; i++) at_b[i] = -1;
    for (size_t i = 0; i < count; i++) {
        left[i].neighbour[0] = left[i].neighbour[1] = -1;
        right[i].neighbour[0] = right[i].neighbour[1] = -1;
        joint[i].neighbour[0] = joint[i].neighbour[1] = -1;
        if (samples[i].valid != 3) continue;
        int32_t va = samples[i].va, vb = samples[i].vb;
        if (va < 0 || vb < 0 || (size_t)va >= a->nv || (size_t)vb >= b->nv) goto done;
        int32_t ia = at_a[va], ib = at_b[vb];
        if (ia >= 0 || ib >= 0) {
            if (ia != ib) goto done;
            stats->duplicate_samples++; continue;
        }
        at_a[va] = at_b[vb] = (int32_t)i; active[i] = 1;
    }
    double edge_a = 0, edge_b = 0, step = ASM_CONT_RUN_MAX_STEP, tolerance = ASM_CONT_RUN_MAX_LENGTH_ERROR;
    double link_cap = scaled ? INFINITY : ASM_CONT_RUN_MAX_STEP;
    if (ab_chart_links(arena,a,at_a,left,NULL,link_cap,&edge_a) ||
        ab_chart_links(arena,b,at_b,right,NULL,link_cap,&edge_b)) goto done;
    if (scaled) {
        double e = fmax(edge_a,edge_b);
        step = fmax(ASM_CONT_RUN_MAX_STEP,ASM_CONT_RUN_STEP_EDGES*e);
        tolerance = fmax(ASM_CONT_RUN_MAX_LENGTH_ERROR,ASM_CONT_RUN_ERROR_EDGES*e);
    }
    for (size_t i = 0; i < count; i++) if (active[i]) {
        for (size_t ka = 0; ka < 2; ka++) {
            int32_t j = left[i].neighbour[ka];
            if (j < 0 || (size_t)j <= i || left[i].length[ka] > step) continue;
            for (size_t kb = 0; kb < 2; kb++) if (right[i].neighbour[kb] == j && right[i].length[kb] <= step &&
                fabs(left[i].length[ka]-right[i].length[kb]) <= tolerance) {
                ab_add_link(joint,(int32_t)i,j,.5*(left[i].length[ka]+right[i].length[kb]),step);
            }
        }
    }
    size_t nstart = 0, written = 0;
    for (size_t i = 0; i < count; i++) if (active[i]) {
        int degree = (joint[i].neighbour[0] >= 0) + (joint[i].neighbour[1] >= 0);
        starts[nstart++] = (AbStart){(int32_t)i,samples[i].va,samples[i].vb,degree == 1 ? 0 : degree == 2 ? 1 : 2};
    }
    qsort(starts,nstart,sizeof *starts,ab_start_compare);
    for (size_t seed = 0; seed < nstart; seed++) {
        int32_t current = starts[seed].index, previous = -1;
        if (seen[current]) continue;
        size_t begin = written;
        double length = 0;
        while (!seen[current]) {
            seen[current] = 1;
            ordered[written] = samples[current]; ordered[written].run = (int32_t)stats->runs; written++;
            int next_slot = -1;
            for (int k = 0; k < 2; k++) {
                int32_t neighbour = joint[current].neighbour[k];
                if (neighbour < 0 || neighbour == previous) continue;
                if (next_slot < 0 || samples[neighbour].va < samples[joint[current].neighbour[next_slot]].va) next_slot = k;
            }
            if (next_slot < 0) break;
            length += joint[current].length[next_slot];
            previous = current; current = joint[current].neighbour[next_slot];
        }
        if (written-begin >= ASM_CONT_RUN_MIN_SAMPLES && length >= ASM_CONT_RUN_MIN_LENGTH) {
            stats->supported_runs++; stats->support_length += length;
        } else stats->short_run_samples += written-begin;
        stats->runs++;
    }
    stats->ordered_samples = written;
    for (size_t i = 0; i < count; i++) if (!active[i]) {
        ordered[written] = samples[i]; ordered[written].run = -1; written++;
    }
    if (written != count) goto done;
    if (!stats->supported_runs) for (size_t i = 0; i < count; i++) ordered[i].run = -1;
    memcpy(samples,ordered,count*sizeof *samples); status = 0;
done:
    Arena_restore(arena,mark); return status;
}

int AsmBoundary_order(Arena_T arena, const AsmChart *a, const AsmChart *b,
                      AsmCorr *samples, size_t count, AsmBoundaryStats *stats)
{
    return ab_order(arena,a,b,samples,count,stats,0);
}

int AsmBoundary_order_scaled(Arena_T arena, const AsmChart *a, const AsmChart *b,
                             AsmCorr *samples, size_t count, AsmBoundaryStats *stats)
{
    return ab_order(arena,a,b,samples,count,stats,1);
}

int AsmBoundary_recertify_sources_reader(Arena_T arena, AsmRun *run, double switch_off, AsmRecertStats *st,
                                         AsmBoundaryChartReader reader,void *context)
{
    assert(arena && run && st);
    memset(st,0,sizeof *st);
    for (size_t r = 0; r < run->n_rels; r++) {
        AsmRelation *R = &run->rels[r];
        if (R->continuity & ASM_CONT_SOURCE) continue;
        if (R->corr_first < 0 || R->corr_count < (int32_t)ASM_CONT_RUN_MIN_SAMPLES) continue;
        if (R->flags & (ASM_REL_DROPPED | ASM_REL_CONTACT | ASM_REL_PLACEMENT_ONLY | ASM_REL_CROSSWRAP | ASM_REL_TORN)) continue;
        /* the robust pose solve's own outliers stay switched off */
        if ((R->flags & ASM_REL_SWITCHED) && !(R->robust_w >= switch_off)) continue;
        if (R->a < 0 || R->b < 0 || (size_t)R->a >= run->n_charts || (size_t)R->b >= run->n_charts) continue;
        if ((size_t)R->corr_first + (size_t)R->corr_count > run->n_corr) continue;
        const AsmChart *A = &run->charts[R->a], *B = &run->charts[R->b];
        if ((A->flags | B->flags) & ASM_CHART_EXCLUDED_MASK) continue;
        if (reader && (reader(context,(size_t)R->a,&A) || reader(context,(size_t)R->b,&B))) return -1;
        if (!AsmChart_in_layout(A) || !AsmChart_in_layout(B)) continue;
        st->tested++;
        /* order a copy: the stored witnesses change only when a run is found */
        Arena_Mark mark = Arena_save(arena);
        size_t n = (size_t)R->corr_count;
        AsmCorr *copy = ARENA_ALLOC(arena,n*sizeof *copy);
        memcpy(copy,run->corr+(size_t)R->corr_first,n*sizeof *copy);
        AsmBoundaryStats ordered = {0};
        int found = !ab_order(arena,A,B,copy,n,&ordered,1) && ordered.supported_runs;
        if (found) {
            memcpy(run->corr+(size_t)R->corr_first,copy,n*sizeof *copy);
            R->continuity |= ASM_CONT_SOURCE;
            if (R->flags & ASM_REL_SWITCHED) { R->flags &= ~(uint32_t)ASM_REL_SWITCHED; st->unswitched++; }
            st->gained++;
        }
        Arena_restore(arena,mark);
    }
    return 0;
}

int AsmBoundary_recertify_sources(Arena_T arena, AsmRun *run, double switch_off, AsmRecertStats *st)
{return AsmBoundary_recertify_sources_reader(arena,run,switch_off,st,NULL,NULL);}

/* The reference: one CSR build and full boundary walk per seam (selftest). */
static int ab_weights_direct(Arena_T arena, const AsmChart *a, const AsmChart *b,
                             const AsmCorr *samples, size_t count, double *weights)
{
    if (!arena || !a || !b || !samples || !weights || !count || count > INT32_MAX ||
        a->nv > INT32_MAX || b->nv > INT32_MAX || a->nf > INT32_MAX/6 || b->nf > INT32_MAX/6) return -1;
    const AsmChart *charts[2] = {a,b};
    for (int side = 0; side < 2; side++) {
        const AsmChart *c = charts[side];
        if (!c->nv || !c->nf || !c->xyz || !c->faces) return -1;
        for (size_t k = 0; k < 3*c->nf; k++) if (c->faces[k] < 0 || (size_t)c->faces[k] >= c->nv) return -1;
    }
    memset(weights,0,count*sizeof *weights);
    Arena_Mark mark = Arena_save(arena); int status = -1;
    int32_t *at[2]; AbLinks *links[2]; double *mass[2];
    for (int side = 0; side < 2; side++) {
        at[side] = ARENA_ALLOC(arena,charts[side]->nv*sizeof(int32_t));
        links[side] = ARENA_CALLOC(arena,count,sizeof(AbLinks));
        mass[side] = ARENA_CALLOC(arena,count,sizeof(double));
        for (size_t v = 0; v < charts[side]->nv; v++) at[side][v] = -1;
        for (size_t i = 0; i < count; i++) {
            links[side][i].neighbour[0] = links[side][i].neighbour[1] = -1;
            int32_t v = side ? samples[i].vb : samples[i].va;
            if (samples[i].valid != 3 || v < 0 || (size_t)v >= charts[side]->nv || at[side][v] >= 0) goto done;
            at[side][v] = (int32_t)i;
        }
        if (ab_chart_links(arena,charts[side],at[side],links[side],mass[side],ASM_CONT_RUN_MAX_STEP,NULL)) goto done;
    }
    for (size_t i = 0; i < count; i++) {
        for (int ka = 0; ka < 2; ka++) {
            int32_t j = links[0][i].neighbour[ka];
            if (j < 0 || (size_t)j <= i) continue;
            for (int kb = 0; kb < 2; kb++) if (links[1][i].neighbour[kb] == j &&
                fabs(links[0][i].length[ka]-links[1][i].length[kb]) <= ASM_CONT_RUN_MAX_LENGTH_ERROR) {
                double half = .25*(links[0][i].length[ka]+links[1][i].length[kb]);
                weights[i] += half; weights[j] += half;
            }
        }
    }
    for (size_t i = 0; i < count; i++) {
        if (weights[i] == 0) weights[i] = .5*(mass[0][i]+mass[1][i]);
        if (!(weights[i] > 0) || !isfinite(weights[i])) goto done;
    }
    status = 0;
done:
    Arena_restore(arena,mark); return status;
}

/* ---- per-chart loops, shared by every seam of the chart ------------------- */

struct AsmBoundaryLoops {
    int valid;          /* faces in range, manifold edges, every boundary loop closes with positive steps */
    int32_t *boundary;  /* [2*nv] the two boundary neighbours of a boundary vertex, else -1 */
    uint8_t *degree;    /* [nv] 0 or 2 */
    int32_t *start;     /* [nv] lowest vertex of the vertex's boundary loop, else -1 */
};

/* The seam-independent part of ab_chart_links, run once per chart: its checks
 * fail a chart for every seam alike, so they move here unchanged. */
AsmBoundaryLoops *AsmBoundary_loops(Arena_T arena, const AsmChart *c)
{
    AsmBoundaryLoops *L = ARENA_ALLOC(arena,sizeof *L); memset(L,0,sizeof *L);
    if (!c || !c->nv || !c->nf || !c->xyz || !c->faces || c->nv > INT32_MAX || c->nf > INT32_MAX/6) return L;
    for (size_t k = 0; k < 3*c->nf; k++) if (c->faces[k] < 0 || (size_t)c->faces[k] >= c->nv) return L;
    L->boundary = ARENA_ALLOC(arena,2*c->nv*sizeof *L->boundary);
    L->degree = ARENA_CALLOC(arena,c->nv,1);
    L->start = ARENA_ALLOC(arena,c->nv*sizeof *L->start);
    for (size_t i = 0; i < 2*c->nv; i++) L->boundary[i] = -1;
    for (size_t v = 0; v < c->nv; v++) L->start[v] = -1;
    Arena_Mark mark = Arena_save(arena);
    CSR_T graph = CSR_from_faces(arena,c->faces,c->nf,c->nv);
    const int32_t *off = CSR_offset(graph), *col = CSR_target(graph);
    size_t nnz = (size_t)CSR_nnz(graph);
    uint8_t *incidence = ARENA_CALLOC(arena,nnz?nnz:1,1);
    for (size_t face = 0; face < c->nf; face++) {
        const int32_t *f = c->faces+3*face;
        if (f[0] == f[1] || f[0] == f[2] || f[1] == f[2]) continue;
        for (size_t k = 0; k < 3; k++) {
            int32_t a = f[k], b = f[(k+1)%3];
            int32_t ka = ab_slot(off,col,a,b), kb = ab_slot(off,col,b,a);
            if (ka < 0 || kb < 0 || incidence[ka] == 2 || incidence[kb] == 2) goto done;
            incidence[ka]++; incidence[kb]++;
        }
    }
    for (size_t v = 0; v < c->nv; v++) {
        for (int32_t k = off[v]; k < off[v+1]; k++) if (incidence[k] == 1) {
            if (L->degree[v] == 2) goto done;
            L->boundary[2*v+L->degree[v]] = col[k]; L->degree[v]++;
        }
        if (L->degree[v] == 1) goto done;
    }
    for (size_t start = 0; start < c->nv; start++) {
        if (!L->degree[start] || L->start[start] >= 0) continue;
        int32_t current = (int32_t)start, previous = -1;
        while (L->start[current] < 0) {
            L->start[current] = (int32_t)start;
            int32_t next = L->boundary[2*(size_t)current];
            if (next == previous) next = L->boundary[2*(size_t)current+1];
            double step = ab_distance(c,current,next);
            if (!(step > 0) || !isfinite(step)) goto done;
            previous = current; current = next;
        }
        if (current != (int32_t)start) goto done;
    }
    L->valid = 1;
done:
    Arena_restore(arena,mark); return L;
}

static int ab_int32_order(const void *one, const void *two)
{
    int32_t a = *(const int32_t *)one, b = *(const int32_t *)two;
    return (a > b) - (a < b);
}

/* The seam part of ab_chart_links: the sampled vertices' checks and point
 * masses, then only the loops that hold samples, lowest start first, each
 * walked from the same vertex in the same direction as the full walk. */
static int ab_chart_links_loops(Arena_T arena, const AsmChart *c, const AsmBoundaryLoops *L, const int32_t *sample_at,
                                const int32_t *vertex, size_t count, AbLinks *links, double *point_mass)
{
    if (!L->valid) return -1;
    int32_t *starts = ARENA_ALLOC(arena,(count ? count : 1)*sizeof *starts); size_t n = 0;
    for (size_t i = 0; i < count; i++) {
        int32_t v = vertex[i];
        if (L->degree[v] != 2) return -1;
        point_mass[i] = .5*(ab_distance(c,v,L->boundary[2*(size_t)v])+ab_distance(c,v,L->boundary[2*(size_t)v+1]));
        starts[n++] = L->start[v];
    }
    qsort(starts,n,sizeof *starts,ab_int32_order);
    for (size_t i = 0; i < n; i++) {
        if (i && starts[i] == starts[i-1]) continue;
        int32_t start = starts[i], current = start, previous = -1, first_sample = -1, last_sample = -1;
        double length = 0, first_position = 0, last_position = 0;
        size_t observations = 0;
        do {
            int32_t sample = sample_at[current];
            if (sample >= 0) {
                if (first_sample < 0) { first_sample = sample; first_position = length; }
                if (last_sample >= 0) ab_add_link(links,last_sample,sample,length-last_position,ASM_CONT_RUN_MAX_STEP);
                last_sample = sample; last_position = length; observations++;
            }
            int32_t next = L->boundary[2*(size_t)current];
            if (next == previous) next = L->boundary[2*(size_t)current+1];
            length += ab_distance(c,current,next); previous = current; current = next;
        } while (current != start);
        if (observations >= 3) ab_add_link(links,last_sample,first_sample,length-last_position+first_position,ASM_CONT_RUN_MAX_STEP);
        else if (observations == 2) {
            links[first_sample].neighbour[0] = links[first_sample].neighbour[1] = -1;
            links[last_sample].neighbour[0] = links[last_sample].neighbour[1] = -1;
        }
    }
    return 0;
}

int AsmBoundary_weights_loops(Arena_T arena, const AsmChart *a, const AsmBoundaryLoops *la,
                              const AsmChart *b, const AsmBoundaryLoops *lb,
                              const AsmCorr *samples, size_t count, double *weights)
{
    if (!arena || !a || !b || !la || !lb || !samples || !weights || !count || count > INT32_MAX ||
        a->nv > INT32_MAX || b->nv > INT32_MAX || a->nf > INT32_MAX/6 || b->nf > INT32_MAX/6) return -1;
    const AsmChart *charts[2] = {a,b}; const AsmBoundaryLoops *loops[2] = {la,lb};
    for (int side = 0; side < 2; side++) {
        const AsmChart *c = charts[side];
        if (!c->nv || !c->nf || !c->xyz || !c->faces || !loops[side]->boundary) return -1;
    }
    memset(weights,0,count*sizeof *weights);
    Arena_Mark mark = Arena_save(arena); int status = -1;
    int32_t *at[2], *vertex[2]; AbLinks *links[2]; double *mass[2];
    for (int side = 0; side < 2; side++) {
        at[side] = ARENA_ALLOC(arena,charts[side]->nv*sizeof(int32_t));
        vertex[side] = ARENA_ALLOC(arena,count*sizeof(int32_t));
        links[side] = ARENA_CALLOC(arena,count,sizeof(AbLinks));
        mass[side] = ARENA_CALLOC(arena,count,sizeof(double));
        for (size_t v = 0; v < charts[side]->nv; v++) at[side][v] = -1;
        for (size_t i = 0; i < count; i++) {
            links[side][i].neighbour[0] = links[side][i].neighbour[1] = -1;
            int32_t v = side ? samples[i].vb : samples[i].va;
            if (samples[i].valid != 3 || v < 0 || (size_t)v >= charts[side]->nv || at[side][v] >= 0) goto done;
            at[side][v] = (int32_t)i; vertex[side][i] = v;
        }
        if (ab_chart_links_loops(arena,charts[side],loops[side],at[side],vertex[side],count,links[side],mass[side])) goto done;
    }
    for (size_t i = 0; i < count; i++) {
        for (int ka = 0; ka < 2; ka++) {
            int32_t j = links[0][i].neighbour[ka];
            if (j < 0 || (size_t)j <= i) continue;
            for (int kb = 0; kb < 2; kb++) if (links[1][i].neighbour[kb] == j &&
                fabs(links[0][i].length[ka]-links[1][i].length[kb]) <= ASM_CONT_RUN_MAX_LENGTH_ERROR) {
                double half = .25*(links[0][i].length[ka]+links[1][i].length[kb]);
                weights[i] += half; weights[j] += half;
            }
        }
    }
    for (size_t i = 0; i < count; i++) {
        if (weights[i] == 0) weights[i] = .5*(mass[0][i]+mass[1][i]);
        if (!(weights[i] > 0) || !isfinite(weights[i])) goto done;
    }
    status = 0;
done:
    Arena_restore(arena,mark); return status;
}

int AsmBoundary_weights(Arena_T arena, const AsmChart *a, const AsmChart *b,
                        const AsmCorr *samples, size_t count, double *weights)
{
    if (!arena || !a || !b) return -1;
    Arena_Mark mark = Arena_save(arena);
    AsmBoundaryLoops *la = AsmBoundary_loops(arena,a), *lb = AsmBoundary_loops(arena,b);
    int status = AsmBoundary_weights_loops(arena,a,la,b,lb,samples,count,weights);
    Arena_restore(arena,mark); return status;
}

/* Coarse charts across a cube seam (the PHerc1203 cand-1 class): chart A's
 * boundary is straight with 4.5-vox edges, chart B's a staircase zig-zag
 * (amplitude 3 vox, 2.25-vox steps). Ten witnesses every 9 vox: A's arc
 * between consecutive witnesses is 9.0, B's 15.0. The absolute 4-vox
 * agreement finds no run; the scaled one (e = A's 4.58 vox mean edge,
 * tolerance 6.4) finds one. The re-certification then touches exactly the
 * eligible relations. */
static int ab_test_read_chart(void *context,size_t chart,const AsmChart **out)
{
    const AsmRun *run=context;if(chart>=run->n_charts)return -1;*out=run->charts+chart;return 0;
}

static int ab_selftest_staircase(Arena_T arena)
{
    enum { KA = 19, KB = 37, NA = 2*KA, NB = 2*KB, W = 10, R = 5 };
    float xa[3*NA], xb[3*NB], uva[2*NA] = {0}, uvb[2*NB] = {0};
    int32_t fa[3*2*(KA-1)], fb[3*2*(KB-1)];
    for (int i = 0; i < KA; i++) for (int row = 0; row < 2; row++) {
        float *p = xa+3*(row*KA+i); p[0] = (float)(4.5*i); p[1] = row ? -6.f : 0.f; p[2] = 100.f;
    }
    for (int i = 0; i < KB; i++) for (int row = 0; row < 2; row++) {
        float *p = xb+3*(row*KB+i); p[0] = (float)(2.25*i); p[1] = row ? 7.f : (i%2 ? 3.5f : .5f); p[2] = 100.f;
    }
    for (int i = 0; i+1 < KA; i++) {
        int32_t q[6] = {i,KA+i,KA+i+1,i,KA+i+1,i+1}; memcpy(fa+6*i,q,sizeof q);
    }
    for (int i = 0; i+1 < KB; i++) {
        int32_t q[6] = {i,KB+i,KB+i+1,i,KB+i+1,i+1}; memcpy(fb+6*i,q,sizeof q);
    }
    AsmChart ch[2] = {{0}};
    ch[0].xyz = xa; ch[0].faces = fa; ch[0].nv = NA; ch[0].nf = 2*(KA-1); ch[0].uv = uva;
    ch[1].xyz = xb; ch[1].faces = fb; ch[1].nv = NB; ch[1].nf = 2*(KB-1); ch[1].uv = uvb;
    AsmCorr base[W];
    for (int k = 0; k < W; k++) { base[k] = (AsmCorr){0}; base[k].va = 2*k; base[k].vb = 4*k; base[k].valid = 3; base[k].run = -1; }
    int failures = 0;
    AsmCorr p[W]; AsmBoundaryStats st = {0};
    memcpy(p,base,sizeof base);
    if (AsmBoundary_order(arena,&ch[0],&ch[1],p,W,&st) || st.supported_runs) failures++;
    for (int k = 0; k < W; k++) if (p[k].run != -1) failures++;
    memcpy(p,base,sizeof base);
    if (AsmBoundary_order_scaled(arena,&ch[0],&ch[1],p,W,&st) || st.supported_runs != 1 || st.ordered_samples != W) failures++;
    for (int k = 0; k < W; k++) if (p[k].run != 0) failures++;
    /* re-certification: r0 switched by continuity (robust_w 1) gains SOURCE and
     * loses SWITCHED; r1 a pose-solve outlier (robust_w 0.1), r2 WEAK|CROSSWRAP
     * and r4 (already SOURCE) are untouched; r3 an unswitched join gains SOURCE */
    AsmCorr corr[R*W]; AsmRelation rel[R]; AsmRun run = {0};
    for (int r = 0; r < R; r++) {
        memcpy(corr+r*W,base,sizeof base);
        rel[r] = (AsmRelation){0}; rel[r].a = 0; rel[r].b = 1; rel[r].corr_first = r*W; rel[r].corr_count = W;
        rel[r].robust_w = 1.0;
    }
    rel[0].flags = ASM_REL_SWITCHED;
    rel[1].flags = ASM_REL_SWITCHED; rel[1].robust_w = 0.1;
    rel[2].flags = ASM_REL_WEAK | ASM_REL_CROSSWRAP;
    rel[4].continuity = ASM_CONT_SOURCE;
    run.charts = ch; run.n_charts = 2; run.rels = rel; run.n_rels = R; run.corr = corr; run.n_corr = R*W;
    AsmRelation original_rel[R];AsmCorr original_corr[R*W];
    memcpy(original_rel,rel,sizeof rel);memcpy(original_corr,corr,sizeof corr);
    AsmRecertStats rs;
    if (AsmBoundary_recertify_sources(arena,&run,ASM_SWITCH_OFF,&rs) || rs.tested != 2 || rs.gained != 2 || rs.unswitched != 1) failures++;
    if (!(rel[0].continuity & ASM_CONT_SOURCE) || (rel[0].flags & ASM_REL_SWITCHED)) failures++;
    if ((rel[1].continuity & ASM_CONT_SOURCE) || !(rel[1].flags & ASM_REL_SWITCHED)) failures++;
    if ((rel[2].continuity & ASM_CONT_SOURCE) || rel[2].flags != (ASM_REL_WEAK | ASM_REL_CROSSWRAP)) failures++;
    if (!(rel[3].continuity & ASM_CONT_SOURCE) || rel[3].flags) failures++;
    if (rel[4].continuity != ASM_CONT_SOURCE) failures++;
    for (int k = 0; k < W; k++) {
        if (corr[0*W+k].run != 0 || corr[3*W+k].run != 0) failures++;
        if (memcmp(corr+1*W+k,base+k,sizeof *base) || memcmp(corr+2*W+k,base+k,sizeof *base) ||
            memcmp(corr+4*W+k,base+k,sizeof *base)) failures++;
    }
    AsmRelation streamed_rel[R];AsmCorr streamed_corr[R*W];
    memcpy(streamed_rel,original_rel,sizeof streamed_rel);memcpy(streamed_corr,original_corr,sizeof streamed_corr);
    AsmRun streamed=run;streamed.rels=streamed_rel;streamed.corr=streamed_corr;AsmRecertStats streamed_stats={0};
    if(AsmBoundary_recertify_sources_reader(arena,&streamed,ASM_SWITCH_OFF,&streamed_stats,ab_test_read_chart,&run) ||
        streamed_stats.tested!=rs.tested || streamed_stats.gained!=rs.gained || streamed_stats.unswitched!=rs.unswitched ||
        memcmp(streamed_rel,rel,sizeof rel) || memcmp(streamed_corr,corr,sizeof corr))failures++;
    return failures;
}

int AsmBoundary_selftest(void)
{
    enum { N = 65, NV = 2*N, NF = 2*(N-1) };
    Arena_T arena = Arena_new();
    float xyz[2][3*NV]; int32_t faces[3*NF]; AsmCorr points[N];
    AsmChart charts[2] = {{0}}; AsmBoundaryStats stats = {0};
    int failures = 0;
    double expected = 0;
    for (size_t i = 0; i < N; i++) {
        double theta = 1.8*3.141592653589793*(double)i/(N-1);
        for (size_t side = 0; side < 2; side++) for (size_t edge = 0; edge < 2; edge++) {
            size_t v = edge*N+i;
            xyz[side][3*v] = (float)(64+5*cos(theta)); xyz[side][3*v+1] = (float)(64+5*sin(theta));
            xyz[side][3*v+2] = (float)(124+2.6*(double)edge+5.4*(double)side);
        }
        points[i] = (AsmCorr){0}; points[i].va = (int32_t)(N+i); points[i].vb = (int32_t)i; points[i].valid = 3;
        if (i+1 < N) {
            int32_t k = (int32_t)i;
            int32_t face[6] = {k,N+k,N+k+1,k,N+k+1,k+1}; memcpy(faces+6*i,face,sizeof face);
        }
    }
    for (size_t side = 0; side < 2; side++) {
        charts[side].xyz = xyz[side]; charts[side].faces = faces; charts[side].nv = NV; charts[side].nf = NF;
    }
    for (int32_t i = 1; i < N; i++) expected += ab_distance(&charts[0],i-1,i);
    if (AsmBoundary_order(arena,&charts[0],&charts[1],NULL,0,&stats) || stats.runs) failures++;
    /* Input order and a missing UV array cannot change source order. */
    for (size_t i = 0; i < N/2; i++) { AsmCorr p = points[i]; points[i] = points[N-1-i]; points[N-1-i] = p; }
    {   /* On a fine mesh (boundary edges ~0.4 vox) the scaled order is the absolute one, bit for bit. */
        AsmCorr scaled_points[N]; AsmBoundaryStats scaled_stats = {0}, plain_stats = {0}; AsmCorr plain_points[N];
        memcpy(scaled_points,points,sizeof points); memcpy(plain_points,points,sizeof points);
        int rs = AsmBoundary_order_scaled(arena,&charts[0],&charts[1],scaled_points,N,&scaled_stats);
        int rp = AsmBoundary_order(arena,&charts[0],&charts[1],plain_points,N,&plain_stats);
        if (rs || rp || memcmp(scaled_points,plain_points,sizeof points) || memcmp(&scaled_stats,&plain_stats,sizeof plain_stats)) failures++;
    }
    if (AsmBoundary_order(arena,&charts[0],&charts[1],points,N,&stats) || stats.supported_runs != 1 ||
        stats.ordered_samples != N || fabs(stats.support_length-expected) > 1e-6) failures++;
    for (size_t i = 0; i < N; i++) if (points[i].va != (int32_t)(N+i) || points[i].vb != (int32_t)i || points[i].run != 0) failures++;
    /* Removing one strip interval leaves two actual boundary components. */
    int32_t split_faces[3*(NF-2)]; size_t kept = 0;
    for (size_t f = 0; f < NF; f++) if (f/2 != 31) {
        memcpy(split_faces+3*kept,faces+3*f,3*sizeof *faces); kept++;
    }
    charts[0].faces = charts[1].faces = split_faces; charts[0].nf = charts[1].nf = kept;
    if (AsmBoundary_order(arena,&charts[0],&charts[1],points,N,&stats) || stats.supported_runs != 2 || stats.ordered_samples != N) failures++;
    if (points[31].run == points[32].run) failures++;
    /* Bad endpoint indices fail atomically, including existing run labels. */
    points[0].vb = NV; AsmCorr original[N]; memcpy(original,points,sizeof points);
    if (!AsmBoundary_order(arena,&charts[0],&charts[1],points,N,&stats) || memcmp(original,points,sizeof points)) failures++;
    /* Seam weights from per-chart loops equal the direct per-seam walk, bit
     * for bit: one and two boundary loops, all or some samples, a bad
     * endpoint, and one loops object reused by two different seams. */
    for (int variant = 0; variant < 4; variant++) {
        AsmCorr use[N]; size_t n = 0;
        charts[0].faces = charts[1].faces = variant == 0 ? faces : split_faces;
        charts[0].nf = charts[1].nf = variant == 0 ? (size_t)NF : kept;
        for (size_t i = 0; i < N; i++) if (variant != 2 || i%3 == 0) {
            use[n] = (AsmCorr){0}; use[n].va = (int32_t)(N+i); use[n].vb = (int32_t)i; use[n].valid = 3; n++;
        }
        if (variant == 3) use[0].vb = NV;
        double direct[N], cached[N], reused[N];
        int rd = ab_weights_direct(arena,&charts[0],&charts[1],use,n,direct);
        int rl = AsmBoundary_weights(arena,&charts[0],&charts[1],use,n,cached);
        if (rd != rl || (!rd && memcmp(direct,cached,n*sizeof *direct)) || (variant == 3) != (rd != 0)) failures++;
        Arena_Mark mark = Arena_save(arena);
        AsmBoundaryLoops *la = AsmBoundary_loops(arena,&charts[0]), *lb = AsmBoundary_loops(arena,&charts[1]);
        for (int again = 0; again < 2; again++) {
            size_t m = again ? n/2 : n;
            int r1 = ab_weights_direct(arena,&charts[0],&charts[1],use,m,direct);
            int r2 = AsmBoundary_weights_loops(arena,&charts[0],la,&charts[1],lb,use,m,reused);
            if (r1 != r2 || (!r1 && memcmp(direct,reused,m*sizeof *direct))) failures++;
        }
        Arena_restore(arena,mark);
    }
    failures += ab_selftest_staircase(arena);
    Arena_dispose(&arena);
    fprintf(stderr,"  assembly source boundary order: %s (%d failures)\n",failures ? "FAIL" : "ok",failures);
    return failures;
}
