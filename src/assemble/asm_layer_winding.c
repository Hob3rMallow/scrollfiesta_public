/* asm_layer_winding.c -- the stacked-layer merge certificate; see asm_layer_winding.h. */
#include "asm_layer_winding.h"
#include "asm_store.h"
#include "../common/eig3.h"
#include "../common/l1sync.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define AW_PI 3.14159265358979323846

static double aw_wrap_full(double a)   /* to (-pi, pi] */
{
    double r = fmod(a + AW_PI, 2.0 * AW_PI);
    if (r <= 0.0) r += 2.0 * AW_PI;
    return r - AW_PI;
}

static double aw_wrap_half(double a)   /* to (-pi/2, pi/2]: a normal and its opposite are one line */
{
    double r = fmod(a + 0.5 * AW_PI, AW_PI);
    if (r <= 0.0) r += AW_PI;
    return r - 0.5 * AW_PI;
}

static void aw_cross3(const double a[3], const double b[3], double c[3])
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

static int aw_face_ok(const AsmChart *ch, size_t t)
{
    const int32_t *f = ch->faces + 3 * t;
    for (int k = 0; k < 3; k++) if (f[k] < 0 || (size_t)f[k] >= ch->nv) return 0;
    return 1;
}

/* The box's dominant axis direction: the smallest eigenvector of sum (2 area) n n^T over every chart face; the frame
 * e1, e2 spans the plane perpendicular to it. */
static int aw_axis(const AsmRun *run, AsmWinding *w,AsmWindingChartReader reader,void *context,Arena_T scratch)
{
    double m[3][3] = { { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 } };
    size_t used = 0;
    double next_progress=ves_clock_sec()+30.0;
    if(reader)fprintf(stderr,"[orch] stage winding_axis: Measuring the global normal frame across %zu charts\n",run->n_charts);
    for (size_t c = 0; c < run->n_charts; c++) {
        Arena_Mark keep=Arena_save(scratch);AsmChart loaded;const AsmChart *ch = run->charts + c;
        if(reader){
            if(reader(context,c,scratch,&loaded) || loaded.nv!=ch->nv || loaded.nf!=ch->nf)return -1;
            ch=&loaded;
        }
        if (!ch->xyz || !ch->faces) {Arena_restore(scratch,keep);continue;}
        for (size_t t = 0; t < ch->nf; t++) {
            if (!aw_face_ok(ch, t)) continue;
            const int32_t *f = ch->faces + 3 * t;
            double e1[3], e2[3], n[3];
            for (int d = 0; d < 3; d++) {
                e1[d] = (double)ch->xyz[3 * (size_t)f[1] + (size_t)d] - ch->xyz[3 * (size_t)f[0] + (size_t)d];
                e2[d] = (double)ch->xyz[3 * (size_t)f[2] + (size_t)d] - ch->xyz[3 * (size_t)f[0] + (size_t)d];
            }
            aw_cross3(e1, e2, n);
            double l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (!(l > 0.0) || !isfinite(l)) continue;
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) m[i][j] += n[i] * n[j] / l;
            used++;
        }
        Arena_restore(scratch,keep);
        if(reader && ves_clock_sec()>=next_progress){
            fprintf(stderr,"[orch] status Global normal frame: %zu/%zu charts\n",c+1,run->n_charts);
            next_progress=ves_clock_sec()+30.0;
        }
    }
    if (!used) return -1;
    double ev = 0.0;
    Eig3_smallest(m, &ev, w->axis);
    int k = 0;
    for (int d = 1; d < 3; d++) if (fabs(w->axis[d]) < fabs(w->axis[k])) k = d;
    double ref[3] = { 0, 0, 0 };
    ref[k] = 1.0;
    aw_cross3(w->axis, ref, w->e1);
    double l = sqrt(w->e1[0] * w->e1[0] + w->e1[1] * w->e1[1] + w->e1[2] * w->e1[2]);
    if (!(l > 0.0)) return -1;
    for (int d = 0; d < 3; d++) w->e1[d] /= l;
    aw_cross3(w->axis, w->e1, w->e2);
    return 0;
}

/* one requested vertex of one chart, and where its lifted (and raw) azimuth goes */
typedef struct AwReq { int32_t chart, vertex; float *lift, *raw; } AwReq;

static int aw_req_order(const void *p, const void *q)
{
    const AwReq *x = p, *y = q;
    if (x->chart != y->chart) return x->chart < y->chart ? -1 : 1;
    return x->vertex < y->vertex ? -1 : x->vertex > y->vertex;
}

/* Lift the normal azimuth of one chart continuously over its mesh (breadth first from each unvisited vertex whose
 * normal is off the axis; near-axis vertices carry their parent's value) and answer its requests. */
static void aw_lift_chart(const AsmWinding *w, const AsmChart *ch, const AwReq *req, size_t nreq, Arena_T scratch)
{
    Arena_Mark mark = Arena_save(scratch);
    size_t nv = ch->nv;
    int ok = nv && ch->faces && ch->nf && ch->xyz && nv <= (size_t)INT32_MAX;
    double *lift = NULL, *eff = NULL;
    uint8_t *good = NULL;
    if (ok) {
        float *nrm = ch->nrm;
        if (!nrm) {
            nrm = ARENA_CALLOC(scratch, 3 * nv, sizeof(float));
            for (size_t t = 0; t < ch->nf; t++) {
                if (!aw_face_ok(ch, t)) continue;
                const int32_t *f = ch->faces + 3 * t;
                double e1[3], e2[3], n[3];
                for (int d = 0; d < 3; d++) {
                    e1[d] = (double)ch->xyz[3 * (size_t)f[1] + (size_t)d] - ch->xyz[3 * (size_t)f[0] + (size_t)d];
                    e2[d] = (double)ch->xyz[3 * (size_t)f[2] + (size_t)d] - ch->xyz[3 * (size_t)f[0] + (size_t)d];
                }
                aw_cross3(e1, e2, n);
                for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) nrm[3 * (size_t)f[k] + (size_t)d] += (float)n[d];
            }
        }
        double *az = ARENA_ALLOC(scratch, nv * sizeof(double));
        good = ARENA_CALLOC(scratch, nv, 1);
        for (size_t v = 0; v < nv; v++) {
            const float *n = nrm + 3 * v;
            double len = sqrt((double)n[0] * n[0] + (double)n[1] * n[1] + (double)n[2] * n[2]);
            double nd = n[0] * w->axis[0] + n[1] * w->axis[1] + n[2] * w->axis[2];
            az[v] = atan2(n[0] * w->e2[0] + n[1] * w->e2[1] + n[2] * w->e2[2], n[0] * w->e1[0] + n[1] * w->e1[1] + n[2] * w->e1[2]);
            good[v] = (uint8_t)(len > 0.0 && isfinite(len) && fabs(nd) <= ASM_WINDING_AXIS_DOT * len);
        }
        size_t *first = ARENA_CALLOC(scratch, nv + 1, sizeof(size_t));
        for (size_t t = 0; t < ch->nf; t++) if (aw_face_ok(ch, t)) for (int k = 0; k < 3; k++) first[(size_t)ch->faces[3 * t + (size_t)k] + 1] += 2;
        for (size_t v = 0; v < nv; v++) first[v + 1] += first[v];
        int32_t *adj = ARENA_ALLOC(scratch, (first[nv] ? first[nv] : 1) * sizeof(int32_t));
        size_t *fill = ARENA_CALLOC(scratch, nv, sizeof(size_t));
        for (size_t t = 0; t < ch->nf; t++) {
            if (!aw_face_ok(ch, t)) continue;
            const int32_t *f = ch->faces + 3 * t;
            for (int k = 0; k < 3; k++) {
                size_t v = (size_t)f[k];
                adj[first[v] + fill[v]++] = f[(k + 1) % 3];
                adj[first[v] + fill[v]++] = f[(k + 2) % 3];
            }
        }
        lift = ARENA_ALLOC(scratch, nv * sizeof(double));
        eff = ARENA_ALLOC(scratch, nv * sizeof(double));
        int32_t *queue = ARENA_ALLOC(scratch, nv * sizeof(int32_t));
        for (size_t v = 0; v < nv; v++) lift[v] = NAN;
        for (size_t s = 0; s < nv; s++) {
            if (!isnan(lift[s]) || !good[s]) continue;
            size_t head = 0, tail = 0;
            lift[s] = az[s]; eff[s] = az[s]; queue[tail++] = (int32_t)s;
            while (head < tail) {
                size_t v = (size_t)queue[head++];
                for (size_t j = first[v]; j < first[v + 1]; j++) {
                    size_t u = (size_t)adj[j];
                    if (!isnan(lift[u])) continue;
                    if (good[u]) { lift[u] = lift[v] + aw_wrap_full(az[u] - eff[v]); eff[u] = az[u]; }
                    else { lift[u] = lift[v]; eff[u] = eff[v]; }
                    queue[tail++] = (int32_t)u;
                }
            }
        }
    }
    for (size_t k = 0; k < nreq; k++) {
        const AwReq *q = req + k;
        int have = ok && q->vertex >= 0 && (size_t)q->vertex < nv && !isnan(lift[q->vertex]);
        *q->lift = have ? (float)lift[q->vertex] : NAN;
        /* A carried value makes the within-chart walk continuous, but is not
         * a measured azimuth at an axial seam endpoint. Two identical pole
         * normals can inherit unrelated values from their chart forests. */
        if (q->raw) *q->raw = have && good[q->vertex] ? (float)eff[q->vertex] : NAN;
    }
    Arena_restore(scratch, mark);
}

#include "asm_layer_winding_cross.inc"
#include "asm_layer_winding_spans.inc"

typedef struct AwHit { int32_t lp, hit, a, va, b, fb; float l0, l1, dmed; int32_t side, order; float distance; } AwHit;

static int aw_hit_order(const void *p, const void *q)
{
    const AwHit *x = p, *y = q;
    if (x->lp != y->lp) return x->lp < y->lp ? -1 : 1;
    return x->hit < y->hit ? -1 : x->hit > y->hit;
}

static int aw_float_order(const void *p, const void *q)
{
    float x = *(const float *)p, y = *(const float *)q;
    return x < y ? -1 : x > y;
}

/* relate's stage2_layer_hits.csv: one row per hit, the pair's d_median on every row */
static int aw_read_hits(Arena_T arena, const char *path, AwHit **out, size_t *n, size_t *bad)
{
    *out = NULL; *n = 0; *bad = 0;
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return 1;
    static const char header[] = "layer_pair,hit,chart_a,vertex_a,chart_b,face_b,l0,l1,distance,side,order,count,d_median";
    char line[512];
    if (!fgets(line, sizeof line, f) || strncmp(line, header, sizeof header - 1) != 0) { fclose(f); return -1; }
    size_t rows = 0;
    while (fgets(line, sizeof line, f)) rows++;
    if (!rows) { fclose(f); return 1; }
    rewind(f);
    if (!fgets(line, sizeof line, f)) { fclose(f); return -1; }
    AwHit *h = ARENA_ALLOC(arena, rows * sizeof(AwHit));
    size_t k = 0;
    while (k < rows && fgets(line, sizeof line, f)) {
        int lp = 0, hit = 0, a = 0, va = 0, b = 0, fb = 0, side = 0, order = 0, count = 0;
        float l0 = 0, l1 = 0, dist = 0, dmed = 0;
        if (sscanf(line, "%d,%d,%d,%d,%d,%d,%f,%f,%f,%d,%d,%d,%f", &lp, &hit, &a, &va, &b, &fb, &l0, &l1, &dist, &side, &order,
                   &count, &dmed) != 13 || lp < 0 || a < 0 || b < 0 || va < 0 || fb < 0) { (*bad)++; continue; }
        AwHit x = { lp, hit, a, va, b, fb, l0, l1, dmed, side, order, dist };
        h[k++] = x;
    }
    fclose(f);
    int sorted = 1;
    for (size_t i = 1; i < k && sorted; i++) sorted = aw_hit_order(h + i - 1, h + i) <= 0;
    if (!sorted) qsort(h, k, sizeof *h, aw_hit_order);
    *out = h; *n = k;
    return 0;
}

#include "asm_layer_winding_folds.inc"
#include "asm_layer_winding_fold_band.inc"
#include "asm_layer_winding_barrier.inc"

typedef struct AwPairRead {size_t pair;int32_t b,va,fb;float l0,l1;int via;} AwPairRead;
static int aw_pair_read_order(const void *a,const void *b)
{
    const AwPairRead *x=a,*y=b;
    if(x->b!=y->b)return x->b<y->b?-1:1;
    return x->pair<y->pair?-1:x->pair>y->pair;
}

int AsmWinding_build_reader(Arena_T arena, const AsmRun *run, const char *hits_csv, AsmWinding *w, AsmWindingStats *st,
                            AsmWindingChartReader reader,void *context)
{
    if (!arena || !run || !w || !st) return -1;
    memset(w, 0, sizeof *w);
    memset(st, 0, sizeof *st);
    double started = ves_clock_sec();
    Arena_T scratch = Arena_new();
    AwHit *hit = NULL;
    size_t nhit = 0, bad = 0;
    int rc = aw_read_hits(scratch, hits_csv, &hit, &nhit, &bad);
    st->hits = nhit; st->hits_bad = bad;
    if (rc) { Arena_dispose(&scratch); return rc; }
    if (aw_axis(run, w,reader,context,scratch)) { Arena_dispose(&scratch); return -1; }
    size_t nc = run->n_charts, nr = run->n_rels;
    w->n_charts = nc; w->n_rels = nr;
    /* the layer pairs: one per run of rows, at the middle hit */
    size_t np = 0;
    for (size_t i = 0; i < nhit; i++) np += (size_t)(i == 0 || hit[i].lp != hit[i - 1].lp);
    if(np>SIZE_MAX/3 || nr>(SIZE_MAX-3*np)/2){Arena_dispose(&scratch);return -1;}
    size_t nfirst=0;const AwHit **first_hit=aw_fold_first_hits(scratch,hit,nhit,&nfirst);
    w->pair = ARENA_CALLOC(arena, np ? np : 1, sizeof(AsmWindingPair));
    int32_t *pva = ARENA_ALLOC(scratch, (np ? np : 1) * sizeof(int32_t)), *pvb = ARENA_ALLOC(scratch, (np ? np : 1) * sizeof(int32_t));
    int32_t *pvv=ARENA_ALLOC(scratch,(np?np:1)*sizeof *pvv);
    AwPairRead *reads=reader?ARENA_ALLOC(scratch,(np?2*np:1)*sizeof *reads):NULL;size_t nreads=0;
    size_t p = 0;
    for (size_t i = 0; i < nhit;) {
        size_t j = i;
        while (j < nhit && hit[j].lp == hit[i].lp) j++;
        const AwHit *m = hit + i + (j - i) / 2;
        AsmWindingPair *P = w->pair + p;
        P->a = m->a; P->b = m->b; P->d_median = m->dmed; P->lift_a = P->lift_b = NAN;
        P->via=-1;P->lift_via=NAN;pvv[p]=-1;
        pva[p] = -1; pvb[p] = -1;
        if ((size_t)m->a < nc && (size_t)m->b < nc && m->a != m->b) {
            const AsmChart *A = run->charts + m->a, *B = run->charts + m->b;
            if(reader && (size_t)m->va<A->nv && (size_t)m->fb<B->nf){
                reads[nreads++]=(AwPairRead){p,m->b,m->va,m->fb,m->l0,m->l1,0};
            }
            else if (!reader && (size_t)m->va < A->nv && (size_t)m->fb < B->nf && B->faces && aw_face_ok(B, (size_t)m->fb)) {
                double bw[3] = { m->l0, m->l1, 1.0 - m->l0 - m->l1 };
                int k = 0;
                for (int d = 1; d < 3; d++) if (bw[d] > bw[k]) k = d;
                pva[p] = m->va;
                pvb[p] = B->faces[3 * (size_t)m->fb + (size_t)k];
            }
            const AwHit *via=aw_fold_first_hit(first_hit,nfirst,m);
            if(via && (size_t)m->va<A->nv && (size_t)via->b<nc){
                const AsmChart *V=run->charts+via->b;
                if((size_t)via->fb<V->nf){
                    P->via=via->b;
                    if(reader)reads[nreads++]=(AwPairRead){p,via->b,m->va,via->fb,via->l0,via->l1,1};
                    else pvv[p]=aw_fold_hit_vertex(V,via->fb,via->l0,via->l1);
                }
            }
        }
        p++;
        i = j;
    }
    if(nreads){
        double next_progress=ves_clock_sec()+30.0;
        fprintf(stderr,"[orch] stage winding_hits: Locating %zu measured layer witnesses\n",nreads);
        qsort(reads,nreads,sizeof *reads,aw_pair_read_order);
        for(size_t i=0;i<nreads;){
            Arena_Mark keep=Arena_save(scratch);AsmChart ch;
            if(reader(context,(size_t)reads[i].b,scratch,&ch)){Arena_dispose(&scratch);return -1;}
            size_t j=i;while(j<nreads && reads[j].b==reads[i].b){
                const AwPairRead *q=reads+j;
                if((size_t)q->fb<ch.nf && ch.faces && aw_face_ok(&ch,(size_t)q->fb)){
                    double bw[3]={q->l0,q->l1,1.0-q->l0-q->l1};int k=0;
                    for(int d=1;d<3;d++)if(bw[d]>bw[k])k=d;
                    if(q->via)pvv[q->pair]=aw_fold_hit_vertex(&ch,q->fb,q->l0,q->l1);
                    else{pva[q->pair]=q->va;pvb[q->pair]=ch.faces[3*(size_t)q->fb+(size_t)k];}
                }
                j++;
            }
            Arena_restore(scratch,keep);i=j;
            if(ves_clock_sec()>=next_progress){
                fprintf(stderr,"[orch] status Layer witnesses: %zu/%zu located\n",i,nreads);
                next_progress=ves_clock_sec()+30.0;
            }
        }
    }
    w->n_pairs = np;
    st->pairs = np;
    /* requests: each relation's middle witness on both charts, each pair's hit on both charts */
    w->cross = ARENA_CALLOC(arena, nr ? nr : 1, sizeof(AsmWindingCross));
    float *raw = ARENA_ALLOC(scratch, (2 * nr ? 2 * nr : 1) * sizeof(float));
    size_t cap = 2 * nr + 3 * np, nq = 0;
    AwReq *req = ARENA_ALLOC(scratch, (cap ? cap : 1) * sizeof(AwReq));
    for (size_t r = 0; r < nr; r++) {
        const AsmRelation *R = run->rels + r;
        AsmWindingCross *C = w->cross + r;
        C->lift_a = C->lift_b = C->cross = NAN;
        raw[2 * r] = raw[2 * r + 1] = NAN;
        if (R->a < 0 || R->b < 0 || (size_t)R->a >= nc || (size_t)R->b >= nc || R->a == R->b) continue;
        if (R->corr_first < 0 || R->corr_count <= 0 || (size_t)R->corr_first + (size_t)R->corr_count > run->n_corr) continue;
        const AsmCorr *m = run->corr + R->corr_first + R->corr_count / 2;
        AwReq qa = { R->a, m->va, &C->lift_a, raw + 2 * r }, qb = { R->b, m->vb, &C->lift_b, raw + 2 * r + 1 };
        req[nq++] = qa; req[nq++] = qb;
    }
    for (size_t k = 0; k < np; k++) {
        if (pva[k] < 0 || pvb[k] < 0) continue;
        AwReq qa = { w->pair[k].a, pva[k], &w->pair[k].lift_a, NULL }, qb = { w->pair[k].b, pvb[k], &w->pair[k].lift_b, NULL };
        req[nq++] = qa; req[nq++] = qb;
        if(pvv[k]>=0){AwReq qv={w->pair[k].via,pvv[k],&w->pair[k].lift_via,NULL};req[nq++]=qv;}
    }
    qsort(req, nq, sizeof *req, aw_req_order);
    size_t *rf = ARENA_CALLOC(scratch, nc + 1, sizeof(size_t));
    for (size_t k = 0; k < nq; k++) rf[(size_t)req[k].chart + 1]++;
    for (size_t c = 0; c < nc; c++) rf[c + 1] += rf[c];
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
    if (threads < 1) threads = 1;
#endif
    Arena_T *work = calloc((size_t)threads, sizeof *work);
    if (!work) { Arena_dispose(&scratch); return -1; }
    for (int t = 0; t < threads; t++) work[t] = Arena_new();
    long n_int = (long)nc, ci = 0;int read_errors=0;
    double next_lift_progress=ves_clock_sec()+30.0;
    if(reader)fprintf(stderr,"[orch] stage winding_lifts: Following source normals through %zu charts\n",nc);
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads) reduction(+:read_errors)
    for (ci = 0; ci < n_int; ci++) {
        int t = 0;
#ifdef _OPENMP
        t = omp_get_thread_num();
#endif
        size_t c = (size_t)ci;
        if (rf[c + 1] > rf[c]){
            Arena_Mark keep=Arena_save(work[t]);AsmChart loaded;const AsmChart *ch=run->charts+c;
            if(reader){if(reader(context,c,work[t],&loaded)){read_errors++;Arena_restore(work[t],keep);continue;}ch=&loaded;}
            aw_lift_chart(w,ch,req+rf[c],rf[c+1]-rf[c],work[t]);Arena_restore(work[t],keep);
        }
        if(reader && threads==1 && ves_clock_sec()>=next_lift_progress){
            fprintf(stderr,"[orch] status Source normal lifts: %zu/%zu charts\n",c+1,nc);
            next_lift_progress=ves_clock_sec()+30.0;
        }
    }
    for (int t = 0; t < threads; t++) Arena_dispose(&work[t]);
    free(work);
    if(read_errors){Arena_dispose(&scratch);return -1;}
    for (size_t c = 0; c < nc; c++) st->charts_lifted += (size_t)(rf[c + 1] > rf[c]);
    for (size_t r = 0; r < nr; r++) {
        AsmWindingCross *C = w->cross + r;
        if (isnan(C->lift_a) || isnan(C->lift_b) || isnan(raw[2 * r]) || isnan(raw[2 * r + 1])) continue;
        C->cross = (float)aw_wrap_half((double)raw[2 * r + 1] - raw[2 * r]);
        C->valid = 1;
    }
    if(aw_recover_crosses(run,w,reader,context,scratch)){Arena_dispose(&scratch);return -1;}
    for(size_t r=0;r<nr;r++)st->rels_valid+=(size_t)(w->cross[r].valid!=0);
    /* per chart: the pairs touching it, and the local pitch (median d_median of those pairs) */
    w->pair_first = ARENA_CALLOC(arena, nc + 1, sizeof(size_t));
    w->pair_list = ARENA_ALLOC(arena, (2 * np ? 2 * np : 1) * sizeof(size_t));
    for (size_t k = 0; k < np; k++) {
        AsmWindingPair *P = w->pair + k;
        P->valid = (uint8_t)(!isnan(P->lift_a) && !isnan(P->lift_b) && P->d_median > 0.0f);
        P->via_valid=(uint8_t)(P->valid && P->via>=0 && isfinite(P->lift_via));
        if(!P->via_valid){P->via=-1;P->lift_via=NAN;}
        st->fold_witnesses+=P->via_valid;
        if (!P->valid) continue;
        w->pair_first[(size_t)P->a + 1]++;
        w->pair_first[(size_t)P->b + 1]++;
        st->pairs_valid++;
    }
    for (size_t c = 0; c < nc; c++) w->pair_first[c + 1] += w->pair_first[c];
    size_t *pf = ARENA_CALLOC(scratch, nc ? nc : 1, sizeof(size_t));
    for (size_t k = 0; k < np; k++) {
        const AsmWindingPair *P = w->pair + k;
        if (!P->valid) continue;
        w->pair_list[w->pair_first[P->a] + pf[P->a]++] = k;
        w->pair_list[w->pair_first[P->b] + pf[P->b]++] = k;
    }
    float *local = ARENA_CALLOC(scratch, nc ? nc : 1, sizeof(float));
    float *tmp = ARENA_ALLOC(scratch, (2 * np ? 2 * np : 1) * sizeof(float));
    for (size_t c = 0; c < nc; c++) {
        size_t n = w->pair_first[c + 1] - w->pair_first[c];
        if (!n) continue;
        for (size_t j = 0; j < n; j++) tmp[j] = w->pair[w->pair_list[w->pair_first[c] + j]].d_median;
        qsort(tmp, n, sizeof *tmp, aw_float_order);
        local[c] = tmp[n / 2];
    }
    for (size_t k = 0; k < np; k++) {
        AsmWindingPair *P = w->pair + k;
        if (!P->valid) continue;
        /* the larger of the two charts' local pitches: a chart whose only neighbour is a duplicated surface would
         * otherwise measure its own pitch at that duplicate's spacing and pass it as a wall */
        float pitch = fmaxf(local[P->a], local[P->b]);
        P->wall = (uint8_t)(P->d_median >= ASM_WINDING_WALL_PITCH * pitch);
        st->pairs_wall += P->wall;
    }
    st->seconds = ves_clock_sec() - started;
    Arena_dispose(&scratch);
    return 0;
}

int AsmWinding_build(Arena_T arena,const AsmRun *run,const char *hits_csv,AsmWinding *w,AsmWindingStats *st)
{return AsmWinding_build_reader(arena,run,hits_csv,w,st,NULL,NULL);}

#include "asm_layer_winding_subset.inc"
#include "asm_layer_winding_consensus.inc"

static int aw_union(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                    const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                    AsmWindingVerdict *v, FILE *trace, int32_t *fused_out, size_t fused_cap, int duplicates,
                    size_t *n_out,int consensus,const AsmWindingChartSpan *spans);
static int aw_union_pos(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                        const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                        AsmWindingVerdict *v, FILE *trace, int32_t *fused_out, size_t fused_cap, int duplicates,
                        size_t *n_out,int consensus,const AsmWindingChartSpan *spans,size_t *pos_keep);

/* one interface relation's alignment of the core component cx to the anchor component cy */
typedef struct AwAlign { size_t cx, cy; double g, weight; } AwAlign;

static int aw_align_order(const void *p, const void *q)
{
    const AwAlign *x = p, *y = q;
    if (x->cx != y->cx) return x->cx < y->cx ? -1 : 1;
    if (x->cy != y->cy) return x->cy < y->cy ? -1 : 1;
    return x->g < y->g ? -1 : x->g > y->g;
}

int AsmWinding_union(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                     const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                     AsmWindingVerdict *v)
{
    return aw_union(w, run, scratch, chart, n_chart, owner, side_a, side_b, rel_first, rel_list, v, NULL, NULL, 0, 0, NULL,0,NULL);
}

int AsmWinding_union_pos(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                         const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                         size_t *pos, AsmWindingVerdict *v)
{
    if (!pos) return -1;
    return aw_union_pos(w, run, scratch, chart, n_chart, owner, side_a, side_b, rel_first, rel_list, v, NULL, NULL, 0, 0, NULL,0,NULL,pos);
}

int AsmWinding_union_consensus(const AsmWinding *w,const AsmRun *run,Arena_T scratch,const size_t *chart,size_t n_chart,
    const size_t *owner,size_t side_a,size_t side_b,const size_t *rel_first,const size_t *rel_list,AsmWindingVerdict *v)
{
    return aw_union(w,run,scratch,chart,n_chart,owner,side_a,side_b,rel_first,rel_list,v,NULL,NULL,0,0,NULL,1,NULL);
}

int AsmWinding_union_fold_band(const AsmWinding *w,const AsmRun *run,Arena_T scratch,const size_t *chart,size_t n_chart,
    const size_t *owner,size_t side_a,size_t side_b,const size_t *rel_first,const size_t *rel_list,AsmWindingVerdict *v,int consensus)
{
    return aw_union(w,run,scratch,chart,n_chart,owner,side_a,side_b,rel_first,rel_list,v,NULL,NULL,0,0,NULL,2+(consensus!=0),NULL);
}

int AsmWinding_union_barrier(const AsmWinding *w,const AsmRun *run,Arena_T scratch,const size_t *chart,size_t n_chart,
    const size_t *owner,size_t side_a,size_t side_b,const size_t *rel_first,const size_t *rel_list,AsmWindingVerdict *v,int consensus)
{
    return aw_union(w,run,scratch,chart,n_chart,owner,side_a,side_b,rel_first,rel_list,v,NULL,NULL,0,0,NULL,4+(consensus!=0),NULL);
}

int AsmWinding_union_chart_barrier(const AsmWinding *w,const AsmRun *run,Arena_T scratch,const size_t *chart,size_t n_chart,
    const size_t *owner,size_t side_a,size_t side_b,const size_t *rel_first,const size_t *rel_list,
    const AsmWindingChartSpan *spans,AsmWindingVerdict *v)
{
    if(!spans)return -1;
    return aw_union(w,run,scratch,chart,n_chart,owner,side_a,side_b,rel_first,rel_list,v,NULL,NULL,0,0,NULL,9,spans);
}

int AsmWinding_union_trace(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                           const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                           AsmWindingVerdict *v, FILE *trace)
{
    return aw_union(w, run, scratch, chart, n_chart, owner, side_a, side_b, rel_first, rel_list, v, trace, NULL, 0, 0, NULL, 0, NULL);
}

int AsmWinding_union_fused_pos(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                               const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                               size_t *pos, AsmWindingVerdict *v, int32_t *fused_out, size_t fused_cap, size_t *n_out)
{
    if (!pos) return -1;
    return aw_union_pos(w, run, scratch, chart, n_chart, owner, side_a, side_b, rel_first, rel_list, v, NULL, fused_out, fused_cap,
                        0, n_out, 0, NULL, pos);
}

int AsmWinding_union_fused(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                           const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                           AsmWindingVerdict *v, int32_t *fused_out, size_t fused_cap, int duplicates, size_t *n_out)
{
    return aw_union(w, run, scratch, chart, n_chart, owner, side_a, side_b, rel_first, rel_list, v, NULL, fused_out, fused_cap,
                    duplicates, n_out,0,NULL);
}

/* side_a == side_b judges every pair inside one piece once; `trace` gets one row per judged pair */
static int aw_union(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                    const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                    AsmWindingVerdict *v, FILE *trace, int32_t *fused_out, size_t fused_cap, int duplicates,
                    size_t *n_out,int consensus,const AsmWindingChartSpan *spans)
{
    return aw_union_pos(w, run, scratch, chart, n_chart, owner, side_a, side_b, rel_first, rel_list, v, trace, fused_out, fused_cap,
                        duplicates, n_out, consensus, spans, NULL);
}

/* pos_keep: NULL, or the caller's chart-position scratch [run->n_charts], SIZE_MAX at every chart on entry and again on
 * return (only this call's charts are written).  A caller judging many small unions -- the layer assembly's grouping
 * certifies ~6e4 stacked unions over a 32^3 box's 8e5 charts -- then pays for each union, not for the whole run
 * (2026-10-27, vesuvius-c-22). */
static int aw_union_pos(const AsmWinding *w, const AsmRun *run, Arena_T scratch, const size_t *chart, size_t n_chart,
                        const size_t *owner, size_t side_a, size_t side_b, const size_t *rel_first, const size_t *rel_list,
                        AsmWindingVerdict *v, FILE *trace, int32_t *fused_out, size_t fused_cap, int duplicates,
                        size_t *n_out,int consensus,const AsmWindingChartSpan *spans,size_t *pos_keep)
{
    size_t nout = 0;
    if (n_out) *n_out = 0;
    if (!w || !run || !scratch || !owner || !rel_first || !rel_list || !v || (n_chart && !chart)) return -1;
    memset(v, 0, sizeof *v);
    v->fused_a = v->fused_b = -1;
    if (!n_chart || !w->n_pairs) return 0;
    Arena_Mark mark = Arena_save(scratch);
    size_t nc = run->n_charts;
    size_t *pos = pos_keep;
    if (!pos) { pos = ARENA_ALLOC(scratch, nc * sizeof(size_t)); for (size_t c = 0; c < nc; c++) pos[c] = SIZE_MAX; }
    for (size_t k = 0; k < n_chart; k++) if (chart[k] < nc) pos[chart[k]] = k;
    /* each side's own forest first (relations within one side: what each root already certified), so a loop the
     * merge closes shows up as two interface relations that disagree, never inside a side */
    double *off = ARENA_ALLOC(scratch, n_chart * sizeof(double));
    size_t *comp = ARENA_ALLOC(scratch, n_chart * sizeof(size_t)), *queue = ARENA_ALLOC(scratch, n_chart * sizeof(size_t));
    for (size_t k = 0; k < n_chart; k++) { off[k] = NAN; comp[k] = SIZE_MAX; }
    size_t ncomp = 0;
    for (size_t s = 0; s < n_chart; s++) {
        if (comp[s] != SIZE_MAX || chart[s] >= nc) continue;
        size_t head = 0, tail = 0;
        off[s] = 0.0; comp[s] = ncomp; queue[tail++] = s;
        while (head < tail) {
            size_t k = queue[head++], c = chart[k];
            for (size_t j = rel_first[c]; j < rel_first[c + 1]; j++) {
                size_t r = rel_list[j];
                if (r >= w->n_rels || r >= run->n_rels || !w->cross[r].valid) continue;
                const AsmRelation *R = run->rels + r;
                size_t o = (size_t)R->a == c ? (size_t)R->b : (size_t)R->a;
                if (o >= nc || owner[o] != owner[c] || pos[o] == SIZE_MAX) continue;
                const AsmWindingCross *C = w->cross + r;
                size_t q = pos[o];
                if (comp[q] != SIZE_MAX) continue;
                off[q] = (size_t)R->a == c ? off[k] + C->lift_a + C->cross - C->lift_b : off[k] + C->lift_b - C->cross - C->lift_a;
                comp[q] = ncomp; queue[tail++] = q;
            }
        }
        ncomp++;
    }
    /* the interface relations align the forests (a weighted union-find over components: a chart's offset in the
     * union is off[] plus its component's potential). An interface often holds a seam that crosses a wrap, which the
     * solve then fails, ejects or releases; aligning on it would read every honest pair across the merge as stacked
     * (measured 2026-10-06 on the dragon band: the first relation's alignment refused merges whose 390 split pairs
     * all lay a turn apart in the certified layout). So each component pair is aligned by the weighted majority of
     * its interface relations: the half-turn window holding the most seam length. The others are counted as
     * wrap-crossing seams (cycles) and left to the seam and contact certificates. */
    size_t ni = 0;
    for (size_t k = 0; k < n_chart; k++) {
        size_t c = chart[k];
        if (c >= nc || owner[c] != side_b || comp[k] == SIZE_MAX) continue;
        for (size_t j = rel_first[c]; j < rel_first[c + 1]; j++) ni++;
    }
    AwAlign *al = ARENA_ALLOC(scratch, (ni ? ni : 1) * sizeof(AwAlign));
    size_t na = 0;
    for (size_t k = 0; k < n_chart; k++) {
        size_t c = chart[k];
        if (c >= nc || owner[c] != side_b || comp[k] == SIZE_MAX) continue;
        for (size_t j = rel_first[c]; j < rel_first[c + 1]; j++) {
            size_t r = rel_list[j];
            if (r >= w->n_rels || r >= run->n_rels || !w->cross[r].valid) continue;
            const AsmRelation *R = run->rels + r;
            size_t o = (size_t)R->a == c ? (size_t)R->b : (size_t)R->a;
            if (o >= nc || owner[o] != side_a || pos[o] == SIZE_MAX || comp[pos[o]] == SIZE_MAX) continue;
            if (side_a == side_b) continue;
            const AsmWindingCross *C = w->cross + r;
            size_t q = pos[o];
            double want = (size_t)R->a == c ? off[q] + C->lift_b - C->cross - C->lift_a : off[q] + C->lift_a + C->cross - C->lift_b;
            AwAlign x = { comp[k], comp[q], want - off[k], R->seam_len > 0.0 ? R->seam_len : 1.0 };
            al[na++] = x;            /* g: wanted potential(comp of c) - potential(comp of o) */
        }
    }
    qsort(al, na, sizeof *al, aw_align_order);
    size_t *up = ARENA_ALLOC(scratch, (ncomp ? ncomp : 1) * sizeof(size_t));
    double *pot = ARENA_ALLOC(scratch, (ncomp ? ncomp : 1) * sizeof(double));
    for (size_t i = 0; i < ncomp; i++) { up[i] = i; pot[i] = 0.0; }
    for (size_t i = 0; i < na;) {
        size_t j = i;
        while (j < na && al[j].cx == al[i].cx && al[j].cy == al[i].cy) j++;
        /* the half-turn window over the sorted g of this component pair holding the most seam length */
        size_t best_lo = i, best_hi = i + 1, lo = i;
        double mass = 0.0, best = -1.0;
        for (size_t hi = i; hi < j; hi++) {
            mass += al[hi].weight;
            while (al[hi].g - al[lo].g > 0.5 * AW_PI) { mass -= al[lo].weight; lo++; }
            if (mass > best) { best = mass; best_lo = lo; best_hi = hi + 1; }
        }
        double g = 0.0, gw = 0.0;
        for (size_t t = best_lo; t < best_hi; t++) { g += al[t].g * al[t].weight; gw += al[t].weight; }
        g /= gw;
        v->cycles += (j - i) - (best_hi - best_lo);
        size_t x = al[i].cx, y = al[i].cy;
        double px = 0.0, py = 0.0;
        while (up[x] != x) { px += pot[x]; x = up[x]; }
        while (up[y] != y) { py += pot[y]; y = up[y]; }
        if (x != y) { up[x] = y; pot[x] = g - px + py; }
        else if (fabs((px - py) - g) > AW_PI) v->cycles++;
        i = j;
    }
    /* Quantized consensus support can drop an edge that the legacy forest
     * used, so it may need as many components as there are supplied charts. */
    size_t frame_capacity=(consensus&1)?n_chart:ncomp;
    double *gp = ARENA_ALLOC(scratch, (frame_capacity ? frame_capacity : 1) * sizeof(double));
    size_t *root = ARENA_ALLOC(scratch, (frame_capacity ? frame_capacity : 1) * sizeof(size_t));
    uint8_t *fold_seen=NULL;
    for (size_t i = 0; i < ncomp; i++) {
        size_t x = i;
        double p = 0.0;
        while (up[x] != x) { p += pot[x]; x = up[x]; }
        gp[i] = p; root[i] = x;
    }
    if((consensus&1) && aw_consensus_frame(w,run,scratch,chart,n_chart,pos,rel_first,rel_list,off,comp,gp,root,frame_capacity,&v->cycles)){
        if (pos_keep) for (size_t k = 0; k < n_chart; k++) if (chart[k] < nc) pos_keep[chart[k]] = SIZE_MAX;
        Arena_restore(scratch,mark);return -1;
    }
    for (size_t k = 0; k < n_chart; k++) {
        size_t c = chart[k];
        if (c >= nc || owner[c] != side_b || c >= w->n_charts) continue;
        for (size_t j = w->pair_first[c]; j < w->pair_first[c + 1]; j++) {
            const AsmWindingPair *P = w->pair + w->pair_list[j];
            size_t o = (size_t)P->a == c ? (size_t)P->b : (size_t)P->a;
            if (o >= nc || owner[o] != side_a || pos[o] == SIZE_MAX) continue;
            if (side_a == side_b && c != (size_t)P->a) continue;
            size_t ka = pos[P->a], kb = pos[P->b];
            if (comp[ka] == SIZE_MAX || comp[kb] == SIZE_MAX || root[comp[ka]] != root[comp[kb]]) { v->unreached++; continue; }
            double turn = (off[kb] + gp[comp[kb]] + P->lift_b) - (off[ka] + gp[comp[ka]] + P->lift_a), at = fabs(turn);
            int cancelled=at<ASM_WINDING_FUSED_RAD && ((consensus&8)?
                aw_chart_barrier_certified(w,run,P,scratch,chart,n_chart,pos,off,comp,gp,root,rel_first,rel_list,queue,&fold_seen,spans):(consensus&4)?
                aw_fold_barrier_certified(w,run,P,scratch,chart,n_chart,pos,off,comp,gp,root,rel_first,rel_list,queue,&fold_seen):(consensus&2)?
                aw_fold_band_certified(w,run,P,scratch,chart,n_chart,pos,off,comp,gp,root,rel_first,rel_list,queue,&fold_seen):
                aw_fold_certified(w,run,P,scratch,chart,n_chart,pos,off,comp,gp,root,rel_first,rel_list,queue,&fold_seen));
            if (trace) fprintf(trace, "%zu,%d,%d,%zu,%.1f,%d,%.4f,%d,%d\n", w->pair_list[j], P->a, P->b, side_b, P->d_median, P->wall, turn,cancelled,P->via_valid?P->via:-1);
            v->tested++;
            if (at < ASM_WINDING_FUSED_RAD) {
                if(cancelled){
                    v->folds++;v->cancelled_folds++;continue;
                }
                if (P->wall) {
                    if (!v->fused) { v->fused_a = P->a; v->fused_b = P->b; v->fused_turn = turn; }
                    if (fused_out && nout < fused_cap) { fused_out[2 * nout] = P->a; fused_out[2 * nout + 1] = P->b; nout++; }
                    v->fused++;
                }
                else {
                    v->double_surface++;
                    if (duplicates && fused_out && nout < fused_cap) { fused_out[2 * nout] = P->a; fused_out[2 * nout + 1] = P->b; nout++; }
                }
            }
            else if (at < 3.0 * ASM_WINDING_FUSED_RAD) v->folds++;
            else v->turns++;
        }
    }
    if (n_out) *n_out = nout;
    if (pos_keep) for (size_t k = 0; k < n_chart; k++) if (chart[k] < nc) pos_keep[chart[k]] = SIZE_MAX;
    Arena_restore(scratch, mark);
    return 0;
}

/* ---- audit of a finished run ------------------------------------------------------------------------------ */

typedef struct AwPieceChart { size_t piece, chart; } AwPieceChart;

static int aw_piece_chart_order(const void *p, const void *q)
{
    const AwPieceChart *x = p, *y = q;
    if (x->piece != y->piece) return x->piece < y->piece ? -1 : 1;
    return x->chart < y->chart ? -1 : x->chart > y->chart;
}

/* field `want` (0-based) of a CSV line as a long; 0 when absent */
static int aw_field(const char *line, int want, long *out)
{
    const char *p = line;
    for (int k = 0; k < want; k++) {
        p = strchr(p, ',');
        if (!p) return 0;
        p++;
    }
    char *end = NULL;
    long x = strtol(p, &end, 10);
    if (end == p) return 0;
    *out = x;
    return 1;
}

int AsmWinding_audit(const char *inventory_asr, const char *run_dir, const char *out_csv)
{
    if (!inventory_asr || !run_dir || !out_csv) return -1;
    Arena_T arena = Arena_new();
    AsmRun run;
    memset(&run, 0, sizeof run);
    run.arena = arena;
    int rc = -1;
    FILE *in = NULL, *out = NULL;
    char path[2048], line[1024];
    if (AsmStore_read_run(inventory_asr, &run)) goto done;
    size_t n = strlen(inventory_asr);
    if (n + 32 >= sizeof path) goto done;
    memcpy(path, inventory_asr, n + 1);
    char *cut = NULL;
    for (char *p = path; *p; p++) if (*p == '/' || *p == '\\') cut = p;
    if (cut) cut[1] = 0; else path[0] = 0;
    strcat(path, "stage2_layer_hits.csv");
    AsmWinding w;
    AsmWindingStats st;
    if (AsmWinding_build(arena, &run, path, &w, &st)) goto done;
    fprintf(stderr, "[winding audit] %zu layer pairs (%zu walls), %zu of %zu relations carry a crossing, axis (z,y,x) %.3f %.3f %.3f\n",
            st.pairs_valid, st.pairs_wall, st.rels_valid, run.n_rels, w.axis[0], w.axis[1], w.axis[2]);
    size_t nc = run.n_charts, nr = run.n_rels;
    size_t *owner = ARENA_ALLOC(arena, (nc ? nc : 1) * sizeof(size_t));
    for (size_t c = 0; c < nc; c++) owner[c] = SIZE_MAX;
    snprintf(path, sizeof path, "%s/region_pack.csv", run_dir);
    if (!(in = fopen(path, "rb"))) goto done;
    if (!fgets(line, sizeof line, in)) goto done;
    while (fgets(line, sizeof line, in)) {
        long c = -1, p = -1;
        if (aw_field(line, 0, &c) && aw_field(line, 1, &p) && c >= 0 && (size_t)c < nc && p >= 0) owner[c] = (size_t)p;
    }
    fclose(in); in = NULL;
    uint8_t *use = ARENA_CALLOC(arena, nr ? nr : 1, 1);
    snprintf(path, sizeof path, "%s/stage7_seams.csv", run_dir);
    if (!(in = fopen(path, "rb"))) goto done;
    if (!fgets(line, sizeof line, in)) goto done;
    while (fgets(line, sizeof line, in)) {
        long r = -1, a = -1, b = -1, pass = 0;
        if (!aw_field(line, 0, &r) || !aw_field(line, 1, &a) || !aw_field(line, 2, &b) || !aw_field(line, 12, &pass)) continue;
        if (pass != 1 || r < 0 || (size_t)r >= nr || run.rels[r].a != a || run.rels[r].b != b) continue;
        if ((size_t)a >= nc || (size_t)b >= nc || owner[a] == SIZE_MAX || owner[a] != owner[b]) continue;
        use[r] = 1;
    }
    fclose(in); in = NULL;
    size_t *rf = ARENA_CALLOC(arena, nc + 1, sizeof(size_t));
    for (size_t r = 0; r < nr; r++) if (use[r]) { rf[(size_t)run.rels[r].a + 1]++; rf[(size_t)run.rels[r].b + 1]++; }
    for (size_t c = 0; c < nc; c++) rf[c + 1] += rf[c];
    size_t *rl = ARENA_ALLOC(arena, (rf[nc] ? rf[nc] : 1) * sizeof(size_t)), *fill = ARENA_CALLOC(arena, nc ? nc : 1, sizeof(size_t));
    for (size_t r = 0; r < nr; r++) if (use[r]) {
        size_t a = (size_t)run.rels[r].a, b = (size_t)run.rels[r].b;
        rl[rf[a] + fill[a]++] = r;
        rl[rf[b] + fill[b]++] = r;
    }
    /* the charts of each piece, contiguous */
    AwPieceChart *pc = ARENA_ALLOC(arena, (nc ? nc : 1) * sizeof(AwPieceChart));
    size_t m = 0;
    for (size_t c = 0; c < nc; c++) if (owner[c] != SIZE_MAX) { pc[m].piece = owner[c]; pc[m].chart = c; m++; }
    qsort(pc, m, sizeof *pc, aw_piece_chart_order);
    size_t *order = ARENA_ALLOC(arena, (m ? m : 1) * sizeof(size_t));
    for (size_t i = 0; i < m; i++) order[i] = pc[i].chart;
    if (!(out = fopen(out_csv, "wb"))) goto done;
    fprintf(out, "pair,a,b,piece,d_median,wall,turn,cancelled_fold,via\n");
    Arena_T scratch = Arena_new();
    AsmWindingVerdict total;
    memset(&total, 0, sizeof total);
    for (size_t i = 0; i < m;) {
        size_t j = i;
        while (j < m && owner[order[j]] == owner[order[i]]) j++;
        if (j - i >= 2) {
            AsmWindingVerdict v;
            memset(&v, 0, sizeof v);
            if (!aw_union(&w, &run, scratch, order + i, j - i, owner, owner[order[i]], owner[order[i]], rf, rl, &v, out, NULL, 0, 0, NULL,0,NULL)) {
                total.tested += v.tested; total.fused += v.fused; total.double_surface += v.double_surface;
                total.folds += v.folds; total.turns += v.turns; total.unreached += v.unreached;
                total.cancelled_folds+=v.cancelled_folds;
            }
        }
        i = j;
    }
    Arena_dispose(&scratch);
    fprintf(stderr, "[winding audit] in-piece pairs judged %zu: fused walls %zu, duplicated surfaces %zu, folds %zu, turns %zu; %zu unreached\n",
            total.tested, total.fused, total.double_surface, total.folds, total.turns, total.unreached);
    rc = fclose(out) ? -1 : 0;
    out = NULL;
done:
    if (in) fclose(in);
    if (out) fclose(out);
    Arena_dispose(&arena);
    return rc;
}

/* ---- selftest -------------------------------------------------------------------------------------------- */

/* A chart on a spiral r(theta) = r0 + pitch theta / 2 pi, or on a circle of radius r0 about (y0, x0) when pitch is 0:
 * angles th0..th1 in na columns, z 0..20 in 3 rows; radial normals (sign +-1); xyz in (z, y, x). */
static void aw_test_chart(Arena_T a, AsmChart *ch, int id, double th0, double th1, double r0, double pitch, double y0,
                          double x0, double sign)
{
    const int na = 5, nz = 3;
    memset(ch, 0, sizeof *ch);
    ch->id = id;
    ch->nv = (size_t)(na * nz);
    ch->nf = (size_t)(2 * (na - 1) * (nz - 1));
    ch->xyz = ARENA_ALLOC(a, 3 * ch->nv * sizeof(float));
    ch->nrm = ARENA_ALLOC(a, 3 * ch->nv * sizeof(float));
    ch->faces = ARENA_ALLOC(a, 3 * ch->nf * sizeof(int32_t));
    for (int j = 0; j < nz; j++) for (int i = 0; i < na; i++) {
        size_t v = (size_t)(j * na + i);
        double th = th0 + (th1 - th0) * i / (na - 1), r = r0 + pitch * th / (2.0 * AW_PI);
        ch->xyz[3 * v] = (float)(10.0 * j);
        ch->xyz[3 * v + 1] = (float)(y0 + r * sin(th));
        ch->xyz[3 * v + 2] = (float)(x0 + r * cos(th));
        ch->nrm[3 * v] = 0.0f;
        ch->nrm[3 * v + 1] = (float)(sign * sin(th));
        ch->nrm[3 * v + 2] = (float)(sign * cos(th));
    }
    size_t t = 0;
    for (int j = 0; j + 1 < nz; j++) for (int i = 0; i + 1 < na; i++) {
        int32_t v00 = j * na + i, v01 = v00 + 1, v10 = v00 + na, v11 = v10 + 1;
        int32_t f[6] = { v00, v01, v11, v00, v11, v10 };
        memcpy(ch->faces + 3 * t, f, sizeof f);
        t += 2;
    }
}

typedef struct AwTestReader {const AsmRun *run;int fail;} AwTestReader;
static int aw_test_reader(void *context,size_t c,Arena_T arena,AsmChart *out)
{
    (void)arena;const AwTestReader *r=context;if(c>=r->run->n_charts || (int)c==r->fail)return -1;
    *out=r->run->charts[c];return 0;
}

#include "asm_layer_winding_subset_test.inc"
#include "asm_layer_winding_folds_test.inc"
#include "asm_layer_winding_fold_band_test.inc"
#include "asm_layer_winding_cross_test.inc"

/* ---- the layer hits a case reads (2026-11-05, vesuvius-c-4c) ------------------------------------------------------ */
#define AW_HITS_CSV "stage2_layer_hits.csv"
#define AW_HITS_RECORD "stage2_layer_hits.path"

static int aw_sibling(const char *input, const char *name, char *out, size_t cap)
{
    size_t n = strlen(input), m = strlen(name);
    if (n + m + 2 > cap) return -1;
    memcpy(out, input, n + 1);
    char *cut = NULL;
    for (char *p = out; *p; p++) if (*p == '/' || *p == '\\') cut = p;
    if (cut) cut[1] = 0; else out[0] = 0;
    strcat(out, name);
    return 0;
}

static int aw_file_bytes(const char *path, uint64_t *bytes)
{
    *bytes = 0;
#ifdef _WIN32
    struct _stat64 st; if (_stat64(path, &st) || !(st.st_mode & _S_IFREG)) return -1;
#else
    struct stat st; if (stat(path, &st) || !S_ISREG(st.st_mode)) return -1;
#endif
    *bytes = (uint64_t)st.st_size;
    return 0;
}

static int aw_absolute(const char *path, char *out, size_t cap)
{
#ifdef _WIN32
    return _fullpath(out, path, cap) ? 0 : -1;
#else
    char *r = realpath(path, NULL);
    if (!r) return -1;
    int ok = strlen(r) < cap;
    if (ok) strcpy(out, r);
    free(r);
    return ok ? 0 : -1;
#endif
}

int AsmWinding_hits_resolve(const char *input, char *path, size_t cap)
{
    uint64_t bytes = 0;
    char record[4096], line[4096];
    if (!input || !path || !cap) return -1;
    path[0] = 0;
    if (!aw_sibling(input, AW_HITS_CSV, path, cap) && !aw_file_bytes(path, &bytes) && bytes > 0) return 0;
    path[0] = 0;
    if (aw_sibling(input, AW_HITS_RECORD, record, sizeof record)) return -1;
    FILE *fp = fopen(record, "rb");
    if (!fp) return -1;
    int got = fgets(line, sizeof line, fp) != NULL;
    fclose(fp);
    if (!got) return -1;
    size_t n = strlen(line);
    while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
    if (!strcmp(line, "off")) return 1;
    char *tab = strrchr(line, '\t');
    if (!tab) return -1;
    *tab = 0;
    char *end = NULL;
    unsigned long long want = strtoull(tab + 1, &end, 10);
    if (end == tab + 1 || *end) return -1;
    int unreadable = aw_file_bytes(line, &bytes) != 0;
    if (unreadable || bytes != want) {
        fprintf(stderr, "[layer hits] %s names %s (%llu bytes), but %s: refused\n", record, line, want,
                unreadable ? "it cannot be read" : "its size has changed");
        return -1;
    }
    if (strlen(line) >= cap) return -1;
    strcpy(path, line);
    return 0;
}

int AsmWinding_hits_record(const char *dir, const char *hits)
{
    char rec[2048], tmp[2100], abs_path[2048];
    uint64_t bytes = 0;
    if (!dir || snprintf(rec, sizeof rec, "%s/%s", dir, AW_HITS_RECORD) >= (int)sizeof rec) return -1;
    snprintf(tmp, sizeof tmp, "%s.tmp", rec);
    if (hits && (aw_absolute(hits, abs_path, sizeof abs_path) || aw_file_bytes(abs_path, &bytes))) return -1;
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    int ok = hits ? fprintf(fp, "%s\t%llu\n", abs_path, (unsigned long long)bytes) >= 0 : fputs("off\n", fp) >= 0;
    if (fclose(fp)) ok = 0;
    if (!ok) { remove(tmp); return -1; }
    remove(rec);
    return rename(tmp, rec) ? -1 : 0;
}

int AsmWinding_hits_missing_allowed(const char *who, const char *where)
{
    const char *e = getenv("VESUVIUS_LAYER_ALLOW_MISSING_LEDGERS");
    int allow = e && e[0] == '1';
    fprintf(stderr, "[%s] %s: no " AW_HITS_CSV " beside %s and no " AW_HITS_RECORD " naming one; %s\n", who,
            allow ? "WARNING (allowed)" : "REFUSED", where,
            allow ? "its unions are judged WITHOUT the stacked-layer certificate (VESUVIUS_LAYER_ALLOW_MISSING_LEDGERS=1)"
                  : "copy the inventory's " AW_HITS_CSV " beside it, or set VESUVIUS_LAYER_ALLOW_MISSING_LEDGERS=1 for an experiment");
    return allow;
}

/* The hits beside an inventory, through a run's record from another folder (a resumed checkpoint's), refused once the
 * recorded file changed, a run recorded as without them, and a folder with neither. */
static int aw_hits_selftest(void)
{
    char base[1024], a[1100], b[1100], c[1100], d[1100], p[2048], q[2048], hits[1200], absol[2048];
    int bad = ves_selftest_dir(base, sizeof base, "winding_hits") != 0;
    if (bad) { fprintf(stderr, "  layer hits for a resumed case: FAIL (no scratch folder)\n"); return 1; }
    snprintf(a, sizeof a, "%s/inv", base); snprintf(b, sizeof b, "%s/run", base);
    snprintf(c, sizeof c, "%s/off", base); snprintf(d, sizeof d, "%s/none", base);
    ves_mkdir(a); ves_mkdir(b); ves_mkdir(c); ves_mkdir(d);
    snprintf(hits, sizeof hits, "%s/" AW_HITS_CSV, a);
    FILE *fp = fopen(hits, "wb");
    if (!fp) bad = 1; else { fputs("hits\n", fp); fclose(fp); }
    snprintf(p, sizeof p, "%s/stage4_inventory.asr", a);
    bad |= AsmWinding_hits_resolve(p, q, sizeof q) != 0 || strcmp(q, hits) != 0;
    bad |= AsmWinding_hits_record(b, hits) != 0 || aw_absolute(hits, absol, sizeof absol) != 0;
    snprintf(p, sizeof p, "%s/hierarchy_state_stopped.asr", b);
    bad |= AsmWinding_hits_resolve(p, q, sizeof q) != 0 || strcmp(q, absol) != 0;
    fp = fopen(hits, "ab");
    if (fp) { fputs("more\n", fp); fclose(fp); }
    bad |= AsmWinding_hits_resolve(p, q, sizeof q) != -1;
    bad |= AsmWinding_hits_record(c, NULL) != 0;
    snprintf(p, sizeof p, "%s/x.asr", c);
    bad |= AsmWinding_hits_resolve(p, q, sizeof q) != 1;
    snprintf(p, sizeof p, "%s/x.asr", d);
    bad |= AsmWinding_hits_resolve(p, q, sizeof q) != -1;
    if (!bad) ves_selftest_clean(base);
    fprintf(stderr, "  layer hits for a resumed case: beside the input, through the run's record, a changed file refused, "
                    "recorded off, none: %s\n", bad ? "FAIL" : "ok");
    return bad;
}

int AsmWinding_selftest(void)
{
    int fails = 0;
    Arena_T a = Arena_new();
    char path[256];
    ves_mkdir(VES_SELFTEST_DIR);
    snprintf(path, sizeof path, VES_SELFTEST_DIR "/asm_layer_winding_selftest_%d.csv", ves_getpid());
    /* (1) a spiral, 8 charts a turn over two turns (pitch 15 vox): chart k spans [k, k+1] pi/4. Relations join
     * consecutive charts at their shared column; two extra relations join stacked layers directly (0-8, the fused
     * Y-junction) and a duplicated surface (16-0). Layer pairs: 0-8 (one turn apart along the sheet), 2-10, and the
     * duplicated surface 16-0 (chart 16 lies 3 vox outside chart 0). */
    enum { NS = 17 };
    AsmChart ch[NS];
    const double d = AW_PI / 4.0;
    for (int k = 0; k < 16; k++) aw_test_chart(a, ch + k, k, k * d, (k + 1) * d, 100.0, 15.0, 0, 0, 1.0);
    aw_test_chart(a, ch + 16, 16, 0.0, d, 103.0, 15.0, 0, 0, 1.0);
    enum { NR = 17 };
    AsmRelation rel[NR];
    AsmCorr corr[NR * 3];
    memset(rel, 0, sizeof rel);
    memset(corr, 0, sizeof corr);
    for (int k = 0; k < 15; k++) {
        rel[k].a = k; rel[k].b = k + 1; rel[k].corr_first = 3 * k; rel[k].corr_count = 3; rel[k].seam_len = 50.0;
        for (int j = 0; j < 3; j++) { corr[3 * k + j].va = j * 5 + 4; corr[3 * k + j].vb = j * 5; }
    }
    rel[15].a = 0; rel[15].b = 8; rel[15].corr_first = 45; rel[15].corr_count = 3; rel[15].seam_len = 10.0;
    for (int j = 0; j < 3; j++) { corr[45 + j].va = j * 5 + 2; corr[45 + j].vb = j * 5 + 2; }
    rel[16].a = 0; rel[16].b = 16; rel[16].corr_first = 48; rel[16].corr_count = 3;
    for (int j = 0; j < 3; j++) { corr[48 + j].va = j * 5 + 2; corr[48 + j].vb = j * 5 + 2; }
    AsmRun run;
    memset(&run, 0, sizeof run);
    run.charts = ch; run.n_charts = NS; run.rels = rel; run.n_rels = NR; run.corr = corr; run.n_corr = NR * 3;
    FILE *f = fopen(path, "wb");
    if (f) {
        fprintf(f, "layer_pair,hit,chart_a,vertex_a,chart_b,face_b,l0,l1,distance,side,order,count,d_median,pair_order,nsign,pair_nsign\n");
        /* the hit: chart 0's vertex 7 (middle column, middle row) -> chart 8's face 4, whose first vertex 2 is the
         * middle column one turn on */
        fprintf(f, "0,0,0,7,8,4,1,0,15,1,1,3,15,1,1,1\n0,1,0,7,8,4,1,0,15,1,1,3,15,1,1,1\n0,2,0,7,8,4,1,0,15,1,1,3,15,1,1,1\n");
        fprintf(f, "1,0,2,7,10,6,1,0,15,1,1,1,15,1,1,1\n");
        fprintf(f, "2,0,16,7,0,6,1,0,3,-1,1,1,3,1,1,1\n");
        fprintf(f, "3,0,99,7,0,6,1,0,3,-1,1,1,3,1,1,1\n");     /* a chart that does not exist: an invalid pair */
        fclose(f);
    }
    AsmWinding w;
    AsmWindingStats st;
    int rc = AsmWinding_build(a, &run, path, &w, &st);
    if(!rc)fails+=aw_subset_selftest(&run,&w);
    if(!rc){
        AsmRun metadata=run;metadata.charts=ARENA_ALLOC(a,NS*sizeof *metadata.charts);
        for(size_t c=0;c<NS;c++){
            metadata.charts[c]=ch[c];metadata.charts[c].xyz=metadata.charts[c].nrm=metadata.charts[c].uv=NULL;
            metadata.charts[c].faces=NULL;metadata.charts[c].placed_uv=NULL;
        }
        AwTestReader reader={&run,-1};AsmWinding streamed={0};AsmWindingStats stats={0};
        int okay=!AsmWinding_build_reader(a,&metadata,path,&streamed,&stats,aw_test_reader,&reader) &&
            streamed.n_pairs==w.n_pairs && !memcmp(streamed.axis,w.axis,sizeof w.axis) &&
            !memcmp(streamed.e1,w.e1,sizeof w.e1) && !memcmp(streamed.e2,w.e2,sizeof w.e2) &&
            !memcmp(streamed.cross,w.cross,w.n_rels*sizeof *w.cross) && !memcmp(streamed.pair,w.pair,w.n_pairs*sizeof *w.pair) &&
            !memcmp(streamed.pair_first,w.pair_first,(w.n_charts+1)*sizeof *w.pair_first) &&
            !memcmp(streamed.pair_list,w.pair_list,w.pair_first[w.n_charts]*sizeof *w.pair_list) &&
            stats.pairs_valid==st.pairs_valid && stats.pairs_wall==st.pairs_wall && stats.rels_valid==st.rels_valid;
        reader.fail=2;
        okay=okay && AsmWinding_build_reader(a,&metadata,path,&streamed,&stats,aw_test_reader,&reader)==-1;
        fprintf(stderr,"  asm_layer_winding streamed certificate and I/O failure: %s\n",okay?"passed":"FAIL");fails+=!okay;
    }
    int axis_ok = rc == 0 && fabs(fabs(w.axis[0]) - 1.0) < 1e-6;
    if (rc || !axis_ok || st.pairs != 4 || st.pairs_valid != 3 || st.pairs_wall != 2 || st.rels_valid != NR) {
        fprintf(stderr, "  asm_layer_winding FAIL: build rc %d axis (%.3f %.3f %.3f) pairs %zu valid %zu wall %zu rels %zu\n", rc,
                w.axis[0], w.axis[1], w.axis[2], st.pairs, st.pairs_valid, st.pairs_wall, st.rels_valid);
        fails++;
    }
    size_t *owner = ARENA_ALLOC(a, NS * sizeof(size_t));
    size_t *rf = ARENA_CALLOC(a, NS + 1, sizeof(size_t)), *rl = ARENA_ALLOC(a, 2 * NR * sizeof(size_t)), fill[NS];
    memset(fill, 0, sizeof fill);
    Arena_T scratch = Arena_new();
    for (int pass = 0; pass < 4 && !rc; pass++) {
        /* 0: the turn (anchor 0-3, core 4-8, chain relations) -- a turn, not fused
         * 1: the Y-junction (anchor 0, core 8, relation 0-8 only) -- fused
         * 2: the duplicated surface (anchor 0, core 16, relation 0-16 only) -- double surface, not fused
         * 3: the turn with the Y-junction relation as a shortcut (anchor 0-3, core 4-8, chain + 0-8) -- a cycle */
        uint8_t use[NR];
        memset(use, 0, sizeof use);
        for (int k = 0; k < NS; k++) owner[k] = SIZE_MAX;
        size_t list[NS], n = 0;
        if (pass == 0 || pass == 3) {
            for (int k = 0; k <= 8; k++) { owner[k] = k <= 3 ? 1u : 2u; list[n++] = (size_t)k; }
            for (int k = 0; k < 8; k++) use[k] = 1;
            if (pass == 3) use[15] = 1;
        }
        else if (pass == 1) { owner[0] = 1; owner[8] = 2; list[n++] = 0; list[n++] = 8; use[15] = 1; }
        else { owner[0] = 1; owner[16] = 2; list[n++] = 0; list[n++] = 16; use[16] = 1; }
        memset(rf, 0, (NS + 1) * sizeof(size_t));
        memset(fill, 0, sizeof fill);
        for (int r = 0; r < NR; r++) if (use[r]) { rf[rel[r].a + 1]++; rf[rel[r].b + 1]++; }
        for (int k = 0; k < NS; k++) rf[k + 1] += rf[k];
        for (int r = 0; r < NR; r++) if (use[r]) { rl[rf[rel[r].a] + fill[rel[r].a]++] = (size_t)r; rl[rf[rel[r].b] + fill[rel[r].b]++] = (size_t)r; }
        AsmWindingVerdict v;
        memset(&v, 0, sizeof v);
        int urc = AsmWinding_union(&w, &run, scratch, list, n, owner, 1, 2, rf, rl, &v);
        if (pass == 1) {   /* (2026-10-30) the position-scratch entry names the same fused pair and hands its scratch back clean */
            size_t pos[NS], bad_pos = 0, nf = 9;
            int32_t fp[4] = { -1, -1, -1, -1 };
            AsmWindingVerdict vp;
            memset(&vp, 0, sizeof vp);
            for (int k = 0; k < NS; k++) pos[k] = SIZE_MAX;
            int rp = AsmWinding_union_fused_pos(&w, &run, scratch, list, n, owner, 1, 2, rf, rl, pos, &vp, fp, 2, &nf);
            for (int k = 0; k < NS; k++) bad_pos += pos[k] != SIZE_MAX;
            if (rp || vp.fused != 1 || nf != 1 || !((fp[0] == 0 && fp[1] == 8) || (fp[0] == 8 && fp[1] == 0)) || bad_pos) {
                fprintf(stderr, "  asm_layer_winding FAIL: fused pair with position scratch rc %d fused %zu out %zu (%d,%d) scratch left %zu\n",
                        rp, vp.fused, nf, fp[0], fp[1], bad_pos);
                fails++;
            }
        }
        if (pass == 2) {   /* v4: the duplicated surface is handed out only when asked for */
            int32_t fo[4] = { -1, -1, -1, -1 };
            size_t n0 = 9, n1 = 9;
            AsmWindingVerdict v0, v1;
            memset(&v0, 0, sizeof v0);
            memset(&v1, 0, sizeof v1);
            int r0 = AsmWinding_union_fused(&w, &run, scratch, list, n, owner, 1, 2, rf, rl, &v0, fo, 2, 0, &n0);
            int r1 = AsmWinding_union_fused(&w, &run, scratch, list, n, owner, 1, 2, rf, rl, &v1, fo, 2, 1, &n1);
            if (r0 || r1 || n0 != 0 || n1 != 1 || fo[0] != 16 || fo[1] != 0) {
                fprintf(stderr, "  asm_layer_winding FAIL: duplicates handed out %zu without / %zu with (pair %d/%d)\n", n0, n1, fo[0], fo[1]);
                fails++;
            }
        }
        int ok = !urc && (pass == 0 ? v.tested == 1 && v.turns == 1 && !v.fused && !v.cycles :
                          pass == 1 ? v.tested == 1 && v.fused == 1 && v.fused_a == 0 && v.fused_b == 8 && fabs(v.fused_turn) < 0.1 :
                          pass == 2 ? v.tested == 1 && v.double_surface == 1 && !v.fused :
                                      v.cycles == 1 && v.turns == 1 && !v.fused);   /* the heavier chain seam aligns */
        if (!ok) {
            fprintf(stderr, "  asm_layer_winding FAIL: union case %d rc %d tested %zu fused %zu ds %zu folds %zu turns %zu cycles %zu turn %.3f\n",
                    pass, urc, v.tested, v.fused, v.double_surface, v.folds, v.turns, v.cycles, v.fused_turn);
            fails++;
        }
        AsmWindingVerdict cut={0};
        int cut_rc=AsmWinding_union_barrier(&w,&run,scratch,list,n,owner,1,2,rf,rl,&cut,1);
        if(cut_rc || cut.fused!=(size_t)(pass==1) || cut.double_surface!=(size_t)(pass==2) ||
            ((pass==0 || pass==3) && cut.turns!=1)){
            fprintf(stderr,"  winding barrier spiral/bridge/duplicate control FAIL %d: rc %d, fused %zu, duplicate %zu, turns %zu\n",
                pass,cut_rc,cut.fused,cut.double_surface,cut.turns);fails++;
        }
    }
    /* (2) a hairpin fold: a half circle of radius 6 about (y 0, x 0) in 4 charts (normals outward), the two ends
     * one layer apart (12 vox) -- the normal turns by pi between them: a fold, kept. */
    {
        AsmChart hc[4];
        for (int k = 0; k < 4; k++) aw_test_chart(a, hc + k, k, -AW_PI / 2 + k * AW_PI / 4, -AW_PI / 2 + (k + 1) * AW_PI / 4, 6.0, 0.0, 0, 0, 1.0);
        AsmRelation hr[3];
        AsmCorr hcorr[9];
        memset(hr, 0, sizeof hr);
        memset(hcorr, 0, sizeof hcorr);
        for (int k = 0; k < 3; k++) {
            hr[k].a = k; hr[k].b = k + 1; hr[k].corr_first = 3 * k; hr[k].corr_count = 3;
            for (int j = 0; j < 3; j++) { hcorr[3 * k + j].va = j * 5 + 4; hcorr[3 * k + j].vb = j * 5; }
        }
        AsmRun hrun;
        memset(&hrun, 0, sizeof hrun);
        hrun.charts = hc; hrun.n_charts = 4; hrun.rels = hr; hrun.n_rels = 3; hrun.corr = hcorr; hrun.n_corr = 9;
        f = fopen(path, "wb");
        if (f) {
            fprintf(f, "layer_pair,hit,chart_a,vertex_a,chart_b,face_b,l0,l1,distance,side,order,count,d_median,pair_order,nsign,pair_nsign\n");
            fprintf(f, "0,0,0,5,3,7,0,1,12,-1,1,1,12,1,1,1\n");
            fclose(f);
        }
        AsmWinding hw;
        AsmWindingStats hs;
        int hrc = AsmWinding_build(a, &hrun, path, &hw, &hs);
        size_t howner[4] = { 1, 1, 2, 2 }, hlist[4] = { 0, 1, 2, 3 };
        size_t hrf[5] = { 0, 1, 3, 5, 6 }, hrl[6] = { 0, 0, 1, 1, 2, 2 };
        AsmWindingVerdict v;
        memset(&v, 0, sizeof v);
        int urc = hrc ? -1 : AsmWinding_union(&hw, &hrun, scratch, hlist, 4, howner, 1, 2, hrf, hrl, &v);
        if (hrc || urc || v.tested != 1 || v.folds != 1 || v.fused) {
            fprintf(stderr, "  asm_layer_winding FAIL: fold rc %d/%d tested %zu folds %zu fused %zu turns %zu\n", hrc, urc, v.tested, v.folds, v.fused, v.turns);
            fails++;
        }
    }
    /* (3) the table: absent -> 1, foreign header -> -1 */
    {
        AsmWinding x;
        AsmWindingStats xs;
        remove(path);
        int absent = AsmWinding_build(a, &run, path, &x, &xs);
        f = fopen(path, "wb");
        if (f) { fprintf(f, "pass,relation,a,b\n0,1,2,3\n"); fclose(f); }
        int foreign = AsmWinding_build(a, &run, path, &x, &xs);
        remove(path);
        if (absent != 1 || foreign != -1) {
            fprintf(stderr, "  asm_layer_winding FAIL: table absent %d foreign %d\n", absent, foreign);
            fails++;
        }
    }
    Arena_dispose(&scratch);
    Arena_dispose(&a);
    fails+=aw_fold_selftest();
    fails+=aw_fold_band_selftest();
    fails+=aw_cross_selftest();
    fails+=aw_consensus_selftest();
    fails+=aw_hits_selftest();
    if (!fails) fprintf(stderr, "  asm_layer_winding selftest: all passed\n");
    return fails;
}
