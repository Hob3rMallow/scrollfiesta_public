#include "asm_audit.h"
#include "asm_contact_split.h"
#include "asm_refine.h"
#include "asm_store.h"
#include "../common/mesh_bin.h"
#include "../common/sha256.h"
#include "../common/uv_guard.h"
#include "../common/ves_platform.h"
#include "asm_continuity.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct AaFace { int32_t v[3]; size_t face; } AaFace;
static void aa_key(const int32_t in[3], int32_t out[3])
{
    int at = in[1] < in[0] ? 1 : 0; if (in[2] < in[at]) at = 2;
    for (int k = 0; k < 3; k++) out[k] = in[(at+k)%3]; /* keep original winding */
}
static int aa_compare(const void *one, const void *two)
{
    const AaFace *a = one, *b = two;
    for (int k = 0; k < 3; k++) if (a->v[k] != b->v[k]) return a->v[k] < b->v[k] ? -1 : 1;
    return 0;
}
/* (2026-11-05) the largest |placed coordinate| of a face: the M of its measurement precision (AsmMetric_placement_roundoff) */
static double aa_face_magnitude(const AsmField *f, size_t t)
{
    double m = 0;
    for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++) m = fmax(m,fabs(f->uv[2*(size_t)f->faces[3*t+k]+(size_t)d]));
    return m;
}
static double aa_area(const float *x, const int32_t *f)
{
    double a[3], b[3], c[3];
    for (int d = 0; d < 3; d++) { a[d] = (double)x[3*(size_t)f[1]+d]-x[3*(size_t)f[0]+d]; b[d] = (double)x[3*(size_t)f[2]+d]-x[3*(size_t)f[0]+d]; }
    for (int d = 0; d < 3; d++) c[d] = a[(d+1)%3]*b[(d+2)%3]-a[(d+2)%3]*b[(d+1)%3];
    return .5*hypot(hypot(c[0],c[1]),c[2]);
}
static void aa_digest(const void *data, size_t n, char out[65])
{ VesSha256 sha; VesSha256_init(&sha); VesSha256_update(&sha,data,n); VesSha256_hex(&sha,out); }

/* One source cube's ownership check, independent of every other cube: its
 * decoded geometry digest, and per source face the owner state (0 absent,
 * 1 excluded, 2 unplaced, 3 represented) and area.  The charts of the cube
 * claim faces in chart order, exactly as the serial walk did. */
typedef struct AaCube {
    char digest[65];
    size_t nf, altered, foreign, multiply;
    size_t refined, refined_extra;   /* (lqa10) exactly refined charts in the layout, and the faces their refinement added */
    uint8_t *state;   /* malloc [nf] */
    double *area;     /* malloc [nf] */
    int failed;
} AaCube;

static void aa_cube(const AsmRun *run, size_t cube, const int32_t *charts, size_t n_charts, AaCube *out)
{
    memset(out,0,sizeof *out); out->failed = 1;
    MeshBinData mesh = {0};
    if (MeshBin_read_precise_malloc(run->pile[cube].path,&mesh)) return;
    uint64_t sizes[2] = {(uint64_t)mesh.nv,(uint64_t)mesh.nf};
    VesSha256 sha; VesSha256_init(&sha);
    VesSha256_update(&sha,sizes,sizeof sizes); VesSha256_update(&sha,mesh.verts,3*mesh.nv*sizeof(float));
    VesSha256_update(&sha,mesh.faces,3*mesh.nf*sizeof(int32_t)); VesSha256_hex(&sha,out->digest);
    AaFace *index = malloc((mesh.nf ? mesh.nf : 1)*sizeof(AaFace));
    uint8_t *state = calloc(mesh.nf ? mesh.nf : 1,1);
    double *area = malloc((mesh.nf ? mesh.nf : 1)*sizeof(double));
    if (!index || !state || !area) goto fail;
    for (size_t i = 0; i < mesh.nf; i++) { aa_key(mesh.faces+3*i,index[i].v); index[i].face = i; }
    qsort(index,mesh.nf,sizeof *index,aa_compare);
    for (size_t k = 0; k < n_charts; k++) {
        const AsmChart *c = run->charts+charts[k];
        if (!c->vid || !c->xyz || !c->faces) goto fail;
        int state_value = !AsmChart_in_layout(c) ? 1 : !AsmChart_registered(c) ? 2 : 3;
        /* (2026-11-16, lqa10) an exactly refined chart: its source faces are the ones its refinement regenerates from (bit
         * for bit, AsmRefine_verify); those are accounted, the original vertices checked; anything else is foreign */
        const int32_t *cf = c->faces; size_t cnv = c->nv, cnf = c->nf;
        Arena_T refined = NULL;
        if (AsmRefine_level(c)) {
            refined = Arena_new(); int32_t *f0 = NULL; size_t nv0 = 0, nf0 = 0;
            if (!AsmRefine_verify(refined, c, &nv0, &nf0, &f0)) {
                out->foreign += c->nf; out->altered += c->nv; Arena_dispose(&refined); continue;
            }
            cf = f0; cnv = nv0; cnf = nf0;
            if (state_value == 3) { out->refined++; out->refined_extra += c->nf-nf0; }
        }
        for (size_t v = 0; v < cnv; v++) {
            int32_t original = c->vid[v];
            if (original < 0 || (size_t)original >= mesh.nv ||
                memcmp(c->xyz+3*v,mesh.verts+3*(size_t)original,3*sizeof(float))) out->altered++;
        }
        for (size_t t = 0; t < cnf; t++) {
            int32_t v[3]; int valid = 1;
            for (int j = 0; j < 3; j++) {
                int32_t local = cf[3*t+j];
                if (local < 0 || (size_t)local >= cnv) { valid = 0; break; }
                v[j] = c->vid[local];
            }
            if (!valid) { out->foreign++; continue; }
            AaFace key; aa_key(v,key.v); size_t lo = 0, hi = mesh.nf;
            while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (aa_compare(index+mid,&key) < 0) lo = mid+1; else hi = mid; }
            if (lo == mesh.nf || aa_compare(index+lo,&key)) { out->foreign++; continue; }
            size_t match = lo;
            while (match < mesh.nf && !aa_compare(index+match,&key) && state[index[match].face]) match++;
            if (match == mesh.nf || aa_compare(index+match,&key)) { out->multiply++; continue; }
            state[index[match].face] = (uint8_t)state_value;
        }
        if (refined) Arena_dispose(&refined);
    }
    for (size_t t = 0; t < mesh.nf; t++) {
        area[t] = aa_area(mesh.verts,mesh.faces+3*t);
        if (!isfinite(area[t])) goto fail;
    }
    out->nf = mesh.nf; out->state = state; out->area = area; out->failed = 0;
    free(index); MeshBin_dispose(&mesh);   /* dispose clears mesh: nf is taken first */
    return;
fail:
    free(index); free(state); free(area); MeshBin_dispose(&mesh);
}

/* Stream each source cube once. SHA and face ownership use the SAME decoded
 * immutable arrays; a later pathname hash cannot rebind an old checkpoint.
 * Cubes are checked in parallel, a block at a time; every sum, digest and log
 * line is then taken in cube order and, within a cube, in face order, so the
 * result is the serial walk's to the bit (the 21x21x21's 9,115 cubes took
 * 472 s one at a time). */
static int aa_source(Arena_T arena, const AsmRun *run, const char *dir, AsmAuditStats *st)
{
    char path[2048]; snprintf(path,sizeof path,"%s/stage7_source.csv",dir);
    FILE *log = fopen(path,"wb"); if (!log) return -1;
    int io = fprintf(log,"cube,source_faces,accounted_faces,represented_faces,source_area,decoded_geometry_sha256\n") >= 0;
    uint8_t *has_child = ARENA_CALLOC(arena,run->n_charts ? run->n_charts : 1,1);
    for (size_t i = 0; i < run->n_charts; i++) if (run->charts[i].cube < 0 || (size_t)run->charts[i].cube >= run->n_cubes)
        st->foreign_faces += run->charts[i].nf;
    for (size_t i = 0; i < run->n_charts; i++) if (run->charts[i].parent >= 0) {
        if ((size_t)run->charts[i].parent >= run->n_charts || run->charts[i].parent == (int32_t)i) { fclose(log); return -1; }
        /* a contact child (asm_contact_split.h) leaves its parent a leaf holding the rest of the faces */
        if (!(run->charts[i].flags & ASM_CHART_CONTACT_CHILD)) has_child[run->charts[i].parent] = 1;
    }
    if (run->n_charts > (size_t)INT32_MAX || run->n_cubes > (size_t)INT32_MAX) { fclose(log); return -1; }
    /* each cube's leaf charts in chart order */
    size_t *first = ARENA_CALLOC(arena,run->n_cubes+1,sizeof(size_t));
    int32_t *owned = ARENA_ALLOC(arena,(run->n_charts ? run->n_charts : 1)*sizeof(int32_t));
    for (size_t i = 0; i < run->n_charts; i++) {
        int32_t cube = run->charts[i].cube;
        if (cube >= 0 && (size_t)cube < run->n_cubes && !has_child[i]) first[(size_t)cube+1]++;
    }
    for (size_t c = 0; c < run->n_cubes; c++) first[c+1] += first[c];
    {
        size_t *fill = ARENA_CALLOC(arena,run->n_cubes ? run->n_cubes : 1,sizeof(size_t));
        for (size_t i = 0; i < run->n_charts; i++) {
            int32_t cube = run->charts[i].cube;
            if (cube >= 0 && (size_t)cube < run->n_cubes && !has_child[i]) owned[first[cube]+fill[cube]++] = (int32_t)i;
        }
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads(); if (threads < 1) threads = 1;
#endif
    size_t block = (size_t)threads*4;
    AaCube *part = ARENA_CALLOC(arena,block,sizeof(AaCube));
    VesSha256 all; VesSha256_init(&all);
    int failed = 0;
    for (size_t start = 0; start < run->n_cubes && !failed; start += block) {
        size_t count = run->n_cubes-start < block ? run->n_cubes-start : block;
        int n = (int)count, k = 0;
#pragma omp parallel for schedule(dynamic,1) num_threads(threads)
        for (k = 0; k < n; k++) {
            size_t cube = start+(size_t)k;
            aa_cube(run,cube,owned+first[cube],first[cube+1]-first[cube],part+k);
        }
        for (size_t k2 = 0; k2 < count; k2++) {
            AaCube *r = part+k2; size_t cube = start+k2;
            if (r->failed || failed) { failed = 1; free(r->state); free(r->area); continue; }
            uint64_t cube_id = (uint64_t)cube; VesSha256_update(&all,&cube_id,sizeof cube_id); VesSha256_update(&all,r->digest,64);
            st->altered_vertices += r->altered; st->foreign_faces += r->foreign; st->multiply_owned_faces += r->multiply;
            st->refined_charts += r->refined; st->refined_extra_faces += r->refined_extra;
            size_t accounted = 0, represented = 0; double area = 0;
            for (size_t t = 0; t < r->nf; t++) {
                double a = r->area[t];
                area += a;
                if (r->state[t]) accounted++; else { st->absent_faces++; st->missing_area += a; }
                if (r->state[t] == 1) st->excluded_area += a;
                if (r->state[t] == 2) st->unplaced_area += a;
                if (r->state[t] == 3) { represented++; st->represented_area += a; }
            }
            st->source_faces += r->nf; st->accounted_faces += accounted; st->represented_faces += represented; st->source_area += area;
            if (fprintf(log,"%zu,%zu,%zu,%zu,%.17g,%s\n",cube,r->nf,accounted,represented,area,r->digest) < 0) io = 0;
            free(r->state); free(r->area); r->state = NULL; r->area = NULL;
        }
    }
    if (failed) { fclose(log); return -1; }
    VesSha256_hex(&all,st->source_digest);
    st->source_preserved = run->n_cubes > 0 && !st->absent_faces && !st->multiply_owned_faces && !st->foreign_faces && !st->altered_vertices;
    if (fclose(log)) io = 0; return io ? 0 : -1;
}

typedef struct AaContacts { const AsmField *field; AsmAuditStats *stats; FILE *log; int io; } AaContacts;
static void aa_contact(void *context, size_t a, size_t b, double area)
{
    AaContacts *c = context; const AsmField *f = c->field;
    int32_t ca = f->face_chart[a], cb = f->face_chart[b];
    if (ca == cb) c->stats->self_overlapping_pairs++;
    if (fprintf(c->log,"%d,%zu,%d,%zu,%.17g\n",ca,a-f->face_offset[ca],cb,b-f->face_offset[cb],area) < 0) c->io = 0;
}
/* (2026-11-18, lqa23) the contact child of a contact-split pair relation (AsmContactSplit_pair) */
static size_t aa_split_child(const AsmRun *run, const AsmRelation *r)
{
    const AsmChart *a = run->charts+r->a;
    return (a->flags & ASM_CHART_CONTACT_CHILD) && a->parent == r->b ? (size_t)r->a : (size_t)r->b;
}

static size_t aa_root(size_t *parent, size_t c)
{ while (c != parent[c]) { parent[c] = parent[parent[c]]; c = parent[c]; } return c; }

static int aa_edge_key_order(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y);
}

/* Border of the flat sheet (AsmAuditStats.border_length). A chart's boundary
 * edges are its edges used by one face; their UV length is its boundary. */
static int aa_border(Arena_T arena, const AsmRun *run, const AsmField *f, const double *stitched, AsmAuditStats *st, FILE *ledger)
{
    if (ledger && fputs("chart,boundary_length,stitched_length,border_length\n",ledger) < 0) return -1;
    for (size_t c = 0; c < run->n_charts; c++) {
        size_t at = f->vertex_offset[c]; const AsmChart *ch = run->charts+c;
        if (at == SIZE_MAX || !ch->nf) continue;
        Arena_Mark mark = Arena_save(arena);
        uint64_t *edge = ARENA_ALLOC(arena,3*ch->nf*sizeof *edge);
        for (size_t t = 0; t < ch->nf; t++) for (int k = 0; k < 3; k++) {
            uint64_t a = (uint32_t)ch->faces[3*t+(size_t)k], b = (uint32_t)ch->faces[3*t+(size_t)(k+1)%3];
            edge[3*t+(size_t)k] = a < b ? (a << 32 | b) : (b << 32 | a);
        }
        qsort(edge,3*ch->nf,sizeof *edge,aa_edge_key_order);
        double boundary = 0;
        for (size_t i = 0; i < 3*ch->nf;) {
            size_t j = i; while (j < 3*ch->nf && edge[j] == edge[i]) j++;
            if (j-i == 1) {
                size_t a = at+(size_t)(edge[i] >> 32), b = at+(size_t)(edge[i] & 0xffffffffu);
                boundary += hypot(f->uv[2*a]-f->uv[2*b],f->uv[2*a+1]-f->uv[2*b+1]);
            }
            i = j;
        }
        Arena_restore(arena,mark);
        if (!isfinite(boundary)) return -1;
        st->boundary_length += boundary; st->stitched_length += fmin(boundary,stitched[c]);
        st->border_length += fmax(0,boundary-stitched[c]);
        if (ledger && fprintf(ledger,"%zu,%.9g,%.9g,%.9g\n",c,boundary,fmin(boundary,stitched[c]),fmax(0,boundary-stitched[c])) < 0) return -1;
    }
    return 0;
}

#include "asm_audit_lean.inc"

static int aa_run(const AsmRun *run, const char *dir, AsmAuditStats *st, int require_readback, int field_workers)
{
    memset(st,0,sizeof *st); st->sigma_min = DBL_MAX;
    char path[2048]; snprintf(path,sizeof path,"%s/stage7_audit.json",dir);
    FILE *summary = fopen(path,"wb"); if (!summary) return -1;
    fputs("{\"audit_complete\":false,\"geometry_qualified\":false,\"whole_scroll_qualified\":false}\n",summary);
    if (fclose(summary)) return -1;
    Arena_T arena = Arena_new(); int status = -1;
    FILE *metric = NULL, *contacts = NULL, *seams = NULL, *charts = NULL;
    const size_t tile = aal_tile_faces(); AalFace *window = NULL; int team = 1;   /* (2026-12-25) asm_audit_lean.inc; 0 = the whole field at once */
    /* phase clock, printed with the completion line: which part of the
     * audit a larger rung pays for */
    double tp[6] = {0}, tp0 = ves_clock_sec();
    fprintf(stderr,"[assemble audit] checking original source inventory\n");
    if (aa_source(arena,run,dir,st)) goto done;
    tp[0] = ves_clock_sec() - tp0; tp0 = ves_clock_sec();
    fprintf(stderr,"[assemble audit] source checked in %.1f s; building field and contact tree\n",tp[0]);
    /* Layer assembly is between two barriers. Build chart metrics and
     * disjoint contact-tree subtrees in parallel, then restore the exact
     * original walker. The serial walk streams hits without a global list. */
    int previous_field_team = 0;
    if (field_workers > 0) previous_field_team = AsmField_threads(field_workers);
    AsmField *f = tile ? AsmField_new_pack(arena,run) : AsmField_new(arena,run);
    if (field_workers > 0) {
        team = AsmField_threads(previous_field_team);
        if (f && !tile) AsmContacts_threads(f->contacts,previous_field_team);
    }
    if (!f) goto done;
    tp[1] = ves_clock_sec() - tp0; tp0 = ves_clock_sec();
    fprintf(stderr,"[assemble audit] field built in %.1f s; checking saved geometry\n",tp[1]);
    int repaired = require_readback;
    for (size_t c = 0; c < run->n_charts; c++) if (run->charts[c].placed_uv) repaired = 1;
    if (repaired && AsmField_verify(f,dir)) goto done;
    tp[2] = ves_clock_sec() - tp0; tp0 = ves_clock_sec();
    fprintf(stderr,"[assemble audit] %s in %.1f s; measuring all original faces\n",
            repaired?"saved geometry checked":"in-memory affine field ready",tp[2]);
    st->faces = f->nf; st->placed_charts = f->charts;
    /* (lqa10) the placed faces are the represented source faces plus the faces exact refinement added */
    if (st->faces != st->represented_faces+st->refined_extra_faces) st->source_preserved = 0;
    snprintf(path,sizeof path,"%s/stage7_metric_faces.csv",dir); metric = fopen(path,"wb");
    snprintf(path,sizeof path,"%s/stage7_contacts.csv",dir); contacts = fopen(path,"wb");
    snprintf(path,sizeof path,"%s/stage7_seams.csv",dir); seams = fopen(path,"wb");
    snprintf(path,sizeof path,"%s/stage7_charts.csv",dir); charts = fopen(path,"wb");
    if (!metric || !contacts || !seams || !charts) goto done;
    int io = fprintf(metric,"chart,original_chart_face,sigma_min,sigma_max,determinant,source_area\n") >= 0;
    io &= fprintf(contacts,"chart_a,original_face_a,chart_b,original_face_b,intersection_area\n") >= 0;
    io &= fprintf(seams,"relation,chart_a,chart_b,declared_observations,evaluated_observations,invalid,mass,supported_mass,rms,complete,parity,source_run,pass,repair_required,reconstructed,relation_flags,original_mesh_cut\n") >= 0;
    io &= fprintf(charts,"chart,cube,flags,placed,faces,area,within10_area,within25_area,invalid,strict_bad,connection_metric_ratio,accepted_metric_bad\n") >= 0;
    double *area = ARENA_CALLOC(arena,run->n_charts,sizeof(double));
    double *original_chart_area = ARENA_CALLOC(arena,run->n_charts,sizeof(double));
    double *within10 = ARENA_CALLOC(arena,run->n_charts,sizeof(double)), *within25 = ARENA_CALLOC(arena,run->n_charts,sizeof(double));
    size_t *bad = ARENA_CALLOC(arena,run->n_charts,sizeof(size_t)), *invalid = ARENA_CALLOC(arena,run->n_charts,sizeof(size_t));
    size_t *accepted_bad=ARENA_CALLOC(arena,run->n_charts,sizeof *accepted_bad);
    size_t window_cap = 0, window_base = 0, window_faces = 0, window_next = 0; int32_t window_chart = 0;
    for (size_t t = 0; t < f->nf; t++) {
        double j[4], lo, hi, det, a, precision = 0; int32_t chart; int valid;
        if (tile) {   /* the same measures, a window of charts at a time */
            if (t == window_base+window_faces && aal_window(f,team,window_next,&window_next,&window_base,&window_faces,&window,&window_cap)) goto done;
            while (f->vertex_offset[window_chart] == SIZE_MAX || t >= f->face_offset[window_chart]+run->charts[window_chart].nf) window_chart++;
            const AalFace *row = window+(t-window_base); chart = window_chart; lo = row->lo; hi = row->hi; det = row->det; a = row->area; valid = row->valid; precision = row->precision;
        } else {
            AsmField_face(f,t,f->uv,j,&lo,&hi,&det); chart = f->face_chart[t]; a = f->metric[t].area;
            valid = UvGuard_positive(f->uv,f->faces+3*t) && det > 0 && lo > 0 && isfinite(lo) && isfinite(hi);
        }
        area[chart] += a;
        if (!valid) { st->invalid_faces++; invalid[chart]++; }
        else {
            st->sigma_min = fmin(st->sigma_min,lo); st->sigma_max = fmax(st->sigma_max,hi);
            if (AsmMetric_within10(lo,hi)) { st->within10_area += a; within10[chart] += a; }
            if (AsmMetric_within25(lo,hi)) { st->within25_area += a; within25[chart] += a; }
        }
        double ratio=AsmMetric_chart_connection_ratio(run->charts+chart);
        /* (2026-11-05) the qualification measures each face against the band to within its own precision
         * (AsmMetric_placement_roundoff, asm_metric.h); the within10/within25 area statistics keep the nominal test */
        if (!tile && valid) precision = AsmMetric_placement_roundoff(f->metric+t,aa_face_magnitude(f,t));
        int in_band = valid && AsmMetric_in_band_measured(lo,hi,.75,1.25,precision);
        int in_connection = valid && isfinite(ratio) && ratio>1 && AsmMetric_in_band_measured(lo,hi,1/ratio,ratio,precision);
        if(!valid || !(ratio>1?in_connection:in_band)){
            st->accepted_metric_bad_faces++;accepted_bad[chart]++;
        }
        if (!valid || !in_band) {
            st->strict_bad_faces++; bad[chart]++;
            if (fprintf(metric,"%d,%zu,%.17g,%.17g,%.17g,%.17g\n",chart,t-f->face_offset[chart],lo,hi,det,a) < 0) io = 0;
        }
    }
    for (size_t c = 0; c < run->n_charts; c++) {
        const AsmChart *ch = run->charts+c;
        double original_area = 0;
        for (size_t t = 0; t < ch->nf; t++) original_area += aa_area(ch->xyz,ch->faces+3*t);
        original_chart_area[c] = original_area;
        if (!AsmChart_in_layout(ch)) st->excluded_charts++; else if (!AsmChart_registered(ch)) st->unplaced_charts++;
        double roundoff=32*DBL_EPSILON*area[c];
        double ratio=AsmMetric_chart_connection_ratio(ch);
        int historical_bad=invalid[c] || within10[c]+roundoff < ASM_CHART_WITHIN10_MIN_FRACTION*area[c] || within25[c]+roundoff < .99*area[c];
        if(f->vertex_offset[c]!=SIZE_MAX){
            st->bad_metric_charts+=(size_t)historical_bad;
            st->accepted_metric_bad_charts+=(size_t)(ratio>1?accepted_bad[c]!=0:historical_bad);
            st->connection_metric_charts+=(size_t)(ratio>1);
        }
        if (fprintf(charts,"%zu,%d,%u,%d,%zu,%.17g,%.17g,%.17g,%zu,%zu,%.17g,%zu\n",c,ch->cube,ch->flags,AsmChart_registered(ch),ch->nf,original_area,within10[c],within25[c],invalid[c],bad[c],ratio,accepted_bad[c]) < 0) io = 0;
    }
    tp[3] = ves_clock_sec() - tp0; tp0 = ves_clock_sec();
    fprintf(stderr,"[assemble audit] face metrics checked in %.1f s; walking material contacts\n",tp[3]);
    st->contacts_complete = 1;
    if (f->nf) {
        AaContacts visit = {f,st,contacts,1}; AsmContactStats cs = {0}; size_t sample[32], n_sample = 0;
        int contact_rc = tile ? aal_walk(f,team,tile,contacts,st,&cs,sample,&n_sample,&visit.io) : AsmContacts_measure(f->contacts,f->uv,NULL,aa_contact,&visit,&cs);
        if (!visit.io || (contact_rc && contact_rc != -2)) {
            fprintf(stderr,"[assemble audit] contact walk FAILED (rc %d%s): audit incomplete\n",contact_rc,visit.io ? "" : "; the contact ledger could not be written");
            goto done;
        }
        st->contact_leaf_pairs = cs.leaf_pairs; st->contact_leaf_pair_budget = tile ? aal_budget(f->nf) : AsmContacts_budget(f->contacts);
        st->unmeasured_contact_pairs = cs.unmeasured;
        if (contact_rc == -2) {
            /* a stack: the walk cannot finish, the overlaps are UNMEASURED (not zero) and the
             * sheet cannot qualify; the audit still completes so the sheet exports with its gates */
            st->contacts_complete = 0; st->overlapping_pairs = 0; st->overlap_area = 0; st->self_overlapping_pairs = 0;
        } else {
            st->overlapping_pairs = cs.pairs; st->overlap_area = cs.area;
            if (cs.unmeasured) {
                /* pairs whose material-boundary test could not finish (the gather overflowed): their
                 * overlap is UNMEASURED, not zero, so the sheet cannot qualify; the walk went on, the
                 * counts above are a lower bound and the audit still completes (2026-10-23, PHerc1218) */
                size_t ab[16], n = tile ? 0 : AsmContacts_unmeasured_sample(f->contacts,ab,8);
                st->contacts_complete = 0;
                fprintf(stderr,"[assemble audit] %zu contact pair(s) UNMEASURED (material-boundary gather overflowed): overlaps a lower bound, geometry UNQUALIFIED\n",cs.unmeasured);
                for (size_t i = 0; i < n_sample; i++)
                    fprintf(stderr,"[assemble audit]   unmeasured: chart %zu face %zu vs chart %zu face %zu\n",sample[4*i],sample[4*i+1],sample[4*i+2],sample[4*i+3]);
                for (size_t i = 0; i < n; i++) {
                    int32_t ca = f->face_chart[ab[2*i]], cb = f->face_chart[ab[2*i+1]];
                    fprintf(stderr,"[assemble audit]   unmeasured: chart %d face %zu vs chart %d face %zu\n",ca,ab[2*i]-f->face_offset[ca],cb,ab[2*i+1]-f->face_offset[cb]);
                }
            }
        }
    }
    tp[4] = ves_clock_sec() - tp0; tp0 = ves_clock_sec();
    fprintf(stderr,"[assemble audit] contacts checked in %.1f s; measuring seams and hashing the field\n",tp[4]);
    size_t *parent = ARENA_ALLOC(arena,run->n_charts*sizeof(size_t));
    size_t *source_parent = ARENA_ALLOC(arena,run->n_charts*sizeof(size_t));
    double *stitched = ARENA_CALLOC(arena,run->n_charts ? run->n_charts : 1,sizeof(double));
    for (size_t c = 0; c < run->n_charts; c++) parent[c] = source_parent[c] = c;
    VesSha256 obligation_hash; VesSha256_init(&obligation_hash);
    /* (2026-11-18, lqa22; the user's yes of 11-18, relayed by vesuvius-c-fd, to "count every seam where the second pass
     * splits a chart ... so an open one is always a recorded tear") A contact-split pair is the two parts of ONE source
     * chart (asm_contact_split.h): its seam is certain whatever a gate said about its length.  A pair's seam that is not
     * required (the seam-length or the isometry gate rejected it: placement evidence only), does not pass and whose two
     * parts end in different continuity components is an OPEN seam of the sheet that no ledger held (PHerc0358 42^3 slab
     * a: 1,827 of 16,804 pairs, 44,029 vox).  The audit records it as a tear of kind contact_split_open: it leaves the
     * obligations like every tear, and is counted in torn_seams / torn_length and apart (torn_split_open).  The relation
     * is not changed -- the stored run and what later stages read stay as they were (the grow-join takes ASM_REL_TORN
     * relations as join records: flagging these would change its input). */
    uint8_t *split_open = ARENA_CALLOC(arena,run->n_rels ? run->n_rels : 1,1);   /* 1 a candidate, 2 recorded below */
    uint8_t *pair_seen = ARENA_CALLOC(arena,run->n_charts ? run->n_charts : 1,1);   /* (lqa23) a child whose pair relation the field holds */
    for (size_t s = 0; s < f->n_seams; s++) {
        const AsmFieldSeam *seam = f->seams+s; AsmSeamMeasure m; AsmField_seam(f,s,f->uv,&m);
        st->obligations++; if (m.pass) st->passing_seams++; else st->unresolved_seams++;
        int pair = seam->a != seam->b && seam->relation < run->n_rels && AsmContactSplit_pair(run,run->rels+seam->relation);
        if (pair) pair_seen[aa_split_child(run,run->rels+seam->relation)] = 1;
        if (pair && !m.pass && !seam->required) split_open[seam->relation] = 1;
        if (m.pass) { stitched[seam->a] += m.mass; stitched[seam->b] += m.mass; }
        if(seam->required){
            st->repair_obligations++;
            source_parent[aa_root(source_parent,seam->a)] = aa_root(source_parent,seam->b);
            if(m.pass){st->passing_repair_seams++;parent[aa_root(parent,seam->a)]=aa_root(parent,seam->b);}
            else {
                st->unresolved_repair_seams++;
                /* Missing material belongs in coverage; an unmeasurable
                 * seam between represented charts remains a real failure. */
                if(f->vertex_offset[seam->a]!=SIZE_MAX && f->vertex_offset[seam->b]!=SIZE_MAX)
                    st->unresolved_present_repair_seams++;
                else st->unresolved_missing_repair_seams++;
            }
        }
        if (fprintf(seams,"%zu,%d,%d,%zu,%zu,%zu,%.17g,%.17g,%.17g,%d,%d,%d,%d,%d,%d,%u,%d\n",seam->relation,seam->a,seam->b,seam->count,m.observations,m.invalid,m.mass,m.support,m.rms,seam->complete,seam->parity,seam->source_run,m.pass,seam->required,!!(run->rels[seam->relation].continuity&ASM_CONT_RECONSTRUCTED),run->rels[seam->relation].flags,seam->original_cut) < 0) io = 0;
        /* Hash explicit fields, excluding C struct padding. Frozen rows bind
         * the original physical witness data used by this exact audit. */
        uint64_t ids[4] = {(uint64_t)seam->relation,(uint64_t)seam->a,(uint64_t)seam->b,(uint64_t)seam->count};
        VesSha256_update(&obligation_hash,ids,sizeof ids);
        const AsmRelation *original = run->rels+seam->relation;
        VesSha256_update(&obligation_hash,&original->flags,sizeof original->flags);
        VesSha256_update(&obligation_hash,&original->continuity,sizeof original->continuity);
        VesSha256_update(&obligation_hash,&seam->required,sizeof seam->required);
        for (size_t k = 0; k < seam->count; k++) {
            const AsmCorr *observation = run->corr+(size_t)original->corr_first+k;
            VesSha256_update(&obligation_hash,&observation->va,sizeof observation->va);
            VesSha256_update(&obligation_hash,&observation->vb,sizeof observation->vb);
            VesSha256_update(&obligation_hash,observation->gap_a,sizeof observation->gap_a);
            VesSha256_update(&obligation_hash,observation->gap_b,sizeof observation->gap_b);
            VesSha256_update(&obligation_hash,&observation->valid,sizeof observation->valid);
            VesSha256_update(&obligation_hash,&observation->run,sizeof observation->run);
            const AsmTrim *trim[2] = {&observation->trim_a,&observation->trim_b};
            for (int side = 0; side < 2; side++) {
                VesSha256_update(&obligation_hash,&trim[side]->valid,sizeof trim[side]->valid);
                VesSha256_update(&obligation_hash,&trim[side]->face,sizeof trim[side]->face);
                VesSha256_update(&obligation_hash,trim[side]->inverse,sizeof trim[side]->inverse);
            }
            const AsmWitness *w = f->witness+seam->first+k;
            VesSha256_update(&obligation_hash,w->vertex,sizeof w->vertex); VesSha256_update(&obligation_hash,w->coefficient,sizeof w->coefficient);
            VesSha256_update(&obligation_hash,&w->weight,sizeof w->weight); VesSha256_update(&obligation_hash,&w->valid,sizeof w->valid);
        }
    }
    VesSha256_hex(&obligation_hash,st->obligations_digest);
    double *connected = ARENA_CALLOC(arena,run->n_charts,sizeof(double));
    for (size_t c = 0; c < run->n_charts; c++) if (f->vertex_offset[c] != SIZE_MAX) connected[aa_root(parent,c)] += area[c];
    for (size_t c = 0; c < run->n_charts; c++) if (connected[c] > 0) { st->continuity_components++; st->largest_connected_area = fmax(st->largest_connected_area,connected[c]); }
    /* A crop can contain unrelated arcs of the same sheet. Measure the
     * retained continuity inside each recorded source region, including
     * breaks across missing charts, rather than demanding nonexistent joins
     * between arcs. The complete original source ledger remains unchanged. */
    double *possible = ARENA_CALLOC(arena,run->n_charts,sizeof(double));
    double *region_largest = ARENA_CALLOC(arena,run->n_charts,sizeof(double));
    size_t *region_parts = ARENA_CALLOC(arena,run->n_charts,sizeof(size_t));
    for(size_t c=0;c<run->n_charts;c++) {
        size_t root=aa_root(source_parent,c);
        possible[root]+=original_chart_area[c];
        if(connected[c]>0){region_parts[root]++;region_largest[root]=fmax(region_largest[root],connected[c]);}
    }
    for(size_t c=0;c<run->n_charts;c++){
        st->source_regions+=possible[c]>0;
        st->largest_possible_connected_area=fmax(st->largest_possible_connected_area,possible[c]);
        st->represented_source_regions+=region_parts[c]>0;
        st->fractured_source_regions+=region_parts[c]>1;
        st->source_region_connected_area+=region_largest[c];
    }
    /* Recorded tears (ASM_REL_TORN) are no obligations and the regions above
     * are measured across them. Ledger every tear, and measure the source
     * regions again with the torn seams joined, so what the tears split stays
     * visible beside the qualification. */
    {
        snprintf(path,sizeof path,"%s/stage7_tears.csv",dir); FILE *tears = fopen(path,"wb"); if (!tears) goto done;
        io &= fprintf(tears,"relation,chart_a,chart_b,kind,seam_length,chart_a_placed,chart_b_placed\n") >= 0;
        size_t *untorn = ARENA_ALLOC(arena,run->n_charts*sizeof(size_t));
        for (size_t c = 0; c < run->n_charts; c++) untorn[c] = aa_root(source_parent,c);
        for (size_t i = 0; i < run->n_rels; i++) {
            const AsmRelation *r = run->rels+i; int torn = AsmField_relation_torn(r);
            if (!torn && !split_open[i]) continue;
            if (r->a < 0 || r->b < 0) continue;
            size_t a = (size_t)r->a, b = (size_t)r->b; if (a >= run->n_charts || b >= run->n_charts) continue;
            int pa = f->vertex_offset[a] != SIZE_MAX, pb = f->vertex_offset[b] != SIZE_MAX;
            int pair = a != b && AsmContactSplit_pair(run,r);   /* (lqa23) */
            if (!torn) {   /* (lqa22) an unrequired contact-split pair: open unless its parts are in one component */
                if (pa && pb && aa_root(parent,a) == aa_root(parent,b)) continue;
                split_open[i] = 2; st->torn_split_open++; st->torn_split_open_length += r->seam_len;
                st->obligations--; st->unresolved_seams--;   /* a tear is no obligation */
            } else if (pair) {   /* (lqa23) a torn pair relation: its own line */
                pair_seen[aa_split_child(run,r)] = 1; st->torn_split_required++; st->torn_split_required_length += r->seam_len;
            }
            st->torn_seams++; st->torn_length += r->seam_len;
            if (a == b) st->torn_cuts++; else if (pa && pb) st->torn_between_pieces++;
            untorn[aa_root(untorn,a)] = aa_root(untorn,b);
            io &= fprintf(tears,"%zu,%d,%d,%s,%.17g,%d,%d\n",i,r->a,r->b,
                          !torn ? "contact_split_open" : pair ? "contact_split_torn" : a == b ? "intrachart_cut" : "between_charts",
                          r->seam_len,pa,pb) >= 0;
        }
        /* (2026-11-18, lqa23; the user's answers of 11-18: every seam where the second pass splits a chart counts, and the
         * splits with no relation and the trims are counted "on their own line") A contact-split child with no relation to
         * the chart it was split from that the field holds or tears -- none at all, or one a gate rejected -- placed in
         * another component than that chart: an open split seam no relation carries.  It is recorded as a tear of kind
         * contact_split_unrelated, its length the 3-D cut between the two (AsmContactSplit_cut); a child that shares no edge
         * with its chart has no seam.  A trim child (ASM_CHART_TRIM_CHILD: faces the layer assembly's overlap trim moved off
         * a chart, its own piece) is counted and measured on its own line (stage7_trims.csv) and is never a tear. */
        snprintf(path,sizeof path,"%s/stage7_trims.csv",dir); FILE *trims = fopen(path,"wb"); if (!trims) { fclose(tears); goto done; }
        io &= fprintf(trims,"child,parent,faces,area,placed,cut_edges,cut_length\n") >= 0;
        size_t *n_rel = ARENA_CALLOC(arena,run->n_charts ? run->n_charts : 1,sizeof *n_rel), bare = 0;
        for (size_t i = 0; i < run->n_rels; i++) {
            const AsmRelation *r = run->rels+i;
            if (r->a >= 0 && (size_t)r->a < run->n_charts) n_rel[r->a]++;
            if (r->b >= 0 && (size_t)r->b < run->n_charts && r->b != r->a) n_rel[r->b]++;
        }
        for (size_t c = 0; c < run->n_charts; c++) {
            const AsmChart *C = run->charts+c;
            if (!(C->flags & ASM_CHART_CONTACT_CHILD) || C->parent < 0 || (size_t)C->parent >= run->n_charts || (size_t)C->parent == c) continue;
            size_t p = (size_t)C->parent, edges = 0; double cut = 0;
            int pc = f->vertex_offset[c] != SIZE_MAX, pp = f->vertex_offset[p] != SIZE_MAX;
            if (C->flags & ASM_CHART_TRIM_CHILD) {
                AsmContactSplit_cut(arena,C,run->charts+p,&edges,&cut);
                st->trim_children++; st->trim_placed += (size_t)pc; st->trim_area += original_chart_area[c]; st->trim_cut_length += cut;
                io &= fprintf(trims,"%zu,%zu,%zu,%.17g,%d,%zu,%.17g\n",c,p,C->nf,original_chart_area[c],pc,edges,cut) >= 0;
                continue;
            }
            st->split_children++; bare += !n_rel[c];
            if (pair_seen[c] || !pc || !pp || aa_root(parent,c) == aa_root(parent,p)) continue;
            AsmContactSplit_cut(arena,C,run->charts+p,&edges,&cut);
            if (!edges) continue;
            st->torn_split_unrelated++; st->torn_split_unrelated_length += cut;
            st->torn_seams++; st->torn_length += cut; st->torn_between_pieces++;
            untorn[aa_root(untorn,c)] = aa_root(untorn,p);
            io &= fprintf(tears,"-1,%zu,%zu,contact_split_unrelated,%.17g,1,1\n",p,c,cut) >= 0;
        }
        if (fclose(trims)) io = 0;
        if (bare && !st->trim_children)
            fprintf(stderr,"[assemble audit] note (lqa23): %zu contact children have no relation at all and the run marks no trim child. A layer "
                    "assembly made before lqa23 needs its trim count (--audit-checkpoint proposal.asr dir trim_children), or its trims are "
                    "counted as split tears\n",bare);
        if (fclose(tears)) io = 0;
        double *largest = ARENA_CALLOC(arena,run->n_charts,sizeof(double)), *whole = ARENA_CALLOC(arena,run->n_charts,sizeof(double));
        size_t *parts = ARENA_CALLOC(arena,run->n_charts,sizeof(size_t));
        for (size_t c = 0; c < run->n_charts; c++) {
            size_t root = aa_root(untorn,c); whole[root] += original_chart_area[c];
            if (connected[c] > 0) { parts[root]++; largest[root] = fmax(largest[root],connected[c]); }
        }
        for (size_t c = 0; c < run->n_charts; c++) {
            st->untorn_source_regions += whole[c] > 0; st->untorn_fractured_source_regions += parts[c] > 1;
            st->untorn_source_region_connected_area += largest[c];
        }
    }
    {
        snprintf(path,sizeof path,"%s/stage7_border.csv",dir); FILE *border = fopen(path,"wb");
        int bad = !border || aa_border(arena,run,f,stitched,st,border);
        if (border && fclose(border)) bad = 1;
        if (bad) goto done;
    }
    if (tile) { if (aal_field_digest(f,st->field_digest)) goto done; }
    else {
        VesSha256 hash; VesSha256_init(&hash);
        uint64_t dimensions[2] = {(uint64_t)f->nv,(uint64_t)f->nf}; VesSha256_update(&hash,dimensions,sizeof dimensions);
        if (f->nv) { VesSha256_update(&hash,f->xyz,3*f->nv*sizeof(float)); VesSha256_update(&hash,f->uv,2*f->nv*sizeof(double)); }
        if (f->nf) { VesSha256_update(&hash,f->faces,3*f->nf*sizeof(int32_t)); VesSha256_update(&hash,f->face_chart,f->nf*sizeof(int32_t)); }
        VesSha256_hex(&hash,st->field_digest);
    }
    if (!io) goto done;
    if (fclose(metric)) { metric = NULL; goto done; } metric = NULL;
    if (fclose(contacts)) { contacts = NULL; goto done; } contacts = NULL;
    if (fclose(seams)) { seams = NULL; goto done; } seams = NULL;
    if (fclose(charts)) { charts = NULL; goto done; } charts = NULL;
    st->complete = 1;
    st->legacy_geometry_qualified = st->source_preserved && st->faces > 0 && !st->invalid_faces && !st->strict_bad_faces &&
        !st->bad_metric_charts && st->contacts_complete && !st->overlapping_pairs && !st->unresolved_seams &&
        st->represented_area >= .90*st->source_area && st->largest_connected_area >= .99*st->represented_area;
    st->geometry_qualified = st->source_preserved && st->faces > 0 && !st->invalid_faces && !st->accepted_metric_bad_faces &&
        !st->accepted_metric_bad_charts && st->contacts_complete && !st->overlapping_pairs && !st->unresolved_present_repair_seams &&
        st->represented_area >= .85*st->source_area && st->source_region_connected_area >= .99*st->represented_area;
    if (st->sigma_min == DBL_MAX) st->sigma_min = 0;
    snprintf(path,sizeof path,"%s/stage7_audit.json",dir); summary = fopen(path,"wb"); if (!summary) goto done;
    int wrote = fprintf(summary,
        "{\n  \"schema\":\"native-original-field-v2\",\n  \"audit_complete\":true,\n  \"geometry_qualified\":%s,\n"
        "  \"chart_min_area_within10_fraction\":%.2f,\n"
        "  \"whole_scroll_qualified\":false,\n  \"material_identity_review\":\"Geometry alone does not establish CT material identity\",\n"
        "  \"source_preserved\":%s,\n  \"source_faces\":%zu,\n  \"accounted_source_faces\":%zu,\n  \"represented_source_faces\":%zu,\n"
        "  \"absent_source_faces\":%zu,\n  \"multiply_owned_source_faces\":%zu,\n  \"foreign_faces\":%zu,\n  \"altered_source_vertices\":%zu,\n"
        "  \"refined_charts\":%zu,\n  \"refined_extra_faces\":%zu,\n"
        "  \"source_area\":%.17g,\n  \"represented_area\":%.17g,\n  \"excluded_area\":%.17g,\n  \"unplaced_area\":%.17g,\n  \"missing_area\":%.17g,\n"
        "  \"coverage\":%.17g,\n  \"placed_charts\":%zu,\n  \"unplaced_charts\":%zu,\n  \"excluded_charts\":%zu,\n  \"audited_faces\":%zu,\n"
        "  \"invalid_faces\":%zu,\n  \"strict_bad_faces\":%zu,\n  \"bad_metric_charts\":%zu,\n  \"sigma_min\":%.17g,\n  \"sigma_max\":%.17g,\n"
        "  \"accepted_metric_bad_faces\":%zu,\n  \"accepted_metric_bad_charts\":%zu,\n  \"connection_metric_charts\":%zu,\n  \"connection_metric_ratio\":%.17g,\n"
        "  \"metric_policy\":\"per-chart declared bound; within10, within25 and strict_bad remain historical\",\n"
        "  \"within10_area\":%.17g,\n  \"within25_area\":%.17g,\n  \"contact_walk_complete\":%s,\n  \"contact_leaf_pairs\":%zu,\n  \"contact_leaf_pair_budget\":%zu,\n"
        "  \"unmeasured_contact_pairs\":%zu,\n"
        "  \"overlapping_triangle_pairs\":%zu,\n  \"self_overlapping_pairs\":%zu,\n  \"overlap_area_sum\":%.17g,\n"
        "  \"obligations\":%zu,\n  \"passing_seams\":%zu,\n  \"unresolved_seams\":%zu,\n  \"continuity_components\":%zu,\n  \"largest_connected_area\":%.17g,\n"
        "  \"repair_obligations\":%zu,\n  \"passing_repair_seams\":%zu,\n  \"unresolved_repair_seams\":%zu,\n  \"continuity_graph\":\"Passing selected repair obligations; deferred proposals remain separately audited\",\n"
        "  \"contact_tolerance_vox\":%.17g,\n  \"contact_policy\":\"%s\",\n  \"metric_singular_value_roundoff\":%.17g,\n  \"seam_rms_limit_vox\":%.17g,\n  \"seam_support_limit_vox\":%.17g,\n  \"minimum_supported_seam_mass_fraction\":0.9,\n"
        "  \"original_mesh_cut_requires_exact_source_edge\":true,\n  \"original_mesh_cut_endpoint_count\":2,\n  \"original_mesh_cut_supported_mass_fraction\":1,\n"
        "  \"qualification_contract\":\"85%% original area, continuity within recorded source regions, all represented required seams\",\n"
        "  \"minimum_coverage\":0.85,\n  \"minimum_source_region_coherence\":0.99,\n"
        "  \"legacy_geometry_qualified\":%s,\n  \"source_regions\":%zu,\n  \"represented_source_regions\":%zu,\n  \"fractured_source_regions\":%zu,\n"
        "  \"largest_possible_connected_area\":%.17g,\n  \"source_region_connected_area\":%.17g,\n  \"source_region_coherence\":%.17g,\n"
        "  \"unresolved_present_repair_seams\":%zu,\n  \"unresolved_missing_repair_seams\":%zu,\n"
        "  \"tear_policy\":\"recorded tears (stage7_tears.csv) are no obligations; source regions are measured across them and without them\",\n"
        "  \"torn_seams\":%zu,\n  \"torn_intrachart_cuts\":%zu,\n  \"torn_seams_between_pieces\":%zu,\n  \"torn_seam_length\":%.17g,\n"
        "  \"torn_contact_split_open\":%zu,\n  \"torn_contact_split_open_length\":%.17g,\n"
        "  \"torn_contact_split_required\":%zu,\n  \"torn_contact_split_required_length\":%.17g,\n"
        "  \"torn_contact_split_unrelated\":%zu,\n  \"torn_contact_split_unrelated_length\":%.17g,\n"
        "  \"contact_split_children\":%zu,\n"
        "  \"trim_policy\":\"trim children (the layer assembly's overlap trims) are counted on their own line, never as tears\",\n"
        "  \"trim_children\":%zu,\n  \"trim_children_placed\":%zu,\n  \"trim_children_area\":%.17g,\n  \"trim_cut_length\":%.17g,\n"
        "  \"untorn_source_regions\":%zu,\n  \"untorn_fractured_source_regions\":%zu,\n  \"untorn_source_region_coherence\":%.17g,\n"
        "  \"border_policy\":\"placed charts' UV boundary length less the arc length of passing seams on each side\",\n"
        "  \"boundary_length_vox\":%.17g,\n  \"stitched_boundary_length_vox\":%.17g,\n  \"border_length_vox\":%.17g,\n  \"border_per_sqrt_area\":%.17g,\n"
        "  \"source_decoded_sha256\":\"%s\",\n  \"field_sha256\":\"%s\",\n  \"obligations_sha256\":\"%s\"\n}\n",
        st->geometry_qualified ? "true":"false",ASM_CHART_WITHIN10_MIN_FRACTION,st->source_preserved ? "true":"false",st->source_faces,st->accounted_faces,st->represented_faces,
        st->absent_faces,st->multiply_owned_faces,st->foreign_faces,st->altered_vertices,st->refined_charts,st->refined_extra_faces,
        st->source_area,st->represented_area,st->excluded_area,st->unplaced_area,st->missing_area,
        st->source_area > 0 ? st->represented_area/st->source_area : 0,st->placed_charts,st->unplaced_charts,st->excluded_charts,st->faces,
        st->invalid_faces,st->strict_bad_faces,st->bad_metric_charts,st->sigma_min,st->sigma_max,
        st->accepted_metric_bad_faces,st->accepted_metric_bad_charts,st->connection_metric_charts,(double)ASM_CONNECTION_METRIC_RATIO,
        st->within10_area,st->within25_area,
        st->contacts_complete ? "true":"false",st->contact_leaf_pairs,st->contact_leaf_pair_budget,st->unmeasured_contact_pairs,
        st->overlapping_pairs,st->self_overlapping_pairs,st->overlap_area,st->obligations,st->passing_seams,st->unresolved_seams,st->continuity_components,st->largest_connected_area,
        st->repair_obligations,st->passing_repair_seams,st->unresolved_repair_seams,AsmContacts_material_tolerance(),AsmContacts_material_policy(),(double)ASM_METRIC_ROUNDOFF,
        (double)ASM_SEAM_TOLERANCE_VOX,(double)ASM_SEAM_TOLERANCE_VOX,
        st->legacy_geometry_qualified ? "true":"false",st->source_regions,st->represented_source_regions,st->fractured_source_regions,
        st->largest_possible_connected_area,st->source_region_connected_area,
        st->represented_area>0 ? st->source_region_connected_area/st->represented_area : 0,
        st->unresolved_present_repair_seams,st->unresolved_missing_repair_seams,
        st->torn_seams,st->torn_cuts,st->torn_between_pieces,st->torn_length,
        st->torn_split_open,st->torn_split_open_length,
        st->torn_split_required,st->torn_split_required_length,st->torn_split_unrelated,st->torn_split_unrelated_length,
        st->split_children,st->trim_children,st->trim_placed,st->trim_area,st->trim_cut_length,
        st->untorn_source_regions,st->untorn_fractured_source_regions,
        st->represented_area>0 ? st->untorn_source_region_connected_area/st->represented_area : 0,
        st->boundary_length,st->stitched_length,st->border_length,
        st->represented_area>0 ? st->border_length/sqrt(st->represented_area) : 0,
        st->source_digest,st->field_digest,st->obligations_digest) >= 0;
    if (fclose(summary)) wrote = 0;
    if (!wrote) { st->complete = 0; goto done; }
    char overlaps[96];
    if (st->contacts_complete) snprintf(overlaps,sizeof overlaps,"%zu overlaps",st->overlapping_pairs);
    else if (st->unmeasured_contact_pairs) snprintf(overlaps,sizeof overlaps,"overlaps UNMEASURED (%zu pair(s) could not be tested; %zu found)",st->unmeasured_contact_pairs,st->overlapping_pairs);
    else snprintf(overlaps,sizeof overlaps,"overlaps UNMEASURED (contact walk stopped at %zu leaf pairs, budget %zu)",st->contact_leaf_pairs,st->contact_leaf_pair_budget);
    fprintf(stderr,"[assemble audit] complete: %zu/%zu source faces represented (%.3f%% area), %zu invalid, %zu strict metric failures, %s, seams %zu/%zu, %zu continuity components; geometry %s\n",
        st->represented_faces,st->source_faces,st->source_area > 0 ? 100*st->represented_area/st->source_area : 0,st->invalid_faces,st->strict_bad_faces,
        overlaps,st->passing_seams,st->obligations,st->continuity_components,st->geometry_qualified ? "PASS":"UNQUALIFIED");
    fprintf(stderr,"[assemble audit] border %.0f vox (%.2f per sqrt area): boundary %.0f vox, %.0f stitched by passing seams\n",
        st->border_length,st->represented_area>0 ? st->border_length/sqrt(st->represented_area) : 0,st->boundary_length,st->stitched_length);
    if (st->torn_seams)
        fprintf(stderr,"[assemble audit] recorded tears: %zu (%zu inside charts, %zu between placed pieces, %.1f vox); %zu of %zu source regions fractured without them\n",
            st->torn_seams,st->torn_cuts,st->torn_between_pieces,st->torn_length,st->untorn_fractured_source_regions,st->untorn_source_regions);
    if (st->torn_split_open)
        fprintf(stderr,"[assemble audit] of the tears, %zu (%.1f vox) are open seams of contact-split pairs that no relation required, recorded by "
                "the audit (lqa22; kind contact_split_open): the relations are unchanged\n",st->torn_split_open,st->torn_split_open_length);
    if (st->split_children || st->trim_children)
        fprintf(stderr,"[assemble audit] split seams (lqa23): %zu contact-split children; recorded as tears: %zu torn relations (%.1f vox), %zu "
                "open seams no relation required (%.1f vox), %zu open seams with no usable relation (%.1f vox of cut); trim children, on their "
                "own line and not tears: %zu (%.0f vox^2, %zu placed), %.1f vox of cut\n",st->split_children,st->torn_split_required,
                st->torn_split_required_length,st->torn_split_open,st->torn_split_open_length,st->torn_split_unrelated,
                st->torn_split_unrelated_length,st->trim_children,st->trim_area,st->trim_placed,st->trim_cut_length);
    tp[5] = ves_clock_sec() - tp0;
    fprintf(stderr,"[assemble audit] seconds: source %.1f, field and contact tree %.1f, export readback %.1f, face metrics %.1f, contact walk %.1f, seams and report %.1f\n",
        tp[0],tp[1],tp[2],tp[3],tp[4],tp[5]);
    status = 0;
done:
    if (metric) fclose(metric); if (contacts) fclose(contacts); if (seams) fclose(seams); if (charts) fclose(charts);
    free(window); Arena_dispose(&arena); return status;
}

int AsmAudit_run(const AsmRun *run,const char *dir,AsmAuditStats *out)
{ return aa_run(run,dir,out,0,0); }

int AsmAudit_existing(const AsmRun *run,const char *dir,AsmAuditStats *out)
{ return aa_run(run,dir,out,1,0); }

int AsmAudit_checkpoint(const AsmRun *run,const char *dir,AsmAuditStats *out)
{ return AsmAudit_checkpoint_team(run,dir,out,0); }

int AsmAudit_checkpoint_team(const AsmRun *run,const char *dir,AsmAuditStats *out,int workers)
{
    int repaired=0;
    for(size_t c=0;c<run->n_charts;c++)if(run->charts[c].placed_uv)repaired=1;
    if(repaired){
        /* Export needs only committed coordinates. The independent audit
         * below constructs its own metric/seam/contact field once. */
        if(AsmField_write_run(run,dir))return -1;
    }
    return aa_run(run,dir,out,0,workers);
}

static int aa_sidecar(const char *dir, const char *stem, const char *suffix, const int32_t *expected, size_t n)
{
    char path[2048]; snprintf(path,sizeof path,"%s/%s_%s.i32",dir,stem,suffix);
    FILE *fp = fopen(path,"rb"); if (!fp) return -1; int ok = 1; int32_t data[8192];
    for (size_t at = 0; at < n;) {
        size_t take = n-at > 8192 ? 8192 : n-at;
        if (fread(data,sizeof(int32_t),take,fp) != take || memcmp(data,expected+at,take*sizeof(int32_t))) { ok = 0; break; }
        at += take;
    }
    if (fgetc(fp) != EOF || ferror(fp)) ok = 0; if (fclose(fp)) ok = 0; return ok ? 0 : -1;
}

int AsmAudit_encoded(Arena_T arena, const char *dir, const char *stem,
                      const float *xyz, const double *uv, size_t nv,
                      const int32_t *faces, size_t nf, const int32_t *chart,
                      const int32_t *component, const int32_t *cube)
{
    Arena_Mark mark = Arena_save(arena); char path[2048]; MeshBinData actual = {0}; int rc = -1;
    snprintf(path,sizeof path,"%s/%s_roundtrip.json",dir,stem); FILE *report = fopen(path,"wb"); if (!report) return -1;
    snprintf(path,sizeof path,"%s/%s.vmesh",dir,stem);
    int exact = MeshBin_read_precise_arena(arena,path,&actual) == 0 && actual.nv == nv && actual.nf == nf && actual.uv64 &&
        !memcmp(xyz,actual.verts,3*nv*sizeof(float)) && !memcmp(uv,actual.uv64,2*nv*sizeof(double)) && !memcmp(faces,actual.faces,3*nf*sizeof(int32_t));
    exact = exact && !aa_sidecar(dir,stem,"chart",chart,nv) && !aa_sidecar(dir,stem,"component",component,nv) &&
        !aa_sidecar(dir,stem,"material_identity",component,nv) && !aa_sidecar(dir,stem,"cube",cube,nv);
    AsmContactStats contacts = {0}; char digest[65] = ""; int walk_complete = 0;
    if (exact) {
        AsmContacts *q = AsmContacts_new(arena,nv,actual.faces,nf,actual.uv64,AsmContacts_material_tolerance());
        if (q && strcmp(stem,"sheet_extras") == 0) {
            int32_t *frames = ARENA_ALLOC(arena,nf*sizeof(int32_t));
            for (size_t t = 0; t < nf; t++) {
                frames[t] = component[actual.faces[3*t]];
                if (frames[t] != component[actual.faces[3*t+1]] || frames[t] != component[actual.faces[3*t+2]]) { exact = 0; break; }
            }
            AsmContacts_separate_frames(q,frames);
        }
        if (exact && q) {
            /* the exact readback is what this audit certifies; a contact walk that stops at its
             * budget (a stacked sheet) leaves the overlaps UNMEASURED, recorded below */
            int contact_rc = AsmContacts_measure(q,actual.uv64,NULL,NULL,NULL,&contacts);
            if (contact_rc == 0 || contact_rc == -2) { aa_digest(actual.uv64,2*nv*sizeof(double),digest); rc = 0; walk_complete = contact_rc == 0 && !contacts.unmeasured; }
            if (contact_rc == -2) { contacts.pairs = 0; contacts.area = 0; }
        }
    }
    if (fprintf(report,"{\"audit_complete\":%s,\"exact_mesh_and_provenance\":%s,\"vertices\":%zu,\"faces\":%zu,\"contact_walk_complete\":%s,\"overlapping_triangle_pairs\":%zu,\"unmeasured_contact_pairs\":%zu,\"overlap_area_sum\":%.17g,\"encoded_uv_sha256\":\"%s\",\"coordinate_scope\":\"%s\"}\n",
        rc == 0 ? "true":"false",exact ? "true":"false",nv,nf,walk_complete ? "true":"false",contacts.pairs,contacts.unmeasured,contacts.area,digest,
        strcmp(stem,"sheet_extras") == 0 ? "independent unregistered component frames":"shared global sheet frame") < 0) rc = -1;
    if (fclose(report)) rc = -1; Arena_restore(arena,mark); return rc;
}

/* (2026-11-05) One chart of two faces: the face under test, whose flattening is isometric (its uv copy the rest triangle),
 * placed at offset in both coordinates and stretched by `stretch` along its first edge (singular values {stretch, 1}), and
 * an isometric companion of legs 8 beside it, so the face under test is a sliver of the chart's area as in a real chart
 * (the chart-level 90%/99% area tests keep the nominal band); audited. */
static int aa_precision_case(const char *dir, const float *xyz, const float *uv, double stretch, double offset, AsmAuditStats *st)
{
    char path[1200]; snprintf(path,sizeof path,"%s/precision.vmesh",dir);
    float x[18], u[12]; double placed[12];
    int32_t faces[] = {0,1,2, 3,4,5}, vid[] = {0,1,2,3,4,5};
    const float companion_xyz[] = {100,0,0, 108,0,0, 100,8,0}, companion_uv[] = {0,0, 8,0, 0,8};
    for (int k = 0; k < 9; k++) { x[k] = xyz[k]; x[9+k] = companion_xyz[k]; }
    for (int k = 0; k < 6; k++) { u[k] = uv[k]; u[6+k] = companion_uv[k]; }
    for (int k = 0; k < 3; k++) {
        placed[2*k] = offset+stretch*(double)uv[2*k]; placed[2*k+1] = offset+(double)uv[2*k+1];
        placed[6+2*k] = offset+20+(double)companion_uv[2*k]; placed[6+2*k+1] = offset+(double)companion_uv[2*k+1];
    }
    Arena_T arena = Arena_new(); AsmRun run = {0}; AsmChart ch = {0}; MeshPileEntry pile = {0};
    snprintf(pile.path,sizeof pile.path,"%s",path); run.arena=arena; run.charts=&ch; run.n_charts=1; run.pile=&pile; run.n_cubes=1;
    ch.id=0; ch.parent=-1; ch.cube=0; ch.nv=6; ch.nf=2; ch.faces=faces; ch.xyz=x; ch.vid=vid; ch.uv=u;
    ch.placed=1; ch.placement_state=ASM_PLACE_ROOT; ch.placed_uv=placed;
    int rc = MeshBin_write(path,x,6,faces,2,NULL) || AsmAudit_checkpoint(&run,dir,st);
    Arena_dispose(&arena); return rc;
}

/* (2026-11-05) The qualification's measurement precision (AsmMetric_placement_roundoff), both sides. The PHerc1203 crop's
 * needle (chart 45843 face 3949: L 0.313629, along -0.265841, h 0.000186125 vox) at the crop's |uv| ~7e4, stretched to
 * sigma_max 1.25 + 8e-8, is qualified (its own precision 2.5e-6; before this rule it was a strict failure); the same needle
 * at 1.2501 is not; neither is a well-shaped face at 1.25 + 8e-8 (its precision ~2e-9 is below ASM_METRIC_ROUNDOFF), nor
 * the needle at 1.25 + 8e-8 near the origin, where its coordinates are precise. */
static int aa_precision_control(void)
{
    int fails = 0; char dir[1024]; AsmAuditStats st;
    if (ves_selftest_dir(dir,sizeof dir,"asm_native_audit_precision")) return 1;
    const float needle_xyz[] = {0,0,0, .313629f,0,0, -.265841f,.000186125f,0}, needle_uv[] = {0,0, .313629f,0, -.265841f,.000186125f};
    const float plain_xyz[] = {0,0,0, .3f,0,0, .15f,.26f,0}, plain_uv[] = {0,0, .3f,0, .15f,.26f};
    const double away = 69793, edge = 1.25+8e-8;
    /* case: face, stretch, offset, expected qualified (a qualified run has no strict or accepted metric failure; an
     * unqualified one has exactly one of each) */
    const struct { const char *name; const float *xyz, *uv; double stretch, offset; int qualified; } cases[] = {
        {"needle, isometric, at |uv| 7e4", needle_xyz, needle_uv, 1, away, 1},
        {"needle at 1.25 + 8e-8, at |uv| 7e4 (round-off)", needle_xyz, needle_uv, edge, away, 1},
        {"needle at 1.2501, at |uv| 7e4 (a violation)", needle_xyz, needle_uv, 1.2501, away, 0},
        {"well-shaped face at 1.25 + 8e-8, at |uv| 7e4", plain_xyz, plain_uv, edge, away, 0},
        {"needle at 1.25 + 8e-8, at the origin", needle_xyz, needle_uv, edge, 0, 0},
    };
    for (size_t c = 0; c < sizeof cases/sizeof *cases; c++) {
        int rc = aa_precision_case(dir,cases[c].xyz,cases[c].uv,cases[c].stretch,cases[c].offset,&st);
        size_t want = cases[c].qualified ? 0 : 1;
        if (rc || st.geometry_qualified != cases[c].qualified || st.strict_bad_faces != want || st.accepted_metric_bad_faces != want ||
            (cases[c].stretch > 1.25 && !(st.sigma_max > 1.25+ASM_METRIC_ROUNDOFF))) {
            fprintf(stderr,"  audit metric precision: case \"%s\" failed: rc %d, qualified %d, strict %zu, accepted %zu, sigma %.12g..%.12g\n",
                    cases[c].name,rc,st.geometry_qualified,st.strict_bad_faces,st.accepted_metric_bad_faces,st.sigma_min,st.sigma_max);
            fails++;
        }
    }
    /* the bound itself, against the crop's needle measured in its run: 2.46e-6 */
    AsmMetricFace needle = {.313629,-.265841,.000186125,0};
    double precision = AsmMetric_placement_roundoff(&needle,69792.9);
    if (!(precision > 2.4e-6 && precision < 2.5e-6) || AsmMetric_in_band_measured(1,1.2501,.75,1.25,precision) ||
        !AsmMetric_in_band_measured(1,1.2500000915,.75,1.25,precision) || AsmMetric_in_band_measured(1,1.2500000915,.75,1.25,0)) fails++;
    if (!fails) ves_selftest_clean(dir);
    fprintf(stderr,"  audit metric precision (round-off at the band edge passes, a real violation fails): %s (%d failures)\n",
            fails ? "FAIL":"ok",fails);
    return fails;
}

/* (2026-11-18, lqa23) two source triangles sharing an edge, each its own chart, placed apart: as a contact-split pair with
 * no relation the shared edge is an open split seam, recorded as a tear of kind contact_split_unrelated with the edge's
 * 3-D length; flagged as a trim child it is counted on its own line and is no tear; not a contact child, nothing */
static int aa_selftest_split_seams(const char *dir)
{
    int fails = 0; char path[1200];
    snprintf(path,sizeof path,"%s/split.vmesh",dir);
    float xyz[] = {0,0,0, 8,0,0, 0,8,0, 8,8,0};
    int32_t faces[] = {0,1,2, 1,3,2};
    float xa[] = {0,0,0, 8,0,0, 0,8,0}, xb[] = {8,0,0, 8,8,0, 0,8,0};
    float ua[] = {0,0, 8,0, 0,8}, ub[] = {8,0, 8,8, 0,8};
    int32_t local[] = {0,1,2}, va[] = {0,1,2}, vb[] = {1,3,2};
    Arena_T arena = Arena_new(); AsmRun run = {0}; AsmChart ch[2] = {{0}}; MeshPileEntry pile = {0};
    snprintf(pile.path,sizeof pile.path,"%s",path); run.arena=arena; run.charts=ch; run.n_charts=2; run.pile=&pile; run.n_cubes=1;
    for (int s = 0; s < 2; s++) {
        ch[s].id=s; ch[s].parent=-1; ch[s].cube=0; ch[s].nv=3; ch[s].nf=1; ch[s].faces=local; ch[s].xyz=s?xb:xa; ch[s].vid=s?vb:va;
        ch[s].uv=s?ub:ua; ch[s].pose_x=40*s; ch[s].placed=1; ch[s].placement_state=ASM_PLACE_ROOT;
    }
    AsmAuditStats st; double edge = 8*sqrt(2.);
    if (MeshBin_write(path,xyz,4,faces,2,NULL)) fails++;
    int plain = !AsmAudit_run(&run,dir,&st) && st.geometry_qualified && st.source_preserved && !st.torn_seams && !st.split_children &&
                !st.trim_children && st.continuity_components == 2;
    ch[1].flags = ASM_CHART_CONTACT_CHILD; ch[1].parent = 0;
    int unrelated = !AsmAudit_run(&run,dir,&st) && st.geometry_qualified && st.torn_seams == 1 && st.torn_split_unrelated == 1 &&
                    fabs(st.torn_split_unrelated_length-edge) < 1e-4 && fabs(st.torn_length-edge) < 1e-4 && st.split_children == 1 &&
                    st.torn_between_pieces == 1 && !st.trim_children && !st.obligations;
    ch[1].flags |= ASM_CHART_TRIM_CHILD;
    int trim = !AsmAudit_run(&run,dir,&st) && st.geometry_qualified && !st.torn_seams && !st.split_children && st.trim_children == 1 &&
               st.trim_placed == 1 && fabs(st.trim_cut_length-edge) < 1e-4;
    if (!plain || !unrelated || !trim) fails++;
    Arena_dispose(&arena);
    fprintf(stderr,"  audit split seams (2026-11-18, lqa23): two charts, no seam %s; a contact-split child with no relation, placed apart, "
            "a recorded tear of its cut's length %s; a trim child on its own line, no tear %s: %s\n",plain ? "ok" : "FAIL",
            unrelated ? "ok" : "FAIL",trim ? "ok" : "FAIL",fails ? "FAIL" : "ok");
    return fails;
}

#include "asm_audit_lean_test.inc"

static int aa_selftest_cases(void)
{
    int fails = 0; char digest[65];
    aa_digest("abc",3,digest); if (strcmp(digest,"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")) fails++;
    aa_digest("",0,digest); if (strcmp(digest,"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")) fails++;
    int32_t a[] = {2,7,5}, b[] = {7,5,2}, c[] = {7,2,5}; AaFace ka,kb,kc;
    aa_key(a,ka.v); aa_key(b,kb.v); aa_key(c,kc.v);
    if (aa_compare(&ka,&kb) || !aa_compare(&ka,&kc)) fails++;
    /* Real writer/readback plus original-source ledger negative controls. */
    char dir[1024], path[1200];   /* scratch under selftest/, gone on a pass (it was output/... beside the run, never cleaned) */
    if (ves_selftest_dir(dir,sizeof dir,"asm_native_audit")) fails++;
    snprintf(path,sizeof path,"%s/source.vmesh",dir);
    float xyz[] = {0,0,0,1,0,0,0,1,0, 3,0,0,4,0,0,3,1,0};
    float local_uv[] = {0,0,1,0,0,1}; int32_t faces[] = {0,1,2,3,4,5}, local_faces[] = {0,1,2}; int32_t vid[] = {0,1,2,3,4,5};
    /* Duplicate ownership must also exceed the fixed physical contact band. */
    for(size_t k=0;k<sizeof xyz/sizeof *xyz;k++)xyz[k]*=8;
    for(size_t k=0;k<sizeof local_uv/sizeof *local_uv;k++)local_uv[k]*=8;
    Arena_T arena = Arena_new(); AsmRun run = {0}; AsmChart ch[3] = {{0}}; MeshPileEntry pile = {0};
    snprintf(pile.path,sizeof pile.path,"%s",path); run.arena=arena;run.charts=ch;run.n_charts=2;run.pile=&pile;run.n_cubes=1;
    for (int side=0;side<2;side++){ch[side].id=side;ch[side].parent=-1;ch[side].cube=0;ch[side].nv=3;ch[side].nf=1;ch[side].faces=local_faces;
        ch[side].xyz=xyz+9*side;ch[side].vid=vid+3*side;ch[side].uv=local_uv;ch[side].pose_x=24*side;ch[side].placed=1;ch[side].placement_state=ASM_PLACE_ROOT;}
    AsmAuditStats st;
    if (MeshBin_write(path,xyz,6,faces,2,NULL) || AsmAudit_run(&run,dir,&st) || !st.source_preserved || st.represented_faces!=2 ||
        st.invalid_faces || st.overlapping_pairs || st.continuity_components!=2 || !st.geometry_qualified ||
        st.legacy_geometry_qualified || st.source_regions!=2 || st.source_region_connected_area!=st.represented_area) fails++;
    /* Border: two unstitched triangles of legs 8 have their whole perimeter
     * as border; stitched arc comes off each chart's boundary, never below 0. */
    double perimeter = 16+8*sqrt(2.);
    if (fabs(st.boundary_length-2*perimeter) > 1e-9 || st.border_length != st.boundary_length || st.stitched_length != 0) fails++;
    {
        Arena_T border_arena = Arena_new(); AsmField *bf = AsmField_new(border_arena,&run);
        double stitch[2] = {10,1000}; AsmAuditStats bs; memset(&bs,0,sizeof bs);
        if (!bf || aa_border(border_arena,&run,bf,stitch,&bs,NULL) || fabs(bs.border_length-(perimeter-10)) > 1e-9 ||
            fabs(bs.stitched_length-(10+perimeter)) > 1e-9) fails++;
        Arena_dispose(&border_arena);
    }
    /* A declared connection bound survives checkpoint readback and is checked
     * independently. It does not relabel historical distortion or waive folds. */
    {
        double connected[]={0,0,11.2,0,0,8};ch[0].placed_uv=connected;
        if(AsmAudit_checkpoint(&run,dir,&st) || st.geometry_qualified || st.accepted_metric_bad_faces!=1)fails++;
        ch[0].flags|=ASM_CHART_CONNECTION_150;
        if(AsmAudit_checkpoint(&run,dir,&st) || !st.geometry_qualified || st.strict_bad_faces!=1 ||
           st.bad_metric_charts!=1 || st.accepted_metric_bad_faces || st.accepted_metric_bad_charts ||
           st.connection_metric_charts!=1)fails++;
        snprintf(path,sizeof path,"%s/connection_policy.asr",dir);AsmRun replay={0};replay.arena=arena;
        if(AsmStore_write_run(path,&run) || AsmStore_read_run(path,&replay) ||
           !(replay.charts[0].flags&ASM_CHART_CONNECTION_150) || (replay.charts[1].flags&ASM_CHART_CONNECTION_150) ||
           AsmAudit_checkpoint(&replay,dir,&st) || !st.geometry_qualified || st.strict_bad_faces!=1)fails++;
        connected[2]=12.1;
        if(AsmAudit_checkpoint(&run,dir,&st) || st.geometry_qualified || st.accepted_metric_bad_faces!=1)fails++;
        connected[2]=-11.2;
        if(AsmAudit_checkpoint(&run,dir,&st) || st.geometry_qualified || st.invalid_faces!=1)fails++;
        connected[2]=11.2;ch[0].flags=0;ch[1].flags=ASM_CHART_CONNECTION_150;
        if(AsmAudit_checkpoint(&run,dir,&st) || st.geometry_qualified || st.accepted_metric_bad_faces!=1)fails++;
        ch[0].placed_uv=NULL;ch[1].flags=0;
    }
    AsmRelation layout = {0}; layout.a=0; layout.b=1; layout.flags=ASM_REL_LAYOUT; layout.corr_first=-1;
    run.rels=&layout; run.n_rels=1;
    if (AsmAudit_run(&run,dir,&st) || !st.complete || !st.source_preserved || st.represented_faces!=2 ||
        st.obligations!=1 || st.unresolved_seams!=1 || st.passing_seams || st.continuity_components!=2 || !st.geometry_qualified ||
        st.unresolved_present_repair_seams || st.legacy_geometry_qualified) fails++;
    /* A required connection with no usable witnesses cannot be ignored just
     * because its numerical seam is incomplete. Both charts are present. */
    layout.continuity=ASM_CONT_SOURCE|ASM_CONT_REQUIRED;
    if(AsmAudit_run(&run,dir,&st) || st.geometry_qualified || st.source_regions!=1 ||
       st.fractured_source_regions!=1 || st.unresolved_present_repair_seams!=1 || st.unresolved_missing_repair_seams ||
       st.source_region_connected_area!=.5*st.represented_area)fails++;
    /* The same seam recorded as a tear: no obligation, two regions across it,
     * ledgered, and still one fractured region without it. */
    layout.flags=ASM_REL_LAYOUT|ASM_REL_TORN;
    if(AsmAudit_run(&run,dir,&st) || !st.geometry_qualified || st.obligations || st.torn_seams!=1 || st.torn_between_pieces!=1 ||
       st.torn_cuts || st.source_regions!=2 || st.fractured_source_regions || st.untorn_source_regions!=1 ||
       st.untorn_fractured_source_regions!=1 || st.untorn_source_region_connected_area!=.5*st.represented_area)fails++;
    layout.flags=ASM_REL_LAYOUT;
    {   /* (2026-11-18, lqa22) the same two charts as a contact-split pair whose seam no relation requires: an open split
         * seam, recorded by the audit as a tear (no obligation left), the relation's flags untouched; with the seam
         * required it is an ordinary unresolved obligation again, and without the parent link an ordinary deferred seam */
        uint32_t flags1=ch[1].flags; int32_t parent1=ch[1].parent; uint32_t cont=layout.continuity;
        layout.continuity=0; ch[1].flags|=ASM_CHART_CONTACT_CHILD; ch[1].parent=0;
        if(AsmAudit_run(&run,dir,&st) || !st.geometry_qualified || st.obligations || st.unresolved_seams || st.torn_seams!=1 ||
           st.torn_split_open!=1 || st.torn_between_pieces!=1 || st.torn_cuts || layout.flags!=ASM_REL_LAYOUT || layout.continuity)fails++;
        layout.continuity=ASM_CONT_SOURCE|ASM_CONT_REQUIRED;
        if(AsmAudit_run(&run,dir,&st) || st.geometry_qualified || st.torn_seams || st.torn_split_open ||
           st.unresolved_present_repair_seams!=1)fails++;
        layout.continuity=0; ch[1].parent=parent1;
        if(AsmAudit_run(&run,dir,&st) || st.obligations!=1 || st.unresolved_seams!=1 || st.torn_seams || st.torn_split_open)fails++;
        ch[1].flags=flags1; layout.continuity=cont;
    }
    ch[1].placement_state=ASM_PLACE_NONE;
    if(AsmAudit_run(&run,dir,&st) || st.geometry_qualified || st.unresolved_present_repair_seams ||
       st.unresolved_missing_repair_seams!=1 || st.represented_faces!=1)fails++;
    ch[1].placement_state=ASM_PLACE_ROOT;
    run.rels=NULL; run.n_rels=0;
    AsmField *checkpoint=AsmField_new(arena,&run);
    if(!AsmAudit_existing(&run,dir,&st))fails++;
    if(!checkpoint || AsmField_write(checkpoint,dir) || AsmField_verify(checkpoint,dir))fails++;
    if(AsmAudit_existing(&run,dir,&st) || !st.complete)fails++;
    else {
        checkpoint->uv[0]+=.125;if(!AsmField_verify(checkpoint,dir))fails++;checkpoint->uv[0]-=.125;
        snprintf(path,sizeof path,"%s/stage6_repaired_source_vertex.i32",dir);FILE *bad=fopen(path,"r+b");
        if(!bad)fails++;else{int32_t wrong=999;fwrite(&wrong,sizeof wrong,1,bad);fclose(bad);if(!AsmField_verify(checkpoint,dir) || !AsmAudit_existing(&run,dir,&st))fails++;}
        /* A checkpoint has authoritative double coordinates but no required
         * pre-existing export beside it. Its diagnostic explicitly exports
         * that state, while the ordinary published-file audit still rejects
         * the corrupted sidecar. */
        if(AsmField_commit(checkpoint,&run) || !AsmAudit_run(&run,dir,&st) ||
           AsmAudit_checkpoint(&run,dir,&st) || !st.complete || !st.source_preserved ||
           st.represented_faces!=2 || st.invalid_faces || st.overlapping_pairs)fails++;
        for(size_t i=0;i<run.n_charts;i++)ch[i].placed_uv=NULL;
    }
    run.n_charts=1;
    if(AsmAudit_run(&run,dir,&st) || st.source_faces!=2 || st.absent_faces!=1 || st.source_preserved || st.geometry_qualified)fails++;
    run.n_charts=3;ch[2]=ch[0];ch[2].id=2;
    if(AsmAudit_run(&run,dir,&st) || st.multiply_owned_faces!=1 || st.source_preserved || !st.overlapping_pairs)fails++;
    run.n_charts=2;ch[1].flags=ASM_CHART_MIRROR;
    if(AsmAudit_run(&run,dir,&st) || st.invalid_faces || st.strict_bad_faces)fails++;
    ch[1].flags=0;float altered[9];memcpy(altered,xyz,sizeof altered);altered[0]+=.1f;ch[0].xyz=altered;
    if(AsmAudit_run(&run,dir,&st) || st.altered_vertices!=1 || st.source_preserved)fails++;
    ch[0].xyz=xyz;ch[0].placement_state=ch[1].placement_state=ASM_PLACE_NONE;
    AsmRelation relation={0};relation.a=0;relation.b=1;relation.continuity=ASM_CONT_SOURCE;run.rels=&relation;run.n_rels=1;
    if(AsmAudit_run(&run,dir,&st) || !st.complete || st.faces || st.represented_faces || st.obligations!=1 || st.unresolved_seams!=1 || st.geometry_qualified)fails++;
    /* Both charts still have local poses. The emitted ledger must agree
     * with the global field's empty registration, not the legacy pose flag. */
    snprintf(path,sizeof path,"%s/stage7_charts.csv",dir); FILE *ledger=fopen(path,"rb");
    if(!ledger)fails++;
    else {
        char row[1024]; int chart,cube,placed; unsigned flags;
        if(!fgets(row,sizeof row,ledger))fails++;
        for(int i=0;i<2;i++)
            if(!fgets(row,sizeof row,ledger) || sscanf(row,"%d,%d,%u,%d,",&chart,&cube,&flags,&placed)!=4 || chart!=i || placed)fails++;
        if(fgets(row,sizeof row,ledger))fails++;
        fclose(ledger);
    }
    /* Coverage uses original physical area, not face count or represented
     * area as its denominator. One of two source faces carries exactly 85%
     * of the area; missing the other face is disclosed without losing it. */
    {
        float source[]={0,0,0,17,0,0,0,10,0,30,0,0,33,0,0,30,10,0};
        float cover_uv[]={0,0,17,0,0,10};
        run.n_rels=0;run.rels=NULL;ch[0].xyz=source;ch[1].xyz=source+9;
        ch[0].uv=cover_uv;ch[0].placement_state=ASM_PLACE_ROOT;
        if(MeshBin_write(pile.path,source,6,faces,2,NULL) || AsmAudit_run(&run,dir,&st) ||
           !st.geometry_qualified || st.legacy_geometry_qualified || !st.source_preserved ||
           st.source_faces!=2 || st.represented_faces!=1 || st.source_area!=100 || st.represented_area!=85)fails++;
        source[3]=16; /* 80/95 area, while the UV stretch remains below 10%. */
        if(MeshBin_write(pile.path,source,6,faces,2,NULL) || AsmAudit_run(&run,dir,&st) ||
           st.geometry_qualified || !st.source_preserved || st.invalid_faces || st.strict_bad_faces ||
           st.source_area!=95 || st.represented_area!=80)fails++;
    }
    Arena_dispose(&arena);
    fails += aa_selftest_split_seams(dir);   /* (lqa23) */
    if (!fails) ves_selftest_clean(dir);
    fprintf(stderr,"  independent native audit primitives: %s (%d failures)\n",fails ? "FAIL":"ok",fails);
    return fails + aa_precision_control();
}

/* every case as before, once more with the lean audit (asm_audit_lean.inc) in tiles of two faces, then the lean audit's own controls */
int AsmAudit_selftest(void)
{
    aal_test_tile = 0; int fails = aa_selftest_cases(); aal_test_tile = 2; int lean = aa_selftest_cases(); aal_test_tile = SIZE_MAX;
    fprintf(stderr,"  the audit's cases again with the lean audit: %s (%d failures)\n",lean ? "FAIL" : "ok",lean);
    return fails+lean+aal_selftest()+aal_alike_selftest();
}
