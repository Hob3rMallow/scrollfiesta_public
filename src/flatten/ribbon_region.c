#include "ribbon_region.h"
#include "../assemble/asm_contacts.h"
#include "../common/pipeline_constants.h"
#include "../common/union_find.h"
#include "../common/uv_guard.h"
#include "../common/ves_platform.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct RrgPatch {
    MeshBinData mesh;
    uint64_t *vertices, *faces;
    uint8_t *core, *fixed, *failures;
} RrgPatch;

static int rrg_valid(const MeshBinData *m, const double box[4])
{
    if (!m || !box || !m->verts || !m->faces || (!m->uv && !m->uv64) ||
        (m->uv && m->uv64) || m->nv<3 || m->nv>INT_MAX || !m->nf ||
        m->nf>SIZE_MAX/(3*sizeof(size_t)) || m->nv>SIZE_MAX/(3*sizeof(double))) return 0;
    for (size_t d=0;d<4;d++) if (!isfinite(box[d])) return 0;
    if (!(box[2]>box[0]) || !(box[3]>box[1])) return 0;
    for (size_t i=0;i<3*m->nv;i++) if (!isfinite(m->verts[i])) return 0;
    for (size_t i=0;i<2*m->nv;i++) if (!isfinite(MeshBin_uv(m,i))) return 0;
    for (size_t i=0;i<3*m->nf;i++) if (m->faces[i]<0 || (size_t)m->faces[i]>=m->nv) return 0;
    return 1;
}

/* Separating axes for a triangle and rectangle, including edge crossings and
 * rectangles wholly inside a large face. Work relative to the rectangle to
 * preserve precision on large canvases. Roundoff includes a borderline face;
 * it must never silently omit material at a user's selection boundary. */
static int rrg_meets(const MeshBinData *m, size_t face, const double box[4])
{
    double p[3][2]={{0}}, extent[2]={box[2]-box[0],box[3]-box[1]};
    for (size_t d=0;d<2;d++) {
        double lo=DBL_MAX,hi=-DBL_MAX;
        for (size_t k=0;k<3;k++) {
            p[k][d]=MeshBin_uv(m,2*(size_t)m->faces[3*face+k]+d)-box[d];
            lo=fmin(lo,p[k][d]);hi=fmax(hi,p[k][d]);
        }
        if (hi<0 || lo>extent[d]) return 0;
    }
    for (size_t k=0;k<3;k++) {
        size_t j=(k+1)%3;
        double ax=p[j][1]-p[k][1],ay=p[k][0]-p[j][0];
        double lo=DBL_MAX,hi=-DBL_MAX,scale=0;
        for (size_t v=0;v<3;v++) {
            double x=ax*p[v][0],y=ay*p[v][1],q=x+y;
            lo=fmin(lo,q);hi=fmax(hi,q);scale=fmax(scale,fabs(x)+fabs(y));
        }
        double x=ax*extent[0],y=ay*extent[1];
        double a=fmin(0,x)+fmin(0,y),b=fmax(0,x)+fmax(0,y);
        double roundoff=32*DBL_EPSILON*fmax(scale,fabs(x)+fabs(y));
        if (hi<a-roundoff || lo>b+roundoff) return 0;
    }
    return 1;
}

/* UV orientation is relative to a component's display frame. A reflected
 * but otherwise valid component is not a fold. Infer that frame from the
 * complete original connected component, using world area rather than a
 * triangle count or distorted UV area. Only the solver's face order changes;
 * the saved source XYZ, face order and UV frame remain untouched. */
static void rrg_reference_parity(Arena_T arena,const MeshBinData *source,
                                  int8_t *parity,RibbonRegionReport *report)
{
    Arena_Mark scratch=Arena_save(arena);
    UnionFind uf=UF_new(arena,(int32_t)source->nv);
    double *vote=ARENA_CALLOC(arena,source->nv,sizeof *vote);
    double *correction=ARENA_CALLOC(arena,source->nv,sizeof *correction);
    double *area=ARENA_CALLOC(arena,source->nv,sizeof *area);
    uint8_t *used=ARENA_CALLOC(arena,source->nv,sizeof *used);
    for(size_t f=0;f<source->nf;f++){
        const int32_t *ids=source->faces+3*f;
        uf_union(&uf,ids[0],ids[1]);uf_union(&uf,ids[0],ids[2]);
    }
    for(size_t f=0;f<source->nf;f++){
        const int32_t *ids=source->faces+3*f;
        size_t root=(size_t)uf_find(&uf,ids[0]);used[root]=1;
        double a[3]={0},b[3]={0},uv[6]={0};
        const int32_t positive[3]={0,1,2},negative[3]={0,2,1};
        for(size_t d=0;d<3;d++){
            a[d]=(double)source->verts[3*(size_t)ids[1]+d]-source->verts[3*(size_t)ids[0]+d];
            b[d]=(double)source->verts[3*(size_t)ids[2]+d]-source->verts[3*(size_t)ids[0]+d];
        }
        for(size_t k=0;k<3;k++)for(size_t d=0;d<2;d++)uv[2*k+d]=MeshBin_uv(source,2*(size_t)ids[k]+d);
        double mass=hypot(hypot(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2]),a[0]*b[1]-a[1]*b[0]);
        int sign=UvGuard_positive(uv,positive)?1:UvGuard_positive(uv,negative)?-1:0;
        double adjusted=sign*mass-correction[root],next=vote[root]+adjusted;
        correction[root]=(next-vote[root])-adjusted;vote[root]=next;area[root]+=mass;
    }
    for(size_t v=0;v<source->nv;v++)if(used[v]){
        report->source_components++;
        if(!(fabs(vote[v])>64*DBL_EPSILON*area[v]))report->ambiguous_components++;
        else if(vote[v]<0)report->reflected_components++;
    }
    for(size_t f=0;f<source->nf;f++){
        size_t root=(size_t)uf_find(&uf,source->faces[3*f]);
        parity[f]=(int8_t)(fabs(vote[root])>64*DBL_EPSILON*area[root]?(vote[root]>0?1:-1):0);
    }
    Arena_restore(arena,scratch);
}

static void rrg_extract(Arena_T arena,const MeshBinData *source,
                         const uint8_t *selected,const uint8_t *core,RrgPatch *p)
{
    int32_t *map=ARENA_ALLOC(arena,source->nv*sizeof *map);
    uint8_t *outside=ARENA_CALLOC(arena,source->nv,sizeof *outside);
    memset(p,0,sizeof *p);
    for (size_t v=0;v<source->nv;v++) map[v]=-1;
    for (size_t f=0;f<source->nf;f++) {
        if (selected[f]) p->mesh.nf++;
        for (size_t k=0;k<3;k++) {
            size_t v=(size_t)source->faces[3*f+k];
            if (selected[f]) map[v]=0; else outside[v]=1;
        }
    }
    for (size_t v=0;v<source->nv;v++) if (map[v]==0) map[v]=(int32_t)p->mesh.nv++;
    MeshBinData *m=&p->mesh;
    m->verts=ARENA_ALLOC(arena,3*m->nv*sizeof *m->verts);
    m->uv64=ARENA_ALLOC(arena,2*m->nv*sizeof *m->uv64);
    m->faces=ARENA_ALLOC(arena,3*m->nf*sizeof *m->faces);
    p->vertices=ARENA_ALLOC(arena,m->nv*sizeof *p->vertices);
    p->faces=ARENA_ALLOC(arena,m->nf*sizeof *p->faces);
    p->fixed=ARENA_ALLOC(arena,m->nv*sizeof *p->fixed);
    p->core=ARENA_ALLOC(arena,m->nf*sizeof *p->core);
    p->failures=ARENA_CALLOC(arena,m->nf,sizeof *p->failures);
    for (size_t v=0;v<source->nv;v++) if (map[v]>=0) {
        size_t i=(size_t)map[v];p->vertices[i]=(uint64_t)v;p->fixed[i]=outside[v];
        memcpy(m->verts+3*i,source->verts+3*v,3*sizeof(float));
        for (size_t d=0;d<2;d++) m->uv64[2*i+d]=MeshBin_uv(source,2*v+d);
    }
    size_t at=0;
    for (size_t f=0;f<source->nf;f++) if (selected[f]) {
        p->faces[at]=(uint64_t)f;p->core[at]=core[f];
        for (size_t k=0;k<3;k++) m->faces[3*at+k]=map[(size_t)source->faces[3*f+k]];
        at++;
    }
}

/* Expand only selected components carrying measured obstructions. An interior
 * failure may be caused by a distant fixed boundary, so release a full layer
 * of that component's boundary rather than an arbitrary radius around a face.
 * Full-source collision witnesses also bring their incident material into
 * context. No component is skipped because of a chart ID or its size. */
static size_t rrg_expand(Arena_T arena,const MeshBinData *source,RrgPatch *p,
                          uint8_t *selected,const RibbonPatchReport *contacts)
{
    const MeshBinData *m=&p->mesh;
    UnionFind uf=UF_new(arena,(int32_t)m->nv);
    uint8_t *bad=ARENA_CALLOC(arena,m->nv,sizeof *bad);
    uint8_t *front=ARENA_CALLOC(arena,source->nv,sizeof *front);
    for (size_t f=0;f<m->nf;f++) {
        uf_union(&uf,m->faces[3*f],m->faces[3*f+1]);
        uf_union(&uf,m->faces[3*f],m->faces[3*f+2]);
    }
    size_t obstructions=0;
    for (size_t f=0;f<m->nf;f++) if (p->failures[f]) {
        bad[(size_t)uf_find(&uf,m->faces[3*f])]=1;obstructions++;
    }
    for (size_t v=0;v<m->nv;v++)
        if (bad[(size_t)uf_find(&uf,(int32_t)v)]) front[(size_t)p->vertices[v]]=1;
    if (contacts->overlap_pairs) {
        size_t witness[2]={contacts->first_overlap_a,contacts->first_overlap_b};
        for (size_t i=0;i<2;i++) if (witness[i]<source->nf)
            for (size_t k=0;k<3;k++) front[(size_t)source->faces[3*witness[i]+k]]=1;
    }
    if (!obstructions && !contacts->overlap_pairs) return 0;
    size_t added=0;
    for (size_t f=0;f<source->nf;f++) if (!selected[f]) {
        int touches=0;
        for (size_t k=0;k<3;k++) touches|=front[(size_t)source->faces[3*f+k]];
        if (touches) {selected[f]=1;added++;}
    }
    return added;
}

static void rrg_overlap(void *context,size_t a,size_t b,double area)
{
    RibbonPatchReport *r=context;(void)area;
    if (r->first_overlap_a==SIZE_MAX) {r->first_overlap_a=a;r->first_overlap_b=b;}
}

static int rrg_contacts(Arena_T arena,const MeshBinData *m,const uint8_t *selected,
                         const double *uv,RibbonPatchReport *report)
{
    /* Also check unchanged selected faces: an identity result must not claim
     * to repair a selected region which already overlaps another component. */
    AsmContacts *query=AsmContacts_new(arena,m->nv,m->faces,m->nf,uv,0);
    report->contact_walk_complete=0;report->first_overlap_a=report->first_overlap_b=SIZE_MAX;
    if (!query) return -1;
    AsmContacts_active_faces(query,selected);AsmContactStats stats={0};
    int rc=AsmContacts_measure(query,uv,NULL,rrg_overlap,report,&stats);
    report->contact_walk_complete=stats.complete;report->contact_leaf_pairs=stats.leaf_pairs;
    report->overlap_pairs=stats.pairs;report->overlap_area=stats.area;
    return rc || !stats.complete?-1:stats.pairs?1:0;
}

int RibbonRegion_repair(Arena_T arena,const MeshBinData *source,
                        const double rect[4],double seconds,double *uv64,RibbonRegionReport *report)
{
    RibbonRegionReport local={0};if (!report) report=&local;
    memset(report,0,sizeof *report);report->solver_status=-1;
    if (!arena || !uv64 || !rrg_valid(source,rect) || uv64==source->uv64 ||
        !(seconds>0) || !isfinite(seconds)) return -1;
    double started=ves_clock_sec();Arena_Mark mark=Arena_save(arena);int rc=1;
    uint8_t *core=ARENA_CALLOC(arena,source->nf,sizeof *core);
    uint8_t *selected=ARENA_CALLOC(arena,source->nf,sizeof *selected);
    double *candidate=ARENA_ALLOC(arena,2*source->nv*sizeof *candidate);
    for (size_t f=0;f<source->nf;f++) {
        core[f]=selected[f]=(uint8_t)rrg_meets(source,f,rect);report->core_faces+=core[f]!=0;
    }
    if (!report->core_faces) {rc=-1;goto done;}
    int8_t *parity=ARENA_ALLOC(arena,source->nf*sizeof *parity);
    rrg_reference_parity(arena,source,parity,report);
    MeshBinData oriented=*source;
    if(report->reflected_components){
        oriented.faces=ARENA_ALLOC(arena,3*source->nf*sizeof *oriented.faces);
        memcpy(oriented.faces,source->faces,3*source->nf*sizeof *oriented.faces);
        for(size_t f=0;f<source->nf;f++)if(parity[f]<0){
            oriented.faces[3*f+1]=source->faces[3*f+2];oriented.faces[3*f+2]=source->faces[3*f+1];
        }
    }
    source=&oriented;
    while (ves_clock_sec()-started<seconds) {
        report->ambiguous_selected_faces=0;
        for(size_t f=0;f<source->nf;f++)report->ambiguous_selected_faces+=selected[f] && !parity[f];
        if(report->ambiguous_selected_faces)break;
        Arena_Mark trial=Arena_save(arena);RrgPatch p={0};
        rrg_extract(arena,source,selected,core,&p);
        report->context_faces=p.mesh.nf-report->core_faces;
        double *target=ARENA_ALLOC(arena,2*p.mesh.nv*sizeof *target);
        RibbonAttachOpts opts={0};opts.fixed_vertices=p.fixed;opts.core_faces=p.core;
        opts.failure_faces=p.failures;opts.iterations=INT_MAX;
        memset(&report->patch,0,sizeof report->patch);
        for (int mode=1;mode>=0;mode--) {
            double remaining=seconds-(ves_clock_sec()-started);
            if (!(remaining>0)) break;
            opts.fixed_polar=mode;opts.seconds=fmin(remaining,QS_REGION_SOLVE_SECONDS);
            report->attempts++;
            fprintf(stderr,"[orch] status Region repair attempt %zu: %zu target faces, %zu context faces\n",
                report->attempts,report->core_faces,report->context_faces);fflush(stderr);
            report->solver_status=RibbonMetric_attach_uv64(arena,&p.mesh,&opts,target,&report->solve);
            if (report->solver_status<0) {rc=-1;break;}
            if (!report->solver_status) {
                MeshBinData solved=p.mesh;solved.uv64=target;
                rc=RibbonPatch_apply(arena,source,&p.mesh,&solved,p.vertices,p.faces,p.core,candidate,&report->patch);
                if (!rc) rc=rrg_contacts(arena,source,selected,candidate,&report->patch);
                if (!rc) memcpy(uv64,candidate,2*source->nv*sizeof *uv64);
                else report->patch.committed=0;
                break;
            }
            if (report->solver_status==2) break; /* exact pins prove this boundary obstructs the target */
        }
        if (rc<=0) {Arena_restore(arena,trial);break;}
        size_t added=rrg_expand(arena,source,&p,selected,&report->patch);
        if (added) {
            report->expansions++;report->fixed_edge_expansions+=report->solve.infeasible_fixed_face_edges!=0;
            report->contact_expansions+=report->patch.overlap_pairs!=0;
            fprintf(stderr,"[region repair] expanded moving context by %zu original faces\n",added);fflush(stderr);
        } else report->context_exhausted=1;
        Arena_restore(arena,trial);
        if (!added) break;
    }
    report->time_limit=rc==1 && ves_clock_sec()-started>=seconds;
done:
    report->seconds=ves_clock_sec()-started;Arena_restore(arena,mark);
    fprintf(stderr,"[region repair] status %d, %zu attempts, %zu expansions; %.3fs\n",
        rc,report->attempts,report->expansions,report->seconds);fflush(stderr);return rc;
}

int RibbonRegion_write(const char *input,const char *output,const double rect[4],double seconds)
{
    if (!input || !output || !rect) return -1;
    char path[4096];int length=snprintf(path,sizeof path,"%s.report.json",output);
    if (length<0 || (size_t)length>=sizeof path) return -1;
    FILE *stream=fopen(output,"rb");if (stream) {fclose(stream);return -1;}
    stream=fopen(path,"rb");if (stream) {fclose(stream);return -1;}
    Arena_T arena=Arena_new();MeshBinData source={0};RibbonRegionReport report={0};int rc=-1;
    if (MeshBin_read_precise_arena(arena,input,&source) || !rrg_valid(&source,rect) ||
        !(seconds>0) || !isfinite(seconds)) goto done;
    double *uv=ARENA_ALLOC(arena,2*source.nv*sizeof *uv);
    rc=RibbonRegion_repair(arena,&source,rect,seconds,uv,&report);
    if (!rc && (ves_ensure_parent_dir(output) ||
        MeshBin_write_uv64(output,source.verts,source.nv,source.faces,source.nf,uv))) rc=-1;
    if (ves_ensure_parent_dir(path)) {rc=-1;goto done;}
    stream=fopen(path,"w");if (!stream) {rc=-1;goto done;}
    int wrote=fprintf(stream,
        "{\"schema\":\"native-source-region-repair-v1\",\"status\":%d,\"committed\":%s,"
        "\"rect_uv\":[%.17g,%.17g,%.17g,%.17g],\"source_vertices\":%zu,\"source_faces\":%zu,"
        "\"core_faces\":%zu,\"context_faces\":%zu,\"attempts\":%zu,\"expansions\":%zu,"
        "\"fixed_edge_expansions\":%zu,\"contact_expansions\":%zu,\"solver_status\":%d,"
        "\"orientation_reference\":\"original_component_world_area_vote\",\"source_components\":%zu,"
        "\"reflected_components\":%zu,\"ambiguous_components\":%zu,\"ambiguous_selected_faces\":%zu,"
        "\"metric_failures\":%zu,\"nonpositive_faces\":%zu,\"boundary_intersections\":%zu,"
        "\"outside_pins\":%zu,\"changed_vertices\":%zu,\"changed_faces\":%zu,\"outside_changed_faces\":%zu,"
        "\"path_failures\":%zu,\"contact_walk_complete\":%s,\"overlap_pairs\":%zu,"
        "\"time_limit\":%s,\"context_exhausted\":%s,\"seconds\":%.9g,\"production_qualified\":false,"
        "\"scope\":\"Source-relative local repair with complete affected contact checks; unchanged outside defects retained.\"}\n",
        rc,!rc?"true":"false",rect[0],rect[1],rect[2],rect[3],source.nv,source.nf,
        report.core_faces,report.context_faces,report.attempts,report.expansions,
        report.fixed_edge_expansions,report.contact_expansions,report.solver_status,
        report.source_components,report.reflected_components,report.ambiguous_components,report.ambiguous_selected_faces,
        report.solve.metric_failures,report.solve.nonpositive_faces,report.solve.boundary_intersections,
        report.patch.outside_pins,report.patch.changed_vertices,report.patch.changed_faces,report.patch.outside_changed_faces,
        report.patch.path_failures,report.patch.contact_walk_complete?"true":"false",report.patch.overlap_pairs,
        report.time_limit?"true":"false",report.context_exhausted?"true":"false",report.seconds);
    int okay=wrote>0 && !ferror(stream);if (fclose(stream)) okay=0;if (!okay) rc=-1;
done:
    Arena_dispose(&arena);return rc;
}

#include "ribbon_region_test.inc"
