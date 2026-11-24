#include "ribbon_patch.h"
#include "../assemble/asm_contacts.h"
#include "../common/uv_guard.h"
#include "../common/ves_platform.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static int rp_valid(const MeshBinData *m)
{
    if(!m || !m->verts || !m->faces || (!m->uv && !m->uv64) || (m->uv && m->uv64) ||
       !m->nv || m->nv>INT_MAX || !m->nf || m->nv>SIZE_MAX/(3*sizeof(double)) ||
       m->nf>SIZE_MAX/(3*sizeof(int32_t)))return 0;
    for(size_t i=0;i<3*m->nv;i++)if(!isfinite(m->verts[i]))return 0;
    for(size_t i=0;i<2*m->nv;i++)if(!isfinite(MeshBin_uv(m,i)))return 0;
    for(size_t i=0;i<3*m->nf;i++)if(m->faces[i]<0 || (size_t)m->faces[i]>=m->nv)return 0;
    return 1;
}

static int rp_same_uv(const MeshBinData *a,size_t av,const MeshBinData *b,size_t bv)
{
    for(size_t d=0;d<2;d++){
        double x=MeshBin_uv(a,2*av+d),y=MeshBin_uv(b,2*bv+d);
        if(memcmp(&x,&y,sizeof x))return 0;
    }
    return 1;
}

static void rp_overlap(void *context,size_t a,size_t b,double area)
{
    RibbonPatchReport *report=context;
    (void)area;
    if(report->first_overlap_a==SIZE_MAX){report->first_overlap_a=a;report->first_overlap_b=b;}
}

int RibbonPatch_apply(Arena_T arena,const MeshBinData *source,
                       const MeshBinData *captured,const MeshBinData *repaired,
                       const uint64_t *vertex_ids,const uint64_t *face_ids,
                       const uint8_t *core_faces,double *uv64,RibbonPatchReport *report)
{
    RibbonPatchReport local={0};if(!report)report=&local;
    memset(report,0,sizeof *report);report->first_overlap_a=report->first_overlap_b=SIZE_MAX;
    if(!arena || !uv64 || !vertex_ids || !face_ids || !rp_valid(source) ||
       !rp_valid(captured) || !rp_valid(repaired) || captured->nv!=repaired->nv ||
       captured->nf!=repaired->nf || captured->nv>source->nv || captured->nf>source->nf ||
       uv64==source->uv64 || uv64==captured->uv64 || uv64==repaired->uv64 ||
       memcmp(captured->verts,repaired->verts,3*captured->nv*sizeof(float)) ||
       memcmp(captured->faces,repaired->faces,3*captured->nf*sizeof(int32_t)))return -1;
    double started=ves_clock_sec();Arena_Mark mark=Arena_save(arena);int rc=-1;
    report->source_vertices=source->nv;report->source_faces=source->nf;
    report->patch_vertices=captured->nv;report->patch_faces=captured->nf;
    int32_t *map=ARENA_ALLOC(arena,source->nv*sizeof *map);
    uint8_t *selected=ARENA_CALLOC(arena,source->nf,sizeof *selected);
    uint8_t *outside=ARENA_CALLOC(arena,source->nv,sizeof *outside);
    uint8_t *used=ARENA_CALLOC(arena,captured->nv,sizeof *used);
    uint8_t *fixed=ARENA_CALLOC(arena,captured->nv,sizeof *fixed);
    uint8_t *changed=ARENA_CALLOC(arena,source->nv,sizeof *changed);
    uint8_t *moving=ARENA_CALLOC(arena,source->nf,sizeof *moving);
    for(size_t v=0;v<source->nv;v++)map[v]=-1;
    for(size_t v=0;v<captured->nv;v++){
        uint64_t id=vertex_ids[v];
        if(id>=source->nv || map[(size_t)id]>=0)goto done;
        map[(size_t)id]=(int32_t)v;
        if(memcmp(captured->verts+3*v,source->verts+3*(size_t)id,3*sizeof(float)) ||
           !rp_same_uv(captured,v,source,(size_t)id))report->stale_vertices++;
    }
    if(report->stale_vertices)goto done;
    for(size_t f=0;f<captured->nf;f++){
        uint64_t id=face_ids[f];
        if(id>=source->nf || selected[(size_t)id]){report->invalid_source_faces++;goto done;}
        selected[(size_t)id]=1;
        for(size_t k=0;k<3;k++){
            size_t v=(size_t)captured->faces[3*f+k];used[v]=1;
            if(vertex_ids[v]!=(uint64_t)source->faces[3*(size_t)id+k])report->invalid_source_faces++;
        }
    }
    if(report->invalid_source_faces)goto done;
    for(size_t f=0;f<source->nf;f++)if(!selected[f])
        for(size_t k=0;k<3;k++)outside[(size_t)source->faces[3*f+k]]=1;
    for(size_t v=0;v<captured->nv;v++){
        size_t id=(size_t)vertex_ids[v];fixed[v]=(uint8_t)(outside[id] || !used[v]);
        report->outside_pins+=fixed[v]!=0;
        if(fixed[v] && !rp_same_uv(captured,v,repaired,v))report->changed_pins++;
    }
    if(report->changed_pins){rc=1;goto done;}
    double *target=ARENA_ALLOC(arena,2*captured->nv*sizeof *target);
    double *checked=ARENA_ALLOC(arena,2*captured->nv*sizeof *checked);
    double *before=ARENA_ALLOC(arena,2*source->nv*sizeof *before);
    double *candidate=ARENA_ALLOC(arena,2*source->nv*sizeof *candidate);
    for(size_t i=0;i<2*captured->nv;i++)target[i]=MeshBin_uv(repaired,i);
    RibbonAttachOpts opts={0};opts.fixed_vertices=fixed;opts.core_faces=core_faces;
    opts.initial_uv64=target;opts.iterations=1;opts.seconds=1;
    int status=RibbonMetric_attach_uv64(arena,captured,&opts,checked,&report->local);
    if(status || report->local.iterations || memcmp(checked,target,2*captured->nv*sizeof *target)){rc=1;goto done;}
    for(size_t i=0;i<2*source->nv;i++)before[i]=candidate[i]=MeshBin_uv(source,i);
    for(size_t v=0;v<captured->nv;v++){
        size_t id=(size_t)vertex_ids[v];
        memcpy(candidate+2*id,target+2*v,2*sizeof(double));
        changed[id]=(uint8_t)(memcmp(candidate+2*id,before+2*id,2*sizeof(double))!=0);
        report->changed_vertices+=changed[id]!=0;
    }
    for(size_t f=0;f<source->nf;f++){
        const int32_t *ids=source->faces+3*f;
        moving[f]=(uint8_t)(changed[(size_t)ids[0]] || changed[(size_t)ids[1]] || changed[(size_t)ids[2]]);
        report->changed_faces+=moving[f]!=0;
        report->outside_changed_faces+=moving[f] && !selected[f];
        if(selected[f] && !UvGuard_positive(before,ids))report->source_nonpositive_patch_faces++;
        if(moving[f] && UvGuard_positive(before,ids) && !UvGuard_interval(before,candidate,ids,1))report->path_failures++;
    }
    if(report->outside_changed_faces)goto done;
    if(report->path_failures){rc=1;goto done;}
    report->contact_walk_complete=1;
    if(report->changed_faces){
        fprintf(stderr,"[orch] status Checking %zu changed triangles against all %zu source faces\n",report->changed_faces,source->nf);fflush(stderr);
        /* Zero here is UV injectivity, not a change to the assembler's
         * separate physical material-boundary tolerance. No chart IDs or
         * source-component labels exclude any potential interacting pair. */
        AsmContacts *query=AsmContacts_new(arena,source->nv,source->faces,source->nf,candidate,0);
        if(!query){report->contact_walk_complete=0;goto done;}
        AsmContacts_active_faces(query,moving);
        AsmContactStats contacts={0};
        status=AsmContacts_measure(query,candidate,NULL,rp_overlap,report,&contacts);
        report->contact_walk_complete=contacts.complete;report->contact_leaf_pairs=contacts.leaf_pairs;
        report->overlap_pairs=contacts.pairs;report->overlap_area=contacts.area;
        if(status || !contacts.complete)goto done;
        if(contacts.pairs){rc=1;goto done;}
    }
    memcpy(uv64,candidate,2*source->nv*sizeof *uv64);report->committed=1;rc=0;
done:
    report->seconds=ves_clock_sec()-started;
    fprintf(stderr,"[ribbon patch] status %d; %zu changed vertices, %zu changed faces, %zu outside changes, %zu overlaps; %.3fs\n",
        rc,report->changed_vertices,report->changed_faces,report->outside_changed_faces,report->overlap_pairs,report->seconds);fflush(stderr);
    Arena_restore(arena,mark);return rc;
}

static int rp_path(char path[4096],const char *prefix,const char *suffix)
{
    int length=snprintf(path,4096,"%s%s",prefix,suffix);
    return length<0 || length>=4096?-1:0;
}

static int rp_read(const char *prefix,const char *suffix,void *data,size_t size,size_t count)
{
    char path[4096];if(rp_path(path,prefix,suffix))return -1;
    FILE *stream=fopen(path,"rb");if(!stream)return -1;
    int okay=fread(data,size,count,stream)==count && fgetc(stream)==EOF && !ferror(stream);
    if(fclose(stream))okay=0;return okay?0:-1;
}

int RibbonPatch_write(const char *source_path,const char *prefix,const char *output)
{
    if(!source_path || !prefix || !output)return -1;
    char path[4096],report_path[4096];
    if(rp_path(report_path,output,".report.json"))return -1;
    FILE *existing=fopen(output,"rb");if(existing){fclose(existing);return -1;}
    existing=fopen(report_path,"rb");if(existing){fclose(existing);return -1;}
    Arena_T arena=Arena_new();MeshBinData source={0},captured={0},repaired={0};int rc=-1;
    RibbonPatchReport report={0};
    if(MeshBin_read_precise_arena(arena,source_path,&source) ||
       rp_path(path,prefix,"_input.vmesh") || MeshBin_read_precise_arena(arena,path,&captured) ||
       rp_path(path,prefix,"_solved.vmesh") || MeshBin_read_precise_arena(arena,path,&repaired))goto done;
    uint64_t *vertices=ARENA_ALLOC(arena,captured.nv*sizeof *vertices);
    uint64_t *faces=ARENA_ALLOC(arena,captured.nf*sizeof *faces);
    uint8_t *core=ARENA_ALLOC(arena,captured.nf*sizeof *core);
    if(rp_read(prefix,"_vertex_ids.u64",vertices,sizeof *vertices,captured.nv) ||
       rp_read(prefix,"_face_ids.u64",faces,sizeof *faces,captured.nf) ||
       rp_read(prefix,"_core.u8",core,sizeof *core,captured.nf))goto done;
    for(size_t f=0;f<captured.nf;f++)if(core[f]>1)goto done;
    double *uv=ARENA_ALLOC(arena,2*source.nv*sizeof *uv);
    rc=RibbonPatch_apply(arena,&source,&captured,&repaired,vertices,faces,core,uv,&report);
    if(!rc && (ves_ensure_parent_dir(output) || MeshBin_write_uv64(output,source.verts,source.nv,source.faces,source.nf,uv)))rc=-1;
    if(!ves_ensure_parent_dir(report_path)){
        FILE *stream=fopen(report_path,"w");
        if(stream){
            int wrote=fprintf(stream,"{\"schema\":\"native-source-uv-patch-v1\",\"status\":%d,\"committed\":%s,\"source_vertices\":%zu,\"source_faces\":%zu,\"patch_vertices\":%zu,\"patch_faces\":%zu,\"outside_pins\":%zu,\"changed_vertices\":%zu,\"changed_faces\":%zu,\"outside_changed_faces\":%zu,\"stale_vertices\":%zu,\"invalid_source_faces\":%zu,\"changed_pins\":%zu,\"path_failures\":%zu,\"source_nonpositive_patch_faces\":%zu,\"metric_failures\":%zu,\"nonpositive_patch_faces\":%zu,\"local_boundary_intersections\":%zu,\"contact_walk_complete\":%s,\"contact_leaf_pairs\":%zu,\"overlap_pairs\":%zu,\"overlap_area\":%.17g,\"first_overlap_a\":%zu,\"first_overlap_b\":%zu,\"seconds\":%.9g,\"production_qualified\":false,\"scope\":\"Exact source-relative UV application; affected pairs checked against all source faces. Unchanged outside defects are retained, not certified repaired.\"}\n",
                rc,!rc && report.committed?"true":"false",report.source_vertices,report.source_faces,report.patch_vertices,report.patch_faces,
                report.outside_pins,report.changed_vertices,report.changed_faces,report.outside_changed_faces,report.stale_vertices,
                report.invalid_source_faces,report.changed_pins,report.path_failures,report.source_nonpositive_patch_faces,
                report.local.metric_failures,report.local.nonpositive_faces,report.local.boundary_intersections,
                report.contact_walk_complete?"true":"false",report.contact_leaf_pairs,report.overlap_pairs,report.overlap_area,
                report.first_overlap_a,report.first_overlap_b,report.seconds);
            int okay=wrote>0 && !ferror(stream);if(fclose(stream))okay=0;if(!okay)rc=-1;
        }else rc=-1;
    }else rc=-1;
done:
    Arena_dispose(&arena);return rc;
}

#include "ribbon_patch_test.inc"
