#include "holder_mesh.h"
#include "common/pipeline_constants.h"
#include "flatten/sparse_solve.h"
#include "../common/union_find.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hm_sample(const uint8_t *mask, const long origin[3], const int dim[3], const float p[3])
{
    int lo[3] = {0}, hi[3] = {0};
    for (int d = 0; d < 3; d++) {
        double x = (double)p[d] - origin[d];
        if (!isfinite(x) || x < 0 || x > (double)dim[d]-1) return -1;
        lo[d] = (int)floor(x); hi[d] = (int)ceil(x);
    }
    for (int z = lo[0]; z <= hi[0]; z++) for (int y = lo[1]; y <= hi[1]; y++)
        for (int x = lo[2]; x <= hi[2]; x++)
            if (!mask[((size_t)z*(size_t)dim[1]+(size_t)y)*(size_t)dim[2]+(size_t)x]) return 0;
    return 1;
}

int HolderMesh_filter(Arena_T arena, const MeshBinData *mesh, const uint8_t *excluded,
                      const long origin[3], const int dim[3], HolderMeshResult *out)
{
    if (!arena || !mesh || !excluded || !origin || !dim || !out || mesh->nv > INT32_MAX ||
        mesh->nf > SIZE_MAX/(3*sizeof *mesh->faces) ||
        (mesh->nv && !mesh->verts) || (mesh->nf && !mesh->faces)) return -1;
    memset(out, 0, sizeof *out);
    for (int d = 0; d < 3; d++) if (dim[d] <= 0) return -1;
    if ((size_t)dim[0] > SIZE_MAX/(size_t)dim[1] ||
        (size_t)dim[0]*(size_t)dim[1] > SIZE_MAX/(size_t)dim[2]) return -1;
    if (!mesh->nf) return 0;
    UnionFind uf = UF_new(arena, (int32_t)mesh->nv);
    uint8_t *used = ARENA_CALLOC(arena, mesh->nv, 1);
    int32_t *label = ARENA_ALLOC(arena, mesh->nv*sizeof *label);
    out->component = ARENA_CALLOC(arena, mesh->nv, sizeof *out->component);
    for (size_t f = 0; f < mesh->nf; f++) {
        const int32_t *t = mesh->faces+3*f;
        for (int k = 0; k < 3; k++) {
            if (t[k] < 0 || (size_t)t[k] >= mesh->nv) return -1;
            used[t[k]] = 1;
        }
        uf_union(&uf, t[0], t[1]); uf_union(&uf, t[0], t[2]);
    }
    for (size_t v = 0; v < mesh->nv; v++) label[v] = -1;
    for (size_t v = 0; v < mesh->nv; v++) if (used[v]) {
        int32_t root = uf_find(&uf, (int32_t)v);
        if (label[root] < 0) {
            label[root] = (int32_t)out->components++;
            out->component[label[root]].first_vertex = v;
        }
        HolderMeshComponent *c = out->component+label[root]; c->vertices++;
        int sample = hm_sample(excluded, origin, dim, mesh->verts+3*v);
        c->excluded_vertices += sample == 1; c->unknown_vertices += sample < 0;
        out->unknown_vertices += sample < 0;
    }
    for (size_t f = 0; f < mesh->nf; f++) out->component[label[uf_find(&uf, mesh->faces[3*f])]].faces++;
    for (size_t i = 0; i < out->components; i++) {
        HolderMeshComponent *c = out->component+i;
        c->reject = c->faces && !c->unknown_vertices && c->excluded_vertices == c->vertices;
        out->rejected += c->reject; out->removed_faces += c->reject ? c->faces : 0;
        out->partial += !c->reject && c->excluded_vertices > 0;
    }
    out->faces = ARENA_ALLOC(arena, 3*mesh->nf*sizeof *out->faces);
    out->face_rejection = ARENA_CALLOC(arena, mesh->nf, 1);
    for (size_t f = 0; f < mesh->nf; f++) {
        HolderMeshComponent *c = out->component+label[uf_find(&uf, mesh->faces[3*f])];
        if (c->reject) { out->face_rejection[f]=1; c->removed_faces++; continue; }
        memcpy(out->faces+3*out->kept_faces++, mesh->faces+3*f, 3*sizeof *out->faces);
    }
    return 0;
}

/* A complete observed neighborhood around a point on a face can establish
 * that the face crosses empty air. Signal at a distant corner of a long
 * triangle cannot support its empty interior or another empty corner. */
static int hm_air_point(const uint8_t *raw,const int dim[3],const double p[3],int air_max,int margin,int require_zero)
{
    int lo[3]={0},hi[3]={0};
    for(int d=0;d<3;d++){lo[d]=(int)floor(p[d])-margin;hi[d]=(int)ceil(p[d])+margin;}
    int z=(int)floor(p[0]+.5),y=(int)floor(p[1]+.5),x=(int)floor(p[2]+.5);
    if(raw[((size_t)z*(size_t)dim[1]+(size_t)y)*(size_t)dim[2]+(size_t)x]>=air_max)return 0;
    int zero=0;
    for(z=lo[0];z<=hi[0];z++)for(y=lo[1];y<=hi[1];y++)for(x=lo[2];x<=hi[2];x++){
        uint8_t value=raw[((size_t)z*(size_t)dim[1]+(size_t)y)*(size_t)dim[2]+(size_t)x];
        if(value>=air_max)return 0;zero|=value==0;
    }
    return !require_zero || zero;
}

static int hm_air_face_rule(const MeshBinData *mesh, size_t face, const uint8_t *raw,
                            const long origin[3], const int dim[3], int air_max, int margin,int require_zero)
{
    double point[3][3]={{0}};
    for(int d=0;d<3;d++){
        double a=HUGE_VAL,b=-HUGE_VAL;
        for(int k=0;k<3;k++){
            double x=(double)mesh->verts[3*(size_t)mesh->faces[3*face+(size_t)k]+(size_t)d]-origin[d];
            if(!isfinite(x))return 0;
            point[k][d]=x;
            a=fmin(a,x);b=fmax(b,x);
        }
        a=floor(a)-margin;b=ceil(b)+margin;
        if(a<0 || b>(double)dim[d]-1)return 0;
    }
    for(int k=0;k<3;k++){
        if(hm_air_point(raw,dim,point[k],air_max,margin,require_zero))return 1;
        double midpoint[3]={0};
        for(int d=0;d<3;d++)midpoint[d]=.5*(point[k][d]+point[(k+1)%3][d]);
        if(hm_air_point(raw,dim,midpoint,air_max,margin,require_zero))return 1;
    }
    double centroid[3]={0};
    for(int d=0;d<3;d++)centroid[d]=(point[0][d]+point[1][d]+point[2][d])/3;
    return hm_air_point(raw,dim,centroid,air_max,margin,require_zero);
}

static int hm_air_face(const MeshBinData *mesh,size_t face,const uint8_t *raw,
                        const long origin[3],const int dim[3],int air_max,int margin)
{return hm_air_face_rule(mesh,face,raw,origin,dim,air_max,margin,0);}

#include "holder_mesh_sheet.inc"
static int hm_filter_ct(Arena_T arena, const MeshBinData *mesh,
                         const uint8_t *excluded, const uint8_t *raw,
                         const long origin[3], const int dim[3],
                         int air_max, int margin, int sheet,const MeshBinData *context,HolderMeshResult *out)
{
    if(!raw || air_max<0 || air_max>255 || margin<0 || margin>INT_MAX/4 ||
       HolderMesh_filter(arena,mesh,excluded,origin,dim,out))return -1;
    if(!mesh->nf)return 0;
    UnionFind original=UF_new(arena,(int32_t)mesh->nv),remaining=UF_new(arena,(int32_t)mesh->nv);
    uint8_t *used=ARENA_CALLOC(arena,mesh->nv,1),*kept=ARENA_CALLOC(arena,mesh->nv,1);
    uint8_t *whole=ARENA_ALLOC(arena,mesh->nv);memset(whole,1,mesh->nv);
    int32_t *label=ARENA_ALLOC(arena,mesh->nv*sizeof *label);
    for(size_t v=0;v<mesh->nv;v++)label[v]=-1;
    for(size_t f=0;f<mesh->nf;f++){
        const int32_t *t=mesh->faces+3*f;
        for(int k=0;k<3;k++)used[t[k]]=1;
        uf_union(&original,t[0],t[1]);uf_union(&original,t[0],t[2]);
    }
    size_t count=0;
    for(size_t v=0;v<mesh->nv;v++)if(used[v]){
        int32_t root=uf_find(&original,(int32_t)v);
        if(label[root]<0){
            if(count>=out->components || out->component[count].first_vertex!=v)return -1;
            label[root]=(int32_t)count++;
        }
    }
    if(count!=out->components)return -1;
    for(size_t f=0;f<mesh->nf;f++){
        const int32_t *t=mesh->faces+3*f;
        const HolderMeshComponent *c=out->component+label[uf_find(&original,t[0])];
        /* Away from holder-intersecting components, only an observed-air
         * witness adjoining provider zeros qualifies. This catches false
         * caps at the scan mask without classifying weak interior CT. */
        if(!out->face_rejection[f] &&
           hm_air_face_rule(mesh,f,raw,origin,dim,air_max,margin,!c->excluded_vertices))out->face_rejection[f]=2;
    }
    if(sheet){
        size_t *target_face=ARENA_ALLOC(arena,mesh->nf*sizeof *target_face),ntarget=0;
        for(size_t f=0;f<mesh->nf;f++){
            const HolderMeshComponent *c=out->component+label[uf_find(&original,mesh->faces[3*f])];
            if(!out->face_rejection[f] && c->excluded_vertices && !c->unknown_vertices)target_face[ntarget++]=f;
        }
        if(hm_sheet_apply(arena,mesh,excluded,raw,origin,dim,&original,label,out,mesh,target_face,ntarget,out) ||
           hms_context_apply(arena,context,mesh,target_face,ntarget,excluded,raw,origin,dim,out))return -1;
    }
    for(size_t f=0;f<mesh->nf;f++){
        const int32_t *t=mesh->faces+3*f;
        if(!out->face_rejection[f]){
            for(int k=0;k<3;k++)kept[t[k]]=1;
            uf_union(&remaining,t[0],t[1]);uf_union(&remaining,t[0],t[2]);
        }
    }
    for(size_t v=0;v<mesh->nv;v++)if(kept[v] && hm_sample(excluded,origin,dim,mesh->verts+3*v)!=1)
        whole[uf_find(&remaining,(int32_t)v)]=0;
    for(size_t c=0;c<count;c++){out->component[c].removed_faces=0;out->component[c].air_faces=0;}
    out->removed_faces=out->kept_faces=out->rejected=out->partial=0;
    for(size_t f=0;f<mesh->nf;f++){
        const int32_t *t=mesh->faces+3*f;HolderMeshComponent *c=out->component+label[uf_find(&original,t[0])];
        if(!out->face_rejection[f] && whole[uf_find(&remaining,t[0])])out->face_rejection[f]=1;
        if(out->face_rejection[f]){
            out->removed_faces++;c->removed_faces++;
            if(out->face_rejection[f]==2){out->air_faces++;c->air_faces++;}
            if(out->face_rejection[f]==3){out->sheet_faces++;c->sheet_faces++;}
        }else memcpy(out->faces+3*out->kept_faces++,t,3*sizeof *t);
    }
    for(size_t c=0;c<count;c++){
        HolderMeshComponent *p=out->component+c;p->reject=p->removed_faces==p->faces;
        out->rejected+=p->reject;out->partial+=!p->reject && (p->excluded_vertices>0 || p->removed_faces>0);
    }
    return 0;
}

int HolderMesh_filter_ct(Arena_T arena,const MeshBinData *mesh,const uint8_t *excluded,const uint8_t *raw,
                         const long origin[3],const int dim[3],int air_max,int margin,HolderMeshResult *out)
{return hm_filter_ct(arena,mesh,excluded,raw,origin,dim,air_max,margin,0,NULL,out);}
int HolderMesh_filter_ct_sheet(Arena_T arena,const MeshBinData *mesh,const uint8_t *excluded,const uint8_t *raw,
                               const long origin[3],const int dim[3],int air_max,int margin,HolderMeshResult *out)
{return hm_filter_ct(arena,mesh,excluded,raw,origin,dim,air_max,margin,1,NULL,out);}
int HolderMesh_filter_ct_sheet_context(Arena_T arena,const MeshBinData *mesh,const MeshBinData *context,
                                       const uint8_t *excluded,const uint8_t *raw,const long origin[3],const int dim[3],
                                       int air_max,int margin,HolderMeshResult *out)
{return hm_filter_ct(arena,mesh,excluded,raw,origin,dim,air_max,margin,1,context,out);}

static int hm_air_selftest(Arena_T arena)
{
    const int dim[]={20,20,32};const long origin[]={0,0,0};
    uint8_t *raw=ARENA_CALLOC(arena,20*20*32,1),*mask=ARENA_CALLOC(arena,20*20*32,1);
    for(int z=0;z<20;z++)for(int y=0;y<20;y++)for(int x=0;x<32;x++){
        size_t at=((size_t)z*20+(size_t)y)*32+(size_t)x;
        raw[at]=(uint8_t)(x<=8 || x>=23?120:0);mask[at]=(uint8_t)(x<13);
    }
    float xyz[36]={0};int32_t faces[30]={0};
    for(int i=0;i<6;i++)for(int k=0;k<2;k++){
        xyz[6*i+3*k]=8;xyz[6*i+3*k+1]=(float)(8+k);xyz[6*i+3*k+2]=(float)(4+4*i);
    }
    for(int i=0;i<5;i++){
        int32_t q[]={2*i,2*i+1,2*i+2,2*i+1,2*i+3,2*i+2};memcpy(faces+6*i,q,sizeof q);
    }
    MeshBinData mesh={0};mesh.nv=12;mesh.nf=10;mesh.verts=xyz;mesh.faces=faces;
    HolderMeshResult r={0};int fail=HolderMesh_filter_ct(arena,&mesh,mask,raw,origin,dim,80,3,&r)!=0;
    if(!fail){
        fail+=r.components!=1 || r.rejected || r.air_faces!=6 || r.removed_faces!=8 || r.kept_faces!=2;
        fail+=memcmp(r.faces,faces+24,6*sizeof *faces)!=0;
        for(size_t f=0;f<10;f++)fail+=r.face_rejection[f]!=(f<2?1:f<8?2:0);
    }
    /* A material witness in the interior defeats a vertex-only air test. */
    memset(raw,0,20*20*32);raw[(8*20+8)*32+14]=80;
    fail+=hm_air_face(&mesh,4,raw,origin,dim,80,3)!=0;
    raw[(8*20+8)*32+14]=79;fail+=hm_air_face(&mesh,4,raw,origin,dim,80,3)!=1;
    /* One bright corner cannot qualify another corner four voxels away. */
    memset(raw,0,20*20*32);raw[(8*20+8)*32+12]=120;
    fail+=hm_air_face(&mesh,4,raw,origin,dim,80,3)!=1;
    const int short_dim[]={9,20,32};fail+=hm_air_face(&mesh,4,raw,origin,short_dim,80,3)!=0;
    memset(raw,50,20*20*32);memset(mask,0,20*20*32);
    fail+=HolderMesh_filter_ct(arena,&mesh,mask,raw,origin,dim,80,3,&r)!=0 || r.removed_faces || r.kept_faces!=10;
    /* The same weak interior signal remains untouched. A provider-zero plane
     * next to the unsupported source faces makes them observable mask caps.
     * Actual bright material and an unknown halo still veto air rejection. */
    memset(raw+9*20*32,0,20*32);
    fail+=HolderMesh_filter_ct(arena,&mesh,mask,raw,origin,dim,80,3,&r)!=0 || r.air_faces!=10 || r.kept_faces;
    raw[(8*20+8)*32+14]=120;
    fail+=hm_air_face_rule(&mesh,4,raw,origin,dim,80,3,1)!=0;
    fail+=hm_air_face_rule(&mesh,4,raw,origin,short_dim,80,3,1)!=0;
    fprintf(stderr,"[selftest] holder observed air: interior signal, unknown halo, mixed fragments and original face IDs: %d failures\n",fail);
    return fail;
}

int HolderMesh_selftest(void)
{
    Arena_T arena = Arena_new(); int fail = 0;
    fail+=hm_air_selftest(arena);
    fail+=hms_selftest(arena);
    uint8_t mask[3*8*8] = {0};
    for (int z = 0; z < 3; z++) for (int y = 0; y < 8; y++) for (int x = 0; x < 4; x++) mask[(z*8+y)*8+x] = 1;
    /* holder, mixed papyrus, and missing-context components; an unused vertex
     * outside the scan must not change the holder component's classification. */
    const float p[] = {0,1,1, 1,1,1, 1,2,1, 0,3,2, 1,3,2, 1,3,6, 0,6,1, 1,6,1, 3,6,1, 100,100,100};
    const int32_t triangles[] = {0,1,2, 3,4,5, 6,7,8};
    MeshBinData m = {0}; m.nv=10; m.nf=3; m.verts=(float *)p; m.faces=(int32_t *)triangles;
    const long origin[] = {0,0,0}; const int dim[] = {3,8,8}; HolderMeshResult out;
    fail += HolderMesh_filter(arena,&m,mask,origin,dim,&out) != 0;
    if (!fail) {
        fail += out.components!=3 || out.rejected!=1 || out.partial!=2 || out.removed_faces!=1 || out.kept_faces!=2 ||
            out.unknown_vertices!=1 || memcmp(out.faces,triangles+3,6*sizeof *triangles) ||
            out.component[0].first_vertex!=0 || out.component[1].reject || out.component[2].reject;
    }
    float edge[] = {1,1,3.5f}; fail += hm_sample(mask,origin,dim,edge)!=0; /* one unmasked interpolation corner */
    edge[0]=2; edge[2]=3; fail += hm_sample(mask,origin,dim,edge)!=1; /* observed upper slab boundary */
    edge[0]=NAN; fail += hm_sample(mask,origin,dim,edge)!=-1;
    m.nf=0; fail += HolderMesh_filter(arena,&m,mask,origin,dim,&out)!=0 || out.components || out.kept_faces;
    fprintf(stderr,"[selftest] holder mesh: whole components only, original vertex IDs, mixed/unknown material retained: %s (%d failures)\n",fail?"FAIL":"ok",fail);
    Arena_dispose(&arena); return fail;
}
