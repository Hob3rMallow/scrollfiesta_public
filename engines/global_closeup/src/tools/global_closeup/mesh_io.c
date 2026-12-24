#include "mesh_io.h"
#include "common/mesh_bin.h"
#include <stdlib.h>
#include "common/strip_layout.h"

/* Use the actual strip planner. A connected frame can span multiple
 * lines, and a single line may contain many qualified frames. */
static int gc_turns(Arena_T arena, FILE *out, StripParams *params, StripPage *page,
                    StripColumns *cols, GCSubmask get_mask, void *ctx) {
    size_t n=page->n_pieces;
    int height=0;
    StripTurn *turns=ARENA_CALLOC(arena,n,sizeof *turns);
    const StripColumns **prof=ARENA_CALLOC(arena,n,sizeof *prof);
    if(!turns||!prof)return -1;
    for(size_t i=0;i<n;i++){
        StripPiece p=page->pieces[i];
        int w=p.x1-p.x0,h=p.y1-p.y0,least=w<h?w:h;
        if(least>height)height=least;
    }
    fprintf(out,",\"height_limit\":%d,\"turns\":[",height);
    size_t changed=0;
    for(size_t i=0;i<n;i++){
        StripPiece p=page->pieces[i];
        int w=p.x1-p.x0,h=p.y1-p.y0;
        if(h<=height)continue;
        uint8_t *mask=calloc((size_t)w*h,1);
        if(!mask)return -1;
        turns[i].rot=90;
        StripColumns *v=ARENA_CALLOC(arena,1,sizeof *v);
        int bad=!v||get_mask(ctx,p.x0,p.y0,w,h,mask)||
                StripLayout_columns_turned(arena,mask,w,h,turns[i],v);
        free(mask);
        if(bad)return -1;
        int64_t total=0;
        for(int k=0;k<v->W;k++)total+=v->count[k];
        if(total!=p.covered)return -1;
        prof[i]=v;
        fprintf(out,"%s[%zu,90,0]",changed?",":"",i);
        changed++;
    }
    StripPage after={0};
    if(StripLayout_plan_pieces(arena,cols,page->pieces,n,turns,prof,params,&after)||
       after.n_pieces!=n||after.main_area_vox2!=page->main_area_vox2||
       after.tray_area_vox2!=page->tray_area_vox2||after.n_tray!=page->n_tray)return -1;
    size_t main=0;
    for(size_t k=0;k<after.n_lines;k++){
        if((int64_t)after.lines[k].h*after.flow_width>params->max_line_pixels)return -1;
        main+=!after.lines[k].tray;
    }
    fprintf(out,"],\"turned\":{\"review_lines\":%zu,\"all_lines\":%zu,\"tray_lines\":%zu,"
                "\"flow_width\":%d,\"split\":%zu}",main,after.n_lines,after.n_lines-main,after.flow_width,after.n_split);
    return 0;
}

int gc_lines(const char *path, const char *ledger, int64_t line_limit, int32_t w, int32_t h, int32_t *top, int32_t *bottom, int32_t *count, GCSubmask get_mask, void *ctx) {
    StripParams params;
    StripLayout_params_default(&params,1.,1.);
    if(line_limit<=0)return -1;
    params.max_line_pixels=line_limit;
    Arena_T arena=Arena_new();
    StripColumns cols={w,h,top,bottom,count};
    StripPage page={0};
    int status=StripLayout_plan(arena,&cols,&params,&page);
    if (!status) {
        FILE *out=fopen(path,"wb");
        if (out) {
            size_t main=0;
            for(size_t k=0;k<page.n_lines;k++)main+=!page.lines[k].tray;
            fprintf(out,"{\"max_line_pixels\":%lld,",(long long)line_limit);
            fprintf(out,"\"review_lines\":%zu,\"all_lines\":%zu,\"tray_lines\":%zu,"
                        "\"flow_width\":%d,\"page_width\":%d,\"page_height\":%d,"
                        "\"pieces\":%zu,\"tray_pieces\":%zu,\"split\":%zu,\"total\":%.0f,\"tray\":%.0f",
                    main,page.n_lines,page.n_lines-main,page.flow_width,page.W,page.H,page.n_pieces,page.n_tray,
                    page.n_split,page.main_area_vox2+page.tray_area_vox2,page.tray_area_vox2);
            if(get_mask)status=gc_turns(arena,out,&params,&page,&cols,get_mask,ctx);
            fputs("}\n",out);
            if(ferror(out))status=-1;
            if(fclose(out))status=-1;
        } else status=-1;
    }
    if (!status && ledger) {
        FILE *out=fopen(ledger,"wb");
        if (out) {
            fprintf(out,"{\"plan_only\":true,\"source_w\":%d,\"source_h\":%d,\"covered_px\":%.0f,",
                    w,h,page.main_area_vox2+page.tray_area_vox2);
            status=StripLayout_write_ledger(out,&page,&params);
            fputs("}\n",out);
            if(ferror(out))status=-1;
            if(fclose(out))status=-1;
        } else status=-1;
    }
    Arena_dispose(&arena);
    return status;
}
int gc_dimensions(const char *path,uint64_t *nv,uint64_t *nf) {
    MeshBinHeader h={0};
    if (MeshBin_header(path,&h) || h.flags!=(MESH_BIN_HAS_UV|MESH_BIN_UV_F64)) return -1;
    *nv=h.nv;
    *nf=h.nf;
    return 0;
}
int gc_load(const char *path, GCInput *out) {
    MeshBinData m = {0};
    if (MeshBin_read_precise_malloc(path,&m)) return -1;
    if (!m.uv64) { MeshBin_dispose(&m); return -1; }
    out->verts=m.verts; out->uv64=m.uv64; out->faces=m.faces; out->nv=m.nv; out->nf=m.nf;
    return 0;
}
void gc_release(GCInput *m) {
    free(m->verts); free(m->uv64); free(m->faces);
}
int gc_write(const char *path,const float *v,size_t nv,const int32_t *f,size_t nf,const double *uv) {
    return MeshBin_write_uv64(path,v,nv,f,nf,uv);
}
