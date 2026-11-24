/* Present separately certified native pieces in disjoint horizontal intervals.
 * World vertices, faces and chart membership are copied exactly. This tool
 * neither joins nor deforms material; the input proofs remain mandatory.
 * TSV input: root<TAB>mesh<TAB>chart_labels<TAB>charts_csv, with a header.
 */
#include "../common/mesh_bin.h"
#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct CoverChart {int32_t source;size_t vertices,faces;} CoverChart;
typedef struct CoverInput {
    size_t root,nv,nf,nc,chart_offset,vertex_offset,face_offset;
    char mesh[2048],labels[2048],map[2048];
    CoverChart *charts;
    double lower[2],upper[2],shift[2];
} CoverInput;

static int compare_i32(const void *a,const void *b)
{int32_t x=*(const int32_t*)a,y=*(const int32_t*)b;return (x>y)-(x<y);}

static void strip_newline(char *text)
{size_t n=strlen(text);while(n && (text[n-1]=='\r' || text[n-1]=='\n'))text[--n]=0;}

static int chart_map(CoverInput *input)
{
    FILE *file=fopen(input->map,"rb");char line[4096];size_t capacity=0;int okay=0;
    if(!file)return -1;
    if(!fgets(line,sizeof line,file))goto done;strip_newline(line);
    if(strcmp(line,"local,source,placement_group,vertices,faces"))goto done;
    while(fgets(line,sizeof line,file)){
        size_t local,nv,nf;int source,group;char extra;
        if(sscanf(line,"%zu,%d,%d,%zu,%zu %c",&local,&source,&group,&nv,&nf,&extra)!=5 ||
           local!=input->nc || source<0 || !nv || !nf)goto done;
        if(input->nc==capacity){
            capacity=capacity?capacity*2:32;
            CoverChart *p=realloc(input->charts,capacity*sizeof *p);if(!p)goto done;input->charts=p;
        }
        input->charts[input->nc++]=(CoverChart){source,nv,nf};
    }
    okay=!ferror(file) && input->nc>0;
done:
    fclose(file);return okay?0:-1;
}

static int labels_read(const CoverInput *input,int32_t **out)
{
    FILE *file=fopen(input->labels,"rb");int okay=0;*out=NULL;
    if(!file)return -1;
    int32_t *p=malloc(input->nv*sizeof *p);
    if(p && fread(p,sizeof *p,input->nv,file)==input->nv && fgetc(file)==EOF && !ferror(file)){
        okay=1;
        for(size_t v=0;v<input->nv;v++)if(p[v]<0 || (size_t)p[v]>=input->nc){okay=0;break;}
    }
    fclose(file);if(okay)*out=p;else free(p);return okay?0:-1;
}

static int inspect(CoverInput *input,MeshBinData *mesh,const int32_t *labels)
{
    size_t *counts=calloc(2*input->nc,sizeof *counts);int okay=0;
    if(!counts || mesh->nv!=input->nv || mesh->nf!=input->nf || (!mesh->uv && !mesh->uv64))goto done;
    for(int d=0;d<2;d++){input->lower[d]=DBL_MAX;input->upper[d]=-DBL_MAX;}
    for(size_t v=0;v<mesh->nv;v++){
        counts[labels[v]]++;
        for(int d=0;d<3;d++)if(!isfinite(mesh->verts[3*v+d]))goto done;
        for(int d=0;d<2;d++){
            double u=MeshBin_uv(mesh,2*v+d);if(!isfinite(u))goto done;
            input->lower[d]=fmin(input->lower[d],u);input->upper[d]=fmax(input->upper[d],u);
        }
    }
    for(size_t f=0;f<mesh->nf;f++){
        const int32_t *v=mesh->faces+3*f;int32_t chart=labels[v[0]];
        if(labels[v[1]]!=chart || labels[v[2]]!=chart)goto done;
        counts[input->nc+chart]++;
    }
    for(size_t c=0;c<input->nc;c++)if(counts[c]!=input->charts[c].vertices || counts[input->nc+c]!=input->charts[c].faces)goto done;
    okay=1;
done:
    free(counts);return okay?0:-1;
}

static int unique_sources(const CoverInput *input,size_t n,size_t count)
{
    int32_t *ids=malloc(count*sizeof *ids);if(!ids)return -1;size_t at=0;int okay=1;
    for(size_t i=0;i<n;i++)for(size_t c=0;c<input[i].nc;c++)ids[at++]=input[i].charts[c].source;
    if(at!=count)okay=0;
    qsort(ids,count,sizeof *ids,compare_i32);
    for(size_t i=1;i<count;i++)if(ids[i]==ids[i-1])okay=0;
    free(ids);return okay?0:-1;
}

static int cover_pack(const char *list,const char *output)
{
    CoverInput *input=NULL;size_t n=0,capacity=0,nv=0,nf=0,nc=0;int okay=0;
    FILE *file=fopen(list,"rb"),*labels=NULL,*map=NULL,*receipt=NULL;char line[8192],path[2048];
    Arena_T arena=Arena_new();MeshBinStream_T writer=NULL;MeshBinData mesh={0};int32_t *ids=NULL;
    if(!file || !fgets(line,sizeof line,file))goto done;strip_newline(line);
    if(strcmp(line,"root\tmesh\tchart_labels\tcharts_csv"))goto done;
    while(fgets(line,sizeof line,file)){
        if(n==capacity){capacity=capacity?capacity*2:16;CoverInput *p=realloc(input,capacity*sizeof *p);if(!p)goto done;input=p;}
        CoverInput *p=input+n;memset(p,0,sizeof *p);n++;
        if(!strchr(line,'\n'))goto done;
        strip_newline(line);char *fields[4],*cursor=line;
        for(int k=0;k<4;k++){
            fields[k]=cursor;
            if(k<3){char *end=strchr(cursor,'\t');if(!end)goto done;*end=0;cursor=end+1;}
            else if(strchr(cursor,'\t'))goto done;
        }
        char extra;if(sscanf(fields[0],"%zu%c",&p->root,&extra)!=1)goto done;
        for(size_t prior=0;prior+1<n;prior++)if(input[prior].root==p->root)goto done;
        if(strlen(fields[1])>=sizeof p->mesh || strlen(fields[2])>=sizeof p->labels || strlen(fields[3])>=sizeof p->map)goto done;
        strcpy(p->mesh,fields[1]);strcpy(p->labels,fields[2]);strcpy(p->map,fields[3]);
        MeshBinHeader header;
        if(MeshBin_header(p->mesh,&header) || !(header.flags&MESH_BIN_HAS_UV) || chart_map(p) ||
           header.nv>INT32_MAX-nv || header.nf>SIZE_MAX-nf || p->nc>INT32_MAX-nc)goto done;
        p->nv=(size_t)header.nv;p->nf=(size_t)header.nf;p->chart_offset=nc;p->vertex_offset=nv;p->face_offset=nf;
        nv+=p->nv;nf+=p->nf;nc+=p->nc;
    }
    if(ferror(file) || !n || unique_sources(input,n,nc))goto done;
    fclose(file);file=NULL;
    snprintf(path,sizeof path,"%s/packed.vmesh",output);
    if(MeshBin_looks_complete(path))goto done; /* never replace an earlier result */
    ves_ensure_parent_dir(path);
    if(MeshBin_stream_open_uv64(arena,path,nv,nf,&writer))goto done;
    snprintf(path,sizeof path,"%s/packed_chart.i32.partial",output);labels=fopen(path,"wb");
    snprintf(path,sizeof path,"%s/charts.csv.partial",output);map=fopen(path,"wb");
    if(!labels || !map || fputs("local,source,placement_group,vertices,faces\n",map)<0)goto done;
    double cursor=0;
    for(size_t i=0;i<n;i++){
        CoverInput *p=input+i;
        if(MeshBin_read_precise_malloc(p->mesh,&mesh) || labels_read(p,&ids) || inspect(p,&mesh,ids))goto done;
        p->shift[0]=cursor-p->lower[0];p->shift[1]=-p->lower[1];
        double *uv=malloc(2*p->nv*sizeof *uv);if(!uv)goto done;
        for(size_t v=0;v<p->nv;v++)for(int d=0;d<2;d++){
            double before=MeshBin_uv(&mesh,2*v+d);uv[2*v+d]=before+p->shift[d];
            if(!isfinite(uv[2*v+d]) || fabs((uv[2*v+d]-p->shift[d])-before)>1e-8){free(uv);goto done;}
        }
        free(mesh.uv);free(mesh.uv64);mesh.uv=NULL;mesh.uv64=uv;
        if(MeshBin_stream_append(writer,&mesh))goto done;
        for(size_t v=0;v<p->nv;v++)ids[v]+=(int32_t)p->chart_offset;
        if(fwrite(ids,sizeof *ids,p->nv,labels)!=p->nv)goto done;
        for(size_t c=0;c<p->nc;c++)if(fprintf(map,"%zu,%d,%zu,%zu,%zu\n",p->chart_offset+c,p->charts[c].source,p->root,p->charts[c].vertices,p->charts[c].faces)<0)goto done;
        cursor=ceil(cursor+p->upper[0]-p->lower[0])+CLOSEUP_PIECE_GAP_PX;
        free(ids);ids=NULL;MeshBin_dispose(&mesh);
    }
    if(fclose(labels)){labels=NULL;goto done;}labels=NULL;
    if(fclose(map)){map=NULL;goto done;}map=NULL;
    if(MeshBin_stream_close(&writer,1))goto done;
    char from[2048],to[2048];
    snprintf(from,sizeof from,"%s/packed_chart.i32.partial",output);snprintf(to,sizeof to,"%s/packed_chart.i32",output);if(rename(from,to))goto done;
    snprintf(from,sizeof from,"%s/charts.csv.partial",output);snprintf(to,sizeof to,"%s/charts.csv",output);if(rename(from,to))goto done;
    snprintf(path,sizeof path,"%s/packing.json",output);receipt=fopen(path,"wb");if(!receipt)goto done;
    if(fprintf(receipt,"{\"schema\":\"native-disjoint-cover-pack-v1\",\"vertices\":%zu,\"faces\":%zu,\"charts\":%zu,\"gap\":%.17g,\"pieces\":[",nv,nf,nc,(double)CLOSEUP_PIECE_GAP_PX)<0)goto done;
    for(size_t i=0;i<n;i++){
        CoverInput *p=input+i;
        if(fprintf(receipt,"%s{\"root\":%zu,\"vertex_offset\":%zu,\"face_offset\":%zu,\"chart_offset\":%zu,\"vertices\":%zu,\"faces\":%zu,\"charts\":%zu,\"translation\":[%.17g,%.17g],\"bbox\":[%.17g,%.17g,%.17g,%.17g]}",i?",":"",p->root,p->vertex_offset,p->face_offset,p->chart_offset,p->nv,p->nf,p->nc,p->shift[0],p->shift[1],p->lower[0]+p->shift[0],p->lower[1]+p->shift[1],p->upper[0]+p->shift[0],p->upper[1]+p->shift[1])<0)goto done;
    }
    if(fputs("],\"deformation\":false,\"world_geometry_copied\":true,\"source_charts_unique\":true,\"scope\":\"Independent certified pieces in disjoint X ranges; no join claimed. Native source proofs and exact readback remain required.\"}\n",receipt)<0)goto done;
    if(fclose(receipt)){receipt=NULL;goto done;}receipt=NULL;okay=1;
done:
    if(file)fclose(file);if(labels)fclose(labels);if(map)fclose(map);if(receipt)fclose(receipt);
    if(writer)MeshBin_stream_close(&writer,0);
    MeshBin_dispose(&mesh);free(ids);for(size_t i=0;i<n;i++)free(input[i].charts);free(input);Arena_dispose(&arena);
    fprintf(stderr,"[cover pack] %zu independent pieces: %s\n",n,okay?"complete":"refused");return okay?0:1;
}

static int selftest(void)
{
    /* A physical separation is a presentation operation only. Exercise exact
     * world geometry, face offsets, double UV precision and duplicate refusal. */
    char directory[1024],a[1200],b[1200],list[1200],out[1200],path[1400];
    snprintf(directory,sizeof directory,VES_SELFTEST_DIR "/cover_pack_%d",(int)ves_getpid());
    snprintf(a,sizeof a,"%s/a.vmesh",directory);snprintf(b,sizeof b,"%s/b.vmesh",directory);
    snprintf(list,sizeof list,"%s/input.tsv",directory);snprintf(out,sizeof out,"%s/output",directory);
    ves_ensure_parent_dir(a);
    float xyz[9]={1,2,3,2,2,3,1,3,3};int32_t faces[3]={0,1,2},labels[3]={0,0,0};
    double uv[6]={-17.123456789,91, -16.123456789,91, -17.123456789,92};
    int bad=MeshBin_write_uv64(a,xyz,3,faces,1,uv) || MeshBin_write_uv64(b,xyz,3,faces,1,uv);
    FILE *file=NULL;
    for(int i=0;i<2 && !bad;i++){
        snprintf(path,sizeof path,"%s/%c.i32",directory,'a'+i);file=fopen(path,"wb");
        if(!file){bad=1;break;}bad=fwrite(labels,sizeof *labels,3,file)!=3;bad|=fclose(file)!=0;
        snprintf(path,sizeof path,"%s/%c.csv",directory,'a'+i);file=fopen(path,"wb");
        if(!file){bad=1;break;}bad|=fprintf(file,"local,source,placement_group,vertices,faces\n0,%d,0,3,1\n",101+i)<0;bad|=fclose(file)!=0;
    }
    file=fopen(list,"wb");if(!file)return 1;
    bad|=fprintf(file,"root\tmesh\tchart_labels\tcharts_csv\n1\t%s\t%s/a.i32\t%s/a.csv\n2\t%s\t%s/b.i32\t%s/b.csv\n",a,directory,directory,b,directory,directory)<0;bad|=fclose(file)!=0;
    if(!bad)bad=cover_pack(list,out);
    MeshBinData result={0};snprintf(path,sizeof path,"%s/packed.vmesh",out);
    if(!bad)bad=MeshBin_read_precise_malloc(path,&result);
    if(!bad){
        bad=result.nv!=6 || result.nf!=2 || memcmp(result.verts,xyz,sizeof xyz) || memcmp(result.verts+9,xyz,sizeof xyz);
        for(int i=0;i<3;i++)bad|=result.faces[i]!=i || result.faces[i+3]!=i+3;
        bad|=fabs(result.uv64[2]-result.uv64[0]-1)>1e-10;
        double gap=result.uv64[6]-result.uv64[2];
        bad|=gap<CLOSEUP_PIECE_GAP_PX || gap<=2*SHEET_LAYERS_APRON_PX;
    }
    MeshBin_dispose(&result);
    snprintf(path,sizeof path,"%s/packed_chart.i32",out);file=fopen(path,"rb");
    int32_t output_labels[6]={0};
    if(!file)bad=1;
    else{bad|=fread(output_labels,sizeof *output_labels,6,file)!=6 || fgetc(file)!=EOF;fclose(file);
        for(int i=0;i<6;i++)bad|=output_labels[i]!=(i<3?0:1);}
    /* Refuse a duplicated source through the actual file interface, before
     * any output mesh is produced. */
    snprintf(path,sizeof path,"%s/b.csv",directory);file=fopen(path,"wb");
    if(!file)bad=1;
    else{bad|=fprintf(file,"local,source,placement_group,vertices,faces\n0,101,0,3,1\n")<0;bad|=fclose(file)!=0;
        snprintf(path,sizeof path,"%s/rejected",directory);bad|=cover_pack(list,path)==0;}
    CoverChart ca={5,3,1},cb={5,3,1};CoverInput inputs[2]={{0},{0}};inputs[0].charts=&ca;inputs[1].charts=&cb;inputs[0].nc=inputs[1].nc=1;
    bad|=unique_sources(inputs,2,2)==0;cb.source=6;bad|=unique_sources(inputs,2,2)!=0;
    if(!bad)ves_selftest_clean(directory);
    fprintf(stderr,"[cover pack selftest] %s\n",bad?"FAILED":"PASSED");return bad?1:0;
}

int main(int argc,char **argv)
{
    if(argc==2 && !strcmp(argv[1],"--selftest"))return selftest();
    if(argc!=3){fprintf(stderr,"usage: assembly_cover_pack inputs.tsv output_directory\n");return 1;}
    return cover_pack(argv[1],argv[2]);
}
