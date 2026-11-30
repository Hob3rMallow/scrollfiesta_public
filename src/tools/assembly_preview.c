/* Diagnostic colour overlay of an existing native CT bake.
 * No assembly, UV edits, inferred surfaces, or acceptance decisions occur here.
 * An unfinished source domain stays visible in amber. The compact sibling
 * removes only wholly empty horizontal bands; row provenance is recorded. */
#include "../common/mesh_bin.h"
#include "../common/tiff_io.h"
#include "../common/ves_png.h"
#include "../common/ves_platform.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Review {
    MeshBinData mesh;
    int32_t *chart, *parent;
    uint8_t *present, *status;
    size_t nc, certified, provisional, certified_charts, provisional_charts;
} Review;

static int32_t root(Review *r,int32_t c)
{
    while(r->parent[c]!=c){r->parent[c]=r->parent[r->parent[c]];c=r->parent[c];}
    return c;
}

static int number(const char *text,long *out)
{
    char *end=NULL;long n=strtol(text,&end,10);
    if(end==text || (*end && *end!='\r' && *end!='\n') || n<0 || n>INT_MAX)return -1;
    *out=n;return 0;
}

static int read_status(Review *r,const char *labels,const char *seams,const char *domains)
{
    FILE *fp=fopen(labels,"rb");char line[4096];int rc=-1;
    if(!fp)return -1;
    r->chart=malloc(r->mesh.nv*sizeof *r->chart);if(!r->chart)goto done;
    if(fread(r->chart,sizeof *r->chart,r->mesh.nv,fp)!=r->mesh.nv || fgetc(fp)!=EOF)goto done;
    fclose(fp);fp=NULL;
    for(size_t i=0;i<r->mesh.nv;i++){
        if(r->chart[i]<0 || (size_t)r->chart[i]>r->mesh.nv)return -1;
        if((size_t)r->chart[i]+1>r->nc)r->nc=(size_t)r->chart[i]+1;
    }
    r->parent=malloc(r->nc*sizeof *r->parent);
    r->present=calloc(r->nc,1);r->status=calloc(r->nc,1);
    if(!r->parent || !r->present || !r->status)return -1;
    for(size_t c=0;c<r->nc;c++)r->parent[c]=(int32_t)c;
    for(size_t i=0;i<r->mesh.nv;i++)r->present[r->chart[i]]=1;
    fp=fopen(seams,"rb");if(!fp || !fgets(line,sizeof line,fp))goto done;
    if(strncmp(line,"relation,chart_a,chart_b,",23))goto done;
    while(fgets(line,sizeof line,fp)){
        char *col[17],*p=line;int count=0;
        for(;;){col[count++]=p;p=strchr(p,',');if(!p || count==17)break;*p++=0;}
        long a,b,required;
        if(count!=17 || number(col[1],&a) || number(col[2],&b) || number(col[13],&required))goto done;
        if(!required)continue;
        if((size_t)a>=r->nc || (size_t)b>=r->nc || !r->present[a] || !r->present[b])goto done;
        int32_t x=root(r,(int32_t)a),y=root(r,(int32_t)b);
        r->parent[x>y?x:y]=x<y?x:y;
    }
    if(ferror(fp))goto done;fclose(fp);
    fp=fopen(domains,"rb");if(!fp || !fgets(line,sizeof line,fp))goto done;
    if(strcmp(line,"domain,charts,source_area,status\n") &&
       strcmp(line,"domain,charts,source_area,status\r\n"))goto done;
    while(fgets(line,sizeof line,fp)){
        int c;size_t count,actual=0;double area;char state[32];
        if(sscanf(line,"%d,%zu,%lf,%31s",&c,&count,&area,state)!=4 ||
           c<0 || (size_t)c>=r->nc || !r->present[c] || root(r,c)!=c || r->status[c])goto done;
        for(size_t j=0;j<r->nc;j++)if(r->present[j] && root(r,(int32_t)j)==c)actual++;
        if(count!=actual)goto done;
        if(!strcmp(state,"certified")){r->status[c]=1;r->certified++;r->certified_charts+=count;}
        else if(!strcmp(state,"unfinished")){r->status[c]=2;r->provisional++;r->provisional_charts+=count;}
        else goto done;
    }
    if(ferror(fp))goto done;
    for(size_t c=0;c<r->nc;c++)if(r->present[c] && !r->status[root(r,(int32_t)c)])goto done;
    rc=0;
done:
    if(fp)fclose(fp);return rc;
}

/* Same half-pixel sampling and sub-pixel centroid rule as Rawtex_write_tif.
 * OR the classes: any provisional contributor makes an overlap provisional. */
static int raster_status(Review *r,uint8_t *mask,int W,int H,double u0,double v0,double du,double dv)
{
    for(size_t f=0;f<r->mesh.nf;f++){
        double u[3],v[3];uint8_t state=0;
        for(int k=0;k<3;k++){
            size_t i=(size_t)r->mesh.faces[3*f+k];int32_t c=r->chart[i];
            state|=r->status[root(r,c)];
            u[k]=(MeshBin_uv(&r->mesh,2*i)-u0)/du;
            v[k]=(MeshBin_uv(&r->mesh,2*i+1)-v0)/dv;
            if(!isfinite(u[k]) || !isfinite(v[k]) || fabs(u[k])>INT_MAX/4 || fabs(v[k])>INT_MAX/4)return -1;
        }
        double a=(u[1]-u[0])*(v[2]-v[0])-(v[1]-v[0])*(u[2]-u[0]);
        if(fabs(a)<1e-12)continue;
        int x0=(int)ceil(fmin(u[0],fmin(u[1],u[2]))-.501);
        int x1=(int)floor(fmax(u[0],fmax(u[1],u[2]))+.001);
        int y0=(int)ceil(fmin(v[0],fmin(v[1],v[2]))-.501);
        int y1=(int)floor(fmax(v[0],fmax(v[1],v[2]))+.001);
        if(x0<0)x0=0;if(y0<0)y0=0;if(x1>=W)x1=W-1;if(y1>=H)y1=H-1;
        int hit=0;
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            double p=x+.5-u[0],q=y+.5-v[0];
            double l1=(p*(v[2]-v[0])-q*(u[2]-u[0]))/a;
            double l2=((u[1]-u[0])*q-(v[1]-v[0])*p)/a;
            if(l1 < -1e-9 || l2 < -1e-9 || 1-l1-l2 < -1e-9)continue;
            mask[(size_t)y*W+x]|=state;hit=1;
        }
        if(!hit){
            int x=(int)floor((u[0]+u[1]+u[2])/3),y=(int)floor((v[0]+v[1]+v[2])/3);
            if(x>=0 && x<W && y>=0 && y<H)mask[(size_t)y*W+x]|=state;
        }
    }
    return 0;
}

static void colour(uint8_t gray,uint8_t coverage,uint8_t state,uint8_t *rgb)
{
    if(!coverage){rgb[0]=rgb[1]=rgb[2]=0;return;}
    if(state==1){rgb[0]=rgb[1]=rgb[2]=gray;return;}
    /* Amber for provisional; magenta explicitly flags unclassified coverage. */
    const int tint[2][3]={{255,170,35},{220,80,220}};
    for(int k=0;k<3;k++)rgb[k]=(uint8_t)((3*gray+2*tint[state?0:1][k]+2)/5);
}

static int compact_rows(const uint8_t *coverage,int W,int H,int *rows)
{
    int used=0;
    for(int y=0;y<H;){
        int start=y,occupied=0;
        for(int x=0;x<W;x++)if(coverage[(size_t)y*W+x]){occupied=1;break;}
        if(occupied){rows[used++]=y++;continue;}
        do{
            y++;if(y==H)break;occupied=0;
            for(int x=0;x<W;x++)if(coverage[(size_t)y*W+x]){occupied=1;break;}
        }while(!occupied);
        int keep=y-start;if(keep>24)keep=24;
        for(int k=0;k<keep;k++)rows[used++]=start+k;
    }
    return used;
}

static int render(const char *mesh,const char *labels,const char *seams,const char *domains,
                  const char *texture,const char *coverage,const char *prefix,
                  double u0,double v0,double du,double dv)
{
    Review r={0};Arena_T arena=Arena_new();uint8_t *gray=NULL,*cover=NULL,*mask=NULL,*rgb=NULL;
    int W,H,D,cw,ch,cd,rc=-1,*rows=NULL;char path[4096];FILE *report=NULL;
    if(!(du>0 && dv>0) || !isfinite(u0) || !isfinite(v0) || !isfinite(du) || !isfinite(dv))goto done;
    if(MeshBin_read_precise_malloc(mesh,&r.mesh) || !(r.mesh.uv || r.mesh.uv64))goto done;
    if(read_status(&r,labels,seams,domains))goto done;
    if(TiffIO_load(arena,texture,&gray,&D,&H,&W) ||
       TiffIO_load(arena,coverage,&cover,&cd,&ch,&cw) || D!=1 || cd!=1 || W!=cw || H!=ch)goto done;
    size_t n=(size_t)W*H;if(!n || n>INT_MAX/6)goto done;
    mask=calloc(n,1);rgb=malloc(3*n);rows=malloc((size_t)H*sizeof *rows);
    if(!mask || !rgb || !rows || raster_status(&r,mask,W,H,u0,v0,du,dv))goto done;
    size_t painted=0,provisional=0,certified=0,unknown=0,direct_unknown=0;
    /* Native pinhole fill has CT but no triangle at the pixel centre. Use the
     * nearest ring of actual face footprints solely to colour that existing CT. */
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        size_t i=(size_t)y*W+x;uint8_t state=mask[i];
        if(cover[i] && !state){
            if(cover[i]==255)direct_unknown++;
            for(int radius=1;radius<=6 && !state;radius++)
                for(int oy=-radius;oy<=radius;oy++)for(int ox=-radius;ox<=radius;ox++){
                    if(abs(ox)!=radius && abs(oy)!=radius)continue;
                    int xx=x+ox,yy=y+oy;
                    if(xx>=0 && xx<W && yy>=0 && yy<H)state|=mask[(size_t)yy*W+xx];
                }
        }
        if(cover[i]){painted++;if(!state)unknown++;else if(state&2)provisional++;else certified++;}
        colour(gray[i],cover[i],state,rgb+3*i);
    }
    /* Unmapped directly painted pixels indicate mismatched inputs, not an
     * excuse to silently label them certified. */
    if(direct_unknown){fprintf(stderr,"[review] %zu directly painted pixels have no mesh owner\n",direct_unknown);goto done;}
    if(ves_ensure_parent_dir(prefix))goto done;
    snprintf(path,sizeof path,"%s_tinted.png",prefix);
    if(VesPng_write_rgb(path,rgb,W,H))goto done;
    int compact_h=compact_rows(cover,W,H,rows);
    for(int y=0;y<compact_h;y++)if(rows[y]!=y)
        memmove(rgb+(size_t)y*W*3,rgb+(size_t)rows[y]*W*3,(size_t)W*3);
    snprintf(path,sizeof path,"%s_tinted_compact.png",prefix);
    if(VesPng_write_rgb(path,rgb,W,compact_h))goto done;
    snprintf(path,sizeof path,"%s_review.json",prefix);report=fopen(path,"wb");if(!report)goto done;
    fprintf(report,"{\"schema\":\"assembly-status-preview-v1\",\"diagnostic_only\":true,"
        "\"certified_domains\":%zu,\"provisional_domains\":%zu,\"certified_charts\":%zu,\"provisional_charts\":%zu,"
        "\"rendered_faces\":%zu,\"painted_pixels\":%zu,\"certified_pixels\":%zu,\"provisional_pixels\":%zu,"
        "\"unclassified_pixels\":%zu,\"direct_unclassified_pixels\":%zu,\"width\":%d,\"height\":%d,"
        "\"compact_height\":%d,\"removed_empty_rows\":%d,"
        "\"legend\":{\"gray\":\"certified domain\",\"amber\":\"provisional domain\",\"magenta\":\"unclassified filled pixel\",\"black\":\"no rendered material\"},"
        "\"compact_policy\":\"only wholly uncovered horizontal rows are removed; no occupied row, scaling, UV or geometry changes\","
        "\"origin_uv\":[%.17g,%.17g],\"step_uv\":[%.17g,%.17g],\"compact_source_rows\":[",
        r.certified,r.provisional,r.certified_charts,r.provisional_charts,r.mesh.nf,painted,certified,provisional,
        unknown,direct_unknown,W,H,compact_h,H-compact_h,u0,v0,du,dv);
    for(int y=0;y<compact_h;y++)fprintf(report,"%s%d",y?",":"",rows[y]);
    fprintf(report,"]}\n");if(ferror(report))goto done;if(fclose(report)){report=NULL;goto done;}report=NULL;
    fprintf(stderr,"[review] %zu certified + %zu provisional domains; %zu faces; %zu amber pixels; %d empty rows removed; %zu unclassified\n",
        r.certified,r.provisional,r.mesh.nf,provisional,H-compact_h,unknown);
    rc=0;
done:
    if(report)fclose(report);
    free(rows);free(mask);free(rgb);free(r.chart);free(r.parent);free(r.present);free(r.status);
    MeshBin_dispose(&r.mesh);Arena_dispose(&arena);return rc;
}

static int selftest(void)
{
    int bad=0;uint8_t rgb[3];
    colour(100,255,1,rgb);bad|=rgb[0]!=100 || rgb[1]!=100 || rgb[2]!=100;
    colour(100,255,2,rgb);bad|=!(rgb[0]>rgb[1] && rgb[1]>rgb[2]);
    colour(100,255,3,rgb);bad|=!(rgb[0]>rgb[1] && rgb[1]>rgb[2]);
    colour(0,255,2,rgb);bad|=rgb[0]==0; /* black CT is material, not empty canvas */
    colour(200,0,2,rgb);bad|=rgb[0] || rgb[1] || rgb[2];
    uint8_t cov[80*4]={0};int rows[80];cov[2*4+1]=255;cov[77*4+2]=128;
    int n=compact_rows(cov,4,80,rows),hits=0;
    for(int i=0;i<n;i++){if(rows[i]==2 || rows[i]==77)hits++;if(i && rows[i]<=rows[i-1])bad=1;}
    bad|=n>=80 || hits!=2;
    /* Integration fixture: selected source seam joins two charts into an
     * unfinished domain; independent certified material remains gray. */
    char dir[512],mesh[600],labels[600],seams[600],domains[600],texture[600],coverage[600],prefix[600];
    ves_mkdir(VES_SELFTEST_DIR);
    snprintf(dir,sizeof dir,VES_SELFTEST_DIR "/assembly_preview_%d",(int)ves_getpid());ves_mkdir(dir);
    snprintf(mesh,sizeof mesh,"%s/mesh.vmesh",dir);snprintf(labels,sizeof labels,"%s/chart.i32",dir);
    snprintf(seams,sizeof seams,"%s/seams.csv",dir);snprintf(domains,sizeof domains,"%s/domains.csv",dir);
    snprintf(texture,sizeof texture,"%s/ct.tif",dir);snprintf(coverage,sizeof coverage,"%s/coverage.tif",dir);
    snprintf(prefix,sizeof prefix,"%s/preview",dir);
    float xyz[27]={0},uv[18]={0,0,2,0,0,2, 2,0,4,0,2,2, 6,0,8,0,6,2};
    int32_t faces[9]={0,1,2,3,4,5,6,7,8},chart[9]={0,0,0,1,1,1,2,2,2};
    bad|=MeshBin_write(mesh,xyz,9,faces,3,uv)!=0;
    FILE *fp=fopen(labels,"wb");if(!fp)return 1;bad|=fwrite(chart,sizeof chart,1,fp)!=1;fclose(fp);
    fp=fopen(seams,"wb");if(!fp)return 1;
    fputs("relation,chart_a,chart_b,declared_observations,evaluated_observations,invalid,mass,supported_mass,rms,complete,parity,source_run,pass,repair_required,reconstructed,relation_flags,original_mesh_cut\n"
          "0,0,1,2,2,0,2,2,0,1,1,1,1,1,0,0,0\n",fp);fclose(fp);
    fp=fopen(domains,"wb");if(!fp)return 1;
    fputs("domain,charts,source_area,status\n0,2,4,unfinished\n2,1,2,certified\n",fp);fclose(fp);
    uint8_t gray[16],cover[16]={0};memset(gray,100,sizeof gray);
    cover[0]=cover[1]=cover[2]=cover[3]=cover[6]=cover[7]=255;
    cover[8]=cover[10]=cover[14]=255;
    bad|=TiffIO_save(texture,gray,1,2,8)!=0;bad|=TiffIO_save(coverage,cover,1,2,8)!=0;
    bad|=render(mesh,labels,seams,domains,texture,coverage,prefix,0,0,1,1)!=0;
    /* A supplied audit with an omitted member must be refused. */
    fp=fopen(domains,"wb");if(!fp)return 1;
    fputs("domain,charts,source_area,status\n0,1,4,unfinished\n2,1,2,certified\n",fp);fclose(fp);
    bad|=render(mesh,labels,seams,domains,texture,coverage,prefix,0,0,1,1)==0;
    if(!bad)ves_selftest_clean(dir);
    fprintf(stderr,"[selftest] assembly preview: provisional material, CT tint, source-domain membership and lossless empty-band removal: %s\n",bad?"FAILED":"PASSED");
    return bad?1:0;
}

int main(int argc,char **argv)
{
    if(argc==2 && !strcmp(argv[1],"--selftest"))return selftest();
    if(argc!=12){fprintf(stderr,"usage: assembly_preview mesh.vmesh chart.i32 seams.csv domains.csv CT.tif coverage.tif prefix u0 v0 du dv\n");return 2;}
    double p[4];for(int i=0;i<4;i++){char *end=NULL;p[i]=strtod(argv[8+i],&end);if(end==argv[8+i] || *end)return 2;}
    return render(argv[1],argv[2],argv[3],argv[4],argv[5],argv[6],argv[7],p[0],p[1],p[2],p[3])?1:0;
}
