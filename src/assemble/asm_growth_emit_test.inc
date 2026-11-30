typedef struct AlfEmitTestEdge { int32_t a,b; } AlfEmitTestEdge;
static int alf_emit_test_edge_order(const void *x,const void *y)
{
    const AlfEmitTestEdge *a=x,*b=y;
    return a->a<b->a?-1:a->a>b->a?1:a->b<b->b?-1:a->b>b->b;
}

/* Exact shared edge identities are independent of the emitter's cell levels.
 * An interior unmatched edge is a hole/T-junction, even on a perfectly flat
 * surface where every triangle individually has an isometric Jacobian. */
static size_t alf_emit_test_cracks(const AlfOut *out,double u0,double v0,double width,double height)
{
    AlfEmitTestEdge *edges=malloc(3*out->nf*sizeof *edges);if(!edges)return SIZE_MAX;
    for(size_t t=0;t<out->nf;t++)for(int q=0;q<3;q++){
        int32_t a=out->faces[3*t+q],b=out->faces[3*t+(q+1)%3];
        edges[3*t+q]=(AlfEmitTestEdge){a<b?a:b,a<b?b:a};
    }
    qsort(edges,3*out->nf,sizeof *edges,alf_emit_test_edge_order);size_t cracks=0;
    for(size_t i=0;i<3*out->nf;){
        size_t j=i+1;while(j<3*out->nf && edges[j].a==edges[i].a && edges[j].b==edges[i].b)j++;
        if(j-i!=2){
            const double *a=out->uv+2*(size_t)edges[i].a,*b=out->uv+2*(size_t)edges[i].b;
            int border=(a[0]==u0 && b[0]==u0) || (a[0]==u0+width && b[0]==u0+width) ||
                (a[1]==v0 && b[1]==v0) || (a[1]==v0+height && b[1]==v0+height);
            if(j-i!=1 || !border)cracks++;
        }
        i=j;
    }
    free(edges);return cracks;
}

static int alf_selftest_growth_emission(void)
{
    int failures=0;
    for(int mode=0;mode<4;mode++){
        enum { W=5,H=9,N=W*H };
        uint32_t nodes[N];float xyz[3*N],saved[3*N];int32_t owners[N];uint8_t states[N];
        for(int j=0;j<H;j++)for(int i=0;i<W;i++){
            int k=j*W+i;nodes[k]=(uint32_t)k;owners[k]=0;states[k]=j?5:1;
            xyz[3*k]=(float)i;xyz[3*k+1]=(float)j;xyz[3*k+2]=0;
            if(mode==1){xyz[3*k]=(float)(1.5*sin(i/1.5));xyz[3*k+2]=(float)(1.5*(1-cos(i/1.5)));}
            if(mode==2)xyz[3*k+2]=(float)(.8*sin(i*1.57079632679489661923));
            if(mode==3){xyz[3*k]=(float)(i+j*cos(.01745329251994329577));xyz[3*k+1]=(float)(j*sin(.01745329251994329577));}
        }
        memcpy(saved,xyz,sizeof xyz);
        ApgGrown grown={0};grown.W=W;grown.H=H;grown.n=N;grown.h=1;grown.u0=10000.125;grown.v0=37.5;
        grown.node=nodes;grown.xyz=xyz;grown.owner=owners;grown.state=states;
        AlfOut out={0};ApgStats stats={0};ApgHash hash={0};Arena_T arena=Arena_new();
        int bad=apg_hash_init(&hash,128,ASM_GROW_HASH_CELL) || alf_resolve(arena,&grown,0,&hash,&out,&stats,NULL);
        double uv_area=0,maximum=INFINITY;size_t cracks=SIZE_MAX,invalid=0;
        if(!bad){
            AsmChart chart={0};chart.nv=out.nv;chart.nf=out.nf;chart.xyz=out.xyz;chart.faces=out.faces;
            AsmMetricFace *metric=malloc(out.nf*sizeof *metric);AsmMetricStats measured={0};
            if(!metric || AsmMetric_prepare(&chart,metric))bad=1;
            else {AsmMetric_measure_encoded_uv64(&chart,metric,out.uv,&measured);maximum=measured.maximum;invalid=measured.invalid;}
            free(metric);
            for(size_t t=0;t<out.nf;t++){
                const int32_t *f=out.faces+3*t;const double *a=out.uv+2*(size_t)f[0],*b=out.uv+2*(size_t)f[1],*c=out.uv+2*(size_t)f[2];
                double area=.5*((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]));
                if(!(area>0))bad=1;uv_area+=area;
            }
            cracks=alf_emit_test_cracks(&out,grown.u0,grown.v0,W-1,H-1);
            bad |= cracks!=0 || uv_area!=(W-1)*(H-1) || stats.faces!=out.nf || memcmp(xyz,saved,sizeof xyz)!=0;
            if(mode<3)bad |= invalid!=0 || maximum>ASM_GROW_STRETCH+ASM_METRIC_ROUNDOFF;
            /* A bad FINE field cannot be made to pass by deleting material.
             * It remains fully represented and explicitly fails its metric. */
            else bad |= out.nf!=2*(W-1)*(H-1) || !(maximum>2);
            if(mode==2)bad |= out.nf!=2*(W-1)*(H-1); /* the wavy fine signal must not become a flat coarse chord */
        }
        fprintf(stderr,"[growth emission selftest] %s: %zu vertices/%zu faces, sigma max %.9g, %zu interior unmatched edges, UV area %.9g, original nodes unchanged: %s\n",
            mode==0?"plane transitions":mode==1?"radius-1.5 cylinder":mode==2?"fine signal wave":"already-bad fine field retained",
            out.nv,out.nf,maximum,cracks,uv_area,bad?"FAIL":"ok");
        failures+=bad!=0;
        free(out.xyz);free(out.uv);free(out.faces);free(out.chart);apg_hash_free(&hash);Arena_dispose(&arena);
    }
    return failures;
}
