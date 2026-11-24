/* Embedded, developable accordion: three parallel legs joined by opposite
 * half circles. Intrinsic edge lengths are preserved by the supplied UVs. */
static void aw_fold_profile(int chart,double t,double *y,double *x,double *dy,double *dx)
{
    if(chart==0){*y=20*t;*x=0;*dy=1;*dx=0;}
    else if(chart<=4){
        double a=-AW_PI/2+((double)(chart-1)+t)*AW_PI/4;
        *y=20+6*cos(a);*x=6+6*sin(a);*dy=-sin(a);*dx=cos(a);
    }else if(chart==5){*y=20-40*t;*x=12;*dy=-1;*dx=0;}
    else if(chart<=9){
        double a=-AW_PI/2-((double)(chart-6)+t)*AW_PI/4;
        *y=-20+6*cos(a);*x=18+6*sin(a);*dy=sin(a);*dx=-cos(a);
    }else{*y=-20+20*t;*x=24;*dy=1;*dx=0;}
}

static int aw_fold_test_union(const AsmRun *run,const AsmWinding *w,Arena_T arena,const size_t *owner,AsmWindingVerdict *v)
{
    size_t nc=run->n_charts,*first=ARENA_CALLOC(arena,nc+1,sizeof *first);
    size_t *list=ARENA_ALLOC(arena,(2*run->n_rels+1)*sizeof *list),*charts=ARENA_ALLOC(arena,nc*sizeof *charts);
    size_t *fill=ARENA_CALLOC(arena,nc,sizeof *fill);
    for(size_t r=0;r<run->n_rels;r++){first[run->rels[r].a+1]++;first[run->rels[r].b+1]++;}
    for(size_t c=0;c<nc;c++){first[c+1]+=first[c];charts[c]=c;}
    for(size_t r=0;r<run->n_rels;r++){
        size_t a=(size_t)run->rels[r].a,b=(size_t)run->rels[r].b;
        list[first[a]+fill[a]++]=r;list[first[b]+fill[b]++]=r;
    }
    int32_t fused[8]={0};size_t nfused=0;
    int rc=AsmWinding_union_fused(w,run,arena,charts,nc,owner,1,2,first,list,v,fused,4,1,&nfused);
    return rc || nfused!=v->fused+v->double_surface;
}

static int aw_fold_test_subset(const AsmRun *run,const AsmWinding *w,Arena_T arena,const size_t *owners)
{
    enum{NC=11};AsmRun part=*run;AsmChart ch[NC];AsmRelation rel[NC];size_t ids[NC],local[NC],owner[NC];
    for(size_t c=0;c<NC;c++){ids[c]=(c+3)%NC;local[ids[c]]=c;ch[c]=run->charts[ids[c]];owner[c]=owners[ids[c]];}
    for(size_t r=0;r<run->n_rels;r++){rel[r]=run->rels[r];rel[r].a=(int32_t)local[rel[r].a];rel[r].b=(int32_t)local[rel[r].b];}
    part.charts=ch;part.rels=rel;AsmWinding sub={0};AsmWindingVerdict v={0};
    if(AsmWinding_subset(arena,w,run,&part,ids,&sub) || !sub.pair[0].via_valid || sub.pair[0].via!=2 ||
       aw_fold_test_union(&part,&sub,arena,owner,&v) || v.cancelled_folds!=1 || v.fused)return 1;
    /* Dropping the intermediate chart cannot keep a valid fold witness. */
    ch[0]=run->charts[0];ch[1]=run->charts[10];ids[0]=0;ids[1]=10;owner[0]=1;owner[1]=2;
    part.n_charts=2;part.n_rels=0;part.n_corr=0;part.corr=NULL;
    memset(&sub,0,sizeof sub);memset(&v,0,sizeof v);
    return AsmWinding_subset(arena,w,run,&part,ids,&sub) || sub.n_pairs!=1 || sub.pair[0].via_valid ||
        sub.pair[0].via!=-1 || aw_fold_test_union(&part,&sub,arena,owner,&v) || v.cancelled_folds || v.unreached!=1;
}

static int aw_fold_test_case(const char *path,double offset,int mode)
{
    enum{NC=11,NV=15,NF=16};Arena_T arena=Arena_new(),scratch=Arena_new();
    AsmChart chart[NC];AsmRelation rel[NC];AsmCorr corr[3*NC];
    memset(chart,0,sizeof chart);memset(rel,0,sizeof rel);memset(corr,0,sizeof corr);
    double total=0,max_error=0;int failed=1;
    for(int c=0;c<NC;c++){
        AsmChart *q=chart+c;q->id=c;q->nv=NV;q->nf=NF;
        q->xyz=ARENA_ALLOC(arena,3*NV*sizeof(float));q->nrm=ARENA_ALLOC(arena,3*NV*sizeof(float));
        q->uv=ARENA_ALLOC(arena,2*NV*sizeof(float));q->faces=ARENA_ALLOC(arena,3*NF*sizeof(int32_t));
        double length[5]={0};
        for(int i=0;i<5;i++){
            double y=0,x=0,dy=0,dx=0;aw_fold_profile(c,(double)i/4,&y,&x,&dy,&dx);
            if(i){double py=0,px=0,pdy=0,pdx=0;aw_fold_profile(c,(double)(i-1)/4,&py,&px,&pdy,&pdx);length[i]=length[i-1]+hypot(y-py,x-px);}
            for(int z=0;z<3;z++){
                size_t v=(size_t)(z*5+i);float sign=mode==6?-1.0f:1.0f;
                q->xyz[3*v]=(float)(5*z);q->xyz[3*v+1]=(float)y;q->xyz[3*v+2]=(float)(x+offset);
                q->nrm[3*v]=0;q->nrm[3*v+1]=sign*(float)-dx;q->nrm[3*v+2]=sign*(float)dy;
                q->uv[2*v]=(float)(5*z);q->uv[2*v+1]=(float)(total+length[i]);
                if(mode==7){
                    float a=q->xyz[3*v],b=q->nrm[3*v];
                    q->xyz[3*v]=q->xyz[3*v+1];q->xyz[3*v+1]=q->xyz[3*v+2];q->xyz[3*v+2]=a;
                    q->nrm[3*v]=q->nrm[3*v+1];q->nrm[3*v+1]=q->nrm[3*v+2];q->nrm[3*v+2]=b;
                }
            }
        }
        total+=length[4];size_t f=0;
        for(int z=0;z<2;z++)for(int i=0;i<4;i++){
            int32_t a=z*5+i,b=a+1,d=a+5,e=d+1,tri[6]={a,d,b,b,d,e};
            memcpy(q->faces+3*f,tri,sizeof tri);f+=2;
        }
        for(int t=0;t<NF;t++)for(int j=0;j<3;j++){
            size_t a=(size_t)q->faces[3*t+j],b=(size_t)q->faces[3*t+(j+1)%3];double dist=0;
            for(int k=0;k<3;k++){double d=(double)q->xyz[3*a+k]-q->xyz[3*b+k];dist+=d*d;}
            double flat=hypot((double)q->uv[2*a]-q->uv[2*b],(double)q->uv[2*a+1]-q->uv[2*b+1]);
            max_error=fmax(max_error,fabs(sqrt(dist)-flat)/sqrt(dist));
        }
        if(c<NC-1){
            rel[c].a=c;rel[c].b=c+1;rel[c].corr_first=3*c;rel[c].corr_count=3;rel[c].seam_len=10;
            for(int z=0;z<3;z++){corr[3*c+z].va=z*5+4;corr[3*c+z].vb=z*5;}
        }
    }
    AsmRun run={0};run.charts=chart;run.n_charts=NC;run.rels=rel;run.n_rels=NC-1;run.corr=corr;run.n_corr=3*(NC-1);
    if(mode==1){
        rel[10].a=0;rel[10].b=10;rel[10].corr_first=30;rel[10].corr_count=3;rel[10].seam_len=1;
        for(int z=0;z<3;z++){corr[30+z].va=z*5;corr[30+z].vb=z*5+4;}
        run.n_rels++;run.n_corr+=3;
    }
    FILE *fp=fopen(path,"wb");if(!fp)goto done;
    int order=mode==4?1:2,side=mode==3?-1:1;
    fprintf(fp,"layer_pair,hit,chart_a,vertex_a,chart_b,face_b,l0,l1,distance,side,order,count,d_median\n");
    fprintf(fp,"0,0,0,0,10,7,1,0,24,1,%d,3,24\n0,1,0,5,10,7,0,0,24,1,%d,3,24\n0,2,0,10,10,15,0,0,24,1,%d,3,24\n",order,order,order);
    if(mode!=2)fprintf(fp,"1,0,0,0,5,3,1,0,12,%d,1,3,12\n1,1,0,5,5,3,0,0,12,%d,1,3,12\n1,2,0,10,5,11,0,0,12,%d,1,3,12\n",side,side,side);
    fprintf(fp,"2,0,5,2,10,7,1,0,12,-1,1,3,12\n2,1,5,7,10,7,0,0,12,-1,1,3,12\n2,2,5,12,10,15,0,0,12,-1,1,3,12\n");
    if(mode==5)fprintf(fp,"3,0,0,5,6,0,1,0,8,1,1,1,8\n"); /* ambiguous first crossing */
    if(fclose(fp))goto done;
    AsmWinding w={0};AsmWindingStats stats={0};
    if(AsmWinding_build(arena,&run,path,&w,&stats))goto done;
    AwTestReader reader={&run,-1};AsmWinding streamed={0};AsmWindingStats streamed_stats={0};
    if(AsmWinding_build_reader(arena,&run,path,&streamed,&streamed_stats,aw_test_reader,&reader) ||
       streamed.n_pairs!=w.n_pairs || memcmp(streamed.pair,w.pair,w.n_pairs*sizeof *w.pair) ||
       streamed_stats.fold_witnesses!=stats.fold_witnesses)goto done;
    size_t owner[NC];for(int c=0;c<NC;c++)owner[c]=c<6?1:2;
    AsmWindingVerdict v={0};if(aw_fold_test_union(&run,&w,scratch,owner,&v))goto done;
    int rescue=mode==0 || mode==6 || mode==7;
    failed=max_error>1e-4 || v.cancelled_folds!=(size_t)rescue || v.fused!=(size_t)!rescue ||
        (rescue && (v.tested!=2 || v.folds!=2));
    if(!failed && mode==0)failed=aw_fold_test_subset(&run,&w,scratch,owner);
    if(failed)fprintf(stderr,"  winding double fold FAIL mode %d offset %.0f: tested %zu fused %zu cancelled %zu folds %zu metric %.9g\n",
        mode,offset,v.tested,v.fused,v.cancelled_folds,v.folds,max_error);
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return failed;
}

static int aw_fold_selftest(void)
{
    char dir[256],path[512];if(ves_selftest_dir(dir,sizeof dir,"winding_double_fold"))return 1;
    if(snprintf(path,sizeof path,"%s/hits.csv",dir)>=(int)sizeof path)return 1;
    int failures=0;
    for(int mode=0;mode<8;mode++)failures+=aw_fold_test_case(path,800,mode);
    failures+=aw_fold_test_case(path,0,0);failures+=aw_fold_test_case(path,1600,0);
    if(!failures && ves_selftest_clean(dir))failures++;
    fprintf(stderr,"  asm_layer_winding cancelled folds, shortcut controls, streamed and subset witnesses: %s\n",failures?"FAIL":"passed");
    return failures;
}
