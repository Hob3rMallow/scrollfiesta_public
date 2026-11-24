/* The same developable accordion in two strips across Z. Each strip supplies
 * a path around the other's middle chart. A single-chart articulation test
 * therefore depends on this harmless subdivision of the source surface. */
static int aw_fold_band_test_case(const char *path,int mode)
{
    enum{NC=22,NV=15,NF=16,NR=32};Arena_T arena=Arena_new(),scratch=Arena_new();
    AsmChart chart[NC]={0};AsmRelation rel[NR]={0};AsmCorr corr[3*NR]={0};
    size_t nr=0;double error=0;
    for(int strip=0;strip<2;strip++){
        double total=0;
        for(int c=0;c<11;c++){
            int id=11*strip+c;AsmChart *ch=chart+id;ch->id=id;ch->nv=NV;ch->nf=NF;
            ch->xyz=ARENA_ALLOC(arena,3*NV*sizeof(float));ch->nrm=ARENA_ALLOC(arena,3*NV*sizeof(float));
            ch->uv=ARENA_ALLOC(arena,2*NV*sizeof(float));ch->faces=ARENA_ALLOC(arena,3*NF*sizeof(int32_t));
            double length=0;
            for(int i=0;i<5;i++){
                double y,x,dy,dx;aw_fold_profile(c,(double)i/4,&y,&x,&dy,&dx);
                if(i){double py,px,pdy,pdx;aw_fold_profile(c,(double)(i-1)/4,&py,&px,&pdy,&pdx);length+=hypot(y-py,x-px);}
                for(int z=0;z<3;z++){
                    size_t v=(size_t)(5*z+i);double zz=5*strip+2.5*z;
                    ch->xyz[3*v]=(float)zz;ch->xyz[3*v+1]=(float)y;ch->xyz[3*v+2]=(float)x;
                    ch->nrm[3*v]=0;ch->nrm[3*v+1]=(float)-dx;ch->nrm[3*v+2]=(float)dy;
                    ch->uv[2*v]=(float)zz;ch->uv[2*v+1]=(float)(total+length);
                }
            }
            total+=length;size_t face=0;
            for(int z=0;z<2;z++)for(int i=0;i<4;i++){
                int32_t a=5*z+i,b=a+1,d=a+5,e=d+1,tri[6]={a,d,b,b,d,e};
                memcpy(ch->faces+3*face,tri,sizeof tri);face+=2;
            }
            for(int f=0;f<NF;f++)for(int k=0;k<3;k++){
                size_t a=(size_t)ch->faces[3*f+k],b=(size_t)ch->faces[3*f+(k+1)%3];double xyz=0;
                for(int d=0;d<3;d++){double q=(double)ch->xyz[3*a+d]-ch->xyz[3*b+d];xyz+=q*q;}
                double uv=hypot((double)ch->uv[2*a]-ch->uv[2*b],(double)ch->uv[2*a+1]-ch->uv[2*b+1]);
                error=fmax(error,fabs(uv-sqrt(xyz))/sqrt(xyz));
            }
            if(c<10){
                rel[nr].a=id;rel[nr].b=id+1;rel[nr].corr_first=(int32_t)(3*nr);rel[nr].corr_count=3;rel[nr].seam_len=5;
                for(int z=0;z<3;z++){corr[3*nr+(size_t)z].va=5*z+4;corr[3*nr+(size_t)z].vb=5*z;}nr++;
            }
        }
    }
    for(int c=0;c<11;c++){
        rel[nr].a=c;rel[nr].b=c+11;rel[nr].corr_first=(int32_t)(3*nr);rel[nr].corr_count=3;rel[nr].seam_len=10;
        for(int k=0;k<3;k++){corr[3*nr+(size_t)k].va=10+2*k;corr[3*nr+(size_t)k].vb=2*k;}nr++;
    }
    if(mode==1 || mode==3){
        rel[nr].a=0;rel[nr].b=10;rel[nr].corr_first=(int32_t)(3*nr);rel[nr].corr_count=3;rel[nr].seam_len=1;
        for(int z=0;z<3;z++){corr[3*nr+(size_t)z].va=5*z;corr[3*nr+(size_t)z].vb=5*z+4;}nr++;
    }
    AsmRun run={0};run.charts=chart;run.n_charts=NC;run.rels=rel;run.n_rels=nr;run.corr=corr;run.n_corr=3*nr;
    int bad=1;FILE *fp=fopen(path,"wb");if(!fp)goto done;
    int okay=fputs("layer_pair,hit,chart_a,vertex_a,chart_b,face_b,l0,l1,distance,side,order,count,d_median\n"
        "0,0,0,0,10,7,1,0,24,1,2,3,24\n0,1,0,5,10,7,0,0,24,1,2,3,24\n0,2,0,10,10,15,0,0,24,1,2,3,24\n"
        "1,0,0,0,5,3,1,0,12,1,1,3,12\n1,1,0,5,5,3,0,0,12,1,1,3,12\n1,2,0,10,5,11,0,0,12,1,1,3,12\n"
        "2,0,5,2,10,7,1,0,12,-1,1,3,12\n2,1,5,7,10,7,0,0,12,-1,1,3,12\n2,2,5,12,10,15,0,0,12,-1,1,3,12\n",fp)!=EOF;
    if(fclose(fp))okay=0;if(!okay)goto done;
    AsmWinding w={0};AsmWindingStats stats={0};if(AsmWinding_build(arena,&run,path,&w,&stats))goto done;
    uint8_t selected[NC];memset(selected,1,sizeof selected);AsmWindingChartSpan *spans=NULL,*streamed=NULL;
    AwTestReader reader={&run,-1};
    if(AsmWinding_measure_chart_spans(arena,&run,&w,selected,NULL,NULL,&spans) ||
       AsmWinding_measure_chart_spans(arena,&run,&w,selected,aw_test_reader,&reader,&streamed) ||
       memcmp(spans,streamed,NC*sizeof *spans))goto done;
    reader.fail=5;AsmWindingChartSpan *unchanged=spans;
    if(AsmWinding_measure_chart_spans(arena,&run,&w,selected,aw_test_reader,&reader,&unchanged)!=-1 || unchanged!=spans)goto done;
    if(mode==2)w.pair[0].via_valid=0;
    if(mode==3)w.cross[nr-1].valid=0;
    size_t owner[NC],order[NC],first[NC+1]={0},list[2*NR],fill[NC]={0};
    for(size_t c=0;c<NC;c++){owner[c]=c%11<6?1:2;order[c]=c;}
    for(size_t r=0;r<nr;r++){first[rel[r].a+1]++;first[rel[r].b+1]++;}
    for(size_t c=0;c<NC;c++)first[c+1]+=first[c];
    for(size_t r=0;r<nr;r++){list[first[rel[r].a]+fill[rel[r].a]++]=r;list[first[rel[r].b]+fill[rel[r].b]++]=r;}
    AsmWindingVerdict old={0},band={0};
    if(AsmWinding_union(&w,&run,scratch,order,NC,owner,1,2,first,list,&old) || old.fused!=1)goto done;
    int retain=mode==0;bad=error>1e-4;
    for(int consensus=0;consensus<2;consensus++){
        bad|=AsmWinding_union_fold_band(&w,&run,scratch,order,NC,owner,1,2,first,list,&band,consensus) ||
            band.cancelled_folds!=(size_t)retain || band.fused!=(size_t)!retain;
        AsmWindingVerdict barrier={0};int separate=mode==0 || mode==2;
        bad|=AsmWinding_union_barrier(&w,&run,scratch,order,NC,owner,1,2,first,list,&barrier,consensus) ||
            barrier.cancelled_folds!=(size_t)separate || barrier.fused!=(size_t)!separate;
        /* Ownership changes reporting, never the cut through the same source
         * material. Also exercise reversed chart iteration. */
        size_t whole[NC],reverse[NC];for(size_t c=0;c<NC;c++){whole[c]=1;reverse[c]=NC-c-1;}
        AsmWindingVerdict checked={0};
        bad|=AsmWinding_union_barrier(&w,&run,scratch,reverse,NC,whole,1,1,first,list,&checked,consensus) ||
            checked.cancelled_folds!=(size_t)separate || checked.fused!=(size_t)!separate;
    }
    AsmWindingVerdict full={0};int separates=mode==0 || mode==2;
    bad|=AsmWinding_union_chart_barrier(&w,&run,scratch,order,NC,owner,1,2,first,list,spans,&full) ||
        full.cancelled_folds!=(size_t)separates || full.fused!=(size_t)!separates;
    for(size_t c=0;c<NC;c++)spans[c].valid=0;
    bad|=AsmWinding_union_chart_barrier(&w,&run,scratch,order,NC,owner,1,2,first,list,spans,&full) || full.fused!=1;
    if(bad)fprintf(stderr,"  fold band FAIL mode %d: old %zu fused, band %zu fused/%zu folds, metric %.9g\n",
        mode,old.fused,band.fused,band.cancelled_folds,error);
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return bad;
}

static int aw_fold_band_selftest(void)
{
    char dir[256],path[512];if(ves_selftest_dir(dir,sizeof dir,"winding_fold_band"))return 1;
    if(snprintf(path,sizeof path,"%s/hits.csv",dir)>=(int)sizeof path)return 1;
    int bad=0;for(int mode=0;mode<4;mode++)bad+=aw_fold_band_test_case(path,mode);
    if(!bad && ves_selftest_clean(dir))bad++;
    fprintf(stderr,"  winding fold band: subdivision invariant, known/unknown shortcuts and missing witness: %s\n",bad?"FAIL":"passed");return bad;
}
