static int aw_cross_selftest(void)
{
    Arena_T arena=Arena_new(),scratch=Arena_new();int bad=0;
    /* Same source samples, reversed chart numbering. The shared pole is
     * visited from different observed normal directions in the two forests. */
    float xyz_a[]={0,0,0,0,1,0,0,1,1},xyz_b[]={0,1,1,0,1,0,0,0,0};
    float normal_a[9],normal_b[9];int32_t face_a[]={0,1,2},face_b[]={2,1,0};
    double angles[]={2.4,0,-.3};
    for(int v=0;v<3;v++){
        normal_a[3*v]=(float)(v==1);normal_a[3*v+1]=v==1?0:(float)cos(angles[v]);
        normal_a[3*v+2]=v==1?0:(float)sin(angles[v]);
    }
    for(int v=0;v<3;v++)memcpy(normal_b+3*v,normal_a+3*(2-v),3*sizeof(float));
    AsmChart ch[2]={0};
    for(int c=0;c<2;c++){ch[c].nv=3;ch[c].nf=1;}
    ch[0].xyz=xyz_a;ch[0].nrm=normal_a;ch[0].faces=face_a;
    ch[1].xyz=xyz_b;ch[1].nrm=normal_b;ch[1].faces=face_b;
    AsmRelation rel={0};rel.a=0;rel.b=1;rel.corr_count=3;
    AsmCorr corr[3]={0};for(int k=0;k<3;k++){corr[k].va=k;corr[k].vb=2-k;}
    AsmRun run={0};run.charts=ch;run.n_charts=2;run.rels=&rel;run.n_rels=1;run.corr=corr;run.n_corr=3;
    AsmWinding w={0};AsmWindingCross cross={0};w.n_charts=2;w.n_rels=1;w.cross=&cross;
    w.axis[0]=w.e1[1]=w.e2[2]=1;
    float lift[2],raw[2];
    for(int c=0;c<2;c++){
        AwReq req={c,1,lift+c,raw+c};aw_lift_chart(&w,ch+c,&req,1,scratch);
        bad|=!isfinite(lift[c]) || !isnan(raw[c]);
    }
    /* The inherited values really do manufacture a half-turn, despite the
     * source normals agreeing exactly at the pole. */
    double manufactured=(double)lift[0]+aw_wrap_half((double)lift[1]-lift[0])-lift[1];
    bad|=fabs(fabs(manufactured)-AW_PI)>1e-6;
    bad|=aw_recover_crosses(&run,&w,NULL,NULL,scratch) || !cross.valid ||
        fabs((double)cross.lift_a+cross.cross-cross.lift_b)>1e-6;
    AsmWindingCross expected=cross;cross.valid=0;
    AwTestReader reader={&run,-1};
    bad|=aw_recover_crosses(&run,&w,aw_test_reader,&reader,scratch) || memcmp(&cross,&expected,sizeof cross);
    /* Legacy caches have valid=1 at a carried axial sample. Refresh must read
     * the original source instead of trusting that flag, and retain its exact
     * frame and layer witnesses. A failed refresh commits no partial cache. */
    cross=(AsmWindingCross){lift[0],lift[1],(float)aw_wrap_half((double)lift[1]-lift[0]),1};
    AsmWindingCross legacy=cross;AsmWinding rebuilt={0};AsmWindingStats stats={0};
    AsmWindingPair retained={0};retained.d_median=12;retained.wall=retained.valid=1;w.pair=&retained;w.n_pairs=1;
    bad|=AsmWinding_remeasure_crosses(arena,&run,&w,NULL,NULL,&rebuilt,&stats) ||
        memcmp(&cross,&legacy,sizeof cross) || memcmp(rebuilt.cross,&expected,sizeof expected) ||
        rebuilt.pair!=&retained || rebuilt.n_pairs!=1 || memcmp(rebuilt.axis,w.axis,sizeof w.axis) ||
        stats.charts_lifted!=2 || stats.rels_valid!=1;
    AsmWinding streamed={0};reader.fail=-1;
    bad|=AsmWinding_remeasure_crosses(arena,&run,&w,aw_test_reader,&reader,&streamed,&stats) ||
        memcmp(streamed.cross,rebuilt.cross,sizeof expected);
    AsmWinding unchanged=streamed;AsmWindingStats old_stats=stats;reader.fail=1;
    bad|=AsmWinding_remeasure_crosses(arena,&run,&w,aw_test_reader,&reader,&streamed,&stats)!=-1 ||
        memcmp(&streamed,&unchanged,sizeof streamed) || memcmp(&stats,&old_stats,sizeof stats) ||
        memcmp(&cross,&legacy,sizeof cross);
    bad|=AsmWinding_remeasure_crosses(arena,&run,&w,NULL,NULL,&w,&stats)!=-1;
    w.pair=NULL;w.n_pairs=0;cross=expected;
    cross.valid=0;reader.fail=1;
    bad|=aw_recover_crosses(&run,&w,aw_test_reader,&reader,scratch)!=-1;
    /* Observed correspondences in conflicting gauges cannot be resolved by
     * picking the convenient one. Retain the missing-measurement verdict. */
    corr[2].vb=2;cross.valid=0;
    bad|=aw_recover_crosses(&run,&w,NULL,NULL,scratch) || cross.valid;
    corr[2].vb=0;
    for(int k=0;k<3;k++)corr[k].va=corr[k].vb=1;
    cross.valid=0;bad|=aw_recover_crosses(&run,&w,NULL,NULL,scratch) || cross.valid;
    rel.corr_count=0;bad|=aw_recover_crosses(&run,&w,NULL,NULL,scratch) || cross.valid;
    Arena_dispose(&scratch);Arena_dispose(&arena);
    fprintf(stderr,"  winding observed seam azimuth and axial controls: %s\n",bad?"FAIL":"passed");return bad;
}
