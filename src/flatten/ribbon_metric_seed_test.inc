static int rm_seed_selftest(void)
{
    Arena_T arena=Arena_new();int fails=0;
    float p[27]={0,0,0, 0,2,0, 1,0,3, 1,2,3,
                 20,0,0, 20,0,2, 23,1,0, 23,1,2, 40,40,40};
    int32_t faces[12]={0,1,2, 1,3,2, 4,5,6, 5,7,6};
    float uv[18]={0},seed[18]={0},before_p[27],before_uv[18];
    for(size_t i=0;i<18;i++)uv[i]=(float)(i<8?100:200);
    uv[16]=17;uv[17]=23;
    MeshBinData m={0};m.verts=p;m.uv=uv;m.faces=faces;m.nv=9;m.nf=4;
    memcpy(before_p,p,sizeof p);memcpy(before_uv,uv,sizeof uv);
    RibbonMetricSeedReport report={0};
    int rc=RibbonMetric_project_seed(arena,&m,seed,&report);
    fails+=rc!=0;
    if(rc)fprintf(stderr,"[seed test] initial projection failed\n");
    if(!rc){
        double precise[18];for(size_t i=0;i<18;i++)precise[i]=seed[i];
        double area=0,flat=0,outside=0;
        rm_measure(p,precise,faces,4,&area,&flat,&outside,NULL,NULL);
        int invalid=report.components!=2 || report.isolated_vertices!=1 ||
            report.minimum_normal_cosine<.999999 || !UvGuard_mesh(precise,faces,4) || outside!=0 ||
            fabs(area-flat)>1e-4 || seed[16]!=17 || seed[17]!=23;
        fails+=invalid;
        if(invalid)fprintf(stderr,"[seed test] initial metric/components: %zu %zu cosine %.17g area %.17g flat %.17g outside %.17g\n",
            report.components,report.isolated_vertices,report.minimum_normal_cosine,area,flat,outside);
    }
    fails+=memcmp(p,before_p,sizeof p)!=0 || memcmp(uv,before_uv,sizeof uv)!=0;
    /* Translation of world XYZ changes no metric or projected local offsets. */
    float translated[27],again[18];
    for(size_t i=0;i<27;i++)translated[i]=p[i]+1000000;
    m.verts=translated;
    int translated_rc=RibbonMetric_project_seed(arena,&m,again,&report);
    int translated_bad=translated_rc!=0 || memcmp(seed,again,sizeof seed)!=0;
    fails+=translated_bad;
    if(translated_bad){
        double maximum=0;for(size_t i=0;i<18;i++)maximum=fmax(maximum,fabs((double)seed[i]-again[i]));
        fprintf(stderr,"[seed test] translated world mismatch: status %d max UV difference %.17g\n",translated_rc,maximum);
    }
    m.verts=p;
    /* An oppositely wound duplicate has no common oriented projection. Fail
     * transactionally; never trim it to make initialization pass. */
    int32_t opposed[6]={0,1,2,0,2,1};m.faces=opposed;m.nf=2;
    for(size_t i=0;i<18;i++)again[i]=42;
    fails+=RibbonMetric_project_seed(arena,&m,again,&report)==0 || report.unsupported_components!=1;
    for(size_t i=0;i<18;i++)fails+=again[i]!=42;
    /* Face indices, empty input and a true 3-D collapse remain errors. */
    opposed[0]=-1;fails+=RibbonMetric_project_seed(arena,&m,again,&report)==0;opposed[0]=0;
    m.nf=0;fails+=RibbonMetric_project_seed(arena,&m,again,&report)==0;
    m.nf=1;opposed[1]=0;fails+=RibbonMetric_project_seed(arena,&m,again,&report)==0 || report.degenerate_faces!=1;
    Arena_dispose(&arena);
    fprintf(stderr,"[selftest] original-world projected UV seed: %s (%d failures)\n",fails?"FAIL":"ok",fails);
    return fails;
}
