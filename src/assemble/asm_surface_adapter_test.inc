/* Actual source/grid triangles, fixed bytes, sparse page reuse and failures. */
static int alf_surface_adapter_selftest(void)
{
    enum {W=7,H=7,N=W*H};
    float p[3*N],saved[3*N]; uint8_t state[N],saved_state[N],held[256]={0}; int32_t ids[N],saved_ids[N];
    size_t nodes[N],n=0; held[1]=held[4]=held[5]=1;
    for (size_t j=0;j<H;j++) for (size_t i=0;i<W;i++) {
        size_t k=j*W+i;
        p[3*k]=(float)i; p[3*k+1]=(float)j; p[3*k+2]=(float)(.25*i+.5*j);
        state[k]=(uint8_t)(i<3 ? 5 : 3); ids[k]=-1;
        if (i>=3) { nodes[n++]=k; p[3*k]=p[3*k+1]=p[3*k+2]=-99; }
    }
    memcpy(saved,p,sizeof p); memcpy(saved_state,state,sizeof state); memcpy(saved_ids,ids,sizeof ids);
    AgGeo g; AgLayer P,S,F; ag_geo_flat(&g,W,H);
    ag_layer_flat(&P,&g,p,3*sizeof(float)); ag_layer_flat(&S,&g,state,1); ag_layer_flat(&F,&g,ids,sizeof(int32_t));
    AlfSurfaceAdapter out={0}; int fails=0,before;
    fails+=alf_surface_adapter_init(&out,&g)!=0;
    uint8_t **table=out.node_face.pg;
    fails+=alf_surface_adapter_build(&out,&g,&P,&S,held,nodes,n,1,100,200,NULL)!=0;
    fails+=out.stats.rim_nodes!=H || out.stats.grid_faces!=H || out.stats.source_faces || out.stats.missing;
    fails+=memcmp(saved,p,sizeof p)!=0 || memcmp(saved_state,state,sizeof state)!=0 || memcmp(saved_ids,ids,sizeof ids)!=0;
    double J[2][3]; fails+=alf_surface_frame(&out.refs,2,J)!=0;
    fails+=J[0][0]!=1 || J[1][1]!=1 || J[0][2]!=.25 || J[1][2]!=.5;
    AlfSurfaceStats continued={0};
    fails+=alf_surface_continue(&g,&P,&S,held,nodes,n,1,&out.refs,&continued)!=0;
    double error=0;
    for (size_t j=0;j<H;j++) for (size_t i=0;i<W;i++) {
        size_t k=j*W+i;
        if (i<3) fails+=memcmp(p+3*k,saved+3*k,3*sizeof(float))!=0;
        error=fmax(error,fabs(p[3*k]-(double)i)); error=fmax(error,fabs(p[3*k+1]-(double)j));
        error=fmax(error,fabs(p[3*k+2]-(.25*i+.5*j)));
    }
    fails+=error>2e-6 || continued.orientation_failed;
    fprintf(stderr,"  rim adapter: actual grown triangles continue %zu bay nodes, affine error %.3g, held/source bytes fixed: %s\n",n,error,fails ? "FAIL" : "ok");

    /* Reuse clears exactly previous touched pages and no stale source IDs. */
    before=fails; memcpy(p,saved,sizeof p);
    fails+=alf_surface_adapter_build(&out,&g,&P,&S,held,NULL,0,1,0,0,NULL)!=0;
    fails+=out.node_face.pg!=table || out.chart.nf || out.n_pages;
    for (size_t k=0;k<N;k++) fails+=ag_i32(&out.node_face,k)!=-1;
    fails+=alf_surface_adapter_build(&out,&g,&P,&S,held,nodes,n,1,0,0,NULL)!=0 || out.node_face.pg!=table;
    fprintf(stderr,"  rim adapter: reusable page table and only touched-page reset: %s\n",fails==before ? "ok" : "FAIL");

    /* The original unsampled triangle wins even if a grid triangle disagrees. */
    before=fails;
    float xyz[9]={0,0,0, 8,0,0, 0,4,0}; double uv[6]={0,0,4,0,0,4}; int32_t faces[3]={0,1,2};
    AsmChart chart={0}; AsmRun run={0}; size_t charts=0,first[2]={0,1};
    chart.nv=3;chart.nf=1;chart.xyz=xyz;chart.placed_uv=uv;chart.faces=faces;
    run.charts=&chart;run.n_charts=1; AlfSurfaceRefs original={&run,&charts,1,first,&F};
    for (size_t j=0;j<H;j++) ids[j*W+2]=0;
    fails+=alf_surface_adapter_build(&out,&g,&P,&S,held,nodes,n,1,0,0,&original)!=0;
    fails+=out.stats.source_faces!=H || out.stats.grid_faces || out.stats.missing;
    fails+=alf_surface_frame(&out.refs,2,J)!=0 || J[0][0]!=2 || J[1][1]!=1;
    fails+=memcmp(out.chart.xyz,xyz,sizeof xyz)!=0 || memcmp(out.chart.placed_uv,uv,sizeof uv)!=0;
    /* With only one sampled column the original still supplies both tangents. */
    for (size_t j=0;j<H;j++) for (size_t i=0;i<2;i++) state[j*W+i]=2;
    fails+=alf_surface_adapter_build(&out,&g,&P,&S,held,nodes,n,1,0,0,&original)!=0;
    fails+=out.stats.source_faces!=H || out.stats.grid_faces || out.stats.missing;
    /* A singular source is preserved as singular, not replaced by a grid. */
    memcpy(state,saved_state,sizeof state); double original_u=uv[2];uv[2]=0;
    fails+=alf_surface_adapter_build(&out,&g,&P,&S,held,nodes,n,1,0,0,&original)!=0;
    fails+=out.stats.source_singular!=H || out.stats.grid_faces || alf_surface_frame(&out.refs,2,J)!=ALF_SURFACE_FRAME_SINGULAR;
    uv[2]=original_u;
    for (size_t j=0;j<H;j++) ids[j*W+2]=99;
    fails+=alf_surface_adapter_build(&out,&g,&P,&S,held,nodes,n,1,0,0,&original)!=0;
    fails+=out.stats.source_missing!=H || out.stats.grid_faces || out.stats.missing!=H;
    memcpy(ids,saved_ids,sizeof ids);
    for (size_t j=0;j<H;j++) for (size_t i=0;i<2;i++) state[j*W+i]=2;
    fails+=alf_surface_adapter_build(&out,&g,&P,&S,held,nodes,n,1,0,0,&original)!=0;
    fails+=out.stats.grid_faces || out.stats.missing!=H;
    fails+=alf_surface_continue(&g,&P,&S,held,nodes,n,1,&out.refs,&continued)!=1 || continued.unseeded!=n;
    fails+=memcmp(p,saved,sizeof p)!=0;
    memcpy(state,saved_state,sizeof state);
    fprintf(stderr,"  rim adapter: exact source preference, one-column source support, singular/invalid/missing evidence remains explicit: %s\n",fails==before ? "ok" : "FAIL");
    alf_surface_adapter_dispose(&out);

    /* A diagonal-only rim corner uses the exact emitted triangle. A triangle
     * with only three held corners cannot bypass the fourth-corner rule. */
    before=fails;
    {
        enum {M=9}; float q[3*M]={0};uint8_t s[M]={0};size_t unknown=8;
        AgGeo small;AgLayer Q,T;ag_geo_flat(&small,3,3);ag_layer_flat(&Q,&small,q,3*sizeof(float));ag_layer_flat(&T,&small,s,1);
        for (size_t j=0;j<2;j++) for (size_t i=0;i<2;i++) { size_t k=j*3+i;s[k]=5;q[3*k]=(float)i;q[3*k+1]=(float)j;q[3*k+2]=(float)(4*i*j); }
        fails+=alf_surface_adapter_init(&out,&small)!=0;
        fails+=alf_surface_adapter_build(&out,&small,&Q,&T,held,&unknown,1,1,0,0,NULL)!=0;
        fails+=out.stats.rim_nodes!=1 || out.stats.grid_faces!=1;
        fails+=alf_surface_frame(&out.refs,4,J)!=0 || J[0][0]!=1 || J[1][1]!=1 || J[0][2]!=0 || J[1][2]!=4;
        s[3]=0;
        fails+=alf_surface_adapter_build(&out,&small,&Q,&T,held,&unknown,1,1,0,0,NULL)!=0;
        fails+=out.stats.grid_faces || out.stats.missing!=1;
        s[3]=5;for(size_t k=0;k<M;k++)q[3*k+1]=q[3*k+2]=0;
        fails+=alf_surface_adapter_build(&out,&small,&Q,&T,held,&unknown,1,1,0,0,NULL)!=0;
        fails+=out.stats.grid_faces || !out.stats.grid_singular || out.stats.missing!=1;
        fails+=alf_surface_adapter_build(&out,&small,&Q,&T,held,&unknown,1,0,0,0,NULL)!=1 || !out.stats.invalid_input || out.chart.nf;
        alf_surface_adapter_dispose(&out);
    }
    fprintf(stderr,"  rim adapter: diagonal-only corner, exact chosen diagonal, complete four-corner/rank requirements: %s\n",fails==before ? "ok" : "FAIL");

    /* Native paged layout, same derivatives and fixed source/state bytes. */
    before=fails;
    {
        AgGeo pg;AgLayer PP={0},SS={0};float zero[3]={0};uint8_t empty=0;size_t pn[N];
        ag_geo_init(&pg,W,H);int made=!ag_layer_init(&PP,&pg,3*sizeof(float),zero,NULL) && !ag_layer_init(&SS,&pg,1,&empty,NULL);
        fails+=!made;
        if(made) {
            for(size_t j=0;j<H;j++)for(size_t i=0;i<W;i++) {size_t flat=j*W+i,k=ag_at(&pg,i,j);memcpy(ag_p3w(&PP,k),saved+3*flat,3*sizeof(float));ag_set_u8(&SS,k,saved_state[flat]);}
            for(size_t k=0;k<n;k++)pn[k]=ag_at(&pg,nodes[k]%W,nodes[k]/W);
            fails+=alf_surface_adapter_init(&out,&pg)!=0;
            fails+=alf_surface_adapter_build(&out,&pg,&PP,&SS,held,pn,n,1,100,200,NULL)!=0 || out.stats.grid_faces!=H || out.n_pages!=H;
            fails+=alf_surface_frame(&out.refs,ag_at(&pg,2,3),J)!=0 || J[0][2]!=.25 || J[1][2]!=.5;
            fails+=alf_surface_continue(&pg,&PP,&SS,held,pn,n,1,&out.refs,&continued)!=0;
            for(size_t j=0;j<H;j++)for(size_t i=0;i<W;i++) {const float *v=ag_p3(&PP,ag_at(&pg,i,j));fails+=fabs(v[0]-(double)i)>2e-6 || fabs(v[1]-(double)j)>2e-6;}
            alf_surface_adapter_dispose(&out);
        }
        ag_layer_free(&PP);ag_layer_free(&SS);
    }
    fprintf(stderr,"  rim adapter: paged grid and flat grid derivative/continuation parity: %s\n",fails==before ? "ok" : "FAIL");

#ifdef ALF_ADAPTER_PROBE_FAULTS
    before=fails;
    asad_fail=-1;asad_at=0;
    fails+=alf_surface_adapter_init(&out,&g)!=0;
    fails+=alf_surface_adapter_build(&out,&g,&P,&S,held,nodes,n,1,0,0,NULL)!=0;
    int calls=asad_at;alf_surface_adapter_dispose(&out);
    for (int fail=0;fail<calls;fail++) {
        asad_fail=fail;asad_at=0;
        int rc=alf_surface_adapter_init(&out,&g);
        if(!rc)rc=alf_surface_adapter_build(&out,&g,&P,&S,held,nodes,n,1,0,0,NULL);
        fails+=rc!=-1;
        alf_surface_adapter_dispose(&out);
        fails+=asad_live!=0 || asad_arenas!=0 || Except_stack!=NULL;
        fails+=memcmp(p,saved,sizeof p)!=0 || memcmp(state,saved_state,sizeof state)!=0 || memcmp(ids,saved_ids,sizeof ids)!=0;
    }
    asad_fail=-1;asad_at=0;
    fprintf(stderr,"  rim adapter: %d injected heap/arena/page failures clean up and keep all input bytes fixed: %s\n",calls,fails==before ? "ok" : "FAIL");
#endif
    return fails;
}
