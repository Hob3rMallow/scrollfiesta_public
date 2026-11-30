/* Native controls for triangle-supported initialization; no signal acceptance
 * is claimed by these geometric fixtures. Include after the implementation. */
static int alf_surface_selftest(void)
{
    enum { W=5, H=7, N=W*H, NU=(W-1)*H };
    float p[3*N], initial[3*N], solved[3*N], xyz[12]={-2,0,0, 0,0,0, 0,6,0, -2,6,0};
    float uv[8]={-2,0, 0,0, 0,6, -2,6}; int32_t faces[6]={0,1,2,0,2,3}, ids[N];
    uint8_t state[N], state_before[N], detail[NU], held[256]={0}; size_t nodes[NU], nn=0;
    size_t charts[1]={0}, first[2]={0,2}; AsmChart chart={0}; AsmRun run={0};
    AgGeo g; AgLayer P,S,F; AlfSurfaceStats st={0}; int fails=0;
    held[1]=1; chart.nv=4; chart.nf=2; chart.xyz=xyz; chart.uv=uv; chart.faces=faces;
    run.charts=&chart; run.n_charts=1;
    for (size_t j=0; j<H; j++) for (size_t i=0; i<W; i++) {
        size_t k=j*W+i; state[k]=(uint8_t)(i ? 3 : 1); ids[k]=i ? -1 : 0;
        p[3*k]=0; p[3*k+1]=i ? 3 : (float)j; p[3*k+2]=0;
        if (i) nodes[nn++]=k;
    }
    memcpy(initial,p,sizeof p); memcpy(state_before,state,sizeof state);
    ag_geo_flat(&g,W,H); ag_layer_flat(&P,&g,p,3*sizeof(float));
    ag_layer_flat(&S,&g,state,1); ag_layer_flat(&F,&g,ids,sizeof(int32_t));
    AlfSurfaceRefs refs={&run,charts,1,first,&F};
    st.node_status=detail; st.node_status_capacity=NU;
    double J[2][3];
    fails+=alf_surface_frame(&refs,0,J)!=0 || J[0][0]!=1 || J[1][1]!=1 || J[0][1]!=0 || J[1][0]!=0;
    fails+=alf_surface_frame(&refs,N,J)!=ALF_SURFACE_FRAME_MISSING;
    ids[0]=2; fails+=alf_surface_frame(&refs,0,J)!=ALF_SURFACE_FRAME_MISSING; ids[0]=0;
    fails+=alf_surface_continue(&g,&P,&S,held,nodes,nn,1,&refs,&st)!=0;
    double worst=0;
    for (size_t j=0; j<H; j++) for (size_t i=0; i<W; i++) {
        size_t k=j*W+i; worst=fmax(worst,fmax(fabs(p[3*k]-(double)i),fmax(fabs(p[3*k+1]-(double)j),fabs(p[3*k+2]))));
        if (!i) fails+=memcmp(p+3*k,initial+3*k,3*sizeof(float))!=0;
    }
    fails+=worst>2e-6 || st.triangles_checked!=2*(W-1)*(H-1) || st.orientation_failed || st.supported!=NU;
    fails+=memcmp(state,state_before,sizeof state)!=0;
    for (size_t q=0; q<nn; q++) fails+=detail[q]!=ALF_SURFACE_NODE_SOLVED;
    memcpy(solved,p,sizeof p);
    memcpy(p,initial,sizeof p);
    fails+=alf_surface_continue(&g,&P,&S,held,nodes,nn,1,&refs,&st)!=0 || memcmp(p,solved,sizeof p)!=0;
    fprintf(stderr,"  surface continuation: one-sided bay %zu nodes, %zu actual triangles, plane error %.3g, fixed DATA unchanged: %s\n",
            nn,st.triangles_checked,worst,fails ? "FAIL" : "ok");
    {
        int before=fails; double placed[8];
        for (int k=0; k<4; k++) { placed[2*k]=10-uv[2*k+1]; placed[2*k+1]=20+uv[2*k]; }
        chart.placed_uv=placed; chart.pose_theta=.7; chart.flags=ASM_CHART_MIRROR;
        fails+=alf_surface_frame(&refs,0,J)!=0 || fabs(J[0][1]+1)>1e-12 || fabs(J[1][0]-1)>1e-12;
        chart.placed_uv=NULL; chart.pose_theta=0; chart.flags=ASM_CHART_MIRROR;
        fails+=alf_surface_frame(&refs,0,J)!=0 || J[0][0]!=-1 || J[1][1]!=1;
        chart.flags=0;
        AsmChart pair[2]={chart,chart}; float other_xyz[12]; memcpy(other_xyz,xyz,sizeof xyz);
        for (int k=0; k<4; k++) other_xyz[3*k]*=2;
        pair[0].xyz=other_xyz; run.charts=pair; run.n_charts=2;
        size_t two_charts[2]={1,0}, two_first[3]={0,2,4}; AlfSurfaceRefs two={&run,two_charts,2,two_first,&F};
        fails+=alf_surface_frame(&two,0,J)!=0 || J[0][0]!=1;
        ids[0]=2; fails+=alf_surface_frame(&two,0,J)!=0 || J[0][0]!=2; ids[0]=0;
        run.charts=&chart; run.n_charts=1;
        fprintf(stderr,"  surface frame: exact placed UV, mirror sign and face-prefix provenance: %s\n",fails==before ? "ok" : "FAIL");
    }
    {
        int before=fails; memcpy(p,initial,sizeof p);
        for (size_t j=0; j<H; j++) ids[j*W]=-1;
        fails+=alf_surface_continue(&g,&P,&S,held,nodes,nn,1,&refs,&st)!=1 || st.unseeded!=nn || !st.rim_missing || st.rim_singular;
        fails+=memcmp(p,initial,sizeof p)!=0;
        for (size_t j=0; j<H; j++) ids[j*W]=0;
        for (size_t j=0; j<H; j++) if (j!=3) ids[j*W]=-1;
        fails+=alf_surface_continue(&g,&P,&S,held,nodes,nn,1,&refs,&st)!=0 || !st.rim_missing || st.unseeded;
        double partial_error=0; size_t arithmetic_differences=0;
        for (size_t j=0; j<H; j++) for (size_t i=0; i<W; i++) {
            size_t k=j*W+i;
            partial_error=fmax(partial_error,fmax(fabs(p[3*k]-(double)i),fmax(fabs(p[3*k+1]-(double)j),fabs(p[3*k+2]))));
            if (!i) fails+=memcmp(p+3*k,initial+3*k,3*sizeof(float))!=0;
            for (int d=0; d<3; d++) arithmetic_differences+=p[3*k+(size_t)d]!=solved[3*k+(size_t)d];
        }
        /* These are different frame boundary constraints/factorizations. The
         * analytic plane is the shared requirement; fixed DATA remain exact. */
        fails+=partial_error>2e-6;
        fprintf(stderr,"  surface continuation partial frame rim: plane error %.3g, %zu free-coordinate arithmetic differences, fixed DATA exact\n",
                partial_error,arithmetic_differences);
        for (size_t j=0; j<H; j++) ids[j*W]=0;
        memcpy(p,initial,sizeof p);
        float keep=uv[4]; uv[4]=-2; float keep_y=uv[5]; uv[5]=0;
        fails+=alf_surface_frame(&refs,0,J)!=ALF_SURFACE_FRAME_SINGULAR;
        fails+=alf_surface_continue(&g,&P,&S,held,nodes,nn,1,&refs,&st)!=1 || !st.rim_singular || st.rim_missing;
        fails+=memcmp(p,initial,sizeof p)!=0; uv[4]=keep; uv[5]=keep_y;
        float keep3=xyz[7]; xyz[7]=0;
        fails+=alf_surface_frame(&refs,0,J)!=ALF_SURFACE_FRAME_SINGULAR; xyz[7]=keep3;
        size_t saved=nodes[1]; nodes[1]=nodes[0];
        fails+=alf_surface_continue(&g,&P,&S,held,nodes,nn,1,&refs,&st)!=1 || !st.invalid_input;
        nodes[1]=saved; fails+=memcmp(p,initial,sizeof p)!=0;
        F.pbytes-=sizeof(int32_t);
        fails+=alf_surface_continue(&g,&P,&S,held,nodes,nn,1,&refs,&st)!=1 || !st.invalid_input;
        F.pbytes+=sizeof(int32_t); fails+=memcmp(p,initial,sizeof p)!=0;
        fprintf(stderr,"  surface continuation: missing/singular evidence and duplicate-input refusal are explicit, atomic UNKNOWN: %s\n",fails==before ? "ok" : "FAIL");
    }
    {
        int before=fails; float cp[27]={0}, copy[27], reverse_xyz[12]; uint8_t cs[9]={1,1,1,1,3,1,1,1,1};
        int32_t cf[9]={0,0,0,0,-1,2,0,2,0}; size_t cn=4, ccharts[2]={0,1}, cfirst[3]={0,2,4};
        memcpy(copy,cp,sizeof cp); memcpy(reverse_xyz,xyz,sizeof xyz);
        for (int k=0; k<4; k++) reverse_xyz[3*k]*=-1;
        AsmChart cc[2]={chart,chart}; cc[1].xyz=reverse_xyz; AsmRun crun={0}; crun.charts=cc; crun.n_charts=2;
        AgGeo cg; AgLayer cP,cS,cF; ag_geo_flat(&cg,3,3);
        ag_layer_flat(&cP,&cg,cp,3*sizeof(float)); ag_layer_flat(&cS,&cg,cs,1); ag_layer_flat(&cF,&cg,cf,sizeof(int32_t));
        AlfSurfaceRefs cre={&crun,ccharts,2,cfirst,&cF}; AlfSurfaceStats cst={0};
        fails+=alf_surface_continue(&cg,&cP,&cS,held,&cn,1,1,&cre,&cst)!=1 || cst.singular_frames!=1;
        fails+=memcmp(cp,copy,sizeof cp)!=0;
        fprintf(stderr,"  surface continuation: opposed actual face frames stay singular/UNKNOWN, never sign-flipped: %s\n",fails==before ? "ok" : "FAIL");
    }
    {
        int before=fails; enum { DW=9, DH=3, DN=DW*DH };
        float dp[3*DN]={0}, copy[3*DN]; uint8_t ds[DN]; int32_t df[DN]; size_t dn[7], count=0;
        for (size_t k=0; k<DN; k++) { ds[k]=2; df[k]=-1; }
        for (size_t j=0; j<DH; j++) {
            size_t k=j*DW; ds[k]=1; df[k]=0; dp[3*k+1]=(float)j;
            for (size_t i=1; i<=2; i++) { ds[k+i]=3; dn[count++]=k+i; }
        }
        dn[count++]=DW+7; ds[DW+7]=3; memcpy(copy,dp,sizeof dp);
        AgGeo dg; AgLayer dP,dS,dF; ag_geo_flat(&dg,DW,DH);
        ag_layer_flat(&dP,&dg,dp,3*sizeof(float)); ag_layer_flat(&dS,&dg,ds,1); ag_layer_flat(&dF,&dg,df,sizeof(int32_t));
        AlfSurfaceRefs dr={&run,charts,1,first,&dF}; AlfSurfaceStats dst={0};
        fails+=alf_surface_continue(&dg,&dP,&dS,held,dn,count,1,&dr,&dst)!=1 || dst.unseeded!=1 || dst.supported!=6;
        fails+=memcmp(dp,copy,sizeof dp)!=0;
        fprintf(stderr,"  surface continuation: disconnected unknown component cannot borrow an unrelated anchor: %s\n",fails==before ? "ok" : "FAIL");
    }
    {
        int before=fails; float op[12]={0,0,0, 1,0,0, 0,-1,0, 8,8,8}, copy[12];
        uint8_t os[4]={1,1,1,3}; int32_t of[4]={0,0,0,-1}; size_t on=3;
        memcpy(copy,op,sizeof op); AgGeo og; AgLayer oP,oS,oF; ag_geo_flat(&og,2,2);
        ag_layer_flat(&oP,&og,op,3*sizeof(float)); ag_layer_flat(&oS,&og,os,1); ag_layer_flat(&oF,&og,of,sizeof(int32_t));
        AlfSurfaceRefs ore={&run,charts,1,first,&oF}; AlfSurfaceStats ost={0};
        fails+=alf_surface_continue(&og,&oP,&oS,held,&on,1,1,&ore,&ost)!=1 || !ost.orientation_failed || ost.triangles_checked!=2;
        fails+=memcmp(op,copy,sizeof op)!=0;
        fprintf(stderr,"  surface continuation: reversed/collapsed chosen-diagonal triangle refused before position commit: %s\n",fails==before ? "ok" : "FAIL");
    }
    {
        int before=fails; AgGeo pg; AgLayer pP,pS,pF; ag_geo_init(&pg,W,H);
        const float zero[3]={0}; const uint8_t empty=0; const int32_t absent=-1;
        int made=ag_layer_init(&pP,&pg,3*sizeof(float),zero,NULL)==0;
        made=made && ag_layer_init(&pS,&pg,1,&empty,NULL)==0;
        made=made && ag_layer_init(&pF,&pg,sizeof(int32_t),&absent,NULL)==0;
        if (!made) fails++;
        else {
            size_t pn[NU], count=0;
            for (size_t j=0; j<H; j++) for (size_t i=0; i<W; i++) {
                size_t k=ag_at(&pg,i,j), flat=j*W+i; memcpy(ag_p3w(&pP,k),initial+3*flat,3*sizeof(float));
                ag_set_u8(&pS,k,state[flat]); ag_set_i32(&pF,k,ids[flat]); if (i) pn[count++]=k;
            }
            AlfSurfaceRefs pr={&run,charts,1,first,&pF}; AlfSurfaceStats pst={0};
            fails+=alf_surface_continue(&pg,&pP,&pS,held,pn,count,1,&pr,&pst)!=0;
            for (size_t j=0; j<H; j++) for (size_t i=0; i<W; i++)
                fails+=memcmp(ag_p3(&pP,ag_at(&pg,i,j)),solved+3*(j*W+i),3*sizeof(float))!=0;
            ag_layer_free(&pP); ag_layer_free(&pS); ag_layer_free(&pF);
        }
        fprintf(stderr,"  surface continuation: paged stride and flat view give identical positions: %s\n",fails==before ? "ok" : "FAIL");
    }
#ifdef ALF_SURFACE_PROBE_FAULTS
    {
        int before=fails;
        for (int fault=0; fault<9; fault++) {
            memcpy(p,initial,sizeof p); asct_alloc_at=0; asct_alloc_fail=fault;
            fails+=alf_surface_continue(&g,&P,&S,held,nodes,nn,1,&refs,&st)!=-1 || !st.allocation_failed;
            fails+=asct_live!=0 || memcmp(p,initial,sizeof p)!=0;
        }
        asct_alloc_fail=-1;
        for (int fault=0; fault<4; fault++) {
            memcpy(p,initial,sizeof p); asct_solve_at=0; asct_solve_fail=fault;
            fails+=alf_surface_continue(&g,&P,&S,held,nodes,nn,1,&refs,&st)!=-1 || !st.solve_failed;
            fails+=asct_live!=0 || memcmp(p,initial,sizeof p)!=0;
        }
        asct_solve_fail=-1;
        fprintf(stderr,"  surface continuation: all 9 allocation and 4 factor/solve failures clean up without position writes: %s\n",fails==before ? "ok" : "FAIL");
    }
#endif
    return fails;
}
