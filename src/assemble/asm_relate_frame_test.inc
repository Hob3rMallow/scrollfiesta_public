/* A flat sheet with a smoothly tapered trimmed gap. Its two boundary curves
 * differ by 0.065 radians, while the chart frames differ by 0.3 radians.
 * All clean correspondences lie within the unchanged 3.5-voxel seam limit.
 * The raw-curve quality must not depend on the transported placement fit.
 * A second fixture bends half of the boundary and must remain CROSSWRAP. */
static int ar_frame_selftest(void)
{
    Arena_T arena=Arena_new();AsmRelateOpts opts;AsmRelate_default_opts(&opts);
    int failures=0;enum {N=16};
    for(int parity=0;parity<2;parity++)for(int bent=0;bent<2;bent++){
        AsmChart charts[2]={0};float xyz[2][N*3],uv[2][N*2];
        ArCand candidates[N];ArTrim trim[N];AsmCorr corr[N]={0};
        double frame=0.3,c=cos(frame),s=sin(frame),curve=0.065;
        for(int i=0;i<N;i++){
            double t=3.0*(i-7.5),turn=curve+(bent && i>=N/2?0.3:0.0);
            double bx=t*cos(turn),by=1.6+t*sin(turn),gx=bx-t,gy=by;
            xyz[0][3*i]=(float)t;xyz[0][3*i+1]=xyz[0][3*i+2]=0;
            xyz[1][3*i]=(float)bx;xyz[1][3*i+1]=(float)by;xyz[1][3*i+2]=0;
            uv[0][2*i]=(float)t;uv[0][2*i+1]=0;
            uv[1][2*i]=(float)((parity?-1:1)*(c*bx-s*by+5));
            uv[1][2*i+1]=(float)(s*bx+c*by-2);
            candidates[i]=(ArCand){0};candidates[i].chart_a=0;candidates[i].chart_b=1;
            candidates[i].va=candidates[i].vb=i;candidates[i].sign=parity?-1:1;
            candidates[i].dist=(float)hypot(gx,gy);
            trim[i].gap_a[0]=(float)gx;trim[i].gap_a[1]=(float)gy;
            trim[i].gap_b[0]=(float)((parity?-1:1)*(c*gx-s*gy));
            trim[i].gap_b[1]=(float)(s*gx+c*gy);trim[i].valid=3;
            corr[i].va=corr[i].vb=i;corr[i].valid=3;
            memcpy(corr[i].gap_a,trim[i].gap_a,sizeof corr[i].gap_a);
            memcpy(corr[i].gap_b,trim[i].gap_b,sizeof corr[i].gap_b);
            if(!bent && (candidates[i].dist>opts.seam_max_vox || by<=0))failures++;
        }
        for(int k=0;k<2;k++){
            charts[k].id=k;charts[k].nv=N;charts[k].xyz=xyz[k];charts[k].uv=uv[k];charts[k].area3d=1000;
        }
        AsmRun run={0};run.charts=charts;run.n_charts=2;run.corr=corr;run.n_corr=N;
        AsmRelation raw={0},transported={0};AsmRelateStats raw_stats={0},transport_stats={0};
        double raw_uni=-1,transport_uni=-1;
        int r=ar_group_relation(&run,candidates,N,NULL,&opts,arena,&raw,&raw_stats,&raw_uni);
        int t=ar_group_relation(&run,candidates,N,trim,&opts,arena,&transported,&transport_stats,&transport_uni);
        AsmRelation relation=transported;relation.corr_first=0;relation.corr_count=N;
        AsmRelateGate gate={0};int g=AsmRelate_gate_relation(arena,&run,&relation,&opts,&gate);
        int bad=g || r!=t || raw.flags!=transported.flags || raw_uni!=transport_uni ||
            raw.rms!=transported.rms || gate.verdict!=t || gate.unimodal!=raw_uni ||
            gate.crosswrap!=bent || ((transported.flags&ASM_REL_CROSSWRAP)!=0)!=bent ||
            fabs(transported.theta+frame)>1e-6 || (!bent && (t!=1 || raw_uni!=1));
        if(bad){
            fprintf(stderr,"  seam reference FAIL parity %d bent %d: raw %d/%.6f transported %d/%.6f gate %d/%d theta %.9f\n",
                parity,bent,r,raw_uni,t,transport_uni,gate.verdict,gate.crosswrap,transported.theta);
            failures++;
        }
    }
    fprintf(stderr,"  seam reference: smooth tapered gap, reflected frame and true sheet switch: %s\n",failures?"FAIL":"passed");
    Arena_dispose(&arena);return failures;
}
