int RibbonRegion_selftest(void)
{
    enum { W=9, NV=W*W+1, NF=2*(W-1)*(W-1) };
    float xyz[3*NV]={0},legacy[2*NV]={0};double input[2*NV]={0},out[2*NV]={0};
    int32_t faces[3*NF]={0};size_t nf=0;int failures=0;
    Arena_T arena=Arena_new();
    for (int y=0;y<W;y++) for (int x=0;x<W;x++) {
        size_t v=(size_t)(y*W+x);xyz[3*v]=(float)x;xyz[3*v+1]=(float)y;
    }
    for (int y=0;y+1<W;y++) for (int x=0;x+1<W;x++) {
        int32_t a=y*W+x;
        faces[3*nf]=a;faces[3*nf+1]=a+1;faces[3*nf+2]=a+W;
        faces[3*nf+3]=a+1;faces[3*nf+4]=a+W+1;faces[3*nf+5]=a+W;nf+=2;
    }
    MeshBinData source={0};source.nv=NV;source.nf=NF;source.verts=xyz;source.faces=faces;
    for (int encoding=0;encoding<2;encoding++) for(int mirrored=0;mirrored<2;mirrored++) {
        double shift=encoding?100000000.03125:0;
        for (size_t v=0;v<NV;v++) {input[2*v]=shift+xyz[3*v];input[2*v+1]=shift+xyz[3*v+1];}
        input[2*(4*W+4)]+=.7;
        if(mirrored)for(size_t v=0;v<NV;v++)input[2*v]=2*shift-input[2*v];
        input[2*(NV-1)]=-0.0;input[2*(NV-1)+1]=.123456789123;
        for (size_t i=0;i<2*NV;i++) legacy[i]=(float)input[i];
        source.uv=encoding?NULL:legacy;source.uv64=encoding?input:NULL;
        double rect[4]={shift+4.39,shift+3.79,shift+4.41,shift+3.81};
        if(mirrored){rect[0]=shift-4.41;rect[2]=shift-4.39;}
        RibbonRegionReport report={0};
        int rc=RibbonRegion_repair(arena,&source,rect,10,out,&report);
        int bad=rc || !report.patch.committed || report.core_faces!=1 || !report.expansions ||
            !report.fixed_edge_expansions || !report.patch.changed_vertices || report.patch.outside_changed_faces ||
            report.patch.overlap_pairs || !report.patch.contact_walk_complete;
        bad|=report.reflected_components!=(size_t)mirrored || report.source_components!=1;
        if (!rc) for (size_t v=0;v<NV;v++) {
            if (v==NV-1 || v<(size_t)W || v>=(size_t)(W*(W-1)) || v%W==0 || v%W==W-1)
                for (size_t d=0;d<2;d++) {double expected=MeshBin_uv(&source,2*v+d);bad|=memcmp(out+2*v+d,&expected,sizeof expected)!=0;}
        }
        if (bad) fprintf(stderr,"[region test] encoding %d status %d core %zu expansions %zu fixed %zu changed %zu\n",
            encoding,rc,report.core_faces,report.expansions,report.fixed_edge_expansions,report.patch.changed_vertices);
        failures+=bad!=0;
        /* Tiny resource budget, empty selection, invalid rectangle, and output
         * alias all refuse without changing a caller's transactional output. */
        for (int trial=0;trial<3;trial++) {
            double box[4]={rect[0],rect[1],rect[2],rect[3]};
            if (trial==1) {box[0]=shift+50;box[2]=shift+51;}
            if (trial==2) box[0]=box[2];
            for (size_t i=0;i<2*NV;i++) out[i]=42;
            rc=RibbonRegion_repair(arena,&source,box,trial==0?DBL_MIN:1,out,&report);
            bad=rc==0;
            for (size_t i=0;i<2*NV;i++) bad|=out[i]!=42;
            if (trial==0) bad|=!report.time_limit;
            failures+=bad!=0;
        }
        if (encoding) failures+=RibbonRegion_repair(arena,&source,rect,1,input,&report)!=-1;
        /* Already valid source is an exact identity, including the orphan. */
        input[2*(4*W+4)]=shift+(mirrored?-4:4);legacy[2*(4*W+4)]=(float)input[2*(4*W+4)];
        rc=RibbonRegion_repair(arena,&source,rect,10,out,&report);bad=rc!=0 || report.patch.changed_vertices!=0;
        if (!rc) for (size_t i=0;i<2*NV;i++) {double expected=MeshBin_uv(&source,i);bad|=memcmp(out+i,&expected,sizeof expected)!=0;}
        failures+=bad!=0;
    }
    /* A selection inside a triangle, across an edge with no contained vertex,
     * and across a degenerate UV line all select the original material. */
    double uv[6]={0,0,10,0,0,10};int32_t tri[3]={0,1,2};float positions[9]={0,0,0,10,0,0,0,10,0};
    MeshBinData single={0};single.nv=3;single.nf=1;single.uv64=uv;single.verts=positions;single.faces=tri;
    double inside[4]={1,1,2,2},edge[4]={4,-1,5,1},outside[4]={8,8,9,9};
    failures+=!rrg_meets(&single,0,inside) || !rrg_meets(&single,0,edge) || rrg_meets(&single,0,outside);
    uv[5]=0;failures+=!rrg_meets(&single,0,edge);uv[5]=10;
    /* A selected valid component must not pass as an identity repair while it
     * overlaps another source component. The caller's output remains exact. */
    float pair_xyz[18]={0,0,0,10,0,0,0,10,0, 0,0,1,10,0,1,0,10,1};
    double pair_uv[12]={0,0,10,0,0,10, 1,1,11,1,1,11},pair_out[12];int32_t pair_faces[6]={0,1,2,3,4,5};
    MeshBinData pair={0};pair.nv=6;pair.nf=2;pair.verts=pair_xyz;pair.uv64=pair_uv;pair.faces=pair_faces;
    double pick[4]={.1,.1,.2,.2};RibbonRegionReport report={0};
    for (size_t i=0;i<12;i++) pair_out[i]=42;
    int rc=RibbonRegion_repair(arena,&pair,pick,2,pair_out,&report);int bad=rc==0;
    for (size_t i=0;i<12;i++) bad|=pair_out[i]!=42;
    failures+=bad!=0;
    /* Equal original area on either side of a fold has no known reference
     * parity. Refuse that selected component without choosing a handedness. */
    float tie_xyz[12]={0,0,0,1,0,0,0,1,0,1,1,0};
    double tie_uv[8]={0,0,1,0,0,1,0,0},tie_out[8];int32_t tie_faces[6]={0,1,2,1,3,2};
    MeshBinData tie={0};tie.nv=4;tie.nf=2;tie.verts=tie_xyz;tie.uv64=tie_uv;tie.faces=tie_faces;
    for(size_t i=0;i<8;i++)tie_out[i]=42;
    rc=RibbonRegion_repair(arena,&tie,pick,2,tie_out,&report);
    bad=rc!=1 || report.ambiguous_components!=1 || !report.ambiguous_selected_faces || report.attempts;
    for(size_t i=0;i<8;i++)bad|=tie_out[i]!=42;
    failures+=bad!=0;
    /* Final-only file output and repeat refusal. */
    char directory[4096],src[4096],dst[4096];int scratch_ok=ves_selftest_dir(directory,sizeof directory,"ribbon_region")==0;
    if (!scratch_ok) failures++;
    else {
        snprintf(src,sizeof src,"%s/source.vmesh",directory);snprintf(dst,sizeof dst,"%s/result.vmesh",directory);
        rc=MeshBin_write_uv64(src,single.verts,single.nv,single.faces,single.nf,single.uv64);
        if (!rc) rc=RibbonRegion_write(src,dst,inside,2);
        MeshBinData loaded={0};bad=rc!=0 || MeshBin_read_precise_arena(arena,dst,&loaded)!=0;
        if (!bad) bad|=loaded.nv!=3 || loaded.nf!=1 || memcmp(loaded.uv64,uv,sizeof uv)!=0;
        bad|=RibbonRegion_write(src,dst,inside,2)==0;failures+=bad!=0;
        if (!failures) ves_selftest_clean(directory);
    }
    Arena_dispose(&arena);
    fprintf(stderr,"[selftest] adaptive source region repair: %s (%d failures)\n",failures?"FAIL":"ok",failures);
    return failures;
}
