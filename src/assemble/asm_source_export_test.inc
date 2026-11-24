/* The first material pass must preserve measured axes and leave an actual
 * enclosed hole for the targeted acquisition pass, even with winding keys. */
static int asv_source_export_selftest(void)
{
    char dir[1024],input[1200],axis[1200],out[1200],path[1400],report[8192]={0};
    if(ves_selftest_dir(dir,sizeof dir,"winding_source_export"))return 1;
    Arena_T arena=Arena_new();AsmRun run={0};AsmChart chart={0};int bad=0;
    float uv[]={0,0,12,0,12,12,0,12,4,4,8,4,8,8,4,8},xyz[24];
    int32_t faces[]={0,1,5,0,5,4,1,2,6,1,6,5,2,3,7,2,7,6,3,0,4,3,4,7};
    int32_t source_vertex[]={0,1,2,3,4,5,6,7};
    double placed[16],angle=.37;
    for(int v=0;v<8;v++){
        xyz[3*v]=uv[2*v+1];xyz[3*v+1]=uv[2*v];xyz[3*v+2]=500;
        placed[2*v]=cos(angle)*uv[2*v]-sin(angle)*uv[2*v+1]+123;
        placed[2*v+1]=sin(angle)*uv[2*v]+cos(angle)*uv[2*v+1]+456;
    }
    chart.id=0;chart.cube=-1;chart.parent=-1;chart.component=0;
    chart.nv=8;chart.nf=8;chart.xyz=xyz;chart.uv=uv;chart.placed_uv=placed;chart.faces=faces;chart.vid=source_vertex;
    chart.placed=1;chart.placement_state=ASM_PLACE_ROOT;chart.area3d=128;
    chart.centroid[0]=6;chart.centroid[1]=6;chart.centroid[2]=500;
    chart.bbox_hi[0]=12;chart.bbox_hi[1]=12;chart.bbox_lo[2]=chart.bbox_hi[2]=500;
    run.arena=arena;run.charts=&chart;run.n_charts=1;run.layer_d_global=10;run.continuity_ready=1;
    snprintf(input,sizeof input,"%s/input.asr",dir);
    snprintf(axis,sizeof axis,"%s/axis.csv",dir);
    snprintf(out,sizeof out,"%s/source",dir);
    FILE *file=fopen(axis,"wb");
    if(!file)bad=1;
    else{bad|=fprintf(file,"-100,0,0\n0,0,0\n100,0,0\n")<0;if(fclose(file))bad=1;}
    if(!bad){
        AsmAxis *physical_axis=AsmAxis_load(arena,axis);AsmRibbonKey key={0};
        bad=!physical_axis || AsmReadingOrder_ribbon_keys(&run,physical_axis,&key)!=0 || !key.source_supported;
    }
    if(!bad)bad=AsmStore_write_run(input,&run)!=0;
    if(!bad)bad=AsmRepair_winding_source_export_case(input,axis,out,0)!=0;
    if(!bad){
        MeshBinData mesh={0};snprintf(path,sizeof path,"%s/stage6_repaired.vmesh",out);
        bad=MeshBin_read_precise_arena(arena,path,&mesh)!=0 || mesh.nv!=8 || mesh.nf!=8;
        if(!bad){
            bad=memcmp(mesh.verts,xyz,sizeof xyz)!=0 || memcmp(mesh.faces,faces,sizeof faces)!=0;
            for(int v=1;v<8;v++)for(int d=0;d<2;d++)
                bad|=fabs((MeshBin_uv(&mesh,(size_t)(2*v+d))-MeshBin_uv(&mesh,(size_t)d))-
                          (placed[2*v+d]-placed[d]))>1e-10;
        }
    }
    const char *absent[]={"stage6_filled.vmesh","stage6_fill.vmesh","stage6_grow.vmesh","layer_fill.json","piece_grow.json"};
    for(size_t i=0;i<sizeof absent/sizeof absent[0];i++){
        snprintf(path,sizeof path,"%s/%s",out,absent[i]);file=fopen(path,"rb");
        if(file){bad=1;fclose(file);}
    }
    snprintf(path,sizeof path,"%s/ribbon_layout.json",out);file=fopen(path,"rb");
    if(!file)bad=1;
    else{
        size_t n=fread(report,1,sizeof report-1,file);report[n]=0;if(fclose(file))bad=1;
        bad|=!strstr(report,"\"source_only\":true,\"generation_deferred\":true,\"alignment_qualified\":false");
        bad|=!strstr(report,"\"mirrored_regions\":0") || !strstr(report,"\"turned_regions\":0");
    }
    fprintf(stderr,"  source-only winding preserves every face and measured axes, defers enclosed-hole generation: %s\n",bad?"FAIL":"ok");
    /* (2026-10-26) a minimum is the final display selection: the 32 vox^2 piece is not delivered, the 128 vox^2 one is,
     * whole, and min_piece.json records the applied selection */
    int bad_min=0;AsmChart pair[2];float xyz_small[24];char pair_input[1200],selected[1200];
    for(int k=0;k<24;k++)xyz_small[k]=xyz[k]+(k%3==2?40.f:0.f);
    pair[0]=chart;pair[1]=chart;pair[1].id=1;pair[1].xyz=xyz_small;pair[1].area3d=32;
    pair[1].centroid[2]=540;pair[1].bbox_lo[2]=pair[1].bbox_hi[2]=540;
    AsmRun two=run;two.charts=pair;two.n_charts=2;
    snprintf(pair_input,sizeof pair_input,"%s/pair.asr",dir);snprintf(selected,sizeof selected,"%s/selected",dir);
    bad_min=AsmStore_write_run(pair_input,&two)!=0 || AsmRepair_winding_source_export_case(pair_input,axis,selected,64)!=0;
    if(!bad_min){
        MeshBinData mesh={0};snprintf(path,sizeof path,"%s/stage6_repaired.vmesh",selected);
        bad_min=MeshBin_read_precise_arena(arena,path,&mesh)!=0 || mesh.nv!=8 || mesh.nf!=8 ||
                memcmp(mesh.verts,xyz,sizeof xyz)!=0;
    }
    snprintf(path,sizeof path,"%s/min_piece.json",selected);file=fopen(path,"rb");
    if(!file)bad_min=1;
    else{
        size_t n=fread(report,1,sizeof report-1,file);report[n]=0;if(fclose(file))bad_min=1;
        bad_min|=!strstr(report,"\"selection_applied\":true") || !strstr(report,"\"kept\":1,\"dropped\":1,");
    }
    fprintf(stderr,"  source-only minimum delivers only the pieces at or above it: %s\n",bad_min?"FAIL":"ok");
    bad|=bad_min;
    Arena_dispose(&arena);if(!bad)ves_selftest_clean(dir);return bad;
}
