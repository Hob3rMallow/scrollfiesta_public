static int rp_test_write(const char *prefix,const char *suffix,const void *data,size_t bytes)
{
    char path[4096];if(rp_path(path,prefix,suffix))return -1;
    FILE *stream=fopen(path,"wb");if(!stream)return -1;
    int okay=fwrite(data,1,bytes,stream)==bytes && !ferror(stream);
    if(fclose(stream))okay=0;return okay?0:-1;
}

int RibbonPatch_selftest(void)
{
    enum { W=7, P=5, NV=W*W+7, NF=2*(W-1)*(W-1)+2, PN=P*P, PF=2*(P-1)*(P-1) };
    float xyz[3*NV]={0},patch_xyz[3*PN]={0},legacy[2*NV]={0},patch_legacy[2*PN]={0};
    double source_uv[2*NV],captured_uv[2*PN],repaired_uv[2*PN],output[2*NV],saved[2*NV];
    int32_t faces[3*NF],patch_faces[3*PF];uint64_t vertices[PN],ids[PF];
    size_t nf=0,pf=0;int failures=0;
    for(int y=0;y<W;y++)for(int x=0;x<W;x++){
        size_t v=(size_t)(y*W+x);xyz[3*v]=(float)x;xyz[3*v+1]=(float)y;
        if(x>0 && x+1<W && y>0 && y+1<W){
            size_t at=(size_t)((y-1)*P+x-1);vertices[at]=(uint64_t)v;
            memcpy(patch_xyz+3*at,xyz+3*v,3*sizeof(float));
        }
    }
    for(int y=0;y+1<W;y++)for(int x=0;x+1<W;x++){
        int32_t a=y*W+x;
        faces[3*nf]=a;faces[3*nf+1]=a+1;faces[3*nf+2]=a+W;
        faces[3*nf+3]=a+1;faces[3*nf+4]=a+W+1;faces[3*nf+5]=a+W;
        if(x>0 && x+2<W && y>0 && y+2<W){
            int32_t b=(y-1)*P+x-1;
            ids[pf]=(uint64_t)nf;ids[pf+1]=(uint64_t)(nf+1);
            patch_faces[3*pf]=b;patch_faces[3*pf+1]=b+1;patch_faces[3*pf+2]=b+P;
            patch_faces[3*pf+3]=b+1;patch_faces[3*pf+4]=b+P+1;patch_faces[3*pf+5]=b+P;pf+=2;
        }
        nf+=2;
    }
    /* A reversed, overlapping pair outside the selection is retained. The
     * repair must check its own interactions, not claim to repair that pair. */
    for(int t=0;t<2;t++){
        size_t a=(size_t)(W*W+3*t);
        xyz[3*a]=50;xyz[3*a+1]=50;xyz[3*(a+1)]=51;xyz[3*(a+1)+1]=50;
        xyz[3*(a+2)]=50;xyz[3*(a+2)+1]=51;
        faces[3*nf]=(int32_t)a;faces[3*nf+1]=(int32_t)(a+(t?1:2));faces[3*nf+2]=(int32_t)(a+(t?2:1));nf++;
    }
    Arena_T arena=Arena_new();
    MeshBinData source={0},captured={0},repaired={0};
    source.verts=xyz;source.faces=faces;source.nv=NV;source.nf=NF;
    captured.verts=patch_xyz;captured.faces=patch_faces;captured.nv=PN;captured.nf=PF;
    repaired=captured;repaired.uv64=repaired_uv;
    for(int encoding=0;encoding<3;encoding++){
        double shift=encoding==2?100000000.03125:.03125;
        for(size_t v=0;v<NV;v++){source_uv[2*v]=shift+xyz[3*v];source_uv[2*v+1]=shift+xyz[3*v+1];}
        source_uv[2*(3*W+3)]+=1.3;source_uv[2*(NV-1)]=-0.0;source_uv[2*(NV-1)+1]=.123456789123;
        for(size_t i=0;i<2*NV;i++)legacy[i]=(float)source_uv[i];
        source.uv=encoding?NULL:legacy;source.uv64=encoding?source_uv:NULL;
        for(size_t v=0;v<PN;v++)for(size_t d=0;d<2;d++){
            captured_uv[2*v+d]=MeshBin_uv(&source,2*(size_t)vertices[v]+d);
            patch_legacy[2*v+d]=(float)captured_uv[2*v+d];
            repaired_uv[2*v+d]=captured_uv[2*v+d];
        }
        repaired_uv[2*(2*P+2)]=shift+3;
        captured.uv=encoding?NULL:patch_legacy;captured.uv64=encoding?captured_uv:NULL;
        for(size_t i=0;i<2*NV;i++)saved[i]=MeshBin_uv(&source,i);
        RibbonPatchReport report={0};
        int rc=RibbonPatch_apply(arena,&source,&captured,&repaired,vertices,ids,NULL,output,&report);
        int bad=rc || !report.committed || report.changed_vertices!=1 || report.changed_faces!=6 ||
            report.outside_pins!=4*(P-1) || report.outside_changed_faces || !report.contact_walk_complete ||
            report.overlap_pairs || report.path_failures || report.source_nonpositive_patch_faces==0;
        if(!rc)for(size_t v=0;v<NV;v++){
            for(size_t d=0;d<2;d++){
                double expected=v==(size_t)(3*W+3) && d==0?shift+3:saved[2*v+d];
                bad|=memcmp(output+2*v+d,&expected,sizeof expected)!=0;
                double actual=MeshBin_uv(&source,2*v+d);bad|=memcmp(&actual,saved+2*v+d,sizeof actual)!=0;
            }
        }
        failures+=bad!=0;
        if(bad)fprintf(stderr,"[patch test] encoding %d status %d changed %zu faces %zu failed\n",encoding,rc,report.changed_vertices,report.changed_faces);
    }
    /* Stale captures, duplicate IDs, altered source geometry and moved outside
     * pins must all refuse transactionally. */
    for(int trial=0;trial<6;trial++){
        for(size_t i=0;i<2*NV;i++)output[i]=42;
        double old=captured_uv[0],old_target=repaired_uv[0];uint64_t old_id=vertices[1],old_face=ids[1];
        float old_xyz=patch_xyz[0];
        if(trial==0)captured_uv[0]+=.0001;
        if(trial==1)vertices[1]=vertices[0];
        if(trial==2)ids[1]=ids[0];
        if(trial==3)patch_xyz[0]+=.25f;
        if(trial==4)repaired_uv[0]+=.25;
        double old_center=repaired_uv[2*(2*P+2)];
        if(trial==5)repaired_uv[2*(2*P+2)]+=.8;
        RibbonPatchReport report={0};
        int rc=RibbonPatch_apply(arena,&source,&captured,&repaired,vertices,ids,NULL,output,&report);
        int bad=rc==0 || report.committed;
        for(size_t i=0;i<2*NV;i++)bad|=output[i]!=42;
        failures+=bad!=0;
        captured_uv[0]=old;repaired_uv[0]=old_target;vertices[1]=old_id;ids[1]=old_face;patch_xyz[0]=old_xyz;
        repaired_uv[2*(2*P+2)]=old_center;
    }
    /* A positive local patch can overlap an unrelated outside component.
     * Source incidence alone cannot detect this; the complete affected walk
     * must refuse it while preserving the caller's output sentinel. */
    for(int k=0;k<3;k++){
        size_t v=(size_t)(W*W+k);
        source_uv[2*v]=100000000.03125+2.6+(k==1?.7:0);
        source_uv[2*v+1]=100000000.03125+2.6+(k==2?.7:0);
    }
    for(size_t i=0;i<2*NV;i++)output[i]=42;
    RibbonPatchReport report={0};
    int rc=RibbonPatch_apply(arena,&source,&captured,&repaired,vertices,ids,NULL,output,&report);
    int bad=rc!=1 || !report.contact_walk_complete || !report.overlap_pairs || report.committed;
    for(size_t i=0;i<2*NV;i++)bad|=output[i]!=42;
    failures+=bad!=0;
    /* The identical already-valid local patch does not modify or newly
     * certify pre-existing contacts in the rest of the source. */
    source_uv[2*(3*W+3)]=captured_uv[2*(2*P+2)]=repaired_uv[2*(2*P+2)];
    rc=RibbonPatch_apply(arena,&source,&captured,&repaired,vertices,ids,NULL,output,&report);
    failures+=rc || report.changed_faces || !report.committed || memcmp(output,source_uv,sizeof output)!=0;
    failures+=RibbonPatch_apply(arena,&source,&captured,&repaired,vertices,ids,NULL,source_uv,&report)!=-1;
    {
        char directory[4096],input[4096],prefix[4096],destination[4096],path[4096];
        int disk_bad=ves_selftest_dir(directory,sizeof directory,"ribbon_patch")!=0;
        disk_bad|=rp_path(input,directory,"/source.vmesh") || rp_path(prefix,directory,"/patch") ||
            rp_path(destination,directory,"/result.vmesh");
        uint8_t core[PF];memset(core,1,sizeof core);
        if(!disk_bad)disk_bad|=MeshBin_write_uv64(input,xyz,NV,faces,NF,source_uv)!=0;
        if(!disk_bad)disk_bad|=rp_path(path,prefix,"_input.vmesh") || MeshBin_write_uv64(path,patch_xyz,PN,patch_faces,PF,captured_uv)!=0;
        if(!disk_bad)disk_bad|=rp_path(path,prefix,"_solved.vmesh") || MeshBin_write_uv64(path,patch_xyz,PN,patch_faces,PF,repaired_uv)!=0;
        if(!disk_bad)disk_bad|=rp_test_write(prefix,"_vertex_ids.u64",vertices,sizeof vertices) ||
            rp_test_write(prefix,"_face_ids.u64",ids,sizeof ids) || rp_test_write(prefix,"_core.u8",core,sizeof core);
        MeshBinData stored={0};
        if(!disk_bad)disk_bad|=RibbonPatch_write(input,prefix,destination)!=0 || MeshBin_read_precise_arena(arena,destination,&stored)!=0;
        if(!disk_bad){
            disk_bad|=stored.nv!=NV || stored.nf!=NF || !stored.uv64 ||
                memcmp(stored.verts,xyz,sizeof xyz) || memcmp(stored.faces,faces,sizeof faces) || memcmp(stored.uv64,source_uv,sizeof source_uv);
            disk_bad|=RibbonPatch_write(input,prefix,destination)==0;
            disk_bad|=rp_path(destination,directory,"/truncated.vmesh") || rp_test_write(prefix,"_face_ids.u64",ids,sizeof ids-sizeof *ids);
            disk_bad|=RibbonPatch_write(input,prefix,destination)==0;
            FILE *unexpected=fopen(destination,"rb");if(unexpected){fclose(unexpected);disk_bad=1;}
        }
        failures+=disk_bad!=0;
        if(!disk_bad)(void)ves_selftest_clean(directory);
    }
    Arena_dispose(&arena);
    fprintf(stderr,"[selftest] source-relative UV patch: %s (%d failures)\n",failures?"FAIL":"ok",failures);
    return failures;
}
