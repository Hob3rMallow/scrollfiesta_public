/* Exercise the public entry point: initial load/pack, interrupted continuation,
 * export replay, and identity checks on the actual source and volume metadata. */
static int asv_checkpoint_selftest(void)
{
    char dir[512],input[800],axis[800],raw[800],prob[800],reference[800],restart[800],path[1024],other[1024];
    int bad=0;if(ves_selftest_dir(dir,sizeof dir,"ribbon_checkpoint"))return 1;
    snprintf(path,sizeof path,"%s/parent-test",dir);FILE *parent_test=fopen(path,"wb");
    if(!parent_test)return 1;
    bad|=fputs("abc",parent_test)<0;if(fclose(parent_test))bad=1;
    bad|=!agc_digest_matches(path,"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    bad|=agc_digest_matches(path,agc_join_memory_parent_sha);
    bad|=agc_digest_matches(NULL,agc_join_memory_parent_sha);
    {   /* (2026-10-28) the identity's directory-size conventions: a directory hashes its real size by default and zero under
         * the migration fallback (agc_zero_dir_sizes); a file hashes its size under both */
        for(int zero=0;zero<2 && !bad;zero++)for(int is_file=0;is_file<2 && !bad;is_file++){
            const char *p=is_file?path:dir;
#ifdef _WIN32
            struct _stat64 sd;bad|=_stat64(p,&sd)!=0;
#else
            struct stat sd;bad|=stat(p,&sd)!=0;
#endif
            VesSha256 a,b;VesSha256_init(&a);VesSha256_init(&b);
            agc_zero_dir_sizes=zero;bad|=agc_hash_file_named(&a,p,p,-1,1)!=0;agc_zero_dir_sizes=0;
            size_t len=strlen(p);int one=1;int64_t info[2]={zero && !is_file ? 0 : (int64_t)sd.st_size,(int64_t)sd.st_mtime};
            VesSha256_update(&b,&len,sizeof len);VesSha256_update(&b,p,len);VesSha256_update(&b,&one,sizeof one);
            VesSha256_update(&b,info,sizeof info);
            char ha[65],hb[65];VesSha256_hex(&a,ha);VesSha256_hex(&b,hb);bad|=strcmp(ha,hb)!=0;
        }
        if(bad)fprintf(stderr,"  checkpoint identity: directory-size conventions FAIL\n");
    }
    if(bad)return 1;
    snprintf(input,sizeof input,"%s/input.asr",dir);snprintf(axis,sizeof axis,"%s/axis.csv",dir);
    snprintf(raw,sizeof raw,"%s/ct.zarr",dir);snprintf(prob,sizeof prob,"%s/prob.zarr",dir);
    snprintf(reference,sizeof reference,"%s/reference",dir);snprintf(restart,sizeof restart,"%s/restart",dir);
    AsmRun run={0};run.arena=Arena_new();uint8_t *vol=malloc((size_t)128*128*128);
    if(!vol){bad=1;goto done;}
    bad=agc_test_fixture(&run,reference,0);run.layer_d_global=12;run.continuity_ready=1;
    for(size_t c=0;c<run.n_charts;c++){
        AsmChart *ch=run.charts+c;memset(ch->centroid,0,sizeof ch->centroid);
        for(int d=0;d<3;d++){ch->bbox_lo[d]=INFINITY;ch->bbox_hi[d]=-INFINITY;}
        for(size_t v=0;v<ch->nv;v++){
            float *p=ch->xyz+3*v,z=p[0];p[0]=p[1];p[1]=p[2];p[2]=z;
            ch->nrm[3*v]=0;ch->nrm[3*v+2]=1;
            for(int d=0;d<3;d++){ch->centroid[d]+=p[d]/ch->nv;ch->bbox_lo[d]=fminf(ch->bbox_lo[d],p[d]);ch->bbox_hi[d]=fmaxf(ch->bbox_hi[d],p[d]);}
        }
    }
    FILE *f=fopen(axis,"wb");if(!f){bad=1;goto done;}
    bad|=fputs("-100,0,0\n0,0,0\n200,0,0\n",f)<0;if(fclose(f))bad=1;
    for(int channel=0;channel<2&&!bad;channel++){
        for(int z=0;z<128;z++)for(int y=0;y<128;y++)for(int x=0;x<128;x++){
            double p=exp(-(double)(x-40)*(x-40)/(2*1.5*1.5));
            vol[((size_t)z*128+y)*128+x]=(uint8_t)lrint(channel?60+80*p:70*p);
        }
        bad=apg_test_zarr(channel?raw:prob,vol)!=0;
    }
    if(!bad)bad=AsmStore_write_run(input,&run)!=0;
    if(!bad)bad=asv_ribbon_case(input,axis,reference,0,1,raw,prob,NULL,NULL,NULL,0)!=0;
    agc_test_stop_phase=AGC_LOAD;agc_test_stop_round=-1;
    if(!bad)bad=asv_ribbon_case(input,axis,restart,0,1,raw,prob,NULL,NULL,NULL,0)==0;
    agc_test_stop_phase=AGC_FINAL;
    if(!bad)bad=asv_ribbon_case(input,axis,restart,0,1,raw,prob,NULL,NULL,NULL,0)==0;
    agc_test_stop_phase=-1;
    if(!bad)bad=asv_ribbon_case(input,axis,restart,0,1,raw,prob,NULL,NULL,NULL,0)!=0;
    const char *files[]={"stage6_repaired.vmesh","stage6_filled.vmesh","stage6_grow.vmesh","stage6_fill.vmesh","region_pack.csv"};
    for(size_t k=0;k<sizeof files/sizeof files[0]&&!bad;k++){
        snprintf(path,sizeof path,"%s/%s",reference,files[k]);snprintf(other,sizeof other,"%s/%s",restart,files[k]);
        bad=!agc_test_same_file(path,other);
    }
    if(!bad)bad=asv_ribbon_case(input,axis,restart,1,1,raw,prob,NULL,NULL,NULL,0)==0;
    snprintf(path,sizeof path,"%s/.zarray",prob);f=fopen(path,"ab");
    if(!f)bad=1;else{fputs("\n",f);fclose(f);}
    if(!bad)bad=asv_ribbon_case(input,axis,restart,0,1,raw,prob,NULL,NULL,NULL,0)==0;
done:
    agc_test_stop_phase=agc_test_stop_round=-1;free(vol);Arena_dispose(&run.arena);
    fprintf(stderr,"  ribbon checkpoint public entry: load, resume, export parity, argument and volume identity: %s\n",bad?"FAIL":"ok");
    if(!bad)ves_selftest_clean(dir);return bad;
}
