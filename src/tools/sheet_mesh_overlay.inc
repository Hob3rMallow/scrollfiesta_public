/* Consume a completed holder overlay before inventory cleaning. Unchanged
 * cubes retain their original paths; changed cubes contain only retained
 * original faces. A partial slab cannot silently stand in for the full pile. */
static int sao_exists(const char *path)
{
    FILE *fp=fopen(path,"rb");
    if(!fp)return 0;
    fclose(fp);return 1;
}

static int sao_box(const JsonValue *root,const char *key,long box[6])
{
    const JsonValue *v=Json_object_get(root,key);
    if(Json_array_len(v)!=6)return -1;
    for(size_t k=0;k<6;k++)box[k]=Json_as_long(Json_array_get(v,k),-1);
    for(size_t d=0;d<3;d++)if(box[2*d]<0 || box[2*d+1]<=box[2*d])return -1;
    return 0;
}

static int sa_pile_scan(Arena_T arena,const char *dir,MeshPileEntry **pile,size_t *count,const SaConfig *cfg)
{
    char manifest[2048],partial[2048],report[2048],ledger[2048];
    *pile=NULL;*count=0;
    if(snprintf(manifest,sizeof manifest,"%s/holder_mesh_inputs.json",dir)>=(int)sizeof manifest ||
       snprintf(partial,sizeof partial,"%s.partial",manifest)>=(int)sizeof partial ||
       snprintf(report,sizeof report,"%s/holder_mesh_report.json",dir)>=(int)sizeof report ||
       snprintf(ledger,sizeof ledger,"%s/holder_mesh_components.csv",dir)>=(int)sizeof ledger)return -1;
    if(!sao_exists(manifest)){
        if(sao_exists(partial) || sao_exists(report) || sao_exists(ledger)){
            fprintf(stderr,"[inventory] incomplete holder overlay: %s\n",dir);return -1;
        }
        return MeshPile_scan_arena(arena,dir,pile,count,cfg->have_bbox?sa_bbox_filter:NULL,(void *)cfg);
    }
    const char *error=NULL;const JsonValue *root=Json_parse_file(arena,manifest,&error);
    const JsonValue *receipt=Json_parse_file(arena,report,&error);
    const char *schema=root?Json_as_string(Json_object_get(root,"schema")):NULL;
    long coverage[6],target[6],observed[6];
    if(!schema || strcmp(schema,"holder-mesh-overlay-v2") || !receipt || !sao_exists(ledger) ||
       !Json_as_bool(Json_object_get(root,"complete"),0) ||
       !Json_as_bool(Json_object_get(receipt,"complete"),0) ||
       sao_box(root,"coverage_bbox_l0_zyx",coverage) || sao_box(root,"target_bbox_l0_zyx",target) ||
       sao_box(receipt,"coverage_bbox_l0_zyx",observed))return -1;
    for(size_t d=0;d<3;d++){
        long lo=cfg->have_bbox?cfg->pile_bbox[2*d]:target[2*d];
        long hi=cfg->have_bbox?cfg->pile_bbox[2*d+1]:target[2*d+1];
        if(coverage[2*d]!=observed[2*d] || coverage[2*d+1]!=observed[2*d+1] ||
           coverage[2*d]<target[2*d] || coverage[2*d+1]>target[2*d+1] ||
           lo<coverage[2*d] || hi>coverage[2*d+1] || hi<=lo){
            fprintf(stderr,"[inventory] holder overlay does not cover the requested box\n");return -1;
        }
    }
    const JsonValue *files=Json_object_get(Json_object_get(root,"dump"),"files");
    size_t n=Json_array_len(files),kept=0;
    if(Json_type(files)!=JSON_ARRAY || Json_member_long(receipt,"retained_meshes",-1)!=(long)n)return -1;
    MeshPileEntry *out=ARENA_CALLOC(arena,n?n:1,sizeof *out);
    for(size_t i=0;i<n;i++){
        const char *path=Json_as_string(Json_object_get(Json_array_get(files,i),"path"));
        if(!path || strlen(path)>=sizeof out[i].path || !MeshBin_looks_complete(path))return -1;
        const char *name=path;
        for(const char *p=path;*p;p++)if(*p=='/' || *p=='\\')name=p+1;
        long z=0,y=0,x=0;char id[24]={0};
        if(MeshPile_parse_cube_id(name,id,&z,&y,&x) || !strstr(name,"_final_all.vmesh") ||
           z<coverage[0] || z>=coverage[1] || y<coverage[2] || y>=coverage[3] ||
           x<coverage[4] || x>=coverage[5])return -1;
        MeshPileEntry *e=out+i;
        memcpy(e->path,path,strlen(path)+1);memcpy(e->cube_id,id,sizeof id);
        e->oz=(int32_t)z;e->oy=(int32_t)y;e->ox=(int32_t)x;e->has_id=1;
    }
    MeshPile_sort(out,n);
    for(size_t i=0;i<n;i++){
        if(i && out[i].oz==out[i-1].oz && out[i].oy==out[i-1].oy && out[i].ox==out[i-1].ox)return -1;
    }
    for(size_t i=0;i<n;i++)if(!cfg->have_bbox || sa_bbox_filter((void *)cfg,out[i].oz,out[i].oy,out[i].ox))out[kept++]=out[i];
    *pile=kept?out:NULL;*count=kept;
    fprintf(stderr,"[inventory] completed holder overlay: %zu of %zu retained cube meshes selected before cleaning\n",kept,n);
    return 0;
}

static int sa_overlay_selftest(void)
{
    char dir[1024],source[1200],manifest[1200],report[1200],ledger[1200];
    if(ves_selftest_dir(dir,sizeof dir,"sheet_holder_overlay"))return 1;
    for(char *p=dir;*p;p++)if(*p=='\\')*p='/';
    snprintf(source,sizeof source,"%s/z00000_y00000_x00000_step12_final_all.vmesh",dir);
    snprintf(manifest,sizeof manifest,"%s/holder_mesh_inputs.json",dir);
    snprintf(report,sizeof report,"%s/holder_mesh_report.json",dir);
    snprintf(ledger,sizeof ledger,"%s/holder_mesh_components.csv",dir);
    const float xyz[]={0,0,0,0,1,0,1,0,0};const int32_t face[]={0,1,2};
    int fail=MeshBin_write(source,xyz,3,face,1,NULL)!=0;
    FILE *fp=fopen(manifest,"wb");
    if(!fp)fail++;
    else{
        fprintf(fp,"{\"schema\":\"holder-mesh-overlay-v2\",\"complete\":true,"
            "\"coverage_bbox_l0_zyx\":[0,128,0,128,0,128],\"target_bbox_l0_zyx\":[0,256,0,128,0,128],"
            "\"dump\":{\"files\":[{\"path\":\"%s\"}]}}\n",source);
        if(fclose(fp))fail++;
    }
    SaConfig cfg;sa_config_defaults(&cfg);
    Arena_T a=Arena_new();MeshPileEntry *pile=NULL;size_t n=0;
    if(!sa_pile_scan(a,dir,&pile,&n,&cfg))fail++; /* no completion receipt */
    fp=fopen(report,"wb");
    if(!fp)fail++;
    else{
        fputs("{\"complete\":true,\"retained_meshes\":1,\"coverage_bbox_l0_zyx\":[0,128,0,128,0,128]}\n",fp);
        if(fclose(fp))fail++;
    }
    if(!sa_pile_scan(a,dir,&pile,&n,&cfg))fail++; /* partial slab cannot replace full target */
    cfg.have_bbox=1;long box[]={0,128,0,128,0,128};memcpy(cfg.pile_bbox,box,sizeof box);
    if(!sa_pile_scan(a,dir,&pile,&n,&cfg))fail++; /* source disposition receipt is mandatory */
    fp=fopen(ledger,"wb");if(!fp)fail++;else{fputs("cube,component,rejected\n",fp);if(fclose(fp))fail++;}
    if(sa_pile_scan(a,dir,&pile,&n,&cfg) || n!=1 || !pile || strcmp(pile[0].path,source))fail++;
    ves_unlink(source);
    if(!sa_pile_scan(a,dir,&pile,&n,&cfg))fail++; /* missing original is never omitted */
    Arena_dispose(&a);
    fprintf(stderr,"[selftest] holder overlay inventory: %d failure(s)\n",fail);
    if(!fail)ves_selftest_clean(dir);
    return fail;
}

