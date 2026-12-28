/* Inputs are immutable for a checkpointed run. Bind source ASR payload digest,
 * file identity, volume metadata, arguments and the exact executable. */
/* (2026-10-28, vesuvius-c-22) 1: a directory's size is hashed as zero -- only the exact-parent migration's fallback sets it
 * (agc_identity_writer), for a parent whose run started while NTFS reported another size for an unchanged directory */
static int agc_zero_dir_sizes;
static int agc_hash_file_named(VesSha256 *sha,const char *path,const char *name,int tail_only,int required)
{
    size_t len=name?strlen(name):0;VesSha256_update(sha,&len,sizeof len);
    if(!path)return required?-1:0;
    VesSha256_update(sha,name,len);
#ifdef _WIN32
    struct _stat64 st;int exists=_stat64(path,&st)==0;
#else
    struct stat st;int exists=stat(path,&st)==0;
#endif
    VesSha256_update(sha,&exists,sizeof exists);
    if(!exists)return required?-1:0;
#ifdef _WIN32
    int is_dir=(st.st_mode & _S_IFMT)==_S_IFDIR;
#else
    int is_dir=S_ISDIR(st.st_mode);
#endif
    int64_t info[2]={agc_zero_dir_sizes && is_dir ? 0 : (int64_t)st.st_size,(int64_t)st.st_mtime};VesSha256_update(sha,info,sizeof info);
    if(tail_only<0)return 0;
    FILE *f=fopen(path,"rb");if(!f)return -1;int bad=0;uint8_t buffer[65536];
    if(tail_only){
        if(st.st_size<64 || agsp_seek(f,(uint64_t)st.st_size-64) || fread(buffer,1,64,f)!=64)bad=1;
        else VesSha256_update(sha,buffer,64);
    }else{
        size_t n;while((n=fread(buffer,1,sizeof buffer,f))!=0)VesSha256_update(sha,buffer,n);
        if(ferror(f))bad=1;
    }
    if(fclose(f))bad=1;return bad?-1:0;
}
static int agc_hash_file(VesSha256 *sha,const char *path,int tail_only,int required)
{ return agc_hash_file_named(sha,path,path,tail_only,required); }

/* Explicit, narrowly qualified migration from the frozen predecessor: the
 * join scratch-lifetime fix preserves its numerical algorithm and ASR ABI.
 * No arbitrary executable or unverified input identity is accepted. */
static const char agc_join_memory_parent_sha[]="03d60f490dcf4f34227d6c05d268d0347d36bcff50f62bcf21d2c3b9638d4a65";
static int agc_digest_matches(const char *path,const char *expected)
{
    FILE *f=path?fopen(path,"rb"):NULL;if(!f)return 0;
    VesSha256 sha;VesSha256_init(&sha);uint8_t buffer[65536];size_t n;
    while((n=fread(buffer,1,sizeof buffer,f))!=0)VesSha256_update(&sha,buffer,n);
    int bad=ferror(f);if(fclose(f))bad=1;char actual[65];VesSha256_hex(&sha,actual);
    return !bad && !strcmp(actual,expected);
}

/* (2026-10-28, vesuvius-c-22) main cebf7654's engines, x64 (output/engines/sheet_assemble_20261028_main_cebf7654) and its worker
 * twin (~/vesuvius-c-build/engines/sheet_assemble_20261028_main_cebf7654_worker_frozen).  The speed lane's changes since are
 * exact -- the same outputs and the same checkpoint state at every phase (C4: a main checkpoint resumed here finishes
 * byte-identical to main finishing it) -- so a checkpoint of either resumes here at ANY phase boundary. */
static const char *const agc_exact_parent_sha[]={
    /* Frozen LQA25 slab grow-join predecessor for this checkpoint ABI. */
#ifdef _WIN32
    "11393d7c3a2fde11b02b69d96b6b0cea990320ae5a48c8aa26106eaa62b3ad8c",
#elif defined(__aarch64__)
    "f1b23ad34014dec6b164db57d4946ca6201600d5e9181a65f40168b1269d65b5",
#endif
    /* (2026-11-25) the slab grow-join record itself (sheet_assemble_20261123_slab_grow_join): the crumb-pass release is
     * that record with the crumb pass after the rounds -- the same rounds and the same checkpoint ABI -- so a record
     * checkpoint resumes here at any phase boundary (a FINAL one runs only the crumb pass, the re-pack and the exports). */
#ifdef _WIN32
    "af1007b06ca388d9d3ac22b7c05daf5cc34794fce48944e019acc56aa90e6b76",
    /* (2026-11-24) the crop A/B's base build v2 (x64 9a415255: the record's rounds bit for bit plus grow_pieces.csv):
     * its crop checkpoints resume here, so this exact binary is checked against the A/B's arms on real data */
    "9a415255c639d471bc6ac8b75f0547b43160c9573bb67d50c43ade105ce325bf",
#elif defined(__aarch64__)
    "4aaa70327cdb091e308ccdf40ab413e6ea3df843534ceb2f09c83a8ab6b6021f",
#endif
    /* (2026-12-01, afgw8) afgw6 (sheet_assemble_20261129_asmfrag_eject4_gw5) and afgw7 (..._v22d): the same rounds and the
     * same checkpoint state as this engine.  afgw7 differs from afgw6 only in the region pack's refusal bound, which runs
     * before any checkpoint and is skipped on a resume; afgw8 differs from afgw7 only in the growth admission's scheduling.
     * So their checkpoints resume here at any phase boundary: PHerc0175A slab 02's (the afgw6c twin's), slab 01's (afgw7c). */
#ifdef _WIN32
    "5a29a9ac86f3ec4197edf65e46a2e08a9776e90b566d4a5307ce6dbfd6490149",
    "347a8f62aec79385bd8db1eb8f923932a5c2a20c8f1c24ab596c8f1cfd9fa4d5",
    /* (afgw8b) afgw8 itself: afgw8b changes only the growth admission's material estimate (scheduling) */
    "fcbc8e6d9183eb12f0f0ecd0cd418870397a773ee846a1589f919860c9d0824f",
#elif defined(__aarch64__)
    "46f300d7eccbf87c994a8c7ce0b36f6cb937f5e87f681bf5dfb025bd1a4ecff4",
    "764da65f56c45f7b9fed3d029e7dabb8376e178b3b4819f8f906df1c6c3783b0",
    "db2c325c9d1a593dd5d3785856df65bb5b4bcceec11a047fc8b268b245ce2bf4",
#endif
    "6e9b1a02bfc2d6b4ded3402da5aeece75ad5f0a8ee350fcf41bc8e20bc165f52",
                                                 "fb4ee3a1117f4c7c2a8c0309748795f3770b7e982985b59016e545ddd8094cc0",
                                                 /* (2026-10-28) speed bl5 a4aa8e6: x64, AArch64 build */
                                                 "ca1a6fa781ec5bae027ead5b8482398c16fddbe78abc840c06685fb32a6cddc4",
                                                 "1ca6c0f7f3776a50890c2af904731c75c55e24fdfcaaeb34d0f64fbbca6fc176",
                                                 /* rv10 c9421e53: same growth decisions and checkpoint ABI.
                                                  * Saving accepted absorption coordinates repairs bookkeeping;
                                                  * the predecessor could only commit with zero absorption. */
                                                 "8ef49c81214615041e438a0a28b0628f239347da805d0b1c51c1f3e711715cb3"};
static int agc_exact_parent(const char *path)
{
    for(size_t k=0;k<sizeof agc_exact_parent_sha/sizeof *agc_exact_parent_sha;k++)if(agc_digest_matches(path,agc_exact_parent_sha[k]))return 1;
    return 0;
}

/* the identity of <content> (an executable) under <label>: the writer's own label is its executable's path on Windows
 * (GetModuleFileNameA) and /proc/self/exe on Linux; NULL content = this process's executable */
static int agc_identity_named(const char *input,const char *axis,const char *raw,const char *prob,const char *fibre,
                              const char *wrap,const char *target,double minimum,int export_only,const char *content,
                              const char *label,char key[65])
{
    VesSha256 sha;VesSha256_init(&sha);char path[2048];
    VesSha256_update(&sha,"post-assembly-checkpoint-v1",27);VesSha256_update(&sha,&minimum,sizeof minimum);
    VesSha256_update(&sha,&export_only,sizeof export_only);
    {const char *number=getenv("VESUVIUS_GJ_NUMBER");if(number && *number && strcmp(number,"0")){VesSha256_update(&sha,"number",6);VesSha256_update(&sha,number,strlen(number));
        if(agn_beside(input,"layer_place.csv",path,sizeof path)||agc_hash_file(&sha,path,0,1))return -1;}}   /* (2026-12-26) */
    {const char *border=getenv("VESUVIUS_GJ_BORDER");if(border && *border && strcmp(border,"0")){VesSha256_update(&sha,"border",6);VesSha256_update(&sha,border,strlen(border));}}   /* (2026-12-26) */
    {const char *windows=getenv("VESUVIUS_RIBBON_WINDOWS"),*sheets=getenv("VESUVIUS_GJ_WINDOW_SHEETS");if(windows && *windows && strcmp(windows,"0") && !(sheets && !strcmp(sheets,"0")))VesSha256_update(&sha,"sheets",6);}   /* (2026-12-25) */
    {const char *windows=getenv("VESUVIUS_RIBBON_WINDOWS");if(windows && *windows && strcmp(windows,"0"))VesSha256_update(&sha,windows,strlen(windows));}   /* (2026-12-25) */
    {const char *parts=getenv("VESUVIUS_RIBBON_PARTS");if(parts && *parts && strcmp(parts,"0")){VesSha256_update(&sha,"parts",5);VesSha256_update(&sha,parts,strlen(parts));}}   /* (2026-12-25) */
    if(agc_hash_file_named(&sha,content?content:label,label,0,1)||agc_hash_file(&sha,input,1,1)||agc_hash_file(&sha,axis,0,1)||
       agc_hash_file(&sha,target,0,0)||agc_hash_file(&sha,wrap,-1,0))return -1;
    const char *volume[3]={raw,prob,fibre};
    for(int k=0;k<3;k++){
        if(agc_hash_file(&sha,volume[k],-1,0))return -1;if(!volume[k])continue;
        const char *suffix[6]={"presence/.zarray","presence/0/.zarray","nx/.zarray","nx/0/.zarray","ny/.zarray","ny/0/.zarray"};
        for(int j=0;j<(k==2?6:2);j++){
            if(snprintf(path,sizeof path,"%s/%s",volume[k],k==2?suffix[j]:(j?"0/.zarray":".zarray"))>=(int)sizeof path ||
               agc_hash_file(&sha,path,0,0))return -1;
        }
    }
    VesSha256_hex(&sha,key);return 0;
}
static int agc_identity_engine(const char *input,const char *axis,const char *raw,const char *prob,const char *fibre,
                         const char *wrap,const char *target,double minimum,int export_only,const char *parent,char key[65])
{
    char executable[2048];
#ifdef _WIN32
    DWORD n=GetModuleFileNameA(NULL,executable,sizeof executable);if(!n || n>=sizeof executable)return -1;
    if(parent && snprintf(executable,sizeof executable,"%s",parent)>=(int)sizeof executable)return -1;
#else
    snprintf(executable,sizeof executable,"/proc/self/exe");
#endif
    return agc_identity_named(input,axis,raw,prob,fibre,wrap,target,minimum,export_only,parent?parent:executable,executable,key);
}
/* (2026-10-28) the identity <parent>'s own run computed: its content under its own label -- on Windows its path as given
 * (as_self 1) or this run's executable's path (0); on Linux both are /proc/self/exe -- directories' sizes as they read now
 * (zero_dirs 0) or as zero (1: see agc_zero_dir_sizes) */
static int agc_identity_writer(const char *input,const char *axis,const char *raw,const char *prob,const char *fibre,
                               const char *wrap,const char *target,double minimum,int export_only,const char *parent,
                               int as_self,int zero_dirs,char key[65])
{
    int rc;
    agc_zero_dir_sizes=zero_dirs;
#ifdef _WIN32
    if(as_self)rc=agc_identity_named(input,axis,raw,prob,fibre,wrap,target,minimum,export_only,parent,parent,key);
    else
#else
    (void)as_self;
#endif
    rc=agc_identity_engine(input,axis,raw,prob,fibre,wrap,target,minimum,export_only,parent,key);
    agc_zero_dir_sizes=0;
    return rc;
}
static int agc_identity(const char *input,const char *axis,const char *raw,const char *prob,const char *fibre,
                         const char *wrap,const char *target,double minimum,int export_only,char key[65])
{ return agc_identity_engine(input,axis,raw,prob,fibre,wrap,target,minimum,export_only,NULL,key); }
