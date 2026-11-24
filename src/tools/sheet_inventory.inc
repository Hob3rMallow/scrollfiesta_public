/* Bounded inventory preparation. This driver writes geometry once, with its
 * index in the same pass. Geometry algorithms remain in AsmClean_cube. Input
 * manifests and executable identities are frozen by the scheduling controller.
 * This artifact is clean geometry, not a boundary or assembly certificate. */
#include <errno.h>
#include <sys/stat.h>
#include "../common/sha256.h"

#define SA_INVENTORY_MAX_CUBES 64
#define SA_INVENTORY_MAX_INPUT_BYTES (UINT64_C(1) << 30)

static int sai_hash_file(const char *path,char sha[65])
{
    FILE *fp=fopen(path,"rb");if(!fp)return -1;
    VesSha256 h;VesSha256_init(&h);unsigned char data[65536];size_t n;
    while((n=fread(data,1,sizeof data,fp))!=0)VesSha256_update(&h,data,n);
    int rc=ferror(fp)?-1:0;if(fclose(fp))rc=-1;
    if(!rc)VesSha256_hex(&h,sha);return rc;
}

static int sai_stat(const char *path,uint64_t *bytes,uint64_t *mtime)
{
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA data;
    if(!GetFileAttributesExA(path,GetFileExInfoStandard,&data) ||
       (data.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY))return -1;
    *bytes=((uint64_t)data.nFileSizeHigh<<32)|data.nFileSizeLow;
    uint64_t ticks=((uint64_t)data.ftLastWriteTime.dwHighDateTime<<32)|data.ftLastWriteTime.dwLowDateTime;
    if(ticks<UINT64_C(116444736000000000))return -1;
    *mtime=ticks-UINT64_C(116444736000000000);
#else
    struct stat st;if(stat(path,&st) || !S_ISREG(st.st_mode) || st.st_mtime<0)return -1;
    *bytes=(uint64_t)st.st_size;
#ifdef __APPLE__
    *mtime=(uint64_t)st.st_mtime*UINT64_C(10000000)+(uint64_t)st.st_mtimespec.tv_nsec/100;
#else
    *mtime=(uint64_t)st.st_mtime*UINT64_C(10000000)+(uint64_t)st.st_mtim.tv_nsec/100;
#endif
#endif
    return 0;
}

static int sai_u64(const char *text,uint64_t *out)
{
    if(!text || !*text)return -1;
    for(const char *p=text;*p;p++)if(*p<'0' || *p>'9')return -1;
    errno=0;char *end=NULL;unsigned long long value=strtoull(text,&end,10);
    if(errno || !end || *end)return -1;*out=(uint64_t)value;return 0;
}

static int sai_sources(const JsonValue *root,AsmRun *run)
{
    const char *schema=Json_as_string(Json_object_get(root,"schema"));
    const JsonValue *sources=Json_object_get(root,"sources");
    size_t n=Json_array_len(sources);
    if(!schema || strcmp(schema,"inventory-clean-map-v1") || !n || n>SA_INVENTORY_MAX_CUBES)return -1;
    run->pile=ARENA_CALLOC(run->arena,n,sizeof *run->pile);run->n_cubes=n;
    uint64_t total=0;
    for(size_t i=0;i<n;i++){
        const JsonValue *row=Json_array_get(sources,i);
        const char *path=Json_as_string(Json_object_get(row,"path"));
        uint64_t expected_size,expected_time,bytes,mtime;
        if(!path || strlen(path)>=sizeof run->pile[i].path ||
           sai_u64(Json_as_string(Json_object_get(row,"bytes")),&expected_size) ||
           sai_u64(Json_as_string(Json_object_get(row,"mtime_100ns")),&expected_time) ||
           sai_stat(path,&bytes,&mtime) || bytes!=expected_size || mtime!=expected_time ||
           bytes>SA_INVENTORY_MAX_INPUT_BYTES-total || !MeshBin_looks_complete(path))return -1;
        total+=bytes;
        const char *base=path;for(const char *p=path;*p;p++)if(*p=='/' || *p=='\\')base=p+1;
        MeshPileEntry *e=run->pile+i;
        long pz,py,px;   /* the parser writes long; the record stores int32_t (.asr portability, 2026-10-14) */
        if(MeshPile_parse_cube_id(base,e->cube_id,&pz,&py,&px) ||
           !strstr(base,"_final_all.vmesh") || pz<INT32_MIN || pz>INT32_MAX || py<INT32_MIN || py>INT32_MAX ||
           px<INT32_MIN || px>INT32_MAX)return -1;
        e->oz=(int32_t)pz;e->oy=(int32_t)py;e->ox=(int32_t)px;
        e->has_id=1;memcpy(e->path,path,strlen(path)+1);
        if(i){const MeshPileEntry *prev=e-1;
            if(prev->oz>e->oz || (prev->oz==e->oz && (prev->oy>e->oy ||
               (prev->oy==e->oy && prev->ox>=e->ox))))return -1;}
    }
    return 0;
}

static int sai_sources_unchanged(const JsonValue *root)
{
    const JsonValue *sources=Json_object_get(root,"sources");
    for(size_t i=0;i<Json_array_len(sources);i++){
        const JsonValue *row=Json_array_get(sources,i);uint64_t a,b,x,y;
        if(sai_u64(Json_as_string(Json_object_get(row,"bytes")),&a) ||
           sai_u64(Json_as_string(Json_object_get(row,"mtime_100ns")),&b) ||
           sai_stat(Json_as_string(Json_object_get(row,"path")),&x,&y) || a!=x || b!=y)return -1;
    }
    return 0;
}

/* One writer per frozen map directory. An existing identity/result is immutable.
 * The request is durable before geometry; after a crash, a completed ASR can
 * recover a missing index without repeating any cleaning. */
static int sai_immutable_text(const char *path,const char *text)
{
    FILE *fp=fopen(path,"rb");size_t n=strlen(text);
    if(fp){int rc=0;for(size_t k=0;k<n;k++)if(fgetc(fp)!=(unsigned char)text[k]){rc=-1;break;}
        if(!rc && fgetc(fp)!=EOF)rc=-1;if(ferror(fp))rc=-1;fclose(fp);return rc;}
    char tmp[2048];if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    fp=fopen(tmp,"wb");if(!fp)return -1;
    int okay=fwrite(text,1,n,fp)==n && !fflush(fp);
#ifdef _WIN32
    if(okay && _commit(_fileno(fp)))okay=0;
#else
    if(okay && fsync(fileno(fp)))okay=0;
#endif
    if(fclose(fp))okay=0;
    if(okay){
#ifdef _WIN32
        okay=MoveFileExA(tmp,path,MOVEFILE_WRITE_THROUGH)!=0;
#else
        okay=rename(tmp,path)==0;
#endif
    }
    if(!okay)remove(tmp);return okay?0:-1;
}

static int sai_exists(const char *path)
{
    FILE *fp=fopen(path,"rb");if(!fp)return 0;fclose(fp);return 1;
}

static int sa_inventory_clean_case(const char *exe,const char *manifest,const char *out,const char *config)
{
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;
    SaConfig cfg;sa_config_defaults(&cfg);
    const char *error=NULL;const JsonValue *root=Json_parse_file(arena,manifest,&error);
    char mh[65],ch[65],eh[65];
    const char *expected=root?Json_as_string(Json_object_get(root,"engine_sha256")):NULL;
    if(!root || !expected || sai_hash_file(exe,eh) || strcmp(eh,expected) ||
       sai_hash_file(manifest,mh) || sai_hash_file(config,ch) ||
       sa_config_load(arena,config,&cfg) || cfg.threads<1 || cfg.threads>64 || sai_sources(root,&run))goto done;
    char request[512];snprintf(request,sizeof request,"INVCLEAN01\n%s\n%s\n%s\n%s\n",ASM_STORE_CODE_VERSION,eh,mh,ch);
    VesSha256 h;char request_sha[65];VesSha256_init(&h);VesSha256_update(&h,request,strlen(request));VesSha256_hex(&h,request_sha);
    char identity[2048],geometry[2048],index[2048],result[2048],empty[2048];
#define SAI_PATH(dst,name) if(snprintf(dst,sizeof dst,"%s/" name,out)>=(int)sizeof dst)goto done
    SAI_PATH(identity,"request.txt");SAI_PATH(geometry,"clean.asr");SAI_PATH(index,"clean.asri");
    SAI_PATH(result,"clean.json");SAI_PATH(empty,"empty.txt");
#undef SAI_PATH
    ves_ensure_parent_dir(identity);ves_mkdir(out);
    if(!sai_exists(identity) && (sai_exists(geometry) || sai_exists(index) || sai_exists(result) || sai_exists(empty)))goto done;
    if(sai_immutable_text(identity,request))goto done;
    int recovered=sai_exists(geometry) || sai_exists(empty);
    if(sai_exists(geometry)){
        if(sai_exists(empty))goto done;
        if(!sai_exists(index)){
            if(AsmStore_index_only(geometry,index,&run,NULL))goto done;
        }else{
            AsmStoreIndex *ix=AsmStore_open_index(arena,geometry,index);
            if(!ix || AsmStore_index_graph(ix,&run,NULL))goto done;
        }
    }else if(sai_exists(empty)){
        if(sai_exists(index) || sai_immutable_text(empty,request_sha))goto done;
    }else{
        if(sai_exists(index) || sai_exists(result))goto done;
        if(sa_stage_clean(&run,&cfg,out,0) || sai_sources_unchanged(root))goto done;
        char now_m[65],now_c[65];
        if(sai_hash_file(manifest,now_m) || sai_hash_file(config,now_c) || strcmp(now_m,mh) || strcmp(now_c,ch))goto done;
        run.cube_size=cfg.relate.cube_size;
        if(run.n_charts){if(AsmStore_write_run_indexed(geometry,index,&run,NULL,NULL))goto done;}
        else if(sai_immutable_text(empty,request_sha))goto done;
    }
    if(run.n_cubes!=Json_array_len(Json_object_get(root,"sources")))goto done;
    for(size_t i=0;i<run.n_cubes;i++){
        const JsonValue *row=Json_array_get(Json_object_get(root,"sources"),i);
        if(strcmp(run.pile[i].path,Json_as_string(Json_object_get(row,"path"))))goto done;
    }
    size_t vertices=0,faces=0;for(size_t c=0;c<run.n_charts;c++){vertices+=run.charts[c].nv;faces+=run.charts[c].nf;}
    char payload[65]="";
    if(run.n_charts){FILE *fp=fopen(geometry,"rb");if(!fp)goto done;
#ifdef _WIN32
        int okay=!_fseeki64(fp,-64,SEEK_END) && fread(payload,1,64,fp)==64;
#else
        int okay=!fseeko(fp,-64,SEEK_END) && fread(payload,1,64,fp)==64;
#endif
        fclose(fp);if(!okay)goto done;}
    char receipt[768];snprintf(receipt,sizeof receipt,
        "{\n \"schema\": \"inventory-clean-result-v1\",\n \"request_sha256\": \"%s\",\n"
        " \"artifact_sha256\": \"%s\",\n \"cubes\": %zu,\n \"charts\": %zu,\n \"vertices\": %zu,\n"
        " \"faces\": %zu,\n \"boundary_evidence_complete\": false\n}\n",
        request_sha,payload,run.n_cubes,run.n_charts,vertices,faces);
    if(sai_immutable_text(result,receipt))goto done;
    fprintf(stderr,"[inventory clean map] %zu cubes, %zu charts, %zu faces; %s; no ASC duplicate or atlas\n",
            run.n_cubes,run.n_charts,faces,recovered?"reused committed geometry":"committed indexed geometry");rc=0;
done:
    if(rc)fprintf(stderr,"[inventory clean map] failed: malformed/changed request or inputs, invalid committed artifact, or preparation/write failure\n");
    Arena_dispose(&arena);return rc;
}
