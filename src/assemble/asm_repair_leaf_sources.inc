/* An immutable leaf geometry directory. Unchanged charts refer directly to
 * the original indexed inventory. Opened and split charts refer to their own
 * small checked files. Certified UVs of ordinary leaves remain in map results.
 * A global ASR stores only graph/tree metadata; its hierarchy dependency is
 * the checksum of this directory, so missing or substituted references fail. */
typedef struct HblRef {
    uint64_t kind,owner,chart,map_uv; /* kind: 0 original, 1 cut, 2 split pack */
    char geometry[65],index[65],leaf[65];
} HblRef;
typedef struct HblHeader {
    uint64_t version,ref_size,charts,source_charts;
    char input_key[65],source_sha[65],index_sha[65];
    char source[2048],source_index[2048],maps[2048],splits[2048];
} HblHeader;
typedef struct HblSources {HblHeader h;HblRef *ref;const AsmStoreIndex *source;} HblSources;

#ifndef _WIN32
/* aarch64/POSIX portability: _fullpath() makes an absolute path whether or not it exists; realpath() needs it to
   exist (hbp_partition canonicalises its output directory before creating it, so the leaf partition failed on Linux).
   An existing path resolves exactly as before (realpath); a missing one = its parent's absolute path + its last
   component. */
static int hbl_posix_fullpath(const char *path,char *out,size_t size)
{
    char *a=realpath(path,NULL);
    if(a){int rc=snprintf(out,size,"%s",a)>=(int)size?-1:0;free(a);return rc;}
    char tmp[4096],parent[4096],pabs[4096];size_t n=strlen(path);
    if(!n || n>=sizeof tmp)return -1;
    memcpy(tmp,path,n+1);while(n>1 && tmp[n-1]=='/')tmp[--n]=0;
    char *slash=strrchr(tmp,'/');const char *leaf;
    if(slash){leaf=slash+1;if(slash==tmp)strcpy(parent,"/");else{*slash=0;strcpy(parent,tmp);}}
    else{leaf=tmp;strcpy(parent,".");}
    if(!*leaf || !strcmp(leaf,".") || !strcmp(leaf,".."))return -1;
    if(hbl_posix_fullpath(parent,pabs,sizeof pabs))return -1;
    return snprintf(out,size,"%s%s%s",pabs,strcmp(pabs,"/")?"/":"",leaf)>=(int)size?-1:0;
}
#endif
static int hbl_absolute(const char *path,char out[2048])
{
#ifdef _WIN32
    if(!_fullpath(out,path,2048))return -1;
    size_t n=strlen(out);while(n>3 && (out[n-1]=='/' || out[n-1]=='\\'))out[--n]=0;
    return 0;
#else
    return hbl_posix_fullpath(path,out,2048);
#endif
}

static int hbl_same_path(const char *a,const char *b)
{
#ifdef _WIN32
    return !_stricmp(a,b);
#else
    return !strcmp(a,b);
#endif
}

static int hbl_geometry_path(const HblSources *s,const HblRef *r,char path[2048],char index[2048])
{
    if(!r->kind){strcpy(path,s->h.source);strcpy(index,s->h.source_index);return 0;}
    const char *base=r->kind==1?s->h.maps:s->h.splits;
    if(snprintf(path,2048,"%s/%s/%09llu.%s.asr",base,r->kind==1?"leaves":"geometry",
        (unsigned long long)r->owner,r->kind==1?"cut":"split")>=2048 || snprintf(index,2048,"%s.asri",path)>=2048)return -1;
    return 0;
}

static int hbl_leaf_path(const HblSources *s,size_t c,char path[2048])
{return snprintf(path,2048,"%s/leaves/%09zu.leaf",s->h.maps,c)>=2048?-1:0;}

static int hbl_sources_write(const char *dir,const HblSources *s,char digest[65])
{
    char path[2048],tmp[2048];hbm_path(path,dir,"leaf.sources");
    if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
    HbmFile f={0};f.fp=fopen(tmp,"wb");if(!f.fp)return -1;VesSha256_init(&f.sha);
    int okay=!hbm_put(&f,"AHBSRC01",8) && !hbm_put(&f,&s->h,sizeof s->h) &&
        !hbm_put(&f,s->ref,(size_t)s->h.charts*sizeof *s->ref);
    VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;
    return hbm_commit_file(f.fp,okay,tmp,path);
}

static int hbl_sources_read(const char *dir,const AsmRun *run,const HbrBase *base,Arena_T arena,HblSources *out)
{
    char path[2048],magic[8],digest[65],actual[65];hbm_path(path,dir,"leaf.sources");
    HbmFile f;if(hbm_open_read(path,&f))return -1;int rc=-1;HblSources s={0};HblHeader *h=&s.h;
    if(hbm_get(&f,magic,8) || memcmp(magic,"AHBSRC01",8) || hbm_get(&f,h,sizeof *h) ||
        (h->version!=1 && h->version!=2) || h->ref_size!=sizeof(HblRef) || h->charts!=run->n_charts || !h->source_charts ||
        (h->version==1 && h->source_charts>h->charts) || h->source_charts>INT32_MAX || h->charts>f.remaining/sizeof(HblRef) ||
        !memchr(h->input_key,0,65) || !memchr(h->source_sha,0,65) || !memchr(h->index_sha,0,65) ||
        !memchr(h->source,0,sizeof h->source) || !memchr(h->source_index,0,sizeof h->source_index) ||
        !memchr(h->maps,0,sizeof h->maps) || !memchr(h->splits,0,sizeof h->splits))goto done;
    s.ref=ARENA_ALLOC(arena,(size_t)h->charts*sizeof *s.ref);
    if(hbm_get(&f,s.ref,(size_t)h->charts*sizeof *s.ref) || hbm_verified_end(&f,digest) || memcmp(digest,base->h.dependency,65))goto done;
    for(size_t c=0;c<run->n_charts;c++){
        const HblRef *r=s.ref+c;
        if(r->kind>2 || r->owner>=h->source_charts || r->map_uv>1 ||
            (r->kind==0 && (r->chart!=r->owner || (h->version==1 && c!=r->owner))) ||
            (r->kind==1 && (r->chart || (h->version==1 && c!=r->owner))) ||
            (r->kind==2 && r->map_uv) || (r->map_uv && !base->chart[c].has_placed) ||
            !memchr(r->geometry,0,65) || !memchr(r->index,0,65) || !memchr(r->leaf,0,65))goto done;
    }
    if(hbm_tail(h->source,actual) || memcmp(actual,h->source_sha,65) || hbm_tail(h->source_index,actual) ||
        memcmp(actual,h->index_sha,65) || !(s.source=AsmStore_open_index(arena,h->source,h->source_index)))goto done;
    *out=s;rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
}

static int hbl_read_arrays(void *context,size_t c,Arena_T arena,AsmChart *out,int placement)
{
    const HblSources *s=context;if(c>=s->h.charts)return -1;const HblRef *r=s->ref+c;
    const AsmStoreIndex *index=s->source;char path[2048],idx[2048],actual[65];
    if(r->kind){
        if(hbl_geometry_path(s,r,path,idx) || hbm_tail(path,actual) || memcmp(actual,r->geometry,65) ||
            hbm_tail(idx,actual) || memcmp(actual,r->index,65) || !(index=AsmStore_open_index(arena,path,idx)))return -1;
    }
    if(AsmStore_index_chart(index,(size_t)r->chart,arena,out))return -1;
    if(placement && r->map_uv){
        HbmLeaf h;AhbSplit split;double *uv=NULL;
        if(hbl_leaf_path(s,(size_t)r->owner,path) || hbm_leaf_read_digest(path,s->h.input_key,(size_t)r->owner,arena,&h,&uv,&split,actual) ||
            memcmp(actual,r->leaf,65) || !h.kept || h.nv!=out->nv || h.nf!=out->nf || !uv)return -1;
        out->placed_uv=uv;
    }
    return 0;
}

static int hbl_read_chart(void *context,size_t c,Arena_T arena,AsmChart *out)
{return hbl_read_arrays(context,c,arena,out,1);}
static int hbl_read_geometry(void *context,size_t c,Arena_T arena,AsmChart *out)
{return hbl_read_arrays(context,c,arena,out,0);}
