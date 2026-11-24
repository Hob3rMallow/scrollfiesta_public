/* Chart-local graph packets, stored once in a seekable pack. No mapper scans
 * the global correspondence/layer tables, and no source geometry is duplicated. */
typedef struct HbmStarEntry { uint64_t offset,bytes; char sha[64]; } HbmStarEntry;
typedef struct HbmStars { char path[2048]; size_t charts; HbmStarEntry *entry; } HbmStars;
typedef struct HbmStarHeader { uint64_t chart,charts,relations,corr; double cube_size,layer_d_global; } HbmStarHeader;

static int hbm_stars_write(const AsmRun *graph,const uint8_t *candidate,const char *dir,Arena_T arena)
{
    size_t nc=graph->n_charts,*first=NULL,*index=NULL;ahb_cut_index(graph,candidate,arena,&first,&index);
    HbmStarEntry *entry=ARENA_CALLOC(arena,nc,sizeof *entry);char path[2048],tmp[2048],digest[65];
    hbm_path(path,dir,"stars.pack");snprintf(tmp,sizeof tmp,"%s.tmp",path);HbmFile f={0};f.fp=fopen(tmp,"wb");if(!f.fp)return -1;
    setvbuf(f.fp,NULL,_IOFBF,ASM_STORE_IO_BUFFER);VesSha256_init(&f.sha);int okay=!hbm_put(&f,"AHBSTAR1",8);
    Arena_T scratch=Arena_new();
    for(size_t c=0;c<nc && okay;c++){
        if(!candidate[c])continue;Arena_free(scratch);
        size_t nr=first[c+1]-first[c],charts=1,nw=0,*global=ARENA_ALLOC(scratch,(nr+1)*sizeof *global);global[0]=c;
        AsmRelation *rel=ARENA_ALLOC(scratch,(nr?nr:1)*sizeof *rel);
        for(size_t j=0;j<nr;j++){
            AsmRelation r=graph->rels[index[first[c]+j]];int32_t ends[]={r.a,r.b};
            for(int side=0;side<2;side++){
                size_t k=0;while(k<charts && global[k]!=(size_t)ends[side])k++;
                if(k==charts)global[charts++]=(size_t)ends[side];if(side)r.b=(int32_t)k;else r.a=(int32_t)k;
            }
            if(nw>INT32_MAX || (size_t)r.corr_count>INT32_MAX-nw){okay=0;break;}
            r.corr_first=(int32_t)nw;nw+=(size_t)r.corr_count;rel[j]=r;
        }
        if(!okay)break;
        HbmStarHeader h={c,charts,nr,nw,graph->cube_size,graph->layer_d_global};
        entry[c].offset=f.written;f.record_active=1;VesSha256_init(&f.record);
        okay=!hbm_put(&f,&h,sizeof h) && !hbm_put(&f,global,charts*sizeof *global);
        for(size_t k=0;k<charts && okay;k++)okay=!hbm_put(&f,&graph->charts[global[k]].flags,sizeof(uint32_t));
        if(okay)okay=!hbm_put(&f,rel,nr*sizeof *rel);
        for(size_t j=0;j<nr && okay;j++){
            const AsmRelation *r=graph->rels+index[first[c]+j];
            if(r->corr_count)okay=!hbm_put(&f,graph->corr+r->corr_first,(size_t)r->corr_count*sizeof *graph->corr);
        }
        entry[c].bytes=f.written-entry[c].offset;VesSha256_hex(&f.record,digest);memcpy(entry[c].sha,digest,64);f.record_active=0;
    }
    Arena_dispose(&scratch);VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;
    if(hbm_commit_file(f.fp,okay,tmp,path))return -1;
    uint64_t header[]={HBM_VERSION,nc,f.written+64,sizeof(HbmStarEntry)};hbm_path(path,dir,"stars.idx");snprintf(tmp,sizeof tmp,"%s.tmp",path);
    memset(&f,0,sizeof f);f.fp=fopen(tmp,"wb");if(!f.fp)return -1;VesSha256_init(&f.sha);
    okay=!hbm_put(&f,"AHBSTIDX",8) && !hbm_put(&f,header,sizeof header) && !hbm_put(&f,digest,64) && !hbm_put(&f,entry,nc*sizeof *entry);
    VesSha256_hex(&f.sha,digest);if(okay && fwrite(digest,1,64,f.fp)!=64)okay=0;
    return hbm_commit_file(f.fp,okay,tmp,path);
}

static int hbm_stars_open(const char *dir,Arena_T arena,HbmStars *out)
{
    char path[2048],magic[8],stored[64],digest[65],pack[65];uint64_t h[4];HbmFile f;
    hbm_path(path,dir,"stars.idx");if(hbm_open_read(path,&f))return -1;int rc=-1;
    if(hbm_get(&f,magic,8) || memcmp(magic,"AHBSTIDX",8) || hbm_get(&f,h,sizeof h) ||
       h[0]!=HBM_VERSION || !h[1] || h[1]>INT32_MAX || h[2]<72 || h[3]!=sizeof(HbmStarEntry) ||
       hbm_get(&f,pack,64) || h[1]>f.remaining/sizeof(HbmStarEntry))goto done;
    out->charts=(size_t)h[1];out->entry=ARENA_ALLOC(arena,out->charts*sizeof *out->entry);
    if(hbm_get(&f,out->entry,out->charts*sizeof *out->entry) || f.remaining || fread(stored,1,64,f.fp)!=64 || fgetc(f.fp)!=EOF)goto done;
    VesSha256_hex(&f.sha,digest);if(memcmp(stored,digest,64))goto done;
    for(size_t c=0;c<out->charts;c++)if(out->entry[c].bytes && (out->entry[c].offset<8 ||
        out->entry[c].offset>h[2]-64 || out->entry[c].bytes>h[2]-64-out->entry[c].offset))goto done;
    hbm_path(out->path,dir,"stars.pack");HbmFile data;
    if(hbm_open_read(out->path,&data))goto done;
    int valid=data.remaining==h[2]-64;if(fclose(data.fp))valid=0;
    if(!valid || hbm_tail(out->path,digest) || memcmp(digest,pack,64))goto done;rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
}

static int hbm_stars_read(const HbmStars *stars,size_t c,Arena_T arena,AsmRun *local,size_t **global_out)
{
    if(c>=stars->charts || !stars->entry[c].bytes)return -1;
    const HbmStarEntry *entry=stars->entry+c;HbmFile f={0};f.fp=fopen(stars->path,"rb");if(!f.fp)return -1;int rc=-1;
#ifdef _WIN32
    if(entry->offset>INT64_MAX || _fseeki64(f.fp,(__int64)entry->offset,SEEK_SET))goto done;
#else
    if(entry->offset>INT64_MAX || fseeko(f.fp,(off_t)entry->offset,SEEK_SET))goto done;
#endif
    VesSha256_init(&f.sha);f.remaining=entry->bytes;HbmStarHeader h;
    if(hbm_get(&f,&h,sizeof h) || h.chart!=c || !h.charts || h.charts>stars->charts || h.relations>INT32_MAX ||
       h.corr>INT32_MAX || h.charts>f.remaining/(sizeof(size_t)+sizeof(uint32_t)))goto done;
    size_t *global=ARENA_ALLOC(arena,(size_t)h.charts*sizeof *global);
    local->arena=arena;local->cube_size=h.cube_size;local->layer_d_global=h.layer_d_global;local->continuity_ready=1;
    local->n_charts=local->cap_charts=(size_t)h.charts;local->n_rels=local->cap_rels=(size_t)h.relations;local->n_corr=local->cap_corr=(size_t)h.corr;
    local->charts=ARENA_CALLOC(arena,local->n_charts,sizeof *local->charts);
    if(hbm_get(&f,global,local->n_charts*sizeof *global) || global[0]!=c)goto done;
    for(size_t k=0;k<local->n_charts;k++){
        if(global[k]>=stars->charts || hbm_get(&f,&local->charts[k].flags,sizeof(uint32_t)))goto done;
        local->charts[k].id=(int32_t)k;local->charts[k].parent=-1;
    }
    if(local->n_rels>f.remaining/sizeof *local->rels)goto done;
    local->rels=ARENA_ALLOC(arena,(local->n_rels?local->n_rels:1)*sizeof *local->rels);
    if(hbm_get(&f,local->rels,local->n_rels*sizeof *local->rels) || local->n_corr>f.remaining/sizeof *local->corr)goto done;
    local->corr=ARENA_ALLOC(arena,(local->n_corr?local->n_corr:1)*sizeof *local->corr);
    if(hbm_get(&f,local->corr,local->n_corr*sizeof *local->corr) || f.remaining)goto done;
    char digest[65];VesSha256_hex(&f.sha,digest);if(memcmp(digest,entry->sha,64))goto done;
    for(size_t i=0;i<local->n_rels;i++){
        const AsmRelation *r=local->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=local->n_charts || (size_t)r->b>=local->n_charts || r->corr_first<0 || r->corr_count<0 ||
           (size_t)r->corr_first>local->n_corr || (size_t)r->corr_count>local->n_corr-(size_t)r->corr_first)goto done;
    }
    *global_out=global;rc=0;
done:
    if(fclose(f.fp))rc=-1;return rc;
}

static int hbm_star_geometry(const AsmStoreIndex *source,const size_t *global,size_t begin,size_t end,AsmRun *local)
{
    for(size_t k=begin;k<end;k++){
        uint32_t flags=local->charts[k].flags;
        if(AsmStore_index_chart(source,global[k],local->arena,local->charts+k))return -1;
        AsmChart *ch=local->charts+k;ch->id=(int32_t)k;ch->flags=flags;ahb_unregister(ch);ch->pose_x=ch->pose_y=ch->pose_theta=0;
    }
    return 0;
}
