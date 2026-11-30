/* Poisoned native padding must not change a checkpoint, graph index or any
 * field bit. Legacy files retain their original verified checksum on read. */
static void asr_test_layer_masks(unsigned char *pair,unsigned char *hit)
{
    memset(pair,0,sizeof(AsmLayerPair));memset(hit,0,sizeof(AsmLayerHit));
#define ASR_MARK(type,mask,name) memset(mask+offsetof(type,name),1,sizeof(((type *)0)->name))
    ASR_MARK(AsmLayerPair,pair,a);ASR_MARK(AsmLayerPair,pair,b);ASR_MARK(AsmLayerPair,pair,count);
    ASR_MARK(AsmLayerPair,pair,side);ASR_MARK(AsmLayerPair,pair,d_median);
    ASR_MARK(AsmLayerPair,pair,hit_first);ASR_MARK(AsmLayerPair,pair,hit_count);
    ASR_MARK(AsmLayerPair,pair,k);ASR_MARK(AsmLayerPair,pair,nsign);
    ASR_MARK(AsmLayerHit,hit,a);ASR_MARK(AsmLayerHit,hit,va);ASR_MARK(AsmLayerHit,hit,b);ASR_MARK(AsmLayerHit,hit,fb);
    ASR_MARK(AsmLayerHit,hit,l0);ASR_MARK(AsmLayerHit,hit,l1);ASR_MARK(AsmLayerHit,hit,dist);
    ASR_MARK(AsmLayerHit,hit,side);ASR_MARK(AsmLayerHit,hit,order);ASR_MARK(AsmLayerHit,hit,nsign);
#undef ASR_MARK
}
static int asr_test_file_bytes(const char *path,unsigned char *bytes,size_t n,int write)
{
    FILE *fp=fopen(path,write?"wb":"rb");if(!fp)return -1;
    int okay=write?fwrite(bytes,1,n,fp)==n:fread(bytes,1,n,fp)==n && fgetc(fp)==EOF;
    if(fclose(fp))okay=0;return okay?0:-1;
}
static int asr_test_files_equal(const char *a,const char *b)
{
    FILE *fa=fopen(a,"rb"),*fb=fopen(b,"rb");int okay=fa && fb;
    if(okay)for(;;){unsigned char x[4096],y[4096];size_t nx=fread(x,1,sizeof x,fa),ny=fread(y,1,sizeof y,fb);
        if(nx!=ny || memcmp(x,y,nx)){okay=0;break;}
        if(nx<sizeof x){if(ferror(fa) || ferror(fb))okay=0;break;}
    }
    if(fa && fclose(fa))okay=0;if(fb && fclose(fb))okay=0;return okay;
}
static int asr_layer_padding_selftest(const char *dir,Arena_T arena)
{
    enum{N=257};int okay=1;unsigned char pm[sizeof(AsmLayerPair)],hm[sizeof(AsmLayerHit)];
    asr_test_layer_masks(pm,hm);
    AsmLayerPair pairs[N];AsmLayerHit hits[N];
    unsigned char expected_pairs[sizeof pairs],expected_hits[sizeof hits];
    for(size_t i=0;i<sizeof pairs;i++)((unsigned char *)pairs)[i]=(unsigned char)(37*i+19);
    for(size_t i=0;i<sizeof hits;i++)((unsigned char *)hits)[i]=(unsigned char)(61*i+43);
    for(int i=0;i<N;i++){
        pairs[i].a=pairs[i].b=0;pairs[i].count=i+1;pairs[i].hit_first=i;pairs[i].hit_count=1;
        pairs[i].side=i%2?-1:1;pairs[i].k=(int8_t)(1+i%3);pairs[i].nsign=(int8_t)(i%3-1);
        hits[i].a=hits[i].b=0;hits[i].va=i;hits[i].fb=i+2;
        hits[i].side=pairs[i].side;hits[i].order=pairs[i].k;hits[i].nsign=pairs[i].nsign;
    }
    /* Explicit non-arithmetic bit patterns: preserve signed zero and NaN payloads. */
    {uint64_t dz=UINT64_C(0x8000000000000000),dn=UINT64_C(0x7ff8000000001234);
        uint32_t fz=UINT32_C(0x80000000),fn=UINT32_C(0x7fc01234);
        memcpy(&pairs[0].d_median,&dz,sizeof dz);memcpy(&pairs[1].d_median,&dn,sizeof dn);
        memcpy(&hits[0].l0,&fz,sizeof fz);memcpy(&hits[1].dist,&fn,sizeof fn);}
    memcpy(expected_pairs,pairs,sizeof pairs);memcpy(expected_hits,hits,sizeof hits);
    for(size_t i=0;i<sizeof pairs;i++)if(!pm[i%sizeof *pairs])expected_pairs[i]=0;
    for(size_t i=0;i<sizeof hits;i++)if(!hm[i%sizeof *hits])expected_hits[i]=0;
    AsmChart chart={0};AsmRun run={0};run.arena=arena;run.charts=&chart;run.n_charts=1;run.cube_size=256;
    run.layers=pairs;run.n_layers=N;run.layer_hits=hits;run.n_layer_hits=N;
    char path[2][1200],index[2][1200],legacy[1200],legacy_index[1200];
    for(int k=0;k<2;k++){snprintf(path[k],sizeof path[k],"%s/padding%d.asr",dir,k);snprintf(index[k],sizeof index[k],"%s/padding%d.asi",dir,k);}
    snprintf(legacy,sizeof legacy,"%s/padding_legacy.asr",dir);snprintf(legacy_index,sizeof legacy_index,"%s/padding_legacy.asi",dir);
    for(int k=0;k<2;k++){
        unsigned char poison=k?0x55:0xaa;
        for(size_t i=0;i<sizeof pairs;i++)if(!pm[i%sizeof *pairs])((unsigned char *)pairs)[i]=poison;
        for(size_t i=0;i<sizeof hits;i++)if(!hm[i%sizeof *hits])((unsigned char *)hits)[i]=poison;
        if(AsmStore_write_run_indexed(path[k],index[k],&run,NULL,NULL))okay=0;
        /* Writing may not alter its source records. */
        for(size_t i=0;i<sizeof pairs;i++)if(((unsigned char *)pairs)[i]!=(pm[i%sizeof *pairs]?expected_pairs[i]:poison))okay=0;
        for(size_t i=0;i<sizeof hits;i++)if(((unsigned char *)hits)[i]!=(hm[i%sizeof *hits]?expected_hits[i]:poison))okay=0;
    }
    okay=asr_test_files_equal(path[0],path[1]) && asr_test_files_equal(index[0],index[1]) && okay;
    const size_t start=8+6*sizeof(uint64_t)+7*sizeof(uint64_t)+2*sizeof(double)+sizeof(int32_t)+sizeof(AsmChart)+sizeof(uint32_t);
    size_t size=start+sizeof pairs+sizeof hits+64;
    unsigned char *bytes=ARENA_ALLOC(arena,size);if(asr_test_file_bytes(path[0],bytes,size,0))okay=0;
    else{
        if(memcmp(bytes+start,expected_pairs,sizeof pairs) || memcmp(bytes+start+sizeof pairs,expected_hits,sizeof hits))okay=0;
        /* Make a genuine legacy file with nonzero padding and a valid original
         * digest; the reader must hash those bytes before cleaning memory. */
        for(size_t i=0;i<sizeof pairs;i++)if(!pm[i%sizeof *pairs])bytes[start+i]=0xab;
        for(size_t i=0;i<sizeof hits;i++)if(!hm[i%sizeof *hits])bytes[start+sizeof pairs+i]=0xcd;
        VesSha256 hash;char digest[65];VesSha256_init(&hash);VesSha256_update(&hash,bytes,size-64);VesSha256_hex(&hash,digest);
        memcpy(bytes+size-64,digest,64);if(asr_test_file_bytes(legacy,bytes,size,1))okay=0;
        for(int mode=0;mode<4;mode++){
            AsmRun copy={0};copy.arena=arena;int rc;
            if(mode==0)rc=AsmStore_read_run(legacy,&copy);
            else if(mode==1)rc=AsmStore_read_run_graph(legacy,&copy,NULL);
            else if(mode==2)rc=AsmStore_read_run_subset(legacy,&copy,NULL);
            else rc=AsmStore_read_and_index(legacy,legacy_index,&copy);
            if(rc || copy.n_layers!=N || copy.n_layer_hits!=N ||
               memcmp(copy.layers,expected_pairs,sizeof pairs) || memcmp(copy.layer_hits,expected_hits,sizeof hits))okay=0;
            if(!rc && mode==0 && (AsmStore_write_run(path[1],&copy) || !asr_test_files_equal(path[0],path[1])))okay=0;
        }
        AsmStoreIndex *idx=AsmStore_open_index(arena,legacy,legacy_index);AsmRun graph={0};graph.arena=arena;
        if(!idx || AsmStore_index_graph(idx,&graph,NULL) || memcmp(graph.layers,expected_pairs,sizeof pairs) ||
            memcmp(graph.layer_hits,expected_hits,sizeof hits))okay=0;
        /* A padding-only mutation without a matching checksum is still corrupt. */
        for(size_t i=0;i<sizeof *pairs;i++)if(!pm[i]){bytes[start+i]^=1;break;}
        if(asr_test_file_bytes(legacy,bytes,size,1))okay=0;
        AsmRun rejected={0};rejected.arena=arena;if(!AsmStore_read_run(legacy,&rejected) || rejected.n_charts)okay=0;
    }
    for(int k=0;k<2;k++){remove(path[k]);remove(index[k]);}remove(legacy);remove(legacy_index);
    fprintf(stderr,"  assembly store canonical layer padding: 257 rows, field bits, indexed hashes, 4 legacy read modes, corrupt padding refused: %s\n",okay?"ok":"FAIL");
    return !okay;
}
