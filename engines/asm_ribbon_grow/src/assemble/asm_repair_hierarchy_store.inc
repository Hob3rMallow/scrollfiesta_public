/* The ASR v2 checksum covers this opaque hierarchy payload together with its
 * exact source and working chart maps. An additional dependency key rejects
 * a hierarchy retained by another tool after it changes those maps.
 * Layout: header, nodes, owner[], next[], refused pairs. Every record is
 * built from 8-byte members, so the bytes are a function of the state. */
typedef struct AhbHeader {
    uint64_t magic,version,node_size,refusal_size,charts,relations,nodes,leaves;
    uint64_t merges,attempts,ejected,refusals;
    double leaf_area,merged_area;
    char dependency[72];
} AhbHeader;

static const uint64_t ahb_magic=UINT64_C(0x3242545245494841);            /* "AHIERTB2" */
static const uint64_t ahb_superseded_magic=UINT64_C(0x3142545245494841); /* "AHIERTB1": pending-trial format */
#define AHB_STORE_VERSION 5u /* 3: input MIRROR bits follow the refusals; 4: then incumbent bits; 5: refusals record budget limits */
#define AHB_STORE_CONNECTED_VERSION 6u /* connected-piece policy; trailing double pins the connection metric */

static void ahb_dependency_chart(VesSha256 *hash,size_t c,const AsmChart *ch)
{
        uint64_t state[]={c,ch->nv,ch->nf,ch->flags,(uint64_t)(uint32_t)ch->parent,(uint64_t)AsmChart_registered(ch)};
        VesSha256_update(hash,state,sizeof state);
        if(ch->xyz)VesSha256_update(hash,ch->xyz,3*ch->nv*sizeof(float));
        if(ch->faces)VesSha256_update(hash,ch->faces,3*ch->nf*sizeof(int32_t));
        if(ch->boundary)VesSha256_update(hash,ch->boundary,ch->nv);
        if(ch->uv)VesSha256_update(hash,ch->uv,2*ch->nv*sizeof(float));
        if(AsmChart_registered(ch)){
            if(ch->placed_uv)VesSha256_update(hash,ch->placed_uv,2*ch->nv*sizeof(double));
            else for(size_t v=0;v<ch->nv;v++){double p[2];AsmChart_point(ch,v,p);VesSha256_update(hash,p,sizeof p);}
        }
}

static void ahb_dependency(const AsmRun *run,char key[65])
{
    VesSha256 hash;VesSha256_init(&hash);
    for(size_t c=0;c<run->n_charts;c++)ahb_dependency_chart(&hash,c,run->charts+c);
    VesSha256_update(&hash,run->rels,run->n_rels*sizeof *run->rels);
    VesSha256_update(&hash,run->corr,run->n_corr*sizeof *run->corr);VesSha256_hex(&hash,key);
}

static int ahb_save_key(AhbState *s,const char *verified_key)
{
    if(s->geometry_reader && !verified_key)return -1;
    if(s->preserve_roots && s->join_marked && verified_key)return -1;
    ahb_lazy_flush(s);
    /* A durable recovery checkpoint contains accepted obligations only.
     * Unaccepted join proposals revert to their original optional status;
     * resuming can propose them again without mistaking them for old seams. */
    if(s->preserve_roots && s->join_marked){
        ahb_release_join_proposals(s,s->run);
        ahb_index(s);
    }
    AhbHeader header;memset(&header,0,sizeof header);
    header.magic=ahb_magic;header.version=AHB_STORE_VERSION;header.node_size=sizeof(AhbNode);header.refusal_size=sizeof(AhbRefusal);
    if(s->preserve_roots)header.version=AHB_STORE_CONNECTED_VERSION;
    header.charts=s->run->n_charts;header.relations=s->run->n_rels;header.nodes=s->nodes;header.leaves=s->leaves;
    header.merges=s->merges;header.attempts=s->attempts;header.ejected=s->ejected;header.refusals=s->refusals;
    header.leaf_area=s->leaf_area;header.merged_area=s->merged_area;
    size_t bytes=sizeof header;
    if(!apr_bytes_add(&bytes,s->nodes,sizeof(AhbNode)) || !apr_bytes_add(&bytes,s->run->n_charts,2*sizeof(size_t)) ||
       !apr_bytes_add(&bytes,s->refusals,sizeof(AhbRefusal)) || !apr_bytes_add(&bytes,s->run->n_charts,2))return -1;
    if(s->preserve_roots && !apr_bytes_add(&bytes,1,sizeof(double)))return -1;
    char key[65];if(verified_key)memcpy(key,verified_key,sizeof key);else ahb_dependency(s->run,key);
    memcpy(header.dependency,key,sizeof key);
    uint8_t *blob=ARENA_ALLOC(s->run->arena,bytes),*at=blob;
    memcpy(at,&header,sizeof header);at+=sizeof header;
    memcpy(at,s->node,s->nodes*sizeof(AhbNode));at+=s->nodes*sizeof(AhbNode);
    memcpy(at,s->owner,s->run->n_charts*sizeof(size_t));at+=s->run->n_charts*sizeof(size_t);
    memcpy(at,s->next,s->run->n_charts*sizeof(size_t));at+=s->run->n_charts*sizeof(size_t);
    if(s->refusals){memcpy(at,s->refusal,s->refusals*sizeof(AhbRefusal));at+=s->refusals*sizeof(AhbRefusal);}
    memcpy(at,s->input_mirror,s->run->n_charts);at+=s->run->n_charts;
    memcpy(at,s->incumbent,s->run->n_charts);at+=s->run->n_charts;
    if(s->preserve_roots){memcpy(at,&s->connection_metric_ratio,sizeof(double));at+=sizeof(double);}
    if((size_t)(at-blob)!=bytes)return -1;
    s->run->repair_resume=blob;s->run->repair_resume_size=bytes;return 0;
}
static int ahb_save(AhbState *s){return ahb_save_key(s,NULL);}

/* 0 = no hierarchy; 1 = a verified continuation; -1 = stale, corrupt or superseded. */
static int ahb_load_key(AhbState *s,const char *verified_key)
{
    AsmRun *run=s->run;uint64_t magic=0;size_t nc=run->n_charts;
    if(run->repair_resume_size<sizeof magic)return 0;
    memcpy(&magic,run->repair_resume,sizeof magic);
    if(magic==ahb_superseded_magic){
        fprintf(stderr,"[bottom up] checkpoint uses the superseded pending-trial hierarchy; start from its proposal or inventory\n");
        return -1;
    }
    if(magic!=ahb_magic)return 0;
    if(run->repair_resume_size<sizeof(AhbHeader))return -1;
    AhbHeader header;memcpy(&header,run->repair_resume,sizeof header);
    int connected=header.version==AHB_STORE_CONNECTED_VERSION;
    if((header.version!=AHB_STORE_VERSION && !connected) || header.node_size!=sizeof(AhbNode) || header.refusal_size!=sizeof(AhbRefusal) ||
       header.charts!=nc || header.relations!=run->n_rels || header.nodes<nc || header.nodes>(uint64_t)INT32_MAX ||
       header.leaves>nc || !memchr(header.dependency,0,sizeof header.dependency))return -1;
    char key[65];if(verified_key)memcpy(key,verified_key,sizeof key);else ahb_dependency(run,key);
    if(strcmp(key,header.dependency))return -1;
    size_t bytes=sizeof header;
    if(connected && !apr_bytes_add(&bytes,1,sizeof(double)))return -1;
    if(!apr_bytes_add(&bytes,(size_t)header.nodes,sizeof(AhbNode)) || !apr_bytes_add(&bytes,nc,2*sizeof(size_t)) ||
       header.refusals>(uint64_t)SIZE_MAX/sizeof(AhbRefusal) || !apr_bytes_add(&bytes,(size_t)header.refusals,sizeof(AhbRefusal)) ||
       !apr_bytes_add(&bytes,nc,2) ||
       bytes!=run->repair_resume_size)return -1;
    const uint8_t *at=run->repair_resume+sizeof header;
    if(ahb_reserve(s,(size_t)header.nodes))return -1;
    s->nodes=(size_t)header.nodes;s->leaves=(size_t)header.leaves;s->merges=(size_t)header.merges;
    s->attempts=(size_t)header.attempts;s->ejected=(size_t)header.ejected;s->first_attempt=s->attempts+1;
    s->leaf_area=header.leaf_area;s->merged_area=header.merged_area;
    memcpy(s->node,at,s->nodes*sizeof(AhbNode));at+=s->nodes*sizeof(AhbNode);
    memcpy(s->owner,at,nc*sizeof(size_t));at+=nc*sizeof(size_t);
    memcpy(s->next,at,nc*sizeof(size_t));at+=nc*sizeof(size_t);
    uint8_t *seen=ARENA_CALLOC(s->arena,nc,1);size_t roots=0,owned=0;
    for(size_t n=0;n<s->nodes;n++){
        const AhbNode *node=s->node+n;
        if(node->kind>AHB_EJECTED || (n<nc)!=(node->kind==AHB_LEAF) ||
           (node->parent!=SIZE_MAX && (node->parent<=n || node->parent>=s->nodes)))return -1;
        if(n>=nc && (node->child[0]>=n || node->child[1]>=n || node->child[0]>=node->child[1]))return -1;
        if(!node->charts)continue;
        if(node->charts>nc || node->head>=nc || node->tail>=nc)return -1;
        if(!ahb_active(s,n))continue;
        roots++;size_t c=node->head;
        for(size_t k=0;k<node->charts;k++){
            if(c>=nc || seen[c] || s->owner[c]!=n || !ahb_registered(s,c) || !ahb_placed(s,c))return -1;
            seen[c]=1;owned++;
            if(k+1==node->charts){if(c!=node->tail || s->next[c]!=SIZE_MAX)return -1;}
            else c=s->next[c];
        }
    }
    for(size_t c=0;c<nc;c++)if((seen[c]!=0)!=ahb_registered(s,c) || (!seen[c] && s->owner[c]!=SIZE_MAX))return -1;
    if(owned>s->leaves)return -1;
    s->roots=roots;
    for(uint64_t i=0;i<header.refusals;i++){
        AhbRefusal saved;memcpy(&saved,at,sizeof saved);at+=sizeof saved;
        if(saved.a>=saved.b || saved.b>=s->nodes || saved.terminal>1 || saved.attempt>header.attempts ||
           !memchr(saved.reason,0,sizeof saved.reason) || ahb_refusal(s,(size_t)saved.a,(size_t)saved.b))return -1;
        AhbRefusal *r=ahb_refusal_add(s,(size_t)saved.a,(size_t)saved.b);*r=saved;
    }
    memcpy(s->input_mirror,at,nc);at+=nc;memcpy(s->incumbent,at,nc);at+=nc;
    for(size_t c=0;c<nc;c++)if(s->input_mirror[c]>1 || s->incumbent[c]>1)return -1;
    if(connected){
        double ratio=0;memcpy(&ratio,at,sizeof ratio);at+=sizeof ratio;
        if(ratio!=0 && ratio!=ASM_CONNECTION_METRIC_RATIO)return -1;
        s->preserve_roots=1;s->connection_metric_ratio=ratio;
    }else if(s->preserve_roots){
        fprintf(stderr,"[bottom up] connected recovery requires a certified proposal or a connected-recovery checkpoint\n");return -1;
    }
    if(!s->geometry_reader)for(size_t c=0;c<nc;c++)if(s->owner[c]!=SIZE_MAX)ahb_chart_box(s,c);
    return at==run->repair_resume+run->repair_resume_size?1:-1;
}
static int ahb_load(AhbState *s){return ahb_load_key(s,NULL);}
