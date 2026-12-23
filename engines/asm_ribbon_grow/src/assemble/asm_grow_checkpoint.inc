/* Post-assembly phase checkpoints. The ASR owns the complete native geometry
 * and a checksummed, versioned continuation record. Keep the latest of each
 * phase; publish latest only after the snapshot is durable. */
enum { AGC_LOAD,AGC_GROWTH,AGC_JOIN,AGC_SOLID,AGC_BIRTHS,AGC_FINAL,AGC_PHASES };
static const char *const agc_names[]={"load","growth","join","solid","births","final"};
static const char *const agc_logs[]={"grow_joins.csv","solid_holes.csv","solid_groups.csv",
                                    "solid_fibre.csv","solid_cones.csv","grow_rims.csv"};
enum { AGC_LOGS=6 };
typedef struct AgcHeader {
    char magic[8],identity[65];size_t abi[12],bytes;
    int phase,round,loop,final_fill,have_tgt,target_present,fibre;
    AnpStats packed;char reason[128],fibre_state[32];AsmFibreStats fst;
    size_t wrap_keyed,dropped_faces;double dropped_area,width,height;
    size_t n_source,n_pieces,n_surf,rounds,n_groups,kept,n_fronts,n_memo,n_records;
    double shown,elapsed,round_elapsed;
    AlfStats st,sr;ApgStats gst,gr;AgjStats js,jr;AgjSolidStats solid;
    size_t round_grown[ASM_GROWJOIN_ROUNDS+1],round_joins[ASM_GROWJOIN_ROUNDS+1],round_fronts[ASM_GROWJOIN_ROUNDS+1];
    double round_seconds[ASM_GROWJOIN_ROUNDS+1];int64_t logs[AGC_LOGS];
} AgcHeader;
typedef struct AgcState {
    AgcHeader h;int32_t *piece_of,*owner_map;size_t *group,*root_chart;
    AgjMotion *motion;AgjPackRow *rows;uint32_t *gver;AgjSurface *surf;
    AgjMemo memo;ApgFronts fronts;AlfOut *mems;uint8_t *incomplete;AgtState *target;
    const uint8_t *rims; /* the last-round rim ledger, backed by the ASR arena on restore */
} AgcState;
typedef struct AgcIo { uint8_t *data;size_t at,bytes;int mode,bad; } AgcIo;
/* mode 0 sizes, 1 writes, 2 reads. Multiplication is checked before touching data. */
static void agc_bytes(AgcIo *io,void *data,size_t n,size_t stride)
{
    if(io->bad)return;
    if(stride && n>SIZE_MAX/stride){io->bad=1;return;}
    size_t bytes=n*stride;
    if(bytes>SIZE_MAX-io->at || (io->mode && bytes>io->bytes-io->at)){io->bad=1;return;}
    if(bytes && io->mode){
        if(!data){io->bad=1;return;}
        if(io->mode==2)memcpy(data,io->data+io->at,bytes);else memcpy(io->data+io->at,data,bytes);
    }
    io->at+=bytes;
}
static void agc_array(AgcIo *io,void **data,size_t n,size_t stride)
{
    if(io->bad)return;
    if(stride && (n>SIZE_MAX/stride || (io->mode==2 && n*stride>io->bytes-io->at))){io->bad=1;return;}
    if(io->mode==2){*data=n?malloc(n*stride):NULL;if(n&&!*data){io->bad=1;return;}}
    agc_bytes(io,*data,n,stride);
}
static void agc_abi(AgcHeader *h)
{
    const size_t abi[]={sizeof(AgcHeader),sizeof(size_t),sizeof(AsmChart),sizeof(AgjMotion),sizeof(AgjPackRow),
        sizeof(AgjMemoRow),sizeof(ApgFront),sizeof(AlfPieceRec),sizeof(AgtState),sizeof(AgtSample),ASM_GROWJOIN_ROUNDS,1};
    memcpy(h->magic,"AGJCKP01",8);memcpy(h->abi,abi,sizeof abi);
}
static int agc_header(const AsmRun *run,AgcHeader *out)
{
    if(!run->repair_resume || run->repair_resume_size<sizeof *out)return -1;
    AgcHeader expected={0};agc_abi(&expected);memcpy(out,run->repair_resume,sizeof *out);
    if(memcmp(out->magic,expected.magic,8)||memcmp(out->abi,expected.abi,sizeof expected.abi)||
       out->bytes!=run->repair_resume_size || out->phase<0 || out->phase>=AGC_PHASES ||
       out->round<0 || out->round>ASM_GROWJOIN_ROUNDS+1 || out->identity[64])return -1;
    out->packed.reason=NULL;return 0;
}
static void agc_out(AgcIo *io,AlfOut *o)
{
    size_t counts[2]={o->nv,o->nf};agc_bytes(io,counts,2,sizeof(size_t));
    if(io->mode==2){memset(o,0,sizeof *o);o->nv=o->cap_v=counts[0];o->nf=o->cap_f=counts[1];}
    if(o->nv>INT32_MAX){io->bad=1;return;}
    agc_array(io,(void **)&o->xyz,o->nv,3*sizeof(float));agc_array(io,(void **)&o->uv,o->nv,2*sizeof(double));
    agc_array(io,(void **)&o->faces,o->nf,3*sizeof(int32_t));agc_array(io,(void **)&o->chart,o->nv,sizeof(int32_t));
    if(io->mode==2 && !io->bad)for(size_t t=0;t<3*o->nf;t++)if(o->faces[t]<0 || (size_t)o->faces[t]>=o->nv)io->bad=1;
}
static void agc_payload(AgcIo *io,AsmRun *run,AgcState *s)
{
    AgcHeader *h=&s->h;size_t nc=run->n_charts,np=h->n_pieces;
    if(!h->loop)return;
    if(h->n_source>nc || h->n_surf!=nc-h->n_source || np>INT32_MAX){io->bad=1;return;}
#define AGC_ARRAY(name,n) agc_array(io,(void **)&s->name,(n),sizeof *s->name)
    AGC_ARRAY(piece_of,nc);AGC_ARRAY(owner_map,nc);AGC_ARRAY(group,np);AGC_ARRAY(root_chart,np);
    AGC_ARRAY(motion,np);AGC_ARRAY(rows,h->n_source);AGC_ARRAY(gver,np);
    AGC_ARRAY(memo.row,h->n_memo);AGC_ARRAY(fronts.f,h->n_fronts);
    if(io->mode==2){s->memo.n=s->memo.cap=h->n_memo;s->fronts.n=s->fronts.cap=h->n_fronts;}
#undef AGC_ARRAY
    if(io->mode==2){s->surf=calloc(h->n_surf?h->n_surf:1,sizeof *s->surf);if(!s->surf)io->bad=1;}
    for(size_t k=0;k<h->n_surf&&!io->bad;k++){
        agc_bytes(io,&s->surf[k].kind,1,sizeof(int));
        agc_array(io,(void **)&s->surf[k].vown,run->charts[h->n_source+k].nv,sizeof(int32_t));
        if(s->surf[k].kind<1||s->surf[k].kind>3)io->bad=1;
    }
    if(io->mode==2){
        if(h->n_records>SIZE_MAX/sizeof(AlfPieceRec)){io->bad=1;return;}
        AlfPieceRec *records=realloc(alf_piece_recs,(h->n_records?h->n_records:1)*sizeof *records);
        if(!records){io->bad=1;return;}alf_piece_recs=records;alf_n_piece_recs=alf_cap_piece_recs=h->n_records;
    }
    agc_bytes(io,alf_piece_recs,h->n_records,sizeof(AlfPieceRec));
    if(h->phase==AGC_SOLID){
        if(io->mode==2){s->mems=calloc(np?np:1,sizeof *s->mems);if(!s->mems)io->bad=1;}
        agc_array(io,(void **)&s->incomplete,np,1);
        for(size_t p=0;p<np&&!io->bad;p++)agc_out(io,s->mems+p);
    }
    if(h->target_present){
        AgtState t=*s->target;const AgtTargetIn *in=t.in;
        t.in=NULL;t.piece_active=t.gactive=NULL;t.hook.rows.r=NULL;t.hook.absorbed=NULL;t.jn=NULL;
        t.fit_src=t.fit_dst=NULL;t.fit_keep=NULL;
        agc_bytes(io,&t,1,sizeof t);
        if(io->mode==2){*s->target=t;s->target->in=in;}
        AgtState *a=s->target;
        if(!in || (t.n_pieces&&t.n_pieces!=np)){io->bad=1;return;}
        agc_bytes(io,in->s,in->n,sizeof(AgtSample));
        agc_array(io,(void **)&a->piece_active,t.n_pieces,1);agc_array(io,(void **)&a->gactive,t.n_pieces,1);
        agc_array(io,(void **)&a->hook.rows.r,t.hook.rows.n,sizeof(AgtRow));
        agc_array(io,(void **)&a->hook.absorbed,t.hook.n_abs,3*sizeof(float));
        agc_array(io,(void **)&a->jn,t.n_jn,sizeof(AgtJoinNote));
        /* Refit scratch is recomputed, never part of a committed decision. */
        if(io->mode==2 && t.n_pieces){a->hook.rows.cap=t.hook.rows.n;a->hook.cap_abs=t.hook.n_abs;a->cap_jn=t.n_jn;
            a->fit_src=malloc(2*in->n*sizeof(double));a->fit_dst=malloc(2*in->n*sizeof(double));a->fit_keep=malloc(in->n);
            if(in->n&&(!a->fit_src||!a->fit_dst||!a->fit_keep))io->bad=1;}
    }
    if(io->mode==2&&!io->bad){
        for(size_t p=0;p<np;p++)if(s->group[p]>=np||s->root_chart[p]>=h->n_source)io->bad=1;
        for(size_t c=0;c<nc;c++)if(s->piece_of[c]<-1 || (s->piece_of[c]>=0&&(size_t)s->piece_of[c]>=np) ||
            s->owner_map[c]<-1 || (s->owner_map[c]>=0&&(size_t)s->owner_map[c]>=h->n_source))io->bad=1;
    }
}
static int agc_sync_file(FILE *fp)
{
    if(fflush(fp))return -1;
#ifdef _WIN32
    return _commit(_fileno(fp));
#else
    return fsync(fileno(fp));
#endif
}
static int agc_sync_dir(const char *path)
{
#ifdef _WIN32
    (void)path;return 0; /* MoveFileEx uses WRITE_THROUGH. */
#else
    int fd=open(path,O_RDONLY|O_DIRECTORY);if(fd<0)return -1;int rc=fsync(fd);if(close(fd))rc=-1;return rc;
#endif
}
static int agc_replace(const char *tmp,const char *path)
{
#ifdef _WIN32
    return MoveFileExA(tmp,path,MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)?0:-1;
#else
    return rename(tmp,path);
#endif
}
static int agc_log_sizes(const char *dir,AgcHeader *h)
{
    char path[2048];
    for(int k=0;k<AGC_LOGS;k++){
        snprintf(path,sizeof path,"%s/%s",dir,agc_logs[k]);FILE *f=fopen(path,"r+b");
        h->logs[k]=-1;if(!f){if(errno!=ENOENT)return -1;continue;}
        uint64_t n=0;int bad=agsp_file_size(f,&n)||agc_sync_file(f);if(fclose(f))bad=1;if(bad||n>INT64_MAX)return -1;h->logs[k]=(int64_t)n;
    }
    return 0;
}
static int agc_restore_logs(const char *dir,const AgcState *s)
{
    const AgcHeader *h=&s->h;char path[2048];
    for(int k=0;k<AGC_LOGS;k++){
        snprintf(path,sizeof path,"%s/%s",dir,agc_logs[k]);
        if(h->logs[k]<0){if(ves_unlink(path)&&errno!=ENOENT)return -1;continue;}
        /* Unlike the other ledgers, grow_rims is replaced each growth round.
         * Restore its contents, not merely its length after an interrupted overwrite. */
        if(k==AGC_LOGS-1){
            char tmp[2048];if(snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)return -1;
            FILE *f=fopen(tmp,"wb");if(!f)return -1;size_t n=(size_t)h->logs[k];
            int bad=n && fwrite(s->rims,1,n,f)!=n;
            if(agc_sync_file(f))bad=1;if(fclose(f))bad=1;
            if(bad||agc_replace(tmp,path)||agc_sync_dir(dir))return -1;continue;
        }
        FILE *f=fopen(path,"r+b");if(!f)return -1;uint64_t n=0;
        int bad=agsp_file_size(f,&n)||n<(uint64_t)h->logs[k];
#ifdef _WIN32
        if(!bad && _chsize_s(_fileno(f),(uint64_t)h->logs[k]))bad=1;
#else
        if(!bad && ftruncate(fileno(f),(off_t)h->logs[k]))bad=1;
#endif
        if(!bad && agc_sync_file(f))bad=1;if(fclose(f))bad=1;if(bad)return -1;
    }
    return 0;
}
static int agc_test_stop_phase=-1; /* native interrupted/resumed parity selftest only */
static int agc_test_stop_round=-1;
/* (gw4) which phases save (ASM_GJ_CHECKPOINT_EVERY_PHASE): the load, each round's births and the final pass always; growth,
 * joins and SOLID only with VESUVIUS_GJ_CHECKPOINTS=phases, the constant at 1, or a resume selftest stopping at a phase */
static int agc_every_phase=-1;
static int agc_phase_saved(int phase)
{
    if(phase==AGC_LOAD || phase==AGC_BIRTHS || phase==AGC_FINAL || agc_test_stop_phase>=0)return 1;
    if(agc_every_phase<0){
        const char *v=getenv("VESUVIUS_GJ_CHECKPOINTS");
        agc_every_phase=v&&!strcmp(v,"phases")?1:v&&!strcmp(v,"rounds")?0:ASM_GJ_CHECKPOINT_EVERY_PHASE?1:0;
        fprintf(stderr,"[checkpoint] saves: %s (VESUVIUS_GJ_CHECKPOINTS %s; phases saves after each round's growth, joins and SOLID too)\n",
                agc_every_phase?"every phase":"each round's end (births), the load and the final pass",v?v:"unset");
    }
    return agc_every_phase;
}
/* (2026-10-27, vesuvius-c-ae) FINISH: a <dir>/STOP whose first line is "FINISH <executable>" finishes a checkpointed run
 * in its own folder -- the user: an interim draft "for everything after round 1 without interrupting the work": a COPY
 * of a running grow-join's round-1 BIRTHS checkpoint is finished beside it. The identity is the writer's (<executable>
 * read under this run's executable label, agc_identity_engine's parent); a resume after a round's GROWTH drops that
 * round's join fronts (its joins are skipped); a resume after BIRTHS goes straight to the final fill. The STOP file then
 * makes the final fill-only pass and the exports follow, as a graceful STOP does. Any other STOP, or none, changes nothing. */
static char agc_finish_exe[2048];
static int agc_finish;
static size_t agc_finish_dropped;   /* the join front records a FINISH resume dropped (selftest) */
/* (2026-10-28, vesuvius-c-22; the user, via vesuvius-c-ae: decide after seeing a run's draft whether to run more rounds)
 * CONTINUE: with VESUVIUS_GROWJOIN_CONTINUE=1 a run whose last round ended with the final fill-only pass next -- a STOP
 * seen after its births, or the stall rule -- resumes from that round's BIRTHS checkpoint (checkpoints/births.asr, also
 * when latest names the final pass that followed it: agc_open) with final_fill cleared (alf_run_growjoin).  The rounds go
 * on to ASM_GROWJOIN_ROUNDS at most (or a stall, or a new STOP), then the final fill and the exports.  After a STOP that
 * is exactly the run the STOP interrupted: the ledgers return to the births checkpoint and the exports are rewritten.  Any
 * other checkpoint resumes as ever.  A STOP file present at the start is refused (it would end the continued run after
 * one round), and so is a births checkpoint of the last round. */
static int agc_continue;
static int agc_continue_requested(void)
{
    const char *v=getenv("VESUVIUS_GROWJOIN_CONTINUE");
    return v && !strcmp(v,"1");
}
/* 0: no STOP in <dir>; -1 (reported): one is there */
static int agc_continue_check_dir(const char *dir)
{
    char path[2048];if(snprintf(path,sizeof path,"%s/STOP",dir)>=(int)sizeof path)return -1;
    FILE *f=fopen(path,"rb");if(!f)return 0;
    fclose(f);
    fprintf(stderr,"[checkpoint] CONTINUE refused: %s is present and would end the continued run after its first round; "
                   "move it away first\n",path);
    return -1;
}
/* the resumed checkpoint: -1 (reported) a births checkpoint of the last round; 0 otherwise (a note when there is nothing
 * to continue: the run resumes as ever) */
static int agc_continue_check_header(const AgcHeader *h)
{
    if(h->phase==AGC_BIRTHS && h->final_fill && h->round>=ASM_GROWJOIN_ROUNDS){
        fprintf(stderr,"[checkpoint] CONTINUE refused: round %d is already the last (ASM_GROWJOIN_ROUNDS %d)\n",h->round,
                ASM_GROWJOIN_ROUNDS);
        return -1;
    }
    if(h->phase!=AGC_BIRTHS || !h->final_fill)
        fprintf(stderr,"[checkpoint] CONTINUE: round %d %s has no final fill-only pass ahead of it; the run resumes as ever\n",
                h->round,agc_names[h->phase]);
    return 0;
}
/* (2026-10-27, vesuvius-c-ae, join_fast_v1) BENCH: a STOP whose first line is "BENCH <executable>" replays the resumed
 * round's JOIN step of <executable>'s checkpoint (its identity, as FINISH reads it) with this engine's join, reports it and
 * ends the process: no checkpoint, ledger restore, SOLID pass or export is written (grow_joins.csv is the bench's own). The
 * user: one join pass under 30 minutes on SPICYBOY; a copy of a live run's GROWTH checkpoint is the measured case. */
static int agc_bench;
static void agc_finish_probe(const char *dir)
{
    char path[2048],line[2200];agc_finish=agc_bench=0;agc_finish_exe[0]=0;
    if(snprintf(path,sizeof path,"%s/STOP",dir)>=(int)sizeof path)return;
    FILE *f=fopen(path,"rb");if(!f)return;
    int ok=fgets(line,sizeof line,f)!=NULL;fclose(f);
    if(!ok)return;
    int bench=!strncmp(line,"BENCH ",6);
    if(!bench && strncmp(line,"FINISH ",7))return;
    const char *exe=line+(bench?6:7);
    size_t n=strcspn(exe,"\r\n");if(!n || n>=sizeof agc_finish_exe)return;
    memcpy(agc_finish_exe,exe,n);agc_finish_exe[n]=0;
    if(bench)agc_bench=1;else agc_finish=1;
}
/* defined with the case's inputs (asm_grow_checkpoint_inputs.inc, later in this unit); the FINISH selftest checks them */
static int agc_identity_engine(const char *input,const char *axis,const char *raw,const char *prob,const char *fibre,
                               const char *wrap,const char *target,double minimum,int export_only,const char *parent,char key[65]);
static int agc_identity(const char *input,const char *axis,const char *raw,const char *prob,const char *fibre,
                        const char *wrap,const char *target,double minimum,int export_only,char key[65]);
static int agc_write(AsmRun *run,const char *dir,AgcState *s,int phase,int round)
{
    double started=ves_clock_sec();AgcHeader *h=&s->h;
    if(!h->identity[0])return 0;
    if(!agc_phase_saved(phase))return 0;                  /* (gw4) a round's growth, joins and SOLID: not saved by default */
    h->phase=phase;h->round=round;agc_abi(h);h->packed.reason=NULL;
    h->st.inner=h->sr.inner=NULL;h->st.target=h->sr.target=NULL;h->st.window=h->sr.window=NULL;
    h->gst.inner=h->gr.inner=NULL;h->gst.target=h->gr.target=NULL;h->gst.window=h->gr.window=NULL;
    if(agc_log_sizes(dir,h))return -1;
    AgcIo io={0};io.at=sizeof *h;agc_payload(&io,run,s);if(io.bad)return -1;
    size_t rim_bytes=h->logs[AGC_LOGS-1]>0?(size_t)h->logs[AGC_LOGS-1]:0;
    if(rim_bytes>SIZE_MAX-io.at)return -1;h->bytes=io.at+rim_bytes;
    uint8_t *blob=malloc(h->bytes);if(!blob)return -1;
    memcpy(blob,h,sizeof *h);io.data=blob;io.bytes=h->bytes;io.at=sizeof *h;io.mode=1;agc_payload(&io,run,s);
    char folder[2048],path[2048],latest[2048],tmp[2048];int rc=-1;double *layer_d=NULL;
    if(io.bad)goto done;
    if(rim_bytes){
        snprintf(path,sizeof path,"%s/%s",dir,agc_logs[AGC_LOGS-1]);FILE *r=fopen(path,"rb");if(!r)goto done;
        int bad=fread(blob+io.at,1,rim_bytes,r)!=rim_bytes;if(fclose(r))bad=1;if(bad)goto done;
    }
    if(snprintf(folder,sizeof folder,"%s/checkpoints",dir)>=(int)sizeof folder ||
       snprintf(path,sizeof path,"%s/%s.asr",folder,agc_names[phase])>=(int)sizeof path ||
       snprintf(latest,sizeof latest,"%s/latest",folder)>=(int)sizeof latest ||
       snprintf(tmp,sizeof tmp,"%s.tmp",latest)>=(int)sizeof tmp)goto done;
    ves_mkdir(folder);
    AsmRun view=*run;view.repair_resume=blob;view.repair_resume_size=h->bytes;
    /* Growth appends charts without extending the source-only layer table. */
    if(run->chart_layer_d && h->n_source<run->n_charts){
        layer_d=calloc(run->n_charts,sizeof *layer_d);if(!layer_d)goto done;
        memcpy(layer_d,run->chart_layer_d,h->n_source*sizeof *layer_d);view.chart_layer_d=layer_d;
    }
    fprintf(stderr,"[checkpoint] saving round %d %s: %zu charts, %zu generated; %s\n",round,agc_names[phase],run->n_charts,h->n_surf,path);
    if(io.bad || AsmStore_write_run(path,&view) || agc_sync_dir(folder))goto done;
    FILE *f=fopen(tmp,"wb");if(!f)goto done;
    int bad=fprintf(f,"AGJCKP01 %d %d %s\n",phase,round,h->identity)<0;
    if(agc_sync_file(f))bad=1;if(fclose(f))bad=1;
    if(bad || agc_replace(tmp,latest) || agc_sync_dir(folder) || agc_sync_dir(dir))goto done;
    fprintf(stderr,"[checkpoint] saved round %d %s in %.1f s; resume %s\n",round,agc_names[phase],ves_clock_sec()-started,path);
    rc=phase==agc_test_stop_phase&&(agc_test_stop_round<0||round==agc_test_stop_round)?1:0;
done:
    free(layer_d);free(blob);return rc;
}
/* 0: no checkpoint; 1: a fully validated checkpoint loaded; -1: refuse stale,
 * malformed or incompatible data instead of silently starting a new run. */
static int agc_open(const char *dir,const char *identity,AsmRun *run,AgcHeader *header)
{
    char path[2048],magic[16],key[65];int phase=-1,round=-1;
    snprintf(path,sizeof path,"%s/checkpoints/latest",dir);FILE *f=fopen(path,"rb");
    if(!f)return errno==ENOENT?0:-1;
    int n=fscanf(f,"%15s %d %d %64s",magic,&phase,&round,key);fclose(f);
    if(n!=4||strcmp(magic,"AGJCKP01")||phase<0||phase>=AGC_PHASES||strcmp(key,identity))return -1;
    if(agc_continue && phase==AGC_FINAL){phase=AGC_BIRTHS;round--;}   /* CONTINUE: the births the final pass followed */
    snprintf(path,sizeof path,"%s/checkpoints/%s.asr",dir,agc_names[phase]);
    if(AsmStore_read_run(path,run)||agc_header(run,header)||strcmp(header->identity,identity)||
       header->phase!=phase||header->round!=round)return -1;
    fprintf(stderr,"[checkpoint] resuming round %d after %s from %s\n",round,agc_names[phase],path);
    return 1;
}
/* The caller has verified the predecessor binary, full input identity, ASR
 * digest and ABI. Only a committed growth boundary is qualified for this
 * migration; the previous on-disk snapshot remains untouched. */
static int agc_adopt_growth_identity(AsmRun *run,AgcHeader *header,const char *identity)
{
    AgcHeader check;
    if(!identity || !identity[0] || strlen(identity)>64 || agc_header(run,&check) ||
       check.phase!=AGC_GROWTH || !check.loop || header->phase!=check.phase ||
       header->round!=check.round || strcmp(header->identity,check.identity))return -1;
    snprintf(header->identity,sizeof header->identity,"%s",identity);
    memcpy(run->repair_resume+offsetof(AgcHeader,identity),header->identity,sizeof header->identity);
    return 0;
}
/* (2026-10-28, vesuvius-c-22) The same at ANY phase boundary, for an exact parent (agc_exact_parent): its checkpoint state
 * is this engine's at every phase.  The caller has verified the parent's digest and its identity. */
static int agc_adopt_identity(AsmRun *run,AgcHeader *header,const char *identity)
{
    AgcHeader check;
    if(!identity || !identity[0] || strlen(identity)>64 || agc_header(run,&check) || header->phase!=check.phase ||
       header->round!=check.round || strcmp(header->identity,check.identity))return -1;
    snprintf(header->identity,sizeof header->identity,"%s",identity);
    memcpy(run->repair_resume+offsetof(AgcHeader,identity),header->identity,sizeof header->identity);
    return 0;
}
static int agc_restore(AsmRun *run,AgcState *s)
{
    if(agc_header(run,&s->h))return -1;
    AgcIo io={run->repair_resume,sizeof s->h,run->repair_resume_size,2,0};
    agc_payload(&io,run,s);
    size_t n=s->h.logs[AGC_LOGS-1]>0?(size_t)s->h.logs[AGC_LOGS-1]:0;
    if(!io.bad){s->rims=io.data+io.at;if(n>io.bytes-io.at)io.bad=1;else io.at+=n;}
    return io.bad || io.at!=io.bytes?-1:0;
}
