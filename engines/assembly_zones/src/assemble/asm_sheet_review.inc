/* Read-only source-to-atlas index. Missing-chart pins are averages of their
 * represented boundary observations, not invented placements or hole fills. */
static int asv_write(const AsmRun *run,const char *dir)
{
    Arena_T arena=Arena_new();size_t nc=run->n_charts;int rc=-1;
    size_t *group=ARENA_ALLOC(arena,nc*sizeof *group);
    double *pin=ARENA_CALLOC(arena,3*nc,sizeof *pin);
    double hull_cos[16],hull_sin[16];
    for(int d=0;d<16;d++){
        double angle=6.283185307179586*(double)d/16;hull_cos[d]=cos(angle);hull_sin[d]=sin(angle);
    }
    for(size_t c=0;c<nc;c++)group[c]=c;
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!apa_required_source(r))continue;
        size_t a=apr_root(group,r->a),b=apr_root(group,r->b);group[a>b?a:b]=a<b?a:b;
        int pa=AsmChart_registered(run->charts+r->a),pb=AsmChart_registered(run->charts+r->b);
        if(pa==pb)continue;
        size_t missing=(size_t)(pa?r->b:r->a);const AsmChart *ch=run->charts+(pa?r->a:r->b);
        for(int k=0;k<r->corr_count;k++){
            const AsmCorr *w=run->corr+r->corr_first+k;int32_t v=pa?w->va:w->vb;
            if(v<0 || (size_t)v>=ch->nv)continue;double p[2];AsmChart_point(ch,(size_t)v,p);
            pin[3*missing]+=p[0];pin[3*missing+1]+=p[1];pin[3*missing+2]++;
        }
    }
    char path[2048];if(snprintf(path,sizeof path,"%s/sheet_index.json",dir)>=(int)sizeof path)goto done;
    ves_mkdir(dir);FILE *fp=fopen(path,"wb");if(!fp)goto done;
    fprintf(fp,"{\"schema\":\"native-sheet-review-v1\",\"source_modified\":false,\"pin_rule\":\"mean represented required-boundary observations; not a proposed placement\",\"charts\":[\n");
    for(size_t c=0;c<nc;c++){
        const AsmChart *ch=run->charts+c;int placed=AsmChart_registered(ch);
        double low[2]={DBL_MAX,DBL_MAX},high[2]={-DBL_MAX,-DBL_MAX},sum[5]={0},gradient[2]={0};
        double point[16][2]={{0}},extreme[16];for(int d=0;d<16;d++)extreme[d]=-DBL_MAX;
        if(placed)for(size_t v=0;v<ch->nv;v++){
            double p[2];AsmChart_point(ch,v,p);
            for(int d=0;d<2;d++){low[d]=fmin(low[d],p[d]);high[d]=fmax(high[d],p[d]);sum[d]+=p[d];}
            sum[2]+=p[0]*p[0];sum[3]+=p[0]*p[1];sum[4]+=p[1]*p[1];
            for(int d=0;d<16;d++){
                double value=p[0]*hull_cos[d]+p[1]*hull_sin[d];
                if(value>extreme[d]){extreme[d]=value;point[d][0]=p[0];point[d][1]=p[1];}
            }
        }
        if(placed)for(size_t f=0;f<ch->nf;f++){
            const int32_t *t=ch->faces+3*f;double p[3][2];for(int k=0;k<3;k++)AsmChart_point(ch,(size_t)t[k],p[k]);
            double u=p[1][0]-p[0][0],v=p[1][1]-p[0][1],a=p[2][0]-p[0][0],b=p[2][1]-p[0][1];
            double det=u*b-v*a,dz=(double)ch->xyz[3*(size_t)t[1]]-ch->xyz[3*(size_t)t[0]],ez=(double)ch->xyz[3*(size_t)t[2]]-ch->xyz[3*(size_t)t[0]];
            if(fabs(det)>1e-20){double sign=det>0?1:-1;gradient[0]+=.5*sign*(dz*b-ez*v);gradient[1]+=.5*sign*(ez*u-dz*a);}
        }
        const char *cube=ch->cube>=0 && (size_t)ch->cube<run->n_cubes?run->pile[ch->cube].cube_id:"";
        fprintf(fp,"%s{\"id\":%zu,\"region\":%zu,\"cube\":\"%s\",\"flags\":%u,\"placed\":%s,\"nv\":%zu,\"faces\":%zu,\"area\":%.17g,\"xyz_lo\":[%.9g,%.9g,%.9g],\"xyz_hi\":[%.9g,%.9g,%.9g],\"uv_box\":",
            c?",\n":"",c,apr_root(group,c),cube,ch->flags,placed?"true":"false",ch->nv,ch->nf,ch->area3d,
            (double)ch->bbox_lo[0],(double)ch->bbox_lo[1],(double)ch->bbox_lo[2],(double)ch->bbox_hi[0],(double)ch->bbox_hi[1],(double)ch->bbox_hi[2]);
        if(placed)fprintf(fp,"[%.17g,%.17g,%.17g,%.17g]",low[0],low[1],high[0],high[1]);else fputs("null",fp);
        fprintf(fp,",\"moments\":[%.17g,%.17g,%.17g,%.17g,%.17g],\"z_gradient_integral\":[%.17g,%.17g],\"hull\":[",sum[0],sum[1],sum[2],sum[3],sum[4],gradient[0],gradient[1]);
        if(placed)for(int d=0;d<16;d++)fprintf(fp,"%s[%.17g,%.17g]",d?",":"",point[d][0],point[d][1]);
        fputs("],\"missing_boundary_pin\":",fp);
        if(pin[3*c+2]>0)fprintf(fp,"[%.17g,%.17g]",pin[3*c]/pin[3*c+2],pin[3*c+1]/pin[3*c+2]);else fputs("null",fp);
        fputs("}",fp);
    }
    fputs("\n]}\n",fp);int okay=!ferror(fp);if(fclose(fp))okay=0;if(okay)rc=0;
done:
    Arena_dispose(&arena);return rc;
}

static int asv_case(const char *input,const char *dir,const char *axis_path)
{
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;
    AsmAxis *axis=axis_path?AsmAxis_load(arena,axis_path):NULL;
    if(axis_path && !axis)goto done;
    fprintf(stderr,"[sheet review] loading checkpoint\n");
    if(!AsmStore_read_run(input,&run)){
        fprintf(stderr,"[sheet review] loaded %zu charts; writing source index\n",run.n_charts);
        rc=asv_write(&run,dir);
        if(!rc && axis)rc=AsmReadingOrder_write(&run,axis,dir);
    }
done:
    Arena_dispose(&arena);return rc;
}

int AsmRepair_sheet_review_case(const char *input,const char *dir)
{return asv_case(input,dir,NULL);}

int AsmRepair_reading_review_case(const char *input,const char *dir,const char *axis_path)
{return asv_case(input,dir,axis_path);}

/* Pieces for a presentation pack: charts joined by seams between two placed
 * charts, passing or required. A seam to an unplaced chart ties nothing: the
 * bottom-up case's pieces are independent frames, and grouping through a
 * missing chart glued them at an arbitrary offset (PHerc0139 10^3 r51 review:
 * a 16-chart piece 8,500 vox below the sheet, tied to the largest piece by two
 * required seams of one unplaced chart). Each chart is owned by the smallest
 * chart index of its piece, as anp_pack_layout's owners require. */
static size_t *asv_piece_owners(Arena_T arena,const AsmRun *run,const AsmField *field)
{
    size_t *owner=ARENA_ALLOC(arena,(run->n_charts?run->n_charts:1)*sizeof *owner);
    for(size_t c=0;c<run->n_charts;c++)owner[c]=c;
    for(size_t i=0;i<field->n_seams;i++){
        const AsmFieldSeam *s=field->seams+i;
        if(field->vertex_offset[s->a]==SIZE_MAX || field->vertex_offset[s->b]==SIZE_MAX)continue;
        if(!s->required){AsmSeamMeasure m;AsmField_seam(field,i,field->uv,&m);if(!m.pass)continue;}
        size_t a=apr_root(owner,(size_t)s->a),b=apr_root(owner,(size_t)s->b);owner[a>b?a:b]=a<b?a:b;
    }
    for(size_t c=0;c<run->n_charts;c++)owner[c]=apr_root(owner,c);
    return owner;
}

int AsmRepair_orient_case(const char *input,const char *dir)
{
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;
    if(AsmStore_read_run(input,&run))goto done;
    AsmField_threads(24);AsmField *field=AsmField_new_local(arena,&run,NULL,NULL);
    if(!field || !apf_pack_mode_until(&run,field,dir,1,ves_clock_sec()+60,asv_piece_owners(arena,&run,field),NULL))goto done;
    char path[2048];snprintf(path,sizeof path,"%s/proposal.asr",dir);AsmAuditStats audit={0};
    if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit) || asv_write(&run,dir))goto done;
    snprintf(path,sizeof path,"%s/orientation.json",dir);FILE *report=fopen(path,"wb");if(!report)goto done;
    int okay=fprintf(report,"{\"schema\":\"native-scan-z-sheet-orientation-v1\",\"geometry_qualified\":%s,\"source_preserved\":%s,\"wall_seconds\":%.17g,\"scope\":\"Proper rigid rotation and packing only; source identity, represented inventory and passing seams are preserved\"}\n",
        audit.geometry_qualified?"true":"false",audit.source_preserved?"true":"false",ves_clock_sec()-started)>=0;
    if(fclose(report))okay=0;if(okay)rc=0;
done:
    Arena_dispose(&arena);return rc;
}

/* After anp_pack_layout every placed chart's placed_uv points into the pack
 * field's coordinates. Each gets its own copy in `arena`, so the field -- a
 * full copy of the run's geometry, ~38 GB at PHerc0139 21^3 -- can be released
 * before the audit builds its own. Both stayed live on 2026-09-29, and the
 * 21^3 ribbon's audit helped exhaust the 272 GB commit limit. */
static void asv_own_placed_uv(Arena_T arena,AsmRun *run,const AsmField *f)
{
    for(size_t c=0;c<run->n_charts;c++){
        AsmChart *ch=run->charts+c;
        if(f->vertex_offset[c]==SIZE_MAX || !ch->placed_uv)continue;
        double *uv=ARENA_ALLOC(arena,2*ch->nv*sizeof *uv);
        memcpy(uv,ch->placed_uv,2*ch->nv*sizeof *uv);ch->placed_uv=uv;
    }
}

/* Packing is a presentation transaction. A refused chart must remain available
 * for repair and attachment; deleting it cannot turn a failed layout into a
 * successful one. anp_pack_layout publishes only on success. The legacy drop
 * fields remain empty for readers of existing ribbon-layout ledgers. */
static int asv_ribbon_pack_mode(AsmRun *run,const AsmAxis *axis,Arena_T scratch,Arena_T *field_arena,const char *ledger_path,
                           AnpStats *packed,AsmField **field_out,int32_t *dropped,size_t cap,size_t *n_dropped,
                           const AsmFibreMoments *fibre,const char *fibre_ledger_path,int align)
{
    (void)dropped;(void)cap;
    *n_dropped=0;*field_out=NULL;
    if(*field_arena)Arena_dispose(field_arena);
    *field_arena=Arena_new();
    AsmField *field=align==ANP_PRESERVE_FRAME?AsmField_new_pack(*field_arena,run):
                                            AsmField_new_local(*field_arena,run,NULL,NULL);
    memset(packed,0,sizeof *packed);packed->first_bad_chart=-1;packed->reason="field_failed";
    if(!field)return 0;
    *field_out=field;
    FILE *ledger=NULL,*fibre_ledger=NULL;
    if(ledger_path && !(ledger=fopen(ledger_path,"wb"))){packed->reason="ledger_failed";return 0;}
    if(fibre && fibre_ledger_path && !(fibre_ledger=fopen(fibre_ledger_path,"wb"))){
        if(ledger)fclose(ledger);
        packed->reason="ledger_failed";return 0;
    }
    int okay=anp_pack_layout(run,field,ASM_READING_RIBBON_GAP,0,packed,ledger,align,axis,asv_piece_owners(scratch,run,field),fibre,fibre_ledger);
    if(ledger && fclose(ledger)){packed->reason="ledger_failed";okay=0;}
    if(fibre_ledger && fclose(fibre_ledger)){packed->reason="ledger_failed";okay=0;}
    return okay;
}

static int asv_ribbon_pack(AsmRun *run,const AsmAxis *axis,Arena_T scratch,Arena_T *field_arena,const char *ledger_path,
                           AnpStats *packed,AsmField **field_out,int32_t *dropped,size_t cap,size_t *n_dropped,
                           const AsmFibreMoments *fibre,const char *fibre_ledger_path)
{
    return asv_ribbon_pack_mode(run,axis,scratch,field_arena,ledger_path,packed,field_out,dropped,cap,n_dropped,
                                fibre,fibre_ledger_path,1);
}

/* A presentation cutoff must never remove assembly candidates. Measure its
 * population, but retain all registered source charts and seam obligations for
 * packing, attachment and growth. A final exporter may select display pieces
 * after assembly; the source inventory is not a display selection. */
static int asv_min_piece(AsmRun *run,double minimum,const char *dir)
{
    Arena_T scratch=Arena_new();AhbMinPiece st;char path[2048];int rc=-1;FILE *fp=NULL;
    if(ahb_min_piece_measure(scratch,run,minimum,NULL,&st,0))goto done;
    size_t tears=0;for(size_t i=0;i<run->n_rels;i++)tears+=!!(run->rels[i].flags&ASM_REL_TORN);
    fprintf(stderr,"[piece inventory] all %zu pieces retained (%.1f vox^2); %zu under the %.1f vox^2 display cutoff remain attachment candidates (%zu charts, %.1f vox^2)\n",
        st.pieces,st.kept_area+st.dropped_area,st.dropped,minimum,st.dropped_charts,st.dropped_area);
    snprintf(path,sizeof path,"%s/min_piece.json",dir);if(!(fp=fopen(path,"wb")))goto done;
    int okay=fprintf(fp,"{\"schema\":\"native-min-piece-v1\",\"minimum_piece_area\":0,\"requested_minimum_piece_area\":%.17g,"
        "\"selection_applied\":false,\"stage\":\"pre_join_inventory\",\"pieces\":%zu,\"kept\":%zu,\"dropped\":0,"
        "\"dropped_charts\":0,\"kept_area\":%.17g,\"dropped_area\":0,\"tears_cleared\":0,\"join_marks_reverted\":0,\"base_relations\":false,"
        "\"below_display_minimum_pieces\":%zu,\"below_display_minimum_charts\":%zu,\"below_display_minimum_area\":%.17g,"
        "\"torn_seams_between_pieces\":%zu,\"applied_by\":\"winding_ribbon_case\","
        "\"policy\":\"Preserve source pieces for attachment; area selection belongs to final presentation\"}\n",
        minimum,st.pieces,st.pieces,st.kept_area+st.dropped_area,st.dropped,st.dropped_charts,st.dropped_area,tears)>=0;
    if(fclose(fp))okay=0;
    if(okay)rc=0;
done:
    Arena_dispose(&scratch);return rc;
}




static int asv_select_pieces(AsmRun *run,double minimum,const char *dir)
{
    Arena_T scratch=Arena_new();AhbMinPiece st;char path[2048];int rc=-1;FILE *fp=NULL;
    if(ahb_min_piece(scratch,run,minimum,NULL,&st))goto done;
    fprintf(stderr,"[piece selection] final export: %zu of %zu pieces at or above %.1f vox^2 delivered (%.1f vox^2); %zu pieces (%zu charts, %.1f vox^2) under it left out\n",
        st.kept,st.pieces,minimum,st.kept_area,st.dropped,st.dropped_charts,st.dropped_area);
    snprintf(path,sizeof path,"%s/min_piece.json",dir);if(!(fp=fopen(path,"wb")))goto done;
    int okay=fprintf(fp,"{\"schema\":\"native-min-piece-v1\",\"minimum_piece_area\":%.17g,\"requested_minimum_piece_area\":%.17g,"
        "\"selection_applied\":true,\"stage\":\"final_export\",\"pieces\":%zu,\"kept\":%zu,\"dropped\":%zu,"
        "\"dropped_charts\":%zu,\"kept_area\":%.17g,\"dropped_area\":%.17g,\"tears_cleared\":%zu,\"join_marks_reverted\":%zu,\"base_relations\":false,"
        "\"applied_by\":\"winding_source_export_case\","
        "\"policy\":\"Final display selection of a source-only export; no attachment follows it\"}\n",
        minimum,minimum,st.pieces,st.kept,st.dropped,st.dropped_charts,st.kept_area,st.dropped_area,st.tears_cleared,st.joins_reverted)>=0;
    if(fclose(fp))okay=0;
    if(okay)rc=0;
done:
    Arena_dispose(&scratch);return rc;
}

/* a path as a JSON string body: Windows backslashes become '/', quotes and control characters are dropped */
static void asv_json_path(const char *s,char *buf,size_t n)
{
    size_t k=0;
    for(;s && *s && k+1<n;s++){
        const unsigned char ch=(unsigned char)*s;
        if(ch=='\\')buf[k++]='/';else if(ch=='"' || ch<0x20)continue;else buf[k++]=(char)ch;
    }
    buf[k]=0;
}

/* The post-layout growth's evidence (asm_piece_grow.inc): the probability zarr, the scan, the fibre field's
 * presence/nx/ny; ev->prob NULL = no growth.  An unreadable volume is reported and left out. */
static void asv_grow_close(ApgEvidence *ev)
{
    ZarrU8 **z[5] = {&ev->prob, &ev->ct, &ev->fp, &ev->fx, &ev->fy};
    for (int k = 0; k < 5; k++) if (*z[k]) { ZarrU8_close(*z[k]); free(*z[k]); *z[k] = NULL; }
}

static ZarrU8 *asv_grow_open(const char *root, const char *what)
{
    if (!root) return NULL;
    ZarrU8 *z = calloc(1, sizeof *z);
    if (!z || ZarrU8_open(z, root)) {
        fprintf(stderr, "[piece grow] %s at %s is not an uncompressed uint8 zarr v2: left out\n", what, root);
        free(z); return NULL;
    }
    return z;
}

static int asv_grow_evidence(const char *raw, const char *prob, const char *fibre, ApgEvidence *ev)
{
    memset(ev, 0, sizeof *ev);
    if (!prob) return 0;
    ev->prob = asv_grow_open(prob, "the probability");
    if (!ev->prob) return 0;
    ev->ct = asv_grow_open(raw, "the scan");
    if (fibre) {
        char path[2048];
        snprintf(path, sizeof path, "%s/presence", fibre); ev->fp = asv_grow_open(path, "the fibre presence");
        snprintf(path, sizeof path, "%s/nx", fibre); ev->fx = asv_grow_open(path, "the fibre nx");
        snprintf(path, sizeof path, "%s/ny", fibre); ev->fy = asv_grow_open(path, "the fibre ny");
        if (!ev->fp || !ev->fx || !ev->fy) {            /* a field without all three channels gives no direction */
            ZarrU8 **z[3] = {&ev->fp, &ev->fx, &ev->fy};
            for (int k = 0; k < 3; k++) if (*z[k]) { ZarrU8_close(*z[k]); free(*z[k]); *z[k] = NULL; }
        }
    }
    fprintf(stderr, "[piece grow] evidence: probability %s, scan %s, fibre field %s\n", prob, ev->ct ? raw : "none", ev->fp ? fibre : "none");
    return 1;
}

/* raw (nullable, 2026-10-21): the scan's uncompressed uint8 zarr. With it every piece is turned so its papyrus fibre
 * cross lies along the axes, the main lengthwise family along +u (asm_fibre_frame.h; per piece in fibre_frame.csv).
 * prob, fibre (nullable, 2026-10-21): the post-layout growth's evidence (asm_piece_grow.inc). */
#include "asm_grow_checkpoint_inputs.inc"

#include "asm_sheet_windows.inc"         /* (2026-12-25; off) a large sheet in straight windows */
#include "asm_sheet_windows_test.inc"

static int asv_ribbon_case(const char *input,const char *axis_path,const char *dir,double minimum,int export_only,const char *raw,
                           const char *prob_root,const char *fibre_root,const char *wrap_dir,const char *target_json,int source_only)
{
    double started=ves_clock_sec();Arena_T arena=Arena_new(),field_arena=NULL;AsmRun run={0};run.arena=arena;int rc=-1;
    AsmAxis *axis=AsmAxis_load(arena,axis_path);FILE *file=NULL;char path[2048],fibre_path[2048];
    if(!axis || !(minimum>=0) || !isfinite(minimum) || agn_start(input,axis_path))goto done;   /* (2026-12-26) agn_start: VESUVIUS_GJ_NUMBER */
    AgcHeader checkpoint={0};int checkpointed=!source_only&&prob_root!=NULL,resuming=0;
    if(checkpointed){
        agc_abi(&checkpoint);checkpoint.bytes=sizeof checkpoint;
        if(agc_identity(input,axis_path,raw,prob_root,fibre_root,wrap_dir,target_json,minimum,export_only,checkpoint.identity))goto done;
        agc_finish_probe(dir);
        agc_continue=agc_continue_requested();   /* (2026-10-28) CONTINUE (asm_grow_checkpoint.inc) */
        if(agc_continue && agc_continue_check_dir(dir))goto done;
        if(agc_finish || agc_bench){
            if(agc_identity_engine(input,axis_path,raw,prob_root,fibre_root,wrap_dir,target_json,minimum,export_only,agc_finish_exe,
                                   checkpoint.identity))goto done;
            if(agc_finish)
                fprintf(stderr,"[checkpoint] FINISH (%s/STOP): the checkpoints are checked against %s; the resumed round's joins are "
                               "skipped, then the final fill-only pass and the exports\n",dir,agc_finish_exe);
            else
                fprintf(stderr,"[checkpoint] BENCH (%s/STOP): the checkpoint is checked against %s; the resumed round's JOIN step runs "
                               "with this engine, is reported, and the process ends (nothing else written)\n",dir,agc_finish_exe);
        }
        char identity[65];memcpy(identity,checkpoint.identity,sizeof identity);
        resuming=agc_open(dir,identity,&run,&checkpoint);
        if(resuming<0){
            const char *parent=getenv("VESUVIUS_CHECKPOINT_PARENT_ENGINE");char previous[65];
            if(parent && agc_exact_parent(parent)){
                /* (2026-10-28, vesuvius-c-22) an exact parent's checkpoint at any phase boundary, under the writer's identity
                 * (its own label first, then this run's) */
                int zero_dirs=0;
                for(zero_dirs=0;zero_dirs<2 && resuming<0;zero_dirs++)
                    for(int as_self=1;as_self>=0 && resuming<0;as_self--){
                        if(agc_identity_writer(input,axis_path,raw,prob_root,fibre_root,wrap_dir,target_json,minimum,export_only,parent,
                                               as_self,zero_dirs,previous))continue;
                        resuming=agc_open(dir,previous,&run,&checkpoint);
                    }
                if(resuming!=1 || agc_adopt_identity(&run,&checkpoint,identity))resuming=-1;
                else fprintf(stderr,"[checkpoint] verified migration from exact parent engine %s at round %d %s: %s -> %s%s; original "
                                    "snapshot retained\n",parent,checkpoint.round,agc_names[checkpoint.phase],previous,identity,
                             zero_dirs>1 ? " (the parent's identity with directories' sizes as zero: NTFS reports another size now)" : "");
            }else if(parent && agc_digest_matches(parent,agc_join_memory_parent_sha) &&
               !agc_identity_engine(input,axis_path,raw,prob_root,fibre_root,wrap_dir,target_json,minimum,export_only,parent,previous)){
                resuming=agc_open(dir,previous,&run,&checkpoint);
                if(resuming!=1 || agc_adopt_growth_identity(&run,&checkpoint,identity))resuming=-1;
                else fprintf(stderr,"[checkpoint] verified growth-boundary migration from engine %s: %s -> %s; original snapshot retained\n",
                             agc_join_memory_parent_sha,previous,identity);
            }
        }
        if(resuming<0){fprintf(stderr,"[checkpoint] refused stale, damaged or incompatible post-assembly checkpoint in %s\n",dir);goto done;}
        if(agc_continue && resuming!=1){fprintf(stderr,"[checkpoint] CONTINUE refused: no checkpoint in %s\n",dir);goto done;}
        if(agc_continue && agc_continue_check_header(&checkpoint))goto done;
    }
    if(!resuming && AsmStore_read_run(input,&run))goto done;
    size_t wrap_keyed=0;char jwrap[2048]={0};
    if(wrap_dir && !resuming){
        /* the wrap index (wrap_index.exe) as layout keys: its main island's charts are ordered by their solved
         * winding and the gaps along a wrap are measured; the rest keep the radius / pitch gauge */
        if(AsmReadingOrder_load_wrap(&run,wrap_dir,&wrap_keyed)){fprintf(stderr,"[winding ribbon] cannot read the wrap index in %s\n",wrap_dir);goto done;}
        asv_json_path(wrap_dir,jwrap,sizeof jwrap);
        fprintf(stderr,"[winding ribbon] wrap index %s: %zu of %zu charts keyed by their solved winding (main island)\n",wrap_dir,wrap_keyed,run.n_charts);
    }
    AsmField_threads(24);ves_mkdir(dir);
    /* a source-only export is the final exporter, so its minimum selects the delivered pieces (2026-10-26); every other
     * mode keeps all pieces as attachment candidates and only measures the cutoff's population */
    if(!resuming && minimum>0 && (source_only?asv_select_pieces(&run,minimum,dir):asv_min_piece(&run,minimum,dir)))goto done;
    if(!resuming && !source_only && asw_windows(&run,axis,dir))goto done;   /* (2026-12-25; off) */
    if(!resuming && !source_only && asw_only()){rc=0;goto done;}
    AsmFibreMoments *fibre=NULL;AsmFibreStats fst;memset(&fst,0,sizeof fst);const char *fibre_state="no_ct";
    if(raw && !resuming){
        fibre=ARENA_CALLOC(arena,run.n_charts?run.n_charts:1,sizeof *fibre);
        if(AsmFibre_measure(&run,raw,fibre,&fst)){
            /* A scan the zarr reader cannot open (a TIFF cube grid, a compressed zarr: 2026-10-21, vesuvius-c-e4 on the
             * worker-lane configs' cubes_RAW) leaves the pieces in the winding frame; it never costs the ribbon itself. */
            fprintf(stderr,"[fibre frame] the CT at %s is not an uncompressed uint8 zarr: every piece keeps the winding frame\n",raw);
            fibre=NULL;fibre_state="ct_unreadable";
        }else{
            fibre_state="measured";
            fprintf(stderr,"[fibre frame] %zu charts measured on the CT (%zu nodes; %zu without a usable interior) in %.1f s; "
                           "%zu chunk reads, %zu missing\n",fst.charts,fst.px,fst.skipped,fst.seconds,fst.chunk_misses,fst.chunk_missing);
        }
    }else if(source_only){
        fibre_state="preserved_assembly_frame";
        fprintf(stderr,"[fibre frame] preserving the supplied assembly frame; this export does not certify alignment\n");
    }else if(!resuming)fprintf(stderr,"[fibre frame] no CT given: every piece keeps the winding frame\n");
    AnpStats packed={0};AsmField *field=NULL;int32_t dropped[ASM_REPAIR_HIERARCHY_PACK_DROPS+1];size_t n_dropped=0;
    snprintf(path,sizeof path,"%s/region_pack.csv",dir);snprintf(fibre_path,sizeof fibre_path,"%s/fibre_frame.csv",dir);
    int okay=resuming?1:asv_ribbon_pack_mode(&run,axis,arena,&field_arena,path,&packed,&field,dropped,ASM_REPAIR_HIERARCHY_PACK_DROPS,&n_dropped,
                                  fibre,fibre?fibre_path:NULL,source_only?ANP_PRESERVE_FRAME:1);
    size_t dropped_faces=0;double dropped_area=0;
    for(size_t k=0;k<n_dropped;k++){dropped_faces+=run.charts[dropped[k]].nf;dropped_area+=run.charts[dropped[k]].area3d;}
    if(resuming){
        packed=checkpoint.packed;packed.reason=checkpoint.reason;fst=checkpoint.fst;fibre_state=checkpoint.fibre_state;
        wrap_keyed=checkpoint.wrap_keyed;dropped_faces=checkpoint.dropped_faces;dropped_area=checkpoint.dropped_area;
        if(wrap_dir)asv_json_path(wrap_dir,jwrap,sizeof jwrap);
    }
    double ribbon_width=resuming?checkpoint.width:packed.width,ribbon_height=resuming?checkpoint.height:packed.height;
    if(okay && !resuming){
        asv_own_placed_uv(arena,&run,field);Arena_dispose(&field_arena);field=NULL;
        if(checkpointed){
            checkpoint.packed=packed;checkpoint.packed.reason=NULL;checkpoint.fst=fst;checkpoint.fibre=fibre!=NULL;
            snprintf(checkpoint.reason,sizeof checkpoint.reason,"%s",packed.reason?packed.reason:"");
            snprintf(checkpoint.fibre_state,sizeof checkpoint.fibre_state,"%s",fibre_state);
            checkpoint.wrap_keyed=wrap_keyed;checkpoint.dropped_faces=dropped_faces;checkpoint.dropped_area=dropped_area;
            checkpoint.width=ribbon_width;checkpoint.height=ribbon_height;
            run.repair_resume=ARENA_ALLOC(arena,sizeof checkpoint);memcpy(run.repair_resume,&checkpoint,sizeof checkpoint);
            run.repair_resume_size=sizeof checkpoint;
        }
    }
    if(okay && !source_only){
        /* The surface continuation over every enclosed hole of the laid-out pieces (asm_repair_layer_fill.inc,
         * 2026-10-21: the annotator reads this layout, not the selection): stage6_fill.vmesh, stage6_filled.vmesh and
         * layer_fill.json beside the export.  With a probability volume every laid-out piece also grows
         * (asm_piece_grow.inc), past its layout box where it can (v5): the row is then re-packed around the growth
         * (alf_ribbon_repack, region_pack.csv rewritten), so the layout record and the export below follow it. */
        ApgEvidence ev; int grow = asv_grow_evidence(raw, prob_root, fibre_root, &ev);
        if(resuming && !grow){fprintf(stderr,"[checkpoint] cannot resume without the growth evidence\n");asv_grow_close(&ev);goto done;}
        size_t regions_after = 0;
        AgtTargetIn tin; const AgtTargetIn *tgt = NULL;   /* (fill mode, 2026-10-24) one user-tagged rect: asm_grow_target.inc */
        if (target_json) {
            if (!grow || !ev.ct) { fprintf(stderr, "[target] a target needs the F0 probability and the scan (prob.zarr and raw.zarr): refused\n"); asv_grow_close(&ev); goto done; }
            if (agt_read(arena, target_json, &tin)) { asv_grow_close(&ev); goto done; }
            tgt = &tin;
        }
        int failed = alf_run(&run, dir, grow ? &ev : NULL, ASM_READING_RIBBON_GAP, &ribbon_width, &ribbon_height, &regions_after, tgt);
        if (!failed && regions_after) packed.regions = regions_after;   /* v6: the joins merged regions (region_pack.csv agrees) */
        asv_grow_close(&ev);
        if(failed){fprintf(stderr,"[winding ribbon] the hole fill failed\n");goto done;}
        run.repair_resume=NULL;run.repair_resume_size=0;
    }
    snprintf(path,sizeof path,"%s/ribbon_layout.json",dir);file=fopen(path,"wb");if(!file)goto done;
    if(fprintf(file,"{\"schema\":\"native-approximate-winding-ribbon-v1\",\"kept\":%s,\"reason\":\"%s\","
        "\"ordering\":\"%s\",\"turn_source\":\"%s\",\"wrap_index_dir\":\"%s\",\"wrap_keyed_charts\":%zu,\"identity_certified\":false,\"connected_strip\":false,"
        "\"source_only\":%s,\"generation_deferred\":%s,\"alignment_qualified\":false,"
        "\"scope\":\"%s\","
        "\"regions\":%zu,\"charts\":%zu,\"faces\":%zu,\"pitch\":%.17g,\"gap\":%.17g,\"width\":%.17g,\"height\":%.17g,"
        "\"passing_before\":%zu,\"passing_after\":%zu,\"mirrored_regions\":%zu,"
        "\"handedness\":\"%s\",\"orientation\":\"%s\","
        "\"turned_regions\":%zu,\"pack_seconds\":%.17g,"
        "\"fibre_frame\":{\"measured\":%s,\"state\":\"%s\",\"doc\":\"2026-10-21: each piece turned so its papyrus fibre cross lies along the axes, the main lengthwise family along +u (asm_fibre_frame.h; per piece in fibre_frame.csv)\","
        "\"pieces\":%zu,\"lengthwise\":%zu,\"main\":%zu,\"unmeasured\":%zu,\"mean_abs_turn_deg\":%.6g,\"charts\":%zu,\"nodes\":%zu,\"seconds\":%.6g,"
        "\"min_coherence\":%.6g,\"tie_deg\":%.6g},"
        "\"dropped_note\":\"packing never removes charts; a refused layout is not exported\",\"dropped_charts\":[",
        packed.kept?"true":"false",packed.reason,wrap_keyed?"wrap_index":"approximate_winding",wrap_keyed?"wrap_index":"radius_pitch",jwrap,wrap_keyed,
        source_only?"true":"false",source_only?"true":"false",
        source_only?"Initial source-only ribbon ordered by physical phase. Each supplied material frame is translated without rotation or reflection; no growth or hole fill is invoked. Alignment and targeted second-pass material remain separately qualified.":
                    "Intact protected pieces ordered by source phase with an approximate radius gauge. This path invokes native growth or hole fill; generated material requires separate signal and geometry qualification.",
        packed.regions,packed.charts,packed.faces,run.layer_d_global,
        packed.gap,ribbon_width,ribbon_height,packed.passing_before,packed.passing_after,packed.mirrored,
        source_only?"Input handedness retained; no reflection is applied.":
                    "Every region presented with reading-canvas handedness: (dP/du x dP/dv) . inward > 0 in (z,y,x); reflected regions toggle ASM_CHART_MIRROR.",
        source_only?"Input material axes preserved; physical ordering changes translations only.":
                    "Reading presentation from the outer end, with the scan top upward and the selected fibre cross along the canvas axes when measured.",
        packed.turned,packed.seconds,(fibre||(resuming&&checkpoint.fibre))?"true":"false",fibre_state,packed.fibre_measured,packed.fibre_lengthwise,packed.fibre_main,
        packed.fibre_weak,(packed.fibre_lengthwise+packed.fibre_main)?packed.fibre_turn_abs/(double)(packed.fibre_lengthwise+packed.fibre_main):0.0,
        fst.charts,fst.px,fst.seconds,(double)ASM_FIBRE_MIN_COHERENCE,(double)ASM_FIBRE_TIE_DEG)<0)okay=0;
    for(size_t k=0;k<n_dropped;k++)if(fprintf(file,"%s%d",k?",":"",(int)dropped[k])<0)okay=0;
    if(fprintf(file,"],\"dropped_faces\":%zu,\"dropped_area\":%.17g}\n",dropped_faces,dropped_area)<0)okay=0;
    if(fclose(file))okay=0;file=NULL;
    if(okay && n_dropped)fprintf(stderr,"[winding ribbon] %zu chart(s) left out of the layout (%zu faces, %.1f vox^2)\n",n_dropped,dropped_faces,dropped_area);
    if(!okay){
        fprintf(stderr,"[winding ribbon] refused: %s, first bad chart %d\n",packed.reason,(int)packed.first_bad_chart);
        if(packed.first_bad_chart>=0 && (size_t)packed.first_bad_chart<run.n_charts){
            const AsmChart *b=run.charts+packed.first_bad_chart;
            fprintf(stderr,"[winding ribbon] chart %d: cube %d comp %d parent %d flags 0x%x nv %zu nf %zu area %.1f sigma [%.6f, %.6f] stress %.4f\n",
                    b->id,b->cube,b->comp,b->parent,b->flags,b->nv,b->nf,b->area3d,b->sigma_lo,b->sigma_hi,b->stress_frac);
        }
        goto done;
    }
    fprintf(stderr,"[winding ribbon] %zu intact pieces (%zu reflected to the reading handedness), %.3f x %.3f vox; %.3f seconds\n",
            packed.regions,packed.mirrored,ribbon_width,ribbon_height,ves_clock_sec()-started);
    if(fibre||(resuming&&checkpoint.fibre))fprintf(stderr,"[fibre frame] %zu pieces: %zu turned to the lengthwise family, %zu to the main family of a near-diagonal "
                            "cross, %zu without a measurable cross; mean |turn| %.1f deg\n",packed.fibre_measured,packed.fibre_lengthwise,
                     packed.fibre_main,packed.fibre_weak,(packed.fibre_lengthwise+packed.fibre_main)?
        packed.fibre_turn_abs/(double)(packed.fibre_lengthwise+packed.fibre_main):0.0);
    /* The pack already checked the geometry (a re-pack around the growth only translates whole regions). Export its
     * committed coordinates without reconstructing the metric/mass/seam field released above. */
    if(target_json && !ASM_TARGET_EXPORT_RIBBON)fprintf(stderr,"[target] the audited layout export stage6_repaired.* is not written (ASM_TARGET_EXPORT_RIBBON 0)\n");
    else if(AsmField_write_run(&run,dir)){fprintf(stderr,"[winding ribbon] layout export failed\n");goto done;}
    if(export_only){
        fprintf(stderr,"[winding ribbon] mesh handoff complete; checkpoint and detailed review index not requested\n");
        rc=0;goto done;
    }
    fprintf(stderr,"[winding ribbon] saving requested proposal checkpoint\n");
    snprintf(path,sizeof path,"%s/proposal.asr",dir);
    if(AsmStore_write_run(path,&run))goto done;
    fprintf(stderr,"[winding ribbon] writing requested review index\n");
    if(asv_write(&run,dir))goto done;
    rc=0;
done:
    if(file)fclose(file);if(field_arena)Arena_dispose(&field_arena);Arena_dispose(&arena);return rc;
}

int AsmRepair_winding_ribbon_case(const char *input,const char *axis_path,const char *dir,double minimum,const char *raw,
                                  const char *prob,const char *fibre,const char *target_json)
{return asv_ribbon_case(input,axis_path,dir,minimum,0,raw,prob,fibre,NULL,target_json,0);}

int AsmRepair_winding_ribbon_export_case(const char *input,const char *axis_path,const char *dir,double minimum,const char *raw,
                                         const char *prob,const char *fibre,const char *target_json)
{return asv_ribbon_case(input,axis_path,dir,minimum,1,raw,prob,fibre,NULL,target_json,0);}

int AsmRepair_winding_source_export_case(const char *input,const char *axis_path,const char *dir,double minimum)
{return asv_ribbon_case(input,axis_path,dir,minimum,1,NULL,NULL,NULL,NULL,NULL,1);}

int AsmRepair_winding_ribbon_export_wrap_case(const char *input,const char *axis_path,const char *dir,double minimum,const char *wrap_dir)
{return asv_ribbon_case(input,axis_path,dir,minimum,1,NULL,NULL,NULL,wrap_dir,NULL,0);}

int AsmRepair_winding_ribbon_wrap_case(const char *input,const char *axis_path,const char *dir,double minimum,const char *wrap_dir)
{return asv_ribbon_case(input,axis_path,dir,minimum,0,NULL,NULL,NULL,wrap_dir,NULL,0);}

#include "asm_small_piece_test.inc"
#include "asm_source_export_test.inc"
#include "asm_grow_checkpoint_case_test.inc"
#include "asm_display_select.inc"

static int asv_selftest(void)
{
    int windows=asw_selftest();if(windows)return windows;   /* (2026-12-25) */
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
    AsmChart chart={0};float xyz[]={0,0,0,1,0,0,0,1,0},uv[]={0,0,1,0,0,1};int32_t faces[]={0,1,2};
    chart.id=0;chart.cube=-1;chart.nv=3;chart.nf=1;chart.xyz=xyz;chart.uv=uv;chart.faces=faces;
    chart.placed=1;chart.placement_state=ASM_PLACE_ROOT;chart.area3d=.5;chart.bbox_hi[0]=chart.bbox_hi[1]=1;
    run.charts=&chart;run.n_charts=1;AsmChart saved=chart;
    int fail=asv_write(&run,"sheet_review_selftest") || memcmp(&chart,&saved,sizeof chart);
    FILE *fp=fopen("sheet_review_selftest/sheet_index.json","rb");char buffer[4096]={0};
    if(!fp)fail=1;else{size_t n=fread(buffer,1,sizeof buffer-1,fp);buffer[n]=0;fclose(fp);
        fail|=!strstr(buffer,"\"z_gradient_integral\":[0.5,0]") || !strstr(buffer,"\"uv_box\":[0,0,1,1]");}
    {   /* Presentation pieces join placed charts only: with the grid's middle
         * column unplaced, the left and right columns are two pieces, although
         * required seams run through the middle column. */
        Arena_T grid=Arena_new();AsmRun g={0};int bad=1;
        if(!arl_fixture(grid,&g)){
            for(size_t c=0;c<g.n_charts;c++){
                AsmChart *ch=g.charts+c;int use=c%3!=1;
                ch->placed=use;ch->placement_state=use?ASM_PLACE_ROOT:ASM_PLACE_NONE;ch->placed_uv=NULL;
                if(!use)continue;
                ch->placed_uv=ARENA_ALLOC(grid,2*ch->nv*sizeof(double));
                for(size_t v=0;v<ch->nv;v++){ch->placed_uv[2*v]=ch->xyz[3*v];ch->placed_uv[2*v+1]=ch->xyz[3*v+1];}
            }
            AsmField *gf=AsmField_new_local(grid,&g,NULL,NULL);
            if(gf){
                size_t *owner=asv_piece_owners(grid,&g,gf);AnpStats st;
                bad=owner[0]!=owner[3] || owner[3]!=owner[6] || owner[2]!=owner[5] || owner[5]!=owner[8] || owner[0]==owner[2] || owner[1]!=1;
                bad|=!anp_pack_layout(&g,gf,8,0,&st,NULL,0,NULL,owner,NULL,NULL) || st.regions!=2;
            }
        }
        fail|=bad;fprintf(stderr,"  native presentation pieces join placed charts only: %s\n",bad?"FAIL":"ok");Arena_dispose(&grid);
    }
    {   /* The ribbon releases its pack field before the audit: after the pack
         * the placed charts' coordinates alias the field; asv_own_placed_uv
         * copies them out, and they survive the field's arena being disposed. */
        Arena_T grid=Arena_new(),fa=Arena_new();AsmRun g={0};int bad=1;
        if(!arl_fixture(grid,&g)){
            size_t total=0;
            for(size_t c=0;c<g.n_charts;c++){
                AsmChart *ch=g.charts+c;ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;total+=2*ch->nv;
                ch->placed_uv=ARENA_ALLOC(grid,2*ch->nv*sizeof(double));
                for(size_t v=0;v<ch->nv;v++){ch->placed_uv[2*v]=ch->xyz[3*v];ch->placed_uv[2*v+1]=ch->xyz[3*v+1];}
            }
            AsmField *gf=AsmField_new_local(fa,&g,NULL,NULL);AnpStats st;
            if(gf && anp_pack_layout(&g,gf,8,0,&st,NULL,0,NULL,asv_piece_owners(grid,&g,gf),NULL,NULL)){
                uintptr_t lo=(uintptr_t)gf->uv,hi=(uintptr_t)(gf->uv+2*gf->nv);
                double *snap=ARENA_ALLOC(grid,(total?total:1)*sizeof *snap);size_t k=0;int before=0,after=0,same=1;
                for(size_t c=0;c<g.n_charts;c++){
                    const AsmChart *ch=g.charts+c;uintptr_t p=(uintptr_t)ch->placed_uv;before+=p>=lo && p<hi;
                    memcpy(snap+k,ch->placed_uv,2*ch->nv*sizeof *snap);k+=2*ch->nv;
                }
                asv_own_placed_uv(grid,&g,gf);
                for(size_t c=0;c<g.n_charts;c++){uintptr_t p=(uintptr_t)g.charts[c].placed_uv;after+=p>=lo && p<hi;}
                Arena_dispose(&fa);k=0;
                for(size_t c=0;c<g.n_charts;c++){
                    const AsmChart *ch=g.charts+c;same&=!memcmp(snap+k,ch->placed_uv,2*ch->nv*sizeof *snap);k+=2*ch->nv;
                }
                bad=before!=(int)g.n_charts || after || !same;
            }
        }
        if(fa)Arena_dispose(&fa);
        fail|=bad;fprintf(stderr,"  winding ribbon releases its pack field before the audit: %s\n",bad?"FAIL":"ok");Arena_dispose(&grid);
    }
    {   /* The bottom-up finalize's lean pack field (AsmField_new_pack, 2026-10-13): no geometry copies, the same pack --
         * the same placed coordinates and stats as the full local field -- and a degenerate face refuses both builds. */
        Arena_T grid=Arena_new(),fa=Arena_new(),fb=Arena_new();AsmRun g1={0},g2={0};int bad=1;
        if(!arl_fixture(grid,&g1) && !arl_fixture(grid,&g2) && g1.n_charts==g2.n_charts && g1.n_charts){
            AsmRun *gs[2]={&g1,&g2};
            for(int r=0;r<2;r++)for(size_t c=0;c<gs[r]->n_charts;c++){
                AsmChart *ch=gs[r]->charts+c;ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;
                ch->placed_uv=ARENA_ALLOC(grid,2*ch->nv*sizeof(double));
                for(size_t v=0;v<ch->nv;v++){ch->placed_uv[2*v]=ch->xyz[3*v];ch->placed_uv[2*v+1]=ch->xyz[3*v+1];}
            }
            AsmField *full=AsmField_new_local(fa,&g1,NULL,NULL),*lean=AsmField_new_pack(fb,&g2);
            AnpStats s1,s2;memset(&s1,0,sizeof s1);memset(&s2,0,sizeof s2);
            if(full && lean && !lean->xyz && !lean->faces && !lean->metric && !lean->mass && lean->nv==full->nv && lean->n_seams==full->n_seams){
                size_t *owner=asv_piece_owners(grid,&g1,full);
                int ok1=anp_pack_layout(&g1,full,8,0,&s1,NULL,1,NULL,owner,NULL,NULL),ok2=anp_pack_layout(&g2,lean,8,0,&s2,NULL,1,NULL,owner,NULL,NULL);
                int same=ok1==ok2 && s1.regions==s2.regions && s1.charts==s2.charts && s1.faces==s2.faces && s1.kept==s2.kept &&
                         s1.passing_before==s2.passing_before && s1.passing_after==s2.passing_after && s1.mirrored==s2.mirrored &&
                         s1.turned==s2.turned && s1.first_bad_chart==s2.first_bad_chart &&
                         (s1.reason==s2.reason || (s1.reason && s2.reason && !strcmp(s1.reason,s2.reason))) &&
                         !memcmp(&s1.gap,&s2.gap,sizeof s1.gap) && !memcmp(&s1.width,&s2.width,sizeof s1.width) &&
                         !memcmp(&s1.height,&s2.height,sizeof s1.height);
                for(size_t c=0;c<g1.n_charts && same;c++)
                    same=!memcmp(g1.charts[c].placed_uv,g2.charts[c].placed_uv,2*g1.charts[c].nv*sizeof(double));
                AsmChart *ch=g2.charts;ch->faces[1]=ch->faces[0];ch->faces[2]=ch->faces[0];   /* one degenerate face */
                Arena_T fc=Arena_new(),fd=Arena_new();
                int refused=!AsmField_new_pack(fc,&g2) && !AsmField_new_local(fd,&g2,NULL,NULL);
                Arena_dispose(&fc);Arena_dispose(&fd);
                bad=!ok1 || !same || !refused;
            }
        }
        Arena_dispose(&fa);Arena_dispose(&fb);
        fail|=bad;fprintf(stderr,"  the bottom-up finalize's lean pack field packs as the full one: %s\n",bad?"FAIL":"ok");Arena_dispose(&grid);
    }
    {   /* Winding ribbon handedness: two flat 10 x 10 charts facing a straight
         * axis (z through y = x = 0) from x = 50; A is placed as flattened, B is
         * placed mirror-imaged (ASM_CHART_MIRROR, u -> -u).  The ribbon must
         * present both with the team's reading handedness -- B reflected and its
         * mirror bit cleared, A untouched -- with the scroll axis running the
         * same way down both. */
        Arena_T hand=Arena_new();AsmRun g={0};g.arena=hand;g.layer_d_global=10;int bad=0;
        static float hx[2][12]={{0,0,50, 0,10,50, 10,10,50, 10,0,50},{20,0,50, 20,10,50, 30,10,50, 30,0,50}};
        static float huv[8]={0,0, 10,0, 10,10, 0,10};
        static int32_t hf[6]={0,1,2, 0,2,3};
        double point[3]={0,0,0},dir[3]={1,0,0};
        AsmAxis *ax=AsmAxis_line(hand,point,dir,-1000,1000);
        AsmChart *ch=ARENA_CALLOC(hand,2,sizeof *ch);
        for(int k=0;k<2;k++){
            AsmChart *c=ch+k;c->id=k;c->cube=-1;c->parent=-1;c->component=-1;c->nv=4;c->nf=2;
            c->xyz=hx[k];c->uv=huv;c->faces=hf;c->placed=1;c->placement_state=ASM_PLACE_ROOT;c->area3d=100;
            c->placed_uv=ARENA_ALLOC(hand,8*sizeof(double));
            for(int v=0;v<4;v++){
                double u=huv[2*v],w=huv[2*v+1];
                c->placed_uv[2*v]=k?100-u:u;c->placed_uv[2*v+1]=w+(k?20:0);
            }
            if(k)c->flags=ASM_CHART_MIRROR;
            for(int d=0;d<3;d++){
                c->centroid[d]=.25*((double)hx[k][d]+hx[k][3+d]+hx[k][6+d]+hx[k][9+d]);
                c->bbox_lo[d]=fminf(fminf(hx[k][d],hx[k][3+d]),fminf(hx[k][6+d],hx[k][9+d]));
                c->bbox_hi[d]=fmaxf(fmaxf(hx[k][d],hx[k][3+d]),fmaxf(hx[k][6+d],hx[k][9+d]));
            }
        }
        g.charts=ch;g.n_charts=2;
        double before[2]={anp_chart_handedness(ch,ch[0].placed_uv,ax),anp_chart_handedness(ch+1,ch[1].placed_uv,ax)};
        AsmField *hf2=ax?AsmField_new_local(hand,&g,NULL,NULL):NULL;AnpStats st;memset(&st,0,sizeof st);
        if(!hf2 || !(before[0]>0) || !(before[1]<0))bad=1;
        else if(!anp_pack_layout(&g,hf2,8,0,&st,NULL,1,ax,asv_piece_owners(hand,&g,hf2),NULL,NULL))bad=1;
        else{
            double after[2]={anp_chart_handedness(ch,ch[0].placed_uv,ax),anp_chart_handedness(ch+1,ch[1].placed_uv,ax)};
            /* z runs the same way down both: the v step from vertex 0 to vertex 3 (same y, z + 10) */
            double dz0=ch[0].placed_uv[2*3+1]-ch[0].placed_uv[1],dz1=ch[1].placed_uv[2*3+1]-ch[1].placed_uv[1];
            bad=!st.kept || st.mirrored!=1 || !(after[0]>0) || !(after[1]>0) ||
                (ch[0].flags&ASM_CHART_MIRROR) || (ch[1].flags&ASM_CHART_MIRROR) || (dz0>0)!=(dz1>0);
        }
        fail|=bad;fprintf(stderr,"  winding ribbon presents every piece with the reading handedness: %s (reason %s)\n",
                          bad?"FAIL":"ok",st.reason?st.reason:"-");
        Arena_dispose(&hand);
    }
    {   /* A refused ribbon must preserve its charts: anp_selftest's
         * metric-regression case (five 9 x 9 charts
         * aligned at 0.37 rad, one vertex of chart 4's intrinsic map moved
         * 3 vox) must refuse without losing any chart. Correcting that vertex
         * permits all five charts to pack. */
        enum {N=9,NV=N*N,NF=2*(N-1)*(N-1),NC=5};
        Arena_T pa=Arena_new(),fa=NULL;AsmRun g={0};g.arena=pa;g.continuity_ready=1;int bad=0;
        AsmChart *ch=ARENA_CALLOC(pa,NC,sizeof *ch);AsmRelation *rel=ARENA_CALLOC(pa,3,sizeof *rel);
        AsmCorr *corr=ARENA_CALLOC(pa,3*N,sizeof *corr);int32_t *pf=ARENA_ALLOC(pa,3*NF*sizeof *pf);
        uint8_t *pb=ARENA_ALLOC(pa,NV);
        for(int c=0;c<NC;c++){
            AsmChart *k=ch+c;k->id=c;k->parent=-1;k->nv=NV;k->nf=NF;k->area3d=64;k->faces=pf;k->boundary=pb;
            k->xyz=ARENA_ALLOC(pa,3*NV*sizeof(float));k->uv=ARENA_ALLOC(pa,2*NV*sizeof(float));
            k->placed=1;k->placement_state=ASM_PLACE_ROOT;
            double x=c==4?0:10*c;k->pose_x=100+cos(.37)*x;k->pose_y=200+sin(.37)*x;k->pose_theta=.37;
            for(int y=0;y<N;y++)for(int xx=0;xx<N;xx++){
                int v=y*N+xx;pb[v]=(uint8_t)(!xx || !y || xx==N-1 || y==N-1);
                k->xyz[3*v]=(float)(10*c+xx);k->xyz[3*v+1]=(float)y;k->xyz[3*v+2]=(float)(c==4?20:0);
                k->uv[2*v]=(float)xx;k->uv[2*v+1]=(float)y;
                if(c==0 && xx+1<N && y+1<N){int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(pf+6*(y*(N-1)+xx),tri,sizeof tri);}
            }
        }
        ch[4].uv[2*(4*N+4)]+=3;
        for(int i=0;i<3;i++){
            AsmRelation *r=rel+i;r->a=i;r->b=i+1;r->continuity=ASM_CONT_SOURCE;r->corr_first=i*N;r->corr_count=N;r->n_corr=N;
            for(int y=0;y<N;y++){
                AsmCorr *w=corr+i*N+y;w->va=y*N+N-1;w->vb=y*N;w->valid=3;w->gap_a[0]=w->gap_b[0]=2;
                w->trim_a=apr_test_trim(ch+i,w->va);w->trim_b=apr_test_trim(ch+i+1,w->vb);
            }
        }
        g.charts=ch;g.n_charts=NC;g.rels=rel;g.n_rels=3;g.corr=corr;g.n_corr=3*N;
        AnpStats st;AsmField *pfield=NULL;int32_t dropped[4]={-1,-1,-1,-1};size_t n_dropped=0;
        AsmChart before[NC];AsmRelation before_rel[3];
        memcpy(before,ch,sizeof before);memcpy(before_rel,rel,sizeof before_rel);
        int kept=asv_ribbon_pack(&g,NULL,pa,&fa,NULL,&st,&pfield,dropped,4,&n_dropped,NULL,NULL);
        bad=kept || n_dropped!=0 || dropped[0]!=-1 || !pfield || !st.reason ||
            strcmp(st.reason,"metric_regression") || st.first_bad_chart!=4;
        bad|=memcmp(before,ch,sizeof before)!=0 || memcmp(before_rel,rel,sizeof before_rel)!=0;
        for(int c=0;c<NC;c++)bad|=!AsmChart_registered(ch+c);
        /* Repair the offending face: the SAME five charts must now pack. */
        ch[4].uv[2*(4*N+4)]-=3;
        int repaired=asv_ribbon_pack(&g,NULL,pa,&fa,NULL,&st,&pfield,dropped,4,&n_dropped,NULL,NULL);
        bad|=!repaired || n_dropped!=0 || st.charts!=NC;
        for(int c=0;c<NC;c++)bad|=!AsmChart_registered(ch+c) || !ch[c].placed_uv;
        if(fa)Arena_dispose(&fa);
        fail|=bad;fprintf(stderr,"  winding ribbon refusal preserves all charts; repaired layout keeps all five: %s\n",bad?"FAIL":"ok");
        Arena_dispose(&pa);
    }
    fail|=asv_small_piece_selftest();
    fail|=asv_source_export_selftest();
    fail|=asv_checkpoint_selftest();
    fail|=ads_selftest();
    fprintf(stderr,"  native source-linked sheet review: %s\n",fail?"FAIL":"ok");Arena_dispose(&arena);return fail;
}
