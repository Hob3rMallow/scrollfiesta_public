/* Compare the sparse splitter with the retained whole-chart implementation.
 * Interleaved parts share the fan's centre, so one source vertex can belong
 * to every part. Unused vertices and missing optional arrays are deliberate. */
static void ahb_split_test_digest(const AsmRun *run,char digest[65])
{
    VesSha256 sha;VesSha256_init(&sha);
    for(size_t c=0;c<run->n_charts;c++){
        AsmChart row=run->charts[c];hbm_chart_pointers(&row);VesSha256_update(&sha,&row,sizeof row);
        const AsmChart *ch=run->charts+c;
#define AHS_ARRAY(p,n) do{uint8_t present=ch->p!=NULL;VesSha256_update(&sha,&present,1); \
    if(present)VesSha256_update(&sha,ch->p,(n)*sizeof *ch->p);}while(0)
        AHS_ARRAY(vid,ch->nv);AHS_ARRAY(xyz,3*ch->nv);AHS_ARRAY(nrm,3*ch->nv);AHS_ARRAY(uv,2*ch->nv);
        AHS_ARRAY(placed_uv,2*ch->nv);AHS_ARRAY(faces,3*ch->nf);AHS_ARRAY(boundary,ch->nv);AHS_ARRAY(repaired,ch->nv);
#undef AHS_ARRAY
    }
    VesSha256_update(&sha,run->rels,run->n_rels*sizeof *run->rels);
    VesSha256_update(&sha,run->corr,run->n_corr*sizeof *run->corr);VesSha256_hex(&sha,digest);
}

static int ahb_split_geometry_selftest(void)
{
    int failures=0;const size_t part_counts[]={1,2,17,257,1024};
    for(size_t variant=0;variant<sizeof part_counts/sizeof part_counts[0];variant++){
        size_t np=part_counts[variant],nf=variant==4?32768:4096,nv=nf+9;
        char digest[2][65];double seconds[2]={0};int okay=1;size_t sparse_vertices=0;
        for(int mode=0;mode<2;mode++){
            Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
            AsmChart ch={0};ch.nv=nv;ch.nf=nf;ch.parent=-1;ch.flags=ASM_CHART_SUSPECT;
            ch.xyz=ARENA_CALLOC(arena,3*nv,sizeof *ch.xyz);ch.uv=ARENA_CALLOC(arena,2*nv,sizeof *ch.uv);
            ch.faces=ARENA_ALLOC(arena,3*nf*sizeof *ch.faces);
            if(variant%2==0){ch.vid=ARENA_ALLOC(arena,nv*sizeof *ch.vid);
                ch.nrm=ARENA_CALLOC(arena,3*nv,sizeof *ch.nrm);ch.repaired=ARENA_ALLOC(arena,nv);}
            for(size_t v=0;v<nv;v++){
                if(v){double angle=2*acos(-1.)*(double)(v-1)/(double)nf;
                    ch.xyz[3*v]=ch.uv[2*v]=(float)(100*cos(angle));
                    ch.xyz[3*v+1]=ch.uv[2*v+1]=(float)(100*sin(angle));}
                if(ch.vid){ch.vid[v]=(int32_t)(100+v);ch.nrm[3*v+2]=1;ch.repaired[v]=(uint8_t)(v%7==0);}
            }
            AhbSplit split={0};split.ok=1;split.pieces=np;split.uv=ch.uv;
            split.piece=ARENA_ALLOC(arena,nf*sizeof *split.piece);
            for(size_t f=0;f<nf;f++){
                ch.faces[3*f]=0;ch.faces[3*f+1]=(int32_t)(f+1);ch.faces[3*f+2]=(int32_t)((f+1)%nf+1);
                split.piece[f]=(variant%2 && f%19==0)?-1:(int32_t)((f*17)%np);
            }
            AsmRun_push_chart(&run,&ch);
            /* Both ends of a cut can name different pieces; alternate face
             * witnesses and vertex-only witnesses, including unused vertices. */
            for(size_t i=0;i<13;i++){
                AsmCorr w={0};w.va=(int32_t)((i*317)%nv);w.vb=(int32_t)(nv-1-i);
                w.trim_a.valid=(int8_t)(i%2);w.trim_a.face=(int32_t)(i*61%nf);
                w.trim_b.valid=(int8_t)(i%3!=0);w.trim_b.face=(int32_t)(i*101%nf);
                AsmRun_push_corr(&run,&w);
            }
            AsmRelation rel={0};rel.a=rel.b=0;rel.corr_count=13;rel.n_corr=13;rel.seam_len=17;
            rel.continuity=ASM_CONT_INTRACHART_CUT;AsmRun_push_rel(&run,&rel);
            double start=ves_clock_sec();
            if(mode)ahb_split_apply(&run,0,&split,arena);
            else ahb_split_apply_reference(&run,0,&split,arena,NULL,0);
            seconds[mode]=ves_clock_sec()-start;ahb_split_test_digest(&run,digest[mode]);
            if(mode){
                AhbSplitMap map={0};ahb_split_map(arena,&ch,&split,&map);sparse_vertices=map.vertices;
                okay=map.vertices<=3*nf && map.face_first[map.parts]==nf && map.incident_first[nv]==map.vertices;
                for(size_t v=0;v<nv && okay;v++)for(size_t i=map.incident_first[v];i<map.incident_first[v+1];i++){
                    const AhbSplitVertex *e=map.incident+i;
                    okay=map.vertex[map.vertex_first[e->part]+(size_t)e->local]==(int32_t)v;
                }
            }
            Arena_dispose(&arena);
        }
        okay=okay && !strcmp(digest[0],digest[1]);failures+=!okay;
        fprintf(stderr,"  sparse split geometry: %zu pieces, %zu faces, %zu vertex memberships (old %zu cells); "
            "legacy %.6f s, sparse %.6f s; geometry/witness bytes %s\n",
            np,nf,sparse_vertices,np*nv,seconds[0],seconds[1],okay?"identical":"FAIL");
    }
    return failures;
}

/* The tile cut's per-corner maps: interleaved fan pieces share the centre vertex, each piece's corners put
 * it elsewhere (piece k at x + 1000k); every applied part's map is its own pieces' corners, the shared
 * centre included, and a remainder keeps the chart's map. */
static int ahb_split_corner_selftest(void)
{
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int okay=1;
    const size_t nf=64,nv=nf+1,np=3;
    AsmChart ch={0};ch.nv=nv;ch.nf=nf;ch.parent=-1;ch.flags=ASM_CHART_SUSPECT;
    ch.xyz=ARENA_CALLOC(arena,3*nv,sizeof *ch.xyz);ch.uv=ARENA_CALLOC(arena,2*nv,sizeof *ch.uv);
    ch.faces=ARENA_ALLOC(arena,3*nf*sizeof *ch.faces);
    for(size_t v=1;v<nv;v++){double angle=2*acos(-1.)*(double)(v-1)/(double)nf;
        ch.xyz[3*v]=ch.uv[2*v]=(float)(100*cos(angle));ch.xyz[3*v+1]=ch.uv[2*v+1]=(float)(100*sin(angle));}
    AhbSplit split={0};split.ok=1;split.pieces=np;
    split.piece=ARENA_ALLOC(arena,nf*sizeof *split.piece);split.corner_uv=ARENA_ALLOC(arena,6*nf*sizeof *split.corner_uv);
    for(size_t f=0;f<nf;f++){
        ch.faces[3*f]=0;ch.faces[3*f+1]=(int32_t)(f+1);ch.faces[3*f+2]=(int32_t)((f+1)%nf+1);
        split.piece[f]=f%11==5?-1:(int32_t)(f%np);
        for(int q=0;q<3;q++){
            const float *x=ch.xyz+3*(size_t)ch.faces[3*f+(size_t)q];
            split.corner_uv[6*f+2*(size_t)q]=x[0]+1000.0f*(float)(split.piece[f]<0?0:split.piece[f]);
            split.corner_uv[6*f+2*(size_t)q+1]=x[1];
        }
    }
    AsmRun_push_chart(&run,&ch);
    /* a required relation of the chart to itself: 10 witnesses on piece 0's faces, 2 on piece 1's -- the
     * divided-off pair is a fragment (fewer than ASM_SPLIT_FRAGMENT_MIN_CORR) and stays optional */
    {
        static const int32_t on[12]={0,3,6,9,12,15,18,21,24,30,1,4};   /* faces: f%3==0 -> piece 0, f%3==1 -> piece 1, none f%11==5 */
        for(int i=0;i<12;i++){
            AsmCorr w={0};int32_t f=on[i];w.va=w.vb=ch.faces[3*f+1];w.trim_a.valid=w.trim_b.valid=1;w.trim_a.face=w.trim_b.face=f;
            AsmRun_push_corr(&run,&w);
        }
        AsmRelation rel={0};rel.a=rel.b=0;rel.corr_count=12;rel.n_corr=12;rel.seam_len=120;
        rel.continuity=ASM_CONT_SOURCE|ASM_CONT_REQUIRED;AsmRun_push_rel(&run,&rel);
    }
    size_t appended=ahb_split_apply(&run,0,&split,arena);
    okay=appended==np && run.n_charts==np+1;   /* np-1 more pieces and the remainder */
    okay=okay && run.n_rels==2 && AsmField_relation_required(run.rels) && run.rels[0].n_corr==10 &&
         !AsmField_relation_required(run.rels+1) && (run.rels[1].flags&ASM_REL_WEAK) && run.rels[1].n_corr==2;
    for(size_t c=0;c<run.n_charts && okay;c++){
        const AsmChart *part=run.charts+c;int remainder=(part->flags&ASM_CHART_FLAT_FAILED)!=0;
        size_t k=c;   /* part k < np is piece k (part 0 keeps the slot); the remainder is last */
        for(size_t v=0;v<part->nv && okay;v++){
            float want_u=part->xyz[3*v]+(remainder?0.0f:1000.0f*(float)k),want_v=part->xyz[3*v+1];
            okay=part->uv[2*v]==want_u && part->uv[2*v+1]==want_v;
        }
    }
    /* the centre (vertex 0) is in every part, each with its own copy */
    size_t centres=0;
    for(size_t c=0;c<run.n_charts;c++)for(size_t v=0;v<run.charts[c].nv;v++)
        centres+=run.charts[c].xyz[3*v]==0.0f && run.charts[c].xyz[3*v+1]==0.0f;
    okay=okay && centres==run.n_charts;
    Arena_dispose(&arena);
    fprintf(stderr,"  split with per-corner maps (tile cut): %s\n",okay?"passed":"FAIL");
    return !okay;
}
