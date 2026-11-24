/* Selftests of the hybrid re-flatten (2026-11-02, vesuvius-c-bd; docs/hybrid-bottom-up-reflatten-2026-11-02.md).
 *   1. The field solve on the loop fixture (arl_fixture: nine 9x9 charts in a 3x3 grid joined by required seams)
 *      from scrambled poses, chart 0 held: the re-seed and the joint SLIM close every seam and keep every chart
 *      inside the metric certificate; the held chart's coordinates are bit-identical afterwards.
 *   2. A work allowance too small for one iteration ends the solve as expired and leaves the field as it was.
 *   3. The switch: VES_ASSEMBLY_REFLATTEN is read into the state (mode, reseed, hops, max faces, widen); unset, the
 *      constants apply and mode 0 means no re-flatten runs. */
static void ahb_reflatten_test_setenv(const char *name,const char *value)
{
#ifdef _WIN32
    _putenv_s(name,value?value:"");
#else
    if(value && *value)setenv(name,value,1);else unsetenv(name);
#endif
}

static int ahb_reflatten_selftest(void)
{
    int failures=0;
    {
        Arena_T arena=Arena_new();AsmRun run={0};
        if(arl_fixture(arena,&run)){Arena_dispose(&arena);return 1;}
        /* the fixture's centre chart is unplaced (its four seams incomplete); a bottom-up node's charts are all placed */
        run.charts[4].placed=1;run.charts[4].placement_state=ASM_PLACE_ROOT;
        ahb_test_scramble(&run);
        uint8_t member[9],fixed[9]={1,0,0,0,0,0,0,0,0};memset(member,1,sizeof member);
        AsmField *f=AsmField_new_local(arena,&run,member,NULL);
        if(!f){fprintf(stderr,"  hybrid re-flatten field: fixture field failed\n");Arena_dispose(&arena);return failures+1;}
        size_t v0=f->vertex_offset[0],n0=run.charts[0].nv;
        double *held=ARENA_ALLOC(arena,2*n0*sizeof *held);memcpy(held,f->uv+2*v0,2*n0*sizeof *held);
        AhbReflattenReport rep;double work=0;
        int rc=ahb_reflatten_field(arena,f,fixed,1,ASM_REPAIR_HIERARCHY_REFLATTEN_ITERS,0,0,&work,&rep);
        int same=memcmp(held,f->uv+2*v0,2*n0*sizeof *held)==0;
        int bad=rc || !rep.solved || rep.failing_seams || rep.bad_charts || rep.unseated || !same || rep.seams!=12 || !(work>0);
        failures+=bad;
        fprintf(stderr,"  hybrid re-flatten field: %zu seams, %zu rows, %zu seeded, %zu held, %zu iterations, violation %.3g -> %.3g, "
            "failing seams %zu, outside the metric %zu, held chart unchanged %s, work %.0f: %s\n",rep.seams,rep.rows,rep.seeded,rep.held,
            rep.iterations,rep.violation_before,rep.violation_after,rep.failing_seams,rep.bad_charts,same?"yes":"NO",work,bad?"FAIL":"ok");
        /* 2. expired before the first iteration: the field is untouched */
        AsmField *g=AsmField_new_local(arena,&run,member,NULL);
        if(g){
            double *before=ARENA_ALLOC(arena,2*g->nv*sizeof *before);memcpy(before,g->uv,2*g->nv*sizeof *before);
            AhbReflattenReport r2;work=0;
            rc=ahb_reflatten_field(arena,g,fixed,0,ASM_REPAIR_HIERARCHY_REFLATTEN_ITERS,0,1.0,&work,&r2);
            int untouched=memcmp(before,g->uv,2*g->nv*sizeof *before)==0;
            bad=rc || !r2.work_expired || r2.iterations || !untouched;
            failures+=bad;
            fprintf(stderr,"  hybrid re-flatten allowance: expired %d, iterations %zu, field untouched %s: %s\n",
                r2.work_expired,r2.iterations,untouched?"yes":"NO",bad?"FAIL":"ok");
        }else failures++;
        Arena_dispose(&arena);
    }
    {   /* 3. the switch */
        Arena_T arena=Arena_new();AsmRun run={0};AhbState s={0};int bad=0;
        if(arl_fixture(arena,&run)){Arena_dispose(&arena);return failures+1;}
        char saved[64]="";const char *e=getenv("VES_ASSEMBLY_REFLATTEN");if(e)snprintf(saved,sizeof saved,"%s",e);
        ahb_reflatten_test_setenv("VES_ASSEMBLY_REFLATTEN","2,1,2,1000,3");
        bad|=ahb_init(&s,&run,arena) || s.reflatten_mode!=2 || s.reflatten_reseed!=1 || s.reflatten_hops!=2 || s.reflatten_max_faces!=1000 || s.reflatten_widen!=3;
        ahb_reflatten_test_setenv("VES_ASSEMBLY_REFLATTEN","1");
        bad|=ahb_init(&s,&run,arena) || s.reflatten_mode!=1 || s.reflatten_reseed!=ASM_REPAIR_HIERARCHY_REFLATTEN_RESEED ||
             s.reflatten_hops!=ASM_REPAIR_HIERARCHY_REFLATTEN_HOPS || s.reflatten_max_faces!=ASM_REPAIR_HIERARCHY_REFLATTEN_MAX_FACES;
        ahb_reflatten_test_setenv("VES_ASSEMBLY_REFLATTEN",e?saved:"");
        bad|=ahb_init(&s,&run,arena) || (!e && s.reflatten_mode!=ASM_REPAIR_HIERARCHY_REFLATTEN);
        failures+=bad;
        fprintf(stderr,"  hybrid re-flatten switch: %s\n",bad?"FAIL":"ok");
        Arena_dispose(&arena);
    }
    {   /* 4. (2026-11-04) the overlap fix. Layer tables: charts 0 and 1 are a wall pair, chart 2 has none. A verdict with
         * one seam edge and two contact edges: a contact between a layer pair keeps the stacked refusal (3-D agrees);
         * contacts with no layer pair defer it -- only with bit 2, the certificate live, no fused wall and a complete
         * verdict. The overlap re-flatten is eligible in every phase for a complete, unfused union with contact edges
         * under a live certificate -- only with bit 1, and never for a cheap or rigid-only plan or past the deadline.
         * Then the switch: VES_ASSEMBLY_OVERLAP_FIX is read by ahb_init, and unset the constant (3) applies. */
        int bad=0;
        AsmWinding w;memset(&w,0,sizeof w);AsmWindingPair pair[1];memset(pair,0,sizeof pair);
        size_t pair_first[4]={0,1,2,2},pair_list[2]={0,0};
        pair[0].a=0;pair[0].b=1;pair[0].valid=1;pair[0].wall=1;
        w.n_charts=3;w.n_pairs=1;w.pair=pair;w.pair_first=pair_first;w.pair_list=pair_list;
        AhbConflict edge[3]={{0,2,1},{0,1,1},{1,2,1}};
        AhbVerdict v;memset(&v,0,sizeof v);v.complete=1;v.seam_edges=1;v.edges=3;v.edge=edge;
        bad+=ahb_contact_layer_pairs(&w,&v)!=1 || ahb_stacked_overlap_deferred(3,&w,0,&v)!=0;
        edge[1].v=2;   /* the contacts are now 0-2 and 1-2: no layer pair among them */
        bad+=ahb_contact_layer_pairs(&w,&v)!=0 || ahb_stacked_overlap_deferred(3,&w,0,&v)!=1 ||
             ahb_stacked_overlap_deferred(2,&w,0,&v)!=1 || ahb_stacked_overlap_deferred(1,&w,0,&v)!=0 ||
             ahb_stacked_overlap_deferred(3,NULL,0,&v)!=0 || ahb_stacked_overlap_deferred(3,&w,1,&v)!=0;
        v.complete=0;bad+=ahb_stacked_overlap_deferred(3,&w,0,&v)!=0;v.complete=1;
        AhbEval best;memset(&best,0,sizeof best);best.complete=1;best.contact_edges=2;
        bad+=ahb_overlap_reflatten_eligible(1,&w,0,0,0,&best,0,1)!=1 || ahb_overlap_reflatten_eligible(3,&w,0,0,0,&best,0,1)!=1 ||
             ahb_overlap_reflatten_eligible(2,&w,0,0,0,&best,0,1)!=0 || ahb_overlap_reflatten_eligible(1,NULL,0,0,0,&best,0,1)!=0 ||
             ahb_overlap_reflatten_eligible(1,&w,1,0,0,&best,0,1)!=0 || ahb_overlap_reflatten_eligible(1,&w,0,1,0,&best,0,1)!=0 ||
             ahb_overlap_reflatten_eligible(1,&w,0,0,2,&best,0,1)!=0 || ahb_overlap_reflatten_eligible(1,&w,0,0,0,&best,1,1)!=0;
        best.contact_edges=0;best.seam_edges=3;bad+=ahb_overlap_reflatten_eligible(1,&w,0,0,0,&best,0,1)!=0;
        best.contact_edges=2;best.complete=0;bad+=ahb_overlap_reflatten_eligible(1,&w,0,0,0,&best,0,1)!=0;
        /* the ladder's jump to the complete union: only with bit 1, never with a forced chart, once, from a band level, under the cap */
        bad+=ahb_reflatten_jump_complete(1,0,0,2,4,1000,400000)!=1 || ahb_reflatten_jump_complete(2,0,0,2,4,1000,400000)!=0 ||
             ahb_reflatten_jump_complete(1,1,0,2,4,1000,400000)!=0 || ahb_reflatten_jump_complete(1,0,1,2,4,1000,400000)!=0 ||
             ahb_reflatten_jump_complete(1,0,0,5,4,1000,400000)!=0 || ahb_reflatten_jump_complete(1,0,0,2,4,400001,400000)!=0;
        bad+=ASM_REPAIR_HIERARCHY_OVERLAP_FIX!=3;
        {   /* the contact completion's ends: set with bit 1 (unless the restoration's own switches are 0), untouched without */
            const char *g=getenv("VES_ASSEMBLY_RESTORE_GIVE_UP"),*c=getenv("VES_ASSEMBLY_CLOSURE_STALL");
            int want_g=g && *g?*g!='0':ASM_REPAIR_RESTORE_GIVE_UP,want_c=c && *c?*c!='0':ASM_REPAIR_CLOSURE_STALL;
            AsmRepairOpts o;memset(&o,0,sizeof o);o.give_up_unseparated=7;o.closure_stall=7;
            const char *rp=getenv("VES_ASSEMBLY_RESTORE_PROGRESS");
            int want_p=rp && *rp?strtol(rp,NULL,10)!=0:ASM_RESTORATION_PROGRESS_STOP;
            o.give_up_stalled_clearance=7;o.restore_progress=7;o.restore_work_stop=7;
            ahb_overlap_cleanup_opts(2,&o);bad+=o.give_up_unseparated!=7 || o.closure_stall!=7 || o.give_up_stalled_clearance!=7 ||
                                               o.restore_progress!=7 || o.restore_work_stop!=7;
            ahb_overlap_cleanup_opts(1,&o);bad+=o.give_up_unseparated!=want_g || o.closure_stall!=want_c ||
                                               o.give_up_stalled_clearance!=0 || o.restore_progress!=want_p ||
                                               o.restore_work_stop!=ars_work_stop_setting() ||
                                               o.restore_progress_window!=ASM_RESTORATION_PROGRESS_WINDOW ||
                                               o.restore_progress_vox!=ASM_RESTORATION_PROGRESS_VOX;
        }
        {
            Arena_T arena=Arena_new();AsmRun run={0};AhbState s={0};
            if(arl_fixture(arena,&run))bad++;
            else{
                char saved[64]="";const char *e=getenv("VES_ASSEMBLY_OVERLAP_FIX");if(e)snprintf(saved,sizeof saved,"%s",e);
                ahb_reflatten_test_setenv("VES_ASSEMBLY_OVERLAP_FIX","1");
                bad+=ahb_init(&s,&run,arena) || s.overlap_fix!=1 || s.stacked_deferred!=0;
                ahb_reflatten_test_setenv("VES_ASSEMBLY_OVERLAP_FIX","0");
                bad+=ahb_init(&s,&run,arena) || s.overlap_fix!=0;
                ahb_reflatten_test_setenv("VES_ASSEMBLY_OVERLAP_FIX",e?saved:"");
                bad+=ahb_init(&s,&run,arena) || (!e && s.overlap_fix!=ASM_REPAIR_HIERARCHY_OVERLAP_FIX);
            }
            Arena_dispose(&arena);
        }
        failures+=bad!=0;
        fprintf(stderr,"  overlap fix: a stacked fit defers to 3-D only without a contacting layer pair or fused wall; overlaps are "
            "re-flattened in every phase for complete unfused unions; switch read: %s\n",bad?"FAIL":"ok");
    }
    fprintf(stderr,"  hybrid re-flatten: %s (%d failures)\n",failures?"FAIL":"ok",failures);
    return failures;
}
