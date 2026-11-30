/* Bounded joint shape probes on a fitted source path. The input fields and
 * the run remain immutable; a complete admission is still a separate task. */
typedef struct AmjResult {
    size_t bad_before, bad_after, invalid_after, unqualified_after, lost_seams;
    size_t pairs_before, pairs_after, exterior_pairs, steps;
    double area_before, area_after, seconds;
    int measured, exterior_checked, fixed_unchanged, locally_qualified;
    const char *reason;
} AmjResult;

static void amj_attempt(const AsmField *parent, const AsmField *fitted, const size_t *charts,
                        size_t count, int method, double deadline, const char *dir, AmjResult *out)
{
    double start = ves_clock_sec(); memset(out,0,sizeof *out); out->reason = "invalid_region";
    Arena_T arena = Arena_new(); size_t nc = fitted->run->n_charts; AsmField *f = NULL;
    if (!count || count > 4 || method < 0 || method > 1) goto done;
    uint8_t *core = ARENA_CALLOC(arena,nc,1), *member = ARENA_CALLOC(arena,nc,1), *fixed = ARENA_ALLOC(arena,nc);
    memset(fixed,1,nc); size_t moving_faces = 0, field_faces = 0, moving_vertices = 0;
    for (size_t k = 0; k < count; k++) {
        size_t c = charts[k]; if (c >= nc || core[c] || fitted->vertex_offset[c] == SIZE_MAX) goto done;
        core[c] = 1; fixed[c] = 0; moving_faces += fitted->run->charts[c].nf; moving_vertices += fitted->run->charts[c].nv;
    }
    for (size_t c = 0; c < nc; c++) if (fitted->vertex_offset[c] != SIZE_MAX) { member[c] = 1; field_faces += fitted->run->charts[c].nf; }
    if (moving_faces > 32768 || moving_vertices > 8192 || field_faces > 300000) { out->reason = "region_resource_cap"; goto done; }
    if (ves_clock_sec() >= deadline) { out->reason = "region_deadline"; goto done; }
    f = AsmField_new_local(arena,fitted->run,member,fitted);
    if (!f || AsmField_build_contacts(f)) { out->reason = "region_field_failed"; goto done; }
    double *before = ARENA_ALLOC(arena,2*f->nv*sizeof(double)); memcpy(before,f->uv,2*f->nv*sizeof(double));
    uint8_t *passing = ARENA_CALLOC(arena,f->n_seams,1), *active = ARENA_CALLOC(arena,f->nf,1);
    for (size_t i = 0; i < f->n_seams; i++) {
        AsmSeamMeasure m; AsmField_seam(f,i,f->uv,&m); passing[i] = (uint8_t)m.pass;
        /* Scratch-field obligations only. Original relation flags and the
         * persistent source-hypothesis ledger are never promoted. */
        if (m.pass) f->seams[i].required = 1;
    }
    for (size_t k = 0; k < count; k++) {
        size_t c = charts[k]; memset(active+f->face_offset[c],1,f->run->charts[c].nf);
        AmrMetric m = amr_metric(f,c,f->uv); out->bad_before += m.bad;
    }
    AsmContacts_active_faces(f->contacts,active); AsmContactStats old = {0}, next = {0};
    if (AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&old)) { out->reason = "region_initial_walk_failed"; goto done; }
    out->pairs_before = old.pairs; out->area_before = old.area;
    if (method) {
        AmrResult result = {0}; amb_refine_region(f,charts[0],core,passing,deadline,2,&result);
        out->steps = result.refine_steps; out->reason = result.reason ? result.reason : "joint_endpoint";
    } else {
        AsmRepairOpts opts; AsmRepair_defaults(&opts); opts.compact = 1; opts.fixed_charts = fixed;
        opts.iterations = opts.closure_iterations = 0; opts.clearance_iterations = 4; opts.clearance_method = 1;
        opts.deadline = deadline; AsmRepairStats stats = {0}; stats.first_metric_chart = -1;
        int rc = apr_solve(f,&opts,&stats); out->steps = stats.clearance_steps; out->reason = rc ? "region_qp_failed" : "constrained_endpoint";
    }
    out->fixed_unchanged = 1;
    for (size_t c = 0; c < nc; c++) if (member[c]) {
        if (core[c]) {
            AmrMetric m = amr_metric(f,c,f->uv); out->bad_after += m.bad; out->invalid_after += m.invalid;
            out->unqualified_after += !amr_qualified(&m);
        } else if (memcmp(f->uv+2*f->vertex_offset[c],before+2*f->vertex_offset[c],2*f->run->charts[c].nv*sizeof(double))) out->fixed_unchanged = 0;
    }
    for (size_t i = 0; i < f->n_seams; i++) if (passing[i]) { AsmSeamMeasure m; AsmField_seam(f,i,f->uv,&m); out->lost_seams += !m.pass; }
    AsmContacts_active_faces(f->contacts,active);
    if (AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&next)) { out->reason = "region_final_walk_failed"; goto done; }
    out->measured = 1; out->pairs_after = next.pairs; out->area_after = next.area;
    out->locally_qualified = !out->unqualified_after && !out->lost_seams && !next.pairs && out->fixed_unchanged;
    size_t *query=ARENA_ALLOC(arena,moving_faces*sizeof(size_t));app_faces(f,core,query);
    uint8_t *exclude = ARENA_CALLOC(arena,parent->nf,1);
    for (size_t c = 0; c < nc; c++) if (member[c] && parent->face_offset[c] != SIZE_MAX)
        memset(exclude+parent->face_offset[c],1,parent->run->charts[c].nf);
    AsmContactStats exterior = {0};
    if (AsmContacts_probe_mesh_prepared(parent->contacts,f->contacts,f->uv,moving_faces,query,exclude,NULL,NULL,&exterior)) { out->reason = "region_exterior_walk_failed"; goto done; }
    out->exterior_checked = 1; out->exterior_pairs = exterior.pairs;
    if (dir) {
        ves_mkdir(dir);
        for (size_t c = 0; c < nc; c++) if (member[c]) {
            char path[2048]; snprintf(path,sizeof path,"%s/chart_%zu",dir,c);
            if (!amr_trace(f,c,before,path)) out->reason = "region_trace_failed";
        }
    }
done:
    out->seconds = ves_clock_sec()-start;
    if (dir) {
        ves_mkdir(dir); char path[2048]; snprintf(path,sizeof path,"%s/region.json",dir); FILE *report = fopen(path,"wb");
        if (report) {
            fprintf(report,"{\"schema\":\"bounded-source-region-v1\",\"admitted\":false,\"method\":\"%s\",\"reason\":\"%s\","
                "\"moving_charts\":%zu,\"bad_before\":%zu,\"bad_after\":%zu,\"invalid_after\":%zu,\"unqualified_after\":%zu,"
                "\"lost_passing_seams\":%zu,\"fixed_unchanged\":%s,\"local_check_performed\":%s,\"pairs_before\":%zu,\"pairs_after\":%zu,"
                "\"area_before\":%.17g,\"area_after\":%.17g,\"locally_qualified\":%s,\"exterior_check_performed\":%s,"
                "\"exterior_pairs\":%zu,\"steps\":%zu,\"deadline_reached\":%s,\"seconds\":%.17g}\n",
                method?"joint":"constrained",out->reason,count,out->bad_before,out->bad_after,out->invalid_after,out->unqualified_after,
                out->lost_seams,out->fixed_unchanged?"true":"false",out->measured?"true":"false",out->pairs_before,out->pairs_after,
                out->area_before,out->area_after,out->locally_qualified?"true":"false",out->exterior_checked?"true":"false",
                out->exterior_pairs,out->steps,ves_clock_sec()>=deadline?"true":"false",out->seconds);
            fclose(report);
        }
    }
    Arena_dispose(&arena);
}
