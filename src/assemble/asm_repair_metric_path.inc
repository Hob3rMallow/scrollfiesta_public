/* Pose proposals along short original-source paths through missing charts.
 * This is evidence only: neither endpoints nor intermediate charts are
 * admitted, and selected hypotheses never become persistent obligations. */
typedef struct AmpResult {
    size_t bad, unqualified, failed_seams, local_pairs, exterior_pairs;
    double displacement, max_rms, seconds;
    int fitted, contacts_checked;
    const char *reason;
} AmpResult;

static int amp_source(const AsmRelation *r)
{
    return apa_source(r) && !(r->flags & (ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_CROSSWRAP)) &&
        r->a != r->b && r->corr_count >= 6;
}

static double amp_source_normals(const AsmRun *run, size_t relation)
{
    const AsmRelation *r = run->rels+relation; double sum = 0; size_t count = 0;
    for (int k = 0; k < r->corr_count; k++) {
        const AsmCorr *c = run->corr+r->corr_first+k; double normal[2][3]; int valid = 1;
        for (int side = 0; side < 2; side++) {
            const AsmChart *ch = run->charts+(side ? r->b : r->a); const AsmTrim *trim = side ? &c->trim_b : &c->trim_a;
            if (!trim->valid || trim->face < 0 || (size_t)trim->face >= ch->nf) { valid = 0; break; }
            const int32_t *face = ch->faces+3*(size_t)trim->face; double a[3], b[3];
            for (int d = 0; d < 3; d++) { a[d] = (double)ch->xyz[3*face[1]+d]-ch->xyz[3*face[0]+d]; b[d] = (double)ch->xyz[3*face[2]+d]-ch->xyz[3*face[0]+d]; }
            for (int d = 0; d < 3; d++) normal[side][d] = a[(d+1)%3]*b[(d+2)%3]-a[(d+2)%3]*b[(d+1)%3];
            double length = hypot(hypot(normal[side][0],normal[side][1]),normal[side][2]);
            if (!(length > 0)) { valid = 0; break; }
            for (int d = 0; d < 3; d++) normal[side][d] /= length;
        }
        if (valid) { for (int d = 0; d < 3; d++) sum += normal[0][d]*normal[1][d]; count++; }
    }
    return count ? sum/(double)count : NAN;
}

static void amp_attempt(const AsmField *parent, const AsmField *candidate,
                        const size_t charts[5], const size_t relations[4], size_t hops,
                        double deadline, const char *dir, FILE *details, size_t path, AmpResult *out, int region)
{
    double start = ves_clock_sec(); memset(out,0,sizeof *out); out->reason = "invalid_path";
    Arena_T arena = Arena_new(); const AsmRun *run = parent->run; size_t nc = run->n_charts;
    if (!hops || hops > 4 || charts[0] >= nc || charts[hops] >= nc ||
        parent->vertex_offset[charts[hops]] == SIZE_MAX) goto done;
    AsmRun trial = *run; trial.arena = arena;
    trial.charts = ARENA_ALLOC(arena,nc*sizeof(AsmChart)); memcpy(trial.charts,run->charts,nc*sizeof(AsmChart));
    uint8_t *member = ARENA_CALLOC(arena,nc,1), *core = ARENA_CALLOC(arena,nc,1), *anchor = ARENA_CALLOC(arena,nc,1);
    size_t faces = 0;
    for (size_t k = 0; k <= hops; k++) {
        size_t c = charts[k];
        if (c >= nc || member[c] || !AsmChart_in_layout(run->charts+c)) goto done;
        member[c] = 1; faces += run->charts[c].nf;
    }
    if (faces > 300000) { out->reason = "path_resource_cap"; goto done; }
    for (size_t k = hops; k-- > 0;) {
        if (relations[k] >= run->n_rels) goto done;
        const AsmRelation *r = run->rels+relations[k]; size_t a = charts[k], b = charts[k+1];
        if (!amp_source(r) || !(((size_t)r->a == a && (size_t)r->b == b) || ((size_t)r->a == b && (size_t)r->b == a))) goto done;
        int mirror = !!(trial.charts[b].flags & ASM_CHART_MIRROR) ^ !!(r->flags & ASM_REL_PARITY);
        if (!k && mirror != !!(run->charts[a].flags & ASM_CHART_MIRROR)) { out->reason = "target_parity_conflict"; goto done; }
        AsmChart *ch = trial.charts+a; ch->flags = (ch->flags & ~ASM_CHART_MIRROR) | (mirror ? ASM_CHART_MIRROR : 0);
        ch->placed = 1; ch->placement_state = ASM_PLACE_SEAM;
        if (k) {
            if (AsmChart_registered(run->charts+a)) { out->reason = "interior_is_registered"; goto done; }
            ch->placed_uv = NULL;
        }
    }
    AsmField *f = AsmField_new_local(arena,&trial,member,parent);
    if (!f) { out->reason = "path_field_failed"; goto done; }
    size_t target = charts[0], bytes = 2*run->charts[target].nv*sizeof(double);
    memcpy(f->uv+2*f->vertex_offset[target],candidate->uv+2*candidate->vertex_offset[target],bytes);
    double *before = ARENA_ALLOC(arena,2*f->nv*sizeof(double)); memcpy(before,f->uv,2*f->nv*sizeof(double));
    uint8_t *required = ARENA_ALLOC(arena,f->n_seams);
    for (size_t i = 0; i < f->n_seams; i++) required[i] = (uint8_t)f->seams[i].required;
    for (size_t k = hops; k-- > 0;) {
        if (ves_clock_sec() >= deadline) { out->reason = "path_deadline"; goto done; }
        for (size_t i = 0; i < f->n_seams; i++) f->seams[i].required = f->seams[i].relation == relations[k];
        memset(core,0,nc); memset(anchor,0,nc); core[charts[k]] = anchor[charts[k+1]] = 1;
        AgpPose pose;
        if (!agp_fit(f,core,anchor,&pose)) { out->reason = "source_path_fit_failed"; goto done; }
        agp_apply(f,core,&pose);
    }
    out->fitted = 1;
    for (size_t i = 0; i < f->n_seams; i++) f->seams[i].required = required[i];
    for (size_t k = 0; k < hops; k++) {
        size_t c = charts[k]; AmrMetric m = amr_metric(f,c,f->uv); out->bad += m.bad; out->unqualified += !amr_qualified(&m);
        AsmSeamMeasure seam = {0}; seam.rms = INFINITY;
        for (size_t i = 0; i < f->n_seams; i++) if (f->seams[i].relation == relations[k]) { AsmField_seam(f,i,f->uv,&seam); break; }
        out->failed_seams += !seam.pass; out->max_rms = fmax(out->max_rms,seam.rms);
        if (details) fprintf(details,"%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.17g,%d,%.17g,%zu,%.17g\n",path,k,c,charts[k+1],relations[k],m.bad,m.invalid,
            m.area > 0 ? m.within10/m.area : 0,seam.pass,seam.rms,seam.observations,amp_source_normals(run,relations[k]));
    }
    double delta[2] = {0}; size_t nv = run->charts[target].nv, first = f->vertex_offset[target];
    for (size_t v = 0; v < nv; v++) for (int d = 0; d < 2; d++) delta[d] += (f->uv[2*(first+v)+d]-before[2*(first+v)+d])/(double)nv;
    out->displacement = hypot(delta[0],delta[1]);
    out->reason = out->unqualified ? "path_metric_failed" : out->failed_seams ? "source_path_seam_failed" : "path_locally_qualified";
    /* Even a refused path's fitted location is useful evidence. Measure the
     * complete path and the target against every exterior incumbent face. */
    if (ves_clock_sec() >= deadline) { out->reason = "path_deadline"; goto done; }
    if (AsmField_build_contacts(f)) { out->reason = "path_contact_tree_failed"; goto done; }
    AsmContactStats local = {0}, exterior = {0};
    if (AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&local)) { out->reason = "path_local_walk_incomplete"; goto done; }
    memset(core,0,nc); core[target] = 1; size_t nf = run->charts[target].nf;
    size_t *query=ARENA_ALLOC(arena,nf*sizeof(size_t));app_faces(f,core,query);
    uint8_t *exclude = ARENA_CALLOC(arena,parent->nf,1);
    for (size_t k = 0; k <= hops; k++) if (parent->face_offset[charts[k]] != SIZE_MAX)
        memset(exclude+parent->face_offset[charts[k]],1,run->charts[charts[k]].nf);
    if (AsmContacts_probe_mesh_prepared(parent->contacts,f->contacts,f->uv,nf,query,exclude,NULL,NULL,&exterior)) { out->reason = "path_exterior_walk_incomplete"; goto done; }
    out->contacts_checked = 1; out->local_pairs = local.pairs; out->exterior_pairs = exterior.pairs;
    if (!out->unqualified && !out->failed_seams && (local.pairs || exterior.pairs)) out->reason = "path_contacts_failed";
    if (dir) {
        char path_dir[2048]; snprintf(path_dir,sizeof path_dir,"%s/source_path_%zu",dir,path);
        if (!amr_trace(f,target,before,path_dir)) out->reason = "path_trace_failed";
        if (!ams_trace(f,relations,hops,path_dir)) out->reason = "path_trace_failed";
        for (size_t k = 1; k <= hops; k++) {
            snprintf(path_dir,sizeof path_dir,"%s/source_path_%zu/chart_%zu",dir,path,charts[k]);
            if (!amr_trace(f,charts[k],before,path_dir)) out->reason = "path_trace_failed";
        }
        if (region && !path && hops >= 2) for (int method = 0; method < 2 && ves_clock_sec() < deadline; method++) {
            snprintf(path_dir,sizeof path_dir,"%s/source_path_%zu/region_%s",dir,path,method?"joint":"qp");
            AmjResult repair; amj_attempt(parent,f,charts,2,method,fmin(deadline,ves_clock_sec()+(method?5:2)),path_dir,&repair);
            fprintf(stderr,"[metric region] %s: %zu -> %zu pairs, %.6g -> %.6g area, %zu bad, %zu lost seams, %zu steps, %.3f s\n",
                method?"joint":"constrained",repair.pairs_before,repair.pairs_after,repair.area_before,repair.area_after,
                repair.bad_after,repair.lost_seams,repair.steps,repair.seconds);
        }
    }
done:
    out->seconds = ves_clock_sec()-start; Arena_dispose(&arena);
}

static int amp_trace(const AsmField *parent, const AsmField *candidate, size_t target, const char *dir, double deadline, int region)
{
    double start = ves_clock_sec(); int queue_capped = 0;
    const AsmRun *run = parent->run; Arena_T arena = Arena_new(); size_t nc = run->n_charts;
    size_t *previous = ARENA_ALLOC(arena,nc*sizeof(size_t)), *relation = ARENA_ALLOC(arena,nc*sizeof(size_t));
    uint8_t *depth = ARENA_CALLOC(arena,nc,1); size_t queue[256], head = 0, tail = 1, paths = 0;
    for (size_t c = 0; c < nc; c++) previous[c] = SIZE_MAX;
    queue[0] = previous[target] = target;
    char name[2048]; snprintf(name,sizeof name,"%s/candidate_source_paths.csv",dir); FILE *csv = fopen(name,"wb");
    snprintf(name,sizeof name,"%s/candidate_source_path_edges.csv",dir); FILE *edges = fopen(name,"wb");
    int okay = csv && edges;
    if (!okay) goto done;
    okay &= fprintf(csv,"path,anchor,hops,fitted,reason,unqualified_charts,strict_bad_faces,failed_path_seams,max_path_rms,target_translation,contacts_checked,path_local_pairs,target_exterior_pairs,seconds\n") >= 0;
    okay &= fprintf(edges,"path,hop,chart,parent,relation,strict_bad,invalid,within10,source_seam_pass,source_seam_rms,observations,original_normal_cosine_mean\n") >= 0;
    while (head < tail && paths < 16 && ves_clock_sec() < deadline) {
        size_t a = queue[head++]; if (depth[a] >= 4) continue;
        for (size_t i = 0; i < run->n_rels && paths < 16 && ves_clock_sec() < deadline; i++) {
            const AsmRelation *r = run->rels+i;
            if (!amp_source(r) || ((size_t)r->a != a && (size_t)r->b != a)) continue;
            size_t b = (size_t)((size_t)r->a == a ? r->b : r->a);
            if (b >= nc || previous[b] != SIZE_MAX || !AsmChart_in_layout(run->charts+b)) continue;
            previous[b] = a; relation[b] = i; depth[b] = depth[a]+1;
            if (AsmChart_registered(run->charts+b)) {
                size_t charts[5], relations[4], hops = depth[b], node = b;
                charts[hops] = b;
                for (size_t k = hops; k; k--) { relations[k-1] = relation[node]; node = previous[node]; charts[k-1] = node; }
                AmpResult result; amp_attempt(parent,candidate,charts,relations,hops,deadline,dir,edges,paths,&result,region);
                if (!strcmp(result.reason,"path_trace_failed")) okay = 0;
                okay &= fprintf(csv,"%zu,%zu,%zu,%d,%s,%zu,%zu,%zu,%.17g,%.17g,%d,%zu,%zu,%.17g\n",paths,b,hops,result.fitted,result.reason,
                    result.unqualified,result.bad,result.failed_seams,result.max_rms,result.displacement,result.contacts_checked,
                    result.local_pairs,result.exterior_pairs,result.seconds) >= 0;
                paths++;
            } else if (tail < 256) queue[tail++] = b;
            else queue_capped = 1;
        }
    }
    snprintf(name,sizeof name,"%s/candidate_source_path_search.json",dir);
    FILE *report = fopen(name,"wb");
    if (!report) okay = 0;
    else {
        okay &= fprintf(report,"{\"schema\":\"bounded-source-path-diagnostic-v1\",\"admitted\":false,\"exhaustive\":false,"
            "\"maximum_hops\":4,\"maximum_missing_charts\":256,\"maximum_paths\":16,\"paths\":%zu,\"missing_charts_enqueued\":%zu,"
            "\"queue_capped\":%s,\"path_capped\":%s,\"deadline_reached\":%s,\"budget_seconds\":%.17g,\"seconds\":%.17g}\n",
            paths,tail-1,queue_capped?"true":"false",paths>=16?"true":"false",ves_clock_sec()>=deadline?"true":"false",
            fmax(0,deadline-start),ves_clock_sec()-start) >= 0;
        if (fclose(report)) okay = 0;
    }
done:
    if ((csv && ferror(csv)) || (edges && ferror(edges))) okay = 0;
    if (csv && fclose(csv)) okay = 0;
    if (edges && fclose(edges)) okay = 0;
    Arena_dispose(&arena); return okay;
}
