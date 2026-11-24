/* A frozen-context counterfactual, not a material-admission implementation.
 * Replays the ordinary placement gates before the separate strict admission
 * certificate. Missing neighbours remain missing in the complete final audit.
 * The original checkpoint and all incumbent chart geometry are immutable. */
int AsmPlace_gate_case(const char *input, const char *output, int component, int policy,
                      double seconds, const AsmPlaceOpts *opts, const AsmConflictOpts *conflict)
{
    if (!input || !output || component < -1 || policy < 0 || policy > 4 ||
        !(seconds > 0) || !isfinite(seconds) || !opts || !conflict) return -1;
    double started = ves_clock_sec();
    Arena_T arena = Arena_new();
    AsmRun run = {0}; run.arena = arena;
    int result = -1;
    if (AsmStore_read_run(input, &run) || !run.continuity_ready) goto done;
    size_t nc = run.n_charts, count = 0, fixed = 0;
    double candidate_area = 0;
    uint8_t *core = ARENA_CALLOC(arena, nc, 1);
    uint8_t *retained = ARENA_CALLOC(arena, nc, 1);
    AsmRun trial = run;
    trial.charts = ARENA_ALLOC(arena, nc*sizeof(AsmChart));
    memcpy(trial.charts, run.charts, nc*sizeof(AsmChart));
    trial.rels = ARENA_ALLOC(arena, run.n_rels*sizeof(AsmRelation));
    memcpy(trial.rels, run.rels, run.n_rels*sizeof(AsmRelation));
    for (size_t c = 0; c < nc; c++) {
        AsmChart *ch = trial.charts+c;
        if (AsmChart_registered(ch)) {
            retained[c] = 1; fixed++; ch->component = 0;
        } else if (AsmChart_in_layout(ch) && ch->component >= 0 &&
                   (component < 0 || ch->component == component) && !ch->placed_uv) {
            if (ch->component == INT_MAX) goto done;
            core[c] = 1; count++; candidate_area += ch->area3d;
            ch->component = component < 0 ? ch->component+1 : 1;
            ch->placed = 1; ch->placement_state = ASM_PLACE_NONE;
            ch->uv = ARENA_ALLOC(arena, 2*ch->nv*sizeof(float));
            memcpy(ch->uv, run.charts[c].uv, 2*ch->nv*sizeof(float));
        } else { ch->flags |= ASM_CHART_EXTRAS; ch->component = -1; }
    }
    if (!count || !fixed) {
        fprintf(stderr, "[place gate case] no missing component %d or no fixed material\n", component);
        goto done;
    }
    ves_mkdir(output);
    AsmPlaceOpts local = *opts; local.diag_dir = output;
    AsmPlaceStats stats;
    fprintf(stderr, "[place gate case] component %d: %zu charts, %.9g area, %zu fixed charts, diagnostic policy %d\n",
            component, count, candidate_area, fixed, policy);
    if (apl_run(&trial, &local, conflict, &stats, retained, policy, seconds)) goto done;
    size_t proposed = 0;
    for (size_t c = 0; c < nc; c++) {
        if (retained[c]) {
            AsmChart restored = trial.charts[c]; restored.component = run.charts[c].component;
            if (memcmp(&restored, run.charts+c, sizeof restored)) {
                fprintf(stderr, "[place gate case] fixed chart %zu changed; refusing output\n", c);
                goto done;
            }
        } else if (core[c] && AsmChart_registered(trial.charts+c)) proposed++;
    }
    if (component >= 0 && proposed && proposed != count) goto done;
    /* Restore the full source inventory, including every omitted component.
     * Only a complete candidate's native proposal enters the audit copy. */
    if (proposed) {
        if (policy == 4) for (size_t r = 0; r < run.n_rels; r++) run.rels[r].continuity |= trial.rels[r].continuity & ASM_CONT_REQUIRED;
        int32_t primary = -1;
        for (size_t c = 0; c < nc; c++) if (retained[c]) { primary = run.charts[c].component; break; }
        for (size_t c = 0; c < nc; c++) if (core[c] && AsmChart_registered(trial.charts+c)) {
            int32_t original_group = run.charts[c].component;
            run.charts[c] = trial.charts[c];
            run.charts[c].component = primary;
            run.charts[c].placement_group = original_group;
        }
    }
    char path[2048];
    AsmAuditStats audit = {0};
    if (proposed) {
        snprintf(path, sizeof path, "%s/proposal.asr", output);
        if (AsmStore_write_run(path, &run) || AsmAudit_checkpoint(&run, output, &audit)) goto done;
        AsmChart *display = ARENA_ALLOC(arena,nc*sizeof *display);
        memcpy(display,run.charts,nc*sizeof *display);
        for (size_t c = 0; c < nc; c++) {
            display[c].placed = AsmChart_registered(display+c); display[c].component = 0;
        }
        snprintf(path,sizeof path,"%s/proposal.png",output);
        if (AsmReport_layout_png(arena,path,display,nc,NULL,0,1,8192,1)) goto done;
    }
    snprintf(path, sizeof path, "%s/placement_gate_case.json", output);
    FILE *fp = fopen(path, "wb");
    if (!fp) goto done;
    int wrote = fprintf(fp,
        "{\n  \"schema\":\"placement-gate-case-v1\",\n  \"diagnostic_only\":true,\n"
        "  \"component\":%d,\n  \"axis_policy\":%d,\n  \"uv_first_step\":%s,\n  \"candidate_charts\":%zu,\n"
        "  \"strict_candidate_certificate\":%s,\n"
        "  \"candidate_area\":%.17g,\n  \"proposed_charts\":%zu,\n  \"fixed_charts\":%zu,\n"
        "  \"placement_seconds\":%.9g,\n  \"wall_seconds\":%.9g,\n"
        "  \"sweep_budget_seconds\":%.9g,\n  \"budget_exhausted\":%s,\n"
        "  \"proposal_audited\":%s,\n  \"geometry_qualified\":%s\n}\n",
        component, policy <= 2 ? policy : 0, policy >= 3 ? "true" : "false", count, policy == 4 ? "true" : "false", candidate_area, proposed, fixed, stats.sec, ves_clock_sec()-started,
        seconds, stats.budget_exhausted ? "true" : "false",
        proposed ? "true" : "false", audit.geometry_qualified ? "true" : "false") >= 0;
    if (fclose(fp)) wrote = 0;
    if (!wrote) goto done;
    fprintf(stderr, "[place gate case] component %d: %zu/%zu charts proposed; %.3f s total; diagnostic only\n",
            component, proposed, count, ves_clock_sec()-started);
    result = 0;
done:
    Arena_dispose(&arena);
    return result;
}
