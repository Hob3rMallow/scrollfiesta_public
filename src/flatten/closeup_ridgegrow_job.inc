static int crg_run(const char *job_path)
{
    double t0 = ves_clock_sec();
    Arena_T arena = Arena_new();
    const JsonValue *j = NULL, *bay = NULL, *rb = NULL, *xcl = NULL, *interior = NULL, *close_spec = NULL, *lay = NULL, *more_bays = NULL;
    CrgLay lay_out;
    const char *id = NULL, *out = NULL, *surf = NULL, *ridge = NULL, *err = NULL;
    double box[4], seed[2], xbox[4] = { 0.0, 0.0, 0.0, 0.0 }, xseed[2] = { 0.0, 0.0 };
    int close_cells = 4, q = 0, rc = 1, exterior = 0, holes = 0, near_rim = 0, seal_cells = 0, facing_cells = 0;
    double margin = 0.0, max_out = 0.0;
    char path[2300];
    MeshBinData m;
    uint8_t *attr = NULL, *data = NULL, *cov0 = NULL, *footprint = NULL;
    int32_t *chart = NULL;
    double *uv = NULL, *uv_all = NULL;
    size_t nv_all = 0, nf_all = 0;
    float *verts_all = NULL;          /* with "lay": the surface as it came (the stripped faces' cells are kept where nothing is laid) */
    int32_t *faces_all = NULL;
    uint8_t *data_all = NULL, *attr_all = NULL;
    CloseupRidgegrowOpts o;
    CloseupRidgegrowGrid g;
    CloseupRidgegrowStats st;
    CloseupRidgegrowBridgeStats bst;
    CloseupRidgegrowCleanStats cst;
    CloseupRidgegrowCloseStats cls;
    uint8_t *released = NULL, *before_close = NULL, *snapped = NULL, *flat_state = NULL;
    float *flat_pos = NULL;
    int32_t *flat_ring = NULL;
    float *snap_pos = NULL;
    int32_t *snap_ring = NULL;
    CrgJumpKeep jump_keep;
    CrgRef kref;             /* "accepted_reference": the accepted close-up's own surface, loaded once */
    int kref_ok = 0;
    double snap_ratio = (double)SHEET_LAY_JUMP_RATIO;   /* the snap's cells stay where regular: by the flat rule's ratio with "flat" */
    int closing = 0, close_rc = 0, include_interior = 0;
    int32_t refill = 0;      /* "refill_from_chart": vertices of this chart or a later one are an earlier fill, laid again */
    int32_t refill_keep[32]; /* "refill_keep_charts": charts at or past it that stay as they are -- the rim cells of an earlier
                              * round's closing, measured cells of the accepted surface meshed again (state 5, chart "rim_label") */
    size_t n_refill_keep = 0;
    int keep_fill = 0;       /* "keep_fill": an earlier fill's measured vertices stay where they were flattened (crg_vertex_stays) */
    size_t kept_fill = 0;
    double relax = 0.0;
    CrgBand band;
    size_t nbay = 0, v = 0, pnv = 0, pnf = 0, nexcl = 0;
    float *pv = NULL;
    double *puv = NULL;
    int32_t *pf = NULL;
    memset(&lay_out, 0, sizeof lay_out); memset(&jump_keep, 0, sizeof jump_keep); memset(&kref, 0, sizeof kref);
    memset(&m, 0, sizeof m); memset(&g, 0, sizeof g); memset(&st, 0, sizeof st); memset(&band, 0, sizeof band); memset(&bst, 0, sizeof bst); memset(&cst, 0, sizeof cst); memset(&cls, 0, sizeof cls);
#ifdef _OPENMP
    for (q = 0; q < CRG_LOCKS; q++) omp_init_lock(&band.locks[q]);
#endif
    j = Json_parse_file(arena, job_path, &err);
    if (!j) { fprintf(stderr, "ERROR: %s (%s)\n", job_path, err ? err : "?"); goto out; }
    id = Json_as_string(Json_object_get(j, "id")); out = Json_as_string(Json_object_get(j, "out_dir"));
    surf = Json_as_string(Json_object_get(j, "surface")); ridge = Json_as_string(Json_object_get(j, "ridge"));
    rb = Json_object_get(j, "ridge_box_zyx"); bay = Json_object_get(j, "bay");
    exterior = Json_as_bool(Json_object_get(j, "exterior"), 0);   /* grow outward: the target is the canvas's exterior */
    margin = Json_member_double(j, "margin_px", 0.0);             /* the raster's room past the surface's uv box */
    xcl = Json_object_get(j, "exclude");                           /* exterior only: a bay {box, seed} kept empty */
    if (xcl && (!exterior || Json_array_len(Json_object_get(xcl, "box")) != 4 || Json_array_len(Json_object_get(xcl, "seed")) != 2)) {
        fprintf(stderr, "ERROR: %s: \"exclude\" needs \"exterior\" and {box[4], seed[2]}\n", job_path); goto out;
    }
    for (q = 0; q < 4 && xcl; q++) xbox[q] = Json_as_double(Json_array_get(Json_object_get(xcl, "box"), (size_t)q), 0.0);
    for (q = 0; q < 2 && xcl; q++) xseed[q] = Json_as_double(Json_array_get(Json_object_get(xcl, "seed"), (size_t)q), 0.0);
    max_out = Json_member_double(j, "max_out_px", 0.0);           /* exterior only: the target's reach from the coverage */
    interior = Json_object_get(j, "interior");                    /* the holes and cracks the surface encloses */
    include_interior = Json_as_bool(Json_object_get(j, "include_interior"), 0);
    close_spec = Json_object_get(j, "closing");
    refill = (int32_t)Json_member_double(j, "refill_from_chart", 0.0);
    keep_fill = Json_as_bool(Json_object_get(j, "keep_fill"), 0);
    {
        const JsonValue *kc = Json_object_get(j, "refill_keep_charts");
        if (Json_array_len(kc) > sizeof refill_keep / sizeof refill_keep[0]) {
            fprintf(stderr, "ERROR: %s: \"refill_keep_charts\" holds at most %zu charts\n", job_path, sizeof refill_keep / sizeof refill_keep[0]); goto out;
        }
        for (n_refill_keep = 0; n_refill_keep < Json_array_len(kc); n_refill_keep++)
            refill_keep[n_refill_keep] = (int32_t)Json_as_double(Json_array_get(kc, n_refill_keep), -1.0);
    }
    lay = Json_object_get(j, "lay");                              /* the target laid at once from a sheet cut (sheet_lay.h) */
    if (!close_spec && interior && Json_as_bool(Json_object_get(interior, "close"), 0)) close_spec = interior;
    if (interior && (exterior || bay || xcl || max_out > 0.0 || Json_as_bool(Json_object_get(j, "near"), 0))) {
        fprintf(stderr, "ERROR: %s: \"interior\" stands alone (no \"bay\", \"exterior\", \"near\", \"exclude\" or \"max_out_px\")\n", job_path); goto out;
    }
    near_rim = Json_as_bool(Json_object_get(j, "near"), 0);            /* every empty cell within max_out_px of the surface */
    if (near_rim && (exterior || bay || xcl || !(max_out > 0.0) || !(margin > 0.0))) {
        fprintf(stderr, "ERROR: %s: \"near\" takes \"max_out_px\" and \"margin_px\", and no \"bay\", \"exterior\" or \"exclude\"\n", job_path); goto out;
    }
    if (max_out > 0.0 && !exterior && !near_rim) { fprintf(stderr, "ERROR: %s: \"max_out_px\" needs \"exterior\" or \"near\"\n", job_path); goto out; }
    if (!id || !out || !surf || !ridge || Json_array_len(rb) != 6 || (!exterior && !near_rim && !interior && (!bay || Json_array_len(Json_object_get(bay, "box")) != 4 ||
        Json_array_len(Json_object_get(bay, "seed")) != 2)) || (exterior && !(margin > 0.0))) { fprintf(stderr, "ERROR: %s: id, out_dir, surface, ridge, ridge_box_zyx[6], bay{box[4], seed[2]}\n", job_path); goto out; }
    for (q = 0; q < 6; q++) band.box[q] = (long)Json_as_double(Json_array_get(rb, (size_t)q), 0.0);
    for (q = 0; q < 4; q++) box[q] = 0.0;
    seed[0] = seed[1] = 0.0;
    for (q = 0; q < 4 && !exterior && !near_rim && !interior; q++) box[q] = Json_as_double(Json_array_get(Json_object_get(bay, "box"), (size_t)q), 0.0);
    for (q = 0; q < 2 && !exterior && !near_rim && !interior; q++) seed[q] = Json_as_double(Json_array_get(Json_object_get(bay, "seed"), (size_t)q), 0.0);
    close_cells = (int)Json_member_double(j, "close_cells", 4.0);
    for (q = 0; q < 3; q++) {
        band.n[q] = (band.box[2 * q + 1] - band.box[2 * q]) / CRG_CUBE;
        if (band.n[q] <= 0 || band.box[2 * q] % CRG_CUBE) { fprintf(stderr, "ERROR: ridge_box_zyx must be whole cubes\n"); goto out; }
    }
    band.dir = ridge;
    band.cubes = (uint8_t **)calloc((size_t)(band.n[0] * band.n[1] * band.n[2]), sizeof *band.cubes);
    if (!band.cubes) goto out;
    ves_mkdir(out);
    snprintf(path, sizeof path, "%s_surface.vmesh", surf);
    if (MeshBin_read_precise_malloc(path, &m) != 0 || (m.uv == NULL && m.uv64 == NULL)) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
    snprintf(path, sizeof path, "%s_surface_attr.u8", surf); attr = (uint8_t *)crg_read(path, m.nv);
    snprintf(path, sizeof path, "%s_surface_chart.i32", surf); chart = (int32_t *)crg_read(path, m.nv * sizeof *chart);
    uv = (double *)malloc(m.nv * 2 * sizeof *uv); data = (uint8_t *)malloc(m.nv);
    if (!attr || !chart || !uv || !data) { fprintf(stderr, "ERROR: %s: attr / chart\n", surf); goto out; }
    for (v = 0; v < m.nv; v++) {
        uv[2 * v] = MeshBin_uv(&m, 2 * v); uv[2 * v + 1] = MeshBin_uv(&m, 2 * v + 1);
        {
            int earlier = 0;
            data[v] = (uint8_t)crg_vertex_stays(attr[v], chart[v], refill, refill_keep, n_refill_keep, keep_fill, &earlier);
            kept_fill += (size_t)earlier;
        }
    }
    if (keep_fill)
        fprintf(stderr, "[closeup_ridgegrow] keep_fill: %zu measured vertices of earlier rounds' fill stay where the flattening put them (known cells: "
                        "the cut's patches under them are pinned there); only what is still missing is laid\n", kept_fill);
    {   /* "accepted_reference": the accepted close-up's own surface.  A measured vertex that is no earlier fill and lies on no
         * measured face of it is not accepted papyrus: it goes with the fill */
        const char *refstem = Json_as_string(Json_object_get(j, "accepted_reference"));
        if (refstem) {
            if (crg_ref_load(refstem, 16.0, &kref) != 0) { fprintf(stderr, "ERROR: %s: the accepted reference (surface, attr, or memory)\n", refstem); goto out; }
            kref_ok = 1;
            for (v = 0; v < m.nv; v++) {
                const double pt[3] = { m.verts[3 * v], m.verts[3 * v + 1], m.verts[3 * v + 2] };
                if (!data[v]) continue;
                if (keep_fill && crg_is_refill(chart[v], refill, refill_keep, n_refill_keep)) continue;   /* an earlier fill that stays: no accepted papyrus */
                lay_out.ref_checked++;
                if (!crg_ref_on(&kref, pt, (double)SHEET_LAY_ACCEPTED_VOX)) { data[v] = 0; lay_out.ref_dropped++; }
            }
            fprintf(stderr, "[closeup_ridgegrow] accepted reference %s (%zu measured faces): %zu of the surface's %zu accepted vertices lie over %.1f "
                            "vox from every face of it: not accepted papyrus, stripped with the fill\n", refstem, kref.nf, lay_out.ref_dropped,
                    lay_out.ref_checked, (double)SHEET_LAY_ACCEPTED_VOX);
        }
    }
    if (Json_as_bool(Json_object_get(j, "strip_fill"), 0)) {
        const size_t nv0 = m.nv, nf0 = m.nf;
        uv_all = (double *)malloc((m.nv ? m.nv : 1) * 2 * sizeof *uv_all);     /* the footprint of the surface as it came */
        if (!uv_all) goto out;
        memcpy(uv_all, uv, m.nv * 2 * sizeof *uv_all);
        nv_all = m.nv;
        if (lay) {
            verts_all = (float *)malloc((m.nv ? m.nv : 1) * 3 * sizeof *verts_all); faces_all = (int32_t *)malloc((m.nf ? m.nf : 1) * 3 * sizeof *faces_all);
            data_all = (uint8_t *)malloc(m.nv ? m.nv : 1); attr_all = (uint8_t *)malloc(m.nv ? m.nv : 1);
            if (!verts_all || !faces_all || !data_all || !attr_all) goto out;
            memcpy(verts_all, m.verts, m.nv * 3 * sizeof *verts_all); memcpy(faces_all, m.faces, m.nf * 3 * sizeof *faces_all);
            memcpy(data_all, data, m.nv); memcpy(attr_all, attr, m.nv);
            nf_all = m.nf;
        }
        if (crg_strip_fill(m.verts, uv, attr, chart, data, &m.nv, m.faces, &m.nf, NULL) != 0) goto out;
        fprintf(stderr, "[closeup_ridgegrow] strip_fill: %zu of %zu vertices and %zu of %zu faces stay (faces of three data vertices)\n",
                m.nv, nv0, m.nf, nf0);
    }
    CloseupRidgegrowOpts_default(&o);
    crg_rules(Json_object_get(j, "rules"), &o);     /* optional: a job's rules over the defaults (the method among them) */
    if (CloseupRidgegrow_raster_guarded(m.verts, uv, m.nv, m.faces, m.nf, data, o.cell, margin,
                                        Json_member_double(j, "face_stretch", 0.0), &g) != 0) goto out;
    if (lay && faces_all && data_all) {   /* the accepted papyrus keeps its border with the fill (crg_keep_border) */
        lay_out.border_kept = crg_keep_border(&g, verts_all, uv_all, nv_all, faces_all, nf_all, data_all, (double)CLOSEUP_OBS_MAX_SCALE, kref_ok ? &kref : NULL,
                                              (double)SHEET_LAY_ACCEPTED_VOX, (double)SHEET_LAY_OVER_VOX, &lay_out.border_left);
        fprintf(stderr, "[closeup_ridgegrow] lay: %zu cells in faces that join the accepted papyrus to the earlier fill, nearer an accepted vertex, stay "
                        "known cells at the accepted close-up's own points (%zu left to be laid again: beyond its border, or outside the engine's gate)\n", lay_out.border_kept,
                lay_out.border_left);
    }
    if (Json_as_bool(Json_object_get(j, "canvas_bgrid"), 0)) {
        g.why = (uint8_t *)calloc(g.W * g.H, 1);
        if (!g.why) goto out;
    }
    holes = Json_as_bool(Json_object_get(j, "holes"), 0);   /* every hole of bay.box, connected or not (a second pass) */
    more_bays = Json_object_get(j, "more_bays");
    if (max_out > 0.0 || Json_array_len(more_bays) > 0) {   /* the raster's coverage, before the target replaces it */
        cov0 = (uint8_t *)malloc(g.W * g.H);
        if (!cov0) goto out;
        memcpy(cov0, g.target, g.W * g.H);
    }
    if ((interior || include_interior) && uv_all) {
        footprint = (uint8_t *)calloc(g.W * g.H, 1);
        if (!footprint) goto out;
        for (v = 0; v < nv_all; v++) {
            const double fi = floor((uv_all[2 * v] - g.u0) / g.cell), fj = floor((uv_all[2 * v + 1] - g.v0) / g.cell);
            if (fi >= 0.0 && fj >= 0.0 && fi < (double)g.W && fj < (double)g.H) footprint[(size_t)fj * g.W + (size_t)fi] = 1;
        }
    }
    if (interior) {   /* "seal_cells": the holes and cracks; "facing_cells": the bays whose shores face each other that near */
        seal_cells = (int)Json_member_double(interior, "seal_cells", 8.0);
        facing_cells = (int)Json_member_double(interior, "facing_cells", 0.0);
    }
    nbay = interior ? CloseupRidgegrow_target_interior_facing(&g, footprint, seal_cells, facing_cells)
         : near_rim ? CloseupRidgegrow_target_near(&g, cov0, close_cells, max_out)
         : exterior && xcl ? CloseupRidgegrow_target_exterior_except(&g, close_cells, box, seed, xbox, xseed, &nexcl)
         : exterior ? CloseupRidgegrow_target_exterior(&g, close_cells, box, seed)
         : holes ? CloseupRidgegrow_target_holes(&g, box, close_cells) : CloseupRidgegrow_target_bay(&g, box, seed, close_cells);
    fprintf(stderr, "[closeup_ridgegrow] canvas %zu x %zu cells of %.1f px; the bay %zu cells (%.2f M vox^2)\n", g.W, g.H, o.cell,
            nbay, (double)nbay * o.cell * o.cell / 1e6);
    if ((near_rim || interior) && nbay == (size_t)-1) goto out;
    if (max_out > 0.0 && nbay > 0 && !near_rim) {
        const size_t before = nbay;
        nbay = CloseupRidgegrow_target_within(&g, cov0, max_out);
        if (nbay == (size_t)-1) goto out;
        fprintf(stderr, "[closeup_ridgegrow] max_out_px %.0f: the target %zu -> %zu cells\n", max_out, before, nbay);
    }
    if (xcl) fprintf(stderr, "[closeup_ridgegrow] exclude: %zu exterior cells of the bay box [%.0f %.0f %.0f %.0f] (seed %.0f %.0f) kept empty\n",
                     nexcl, xbox[0], xbox[1], xbox[2], xbox[3], xseed[0], xseed[1]);
    if (xcl && Json_as_bool(Json_object_get(j, "include_bay"), 0)) {   /* the bay itself joins the bounded exterior */
        const size_t nn = g.W * g.H;
        uint8_t *keep = (uint8_t *)malloc(nn ? nn : 1);
        size_t k = 0, nb2 = 0, added = 0;
        if (!keep || !cov0) { free(keep); fprintf(stderr, "ERROR: \"include_bay\" needs \"max_out_px\" (the coverage is kept for it)\n"); goto out; }
        memcpy(keep, g.target, nn);
        memcpy(g.target, cov0, nn);
        nb2 = CloseupRidgegrow_target_bay(&g, xbox, xseed, close_cells);
        for (k = 0; k < nn; k++) { added += g.target[k] && !keep[k]; g.target[k] = (uint8_t)(g.target[k] | keep[k]); }
        free(keep);
        if (nb2 == 0) { fprintf(stderr, "ERROR: include_bay: the bay's seed lies on the surface or outside its box\n"); goto out; }
        nbay += added;
        fprintf(stderr, "[closeup_ridgegrow] include_bay: the bay's %zu cells (%zu target cells added) join the target: %zu cells\n", nb2, added, nbay);
    }
    if (Json_array_len(more_bays) > 0 && (bay || interior) && !exterior && !near_rim) {   /* further bays join the bay's target, or
                                                                                          * the interior's (a notch of the outline in a later
                                                                                          * round: from then on it is part of the surface) */
        const size_t nn = g.W * g.H;
        uint8_t *keep = (uint8_t *)malloc(nn ? nn : 1);
        size_t b = 0;
        if (!keep) goto out;
        for (b = 0; b < Json_array_len(more_bays); b++) {
            const JsonValue *mb = Json_array_get(more_bays, b);
            double mbox[4], mseed[2];
            size_t nb2 = 0, added = 0;
            if (Json_array_len(Json_object_get(mb, "box")) != 4 || Json_array_len(Json_object_get(mb, "seed")) != 2) {
                fprintf(stderr, "ERROR: %s: \"more_bays\" entries are {box[4], seed[2]}\n", job_path); free(keep); goto out;
            }
            for (q = 0; q < 4; q++) mbox[q] = Json_as_double(Json_array_get(Json_object_get(mb, "box"), (size_t)q), 0.0);
            for (q = 0; q < 2; q++) mseed[q] = Json_as_double(Json_array_get(Json_object_get(mb, "seed"), (size_t)q), 0.0);
            nb2 = crg_add_bay(&g, cov0, keep, mbox, mseed, close_cells, &added);
            if (nb2 == 0) { fprintf(stderr, "ERROR: more_bays[%zu]: its seed lies on the surface or outside its box\n", b); free(keep); goto out; }
            nbay += added;
            fprintf(stderr, "[closeup_ridgegrow] more_bays[%zu]: box [%.0f %.0f %.0f %.0f], %zu cells (%zu added): the target is %zu cells\n", b, mbox[0], mbox[1],
                    mbox[2], mbox[3], nb2, added, nbay);
        }
        free(keep);
    }
    if (include_interior && !interior) {
        nbay = CloseupRidgegrow_target_add_interior(&g, footprint, (int)Json_member_double(j, "interior_seal_cells", 8.0));
        if (nbay == SIZE_MAX) goto out;
        fprintf(stderr, "[closeup_ridgegrow] bay/exterior plus enclosed holes: %zu target cells\n", nbay);
    }
    if (nbay == 0) { fprintf(stderr, "ERROR: no requested empty target cells\n"); goto out; }
    if (lay) {
        if (crg_lay(arena, lay, surf, m.verts, data, m.nv, &g, &lay_out) != 0) goto out;
        if (faces_all) {
            crg_lay_keep(&g, verts_all, uv_all, nv_all, faces_all, nf_all, data_all, attr_all, Json_member_double(j, "face_stretch", 0.0), &lay_out);
            fprintf(stderr, "[closeup_ridgegrow] lay: %zu target cells it left empty keep the surface's own membrane; %zu target cells stay empty\n",
                    lay_out.kept_membrane, lay_out.left_empty);
        }
        st.grown = lay_out.lay.laid_measured;
    } else if (CloseupRidgegrow_run(&g, crg_band, &band, &o, &st) != 0) goto out;
    if (band.errors) { fprintf(stderr, "ERROR: %ld corrupt or unreadable ridge cubes; no outputs published\n", band.errors); goto out; }
    if (!lay) fprintf(stderr, "[closeup_ridgegrow] grown %zu cells = %.1f%% of the bay (%.2f M vox^2) in %zu rings, %zu of them seams between "
                    "fronts; evaluated %zu: no fit %zu, short steps %zu, long steps %zu, no band %zu, off the steps %zu, short advance "
                    "%zu, stacked %zu, lateral %zu, tilt %zu, ambiguous %zu, fused %zu, appeared %zu, ramp %zu; relaxed %zu (kept %zu); band cubes %ld loaded, %ld absent (%.1f s)%s\n",
            st.grown, 100.0 * (double)st.grown / (double)nbay, (double)st.grown * o.cell * o.cell / 1e6, st.rings, st.seams, st.evaluated,
            st.nofit, st.short_steps, st.long_steps, st.noband, st.metric, st.advance, st.stacked, st.lateral, st.tilt, st.ambiguous, st.fused, st.appeared, st.ramp, st.relaxed, st.relax_kept,
            band.loaded, band.absent, ves_clock_sec() - t0,
            o.method == 1 ? " [the ordered growth: 'rings' = cells placed; the refusal counts are what the empty cells last waited for]" : "");
    if (st.heal_cycles)
        fprintf(stderr, "[closeup_ridgegrow] healing: %zu cycles of %d relaxations; %zu grown at the first stall, %zu after\n",
                st.heal_cycles, CLOSEUP_RIDGEGROW_HEAL_ITERS, st.grown_before_heal, st.grown);
    if (CLOSEUP_RIDGEGROW_CLEAN && !lay) {    /* clean holes where the fill crossed layers (the user, 11-06 evening) */
        const double t1 = ves_clock_sec();
        if (CloseupRidgegrow_clean(&g, crg_band, &band, &cst) != 0) { fprintf(stderr, "ERROR: the clean step failed (memory)\n"); goto out; }
        fprintf(stderr, "[closeup_ridgegrow] clean: %zu grown cells more than %.0f deg off their layer removed, %zu then cut off from the "
                        "surface, %zu kept (%.1f s)\n", cst.tilted, CLOSEUP_RIDGEGROW_CLEAN_TILT_DEG, cst.cut_off, cst.kept, ves_clock_sec() - t1);
    }
    if (CLOSEUP_RIDGEGROW_BRIDGE && !lay) {   /* the cracks where growth fronts met (the user, 11-06 evening) */
        const double t1 = ves_clock_sec();
        if (CloseupRidgegrow_bridge(&g, crg_band, &band, (double)TIFXYZ_BRIDGE_CLOSE_VOX / o.cell, &bst) != 0) {
            fprintf(stderr, "ERROR: the crack bridge failed (no memory or a failed run count); nothing written\n");
            goto out;
        }
        fprintf(stderr, "[closeup_ridgegrow] cracks: the bridge of record (closing %.0f vox) found %zu enclosed + %zu notch cells in %zu "
                        "components (%zu unsolved); %zu bay cells bridged, %zu kept on the band, reverted %zu with no band within %.1f vox, "
                        "%zu at a layer step, %zu on papyrus laid elsewhere (%.1f s)\n", (double)TIFXYZ_BRIDGE_CLOSE_VOX,
                bst.candidates_enclosed, bst.candidates_notch, bst.components, bst.components_unsolved, bst.bridged_raw, bst.bridged,
                bst.no_band, CLOSEUP_RIDGEGROW_BRIDGE_SNAP, bst.layer, bst.stacked, ves_clock_sec() - t1);
    }
    if (band.errors) { fprintf(stderr, "ERROR: %ld corrupt or unreadable ridge cubes; no outputs published\n", band.errors); goto out; }
    closing = close_spec != NULL;
    if (closing) {   /* what the growth and the band's bridge left: closed, and relaxed (the user, 11-09 night) */
        const double t1 = ves_clock_sec();
        const double requested_rounds = Json_member_double(close_spec, "relax_rounds", 0.0);
        int rounds = 0;
        relax = Json_member_double(close_spec, "relax_slope", 0.0);
        if (!isfinite(requested_rounds) || requested_rounds < 0.0 || requested_rounds > INT_MAX || requested_rounds != floor(requested_rounds) ||
            !isfinite(relax) || relax < 0.0) { fprintf(stderr, "ERROR: invalid closing slope or work budget\n"); goto out; }
        rounds = (int)requested_rounds;
        if (!uv_all) { fprintf(stderr, "ERROR: %s: \"close\" needs \"strip_fill\" (every vertex left is measured papyrus)\n", job_path); goto out; }
        released = (uint8_t *)calloc(g.W * g.H, 1);
        if (!released) goto out;
        if (lay) {            /* what the lay laid at a step outside the engine's gate goes first, outright; then what holds no
                               * piece of surface with the sheet.  The closing spans the places */
            const int again = SHEET_LAY_AGAIN;
            size_t jump_pairs = 0, sweeps = 0, islands = 0, gone = 0;
            {   /* the accepted papyrus keeps its own points: a laid cell on the accepted close-up's surface is that papyrus laid again */
                if (kref_ok) {
                    lay_out.ref_back = crg_lay_reanchor(&g, &kref, (double)SHEET_LAY_ACCEPTED_VOX);
                    fprintf(stderr, "[closeup_ridgegrow] lay: %zu laid cells lie within %.1f vox of a measured face of the accepted close-up: they take "
                                    "its point back and are known cells at the patch's rim\n", lay_out.ref_back, (double)SHEET_LAY_ACCEPTED_VOX);
                }
            }
            gone = crg_release_jumps(&g, (double)SHEET_LAY_JUMP_RATIO, &jump_pairs, again ? &jump_keep : NULL);
            if (gone == SIZE_MAX) goto out;
            lay_out.jump_pairs = jump_pairs; lay_out.jump_released = gone;
            fprintf(stderr, "[closeup_ridgegrow] lay: %zu pairs of neighbours are over %.0f cells or under 1/%.0f of a cell apart in 3-D; %zu laid "
                            "cells at them are taken out\n", jump_pairs, (double)SHEET_LAY_JUMP_RATIO, (double)SHEET_LAY_JUMP_RATIO, gone);
            if (again) {      /* measured dead (SHEET_LAY_AGAIN): the leftovers again from their own rim */
                size_t back = 0;
                const int again_rc = crg_lay_again(&g, &lay_out);
                if (again_rc != 0) { fprintf(stderr, "ERROR: the second lay pass failed (%d)\n", again_rc); goto out; }
                back = crg_restore_jumps(&g, &jump_keep);
                lay_out.jump_restored = back;
                fprintf(stderr, "[closeup_ridgegrow] lay: the leftovers again from their own rim: %zu cells to lay, %zu laid (%zu on measured "
                                "geometry, %zu as membrane), %zu left; %zu of the cells taken out are put back as they were\n", lay_out.again.target,
                        lay_out.again.laid, lay_out.again.laid_measured, lay_out.again.laid_membrane, lay_out.again.left, back);
            }
            if (Json_as_bool(Json_object_get(j, "flat"), 0)) {   /* the last round: what does not lie flat is not laid */
                size_t fpairs = 0, foutline = 0;
                {   /* the laid cells as they are now: what the closing leaves open of them comes back (crg_flat_back) */
                    const size_t nc = g.W * g.H;
                    flat_state = (uint8_t *)malloc(nc ? nc : 1); flat_pos = (float *)malloc((nc ? nc : 1) * 3 * sizeof *flat_pos);
                    flat_ring = (int32_t *)calloc(nc ? nc : 1, sizeof *flat_ring);
                    if (!flat_state || !flat_pos || !flat_ring) goto out;
                    memcpy(flat_state, g.state, nc); memcpy(flat_pos, g.pos, nc * 3 * sizeof *flat_pos);
                    if (g.ring) memcpy(flat_ring, g.ring, nc * sizeof *flat_ring);
                }
                const int foutline_too = Json_as_bool(Json_object_get(j, "flat_outline"), 0);   /* ... at the outline too */
                const size_t fgone = crg_release_uneven(&g, (long)SHEET_LAY_LEVEL_CELLS, (double)SHEET_LAY_FLAT_RATIO, foutline_too, &fpairs, &foutline);
                if (fgone == SIZE_MAX) goto out;
                lay_out.flat_pairs = fpairs; lay_out.flat_released = fgone; lay_out.flat_outline = foutline;
                snap_ratio = (double)SHEET_LAY_FLAT_RATIO;
                lay_out.flat_outline_too = foutline_too;
                if (foutline_too) { free(flat_state); flat_state = NULL; }   /* what the closing leaves open stays open: the outline recedes */
                fprintf(stderr, "[closeup_ridgegrow] lay: flat: at the scale of +-%d cells %zu pairs of neighbours step over %.2f cells or under "
                                "1/%.2f of a cell; %zu laid cells at them are taken out where the sheet encloses them, %zu stay as laid at the "
                                "outline\n", (int)SHEET_LAY_LEVEL_CELLS, fpairs, (double)SHEET_LAY_FLAT_RATIO, (double)SHEET_LAY_FLAT_RATIO, fgone,
                        foutline);
            }
            islands = crg_release_islands(&g, &sweeps);
            if (islands == SIZE_MAX) goto out;
            lay_out.island_released = islands; lay_out.island_sweeps = sweeps;
            fprintf(stderr, "[closeup_ridgegrow] lay: %zu laid cells that hold no piece of surface with the sheet are taken out too (%zu sweeps)\n",
                    islands, sweeps);
        }
        if (lay) {            /* the state before the closing: its membranes are judged whole afterwards (crg_close_gate) */
            before_close = (uint8_t *)malloc(g.W * g.H);
            if (!before_close) goto out;
            memcpy(before_close, g.state, g.W * g.H);
        }
        close_rc = CloseupRidgegrow_close(&g, relax, rounds, released, &cls);
        if (close_rc < 0) {
            fprintf(stderr, "ERROR: the closing failed (no memory or a failed run count); nothing written\n");
            goto out;
        }
        fprintf(stderr, "[closeup_ridgegrow] closing: %zu interior cells were still empty; %zu membrane cells in %zu components (%zu "
                        "unsolved) after %d solves; relaxed to a slope of %.2f: %zu grown + %zu known cells released, %zu known cells at its rim meshed "
                        "again, pairs over the slope %zu at first, %zu at the end; membrane pairs' 3-D length per cell p50 %.2f p99 %.2f max %.2f (%.1f s)\n", cls.empty,
                cls.closed, cls.components, cls.components_unsolved, cls.rounds, relax, cls.released_grown, cls.released_known, cls.rim,
                cls.steep_first, cls.steep, cls.stretch_p50, cls.stretch_p99, cls.stretch_max, ves_clock_sec() - t1);
        if (before_close) {
            if (crg_close_gate(&g, before_close, (double)SHEET_LAY_CLOSE_EXCESS, &lay_out) != 0) goto out;
            fprintf(stderr, "[closeup_ridgegrow] lay: of the closing's %zu membranes %zu are reopened whole (each holds over %.2f%% of the sheet's %zu "
                            "cells more or less surface than its canvas; the largest %.0f cells; %zu cells) and %zu more for an empty cell beside "
                            "them (strips at the outline; %zu cells): %zu cells stay closed (the largest difference kept %.0f cells)\n",
                    lay_out.close_components, lay_out.close_reopened, 100.0 * (double)SHEET_LAY_CLOSE_EXCESS, lay_out.close_sheet_cells,
                    lay_out.close_excess_max, lay_out.close_cells_reopened, lay_out.close_open, lay_out.close_cells_open, lay_out.close_cells_kept,
                    lay_out.close_excess_kept);
            {
                const size_t back = crg_close_unrim(&g, before_close, released);
                cls.rim = back <= cls.rim ? cls.rim - back : 0;
                fprintf(stderr, "[closeup_ridgegrow] lay: %zu rim cells with no membrane left beside them are known cells again (their own faces "
                                "stay); %zu rim cells are meshed again\n", back, cls.rim);
            }
            if (flat_state) {   /* "flat": a cell taken out that the closing left open is laid again as it was; then one piece */
                size_t sweeps2 = 0, again2 = 0;
                const size_t back = crg_flat_back(&g, flat_state, flat_pos, flat_ring);
                again2 = crg_release_islands(&g, &sweeps2);
                if (again2 == SIZE_MAX) goto out;
                lay_out.flat_back = back; lay_out.flat_back_islands = again2;
                fprintf(stderr, "[closeup_ridgegrow] lay: flat: %zu cells the closing left open are laid again as they were; %zu of them hold no "
                                "piece of surface with the sheet and are taken out again\n", back, again2);
            }
            {   /* every cell as the closing left it: the snap's cells that are not regular are given back */
                const size_t nc = g.W * g.H;
                snap_pos = (float *)malloc((nc ? nc : 1) * 3 * sizeof *snap_pos); snap_ring = (int32_t *)calloc(nc ? nc : 1, sizeof *snap_ring);
                snapped = (uint8_t *)calloc(nc ? nc : 1, 1);
                if (!snap_pos || !snap_ring || !snapped) goto out;
                memcpy(snap_pos, g.pos, nc * 3 * sizeof *snap_pos);
                if (g.ring) memcpy(snap_ring, g.ring, nc * sizeof *snap_ring);
            }
            if (crg_lay_snap(&g, before_close, &lay_out) != 0) goto out;
            {
                const size_t nc = g.W * g.H;
                size_t c = 0, moved = 0;
                for (c = 0; c < nc; c++)
                    if (g.state[c] && memcmp(&g.pos[3 * c], &snap_pos[3 * c], 3 * sizeof *snap_pos) != 0) { snapped[c] = 1; moved++; }
                if (crg_snap_keep_regular(&g, snapped, snap_pos, snap_ring, snap_ratio, &lay_out.snap_back_step,
                                          &lay_out.snap_back_island) != 0) goto out;
                fprintf(stderr, "[closeup_ridgegrow] lay: of the %zu cells the snap moved, %zu are the membrane again for a step outside the "
                                "engine's gate and %zu for holding no piece of surface with the sheet\n", moved, lay_out.snap_back_step,
                        lay_out.snap_back_island);
            }
            fprintf(stderr, "[closeup_ridgegrow] lay: the closing's %zu membrane cells onto the cut: %zu on measured geometry, %zu on the cut alone "
                            "(membrane still), %zu with no cut within %.0f vox and %zu with no normal stay as they are; they moved p50 %.1f p99 %.1f "
                            "max %.1f vox\n", lay_out.snap.cells, lay_out.snap.measured, lay_out.snap.on_cut, lay_out.snap.no_cut, lay_out.opts.snap_vox,
                    lay_out.snap.no_normal, lay_out.snap.move_p50, lay_out.snap.move_p99, lay_out.snap.move_max);
            if (close_rc == 1 && crg_lay_close_done(&cls)) close_rc = 0;   /* cells it left empty are holes left, not an unfinished solve */
        }
        if (cls.released_known || cls.rim) {   /* the surface's own faces over the released and the rim cells go (every face whose
                                                * canvas box touches one: a face can cross a cell with no vertex in it): the patch
                                                * takes their place */
            const size_t nv0 = m.nv, nf0 = m.nf;
            uint8_t *drop = (uint8_t *)calloc(m.nf ? m.nf : 1, 1);
            size_t f = 0;
            int src = 0;
            if (!drop) goto out;
            for (f = 0; f < m.nf; f++) {
                const int32_t *F = &m.faces[3 * f];
                double lo[2] = { 1e300, 1e300 }, hi[2] = { -1e300, -1e300 };
                long ci = 0, cj = 0, i0 = 0, i1 = 0, j0 = 0, j1 = 0;
                int c = 0;
                if (F[0] < 0 || F[1] < 0 || F[2] < 0 || (size_t)F[0] >= m.nv || (size_t)F[1] >= m.nv || (size_t)F[2] >= m.nv) continue;
                for (c = 0; c < 3; c++) {
                    const double fu = uv[2 * (size_t)F[c]], fv = uv[2 * (size_t)F[c] + 1];
                    if (fu < lo[0]) lo[0] = fu;
                    if (fu > hi[0]) hi[0] = fu;
                    if (fv < lo[1]) lo[1] = fv;
                    if (fv > hi[1]) hi[1] = fv;
                }
                i0 = (long)floor((lo[0] - g.u0) / g.cell); i1 = (long)floor((hi[0] - g.u0) / g.cell);
                j0 = (long)floor((lo[1] - g.v0) / g.cell); j1 = (long)floor((hi[1] - g.v0) / g.cell);
                for (cj = j0; cj <= j1 && !drop[f]; cj++)
                    for (ci = i0; ci <= i1 && !drop[f]; ci++)
                        if (ci >= 0 && cj >= 0 && (size_t)ci < g.W && (size_t)cj < g.H && released[(size_t)cj * g.W + (size_t)ci]) drop[f] = 1;
            }
            src = crg_strip_fill(m.verts, uv, attr, chart, data, &m.nv, m.faces, &m.nf, drop);
            free(drop);
            if (src != 0) goto out;
            fprintf(stderr, "[closeup_ridgegrow] closing: %zu of %zu vertices and %zu of %zu faces of the surface stay (the rest lay over "
                            "released or rim cells)\n", m.nv, nv0, m.nf, nf0);
        }
    }
    if (lay && lay_out.seat_json && lay_out.seat_late) {   /* the seat after the release rules and the closing: only the surviving
                                                          * measured laid cells move (SheetLay_seat late) */
        if (crg_lay_seat(arena, lay_out.seat_json, &g, &lay_out, 1) != 0) goto out;
    }
    if (Json_as_bool(Json_object_get(j, "canvas_bgrid"), 0)) {   /* the canvas raster for analysis: <id>_canvas.bgrid (BAYGRID1: state 1
                                                                  * the surface, 2 grown, 3 bridged; ring) and <id>_canvas_why.u8 */
        snprintf(path, sizeof path, "%s/%s_canvas.bgrid", out, id);
        if (crg_bgrid_write(path, &g) != 0) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
        if (g.why) {
            snprintf(path, sizeof path, "%s/%s_canvas_why.u8", out, id);
            if (crg_write(path, g.why, g.W * g.H) != 0) { fprintf(stderr, "ERROR: %s\n", path); goto out; }
        }
    }
    if (CloseupRidgegrow_patch(&g, &pv, &puv, &pnv, &pf, &pnf) != 0) goto out;
    {   /* the surface + the patch */
        const size_t NV = m.nv + pnv, NF = m.nf + pnf;
        float *V = (float *)malloc(NV * 3 * sizeof *V);
        double *U = (double *)malloc(NV * 2 * sizeof *U);
        int32_t *F = (int32_t *)malloc(NF * 3 * sizeof *F), *C = (int32_t *)malloc(NV * sizeof *C), label = 0;
        uint8_t *A = (uint8_t *)malloc(NV);
        size_t k = 0;
        if (!V || !U || !F || !C || !A) { free(V); free(U); free(F); free(C); free(A); goto out; }
        memcpy(V, m.verts, m.nv * 3 * sizeof *V); memcpy(V + m.nv * 3, pv, pnv * 3 * sizeof *V);
        memcpy(U, uv, m.nv * 2 * sizeof *U); memcpy(U + m.nv * 2, puv, pnv * 2 * sizeof *U);
        memcpy(F, m.faces, m.nf * 3 * sizeof *F);
        for (k = 0; k < pnf * 3; k++) F[m.nf * 3 + k] = pf[k] + (int32_t)m.nv;
        for (k = 0; k < m.nv; k++) if (chart[k] > label) label = chart[k];
        label++;
        memcpy(C, chart, m.nv * sizeof *C);
        memcpy(A, attr, m.nv); memset(A + m.nv, 1, pnv);
        for (k = 0; k < pnv; k++) {   /* grown cells take `label`, bridged cracks label + 1 (provenance, and the metrics apart);
                                       * the closing's membrane is FILL of chart -1, as the engine's own */
            const double cu = (puv[2 * k] - g.u0) / g.cell, cv = (puv[2 * k + 1] - g.v0) / g.cell;
            const long ci = (long)floor(cu), cj = (long)floor(cv);
            const uint8_t cs = ci >= 0 && cj >= 0 && (size_t)ci < g.W && (size_t)cj < g.H ? g.state[(size_t)cj * g.W + (size_t)ci] : 0;
            C[m.nv + k] = cs == 4 ? -1 : cs == 3 ? label + 1 : cs == 5 ? label + 2 : label;   /* 5: the membrane's rim, measured cells meshed again */
            if (cs == 4) A[m.nv + k] = 2;   /* CLOSEUP_NODE_FILL */
        }
        snprintf(path, sizeof path, "%s/%s_surface.vmesh", out, id);
        if (MeshBin_write_uv64(path, V, NV, F, NF, U) != 0) { fprintf(stderr, "ERROR: %s\n", path); free(V); free(U); free(F); free(C); free(A); goto out; }
        snprintf(path, sizeof path, "%s/%s_surface_attr.u8", out, id);
        if (crg_write(path, A, NV) != 0) { free(V); free(U); free(F); free(C); free(A); goto out; }
        snprintf(path, sizeof path, "%s/%s_surface_chart.i32", out, id);
        if (crg_write(path, C, NV * sizeof *C) != 0) { free(V); free(U); free(F); free(C); free(A); goto out; }
        free(V); free(U); free(F); free(C); free(A);
        snprintf(path, sizeof path, "%s/%s_surface_report.json", out, id);
        {
            FILE *f = fopen(path, "wb");
            if (!f) goto out;
            fprintf(f, "{\n \"schema\": \"closeup-ridgegrow-v1\",\n \"id\": "); crg_jstr(f, id);
            fprintf(f, ",\n \"source_surface\": "); crg_jstr(f, surf);
            fprintf(f, ",\n \"ridge\": "); crg_jstr(f, ridge);
            fprintf(f, ",\n \"status\": \"%s\",\n \"accepted_surface\": false,\n \"include_interior\": %s",
                    close_rc ? "unfinished_closing" : "candidate", include_interior ? "true" : "false");
            fprintf(f, ",\n \"keep_fill\": %s,\n \"kept_fill_vertices\": %zu,\n \"kept_fill_from_chart\": %d", keep_fill ? "true" : "false", kept_fill,
                    keep_fill ? (int)refill : 0);
            fprintf(f, ",\n \"ridge_box_zyx\": [%ld, %ld, %ld, %ld, %ld, %ld],\n \"bay\": {\"box\": [%.3f, %.3f, %.3f, %.3f], \"seed\": [%.3f, %.3f], "
                       "\"close_cells\": %d, \"cells\": %zu, \"area_vox2\": %.0f, \"exterior\": %s, \"margin_px\": %.1f},\n",
                    band.box[0], band.box[1], band.box[2], band.box[3], band.box[4], band.box[5], box[0], box[1], box[2], box[3], seed[0],
                    seed[1], close_cells, nbay, (double)nbay * o.cell * o.cell, exterior ? "true" : "false", margin);
            if (xcl) fprintf(f, " \"exclude\": {\"box\": [%.1f, %.1f, %.1f, %.1f], \"seed\": [%.1f, %.1f], \"cells\": %zu},\n",
                             xbox[0], xbox[1], xbox[2], xbox[3], xseed[0], xseed[1], nexcl);
            if (interior) fprintf(f, " \"interior\": {\"seal_cells\": %d, \"facing_cells\": %d},\n", seal_cells, facing_cells);
            fprintf(f, " \"grown\": {\"cells\": %zu, \"share_of_bay\": %.4f, \"area_vox2\": %.0f, \"rings\": %zu, \"evaluated\": %zu, "
                       "\"no_fit\": %zu, \"short_steps\": %zu, \"long_steps\": %zu, \"no_band\": %zu, \"metric\": %zu, \"advance\": %zu, "
                       "\"stacked\": %zu, \"relaxed\": %zu, \"relax_kept\": %zu, \"seams\": %zu},\n", st.grown,
                    nbay ? (double)st.grown / (double)nbay : 0.0, (double)st.grown * o.cell * o.cell, st.rings, st.evaluated, st.nofit,
                    st.short_steps, st.long_steps, st.noband, st.metric, st.advance, st.stacked, st.relaxed, st.relax_kept, st.seams);
            /* every rule of the run (11-06: the bay runs' A/B switches were compile-time and their reports did not say which
             * were on) and what the fill is after the clean and the bridge (worms are counted per FILLED cell) */
            fprintf(f, " \"method\": %d, \"ordered\": {\"scan\": %.2f, \"disc\": %.2f, \"occ\": %.2f, \"valley\": %.2f, \"snap\": %.2f, "
                       "\"margin\": %.2f, \"margin_in\": %.2f, \"wide\": %.2f, \"appear\": %.2f, \"lateral\": %.2f, \"waiting\": {\"no_fit\": %zu, "
                       "\"no_band\": %zu, \"steps\": %zu, \"short_steps\": %zu, \"long_steps\": %zu, \"advance\": %zu, \"ambiguous\": %zu, "
                       "\"fused\": %zu, \"appeared\": %zu, \"ramp\": %zu}, \"ramp\": %.2f, \"ramp_keep\": %.2f},\n", o.method, o.ord_scan, o.ord_disc, o.ord_occ, o.ord_valley, o.ord_snap,
                    o.ord_margin, o.ord_margin_in, o.ord_wide, o.ord_appear, o.lateral, st.nofit, st.noband, st.metric, st.short_steps,
                    st.long_steps, st.advance, st.ambiguous, st.fused, st.appeared, st.ramp, o.ord_ramp, o.ord_ramp_keep);
            fprintf(f, " \"rules\": {\"seams\": %d, \"heal_cycles\": %d, \"heal_iters\": %d, \"heal_cycles_run\": %zu, \"grown_before_heal\": %zu, "
                       "\"tilt_deg\": %.2f, \"tilt_radius\": %.2f, \"snap_normal\": %.2f, \"lateral_layer\": %.2f, \"subvox\": %.2f, "
                       "\"step_tol\": %.2f, \"advance\": %.2f, \"stack_vox\": %.2f, \"stack_cells\": %d, \"ambig_vox\": %.2f, \"fused_vox\": %.2f, "
                       "\"retry_gaps\": %d, \"clean\": %d, \"clean_tilt_deg\": %.2f, \"bridge\": %d, \"bridge_snap\": %.2f, \"bridge_layer\": %.2f, "
                       "\"bridge_step\": %.2f, \"patch_max_edge\": %.2f},\n",
                    (int)CLOSEUP_RIDGEGROW_SEAMS, (int)CLOSEUP_RIDGEGROW_HEAL_CYCLES, (int)CLOSEUP_RIDGEGROW_HEAL_ITERS, st.heal_cycles,
                    st.grown_before_heal, (double)CLOSEUP_RIDGEGROW_TILT_DEG, (double)CLOSEUP_RIDGEGROW_TILT_RADIUS,
                    (double)CLOSEUP_RIDGEGROW_SNAP_NORMAL, (double)CLOSEUP_RIDGEGROW_LATERAL_LAYER, (double)CLOSEUP_RIDGEGROW_SUBVOX,
                    (double)CLOSEUP_RIDGEGROW_STEP_TOL, (double)CLOSEUP_RIDGEGROW_ADVANCE, (double)CLOSEUP_RIDGEGROW_STACK_VOX,
                    (int)CLOSEUP_RIDGEGROW_STACK_CELLS, (double)CLOSEUP_RIDGEGROW_AMBIG_VOX, (double)CLOSEUP_RIDGEGROW_FUSED_VOX,
                    (int)CLOSEUP_RIDGEGROW_RETRY_GAPS, (int)CLOSEUP_RIDGEGROW_CLEAN, (double)CLOSEUP_RIDGEGROW_CLEAN_TILT_DEG,
                    (int)CLOSEUP_RIDGEGROW_BRIDGE, (double)CLOSEUP_RIDGEGROW_BRIDGE_SNAP, (double)CLOSEUP_RIDGEGROW_BRIDGE_LAYER,
                    (double)CLOSEUP_RIDGEGROW_BRIDGE_STEP, (double)CLOSEUP_RIDGEGROW_PATCH_MAX_EDGE);
            if (lay_out.on) {
                const SheetLayStats *L = &lay_out.lay;
                fprintf(f, " \"lay\": {\"cut_job\": "); crg_jstr(f, lay_out.cut_job);
                fprintf(f, ", \"sides\": "); crg_jstr(f, lay_out.side_path);
                fprintf(f, ", \"geometry\": "); crg_jstr(f, lay_out.geometry);
                if (Json_as_string(Json_object_get(j, "accepted_reference"))) {   /* --cgrid reads it: the accepted papyrus keeps its own points */
                    fprintf(f, ", \"accepted_reference_stem\": "); crg_jstr(f, Json_as_string(Json_object_get(j, "accepted_reference")));
                }
                if (Json_as_bool(Json_object_get(j, "islands_out"), 0))   /* --cgrid reads it: the lattice holds one piece */
                    fprintf(f, ", \"islands_out\": 1");
                fprintf(f, ",\n  \"mesh\": {\"block\": %d, \"cubes_cut\": %zu, \"cubes_meshed\": %zu, \"faces\": %zu, \"patches\": %zu, \"patches_bare\": %zu, "
                           "\"triangles\": %zu, \"triangles_twice\": %zu, \"area_vox2\": %.0f, \"pieces\": %zu, \"euler\": %ld, \"border_edges\": %zu, "
                           "\"bad_edges\": %zu, \"corners_patch_twice\": %zu, \"open_face_edges\": %zu},\n", lay_out.block, lay_out.cubes_cut,
                        lay_out.cubes_roi, lay_out.mesh.faces, lay_out.mesh.patches, lay_out.mesh.patches_bare, lay_out.mesh.triangles,
                        lay_out.mesh.triangles_twice, lay_out.area, lay_out.pieces, lay_out.euler, lay_out.mesh.edges_border, lay_out.mesh.edges_bad,
                        lay_out.mesh.polygons_repeat, lay_out.mesh.open_edges);
                fprintf(f, "  \"rules\": {\"on_vox\": %.2f, \"on_share\": %.2f, \"spread_px\": %.1f, \"mouth_cells\": %d, \"conformal\": %d, \"thin\": %.3f, \"fat\": %.1f, "
                           "\"lay_turned\": %d, \"reach_vox\": %.2f, \"near_vox\": %.2f, \"mouth_shore_cells\": %d, \"mouth_way_max\": %.2f, \"mouth_rim_px\": %.1f, "
                           "\"mouth_rim_reach\": %.2f, \"mouth_depth\": %d, \"guided\": %d, \"guide_tear\": %.3f},\n", lay_out.opts.on_vox, lay_out.opts.on_share, lay_out.opts.spread_px,
                        lay_out.opts.mouth_cells, lay_out.opts.conformal, lay_out.opts.thin, lay_out.opts.fat, lay_out.opts.turned, lay_out.opts.reach_vox,
                        lay_out.opts.near_vox, lay_out.opts.mouth_shore, lay_out.opts.mouth_way_max, lay_out.opts.mouth_rim_px, lay_out.opts.mouth_rim_reach,
                        lay_out.opts.mouth_depth, lay_out.opts.guided, lay_out.opts.guide_tear);
                fprintf(f, "  \"known\": %zu, \"target\": %zu, \"faces_on_sheet\": %zu, \"pinned\": %zu, \"pinned_twice\": %zu, \"openings\": %zu, "
                           "\"openings_closed\": %zu, \"openings_refused\": %zu, \"openings_no_rim\": %zu, \"opening_patches\": %zu, \"solved\": %zu, \"adrift\": %zu, \"triangles\": %zu, \"thin\": %zu, "
                           "\"fat\": %zu, \"turned\": %zu,\n", L->known, L->target, L->faces_on, L->pinned, L->pinned_twice, L->mouths, L->mouths_closed,
                        L->mouths_refused, L->mouths_no_rim, L->mouth_vertices, L->solved, L->adrift, L->triangles, L->thin, L->fat, L->flipped);
                fprintf(f, "  \"guide\": {\"rim_patches\": %zu, \"rim_refused\": %zu, \"free_patches\": %zu, \"turn_mean_deg\": %.3f, "
                           "\"turn_max_deg\": %.3f, \"off_target\": %zu, \"torn_triangles\": %zu, \"triangles_left_out\": %zu, \"stacked_patches\": %zu, \"closing_patches\": %zu},\n", L->guide_rim,
                        L->guide_rim_refused, L->guide_free, L->guide_turn_mean, L->guide_turn_max, L->guide_dropped, L->guide_torn, L->guide_cut, L->guide_behind,
                        L->guide_under);
                fprintf(f, "  \"continuity\": {\"on\": %d, \"link_vox\": %.2f, \"seed_vox\": %.2f, \"reach_vox\": %.2f, \"beside_the_sheet\": %zu, "
                           "\"by_a_neighbour\": %zu, \"from_the_field\": %zu, \"refused\": %zu, \"refused_gap_mean_vox\": %.3f, \"no_face\": %zu},\n",
                        L->cont, lay_out.opts.link_vox, lay_out.opts.seed_vox, lay_out.opts.cont_reach_vox, L->cont_rim, L->cont_linked,
                        L->cont_field, L->cont_refused, L->cont_refused_gap, L->cont_bare);
                fprintf(f, "  \"seat\": {\"on\": %d, \"late\": %d, \"inward\": %d, \"passes\": %d, \"ramp_vox\": %.1f, \"chunks\": %zu, \"accepted_cells_held\": %zu, "
                           "\"laid_cells_seated\": %zu, \"accepted_from_face_vox\": %.3f, \"move_p01\": %.3f, \"move_p50\": %.3f, \"move_p99\": %.3f, "
                           "\"move_abs_mean\": %.3f, \"last_pass_move_abs_mean\": %.3f, \"rays\": %zu, \"rays_with_the_face\": %zu, \"seconds\": %.1f},\n",
                        lay_out.seat_on, lay_out.seat_late, lay_out.seat_inward, lay_out.seat_fine, lay_out.seat_ramp, lay_out.seat_chunks, lay_out.seat.frozen,
                        lay_out.seat.moved, lay_out.seat.inset, lay_out.seat.move_p01, lay_out.seat.move_p50, lay_out.seat.move_p99,
                        lay_out.seat.move_abs_mean, lay_out.seat.fine_move_abs_mean, lay_out.seat.rays, lay_out.seat.rays_face, lay_out.seat.seconds);
                fprintf(f, "  \"laid\": %zu, \"laid_measured\": %zu, \"laid_membrane\": %zu, \"laid_turned\": %zu, \"left\": %zu, \"by_normal\": %zu, "
                           "\"by_nearest\": %zu, \"geometry_faces\": %zu, \"step_p01\": %.3f, \"step_p50\": %.3f, \"step_p99\": %.3f, "
                           "\"steps_under_half\": %.6f, \"steps_over_double\": %.6f, \"kept_membrane\": %zu, \"left_empty\": %zu, \"close_gate\": {\"share_of_sheet\": %.5f, \"sheet_cells\": %zu, \"closed\": %zu, \"reopened\": %zu, \"cells_kept\": %zu, \"cells_reopened\": %zu, \"open\": %zu, \"cells_open\": %zu, \"excess_max_cells\": %.1f, \"excess_kept_cells\": %.1f}, \"jumps\": {\"ratio\": %.1f, \"pairs\": %zu, \"released\": %zu, \"put_back\": %zu}, \"islands\": {\"released\": %zu, \"sweeps\": %zu}, \"flat\": {\"cells\": %d, \"ratio\": %.2f, \"outline_too\": %d, \"pairs\": %zu, \"released\": %zu, \"at_outline\": %zu, \"laid_again\": %zu, \"islands_again\": %zu, \"snap_ratio\": %.2f}, \"accepted_reference\": {\"checked\": %zu, \"off_surface\": %zu, \"vox\": %.1f, \"laid_cells_given_back\": %zu, \"border_kept\": %zu, \"border_left\": %zu}, \"snap_back\": {\"step\": %zu, \"island\": %zu}, \"again\": {\"target\": %zu, \"laid\": %zu, \"laid_measured\": %zu, \"left\": %zu}, \"snap\": {\"cells\": %zu, \"measured\": %zu, \"on_cut\": %zu, \"no_cut\": %zu, \"no_normal\": %zu, \"snap_vox\": %.1f, \"move_p50\": %.2f, \"move_p99\": %.2f, \"move_max\": %.2f}, \"seconds\": %.1f},\n", L->laid, L->laid_measured,
                        L->laid_membrane, L->laid_flipped, L->left, L->by_ray, L->by_near, lay_out.geometry_faces, L->stretch_p01, L->stretch_p50,
                        L->stretch_p99, L->stretch_low, L->stretch_high, lay_out.kept_membrane, lay_out.left_empty, (double)SHEET_LAY_CLOSE_EXCESS, lay_out.close_sheet_cells,
                        lay_out.close_components, lay_out.close_reopened, lay_out.close_cells_kept, lay_out.close_cells_reopened, lay_out.close_open,
                        lay_out.close_cells_open, lay_out.close_excess_max, lay_out.close_excess_kept, (double)SHEET_LAY_JUMP_RATIO, lay_out.jump_pairs,
                        lay_out.jump_released, lay_out.jump_restored, lay_out.island_released, lay_out.island_sweeps, (int)SHEET_LAY_LEVEL_CELLS, (double)SHEET_LAY_FLAT_RATIO, lay_out.flat_outline_too,
                        lay_out.flat_pairs, lay_out.flat_released, lay_out.flat_outline, lay_out.flat_back, lay_out.flat_back_islands, snap_ratio, lay_out.ref_checked, lay_out.ref_dropped, (double)SHEET_LAY_ACCEPTED_VOX, lay_out.ref_back, lay_out.border_kept, lay_out.border_left, lay_out.snap_back_step,
                        lay_out.snap_back_island,
                        lay_out.again.target, lay_out.again.laid, lay_out.again.laid_measured, lay_out.again.left,
                        lay_out.snap.cells, lay_out.snap.measured,
                        lay_out.snap.on_cut, lay_out.snap.no_cut, lay_out.snap.no_normal, lay_out.opts.snap_vox, lay_out.snap.move_p50, lay_out.snap.move_p99,
                        lay_out.snap.move_max, L->seconds);
            }
            {
                size_t grown_kept = 0, bridged_kept = 0, membrane = 0, target_now = 0;
                for (size_t cell_id = 0; cell_id < g.W * g.H; cell_id++) {
                    grown_kept += g.state[cell_id] == 2;
                    bridged_kept += g.state[cell_id] == 3;
                    membrane += g.state[cell_id] == 4;
                    target_now += g.target[cell_id] != 0;
                }
                const size_t filled = grown_kept + bridged_kept + membrane;
                fprintf(f, " \"clean\": {\"tilted\": %zu, \"cut_off\": %zu, \"kept\": %zu},\n"
                           " \"filled\": {\"grown_kept\": %zu, \"bridged_kept\": %zu, \"membrane\": %zu, \"cells\": %zu, \"target\": %zu, \"share_of_target\": %.4f},\n",
                        cst.tilted, cst.cut_off, cst.kept, grown_kept, bridged_kept, membrane, filled, target_now,
                        target_now ? (double)filled / (double)target_now : 0.0);
            }
            fprintf(f, " \"surface\": {\"verts\": %zu, \"faces\": %zu, \"closeup_verts\": %zu, \"closeup_faces\": %zu, \"patch_label\": %d, "
                       "\"bridge_label\": %d},\n", NV, NF, m.nv, m.nf, (int)label, (int)label + 1);
            fprintf(f, " \"bridge\": {\"enclosed\": %zu, \"notch\": %zu, \"components\": %zu, \"unsolved\": %zu, \"bridged\": %zu, \"kept\": %zu, "
                       "\"no_band\": %zu, \"layer\": %zu, \"stacked\": %zu},\n", bst.candidates_enclosed, bst.candidates_notch, bst.components,
                    bst.components_unsolved, bst.bridged_raw, bst.bridged, bst.no_band, bst.layer, bst.stacked);
            fprintf(f, " \"close\": {\"on\": %s, \"relax_slope\": %.3f, \"empty\": %zu, \"closed\": %zu, \"components\": %zu, "
                       "\"unsolved\": %zu, \"solves\": %d, \"released_grown\": %zu, \"released_known\": %zu, \"steep_first\": %zu, "
                       "\"steep\": %zu, \"stretch_p50\": %.3f, \"stretch_p99\": %.3f, \"stretch_max\": %.3f, \"rim\": %zu, \"rim_label\": %d},\n", closing ? "true" : "false",
                    relax, cls.empty, cls.closed, cls.components, cls.components_unsolved, cls.rounds, cls.released_grown,
                    cls.released_known, cls.steep_first, cls.steep, cls.stretch_p50, cls.stretch_p99, cls.stretch_max, cls.rim, (int)label + 2);
            fprintf(f, " \"closing_stop\": {\"complete\": %s, \"remaining\": %zu, \"work_limit_reached\": %s, \"stalled\": %s},\n",
                    cls.complete ? "true" : "false", cls.remaining, cls.work_limit_reached ? "true" : "false", cls.stalled ? "true" : "false");
            {
                size_t states[6] = {0}, target_cells = 0, target_filled = 0;
                for (size_t cell_id = 0; cell_id < g.W * g.H; cell_id++) {
                    if (g.state[cell_id] < 6) states[g.state[cell_id]]++;
                    if (g.target[cell_id]) { target_cells++; target_filled += g.state[cell_id] != 0; }
                }
                fprintf(f, " \"final_cells\": {\"known\": %zu, \"grown\": %zu, \"band_bridged\": %zu, \"membrane\": %zu, \"rim\": %zu, "
                           "\"target\": %zu, \"target_filled\": %zu},\n", states[1], states[2], states[3], states[4], states[5], target_cells, target_filled);
            }
            fprintf(f, " \"opts\": {\"cell\": %.2f, \"sphere\": %.2f, \"resnap\": %.2f, \"lo\": %.2f, \"hi\": %.2f, \"rho\": %d, \"relax_rings\": %d, "
                       "\"min_known\": %d},\n \"band_cubes\": {\"loaded\": %ld, \"absent\": %ld},\n \"seconds\": %.1f\n}\n",
                    o.cell, o.sphere, o.resnap, o.lo, o.hi, o.rho, o.relax_rings, o.min_known, band.loaded, band.absent, ves_clock_sec() - t0);
            if (fclose(f) != 0) goto out;
        }
    }
    {   /* the canvas PNG */
        uint8_t *img = (uint8_t *)calloc(g.W * g.H * 3, 1);
        size_t k = 0;
        if (img) {
            for (k = 0; k < g.W * g.H; k++) {
                uint8_t *p = img + 3 * k;
                if (g.state[k] == 1) { p[0] = p[1] = p[2] = 110; }
                else if (g.state[k] == 2) { p[0] = 40; p[1] = 220; p[2] = 90; }
                else if (g.state[k] == 3) { p[0] = 240; p[1] = 200; p[2] = 40; }   /* bridged cracks */
                else if (g.state[k] == 4) { p[0] = 235; p[1] = 80; p[2] = 200; }   /* the closing's membrane */
                else if (g.state[k] == 5) { p[0] = p[1] = p[2] = 150; }            /* its rim: known cells meshed again */
                else if (g.target[k]) { p[0] = 30; p[1] = 30; p[2] = 70; }
            }
            snprintf(path, sizeof path, "%s/%s_grow.png", out, id);
            (void)VesPng_write_rgb(path, img, (int)g.W, (int)g.H);
            free(img);
        }
    }
    rc = close_rc ? 3 : 0;
out:
#ifdef _OPENMP
    for (q = 0; q < CRG_LOCKS; q++) omp_destroy_lock(&band.locks[q]);
#endif
    if (band.cubes) {
        long i = 0;
        for (i = 0; i < band.n[0] * band.n[1] * band.n[2]; i++) if (band.cubes[i] && band.cubes[i] != &crg_absent && band.cubes[i] != &crg_error) free(band.cubes[i]);
        free(band.cubes);
    }
    if (m.verts) MeshBin_dispose(&m);
    crg_lay_free(&lay_out);
    crg_jump_keep_free(&jump_keep);
    free(flat_state); free(flat_pos); free(flat_ring);
    if (kref_ok) crg_ref_free(&kref);
    free(attr); free(chart); free(uv); free(data); free(pv); free(puv); free(pf); free(cov0); free(uv_all); free(verts_all); free(faces_all); free(data_all); free(attr_all); free(footprint); free(released); free(before_close); free(snapped); free(snap_pos); free(snap_ring);
    CloseupRidgegrowGrid_free(&g);
    Arena_dispose(&arena);
    return rc;
}

