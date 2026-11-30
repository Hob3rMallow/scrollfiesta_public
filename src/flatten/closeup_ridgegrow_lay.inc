/* closeup_ridgegrow_lay.inc -- a job's "lay" method (included by closeup_ridgegrow_tool.c): the target is laid at once from a
 * sheet cut's surface (sheet_lay.h) instead of grown cell by cell.
 *
 *   "lay": { "cut_job": "<the sheet_cut job whose cut this is: its id, out_dir, box_zyx, reach_cubes, also_box_zyx; the
 *                         sides are <out_dir>/<id>_side.bits (\"side_dump\": true)>",
 *            "geometry": "<a VESMESH1 mesh of the same layer, e.g. the mesher's charts: the laid cells' positions>",
 *            "continuity": true (the measured face that continues the sheet; false: the nearest face per cell, the rule
 *            before 2026-11-18),
 *            "seat": {"raw": "<the scroll's uint8 Zarr root>", "inward": 1 | -1 (the CT's inward = the canvas's dP/di x dP/dj, or
 *            its opposite), "passes": 2 (the fine stage's, 1..4), "ramp_vox": SHEET_LAY_SEAT_RAMP_VOX, "when": "late" (the
 *            default: after the release rules and the closing; "early": before them)} (2026-11-18: the laid cells seated on
 *            the CT's face as the accepted sheet is seated on its own, SheetLay_seat; absent: not seated),
 *            "block": 8, "reach_cubes": (the cut is meshed in the cubes within this many cubes of the surface's known cells;
 *            default: the cut job's own reach, so that the mesh ends where the cut does.  Measured 2026-11-10, PHerc0358
 *            bc1467: with 1 cube the mesh had a hole 566 x 448 voxels wide where the sheet has few accepted cells; the lay
 *            left 131,566 cells there -- "the hole at the core" of every round up to g4h -- and laid 94.5% of the target;
 *            with the cut's own 2 cubes it lays 99.6%), "also_box_zyx": [..] (... and in this box; default: the cut job's) }
 */
typedef struct CrgLay {
    SheetLayStats lay, again;           /* the first lay; the leftovers again from their own rim (crg_lay_again) */
    CutSurfaceStats mesh;
    SheetLayOpts opts;
    size_t cubes_cut, cubes_roi, geometry_faces;
    size_t kept_membrane, left_empty;   /* target cells the lay left: the surface's membrane kept (crg_lay_keep); still empty */
    size_t close_components, close_reopened, close_cells_kept, close_cells_reopened, close_sheet_cells;   /* crg_close_gate */
    size_t close_open, close_cells_open;          /* closed strips with an empty cell beside them (the sheet's outline): reopened */
    size_t jump_pairs, jump_released, jump_restored;   /* crg_release_jumps: pairs out of range; laid cells taken out before the closing; put back */
    size_t island_released, island_sweeps;             /* crg_release_islands: laid cells in no piece of surface with the sheet; its sweeps */
    size_t ref_checked, ref_dropped;                   /* "accepted_reference": accepted vertices checked; on no face of the reference, stripped */
    size_t flat_pairs, flat_released, flat_outline;    /* "flat": uneven pairs; laid cells at them taken out; left as laid at the outline */
    size_t flat_back, flat_back_islands;               /* ... laid again where the closing left them open; of those, islands taken out again */
    int flat_outline_too;                              /* "flat_outline": the rule holds at the outline too */
    size_t ref_back;                                   /* laid cells on the accepted surface: its point back, a known cell at the rim */
    size_t border_kept, border_left;                   /* cells in a face that joins accepted and fill vertices: kept as known; laid again */
    size_t snap_back_step, snap_back_island;           /* crg_snap_keep_regular: the snap's cells that are membrane again, for a step; for no piece */
    double close_excess_max, close_excess_kept;   /* the largest |3-D area - canvas area| of a closed hole, in cells: of all, of those kept */
    int block, on, held;                /* held: cs and gm below are alive (crg_lay_free) */
    CutSurface cs;                      /* the cut's surface and the measured geometry, kept for crg_lay_snap */
    MeshBinData gm;
    SheetLaySnapStats snap;
    SheetLaySeatStats seat;             /* "seat": the laid cells seated on the CT (SheetLay_seat) */
    int seat_on, seat_inward, seat_fine, seat_late;
    const JsonValue *seat_json;         /* the job's "seat" object (the job arena's), for the seat after the closing */
    double seat_ramp;
    size_t seat_chunks;
    char seat_raw[2300];
    long euler;
    size_t pieces;
    double area;
    char side_path[2300], geometry[2300], cut_job[2300];
} CrgLay;

static void crg_lay_free(CrgLay *out)
{
    if (!out->held) return;
    CutSurface_free(&out->cs); MeshBin_dispose(&out->gm);
    memset(&out->cs, 0, sizeof out->cs); memset(&out->gm, 0, sizeof out->gm);
    out->held = 0;
}

/* "seat": the laid cells seated on the CT (SheetLay_seat): the scroll's CT read round every canvas cell with a position
 * (tifxyz_snap's sheet reach), then the seat.  0 or 1 (an error printed). */
static int crg_lay_seat(Arena_T arena, const JsonValue *seat, CloseupRidgegrowGrid *g, CrgLay *out, int late)
{
    const char *raw = Json_as_string(Json_object_get(seat, "raw")), *err = NULL;
    const double reach = (double)TXS_HALF_VOX + 2.0 + 4.0 * ceil(TXS_FINE_CAP_VOX);   /* up to 4 fine passes, each moved by its bound */
    char path[2400];
    const JsonValue *za = NULL;
    long chunk = 128;
    size_t k = 0, m = 0, nv = 0;
    float corners[6] = { 1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f }, *pz = NULL, *py = NULL, *px = NULL;
    Arena_T ca = NULL;
    CubeTable ct;
    int rc = 1, q = 0;
    if (!raw) { fprintf(stderr, "ERROR: \"lay\": {\"seat\"} needs \"raw\" (the scroll's uint8 Zarr root)\n"); return 1; }
    out->seat_on = 1;
    snprintf(out->seat_raw, sizeof out->seat_raw, "%s", raw);
    out->seat_inward = (int)Json_member_double(seat, "inward", 1.0) < 0 ? -1 : 1;
    out->seat_fine = (int)Json_member_double(seat, "passes", 2.0);   /* the fine stage's passes */
    if (out->seat_fine < 1) out->seat_fine = 1;
    if (out->seat_fine > 4) out->seat_fine = 4;
    out->seat_ramp = Json_member_double(seat, "ramp_vox", SHEET_LAY_SEAT_RAMP_VOX);
    snprintf(path, sizeof path, "%s/0/.zarray", raw);
    za = Json_parse_file(arena, path, &err);
    if (za && Json_array_len(Json_object_get(za, "chunks")) >= 1) chunk = (long)Json_as_double(Json_array_get(Json_object_get(za, "chunks"), 0), 128.0);
    for (k = 0; k < g->W * g->H; k++) if (g->state[k]) nv++;
    pz = (float *)malloc((nv ? nv : 1) * sizeof *pz); py = (float *)malloc((nv ? nv : 1) * sizeof *py); px = (float *)malloc((nv ? nv : 1) * sizeof *px);
    if (!pz || !py || !px) goto done;
    for (k = 0; k < g->W * g->H; k++) {
        if (!g->state[k]) continue;
        pz[m] = g->pos[3 * k]; py[m] = g->pos[3 * k + 1]; px[m] = g->pos[3 * k + 2];
        for (q = 0; q < 3; q++) {
            if (g->pos[3 * k + (size_t)q] < corners[q]) corners[q] = g->pos[3 * k + (size_t)q];
            if (g->pos[3 * k + (size_t)q] > corners[3 + q]) corners[3 + q] = g->pos[3 * k + (size_t)q];
        }
        m++;
    }
    if (m == 0) { rc = 0; goto done; }
    ca = Arena_new();
    if (cubetable_init(&ct, ca, raw, chunk, corners, 2, reach) != 0) { fprintf(stderr, "ERROR: the CT %s (cube table)\n", raw); goto done; }
    if (cubetable_prewarm_points(&ct, pz, py, px, m, reach) < 0) { fprintf(stderr, "ERROR: the CT %s could not be read\n", raw); goto done; }
    out->seat_chunks = (size_t)ct.n_loaded;
    fprintf(stderr, "[closeup_ridgegrow] lay: seat: the CT %s read round %zu cells: %d chunks (%d missing)\n", raw, m, ct.n_loaded, ct.n_missing);
    if (SheetLay_seat(&ct, g, out->seat_inward, out->seat_fine, out->seat_ramp, late, &out->seat) != 0) { fprintf(stderr, "ERROR: the seat failed\n"); goto done; }
    fprintf(stderr, "[closeup_ridgegrow] lay: seat (%s): %zu laid cells seated on the CT's face as the accepted sheet stands on its own "
                    "(%zu cells held; %+.2f vox from it, the median); the first pass moved them p01 %+.2f p50 %+.2f p99 %+.2f (mean |move| %.2f) "
                    "vox, the last of %d passes %.2f; a face in reach on %zu of %zu rays; ramp %.0f vox from the held cells, inward %+d (%.1f s)\n",
            late ? "after the release rules and the closing" : "before the release rules", out->seat.moved,
            out->seat.frozen, out->seat.inset, out->seat.move_p01, out->seat.move_p50, out->seat.move_p99, out->seat.move_abs_mean,
            out->seat_fine, out->seat.fine_move_abs_mean, out->seat.rays_face,
            out->seat.rays, out->seat_ramp, out->seat_inward, out->seat.seconds);
    rc = 0;
done:
    if (ca) Arena_dispose(&ca);
    free(pz); free(py); free(px);
    return rc;
}

static int crg_lay(Arena_T arena, const JsonValue *lay, const char *surf, const float *verts, const uint8_t *data, size_t nv,
                   CloseupRidgegrowGrid *g, CrgLay *out)
{
    const char *cut_path = Json_as_string(Json_object_get(lay, "cut_job")), *geo_path = Json_as_string(Json_object_get(lay, "geometry"));
    const char *err = NULL, *cid = NULL, *cout = NULL, *csurf = NULL;
    const JsonValue *cj = NULL, *cb = NULL, *ca = NULL, *la = NULL;
    long box[6], n[3], abox[6], rbox[6];
    int have_abox = 0, have_rbox = 0, reach = 2, lreach = 1, q = 0, rc = 1;
    size_t nc = 0, c = 0, v = 0, k = 0;
    uint8_t *mask = NULL, *holds = NULL, *roi = NULL, **side = NULL, *scratch = NULL, *cattr = NULL;
    MeshBinData cm;
    SheetLayGeometry geom;
    FILE *f = NULL;
    const double t0 = ves_clock_sec();
    memset(&out->cs, 0, sizeof out->cs); memset(&out->gm, 0, sizeof out->gm); memset(&geom, 0, sizeof geom); memset(&cm, 0, sizeof cm);
    out->on = 1; out->held = 1;
    SheetLayOpts_default(&out->opts);
    out->opts.mouth_depth = Json_as_bool(Json_object_get(lay, "mouth_depth"), out->opts.mouth_depth) ? 1 : 0;   /* an opening's line follows the papyrus */
    out->opts.guided = Json_as_bool(Json_object_get(lay, "guided"), out->opts.guided) ? 1 : 0;                   /* the guided lay */
    out->opts.continuity = Json_as_bool(Json_object_get(lay, "continuity"), out->opts.continuity) ? 1 : 0;       /* the face along the sheet */
    out->opts.guide_tear = Json_member_double(lay, "guide_tear", out->opts.guide_tear);                          /* ... its tears (0: none) */
    out->opts.guide_behind = Json_as_bool(Json_object_get(lay, "guide_behind"), out->opts.guide_behind) ? 1 : 0; /* ... no surface stacked on the sheet */
    out->opts.guide_under = Json_as_bool(Json_object_get(lay, "guide_under"), out->opts.guide_under) ? 1 : 0;    /* ... not the cut's closing */
    out->opts.mouth_rim_reach = Json_member_double(lay, "mouth_rim_reach", out->opts.mouth_rim_reach);           /* the wider opening rule, for this job */
    out->block = (int)Json_member_double(lay, "block", (double)SHEET_LAY_BLOCK);
    if (!cut_path) { fprintf(stderr, "ERROR: \"lay\" needs \"cut_job\"\n"); return 1; }
    cj = Json_parse_file(arena, cut_path, &err);
    if (!cj) { fprintf(stderr, "ERROR: %s (%s)\n", cut_path, err ? err : "?"); return 1; }
    cid = Json_as_string(Json_object_get(cj, "id")); cout = Json_as_string(Json_object_get(cj, "out_dir"));
    csurf = Json_as_string(Json_object_get(cj, "surface")); cb = Json_object_get(cj, "box_zyx"); ca = Json_object_get(cj, "also_box_zyx");
    if (!cid || !cout || !csurf || Json_array_len(cb) != 6) { fprintf(stderr, "ERROR: %s: id, out_dir, surface, box_zyx[6]\n", cut_path); return 1; }
    reach = (int)Json_member_double(cj, "reach_cubes", 2.0);
    lreach = (int)Json_member_double(lay, "reach_cubes", (double)reach);
    for (q = 0; q < 6; q++) box[q] = (long)Json_as_double(Json_array_get(cb, (size_t)q), 0.0);
    if (Json_array_len(ca) == 6) { have_abox = 1; for (q = 0; q < 6; q++) abox[q] = (long)Json_as_double(Json_array_get(ca, (size_t)q), 0.0); }
    la = Json_object_get(lay, "also_box_zyx");
    if (Json_array_len(la) == 6) { have_rbox = 1; for (q = 0; q < 6; q++) rbox[q] = (long)Json_as_double(Json_array_get(la, (size_t)q), 0.0); }
    else if (have_abox) { have_rbox = 1; memcpy(rbox, abox, sizeof rbox); }
    for (q = 0; q < 3; q++) {
        n[q] = (box[2 * q + 1] - box[2 * q]) / CRG_CUBE;
        if (n[q] <= 0 || (box[2 * q + 1] - box[2 * q]) % CRG_CUBE) { fprintf(stderr, "ERROR: %s: box_zyx must be whole cubes\n", cut_path); return 1; }
    }
    nc = (size_t)(n[0] * n[1] * n[2]);
    snprintf(out->side_path, sizeof out->side_path, "%s/%s_side.bits", cout, cid);
    snprintf(out->cut_job, sizeof out->cut_job, "%s", cut_path);
    snprintf(out->geometry, sizeof out->geometry, "%s", geo_path ? geo_path : "");
    mask = (uint8_t *)calloc(nc, 1); holds = (uint8_t *)calloc(nc, 1); roi = (uint8_t *)calloc(nc, 1);
    side = (uint8_t **)calloc(nc, sizeof *side); scratch = (uint8_t *)malloc((size_t)CRG_CUBE * CRG_CUBE * CRG_CUBE / 8);
    if (!mask || !holds || !roi || !side || !scratch) goto out;
    /* the cubes that took part in the cut: sheet_cut's rule (within reach_cubes of a cube holding a measured vertex, or in
     * also_box_zyx), from the same surface */
    if (strcmp(csurf, surf) != 0) {        /* this job's surface is not the cut's own (a re-flattening of it): the cut's decides */
        char cpath[2300];
        snprintf(cpath, sizeof cpath, "%s_surface.vmesh", csurf);
        if (MeshBin_read_precise_malloc(cpath, &cm) != 0 || cm.nv == 0) { fprintf(stderr, "ERROR: %s (the cut's surface)\n", cpath); goto out; }
        snprintf(cpath, sizeof cpath, "%s_surface_attr.u8", csurf);
        cattr = (uint8_t *)crg_read(cpath, cm.nv);
        if (!cattr) { fprintf(stderr, "ERROR: %s\n", cpath); goto out; }
        for (v = 0; v < cm.nv; v++) cattr[v] = cattr[v] == 1 || cattr[v] == 3;
        verts = cm.verts; data = cattr; nv = cm.nv;
    }
    for (v = 0; v < nv; v++) {
        const long z = lround(verts[3 * v]), y = lround(verts[3 * v + 1]), x = lround(verts[3 * v + 2]);
        if (data && !data[v]) continue;
        if (z < box[0] || z >= box[1] || y < box[2] || y >= box[3] || x < box[4] || x >= box[5]) continue;
        holds[(size_t)((((z - box[0]) / CRG_CUBE) * n[1] + (y - box[2]) / CRG_CUBE) * n[2] + (x - box[4]) / CRG_CUBE)] = 1;
    }
    for (c = 0; c < nc; c++) {
        const long cz = (long)c / (n[1] * n[2]), cy = ((long)c / n[2]) % n[1], cx = (long)c % n[2];
        const long z0 = box[0] + cz * CRG_CUBE, y0 = box[2] + cy * CRG_CUBE, x0 = box[4] + cx * CRG_CUBE;
        long dz = 0, dy = 0, dx = 0;
        if (reach <= 0) { mask[c] = 1; continue; }
        if (have_abox && z0 < abox[1] && z0 + CRG_CUBE > abox[0] && y0 < abox[3] && y0 + CRG_CUBE > abox[2] && x0 < abox[5] && x0 + CRG_CUBE > abox[4]) mask[c] = 1;
        for (dz = -reach; dz <= reach && !mask[c]; dz++) for (dy = -reach; dy <= reach && !mask[c]; dy++) for (dx = -reach; dx <= reach; dx++) {
            const long zz = cz + dz, yy = cy + dy, xx = cx + dx;
            if (zz < 0 || yy < 0 || xx < 0 || zz >= n[0] || yy >= n[1] || xx >= n[2]) continue;
            if (holds[(size_t)((zz * n[1] + yy) * n[2] + xx)]) { mask[c] = 1; break; }
        }
    }
    /* the cubes whose surface is meshed: round the canvas's known cells, and the box */
    memset(holds, 0, nc);
    for (k = 0; k < g->W * g->H; k++) {
        const float *P = &g->pos[3 * k];
        const long z = lround(P[0]), y = lround(P[1]), x = lround(P[2]);
        if (g->state[k] != 1) continue;
        if (z < box[0] || z >= box[1] || y < box[2] || y >= box[3] || x < box[4] || x >= box[5]) continue;
        holds[(size_t)((((z - box[0]) / CRG_CUBE) * n[1] + (y - box[2]) / CRG_CUBE) * n[2] + (x - box[4]) / CRG_CUBE)] = 1;
    }
    for (c = 0; c < nc; c++) {
        const long cz = (long)c / (n[1] * n[2]), cy = ((long)c / n[2]) % n[1], cx = (long)c % n[2];
        const long z0 = box[0] + cz * CRG_CUBE, y0 = box[2] + cy * CRG_CUBE, x0 = box[4] + cx * CRG_CUBE;
        long dz = 0, dy = 0, dx = 0;
        if (!mask[c]) continue;
        out->cubes_cut++;
        if (have_rbox && z0 < rbox[1] && z0 + CRG_CUBE > rbox[0] && y0 < rbox[3] && y0 + CRG_CUBE > rbox[2] && x0 < rbox[5] && x0 + CRG_CUBE > rbox[4]) roi[c] = 1;
        for (dz = -lreach; dz <= lreach && !roi[c]; dz++) for (dy = -lreach; dy <= lreach && !roi[c]; dy++) for (dx = -lreach; dx <= lreach; dx++) {
            const long zz = cz + dz, yy = cy + dy, xx = cx + dx;
            if (zz < 0 || yy < 0 || xx < 0 || zz >= n[0] || yy >= n[1] || xx >= n[2]) continue;
            if (holds[(size_t)((zz * n[1] + yy) * n[2] + xx)]) { roi[c] = 1; break; }
        }
        out->cubes_roi += roi[c];
    }
    /* the sides: every cube of the box in order, the cubes that did not take part all zero */
    f = fopen(out->side_path, "rb");
    if (!f) { fprintf(stderr, "ERROR: %s (the cut's sides: run sheet_cut with \"side_dump\": true)\n", out->side_path); goto out; }
    for (c = 0; c < nc; c++) {
        uint8_t *dst = scratch;
        if (mask[c]) {
            side[c] = (uint8_t *)malloc((size_t)CRG_CUBE * CRG_CUBE * CRG_CUBE / 8);
            if (!side[c]) goto out;
            dst = side[c];
        }
        if (fread(dst, 1, (size_t)CRG_CUBE * CRG_CUBE * CRG_CUBE / 8, f) != (size_t)CRG_CUBE * CRG_CUBE * CRG_CUBE / 8) {
            fprintf(stderr, "ERROR: %s is shorter than its box's %zu cubes\n", out->side_path, nc); goto out;
        }
    }
    fclose(f); f = NULL;
    fprintf(stderr, "[closeup_ridgegrow] lay: the cut %s: %zu of %zu cubes took part, %zu of them round the canvas's known cells or in the "
                    "box are meshed (%.1f s)\n", cid, out->cubes_cut, nc, out->cubes_roi, ves_clock_sec() - t0);
    q = CutSurface_build(box, mask, side, roi, out->block, &out->cs, &out->mesh);
    for (c = 0; c < nc; c++) { free(side[c]); side[c] = NULL; }
    if (q != 0) { fprintf(stderr, "ERROR: the cut's surface could not be meshed (%d)\n", q); goto out; }
    CutSurface_measure(&out->cs, &out->euler, &out->pieces, &out->area);
    fprintf(stderr, "[closeup_ridgegrow] lay: the cut's surface: %zu faces in %zu cubes, %zu patches of block %d (%zu in no triangle), %zu "
                    "triangles (%zu met twice), area %.2f M vox^2; %zu pieces, Euler %ld; border edges %zu, bad edges %zu, corners with a "
                    "patch twice %zu (%.1f s)\n", out->mesh.faces, out->mesh.cubes, out->mesh.patches, out->block, out->mesh.patches_bare,
            out->mesh.triangles, out->mesh.triangles_twice, out->area / 1e6, out->pieces, out->euler, out->mesh.edges_border, out->mesh.edges_bad,
            out->mesh.polygons_repeat, out->mesh.seconds);
    if (geo_path) {
        if (MeshBin_read_precise_malloc(geo_path, &out->gm) != 0 || out->gm.nv == 0 || out->gm.nf == 0) { fprintf(stderr, "ERROR: %s\n", geo_path); goto out; }
        geom.verts = out->gm.verts; geom.nv = out->gm.nv; geom.faces = out->gm.faces; geom.nf = out->gm.nf;
        out->geometry_faces = out->gm.nf;
    }
    q = SheetLay_run(&out->cs, g, geo_path ? &geom : NULL, &out->opts, &out->lay);
    if (q != 0) { fprintf(stderr, "ERROR: the lay failed (%d: -1 memory, -2 no patch of the cut lies on the surface, -3 the solve)\n", q); goto out; }
    if (Json_object_get(lay, "seat")) {   /* "when": "late" (the default): after the release rules and the closing (the job calls it
                                          * then); "early": here, before them (the record of 2026-11-18 evening) */
        const char *when = Json_as_string(Json_object_get(Json_object_get(lay, "seat"), "when"));
        out->seat_json = Json_object_get(lay, "seat");
        out->seat_late = !(when && strcmp(when, "early") == 0);
        if (!out->seat_late && crg_lay_seat(arena, out->seat_json, g, out, 0) != 0) goto out;
    }
    if (getenv("SHEET_LAY_CANVAS_DUMP")) {   /* diagnosis: the canvas as laid, before anything is released (a BAYGRID1 raster) */
        if (crg_bgrid_write(getenv("SHEET_LAY_CANVAS_DUMP"), g) != 0) fprintf(stderr, "[closeup_ridgegrow] lay: cannot write %s\n", getenv("SHEET_LAY_CANVAS_DUMP"));
    }
    fprintf(stderr, "[closeup_ridgegrow] lay: %zu known and %zu target cells; %zu faces of the cut on the sheet, %zu patches pinned (%zu not: "
                    "the sheet lies there twice); %zu openings, %zu closed with %zu patches; %zu patches solved (%zu adrift); %zu triangles "
                    "(%zu laid too small, %zu too large, %zu turned over)\n", out->lay.known, out->lay.target, out->lay.faces_on, out->lay.pinned, out->lay.pinned_twice,
            out->lay.mouths, out->lay.mouths_closed, out->lay.mouth_vertices, out->lay.solved, out->lay.adrift, out->lay.triangles,
            out->lay.thin, out->lay.fat, out->lay.flipped);
    if (out->opts.guided)
        fprintf(stderr, "[closeup_ridgegrow] lay: guided: the sheet's directions from %zu rim patches (%zu more with no sheet's map round them) carried "
                        "to %zu free patches (%zu more lie off the target), turned %.2f deg in the mean (%.2f at most) to even the shores' frames; "
                        "%zu triangles the canvas cannot hold are torn, %zu of them left out; %zu patches the harmonic lay puts under the "
                        "sheet turned over (the cut's closing) are left out, %zu stacked on what is laid out are not developed\n", out->lay.guide_rim,
                out->lay.guide_rim_refused, out->lay.guide_free, out->lay.guide_dropped, out->lay.guide_turn_mean, out->lay.guide_turn_max,
                out->lay.guide_torn, out->lay.guide_cut, out->lay.guide_under, out->lay.guide_behind);
    fprintf(stderr, "[closeup_ridgegrow] lay: laid %zu cells = %.2f%% of the target: %zu on measured geometry (%zu on the normal, %zu beside "
                    "it), %zu as membrane, %zu from turned triangles only; %zu left; a step of the fill is p01 %.2f p50 %.2f p99 %.2f of a "
                    "cell (under half %.3f%%, over double %.3f%%) (%.1f s)\n", out->lay.laid,
            out->lay.target ? 100.0 * (double)out->lay.laid / (double)out->lay.target : 0.0, out->lay.laid_measured, out->lay.by_ray,
            out->lay.by_near, out->lay.laid_membrane, out->lay.laid_flipped, out->lay.left, out->lay.stretch_p01, out->lay.stretch_p50,
            out->lay.stretch_p99, 100.0 * out->lay.stretch_low, 100.0 * out->lay.stretch_high, out->lay.seconds);
    if (out->lay.cont)
        fprintf(stderr, "[closeup_ridgegrow] lay: the measured face by continuity (a neighbour's within %.1f vox of a taken one, faces "
                        "looked for within %.1f vox of the cut): %zu cells beside the sheet, %zu by a neighbour, %zu started from the "
                        "offsets' field; %zu cells hold faces that are not the sheet's (the nearest %.2f vox off the field in the mean; "
                        "laid as membrane at the field), %zu hold none\n", out->opts.link_vox, out->opts.cont_reach_vox, out->lay.cont_rim,
                out->lay.cont_linked, out->lay.cont_field, out->lay.cont_refused, out->lay.cont_refused_gap, out->lay.cont_bare);
    else if (geo_path)
        fprintf(stderr, "[closeup_ridgegrow] lay: the measured face: the nearest on each cell's own normal (\"lay\": {\"continuity\": false})\n");
    rc = 0;
out:
    if (f) fclose(f);
    for (c = 0; side && c < nc; c++) free(side[c]);
    free(side); free(mask); free(holds); free(roi); free(scratch);
    MeshBin_dispose(&cm); free(cattr);
    if (rc != 0) crg_lay_free(out);
    return rc;
}

/* The leftovers again, from their own rim.  The first lay pins the cut to the accepted cells only; where its map folds it
 * leaves cells (and crg_release_jumps takes the jumbled ones out).  Here every cell laid so far counts as a pin too, so
 * each such place is mapped from the cells round it: the same lay (SheetLay_run), its target what is still empty.  The
 * cells it lays take ring 4.  0, or SheetLay_run's error. */
static int crg_lay_again(CloseupRidgegrowGrid *g, CrgLay *out)
{
    const size_t n = g->W * g->H;
    uint8_t *was = (uint8_t *)malloc(n ? n : 1);
    SheetLayGeometry geom;
    size_t k = 0;
    int rc = 0;
    if (!was) return -1;
    if (!out->held) { free(was); return -1; }
    memset(&geom, 0, sizeof geom);
    geom.verts = out->gm.verts; geom.nv = out->gm.nv; geom.faces = out->gm.faces; geom.nf = out->gm.nf;
    memcpy(was, g->state, n);
    for (k = 0; k < n; k++) if (g->target[k] && (g->state[k] == 2 || g->state[k] == 4)) g->state[k] = 1;      /* a pin for this pass */
    rc = SheetLay_run(&out->cs, g, out->gm.nf ? &geom : NULL, &out->opts, &out->again);
    for (k = 0; k < n; k++) {
        if (g->target[k] && (was[k] == 2 || was[k] == 4)) g->state[k] = was[k];                               /* laid before: as it was */
        else if (was[k] == 0 && g->state[k] != 0 && g->ring) g->ring[k] = 4;                                  /* laid now */
    }
    free(was);
    return rc;
}

/* After the closing and its gate (crg_close_gate, crg_close_unrim): the closing's membranes -- the cells of state 4 that were
 * no membrane before it: holes it closed and cells it released -- onto the cut (SheetLay_snap).  0 or -1 (memory). */
static int crg_lay_snap(CloseupRidgegrowGrid *g, const uint8_t *before, CrgLay *out)
{
    const size_t n = g->W * g->H;
    uint8_t *mask = (uint8_t *)calloc(n ? n : 1, 1);
    SheetLayGeometry geom;
    size_t k = 0;
    int rc = 0;
    if (!mask) return -1;
    memset(&geom, 0, sizeof geom);
    geom.verts = out->gm.verts; geom.nv = out->gm.nv; geom.faces = out->gm.faces; geom.nf = out->gm.nf;
    for (k = 0; k < n; k++) mask[k] = (uint8_t)(g->state[k] == 4 && before[k] != 4);
    rc = out->held ? SheetLay_snap(&out->cs, g, out->gm.nf ? &geom : NULL, mask, &out->opts, &out->snap) : -1;
    free(mask);
    return rc;
}

/* The target cells the lay left empty keep the surface's own MEMBRANE there: each stripped membrane face gives the cells
 * whose centres it holds their positions again (state 4, ring 2), so the lay opens no hole where the accepted surface
 * spanned one.  A stripped face of three measured vertices (an earlier round's fill, "refill_from_chart") gives nothing:
 * measured 2026-11-10 on PHerc0358 bc1467 (rounds fin1..fin6), keeping it piled stale stripes into the core hole (16,307
 * cells in round 2 to 76,791 in round 6; the fill's p99 distortion at 16 px 0.28 -> 3.58).  stretch > 0: a face whose
 * canvas and 3-D areas differ by more than that factor gives nothing (a membrane over a seam). */
static void crg_lay_keep(CloseupRidgegrowGrid *g, const float *verts, const double *uv, size_t nv, const int32_t *faces, size_t nf, const uint8_t *data,
                         const uint8_t *attr, double stretch, CrgLay *out)
{
    size_t f = 0, k = 0;
    for (f = 0; f < nf; f++) {
        const int32_t *F = &faces[3 * f];
        double x[3], y[3], det = 0.0;
        long i0 = 0, i1 = 0, j0 = 0, j1 = 0, i = 0, j = 0;
        int q = 0, measured = 0;
        if (F[0] < 0 || F[1] < 0 || F[2] < 0 || (size_t)F[0] >= nv || (size_t)F[1] >= nv || (size_t)F[2] >= nv) continue;
        if (data[F[0]] && data[F[1]] && data[F[2]]) continue;                       /* not stripped: the raster has it */
        measured = (attr[F[0]] == 1 || attr[F[0]] == 3) && (attr[F[1]] == 1 || attr[F[1]] == 3) && (attr[F[2]] == 1 || attr[F[2]] == 3);
        if (measured) continue;                                                     /* an earlier fill: not kept (see above) */
        for (q = 0; q < 3; q++) { x[q] = (uv[2 * (size_t)F[q]] - g->u0) / g->cell - 0.5; y[q] = (uv[2 * (size_t)F[q] + 1] - g->v0) / g->cell - 0.5; }
        det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
        if (fabs(det) < 1e-12) continue;
        if (stretch > 0.0) {
            const float *A = &verts[3 * (size_t)F[0]], *B = &verts[3 * (size_t)F[1]], *C = &verts[3 * (size_t)F[2]];
            const double e1[3] = { (double)B[0] - A[0], (double)B[1] - A[1], (double)B[2] - A[2] }, e2[3] = { (double)C[0] - A[0], (double)C[1] - A[1], (double)C[2] - A[2] };
            const double cx = e1[1] * e2[2] - e1[2] * e2[1], cy = e1[2] * e2[0] - e1[0] * e2[2], cz = e1[0] * e2[1] - e1[1] * e2[0];
            const double a3 = 0.5 * sqrt(cx * cx + cy * cy + cz * cz), a2 = 0.5 * fabs(det) * g->cell * g->cell;
            if (a2 > stretch * a3 || a3 > stretch * a2) continue;
        }
        i0 = (long)ceil(fmin(x[0], fmin(x[1], x[2])) - 1e-9); i1 = (long)floor(fmax(x[0], fmax(x[1], x[2])) + 1e-9);
        j0 = (long)ceil(fmin(y[0], fmin(y[1], y[2])) - 1e-9); j1 = (long)floor(fmax(y[0], fmax(y[1], y[2])) + 1e-9);
        if (i0 < 0) i0 = 0;
        if (j0 < 0) j0 = 0;
        if (i1 >= (long)g->W) i1 = (long)g->W - 1;
        if (j1 >= (long)g->H) j1 = (long)g->H - 1;
        for (j = j0; j <= j1; j++) for (i = i0; i <= i1; i++) {
            const size_t K = (size_t)j * g->W + (size_t)i;
            const double l1 = (((double)i - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * ((double)j - y[0])) / det;
            const double l2 = ((x[1] - x[0]) * ((double)j - y[0]) - ((double)i - x[0]) * (y[1] - y[0])) / det, l0 = 1.0 - l1 - l2;
            if (!g->target[K] || g->state[K] != 0 || l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9) continue;
            for (q = 0; q < 3; q++)
                g->pos[3 * K + (size_t)q] = (float)(l0 * verts[3 * (size_t)F[0] + (size_t)q] + l1 * verts[3 * (size_t)F[1] + (size_t)q] + l2 * verts[3 * (size_t)F[2] + (size_t)q]);
            g->state[K] = 4;
            if (g->ring) g->ring[K] = 2;
            out->kept_membrane++;
        }
    }
    for (k = 0; k < g->W * g->H; k++) out->left_empty += g->target[k] && g->state[k] == 0;
}

static int crg_selftest_lay_keep(void)
{
    /* a 6 x 4 raster of 2 px cells; two faces over it: a membrane (one FILL vertex) on the left half, an earlier fill
     * (three measured vertices, stripped by "refill_from_chart") on the right half: the membrane is kept, the fill is not */
    const float verts[6 * 3] = { 0, 0, 100,  0, 8, 100,  0, 0, 106,   0, 8, 106,  0, 0, 112,  0, 8, 112 };
    const double uv[6 * 2] = { 0, 0,  0, 8,  6, 0,   6, 8,  12, 0,  12, 8 };
    const int32_t faces[4 * 3] = { 0, 2, 1,  1, 2, 3,   2, 4, 3,  3, 4, 5 };
    const uint8_t attr[6] = { 2, 2, 1, 1, 1, 1 }, data[6] = { 0, 0, 1, 0, 0, 0 };     /* 0, 1: FILL; 3, 4, 5: an earlier fill (measured attr, not data) */
    CloseupRidgegrowGrid g;
    CrgLay out;
    size_t k = 0, bad = 0;
    memset(&g, 0, sizeof g); memset(&out, 0, sizeof out);
    g.W = 6; g.H = 4; g.cell = 2.0;
    g.state = (uint8_t *)calloc(24, 1); g.target = (uint8_t *)malloc(24); g.pos = (float *)calloc(72, sizeof *g.pos); g.ring = (int32_t *)malloc(24 * sizeof *g.ring);
    if (!g.state || !g.target || !g.pos || !g.ring) { free(g.state); free(g.target); free(g.pos); free(g.ring); return 1; }
    for (k = 0; k < 24; k++) { g.target[k] = 1; g.ring[k] = -1; }
    g.state[0] = 2; g.pos[2] = 55.0f;          /* laid already: stays */
    g.target[5] = 0;                            /* not a target: stays empty */
    crg_lay_keep(&g, verts, uv, 6, faces, 4, data, attr, 0.0, &out);
    for (k = 0; k < 24; k++) {
        const size_t i = k % 6;
        const int want = k == 0 ? 2 : i < 3 ? 4 : 0;                     /* the left half a membrane, the right half left empty */
        const double x = 100.0 + 2.0 * ((double)i + 0.5);                /* the faces lie in the plane x = 100 + u */
        if (g.state[k] != want) bad++;
        else if (want && k != 0 && fabs((double)g.pos[3 * k + 2] - x) > 1e-4) bad++;
    }
    if (g.pos[2] != 55.0f || out.kept_membrane != 11 || out.left_empty != 11) bad++;
    fprintf(stderr, "[closeup_ridgegrow] selftest: lay keep: %zu cells kept as membrane, %zu left empty, %zu wrong: %s\n", out.kept_membrane, out.left_empty, bad,
            bad ? "FAILED" : "ok (a stripped membrane gives its empty target cells back; an earlier fill does not; laid and non-target cells stay)");
    free(g.state); free(g.target); free(g.pos); free(g.ring);
    return bad != 0;
}

/* A further bay joins the target: the bay CloseupRidgegrow_target_bay finds for (box, seed) on the raster's coverage cov
 * (g->target as the raster left it), united with the target g holds now.  keep: W*H scratch.  Returns the bay's cells (0:
 * the seed lies on the surface or outside the box; the target is then as it was); *added = its cells new to the target. */
static size_t crg_add_bay(CloseupRidgegrowGrid *g, const uint8_t *cov, uint8_t *keep, const double box[4], const double seed[2], int close_cells, size_t *added)
{
    const size_t nn = g->W * g->H;
    size_t k = 0, nb = 0;
    double b[4], sd[2];
    memcpy(b, box, sizeof b); memcpy(sd, seed, sizeof sd);
    *added = 0;
    memcpy(keep, g->target, nn);
    memcpy(g->target, cov, nn);
    nb = CloseupRidgegrow_target_bay(g, b, sd, close_cells);
    if (nb == 0) { memcpy(g->target, keep, nn); return 0; }
    for (k = 0; k < nn; k++) { *added += g->target[k] && !keep[k]; g->target[k] = (uint8_t)(g->target[k] | keep[k]); }
    return nb;
}

static int crg_selftest_add_bay(void)
{
    /* a 40 x 20 raster of 2 px cells: a sheet over all of it but two notches open at the top edge, columns 5..9 and 25..29,
     * rows 0..9.  The first is the target already; the second joins it; a seed on the sheet changes nothing */
    CloseupRidgegrowGrid g;
    uint8_t cov[800], keep[800];
    const double box2[4] = { 44.0, 0.0, 66.0, 30.0 }, seed2[2] = { 55.0, 9.0 }, seed_on[2] = { 75.0, 9.0 };
    size_t k = 0, added = 0, nb = 0, nb0 = 0, added0 = 9, bad = 0, n1 = 0, n2 = 0;
    memset(&g, 0, sizeof g);
    g.W = 40; g.H = 20; g.cell = 2.0;
    g.state = (uint8_t *)calloc(800, 1); g.target = (uint8_t *)calloc(800, 1); g.pos = (float *)calloc(2400, sizeof *g.pos);
    if (!g.state || !g.target || !g.pos) { free(g.state); free(g.target); free(g.pos); return 1; }
    for (k = 0; k < 800; k++) {
        const size_t i = k % 40, j = k / 40;
        const int notch1 = i >= 5 && i <= 9 && j <= 9, notch2 = i >= 25 && i <= 29 && j <= 9;
        cov[k] = (uint8_t)!(notch1 || notch2);            /* the coverage: 1 where the surface lies */
        g.state[k] = cov[k];
        g.target[k] = (uint8_t)notch1;
    }
    nb0 = crg_add_bay(&g, cov, keep, box2, seed_on, 0, &added0);
    for (k = 0; k < 800; k++) bad += g.target[k] != (uint8_t)((k % 40) >= 5 && (k % 40) <= 9 && k / 40 <= 9);
    nb = crg_add_bay(&g, cov, keep, box2, seed2, 0, &added);
    for (k = 0; k < 800; k++) {
        const size_t i = k % 40, j = k / 40;
        n1 += g.target[k] && i >= 5 && i <= 9 && j <= 9; n2 += g.target[k] && i >= 25 && i <= 29 && j <= 9;
        bad += g.target[k] && !((i >= 5 && i <= 9 && j <= 9) || (i >= 25 && i <= 29 && j <= 9));
    }
    if (nb0 != 0 || added0 != 0 || nb != 50 || added != 50 || n1 != 50 || n2 != 50) bad++;
    fprintf(stderr, "[closeup_ridgegrow] selftest: more bays: a seed on the sheet adds %zu; the second notch %zu cells (%zu new); the target holds %zu + %zu "
                    "cells, %zu wrong: %s\n", nb0, nb, added, n1, n2, bad, bad ? "FAILED" : "ok");
    free(g.state); free(g.target); free(g.pos);
    return bad != 0;
}

/* The closing's membranes judged whole (with "lay"): before[] is the state before the closing, so a cell of state 4 that was
 * empty then is the closing's.  For each 4-connected component of such cells: the lattice quads with a corner in it and all
 * four corners positioned, their 3-D area (two triangles, in cells) against their count = how much more (or less) surface
 * the membrane holds than the canvas gives it.  Flattening has to absorb that difference in the sheet round the hole.  A
 * component whose difference is over `share` of the sheet's positioned cells is reopened whole: its cells are empty again,
 * nothing is moved.  Every other closed hole stays closed, stretched or not: the flattening that follows gives its
 * membrane the canvas it holds.  Measured 2026-11-10 (PHerc0358 bc1467, round g4c, 5.9 M cells): the two parts of the hole
 * at the scroll's core hold 1.91% and 1.84% of the sheet more than their canvas; the other 620 closed holes at most
 * 0.0104%.  With the small holes closed the flattened sheet is no worse (accepted papyrus off by over 10% at 16 px: 2.5%
 * in round g4h against 2.9% with them open).  A further round lays such a hole from the cut again, where the cut is
 * folded with jumps (the pinched spot above the bay, round g5f: 3.9%); the closing belongs in the last round.
 * A component with an empty cell (or the raster's edge) beside it is not a hole of the sheet but a strip at its outline:
 * a continuation with one shore, its cells piled on that shore.  It is reopened too.  Measured the same day (rounds g4e,
 * g5e): kept, such a strip came back wider from every flattening (one of 720 cells was 3,601 a round later).
 * 0 or -1 (memory). */
static int crg_close_gate(CloseupRidgegrowGrid *g, const uint8_t *before, double share, CrgLay *out)
{
    const size_t W = g->W, H = g->H, n = W * H;
    int32_t *comp = (int32_t *)malloc((n ? n : 1) * sizeof *comp), *qseen = (int32_t *)malloc((n ? n : 1) * sizeof *qseen);
    uint32_t *queue = (uint32_t *)malloc((n ? n : 1) * sizeof *queue);
    uint8_t *was = (uint8_t *)malloc(n ? n : 1);        /* the state as the closing left it: a reopened neighbour opens no one */
    size_t k = 0, sheet = 0;
    double limit = 0.0;
    if (!comp || !qseen || !queue || !was) { free(comp); free(qseen); free(queue); free(was); return -1; }
    memcpy(was, g->state, n);
    for (k = 0; k < n; k++) {
        comp[k] = g->state[k] == 4 && before[k] == 0 ? -1 : -2;      /* -1: the closing's, not yet labelled */
        qseen[k] = -1;
        sheet += g->state[k] != 0;
    }
    limit = share * (double)sheet;
    out->close_sheet_cells = sheet;
    for (k = 0; k < n; k++) {
        size_t head = 0, cells = 0, quads = 0, q = 0;
        double area = 0.0, excess = 0.0;
        int open = 0;
        if (comp[k] != -1) continue;
        comp[k] = (int32_t)out->close_components; queue[cells++] = (uint32_t)k;
        while (head < cells) {      /* a queue: the component's cells stay in queue[0 .. cells) for the pass below */
            const size_t c = queue[head++], i = c % W, j = c / W;
            const size_t nb[4] = { c - 1, c + 1, c - W, c + W };
            const int okn[4] = { i > 0, i + 1 < W, j > 0, j + 1 < H };
            int d = 0, qi = 0, qj = 0;
            for (d = 0; d < 4; d++) {
                if (!okn[d] || was[nb[d]] == 0) { open = 1; continue; }
                if (comp[nb[d]] == -1) { comp[nb[d]] = (int32_t)out->close_components; queue[cells++] = (uint32_t)nb[d]; }
            }
            for (qj = -1; qj <= 0; qj++) for (qi = -1; qi <= 0; qi++) {      /* the four quads with this cell as a corner, each once */
                const long oi = (long)i + qi, oj = (long)j + qj;
                size_t o = 0;
                const float *P00 = NULL, *P10 = NULL, *P01 = NULL, *P11 = NULL;
                double a[3], b[3], cr[3], t = 0.0;
                int x = 0;
                if (oi < 0 || oj < 0 || (size_t)oi + 1 >= W || (size_t)oj + 1 >= H) continue;
                o = (size_t)oj * W + (size_t)oi;
                if (qseen[o] == (int32_t)out->close_components) continue;
                qseen[o] = (int32_t)out->close_components;
                if (!g->state[o] || !g->state[o + 1] || !g->state[o + W] || !g->state[o + W + 1]) continue;
                P00 = &g->pos[3 * o]; P10 = &g->pos[3 * (o + 1)]; P01 = &g->pos[3 * (o + W)]; P11 = &g->pos[3 * (o + W + 1)];
                for (x = 0; x < 3; x++) { a[x] = (double)P10[x] - P00[x]; b[x] = (double)P01[x] - P00[x]; }
                cr[0] = a[1] * b[2] - a[2] * b[1]; cr[1] = a[2] * b[0] - a[0] * b[2]; cr[2] = a[0] * b[1] - a[1] * b[0];
                t = 0.5 * sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
                for (x = 0; x < 3; x++) { a[x] = (double)P01[x] - P11[x]; b[x] = (double)P10[x] - P11[x]; }
                cr[0] = a[1] * b[2] - a[2] * b[1]; cr[1] = a[2] * b[0] - a[0] * b[2]; cr[2] = a[0] * b[1] - a[1] * b[0];
                t += 0.5 * sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
                area += t / (g->cell * g->cell); quads++;
            }
        }
        excess = area - (double)quads;
        if (!open && fabs(excess) > out->close_excess_max) out->close_excess_max = fabs(excess);
        if (open || fabs(excess) > limit) {
            for (q = 0; q < cells; q++) { g->state[queue[q]] = 0; if (g->ring) g->ring[queue[q]] = -1; }
            if (open) { out->close_open++; out->close_cells_open += cells; }
            else { out->close_reopened++; out->close_cells_reopened += cells; }
        } else {
            out->close_cells_kept += cells;
            if (fabs(excess) > out->close_excess_kept) out->close_excess_kept = fabs(excess);
        }
        out->close_components++;
    }
    free(comp); free(qseen); free(queue); free(was);
    return 0;
}

static int crg_selftest_close_gate(void)
{
    /* a 60 x 14 raster of 2 px cells, a flat sheet (z = 0) over columns 0..55 with four closed holes: A flat (the membrane
     * continues the sheet); B a plateau 1 vox off the sheet (a little more surface than canvas: 1.9 cells); C a plateau 12
     * vox off it (far more: 79 cells); D of 8 x 8 cells in a patch of the sheet laid at 0.3 of its size (far less: 81 quads
     * of 0.09 cells); and E, a flat closed strip at the sheet's outline (columns 54..55, the empty columns beside it).  With
     * 5% of the sheet's 784 cells allowed (39): A and B stay; C and D are reopened whole; so is E, open to the outside */
    enum { TW = 60, TH = 14, TN = TW * TH, TSHEET = 56 * TH };
    CloseupRidgegrowGrid g;
    CrgLay out;
    uint8_t before[TN];
    size_t k = 0, bad = 0;
    memset(&g, 0, sizeof g); memset(&out, 0, sizeof out);
    g.W = TW; g.H = TH; g.cell = 2.0;
    g.state = (uint8_t *)malloc(TN); g.target = (uint8_t *)calloc(TN, 1); g.pos = (float *)calloc(3 * TN, sizeof *g.pos); g.ring = (int32_t *)malloc(TN * sizeof *g.ring);
    if (!g.state || !g.target || !g.pos || !g.ring) { free(g.state); free(g.target); free(g.pos); free(g.ring); return 1; }
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        const int hA = i >= 4 && i < 8 && j >= 3 && j < 7, hB = i >= 14 && i < 18 && j >= 3 && j < 7, hC = i >= 24 && i < 28 && j >= 3 && j < 7;
        const int hD = i >= 40 && i < 48 && j >= 3 && j < 11;
        const int hE = i >= 54 && i < 56 && j >= 2 && j < 12, outside = i >= 56;
        const int hole = hA || hB || hC || hD || hE, small = i >= 38 && i < 50 && j >= 1 && j < 13;      /* D and two cells round it */
        g.state[k] = (uint8_t)(outside ? 0 : hole ? 4 : 1); before[k] = (uint8_t)(outside || hole ? 0 : 1); g.ring[k] = 0;
        g.pos[3 * k] = hB ? 1.0f : hC ? 12.0f : 0.0f;
        g.pos[3 * k + 1] = (float)(small ? 14.0 + 0.3 * (2.0 * (double)j - 14.0) : 2.0 * (double)j);
        g.pos[3 * k + 2] = (float)(small ? 88.0 + 0.3 * (2.0 * (double)i - 88.0) : 2.0 * (double)i);
    }
    if (crg_close_gate(&g, before, 0.05, &out) != 0) bad++;
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        const int hA = i >= 4 && i < 8 && j >= 3 && j < 7, hB = i >= 14 && i < 18 && j >= 3 && j < 7, hC = i >= 24 && i < 28 && j >= 3 && j < 7;
        const int hD = i >= 40 && i < 48 && j >= 3 && j < 11, hE = i >= 54 && i < 56 && j >= 2 && j < 12;
        bad += g.state[k] != (hA || hB ? 4 : hC || hD || hE || i >= 56 ? 0 : 1);
    }
    if (out.close_components != 5 || out.close_reopened != 2 || out.close_open != 1 || out.close_cells_kept != 32 || out.close_cells_reopened != 80 ||
        out.close_cells_open != 20 || out.close_sheet_cells != TSHEET) bad++;
    if (!(out.close_excess_kept > 0.5 && out.close_excess_kept < 0.05 * (double)TSHEET && out.close_excess_max > 0.05 * (double)TSHEET)) bad++;
    fprintf(stderr, "[closeup_ridgegrow] selftest: close gate: %zu closed holes; %zu reopened for their size (%zu cells), %zu open to the outside (%zu cells), "
                    "%zu cells kept; the largest difference kept %.1f cells, of all %.1f, allowed %.1f; %zu wrong: %s\n", out.close_components, out.close_reopened,
            out.close_cells_reopened, out.close_open, out.close_cells_open, out.close_cells_kept, out.close_excess_kept, out.close_excess_max, 0.05 * (double)TSHEET, bad,
            bad ? "FAILED" : "ok (a membrane near the canvas's size stays; one holding far more or far less surface, or with one shore only, is reopened whole)");
    free(g.state); free(g.target); free(g.pos); free(g.ring);
    return bad != 0;
}

/* Before the closing: laid cells where the map from the canvas to the cut jumps or piles up are taken out again, so that the
 * closing spans the place smoothly and SheetLay_snap puts its cells onto the cut by projection.  A pair of 4-neighbours
 * whose 3-D distance is over `ratio` cells or under 1 / ratio of a cell is such a place; each of its two cells that the lay
 * laid (a target cell of state 2 or 4) is released -- removed outright, never moved; an accepted cell is never touched.
 * `ratio` is the close-up engine's observation gate (SHEET_LAY_JUMP_RATIO): it takes a face scaled under a half or over two
 * as no observation, and gives up a node with an edge three cells long.  Measured 2026-11-10 (PHerc0358 bc1467, the
 * pinched spot on the bay's rim): the cut has a pocket there -- three sheets of the lay's map over one canvas place, their
 * points 43 to 68 voxels apart, triangles down to 0.05 of their own area on the canvas -- and the lay puts two whorls of
 * jumbled cells (3,851 of 45,834 faces outside the engine's gate, scales 0.12 to 9.7); the engine keeps no surface there,
 * islands stay inside, and the draft has two holes its export cannot bridge.  The closing spans the place instead.
 * Returns the cells released; *pairs the offending pairs.  keep (may be NULL) takes the released cells as they were, so
 * that those the closing cannot close -- at the sheet's outline the closed strip is reopened -- can be put back
 * (crg_restore_jumps): measured the same day (round f6), left out they nibbled the laid notches of the outline into
 * scattered cells (29,503 cells reopened against 11,570) and the flattening got worse pass by pass. */
typedef struct CrgJumpKeep { size_t n; uint32_t *idx; float *pos; uint8_t *state; int32_t *ring; } CrgJumpKeep;

static void crg_jump_keep_free(CrgJumpKeep *k) { free(k->idx); free(k->pos); free(k->state); free(k->ring); memset(k, 0, sizeof *k); }

static size_t crg_release_jumps(CloseupRidgegrowGrid *g, double ratio, size_t *pairs, CrgJumpKeep *keep)
{
    const size_t W = g->W, H = g->H, n = W * H;
    uint8_t *out = (uint8_t *)calloc(n ? n : 1, 1);
    size_t k = 0, released = 0;
    *pairs = 0;
    if (!out) return SIZE_MAX;
    for (k = 0; k < n; k++) {
        const size_t i = k % W, j = k / W;
        const size_t nb[2] = { k + 1, k + W };
        const int okn[2] = { i + 1 < W, j + 1 < H };
        int d = 0;
        if (!g->state[k]) continue;
        for (d = 0; d < 2; d++) {
            const float *A = &g->pos[3 * k], *B = NULL;
            double len = 0.0;
            if (!okn[d] || !g->state[nb[d]]) continue;
            B = &g->pos[3 * nb[d]];
            len = sqrt(((double)A[0] - B[0]) * ((double)A[0] - B[0]) + ((double)A[1] - B[1]) * ((double)A[1] - B[1]) +
                       ((double)A[2] - B[2]) * ((double)A[2] - B[2])) / g->cell;
            if (len <= ratio && len * ratio >= 1.0) continue;
            (*pairs)++;
            /* state 5 before the closing: a laid cell that took the accepted close-up's point (crg_lay_reanchor); at a jump it is
             * no anchor (the accepted close-up has parts that abut on the canvas and lie 55 voxels apart) */
            if (g->target[k] && (g->state[k] == 2 || g->state[k] == 4 || g->state[k] == 5)) out[k] = 1;
            if (g->target[nb[d]] && (g->state[nb[d]] == 2 || g->state[nb[d]] == 4 || g->state[nb[d]] == 5)) out[nb[d]] = 1;
        }
    }
    for (k = 0; k < n; k++) released += out[k];
    if (keep) {
        memset(keep, 0, sizeof *keep);
        keep->idx = (uint32_t *)malloc((released ? released : 1) * sizeof *keep->idx); keep->pos = (float *)malloc((released ? released : 1) * 3 * sizeof *keep->pos);
        keep->state = (uint8_t *)malloc(released ? released : 1); keep->ring = (int32_t *)malloc((released ? released : 1) * sizeof *keep->ring);
        if (!keep->idx || !keep->pos || !keep->state || !keep->ring) { crg_jump_keep_free(keep); free(out); return SIZE_MAX; }
    }
    for (k = 0; k < n; k++) {
        if (!out[k]) continue;
        if (keep) {
            keep->idx[keep->n] = (uint32_t)k; memcpy(&keep->pos[3 * keep->n], &g->pos[3 * k], 3 * sizeof *keep->pos);
            keep->state[keep->n] = g->state[k]; keep->ring[keep->n] = g->ring ? g->ring[k] : 0; keep->n++;
        }
        g->state[k] = 0;
        if (g->ring) g->ring[k] = -1;
    }
    free(out);
    return released;
}

/* The released cells that are empty still (the closing did not close them, or its membrane was reopened) are what they
 * were: state, position, ring.  Returns the cells put back. */
static size_t crg_restore_jumps(CloseupRidgegrowGrid *g, const CrgJumpKeep *keep)
{
    size_t k = 0, back = 0;
    for (k = 0; k < keep->n; k++) {
        const size_t c = keep->idx[k];
        if (g->state[c] != 0) continue;
        g->state[c] = keep->state[k]; memcpy(&g->pos[3 * c], &keep->pos[3 * k], 3 * sizeof *keep->pos);
        if (g->ring) g->ring[c] = keep->ring[k];
        back++;
    }
    return back;
}

static int crg_selftest_release_jumps(void)
{
    /* a 12 x 6 raster of 2 px cells, a flat sheet; the left half accepted (state 1), the right half laid (target, state 2).
     * One laid cell is 12 vox off the sheet (steps of 6 cells to its four neighbours): it and its four neighbours go.  Two
     * laid cells are put at one point (a step of nothing): both go.  An accepted cell 12 vox off stays, and so does the
     * accepted cell beside it; the laid cell beside it goes */
    enum { TW = 12, TH = 6, TN = TW * TH };
    CloseupRidgegrowGrid g;
    uint8_t state[TN], target[TN], want[TN];
    float pos[TN * 3];
    int32_t ring[TN];
    CrgJumpKeep jk;
    size_t k = 0, pairs = 0, released = 0, back = 0, bad = 0;
    memset(&g, 0, sizeof g); memset(&jk, 0, sizeof jk);
    g.W = TW; g.H = TH; g.cell = 2.0; g.state = state; g.target = target; g.pos = pos; g.ring = ring;
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW;
        state[k] = (uint8_t)(i < 6 ? 1 : 2); target[k] = (uint8_t)(i >= 6); ring[k] = 0; want[k] = state[k];
        pos[3 * k] = 0.0f; pos[3 * k + 1] = (float)(2.0 * (double)(k / TW)); pos[3 * k + 2] = (float)(2.0 * (double)i);
    }
    pos[3 * (2 * TW + 9)] = 12.0f;                                         /* the laid cell (9, 2) off the sheet */
    want[2 * TW + 9] = want[2 * TW + 8] = want[2 * TW + 10] = want[1 * TW + 9] = want[3 * TW + 9] = 0;
    memcpy(&pos[3 * (4 * TW + 11)], &pos[3 * (4 * TW + 10)], 3 * sizeof *pos);   /* (11, 4) on top of (10, 4) */
    want[4 * TW + 10] = want[4 * TW + 11] = 0;
    pos[3 * (4 * TW + 5)] = 12.0f;                                         /* the accepted cell (5, 4) off the sheet: stays */
    want[4 * TW + 6] = 0;                                                  /* ... the laid cell beside it goes */
    released = crg_release_jumps(&g, 3.0, &pairs, &jk);
    for (k = 0; k < TN; k++) bad += state[k] != want[k];
    if (released != 8 || jk.n != 8) bad++;
    state[2 * TW + 9] = 4; pos[3 * (2 * TW + 9)] = 0.0f;                   /* the closing closed (9, 2); the others stay empty */
    back = crg_restore_jumps(&g, &jk);
    for (k = 0; k < TN; k++) {
        const int was = (k % TW) >= 6 ? 2 : 1;
        bad += state[k] != (k == 2 * TW + 9 ? 4 : was);
    }
    if (back != 7 || pos[3 * (4 * TW + 11) + 2] != pos[3 * (4 * TW + 10) + 2] || pos[3 * (2 * TW + 9)] != 0.0f) bad++;
    crg_jump_keep_free(&jk);
    fprintf(stderr, "[closeup_ridgegrow] selftest: jumps: %zu pairs out of range, %zu laid cells released, %zu put back where nothing closed them, %zu "
                    "wrong: %s\n", pairs, released, back, bad,
            bad ? "FAILED" : "ok (a laid cell at a jump or on top of its neighbour goes; an accepted cell stays; what stays open comes back)");
    return bad != 0;
}

/* --- accepted cells are the accepted close-up's ------------------------------------------------------------------------ */

/* The measured faces of the accepted close-up's own surface, binned, for one question: does a point lie on it?  A surface
 * that went through lattices and flattenings carries the accepted papyrus as resampled vertices; one that lies on no face of
 * the accepted surface was made by a resampling step, not measured (measured 2026-11-10, PHerc0358 bc1467: 2,432 such
 * vertices in a flattened surface, the farthest 4,200 voxels away, taken for accepted cells by the next lay). */
typedef struct CrgRef {
    MeshBinData m;
    int32_t *faces;            /* the faces of three measured vertices */
    size_t nf;
    double lo[3], size;
    long n[3];
    int32_t *start, *item;     /* per bin, the faces whose box touches it */
    int32_t *fchart;           /* per face, the chart of its first vertex (NULL when the reference has no chart file) */
} CrgRef;

static void crg_ref_free(CrgRef *r)
{
    if (r->m.verts) MeshBin_dispose(&r->m);
    free(r->faces); free(r->start); free(r->item); free(r->fchart);
    memset(r, 0, sizeof *r);
}

/* squared distance from p to the triangle a b c, and the nearest point q of it (Ericson, Real-Time Collision Detection
 * 5.1.5) */
static double crg_point_tri(const double p[3], const float *a, const float *b, const float *c, double q[3])
{
    double ab[3], ac[3], ap[3], bp[3], cp[3], d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, va = 0, vb = 0, vc = 0, v = 0, w = 0, den = 0;
    int k = 0;
    for (k = 0; k < 3; k++) { ab[k] = (double)b[k] - a[k]; ac[k] = (double)c[k] - a[k]; ap[k] = p[k] - a[k]; bp[k] = p[k] - b[k]; cp[k] = p[k] - c[k]; }
    for (k = 0; k < 3; k++) { d1 += ab[k] * ap[k]; d2 += ac[k] * ap[k]; d3 += ab[k] * bp[k]; d4 += ac[k] * bp[k]; d5 += ab[k] * cp[k]; d6 += ac[k] * cp[k]; }
    if (d1 <= 0.0 && d2 <= 0.0) { for (k = 0; k < 3; k++) q[k] = a[k]; }
    else if (d3 >= 0.0 && d4 <= d3) { for (k = 0; k < 3; k++) q[k] = b[k]; }
    else if (d6 >= 0.0 && d5 <= d6) { for (k = 0; k < 3; k++) q[k] = c[k]; }
    else {
        vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4;
        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { v = d1 - d3 != 0.0 ? d1 / (d1 - d3) : 0.0; for (k = 0; k < 3; k++) q[k] = a[k] + v * ab[k]; }
        else if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { w = d2 - d6 != 0.0 ? d2 / (d2 - d6) : 0.0; for (k = 0; k < 3; k++) q[k] = a[k] + w * ac[k]; }
        else if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) {
            w = (d4 - d3) + (d5 - d6) != 0.0 ? (d4 - d3) / ((d4 - d3) + (d5 - d6)) : 0.0;
            for (k = 0; k < 3; k++) q[k] = b[k] + w * ((double)c[k] - b[k]);
        } else {
            den = va + vb + vc;
            if (den == 0.0) { for (k = 0; k < 3; k++) q[k] = a[k]; }
            else { v = vb / den; w = vc / den; for (k = 0; k < 3; k++) q[k] = a[k] + v * ab[k] + w * ac[k]; }
        }
    }
    return (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]);
}

static double crg_point_tri2(const double p[3], const float *a, const float *b, const float *c)
{
    double q[3];
    return crg_point_tri(p, a, b, c, q);
}

/* Bin r->faces (r->nf of them over r->m.verts) in cubes of `size` voxels.  0, or -1 (memory, or too many bins). */
static int crg_ref_build(CrgRef *r, double size)
{
    double hi[3] = { -1e300, -1e300, -1e300 };
    size_t v = 0, f = 0, nb = 0, total = 0;
    int pass = 0, k = 0;
    r->size = size;
    r->lo[0] = r->lo[1] = r->lo[2] = 1e300;
    for (v = 0; v < r->m.nv; v++)
        for (k = 0; k < 3; k++) {
            const double x = r->m.verts[3 * v + (size_t)k];
            if (x < r->lo[k]) r->lo[k] = x;
            if (x > hi[k]) hi[k] = x;
        }
    if (r->m.nv == 0) { r->lo[0] = r->lo[1] = r->lo[2] = 0.0; hi[0] = hi[1] = hi[2] = 0.0; }
    for (k = 0; k < 3; k++) r->n[k] = (long)floor((hi[k] - r->lo[k]) / size) + 1;
    if ((double)r->n[0] * (double)r->n[1] * (double)r->n[2] > 6.4e7) return -1;
    nb = (size_t)r->n[0] * (size_t)r->n[1] * (size_t)r->n[2];
    r->start = (int32_t *)calloc(nb + 1, sizeof *r->start);
    if (!r->start) return -1;
    for (pass = 0; pass < 2; pass++) {
        for (f = 0; f < r->nf; f++) {
            const int32_t *F = &r->faces[3 * f];
            long b0[3], b1[3], i = 0, j = 0, l = 0;
            for (k = 0; k < 3; k++) {
                const double x0 = r->m.verts[3 * (size_t)F[0] + (size_t)k], x1 = r->m.verts[3 * (size_t)F[1] + (size_t)k], x2 = r->m.verts[3 * (size_t)F[2] + (size_t)k];
                const double mn = x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2), mx = x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2);
                b0[k] = (long)floor((mn - r->lo[k]) / size); b1[k] = (long)floor((mx - r->lo[k]) / size);
                if (b0[k] < 0) b0[k] = 0;
                if (b1[k] >= r->n[k]) b1[k] = r->n[k] - 1;
            }
            for (i = b0[0]; i <= b1[0]; i++)
                for (j = b0[1]; j <= b1[1]; j++)
                    for (l = b0[2]; l <= b1[2]; l++) {
                        const size_t bin = ((size_t)i * (size_t)r->n[1] + (size_t)j) * (size_t)r->n[2] + (size_t)l;
                        if (pass == 0) r->start[bin + 1]++;
                        else r->item[r->start[bin]++] = (int32_t)f;
                    }
        }
        if (pass == 0) {
            for (v = 0; v < nb; v++) {
                total += (size_t)r->start[v + 1];
                if (total > (size_t)INT32_MAX) return -1;
                r->start[v + 1] += r->start[v];
            }
            r->item = (int32_t *)malloc((total ? total : 1) * sizeof *r->item);
            if (!r->item) return -1;
        } else {                                  /* the fill moved every start to its bin's end: shift back */
            for (v = nb; v > 0; v--) r->start[v] = r->start[v - 1];
            r->start[0] = 0;
        }
    }
    return 0;
}

/* The reference: <stem>_surface.vmesh and its _surface_attr.u8; the faces of three measured vertices (attr 1 or 3). */
static int crg_ref_load(const char *stem, double size, CrgRef *r)
{
    char path[2300];
    uint8_t *attr = NULL;
    int32_t *vchart = NULL;
    size_t f = 0;
    memset(r, 0, sizeof *r);
    snprintf(path, sizeof path, "%s_surface.vmesh", stem);
    if (MeshBin_read_precise_malloc(path, &r->m) != 0 || r->m.nv == 0 || r->m.nf == 0) return -1;
    snprintf(path, sizeof path, "%s_surface_attr.u8", stem);
    attr = (uint8_t *)crg_read(path, r->m.nv);
    r->faces = (int32_t *)malloc(r->m.nf * 3 * sizeof *r->faces);
    if (!attr || !r->faces) { free(attr); crg_ref_free(r); return -1; }
    snprintf(path, sizeof path, "%s_surface_chart.i32", stem);
    vchart = (int32_t *)crg_read(path, r->m.nv * sizeof *vchart);        /* optional: the faces' charts */
    if (vchart) {
        r->fchart = (int32_t *)malloc(r->m.nf * sizeof *r->fchart);
        if (!r->fchart) { free(attr); free(vchart); crg_ref_free(r); return -1; }
    }
    for (f = 0; f < r->m.nf; f++) {
        const int32_t *F = &r->m.faces[3 * f];
        if (F[0] < 0 || F[1] < 0 || F[2] < 0 || (size_t)F[0] >= r->m.nv || (size_t)F[1] >= r->m.nv || (size_t)F[2] >= r->m.nv) continue;
        if (!((attr[F[0]] == 1 || attr[F[0]] == 3) && (attr[F[1]] == 1 || attr[F[1]] == 3) && (attr[F[2]] == 1 || attr[F[2]] == 3))) continue;
        if (r->fchart) r->fchart[r->nf] = vchart[F[0]];
        memcpy(&r->faces[3 * r->nf], F, 3 * sizeof *r->faces); r->nf++;
    }
    free(attr); free(vchart);
    if (crg_ref_build(r, size) != 0) { crg_ref_free(r); return -1; }
    return 0;
}

/* Does p lie within `reach` voxels of a face of the reference?  (reach <= the bins' size) */
static int crg_ref_on(const CrgRef *r, const double p[3], double reach)
{
    long b0[3], b1[3], i = 0, j = 0, l = 0;
    int k = 0;
    for (k = 0; k < 3; k++) {
        b0[k] = (long)floor((p[k] - reach - r->lo[k]) / r->size); b1[k] = (long)floor((p[k] + reach - r->lo[k]) / r->size);
        if (b1[k] < 0 || b0[k] >= r->n[k]) return 0;
        if (b0[k] < 0) b0[k] = 0;
        if (b1[k] >= r->n[k]) b1[k] = r->n[k] - 1;
    }
    for (i = b0[0]; i <= b1[0]; i++)
        for (j = b0[1]; j <= b1[1]; j++)
            for (l = b0[2]; l <= b1[2]; l++) {
                const size_t bin = ((size_t)i * (size_t)r->n[1] + (size_t)j) * (size_t)r->n[2] + (size_t)l;
                int32_t q = 0;
                for (q = r->start[bin]; q < r->start[bin + 1]; q++) {
                    const int32_t *F = &r->faces[3 * (size_t)r->item[q]];
                    if (crg_point_tri2(p, &r->m.verts[3 * (size_t)F[0]], &r->m.verts[3 * (size_t)F[1]], &r->m.verts[3 * (size_t)F[2]]) <= reach * reach) return 1;
                }
            }
    return 0;
}

/* The nearest point of the reference within `reach` voxels of p: q, and the face it lies on.  1 when there is one.  With
 * over >= 0 the point must lie over that face: the part of p - q along the face is at most `over` voxels (beside the
 * sheet's border the nearest point is on the border's edge, and p is not on the sheet). */
static int crg_ref_nearest(const CrgRef *r, const double p[3], double reach, double over, double q[3], int32_t *face)
{
    long b0[3], b1[3], i = 0, j = 0, l = 0;
    double best = reach * reach;
    int k = 0, found = 0;
    for (k = 0; k < 3; k++) {
        b0[k] = (long)floor((p[k] - reach - r->lo[k]) / r->size); b1[k] = (long)floor((p[k] + reach - r->lo[k]) / r->size);
        if (b1[k] < 0 || b0[k] >= r->n[k]) return 0;
        if (b0[k] < 0) b0[k] = 0;
        if (b1[k] >= r->n[k]) b1[k] = r->n[k] - 1;
    }
    for (i = b0[0]; i <= b1[0]; i++)
        for (j = b0[1]; j <= b1[1]; j++)
            for (l = b0[2]; l <= b1[2]; l++) {
                const size_t bin = ((size_t)i * (size_t)r->n[1] + (size_t)j) * (size_t)r->n[2] + (size_t)l;
                int32_t t = 0;
                for (t = r->start[bin]; t < r->start[bin + 1]; t++) {
                    const int32_t *F = &r->faces[3 * (size_t)r->item[t]];
                    double c[3];
                    const double d2 = crg_point_tri(p, &r->m.verts[3 * (size_t)F[0]], &r->m.verts[3 * (size_t)F[1]], &r->m.verts[3 * (size_t)F[2]], c);
                    if (d2 <= best) { best = d2; memcpy(q, c, 3 * sizeof *q); *face = r->item[t]; found = 1; }
                }
            }
    if (found && over >= 0.0) {
        const int32_t *F = &r->faces[3 * (size_t)*face];
        const float *A = &r->m.verts[3 * (size_t)F[0]], *B = &r->m.verts[3 * (size_t)F[1]], *C = &r->m.verts[3 * (size_t)F[2]];
        const double e1[3] = { (double)B[0] - A[0], (double)B[1] - A[1], (double)B[2] - A[2] }, e2[3] = { (double)C[0] - A[0], (double)C[1] - A[1], (double)C[2] - A[2] };
        double n[3] = { e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0] };
        const double ln = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        const double d[3] = { p[0] - q[0], p[1] - q[1], p[2] - q[2] };
        double dn = 0.0, along2 = 0.0;
        if (!(ln > 1e-12)) return 0;
        dn = (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]) / ln;
        along2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - dn * dn;
        if (along2 > over * over) return 0;
    }
    return found;
}

/* The accepted papyrus keeps its own points.  A DATA node (state 1) of the fill (chart >= label) that lies within `reach`
 * voxels of a measured face of the accepted close-up's own surface is accepted papyrus laid again: it takes the nearest
 * point of that face and the face's chart.  Measured 2026-11-10 (PHerc0358 bc1467): the lay strips the earlier fill and
 * keeps faces of three data vertices, so the accepted cells along every border with the fill lost their faces and came
 * back from the cut under the fill's chart, about 110,000 cells a round; after eleven rounds 24.2% of the accepted
 * papyrus was carried by such points.  Returns the nodes that took their own point back; *checked the fill's DATA nodes.
 * fill_from: the first chart of the re-run's fill.  It is `label` where every round lays all the fill again; with
 * "keep_fill" an earlier round's fill stays under its own chart, from fill_from up to label, and is no accepted papyrus:
 * the accepted reference does not judge it.  Measured 2026-11-11 (PHerc0358 bc1467, the first keep_fill round, r7 of run
 * bayK11k): judged as accepted papyrus off its surface, 2,575,273 of the kept fill's nodes became FILL nodes and the
 * lattice held 3.99 M nodes in 8,541 pieces where the round before held 6.60 M in 630. */
static size_t crg_reanchor_nodes(const CrgRef *ref, double reach, int32_t label, int32_t fill_from, size_t nn, uint8_t *state, float *pos, int32_t *nchart,
                                 size_t *checked, size_t *off)
{
    size_t moved = 0, chk = 0, gone = 0;
    long k = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8192) reduction(+ : moved, chk)
#endif
    for (k = 0; k < (long)nn; k++) {
        double p[3], q[3];
        int32_t face = -1;
        int c = 0;
        if (state[k] != 1 || nchart[k] < label) continue;
        chk++;
        for (c = 0; c < 3; c++) p[c] = (double)pos[3 * (size_t)k + (size_t)c];
        if (!crg_ref_nearest(ref, p, reach, (double)SHEET_LAY_OVER_VOX, q, &face)) continue;
        for (c = 0; c < 3; c++) pos[3 * (size_t)k + (size_t)c] = (float)q[c];
        nchart[k] = ref->fchart[face];
        moved++;
    }
    /* an accepted-chart node on no measured face of the accepted close-up is a blend inside a face that joins two parts of it:
     * no accepted papyrus, a FILL node */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8192) reduction(+ : gone)
#endif
    for (k = 0; k < (long)nn; k++) {
        double p[3];
        int c = 0;
        if (state[k] != 1 || nchart[k] < 0 || nchart[k] >= fill_from) continue;
        for (c = 0; c < 3; c++) p[c] = (double)pos[3 * (size_t)k + (size_t)c];
        if (crg_ref_on(ref, p, reach)) continue;
        state[k] = 2;
        gone++;
    }
    *checked = chk;
    *off = gone;
    return moved;
}

/* Before any laid cell is judged: one that lies within `reach` voxels of a measured face of the accepted close-up's own
 * surface is accepted papyrus laid again.  It takes the nearest point of that face and becomes a known cell at the patch's
 * rim (state 5: meshed with the patch, never taken out).  Returns their number. */
static size_t crg_lay_reanchor(CloseupRidgegrowGrid *g, const CrgRef *ref, double reach)
{
    const size_t n = g->W * g->H;
    size_t back = 0;
    long k = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8192) reduction(+ : back)
#endif
    for (k = 0; k < (long)n; k++) {
        double p[3], q[3];
        int32_t face = -1;
        int c = 0;
        if (!g->target[k] || g->state[k] != 2) continue;
        for (c = 0; c < 3; c++) p[c] = (double)g->pos[3 * (size_t)k + (size_t)c];
        if (!crg_ref_nearest(ref, p, reach, (double)SHEET_LAY_OVER_VOX, q, &face)) continue;
        for (c = 0; c < 3; c++) g->pos[3 * (size_t)k + (size_t)c] = (float)q[c];
        g->state[k] = 5;
        back++;
    }
    return back;
}

static int crg_selftest_ref(void)
{
    /* the reference: a flat sheet of 10 x 10 quads of 2 voxels at height 0, without the two quads at (4..5, 4): a hole of
     * 4 x 2 voxels.  A point on the sheet and one 1 voxel above it are on it; 3 voxels above, in the hole's middle, 500
     * voxels away and beyond the bins they are not.  The distance to one triangle: its inside, an edge, a corner */
    enum { TQ = 10, TV = (TQ + 1) * (TQ + 1) };
    CrgRef r;
    const float ta[3] = { 0.0f, 0.0f, 0.0f }, tb[3] = { 4.0f, 0.0f, 0.0f }, tc[3] = { 0.0f, 4.0f, 0.0f };
    const double inside[3] = { 1.0, 1.0, 3.0 }, edge[3] = { 2.0, -2.0, 0.0 }, corner[3] = { -3.0, -4.0, 0.0 };
    const double on[3] = { 0.0, 7.3, 11.1 }, above1[3] = { 1.0, 7.3, 11.1 }, above3[3] = { 3.0, 7.3, 11.1 }, hole[3] = { 0.0, 9.0, 10.0 },
                 away[3] = { 0.0, 500.0, 500.0 }, off[3] = { 0.0, -40.0, 5.0 };
    size_t v = 0, bad = 0;
    int i = 0, j = 0;
    memset(&r, 0, sizeof r);
    r.m.verts = (float *)malloc(TV * 3 * sizeof *r.m.verts); r.faces = (int32_t *)malloc(TQ * TQ * 6 * sizeof *r.faces);
    if (!r.m.verts || !r.faces) { free(r.m.verts); free(r.faces); return 1; }
    r.m.nv = TV;
    for (v = 0; v < TV; v++) { r.m.verts[3 * v] = 0.0f; r.m.verts[3 * v + 1] = (float)(2 * (v / (TQ + 1))); r.m.verts[3 * v + 2] = (float)(2 * (v % (TQ + 1))); }
    for (j = 0; j < TQ; j++)
        for (i = 0; i < TQ; i++) {
            const int32_t a = (int32_t)(j * (TQ + 1) + i);
            if (j == 4 && (i == 4 || i == 5)) continue;
            r.faces[3 * r.nf] = a; r.faces[3 * r.nf + 1] = a + 1; r.faces[3 * r.nf + 2] = a + TQ + 2; r.nf++;
            r.faces[3 * r.nf] = a; r.faces[3 * r.nf + 1] = a + TQ + 2; r.faces[3 * r.nf + 2] = a + TQ + 1; r.nf++;
        }
    bad += crg_ref_build(&r, 16.0) != 0;
    bad += fabs(crg_point_tri2(inside, ta, tb, tc) - 9.0) > 1e-9 || fabs(crg_point_tri2(edge, ta, tb, tc) - 4.0) > 1e-9 || fabs(crg_point_tri2(corner, ta, tb, tc) - 25.0) > 1e-9;
    if (!bad) {
        bad += !crg_ref_on(&r, on, 1.5) || !crg_ref_on(&r, above1, 1.5) || crg_ref_on(&r, above3, 1.5) || crg_ref_on(&r, hole, 0.9) || !crg_ref_on(&r, hole, 1.1) ||
               crg_ref_on(&r, away, 1.5) || crg_ref_on(&r, off, 1.5);
    }
    if (!bad) {   /* the nearest point; and five lattice nodes: a fill node 0.8 vox over the sheet takes the sheet's point and chart 7, one 3 vox
                   * over it, one beside the sheet, an accepted node and a membrane stay as they are */
        double q[3] = { 9.0, 9.0, 9.0 };
        int32_t face = -1, nch[6] = { 99, 99, 99, 5, 99, 5 };
        uint8_t nst[6] = { 1, 1, 1, 1, 2, 1 };
        float np[18] = { 0.8f, 7.3f, 11.1f,   3.0f, 7.3f, 11.1f,   0.5f, -3.0f, 5.0f,   0.8f, 3.0f, 3.0f,   0.8f, 5.0f, 5.0f,   6.0f, 3.0f, 3.0f };
        size_t chk = 0, mv = 0, f2 = 0, offn = 0;
        r.fchart = (int32_t *)malloc(r.nf * sizeof *r.fchart);
        if (!r.fchart) bad++;
        else {
            for (f2 = 0; f2 < r.nf; f2++) r.fchart[f2] = 7;
            bad += !crg_ref_nearest(&r, above1, 1.5, 0.25, q, &face) || fabs(q[0]) > 1e-6 || fabs(q[1] - 7.3) > 1e-5 || fabs(q[2] - 11.1) > 1e-5 || face < 0;
            bad += crg_ref_nearest(&r, above3, 1.5, 0.25, q, &face) != 0;
            {   /* a point 0.5 vox over the sheet's plane and 1 vox outside its border: within reach of the border's edge, but
                 * not over the sheet */
                const double beside[3] = { 0.5, -1.0, 5.0 };
                bad += !crg_ref_nearest(&r, beside, 1.5, -1.0, q, &face) || crg_ref_nearest(&r, beside, 1.5, 0.25, q, &face) != 0;
            }
            mv = crg_reanchor_nodes(&r, 1.5, 99, 99, 6, nst, np, nch, &chk, &offn);   /* the sixth: an accepted node 6 vox off the sheet: FILL */
            {   /* an earlier round's fill that stays ("keep_fill"): its chart lies at or past fill_from and the accepted
                 * reference does not judge it; without that it is a node under an accepted chart off the surface */
                uint8_t est[1] = { 1 };
                float ep[3] = { 40.0f, 40.0f, 40.0f };
                int32_t ech[1] = { 50 };
                size_t c2 = 0, o2 = 0;
                (void)crg_reanchor_nodes(&r, 1.5, 99, 40, 1, est, ep, ech, &c2, &o2);
                bad += est[0] != 1 || o2 != 0 || ech[0] != 50;
                (void)crg_reanchor_nodes(&r, 1.5, 99, 99, 1, est, ep, ech, &c2, &o2);
                bad += est[0] != 2 || o2 != 1;
            }
            bad += mv != 1 || chk != 3 || nch[0] != 7 || fabs((double)np[0]) > 1e-6 || nch[1] != 99 || np[3] != 3.0f || nch[2] != 99 || nch[3] != 5 ||
                   np[9] != 0.8f || nch[4] != 99 || np[12] != 0.8f || offn != 1 || nst[5] != 2 || nst[3] != 1;
            {   /* the lay's own: of four laid cells the one on the sheet is a known cell at the rim with the sheet's point; an
                 * accepted cell and a cell that is no target stay */
                CloseupRidgegrowGrid lg;
                uint8_t lst[4] = { 2, 2, 1, 2 }, ltg[4] = { 1, 1, 0, 0 };
                float lp[12] = { 0.8f, 7.3f, 11.1f,   3.0f, 7.3f, 11.1f,   0.8f, 3.0f, 3.0f,   0.8f, 5.0f, 5.0f };
                size_t lb = 0;
                memset(&lg, 0, sizeof lg);
                lg.W = 4; lg.H = 1; lg.cell = 2.0; lg.state = lst; lg.target = ltg; lg.pos = lp;
                lb = crg_lay_reanchor(&lg, &r, 1.5);
                bad += lb != 1 || lst[0] != 5 || fabs((double)lp[0]) > 1e-6 || lst[1] != 2 || lp[3] != 3.0f || lst[2] != 1 || lp[6] != 0.8f || lst[3] != 2 ||
                       lp[9] != 0.8f;
            }
        }
    }
    fprintf(stderr, "[closeup_ridgegrow] selftest: the accepted reference: %zu faces binned; on the sheet, above it, in a hole, away; the nearest point; "
                    "a fill node on the sheet takes its point and chart back: %zu wrong: %s\n", r.nf, bad, bad ? "FAILED" : "ok");
    free(r.m.verts); r.m.verts = NULL;
    free(r.faces); free(r.start); free(r.item); free(r.fchart);
    return bad != 0;
}

/* --- the fill is one piece with the sheet ------------------------------------------------------------------------------ */

static size_t crg_uf_find(int32_t *parent, size_t x)
{
    while ((size_t)parent[x] != x) { parent[x] = parent[(size_t)parent[x]]; x = (size_t)parent[x]; }
    return x;
}

static int crg_cell_measured(uint8_t s) { return s == 1 || s == 2 || s == 5; }

/* The laid cells that hold no piece of surface with the sheet.  The close-up engine meshes a quad of four measured cells
 * and derives nothing from a membrane, and the export bridges a hole only when ONE piece of surface borders it
 * (TifXYZ_bridge: "a bridge never joins two pieces").  So a laid cell (a target cell of state 2) in no quad of four measured
 * cells (states 1, 2, 5), or in a piece of such quads -- quads that share a cell -- with no accepted cell in it (state 1 or
 * 5), is no part of the sheet: an island in a place the lay could not lay.  Not a size rule: an island of any size goes, a
 * piece that holds one quad with the accepted surface stays.  Measured 2026-11-10 (PHerc0358 bc1467, draft 4f7f29): 30
 * holes of the export stayed open for bordering two pieces, the two at the pinched spot (3,448 + 2,293 px) among them.
 * mark[k] = 1 for each such cell; returns their number, SIZE_MAX on no memory. */
static size_t crg_mark_islands(const CloseupRidgegrowGrid *g, uint8_t *mark)
{
    const size_t W = g->W, H = g->H, n = W * H;
    int32_t *parent = NULL;
    uint8_t *flag = NULL;       /* bit 1: the cell is in a quad; bit 2 (at a root): its piece holds an accepted cell */
    size_t k = 0, i = 0, j = 0, marked = 0;
    memset(mark, 0, n);
    if (n > (size_t)INT32_MAX) return SIZE_MAX;
    parent = (int32_t *)malloc((n ? n : 1) * sizeof *parent); flag = (uint8_t *)calloc(n ? n : 1, 1);
    if (!parent || !flag) { free(parent); free(flag); return SIZE_MAX; }
    for (k = 0; k < n; k++) parent[k] = (int32_t)k;
    for (j = 0; j + 1 < H; j++)
        for (i = 0; i + 1 < W; i++) {
            const size_t a = j * W + i, q[4] = { a, a + 1, a + W, a + W + 1 };
            size_t ra = 0;
            int c = 0;
            if (!crg_cell_measured(g->state[q[0]]) || !crg_cell_measured(g->state[q[1]]) || !crg_cell_measured(g->state[q[2]]) ||
                !crg_cell_measured(g->state[q[3]])) continue;
            ra = crg_uf_find(parent, a);
            for (c = 0; c < 4; c++) {
                const size_t rb = crg_uf_find(parent, q[c]);
                flag[q[c]] |= 1;
                if (rb != ra) parent[rb] = (int32_t)ra;
            }
        }
    for (k = 0; k < n; k++) if ((flag[k] & 1) && (g->state[k] == 1 || g->state[k] == 5)) flag[crg_uf_find(parent, k)] |= 2;
    for (k = 0; k < n; k++)
        if (g->target[k] && g->state[k] == 2 && (!(flag[k] & 1) || !(flag[crg_uf_find(parent, k)] & 2))) { mark[k] = 1; marked++; }
    free(parent); free(flag);
    return marked;
}

/* Before the closing: those cells are taken out, outright, to a fixed point (a cell that loses its last quad goes in the next
 * sweep).  Returns the cells released (SIZE_MAX on no memory); *sweeps the sweeps that released any. */
static size_t crg_release_islands(CloseupRidgegrowGrid *g, size_t *sweeps)
{
    const size_t n = g->W * g->H;
    uint8_t *mark = (uint8_t *)malloc(n ? n : 1);
    size_t total = 0, k = 0;
    *sweeps = 0;
    if (!mark) return SIZE_MAX;
    for (;;) {
        const size_t m = crg_mark_islands(g, mark);
        if (m == SIZE_MAX) { free(mark); return SIZE_MAX; }
        if (m == 0) break;
        for (k = 0; k < n; k++) if (mark[k]) { g->state[k] = 0; if (g->ring) g->ring[k] = -1; }
        total += m; (*sweeps)++;
    }
    free(mark);
    return total;
}

static int crg_selftest_islands(void)
{
    /* a 14 x 8 raster, flat.  Columns 0..3 accepted; columns 4..7 laid, every row: the fill, one piece with the sheet.  A laid
     * filament one cell wide (row 3, columns 8..10) holds no quad: goes.  A laid 2 x 2 block alone (columns 11..12, rows 1..2)
     * holds a quad but no accepted cell: goes.  A laid 2 x 2 block (columns 11..12, rows 5..6) joined to the fill by
     * membrane cells only (columns 8..10, rows 5..6, state 4): goes, the membranes stay */
    enum { TW = 14, TH = 8, TN = TW * TH };
    CloseupRidgegrowGrid g;
    uint8_t state[TN], target[TN], want[TN];
    float pos[TN * 3];
    int32_t ring[TN];
    size_t k = 0, sweeps = 0, released = 0, bad = 0;
    memset(&g, 0, sizeof g);
    g.W = TW; g.H = TH; g.cell = 2.0; g.state = state; g.target = target; g.pos = pos; g.ring = ring;
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        state[k] = (uint8_t)(i < 4 ? 1 : i < 8 ? 2 : 0); target[k] = (uint8_t)(i >= 4); ring[k] = 0;
        if (j == 3 && i >= 8 && i <= 10) state[k] = 2;
        if ((i == 11 || i == 12) && (j == 1 || j == 2)) state[k] = 2;
        if ((i == 11 || i == 12) && (j == 5 || j == 6)) state[k] = 2;
        if (i >= 8 && i <= 10 && (j == 5 || j == 6)) state[k] = 4;
        want[k] = (uint8_t)(i < 4 ? 1 : i < 8 ? 2 : (i >= 8 && i <= 10 && (j == 5 || j == 6)) ? 4 : 0);
        pos[3 * k] = 0.0f; pos[3 * k + 1] = (float)(2.0 * (double)j); pos[3 * k + 2] = (float)(2.0 * (double)i);
    }
    released = crg_release_islands(&g, &sweeps);
    for (k = 0; k < TN; k++) bad += state[k] != want[k];
    if (released != 11 || sweeps != 1) bad++;
    fprintf(stderr, "[closeup_ridgegrow] selftest: one piece: %zu laid cells with no piece of surface with the sheet released in %zu sweep(s), %zu "
                    "wrong: %s\n", released, sweeps, bad,
            bad ? "FAILED" : "ok (a filament, a block alone and a block behind a membrane go; the fill and the membranes stay)");
    return bad != 0;
}

/* The accepted papyrus keeps its border with the fill.  After the earlier fill is stripped, a face that joins accepted
 * vertices (data[v]) to fill vertices is gone, and a cell whose centre lies in it would be laid again -- one cell's width
 * along every such border, each round (measured 2026-11-10, PHerc0358 bc1467: about 110,000 cells a round; after eleven
 * rounds 24% of the accepted papyrus was carried by points laid from the cut).  Such a cell, still empty, is a known cell
 * when the corner of the face nearest its centre is an accepted vertex: it takes the face's point at its centre, unless
 * that point lies over `gate` times the canvas distance (plus a cell) from the accepted corner in 3-D -- a membrane's or a
 * jump's corner pulls it away -- then it stays empty and is laid again.  With ref (the accepted close-up's own surface)
 * the cell is kept only where that point lies over a measured face of it (within `reach`, its offset along the face at
 * most `over`), and takes the face's point: beyond the accepted papyrus's own border the cell is the fill's.  verts, uv,
 * faces, data: the surface as it came, before the strip.  Returns the cells kept; *left those left to be laid again. */
static size_t crg_keep_border(CloseupRidgegrowGrid *g, const float *verts, const double *uv, size_t nv, const int32_t *faces, size_t nf, const uint8_t *data,
                              double gate, const CrgRef *ref, double reach_ref, double over, size_t *left)
{
    size_t f = 0, kept = 0;
    *left = 0;
    for (f = 0; f < nf; f++) {
        const int32_t F[3] = { faces[3 * f], faces[3 * f + 1], faces[3 * f + 2] };
        double ua = 0, va = 0, ub = 0, vb = 0, uc = 0, vc = 0, det = 0;
        long i0 = 0, i1 = 0, j0 = 0, j1 = 0, i = 0, j = 0;
        int nd = 0;
        if (F[0] < 0 || F[1] < 0 || F[2] < 0 || (size_t)F[0] >= nv || (size_t)F[1] >= nv || (size_t)F[2] >= nv) continue;
        nd = (data[F[0]] != 0) + (data[F[1]] != 0) + (data[F[2]] != 0);
        if (nd == 0 || nd == 3) continue;
        ua = uv[2 * (size_t)F[0]]; va = uv[2 * (size_t)F[0] + 1]; ub = uv[2 * (size_t)F[1]]; vb = uv[2 * (size_t)F[1] + 1];
        uc = uv[2 * (size_t)F[2]]; vc = uv[2 * (size_t)F[2] + 1];
        det = (ub - ua) * (vc - va) - (uc - ua) * (vb - va);
        if (fabs(det) < 1e-12) continue;
        i0 = (long)ceil((fmin(ua, fmin(ub, uc)) - g->u0) / g->cell - 0.5); i1 = (long)floor((fmax(ua, fmax(ub, uc)) - g->u0) / g->cell - 0.5);
        j0 = (long)ceil((fmin(va, fmin(vb, vc)) - g->v0) / g->cell - 0.5); j1 = (long)floor((fmax(va, fmax(vb, vc)) - g->v0) / g->cell - 0.5);
        for (j = j0; j <= j1; j++)
            for (i = i0; i <= i1; i++) {
                const double pu = g->u0 + ((double)i + 0.5) * g->cell, pv = g->v0 + ((double)j + 0.5) * g->cell;
                const double l1 = ((pu - ua) * (vc - va) - (uc - ua) * (pv - va)) / det, l2 = ((ub - ua) * (pv - va) - (pu - ua) * (vb - va)) / det;
                const double l[3] = { 1.0 - l1 - l2, l1, l2 };
                double p[3], d3 = 0.0, d2 = 0.0, reach = 0.0;
                size_t kk = 0;
                int c = 0, best = 0;
                if (l[0] < -1e-9 || l[1] < -1e-9 || l[2] < -1e-9 || i < 0 || j < 0 || (size_t)i >= g->W || (size_t)j >= g->H) continue;
                kk = (size_t)j * g->W + (size_t)i;
                if (g->state[kk]) continue;
                best = l[1] > l[0] ? (l[2] > l[1] ? 2 : 1) : (l[2] > l[0] ? 2 : 0);
                if (!data[F[best]]) continue;
                for (c = 0; c < 3; c++) {
                    p[c] = l[0] * verts[3 * (size_t)F[0] + (size_t)c] + l[1] * verts[3 * (size_t)F[1] + (size_t)c] + l[2] * verts[3 * (size_t)F[2] + (size_t)c];
                    d3 += (p[c] - verts[3 * (size_t)F[best] + (size_t)c]) * (p[c] - verts[3 * (size_t)F[best] + (size_t)c]);
                }
                d2 = sqrt((pu - uv[2 * (size_t)F[best]]) * (pu - uv[2 * (size_t)F[best]]) + (pv - uv[2 * (size_t)F[best] + 1]) * (pv - uv[2 * (size_t)F[best] + 1]));
                reach = gate * (d2 + g->cell);
                if (d3 > reach * reach) { (*left)++; continue; }
                if (ref) {
                    double q[3];
                    int32_t face = -1;
                    if (!crg_ref_nearest(ref, p, reach_ref, over, q, &face)) { (*left)++; continue; }
                    memcpy(p, q, sizeof q);
                }
                g->state[kk] = 1; g->target[kk] = 1;
                for (c = 0; c < 3; c++) g->pos[3 * kk + (size_t)c] = (float)p[c];
                kept++;
            }
    }
    return kept;
}

static int crg_selftest_keep_border(void)
{
    /* an 8 x 4 lattice of 2 px vertices, flat: columns 0..3 accepted, 4..7 the fill; the faces between columns 3 and 4 join
     * the two.  The raster holds the cells of the accepted faces only (as after the strip).  The cells whose centre lies in
     * a joining face nearer an accepted vertex come back; with the fill's column 4 lifted 40 vox (a membrane over a pocket)
     * none does */
    enum { TI = 8, TJ = 4, TV = TI * TJ, TF = (TI - 1) * (TJ - 1) * 2 };
    CloseupRidgegrowGrid g;
    float verts[TV * 3];
    double uv[TV * 2];
    int32_t faces[TF * 3], kfaces[TF * 3];
    uint8_t data[TV];
    size_t v = 0, nf = 0, nk = 0, kept = 0, left = 0, kept2 = 0, left2 = 0, known0 = 0, known1 = 0, k = 0, bad = 0;
    int i = 0, j = 0, pass = 0;
    for (pass = 0; pass < 2; pass++) {
        nf = nk = 0;
        for (v = 0; v < TV; v++) {
            const size_t vi = v % TI, vj = v / TI;
            verts[3 * v] = (pass == 1 && vi == 4) ? 40.0f : 0.0f; verts[3 * v + 1] = (float)(2.0 * (double)vj); verts[3 * v + 2] = (float)(2.0 * (double)vi);
            uv[2 * v] = 10.0 + 2.0 * (double)vi; uv[2 * v + 1] = 10.0 + 2.0 * (double)vj;
            data[v] = (uint8_t)(vi < 4);
        }
        for (j = 0; j + 1 < TJ; j++)
            for (i = 0; i + 1 < TI; i++) {
                const int32_t a = (int32_t)(j * TI + i);
                const int32_t q[2][3] = { { a, a + 1, a + TI + 1 }, { a, a + TI + 1, a + TI } };
                int t = 0;
                for (t = 0; t < 2; t++) {
                    memcpy(&faces[3 * nf], q[t], sizeof q[t]); nf++;
                    if (data[q[t][0]] && data[q[t][1]] && data[q[t][2]]) { memcpy(&kfaces[3 * nk], q[t], sizeof q[t]); nk++; }
                }
            }
        if (CloseupRidgegrow_raster(verts, uv, TV, kfaces, nk, data, 2.0, 0.0, &g) != 0) return 1;
        for (k = 0, known0 = 0; k < g.W * g.H; k++) known0 += g.state[k] == 1;
        if (pass == 0) kept = crg_keep_border(&g, verts, uv, TV, faces, nf, data, 2.0, NULL, 0.0, 0.0, &left);
        else kept2 = crg_keep_border(&g, verts, uv, TV, faces, nf, data, 2.0, NULL, 0.0, 0.0, &left2);
        for (k = 0, known1 = 0; k < g.W * g.H; k++) known1 += g.state[k] == 1;
        if (pass == 0) bad += kept == 0 || left != 0 || known1 != known0 + kept;
        else bad += kept2 != 0 || left2 == 0 || known1 != known0;
        CloseupRidgegrowGrid_free(&g);
    }
    {   /* against a reference: the accepted close-up is the whole flat sheet (the border has moved into it): the cells are kept, at
         * the sheet's own points though the lattice's fill side is lifted 1 vox; against a reference that ends at column 3 (the
         * accepted papyrus's true border) none is kept */
        CrgRef r;
        float rv[TV * 3];
        size_t kept3 = 0, left3 = 0, kept4 = 0, left4 = 0, lifted = 0;
        int which = 0;
        for (which = 0; which < 2; which++) {
            nf = nk = 0;
            for (v = 0; v < TV; v++) {
                const size_t vi = v % TI, vj = v / TI;
                rv[3 * v] = 0.0f; rv[3 * v + 1] = (float)(2.0 * (double)vj); rv[3 * v + 2] = (float)(2.0 * (double)vi);
                verts[3 * v] = vi >= 4 ? 1.0f : 0.0f; verts[3 * v + 1] = rv[3 * v + 1]; verts[3 * v + 2] = rv[3 * v + 2];
                uv[2 * v] = 10.0 + 2.0 * (double)vi; uv[2 * v + 1] = 10.0 + 2.0 * (double)vj;
                data[v] = (uint8_t)(vi < 4);
            }
            for (j = 0; j + 1 < TJ; j++)
                for (i = 0; i + 1 < TI; i++) {
                    const int32_t a = (int32_t)(j * TI + i);
                    const int32_t q[2][3] = { { a, a + 1, a + TI + 1 }, { a, a + TI + 1, a + TI } };
                    int t = 0;
                    for (t = 0; t < 2; t++) {
                        memcpy(&faces[3 * nf], q[t], sizeof q[t]); nf++;
                        if (data[q[t][0]] && data[q[t][1]] && data[q[t][2]]) { memcpy(&kfaces[3 * nk], q[t], sizeof q[t]); nk++; }
                    }
                }
            memset(&r, 0, sizeof r);
            r.m.verts = rv; r.m.nv = TV;
            r.faces = (int32_t *)malloc(TF * 3 * sizeof *r.faces);
            if (!r.faces) return 1;
            if (which == 0) { memcpy(r.faces, faces, nf * 3 * sizeof *r.faces); r.nf = nf; }
            else { memcpy(r.faces, kfaces, nk * 3 * sizeof *r.faces); r.nf = nk; }
            bad += crg_ref_build(&r, 16.0) != 0;
            if (CloseupRidgegrow_raster(verts, uv, TV, kfaces, nk, data, 2.0, 0.0, &g) != 0) { free(r.faces); free(r.start); free(r.item); return 1; }
            if (which == 0) {
                kept3 = crg_keep_border(&g, verts, uv, TV, faces, nf, data, 2.0, &r, 1.5, 0.25, &left3);
                for (k = 0; k < g.W * g.H; k++) lifted += g.state[k] == 1 && fabs((double)g.pos[3 * k]) > 1e-6;
            } else kept4 = crg_keep_border(&g, verts, uv, TV, faces, nf, data, 2.0, &r, 1.5, 0.25, &left4);
            CloseupRidgegrowGrid_free(&g);
            free(r.faces); free(r.start); free(r.item);
        }
        bad += kept3 != kept || left3 != 0 || lifted != 0 || kept4 != 0 || left4 < kept;   /* a centre on two faces' edge is left by both */
        fprintf(stderr, "[closeup_ridgegrow] selftest: ... against the accepted close-up: %zu kept at its own points (%zu off them); beyond its "
                        "border %zu kept, %zu left\n", kept3, lifted, kept4, left4);
    }
    fprintf(stderr, "[closeup_ridgegrow] selftest: the accepted papyrus keeps its border: %zu cells of the joining faces stay known on a flat sheet (%zu "
                    "left); with the fill's side 40 vox away %zu stay (%zu left to be laid again); %zu wrong: %s\n", kept, left, kept2, left2, bad,
            bad ? "FAILED" : "ok");
    return bad != 0;
}

/* --- the fill lies flat, or it is not laid ----------------------------------------------------------------------------- */

/* The sheet at the scale of +-r cells, at cell k's own place: the plane fitted (least squares, each coordinate) to the
 * measured cells (states 1, 2, 5) within +-r cells of it.  A voxel surface is terraced (PHerc0358 bc1467, round f12: 10.5% of
 * the lattice's nodes have a step over 1.1 cells to a neighbour, 2.4% over 1.25); the plane is what the canvas is asked to
 * be isometric to.  out is the cell's own point where under six cells, or cells on one line only, are there. */
static void crg_level_point(const CloseupRidgegrowGrid *g, size_t k, long r, double out[3])
{
    const long W = (long)g->W, H = (long)g->H, i0 = (long)(k % g->W), j0 = (long)(k / g->W);
    double n = 0.0, si = 0.0, sj = 0.0, sii = 0.0, sij = 0.0, sjj = 0.0, sx[3] = { 0.0, 0.0, 0.0 }, sxi[3] = { 0.0, 0.0, 0.0 }, sxj[3] = { 0.0, 0.0, 0.0 };
    long i = 0, j = 0;
    int c = 0;
    for (c = 0; c < 3; c++) out[c] = (double)g->pos[3 * k + (size_t)c];
    for (j = j0 - r; j <= j0 + r; j++) {
        if (j < 0 || j >= H) continue;
        for (i = i0 - r; i <= i0 + r; i++) {
            size_t q = 0;
            double di = 0.0, dj = 0.0;
            if (i < 0 || i >= W) continue;
            q = (size_t)j * (size_t)W + (size_t)i;
            if (!crg_cell_measured(g->state[q])) continue;
            di = (double)(i - i0); dj = (double)(j - j0);
            n += 1.0; si += di; sj += dj; sii += di * di; sij += di * dj; sjj += dj * dj;
            for (c = 0; c < 3; c++) {
                const double x = (double)g->pos[3 * q + (size_t)c];
                sx[c] += x; sxi[c] += x * di; sxj[c] += x * dj;
            }
        }
    }
    if (n < 6.0) return;
    {
        const double mi = si / n, mj = sj / n, cii = sii / n - mi * mi, cjj = sjj / n - mj * mj, cij = sij / n - mi * mj, det = cii * cjj - cij * cij;
        if (!(det > 1.0)) return;
        for (c = 0; c < 3; c++) {
            const double mx = sx[c] / n, cxi = sxi[c] / n - mx * mi, cxj = sxj[c] / n - mx * mj;
            const double b = (cxi * cjj - cxj * cij) / det, cc = (cxj * cii - cxi * cij) / det;
            out[c] = mx - b * mi - cc * mj;
        }
    }
}

/* The last round ("flat"): a laid cell where the sheet, at the scale of +-r cells, steps over `ratio` cells or under
 * 1 / ratio of a cell to a measured 4-neighbour is taken out, outright -- where the sheet encloses the place, so that the
 * closing spans it.  A place open to the outside (through empty cells, to the raster's border) stays as it was laid: the
 * closing would leave it open and the sheet would lose papyrus at its outline.  An accepted cell keeps its own point and is
 * never touched.  Measured 2026-11-10 (PHerc0358 bc1467, round f12): the engine's flattening is converged and the
 * distortion sits where the laid surface itself does not lie flat (crushed papyrus at the pinch, a tight fold at the
 * bay's rim); with those cells out of the lattice (1.2% of its nodes) the same coarse triangles lie twice as flat (the
 * fill's area over 10% off 3.27% -> 1.57%, the accepted papyrus's 0.72% -> 0.30%, nothing over 25%).
 * With outline_too ("flat_outline") a place open to the outside goes as well: the outline recedes to the papyrus that lies
 * flat.  Measured the same day (draft 10a7f0, round f15): of the 39 blocks of 16 px left with a stretch over 25% off, 32
 * lay in the strip along the bay's lower left rim that the rule had left as laid.
 * Returns the cells released (SIZE_MAX on no memory); *pairs the uneven pairs, *at_outline the cells left as laid. */
static size_t crg_release_uneven(CloseupRidgegrowGrid *g, long r, double ratio, int outline_too, size_t *pairs, size_t *at_outline)
{
    const size_t W = g->W, H = g->H, n = W * H;
    float *lev = (float *)malloc((n ? n : 1) * 3 * sizeof *lev);
    uint8_t *out = (uint8_t *)calloc(n ? n : 1, 1), *ext = (uint8_t *)calloc(n ? n : 1, 1);
    uint32_t *stack = (uint32_t *)malloc((n ? n : 1) * sizeof *stack);
    size_t k = 0, released = 0, top = 0;
    long kk = 0;
    *pairs = 0; *at_outline = 0;
    if (!lev || !out || !ext || !stack || n > (size_t)UINT32_MAX) { free(lev); free(out); free(ext); free(stack); return SIZE_MAX; }
    memcpy(lev, g->pos, n * 3 * sizeof *lev);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4096)
#endif
    for (kk = 0; kk < (long)n; kk++) {
        double p[3];
        int c = 0;
        if (!g->target[kk] || g->state[kk] != 2) continue;
        crg_level_point(g, (size_t)kk, r, p);
        for (c = 0; c < 3; c++) lev[3 * (size_t)kk + (size_t)c] = (float)p[c];
    }
    for (k = 0; k < n; k++) {
        const size_t i = k % W, j = k / W;
        const size_t nb[2] = { k + 1, k + W };
        const int okn[2] = { i + 1 < W, j + 1 < H };
        int d = 0;
        if (!crg_cell_measured(g->state[k])) continue;
        for (d = 0; d < 2; d++) {
            const float *A = &lev[3 * k], *B = NULL;
            double len = 0.0;
            if (!okn[d] || !crg_cell_measured(g->state[nb[d]])) continue;
            B = &lev[3 * nb[d]];
            len = sqrt(((double)A[0] - B[0]) * ((double)A[0] - B[0]) + ((double)A[1] - B[1]) * ((double)A[1] - B[1]) +
                       ((double)A[2] - B[2]) * ((double)A[2] - B[2])) / g->cell;
            if (len <= ratio && len * ratio >= 1.0) continue;
            (*pairs)++;
            if (g->target[k] && g->state[k] == 2) out[k] = 1;
            if (g->target[nb[d]] && g->state[nb[d]] == 2) out[nb[d]] = 1;
        }
    }
    /* what is open to the outside: from the raster's border through empty cells and the cells that would go */
    for (k = 0; k < n; k++) {
        const size_t i = k % W, j = k / W;
        if (i != 0 && j != 0 && i + 1 != W && j + 1 != H) continue;
        if ((g->state[k] == 0 || out[k]) && !ext[k]) { ext[k] = 1; stack[top++] = (uint32_t)k; }
    }
    while (top) {
        const size_t c = stack[--top], i = c % W, j = c / W;
        const size_t nb[4] = { c - 1, c + 1, c - W, c + W };
        const int okn[4] = { i > 0, i + 1 < W, j > 0, j + 1 < H };
        int d = 0;
        for (d = 0; d < 4; d++) {
            if (!okn[d] || ext[nb[d]]) continue;
            if (g->state[nb[d]] == 0 || out[nb[d]]) { ext[nb[d]] = 1; stack[top++] = (uint32_t)nb[d]; }
        }
    }
    for (k = 0; k < n; k++) {
        if (!out[k]) continue;
        if (ext[k] && !outline_too) { (*at_outline)++; continue; }
        g->state[k] = 0;
        if (g->ring) g->ring[k] = -1;
        released++;
    }
    free(lev); free(out); free(ext); free(stack);
    return released;
}

static int crg_selftest_uneven(void)
{
    /* a 48 x 24 raster of 2 px cells, flat, in a frame of accepted cells; columns 1..9 accepted, the rest laid.  Between
     * columns 14 and 22 and between 30 and 38 the cells lie 3 vox apart (a step of 1.5 cells); the frame is open above the
     * second place (column 34, rows 0..3 empty).  Columns 40..46 are terraced: every other column 1.8 vox higher, a step of
     * 1.35 cells that the plane does not see.  The first place goes, enclosed; the second stays, open to the outside; the
     * terraces stay; no accepted cell changes */
    enum { TW = 48, TH = 24, TN = TW * TH };
    CloseupRidgegrowGrid g;
    uint8_t *state = (uint8_t *)malloc(TN), *target = (uint8_t *)malloc(TN), *was = (uint8_t *)malloc(TN);
    float *pos = (float *)malloc(TN * 3 * sizeof *pos);
    int32_t *ring = (int32_t *)calloc(TN, sizeof *ring);
    size_t k = 0, pairs = 0, outline = 0, released = 0, bad = 0, deep = 0;
    if (!state || !target || !was || !pos || !ring) { free(state); free(target); free(was); free(pos); free(ring); return 1; }
    memset(&g, 0, sizeof g);
    g.W = TW; g.H = TH; g.cell = 2.0; g.state = state; g.target = target; g.pos = pos; g.ring = ring;
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        const int frame = i == 0 || j == 0 || i + 1 == TW || j + 1 == TH;
        const double x = i <= 14 ? 2.0 * (double)i : i <= 22 ? 28.0 + 3.0 * (double)(i - 14) : i <= 30 ? 52.0 + 2.0 * (double)(i - 22) :
                         i <= 38 ? 68.0 + 3.0 * (double)(i - 30) : 92.0 + 2.0 * (double)(i - 38);
        state[k] = (uint8_t)(frame || i <= 9 ? 1 : 2); target[k] = (uint8_t)(state[k] == 2);
        if (i == 34 && j <= 3) { state[k] = 0; target[k] = 0; }
        was[k] = state[k];
        pos[3 * k] = (i >= 40 && i <= 46 && (i & 1)) ? 1.8f : 0.0f; pos[3 * k + 1] = (float)(2.0 * (double)j); pos[3 * k + 2] = (float)x;
    }
    released = crg_release_uneven(&g, 4, 1.25, 0, &pairs, &outline);
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        if (was[k] != 2) { bad += state[k] != was[k]; continue; }              /* accepted and empty cells: as they were */
        if (i >= 16 && i <= 20 && j >= 1 && j + 1 < TH) { deep++; bad += state[k] != 0; }   /* deep in the first place: gone */
        if (i >= 26 || i <= 11) bad += state[k] != 2;                           /* the second place, the terraces, the far fill: laid */
    }
    if (released == SIZE_MAX || released < deep || released > (size_t)242 || outline < (size_t)107 || outline > (size_t)242) bad++;
    {   /* the same raster again, the outline too: the second place goes as well, the terraces and the accepted cells stay */
        size_t pairs2 = 0, outline2 = 0, released2 = 0, deep2 = 0;
        for (k = 0; k < TN; k++) { state[k] = was[k]; ring[k] = 0; }
        released2 = crg_release_uneven(&g, 4, 1.25, 1, &pairs2, &outline2);
        for (k = 0; k < TN; k++) {
            const size_t i = k % TW, j = k / TW;
            if (was[k] != 2) { bad += state[k] != was[k]; continue; }
            if (((i >= 16 && i <= 20) || (i >= 32 && i <= 36)) && j >= 1 && j + 1 < TH) { deep2++; bad += state[k] != 0; }
            if (i >= 42 || i <= 11 || (i >= 25 && i <= 27)) bad += state[k] != 2;
        }
        if (released2 != released + outline || outline2 != 0 || pairs2 != pairs) bad++;
        fprintf(stderr, "[closeup_ridgegrow] selftest: flat, the outline too: %zu laid cells released (%zu deep in the two places), %zu wrong so "
                        "far\n", released2, deep2, bad);
    }
    fprintf(stderr, "[closeup_ridgegrow] selftest: flat: %zu uneven pairs; %zu laid cells released where the sheet encloses them (%zu deep in "
                    "the place), %zu left as laid at the outline, %zu wrong: %s\n", pairs, released, deep, outline, bad,
            bad ? "FAILED" : "ok (a stretched place goes, the same place open to the outside stays, terraces stay, accepted cells stay)");
    free(state); free(target); free(was); free(pos); free(ring);
    return bad != 0;
}

/* With "flat": the laid cells as they were before the flat rule and the island sweep (was_state 2; was_pos, was_ring) that
 * are empty after the closing -- it did not close them, or reopened its membrane at the outline -- are laid again as they
 * were.  Returns their number. */
static size_t crg_flat_back(CloseupRidgegrowGrid *g, const uint8_t *was_state, const float *was_pos, const int32_t *was_ring)
{
    const size_t n = g->W * g->H;
    size_t k = 0, back = 0;
    for (k = 0; k < n; k++) {
        if (was_state[k] != 2 || g->state[k] != 0 || !g->target[k]) continue;
        g->state[k] = 2; memcpy(&g->pos[3 * k], &was_pos[3 * k], 3 * sizeof *was_pos);
        if (g->ring) g->ring[k] = was_ring ? was_ring[k] : 0;
        back++;
    }
    return back;
}

static int crg_selftest_flat_back(void)
{
    /* 8 x 3: columns 0..1 accepted; 2..7 laid.  Taken out: column 4 (rows 0..2) and the cell (6, 1).  The closing closed
     * (4, 1) as a membrane and left the rest empty: (4, 0), (4, 2) and (6, 1) come back with their points, (4, 1) stays the
     * membrane */
    enum { TW = 8, TH = 3, TN = TW * TH };
    CloseupRidgegrowGrid g;
    uint8_t state[TN], target[TN], was[TN];
    float pos[TN * 3], wpos[TN * 3];
    int32_t ring[TN], wring[TN];
    size_t k = 0, back = 0, bad = 0;
    memset(&g, 0, sizeof g);
    g.W = TW; g.H = TH; g.cell = 2.0; g.state = state; g.target = target; g.pos = pos; g.ring = ring;
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW;
        state[k] = (uint8_t)(i < 2 ? 1 : 2); target[k] = (uint8_t)(i >= 2); ring[k] = 0; wring[k] = 7;
        pos[3 * k] = 0.0f; pos[3 * k + 1] = (float)(2.0 * (double)(k / TW)); pos[3 * k + 2] = (float)(2.0 * (double)i);
    }
    memcpy(was, state, sizeof was); memcpy(wpos, pos, sizeof wpos);
    for (k = 0; k < TN; k++)
        if (k % TW == 4 || k == 1 * TW + 6) { state[k] = 0; pos[3 * k + 2] = -99.0f; ring[k] = -1; }
    state[1 * TW + 4] = 4; pos[3 * (1 * TW + 4) + 2] = 8.5f;
    back = crg_flat_back(&g, was, wpos, wring);
    for (k = 0; k < TN; k++) {
        if (k == 1 * TW + 4) { bad += state[k] != 4 || pos[3 * k + 2] != 8.5f; continue; }
        bad += state[k] != was[k] || pos[3 * k + 2] != wpos[3 * k + 2];
    }
    if (back != 3 || ring[0 * TW + 4] != 7) bad++;
    fprintf(stderr, "[closeup_ridgegrow] selftest: flat, what stays open: %zu cells laid again as they were, %zu wrong: %s\n", back, bad,
            bad ? "FAILED" : "ok (a cell the closing left empty comes back with its point; a closed cell stays the membrane)");
    return bad != 0;
}

/* After SheetLay_snap: its cells stay only where the result is regular and one piece with the sheet.  snapped[k]: the snap
 * moved the cell (a membrane of the closing, now measured or on the cut alone); mpos / mring: every cell as it was before
 * the snap.  A snapped cell at a step to a 4-neighbour of over `ratio` cells or under 1 / ratio of a cell is the membrane
 * again -- its harmonic place, state 4 -- and so is one that then holds no piece of surface with the sheet
 * (crg_mark_islands); to a fixed point.  Measured 2026-11-10 (PHerc0358 bc1467, rounds f6 and f7): the snap put the pocket
 * at the pinched spot back as measured cells (8,995 pairs over three cells and 3,577 under a third after it), and the
 * flattening got worse pass by pass (the fill's area over 25% off 0.77% -> 1.35% in four passes).
 * 0, or -1 on no memory; *back_step and *back_island count the cells given back. */
static int crg_snap_keep_regular(CloseupRidgegrowGrid *g, const uint8_t *snapped, const float *mpos, const int32_t *mring, double ratio,
                                 size_t *back_step, size_t *back_island)
{
    const size_t W = g->W, H = g->H, n = W * H;
    uint8_t *live = (uint8_t *)malloc(n ? n : 1), *mark = (uint8_t *)malloc(n ? n : 1);
    size_t k = 0;
    *back_step = *back_island = 0;
    if (!live || !mark) { free(live); free(mark); return -1; }
    memcpy(live, snapped, n);
    for (;;) {
        size_t changed = 0, m = 0;
        for (;;) {                                    /* steps */
            size_t now = 0;
            memset(mark, 0, n);
            for (k = 0; k < n; k++) {
                const size_t i = k % W, j = k / W;
                const size_t nb[2] = { k + 1, k + W };
                const int okn[2] = { i + 1 < W, j + 1 < H };
                int d = 0;
                if (!g->state[k]) continue;
                for (d = 0; d < 2; d++) {
                    const float *A = &g->pos[3 * k], *B = NULL;
                    double len = 0.0;
                    if (!okn[d] || !g->state[nb[d]] || (!live[k] && !live[nb[d]])) continue;
                    B = &g->pos[3 * nb[d]];
                    len = sqrt(((double)A[0] - B[0]) * ((double)A[0] - B[0]) + ((double)A[1] - B[1]) * ((double)A[1] - B[1]) +
                               ((double)A[2] - B[2]) * ((double)A[2] - B[2])) / g->cell;
                    if (len <= ratio && len * ratio >= 1.0) continue;
                    if (live[k]) mark[k] = 1;
                    if (live[nb[d]]) mark[nb[d]] = 1;
                }
            }
            for (k = 0; k < n; k++) {
                if (!mark[k]) continue;
                g->state[k] = 4; memcpy(&g->pos[3 * k], &mpos[3 * k], 3 * sizeof *mpos);
                if (g->ring) g->ring[k] = mring ? mring[k] : 0;
                live[k] = 0; now++;
            }
            if (!now) break;
            *back_step += now; changed += now;
        }
        m = crg_mark_islands(g, mark);
        if (m == SIZE_MAX) { free(live); free(mark); return -1; }
        for (k = 0; m && k < n; k++) {
            if (!mark[k] || !live[k]) continue;
            g->state[k] = 4; memcpy(&g->pos[3 * k], &mpos[3 * k], 3 * sizeof *mpos);
            if (g->ring) g->ring[k] = mring ? mring[k] : 0;
            live[k] = 0; (*back_island)++; changed++;
        }
        if (!changed) break;
    }
    free(live); free(mark);
    return 0;
}

static int crg_selftest_snap_regular(void)
{
    /* a 16 x 10 raster, accepted but for a hole of 8 x 6 membrane cells (columns 4..11, rows 2..7; flat, ring 9).  The "snap"
     * moves the hole's left four columns 1 vox off the membrane (measured, ring 3): regular, they stay -- but one of them is
     * 12 vox off: it and its four neighbours are the membrane again, and the cell (7, 4) that then holds no quad too.  It
     * also moves a 2 x 2 block in the hole's middle (columns 9..10, rows 4..5) that touches no measured cell: the membrane
     * again */
    enum { TW = 16, TH = 10, TN = TW * TH };
    CloseupRidgegrowGrid g;
    uint8_t state[TN], target[TN], snapped[TN];
    float pos[TN * 3], mpos[TN * 3];
    int32_t ring[TN], mring[TN];
    size_t k = 0, by_step = 0, by_island = 0, kept = 0, bad = 0;
    int rc = 0;
    memset(&g, 0, sizeof g);
    g.W = TW; g.H = TH; g.cell = 2.0; g.state = state; g.target = target; g.pos = pos; g.ring = ring;
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        const int hole = i >= 4 && i < 12 && j >= 2 && j < 8;
        state[k] = (uint8_t)(hole ? 4 : 1); target[k] = (uint8_t)hole; ring[k] = hole ? 9 : 0; snapped[k] = 0;
        pos[3 * k] = 0.0f; pos[3 * k + 1] = (float)(2.0 * (double)j); pos[3 * k + 2] = (float)(2.0 * (double)i);
    }
    memcpy(mpos, pos, sizeof pos); memcpy(mring, ring, sizeof ring);
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        const int left = i >= 4 && i < 8 && j >= 2 && j < 8, block = (i == 9 || i == 10) && (j == 4 || j == 5);
        if (!left && !block) continue;
        state[k] = 2; ring[k] = 3; snapped[k] = 1;
        pos[3 * k] = left ? 1.0f : 0.5f;
    }
    pos[3 * (4 * TW + 5)] = 12.0f;
    rc = crg_snap_keep_regular(&g, snapped, mpos, mring, 2.0, &by_step, &by_island);
    for (k = 0; k < TN; k++) {
        const size_t i = k % TW, j = k / TW;
        const int hole = i >= 4 && i < 12 && j >= 2 && j < 8;
        if (!hole) { bad += state[k] != 1; continue; }
        if (state[k] == 2) { kept++; bad += !snapped[k] || ring[k] != 3 || pos[3 * k] != 1.0f; }
        else bad += state[k] != 4 || pos[3 * k] != 0.0f || ring[k] != 9;
    }
    if (rc != 0 || by_step != 5 || by_island != 5 || kept != 18) bad++;
    fprintf(stderr, "[closeup_ridgegrow] selftest: the snap keeps what is regular: %zu cells back for a step, %zu for no piece with the sheet, "
                    "%zu stay measured, %zu wrong: %s\n", by_step, by_island, kept, bad, bad ? "FAILED" : "ok");
    return bad != 0;
}

/* After crg_close_gate: a rim cell (state 5: a known cell the closing found beside a membrane, to be meshed again) with no
 * membrane cell left in its 8-neighbourhood is a known cell again and keeps its own faces (released[] cleared), so a
 * reopened strip at the outline does not wear the accepted surface's edge.  Returns the cells restored. */
static size_t crg_close_unrim(CloseupRidgegrowGrid *g, const uint8_t *before, uint8_t *released)
{
    const size_t W = g->W, H = g->H;
    size_t i = 0, j = 0, back = 0;
    for (j = 0; j < H; j++) for (i = 0; i < W; i++) {
        const size_t k = j * W + i;
        long di = 0, dj = 0;
        int membrane = 0;
        if (g->state[k] != 5 || before[k] != 1) continue;
        for (dj = -1; dj <= 1 && !membrane; dj++) for (di = -1; di <= 1 && !membrane; di++) {
            const long ni = (long)i + di, nj = (long)j + dj;
            if (ni < 0 || nj < 0 || (size_t)ni >= W || (size_t)nj >= H) continue;
            membrane = g->state[(size_t)nj * W + (size_t)ni] == 4;
        }
        if (membrane) continue;
        g->state[k] = 1;
        if (released) released[k] = 0;
        back++;
    }
    return back;
}

static int crg_selftest_close_unrim(void)
{
    /* an 8 x 5 raster of known cells with a membrane cell at (2, 2) and a reopened one at (5, 2); the eight cells round each
     * are rim cells: those round the reopened cell are known cells again, those round the membrane stay */
    CloseupRidgegrowGrid g;
    uint8_t state[40], before[40], released[40];
    size_t k = 0, bad = 0, back = 0;
    memset(&g, 0, sizeof g);
    g.W = 8; g.H = 5; g.cell = 2.0; g.state = state;
    for (k = 0; k < 40; k++) {
        const long i = (long)(k % 8), j = (long)(k / 8);
        const int rimA = labs(i - 2) <= 1 && labs(j - 2) <= 1, rimB = labs(i - 5) <= 1 && labs(j - 2) <= 1;
        const int a = i == 2 && j == 2, b = i == 5 && j == 2;
        state[k] = (uint8_t)(a ? 4 : b ? 0 : rimA || rimB ? 5 : 1);
        before[k] = (uint8_t)(a || b ? 0 : 1);
        released[k] = (uint8_t)((rimA || rimB) && !a && !b);
    }
    back = crg_close_unrim(&g, before, released);
    for (k = 0; k < 40; k++) {
        const long i = (long)(k % 8), j = (long)(k / 8);
        const int rimA = labs(i - 2) <= 1 && labs(j - 2) <= 1, a = i == 2 && j == 2, b = i == 5 && j == 2;
        bad += state[k] != (a ? 4 : b ? 0 : rimA ? 5 : 1);
        bad += released[k] != (uint8_t)(rimA && !a);
    }
    if (back != 8) bad++;
    fprintf(stderr, "[closeup_ridgegrow] selftest: rim: %zu rim cells are known cells again, %zu wrong: %s\n", back, bad,
            bad ? "FAILED" : "ok (the rim of a reopened membrane keeps its own faces; the rim of a membrane that stays is meshed again)");
    return bad != 0;
}

/* Is a vertex of chart c an earlier fill, to be laid again ("refill_from_chart": the chart `refill` or a later one)?  The
 * charts in keep[] ("refill_keep_charts") are not: the rim cells of an earlier round's closing are measured cells of the
 * accepted surface meshed again under their own chart, and a round that laid them again would wear the accepted surface
 * away at every hole it could not fill. */
static int crg_is_refill(int32_t c, int32_t refill, const int32_t *keep, size_t nkeep)
{
    size_t k = 0;
    if (!(refill > 0) || c < refill) return 0;
    for (k = 0; k < nkeep; k++) if (keep[k] == c) return 0;
    return 1;
}

/* Is a lay's closing done?  It solved to its own stop -- no work limit, no stall, no pair over the slope -- and the target
 * cells it left empty are holes left, not an unfinished solve: a speck with no positioned neighbour (an unsolved
 * component), or a place open to the canvas's edge, which the bridge leaves without counting a component at all.  The
 * rule before asked for an unsolved component: measured 2026-11-11 (PHerc0358 90f43b, run pilot2b, round 2) a closing
 * with 54,297 cells left and none unsolved exited 3 three times over, and the region stopped. */
static int crg_lay_close_done(const CloseupRidgegrowCloseStats *cls)
{
    return !cls->work_limit_reached && !cls->stalled && cls->steep == 0;
}

static int crg_selftest_close_done(void)
{
    CloseupRidgegrowCloseStats s;
    int bad = 0;
    memset(&s, 0, sizeof s);
    s.complete = 1;
    bad += crg_lay_close_done(&s) != 1;                                   /* complete */
    s.complete = 0; s.remaining = 54297;
    bad += crg_lay_close_done(&s) != 1;                                   /* cells left open to the canvas's edge, nothing unsolved */
    s.components_unsolved = 3;
    bad += crg_lay_close_done(&s) != 1;                                   /* specks with no positioned neighbour */
    s.work_limit_reached = 1;
    bad += crg_lay_close_done(&s) != 0;                                   /* stopped by its work limit: not done */
    s.work_limit_reached = 0; s.stalled = 1;
    bad += crg_lay_close_done(&s) != 0;                                   /* stalled */
    s.stalled = 0; s.steep = 7;
    bad += crg_lay_close_done(&s) != 0;                                   /* pairs still over the slope */
    fprintf(stderr, "[closeup_ridgegrow] selftest: a lay's closing is done when it stopped of itself (cells left empty are holes left): %d wrong "
                    "of 6: %s\n", bad, bad ? "FAILED" : "ok");
    return bad;
}

/* Does a vertex of the incoming surface stay as measured papyrus (a known cell of the canvas)?  A measured vertex (attr 1
 * or 3) of the accepted close-up always, and one of a closing's rim charts (keep[]).  One of an earlier round's fill
 * ("refill_from_chart") is laid again, unless keep_fill ("keep_fill": true): then it stays where the flattening that
 * followed its round put it, the cut's patches under it are pinned there, and the round lays only what is still missing.
 * *earlier_fill: it stays AND is an earlier fill -- no accepted papyrus, so the accepted reference does not judge it.
 *
 * Why (measured 2026-11-11, PHerc0358 bc1467, run bayK11, six rounds that lay all the fill again): the notch at the
 * sheet's upper right holds 0.5 M vox^2 of papyrus, laid in every round, and 8 / 10 / 14 / 16 / 22 / 19% of it was in the
 * lattice the engine flattened.  Filling the left bay turns the upper arm (rightly: by the fibres), the notch opens with
 * every round (its mouth 3,410 -> 3,479 -> 3,616 px for the same 3,490 vox of papyrus), the lay stretches the same
 * papyrus between the two shores again (its steps 1.01 -> 0.97 -> 0.94 -> 0.77 -> 0.82 -> 0.73 of a cell), the engine's
 * gate refuses what is stretched to under half, and what it refuses holds nothing together in the next flattening. */
static int crg_vertex_stays(uint8_t attr, int32_t chart, int32_t refill, const int32_t *keep, size_t nkeep, int keep_fill, int *earlier_fill)
{
    const int measured = attr == 1 || attr == 3;
    const int fill = crg_is_refill(chart, refill, keep, nkeep);
    *earlier_fill = measured && fill && keep_fill;
    return measured && (!fill || keep_fill);
}

static int crg_selftest_vertex_stays(void)
{
    const int32_t keep[1] = { 1003 };
    int ef = 9;
    size_t bad = 0;
    bad += crg_vertex_stays(1, 500, 1001, keep, 1, 0, &ef) != 1 || ef != 0;      /* accepted papyrus stays */
    bad += crg_vertex_stays(3, 500, 1001, keep, 1, 1, &ef) != 1 || ef != 0;      /* ... with keep_fill too, and is no earlier fill */
    bad += crg_vertex_stays(2, 500, 1001, keep, 1, 1, &ef) != 0 || ef != 0;      /* a membrane never stays */
    bad += crg_vertex_stays(1, 1001, 1001, keep, 1, 0, &ef) != 0 || ef != 0;     /* an earlier fill is laid again ... */
    bad += crg_vertex_stays(1, 1001, 1001, keep, 1, 1, &ef) != 1 || ef != 1;     /* ... unless keep_fill: it stays, as an earlier fill */
    bad += crg_vertex_stays(1, 1004, 1001, keep, 1, 1, &ef) != 1 || ef != 1;     /* a later round's fill likewise */
    bad += crg_vertex_stays(2, 1001, 1001, keep, 1, 1, &ef) != 0 || ef != 0;     /* a membrane of the fill does not */
    bad += crg_vertex_stays(1, 1003, 1001, keep, 1, 0, &ef) != 1 || ef != 0;     /* a closing's rim cells stay either way, as the sheet's own */
    bad += crg_vertex_stays(1, 1003, 1001, keep, 1, 1, &ef) != 1 || ef != 0;
    bad += crg_vertex_stays(1, 1001, 0, keep, 1, 1, &ef) != 1 || ef != 0;        /* no "refill_from_chart": nothing is an earlier fill */
    fprintf(stderr, "[closeup_ridgegrow] selftest: keep_fill: %zu wrong of 10: %s\n", bad,
            bad ? "FAILED" : "ok (an earlier fill stays where it was flattened; without it, it is laid again)");
    return bad != 0;
}

static int crg_selftest_is_refill(void)
{
    const int32_t keep[2] = { 1003, 1006 };
    size_t bad = 0;
    bad += crg_is_refill(1001, 0, keep, 2) != 0;        /* no "refill_from_chart": nothing is an earlier fill */
    bad += crg_is_refill(1000, 1001, keep, 2) != 0;     /* a chart of the accepted surface */
    bad += crg_is_refill(-1, 1001, keep, 2) != 0;       /* a membrane's chart */
    bad += crg_is_refill(1001, 1001, keep, 2) != 1;     /* the first round's fill */
    bad += crg_is_refill(1002, 1001, keep, 2) != 1;     /* its bridged cracks */
    bad += crg_is_refill(1003, 1001, keep, 2) != 0;     /* its closing's rim: kept */
    bad += crg_is_refill(1004, 1001, keep, 2) != 1;     /* the second round's fill */
    bad += crg_is_refill(1006, 1001, keep, 2) != 0;     /* its rim: kept */
    bad += crg_is_refill(1003, 1001, NULL, 0) != 1;     /* no charts kept */
    fprintf(stderr, "[closeup_ridgegrow] selftest: refill: %zu wrong of 9: %s\n", bad, bad ? "FAILED" : "ok (an earlier fill is laid again; a closing's rim cells stay)");
    return bad != 0;
}
