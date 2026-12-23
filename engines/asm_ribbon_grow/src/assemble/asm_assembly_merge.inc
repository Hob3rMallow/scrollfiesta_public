/* ============================================================================
 * asm_assembly_merge.inc -- the assembly MERGE (2026-11-29, vesuvius-c-1f; included by asm_segment_join.c).
 *
 * The user (2026-11-28): "I would do one grow-join over the whole column". A column is meshed and layer-assembled in
 * sections whose piles share cube rows (the copy-taking section reads its neighbour's mesh files there: column_rows.py,
 * the segment join's premise above), so one grow-join needs the sections as ONE checkpoint.  AsmMerge_case writes it:
 *   - the inputs come in PRIORITY order: a cube in several piles keeps the charts of the first input that has it;
 *   - a later input's chart on such a cube that is the SAME chart (cube, component, vertex ids, faces, 3-D points and
 *     intrinsic uv all bit-equal) is an ALIAS of the kept one; any other is DROPPED (the kept section owns those faces);
 *   - every other chart is its input's OWN, with its layout (placed_uv) in its section's frame as it was: no chart is
 *     moved, re-flattened or deformed, and no face is added;
 *   - relations: a seam between two own charts is kept.  A seam from an own chart to an alias (the section boundary) is
 *     kept on the kept chart with its correspondences (the same vertex order), as a recorded TEAR (ASM_REL_TORN): its two
 *     sides' layouts are separate frames until the grow-join's joins put them in one (from ASM_RELAX_FROM_ROUND the relax
 *     pilot's torn records, then its SOLID seam welds).  A seam between two aliases repeats the kept section's own and is
 *     dropped; a seam to a dropped chart is lost.  Every class is counted;
 *   - layer pairs and their hits follow the same rule; placement groups and relation components are offset per input;
 *     chart_layer_d is carried and layer_d_global is its median again (asm_relate.c's rule).
 * Repair-resume state is not carried (each input's own).  Writes out.asr, then <out>.merge.json with every count.
 * ==========================================================================*/

typedef struct AmgKey { int32_t oz, oy, ox; uint32_t input; size_t cube; } AmgKey;

static int amg_key_cmp(const void *pa, const void *pb)
{
    const AmgKey *a = pa, *b = pb;
    if (a->oz != b->oz) return a->oz < b->oz ? -1 : 1;
    if (a->oy != b->oy) return a->oy < b->oy ? -1 : 1;
    if (a->ox != b->ox) return a->ox < b->ox ? -1 : 1;
    if (a->input != b->input) return a->input < b->input ? -1 : 1;
    return a->cube < b->cube ? -1 : a->cube > b->cube ? 1 : 0;
}

enum { AMG_OWN = 0, AMG_ALIAS = 1, AMG_DROP = 2 };

typedef struct AmgStats {
    size_t cubes, cubes_shared;                                    /* the input's pile; its cubes another input keeps */
    size_t charts, own, alias, drop, drop_faces, same_mesh_uv_differs; double drop_area;
    size_t rels, rels_kept, rels_boundary, rels_dup, rels_lost;
    size_t layers, layers_kept, layers_boundary, layers_dup, layers_lost, hits_kept;
} AmgStats;

typedef struct AmgIn {
    AsmRun run;
    size_t *cube_map;                 /* [n_cubes] merged pile index */
    uint32_t *keeper;                 /* [n_cubes] the input that keeps the cube's charts */
    size_t *keeper_cube;              /* [n_cubes] that input's pile index of the cube */
    size_t *chart_map;                /* [n_charts] merged chart, SIZE_MAX = dropped */
    uint8_t *status;                  /* [n_charts] AMG_* */
    size_t *cube_first, *cube_charts; /* the input's charts by its pile cube (CSR over n_cubes) */
    int32_t group_base, component_base;
    AmgStats st;
} AmgIn;

static void amg_in_free(AmgIn *in)
{
    free(in->cube_map); free(in->keeper); free(in->keeper_cube); free(in->chart_map); free(in->status);
    free(in->cube_first); free(in->cube_charts);
    if (in->run.arena) Arena_dispose(&in->run.arena);
    memset(in, 0, sizeof *in);
}

/* the same chart, bit for bit, in two sections (the relation's correspondences index the same vertices) */
static int amg_same_mesh(const AsmChart *a, const AsmChart *b)
{
    if (a->comp != b->comp || a->nv != b->nv || a->nf != b->nf ||
        (a->flags & ASM_CHART_REFINED_MASK) != (b->flags & ASM_CHART_REFINED_MASK)) return 0;
    if (!a->vid != !b->vid || !a->xyz != !b->xyz || !a->faces != !b->faces) return 0;
    if (a->vid && memcmp(a->vid, b->vid, a->nv*sizeof *a->vid)) return 0;
    if (a->xyz && memcmp(a->xyz, b->xyz, 3*a->nv*sizeof *a->xyz)) return 0;
    if (a->faces && memcmp(a->faces, b->faces, 3*a->nf*sizeof *a->faces)) return 0;
    return 1;
}
static int amg_same_uv(const AsmChart *a, const AsmChart *b)
{
    if (!a->uv != !b->uv) return 0;
    return !a->uv || !memcmp(a->uv, b->uv, 2*a->nv*sizeof *a->uv);
}

static int amg_dbl_cmp(const void *pa, const void *pb)
{
    double a = *(const double *)pa, b = *(const double *)pb;
    return a < b ? -1 : a > b ? 1 : 0;
}

/* the status pair of a relation or a layer pair: 0 keep, 1 keep as the boundary, 2 duplicate, 3 lost */
static int amg_pair_class(const AmgIn *in, int32_t a, int32_t b)
{
    if (a < 0 || b < 0 || (size_t)a >= in->run.n_charts || (size_t)b >= in->run.n_charts) return 3;
    uint8_t sa = in->status[a], sb = in->status[b];
    if (sa == AMG_DROP || sb == AMG_DROP) return 3;
    if (sa == AMG_OWN && sb == AMG_OWN) return 0;
    if (sa == AMG_ALIAS && sb == AMG_ALIAS) return 2;
    return 1;
}

/* the merge of n read inputs (priority order) into out (its arena; every chart array is the inputs', not copied) */
static int amg_merge(AmgIn *in, size_t n, AsmRun *out)
{
    int rc = -1; AmgKey *keys = NULL; double *all_d = NULL;
    size_t n_keys = 0;
    for (size_t k = 0; k < n; k++) {
        if (in[k].run.cube_size != in[0].run.cube_size) {
            fprintf(stderr, "[assembly merge] input %zu: cube size %g, input 0: %g: refused\n", k, in[k].run.cube_size, in[0].run.cube_size);
            return -1;
        }
        n_keys += in[k].run.n_cubes;
    }
    keys = malloc((n_keys ? n_keys : 1)*sizeof *keys);
    if (!keys) goto done;
    /* the pile: every cube once, by its origin; a cube without an id is never shared */
    size_t at = 0;
    for (size_t k = 0; k < n; k++) {
        AmgIn *x = in+k; size_t nq = x->run.n_cubes, nc = x->run.n_charts;
        x->cube_map = malloc((nq ? nq : 1)*sizeof *x->cube_map); x->keeper = malloc((nq ? nq : 1)*sizeof *x->keeper);
        x->keeper_cube = malloc((nq ? nq : 1)*sizeof *x->keeper_cube);
        x->chart_map = malloc((nc ? nc : 1)*sizeof *x->chart_map); x->status = malloc(nc ? nc : 1);
        x->cube_first = calloc(nq+1, sizeof *x->cube_first); x->cube_charts = malloc((nc ? nc : 1)*sizeof *x->cube_charts);
        if (!x->cube_map || !x->keeper || !x->keeper_cube || !x->chart_map || !x->status || !x->cube_first || !x->cube_charts) goto done;
        x->st.cubes = nq; x->st.charts = nc; x->st.rels = x->run.n_rels; x->st.layers = x->run.n_layers;
        for (size_t q = 0; q < nq; q++) {
            x->keeper[q] = (uint32_t)k; x->keeper_cube[q] = q;
            const MeshPileEntry *e = x->run.pile+q;
            if (!e->has_id) continue;
            keys[at].oz = e->oz; keys[at].oy = e->oy; keys[at].ox = e->ox; keys[at].input = (uint32_t)k; keys[at].cube = q; at++;
        }
        for (size_t c = 0; c < nc; c++) {
            int32_t q = x->run.charts[c].cube;
            if (q >= 0 && (size_t)q < nq) x->cube_first[q+1]++;
        }
        for (size_t q = 0; q < nq; q++) x->cube_first[q+1] += x->cube_first[q];
        size_t *fill = malloc((nq ? nq : 1)*sizeof *fill); if (!fill) goto done;
        memcpy(fill, x->cube_first, nq*sizeof *fill);
        for (size_t c = 0; c < nc; c++) {
            int32_t q = x->run.charts[c].cube;
            if (q >= 0 && (size_t)q < nq) x->cube_charts[fill[q]++] = c;
        }
        free(fill);
    }
    qsort(keys, at, sizeof *keys, amg_key_cmp);
    for (size_t i = 0; i < at; ) {                   /* each origin's first input keeps it */
        size_t j = i;
        while (j < at && keys[j].oz == keys[i].oz && keys[j].oy == keys[i].oy && keys[j].ox == keys[i].ox) j++;
        for (size_t m = i; m < j; m++) {
            AmgIn *x = in+keys[m].input;
            if (m > i && keys[m].input == keys[i].input) {
                fprintf(stderr, "[assembly merge] input %u holds cube z%05d_y%05d_x%05d twice: refused\n", keys[m].input,
                        keys[m].oz, keys[m].oy, keys[m].ox);
                goto done;
            }
            x->keeper[keys[m].cube] = keys[i].input; x->keeper_cube[keys[m].cube] = keys[i].cube;
            if (m > i) x->st.cubes_shared++;
        }
        i = j;
    }
    size_t n_pile = 0;
    for (size_t k = 0; k < n; k++)
        for (size_t q = 0; q < in[k].run.n_cubes; q++) if (in[k].keeper[q] == k) n_pile++;
    out->pile = ARENA_ALLOC(out->arena, (n_pile ? n_pile : 1)*sizeof *out->pile); out->n_cubes = 0;
    for (size_t k = 0; k < n; k++)
        for (size_t q = 0; q < in[k].run.n_cubes; q++) {
            AmgIn *x = in+k;
            if (x->keeper[q] == k) { out->pile[out->n_cubes] = x->run.pile[q]; x->cube_map[q] = out->n_cubes++; }
            else x->cube_map[q] = in[x->keeper[q]].cube_map[x->keeper_cube[q]];   /* an earlier input: mapped already */
        }
    /* charts: own, alias or dropped */
    size_t n_charts = 0;
    for (size_t k = 0; k < n; k++) {
        AmgIn *x = in+k;
        for (size_t c = 0; c < x->run.n_charts; c++) {
            const AsmChart *ch = x->run.charts+c; int32_t q = ch->cube;
            if (q < 0 || (size_t)q >= x->run.n_cubes || x->keeper[q] == k) { x->status[c] = AMG_OWN; x->st.own++; n_charts++; continue; }
            const AmgIn *y = in+x->keeper[q]; size_t yq = x->keeper_cube[q];
            x->status[c] = AMG_DROP; x->chart_map[c] = SIZE_MAX;
            for (size_t m = y->cube_first[yq]; m < y->cube_first[yq+1]; m++) {
                const AsmChart *kc = y->run.charts+y->cube_charts[m];
                if (!amg_same_mesh(ch, kc)) continue;
                if (!amg_same_uv(ch, kc)) { x->st.same_mesh_uv_differs++; continue; }
                x->status[c] = AMG_ALIAS; break;
            }
            if (x->status[c] == AMG_ALIAS) x->st.alias++;
            else { x->st.drop++; x->st.drop_faces += ch->nf; x->st.drop_area += ch->area3d; }
        }
    }
    if (n_charts > (size_t)INT32_MAX) { fprintf(stderr, "[assembly merge] %zu charts: over int32 chart ids, refused\n", n_charts); goto done; }
    out->charts = ARENA_ALLOC(out->arena, (n_charts ? n_charts : 1)*sizeof *out->charts);
    out->n_charts = out->cap_charts = 0;
    int32_t group_base = 0, component_base = 0;
    for (size_t k = 0; k < n; k++) {
        AmgIn *x = in+k; int32_t gmax = -1, cmax = -1;
        x->group_base = group_base; x->component_base = component_base;
        for (size_t c = 0; c < x->run.n_charts; c++) {
            const AsmChart *ch = x->run.charts+c;
            if (ch->placement_group > gmax) gmax = ch->placement_group;
            if (ch->component > cmax) cmax = ch->component;
            if (x->status[c] == AMG_OWN) x->chart_map[c] = out->n_charts++;
        }
        if (gmax >= INT32_MAX-group_base || cmax >= INT32_MAX-component_base) goto done;
        group_base += gmax+1; component_base += cmax+1;
    }
    for (size_t k = 0; k < n; k++) {                   /* an alias: its keeper's chart, an earlier input's (mapped) */
        AmgIn *x = in+k;
        for (size_t c = 0; c < x->run.n_charts; c++) {
            if (x->status[c] != AMG_ALIAS) continue;
            const AsmChart *ch = x->run.charts+c; const AmgIn *y = in+x->keeper[ch->cube]; size_t yq = x->keeper_cube[ch->cube];
            for (size_t m = y->cube_first[yq]; m < y->cube_first[yq+1]; m++) {
                const AsmChart *kc = y->run.charts+y->cube_charts[m];
                if (amg_same_mesh(ch, kc) && amg_same_uv(ch, kc)) { x->chart_map[c] = y->chart_map[y->cube_charts[m]]; break; }
            }
        }
    }
    for (size_t k = 0; k < n; k++) {
        const AmgIn *x = in+k;
        for (size_t c = 0; c < x->run.n_charts; c++) {
            if (x->status[c] != AMG_OWN) continue;
            AsmChart ch = x->run.charts[c]; size_t to = x->chart_map[c];
            ch.id = (int32_t)to;
            if (ch.cube >= 0 && (size_t)ch.cube < x->run.n_cubes) ch.cube = (int32_t)x->cube_map[ch.cube];
            if (ch.parent >= 0) ch.parent = (size_t)ch.parent < x->run.n_charts && x->chart_map[ch.parent] != SIZE_MAX ? (int32_t)x->chart_map[ch.parent] : -1;
            if (ch.placement_parent >= 0)
                ch.placement_parent = (size_t)ch.placement_parent < x->run.n_charts && x->chart_map[ch.placement_parent] != SIZE_MAX ?
                                      (int32_t)x->chart_map[ch.placement_parent] : -1;
            if (ch.placement_group >= 0) ch.placement_group += x->group_base;
            if (ch.component >= 0) ch.component += x->component_base;
            out->charts[to] = ch;
        }
    }
    out->n_charts = out->cap_charts = n_charts;
    /* relations, correspondences, layer pairs and hits */
    for (size_t k = 0; k < n; k++) {
        AmgIn *x = in+k;
        for (size_t i = 0; i < x->run.n_rels; i++) {
            const AsmRelation *r = x->run.rels+i; int cls = amg_pair_class(x, r->a, r->b);
            if (cls == 2) { x->st.rels_dup++; continue; }
            if (cls == 3) { x->st.rels_lost++; continue; }
            if (r->corr_count < 0 || (r->corr_count > 0 && (r->corr_first < 0 || (size_t)r->corr_first+(size_t)r->corr_count > x->run.n_corr))) goto done;
            if (out->n_corr+(size_t)r->corr_count > (size_t)INT32_MAX) { fprintf(stderr, "[assembly merge] over int32 correspondences: refused\n"); goto done; }
            AsmRelation m = *r;
            m.a = (int32_t)x->chart_map[r->a]; m.b = (int32_t)x->chart_map[r->b];
            if (r->corr_count > 0) m.corr_first = (int32_t)out->n_corr;   /* none: the reader ignores the start, kept as it was */
            for (int32_t j = 0; j < r->corr_count; j++) AsmRun_push_corr(out, x->run.corr+r->corr_first+j);
            if (cls == 1) { m.flags |= ASM_REL_TORN; x->st.rels_boundary++; } else x->st.rels_kept++;
            AsmRun_push_rel(out, &m);
        }
        for (size_t i = 0; i < x->run.n_layers; i++) {
            const AsmLayerPair *l = x->run.layers+i; int cls = amg_pair_class(x, l->a, l->b);
            if (cls == 2) { x->st.layers_dup++; continue; }
            if (cls == 3) { x->st.layers_lost++; continue; }
            if (l->hit_count < 0 || (l->hit_count > 0 && (l->hit_first < 0 || (size_t)l->hit_first+(size_t)l->hit_count > x->run.n_layer_hits))) goto done;
            if (out->n_layer_hits+(size_t)l->hit_count > (size_t)INT32_MAX) { fprintf(stderr, "[assembly merge] over int32 layer hits: refused\n"); goto done; }
            AsmLayerPair m = *l;
            m.a = (int32_t)x->chart_map[l->a]; m.b = (int32_t)x->chart_map[l->b];
            if (l->hit_count > 0) m.hit_first = (int32_t)out->n_layer_hits;
            for (int32_t j = 0; j < l->hit_count; j++) {
                AsmLayerHit h = x->run.layer_hits[l->hit_first+j];
                if (h.a < 0 || h.b < 0 || (size_t)h.a >= x->run.n_charts || (size_t)h.b >= x->run.n_charts ||
                    x->chart_map[h.a] == SIZE_MAX || x->chart_map[h.b] == SIZE_MAX) goto done;
                h.a = (int32_t)x->chart_map[h.a]; h.b = (int32_t)x->chart_map[h.b];
                AsmRun_push_layer_hit(out, &h); x->st.hits_kept++;
            }
            if (cls == 1) x->st.layers_boundary++; else x->st.layers_kept++;
            AsmRun_push_layer(out, &m);
        }
    }
    /* each chart's layer distance as measured in its section; the run's, their median (asm_relate.c) */
    int any_d = 0; for (size_t k = 0; k < n; k++) any_d |= in[k].run.chart_layer_d != NULL;
    out->layer_d_global = in[0].run.layer_d_global;
    if (any_d) {
        out->chart_layer_d = ARENA_CALLOC(out->arena, n_charts ? n_charts : 1, sizeof *out->chart_layer_d);
        all_d = malloc((n_charts ? n_charts : 1)*sizeof *all_d); if (!all_d) goto done;
        size_t nd = 0;
        for (size_t k = 0; k < n; k++) {
            const AmgIn *x = in+k; if (!x->run.chart_layer_d) continue;
            for (size_t c = 0; c < x->run.n_charts; c++) if (x->status[c] == AMG_OWN) out->chart_layer_d[x->chart_map[c]] = x->run.chart_layer_d[c];
        }
        for (size_t c = 0; c < n_charts; c++) if (out->chart_layer_d[c] > 0.0) all_d[nd++] = out->chart_layer_d[c];
        if (nd) { qsort(all_d, nd, sizeof *all_d, amg_dbl_cmp); out->layer_d_global = all_d[nd/2]; }
    }
    out->cube_size = in[0].run.cube_size;
    out->continuity_ready = in[0].run.continuity_ready;
    for (size_t k = 1; k < n; k++) if (in[k].run.continuity_ready != out->continuity_ready)
        fprintf(stderr, "[assembly merge] input %zu: continuity_ready %d, input 0: %d (input 0's is kept)\n", k,
                in[k].run.continuity_ready, out->continuity_ready);
    rc = 0;
done:
    free(keys); free(all_d);
    return rc;
}

/* a JSON string: quotes, backslashes (Windows paths) and control characters escaped.  1 = written */
static int amg_json_str(FILE *f, const char *s)
{
    if (fputc('"', f) == EOF) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        int ok = (*p == '"' || *p == '\\') ? fprintf(f, "\\%c", *p) > 0 :
                 *p < 0x20 ? fprintf(f, "\\u%04x", (unsigned)*p) > 0 : fputc(*p, f) != EOF;
        if (!ok) return 0;
    }
    return fputc('"', f) != EOF;
}

static int amg_report(const char *path, const char *out_path, size_t n, const char *const *inputs, const AmgIn *in,
                      const AsmRun *out, double seconds)
{
    size_t torn = 0; for (size_t k = 0; k < n; k++) torn += in[k].st.rels_boundary;
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    int ok = fputs("{\"schema\":\"native-assembly-merge-v1\",\"output\":", f) >= 0 && amg_json_str(f, out_path);
    ok &= fprintf(f, ",\"doc\":\"sections' layer assemblies as one "
        "checkpoint for one grow-join (asm_assembly_merge.inc): inputs in priority order, a shared cube keeps the first input's "
        "charts; a later input's identical chart there (cube, component, vertex ids, faces, 3-D points, intrinsic uv) is an "
        "alias, any other is dropped; own charts keep their sections' layouts unmoved; a seam from an own chart to an alias "
        "(the section boundary) is kept on the kept chart as a recorded tear (ASM_REL_TORN) for the grow-join's joins; seams "
        "between aliases are duplicates and dropped; seams to dropped charts are lost\",") > 0;
    ok &= fprintf(f, "\"merged\":{\"cubes\":%zu,\"charts\":%zu,\"relations\":%zu,\"boundary_relations_torn\":%zu,\"correspondences\":%zu,"
                     "\"layer_pairs\":%zu,\"layer_hits\":%zu,\"layer_d_global\":%.17g,\"cube_size\":%.17g},\"seconds\":%.3f,\"inputs\":[",
                  out->n_cubes, out->n_charts, out->n_rels, torn, out->n_corr, out->n_layers, out->n_layer_hits,
                  out->layer_d_global, out->cube_size, seconds) > 0;
    for (size_t k = 0; k < n; k++) {
        const AmgStats *s = &in[k].st;
        ok &= fprintf(f, "%s{\"path\":", k ? "," : "") > 0 && amg_json_str(f, inputs[k]);
        ok &= fprintf(f, ",\"cubes\":%zu,\"cubes_kept_by_an_earlier_input\":%zu,\"charts\":%zu,\"own\":%zu,\"alias\":%zu,"
                         "\"dropped\":%zu,\"dropped_faces\":%zu,\"dropped_area\":%.6f,\"same_mesh_other_uv\":%zu,"
                         "\"relations\":%zu,\"relations_kept\":%zu,\"relations_boundary_torn\":%zu,\"relations_duplicate\":%zu,\"relations_lost\":%zu,"
                         "\"layer_pairs\":%zu,\"layer_pairs_kept\":%zu,\"layer_pairs_boundary\":%zu,\"layer_pairs_duplicate\":%zu,"
                         "\"layer_pairs_lost\":%zu,\"layer_hits_kept\":%zu,\"placement_group_offset\":%d,\"component_offset\":%d}",
                      s->cubes, s->cubes_shared, s->charts, s->own, s->alias, s->drop, s->drop_faces, s->drop_area,
                      s->same_mesh_uv_differs, s->rels, s->rels_kept, s->rels_boundary, s->rels_dup, s->rels_lost, s->layers,
                      s->layers_kept, s->layers_boundary, s->layers_dup, s->layers_lost, s->hits_kept, (int)in[k].group_base,
                      (int)in[k].component_base) > 0;
    }
    ok &= fprintf(f, "]}\n") > 0;
    if (fclose(f)) ok = 0;
    return ok ? 0 : -1;
}

int AsmMerge_case(const char *out_path, int n_inputs, const char *const *inputs)
{
    double t0 = ves_clock_sec(); int rc = -1; size_t n = n_inputs > 0 ? (size_t)n_inputs : 0;
    if (!out_path || !n || !inputs || n > 4096) return -1;
    AmgIn *in = calloc(n, sizeof *in); AsmRun out; memset(&out, 0, sizeof out); out.arena = Arena_new();
    if (!in) { Arena_dispose(&out.arena); return -1; }
    for (size_t k = 0; k < n; k++) {
        in[k].run.arena = Arena_new();
        if (AsmStore_read_run(inputs[k], &in[k].run)) { fprintf(stderr, "[assembly merge] cannot read %s\n", inputs[k]); goto done; }
        fprintf(stderr, "[assembly merge] input %zu %s: %zu cubes, %zu charts, %zu relations, %zu layer pairs\n", k, inputs[k],
                in[k].run.n_cubes, in[k].run.n_charts, in[k].run.n_rels, in[k].run.n_layers);
    }
    if (amg_merge(in, n, &out)) { fprintf(stderr, "[assembly merge] refused\n"); goto done; }
    size_t torn = 0; for (size_t k = 0; k < n; k++) torn += in[k].st.rels_boundary;
    for (size_t k = 0; k < n; k++) {
        const AmgStats *s = &in[k].st;
        fprintf(stderr, "[assembly merge] input %zu: %zu of %zu cubes kept by an earlier input; charts %zu own, %zu alias, %zu dropped "
                        "(%zu faces, %.0f vox^2; %zu the same mesh with another uv); relations %zu kept, %zu at the boundary (torn), "
                        "%zu duplicate, %zu lost; layer pairs %zu kept, %zu at the boundary, %zu duplicate, %zu lost\n",
                k, s->cubes_shared, s->cubes, s->own, s->alias, s->drop, s->drop_faces, s->drop_area, s->same_mesh_uv_differs,
                s->rels_kept, s->rels_boundary, s->rels_dup, s->rels_lost, s->layers_kept, s->layers_boundary, s->layers_dup, s->layers_lost);
    }
    if (AsmStore_write_run(out_path, &out)) { fprintf(stderr, "[assembly merge] cannot write %s\n", out_path); goto done; }
    char rpath[2048]; snprintf(rpath, sizeof rpath, "%s.merge.json", out_path);
    if (amg_report(rpath, out_path, n, inputs, in, &out, ves_clock_sec()-t0)) goto done;
    fprintf(stderr, "[assembly merge] wrote %s: %zu cubes, %zu charts, %zu relations (%zu section-boundary seams as tears), "
                    "%zu layer pairs; layer distance %.3f vox; %.1f s\n", out_path, out.n_cubes, out.n_charts, out.n_rels, torn,
            out.n_layers, out.layer_d_global, ves_clock_sec()-t0);
    rc = 0;
done:
    for (size_t k = 0; k < n; k++) amg_in_free(in+k);
    free(in); Arena_dispose(&out.arena);
    return rc;
}

/* ---- selftest -------------------------------------------------------------------------------------------------- */

/* a 3-vertex, 1-face chart on pile cube q: points from seed (two charts are the same mesh iff comp and seed agree) */
static AsmChart amgt_chart(Arena_T a, int32_t q, int32_t comp, float seed, int32_t group)
{
    AsmChart c; memset(&c, 0, sizeof c);
    c.cube = q; c.comp = comp; c.parent = -1; c.component = group; c.placed = 1; c.placement_state = ASM_PLACE_ROOT;
    c.placement_group = group; c.placement_parent = -1; c.nv = 3; c.nf = 1; c.area3d = 0.5;
    c.vid = ARENA_ALLOC(a, 3*sizeof *c.vid); c.xyz = ARENA_ALLOC(a, 9*sizeof *c.xyz); c.nrm = ARENA_CALLOC(a, 9, sizeof *c.nrm);
    c.uv = ARENA_ALLOC(a, 6*sizeof *c.uv); c.placed_uv = ARENA_ALLOC(a, 6*sizeof *c.placed_uv);
    c.faces = ARENA_ALLOC(a, 3*sizeof *c.faces); c.boundary = ARENA_CALLOC(a, 3, 1);
    for (int v = 0; v < 3; v++) {
        c.vid[v] = v; c.faces[v] = v;
        c.xyz[3*v] = seed; c.xyz[3*v+1] = seed+(float)(v == 1); c.xyz[3*v+2] = seed+(float)(v == 2);
        c.uv[2*v] = (float)(v == 1); c.uv[2*v+1] = (float)(v == 2);
        c.placed_uv[2*v] = 100.0*seed+(double)(v == 1); c.placed_uv[2*v+1] = (double)(v == 2);
    }
    return c;
}

static void amgt_pile(AsmRun *r, const int32_t *oz, size_t n)
{
    r->pile = ARENA_CALLOC(r->arena, n, sizeof *r->pile); r->n_cubes = n;
    for (size_t q = 0; q < n; q++) {
        MeshPileEntry *e = r->pile+q; e->has_id = 1; e->oz = oz[q]; e->oy = 0; e->ox = 0;
        snprintf(e->cube_id, sizeof e->cube_id, "z%05d_y00000_x00000", (int)oz[q]);
        snprintf(e->path, sizeof e->path, "selftest/z%05d.vmesh", (int)oz[q]);
    }
}

static void amgt_rel(AsmRun *r, int32_t a, int32_t b, int n_corr, uint32_t flags)
{
    AsmRelation m; memset(&m, 0, sizeof m); m.a = a; m.b = b; m.flags = flags; m.rms = 0.5; m.seam_len = 2;
    m.corr_first = (int32_t)r->n_corr; m.corr_count = n_corr; m.n_corr = (size_t)n_corr;
    for (int j = 0; j < n_corr; j++) { AsmCorr c; memset(&c, 0, sizeof c); c.va = j; c.vb = 2-j; c.run = 0; c.valid = 3; AsmRun_push_corr(r, &c); }
    AsmRun_push_rel(r, &m);
}

static void amgt_layer(AsmRun *r, int32_t a, int32_t b, double d)
{
    AsmLayerPair l; memset(&l, 0, sizeof l); l.a = a; l.b = b; l.count = 1; l.side = 1; l.d_median = d;
    l.hit_first = (int32_t)r->n_layer_hits; l.hit_count = 1; l.k = 1; l.nsign = 1;
    AsmLayerHit h; memset(&h, 0, sizeof h); h.a = a; h.va = 1; h.b = b; h.fb = 0; h.dist = (float)d; h.side = 1; h.order = 1; h.nsign = 1;
    AsmRun_push_layer_hit(r, &h); AsmRun_push_layer(r, &l);
}

static int amgt_file_equal(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb"); int same = fa && fb;
    while (same) {
        unsigned char ba[4096], bb[4096]; size_t na = fread(ba, 1, sizeof ba, fa), nb = fread(bb, 1, sizeof bb, fb);
        if (na != nb || memcmp(ba, bb, na)) same = 0;
        if (!na) break;
    }
    if (fa) fclose(fa); if (fb) fclose(fb);
    return same;
}

int AsmMerge_selftest(void)
{
    int fails = 0; char base[1024], pa[1200], pb[1200], po[1200], p1[1200], pr[1300];
    if (ves_selftest_dir(base, sizeof base, "assembly_merge")) return 1;
    snprintf(pa, sizeof pa, "%s/a.asr", base); snprintf(pb, sizeof pb, "%s/b.asr", base);
    snprintf(po, sizeof po, "%s/merged.asr", base); snprintf(p1, sizeof p1, "%s/single.asr", base);
    AsmRun A, B; memset(&A, 0, sizeof A); memset(&B, 0, sizeof B); A.arena = Arena_new(); B.arena = Arena_new();
    A.cube_size = B.cube_size = 128; A.continuity_ready = B.continuity_ready = 1;
    /* A (the keeper of z128): a0 on z0; a1 (X), a2 (W) and a3 (V) on z128 */
    const int32_t a_oz[2] = {0, 128}, b_oz[2] = {128, 256};
    amgt_pile(&A, a_oz, 2); amgt_pile(&B, b_oz, 2);
    AsmChart c;
    c = amgt_chart(A.arena, 0, 0, 1.0f, 0); AsmRun_push_chart(&A, &c);
    c = amgt_chart(A.arena, 1, 0, 2.0f, 0); AsmRun_push_chart(&A, &c);
    c = amgt_chart(A.arena, 1, 1, 3.0f, 1); AsmRun_push_chart(&A, &c);
    c = amgt_chart(A.arena, 1, 2, 4.0f, 1); AsmRun_push_chart(&A, &c);
    for (size_t k = 0; k < A.n_charts; k++) A.charts[k].id = (int32_t)k;
    amgt_rel(&A, 0, 1, 2, ASM_REL_LAYOUT); amgt_rel(&A, 1, 3, 1, 0); amgt_layer(&A, 0, 1, 11.0); amgt_layer(&A, 1, 3, 13.0);
    A.chart_layer_d = ARENA_CALLOC(A.arena, A.n_charts, sizeof(double)); A.chart_layer_d[0] = 11; A.chart_layer_d[1] = 13;
    A.layer_d_global = 13;
    /* B: b0 = X (an alias), b1 = W with other points (dropped), b2 = V (an alias), b3 its own on z256, b4 X's mesh with
     * another uv (dropped, counted apart) */
    c = amgt_chart(B.arena, 0, 0, 2.0f, 0); AsmRun_push_chart(&B, &c);
    c = amgt_chart(B.arena, 0, 1, 3.5f, 0); AsmRun_push_chart(&B, &c);
    c = amgt_chart(B.arena, 0, 2, 4.0f, 0); AsmRun_push_chart(&B, &c);
    c = amgt_chart(B.arena, 1, 0, 5.0f, 2); c.parent = 0; c.placement_parent = 1; AsmRun_push_chart(&B, &c);
    c = amgt_chart(B.arena, 0, 0, 2.0f, 0); c.uv[0] = 0.25f; AsmRun_push_chart(&B, &c);
    for (size_t k = 0; k < B.n_charts; k++) B.charts[k].id = (int32_t)k;
    amgt_rel(&B, 3, 0, 2, ASM_REL_LAYOUT);   /* own - alias: the boundary, kept on a1 as a tear */
    amgt_rel(&B, 0, 2, 1, 0);                /* alias - alias: A's own a1 - a3, a duplicate */
    amgt_rel(&B, 3, 1, 1, 0);                /* own - dropped: lost */
    amgt_rel(&B, 0, 1, 1, 0);                /* alias - dropped: lost */
    amgt_layer(&B, 3, 0, 9.0); amgt_layer(&B, 0, 2, 13.0); amgt_layer(&B, 3, 4, 9.0);
    B.chart_layer_d = ARENA_CALLOC(B.arena, B.n_charts, sizeof(double)); B.chart_layer_d[3] = 9; B.layer_d_global = 9;
    if (AsmStore_write_run(pa, &A) || AsmStore_write_run(pb, &B)) fails++;
    const char *both[2] = {pa, pb}, *one[1] = {pa};
    if (!fails && (AsmMerge_case(po, 2, both) || AsmMerge_case(p1, 1, one))) fails++;
    AsmRun M; memset(&M, 0, sizeof M); M.arena = Arena_new();
    if (!fails && AsmStore_read_run(po, &M)) fails++;
    if (!fails) {
        /* pile z0, z128 (A's), z256 (B's); charts a0..a3 then b3; relations a0-a1, a1-a3, b3-a1 (torn); layers likewise */
        int bad = M.n_cubes != 3 || M.pile[2].oz != 256 || M.n_charts != 5 || M.n_rels != 3 || M.n_layers != 3 || M.n_layer_hits != 3;
        if (!bad) {
            const AsmChart *b3 = M.charts+4;
            bad |= b3->cube != 2 || b3->id != 4 || b3->parent != 1 || b3->placement_parent != -1 || b3->placement_group != 4 ||
                   b3->component != 4 || memcmp(b3->xyz, B.charts[3].xyz, 9*sizeof(float)) ||
                   memcmp(b3->placed_uv, B.charts[3].placed_uv, 6*sizeof(double));
            const AsmRelation *t = M.rels+2;
            bad |= t->a != 4 || t->b != 1 || !(t->flags & ASM_REL_TORN) || !(t->flags & ASM_REL_LAYOUT) || t->corr_count != 2 ||
                   M.corr[t->corr_first].va != 0 || M.corr[t->corr_first].vb != 2 || (M.rels[0].flags & ASM_REL_TORN) ||
                   M.rels[1].a != 1 || M.rels[1].b != 3;
            bad |= M.layers[2].a != 4 || M.layers[2].b != 1 || M.layer_hits[M.layers[2].hit_first].a != 4 ||
                   M.layer_hits[M.layers[2].hit_first].b != 1 || M.layer_hits[M.layers[2].hit_first].va != 1;
            bad |= !M.chart_layer_d || M.chart_layer_d[4] != 9.0 || M.chart_layer_d[0] != 11.0 || M.layer_d_global != 11.0;
        }
        if (bad) fails++;
        fprintf(stderr, "  assembly merge: shared cube kept by the first input, aliases, drops, the boundary seam as a tear with its "
                        "correspondences, duplicates and lost seams, layers and hits, offsets, the layer distance: %s\n", bad ? "FAIL" : "ok");
    }
    /* the report counts what the merge did (B: 2 aliases, 2 dropped of which 1 X's mesh with another uv) */
    snprintf(pr, sizeof pr, "%s.merge.json", po);
    {
        FILE *f = fopen(pr, "rb"); char buf[8192] = {0}; int bad = !f;
        if (f) { size_t got = fread(buf, 1, sizeof buf-1, f); buf[got] = 0; fclose(f); }
        bad |= !strstr(buf, "\"alias\":2,\"dropped\":2") || !strstr(buf, "\"same_mesh_other_uv\":1") ||
               !strstr(buf, "\"relations_kept\":0,\"relations_boundary_torn\":1,\"relations_duplicate\":1,\"relations_lost\":2") ||
               !strstr(buf, "\"layer_pairs_kept\":0,\"layer_pairs_boundary\":1,\"layer_pairs_duplicate\":1,\"layer_pairs_lost\":1");
        if (bad) fails++;
        fprintf(stderr, "  assembly merge report counts: %s\n", bad ? "FAIL" : "ok");
    }
    {   /* the report's strings are JSON: a Windows path's backslashes, a quote and a control character escaped */
        char pj[1300]; snprintf(pj, sizeof pj, "%s/escape.json", base);
        FILE *f = fopen(pj, "wb"); int bad = !f || !amg_json_str(f, "D:\\work\\a\"b\n");
        if (f && fclose(f)) bad = 1;
        char buf[64] = {0}; f = fopen(pj, "rb");
        if (f) { size_t got = fread(buf, 1, sizeof buf-1, f); buf[got] = 0; fclose(f); } else bad = 1;
        bad |= strcmp(buf, "\"D:\\\\work\\\\a\\\"b\\u000a\"") != 0;
        if (bad) fails++;
        fprintf(stderr, "  assembly merge report strings escaped as JSON (a Windows path, a quote, a newline): %s\n", bad ? "FAIL" : "ok");
    }
    {   /* one input: the merge writes its checkpoint's bytes again */
        int bad = !amgt_file_equal(pa, p1);
        if (bad) fails++;
        fprintf(stderr, "  assembly merge of one checkpoint writes the same bytes: %s\n", bad ? "FAIL" : "ok");
    }
    {   /* refusals: a cube size that differs; a missing input */
        AsmRun C; memset(&C, 0, sizeof C); C.arena = Arena_new(); C.cube_size = 64; amgt_pile(&C, b_oz, 1);
        c = amgt_chart(C.arena, 0, 0, 7.0f, 0); AsmRun_push_chart(&C, &c);
        char pc[1200]; snprintf(pc, sizeof pc, "%s/c.asr", base);
        const char *mixed[2] = {pa, pc}, *missing[2] = {pa, "selftest/no_such_input.asr"};
        char px[1200]; snprintf(px, sizeof px, "%s/refused.asr", base);
        int bad = AsmStore_write_run(pc, &C) || !AsmMerge_case(px, 2, mixed) || !AsmMerge_case(px, 2, missing);
        FILE *f = fopen(px, "rb"); if (f) { fclose(f); bad = 1; }
        if (bad) fails++;
        fprintf(stderr, "  assembly merge refusals (cube size, a missing input; nothing written): %s\n", bad ? "FAIL" : "ok");
        Arena_dispose(&C.arena);
    }
    Arena_dispose(&A.arena); Arena_dispose(&B.arena); Arena_dispose(&M.arena);
    if (!fails) ves_selftest_clean(base);
    return fails;
}
