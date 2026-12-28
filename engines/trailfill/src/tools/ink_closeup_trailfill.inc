












enum { IC_TRAIL_ROUNDS_MAX = 6 };

typedef struct IcTrailOpts {
    char sheets[2048];
    int rounds, slim_iterations;
    TrailFillOpts fill;
} IcTrailOpts;

/* Stretch of the faces with only measured corners (0) and of the others (1): shares over 1.25, 1.5 and 2, where a
 * face's stretch is the larger of its greatest singular value and the reciprocal of its least. */
typedef struct IcTrailStretch { size_t faces[2]; double over[2][3], p50[2], p99[2]; } IcTrailStretch;

static int ic_trail_opts(const char *config, IcTrailOpts *o)
{
    Arena_T a = Arena_new_sized((size_t)1 << 16);
    const char *err = NULL, *sheets = NULL;
    const JsonValue *j = Json_parse_file(a, config, &err), *t = j != NULL ? Json_object_get(j, "fill_trails") : NULL;
    int rc = -1;
    memset(o, 0, sizeof *o);
    TrailFillOpts_default(&o->fill);
    sheets = t != NULL ? Json_as_string(Json_object_get(t, "sheets")) : NULL;
    if (sheets == NULL || strlen(sheets) >= sizeof o->sheets) {
        fprintf(stderr, "ERROR: %s has no \"fill_trails\": {\"sheets\": ...}\n", config);
        goto done;
    }
    snprintf(o->sheets, sizeof o->sheets, "%s", sheets);
    o->rounds = (int)Json_member_double(t, "rounds", 2.0);
    o->slim_iterations = (int)Json_member_double(t, "slim_iterations", TRAILFILL_SLIM_ITERS);
    o->fill.reach_vox = Json_member_double(t, "reach_vox", o->fill.reach_vox);
    o->fill.weld_vox = Json_member_double(t, "weld_vox", o->fill.weld_vox);
    o->fill.tension_nodes = Json_member_double(t, "tension_nodes", o->fill.tension_nodes);
    o->fill.cuts = (int)Json_member_double(t, "cuts", 1.0);
    o->fill.heal = (int)Json_member_double(t, "heal", 1.0);
    o->fill.walls = (int)Json_member_double(t, "walls", 1.0);
    o->fill.face_passes = (int)Json_member_double(t, "face_passes", (double)o->fill.face_passes);
    o->fill.face_weld_vox = Json_member_double(t, "face_weld_vox", o->fill.face_weld_vox);
    o->fill.face.smooth = Json_member_double(t, "face_smooth", o->fill.face.smooth);
    o->fill.face.profile = Json_member_double(t, "face_profile", o->fill.face.profile);
    o->fill.face.prior = Json_member_double(t, "face_prior", o->fill.face.prior);
    o->fill.face.clear_vox = Json_member_double(t, "face_clear_vox", o->fill.face.clear_vox);
    o->fill.face.sigma_nodes = Json_member_double(t, "face_sigma_nodes", o->fill.face.sigma_nodes);
    o->fill.face.mesh = Json_member_double(t, "face_mesh", o->fill.face.mesh);
    o->fill.own_step_vox = Json_member_double(t, "own_step_vox", o->fill.own_step_vox);
    o->fill.show_hidden = Json_member_double(t, "check_show_hidden", 0.0) > 0.0;
    o->fill.air = Json_member_double(t, "air", o->fill.air);
    o->fill.papyrus = Json_member_double(t, "papyrus", o->fill.papyrus);
    if (o->rounds < 1 || o->rounds > IC_TRAIL_ROUNDS_MAX || o->slim_iterations < 1 || !(o->fill.reach_vox > 0.0) || !(o->fill.weld_vox > 0.0) ||
        !(o->fill.tension_nodes >= 0.0) || !(o->fill.face_weld_vox > 0.0) || o->fill.face_passes < 0) {
        fprintf(stderr, "ERROR: \"fill_trails\": rounds 1 to %d, slim_iterations, reach_vox and weld_vox above 0, tension_nodes not below\n",
                (int)IC_TRAIL_ROUNDS_MAX);
        goto done;
    }
    rc = 0;
done:
    Arena_dispose(&a);
    return rc;
}

/* A surface's mesh and side files; every vertex on the lattice that the completion made it on.  g: one node per vertex.
 * *adopt_first: the least chart id of an adopted vertex.  0 on success. */
static int ic_trail_import(const char *stem, CloseupGrid *g, int32_t *adopt_first, IcTrailStretch *stretch);

static int ic_trail_cmp(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static int ic_trail_stretch(const MeshBinData *m, const uint8_t *attr, IcTrailStretch *s)
{
    float *v[2] = { NULL, NULL };
    size_t f = 0;
    int c = 0;
    memset(s, 0, sizeof *s);
    for (c = 0; c < 2; c++) {
        v[c] = (float *)malloc((m->nf + 1) * sizeof *v[c]);
        if (v[c] == NULL) { free(v[0]); return -1; }
    }
    for (f = 0; f < m->nf; f++) {
        const size_t p = (size_t)m->faces[f * 3], q = (size_t)m->faces[f * 3 + 1], r = (size_t)m->faces[f * 3 + 2];
        const double a = MeshBin_uv(m, q * 2) - MeshBin_uv(m, p * 2), b = MeshBin_uv(m, q * 2 + 1) - MeshBin_uv(m, p * 2 + 1);
        const double u = MeshBin_uv(m, r * 2) - MeshBin_uv(m, p * 2), w = MeshBin_uv(m, r * 2 + 1) - MeshBin_uv(m, p * 2 + 1);
        const double det = a * w - b * u;
        double e = 0.0, g = 0.0, h = 0.0, big = 0.0, small = 0.0, worst = 1e6;
        int k = 0;
        if (fabs(det) > 1e-12) {
            for (k = 0; k < 3; k++) {
                const double x = (double)m->verts[q * 3 + (size_t)k] - m->verts[p * 3 + (size_t)k];
                const double y = (double)m->verts[r * 3 + (size_t)k] - m->verts[p * 3 + (size_t)k];
                const double du = (w * x - b * y) / det, dv = (a * y - u * x) / det;
                e += du * du; g += dv * dv; h += du * dv;
            }
            big = 0.5 * (e + g) + sqrt(0.25 * (e - g) * (e - g) + h * h);
            small = 0.5 * (e + g) - sqrt(0.25 * (e - g) * (e - g) + h * h);
            worst = small > 1e-12 ? fmin(fmax(sqrt(big), 1.0 / sqrt(small)), 1e6) : 1e6;
        }
        c = attr[p] == CLOSEUP_NODE_FILL || attr[q] == CLOSEUP_NODE_FILL || attr[r] == CLOSEUP_NODE_FILL;
        v[c][s->faces[c]++] = (float)worst;
        s->over[c][0] += worst > 1.25; s->over[c][1] += worst > 1.5; s->over[c][2] += worst > 2.0;
    }
    for (c = 0; c < 2; c++) {
        const size_t n = s->faces[c];
        int k = 0;
        if (n > 0) {
            qsort(v[c], n, sizeof *v[c], ic_trail_cmp);
            s->p50[c] = (double)v[c][n / 2];
            s->p99[c] = (double)v[c][(size_t)(0.99 * (double)(n - 1))];
            for (k = 0; k < 3; k++) s->over[c][k] /= (double)n;
        }
        free(v[c]);
    }
    return 0;
}

static int ic_trail_load(const char *stem, MeshBinData *m, float **nrm, uint8_t **attr, int32_t **chart)
{
    char path[2600];
    size_t got = 0;
    snprintf(path, sizeof path, "%s_surface.vmesh", stem);
    if (MeshBin_read_precise_malloc(path, m) != 0 || (m->uv == NULL && m->uv64 == NULL)) return -1;
    snprintf(path, sizeof path, "%s_surface_nrm.f32", stem);
    *nrm = (float *)ic_read_file(path, m->nv * 3 * sizeof(float), &got);
    snprintf(path, sizeof path, "%s_surface_attr.u8", stem);
    *attr = (uint8_t *)ic_read_file(path, m->nv, &got);
    snprintf(path, sizeof path, "%s_surface_chart.i32", stem);
    *chart = (int32_t *)ic_read_file(path, m->nv * sizeof(int32_t), &got);
    return *nrm != NULL && *attr != NULL && *chart != NULL ? 0 : -1;
}

static int ic_trail_import(const char *stem, CloseupGrid *g, int32_t *adopt_first, IcTrailStretch *stretch)
{
    MeshBinData m;
    float *nrm = NULL;
    uint8_t *attr = NULL;
    int32_t *chart = NULL;
    double lo[2] = { INFINITY, INFINITY }, hi[2] = { -INFINITY, -INFINITY };
    size_t v = 0;
    int k = 0, rc = -1;
    memset(&m, 0, sizeof m);
    memset(g, 0, sizeof *g);
    *adopt_first = INT32_MAX;
    if (ic_trail_load(stem, &m, &nrm, &attr, &chart) != 0) { fprintf(stderr, "ERROR: cannot read the surface %s\n", stem); goto done; }
    if (stretch != NULL && ic_trail_stretch(&m, attr, stretch) != 0) goto done;
    for (v = 0; v < m.nv; v++)
        for (k = 0; k < 2; k++) {
            const double x = MeshBin_uv(&m, v * 2 + (size_t)k);
            if (!isfinite(x)) goto done;
            lo[k] = fmin(lo[k], x); hi[k] = fmax(hi[k], x);
        }
    /* two empty nodes around the surface */
    if (m.nv == 0 || CloseupGrid_alloc(g, lo[0] - 2.0 * CLOSEUP_GRID_PX, hi[0] + 2.0 * CLOSEUP_GRID_PX, lo[1] - 2.0 * CLOSEUP_GRID_PX,
                                       hi[1] + 2.0 * CLOSEUP_GRID_PX, CLOSEUP_GRID_PX) != 0) goto done;
    for (v = 0; v < m.nv; v++) {
        const double x = (MeshBin_uv(&m, v * 2) - g->u0) / g->h, y = (MeshBin_uv(&m, v * 2 + 1) - g->v0) / g->h;
        const double i = floor(x + 0.5), j = floor(y + 0.5);
        const size_t at = (size_t)j * g->ni + (size_t)i;
        if (fabs(x - i) > 1e-4 || fabs(y - j) > 1e-4 || i >= (double)g->ni || j >= (double)g->nj || g->state[at] != CLOSEUP_NODE_NONE) {
            fprintf(stderr, "ERROR: %s is not a completion's lattice surface (vertex %zu)\n", stem, v);
            goto done;
        }
        memcpy(&g->pos[at * 3], &m.verts[v * 3], 3 * sizeof(float));
        memcpy(&g->nrm[at * 3], &nrm[v * 3], 3 * sizeof(float));
        g->state[at] = (uint8_t)(attr[v] == CLOSEUP_NODE_FILL ? CLOSEUP_NODE_FILL : CLOSEUP_NODE_DATA);
        g->chart[at] = chart[v];
        g->component[at] = 0;
        g->dist[at] = 0.0f;
        if (attr[v] == 3 && chart[v] < *adopt_first) *adopt_first = chart[v];
    }
    for (v = 0; v < m.nv; v++)
        if (attr[v] == 1 && chart[v] >= *adopt_first) {
            fprintf(stderr, "ERROR: %s: chart ids of adopted and of own papyrus overlap\n", stem);
            goto done;
        }
    rc = 0;
done:
    MeshBin_dispose(&m);
    free(nrm); free(attr); free(chart);
    if (rc != 0) CloseupGrid_free(g);
    return rc;
}

/* The side of the written face against the stored normals: the recto looks at the scroll's axis (the convention of
 * label_snap).  +1 / -1 by vote of the measured nodes, 0 without an axis; *agree: the share that votes so. */
static int ic_trail_recto(const char *axis_path, const CloseupGrid *g, double *agree)
{
    Arena_T arena = Arena_new_sized((size_t)1 << 20);
    const AsmAxis *axis = axis_path != NULL && axis_path[0] != 0 ? AsmAxis_load(arena, axis_path) : NULL;
    size_t k = 0, n = 0, along = 0;
    *agree = 0.0;
    for (k = 0; axis != NULL && k < g->ni * g->nj; k += 7) {
        const double p[3] = { (double)g->pos[k * 3], (double)g->pos[k * 3 + 1], (double)g->pos[k * 3 + 2] };
        double s = 0.0, r = 0.0, dir[3], foot[3], c = 0.0;
        int a = 0;
        if (g->state[k] != CLOSEUP_NODE_DATA) continue;
        AsmAxis_project(axis, p, &s, &r, dir, foot);
        for (a = 0; a < 3; a++) c += (foot[a] - p[a]) * (double)g->nrm[k * 3 + (size_t)a];
        n++; along += c > 0.0;
    }
    Arena_dispose(&arena);
    if (n == 0) return 0;
    *agree = fmax((double)along, (double)(n - along)) / (double)n;
    return 2 * along >= n ? 1 : -1;
}

/* Marks the filled nodes that the growth's last steps would drop as papyrus the surface holds elsewhere
 * (CloseupSurface_dedup_fill) and keeps them: dropped one by one they would leave holes in a gap just filled. */
static int ic_trail_doubled(CloseupGrid *g, uint8_t *kind, CloseupDedupStats *st)
{
    const size_t nn = g->ni * g->nj;
    float *pos = (float *)malloc(nn * 3 * sizeof *pos);
    uint8_t *state = (uint8_t *)malloc(nn);
    int32_t *chart = (int32_t *)malloc(nn * sizeof *chart), *component = (int32_t *)malloc(nn * sizeof *component);
    size_t k = 0;
    int rc = -1;
    if (pos == NULL || state == NULL || chart == NULL || component == NULL) goto done;
    memcpy(pos, g->pos, nn * 3 * sizeof *pos); memcpy(state, g->state, nn);
    memcpy(chart, g->chart, nn * sizeof *chart); memcpy(component, g->component, nn * sizeof *component);
    rc = CloseupSurface_dedup_fill(g, CLOSEUP_DEDUP_VOX, CLOSEUP_DEDUP_FRAME_PX, CLOSEUP_DEDUP_COS, st);
    for (k = 0; k < nn; k++)
        if (state[k] == CLOSEUP_NODE_FILL && g->state[k] == CLOSEUP_NODE_NONE) kind[k] = TRAILFILL_DOUBLED;
    memcpy(g->pos, pos, nn * 3 * sizeof *pos); memcpy(g->state, state, nn);
    memcpy(g->chart, chart, nn * sizeof *chart); memcpy(g->component, component, nn * sizeof *component);
done:
    free(pos); free(state); free(chart); free(component);
    return rc;
}

/* of[k]: the mesh vertex of lattice node k, -1.  The mesh keeps the lattice's order, so one pass finds them. */
static int ic_trail_vertices(const CloseupGrid *g, const MeshBinData *m, int32_t *of)
{
    const size_t nn = g->ni * g->nj;
    size_t v = 0, k = 0;
    for (k = 0; k < nn; k++) of[k] = -1;
    for (v = 0, k = 0; v < m->nv; v++) {
        while (k < nn && (g->state[k] == CLOSEUP_NODE_NONE || memcmp(&g->pos[k * 3], &m->verts[v * 3], 3 * sizeof(float)) != 0)) k++;
        if (k == nn) return -1;
        of[k++] = (int32_t)v;
    }
    return 0;
}

/* <stem>_surface_trail.u8: kind per vertex. */
static int ic_trail_kinds(const char *stem, const CloseupGrid *g, const uint8_t *kind, const MeshBinData *m, const int32_t *of)
{
    char path[2600];
    uint8_t *out = (uint8_t *)malloc(m->nv + 1);
    size_t k = 0;
    int rc = -1;
    if (out == NULL) return -1;
    for (k = 0; k < g->ni * g->nj; k++)
        if (of[k] >= 0) out[of[k]] = kind[k];
    snprintf(path, sizeof path, "%s_surface_trail.u8", stem);
    rc = ic_write_file(path, out, m->nv);
    free(out);
    return rc;
}

/* <stem>_surface_banks.u8: 1 per vertex beside a cut. */
static int ic_trail_banks(const char *stem, const CloseupGrid *g, const uint8_t *cut, const MeshBinData *m, const int32_t *of, size_t *n)
{
    char path[2600];
    uint8_t *bank = (uint8_t *)malloc(g->ni * g->nj + 1), *out = (uint8_t *)malloc(m->nv + 1);
    size_t k = 0;
    int rc = -1;
    if (bank != NULL && out != NULL) {
        TrailFill_banks(g, cut, bank);
        for (k = 0, *n = 0; k < g->ni * g->nj; k++)
            if (of[k] >= 0) { out[of[k]] = bank[k]; *n += bank[k]; }
        snprintf(path, sizeof path, "%s_surface_banks.u8", stem);
        rc = ic_write_file(path, out, m->nv);
    }
    free(bank); free(out);
    return rc;
}

/* The place of lattice node k on the finished chart: the mean of the vertices nearest to it. */
static void ic_trail_place(const CloseupGrid *g, const MeshBinData *m, const int32_t *of, size_t k, double out[2])
{
    enum { REACH = 12 };
    const long i = (long)(k % g->ni), j = (long)(k / g->ni);
    long r = 0, a = 0, b = 0;
    out[0] = out[1] = NAN;
    for (r = 0; r <= REACH; r++) {
        double n = 0.0, x = 0.0, y = 0.0;
        for (b = -r; b <= r; b++)
            for (a = -r; a <= r; a++) {
                const long p = i + a, q = j + b;
                int32_t v = 0;
                if ((labs(a) != r && labs(b) != r) || p < 0 || q < 0 || p >= (long)g->ni || q >= (long)g->nj) continue;
                v = of[(size_t)q * g->ni + (size_t)p];
                if (v < 0) continue;
                n += 1.0; x += MeshBin_uv(m, (size_t)v * 2); y += MeshBin_uv(m, (size_t)v * 2 + 1);
            }
        if (n > 0.0) { out[0] = x / n; out[1] = y / n; return; }
    }
}

/* Length of a cut that stayed open, px. */
static double ic_trail_open_length(const TrailFillCut *c)
{
    return c->made && c->took > 0 ? c->length * (double)c->open / (double)c->took : 0.0;
}

/* <stem>_surface_cuts.csv: every cut of the last round (1: open; 2: closed again, its sides ended on one layer), and every
 * place its last solution crosses the layers uncut (0). */
static int ic_trail_cuts(const char *stem, const CloseupGrid *g, const MeshBinData *m, const int32_t *of, const TrailFillCuts *c)
{
    char path[2600];
    FILE *f = NULL;
    size_t q = 0;
    snprintf(path, sizeof path, "%s_surface_cuts.csv", stem);
    f = fopen(path, "wb");
    if (f == NULL) return -1;
    fprintf(f, "cut,after_solution,chart_x_px,chart_y_px,from_x_px,from_y_px,to_x_px,to_y_px,z,y,x,length_px,nodes,worst_cosine,"
               "sides_apart_vox,sides_overlap_vox,gap_px,sides_cosine,nodes_with_sides,lattice_col,lattice_row,sheets_same,sheets_other,open_px,measured_nodes\n");
    for (q = 0; q < c->n; q++) {
        const TrailFillCut *v = &c->v[q];
        double at[2], p0[2], p1[2];
        ic_trail_place(g, m, of, (size_t)v->node, at);
        ic_trail_place(g, m, of, (size_t)v->end[0], p0);
        ic_trail_place(g, m, of, (size_t)v->end[1], p1);
        fprintf(f, "%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f,%.2f,%.2f,%.1f,%zu,%.3f,%.2f,%.2f,%.1f,%.3f,%zu,%zu,%zu,%zu,%zu,%.1f,%zu\n", !v->made ? 0 : v->open > 0 ? 1 : 2, v->pass + 1, at[0],
                at[1], p0[0], p0[1], p1[0], p1[1], (double)v->centre[0], (double)v->centre[1], (double)v->centre[2], v->length, v->nodes,
                v->least, v->height, v->overlap, v->width, v->turn, v->sides, (size_t)v->node % g->ni, (size_t)v->node / g->ni, v->same, v->other, ic_trail_open_length(v), v->measured);
    }
    return fclose(f) == 0 ? 0 : -1;
}

/* <stem>_surface_doubled.csv: every place where the surface lies over itself, with both its layers. */
static int ic_trail_twice(const char *stem, const CloseupGrid *g, const MeshBinData *m, const int32_t *of, const TrailFillTwices *t)
{
    char path[2600];
    FILE *f = NULL;
    size_t q = 0;
    snprintf(path, sizeof path, "%s_surface_doubled.csv", stem);
    f = fopen(path, "wb");
    if (f == NULL) return -1;
    fprintf(f, "chart_x_px,chart_y_px,other_x_px,other_y_px,area_px2,measured_share,layers_apart_vox,chart_distance_px,z,y,x,other_z,other_y,other_x\n");
    for (q = 0; q < t->n; q++) {
        const TrailFillTwice *w = &t->v[q];
        const float *a = &g->pos[(size_t)w->node * 3], *b = &g->pos[(size_t)w->other * 3];
        double p0[2], p1[2];
        ic_trail_place(g, m, of, (size_t)w->node, p0);
        ic_trail_place(g, m, of, (size_t)w->other, p1);
        fprintf(f, "%.1f,%.1f,%.1f,%.1f,%.0f,%.3f,%.2f,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n", p0[0], p0[1], p1[0], p1[1],
                (double)w->nodes * g->h * g->h, (double)w->measured / (double)w->nodes, w->height, w->away, (double)a[0], (double)a[1],
                (double)a[2], (double)b[0], (double)b[1], (double)b[2]);
    }
    return fclose(f) == 0 ? 0 : -1;
}

/* The cuts of list c that were made in the measured sheet itself (walls), added to list w. */
static int ic_trail_walls_add(TrailFillCuts *w, const TrailFillCuts *c)
{
    size_t q = 0;
    for (q = 0; q < c->n; q++) {
        if (!c->v[q].made || c->v[q].measured == 0) continue;
        if (w->n == w->cap) {
            const size_t cap = w->cap ? 2 * w->cap : 16;
            TrailFillCut *v = (TrailFillCut *)realloc(w->v, cap * sizeof *v);
            if (v == NULL) return -1;
            w->v = v; w->cap = cap;
        }
        w->v[w->n++] = c->v[q];
    }
    return 0;
}

/* Length of the cuts that stay, px. */
static double ic_trail_cut_length(const TrailFillCuts *c)
{
    double sum = 0.0;
    size_t q = 0;
    for (q = 0; q < c->n; q++) sum += ic_trail_open_length(&c->v[q]);
    return sum;
}

static void ic_trail_stretch_json(FILE *f, const char *key, const IcTrailStretch *s)
{
    fprintf(f, "  \"%s\": {\"measured\": {\"faces\": %zu, \"over_1_25\": %.5f, \"over_1_5\": %.5f, \"over_2\": %.5f, \"p50\": %.4f, "
            "\"p99\": %.4f}, \"filled\": {\"faces\": %zu, \"over_1_25\": %.5f, \"over_1_5\": %.5f, \"over_2\": %.5f, \"p50\": %.4f, "
            "\"p99\": %.4f}},\n", key, s->faces[0], s->over[0][0], s->over[0][1], s->over[0][2], s->p50[0], s->p99[0],
            s->faces[1], s->over[1][0], s->over[1][1], s->over[1][2], s->p50[1], s->p99[1]);
}

static void ic_trail_log_stretch(const char *what, const IcTrailStretch *s)
{
    fprintf(stderr, "  trails: %s: stretch over 1.25 / 1.5 / 2: measured %.2f / %.2f / %.2f%%, the rest %.1f / %.1f / %.1f%%\n", what,
            100.0 * s->over[0][0], 100.0 * s->over[0][1], 100.0 * s->over[0][2], 100.0 * s->over[1][0], 100.0 * s->over[1][1],
            100.0 * s->over[1][2]);
}

static void ic_trail_log_flat(const CloseupFlatStats *f)
{
    fprintf(stderr, "  trails: flattened: %zu iterations, %s; energy %.6g -> %.6g; |log sigma| p99 %.4f -> %.4f; %zu nodes beside cuts "
            "continued from their side, %zu without one (%.1f s)\n", f->iterations, f->converged ? "converged" : "stopped at the limit",
            f->energy_first, f->energy_last, f->logs_p99_before, f->logs_p99_after, f->cut_nodes, f->cut_nodes_left, f->seconds);
}

static int ic_stage_fill_trails(const IcConfig *c0, const char *config)
{
    char stem[2600], path[2700], js[4800];
    IcConfig c = *c0;
    IcTrailOpts o;
    TrailFillTrace ev;
    float *mem = NULL;
    const int audit = (getenv("VESUVIUS_TRAIL_EVIDENCE") != NULL);
    IcTrailStretch before, after;
    TrailFillStats st[IC_TRAIL_ROUNDS_MAX];
    TrailFillCuts cuts, wall_cuts;                                          /* of the last round; of every round, in the measured sheet itself */
    TrailFillTwices twice;
    CloseupGrid g;
    CloseupFlatStats flat;
    CloseupDedupStats dedup;
    MeshBinData m;
    Arena_T arena = Arena_new();
    AsmAxis *axis = NULL;
    uint8_t *kind = NULL, *attr = NULL, *cut = NULL, *cut_before = NULL;
    int32_t *chart = NULL, *of = NULL;
    float *nrm = NULL;
    double *uv = NULL;
    const double t0 = ves_clock_sec();
    size_t nv = 0, nf = 0, doubled = 0, banks = 0, q = 0;
    int32_t adopt_first = INT32_MAX;
    double agree = 0.0;
    int round = 0, reflattened = 0, rc = 1;
    FILE *f = NULL;
    memset(&g, 0, sizeof g); memset(&m, 0, sizeof m); memset(st, 0, sizeof st); memset(&cuts, 0, sizeof cuts); memset(&twice, 0, sizeof twice); memset(&wall_cuts, 0, sizeof wall_cuts);
    if (ic_trail_opts(config, &o) != 0 || ic_trail_import(c.surface_source, &g, &adopt_first, &before) != 0) goto done;
    o.fill.recto = ic_trail_recto(c.axis, &g, &agree);
    axis = AsmAxis_load(arena, c.axis);
    if (axis == NULL) { fprintf(stderr, "ERROR: cannot read the axis %s\n", c.axis); goto done; }
    fprintf(stderr, "[ink_closeup] fill trails %s: lattice %zu x %zu -> %s/%s\n", c.surface_source, g.ni, g.nj, c.out_dir, c.id);
    ic_trail_log_stretch("as completed", &before);
    kind = (uint8_t *)malloc(g.ni * g.nj);
    uv = (double *)malloc(g.ni * g.nj * 2 * sizeof *uv);
    cut = (uint8_t *)malloc(g.ni * g.nj); of = (int32_t *)malloc(g.ni * g.nj * sizeof *of);
    cut_before = (uint8_t *)malloc(g.ni * g.nj);
    if (kind == NULL || uv == NULL || cut == NULL || of == NULL || cut_before == NULL) goto done;
    memset(&ev, 0, sizeof ev);
    if (audit) {
        const size_t nn = g.ni*g.nj;
        if (nn > INT32_MAX || nn > SIZE_MAX / (sizeof(float)*9)) goto done;
        mem = (float *)malloc(sizeof(float)*9*nn);
        if (mem == NULL) goto done;
        ev.up=mem; ev.dn=mem+nn; ev.target=mem+2*nn; ev.offset=mem+3*nn;
        ev.along=mem+4*nn; ev.face=mem+5*nn; ev.clear=mem+6*nn;
        ev.own_mesh=mem+7*nn; ev.material=mem+8*nn;
    }
    for (round = 0; round < o.rounds; round++) {
        TrailFillStats *s = &st[round];
        if (round > 0 && CloseupSurface_flatten_slim_cut(&g, cut, CLOSEUP_FLAT_PX, o.slim_iterations, uv, &flat) != 0) {
            fprintf(stderr, "ERROR: SLIM flattening failed; nothing written\n");
            goto done;
        }
        if (round > 0) ic_trail_log_flat(&flat);
        TrailFillCuts_free(&cuts);                                          /* every round decides anew, and looks first where the one before cut */
        if (round > 0) memcpy(cut_before, cut, g.ni * g.nj);
        o.fill.cut_before = round > 0 && wall_cuts.n > 0 ? cut_before : NULL;  /* a gap is looked at again anyway, a step that the first round filled is gentle now */
        if (round > 0) o.fill.walls = 0;                                    /* the measured sheet is the same: it was looked at */
        if (TrailFill_run(arena, &g, round > 0 ? uv : NULL, c.raw, o.sheets, &o.fill, kind, cut, &cuts, s, (audit && round==o.rounds-1) ? &ev : NULL) != 0) goto done;
        if (ic_trail_walls_add(&wall_cuts, &cuts) != 0) { fprintf(stderr, "ERROR: trail fill: no memory for the cuts\n"); goto done; }
        fprintf(stderr, "  trails: round %d: %zu measured nodes held; %zu solved (%zu guessed before, %zu empty), %.1f%% with a next "
                "sheet on both sides; %zu loose guesses removed; %.1f / %.1f vox off the plate at 50 / 90%%; enclosed holes %zu -> %zu; %zu measured parts "
                "joined, %zu kept apart; levels %.0f / %.0f; control surfaces at %zu nodes, %.1f / %.1f vox from the target at 50 / 90%%, the surface on %.1f%% of them; the sheet's own mesh runs on over %zu nodes; %zu "
                "cubes (%zu absent), %zu chunks (%.1f s, plate %.1f s)\n", round + 1, s->measured, s->solved,
                s->solved - s->added, s->added, 100.0 * (double)s->between / (double)(s->solved ? s->solved : 1), s->loose, s->offset_p50,
                s->offset_p90, s->holes_before, s->holes_after, s->parts_joined, s->parts_apart, s->air, s->papyrus, s->single, s->single_p50,
                s->single_p90, 100.0 * (double)s->single_on / (double)(s->single ? s->single : 1), s->own, s->cubes, s->cubes_absent, s->chunks, s->seconds, s->solve_seconds);
        fprintf(stderr, "  trails: round %d: %zu of %zu nodes with layers around them cross these or run back, %zu after %zu cuts (%.0f px, %zu "
                "nodes; layers %.1f vox apart; %zu places listed, %d solutions%s; meshes %.1f s, scan %.1f s, layers %.1f s)\n", round + 1, s->crossing_first, s->judged, s->crossing, s->cuts,
                ic_trail_cut_length(&cuts), s->cut_nodes, s->layer, cuts.n, s->passes, s->unsettled ? ", places left at the limit" : "", s->mesh_seconds, s->scan_seconds,
                s->layer_seconds);
        fprintf(stderr, "  trails: round %d: %zu places where the measured sheet climbs to another layer: %zu of its nodes solved again beside cuts, %zu left as they were\n",
                round + 1, s->walls, s->wall_nodes, s->wall_back);
        fprintf(stderr, "  trails: round %d: %zu nodes of cuts closed again where both sides ended on one layer, %zu cuts wholly\n", round + 1, s->healed, s->cuts_closed);
        fprintf(stderr, "  trails: round %d: the sheet's own face (%s, side by the axis on %.1f%%): %.2f vox ahead, contrast %.1f on %zu measured lines; clear on "
                "%zu of %zu solved nodes, %zu of them on its own mesh, %.1f / %.1f vox from the surface before the last look; %zu gaps, the largest %zu samples (%.1f s)\n", round + 1,
                s->face.sense > 0.0 ? "along the lines" : "against the lines", 100.0 * agree, s->face.offset, s->face.contrast, s->face.measured, s->face.clear,
                s->face.solved, s->face.on_mesh, s->face.moved_p50, s->face.moved_p90, s->face.gaps, s->face.largest, s->face_seconds);
    }
    if (ic_trail_doubled(&g, kind, &dedup) != 0) goto done;
    doubled = dedup.dropped_fill;
    fprintf(stderr, "  trails: %zu filled nodes lie on papyrus that the surface holds elsewhere: kept and marked\n", doubled);
    if (TrailFill_twice(arena, &g, &twice) != 0) goto done;
    fprintf(stderr, "  trails: the surface covers two sheets at %zu places (%.2f%% of its nodes lie over or under another part of it)\n", twice.n,
            100.0 * (double)twice.nodes / (double)(st[o.rounds - 1].measured + st[o.rounds - 1].solved));
    c.grow_reflatten = 1;
    c.keep_fills = 1;
    c.cut_nodes = cut;
    c.slim_iters = o.slim_iterations;
    if (ic_grow_surface_files(&c, &g, axis, adopt_first, -1, 0, t0, &flat, &reflattened, &nv, &nf, &dedup) != 0 || !reflattened) goto done;
    ic_trail_log_flat(&flat);
    snprintf(stem, sizeof stem, "%s/%s", c.out_dir, c.id);
    if (ic_trail_load(stem, &m, &nrm, &attr, &chart) != 0 || ic_trail_stretch(&m, attr, &after) != 0) goto done;
    ic_trail_log_stretch("filled and flattened again", &after);
    if (ic_trail_vertices(&g, &m, of) != 0 || ic_trail_kinds(stem, &g, kind, &m, of) != 0 || ic_trail_cuts(stem, &g, &m, of, &cuts) != 0 ||
        ic_trail_twice(stem, &g, &m, of, &twice) != 0 || ic_trail_banks(stem, &g, cut, &m, of, &banks) != 0) {
        fprintf(stderr, "ERROR: cannot write the kinds and cuts of %s\n", stem);
        goto done;
    }
    if (audit) {
        /* Native little-endian, 64-byte header, then one record per exported vertex
           in mesh order. Each one is the input lattice index and nine float32 values.
           The mapping is recorded before discarding the lattice. No UV inversion. */
        const uint64_t dims[3] = {(uint64_t)g.ni, (uint64_t)g.nj, (uint64_t)m.nv};
        const double uv0[4] = {g.u0,g.v0,g.h,1.0};
        const size_t nn = g.ni*g.nj;
        size_t at, next = 0;
        unsigned char buf[40*2048];
        snprintf(path,sizeof path,"%s_surface_evidence.bin",stem);
        f = fopen(path,"wb");
        if (f == NULL || fwrite("TFPROOF1",1,8,f)!=8 || fwrite(dims,sizeof dims,1,f)!=1 ||
            fwrite(uv0,sizeof uv0,1,f)!=1) goto done;
        for (at = 0; at<nn; ++at) {
            if (of[at] < 0) continue;
            if ((size_t)of[at] != next) goto done;
            const uint32_t slot = (uint32_t)at;
            unsigned char *r = buf + (next%2048)*40;
            memcpy(r,&slot,4);
            for (size_t i=0;i<9;i++) memcpy(r+4+4*i,mem+i*nn+at,4);
            next++;
            if (next%2048==0 && fwrite(buf,40,2048,f)!=2048) goto done;
        }
        if (next!=m.nv || fwrite(buf,40,next%2048,f)!=next%2048) goto done;
        int err = fclose(f); f=NULL;
        if (err) goto done;
    }
    snprintf(path, sizeof path, "%s_surface_report.json", stem);
    f = fopen(path, "wb");
    if (f == NULL) goto done;
    fprintf(f, "{\n  \"schema\": \"ink-closeup-trailfill-v1\",\n");
    ic_json_str(js, sizeof js, c.id); fprintf(f, "  \"id\": %s,\n", js);
    ic_json_str(js, sizeof js, c.surface_source); fprintf(f, "  \"surface_source\": %s,\n", js);
    ic_json_str(js, sizeof js, c.raw); fprintf(f, "  \"raw\": %s,\n", js);
    ic_json_str(js, sizeof js, o.sheets); fprintf(f, "  \"sheets\": %s,\n", js);
    fprintf(f, "  \"measured_geometry\": \"%s\",\n  \"reach_vox\": %.1f, \"weld_vox\": %.1f, \"line_vox\": %.1f, \"tension_nodes\": %.2f, "
            "\"cuts\": %s,\n  \"rounds\": [", st[0].wall_nodes + st[o.rounds - 1].wall_nodes > 0 ? "kept bit for bit but where the sheet climbed to another layer (walls)" : "kept bit for bit",
            o.fill.reach_vox, o.fill.weld_vox, o.fill.line_vox, o.fill.tension_nodes, o.fill.cuts ? "true" : "false");
    for (round = 0; round < o.rounds; round++) {
        const TrailFillStats *s = &st[round];
        fprintf(f, "%s\n    {\"measured\": %zu, \"extrapolated_before\": %zu, \"solved\": %zu, \"empty_before\": %zu, \"between_sheets\": %zu, \"loose_removed\": %zu, "
                "\"holes_before\": %zu, \"holes_after\": %zu, \"parts_joined\": %zu, \"parts_apart\": %zu, \"offset_p50\": %.3f, \"offset_p90\": %.3f, "
                "\"air\": %.1f, \"papyrus\": %.1f, \"control_nodes\": %zu, \"control_p50\": %.3f, \"control_p90\": %.3f, \"control_on\": %zu, \"own_mesh\": %zu, "
                "\"cubes\": %zu, \"cubes_absent\": %zu, \"chunks\": %zu, \"judged\": %zu, \"crossing_uncut\": %zu, \"crossing\": %zu, "
                "\"walls\": %zu, \"wall_nodes\": %zu, \"wall_nodes_put_back\": %zu, \"cuts\": %zu, \"cut_nodes\": %zu, \"layer_vox\": %.2f, \"solutions\": %d, \"places_left_at_limit\": %s, \"seconds\": %.2f,\n     \"face\": {\"sense\": %.0f, \"offset_vox\": %.3f, \"contrast\": %.2f, "
                "\"measured_lines\": %zu, \"clear\": %zu, \"on_mesh\": %zu, \"moved_p50\": %.3f, \"moved_p90\": %.3f, \"gaps\": %zu, \"largest_gap_samples\": %zu, \"seconds\": %.2f}}", round ? "," : "", s->measured,
                s->extrapolated, s->solved, s->added, s->between, s->loose, s->holes_before, s->holes_after, s->parts_joined, s->parts_apart, s->offset_p50,
                s->offset_p90, s->air, s->papyrus, s->single, s->single_p50, s->single_p90, s->single_on, s->own, s->cubes, s->cubes_absent, s->chunks,
                s->judged, s->crossing_first, s->crossing, s->walls, s->wall_nodes, s->wall_back, s->cuts, s->cut_nodes, s->layer, s->passes, s->unsettled ? "true" : "false", s->seconds, s->face.sense,
                s->face.offset, s->face.contrast, s->face.measured, s->face.clear, s->face.on_mesh, s->face.moved_p50, s->face.moved_p90, s->face.gaps, s->face.largest, s->face_seconds);
    }
    fprintf(f, "\n  ],\n  \"cuts\": {\"count\": %zu, \"length_px\": %.1f, \"closed_again\": %zu, \"nodes_closed_again\": %zu, \"places_listed\": %zu, \"list\": \"%s_surface_cuts.csv\", "
            "\"bank_vertices\": %zu, \"banks\": \"%s_surface_banks.u8\"},\n",
            st[o.rounds - 1].cuts, ic_trail_cut_length(&cuts), st[o.rounds - 1].cuts_closed, st[o.rounds - 1].healed, cuts.n, c.id, banks, c.id);
    fprintf(f, "  \"cuts_in_measured_sheet\": [");                           /* where two joined pieces lie on different layers */
    for (q = 0; q < wall_cuts.n; q++) {
        const TrailFillCut *w = &wall_cuts.v[q];
        fprintf(f, "%s\n    {\"z\": %.1f, \"y\": %.1f, \"x\": %.1f, \"length_px\": %.1f, \"sides_apart_vox\": %.2f, \"places_other_layer_runs_on\": %zu, \"places_none\": %zu}", q ? "," : "",
                (double)w->centre[0], (double)w->centre[1], (double)w->centre[2], w->length, w->height, w->other, w->same);
    }
    fprintf(f, "%s],\n", wall_cuts.n ? "\n  " : "");
    ic_trail_stretch_json(f, "stretch_before", &before);
    ic_trail_stretch_json(f, "stretch_after", &after);
    fprintf(f, "  \"flatten\": {\"method\": \"%s\", \"coarse_nodes\": %zu, \"fringe_nodes\": %zu, \"components\": %zu, \"iterations\": %zu, \"converged\": %s, "
            "\"logs_p99_before\": %.5f, \"logs_p99_after\": %.5f, \"area_ratio\": %.5f, \"seconds\": %.2f},\n", IC_GROW_FLATTEN_METHOD,
            flat.coarse_nodes, flat.coarse_fringe, flat.components, flat.iterations, flat.converged ? "true" : "false", flat.logs_p99_before, flat.logs_p99_after,
            flat.area_ratio, flat.seconds);
    fprintf(f, "  \"doubled_kept\": %zu,\n", doubled);
    fprintf(f, "  \"covers_two_sheets\": {\"places\": %zu, \"nodes\": %zu, \"list\": \"%s_surface_doubled.csv\"},\n", twice.n, twice.nodes, c.id);
    fprintf(f, "  \"surface\": {\"verts\": %zu, \"faces\": %zu},\n  \"seconds\": %.2f\n}\n", nv, nf, ves_clock_sec() - t0);
    rc = fclose(f) != 0;
    f = NULL;
    fprintf(stderr, "[ink_closeup] SUMMARY fill trails id=%s: %zu nodes solved, holes %zu -> %zu, %zu cuts of %.0f px, verts=%zu faces=%zu (%.1fs)\n",
            c.id, st[0].solved, st[0].holes_before, st[o.rounds - 1].holes_after, st[o.rounds - 1].cuts, ic_trail_cut_length(&cuts), nv, nf,
            ves_clock_sec() - t0);
done:
    if (f != NULL) fclose(f);
    TrailFillTwices_free(&twice);
    CloseupGrid_free(&g);
    MeshBin_dispose(&m);
    Arena_dispose(&arena);
    TrailFillCuts_free(&cuts);
    TrailFillCuts_free(&wall_cuts);
    free(mem); free(kind); free(uv); free(attr); free(chart); free(nrm); free(cut); free(of); free(cut_before);
    return rc;
}

/* The solved copy of a known-answer run with what it saw, for a look at single places: <path> = int32 ni, nj; float32
 * [nj, ni, 3] solved positions; uint8 [nj, ni] 1 = hidden sheet that was filled; float32 [nj, ni] next sheet outside, inside,
 * target and surface over the plate; float32 [nj, ni, 3] the plate's normals; float32 [nj, ni, 3] the surface before; uint8
 * [nj, ni] each the states before and after. */
static int ic_trail_dump(const char *path, const CloseupGrid *g, const CloseupGrid *t, const TrailFillTrace *r)
{
    const size_t nn = g->ni * g->nj;
    const int32_t dim[2] = { (int32_t)g->ni, (int32_t)g->nj };
    uint8_t *hidden = (uint8_t *)malloc(nn + 1);
    FILE *f = fopen(path, "wb");
    size_t k = 0;
    int ok = f != NULL && hidden != NULL;
    for (k = 0; ok && k < nn; k++) hidden[k] = (uint8_t)(g->state[k] == CLOSEUP_NODE_DATA && t->state[k] == CLOSEUP_NODE_FILL);
    ok = ok && fwrite(dim, sizeof dim, 1, f) == 1 && fwrite(t->pos, 3 * sizeof(float), nn, f) == nn && fwrite(hidden, 1, nn, f) == nn &&
         fwrite(r->up, sizeof(float), nn, f) == nn && fwrite(r->dn, sizeof(float), nn, f) == nn &&
         fwrite(r->target, sizeof(float), nn, f) == nn && fwrite(r->offset, sizeof(float), nn, f) == nn &&
         fwrite(r->normal, 3 * sizeof(float), nn, f) == nn && fwrite(g->pos, 3 * sizeof(float), nn, f) == nn &&
         fwrite(g->state, 1, nn, f) == nn && fwrite(t->state, 1, nn, f) == nn &&
         fwrite(r->face, sizeof(float), nn, f) == nn && fwrite(r->clear, sizeof(float), nn, f) == nn;
    if (f != NULL && fclose(f) != 0) ok = 0;
    free(hidden);
    return ok ? 0 : -1;
}

/* --fill-trails-check SEED [DUMP]: a known answer on this surface (TrailFill_known_answer), with the evidence and with the
 * plate alone.  Prints a table; writes nothing but the dump asked for. */
static int ic_stage_fill_trails_check(const IcConfig *c, const char *config, uint32_t seed, const char *dump)
{
    IcTrailOpts o;
    TrailFillCheck k[2];
    CloseupGrid g, solved;
    TrailFillTrace trace;
    Arena_T arena = Arena_new();
    int32_t adopt_first = 0;
    double agree = 0.0;
    int e = 0, q = 0, rc = 1;
    memset(&g, 0, sizeof g); memset(&solved, 0, sizeof solved); memset(&trace, 0, sizeof trace);
    if (ic_trail_opts(config, &o) != 0 || ic_trail_import(c->surface_source, &g, &adopt_first, NULL) != 0) goto done;
    o.fill.recto = ic_trail_recto(c->axis, &g, &agree);
    printf("the written face looks %s the stored normals (%.1f%% of the measured sheet)\n", o.fill.recto > 0 ? "along" : o.fill.recto < 0 ? "against" : "either way of", 100.0 * agree);
    if (dump != NULL) {
        trace.up = (float *)ARENA_ALLOC(arena, g.ni * g.nj * sizeof(float)); trace.dn = (float *)ARENA_ALLOC(arena, g.ni * g.nj * sizeof(float));
        trace.target = (float *)ARENA_ALLOC(arena, g.ni * g.nj * sizeof(float)); trace.offset = (float *)ARENA_ALLOC(arena, g.ni * g.nj * sizeof(float));
        trace.normal = (float *)ARENA_ALLOC(arena, g.ni * g.nj * 3 * sizeof(float));
        trace.face = (float *)ARENA_ALLOC(arena, g.ni * g.nj * sizeof(float)); trace.clear = (float *)ARENA_ALLOC(arena, g.ni * g.nj * sizeof(float));
    }
    memset(k, 0, sizeof k);
    for (e = dump != NULL; e < 2; e++) {                                    /* with a dump: the evidence's run only */
        const int keep = dump != NULL && e == 1;
        o.fill.evidence = e;
        rc = TrailFill_known_answer(arena, &g, c->raw, o.sheets, &o.fill, seed, 0.55, &k[e], keep ? &solved : NULL, keep ? &trace : NULL);
        if (rc != 0) { fprintf(stderr, "ERROR: no known answer (%s)\n", rc > 0 ? "no place for the outlines" : "failed"); rc = 1; goto done; }
    }
    printf("%s seed %u: sheet hidden behind the outlines of its own gaps, distance of the fill from it\n", c->id, seed);
    printf("  its face %.2f vox ahead, contrast %.1f on %zu measured lines; clear on %zu of %zu solved nodes; %.1f s\n", k[1].face.offset, k[1].face.contrast, k[1].face.measured, k[1].face.clear, k[1].face.solved, k[1].face_seconds);
    printf("  to the edge, vox     nodes    plate alone 50/90%%  over 5     with evidence 50/90%%  over 5\n");
    for (q = 0; q < TRAILFILL_BINS; q++) {
        if (k[1].n[q] == 0) continue;
        printf("  %3.0f to %-4.0f      %9zu       %5.1f %5.1f    %4.0f%%          %5.1f %5.1f      %4.0f%%\n", TrailFill_bin_vox[q],
               fmin(TrailFill_bin_vox[q + 1], 999.0), k[1].n[q], k[0].p50[q], k[0].p90[q], 100.0 * k[0].over5[q], k[1].p50[q],
               k[1].p90[q], 100.0 * k[1].over5[q]);
    }
    printf("  cut although it is one sheet: %zu of %zu hidden nodes (%.3f%%)\n", k[1].cut, k[1].hidden, 100.0 * (double)k[1].cut / (double)k[1].hidden);
    rc = dump != NULL ? ic_trail_dump(dump, &g, &solved, &trace) != 0 : 0;
done:
    CloseupGrid_free(&g); CloseupGrid_free(&solved);
    Arena_dispose(&arena);
    return rc;
}
