/* Chart order and each chart's vertex/face order match agj_push_surface on
 * the concatenated inputs. There is no whole-round vertex index. */
static int agj_piece_count_add(size_t *count, size_t extra)
{
    if (*count > (size_t)INT32_MAX || extra > (size_t)INT32_MAX-*count) return -1;
    *count += extra;
    return 0;
}

static int32_t agj_source_piece(int32_t source, const int32_t *piece_of_source, size_t n_source)
{
    return source >= 0 && (size_t)source < n_source ? piece_of_source[source] : -1;
}

static void agj_surface_release(AgjSurface *surface)
{
    free(surface->vown); free(surface->owned_xyz); free(surface->owned_uv); free(surface->owned_faces);
    memset(surface,0,sizeof *surface);
}

static int agj_push_batch(AsmRun *run, AlfBatch *batch, const int32_t *piece_of_source, size_t n_pieces, int kind,
                           AgjSurface **surf, size_t *n_surf, size_t n_source)
{
    size_t slots = n_pieces ? n_pieces : 1, map_cap = 0, adopted_v = 0, copied_v = 0, charts_added = 0;
    size_t *count_v = NULL, *count_f = NULL, *single = NULL, *chart_of = NULL, *written = NULL;
    int32_t *map = NULL; int rc = -1;
    if (!run || !batch || !surf || !n_surf || (n_source && !piece_of_source) ||
        n_source > run->n_charts || run->n_charts-n_source != *n_surf ||
        (batch->n && !batch->parts) || slots > SIZE_MAX/sizeof(size_t)) return -1;
    count_v = calloc(slots,sizeof *count_v); count_f = calloc(slots,sizeof *count_f);
    single = malloc(slots*sizeof *single); chart_of = malloc(slots*sizeof *chart_of); written = calloc(slots,sizeof *written);
    if (!count_v || !count_f || !single || !chart_of || !written) goto done;
    for (size_t p = 0; p < n_pieces; p++) { single[p] = SIZE_MAX; chart_of[p] = SIZE_MAX; }
    /* Validate all local indices and count by final owner before creating
     * any chart or transferring ownership of an input allocation. */
    for (size_t k = 0; k < batch->n; k++) {
        const AlfOut *o = batch->parts+k;
        if (o->nv > (size_t)INT32_MAX || o->nf > SIZE_MAX/3 ||
            (o->nv && (!o->xyz || !o->uv || !o->chart)) || (o->nf && !o->faces)) goto done;
        for (size_t v = 0; v < o->nv; v++) {
            int32_t p = agj_source_piece(o->chart[v],piece_of_source,n_source);
            if (p < 0) continue;
            if ((size_t)p >= n_pieces || agj_piece_count_add(count_v+p,1)) goto done;
            if (single[p] == SIZE_MAX) single[p] = k;
            else if (single[p] != k) single[p] = SIZE_MAX-1;
        }
        for (size_t t = 0; t < o->nf; t++) {
            const int32_t *f = o->faces+3*t;
            for (int d = 0; d < 3; d++) if (f[d] < 0 || (size_t)f[d] >= o->nv) goto done;
            int32_t p = agj_source_piece(o->chart[f[0]],piece_of_source,n_source);
            if (p >= 0) { if (count_f[p] == SIZE_MAX) goto done; count_f[p]++; }
        }
    }
    for (size_t p = 0; p < n_pieces; p++) if (count_v[p] && count_f[p]) charts_added++;
    if (run->n_charts > (size_t)INT32_MAX || charts_added > (size_t)INT32_MAX-run->n_charts ||
        charts_added > SIZE_MAX-*n_surf || *n_surf+charts_added > SIZE_MAX/sizeof **surf) goto done;
    if (charts_added) {
        AgjSurface *next = realloc(*surf,(*n_surf+charts_added)*sizeof *next);
        if (!next) goto done;
        *surf = next;
    }
    for (size_t p = 0; p < n_pieces; p++) {
        if (!count_v[p] || !count_f[p]) continue;
        if (count_v[p] > SIZE_MAX/(3*sizeof(float)) || count_v[p] > SIZE_MAX/(2*sizeof(double)) ||
            count_f[p] > SIZE_MAX/(3*sizeof(int32_t))) goto done;
        AlfOut *o = single[p] < batch->n ? batch->parts+single[p] : NULL;
        int adopt = o && o->nv == count_v[p] && o->nf == count_f[p];
        AsmChart c; memset(&c,0,sizeof c);
        c.id = (int32_t)run->n_charts; c.cube = -1; c.comp = -1; c.parent = -1; c.component = -1;
        c.placed = 1; c.placement_state = ASM_PLACE_ROOT; c.placement_group = -1; c.placement_parent = -1;
        c.nv = count_v[p]; c.nf = adopt ? o->nf : 0;
        c.xyz = adopt ? o->xyz : ARENA_ALLOC(run->arena,3*c.nv*sizeof *c.xyz);
        c.placed_uv = adopt ? o->uv : ARENA_ALLOC(run->arena,2*c.nv*sizeof *c.placed_uv);
        c.faces = adopt ? o->faces : ARENA_ALLOC(run->arena,3*count_f[p]*sizeof *c.faces);
        c.nrm = ARENA_CALLOC(run->arena,3*c.nv,sizeof *c.nrm);
        c.uv = ARENA_ALLOC(run->arena,2*c.nv*sizeof *c.uv); c.boundary = ARENA_CALLOC(run->arena,c.nv,1);
        AgjSurface *owned = *surf+*n_surf; memset(owned,0,sizeof *owned); owned->kind = kind;
        owned->vown = adopt ? o->chart : malloc(c.nv*sizeof *owned->vown);
        if (!owned->vown) goto done;
        if (adopt) {
            for (size_t v = 0; v < 2*c.nv; v++) c.uv[v] = (float)o->uv[v];
            owned->owned_xyz = o->xyz; owned->owned_uv = o->uv; owned->owned_faces = o->faces;
            memset(o,0,sizeof *o); adopted_v += c.nv;
        }
        chart_of[p] = AsmRun_push_chart(run,&c); (*n_surf)++;
    }
    size_t lost_unowned = 0, lost_across = 0;
    for (size_t k = 0; k < batch->n; k++) {
        AlfOut *o = batch->parts+k;
        if (o->nv > map_cap) {
            if (o->nv > SIZE_MAX/sizeof *map) goto done;
            int32_t *next = realloc(map,o->nv*sizeof *next);
            if (!next) goto done;
            map = next; map_cap = o->nv;
        }
        for (size_t v = 0; v < o->nv; v++) {
            int32_t p = agj_source_piece(o->chart[v],piece_of_source,n_source); map[v] = -1;
            if (p < 0 || chart_of[p] == SIZE_MAX) continue;
            AsmChart *ch = run->charts+chart_of[p]; size_t w = written[p]++;
            map[v] = (int32_t)w; copied_v++;
            memcpy(ch->xyz+3*w,o->xyz+3*v,3*sizeof *ch->xyz);
            ch->placed_uv[2*w] = o->uv[2*v]; ch->placed_uv[2*w+1] = o->uv[2*v+1];
            ch->uv[2*w] = (float)o->uv[2*v]; ch->uv[2*w+1] = (float)o->uv[2*v+1];
            (*surf)[chart_of[p]-n_source].vown[w] = o->chart[v];
        }
        for (size_t t = 0; t < o->nf; t++) {
            const int32_t *f = o->faces+3*t; int32_t p = agj_source_piece(o->chart[f[0]],piece_of_source,n_source);
            if (p < 0 || chart_of[p] == SIZE_MAX) { lost_unowned++; continue; }
            int okay = 1;
            for (int d = 0; d < 3; d++) okay &= agj_source_piece(o->chart[f[d]],piece_of_source,n_source) == p;
            if (!okay) { lost_across++; continue; }
            AsmChart *ch = run->charts+chart_of[p];
            for (int d = 0; d < 3; d++) ch->faces[3*ch->nf+(size_t)d] = map[f[d]];
            ch->nf++;
        }
        alf_out_free(o);
    }
    if (lost_unowned || lost_across)
        fprintf(stderr,"[grow join] batched %s: %zu unowned and %zu cross-owner faces not carried (same ownership policy)\n",
                kind == 1 ? "fill" : kind == 3 ? "membranes" : "growth",lost_unowned,lost_across);
    /* Match the original face/vertex accumulation order exactly. */
    for (size_t p = 0; p < n_pieces; p++) {
        if (chart_of[p] == SIZE_MAX) continue;
        AsmChart *c = run->charts+chart_of[p]; double area = 0, cen[3] = {0,0,0};
        for (size_t t = 0; t < c->nf; t++) {
            const int32_t *f = c->faces+3*t; const float *a = c->xyz+3*(size_t)f[0], *b = c->xyz+3*(size_t)f[1], *e = c->xyz+3*(size_t)f[2];
            double u[3] = {b[0]-a[0],b[1]-a[1],b[2]-a[2]}, w[3] = {e[0]-a[0],e[1]-a[1],e[2]-a[2]};
            double n[3] = {u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0]};
            area += 0.5*sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
            for (int d = 0; d < 3; d++) for (int q = 0; q < 3; q++) c->nrm[3*(size_t)f[d]+(size_t)q] += (float)n[q];
        }
        for (size_t v = 0; v < c->nv; v++) {
            float *n = c->nrm+3*v; double len = sqrt((double)n[0]*n[0]+(double)n[1]*n[1]+(double)n[2]*n[2]);
            if (len > 0) for (int d = 0; d < 3; d++) n[d] = (float)(n[d]/len);
            for (int d = 0; d < 3; d++) cen[d] += c->xyz[3*v+(size_t)d];
        }
        c->area3d = area;
        for (int d = 0; d < 3; d++) c->centroid[d] = cen[d]/(double)c->nv;
    }
    fprintf(stderr,"[grow join] batched %s handoff: %zu parts, %zu charts, %zu vertices adopted, %zu copied; %.3f MiB local map\n",
            kind == 1 ? "fill" : kind == 3 ? "membranes" : "growth",batch->n,charts_added,adopted_v,copied_v,(double)map_cap*sizeof *map/1048576.0);
    rc = 0;
done:
    free(count_v); free(count_f); free(single); free(chart_of); free(written); free(map);
    return rc;
}

/* (gw5) SOLID's membranes for agj_push_batch: the groups' parts that have faces, in group order, each taken whole.  That is
 * the order and the selection of the old concatenation (agj_solid_round appended each group with faces to one int32-indexed
 * AlfOut, refused past INT32_MAX vertices a round), so agj_push_batch makes exactly the charts agj_push_surface made of it;
 * a group's part without faces stays in mems for the caller to free.  0 = done. */
static int agj_membrane_batch(AlfOut *mems, size_t n, AlfBatch *out)
{
    size_t n_parts = 0, k = 0;
    if (!out || (n && !mems)) return -1;
    for (size_t p = 0; p < n; p++) n_parts += mems[p].nf != 0;
    if (alf_batch_init(out, n_parts)) return -1;
    for (size_t p = 0; p < n; p++) if (mems[p].nf) alf_batch_take(out, k++, mems+p);
    return 0;
}
