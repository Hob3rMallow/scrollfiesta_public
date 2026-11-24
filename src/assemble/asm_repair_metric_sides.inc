/* Inspect which side of an original boundary contains each chart's material.
 * UV aliases are quotiented by immutable source vertex ID, so a repair slit
 * cannot manufacture a different original boundary. This is evidence only. */
typedef struct AmsEdge { int32_t lo, hi, a, b, tip; } AmsEdge;
typedef struct AmsVertex { int32_t id, vertex; } AmsVertex;
typedef struct AmsSide { double source[3], uv[2]; int edges, valid; } AmsSide;

static int ams_edge_order(const void *one, const void *two)
{
    const AmsEdge *a = one, *b = two;
    if (a->lo != b->lo) return a->lo < b->lo ? -1 : 1;
    return a->hi < b->hi ? -1 : a->hi > b->hi;
}

static int ams_vertex_order(const void *one, const void *two)
{
    const AmsVertex *a = one, *b = two;
    return a->id < b->id ? -1 : a->id > b->id;
}

static int ams_sides(Arena_T arena, const AsmField *f, size_t chart, const AsmCorr *corr,
                     size_t count, int side, AmsSide *out)
{
    const AsmChart *ch = f->run->charts+chart; size_t first = f->vertex_offset[chart];
    if (first == SIZE_MAX || ch->nv > 500000 || ch->nf > 300000 || count > 4096) return 0;
    AmsVertex *vertices = ARENA_ALLOC(arena,ch->nv*sizeof(AmsVertex));
    for (size_t v = 0; v < ch->nv; v++) {
        int32_t id = ch->vid ? ch->vid[v] : (int32_t)v; if (id < 0) return 0;
        vertices[v] = (AmsVertex){id,(int32_t)v};
    }
    qsort(vertices,ch->nv,sizeof *vertices,ams_vertex_order);
    for (size_t v = 1; v < ch->nv; v++) if (vertices[v].id == vertices[v-1].id &&
        memcmp(ch->xyz+3*(size_t)vertices[v].vertex,ch->xyz+3*(size_t)vertices[v-1].vertex,3*sizeof(float))) return 0;
    AmsEdge *edges = ARENA_ALLOC(arena,3*ch->nf*sizeof(AmsEdge));
    for (size_t t = 0; t < ch->nf; t++) for (int k = 0; k < 3; k++) {
        const int32_t *tri = ch->faces+3*t; int32_t a = tri[k], b = tri[(k+1)%3], tip = tri[(k+2)%3];
        if (a < 0 || b < 0 || tip < 0 || (size_t)a >= ch->nv || (size_t)b >= ch->nv || (size_t)tip >= ch->nv) return 0;
        int32_t va = ch->vid ? ch->vid[a] : a, vb = ch->vid ? ch->vid[b] : b;
        if (va == vb) return 0;
        edges[3*t+k] = (AmsEdge){va<vb?va:vb,va<vb?vb:va,a,b,tip};
    }
    qsort(edges,3*ch->nf,sizeof *edges,ams_edge_order);
    for (size_t at = 0; at < 3*ch->nf;) {
        size_t end = at+1;
        while (end < 3*ch->nf && edges[end].lo == edges[at].lo && edges[end].hi == edges[at].hi) end++;
        if (end-at > 2) return 0;
        if (end-at == 1) {
            const AmsEdge *e = edges+at; double inner[2][3] = {{0}}; int valid = 1;
            for (int space = 0; space < 2; space++) {
                int dimension = space ? 2 : 3; double tangent[3] = {0}, toward[3] = {0}, length = 0, dot = 0, norm = 0;
                for (int d = 0; d < dimension; d++) {
                    double a = space ? f->uv[2*(first+(size_t)e->a)+d] : ch->xyz[3*(size_t)e->a+d];
                    double b = space ? f->uv[2*(first+(size_t)e->b)+d] : ch->xyz[3*(size_t)e->b+d];
                    double p = space ? f->uv[2*(first+(size_t)e->tip)+d] : ch->xyz[3*(size_t)e->tip+d];
                    tangent[d] = b-a; toward[d] = (p-a)-.5*tangent[d]; length += tangent[d]*tangent[d]; dot += tangent[d]*toward[d];
                }
                if (!(length > 0)) { valid = 0; break; }
                for (int d = 0; d < dimension; d++) { inner[space][d] = toward[d]-tangent[d]*dot/length; norm += inner[space][d]*inner[space][d]; }
                if (!(norm > 0) || !isfinite(norm)) { valid = 0; break; }
                for (int d = 0; d < dimension; d++) inner[space][d] /= sqrt(norm);
            }
            for (size_t k = 0; k < count; k++) {
                int32_t v = side ? corr[k].vb : corr[k].va;
                if (v < 0 || (size_t)v >= ch->nv) return 0;
                int32_t id = ch->vid ? ch->vid[v] : v;
                if (id != e->lo && id != e->hi) continue;
                out[k].edges++; if (!valid) { out[k].valid = -1; continue; }
                for (int d = 0; d < 3; d++) out[k].source[d] += inner[0][d];
                for (int d = 0; d < 2; d++) out[k].uv[d] += inner[1][d];
            }
        }
        at = end;
    }
    for (size_t k = 0; k < count; k++) {
        double a = hypot(hypot(out[k].source[0],out[k].source[1]),out[k].source[2]), b = hypot(out[k].uv[0],out[k].uv[1]);
        out[k].valid = out[k].edges == 2 && out[k].valid >= 0 && a > 0 && b > 0;
        if (out[k].valid) {
            for (int d = 0; d < 3; d++) out[k].source[d] /= a;
            for (int d = 0; d < 2; d++) out[k].uv[d] /= b;
        }
    }
    return 1;
}

static int ams_trace(const AsmField *f, const size_t *relations, size_t count, const char *dir)
{
    Arena_T arena = Arena_new(); char path[2048]; snprintf(path,sizeof path,"%s/boundary_sides.csv",dir);
    FILE *csv = fopen(path,"wb"); int okay = csv != NULL; if (!okay) goto done;
    okay &= fprintf(csv,"relation,observation,chart_a,chart_b,vertex_a,vertex_b,source_vertex_a,source_vertex_b,valid,source_interior_cosine,uv_interior_cosine\n") >= 0;
    for (size_t i = 0; i < count && okay; i++) {
        Arena_Mark mark = Arena_save(arena); const AsmRelation *r = f->run->rels+relations[i];
        size_t n = (size_t)r->corr_count; const AsmCorr *corr = f->run->corr+r->corr_first;
        AmsSide *a = ARENA_CALLOC(arena,n,sizeof(AmsSide)), *b = ARENA_CALLOC(arena,n,sizeof(AmsSide));
        int valid = ams_sides(arena,f,(size_t)r->a,corr,n,0,a) && ams_sides(arena,f,(size_t)r->b,corr,n,1,b);
        const AsmChart *ca = f->run->charts+r->a, *cb = f->run->charts+r->b;
        for (size_t k = 0; k < n; k++) {
            double source = 0, uv = 0;
            for (int d = 0; d < 3; d++) source += a[k].source[d]*b[k].source[d];
            for (int d = 0; d < 2; d++) uv += a[k].uv[d]*b[k].uv[d];
            okay &= fprintf(csv,"%zu,%zu,%d,%d,%d,%d,%d,%d,%d,%.17g,%.17g\n",relations[i],k,r->a,r->b,corr[k].va,corr[k].vb,
                ca->vid?ca->vid[corr[k].va]:corr[k].va,cb->vid?cb->vid[corr[k].vb]:corr[k].vb,
                valid && a[k].valid && b[k].valid,source,uv) >= 0;
        }
        Arena_restore(arena,mark);
    }
done:
    if (csv && fclose(csv)) okay = 0;
    Arena_dispose(&arena); return okay;
}
