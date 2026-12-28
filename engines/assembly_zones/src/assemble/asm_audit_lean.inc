/* THE CLOSING AUDIT WITHOUT A SECOND COPY OF THE SHEET (2026-12-25, vesuvius-c-a0; the user on the full-size runs: "you need to do something about your
 * memory footprint").
 * The audit used to build one whole field: its own copy of every placed chart (source, faces, labels), a rest metric for every face, one contact tree
 * over all faces, and, to read the export back, the saved mesh a second time.  On the sealed PHerc0139 box (17 M vertices) that was 280 bytes a vertex
 * beside the run's own 147, and the largest need of the whole assembly.  Only the placed coordinates (16 bytes a vertex) and the seam rows are wanted all
 * at once (AsmField_new_pack).  Here the faces are measured chart by chart, the export is read back a window at a time (AsmField_verify), the field is
 * hashed in the order of its arrays, and the contacts are found in tiles.
 *
 * WHY TILES FIND THE SAME CONTACTS.  Whether two faces are in contact, and how much, is a function of the two faces and of the original boundaries of
 * their own material components (asm_contacts_material.inc).  Charts share no vertices, so a component lies in one chart, and the answer depends on the
 * two charts alone.  A pair can only touch where the two charts' boxes meet; it belongs to the one tile that holds the lower corner of that meeting box.
 * The tiles part the plane (half open), a tile walks every chart whose box reaches it, and hits of pairs that belong elsewhere are dropped there, so
 * each pair is reported once.  The report is sorted by chart and face: it does not depend on the tiles or the number of workers.
 * The walk's budget is the whole field's, for a tile and for the sum of the tiles.  contact_leaf_pairs counts the tiles' trees, not one tree: the only
 * number in stage7_audit.json that differs from the whole walk's.
 * VESUVIUS_AUDIT_TILE=<faces a tile holds, about; 1500000 is a good size>: the tiles; unset or 0 = the whole field at once, as before (the default until
 * both ways have been compared on whole layouts). */
#define ASM_AUDIT_TILE_FACES 0                       /* off */
#define ASM_AUDIT_WINDOW_FACES ((size_t)4000000)     /* faces measured at a time: 48 bytes each */
typedef struct AalBox { double lo[2], hi[2]; } AalBox;
typedef struct AalTile { double lo[2], hi[2]; size_t first, n; } AalTile;                /* its charts: list[first .. first+n) */
typedef struct AalTiles { AalTile *tile; int32_t *list; size_t n, cap, n_list, cap_list, widest; } AalTiles;
typedef struct AalHit { int32_t a, b; size_t fa, fb; double area; } AalHit;             /* two charts and the face in each */
typedef struct AalKey { double x; size_t faces; int32_t id; } AalKey;
typedef struct AalVisit {
    const AalBox *box; const AalTile *tile; const int32_t *chart, *face_chart; const size_t *first;
    AalHit *hit; size_t n, cap; int failed;
} AalVisit;
typedef struct AalFace { double lo, hi, det, area, precision; int valid; } AalFace;

static size_t aal_test_tile = SIZE_MAX;                                                  /* the selftest's own setting */
static size_t aal_tile_faces(void)
{
    if (aal_test_tile != SIZE_MAX) return aal_test_tile;
    const char *s = getenv("VESUVIUS_AUDIT_TILE"); if (!s || !*s) return ASM_AUDIT_TILE_FACES;
    char *end = NULL; double v = strtod(s,&end); return end && !*end && v >= 0 && v < 1e12 ? (size_t)v : ASM_AUDIT_TILE_FACES;
}

/* a chart's faces as the field holds them, its vertices numbered from base: a mirrored chart's corners turned round */
static void aal_corners(const AsmChart *ch, int32_t base, int32_t *out)
{
    for (size_t t = 0; t < ch->nf; t++) for (int k = 0; k < 3; k++) {
        int source = (ch->flags & ASM_CHART_MIRROR) && k ? 3-k : k;
        out[3*t+(size_t)k] = base+ch->faces[3*t+(size_t)source];
    }
}

/* ---- faces: the same measures as on the whole field, a window of charts at a time ---- */
static int aal_measure(const AsmField *f, size_t c, AalFace *out)
{
    const AsmChart *ch = f->run->charts+c; int32_t *lf = malloc(3*ch->nf*sizeof *lf); AsmMetricFace *lm = malloc(ch->nf*sizeof *lm); int bad = !lf || !lm;
    if (!bad) {
        aal_corners(ch,0,lf);
        AsmChart view = {0}; view.nv = ch->nv; view.nf = ch->nf; view.xyz = ch->xyz; view.faces = lf; bad = AsmMetric_prepare(&view,lm) != 0;
    }
    if (!bad) {
        AsmField local = {0}; local.nv = ch->nv; local.nf = ch->nf; local.uv = f->uv+2*f->vertex_offset[c]; local.faces = lf; local.metric = lm;
        for (size_t t = 0; t < ch->nf; t++) {
            double j[4]; AalFace *r = out+t; AsmField_face(&local,t,local.uv,j,&r->lo,&r->hi,&r->det); r->area = lm[t].area;
            r->valid = UvGuard_positive(local.uv,lf+3*t) && r->det > 0 && r->lo > 0 && isfinite(r->lo) && isfinite(r->hi);
            r->precision = r->valid ? AsmMetric_placement_roundoff(lm+t,aa_face_magnitude(&local,t)) : 0;
        }
    }
    free(lf); free(lm); return bad ? -1 : 0;
}

/* the charts [c0, *c1) whose faces fit a window (at least one placed chart), measured into *face (grown as needed): the face of chart c starts at
 * f->face_offset[c] - *base; *count of them.  0, or -1. */
static int aal_window(const AsmField *f, int workers, size_t c0, size_t *c1, size_t *base, size_t *count, AalFace **face, size_t *cap)
{
    const AsmRun *run = f->run; size_t c = c0, nf = 0; *base = *count = 0;
    for (; c < run->n_charts; c++) {
        if (f->vertex_offset[c] == SIZE_MAX) continue;
        if (nf && nf+run->charts[c].nf > ASM_AUDIT_WINDOW_FACES) break;
        if (!nf) *base = f->face_offset[c];
        nf += run->charts[c].nf;
    }
    *c1 = c; *count = nf; if (!nf) return 0;
    if (nf > *cap) { free(*face); *cap = nf; *face = malloc(nf*sizeof **face); if (!*face) { *cap = 0; return -1; } }
    AalFace *out = *face; int failed = 0, i = 0, team = workers > 1 ? workers : 1; size_t from = *base; int charts = (int)(c-c0);
#pragma omp parallel for schedule(dynamic,16) num_threads(team) reduction(|:failed) if(team > 1)
    for (i = 0; i < charts; i++) { size_t k = c0+(size_t)i; if (f->vertex_offset[k] != SIZE_MAX && aal_measure(f,k,out+(f->face_offset[k]-from))) failed = 1; }
    return failed ? -1 : 0;
}

/* ---- contacts ---- */
static int aal_key_order(const void *one, const void *two)
{
    const AalKey *a = one, *b = two; if (a->x != b->x) return a->x < b->x ? -1 : 1;
    return (a->id > b->id)-(a->id < b->id);
}
static int aal_hit_order(const void *one, const void *two)
{
    const AalHit *a = one, *b = two;
    if (a->a != b->a) return a->a < b->a ? -1 : 1; if (a->fa != b->fa) return a->fa < b->fa ? -1 : 1;
    if (a->b != b->b) return a->b < b->b ? -1 : 1; return (a->fb > b->fb)-(a->fb < b->fb);
}

static int aal_emit(AalTiles *T, const int32_t *ids, size_t n, const double lo[2], const double hi[2])
{
    if (T->n == T->cap) { size_t cap = T->cap ? 2*T->cap : 64; AalTile *t = realloc(T->tile,cap*sizeof *t); if (!t) return -1; T->tile = t; T->cap = cap; }
    if (n > T->cap_list-T->n_list) {
        size_t cap = 2*T->cap_list+n; int32_t *l = realloc(T->list,cap*sizeof *l); if (!l) return -1; T->list = l; T->cap_list = cap;
    }
    AalTile *t = T->tile+T->n++; t->first = T->n_list; t->n = n; if (n > T->widest) T->widest = n;
    for (int d = 0; d < 2; d++) { t->lo[d] = lo[d]; t->hi[d] = hi[d]; }
    memcpy(T->list+T->n_list,ids,n*sizeof *ids); T->n_list += n; return 0;
}

/* Part the charts that reach the tile [lo, hi) at the middle face, across the longer side of their centres (then the other side), until a tile holds few
 * enough faces or its charts lie too much over each other to be parted. */
static int aal_part(const AsmRun *run, const AalBox *box, const int32_t *ids, size_t n, const double lo[2], const double hi[2], size_t most, int depth, AalTiles *T)
{
    size_t faces = 0; for (size_t i = 0; i < n; i++) faces += run->charts[ids[i]].nf;
    if (!n) return 0;
    if (faces <= most || n < 2 || depth > 80) return aal_emit(T,ids,n,lo,hi);
    double c0[2] = {DBL_MAX,DBL_MAX}, c1[2] = {-DBL_MAX,-DBL_MAX};
    for (size_t i = 0; i < n; i++) for (int d = 0; d < 2; d++) { double x = .5*(box[ids[i]].lo[d]+box[ids[i]].hi[d]); c0[d] = fmin(c0[d],x); c1[d] = fmax(c1[d],x); }
    int axis = c1[1]-c0[1] > c1[0]-c0[0], rc = 1;
    AalKey *key = malloc(n*sizeof *key); int32_t *part = malloc(n*sizeof *part); if (!key || !part) { free(key); free(part); return -1; }
    for (int go = 0; go < 2 && rc == 1; go++, axis = !axis) {
        for (size_t i = 0; i < n; i++) { key[i].x = .5*(box[ids[i]].lo[axis]+box[ids[i]].hi[axis]); key[i].faces = run->charts[ids[i]].nf; key[i].id = ids[i]; }
        qsort(key,n,sizeof *key,aal_key_order);
        size_t half = 0, k = 0; while (k+1 < n && half+key[k].faces < faces/2) half += key[k++].faces;
        double x = key[k].x; size_t side[2] = {0,0};
        for (size_t i = 0; i < n; i++) { const AalBox *b = box+ids[i]; if (b->lo[axis] < x) side[0] += run->charts[ids[i]].nf; if (b->hi[axis] >= x) side[1] += run->charts[ids[i]].nf; }
        if (!(x > lo[axis] && x < hi[axis]) || side[0] > faces-faces/8 || side[1] > faces-faces/8) continue;       /* this cut parts too little */
        rc = 0;
        for (int s = 0; s < 2 && !rc; s++) {
            size_t m = 0; double l[2] = {lo[0],lo[1]}, h[2] = {hi[0],hi[1]}; if (s) l[axis] = x; else h[axis] = x;
            for (size_t i = 0; i < n; i++) { const AalBox *b = box+ids[i]; if (s ? b->hi[axis] >= x : b->lo[axis] < x) part[m++] = ids[i]; }
            rc = aal_part(run,box,part,m,l,h,most,depth+1,T);
        }
    }
    free(key); free(part); return rc == 1 ? aal_emit(T,ids,n,lo,hi) : rc;
}

static void aal_visit(void *context, size_t a, size_t b, double area)
{
    AalVisit *v = context; int32_t la = v->face_chart[a], lb = v->face_chart[b], ca = v->chart[la], cb = v->chart[lb];
    for (int d = 0; d < 2; d++) { double p = fmax(v->box[ca].lo[d],v->box[cb].lo[d]); if (!(p >= v->tile->lo[d] && p < v->tile->hi[d])) return; }   /* another tile's pair */
    if (v->n == v->cap) { size_t cap = v->cap ? 2*v->cap : 64; AalHit *h = realloc(v->hit,cap*sizeof *h); if (!h) { v->failed = 1; return; } v->hit = h; v->cap = cap; }
    AalHit h; h.a = ca; h.b = cb; h.fa = a-v->first[la]; h.fb = b-v->first[lb]; h.area = area;
    if (cb < ca || (ca == cb && h.fb < h.fa)) { h.a = cb; h.b = ca; size_t t = h.fa; h.fa = h.fb; h.fb = t; }
    v->hit[v->n++] = h;
}

/* One tile: its charts alone in a tree of their own.  0, -2 over the budget, -1 failed; *cs its walk; sample: its first unmeasured pairs as chart, face,
 * chart, face (at most 8 pairs, *n_sample of them). */
static int aal_tile(const AsmField *f, const int32_t *material, const int32_t *ids, size_t budget, AalVisit *v, AsmContactStats *cs, size_t sample[32], size_t *n_sample)
{
    const AsmRun *run = f->run; volatile int rc = -1; Arena_T arena = Arena_new_sized((size_t)1 << 20); size_t n = v->tile->n; *n_sample = 0;
    TRY
        size_t nv = 0, nf = 0; for (size_t i = 0; i < n; i++) { nv += run->charts[ids[i]].nv; nf += run->charts[ids[i]].nf; }
        double *uv = ARENA_ALLOC(arena,2*nv*sizeof *uv); int32_t *faces = ARENA_ALLOC(arena,3*nf*sizeof *faces), *fc = ARENA_ALLOC(arena,nf*sizeof *fc);
        int32_t *own = material ? ARENA_ALLOC(arena,nv*sizeof *own) : NULL; size_t *first = ARENA_ALLOC(arena,n*sizeof *first); nv = nf = 0;
        for (size_t i = 0; i < n; i++) {
            const AsmChart *ch = run->charts+ids[i]; size_t at = f->vertex_offset[ids[i]]; first[i] = nf;
            memcpy(uv+2*nv,f->uv+2*at,2*ch->nv*sizeof *uv); aal_corners(ch,(int32_t)nv,faces+3*nf);
            for (size_t t = 0; t < ch->nf; t++) fc[nf+t] = (int32_t)i;
            for (size_t k = 0; own && k < ch->nv; k++) own[nv+k] = (int32_t)((size_t)material[at+k]-at+nv);          /* cuts join vertices of one chart */
            nv += ch->nv; nf += ch->nf;
        }
        AsmContacts *q = AsmContacts_new_source(arena,nv,faces,nf,uv,AsmContacts_material_tolerance(),1,own);
        if (q && !(ASM_CONTACT_EMBEDDED_PRUNING && AsmContacts_set_charts(q,fc,n))) {
            v->chart = ids; v->face_chart = fc; v->first = first; AsmContacts_leaf_pair_budget(q,budget);
            rc = AsmContacts_measure(q,uv,NULL,aal_visit,v,cs);
            if (!rc && cs->unmeasured) {
                size_t ab[16], m = AsmContacts_unmeasured_sample(q,ab,8);
                for (size_t i = 0; i < 2*m; i++) { sample[2*i] = (size_t)ids[fc[ab[i]]]; sample[2*i+1] = ab[i]-first[fc[ab[i]]]; }
                *n_sample = m;
            }
        }
    EXCEPT(Arena_Failed)
        rc = -1;
    END_TRY;
    Arena_dispose(&arena); return v->failed ? -1 : rc;
}

/* leaves of a tree over nf faces (asm_contacts.c halves until at most 16 are left) and the walk budget such a tree gets */
static size_t aal_leaves(size_t nf) { return nf <= 16 ? 1 : aal_leaves(nf/2)+aal_leaves(nf-nf/2); }
static size_t aal_budget(size_t nf)
{
    size_t size = nf, times = 1; while (size > 32 && size%2 == 0) { size /= 2; times *= 2; }          /* equal halves are counted once */
    size_t per = (size_t)ASM_CONTACT_MAX_LEAF_PAIRS_PER_LEAF*times*aal_leaves(size); return per < ASM_CONTACT_MAX_LEAF_PAIRS ? per : ASM_CONTACT_MAX_LEAF_PAIRS;
}

/* Every material contact of the placed charts: *hits sorted, *n of them (malloc; the caller frees), and the walk's totals.  0; -2: over the budget (no
 * count is an answer then); -1: failed. */
static int aal_contacts(AsmField *f, int workers, size_t most, AalHit **hits, size_t *n, AsmContactStats *total, size_t sample[32], size_t *n_sample, size_t *n_tiles)
{
    const AsmRun *run = f->run; int rc = -1, failed = 0, over = 0, team = workers > 1 ? workers : 1; *hits = NULL; *n = *n_sample = *n_tiles = 0; memset(total,0,sizeof *total);
    size_t budget = aal_budget(f->nf), placed = 0; int32_t *material = NULL; AalTiles T = {0}; AalVisit *part = NULL; AsmContactStats *cs = NULL; size_t (*some)[33] = NULL;
    AalBox *box = malloc((run->n_charts ? run->n_charts : 1)*sizeof *box); int32_t *ids = malloc((run->n_charts ? run->n_charts : 1)*sizeof *ids);
    if (!box || !ids || AsmField_contact_material(f,&material)) goto done;
    for (size_t c = 0; c < run->n_charts; c++) {
        size_t at = f->vertex_offset[c]; if (at == SIZE_MAX) continue;
        AalBox *b = box+c; for (int d = 0; d < 2; d++) { b->lo[d] = DBL_MAX; b->hi[d] = -DBL_MAX; }
        for (size_t v = 0; v < run->charts[c].nv; v++) for (int d = 0; d < 2; d++) { double x = f->uv[2*(at+v)+(size_t)d]; b->lo[d] = fmin(b->lo[d],x); b->hi[d] = fmax(b->hi[d],x); }
        ids[placed++] = (int32_t)c;
    }
    const double lo[2] = {-HUGE_VAL,-HUGE_VAL}, hi[2] = {HUGE_VAL,HUGE_VAL};
    if (aal_part(run,box,ids,placed,lo,hi,most ? most : 1,0,&T) || T.n > INT32_MAX) goto done;
    size_t nt = T.n ? T.n : 1; part = calloc(nt,sizeof *part); cs = calloc(nt,sizeof *cs); some = calloc(nt,sizeof *some); if (!part || !cs || !some) goto done;
    int i = 0, count = (int)T.n;
#pragma omp parallel for schedule(dynamic,1) num_threads(team) reduction(|:failed,over) if(team > 1)
    for (i = 0; i < count; i++) {
        AalVisit *v = part+i; v->box = box; v->tile = T.tile+i;
        int r = aal_tile(f,material,T.list+v->tile->first,budget,v,cs+i,some[i],some[i]+32); if (r == -2) over = 1; else if (r) failed = 1;
    }
    size_t m = 0; for (size_t k = 0; k < T.n; k++) { m += part[k].n; total->leaf_pairs += cs[k].leaf_pairs; total->unmeasured += cs[k].unmeasured; }
    *n_tiles = T.n; if (failed) goto done;
    if (over || total->leaf_pairs > budget) { rc = -2; goto done; }
    AalHit *all = malloc((m ? m : 1)*sizeof *all); if (!all) goto done;
    for (size_t k = 0, at = 0; k < T.n; k++) {
        if (part[k].n) memcpy(all+at,part[k].hit,part[k].n*sizeof *all); at += part[k].n;
        for (size_t j = 0; j < some[k][32] && *n_sample < 8; j++) memcpy(sample+4*(*n_sample)++,some[k]+4*j,4*sizeof *sample);
    }
    qsort(all,m,sizeof *all,aal_hit_order); *hits = all; *n = m; total->pairs = m; for (size_t k = 0; k < m; k++) total->area += all[k].area;
    total->complete = !total->unmeasured; rc = 0;
done:
    for (size_t k = 0; part && k < T.n; k++) free(part[k].hit);
    free(part); free(cs); free(some); free(T.tile); free(T.list); free(box); free(ids); return rc;
}

/* The contacts in tiles, written like the whole walk's (sorted by chart and face; a pair names its lower chart first).  *cs the walk's totals, sample its
 * first unmeasured pairs.  0, -2 over the budget, -1 failed; *io 0 when the ledger could not be written. */
static int aal_walk(AsmField *f, int workers, size_t most, FILE *log, AsmAuditStats *st, AsmContactStats *cs, size_t sample[32], size_t *n_sample, int *io)
{
    AalHit *hit = NULL; size_t n = 0, tiles = 0; int rc = aal_contacts(f,workers,most,&hit,&n,cs,sample,n_sample,&tiles);
    for (size_t k = 0; !rc && k < n; k++) {
        if (hit[k].a == hit[k].b) st->self_overlapping_pairs++;
        if (fprintf(log,"%d,%zu,%d,%zu,%.17g\n",hit[k].a,hit[k].fa,hit[k].b,hit[k].fb,hit[k].area) < 0) *io = 0;
    }
    free(hit); fprintf(stderr,"[assemble audit] contacts in %zu tiles of about %zu faces (VESUVIUS_AUDIT_TILE)\n",tiles,most); return rc;
}

/* the hash of the whole field's arrays (dimensions, source, placed coordinates, faces, their charts), without the arrays */
static int aal_field_digest(const AsmField *f, char out[65])
{
    const AsmRun *run = f->run; VesSha256 hash; VesSha256_init(&hash); uint64_t dimensions[2] = {(uint64_t)f->nv,(uint64_t)f->nf}; VesSha256_update(&hash,dimensions,sizeof dimensions);
    size_t widest = 1; for (size_t c = 0; c < run->n_charts; c++) if (f->vertex_offset[c] != SIZE_MAX && run->charts[c].nf > widest) widest = run->charts[c].nf;
    int32_t *row = malloc(3*widest*sizeof *row); if (!row) return -1;
    for (size_t c = 0; c < run->n_charts; c++) if (f->vertex_offset[c] != SIZE_MAX) VesSha256_update(&hash,run->charts[c].xyz,3*run->charts[c].nv*sizeof(float));
    if (f->nv) VesSha256_update(&hash,f->uv,2*f->nv*sizeof(double));
    for (size_t c = 0; c < run->n_charts; c++) if (f->vertex_offset[c] != SIZE_MAX) { aal_corners(run->charts+c,(int32_t)f->vertex_offset[c],row); VesSha256_update(&hash,row,3*run->charts[c].nf*sizeof *row); }
    for (size_t c = 0; c < run->n_charts; c++) if (f->vertex_offset[c] != SIZE_MAX) { size_t nf = run->charts[c].nf; for (size_t t = 0; t < nf; t++) row[t] = (int32_t)c; VesSha256_update(&hash,row,nf*sizeof *row); }
    free(row); VesSha256_hex(&hash,out); return 0;
}

/* ---- control ---- */
typedef struct AalSeen { const AsmField *f; AalHit *hit; size_t n, cap; } AalSeen;
static void aal_seen(void *context, size_t a, size_t b, double area)
{
    AalSeen *s = context; if (s->n == s->cap) return;
    AalHit h; h.a = s->f->face_chart[a]; h.b = s->f->face_chart[b]; h.fa = a-s->f->face_offset[h.a]; h.fb = b-s->f->face_offset[h.b]; h.area = area;
    if (h.b < h.a || (h.a == h.b && h.fb < h.fa)) { int32_t c = h.a; h.a = h.b; h.b = c; size_t t = h.fa; h.fa = h.fb; h.fb = t; }
    s->hit[s->n++] = h;
}
static double aal_noise(uint32_t *s) { *s = *s*1664525u+1013904223u; return (double)(*s >> 8)/16777216.0; }

enum { AAL_CHARTS = 80, AAL_SIDE = 11 };
/* eighty grid charts strewn over a field, turned, some mirrored, many over each other, one folded over itself, one left out; all from one cube's mesh */
static AsmChart *aal_strew(Arena_T arena, AsmRun *run)
{
    enum { CHARTS = AAL_CHARTS, SIDE = AAL_SIDE }; AsmChart *ch = ARENA_CALLOC(arena,CHARTS,sizeof *ch); uint32_t seed = 20261225u; run->arena = arena; run->charts = ch; run->n_charts = CHARTS;
    for (int c = 0; c < CHARTS; c++) {
        size_t nv = SIDE*SIDE, nf = 2*(SIDE-1)*(SIDE-1); float *x = ARENA_ALLOC(arena,3*nv*sizeof *x), *own = ARENA_ALLOC(arena,2*nv*sizeof *own); int32_t *t = ARENA_ALLOC(arena,3*nf*sizeof *t), *vid = ARENA_ALLOC(arena,nv*sizeof *vid);
        double *u = ARENA_ALLOC(arena,2*nv*sizeof *u), turn = 6.283185307179586*aal_noise(&seed), co = cos(turn), si = sin(turn), px = 260*aal_noise(&seed), py = 150*aal_noise(&seed); int mirror = c%3 == 1;
        for (int i = 0; i < SIDE; i++) for (int j = 0; j < SIDE; j++) {
            size_t v = (size_t)(i*SIDE+j); double a = 2.*i, b = 2.*j; x[3*v] = (float)a; x[3*v+1] = (float)b; x[3*v+2] = (float)c; vid[v] = (int32_t)((size_t)c*nv+v); own[2*v] = (float)a; own[2*v+1] = (float)b;
            if (c == 7 && i > SIDE/2) a = 2.*(SIDE-1-i)+.7;                                                       /* folded back over itself */
            if (mirror) b = -b; u[2*v] = px+co*a-si*b; u[2*v+1] = py+si*a+co*b;
        }
        size_t n = 0; for (int i = 0; i+1 < SIDE; i++) for (int j = 0; j+1 < SIDE; j++) { int32_t p = (int32_t)(i*SIDE+j), q[6] = {p,p+SIDE,p+1,p+1,p+SIDE,p+SIDE+1}; for (int k = 0; k < 6; k++) t[n++] = q[k]; }
        ch[c].id = c; ch[c].parent = -1; ch[c].nv = nv; ch[c].nf = nf; ch[c].xyz = x; ch[c].faces = t; ch[c].vid = vid; ch[c].uv = own; ch[c].placed_uv = u; ch[c].placed = 1; ch[c].placement_state = ASM_PLACE_ROOT;
        if (mirror) ch[c].flags |= ASM_CHART_MIRROR;
    }
    ch[31].placement_state = ASM_PLACE_NONE; return ch;
}

/* The tiles must report the whole walk's contacts (pairs exactly, areas to round-off) at every size of tile and with one worker or four, the windows the
 * whole field's measures bit for bit, and the streamed hash the whole field's. */
static int aal_selftest(void)
{
    int fails = 0; Arena_T arena = Arena_new(); AsmRun run = {0}; AsmChart *ch = aal_strew(arena,&run); size_t seen_pairs = 0;
    AsmField *whole = AsmField_new(arena,&run), *lean = AsmField_new_pack(arena,&run); if (!whole || !lean || !whole->nf) { fprintf(stderr,"  lean audit control: the fields could not be built: FAIL\n"); Arena_dispose(&arena); return 1; }
    AalSeen seen = {0}; seen.f = whole; seen.cap = 400000; seen.hit = malloc(seen.cap*sizeof *seen.hit); AsmContactStats a, b;
    if (!seen.hit || AsmContacts_measure(whole->contacts,whole->uv,NULL,aal_seen,&seen,&a) || a.unmeasured || seen.n != a.pairs || seen.n == seen.cap || !seen.n) fails++;
    else {
        qsort(seen.hit,seen.n,sizeof *seen.hit,aal_hit_order); seen_pairs = seen.n; int self = 0; for (size_t k = 0; k < seen.n; k++) self |= seen.hit[k].a == seen.hit[k].b; if (!self) fails++;   /* the folded chart is seen */
        if (aal_budget(whole->nf) != AsmContacts_budget(whole->contacts)) fails++;
        const size_t most[] = {150,700,3000,100000}; for (int m = 0; m < 4; m++) for (int team = 1; team <= 4; team += 3) {
            AalHit *hit = NULL; size_t n = 0, sample[32], ns = 0, tiles = 0; int rc = aal_contacts(lean,team,most[m],&hit,&n,&b,sample,&ns,&tiles), bad = rc || n != seen.n || b.pairs != n || (m < 2 && tiles < 8) || (m == 3 && tiles != 1);
            for (size_t k = 0; !bad && k < n; k++) bad = aal_hit_order(hit+k,seen.hit+k) || fabs(hit[k].area-seen.hit[k].area) > 1e-9*(1+seen.hit[k].area);
            if (bad) { fprintf(stderr,"  lean audit control: tiles of %zu faces, %d worker(s): rc %d, %zu pairs in %zu tiles, the whole walk %zu\n",most[m],team,rc,n,tiles,seen.n); fails++; }
            free(hit);
        }
    }
    AalFace *face = NULL; size_t cap = 0, checked = 0;
    for (size_t c0 = 0, c1 = 0, base = 0, count = 0; c0 < run.n_charts; c0 = c1) {
        if (aal_window(lean,2,c0,&c1,&base,&count,&face,&cap)) { fails++; break; }
        for (size_t c = c0; c < c1; c++) if (whole->vertex_offset[c] != SIZE_MAX) for (size_t t = 0; t < ch[c].nf; t++) {
            double j[4], lo, hi, det; size_t g = whole->face_offset[c]+t; AsmField_face(whole,g,whole->uv,j,&lo,&hi,&det); const AalFace *r = face+(lean->face_offset[c]-base)+t;
            if (memcmp(&lo,&r->lo,sizeof lo) || memcmp(&hi,&r->hi,sizeof hi) || memcmp(&det,&r->det,sizeof det) || memcmp(&whole->metric[g].area,&r->area,sizeof r->area)) { fails++; c = c1; break; }
            checked++;
        }
    }
    if (checked != whole->nf) fails++;
    VesSha256 hash; VesSha256_init(&hash); uint64_t dimensions[2] = {(uint64_t)whole->nv,(uint64_t)whole->nf}; char one[65] = "", two[65] = ""; VesSha256_update(&hash,dimensions,sizeof dimensions);
    VesSha256_update(&hash,whole->xyz,3*whole->nv*sizeof(float)); VesSha256_update(&hash,whole->uv,2*whole->nv*sizeof(double)); VesSha256_update(&hash,whole->faces,3*whole->nf*sizeof(int32_t));
    VesSha256_update(&hash,whole->face_chart,whole->nf*sizeof(int32_t)); VesSha256_hex(&hash,one); if (aal_field_digest(lean,two) || strcmp(one,two)) fails++;
    free(face); free(seen.hit); Arena_dispose(&arena);
    fprintf(stderr,"  lean audit (2026-12-25): %zu contacts of 79 strewn charts found alike in tiles of 150, 700, 3000 and all faces with one worker and four, %zu faces measured bit for bit, the field's hash alike: %s (%d failures)\n",
            seen_pairs,checked,fails ? "FAIL" : "ok",fails);
    return fails;
}
