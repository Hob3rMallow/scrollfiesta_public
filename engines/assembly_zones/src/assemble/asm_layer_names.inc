

















#include <errno.h>

typedef struct AlaName { int32_t at[6]; } AlaName;               /* z, y, x, and the vertex ids, ascending */
typedef struct AlaNameRow { AlaName name; int32_t number, group; } AlaNameRow;
typedef struct AlaNamesStats { size_t rows, named, missing, joins, against, apart, turned; int turn; } AlaNamesStats;   /* joins asked; more likely wrong than right (as in AlaPlace); between two groups; other numbers than the join asks for */

static int ala_name_order(const void *x, const void *y)          /* names, and rows by their names */
{
    const int32_t *a = ((const AlaName *)x)->at, *b = ((const AlaName *)y)->at; for (int k = 0; k < 6; k++) if (a[k] != b[k]) return a[k] < b[k] ? -1 : 1;
    return 0;
}

/* 0, or -1 for a chart without a face or without its mesh's vertex ids */
static int ala_name(const AsmRun *run, const AsmChart *ch, AlaName *out)
{
    if (!ch->nf || !ch->vid || ch->cube < 0 || (size_t)ch->cube >= run->n_cubes) return -1;
    const MeshPileEntry *p = run->pile+ch->cube; AlaName best = {{p->oz, p->oy, p->ox, INT32_MAX, INT32_MAX, INT32_MAX}};
    for (size_t t = 0; t < ch->nf; t++) {
        int32_t v[3]; for (int k = 0; k < 3; k++) v[k] = ch->vid[ch->faces[3*t+(size_t)k]];
        for (int k = 0; k < 2; k++) for (int j = 0; j < 2-k; j++) if (v[j] > v[j+1]) { int32_t w = v[j]; v[j] = v[j+1]; v[j+1] = w; }
        AlaName now = best; memcpy(now.at+3, v, sizeof v); if (ala_name_order(&now, &best) < 0) best = now;
    }
    *out = best; return 0;
}

/* the joins of allowed[] between charts of mask[] hold group[c] together: the lowest chart of it; -1 outside mask[] */
static void ala_names_groups(const AsmRun *run, const uint8_t *mask, const uint8_t *allowed, int32_t *group)
{
    size_t nc = run->n_charts; for (size_t c = 0; c < nc; c++) group[c] = mask[c] ? (int32_t)c : -1;
    for (size_t i = 0; i < run->n_rels; i++) {
        const AsmRelation *r = run->rels+i; if (!allowed[i] || ala_class(run, r, mask) < 0) continue;
        int32_t end[2] = {r->a, r->b}; for (int e = 0; e < 2; e++) while (group[end[e]] != end[e]) end[e] = group[end[e]] = group[group[end[e]]];
        if (end[0] != end[1]) group[end[0] < end[1] ? end[1] : end[0]] = end[0] < end[1] ? end[0] : end[1];
    }
    for (size_t c = 0; c < nc; c++) if (mask[c]) { int32_t g = (int32_t)c; while (group[g] != g) g = group[g]; group[c] = g; }   /* a parent is lower than its child: already settled */
}

/* 0 when written.  *nameless: charts of mask[] without a name (not in the file). */
static int ala_names_write(Arena_T arena, const char *dir, const AsmRun *run, const uint8_t *mask, const uint8_t *allowed, const int32_t *number, size_t *nameless)
{
    Arena_Mark mark = Arena_save(arena); int32_t *group = ARENA_ALLOC(arena, (run->n_charts+1)*sizeof *group); ala_names_groups(run, mask, allowed, group); *nameless = 0;
    char path[2048]; snprintf(path, sizeof path, "%s/layer_place_names.csv", dir); FILE *fp = fopen(path, "wb"); if (!fp) { Arena_restore(arena, mark); return -1; }
    int io = fputs("z,y,x,v0,v1,v2,number,group\n", fp) >= 0;
    for (size_t c = 0; c < run->n_charts; c++) if (mask[c]) {
        AlaName n; if (ala_name(run, run->charts+c, &n)) { ++*nameless; continue; }
        io &= fprintf(fp, "%d,%d,%d,%d,%d,%d,%d,%d\n", (int)n.at[0], (int)n.at[1], (int)n.at[2], (int)n.at[3], (int)n.at[4], (int)n.at[5], (int)number[c], (int)group[c]) >= 0;
    }
    if (fclose(fp)) io = 0;
    Arena_restore(arena, mark); return io ? 0 : -1;
}

/* the rows of such a file, ordered by name.  0; -1: no such file, no memory, a row that is not eight whole numbers, or two rows with one name.  free() the rows. */
static int ala_names_load(const char *path, AlaNameRow **rows, size_t *count)
{
    *rows = NULL; *count = 0; FILE *fp = fopen(path, "rb"); if (!fp) return -1;
    size_t room = 0, n = 0; int bad = 0; char line[256]; AlaNameRow *r = NULL;
    while (!bad && fgets(line, sizeof line, fp)) {
        if (!n && line[0] == 'z') continue;                      /* the heading */
        char *s = line; int32_t v[8]; size_t k = 0;
        for (; k < 8; k++) { char *end = s; errno = 0; long long x = strtoll(s, &end, 10); if (end == s || errno || x < INT32_MIN || x > INT32_MAX || (k < 7 && *end != ',')) break; v[k] = (int32_t)x; s = end+(k < 7); }
        while (*s == '\r' || *s == '\n') s++;
        if (k < 8 || *s) { bad = 1; break; }
        if (n == room) { room = room ? 2*room : 4096; AlaNameRow *more = realloc(r, room*sizeof *r); if (!more) { bad = 1; break; } r = more; }
        memcpy(r[n].name.at, v, 6*sizeof *v); r[n].number = v[6]; r[n++].group = v[7];
    }
    bad |= ferror(fp) != 0; fclose(fp);
    if (!bad && n) { qsort(r, n, sizeof *r, ala_name_order); for (size_t k = 1; k < n; k++) bad |= !ala_name_order(r+k-1, r+k); }
    if (bad || !n) { free(r); return -1; }
    *rows = r; *count = n; return 0;
}

/* The same decision as ala_place_cuts from the table: number[] of every chart of mask[], and in allowed[] (which holds the candidates on entry) only the joins within one
 * group whose two patches have the numbers the join asks for.  The numbers count from each patch's mean angle, so both boxes need one axis.  Which way they climb along the
 * sheet is read from the joins themselves: those across the cut of the angle agree with one of the two.  0, or -1 as ala_names_load */
static int ala_names_read(Arena_T arena, const char *path, const AsmRun *run, const uint8_t *mask, const AlaAxis *ax, int workers, uint8_t *allowed, int32_t *number, AlaNamesStats *st)
{
    AlaNameRow *row; memset(st, 0, sizeof *st); st->turn = 1; if (ala_names_load(path, &row, &st->rows)) return -1;
    Arena_Mark mark = Arena_save(arena); size_t nc = run->n_charts, votes[2] = {0, 0}; int32_t *group = ARENA_ALLOC(arena, (nc+1)*sizeof *group);
    for (size_t c = 0; c < nc; c++) {
        AlaName n; group[c] = -1; number[c] = 0; if (!mask[c]) continue;
        const AlaNameRow *hit = ala_name(run, run->charts+c, &n) ? NULL : bsearch(&n, row, st->rows, sizeof *row, ala_name_order);
        if (hit) { st->named++; number[c] = hit->number; group[c] = hit->group; } else st->missing++;
    }
    for (size_t i = 0; i < run->n_rels; i++) if (allowed[i] && ala_class(run, run->rels+i, mask) >= 0 && ala_given_at(run, run->rels+i) < 0) { allowed[i] = 0; st->against++; }
    AlaPlaceAsk q; ala_place_gather(arena, run, mask, ax, workers, allowed, &q); st->joins = q.links;
    for (size_t k = 0; k < q.links; k++) {
        const AsmRelation *r = run->rels+q.link[k]; int32_t w = q.turns[k], got = number[r->b]-number[r->a];
        if (w && group[r->a] >= 0 && group[r->a] == group[r->b]) { votes[0] += got == -w; votes[1] += got == w; }
    }
    if (votes[1] > votes[0]) st->turn = -1;
    for (size_t k = 0; k < q.links; k++) {
        const AsmRelation *r = run->rels+q.link[k]; int32_t want = st->turn < 0 ? q.turns[k] : -q.turns[k];
        if (group[r->a] < 0 || group[r->a] != group[r->b]) { allowed[q.link[k]] = 0; st->apart++; }
        else if (number[r->b]-number[r->a] != want) { allowed[q.link[k]] = 0; st->turned++; }
    }
    Arena_restore(arena, mark); free(row); return 0;
}

/* ---- the questions of several boxes, solved together ---- */
#define ALA_ASK_MAGIC "vesask04"   /* 03 (2026-12-26): the head holds the stack, VESUVIUS_LAYER_SECOND and VESUVIUS_LAYER_OUTWARD; 04 (2026-12-26): VESUVIUS_LAYER_ZONES, where each patch lies, what a pair is to the zones */
#define ALA_ASK_FILES 64
typedef struct AlaAskHead { char magic[8]; int64_t patches, joins, relations; double least, attach, stack, second, second_half, outward, outward_pairs, zone, zone_turns, zone_height, zone_lean; int64_t second_rounds, zone_rounds; } AlaAskHead;   /* then the names, the areas, the angles and heights, a, b, turns, step, nigh, up, dn; joins come first */
typedef struct AlaAsk { AlaAskHead h; AlaName *name; double *area, *turn, *height; int32_t *a, *b, *turns; int8_t *step; uint8_t *nigh; double *up, *dn; } AlaAsk;

static void ala_ask_room(Arena_T arena, AlaAsk *q)
{
    size_t n = (size_t)q->h.patches+1, m = (size_t)q->h.relations+1; q->name = ARENA_ALLOC(arena, n*sizeof *q->name); q->area = ARENA_ALLOC(arena, n*sizeof *q->area); q->turn = ARENA_CALLOC(arena, n, sizeof *q->turn); q->height = ARENA_CALLOC(arena, n, sizeof *q->height);
    q->a = ARENA_ALLOC(arena, m*sizeof *q->a); q->b = ARENA_ALLOC(arena, m*sizeof *q->b); q->turns = ARENA_ALLOC(arena, m*sizeof *q->turns); q->step = ARENA_ALLOC(arena, m); q->nigh = ARENA_CALLOC(arena, m, 1);
    q->up = ARENA_ALLOC(arena, m*sizeof *q->up); q->dn = ARENA_ALLOC(arena, m*sizeof *q->dn);
}

/* the sum a box solves, with its patches by name; s holds the joins first.  *nameless: patches without a name; what is asked of them is left out.  0 when written. */
static int ala_ask_write(const char *path, const AsmRun *run, const uint8_t *mask, const AlaPlaceSum *s, size_t links, const AlaPlace *st, size_t *nameless)
{
    Arena_T arena = Arena_new(); size_t nc = run->n_charts, n = 0, m = 0; int32_t *at = ARENA_ALLOC(arena, (nc+1)*sizeof *at); *nameless = 0;
    AlaAsk q; memset(&q, 0, sizeof q); memcpy(q.h.magic, ALA_ASK_MAGIC, sizeof q.h.magic); q.h.patches = (int64_t)nc; q.h.relations = (int64_t)s->m; q.h.least = st->least; q.h.attach = st->attach;
    q.h.stack = st->stack; q.h.second = st->second; q.h.second_half = st->second_half; q.h.second_rounds = st->second_rounds; q.h.outward = ala_outward.u; q.h.outward_pairs = ala_outward.w;
    if (st->zone > 0) { q.h.zone = st->zone; q.h.zone_turns = st->zone_turns; q.h.zone_height = st->zone_height; q.h.zone_lean = st->zone_lean; q.h.zone_rounds = st->zone_rounds; }
    ala_ask_room(arena, &q);
    for (size_t c = 0; c < nc; c++) { at[c] = -1; if (!mask[c]) continue; if (ala_name(run, run->charts+c, q.name+n)) { ++*nameless; continue; } q.area[n] = run->charts[c].area3d; if (s->turn && s->height) { q.turn[n] = s->turn[c]; q.height[n] = s->height[c]; } at[c] = (int32_t)n++; }
    for (size_t e = 0; e < s->m; e++) {
        int32_t a = at[s->a[e]], b = at[s->b[e]]; if (a < 0 || b < 0) continue;
        q.a[m] = a; q.b[m] = b; q.turns[m] = s->turns[e]; q.step[m] = s->step[e]; q.nigh[m] = s->nigh[e]; q.up[m] = s->up[e]; q.dn[m++] = s->dn[e]; q.h.joins += e < links;
    }
    q.h.patches = (int64_t)n; q.h.relations = (int64_t)m; FILE *fp = fopen(path, "wb");
    int ok = fp && fwrite(&q.h, sizeof q.h, 1, fp) == 1 && fwrite(q.name, sizeof *q.name, n, fp) == n && fwrite(q.area, sizeof *q.area, n, fp) == n && fwrite(q.turn, sizeof *q.turn, n, fp) == n && fwrite(q.height, sizeof *q.height, n, fp) == n && fwrite(q.a, sizeof *q.a, m, fp) == m &&
             fwrite(q.b, sizeof *q.b, m, fp) == m && fwrite(q.turns, sizeof *q.turns, m, fp) == m && fwrite(q.step, 1, m, fp) == m && fwrite(q.nigh, 1, m, fp) == m && fwrite(q.up, sizeof *q.up, m, fp) == m && fwrite(q.dn, sizeof *q.dn, m, fp) == m;
    if (fp && fclose(fp)) ok = 0;
    Arena_dispose(&arena); return ok ? 0 : -1;
}

/* 0, or -1: not such a file, cut short or longer than it says, or a relation between patches it does not hold */
static int ala_ask_read(Arena_T arena, const char *path, AlaAsk *q)
{
    memset(q, 0, sizeof *q); FILE *fp = fopen(path, "rb"); if (!fp) return -1;
    const int64_t most = INT32_MAX/2; char beyond; int ok = fread(&q->h, sizeof q->h, 1, fp) == 1 && !memcmp(q->h.magic, ALA_ASK_MAGIC, sizeof q->h.magic) && q->h.patches >= 0 && q->h.patches < most &&
        q->h.relations >= 0 && q->h.relations < most && q->h.joins >= 0 && q->h.joins <= q->h.relations && q->h.least >= 0 && q->h.attach >= 0 &&
        q->h.stack > 0 && q->h.second >= 0 && (!(q->h.second > 0) || (q->h.second_half > 0 && q->h.second_rounds >= 1 && q->h.second_rounds <= ALA_SECOND_MOST)) &&
        q->h.zone >= 0 && (!(q->h.zone > 0) || (q->h.zone_turns > 0 && q->h.zone_height > 0 && q->h.zone_lean >= 0 && q->h.zone_rounds >= 1 && q->h.zone_rounds <= ALA_ZONE_MOST));
    if (ok) {   /* the size first: a broken head must not ask for memory */
        uint64_t bytes = 0; ok = !ala_file_bytes(path, &bytes) && bytes == sizeof q->h+(uint64_t)q->h.patches*(sizeof *q->name+3*sizeof *q->area)+(uint64_t)q->h.relations*(3*sizeof *q->a+2+2*sizeof *q->up);
    }
    if (ok) {
        size_t n = (size_t)q->h.patches, m = (size_t)q->h.relations; ala_ask_room(arena, q);
        ok = fread(q->name, sizeof *q->name, n, fp) == n && fread(q->area, sizeof *q->area, n, fp) == n && fread(q->turn, sizeof *q->turn, n, fp) == n && fread(q->height, sizeof *q->height, n, fp) == n && fread(q->a, sizeof *q->a, m, fp) == m && fread(q->b, sizeof *q->b, m, fp) == m &&
             fread(q->turns, sizeof *q->turns, m, fp) == m && fread(q->step, 1, m, fp) == m && fread(q->nigh, 1, m, fp) == m && fread(q->up, sizeof *q->up, m, fp) == m && fread(q->dn, sizeof *q->dn, m, fp) == m && fread(&beyond, 1, 1, fp) == 0;
        for (size_t c = 0; ok && c < n; c++) ok = isfinite(q->turn[c]) && isfinite(q->height[c]);
        for (size_t e = 0; ok && e < m; e++) ok = q->a[e] >= 0 && q->b[e] >= 0 && q->a[e] < q->h.patches && q->b[e] < q->h.patches && q->a[e] != q->b[e] && q->up[e] >= 0 && q->dn[e] >= 0;
    }
    fclose(fp); return ok ? 0 : -1;
}

typedef struct AlaAskRow { AlaName name; int32_t file, at; } AlaAskRow;
static int ala_ask_row_order(const void *x, const void *y)
{ const AlaAskRow *a = x, *b = y; int o = ala_name_order(&a->name, &b->name); return o ? o : a->file < b->file ? -1 : a->file > b->file; }

/* All files as one sum.  A patch is one of the whole by its name and gets its place there by the order of the names, whatever the order of the files; its area, angle and height
 * are the first file's.  A relation whose two patches an earlier file holds was asked there (*again of them).  0, or -1 when one file names a patch twice. */
static int ala_ask_merge(Arena_T arena, const AlaAsk *ask, int files, AlaName **name, double **area, size_t *n, AlaPlaceSum *s, size_t *joins, size_t *again)
{
    size_t rows = 0, most = 0, at = 0; for (int f = 0; f < files; f++) { rows += (size_t)ask[f].h.patches; most += (size_t)ask[f].h.relations; }
    *name = ARENA_ALLOC(arena, (rows+1)*sizeof **name); *area = ARENA_ALLOC(arena, (rows+1)*sizeof **area); ala_place_sum_make(arena, most, s); double *turn = ARENA_ALLOC(arena, (rows+1)*sizeof *turn), *height = ARENA_ALLOC(arena, (rows+1)*sizeof *height); *n = *joins = *again = 0;
    uint64_t *held = ARENA_ALLOC(arena, (rows+1)*sizeof *held); int32_t *is[ALA_ASK_FILES]; AlaAskRow *row = ARENA_ALLOC(arena, (rows+1)*sizeof *row);
    for (int f = 0; f < files; f++) { is[f] = ARENA_ALLOC(arena, ((size_t)ask[f].h.patches+1)*sizeof *is[f]); for (int64_t k = 0; k < ask[f].h.patches; k++) { row[at].name = ask[f].name[k]; row[at].file = f; row[at++].at = (int32_t)k; } }
    if (rows) qsort(row, rows, sizeof *row, ala_ask_row_order);
    for (size_t k = 0; k < rows; k++) {
        const AlaAskRow *r = row+k; uint64_t bit = (uint64_t)1 << r->file;
        if (!k || ala_name_order(&r->name, &r[-1].name)) { (*name)[*n] = r->name; (*area)[*n] = ask[r->file].area[r->at]; turn[*n] = ask[r->file].turn[r->at]; height[*n] = ask[r->file].height[r->at]; held[(*n)++] = 0; }
        else if (held[*n-1] & bit) return -1;
        held[*n-1] |= bit; is[r->file][r->at] = (int32_t)(*n-1);
    }
    for (int pairs = 0; pairs < 2; pairs++) for (int f = 0; f < files; f++) {
        const AlaAsk *q = ask+f; uint64_t before = ((uint64_t)1 << f)-1;
        for (size_t e = pairs ? (size_t)q->h.joins : 0; e < (size_t)(pairs ? q->h.relations : q->h.joins); e++) {
            int32_t a = is[f][q->a[e]], b = is[f][q->b[e]]; if (held[a] & held[b] & before) { ++*again; continue; }
            size_t m = s->m++; s->a[m] = a; s->b[m] = b; s->turns[m] = q->turns[e]; s->step[m] = q->step[e]; s->nigh[m] = q->nigh[e]; s->up[m] = q->up[e]; s->dn[m] = q->dn[e]; *joins += !pairs;
        }
    }
    if (files > 0 && ask->h.zone > 0) { s->turn = turn; s->height = height; }
    return 0;
}

/* `sheet_assemble --layer-number TABLE.csv ASK.bin...`.  0 when the table is written. */
int AsmRepair_layer_number_case(const char *out, int files, const char *const *path)
{
    double started = ves_clock_sec(); if (files < 1 || files > ALA_ASK_FILES) { fprintf(stderr, "[layer number] between 1 and %d files\n", ALA_ASK_FILES); return -1; }
    Arena_T arena = Arena_new(); AlaAsk *ask = ARENA_CALLOC(arena, (size_t)files, sizeof *ask); int rc = 0; AlaPlace st; memset(&st, 0, sizeof st);
    for (int f = 0; f < files && !rc; f++) {
        if (ala_ask_read(arena, path[f], ask+f)) { fprintf(stderr, "[layer number] %s is no file of questions, or a broken one\n", path[f]); rc = -1; }
        else if (ask[f].h.least < ask->h.least || ask[f].h.least > ask->h.least || ask[f].h.attach < ask->h.attach || ask[f].h.attach > ask->h.attach || memcmp(&ask[f].h.stack, &ask->h.stack, 9*sizeof ask->h.stack) || ask[f].h.second_rounds != ask->h.second_rounds || ask[f].h.zone_rounds != ask->h.zone_rounds) {
            fprintf(stderr, "[layer number] %s was asked with other settings of VESUVIUS_LAYER_PLACE, VESUVIUS_LAYER_SECOND, VESUVIUS_LAYER_OUTWARD or VESUVIUS_LAYER_ZONES than the first file\n", path[f]); rc = -1; }
        else fprintf(stderr, "[layer number] %s: %lld patches, %lld joins, %lld pairs\n", path[f], (long long)ask[f].h.patches, (long long)ask[f].h.joins, (long long)(ask[f].h.relations-ask[f].h.joins));
    }
    AlaName *name = NULL; double *area = NULL; size_t n = 0, joins = 0, again = 0, opened = 0, weak = 0; AlaPlaceSum s; memset(&s, 0, sizeof s);
    if (!rc && ala_ask_merge(arena, ask, files, &name, &area, &n, &s, &joins, &again)) { fprintf(stderr, "[layer number] a file names one patch twice\n"); rc = -1; }
    if (!rc) {
        st.least = ask->h.least; st.attach = ask->h.attach; st.stack = ask->h.stack; st.second = ask->h.second; st.second_half = ask->h.second_half; st.second_rounds = (int)ask->h.second_rounds; st.zone = ask->h.zone; st.zone_turns = ask->h.zone_turns; st.zone_height = ask->h.zone_height; st.zone_lean = ask->h.zone_lean; st.zone_rounds = (int)ask->h.zone_rounds; int32_t *number = ARENA_CALLOC(arena, n+1, sizeof *number), *group = ARENA_ALLOC(arena, (n+1)*sizeof *group); uint8_t *keep = ARENA_CALLOC(arena, joins+1, 1);
        if (n && ala_place_decide(arena, n, &s, joins, area, &st, number, keep)) { fprintf(stderr, "[layer number] the solver failed\n"); rc = -1; }
        for (int k = 0; !rc && k < st.zone_done; k++) ala_zone_tell("[layer number]", &st, k);
        for (int k = 0; !rc && k < st.second_done; k++) ala_second_tell("[layer number]", &st, k);
        for (size_t c = 0; c < n; c++) group[c] = (int32_t)c;
        for (size_t e = 0; e < joins; e++) {
            opened += !keep[e]; weak += keep[e] == 2; if (keep[e] != 1) continue;
            int32_t end[2] = {s.a[e], s.b[e]}; for (int k = 0; k < 2; k++) while (group[end[k]] != end[k]) end[k] = group[end[k]] = group[group[end[k]]];
            if (end[0] != end[1]) group[end[0] < end[1] ? end[1] : end[0]] = end[0] < end[1] ? end[0] : end[1];
        }
        for (size_t c = 0; c < n; c++) group[c] = group[group[c]];                                     /* a parent is lower than its child: already settled */
        FILE *fp = rc ? NULL : fopen(out, "wb"); int io = fp && fputs("z,y,x,v0,v1,v2,number,group\n", fp) >= 0;
        for (size_t c = 0; c < n && io; c++) io = fprintf(fp, "%d,%d,%d,%d,%d,%d,%d,%d\n", (int)name[c].at[0], (int)name[c].at[1], (int)name[c].at[2], (int)name[c].at[3], (int)name[c].at[4], (int)name[c].at[5], (int)number[c], (int)group[c]) >= 0;
        if (fp && fclose(fp)) io = 0;
        if (!rc && !io) { fprintf(stderr, "[layer number] %s could not be written\n", out); rc = -1; }
        if (!rc) fprintf(stderr, "[layer number] %d boxes with %zu patches: %zu joins and %zu pairs (%zu more were asked by two boxes); %zu joins opened by number and %zu weak ties, %d small groups tied on again, %zu pairs still too close; cost %.1f, the other way round %.1f; %.1f s\n",
            files, n, joins, s.m-joins, again, opened, weak, (int)st.attached, st.short_of, (double)st.cost[st.turn < 0]/ALA_PLACE_UNITS, (double)st.cost[st.turn > 0]/ALA_PLACE_UNITS, ves_clock_sec()-started);
    }
    Arena_dispose(&arena); return rc;
}
