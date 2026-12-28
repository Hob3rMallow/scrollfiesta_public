/* asm_audit_lean_test.inc -- (2026-12-25, vesuvius-c-a0) one layout audited both ways, whole and in tiles, export and read-back included: every ledger must be
 * the same file, the contacts the same rows, the report the same but for the count of the trees' walks. */

static char *aal_file(const char *dir, const char *name, size_t *n)
{
    char path[2048]; snprintf(path,sizeof path,"%s/%s",dir,name); FILE *f = fopen(path,"rb"); *n = 0; if (!f) return NULL;
    size_t cap = 1 << 16; char *s = malloc(cap+1);
    while (s) {
        size_t got = fread(s+*n,1,cap-*n,f); *n += got; if (*n < cap) break;
        cap *= 2; char *t = realloc(s,cap+1); if (!t) { free(s); s = NULL; } else s = t;
    }
    fclose(f); if (s) s[*n] = 0; return s;
}

/* the rows of a contact ledger, the lower chart first, sorted */
static AalHit *aal_rows(const char *text, size_t *n)
{
    size_t rows = 0; for (const char *p = text; *p; p++) rows += *p == '\n';
    AalHit *h = malloc((rows+1)*sizeof *h); *n = 0; const char *p = strchr(text,'\n');
    while (h && p && p[1]) {
        AalHit q; if (sscanf(p+1,"%d,%zu,%d,%zu,%lf",&q.a,&q.fa,&q.b,&q.fb,&q.area) != 5) break;
        if (q.b < q.a || (q.a == q.b && q.fb < q.fa)) { int32_t c = q.a; q.a = q.b; q.b = c; size_t t = q.fa; q.fa = q.fb; q.fb = t; }
        h[(*n)++] = q; p = strchr(p+1,'\n');
    }
    if (h) qsort(h,*n,sizeof *h,aal_hit_order);
    return h;
}

/* the report's lines but the two that may differ (a count of tree walks; a sum of areas in another order, to round-off) */
static int aal_report_alike(const char *a, const char *b)
{
    while (*a && *b) {
        const char *ea = strchr(a,'\n'), *eb = strchr(b,'\n'); if (!ea || !eb) break;
        size_t na = (size_t)(ea-a), nb = (size_t)(eb-b); int same = na == nb && !memcmp(a,b,na);
        if (!same) {
            double x = 0, y = 0; const char *area = "  \"overlap_area_sum\":", *walk = "  \"contact_leaf_pairs\":"; size_t k = strlen(area), l = strlen(walk);
            if (!strncmp(a,area,k) && !strncmp(b,area,k) && sscanf(a+k,"%lf",&x) == 1 && sscanf(b+k,"%lf",&y) == 1 && fabs(x-y) <= 1e-9*(1+fabs(x))) same = 1;
            if (!strncmp(a,walk,l) && !strncmp(b,walk,l)) same = 1;
            if (!same) { fprintf(stderr,"  lean audit: %.*s against %.*s\n",(int)na,a,(int)nb,b); return 0; }
        }
        a = ea+1; b = eb+1;
    }
    return !*a && !*b;
}

static int aal_alike_selftest(void)
{
    static const char *ledger[] = {"stage7_metric_faces.csv","stage7_charts.csv","stage7_seams.csv","stage7_tears.csv","stage7_trims.csv","stage7_border.csv"};
    int fails = 0; char root[1024], dir[3][1100], path[1200]; if (ves_selftest_dir(root,sizeof root,"asm_audit_lean")) return 1;
    for (int k = 0; k < 3; k++) { snprintf(dir[k],sizeof dir[k],"%s/%s",root,k == 0 ? "whole" : k == 1 ? "lean" : "lean4"); if (ves_mkdir(dir[k])) fails++; }
    Arena_T arena = Arena_new(); AsmRun run = {0}; AsmChart *ch = aal_strew(arena,&run); size_t nv = ch->nv, nf = ch->nf, all = (size_t)AAL_CHARTS; MeshPileEntry pile; memset(&pile,0,sizeof pile);
    float *xyz = ARENA_ALLOC(arena,3*nv*all*sizeof *xyz); int32_t *faces = ARENA_ALLOC(arena,3*nf*all*sizeof *faces);
    for (size_t c = 0; c < all; c++) { memcpy(xyz+3*nv*c,ch[c].xyz,3*nv*sizeof *xyz); for (size_t k = 0; k < 3*nf; k++) faces[3*nf*c+k] = ch[c].faces[k]+(int32_t)(c*nv); }
    snprintf(path,sizeof path,"%s/source.vmesh",root); snprintf(pile.path,sizeof pile.path,"%s",path); run.pile = &pile; run.n_cubes = 1;
    if (MeshBin_write(path,xyz,nv*all,faces,nf*all,NULL)) fails++;
    AsmAuditStats st[3];
    for (int k = 0; k < 3; k++) { aal_test_tile = k == 0 ? 0 : k == 1 ? 700 : 3000; if (AsmAudit_checkpoint_team(&run,dir[k],st+k,k == 2 ? 4 : 0) || !st[k].complete) fails++; }
    aal_test_tile = SIZE_MAX; size_t rows = 0;
    for (int k = 1; k < 3 && !fails; k++) {
        for (size_t i = 0; i < sizeof ledger/sizeof *ledger; i++) {
            size_t na = 0, nb = 0; char *a = aal_file(dir[0],ledger[i],&na), *b = aal_file(dir[k],ledger[i],&nb);
            if (!a || !b || na != nb || memcmp(a,b,na)) { fprintf(stderr,"  lean audit: %s differs\n",ledger[i]); fails++; }
            free(a); free(b);
        }
        size_t na = 0, nb = 0, ra = 0, rb = 0; char *a = aal_file(dir[0],"stage7_contacts.csv",&na), *b = aal_file(dir[k],"stage7_contacts.csv",&nb);
        AalHit *ha = a ? aal_rows(a,&ra) : NULL, *hb = b ? aal_rows(b,&rb) : NULL; int bad = !ha || !hb || !ra || ra != rb;
        for (size_t i = 0; !bad && i < ra; i++) bad = aal_hit_order(ha+i,hb+i) || fabs(ha[i].area-hb[i].area) > 1e-9*(1+ha[i].area);
        if (bad) { fprintf(stderr,"  lean audit: %zu contacts whole, %zu in tiles, or not the same ones\n",ra,rb); fails++; }
        rows = ra; free(a); free(b); free(ha); free(hb);
        a = aal_file(dir[0],"stage7_audit.json",&na); b = aal_file(dir[k],"stage7_audit.json",&nb); if (!a || !b || !aal_report_alike(a,b)) fails++;
        free(a); free(b);
    }
    /* a coordinate, a corner and a label changed in the saved export must each be seen by the read-back in windows */
    static const char *wrong[] = {"stage6_repaired.vmesh","stage6_repaired.vmesh","stage6_repaired.vmesh","stage6_repaired_source_vertex.i32"};
    for (int k = 0; k < 4 && !fails; k++) {
        MeshBinHeader h; snprintf(path,sizeof path,"%s/stage6_repaired.vmesh",dir[1]); if (MeshBin_header(path,&h)) { fails++; break; }
        uint64_t at = k == 0 ? h.vertices_offset+12*(uint64_t)(nv*40)+4 : k == 1 ? h.uv_offset+16*(uint64_t)(nv*70) : k == 2 ? h.faces_offset+12*(uint64_t)(nf*(all-2)) : 4*(uint64_t)(nv*5);
        snprintf(path,sizeof path,"%s/%s",dir[1],wrong[k]); FILE *f = fopen(path,"r+b"); unsigned char byte = 0; AsmAuditStats s; aal_test_tile = 700;
        if (!f || fseek(f,(long)at,SEEK_SET) || fread(&byte,1,1,f) != 1) fails++;
        byte ^= 1; if (f && (fseek(f,(long)at,SEEK_SET) || fwrite(&byte,1,1,f) != 1)) fails++;
        if (f && fclose(f)) fails++;
        if (!AsmAudit_existing(&run,dir[1],&s)) { fprintf(stderr,"  lean audit: a changed byte in %s went unseen\n",wrong[k]); fails++; }
        f = fopen(path,"r+b"); byte ^= 1; if (!f || fseek(f,(long)at,SEEK_SET) || fwrite(&byte,1,1,f) != 1) fails++;
        if (f && fclose(f)) fails++;
        if (AsmAudit_existing(&run,dir[1],&s)) fails++;                                                             /* put back: passes again */
        aal_test_tile = SIZE_MAX;
    }
    Arena_dispose(&arena); if (!fails) ves_selftest_clean(root);
    fprintf(stderr,"  lean audit (2026-12-25): one layout audited whole and in tiles, one worker and four: every ledger alike, %zu contacts, changed exports seen: %s (%d failures)\n",rows,fails ? "FAIL" : "ok",fails);
    return fails;
}
