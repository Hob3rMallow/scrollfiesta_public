/* asm_layer_names_test.inc -- (2026-12-25, vesuvius-c-a0) the unit tests of asm_layer_names.inc.
 *
 * The scroll of the tests: one spiral sheet of patches 0..11, 40 degrees each, 1 1/3 turns, its end 9..11 measured over its beginning 0..2; a wrong join from patch 0 to
 * patch 9 above it, which leads out of the numbers but not out of the piece; and patches 12-13, which hang on patch 5 by a weak join only, a weak tie.  Patch 40 is one
 * that no table knows, joined to patch 0. */
enum { ALA_NAMES_JOINS = 15, ALA_NAMES_MOST = 41 };
static const int ala_names_end[ALA_NAMES_JOINS][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 8}, {8, 9}, {9, 10}, {10, 11}, {0, 9}, {12, 13}, {5, 12}, {0, 40}};
typedef struct AlaNamesBox { AlaPlaceTest q; MeshPileEntry pile[2]; int who[ALA_NAMES_MOST], from[ALA_NAMES_JOINS], n, joins; uint8_t leaf[ALA_NAMES_MOST], use[ALA_NAMES_JOINS]; int32_t number[ALA_NAMES_MOST]; } AlaNamesBox;

/* A box that holds patches who[0..n): patch p lies in cube p%2 and has mesh vertex p.  It has the joins and pairs of the scroll that lie wholly in it.  `other`: every patch
 * drawn upside down and every join from its other end. */
static void ala_names_box(Arena_T arena, AlaNamesBox *b, const int *who, int n, int way, int other)
{
    double rad[ALA_NAMES_MOST], deg[ALA_NAMES_MOST]; uint8_t flip[ALA_NAMES_MOST]; int in[ALA_NAMES_MOST], pairs = 0; memset(b, 0, sizeof *b); b->n = n;
    for (int p = 0; p < ALA_NAMES_MOST; p++) in[p] = -1;
    for (int c = 0; c < n; c++) {
        int p = b->who[c] = who[c]; in[p] = c; b->leaf[c] = 1; rad[c] = p < 12 ? 100+12*p*40/360. : p < 14 ? 107 : 100; deg[c] = way*(p < 12 ? 170+40*p : p < 14 ? 170+40*(p-7) : 165); flip[c] = (uint8_t)((p%3 == 1) != other);
    }
    for (int i = 0; i < ALA_NAMES_JOINS; i++) if (in[ala_names_end[i][0]] >= 0 && in[ala_names_end[i][1]] >= 0) b->from[b->joins++] = i;
    for (int p = 0; p < 3; p++) pairs += in[p] >= 0 && in[p+9] >= 0;
    ala_place_make(arena, &b->q, n, b->joins, pairs, rad, deg, flip); b->pile[1].oz = 128; b->q.t.run.pile = b->pile; b->q.t.run.n_cubes = 2; memset(b->use, 1, sizeof b->use);
    for (int c = 0; c < n; c++) { AsmChart *C = b->q.t.ch+c; C->cube = who[c]%2; C->vid = ARENA_ALLOC(arena, sizeof *C->vid); C->vid[0] = who[c]; }
    for (int j = 0; j < b->joins; j++) { const int *e = ala_names_end[b->from[j]]; ala_regroup_join(b->q.t.rel+j, in[e[other]], in[e[!other]], b->from[j] == 13 ? ASM_REL_WEAK : 0, 6, 100); }
    for (int p = 0, k = 0; p < 3; p++) if (in[p] >= 0 && in[p+9] >= 0) { ala_place_over(&b->q, k, in[p], in[p+9], 12, 1, flip); k++; }
}

/* the box decides from the table at `path`: 0 when it keeps the scroll's joins, that is all but the wrong one, the weak tie and that of patch 40 */
static int ala_names_same(Arena_T arena, AlaNamesBox *b, const char *path, int turn, int missing)
{
    AlaNamesStats ns; memset(b->use, 1, sizeof b->use); int bad = 0;
    if (ala_names_read(arena, path, &b->q.t.run, b->leaf, &b->q.ax, 1, b->use, b->number, &ns) || ns.turn != turn || (int)ns.missing != missing || (int)ns.named != b->n-missing) return 1;
    for (int j = 0; j < b->joins; j++) bad |= b->use[j] != (b->from[j] != 11 && b->from[j] != 13 && b->from[j] != 14);
    return bad;
}

static int ala_selftest_names(void)
{
    Arena_T arena = Arena_new(); int one = 0, two = 0, three = 0, four = 0;
    {   /* the name: the lowest of the sorted triples, whatever the order of the faces and of their corners */
        MeshPileEntry pile[2]; AsmRun run; memset(&run, 0, sizeof run); memset(pile, 0, sizeof pile); pile[1].oz = 128; pile[1].oy = -256; pile[1].ox = 384; run.pile = pile; run.n_cubes = 2;
        AsmChart ch; memset(&ch, 0, sizeof ch); int32_t vid[4] = {9, 4, 7, 2}, face[2][9] = {{0, 1, 2, 3, 2, 0, 1, 3, 2}, {2, 1, 3, 1, 2, 0, 0, 3, 2}}; ch.vid = vid; ch.nv = 4; ch.nf = 3; ch.cube = 1;
        static const int32_t want[6] = {128, -256, 384, 2, 4, 7}; AlaName n;
        for (int k = 0; k < 2; k++) { ch.faces = face[k]; if (ala_name(&run, &ch, &n) || memcmp(n.at, want, sizeof want)) one++; }
        ch.nf = 0; one += !ala_name(&run, &ch, &n); ch.nf = 3; ch.vid = NULL; one += !ala_name(&run, &ch, &n); ch.vid = vid; ch.cube = 2; one += !ala_name(&run, &ch, &n); ch.cube = -1; one += !ala_name(&run, &ch, &n);
    }
    char folder[1024], path[1100], ask[4][1100]; if (ves_selftest_dir(folder, sizeof folder, "layer_names")) { Arena_dispose(&arena); fprintf(stderr, "  layer assembly numbers from a table (PLACE_TABLE): no scratch: FAIL\n"); return 1; }
    snprintf(path, sizeof path, "%s/layer_place_names.csv", folder); for (int k = 0; k < 4; k++) snprintf(ask[k], sizeof ask[k], "%s/ask%d.bin", folder, k);
    {   /* files that are refused, and one with other line ends */
        static const char *const text[9] = {"z,y,x,v0,v1,v2,number,group\r\n0,0,0,1,2,3,-4,5\r\n-128,0,0,1,2,3,6,5", "", "z,y,x,v0,v1,v2,number,group\n", "0,0,0,1,2,3,4\n", "0,0,0,1,2,3,4,5,6\n",
                                            "0,0,0,1,2,3,4.5,5\n", "0,0,0,1,2,3,4,5000000000\n", "0,0,0,1,2,3,4,5\n0,0,0,1,2,3,6,7\n", "0,0,0,1,2,3,4,5\nx\n"};
        for (int k = 8; k >= 0; k--) {
            FILE *fp = fopen(path, "wb"); if (!fp || fputs(text[k], fp) < 0) two++;
            if (fp) fclose(fp);
            AlaNameRow *r = NULL; size_t n = 7; int bad = ala_names_load(path, &r, &n);
            if (k ? !bad || r || n : bad || n != 2 || r[0].name.at[0] != -128 || r[0].number != 6 || r[1].number != -4 || r[1].group != 5) two++;
            free(r);
        }
        remove(path); AlaNameRow *r = NULL; size_t n = 7; two += !ala_names_load(path, &r, &n) || r || n;
    }
    static const double price[ALA_ODDS] = {6, 5, 5, 4, 4, 4, 1, 0, 0, 0};
    static const int all[14] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}, others[14] = {13, 12, 11, 10, 9, 8, 7, 6, 5, 3, 2, 1, 0, 40}, part[3][8] = {{6, 5, 4, 3, 2, 1, 0}, {4, 5, 6, 7, 8, 9, 12, 13}, {9, 10, 11, 0}}, size[3] = {7, 8, 4};
    for (int mode = 0; mode < 4; mode++) {   /* 2 and 3: with VESUVIUS_LAYER_ZONES, whose places travel in the files */
        const int way = mode%2 ? 1 : -1; const char *zones = mode > 1 ? ".1,3,500,50" : NULL;
        AlaNamesBox box; ala_names_box(arena, &box, all, 14, way, 0); AsmRun *run = &box.q.t.run; AlaPlace st; memset(&st, 0, sizeof st); st.stack = 1; st.least = 5.5; st.ask = ask[3]; if (ala_zone_read(zones, &st)) three |= 1; int32_t solved[14]; size_t nameless = 9;
        /* the box solves and writes its names; read back they give the very same joins and numbers */
        if (ala_place_cuts(arena, run, box.leaf, &box.q.ax, price, 1, box.use, solved, &st) || st.opened != 1 || st.weak != 1 || st.nameless) three |= 1;
        for (int j = 0; j < box.joins; j++) if (box.use[j] != (j != 11 && j != 13)) three |= 1;
        if (ala_names_write(arena, folder, run, box.leaf, box.use, solved, &nameless) || nameless) three |= 2;
        if (ala_names_same(arena, &box, path, st.turn, 0) || memcmp(box.number, solved, sizeof solved)) three |= 4;
        /* another box: the patches in another order and drawn from the other side, without patch 4 and with one the table does not name */
        AlaNamesBox b; ala_names_box(arena, &b, others, 14, way, 1); if (b.joins != 13 || ala_names_same(arena, &b, path, st.turn, 1)) three |= 8;
        for (int c = 0; c < 13; c++) if (b.number[c] != solved[others[c]]) three |= 8;
        /* what was no candidate stays none, and patches out of play are not in the file */
        AlaNamesStats ns; memset(box.use, 1, sizeof box.use); box.use[2] = 0; if (ala_names_read(arena, path, run, box.leaf, &box.q.ax, 1, box.use, box.number, &ns) || box.use[2] || ns.joins != 13 || ns.apart != 1 || ns.turned != 1) three |= 16;
        ala_names_same(arena, &box, path, st.turn, 0); box.leaf[13] = 0; if (ala_names_write(arena, folder, run, box.leaf, box.use, solved, &nameless) || nameless) three |= 32;
        AlaNameRow *r = NULL; size_t rows = 0; if (ala_names_load(path, &r, &rows) || rows != 13) three |= 32;
        for (size_t k = 0; k < rows; k++) if (r[k].group != (r[k].name.at[3] < 12 ? 0 : 12) || r[k].number != solved[r[k].name.at[3]] || r[k].name.at[0] != (r[k].name.at[3]%2 ? 128 : 0)) three |= 32;
        free(r); box.q.t.ch[3].nf = 0; box.leaf[13] = 1; if (ala_names_write(arena, folder, run, box.leaf, box.use, solved, &nameless) || nameless != 1) three |= 64;
        box.q.t.ch[3].nf = 1;
        /* the scroll in three boxes that share patches.  The third sees the wrong join with one pair against it and keeps it; the questions of all three solved together, in
         * whatever order the boxes come, decide as the whole does, and each box reads its part */
        for (int k = 0; k < 3; k++) {
            AlaNamesBox p; ala_names_box(arena, &p, part[k], size[k], way, k == 1); AlaPlace own; memset(&own, 0, sizeof own); own.stack = 1; own.least = 5.5; own.ask = ask[k]; ala_zone_read(zones, &own);
            if (ala_place_cuts(arena, &p.q.t.run, p.leaf, &p.q.ax, price, 1, p.use, p.number, &own) || own.opened || own.weak != (k == 1)) four |= 1;
        }
        for (int o = 0; o < 4; o++) {   /* three orders of the boxes, and the whole alone */
            const char *list[3]; for (int k = 0; k < 3; k++) list[k] = ask[o < 3 ? (k+o)%3 : 3];
            if (AsmRepair_layer_number_case(path, o < 3 ? 3 : 1, (const char *const *)list)) { four |= 2; continue; }
            if (ala_names_load(path, &r, &rows) || rows != 14) { four |= 4; continue; }
            int32_t base = 0, first[2] = {-1, -1}; for (size_t k = 0; k < rows; k++) if (r[k].name.at[3] == 0) base = r[k].number-solved[0];
            for (size_t k = 0; k < rows; k++) {
                int32_t p = r[k].name.at[3]; int side = p > 11; if (first[side] < 0) first[side] = r[k].group;
                if (r[k].group != first[side] || (!side && r[k].number-solved[p] != base)) four |= 8;
            }
            if (first[0] == first[1]) four |= 8;
            free(r); if (ala_names_same(arena, &box, path, st.turn, 0) || ala_names_same(arena, &b, path, st.turn, 1)) four |= 16;
            for (int k = 0; k < 3; k++) { AlaNamesBox p; ala_names_box(arena, &p, part[k], size[k], way, k == 2); if (ala_names_same(arena, &p, path, k == 1 ? 1 : st.turn, 0)) four |= 32; }   /* the second box has no join across the cut of the angle */
        }
    }
    {   /* files of questions that are refused: none, cut short, one byte too long, a relation out of range, one with other settings, a patch named twice */
        AlaAsk q; const char *list[2] = {ask[0], ask[1]}; if (ala_ask_read(arena, ask[0], &q) || q.h.patches != size[0] || q.h.joins != 6 || q.h.relations != 6) four |= 64;
        FILE *fp = fopen(ask[0], "rb"); static char bytes[4096]; size_t n = fp ? fread(bytes, 1, sizeof bytes, fp) : 0; if (fp) fclose(fp);
        size_t names = sizeof(AlaAskHead), ends = names+(size_t)q.h.patches*(sizeof(AlaName)+3*sizeof(double));
        if (!(q.h.zone > 0) || !(q.height[0] > 0)) four |= 64;
        for (int k = 0; k < 9; k++) {
            static char now[4097]; memcpy(now, bytes, n); size_t len = n; int32_t far_off = size[0]; double other = 7;
            if (k == 0) len = 0;
            if (k == 1) len = n-1;
            if (k == 2) { now[n] = 0; len = n+1; }
            if (k == 3) memcpy(now+ends, &far_off, sizeof far_off);
            if (k == 4) memcpy(now+offsetof(AlaAskHead, least), &other, sizeof other);
            if (k == 5) memcpy(now+names, now+names+sizeof(AlaName), sizeof(AlaName));
            if (k == 6) memcpy(now+offsetof(AlaAskHead, stack), &other, sizeof other);
            if (k == 7) memcpy(now+offsetof(AlaAskHead, zone), &other, sizeof other);
            if (k == 8) { other = NAN; memcpy(now+names+(size_t)q.h.patches*(sizeof(AlaName)+sizeof(double)), &other, sizeof other); }
            fp = fopen(ask[0], "wb"); if (!fp || fwrite(now, 1, len, fp) != len) four |= 128;
            if (fp) fclose(fp);
            if (!AsmRepair_layer_number_case(path, 2, (const char *const *)list)) four |= 256;
        }
        remove(ask[0]); if (!AsmRepair_layer_number_case(path, 2, (const char *const *)list) || !AsmRepair_layer_number_case(path, 0, (const char *const *)list) || !AsmRepair_layer_number_case(path, ALA_ASK_FILES+1, (const char *const *)list)) four |= 512;
    }
    int fails = !!one+!!two+!!three+!!four; if (!fails) ves_selftest_clean(folder);
    fprintf(stderr, "  layer assembly numbers and groups from a table (PLACE_TABLE), off by default: names %s, files %s, one box twice and another box %s, three boxes solved together %s", one ? "FAIL" : "ok", two ? "FAIL" : "ok", three ? "FAIL" : "ok", four ? "FAIL" : "ok");
    if (three || four) fprintf(stderr, " (steps %d, %d)", three, four);
    fputs("\n", stderr); Arena_dispose(&arena); return fails;
}
