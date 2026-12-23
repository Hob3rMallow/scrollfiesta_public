/* Exact bucket-chain and material-query controls. No unit-test files. */
static int apg_hash_compare_probe(size_t n, size_t queries, int growing, FILE *report)
{
    ApgHash dense, sparse; memset(&dense, 0, sizeof dense); memset(&sparse, 0, sizeof sparse);
    size_t expect = growing ? 16 : n; int failures = 0;
    if (apg_hash_init_mode(&dense, expect, ASM_GROW_HASH_CELL, 0) ||
        apg_hash_init_mode(&sparse, expect, ASM_GROW_HASH_CELL, 1)) { failures++; goto done; }
    dense.grow = sparse.grow = growing;
    double build[2] = {0,0}, query[2] = {0,0}, seal_seconds = 0; size_t checksums[2] = {0,0};
    for (int pass = 0; pass < 2; pass++) {
        ApgHash *h = pass ? &sparse : &dense; double start = ves_clock_sec();
        for (size_t i = 0; i < n; i++) {
            float p[3] = {(float)(20*(i/(1024*1024))), (float)(i/1024%1024), (float)(i%1024)};
            if (apg_hash_add(h, p, (double)(i%1024), (double)(i/1024%1024), (int32_t)(i%7))) { failures++; goto done; }
            h->grown[i] = (uint8_t)(i%5 == 0);
        }
        if (pass && !growing) {
            double seal_start = ves_clock_sec(); if (apg_hash_seal(h)) { failures++; goto done; }
            seal_seconds = ves_clock_sec()-seal_start;
        }
        build[pass] = ves_clock_sec()-start;
    }
    if (dense.mask != sparse.mask || dense.n != sparse.n) { failures++; goto done; }
    for (size_t key = 0; key <= dense.mask; key++) if (apg_hash_first(&dense, key) != apg_hash_first(&sparse, key)) failures++;
    if (n && (memcmp(dense.next, sparse.next, n*sizeof *dense.next) || memcmp(dense.xyz, sparse.xyz, 3*n*sizeof *dense.xyz) ||
              memcmp(dense.uv, sparse.uv, 2*n*sizeof *dense.uv) || memcmp(dense.piece, sparse.piece, n*sizeof *dense.piece) ||
              memcmp(dense.grown, sparse.grown, n))) failures++;
    /* Every query's refusal class and exact first-hit point must match. */
    for (size_t i = 0; n && i < queries/8+1; i++) {
        size_t at = (i*7919)%n, ha = SIZE_MAX, hb = SIZE_MAX;
        double p[3] = {dense.xyz[3*at]+.1, dense.xyz[3*at+1]+.3, dense.xyz[3*at+2]-.2}, normal[3] = {1,0,0};
        int a = apg_hash_conflict_dup(&dense, p, normal, (int32_t)(i%7), -20, 80, 2, 3, 8, 1.2, &ha);
        int b = apg_hash_conflict_dup(&sparse, p, normal, (int32_t)(i%7), -20, 80, 2, 3, 8, 1.2, &hb);
        if (a != b || ha != hb) failures++;
    }
    for (int pass = 0; pass < 2; pass++) {
        const ApgHash *h = pass ? &sparse : &dense; double start = ves_clock_sec();
        for (size_t i = 0; n && i < queries; i++) {
            size_t at = (i*7919)%n, hit = SIZE_MAX;
            double p[3] = {h->xyz[3*at]+.1, h->xyz[3*at+1]+.3, h->xyz[3*at+2]-.2}, normal[3] = {1,0,0};
            int c = apg_hash_conflict_dup(h, p, normal, (int32_t)(i%7), -20, 80, 2, 3, 8, 1.2, &hit);
            checksums[pass] += (size_t)c+(hit == SIZE_MAX ? 0 : hit);
        }
        query[pass] = ves_clock_sec()-start;
    }
    if (checksums[0] != checksums[1]) failures++;
    if (growing && (!sparse.head || sparse.bucket_cap)) failures++;
    if (report) {
        size_t point_bytes = dense.cap*(sizeof(size_t)+5*sizeof(float)+sizeof(int32_t)+1);
        size_t dense_bytes = (dense.mask+1)*sizeof(size_t);
        size_t sparse_bytes = sparse.head ? dense_bytes : sparse.bucket_bits ?
            ((sparse.mask+1)/64)*(sizeof(uint64_t)+sizeof(size_t))+sparse.bucket_used*sizeof(size_t) : 2*sparse.bucket_cap*sizeof(size_t);
        fprintf(report, "{\n  \"schema\": \"occupied-hash-probe-v1\", \"points\": %zu, \"queries\": %zu,\n"
                        "  \"dense_bucket_bytes\": %zu, \"occupied_bucket_bytes\": %zu, \"occupied_buckets\": %zu,\n"
                        "  \"point_array_bytes_each\": %zu, \"dense_build_seconds\": %.9g, \"occupied_build_seconds\": %.9g,\n"
                        "  \"occupied_seal_seconds\": %.9g, \"dense_query_seconds\": %.9g, \"occupied_query_seconds\": %.9g, \"failures\": %d\n}\n",
                n, queries, dense_bytes, sparse_bytes, sparse.bucket_used, point_bytes, build[0], build[1], seal_seconds, query[0], query[1], failures);
    }
done:
    apg_hash_free(&dense); apg_hash_free(&sparse); return failures;
}

/* Target-mode queries also run without a target (zero absorption and NULL
 * output pointers). All three head representations must preserve their material
 * verdict and exact first-hit index; source material is never absorbable. */
static int apg_target_hash_selftest(void)
{
    static const float points[4][3] = {{0,0,0}, {0,20,0}, {0,40,0}, {0,60,0}};
    static const int32_t owners[4] = {2,2,1,APG_ABSORBABLE};
    static const struct {
        double p[3], u, absorb;
        int normal, verdict, absorbed;
        size_t hit;
    } cases[] = {
        {{0,0,0}, 0,0, 1,1,0,0},       /* no target: foreign source */
        {{0,0,0}, 0,2, 1,1,0,0},       /* a target still cannot absorb source */
        {{0,20,0},0,0, 1,1,0,1},       /* no target: provisional material blocks */
        {{0,20,0},0,2, 1,0,1,SIZE_MAX},/* same-plane provisional material absorbs */
        {{3,20,0},0,2, 1,1,0,1},       /* off-plane provisional material blocks */
        {{0,20,0},0,2, 0,1,0,1},       /* no normal: no inferred absorption */
        {{0,40,0},100,2,1,2,0,SIZE_MAX},/* own folded material blocks */
        {{0,40,0},0,2, 1,0,0,SIZE_MAX},/* own local material is allowed */
        {{0,60,0},0,0, 1,0,0,SIZE_MAX},/* left-out material on the same plane */
        {{3,60,0},0,0, 1,1,0,3},       /* left-out material on another plane */
        {{0,100,0},0,0,1,0,0,SIZE_MAX} /* empty query */
    };
    int fails = 0;
    const double normal[3] = {1,0,0};
    for (int mode = 0; mode < 3; mode++) {
        ApgHash h; memset(&h,0,sizeof h);
        if (apg_hash_init_mode(&h,16,ASM_GROW_HASH_CELL,mode != 0)) { fails++; continue; }
        int bad = 0;
        for (size_t i = 0; i < 4; i++) if (apg_hash_add(&h,points[i],0,0,owners[i])) { bad = 1; break; }
        if (!bad) {
            h.grown[1] = 1;
            if (mode == 2 && apg_hash_seal(&h)) bad = 1;
        }
        if (!bad) for (size_t k = 0; k < sizeof cases/sizeof cases[0]; k++) {
            size_t hit = SIZE_MAX; int absorbed = 0;
            const double *n = cases[k].normal ? normal : NULL;
            int verdict = apg_hash_conflict_tgt(&h,cases[k].p,n,1,cases[k].u,0,4,4,8,0,&hit,cases[k].absorb,&absorbed);
            bad |= verdict != cases[k].verdict || hit != cases[k].hit || absorbed != cases[k].absorbed;
            bad |= apg_hash_conflict_tgt(&h,cases[k].p,n,1,cases[k].u,0,4,4,8,0,NULL,cases[k].absorb,NULL) != cases[k].verdict;
            if (cases[k].absorb == 0) {
                size_t legacy_hit = SIZE_MAX;
                bad |= apg_hash_conflict_dup(&h,cases[k].p,n,1,cases[k].u,0,4,4,8,0,&legacy_hit) != verdict || legacy_hit != hit;
            }
        }
        if (mode == 0) bad |= h.head == NULL;
        else bad |= h.head != NULL || (mode == 1 ? h.bucket_key == NULL : h.bucket_bits == NULL);
        fails += bad;
        apg_hash_free(&h);
    }
    fprintf(stderr,"  Target material queries: dense / sparse / sealed, no target, source preservation and provisional filtering: %d failures\n",fails);
    return fails;
}

/* (2026-11-28, an entire scroll) the COMPACT surface hash (apg_hash_compact: bucket order, no `next`) against its chained
 * twin built from the same points: the layout is the chains' walk in key order (an independent walk reproduces every
 * point's place), every array moves with it, and every query of the surface hash -- the conflict tests with and without
 * absorption, the gather, the fill's guard and the nearest point -- gives the same verdict and the same point.  The
 * arrays shrink to the points; a compact hash takes no more points; a dense and an empty sparse hash compact as no-ops. */
static int apg_hash_compact_selftest(void)
{
    int fails = 0;
    const size_t n = 200000;                     /* past ASM_GROW_SPARSE_HASH_MIN_POINTS: sparse, as the round's hash */
    ApgHash chained, compact, empty, dense; size_t *place = NULL; size_t queries = 0;
    memset(&chained, 0, sizeof chained); memset(&compact, 0, sizeof compact);
    memset(&empty, 0, sizeof empty); memset(&dense, 0, sizeof dense);
    if (apg_hash_init_surface(&chained, n+1, ASM_GROW_HASH_CELL) || apg_hash_init_surface(&compact, n+1, ASM_GROW_HASH_CELL) ||
        apg_hash_reserve(&compact, n) || compact.cap != n) { fails++; goto done; }
    uint64_t s = 0x2545F4914F6CDD1Dull;
    for (size_t i = 0; i < n; i++) {
        float p[3];
        for (int d = 0; d < 3; d++) {            /* a 120 vox box at cell 4: ~7 points a bucket, near copies in one */
            s = s*6364136223846793005ull+1442695040888963407ull;
            p[d] = (float)((double)(s >> 40)/16777216.0*120.0);
        }
        if (i%3 == 1) for (int d = 0; d < 3; d++) p[d] = chained.xyz[3*(i-1)+(size_t)d]+0.25f*(float)(d+1);
        int32_t piece = i%11 == 0 ? APG_ABSORBABLE : (int32_t)(i%7);
        double u = (double)(i%1000)*0.5, v = (double)(i/1000)*0.5;
        for (int k = 0; k < 2; k++) {
            ApgHash *h = k ? &compact : &chained;
            if (apg_hash_add(h, p, u, v, piece)) { fails++; goto done; }
            h->grown[h->n-1] = (uint8_t)(i%5 == 0);
        }
    }
    if (compact.cap != n) fails++;                                     /* the reserve held: no doubling */
    if (apg_hash_seal(&chained) || apg_hash_seal(&compact) || apg_hash_compact(&compact)) { fails++; goto done; }
    if (!compact.compact || compact.next || compact.cap != n || compact.n != n || chained.compact || !chained.next) fails++;
    if (apg_hash_compact(&compact)) fails++;                           /* again: a no-op */
    /* the layout: every key in order, each chain newest first */
    place = malloc(n*sizeof *place); if (!place) { fails++; goto done; }
    for (size_t i = 0; i < n; i++) place[i] = SIZE_MAX;
    {
        size_t at = 0;
        for (size_t key = 0; key <= chained.mask; key++) {
            size_t end = 0, first = apg_hash_range(&compact, key, &end), was = at;
            for (size_t i = apg_hash_first(&chained, key); i != SIZE_MAX; i = chained.next[i]) {
                if (place[i] != SIZE_MAX) fails++;
                place[i] = at++;
            }
            if (at == was ? first != SIZE_MAX : first != was || end != at) fails++;
        }
        if (at != n) fails++;
    }
    for (size_t i = 0; i < n && !fails; i++) {
        size_t j = place[i];
        if (memcmp(compact.xyz+3*j, chained.xyz+3*i, 3*sizeof *compact.xyz) || memcmp(compact.uv+2*j, chained.uv+2*i, 2*sizeof *compact.uv) ||
            compact.piece[j] != chained.piece[i] || compact.grown[j] != chained.grown[i]) fails++;
    }
    /* every query: the same verdict, and the same point (its place in the compact hash) */
    for (size_t q = 0; q < 20000 && !fails; q++) {
        size_t at = (q*7919)%n;
        double p[3] = {chained.xyz[3*at]+0.3*(double)(q%3), chained.xyz[3*at+1]-0.2, chained.xyz[3*at+2]+0.1*(double)(q%5)};
        double nrm[3] = {q%2 ? 1.0 : 0.6, 0, q%2 ? 0 : 0.8};
        int32_t piece = (int32_t)(q%7); double u = (double)(q%900)*0.5, v = (double)(q%37)*0.5;
        size_t ha = SIZE_MAX, hb = SIZE_MAX;
        int a = apg_hash_conflict_dup(&chained, p, q%4 ? nrm : NULL, piece, u, v, 2, 3, 8, 1.2, &ha);
        int b = apg_hash_conflict_dup(&compact, p, q%4 ? nrm : NULL, piece, u, v, 2, 3, 8, 1.2, &hb);
        if (a != b || (ha == SIZE_MAX ? hb != SIZE_MAX : hb != place[ha])) fails++;
        int absorbed_a = 0, absorbed_b = 0; ha = hb = SIZE_MAX;
        a = apg_hash_conflict_tgt(&chained, p, nrm, piece, u, v, 2, 3, 8, 1.2, &ha, 1.5, &absorbed_a);
        b = apg_hash_conflict_tgt(&compact, p, nrm, piece, u, v, 2, 3, 8, 1.2, &hb, 1.5, &absorbed_b);
        if (a != b || absorbed_a != absorbed_b || (ha == SIZE_MAX ? hb != SIZE_MAX : hb != place[ha])) fails++;
        float ga[3*64], gb[3*64];
        size_t na = agj_hash_gather(&chained, p, 6, piece, ga, 64), nb = agj_hash_gather(&compact, p, 6, piece, gb, 64);
        if (na != nb || (na && memcmp(ga, gb, 3*na*sizeof *ga))) fails++;
        if (alf_fill_over_other(&chained, p, piece) != alf_fill_over_other(&compact, p, piece)) fails++;
        ha = agt_hash_nearest(&chained, p, 3); hb = agt_hash_nearest(&compact, p, 3);
        if (ha == SIZE_MAX ? hb != SIZE_MAX : hb != place[ha]) fails++;
        queries++;
    }
    /* a compact hash takes no more points */
    {
        float p[3] = {1, 2, 3};
        if (apg_hash_add(&compact, p, 0, 0, 1) != -1 || compact.n != n || apg_hash_reserve(&compact, n+1) != -1 ||
            apg_hash_write_head(&compact, 0) != NULL) fails++;
    }
    /* an empty sparse hash compacts to nothing; a dense one stays chained */
    if (apg_hash_init_mode(&empty, 16, ASM_GROW_HASH_CELL, 1) || apg_hash_seal(&empty) || apg_hash_compact(&empty) || !empty.compact ||
        empty.n != 0) fails++;
    else {
        size_t end = 0;
        for (size_t key = 0; key <= empty.mask; key += 97) if (apg_hash_range(&empty, key, &end) != SIZE_MAX) fails++;
    }
    if (apg_hash_init(&dense, 16, ASM_GROW_HASH_CELL)) fails++;
    else {
        float p[3] = {5, 5, 5};
        if (apg_hash_add(&dense, p, 1, 2, 3) || apg_hash_seal(&dense) || apg_hash_compact(&dense) || dense.compact || !dense.next) fails++;
        size_t end = 0, i = apg_hash_range(&dense, apg_cell_key(&dense, 1, 1, 1), &end);
        if (i != 0 || apg_hash_step(&dense, i, end) != SIZE_MAX) fails++;
    }
done:
    free(place); apg_hash_free(&chained); apg_hash_free(&compact); apg_hash_free(&empty); apg_hash_free(&dense);
    fprintf(stderr, "  Compact surface hash: bucket-order layout, %zu queries (conflicts, absorption, gather, fill guard, nearest) "
                    "against the chained twin, exact size, no more points, empty and dense: %d failures\n", queries, fails);
    return fails;
}

/* (gw4, 2026-11-29) apg_hash_build_runs against the serial build, every field bitwise: sparse surface hashes of ~200,000 points
 * in runs of charts (placed or posed, mirrored or not) and absorbable source points, clustered (many points a cell and a
 * bucket) and spread, chained and compact, the buckets sized by the points or by more, at 2, 5 and 16 threads. */
static int apg_hash_build_runs_selftest(void)
{
    int fails = 0, cases = 0;
    const size_t nr = 420;
    ApgRun *runs = calloc(nr, sizeof *runs); AsmChart *charts = calloc(nr, sizeof *charts);
    float **xyzs = calloc(nr, sizeof *xyzs), **uvs = calloc(nr, sizeof *uvs); double **puvs = calloc(nr, sizeof *puvs);
    if (!runs || !charts || !xyzs || !uvs || !puvs) { free(runs); free(charts); free(xyzs); free(uvs); free(puvs); return 1; }
    uint64_t st = 0x2545F4914F6CDD1Dull;
#define HBR_RND() (st ^= st << 13, st ^= st >> 7, st ^= st << 17, (double)(st >> 11)/9007199254740992.0)
    size_t total = 0;
    for (size_t r = 0; r < nr && !fails; r++) {
        size_t nv = (size_t)(HBR_RND()*900.0);
        if (r % 37 == 0) nv = 0;                                          /* empty runs */
        xyzs[r] = malloc((nv ? 3*nv : 3)*sizeof **xyzs); uvs[r] = malloc((nv ? 2*nv : 2)*sizeof **uvs);
        if (!xyzs[r] || !uvs[r]) { fails++; break; }
        const int clustered = r % 3 == 0;
        const double cx = HBR_RND()*900.0, cy = HBR_RND()*900.0, cz = HBR_RND()*300.0;
        for (size_t v = 0; v < nv; v++) {
            double s = clustered ? 6.0 : 120.0;
            xyzs[r][3*v] = (float)(cz+HBR_RND()*s); xyzs[r][3*v+1] = (float)(cy+HBR_RND()*s); xyzs[r][3*v+2] = (float)(cx+HBR_RND()*s);
            if (v % 97 == 5) { xyzs[r][3*v] = -xyzs[r][3*v]; }            /* negative coordinates: floor below zero */
            uvs[r][2*v] = (float)(HBR_RND()*500.0-250.0); uvs[r][2*v+1] = (float)(HBR_RND()*500.0-250.0);
        }
        AsmChart *ch = charts+r;
        ch->nv = nv; ch->uv = uvs[r]; ch->xyz = xyzs[r];
        ch->pose_theta = HBR_RND()*6.283; ch->pose_x = HBR_RND()*1000.0; ch->pose_y = HBR_RND()*1000.0;
        if (r % 5 == 1) ch->flags |= ASM_CHART_MIRROR;
        if (r % 7 == 2 && nv) {                                            /* placed: the repaired global coordinates */
            puvs[r] = malloc(2*nv*sizeof **puvs);
            if (!puvs[r]) { fails++; break; }
            for (size_t v = 0; v < 2*nv; v++) puvs[r][v] = HBR_RND()*2000.0;
            ch->placed_uv = puvs[r];
        }
        runs[r].xyz = xyzs[r]; runs[r].nv = nv;
        if (r % 4 == 3) { runs[r].chart = NULL; runs[r].piece = APG_ABSORBABLE; runs[r].grown = 0; }
        else { runs[r].chart = ch; runs[r].piece = (int32_t)(r/3); runs[r].grown = (uint8_t)(r % 2); }
        total += nv;
    }
#undef HBR_RND
    const int team[3] = {2, 5, 16};
    for (int compact = 0; compact < 2 && !fails; compact++) for (int big = 0; big < 2 && !fails; big++) for (int ti = 0; ti < 3; ti++) {
        ApgHash a, b; memset(&a, 0, sizeof a); memset(&b, 0, sizeof b);
        const size_t expect = big ? 3*total+7 : total+1;
        int ea = apg_hash_build_runs_serial(&a, expect, ASM_GROW_HASH_CELL, runs, nr, compact);
        int eb = apg_hash_build_runs(&b, expect, ASM_GROW_HASH_CELL, runs, nr, compact, team[ti]);
        int ok = !ea && !eb && a.n == b.n && a.cap == b.cap && a.mask == b.mask && a.cell == b.cell && a.compact == b.compact &&
                 a.bucket_used == b.bucket_used && a.bucket_cap == b.bucket_cap && !a.head && !b.head && !a.bucket_key && !b.bucket_key &&
                 a.grow == b.grow && a.n == total;
        const size_t words = (a.mask+1)/64, nh = compact ? a.bucket_used+1 : a.bucket_used;
        if (ok) ok = !memcmp(a.bucket_bits, b.bucket_bits, words*sizeof *a.bucket_bits) &&
                     !memcmp(a.bucket_rank, b.bucket_rank, words*sizeof *a.bucket_rank) &&
                     !memcmp(a.bucket_head, b.bucket_head, nh*sizeof *a.bucket_head) &&
                     !memcmp(a.xyz, b.xyz, 3*a.n*sizeof *a.xyz) && !memcmp(a.uv, b.uv, 2*a.n*sizeof *a.uv) &&
                     !memcmp(a.piece, b.piece, a.n*sizeof *a.piece) && !memcmp(a.grown, b.grown, a.n) &&
                     (compact ? (!a.next && !b.next) : !memcmp(a.next, b.next, a.n*sizeof *a.next));
        if (!ok) {
            fprintf(stderr, "  FAIL parallel surface hash (compact %d, buckets %s, %d threads): rc %d/%d, n %zu/%zu, used %zu/%zu\n",
                    compact, big ? "3x" : "1x", team[ti], ea, eb, a.n, b.n, a.bucket_used, b.bucket_used);
            fails++;
        }
        cases++;
        apg_hash_free(&a); apg_hash_free(&b);
    }
    for (size_t r = 0; r < nr; r++) { free(xyzs[r]); free(uvs[r]); free(puvs[r]); }
    free(runs); free(charts); free(xyzs); free(uvs); free(puvs);
    fprintf(stderr, "  (gw4) parallel surface hash build: %d cases of %zu points (chained and compact, buckets 1x and 3x, 2/5/16 threads) "
                    "bitwise the serial build: %s\n", cases, total, fails ? "FAIL" : "ok");
    return fails;
}

static int apg_sparse_hash_selftest(void)
{
    int fails = apg_hash_compare_probe(16384, 4096, 0, NULL)+apg_hash_compare_probe(3000, 1024, 1, NULL)+apg_target_hash_selftest()+
                apg_hash_compact_selftest()+apg_hash_build_runs_selftest();
    ApgHash h; memset(&h, 0, sizeof h);
    if (apg_hash_init_mode(&h, 16, 4, 1)) return fails+1;
    if (apg_hash_first(&h, 0) != SIZE_MAX || apg_hash_first(&h, h.mask) != SIZE_MAX) fails++;
    size_t *a = apg_hash_write_head(&h, 0); if (!a) fails++; else *a = 12;
    size_t *b = apg_hash_write_head(&h, h.mask); if (!b) fails++; else *b = 34;
    if (apg_hash_seal(&h)) fails++;
    if (apg_hash_first(&h, 0) != 12 || apg_hash_first(&h, h.mask) != 34) fails++;
    size_t *c = apg_hash_write_head(&h, 1); if (!c) fails++; else *c = 56;
    if (apg_hash_first(&h, 0) != 12 || apg_hash_first(&h, h.mask) != 34 || apg_hash_first(&h, 1) != 56) fails++;
    if (apg_hash_seal(&h) || apg_hash_first(&h, 1) != 56) fails++;
    apg_hash_free(&h);
    if (!apg_hash_init_mode(&h, SIZE_MAX, 4, 1)) { fails++; apg_hash_free(&h); }
    fprintf(stderr, "  Occupied surface hash: exact chains/first hits, empty/extreme keys, table growth, dynamic rehash, overflow: %d failures\n", fails);
    return fails;
}

int AsmRepair_sparse_hash_selftest(void) { return apg_sparse_hash_selftest(); }
int AsmRepair_sparse_hash_bench(const char *path)
{
    FILE *f = fopen(path, "wb"); if (!f) return 1;
    int failures = apg_hash_compare_probe(2*1024*1024, 1000000, 0, f);
    if (fclose(f)) failures++;
    return failures;
}
