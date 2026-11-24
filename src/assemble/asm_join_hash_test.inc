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

static int apg_sparse_hash_selftest(void)
{
    int fails = apg_hash_compare_probe(16384, 4096, 0, NULL)+apg_hash_compare_probe(3000, 1024, 1, NULL)+apg_target_hash_selftest();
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
