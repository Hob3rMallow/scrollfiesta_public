/* Lossless native import of a saved unit-grid surface. UVs are the original
 * node indices; no resampling, smoothing, bridging or piece-size filtering.
 * The archive has no chart/FILL labels, so imported nodes are marked source
 * data with chart 0; the receipt explicitly records that provenance limit. */
static int crg_import_tifxyz(const char *directory, const char *stem)
{
    Arena_T arena = Arena_new();
    const char *axes[3] = { "z", "y", "x" };
    float *planes[3] = { NULL, NULL, NULL }, *verts = NULL;
    double *uv = NULL;
    int32_t *map = NULL, *faces = NULL, *charts = NULL;
    uint8_t *mask = NULL, *attr = NULL;
    size_t count = 0, nv = 0, nf = 0, k = 0, r = 0, c = 0;
    int W = 0, H = 0, D = 0, w = 0, h = 0, a = 0, rc = 1;
    char path[2300];
    FILE *receipt = NULL;
    for (a = 0; a < 3; a++) {
        snprintf(path, sizeof path, "%s/%s.tif", directory, axes[a]);
        if (TiffIO_load_float2d(arena, path, &planes[a], &w, &h) != 0 ||
                (a && (w != W || h != H)) || w < 2 || h < 2) goto done;
        W = w; H = h;
    }
    count = (size_t)W * (size_t)H;
    if (count > INT32_MAX || count > SIZE_MAX / (6 * sizeof *faces)) goto done;
    snprintf(path, sizeof path, "%s/mask.tif", directory);
    if (TiffIO_load(arena, path, &mask, &D, &h, &w) != 0 || D != 1 || w != W || h != H) goto done;
    map = (int32_t *)ARENA_ALLOC(arena, count * sizeof *map);
    for (k = 0; k < count; k++) {
        int valid = mask[k] != 0;
        for (a = 0; a < 3; a++) valid = valid && isfinite(planes[a][k]) && planes[a][k] >= 0.0f;
        map[k] = valid ? (int32_t)nv++ : -1;
    }
    if (!nv) goto done;
    verts = (float *)ARENA_ALLOC(arena, nv * 3 * sizeof *verts);
    uv = (double *)ARENA_ALLOC(arena, nv * 2 * sizeof *uv);
    attr = (uint8_t *)ARENA_ALLOC(arena, nv);
    charts = (int32_t *)ARENA_CALLOC(arena, nv, sizeof *charts);
    faces = (int32_t *)ARENA_ALLOC(arena, count * 6 * sizeof *faces);
    for (k = 0; k < count; k++) if (map[k] >= 0) {
        const size_t v = (size_t)map[k];
        for (a = 0; a < 3; a++) verts[3*v+(size_t)a] = planes[a][k];
        uv[2*v] = (double)(k % (size_t)W); uv[2*v+1] = (double)(k / (size_t)W);
        attr[v] = 1;
    }
    for (r = 0; r + 1 < (size_t)H; r++) for (c = 0; c + 1 < (size_t)W; c++) {
        const size_t p = r*(size_t)W+c;
        const int32_t q[4] = { map[p], map[p+1], map[p+(size_t)W+1], map[p+(size_t)W] };
        const int tri[4][3] = { {0,1,2}, {0,2,3}, {0,1,3}, {1,2,3} };
        int t = 0, missing = 0;
        for (t = 0; t < 4; t++) missing += q[t] < 0;
        if (missing > 1) continue;
        /* Complete cells use the standard 00--11 diagonal. Three-node rim
         * cells retain their only valid triangle, including the other diagonal. */
        for (t = 0; t < (missing ? 4 : 2); t++) {
            const int32_t x = q[tri[t][0]], y = q[tri[t][1]], z = q[tri[t][2]];
            if (x < 0 || y < 0 || z < 0) continue;
            faces[3*nf] = x; faces[3*nf+1] = y; faces[3*nf+2] = z; nf++;
        }
    }
    if (!nf) goto done;
    snprintf(path, sizeof path, "%s_surface.vmesh", stem);
    if (MeshBin_write_uv64(path, verts, nv, faces, nf, uv) != 0) goto done;
    snprintf(path, sizeof path, "%s_surface_attr.u8", stem);
    if (crg_write(path, attr, nv) != 0) goto done;
    snprintf(path, sizeof path, "%s_surface_chart.i32", stem);
    if (crg_write(path, charts, nv * sizeof *charts) != 0) goto done;
    snprintf(path, sizeof path, "%s_import.json", stem);
    receipt = fopen(path, "wb");
    if (!receipt) goto done;
    fprintf(receipt, "{\"schema\":\"ridgegrow-tifxyz-import-v1\",\"shape_hw\":[%d,%d],"
            "\"vertices\":%zu,\"faces\":%zu,\"node_positions_exact\":true,\"uv\":\"column,row\","
            "\"piece_filter\":false,\"source_fill_labels_available\":false}\n", H, W, nv, nf);
    if (fclose(receipt) != 0) { receipt = NULL; goto done; }
    receipt = NULL;
    fprintf(stderr, "[closeup_ridgegrow] tifxyz import: %d x %d, %zu exact nodes, %zu faces\n", W, H, nv, nf);
    rc = 0;
done:
    if (receipt) fclose(receipt);
    Arena_dispose(&arena);
    if (rc) fprintf(stderr, "[closeup_ridgegrow] tifxyz import failed: %s\n", directory);
    return rc;
}

static int crg_selftest_tifxyz(void)
{
    char dir[1024], path[2300], stem[1600];
    float plane[9];
    const uint8_t mask[9] = { 255,255,255,255,0,255,255,255,255 };
    const char *axes[3] = { "z", "y", "x" };
    MeshBinData m;
    int a = 0, k = 0, fails = 0;
    memset(&m, 0, sizeof m);
    if (ves_selftest_dir(dir, sizeof dir, "ridgegrow_tifxyz") != 0) return 1;
    for (a = 0; a < 3; a++) {
        for (k = 0; k < 9; k++) plane[k] = (float)(100*a+k);
        snprintf(path, sizeof path, "%s/%s.tif", dir, axes[a]);
        if (TiffIO_save_float2d(path, plane, 3, 3)) return 1;
    }
    snprintf(path, sizeof path, "%s/mask.tif", dir);
    if (TiffIO_save(path, mask, 1, 3, 3)) return 1;
    snprintf(stem, sizeof stem, "%s/import", dir);
    if (crg_import_tifxyz(dir, stem)) return 1;
    snprintf(path, sizeof path, "%s_surface.vmesh", stem);
    if (MeshBin_read_precise_malloc(path, &m)) return 1;
    fails += m.nv != 8 || m.nf != 4 || !m.uv64;
    if (!fails) for (k = 0; k < 8; k++) {
        const int p = k < 4 ? k : k+1;
        for (a = 0; a < 3; a++) fails += m.verts[3*k+a] != (float)(100*a+p);
        fails += m.uv64[2*k] != (double)(p%3) || m.uv64[2*k+1] != (double)(p/3);
    }
    free(m.verts); free(m.uv); free(m.uv64); free(m.faces);
    fprintf(stderr, "[closeup_ridgegrow] tifxyz import selftest: %s\n", fails ? "FAIL" : "PASS");
    return fails;
}
