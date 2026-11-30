/* Cropping changes storage, not a single retained node/mask or reflected piece.
 * A tall logical grid with two short pieces includes a reflected piece. */
static int sheet_trim_selftest(void)
{
    char dir[1024], full_dir[1200], trim_dir[1200], pa[1600], pb[1600];
    float verts[] = {10,10,10, 10,10,30, 10,30,30, 10,30,10,
                     10,40,10, 10,40,30, 10,60,30, 10,60,10};
    int32_t faces[] = {0,1,2, 0,2,3, 4,5,6, 4,6,7};
    double uv[] = {2,2, 22,2, 22,22, 2,22, 54,4, 34,4, 34,24, 54,24};
    MeshBinData m = {0};
    RawtexPlan plan = {0};
    float *normals = NULL;
    int fail = 0;
    m.verts = verts; m.faces = faces; m.uv64 = uv; m.nv = 8; m.nf = 4;
    plan.umin = plan.vmin = 0; plan.W = 64; plan.H = 2048; plan.ok = 1;
    if (ves_selftest_dir(dir, sizeof dir, "sheet_trim")) return 1;
    snprintf(full_dir, sizeof full_dir, "%s/full", dir);
    snprintf(trim_dir, sizeof trim_dir, "%s/trim", dir);
    normals = MeshNormals_compute(verts, 8, faces, 4);
    if (!normals || sheet_occupied_rows(&m, &plan) != 33 ||
        export_tifxyz(&m, NULL, normals, NULL, full_dir, "fixture", "null", "null", "null", 21, &plan, 0, 64, 0) ||
        export_tifxyz(&m, NULL, normals, NULL, trim_dir, "fixture", "null", "null", "null", 21, &plan, 0, 64, 1)) fail++;
    for (int k = 0; k < 7 && !fail; k++) {
        const char *names[] = {"fixture_tifxyz/x.tif", "fixture_tifxyz/y.tif", "fixture_tifxyz/z.tif",
                              "fixture_tifxyz/mask.tif", "fixture_vcrender_mask.tif",
                              "fixture_vcrender_ct_mask.tif", "fixture_vcrender_sheet_mask.tif"};
        snprintf(pa, sizeof pa, "%s/%s", full_dir, names[k]);
        snprintf(pb, sizeof pb, "%s/%s", trim_dir, names[k]);
        if (k < 3) {
            Arena_T a = Arena_new();
            float *va = NULL, *vb = NULL; int wa = 0, ha = 0, wb = 0, hb = 0;
            if (TiffIO_load_float2d(a,pa,&va,&wa,&ha) || TiffIO_load_float2d(a,pb,&vb,&wb,&hb) ||
                wa != wb || hb >= ha || memcmp(va,vb,(size_t)wa*hb*sizeof *va)) fail++;
            else for (size_t i = (size_t)wa*hb; i < (size_t)wa*ha; i++) if (va[i] != -1.0f) { fail++; break; }
            Arena_dispose(&a);
        } else {
            uint8_t *va = NULL, *vb = NULL; size_t wa = 0, ha = 0, wb = 0, hb = 0;
            if (RawtexTifxyz_load_gray(pa,&va,&wa,&ha) || RawtexTifxyz_load_gray(pb,&vb,&wb,&hb) ||
                wa != wb || hb >= ha || memcmp(va,vb,wa*hb)) fail++;
            else for (size_t i = wa*hb; i < wa*ha; i++) if (va[i]) { fail++; break; }
            free(va); free(vb);
        }
    }
    /* Never narrow when a bound cannot be established. */
    uv[1] = NAN;
    if (sheet_occupied_rows(&m, &plan) != plan.H) fail++;
    free(normals);
    if (!fail) ves_selftest_clean(dir);
    fprintf(stderr,"[selftest] sheet occupied rows: %s (%d failures)\n",fail ? "FAIL" : "PASS",fail);
    return fail;
}
