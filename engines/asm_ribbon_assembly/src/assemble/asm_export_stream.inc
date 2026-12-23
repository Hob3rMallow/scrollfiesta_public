/* Export directly from the final charts. The old gather order is retained:
 * source charts, then fill charts, then growth charts; only generated orphan
 * vertices are omitted. Scratch is one chart-sized map and fallback UV field. */
#include "asm_progress.h"

static int agj_export_map(const AsmChart *ch, int32_t **map, size_t *cap, size_t *nv)
{
    *nv = 0;
    if (!ch->nv || ch->nv > (size_t)INT32_MAX || ch->nv > SIZE_MAX/sizeof **map ||
        ch->nf > SIZE_MAX/3 || !ch->xyz || !ch->placed_uv || !ch->faces) return -1;
    if (ch->nv > *cap) {
        int32_t *next = realloc(*map,ch->nv*sizeof *next);
        if (!next) return -1;
        *map = next; *cap = ch->nv;
    }
    for (size_t v = 0; v < ch->nv; v++) (*map)[v] = -1;
    for (size_t i = 0; i < 3*ch->nf; i++) {
        int32_t v = ch->faces[i];
        if (v < 0 || (size_t)v >= ch->nv) return -1;
        (*map)[v] = 0;
    }
    for (size_t v = 0; v < ch->nv; v++) if ((*map)[v] >= 0) (*map)[v] = (int32_t)(*nv)++;
    return 0;
}

static int agj_export_labels(FILE *fp, const int32_t *own, const int32_t *map, size_t nv)
{
    int32_t buffer[4096]; size_t n = 0;
    for (size_t v = 0; v < nv; v++) if (map[v] >= 0) {
        buffer[n++] = own[v];
        if (n == 4096) {
            if (fwrite(buffer,sizeof *buffer,n,fp) != n) return -1;
            n = 0;
        }
    }
    return fwrite(buffer,sizeof *buffer,n,fp) == n ? 0 : -1;
}

static int agj_stream_exports(const AsmRun *run, const AgjSurface *surf, size_t n_source, const char *dir)
{
    size_t nv[3] = {0}, nf[3] = {0}, map_cap = 0, uv_cap = 0;
    int32_t *map = NULL; double *uv = NULL;
    MeshBinStream_T mesh[3] = {NULL,NULL,NULL};
    FILE *labels[2] = {NULL,NULL};
    char path[3][2048], label_path[2][2048], temporary[2][2052];
    int created[2] = {0,0}, rc = -1;
    Arena_T arena = NULL;
    if (!run || !dir || n_source > run->n_charts ||
        (run->n_charts && !run->charts) || (run->n_charts > n_source && !surf)) return -1;
    /* Validate counts and generated references before opening any output. */
    size_t n_export = 0;                         /* (2026-10-27) the charts appended below: the progress total */
    for (size_t c = 0; c < n_source; c++) if (AsmChart_registered(run->charts+c)) {
        const AsmChart *ch = run->charts+c;
        if (agj_render_add(nv+2,nf+2,ch->nv,ch->nf)) goto done;
        n_export++;
    }
    for (size_t c = n_source; c < run->n_charts; c++) {
        const AgjSurface *s = surf+c-n_source; const AsmChart *ch = run->charts+c;
        if ((s->kind != 1 && s->kind != 2 && s->kind != 3) || !ch->nf) continue;
        size_t used = 0; int k = s->kind == 2 ? 1 : 0;
        if (!s->vown || agj_export_map(ch,&map,&map_cap,&used) ||
            agj_render_add(nv+k,nf+k,used,ch->nf) || agj_render_add(nv+2,nf+2,used,ch->nf)) goto done;
        n_export++;
    }
    const char *names[3] = {"stage6_fill","stage6_grow","stage6_filled"};
    arena = Arena_new_sized(16384);
    for (int k = 0; k < 3; k++) {
        int n = snprintf(path[k],sizeof path[k],"%s/%s.vmesh",dir,names[k]);
        if (n < 0 || (size_t)n >= sizeof path[k]) goto done;
        if ((nf[k] || k == 2) && MeshBin_stream_open_uv64(arena,path[k],nv[k],nf[k],mesh+k)) goto done;
        if (k == 2) continue;
        n = snprintf(label_path[k],sizeof label_path[k],"%s/%s_chart.i32",dir,names[k]);
        if (n < 0 || (size_t)n >= sizeof label_path[k]) goto done;
        memcpy(temporary[k],label_path[k],(size_t)n);
        memcpy(temporary[k]+n,".tmp",5);
        labels[k] = fopen(temporary[k],"wb");
        if (!labels[k]) goto done;
        created[k] = 1;
    }
    AsmProgress eprog;
    AsmProgress_begin(&eprog, "export: charts streamed to the review (source, fill, growth)", n_export);
    for (size_t c = 0; c < n_source; c++) if (AsmChart_registered(run->charts+c)) {
        const AsmChart *ch = run->charts+c;
        MeshBinData chunk = {ch->xyz,NULL,ch->faces,ch->nv,ch->nf,ch->placed_uv};
        if (!chunk.uv64 && ch->nv) {
            if (ch->nv > uv_cap) {
                if (ch->nv > SIZE_MAX/(2*sizeof *uv)) goto done;
                double *next = realloc(uv,2*ch->nv*sizeof *uv);
                if (!next) goto done;
                uv = next; uv_cap = ch->nv;
            }
            for (size_t v = 0; v < ch->nv; v++) AsmChart_point(ch,v,uv+2*v);
            chunk.uv64 = uv;
        }
        if (MeshBin_stream_append(mesh[2],&chunk)) goto done;
        AsmProgress_step(&eprog, 1);
    }
    for (int kind = 1; kind <= 2; kind++) {
        for (size_t c = n_source; c < run->n_charts; c++) {
            const AgjSurface *s = surf+c-n_source; const AsmChart *ch = run->charts+c;
            if ((kind == 1 ? (s->kind != 1 && s->kind != 3) : s->kind != kind) || !ch->nf) continue;
            size_t used = 0;
            if (agj_export_map(ch,&map,&map_cap,&used)) goto done;
            MeshBinData chunk = {ch->xyz,NULL,ch->faces,ch->nv,ch->nf,ch->placed_uv};
            if (MeshBin_stream_append_mapped(mesh[kind-1],&chunk,map,used) ||
                MeshBin_stream_append_mapped(mesh[2],&chunk,map,used) ||
                agj_export_labels(labels[kind-1],s->vown,map,ch->nv)) goto done;
            AsmProgress_step(&eprog, 1);
        }
    }
    AsmProgress_end(&eprog);
    /* Every payload is complete before any final pathname is replaced.
     * Publication is atomic per file, as in the existing mesh writer; it is
     * not a filesystem transaction spanning all five output files. */
    for (int k = 0; k < 2; k++) {
        int failed = fclose(labels[k]); labels[k] = NULL;
        if (failed) goto done;
    }
    for (int k = 0; k < 3; k++) if (mesh[k] && MeshBin_stream_close(mesh+k,1)) goto done;
    for (int k = 0; k < 2; k++) {
#ifdef _WIN32
        if (!MoveFileExA(temporary[k],label_path[k],MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)) goto done;
#else
        if (rename(temporary[k],label_path[k])) goto done;
#endif
        created[k] = 0;
    }
    fprintf(stderr,"[grow join] streamed exports: fill %zu/%zu, growth %zu/%zu, render %zu/%zu vertices/faces; "
                   "%.3f MiB map, %.3f MiB UV scratch; %.3f MiB fill/growth and %.3f MiB combined payload arrays avoided\n",
            nv[0],nf[0],nv[1],nf[1],nv[2],nf[2],(double)map_cap*sizeof *map/1048576.0,
            (double)uv_cap*2*sizeof *uv/1048576.0,
            (((double)nv[0]+(double)nv[1])*32+((double)nf[0]+(double)nf[1])*12)/1048576.0,
            ((double)nv[2]*28+(double)nf[2]*12)/1048576.0);
    rc = 0;
done:
    for (int k = 0; k < 3; k++) if (mesh[k]) MeshBin_stream_close(mesh+k,0);
    for (int k = 0; k < 2; k++) {
        if (labels[k]) fclose(labels[k]);
        if (created[k]) remove(temporary[k]);
    }
    if (arena) Arena_dispose(&arena);
    free(map); free(uv);
    return rc;
}

static int agj_export_test_files_equal(const char *a, const char *b)
{
    const char *names[5] = {"stage6_fill.vmesh","stage6_fill_chart.i32","stage6_grow.vmesh",
                           "stage6_grow_chart.i32","stage6_filled.vmesh"};
    char pa[2048], pb[2048]; int same = 1;
    for (int k = 0; k < 5; k++) {
        snprintf(pa,sizeof pa,"%s/%s",a,names[k]); snprintf(pb,sizeof pb,"%s/%s",b,names[k]);
        same &= agj_render_files_equal(pa,pb);
    }
    return same;
}

static int agj_selftest_exports(void)
{
    const char *dir = VES_SELFTEST_DIR "/grow_join_exports", *expected = VES_SELFTEST_DIR "/grow_join_exports_expected";
    int fails = 0; char path[2048];
    ves_mkdir(VES_SELFTEST_DIR); ves_mkdir(dir); ves_mkdir(expected);
    float xyz[66], local[6] = {1,2,3,4,5,6}; double uv[44];
    for (int i = 0; i < 66; i++) xyz[i] = (float)(i-11)*0.25f;
    for (int i = 0; i < 44; i++) uv[i] = (double)i+0.125;
    uv[0] = 1e12+0.125; uv[1] = -0.0;
    uv[8] = 9; uv[9] = -18; uv[10] = 7; uv[11] = -16; uv[12] = 5; uv[13] = -14;
    int32_t f0[3] = {0,2,3}, reverse[3] = {2,1,0}, forward[3] = {0,1,2};
    int32_t fillf[6] = {1,3,4,4,3,1}, growf[3] = {0,2,3};
    int32_t own0[5] = {0,1,2,0,1}, own1[4] = {2,0,1,0}, own2[3] = {0,1,0}, own3[3] = {0,2,1};
    AsmChart charts[9]; memset(charts,0,sizeof charts);
    charts[0].xyz = xyz; charts[0].uv = local; charts[0].placed_uv = uv; charts[0].faces = f0; charts[0].nv = 4; charts[0].nf = 1;
    charts[1].xyz = xyz+12; charts[1].uv = local; charts[1].faces = reverse; charts[1].nv = 3; charts[1].nf = 1;
    for (int k = 0; k < 2; k++) { charts[k].placed = 1; charts[k].placement_state = ASM_PLACE_ROOT; }
    charts[1].flags = ASM_CHART_MIRROR; charts[1].pose_x = 10; charts[1].pose_y = -20;
    charts[2].nv = SIZE_MAX;                     /* unregistered source */
    const size_t starts[4] = {7,12,16,19}, counts[4] = {5,4,3,3};
    for (int k = 0; k < 4; k++) {
        charts[k+3].xyz = xyz+3*starts[k]; charts[k+3].placed_uv = uv+2*starts[k];
        charts[k+3].nv = counts[k]; charts[k+3].nf = k == 0 ? 2 : 1;
    }
    charts[3].faces = fillf; charts[4].faces = growf; charts[5].faces = reverse; charts[6].faces = forward;
    charts[7].nv = SIZE_MAX;                     /* empty generated chart */
    charts[8].nv = SIZE_MAX; charts[8].nf = 1;    /* unexported kind */
    AgjSurface surf[6] = {{.vown=own0,.kind=1},{.vown=own1,.kind=2},{.vown=own2,.kind=3},{.vown=own3,.kind=2},{.kind=1},{.kind=4}};
    AsmRun run; memset(&run,0,sizeof run); run.charts = charts; run.n_charts = 9;
    const size_t selected[19] = {0,1,2,3,4,5,6, 8,10,11,16,17,18, 12,14,15,19,20,21};
    float exyz[57]; double euv[38];
    for (size_t v = 0; v < 19; v++) { memcpy(exyz+3*v,xyz+3*selected[v],3*sizeof(float)); memcpy(euv+2*v,uv+2*selected[v],2*sizeof(double)); }
    int32_t ef[21] = {0,2,3,6,5,4, 7,8,9,9,8,7,12,11,10, 13,14,15,16,17,18};
    int32_t eff[9] = {0,1,2,2,1,0,5,4,3}, egf[6] = {0,1,2,3,4,5};
    int32_t efo[6] = {1,0,1,0,1,0}, ego[6] = {2,1,0,0,2,1};
    AlfOut fo, go; memset(&fo,0,sizeof fo); memset(&go,0,sizeof go);
    fo.xyz = exyz+21; fo.uv = euv+14; fo.faces = eff; fo.chart = efo; fo.nv = 6; fo.nf = 3;
    go.xyz = exyz+39; go.uv = euv+26; go.faces = egf; go.chart = ego; go.nv = 6; go.nf = 2;
    snprintf(path,sizeof path,"%s/stage6_filled.vmesh",expected);
    if (agj_write_mesh(expected,"stage6_fill",&fo) || agj_write_mesh(expected,"stage6_grow",&go) ||
        MeshBin_write_uv64(path,exyz,19,ef,7,euv) || agj_stream_exports(&run,surf,3,dir) ||
        !agj_export_test_files_equal(dir,expected)) fails++;
    {
        /* 2026-11-28 (64-bit face ids): the same export past the VESMESH1 ceiling, forced by the test threshold (a
         * mesh of more than 10 vertices is written as VESMESH2).  The 19-vertex render comes out 64-bit and the wide
         * reader returns exactly the expected render; the 6-vertex fill and growth parts keep their VESMESH1 bytes. */
        const char *wide = VES_SELFTEST_DIR "/grow_join_exports_wide";
        const char *parts[4] = {"stage6_fill.vmesh","stage6_fill_chart.i32","stage6_grow.vmesh","stage6_grow_chart.i32"};
        char actual[2048], want_path[2048];
        MeshBinData got, want; MeshBinHeader h;
        memset(&got,0,sizeof got); memset(&want,0,sizeof want); memset(&h,0,sizeof h);
        ves_mkdir(wide);
        uint64_t previous = MeshBin_test_wide_threshold(10);
        int exported = agj_stream_exports(&run,surf,3,wide);
        (void)MeshBin_test_wide_threshold(previous);
        snprintf(actual,sizeof actual,"%s/stage6_filled.vmesh",wide);
        if (exported || MeshBin_header(actual,&h) || !(h.flags & MESH_BIN_FACES_I64) ||
            MeshBin_read_wide_malloc(actual,&got) || MeshBin_read_wide_malloc(path,&want) ||
            got.nv != want.nv || got.nf != want.nf || !got.uv64 || !want.uv64 ||
            memcmp(got.verts,want.verts,3*got.nv*sizeof(float)) ||
            memcmp(got.uv64,want.uv64,2*got.nv*sizeof(double)) ||
            memcmp(got.faces64,want.faces64,3*got.nf*sizeof(int64_t))) fails++;
        MeshBin_dispose(&got); MeshBin_dispose(&want);
        for (int k = 0; k < 4; k++) {
            snprintf(actual,sizeof actual,"%s/%s",wide,parts[k]); snprintf(want_path,sizeof want_path,"%s/%s",expected,parts[k]);
            if (!agj_render_files_equal(actual,want_path)) fails++;
            if (!fails) remove(actual);
        }
        snprintf(actual,sizeof actual,"%s/stage6_filled.vmesh",wide);
        if (!fails) remove(actual);
    }
    for (int bad = 0; bad < 3; bad++) {
        if (bad == 0) fillf[0] = 5;             /* generated preflight refusal */
        if (bad == 1) f0[0] = 4;               /* source failure after open */
        if (bad == 2) charts[0].nv = (size_t)MESH_BIN_MAX_WIDE_NV; /* past the VESMESH2 ceiling: refused while counting */
        if (agj_stream_exports(&run,surf,3,dir) == 0 || !agj_export_test_files_equal(dir,expected)) fails++;
        const char *names[5] = {"stage6_fill.vmesh","stage6_fill_chart.i32","stage6_grow.vmesh","stage6_grow_chart.i32","stage6_filled.vmesh"};
        for (int k = 0; k < 5; k++) {
            snprintf(path,sizeof path,"%s/%s.tmp",dir,names[k]);
            FILE *fp = fopen(path,"rb"); if (fp) { fails++; fclose(fp); }
        }
        fillf[0] = 1; f0[0] = 0; charts[0].nv = 4;
    }
    {
        const char *empty = VES_SELFTEST_DIR "/grow_join_exports_empty";
        ves_mkdir(empty); run.n_charts = 3;
        snprintf(path,sizeof path,"%s/source_only.vmesh",expected);
        if (MeshBin_write_uv64(path,exyz,7,ef,2,euv) || agj_stream_exports(&run,NULL,3,empty)) fails++;
        char actual[2048]; snprintf(actual,sizeof actual,"%s/stage6_filled.vmesh",empty);
        if (!agj_render_files_equal(actual,path)) fails++;
        if (!fails) { remove(actual); remove(path); }
        const char *names[2] = {"stage6_fill","stage6_grow"};
        for (int k = 0; k < 2; k++) {
            snprintf(path,sizeof path,"%s/%s_chart.i32",empty,names[k]);
            FILE *fp = fopen(path,"rb");
            if (!fp) fails++;
            else { if (fgetc(fp) != EOF || ferror(fp)) fails++; fclose(fp); }
            if (!fails) remove(path);
            snprintf(path,sizeof path,"%s/%s.vmesh",empty,names[k]);
            fp = fopen(path,"rb"); if (fp) { fails++; fclose(fp); }
        }
    }
    fprintf(stderr,"[grow join selftest] streamed chart exports: exact five files, orphans, ownership, order and failed-write preservation; %d failure(s)\n",fails);
    if (!fails) {
        const char *names[5] = {"stage6_fill.vmesh","stage6_fill_chart.i32","stage6_grow.vmesh","stage6_grow_chart.i32","stage6_filled.vmesh"};
        for (int k = 0; k < 5; k++) {
            snprintf(path,sizeof path,"%s/%s",dir,names[k]); remove(path);
            snprintf(path,sizeof path,"%s/%s",expected,names[k]); remove(path);
        }
    }
    return fails;
}
