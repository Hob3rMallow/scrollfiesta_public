/* The render mesh is the same source/fill/growth concatenation as before.
 * Stream those arrays directly; only a source chart without a precise placed
 * field needs temporary UV storage. No combined XYZ/UV/face arrays exist.
 * Totals are counted to the VESMESH2 ceiling (2^40 vertices, 2026-11-28: the
 * user's "a grow-join that can support an entire scroll (64-bit face IDs)");
 * the writer stays VESMESH1 up to INT32_MAX vertices and goes 64-bit past it.
 * Every chunk is one chart's (or one part's) own int32-indexed mesh. */
static int agj_render_add(size_t *nv, size_t *nf, size_t vertices, size_t faces)
{
    if (*nv > (size_t)MESH_BIN_MAX_WIDE_NV || vertices > (size_t)MESH_BIN_MAX_WIDE_NV-*nv || faces > SIZE_MAX-*nf)
        return -1;
    *nv += vertices; *nf += faces;
    return 0;
}

static int agj_write_render(const AsmRun *run, size_t n_source, const AlfOut *fill, const AlfOut *grow, const char *path)
{
    size_t nv = 0, nf = 0, uv_cap = 0;
    double *uv = NULL;
    int rc = -1;
    if (!run || n_source > run->n_charts || !fill || !grow || !path) return -1;
    for (size_t c = 0; c < n_source; c++) if (AsmChart_registered(run->charts+c)) {
        const AsmChart *ch = run->charts+c;
        if (agj_render_add(&nv,&nf,ch->nv,ch->nf)) return -1;
    }
    if (agj_render_add(&nv,&nf,fill->nv,fill->nf) || agj_render_add(&nv,&nf,grow->nv,grow->nf)) return -1;
    Arena_T arena = Arena_new();
    MeshBinStream_T writer = NULL;
    if (MeshBin_stream_open_uv64(arena,path,nv,nf,&writer)) goto done;
    for (size_t c = 0; c < n_source; c++) if (AsmChart_registered(run->charts+c)) {
        const AsmChart *ch = run->charts+c;
        MeshBinData chunk; memset(&chunk,0,sizeof chunk);
        chunk.verts = ch->xyz; chunk.faces = ch->faces;
        chunk.nv = ch->nv; chunk.nf = ch->nf; chunk.uv64 = ch->placed_uv;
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
        if (MeshBin_stream_append(writer,&chunk)) goto done;
    }
    const AlfOut *parts[2] = {fill,grow};
    for (int k = 0; k < 2; k++) {
        const AlfOut *o = parts[k];
        MeshBinData chunk; memset(&chunk,0,sizeof chunk);
        chunk.verts = o->xyz; chunk.faces = o->faces; chunk.uv64 = o->uv;
        chunk.nv = o->nv; chunk.nf = o->nf;
        if (MeshBin_stream_append(writer,&chunk)) goto done;
    }
    if (MeshBin_stream_close(&writer,1)) goto done;
    fprintf(stderr,"[grow join] streamed render: %zu vertices, %zu faces; %.3f MiB UV scratch, %.3f MiB combined arrays avoided\n",
            nv,nf,(double)uv_cap*2*sizeof *uv/1048576.0,((double)nv*28+(double)nf*12)/1048576.0);
    rc = 0;
done:
    if (writer) MeshBin_stream_close(&writer,0);
    free(uv); Arena_dispose(&arena);
    return rc;
}

static int agj_render_files_equal(const char *a, const char *b)
{
    FILE *fa = fopen(a,"rb"), *fb = fopen(b,"rb");
    int same = fa && fb;
    unsigned char x[4096], y[4096];
    while (same) {
        size_t nx = fread(x,1,sizeof x,fa), ny = fread(y,1,sizeof y,fb);
        if (nx != ny || memcmp(x,y,nx) || ferror(fa) || ferror(fb)) { same = 0; break; }
        if (nx == 0) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

static int agj_selftest_render(void)
{
    const char *path = VES_SELFTEST_DIR "/grow_join_render.vmesh";
    const char *expected = VES_SELFTEST_DIR "/grow_join_render_expected.vmesh";
    const char *temporary = VES_SELFTEST_DIR "/grow_join_render.vmesh.tmp";
    int fails = 0;
    ves_mkdir(VES_SELFTEST_DIR);
    float xyz[39], local[6] = {1,2,3,4,5,6};
    for (int k = 0; k < 39; k++) xyz[k] = (float)(k-9)*0.25f;
    double precise[26] = {1e12+0.125,-0.0,2,3,4,5,6,7, 9,-18,7,-16,5,-14,
                          20.125,21,22,23,24,25, 30,31,32,33,34,35};
    int32_t f0[3] = {0,2,3}, reverse[3] = {2,1,0}, forward[3] = {0,1,2};
    int32_t final_faces[12] = {0,2,3, 6,5,4, 7,8,9, 12,11,10};
    AsmChart charts[3]; memset(charts,0,sizeof charts);
    charts[0].xyz = xyz; charts[0].uv = local; charts[0].placed_uv = precise;
    charts[0].nv = 4; charts[0].nf = 1; charts[0].faces = f0;
    charts[0].placed = 1; charts[0].placement_state = ASM_PLACE_ROOT;
    charts[1].xyz = xyz+12; charts[1].uv = local;
    charts[1].nv = 3; charts[1].nf = 1; charts[1].faces = reverse;
    charts[1].placed = 1; charts[1].placement_state = ASM_PLACE_ROOT;
    charts[1].flags = ASM_CHART_MIRROR; charts[1].pose_x = 10; charts[1].pose_y = -20;
    /* An unregistered chart is excluded, even if its count would overflow. */
    charts[2].uv = local; charts[2].nv = SIZE_MAX;
    AsmRun run; memset(&run,0,sizeof run); run.charts = charts; run.n_charts = 3;
    AlfOut fill, grow, empty; memset(&fill,0,sizeof fill); memset(&grow,0,sizeof grow); memset(&empty,0,sizeof empty);
    fill.nv = grow.nv = 3; fill.nf = grow.nf = 1;
    fill.xyz = xyz+21; fill.uv = precise+14; fill.faces = forward;
    grow.xyz = xyz+30; grow.uv = precise+20; grow.faces = reverse;
    /* Exact file comparison includes orphan source vertex 1, precise UVs,
     * signed zero, mirrored rigid placement, part order and index rebasing. */
    if (MeshBin_write_uv64(expected,xyz,13,final_faces,4,precise) ||
        agj_write_render(&run,3,&fill,&grow,path) || !agj_render_files_equal(path,expected)) fails++;
    /* A late invalid chunk must abort its temporary file and retain the
     * already published good result, rather than publish partial geometry. */
    int32_t bad[3] = {0,1,3}; grow.faces = bad;
    if (agj_write_render(&run,3,&fill,&grow,path) == 0 || !agj_render_files_equal(path,expected)) fails++;
    FILE *fp = fopen(temporary,"rb"); if (fp) { fails++; fclose(fp); }
    grow.faces = reverse;
    /* past the VESMESH2 ceiling (2^40 vertices in all): refused while counting, before any output opens */
    fill.nv = (size_t)MESH_BIN_MAX_WIDE_NV;
    if (agj_write_render(&run,3,&fill,&grow,path) == 0 || !agj_render_files_equal(path,expected)) fails++;
    fill.nv = 3;
    charts[0].nf = SIZE_MAX;
    if (agj_write_render(&run,3,&fill,&grow,path) == 0 || !agj_render_files_equal(path,expected)) fails++;
    charts[0].nf = 1;
    if (MeshBin_write_uv64(expected,xyz,7,final_faces,2,precise) ||
        agj_write_render(&run,3,&empty,&empty,path) || !agj_render_files_equal(path,expected)) fails++;
    fprintf(stderr,"[grow join selftest] streamed render: exact bytes, placement, part order, overflow and failed-write preservation; %d failure(s)\n",fails);
    if (!fails) { remove(path); remove(expected); }
    return fails;
}
