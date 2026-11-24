/* The final display selection of a grown ribbon (2026-10-26, the user: a 2,000 vox^2 minimum at the final export, on
 * the delivered pieces only). A grow-join export (asm_export_stream.inc) keeps every piece through attachment; this
 * case reads its render mesh stage6_filled.vmesh (registered source charts in chart order, then the fill, then the
 * growth), labels every vertex with its chart (stage6_repaired_chart.i32, stage6_fill_chart.i32, stage6_grow_chart.i32
 * end to end) and every chart with its final region (region_pack.csv: chart -> protected_region), sums each region's
 * delivered 3-D area (source, fill and growth faces), and writes the render mesh without the regions under the
 * minimum: out_dir/stage6_filled.vmesh (+ _chart.i32) and display_select.json. Every kept face and vertex keeps its
 * coordinates; the layout records (stage6_repaired.*, region_pack.csv) stay complete beside it. Any vertex whose chart
 * has no region is refused, as is a render mesh whose source part disagrees with stage6_repaired.vmesh. */

static long long ads_file_bytes(const char *path)
{
    FILE *fp = fopen(path, "rb"); if (!fp) return -1;
    long long n = -1;
#ifdef _WIN32
    if (!_fseeki64(fp, 0, SEEK_END)) n = _ftelli64(fp);
#else
    if (!fseeko(fp, 0, SEEK_END)) n = (long long)ftello(fp);
#endif
    fclose(fp); return n;
}

static int ads_seek(FILE *fp, uint64_t offset)
{
#ifdef _WIN32
    return _fseeki64(fp, (long long)offset, SEEK_SET);
#else
    return fseeko(fp, (off_t)offset, SEEK_SET);
#endif
}

/* n int32 labels from a file of exactly 4n bytes into dst */
static int ads_read_labels(const char *path, int32_t *dst, size_t n)
{
    if (ads_file_bytes(path) != (long long)(n*sizeof *dst)) return -1;
    if (!n) return 0;
    FILE *fp = fopen(path, "rb"); if (!fp) return -1;
    int ok = fread(dst, sizeof *dst, n, fp) == n;
    if (fclose(fp)) ok = 0;
    return ok ? 0 : -1;
}

/* region_pack.csv -> region_of[chart] (-1 = no row); *n = the map's length */
static int ads_region_map(const char *path, int32_t **region_of, size_t *n)
{
    *region_of = NULL; *n = 0;
    FILE *fp = fopen(path, "rb"); if (!fp) return -1;
    char line[8192]; int rc = -1, col_chart = -1, col_region = -1; size_t cap = 0;
    if (!fgets(line, sizeof line, fp)) goto done;
    {
        int k = 0; char *s = line;
        while (s) {
            char *e = strpbrk(s, ",\r\n"); size_t len = e ? (size_t)(e-s) : strlen(s);
            if (len == 5 && !strncmp(s, "chart", 5)) col_chart = k;
            if (len == 16 && !strncmp(s, "protected_region", 16)) col_region = k;
            k++; s = e && *e == ',' ? e+1 : NULL;
        }
    }
    if (col_chart < 0 || col_region < 0) goto done;
    while (fgets(line, sizeof line, fp)) {
        long long chart = -1, region = -1; int k = 0; char *s = line;
        if (line[0] == '\r' || line[0] == '\n' || !line[0]) continue;
        while (s) {
            if (k == col_chart || k == col_region) {
                char *end = NULL; long long v = strtoll(s, &end, 10);
                if (end == s || (*end != ',' && *end != '\r' && *end != '\n' && *end)) goto done;
                if (k == col_chart) chart = v; else region = v;
            }
            char *e = strchr(s, ','); k++; s = e ? e+1 : NULL;
        }
        if (chart < 0 || region < 0 || chart > INT32_MAX || region > INT32_MAX) goto done;
        if ((size_t)chart >= cap) {
            size_t next = cap ? cap : 1024; while (next <= (size_t)chart) next *= 2;
            int32_t *grown = realloc(*region_of, next*sizeof *grown); if (!grown) goto done;
            for (size_t i = cap; i < next; i++) grown[i] = -1;
            *region_of = grown; cap = next;
        }
        if ((*region_of)[chart] >= 0 && (*region_of)[chart] != (int32_t)region) goto done;   /* one region per chart */
        (*region_of)[chart] = (int32_t)region;
        if ((size_t)chart+1 > *n) *n = (size_t)chart+1;
    }
    rc = ferror(fp) ? -1 : 0;
done:
    fclose(fp);
    if (rc) { free(*region_of); *region_of = NULL; *n = 0; }
    return rc;
}

/* the render mesh's source part must be stage6_repaired.vmesh, vertex for vertex: up to 4096 evenly spaced samples */
static int ads_source_agrees(const char *repaired, const MeshBinHeader *h, const MeshBinData *m)
{
    FILE *fp = fopen(repaired, "rb"); if (!fp) return -1;
    int ok = 1; size_t n = (size_t)h->nv, step = n > 4096 ? n/4096 : 1;
    for (size_t v = 0; v < n && ok; v += step) {
        float p[3];
        ok = !ads_seek(fp, h->vertices_offset + (uint64_t)v*sizeof p) && fread(p, sizeof p, 1, fp) == 1 &&
             !memcmp(p, m->verts+3*v, sizeof p);
    }
    if (fclose(fp)) ok = 0;
    return ok ? 0 : -1;
}

typedef struct AdsSourceCount {
    size_t vertices, faces, rendered_vertices, rendered_faces;
} AdsSourceCount;

/* Count original material before compaction. Generated fill/growth carries
 * source chart labels too, so counting labels in the final mesh would conceal
 * a missing source chart behind a later crack fill. */
static int ads_source_coverage(const char *out_dir, const MeshBinData *mesh, size_t nv, size_t nf,
                               const int32_t *chart, const int32_t *region, size_t nc,
                               const uint8_t *keep)
{
    if (nv > mesh->nv || nf > mesh->nf) return -1;
    AdsSourceCount *counts = calloc(nc ? nc : 1, sizeof *counts);
    uint8_t *used = calloc(nv ? nv : 1, 1);
    if (!counts || !used) { free(counts); free(used); return -1; }
    int rc = -1;
    for (size_t v = 0; v < nv; v++) {
        int32_t c = chart[v];
        if (c < 0 || (size_t)c >= nc || region[c] < 0) goto done;
        counts[c].vertices++;
    }
    for (size_t f = 0; f < nf; f++) {
        const int32_t *t = mesh->faces + 3*f;
        for (int k = 0; k < 3; k++) if (t[k] < 0 || (size_t)t[k] >= nv) goto done;
        int32_t c = chart[t[0]];
        if (chart[t[1]] != c || chart[t[2]] != c) goto done;
        counts[c].faces++;
        if (keep[region[c]]) {
            counts[c].rendered_faces++;
            for (int k = 0; k < 3; k++) used[t[k]] = 1;
        }
    }
    for (size_t v = 0; v < nv; v++) if (used[v]) counts[chart[v]].rendered_vertices++;
    char path[2048];
    if (snprintf(path, sizeof path, "%s/display_source_coverage.csv", out_dir) >= (int)sizeof path) goto done;
    FILE *fp = fopen(path, "wb");
    if (!fp) goto done;
    int okay = fputs("chart,protected_region,source_vertices,rendered_source_vertices,source_faces,rendered_source_faces\n", fp) >= 0;
    size_t lost = 0, lost_faces = 0;
    for (size_t c = 0; c < nc; c++) if (counts[c].vertices || counts[c].faces) {
        const AdsSourceCount *s = counts+c;
        if (fprintf(fp, "%zu,%d,%zu,%zu,%zu,%zu\n", c, region[c], s->vertices, s->rendered_vertices,
                    s->faces, s->rendered_faces) < 0) okay = 0;
        lost += s->faces > 0 && s->rendered_faces == 0;
        lost_faces += s->faces-s->rendered_faces;
    }
    if (fclose(fp)) okay = 0;
    if (okay) {
        fprintf(stderr, "[display select] source coverage: %zu original charts / %zu faces omitted; generated material is counted separately\n", lost, lost_faces);
        rc = 0;
    }
done:
    free(counts); free(used); return rc;
}

int AsmRepair_display_select_case(const char *dir, double minimum, const char *out_dir)
{
    if (!dir || !out_dir || !(minimum >= 0) || !isfinite(minimum)) return -1;
    double started = ves_clock_sec();
    char path[2048], repaired[2048]; int rc = -1;
    MeshBinData m = {0}; MeshBinHeader hr, hp;
    int32_t *lab = NULL, *region_of = NULL, *map = NULL; double *area = NULL; uint8_t *keep = NULL;
    size_t n_map = 0, n_regions = 0;
    snprintf(path, sizeof path, "%s/stage6_filled.vmesh", dir);
    snprintf(repaired, sizeof repaired, "%s/stage6_repaired.vmesh", dir);
    if (MeshBin_header(path, &hr) || MeshBin_header(repaired, &hp)) {
        fprintf(stderr, "[display select] %s needs a complete stage6_filled.vmesh and stage6_repaired.vmesh\n", dir); goto done;
    }
    if (!(hr.flags & MESH_BIN_UV_F64) || hr.nv > (uint64_t)INT32_MAX) { fprintf(stderr, "[display select] the render mesh is not a uv64 mesh under 2^31 vertices\n"); goto done; }
    long long fill_bytes, grow_bytes;
    {
        char p2[2048];
        snprintf(p2, sizeof p2, "%s/stage6_fill_chart.i32", dir); fill_bytes = ads_file_bytes(p2);
        snprintf(p2, sizeof p2, "%s/stage6_grow_chart.i32", dir); grow_bytes = ads_file_bytes(p2);
    }
    if (fill_bytes < 0 || grow_bytes < 0 || fill_bytes % 4 || grow_bytes % 4) { fprintf(stderr, "[display select] the fill/growth chart labels are missing\n"); goto done; }
    size_t nv = (size_t)hr.nv, n_src = (size_t)hp.nv, n_fill = (size_t)fill_bytes/4, n_grow = (size_t)grow_bytes/4;
    if (n_src+n_fill+n_grow != nv) {
        fprintf(stderr, "[display select] %zu render vertices != %zu source + %zu fill + %zu growth: refused\n", nv, n_src, n_fill, n_grow); goto done;
    }
    lab = malloc((nv ? nv : 1)*sizeof *lab); if (!lab) goto done;
    snprintf(path, sizeof path, "%s/stage6_repaired_chart.i32", dir); if (ads_read_labels(path, lab, n_src)) goto done;
    snprintf(path, sizeof path, "%s/stage6_fill_chart.i32", dir); if (ads_read_labels(path, lab+n_src, n_fill)) goto done;
    snprintf(path, sizeof path, "%s/stage6_grow_chart.i32", dir); if (ads_read_labels(path, lab+n_src+n_fill, n_grow)) goto done;
    snprintf(path, sizeof path, "%s/region_pack.csv", dir);
    if (ads_region_map(path, &region_of, &n_map)) { fprintf(stderr, "[display select] cannot read %s\n", path); goto done; }
    for (size_t c = 0; c < n_map; c++) if (region_of[c] >= 0 && (size_t)region_of[c]+1 > n_regions) n_regions = (size_t)region_of[c]+1;
    snprintf(path, sizeof path, "%s/stage6_filled.vmesh", dir);
    if (MeshBin_read_precise_malloc(path, &m) || m.nv != nv || !m.uv64) { fprintf(stderr, "[display select] cannot read %s\n", path); goto done; }
    if (ads_source_agrees(repaired, &hp, &m)) { fprintf(stderr, "[display select] the render mesh's source part is not stage6_repaired.vmesh: refused\n"); goto done; }
    /* every vertex -> its region (in place: lab keeps the chart for the output labels, map holds the region) */
    map = malloc((nv ? nv : 1)*sizeof *map); if (!map) goto done;
    size_t unlabelled = 0;
    for (size_t v = 0; v < nv; v++) {
        int32_t c = lab[v];
        map[v] = c >= 0 && (size_t)c < n_map ? region_of[c] : -1;
        unlabelled += map[v] < 0;
    }
    if (unlabelled) { fprintf(stderr, "[display select] %zu vertices whose chart has no region in region_pack.csv: refused\n", unlabelled); goto done; }
    area = calloc(n_regions ? n_regions : 1, sizeof *area); keep = calloc(n_regions ? n_regions : 1, 1);
    uint8_t *present = calloc(n_regions ? n_regions : 1, 1);
    if (!area || !keep || !present) { free(present); goto done; }
    size_t cross = 0;
    for (size_t f = 0; f < m.nf; f++) {
        const int32_t *t = m.faces+3*f; int32_t r = map[t[0]];
        cross += map[t[1]] != r || map[t[2]] != r;
        const float *a = m.verts+3*(size_t)t[0], *b = m.verts+3*(size_t)t[1], *c = m.verts+3*(size_t)t[2];
        double e1[3] = {(double)b[0]-a[0], (double)b[1]-a[1], (double)b[2]-a[2]}, e2[3] = {(double)c[0]-a[0], (double)c[1]-a[1], (double)c[2]-a[2]};
        double x = e1[1]*e2[2]-e1[2]*e2[1], y = e1[2]*e2[0]-e1[0]*e2[2], z = e1[0]*e2[1]-e1[1]*e2[0];
        area[r] += .5*sqrt(x*x+y*y+z*z); present[r] = 1;
    }
    size_t pieces = 0, kept = 0; double kept_area = 0, dropped_area = 0;
    for (size_t r = 0; r < n_regions; r++) if (present[r]) {
        pieces++; keep[r] = area[r] >= minimum;
        if (keep[r]) { kept++; kept_area += area[r]; } else dropped_area += area[r];
    }
    free(present);
    ves_mkdir(out_dir);
    if (ads_source_coverage(out_dir, &m, n_src, (size_t)hp.nf, lab, region_of, n_map, keep)) {
        fprintf(stderr, "[display select] cannot audit original source coverage: refused\n"); goto done;
    }
    /* compact: a face stays with its first vertex's region; a vertex stays when a kept face uses it */
    size_t nf_out = 0, nv_out = 0;
    for (size_t f = 0; f < m.nf; f++) if (keep[map[m.faces[3*f]]]) {
        if (nf_out != f) memcpy(m.faces+3*nf_out, m.faces+3*f, 3*sizeof *m.faces);
        nf_out++;
    }
    for (size_t v = 0; v < nv; v++) map[v] = -1;
    for (size_t i = 0; i < 3*nf_out; i++) map[m.faces[i]] = 0;
    for (size_t v = 0; v < nv; v++) if (map[v] == 0) {
        map[v] = (int32_t)nv_out;
        if (nv_out != v) { memcpy(m.verts+3*nv_out, m.verts+3*v, 3*sizeof *m.verts); memcpy(m.uv64+2*nv_out, m.uv64+2*v, 2*sizeof *m.uv64); lab[nv_out] = lab[v]; }
        nv_out++;
    }
    for (size_t i = 0; i < 3*nf_out; i++) m.faces[i] = map[m.faces[i]];
    ves_mkdir(out_dir);
    snprintf(path, sizeof path, "%s/stage6_filled.vmesh", out_dir);
    if (MeshBin_write_uv64(path, m.verts, nv_out, m.faces, nf_out, m.uv64)) { fprintf(stderr, "[display select] cannot write %s\n", path); goto done; }
    snprintf(path, sizeof path, "%s/stage6_filled_chart.i32", out_dir);
    {
        FILE *fp = fopen(path, "wb"); if (!fp) goto done;
        int ok = !nv_out || fwrite(lab, sizeof *lab, nv_out, fp) == nv_out; if (fclose(fp)) ok = 0;
        if (!ok) goto done;
    }
    char jdir[2048], jout[2048]; asv_json_path(dir, jdir, sizeof jdir); asv_json_path(out_dir, jout, sizeof jout);
    snprintf(path, sizeof path, "%s/display_select.json", out_dir);
    {
        FILE *fp = fopen(path, "wb"); if (!fp) goto done;
        int ok = fprintf(fp, "{\"schema\":\"native-display-select-v1\",\"minimum_piece_area\":%.17g,\"selection_applied\":true,"
                         "\"stage\":\"final_display\",\"pieces\":%zu,\"kept\":%zu,\"dropped\":%zu,\"kept_area\":%.17g,"
                         "\"dropped_area\":%.17g,\"faces_in\":%zu,\"faces_out\":%zu,\"vertices_in\":%zu,\"vertices_out\":%zu,"
                         "\"source_vertices\":%zu,\"fill_vertices\":%zu,\"growth_vertices\":%zu,\"cross_region_faces\":%zu,"
                         "\"source_coverage\":\"display_source_coverage.csv\",\"source_coverage_excludes_generated\":true,"
                         "\"review\":\"%s\",\"render_mesh\":\"%s/stage6_filled.vmesh\",\"seconds\":%.3f,"
                         "\"policy\":\"A region (a joined piece with its growth and fill) whose delivered 3-D area is under the "
                         "minimum is not rendered; kept faces keep their coordinates and the layout records stay complete\"}\n",
                         minimum, pieces, kept, pieces-kept, kept_area, dropped_area, m.nf, nf_out, nv, nv_out, n_src, n_fill,
                         n_grow, cross, jdir, jout, ves_clock_sec()-started) >= 0;
        if (fclose(fp)) ok = 0;
        if (!ok) goto done;
    }
    fprintf(stderr, "[display select] %zu of %zu pieces at or above %.1f vox^2 rendered (%.1f vox^2; %.1f vox^2 left out); faces %zu -> %zu, "
                    "vertices %zu -> %zu, %zu faces spanning regions, %.1f s\n", kept, pieces, minimum, kept_area, dropped_area,
            m.nf, nf_out, nv, nv_out, cross, ves_clock_sec()-started);
    rc = 0;
done:
    MeshBin_dispose(&m); free(lab); free(region_of); free(map); free(area); free(keep);
    return rc;
}

/* a 128 vox^2 source quad (chart 0, region 0) with a fill triangle and a 32 vox^2 one (chart 1, region 1) with a growth
 * triangle: minimum 64 renders region 0 only, coordinates intact; a growth label without a region is refused */
static int ads_selftest(void)
{
    char dir[1024], in[1200], out[1300], path[1400], report[4096] = {0}; int bad = 0;
    if (ves_selftest_dir(dir, sizeof dir, "display_select")) return 1;
    snprintf(in, sizeof in, "%s/review", dir); snprintf(out, sizeof out, "%s/review/display", dir); ves_mkdir(in);
    const float src[24] = {0,0,0, 0,0,16, 0,8,16, 0,8,0,  50,0,0, 50,0,8, 50,4,8, 50,4,0};
    const int32_t src_f[12] = {0,1,2, 0,2,3, 4,5,6, 4,6,7};
    const double src_uv[16] = {0,0,16,0,16,8,0,8, 100,0,108,0,108,4,100,4};
    float all[42]; double all_uv[28]; int32_t all_f[18];
    memcpy(all, src, sizeof src); memcpy(all_uv, src_uv, sizeof src_uv); memcpy(all_f, src_f, sizeof src_f);
    const float fill[9] = {0,8,16, 0,10,16, 0,10,18}, grow[9] = {50,4,8, 50,5,8, 50,5,9};
    memcpy(all+24, fill, sizeof fill); memcpy(all+33, grow, sizeof grow);
    for (int k = 0; k < 12; k++) all_uv[16+k] = k;
    const int32_t gen_f[6] = {8,9,10, 11,12,13}; memcpy(all_f+12, gen_f, sizeof gen_f);
    const int32_t lab_src[8] = {0,0,0,0,1,1,1,1}, lab_fill[3] = {0,0,0};
    int32_t lab_grow[3] = {1,1,1};
    snprintf(path, sizeof path, "%s/stage6_repaired.vmesh", in); bad |= MeshBin_write_uv64(path, src, 8, src_f, 4, src_uv) != 0;
    snprintf(path, sizeof path, "%s/stage6_filled.vmesh", in); bad |= MeshBin_write_uv64(path, all, 14, all_f, 6, all_uv) != 0;
    const char *names[3] = {"stage6_repaired_chart.i32", "stage6_fill_chart.i32", "stage6_grow_chart.i32"};
    const int32_t *labels[3] = {lab_src, lab_fill, lab_grow}; size_t counts[3] = {8, 3, 3};
    for (int k = 0; k < 3 && !bad; k++) {
        snprintf(path, sizeof path, "%s/%s", in, names[k]); FILE *fp = fopen(path, "wb");
        bad = !fp || fwrite(labels[k], sizeof *labels[k], counts[k], fp) != counts[k]; if (fp && fclose(fp)) bad = 1;
    }
    snprintf(path, sizeof path, "%s/region_pack.csv", in);
    FILE *csv = fopen(path, "wb");
    bad |= !csv || fprintf(csv, "chart,protected_region,du,dv,origin_u,origin_v,cosine,sine,sequence,approx_turn_lo,approx_turn_hi,source_supported_charts,mirror\n"
                                "0,0,16,8,0,0,1,0,0,0,1,1,0\n1,1,8,4,100,0,1,0,1,0,1,1,0\n") < 0;
    if (csv && fclose(csv)) bad = 1;
    if (!bad) bad = AsmRepair_display_select_case(in, 64, out) != 0;
    if (!bad) {
        MeshBinData m = {0}; snprintf(path, sizeof path, "%s/stage6_filled.vmesh", out);
        bad = MeshBin_read_precise_malloc(path, &m) || m.nv != 7 || m.nf != 3 || !m.uv64 ||
              memcmp(m.verts, src, 12*sizeof *src) || memcmp(m.verts+12, fill, sizeof fill) || memcmp(m.uv64, src_uv, 8*sizeof *src_uv);
        if (!bad) for (size_t i = 0; i < 9; i++) bad |= m.faces[i] != (int32_t[]){0,1,2, 0,2,3, 4,5,6}[i];
        MeshBin_dispose(&m);
        int32_t got[7] = {0}; snprintf(path, sizeof path, "%s/stage6_filled_chart.i32", out);
        bad |= ads_read_labels(path, got, 7) != 0;
        for (int v = 0; v < 7; v++) bad |= got[v] != 0;
        snprintf(path, sizeof path, "%s/display_select.json", out); FILE *fp = fopen(path, "rb");
        if (!fp) bad = 1;
        else { size_t n = fread(report, 1, sizeof report-1, fp); report[n] = 0; if (fclose(fp)) bad = 1; }
        bad |= !strstr(report, "\"pieces\":2,\"kept\":1,\"dropped\":1,") || !strstr(report, "\"cross_region_faces\":0");
        snprintf(path, sizeof path, "%s/display_source_coverage.csv", out);
        fp = fopen(path, "rb");
        if (!fp) bad = 1;
        else { size_t n = fread(report, 1, sizeof report-1, fp); report[n] = 0; if (fclose(fp)) bad = 1; }
        /* The kept fill and the rejected growth cannot count as source faces. */
        bad |= !strstr(report, "0,0,4,4,2,2\n") || !strstr(report, "1,1,4,0,2,0\n");
    }
    if (!bad) {   /* a growth vertex whose chart has no region: refused, nothing written */
        lab_grow[0] = 5; snprintf(path, sizeof path, "%s/stage6_grow_chart.i32", in); FILE *fp = fopen(path, "wb");
        bad = !fp || fwrite(lab_grow, sizeof *lab_grow, 3, fp) != 3; if (fp && fclose(fp)) bad = 1;
        char refused[1400]; snprintf(refused, sizeof refused, "%s/refused", dir);
        if (!bad) bad = AsmRepair_display_select_case(in, 64, refused) == 0;
        snprintf(path, sizeof path, "%s/stage6_filled.vmesh", refused); FILE *none = fopen(path, "rb");
        if (none) { bad = 1; fclose(none); }
    }
    fprintf(stderr, "  display select: only regions at or above the minimum rendered, coordinates intact, unlabelled refused: %s\n",
            bad ? "FAIL" : "ok");
    if (!bad) ves_selftest_clean(dir);
    return bad;
}
