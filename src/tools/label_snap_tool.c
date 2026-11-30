/* ============================================================================
 * label_snap -- the C port of scroll-label-snap's mesh snapper
 * (vendor/scroll-label-snap @ 90de368e; the user, 2026-11-04: "C port first",
 * then a before / after snapped preview for every new close-up; plan
 * output/label_snap_c_port_20261104/PLAN.md).
 *
 *   label_snap --segment <tifxyz> --volume <zarr root> --normals grid|flipped --out <dir>
 *              [--name <name>] [--threads N]
 *       snap_segment.py's run with the PHerc1203 experiment's settings on a
 *       grid of 3-voxel samples: <dir>/<name>_snapped_dense.tifxyz (x/y/z,
 *       snap_shift, snap_confidence, snap_flag, snap_limit, meta.json),
 *       <dir>/label_snap.json (snap_segment.json's summary, the offset's
 *       sample tiles, a log per tile) and <dir>/label_snap.log.
 *   label_snap --closeup <one-voxel tifxyz> --volume <zarr root> --axis <axis.csv> --out <new tifxyz dir>
 *              --work <dir> [--threads N]
 *       a close-up through the snapper as the PHerc1203 experiment ran it:
 *       every 3rd node, the recto side from the axis, the snap, the native
 *       one-voxel transfer -> <out> (refused if it exists); the samples'
 *       snapped surface, label_snap.json, native.json and the log in <work>.
 *   label_snap --tile <dir>
 *       the A/B harness (scripts/ink/label_snap_c_ab.py): one window from
 *       <dir>/tile.json, crop.u8, P.f32, valid.u8 -> <dir>/c_tile.bin with the
 *       per-sample tables (E, S, inside, D, labels) and the window outputs.
 *   label_snap --selftest
 *
 * Threads: --threads, else $VESUVIUS_THREADS (the orchestrator's grant), else
 * half the cores. No tuning flags: every parameter is upstream's default, in
 * pipeline_constants.h (LSNAP_*).
 * ==========================================================================*/

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "common/arena.h"
#include "common/bkflow.h"
#include "common/json_read.h"
#include "common/npy_random.h"
#include "common/pipeline_constants.h"
#include "common/ves_platform.h"
#include "flatten/label_snap.h"
#include "flatten/label_snap_seg.h"
#include "flatten/label_snap_closeup.h"

#define UPSTREAM_REPO   "https://github.com/aqsnyder/scroll-label-snap"
#define UPSTREAM_COMMIT "90de368e3541af8dbea1c0d6711f9d189986ad8f"

static void usage(void)
{
    fprintf(stderr, "usage: label_snap --segment <tifxyz> --volume <zarr root> --normals grid|flipped --out <dir> "
                    "[--name <name>] [--threads N]\n"
                    "       label_snap --closeup <tifxyz> --volume <zarr root> --axis <axis.csv> --out <dir> --work <dir> "
                    "[--threads N]\n"
                    "       label_snap --tile <dir>\n"
                    "       label_snap --selftest\n");
}

static int max_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static int pick_threads(int requested)
{
    const int mx = max_threads();
    int t = requested;
    if (t <= 0) {
        const char *e = getenv("VESUVIUS_THREADS");
        t = e && atoi(e) > 0 ? atoi(e) : (mx > 1 ? mx / 2 : 1);
    }
    if (t > mx) t = mx;
    return t < 1 ? 1 : t;
}

static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        const unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') fprintf(f, "\\%c", ch);
        else if (ch < 0x20) fprintf(f, "\\u%04x", ch);
        else fputc(ch, f);
    }
    fputc('"', f);
}

static void params_json(FILE *f)
{
    fprintf(f, "{\"sigma_ct\": %g, \"spacing\": 3.0, \"t_max\": %g, \"t_step\": %g, \"edge_halfwidth\": %g, "
               "\"smooth_w\": %g, \"max_step\": %g, \"prior_mu\": %g, \"template_weight\": %g, \"border\": %d, "
               "\"convention_reach\": %g, \"inside_penalty\": %g, \"inside_margin\": %g, \"reverse_min\": %g, "
               "\"forward_max\": %g, \"template_follows_offset\": false, \"face_polarity\": false, \"calibrate\": false, "
               "\"stay_bonus\": 0.0, \"tile\": %d, \"overlap\": %d, \"margin\": %d, \"sample_tiles\": %d, \"level\": 0}",
            LSNAP_SIGMA_CT, LSNAP_T_MAX, LSNAP_T_STEP, LSNAP_EDGE_HALF, LSNAP_SMOOTH_W, LSNAP_MAX_STEP, LSNAP_PRIOR_MU,
            LSNAP_TEMPLATE_W, LSNAP_BORDER, LSNAP_CONV_REACH, LSNAP_INSIDE_PENALTY, LSNAP_INSIDE_MARGIN,
            LSNAP_REVERSE_MIN, LSNAP_FORWARD_MAX, LSNAP_TILE, LSNAP_OVERLAP, LSNAP_MARGIN, LSNAP_SAMPLE_TILES);
}

/* ------------------------------------------------------------------ --segment */

static int write_summary(const LabelSnapSeg *S, const char *path, const char *segment, const char *volume,
                         const char *name, double seconds)
{
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    const size_t HW = (size_t)S->H * (size_t)S->W;
    double sum_abs = 0;
    long moved = 0, flagged = 0, at_limit = 0;
    for (size_t i = 0; i < HW; i++) {
        if (!S->vd[i]) continue;
        const double a = fabs((double)S->shift[i]);
        sum_abs += a;
        moved += a >= 1.0;
        flagged += S->flag[i];
        at_limit += S->limit[i];
    }
    const double nd = S->n_dense ? (double)S->n_dense : 1.0;
    double lo = 1e300, hi = -1e300;
    int n_off = 0;
    for (int q = 0; q < S->n_pick; q++)
        if (S->pick_rc[q] == 0) {
            n_off++;
            if (S->pick_off[q] < lo) lo = S->pick_off[q];
            if (S->pick_off[q] > hi) hi = S->pick_off[q];
        }
    fprintf(f, "{\n \"tool\": \"label_snap (C port of scroll-label-snap)\",\n \"upstream\": {\"repo\": \"%s\", \"commit\": \"%s\"},\n",
            UPSTREAM_REPO, UPSTREAM_COMMIT);
    fprintf(f, " \"segment\": ");
    json_str(f, segment);
    fprintf(f, ",\n \"volume\": ");
    json_str(f, volume);
    fprintf(f, ",\n \"level\": 0,\n \"name\": ");
    json_str(f, name);
    fprintf(f, ",\n \"grid\": [%d, %d],\n \"factor\": 1,\n \"fine_factor\": 0,\n \"vertex_spacing\": %.6f,\n \"tiles\": %d,\n",
            S->H, S->W, S->spacing, S->n_wins);
    fprintf(f, " \"convention_offset\": %.17g,\n \"convention_note\": \"median of %d tiles (range %+.2f to %+.2f)\",\n",
            S->c_off, n_off, lo, hi);
    fprintf(f, " \"normal_sign\": %d,\n \"n_dense\": %ld,\n \"mean_abs_shift\": %.9g,\n \"frac_moved_1vox\": %.9g,\n"
               " \"frac_flagged\": %.9g,\n \"frac_at_limit\": %.9g,\n \"minutes\": %.1f,\n \"threads\": %d,\n"
               " \"seconds\": {\"offset\": %.1f, \"tiles\": %.1f, \"total\": %.1f},\n",
            S->normal_sign, S->n_dense, sum_abs / nd, (double)moved / nd, (double)flagged / nd, (double)at_limit / nd,
            seconds / 60.0, S->threads, S->seconds_offset, S->seconds_tiles, seconds);
    fprintf(f, " \"convention\": {\"tiles\": [");
    for (int q = 0; q < S->n_pick; q++) fprintf(f, "%s%lld", q ? ", " : "", (long long)S->pick[q]);
    fprintf(f, "], \"offsets\": [");
    for (int q = 0; q < S->n_pick; q++) {
        if (S->pick_rc[q] == 0) fprintf(f, "%s%.17g", q ? ", " : "", S->pick_off[q]);
        else fprintf(f, "%snull", q ? ", " : "");
    }
    fprintf(f, "], \"errors\": [");
    for (int q = 0; q < S->n_pick; q++)
        fprintf(f, "%s%s", q ? ", " : "", S->pick_rc[q] == 0 ? "null" : S->pick_rc[q] > 0 ? "\"no samples in this tile\""
                                                                                           : "\"failed\"");
    fprintf(f, "], \"median\": %.17g},\n \"tiles_failed\": [", S->c_off);
    int first = 1;
    for (int k = 0; k < S->n_wins; k++) {
        const LabelSnapWin *w = &S->wins[k];
        if (!w->status) continue;
        fprintf(f, "%s\n  {\"window\": [%d, %d, %d, %d], \"error\": ", first ? "" : ",", w->r0, w->r1, w->c0, w->c1);
        json_str(f, w->error);
        fprintf(f, "}");
        first = 0;
    }
    fprintf(f, "%s],\n \"params\": ", first ? "" : "\n ");
    params_json(f);
    fprintf(f, ",\n \"tile_logs\": [");
    for (int k = 0; k < S->n_wins; k++) {
        const LabelSnapWin *w = &S->wins[k];
        fprintf(f, "%s\n  {\"window\": [%d, %d, %d, %d], \"crop\": [%d, %d, %d], \"lo\": [%ld, %ld, %ld], \"snap_s\": %.2f, "
                   "\"mean_abs_shift\": %.9g, \"frac_at_limit\": %.9g, \"frac_flagged\": %.9g, \"own_offset\": %.9g, "
                   "\"edge_scale\": %.9g, \"n_dense\": %ld, \"n_movable\": %ld, \"blocks_smoothed\": %ld, "
                   "\"blocks_total\": %ld, \"status\": %d}",
                k ? "," : "", w->r0, w->r1, w->c0, w->c1, w->dims[0], w->dims[1], w->dims[2], w->lo[0], w->lo[1], w->lo[2],
                w->seconds, w->mean_abs_shift, w->frac_at_limit, w->frac_flagged, w->own_offset, w->scale, w->n_dense,
                w->n_movable, w->blocks_smoothed, w->blocks_total, w->status);
    }
    fprintf(f, "\n ]\n}\n");
    return fclose(f) == 0 ? 0 : -1;
}

/* a line to stdout and the log file */
static FILE *g_log;

static int run_segment(const char *segment, const char *volume, int sign, const char *out, const char *name, int threads)
{
    const double t0 = ves_clock_sec();
    ves_mkdir(out);
    char path[1200];
    snprintf(path, sizeof path, "%s/label_snap.log", out);
    g_log = fopen(path, "w");
    FILE *log = g_log ? g_log : stdout;
    fprintf(log, "[label_snap] segment %s\n[label_snap] volume %s\n[label_snap] recto = %s normal; out %s/%s_snapped_dense.tifxyz\n",
            segment, volume, sign > 0 ? "grid" : "flipped", out, name);
    Arena_T arena = Arena_new();
    float *P = NULL;
    uint8_t *valid = NULL;
    int H = 0, W = 0;
    char *meta = NULL;
    int rc = 1;
    LabelSnapVol vol;
    memset(&vol, 0, sizeof vol);
    if (LabelSnapSeg_read_tifxyz(arena, segment, &P, &valid, &H, &W, &meta) != 0) goto done;
    if (LabelSnapSeg_open_zarr(&vol, volume, threads) != 0) goto done;
    fprintf(log, "[label_snap] scan level 0: shape %ld x %ld x %ld\n", vol.shape[0], vol.shape[1], vol.shape[2]);
    fflush(log);
    LabelSnapSeg S;
    if (LabelSnapSeg_run(arena, &S, P, valid, H, W, sign, &vol, threads, log) != 0) goto done;
    char prov[1024];
    snprintf(prov, sizeof prov, "{\"tool\": \"label_snap\", \"upstream_commit\": \"%s\", \"convention_offset\": %.17g, "
             "\"normal_sign\": %d, \"factor\": 1}", UPSTREAM_COMMIT, S.c_off, sign);
    if (LabelSnapSeg_write_dense(&S, out, name, meta, prov) != 0) {
        fprintf(stderr, "label_snap: writing %s/%s_snapped_dense.tifxyz failed\n", out, name);
        goto done;
    }
    const double secs = ves_clock_sec() - t0;
    snprintf(path, sizeof path, "%s/label_snap.json", out);
    if (write_summary(&S, path, segment, volume, name, secs) != 0) {
        fprintf(stderr, "label_snap: writing %s failed\n", path);
        goto done;
    }
    double sum_abs = 0;
    long moved = 0;
    for (size_t i = 0; i < (size_t)H * (size_t)W; i++)
        if (S.vd[i]) {
            sum_abs += fabs((double)S.shift[i]);
            moved += fabs((double)S.shift[i]) >= 1.0;
        }
    fprintf(log, "[label_snap] done: %ld samples, mean |shift| %.2f, moved >= 1 voxel %.0f%%, %ld of %d tiles failed, "
                 "%ld without movable samples, %.1f min -> %s\n", S.n_dense, S.n_dense ? sum_abs / (double)S.n_dense : 0.0,
            S.n_dense ? 100.0 * (double)moved / (double)S.n_dense : 0.0, S.n_failed, S.n_wins, S.n_no_movable, secs / 60.0, out);
    rc = 0;
done:
    if (vol.ctx) LabelSnapSeg_close_zarr(&vol);
    free(meta);
    Arena_dispose(&arena);
    if (g_log) {
        fclose(g_log);
        g_log = NULL;
    }
    return rc;
}

/* ------------------------------------------------------------------ --tile (the A/B harness) */

typedef struct {
    const uint8_t *v;
    long lo[3];
    int dims[3];
} TileCrop;

static int tile_box(void *ctx, const long *zs, int nz, const long *ys, int ny, const long *xs, int nx, uint8_t *out)
{
    const TileCrop *m = (const TileCrop *)ctx;
    for (int a = 0; a < nz; a++)
        for (int b = 0; b < ny; b++)
            for (int c = 0; c < nx; c++) {
                const long z = zs[a] - m->lo[0], y = ys[b] - m->lo[1], x = xs[c] - m->lo[2];
                if (z < 0 || y < 0 || x < 0 || z >= m->dims[0] || y >= m->dims[1] || x >= m->dims[2]) return -1;
                out[((size_t)a * (size_t)ny + (size_t)b) * (size_t)nx + (size_t)c] =
                    m->v[((size_t)z * (size_t)m->dims[1] + (size_t)y) * (size_t)m->dims[2] + (size_t)x];
            }
    return 0;
}

static void *read_bin(const char *path, size_t n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    void *p = malloc(n ? n : 1);
    if (p && fread(p, 1, n, f) != n) {
        free(p);
        p = NULL;
    }
    fclose(f);
    return p;
}

static int run_tile(const char *dir)
{
    char path[1200];
    Arena_T arena = Arena_new();
    snprintf(path, sizeof path, "%s/tile.json", dir);
    const char *err = NULL;
    const JsonValue *j = Json_parse_file(arena, path, &err);
    if (!j) {
        fprintf(stderr, "label_snap: %s: %s\n", path, err ? err : "unreadable");
        Arena_dispose(&arena);
        return 1;
    }
    const int H = (int)Json_member_long(j, "H", 0), W = (int)Json_member_long(j, "W", 0);
    const int sign = (int)Json_member_long(j, "sign", 0);
    const double c_off = Json_member_double(j, "c_off", 0);
    TileCrop tc;
    const JsonValue *lo = Json_object_get(j, "lo"), *dims = Json_object_get(j, "dims");
    for (int d = 0; d < 3; d++) {
        tc.lo[d] = Json_as_long(Json_array_get(lo, (size_t)d), 0);
        tc.dims[d] = (int)Json_as_long(Json_array_get(dims, (size_t)d), 0);
    }
    const size_t nv = (size_t)tc.dims[0] * (size_t)tc.dims[1] * (size_t)tc.dims[2], HW = (size_t)H * (size_t)W;
    snprintf(path, sizeof path, "%s/crop.u8", dir);
    uint8_t *crop = (uint8_t *)read_bin(path, nv);
    snprintf(path, sizeof path, "%s/P.f32", dir);
    float *P = (float *)read_bin(path, HW * 3 * sizeof(float));
    snprintf(path, sizeof path, "%s/valid.u8", dir);
    uint8_t *valid = (uint8_t *)read_bin(path, HW);
    if (!crop || !P || !valid || H <= 0 || W <= 0 || (sign != 1 && sign != -1)) {
        fprintf(stderr, "label_snap: %s: incomplete tile inputs\n", dir);
        free(crop);
        free(P);
        free(valid);
        Arena_dispose(&arena);
        return 1;
    }
    tc.v = crop;
    LabelSnapCrop lc = {tile_box, &tc, {tc.lo[0], tc.lo[1], tc.lo[2]}, {tc.dims[0], tc.dims[1], tc.dims[2]}};
    double toff = 0;
    const double t0 = ves_clock_sec();
    const int rc_off = LabelSnap_tile_offset(arena, &lc, P, valid, H, W, sign, &toff);
    const double t1 = ves_clock_sec();
    LabelSnapTile t;
    LabelSnapDebug dbg;
    const int rc = LabelSnap_tile(arena, &lc, P, valid, H, W, sign, c_off, &t, &dbg);
    const double t2 = ves_clock_sec();
    snprintf(path, sizeof path, "%s/c_tile.bin", dir);
    FILE *f = fopen(path, "wb");
    if (!f) {
        Arena_dispose(&arena);
        return 1;
    }
    const int64_t hdr[10] = {0x31424150414e534cLL, dbg.n, dbg.nt, H, W, rc_off, rc, t.blocks_smoothed, t.blocks_total,
                             t.n_movable};
    const double dh[7] = {toff, t.own_offset, t.scale, dbg.thr, c_off, t1 - t0, t2 - t1};
    fwrite(hdr, sizeof hdr, 1, f);
    fwrite(dh, sizeof dh, 1, f);
    const size_t n = (size_t)dbg.n, nt = (size_t)dbg.nt;
    if (n) {
        fwrite(dbg.where, sizeof(int32_t), n, f);
        fwrite(dbg.E, sizeof(float), n * nt, f);
        fwrite(dbg.S, sizeof(float), n * nt, f);
        fwrite(dbg.inside, 1, n * nt, f);
        fwrite(dbg.movable, 1, n, f);
        fwrite(dbg.rev, 1, n, f);
        fwrite(dbg.D, sizeof(double), n * nt, f);
        fwrite(dbg.labels, sizeof(int32_t), n, f);
    }
    fwrite(t.shift, sizeof(float), HW, f);
    fwrite(t.conf, sizeof(float), HW, f);
    fwrite(t.flag, 1, HW, f);
    fwrite(t.limit, 1, HW, f);
    fwrite(t.valid, 1, HW, f);
    fclose(f);
    printf("label_snap --tile %s: offset rc %d %.4f; tile rc %d, %ld samples (%ld movable), own %.4f, scale %.4f, "
           "thr %.4f; %ld of %ld blocks smoothed; %.2f s + %.2f s\n", dir, rc_off, toff, rc, (long)n, t.n_movable,
           t.own_offset, t.scale, dbg.thr, t.blocks_smoothed, t.blocks_total, t1 - t0, t2 - t1);
    free(crop);
    free(P);
    free(valid);
    Arena_dispose(&arena);
    return rc == 0 ? 0 : 1;
}

/* ------------------------------------------------------------------ main */

int main(int argc, char **argv)
{
    const char *segment = NULL, *volume = NULL, *out = NULL, *name = NULL, *tile = NULL, *closeup = NULL, *axis = NULL;
    const char *work = NULL;
    int sign = 0, threads = 0, selftest = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--selftest")) selftest = 1;
        else if (!strcmp(a, "--segment") && v) segment = argv[++i];
        else if (!strcmp(a, "--volume") && v) volume = argv[++i];
        else if (!strcmp(a, "--out") && v) out = argv[++i];
        else if (!strcmp(a, "--name") && v) name = argv[++i];
        else if (!strcmp(a, "--tile") && v) tile = argv[++i];
        else if (!strcmp(a, "--closeup") && v) closeup = argv[++i];
        else if (!strcmp(a, "--axis") && v) axis = argv[++i];
        else if (!strcmp(a, "--work") && v) work = argv[++i];
        else if (!strcmp(a, "--threads") && v) threads = atoi(argv[++i]);
        else if (!strcmp(a, "--normals") && v) {
            const char *s = argv[++i];
            sign = !strcmp(s, "grid") ? 1 : !strcmp(s, "flipped") ? -1 : 0;
        } else {
            usage();
            return 2;
        }
    }
    if (selftest) {
        int f = 0;
        f += NpyRandom_selftest();
        f += BKFlow_selftest();
        f += LabelSnap_selftest();
        f += LabelSnapSeg_selftest();
        f += LabelSnapCloseup_selftest();
        printf("label_snap selftest: %s\n", f ? "FAILED" : "PASS");
        return f ? 1 : 0;
    }
    if (tile) return run_tile(tile);
    if (closeup) {
        if (!volume || !axis || !out || !work) {
            usage();
            return 2;
        }
        return LabelSnapCloseup_run(closeup, volume, axis, out, work, pick_threads(threads)) == 0 ? 0 : 1;
    }
    if (!segment || !volume || !out || !sign) {
        usage();
        return 2;
    }
    if (!name) {
        /* the segment folder's name without ".tifxyz", as snap_segment's default */
        static char nb[256];
        const char *s = segment + strlen(segment);
        while (s > segment && (s[-1] == '/' || s[-1] == '\\')) s--;
        const char *e = s;
        while (s > segment && s[-1] != '/' && s[-1] != '\\') s--;
        size_t n = (size_t)(e - s) < sizeof nb - 1 ? (size_t)(e - s) : sizeof nb - 1;
        memcpy(nb, s, n);
        nb[n] = 0;
        char *dot = strstr(nb, ".tifxyz");
        if (dot) *dot = 0;
        name = nb;
    }
    return run_segment(segment, volume, sign, out, name, pick_threads(threads));
}
