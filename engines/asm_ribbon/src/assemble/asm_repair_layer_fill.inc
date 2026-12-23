/* asm_repair_layer_fill.inc -- holes inside assembled pieces (2026-10-20).
 *
 * The user (2026-10-20): "We should also do things about the holes inside the
 * charts."  A piece of a layer assembly is a set of charts in one flattened
 * frame; where the prediction or the mesher left no surface, the piece has a
 * hole, and every bake and reading view shows black there although the
 * papyrus is in the CT.  This step continues the SURFACE across each enclosed
 * hole and lets the CT bake sample it:
 *   1. per piece (charts joined by passing required seams), its charts are
 *      rasterized on a 1-voxel UV grid; each covered node carries the 3-D
 *      point of the face over it (barycentric, from the original vertices);
 *   2. uncovered nodes not reachable from the grid's border are holes
 *      (the trim slits between joined charts included); holes up to
 *      ASM_FILL_MAX_AREA are filled;
 *   3. a hole's 3-D points are the harmonic continuation of its rim (Laplace
 *      on the grid, Dirichlet from the covered neighbours, SOR);
 *   4. every grid cell with a filled corner and all four corners known
 *      becomes two FILL triangles in the piece's own UV frame.
 * The fill is written beside the audited export, never into it:
 * stage6_fill.vmesh (fill only, with the frame's chart id per vertex in
 * stage6_fill_chart.i32) and stage6_filled.vmesh (every registered source
 * face, then the fill) for rendering.  No source face or vertex changes.
 *
 * 2026-10-21 (the user, on the PHerc0358 21^3 annotator sheet: "there seem to
 * be a lot of interior holes on these sheets. we had a surface completion pass
 * already"): the fill ran on the <20 selection only, while the annotator reads
 * the winding ribbon of every piece over the minimum area.  The ribbon export
 * (asv_ribbon_case) now fills its own laid-out pieces the same way, and a
 * piece's grid is bounded only by the fill mesh's int32 vertex ids
 * (ASM_FILL_MAX_NODES): the earlier 2^24-node cap had left the selection's
 * four largest pieces (17-25 M nodes, ~0.7 GB at 29 B a node) unfilled. */

#include "asm_threads.inc"
#include "asm_progress.h"
#include "asm_grow_target_types.inc"   /* (fill mode, 2026-10-24) the target hook's types, before the growth */
#include "asm_piece_grow.inc"

/* (v9t2m) A per-thread arena given back after each piece or group: an arena keeps up to MAX_FREE_CHUNKS released chunks
 * for reuse, and after a giant group's grid (multi-GB chunks) a thread held them to the end of the phase (the worker 21^3
 * v9s run: 562 GiB in round 2).  Nothing an item computes lives in it (each item restores its mark). */
static void alf_arena_renew(Arena_T *a)
{
    /* (2026-10-28, vesuvius-c-22) the worker's next piece or group starts on zeroed memory as from a fresh arena, without a
     * 64 MB chunk malloc'd and freed for it (Arena_reset_zeroed; the rest of the arena still goes back) */
    Arena_reset_zeroed(*a);
}

/* (v9u) The process's memory at a phase boundary, for the run's record: resident now and at its peak (Linux
 * /proc/self/status VmRSS / VmHWM; Windows the working set and its peak) and, on glibc, the bytes malloc holds freed
 * (mallinfo2); then malloc_trim(0) hands those back and the resident size after it is logged too.  glibc keeps freed blocks
 * below its 32 MB mmap threshold in the threads' arenas: the worker 21^3 v9t2m run held 216 GB through round 1's joins and
 * peaked at 335 GB, past what its charts, hash and records hold.  Nothing computed reads any of it. */
#if defined(__GLIBC__)
#include <malloc.h>
#endif
static double alf_mem_resident(double *peak)
{
    double rss = 0; *peak = 0;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) { rss = (double)pmc.WorkingSetSize; *peak = (double)pmc.PeakWorkingSetSize; }
#else
    FILE *fp = fopen("/proc/self/status", "rb"); char line[256];
    if (fp) {
        while (fgets(line, sizeof line, fp)) {
            unsigned long long kb = 0;
            if (sscanf(line, "VmRSS: %llu kB", &kb) == 1) rss = 1024.0*(double)kb;
            else if (sscanf(line, "VmHWM: %llu kB", &kb) == 1) *peak = 1024.0*(double)kb;
        }
        fclose(fp);
    }
#endif
    return rss;
}

static void alf_mem_log(int round, const char *what)
{
    const double G = 1024.0*1024.0*1024.0; double peak = 0, rss = alf_mem_resident(&peak), held = -1, after = rss, t0 = ves_clock_sec();
#if defined(__GLIBC__)
    struct mallinfo2 mi = mallinfo2(); held = (double)mi.fordblks;
    malloc_trim(0);
    double peak2 = 0; after = alf_mem_resident(&peak2);
#endif
    if (held >= 0)
        fprintf(stderr, "[grow join] memory, round %d %s: resident %.1f GiB (peak so far %.1f GiB); malloc held %.1f GiB freed, resident "
                        "%.1f GiB once given back (%.1f s)\n", round, what, rss/G, peak/G, held/G, after/G, ves_clock_sec()-t0);
    else
        fprintf(stderr, "[grow join] memory, round %d %s: resident %.1f GiB (peak so far %.1f GiB)\n", round, what, rss/G, peak/G);
}

#include "asm_memory.inc"

/* (v9w) MEMORY-BUDGETED ADMISSION of a phase's pieces (ASM_GROW_MEM_FRACTION above).  Each piece's need is its grid's
 * estimated working set; a piece is admitted in its order (next == k) when the admitted ones' needs and its own fit the
 * budget, or when none is admitted (a piece past the budget runs alone).  While it waits its thread is PARKED (the pool
 * lends parked cores to the running pieces) and sleeps.  Scheduling only.  (v9x) What a finished piece leaves for the
 * phase's end (its growth record, its fill mesh) stays in the budget's use (alf_budget_leave's kept): the 32^3's round-1
 * records alone are ~90 GB.  "None admitted" counts the RUNNING pieces, so kept bytes never stall the admission. */
#include "asm_budget.inc"

static int alf_grid_dims(const AsmRun *run, const size_t *charts, size_t n, int beyond, int close_trails, size_t *Wp, size_t *Hp,
                         double *u0p, double *v0p, const double *extra_box);

/* (v9w) every piece's grid nodes for a phase (alf_grid_dims with that phase's flags), on the team; (fill mode) the target
 * group's grid covers the target's rect (hook, nullable) */
static int alf_piece_nodes(const AsmRun *run, const double *order, size_t n_roots, const size_t *members, const size_t *first,
                           const size_t *count, int beyond, int close_trails, double *nodes, const AgtHook *hook)
{
    long nr = (long)n_roots, k = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(alf_threads())
    for (k = 0; k < nr; k++) {
        size_t r = (size_t)order[2*k+1], W = 0, H = 0; double u0 = 0, v0 = 0;
        int d = alf_grid_dims(run, members+first[r], count[r], beyond, close_trails, &W, &H, &u0, &v0, hook && r == hook->root ? hook->box : NULL);
        nodes[k] = d > 0 ? (double)W*(double)H : 0;
    }
    return 0;
}

/* (afgw8) every growth piece's footprint estimate: its member charts' 3-D area, vox^2 (= footprint nodes at the grid's
 * 1 vox spacing; piece 3500 of PHerc0175A slab 02's round 2: 56.0 M footprint nodes) */
static void alf_piece_area(const AsmRun *run, const double *order, size_t n_roots, const size_t *members, const size_t *first,
                           const size_t *count, double *area)
{
    long nr = (long)n_roots, k = 0;
#pragma omp parallel for schedule(dynamic, 64) num_threads(alf_threads())
    for (k = 0; k < nr; k++) {
        size_t r = (size_t)order[2*k+1]; double a = 0;
        for (size_t j = 0; j < count[r]; j++) {
            double c = run->charts[members[first[r]+j]].area3d;
            if (isfinite(c) && c > 0) a += c;
        }
        area[k] = a;
    }
}

/* (afgw8) a growth piece's admission need: the grid estimate (v9x) or, when the piece covers much of its grid (a round
 * 2+ joined group), its grid and footprint at the measured costs -- whichever is larger (ASM_GROW_MATERIAL_NODE_BYTES) */
static double alf_grow_need(double grid_nodes, double footprint_nodes)
{
    double old_need = grid_nodes*fmax(ASM_GROW_BYTES_PER_NODE+4.0,ASM_FILL_BYTES_PER_NODE+92.0);
    if (!(footprint_nodes > 0) || !isfinite(footprint_nodes)) return old_need;
    return fmax(old_need, grid_nodes*(double)ASM_GROW_GRID_NODE_BYTES + footprint_nodes*(double)ASM_GROW_MATERIAL_NODE_BYTES);
}

static int alf_grow_need_selftest(void)
{
    int failures = 0;
    double round1 = alf_grow_need(1e8, 8e6), giant = alf_grow_need(17749.0*6850.0, 55980365.0);
    failures += !(round1 == 1e8*124.0);                                   /* ~8% footprint: the v9x estimate unchanged */
    failures += !(giant > 2.0*(17749.0*6850.0*124.0));                    /* piece 3500: more than twice the v9x estimate */
    failures += !(alf_grow_need(1e8, 0) == 1e8*124.0) || !(alf_grow_need(1e8, NAN) == 1e8*124.0);
    fprintf(stderr, "[layer fill selftest] (afgw8) growth need: round-1 piece %.2f GB (the grid estimate), round-2 piece 3500 "
                    "%.2f GB (grid estimate %.2f GB); %d failures\n", round1/1e9, giant/1e9, 17749.0*6850.0*124.0/1e9, failures);
    return failures;
}

static void alf_budget_log(const char *phase, const AlfBudget *b, double available)
{
    const double G = 1024.0*1024.0*1024.0;
    fprintf(stderr, "[piece grow] memory budget (%s): %.1f GiB (%.0f%% of %.1f GiB available at the start); at most %.1f GiB of "
                    "estimated grids and kept results at once (%.1f GiB kept to the phase's end); %zu of %zu pieces waited for admission "
                    "(%.1f s in all; %zu order, %zu capacity waits), %zu ran alone past the budget\n",
            phase, b->budget/G, 100.0*(b->fraction > 0 ? b->fraction : ASM_GROW_MEM_FRACTION), available/G, b->peak_used/G, b->kept/G,
            b->waits, b->admitted, b->waited_s, b->order_waits,b->capacity_waits,b->alone);
    if (b->reserve > 0)
        fprintf(stderr, "[piece grow] (afgw8) measured guard (%s): %zu pieces waited on the measured memory (reserve %.1f GiB; "
                        "lowest available seen %.1f GiB)\n", phase, b->measured_waits, b->reserve/G, b->low_measured/G);
}

/* alf_piece's close_trails (2026-11-02): no closing; the CT-gated closing by ASM_FILL_CLOSE_VOX of the worm trails and
 * bays (the grow-join's rounds after the first); and the final fill, which also bridges what the closing by
 * ASM_FILL_BRIDGE_CLOSE_VOX seals -- GrowPatch's standard, with no CT gate and no size cap there */
enum { ALF_CLOSE_NONE = 0, ALF_CLOSE_TRAILS = 1, ALF_CLOSE_BRIDGE = 2 };

typedef struct AlfStats {
    size_t pieces, holes, holes_filled, holes_too_large, fill_nodes, fill_faces, holes_guarded, guarded_nodes, fill_dropped;
    /* A hole with any accepted nodes keeps the legacy holes_filled count. These
     * outcomes partition all completed fill attempts, including partial fills. */
    size_t holes_complete, holes_partial, holes_unfilled, holes_no_rim, open_nodes;
    size_t guard_other, guard_self;   /* the guard's nodes: over another piece's surface / over the piece's own fold */
    size_t holes_stretched;           /* holes the stretch gate kept open (v7e) */
    size_t holes_dark;                /* holes the CT gate kept open (v8): no papyrus under the membrane */
    size_t holes_frame_unknown, frame_unknown_nodes,holes_signal_unqualified;
    size_t signal_measured,signal_unknown,signal_dark,signal_unsupported,signal_geometry,signal_halvings;
    double signal_max_shift,signal_max_residual;
    double fill_area, open_area, large_area, guarded_area, stretched_area, dark_area, seconds;
    /* (v9o) the fill's time by part (s): wall per piece for the raster (+ outside flood), the closing and the hole loop, the
     * slowest piece; CPU in the holes' SOR, guard and CT gate; holes run on borrowed threads */
    double t_raster, t_close, t_hole_loop, t_piece_max, t_sor, t_guard, t_ct;
    size_t holes_borrowed;
    ApgInner *inner;                  /* (v9o) the pool the holes may borrow from (NULL: none); never summed */
    AgtHook *target;                  /* (fill mode) the target's hook when this piece is the target group; never summed */
    const AgtHook *window;            /* (fill mode) the growth window for every piece (asm_piece_grow.inc); never summed */
} AlfStats;

/* (2026-11-02) the final fill's bridge (ALF_CLOSE_BRIDGE): its filled nodes, those of them over CT the gate would have kept
 * open (dark or unmeasured), the holes it filled nodes of and those past the size cap.  Process totals since
 * alf_bridge_reset, kept outside AlfStats: AlfStats is part of the grow-join checkpoint's header (AgcHeader), whose layout a
 * resume checks (agc_abi), so a bridge engine resumes the checkpoints of the engines before it */
typedef struct AlfBridgeStats { size_t nodes, ungated_nodes, holes, past_cap; } AlfBridgeStats;
static AlfBridgeStats alf_bridge;
static void alf_bridge_reset(void) { memset(&alf_bridge, 0, sizeof alf_bridge); }

static void alf_hole_result(AlfStats *st, size_t nodes, size_t filled, double h)
{
    size_t open = nodes-filled;
    if (filled) {
        st->holes_filled++;
        if (open) st->holes_partial++;
        else st->holes_complete++;
    } else st->holes_unfilled++;
    st->fill_nodes += filled; st->fill_area += (double)filled*h*h;
    st->open_nodes += open; st->open_area += (double)open*h*h;
}

static void alf_stats_add_outcomes(AlfStats *to, const AlfStats *s)
{
    to->holes_complete += s->holes_complete; to->holes_partial += s->holes_partial;
    to->holes_unfilled += s->holes_unfilled; to->holes_no_rim += s->holes_no_rim;
    to->open_nodes += s->open_nodes; to->open_area += s->open_area;
    to->holes_frame_unknown+=s->holes_frame_unknown;to->frame_unknown_nodes+=s->frame_unknown_nodes;
    to->holes_signal_unqualified+=s->holes_signal_unqualified;
    to->signal_measured+=s->signal_measured;to->signal_unknown+=s->signal_unknown;
    to->signal_dark+=s->signal_dark;to->signal_unsupported+=s->signal_unsupported;
    to->signal_geometry+=s->signal_geometry;to->signal_halvings+=s->signal_halvings;
    to->signal_max_shift=fmax(to->signal_max_shift,s->signal_max_shift);
    to->signal_max_residual=fmax(to->signal_max_residual,s->signal_max_residual);
}

/* Both the one-pass fill and grow/join report fill attempts, not a census of
 * openings in the final exported mesh. Later face filtering and later rounds
 * can change the geometry; an opening can be attempted in more than one round. */
static int alf_write_stats(FILE *fp, const AlfStats *st)
{
    return fprintf(fp, "{\"schema\":\"native-layer-fill-v2\","
        "\"accounting\":\"cumulative fill attempts before face filtering and later rounds; holes_filled includes partial fills\","
        "\"pieces\":%zu,\"holes\":%zu,\"holes_filled\":%zu,\"holes_complete\":%zu,\"holes_partial\":%zu,"
        "\"holes_unfilled\":%zu,\"holes_left_open\":%zu,\"fill_area\":%.6f,\"open_area\":%.6f,"
        "\"fill_nodes\":%zu,\"open_nodes\":%zu,\"fill_faces\":%zu,"
        "\"unfilled_reasons\":{\"size\":%zu,\"no_rim\":%zu,\"guard\":%zu,\"stretch\":%zu,\"ct\":%zu,\"frame_unknown\":%zu,\"signal_unqualified\":%zu},"
        "\"frame_unknown_nodes\":%zu,"
        "\"signal_evidence\":{\"measured\":%zu,\"unknown\":%zu,\"observed_dark\":%zu,\"unsupported\":%zu,\"geometry_refused\":%zu,"
        "\"halvings\":%zu,\"max_shift_vox\":%.17g,\"max_residual_vox\":%.17g},"
        "\"bridge\":{\"rule\":\"growpatch_standard_v1\",\"close_vox\":%.17g,\"nodes\":%zu,\"area\":%.6f,"
        "\"nodes_over_dark_or_unmeasured_ct\":%zu,\"holes\":%zu,\"holes_past_size_cap\":%zu},"
        "\"grid_vox\":%.17g,\"max_hole_area\":%.17g,\"seconds\":%.3f}\n",
        st->pieces, st->holes, st->holes_filled, st->holes_complete, st->holes_partial, st->holes_unfilled,
        st->holes_unfilled+st->holes_partial, st->fill_area, st->open_area, st->fill_nodes, st->open_nodes, st->fill_faces,
        st->holes_too_large, st->holes_no_rim, st->holes_guarded, st->holes_stretched, st->holes_dark,
        st->holes_frame_unknown,st->holes_signal_unqualified,st->frame_unknown_nodes,
        st->signal_measured,st->signal_unknown,st->signal_dark,st->signal_unsupported,st->signal_geometry,st->signal_halvings,
        st->signal_max_shift,st->signal_max_residual,
        (double)ASM_FILL_BRIDGE_CLOSE_VOX, alf_bridge.nodes,
        (double)alf_bridge.nodes*(double)ASM_FILL_GRID_VOX*(double)ASM_FILL_GRID_VOX, alf_bridge.ungated_nodes, alf_bridge.holes,
        alf_bridge.past_cap,
        (double)ASM_FILL_GRID_VOX, (double)ASM_FILL_MAX_AREA, st->seconds) >= 0;
}

/* (2026-11-02) one line for the final fill's bridge (ALF_CLOSE_BRIDGE): what GrowPatch's standard filled */
static void alf_bridge_log(const char *tag)
{
    fprintf(stderr, "[%s] bridge (GrowPatch's standard, the user 2026-11-02: every enclosed hole and every gap the %.0f-vox closing "
                    "seals, no CT gate, no size cap; the guard and the stretch gate hold): %zu holes, %zu nodes (%.0f vox^2), %zu of "
                    "them over dark or unmeasured CT, %zu holes past the size cap\n", tag, (double)ASM_FILL_BRIDGE_CLOSE_VOX,
            alf_bridge.holes, alf_bridge.nodes, (double)alf_bridge.nodes*ASM_FILL_GRID_VOX*ASM_FILL_GRID_VOX,
            alf_bridge.ungated_nodes, alf_bridge.past_cap);
}

/* (v9o) the fill's timers and counters of s added to to */
static void alf_stats_add_times(AlfStats *to, const AlfStats *s)
{
    to->t_raster += s->t_raster; to->t_close += s->t_close; to->t_hole_loop += s->t_hole_loop;
    to->t_piece_max = fmax(to->t_piece_max, s->t_piece_max);
    to->t_sor += s->t_sor; to->t_guard += s->t_guard; to->t_ct += s->t_ct; to->holes_borrowed += s->holes_borrowed;
}

/* (v9o) (length, index) pairs: longest first, then by index (a fixed order) */
static int alf_len_desc_cmp(const void *x, const void *y)
{
    const size_t *a = x, *b = y;
    if (a[0] != b[0]) return a[0] < b[0] ? 1 : -1;
    return (a[1] > b[1])-(a[1] < b[1]);
}

/* a node of the fill grid whose position is known for the guard's normal: covered, a hole's, filled */
static int alf_on(uint8_t s) { return s == 1 || s == 3 || s == 4; }

/* the unit normal of the fill grid at node from its neighbours (central where both, one-sided otherwise); 0 ok.  (v10) On a
 * paged grid (asm_grid_pages.inc); the alf_ names below are the same on a plain W x H array (a flat view) */
static int ag_normal(const AgGeo *g, const AgLayer *P, const AgLayer *state, size_t node, double n[3])
{
    size_t i = ag_ci(g, node), j = ag_cj(g, node); double d[2][3];
    for (int axis = 0; axis < 2; axis++) {
        size_t step = axis ? g->Ws : 1, at = axis ? j : i, len = axis ? g->H : g->W;
        int lo = at > 0 && alf_on(ag_u8(state, node-step)), hi = at+1 < len && alf_on(ag_u8(state, node+step));
        size_t a = lo ? node-step : node, b = hi ? node+step : node;
        if (a == b) return -1;
        const float *pb = ag_p3(P, b), *pa = ag_p3(P, a);
        for (int q = 0; q < 3; q++) d[axis][q] = (double)pb[q]-(double)pa[q];
    }
    n[0] = d[0][1]*d[1][2]-d[0][2]*d[1][1]; n[1] = d[0][2]*d[1][0]-d[0][0]*d[1][2]; n[2] = d[0][0]*d[1][1]-d[0][1]*d[1][0];
    double l = sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]); if (!(l > 0)) return -1;
    for (int q = 0; q < 3; q++) n[q] /= l;
    return 0;
}

static int alf_normal(const float *P, const uint8_t *state, size_t W, size_t H, size_t node, double n[3])
{
    AgGeo g; ag_geo_flat(&g, W, H); AgLayer Pl, sl;
    ag_layer_flat(&Pl, &g, (void *)P, 3*sizeof *P); ag_layer_flat(&sl, &g, (void *)state, 1);
    return ag_normal(&g, &Pl, &sl, node, n);
}

/* (v8) the CT's brightest value within ASM_SOLID_CT_REACH_VOX of a grid node along its normal: the papyrus a membrane
 * passes over (or the rim it continues); -1 where the node has no normal */
static double ag_ct_peak_r(ZarrU8 *ct, const AgGeo *g, const AgLayer *P, const AgLayer *state, size_t node, int reach)
{
    double n[3], best = 0;
    if (ag_normal(g, P, state, node, n)) return -1;
    const float *pn = ag_p3(P, node);
    for (int k = -reach; k <= reach; k++) {
        double q[3] = {pn[0]+k*n[0], pn[1]+k*n[1], pn[2]+k*n[2]};
        best = fmax(best, apg_tri(ct, q));
    }
    return best;
}

static double alf_ct_peak_r(ZarrU8 *ct, const float *P, const uint8_t *state, size_t W, size_t H, size_t node, int reach)
{
    AgGeo g; ag_geo_flat(&g, W, H); AgLayer Pl, sl;
    ag_layer_flat(&Pl, &g, (void *)P, 3*sizeof *P); ag_layer_flat(&sl, &g, (void *)state, 1);
    return ag_ct_peak_r(ct, &g, &Pl, &sl, node, reach);
}

static double ag_ct_peak(ZarrU8 *ct, const AgGeo *g, const AgLayer *P, const AgLayer *state, size_t node)
{
    return ag_ct_peak_r(ct, g, P, state, node, (int)ASM_SOLID_CT_REACH_VOX);
}

static int alf_double_cmp(const void *x, const void *y) { double a = *(const double *)x, b = *(const double *)y; return (a > b)-(a < b); }

/* the median CT peak over at most ASM_SOLID_CT_SAMPLES (+1) of n nodes, evenly spaced; scratch holds that many; -1 when
 * none has a normal */
static double ag_ct_median(ZarrU8 *ct, const AgGeo *g, const AgLayer *P, const AgLayer *state, const size_t *nodes, size_t n,
                           double *scratch)
{
    size_t step = n > ASM_SOLID_CT_SAMPLES ? n/ASM_SOLID_CT_SAMPLES : 1, m = 0;
    for (size_t q = 0; q < n && m <= ASM_SOLID_CT_SAMPLES; q += step) {
        double c = ag_ct_peak(ct, g, P, state, nodes[q]); if (c >= 0) scratch[m++] = c;
    }
    if (!m) return -1;
    qsort(scratch, m, sizeof *scratch, alf_double_cmp);
    return scratch[m/2];
}

static double alf_ct_median(ZarrU8 *ct, const float *P, const uint8_t *state, size_t W, size_t H, const size_t *nodes, size_t n,
                            double *scratch)
{
    AgGeo g; ag_geo_flat(&g, W, H); AgLayer Pl, sl;
    ag_layer_flat(&Pl, &g, (void *)P, 3*sizeof *P); ag_layer_flat(&sl, &g, (void *)state, 1);
    return ag_ct_median(ct, &g, &Pl, &sl, nodes, n, scratch);
}

/* the reference: the CT peak's median over the covered nodes (state 1), at most ASM_SOLID_CT_SAMPLES of them; nodes and
 * scratch hold ASM_SOLID_CT_SAMPLES + 2.  (v10) Covered nodes lie on state's own pages only, met in node order */
static double ag_ct_reference(ZarrU8 *ct, const AgGeo *g, const AgLayer *P, const AgLayer *state, size_t *nodes, double *scratch)
{
    size_t n_cov = 0, m = 0, seen = 0;
    for (size_t p = 0; p < g->npages; p++) {
        size_t k0 = 0, n = ag_page_nodes(g, p, &k0); if (!ag_own(state, p)) continue;
        for (size_t t = 0; t < n; t++) n_cov += ag_u8(state, k0+t) == 1;
    }
    if (!n_cov) return -1;
    size_t step = n_cov > ASM_SOLID_CT_SAMPLES ? n_cov/ASM_SOLID_CT_SAMPLES : 1;
    for (size_t p = 0; p < g->npages && m <= ASM_SOLID_CT_SAMPLES; p++) {
        size_t k0 = 0, n = ag_page_nodes(g, p, &k0); if (!ag_own(state, p)) continue;
        for (size_t t = 0; t < n && m <= ASM_SOLID_CT_SAMPLES; t++) if (ag_u8(state, k0+t) == 1 && seen++%step == 0) nodes[m++] = k0+t;
    }
    return ag_ct_median(ct, g, P, state, nodes, m, scratch);
}

static double alf_ct_reference(ZarrU8 *ct, const float *P, const uint8_t *state, size_t W, size_t H, size_t *nodes, double *scratch)
{
    AgGeo g; ag_geo_flat(&g, W, H); AgLayer Pl, sl;
    ag_layer_flat(&Pl, &g, (void *)P, 3*sizeof *P); ag_layer_flat(&sl, &g, (void *)state, 1);
    return ag_ct_reference(ct, &g, &Pl, &sl, nodes, scratch);
}

/* (v9f) The hole's nodes still to span (state hole_s) whose CT AT THE MEMBRANE lies under thr -- no papyrus there -- set to
 * dark_s.  The CT is read on a lattice of the hole's nodes every step grid steps (the peak within
 * ASM_SOLID_CT_NODE_REACH_VOX along the node's normal: v9c's +-3 vox let an opened trail's two sides vouch for the void
 * between them), and a node is dark when the median over the 3 x 3 lattice block around it lies under thr (no single
 * noisy read opens a node).  Every read before any mark, so no normal sees this pass's marks.  The count, or
 * (size_t)-1 on allocation failure. */
static const double alf_ct_node_frac = ASM_SOLID_CT_NODE_FRAC;   /* (v9h) a variable: 0 turns the node gate off */

static int alf_float_cmp(const void *x, const void *y) { float a = *(const float *)x, b = *(const float *)y; return (a > b)-(a < b); }

static size_t ag_dark_nodes(ZarrU8 *ct, const AgGeo *g, const AgLayer *P, AgLayer *state, const size_t *nodes, size_t n,
                            double thr, uint8_t hole_s, uint8_t dark_s, size_t step)
{
    if (!n) return 0;
    if (step < 1) step = 1;
    size_t i0 = SIZE_MAX, i1 = 0, j0 = SIZE_MAX, j1 = 0;
    for (size_t q = 0; q < n; q++) {
        size_t i = ag_ci(g, nodes[q]), j = ag_cj(g, nodes[q]);
        if (i < i0) i0 = i;
        if (i > i1) i1 = i;
        if (j < j0) j0 = j;
        if (j > j1) j1 = j;
    }
    size_t LW = (i1-i0)/step+1, LH = (j1-j0)/step+1;
    float *lv = malloc(LW*LH*sizeof *lv); uint8_t *mark = calloc(n, 1);
    if (!lv || !mark) { free(lv); free(mark); return (size_t)-1; }
    for (size_t k = 0; k < LW*LH; k++) lv[k] = -1;
    for (size_t q = 0; q < n; q++) {
        size_t k = nodes[q], i = ag_ci(g, k), j = ag_cj(g, k);
        if (ag_u8(state, k) != hole_s || (i-i0)%step || (j-j0)%step) continue;
        lv[((j-j0)/step)*LW+(i-i0)/step] = (float)ag_ct_peak_r(ct, g, P, state, k, (int)ASM_SOLID_CT_NODE_REACH_VOX);
    }
    size_t dark = 0;
    for (size_t q = 0; q < n; q++) {
        size_t k = nodes[q], i = ag_ci(g, k), j = ag_cj(g, k); if (ag_u8(state, k) != hole_s) continue;
        long li = (long)((i-i0+step/2)/step), lj = (long)((j-j0+step/2)/step); float v[9]; int m = 0;
        for (long b = lj-1; b <= lj+1; b++) for (long a = li-1; a <= li+1; a++) {
            if (a < 0 || b < 0 || a >= (long)LW || b >= (long)LH) continue;
            float x = lv[(size_t)b*LW+(size_t)a]; if (x >= 0) v[m++] = x;
        }
        if (!m) continue;
        qsort(v, (size_t)m, sizeof *v, alf_float_cmp);
        if (v[m/2] < thr) mark[q] = 1;
    }
    for (size_t q = 0; q < n; q++) if (mark[q]) { ag_set_u8(state, nodes[q], dark_s); dark++; }
    free(lv); free(mark); return dark;
}

static size_t alf_dark_nodes(ZarrU8 *ct, const float *P, uint8_t *state, size_t W, size_t H, const size_t *nodes, size_t n,
                             double thr, uint8_t hole_s, uint8_t dark_s, size_t step)
{
    AgGeo g; ag_geo_flat(&g, W, H); AgLayer Pl, sl;
    ag_layer_flat(&Pl, &g, (void *)P, 3*sizeof *P); ag_layer_flat(&sl, &g, state, 1);
    return ag_dark_nodes(ct, &g, &Pl, &sl, nodes, n, thr, hole_s, dark_s, step);
}

/* (v9c) What of a hole spans: its nodes still hole_s that a 4-way path through such nodes connects to the covered rim
 * (state 1) -- an island the guard's or the dark nodes cut off stays open, no membrane floats free.  Reached nodes get
 * reach_s; returns their count.  queue2 holds n. */
static size_t ag_reach_rim(const AgGeo *g, AgLayer *state, const size_t *nodes, size_t n, uint8_t hole_s, uint8_t reach_s,
                           size_t *queue2)
{
    size_t head = 0, tail = 0, Ws = g->Ws;
    for (size_t q = 0; q < n; q++) {
        size_t k = nodes[q], i = ag_ci(g, k), j = ag_cj(g, k); if (ag_u8(state, k) != hole_s) continue;
        int rim = (i > 0 && ag_u8(state, k-1) == 1) || (i+1 < g->W && ag_u8(state, k+1) == 1) || (j > 0 && ag_u8(state, k-Ws) == 1) ||
                  (j+1 < g->H && ag_u8(state, k+Ws) == 1);
        if (rim) { ag_set_u8(state, k, reach_s); queue2[tail++] = k; }
    }
    while (head < tail) {
        size_t k = queue2[head++], nb[4]; int m = ag_nb4(g, k, nb);
        for (int e = 0; e < m; e++) if (ag_u8(state, nb[e]) == hole_s) { ag_set_u8(state, nb[e], reach_s); queue2[tail++] = nb[e]; }
    }
    return tail;
}

static size_t alf_reach_rim(uint8_t *state, size_t W, size_t H, const size_t *nodes, size_t n, uint8_t hole_s, uint8_t reach_s,
                            size_t *queue2)
{
    AgGeo g; ag_geo_flat(&g, W, H); AgLayer sl;
    ag_layer_flat(&sl, &g, state, 1);
    return ag_reach_rim(&g, &sl, nodes, n, hole_s, reach_s, queue2);
}

/* the CT handle alone, on the caller's own chunk cache (the fill's gate needs no other volume) */
static int alf_ct_clone(const ApgEvidence *src, ApgEvidence *dst)
{
    memset(dst, 0, sizeof *dst);
    if (!src || !src->ct) return 0;
    ZarrU8 *z = calloc(1, sizeof *z);
    if (!z || ZarrU8_clone(z, src->ct)) { free(z); return -1; }
    z->slot_limit = ASM_GROW_EVIDENCE_CACHE_SLOTS;                 /* (v9w) */
    dst->ct = z; return 0;
}

/* (v9p) (node, local id) pairs ordered by node, and the local id of a node among them (-1: not one) */
static int alf_pair_cmp(const void *x, const void *y) { size_t a = *(const size_t *)x, b = *(const size_t *)y; return (a > b)-(a < b); }

static long alf_pair_find(const size_t *sorted, size_t n, size_t node)
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (sorted[2*mid] < node) lo = mid+1; else hi = mid; }
    return lo < n && sorted[2*lo] == node ? (long)sorted[2*lo+1] : -1;
}

/* the states a continuation holds fixed: the hole fill's covered rim (1); the gap fill's footprint (apg_known: 1, 4, 5) */
static const uint8_t alf_held_covered[256] = {[1] = 1};
static const uint8_t alf_held_known[256] = {[1] = 1, [4] = 1, [5] = 1};

/* (v9p) The exact harmonic continuation over a grid's unknown nodes, by one sparse Cholesky (TAUCS, the solver doctrine; it
 * replaces the fill's SOR, ASM_FILL_EXACT).  nodes[0..n): the unknowns; each one's value is the mean of its used
 * 4-neighbours -- held ones (held[state]: Dirichlet, read from P) and other unknowns -- the rest are ignored (no flux), as the
 * SOR's fixed point has it; one with no used neighbour keeps its value, and a 1e-9 pin to the start keeps every system
 * definite.  P (3 a node) holds the held values and receives the unknowns' (their pages its own already).  0 ok; -1
 * allocation or solve failure, P unchanged. */
static int alf_harmonic(const AgGeo *g, AgLayer *P, const AgLayer *state, const uint8_t held[256], const size_t *nodes, size_t n)
{
    if (!n) return 0;
    if (n > (size_t)INT_MAX/4) return -1;
    size_t *sorted = malloc(2*n*sizeof *sorted);
    int *rows = malloc(3*n*sizeof *rows), *cols = malloc(3*n*sizeof *cols);
    double *vals = malloc(3*n*sizeof *vals), *B = malloc(3*n*sizeof *B), *X = malloc(3*n*sizeof *X);
    SparseFactor_T fac = NULL; int rc = -1; size_t nt = 0;
    if (!sorted || !rows || !cols || !vals || !B || !X) goto out;
    for (size_t q = 0; q < n; q++) { sorted[2*q] = nodes[q]; sorted[2*q+1] = q; }
    qsort(sorted, n, 2*sizeof *sorted, alf_pair_cmp);
    for (size_t q = 0; q < n; q++) {
        size_t node = nodes[q], nb[4]; int m = ag_nb4(g, node, nb), used = 0;
        const float *pn = ag_p3(P, node);
        double diag = 1e-9, b[3] = {1e-9*pn[0], 1e-9*pn[1], 1e-9*pn[2]};
        for (int e = 0; e < m; e++) {
            long other = alf_pair_find(sorted, n, nb[e]);
            if (other >= 0) {
                used++; diag += 1;
                if ((size_t)other < q) { rows[nt] = (int)q; cols[nt] = (int)other; vals[nt] = -1; nt++; }
            } else if (held[ag_u8(state, nb[e])]) {
                used++; diag += 1;
                const float *pe = ag_p3(P, nb[e]);
                for (int d = 0; d < 3; d++) b[d] += pe[d];
            }
        }
        if (!used) { diag = 1; for (int d = 0; d < 3; d++) b[d] = pn[d]; }
        rows[nt] = (int)q; cols[nt] = (int)q; vals[nt] = diag; nt++;
        for (int d = 0; d < 3; d++) B[(size_t)d*n+q] = b[d];
    }
    if (Sparse_factor_spd((int)n, (int)nt, rows, cols, vals, &fac) || Sparse_factor_solve_multi(fac, B, X, 3)) goto out;
    for (size_t q = 0; q < 3*n; q++) if (!isfinite(X[q])) goto out;
    for (size_t q = 0; q < n; q++) { float *pq = ag_p3w(P, nodes[q]); for (int d = 0; d < 3; d++) pq[d] = (float)X[(size_t)d*n+q]; }
    rc = 0;
out:
    if (fac) Sparse_factor_free(&fac);
    free(sorted); free(rows); free(cols); free(vals); free(B); free(X);
    return rc;
}

#include "asm_surface_continue.inc"
#include "asm_surface_continue_test.inc"
#include "asm_surface_adapter.inc"
#include "asm_surface_adapter_test.inc"
#include "asm_surface_signal.inc"
#include "asm_surface_signal_test.inc"
#include "asm_growth_gap_surface.inc"

/* (v9o) One hole of alf_piece: its nodes queue[0..tail) (state 3, in the BFS order the loop gave them), rim_chart its
 * rim's first chart -- the area cap, the rim mean and SOR, the guard, the stretch gate, the CT gate (ct NULL: none;
 * ct_ref the piece's papyrus, measured once; ct_vals its scratch), the guard's margin and the reach from the rim, as the
 * loop did them.  Touches only its own nodes (holes are never 4-adjacent); (v10) their pages of P, state and owner are
 * their layers' own already (alf_piece makes them before the holes run in parallel).  0, or -1 on allocation failure. */
static int alf_hole_body(const AgGeo *g, AgLayer *P, AgLayer *state, AgLayer *owner, double u0, double v0, double h,
                         const size_t *queue, size_t tail, int32_t rim_chart, double area_cap, const AgLayer *open20,
                         const ApgHash *hash, int32_t piece, ZarrU8 *ct, double ct_ref, double *ct_vals, AlfStats *st,
                         const AlfSurfaceRefs *surface)
{
    int ct_gate = ct != NULL; const size_t Ws = g->Ws;
    double area = (double)tail*h*h;
    /* (2026-11-02) the final fill's bridge (open20: alf_piece's flood blocked by the bridge closing; NULL: none): a node the
     * border cannot reach without crossing that closing is a BRIDGE node -- it needs no papyrus in the CT under it, and a
     * hole holding one has no size cap (GrowPatch's standard).  Every other gate below holds for it. */
    size_t n_bridge = 0;
    if (open20) for (size_t q = 0; q < tail; q++) n_bridge += (size_t)!ag_u8(open20, queue[q]);
    if (area > area_cap && !n_bridge) { st->holes_too_large++; st->large_area += area; alf_hole_result(st, tail, 0, h); return 0; }
    int past_cap = area > area_cap;
    if (rim_chart < 0) { st->holes_no_rim++; alf_hole_result(st, tail, 0, h); return 0; }   /* left open (state 3) */
    /* Actual source-triangle derivatives preserve the missing tangential
     * direction of a one-sided bay. Held material remains immutable. */
    size_t rim = 0;
    for (size_t q = 0; q < tail; q++) {
        size_t node = queue[q], nb[4]; int m = ag_nb4(g, node, nb);
        for (int k = 0; k < m; k++) rim += ag_u8(state, nb[k]) == 1;
    }
    if (!rim) { st->holes_no_rim++; alf_hole_result(st, tail, 0, h); return 0; }
    double t_part = ves_clock_sec();
    AlfSurfaceStats frame={0};int continued=alf_surface_continue(g,P,state,alf_held_covered,queue,tail,h,surface,&frame);
    if(continued<0)return -1;
    if(continued){
        st->holes_frame_unknown++;st->frame_unknown_nodes+=tail;alf_hole_result(st,tail,0,h);
#pragma omp critical(alf_surface_log)
        fprintf(stderr,"[layer fill frame] piece %d: %zu nodes unqualified; %zu missing rim, %zu singular rim, %zu unseeded, %zu singular frames, %zu orientation failures; source and existing material retained\n",
            piece,tail,frame.rim_missing,frame.rim_singular,frame.unseeded,frame.singular_frames,frame.orientation_failed);
        return 0;
    }
    { double t_now = ves_clock_sec(); st->t_sor += t_now-t_part; t_part = t_now; }
    size_t dark_n=0,signal_open=0;
    uint8_t *ungated=NULL;   /* (2026-11-02) a bridge node over CT the gate would have kept open (dark or unmeasured) */
    if(ct_gate){
        uint8_t *signal=malloc(tail?tail:1);if(!signal)return -1;
        if(n_bridge && !(ungated=calloc(tail,1))){free(signal);return -1;}
        AlfSignalSource evidence={alf_signal_zarr,ct,ct_ref};AlfSignalStats measured;
        int fit=alf_signal_fit(g,P,state,alf_held_covered,queue,tail,h,&evidence,signal,&measured);
        if(fit){free(signal);free(ungated);return -1;}
        size_t gated_open=0;
        for(size_t q=0;q<tail;q++){
            if(signal[q]==ALF_SIGNAL_MEASURED)continue;
            if(n_bridge && !ag_u8(open20,queue[q])){ungated[q]=1;continue;}   /* the bridge: no CT gate */
            if(signal[q]==ALF_SIGNAL_DARK){ag_set_u8(state,queue[q],7);dark_n++;}
            else{ag_set_u8(state,queue[q],9);gated_open++;}
        }
        st->signal_measured+=measured.measured;st->signal_unknown+=measured.unknown;
        st->signal_dark+=measured.dark;st->signal_unsupported+=measured.unsupported;
        st->signal_geometry+=measured.geometry_refused;st->signal_halvings+=measured.halvings;
        st->signal_max_shift=fmax(st->signal_max_shift,measured.max_shift);
        st->signal_max_residual=fmax(st->signal_max_residual,measured.max_residual);
        signal_open=n_bridge?gated_open:measured.unknown+measured.unsupported;
        free(signal);
    }
    {double now=ves_clock_sec();st->t_ct+=now-t_part;t_part=now;}
    /* the guard (v7): no fill over material already shown -- a node within ASM_GROW_OTHER_VOX of another piece's
     * surface (a left-out chart's only off the fill's tangent plane, as the growth absorbs it), or of the piece's own
     * folded past ASM_GROW_SELF_UV, is left open (6 for the moment, then outside), and a hole with more than
     * ASM_FILL_CONFLICT_FRAC of its nodes so stays open whole */
    size_t bad = 0;
    if (hash) for (size_t q = 0; q < tail; q++) {
        size_t node = queue[q]; const float *pn = ag_p3(P, node); double pt[3] = {pn[0], pn[1], pn[2]}, nrm[3];
        if(ag_u8(state,node)!=3)continue;
        int have = ag_normal(g, P, state, node, nrm) == 0;
        int why = apg_hash_conflict_tgt(hash, pt, have ? nrm : NULL, piece, u0+(double)ag_ci(g, node)*h, v0+(double)ag_cj(g, node)*h,
                                        ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, 0, NULL,
                                        st->target && st->target->root == (size_t)piece && st->target->absorb_prov && have ? (double)ASM_TARGET_SAME_SHEET_VOX : 0.0,
                                        NULL);   /* (fill mode) the target's fill passes over foreign provisional material on its sheet */
        if (why) { ag_set_u8(state, node, 6); bad++; if (why == 1) st->guard_other++; else st->guard_self++; }
    }
    { double t_now = ves_clock_sec(); st->t_guard += t_now-t_part; t_part = t_now; }
    if ((double)bad > ASM_FILL_CONFLICT_FRAC*(double)tail) {
        for (size_t q = 0; q < tail; q++) ag_set_u8(state, queue[q], 3);
        st->holes_guarded++; st->guarded_area += area; alf_hole_result(st, tail, 0, h); free(ungated); return 0;
    }
    /* the STRETCH gate (v7e): a membrane that crosses far more papyrus than its layout -- a 3-D step past
     * ASM_FILL_MAX_STRETCH per grid step at more than ASM_FILL_STRETCH_FRAC of its nodes -- bridges points the
     * layout keeps apart (two layers, a fold's two sides): fanned streaks of CT, not papyrus (the 4x5x5's largest
     * fills had sigma down to 0.05).  The hole stays open. */
    {
        size_t stretched = 0;
        for (size_t q = 0; q < tail; q++) {
            size_t node = queue[q], i = ag_ci(g, node), j = ag_cj(g, node); double worst = 0;
            if(ag_u8(state,node)!=3)continue;
            const float *pn = ag_p3(P, node);
            for (int axis = 0; axis < 2; axis++) {
                size_t step = axis ? Ws : 1, at = axis ? j : i, len = axis ? g->H : g->W;
                for (int side = 0; side < 2; side++) {
                    if (side ? at+1 >= len : at == 0) continue;
                    size_t nb = side ? node+step : node-step; uint8_t sb = ag_u8(state, nb);
                    if (!(sb == 1 || sb == 3 || sb == 6)) continue;
                    double e2 = 0; const float *pb = ag_p3(P, nb);
                    for (int d = 0; d < 3; d++) { double e = (double)pb[d]-(double)pn[d]; e2 += e*e; }
                    worst = fmax(worst, sqrt(e2)/h);
                }
            }
            if (worst > ASM_FILL_MAX_STRETCH) stretched++;
        }
        if ((double)stretched > ASM_FILL_STRETCH_FRAC*(double)tail) {
            for (size_t q = 0; q < tail; q++) ag_set_u8(state, queue[q], 3);
            st->holes_stretched++; st->stretched_area += area; alf_hole_result(st, tail, 0, h); free(ungated); return 0;
        }
    }
    (void)ct_vals; /* signal fitting above replaces the no-normal median bypass */
    /* the guarded nodes' margin (v7c): the hole's nodes within ASM_FILL_GUARD_MARGIN grid steps of a guarded one stay
     * open too (rings marked 10, 11, ... for the moment), so no fill face reaches toward the material the guard kept
     * it from */
    int rings = bad ? ASM_FILL_GUARD_MARGIN : 0;
    for (int ring = 0; ring < rings; ring++) {
        uint8_t from = (uint8_t)(ring ? 10+ring-1 : 6), to = (uint8_t)(10+ring);
        for (size_t q = 0; q < tail; q++) {
            size_t node = queue[q], nb[4];
            if (ag_u8(state, node) != 3) continue;
            int m = ag_nb4(g, node, nb);
            for (int k = 0; k < m; k++) if (ag_u8(state, nb[k]) == from) { ag_set_u8(state, node, to); break; }
        }
    }
    size_t *q2 = malloc((tail ? tail : 1)*sizeof *q2); if (!q2) { free(ungated); return -1; }
    size_t reached = ag_reach_rim(g, state, queue, tail, 3, 8, q2);   /* (v9c) the span reaches from the rim */
    free(q2);
    size_t open_n = 0, bridged = 0, bridged_ungated = 0;
    for (size_t q = 0; q < tail; q++) {
        size_t node = queue[q];
        if (ag_u8(state, node) != 8) { ag_set_u8(state, node, 2); open_n++; continue; }
        ag_set_u8(state, node, 4); ag_set_i32(owner, node, rim_chart);
        if (n_bridge && !ag_u8(open20, node)) { bridged++; bridged_ungated += (size_t)(ungated && ungated[q]); }
    }
    free(ungated);
    if (!reached) {
        if(signal_open)st->holes_signal_unqualified++;
        else if (dark_n) { st->holes_dark++; st->dark_area += area; } else { st->holes_guarded++; st->guarded_area += area; }
        alf_hole_result(st, tail, 0, h);
        return 0;
    }
    alf_hole_result(st, tail, tail-open_n, h); st->guarded_nodes += open_n;
    if (bridged) {
#pragma omp critical(alf_bridge_sum)
        { alf_bridge.holes++; alf_bridge.nodes += bridged; alf_bridge.ungated_nodes += bridged_ungated; alf_bridge.past_cap += (size_t)past_cap; }
    }
    return 0;
}

/* One piece: rasterize, find holes, continue the surface, emit fill faces into
 * the growable output arrays (malloc'd, the caller frees). */
typedef struct AlfOut { float *xyz; double *uv; int32_t *faces, *chart; size_t nv, nf, cap_v, cap_f; } AlfOut;

#include "asm_surface_batch.inc"

static int alf_reserve(AlfOut *o, size_t nv, size_t nf)
{
    if (o->nv+nv > (size_t)INT32_MAX) return -1;    /* fill vertex ids are int32 */
    if (o->nv+nv > o->cap_v) {
        size_t cap = o->cap_v ? o->cap_v : 1024; while (cap < o->nv+nv) cap *= 2;
        float *x = realloc(o->xyz, 3*cap*sizeof *x); if (!x) return -1; o->xyz = x;
        double *u = realloc(o->uv, 2*cap*sizeof *u); if (!u) return -1; o->uv = u;
        int32_t *c = realloc(o->chart, cap*sizeof *c); if (!c) return -1; o->chart = c;
        o->cap_v = cap;
    }
    if (o->nf+nf > o->cap_f) {
        size_t cap = o->cap_f ? o->cap_f : 2048; while (cap < o->nf+nf) cap *= 2;
        int32_t *f = realloc(o->faces, 3*cap*sizeof *f); if (!f) return -1; o->faces = f;
        o->cap_f = cap;
    }
    return 0;
}

/* One piece's growth as the growing phase leaves it for the resolution (alf_resolve): every grown node and every held
 * node 8-adjacent to one (the corners of the growth's cells), in grid order.  Arrays malloc'd.  (v9x) A node index as 32
 * bits (a grid holds at most ASM_FILL_MAX_NODES): every piece's record waits for the resolution, 21 B a node, not 25. */
typedef struct ApgGrown {
    size_t W, H, n; double u0, v0, h;
    uint32_t *node; float *xyz; int32_t *owner; uint8_t *state;
    ApgFronts fronts;                       /* v6: the piece's join witnesses from its growth */
    ApgRims rims;                           /* (v11) the rim ledger's rows (grow_rims.csv) */
} ApgGrown;

static void alf_grown_free(ApgGrown *g)
{
    free(g->node); free(g->xyz); free(g->owner); free(g->state); apg_fronts_free(&g->fronts); apg_rims_free(&g->rims); memset(g, 0, sizeof *g);
}

#include "asm_grown_spool.inc"
#include "asm_grown_spool_store.inc"

/* (v11) the per-piece growth record (piece_grow.json "per_piece"): a group's growth and refusals in one round, keyed by
 * its first source chart (region_pack.csv maps a chart to its region).  Appended serially after each growth round. */
typedef struct AlfPieceRec { int32_t chart; int round; size_t grown, candidates, refused[11], ct_band; } AlfPieceRec;
static AlfPieceRec *alf_piece_recs = NULL; static size_t alf_n_piece_recs = 0, alf_cap_piece_recs = 0;

static int alf_piece_rec_push(int32_t chart, int round, const ApgStats *s)
{
    if (alf_n_piece_recs == alf_cap_piece_recs) {
        size_t cap = alf_cap_piece_recs ? 2*alf_cap_piece_recs : 4096; AlfPieceRec *nr = realloc(alf_piece_recs, cap*sizeof *nr);
        if (!nr) return -1; alf_piece_recs = nr; alf_cap_piece_recs = cap;
    }
    AlfPieceRec *r = alf_piece_recs+alf_n_piece_recs++;
    r->chart = chart; r->round = round; r->grown = s->nodes; r->candidates = s->candidates;
    r->refused[0] = s->refused_none; r->refused[1] = s->refused_far; r->refused[2] = s->refused_ambig; r->refused[3] = s->refused_thick;
    r->refused[4] = s->refused_gap; r->refused[5] = s->refused_fibre; r->refused[6] = s->refused_other; r->refused[7] = s->refused_self;
    r->refused[8] = s->refused_stretch; r->refused[9] = s->gap_refused; r->refused[10] = s->refused_ct_fibre; r->ct_band = s->ct_band;
    return 0;
}

static int alf_record_growth(ApgGrown *rec, const AgGeo *g, double u0, double v0, double h, const AgLayer *P, const AgLayer *state,
                             const AgLayer *owner)
{
    const size_t W = g->W, H = g->H;
    ApgRims rims = rec->rims;   /* (v11h) the rim ledger apg_piece filled before this record is made: v11-v11g wiped it here (0 rows) */
    memset(rec, 0, sizeof *rec); rec->W = W; rec->H = H; rec->u0 = u0; rec->v0 = v0; rec->h = h; rec->rims = rims;
    size_t n = 0;
    for (int pass = 0; pass < 2; pass++) {
        size_t at = 0;
        /* (v10) in node order over state's own pages (grown and known nodes lie on no other); the record's node index the
         * dense grid's (j W + i: alf_resolve's) */
        for (size_t p = 0; p < g->npages; p++) {
            size_t k0 = 0, np = ag_page_nodes(g, p, &k0); if (!ag_own(state, p)) continue;
            for (size_t t = 0; t < np; t++) {
                size_t k = k0+t; uint8_t sk = ag_u8(state, k);
                int take = sk == 5;
                long i = (long)ag_ci(g, k), j = (long)ag_cj(g, k);
                if (!take && apg_known(sk)) {
                    for (long dj = -1; dj <= 1 && !take; dj++) for (long di = -1; di <= 1 && !take; di++) {
                        long a = i+di, b = j+dj;
                        if (a >= 0 && b >= 0 && a < (long)W && b < (long)H) take = ag_u8(state, ag_at(g, (size_t)a, (size_t)b)) == 5;
                    }
                }
                if (!take) continue;
                if (pass) {
                    rec->node[at] = (uint32_t)((size_t)j*W+(size_t)i); memcpy(rec->xyz+3*at, ag_p3(P, k), 3*sizeof *rec->xyz);
                    rec->owner[at] = ag_i32(owner, k); rec->state[at] = sk;
                }
                at++;
            }
        }
        if (pass) { rec->n = at; break; }
        n = at;
        if (!n) return 0;
        rec->node = malloc(n*sizeof *rec->node); rec->xyz = malloc(3*n*sizeof *rec->xyz);
        rec->owner = malloc(n*sizeof *rec->owner); rec->state = malloc(n);
        if (!rec->node || !rec->xyz || !rec->owner || !rec->state) { alf_grown_free(rec); return -1; }
    }
    return 0;
}

/* ev (nullable, 2026-10-21): with a probability volume the piece then grows (asm_piece_grow.inc) against the point
 * hash of every laid-out surface and fill (read-only; its own growth goes to local), and its growth is recorded in
 * grown for the resolution, which makes its faces (gst counts); piece = the piece's id in the hash.  out (nullable):
 * where the piece's FILL faces go (the growing phase re-fills a piece the fill phase already emitted). */
/* The fill after the growth (v5b, ASM_GROW_GAP_CLOSE): the post-growth footprint's enclosed holes up to
 * ASM_FILL_MAX_AREA are continued by the fill's own harmonic SOR (ASM_FILL_SOR_*) from the surface all round them (the
 * open strips are the growth's own last level, apg_piece: a harmonic continuation with a free edge bunches its nodes
 * there, 0.27 vox off the grid's spacing in the selftest's comb), and a hole node joins the growth (state 5) where no
 * other piece's surface lies within ASM_GROW_OTHER_VOX of it, none of its own
 * farther than ASM_GROW_SELF_UV in the frame within ASM_GROW_SELF_VOX, no grid edge to a held neighbour is
 * stretched past ASM_GROW_STRETCH, and the F0 profile along its normal does not put the sheet elsewhere (a ridge
 * farther than ASM_GROW_BAND_SNAP_VOX: where a sheet steps, a closing would round its corner at the wrong depth; a gap
 * between fibre bundles shows no ridge at all).  (v10) On the piece's paged grid: the reach flood crosses a page with
 * no node of its own as one block (ag_flood_reach), the scans visit the pages that can matter in node order. */
static int alf_fill_growth(Arena_T arena, const ApgEvidence *ev, const AgGeo *g, AgLayer *P, AgLayer *state, AgLayer *owner,
                           double u0, double v0, double h, const ApgHash *hash, ApgHash *local, int32_t piece, ApgStats *gst,
                           const AlfSurfaceRefs *surface,double ct_ref)
{
    const size_t W = g->W, H = g->H, Ws = g->Ws; int rc = -1;
    Arena_Mark mark = Arena_save(arena);
    const uint8_t z8 = 0, one8 = 1;
    ApgNodes hole, sq; memset(&hole, 0, sizeof hole); memset(&sq, 0, sizeof sq);   /* (v9x) a hole's nodes; the set nodes */
    AgLayer cand, reach, mark2, keep;
    memset(&cand, 0, sizeof cand); memset(&reach, 0, sizeof reach); memset(&mark2, 0, sizeof mark2); memset(&keep, 0, sizeof keep);
    if (ag_layer_init(&cand, g, 1, &z8, NULL) || ag_layer_init(&reach, g, 1, &z8, &one8) || ag_layer_init(&mark2, g, 1, &z8, NULL) ||
        ag_layer_init(&keep, g, 1, &z8, NULL)) goto done;
    /* 1. the enclosed holes: empty nodes the grid border cannot reach through empty nodes, up to the fill's bound */
    if (ag_flood_reach(g, state, &reach)) goto done;
    for (size_t p = 0; p < g->npages; p++) {
        size_t k0 = 0, np = ag_page_nodes(g, p, &k0);
        if (reach.pg[p] == reach.imp[1]) continue;      /* reached whole */
        for (size_t t = 0; t < np; t++) {
            size_t seed = k0+t;
            if (apg_known(ag_u8(state, seed)) || ag_u8(&reach, seed)) continue;
            size_t head = 0; hole.n = 0; ag_set_u8(&reach, seed, 2);
            if (apg_nodes_push(&hole, seed)) goto done;
            while (head < hole.n) {
                size_t k = hole.v[head++], nb[4]; int m = ag_nb4(g, k, nb);
                for (int q = 0; q < m; q++)
                    if (!apg_known(ag_u8(state, nb[q])) && !ag_u8(&reach, nb[q])) { ag_set_u8(&reach, nb[q], 2); if (apg_nodes_push(&hole, nb[q])) goto done; }
            }
            if ((double)hole.n*h*h <= ASM_FILL_MAX_AREA) for (size_t q = 0; q < hole.n; q++) ag_set_u8(&cand, hole.v[q], 1);
        }
    }
    apg_nodes_free(&hole);
    /* 2. the start, breadth-first from the held surface (each node the mean of its set neighbours, its owner theirs),
     *    then the fill's SOR over every candidate set */
    {
        size_t head = 0;
        for (size_t p = 0; p < g->npages; p++) {
            size_t k0 = 0, np = ag_page_nodes(g, p, &k0); if (!ag_own(&cand, p)) continue;
            for (size_t t = 0; t < np; t++) {
                size_t k = k0+t; if (!ag_u8(&cand, k)) continue;
                size_t nb[4]; int m = ag_nb4(g, k, nb), touch = 0;
                for (int q = 0; q < m; q++) touch |= apg_known(ag_u8(state, nb[q]));
                if (touch) { ag_set_u8(&mark2, k, 1); if (apg_nodes_push(&sq, k)) goto done; }
            }
        }
        while (head < sq.n) {
            size_t k = sq.v[head++], nb[4]; int m = ag_nb4(g, k, nb), used = 0; double acc[3] = {0, 0, 0};
            for (int q = 0; q < m; q++) {
                size_t y = nb[q];
                if (apg_known(ag_u8(state, y)) || ag_u8(&mark2, y) == 2) {
                    const float *py = ag_p3(P, y);
                    for (int d = 0; d < 3; d++) acc[d] += py[d];
                    if (ag_i32(owner, k) < 0 && ag_i32(owner, y) >= 0) ag_set_i32(owner, k, ag_i32(owner, y));
                    used++;
                } else if (ag_u8(&cand, y) && !ag_u8(&mark2, y)) { ag_set_u8(&mark2, y, 1); if (apg_nodes_push(&sq, y)) goto done; }
            }
            if (!used) continue;
            float *pk = ag_p3w(P, k);
            for (int d = 0; d < 3; d++) pk[d] = (float)(acc[d]/used);
            ag_set_u8(&mark2, k, 2);
        }
    }
    size_t n_set = sq.n; const size_t *queue = sq.v;   /* (v9x) the set nodes, in the order they were queued */
    if(alf_growth_continue(ev,g,P,state,&cand,&mark2,queue,n_set,u0,v0,h,ct_ref,surface,piece,gst))goto done;
    /* 3. the guards on the continued surface, then the commit (decided on the held surface alone) */
    for (size_t q = 0; q < n_set; q++) {
        size_t k = queue[q], nb[4]; uint8_t mk = ag_u8(&mark2, k);
        if (mk != 2 || ag_i32(owner, k) < 0) { gst->gap_refused += mk == 2; continue; }
        const float *pk = ag_p3(P, k);
        double pt[3] = {pk[0], pk[1], pk[2]}, u = u0+(double)ag_ci(g, k)*h, v = v0+(double)ag_cj(g, k)*h;
        /* the normal from the continued surface around it */
        double J[2][3] = {{0, 0, 0}, {0, 0, 0}}, n3[3] = {0, 0, 0}; int have = 1; size_t i = ag_ci(g, k), j = ag_cj(g, k);
        for (int axis = 0; axis < 2 && have; axis++) {
            size_t lo = k, hi = k;
            size_t a = axis ? k-Ws : k-1, b = axis ? k+Ws : k+1;
            int has_a = axis ? j > 0 : i > 0, has_b = axis ? j+1 < H : i+1 < W;
            if (has_a && (apg_known(ag_u8(state, a)) || ag_u8(&mark2, a) == 2)) lo = a;
            if (has_b && (apg_known(ag_u8(state, b)) || ag_u8(&mark2, b) == 2)) hi = b;
            if (lo == hi) { have = 0; break; }
            const float *ph = ag_p3(P, hi), *pl = ag_p3(P, lo);
            for (int d = 0; d < 3; d++) J[axis][d] = (double)ph[d]-(double)pl[d];
        }
        if (have) {
            n3[0] = J[0][1]*J[1][2]-J[0][2]*J[1][1]; n3[1] = J[0][2]*J[1][0]-J[0][0]*J[1][2]; n3[2] = J[0][0]*J[1][1]-J[0][1]*J[1][0];
            double len = sqrt(n3[0]*n3[0]+n3[1]*n3[1]+n3[2]*n3[2]);
            if (len > 1e-9) for (int d = 0; d < 3; d++) n3[d] /= len; else have = 0;
        }
        int bad = !have || apg_hash_conflict(hash, pt, have ? n3 : NULL, piece, u, v, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, NULL) ||
                  apg_hash_conflict(local, pt, have ? n3 : NULL, piece, u, v, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV_GROWN, NULL);
        int m = ag_nb4(g, k, nb);
        if (!bad && have) {
            double s = 0, prom = 0;
            bad = apg_snap_w(ev, pt, n3, ASM_GROW_BAND_SNAP_VOX, &s, &prom) == APG_FAR;
        }
        for (int e = 0; e < m && !bad; e++) {
            if (!apg_known(ag_u8(state, nb[e]))) continue;
            double l2 = 0; const float *pe = ag_p3(P, nb[e]);
            for (int d = 0; d < 3; d++) { double s = (double)pe[d]-pt[d]; l2 += s*s; }
            double l = sqrt(l2)/h; bad = l > ASM_GROW_STRETCH || l < 1/ASM_GROW_STRETCH;
        }
        /* the closed nodes commit together, so a cell among them or against the held surface is measured whole
         * (apg_cell_sheared, the growth band): edge lengths alone passed the sheared cells of the 10-26 C4 readback */
        if (!bad) bad = apg_cell_sheared(g, P, state, &mark2, 2, 0, k, h);
        if (bad) gst->gap_refused++; else ag_set_u8(&keep, k, 1);
    }
    for (size_t q = 0; q < n_set; q++) {
        size_t k = queue[q]; if (!ag_u8(&keep, k)) continue;
        ag_set_u8(state, k, 5); gst->gap_filled++;
        if (apg_hash_add(local, ag_p3(P, k), u0+(double)ag_ci(g, k)*h, v0+(double)ag_cj(g, k)*h, piece)) goto done;
    }
    rc = cand.bad || reach.bad || mark2.bad || keep.bad || P->bad || state->bad || owner->bad ? -1 : 0;
done:
    apg_nodes_free(&hole); apg_nodes_free(&sq);
    ag_layer_free(&cand); ag_layer_free(&reach); ag_layer_free(&mark2); ag_layer_free(&keep);
    Arena_restore(arena, mark); return rc;
}

/* beyond (v5): the grid extends past the layout box (ASM_GROW_BEYOND_*) so the piece can grow out of it; the node
 * lattice stays the box's (the margin is whole grid steps), so the fill is the same. */
/* (v9w) The grid alf_piece rasterizes a piece on: its charts' layout box, with the growth's margin (beyond) or the
 * closing's room (close_trails), the box alone past the int32 vertex ids.  1 with *W, *H and the grid's origin; 0 when the
 * box is empty; -1 when even the box alone is past ASM_FILL_MAX_NODES (W, H still set). */
static int alf_grid_dims(const AsmRun *run, const size_t *charts, size_t n, int beyond, int close_trails, size_t *Wp, size_t *Hp,
                         double *u0p, double *v0p, const double *extra_box)
{
    double u0 = INFINITY, v0 = INFINITY, u1 = -INFINITY, v1 = -INFINITY;
    for (size_t k = 0; k < n; k++) {
        const AsmChart *c = run->charts+charts[k];
        for (size_t v = 0; v < c->nv; v++) {
            double p[2]; AsmChart_point(c, v, p);
            u0 = fmin(u0, p[0]); u1 = fmax(u1, p[0]); v0 = fmin(v0, p[1]); v1 = fmax(v1, p[1]);
        }
    }
    /* (fill mode) the target's rect in this layout joins the box (its margin then the union's); the box alone (no charts)
     * stays empty */
    if (extra_box && n && isfinite(extra_box[0]) && isfinite(extra_box[1]) && isfinite(extra_box[2]) && isfinite(extra_box[3]) &&
        extra_box[1] > extra_box[0] && extra_box[3] > extra_box[2]) {
        u0 = fmin(u0, extra_box[0]); u1 = fmax(u1, extra_box[1]); v0 = fmin(v0, extra_box[2]); v1 = fmax(v1, extra_box[3]);
    }
    *Wp = *Hp = 0; *u0p = *v0p = 0;
    if (!(u1 > u0) || !(v1 > v0)) return 0;
    const double h = ASM_FILL_GRID_VOX;
    double margin = beyond ? h*floor(fmin(ASM_GROW_BEYOND_MAX, fmax(ASM_GROW_BEYOND_MIN, ASM_GROW_BEYOND_FRAC*fmax(u1-u0, v1-v0)))/h) : 0;
    if (close_trails) margin = fmax(margin, h*ceil((ASM_FILL_CLOSE_VOX+2*h)/h));   /* v8: the closing needs room past the rim */
    size_t W = 0, H = 0;
    for (;;) {
        double a = u0-2*h-margin, b = v0-2*h-margin;
        W = (size_t)ceil((u1-a)/h)+3+(size_t)(margin/h); H = (size_t)ceil((v1-b)/h)+3+(size_t)(margin/h);
        if (W*H <= ASM_FILL_MAX_NODES || margin <= 0) { u0 = a; v0 = b; break; }
        margin = 0;                                  /* past the int32 vertex ids with the margin: the box alone */
    }
    *Wp = W; *Hp = H; *u0p = u0; *v0p = v0;
    return W*H > ASM_FILL_MAX_NODES ? -1 : 1;
}

static int alf_piece(Arena_T arena, const AsmRun *run, const size_t *charts, size_t n, AlfOut *out, AlfStats *st,
                     const ApgEvidence *ev, const ApgHash *hash, ApgHash *local, int32_t piece, ApgGrown *grown, ApgStats *gst,
                     int beyond, const int32_t *owner_map, int close_trails)
{
    Arena_Mark mark = Arena_save(arena); int rc = -1;
    double t_start = ves_clock_sec(), t_holes = t_start;            /* (v9d) the phase timers (gst, when growing) */
    ApgNodes hq; memset(&hq, 0, sizeof hq);                         /* (v9x) the holes' nodes, hole after hole */
    AgGeo g; memset(&g, 0, sizeof g);
    AgLayer P, owner, state, bay, vid, node_face;                    /* exact raster face IDs are separate from source owners */
    AgLayer bay20, open20;                                           /* (2026-11-02) the final fill's bridge closing, its flood */
    memset(&P, 0, sizeof P); memset(&owner, 0, sizeof owner); memset(&state, 0, sizeof state); memset(&bay, 0, sizeof bay);
    memset(&vid, 0, sizeof vid);
    memset(&node_face,0,sizeof node_face);
    memset(&bay20, 0, sizeof bay20); memset(&open20, 0, sizeof open20);
    size_t W = 0, H = 0; double u0 = 0, v0 = 0;
    AgtHook *tg = gst && gst->target ? gst->target : st->target;   /* (fill mode) the target's rect when this is the target group */
    if (tg && tg->root != (size_t)piece) tg = NULL;
    int dims = alf_grid_dims(run, charts, n, beyond, close_trails, &W, &H, &u0, &v0, tg ? tg->box : NULL);
    if (dims == 0) { Arena_restore(arena, mark); return 0; }
    if (dims < 0) { fprintf(stderr, "[layer fill] piece of %zu charts: %zux%zu grid past the int32 vertex ids, left unfilled\n", n, W, H); Arena_restore(arena, mark); return 0; }
    const double h = ASM_FILL_GRID_VOX;
    ag_geo_init(&g, W, H);
    size_t *face_first=ARENA_ALLOC(arena,(n+1)*sizeof *face_first);face_first[0]=0;
    for(size_t k=0;k<n;k++){
        if(run->charts[charts[k]].nf>INT32_MAX-face_first[k])goto done;
        face_first[k+1]=face_first[k]+run->charts[charts[k]].nf;
    }
    AlfSurfaceRefs surface={run,charts,n,face_first,&node_face};
    {
        const float pz[3] = {0, 0, 0}; const int32_t m1 = -1; const uint8_t empty = 0, outside = 2;
        /* state: 0 empty, 1 covered, 2 outside, 3 hole, 4 filled (the implicit pages EMPTY and OUTSIDE); owner the chart
         * over the node, -1 none */
        if (ag_layer_init(&P, &g, 3*sizeof(float), pz, NULL) || ag_layer_init(&owner, &g, sizeof(int32_t), &m1, NULL) ||
            ag_layer_init(&state, &g, 1, &empty, &outside) || ag_layer_init(&node_face,&g,sizeof(int32_t),&m1,NULL)) goto done;
    }
    /* 1. rasterize: grid node (i, j) at (u0 + i h, v0 + j h) */
    for (size_t k = 0; k < n; k++) {
        const AsmChart *c = run->charts+charts[k];
        for (size_t t = 0; t < c->nf; t++) {
            const int32_t *f = c->faces+3*t; double q[3][2];
            for (int a = 0; a < 3; a++) AsmChart_point(c, (size_t)f[a], q[a]);
            double det = (q[1][0]-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(q[1][1]-q[0][1]);
            if (!(fabs(det) > 1e-12)) continue;
            double bu0 = fmin(q[0][0], fmin(q[1][0], q[2][0])), bu1 = fmax(q[0][0], fmax(q[1][0], q[2][0]));
            double bv0 = fmin(q[0][1], fmin(q[1][1], q[2][1])), bv1 = fmax(q[0][1], fmax(q[1][1], q[2][1]));
            long i0 = (long)ceil((bu0-u0)/h), i1 = (long)floor((bu1-u0)/h), j0 = (long)ceil((bv0-v0)/h), j1 = (long)floor((bv1-v0)/h);
            for (long j = j0 < 0 ? 0 : j0; j <= j1 && j < (long)H; j++) for (long i = i0 < 0 ? 0 : i0; i <= i1 && i < (long)W; i++) {
                double x = u0+(double)i*h, y = v0+(double)j*h;
                double l1 = ((x-q[0][0])*(q[2][1]-q[0][1])-(q[2][0]-q[0][0])*(y-q[0][1]))/det;
                double l2 = ((q[1][0]-q[0][0])*(y-q[0][1])-(x-q[0][0])*(q[1][1]-q[0][1]))/det;
                double l0 = 1-l1-l2;
                if (l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9) continue;
                size_t node = ag_at(&g, (size_t)i, (size_t)j); if (ag_u8(&state, node)) continue;
                float *pn = ag_p3w(&P, node);
                for (int d = 0; d < 3; d++)
                    pn[d] = (float)(l0*c->xyz[3*(size_t)f[0]+(size_t)d]+l1*c->xyz[3*(size_t)f[1]+(size_t)d]+l2*c->xyz[3*(size_t)f[2]+(size_t)d]);
                ag_set_u8(&state, node, 1);
                ag_set_i32(&node_face,node,(int32_t)(face_first[k]+t));
                ag_set_i32(&owner, node, owner_map && owner_map[charts[k]] >= 0 ? owner_map[charts[k]] : (int32_t)charts[k]);   /* v6: a source chart */
            }
        }
    }
    /* 1b. the closing (v7, the user's "hole/worm-trail fills"): the empty nodes inside the closing of radius
     *     ASM_FILL_CLOSE_VOX of the covered ones -- the open channels between two rims ("worm trails") and the narrow
     *     bays -- are kept from the outside flood, so they fill as the enclosed holes do.  Only where the caller asks
     *     (close_trails: the grow-join's rounds after the first and its final fill): before the first growth the
     *     closing would fill the source layout's bays with a membrane the growth then cannot better with evidence.
     *     (2026-11-02) The final fill (ALF_CLOSE_BRIDGE) also takes the closing by ASM_FILL_BRIDGE_CLOSE_VOX: open20 is the
     *     flood from the border that this closing blocks, and every empty node it leaves is a bridge node (alf_hole_body:
     *     no CT gate, no size cap -- GrowPatch's standard).  The bridge closing bounds the outside flood too, so each bridge
     *     node lies in a hole.  Without the CT the ASM_FILL_CLOSE_VOX closing stays off there: its bays would go ungated. */
    int ct_gate = ev && ev->ct, bridge = close_trails == ALF_CLOSE_BRIDGE;
    double close_r = close_trails == ALF_CLOSE_TRAILS || (bridge && ct_gate) ? ASM_FILL_CLOSE_VOX/h : 0;
    double t_closing = ves_clock_sec();
    int have_bay = close_r > 0 || bridge;
    if (have_bay) {
        const uint8_t z8 = 0, one8 = 1;
        if (ag_layer_init(&bay, &g, 1, &z8, NULL) || (close_r > 0 && ag_closing(&g, &state, close_r, &bay))) goto done;
        if (bridge) {
            if (ag_layer_init(&bay20, &g, 1, &z8, NULL) || ag_closing(&g, &state, ASM_FILL_BRIDGE_CLOSE_VOX/h, &bay20) ||
                ag_layer_init(&open20, &g, 1, &z8, &one8) || ag_flood_reach_blocked(&g, &state, &bay20, &open20)) goto done;
            for (size_t p = 0; p < g.npages; p++) {      /* the bridge closing's empty nodes join the bay */
                size_t k0 = 0, np = ag_page_nodes(&g, p, &k0); if (!ag_own(&bay20, p)) continue;
                for (size_t t = 0; t < np; t++) if (ag_u8(&bay20, k0+t) && !ag_u8(&state, k0+t)) ag_set_u8(&bay, k0+t, 1);
            }
            ag_layer_free(&bay20);
            if (bay.bad || open20.bad) goto done;
        }
        for (size_t p = 0; p < g.npages; p++) {          /* bay = closing and empty (the closing holds no node off its own pages) */
            size_t k0 = 0, np = ag_page_nodes(&g, p, &k0); if (!ag_own(&bay, p)) continue;
            for (size_t t = 0; t < np; t++) if (ag_u8(&bay, k0+t) && ag_u8(&state, k0+t)) ag_set_u8(&bay, k0+t, 0);
        }
    }
    st->t_close += ves_clock_sec()-t_closing;
    /* 2. outside: flood from the border through empty nodes (4-connected); (v10) an all-empty page as one block */
    if (ag_flood_outside(&g, &state, have_bay ? &bay : NULL)) goto done;
    t_holes = ves_clock_sec();
    st->t_raster += t_holes-t_start;                 /* (the closing included: the line subtracts it) */
    /* 3. holes: the remaining empty components; continue the surface over each small enough (v8: where the CT gate
     *    holds, at any size up to ASM_FILL_MAX_AREA_CLOSED -- the closing's sealed voids and fistulas included).  (v9o)
     *    Every hole found first (its nodes contiguous in queue, in BFS order), the piece's papyrus measured once, then the
     *    holes filled largest first -- in parallel on the pool's borrowed threads, each with its own CT handle */
    double ct_ref = -1;
    double *ct_vals = ct_gate ? ARENA_ALLOC(arena, (ASM_SOLID_CT_SAMPLES+2)*sizeof *ct_vals) : NULL;
    double area_cap = close_trails && ct_gate ? ASM_FILL_MAX_AREA_CLOSED : ASM_FILL_MAX_AREA;
    if (ct_gate) ct_ref = alf_signal_reference(ev->ct,&g,&P,&state,&surface,ct_vals);
    size_t n_holes = 0, cap_holes = 0, *h_start = NULL, *h_len = NULL; int32_t *h_rim = NULL; int holes_bad = 0;
    {   /* (v10) the seeds in node order: the pages of their own, and the all-empty ones no flood reached (enclosed) */
        for (size_t p = 0; p < g.npages && !holes_bad; p++) {
            size_t k0 = 0, np = ag_page_nodes(&g, p, &k0);
            if (state.pg[p] == state.imp[1]) continue;   /* outside whole */
            for (size_t t = 0; t < np && !holes_bad; t++) {
                size_t seed = k0+t;
                if (ag_u8(&state, seed)) continue;
                size_t qt = hq.n, head = hq.n;
                ag_set_u8(&state, seed, 3); if (apg_nodes_push(&hq, seed)) { holes_bad = 1; break; }
                int32_t rim_chart = -1;
                while (head < hq.n && !holes_bad) {
                    size_t node = hq.v[head++], nb[8]; int m = alf_cell_neighbors(&g, node, nb);
                    for (int k = 0; k < m; k++) {
                        uint8_t sk = ag_u8(&state, nb[k]);
                        if (!sk) { ag_set_u8(&state, nb[k], 3); if (apg_nodes_push(&hq, nb[k])) { holes_bad = 1; break; } }
                        else if (sk == 1 && rim_chart < 0) rim_chart = ag_i32(&owner, nb[k]);
                    }
                }
                if (holes_bad) break;
                size_t tail = hq.n;
                if (n_holes == cap_holes) {
                    size_t nc = cap_holes ? 2*cap_holes : 256;
                    size_t *ns = realloc(h_start, nc*sizeof *ns), *nl = ns ? realloc(h_len, nc*sizeof *nl) : NULL;
                    int32_t *nr = nl ? realloc(h_rim, nc*sizeof *nr) : NULL;
                    if (ns) h_start = ns;
                    if (nl) h_len = nl;
                    if (nr) h_rim = nr;
                    if (!ns || !nl || !nr) { holes_bad = 1; break; }
                    cap_holes = nc;
                }
                h_start[n_holes] = qt; h_len[n_holes] = tail-qt; h_rim[n_holes] = rim_chart; n_holes++;
                st->holes++;
            }
        }
    }
    /* (v10) every page a hole's body writes (P and owner of its nodes; state's are its own) made here, serially: the holes
     * run in parallel and a page is never made inside a parallel region */
    for (size_t q = 0; q < hq.n && !holes_bad; q++) { (void)ag_w(&P, hq.v[q]); (void)ag_w(&owner, hq.v[q]); }
    if (P.bad || owner.bad || state.bad) holes_bad = 1;
    if (!holes_bad) {
        /* largest first, in batches of about a 32nd of the hole nodes, each on as many threads as the pool lends at its
         * start (a big piece's later batches borrow what the pieces finishing meanwhile free) */
        ApgInner *pool = gst ? gst->inner : st->inner;
        size_t *order = malloc((n_holes ? 2*n_holes : 1)*sizeof *order), total_nodes = 0, at = 0;
        ApgEvidence *cts = calloc(ASM_GROW_INNER_MAX, sizeof *cts);
        double **vals = calloc(ASM_GROW_INNER_MAX, sizeof *vals);
        AlfStats *hs = calloc(ASM_GROW_INNER_MAX, sizeof *hs);
        int bad = !order || !cts || !vals || !hs, made = 1;
        if (!bad) for (int t = 0; t < ASM_GROW_INNER_MAX; t++) hs[t].target = tg;   /* (fill mode) the holes see the target's hook */
        if (!bad && ct_gate && !(vals[0] = malloc((ASM_SOLID_CT_SAMPLES+2)*sizeof **vals))) bad = 1;
        if (!bad) {
            for (size_t k = 0; k < n_holes; k++) { order[2*k] = h_len[k]; order[2*k+1] = k; total_nodes += h_len[k]; }
            qsort(order, n_holes, 2*sizeof *order, alf_len_desc_cmp);
        }
        size_t batch_nodes = total_nodes/32 > ASM_GROW_INNER_MIN_NODES ? total_nodes/32 : ASM_GROW_INNER_MIN_NODES;
        while (!bad && at < n_holes) {
            size_t end = at, sum = 0;
            while (end < n_holes && (end == at || sum < batch_nodes)) { sum += order[2*end]; end++; }
            int nt = end-at >= 2 && sum >= ASM_GROW_INNER_MIN_NODES ? apg_inner_threads(pool) : 1;
            if ((size_t)nt > end-at) nt = (int)(end-at);
            for (; ct_gate && made < nt; made++) {                    /* a borrowed thread's CT handle, small cache */
                if (alf_ct_clone(ev, cts+made) || !(vals[made] = malloc((ASM_SOLID_CT_SAMPLES+2)*sizeof **vals))) { bad = 1; break; }
                cts[made].ct->slot_limit = ASM_GROW_INNER_CACHE_SLOTS;
            }
            if (bad) break;
            long qq = 0, lo = (long)at, hi = (long)end;
            if (nt > 1) {
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
                for (qq = lo; qq < hi; qq++) {
                    if (bad) continue;
                    int t = omp_get_thread_num(); size_t k = order[2*(size_t)qq+1];
                    if (alf_hole_body(&g, &P, &state, &owner, u0, v0, h, hq.v+h_start[k], h_len[k], h_rim[k], area_cap,
                                      bridge ? &open20 : NULL, hash, piece,
                                      ct_gate ? (t > 0 ? cts[t].ct : ev->ct) : NULL, ct_ref, vals[t], hs+t,&surface)) {
#pragma omp atomic
                        bad |= 1;
                    }
                }
                hs->holes_borrowed += end-at;
            } else {
                for (qq = lo; qq < hi && !bad; qq++) {
                    size_t k = order[2*(size_t)qq+1];
                    if (alf_hole_body(&g, &P, &state, &owner, u0, v0, h, hq.v+h_start[k], h_len[k], h_rim[k], area_cap,
                                      bridge ? &open20 : NULL, hash, piece,
                                      ct_gate ? ev->ct : NULL, ct_ref, vals[0], hs,&surface)) bad = 1;
                }
            }
            at = end;
        }
        for (int t = 0; hs && t < ASM_GROW_INNER_MAX; t++) {
            const AlfStats *s = hs+t;
            alf_stats_add_outcomes(st, s);
            st->holes_filled += s->holes_filled; st->holes_too_large += s->holes_too_large; st->large_area += s->large_area;
            st->fill_nodes += s->fill_nodes; st->fill_area += s->fill_area; st->guarded_nodes += s->guarded_nodes;
            st->holes_guarded += s->holes_guarded; st->guarded_area += s->guarded_area; st->guard_other += s->guard_other;
            st->guard_self += s->guard_self; st->holes_stretched += s->holes_stretched; st->stretched_area += s->stretched_area;
            st->holes_dark += s->holes_dark; st->dark_area += s->dark_area;
            alf_stats_add_times(st, s);
        }
        for (int t = 0; cts && vals && t < ASM_GROW_INNER_MAX; t++) { if (t > 0) apg_evidence_free(cts+t); free(vals[t]); }
        free(order); free(cts); free(vals); free(hs);
        holes_bad = bad || P.bad || state.bad || owner.bad;
    }
    free(h_start); free(h_len); free(h_rim);
    apg_nodes_free(&hq);
    ag_layer_free(&bay); ag_layer_free(&open20);
    if (holes_bad) goto done;
    /* 3b. the post-layout growth (asm_piece_grow.inc): grown nodes are state 5, recorded for the resolution */
    int growing = ev && ev->prob && hash && local && grown && gst;
    { double t_now = ves_clock_sec(); st->t_hole_loop += t_now-t_holes;
      if (gst) { gst->t_raster += t_holes-t_start; gst->t_fill += t_now-t_holes; } }
    if (growing) {
        ApgFronts fr; memset(&fr, 0, sizeof fr); double grid_bytes = 0;
        if (apg_piece(arena, ev, hash, local, piece, &g, u0, v0, h, &P, &state, &owner, gst, &fr, &grid_bytes, grown ? &grown->rims : NULL)) { apg_fronts_free(&fr); goto done; }
        double t_gap = ves_clock_sec();
        if (ASM_GROW_GAP_CLOSE > 0 && alf_fill_growth(arena, ev, &g, &P, &state, &owner, u0, v0, h, hash, local, piece, gst,&surface,ct_ref)) { apg_fronts_free(&fr); goto done; }
        gst->t_gapfill += ves_clock_sec()-t_gap;
        if (alf_record_growth(grown, &g, u0, v0, h, &P, &state, &owner)) { apg_fronts_free(&fr); goto done; }
        grown->fronts = fr;                          /* alf_record_growth starts the record from zero */
        gst->grid_bytes_max = fmax(gst->grid_bytes_max, grid_bytes); gst->grid_bytes += grid_bytes;
        gst->grid_dense_bytes += 32.0*(double)W*(double)H;
    }
    /* 4. fill faces: a cell with a filled corner and all four corners known (a cell with a grown corner is the
     *    resolution's GROW face).  (v10) Cells in node order over the rows' strips whose two pages are their own (a
     *    cell with a corner on an implicit page has an unknown corner) */
    if (out) {
        const int32_t m1 = -1;
        if (ag_layer_init(&vid, &g, sizeof(int32_t), &m1, NULL)) goto done;
        for (size_t j = 0; j+1 < H; j++) for (size_t c = 0; c < g.ppr; c++) {
            size_t i0 = c*g.S; if (i0+1 >= W) break;
            size_t p0 = j*g.ppr+c, p1 = (j+1)*g.ppr+c;
            if (!ag_own(&state, p0) || !ag_own(&state, p1)) continue;
            size_t i_end = i0+g.S < W-1 ? i0+g.S : W-1;  /* the strip's cells, the last one's right corners in the next strip */
            for (size_t i = i0; i < i_end; i++) {
                if (i+1 == i0+g.S && (!ag_own(&state, p0+1) || !ag_own(&state, p1+1))) continue;
                size_t a0 = ag_at(&g, i, j), c4[4] = {a0, a0+1, a0+g.Ws+1, a0+g.Ws};
                int filled = 0, grown_corner = 0, known = 1;
                for (int k = 0; k < 4; k++) { uint8_t sk = ag_u8(&state, c4[k]); filled |= sk == 4; grown_corner |= sk == 5; known &= apg_known(sk); }
                if (!filled || grown_corner || !known) continue;
                if (alf_reserve(out, 4, 2)) goto done;
                for (int k = 0; k < 4; k++) if (ag_i32(&vid, c4[k]) < 0) {
                    size_t v = out->nv++; ag_set_i32(&vid, c4[k], (int32_t)v);
                    const float *pk = ag_p3(&P, c4[k]);
                    for (int d = 0; d < 3; d++) out->xyz[3*v+(size_t)d] = pk[d];
                    out->uv[2*v] = u0+(double)ag_ci(&g, c4[k])*h; out->uv[2*v+1] = v0+(double)ag_cj(&g, c4[k])*h; out->chart[v] = ag_i32(&owner, c4[k]);
                }
                int32_t tri[2][3] = {{ag_i32(&vid, c4[0]), ag_i32(&vid, c4[1]), ag_i32(&vid, c4[2])}, {ag_i32(&vid, c4[0]), ag_i32(&vid, c4[2]), ag_i32(&vid, c4[3])}};
                for (int q = 0; q < 2; q++) { for (int k = 0; k < 3; k++) out->faces[3*out->nf+(size_t)k] = tri[q][k]; out->nf++; }
                st->fill_faces += 2;
            }
        }
        if (vid.bad) goto done;
    }
    st->pieces++; rc = 0;
    if(ct_gate && (st->signal_measured+st->signal_unknown+st->signal_dark+st->signal_unsupported)){
#pragma omp critical(alf_surface_log)
        fprintf(stderr,"[layer fill signal] piece %d: %zu measured, %zu unknown, %zu observed dark, %zu unsupported (%zu geometry); shift %.6g vox, residual %.6g, %zu halvings; held DATA unchanged\n",
            piece,st->signal_measured,st->signal_unknown,st->signal_dark,st->signal_unsupported,st->signal_geometry,
            st->signal_max_shift,st->signal_max_residual,st->signal_halvings);
    }
    st->t_piece_max = fmax(st->t_piece_max, ves_clock_sec()-t_start);
    if (gst) gst->t_piece_max = fmax(gst->t_piece_max, ves_clock_sec()-t_start);
done:
    apg_nodes_free(&hq);
    ag_layer_free(&P); ag_layer_free(&owner); ag_layer_free(&state); ag_layer_free(&bay); ag_layer_free(&vid);
    ag_layer_free(&node_face); ag_layer_free(&bay20); ag_layer_free(&open20);
    Arena_restore(arena, mark); return rc;
}

/* Fill every piece of a run (pieces = charts joined by passing required
 * seams, as the audit counts them) and write the fill and render meshes into
 * dir.  The run is only read: each chart's current frame (AsmChart_point) is
 * the fill's frame, so the fill of a ribbon layout lands in the ribbon
 * (asv_ribbon_case, 2026-10-21) and that of a proposal in its assembly. */
static int apg_area_order(const void *x, const void *y)
{
    const double *a = x, *b = y;
    return a[0] > b[0] ? -1 : a[0] < b[0] ? 1 : (a[1] < b[1] ? -1 : a[1] > b[1]);
}

/* The resolution of one piece's growth against everything grown before it (resolved: the growth of every piece of
 * higher priority -- largest first, the order the pieces would claim papyrus in growing one after another): a grown
 * node within ASM_GROW_OTHER_VOX of another piece's growth is dropped (that papyrus is shown already), then every grown
 * node no longer connected (4-way, through grown nodes) to the piece's held surface.  The rest joins resolved (every
 * other node: the checkerboard, so it is tested at sqrt(OTHER^2 + 1), the farthest a surface point lies from the
 * checkerboard) and becomes GROW faces: a 4 x 4 cell where all 25 nodes grew, a 2 x 2 cell where all 9 did, single
 * cells elsewhere (a grown corner and all four corners held or grown), so the solved interior -- smooth below ~7 grid
 * steps (ASM_GROW_BEND) -- is not two faces per vox^2 (the 21^3's ~1e9).  The coarse cells tile the UV grid exactly. */
/* the tangent frame of a recorded node from its recorded 4-neighbours (central differences, one-sided at a rim) */
static int alf_grown_frame(const ApgGrown *g, const AgGeo *geo, const AgLayer *at, size_t k, double R[2][3], double n[3])
{
    size_t i = ag_ci(geo, k), j = ag_cj(geo, k), Ws = geo->Ws; double J[2][3];
    const float *pk = g->xyz+3*(size_t)ag_i32(at, k);
    for (int axis = 0; axis < 2; axis++) {
        size_t a = axis ? (j > 0 ? k-Ws : SIZE_MAX) : (i > 0 ? k-1 : SIZE_MAX);
        size_t b = axis ? (j+1 < g->H ? k+Ws : SIZE_MAX) : (i+1 < g->W ? k+1 : SIZE_MAX);
        const float *pa = (a != SIZE_MAX && ag_i32(at, a) >= 0) ? g->xyz+3*(size_t)ag_i32(at, a) : NULL;
        const float *pb = (b != SIZE_MAX && ag_i32(at, b) >= 0) ? g->xyz+3*(size_t)ag_i32(at, b) : NULL;
        for (int d = 0; d < 3; d++) {
            if (pa && pb) J[axis][d] = ((double)pb[d]-(double)pa[d])/(2*g->h);
            else if (pb) J[axis][d] = ((double)pb[d]-(double)pk[d])/g->h;
            else if (pa) J[axis][d] = ((double)pk[d]-(double)pa[d])/g->h;
            else return -1;
        }
    }
    return apg_polar(J, R, n);
}

#include "asm_growth_emit.inc"

/* (v10) On the record's own paged grid: the record's nodes (row-major j W + i) at their paged index j Ws + i; the cell
 * passes visit the cells whose first corner lies on a page of its own (a cell's every corner is recorded, a page with none
 * holds no cell), in node order */
static int alf_resolve(Arena_T arena, const ApgGrown *g, int32_t piece, ApgHash *resolved, AlfOut *gout, ApgStats *gst, ApgFronts *rf)
{
    if (!g->n) return 0;
    if (g->n > (size_t)INT32_MAX) return -1;
    Arena_Mark mark = Arena_save(arena); int rc = -1;
    size_t W = g->W, H = g->H;
    AgGeo geo; ag_geo_init(&geo, W, H);
    AgLayer at, vid, st, seen, done_cell;
    memset(&at, 0, sizeof at); memset(&vid, 0, sizeof vid); memset(&st, 0, sizeof st); memset(&seen, 0, sizeof seen);
    memset(&done_cell, 0, sizeof done_cell);
    size_t *queue = ARENA_ALLOC(arena, g->n*sizeof *queue), head = 0, tail = 0;
    size_t *kof = ARENA_ALLOC(arena, g->n*sizeof *kof);   /* each record node's paged index */
    {
        const int32_t m1 = -1; const uint8_t z8 = 0;
        if (ag_layer_init(&at, &geo, sizeof(int32_t), &m1, NULL) || ag_layer_init(&vid, &geo, sizeof(int32_t), &m1, NULL) ||
            ag_layer_init(&st, &geo, 1, &z8, NULL) || ag_layer_init(&seen, &geo, 1, &z8, NULL) || ag_layer_init(&done_cell, &geo, 1, &z8, NULL)) goto done;
    }
    for (size_t e = 0; e < g->n; e++) {
        size_t rm = g->node[e], k = ag_at(&geo, rm%W, rm/W); kof[e] = k;
        ag_set_i32(&at, k, (int32_t)e); ag_set_u8(&st, k, g->state[e] == 5 ? 5 : 1);
    }
    /* 1. claimed first by another piece's growth (the hit kept for the fronts below) */
    double reach = sqrt(ASM_GROW_OTHER_VOX*ASM_GROW_OTHER_VOX+1.0);
    size_t *hit_of = rf ? ARENA_ALLOC(arena, g->n*sizeof *hit_of) : NULL;
    for (size_t e = 0; e < g->n; e++) {
        if (hit_of) hit_of[e] = SIZE_MAX;
        if (g->state[e] != 5) continue;
        size_t k = kof[e], hit = SIZE_MAX; double q[3] = {g->xyz[3*e], g->xyz[3*e+1], g->xyz[3*e+2]};
        if (apg_hash_conflict(resolved, q, NULL, piece, 0, 0, reach, 0, 0, &hit) != 1) continue;
        ag_set_u8(&st, k, 0); gst->resolved_overlap++;
        if (hit_of) hit_of[e] = hit;
    }
    /* 2. still connected to the piece */
    for (size_t e = 0; e < g->n; e++) {
        size_t k = kof[e], nb[4]; if (ag_u8(&st, k) != 5) continue;
        int m = ag_nb4(&geo, k, nb), touch = 0;
        for (int q = 0; q < m; q++) touch |= ag_u8(&st, nb[q]) == 1;
        if (touch) { ag_set_u8(&seen, k, 1); queue[tail++] = k; }
    }
    while (head < tail) {
        size_t k = queue[head++], nb[4]; int m = ag_nb4(&geo, k, nb);
        for (int q = 0; q < m; q++) if (ag_u8(&st, nb[q]) == 5 && !ag_u8(&seen, nb[q])) { ag_set_u8(&seen, nb[q], 1); queue[tail++] = nb[q]; }
    }
    for (size_t e = 0; e < g->n; e++) { size_t k = kof[e]; if (ag_u8(&st, k) == 5 && !ag_u8(&seen, k)) { ag_set_u8(&st, k, 0); gst->resolved_detached++; } }
    /* 2b. the FRONTS (v6): a pruned node on the INTERFACE -- 4-adjacent to this piece's kept surface -- whose claimant
     *     lies in its tangent plane: where this piece's material meets the larger one's, one physical point in both
     *     layouts (the pruned interior measures only how the two growth grids drifted apart, not the seam) */
    for (size_t e = 0; hit_of && e < g->n; e++) {
        size_t hit = hit_of[e], k = kof[e], nb[4];
        if (hit == SIZE_MAX || resolved->piece[hit] < 0) continue;
        int m = ag_nb4(&geo, k, nb), touch = 0;
        for (int q = 0; q < m; q++) { uint8_t s = ag_u8(&st, nb[q]); touch |= s == 5 || s == 1; }
        if (!touch) continue;
        double q3[3] = {g->xyz[3*e], g->xyz[3*e+1], g->xyz[3*e+2]}, Rf[2][3], nf[3];
        if (alf_grown_frame(g, &geo, &at, k, Rf, nf)) continue;
        const float *ph = resolved->xyz+3*hit; double d[3] = {ph[0]-q3[0], ph[1]-q3[1], ph[2]-q3[2]};
        if (fabs(d[0]*nf[0]+d[1]*nf[1]+d[2]*nf[2]) > ASM_GROW_ABSORB_VOX) continue;
        double du = (d[0]*Rf[0][0]+d[1]*Rf[0][1]+d[2]*Rf[0][2])/g->h, dv = (d[0]*Rf[1][0]+d[1]*Rf[1][1]+d[2]*Rf[1][2])/g->h;
        if (apg_front_push(rf, resolved->piece[hit], piece, resolved->uv[2*hit], resolved->uv[2*hit+1],
                           g->u0+(double)ag_ci(&geo, k)*g->h+du, g->v0+(double)ag_cj(&geo, k)*g->h+dv)) goto done;
        gst->resolution_fronts++;
    }
    /* 3. GROW faces: measured coarse-to-fine cells, with conforming transitions. */
    if (alf_emit_growth(g,&geo,&at,&st,&done_cell,&seen,&vid,gout,gst)) goto done;
    /* 4. the surviving growth joins resolved (the checkerboard) */
    for (size_t e = 0; e < g->n; e++) {
        size_t k = kof[e], i = ag_ci(&geo, k), j = ag_cj(&geo, k);
        if (ag_u8(&st, k) == 5 && (i+j)%2 == 0 &&
            apg_hash_add(resolved, g->xyz+3*e, g->u0+(double)i*g->h, g->v0+(double)j*g->h, piece)) goto done;
    }
    rc = at.bad || vid.bad || st.bad || seen.bad || done_cell.bad ? -1 : 0;
done:
    ag_layer_free(&at); ag_layer_free(&vid); ag_layer_free(&st); ag_layer_free(&seen); ag_layer_free(&done_cell);
    Arena_restore(arena, mark); return rc;
}

/* (v9x) the bytes a finished piece keeps to its phase's end: its fill mesh (F) or its growth record (G) */
static double alf_out_bytes(const AlfOut *o)
{
    return (double)o->cap_v*(3*sizeof *o->xyz+2*sizeof *o->uv+sizeof *o->chart)+(double)o->cap_f*3*sizeof *o->faces;
}

static double alf_grown_bytes(const ApgGrown *g)
{
    return (double)g->n*(sizeof *g->node+3*sizeof *g->xyz+sizeof *g->owner+sizeof *g->state)+(double)g->fronts.cap*sizeof *g->fronts.f+
           (double)g->rims.cap*sizeof *g->rims.r;
}

/* 1 when another piece's surface (not a left-out chart's) lies within ASM_GROW_OTHER_VOX of q (the fill merge, v7) */
static int alf_fill_over_other(const ApgHash *h, const double q[3], int32_t piece)
{
    double r = ASM_GROW_OTHER_VOX;
    long a0 = (long)floor((q[0]-r)/h->cell), a1 = (long)floor((q[0]+r)/h->cell);
    long b0 = (long)floor((q[1]-r)/h->cell), b1 = (long)floor((q[1]+r)/h->cell);
    long c0 = (long)floor((q[2]-r)/h->cell), c1 = (long)floor((q[2]+r)/h->cell);
    for (long a = a0; a <= a1; a++) for (long b = b0; b <= b1; b++) for (long c = c0; c <= c1; c++)
        for (size_t end = 0, i = apg_hash_range(h, apg_cell_key(h, a, b, c), &end); i != SIZE_MAX; i = apg_hash_step(h, i, end)) {
            if (h->piece[i] == piece || h->piece[i] == APG_ABSORBABLE) continue;
            const float *p = h->xyz+3*i;
            double d2 = (p[0]-q[0])*(p[0]-q[0])+(p[1]-q[1])*(p[1]-q[1])+(p[2]-q[2])*(p[2]-q[2]);
            if (d2 <= r*r) return 1;
        }
    return 0;
}

/* (2026-10-27) Morton interleave of three 21-bit cell coordinates (a highest) */
static uint64_t alf_morton3(uint32_t a, uint32_t b, uint32_t c)
{
    uint64_t m = 0;
    for (int bit = 0; bit < 21; bit++)
        m |= (((uint64_t)(a >> bit) & 1u) << (3*bit+2)) | (((uint64_t)(b >> bit) & 1u) << (3*bit+1)) | (((uint64_t)(c >> bit) & 1u) << (3*bit));
    return m;
}

static int alf_dispatch_cmp(const void *x, const void *y)
{
    const uint64_t *a = x, *b = y;
    return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : (a[1] < b[1] ? -1 : a[1] > b[1]);
}

/* (2026-10-27) The growth phase's dispatch (seq: place -> slot).  A piece's growth reads only the round's start state, so the
 * dispatch changes no output, only which pieces grow side by side.  The pieces whose estimated grid (nodes, by slot) is at
 * least 1/(ASM_GROW_DISPATCH_BIG_SHARE x threads) of the round's sum go first in slot order (the round's tail stays short);
 * the rest follow in the Morton order of their charts' box centre in 64-vox cells, ties in slot order. */
static int alf_growth_dispatch(const AsmRun *run, const double *order, size_t n, const size_t *members, const size_t *first,
                               const size_t *count, const double *nodes, int threads, size_t *seq)
{
    double total = 0;
    for (size_t k = 0; k < n; k++) total += nodes[k];
    double big = total/(ASM_GROW_DISPATCH_BIG_SHARE*(double)(threads > 0 ? threads : 1));
    size_t nb = 0, ns = 0;
    for (size_t k = 0; k < n; k++) if (!ASM_GROW_DISPATCH_BY_PLACE || nodes[k] >= big) seq[nb++] = k;
    if (nb == n) return 0;
    uint64_t *key = malloc(2*(n-nb)*sizeof *key);
    if (!key) return -1;
    for (size_t k = 0; k < n; k++) {
        if (nodes[k] >= big) continue;
        size_t r = (size_t)order[2*k+1]; uint32_t cell[3] = {0, 0, 0};
        if (count[r]) {
            const AsmChart *c0 = run->charts+members[first[r]];
            double lo[3] = {c0->bbox_lo[0], c0->bbox_lo[1], c0->bbox_lo[2]}, hi[3] = {c0->bbox_hi[0], c0->bbox_hi[1], c0->bbox_hi[2]};
            for (size_t m = 1; m < count[r]; m++) {
                const AsmChart *c = run->charts+members[first[r]+m];
                for (int d = 0; d < 3; d++) { lo[d] = fmin(lo[d], c->bbox_lo[d]); hi[d] = fmax(hi[d], c->bbox_hi[d]); }
            }
            for (int d = 0; d < 3; d++) {
                double centre = 0.5*(lo[d]+hi[d]);
                cell[d] = centre > 0 ? (uint32_t)fmin(centre/64.0, 2097151.0) : 0;
            }
        }
        key[2*ns] = alf_morton3(cell[0], cell[1], cell[2]); key[2*ns+1] = (uint64_t)k; ns++;
    }
    qsort(key, ns, 2*sizeof *key, alf_dispatch_cmp);
    for (size_t i = 0; i < ns; i++) seq[nb+i] = (size_t)key[2*i+1];
    free(key);
    return 0;
}

/* (2026-10-27) the five evidence families' chunk retention set to keep_gib each (0: off, their kept chunks freed); sum
 * (nullable): their counters summed as they stood; the bytes now allowed */
static double alf_evidence_retain(const ApgEvidence *ev, double keep_gib, ZarrU8CacheStats *sum)
{
    ZarrU8 *const fam[5] = {ev->prob, ev->ct, ev->fp, ev->fx, ev->fy};
    size_t bytes = keep_gib > 0 ? (size_t)(keep_gib*1073741824.0) : 0;
    double kept = 0;
    if (sum) memset(sum, 0, sizeof *sum);
    for (int k = 0; k < 5; k++) {
        if (!fam[k]) continue;
        if (sum) {
            ZarrU8CacheStats cs; ZarrU8_cache_stats(fam[k], &cs);
            sum->loads += cs.loads; sum->shared_hits += cs.shared_hits; sum->retained_hits += cs.retained_hits; sum->pool_reuses += cs.pool_reuses;
        }
        if (ZarrU8_set_retention(fam[k], bytes) == 0) kept += (double)bytes;
    }
    return kept;
}

/* The growing run, in three phases over the pieces in priority order (largest first):
 *   F  every piece's hole fill (in parallel), then into out and the point hash in that order, so no piece grows over
 *      another's fill;
 *   G  every piece grows (in parallel, alf_threads() workers, each on volume handles of its own) against the hash of
 *      every laid-out surface and fill, its own growth in a hash of its own (2026-10-27: dispatched by alf_growth_dispatch,
 *      its evidence families keeping the chunks no worker pins);
 *   R  the resolution (alf_resolve), one piece after another in priority order: what an earlier piece's growth already
 *      shows is dropped, the rest becomes GROW faces.
 * The hole fill phase runs twice per piece (F, then again inside G) rather than keep ~2e9 grid nodes of a 21^3. */
static int alf_grow_all(const AsmRun *run, const ApgEvidence *ev, const double *order, size_t n_roots, const size_t *members,
                        const size_t *first, const size_t *count, ApgHash *hash, AlfOut *out, AlfStats *st, AlfOut *gout,
                        ApgStats *gst, double started, int beyond, const int32_t *owner_map, ApgFronts *fronts, int close_trails,
                        int fill_only, int round, FILE *rims_log, AlfBatch *batch_fill, AlfBatch *batch_grow, AgtHook *hook, const char *work_dir)
{
    /* (v11) round and rims_log: the per-piece records and the rim ledger (grow_rims.csv, rows "round,chart,why,z,y,x,u,v");
     * rims_log NULL = no ledger.  (fill mode) hook (nullable): the target group's slot sees it (asm_grow_target.inc) */
    int rc = -1, failed = 0; long nr = (long)n_roots; size_t done_count = 0, slots = n_roots ? n_roots : 1;
    AlfOut *pfill = calloc(slots, sizeof *pfill); AlfStats *pfst = calloc(slots, sizeof *pfst);
    ApgGrown *grown = calloc(slots, sizeof *grown); ApgStats *pst = calloc(slots, sizeof *pst);
    ApgHash resolved; memset(&resolved, 0, sizeof resolved);
    Arena_T scratch = NULL;
    AgspStore spool; memset(&spool,0,sizeof spool);
    if (!pfill || !pfst || !grown || !pst || n_roots > (size_t)LONG_MAX) goto done;
    if (hook) for (size_t k = 0; k < n_roots; k++) if ((size_t)order[2*k+1] == hook->root) { pfst[k].target = hook; pst[k].target = hook; }
    if (hook) for (size_t k = 0; k < n_roots; k++) { pfst[k].window = hook; pst[k].window = hook; }   /* (fill mode) the growth window for every piece */
    if ((!out && !batch_fill) || (!gout && !batch_grow) ||
        (batch_fill && alf_batch_init(batch_fill,n_roots)) || (batch_grow && alf_batch_init(batch_grow,n_roots))) goto done;
    /* F (v9o: the pool lends its idle threads to a piece's holes once no piece waits; nesting on for this alone) */
    ApgInner fpool; fpool.threads = alf_threads(); fpool.waiting = (long)nr; fpool.active = 0; fpool.parked = 0;
    size_t f_reads = 0, g_reads = 0;                   /* (v9x) the workers' evidence chunks read from disk, by phase */
    double fill_started = ves_clock_sec();
    /* (v9w) the fill phase's memory budget */
    double *fnodes = calloc(slots, sizeof *fnodes), favail = alf_mem_available(); AlfBudget fbud;
    if (!fnodes || alf_piece_nodes(run, order, n_roots, members, first, count, 0, close_trails, fnodes, hook)) { free(fnodes); goto done; }
    alf_budget_init(&fbud, ASM_GROW_MEM_FRACTION*favail);
#if defined(_OPENMP) && _OPENMP >= 200805
    int fnest_before = omp_get_max_active_levels(); omp_set_max_active_levels(2);
#else
    int fnest_before = omp_get_nested(); omp_set_nested(1);
#endif
    AsmProgress fprog;
    AsmProgress_begin(&fprog, "layer fill: pieces (holes inside assembled pieces)", n_roots);
    if (close_trails == ALF_CLOSE_BRIDGE) alf_bridge_reset();
#pragma omp parallel num_threads(alf_threads())
    {
        Arena_T a = Arena_new(); long k = 0;
        ApgEvidence cev;                               /* v8: the CT gate's handle, this thread's own */
        if (alf_ct_clone(ev, &cev)) {
#pragma omp atomic
            failed |= 1;
        }
#pragma omp for schedule(dynamic, 1)
        for (k = 0; k < nr; k++) {
            /* Additional actual-face IDs (4 B/node) and the frame solve's
             * peak scratch over the old harmonic solve (rounded up 88 B).
             * This remains an admission estimate, not a hard factor bound. */
            size_t r = (size_t)order[2*k+1]; double need = fnodes[k]*(ASM_FILL_BYTES_PER_NODE+92.0);
#pragma omp critical(apg_inner)
            fpool.waiting--;
            alf_budget_enter(&fbud, k, need, &fpool);           /* (v9w) in order, when its grid fits */
#pragma omp critical(apg_inner)
            fpool.active++;
            pfst[k].inner = &fpool;
            if (!failed && alf_piece(a, run, members+first[r], count[r], pfill+k, pfst+k, cev.ct ? &cev : NULL, hash, NULL, (int32_t)r, NULL,
                                     NULL, 0, owner_map, close_trails)) {
#pragma omp atomic
                failed |= 1;
            }
            pfst[k].inner = NULL;
#pragma omp critical(apg_inner)
            fpool.active--;
            alf_arena_renew(&a);                     /* (v9t2m) */
            alf_budget_leave(&fbud, need, alf_out_bytes(pfill+k));   /* (v9x) its fill mesh waits for the merge */
            AsmProgress_step(&fprog, 1);
        }
        if (cev.ct) {
#pragma omp critical(alf_reads)
            f_reads += cev.ct->loads;
        }
        apg_evidence_free(&cev);
        Arena_dispose(&a);
    }
    AsmProgress_end(&fprog);
#if defined(_OPENMP) && _OPENMP >= 200805
    omp_set_max_active_levels(fnest_before);
#else
    omp_set_nested(fnest_before);
#endif
    free(fnodes);
    alf_budget_log("fill", &fbud, favail); alf_budget_dispose(&fbud);
    if (failed) goto done;
    AlfStats ftimes; memset(&ftimes, 0, sizeof ftimes);
    for (size_t k = 0; k < n_roots; k++) alf_stats_add_times(&ftimes, pfst+k);
    {   /* (2026-11-28) room for every fill vertex the merge may add, so the hash's arrays grow once (not by doubling) */
        size_t more = 0;
        for (size_t k = 0; k < n_roots; k++) more += pfill[k].nv;
        if (more && (hash->n > SIZE_MAX-more || apg_hash_reserve(hash, hash->n+more))) goto done;
    }
    for (size_t k = 0; k < n_roots; k++) {
        size_t r = (size_t)order[2*k+1]; AlfOut *p = pfill+k; const AlfStats *s = pfst+k;
        if (!batch_fill && alf_reserve(out, p->nv, p->nf)) goto done;
        /* (v7) the pieces' fills ran in parallel against the hash before any of them: a fill vertex over an earlier
         * piece's fill is dropped here with its faces, so no papyrus is filled twice */
        uint8_t *gone = p->nv ? calloc(p->nv, 1) : NULL; if (p->nv && !gone) goto done;
        /* (gw4, 2026-11-29) each vertex's test reads the hash only, and the hash takes this piece's points after the tests: a
         * large piece's vertices are tested on the team (one busy core for ~40-60 s of col27's mid window at 64 threads),
         * the same answers; the pieces stay in order, each seeing the earlier pieces' kept fill */
        if (p->nv >= 2048) {
            long nvl = (long)p->nv, vq = 0;
#pragma omp parallel for schedule(static) num_threads(alf_threads())
            for (vq = 0; vq < nvl; vq++) {
                double q[3] = {p->xyz[3*vq], p->xyz[3*vq+1], p->xyz[3*vq+2]};
                gone[vq] = (uint8_t)alf_fill_over_other(hash, q, (int32_t)r);
            }
        } else {
            for (size_t v = 0; v < p->nv; v++) {
                double q[3] = {p->xyz[3*v], p->xyz[3*v+1], p->xyz[3*v+2]};
                gone[v] = (uint8_t)alf_fill_over_other(hash, q, (int32_t)r);
            }
        }
        for (size_t v = 0; v < p->nv; v++) {
            if (!batch_fill) {
                size_t w = out->nv+v;
                for (int d = 0; d < 3; d++) out->xyz[3*w+(size_t)d] = p->xyz[3*v+(size_t)d];
                out->uv[2*w] = p->uv[2*v]; out->uv[2*w+1] = p->uv[2*v+1]; out->chart[w] = p->chart[v];
            }
            if (!gone[v] && apg_hash_add(hash, p->xyz+3*v, p->uv[2*v], p->uv[2*v+1], (int32_t)r)) { free(gone); goto done; }
        }
        size_t kept_f = 0;
        for (size_t t = 0; t < p->nf; t++) {
            const int32_t *f = p->faces+3*t;
            if (gone[f[0]] || gone[f[1]] || gone[f[2]]) { st->fill_dropped++; continue; }
            for (int q = 0; q < 3; q++) {
                if (batch_fill) p->faces[3*kept_f+(size_t)q] = f[q];
                else out->faces[3*(out->nf+kept_f)+(size_t)q] = (int32_t)out->nv+f[q];
            }
            kept_f++;
        }
        free(gone);
        if (batch_fill) { p->nf = kept_f; alf_batch_take(batch_fill,k,p); }
        else { out->nv += p->nv; out->nf += kept_f; }
        alf_stats_add_outcomes(st, s);
        st->pieces += s->pieces; st->holes += s->holes; st->holes_filled += s->holes_filled; st->holes_too_large += s->holes_too_large;
        st->fill_nodes += s->fill_nodes; st->fill_faces += s->fill_faces; st->fill_area += s->fill_area; st->large_area += s->large_area;
        st->holes_guarded += s->holes_guarded; st->guarded_nodes += s->guarded_nodes; st->guarded_area += s->guarded_area;
        st->guard_other += s->guard_other; st->guard_self += s->guard_self;
        st->holes_stretched += s->holes_stretched; st->stretched_area += s->stretched_area;
        st->holes_dark += s->holes_dark; st->dark_area += s->dark_area;
        free(p->xyz); free(p->uv); free(p->faces); free(p->chart); memset(p, 0, sizeof *p);
    }
    fprintf(stderr, "[piece grow] fill phase: %zu pieces, %zu holes filled (%.0f vox^2; %zu nodes over other material left open), %zu "
                    "holes kept open by the guard (%.0f vox^2; guarded nodes over another piece %zu, over the piece's own fold %zu), %zu "
                    "faces over an earlier piece's fill dropped, %zu holes kept open by the stretch gate (%.0f vox^2), %zu by the CT gate (%.0f "
                    "vox^2), %zu past the size cap (%.0f vox^2), in %.1f s; %zu points in the hash\n", st->pieces, st->holes_filled,
            st->fill_area, st->guarded_nodes, st->holes_guarded, st->guarded_area, st->guard_other, st->guard_self, st->fill_dropped,
            st->holes_stretched, st->stretched_area, st->holes_dark, st->dark_area, st->holes_too_large, st->large_area,
            ves_clock_sec()-fill_started, hash->n);
    fprintf(stderr, "[piece grow] fill phase by part (s): raster + flood %.1f, closing %.1f, holes %.1f wall (SOR %.1f, guard %.1f, CT %.1f "
                    "CPU; %zu holes on borrowed threads); slowest piece %.1f s\n", ftimes.t_raster-ftimes.t_close, ftimes.t_close,
            ftimes.t_hole_loop, ftimes.t_sor, ftimes.t_guard, ftimes.t_ct, ftimes.holes_borrowed, ftimes.t_piece_max);
    fprintf(stderr, "[piece grow] fill phase evidence: %zu CT chunks read (%.1f GiB)\n", f_reads, (double)f_reads*2.0/1024.0);
    if (close_trails == ALF_CLOSE_BRIDGE) alf_bridge_log("piece grow");
    alf_mem_log(round, "after the fill phase");
    if (!ev || fill_only) { rc = 0; goto done; }                   /* the fill-only pass (asm_grow_join.inc, v7) */
    /* (2026-11-28, an entire scroll) the hash takes no more points from here (the growth reads it; each piece's growth has
     * a hash of its own): sealed again and compacted into bucket order, the same walks over half the memory */
    if (apg_hash_seal(hash) || apg_hash_compact(hash)) goto done;
    if (agsp_store_open(&spool,work_dir,round,n_roots)) goto done;
    /* G (v9k: the pool lends its idle threads to the band solves' blocks once no piece waits; nesting on for this alone) */
    ApgInner inner; inner.threads = alf_threads(); inner.waiting = (long)nr; inner.active = 0; inner.parked = 0;
    /* (v9w) the growth phase's memory budget */
    double *gnodes = calloc(slots, sizeof *gnodes), gavail = alf_mem_available(); AlfBudget gbud;
    if (!gnodes || alf_piece_nodes(run, order, n_roots, members, first, count, beyond, close_trails, gnodes, hook)) { free(gnodes); goto done; }
    /* (afgw8) each piece's footprint for its admission need (alf_grow_need) */
    double *garea = calloc(slots, sizeof *garea);
    if (!garea) { free(gnodes); goto done; }
    alf_piece_area(run, order, n_roots, members, first, count, garea);
    /* (2026-10-27) the dispatch, and the evidence families' retention while the pieces grow (the budget leaves it out) */
    size_t *gseq = malloc(slots*sizeof *gseq);
    if (!gseq || alf_growth_dispatch(run, order, n_roots, members, first, count, gnodes, alf_threads(), gseq)) { free(gseq); free(garea); free(gnodes); goto done; }
    ZarrU8CacheStats ev0, ev1;
    double ev_kept = alf_evidence_retain(ev, ASM_GROW_EVIDENCE_KEEP_GIB, &ev0);
    /* (afgw8) the growth budget's share and the measured guard's reserve (ASM_GROW_GROWTH_MEM_FRACTION) */
    alf_budget_init(&gbud, ASM_GROW_GROWTH_MEM_FRACTION*fmax(0.0, gavail-ev_kept));
    gbud.fraction = ASM_GROW_GROWTH_MEM_FRACTION;
    gbud.reserve = ASM_GROW_MEM_RESERVE_FRACTION*fmax(0.0, gavail);
#if defined(_OPENMP) && _OPENMP >= 200805
    int nest_before = omp_get_max_active_levels(); omp_set_max_active_levels(2);
#else
    int nest_before = omp_get_nested(); omp_set_nested(1);
#endif
#pragma omp parallel num_threads(alf_threads())
    {
        Arena_T a = Arena_new(); long k = 0, i = 0;
        /* (v9x) the worker's own volume handles for all its pieces (each piece's set of them had been cloned and freed
         * again: malloc kept the freed chunk slots in the threads' arenas, ~174 GiB on the worker 21^3) */
        ApgEvidence tev;
        if (apg_evidence_clone(ev, &tev)) {
#pragma omp atomic
            failed |= 1;
        }
#pragma omp for schedule(dynamic, 1)
        for (i = 0; i < nr; i++) {
            k = (long)gseq[i];                                  /* (2026-10-27) the slot at place i of the dispatch */
            double need = alf_grow_need(gnodes[k], garea[k]);    /* (afgw8) the footprint counts too */
            if (failed) { alf_budget_enter(&gbud, i, 0, NULL); alf_budget_leave(&gbud, 0, 0); continue; }   /* (v9w) its turn still passes */
            size_t r = (size_t)order[2*k+1];
            ApgHash local; AlfStats ignored; memset(&ignored, 0, sizeof ignored); memset(&local, 0, sizeof local);
            ignored.target = pst[k].target;                     /* (fill mode) the G phase's fill sees the hook too */
            ignored.window = pst[k].window;
#pragma omp critical(apg_inner)
            inner.waiting--;
            alf_budget_enter(&gbud, i, need, &inner);           /* (v9w) in dispatch order, when its grid fits */
#pragma omp critical(apg_inner)
            inner.active++;
            pst[k].inner = &inner;
            /* (v9x) the piece's own growth in a hash that doubles as it fills (its buckets had been sized by the piece's
             * area: 16 B a vox^2, for a round-2 growth of ~1%) */
            int bad = apg_hash_init(&local, 4096, ASM_GROW_HASH_CELL);
            local.grow = 1;
            bad = bad || alf_piece(a, run, members+first[r], count[r], NULL, &ignored, &tev, hash, &local, (int32_t)r, grown+k, pst+k, beyond, owner_map, close_trails);
            pst[k].inner = NULL;
            apg_hash_free(&local);
            alf_arena_renew(&a);                     /* (v9t2m) */
            /* Keep this admission reservation until the completed record is on disk.
             * No completed raw record remains charged to later G workers. */
            if (!bad && agsp_store_put(&spool,(size_t)k,grown+k)) bad = 1;
            alf_grown_free(grown+k);
#pragma omp critical(apg_inner)
            inner.active--;
            alf_budget_leave(&gbud, need, 0);
            if (bad) {
#pragma omp atomic
                failed |= 1;
            }
#pragma omp critical(apg_progress)
            {
                done_count++;
                if (done_count%200 == 0 || done_count == n_roots)
                    fprintf(stderr, "[piece grow] %zu/%zu pieces grown, %.1f s\n", done_count, n_roots, ves_clock_sec()-started);
            }
        }
        {
            size_t reads = apg_evidence_reads(&tev);
#pragma omp critical(alf_reads)
            g_reads += reads;
        }
        apg_evidence_free(&tev);
        Arena_dispose(&a);
    }
#if defined(_OPENMP) && _OPENMP >= 200805
    omp_set_max_active_levels(nest_before);
#else
    omp_set_nested(nest_before);
#endif
    free(gnodes); free(garea); free(gseq);
    alf_evidence_retain(ev, 0, &ev1);
    fprintf(stderr, "[piece grow] growth evidence families (kept up to %.1f GiB a volume, dispatch by place %d): %zu loads, %zu reads "
                    "of a chunk the family held (%zu of them kept with no pin), %zu loads into a recycled buffer\n",
            ASM_GROW_EVIDENCE_KEEP_GIB, ASM_GROW_DISPATCH_BY_PLACE, ev1.loads-ev0.loads, ev1.shared_hits-ev0.shared_hits,
            ev1.retained_hits-ev0.retained_hits, ev1.pool_reuses-ev0.pool_reuses);
    alf_budget_log("growth", &gbud, gavail); alf_budget_dispose(&gbud);
    if (failed) goto done;
    alf_mem_log(round, "after growth (raw records spooled)");
    size_t total = 0;
    ApgStats round_st; memset(&round_st, 0, sizeof round_st);
    for (size_t k = 0; k < n_roots; k++) apg_stats_add(&round_st, pst+k);
    fprintf(stderr, "[piece grow] frontier work: %zu grid nodes scanned at new levels, %zu newly grown nodes inspected at later rings\n",
            round_st.seed_scan_nodes, round_st.seed_front_nodes);
    fprintf(stderr, "[piece grow] CPU by phase (s, all pieces): raster %.1f, fill %.1f, closings %.1f, band search %.1f, predict %.1f, "
                    "ridge trace %.1f, solve %.1f (factor %.1f; %zu of %zu solves split, into %zu blocks, %zu on borrowed threads), accept %.1f, "
                    "commit %.1f, gap fill %.1f; slowest piece %.1f s wall\n", round_st.t_raster,
            round_st.t_fill, round_st.t_levels, round_st.t_band, round_st.t_pred, round_st.t_trace, round_st.solve_seconds, round_st.t_factor,
            round_st.solves_split, round_st.solves, round_st.solve_blocks, round_st.solves_parallel,
            round_st.t_accept, round_st.t_commit, round_st.t_gapfill, round_st.t_piece_max);
    fprintf(stderr, "[piece grow] growth evidence: %zu chunks read on the workers' handles, %zu on borrowed threads' (%.1f GiB in all)\n",
            g_reads, round_st.chunk_reads, (double)(g_reads+round_st.chunk_reads)*2.0/1024.0);
    fprintf(stderr, "[piece grow] growth grids (v10, paged): %.1f GiB at their most summed over the pieces (the largest %.2f GiB), "
                    "%.1f%% of the dense grids' %.1f GiB\n", round_st.grid_bytes/1073741824.0, round_st.grid_bytes_max/1073741824.0,
            round_st.grid_dense_bytes > 0 ? 100.0*round_st.grid_bytes/round_st.grid_dense_bytes : 0.0, round_st.grid_dense_bytes/1073741824.0);
    for (size_t k = 0; k < n_roots; k++) {
        if (agsp_store_get(&spool,k,AGSP_METADATA,grown+k)) goto done;
        apg_stats_add(gst, pst+k);
        if (spool.info[k].grown > SIZE_MAX-total) goto done;
        total += (size_t)spool.info[k].grown;
        if (fronts && apg_fronts_append(fronts, &grown[k].fronts)) goto done;
        apg_fronts_free(&grown[k].fronts);
        if (!fill_only) {                                 /* (v11) the per-piece record and the rim ledger */
            size_t r = (size_t)order[2*k+1]; int32_t chart0 = count[r] ? (int32_t)members[first[r]] : -1;
            if (chart0 >= 0 && alf_piece_rec_push(chart0, round, pst+k)) goto done;
            if (rims_log && chart0 >= 0) for (size_t e = 0; e < grown[k].rims.n; e++) {
                const ApgRim *w = grown[k].rims.r+e;
                if (fprintf(rims_log, "%d,%d,%u,%.1f,%.1f,%.1f,%.1f,%.1f\n", round, chart0, (unsigned)w->why, w->z, w->y, w->x, w->u, w->v) < 0) goto done;
            }
        }
        alf_grown_free(grown+k); /* metadata replay owns no raw nodes */
    }
    /* R */
    if (apg_hash_init(&resolved, total/2+1, ASM_GROW_HASH_CELL)) goto done;
    scratch = Arena_new();
    for (size_t k = 0; k < n_roots; k++) {
        if (agsp_store_get(&spool,k,AGSP_ALL,grown+k)) goto done;
        AlfOut *target = batch_grow ? batch_grow->parts+k : gout;
        if (alf_resolve(scratch, grown+k, (int32_t)order[2*k+1], &resolved, target, gst, fronts)) goto done;
        if (batch_grow) alf_out_trim(target);
        alf_grown_free(grown+k);
        alf_arena_renew(&scratch);
        if (agsp_store_drop(&spool,k)) goto done;
    }
    fprintf(stderr, "[piece grow] resolution: %zu of %zu grown nodes already shown by a larger piece's growth, %zu cut off from their "
                    "piece by that; %zu GROW faces; %.1f s\n", gst->resolved_overlap, total, gst->resolved_detached, gst->faces,
            ves_clock_sec()-started);
    alf_mem_log(round, "after the resolution");
    rc = 0;
done:
    if (agsp_store_close(&spool)) rc = -1;
    for (size_t k = 0; pfill && k < n_roots; k++) { free(pfill[k].xyz); free(pfill[k].uv); free(pfill[k].faces); free(pfill[k].chart); }
    for (size_t k = 0; grown && k < n_roots; k++) alf_grown_free(grown+k);
    free(pfill); free(pfst); free(grown); free(pst); apg_hash_free(&resolved);
    if (scratch) Arena_dispose(&scratch);
    return rc;
}

/* The winding ribbon re-packed around its grown regions (v5).  The pack placed every region in one row in reading
 * order (region_pack.csv: chart, protected_region, du, dv, origin_u, origin_v, cosine, sine, sequence, ...), its bottom
 * at v = 0, gap apart.  A region that grew past its box moves along the row by the growth of the regions before it and
 * up by its own below the row: a translation of the whole region -- charts, fill and growth -- so every metric and seam
 * the pack certified holds; region_pack.csv's du / dv follow it. */
typedef struct AlfRepack { size_t regions, moved; double width, height, max_shift; } AlfRepack;

static int alf_ribbon_repack(AsmRun *run, const char *dir, double gap, AlfOut *out, AlfOut *gout, AlfRepack *rp)
{
    int rc = -1; char path[2048]; FILE *fp = NULL; char *text = NULL, **lines = NULL;
    size_t nc = run->n_charts, slots = nc ? nc : 1, n_lines = 0;
    int64_t *region = NULL; double *ext = NULL, *shift = NULL; size_t *seq = NULL, *order = NULL;
    memset(rp, 0, sizeof *rp);
    snprintf(path, sizeof path, "%s/region_pack.csv", dir);
    fp = fopen(path, "rb"); if (!fp) goto done;
    if (fseek(fp, 0, SEEK_END)) goto done;
    long len = ftell(fp); if (len < 0) goto done;
    rewind(fp);
    text = malloc((size_t)len+1); if (!text) goto done;
    if (fread(text, 1, (size_t)len, fp) != (size_t)len) goto done;
    text[len] = 0; fclose(fp); fp = NULL;
    region = malloc(slots*sizeof *region); seq = malloc(slots*sizeof *seq); order = malloc(slots*sizeof *order);
    ext = malloc(4*slots*sizeof *ext); shift = calloc(2*slots, sizeof *shift); lines = malloc((slots+1)*sizeof *lines);
    if (!region || !seq || !order || !ext || !shift || !lines) goto done;
    for (size_t c = 0; c < nc; c++) { region[c] = -1; seq[c] = SIZE_MAX; ext[4*c] = ext[4*c+2] = INFINITY; ext[4*c+1] = ext[4*c+3] = -INFINITY; }
    /* chart -> region and region -> sequence (field 8); the rows kept for the rewrite */
    char *at = strchr(text, '\n'); if (!at) goto done;
    *at++ = 0;                                                     /* the header (text) */
    while (*at) {
        char *end = strchr(at, '\n'); if (end) *end = 0;
        size_t l = strlen(at); if (l && at[l-1] == '\r') at[l-1] = 0;
        if (*at) {
            if (n_lines > slots) goto done;
            char *p = at; unsigned long long chart = strtoull(p, &p, 10);
            if (*p != ',') goto done;
            unsigned long long reg = strtoull(p+1, &p, 10);
            for (int field = 1; field < 8 && *p; p++) if (*p == ',') field++;
            unsigned long long sequence = strtoull(p, NULL, 10);
            if (chart >= nc || reg >= nc) goto done;
            region[chart] = (int64_t)reg; seq[reg] = (size_t)sequence; lines[n_lines++] = at;
        }
        if (!end) break;
        at = end+1;
    }
    /* every region's extent in the ribbon: its charts, then its fill and its growth */
    for (size_t c = 0; c < nc; c++) if (region[c] >= 0 && AsmChart_registered(run->charts+c)) {
        double *e = ext+4*(size_t)region[c];
        for (size_t v = 0; v < run->charts[c].nv; v++) {
            double p[2]; AsmChart_point(run->charts+c, v, p);
            e[0] = fmin(e[0], p[0]); e[1] = fmax(e[1], p[0]); e[2] = fmin(e[2], p[1]); e[3] = fmax(e[3], p[1]);
        }
    }
    const AlfOut *parts[2] = {out, gout};
    for (int q = 0; q < 2; q++) for (size_t v = 0; v < parts[q]->nv; v++) {
        int32_t c = parts[q]->chart[v];
        if (c < 0 || (size_t)c >= nc || region[c] < 0) continue;
        double *e = ext+4*(size_t)region[c]; const double *p = parts[q]->uv+2*v;
        e[0] = fmin(e[0], p[0]); e[1] = fmax(e[1], p[0]); e[2] = fmin(e[2], p[1]); e[3] = fmax(e[3], p[1]);
    }
    /* the row again, in reading order */
    size_t n_reg = 0;
    for (size_t r = 0; r < nc; r++) if (seq[r] != SIZE_MAX && isfinite(ext[4*r]) && isfinite(ext[4*r+2])) order[n_reg++] = r;
    for (size_t i = 1; i < n_reg; i++) {                            /* insertion by sequence (already near-sorted) */
        size_t r = order[i], j = i;
        while (j > 0 && seq[order[j-1]] > seq[r]) { order[j] = order[j-1]; j--; }
        order[j] = r;
    }
    double cursor = 0;
    for (size_t i = 0; i < n_reg; i++) {
        size_t r = order[i]; const double *e = ext+4*r;
        shift[2*r] = cursor-e[0]; shift[2*r+1] = -e[2];
        cursor += (e[1]-e[0])+gap; rp->height = fmax(rp->height, e[3]-e[2]);
        if (fabs(shift[2*r]) > 1e-9 || fabs(shift[2*r+1]) > 1e-9) rp->moved++;
        rp->max_shift = fmax(rp->max_shift, fmax(fabs(shift[2*r]), fabs(shift[2*r+1])));
    }
    rp->regions = n_reg; rp->width = n_reg ? cursor-gap : 0;
    /* the move: charts, fill, growth */
    for (size_t c = 0; c < nc; c++) if (region[c] >= 0 && AsmChart_registered(run->charts+c)) {
        AsmChart *ch = run->charts+c; const double *s = shift+2*(size_t)region[c];
        if (ch->placed_uv) for (size_t v = 0; v < ch->nv; v++) { ch->placed_uv[2*v] += s[0]; ch->placed_uv[2*v+1] += s[1]; }
        else { ch->pose_x += s[0]; ch->pose_y += s[1]; }
    }
    AlfOut *moving[2] = {out, gout};
    for (int q = 0; q < 2; q++) for (size_t v = 0; v < moving[q]->nv; v++) {
        int32_t c = moving[q]->chart[v];
        if (c < 0 || (size_t)c >= nc || region[c] < 0) continue;
        const double *s = shift+2*(size_t)region[c];
        moving[q]->uv[2*v] += s[0]; moving[q]->uv[2*v+1] += s[1];
    }
    /* region_pack.csv: du / dv now the whole translation */
    fp = fopen(path, "wb"); if (!fp) goto done;
    int okay = fprintf(fp, "%s\n", text) >= 0;
    for (size_t i = 0; i < n_lines && okay; i++) {
        char *p = lines[i]; unsigned long long chart = strtoull(p, &p, 10), reg = strtoull(p+1, &p, 10);
        double du = strtod(p+1, &p), dv = strtod(p+1, &p);
        okay = fprintf(fp, "%llu,%llu,%.17g,%.17g%s\n", chart, reg, du+shift[2*reg], dv+shift[2*reg+1], p) >= 0;
    }
    if (fclose(fp)) okay = 0;
    fp = NULL;
    if (okay) rc = 0;
done:
    if (fp) fclose(fp);
    free(text); free(lines); free(region); free(seq); free(order); free(ext); free(shift);
    return rc;
}

/* ev (nullable, 2026-10-21): with a probability volume every piece also grows (asm_piece_grow.inc, alf_grow_all):
 * stage6_grow.vmesh + stage6_grow_chart.i32 beside the fill, the growth appended to the render mesh, piece_grow.json.
 * ribbon_gap > 0 (v5, the winding ribbon): the pieces may grow past their layout boxes, and the row is re-packed around
 * them (alf_ribbon_repack; *width, *height the ribbon's new extent). */
#include "asm_grow_join.inc"

static int alf_run(AsmRun *run, const char *dir, const ApgEvidence *ev, double ribbon_gap, double *width, double *height,
                   size_t *regions_out, const AgtTargetIn *tgt)
{
    /* the winding ribbon with a probability volume: the grow-join rounds (v6, asm_grow_join.inc); (fill mode) tgt (nullable)
     * is the candidate fill mode's target, the grow-join rounds' alone */
    if (ev && ev->prob && ribbon_gap > 0) return alf_run_growjoin(run, dir, ev, ribbon_gap, width, height, regions_out, tgt);
    if (tgt) fprintf(stderr, "[target] no probability volume or no ribbon: the target is ignored\n");
    if (regions_out) *regions_out = 0;
    AlfRepack rp; memset(&rp, 0, sizeof rp);
    double started = ves_clock_sec();
    Arena_T scratch = Arena_new(); int rc = -1; char path[2048];
    AlfOut out; memset(&out, 0, sizeof out); AlfStats st; memset(&st, 0, sizeof st);
    AlfOut gout; memset(&gout, 0, sizeof gout); ApgStats gst; memset(&gst, 0, sizeof gst);
    ApgHash hash; memset(&hash, 0, sizeof hash);
    int growing = ev && ev->prob;
    double *order = NULL;
    float *rxyz = NULL; double *ruv = NULL; int32_t *rfaces = NULL;
    if (!run || !dir) goto done;
    ves_mkdir(dir);
    size_t nc = run->n_charts, nr = run->n_rels;
    AsmSeamMeasure *m = ARENA_CALLOC(scratch, nr ? nr : 1, sizeof *m);
    if (AsmField_measure_source_seams(run, m)) goto done;
    size_t *parent = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *parent);
    for (size_t c = 0; c < nc; c++) parent[c] = c;
    for (size_t i = 0; i < nr; i++) {
        const AsmRelation *r = run->rels+i;
        if (r->a < 0 || r->b < 0 || r->a == r->b || !m[i].pass || !AsmField_relation_required(r)) continue;
        if (!AsmChart_registered(run->charts+r->a) || !AsmChart_registered(run->charts+r->b)) continue;
        size_t a = apr_root(parent, (size_t)r->a), b = apr_root(parent, (size_t)r->b); if (a != b) parent[a > b ? a : b] = a < b ? a : b;
    }
    size_t *count = ARENA_CALLOC(scratch, nc ? nc : 1, sizeof *count), *first = ARENA_ALLOC(scratch, (nc+1)*sizeof *first),
           *members = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *members), *fill = ARENA_ALLOC(scratch, (nc ? nc : 1)*sizeof *fill);
    for (size_t c = 0; c < nc; c++) if (AsmChart_registered(run->charts+c)) count[apr_root(parent, c)]++;
    first[0] = 0; for (size_t c = 0; c < nc; c++) first[c+1] = first[c]+count[c];
    memcpy(fill, first, nc*sizeof *fill);
    for (size_t c = 0; c < nc; c++) if (AsmChart_registered(run->charts+c)) members[fill[apr_root(parent, c)]++] = c;
    size_t n_roots = 0;
    order = malloc(2*(nc ? nc : 1)*sizeof *order);   /* (area, root) pairs: the largest piece grows first */
    if (!order) goto done;
    for (size_t r = 0; r < nc; r++) if (count[r]) {
        double a = 0; for (size_t k = 0; k < count[r]; k++) a += run->charts[members[first[r]+k]].area3d;
        order[2*n_roots] = a; order[2*n_roots+1] = (double)r; n_roots++;
    }
    if (growing) {
        qsort(order, n_roots, 2*sizeof *order, apg_area_order);
        size_t expect = 0; for (size_t c = 0; c < nc; c++) if (run->charts[c].xyz) expect += run->charts[c].nv;
        if (apg_hash_init_surface(&hash, expect+1, ASM_GROW_HASH_CELL)) goto done;
        for (size_t c = 0; c < nc; c++) if (AsmChart_registered(run->charts+c)) {   /* every laid-out surface, by piece */
            const AsmChart *ch = run->charts+c; int32_t pc = (int32_t)apr_root(parent, c);
            for (size_t v = 0; v < ch->nv; v++) { double uv[2]; AsmChart_point(ch, v, uv); if (apg_hash_add(&hash, ch->xyz+3*v, uv[0], uv[1], pc)) goto done; }
        }
        size_t laid = hash.n;
        for (size_t c = 0; c < nc; c++) if (!AsmChart_registered(run->charts+c) && run->charts[c].xyz) {   /* the charts left out */
            const AsmChart *ch = run->charts+c;
            for (size_t v = 0; v < ch->nv; v++) if (apg_hash_add(&hash, ch->xyz+3*v, 0, 0, APG_ABSORBABLE)) goto done;
        }
        fprintf(stderr, "[piece grow] %zu pieces, largest first; %zu laid-out surface points and %zu of the charts left out in the hash "
                        "(cell %.1f vox)\n", n_roots, laid, hash.n-laid, (double)ASM_GROW_HASH_CELL);
        if (apg_hash_seal(&hash)) goto done;
    }
    if (growing) {
        if (alf_grow_all(run, ev, order, n_roots, members, first, count, &hash, &out, &st, &gout, &gst, started, ribbon_gap > 0, NULL, NULL, 0, 0, 1, NULL, NULL, NULL, NULL, dir)) goto done;
        if (ribbon_gap > 0 && alf_ribbon_repack(run, dir, ribbon_gap, &out, &gout, &rp)) goto done;
    } else {
        AsmProgress lprog;
        AsmProgress_begin(&lprog, "layer fill: pieces (fill only)", n_roots);
        alf_bridge_reset();
        for (size_t k = 0; k < n_roots; k++) {   /* (2026-11-02) nothing grows after this fill: it is the final one, a bridge */
            size_t r = (size_t)order[2*k+1];
            if (alf_piece(scratch, run, members+first[r], count[r], &out, &st, NULL, NULL, NULL, (int32_t)r, NULL, NULL, 0, NULL,
                          ALF_CLOSE_BRIDGE)) goto done;
            AsmProgress_step(&lprog, 1);
        }
        AsmProgress_end(&lprog);
        alf_bridge_log("layer fill");
    }
    /* the fill alone, the growth alone, and the render mesh: every registered source face, then the fill, then the growth */
    snprintf(path, sizeof path, "%s/stage6_fill.vmesh", dir);
    if (out.nf && MeshBin_write_uv64(path, out.xyz, out.nv, out.faces, out.nf, out.uv)) goto done;
    snprintf(path, sizeof path, "%s/stage6_fill_chart.i32", dir);
    { FILE *fp = fopen(path, "wb"); if (!fp) goto done; int ok = out.nv == 0 || fwrite(out.chart, sizeof *out.chart, out.nv, fp) == out.nv; if (fclose(fp)) ok = 0; if (!ok) goto done; }
    if (growing) {
        snprintf(path, sizeof path, "%s/stage6_grow.vmesh", dir);
        if (gout.nf && MeshBin_write_uv64(path, gout.xyz, gout.nv, gout.faces, gout.nf, gout.uv)) goto done;
        snprintf(path, sizeof path, "%s/stage6_grow_chart.i32", dir);
        { FILE *fp = fopen(path, "wb"); if (!fp) goto done; int ok = gout.nv == 0 || fwrite(gout.chart, sizeof *gout.chart, gout.nv, fp) == gout.nv; if (fclose(fp)) ok = 0; if (!ok) goto done; }
    }
    size_t snv = 0, snf = 0;
    for (size_t c = 0; c < nc; c++) if (AsmChart_registered(run->charts+c)) { snv += run->charts[c].nv; snf += run->charts[c].nf; }
    if (snv+out.nv+gout.nv > INT32_MAX) goto done;
    rxyz = malloc(3*(snv+out.nv+gout.nv)*sizeof *rxyz); ruv = malloc(2*(snv+out.nv+gout.nv)*sizeof *ruv);
    rfaces = malloc(3*(snf+out.nf+gout.nf)*sizeof *rfaces);
    if (!rxyz || !ruv || !rfaces) goto done;
    size_t at = 0, ft = 0;
    for (size_t c = 0; c < nc; c++) if (AsmChart_registered(run->charts+c)) {
        const AsmChart *ch = run->charts+c;
        for (size_t v = 0; v < ch->nv; v++) { for (int d = 0; d < 3; d++) rxyz[3*(at+v)+(size_t)d] = ch->xyz[3*v+(size_t)d]; AsmChart_point(ch, v, ruv+2*(at+v)); }
        for (size_t t = 0; t < 3*ch->nf; t++) rfaces[3*ft+t] = (int32_t)at+ch->faces[t];
        at += ch->nv; ft += ch->nf;
    }
    const AlfOut *parts[2] = {&out, &gout};
    for (int q = 0; q < 2; q++) {
        const AlfOut *o = parts[q];
        if (o->nv) { memcpy(rxyz+3*at, o->xyz, 3*o->nv*sizeof *rxyz); memcpy(ruv+2*at, o->uv, 2*o->nv*sizeof *ruv); }
        for (size_t t = 0; t < 3*o->nf; t++) rfaces[3*ft+t] = (int32_t)at+o->faces[t];
        at += o->nv; ft += o->nf;
    }
    snprintf(path, sizeof path, "%s/stage6_filled.vmesh", dir);
    if (MeshBin_write_uv64(path, rxyz, at, rfaces, ft, ruv)) goto done;
    st.seconds = ves_clock_sec()-started;
    if (growing) {
        gst.seconds = st.seconds;
        snprintf(path, sizeof path, "%s/piece_grow.json", dir); FILE *gj = fopen(path, "wb"); if (!gj) goto done;
        static const double radii[] = ASM_GROW_RADII; char rtext[256]; size_t rl = 0; rtext[0] = 0;
        for (size_t k = 0; k < sizeof radii/sizeof radii[0] && rl+16 < sizeof rtext; k++) rl += (size_t)snprintf(rtext+rl, sizeof rtext-rl, "%s%g", k ? "," : "", radii[k]);
        size_t kept = gst.nodes+gst.gap_filled-gst.resolved_overlap-gst.resolved_detached;
        int gok = fprintf(gj, "{\"schema\":\"native-piece-grow-v2\",\"doc\":\"post-layout growth of every laid-out piece into the material the "
            "prediction missed: band by band from the piece, the band's 3-D points solved against the F0 probability ridge along "
            "their normals, the grid's metric and the thin plate (normal preservation), re-traced and re-solved trace_runs times; "
            "pieces grow in parallel and a larger piece's growth keeps what two would show (asm_piece_grow.inc, alf_resolve); faces "
            "in stage6_grow.vmesh (4 x 4, 2 x 2 and single grid cells), appended to the render mesh\",\"pieces\":%zu,\"pieces_grown\":%zu,"
            "\"grown_nodes\":%zu,\"grown_area\":%.6f,\"grown_nodes_before_resolution\":%zu,\"resolved_overlap\":%zu,\"resolved_detached\":%zu,"
            "\"gap_filled\":%zu,\"gap_refused\":%zu,\"gap_close\":%g,"
            "\"threads\":%d,\"grown_faces\":%zu,\"candidates\":%zu,\"rings\":%zu,\"levels\":%zu,"
            "\"solves\":%zu,\"solves_failed\":%zu,\"solve_unknowns_max\":%zu,\"solve_seconds\":%.3f,"
            "\"refused\":{\"no_ridge\":%zu,\"ridge_too_far\":%zu,\"ambiguous\":%zu,\"merged_band\":%zu,\"ct_gap\":%zu,\"fibre_turn\":%zu,"
            "\"other_piece\":%zu,\"self_stack\":%zu,\"stretch\":%zu},\"evidence\":{\"probability\":true,\"ct\":%s,\"fibre\":%s},"
            "\"constants\":{\"radii\":[%s],\"search_vox\":%g,\"step_vox\":%g,\"p_lo\":%g,\"prominence\":%g,\"prominence_reach_vox\":%g,\"ambig_vox\":%g,\"ambig_ratio\":%g,"
            "\"ct_gap\":%g,\"fibre_min\":%g,\"fibre_turn_deg\":%g,\"other_vox\":%g,\"self_vox\":%g,\"self_uv\":%g,\"self_uv_grown\":%g,\"band\":%d,\"band_snap_vox\":%g,"
            "\"prominence_full\":%g,\"fit_tol\":%g,\"metric\":%g,\"bend\":%g,\"prox\":%g,\"trace_runs\":%d,\"trace_sigma\":%g,\"stretch\":%g,"
            "\"beyond_frac\":%g,\"beyond_min\":%g,\"beyond_max\":%g},\"ribbon_repack\":{\"repacked\":%s,\"regions\":%zu,\"moved\":%zu,"
            "\"width\":%.17g,\"height\":%.17g,\"max_shift\":%.17g},\"seconds\":%.3f}\n",
            gst.pieces_tried, gst.pieces_grown, kept, (double)kept*ASM_FILL_GRID_VOX*ASM_FILL_GRID_VOX, gst.nodes+gst.gap_filled, gst.resolved_overlap,
            gst.resolved_detached, gst.gap_filled, gst.gap_refused, (double)ASM_GROW_GAP_CLOSE, (int)alf_threads(), gst.faces, gst.candidates,
            gst.rings, gst.levels, gst.solves, gst.solve_failed, gst.solve_unknowns_max, gst.solve_seconds,
            gst.refused_none, gst.refused_far, gst.refused_ambig, gst.refused_thick, gst.refused_gap, gst.refused_fibre,
            gst.refused_other, gst.refused_self, gst.refused_stretch, ev->ct ? "true" : "false", ev->fp ? "true" : "false", rtext, (double)ASM_GROW_SEARCH_VOX,
            (double)ASM_GROW_STEP_VOX, (double)ASM_GROW_P_LO, (double)ASM_GROW_PROMINENCE, (double)ASM_GROW_PROM_REACH_VOX,
            (double)ASM_GROW_AMBIG_VOX, (double)ASM_GROW_AMBIG_RATIO,
            (double)ASM_GROW_CT_GAP, (double)ASM_GROW_FIBRE_MIN, (double)ASM_GROW_FIBRE_TURN_DEG, (double)ASM_GROW_OTHER_VOX,
            (double)ASM_GROW_SELF_VOX, (double)ASM_GROW_SELF_UV, (double)ASM_GROW_SELF_UV_GROWN, (int)ASM_GROW_BAND, (double)ASM_GROW_BAND_SNAP_VOX, (double)ASM_GROW_PROM_FULL,
            (double)ASM_GROW_FIT_TOL, (double)ASM_GROW_METRIC, (double)ASM_GROW_BEND, (double)ASM_GROW_PROX, (int)ASM_GROW_TRACE_RUNS,
            (double)ASM_GROW_TRACE_SIGMA, (double)ASM_GROW_STRETCH, (double)ASM_GROW_BEYOND_FRAC, (double)ASM_GROW_BEYOND_MIN,
            (double)ASM_GROW_BEYOND_MAX, rp.regions ? "true" : "false", rp.regions, rp.moved, rp.width, rp.height, rp.max_shift,
            gst.seconds) >= 0;
        if (fclose(gj)) gok = 0;
        if (!gok) goto done;
        fprintf(stderr, "[piece grow] %zu of %zu pieces grew: %zu nodes kept (%.0f vox^2, %zu faces) from %zu candidates in %zu rings, %zu solves "
                        "(%zu failed, at most %zu unknowns, %.1f s); refused: no ridge %zu, too far %zu, ambiguous %zu, merged %zu, CT gap %zu, "
                        "fibre turn %zu, other piece %zu, self %zu, stretch %zu; holes and slots filled after the growth %zu (%zu refused)\n",
                gst.pieces_grown, gst.pieces_tried, kept, (double)kept*ASM_FILL_GRID_VOX*ASM_FILL_GRID_VOX, gst.faces, gst.candidates,
                gst.rings, gst.solves, gst.solve_failed, gst.solve_unknowns_max, gst.solve_seconds, gst.refused_none, gst.refused_far,
                gst.refused_ambig, gst.refused_thick, gst.refused_gap, gst.refused_fibre, gst.refused_other, gst.refused_self, gst.refused_stretch,
                gst.gap_filled, gst.gap_refused);
    }
    if (rp.regions) {
        if (width) *width = rp.width;
        if (height) *height = rp.height;
        fprintf(stderr, "[piece grow] ribbon re-packed around the growth: %zu regions, %zu moved (at most %.0f vox), %.1f x %.1f vox\n",
                rp.regions, rp.moved, rp.max_shift, rp.width, rp.height);
    }
    snprintf(path, sizeof path, "%s/layer_fill.json", dir); FILE *js = fopen(path, "wb"); if (!js) goto done;
    int okay = alf_write_stats(js, &st);
    if (fclose(js)) okay = 0;
    fprintf(stderr, "[layer fill] %zu pieces: %zu holes, %zu completely and %zu partly filled (%.0f vox^2, %zu fill faces), "
                    "%zu wholly or partly open (%.0f vox^2) in %.1f s\n",
            st.pieces, st.holes, st.holes_complete, st.holes_partial, st.fill_area, st.fill_faces,
            st.holes_unfilled+st.holes_partial, st.open_area, st.seconds);
    if (okay) rc = 0;
done:
    free(out.xyz); free(out.uv); free(out.faces); free(out.chart); free(rxyz); free(ruv); free(rfaces);
    free(gout.xyz); free(gout.uv); free(gout.faces); free(gout.chart); free(order); apg_hash_free(&hash);
    Arena_dispose(&scratch); return rc;
}

/* ---- the growth's selftest (asm_piece_grow.inc on alf_piece's grid) ------------------------------------------- */

/* a single-chunk 128^3 uint8 zarr at root holding vol */
static int apg_test_zarr(const char *root, const uint8_t *vol)
{
    char path[1024];
    ves_mkdir(root);
    snprintf(path, sizeof path, "%s/0", root); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/0/.zarray", root);
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    fprintf(f, "{\"shape\":[128,128,128],\"chunks\":[128,128,128],\"dtype\":\"|u1\",\"fill_value\":0,\"order\":\"C\",\"filters\":null,"
               "\"dimension_separator\":\"/\",\"compressor\":null,\"zarr_format\":2}");
    fclose(f);
    snprintf(path, sizeof path, "%s/0/0", root); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/0/0/0", root); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/0/0/0/0", root);
    f = fopen(path, "wb"); if (!f) return -1;
    int ok = fwrite(vol, 1, (size_t)128*128*128, f) == (size_t)128*128*128;
    if (fclose(f)) ok = 0;
    return ok ? 0 : -1;
}

/* case 'cylinder' (4): the sheet is the cylinder of radius APG_TEST_RC about the y axis through (z0 + RC, x = 50) */
#define APG_TEST_RC 50.0
static double apg_test_cyl(double z, double x, int z0) { return fabs(hypot(z-((double)z0+APG_TEST_RC), x-50.0)-APG_TEST_RC); }

/* the sheet's probability at depth z for column x (case 'step': z0 + 3 past x = 50; 'two': a second sheet z0 + 5;
 * 'cylinder': around the cylinder) */
static double apg_test_p(int z, int x, int z0, int kind)
{
    if (kind == 4) { double d = apg_test_cyl(z, x, z0); return 0.27*exp(-d*d/(2*1.2*1.2)); }
    if (kind == 5 && x >= 40 && x < 60 && (x-40)%5 == 2) return 0;   /* 'comb': the ridge breaks on every fifth column of the bay */
    double c = (double)z0 + (kind == 2 && x >= 50 ? 3.0 : 0.0), g = 0.27*exp(-(z-c)*(z-c)/(2*1.2*1.2));
    if (kind == 1) g = fmax(g, 0.27*exp(-(z-(c+5))*(z-(c+5))/(2*1.2*1.2)));
    return g;
}

/* One U-shaped chart (a bay open to the top) on the plane z = Z0, UV = (x, y), 3-D (Z0, y + 30, x + 30); a
 * sub-threshold probability sheet everywhere.  kind 0: the bay fills, on the plane; kind 1: a second sheet 5 vox off
 * is never taken; kind 2: the sheet steps 3 vox at x = 50 (u = 20) and the growth stops there; kind 3: another piece
 * holds part of the bay and the growth stops short of it; kind 4 (v4): an L-shaped chart (u < 6 or v < 6) on a
 * cylinder curving along u (radius APG_TEST_RC, UV = arc length) grows out over the rest of its box, on the cylinder,
 * keeping the grid's 1 vox spacing (v3's raw-Jacobian extrapolation stretched such growth).  Every case: no grid edge
 * of the growth more than 10% off 1 vox.  Returns failures. */
static int apg_test_case(const char *dir, int kind, size_t *grown_out)
{
    enum { K = 41, Z0 = 40 };
    Arena_T arena = Arena_new(); int fails = 0;
    uint8_t *vol = malloc((size_t)128*128*128), *ct = malloc((size_t)128*128*128);
    char proot[700], croot[700];
    if (!vol || !ct) { free(vol); free(ct); Arena_dispose(&arena); return 1; }
    for (int z = 0; z < 128; z++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) {
        size_t k = ((size_t)z*128+(size_t)y)*128+(size_t)x;
        vol[k] = (uint8_t)lrint(255.0*apg_test_p(z, x, Z0, kind == 3 ? 0 : kind));
        double cz = (double)Z0+(kind == 2 && x >= 50 ? 3.0 : 0.0), dz = kind == 4 ? apg_test_cyl(z, x, Z0) : z-cz;
        ct[k] = (uint8_t)lrint(60.0+80.0*exp(-dz*dz/(2*1.5*1.5)));
    }
    snprintf(proot, sizeof proot, "%s/prob%d.zarr", dir, kind); snprintf(croot, sizeof croot, "%s/ct%d.zarr", dir, kind);
    if (apg_test_zarr(proot, vol) || apg_test_zarr(croot, ct)) fails++;
    free(vol); free(ct);
    float *xyz = ARENA_ALLOC(arena, 3*K*K*sizeof *xyz); float *uv = ARENA_ALLOC(arena, 2*K*K*sizeof *uv);
    int32_t *faces = ARENA_ALLOC(arena, 6*(K-1)*(K-1)*sizeof *faces); size_t nf = 0;
    for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
        size_t v = (size_t)(y*K+x); xyz[3*v] = Z0; xyz[3*v+1] = (float)(y+30); xyz[3*v+2] = (float)(x+30); uv[2*v] = (float)x; uv[2*v+1] = (float)y;
        if (kind == 4) {
            double th = (x-20.0)/APG_TEST_RC;
            xyz[3*v] = (float)((double)Z0+APG_TEST_RC-APG_TEST_RC*cos(th)); xyz[3*v+2] = (float)(50.0+APG_TEST_RC*sin(th));
        }
    }
    for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) {
        if (kind == 4 ? (x >= 6 && y >= 6) : (x >= 10 && x < 30 && y >= 12)) continue;   /* the bay: u 10..30, v 12..40, open at the top */
        int32_t a = y*K+x, b = a+1, c = a+K+1, d = a+K;
        int32_t t[6] = {a, b, c, a, c, d}; memcpy(faces+3*nf, t, sizeof t); nf += 2;
    }
    AsmChart ch; memset(&ch, 0, sizeof ch); ch.id = 0; ch.nv = K*K; ch.nf = nf; ch.xyz = xyz; ch.uv = uv; ch.faces = faces;
    ch.placed = 1; ch.placement_state = ASM_PLACE_ROOT;
    AsmRun run = {0}; run.arena = arena; run.charts = &ch; run.n_charts = 1;
    ZarrU8 zp, zc; ApgEvidence ev; memset(&ev, 0, sizeof ev);
    if (ZarrU8_open(&zp, proot) || ZarrU8_open(&zc, croot)) { Arena_dispose(&arena); return fails+1; }
    ev.prob = &zp; ev.ct = &zc;
    ApgHash hash; if (apg_hash_init(&hash, 4*K*K, ASM_GROW_HASH_CELL)) { Arena_dispose(&arena); return fails+1; }
    for (size_t v = 0; v < ch.nv; v++) apg_hash_add(&hash, xyz+3*v, uv[2*v], uv[2*v+1], 0);
    if (kind == 3) {                                          /* another piece in the bay's upper half: v 26..40 */
        for (int y = 26; y < K; y++) for (int x = 10; x < 30; x++) { float p[3] = {Z0, (float)(y+30), (float)(x+30)}; apg_hash_add(&hash, p, x, y, 7); }
    }
    if (kind == 6) {                                          /* left-out charts: one on the bay's sheet, one 3 vox above its top */
        for (int y = 20; y <= 25; y++) for (int x = 15; x <= 20; x++) { float p[3] = {Z0, (float)(y+30), (float)(x+30)}; apg_hash_add(&hash, p, 0, 0, APG_ABSORBABLE); }
        for (int y = 32; y < K; y++) for (int x = 10; x <= 30; x++) { float p[3] = {Z0+3, (float)(y+30), (float)(x+30)}; apg_hash_add(&hash, p, 0, 0, APG_ABSORBABLE); }
    }
    AlfOut out, gout; memset(&out, 0, sizeof out); memset(&gout, 0, sizeof gout);
    AlfStats st; memset(&st, 0, sizeof st); ApgStats gst; memset(&gst, 0, sizeof gst);
    size_t only = 0;
    if (kind == 2) { apg_trace_u = 21; apg_trace_v = 22; }
    {   /* the growing phase, then the resolution that makes the faces (alf_grow_all's G and R for one piece) */
        ApgHash local, resolved; ApgGrown grown; memset(&grown, 0, sizeof grown);
        memset(&local, 0, sizeof local); memset(&resolved, 0, sizeof resolved);
        if (apg_hash_init(&local, 4*K*K, ASM_GROW_HASH_CELL) || apg_hash_init(&resolved, 16, ASM_GROW_HASH_CELL) ||
            alf_piece(arena, &run, &only, 1, &out, &st, &ev, &hash, &local, 0, &grown, &gst, 0, NULL, 0) ||
            alf_resolve(arena, &grown, 0, &resolved, &gout, &gst, NULL)) fails++;
        alf_grown_free(&grown); apg_hash_free(&local); apg_hash_free(&resolved);
    }
    apg_trace_u = apg_trace_v = -1;
    double worst = 0, stretch = 0; size_t past_step = 0, into_other = 0, under_layer = 0;
    for (size_t v = 0; v < gout.nv; v++) {             /* grown nodes only: the bay's interior (its walls are the chart) */
        double z = gout.xyz[3*v], u = gout.uv[2*v], w = gout.uv[2*v+1];
        if (kind == 4) { worst = fmax(worst, apg_test_cyl(z, gout.xyz[3*v+2], Z0)); continue; }
        if (!(u > 10.5 && u < 29.5 && w > 12.5)) continue;
        if (kind == 6) under_layer += w >= 29.5;
        double want = (kind == 2 && u >= 20) ? Z0+3 : Z0;
        if (kind == 2 && u >= 20.5) { past_step++; if (past_step <= 3) fprintf(stderr, "    past the step: u %.1f v %.1f z %.2f\n", u, w, z); }
        if (kind == 3 && w >= 24.5) into_other++;
        worst = fmax(worst, fabs(z-want));
    }
    for (size_t t = 0; t < gout.nf; t++) for (int e = 0; e < 3; e++) {   /* the growth's grid edges (1, 2 or 4 steps): as long in 3-D */
        size_t a = (size_t)gout.faces[3*t+(size_t)e], b = (size_t)gout.faces[3*t+(size_t)(e+1)%3];
        double du = gout.uv[2*b]-gout.uv[2*a], dv = gout.uv[2*b+1]-gout.uv[2*a+1], l2 = 0, len = sqrt(du*du+dv*dv);
        if ((fabs(du) > 1e-6 && fabs(dv) > 1e-6) || !(len > .5)) continue;
        for (int d = 0; d < 3; d++) { double q = (double)gout.xyz[3*b+(size_t)d]-gout.xyz[3*a+(size_t)d]; l2 += q*q; }
        stretch = fmax(stretch, fabs(sqrt(l2)/len-1));
    }
    if (!(stretch < 0.1)) fails++;
    double fragment_area = 0;                                 /* kind 6: grown face area over the coplanar fragment */
    for (size_t t = 0; kind == 6 && t < gout.nf; t++) {
        const int32_t *tri = gout.faces+3*t; double cu = 0, cv = 0;
        for (int k = 0; k < 3; k++) { cu += gout.uv[2*(size_t)tri[k]]/3; cv += gout.uv[2*(size_t)tri[k]+1]/3; }
        if (!(cu >= 15 && cu <= 20 && cv >= 20 && cv <= 25)) continue;
        double au = gout.uv[2*(size_t)tri[1]]-gout.uv[2*(size_t)tri[0]], av = gout.uv[2*(size_t)tri[1]+1]-gout.uv[2*(size_t)tri[0]+1];
        double bu = gout.uv[2*(size_t)tri[2]]-gout.uv[2*(size_t)tri[0]], bv = gout.uv[2*(size_t)tri[2]+1]-gout.uv[2*(size_t)tri[0]+1];
        fragment_area += .5*fabs(au*bv-bu*av);
    }
    *grown_out = gst.nodes;
    size_t orphans = 0;                                   /* every grown vertex carries its rim chart */
    for (size_t v = 0; v < gout.nv; v++) orphans += gout.chart[v] < 0;
    if (orphans) { fprintf(stderr, "    %zu grown vertices without a chart\n", orphans); fails++; }
    /* the bay holds 19 x 27 empty nodes inside the grid's two-step margin (u 11..29, v 13..39) */
    if (kind == 0 && !(gst.nodes >= 400 && worst < 0.3)) fails++;
    if (kind == 1 && !(gst.nodes >= 400 && worst < 0.3)) fails++;
    if (kind == 2 && !(past_step == 0 && gst.nodes > 100 && worst < 0.3)) fails++;
    if (kind == 3 && !(into_other == 0 && gst.nodes > 100 && worst < 0.3)) fails++;
    /* the L's open box holds 34 x 34 empty nodes (u, v 7..40) */
    if (kind == 4 && !(gst.nodes >= 1000 && worst < 0.3)) fails++;
    /* the comb: F0 breaks on every fifth column of the bay while the CT sheet runs on.  (v11h) With the CT band on, the
     * growth itself takes the broken columns, on the sheet (ct_band > 0); off, the growth leaves them and the fill after it
     * closes them on the sheet (gap_filled > 0) */
    if (kind == 5 && !((ASM_GROW_CT_BAND ? gst.ct_band > 0 && gst.nodes >= 480 : gst.gap_filled > 0 && gst.nodes+gst.gap_filled >= 480) && worst < 0.3)) fails++;
    if (kind == 5) fprintf(stderr, "    comb: %zu nodes grown (%zu on the CT band where F0 is broken), %zu gap-filled after\n", gst.nodes, gst.ct_band, gst.gap_filled);
    /* left-out charts: the growth runs over the one on its sheet and keeps the contact bound from the one above */
    if (kind == 6) {
        if (!(gst.nodes >= 200 && worst < 0.3 && under_layer == 0 && fragment_area >= 15)) fails++;
        fprintf(stderr, "    left-out charts: %.0f vox^2 grown over the coplanar fragment (5 x 5), %zu grown vertices under the layer 3 vox "
                        "above\n", fragment_area, under_layer);
    }
    fprintf(stderr, "  piece grow case %d: %zu nodes grown (%zu faces), worst off-sheet %.3f vox, worst grid edge %.3f vox off 1, past the "
                    "step %zu, into the other piece %zu; %zu solves (%zu failed); refused none %zu far %zu ambiguous %zu merged %zu gap %zu "
                    "other %zu self %zu stretch %zu; filled after %zu (refused %zu): %s\n", kind, gst.nodes, gst.faces, worst, stretch, past_step,
            into_other, gst.solves, gst.solve_failed, gst.refused_none, gst.refused_far, gst.refused_ambig, gst.refused_thick, gst.refused_gap,
            gst.refused_other, gst.refused_self, gst.refused_stretch, gst.gap_filled, gst.gap_refused, fails ? "FAIL" : "ok");
    free(out.xyz); free(out.uv); free(out.faces); free(out.chart); free(gout.xyz); free(gout.uv); free(gout.faces); free(gout.chart);
    apg_hash_free(&hash); ZarrU8_close(&zp); ZarrU8_close(&zc); Arena_dispose(&arena);
    return fails;
}

/* Two pieces on one sheet (case 0's z = 40 volumes in dir): A, an L (u < 6 or v < 6 over a 60 x 60 box), and B, a
 * smaller U (nodes 16..36, 3 vox walls, its bay open at the top) standing inside A's open box in 3-D, in a frame of its
 * own.  Both grow into B's bay.  The whole run (alf_run: the fill phase, the parallel growth, the resolution) keeps A's
 * growth there and drops B's wherever A's already shows the papyrus: no two pieces' grown surfaces within 1.5 vox. */
static int apg_test_overlap(const char *dir)
{
    enum { K = 61, Z0 = 40, B0 = 16, KB = 21 };          /* A's box reaches 24 vox past B's top: room to go round B into its bay */
    Arena_T arena = Arena_new(); int fails = 0;
    char proot[700], croot[700], out_dir[700], path[800], text[4096] = {0};
    snprintf(proot, sizeof proot, "%s/prob0.zarr", dir); snprintf(croot, sizeof croot, "%s/ct0.zarr", dir);
    snprintf(out_dir, sizeof out_dir, "%s/overlap_run", dir);
    float *ax = ARENA_ALLOC(arena, 3*K*K*sizeof *ax), *au = ARENA_ALLOC(arena, 2*K*K*sizeof *au);
    int32_t *af = ARENA_ALLOC(arena, 6*(K-1)*(K-1)*sizeof *af); size_t anf = 0;
    for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
        size_t v = (size_t)(y*K+x); ax[3*v] = Z0; ax[3*v+1] = (float)(y+30); ax[3*v+2] = (float)(x+30); au[2*v] = (float)x; au[2*v+1] = (float)y;
    }
    for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) {
        if (x >= 6 && y >= 6) continue;
        int32_t a = y*K+x, t[6] = {a, a+1, a+K+1, a, a+K+1, a+K}; memcpy(af+3*anf, t, sizeof t); anf += 2;
    }
    float *bx = ARENA_ALLOC(arena, 3*KB*KB*sizeof *bx), *bu = ARENA_ALLOC(arena, 2*KB*KB*sizeof *bu);
    int32_t *bf = ARENA_ALLOC(arena, 6*(KB-1)*(KB-1)*sizeof *bf); size_t bnf = 0;
    /* (v9p) B half a voxel off A's lattice in y and x: on the lattice, A's nodes beside B's arms sat at exactly the guard's
     * 4 vox from them, and solver rounding (0.03 vox: the fill's SOR against its exact continuation) decided 8 vox^2 of the
     * bay either way */
    for (int y = 0; y < KB; y++) for (int x = 0; x < KB; x++) {
        size_t v = (size_t)(y*KB+x); bx[3*v] = Z0; bx[3*v+1] = (float)(y+B0+30)+0.5f; bx[3*v+2] = (float)(x+B0+30)+0.5f;
        bu[2*v] = (float)(x+B0+100); bu[2*v+1] = (float)(y+B0);
    }
    for (int y = 0; y+1 < KB; y++) for (int x = 0; x+1 < KB; x++) {
        if (x >= 3 && x < KB-1-3 && y >= 3) continue;
        int32_t a = y*KB+x, t[6] = {a, a+1, a+KB+1, a, a+KB+1, a+KB}; memcpy(bf+3*bnf, t, sizeof t); bnf += 2;
    }
    {   /* vertices no face uses lie off the sheet (every laid-out vertex joins the hash; a mesher's charts have none) */
        uint8_t *used_a = ARENA_CALLOC(arena, K*K, 1), *used_b = ARENA_CALLOC(arena, KB*KB, 1);
        for (size_t t = 0; t < 3*anf; t++) used_a[af[t]] = 1;
        for (size_t t = 0; t < 3*bnf; t++) used_b[bf[t]] = 1;
        for (size_t v = 0; v < (size_t)(K*K); v++) if (!used_a[v]) ax[3*v] = 120;
        for (size_t v = 0; v < (size_t)(KB*KB); v++) if (!used_b[v]) bx[3*v] = 120;
    }
    AsmChart ch[2]; memset(ch, 0, sizeof ch);
    ch[0].id = 0; ch[0].nv = K*K; ch[0].nf = anf; ch[0].xyz = ax; ch[0].uv = au; ch[0].faces = af; ch[0].area3d = 684;
    ch[1].id = 1; ch[1].nv = KB*KB; ch[1].nf = bnf; ch[1].xyz = bx; ch[1].uv = bu; ch[1].faces = bf; ch[1].area3d = 162;
    for (int c = 0; c < 2; c++) { ch[c].placed = 1; ch[c].placement_state = ASM_PLACE_ROOT; }
    AsmRun run = {0}; run.arena = arena; run.charts = ch; run.n_charts = 2;
    ZarrU8 zp, zc; ApgEvidence ev; memset(&ev, 0, sizeof ev);
    if (ZarrU8_open(&zp, proot) || ZarrU8_open(&zc, croot)) { Arena_dispose(&arena); return 1; }
    ev.prob = &zp; ev.ct = &zc;
    size_t na = 0, nb = 0, close_pairs = 0; double in_bay = 0;   /* in_bay: A's grown face area in B's bay (vox^2) */
    if (alf_run(&run, out_dir, &ev, 0, NULL, NULL, NULL, NULL)) fails++;
    else {
        MeshBinData mb; memset(&mb, 0, sizeof mb);
        snprintf(path, sizeof path, "%s/stage6_grow.vmesh", out_dir);
        int32_t *chart = NULL;
        if (MeshBin_read_precise_arena(arena, path, &mb)) fails++;
        else {
            chart = ARENA_ALLOC(arena, (mb.nv ? mb.nv : 1)*sizeof *chart);
            snprintf(path, sizeof path, "%s/stage6_grow_chart.i32", out_dir);
            FILE *fp = fopen(path, "rb");
            if (!fp || fread(chart, sizeof *chart, mb.nv, fp) != mb.nv) fails++;
            if (fp) fclose(fp);
        }
        for (size_t v = 0; !fails && v < mb.nv; v++) {
            const float *p = mb.verts+3*v;
            if (chart[v] == 0) na++; else nb++;
            if (chart[v] != 0) continue;
            for (size_t w = 0; w < mb.nv; w++) {
                if (chart[w] != 1) continue;
                const float *q = mb.verts+3*w; double d2 = 0;
                for (int d = 0; d < 3; d++) d2 += ((double)p[d]-q[d])*((double)p[d]-q[d]);
                close_pairs += d2 < 1.5*1.5;
            }
        }
        for (size_t f = 0; !fails && f < mb.nf; f++) {        /* A's faces with their centroid in B's bay */
            const int32_t *tri = mb.faces+3*f; double c[3] = {0, 0, 0};
            if (chart[tri[0]] != 0 || chart[tri[1]] != 0 || chart[tri[2]] != 0) continue;
            for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++) c[d] += mb.verts[3*(size_t)tri[k]+(size_t)d]/3.0;
            if (!(c[2] > 51 && c[2] < 61 && c[1] > 51 && c[1] < 65)) continue;
            size_t i0 = 2*(size_t)tri[0], i1 = 2*(size_t)tri[1], i2 = 2*(size_t)tri[2];
            double u1 = MeshBin_uv(&mb, i1)-MeshBin_uv(&mb, i0), v1 = MeshBin_uv(&mb, i1+1)-MeshBin_uv(&mb, i0+1);
            double u2 = MeshBin_uv(&mb, i2)-MeshBin_uv(&mb, i0), v2 = MeshBin_uv(&mb, i2+1)-MeshBin_uv(&mb, i0+1);
            in_bay += .5*fabs(u1*v2-u2*v1);
        }
        snprintf(path, sizeof path, "%s/piece_grow.json", out_dir);
        FILE *fp = fopen(path, "rb");
        if (fp) { size_t got = fread(text, 1, sizeof text-1, fp); text[got] = 0; fclose(fp); }
    }
    const char *ov = strstr(text, "\"resolved_overlap\":"); long overlap = ov ? strtol(ov+19, NULL, 10) : -1;
    if (close_pairs || in_bay < 50 || overlap <= 0) fails++;
    fprintf(stderr, "  piece grow overlap: A %zu grown-mesh vertices (%.0f vox^2 in B's bay), B %zu; %zu A-B pairs within 1.5 vox; %ld B nodes "
                    "resolved to A: %s\n", na, in_bay, nb, close_pairs, overlap, fails ? "FAIL" : "ok");
    ZarrU8_close(&zp); ZarrU8_close(&zc); Arena_dispose(&arena);
    return fails;
}

/* The ribbon re-pack (v5): two regions in a row, [0,10]^2 and [42,52] x [0,10], 32 apart; the first grew 2 past its
 * box to the right and 3 below it.  The first moves up 3, the second right 2; region_pack.csv's du / dv follow. */
static int alf_repack_selftest(const char *dir)
{
    char path[700], text[1024] = {0}; int fails = 0;
    snprintf(path, sizeof path, "%s/region_pack.csv", dir);
    FILE *fp = fopen(path, "wb"); if (!fp) return 1;
    fprintf(fp, "chart,protected_region,du,dv,origin_u,origin_v,cosine,sine,sequence,approx_turn_lo,approx_turn_hi,source_supported_charts,mirror\n"
                "0,0,0,0,0,0,1,0,0,0,0,0,0\n1,1,42,0,0,0,1,0,1,0,0,0,0\n");
    fclose(fp);
    double uv0[6] = {0, 0, 10, 0, 0, 10}, uv1[6] = {42, 0, 52, 0, 42, 10};
    float xyz[9] = {0}, own_uv[6] = {0};                  /* a chart is in the layout only with its own uv */
    AsmChart ch[2]; memset(ch, 0, sizeof ch);
    for (int c = 0; c < 2; c++) { ch[c].id = c; ch[c].nv = 3; ch[c].xyz = xyz; ch[c].uv = own_uv; ch[c].placed = 1; ch[c].placement_state = ASM_PLACE_ROOT; }
    ch[0].placed_uv = uv0; ch[1].placed_uv = uv1;
    AsmRun run = {0}; run.charts = ch; run.n_charts = 2;
    AlfOut out, gout; memset(&out, 0, sizeof out); memset(&gout, 0, sizeof gout);
    if (alf_reserve(&gout, 2, 0)) return 1;
    gout.nv = 2; gout.uv[0] = 12; gout.uv[1] = 5; gout.uv[2] = 5; gout.uv[3] = -3; gout.chart[0] = gout.chart[1] = 0;
    for (int k = 0; k < 6; k++) gout.xyz[k] = 0;
    AlfRepack rp;
    if (alf_ribbon_repack(&run, dir, 32, &out, &gout, &rp)) fails++;
    fp = fopen(path, "rb");
    if (fp) { size_t got = fread(text, 1, sizeof text-1, fp); text[got] = 0; fclose(fp); }
    if (!(fabs(uv0[1]-3) < 1e-12 && fabs(uv0[0]) < 1e-12 && fabs(uv1[0]-44) < 1e-12 && fabs(uv1[1]) < 1e-12)) fails++;
    if (!(fabs(gout.uv[0]-12) < 1e-12 && fabs(gout.uv[1]-8) < 1e-12 && fabs(gout.uv[3]) < 1e-12)) fails++;
    if (!(rp.regions == 2 && rp.moved == 2 && fabs(rp.width-54) < 1e-12 && fabs(rp.height-13) < 1e-12)) fails++;
    if (!strstr(text, "\n0,0,0,3,0,0,1,0,0,0,0,0,0\n") || !strstr(text, "\n1,1,44,0,0,0,1,0,1,0,0,0,0\n")) fails++;
    fprintf(stderr, "  ribbon re-pack around the growth: %zu regions, %zu moved, %.0f x %.0f: %s\n", rp.regions, rp.moved, rp.width, rp.height,
            fails ? "FAIL" : "ok");
    free(gout.xyz); free(gout.uv); free(gout.faces); free(gout.chart);
    return fails;
}

/* The fold guard (v5e): against the piece's own growth (exact grid coordinates) a node within SELF_VOX of a grown node
 * more than SELF_UV_GROWN grid steps away is the same papyrus twice; against its laid-out source the layout's looser
 * SELF_UV holds; a grown neighbour a few steps away is the sheet continuing. */
static int apg_test_fold_guard(void)
{
    ApgHash local, laid; int fails = 0;
    if (apg_hash_init(&local, 64, ASM_GROW_HASH_CELL) || apg_hash_init(&laid, 64, ASM_GROW_HASH_CELL)) return 1;
    float p[3] = {10, 20, 30}, s[3] = {10, 20, 32};
    apg_hash_add(&local, p, 100, 100, 5); apg_hash_add(&laid, s, 100, 100, 5);
    double q[3] = {10, 20, 31.5}, n[3] = {1, 0, 0};
    int near_steps = apg_hash_conflict(&local, q, n, 5, 103, 100, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV_GROWN, NULL);
    int fold_grown = apg_hash_conflict(&local, q, n, 5, 100, 112, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV_GROWN, NULL);
    int fold_laid = apg_hash_conflict(&laid, q, n, 5, 100, 112, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, NULL);
    int fold_laid_far = apg_hash_conflict(&laid, q, n, 5, 100, 130, ASM_GROW_OTHER_VOX, ASM_GROW_SELF_VOX, ASM_GROW_SELF_UV, NULL);
    if (near_steps != 0 || fold_grown != 2 || fold_laid != 0 || fold_laid_far != 2) fails++;
    fprintf(stderr, "  piece grow fold guard: own growth 3 steps %d (0), 12 steps %d (2); laid-out source 12 steps %d (0), 30 steps %d "
                    "(2): %s\n", near_steps, fold_grown, fold_laid, fold_laid_far, fails ? "FAIL" : "ok");
    apg_hash_free(&local); apg_hash_free(&laid);
    return fails;
}

/* (2026-10-27) The growth spool's records file: records written by concurrent workers come back exactly (metadata and
 * full replays), a record's bytes are the per-piece file's, a damaged byte fails its section checksum and only its
 * record, an existing round directory is refused, and close leaves nothing behind. */
static uint64_t agsp_test_rng(uint64_t *x)
{ uint64_t z = (*x += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27))*0x94d049bb133111ebULL; return z ^ (z >> 31); }

static int agsp_test_same(const ApgGrown *a, const ApgGrown *b, int nodes)
{
    if (a->W != b->W || a->H != b->H || memcmp(&a->u0, &b->u0, 8) || memcmp(&a->v0, &b->v0, 8) || memcmp(&a->h, &b->h, 8) ||
        a->fronts.n != b->fronts.n || a->rims.n != b->rims.n) return 0;
    if (a->fronts.n && memcmp(a->fronts.f, b->fronts.f, a->fronts.n*sizeof *a->fronts.f)) return 0;
    if (a->rims.n && memcmp(a->rims.r, b->rims.r, a->rims.n*sizeof *a->rims.r)) return 0;
    if (!nodes) return b->n == 0;
    return a->n == b->n && (!a->n || (!memcmp(a->node, b->node, a->n*sizeof *a->node) && !memcmp(a->xyz, b->xyz, 3*a->n*sizeof *a->xyz) &&
                                     !memcmp(a->owner, b->owner, a->n*sizeof *a->owner) && !memcmp(a->state, b->state, a->n)));
}

/* (2026-10-27) alf_growth_dispatch: a permutation of the slots, the large pieces first in slot order, the rest in the Morton
 * order of their charts' box centre (the order reverses the pieces, so slot and piece differ) */
static int alf_selftest_dispatch(void)
{
    enum { N = 300, BIG = 5 };
    int fails = 0;
    AsmChart *charts = calloc(N, sizeof *charts);
    double *order = malloc(2*N*sizeof *order), *nodes = malloc(N*sizeof *nodes);
    size_t *members = malloc(N*sizeof *members), *first = malloc((N+1)*sizeof *first), *count = malloc(N*sizeof *count);
    size_t *seq = malloc(N*sizeof *seq);
    uint8_t *seen = calloc(N, 1);
    if (!charts || !order || !nodes || !members || !first || !count || !seq || !seen) fails++;
    else {
        uint64_t s = 7;
        for (size_t p = 0; p < N; p++) {                  /* piece p: chart p, a 10-vox box somewhere in 4000^3 */
            s = s*6364136223846793005ULL+1442695040888963407ULL;
            float c[3] = {(float)((s >> 20)%4000), (float)((s >> 34)%4000), (float)((s >> 48)%4000)};
            for (int d = 0; d < 3; d++) { charts[p].bbox_lo[d] = c[d]-5; charts[p].bbox_hi[d] = c[d]+5; }
            members[p] = p; first[p] = p; count[p] = 1;
        }
        first[N] = N;
        for (size_t k = 0; k < N; k++) { order[2*k] = (double)(N-k); order[2*k+1] = (double)(N-1-k); nodes[k] = k < BIG ? 1e6 : 100.0+(double)(k%7); }
        AsmRun run; memset(&run, 0, sizeof run); run.charts = charts; run.n_charts = N;
        if (alf_growth_dispatch(&run, order, N, members, first, count, nodes, 8, seq)) fails++;
        for (size_t i = 0; i < N && !fails; i++) if (seq[i] >= N || seen[seq[i]]++) fails++;
        for (size_t i = 0; i < N && !fails; i++) {
            if (!ASM_GROW_DISPATCH_BY_PLACE || i < BIG) { fails += seq[i] != i; continue; }
        }
        uint64_t prev = 0;
        for (size_t i = BIG; ASM_GROW_DISPATCH_BY_PLACE && i < N && !fails; i++) {
            const AsmChart *c = charts+(size_t)order[2*seq[i]+1]; uint32_t cell[3];
            for (int d = 0; d < 3; d++) { double centre = 0.5*((double)c->bbox_lo[d]+(double)c->bbox_hi[d]); cell[d] = centre > 0 ? (uint32_t)(centre/64.0) : 0; }
            uint64_t m = alf_morton3(cell[0], cell[1], cell[2]);
            if (m < prev || (m == prev && i > BIG && seq[i] < seq[i-1])) fails++;
            prev = m;
        }
    }
    free(charts); free(order); free(nodes); free(members); free(first); free(count); free(seq); free(seen);
    fprintf(stderr, "  growth dispatch: a permutation of the slots, the large pieces first, the rest by place: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

/* (2026-10-27) apg_prominence against the formula it replaced (fmin/fmax over every sample), on random profiles with ties,
 * zeros, NaN samples and every k and reach: the same double, bit for bit. */
static int apg_selftest_prominence(void)
{
    int fails = 0, checked = 0; uint64_t rng = 5;
    for (int trial = 0; trial < 4000; trial++) {
        double sm[APG_K];
        for (int k = 0; k < APG_K; k++) {
            uint64_t r = agsp_test_rng(&rng);
            sm[k] = r%11 == 0 ? 0.0 : r%17 == 0 ? NAN : (double)(r%64)/63.0;
        }
        for (int reach = 1; reach <= APG_K; reach += 3) for (int k = 0; k < APG_K; k++) {
            double lo = INFINITY, hi = INFINITY;
            for (int t = k-reach; t < k; t++) if (t >= 0) lo = fmin(lo, sm[t]);
            for (int t = k+1; t <= k+reach; t++) if (t < APG_K) hi = fmin(hi, sm[t]);
            double want = (isfinite(lo) && isfinite(hi)) ? sm[k]-fmax(lo, hi) : 0, got = apg_prominence(sm, k, reach);
            checked++;
            if (memcmp(&want, &got, sizeof want) && !(isnan(want) && isnan(got))) fails++;
        }
    }
    fprintf(stderr, "  piece grow ridge prominence on demand == fmin/fmax over every sample (%d cases): %s\n", checked, fails ? "FAIL" : "ok");
    return fails;
}

/* (2026-10-27) apg_solve_blocks with the ring's cache against without, bit for bit: random band systems of several
 * blocks (dense and TAUCS sizes, duplicate triplets) solved over three runs of new values, then a changed pattern and a
 * single-block system; the same solutions and the same split statistics. */
static int apg_selftest_band_cache(void)
{
    Arena_T arena = Arena_new(); int fails = 0, solves = 0; uint64_t rng = 31;
    /* (gjheap) one cache across the trials' bands -- reset between them, as the ring loop does -- so its kept buffers grow,
     * shrink in use and are reused; every trial's solves must still equal the uncached path's bit for bit */
    ApgBandCache shared; memset(&shared, 0, sizeof shared); size_t shared_grew = 0, shared_cap_t = 0;
    for (int trial = 0; trial < 6; trial++) {
        size_t nb = 40+(size_t)(agsp_test_rng(&rng)%260), cap = 64*nb, n = 0;
        int *row = malloc(cap*sizeof *row), *col = malloc(cap*sizeof *col); double *val = malloc(cap*sizeof *val);
        double *b = malloc(3*nb*sizeof *b), *x0 = malloc(3*nb*sizeof *x0), *x1 = malloc(3*nb*sizeof *x1), *x2 = malloc(3*nb*sizeof *x2);
        if (!row || !col || !val || !b || !x0 || !x1 || !x2) { fails++; break; }
        size_t start = 0;
        while (start < nb) {                                      /* clusters: the blocks, some past 32 nodes */
            size_t len = trial == 5 ? nb : 1+(size_t)(agsp_test_rng(&rng)%(agsp_test_rng(&rng)%3 ? 12 : 60));
            if (start+len > nb) len = nb-start;
            for (size_t v = start; v < start+len; v++) {
                for (int i = 0; i < 3; i++) for (int j = 0; j <= i; j++) { row[n] = (int)(3*v)+i; col[n] = (int)(3*v)+j; n++; }
                row[n] = (int)(3*v); col[n] = (int)(3*v); n++;   /* a duplicate */
                for (size_t w = start; w < v; w++) if (v-w <= 3 || agsp_test_rng(&rng)%9 == 0) {
                    int i = (int)(agsp_test_rng(&rng)%3), j = (int)(agsp_test_rng(&rng)%3);
                    row[n] = (int)(3*v)+i; col[n] = (int)(3*w)+j; n++;
                }
                if (n+64 > cap) break;
            }
            start += len;
        }
        ApgBandCache cache; memset(&cache, 0, sizeof cache);
        for (int run = 0; run < 4 && !fails; run++) {
            size_t used = run == 3 && n > 3*nb ? n-1 : n;      /* run 3: the pattern changes */
            for (size_t t = 0; t < used; t++) {
                double u = (double)(agsp_test_rng(&rng)%1000000)/1e6;
                val[t] = row[t] == col[t] ? 6.0+3.0*u : row[t]/3 == col[t]/3 ? .3*(u-.5) : .15*(u-.5);
            }
            for (size_t k = 0; k < 3*nb; k++) { b[k] = (double)(agsp_test_rng(&rng)%1000)/250.0-2.0; x0[k] = (double)k; }
            memcpy(x1, x0, 3*nb*sizeof *x1); memcpy(x2, x0, 3*nb*sizeof *x2);
            ApgSystem plain = {row, col, val, b, used, used, NULL}, kept = {row, col, val, b, used, used, &cache};
            ApgStats s1, s2; memset(&s1, 0, sizeof s1); memset(&s2, 0, sizeof s2);
            int r1 = apg_solve_blocks(arena, nb, &plain, x1, &s1), r2 = apg_solve_blocks(arena, nb, &kept, x2, &s2);
            solves++;
            if (r1 != r2 || memcmp(x1, x2, 3*nb*sizeof *x1) || s1.solves_split != s2.solves_split || s1.solve_blocks != s2.solve_blocks) fails++;
            /* (gjheap) the same system through the shared cache: a new pattern at each trial's first run (after the last
             * trial's reset) and at run 3, the kept pattern otherwise */
            double *x3 = malloc(3*nb*sizeof *x3);
            if (!x3) { fails++; break; }
            memcpy(x3, x0, 3*nb*sizeof *x3);
            ApgSystem across = {row, col, val, b, used, used, &shared}; ApgStats s3; memset(&s3, 0, sizeof s3);
            int r3 = apg_solve_blocks(arena, nb, &across, x3, &s3);
            if (r3 != r1 || memcmp(x1, x3, 3*nb*sizeof *x1) || s3.solves_split != s1.solves_split || s3.solve_blocks != s1.solve_blocks) fails++;
            free(x3);
        }
        apg_band_cache_free(&cache);
        if (shared.cap_t > shared_cap_t) { shared_grew++; shared_cap_t = shared.cap_t; }
        if (shared.K == 0 && shared.nt != 0) fails++;              /* a held pattern always has its blocks */
        apg_band_cache_reset(&shared);                             /* the ring's end */
        for (size_t k = 0; k < shared.cap_k; k++) if (shared.rep[k]) fails++;   /* every solver freed, the buffers kept */
        if (shared.cap_t && !shared.row) fails++;
        free(row); free(col); free(val); free(b); free(x0); free(x1); free(x2);
    }
    if (!shared_grew) fails++;
    apg_band_cache_free(&shared);
    if (shared.row || shared.rep || shared.cap_t || shared.cap_k) fails++;
    fprintf(stderr, "  (gjheap) one band cache across the trials' rings: grew %zu time(s), reused otherwise: %s\n",
            shared_grew, fails ? "FAIL" : "ok");
    {   /* the blocks' sorted order == the insertion sort's (largest first, ties in block order) */
        size_t K = 2000, *bn = malloc(K*sizeof *bn), *want = malloc(K*sizeof *want), *got = malloc(K*sizeof *got);
        for (int trial = 0; trial < 20 && bn && want && got; trial++) {
            size_t n = 1+(size_t)(agsp_test_rng(&rng)%K);
            for (size_t k = 0; k < n; k++) bn[k] = 1+(size_t)(agsp_test_rng(&rng)%(trial%2 ? 6 : 400));
            for (size_t k = 0; k < n; k++) want[k] = k;
            for (size_t i = 1; i < n; i++) {
                size_t t = want[i], j = i; while (j > 0 && bn[want[j-1]] < bn[t]) { want[j] = want[j-1]; j--; } want[j] = t;
            }
            if (apg_blocks_largest_first(arena, bn, n, got) || memcmp(want, got, n*sizeof *got)) fails++;
        }
        if (!bn || !want || !got) fails++;
        free(bn); free(want); free(got);
    }
    Arena_dispose(&arena);
    fprintf(stderr, "  piece grow band solves with the ring's cache == without, bit for bit (%d solves), block order == the insertion sort's: %s\n",
            solves, fails ? "FAIL" : "ok");
    return fails;
}

/* a 128^3 uint8 zarr at root holding vol in chunks of side c (c divides 128) */
static int apg_test_zarr_chunked(const char *root, const uint8_t *vol, size_t c)
{
    char path[1024]; size_t n = 128/c; int ok = 1;
    ves_mkdir(root);
    snprintf(path, sizeof path, "%s/0", root); ves_mkdir(path);
    snprintf(path, sizeof path, "%s/0/.zarray", root);
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    fprintf(f, "{\"shape\":[128,128,128],\"chunks\":[%zu,%zu,%zu],\"dtype\":\"|u1\",\"fill_value\":0,\"order\":\"C\",\"filters\":null,"
               "\"dimension_separator\":\"/\",\"compressor\":null,\"zarr_format\":2}", c, c, c);
    fclose(f);
    uint8_t *buf = malloc(c*c*c); if (!buf) return -1;
    for (size_t a = 0; a < n && ok; a++) {
        snprintf(path, sizeof path, "%s/0/%zu", root, a); ves_mkdir(path);
        for (size_t b = 0; b < n && ok; b++) {
            snprintf(path, sizeof path, "%s/0/%zu/%zu", root, a, b); ves_mkdir(path);
            for (size_t e = 0; e < n && ok; e++) {
                for (size_t z = 0; z < c; z++) for (size_t y = 0; y < c; y++)
                    memcpy(buf+(z*c+y)*c, vol+((a*c+z)*128+b*c+y)*128+e*c, c);
                snprintf(path, sizeof path, "%s/0/%zu/%zu/%zu", root, a, b, e);
                f = fopen(path, "wb");
                ok = f && fwrite(buf, 1, c*c*c, f) == c*c*c;
                if (f && fclose(f)) ok = 0;
            }
        }
    }
    free(buf);
    return ok ? 0 : -1;
}

/* the chart of the cylinder case (apg_test_case kind 4): an L (u < 6 or v < 6) of K x K nodes on the cylinder, one piece */
static void apg_test_cyl_chart(Arena_T arena, int K, int z0, AsmChart *ch)
{
    float *xyz = ARENA_ALLOC(arena, 3*(size_t)K*(size_t)K*sizeof *xyz); float *uv = ARENA_ALLOC(arena, 2*(size_t)K*(size_t)K*sizeof *uv);
    int32_t *faces = ARENA_ALLOC(arena, 6*(size_t)(K-1)*(size_t)(K-1)*sizeof *faces); size_t nf = 0;
    for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
        size_t v = (size_t)(y*K+x); double th = (x-20.0)/APG_TEST_RC;
        xyz[3*v] = (float)((double)z0+APG_TEST_RC-APG_TEST_RC*cos(th)); xyz[3*v+1] = (float)(y+30); xyz[3*v+2] = (float)(50.0+APG_TEST_RC*sin(th));
        uv[2*v] = (float)x; uv[2*v+1] = (float)y;
    }
    for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) {
        if (x >= 6 && y >= 6) continue;
        int32_t a = y*K+x, t[6] = {a, a+1, a+K+1, a, a+K+1, a+K}; memcpy(faces+3*nf, t, sizeof t); nf += 2;
    }
    memset(ch, 0, sizeof *ch); ch->nv = (size_t)K*(size_t)K; ch->nf = nf; ch->xyz = xyz; ch->uv = uv; ch->faces = faces;
    ch->placed = 1; ch->placement_state = ASM_PLACE_ROOT;
}

/* (2026-10-28) The growth's evidence loops in chunk order against the band's own order (apg_chunk_order).  1. The order: a
 * permutation, the chunks' Morton keys non-decreasing, ties in band order; the band's own order below the minimum.  2. The
 * cylinder case grown and resolved in both orders from volumes in 32^3 chunks read through handles that keep 4 chunks, then
 * in 16^3 chunks through 8 (a band over more chunks than the handles keep, a node's reads mostly inside one chunk): the same
 * fill and growth faces bit for bit and the same semantic counters in both; the chunk order reading fewer chunks in the
 * second. */
static int apg_chunk_case(const char *proot, const char *croot, size_t slots, int ordered, AlfOut *out, AlfOut *gout, ApgStats *gst,
                          size_t *loads)
{
    enum { K = 41, Z0 = 40 };
    Arena_T arena = Arena_new(); AsmChart ch; ZarrU8 zp, zc; ApgEvidence ev; int fails = 0;
    memset(&ev, 0, sizeof ev); memset(out, 0, sizeof *out); memset(gout, 0, sizeof *gout); memset(gst, 0, sizeof *gst);
    apg_test_cyl_chart(arena, K, Z0, &ch);
    AsmRun run = {0}; run.arena = arena; run.charts = &ch; run.n_charts = 1;
    if (ZarrU8_open(&zp, proot)) { Arena_dispose(&arena); return 1; }
    if (ZarrU8_open(&zc, croot)) { ZarrU8_close(&zp); Arena_dispose(&arena); return 1; }
    zp.slot_limit = zc.slot_limit = slots;
    ev.prob = &zp; ev.ct = &zc;
    ApgHash hash, local, resolved; ApgGrown grown; AlfStats st; size_t only = 0;
    memset(&hash, 0, sizeof hash); memset(&local, 0, sizeof local); memset(&resolved, 0, sizeof resolved);
    memset(&grown, 0, sizeof grown); memset(&st, 0, sizeof st);
    apg_chunk_order_min = ordered ? 2 : SIZE_MAX;                  /* ordered: every band in chunk order */
    if (apg_hash_init(&hash, 4*K*K, ASM_GROW_HASH_CELL) || apg_hash_init(&local, 4*K*K, ASM_GROW_HASH_CELL) ||
        apg_hash_init(&resolved, 16, ASM_GROW_HASH_CELL)) fails++;
    for (size_t v = 0; !fails && v < ch.nv; v++) if (apg_hash_add(&hash, ch.xyz+3*v, ch.uv[2*v], ch.uv[2*v+1], 0)) fails++;
    if (!fails && (alf_piece(arena, &run, &only, 1, out, &st, &ev, &hash, &local, 0, &grown, gst, 0, NULL, 0) ||
                   alf_resolve(arena, &grown, 0, &resolved, gout, gst, NULL))) fails++;
    apg_chunk_order_min = ASM_GROW_CHUNK_ORDER_MIN;
    *loads = zp.loads+zc.loads;
    alf_grown_free(&grown); apg_hash_free(&hash); apg_hash_free(&local); apg_hash_free(&resolved);
    ZarrU8_close(&zp); ZarrU8_close(&zc); Arena_dispose(&arena);
    return fails;
}

static int apg_selftest_chunk_order(const char *dir)
{
    int fails = 0, differ = 0; size_t loads[2][2] = {{0, 0}, {0, 0}}, grown = 0, faces = 0;
    {
        enum { NB = 600 };
        Arena_T arena = Arena_new(); AgGeo g; AgLayer P; ZarrU8 z; ApgEvidence ev; uint64_t rng = 5;
        float *p = malloc(3*NB*sizeof *p); size_t *band = malloc(NB*sizeof *band), *ord = malloc(NB*sizeof *ord);
        uint8_t *seen = calloc(NB, 1);
        memset(&z, 0, sizeof z); memset(&ev, 0, sizeof ev); ev.prob = &z; z.pow2 = 1;
        for (int d = 0; d < 3; d++) { z.chunk[d] = 16; z.csh[d] = 4; z.cmask[d] = 15; }
        if (!p || !band || !ord || !seen) fails++;
        else {
            ag_geo_flat(&g, NB, 1); ag_layer_flat(&P, &g, p, 3*sizeof(float));
            for (size_t q = 0; q < NB; q++) {
                for (int d = 0; d < 3; d++) p[3*q+(size_t)d] = (float)(agsp_test_rng(&rng)%1280)/10.0f;
                band[q] = NB-1-q;
            }
            apg_chunk_order(arena, &ev, &P, band, NB, ord);
            uint64_t last = 0;
            for (size_t i = 0; i < NB; i++) {
                if (ord[i] >= NB || seen[ord[i]]) { fails++; break; }
                seen[ord[i]] = 1;
                const float *x = ag_p3(&P, band[ord[i]]);
                uint64_t key = apg_chunk_morton((long)x[0] >> 4, (long)x[1] >> 4, (long)x[2] >> 4);
                if (i && (key < last || (key == last && ord[i] < ord[i-1]))) { fails++; break; }
                last = key;
            }
            apg_chunk_order_min = SIZE_MAX;
            apg_chunk_order(arena, &ev, &P, band, NB, ord);
            for (size_t i = 0; i < NB; i++) if (ord[i] != i) { fails++; break; }
            apg_chunk_order_min = ASM_GROW_CHUNK_ORDER_MIN;
        }
        free(p); free(band); free(ord); free(seen); Arena_dispose(&arena);
    }
    enum { Z0 = 40 };
    uint8_t *vol = malloc((size_t)128*128*128), *ct = malloc((size_t)128*128*128);
    if (!vol || !ct) { free(vol); free(ct); return fails+1; }
    for (int z = 0; z < 128; z++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) {
        size_t k = ((size_t)z*128+(size_t)y)*128+(size_t)x; double dz = apg_test_cyl(z, x, Z0);
        vol[k] = (uint8_t)lrint(255.0*apg_test_p(z, x, Z0, 4)); ct[k] = (uint8_t)lrint(60.0+80.0*exp(-dz*dz/(2*1.5*1.5)));
    }
    static const size_t side[2] = {32, 16}, slots[2] = {4, 8};
    for (int c = 0; c < 2 && !fails; c++) {
        char proot[700], croot[700];
        snprintf(proot, sizeof proot, "%s/prob_c%zu.zarr", dir, side[c]); snprintf(croot, sizeof croot, "%s/ct_c%zu.zarr", dir, side[c]);
        if (apg_test_zarr_chunked(proot, vol, side[c]) || apg_test_zarr_chunked(croot, ct, side[c])) { fails++; break; }
        AlfOut out[2], gout[2]; ApgStats gst[2];
        for (int arm = 0; arm < 2; arm++) fails += apg_chunk_case(proot, croot, slots[c], arm, out+arm, gout+arm, gst+arm, &loads[c][arm]);
        if (!fails) {
            for (int pass = 0; pass < 2; pass++) {
                const AlfOut *a = pass ? gout : out, *b = pass ? gout+1 : out+1;
                if (a->nv != b->nv || a->nf != b->nf || (a->nv && (memcmp(a->xyz, b->xyz, 3*a->nv*sizeof *a->xyz) ||
                    memcmp(a->uv, b->uv, 2*a->nv*sizeof *a->uv) || memcmp(a->chart, b->chart, a->nv*sizeof *a->chart))) ||
                    (a->nf && memcmp(a->faces, b->faces, 3*a->nf*sizeof *a->faces))) differ++;
            }
            ApgStats sem[2]; memcpy(sem, gst, sizeof sem);
            for (int arm = 0; arm < 2; arm++) {
                ApgStats *s = sem+arm;
                s->seconds = s->solve_seconds = s->t_raster = s->t_fill = s->t_levels = s->t_band = s->t_pred = s->t_trace = 0;
                s->t_accept = s->t_commit = s->t_gapfill = s->t_piece_max = s->t_factor = 0;
                s->chunk_reads = 0; s->inner = NULL; s->window = NULL; s->target = NULL;
            }
            if (memcmp(sem, sem+1, sizeof *sem)) differ++;
            if (!(gst[0].nodes >= 1000)) fails++;
            grown = gst[0].nodes; faces = gout[0].nf;
        }
        for (int arm = 0; arm < 2; arm++) {
            free(out[arm].xyz); free(out[arm].uv); free(out[arm].faces); free(out[arm].chart);
            free(gout[arm].xyz); free(gout[arm].uv); free(gout[arm].faces); free(gout[arm].chart);
        }
    }
    free(vol); free(ct);
    if (differ || !(loads[1][1] < loads[1][0])) fails++;
    fprintf(stderr, "  piece grow evidence in chunk order == the band's order, bit for bit (%zu nodes grown, %zu faces; %s); chunks "
                    "read 32^3 x 4 slots %zu -> %zu, 16^3 x 8 slots %zu -> %zu: %s\n", grown, faces, differ ? "DIFFERENT" : "identical",
            loads[0][0], loads[0][1], loads[1][0], loads[1][1], fails ? "FAIL" : "ok");
    return fails;
}

/* (2026-12-10, gjheap) A growth worker's kept band buffers (apg_keep): one real piece (the chunk-order case's cylinder,
 * grown and resolved) with no keep (each piece allocates and frees, as before), with the keep empty, with the keep the
 * last piece filled, and with that keep's every byte poisoned at the take -- the same bits and the same statistics.  The
 * keep holds buffers after a piece, none past its cap and none after a release. */
/* (2026-12-11, gjheap2) the thread cache (apg_tc): a block given back comes back for its size and kind only, newest
 * first; a small heap block is freed, not kept; realloc keeps the bytes; mode 2 poisons, mode 0 keeps nothing; never more
 * than ASM_GROW_TC_SLOTS blocks or ASM_GROW_TC_BYTES kept, the oldest let go first, a block past a quarter of the bytes
 * never kept; and the node lists, FIFOs, fibre maps and layers hold their values through it, poisoned, as they grow and
 * live again */
static size_t apg_tc_count(void)
{
    size_t n = 0;
    for (size_t s = 0; s < ASM_GROW_TC_SLOTS; s++) n += apg_tc.slot[s].p != NULL;
    return n;
}

static int apg_tc_holds(const void *p)
{
    for (size_t s = 0; s < ASM_GROW_TC_SLOTS; s++) if (apg_tc.slot[s].p == p) return 1;
    return 0;
}

static int apg_selftest_tc(void)
{
    int fails = 0; const int saved = apg_tc_mode;
    const size_t B = (size_t)64 << 10;
    apg_tc_release(); apg_tc_mode = 1;
    /* 1. by size and kind, the newest first */
    unsigned char *a = apg_tc_get(0, B), *b = apg_tc_get(0, B), *s = apg_tc_get(1, B);
    if (!a || !b || !s) { free(a); free(b); ag_sys_free(s, B); apg_tc_mode = saved; return 1; }
    apg_tc_put(0, a, B); apg_tc_put(0, b, B); apg_tc_put(1, s, B);
    fails += apg_tc.bytes != 3*B || apg_tc_count() != 3;
    unsigned char *x = apg_tc_get(0, B), *y = apg_tc_get(1, B), *z = apg_tc_get(0, B/2), *w = apg_tc_get(0, B);
    fails += x != b || y != s || z == a || w != a || apg_tc.bytes != 0 || apg_tc.hits != 3;
    /* 2. a small heap block is freed, not kept; realloc keeps the first bytes */
    unsigned char *t = apg_tc_get(0, 100);
    apg_tc_put(0, t, 100);
    fails += apg_tc_count() != 0;
    if (x) for (size_t k = 0; k < B; k++) x[k] = (unsigned char)(k*31u);
    unsigned char *r = x ? apg_tc_realloc(x, B, 2*B) : NULL;          /* x's block back to the cache */
    if (!r) fails++;
    else for (size_t k = 0; k < B; k++) if (r[k] != (unsigned char)(k*31u)) { fails++; break; }
    fails += !apg_tc_holds(x);
    /* 3. mode 2: a block handed back poisoned */
    apg_tc_mode = 2;
    unsigned char *p = apg_tc_get(0, B);
    fails += p != x;
    if (p) for (size_t k = 0; k < B; k++) if (p[k] != 0xA5) { fails++; break; }
    apg_tc_mode = 1;
    apg_tc_put(0, p, B); apg_tc_put(0, w, B); apg_tc_put(0, z, B/2); apg_tc_put(0, r, 2*B); apg_tc_put(1, y, B);
    /* 4. a block past a quarter of the bytes is never kept */
    const size_t n0 = apg_tc_count(), big = ASM_GROW_TC_BYTES/4+((size_t)1 << 16);
    void *bg = apg_tc_get(0, big);
    apg_tc_put(0, bg, big);
    fails += apg_tc_count() != n0;
    /* 5. the caps: twice ASM_GROW_TC_SLOTS blocks given back keep the newest ASM_GROW_TC_SLOTS; blocks of an eighth of the
     *    bytes, at most 8, the oldest let go first */
    enum { NB = 2*ASM_GROW_TC_SLOTS, NE = 12 };
    void *held[NB]; size_t held_b[NB];
    for (size_t q = 0; q < NB; q++) { held_b[q] = ASM_GROW_TC_MIN_BYTES*(1+q%7); held[q] = apg_tc_get(0, held_b[q]); }
    for (size_t q = 0; q < NB; q++) apg_tc_put(0, held[q], held_b[q]);
    fails += apg_tc_count() != ASM_GROW_TC_SLOTS || apg_tc.bytes > ASM_GROW_TC_BYTES || apg_tc_holds(held[0]) ||
             !apg_tc_holds(held[NB-1]);
    void *eighth[NE]; const size_t E = ASM_GROW_TC_BYTES/8;
    for (int q = 0; q < NE; q++) eighth[q] = apg_tc_get(0, E);
    for (int q = 0; q < NE; q++) apg_tc_put(0, eighth[q], E);
    fails += apg_tc.bytes > ASM_GROW_TC_BYTES || apg_tc_holds(eighth[0]) || !apg_tc_holds(eighth[NE-1]);
    /* 6. mode 0 keeps nothing */
    apg_tc_release(); apg_tc_mode = 0;
    void *m0 = apg_tc_get(0, B);
    apg_tc_put(0, m0, B);
    fails += apg_tc_count() != 0 || apg_tc.hits+apg_tc.misses != 0;
    /* 7. the structures through it, poisoned at every hand-back, across their growth and a second life */
    apg_tc_mode = 2;
    int bad = 0;
    for (int life = 0; life < 2 && !bad; life++) {
        ApgNodes l; memset(&l, 0, sizeof l);
        for (size_t k = 0; k < 100000 && !bad; k++) bad |= apg_nodes_push(&l, k*7+3);
        for (size_t k = 0; k < l.n && !bad; k++) bad |= l.v[k] != k*7+3;
        bad |= l.n != 100000;
        apg_nodes_free(&l);
        ApgFifo f; memset(&f, 0, sizeof f); size_t in = 0, out = 0;
        for (size_t round = 0; round < 6 && !bad; round++) {
            for (size_t k = 0; k < 3000*(round+1) && !bad; k++) bad |= apg_fifo_push(&f, in++);
            for (size_t k = 0; k < 2000*(round+1) && f.n && !bad; k++) bad |= apg_fifo_pop(&f) != out++;
        }
        while (f.n && !bad) bad |= apg_fifo_pop(&f) != out++;
        bad |= out != in;
        apg_fifo_free(&f);
        ApgFibMap fm; memset(&fm, 0, sizeof fm);
        for (size_t y2 = 0; y2 < 20000 && !bad; y2++) {          /* apg_node_fibre's insertion */
            if (!(2*(fm.n+1) <= fm.cap) && apg_fib_grow(&fm)) { bad = 1; break; }
            size_t sl = apg_fib_slot(y2+1, fm.cap-1);
            while (fm.key[sl] && fm.key[sl] != y2+1) sl = (sl+1) & (fm.cap-1);
            const float v3[3] = {(float)y2, (float)(2*y2), -1.0f};
            fm.key[sl] = y2+1; memcpy(fm.val+3*sl, v3, sizeof v3); fm.n++;
        }
        for (size_t y2 = 0; y2 < 20000 && !bad; y2++) {
            size_t sl = apg_fib_slot(y2+1, fm.cap-1);
            while (fm.key[sl] && fm.key[sl] != y2+1) sl = (sl+1) & (fm.cap-1);
            const float v3[3] = {(float)y2, (float)(2*y2), -1.0f};
            bad |= fm.key[sl] != y2+1 || memcmp(fm.val+3*sl, v3, sizeof v3) != 0;
        }
        apg_fib_free(&fm);
        AgGeo g; ag_geo_init(&g, 3000, 50);                      /* 1024-node pages, 3 of them a row */
        AgLayer L; const float imp = 5.0f;
        if (ag_layer_init(&L, &g, sizeof(float), &imp, NULL)) { bad = 1; break; }
        for (size_t j = 0; j < g.H; j += 3) for (size_t i = 0; i < g.W; i += 7) ag_set_f32(&L, ag_at(&g, i, j), (float)(i+j));
        for (size_t j = 0; j < g.H && !bad; j++) for (size_t i = 0; i < g.W; i++) {
            const float want = (j%3 == 0 && i%7 == 0) ? (float)(i+j) : imp, got = ag_f32(&L, ag_at(&g, i, j));
            if (memcmp(&want, &got, sizeof want)) { bad = 1; break; }
        }
        bad |= L.bad;
        ag_layer_free(&L);
    }
    const size_t hits = apg_tc.hits;
    fails += bad || !hits;
    apg_tc_release(); apg_tc_mode = saved;
    fprintf(stderr, "  (gjheap2) thread cache: blocks back by size and kind, newest first; small ones freed; realloc's bytes; "
                    "poisoned in mode 2, none in mode 0; at most %d blocks and %zu MB kept, the oldest let go first; lists, "
                    "FIFOs, fibre maps and layers hold their values through it, poisoned (%zu blocks back): %s\n",
            ASM_GROW_TC_SLOTS, (size_t)(ASM_GROW_TC_BYTES >> 20), hits, fails ? "FAIL" : "ok");
    return fails;
}

static int apg_selftest_keep(const char *dir)
{
    enum { Z0 = 40, ARMS = 4 };
    static const int mode[ARMS] = {0, 1, 1, 2};
    int fails = 0, differ = 0; size_t loads = 0, kept = 0, kept_cap = 0, kept_lists = 0, capped = 0, released = 0;
    uint8_t *vol = malloc((size_t)128*128*128), *ct = malloc((size_t)128*128*128);
    if (!vol || !ct) { free(vol); free(ct); return 1; }
    for (int z = 0; z < 128; z++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) {
        size_t k = ((size_t)z*128+(size_t)y)*128+(size_t)x; double dz = apg_test_cyl(z, x, Z0);
        vol[k] = (uint8_t)lrint(255.0*apg_test_p(z, x, Z0, 4)); ct[k] = (uint8_t)lrint(60.0+80.0*exp(-dz*dz/(2*1.5*1.5)));
    }
    char proot[700], croot[700];
    snprintf(proot, sizeof proot, "%s/keep_prob_c32.zarr", dir); snprintf(croot, sizeof croot, "%s/keep_ct_c32.zarr", dir);
    if (apg_test_zarr_chunked(proot, vol, 32) || apg_test_zarr_chunked(croot, ct, 32)) fails++;
    free(vol); free(ct);
    AlfOut out[ARMS], gout[ARMS]; ApgStats gst[ARMS];
    memset(out, 0, sizeof out); memset(gout, 0, sizeof gout); memset(gst, 0, sizeof gst);
    apg_keep_release(); apg_tc_release();
    size_t tc_gets = 0;                                   /* (gjheap2) this thread's cache requests in arm 1 */
    for (int arm = 0; arm < ARMS && !fails; arm++) {
        apg_keep_mode = mode[arm]; apg_tc_mode = mode[arm];   /* (gjheap2) the thread cache with the keep */
        const size_t gets0 = apg_tc.hits+apg_tc.misses;
        fails += apg_chunk_case(proot, croot, 4, 1, out+arm, gout+arm, gst+arm, &loads);
        if (arm == 1) {                                   /* the piece's buffers stayed with the thread */
            tc_gets = apg_tc.hits+apg_tc.misses-gets0;
            kept = apg_keep_bytes(&apg_keep); kept_cap = apg_keep.bcache.cap_t;
            kept_lists = apg_keep.bandl.cap && apg_keep.queue.cap && apg_keep.front.cap && apg_keep.cap && !apg_keep.busy;
        }
    }
    apg_keep_mode = 1; apg_tc_mode = 1;
    for (int arm = 1; arm < ARMS && !fails; arm++) for (int pass = 0; pass < 2; pass++) {
        const AlfOut *a = pass ? gout : out, *b = pass ? gout+arm : out+arm;
        if (a->nv != b->nv || a->nf != b->nf || (a->nv && (memcmp(a->xyz, b->xyz, 3*a->nv*sizeof *a->xyz) ||
            memcmp(a->uv, b->uv, 2*a->nv*sizeof *a->uv) || memcmp(a->chart, b->chart, a->nv*sizeof *a->chart))) ||
            (a->nf && memcmp(a->faces, b->faces, 3*a->nf*sizeof *a->faces))) differ++;
    }
    if (!fails) {
        ApgStats sem[ARMS]; memcpy(sem, gst, sizeof sem);
        for (int arm = 0; arm < ARMS; arm++) {
            ApgStats *s = sem+arm;
            s->seconds = s->solve_seconds = s->t_raster = s->t_fill = s->t_levels = s->t_band = s->t_pred = s->t_trace = 0;
            s->t_accept = s->t_commit = s->t_gapfill = s->t_piece_max = s->t_factor = 0;
            s->chunk_reads = 0; s->inner = NULL; s->window = NULL; s->target = NULL;
        }
        for (int arm = 1; arm < ARMS; arm++) if (memcmp(sem, sem+arm, sizeof *sem)) differ++;
        if (!(gst[0].nodes >= 1000) || !(gst[0].solves > 0)) fails++;   /* a real growth: rings solved */
    }
    if (!fails) {                                         /* past the cap: freed at the piece's end, as before */
        AlfOut o, go; ApgStats s; memset(&o, 0, sizeof o); memset(&go, 0, sizeof go);
        apg_keep_max = 1;
        fails += apg_chunk_case(proot, croot, 4, 1, &o, &go, &s, &loads);
        capped = !apg_keep.bcache.cap_t && !apg_keep.cap && !apg_keep.bandl.cap && !apg_keep.queue.cap && !apg_keep.front.cap;
        apg_keep_max = ASM_GROW_KEEP_BYTES;
        if (o.nv != out[0].nv || go.nv != gout[0].nv || (go.nv && memcmp(go.xyz, gout[0].xyz, 3*go.nv*sizeof *go.xyz))) differ++;
        free(o.xyz); free(o.uv); free(o.faces); free(o.chart); free(go.xyz); free(go.uv); free(go.faces); free(go.chart);
    }
    apg_keep_release(); apg_tc_release();
    released = !apg_keep.bcache.row && !apg_keep.row && !apg_keep.bandl.v && !apg_keep.busy && !apg_tc.bytes;
    for (int arm = 0; arm < ARMS; arm++) {
        free(out[arm].xyz); free(out[arm].uv); free(out[arm].faces); free(out[arm].chart);
        free(gout[arm].xyz); free(gout[arm].uv); free(gout[arm].faces); free(gout[arm].chart);
    }
    if (differ || !kept || !kept_cap || !kept_lists || !capped || !released || !tc_gets) fails++;
    fprintf(stderr, "  (gjheap) piece grow with the worker's kept buffers (gjheap2: and cached blocks, %zu requests) == without, "
                    "bit for bit, poisoned too (%zu nodes grown, "
                    "%zu solves; %s); kept %.2f MB after a piece, none past the cap (%s), none after a release (%s): %s\n",
            tc_gets, gst[0].nodes, gst[0].solves, differ ? "DIFFERENT" : "identical", (double)kept/1048576.0, capped ? "yes" : "NO",
            released ? "yes" : "NO", fails ? "FAIL" : "ok");
    return fails;
}

static int agsp_store_selftest(const char *dir)
{
    enum { N = 48, BROKEN = 5 };
    int fails = 0; char run_dir[1024]; uint64_t rng = 99;
    if (snprintf(run_dir, sizeof run_dir, "%s/spool_store", dir) >= (int)sizeof run_dir || ves_mkdir(run_dir)) return 1;
    ApgGrown *rec = calloc(N, sizeof *rec); if (!rec) return 1;
    for (int k = 0; k < N; k++) {                                   /* random records, every fourth without nodes */
        ApgGrown *g = rec+k; g->W = 8+(size_t)(agsp_test_rng(&rng)%40); g->H = 8+(size_t)(agsp_test_rng(&rng)%40);
        g->u0 = (double)(agsp_test_rng(&rng)%1000)/7.0; g->v0 = -(double)(agsp_test_rng(&rng)%1000)/9.0; g->h = 1.0+(double)(k%3);
        size_t cap = g->W*g->H, n = 0;
        g->node = malloc(cap*sizeof *g->node); g->xyz = malloc(3*cap*sizeof *g->xyz); g->owner = malloc(cap*sizeof *g->owner);
        g->state = malloc(cap); g->fronts.n = g->fronts.cap = (size_t)(agsp_test_rng(&rng)%5); g->rims.n = g->rims.cap = (size_t)(agsp_test_rng(&rng)%5);
        g->fronts.f = malloc((g->fronts.n ? g->fronts.n : 1)*sizeof *g->fronts.f); g->rims.r = malloc((g->rims.n ? g->rims.n : 1)*sizeof *g->rims.r);
        if (!g->node || !g->xyz || !g->owner || !g->state || !g->fronts.f || !g->rims.r) { fails++; break; }
        for (size_t c = 0; k%4 && c < cap; c++) if (agsp_test_rng(&rng)%3 == 0) {
            static const uint8_t states[3] = {1, 4, 5};
            g->node[n] = (uint32_t)c; g->owner[n] = (int32_t)(agsp_test_rng(&rng)%9)-1; g->state[n] = states[agsp_test_rng(&rng)%3];
            for (int d = 0; d < 3; d++) g->xyz[3*n+(size_t)d] = (float)(agsp_test_rng(&rng)%100000)/37.0f;
            n++;
        }
        g->n = n;
        for (size_t e = 0; e < g->fronts.n; e++) {
            ApgFront f = {(int32_t)(agsp_test_rng(&rng)%50), (int32_t)(agsp_test_rng(&rng)%50), (float)e, 1.5f, -2.0f*(float)k, 3.25f};
            g->fronts.f[e] = f;
        }
        for (size_t e = 0; e < g->rims.n; e++) {
            ApgRim r; memset(&r, 0, sizeof r); r.z = (float)k; r.y = (float)e; r.x = .5f; r.u = -1.0f; r.v = 2.0f; r.why = (uint8_t)(1+e%8);
            g->rims.r[e] = r;
        }
    }
    AgspStore st; memset(&st, 0, sizeof st);
    if (!fails && agsp_store_open(&st, run_dir, 3, N)) fails++;
    if (!fails) {
        AgspStore twin; memset(&twin, 0, sizeof twin);
        if (!agsp_store_open(&twin, run_dir, 3, N)) { fails++; (void)agsp_store_close(&twin); }   /* an existing round: refused */
        int bad = 0; long k = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(8)
        for (k = 0; k < N; k++) if (agsp_store_put(&st, (size_t)k, rec+k)) {
#pragma omp atomic
            bad |= 1;
        }
        fails += bad;
        for (int k2 = 1; !bad && k2 <= 3; k2++) {                    /* the bytes: a per-piece file's */
            char path[1100]; AgspInfo info; snprintf(path, sizeof path, "%s/piece_%02d.agrown", run_dir, k2);
            if (agsp_write(path, (uint64_t)k2, rec+k2, &info)) { fails++; continue; }
            FILE *a = fopen(path, "rb"); uint8_t *x = malloc((size_t)info.bytes), *y = malloc((size_t)info.bytes);
            int same = a && x && y && fread(x, 1, (size_t)info.bytes, a) == (size_t)info.bytes && fgetc(a) == EOF &&
                       !agsp_seek(st.fp, st.offset[k2]) && fread(y, 1, (size_t)info.bytes, st.fp) == (size_t)info.bytes &&
                       !memcmp(x, y, (size_t)info.bytes) && agsp_store_same(&info, st.info+k2);
            if (a) fclose(a);
            free(x); free(y); (void)ves_unlink(path);
            if (!same) fails++;
        }
        for (int k2 = 0; k2 < N; k2++) {                             /* metadata replay, in slot order */
            ApgGrown g; memset(&g, 0, sizeof g);
            if (agsp_store_get(&st, (size_t)k2, AGSP_METADATA, &g) || !agsp_test_same(rec+k2, &g, 0)) fails++;
            alf_grown_free(&g);
        }
        {   /* one damaged byte in record BROKEN's nodes */
            AgspInfo *i = st.info+BROKEN;
            uint64_t at = st.offset[BROKEN]+AGSP_HEADER+i->size[0]+i->size[1];
            int c = EOF;
            if (!i->size[2] || agsp_seek(st.fp, at) || (c = fgetc(st.fp)) == EOF || agsp_seek(st.fp, at) || fputc(c ^ 0x5a, st.fp) == EOF ||
                fflush(st.fp)) fails++;
        }
        for (int k2 = 0; k2 < N; k2++) {                             /* full replay, then the drop */
            ApgGrown g; memset(&g, 0, sizeof g);
            int got = agsp_store_get(&st, (size_t)k2, AGSP_ALL, &g);
            if (k2 == BROKEN ? !got : (got || !agsp_test_same(rec+k2, &g, 1))) fails++;
            alf_grown_free(&g);
            if (agsp_store_drop(&st, (size_t)k2)) fails++;
        }
        char file[2304], round_dir[2048];
        snprintf(file, sizeof file, "%s", st.file); snprintf(round_dir, sizeof round_dir, "%s", st.dir);
        if (agsp_store_close(&st)) fails++;
        FILE *gone = fopen(file, "rb"); if (gone) { fails++; fclose(gone); }
        if (ves_mkdir(round_dir)) fails++; else (void)ves_rmdir(round_dir);   /* the directory is gone too */
    }
    for (int k = 0; k < N; k++) alf_grown_free(rec+k);
    free(rec); (void)ves_rmdir(run_dir);
    fprintf(stderr, "  growth spool records file: %d concurrent records exact, per-piece bytes, damaged record refused, refusal and cleanup: %s\n",
            N, fails ? "FAIL" : "ok");
    return fails;
}

static int apg_selftest(void)
{
    char dir[512]; int fails = 0; size_t grown[7] = {0, 0, 0, 0, 0, 0, 0};
    if (ves_selftest_dir(dir, sizeof dir, "asm_piece_grow")) return 1;
    for (int kind = 0; kind < 7; kind++) fails += apg_test_case(dir, kind, grown+kind);
    fails += apg_test_overlap(dir);                       /* reads case 0's volumes */
    fails += apg_test_fold_guard();
    fails += apg_selftest_ct_band();                      /* (v11h) the CT band where F0 is silent */
    fails += apg_selftest_frontier();
    fails += apg_selftest_preflight(dir);
    fails += apg_selftest_cell_shear();                   /* complete fine cells inside the growth band */
    fails += alf_repack_selftest(dir);
    fails += agsp_store_selftest(dir);                    /* (2026-10-27) one records file per round */
    fails += apg_selftest_prominence();                   /* (2026-10-27) the ridge's prominence on demand */
    fails += apg_selftest_band_cache();                   /* (2026-10-27) a ring's band across its trace runs */
    fails += apg_selftest_chunk_order(dir);               /* (2026-10-28) the evidence loops in chunk order */
    fails += apg_selftest_keep(dir);                      /* (2026-12-10, gjheap) a worker's kept band buffers */
    fails += apg_selftest_tc();                           /* (2026-12-11, gjheap2) a thread's cache of freed blocks */
    {   /* (2026-10-28) Arena_reset_zeroed: after patterned allocations (restored ones too, and one past the chunk size),
         * the arena hands out all-zero memory from its one kept chunk -- the oldest, where the work started -- as a fresh
         * arena would, round after round */
        Arena_T ar = Arena_new_sized(1u << 16); int bad = 0; unsigned char *start = NULL;
        for (int round = 0; round < 4 && !bad; round++) {
            for (int k = 0; k < 6; k++) {
                Arena_Mark mk = Arena_save(ar);
                unsigned char *b = ARENA_ALLOC(ar, (size_t)(7000+k*9001));
                if (!k && !round) start = b;
                if (!k && round && b != start) bad = 1;      /* the kept chunk serves the next round from its start */
                memset(b, 0xAB, (size_t)(7000+k*9001));
                if (k%2) Arena_restore(ar, mk);
            }
            unsigned char *big = ARENA_ALLOC(ar, (size_t)(1u << 17)); memset(big, 0xCD, (size_t)(1u << 17));
            Arena_reset_zeroed(ar);
            unsigned char *again = ARENA_ALLOC(ar, (size_t)65000);   /* (the chunk's whole data area: 64 KiB) */
            for (size_t i = 0; i < 65000; i++) if (again[i]) { bad = 1; break; }
            Arena_reset_zeroed(ar);
        }
        Arena_dispose(&ar);
        fails += bad;
        fprintf(stderr, "  arena reset: the kept chunk reused, all zero where it was used: %s\n", bad ? "FAIL" : "ok");
    }
    fails += alf_selftest_dispatch();                     /* (2026-10-27) the growth's dispatch by place */
    {   /* without a probability volume nothing grows and the fill is what it was (alf_run(..., NULL)) */
        enum { K = 9 };
        Arena_T arena = Arena_new();
        float xyz[3*K*K], uv[2*K*K]; int32_t faces[6*(K-1)*(K-1)]; size_t nf = 0;
        for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) { size_t v = (size_t)(y*K+x); xyz[3*v] = 5; xyz[3*v+1] = (float)y; xyz[3*v+2] = (float)x; uv[2*v] = (float)x; uv[2*v+1] = (float)y; }
        for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) { int32_t a = y*K+x, t[6] = {a, a+1, a+K+1, a, a+K+1, a+K}; memcpy(faces+3*nf, t, sizeof t); nf += 2; }
        AsmChart ch; memset(&ch, 0, sizeof ch); ch.nv = K*K; ch.nf = nf; ch.xyz = xyz; ch.uv = uv; ch.faces = faces; ch.placed = 1; ch.placement_state = ASM_PLACE_ROOT;
        AsmRun run = {0}; run.arena = arena; run.charts = &ch; run.n_charts = 1;
        AlfOut out; memset(&out, 0, sizeof out); AlfStats st; memset(&st, 0, sizeof st); size_t only = 0;
        int bad = alf_piece(arena, &run, &only, 1, &out, &st, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, 0) != 0 || out.nf != 0;
        fails += bad;
        fprintf(stderr, "  piece grow off without a probability volume: %s\n", bad ? "FAIL" : "ok");
        free(out.xyz); free(out.uv); free(out.faces); free(out.chart); Arena_dispose(&arena);
    }
    if (!fails) ves_selftest_clean(dir);
    return fails;
}

/* The same fill on a packed proposal read from disk, written beside it. */
int AsmRepair_layer_fill_case(const char *input, const char *dir)
{
    Arena_T arena = Arena_new(); AsmRun run = {0}; run.arena = arena; int rc = -1;
    if (input && dir && !AsmStore_read_run(input, &run)) rc = alf_run(&run, dir, NULL, 0, NULL, NULL, NULL, NULL);
    Arena_dispose(&arena); return rc;
}

/* A square ring of charts around a hole: the fill closes the hole with the
 * plane the ring lies in, and touches no source face. */
/* (v9w) The memory budget's admission: 40 pieces on 8 threads, needs 5..60 and four of 130 past the budget of 100, each
 * held 2 ms: admitted strictly in their order, the admitted needs never past the budget but for a piece past it alone, the
 * pool's parked count and the budget back to 0, and some pieces waited. */
static int alf_selftest_budget(void)
{
    enum { NP = 40 };
    double need[NP]; long log[NP]; int fails = 0;
    for (int k = 0; k < NP; k++) need[k] = k%10 == 3 ? 130.0 : 5.0+(double)((k*37)%56);
    AlfBudget b; alf_budget_init(&b, 100.0); b.log = log;
    ApgInner pool; pool.threads = 8; pool.waiting = NP; pool.active = 0; pool.parked = 0;
    long k = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(8)
    for (k = 0; k < NP; k++) {
#pragma omp critical(apg_inner)
        pool.waiting--;
        alf_budget_enter(&b, k, need[k], &pool);
        ves_sleep_ms(2);
        alf_budget_leave(&b, need[k], 0);
    }
    for (long i = 0; i < NP; i++) fails += log[i] != i;
    fails += b.admitted != NP || b.alone != 4 || !(b.peak_used <= 130.0) || b.used != 0.0 || pool.parked != 0 || b.waits == 0 || b.running != 0;
    /* (v9x) kept bytes: 20 pieces of need 10, each keeping 6, in a budget of 50 -- the admission goes on, a piece running
     * alone once the kept bytes leave no room (never a wait with nothing running) */
    AlfBudget kb; alf_budget_init(&kb, 50.0); kb.log = log; long kk = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(4)
    for (kk = 0; kk < 20; kk++) {
        alf_budget_enter(&kb, kk, 10.0, NULL);
        ves_sleep_ms(1);
        alf_budget_leave(&kb, 10.0, 6.0);
    }
    for (long i = 0; i < 20; i++) fails += log[i] != i;
    fails += kb.admitted != 20 || kb.running != 0 || fabs(kb.used-120.0) > 1e-9 || fabs(kb.kept-120.0) > 1e-9 || kb.alone < 10;
    fprintf(stderr, "[layer fill selftest] memory budget: %zu admitted in order %s, at most %.0f of 100 at once (%zu alone past it), "
                    "%zu waited %.2f s: %s\n", b.admitted, fails ? "NO" : "yes", b.peak_used, b.alone, b.waits, b.waited_s,
            fails ? "FAIL" : "ok");
    alf_budget_dispose(&b); alf_budget_dispose(&kb);
    fails += alf_budget_unconstrained_test();
    fails += alf_memory_selftest();
    fails += alf_budget_measured_test();     /* (afgw8) */
    fails += alf_grow_need_selftest();       /* (afgw8) */
    return fails;
}

#include "asm_growth_emit_test.inc"

/* (2026-11-02) The bridge's test chart: the plane z = ALF_BT_Z0, UV = (u, v), 3-D (Z0, v + OFF, u + OFF), with three
 * openings (cells [u0, u1) x [v0, v1)) where the CT shows no papyrus -- cracks: an enclosed hole H, a notch N 8 vox wide
 * open to the chart's edge, and a bay B 50 vox wide, wider than two GrowPatch steps and narrower than the trails' closing */
enum { ALF_BT_K = 97, ALF_BT_Z0 = 40, ALF_BT_OFF = 15 };
static const int alf_bt_box[3][4] = {{40, 56, 36, 52}, {10, 18, 0, 24}, {30, 80, 66, 96}};

static int alf_bt_cell_open(int x, int y)
{
    for (int b = 0; b < 3; b++)
        if (x >= alf_bt_box[b][0] && x < alf_bt_box[b][1] && y >= alf_bt_box[b][2] && y < alf_bt_box[b][3]) return b+1;
    return 0;
}

/* 0: grid node (x, y) is covered; else 1 + the opening every cell around it belongs to */
static int alf_bt_node(int x, int y)
{
    int which = 0;
    for (int cy = y-1; cy <= y; cy++) for (int cx = x-1; cx <= x; cx++) {
        if (cx < 0 || cy < 0 || cx >= ALF_BT_K-1 || cy >= ALF_BT_K-1) continue;
        int o = alf_bt_cell_open(cx, cy);
        if (!o) return 0;
        which = o;
    }
    return which;
}

/* the fill's vertices on each opening's nodes (n[0..2]: H, N, B) and the worst distance of any fill vertex off the plane */
static double alf_bt_count(const AlfOut *o, size_t n[3])
{
    double worst = 0; n[0] = n[1] = n[2] = 0;
    for (size_t v = 0; v < o->nv; v++) {
        double u = o->uv[2*v], w = o->uv[2*v+1]; int x = (int)lround(u), y = (int)lround(w);
        int which = x >= 0 && y >= 0 && x < ALF_BT_K && y < ALF_BT_K ? alf_bt_node(x, y) : 0;
        if (which) n[which-1]++;
        worst = fmax(worst, fmax(fabs(o->xyz[3*v]-ALF_BT_Z0), fmax(fabs(o->xyz[3*v+1]-(w+ALF_BT_OFF)), fabs(o->xyz[3*v+2]-(u+ALF_BT_OFF)))));
    }
    return worst;
}

static void alf_bt_free(AlfOut *o) { free(o->xyz); free(o->uv); free(o->faces); free(o->chart); memset(o, 0, sizeof *o); }

/* GrowPatch's standard in the final fill (ALF_CLOSE_BRIDGE, the user 2026-11-02).  With the CT, the trails' fill
 * (ALF_CLOSE_TRAILS) keeps H and N open (the CT gate); the bridge fills both on the plane and keeps B CT-gated (open but
 * for the bridge closing's corners); with another piece's surface over H, H stays open (the guard).  Without the CT,
 * the bridge fills an enclosed hole past ASM_FILL_MAX_AREA that the fill without a closing leaves open, and the one-pass
 * fill (alf_run) bridges and records it.  Returns failures. */
static int alf_selftest_bridge(void)
{
    enum { K = ALF_BT_K, Z0 = ALF_BT_Z0, OFF = ALF_BT_OFF };
    int fails = 0;
    char dir[512], croot[700], rdir[700], path[800];
    if (ves_selftest_dir(dir, sizeof dir, "asm_layer_fill_bridge")) return 1;
    Arena_T arena = Arena_new();
    float *xyz = ARENA_ALLOC(arena, 3*K*K*sizeof *xyz); float *uv = ARENA_ALLOC(arena, 2*K*K*sizeof *uv);
    int32_t *faces = ARENA_ALLOC(arena, 6*(K-1)*(K-1)*sizeof *faces); size_t nf = 0, total[3] = {0, 0, 0};
    for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
        size_t v = (size_t)(y*K+x); int which = alf_bt_node(x, y);
        xyz[3*v] = Z0; xyz[3*v+1] = (float)(y+OFF); xyz[3*v+2] = (float)(x+OFF); uv[2*v] = (float)x; uv[2*v+1] = (float)y;
        if (which) total[which-1]++;
    }
    for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) {
        if (alf_bt_cell_open(x, y)) continue;
        int32_t a = y*K+x, t[6] = {a, a+1, a+K+1, a, a+K+1, a+K}; memcpy(faces+3*nf, t, sizeof t); nf += 2;
    }
    AsmChart ch; memset(&ch, 0, sizeof ch); ch.nv = K*K; ch.nf = nf; ch.xyz = xyz; ch.uv = uv; ch.faces = faces;
    ch.placed = 1; ch.placement_state = ASM_PLACE_ROOT;
    AsmRun run = {0}; run.arena = arena; run.charts = &ch; run.n_charts = 1;
    /* the CT: papyrus (200) within 1 vox of the plane over the chart's covered nodes, nothing over its openings */
    uint8_t *ct = calloc((size_t)128*128*128, 1); ZarrU8 zc; memset(&zc, 0, sizeof zc); int have_ct = 0;
    if (ct) {
        for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) if (!alf_bt_node(x, y))
            for (int z = Z0-1; z <= Z0+1; z++) ct[((size_t)z*128+(size_t)(y+OFF))*128+(size_t)(x+OFF)] = 200;
        snprintf(croot, sizeof croot, "%s/ct.zarr", dir);
        have_ct = !apg_test_zarr(croot, ct) && !ZarrU8_open(&zc, croot);
        free(ct);
    }
    if (!have_ct) { Arena_dispose(&arena); return 1; }
    ApgEvidence ev; memset(&ev, 0, sizeof ev); ev.ct = &zc;
    size_t only = 0, n[3]; double worst;
    {   /* 1. the trails' fill: the CT gate keeps the cracks open */
        AlfOut o; memset(&o, 0, sizeof o); AlfStats s; memset(&s, 0, sizeof s); int bad = 0;
        alf_bridge_reset();
        bad |= alf_piece(arena, &run, &only, 1, &o, &s, &ev, NULL, NULL, 0, NULL, NULL, 0, NULL, ALF_CLOSE_TRAILS) != 0;
        alf_bt_count(&o, n);
        bad |= n[0] > total[0]/10 || n[1] > total[1]/10 || s.holes_dark < 1 || alf_bridge.nodes;
        fails += bad;
        fprintf(stderr, "  layer fill bridge: the CT-gated fill leaves the cracks open (H %zu of %zu, N %zu of %zu nodes filled; %zu "
                        "holes kept open by the CT gate): %s\n", n[0], total[0], n[1], total[1], s.holes_dark, bad ? "FAIL" : "ok");
        alf_bt_free(&o);
    }
    {   /* 2. the bridge: H and N filled on the plane, B kept CT-gated (open but for its corners) */
        AlfOut o; memset(&o, 0, sizeof o); AlfStats s; memset(&s, 0, sizeof s); int bad = 0;
        alf_bridge_reset();
        bad |= alf_piece(arena, &run, &only, 1, &o, &s, &ev, NULL, NULL, 0, NULL, NULL, 0, NULL, ALF_CLOSE_BRIDGE) != 0;
        worst = alf_bt_count(&o, n);
        bad |= n[0] != total[0] || 100*n[1] < 85*total[1] || 100*n[2] > 25*total[2] || !(worst < 0.05);
        bad |= alf_bridge.holes < 2 || alf_bridge.nodes < n[0]+n[1] || alf_bridge.ungated_nodes < n[0];
        fails += bad;
        fprintf(stderr, "  layer fill bridge: H %zu of %zu, N %zu of %zu, B %zu of %zu nodes filled; %zu bridge nodes over %zu holes, "
                        "%zu over dark CT; worst %.2e vox off the plane: %s\n", n[0], total[0], n[1], total[1], n[2], total[2],
                alf_bridge.nodes, alf_bridge.holes, alf_bridge.ungated_nodes, worst, bad ? "FAIL" : "ok");
        alf_bt_free(&o);
    }
    {   /* 3. another piece's surface 2 vox over H: the guard keeps H open; N still bridges */
        AlfOut o; memset(&o, 0, sizeof o); AlfStats s; memset(&s, 0, sizeof s); int bad = 0; ApgHash hh;
        if (apg_hash_init(&hh, 4096, ASM_GROW_HASH_CELL)) bad = 1;
        else {
            for (int y = alf_bt_box[0][2]; y <= alf_bt_box[0][3]; y++) for (int x = alf_bt_box[0][0]; x <= alf_bt_box[0][1]; x++) {
                float p[3] = {Z0+2, (float)(y+OFF), (float)(x+OFF)}; apg_hash_add(&hh, p, x, y, 7);
            }
            bad |= alf_piece(arena, &run, &only, 1, &o, &s, &ev, &hh, NULL, 0, NULL, NULL, 0, NULL, ALF_CLOSE_BRIDGE) != 0;
            alf_bt_count(&o, n);
            bad |= n[0] != 0 || 100*n[1] < 85*total[1] || s.holes_guarded < 1;
            apg_hash_free(&hh);
        }
        fails += bad;
        fprintf(stderr, "  layer fill bridge: with another piece over H, H %zu and N %zu of %zu nodes filled, %zu hole(s) kept open "
                        "by the guard: %s\n", n[0], n[1], total[1], s.holes_guarded, bad ? "FAIL" : "ok");
        alf_bt_free(&o);
    }
    ZarrU8_close(&zc);
    {   /* 4. without the CT: an enclosed hole past ASM_FILL_MAX_AREA, open without a closing, bridged on the plane */
        enum { KB = 201, HOLE0 = 8, HOLE1 = 192 };
        Arena_T ab = Arena_new(); int bad = 0;
        float *bx = ARENA_ALLOC(ab, 3*KB*KB*sizeof *bx), *bu = ARENA_ALLOC(ab, 2*KB*KB*sizeof *bu);
        int32_t *bf = ARENA_ALLOC(ab, 6*(KB-1)*(KB-1)*sizeof *bf); size_t bn = 0;
        for (int y = 0; y < KB; y++) for (int x = 0; x < KB; x++) {
            size_t v = (size_t)(y*KB+x); bx[3*v] = 5; bx[3*v+1] = (float)y; bx[3*v+2] = (float)x; bu[2*v] = (float)x; bu[2*v+1] = (float)y;
        }
        for (int y = 0; y+1 < KB; y++) for (int x = 0; x+1 < KB; x++) {
            if (x >= HOLE0 && x < HOLE1 && y >= HOLE0 && y < HOLE1) continue;
            int32_t a = y*KB+x, t[6] = {a, a+1, a+KB+1, a, a+KB+1, a+KB}; memcpy(bf+3*bn, t, sizeof t); bn += 2;
        }
        AsmChart cb; memset(&cb, 0, sizeof cb); cb.nv = KB*KB; cb.nf = bn; cb.xyz = bx; cb.uv = bu; cb.faces = bf; cb.placed = 1;
        cb.placement_state = ASM_PLACE_ROOT;
        AsmRun rb = {0}; rb.arena = ab; rb.charts = &cb; rb.n_charts = 1;
        AlfOut o1, o2; memset(&o1, 0, sizeof o1); memset(&o2, 0, sizeof o2);
        AlfStats s1, s2; memset(&s1, 0, sizeof s1); memset(&s2, 0, sizeof s2);
        size_t hole_nodes = (size_t)(HOLE1-HOLE0-1)*(size_t)(HOLE1-HOLE0-1); double worst_b = 0;
        bad |= alf_piece(ab, &rb, &only, 1, &o1, &s1, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, ALF_CLOSE_NONE) != 0;
        alf_bridge_reset();
        bad |= alf_piece(ab, &rb, &only, 1, &o2, &s2, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, ALF_CLOSE_BRIDGE) != 0;
        bad |= !((double)hole_nodes > ASM_FILL_MAX_AREA) || s1.holes_too_large != 1 || s1.fill_nodes || o1.nf;
        bad |= s2.holes_filled != 1 || s2.holes_complete != 1 || alf_bridge.past_cap != 1 || s2.fill_nodes != hole_nodes ||
            alf_bridge.nodes != hole_nodes || alf_bridge.ungated_nodes;
        for (size_t v = 0; v < o2.nv; v++)
            worst_b = fmax(worst_b, fmax(fabs(o2.xyz[3*v]-5), fmax(fabs(o2.xyz[3*v+1]-o2.uv[2*v+1]), fabs(o2.xyz[3*v+2]-o2.uv[2*v]))));
        bad |= !(worst_b < 1e-2);
        fails += bad;
        fprintf(stderr, "  layer fill bridge: a %zu-node enclosed hole (past the %.0f vox^2 cap) open without the bridge, %zu nodes "
                        "bridged with it, worst %.2e vox off the plane: %s\n", hole_nodes, (double)ASM_FILL_MAX_AREA, s2.fill_nodes,
                worst_b, bad ? "FAIL" : "ok");
        alf_bt_free(&o1); alf_bt_free(&o2); Arena_dispose(&ab);
    }
    {   /* 5. the one-pass fill (alf_run without growth) is a final fill: it bridges H and N and records the bridge */
        char text[4096] = {0}; int bad = 1; size_t nodes = 0;
        snprintf(rdir, sizeof rdir, "%s/run", dir);
        if (!alf_run(&run, rdir, NULL, 0, NULL, NULL, NULL, NULL)) {
            snprintf(path, sizeof path, "%s/layer_fill.json", rdir);
            FILE *fp = fopen(path, "rb");
            if (fp) {
                size_t got = fread(text, 1, sizeof text-1, fp); text[got] = 0; fclose(fp);
                const char *b = strstr(text, "\"bridge\":{\"rule\":\"growpatch_standard_v1\""), *nd = b ? strstr(b, "\"nodes\":") : NULL;
                bad = !nd || sscanf(nd, "\"nodes\":%zu", &nodes) != 1 || nodes < total[0]+(85*total[1])/100;
            }
        }
        fails += bad;
        fprintf(stderr, "  layer fill bridge: the one-pass fill records %zu bridge nodes in layer_fill.json: %s\n", nodes, bad ? "FAIL" : "ok");
    }
    Arena_dispose(&arena);
    if (!fails) ves_selftest_clean(dir);
    return fails;
}

static int alf_selftest(void)
{
    enum { K = 21 };   /* a 20x20-vox flat sheet with a 6x6 hole in the middle */
    Arena_T arena = Arena_new(); int fails = 0;
    float *xyz = ARENA_ALLOC(arena, 3*K*K*sizeof *xyz); float *uv = ARENA_ALLOC(arena, 2*K*K*sizeof *uv);
    int32_t *faces = ARENA_ALLOC(arena, 6*(K-1)*(K-1)*sizeof *faces); size_t nf = 0;
    for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
        size_t v = (size_t)(y*K+x); xyz[3*v] = 5; xyz[3*v+1] = (float)y; xyz[3*v+2] = (float)x; uv[2*v] = (float)x; uv[2*v+1] = (float)y;
    }
    for (int y = 0; y+1 < K; y++) for (int x = 0; x+1 < K; x++) {
        if (x >= 7 && x < 13 && y >= 7 && y < 13) continue;   /* the hole */
        int32_t a = y*K+x, b = a+1, c = a+K+1, d = a+K;
        int32_t t[6] = {a, b, c, a, c, d}; memcpy(faces+3*nf, t, sizeof t); nf += 2;
    }
    AsmChart ch; memset(&ch, 0, sizeof ch); ch.id = 0; ch.nv = K*K; ch.nf = nf; ch.xyz = xyz; ch.uv = uv; ch.faces = faces;
    ch.placed = 1; ch.placement_state = ASM_PLACE_ROOT;
    AsmRun run = {0}; run.arena = arena; run.charts = &ch; run.n_charts = 1;
    AlfOut out; memset(&out, 0, sizeof out); AlfStats st; memset(&st, 0, sizeof st);
    size_t only = 0;
    if (alf_piece(arena, &run, &only, 1, &out, &st, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, 0) || st.holes_filled != 1 || !out.nf ||
        st.holes_complete != 1 || st.holes_partial || st.holes_unfilled || st.open_nodes || st.open_area) fails++;
    double worst = 0;   /* the plane x = 5 (z index), with y and x following uv */
    for (size_t v = 0; v < out.nv; v++) worst = fmax(worst, fmax(fabs(out.xyz[3*v]-5), fmax(fabs(out.xyz[3*v+1]-out.uv[2*v+1]), fabs(out.xyz[3*v+2]-out.uv[2*v]))));
    if (!(worst < 1e-2)) fails++;
    fprintf(stderr, "  layer fill: %zu hole(s) filled with %zu faces, worst plane error %.2e: %s\n", st.holes_filled, out.nf, worst, fails ? "FAIL" : "ok");
    {   /* (v9p) the exact continuation reproduces a discrete harmonic sheet: x = 5 + 0.02 ((u-20)^2 - (v-20)^2) over a 41^2
         * grid with a 21 x 21 hole (the 5-point Laplacian of u^2 - v^2 is 0), to float precision */
        enum { KH = 41 };
        size_t NH = KH*KH, nodes[19*19], nn = 0; float *PH = malloc(3*NH*sizeof *PH); uint8_t *sh = calloc(NH, 1); int bad = !PH || !sh;
        double worst_h = 0;
        if (!bad) {
            for (size_t j = 0; j < KH; j++) for (size_t i = 0; i < KH; i++) {
                size_t v = j*KH+i; double du = (double)i-20, dv = (double)j-20;
                PH[3*v] = (float)(5+0.02*(du*du-dv*dv)); PH[3*v+1] = (float)j; PH[3*v+2] = (float)i;
                int in = i >= 11 && i < 30 && j >= 11 && j < 30;
                sh[v] = (uint8_t)(in ? 3 : 1);
                if (in) { nodes[nn++] = v; PH[3*v] = 0; PH[3*v+1] = 0; PH[3*v+2] = 0; }
            }
            AgGeo gh; ag_geo_flat(&gh, KH, KH); AgLayer Ph, Sh;      /* (v10) the plain arrays as a flat view */
            ag_layer_flat(&Ph, &gh, PH, 3*sizeof *PH); ag_layer_flat(&Sh, &gh, sh, 1);
            bad = alf_harmonic(&gh, &Ph, &Sh, alf_held_covered, nodes, nn) != 0;
            for (size_t q = 0; q < nn && !bad; q++) {
                size_t v = nodes[q], i = v%KH, j = v/KH; double du = (double)i-20, dv = (double)j-20;
                worst_h = fmax(worst_h, fmax(fabs(PH[3*v]-(5+0.02*(du*du-dv*dv))), fmax(fabs(PH[3*v+1]-(double)j), fabs(PH[3*v+2]-(double)i))));
            }
            bad |= !(worst_h < 1e-4);
        }
        fails += bad;
        fprintf(stderr, "  layer fill exact continuation: %zu nodes of a harmonic sheet, worst error %.2e vox: %s\n", nn, worst_h, bad ? "FAIL" : "ok");
        free(PH); free(sh);
    }
    {   /* (v9o) 64 holes in a curved sheet, filled on one thread and on a pool's four: the same fill, bit for bit, and the
         * pool's run put holes on its borrowed threads */
        enum { KB = 161 };
        Arena_T ab = Arena_new(); int bad = 0;
        float *bx = ARENA_ALLOC(ab, 3*KB*KB*sizeof *bx), *bu = ARENA_ALLOC(ab, 2*KB*KB*sizeof *bu);
        int32_t *bf = ARENA_ALLOC(ab, 6*(KB-1)*(KB-1)*sizeof *bf); size_t bn = 0;
        for (int y = 0; y < KB; y++) for (int x = 0; x < KB; x++) {
            size_t v = (size_t)(y*KB+x);
            bx[3*v] = (float)(5+2*sin(x/7.0)*cos(y/9.0)); bx[3*v+1] = (float)y; bx[3*v+2] = (float)x; bu[2*v] = (float)x; bu[2*v+1] = (float)y;
        }
        for (int y = 0; y+1 < KB; y++) for (int x = 0; x+1 < KB; x++) {
            if ((x-8)%20 < 8 && (y-8)%20 < 8 && x >= 8 && y >= 8 && x < 8+160 && y < 8+160) continue;   /* the 8 x 8 holes */
            int32_t a = y*KB+x, t[6] = {a, a+1, a+KB+1, a, a+KB+1, a+KB}; memcpy(bf+3*bn, t, sizeof t); bn += 2;
        }
        AsmChart cb; memset(&cb, 0, sizeof cb); cb.nv = KB*KB; cb.nf = bn; cb.xyz = bx; cb.uv = bu; cb.faces = bf; cb.placed = 1;
        cb.placement_state = ASM_PLACE_ROOT;
        AsmRun rb = {0}; rb.arena = ab; rb.charts = &cb; rb.n_charts = 1;
        AlfOut o1, o2; memset(&o1, 0, sizeof o1); memset(&o2, 0, sizeof o2);
        AlfStats s1, s2; memset(&s1, 0, sizeof s1); memset(&s2, 0, sizeof s2);
        ApgInner pool; pool.threads = 4; pool.waiting = 0; pool.active = 1; pool.parked = 0; s2.inner = &pool;
        size_t only1 = 0;
        bad |= alf_piece(ab, &rb, &only1, 1, &o1, &s1, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, 0) != 0;
        bad |= alf_piece(ab, &rb, &only1, 1, &o2, &s2, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, 0) != 0;
        bad |= s1.holes_filled != 64 || s2.holes_filled != 64 || s1.holes_borrowed != 0 || s2.holes_borrowed == 0;
        bad |= s1.holes_complete != 64 || s2.holes_complete != 64 || s1.holes_partial || s2.holes_partial ||
            s1.holes_unfilled || s2.holes_unfilled || s1.open_nodes || s2.open_nodes;
        bad |= o1.nv != o2.nv || o1.nf != o2.nf || !o1.nf;
        if (!bad) bad |= memcmp(o1.xyz, o2.xyz, 3*o1.nv*sizeof *o1.xyz) != 0 || memcmp(o1.faces, o2.faces, 3*o1.nf*sizeof *o1.faces) != 0;
        fails += bad;
        fprintf(stderr, "  layer fill on borrowed threads: %zu + %zu holes filled, %zu on the pool's threads, %zu faces each, the same "
                        "fill: %s\n", s1.holes_filled, s2.holes_filled, s2.holes_borrowed, o2.nf, bad ? "FAIL" : "ok");
        free(o1.xyz); free(o1.uv); free(o1.faces); free(o1.chart); free(o2.xyz); free(o2.uv); free(o2.faces); free(o2.chart);
        Arena_dispose(&ab);
    }
    {   /* the whole fill on an in-memory run, as the ribbon export calls it: the render mesh holds every source face
         * and then the same fill, and the record counts the hole */
        char dir[512], path[640], text[1024] = {0}; int bad = 1;
        if (!ves_selftest_dir(dir, sizeof dir, "asm_layer_fill")) {
            Arena_T rd = Arena_new(); MeshBinData mb; memset(&mb, 0, sizeof mb);
            snprintf(path, sizeof path, "%s/stage6_filled.vmesh", dir);
            if (!alf_run(&run, dir, NULL, 0, NULL, NULL, NULL, NULL) && !MeshBin_read_precise_arena(rd, path, &mb))
                bad = mb.nf != nf+out.nf || mb.nv != (size_t)(K*K)+out.nv;
            snprintf(path, sizeof path, "%s/layer_fill.json", dir);
            FILE *fp = fopen(path, "rb");
            if (!fp) bad = 1;
            else {
                size_t got = fread(text, 1, sizeof text-1, fp); text[got] = 0; fclose(fp);
                bad |= !strstr(text, "\"holes_filled\":1,") || !strstr(text, "\"holes_complete\":1,") ||
                    !strstr(text, "\"holes_partial\":0,") || !strstr(text, "\"holes_unfilled\":0,") ||
                    !strstr(text, "\"holes_left_open\":0,") || !strstr(text, "\"open_area\":0.000000,");
            }
            Arena_dispose(&rd);
            if (!bad) ves_selftest_clean(dir);
        }
        fails += bad;
        fprintf(stderr, "  layer fill run: %zu + %zu faces written beside the run: %s\n", nf, out.nf, bad ? "FAIL" : "ok");
    }
    {   /* A refused piece can keep a rim ledger even when no growth was recorded. */
        ApgGrown gr; memset(&gr, 0, sizeof gr);
        const float point[3] = {1, 2, 3}; int bad = 0;
        bad |= apg_rim_push(&gr.rims, point, 4, 5, 7) != 0;
        double rim_bytes = (double)(gr.rims.cap*sizeof *gr.rims.r);
        bad |= gr.rims.n != 1 || gr.rims.cap <= gr.rims.n;
        bad |= alf_grown_bytes(&gr) != rim_bytes || rim_bytes <= 0;
        bad |= apg_front_push(&gr.fronts, 0, 1, 2, 3, 4, 5) != 0;
        bad |= alf_grown_bytes(&gr) != rim_bytes+(double)(gr.fronts.cap*sizeof *gr.fronts.f);
        alf_grown_free(&gr);
        bad |= alf_grown_bytes(&gr) != 0;
        fails += bad;
        fprintf(stderr, "  retained growth accounting: rim-only capacity, contact fronts and release: %s\n", bad ? "FAIL" : "ok");
    }
    fails += alf_selftest_budget();                                  /* (v9w) */
    fails += alf_selftest_growth_emission();
    fails += alf_threads_selftest();
    fails += alf_surface_selftest();
    fails += alf_surface_adapter_selftest();
    fails += alf_signal_selftest();
    fails += ag_selftest();                                          /* (v10) the paged grid against the dense one */
    fails += alf_selftest_bridge();                                  /* (2026-11-02) GrowPatch's standard */
    free(out.xyz); free(out.uv); free(out.faces); free(out.chart); Arena_dispose(&arena); return fails;
}
