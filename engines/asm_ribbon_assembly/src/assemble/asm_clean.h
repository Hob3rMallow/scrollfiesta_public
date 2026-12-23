#ifndef ASM_CLEAN_INCLUDED
#define ASM_CLEAN_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"
#include "../common/mesh_bin.h"
#include "asm_types.h"

/* ============================================================================
 * asm_clean.h -- one cube mesh -> its charts, proactively cleaned.
 *
 * A chart is one connected component of the cube mesh, kept whole.  The
 * proactive cleaning is exactly what was measured elsewhere and nothing
 * more: geometrically double-sided prediction blobs go to extras;
 * tiny confetti goes to extras; non-manifold components and
 * components with handles are flagged (extras in this version, opened by a
 * tree-cotree cut later).  Neck splitting is NOT done here: the global
 * layout is the only reliable signal for that (see asm_cut).
 * ==========================================================================*/

typedef struct AsmCleanOpts {
    double blob_area_per_face;   /* legacy config/cache field; density never excludes a chart */
    double blob_double_sided;    /* fraction of vertices with the chart's own surface 1.5-8 vox along the normal */
    double min_chart_area;       /* charts below this are confetti */
    double stress_band;          /* flattening band for the SUSPECT flag */
    int    flatten_iters;        /* ARAP iteration cap */
    int    projection_first;     /* opt-in: accept a strictly certified source projection before solving */
    const char *profile_dir;     /* diagnostic (NULL = off): one CSV of per-chart flatten step seconds per cube */
    int    tile_cut;             /* opt-in (2026-10-12): the crumple split is the tile cut (AsmFlatten_tile_cut), and a
                                  * chart whose valid map fails the chart certificate is tile-cut as well */
    double route_hopeless;       /* with tile_cut: an ARAP map with more than this area fraction outside the strict
                                  * band goes straight to the tile cut (ASM_CLEAN_ROUTE_BAD; 0 = never) */
    int    route_all_bad;        /* with tile_cut (opt-in, 2026-10-12): every ARAP map with any strict-band failure skips
                                  * the recovery steps: up to route_hopeless it is excise-cut on that map, above it
                                  * tile-cut whole */
    int    excise_cut;           /* with tile_cut: an uncertified chart with a valid map is excise-cut on that map (1, the
                                  * default since 2026-10-12) or tile-cut whole like a routed chart (0: the 'tc' arm,
                                  * which measured better pieces and fewer tears on p1218_6) */
    int    tile_stitch_first;    /* with tile_cut: the cut's warm unions accept a certified stitched seed as it stands */
    int    tile_average_first;   /* with tile_cut: ... and first a certified rigidly aligned average (no solve at all) */
    int    tile_band_steps;      /* with tile_cut: the band recovery's step cap inside the cut (0 = the flattener's own) */
    int    band_first;           /* the local band recovery right after ARAP, before the metric continuation (opt-in) */
    int    band_stall;           /* the local band recovery's stall window in steps (0 = off; AsmFlatten_band_stall) */
    int    tile_polish;          /* with tile_cut: each kept piece of the cut relaxed once from its own map (opt-in) */
    int    tile_star;            /* with tile_cut: the regrow forms star unions (ASM_TILE_CUT_STAR, opt-in) */
    int    recovery_seeds;       /* the flatten cascade's recovery seeds 3, 2, 1 (ASM_FLATTEN_RECOVERY_SEEDS) */
    int    tile_local_arap;      /* with tile_cut: local warm unions in the regrow (ASM_TILE_CUT_LOCAL_ARAP, opt-in) */
    int    tile_cut_valid;       /* with tile_cut: a VALID map without the chart certificate is tile-cut too (1, the
                                  * default); 0 keeps it whole for the layer assembly's glue, its distortion deferred
                                  * (the user, 2026-10-20: "our distortion bounds were definitely too tight"), and the
                                  * tile cut only rescues charts no seed flattens.  PHerc0358 4x5x5: the valid-map cuts
                                  * re-flattened ~94k-face unions dozens of times (25-30 s each, the inventory's tail) and
                                  * left their tiles without relations to each other */
    int    recovery_uncertified; /* opt-in (2026-10-20): a chart that no certified seed, rescue or cut flattens keeps the
                                  * first VALID recovery map (AsmFlatten_chart_valid), SUSPECT, its distortion deferred to
                                  * the layer assembly.  PHerc0358 4x5x5 fast inventory: 12 crumpled charts (204k vox^2)
                                  * were dropped, several of them between two big pieces of one wrap */
} AsmCleanOpts;

typedef struct AsmCleanStats {
    size_t components;
    size_t blobs, tiny, nonmanifold, handles, flat_failed, suspect, kept;
    size_t verts_in, faces_in;
    size_t verts_kept, faces_kept, verts_blob, faces_blob;
    double area_in, area_kept, area_blob;
    double flatten_sec;
    size_t projected;            /* fresh charts certified without a flattening solve */
    size_t degenerate_split;     /* charts flattened without their zero-area faces */
    size_t degenerate_faces;     /* zero-area faces moved into excluded remainder charts */
    size_t crumple_split;        /* unflattenable charts rescued by excising their crumpled regions */
    size_t crumple_pieces;       /* certified pieces those charts became (in the layout) */
    size_t crumple_faces;        /* faces left in their excluded FLAT_FAILED remainder charts */
    double crumple_area_excluded;
    size_t tile_cut_uncertified;  /* valid but uncertified maps the tile cut replaced (tile_cut) */
    size_t tile_cut_routed;       /* of those, charts routed straight from ARAP (ASM_CLEAN_ROUTE_BAD) */
    size_t valid_uncertified;     /* charts kept on a valid uncertified recovery map (recovery_uncertified) */
    double valid_uncertified_area;
    size_t certified_recovery;        /* valid uncertified maps replaced by a certified recovery-seed map */
    size_t certified_recovery_failed; /* valid uncertified maps no recovery seed certified (kept, SUSPECT) */
    double certified_recovery_area;
} AsmCleanStats;

void AsmClean_default_opts(AsmCleanOpts *o);

/* Split `mesh` (one cube, world frame) into charts.  Chart arrays are
 * allocated from `persist` (they outlive the call); `scratch` is saved and
 * restored.  Every chart is flattened unless excluded.  `cube` is the pile
 * index stamped into each record.  out_charts receives a persist-allocated
 * array of n charts (ids are assigned later by the run).  A component that
 * fails to flatten only because of zero-area faces (a mesher slit closed by
 * collinear triangles) is kept as the chart without them when that flattens;
 * the zero-area faces follow the components as an excluded TINY remainder
 * chart of the same component, so every source face stays accounted for.
 * A component no seed flattens is cut down to its certified pieces around
 * its crumpled regions (AsmFlatten_rescue_crumpled): the largest keeps the
 * component's slot, the others follow the components in the layout, and the
 * excised faces follow as one excluded FLAT_FAILED chart.  Returns 0. */
int AsmClean_cube(Arena_T scratch, Arena_T persist,
                  const MeshBinData *mesh, int32_t cube,
                  const AsmCleanOpts *opts,
                  AsmChart **out_charts, size_t *out_n,
                  AsmCleanStats *stats);

/* Boundary mask of a chart-local mesh: mark[nv] = 1 where the vertex touches
 * an edge with exactly one incident face.  Scratch is restored. */
void AsmClean_boundary_mask(Arena_T scratch, size_t nv,
                            const int32_t *faces, size_t nf, uint8_t *mark);

int AsmClean_selftest(void);

#endif
