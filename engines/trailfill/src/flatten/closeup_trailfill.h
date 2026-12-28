/* ============================================================================
 * closeup_trailfill.h -- the gaps of a completed close-up, solved from measured edge to measured edge
 *
 * A completed close-up is a CloseupGrid of measured nodes (DATA) and of what the completion passes extrapolated beside
 * them (FILL).  The extrapolation runs out from each side on its own and is torn again where the two sides disagree:
 * what is left are moth trails and holes whose edges are guesses themselves.  Here no guess is kept.  Every node that
 * was not measured is solved at once, held by the measured nodes alone:
 *
 *   domain   the measured nodes closed by a disk of reach_vox, the nodes extrapolated before, and what these enclose; measured
 *            parts that lie beside each other on the chart but not in the scan are closed each by itself
 *   frame    the measured sheet's tangent frame beside the gaps, carried into them harmonically, orthonormal
 *   plate    the thin plate through the measured nodes, in all three coordinates, whose steps are pulled to those of the
 *            frame: over tension_nodes and more the fill keeps the sheet's lengths instead of swinging out
 *   sheets   the next sheet outside and inside on every node's normal, in the per-cube meshes, followed into the gap
 *   share    the papyrus summed from the inner to the outer sheet; the measured sheet sits at some share of the sum,
 *            which is carried into the gap harmonically; the target is where the sum reaches it
 *   surface  one offset along the normal per node: the plate's energy and the pull of the target together, weld_vox
 *            being the distance from the measured sheet at which both count the same
 *   face     the papyrus face of the sheet itself, looked for in the scan between the next sheets (closeup_trailface.h); where
 *            it is clear it takes the target's place, with face_weld_vox, and the offsets are solved again
 *   cuts     a place where the surface then runs across the layers around it (the per-cube meshes), back against the frame,
 *            or from one next sheet to another is a tear when the measured sheets on its two sides run the same way on
 *            different layers, for longer than the gap is wide: a cut one node wide from end to end of the place, and
 *            everything is solved again, each side going on by itself, until no such place is left; where the two sides of a
 *            cut then end on one layer, it is closed again
 *   walls    where the measured sheet itself climbs to another layer in a shorter way than it can (joined pieces that lie on
 *            different layers), the climbing nodes are no papyrus: they are solved again like a gap, and cut when the sheets on both
 *            sides say so; without a cut they are put back
 *
 * A gap is solved as a whole and nothing is refused node by node, so apart from the cuts no hole is left inside it.  Measured nodes
 * never move, but for those of walls that are cut.  A fill changes what is connected to what: the caller flattens the surface again (SLIM) and may solve
 * once more in that flattening (uv_nodes), which relaxes the fill to the lengths the surface really has.
 *
 * Coordinates: world points (z, y, x), lengths in voxels of the scan; a lattice step is g->h px = g->h voxels.
 * ==========================================================================*/
#ifndef CLOSEUP_TRAILFILL_INCLUDED
#define CLOSEUP_TRAILFILL_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"
#include "closeup_surface.h"
#include "closeup_trailface.h"

typedef struct TrailFillOpts {
    double reach_vox;        /* gaps up to twice this wide are closed */
    double line_vox;         /* the next sheets are looked for this far along the normal, either way (< 64) */
    double weld_vox;         /* plate and evidence count the same this far from the measured sheet */
    double tension_nodes;    /* over this length the frame's steps hold against the plate's bending; 0: no pull (a control) */
    double air, papyrus;     /* grey levels of air and of solid papyrus; papyrus <= air: measured beside the gaps */
    int    evidence;         /* 0: the plate alone (a control) */
    int    cuts;             /* 0: nothing is cut (a control) */
    int heal;                            /* close a cut again where its two sides end on one layer */
    int walls;                           /* measured nodes that only climb between two layers are solved again and cut */
    const uint8_t *cut_before;           /* [nn] 1 on the nodes that a run before left open on this lattice: places to look at,
                                          * whatever the new fill does there (NULL: none) */
    int    face_passes;      /* times the sheet's face is looked for; 0: not at all (a control) */
    double face_weld_vox;    /* plate and a clear face count the same this far from the measured sheet */
    double own_step_vox;                 /* the sheet's own mesh is followed into a gap while its height steps by less than this */
    int    show_hidden;      /* known answer: the hidden sheet's own mesh stays (a control: is it followed?) */
    int    recto;            /* the written face looks along the stored normals (+1) or against them (-1); 0: the stronger face */
    TrailFaceOpts face;      /* its sense is set from recto */
    const float *hide;       /* [nn*3], NULL: a test's hidden sheet, whose own per-cube mesh is left out too: a gap has none */
} TrailFillOpts;

/* What a node of the result is.  DOUBLED is the caller's mark (TrailFill_run does not set it): a filled node that lies on
 * papyrus which the surface holds elsewhere. */
enum { TRAILFILL_NONE = 0, TRAILFILL_MEASURED = 1, TRAILFILL_BETWEEN = 2 /* both next sheets seen */, TRAILFILL_PLATE = 3,
       TRAILFILL_DOUBLED = 4 };

typedef struct TrailFillStats {
    size_t measured, extrapolated;       /* nodes before: measured, extrapolated */
    size_t solved, added;                /* nodes solved now; of these empty before */
    size_t loose;                        /* nodes extrapolated before that no measured node touches: removed */
    size_t between;                      /* solved nodes with a next sheet on both sides */
    size_t holes_before, holes_after;    /* enclosed empty places of the surface, without those that a cut opens */
    size_t parts_joined;                 /* measured parts that a fill now connects to another */
    size_t parts_apart;                  /* groups of measured parts beside one that is somewhere else in the scan: not connected */
    size_t cubes, cubes_absent, chunks;  /* per-cube meshes read, not there; scan chunks read */
    size_t judged, crossing_first, crossing;     /* solved nodes with layers near them; of these across the layers or running
                                                  * back before the first cut and at the end */
    size_t cuts, cut_nodes;              /* cuts that stay, and the nodes they take */
    size_t cuts_closed, healed;          /* cuts closed again because both sides end on one layer; nodes closed, also of others */
    size_t walls, wall_nodes, wall_back; /* walls in the measured sheet; its nodes there that were solved again and stay so;
                                          * nodes put back because no cut followed */
    double layer;                        /* distance of two layers beside the gaps, vox (0: not known) */
    int passes, unsettled;               /* solutions; 1: places were left when the passes ran out */
    double air, papyrus;                 /* the grey levels used */
    double offset_p50, offset_p90;       /* distance of the surface from the plate, vox */
    size_t single;                       /* solved nodes with exactly one mesh sheet between the two next ones */
    double single_p50, single_p90;       /* its distance from the target, which does not know it, vox */
    size_t single_on;                    /* of these the ones that the solved surface lies on, within TRAILFACE_MESH_VOX */
    size_t own;                          /* solved nodes into which the sheet's own mesh runs on from the measured sheet */
    TrailFaceStats face;                 /* the last look for the sheet's face */
    double face_seconds;
    double seconds, solve_seconds, mesh_seconds, scan_seconds, layer_seconds;
} TrailFillStats;

/* A place where the fill crosses the layers, cut or left as it is. */
typedef struct TrailFillCut {
    int32_t node, end[2];                /* lattice nodes: the middle and the ends of the way through it */
    int made, pass;                      /* cut or not; after which solution */
    size_t took, open;                   /* nodes of the way that were cut; of these the ones that stay cut */
    size_t nodes, sides;                 /* its size; nodes of the way with measured sheet on both sides */
    float centre[3];
    double length;                       /* of the way, px */
    double least;                        /* the worst cosine with the layers, negative: running back */
    double height, overlap, width;       /* the measured sides: apart across the layers, one over the other (negative: papyrus
                                          * missing between them), vox; apart on the chart, px */
    double turn;                         /* cosine between their normals */
    size_t same, other;                  /* sheets followed straight across from one side to the other: how many arrive as the
                                          * same neighbour, how many as another one */
    size_t measured;                     /* nodes of the way that were measured sheet: a wall's; other then counts the places where
                                          * the layer of one side is seen to run on beside the other one, same those where none is */
    int32_t mid[2];                      /* a wall's: measured nodes on its two sides, near its middle; -1: none */
    double around;                       /* the way from the one to the other over the measured sheet, px; infinite: none within TRAILFILL_WALL_AROUND lengths */
} TrailFillCut;
typedef struct TrailFillCuts { TrailFillCut *v; size_t n, cap; } TrailFillCuts;
void TrailFillCuts_free(TrailFillCuts *c);

/* What a run saw, per node ([nn] each, any of them NULL; heights over the plate along its normal, NAN: not known). */
typedef struct TrailFillTrace {
    float *up, *dn;                      /* the next sheets outside (> 0) and inside (< 0) */
    float *target, *offset;              /* where the evidence puts the sheet; where the surface went */
    float *normal;                       /* [nn*3] the plate's normal */
    float *along;                        /* cosine between the surface and the layers around it, negative: running back */
    float *face, *clear;                 /* the surface whose face the scan shows, and how clear it is (0 .. 1) */
    float *own_mesh, *material;
} TrailFillTrace;

/* How far a fill is from sheet that was hidden from it (TrailFill_known_answer), by distance to the nearest edge. */
enum { TRAILFILL_BINS = 5 };
typedef struct TrailFillCheck {
    size_t n[TRAILFILL_BINS];
    double p50[TRAILFILL_BINS], p90[TRAILFILL_BINS];     /* distance from the hidden sheet along its normal, vox */
    double over5[TRAILFILL_BINS];                        /* share more than 5 vox off */
    size_t hidden, cut;                                  /* hidden nodes; of these cut, every one of them wrongly */
    TrailFaceStats face;                                 /* the run's last look for the sheet's face */
    double face_seconds;
} TrailFillCheck;
extern const double TrailFill_bin_vox[TRAILFILL_BINS + 1];

void TrailFillOpts_default(TrailFillOpts *o);

/* The banks of the cuts: bank[k] = 1 on every node of the surface that touches (also by a corner) a node that a cut took, 0
 * on all others.  cut, bank: [nn].  Returns their number. */
size_t TrailFill_banks(const CloseupGrid *g, const uint8_t *cut, uint8_t *bank);

/* Solve every node of g that is not measured (above).  raw: the scan (cubetable_init's directory); sheets: the per-cube
 * meshes, <sheets>/<cube>/<cube>_step12_final/<cube>_step12_final_all.vmesh; either NULL: the plate alone.  uv_nodes
 * (nullable, [nn*2]): a flattening of the surface, whose lengths replace the lattice's.  kind (nullable, [nn]) gets
 * TRAILFILL_*, cut (nullable, [nn]) 1 on the nodes taken by cuts, cuts (nullable) every cut and every
 * place left closed in the last solution (appended), trace (nullable) what the last solution saw.  Solved nodes become FILL with chart -1, and connected parts share one component.
 * All scratch from arena, given back before the return.  0 on success (also when there is nothing to solve), -1 on failure (g may then
 * hold solved nodes and is not to be used). */
int TrailFill_run(Arena_T arena, CloseupGrid *g, const double *uv_nodes, const char *raw, const char *sheets,
                  const TrailFillOpts *o, uint8_t *kind, uint8_t *cut, TrailFillCuts *cuts, TrailFillStats *st,
                  TrailFillTrace *trace);

/* A test with a known answer on a real chart: the outlines of the chart's own gaps are moved onto measured sheet, that
 * sheet is hidden, solved again and compared.  Moves are drawn from seed until `share` of the hidden outline is
 * measured sheet.  g is not changed; solved (nullable) receives the filled copy, whose nodes on hidden sheet are the FILL
 * nodes that are DATA in g, for the caller to free.  0 on success, 1 when no move fits, -1 on failure. */
int TrailFill_known_answer(Arena_T arena, const CloseupGrid *g, const char *raw, const char *sheets,
                           const TrailFillOpts *o, uint32_t seed, double share, TrailFillCheck *out, CloseupGrid *solved,
                           TrailFillTrace *trace);

/* A place where the surface lies over itself the same way round: it covers two sheets there. */
typedef struct TrailFillTwice {
    int32_t node, other;                 /* lattice nodes: in the middle of the place, and the one over it in the other layer */
    size_t nodes, measured;              /* lattice nodes of the place; of these with measured sheet in both layers */
    double height, away;                 /* medians: distance of the layers, vox; distance of the two parts on the chart, px */
} TrailFillTwice;
typedef struct TrailFillTwices { TrailFillTwice *v; size_t n, cap, nodes; } TrailFillTwices;     /* nodes: of all places, listed or not */
void TrailFillTwices_free(TrailFillTwices *c);

/* Every place where g lies over itself (one entry for its two layers), the largest first.  Changes nothing.  0 on success. */
int TrailFill_twice(Arena_T arena, const CloseupGrid *g, TrailFillTwices *out);

int TrailFill_selftest(void);

#endif
