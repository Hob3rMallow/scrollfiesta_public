/* ============================================================================
 * sheet_fuse.h -- every region of an assembled sheet made ONE solid surface, the close-up's way.
 *
 * The user, 2026-11-30: "The mesh assembly and grow-join stages of our pipeline tend to be kind of explode-y.
 * Conversely, if we take an exploded piece and we run it through the close-up code... it works well and we get a
 * nice solid piece, albeit with cracks. Make our mesh assembly code and grow-join code more like the close-up code
 * somehow, so that we get a nice solid piece with no mothballs or holes *all* the time."
 *
 * An assembled region (a layer assembly's protected region, a grow-join's joined group) is a PATCHWORK: per-cube
 * source charts abut with 1-3 vox steps and trim gaps, the grow-join's fill and growth sit beside them as separate
 * meshes, and every hole no membrane spanned stays open.  ink_closeup's surface stage (closeup_surface.h) makes a
 * solid sheet of the same charts by treating them as OBSERVATIONS of one surface.  SheetFuse_region does exactly that
 * for one whole region, in the region's own sheet layout (its frame):
 *
 *   observations  every face of the region -- source, fill, growth -- rasterised at 1 px = 1 vox (CloseupObs);
 *   fit           the close-up's fused grid (CLOSEUP_GRID_PX nodes, robust local quadrics, the ordinary
 *                 CLOSEUP_FILL_PX fill, the tear), with every observed blob ONE sheet (CloseupFitOpts.bridge_all:
 *                 the assembly certified the region as one sheet, so the close-up's cracks between blobs -- its
 *                 fill split between two components -- are bridged wherever the two sides continue each other in
 *                 3-D; the tear still opens a real 3-D jump);
 *   apron         FILL with observed papyrus on one side only goes (CloseupSurface_trim_apron): the sheet is never
 *                 extended past its observed edge;
 *   holes         every hole the region encloses is spanned by the close-up's Cartesian thin plate
 *                 (CloseupSurface_fill_holes, reach SHEET_FUSE_HOLE_REACH_PX): the GrowPatch standard of 11-02 as
 *                 MESH GEOMETRY (user 11-30: "keep making triangle geometry or quad geometry and attaching/connecting
 *                 it with correct mesh topology"), marked FILL;
 *   duplicates    FILL over papyrus the region shows elsewhere goes (CloseupSurface_dedup_fill); FILL within
 *                 SHEET_FUSE_GUARD_VOX of ANOTHER region's papyrus goes too (that papyrus is shown there: the
 *                 grow-join SOLID pass's guard, by kind -- on the fill's plane = an unjoined piece of the same sheet,
 *                 off it = a touching layer);
 *   flattening    SLIM of the fused surface (CloseupSurface_flatten_slim: coarse SLIM with a SCAF scaffold, injective,
 *                 rigidly aligned back to the frame so the region keeps its place and turn); a refused solve keeps the
 *                 frame (the region's own assembled layout), reported;
 *   mesh          the fused grid, two triangles a full cell, faces only inside one component;
 *   kept          an input face the fused surface does not show (its centroid over no node, or more than
 *                 SHEET_FUSE_KEPT_VOX off the surface: another layer under one frame point, a torn place) is carried
 *                 into the output as it was, its uv moved with the surface around it: nothing is dropped.
 *
 * Output vertices carry their source chart (DATA: the nearest observation's chart; else -1) and what they show
 * (SHEET_FUSE_ATTR_*).  Coordinates: world (z, y, x) float; uv double, 1 px = 1 vox.
 * ==========================================================================*/
#ifndef SHEET_FUSE_H
#define SHEET_FUSE_H

#include <stddef.h>
#include <stdint.h>

#include "sheet_fuse_join.h"

/* input face kinds */
enum { SHEET_FUSE_SOURCE = 0, SHEET_FUSE_FILL = 1, SHEET_FUSE_GROWTH = 2, SHEET_FUSE_KINDS = 3 };

/* per output vertex: what it shows */
enum {
    SHEET_FUSE_ATTR_SOURCE = 1,   /* a DATA node whose nearest observation is a source (mesher) face */
    SHEET_FUSE_ATTR_GROWTH = 2,   /* ... the grow-join's growth (traced on the prediction / CT) */
    SHEET_FUSE_ATTR_GJFILL = 3,   /* ... the grow-join's own fill or membrane */
    SHEET_FUSE_ATTR_FILL = 4,     /* a FILL node of the fused fit (gap, crack, enclosed hole): geometry only */
    SHEET_FUSE_ATTR_KEPT = 5,     /* an input face the fused surface does not show, kept as it was (5 + its kind: 5..7) */
    SHEET_FUSE_ATTR_BRIDGE = 8    /* (v10) the crack bridge of record over what the fit left open: geometry only */
};

typedef struct SheetFuseRegion {  /* one region's faces (borrowed) */
    size_t nv, nf;
    const float   *verts;         /* [nv*3] world (z, y, x) */
    const double  *uv;            /* [nv*2] the sheet layout, 1 px = 1 vox */
    const int32_t *faces;         /* [nf*3] */
    const int32_t *face_chart;    /* [nf] source chart (>= 0) */
    const uint8_t *face_kind;     /* [nf] SHEET_FUSE_SOURCE / _FILL / _GROWTH */
    int32_t id;                   /* region id (the guard's "self") */
} SheetFuseRegion;

/* ---- the guard: every region's papyrus in 3-D ----------------------------------------------------------------- */

typedef struct SheetFuseGuard SheetFuseGuard;

/* n points (z, y, x) with their region: one point kept per (cell, region), cell = cell_vox.  0 on success. */
int  SheetFuseGuard_build(const float *pts, const int32_t *region, size_t n, double cell_vox, SheetFuseGuard **out);
void SheetFuseGuard_free(SheetFuseGuard **g);
/* 1 when a kept point of a region other than self lies within r vox of p (0 otherwise); *offset (nullable) the
 * nearest such point's distance along nrm (unit, nullable: then its 3-D distance). */
int  SheetFuseGuard_near(const SheetFuseGuard *g, const float p[3], int32_t self, double r, const float *nrm,
                         double *offset);
/* (placement) regions merged into one group are one "self": group_of[region id] = the group's id (n entries, borrowed;
 * NULL: every region its own) */
void SheetFuseGuard_set_groups(SheetFuseGuard *g, const int32_t *group_of, size_t n);

/* ---- raster metrics (1 px = 1 vox) ----------------------------------------------------------------------------- */

typedef struct SheetFuseRaster {
    size_t covered;            /* pixels any face covers */
    size_t stacked;            /* ... covered by faces more than SHEET_FUSE_KEPT_VOX apart in 3-D (two surfaces) */
    size_t crack_px;           /* empty pixels the closing by SHEET_FUSE_CRACK_PX covers (cracks, trim gaps), the
                                * notches within SHEET_FUSE_CRACK_PX of the outside excepted */
    size_t holes, hole_px;     /* empty 4-connected pixel components the CLOSED coverage encloses (not reaching out) */
    size_t moths, moth_px;     /* ... of them under SHEET_FUSE_MOTH_PX pixels */
    size_t cells, distorted;   /* cells with three covered corners; of them distorted by the annotator's rule
                                * (ann_distort: an edge x1.41 / x0.71 of a voxel, or the corner under 69.5 / over
                                * 110.5 degrees) */
    size_t data_cells, data_distorted;   /* ... restricted to cells whose pixel shows data (attr given and < FILL) */
} SheetFuseRaster;

/* The metrics of a UV mesh's faces (at any uv magnitude: rasterised at a local integer origin); vattr (nullable) per
 * vertex SHEET_FUSE_ATTR_* for the data-cell counts.
 * 0 on success, -1 on no memory (m zeroed). */
int SheetFuse_raster(const float *verts, const double *uv, const int32_t *faces, size_t nf, const uint8_t *vattr,
                     SheetFuseRaster *m);

/* ---- one region ------------------------------------------------------------------------------------------------ */

typedef struct SheetFuseStats {
    size_t faces_in, faces_gated, obs, obs_downweighted;
    size_t nodes, data_nodes, fill_nodes;        /* after every step */
    size_t blobs, bridges, torn;
    size_t apron_dropped, dedup_dropped, guard_dropped, guard_on_plane;
    size_t holes_found, holes_staged, holes_refused, hole_nodes;   /* enclosed holes; thin plates staged; refused at
                                                                    * staging (orientation, contact); staged nodes */
    size_t holes_filled, holes_metric_refused;   /* staged patches the flattening's metric audit passed / refused */
    size_t holes_polished, polish_moved;   /* (v6) patches the full-resolution polish turned to passing; vertices it moved */
    size_t holes_relaxed;                  /* (v12) holes staged only after the membrane relaxation (insertion and relaxation) */
    size_t bridge_bays;                    /* (v12) record candidates in bays the closing shuts (not enclosed by the sheet) */
    /* (v10) the crack bridge of record (TifXYZ_bridge, the user's GrowPatch standard of 11-02) over every hole and every
     * gap inside the 20-vox closing the fit and the staged fills left open: its nodes, its solved components, and the
     * components it refused (no shore / two pieces / a physical discontinuity / shores that overlap); bridge_unflattened:
     * (v10b) bridged nodes dropped because the layout pass (the same record on the flattened layout) did not solve them */
    size_t bridge_nodes, bridge_components, bridge_unsolved, bridge_mixed, bridge_discontinuous, bridge_overlapping;
    size_t bridge_unflattened, contested_nodes;
    size_t bridge_over_layers;   /* (v10f) bridged nodes reopened: an input face lies there > SHEET_FUSE_KEPT_VOX away */
    /* (v13, SHEET_FUSE_UNTANGLE) the bridges' layout untangled instead of dropped: bridged nodes the layout record refused
     * and a plain harmonic fill laid; bridged nodes on faces turned before untangling; clusters untangled, left fold-free,
     * that needed a ring of the measured layout; measured layout nodes the rings moved */
    size_t bridge_uv_laid, bridge_turned_nodes, untangle_clusters, untangle_solved, untangle_ringed, untangle_measured;
    size_t untangle_stacked;     /* (v13b) bridged nodes dropped: fold-free, but their face lies over the region's other surface */
    int full_polish;             /* (v11) 1 the whole surface re-solved by SLIM at full resolution, 0 nothing to move,
                                  * -1 refused (the coarse layout kept) */
    /* (v12 diagnosis) the empty nodes the region still ENCLOSES after the bridge pass (no path of empty nodes to the grid's
     * border), by why they are empty: contested (the surface or another region's papyrus is there, or an observation sits
     * at the node), reopened over another layer, dropped by the layout (the bridges' layout pass did not solve them or
     * their faces turned over), or left by the record (a fold's overlapping shores, a discontinuity, no shore, two pieces) */
    size_t open_contested, open_over_layer, open_layout, open_record;
    size_t open_audit, open_staging;   /* ... a staged thin plate the metric audit refused; a hole the staging refused */
    size_t kept_faces;                           /* input faces carried as they were */
    double kept_area;                            /* ... their 3-D area, vox^2 */
    double area_in;                              /* 3-D area of the input faces */
    size_t out_nv, out_nf;
    int flattened;                               /* 1 SLIM, 0 refused (frame kept), -1 not attempted (no surface) */
    double flat_logs_p50, flat_logs_p99;         /* |log sigma| of the coarse flattening after SLIM */
    double resid_p50, resid_p90;                 /* |observation - surface|, vox */
    double seconds;
    SheetFuseRaster before, after;
} SheetFuseStats;

typedef struct SheetFuseOut {    /* malloc'd; SheetFuseOut_free */
    size_t nv, nf;
    float   *verts;              /* [nv*3] */
    double  *uv;                 /* [nv*2] */
    int32_t *faces;              /* [nf*3] */
    int32_t *chart;              /* [nv] source chart, -1 for FILL */
    uint8_t *attr;               /* [nv] SHEET_FUSE_ATTR_* */
} SheetFuseOut;
void SheetFuseOut_free(SheetFuseOut *o);
/* (2026-12-01, the take-in's fused render) every vertex of a fused region labelled with a SOURCE chart, as the grow-join
 * labels its fill and growth ("the source chart whose region they belong to"): a FILL / bridge vertex (chart -1) takes
 * the chart of its nearest labelled vertex through the mesh's edges (breadth-first; ties to the lower vertex), so a
 * close-up seeded from the fused sheet finds a registered owner for every vertex.  Returns the vertices left -1 (a
 * component with no labelled vertex), -1 on no memory. */
long SheetFuseOut_label_charts(SheetFuseOut *o);

/* Fuse one region (see the file comment).  guard (nullable) = every region's papyrus (NULL: every hole the region
 * encloses is filled, the close-up's way -- the close-up has no guard against other pieces); metrics: 1 measures the
 * input and the output by SheetFuse_raster into st->before / st->after; skin (nullable) receives the fused grid's
 * DATA nodes at their FRAME places (the placement's contacts, sheet_fuse_join.h: observed papyrus only).  0 on success (a region too small to fit is
 * carried whole as KEPT), -1 on no memory. */
int SheetFuse_region(const SheetFuseRegion *r, const SheetFuseGuard *guard, int metrics, SheetFuseOut *out,
                     SheetFuseStats *st, SheetFuseSkin *skin);

int SheetFuse_selftest(void);

#endif /* SHEET_FUSE_H */
