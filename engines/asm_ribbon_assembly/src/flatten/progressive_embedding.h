#ifndef PROGRESSIVE_EMBEDDING_INCLUDED
#define PROGRESSIVE_EMBEDDING_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "../common/arena.h"

/* Progressive Embedding (Shen, Jiang, Zorin, Panozzo, "Progressive Embedding", ACM TOG 38(4), SIGGRAPH 2019) as the
 * injectivity repair of a 2-D triangle map: the faces a step leaves inverted or crushed are repaired in local patches
 * whose rim keeps its position -- the patch's free vertices are COLLAPSED (half-edge collapses under the link
 * condition, chosen to remove invalid faces) until every remaining face is valid, then re-inserted in the reverse order
 * (vertex splits), each placed in the kernel of its one-ring nearest to where the step wanted it, and smoothed locally on
 * the symmetric Dirichlet energy of its original faces with a line search that never inverts a face.  Free vertices may
 * lie on the mesh boundary (their one-ring is a fan).  A patch that cannot be repaired grows by rings; one that still
 * fails is reported and left for the caller (no vertex of a failed patch moves).
 *
 * The 2-D map is SLIM's (the user, 2026-10-19: all 2-D flattening is SLIM): this module only makes a step's endpoint
 * valid so SLIM can take it, rather than shortening the step for every face because one face would invert.
 *
 * A face is VALID when it is strictly positively oriented (UvGuard_positive) and its Jacobian determinant against its
 * rest triangle -- the layout area over the rest area -- is at least the floor. */

typedef struct ProgEmbedMesh *ProgEmbedMesh;

typedef struct ProgEmbedParams {
    double det_floor;        /* a face with a Jacobian determinant under this is repaired (layout area / rest area) */
    int first_ring;          /* the patch: the invalid faces and this many vertex rings around them ... */
    int max_ring;            /* ... grown by two rings per retry up to this */
    size_t max_patch_faces;  /* a patch larger than this is reported failed instead of being repaired */
    int smooth_sweeps;       /* Gauss-Seidel sweeps of per-vertex Newton on the patch after the re-insertion */
    /* the second strategy on a patch progressive embedding could not repair: Total Lifted Content untangling (Du et al.
     * 2020, src/flatten/tlc_untangle.h) with the same fixed rim; tlc_first tries it before progressive embedding */
    int tlc, tlc_first, tlc_sweeps;
    double tlc_alpha;
} ProgEmbedParams;

typedef struct ProgEmbedStats {
    size_t invalid_in, invalid_out;      /* invalid faces before / after */
    size_t patches, patches_failed, grown;
    size_t collapses, splits, kernel_fallbacks;
    size_t tlc_tries, tlc_repaired;      /* patches handed to TLC, and the ones it repaired */
    size_t patch_faces_max;
    double seconds;
} ProgEmbedStats;

void ProgEmbed_default_params(ProgEmbedParams *p);

/* The connectivity of a mesh (vertex -> faces, boundary vertices) for repeated repairs of its maps; faces stay
 * referenced, not copied.  NULL on failure. */
ProgEmbedMesh ProgEmbed_mesh_new(Arena_T arena, const int32_t *faces, size_t nf, size_t nv);

/* The number of invalid faces of uv (rest: [3 nf] per face (length, along, height): vertex 0 at the origin, vertex 1 at
 * (length, 0), vertex 2 at (along, height), height > 0). */
size_t ProgEmbed_count_invalid(ProgEmbedMesh m, const double *rest, const double *uv, double det_floor);

/* Repairs uv in place.  target (nullable, [2 nv]): where each vertex should be (default: uv as given).  fixed
 * (nullable, [nv]): vertices that never move.  Returns 0 when every face ends valid, 1 when some patch could not be
 * repaired (its vertices keep their input positions; the invalid faces remain, counted in invalid_out), -1 on error.
 * Scratch comes from arena (restored before return). */
int ProgEmbed_repair(Arena_T arena, ProgEmbedMesh m, const double *rest, double *uv, const double *target,
                     const uint8_t *fixed, const ProgEmbedParams *p, ProgEmbedStats *st);

/* A scratch step discarded on rejection. Failed steps can have incomplete
 * counts (invalid_out == SIZE_MAX) and must never be read back as geometry. */
typedef struct {
    uint32_t first, end, vfirst, vend;
} ProgEmbedSpan;
/* Internal. Only for patches on a partition that was proved by ala_partition:
 * adjacent face intervals with increasing disjoint vertex intervals. */
int ProgEmbed_closed_step(Arena_T arena,ProgEmbedMesh m,const double *rest,double *uv,
                          const ProgEmbedParams *p,ProgEmbedStats *st,
                          const ProgEmbedSpan *span,size_t count,int helpers,int audit,int *used);

int ProgEmbed_no_seeds(const int32_t *faces,const double *rest,const double *uv,
                       double floor,size_t begin,size_t end);
int ProgEmbed_try_step(Arena_T arena, ProgEmbedMesh m, const double *rest, double *uv,
                       const ProgEmbedParams *p, ProgEmbedStats *st);

/* Unit tests (scratch only in memory): returns the number of failures. */
int ProgEmbed_selftest(void);

#endif
