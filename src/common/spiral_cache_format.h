#ifndef SPIRAL_CACHE_FORMAT_INCLUDED
#define SPIRAL_CACHE_FORMAT_INCLUDED

/* spiral_cache_format.h -- the on-disk slice cache of the spiral umbilicus inspector (2026-10-13; user: "a spiral
 * umbilicus inspector ... move down slices of a scroll (starting with pherc0211) and see, at each slice: the volume,
 * the pred, the mesh, moving over a point on the mesh, the winding mask that we use to feed TM3R").
 *
 * spiral_cache.exe (src/tools/spiral_cache.c) writes it once per dataset (configs/inspector/<id>.json) from the
 * assembled sheet mesh and the predictions; spiral_inspector.exe (src/inspector/) reads one slice at a time. An
 * axial slice of a 21^3 sheet mesh is ~10^5 segments, so a per-slice file pages in instantly where the 21.7 GB
 * stage6_repaired.vmesh would take minutes to read from D:.
 *
 *   <cache>/meta.json                 what was built from what (inputs' sizes and mtimes), counts, complete flags
 *   <cache>/slices.json               per slice: segments, mesh length, length whose inward normal points away from
 *                                     the umbilicus, predicted voxels (the inspector's z overview)
 *   <cache>/mesh/z%05d.seg            SpiralSegHeader + SpiralSeg records: the mesh cut by the plane
 *                                     z = Z + SPIRAL_PLANE_OFFSET (a vertex at or above it is above), chart runs led
 *                                     by a marker record. On a CUBE FACE (Z = box z0 + 128 k) the cut is at
 *                                     Z + SPIRAL_SEAM_OFFSET and every segment carries SPIRAL_SEG_SEAM: the assembled
 *                                     charts are inset into their cubes' owned boxes and stop short of every face
 *                                     (PHerc0211 fix2: by p50 0.16, p95 0.49 vox, on both sides; no chart spans a face),
 *                                     so no plane near the face meets the mesh (24-1,692 segments there against ~300,000
 *                                     on the slices beside them). Z + 0.5 meets 97% of the charts above the face.
 *   <cache>/pred_<name>.bits          SpiralPredHeader + one bit plane per slice of the box (1 = predicted)
 *
 * Little-endian, packed by construction (every field 4-byte aligned, no padding). */

#include <stdint.h>

#define SPIRAL_SEG_MAGIC "SPS1"
#define SPIRAL_PRED_MAGIC "SPPRED01"
#define SPIRAL_CACHE_SCHEMA "spiral-cache-v1"
#define SPIRAL_PLANE_OFFSET 0.01f            /* slice Z cuts the mesh at z = Z + 0.01 */
#define SPIRAL_SEAM_OFFSET 0.5f              /* ... and a cube-face slice at z = Z + 0.5 */
#define SPIRAL_CUBE 128                      /* the mesher's cube edge: faces at box z0 + 128 k */
#define SPIRAL_MESH_VERSION "spiral-mesh-v3 plane=Z+0.01 faces=Z+0.5"   /* mesh.done: a cache cut another way is rebuilt */

typedef struct SpiralSegHeader {
    char magic[4];               /* SPIRAL_SEG_MAGIC */
    int32_t z;                   /* the slice (absolute L0 voxel z) */
    uint32_t rec_bytes;          /* sizeof(SpiralSeg) */
    uint32_t reserved;
} SpiralSegHeader;

enum {
    SPIRAL_SEG_NORMAL_OK = 1u,   /* the face's UV triangle is not degenerate: n is vc_render's inward normal */
    SPIRAL_SEG_SEAM = 2u,        /* cut at Z + SPIRAL_SEAM_OFFSET: the slice lies on a cube face */
    SPIRAL_SEG_CHART = 0x80u     /* a marker: the records that follow belong to chart (int32 bits of a[0]) */
};

/* One face of the mesh cut by the slice plane. The inward normal is the one vc_render_tifxyz renders the 21 layers
 * along: -normalize(dP/du x dP/dv) in (x, y, z), u = sheet column, v = sheet row (the export ledger's "layers" rule),
 * so layer k of the TM3R stack sits at P + (k - 10) n. */
typedef struct SpiralSeg {
    float a[2];                  /* (y, x) of the first crossing (absolute L0 voxels) */
    float b[2];                  /* (y, x) of the second */
    float uva[2];                /* sheet (u, v) at a */
    float uvb[2];                /* sheet (u, v) at b */
    int8_t n[3];                 /* inward normal (x, y, z) x 127 */
    uint8_t flags;               /* SPIRAL_SEG_* */
    uint32_t face;               /* the face index in the vmesh (marker: the chart's first face) */
} SpiralSeg;

typedef struct SpiralPredHeader {
    char magic[8];               /* SPIRAL_PRED_MAGIC */
    int32_t z0, nz;              /* planes z0 .. z0 + nz - 1 */
    int32_t y0, x0, h, w;        /* the plane covers rows y0 .. y0 + h - 1, cols x0 .. x0 + w - 1 */
    uint32_t row_bytes;          /* (w + 7) / 8: bit (x & 7) of byte x >> 3, least significant first */
    uint32_t reserved[7];
} SpiralPredHeader;              /* 64 bytes */

#ifdef __cplusplus
static_assert(sizeof(SpiralSegHeader) == 16, "SpiralSegHeader");
static_assert(sizeof(SpiralSeg) == 40, "SpiralSeg");
static_assert(sizeof(SpiralPredHeader) == 64, "SpiralPredHeader");
#else
typedef char spiral_seg_header_size_check[sizeof(SpiralSegHeader) == 16 ? 1 : -1];
typedef char spiral_seg_size_check[sizeof(SpiralSeg) == 40 ? 1 : -1];
typedef char spiral_pred_header_size_check[sizeof(SpiralPredHeader) == 64 ? 1 : -1];
#endif

#endif
