#ifndef HOLDER_MESH_INCLUDED
#define HOLDER_MESH_INCLUDED
#include "../common/arena.h"
#include "../common/mesh_bin.h"

typedef struct HolderMeshComponent {
    size_t first_vertex, vertices, faces, excluded_vertices, unknown_vertices;
    size_t removed_faces, air_faces, sheet_faces;
    int reject;
} HolderMeshComponent;

typedef struct HolderMeshResult {
    HolderMeshComponent *component;
    size_t components, rejected, partial, unknown_vertices, removed_faces;
    int32_t *faces;
    size_t kept_faces;
    uint8_t *face_rejection; /* 0 retained, 1 holder mask, 2 observed air, 3 CT-supported holder sheet */
    size_t air_faces, sheet_faces;
} HolderMeshResult;

/* Reject only complete connected source components whose every used vertex
 * lies wholly inside the CT-derived holder mask. A mixed papyrus/holder
 * component stays intact. Retained faces keep their original vertex IDs.
 * origin and dimensions are z,y,x; every corner of a vertex's voxel cell must
 * be observed and excluded. Unknown context can never justify rejection. */
int HolderMesh_filter(Arena_T arena, const MeshBinData *mesh,
                      const uint8_t *excluded, const long origin[3],
                      const int dimensions[3], HolderMeshResult *out);
/* Within original components intersecting the holder mask, disconnect only
 * faces with a vertex, edge midpoint or centroid whose complete voxel
 * neighborhood, expanded by margin, is observed below air_max. Reclassify the remaining connected fragments by
 * the same whole-fragment holder predicate. Unknown CT retains the face.
 * Original component IDs and per-face rejection reasons remain in the result. */
int HolderMesh_filter_ct(Arena_T arena, const MeshBinData *mesh,
                         const uint8_t *excluded, const uint8_t *raw,
                         const long origin[3], const int dimensions[3],
                         int air_max, int margin, HolderMeshResult *out);
/* Opt-in local CT plate-profile and smooth-sheet rejection, seeded by the
 * holder mask. No mesh positions or retained source face IDs are changed. */
int HolderMesh_filter_ct_sheet(Arena_T arena, const MeshBinData *mesh,
                               const uint8_t *excluded, const uint8_t *raw,
                               const long origin[3], const int dimensions[3],
                               int air_max, int margin, HolderMeshResult *out);
/* Optional neighbouring original meshes are read-only fitting context. Output
 * geometry and all rejection indices still refer exclusively to mesh. */
int HolderMesh_filter_ct_sheet_context(Arena_T arena,const MeshBinData *mesh,const MeshBinData *context,
                                       const uint8_t *excluded,const uint8_t *raw,
                                       const long origin[3],const int dimensions[3],
                                       int air_max,int margin,HolderMeshResult *out);
int HolderMesh_selftest(void);
#endif
