#ifndef RIBBON_PATCH_INCLUDED
#define RIBBON_PATCH_INCLUDED

#include "ribbon_metric.h"

typedef struct RibbonPatchReport {
    RibbonAttachReport local;
    size_t source_vertices, source_faces, patch_vertices, patch_faces;
    size_t outside_pins, changed_vertices, changed_faces, outside_changed_faces;
    size_t stale_vertices, invalid_source_faces, changed_pins, path_failures;
    size_t source_nonpositive_patch_faces, overlap_pairs, contact_leaf_pairs;
    size_t first_overlap_a, first_overlap_b;
    double overlap_area, seconds;
    int contact_walk_complete, committed;
} RibbonPatchReport;

/* Apply an already solved source-coordinate patch transactionally. Captured
 * XYZ/UV/faces and their source IDs must match the current original-world
 * source exactly. Every vertex incident to an outside face is held exactly.
 * The local physical and boundary checks are repeated without optimizing;
 * each changed triangle is then queried against the ENTIRE source using the
 * existing native contact tree, with zero positive-area UV overlap allowed.
 * Unchanged outside defects remain byte-identical and are not relabelled as
 * repaired. This is a source-relative UV certificate, not a whole-source
 * anatomical/material or CT certificate. Return 0 on committed output, 1 on
 * a failed geometric check, -1 on invalid/stale input or incomplete work.
 * Source and patch UV may use either encoding; output is always float64.
 * uv64[source->nv*2] is untouched on every nonzero return. */
int RibbonPatch_apply(Arena_T arena, const MeshBinData *source,
                       const MeshBinData *captured, const MeshBinData *repaired,
                       const uint64_t *vertex_ids, const uint64_t *face_ids,
                       const uint8_t *core_faces, double *uv64,
                       RibbonPatchReport *report);

/* prefix names the native patch_input/solved.vmesh, vertex_ids/face_ids.u64
 * and core.u8 files. Only a checked final VMESH and report are written;
 * existing destinations are refused. No intermediate mesh dumps. */
int RibbonPatch_write(const char *source, const char *prefix, const char *output);
int RibbonPatch_selftest(void);

#endif
