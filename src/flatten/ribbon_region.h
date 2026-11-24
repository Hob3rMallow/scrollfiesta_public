#ifndef RIBBON_REGION_INCLUDED
#define RIBBON_REGION_INCLUDED

#include "ribbon_patch.h"

typedef struct RibbonRegionReport {
    RibbonAttachReport solve;
    RibbonPatchReport patch;
    size_t core_faces, context_faces, attempts, expansions;
    size_t fixed_edge_expansions, contact_expansions;
    size_t source_components, reflected_components, ambiguous_components, ambiguous_selected_faces;
    double seconds;
    int solver_status, time_limit, context_exhausted;
} RibbonRegionReport;

/* Repair every original triangle meeting the closed UV rectangle [u0,v0,u1,v1].
 * Context grows from native solver obstruction components and full-source
 * overlap witnesses. No chart lists, geometric cuts, dropped faces or relaxed
 * metric/contact bounds. The elapsed-time budget stops further search, not
 * source admission. All source XYZ, faces and outside incident UV stay exact.
 * A connected component's reference parity is its original-world-area vote;
 * a mirrored component keeps that frame. Ambiguous selected parity refuses.
 * uv64[nv*2] is transactional; 0=checked result, 1=incomplete search, -1=error.
 * Unchanged defects outside the moving region remain retained and uncertified.
 */
int RibbonRegion_repair(Arena_T arena, const MeshBinData *source,
                        const double rect[4], double seconds, double *uv64,
                        RibbonRegionReport *report);
int RibbonRegion_write(const char *source, const char *output,
                       const double rect[4], double seconds);
int RibbonRegion_selftest(void);

#endif
