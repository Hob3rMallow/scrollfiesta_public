#ifndef ASM_READING_ORDER_INCLUDED
#define ASM_READING_ORDER_INCLUDED
#include "asm_types.h"
#include "asm_axis.h"

/* Read-only physical navigation. Does not change placements, connect sheets,
 * paint missing material or certify CT identity. Relative turn coordinates
 * are meaningful only inside their reported, consistent evidence group. */
int AsmReadingOrder_write(const AsmRun *run,const AsmAxis *axis,const char *dir);
int AsmReadingOrder_case(const char *input,const char *axis_path,const char *dir);
/* Approximate presentation coordinates, NOT certified cross-piece joins.
 * Source phase is lifted only over measured passing seams; the free gauge
 * of each piece is set by its area-weighted radius / global pitch. */
typedef struct AsmRibbonKey {
    double turn_lo,turn_hi,angular_gradient[2];
    int source_supported;
    /* the chart's radius about the axis (vox) and, when the run carries a wrap index (AsmRun.wrap_winding), its
     * integer wrap: the ribbon then orders by the solved winding and measures the gaps along a wrap in vox */
    double radius;
    int32_t wrap;
    int wrap_known;
} AsmRibbonKey;
int AsmReadingOrder_ribbon_keys(const AsmRun *run,const AsmAxis *axis,AsmRibbonKey *keys);
/* Load a wrap index (wrap_index.exe's wrap_index.csv + wrap_charts.csv in dir) into run->wrap_winding /
 * run->wrap_number for the charts on its main island (the island holding the most kept area); other charts keep
 * the radius / pitch gauge.  0 on success with *loaded charts; -1 when the files are absent or unreadable. */
int AsmReadingOrder_load_wrap(AsmRun *run,const char *dir,size_t *loaded);
int AsmReadingOrder_selftest(void);
#endif
