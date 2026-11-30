#ifndef ANN_CONTRAST_H
#define ANN_CONTRAST_H

#include "ann_io.h"
#include <atomic>
#include <functional>

namespace ann {
/* Display only: the CT-50 study preset. Robust 0.5/99.5% window, mask median
 * fill, clip limit 2, fixed 64-native-pixel tiles, bilinear LUT blending.
 * Full images provide the study crop's halo naturally. Tile coordinates do
 * not depend on zoom/pan; incomplete edge tiles use reflected source pixels.
 * Mutates only the caller's display copy. Progress rows are final. */
bool clahe_display(Gray8 &image, const Gray8 &valid, const std::atomic<bool> &cancel,
                   const std::function<void(int, int)> &progress, std::string &err);
/* The ink display of record's levels (2026-11-02, the PHerc0306B winners' rule, scripts/ink/ink_display.py): the q_lo and
 * q_hi percentiles (0..100, numpy's linear rule) of an 8-bit image over its nonzero pixels (0 = no data / no scan) inside
 * `valid` when it is given at the same size, as 0..1.  The map's levels are its median and 99.9th percentile; the faint
 * CT's, the view's 1st and 99.5th.  stride > 1 counts a regular lattice (every stride-th row and column) instead of every
 * pixel.  False (lo 0, hi 1) when no pixel counts. */
bool display_levels(const Gray8 &image, const Gray8 *valid, double q_lo, double q_hi, float &lo, float &hi, int stride = 1);
int contrast_selftest();
}
#endif
