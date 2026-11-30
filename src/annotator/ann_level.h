#ifndef ANN_LEVEL_H
#define ANN_LEVEL_H

/* ann_level -- the ink map levelled (the user, 2026-11-09: "we should just level it. the fade doesn't help anything
 * here. can we implement the leveler as a filter inside the annotator as a real-time shader effect?").
 *
 * A saturated zone of an ink map ("splat") is a pedestal with the strokes standing on it. The levelling takes the
 * pedestal off in log-odds and keeps the strokes: p' = sigmoid(logit(p) - excess), excess = max(floor - b0, 0), where
 * floor is the map's local floor (the level between strokes: a soft minimum over 0.4 mm, then its mean over 1.5 mm)
 * and b0 the sheet's reference floor (the 75th percentile of the floor over the sheet). It only ever lowers the map,
 * is continuous in what it does (no threshold, so no seam), and leaves a sheet without a saturated zone alone. The
 * reference is scripts/ink/ink_saturation_guard.py `level`; level_selftest holds numbers computed by it.
 *
 * Here: the excess on a coarse grid (one cell per `step` image pixels, 8 unless the texture would pass 8192 cells),
 * computed once per map on the loader thread from the map's pixels (0 = off the sheet). The canvas shader samples it
 * (bilinear, cell centres) and applies the formula per screen pixel before the darkness of record, at the levels of
 * the map as read: what the levelling removes shows as removed. Display only: nothing is written, no label, no
 * training input and no map file changes. */

#include <cstdint>
#include <functional>
#include <vector>

namespace ann {

struct LevelField {
    int step = 0;                         /* image px per cell */
    int w = 0, h = 0;                     /* cells */
    float b0 = 0.0f;                      /* the sheet's reference floor (log-odds) */
    float max_excess = 0.0f;
    std::vector<float> excess;            /* w * h, row-major: the log-odds the levelled map sits below the map */
    bool ready() const { return !excess.empty(); }
    /* the excess as 16-bit texels of a texture whose value 1.0 means kRange log-odds */
    static constexpr float kRange = 16.0f;
    std::vector<uint16_t> texels() const;
    /* the excess at an image pixel's centre, bilinear between cell centres with the edge cells repeated: what the
     * shader samples */
    float at(double x, double y) const;
};

/* The field of a W x H map. row(y, dst) writes row y (W bytes, 0 = off the sheet) of the map in the frame the canvas
 * draws it in; it is called from several threads at once, each with its own dst. voxel_um: the scan's voxel size
 * (the scales are physical); <= 0 takes 9.362 (PHerc0211's). False (out empty) when no pixel is on the sheet. */
bool level_field(int W, int H, const std::function<void(int y, uint8_t *dst)> &row, double voxel_um, LevelField &out);

/* one map value (0..1) levelled by an excess: the shader's formula */
float level_apply(float m, float excess);

int level_selftest();

}  // namespace ann

#endif
