/* ann_distort -- where a line's parametrization is distorted, for the bad-pixel layer's suggestion (user 2026-10-08:
 * "I can label the mask manually in the annotator, but if you want to give me an auto-mask distortion feature, I'm
 * all for it").
 *
 * Per crop pixel: the tifxyz cell its source pixel was rendered from -- region.json's fragments (crop -> source, a
 * later fragment wins), the layers report's blocks (or its one ledger, or its bare segment), each block's ledger
 * (window, segment, reflected pieces: "canvas columns [col0 - 1, col1) of a reflected piece: sheet pixel
 * (r, col0 + col1 - 2 - c)") -- and that cell's
 *   stretch  max |log2| of the 3-D lengths of its u and v edges (one node per voxel: healthy 0)
 *   shear    |cos| of the angle between them (healthy 0)
 * kept as one level: floor(64 * max(stretch / 0.5, shear / 0.35)), 254 at most; DISTORT_NONE off the cells.
 *
 * The suggestion: the distorted cells (level >= 64 / sensitivity) opened by a 5 px square (distortion thinner than that
 * is a seam, not an area: an automatic sheet's flattening seams cross in 31 px windows and made 16,397 and 61,749 px of
 * blobs on ordinary papyrus on PHerc1203 line06 / line07, none with the opening); a pixel whose 31 px window holds more
 * than 10% of them among its cells; 4-connected components under 400 px dropped. Calibrated on the PHerc0211 piece 2012
 * VC3D edit against the user's marks A..H: every mark hit, 45.6% of the marked rectangles suggested against 2.7% of the
 * rest (output/pherc0211_piece2012_edit_20261008/distortion/suggest_calibration.py,
 * output/annotator_distortion_20261008/seam_variants.py). Nothing is excluded until the user accepts a suggestion into
 * the bad-pixel layer. */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ann {

constexpr uint8_t DISTORT_NONE = 255;     /* no cell: off the pieces, or a node without a position */
constexpr float DISTORT_STRETCH = 0.5f;   /* |log2| of an edge's length: x1.41 or x0.71 */
constexpr float DISTORT_SHEAR = 0.35f;    /* |cos| between the edges: under 69.5 or over 110.5 degrees */
constexpr int DISTORT_OPEN = 5;           /* px, odd: distorted cells opened by this square first */
constexpr int DISTORT_WINDOW = 31;        /* px, odd: the density window */
constexpr float DISTORT_DENSITY = 0.10f;  /* share of distorted cells among the window's cells */
constexpr int DISTORT_MIN_AREA = 400;     /* px: smaller suggestions dropped */

struct DistortStats {
    size_t px = 0;                  /* crop pixels with a cell (inside valid.png, when the pack has one) */
    size_t off_valid = 0;           /* cells outside valid.png (mirror-handed or polluted render): left out */
    size_t distorted = 0;           /* of them, at or over the thresholds (sensitivity 1) */
    int fragments = 0, parts = 0, blocks = 0, reflected_px_parts = 0;
    double seconds = 0;
    std::string report;             /* the layers report read */
};

/* the level of one cell from its four nodes (x, y, z each; 00 = (r, c), 01 = (r, c + 1), 10 = (r + 1, c)) */
uint8_t distort_cell_level(const float *p00, const float *p01, const float *p10, const float *p11);
/* the levels of a region pack's crop pixels (w x h), DISTORT_NONE outside its valid.png (the papyrus the trainer and the
 * maps use; a block's mirror-handed pixels have cells but no valid papyrus); false + err when the pack records no tifxyz
 * geometry. progress
 * (pieces done, pieces) after each piece; cancel polled between pieces. A cold line on the RAID array (D:) reads at
 * 2-25 ms a row and channel: minutes; warm, about a second. */
bool distort_levels(const std::string &region_dir, int w, int h, std::vector<uint8_t> &level, DistortStats &st,
                    std::string &err, const std::function<void(int, int)> &progress = nullptr,
                    const std::atomic<bool> *cancel = nullptr);
/* the levels kept between sessions: <dir>\<name>_distortion_level.png + <name>_distortion.json, valid while the pack's
 * fragments, size and layers report (and this module's level rule) are the ones they were made from */
std::string distort_stamp(const std::string &region_dir, std::string &err);
bool distort_cache_load(const std::string &dir, const std::string &name, const std::string &stamp, int w, int h,
                        std::vector<uint8_t> &level, std::string &err);
bool distort_cache_save(const std::string &dir, const std::string &name, const std::string &stamp, int w, int h,
                        const std::vector<uint8_t> &level, const DistortStats &st, std::string &err);
/* the suggestion (1 suggested) from the levels at a sensitivity (1 = the calibrated thresholds, 2 = halved);
 * returns the suggested pixels */
size_t distort_suggest(const uint8_t *level, int w, int h, float sensitivity, std::vector<uint8_t> &out);
/* `annotator.exe --distortion <region dir> <out dir>`: the cache files (distort_cache_save) and
 * <name>_distortion_suggest.png (0 / 255); out dir = <workspace>\distortion fills the annotator's cache; 0 on success */
int distort_tool(const std::string &region_dir, const std::string &out_dir);
int distort_selftest(const std::string &scratch);

}  // namespace ann
