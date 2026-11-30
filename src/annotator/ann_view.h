#ifndef ANN_VIEW_H
#define ANN_VIEW_H

/* ann_view -- the depth views of a region, as the 8765 explorer computes them (fl10_ink_explorer.py band,
 * apply_filter, to_u8), from the pack's plane-major stack.npy:
 *   band: layers centre+k +- w reduced by max | min | mean, or one layer (single), or the gradient (grad);
 *   filter: raw | highpass (a - G25 a) | localnorm ((a - G16 a) / sqrt(G16 d^2 + 1)) | fibre (highpass minus its
 *     41-px row and column means) | crackle (local std of a difference of Gaussians, 9 x 9), with the large
 *     Gaussians as the explorer's smooth(): a block average, a Gaussian on the coarse grid, linear interpolation back;
 *   window: raw -> 0..255 (bake) or the stack's 0.5/99.5 percentiles (auto); the rest -> the image's own.
 * Outside the valid mask the view is 0. The view is built in row bands (the caller shows each as it lands) and
 * holds one byte per pixel plus one band of floats, so a 55k-wide line stays near a quarter GB. */

#include "ann_io.h"
#include "ann_turn.h"

#include <atomic>
#include <functional>
#include <memory>
#include <string>

namespace ann {

struct ViewSpec {
    int k = 0;
    std::string mode = "max";             /* max | min | mean | single | grad */
    int w = 4;                            /* the +- band, 0..8 */
    std::string filter = "sheet";         /* sheet (the TIFF page) | raw | highpass | localnorm | fibre | crackle */
    std::string contrast = "bake";        /* bake | auto */
    bool clahe = true;                    /* CT-50 study display treatment; source pixels unchanged */
    bool operator==(const ViewSpec &o) const
    {
        return k == o.k && mode == o.mode && w == o.w && filter == o.filter && contrast == o.contrast && clahe == o.clahe;
    }
    bool operator!=(const ViewSpec &o) const { return !(*this == o); }
    std::string describe() const;         /* "the TIFF view" | "depth +2 (max +-4, raw)" */
};

struct WindowStore;                       /* a windowed pack's chunks in memory (ann_view.cpp) */

class Stack {
public:
    bool open(const std::string &npy_path, int depth, int h, int w, std::string &err);
    /* the pack's stack (2026-10-21, lines as windows): a windowed pack -- region.json "stack": "window", no stack.npy
     * written -- is read through its sheet volume. A read loads the chunk files under it that are not yet held, several
     * at once, and the line keeps them: a view reads every row, so after the first one the line is in memory (its
     * window bytes: 0.54 of its stack.npy over the 174 lines of 2026-10-21, at most 6.5 GB). A later fragment is written
     * over an earlier one, as the build assembles the stack. Any other pack: its stack.npy. root: the repo root a
     * relative 'zarr' path is under. */
    bool open_pack(const std::string &region_dir, const std::string &root, int depth, int h, int w, std::string &err);
    ~Stack();
    void close();
    bool is_open() const { return npy_.is_open() || (bool)win_; }
    bool windowed() const { return (bool)win_; }
    std::string error() const;            /* why a windowed read failed (an unreadable chunk file), else empty */
    int depth = 0, h = 0, w = 0;
    bool read_rows(int plane, int row0, int rows, uint8_t *dst) const;   /* rows * w bytes */
    /* the layers under crop pixels (x, y) for i in [0, n): out[layer * n + i] */
    bool read_column(const int *xs, const int *ys, int n, uint8_t *out) const;
    /* this stack seen through the rect [x0, x1) x [y0, y1) of its pixels (2026-11-05, the close-up review's ORIGINAL: the
     * request box of a line, not the whole line): w and h become the rect's, rows and columns are rect pixels, and a
     * windowed pack reads only the chunks under the rect.  false (unchanged) for a rect outside the stack */
    bool crop(int x0, int y0, int x1, int y1);
private:
    bool open_window(const std::string &region_json, const std::string &root, int depth, int h, int w, std::string &err);
    Npy npy_;
    std::shared_ptr<WindowStore> win_;
    int ox_ = 0, oy_ = 0, full_w_ = 0, full_h_ = 0;      /* the crop's origin and the whole stack's size */
};

/* the chunked layer volume a pack's stack was cut from (region.json "zarr": uncompressed uint8 [depth, rows, cols],
 * v2 dot-separated chunks or v3 indexed rectangular shards) and the fragments that place the crop on it
 * (crop rect -> source origin, a whole-pixel shift each). A line of 500 px is a few chunk files here, where the
 * plane-major stack.npy costs a disk seek per row and layer (82 s on the HDD array for one cold column, 2026-10-07). */
class LayerZarr {
public:
    bool open(const std::string &region_dir, const std::string &repo_root, int depth, std::string &err);
    bool is_open() const { return !dir_.empty(); }
    /* the layers under crop pixels (xs[i], ys[i]): out[layer * n + i]; 0 outside every fragment */
    bool read_pixels(const int *xs, const int *ys, int n, uint8_t *out);
private:
    struct Frag { int c0, r0, c1, r1, u0, v0, u1, v1; FragTurn t; };   /* crop rect, source rect, the turn */
    const uint8_t *chunk(int cy, int cx);
    std::string dir_;
    int depth_ = 0, H_ = 0, W_ = 0, CH_ = 128, CW_ = 128;
    int shard_rows_ = 0, shard_cols_ = 0;
    std::vector<Frag> frags_;
    std::vector<std::pair<long long, std::vector<uint8_t>>> cache_;   /* most recent last, at most 96 chunks */
};

/* the stack's display window: 0.5 / 99.5 percentiles of the nonzero valid values in 64 rows spread over the region */
bool stack_window(const Stack &s, const Gray8 &valid, float win[2]);

/* progress(row0, rows): rows [row0, row0 + rows) of `out` are final */
bool compute_view(const Stack &s, const Gray8 &valid, int centre, const ViewSpec &v, const float stack_win[2], Gray8 &out,
                  const std::atomic<bool> &cancel, const std::function<void(int, int)> &progress, std::string &err,
                  int threads = 8, int first_row = 0);

int view_selftest(const std::string &scratch_dir);

}  // namespace ann

#endif
