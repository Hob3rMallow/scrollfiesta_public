#ifndef SI_DATA_H
#define SI_DATA_H

/* si_data -- what the spiral umbilicus inspector reads.
 *
 *   Dataset      configs/inspector/<id>.json (scripts/inspector/spiral_dataset.py make): every path, the box, the
 *                base model's turn-mask declaration, the annotator lines of the sheet
 *   Axis         the region job's axis.csv (the umbilicus per slab), linear in z
 *   RawZarr      the CT: uncompressed uint8 zarr v2 (128^3 chunks); one slice plane = a 16 KB read per chunk; a
 *                small chunk cache for trilinear samples along a normal
 *   PredBits     the slice cache's bit planes (src/common/spiral_cache_format.h)
 *   MeshSlice    the slice cache's segments of one z, with a uniform grid for the nearest segment under the cursor
 *   LayersZarr   the sheet's 21-layer render (the TM3R input): [21, rows, cols] uint8, [21, 128, 128] chunks
 *   SheetMap     sheet (row, col) -> the export block and its ledger piece, the annotator line (crop / page), the
 *                close-up that replaced it
 * Every reader is safe to call from the loader threads; none touches the UI. */

#include "../common/spiral_cache_format.h"
#include "../orchestrator/orch_json.h"
#include "si_turnmask.h"

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace si {

struct PredSource {
    std::string name, label, cubes, bits;     /* bits: <cache>/pred_<name>.bits */
};

struct Block {
    int k = 0;
    long long col0 = 0, col1 = 0;
    std::string ledger;
};

struct RegionRef {
    std::string name, dir;
};

struct CloseupPatch {
    std::string id, line;
    std::vector<int> drop_pieces;
};

struct Dataset {
    std::string path, root, id, scroll, box, sheet, prefix;
    double voxel_um = 0;
    int bz0 = 0, bz1 = 0, by0 = 0, by1 = 0, bx0 = 0, bx1 = 0;  /* the box (half-open) */
    int context = 128;
    std::string raw_zarr, vmesh, axis_csv, layers_zarr, cache, busted_log, workspace, job_dir, strip_ledger;
    std::vector<PredSource> preds;
    std::vector<Block> blocks;
    std::vector<RegionRef> regions;
    std::vector<CloseupPatch> patches;
    int layers_depth = 21, layers_centre = 10;
    long long sheet_h = 0, sheet_w = 0;        /* the base sheet grid (close-ups sit in columns past it) */
    std::string model_label, model_ckpt, model_sha;
    TurnParams turn;
    bool has_turn = false;
    std::string render_rule;
    bool load(const std::string &path, std::string &err);
    std::string abs(const std::string &p) const;  /* repo-relative -> absolute */
};

/* the repo root above an exe / a file (the folder that holds CLAUDE.md) */
std::string find_repo_root(const std::string &from);
/* every configs/inspector/*.json under root */
std::vector<std::string> list_datasets(const std::string &root);

struct Axis {
    std::vector<double> z, y, x;
    bool load(const std::string &path, std::string &err);
    bool empty() const { return z.empty(); }
    void at(double zz, double &yy, double &xx) const;
};

class RawZarr {
public:
    bool open(const std::string &root, std::string &err);   /* <root>/0/.zarray */
    bool is_open() const { return !dir_.empty(); }
    long long shape[3] = {0, 0, 0}, chunk[3] = {128, 128, 128};
    /* rows y0..y0+h, cols x0..x0+w of slice z into dst (h * w); 0 outside / missing; threads > 1 reads chunks in parallel */
    bool read_plane(long long z, long long y0, long long x0, int h, int w, uint8_t *dst, int threads) const;
    /* trilinear at (z, y, x) through the chunk cache; 0 outside */
    float sample(double z, double y, double x);
    uint8_t voxel(long long z, long long y, long long x);
private:
    std::string chunk_path(long long cz, long long cy, long long cx) const;
    std::shared_ptr<std::vector<uint8_t>> get_chunk(long long cz, long long cy, long long cx);
    std::string dir_;
    char sep_ = '/';
    std::mutex mu_;
    std::list<std::pair<long long, std::shared_ptr<std::vector<uint8_t>>>> lru_;
    std::unordered_map<long long, std::list<std::pair<long long, std::shared_ptr<std::vector<uint8_t>>>>::iterator> map_;
};

class PredBits {
public:
    bool open(const std::string &path, std::string &err);
    bool is_open() const { return !path_.empty(); }
    SpiralPredHeader hd{};
    /* plane z unpacked into dst (hd.h * hd.w, 0/1); false outside the planes or on a read error */
    bool read_plane(int z, uint8_t *dst) const;
private:
    std::string path_;
};

struct Seg {
    float ay, ax, by, bx;            /* slice-plane endpoints (absolute voxels) */
    float ua, va, ub, vb;            /* sheet UV at the endpoints */
    float n[3];                      /* inward render normal (x, y, z) */
    uint32_t face;
    int32_t chart;
    uint8_t normal_ok, reversed;     /* reversed: the inward normal points away from the umbilicus */
};

struct MeshSlice {
    int z = 0;
    std::vector<Seg> segs;
    /* the hit grid over [gy0, gy0 + gh * cell) x [gx0, gx0 + gw * cell): CSR of segment indices */
    float cell = 16;
    int gy0 = 0, gx0 = 0, gh = 0, gw = 0;
    std::vector<uint32_t> start, items;
    double length = 0, reversed_length = 0;
    /* the cut's plane: z + 0.01, or z + 0.5 on a cube face, where no chart reaches the face (SPIRAL_SEG_SEAM) */
    bool seam = false;
    float plane_off = SPIRAL_PLANE_OFFSET;
    bool read(const std::string &cache_dir, int z, double axis_y, double axis_x, std::string &err);
    void build_grid(int y0, int x0, int h, int w);
    /* the nearest segment within r of (y, x): index or -1; t = the closest point's parameter, d2 its squared distance */
    int nearest(float y, float x, float r, float &t, float &d2) const;
};

/* the sheet's 21-layer render: [D, H, W] uint8, [D, 128, 128] chunks, "." separator, uncompressed */
class LayersZarr {
public:
    bool open(const std::string &dir, std::string &err);
    bool is_open() const { return !dir_.empty(); }
    long long D = 0, H = 0, W = 0, CH = 128, CW = 128;
    /* rows r0..r0+h, cols c0..c0+w, all layers: dst[(k * h + r) * w + c]; 0 outside / missing */
    bool read_block(long long r0, long long c0, int h, int w, uint8_t *dst);
    std::string chunk_name(long long cy, long long cx) const;
    /* read the chunks (cy, cx) not cached yet, `threads` at a time (the D: array answers 8 readers ~5x faster than one) */
    void prefetch(const std::vector<std::pair<long long, long long>> &keys, int threads);
private:
    std::shared_ptr<std::vector<uint8_t>> get_chunk(long long cy, long long cx);
    std::string dir_;
    std::mutex mu_;
    std::list<std::pair<long long, std::shared_ptr<std::vector<uint8_t>>>> lru_;
    std::unordered_map<long long, std::list<std::pair<long long, std::shared_ptr<std::vector<uint8_t>>>>::iterator> map_;
};

/* where a sheet pixel is, for the reports */
struct SheetWhere {
    int block = -1;                  /* export block k */
    long long block_col0 = 0;
    int ledger_piece = -1;           /* index in that block's ledger "pieces" */
    long long piece_c0 = 0, piece_c1 = 0, piece_r0 = 0, piece_r1 = 0;   /* in sheet columns / rows */
    long long px_mirror = 0, px_team = 0;
    int reflected = 0;
    std::string line;                /* the annotator line showing it ("" = none) */
    int piece = -1;                  /* the strip ledger's piece id (the sheet columns it spans) */
    int piece_tray = 0;              /* 1: the piece sits in the strip page's tray (small pieces), not a reading line */
    long long piece_x0 = 0, piece_x1 = 0;
    long long crop_x = 0, crop_y = 0, page_x = 0, page_y = 0;
    std::string closeup;             /* a close-up that replaced this piece in its line */
};

class SheetMap {
public:
    /* reads every line's region.json and lazily the block ledgers; call from a worker */
    bool load(const Dataset &ds, std::string &err);
    SheetWhere where(long long row, long long col);
    size_t fragments() const { return frags_.size(); }
private:
    struct Frag { std::string line; int piece; long long sx0, sy0, sx1, sy1, cx0, cy0, px0, py0; std::string closeup; };
    struct LedgerPiece { long long c0, c1, r0, r1, team, mirror; int reflected; };
    struct StripPiece { long long x0, x1, y0, y1; int id, tray; };
    std::vector<Frag> frags_;
    std::vector<StripPiece> strip_;            /* sorted by x0 (the pieces' columns never overlap) */
    std::vector<Block> blocks_;
    std::vector<CloseupPatch> patches_;
    std::string root_;
    std::mutex mu_;
    std::unordered_map<int, std::vector<LedgerPiece>> ledgers_;
};

int data_selftest(const std::string &scratch);

}  // namespace si

#endif
