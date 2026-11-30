#include "ann_distort.h"

#include "ann_io.h"
#include "../orchestrator/orch_json.h"

#include "tiffio.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>

namespace ann {

using orch::Json;

namespace {

bool read_json(const std::string &path, Json &j, std::string &err)
{
    std::string text;
    if (!read_file(path, text)) { err = "cannot read " + path; return false; }
    size_t at = 0;
    if (const char *e = orch::json_parse(text, j, &at)) { err = path + ": " + e + " at byte " + std::to_string(at); return false; }
    return true;
}

/* one float32 sample per pixel, in strips. A window is read straight from the file when the strips are uncompressed
 * (a tifxyz channel of a 52k-column block is 1.2 GB; a piece needs a few MB of it), through whole strips otherwise.
 * A piece's window is one short read per row, so its rows go to several threads, each with its own handle: one at a
 * time, a cold PHerc1203 line (42 pieces, 120k reads) took 130 s on the RAID array, warm 1.2 s. */
/* the uncompressed rows' file, read at offsets from several threads: a HANDLE (random access) on Windows, a descriptor
 * (pread) elsewhere */
#ifdef _WIN32
typedef HANDLE RawFile;
static const RawFile kNoRawFile = INVALID_HANDLE_VALUE;
static RawFile raw_open(const std::string &path)
{
    return CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                       OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
}
static void raw_close(RawFile f) { CloseHandle(f); }
/* exactly n bytes at `at` */
static bool raw_read_at(RawFile f, uint64_t at, void *dst, size_t n)
{
    OVERLAPPED ov{};
    ov.Offset = (DWORD)(at & 0xffffffffu);
    ov.OffsetHigh = (DWORD)(at >> 32);
    DWORD got = 0;
    return ReadFile(f, dst, (DWORD)n, &got, &ov) && got == (DWORD)n;
}
#else
typedef int RawFile;
static const RawFile kNoRawFile = -1;
static RawFile raw_open(const std::string &path) { return ::open(path.c_str(), O_RDONLY | O_CLOEXEC); }
static void raw_close(RawFile f) { ::close(f); }
static bool raw_read_at(RawFile f, uint64_t at, void *dst, size_t n)
{
    size_t done = 0;
    while (done < n) {
        ssize_t got = pread(f, (char *)dst + done, n - done, (off_t)(at + done));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        done += (size_t)got;
    }
    return true;
}
#endif

class FloatTiff {
public:
    FloatTiff() = default;
    FloatTiff(const FloatTiff &) = delete;
    FloatTiff &operator=(const FloatTiff &) = delete;
    ~FloatTiff() { close(); }
    bool open(const std::string &path, std::string &err);
    void close();
    int w() const { return w_; }
    int h() const { return h_; }
    bool raw() const { return raw_; }
    /* rows [r0, r1) x cols [c0, c1) into dst, row-major; uncompressed rows on up to `threads` threads */
    bool read(int r0, int r1, int c0, int c1, float *dst, std::string &err, int threads = 1);

private:
    bool raw_rows(RawFile fh, int ra, int rb, int r0, int c0, int c1, float *dst) const;
    std::string path_;
    TIFF *t_ = nullptr;
    RawFile fh_ = kNoRawFile;
    bool raw_ = false, swap_ = false;
    int w_ = 0, h_ = 0, rps_ = 1;
    std::vector<uint64_t> off_;
    std::vector<float> strip_;
    int strip_at_ = -1;
};

bool FloatTiff::open(const std::string &path, std::string &err)
{
    close();
    path_ = path;
    t_ = tiff_open(path, "r");
    if (!t_) { err = "cannot open " + path; return false; }
    uint32_t w = 0, h = 0, rps = 0;
    uint16_t bps = 0, spp = 1, fmt = SAMPLEFORMAT_UINT, comp = COMPRESSION_NONE, planar = PLANARCONFIG_CONTIG;
    TIFFGetField(t_, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(t_, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetFieldDefaulted(t_, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(t_, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetFieldDefaulted(t_, TIFFTAG_SAMPLEFORMAT, &fmt);
    TIFFGetFieldDefaulted(t_, TIFFTAG_COMPRESSION, &comp);
    TIFFGetFieldDefaulted(t_, TIFFTAG_PLANARCONFIG, &planar);
    TIFFGetFieldDefaulted(t_, TIFFTAG_ROWSPERSTRIP, &rps);
    if (TIFFIsTiled(t_) || bps != 32 || spp != 1 || fmt != SAMPLEFORMAT_IEEEFP || w == 0 || h == 0 || w > (uint32_t)INT32_MAX ||
        h > (uint32_t)INT32_MAX) {
        err = path + ": not a float32, one-sample, stripped TIFF";
        close();
        return false;
    }
    w_ = (int)w;
    h_ = (int)h;
    rps_ = (int)std::min<uint32_t>(std::max<uint32_t>(rps, 1u), h);
    if (comp == COMPRESSION_NONE && planar == PLANARCONFIG_CONTIG) {
        uint64_t *offs = nullptr;
        const uint32_t n = TIFFNumberOfStrips(t_);
        if (n > 0 && TIFFGetField(t_, TIFFTAG_STRIPOFFSETS, &offs) && offs) {
            off_.assign(offs, offs + n);
            fh_ = raw_open(path);
            raw_ = fh_ != kNoRawFile;
            swap_ = TIFFIsByteSwapped(t_) != 0;
        }
    }
    return true;
}

void FloatTiff::close()
{
    if (t_) TIFFClose(t_);
    t_ = nullptr;
    if (fh_ != kNoRawFile) raw_close(fh_);
    fh_ = kNoRawFile;
    raw_ = false;
    off_.clear();
    strip_.clear();
    strip_at_ = -1;
}

bool FloatTiff::raw_rows(RawFile fh, int ra, int rb, int r0, int c0, int c1, float *dst) const
{
    const size_t n = (size_t)(c1 - c0);
    for (int r = ra; r < rb; r++) {
        const int s = r / rps_;
        const uint64_t at = off_[(size_t)s] + ((uint64_t)(r - s * rps_) * (uint64_t)w_ + (uint64_t)c0) * 4u;
        float *d = dst + (size_t)(r - r0) * n;
        if (!raw_read_at(fh, at, d, n * sizeof(float))) return false;
        if (swap_) TIFFSwabArrayOfFloat(d, (tmsize_t)n);
    }
    return true;
}

bool FloatTiff::read(int r0, int r1, int c0, int c1, float *dst, std::string &err, int threads)
{
    if (!t_ || r0 < 0 || c0 < 0 || r1 > h_ || c1 > w_ || r0 >= r1 || c0 >= c1) {
        err = path_ + ": rows [" + std::to_string(r0) + ", " + std::to_string(r1) + ") x columns [" + std::to_string(c0) + ", " +
              std::to_string(c1) + ") are not inside the image";
        return false;
    }
    const size_t n = (size_t)(c1 - c0);
    if (raw_) {
        const int rows = r1 - r0, T = std::max(1, std::min(threads, rows / 8));
        std::vector<char> ok((size_t)T, 0);
        std::vector<std::thread> th;
        for (int i = 1; i < T; i++)                       /* a synchronous handle serializes its reads: one per thread */
            th.emplace_back([&, i] {
                const int ra = r0 + (int)((int64_t)rows * i / T), rb = r0 + (int)((int64_t)rows * (i + 1) / T);
                RawFile h = raw_open(path_);
                if (h == kNoRawFile) return;
                ok[(size_t)i] = raw_rows(h, ra, rb, r0, c0, c1, dst) ? 1 : 0;
                raw_close(h);
            });
        ok[0] = raw_rows(fh_, r0, r0 + (int)((int64_t)rows / T), r0, c0, c1, dst) ? 1 : 0;
        for (auto &t : th) t.join();
        if (std::find(ok.begin(), ok.end(), (char)0) != ok.end()) {
            err = path_ + ": a short read in rows [" + std::to_string(r0) + ", " + std::to_string(r1) + ")";
            return false;
        }
        return true;
    }
    for (int r = r0; r < r1; r++) {                      /* compressed: whole strips, one at a time */
        const int s = r / rps_;
        if (s != strip_at_) {
            strip_.resize((size_t)rps_ * (size_t)w_);
            if (TIFFReadEncodedStrip(t_, (uint32_t)s, strip_.data(), (tmsize_t)(strip_.size() * sizeof(float))) < 0) {
                strip_at_ = -1;
                err = path_ + ": strip " + std::to_string(s) + " is unreadable";
                return false;
            }
            strip_at_ = s;
        }
        std::memcpy(dst + (size_t)(r - r0) * n, &strip_[(size_t)(r - s * rps_) * (size_t)w_ + (size_t)c0], n * sizeof(float));
    }
    return true;
}

/* a tifxyz the layers were rendered from, over full-sheet columns [col0, col1) */
struct Block {
    int64_t col0 = 0, col1 = std::numeric_limits<int64_t>::max();
    std::string segment;
    std::vector<std::pair<int64_t, int64_t>> reflected;   /* reflected pieces' block-local columns [c0, c1) */
    /* the block-local cell column a block-local sheet column was rendered from (the ledger's canvas rule) */
    int64_t cell(int64_t c) const
    {
        for (const auto &p : reflected)
            if (c >= p.first - 1 && c < p.second) return p.first + p.second - 2 - c;
        return c;
    }
};

bool read_ledger(const std::string &path, Block &b, bool take_window, std::string &err)
{
    Json j;
    if (!read_json(path, j, err)) return false;
    b.segment = j.str("segment");
    if (b.segment.empty()) { err = path + ": no segment"; return false; }
    if (const Json *w = j.get("window"); w && w->type == Json::Object) {
        const int64_t c0 = w->i64("col0", 0), c1 = w->i64("col1", std::numeric_limits<int64_t>::max());
        if (take_window) {
            b.col0 = c0;
            b.col1 = c1;
        } else if (c0 != b.col0 || c1 != b.col1) {
            err = path + ": its window [" + std::to_string(c0) + ", " + std::to_string(c1) + ") is not the layers report's block [" +
                  std::to_string(b.col0) + ", " + std::to_string(b.col1) + ")";
            return false;
        }
    }
    const Json *pf = j.get("piece_fields"), *ps = j.get("pieces");
    if (pf && ps && pf->type == Json::Array && ps->type == Json::Array) {
        int ic0 = -1, ic1 = -1, ir = -1;
        for (size_t i = 0; i < pf->a.size(); i++) {
            const std::string &k = pf->a[i].s;
            if (k == "col0") ic0 = (int)i;
            else if (k == "col1") ic1 = (int)i;
            else if (k == "reflected") ir = (int)i;
        }
        if (ir >= 0 && (ic0 < 0 || ic1 < 0)) { err = path + ": reflected pieces without their columns"; return false; }
        if (ir >= 0)
            for (const Json &p : ps->a) {
                if (p.type != Json::Array || (int)p.a.size() <= std::max(ir, std::max(ic0, ic1))) continue;
                if (p.a[(size_t)ir].n != 0) b.reflected.emplace_back((int64_t)p.a[(size_t)ic0].n, (int64_t)p.a[(size_t)ic1].n);
            }
    }
    return true;
}

/* the layers report's tifxyz: its blocks (sheet_from_blocks), its one ledger, or a bare segment (an intake whose
 * render canvas is the sheet grid) */
bool read_blocks(const std::string &report, std::vector<Block> &blocks, std::string &err)
{
    Json lr;
    if (!read_json(report, lr, err)) return false;
    const Json *bl = lr.get("blocks");
    if (bl && bl->type == Json::Array && !bl->a.empty()) {
        for (const Json &e : bl->a) {
            Block b;
            b.col0 = e.i64("col0", -1);
            b.col1 = e.i64("col1", -1);
            if (b.col0 < 0 || b.col1 <= b.col0) { err = report + ": a block without its columns"; return false; }
            if (!read_ledger(e.str("ledger"), b, false, err)) return false;
            blocks.push_back(std::move(b));
        }
        return true;
    }
    if (!lr.str("ledger").empty()) {
        Block b;
        if (!read_ledger(lr.str("ledger"), b, true, err)) return false;
        blocks.push_back(std::move(b));
        return true;
    }
    if (!lr.str("segment").empty()) {
        Block b;
        b.segment = lr.str("segment");
        blocks.push_back(std::move(b));
        return true;
    }
    err = report + ": no tifxyz recorded (no blocks, ledger or segment)";
    return false;
}

struct Segment {
    FloatTiff c[3];
};

}  // namespace

uint8_t distort_cell_level(const float *p00, const float *p01, const float *p10, const float *p11)
{
    float du[3], dv[3];
    for (int k = 0; k < 3; k++) {
        du[k] = 0.5f * ((p01[k] - p00[k]) + (p11[k] - p10[k]));
        dv[k] = 0.5f * ((p10[k] - p00[k]) + (p11[k] - p01[k]));
    }
    const float lu = std::sqrt(du[0] * du[0] + du[1] * du[1] + du[2] * du[2]);
    const float lv = std::sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
    const float st = std::max(std::fabs(std::log2(std::max(lu, 1e-3f))), std::fabs(std::log2(std::max(lv, 1e-3f))));
    const float sh = std::fabs(du[0] * dv[0] + du[1] * dv[1] + du[2] * dv[2]) / std::max(lu * lv, 1e-6f);
    const float q = std::floor(64.0f * std::max(st / DISTORT_STRETCH, sh / DISTORT_SHEAR));
    return (uint8_t)std::max(0.0f, std::min(254.0f, q));    /* a NaN reads as 254: distorted */
}

bool distort_levels(const std::string &region_dir, int w, int h, std::vector<uint8_t> &level, DistortStats &st, std::string &err,
                    const std::function<void(int, int)> &progress, const std::atomic<bool> *cancel)
{
    const auto t0 = std::chrono::steady_clock::now();
    st = DistortStats();
    if (w <= 0 || h <= 0) { err = "an empty region"; return false; }
    Json rj;
    if (!read_json(join_path(region_dir, "region.json"), rj, err)) return false;
    st.report = rj.str("layers_report");
    if (st.report.empty()) { err = "the pack records no layers report: the geometry of its render is unknown"; return false; }
    std::vector<Block> blocks;
    if (!read_blocks(st.report, blocks, err)) return false;
    st.blocks = (int)blocks.size();
    const Json *frs = rj.get("fragments");
    if (!frs || frs->type != Json::Array) { err = "region.json: no fragments"; return false; }
    level.assign((size_t)w * (size_t)h, DISTORT_NONE);
    std::vector<std::unique_ptr<Segment>> segs(blocks.size());
    std::vector<float> buf[3];
    std::vector<int64_t> cc;
    const int nfr = (int)frs->a.size();
    int done = 0;
    for (const Json &f : frs->a) {
        if (cancel && cancel->load()) { err = "cancelled"; return false; }
        if (progress) progress(done, nfr);
        done++;
        const Json *cr = f.get("crop"), *so = f.get("source");
        if (!cr || !so || cr->type != Json::Array || so->type != Json::Array || cr->a.size() < 4 || so->a.size() < 2) continue;
        const int64_t x0 = (int64_t)cr->a[0].n, y0 = (int64_t)cr->a[1].n, x1 = (int64_t)cr->a[2].n, y1 = (int64_t)cr->a[3].n;
        const int64_t sx0 = (int64_t)so->a[0].n, sy0 = (int64_t)so->a[1].n;      /* the source of crop (x0, y0) */
        const int64_t cx0 = std::max<int64_t>(x0, 0), cy0 = std::max<int64_t>(y0, 0);
        const int64_t cx1 = std::min<int64_t>(x1, w), cy1 = std::min<int64_t>(y1, h);
        if (cx0 >= cx1 || cy0 >= cy1) continue;
        st.fragments++;
        for (int64_t y = cy0; y < cy1; y++)                                       /* a later fragment owns its rect */
            std::fill(&level[(size_t)y * (size_t)w + (size_t)cx0], &level[(size_t)y * (size_t)w + (size_t)cx1], DISTORT_NONE);
        const int64_t s_a = sx0 + (cx0 - x0), s_b = sx0 + (cx1 - x0);           /* source columns [s_a, s_b) */
        const int64_t t_a = sy0 + (cy0 - y0), t_b = sy0 + (cy1 - y0);           /* source rows [t_a, t_b) */
        for (size_t bi = 0; bi < blocks.size(); bi++) {
            const Block &B = blocks[bi];
            const int64_t a = std::max(s_a, B.col0), e = std::min(s_b, B.col1);
            if (a >= e) continue;
            if (!segs[bi]) {
                auto sg = std::make_unique<Segment>();
                static const char *const kName[3] = {"x.tif", "y.tif", "z.tif"};
                for (int k = 0; k < 3; k++)
                    if (!sg->c[k].open(join_path(B.segment, kName[k]), err)) return false;
                if (sg->c[1].w() != sg->c[0].w() || sg->c[2].w() != sg->c[0].w() || sg->c[1].h() != sg->c[0].h() ||
                    sg->c[2].h() != sg->c[0].h()) {
                    err = B.segment + ": x, y and z differ in size";
                    return false;
                }
                segs[bi] = std::move(sg);
            }
            Segment &sg = *segs[bi];
            const int64_t nw = sg.c[0].w(), nh = sg.c[0].h();                    /* the node grid */
            cc.resize((size_t)(e - a));
            int64_t cmin = std::numeric_limits<int64_t>::max(), cmax = std::numeric_limits<int64_t>::min();
            bool refl = false;
            for (int64_t s = a; s < e; s++) {
                const int64_t c = B.cell(s - B.col0);
                refl = refl || c != s - B.col0;
                cc[(size_t)(s - a)] = c;
                cmin = std::min(cmin, c);
                cmax = std::max(cmax, c);
            }
            st.reflected_px_parts += refl ? 1 : 0;
            const int64_t nr0 = std::max<int64_t>(t_a, 0), nr1 = std::min<int64_t>(t_b + 1, nh);   /* nodes of rows t, t + 1 */
            const int64_t nc0 = std::max<int64_t>(cmin, 0), nc1 = std::min<int64_t>(cmax + 2, nw);
            if (nr1 - nr0 < 2 || nc1 - nc0 < 2) continue;
            const size_t rw = (size_t)(nc1 - nc0), rh = (size_t)(nr1 - nr0);
            for (int k = 0; k < 3; k++) {                 /* one file at a time, its rows on 16 threads (one file's
                                                             requests sort well on the array; three files' seek) */
                buf[k].resize(rw * rh);
                if (!sg.c[k].read((int)nr0, (int)nr1, (int)nc0, (int)nc1, buf[k].data(), err, 16)) return false;
            }
            st.parts++;
            for (int64_t t = std::max(t_a, nr0); t + 1 < nr1 && t < t_b; t++) {
                uint8_t *L = &level[(size_t)(cy0 + (t - t_a)) * (size_t)w];
                const size_t ra = (size_t)(t - nr0) * rw, rb = ra + rw;
                for (int64_t s = a; s < e; s++) {
                    const int64_t c = cc[(size_t)(s - a)];
                    if (c < nc0 || c + 1 >= nc1) continue;
                    const size_t i = (size_t)(c - nc0);
                    float p00[3], p01[3], p10[3], p11[3];
                    bool ok = true;
                    for (int k = 0; k < 3; k++) {
                        p00[k] = buf[k][ra + i];
                        p01[k] = buf[k][ra + i + 1];
                        p10[k] = buf[k][rb + i];
                        p11[k] = buf[k][rb + i + 1];
                        ok = ok && p00[k] > 0 && p01[k] > 0 && p10[k] > 0 && p11[k] > 0;   /* a node without a position: -1 */
                    }
                    if (ok) L[(size_t)(cx0 + (s - s_a))] = distort_cell_level(p00, p01, p10, p11);
                }
            }
        }
    }
    if (progress) progress(nfr, nfr);
    const std::string vp = join_path(region_dir, "valid.png");
    if (file_exists(vp)) {                                /* only the papyrus the trainer and the maps use */
        Gray8 valid;
        if (!png_read_gray8(vp, valid, err)) return false;
        if (valid.w != w || valid.h != h) {
            err = vp + " is not the line's size";
            return false;
        }
        for (size_t i = 0; i < level.size(); i++)
            if (!valid.px[i] && level[i] != DISTORT_NONE) {
                level[i] = DISTORT_NONE;
                st.off_valid++;
            }
    }
    for (uint8_t v : level)
        if (v != DISTORT_NONE) {
            st.px++;
            st.distorted += v >= 64 ? 1 : 0;
        }
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

/* FNV-1a over what the levels depend on */
std::string distort_stamp(const std::string &region_dir, std::string &err)
{
    Json rj;
    if (!read_json(join_path(region_dir, "region.json"), rj, err)) return std::string();
    const Json *frs = rj.get("fragments");
    uint64_t vm = 0, vs = 0;
    file_stamp(join_path(region_dir, "valid.png"), vm, vs);
    std::string key = "ann_distort level v2 " + std::to_string(DISTORT_STRETCH) + " " + std::to_string(DISTORT_SHEAR) + "|" +
                      std::to_string(rj.i64("width")) + "x" + std::to_string(rj.i64("height")) + "|" + rj.str("layers_report") + "|valid " +
                      std::to_string(vm) + " " + std::to_string(vs) + "|";
    if (frs)
        for (const Json &f : frs->a) {
            const Json *cr = f.get("crop"), *so = f.get("source");
            if (cr) key += cr->dump();
            if (so) key += so->dump();
            key += ";";
        }
    uint64_t hsh = 1469598103934665603ull;
    for (unsigned char ch : key) {
        hsh ^= ch;
        hsh *= 1099511628211ull;
    }
    char b[24];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long)hsh);
    return b;
}

bool distort_cache_load(const std::string &dir, const std::string &name, const std::string &stamp, int w, int h,
                        std::vector<uint8_t> &level, std::string &err)
{
    Json j;
    if (!read_json(join_path(dir, name + "_distortion.json"), j, err)) return false;
    if (j.str("stamp") != stamp || j.i64("width") != w || j.i64("height") != h) {
        err = "made for another build of this line";
        return false;
    }
    Gray8 img;
    if (!png_read_gray8(join_path(dir, name + "_distortion_level.png"), img, err)) return false;
    if (img.w != w || img.h != h) {
        err = "the level image is not the line's size";
        return false;
    }
    level.swap(img.px);
    return true;
}

bool distort_cache_save(const std::string &dir, const std::string &name, const std::string &stamp, int w, int h,
                        const std::vector<uint8_t> &level, const DistortStats &st, std::string &err)
{
    if (!make_dirs(dir) && !dir_exists(dir)) {
        err = "cannot make " + dir;
        return false;
    }
    if (!png_write_gray8(join_path(dir, name + "_distortion_level.png"), level.data(), w, h, err)) return false;
    Json j = Json::object(), p = Json::object();
    j.set("region", Json::string(name));
    j.set("stamp", Json::string(stamp));
    j.set("width", Json::number(w));
    j.set("height", Json::number(h));
    j.set("layers_report", Json::string(st.report));
    j.set("px_with_cell", Json::number((double)st.px));
    j.set("px_cell_off_valid", Json::number((double)st.off_valid));
    j.set("px_distorted", Json::number((double)st.distorted));
    j.set("fragments", Json::number(st.fragments));
    j.set("parts", Json::number(st.parts));
    j.set("blocks", Json::number(st.blocks));
    j.set("reflected_parts", Json::number(st.reflected_px_parts));
    j.set("seconds_levels", Json::number(st.seconds));
    j.set("made_utc", Json::string(utc_iso()));
    p.set("stretch", Json::number(DISTORT_STRETCH));
    p.set("shear", Json::number(DISTORT_SHEAR));
    p.set("window", Json::number(DISTORT_WINDOW));
    p.set("density", Json::number(DISTORT_DENSITY));
    p.set("min_area", Json::number(DISTORT_MIN_AREA));
    p.set("level", Json::string("floor(64 * max(stretch / stretch_thr, shear / shear_thr)), <= 254; 255 = no cell"));
    j.set("params", p);
    if (!write_atomic(join_path(dir, name + "_distortion.json"), j.dump(true))) {
        err = "cannot write " + join_path(dir, name + "_distortion.json");
        return false;
    }
    return true;
}

namespace {

/* a binary opening by a k x k square (k odd), outside the raster = 0: erosion then dilation, each a row pass and a
 * column pass of running counts (a square is a row segment plus a column segment) */
void open_square(std::vector<uint8_t> &m, int w, int h, int k)
{
    const int r = k / 2;
    std::vector<uint8_t> t((size_t)w * (size_t)h, 0);
    for (int pass = 0; pass < 2; pass++) {                /* 0 erosion: all k inside and set; 1 dilation: any */
        const bool ero = pass == 0;
        for (int y = 0; y < h; y++) {                     /* rows: m -> t */
            const uint8_t *s = &m[(size_t)y * (size_t)w];
            uint8_t *d = &t[(size_t)y * (size_t)w];
            int n = 0;
            for (int x = 0; x < std::min(r, w); x++) n += s[x];
            for (int x = 0; x < w; x++) {
                if (x + r < w) n += s[x + r];
                if (x - r - 1 >= 0) n -= s[x - r - 1];
                d[x] = ero ? (uint8_t)(x - r >= 0 && x + r < w && n == k) : (uint8_t)(n > 0);
            }
        }
        std::vector<int32_t> cn((size_t)w, 0);            /* columns: t -> m */
        for (int y = 0; y < std::min(r, h); y++)
            for (int x = 0; x < w; x++) cn[(size_t)x] += t[(size_t)y * (size_t)w + (size_t)x];
        for (int y = 0; y < h; y++) {
            if (y + r < h)
                for (int x = 0; x < w; x++) cn[(size_t)x] += t[(size_t)(y + r) * (size_t)w + (size_t)x];
            if (y - r - 1 >= 0)
                for (int x = 0; x < w; x++) cn[(size_t)x] -= t[(size_t)(y - r - 1) * (size_t)w + (size_t)x];
            uint8_t *d = &m[(size_t)y * (size_t)w];
            const bool inside = y - r >= 0 && y + r < h;
            for (int x = 0; x < w; x++) d[x] = ero ? (uint8_t)(inside && cn[(size_t)x] == k) : (uint8_t)(cn[(size_t)x] > 0);
        }
    }
}

}  // namespace

size_t distort_suggest(const uint8_t *level, int w, int h, float sensitivity, std::vector<uint8_t> &out)
{
    out.assign((size_t)std::max(0, w) * (size_t)std::max(0, h), 0);
    if (w <= 0 || h <= 0) return 0;
    const int thr = (int)std::ceil(64.0 / std::max(0.05, (double)sensitivity));
    const int R = DISTORT_WINDOW / 2;
    /* the distorted cells, opened (a seam is not an area); out holds them until the window pass rewrites it */
    std::vector<uint8_t> &flag = out;
    for (size_t i = 0; i < flag.size(); i++) flag[i] = (uint8_t)(level[i] != DISTORT_NONE && level[i] >= thr);
    open_square(flag, w, h, DISTORT_OPEN);
    std::vector<uint8_t> dist;
    dist.swap(flag);
    out.assign((size_t)w * (size_t)h, 0);
    /* the distorted and the valid cells of the window: column sums over rows [y - R, y + R], then along the row */
    std::vector<int32_t> cf((size_t)w, 0), cv((size_t)w, 0);
    auto add_row = [&](int y, int32_t sgn) {
        const uint8_t *L = level + (size_t)y * (size_t)w;
        const uint8_t *D = &dist[(size_t)y * (size_t)w];
        for (int x = 0; x < w; x++) {
            if (L[x] == DISTORT_NONE) continue;
            cv[(size_t)x] += sgn;
            cf[(size_t)x] += D[x] ? sgn : 0;
        }
    };
    for (int y = 0; y < std::min(R, h); y++) add_row(y, 1);
    for (int y = 0; y < h; y++) {
        if (y + R < h) add_row(y + R, 1);
        if (y - R - 1 >= 0) add_row(y - R - 1, -1);
        int64_t sf = 0, sv = 0;
        for (int x = 0; x < std::min(R, w); x++) {
            sf += cf[(size_t)x];
            sv += cv[(size_t)x];
        }
        const uint8_t *L = level + (size_t)y * (size_t)w;
        uint8_t *o = &out[(size_t)y * (size_t)w];
        for (int x = 0; x < w; x++) {
            if (x + R < w) {
                sf += cf[(size_t)(x + R)];
                sv += cv[(size_t)(x + R)];
            }
            if (x - R - 1 >= 0) {
                sf -= cf[(size_t)(x - R - 1)];
                sv -= cv[(size_t)(x - R - 1)];
            }
            if (L[x] != DISTORT_NONE && (double)sf > (double)DISTORT_DENSITY * (double)sv) o[x] = 1;
        }
    }
    /* 4-connected components from the rows' runs; the small ones dropped */
    struct Span { int y, x0, x1; };                                                /* [x0, x1) */
    std::vector<Span> runs;
    std::vector<size_t> start((size_t)h + 1, 0);
    for (int y = 0; y < h; y++) {
        start[(size_t)y] = runs.size();
        const uint8_t *o = &out[(size_t)y * (size_t)w];
        for (int x = 0; x < w;) {
            if (!o[x]) { x++; continue; }
            const int b = x;
            while (x < w && o[x]) x++;
            runs.push_back({y, b, x});
        }
    }
    start[(size_t)h] = runs.size();
    std::vector<size_t> parent(runs.size());
    std::iota(parent.begin(), parent.end(), (size_t)0);
    auto find = [&](size_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (int y = 1; y < h; y++) {
        size_t a = start[(size_t)y - 1], b = start[(size_t)y];
        const size_t ae = start[(size_t)y], be = start[(size_t)y + 1];
        while (a < ae && b < be) {
            if (runs[a].x1 <= runs[b].x0) { a++; continue; }
            if (runs[b].x1 <= runs[a].x0) { b++; continue; }
            const size_t ra = find(a), rb = find(b);
            if (ra != rb) parent[std::max(ra, rb)] = std::min(ra, rb);
            if (runs[a].x1 < runs[b].x1) a++;
            else b++;
        }
    }
    std::vector<int64_t> area(runs.size(), 0);
    for (size_t i = 0; i < runs.size(); i++) area[find(i)] += runs[i].x1 - runs[i].x0;
    size_t n = 0;
    for (size_t i = 0; i < runs.size(); i++) {
        uint8_t *o = &out[(size_t)runs[i].y * (size_t)w];
        if (area[find(i)] < DISTORT_MIN_AREA) std::fill(o + runs[i].x0, o + runs[i].x1, (uint8_t)0);
        else n += (size_t)(runs[i].x1 - runs[i].x0);
    }
    return n;
}

int distort_tool(const std::string &region_dir, const std::string &out_dir)
{
    Json rj;
    std::string err;
    if (!read_json(join_path(region_dir, "region.json"), rj, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    const std::string name = rj.str("name", "region");
    const int w = (int)rj.i64("width"), h = (int)rj.i64("height");
    std::vector<uint8_t> level, sug;
    DistortStats st;
    if (!distort_levels(region_dir, w, h, level, st, err)) {
        std::fprintf(stderr, "%s: %s\n", name.c_str(), err.c_str());
        return 1;
    }
    const std::string stamp = distort_stamp(region_dir, err);
    if (stamp.empty() || !distort_cache_save(out_dir, name, stamp, w, h, level, st, err)) {
        std::fprintf(stderr, "%s: %s\n", name.c_str(), err.c_str());
        return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = distort_suggest(level.data(), w, h, 1.0f, sug);
    const double s_sug = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (uint8_t &v : sug) v = v ? 255 : 0;
    if (!png_write_gray8(join_path(out_dir, name + "_distortion_suggest.png"), sug.data(), w, h, err)) {
        std::fprintf(stderr, "%s: %s\n", name.c_str(), err.c_str());
        return 1;
    }
    std::printf("%s: %zu px with a cell, %zu distorted, %zu suggested; %d fragments, %d parts, %d blocks (%d with reflected "
                "pieces); levels %.1f s, suggestion %.1f s\n",
                name.c_str(), st.px, st.distorted, n, st.fragments, st.parts, st.blocks, st.reflected_px_parts, st.seconds, s_sug);
    return 0;
}

/* ---- selftest ------------------------------------------------------------------------------------------------- */

namespace {

bool write_float_tiff(const std::string &path, const std::vector<float> &a, int w, int h, int rps, bool deflate)
{
    TIFF *t = tiff_open(path, "w");
    if (!t) return false;
    TIFFSetField(t, TIFFTAG_IMAGEWIDTH, (uint32_t)w);
    TIFFSetField(t, TIFFTAG_IMAGELENGTH, (uint32_t)h);
    TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, 32);
    TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
    TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, (uint32_t)rps);
    TIFFSetField(t, TIFFTAG_COMPRESSION, deflate ? COMPRESSION_ADOBE_DEFLATE : COMPRESSION_NONE);
    bool ok = true;
    for (int s = 0; s * rps < h && ok; s++) {
        const int r0 = s * rps, r1 = std::min(h, r0 + rps);
        ok = TIFFWriteEncodedStrip(t, (uint32_t)s, (void *)&a[(size_t)r0 * (size_t)w], (tmsize_t)((size_t)(r1 - r0) * (size_t)w * 4)) >= 0;
    }
    TIFFClose(t);
    return ok;
}

/* the opening, the window density and the components the slow way */
std::vector<uint8_t> suggest_ref(const std::vector<uint8_t> &L, int w, int h, float sens)
{
    const int thr = (int)std::ceil(64.0 / std::max(0.05, (double)sens)), R = DISTORT_WINDOW / 2, k = DISTORT_OPEN / 2;
    std::vector<uint8_t> f((size_t)w * h, 0), e((size_t)w * h, 0), o((size_t)w * h, 0);
    for (size_t i = 0; i < f.size(); i++) f[i] = L[i] != DISTORT_NONE && L[i] >= thr;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            bool all = true;
            for (int dy = -k; dy <= k && all; dy++)
                for (int dx = -k; dx <= k && all; dx++) {
                    const int yy = y + dy, xx = x + dx;
                    all = yy >= 0 && yy < h && xx >= 0 && xx < w && f[(size_t)yy * w + xx];
                }
            e[(size_t)y * w + x] = all;
        }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            bool any = false;
            for (int dy = -k; dy <= k && !any; dy++)
                for (int dx = -k; dx <= k && !any; dx++) {
                    const int yy = y + dy, xx = x + dx;
                    any = yy >= 0 && yy < h && xx >= 0 && xx < w && e[(size_t)yy * w + xx];
                }
            o[(size_t)y * w + x] = any;
        }
    std::vector<uint8_t> s((size_t)w * h, 0);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            if (L[(size_t)y * w + x] == DISTORT_NONE) continue;
            long fd = 0, v = 0;
            for (int yy = std::max(0, y - R); yy <= std::min(h - 1, y + R); yy++)
                for (int xx = std::max(0, x - R); xx <= std::min(w - 1, x + R); xx++) {
                    if (L[(size_t)yy * w + xx] == DISTORT_NONE) continue;
                    v++;
                    fd += o[(size_t)yy * w + xx];
                }
            s[(size_t)y * w + x] = (double)fd > (double)DISTORT_DENSITY * (double)v ? 1 : 0;
        }
    std::vector<int> comp((size_t)w * h, -1);
    std::vector<size_t> stack;
    for (size_t i = 0; i < s.size(); i++) {
        if (!s[i] || comp[i] >= 0) continue;
        std::vector<size_t> members;
        stack.assign(1, i);
        comp[i] = 1;
        while (!stack.empty()) {
            const size_t k = stack.back();
            stack.pop_back();
            members.push_back(k);
            const int y = (int)(k / (size_t)w), x = (int)(k % (size_t)w);
            const int ny[4] = {y - 1, y + 1, y, y}, nx[4] = {x, x, x - 1, x + 1};
            for (int d = 0; d < 4; d++) {
                if (ny[d] < 0 || ny[d] >= h || nx[d] < 0 || nx[d] >= w) continue;
                const size_t q = (size_t)ny[d] * w + nx[d];
                if (s[q] && comp[q] < 0) {
                    comp[q] = 1;
                    stack.push_back(q);
                }
            }
        }
        if ((int)members.size() < DISTORT_MIN_AREA)
            for (size_t k : members) s[k] = 0;
    }
    return s;
}

}  // namespace

int distort_selftest(const std::string &scratch)
{
    int fails = 0;
    auto check = [&](bool ok, const std::string &what) {
        if (!ok) {
            fails++;
            std::fprintf(stderr, "  ann_distort selftest FAIL: %s\n", what.c_str());
        }
    };
    /* one cell by hand: a doubled edge (stretch 1: level 128), a unit square (0), a 60-degree cell (|cos| 0.5: 91) */
    {
        const float a[3] = {0, 0, 0}, b2[3] = {2, 0, 0}, c[3] = {0, 0, 1}, d2[3] = {2, 0, 1};
        check(distort_cell_level(a, b2, c, d2) == 128, "a doubled edge is level 128");
        const float b1[3] = {1, 0, 0}, d1[3] = {1, 0, 1};
        check(distort_cell_level(a, b1, c, d1) == 0, "a unit square is level 0");
        const float s0[3] = {0.5f, 0, 0.8660254f}, s1[3] = {1.5f, 0, 0.8660254f};
        check(distort_cell_level(a, b1, s0, s1) == 91, "a 60-degree cell is level 91");
    }
    /* a 40 x 120 sheet in two blocks (columns [0, 60), [60, 120)); pieces [2, 50) and [64, 112), the second reflected in
     * its block; an off-centre bump in each piece; four fragments: two side by side, one over the first (a later
     * fragment owns its rect), one across the blocks. Its levels must be the sheet's own cells, read both ways. */
    const int SH = 40, SW = 120, NH = SH + 1, NW = SW + 1;
    std::vector<float> G[3];
    for (auto &g : G) g.assign((size_t)NH * NW, -1.0f);
    for (int r = 0; r < NH; r++)
        for (int c = 0; c < NW; c++) {
            const bool p1 = c >= 2 && c <= 50, p2 = c >= 64 && c <= 112;
            if (!p1 && !p2) continue;
            const double cx = p1 ? 14.0 : 76.0, d2 = (r - 20.0) * (r - 20.0) + (c - cx) * (c - cx);
            const double bump = 6.0 * std::exp(-d2 / 30.0);
            G[0][(size_t)r * NW + c] = (float)(1000.0 + c + bump);
            G[1][(size_t)r * NW + c] = (float)(500.0 + 0.7 * bump * (r - 20.0) / 6.0);
            G[2][(size_t)r * NW + c] = (float)(2000.0 + r);
        }
    auto ref = [&](int64_t t, int64_t s) -> uint8_t {
        if (t < 0 || s < 0 || t + 1 >= NH || s + 1 >= NW) return DISTORT_NONE;
        float p[4][3];
        const size_t idx[4] = {(size_t)t * NW + (size_t)s, (size_t)t * NW + (size_t)s + 1, (size_t)(t + 1) * NW + (size_t)s,
                               (size_t)(t + 1) * NW + (size_t)s + 1};
        for (int q = 0; q < 4; q++)
            for (int k = 0; k < 3; k++) {
                p[q][k] = G[k][idx[q]];
                if (!(p[q][k] > 0)) return DISTORT_NONE;
            }
        return distort_cell_level(p[0], p[1], p[2], p[3]);
    };
    const int RW = 120, RH = 60;
    const int frag[4][8] = {{0, 0, 60, 40, 0, 0, 60, 40}, {60, 0, 120, 40, 60, 0, 120, 40}, {30, 10, 50, 30, 80, 10, 100, 30},
                            {0, 40, 40, 60, 40, 5, 80, 25}};
    std::vector<uint8_t> want((size_t)RW * RH, DISTORT_NONE);
    for (const auto &f : frag)
        for (int y = f[1]; y < f[3]; y++)
            for (int x = f[0]; x < f[2]; x++) want[(size_t)y * RW + x] = ref(f[5] + (y - f[1]), f[4] + (x - f[0]));
    /* block B's tifxyz: node n of its reflected piece's columns [3, 52] is the sheet's block-local node 55 - n */
    auto block_nodes = [&](int col0, bool reflect, int k) {
        std::vector<float> o((size_t)NH * 61);
        for (int r = 0; r < NH; r++)
            for (int n = 0; n < 61; n++) {
                const int src = reflect && n >= 3 && n <= 52 ? 55 - n : n;
                o[(size_t)r * 61 + n] = G[k][(size_t)r * NW + (size_t)(col0 + src)];
            }
        return o;
    };
    const char *const kXyz[3] = {"x.tif", "y.tif", "z.tif"};
    auto json_path = [](const std::string &p) { return orch::json_escape(p); };
    for (int pass = 0; pass < 2; pass++) {
        const bool deflate = pass == 1;
        const std::string root = join_path(scratch, deflate ? "distort_deflate" : "distort_raw");
        const std::string segA = join_path(root, "segA"), segB = join_path(root, "segB"), pack = join_path(root, "pack");
        make_dirs(segA);
        make_dirs(segB);
        make_dirs(pack);
        bool ok = true;
        for (int k = 0; k < 3; k++) {
            ok = ok && write_float_tiff(join_path(segA, kXyz[k]), block_nodes(0, false, k), 61, NH, deflate ? 5 : 7, deflate);
            ok = ok && write_float_tiff(join_path(segB, kXyz[k]), block_nodes(60, true, k), 61, NH, deflate ? 5 : 7, deflate);
        }
        check(ok, "the synthetic tifxyz were written");
        const std::string fields = "\"piece_fields\": [\"col0\", \"col1\", \"row0\", \"row1\", \"px_team\", \"px_mirror\", \"reflected\"]";
        write_atomic(join_path(root, "ledA.json"), "{\"segment\": \"" + json_path(segA) + "\", \"window\": {\"col0\": 0, \"col1\": 60}, " +
                                                       fields + ", \"pieces\": [[2, 50, 0, 40, 1, 0, 0]]}");
        write_atomic(join_path(root, "ledB.json"), "{\"segment\": \"" + json_path(segB) + "\", \"window\": {\"col0\": 60, \"col1\": 120}, " +
                                                       fields + ", \"pieces\": [[4, 52, 0, 40, 0, 1, 1]]}");
        write_atomic(join_path(root, "report.json"), "{\"blocks\": [{\"k\": 0, \"col0\": 0, \"col1\": 60, \"ledger\": \"" +
                                                         json_path(join_path(root, "ledA.json")) + "\"}, {\"k\": 1, \"col0\": 60, \"col1\": 120, "
                                                         "\"ledger\": \"" + json_path(join_path(root, "ledB.json")) + "\"}]}");
        std::string frs;
        for (const auto &f : frag) {
            char b[160];
            std::snprintf(b, sizeof b, "%s{\"crop\": [%d, %d, %d, %d], \"source\": [%d, %d, %d, %d]}", frs.empty() ? "" : ", ", f[0], f[1], f[2],
                          f[3], f[4], f[5], f[6], f[7]);
            frs += b;
        }
        write_atomic(join_path(pack, "region.json"), "{\"name\": \"T\", \"width\": 120, \"height\": 60, \"layers_report\": \"" +
                                                         json_path(join_path(root, "report.json")) + "\", \"fragments\": [" + frs + "]}");
        std::vector<uint8_t> got;
        DistortStats st;
        std::string err;
        const bool lok = distort_levels(pack, RW, RH, got, st, err);
        check(lok, std::string(deflate ? "deflate" : "raw") + " levels: " + err);
        if (!lok) continue;
        size_t bad = 0, first = (size_t)-1;
        for (size_t i = 0; i < want.size(); i++)
            if (got[i] != want[i]) {
                bad++;
                if (first == (size_t)-1) first = i;
            }
        check(bad == 0, std::string(deflate ? "deflate" : "raw") + ": " + std::to_string(bad) + " px differ from the sheet's cells (first at x " +
                            std::to_string(first == (size_t)-1 ? -1 : (long long)(first % RW)) + ", y " +
                            std::to_string(first == (size_t)-1 ? -1 : (long long)(first / RW)) + ")");
        check(st.fragments == 4 && st.parts == 5 && st.blocks == 2 && st.reflected_px_parts >= 2,
              "stats: fragments " + std::to_string(st.fragments) + ", parts " + std::to_string(st.parts) + ", reflected parts " +
                  std::to_string(st.reflected_px_parts));
        /* the bump sits left of each piece's centre: a mirroring error would move piece 2's to column ~100 */
        check(got[(size_t)20 * RW + 76] == want[(size_t)20 * RW + 76] && want[(size_t)20 * RW + 76] != got[(size_t)20 * RW + 100],
              "piece 2's bump stays on its own side");
        if (!deflate) {
            /* the cache: saved and read back; a rebuilt pack (other fragments) no longer matches its stamp */
            const std::string stamp = distort_stamp(pack, err), cdir = join_path(root, "cache");
            std::vector<uint8_t> back;
            check(!stamp.empty() && distort_cache_save(cdir, "T", stamp, RW, RH, got, st, err) &&
                      distort_cache_load(cdir, "T", stamp, RW, RH, back, err) && back == got,
                  "the cache reads back what it saved (" + err + ")");
            std::string rj, rj0;
            read_file(join_path(pack, "region.json"), rj);
            rj0 = rj;
            const size_t at = rj.find("[80, 10, 100, 30]");
            if (at != std::string::npos) rj.replace(at, 17, "[81, 10, 101, 30]");
            write_atomic(join_path(pack, "region.json"), rj);
            const std::string stamp2 = distort_stamp(pack, err);
            check(at != std::string::npos && !stamp2.empty() && stamp2 != stamp && !distort_cache_load(cdir, "T", stamp2, RW, RH, back, err),
                  "a rebuilt pack does not read the old cache");
            write_atomic(join_path(pack, "region.json"), rj0);   /* the pack as it was, for the tests below */
            /* a valid.png leaves its zeros out (and makes another stamp) */
            {
                std::vector<uint8_t> vpx((size_t)RW * RH, 255);
                for (int y = 0; y < 20; y++)
                    for (int x = 0; x < 40; x++) vpx[(size_t)y * RW + x] = 0;
                std::string e2;
                const std::string before = distort_stamp(pack, e2);
                png_write_gray8(join_path(pack, "valid.png"), vpx.data(), RW, RH, e2);
                std::vector<uint8_t> gv;
                DistortStats sv;
                const bool okv = distort_levels(pack, RW, RH, gv, sv, e2);
                size_t dv = okv ? 0 : 1, gone = 0;
                for (size_t i = 0; okv && i < gv.size(); i++) {
                    const uint8_t w8 = vpx[i] ? want[i] : DISTORT_NONE;
                    dv += gv[i] != w8 ? 1 : 0;
                    gone += !vpx[i] && want[i] != DISTORT_NONE ? 1 : 0;
                }
                check(okv && dv == 0 && sv.off_valid == gone && gone > 0 && distort_stamp(pack, e2) != before,
                      "valid.png's zeros are left out (" + std::to_string(dv) + " px differ, " + std::to_string(sv.off_valid) + " off)");
                remove_file(join_path(pack, "valid.png"));
            }
            /* one ledger without a window (the whole sheet), and a bare segment: the first fragment alone */
            write_atomic(join_path(root, "report1.json"), "{\"ledger\": \"" + json_path(join_path(root, "ledA1.json")) + "\"}");
            write_atomic(join_path(root, "ledA1.json"), "{\"segment\": \"" + json_path(segA) + "\"}");
            write_atomic(join_path(root, "report2.json"), "{\"ledger\": null, \"segment\": \"" + json_path(segA) + "\"}");
            for (const char *rep : {"report1.json", "report2.json"}) {
                const std::string p1 = join_path(root, std::string("pack_") + rep);
                make_dirs(p1);
                write_atomic(join_path(p1, "region.json"), "{\"name\": \"T1\", \"width\": 60, \"height\": 40, \"layers_report\": \"" +
                                                               json_path(join_path(root, rep)) +
                                                               "\", \"fragments\": [{\"crop\": [0, 0, 60, 40], \"source\": [0, 0, 60, 40]}]}");
                std::vector<uint8_t> g1;
                const bool ok1 = distort_levels(p1, 60, 40, g1, st, err);
                size_t d1 = ok1 ? 0 : 1;
                for (int y = 0; ok1 && y < 40; y++)
                    for (int x = 0; x < 60; x++) d1 += g1[(size_t)y * 60 + x] != ref(y, x) ? 1 : 0;
                check(ok1 && d1 == 0, std::string(rep) + ": one ledger / a bare segment (" + err + ")");
            }
            /* no layers report: refused with a reason */
            const std::string p0 = join_path(root, "pack_none");
            make_dirs(p0);
            write_atomic(join_path(p0, "region.json"), "{\"name\": \"T0\", \"width\": 10, \"height\": 10, \"fragments\": []}");
            err.clear();
            check(!distort_levels(p0, 10, 10, got, st, err) && !err.empty(), "a pack without a layers report is refused");
        }
    }
    /* the suggestion == the slow window and components: a dense block (kept), a lone cell (no density), a dense island
     * (49 of its 225 cells distorted: 22% everywhere on it, but 225 px is under the minimum area), cells without
     * geometry (never), a mild block (only at sensitivity 2) */
    {
        const int W = 220, H = 200;
        std::vector<uint8_t> L((size_t)W * H, 0);
        for (int x = 0; x < W; x++)
            for (int y = 0; y < 5; y++) L[(size_t)y * W + x] = DISTORT_NONE;
        auto fill = [&](int y0, int y1, int x0, int x1, uint8_t v) {
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) L[(size_t)y * W + x] = v;
        };
        fill(20, 80, 20, 80, 100);        /* dense */
        fill(150, 151, 30, 31, 200);      /* lone */
        fill(120, 160, 90, 130, DISTORT_NONE);
        fill(132, 147, 102, 117, 0);      /* the island ... */
        fill(136, 143, 106, 113, 100);    /* ... and its dense core */
        fill(20, 80, 140, 200, 40);       /* mild */
        fill(40, 44, 40, 44, DISTORT_NONE);
        for (int q = 0; q < 6; q++) {     /* seams: 3 px lines every 12 px (44% of the window), thinner than the opening */
            fill(100, 190, 150 + 12 * q, 153 + 12 * q, 120);
            fill(100 + 15 * q, 103 + 15 * q, 150, 215, 120);
        }
        for (float sens : {1.0f, 2.0f}) {
            std::vector<uint8_t> out;
            const size_t n = distort_suggest(L.data(), W, H, sens, out);
            const std::vector<uint8_t> r = suggest_ref(L, W, H, sens);
            size_t nr = 0;
            for (uint8_t v : r) nr += v;
            check(out == r && n == nr, "the suggestion at sensitivity " + std::to_string(sens) + " is the slow one's (" + std::to_string(n) +
                                           " vs " + std::to_string(nr) + " px)");
            check(out[(size_t)50 * W + 50], "the dense block is suggested");
            check(!out[(size_t)150 * W + 30], "a lone distorted cell is not");
            check(!out[(size_t)139 * W + 109] && !out[(size_t)133 * W + 103], "the dense island is under the minimum area");
            check(!out[(size_t)41 * W + 41] && !out[(size_t)2 * W + 50], "pixels without a cell never are");
            bool seam = false;
            for (int y = 100; y < 190; y++)
                for (int x = 150; x < 215; x++) seam = seam || out[(size_t)y * W + x];
            check(!seam, "a lattice of thin seams is not suggested");
            check((out[(size_t)50 * W + 170] != 0) == (sens > 1.5f), "the mild block only at sensitivity 2");
        }
        std::vector<uint8_t> none;
        check(distort_suggest(L.data(), 0, 0, 1.0f, none) == 0 && none.empty(), "an empty raster suggests nothing");
    }
    std::fprintf(stderr, "  ann_distort selftest: %s\n", fails ? "FAILED" : "ok");
    return fails;
}

}  // namespace ann
