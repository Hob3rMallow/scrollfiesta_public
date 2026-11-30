/* annotator_pack_test.inc -- AnnPack_selftest (included by annotator_pack.c).
 *
 * A small sheet volume (D 21, 8 x 8 chunks, two chunks absent), a mask as a tiled page, a strip page and a block
 * manifest (one short block) with a close-up window appended past the columns, a CT page; regions in stack mode
 * (identity, overlapping crops read fragment by fragment, a CT page view) and window mode (turned fragments, a
 * 'bake' view that reads no volume).  Every output is checked against a reference computed pixel by pixel from the
 * definitions (fragment_turn, to_crop, read_rect, write_ct_view), not from the implementation's rect logic; the PNG
 * is decoded by a small independent decoder (all five filters) and the TIFFs through libtiff. */

#define APT_D 21
#define APT_C 8
#define APT_H 24
#define APT_W 48

static int apt_vol(int d, long y, long x)
{
    return (int)((d * 7 + y * 3 + x * 5) % 251 + 1);
}

static int apt_chunk_absent(long cy, long cx)
{
    return (cy == 1 && cx == 2) || (cy == 2 && cx == 5);
}

static int apt_vol_at(int d, long y, long x)                /* read_rect's view: 0 outside / in an absent chunk */
{
    if (y < 0 || x < 0 || y >= APT_H || x >= APT_W || apt_chunk_absent(y / APT_C, x / APT_C)) return 0;
    return apt_vol(d, y, x);
}

static int apt_mask(long y, long x)
{
    return (x * 7 + y * 13) % 5 != 0;
}

static int apt_page(long y, long x)
{
    return (int)((x * 11 + y * 17) % 256);
}

/* the block-mask raster: block 0 = columns [0, 20) rows 24, block 1 = [20, 48) rows 16 (short); window at col0 48,
 * 10 x 8, values 200 where (x + y) % 3 */
static int apt_blockmask(long y, long x)
{
    if (x >= 48 && x < 56 && y < 10) return (x + y) % 3 ? 200 : 0;
    if (y >= APT_H || x >= APT_W) return 0;
    if (x >= 20 && y >= 16) return 0;
    return apt_mask(y, x);
}

typedef struct {
    long c0, r0, c1, r1, s0, t0, s1, t1;
    int rot, flip;
} AptFrag;

/* fragment_turn.crop_to_source_local */
static void apt_source_local(long x, long y, long h, long w, int rot, int flip, long *u, long *v)
{
    if (rot == 0) { *u = x; *v = y; }
    else if (rot == 90) { *u = y; *v = h - 1 - x; }
    else if (rot == 180) { *u = w - 1 - x; *v = h - 1 - y; }
    else { *u = w - 1 - y; *v = x; }
    if (flip) *u = w - 1 - *u;
}

/* to_crop's value at crop pixel (x, y): the last fragment that writes it; raster(v, u) over (sh, sw) */
static int apt_crop_value(const AptFrag *f, size_t nf, long x, long y, long sh, long sw, int (*raster)(long, long),
                          int *written)
{
    int val = 0;
    *written = 0;
    for (size_t i = 0; i < nf; i++) {
        const AptFrag *g = &f[i];
        long u = 0, v = 0;
        const long a1 = g->s1 < sw ? g->s1 : sw, b1 = g->t1 < sh ? g->t1 : sh;
        if (x < g->c0 || x >= g->c1 || y < g->r0 || y >= g->r1 || !(g->s0 < a1 && g->t0 < b1)) continue;
        apt_source_local(x - g->c0, y - g->r0, g->t1 - g->t0, g->s1 - g->s0, g->rot, g->flip, &u, &v);
        u += g->s0;
        v += g->t0;
        if (g->rot == 0 && !g->flip) {                     /* identity: only the clipped part is written */
            if (u >= a1 || v >= b1) continue;
            val = raster(v, u);
        } else {
            val = (u < sw && v < sh) ? raster(v, u) : 0;    /* the whole block, zeros past the raster */
        }
        *written = 1;
    }
    return val;
}

/* the stack's value at (d, y, x) of a region: the last fragment covering the pixel (one pass: only one) */
static int apt_stack_value(const AptFrag *f, size_t nf, int d, long x, long y)
{
    int val = 0;
    for (size_t i = 0; i < nf; i++) {
        const AptFrag *g = &f[i];
        long u = 0, v = 0;
        if (x < g->c0 || x >= g->c1 || y < g->r0 || y >= g->r1) continue;
        apt_source_local(x - g->c0, y - g->r0, g->t1 - g->t0, g->s1 - g->s0, g->rot, g->flip, &u, &v);
        val = apt_vol_at(d, v + g->t0, u + g->s0);
    }
    return val;
}

static int apt_write_raster(const char *path, size_t h, size_t w, int (*f)(long, long), long col0, size_t tile)
{
    uint8_t *img = (uint8_t *)malloc(h * w);
    int rc = -1;
    if (!img) return -1;
    for (size_t y = 0; y < h; y++)
        for (size_t x = 0; x < w; x++) img[y * w + x] = (uint8_t)f((long)y, (long)x + col0);
    rc = AnnPack_write_tiff(path, img, w, h, tile, 0, COMPRESSION_ADOBE_DEFLATE, "{\"shape\": [0, 0]}");
    free(img);
    return rc;
}

static int apt_write_volume(const char *dir)
{
    char path[1200];
    uint8_t chunk[APT_D * APT_C * APT_C];
    FILE *f = NULL;
    snprintf(path, sizeof path, "%s/.zarray", dir);
    if (ves_ensure_parent_dir(path)) return -1;
    f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "{\"zarr_format\": 2, \"shape\": [%d, %d, %d], \"chunks\": [%d, %d, %d], \"dtype\": \"|u1\", "
               "\"compressor\": null, \"fill_value\": 0, \"order\": \"C\", \"filters\": null, "
               "\"dimension_separator\": \".\"}\n", APT_D, APT_H, APT_W, APT_D, APT_C, APT_C);
    fclose(f);
    for (long cy = 0; cy * APT_C < APT_H; cy++)
        for (long cx = 0; cx * APT_C < APT_W; cx++) {
            if (apt_chunk_absent(cy, cx)) continue;
            for (int d = 0; d < APT_D; d++)
                for (long y = 0; y < APT_C; y++)
                    for (long x = 0; x < APT_C; x++)
                        chunk[((size_t)d * APT_C + (size_t)y) * APT_C + (size_t)x] =
                            (uint8_t)apt_vol(d, cy * APT_C + y, cx * APT_C + x);
            snprintf(path, sizeof path, "%s/0.%ld.%ld", dir, cy, cx);
            f = fopen(path, "wb");
            if (!f) return -1;
            fwrite(chunk, 1, sizeof chunk, f);
            fclose(f);
        }
    return 0;
}

/* A gray8 PNG decoded whole (all five filters); NULL when it is not one. */
static uint8_t *apt_png_decode(const char *path, size_t *w_out, size_t *h_out)
{
    FILE *f = fopen(path, "rb");
    uint8_t *file = NULL, *idat = NULL, *raw = NULL, *img = NULL;
    size_t n = 0, ni = 0, w = 0, h = 0;
    long size = 0;
    z_stream z;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    size = ftell(f);
    fseek(f, 0, SEEK_SET);
    file = (uint8_t *)malloc((size_t)size + 1);
    idat = (uint8_t *)malloc((size_t)size + 1);
    if (!file || !idat || fread(file, 1, (size_t)size, f) != (size_t)size) goto bad;
    fclose(f);
    f = NULL;
    if (size < 8 || memcmp(file, "\x89PNG\r\n\x1a\n", 8)) goto bad;
    for (size_t at = 8; at + 12 <= (size_t)size;) {
        const size_t len = ((size_t)file[at] << 24) | ((size_t)file[at + 1] << 16) | ((size_t)file[at + 2] << 8) |
                           file[at + 3];
        const uint8_t *type = file + at + 4, *data = file + at + 8;
        uLong crc = crc32(crc32(0L, type, 4), data, (uInt)len);
        const uint32_t want = ((uint32_t)data[len] << 24) | ((uint32_t)data[len + 1] << 16) |
                              ((uint32_t)data[len + 2] << 8) | data[len + 3];
        if (at + 12 + len > (size_t)size || (uint32_t)crc != want) goto bad;
        if (!memcmp(type, "IHDR", 4)) {
            w = ((size_t)data[0] << 24) | ((size_t)data[1] << 16) | ((size_t)data[2] << 8) | data[3];
            h = ((size_t)data[4] << 24) | ((size_t)data[5] << 16) | ((size_t)data[6] << 8) | data[7];
            if (data[8] != 8 || data[9] != 0 || data[12] != 0) goto bad;
        } else if (!memcmp(type, "IDAT", 4)) {
            memcpy(idat + ni, data, len);
            ni += len;
        }
        at += 12 + len;
    }
    n = (w + 1) * h;
    raw = (uint8_t *)malloc(n + 1);
    img = (uint8_t *)malloc(w * h + 1);
    if (!w || !h || !raw || !img) goto bad;
    memset(&z, 0, sizeof z);
    if (inflateInit(&z) != Z_OK) goto bad;
    z.next_in = idat;
    z.avail_in = (uInt)ni;
    z.next_out = raw;
    z.avail_out = (uInt)n;
    if (inflate(&z, Z_FINISH) != Z_STREAM_END || z.total_out != n) { inflateEnd(&z); goto bad; }
    inflateEnd(&z);
    for (size_t y = 0; y < h; y++) {
        const uint8_t ft = raw[y * (w + 1)], *s = raw + y * (w + 1) + 1;
        uint8_t *o = img + y * w;
        const uint8_t *p = y ? img + (y - 1) * w : NULL;
        for (size_t x = 0; x < w; x++) {
            const int a = x ? o[x - 1] : 0, b = p ? p[x] : 0, c = (x && p) ? p[x - 1] : 0;
            int pr = 0;
            if (ft == 0) pr = 0;
            else if (ft == 1) pr = a;
            else if (ft == 2) pr = b;
            else if (ft == 3) pr = (a + b) / 2;
            else if (ft == 4) {
                const int pp = a + b - c, pa = abs(pp - a), pb = abs(pp - b), pc = abs(pp - c);
                pr = (pa <= pb && pa <= pc) ? a : pb <= pc ? b : c;
            } else goto bad;
            o[x] = (uint8_t)(s[x] + pr);
        }
    }
    free(file);
    free(idat);
    free(raw);
    *w_out = w;
    *h_out = h;
    return img;
bad:
    if (f) fclose(f);
    free(file);
    free(idat);
    free(raw);
    free(img);
    return NULL;
}

/* A whole uint8 page through libtiff and its description. */
static uint8_t *apt_tiff_decode(const char *path, size_t *w, size_t *h, char *desc, size_t desc_cap, int *bigtiff,
                                int *tiled)
{
    ApTiff t;
    uint8_t *img = NULL;
    char *d = NULL;
    if (ap_tiff_open(&t, path, 1 << 20)) return NULL;
    *w = t.W;
    *h = t.H;
    *bigtiff = TIFFIsBigEndian(t.tif) ? -1 : (int)TIFFIsBigTIFF(t.tif);
    *tiled = t.tiled;
    desc[0] = 0;
    if (TIFFGetField(t.tif, TIFFTAG_IMAGEDESCRIPTION, &d) && d) snprintf(desc, desc_cap, "%s", d);
    img = (uint8_t *)malloc((size_t)t.W * t.H);
    if (img && ap_tiff_rect(&t, 0, t.H, 0, t.W, img, t.W)) { free(img); img = NULL; }
    ap_tiff_close(&t);
    return img;
}

static int apt_file_sha(const char *path, char hex[65])
{
    FILE *f = fopen(path, "rb");
    uint8_t buf[65536];
    size_t n = 0;
    VesSha256 s;
    if (!f) return -1;
    VesSha256_init(&s);
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) VesSha256_update(&s, buf, n);
    fclose(f);
    VesSha256_hex(&s, hex);
    return 0;
}

typedef struct {
    const char *name, *mode, *ct_view, *mask;               /* mask: "tiled" | "strips" | "blocks" */
    size_t w, h;
    int disjoint;
    AptFrag frs[6];
    size_t nf;
} AptRegion;

static void apt_frag_json(FILE *f, const AptFrag *g, int last)
{
    fprintf(f, "[%ld, %ld, %ld, %ld, %ld, %ld, %ld, %ld, %d, %s]%s", g->c0, g->r0, g->c1, g->r1, g->s0, g->t0, g->s1,
            g->t1, g->rot, g->flip ? "true" : "false", last ? "" : ", ");
}

static int apt_write_job(const char *path, const char *dir, const AptRegion *regs, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "{\"schema\": \"annotator-pack-job-v1\", \"pass_threads\": 3, \"regions\": [");
    for (size_t i = 0; i < n; i++) {
        const AptRegion *r = &regs[i];
        fprintf(f, "%s{\"name\": \"%s\", \"dir\": \"%s/%s\", \"w\": %zu, \"h\": %zu, \"volume\": \"%s/vol/0\", "
                   "\"mode\": \"%s\", \"ct_view\": \"%s\", \"disjoint\": %s, ", i ? ", " : "", r->name, dir, r->name,
                r->w, r->h, dir, r->mode, r->ct_view, r->disjoint ? "true" : "false");
        if (!strcmp(r->mask, "blocks"))
            fprintf(f, "\"mask\": {\"blocks\": {\"shape\": [%d, %d], \"blocks\": [[20, 16, 28, \"%s/mb1.tif\"], "
                       "[0, 24, 20, \"%s/mb0.tif\"]]}, \"appended\": [[48, \"%s/mwin.tif\"]]}, ",
                    APT_H, APT_W, dir, dir, dir);
        else fprintf(f, "\"mask\": {\"tiff\": \"%s/mask_%s.tif\"}, ", dir, r->mask);
        if (strcmp(r->ct_view, "stack")) fprintf(f, "\"ct_page\": {\"tiff\": \"%s/ctpage.tif\"}, ", dir);
        else fprintf(f, "\"ct_page\": null, ");
        fprintf(f, "\"fragments\": [");
        for (size_t k = 0; k < r->nf; k++) apt_frag_json(f, &r->frs[k], k + 1 == r->nf);
        fprintf(f, "]}");
    }
    fprintf(f, "]}\n");
    return fclose(f);
}

/* Every file of one region against the reference. */
static int apt_check_region(const char *dir, const AptRegion *r, const char *out_text)
{
    char path[1300], desc[1024], sha_file[65], want_desc[512], key[128];
    const size_t w = r->w, h = r->h, hw = w * h;
    uint8_t *valid = (uint8_t *)calloc(hw, 1), *png = NULL, *vt = NULL, *ct = NULL, *npy = NULL;
    size_t pw = 0, ph = 0, tw = 0, th = 0, surface = 0;
    int fails = 0, big = 0, tiled = 0, written = 0;
    const int window = !strcmp(r->mode, "window"), page = strcmp(r->ct_view, "stack") != 0;
    const char *found = NULL;
    for (size_t y = 0; y < h; y++)
        for (size_t x = 0; x < w; x++) {
            const int m = !strcmp(r->mask, "blocks")
                ? apt_crop_value(r->frs, r->nf, (long)x, (long)y, APT_H, 56, apt_blockmask, &written)
                : apt_crop_value(r->frs, r->nf, (long)x, (long)y, APT_H, APT_W, apt_mask, &written);
            valid[y * w + x] = m > 0;
            surface += m > 0;
        }
    /* the reported surface and PNG digest */
    snprintf(key, sizeof key, "\"name\": \"%s\", \"surface_px\": %zu, \"valid_png_sha256\": \"", r->name, surface);
    found = strstr(out_text, key);
    snprintf(path, sizeof path, "%s/%s/valid.png", dir, r->name);
    if (!found || apt_file_sha(path, sha_file) || strncmp(found + strlen(key), sha_file, 64)) {
        fprintf(stderr, "  FAIL: annotator_pack %s: report (surface %zu) or PNG digest\n", r->name, surface);
        fails++;
    }
    png = apt_png_decode(path, &pw, &ph);
    if (!png || pw != w || ph != h) { fprintf(stderr, "  FAIL: annotator_pack %s: valid.png\n", r->name); fails++; }
    for (size_t i = 0; png && !fails && i < hw; i++)
        if (png[i] != (valid[i] ? 255 : 0)) { fprintf(stderr, "  FAIL: annotator_pack %s: valid.png px %zu\n", r->name, i); fails++; }
    snprintf(path, sizeof path, "%s/%s/valid.tif", dir, r->name);
    vt = apt_tiff_decode(path, &tw, &th, desc, sizeof desc, &big, &tiled);
    snprintf(want_desc, sizeof want_desc, "{\"shape\": [%zu, %zu], \"schema\": \"ink-validity-tiles-v1\", "
                                          "\"source_png_sha256\": \"%s\", \"axes\": \"YX\"}", h, w, sha_file);
    if (!vt || tw != w || th != h || big != 1 || !tiled || strcmp(desc, want_desc)) {
        fprintf(stderr, "  FAIL: annotator_pack %s: valid.tif (big %d tiled %d) %s\n", r->name, big, tiled, desc);
        fails++;
    }
    for (size_t i = 0; vt && !fails && i < hw; i++)
        if (vt[i] != valid[i]) { fprintf(stderr, "  FAIL: annotator_pack %s: valid.tif px %zu\n", r->name, i); fails++; }
    /* stack.npy: np.save's header and the stack */
    snprintf(path, sizeof path, "%s/%s/stack.npy", dir, r->name);
    if (window) {
        struct stat st;
        char part[1300];
        snprintf(part, sizeof part, "%s/%s/stack.part.npy", dir, r->name);
        if (stat(path, &st) == 0 || stat(part, &st) == 0) {
            fprintf(stderr, "  FAIL: annotator_pack %s: a window pack kept a stack\n", r->name);
            fails++;
        }
    } else {
        FILE *f = fopen(path, "rb");
        char want_head[160];
        int n = snprintf(want_head, sizeof want_head, "{'descr': '|u1', 'fortran_order': False, 'shape': (%d, %zu, %zu), }",
                         APT_D, h, w);
        npy = (uint8_t *)malloc(128 + (size_t)APT_D * hw + 1);
        if (!f || !npy || fread(npy, 1, 128 + (size_t)APT_D * hw + 1, f) != 128 + (size_t)APT_D * hw ||
            memcmp(npy, "\x93NUMPY\x01\x00\x76\x00", 10) || memcmp(npy + 10, want_head, (size_t)n) ||
            npy[127] != '\n' || npy[10 + n] != ' ' || npy[126] != ' ') {
            fprintf(stderr, "  FAIL: annotator_pack %s: stack.npy header or size\n", r->name);
            fails++;
        }
        if (f) fclose(f);
        for (int d = 0; !fails && d < APT_D; d++)
            for (size_t y = 0; !fails && y < h; y++)
                for (size_t x = 0; !fails && x < w; x++)
                    if (npy[128 + ((size_t)d * h + y) * w + x] != apt_stack_value(r->frs, r->nf, d, (long)x, (long)y)) {
                        fprintf(stderr, "  FAIL: annotator_pack %s: stack (%d, %zu, %zu) = %d, want %d\n", r->name, d,
                                y, x, npy[128 + ((size_t)d * h + y) * w + x],
                                apt_stack_value(r->frs, r->nf, d, (long)x, (long)y));
                        fails++;
                    }
    }
    /* sheet_ct.tif */
    snprintf(path, sizeof path, "%s/%s/sheet_ct.tif", dir, r->name);
    ct = apt_tiff_decode(path, &tw, &th, desc, sizeof desc, &big, &tiled);
    snprintf(want_desc, sizeof want_desc, "{\"shape\": [%zu, %zu]}", h, w);
    if (!ct || tw != w || th != h || big != 0 || tiled || strcmp(desc, want_desc)) {
        fprintf(stderr, "  FAIL: annotator_pack %s: sheet_ct.tif (big %d tiled %d) %s\n", r->name, big, tiled, desc);
        fails++;
    }
    for (size_t y = 0; ct && !fails && y < h; y++)
        for (size_t x = 0; !fails && x < w; x++) {
            int want = 0;
            if (page) {
                want = apt_crop_value(r->frs, r->nf, (long)x, (long)y, APT_H, APT_W, apt_page, &written);
            } else if (valid[y * w + x]) {
                for (int d = 6; d < 15; d++) {
                    const int v = apt_stack_value(r->frs, r->nf, d, (long)x, (long)y);
                    if (v > want) want = v;
                }
            }
            if (ct[y * w + x] != want) {
                fprintf(stderr, "  FAIL: annotator_pack %s: CT (%zu, %zu) = %d, want %d\n", r->name, y, x,
                        ct[y * w + x], want);
                fails++;
            }
        }
    free(valid);
    free(png);
    free(vt);
    free(ct);
    free(npy);
    return fails;
}

static int apt_run_job(const char *dir, const char *tag, const AptRegion *regs, size_t n, char **text)
{
    char job[1200], outp[1200];
    FILE *out = NULL;
    long size = 0;
    int rc = 0;
    snprintf(job, sizeof job, "%s/job_%s.json", dir, tag);
    snprintf(outp, sizeof outp, "%s/out_%s.json", dir, tag);
    for (size_t i = 0; i < n; i++) {                        /* the pack directories (build_region makes them) */
        char d[1300];
        snprintf(d, sizeof d, "%s/%s/x", dir, regs[i].name);
        ves_ensure_parent_dir(d);
    }
    if (apt_write_job(job, dir, regs, n)) return -1;
    out = fopen(outp, "wb");
    if (!out) return -1;
    rc = AnnPack_run(job, out);
    fclose(out);
    *text = NULL;
    if (rc == 0) {
        out = fopen(outp, "rb");
        if (!out) return -1;
        fseek(out, 0, SEEK_END);
        size = ftell(out);
        fseek(out, 0, SEEK_SET);
        *text = (char *)calloc((size_t)size + 1, 1);
        if (*text && fread(*text, 1, (size_t)size, out) != (size_t)size) rc = -1;
        fclose(out);
    }
    return rc;
}

int AnnPack_selftest(void)
{
    char dir[512], path[1200];
    char *text = NULL;
    int fails = 0;
    /* stack mode: identity (crossing an absent chunk), overlapping crops (fragment by fragment, the later one on
     * top), a CT page view; window mode: identity + rot 90 flip + rot 180 + a window past the volume's columns
     * (block-mask raster with its appended close-up window), and a 'bake' view with a rot 270 fragment */
    const AptRegion stack_regs[3] = {
        {"r_identity", "stack", "stack", "tiled", 26, 8, 1,
         {{0, 0, 10, 6, 3, 2, 13, 8, 0, 0}, {10, 0, 26, 8, 20, 10, 36, 18, 0, 0}}, 2},
        {"r_overlap", "stack", "stack", "strips", 15, 15, 0,
         {{0, 0, 10, 10, 0, 0, 10, 10, 0, 0}, {5, 5, 15, 15, 20, 8, 30, 18, 0, 0}}, 2},
        {"r_page", "stack", "page", "tiled", 12, 8, 1, {{0, 0, 12, 8, 10, 4, 22, 12, 0, 1}}, 1}};
    const AptRegion window_regs[2] = {
        {"w_turned", "window", "stack", "blocks", 21, 12, 1,
         {{0, 0, 8, 5, 40, 0, 48, 5, 0, 0}, {8, 0, 15, 12, 5, 12, 17, 19, 90, 1}, {15, 0, 21, 6, 30, 18, 36, 24, 180, 0},
          {15, 6, 21, 10, 46, 2, 52, 6, 0, 0}}, 4},
        {"w_bake", "window", "bake", "tiled", 6, 6, 1, {{0, 0, 6, 6, 2, 2, 8, 8, 270, 0}}, 1}};
    if (ves_selftest_dir(dir, sizeof dir, "annotator_pack")) return 1;
    snprintf(path, sizeof path, "%s/vol/0", dir);
    if (apt_write_volume(path)) fails++;
    snprintf(path, sizeof path, "%s/mask_tiled.tif", dir);
    if (!fails && apt_write_raster(path, APT_H, APT_W, apt_mask, 0, 16)) fails++;
    snprintf(path, sizeof path, "%s/mask_strips.tif", dir);
    if (!fails && apt_write_raster(path, APT_H, APT_W, apt_mask, 0, 0)) fails++;
    snprintf(path, sizeof path, "%s/mb0.tif", dir);
    if (!fails && apt_write_raster(path, 24, 20, apt_mask, 0, 0)) fails++;
    snprintf(path, sizeof path, "%s/mb1.tif", dir);
    if (!fails && apt_write_raster(path, 16, 28, apt_mask, 20, 16)) fails++;
    snprintf(path, sizeof path, "%s/mwin.tif", dir);
    if (!fails && apt_write_raster(path, 10, 8, apt_blockmask, 48, 0)) fails++;
    snprintf(path, sizeof path, "%s/ctpage.tif", dir);
    if (!fails && apt_write_raster(path, APT_H, APT_W, apt_page, 0, 0)) fails++;
    if (fails) fprintf(stderr, "  FAIL: annotator_pack: cannot write the test inputs\n");
    /* a window pack's stale stack copies go */
    snprintf(path, sizeof path, "%s/w_turned/stack.npy", dir);
    if (!fails && !ves_ensure_parent_dir(path)) {
        FILE *f = fopen(path, "wb");
        if (f) { fputs("stale", f); fclose(f); }
    }
    if (!fails && apt_run_job(dir, "stack", stack_regs, 3, &text)) {
        fprintf(stderr, "  FAIL: annotator_pack: the stack-mode job failed\n");
        fails++;
    }
    for (size_t i = 0; !fails && i < 3; i++) fails += apt_check_region(dir, &stack_regs[i], text);
    free(text);
    text = NULL;
    if (!fails && apt_run_job(dir, "window", window_regs, 2, &text)) {
        fprintf(stderr, "  FAIL: annotator_pack: the window-mode job failed\n");
        fails++;
    }
    for (size_t i = 0; !fails && i < 2; i++) fails += apt_check_region(dir, &window_regs[i], text);
    free(text);
    text = NULL;
    /* refused: a volume's lines mixing window and stack packs; a crop not of its turned source's size */
    if (!fails) {
        const AptRegion mixed[2] = {stack_regs[0], window_regs[0]};
        AptRegion bad = stack_regs[0];
        bad.frs[0].rot = 90;                                   /* 10 x 6 crop for a 10 x 6 source turned: 6 x 10 */
        fprintf(stderr, "  (two refusals follow)\n");
        if (apt_run_job(dir, "mixed", mixed, 2, &text) == 0) {
            fprintf(stderr, "  FAIL: annotator_pack: mixed window/stack lines of one volume accepted\n");
            fails++;
        }
        free(text);
        text = NULL;
        if (apt_run_job(dir, "bad", &bad, 1, &text) == 0) {
            fprintf(stderr, "  FAIL: annotator_pack: a crop of the wrong turned size accepted\n");
            fails++;
        }
        free(text);
        text = NULL;
    }
    /* np.save's header for other shapes: a 64-byte multiple with numpy's growth padding */
    for (size_t k = 0; !fails && k < 3; k++) {
        static const size_t shapes[3][3] = {{21, 3109, 172778}, {7, 1, 1}, {123456, 9, 99999999}};
        char head[256];
        const size_t n = AnnPack_npy_header(head, sizeof head, "|u1", shapes[k], 3);
        if (!n || n % 64 || head[n - 1] != '\n' || (size_t)(head[8] & 0xff) + ((size_t)(head[9] & 0xff) << 8) != n - 10) {
            fprintf(stderr, "  FAIL: annotator_pack: npy header for shape %zu\n", k);
            fails++;
        }
    }
    if (!fails) {                                              /* the real 11 GB pack's header (2026-10-26 build) */
        char head[256];
        static const size_t real[3] = {21, 3109, 172778}, f16[2] = {3109, 172778}, one[1] = {5};
        static const char want16[] = "{'descr': '<f2', 'fortran_order': False, 'shape': (3109, 172778), }";
        static const char want1[] = "{'descr': '<f4', 'fortran_order': False, 'shape': (5,), }";
        const size_t n = AnnPack_npy_header(head, sizeof head, "|u1", real, 3);
        if (AnnPack_npy_header(head + 128, sizeof head - 128, "<f2", f16, 2) != 128 ||
            memcmp(head + 138, want16, sizeof want16 - 1) ||
            AnnPack_npy_header(head + 128, sizeof head - 128, "<f4", one, 1) != 128 ||
            memcmp(head + 138, want1, sizeof want1 - 1)) {
            fprintf(stderr, "  FAIL: annotator_pack: float16 / 1-D npy headers\n");
            fails++;
        }
        static const char want[] = "\x93NUMPY\x01\x00v\x00{'descr': '|u1', 'fortran_order': False, "
                                   "'shape': (21, 3109, 172778), }";
        if (n != 128 || memcmp(head, want, sizeof want - 1)) {
            fprintf(stderr, "  FAIL: annotator_pack: the PHerc0306B line01 stack.npy header\n");
            fails++;
        }
    }
    if (fails == 0) ves_selftest_clean(dir);
    fprintf(stderr, "  annotator_pack: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
