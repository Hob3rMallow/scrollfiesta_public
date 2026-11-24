/*
 * holder_wall.c -- the scroll holder's wall, per z-plane (see holder_wall.h).
 */
#include "holder_wall.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define HW_INF 65535u

enum { HW_EXT = 1, HW_AIR = 2, HW_CORE = 4, HW_OUT = 8 };

void HolderWall_defaults(HolderWallParams *p)
{
    p->air_max = 80;     /* PHerc0211: air ~50 (phase-contrast rims ~35), papyrus and wall ~100-160 */
    p->seal_px = 4;      /* wall gaps narrower than ~8 px stay sealed */
    p->reach_px = 64;    /* 40-60 px of air lie between the wall and the mask. 2026-10-14: 250 leaked -- the mask's stair
                            steps cut THROUGH the wall in places (PHerc0211 z 7360), opening the inner air gap to the
                            outside, and the flood reached and stripped the outermost papyrus wrap 150-250 px in */
    p->wall_px = 16;     /* the wall's bright core is 12-14 px thick */
    p->pred_px = 3;      /* F0 marks a sheet a few px thick */
}

static inline uint32_t hw_min(uint32_t a, uint32_t b) { return a < b ? a : b; }

/* Two-pass 3-4 chamfer distance in place: d = 0 at the seeds and HW_INF elsewhere on entry; saturates at HW_INF. */
static void hw_chamfer(uint16_t *d, int h, int w)
{
    for (int y = 0; y < h; y++) {
        uint16_t *r = d + (size_t)y * (size_t)w;
        const uint16_t *u = y ? r - w : NULL;
        for (int x = 0; x < w; x++) {
            uint32_t v = r[x];
            if (x) v = hw_min(v, (uint32_t)r[x - 1] + 3u);
            if (u) {
                v = hw_min(v, (uint32_t)u[x] + 3u);
                if (x) v = hw_min(v, (uint32_t)u[x - 1] + 4u);
                if (x + 1 < w) v = hw_min(v, (uint32_t)u[x + 1] + 4u);
            }
            r[x] = (uint16_t)(v > HW_INF ? HW_INF : v);
        }
    }
    for (int y = h - 1; y >= 0; y--) {
        uint16_t *r = d + (size_t)y * (size_t)w;
        const uint16_t *b = y + 1 < h ? r + w : NULL;
        for (int x = w - 1; x >= 0; x--) {
            uint32_t v = r[x];
            if (x + 1 < w) v = hw_min(v, (uint32_t)r[x + 1] + 3u);
            if (b) {
                v = hw_min(v, (uint32_t)b[x] + 3u);
                if (x + 1 < w) v = hw_min(v, (uint32_t)b[x + 1] + 4u);
                if (x) v = hw_min(v, (uint32_t)b[x - 1] + 4u);
            }
            r[x] = (uint16_t)(v > HW_INF ? HW_INF : v);
        }
    }
}

static void hw_seed(uint16_t *d, const uint8_t *m, size_t n, uint8_t bit)
{
    for (size_t i = 0; i < n; i++) d[i] = (m[i] & bit) ? 0 : (uint16_t)HW_INF;
}

int HolderWall_plane(Arena_T scratch, const uint8_t *raw, int h, int w, const HolderWallParams *p, uint8_t *remove)
{
    if (!scratch || !raw || !p || !remove || h <= 0 || w <= 0 || p->air_max < 1 || p->air_max > 255 ||
        p->seal_px < 0 || p->reach_px < 1 || p->wall_px < 1 || p->pred_px < 0 ||
        3 * (p->reach_px + p->seal_px + p->wall_px + p->pred_px) >= (int)HW_INF)
        return -1;
    const size_t n = (size_t)h * (size_t)w;
    if (n > UINT32_MAX) return -1;
    Arena_Mark mark = Arena_save(scratch);
    uint16_t *d = ARENA_ALLOC(scratch, n * sizeof *d);
    uint8_t *m = ARENA_ALLOC(scratch, n);
    uint32_t *q = ARENA_ALLOC(scratch, n * sizeof *q);
    const uint32_t seal3 = 3u * (uint32_t)p->seal_px, reach3 = 3u * (uint32_t)p->reach_px;

    /* 0. the mask outside the scroll: zero pixels connected (through zeros, 4-connected) to the plane's border. The
     *    provider's mask also has small zero blocks INSIDE the scroll (PHerc0211: coarse mask cells over dark pockets);
     *    those are not the outside and seed nothing (2026-10-14: seeding them cut the papyrus around each one). */
    size_t head = 0, tail = 0;
    memset(m, 0, n);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if (y && y + 1 < h && x && x + 1 < w) continue;
            const size_t i = (size_t)y * (size_t)w + (size_t)x;
            if (!raw[i] && !(m[i] & HW_EXT)) { m[i] |= HW_EXT; q[tail++] = (uint32_t)i; }
        }
    }
    while (head < tail) {
        const uint32_t i = q[head++];
        const int y = (int)(i / (uint32_t)w), x = (int)(i % (uint32_t)w);
        const int ny[4] = { y - 1, y + 1, y, y }, nx[4] = { x, x, x - 1, x + 1 };
        for (int k = 0; k < 4; k++) {
            if (ny[k] < 0 || ny[k] >= h || nx[k] < 0 || nx[k] >= w) continue;
            const size_t j = (size_t)ny[k] * (size_t)w + (size_t)nx[k];
            if (!raw[j] && !(m[j] & HW_EXT)) { m[j] |= HW_EXT; q[tail++] = (uint32_t)j; }
        }
    }
    /* 1. air keeps seal_px from bright pixels while flooding; the outside mask always floods */
    for (size_t i = 0; i < n; i++) d[i] = raw[i] >= p->air_max ? 0 : (uint16_t)HW_INF;
    hw_chamfer(d, h, w);
    for (size_t i = 0; i < n; i++) {
        uint8_t s = (uint8_t)(m[i] & HW_EXT);
        if (raw[i] < p->air_max) s |= HW_AIR;
        if ((s & HW_EXT) || ((s & HW_AIR) && d[i] > seal3)) s |= HW_CORE;
        m[i] = s;
    }
    /* 2. the reach limit: distance to the mask */
    hw_seed(d, m, n, HW_EXT);
    hw_chamfer(d, h, w);
    /* 3. flood the outside air from the mask (4-connected) through core air within reach */
    head = tail = 0;
    for (size_t i = 0; i < n; i++)
        if (m[i] & HW_EXT) { m[i] |= HW_OUT; q[tail++] = (uint32_t)i; }
    while (head < tail) {
        const uint32_t i = q[head++];
        const int y = (int)(i / (uint32_t)w), x = (int)(i % (uint32_t)w);
        const int ny[4] = { y - 1, y + 1, y, y }, nx[4] = { x, x, x - 1, x + 1 };
        for (int k = 0; k < 4; k++) {
            if (ny[k] < 0 || ny[k] >= h || nx[k] < 0 || nx[k] >= w) continue;
            const size_t j = (size_t)ny[k] * (size_t)w + (size_t)nx[k];
            if ((m[j] & (HW_OUT | HW_CORE)) == HW_CORE && d[j] <= reach3) { m[j] |= HW_OUT; q[tail++] = (uint32_t)j; }
        }
    }
    /* 4. grow the outside air back over air by seal_px (the layer of air against the wall) */
    hw_seed(d, m, n, HW_OUT);
    hw_chamfer(d, h, w);
    for (size_t i = 0; i < n; i++)
        if ((m[i] & (HW_OUT | HW_AIR)) == HW_AIR && d[i] <= seal3) m[i] |= HW_OUT;
    /* 5. the holder wall: bright pixels reached from the outside air THROUGH bright pixels (8-connected), at most wall_px
     *    steps in -- papyrus behind an air gap is never reached; papyrus fused to the wall goes up to that depth */
    head = tail = 0;
    for (size_t i = 0; i < n; i++) d[i] = (uint16_t)HW_INF;
    for (size_t i = 0; i < n; i++) {
        if (!(m[i] & HW_OUT)) continue;
        d[i] = 0;
        q[tail++] = (uint32_t)i;
    }
    while (head < tail) {
        const uint32_t i = q[head++];
        if (d[i] >= (uint32_t)p->wall_px) continue;
        const int y = (int)(i / (uint32_t)w), x = (int)(i % (uint32_t)w);
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                const int yy = y + dy, xx = x + dx;
                if ((!dy && !dx) || yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
                const size_t j = (size_t)yy * (size_t)w + (size_t)xx;
                if ((m[j] & HW_AIR) || d[j] != (uint16_t)HW_INF) continue;
                d[j] = (uint16_t)(d[i] + 1u);
                q[tail++] = (uint32_t)j;
            }
        }
    }
    for (size_t i = 0; i < n; i++) remove[i] = (uint8_t)((m[i] & HW_OUT) || d[i] <= (uint32_t)p->wall_px);
    /* 6. predictions near the holder or in the outside air */
    if (p->pred_px > 0) {
        for (size_t i = 0; i < n; i++) d[i] = remove[i] ? 0 : (uint16_t)HW_INF;
        hw_chamfer(d, h, w);
        const uint32_t pred3 = 3u * (uint32_t)p->pred_px;
        for (size_t i = 0; i < n; i++) remove[i] = (uint8_t)(d[i] <= pred3);
    }
    Arena_restore(scratch, mark);
    return 0;
}

/* ------------------------------------------------------------------------------------------------------------ selftest */

#define HW_ST 300

/* A walled scroll: mask beyond r 130, outside air 116-130, wall 104-116, air gap 90-104, papyrus layers 3 px every 8 px
 * inside r 90. hole_px > 0 cuts a gap of that width through the wall at the top. */
static void hw_scene(uint8_t *raw, int hole_px)
{
    for (int y = 0; y < HW_ST; y++) {
        for (int x = 0; x < HW_ST; x++) {
            const double dy = y - 150.0, dx = x - 150.0, r = sqrt(dx * dx + dy * dy);
            uint8_t v;
            if (r > 130.0) v = 0;
            else if (r > 116.0) v = 50;
            else if (r > 104.0) v = (hole_px > 0 && dy < 0 && dx > -hole_px / 2.0 && dx <= hole_px / 2.0) ? 50 : 140;
            else if (r > 90.0) v = 50;
            else v = ((int)r % 8) < 3 ? 140 : 50;
            raw[(size_t)y * HW_ST + (size_t)x] = v;
        }
    }
}

static int hw_count_ring(const uint8_t *remove, const uint8_t *raw, double r0, double r1, int want_removed, size_t *n_ring)
{
    size_t bad = 0, n = 0;
    (void)raw;
    for (int y = 0; y < HW_ST; y++) {
        for (int x = 0; x < HW_ST; x++) {
            const double dy = y - 150.0, dx = x - 150.0, r = sqrt(dx * dx + dy * dy);
            if (r < r0 || r > r1) continue;
            n++;
            if (!!remove[(size_t)y * HW_ST + (size_t)x] != want_removed) bad++;
        }
    }
    *n_ring = n;
    return bad == 0 ? 0 : 1;
}

int HolderWall_selftest(void)
{
    int fail = 0;
    Arena_T a = Arena_new();
    uint8_t *raw = ARENA_ALLOC(a, (size_t)HW_ST * HW_ST);
    uint8_t *rem = ARENA_ALLOC(a, (size_t)HW_ST * HW_ST);
    HolderWallParams p;
    HolderWall_defaults(&p);
    size_t n;

    /* 1. a sealed wall: the wall's middle (a predicted sheet there) and the outside air go, every papyrus layer stays */
    hw_scene(raw, 0);
    if (HolderWall_plane(a, raw, HW_ST, HW_ST, &p, rem)) { fprintf(stderr, "  holder_wall FAIL: plane rc\n"); fail++; }
    if (hw_count_ring(rem, raw, 109.0, 111.0, 1, &n) || !n) { fprintf(stderr, "  holder_wall FAIL: wall sheet kept\n"); fail++; }
    if (hw_count_ring(rem, raw, 120.0, 128.0, 1, &n) || !n) { fprintf(stderr, "  holder_wall FAIL: outside air kept\n"); fail++; }
    if (hw_count_ring(rem, raw, 0.0, 88.0, 0, &n) || !n) { fprintf(stderr, "  holder_wall FAIL: papyrus removed (sealed wall)\n"); fail++; }

    /* 1b. a zero block INSIDE the scroll (a hole in the provider's mask) is not the outside */
    hw_scene(raw, 0);
    for (int y = 140; y < 152; y++)
        for (int x = 186; x < 198; x++) raw[(size_t)y * HW_ST + (size_t)x] = 0;
    HolderWall_plane(a, raw, HW_ST, HW_ST, &p, rem);
    if (hw_count_ring(rem, raw, 0.0, 88.0, 0, &n)) { fprintf(stderr, "  holder_wall FAIL: an interior mask hole cut the papyrus\n"); fail++; }
    if (hw_count_ring(rem, raw, 109.0, 111.0, 1, &n)) { fprintf(stderr, "  holder_wall FAIL: wall kept beside an interior hole\n"); fail++; }

    /* 2. a 6 px pinhole stays sealed (seal 4 px -> gaps under ~8 px) */
    hw_scene(raw, 6);
    HolderWall_plane(a, raw, HW_ST, HW_ST, &p, rem);
    if (hw_count_ring(rem, raw, 0.0, 88.0, 0, &n)) { fprintf(stderr, "  holder_wall FAIL: papyrus removed through a 6 px pinhole\n"); fail++; }

    /* 3. a 40 px breach leaks, but the reach limit keeps the flood within reach_px of the mask */
    hw_scene(raw, 40);
    {
        HolderWallParams q = p;
        q.reach_px = 20;   /* the air gap starts 26 px in from the mask */
        HolderWall_plane(a, raw, HW_ST, HW_ST, &q, rem);
        if (hw_count_ring(rem, raw, 0.0, 88.0, 0, &n)) { fprintf(stderr, "  holder_wall FAIL: reach limit did not hold a breach\n"); fail++; }
    }

    /* 4. bad arguments */
    if (HolderWall_plane(a, raw, 0, HW_ST, &p, rem) != -1) { fprintf(stderr, "  holder_wall FAIL: empty plane accepted\n"); fail++; }

    Arena_dispose(&a);
    fprintf(stderr, "[selftest] holder_wall: %d failure(s)\n", fail);
    return fail;
}
