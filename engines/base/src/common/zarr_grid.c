#include "zarr_grid.h"
#include "arena.h"
#include "json_read.h"
#include "tiff_io.h"
#include "ves_platform.h"

#include <blosc2.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ZG_SLOTS = 8, ZG_PATH = 2048, ZG_CUBE = 128 };
typedef struct ZgSlot {
    long key[3];
    unsigned long long age;
    uint8_t *data;
} ZgSlot;
typedef struct ZgArray {
    Arena_T arena;
    char root[ZG_PATH];
    long shape[3], chunk[3];
    size_t bytes, encoded_capacity;
    int blosc;
    uint8_t *encoded;
    ZgSlot slot[ZG_SLOTS];
    unsigned long long clock, reads;
} ZgArray;

static int zg_string(const JsonValue *v, const char *expected)
{
    const char *s = Json_as_string(v);
    return s != NULL && strcmp(s, expected) == 0;
}

static int zg_open(Arena_T arena, const char *root, ZgArray *a)
{
    char path[ZG_PATH];
    const char *err = NULL;
    const JsonValue *j, *codec;
    memset(a, 0, sizeof *a);
    a->arena = arena;
    if (strlen(root) > 1024) return -1;
    snprintf(a->root, sizeof a->root, "%s", root);
    snprintf(path, sizeof path, "%s/.zarray", root);
    j = Json_parse_file(arena, path, &err);
    if (j == NULL || Json_member_long(j, "zarr_format", -1) != 2 ||
        !zg_string(Json_object_get(j, "dtype"), "|u1") ||
        !zg_string(Json_object_get(j, "order"), "C") ||
        !zg_string(Json_object_get(j, "dimension_separator"), "/") ||
        Json_type(Json_object_get(j, "filters")) != JSON_NULL ||
        Json_member_double(j, "fill_value", -1) != 0) return -1;
    a->bytes = 1;
    for (int k = 0; k < 3; k++) {
        const JsonValue *shape = Json_object_get(j, "shape");
        const JsonValue *chunk = Json_object_get(j, "chunks");
        const JsonValue *sv = Json_array_get(shape, (size_t)k);
        const JsonValue *cv = Json_array_get(chunk, (size_t)k);
        if (Json_array_len(shape) != 3 || Json_array_len(chunk) != 3 ||
            Json_type(sv) != JSON_NUMBER || Json_type(cv) != JSON_NUMBER)
            return -1;
        if (!(Json_as_double(sv,-1) >= 1 && Json_as_double(sv,-1) <= 99999) ||
            !(Json_as_double(cv,-1) >= 1 && Json_as_double(cv,-1) <= 256))
            return -1;
        a->shape[k] = Json_as_long(sv, -1);
        a->chunk[k] = Json_as_long(cv, -1);
        if (a->shape[k] < 1 || a->shape[k] > 99999 ||
            a->chunk[k] < 1 || a->chunk[k] > 256 ||
            Json_as_double(sv, -1) != (double)a->shape[k] ||
            Json_as_double(cv, -1) != (double)a->chunk[k]) return -1;
        a->bytes *= (size_t)a->chunk[k];
    }
    codec = Json_object_get(j, "compressor");
    if (codec == NULL) return -1;
    if (Json_type(codec) == JSON_NULL) a->blosc = 0;
    else if (Json_type(codec) == JSON_OBJECT &&
             zg_string(Json_object_get(codec, "id"), "blosc")) a->blosc = 1;
    else return -1;
    a->encoded_capacity = a->bytes + BLOSC2_MAX_OVERHEAD;
    a->encoded = ARENA_ALLOC(arena, (size_t)a->encoded_capacity);
    for (int i = 0; i < ZG_SLOTS; i++) {
        a->slot[i].age = 0;
        a->slot[i].data = ARENA_ALLOC(arena, (size_t)a->bytes);
    }
    return 0;
}

static const uint8_t *zg_chunk(ZgArray *a, const long key[3])
{
    ZgSlot *slot = &a->slot[0];
    char path[ZG_PATH];
    FILE *f;
    size_t bytes, decoded = 0;
    int extra, bad;
    for (int i = 0; i < ZG_SLOTS; i++) {
        ZgSlot *s = &a->slot[i];
        if (s->age && memcmp(s->key, key, sizeof s->key) == 0) {
            s->age = ++a->clock;
            return s->data;
        }
        if (s->age < slot->age) slot = s;
    }
    snprintf(path, sizeof path, "%s/%ld/%ld/%ld", a->root,
             key[0], key[1], key[2]);
    f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "[zarr grid] missing/unreadable source chunk: %s\n", path);
        return NULL;
    }
    bytes = fread(a->encoded, 1, a->encoded_capacity, f);
    extra = fgetc(f);
    bad = ferror(f);
    if (fclose(f)) bad = 1;
    if (bad || extra != EOF) return NULL;
    slot->age = 0;
    if (a->blosc) {
        if (blosc1_cbuffer_validate(a->encoded, bytes, &decoded) < 0 ||
            decoded != a->bytes ||
            blosc2_decompress(a->encoded, (int32_t)bytes, slot->data,
                              (int32_t)a->bytes) != (int)a->bytes) {
            fprintf(stderr, "[zarr grid] corrupt/incompatible Blosc chunk: %s\n", path);
            return NULL;
        }
    } else {
        if (bytes != a->bytes) {
            fprintf(stderr, "[zarr grid] wrong raw chunk length: %s\n", path);
            return NULL;
        }
        memcpy(slot->data, a->encoded, bytes);
    }
    memcpy(slot->key, key, sizeof slot->key);
    slot->age = ++a->clock;
    a->reads++;
    return slot->data;
}

static int zg_cube(ZgArray *a, const long origin[3], int side,
                    int binary, uint8_t *out)
{
    long first[3], last[3];
    if (side < 1 || side > ZG_CUBE || (binary != 0 && binary != 1)) return -1;
    for (int k = 0; k < 3; k++) {
        if (origin[k] < 0 || origin[k] > a->shape[k] - side) return -1;
        first[k] = origin[k] / a->chunk[k];
        last[k] = (origin[k] + side - 1) / a->chunk[k];
    }
    for (long iz = first[0]; iz <= last[0]; iz++)
    for (long iy = first[1]; iy <= last[1]; iy++)
    for (long ix = first[2]; ix <= last[2]; ix++) {
        const long key[3] = { iz, iy, ix };
        const uint8_t *src = zg_chunk(a, key);
        long lo[3], hi[3], base[3];
        if (src == NULL) return -1;
        for (int k = 0; k < 3; k++) {
            base[k] = key[k] * a->chunk[k];
            lo[k] = origin[k] > base[k] ? origin[k] : base[k];
            hi[k] = origin[k] + side < base[k] + a->chunk[k]
                    ? origin[k] + side : base[k] + a->chunk[k];
        }
        for (long z = lo[0]; z < hi[0]; z++)
        for (long y = lo[1]; y < hi[1]; y++) {
            size_t si = ((size_t)(z-base[0])*(size_t)a->chunk[1] +
                          (size_t)(y-base[1]))*(size_t)a->chunk[2] +
                          (size_t)(lo[2]-base[2]);
            size_t di = ((size_t)(z-origin[0])*(size_t)side +
                          (size_t)(y-origin[1]))*(size_t)side +
                          (size_t)(lo[2]-origin[2]);
            size_t n = (size_t)(hi[2]-lo[2]);
            if (binary) {
                for (size_t x = 0; x < n; x++) out[di+x] = src[si+x] ? 255 : 0;
            } else memcpy(out+di, src+si, n);
        }
    }
    return 0;
}

static int zg_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return errno != ENOENT;
    fclose(f);
    return 1;
}

static int zg_export(ZgArray *a, const char *out_dir, const long bbox[6],
                      int side, int binary)
{
    Arena_T scratch = NULL;
    uint8_t *cube;
    const size_t count = (size_t)side*(size_t)side*(size_t)side;
    char path[ZG_PATH], temporary[ZG_PATH], report[ZG_PATH];
    size_t written = 0;
    int result = -1;
    if (side < 1 || side > ZG_CUBE || strlen(out_dir) > 1024 ||
        (binary != 0 && binary != 1)) return -1;
    for (int k = 0; k < 3; k++)
        if (bbox[2*k] < 0 || bbox[2*k] >= bbox[2*k+1] ||
            bbox[2*k+1] > a->shape[k] || bbox[2*k] % side ||
            bbox[2*k+1] % side) return -1;
    snprintf(report, sizeof report, "%s/carve_complete.json", out_dir);
    if (zg_exists(report)) return -1;
    /* Check every destination before creating any cube. */
    for (long z = bbox[0]; z < bbox[1]; z += side)
    for (long y = bbox[2]; y < bbox[3]; y += side)
    for (long x = bbox[4]; x < bbox[5]; x += side) {
        snprintf(path, sizeof path, "%s/z%05ld_y%05ld_x%05ld.tif", out_dir,z,y,x);
        snprintf(temporary, sizeof temporary, "%s.partial", path);
        if (zg_exists(path) || zg_exists(temporary)) {
            fprintf(stderr, "[zarr grid] refusing to overwrite: %s\n", path);
            return -1;
        }
    }
    if (ves_mkdir(out_dir) != 0 && errno != EEXIST) return -1;
    cube = ARENA_ALLOC(a->arena, (size_t)count);
    scratch = Arena_new();
    for (long z = bbox[0]; z < bbox[1]; z += side) {
        for (long y = bbox[2]; y < bbox[3]; y += side)
        for (long x = bbox[4]; x < bbox[5]; x += side) {
            const long origin[3] = { z,y,x };
            uint8_t *readback = NULL;
            int d = 0, h = 0, w = 0;
            snprintf(path,sizeof path,"%s/z%05ld_y%05ld_x%05ld.tif",out_dir,z,y,x);
            snprintf(temporary,sizeof temporary,"%s.partial",path);
            if (zg_cube(a,origin,side,binary,cube)) goto done;
            if (TiffIO_save(temporary,cube,side,side,side) ||
                TiffIO_load(scratch,temporary,&readback,&d,&h,&w) ||
                d != side || h != side || w != side ||
                memcmp(cube,readback,count) != 0 || rename(temporary,path)) {
                fprintf(stderr,"[zarr grid] write/readback failed: %s\n",path);
                goto done;
            }
            Arena_free(scratch);
            written++;
        }
        fprintf(stderr,"[zarr grid] z%05ld: %zu cubes copied and read back\n",z,written);
    }
    {
        FILE *f = fopen(report,"w");
        int bad;
        if (f == NULL) goto done;
        bad = fprintf(f,"{\n  \"schema\":\"native-zarr-grid-v1\",\n"
            "  \"complete\":true,\n  \"bbox_l0_zyx\":[%ld,%ld,%ld,%ld,%ld,%ld],\n"
            "  \"cube_size\":%d,\n  \"cubes_written\":%zu,\n"
            "  \"binary_nonzero_to_255\":%s,\n  \"missing_chunk_policy\":\"fail\",\n"
            "  \"all_output_voxels_readback_equal\":true,\n"
            "  \"source_chunk_reads\":%llu\n}\n",
            bbox[0],bbox[1],bbox[2],bbox[3],bbox[4],bbox[5],side,written,
            binary?"true":"false",a->reads) < 0;
        if (fclose(f)) bad = 1;
        if (bad) goto done;
    }
    result = 0;
done:
    Arena_dispose(&scratch);
    return result;
}

/* a cube of the fill value: every chunk it overlaps is absent, or exists locally and holds only zeros there */
static int zg_cube_zero(ZgArray *a, const long origin[3], int side, uint8_t *out)
{
    long first[3], last[3];
    char path[ZG_PATH];
    if (side < 1 || side > ZG_CUBE) return -1;
    for (int k = 0; k < 3; k++) {
        if (origin[k] < 0 || origin[k] > a->shape[k] - side) return -1;
        first[k] = origin[k] / a->chunk[k];
        last[k] = (origin[k] + side - 1) / a->chunk[k];
    }
    for (long iz = first[0]; iz <= last[0]; iz++)
    for (long iy = first[1]; iy <= last[1]; iy++)
    for (long ix = first[2]; ix <= last[2]; ix++) {
        const long key[3] = { iz, iy, ix };
        snprintf(path, sizeof path, "%s/%ld/%ld/%ld", a->root, iz, iy, ix);
        if (!zg_exists(path)) continue;                     /* unstored: the fill value */
        const uint8_t *src = zg_chunk(a, key);
        if (src == NULL) return -1;
        for (size_t i = 0; i < a->bytes; i++)
            if (src[i]) {
                fprintf(stderr, "[zarr grid] plan: zero cube z%05ld_y%05ld_x%05ld but the local chunk %s holds data\n",
                        origin[0], origin[1], origin[2], path);
                return -1;
            }
    }
    memset(out, 0, (size_t)side * (size_t)side * (size_t)side);
    return 0;
}

/* frame mode (a plan's offset directive): a data cube that starts inside the array and may end past it (a partial last
 * chunk). The part inside the array is copied; the part past the array's shape is zero. A stored edge chunk's bytes
 * past the shape are never read (they are not scan data). */
static int zg_cube_clip(ZgArray *a, const long origin[3], int side, int binary, uint8_t *out)
{
    long hi[3], first[3], last[3];
    if (side < 1 || side > ZG_CUBE || (binary != 0 && binary != 1)) return -1;
    for (int k = 0; k < 3; k++) {
        if (origin[k] < 0 || origin[k] >= a->shape[k]) return -1;
        hi[k] = origin[k] + side < a->shape[k] ? origin[k] + side : a->shape[k];
        first[k] = origin[k] / a->chunk[k];
        last[k] = (hi[k] - 1) / a->chunk[k];
    }
    memset(out, 0, (size_t)side * (size_t)side * (size_t)side);
    for (long iz = first[0]; iz <= last[0]; iz++)
    for (long iy = first[1]; iy <= last[1]; iy++)
    for (long ix = first[2]; ix <= last[2]; ix++) {
        const long key[3] = { iz, iy, ix };
        const uint8_t *src = zg_chunk(a, key);
        long lo[3], up[3], base[3];
        if (src == NULL) return -1;
        for (int k = 0; k < 3; k++) {
            base[k] = key[k] * a->chunk[k];
            lo[k] = origin[k] > base[k] ? origin[k] : base[k];
            up[k] = hi[k] < base[k] + a->chunk[k] ? hi[k] : base[k] + a->chunk[k];
        }
        for (long z = lo[0]; z < up[0]; z++)
        for (long y = lo[1]; y < up[1]; y++) {
            size_t si = ((size_t)(z-base[0])*(size_t)a->chunk[1] +
                          (size_t)(y-base[1]))*(size_t)a->chunk[2] +
                          (size_t)(lo[2]-base[2]);
            size_t di = ((size_t)(z-origin[0])*(size_t)side +
                          (size_t)(y-origin[1]))*(size_t)side +
                          (size_t)(lo[2]-origin[2]);
            size_t m = (size_t)(up[2]-lo[2]);
            if (binary) {
                for (size_t x = 0; x < m; x++) out[di+x] = src[si+x] ? 255 : 0;
            } else memcpy(out+di, src+si, m);
        }
    }
    return 0;
}

/* frame mode: a zero cube anywhere: inside the array, partial, or wholly outside it (the scan's out-of-volume context,
 * known zeros). Every local chunk its in-array part overlaps is absent, or holds only zeros inside the array. */
static int zg_cube_zero_clip(ZgArray *a, const long world[3], const long name[3], int side, uint8_t *out)
{
    long lo[3], hi[3], first[3], last[3];
    char path[ZG_PATH];
    if (side < 1 || side > ZG_CUBE) return -1;
    memset(out, 0, (size_t)side * (size_t)side * (size_t)side);
    for (int k = 0; k < 3; k++) {
        lo[k] = world[k] > 0 ? world[k] : 0;
        hi[k] = world[k] + side < a->shape[k] ? world[k] + side : a->shape[k];
        if (lo[k] >= hi[k]) return 0;                       /* wholly outside the array: nothing to check */
        first[k] = lo[k] / a->chunk[k];
        last[k] = (hi[k] - 1) / a->chunk[k];
    }
    for (long iz = first[0]; iz <= last[0]; iz++)
    for (long iy = first[1]; iy <= last[1]; iy++)
    for (long ix = first[2]; ix <= last[2]; ix++) {
        const long key[3] = { iz, iy, ix };
        long ext[3];
        snprintf(path, sizeof path, "%s/%ld/%ld/%ld", a->root, iz, iy, ix);
        if (!zg_exists(path)) continue;                     /* unstored: the fill value */
        const uint8_t *src = zg_chunk(a, key);
        if (src == NULL) return -1;
        for (int k = 0; k < 3; k++) {                       /* the chunk's in-array extent */
            const long base = key[k] * a->chunk[k];
            ext[k] = (base + a->chunk[k] < a->shape[k] ? base + a->chunk[k] : a->shape[k]) - base;
        }
        for (long z = 0; z < ext[0]; z++)
        for (long y = 0; y < ext[1]; y++)
        for (long x = 0; x < ext[2]; x++)
            if (src[((size_t)z * (size_t)a->chunk[1] + (size_t)y) * (size_t)a->chunk[2] + (size_t)x]) {
                fprintf(stderr, "[zarr grid] plan: zero cube z%05ld_y%05ld_x%05ld (world %ld %ld %ld) but the local chunk %s "
                        "holds data inside the array\n", name[0], name[1], name[2], world[0], world[1], world[2], path);
                return -1;
            }
    }
    return 0;
}

/* f0_skip_empty.fill_known_empty: a stored chunk of the reconstruction's fill is a known-empty cube, written as zeros.
 * The carve verifies the planner's call: every local chunk under the cube's in-array part exists (it is stored, so the
 * download fetched it) and holds at most one nonzero value inside the array (a stored edge chunk's bytes past the shape
 * are not scan data). A chunk with two nonzero values is scan data: refused. seen[v] counts the fill values met. */
static int zg_cube_fill(ZgArray *a, const long world[3], const long name[3], int side, uint8_t *out, size_t seen[256])
{
    long lo[3], hi[3], first[3], last[3];
    char path[ZG_PATH];
    if (side < 1 || side > ZG_CUBE) return -1;
    memset(out, 0, (size_t)side * (size_t)side * (size_t)side);
    for (int k = 0; k < 3; k++) {
        lo[k] = world[k] > 0 ? world[k] : 0;
        hi[k] = world[k] + side < a->shape[k] ? world[k] + side : a->shape[k];
        if (lo[k] >= hi[k]) return -1;                      /* a fill cube is a stored chunk: inside the array */
        first[k] = lo[k] / a->chunk[k];
        last[k] = (hi[k] - 1) / a->chunk[k];
    }
    for (long iz = first[0]; iz <= last[0]; iz++)
    for (long iy = first[1]; iy <= last[1]; iy++)
    for (long ix = first[2]; ix <= last[2]; ix++) {
        const long key[3] = { iz, iy, ix };
        long ext[3];
        int v = 0;
        snprintf(path, sizeof path, "%s/%ld/%ld/%ld", a->root, iz, iy, ix);
        if (!zg_exists(path)) {
            fprintf(stderr, "[zarr grid] plan: fill cube z%05ld_y%05ld_x%05ld but its stored chunk %s is not local\n",
                    name[0], name[1], name[2], path);
            return -1;
        }
        const uint8_t *src = zg_chunk(a, key);
        if (src == NULL) return -1;
        for (int k = 0; k < 3; k++) {
            const long base = key[k] * a->chunk[k];
            ext[k] = (base + a->chunk[k] < a->shape[k] ? base + a->chunk[k] : a->shape[k]) - base;
        }
        for (long z = 0; z < ext[0]; z++)
        for (long y = 0; y < ext[1]; y++)
        for (long x = 0; x < ext[2]; x++) {
            const int u = src[((size_t)z * (size_t)a->chunk[1] + (size_t)y) * (size_t)a->chunk[2] + (size_t)x];
            if (u == 0 || u == v) continue;
            if (v != 0) {
                fprintf(stderr, "[zarr grid] plan: fill cube z%05ld_y%05ld_x%05ld but the local chunk %s holds scan data "
                        "(values %d and %d)\n", name[0], name[1], name[2], path, v, u);
                return -1;
            }
            v = u;
        }
        seen[v]++;
    }
    return 0;
}

static int zg_export_plan(ZgArray *a, const char *out_dir, const char *plan_path, int side, int binary)
{
    Arena_T scratch = NULL;
    const size_t count = (size_t)side*(size_t)side*(size_t)side;
    char path[ZG_PATH], temporary[ZG_PATH], report[ZG_PATH], line[256];
    size_t n = 0, cap = 1024, written = 0, n_zero = 0, n_partial = 0, n_outside = 0;
    long *org = NULL;
    /* frame mode: an "offset dz dy dx" directive (once, before any cube; not a comment, so a carve without it refuses
     * the plan). Plan names are then output names and world = name - offset; a data cube may be a partial last chunk
     * (zero past the array's shape) and a zero cube may lie partly or wholly outside the array (f0_boundary). */
    long off[3] = { 0, 0, 0 };
    int frame = 0;
    uint8_t *zero_kind = NULL;                  /* per cube: 0 data, 1 zero, 2 fill */
    size_t n_fill = 0, seen[256];
    int result = -1;
    memset(seen, 0, sizeof seen);
    if (side < 1 || side > ZG_CUBE || strlen(out_dir) > 1024 || strlen(plan_path) > 1024 || (binary != 0 && binary != 1)) return -1;
    snprintf(report, sizeof report, "%s/carve_complete.json", out_dir);
    if (zg_exists(report)) return -1;
    FILE *pf = fopen(plan_path, "r");
    if (pf == NULL) { fprintf(stderr, "[zarr grid] plan: cannot read %s\n", plan_path); return -1; }
    org = (long *)malloc(cap * 3 * sizeof *org);
    zero_kind = (uint8_t *)malloc(cap);
    while (org && zero_kind && fgets(line, sizeof line, pf)) {
        long z = 0, y = 0, x = 0;
        char kind[16] = { 0 };
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        if (strncmp(line, "offset", 6) == 0) {
            long oz = 0, oy = 0, ox = 0;
            char tail[8] = { 0 };
            if (frame || n > 0 || sscanf(line, "offset %ld %ld %ld %7s", &oz, &oy, &ox, tail) != 3 ||
                oz % side || oy % side || ox % side || labs(oz) > 99999 || labs(oy) > 99999 || labs(ox) > 99999) {
                fprintf(stderr, "[zarr grid] plan: bad offset directive in %s (once, before any cube, three multiples "
                        "of %d): %s", plan_path, side, line);
                fclose(pf); goto done;
            }
            off[0] = oz; off[1] = oy; off[2] = ox;
            frame = 1;
            continue;
        }
        if (sscanf(line, "z%ld_y%ld_x%ld %15s", &z, &y, &x, kind) != 4 ||
            (strcmp(kind, "data") != 0 && strcmp(kind, "zero") != 0 && strcmp(kind, "fill") != 0) ||
            z < 0 || y < 0 || x < 0 || z % side || y % side || x % side ||
            (frame ? (z > 99999 || y > 99999 || x > 99999 ||
                      (strcmp(kind, "zero") != 0 &&                   /* a data or fill cube starts inside the array */
                       (z - off[0] < 0 || z - off[0] >= a->shape[0] || y - off[1] < 0 || y - off[1] >= a->shape[1] ||
                        x - off[2] < 0 || x - off[2] >= a->shape[2])))
                   : (z > a->shape[0] - side || y > a->shape[1] - side || x > a->shape[2] - side))) {
            fprintf(stderr, "[zarr grid] plan: bad line in %s: %s", plan_path, line);
            fclose(pf); goto done;
        }
        if (frame) {
            const long w[3] = { z - off[0], y - off[1], x - off[2] };
            int inside = 1, full = 1;
            for (int k = 0; k < 3; k++) {
                if (w[k] + side <= 0 || w[k] >= a->shape[k]) inside = 0;
                if (w[k] < 0 || w[k] > a->shape[k] - side) full = 0;
            }
            n_outside += (size_t)!inside;
            n_partial += (size_t)(inside && !full);
        }
        if (n == cap) {
            cap *= 2;
            long *g = (long *)realloc(org, cap * 3 * sizeof *org);
            uint8_t *h = (uint8_t *)realloc(zero_kind, cap);
            if (g) org = g;
            if (h) zero_kind = h;
            if (!g || !h) { fclose(pf); goto done; }
        }
        org[3*n] = z; org[3*n+1] = y; org[3*n+2] = x;
        zero_kind[n] = (uint8_t)(strcmp(kind, "zero") == 0 ? 1 : strcmp(kind, "fill") == 0 ? 2 : 0);
        n_zero += zero_kind[n] == 1;
        n_fill += zero_kind[n] == 2;
        n++;
    }
    fclose(pf);
    if (!org || !zero_kind || n == 0) { fprintf(stderr, "[zarr grid] plan: no cubes in %s\n", plan_path); goto done; }
    /* Check every destination before creating any cube. */
    for (size_t i = 0; i < n; i++) {
        snprintf(path, sizeof path, "%s/z%05ld_y%05ld_x%05ld.tif", out_dir, org[3*i], org[3*i+1], org[3*i+2]);
        snprintf(temporary, sizeof temporary, "%s.partial", path);
        if (zg_exists(path) || zg_exists(temporary)) {
            fprintf(stderr, "[zarr grid] refusing to overwrite: %s\n", path);
            goto done;
        }
    }
    if (ves_mkdir(out_dir) != 0 && errno != EEXIST) goto done;
    {
        uint8_t *cube = ARENA_ALLOC(a->arena, (size_t)count);
        scratch = Arena_new();
        for (size_t i = 0; i < n; i++) {
            const long origin[3] = { org[3*i], org[3*i+1], org[3*i+2] };
            const long world[3] = { origin[0] - off[0], origin[1] - off[1], origin[2] - off[2] };
            uint8_t *readback = NULL;
            int d = 0, h = 0, w = 0, full = 1;
            for (int k = 0; k < 3; k++)
                if (world[k] < 0 || world[k] > a->shape[k] - side) full = 0;     /* never without the directive */
            snprintf(path, sizeof path, "%s/z%05ld_y%05ld_x%05ld.tif", out_dir, origin[0], origin[1], origin[2]);
            snprintf(temporary, sizeof temporary, "%s.partial", path);
            if (zero_kind[i] == 2 ? zg_cube_fill(a, world, origin, side, cube, seen)
                : full ? (zero_kind[i] ? zg_cube_zero(a, world, side, cube) : zg_cube(a, world, side, binary, cube))
                       : (zero_kind[i] ? zg_cube_zero_clip(a, world, origin, side, cube)
                                       : zg_cube_clip(a, world, side, binary, cube))) goto done;
            if (TiffIO_save(temporary, cube, side, side, side) ||
                TiffIO_load(scratch, temporary, &readback, &d, &h, &w) ||
                d != side || h != side || w != side ||
                memcmp(cube, readback, count) != 0 || rename(temporary, path)) {
                fprintf(stderr, "[zarr grid] write/readback failed: %s\n", path);
                goto done;
            }
            Arena_free(scratch);
            written++;
            if (written % 1000 == 0 || written == n)
                fprintf(stderr, "[zarr grid] plan: %zu of %zu cubes copied and read back\n", written, n);
        }
    }
    {
        FILE *f = fopen(report, "w");
        int bad;
        char esc[2 * ZG_PATH];
        size_t o = 0;
        if (f == NULL) goto done;
        /* the plan path as a JSON string body (2026-11-06: a Windows path made carve_complete.json invalid JSON) */
        for (const char *s = plan_path; *s && o + 2 < sizeof esc; s++) {
            if (*s == '\\' || *s == '"') esc[o++] = '\\';
            esc[o++] = *s;
        }
        esc[o] = 0;
        if (!frame && n_fill == 0)
        bad = fprintf(f, "{\n  \"schema\":\"native-zarr-grid-v1\",\n  \"complete\":true,\n  \"plan\":\"%s\",\n"
            "  \"cube_size\":%d,\n  \"cubes_written\":%zu,\n  \"data_cubes\":%zu,\n  \"zero_cubes\":%zu,\n"
            "  \"binary_nonzero_to_255\":%s,\n"
            "  \"missing_chunk_policy\":\"data cubes fail on a missing chunk; zero cubes are the fill value (unstored in the source listing), and a local chunk of one must hold only zeros\",\n"
            "  \"all_output_voxels_readback_equal\":true,\n  \"source_chunk_reads\":%llu\n}\n",
            esc, side, written, n - n_zero, n_zero, binary ? "true" : "false", a->reads) < 0;
        else {
        char values[1024];
        size_t used = 0;
        values[0] = 0;
        for (int v = 0; v < 256 && used + 16 < sizeof values; v++)
            if (seen[v]) used += (size_t)snprintf(values + used, sizeof values - used, "%s\"%d\":%zu", used ? "," : "", v, seen[v]);
        bad = fprintf(f, "{\n  \"schema\":\"native-zarr-grid-v1\",\n  \"complete\":true,\n  \"plan\":\"%s\",\n"
            "  \"cube_size\":%d,\n  \"cubes_written\":%zu,\n  \"data_cubes\":%zu,\n  \"zero_cubes\":%zu,\n"
            "  \"fill_cubes\":%zu,\n  \"fill_values_by_chunk\":{%s},\n"
            "  \"frame_offset_zyx\":[%ld,%ld,%ld],\n  \"partial_cubes\":%zu,\n  \"outside_cubes\":%zu,\n"
            "  \"binary_nonzero_to_255\":%s,\n"
            "  \"missing_chunk_policy\":\"data cubes fail on a missing chunk; zero cubes are the fill value (unstored in the source listing), and a local chunk of one must hold only zeros inside the array\",\n"
            "  \"fill_policy\":\"a fill cube is a stored chunk of the reconstruction's fill, known empty, written as zeros; each local chunk under it exists and holds at most one nonzero value inside the array\",\n"
            "  \"frame_policy\":\"cube names are world + frame_offset_zyx; a partial data cube is the array's voxels and zero past its shape; a zero cube may lie outside the array (out-of-volume context = known zeros)\",\n"
            "  \"all_output_voxels_readback_equal\":true,\n  \"source_chunk_reads\":%llu\n}\n",
            esc, side, written, n - n_zero - n_fill, n_zero, n_fill, values, off[0], off[1], off[2], n_partial,
            n_outside, binary ? "true" : "false", a->reads) < 0;
        }
        if (fclose(f)) bad = 1;
        if (bad) goto done;
    }
    result = 0;
done:
    free(org);
    free(zero_kind);
    if (scratch) Arena_dispose(&scratch);       /* an early refusal (a bad line, an existing output) has none yet */
    return result;
}

int ZarrGrid_export_plan(const char *array_dir, const char *out_dir,
                         const char *plan_path, int binary)
{
    Arena_T arena = Arena_new();
    ZgArray a;
    int result = -1;
    if (zg_open(arena, array_dir, &a))
        fprintf(stderr, "[zarr grid] unsupported/invalid array metadata: %s\n", array_dir);
    else result = zg_export_plan(&a, out_dir, plan_path, ZG_CUBE, binary);
    Arena_dispose(&arena);
    return result;
}

int ZarrGrid_shape(const char *array_dir, long shape[3])
{
    Arena_T arena = Arena_new();
    ZgArray a;
    int result = -1;
    if (zg_open(arena, array_dir, &a))
        fprintf(stderr, "[zarr grid] unsupported/invalid array metadata: %s\n", array_dir);
    else {
        for (int k = 0; k < 3; k++) shape[k] = a.shape[k];
        result = 0;
    }
    Arena_dispose(&arena);
    return result;
}

int ZarrGrid_export(const char *array_dir, const char *out_dir,
                    const long bbox[6], int binary)
{
    Arena_T arena = Arena_new();
    ZgArray a;
    int result = -1;
    if (zg_open(arena,array_dir,&a))
        fprintf(stderr,"[zarr grid] unsupported/invalid array metadata: %s\n",array_dir);
    else result = zg_export(&a,out_dir,bbox,ZG_CUBE,binary);
    Arena_dispose(&arena);
    return result;
}

#include "zarr_grid_test.inc"
