#include "sheet_colour.h"
#include "arena.h"
#include "tiff_io.h"
#include "raw_sample.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { DEPTH = 21, CENTRE = 10, PROTECT = 2, MAX_EDGE = 1024 };

/* Different positive colours prove local separation, never global identity.
 * Missing data and background make no claim. Ambiguous anchors abstain. */
static int anchor_colour(const int c[DEPTH], int *target_out)
{
    int target = 0, r = 0, k = 0;
    *target_out = 0;
    for (r = 0; r <= PROTECT && target == 0; r++) {
        int a = c[CENTRE-r], b = c[CENTRE+r];
        if (a > 0 && b > 0 && a != b) return 2;
        target = a > 0 ? a : (b > 0 ? b : 0);
    }
    if (!target) return 0;
    for (k = CENTRE-PROTECT; k <= CENTRE+PROTECT; k++)
        if (c[k] > 0 && c[k] != target) return 2;
    *target_out = target;
    return 1;
}

static int cuts(const int c[DEPTH], int8_t *in, int8_t *out)
{
    int target = 0, k = 0, status = anchor_colour(c, &target);
    *in = *out = 0;
    if (status != 1) return status;
    for (k = CENTRE+PROTECT+1; k < DEPTH; k++)
        if (c[k] > 0 && c[k] != target) { *in = (int8_t)(k-CENTRE); break; }
    for (k = CENTRE-PROTECT-1; k >= 0; k--)
        if (c[k] > 0 && c[k] != target) { *out = (int8_t)(k-CENTRE); break; }
    return 1;
}

/* Integer positions have exactly one support voxel; zero-weight corners must
 * never create a cut. Coordinates here are XYZ; unknown colours abstain. */
static float corner_weight(const float fraction[3], int corner)
{
    float weight = 1.0f;
    int a = 0;
    for (a = 0; a < 3; a++)
        weight *= (corner & (1 << a)) ? fraction[a] : 1.0f-fraction[a];
    return weight;
}

static int footprint_foreign(CubeTable *table, const float point[3], int target)
{
    long base[3] = {0}; float fraction[3] = {0};
    int a = 0, corner = 0;
    for (a = 0; a < 3; a++) {
        float low = floorf(point[a]);
        base[a] = (long)low; fraction[a] = point[a]-low;
    }
    for (corner = 0; corner < 8; corner++) if (corner_weight(fraction,corner) > 0.0f) {
        int colour = cube_fetch(table,base[2]+((corner>>2)&1),
                                base[1]+((corner>>1)&1),base[0]+(corner&1));
        if (colour > 0 && colour != target) return 1;
    }
    return 0;
}

static int frame(const float *xyz[3], size_t stride, size_t i, float p[3], float n[3])
{
    float q[4][3] = {{0}}, u[3] = {0}, v[3] = {0}, len = 0;
    const size_t off[4] = {0, 1, stride, stride+1};
    const int edges[4][2] = {{0,1},{0,2},{1,3},{2,3}};
    int a = 0, b = 0;
    for (a = 0; a < 3; a++) {
        for (b = 0; b < 4; b++) {
            q[b][a] = xyz[a][i+off[b]];
            if (!isfinite(q[b][a]) || q[b][a] < -0.5f) return 0;
        }
        p[a] = (q[0][a]+q[1][a]+q[2][a]+q[3][a])*0.25f;
        u[a] = (q[1][a]-q[0][a]+q[3][a]-q[2][a])*0.5f;
        v[a] = (q[2][a]-q[0][a]+q[3][a]-q[1][a])*0.5f;
    }
    for (b = 0; b < 4; b++) {
        float d2 = 0;
        for (a = 0; a < 3; a++) {
            float d = q[edges[b][0]][a]-q[edges[b][1]][a];
            d2 += d*d;
        }
        if (d2 >= 9.0f) return 0;
    }
    n[0] = u[2]*v[1]-u[1]*v[2]; n[1] = u[0]*v[2]-u[2]*v[0]; n[2] = u[1]*v[0]-u[0]*v[1];
    len = sqrtf(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
    if (!isfinite(len) || len < 1e-6f) return 0;
    for (a = 0; a < 3; a++) n[a] /= len;
    return 1;
}

static int window(const char *segment, const char *colours,
                  int y, int x, int h, int w, const char *output, int footprint)
{
    Arena_T arena = Arena_new();
    float *xyz[3] = {NULL}, *p = NULL, *n = NULL, *verts = NULL;
    uint8_t *valid = NULL; int8_t *result = NULL;
    CubeTable table = {0}; FILE *f = NULL;
    size_t count = 0, nodes = 0, nv = 0, i = 0, anchored = 0, ambiguous = 0, changed = 0, tightened = 0;
    int rc = -1, a = 0;
    if (x < 0 || y < 0 || h < 1 || w < 1 || h > MAX_EDGE || w > MAX_EDGE) goto done;
    count = (size_t)h*(size_t)w; nodes = (size_t)(h+1)*(size_t)(w+1);
    for (a = 0; a < 3; a++) {
        char path[4096]; int W = 0, H = 0;
        TiffFloatWindow *reader = NULL;
        rc = -1;
        if (snprintf(path, sizeof path, "%s/%c.tif", segment, "xyz"[a]) >= (int)sizeof path) goto done;
        reader = TiffIO_float_window_open(path, 64u<<20, &W, &H);
        if (!reader) goto done;
        xyz[a] = ARENA_ALLOC(arena, nodes*sizeof(float));
        rc = TiffIO_float_window_read(reader, y, x, h+1, w+1, xyz[a]);
        TiffIO_float_window_close(reader);
        if (rc != 0) goto done;
    }
    rc = -1;
    p = ARENA_CALLOC(arena, count*3, sizeof(float)); n = ARENA_CALLOC(arena, count*3, sizeof(float));
    verts = ARENA_ALLOC(arena, count*3*sizeof(float)); valid = ARENA_CALLOC(arena, count, 1);
    result = ARENA_CALLOC(arena, count*2, sizeof(int8_t));
    for (i = 0; i < count; i++) {
        const float *planes[3] = {xyz[0],xyz[1],xyz[2]};
        size_t node = (i/(size_t)w)*(size_t)(w+1)+i%(size_t)w;
        valid[i] = (uint8_t)frame(planes, (size_t)(w+1), node, p+3*i, n+3*i);
        if (valid[i]) {
            for (a = 0; a < 3; a++) verts[3*nv+(size_t)a] = p[3*i+(size_t)(2-a)];
            nv++;
        }
    }
    if (nv && cubetable_init(&table, arena, colours, 128, verts, nv, 11.0) != 0) goto done;
    for (i = 0; i < count; i++) if (valid[i]) {
        int c[DEPTH] = {0}, k = 0, status = 0;
        for (k = 0; k < DEPTH; k++) {
            long q[3] = {0};
            for (a = 0; a < 3; a++) q[a] = (long)nearbyintf(p[3*i+(size_t)a]+(float)(k-CENTRE)*n[3*i+(size_t)a]);
            c[k] = cube_fetch(&table, q[2],q[1],q[0]);
        }
        status = cuts(c, result+i, result+count+i);
        if (footprint && status == 1) {
            int target = 0, side = 0;
            int8_t before_in = result[i], before_out = result[count+i];
            (void)anchor_colour(c,&target);
            for (side = -1; side <= 1; side += 2) {
                int d = 0;
                for (d = PROTECT+1; d <= CENTRE; d++) {
                    float point[3] = {0};
                    for (a = 0; a < 3; a++)
                        point[a] = p[3*i+(size_t)a]+(float)(side*d)*n[3*i+(size_t)a];
                    if (footprint_foreign(&table,point,target)) {
                        if (side > 0) result[i] = (int8_t)d;
                        else result[count+i] = (int8_t)(-d);
                        break;
                    }
                }
            }
            tightened += result[i] != before_in || result[count+i] != before_out;
        }
        anchored += status == 1; ambiguous += status == 2;
        changed += result[i] != 0 || result[count+i] != 0;
    }
    f = fopen(output, "wb");
    if (!f || fwrite(result, 1, 2*count, f) != 2*count) goto done;
    if (fclose(f) != 0) { f = NULL; goto done; }
    f = NULL; rc = 0;
    printf("{\"valid_geometry\":%zu,\"anchor\":%zu,\"ambiguous\":%zu,\"cut\":%zu,"
           "\"footprint\":%d,\"tightened\":%zu,\"loaded_cubes\":%d,\"missing_cubes\":%d}\n",
           nv,anchored,ambiguous,changed,footprint,tightened,table.n_loaded,table.n_missing);
done:
    if (f) fclose(f);
    if (rc != 0) fprintf(stderr,"sheet colour: failed window %d,%d %dx%d of %s\n",x,y,w,h,segment);
    Arena_dispose(&arena);
    return rc;
}

int SheetColour_window(const char *segment, const char *colours,
                       int y, int x, int h, int w, const char *output)
{
    return window(segment,colours,y,x,h,w,output,0);
}

int SheetColour_window_footprint(const char *segment, const char *colours,
                                int y, int x, int h, int w, const char *output)
{
    return window(segment,colours,y,x,h,w,output,1);
}

int SheetColour_selftest(void)
{
    int c[DEPTH] = {0}; int8_t in = 0, out = 0;
    c[10] = 5; c[16] = 8; c[3] = 2;
    if (cuts(c,&in,&out) != 1 || in != 6 || out != -7) return -1;
    c[12] = 8;
    if (cuts(c,&in,&out) != 2 || in || out) return -1;
    memset(c,0,sizeof c); c[9] = 5; c[11] = 8;
    if (cuts(c,&in,&out) != 2 || in || out) return -1;
    memset(c,0,sizeof c); c[10] = 8; c[16] = 8; c[3] = -1;
    if (cuts(c,&in,&out) != 1 || in || out) return -1;
    memset(c,0,sizeof c);
    if (cuts(c,&in,&out) != 0 || in || out) return -1;
    {
        const float integer[3] = {0,0,0}, between[3] = {0.25f,0.5f,0.75f};
        float sum = 0; int j = 0;
        if (fabsf(corner_weight(integer,0)-1.0f) > 1e-6f) return -1;
        for (j = 1; j < 8; j++) if (fabsf(corner_weight(integer,j)) > 1e-6f) return -1;
        for (j = 0; j < 8; j++) sum += corner_weight(between,j);
        if (fabsf(sum-1.0f) > 1e-6f || corner_weight(between,7) <= 0.0f) return -1;
    }
    {
        CubeTable table = {0};
        uint8_t own[8] = {5,5,5,5,5,5,5,5}, other[8] = {9,9,9,9,9,9,9,9};
        uint8_t *slots[2] = {own,other};
        float point[3] = {0.25f,0.25f,0.25f};
        table.chunk = 2; table.nx = 2; table.ny = table.nz = 1; table.slot = slots;
        if (footprint_foreign(&table,point,5)) return -1;
        own[1] = 9; /* foreign corner, although nearest voxel is our colour */
        if (!footprint_foreign(&table,point,5)) return -1;
        point[0] = 0;
        if (footprint_foreign(&table,point,5)) return -1; /* zero weight */
        own[1] = 0; point[0] = 0.25f;
        if (footprint_foreign(&table,point,5)) return -1; /* unknown */
        own[1] = 5; point[0] = 1.25f; point[1] = point[2] = 0;
        if (!footprint_foreign(&table,point,5)) return -1; /* adjacent cube */
        point[0] = -0.25f;
        if (footprint_foreign(&table,point,5)) return -1; /* missing corner */
    }
    fprintf(stderr,"SheetColour_selftest: PASS\n");
    return 0;
}
