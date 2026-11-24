/*
 * holder_wall_tool.c (holder_wall.exe) -- remove the scroll holder's wall from a grid's surface predictions (src/fixup/holder_wall.h).
 *
 *   holder_wall <cubes_RAW dir> <cubes_PRED dir> <out cubes_PRED dir> <grid manifest.json> [z0:z1]
 *   holder_wall --zarr <RAW level dir> <cubes_PRED dir> <out cubes_PRED dir> <grid manifest.json> [z0:z1]
 *   holder_wall --mesh-zarr <RAW level dir> <mesh dump dir> <new overlay dir> <grid manifest.json> [z0:z1]
 *   holder_wall --mask <complete RAW planes.tif> <excluded mask.tif> [parameters.json]
 *   holder_wall --selftest
 *
 * The manifest gives the RAW context box (bbox_l0_zyx: the planes the wall is traced in, so the outside air and the mask
 * must lie inside it) and the predicted box (target_bbox_l0_zyx, else bbox_l0_zyx). Each 128-plane layer of the
 * predicted box: the RAW layer over the whole context (every RAW cube of it must exist; a missing one would read as
 * mask and make outside air in the plane, so the layer fails instead), HolderWall_plane per plane,
 * then every prediction cube of the layer has its voxels in the remove mask zeroed. A changed cube is written to the
 * output dir, an unchanged one hard-linked (copied if the link fails), so the output is a whole grid the fixer and the
 * mesher read unchanged; present.json is copied. Resumable per layer (<out>/../holder_wall_layers/z#####.done).
 * Writes <out>/../holder_wall_report.json and, per layer, <out>/../holder_wall_png/z#####.png (its middle plane at 1/4:
 * CT grey, the removed region shaded blue, predictions kept orange, predictions removed red). [z0:z1] limits the layers
 * (a band). Parameters: HolderWall_defaults (calibrated on PHerc0211); no tuning on the command line.
 * Exit: 0 ok, 1 IO error, 2 usage, 3 selftest failure.
 */
#include "../common/ves_platform.h"
#include "../common/arena.h"
#include "../common/json_read.h"
#include "../common/tiff_io.h"
#include "../common/ves_png.h"
#include "../common/pipeline_constants.h"
#include "../fixup/holder_wall.h"
#include "../fixup/holder_mesh.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#define HW_CUBE 128
#define HW_PNG_STEP 4

static int hw_exists(const char *p)
{
    struct stat st;
    return stat(p, &st) == 0;
}

static int hw_link_or_copy(const char *src, const char *dst)
{
#ifdef _WIN32
    if (CreateHardLinkA(dst, src, NULL)) return 0;
#else
    if (link(src, dst) == 0) return 0;
#endif
    FILE *in = fopen(src, "rb"), *out = in ? fopen(dst, "wb") : NULL;
    int ok = in && out;
    char buf[1 << 16];
    size_t k;
    while (ok && (k = fread(buf, 1, sizeof buf, in)) > 0) ok = fwrite(buf, 1, k, out) == k;
    if (in) fclose(in);
    if (out && fclose(out)) ok = 0;
    return ok ? 0 : -1;
}

static int hw_box(const JsonValue *m, const char *key, long b[6])
{
    const JsonValue *a = Json_object_get(m, key);
    if (!a || Json_array_len(a) != 6) return -1;
    for (size_t i = 0; i < 6; i++) b[i] = Json_as_long(Json_array_get(a, i), -1);
    for (int i = 0; i < 3; i++)
        if (b[2 * i] < 0 || b[2 * i + 1] <= b[2 * i] || b[2 * i] % HW_CUBE || b[2 * i + 1] % HW_CUBE) return -1;
    return 0;
}

/* A local cache is not a complete sparse source. Every chunk of the requested
 * context must be present, including the provider's explicit zero chunks.
 * Restrict this reader to the acquisition cache's uncompressed uint8 layout. */
static int hw_zarr_validate(Arena_T arena, const char *dir, const long ctx[6])
{
    char path[2100]; const char *error = NULL;
    snprintf(path, sizeof path, "%s/.zarray", dir);
    const JsonValue *m = Json_parse_file(arena, path, &error);
    const JsonValue *chunks = m ? Json_object_get(m, "chunks") : NULL;
    const JsonValue *shape = m ? Json_object_get(m, "shape") : NULL;
    const char *dtype = m ? Json_as_string(Json_object_get(m, "dtype")) : NULL;
    const char *order = m ? Json_as_string(Json_object_get(m, "order")) : NULL;
    const char *sep = m ? Json_as_string(Json_object_get(m, "dimension_separator")) : NULL;
    if (!m || Json_array_len(chunks) != 3 || Json_array_len(shape) != 3 || !dtype || strcmp(dtype, "|u1") ||
        !order || strcmp(order, "C") || !sep || strcmp(sep, "/") ||
        Json_type(Json_object_get(m, "compressor")) != JSON_NULL ||
        Json_type(Json_object_get(m, "filters")) != JSON_NULL) {
        fprintf(stderr, "[holder_wall] unsupported RAW cache metadata %s\n", path);
        return -1;
    }
    for (size_t d = 0; d < 3; d++)
        if (Json_as_long(Json_array_get(chunks, d), -1) != HW_CUBE ||
            Json_as_long(Json_array_get(shape, d), -1) < ctx[2 * d + 1]) return -1;
    return 0;
}

static int hw_raw_cube(Arena_T arena, const char *dir, int zarr, long z, long y, long x, uint8_t **cube)
{
    char path[2100];
    if (zarr) {
        snprintf(path, sizeof path, "%s/%ld/%ld/%ld", dir, z / HW_CUBE, y / HW_CUBE, x / HW_CUBE);
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "[holder_wall] missing RAW chunk %s; unknown is not outside air\n", path); return -1; }
        const size_t n = (size_t)HW_CUBE * HW_CUBE * HW_CUBE;
        *cube = ARENA_ALLOC(arena, n);
        int okay = fread(*cube, 1, n, f) == n && fgetc(f) == EOF && !ferror(f);
        if (fclose(f)) okay = 0;
        if (!okay) fprintf(stderr, "[holder_wall] incomplete RAW chunk %s\n", path);
        return okay ? 0 : -1;
    }
    snprintf(path, sizeof path, "%s/z%05ld_y%05ld_x%05ld.tif", dir, z, y, x);
    int d = 0, h = 0, w = 0;
    return TiffIO_load(arena, path, cube, &d, &h, &w) || d != HW_CUBE || h != HW_CUBE || w != HW_CUBE ? -1 : 0;
}

static int hw_params(const JsonValue *object, HolderWallParams *p)
{
    HolderWall_defaults(p);
    if (!object) return 0;
    if (Json_type(object) != JSON_OBJECT) return -1;
    const char *keys[] = { "air_max", "seal_px", "reach_px", "wall_px", "pred_px" };
    int *values[] = { &p->air_max, &p->seal_px, &p->reach_px, &p->wall_px, &p->pred_px };
    for (size_t i = 0; i < 5; i++) {
        const JsonValue *v = Json_object_get(object, keys[i]);
        if (v) {
            long x = Json_as_long(v, -1);
            if (x < 0 || x > 4096) return -1;
            *values[i] = (int)x;
        }
    }
    return p->air_max < 1 || p->air_max > 255 || p->reach_px < 1 || p->wall_px < 1 ? -1 : 0;
}

typedef struct {
    long long z, pred_vox, removed_vox, cubes, changed;   /* 64-bit: Windows long is 32 */
    double seconds;
} HwLayer;

static int hw_layer(const char *raw_dir, int raw_zarr, const char *pred_dir, const char *out_dir, const char *png_dir, const long ctx[6],
                    const long box[6], long zc, const HolderWallParams *p, HwLayer *rep)
{
    const int H = (int)(ctx[3] - ctx[2]), W = (int)(ctx[5] - ctx[4]);
    const size_t plane = (size_t)H * (size_t)W;
    const int ny = H / HW_CUBE, nx = W / HW_CUBE;
    uint8_t *vol = calloc((size_t)HW_CUBE * plane, 1);          /* RAW, then (plane by plane) the remove mask */
    uint8_t *mid = malloc(plane);
    const int pw = W / HW_PNG_STEP, ph = H / HW_PNG_STEP;
    uint8_t *pv = calloc((size_t)pw * (size_t)ph, 1);           /* 1 kept, 2 removed (preview, middle plane) */
    int bad = 0;
    if (!vol || !mid || !pv) { free(vol); free(mid); free(pv); return -1; }
    memset(rep, 0, sizeof *rep);
    rep->z = zc;
    const double t0 = ves_clock_sec();
    /* 1. the RAW layer over the context (all of it, or the layer fails) */
    const int n_raw = ny * nx;
    int c;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:bad)
    for (c = 0; c < n_raw; c++) {
        const long yc = ctx[2] + (long)(c / nx) * HW_CUBE, xc = ctx[4] + (long)(c % nx) * HW_CUBE;
        Arena_T a = Arena_new();
        uint8_t *cube = NULL;
        if (hw_raw_cube(a, raw_dir, raw_zarr, zc, yc, xc, &cube)) {
            fprintf(stderr, "[holder_wall] RAW context incomplete at %ld,%ld,%ld\n", zc, yc, xc);
            bad++;
        } else {
            for (int k = 0; k < HW_CUBE; k++)
                for (int y = 0; y < HW_CUBE; y++)
                    memcpy(vol + (size_t)k * plane + (size_t)(yc - ctx[2] + y) * (size_t)W + (size_t)(xc - ctx[4]),
                           cube + ((size_t)k * HW_CUBE + (size_t)y) * HW_CUBE, HW_CUBE);
        }
        Arena_dispose(&a);
    }
    if (bad) { free(vol); free(mid); free(pv); return -1; }
    memcpy(mid, vol + (size_t)(HW_CUBE / 2) * plane, plane);
    /* 2. the remove mask, plane by plane, written over the plane's RAW */
    int kp;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:bad)
    for (kp = 0; kp < HW_CUBE; kp++) {
        const int k = kp;
        Arena_T a = Arena_new();
        uint8_t *rem = ARENA_ALLOC(a, plane);
        if (HolderWall_plane(a, vol + (size_t)k * plane, H, W, p, rem)) bad++;
        else memcpy(vol + (size_t)k * plane, rem, plane);
        Arena_dispose(&a);
    }
    if (bad) { free(vol); free(mid); free(pv); return -1; }
    /* 3. the prediction cubes of the layer */
    const int by0 = (int)((box[2] - ctx[2]) / HW_CUBE), by1 = (int)((box[3] - ctx[2]) / HW_CUBE);
    const int bx0 = (int)((box[4] - ctx[4]) / HW_CUBE), bx1 = (int)((box[5] - ctx[4]) / HW_CUBE);
    const int bnx = bx1 - bx0, nb = (by1 - by0) * bnx;
    long long pred_vox = 0, removed_vox = 0, cubes = 0, changed = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:bad, pred_vox, removed_vox, cubes, changed)
    for (c = 0; c < nb; c++) {
        const int iy = by0 + c / bnx, ix = bx0 + c % bnx;
        const long yc = ctx[2] + (long)iy * HW_CUBE, xc = ctx[4] + (long)ix * HW_CUBE;
        char src[2048], dst[2048], tmp[2100];
        snprintf(src, sizeof src, "%s/z%05ld_y%05ld_x%05ld.tif", pred_dir, zc, yc, xc);
        snprintf(dst, sizeof dst, "%s/z%05ld_y%05ld_x%05ld.tif", out_dir, zc, yc, xc);
        if (!hw_exists(src)) continue;
        Arena_T a = Arena_new();
        uint8_t *cube = NULL;
        int d = 0, h = 0, w = 0;
        long long n_pred = 0, n_rem = 0;
        if (TiffIO_load(a, src, &cube, &d, &h, &w) || d != HW_CUBE || h != HW_CUBE || w != HW_CUBE) {
            fprintf(stderr, "[holder_wall] bad PRED cube %s\n", src);
            bad++;
            Arena_dispose(&a);
            continue;
        }
        for (int k = 0; k < HW_CUBE; k++) {
            const uint8_t *rem = vol + (size_t)k * plane;
            for (int y = 0; y < HW_CUBE; y++) {
                const size_t row = (size_t)(iy * HW_CUBE + y) * (size_t)W + (size_t)(ix * HW_CUBE);
                uint8_t *v = cube + ((size_t)k * HW_CUBE + (size_t)y) * HW_CUBE;
                for (int x = 0; x < HW_CUBE; x++) {
                    if (!v[x]) continue;
                    n_pred++;
                    const int gone = rem[row + (size_t)x] != 0;
                    if (gone) { v[x] = 0; n_rem++; }
                    if (k == HW_CUBE / 2) {
                        const int py = (iy * HW_CUBE + y) / HW_PNG_STEP, px = (ix * HW_CUBE + x) / HW_PNG_STEP;
                        if (py < ph && px < pw) {
                            uint8_t *s = pv + (size_t)py * (size_t)pw + (size_t)px;
                            if (gone || !*s) *s = (uint8_t)(gone ? 2 : 1);
                        }
                    }
                }
            }
        }
        int rc;
        if (n_rem) {
            snprintf(tmp, sizeof tmp, "%s.partial", dst);
            rc = TiffIO_save(tmp, cube, HW_CUBE, HW_CUBE, HW_CUBE);
            if (!rc) { ves_unlink(dst); rc = rename(tmp, dst) ? -1 : 0; }
        } else {
            ves_unlink(dst);
            rc = hw_link_or_copy(src, dst);
        }
        if (rc) { fprintf(stderr, "[holder_wall] cannot write %s\n", dst); bad++; }
        pred_vox += n_pred;
        removed_vox += n_rem;
        cubes++;
        changed += n_rem > 0;
        Arena_dispose(&a);
    }
    /* 4. the preview: the middle plane at 1/4 */
    if (!bad && png_dir) {
        uint8_t *rgb = malloc((size_t)pw * (size_t)ph * 3);
        if (rgb) {
            const uint8_t *rem = vol + (size_t)(HW_CUBE / 2) * plane;
            for (int py = 0; py < ph; py++) {
                for (int px = 0; px < pw; px++) {
                    const size_t i = (size_t)(py * HW_PNG_STEP) * (size_t)W + (size_t)(px * HW_PNG_STEP);
                    uint8_t *o = rgb + ((size_t)py * (size_t)pw + (size_t)px) * 3;
                    const uint8_t g = mid[i], s = pv[(size_t)py * (size_t)pw + (size_t)px];
                    if (s == 2) { o[0] = 255; o[1] = 30; o[2] = 30; }
                    else if (s == 1) { o[0] = 255; o[1] = 150; o[2] = 0; }
                    else if (rem[i] && g) { o[0] = (uint8_t)(g / 2); o[1] = (uint8_t)(g / 2); o[2] = (uint8_t)(g / 2 + 90); }
                    else { o[0] = o[1] = o[2] = g; }
                }
            }
            char path[2200];
            snprintf(path, sizeof path, "%s/z%05ld.png", png_dir, zc + HW_CUBE / 2);
            if (VesPng_write_rgb(path, rgb, pw, ph)) fprintf(stderr, "[holder_wall] preview not written: %s\n", path);
            free(rgb);
        }
    }
    rep->pred_vox = pred_vox;
    rep->removed_vox = removed_vox;
    rep->cubes = cubes;
    rep->changed = changed;
    rep->seconds = ves_clock_sec() - t0;
    free(vol);
    free(mid);
    free(pv);
    return bad ? -1 : 0;
}

/* a JSON string: quotes and backslashes (Windows paths) escaped */
static void hw_json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        fputc(*s, f);
    }
    fputc('"', f);
}

static int hw_parent(const char *path, char out[2048])
{
    size_t n = strlen(path);
    while (n > 1 && (path[n - 1] == '/' || path[n - 1] == '\\')) n--;
    while (n > 0 && path[n - 1] != '/' && path[n - 1] != '\\') n--;
    if (n == 0) { strcpy(out, "."); return 0; }
    if (n >= 2048) return -1;
    memcpy(out, path, n - 1);
    out[n - 1] = 0;
    return 0;
}

/* One observed chunk plane, with the same strict coverage contract as a full
 * chunk. The extra z plane classifies vertices on a cube's upper boundary. */
static int hw_zarr_plane(const char *dir, long z, long y, long x, uint8_t *plane)
{
    char path[2100]; snprintf(path,sizeof path,"%s/%ld/%ld/%ld",dir,z/HW_CUBE,y/HW_CUBE,x/HW_CUBE);
    FILE *f=fopen(path,"rb"); if(!f)return -1;
    int okay=!fseek(f,0,SEEK_END) && ftell(f)==HW_CUBE*HW_CUBE*HW_CUBE &&
        !fseek(f,(z%HW_CUBE)*HW_CUBE*HW_CUBE,SEEK_SET) &&
        fread(plane,1,HW_CUBE*HW_CUBE,f)==HW_CUBE*HW_CUBE;
    if(fclose(f))okay=0; return okay?0:-1;
}

static int hw_mesh_mask(const char *raw, const long ctx[6], long zc, int halo, const HolderWallParams *p, uint8_t **out, uint8_t **observed)
{
    const int h=(int)(ctx[3]-ctx[2]),w=(int)(ctx[5]-ctx[4]);
    const int ny=h/HW_CUBE,nx=w/HW_CUBE;
    const size_t plane=(size_t)h*(size_t)w;
    if(halo<0 || halo>HOLDER_SHEET_CONTEXT_HALO)return -1;const int depth=HW_CUBE+1+2*halo;
    const long first_z=zc-halo,last_z=zc+HW_CUBE+halo;
    if(first_z<ctx[0] || last_z>=ctx[1] || h<=0 || w<=0 || plane>SIZE_MAX/(size_t)depth)return -1;
    *out=NULL;if(observed)*observed=NULL;
    uint8_t *vol=malloc((size_t)depth*plane); if(!vol)return -1;
    int bad=0,c=0;
#pragma omp parallel for schedule(dynamic,1) reduction(+:bad)
    for(c=0;c<ny*nx;c++){
        long yc=ctx[2]+(long)(c/nx)*HW_CUBE,xc=ctx[4]+(long)(c%nx)*HW_CUBE;
        Arena_T a=Arena_new();
        for(long block=(first_z/HW_CUBE)*HW_CUBE;block<=last_z;block+=HW_CUBE){
            Arena_Mark mark=Arena_save(a);uint8_t *cube=NULL;
            if(hw_raw_cube(a,raw,1,block,yc,xc,&cube)){
                fprintf(stderr,"[holder mesh] incomplete CT context at %ld,%ld,%ld (including halo)\n",block,yc,xc);bad++;
            }else{
                long lo=block>first_z?block:first_z,hi=block+HW_CUBE<last_z+1?block+HW_CUBE:last_z+1;
                for(long z=lo;z<hi;z++)for(int y=0;y<HW_CUBE;y++)
                    memcpy(vol+(size_t)(z-first_z)*plane+(size_t)(yc-ctx[2]+y)*(size_t)w+(size_t)(xc-ctx[4]),
                           cube+((size_t)(z-block)*HW_CUBE+(size_t)y)*HW_CUBE,HW_CUBE);
            }
            Arena_restore(a,mark);
        }
        Arena_dispose(&a);
    }
    if(bad){free(vol);return -1;}
    if(observed){
        *observed=malloc((size_t)depth*plane);
        if(!*observed){free(vol);return -1;}
        memcpy(*observed,vol,(size_t)depth*plane);
    }
    int z=0;
#pragma omp parallel for schedule(dynamic,1) reduction(+:bad)
    for(z=0;z<depth;z++){
        Arena_T a=Arena_new();uint8_t *mask=ARENA_ALLOC(a,plane);
        if(HolderWall_plane(a,vol+(size_t)z*plane,h,w,p,mask))bad++;
        else memcpy(vol+(size_t)z*plane,mask,plane);
        Arena_dispose(&a);
    }
    if(bad){free(vol);if(observed){free(*observed);*observed=NULL;}return -1;}*out=vol;return 0;
}

/* Read-only adjacent source meshes give a boundary fragment the same local
 * holder evidence as an interior fragment. They are never exported. */
static int hw_mesh_neighbors(Arena_T arena,const char *dump,long zc,long yc,long xc,MeshBinData *context)
{
    MeshBinData *part=ARENA_CALLOC(arena,26,sizeof *part);size_t count=0,nv=0,nf=0;
    memset(context,0,sizeof *context);
    for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++)if(dz || dy || dx){
        long z=zc+(long)dz*HW_CUBE,y=yc+(long)dy*HW_CUBE,x=xc+(long)dx*HW_CUBE;if(z<0 || y<0 || x<0)continue;
        char cube[80],path[2200];snprintf(cube,sizeof cube,"z%05ld_y%05ld_x%05ld",z,y,x);
        snprintf(path,sizeof path,"%s/%s/%s_all_obj/%s_step12_final_all.vmesh",dump,cube,cube,cube);
        if(!hw_exists(path))continue;
        MeshBinData *m=part+count;
        if(MeshBin_read_precise_arena(arena,path,m) || m->nv>(size_t)INT32_MAX-nv ||
           m->nf>SIZE_MAX/(3*sizeof *m->faces)-nf)return -1;
        for(size_t k=0;k<3*m->nf;k++)if(m->faces[k]<0 || (size_t)m->faces[k]>=m->nv)return -1;
        nv+=m->nv;nf+=m->nf;count++;
    }
    context->nv=nv;context->nf=nf;
    context->verts=ARENA_ALLOC(arena,3*nv*sizeof *context->verts);
    context->faces=ARENA_ALLOC(arena,3*nf*sizeof *context->faces);
    size_t vertex=0,face=0;
    for(size_t i=0;i<count;i++){
        const MeshBinData *m=part+i;if(m->nv)memcpy(context->verts+3*vertex,m->verts,3*m->nv*sizeof *m->verts);
        for(size_t k=0;k<3*m->nf;k++)context->faces[3*face+k]=(int32_t)(vertex+(size_t)m->faces[k]);
        vertex+=m->nv;face+=m->nf;
    }
    return 0;
}

/* An immutable overlay: only changed meshes are written. The manifest names
 * originals for unchanged cubes, avoiding copies and preserving vertex IDs.
 * It is published only after every source mesh and CT layer was checked. */
static int hw_mesh_grid(const char *raw, const char *dump, const char *out_dir, const char *manifest,
                        const char *range)
{
    Arena_T arena=Arena_new();const char *error=NULL;int rc=1;
    const JsonValue *m=Json_parse_file(arena,manifest,&error);long ctx[6],box[6];HolderWallParams params;
    FILE *ledger=NULL,*files=NULL,*report=NULL;uint8_t *mask=NULL,*observed=NULL;
    char path[2200],inputs[2200],temporary[2220],report_path[2200],report_temporary[2220];
    size_t meshes=0,kept_meshes=0,empty_meshes=0,changed=0,components=0,rejected=0,partial=0,unknown=0,faces=0,removed=0;
    size_t air_faces=0,sheet_faces=0;int ct_air=0,ct_sheet=0,ct_neighbors=0;
    if(!m || hw_box(m,"bbox_l0_zyx",ctx) || hw_params(Json_object_get(m,"holder_wall"),&params))goto done;
    const JsonValue *air=Json_object_get(Json_object_get(m,"holder_wall"),"mesh_air_rejection");
    if(air){ct_air=Json_as_bool(air,-1);if(ct_air<0)goto done;}
    const JsonValue *sheet=Json_object_get(Json_object_get(m,"holder_wall"),"mesh_smooth_sheet_rejection");
    if(sheet){ct_sheet=Json_as_bool(sheet,-1);if(ct_sheet<0)goto done;if(ct_sheet)ct_air=1;}
    const JsonValue *neighbors=Json_object_get(Json_object_get(m,"holder_wall"),"mesh_neighbor_sheet_context");
    if(neighbors){ct_neighbors=Json_as_bool(neighbors,-1);if(ct_neighbors<0 || (ct_neighbors && !ct_sheet))goto done;}
    const int halo=ct_sheet?HOLDER_SHEET_CONTEXT_HALO:0;
    const char *face_policy=ct_sheet?"original_face_u8_0_keep_1_holder_2_air_3_holder_sheet":"original_face_u8_0_keep_1_holder_2_air";
    if(hw_box(m,"target_bbox_l0_zyx",box))memcpy(box,ctx,sizeof box);
    for(int d=0;d<3;d++)if(box[2*d]<ctx[2*d] || box[2*d+1]>ctx[2*d+1])goto done;
    if(hw_zarr_validate(arena,raw,ctx))goto done;
    long z0=box[0],z1=box[1];
    if(range && (sscanf(range,"%ld:%ld",&z0,&z1)!=2 || z0<box[0] || z1>box[1] || z0>=z1 || z0%HW_CUBE || z1%HW_CUBE))goto done;
    if(z0-halo<ctx[0] || z1+halo>=ctx[1]){fprintf(stderr,"[holder mesh] RAW context must include the z boundaries and requested halo\n");goto done;}
    if(hw_exists(out_dir)){fprintf(stderr,"[holder mesh] output must be a new directory: %s\n",out_dir);goto done;}
    snprintf(inputs,sizeof inputs,"%s/holder_mesh_inputs.json",out_dir);
    if(hw_exists(inputs)){fprintf(stderr,"[holder mesh] complete overlay already exists: %s\n",inputs);goto done;}
    ves_ensure_parent_dir(inputs);
    snprintf(temporary,sizeof temporary,"%s.partial",inputs);files=fopen(temporary,"wb");
    snprintf(path,sizeof path,"%s/holder_mesh_components.csv",out_dir);ledger=fopen(path,"wb");
    if(!files || !ledger)goto done;
    if(fputs("cube,component,first_source_vertex,source_vertices,source_faces,excluded_vertices,unknown_vertices,rejected,removed_faces,air_faces,sheet_faces\n",ledger)<0 ||
       fprintf(files,"{\"schema\":\"holder-mesh-overlay-v2\",\"coverage_bbox_l0_zyx\":[%ld,%ld,%ld,%ld,%ld,%ld],"
           "\"target_bbox_l0_zyx\":[%ld,%ld,%ld,%ld,%ld,%ld],\"dump\":{\"files\":[",
           z0,z1,box[2],box[3],box[4],box[5],box[0],box[1],box[2],box[3],box[4],box[5])<0)goto done;
    for(long zc=z0;zc<z1;zc+=HW_CUBE){
        printf("[orch] stage holder_mesh: classify source components in z%05ld\n",zc);fflush(stdout);
        if(hw_mesh_mask(raw,ctx,zc,halo,&params,&mask,ct_air?&observed:NULL)){
            fprintf(stderr,"[holder mesh] cannot classify complete CT slab z%05ld\n",zc);goto done;
        }
        const long origin[]={zc-halo,ctx[2],ctx[4]};
        const int dim[]={HW_CUBE+1+2*halo,(int)(ctx[3]-ctx[2]),(int)(ctx[5]-ctx[4])};
        for(long yc=box[2];yc<box[3];yc+=HW_CUBE)for(long xc=box[4];xc<box[5];xc+=HW_CUBE){
            char cube[80],source[2200],destination[2200];
            snprintf(cube,sizeof cube,"z%05ld_y%05ld_x%05ld",zc,yc,xc);
            snprintf(source,sizeof source,"%s/%s/%s_all_obj/%s_step12_final_all.vmesh",dump,cube,cube,cube);
            if(!hw_exists(source))continue;
            Arena_T a=Arena_new();MeshBinData mesh={0},context={0};HolderMeshResult result={0};
            int bad=MeshBin_read_precise_arena(a,source,&mesh);
            if(bad)fprintf(stderr,"[holder mesh] cannot read source mesh %s\n",source);
            if(!bad && ct_neighbors){
                Arena_Mark mark=Arena_save(a);HolderMeshResult initial={0};int needs_context=0;
                bad=HolderMesh_filter(a,&mesh,mask,origin,dim,&initial);
                if(!bad)needs_context=initial.partial>0;
                Arena_restore(a,mark);
                if(!bad && needs_context)bad=hw_mesh_neighbors(a,dump,zc,yc,xc,&context);
                if(bad)fprintf(stderr,"[holder mesh] cannot read original neighbouring context: %s\n",source);
            }
            if(!bad && (ct_sheet?HolderMesh_filter_ct_sheet_context(a,&mesh,&context,mask,observed,origin,dim,params.air_max,HOLDER_MESH_AIR_MARGIN_VOX,&result):
                    ct_air?HolderMesh_filter_ct(a,&mesh,mask,observed,origin,dim,params.air_max,HOLDER_MESH_AIR_MARGIN_VOX,&result):
                    HolderMesh_filter(a,&mesh,mask,origin,dim,&result))){
                fprintf(stderr,"[holder mesh] component classification failed: %s\n",source);bad=1;
            }
            const char *selected=source;
            if(!bad && !result.kept_faces){selected=NULL;changed++;empty_meshes++;}
            else if(!bad && result.removed_faces){
                snprintf(destination,sizeof destination,"%s/dump/%s/%s_all_obj/%s_step12_final_all.vmesh",out_dir,cube,cube,cube);
                if(hw_exists(destination)){Arena_dispose(&a);goto done;}
                ves_ensure_parent_dir(destination);
                bad=mesh.uv64?MeshBin_write_uv64(destination,mesh.verts,mesh.nv,result.faces,result.kept_faces,mesh.uv64):
                    MeshBin_write(destination,mesh.verts,mesh.nv,result.faces,result.kept_faces,mesh.uv);
                if(bad)fprintf(stderr,"[holder mesh] cannot write retained source faces: %s\n",destination);
                if(!bad){selected=destination;changed++;}
            }
            if(!bad && result.removed_faces){
                char face_path[2200];snprintf(face_path,sizeof face_path,"%s/face_rejection/%s.u8",out_dir,cube);
                ves_ensure_parent_dir(face_path);FILE *face_log=fopen(face_path,"wb");
                if(!face_log)bad=1;
                else {if(fwrite(result.face_rejection,1,mesh.nf,face_log)!=mesh.nf)bad=1;if(fclose(face_log))bad=1;}
            }
            if(!bad){
                for(size_t k=0;k<result.components;k++){
                    const HolderMeshComponent *c=result.component+k;
                    if(fprintf(ledger,"%s,%zu,%zu,%zu,%zu,%zu,%zu,%d,%zu,%zu,%zu\n",cube,k,c->first_vertex,c->vertices,c->faces,
                        c->excluded_vertices,c->unknown_vertices,c->reject,c->removed_faces,c->air_faces,c->sheet_faces)<0)bad=1;
                }
                if(selected){
                    if(kept_meshes && fputs(",\n",files)<0)bad=1;
                    if(fputs("{\"path\":",files)<0)bad=1;
                    hw_json_str(files,selected);if(fputs("}",files)<0 || ferror(files))bad=1;kept_meshes++;
                }
                meshes++;components+=result.components;rejected+=result.rejected;partial+=result.partial;
                unknown+=result.unknown_vertices;faces+=mesh.nf;removed+=result.removed_faces;air_faces+=result.air_faces;sheet_faces+=result.sheet_faces;
            }
            Arena_dispose(&a);if(bad)goto done;
        }
        free(mask);mask=NULL;free(observed);observed=NULL;
        if(fflush(ledger) || fflush(files))goto done;
        fprintf(stderr,"[holder mesh] through z%05ld: %zu meshes; %zu whole components / %zu faces rejected; %zu mixed components retained\n",
                zc,meshes,rejected,removed,partial);
        printf("[orch] progress %ld/%ld\n",(zc-z0)/HW_CUBE+1,(z1-z0)/HW_CUBE);fflush(stdout);
    }
    if(!meshes || fprintf(files,"]},\"complete\":true,\"original_vertex_ids_preserved\":true,\"partial_components_retained\":%s,"
        "\"face_rejection_policy\":\"%s\",\"face_rejection_directory\":\"face_rejection\"}\n",ct_air?"false":"true",face_policy)<0)goto done;
    if(fclose(files)){files=NULL;goto done;}files=NULL;
    if(fclose(ledger)){ledger=NULL;goto done;}ledger=NULL;
    snprintf(report_path,sizeof report_path,"%s/holder_mesh_report.json",out_dir);
    snprintf(report_temporary,sizeof report_temporary,"%s.partial",report_path);
    report=fopen(report_temporary,"wb");if(!report)goto done;
    if(fprintf(report,"{\"schema\":\"holder-mesh-rejection-v1\",\"complete\":true,\"meshes\":%zu,\"changed_meshes\":%zu,"
        "\"retained_meshes\":%zu,\"empty_meshes\":%zu,\"source_components\":%zu,\"rejected_components\":%zu,\"partial_components_retained\":%zu,\"unknown_vertices_retained\":%zu,"
        "\"source_faces\":%zu,\"removed_faces\":%zu,\"air_faces\":%zu,\"source_vertex_ids_preserved\":true,\"mask_coverage\":\"strict_observed_raw_chunks\","
        "\"face_rejection_policy\":\"%s\",\"mesh_air_margin\":%d,\"mesh_air_threshold\":\"strictly_below_air_max\","
        "\"sheet_faces\":%zu,\"mesh_smooth_sheet_rejection\":%s,\"mesh_context_halo\":%d,\"mesh_neighbor_sheet_context\":%s,"
        "\"mesh_sheet_policy\":\"external_mask_seed_local_CT_plate_80_percent_area_quadratic_sheet_observed_26cube_context_continuation_v4\","
        "\"mesh_sheet_seed_rounds\":%d,"
        "\"mesh_air_scope\":\"holder_intersecting_components_or_observed_air_adjoining_provider_zeros\","
        "\"mesh_air_witnesses\":\"vertices_edge_midpoints_centroid\","
        "\"coverage_bbox_l0_zyx\":[%ld,%ld,%ld,%ld,%ld,%ld],"
        "\"params\":{\"air_max\":%d,\"seal_px\":%d,\"reach_px\":%d,\"wall_px\":%d,\"pred_px\":%d},\"source_dump\":",
        meshes,changed,kept_meshes,empty_meshes,components,rejected,partial,unknown,faces,removed,air_faces,face_policy,ct_air?HOLDER_MESH_AIR_MARGIN_VOX:0,
        sheet_faces,ct_sheet?"true":"false",halo,ct_neighbors?"true":"false",HOLDER_SHEET_SEED_ROUNDS,
        z0,z1,box[2],box[3],box[4],box[5],params.air_max,params.seal_px,params.reach_px,params.wall_px,params.pred_px)<0)goto done;
    hw_json_str(report,dump);fputs(",\"raw\":",report);hw_json_str(report,raw);fputs("}\n",report);
    {int bad=ferror(report);if(fclose(report))bad=1;report=NULL;if(bad)goto done;}
    if(rename(temporary,inputs) || rename(report_temporary,report_path))goto done;rc=0;
done:
    if(files)fclose(files);if(ledger)fclose(ledger);if(report)fclose(report);free(mask);free(observed);Arena_dispose(&arena);return rc;
}

/* End to end on a synthetic 2 x 2-cube grid (one 128-plane layer, 256 x 256 planes): the walled scene of the module
 * selftest, a predicted sheet on the wall (left cubes only) and one on the papyrus (everywhere). The wall sheet must go,
 * the papyrus sheet must stay, the right cubes (no wall sheet) must be hard links of their input, a missing RAW cube
 * must fail the layer, and the JSON string writer must escape a Windows path. Scratch under selftest/. */
static double hw_r(int y, int x)
{
    const double dy = y - 128.0, dx = x - 128.0;
    return sqrt(dy * dy + dx * dx);
}

static int hw_mask_volume(const char *input, const char *output, const char *parameters);

static int hw_tool_selftest(void)
{
    int fail = 0;
    char dir[600], raw[700], pred[700], out[700], png[700], path[900];
    if (ves_selftest_dir(dir, sizeof dir, "holder_wall")) return 1;
    snprintf(raw, sizeof raw, "%s/raw", dir);
    snprintf(pred, sizeof pred, "%s/pred", dir);
    snprintf(out, sizeof out, "%s/out", dir);
    snprintf(png, sizeof png, "%s/png", dir);
    ves_mkdir(raw); ves_mkdir(pred); ves_mkdir(out); ves_mkdir(png);
    const size_t nc = (size_t)HW_CUBE * HW_CUBE * HW_CUBE;
    uint8_t *r = malloc(nc), *p = malloc(nc);
    if (!r || !p) { free(r); free(p); return 1; }
    for (int cy = 0; cy < 2; cy++) {
        for (int cx = 0; cx < 2; cx++) {
            for (int k = 0; k < HW_CUBE; k++) {
                for (int y = 0; y < HW_CUBE; y++) {
                    for (int x = 0; x < HW_CUBE; x++) {
                        const double rr = hw_r(cy * HW_CUBE + y, cx * HW_CUBE + x);
                        const size_t i = ((size_t)k * HW_CUBE + (size_t)y) * HW_CUBE + (size_t)x;
                        r[i] = rr > 120.0 ? 0 : rr > 108.0 ? 50 : rr > 96.0 ? 140 : rr > 84.0 ? 50 : (((int)rr % 8) < 3 ? 140 : 50);
                        p[i] = (uint8_t)(((cx == 0 && fabs(rr - 102.0) < 1.5) || fabs(rr - 60.0) < 1.5) ? 255 : 0);
                    }
                }
            }
            snprintf(path, sizeof path, "%s/z00000_y%05d_x%05d.tif", raw, cy * HW_CUBE, cx * HW_CUBE);
            if (TiffIO_save(path, r, HW_CUBE, HW_CUBE, HW_CUBE)) fail++;
            snprintf(path, sizeof path, "%s/z00000_y%05d_x%05d.tif", pred, cy * HW_CUBE, cx * HW_CUBE);
            if (TiffIO_save(path, p, HW_CUBE, HW_CUBE, HW_CUBE)) fail++;
        }
    }
    HolderWallParams prm;
    HolderWall_defaults(&prm);
    const long box[6] = { 0, HW_CUBE, 0, 2 * HW_CUBE, 0, 2 * HW_CUBE };
    HwLayer rep;
    if (hw_layer(raw, 0, pred, out, png, box, box, 0, &prm, &rep)) { fprintf(stderr, "  holder_wall tool FAIL: layer\n"); fail++; }
    if (rep.changed != 2 || rep.cubes != 4) { fprintf(stderr, "  holder_wall tool FAIL: %lld of %lld cubes changed (want 2 of 4)\n", rep.changed, rep.cubes); fail++; }
    for (int cy = 0; cy < 2 && !fail; cy++) {
        for (int cx = 0; cx < 2; cx++) {
            Arena_T a = Arena_new();
            uint8_t *v = NULL;
            int d = 0, h = 0, w = 0;
            snprintf(path, sizeof path, "%s/z00000_y%05d_x%05d.tif", out, cy * HW_CUBE, cx * HW_CUBE);
            if (TiffIO_load(a, path, &v, &d, &h, &w)) { fprintf(stderr, "  holder_wall tool FAIL: no output %s\n", path); fail++; Arena_dispose(&a); continue; }
            long wall_left = 0, papyrus_lost = 0;
            for (int k = 0; k < HW_CUBE; k++) {
                for (int y = 0; y < HW_CUBE; y++) {
                    for (int x = 0; x < HW_CUBE; x++) {
                        const double rr = hw_r(cy * HW_CUBE + y, cx * HW_CUBE + x);
                        const uint8_t o = v[((size_t)k * HW_CUBE + (size_t)y) * HW_CUBE + (size_t)x];
                        if (fabs(rr - 102.0) < 1.5 && o) wall_left++;
                        if (fabs(rr - 60.0) < 1.5 && !o) papyrus_lost++;
                    }
                }
            }
            if (wall_left) { fprintf(stderr, "  holder_wall tool FAIL: %ld wall-sheet voxels left in %s\n", wall_left, path); fail++; }
            if (papyrus_lost) { fprintf(stderr, "  holder_wall tool FAIL: %ld papyrus-sheet voxels lost in %s\n", papyrus_lost, path); fail++; }
            Arena_dispose(&a);
        }
    }
    /* The qualification CLI classifies multiple complete planes exactly as
     * the grid kernel does, and leaves its RAW input unchanged. */
    {
        const size_t plane = 256u * 256u;
        uint8_t *full = malloc(2 * plane), *expected = malloc(2 * plane);
        char input[900], output[900];
        Arena_T test = Arena_new();
        if (!full || !expected) fail++;
        else {
            for (int z = 0; z < 2; z++) for (int y = 0; y < 256; y++) for (int x = 0; x < 256; x++) {
                double rr = hw_r(y, x);
                full[(size_t)z * plane + (size_t)y * 256u + (size_t)x] =
                    z == 1 ? 140 : (uint8_t)(rr > 120 ? 0 : rr > 108 ? 50 : rr > 96 ? 140 :
                        rr > 84 ? 50 : ((int)rr % 8 < 3 ? 140 : 50));
            }
            for (int z = 0; z < 2; z++)
                fail += HolderWall_plane(test, full + (size_t)z * plane, 256, 256, &prm,
                                          expected + (size_t)z * plane) != 0;
            snprintf(input, sizeof input, "%s/complete_raw.tif", dir);
            snprintf(output, sizeof output, "%s/excluded.tif", dir);
            if (TiffIO_save(input, full, 2, 256, 256) || hw_mask_volume(input, output, NULL)) fail++;
            else {
                uint8_t *got = NULL; int d = 0, h = 0, w = 0;
                if (TiffIO_load(test, output, &got, &d, &h, &w) || d != 2 || h != 256 || w != 256 ||
                    memcmp(got, expected, 2 * plane)) fail++;
                if (TiffIO_load(test, input, &got, &d, &h, &w) || d != 2 || h != 256 || w != 256 ||
                    memcmp(got, full, 2 * plane)) fail++;
                /* No outside mask in plane 1: no pixel is excluded. */
                for (size_t i = plane; i < 2 * plane; i++) if (expected[i]) { fail++; break; }
                if (!expected[128u * 256u + 230u] || expected[128u * 256u + 188u]) fail++;
            }
            snprintf(input, sizeof input, "%s/not_present.tif", dir);
            if (!hw_mask_volume(input, output, NULL)) fail++;
        }
        Arena_dispose(&test); free(full); free(expected);
    }
    /* The strict uncompressed acquisition-cache path is byte-equivalent to
     * TIFF input. Missing, short, or overlong chunks cannot become air. */
    {
        char cache[800], cleaned[800], chunk[1000], meta[1000];
        Arena_T test = Arena_new();
        snprintf(cache, sizeof cache, "%s/raw.zarr/0", dir);
        snprintf(cleaned, sizeof cleaned, "%s/zarr_out", dir); ves_mkdir(cleaned);
        snprintf(meta, sizeof meta, "%s/.zarray", cache); ves_ensure_parent_dir(meta);
        FILE *mf = fopen(meta, "wb");
        if (!mf) fail++;
        else { fputs("{\"zarr_format\":2,\"dtype\":\"|u1\",\"chunks\":[128,128,128],\"shape\":[128,256,256],\"compressor\":null,\"filters\":null,\"order\":\"C\",\"dimension_separator\":\"/\"}", mf); fclose(mf); }
        for (int cy = 0; cy < 2; cy++) for (int cx = 0; cx < 2; cx++) {
            uint8_t *data = NULL;
            if (hw_raw_cube(test, raw, 0, 0, cy * HW_CUBE, cx * HW_CUBE, &data)) { fail++; continue; }
            snprintf(chunk, sizeof chunk, "%s/0/%d/%d", cache, cy, cx); ves_ensure_parent_dir(chunk);
            FILE *cf = fopen(chunk, "wb");
            if (!cf) fail++;
            else { if (fwrite(data, 1, nc, cf) != nc) fail++; if (fclose(cf)) fail++; }
        }
        if (hw_zarr_validate(test, cache, box) || hw_layer(cache, 1, pred, cleaned, NULL, box, box, 0, &prm, &rep)) fail++;
        else for (int cy = 0; cy < 2; cy++) for (int cx = 0; cx < 2; cx++) {
            uint8_t *tiff = NULL, *zarr = NULL;
            if (hw_raw_cube(test, out, 0, 0, cy * HW_CUBE, cx * HW_CUBE, &tiff) ||
                hw_raw_cube(test, cleaned, 0, 0, cy * HW_CUBE, cx * HW_CUBE, &zarr) || memcmp(tiff, zarr, nc)) fail++;
        }
        /* Whole-component rejection runs before inventory. It keeps source
         * vertex IDs, leaves mixed components intact, and requires observed
         * CT at the mesh's upper slab boundary. */
        {
            char dump[900], overlay[900], manifest[900], source[1100], destination[1200];
            snprintf(dump,sizeof dump,"%s/mesh_source",dir);
            snprintf(overlay,sizeof overlay,"%s/mesh_overlay",dir);
            snprintf(manifest,sizeof manifest,"%s/mesh_manifest.json",dir);
            mf=fopen(meta,"wb");
            if(!mf)fail++;
            else { fputs("{\"zarr_format\":2,\"dtype\":\"|u1\",\"chunks\":[128,128,128],\"shape\":[256,256,256],\"compressor\":null,\"filters\":null,\"order\":\"C\",\"dimension_separator\":\"/\"}",mf);fclose(mf); }
            for(int cy=0;cy<2;cy++)for(int cx=0;cx<2;cx++){
                uint8_t *data=NULL;
                if(hw_raw_cube(test,raw,0,0,cy*HW_CUBE,cx*HW_CUBE,&data)){fail++;continue;}
                snprintf(chunk,sizeof chunk,"%s/1/%d/%d",cache,cy,cx);ves_ensure_parent_dir(chunk);
                FILE *cf=fopen(chunk,"wb");
                if(!cf)fail++;else {if(fwrite(data,1,nc,cf)!=nc)fail++;if(fclose(cf))fail++;}
            }
            mf=fopen(manifest,"wb");
            if(!mf)fail++;
            else {fputs("{\"bbox_l0_zyx\":[0,256,0,256,0,256],\"target_bbox_l0_zyx\":[0,128,0,256,0,256]}",mf);fclose(mf);}
            const float xyz[]={127,128,26, 128,128,26, 127,129,26,
                                64,128,68, 65,128,68, 64,129,68,
                                64,130,26, 65,130,26, 64,130,68};
            const int32_t tri[]={0,1,2,3,4,5,6,7,8};
            const float only_holder[]={64,128,230,65,128,230,64,129,230};
            snprintf(destination,sizeof destination,"%s/z00000_y00128_x00128/z00000_y00128_x00128_all_obj/z00000_y00128_x00128_step12_final_all.vmesh",dump);
            ves_ensure_parent_dir(destination);if(MeshBin_write(destination,only_holder,3,tri,1,NULL))fail++;
            snprintf(source,sizeof source,"%s/z00000_y00128_x00000/z00000_y00128_x00000_all_obj/z00000_y00128_x00000_step12_final_all.vmesh",dump);
            ves_ensure_parent_dir(source);
            if(MeshBin_write(source,xyz,9,tri,3,NULL) || hw_mesh_grid(cache,dump,overlay,manifest,NULL))fail++;
            else {
                MeshBinData original={0},filtered={0};
                snprintf(destination,sizeof destination,"%s/dump/z00000_y00128_x00000/z00000_y00128_x00000_all_obj/z00000_y00128_x00000_step12_final_all.vmesh",overlay);
                if(MeshBin_read_precise_arena(test,source,&original) || MeshBin_read_precise_arena(test,destination,&filtered) ||
                   original.nv!=9 || original.nf!=3 || filtered.nv!=9 || filtered.nf!=2 ||
                   memcmp(original.verts,xyz,sizeof xyz) || memcmp(original.faces,tri,sizeof tri) ||
                   memcmp(filtered.verts,xyz,sizeof xyz) || memcmp(filtered.faces,tri+3,6*sizeof *tri))fail++;
                snprintf(destination,sizeof destination,"%s/holder_mesh_report.json",overlay);
                const char *error=NULL;const JsonValue *report=Json_parse_file(test,destination,&error);
                if(!report || Json_as_long(Json_object_get(report,"rejected_components"),-1)!=2 ||
                   Json_as_long(Json_object_get(report,"empty_meshes"),-1)!=1 ||
                   Json_as_long(Json_object_get(report,"retained_meshes"),-1)!=1 ||
                   Json_as_long(Json_object_get(report,"partial_components_retained"),-1)!=1)fail++;
                snprintf(destination,sizeof destination,"%s/dump/z00000_y00128_x00128/z00000_y00128_x00128_all_obj/z00000_y00128_x00128_step12_final_all.vmesh",overlay);
                if(hw_exists(destination))fail++;
                if(!hw_mesh_grid(cache,dump,overlay,manifest,NULL))fail++; /* no overwrite */
                snprintf(destination,sizeof destination,"%s/holder_mesh_inputs.json",overlay);
                const JsonValue *inputs=Json_parse_file(test,destination,&error);
                const JsonValue *file_list=Json_object_get(Json_object_get(inputs,"dump"),"files");
                const char *selected=Json_as_string(Json_object_get(Json_array_get(file_list,0),"path"));
                if(Json_array_len(file_list)!=1 || !selected || !MeshBin_looks_complete(selected))fail++;
            }
            /* The opt-in air pass writes reasons in ORIGINAL face order. */
            {
                float extended[36];int32_t extended_tri[15];
                const float empty[]={64,140,90,65,140,90,64,141,90};const int32_t extra_tri[]={8,9,10,9,10,11};
                uint8_t *air_data=NULL;
                if(hw_raw_cube(test,cache,1,0,128,0,&air_data))fail++;
                else {
                    for(int z=60;z<=70;z++)for(int y=8;y<=20;y++)for(int x=84;x<=96;x++)
                        air_data[((size_t)z*HW_CUBE+(size_t)y)*HW_CUBE+(size_t)x]=0;
                    snprintf(chunk,sizeof chunk,"%s/0/1/0",cache);FILE *fixture=fopen(chunk,"wb");
                    if(!fixture)fail++;else {if(fwrite(air_data,1,nc,fixture)!=nc)fail++;if(fclose(fixture))fail++;}
                }
                memcpy(extended,xyz,sizeof xyz);memcpy(extended+27,empty,sizeof empty);
                memcpy(extended_tri,tri,sizeof tri);memcpy(extended_tri+9,extra_tri,sizeof extra_tri);
                if(MeshBin_write(source,extended,12,extended_tri,5,NULL))fail++;
                mf=fopen(manifest,"wb");if(!mf)fail++;
                else {fputs("{\"bbox_l0_zyx\":[0,256,0,256,0,256],\"target_bbox_l0_zyx\":[0,128,0,256,0,256],\"holder_wall\":{\"mesh_air_rejection\":true}}",mf);fclose(mf);}
                snprintf(overlay,sizeof overlay,"%s/mesh_air_overlay",dir);
                if(hw_mesh_grid(cache,dump,overlay,manifest,NULL))fail++;
                else {
                    snprintf(destination,sizeof destination,"%s/face_rejection/z00000_y00128_x00000.u8",overlay);
                    uint8_t why[5]={0};FILE *proof=fopen(destination,"rb");
                    if(!proof)fail++;
                    /* Both long bridges cross observed air; the real papyrus
                     * triangle at faces[1] stays byte-for-byte unchanged. */
                    else {if(fread(why,1,5,proof)!=5 || fgetc(proof)!=EOF || why[0]!=1 || why[1] || why[2]!=2 || why[3]!=2 || why[4]!=2)fail++;fclose(proof);}
                    snprintf(destination,sizeof destination,"%s/dump/z00000_y00128_x00000/z00000_y00128_x00000_all_obj/z00000_y00128_x00000_step12_final_all.vmesh",overlay);
                    MeshBinData paper={0};
                    if(MeshBin_read_precise_arena(test,destination,&paper) || paper.nv!=12 || paper.nf!=1 ||
                       memcmp(paper.verts,extended,sizeof extended) || memcmp(paper.faces,tri+3,3*sizeof *tri))fail++;
                    snprintf(destination,sizeof destination,"%s/holder_mesh_report.json",overlay);
                    const char *error=NULL;const JsonValue *receipt=Json_parse_file(test,destination,&error);
                    if(!receipt || Json_member_long(receipt,"air_faces",-1)!=3 || Json_member_long(receipt,"mesh_air_margin",-1)!=HOLDER_MESH_AIR_MARGIN_VOX)fail++;
                }
            }
            snprintf(chunk,sizeof chunk,"%s/1/1/1",cache);ves_unlink(chunk);
            snprintf(overlay,sizeof overlay,"%s/mesh_missing_context",dir);
            if(!hw_mesh_grid(cache,dump,overlay,manifest,NULL))fail++;
            snprintf(destination,sizeof destination,"%s/holder_mesh_inputs.json",overlay);if(hw_exists(destination))fail++;
            snprintf(destination,sizeof destination,"%s/holder_mesh_report.json",overlay);if(hw_exists(destination))fail++;
        }
        snprintf(chunk, sizeof chunk, "%s/0/1/1", cache);
        uint8_t *data = NULL;
        FILE *cf = fopen(chunk, "ab"); if (cf) { fputc(0, cf); fclose(cf); } else fail++;
        if (!hw_raw_cube(test, cache, 1, 0, 128, 128, &data)) fail++;
        cf = fopen(chunk, "wb"); if (cf) { fputc(0, cf); fclose(cf); } else fail++;
        if (!hw_raw_cube(test, cache, 1, 0, 128, 128, &data)) fail++;
        ves_unlink(chunk);
        if (!hw_raw_cube(test, cache, 1, 0, 128, 128, &data)) fail++;
        mf = fopen(meta, "wb");
        if (mf) { fputs("{\"dtype\":\"|u1\",\"chunks\":[128,128,128],\"shape\":[128,256,256],\"compressor\":{\"id\":\"zlib\"},\"filters\":null,\"order\":\"C\",\"dimension_separator\":\"/\"}", mf); fclose(mf); }
        else fail++;
        if (!hw_zarr_validate(test, cache, box)) fail++;
        HolderWallParams custom; const char *error = NULL;
        const JsonValue *params = Json_parse(test, "{\"seal_px\":8,\"reach_px\":48}", &error);
        if (hw_params(params, &custom) || custom.seal_px != 8 || custom.reach_px != 48 || custom.air_max != prm.air_max) fail++;
        if (!hw_params(Json_parse(test, "{\"air_max\":300}", &error), &custom) ||
            !hw_params(Json_parse(test, "{\"reach_px\":0}", &error), &custom) ||
            !hw_params(Json_parse(test, "[]", &error), &custom)) fail++;
        Arena_dispose(&test);
    }
    /* a missing RAW cube fails the layer instead of reading as mask */
    snprintf(path, sizeof path, "%s/z00000_y00128_x00128.tif", raw);
    ves_unlink(path);
    snprintf(path, sizeof path, "%s/out2", dir);
    ves_mkdir(path);
    if (!hw_layer(raw, 0, pred, path, NULL, box, box, 0, &prm, &rep)) { fprintf(stderr, "  holder_wall tool FAIL: a missing RAW cube was accepted\n"); fail++; }
    /* the report's strings: a Windows path stays valid JSON */
    snprintf(path, sizeof path, "%s/s.json", dir);
    FILE *f = fopen(path, "wb");
    if (f) { fputs("{\"p\": ", f); hw_json_str(f, "C:\\vesuvius\\a \"b\""); fputs("}", f); fclose(f); }
    Arena_T a = Arena_new();
    const char *err = NULL;
    const JsonValue *js = Json_parse_file(a, path, &err);
    const char *back = js ? Json_as_string(Json_object_get(js, "p")) : NULL;
    if (!back || strcmp(back, "C:\\vesuvius\\a \"b\"")) { fprintf(stderr, "  holder_wall tool FAIL: JSON string escaping\n"); fail++; }
    Arena_dispose(&a);
    free(r);
    free(p);
    fprintf(stderr, "[selftest] holder_wall tool: %d failure(s)\n", fail);
    if (!fail) ves_selftest_clean(dir);
    return fail;
}

/* The same classifier as the grid stage, exposed for CT qualification and
 * pre-assembly checks. The input must contain complete transverse context;
 * an arbitrary crop's edge is not evidence of the provider's outside mask. */
static int hw_mask_volume(const char *input, const char *output, const char *parameters)
{
    Arena_T arena = Arena_new();
    uint8_t *raw = NULL;
    int d = 0, h = 0, w = 0, rc = 1;
    HolderWallParams params;
    const char *error = NULL;
    const JsonValue *config = parameters ? Json_parse_file(arena, parameters, &error) : NULL;
    if ((parameters && !config) || hw_params(config, &params)) goto done;
    if (TiffIO_load(arena, input, &raw, &d, &h, &w) || d <= 0 || h <= 0 || w <= 0) {
        fprintf(stderr, "[holder_wall] cannot read RAW volume %s\n", input);
        goto done;
    }
    const size_t plane = (size_t)h * (size_t)w;
    if (plane > SIZE_MAX / (size_t)d) goto done;
    uint8_t *mask = ARENA_ALLOC(arena, plane * (size_t)d);
    for (int z = 0; z < d; z++) {
        if (HolderWall_plane(arena, raw + (size_t)z * plane, h, w,
                             &params, mask + (size_t)z * plane)) goto done;
    }
    if (TiffIO_save(output, mask, d, h, w)) {
        fprintf(stderr, "[holder_wall] cannot write mask %s\n", output);
        goto done;
    }
    fprintf(stderr, "[holder_wall] classified %d complete RAW planes (%d x %d); 1 = excluded\n", d, h, w);
    rc = 0;
done:
    Arena_dispose(&arena);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) {
        int f = HolderWall_selftest();
        f += HolderMesh_selftest();
        f += hw_tool_selftest();
        return f ? 3 : 0;
    }
    if ((argc == 6 || argc == 7) && strcmp(argv[1], "--mesh-zarr") == 0)
        return hw_mesh_grid(argv[2],argv[3],argv[4],argv[5],argc==7?argv[6]:NULL);
    if ((argc == 4 || argc == 5) && strcmp(argv[1], "--mask") == 0)
        return hw_mask_volume(argv[2], argv[3], argc == 5 ? argv[4] : NULL);
    const int raw_zarr = argc > 1 && strcmp(argv[1], "--zarr") == 0;
    if (raw_zarr) { argc--; argv++; }
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "usage: holder_wall <cubes_RAW dir> <cubes_PRED dir> <out cubes_PRED dir> <grid manifest.json> [z0:z1]\n"
                        "       holder_wall --zarr <RAW level dir> <cubes_PRED dir> <out cubes_PRED dir> <grid manifest.json> [z0:z1]\n"
                        "       holder_wall --mesh-zarr <RAW level dir> <mesh dump dir> <new overlay dir> <grid manifest.json> [z0:z1]\n"
                        "       holder_wall --mask <complete RAW planes.tif> <excluded mask.tif> [parameters.json]\n"
                        "       holder_wall --selftest\n");
        return 2;
    }
    const char *raw_dir = argv[1], *pred_dir = argv[2], *out_dir = argv[3], *manifest = argv[4];
    Arena_T arena = Arena_new();
    const char *err = NULL;
    const JsonValue *m = Json_parse_file(arena, manifest, &err);
    long ctx[6], box[6];
    if (!m || hw_box(m, "bbox_l0_zyx", ctx)) {
        fprintf(stderr, "[holder_wall] %s: no bbox_l0_zyx (%s)\n", manifest, err ? err : "bad box");
        return 2;
    }
    if (hw_box(m, "target_bbox_l0_zyx", box)) memcpy(box, ctx, sizeof box);
    for (int i = 0; i < 3; i++)
        if (box[2 * i] < ctx[2 * i] || box[2 * i + 1] > ctx[2 * i + 1]) { fprintf(stderr, "[holder_wall] box outside the context\n"); return 2; }
    if (raw_zarr && hw_zarr_validate(arena, raw_dir, ctx)) return 2;
    long z0 = box[0], z1 = box[1];
    if (argc == 6 && (sscanf(argv[5], "%ld:%ld", &z0, &z1) != 2 || z0 < box[0] || z1 > box[1] || z0 >= z1 ||
                      z0 % HW_CUBE || z1 % HW_CUBE)) {
        fprintf(stderr, "[holder_wall] bad layer range %s (128-aligned, inside z %ld-%ld)\n", argv[5], box[0], box[1]);
        return 2;
    }
    char root[2048], layers[2100], png[2100], report[2100];
    if (hw_parent(out_dir, root)) return 2;
    snprintf(layers, sizeof layers, "%s/holder_wall_layers", root);
    snprintf(png, sizeof png, "%s/holder_wall_png", root);
    snprintf(report, sizeof report, "%s/holder_wall_report.json", root);
    ves_mkdir(root);
    ves_mkdir(out_dir);
    ves_mkdir(layers);
    ves_mkdir(png);
    {   /* the grid's present.json travels with the predictions */
        char a[2100], b[2100];
        snprintf(a, sizeof a, "%s/present.json", pred_dir);
        snprintf(b, sizeof b, "%s/present.json", out_dir);
        if (hw_exists(a) && !hw_exists(b) && hw_link_or_copy(a, b)) { fprintf(stderr, "[holder_wall] present.json not copied\n"); return 1; }
    }
    HolderWallParams p;
    if (hw_params(Json_object_get(m, "holder_wall"), &p)) return 2;
    const size_t n_layers = (size_t)((z1 - z0) / HW_CUBE);
    HwLayer *rep = ARENA_CALLOC(arena, n_layers, sizeof *rep);
    long long tot_pred = 0, tot_rem = 0, tot_cubes = 0, tot_changed = 0;
    int rc = 0;
    for (size_t li = 0; li < n_layers; li++) {
        const long zc = z0 + (long)li * HW_CUBE;
        char done[2200];
        snprintf(done, sizeof done, "%s/z%05ld.done", layers, zc);
        if (hw_exists(done)) {
            FILE *f = fopen(done, "rb");
            if (f) {
                if (fscanf(f, "%lld %lld %lld %lld %lf", &rep[li].pred_vox, &rep[li].removed_vox, &rep[li].cubes, &rep[li].changed,
                           &rep[li].seconds) != 5) memset(&rep[li], 0, sizeof rep[li]);
                fclose(f);
            }
            rep[li].z = zc;
        } else {
            if (hw_layer(raw_dir, raw_zarr, pred_dir, out_dir, png, ctx, box, zc, &p, &rep[li])) {
                fprintf(stderr, "[holder_wall] layer z%05ld failed\n", zc);
                rc = 1;
                break;
            }
            FILE *f = fopen(done, "wb");
            if (!f || fprintf(f, "%lld %lld %lld %lld %.1f\n", rep[li].pred_vox, rep[li].removed_vox, rep[li].cubes, rep[li].changed,
                              rep[li].seconds) < 0 || fclose(f)) { rc = 1; break; }
        }
        tot_pred += rep[li].pred_vox;
        tot_rem += rep[li].removed_vox;
        tot_cubes += rep[li].cubes;
        tot_changed += rep[li].changed;
        fprintf(stderr, "[holder_wall] z%05ld: %lld of %lld predicted voxels removed (%.3f%%), %lld of %lld cubes changed\n", zc,
                rep[li].removed_vox, rep[li].pred_vox, rep[li].pred_vox ? 100.0 * (double)rep[li].removed_vox / (double)rep[li].pred_vox : 0.0,
                rep[li].changed, rep[li].cubes);
        printf("[orch] progress %zu/%zu\n", li + 1, n_layers);
        fflush(stdout);
    }
    FILE *f = fopen(report, "wb");
    if (f) {
        fprintf(f, "{\n \"schema\": \"holder-wall-v1\",\n \"raw\": ");
        hw_json_str(f, raw_dir);
        fprintf(f, ",\n \"raw_format\": \"%s\",\n \"pred\": ", raw_zarr ? "zarr-u8-uncompressed-strict" : "tiff-cubes");
        hw_json_str(f, pred_dir);
        fprintf(f, ",\n \"out\": ");
        hw_json_str(f, out_dir);
        fprintf(f, ",\n");
        fprintf(f, " \"context_l0_zyx\": [%ld, %ld, %ld, %ld, %ld, %ld],\n \"box_l0_zyx\": [%ld, %ld, %ld, %ld, %ld, %ld],\n",
                ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], ctx[5], box[0], box[1], box[2], box[3], box[4], box[5]);
        fprintf(f, " \"params\": {\"air_max\": %d, \"seal_px\": %d, \"reach_px\": %d, \"wall_px\": %d, \"pred_px\": %d},\n",
                p.air_max, p.seal_px, p.reach_px, p.wall_px, p.pred_px);
        fprintf(f, " \"complete\": %s,\n \"predicted_voxels\": %lld,\n \"removed_voxels\": %lld,\n \"cubes\": %lld,\n \"cubes_changed\": %lld,\n \"layers\": [\n",
                rc ? "false" : "true", tot_pred, tot_rem, tot_cubes, tot_changed);
        for (size_t li = 0; li < n_layers; li++)
            fprintf(f, "  {\"z\": %lld, \"predicted\": %lld, \"removed\": %lld, \"cubes\": %lld, \"changed\": %lld, \"seconds\": %.1f}%s\n",
                    rep[li].z, rep[li].pred_vox, rep[li].removed_vox, rep[li].cubes, rep[li].changed, rep[li].seconds,
                    li + 1 < n_layers ? "," : "");
        fprintf(f, " ]\n}\n");
        fclose(f);
    }
    fprintf(stderr, "[holder_wall] %s: %lld of %lld predicted voxels removed in %lld of %lld cubes; report %s\n", rc ? "FAILED" : "done",
            tot_rem, tot_pred, tot_changed, tot_cubes, report);
    Arena_dispose(&arena);
    return rc;
}
