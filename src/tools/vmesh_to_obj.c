/* vmesh_to_obj.c -- a VMESH (VESMESH1, src/common/mesh_bin) as a text OBJ, for looking at a mesh.
 *
 * The user, 2026-10-25: VMESH is the meshes' only export; "if we need to look at a specific OBJ ... a VMESH to OBJ
 * conversion tool".  The default output is the OBJ the mesher's dump wrote beside each VMESH until then (byte for
 * byte, for a mesh without UVs): per-vertex colour by CONNECTED COMPONENT (src/common/cc_color, saturation 0.75,
 * ObjIO_write_per_vertex_color), vertices as stored ((z, y, x), this codebase's OBJ convention).  A VMESH with UVs
 * (assembly outputs) adds vt lines and f a/a b/b c/c faces.
 *
 *   vmesh_to_obj <in.vmesh> [out.obj] [--plain] [--force]
 *   vmesh_to_obj --selftest
 *
 *   out.obj   default: <in> with .obj in place of .vmesh, beside it
 *   --plain   no colours (v and f lines only; with UVs v, vt and f)
 *   --force   replace an existing out.obj (default: refuse)
 *
 * Exit: 0 ok / selftest pass, 1 IO error, 2 usage error, 3 selftest fail.
 */
#include "../common/ves_platform.h"
#include "../common/mesh_bin.h"
#include "../common/obj_io.h"
#include "../common/cc_color.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VTO_PATH 2048
#define VTO_CC_SAT 0.75   /* the saturation common/dump_obj.c used for the combined all.obj */

/* <in> with .obj in place of a trailing .vmesh (else .obj appended).  0 on success. */
static int vto_out_path(const char *in, char *out, size_t cap)
{
    size_t n = strlen(in);
    const char *ext = ".vmesh";
    size_t ne = strlen(ext);
    size_t stem = (n > ne && strcmp(in + n - ne, ext) == 0) ? n - ne : n;
    int k = snprintf(out, cap, "%.*s.obj", (int)stem, in);
    return (k < 0 || (size_t)k >= cap) ? -1 : 0;
}

static int vto_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;
    fclose(f);
    return 1;
}

/* v (with colours unless NULL), vt, f a/a b/b c/c: the UV-carrying form, in ObjIO's number formats. */
static int vto_write_uv(const char *path, const MeshBinData *m, const float *colors)
{
    FILE *f = fopen(path, "w");
    if (f == NULL) return -1;
    int bad = 0;
    for (size_t i = 0; i < m->nv && !bad; i++) {
        if (colors != NULL)
            bad = fprintf(f, "v %.6f %.6f %.6f %.4f %.4f %.4f\n", (double)m->verts[i * 3 + 0],
                          (double)m->verts[i * 3 + 1], (double)m->verts[i * 3 + 2], (double)colors[i * 3 + 0],
                          (double)colors[i * 3 + 1], (double)colors[i * 3 + 2]) < 0;
        else
            bad = fprintf(f, "v %.6f %.6f %.6f\n", (double)m->verts[i * 3 + 0], (double)m->verts[i * 3 + 1],
                          (double)m->verts[i * 3 + 2]) < 0;
    }
    for (size_t i = 0; i < m->nv && !bad; i++)
        bad = fprintf(f, "vt %.9g %.9g\n", MeshBin_uv(m, i * 2 + 0), MeshBin_uv(m, i * 2 + 1)) < 0;
    for (size_t i = 0; i < m->nf && !bad; i++) {
        int a = m->faces[i * 3 + 0] + 1, b = m->faces[i * 3 + 1] + 1, c = m->faces[i * 3 + 2] + 1;
        bad = fprintf(f, "f %d/%d %d/%d %d/%d\n", a, a, b, b, c, c) < 0;
    }
    if (fclose(f) != 0) bad = 1;
    return bad ? -1 : 0;
}

/* in -> out (written as <out>.partial, then renamed).  0 ok, 1 IO error, 2 refused (out exists). */
static int vto_convert(const char *in, const char *out, int plain, int force, size_t *n_comp)
{
    char part[VTO_PATH + 16];
    MeshBinData m;
    float *colors = NULL;
    int rc = 1;
    *n_comp = 0;
    memset(&m, 0, sizeof m);
    if (!force && vto_exists(out)) {
        fprintf(stderr, "vmesh_to_obj: %s exists (--force replaces it)\n", out);
        return 2;
    }
    if (snprintf(part, sizeof part, "%s.partial", out) >= (int)sizeof part) return 1;
    if (MeshBin_read_precise_malloc(in, &m) != 0) {
        fprintf(stderr, "vmesh_to_obj: cannot read %s as a VMESH\n", in);
        return 1;
    }
    if (!plain) {
        CCColorOpts o;
        colors = (float *)malloc(m.nv * 3 * sizeof(float));
        if (colors == NULL) goto done;
        CCColor_default_opts(&o);
        o.sat = VTO_CC_SAT;
        *n_comp = CCColor_compute(m.nv, m.faces, m.nf, &o, colors, NULL);
    }
    if (m.uv == NULL && m.uv64 == NULL) {
        if ((colors != NULL ? ObjIO_write_per_vertex_color(part, m.verts, m.nv, m.faces, m.nf, colors)
                            : ObjIO_write(part, m.verts, m.nv, m.faces, m.nf)) != 0)
            goto done;
    } else if (vto_write_uv(part, &m, colors) != 0) {
        goto done;
    }
    if (force) remove(out);
    if (rename(part, out) != 0) {
        fprintf(stderr, "vmesh_to_obj: cannot rename %s to %s\n", part, out);
        goto done;
    }
    rc = 0;
done:
    if (rc != 0) remove(part);
    free(colors);
    free(m.verts); free(m.faces); free(m.uv); free(m.uv64);
    return rc;
}

/* ---------------------------------------------------------------- selftest */

/* 1 when the two files hold the same bytes. */
static int vto_same_bytes(const char *a, const char *b)
{
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = fa != NULL && fb != NULL;
    while (same) {
        int ca = fgetc(fa), cb = fgetc(fb);
        if (ca != cb) same = 0;
        if (ca == EOF || cb == EOF) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

static size_t vto_count_prefix(const char *path, const char *prefix)
{
    char line[512];
    size_t n = 0, np = strlen(prefix);
    FILE *f = fopen(path, "r");
    if (f == NULL) return 0;
    while (fgets(line, (int)sizeof line, f) != NULL)
        if (strncmp(line, prefix, np) == 0) n++;
    fclose(f);
    return n;
}

static int vto_selftest(void)
{
    /* two components: a triangle, and two triangles sharing an edge (z, y, x world voxels) */
    static const float V[21] = {7808.5f, 2048.25f, 2560.125f,  7809.5f, 2048.25f, 2560.125f,  7808.5f, 2049.25f, 2560.125f,
                                7900.0f, 2100.0f, 2600.0f,  7901.0f, 2100.0f, 2600.0f,  7900.0f, 2101.0f, 2600.0f,
                                7901.0f, 2101.0f, 2600.5f};
    static const int32_t F[9] = {0, 1, 2,  3, 4, 5,  4, 6, 5};
    static const float UV[14] = {0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 1.f, 1.f, 0.5f, 0.25f, 0.f, 0.5f, 0.75f, 0.75f};
    static const int32_t F1[3] = {0, 1, 2};
    char dir[512], vm[VTO_PATH], obj[VTO_PATH], want[VTO_PATH], vm_uv[VTO_PATH], obj_uv[VTO_PATH], bad[VTO_PATH];
    float colors[21];
    size_t nc = 0;
    int fails = 0;
    if (ves_selftest_dir(dir, sizeof dir, "vmesh_to_obj") != 0) return 1;
    snprintf(vm, sizeof vm, "%s/z07808_y02048_x02560_step12_final_all.vmesh", dir);
    snprintf(want, sizeof want, "%s/want.obj", dir);
    snprintf(vm_uv, sizeof vm_uv, "%s/uv.vmesh", dir);
    snprintf(bad, sizeof bad, "%s/bad.vmesh", dir);

    /* the default path: .vmesh -> .obj beside it; anything else gets .obj appended */
    fails += vto_out_path(vm, obj, sizeof obj) != 0 || strcmp(obj + strlen(obj) - 4, ".obj") != 0 ||
             strstr(obj, "_all.obj") == NULL;
    {
        char p[64];
        fails += vto_out_path("x", p, sizeof p) != 0 || strcmp(p, "x.obj") != 0;
    }
    /* default = the mesher's old combined OBJ, byte for byte */
    fails += MeshBin_write(vm, V, 7, F, 3, NULL) != 0;
    {
        CCColorOpts o;
        CCColor_default_opts(&o);
        o.sat = VTO_CC_SAT;
        fails += CCColor_compute(7, F, 3, &o, colors, NULL) != 2;
        fails += ObjIO_write_per_vertex_color(want, V, 7, F, 3, colors) != 0;
    }
    fails += vto_convert(vm, obj, 0, 0, &nc) != 0 || nc != 2 || !vto_same_bytes(obj, want);
    /* never replaced without --force; --plain = ObjIO_write */
    fails += vto_convert(vm, obj, 1, 0, &nc) != 2 || !vto_same_bytes(obj, want);
    fails += ObjIO_write(want, V, 7, F, 3) != 0 || vto_convert(vm, obj, 1, 1, &nc) != 0 || !vto_same_bytes(obj, want);
    /* UVs: vt lines and f a/a b/b c/c */
    fails += MeshBin_write(vm_uv, V, 7, F1, 1, UV) != 0;
    fails += vto_out_path(vm_uv, obj_uv, sizeof obj_uv) != 0 || vto_convert(vm_uv, obj_uv, 0, 0, &nc) != 0 ||
             vto_count_prefix(obj_uv, "vt ") != 7 || vto_count_prefix(obj_uv, "f 1/1 2/2 3/3") != 1 ||
             vto_count_prefix(obj_uv, "v ") != 7;
    /* a truncated VMESH is refused, and leaves no output */
    {
        FILE *f = fopen(bad, "wb");
        if (f != NULL) { fwrite("VESMESH1", 1, 8, f); fclose(f); }
        snprintf(obj_uv, sizeof obj_uv, "%s/bad.obj", dir);
        fails += vto_convert(bad, obj_uv, 0, 0, &nc) != 1 || vto_exists(obj_uv);
    }
    fprintf(stderr, "[selftest] vmesh_to_obj: default = the dump's CC-coloured all.obj byte for byte; --plain; "
                    "no overwrite without --force; UVs; truncated input refused -> %s\n", fails ? "FAIL" : "ok");
    if (!fails) ves_selftest_clean(dir);
    fprintf(stderr, "=== vmesh_to_obj selftest %s (%d failure%s) ===\n", fails ? "FAILED" : "PASSED", fails,
            fails == 1 ? "" : "s");
    return fails ? 3 : 0;
}

int main(int argc, char **argv)
{
    const char *in = NULL, *out = NULL;
    char out_buf[VTO_PATH];
    int plain = 0, force = 0;
    size_t nc = 0;
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) return vto_selftest();
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--plain") == 0) plain = 1;
        else if (strcmp(argv[i], "--force") == 0) force = 1;
        else if (argv[i][0] == '-' && argv[i][1] == '-') { in = NULL; break; }
        else if (in == NULL) in = argv[i];
        else if (out == NULL) out = argv[i];
        else { in = NULL; break; }
    }
    if (in == NULL) {
        fprintf(stderr, "usage: vmesh_to_obj <in.vmesh> [out.obj] [--plain] [--force]\n"
                        "       vmesh_to_obj --selftest\n");
        return 2;
    }
    if (out == NULL) {
        if (vto_out_path(in, out_buf, sizeof out_buf) != 0) return 2;
        out = out_buf;
    }
    int rc = vto_convert(in, out, plain, force, &nc);
    if (rc == 0)
        fprintf(stderr, "vmesh_to_obj: %s -> %s%s\n", in, out, plain ? " (plain)" : "");
    return rc;
}
