#include "mesh_pile.h"
#include "ves_platform.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#endif

static int mp_join(char *out, size_t cap, const char *a, const char *b)
{
    size_t la = strlen(a);
    int written;
    if (la > 0 && (a[la - 1] == '/' || a[la - 1] == '\\'))
        written = snprintf(out, cap, "%s%s", a, b);
    else
        written = snprintf(out, cap, "%s/%s", a, b);
    return written < 0 || (size_t)written >= cap ? -1 : 0;
}

int MeshPile_parse_cube_id(const char *name, char id[24],
                           long *oz, long *oy, long *ox)
{
    long z = 0, y = 0, x = 0;
    if (name == NULL || strlen(name) < 20) return -1;
    if (name[0] != 'z' || name[6] != '_' || name[7] != 'y' ||
        name[13] != '_' || name[14] != 'x')
        return -1;
    if (sscanf(name, "z%5ld_y%5ld_x%5ld", &z, &y, &x) != 3) return -1;
    memcpy(id, name, 20);
    id[20] = '\0';
    *oz = z; *oy = y; *ox = x;
    return 0;
}

/* Indices survive vector reallocations. The index is used only before the
 * final sort, so the first encountered file for an exact cube-id string wins,
 * just as in the original linear scan. Plain world-frame files are not deduped. */
typedef struct MpBuild {
    MeshPileEntry *pile;
    size_t n, cap, ids, index_cap;
    size_t *index;                         /* entry index + 1, zero for empty */
    int dynamic;
} MpBuild;

static size_t mp_hash(const char *id, size_t mask)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    for (const unsigned char *p = (const unsigned char *)id; *p; p++) {
        hash ^= *p; hash *= UINT64_C(1099511628211);
    }
    return (size_t)hash & mask;
}

static size_t mp_slot(const MpBuild *b, const char *id)
{
    size_t slot = mp_hash(id, b->index_cap-1);
    while (b->index[slot] && strcmp(b->pile[b->index[slot]-1].cube_id, id)) slot = (slot+1) & (b->index_cap-1);
    return slot;
}

static int mp_index_reserve(MpBuild *b)
{
    if (b->index_cap && b->ids < b->index_cap/2) return 0;
    if (b->index_cap > SIZE_MAX/(2*sizeof *b->index)) return -1;
    size_t cap = b->index_cap ? 2*b->index_cap : 256;
    size_t *index = calloc(cap, sizeof *index);
    if (!index) return -1;
    for (size_t i = 0; i < b->index_cap; i++) if (b->index[i]) {
        size_t entry = b->index[i], slot = mp_hash(b->pile[entry-1].cube_id, cap-1);
        while (index[slot]) slot = (slot+1) & (cap-1);
        index[slot] = entry;
    }
    free(b->index); b->index = index; b->index_cap = cap;
    return 0;
}

static int mp_entries_reserve(MpBuild *b)
{
    if (b->n < b->cap) return 0;
    if (!b->dynamic) return -1;
    const size_t limit = SIZE_MAX/sizeof *b->pile;
    if (b->cap >= limit) return -1;
    size_t cap = b->cap ? (b->cap > limit/2 ? limit : 2*b->cap) : 64;
    MeshPileEntry *pile = realloc(b->pile, cap*sizeof *pile);
    if (!pile) return -1;
    b->pile = pile; b->cap = cap;
    return 0;
}

static void mp_build_free(MpBuild *b)
{
    free(b->index);
    if (b->dynamic) free(b->pile);
    memset(b, 0, sizeof *b);
}

static int mp_push(MpBuild *b,
                   const char *dir, const char *name, int depth,
                   MeshPile_Filter filter, void *ctx)
{
    size_t len = strlen(name);
    char id[24] = "";
    long oz = 0, oy = 0, ox = 0;
    int has_id = 0;
    MeshPileEntry *e = NULL;
    if (len < 7 || strcmp(name + len - 6, ".vmesh") != 0) return 0;
    has_id = MeshPile_parse_cube_id(name, id, &oz, &oy, &ox) == 0;
    /* per-cube final dumps carry the id AND the _final_all marker; a plain
     * world-frame mesh (top level only) has neither restriction */
    if (has_id && strstr(name, "_final_all.vmesh") == NULL) return 0;
    if (!has_id && depth > 0) return 0;
    if (has_id && filter != NULL && !filter(ctx, oz, oy, ox)) return 0;
    if (has_id && b->index_cap && b->index[mp_slot(b, id)]) return 0;
    if (mp_entries_reserve(b) || (has_id && mp_index_reserve(b))) return -1;
    e = &b->pile[b->n];
    if (b->dynamic) memset(e, 0, sizeof *e);   /* deterministic unused string bytes in serialized pile records */
    if (mp_join(e->path, sizeof e->path, dir, name)) return -1;
    memcpy(e->cube_id, id, sizeof id);
    e->oz = (int32_t)oz; e->oy = (int32_t)oy; e->ox = (int32_t)ox;   /* int32_t records (mesh_pile.h) */
    e->has_id = has_id;
    if (has_id) { b->index[mp_slot(b, id)] = b->n+1; b->ids++; }
    b->n++;
    return 0;
}

/* A directory named for a cube (its name starts with a cube id) holds only that cube's dump files
 * (<dump>/<cube_id>/<cube_id>_all_obj/...), so a cube the filter rejects is not entered at all: a bbox rung
 * of a 21^3 pile walks its own cubes' trees instead of every cube's (2026-10-12: a 216-cube rung of the 1218
 * pile spent minutes in ~10^5 directory operations on a busy D:). */
static int mp_dir_pruned(const char *name, MeshPile_Filter filter, void *ctx)
{
    char id[24];
    long oz = 0, oy = 0, ox = 0;
    /* <cube_id>_step12_final/ holds the per-component OBJs (step12_final_NNN.obj), never a *_final_all.vmesh: on the
     * 1218 21^3 dump it is 25 of a cube's 29 entries, and a full-box scan on a busy D: ran at ~85 entries/s */
    size_t len = strlen(name), tail = strlen("_step12_final");
    if (len > tail && strcmp(name + len - tail, "_step12_final") == 0) return 1;
    return filter != NULL && MeshPile_parse_cube_id(name, id, &oz, &oy, &ox) == 0 && !filter(ctx, oz, oy, ox);
}

static int mp_scan(const char *dir, int depth, MpBuild *b, MeshPile_Filter filter, void *ctx)
{
    if (depth > 6) return 0;
#ifdef _WIN32
    {
        char glob[MESH_PILE_MAX_PATH];
        WIN32_FIND_DATAA fd;
        HANDLE h;
        if (mp_join(glob, sizeof glob, dir, "*")) return -1;
        h = FindFirstFileA(glob, &fd);
        if (h == INVALID_HANDLE_VALUE) {
            DWORD error = GetLastError(), attr = GetFileAttributesA(dir);
            return error == ERROR_FILE_NOT_FOUND && attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) ? 0 : -1;
        }
        do {
            if (strcmp(fd.cFileName, ".") == 0 ||
                strcmp(fd.cFileName, "..") == 0)
                continue;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                char sub[MESH_PILE_MAX_PATH];
                if (mp_dir_pruned(fd.cFileName, filter, ctx)) continue;
                if (mp_join(sub, sizeof sub, dir, fd.cFileName) || mp_scan(sub, depth + 1, b, filter, ctx) != 0) {
                    FindClose(h);
                    return -1;
                }
            } else if (mp_push(b, dir, fd.cFileName, depth,
                               filter, ctx) != 0) {
                FindClose(h);
                return -1;
            }
        } while (FindNextFileA(h, &fd));
        DWORD error = GetLastError();
        FindClose(h);
        if (error != ERROR_NO_MORE_FILES) return -1;
    }
#else
    {
        DIR *d = opendir(dir);
        struct dirent *de = NULL;
        if (d == NULL) return -1;
        for (;;) {
            char sub[MESH_PILE_MAX_PATH];
            struct stat st;
            errno = 0; de = readdir(d);
            if (!de) { int error = errno; closedir(d); return error ? -1 : 0; }
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0)
                continue;
            if (mp_join(sub, sizeof sub, dir, de->d_name) || stat(sub, &st) != 0) { closedir(d); return -1; }
            if (S_ISDIR(st.st_mode)) {
                if (mp_dir_pruned(de->d_name, filter, ctx)) continue;
                if (mp_scan(sub, depth + 1, b, filter, ctx) != 0) {
                    closedir(d);
                    return -1;
                }
            } else if (mp_push(b, dir, de->d_name, depth,
                               filter, ctx) != 0) {
                closedir(d);
                return -1;
            }
        }
    }
#endif
    return 0;
}

static int mp_cmp(const void *a, const void *b)
{
    const MeshPileEntry *p = (const MeshPileEntry *)a;
    const MeshPileEntry *q = (const MeshPileEntry *)b;
    if (p->oz != q->oz) return p->oz < q->oz ? -1 : 1;
    if (p->oy != q->oy) return p->oy < q->oy ? -1 : 1;
    if (p->ox != q->ox) return p->ox < q->ox ? -1 : 1;
    return strcmp(p->path, q->path);
}

void MeshPile_sort(MeshPileEntry *pile, size_t n)
{
    if (pile != NULL && n > 1) qsort(pile, n, sizeof *pile, mp_cmp);
}

int MeshPile_scan(const char *dir, MeshPileEntry *pile, size_t cap,
                  size_t *n, MeshPile_Filter filter, void *ctx)
{
    if (dir == NULL || pile == NULL || n == NULL) return -1;
    *n = 0;
    MpBuild b = {0}; b.pile = pile; b.cap = cap;
    int rc = mp_scan(dir, 0, &b, filter, ctx);
    *n = b.n;
    mp_build_free(&b);
    MeshPile_sort(pile, *n);
    return rc;
}

/* The builder is complete before TRY, so its allocation pointers have not
 * changed across setjmp when Arena_Failed reaches FINALLY. No scratch escapes. */
static void mp_copy_to_arena(Arena_T arena, MpBuild *b, MeshPileEntry **pile, size_t *n)
{
    MeshPile_sort(b->pile, b->n);
    TRY {
        MeshPileEntry *result = b->n ? ARENA_ALLOC(arena, b->n*sizeof *result) : NULL;
        if (b->n) memcpy(result, b->pile, b->n*sizeof *result);
        *pile = result; *n = b->n;
    } FINALLY {
        mp_build_free(b);
    } END_TRY;
}

int MeshPile_scan_arena(Arena_T arena, const char *dir, MeshPileEntry **pile,
                        size_t *n, MeshPile_Filter filter, void *ctx)
{
    if (!arena || !dir || !pile || !n) return -1;
    *pile = NULL; *n = 0;
    MpBuild b = {0}; b.dynamic = 1;
    int rc = mp_scan(dir, 0, &b, filter, ctx);
    if (rc) mp_build_free(&b);
    else mp_copy_to_arena(arena, &b, pile, n);
    return rc;
}

/* ---- selftest -------------------------------------------------------------*/

static int mp_test_filter(void *ctx, long oz, long oy, long ox)
{
    (void)ctx; (void)oy; (void)ox;
    return oz >= 4352;
}

/* Independent original linear selection, used only on a small fixture. */
static int mp_test_linear(MeshPileEntry *pile, size_t cap, size_t *n, const char *dir, const char *name,
                          int depth, MeshPile_Filter filter)
{
    size_t len = strlen(name); char id[24] = ""; long z = 0, y = 0, x = 0;
    if (len < 7 || strcmp(name+len-6, ".vmesh")) return 0;
    int has_id = !MeshPile_parse_cube_id(name, id, &z, &y, &x);
    if (has_id && !strstr(name, "_final_all.vmesh")) return 0;
    if (!has_id && depth > 0) return 0;
    if (has_id && filter && !filter(NULL, z, y, x)) return 0;
    if (has_id) for (size_t i = 0; i < *n; i++) if (!strcmp(pile[i].cube_id, id)) return 0;
    if (*n >= cap) return -1;
    MeshPileEntry *e = pile+(*n)++;
    if (mp_join(e->path, sizeof e->path, dir, name)) return -1;
    memcpy(e->cube_id, id, sizeof id); e->oz = (int32_t)z; e->oy = (int32_t)y; e->ox = (int32_t)x; e->has_id = has_id;
    return 0;
}

static int mp_test_selection(void)
{
    enum { CAP = 1024 }; int bad = 0; size_t n = 0;
    MeshPileEntry *reference = calloc(CAP, sizeof *reference);
    MpBuild b = {0}; b.dynamic = 1;
    if (!reference) return 1;
    for (int i = 0; i < 2048 && !bad; i++) {
        char name[100], dir[40]; int cube = (i*137)%257, depth = i%3;
        snprintf(dir, sizeof dir, "encounter_%04d", i);
        if (i%13 == 0) snprintf(name, sizeof name, "plain.vmesh");
        else snprintf(name, sizeof name, "z%05d_y03200_x02688%s", 1000+128*cube,
            i%11 == 0 ? "_step11.vmesh" : i%19 == 0 ? "_final_all.vmesh.backup.vmesh" : "_step12_final_all.vmesh");
        bad |= mp_test_linear(reference, CAP, &n, dir, name, depth, mp_test_filter) != mp_push(&b, dir, name, depth, mp_test_filter, NULL);
        bad |= n != b.n || (n && memcmp(reference, b.pile, n*sizeof *reference));
    }
    MeshPile_sort(reference, n); MeshPile_sort(b.pile, b.n);
    bad |= n != b.n || (n && memcmp(reference, b.pile, n*sizeof *reference));
    mp_build_free(&b); free(reference);
    fprintf(stderr, "  mesh pile hash selection: 2048 encounters, original first-winner/filter/order parity: %s\n", bad ? "FAIL" : "ok");
    return bad;
}

static int mp_test_large(void)
{
    const size_t total = (size_t)49*49*49, cap = 32768;
    int bad = 0; MpBuild dynamic = {0}, bounded = {0}; dynamic.dynamic = 1;
    bounded.pile = malloc(cap*sizeof *bounded.pile); bounded.cap = cap;
    if (!bounded.pile) return 1;
    double started = ves_clock_sec();
    for (size_t t = 0; t < total && !bad; t++) {
        size_t i = total-1-t; char name[80];
        snprintf(name, sizeof name, "z%05d_y%05d_x%05d_step12_final_all.vmesh", (int)(i/(49*49))*128, (int)(i/49%49)*128, (int)(i%49)*128);
        bad |= mp_push(&dynamic, "first", name, 2, NULL, NULL) != 0 || dynamic.n != t+1;
        if (t <= cap) bad |= mp_push(&bounded, "first", name, 2, NULL, NULL) != (t == cap ? -1 : 0) || bounded.n != (t < cap ? t+1 : cap);
        if (t%17 == 0) bad |= mp_push(&dynamic, "later", name, 2, NULL, NULL) != 0 || dynamic.n != t+1;
    }
    bad |= mp_push(&bounded, "later", "z06144_y06144_x06144_step12_final_all.vmesh", 2, NULL, NULL) != 0 || bounded.n != cap;
    free(bounded.pile); bounded.pile = NULL; mp_build_free(&bounded);
    Arena_T arena = Arena_new_sized(1048576); MeshPileEntry *pile = NULL; size_t n = 0;
    if (!bad) mp_copy_to_arena(arena, &dynamic, &pile, &n);
    bad |= n != total || dynamic.pile != NULL || dynamic.index != NULL;
    if (!bad) for (size_t i = 0; i < n; i++) {
        bad |= pile[i].oz != (int32_t)(i/(49*49))*128 || pile[i].oy != (int32_t)(i/49%49)*128 || pile[i].ox != (int32_t)(i%49)*128 ||
            !pile[i].has_id || strncmp(pile[i].path, "first/", 6);
    }
    mp_build_free(&dynamic); Arena_dispose(&arena);
    fprintf(stderr, "  mesh pile dynamic: %zu unique 49^3 candidates, first-winner duplicates, sorted arena result; bounded 32768 overflow retained (%.3f s): %s\n",
            total, ves_clock_sec()-started, bad ? "FAIL" : "ok");
    return bad;
}

static int mp_test_touch(const char *dir, const char *name)
{
    char path[MESH_PILE_MAX_PATH]; if (mp_join(path, sizeof path, dir, name)) return -1;
    FILE *stream = fopen(path, "wb"); if (!stream) return -1;
    return fclose(stream) ? -1 : 0;
}

static int mp_test_scan(void)
{
    char root[512], data[600], sub[700], path[800]; int bad = 0;
    if (ves_selftest_dir(root, sizeof root, "mp")) return 1;
    if (mp_join(data, sizeof data, root, "data") || ves_mkdir(data)) return 1;
    Arena_T arena = Arena_new_sized(1048576); MeshPileEntry bounded[16], *dynamic = NULL; size_t nb = 99, nd = 99;
    bad |= MeshPile_scan(data, bounded, 16, &nb, NULL, NULL) || nb != 0 ||
        MeshPile_scan_arena(arena, data, &dynamic, &nd, NULL, NULL) || nd != 0 || dynamic != NULL;
    bad |= mp_test_touch(data, "plain.vmesh") || mp_test_touch(data, "z04352_y03200_x02688_step12_final_all.vmesh");
    bad |= mp_join(sub, sizeof sub, data, "a") || ves_mkdir(sub) ||
        mp_test_touch(sub, "z04352_y03200_x02688_step12_final_all.vmesh") || mp_test_touch(sub, "z04480_y03200_x02688_step12_final_all.vmesh") ||
        mp_test_touch(sub, "deep_plain.vmesh");
    bad |= mp_join(sub, sizeof sub, data, "z04224_y03200_x02688") || ves_mkdir(sub) ||
        mp_test_touch(sub, "z04608_y03200_x02688_step12_final_all.vmesh");
    bad |= mp_join(sub, sizeof sub, data, "z04352_y03200_x02688_step12_final") || ves_mkdir(sub) ||
        mp_test_touch(sub, "z04736_y03200_x02688_step12_final_all.vmesh");
    memcpy(sub, data, strlen(data)+1);
    for (int depth = 1; depth <= 7 && !bad; depth++) {
        bad |= mp_join(path, sizeof path, sub, "d") || ves_mkdir(path);
        memcpy(sub, path, strlen(path)+1);
        if (depth == 6 || depth == 7) bad |= mp_test_touch(sub, depth == 6 ? "z04864_y03200_x02688_final_all.vmesh" : "z04992_y03200_x02688_final_all.vmesh");
    }
    for (int filtered = 0; filtered < 2 && !bad; filtered++) {
        memset(bounded, 0, sizeof bounded); dynamic = NULL; nb = nd = 0;
        MeshPile_Filter filter = filtered ? mp_test_filter : NULL;
        bad |= MeshPile_scan(data, bounded, 16, &nb, filter, NULL) ||
            MeshPile_scan_arena(arena, data, &dynamic, &nd, filter, NULL) || nb != (filtered ? 4u : 5u) || nd != nb;
        if (!bad) bad |= memcmp(bounded, dynamic, nb*sizeof *bounded) != 0;
    }
    nb = 0; bad |= MeshPile_scan(data, bounded, 1, &nb, NULL, NULL) != -1 || nb != 1;
    bad |= mp_join(path, sizeof path, data, "missing") != 0;
    dynamic = NULL; nd = 99;
    bad |= MeshPile_scan(path, bounded, 16, &nb, NULL, NULL) != -1 || nb != 0 ||
        MeshPile_scan_arena(arena, path, &dynamic, &nd, NULL, NULL) != -1 || dynamic != NULL || nd != 0;
    bad |= mp_join(path, sizeof path, data, "plain.vmesh") != 0;
    bad |= MeshPile_scan_arena(arena, path, &dynamic, &nd, NULL, NULL) != -1 || dynamic != NULL || nd != 0;
    char long_path[MESH_PILE_MAX_PATH+1]; memset(long_path, 'x', sizeof long_path-1); long_path[sizeof long_path-1] = 0;
    bad |= MeshPile_scan_arena(arena, long_path, &dynamic, &nd, NULL, NULL) != -1 || dynamic != NULL || nd != 0;
    MpBuild b = {0}; b.dynamic = 1;
    bad |= mp_push(&b, long_path, "plain.vmesh", 0, NULL, NULL) != -1 || b.n != 0;
    mp_build_free(&b); Arena_dispose(&arena);
    if (!bad) ves_selftest_clean(root);
    fprintf(stderr, "  mesh pile directory scan: bounded/dynamic bytes, empty, missing, filter/pruning/depth, overflow and long paths: %s\n", bad ? "FAIL" : "ok");
    return bad;
}

int MeshPile_selftest(void)
{
    int fails = 0;
    char id[24] = "";
    long oz = 0, oy = 0, ox = 0;
    MeshPileEntry pile[8];
    size_t n = 0;
    MpBuild b = {0}; b.pile = pile; b.cap = 8;
    if (MeshPile_parse_cube_id("z04352_y03200_x02688_step12_final_all.vmesh",
                               id, &oz, &oy, &ox) != 0 ||
        strcmp(id, "z04352_y03200_x02688") != 0 ||
        oz != 4352 || oy != 3200 || ox != 2688)
        fails++;
    if (MeshPile_parse_cube_id("welded.vmesh", id, &oz, &oy, &ox) == 0)
        fails++;
    if (MeshPile_parse_cube_id("z4352_y3200_x2688.vmesh", id, &oz, &oy, &ox)
        == 0)
        fails++;
    /* in-memory push semantics: dedup, filter, marker, depth */
    n = 0;
    if (mp_push(&b, "d", "z04352_y03200_x02688_step12_final_all.vmesh",
                2, mp_test_filter, NULL) != 0 || b.n != 1) fails++;
    if (mp_push(&b, "d2", "z04352_y03200_x02688_step12_final_all.vmesh",
                2, mp_test_filter, NULL) != 0 || b.n != 1 || strcmp(pile[0].path, "d/z04352_y03200_x02688_step12_final_all.vmesh")) fails++;
    if (mp_push(&b, "d", "z04224_y03200_x02688_step12_final_all.vmesh",
                2, mp_test_filter, NULL) != 0 || b.n != 1) fails++;   /* filtered */
    if (mp_push(&b, "d", "z04480_y03200_x02688_step11.vmesh",
                2, mp_test_filter, NULL) != 0 || b.n != 1) fails++;   /* no marker */
    if (mp_push(&b, "d", "plain.vmesh", 1, NULL, NULL) != 0 || b.n != 1)
        fails++;                                                    /* deep plain */
    if (mp_push(&b, "d", "plain.vmesh", 0, NULL, NULL) != 0 || b.n != 2)
        fails++;                                                    /* top plain */
    if (mp_push(&b, "d", "z04224_y03200_x02688_step12_final_all.vmesh",
                2, NULL, NULL) != 0 || b.n != 3) fails++;
    n = b.n; mp_build_free(&b);
    MeshPile_sort(pile, n);
    if (!(pile[0].oz == 0 && !pile[0].has_id && pile[1].oz == 4224 &&
          pile[2].oz == 4352))
        fails++;
    /* pruning: a directory named for a cube the filter rejects is not entered; other names are */
    if (!mp_dir_pruned("z04224_y03200_x02688", mp_test_filter, NULL)) fails++;
    if (!mp_dir_pruned("z04224_y03200_x02688_all_obj", mp_test_filter, NULL)) fails++;
    if (mp_dir_pruned("z04352_y03200_x02688", mp_test_filter, NULL)) fails++;
    if (mp_dir_pruned("dump", mp_test_filter, NULL)) fails++;
    if (mp_dir_pruned("z04224_y03200_x02688", NULL, NULL)) fails++;
    if (!mp_dir_pruned("z04352_y03200_x02688_step12_final", NULL, NULL)) fails++;   /* per-component OBJs: never a pile file */
    if (mp_dir_pruned("z04352_y03200_x02688_all_obj", NULL, NULL)) fails++;
    fails += mp_test_selection();
    fails += mp_test_large();
    fails += mp_test_scan();
    fprintf(stderr, "[selftest] mesh_pile %s (%d failures)\n",
            fails == 0 ? "PASS" : "FAIL", fails);
    return fails;
}
