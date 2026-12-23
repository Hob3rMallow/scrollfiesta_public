#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "closeup_seed.h"
#include "../common/ves_platform.h"
#include "../common/mesh_bin.h"
#include "../common/json_read.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif

enum { CS_BLOCK = 256, CS_BATCH = 262144 };
typedef struct CsMap {
#ifdef _WIN32
    HANDLE file, mapping;
#else
    int fd;
#endif
    void *base;
    size_t length;
    uint64_t bytes;
} CsMap;
typedef struct CsBounds { double lo[2], hi[2]; } CsBounds;
typedef struct CsIndex { char magic[8]; uint64_t nv, nf, bytes, block; } CsIndex;

static void cs_unview(CsMap *m)
{
    if (!m->base) return;
#ifdef _WIN32
    UnmapViewOfFile(m->base);
#else
    munmap(m->base, m->length);
#endif
    m->base = NULL;
}

static int cs_open(CsMap *m, const char *path)
{
    memset(m, 0, sizeof *m);
#ifdef _WIN32
    m->file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                         NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (m->file == INVALID_HANDLE_VALUE) { m->file = NULL; return -1; }
    LARGE_INTEGER size;
    if (!GetFileSizeEx(m->file, &size) || size.QuadPart <= 0) { CloseHandle(m->file); m->file = NULL; return -1; }
    m->bytes = (uint64_t)size.QuadPart;
    m->mapping = CreateFileMappingA(m->file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m->mapping) { CloseHandle(m->file); m->file = NULL; return -1; }
#else
    m->fd = open(path, O_RDONLY);
    struct stat st;
    if (m->fd < 0) return -1;
    if (fstat(m->fd, &st) || st.st_size <= 0) { close(m->fd); m->fd = -1; return -1; }
    m->bytes = (uint64_t)st.st_size;
#endif
    return 0;
}

static const unsigned char *cs_view(CsMap *m, uint64_t offset, uint64_t length)
{
    uint64_t gran, aligned, skip;
    cs_unview(m);
    if (!length || offset > m->bytes || length > m->bytes-offset) return NULL;
#ifdef _WIN32
    SYSTEM_INFO sys;
    GetSystemInfo(&sys); gran = sys.dwAllocationGranularity;
#else
    gran = (uint64_t)sysconf(_SC_PAGE_SIZE);
#endif
    aligned = offset/gran*gran; skip = offset-aligned;
    if (length > SIZE_MAX-skip) return NULL;
    m->length = (size_t)(length+skip);
#ifdef _WIN32
    m->base = MapViewOfFile(m->mapping, FILE_MAP_READ, (DWORD)(aligned>>32), (DWORD)aligned, m->length);
#else
    m->base = mmap(NULL, m->length, PROT_READ, MAP_PRIVATE, m->fd, (off_t)aligned);
    if (m->base == MAP_FAILED) m->base = NULL;
#endif
    return m->base ? (const unsigned char *)m->base+(size_t)skip : NULL;
}

static void cs_close(CsMap *m)
{
    cs_unview(m);
#ifdef _WIN32
    if (m->mapping) CloseHandle(m->mapping);
    if (m->file) CloseHandle(m->file);
#else
    if (m->bytes) close(m->fd);
#endif
    memset(m, 0, sizeof *m);
}

/* a regular file at path: a directory where the index cache goes (a lost race's leftover) is no cache -- Linux's fopen
 * opens a directory and every read of it then fails, which refused the seed; Windows's fopen fails on it */
static int cs_is_file(const char *path)
{
#ifdef _WIN32
    struct _stat64 st;
    return _stat64(path, &st) == 0 && (st.st_mode & _S_IFREG) != 0;
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
#endif
}

static int cs_replace(const char *from, const char *to)
{
#ifdef _WIN32
    return MoveFileExA(from, to, MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH) ? 0 : -1;
#else
    return rename(from, to);
#endif
}

static int cs_bytes(const char *path, const void *data, size_t n)
{
    char tmp[4096];
    if (snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, ves_getpid()) >= (int)sizeof tmp) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int bad = n && fwrite(data, 1, n, f) != n;
    if (fclose(f)) bad = 1;
    return bad ? -1 : cs_replace(tmp, path);
}

static int cs_copy(const char *from, const char *to)
{
    CsMap m;
    if (cs_open(&m, from)) return -1;
    const void *data = cs_view(&m, 0, m.bytes);
    int rc = data ? cs_bytes(to, data, (size_t)m.bytes) : -1;
    cs_close(&m);
    return rc;
}

static int cs_cmp(const void *a, const void *b)
{
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y)-(x < y);
}

static size_t cs_find(const int32_t *ids, size_t n, int32_t id)
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (ids[mid] < id) lo = mid+1; else hi = mid; }
    return lo;
}

/* (2026-11-30, the VESMESH2 port onto this record's source: closeup_seed_20261129_wide's change) the render's vertex
 * numbers as 64-bit: a VESMESH2 render (the PHerc0358 column as ONE sheet) holds more than 2^31 vertices */
static int cs_cmp64(const void *a, const void *b)
{
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y)-(x < y);
}

static size_t cs_find64(const int64_t *ids, size_t n, int64_t id)
{
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = lo+(hi-lo)/2; if (ids[mid] < id) lo = mid+1; else hi = mid; }
    return lo;
}

/* corner k of a run of faces at the file's index width (MeshBin_index_bytes): int64 for VESMESH2 (read by memcpy: a
 * VESMESH2 faces section need not be 8-byte aligned in the mapping), int32 for VESMESH1 as this record always read */
static int64_t cs_corner(const unsigned char *faces, uint64_t index_bytes, size_t k)
{
    if (index_bytes == 8) { int64_t x; memcpy(&x, faces+k*8, 8); return x; }
    return ((const int32_t *)faces)[k];
}

static double cs_uv(const unsigned char *uv, int f64, size_t k)
{
    return f64 ? ((const double *)uv)[k] : (double)((const float *)uv)[k];
}

static int cs_meets(const CsBounds *b, const double box[4])
{
    return b->hi[0] >= box[0] && b->lo[0] < box[2] && b->hi[1] >= box[1] && b->lo[1] < box[3];
}

static int cs_count(const JsonValue *j, const char *key, uint64_t limit, uint64_t *out)
{
    double value = Json_member_double(j, key, -1);
    if (!isfinite(value) || value < 0 || value > (double)limit || value != floor(value)) return -1;
    *out = (uint64_t)value;
    return 0;
}

typedef struct CsCacheWork {
    const unsigned char *data;
    unsigned char *needed, *seen;
    const char *stop;
    size_t page, pages;
    uint64_t bytes, budget, planned, warmed, selected_blocks, candidate_faces;
    double begun, lifetime, reported;
    volatile unsigned char probe;
} CsCacheWork;

static int cs_cache_check(const CsCacheWork *w)
{
    if (cs_is_file(w->stop)) return 1;
    return ves_clock_sec()-w->begun >= w->lifetime ? 2 : 0;
}

static int cs_cache_mark(CsCacheWork *w, uint64_t offset, uint64_t length)
{
    if (!length || offset > w->bytes || length > w->bytes-offset) return -1;
    size_t first = (size_t)(offset/w->page), last = (size_t)((offset+length-1)/w->page);
    for (size_t p = first; p <= last; p++) if (!w->needed[p]) {
        uint64_t n = w->bytes-(uint64_t)p*w->page;
        if (n > w->page) n = w->page;
        if (w->planned > w->budget || n > w->budget-w->planned) return -2;
        w->needed[p] = 1; w->planned += n;
    }
    return 0;
}

/* Batch sorted ranges so cold storage can coalesce reads instead of serving a
 * serial page fault for each scattered face/vertex. Only planned pages are
 * touched; unrelated XYZ, UV and face pages stay reclaimable and unrequested. */
static int cs_cache_flush(CsCacheWork *w)
{
#ifdef _WIN32
    typedef struct CsRange { void *address; SIZE_T bytes; } CsRange;
    typedef BOOL (WINAPI *CsPrefetch)(HANDLE, ULONG_PTR, CsRange *, ULONG);
    CsPrefetch prefetch = (CsPrefetch)GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
    CsRange ranges[512];
#endif
    size_t first[512], last[512], cursor = 0;
    while (cursor < w->pages) {
        int stop = cs_cache_check(w);
        if (stop) return stop;
        size_t count = 0;
        while (cursor < w->pages && count < 512) {
            while (cursor < w->pages && (!w->needed[cursor] || w->seen[cursor])) cursor++;
            if (cursor == w->pages) break;
            first[count] = cursor;
            while (cursor < w->pages && w->needed[cursor] && !w->seen[cursor] &&
                   cursor-first[count] < 268435456/w->page) cursor++;
            last[count] = cursor;
            uint64_t offset = (uint64_t)first[count]*w->page;
            uint64_t end = (uint64_t)cursor*w->page;
            if (end > w->bytes) end = w->bytes;
#ifdef _WIN32
            ranges[count].address = (void *)(w->data+offset);
            ranges[count].bytes = (SIZE_T)(end-offset);
#else
            (void)posix_madvise((void *)(w->data+offset), (size_t)(end-offset), POSIX_MADV_WILLNEED);
#endif
            count++;
        }
#ifdef _WIN32
        if (count && prefetch) (void)prefetch(GetCurrentProcess(), count, ranges, 0);
#endif
        for (size_t r = 0; r < count; r++) for (size_t p = first[r]; p < last[r]; p++) {
            uint64_t offset = (uint64_t)p*w->page, n = w->bytes-offset;
            if (n > w->page) n = w->page;
            w->probe ^= w->data[offset]; w->seen[p] = 1; w->warmed += n;
        }
        if (ves_clock_sec()-w->reported >= 1) {
            w->reported = ves_clock_sec();
            fprintf(stderr, "[orch] status Targeted source cache: %llu bytes warmed of %llu currently planned\n",
                    (unsigned long long)w->warmed, (unsigned long long)w->planned);
        }
    }
    return 0;
}

static int cs_cache_regions(Arena_T arena, const JsonValue *j, const MeshBinHeader *h, CsCacheWork *w)
{
    const char *index = Json_as_string(Json_object_get(j, "index"));
    const JsonValue *regions = Json_object_get(j, "regions");
    size_t nr = Json_array_len(regions), nb = (size_t)(h->nf/CS_BLOCK+(h->nf%CS_BLOCK != 0));
    if (!index || !nr || nr > SIZE_MAX/(4*sizeof(double)) || !nb ||
        !(h->flags&MESH_BIN_HAS_UV) || h->nv > MESH_BIN_MAX_WIDE_NV ||
        cs_count(j, "max_warm_bytes", SIZE_MAX, &w->budget) || !w->budget) return -1;
    const uint64_t ib = MeshBin_index_bytes(h);           /* (2026-11-30) 8 for a VESMESH2 render, 4 as before */
    double *boxes = ARENA_ALLOC(arena, nr*4*sizeof *boxes);
    for (size_t r = 0; r < nr; r++) {
        const JsonValue *item = Json_array_get(regions, r), *box = Json_object_get(item, "box");
        double grow = Json_member_double(item, "grow_px", -1);
        double raw[4];
        if (!isfinite(grow) || grow < 0 || Json_array_len(box) != 4) return -1;
        for (size_t k = 0; k < 4; k++) {
            double x = Json_as_double(Json_array_get(box, k), NAN);
            raw[k] = x;
            boxes[r*4+k] = x+(k < 2 ? -grow : grow);
            if (!isfinite(x) || !isfinite(boxes[r*4+k])) return -1;
        }
        if (raw[0] >= raw[2] || raw[1] >= raw[3] ||
            boxes[r*4] >= boxes[r*4+2] || boxes[r*4+1] >= boxes[r*4+3]) return -1;
    }
    CsBounds *bounds = ARENA_ALLOC(arena, nb*sizeof *bounds);
    unsigned char *selected = ARENA_CALLOC(arena, nb, 1);
    w->needed = ARENA_CALLOC(arena, w->pages, 1);
    w->seen = ARENA_CALLOC(arena, w->pages, 1);
    CsIndex want, got;
    memcpy(want.magic, "VCSIDX01", 8); want.nv = h->nv; want.nf = h->nf;
    want.bytes = h->file_bytes; want.block = CS_BLOCK;
    FILE *f = fopen(index, "rb");
    if (!f) return -1;
    int bad = fread(&got, sizeof got, 1, f) != 1 || memcmp(&got, &want, sizeof got) ||
              fread(bounds, sizeof *bounds, nb, f) != nb || fgetc(f) != EOF;
    if (fclose(f)) bad = 1;
    if (bad) return -1;
    for (size_t b = 0; b < nb; b++) {
        for (size_t r = 0; r < nr; r++) if (cs_meets(bounds+b, boxes+r*4)) { selected[b] = 1; break; }
        if (selected[b]) {
            uint64_t start = (uint64_t)b*CS_BLOCK, count = h->nf-start;
            if (count > CS_BLOCK) count = CS_BLOCK;
            int rc = cs_cache_mark(w, h->faces_offset+start*3*ib, count*3*ib);
            if (rc) return rc;
            w->selected_blocks++; w->candidate_faces += count;
        }
        if (b%4096 == 0) { int rc = cs_cache_check(w); if (rc) return rc; }
    }
    if (!w->selected_blocks) return -1;
    int rc = cs_cache_flush(w);
    if (rc) return rc;
    size_t stride = h->flags&MESH_BIN_UV_F64 ? 16 : 8;
    for (size_t b = 0; b < nb; b++) if (selected[b]) {
        uint64_t start = (uint64_t)b*CS_BLOCK, count = h->nf-start;
        if (count > CS_BLOCK) count = CS_BLOCK;
        const unsigned char *faces = w->data+h->faces_offset+start*3*ib;
        for (size_t k = 0; k < (size_t)count*3; k++) {
            int64_t id = cs_corner(faces, ib, k);
            if (id < 0 || (uint64_t)id >= h->nv) return -1;
            rc = cs_cache_mark(w, h->uv_offset+(uint64_t)id*stride, stride);
            if (!rc) rc = cs_cache_mark(w, h->vertices_offset+(uint64_t)id*12, 12);
            if (rc) return rc;
        }
        if (b%4096 == 0) { rc = cs_cache_check(w); if (rc) return rc; }
    }
    return cs_cache_flush(w);
}

/* Keep the same file-backed section alive across independent seed processes.
 * Explicit prefetch plus one read per page avoids serial random page faults
 * during warming. This is a disposable cache: no source bytes are changed,
 * no memory is pinned, and regular extraction still works without the holder. */
int CloseupSeed_cache(const char *manifest)
{
    Arena_T arena = Arena_new();
    const char *err = NULL;
    const JsonValue *j = Json_parse_file(arena, manifest, &err);
    const char *mesh = Json_as_string(Json_object_get(j, "mesh"));
    const char *report = Json_as_string(Json_object_get(j, "report"));
    const char *stop = Json_as_string(Json_object_get(j, "stop_file"));
    double lifetime = Json_member_double(j, "lifetime_seconds", -1), begun = ves_clock_sec();
    uint64_t limit = 0, warmed = 0;
    CsMap mm = {0};
    MeshBinHeader h;
    const char *state = "refused";
    int rc = -1, can_report = 0;
    int targeted = Json_object_get(j, "regions") != NULL || Json_object_get(j, "index") != NULL;
    CsCacheWork work = {0};
    volatile unsigned char probe = 0;
    if (!mesh || !report || !stop || !strcmp(mesh, report) || !strcmp(mesh, stop) || !strcmp(report, stop) ||
        cs_is_file(report) || !isfinite(lifetime) || lifetime <= 0 ||
        cs_count(j, "max_bytes", SIZE_MAX, &limit) || MeshBin_header(mesh, &h) ||
        !limit || h.file_bytes > limit || cs_open(&mm, mesh) || mm.bytes != h.file_bytes) goto done;
    can_report = 1; state = "warming";
#ifdef _WIN32
    BY_HANDLE_FILE_INFORMATION before, now;
    memset(&before, 0, sizeof before);
    if (!GetFileInformationByHandle(mm.file, &before)) goto done;
    SYSTEM_INFO sys;
    GetSystemInfo(&sys);
    size_t page = sys.dwPageSize;
    typedef struct CsPrefetchRange { void *address; SIZE_T bytes; } CsPrefetchRange;
    typedef BOOL (WINAPI *CsPrefetch)(HANDLE, ULONG_PTR, CsPrefetchRange *, ULONG);
    CsPrefetch prefetch = (CsPrefetch)GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
#else
    struct stat before, now;
    if (fstat(mm.fd, &before)) goto done;
    size_t page = (size_t)sysconf(_SC_PAGE_SIZE);
#endif
    if (!page || page > 268435456) goto done;
    const unsigned char *all = cs_view(&mm, 0, mm.bytes);
    if (!all) goto done;
    if (targeted) {
        work.data = all; work.bytes = mm.bytes; work.page = page;
        work.pages = (size_t)(mm.bytes/page+(mm.bytes%page != 0));
        work.stop = stop; work.begun = begun; work.lifetime = lifetime; work.reported = begun;
        int result = cs_cache_regions(arena, j, &h, &work);
        warmed = work.warmed; probe = work.probe;
        if (result) {
            state = result == 1 ? "stopped" : result == 2 ? "expired" : result == -2 ? "warm_budget_exceeded" : "invalid_regions_or_index";
            rc = result > 0 ? 0 : -1; goto done;
        }
    }
    for (uint64_t offset = 0; !targeted && offset < mm.bytes;) {
        if (cs_is_file(stop)) { state = "stopped"; rc = 0; goto done; }
        if (ves_clock_sec()-begun >= lifetime) { state = "expired"; rc = 0; goto done; }
        uint64_t remaining = mm.bytes-offset;
        size_t length = (size_t)(remaining < 268435456 ? remaining : 268435456);
#ifdef _WIN32
        if (prefetch) {
            CsPrefetchRange range = {(void *)(all+offset), length};
            (void)prefetch(GetCurrentProcess(), 1, &range, 0);
        }
#else
        (void)posix_madvise((void *)(all+offset), length, POSIX_MADV_WILLNEED);
#endif
        for (size_t k = 0; k < length; k += page) probe ^= all[offset+k];
        offset += length; warmed = offset;
        fprintf(stderr, "[orch] status Source cache warming: %.1f%% (%llu bytes)\n",
                100.0*(double)warmed/(double)mm.bytes, (unsigned long long)warmed);
    }
    for (;;) {
#ifdef _WIN32
        memset(&now, 0, sizeof now);
        if (!GetFileInformationByHandle(mm.file, &now) ||
            before.dwVolumeSerialNumber != now.dwVolumeSerialNumber ||
            before.nFileIndexHigh != now.nFileIndexHigh || before.nFileIndexLow != now.nFileIndexLow ||
            before.nFileSizeHigh != now.nFileSizeHigh || before.nFileSizeLow != now.nFileSizeLow ||
            memcmp(&before.ftLastWriteTime, &now.ftLastWriteTime, sizeof before.ftLastWriteTime)) {
#else
        if (fstat(mm.fd, &now) || before.st_dev != now.st_dev || before.st_ino != now.st_ino ||
            before.st_size != now.st_size || before.st_mtim.tv_sec != now.st_mtim.tv_sec ||
            before.st_mtim.tv_nsec != now.st_mtim.tv_nsec) {
#endif
            state = "source_changed"; goto done;
        }
        if (strcmp(state, "ready")) {
            char text[768];
            state = "ready";
            int n = snprintf(text, sizeof text,
                "{\"schema\":\"closeup-source-cache-v1\",\"state\":\"ready\",\"pid\":%d,"
                "\"bytes\":%llu,\"warm_seconds\":%.3f,\"lifetime_seconds\":%.3f,\"locked\":false,"
                "\"targeted\":%s,\"bytes_warmed\":%llu,\"bytes_planned\":%llu,\"selected_blocks\":%llu,\"candidate_faces\":%llu}\n",
                ves_getpid(), (unsigned long long)mm.bytes, ves_clock_sec()-begun, lifetime,
                targeted ? "true" : "false", (unsigned long long)warmed,
                (unsigned long long)(targeted ? work.planned : mm.bytes),
                (unsigned long long)work.selected_blocks, (unsigned long long)work.candidate_faces);
            if (n <= 0 || n >= (int)sizeof text || cs_bytes(report, text, (size_t)n)) {
                state = "io_error"; goto done;
            }
            fprintf(stderr, "[orch] status Source cache ready: read-only mapping retained, %llu bytes; pages remain reclaimable\n",
                    (unsigned long long)warmed);
        }
        if (cs_is_file(stop)) { state = "stopped"; rc = 0; break; }
        if (ves_clock_sec()-begun >= lifetime) { state = "expired"; rc = 0; break; }
        ves_sleep_ms(250);
    }
done:
    if (can_report) {
        char text[768];
        int n = snprintf(text, sizeof text,
            "{\"schema\":\"closeup-source-cache-v1\",\"state\":\"%s\",\"pid\":%d,"
            "\"bytes_warmed\":%llu,\"seconds\":%.3f,\"page_probe_xor\":%u,\"locked\":false,"
            "\"targeted\":%s,\"bytes_planned\":%llu,\"selected_blocks\":%llu,\"candidate_faces\":%llu}\n",
            state, ves_getpid(), (unsigned long long)warmed, ves_clock_sec()-begun, (unsigned)probe,
            targeted ? "true" : "false", (unsigned long long)work.planned,
            (unsigned long long)work.selected_blocks, (unsigned long long)work.candidate_faces);
        if (n <= 0 || n >= (int)sizeof text || cs_bytes(report, text, (size_t)n)) rc = -1;
    }
    if (rc) fprintf(stderr, "ERROR: source cache refused (%s): %s\n", manifest, err ? err : state);
    cs_close(&mm); Arena_dispose(&arena);
    return rc;
}

int CloseupSeed_write(const char *manifest)
{
    Arena_T arena = Arena_new();
    const char *err = NULL;
    const JsonValue *j = Json_parse_file(arena, manifest, &err);
    const char *mesh = Json_as_string(Json_object_get(j, "mesh"));
    const char *index = Json_as_string(Json_object_get(j, "index"));
    const char *out = Json_as_string(Json_object_get(j, "out"));
    const char *cache = Json_as_string(Json_object_get(j, "cache"));
    const char *ribbon = Json_as_string(Json_object_get(j, "ribbon"));
    const JsonValue *parts = Json_object_get(j, "parts"), *jb = Json_object_get(j, "box");
    MeshBinHeader h;
    CsMap mm = {0}, cm = {0};
    CsBounds *bounds = NULL;
    const unsigned char *batch = NULL;                    /* (2026-11-30) faces at the file's width: cs_corner */
    int64_t *faces = NULL, *ids = NULL;                   /* render vertex numbers, 64-bit (a VESMESH2 render) */
    int32_t *local = NULL, *charts = NULL, *allowed = NULL;
    uint64_t ib = 4;
    float *xyz = NULL, *uv32 = NULL;
    double *uv64 = NULL;
    uint64_t *counts = NULL;
    FILE *fi = NULL;
    size_t nf = 0, cap = 0, nv = 0, na = 0, np = Json_array_len(parts), nb = 0;
    int rc = -1, cached = 0, f64 = 0;
    double box[4], margin = Json_member_double(j, "grow_px", -1), begun = ves_clock_sec(), reported = begun;
    uint64_t faces_examined = 0;
    char path[4096], temp[4096];
    CsIndex ih;
    if (!mesh || !index || !out || !cache || !np || Json_array_len(jb) != 4 || !isfinite(margin) || margin < 0 ||
        MeshBin_header(mesh, &h) || !(h.flags&MESH_BIN_HAS_UV) || h.nv > MESH_BIN_MAX_WIDE_NV || !h.nf) goto done;
    ib = MeshBin_index_bytes(&h);
    for (size_t k = 0; k < 4; k++) {
        box[k] = Json_as_double(Json_array_get(jb, k), NAN);
        if (!isfinite(box[k])) goto done;
    }
    if (box[0] >= box[2] || box[1] >= box[3]) goto done;
    box[0] -= margin; box[1] -= margin; box[2] += margin; box[3] += margin;
    counts = calloc(np, sizeof *counts);
    uint64_t at = 0, source_faces = 0;
    for (size_t p = 0; p < np; p++) {
        const JsonValue *part = Json_array_get(parts, p);
        uint64_t a, b, nfaces;
        const char *chart = Json_as_string(Json_object_get(part, "chart"));
        if (cs_count(part, "start", h.nv, &a) || cs_count(part, "stop", h.nv, &b) ||
            cs_count(part, "faces", h.nf-source_faces, &nfaces) || a != at || b < a || !chart) goto done;
        if (b > a) {
            if (cs_open(&cm, chart) || cm.bytes != (b-a)*4) goto done;
            cs_close(&cm);
        }
        at = b; source_faces += nfaces;
    }
    if (!counts || at != h.nv || source_faces != h.nf) goto done;
    const JsonValue *list = Json_object_get(Json_parse_file(arena, index, &err), "charts");
    if (Json_type(list) != JSON_ARRAY) goto done;
    allowed = malloc((Json_array_len(list)+1)*sizeof *allowed);
    if (!allowed) goto done;
    for (size_t k = 0; k < Json_array_len(list); k++) {
        const JsonValue *ch = Json_array_get(list, k);
        long id = Json_member_long(ch, "id", -1);
        if (id >= 0 && Json_as_bool(Json_object_get(ch, "placed"), 0)) allowed[na++] = (int32_t)id;
    }
    qsort(allowed, na, sizeof *allowed, cs_cmp);
    nb = (size_t)((h.nf+CS_BLOCK-1)/CS_BLOCK);
    bounds = malloc(nb*sizeof *bounds);
    if (!bounds || cs_open(&mm, mesh)) goto done;
    f64 = (h.flags&MESH_BIN_UV_F64) != 0;
    memcpy(ih.magic, "VCSIDX01", 8); ih.nv = h.nv; ih.nf = h.nf; ih.bytes = h.file_bytes; ih.block = CS_BLOCK;
    fi = cs_is_file(cache) ? fopen(cache, "rb") : NULL;
    if (fi) {
        CsIndex got;
        if (fread(&got, sizeof got, 1, fi) != 1 || memcmp(&got, &ih, sizeof ih) ||
            fread(bounds, sizeof *bounds, nb, fi) != nb || fgetc(fi) != EOF) goto done;
        fclose(fi); fi = NULL; cached = 1;
    }
    /* Keep a single read-only, file-backed view through selection and output.
     * The index still excludes the same face blocks, and only referenced pages
     * are faulted in. Repeated small views of wide UV ranges caused tens of
     * thousands of map/unmap operations on grown sheets. The OS can also reuse
     * these file pages in subsequent close-up processes; no private whole-mesh
     * copy or resident worker is needed. */
    const unsigned char *all = cs_view(&mm, 0, mm.bytes);
    if (!all) goto done;
    const unsigned char *uv = all+h.uv_offset;
    size_t reads = 0;
    for (uint64_t start = 0; start < h.nf;) {
        if (cached && !cs_meets(&bounds[(size_t)(start/CS_BLOCK)], box)) { start += CS_BLOCK; continue; }
        uint64_t end = start+CS_BLOCK;
        while (end < h.nf && end-start < CS_BATCH && (!cached || cs_meets(&bounds[(size_t)(end/CS_BLOCK)], box)))
            end += CS_BLOCK;
        if (end > h.nf) end = h.nf;
        size_t n = (size_t)(end-start);
        batch = all+h.faces_offset+start*3*ib;
        for (size_t t = 0; t < n*3; t++) {
            int64_t id = cs_corner(batch, ib, t);
            if (id < 0 || (uint64_t)id >= h.nv) goto done;
        }
        for (size_t t = 0; t < n; t++) {
            CsBounds *b = &bounds[(size_t)((start+t)/CS_BLOCK)];
            if (!cached && (start+t)%CS_BLOCK == 0) {
                b->lo[0] = b->lo[1] = INFINITY; b->hi[0] = b->hi[1] = -INFINITY;
            }
            double u = 0, v = 0;
            for (size_t k = 0; k < 3; k++) {
                size_t q = (size_t)cs_corner(batch, ib, t*3+k)*2;
                u += cs_uv(uv, f64, q)/3; v += cs_uv(uv, f64, q+1)/3;
            }
            if (!isfinite(u) || !isfinite(v)) continue;
            if (!cached) {
                b->lo[0] = fmin(b->lo[0], u); b->lo[1] = fmin(b->lo[1], v);
                b->hi[0] = fmax(b->hi[0], u); b->hi[1] = fmax(b->hi[1], v);
            }
            if (u < box[0] || u >= box[2] || v < box[1] || v >= box[3]) continue;
            if (nf == cap) {
                size_t nc = cap ? cap*2 : 65536;
                if (nc < cap || nc > SIZE_MAX/(3*sizeof *faces)) goto done;
                int64_t *next = realloc(faces, nc*3*sizeof *faces);
                if (!next) goto done;
                faces = next; cap = nc;
            }
            for (size_t k = 0; k < 3; k++) faces[nf*3+k] = cs_corner(batch, ib, t*3+k);
            nf++;
        }
        reads++; faces_examined += n;
        if (reads%64 == 0 && ves_clock_sec()-reported >= 1.0) {
            reported = ves_clock_sec();
            fprintf(stderr, "[closeup seed] scanned through %llu/%llu faces; selected %zu\n",
                    (unsigned long long)end, (unsigned long long)h.nf, nf);
            fprintf(stderr, "[orch] status Source extraction: %llu candidate faces checked, %zu selected; %.1f%% of index visited\n",
                    (unsigned long long)faces_examined, nf, 100.0*(double)end/(double)h.nf);
        }
        start = end;
    }
    if (!cached) {
        if (snprintf(temp, sizeof temp, "%s.%d.tmp", cache, ves_getpid()) >= (int)sizeof temp) goto done;
        fi = fopen(temp, "wb");
        if (!fi || fwrite(&ih, sizeof ih, 1, fi) != 1 || fwrite(bounds, sizeof *bounds, nb, fi) != nb) goto done;
        if (fclose(fi)) { fi = NULL; goto done; } fi = NULL;
        /* (2026-10-24) The index is a shared CACHE, not a result: simultaneous close-ups of one sheet all build it (five
         * did at 20:02Z on the PHerc0358 21^3) and on Windows the replace of a file another process holds open fails.
         * A lost race drops the temp and keeps the seed; it refused close-up cu20261024T195830Z_00601c after a
         * complete selection. */
        if (cs_replace(temp, cache)) {
            remove(temp);
            fprintf(stderr, "[closeup seed] index cache not replaced (another close-up holds %s): the seed goes on without it\n", cache);
        }
    }
    if (!nf || nf > SIZE_MAX/(3*sizeof *ids)) goto done;
    ids = malloc(nf*3*sizeof *ids);
    if (!ids) goto done;
    memcpy(ids, faces, nf*3*sizeof *ids); qsort(ids, nf*3, sizeof *ids, cs_cmp64);
    for (size_t k = 0; k < nf*3; k++) if (!nv || ids[k] != ids[nv-1]) ids[nv++] = ids[k];
    if (nv > (size_t)INT32_MAX) goto done;                /* the seed's own mesh: int32 faces (VESMESH1) */
    xyz = malloc(nv*12); charts = malloc(nv*4);
    if (f64) uv64 = malloc(nv*16); else uv32 = malloc(nv*8);
    if (!xyz || !charts || (f64 ? uv64 == NULL : uv32 == NULL)) goto done;
    for (size_t k = 0; k < nv; k++) {
        memcpy(xyz+k*3, all+h.vertices_offset+(uint64_t)ids[k]*12, 12);
        if (f64) memcpy(uv64+k*2, all+h.uv_offset+(uint64_t)ids[k]*16, 16);
        else memcpy(uv32+k*2, all+h.uv_offset+(uint64_t)ids[k]*8, 8);
    }
    cs_close(&mm);
    size_t used = 0;
    for (size_t p = 0; p < np; p++) {
        const JsonValue *part = Json_array_get(parts, p);
        uint64_t a = (uint64_t)Json_member_double(part, "start", -1), b = (uint64_t)Json_member_double(part, "stop", -1);
        if (used == nv || (uint64_t)ids[used] >= b) continue;
        if (cs_open(&cm, Json_as_string(Json_object_get(part, "chart")))) goto done;
        const int32_t *owners = (const int32_t *)cs_view(&cm, 0, cm.bytes);
        if (!owners) goto done;
        while (used < nv && (uint64_t)ids[used] < b) {
            int32_t owner = owners[(size_t)((uint64_t)ids[used]-a)];
            size_t k = cs_find(allowed, na, owner);
            if (k == na || allowed[k] != owner) { fprintf(stderr, "ERROR: unregistered seed owner %d\n", owner); goto done; }
            charts[used++] = owner; counts[p]++;
        }
        cs_close(&cm);
    }
    if (used != nv) goto done;
    local = malloc(nf*3*sizeof *local);                   /* the seed's faces in its own vertex numbers (int32) */
    if (!local) goto done;
    for (size_t k = 0; k < nf*3; k++) local[k] = (int32_t)cs_find64(ids, nv, faces[k]);
    if (snprintf(path, sizeof path, "%s/stage6_repaired.vmesh", out) >= (int)sizeof path) goto done;
    if (f64 ? MeshBin_write_uv64(path, xyz, nv, local, nf, uv64) : MeshBin_write(path, xyz, nv, local, nf, uv32)) goto done;
    snprintf(path, sizeof path, "%s/stage6_repaired_chart.i32", out);
    if (cs_bytes(path, charts, nv*4)) goto done;
    snprintf(path, sizeof path, "%s/sheet_index.json", out);
    if (cs_copy(index, path)) goto done;
    if (ribbon) { snprintf(path, sizeof path, "%s/ribbon_layout.json", out); if (cs_copy(ribbon, path)) goto done; }
    snprintf(path, sizeof path, "%s/seed_native.json", out);
    fi = fopen(path, "wb");
    if (!fi) goto done;
    fprintf(fi, "{\"vertices\":%zu,\"faces\":%zu,\"indexed\":%s,\"face_batches_read\":%zu,"
                "\"faces_examined\":%llu,\"mesh_mapping_calls\":1,\"mapped_mesh_bytes\":%llu,"
                "\"access_mode\":\"persistent_readonly_file_mapping\",\"vertices_by_part\":[",
            nv, nf, cached ? "true" : "false", reads,
            (unsigned long long)faces_examined, (unsigned long long)h.file_bytes);
    for (size_t p = 0; p < np; p++) fprintf(fi, "%s%llu", p ? "," : "", (unsigned long long)counts[p]);
    fprintf(fi, "],\"seconds\":%.3f}\n", ves_clock_sec()-begun);
    if (fclose(fi)) { fi = NULL; goto done; } fi = NULL;
    fprintf(stderr, "[closeup seed] %zu vertices, %zu faces, %zu batches (%s index), %.1f s\n", nv, nf, reads,
            cached ? "reused" : "built", ves_clock_sec()-begun);
    rc = 0;
done:
    if (rc) fprintf(stderr, "ERROR: rendered close-up seed refused (%s): %s\n", manifest, err ? err : "invalid input or I/O");
    if (fi) fclose(fi);
    cs_close(&mm); cs_close(&cm);
    free(bounds); free(faces); free(ids); free(local); free(charts); free(allowed);
    free(xyz); free(uv32); free(uv64); free(counts); Arena_dispose(&arena);
    return rc;
}

int CloseupSeed_selftest(void)
{
    char dir[1024], mesh[1200], chart[1200], index[1200], out[1200], cfg[1200], cache[1200], path[1400];
    int fails = 0;
    if (ves_selftest_dir(dir, sizeof dir, "closeup_seed")) return 1;
    snprintf(mesh, sizeof mesh, "%s/input.vmesh", dir); snprintf(chart, sizeof chart, "%s/chart.i32", dir);
    snprintf(index, sizeof index, "%s/index.json", dir); snprintf(cfg, sizeof cfg, "%s/crop.json", dir);
    snprintf(out, sizeof out, "%s/out", dir); snprintf(cache, sizeof cache, "%s/seed.idx", dir); ves_mkdir(out);
    float xyz[27]; double uv[18]; int32_t faces[9], owners[9];
    for (int k = 0; k < 9; k++) {
        xyz[k*3] = (float)k; xyz[k*3+1] = 3; xyz[k*3+2] = 5;
        uv[k*2] = 1000000.001+(k/3 == 2 ? 20 : k/3*2)+(k%3 == 1 ? 1 : 0);
        uv[k*2+1] = k%3 == 2 ? 1 : 0; faces[k] = k; owners[k] = k/3 == 1 ? 9 : 2;
    }
    const char *js = "{\"charts\":[{\"id\":2,\"region\":7,\"placed\":true},{\"id\":9,\"region\":7,\"placed\":true}]}";
    if (MeshBin_write_uv64(mesh, xyz, 9, faces, 3, uv) || cs_bytes(chart, owners, sizeof owners) || cs_bytes(index, js, strlen(js))) fails++;
    FILE *f = fopen(cfg, "wb");
    if (!f) fails++;
    else {
        fprintf(f, "{\"mesh\":\"%s\",\"index\":\"%s\",\"out\":\"%s\",\"cache\":\"%s\","
                   "\"box\":[1000000,0,1000004,2],\"grow_px\":0,\"parts\":[{\"chart\":\"%s\",\"start\":0,\"stop\":9,\"faces\":3}]}",
                mesh,index,out,cache,chart); fclose(f);
    }
    for (int pass = 0; !fails && pass < 2; pass++) {
        MeshBinData got = {0};
        snprintf(path, sizeof path, "%s/stage6_repaired.vmesh", out);
        if (CloseupSeed_write(cfg) || MeshBin_read_precise_malloc(path, &got)) fails++;
        else if (got.nv != 6 || got.nf != 2 || memcmp(got.verts, xyz, 6*12) || memcmp(got.uv64, uv, 6*16) ||
                 memcmp(got.faces, faces, 2*12)) fails++;
        MeshBin_dispose(&got);
        snprintf(path, sizeof path, "%s/stage6_repaired_chart.i32", out);
        int32_t read_owners[6]; f = fopen(path, "rb");
        if (!f || fread(read_owners, 4, 6, f) != 6 || memcmp(read_owners, owners, sizeof read_owners)) fails++;
        if (f) fclose(f);
    }
    /* (2026-10-24) a lost index-cache race must not refuse the seed: a directory sits where the cache goes, so the
     * replace fails; the seed is still written and the temp does not linger */
    if (!fails) {
        char cfg2[1200], blocked[1200], temp[1400], out2[1200];
        snprintf(blocked, sizeof blocked, "%s/blocked.idx", dir); ves_mkdir(blocked);
        snprintf(out2, sizeof out2, "%s/out_blocked", dir); ves_mkdir(out2);
        snprintf(cfg2, sizeof cfg2, "%s/crop_blocked.json", dir);
        f = fopen(cfg2, "wb");
        if (!f) fails++;
        else {
            fprintf(f, "{\"mesh\":\"%s\",\"index\":\"%s\",\"out\":\"%s\",\"cache\":\"%s\","
                       "\"box\":[1000000,0,1000004,2],\"grow_px\":0,\"parts\":[{\"chart\":\"%s\",\"start\":0,\"stop\":9,\"faces\":3}]}",
                    mesh,index,out2,blocked,chart); fclose(f);
            MeshBinData got = {0};
            snprintf(path, sizeof path, "%s/stage6_repaired.vmesh", out2);
            if (CloseupSeed_write(cfg2) || MeshBin_read_precise_malloc(path, &got)) fails++;
            else if (got.nv != 6 || got.nf != 2) fails++;
            MeshBin_dispose(&got);
            snprintf(temp, sizeof temp, "%s.%d.tmp", blocked, ves_getpid());
            f = fopen(temp, "rb");
            if (f) { fclose(f); fails++; }
            fprintf(stderr, "[closeup seed] selftest: a lost index-cache replace keeps the seed: %s\n", fails ? "FAIL" : "ok");
        }
    }
    /* (2026-11-30, the VESMESH2 port) the same render as VESMESH2 (64-bit faces; the wide threshold forced down): the
     * same seed, byte for byte, its index built and then reused; and the targeted source cache plans and warms it */
    if (!fails) {
        char wide[1200], cfgw[1200], outw[1200], cachew[1200], a[1400], bpath[1400];
        snprintf(wide, sizeof wide, "%s/input_wide.vmesh", dir); snprintf(cfgw, sizeof cfgw, "%s/crop_wide.json", dir);
        snprintf(outw, sizeof outw, "%s/out_wide", dir); snprintf(cachew, sizeof cachew, "%s/seed_wide.idx", dir);
        ves_mkdir(outw);
        uint64_t threshold = MeshBin_test_wide_threshold(4);
        int wrc = MeshBin_write_uv64(wide, xyz, 9, faces, 3, uv);
        MeshBin_test_wide_threshold(threshold);
        MeshBinHeader wh;
        if (wrc || MeshBin_header(wide, &wh) || !(wh.flags & MESH_BIN_FACES_I64)) fails++;
        f = fopen(cfgw, "wb");
        if (!f) fails++;
        else {
            fprintf(f, "{\"mesh\":\"%s\",\"index\":\"%s\",\"out\":\"%s\",\"cache\":\"%s\","
                       "\"box\":[1000000,0,1000004,2],\"grow_px\":0,\"parts\":[{\"chart\":\"%s\",\"start\":0,\"stop\":9,\"faces\":3}]}",
                    wide,index,outw,cachew,chart); fclose(f);
        }
        for (int pass = 0; !fails && pass < 2; pass++) {             /* the index built, then reused */
            if (CloseupSeed_write(cfgw)) { fails++; break; }
            const char *names[2] = {"stage6_repaired.vmesh", "stage6_repaired_chart.i32"};
            for (int k = 0; k < 2; k++) {
                snprintf(a, sizeof a, "%s/%s", out, names[k]); snprintf(bpath, sizeof bpath, "%s/%s", outw, names[k]);
                FILE *fa = fopen(a, "rb"), *fb = fopen(bpath, "rb");
                int same = fa && fb;
                while (same) { int x = fgetc(fa), y = fgetc(fb); if (x != y) same = 0; if (x == EOF) break; }
                if (fa) fclose(fa);
                if (fb) fclose(fb);
                if (!same) fails++;
            }
        }
        fprintf(stderr, "[closeup seed] selftest: a VESMESH2 render seeds the same close-up: %s\n", fails ? "FAIL" : "ok");
        if (!fails) {
            char cm[1200], rep[1200], stop[1200], text[1024] = "";
            snprintf(cm, sizeof cm, "%s/cache_wide.json", dir); snprintf(rep, sizeof rep, "%s/cache_wide_report.json", dir);
            snprintf(stop, sizeof stop, "%s/cache_wide.stop", dir);
            f = fopen(cm, "wb");
            if (!f) fails++;
            else {
                fprintf(f, "{\"mesh\":\"%s\",\"report\":\"%s\",\"stop_file\":\"%s\",\"lifetime_seconds\":0.5,"
                           "\"max_bytes\":1000000000,\"max_warm_bytes\":1000000000,\"index\":\"%s\","
                           "\"regions\":[{\"box\":[1000000,0,1000004,2],\"grow_px\":0}]}", wide, rep, stop, cachew);
                fclose(f);
                if (CloseupSeed_cache(cm)) fails++;
                f = fopen(rep, "rb");
                size_t n = f ? fread(text, 1, sizeof text-1, f) : 0;
                if (f) fclose(f);
                text[n] = 0;
                if (!strstr(text, "\"state\":\"expired\"") || !strstr(text, "\"targeted\":true") ||
                    !strstr(text, "\"selected_blocks\":1,\"candidate_faces\":3")) fails++;
            }
            fprintf(stderr, "[closeup seed] selftest: the targeted source cache plans a VESMESH2 render: %s\n",
                    fails ? "FAIL" : "ok");
        }
    }
    owners[4] = 77; cs_bytes(chart, owners, sizeof owners);
    if (!CloseupSeed_write(cfg)) fails++;
    fprintf(stderr, "[closeup seed] selftest %s\n", fails ? "FAIL" : "ok");
    if (!fails) ves_selftest_clean(dir);
    return fails ? 1 : 0;
}
