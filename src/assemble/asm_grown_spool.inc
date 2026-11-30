/* Lossless, run-owned growth records. Requires ApgGrown and its existing free
 * helpers. Used by grow/join raw-record spooling. Little-endian IEEE inputs
 * only; every section has an accidental-corruption checksum. No geometry is
 * reconstructed or rounded, and unused allocation capacity is not serialized. */
#include <errno.h>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#include <sys/stat.h>
#endif

enum { AGSP_HEADER = 256, AGSP_SECTIONS = 6, AGSP_METADATA = 3, AGSP_ALL = 63 };
typedef struct AgspInfo {
    uint64_t id, W, H, n, fronts, rims, grown, bytes;
    double u0, v0, h;
    uint64_t size[AGSP_SECTIONS], hash[AGSP_SECTIONS];
} AgspInfo;

static uint64_t agsp_hash(const void *data, size_t bytes)
{
    const uint8_t *p = data;
    uint64_t h = UINT64_C(1469598103934665603) ^ (uint64_t)bytes;
    while (bytes >= 8) {
        uint64_t word; memcpy(&word,p,8);
        h = (h ^ word)*UINT64_C(1099511628211); p += 8; bytes -= 8;
    }
    while (bytes--) h = (h ^ *p++)*UINT64_C(1099511628211);
    return h;
}

static void agsp_put64(uint8_t *p, uint64_t x)
{
    for (int k = 0; k < 8; k++) p[k] = (uint8_t)(x >> (8*k));
}

static uint64_t agsp_get64(const uint8_t *p)
{
    uint64_t x = 0;
    for (int k = 0; k < 8; k++) x |= (uint64_t)p[k] << (8*k);
    return x;
}

static void agsp_put32(uint8_t *p, uint32_t x)
{
    for (int k = 0; k < 4; k++) p[k] = (uint8_t)(x >> (8*k));
}

static uint32_t agsp_get32(const uint8_t *p)
{
    uint32_t x = 0;
    for (int k = 0; k < 4; k++) x |= (uint32_t)p[k] << (8*k);
    return x;
}

static int agsp_platform(void)
{
    uint32_t one = 1, fb = 0; uint64_t db = 0;
    float f = 1; double d = 1;
    if (sizeof f != 4 || sizeof d != 8 || sizeof(size_t) > 8 || *(uint8_t *)&one != 1) return -1;
    memcpy(&fb,&f,4); memcpy(&db,&d,8);
    return fb == UINT32_C(0x3f800000) && db == UINT64_C(0x3ff0000000000000) ? 0 : -1;
}

static int agsp_sizes(AgspInfo *s)
{
    uint64_t n[AGSP_SECTIONS] = {s->fronts,s->rims,s->n,s->n,s->n,s->n};
    uint64_t stride[AGSP_SECTIONS] = {sizeof(ApgFront),sizeof(ApgRim),4,12,4,1};
    uint64_t total = AGSP_HEADER;
    if (s->grown > s->n || s->W > UINT32_MAX || s->H > UINT32_MAX ||
        (s->H && s->W > UINT32_MAX/s->H) || s->n > s->W*s->H ||
        !isfinite(s->u0) || !isfinite(s->v0) || !isfinite(s->h) || (s->n && !(s->h > 0))) return -1;
    for (int k = 0; k < AGSP_SECTIONS; k++) {
        if (n[k] > SIZE_MAX/stride[k] || n[k] > UINT64_MAX/stride[k]) return -1;
        s->size[k] = n[k]*stride[k];
        if (s->size[k] > INT64_MAX-total) return -1;
        total += s->size[k];
    }
    s->bytes = total;
    return 0;
}

static void agsp_encode(const AgspInfo *s, uint8_t header[AGSP_HEADER])
{
    memset(header,0,AGSP_HEADER); memcpy(header,"VESGRW01",8);
    agsp_put32(header+8,1); agsp_put32(header+12,UINT32_C(0x01020304)); agsp_put32(header+16,AGSP_HEADER);
    agsp_put32(header+20,(uint32_t)sizeof(ApgFront)); agsp_put32(header+24,(uint32_t)sizeof(ApgRim));
    agsp_put64(header+32,s->id); agsp_put64(header+40,s->W); agsp_put64(header+48,s->H); agsp_put64(header+56,s->n);
    agsp_put64(header+64,s->fronts); agsp_put64(header+72,s->rims); agsp_put64(header+80,s->grown);
    memcpy(header+88,&s->u0,8); memcpy(header+96,&s->v0,8); memcpy(header+104,&s->h,8);
    for (int k = 0; k < AGSP_SECTIONS; k++) { agsp_put64(header+112+16*k,s->size[k]); agsp_put64(header+120+16*k,s->hash[k]); }
    agsp_put64(header+208,s->bytes);
    agsp_put64(header+216,agsp_hash(header,AGSP_HEADER));
}

static int agsp_decode(const uint8_t header[AGSP_HEADER], uint64_t id, AgspInfo *s)
{
    uint8_t copy[AGSP_HEADER]; memcpy(copy,header,AGSP_HEADER); memset(copy+216,0,8);
    if (agsp_platform() || memcmp(header,"VESGRW01",8) || agsp_get32(header+8) != 1 ||
        agsp_get32(header+12) != UINT32_C(0x01020304) || agsp_get32(header+16) != AGSP_HEADER ||
        agsp_get32(header+20) != sizeof(ApgFront) || agsp_get32(header+24) != sizeof(ApgRim) ||
        agsp_get64(header+216) != agsp_hash(copy,AGSP_HEADER) || agsp_get64(header+32) != id) return -1;
    memset(s,0,sizeof *s);
    s->id = id; s->W = agsp_get64(header+40); s->H = agsp_get64(header+48); s->n = agsp_get64(header+56);
    s->fronts = agsp_get64(header+64); s->rims = agsp_get64(header+72); s->grown = agsp_get64(header+80);
    memcpy(&s->u0,header+88,8); memcpy(&s->v0,header+96,8); memcpy(&s->h,header+104,8);
    if (agsp_sizes(s) || s->bytes != agsp_get64(header+208)) return -1;
    for (int k = 0; k < AGSP_SECTIONS; k++) {
        if (s->size[k] != agsp_get64(header+112+16*k)) return -1;
        s->hash[k] = agsp_get64(header+120+16*k);
    }
    return 0;
}

static int agsp_seek(FILE *fp, uint64_t offset)
{
    if (offset > INT64_MAX) return -1;
#ifdef _WIN32
    return _fseeki64(fp,(__int64)offset,SEEK_SET);
#else
    return fseeko(fp,(off_t)offset,SEEK_SET);
#endif
}

static int agsp_file_size(FILE *fp, uint64_t *bytes)
{
#ifdef _WIN32
    if (_fseeki64(fp,0,SEEK_END)) return -1;
    __int64 n = _ftelli64(fp);
#else
    if (fseeko(fp,0,SEEK_END)) return -1;
    off_t n = ftello(fp);
#endif
    if (n < 0) return -1;
    *bytes = (uint64_t)n;
    return agsp_seek(fp,0);
}

/* CREATE_NEW/O_EXCL protects an earlier attempt. Only a successful creator
 * may remove this path. No directory traversal or recursive deletion here. */
static FILE *agsp_create(const char *path)
{
    int fd;
#ifdef _WIN32
    if (_sopen_s(&fd,path,_O_WRONLY|_O_CREAT|_O_EXCL|_O_BINARY,_SH_DENYRW,_S_IREAD|_S_IWRITE)) return NULL;
    FILE *fp = _fdopen(fd,"wb");
    if (!fp) { _close(fd); (void)ves_unlink(path); }
#else
    fd = open(path,O_WRONLY|O_CREAT|O_EXCL,0600);
    if (fd < 0) return NULL;
    FILE *fp = fdopen(fd,"wb");
    if (!fp) { close(fd); (void)ves_unlink(path); }
#endif
    return fp;
}

/* (2026-10-27) The round's records file: created new (never an earlier attempt's), opened for update. */
static FILE *agsp_create_update(const char *path)
{
    int fd;
#ifdef _WIN32
    if (_sopen_s(&fd,path,_O_RDWR|_O_CREAT|_O_EXCL|_O_BINARY,_SH_DENYRW,_S_IREAD|_S_IWRITE)) return NULL;
    FILE *fp = _fdopen(fd,"w+b");
    if (!fp) { _close(fd); (void)ves_unlink(path); }
#else
    fd = open(path,O_RDWR|O_CREAT|O_EXCL,0600);
    if (fd < 0) return NULL;
    FILE *fp = fdopen(fd,"w+b");
    if (!fp) { close(fd); (void)ves_unlink(path); }
#endif
    return fp;
}

#ifdef AGSP_TEST_IO
static size_t agsp_test_write_left = SIZE_MAX;
#endif
static int agsp_write_section(FILE *fp, const void *data, size_t bytes)
{
    size_t want = bytes;
#ifdef AGSP_TEST_IO
    if (agsp_test_write_left != SIZE_MAX) {
        if (want > agsp_test_write_left) want = agsp_test_write_left;
        agsp_test_write_left -= want;
    }
#endif
    return (!want || fwrite(data,1,want,fp) == want) && want == bytes ? 0 : -1;
}

static int agsp_validate_nodes(const ApgGrown *g, uint64_t *grown)
{
    *grown = 0;
    if (g->n && (!g->node || !g->xyz || !g->owner || !g->state)) return -1;
    for (size_t k = 0; k < g->n; k++) {
        if ((uint64_t)g->node[k] >= (uint64_t)g->W*(uint64_t)g->H || (k && g->node[k] <= g->node[k-1]) ||
            (g->state[k] != 1 && g->state[k] != 4 && g->state[k] != 5)) return -1;
        *grown += g->state[k] == 5;
    }
    return 0;
}

/* A record's info, header and section pointers: the bytes a record is, header first. */
static int agsp_prepare(uint64_t id, const ApgGrown *g, AgspInfo *s, uint8_t header[AGSP_HEADER], const void **data)
{
    memset(s,0,sizeof *s);
    data[0] = g->fronts.f; data[1] = g->rims.r; data[2] = g->node; data[3] = g->xyz; data[4] = g->owner; data[5] = g->state;
    s->id = id; s->W = g->W; s->H = g->H; s->n = g->n; s->fronts = g->fronts.n; s->rims = g->rims.n;
    s->u0 = g->u0; s->v0 = g->v0; s->h = g->h;
    if (agsp_platform() || agsp_sizes(s) || agsp_validate_nodes(g,&s->grown)) return -1;
    for (int k = 0; k < AGSP_SECTIONS; k++) {
        if (s->size[k] && !data[k]) return -1;
        s->hash[k] = agsp_hash(data[k],(size_t)s->size[k]);
    }
    agsp_encode(s,header);
    return 0;
}

static int agsp_emit(FILE *fp, const uint8_t header[AGSP_HEADER], const void **data, const AgspInfo *s)
{
    int bad = agsp_write_section(fp,header,AGSP_HEADER);
    for (int k = 0; !bad && k < AGSP_SECTIONS; k++) bad = agsp_write_section(fp,data[k],(size_t)s->size[k]);
    return bad;
}

static int agsp_write(const char *path, uint64_t id, const ApgGrown *g, AgspInfo *written)
{
    AgspInfo s; uint8_t header[AGSP_HEADER]; const void *data[AGSP_SECTIONS];
    if (agsp_prepare(id,g,&s,header,data)) return -1;
    FILE *fp = agsp_create(path); if (!fp) return -1;
    int bad = agsp_emit(fp,header,data,&s);
    if (fflush(fp)) bad = 1;
    if (fclose(fp)) bad = 1;
    if (bad) { (void)ves_unlink(path); return -1; }
    if (written) *written = s;
    return 0;
}

/* Metadata-only replay reads/checks the fronts and rims first, so their original
 * global order precedes all resolution fronts. Full replay then owns one raw
 * record at a time; the caller resolves it and drops its owned spool file. */
/* One record at `base` of an open file with `avail` bytes from there: exact = the record is all of them (a per-piece
 * file), else it must fit (the round's records file). */
static int agsp_read_at(FILE *fp, uint64_t base, uint64_t avail, int exact, uint64_t id, unsigned sections, AgspInfo *info,
                        ApgGrown *g)
{
    if (sections != AGSP_METADATA && sections != AGSP_ALL) return -1;
    if (g->node || g->xyz || g->owner || g->state || g->fronts.f || g->rims.r || g->n || g->fronts.n || g->rims.n) return -1;
    uint8_t header[AGSP_HEADER]; AgspInfo s; memset(&s,0,sizeof s);
    int bad = agsp_seek(fp,base) || fread(header,1,AGSP_HEADER,fp) != AGSP_HEADER || agsp_decode(header,id,&s);
    if (!bad && (exact ? avail != s.bytes : avail < s.bytes)) bad = 1;
    void *data[AGSP_SECTIONS] = {NULL,NULL,NULL,NULL,NULL,NULL};
    uint64_t offset = base+AGSP_HEADER;
    for (int k = 0; !bad && k < AGSP_SECTIONS; k++) {
        if (sections & (1u << k)) {
            size_t size = (size_t)s.size[k];
            data[k] = size ? malloc(size) : NULL;
            if ((size && !data[k]) || agsp_seek(fp,offset) || (size && fread(data[k],1,size,fp) != size) ||
                agsp_hash(data[k],size) != s.hash[k]) bad = 1;
        }
        offset += s.size[k];
    }
    if (!bad) {
        g->W = (size_t)s.W; g->H = (size_t)s.H; g->u0 = s.u0; g->v0 = s.v0; g->h = s.h;
        g->fronts.f = data[0]; g->fronts.n = g->fronts.cap = (size_t)s.fronts;
        g->rims.r = data[1]; g->rims.n = g->rims.cap = (size_t)s.rims;
        g->node = data[2]; g->xyz = data[3]; g->owner = data[4]; g->state = data[5];
        g->n = sections == AGSP_ALL ? (size_t)s.n : 0;
        if (sections == AGSP_ALL) {
            uint64_t grown = 0;
            if (agsp_validate_nodes(g,&grown) || grown != s.grown) bad = 1;
        }
        if (!bad && info) *info = s;
    }
    if (bad) {
        for (int k = 0; k < AGSP_SECTIONS; k++) free(data[k]);
        memset(g,0,sizeof *g);
    }
    return bad ? -1 : 0;
}

static int agsp_read(const char *path, uint64_t id, unsigned sections, AgspInfo *info, ApgGrown *g)
{
    if (sections != AGSP_METADATA && sections != AGSP_ALL) return -1;
    if (g->node || g->xyz || g->owner || g->state || g->fronts.f || g->rims.r || g->n || g->fronts.n || g->rims.n) return -1;
    FILE *fp = fopen(path,"rb"); if (!fp) return -1;
    uint64_t bytes = 0;
    int bad = agsp_file_size(fp,&bytes) || agsp_read_at(fp,0,bytes,1,id,sections,info,g);
    if (fclose(fp) && !bad) { alf_grown_free(g); bad = 1; }
    return bad ? -1 : 0;
}
