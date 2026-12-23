#include "mesh_bin.h"
#include "ves_platform.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

enum {
    MB_VERSION = 1,
    MB_VERSION_WIDE = 2,
    MB_HEADER_BYTES = 64
};

static const unsigned char mb_magic[8] = {
    'V', 'E', 'S', 'M', 'E', 'S', 'H', '1'
};
static const unsigned char mb_magic_wide[8] = {
    'V', 'E', 'S', 'M', 'E', 'S', 'H', '2'
};

/* A mesh of more than this many vertices is written as VESMESH2 (64-bit face indices).  INT32_MAX is the format's
 * rule; only MeshBin_test_wide_threshold (selftests) moves it, so every mesh that fits keeps its VESMESH1 bytes. */
static uint64_t mb_wide_nv = (uint64_t)INT32_MAX;

uint64_t MeshBin_test_wide_threshold(uint64_t nv_threshold)
{
    uint64_t previous = mb_wide_nv;
    mb_wide_nv = nv_threshold;
    return previous;
}

/* The layout a validated header declares (index_bytes 4 for VESMESH1, 8 for VESMESH2; end = the exact file length). */
typedef struct MbLayout {
    uint32_t flags;
    uint64_t nv, nf, uv_offset, faces_offset, end, index_bytes;
} MbLayout;

static int mb_read_bytes(FILE *f, void *data, size_t nbytes);

/* Read and validate the 64-byte header at the start of f.  VESMESH1: magic "VESMESH1", version 1, no
 * MESH_BIN_FACES_I64, nv <= INT32_MAX.  VESMESH2: magic "VESMESH2", version 2, MESH_BIN_FACES_I64, nv <=
 * MESH_BIN_MAX_WIDE_NV.  accept_uv64 0 refuses float64 UVs (the legacy readers).  0 and *out, or -1. */
static int mb_parse_header(FILE *f, int accept_uv64, MbLayout *out)
{
    unsigned char magic[8];
    uint32_t version = 0, endian = 0, flags = 0, header_bytes = 0;
    uint64_t nv = 0, nf = 0, vertices_offset = 0, uv_offset = 0, faces_offset = 0, at = 0;
    int wide = 0;
    memset(out, 0, sizeof *out);
    if (!(mb_read_bytes(f, magic, sizeof magic) && mb_read_bytes(f, &version, sizeof version) &&
          mb_read_bytes(f, &endian, sizeof endian) && mb_read_bytes(f, &flags, sizeof flags) &&
          mb_read_bytes(f, &header_bytes, sizeof header_bytes) && mb_read_bytes(f, &nv, sizeof nv) &&
          mb_read_bytes(f, &nf, sizeof nf) && mb_read_bytes(f, &vertices_offset, sizeof vertices_offset) &&
          mb_read_bytes(f, &uv_offset, sizeof uv_offset) && mb_read_bytes(f, &faces_offset, sizeof faces_offset)))
        return -1;
    if (memcmp(magic, mb_magic, sizeof magic) == 0) wide = 0;
    else if (memcmp(magic, mb_magic_wide, sizeof magic) == 0) wide = 1;
    else return -1;
    if (version != (uint32_t)(wide ? MB_VERSION_WIDE : MB_VERSION) || endian != UINT32_C(0x01020304) ||
        (flags & ~(uint32_t)(MESH_BIN_HAS_UV|MESH_BIN_UV_F64|MESH_BIN_FACES_I64)) != 0 ||
        ((flags & MESH_BIN_FACES_I64) != 0) != wide ||
        ((flags & MESH_BIN_UV_F64) && (!(flags & MESH_BIN_HAS_UV) || !accept_uv64)) ||
        header_bytes != MB_HEADER_BYTES || nv == 0 || nf == 0 ||
        nv > (wide ? MESH_BIN_MAX_WIDE_NV : (uint64_t)INT32_MAX) || nf > 4u * MESH_BIN_MAX_WIDE_NV)
        return -1;
    /* nv <= 2^40 and nf <= 2^42: every product below stays under 2^48, so none overflows */
    out->index_bytes = wide ? 8u : 4u;
    at = MB_HEADER_BYTES + nv * 3u * sizeof(float);
    if (vertices_offset != MB_HEADER_BYTES) return -1;
    if (flags & MESH_BIN_HAS_UV) {
        if (uv_offset != at) return -1;
        at += nv * 2u * ((flags & MESH_BIN_UV_F64) ? sizeof(double) : sizeof(float));
    } else if (uv_offset != 0) {
        return -1;
    }
    if (faces_offset != at) return -1;
    out->flags = flags; out->nv = nv; out->nf = nf;
    out->uv_offset = uv_offset; out->faces_offset = faces_offset;
    out->end = at + nf * 3u * out->index_bytes;
    return 0;
}

static int mb_mul_size(size_t a, size_t b, size_t *out)
{
    if (a != 0 && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int mb_add_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (b > UINT64_MAX - a) return 0;
    *out = a + b;
    return 1;
}

static int mb_write_bytes(FILE *f, const void *data, size_t nbytes)
{
    return nbytes == 0 || fwrite(data, 1, nbytes, f) == nbytes;
}

static int mb_read_bytes(FILE *f, void *data, size_t nbytes)
{
    return nbytes == 0 || fread(data, 1, nbytes, f) == nbytes;
}

/* VESMESH2 faces: `values` int32 indices (chunk-local) written as int64 index + base, in bounded blocks. */
static int mb_write_faces_wide(FILE *f, const int32_t *faces, size_t values, uint64_t base)
{
    int64_t block[4096];
    for (size_t i = 0; i < values; ) {
        size_t n = values - i;
        if (n > sizeof block / sizeof *block) n = sizeof block / sizeof *block;
        for (size_t k = 0; k < n; k++) block[k] = (int64_t)faces[i + k] + (int64_t)base;
        if (!mb_write_bytes(f, block, n * sizeof *block)) return 0;
        i += n;
    }
    return 1;
}

static int mb_suffix_equal(const char *text, const char *suffix)
{
    size_t nt = strlen(text), ns = strlen(suffix);
    if (nt < ns) return 0;
    text += nt - ns;
    for (size_t i = 0; i < ns; i++) {
        unsigned char a = (unsigned char)text[i];
        unsigned char b = (unsigned char)suffix[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
        if (a != b) return 0;
    }
    return 1;
}

int MeshBin_companion_path(const char *path, char *out, size_t out_cap)
{
    size_t n = 0, stem = 0;
    const char suffix[] = ".vmesh";
    if (path == NULL || out == NULL || out_cap == 0) return -1;
    n = strlen(path);
    stem = mb_suffix_equal(path, ".obj") ? n - 4
         : mb_suffix_equal(path, suffix) ? n - (sizeof suffix - 1)
         : n;
    if (stem > SIZE_MAX - (sizeof suffix - 1) ||
        stem + (sizeof suffix - 1) + 1 > out_cap)
        return -1;
    memcpy(out, path, stem);
    memcpy(out + stem, suffix, sizeof suffix);
    return 0;
}

int MeshBin_looks_complete(const char *path)
{
    MeshBinHeader h;
    return MeshBin_header(path, &h) == 0 ? 1 : 0;
}

/* The length of an open file (and the position left at its end), or -1. */
static int mb_file_size(FILE *f, uint64_t *size)
{
#ifdef _WIN32
    __int64 n = 0;
    if (_fseeki64(f, 0, SEEK_END) != 0) return -1;
    n = _ftelli64(f);
#else
    off_t n = 0;
    if (fseeko(f, 0, SEEK_END) != 0) return -1;
    n = ftello(f);
#endif
    if (n < 0) return -1;
    *size = (uint64_t)n;
    return 0;
}

int MeshBin_header(const char *path, MeshBinHeader *out)
{
    MbLayout L;
    uint64_t actual_size = 0;
    FILE *f = NULL;
    int ok = 0;

    if (out != NULL) memset(out, 0, sizeof *out);
    if (path == NULL || out == NULL) return -1;
    f = fopen(path, "rb");
    if (f == NULL) return -1;
    ok = mb_parse_header(f, 1, &L) == 0 && mb_file_size(f, &actual_size) == 0 && actual_size == L.end;
    if (ok) {
        out->nv = L.nv; out->nf = L.nf; out->flags = L.flags;
        out->vertices_offset = MB_HEADER_BYTES; out->uv_offset = L.uv_offset; out->faces_offset = L.faces_offset;
        out->file_bytes = actual_size;
    }
    fclose(f);
    return ok ? 0 : -1;
}

static int mb_replace(const char *temporary, const char *destination)
{
#ifdef _WIN32
    return MoveFileExA(temporary, destination,
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)
         ? 0 : -1;
#else
    return rename(temporary, destination);
#endif
}

static int mb_write(const char *path, const float *verts, size_t nv,
                     const int32_t *faces, size_t nf, const void *uv, size_t uv_size)
{
    char temporary[2048];
    FILE *f = NULL;
    /* in-memory faces are int32, so nv <= INT32_MAX: VESMESH2 only when a selftest lowers the threshold */
    const int wide = (uint64_t)nv > mb_wide_nv;
    uint32_t version = wide ? MB_VERSION_WIDE : MB_VERSION, endian = UINT32_C(0x01020304);
    uint32_t flags = (uv != NULL ? MESH_BIN_HAS_UV|(uv_size == sizeof(double) ? MESH_BIN_UV_F64 : 0) : 0) |
                     (wide ? MESH_BIN_FACES_I64 : 0);
    uint32_t header_bytes = MB_HEADER_BYTES;
    uint64_t nv64 = (uint64_t)nv, nf64 = (uint64_t)nf;
    uint64_t vertices_offset = MB_HEADER_BYTES, uv_offset = 0, faces_offset = 0;
    uint64_t vertex_bytes = 0, uv_bytes = 0, face_bytes = 0, end_offset = 0;
    size_t vertex_values = 0, uv_values = 0, face_values = 0;
    size_t vertex_nbytes = 0, uv_nbytes = 0, face_nbytes = 0;
    int temporary_n;
    int ok = 0;
    if (path == NULL || verts == NULL || faces == NULL || nv == 0 || nf == 0 ||
        nv > (size_t)INT32_MAX ||
        !mb_mul_size(nv, 3, &vertex_values) ||
        !mb_mul_size(nv, 2, &uv_values) ||
        !mb_mul_size(nf, 3, &face_values) ||
        !mb_mul_size(vertex_values, sizeof(float), &vertex_nbytes) ||
        !mb_mul_size(uv_values, uv_size, &uv_nbytes) ||
        !mb_mul_size(face_values, sizeof(int32_t), &face_nbytes))
        return -1;
    for (size_t i = 0; i < face_values; i++)
        if (faces[i] < 0 || (size_t)faces[i] >= nv) return -1;
    if (vertex_values > UINT64_MAX / sizeof(float) ||
        uv_values > UINT64_MAX / uv_size ||
        face_values > UINT64_MAX / sizeof(int32_t))
        return -1;
    vertex_bytes = (uint64_t)vertex_nbytes;
    uv_bytes = uv != NULL ? (uint64_t)uv_nbytes : 0;
    face_bytes = (uint64_t)face_nbytes * (wide ? 2u : 1u);
    if (!mb_add_u64(vertices_offset, vertex_bytes, &end_offset)) return -1;
    if (uv != NULL) {
        uv_offset = end_offset;
        if (!mb_add_u64(end_offset, uv_bytes, &end_offset)) return -1;
    }
    faces_offset = end_offset;
    if (!mb_add_u64(end_offset, face_bytes, &end_offset)) return -1;
    (void)end_offset;

    temporary_n = snprintf(temporary, sizeof temporary, "%s.tmp", path);
    if (temporary_n < 0 || (size_t)temporary_n >= sizeof temporary)
        return -1;
    f = fopen(temporary, "wb");
    if (f == NULL) return -1;
    ok = mb_write_bytes(f, wide ? mb_magic_wide : mb_magic, sizeof mb_magic) &&
         mb_write_bytes(f, &version, sizeof version) &&
         mb_write_bytes(f, &endian, sizeof endian) &&
         mb_write_bytes(f, &flags, sizeof flags) &&
         mb_write_bytes(f, &header_bytes, sizeof header_bytes) &&
         mb_write_bytes(f, &nv64, sizeof nv64) &&
         mb_write_bytes(f, &nf64, sizeof nf64) &&
         mb_write_bytes(f, &vertices_offset, sizeof vertices_offset) &&
         mb_write_bytes(f, &uv_offset, sizeof uv_offset) &&
         mb_write_bytes(f, &faces_offset, sizeof faces_offset) &&
         mb_write_bytes(f, verts, vertex_nbytes) &&
         mb_write_bytes(f, uv, uv != NULL ? uv_nbytes : 0) &&
         (wide ? mb_write_faces_wide(f, faces, face_values, 0) : mb_write_bytes(f, faces, face_nbytes)) &&
         fflush(f) == 0;
    if (fclose(f) != 0) ok = 0;
    if (!ok || mb_replace(temporary, path) != 0) {
        remove(temporary);
        return -1;
    }
    return 0;
}

int MeshBin_write(const char *path, const float *verts, size_t nv,
                  const int32_t *faces, size_t nf, const float *uv)
{
    return mb_write(path,verts,nv,faces,nf,uv,sizeof(float));
}

int MeshBin_write_uv64(const char *path, const float *verts, size_t nv,
                        const int32_t *faces, size_t nf, const double *uv)
{
    return mb_write(path,verts,nv,faces,nf,uv,sizeof(double));
}

static void *mb_alloc(Arena_T arena, int use_arena, size_t nbytes)
{
    if (use_arena) return ARENA_ALLOC(arena, nbytes ? nbytes : 1);
    return malloc(nbytes ? nbytes : 1);
}

struct MeshBinStream_T {
    FILE *f;
    FILE *fu,*ff;          /* the uv and face sections on their own handles: every section writes sequentially */
    char path[2048],temporary[2048];
    uint64_t nv,nf,at_v,at_f,uvoff,foff;
    size_t uv_size;
    int failed;
    int wide;              /* VESMESH2: int64 face indices (a mesh of more than INT32_MAX vertices) */
};

/* Bytes of one face record (three indices) in the writer's file. */
static uint64_t mb_face_record(const struct MeshBinStream_T *w)
{
    return w->wide ? 3u * sizeof(int64_t) : 3u * sizeof(int32_t);
}

static int mb_seek(FILE *f, uint64_t offset)
{
    if (offset>INT64_MAX) return -1;
#ifdef _WIN32
    return _fseeki64(f,(__int64)offset,SEEK_SET);
#else
    return fseeko(f,(off_t)offset,SEEK_SET);
#endif
}

static int mb_stream_open(Arena_T arena, const char *path, size_t nv, size_t nf,
                            int has_uv, size_t uv_size, MeshBinStream_T *out)
{
    MeshBinStream_T w=NULL;
    uint32_t fields[4]={MB_VERSION,UINT32_C(0x01020304),0,MB_HEADER_BYTES};
    uint64_t layout[5]={0};
    const int wide=(uint64_t)nv>mb_wide_nv;
    const uint64_t record=wide ? 3u*sizeof(int64_t) : 3u*sizeof(int32_t);
    if (out==NULL) return -1;
    *out=NULL;
    if (arena==NULL || path==NULL || strlen(path)>=2040 || nv==0 || nf==0 ||
        (uint64_t)nv>(wide ? MESH_BIN_MAX_WIDE_NV : (uint64_t)INT32_MAX) ||
        nf>(INT64_MAX-64-(uint64_t)nv*(12+2*uv_size))/record) return -1;
    w=(MeshBinStream_T)ARENA_CALLOC(arena,1,sizeof *w);
    memcpy(w->path,path,strlen(path)+1);
    snprintf(w->temporary,sizeof w->temporary,"%s.tmp",path);
    w->nv=nv; w->nf=nf; w->uv_size=uv_size; w->wide=wide;
    w->uvoff=has_uv ? MB_HEADER_BYTES+(uint64_t)nv*12 : 0;
    w->foff=MB_HEADER_BYTES+(uint64_t)nv*(12+(has_uv ? 2*uv_size : 0));
    fields[0]=wide ? MB_VERSION_WIDE : MB_VERSION;
    fields[2]=(has_uv ? MESH_BIN_HAS_UV|(uv_size == sizeof(double) ? MESH_BIN_UV_F64 : 0) : 0) |
              (wide ? MESH_BIN_FACES_I64 : 0);
    layout[0]=nv; layout[1]=nf; layout[2]=MB_HEADER_BYTES;
    layout[3]=w->uvoff; layout[4]=w->foff;
    w->f=fopen(w->temporary,"wb");
    if (w->f==NULL) return -1;
    if (!mb_write_bytes(w->f,wide ? mb_magic_wide : mb_magic,8) || !mb_write_bytes(w->f,fields,sizeof fields) ||
        !mb_write_bytes(w->f,layout,sizeof layout)) {
        MeshBin_stream_close(&w,0); return -1;
    }
    /* Appends used to seek between the three sections for every part, and
     * each seek flushed the buffer: a 1.2 GB export was ~70,000 small writes.
     * Two more handles keep each section sequential; if they cannot be
     * opened the single-handle seeks remain. The bytes are the same. */
    if (fflush(w->f)==0) {
        w->ff=fopen(w->temporary,"r+b");
        if (w->ff && mb_seek(w->ff,w->foff)!=0) { fclose(w->ff); w->ff=NULL; }
        if (w->ff && w->uvoff) {
            w->fu=fopen(w->temporary,"r+b");
            if (w->fu && mb_seek(w->fu,w->uvoff)!=0) { fclose(w->fu); w->fu=NULL; }
            if (!w->fu) { fclose(w->ff); w->ff=NULL; }
        }
        if (w->ff) {
            setvbuf(w->f,NULL,_IOFBF,(size_t)1<<20); setvbuf(w->ff,NULL,_IOFBF,(size_t)1<<20);
            if (w->fu) setvbuf(w->fu,NULL,_IOFBF,(size_t)1<<20);
        }
    }
    *out=w;
    return 0;
}

int MeshBin_stream_open(Arena_T arena, const char *path, size_t nv, size_t nf,
                        int has_uv, MeshBinStream_T *out)
{
    return mb_stream_open(arena,path,nv,nf,has_uv,sizeof(float),out);
}

int MeshBin_stream_open_uv64(Arena_T arena, const char *path, size_t nv, size_t nf,
                             MeshBinStream_T *out)
{
    return mb_stream_open(arena,path,nv,nf,1,sizeof(double),out);
}

int MeshBin_stream_append(MeshBinStream_T w, const MeshBinData *m)
{
    int32_t buffer[12288]={0};
    if (w==NULL || m==NULL || w->f==NULL || w->failed) return -1;
    const void *uv = w->uv_size == sizeof(double) ? (const void *)m->uv64 : (const void *)m->uv;
    if (m->nv>w->nv-w->at_v || m->nf>w->nf-w->at_f ||
        (m->nv && (m->verts==NULL || (w->uvoff && uv==NULL))) ||
        (m->nf && m->faces==NULL)) goto fail;
    for (size_t i=0; i<m->nf*3; i++)
        if (m->faces[i]<0 || (size_t)m->faces[i]>=m->nv) goto fail;
    FILE *faces=w->ff ? w->ff : w->f;
    if ((!w->ff && mb_seek(w->f,MB_HEADER_BYTES+w->at_v*12)!=0) ||
        !mb_write_bytes(w->f,m->verts,m->nv*3*sizeof(float))) goto fail;
    if (w->uvoff && ((!w->fu && mb_seek(w->f,w->uvoff+w->at_v*2*w->uv_size)!=0) ||
                     !mb_write_bytes(w->fu ? w->fu : w->f,uv,m->nv*2*w->uv_size))) goto fail;
    if (!w->ff && mb_seek(w->f,w->foff+w->at_f*mb_face_record(w))!=0) goto fail;
    if (w->wide) {
        if (!mb_write_faces_wide(faces,m->faces,m->nf*3,w->at_v)) goto fail;
    } else {
        /* VESMESH1: nv <= INT32_MAX, so every rebased index fits int32 */
        for (size_t i=0; i<m->nf*3; ) {
            size_t n=m->nf*3-i;
            if (n>sizeof buffer/sizeof *buffer) n=sizeof buffer/sizeof *buffer;
            for (size_t k=0; k<n; k++) buffer[k]=m->faces[i+k]+(int32_t)w->at_v;
            if (!mb_write_bytes(faces,buffer,n*sizeof(int32_t))) goto fail;
            i+=n;
        }
    }
    w->at_v+=m->nv; w->at_f+=m->nf;
    return 0;
fail:
    w->failed=1;
    return -1;
}

#include "mesh_bin_mapped.inc"

int MeshBin_stream_close(MeshBinStream_T *writer, int publish)
{
    MeshBinStream_T w=writer ? *writer : NULL;
    int ok=0;
    if (w==NULL) return -1;
    *writer=NULL;
    ok=publish && !w->failed && w->at_v==w->nv && w->at_f==w->nf;
    if (w->fu && fclose(w->fu)!=0) ok=0;
    if (w->ff && fclose(w->ff)!=0) ok=0;
    if (w->f && fclose(w->f)!=0) ok=0;
    w->f=w->fu=w->ff=NULL;
    if (ok && mb_replace(w->temporary,w->path)!=0) ok=0;
    if (!ok) remove(w->temporary);
    return ok || !publish ? 0 : -1;
}

/* Read `values` face indices of `index_bytes` each from f into dst32 (int32) or dst64 (int64), each checked in
 * [0, nv).  An index that cannot be held (an int32 destination over INT32_MAX) or is out of range fails. */
static int mb_read_indices(FILE *f, uint64_t index_bytes, size_t values, uint64_t nv, int32_t *dst32, int64_t *dst64)
{
    union { int32_t i32[8192]; int64_t i64[4096]; } block;
    const size_t per = index_bytes == 8 ? sizeof block.i64 / sizeof *block.i64 : sizeof block.i32 / sizeof *block.i32;
    if (index_bytes == 4 && dst32 != NULL) {         /* VESMESH1 into int32: straight into place, then checked */
        if (!mb_read_bytes(f, dst32, values * sizeof(int32_t))) return 0;
        for (size_t i = 0; i < values; i++)
            if (dst32[i] < 0 || (uint64_t)dst32[i] >= nv) return 0;
        return 1;
    }
    for (size_t i = 0; i < values; ) {
        size_t n = values - i;
        if (n > per) n = per;
        if (!mb_read_bytes(f, &block, n * (size_t)index_bytes)) return 0;
        for (size_t k = 0; k < n; k++) {
            int64_t v = index_bytes == 8 ? block.i64[k] : (int64_t)block.i32[k];
            if (v < 0 || (uint64_t)v >= nv) return 0;
            if (dst64 != NULL) dst64[i + k] = v;
            else dst32[i + k] = (int32_t)v;          /* nv <= INT32_MAX here, so v fits */
        }
        i += n;
    }
    return 1;
}

static int mb_read(const char *path, Arena_T arena, int use_arena, int accept_uv64, int wide_out,
                   MeshBinData *out)
{
    MbLayout L;
    size_t vertex_values = 0, uv_values = 0, face_values = 0;
    size_t vertex_nbytes = 0, uv_nbytes = 0, face_nbytes = 0;
    FILE *f = NULL;
    int ok = 0;
    if (path == NULL || out == NULL || (use_arena && arena == NULL)) return -1;
    memset(out, 0, sizeof *out);
    f = fopen(path, "rb");
    if (f == NULL) return -1;
    /* the int32 readers take a VESMESH2 file only when its indices fit their int32 faces */
    if (mb_parse_header(f, accept_uv64, &L) != 0 || L.nv > SIZE_MAX || L.nf > SIZE_MAX ||
        (!wide_out && L.nv > (uint64_t)INT32_MAX))
        goto done;
    out->nv = (size_t)L.nv; out->nf = (size_t)L.nf;
    size_t uv_size = (L.flags & MESH_BIN_UV_F64) ? sizeof(double) : sizeof(float);
    if (!mb_mul_size(out->nv, 3, &vertex_values) ||
        !mb_mul_size(out->nv, 2, &uv_values) ||
        !mb_mul_size(out->nf, 3, &face_values) ||
        !mb_mul_size(vertex_values, sizeof(float), &vertex_nbytes) ||
        !mb_mul_size(uv_values, uv_size, &uv_nbytes) ||
        !mb_mul_size(face_values, wide_out ? sizeof(int64_t) : sizeof(int32_t), &face_nbytes))
        goto done;
    out->verts = (float *)mb_alloc(arena, use_arena, vertex_nbytes);
    if (L.flags & MESH_BIN_HAS_UV) {
        if (L.flags & MESH_BIN_UV_F64) out->uv64 = (double *)mb_alloc(arena,use_arena,uv_nbytes);
        else out->uv = (float *)mb_alloc(arena,use_arena,uv_nbytes);
    }
    if (wide_out) out->faces64 = (int64_t *)mb_alloc(arena, use_arena, face_nbytes);
    else out->faces = (int32_t *)mb_alloc(arena, use_arena, face_nbytes);
    if (out->verts == NULL || (out->faces == NULL && out->faces64 == NULL) ||
        ((L.flags & MESH_BIN_HAS_UV) && out->uv == NULL && out->uv64 == NULL))
        goto done;
    ok = mb_read_bytes(f, out->verts, vertex_nbytes) &&
         (!(L.flags & MESH_BIN_HAS_UV) ||
           mb_read_bytes(f,out->uv64 ? (void *)out->uv64 : (void *)out->uv,uv_nbytes)) &&
         mb_read_indices(f, L.index_bytes, face_values, L.nv, out->faces, out->faces64) &&
         fgetc(f) == EOF;
done:
    fclose(f);
    if (!ok) {
        if (!use_arena) MeshBin_dispose(out);
        else memset(out, 0, sizeof *out);
    }
    return ok ? 0 : -1;
}

int MeshBin_read_arena(Arena_T arena, const char *path, MeshBinData *out)
{
    return mb_read(path, arena, 1, 0, 0, out);
}

int MeshBin_read_malloc(const char *path, MeshBinData *out)
{
    return mb_read(path, NULL, 0, 0, 0, out);
}

int MeshBin_read_precise_arena(Arena_T arena, const char *path, MeshBinData *out)
{
    return mb_read(path,arena,1,1,0,out);
}

int MeshBin_read_precise_malloc(const char *path, MeshBinData *out)
{
    return mb_read(path,NULL,0,1,0,out);
}

int MeshBin_read_wide_arena(Arena_T arena, const char *path, MeshBinData *out)
{
    return mb_read(path,arena,1,1,1,out);
}

int MeshBin_read_wide_malloc(const char *path, MeshBinData *out)
{
    return mb_read(path,NULL,0,1,1,out);
}

void MeshBin_dispose(MeshBinData *mesh)
{
    if (mesh == NULL) return;
    free(mesh->verts); free(mesh->uv); free(mesh->uv64); free(mesh->faces); free(mesh->faces64);
    memset(mesh, 0, sizeof *mesh);
}

/* ---- the range reader ---------------------------------------------------------------------------------------- */
struct MeshBinReader_T {
    FILE *f;
    MbLayout L;
};

int MeshBin_reader_open(const char *path, MeshBinReader_T *out, MeshBinHeader *header)
{
    MeshBinReader_T r = NULL;
    uint64_t size = 0;
    if (out == NULL) return -1;
    *out = NULL;
    if (header != NULL) memset(header, 0, sizeof *header);
    if (path == NULL) return -1;
    r = (MeshBinReader_T)calloc(1, sizeof *r);
    if (r == NULL) return -1;
    r->f = fopen(path, "rb");
    if (r->f == NULL || mb_parse_header(r->f, 1, &r->L) != 0 || mb_file_size(r->f, &size) != 0 || size != r->L.end) {
        MeshBin_reader_close(&r);
        return -1;
    }
    if (header != NULL) {
        header->nv = r->L.nv; header->nf = r->L.nf; header->flags = r->L.flags;
        header->vertices_offset = MB_HEADER_BYTES; header->uv_offset = r->L.uv_offset;
        header->faces_offset = r->L.faces_offset; header->file_bytes = size;
    }
    *out = r;
    return 0;
}

/* 1 when [first, first + count) lies within [0, total) and count items of item_bytes fit a size_t, else 0. */
static int mb_range(uint64_t first, uint64_t count, uint64_t total, uint64_t item_bytes)
{
    return first <= total && count <= total - first && count <= SIZE_MAX / item_bytes;
}

int MeshBin_reader_vertices(MeshBinReader_T r, uint64_t first, uint64_t count, float *xyz)
{
    if (r == NULL || r->f == NULL || (count && xyz == NULL) || !mb_range(first, count, r->L.nv, 12)) return -1;
    if (!count) return 0;
    if (mb_seek(r->f, MB_HEADER_BYTES + first * 12u) != 0) return -1;
    return mb_read_bytes(r->f, xyz, (size_t)(count * 12u)) ? 0 : -1;
}

int MeshBin_reader_uv(MeshBinReader_T r, uint64_t first, uint64_t count, double *uv)
{
    const int f64 = (r != NULL && (r->L.flags & MESH_BIN_UV_F64));
    if (r == NULL || r->f == NULL || !(r->L.flags & MESH_BIN_HAS_UV) || (count && uv == NULL) ||
        !mb_range(first, count, r->L.nv, 16))
        return -1;
    if (!count) return 0;
    if (mb_seek(r->f, r->L.uv_offset + first * (f64 ? 16u : 8u)) != 0) return -1;
    if (f64) return mb_read_bytes(r->f, uv, (size_t)(count * 16u)) ? 0 : -1;
    {
        float block[4096];
        for (uint64_t i = 0; i < 2u * count; ) {
            size_t n = (size_t)(2u * count - i);
            if (n > sizeof block / sizeof *block) n = sizeof block / sizeof *block;
            if (!mb_read_bytes(r->f, block, n * sizeof *block)) return -1;
            for (size_t k = 0; k < n; k++) uv[i + k] = (double)block[k];
            i += n;
        }
    }
    return 0;
}

int MeshBin_reader_faces(MeshBinReader_T r, uint64_t first, uint64_t count, int64_t *faces)
{
    if (r == NULL || r->f == NULL || (count && faces == NULL) || !mb_range(first, count, r->L.nf, 24)) return -1;
    if (!count) return 0;
    if (mb_seek(r->f, r->L.faces_offset + first * 3u * r->L.index_bytes) != 0) return -1;
    return mb_read_indices(r->f, r->L.index_bytes, (size_t)(3u * count), r->L.nv, NULL, faces) ? 0 : -1;
}

void MeshBin_reader_close(MeshBinReader_T *r)
{
    if (r == NULL || *r == NULL) return;
    if ((*r)->f != NULL) fclose((*r)->f);
    free(*r);
    *r = NULL;
}

int MeshBin_selftest(void)
{
    /* scratch: selftest/mesh_bin_<pid> (ves_selftest_dir) -- many tools run this selftest, and never into each
     * other's file; removed after a pass */
    char dir[256] = "", path[320] = "";
    float vertices[12] = {0,0,0, 1,0,0, 1,1,0, 0,1,0};
    float uv[8] = {0,0, 1,0, 1,1, 0,1};
    int32_t faces[6] = {0,1,2, 0,2,3};
    MeshBinData readback = {0};
    char companion[64];
    int failed = ves_selftest_dir(dir, sizeof dir, "mesh_bin") != 0;
    snprintf(path, sizeof path, "%s/mesh_bin_selftest.vmesh", dir);
    failed = failed ||
             MeshBin_companion_path("foo.obj", companion,
                                    sizeof companion) != 0 ||
             strcmp(companion, "foo.vmesh") != 0 ||
             MeshBin_write(path, vertices, 4, faces, 2, uv) != 0 ||
             !MeshBin_looks_complete(path) ||
             MeshBin_read_malloc(path, &readback) != 0;
    if (!failed) {
        failed = readback.nv != 4 || readback.nf != 2 ||
                 readback.uv == NULL ||
                 memcmp(readback.verts, vertices, sizeof vertices) != 0 ||
                 memcmp(readback.uv, uv, sizeof uv) != 0 ||
                 memcmp(readback.faces, faces, sizeof faces) != 0;
        MeshBin_dispose(&readback);
    }
    /* A successful 64-byte read is not a valid header. Exercise every
     * structural field through both the cheap validator and full readers. */
    {
        const long offsets[] = {0,8,12,16,20,24,32,40,48,56};
        Arena_T arena = Arena_new();
        for (size_t k = 0; k < sizeof offsets/sizeof *offsets; k++) {
            if (MeshBin_write(path,vertices,4,faces,2,uv) != 0) { failed++; continue; }
            FILE *fp = fopen(path,"r+b");
            int byte = EOF, written = 0;
            if (fp && fseek(fp,offsets[k],SEEK_SET) == 0) byte = fgetc(fp);
            if (fp && byte != EOF && fseek(fp,offsets[k],SEEK_SET) == 0)
                written = fputc(byte^128,fp) != EOF;
            if (fp && fclose(fp) != 0) written = 0;
            if (!written) { failed++; continue; }
            if (MeshBin_looks_complete(path)) failed++;
            if (MeshBin_read_malloc(path,&readback) == 0) failed++;
            if (readback.nv || readback.nf || readback.verts || readback.uv || readback.uv64 || readback.faces) failed++;
            MeshBin_dispose(&readback);
            Arena_Mark mark = Arena_save(arena);
            if (MeshBin_read_arena(arena,path,&readback) == 0) failed++;
            if (readback.nv || readback.nf || readback.verts || readback.uv || readback.uv64 || readback.faces) failed++;
            Arena_restore(arena,mark);
        }
        Arena_dispose(&arena);
    }
    remove(path);
    {
        Arena_T arena=Arena_new();
        MeshBinStream_T writer=NULL;
        MeshBinData chunk={vertices,uv,faces,4,2,NULL};
        failed+=MeshBin_stream_open(arena,path,8,4,1,&writer)!=0;
        failed+=MeshBin_stream_append(writer,&chunk)!=0;
        failed+=MeshBin_looks_complete(path)!=0;
        failed+=MeshBin_stream_append(writer,&chunk)!=0;
        failed+=MeshBin_stream_close(&writer,1)!=0;
        failed+=MeshBin_read_malloc(path,&readback)!=0;
        if (readback.nv==8 && readback.nf==4 && readback.uv) {
            failed+=memcmp(readback.verts+12,vertices,sizeof vertices)!=0;
            failed+=memcmp(readback.uv+8,uv,sizeof uv)!=0;
            for (int i=0; i<6; i++) failed+=readback.faces[6+i]!=faces[i]+4;
        } else failed++;
        MeshBin_dispose(&readback);
        failed+=MeshBin_stream_open(arena,path,8,4,1,&writer)!=0;
        failed+=MeshBin_stream_append(writer,&chunk)!=0;
        failed+=MeshBin_stream_close(&writer,1)==0; /* partial cannot publish */
        failed+=!MeshBin_looks_complete(path); /* previous completed file survives */
        remove(path);
        Arena_dispose(&arena);
    }
    {
        /* Fine edges remain distinct at absolute coordinates which float32
         * cannot resolve. Both contiguous and bounded-memory exports retain
         * every bit; legacy readers must refuse an implicit precision loss. */
        double precise[] = {1e9+.1,2e9+.01,1e9+.2,2e9+.01,
                            1e9+.2,2e9+.02,1e9+.1,2e9+.02};
        Arena_T arena = Arena_new();
        MeshBinStream_T writer = NULL;
        MeshBinData chunk = {vertices,NULL,faces,4,2,precise};
        failed += MeshBin_write_uv64(path,vertices,4,faces,2,precise) != 0;
        failed += !MeshBin_looks_complete(path);
        failed += MeshBin_read_malloc(path,&readback) == 0;
        if (readback.verts || readback.uv || readback.uv64 || readback.faces || readback.nv || readback.nf) failed++;
        MeshBin_dispose(&readback);
        failed += MeshBin_read_precise_malloc(path,&readback) != 0;
        if (readback.nv == 4 && readback.nf == 2 && !readback.uv && readback.uv64) {
            failed += memcmp(readback.uv64,precise,sizeof precise) != 0;
            failed += memcmp(readback.verts,vertices,sizeof vertices) != 0;
            failed += memcmp(readback.faces,faces,sizeof faces) != 0;
            failed += !(MeshBin_uv(&readback,2)-MeshBin_uv(&readback,0) > .09);
        } else failed++;
        MeshBin_dispose(&readback);
        failed += MeshBin_stream_open_uv64(arena,path,8,4,&writer) != 0;
        failed += MeshBin_stream_append(writer,&chunk) != 0;
        failed += MeshBin_stream_append(writer,&chunk) != 0;
        failed += MeshBin_stream_close(&writer,1) != 0;
        failed += !MeshBin_looks_complete(path);
        failed += MeshBin_read_precise_arena(arena,path,&readback) != 0;
        if (readback.nv == 8 && readback.nf == 4 && !readback.uv && readback.uv64) {
            failed += memcmp(readback.uv64+8,precise,sizeof precise) != 0;
            for (int k = 0; k < 6; k++) failed += readback.faces[6+k] != faces[k]+4;
        } else failed++;
        /* The precise reader also retains existing float32 files exactly. */
        failed += MeshBin_write(path,vertices,4,faces,2,uv) != 0;
        failed += MeshBin_read_precise_arena(arena,path,&readback) != 0;
        if (readback.uv && !readback.uv64) failed += memcmp(readback.uv,uv,sizeof uv) != 0;
        else failed++;
        memset(&readback,0,sizeof readback);
        remove(path);
        Arena_dispose(&arena);
    }
    {
        /* VESMESH2 (64-bit face indices, 2026-11-28), forced on small meshes by the test threshold.  The stream,
         * whole-mesh and mapped writers write it; MeshBin_header accepts it; the int32 readers narrow it while it
         * fits; the wide and range readers return the rebased int64 indices; a bad range, version or flag is
         * refused; and at the default threshold the very same calls write VESMESH1. */
        Arena_T arena = Arena_new();
        MeshBinStream_T writer = NULL;
        MeshBinData chunk = {vertices,uv,faces,4,2,NULL,NULL};
        MeshBinHeader h;
        MeshBinReader_T reader = NULL;
        int64_t f64[12] = {0};
        float xyz[12] = {0};
        double uvd[8] = {0};
        unsigned char magic[8] = {0};
        int wide_failed = 0;
        uint64_t previous = MeshBin_test_wide_threshold(4);   /* 8 vertices > 4: VESMESH2 */
        wide_failed += MeshBin_stream_open(arena,path,8,4,1,&writer) != 0;
        wide_failed += MeshBin_stream_append(writer,&chunk) != 0;
        wide_failed += MeshBin_stream_append(writer,&chunk) != 0;
        wide_failed += MeshBin_stream_close(&writer,1) != 0;
        wide_failed += MeshBin_header(path,&h) != 0;
        wide_failed += !(h.flags & MESH_BIN_FACES_I64) || MeshBin_index_bytes(&h) != 8 || h.nv != 8 || h.nf != 4 ||
                       h.file_bytes != 64u + 8u*12u + 8u*8u + 4u*24u;
        {
            FILE *fp = fopen(path,"rb");
            if (!fp || fread(magic,1,8,fp) != 8 || memcmp(magic,mb_magic_wide,8) != 0) wide_failed++;
            if (fp) fclose(fp);
        }
        wide_failed += MeshBin_read_malloc(path,&readback) != 0;          /* int32 reader: 8 vertices fit */
        if (readback.faces && !readback.faces64 && readback.nf == 4)
            for (int i = 0; i < 6; i++) wide_failed += readback.faces[i] != faces[i] || readback.faces[6+i] != faces[i]+4;
        else wide_failed++;
        MeshBin_dispose(&readback);
        wide_failed += MeshBin_read_wide_malloc(path,&readback) != 0;
        if (readback.faces64 && !readback.faces && readback.nf == 4 && readback.uv)
            for (int i = 0; i < 12; i++) wide_failed += readback.faces64[i] != (int64_t)faces[i%6] + (i >= 6 ? 4 : 0);
        else wide_failed++;
        MeshBin_dispose(&readback);
        wide_failed += MeshBin_reader_open(path,&reader,&h) != 0;
        if (reader) {
            const int64_t want[9] = {0,2,3, 4,5,6, 4,6,7};          /* faces 1..3, the second chunk rebased by 4 */
            wide_failed += MeshBin_reader_faces(reader,1,3,f64) != 0;
            for (int i = 0; i < 9; i++) wide_failed += f64[i] != want[i];
            wide_failed += MeshBin_reader_vertices(reader,4,4,xyz) != 0 || memcmp(xyz,vertices,sizeof vertices) != 0;
            wide_failed += MeshBin_reader_uv(reader,4,4,uvd) != 0;
            for (int i = 0; i < 8; i++) wide_failed += uvd[i] != (double)uv[i];
            wide_failed += MeshBin_reader_faces(reader,3,2,f64) == 0;    /* past the last face: refused */
            wide_failed += MeshBin_reader_vertices(reader,8,1,xyz) == 0;
            MeshBin_reader_close(&reader);
        }
        {
            FILE *fp = fopen(path,"r+b");                             /* version 1 under the VESMESH2 magic */
            uint32_t v = MB_VERSION;
            if (!fp || fseek(fp,8,SEEK_SET) != 0 || fwrite(&v,sizeof v,1,fp) != 1) wide_failed++;
            if (fp) fclose(fp);
            wide_failed += MeshBin_looks_complete(path);
            wide_failed += MeshBin_read_wide_malloc(path,&readback) == 0;
            MeshBin_dispose(&readback);
            wide_failed += MeshBin_reader_open(path,&reader,NULL) == 0;
            MeshBin_reader_close(&reader);
        }
        (void)MeshBin_test_wide_threshold(2);                            /* the whole-mesh writer: 4 > 2 */
        wide_failed += MeshBin_write(path,vertices,4,faces,2,uv) != 0;
        wide_failed += MeshBin_header(path,&h) != 0 || !(h.flags & MESH_BIN_FACES_I64);
        wide_failed += MeshBin_read_wide_arena(arena,path,&readback) != 0;
        if (readback.faces64) for (int i = 0; i < 6; i++) wide_failed += readback.faces64[i] != faces[i];
        else wide_failed++;
        memset(&readback,0,sizeof readback);
        wide_failed += mb_mapped_selftest();                             /* every mapped case, wide */
        (void)MeshBin_test_wide_threshold(previous);                     /* the format's rule again: VESMESH1 */
        wide_failed += MeshBin_stream_open(arena,path,8,4,1,&writer) != 0;
        wide_failed += MeshBin_stream_append(writer,&chunk) != 0 || MeshBin_stream_append(writer,&chunk) != 0;
        wide_failed += MeshBin_stream_close(&writer,1) != 0;
        wide_failed += MeshBin_header(path,&h) != 0 || (h.flags & MESH_BIN_FACES_I64) || MeshBin_index_bytes(&h) != 4 ||
                       h.file_bytes != 64u + 8u*12u + 8u*8u + 4u*12u;
        wide_failed += MeshBin_read_wide_malloc(path,&readback) != 0;    /* the wide reader takes VESMESH1 too */
        if (readback.faces64) for (int i = 0; i < 6; i++) wide_failed += readback.faces64[6+i] != faces[i]+4;
        else wide_failed++;
        MeshBin_dispose(&readback);
        remove(path);
        Arena_dispose(&arena);
        fprintf(stderr, "[mesh_bin selftest] VESMESH2 (64-bit faces): %d failure(s)\n", wide_failed);
        failed += wide_failed;
    }
    failed += mb_mapped_selftest();
    if (!failed) (void)ves_selftest_clean(dir);
    fprintf(stderr, "[mesh_bin selftest] %s\n", failed ? "FAILED" : "PASSED");
    return failed ? 1 : 0;
}
