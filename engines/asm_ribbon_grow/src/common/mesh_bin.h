#ifndef MESH_BIN_INCLUDED
#define MESH_BIN_INCLUDED

#include <stddef.h>
#include <stdint.h>

#include "arena.h"

/* VESMESH1 is the authoritative, fixed-width mesh handoff used inside the
 * pipeline.  OBJ siblings remain interchange/debug dumps and are never a
 * fallback for these readers.  Layout is little-endian:
 *
 *   64-byte header
 *   float32 vertices[nv][3]
 *   optional float32 uv[nv][2], or float64 with MESH_BIN_UV_F64
 *   int32 faces[nf][3]
 *
 * VESMESH2 (2026-11-28, the user's "a grow-join that can support an entire
 * scroll (64-bit face IDs)"): the same header and sections with magic
 * "VESMESH2", version 2, flag MESH_BIN_FACES_I64 and int64 faces[nf][3].
 * Writers emit it ONLY for a mesh of more than INT32_MAX vertices, so every
 * mesh that fits keeps its VESMESH1 bytes.  The int32 readers below accept a
 * VESMESH2 file only when its indices fit in int32; the wide readers and the
 * MeshBinReader range reader take any size.
 */
enum { MESH_BIN_HAS_UV = 1u, MESH_BIN_UV_F64 = 2u, MESH_BIN_FACES_I64 = 4u };

/* Largest vertex count a VESMESH2 file may declare (2^40): far past an entire
 * scroll's render (~6e9), small enough that every byte offset fits int64. */
#define MESH_BIN_MAX_WIDE_NV ((uint64_t)1 << 40)

typedef struct MeshBinData {
    float *verts;       /* [nv*3] */
    float *uv;          /* NULL or [nv*2] */
    int32_t *faces;     /* [nf*3] */
    size_t nv, nf;
    double *uv64;      /* precise reader only; exactly one UV pointer is set */
    int64_t *faces64;  /* wide readers only: [nf*3], and then faces is NULL */
} MeshBinData;

/* Requires a UV-carrying mesh and value < 2*nv. No precision is discarded. */
static inline double MeshBin_uv(const MeshBinData *mesh, size_t value)
{
    return mesh->uv64 ? mesh->uv64[value] : (double)mesh->uv[value];
}

/* Replace a final .obj or .vmesh suffix with .vmesh; otherwise append it. */
int MeshBin_companion_path(const char *path, char *out, size_t out_cap);

/* Cheap O(1) completeness check for resume/build-system scans.  Validates the
 * fixed header, offsets, flags, dimensions, overflow, and exact file length
 * without allocating or reading the payload.  MeshBin_write publishes by an
 * atomic rename, so a valid final-layout file is a completed write. */
int MeshBin_looks_complete(const char *path);

/* The validated header of a complete VESMESH1 file (the checks of MeshBin_looks_complete, exact length included):
 * 0 and *out filled, or -1.  Offsets are byte offsets in the file (uv_offset 0 without UV). */
typedef struct MeshBinHeader {
    uint64_t nv, nf, vertices_offset, uv_offset, faces_offset, file_bytes;
    uint32_t flags;                 /* MESH_BIN_HAS_UV, MESH_BIN_UV_F64, MESH_BIN_FACES_I64 */
} MeshBinHeader;
int MeshBin_header(const char *path, MeshBinHeader *out);

/* Bytes of one face index on disk: 8 for VESMESH2, 4 for VESMESH1. */
static inline uint64_t MeshBin_index_bytes(const MeshBinHeader *h)
{
    return (h->flags & MESH_BIN_FACES_I64) ? 8u : 4u;
}

/* Atomic binary write.  uv == NULL writes a geometry-only container. */
int MeshBin_write(const char *path, const float *verts, size_t nv,
                  const int32_t *faces, size_t nf, const float *uv);
int MeshBin_write_uv64(const char *path, const float *verts, size_t nv,
                        const int32_t *faces, size_t nf, const double *uv);

/* Bounded-memory equivalent for a source-order sequence of disjoint chunks.
 * Each append uses chunk-local face indices; they are rebased on disk.
 * The final pathname is published atomically ONLY after all declared chunks
 * arrive. close(...,0) aborts and removes only this writer's temporary file.
 * Writer storage is arena-owned; always close it before disposing the arena. */
typedef struct MeshBinStream_T *MeshBinStream_T;
int MeshBin_stream_open(Arena_T arena, const char *path, size_t nv, size_t nf,
                        int has_uv, MeshBinStream_T *out);
int MeshBin_stream_open_uv64(Arena_T arena, const char *path, size_t nv, size_t nf,
                             MeshBinStream_T *out);
int MeshBin_stream_append(MeshBinStream_T writer, const MeshBinData *chunk);
/* map has chunk->nv entries: -1 omits a vertex, retained entries must be
 * exactly 0..nv-1 in original order. Every face must reference a retained
 * vertex. Attributes/faces are compacted in bounded buffers, then rebased. */
int MeshBin_stream_append_mapped(MeshBinStream_T writer, const MeshBinData *chunk,
                                 const int32_t *map, size_t nv);
int MeshBin_stream_close(MeshBinStream_T *writer, int publish);

/* Strict readers: version/endian/layout, exact EOF, and every face index are
 * validated.  They do not inspect or fall back to an OBJ sibling. */
int MeshBin_read_arena(Arena_T arena, const char *path, MeshBinData *out);
int MeshBin_read_malloc(const char *path, MeshBinData *out);
/* Opt in to float64 UVs. Legacy readers reject that encoding rather than
 * silently round it. These readers retain the file's original UV type. */
int MeshBin_read_precise_arena(Arena_T arena, const char *path, MeshBinData *out);
int MeshBin_read_precise_malloc(const char *path, MeshBinData *out);
/* Wide readers: any VESMESH1 or VESMESH2 file, UVs as stored (as the precise
 * readers), faces always widened into faces64 (faces stays NULL). */
int MeshBin_read_wide_arena(Arena_T arena, const char *path, MeshBinData *out);
int MeshBin_read_wide_malloc(const char *path, MeshBinData *out);
void MeshBin_dispose(MeshBinData *mesh); /* malloc-reader results only */

/* Range reader for meshes too large to hold: one open handle, validated
 * header, then any range of vertices / UVs / faces.  Faces come back as int64
 * whatever the file's width, each checked < nv; UVs as float64 whatever the
 * file's width (exact for both).  Returns 0, or -1 for a bad range or read. */
typedef struct MeshBinReader_T *MeshBinReader_T;
int MeshBin_reader_open(const char *path, MeshBinReader_T *out, MeshBinHeader *header);
int MeshBin_reader_vertices(MeshBinReader_T r, uint64_t first, uint64_t count, float *xyz);
int MeshBin_reader_uv(MeshBinReader_T r, uint64_t first, uint64_t count, double *uv);
int MeshBin_reader_faces(MeshBinReader_T r, uint64_t first, uint64_t count, int64_t *faces);
void MeshBin_reader_close(MeshBinReader_T *r);

/* SELFTESTS ONLY: write meshes of more than nv_threshold vertices as VESMESH2
 * (default INT32_MAX, the format's rule).  Returns the previous threshold. */
uint64_t MeshBin_test_wide_threshold(uint64_t nv_threshold);

int MeshBin_selftest(void);

#endif
