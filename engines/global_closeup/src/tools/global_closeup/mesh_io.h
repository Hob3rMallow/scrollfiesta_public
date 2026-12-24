#pragma once
#include <stdint.h>
#include <stddef.h>
/* The native arena's opaque C typedefs are not C++ headers. */
typedef struct GCInput {
    float *verts;
    double *uv64;
    int32_t *faces;
    size_t nv,nf;
} GCInput;
int gc_load(const char *path, GCInput *out);
int gc_dimensions(const char *path, uint64_t *nv, uint64_t *nf);
void gc_release(GCInput *m);
typedef int (*GCSubmask)(void *,int,int,int,int,uint8_t *);
int gc_lines(const char *path, const char *ledger, int64_t line_limit, int32_t w, int32_t h, int32_t *top, int32_t *bottom, int32_t *count, GCSubmask get_mask, void *ctx);
int gc_write(const char *path,const float *v,size_t nv,const int32_t *f,size_t nf,const double *uv);
