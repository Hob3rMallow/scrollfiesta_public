// A single tile of the full data fit. The host serializes calls to reuse these device buffers.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include "fit_abi.h"
#include "fit_kernel.cuh"

template<class T> struct Buffer {
    T *ptr=nullptr;
    size_t bytes=0;
    bool reserve(size_t count) {
        size_t need=count*sizeof(T);
        if (need<=bytes) return true;
        cudaFree(ptr); ptr=nullptr; bytes=0;
        if (cudaMalloc((void**)&ptr,need)!=cudaSuccess) return false;
        bytes=need; return true;
    }
    bool upload(const T *src,size_t count) {
        return reserve(count) && cudaMemcpy(ptr,src,count*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess;
    }
    ~Buffer() { cudaFree(ptr); }
};
extern "C" __declspec(dllexport) int closeup_fit_tile_v1(const CfShape *s,const CfParameters *p,
    const double *gauss,const int32_t *span,const int32_t *off,const CfObservation *obs,
    const uint8_t *active,CfResult *out)
{
    static Buffer<double> weights;
    static Buffer<int32_t> spans,offsets;
    static Buffer<Observation> observations;
    static Buffer<uint8_t> mask;
    static Buffer<Result> results;
    const int count=s->width*s->height;
    if (!weights.upload(gauss,s->weights) || !spans.upload(span,2*s->radius+1) ||
        !offsets.upload(off,(size_t)s->padded_w*s->padded_h+1) || !observations.upload(obs,s->nobs) ||
        !mask.upload(active,count) || !results.reserve(count)) return 1;
    fit_tile<<<(count+127)/128,128>>>(*s,*p,weights.ptr,spans.ptr,offsets.ptr,observations.ptr,mask.ptr,results.ptr);
    return cudaGetLastError()!=cudaSuccess ||
           cudaMemcpy(out,results.ptr,(size_t)count*sizeof(Result),cudaMemcpyDeviceToHost)!=cudaSuccess;
}
