#ifndef CLOSEUP_FIT_TILE_ABI_INCLUDED
#define CLOSEUP_FIT_TILE_ABI_INCLUDED
#include <stdint.h>
typedef struct { float u, v, point[3], weight; int32_t chart; } CfObservation;
typedef struct { int32_t status, chart; float distance, support, point[3], tu[3], tv[3]; } CfResult;
typedef struct { int32_t width,height,padded_w,padded_h,offset_x,offset_y,radius,weights,min_obs,nobs; } CfShape;
typedef struct { double u0,v0,spacing,reach,sigma2,cpu_seconds; } CfParameters;
#ifdef __cplusplus
using Observation=CfObservation;
using Result=CfResult;
using Shape=CfShape;
using Parameters=CfParameters;
static_assert(sizeof(Observation)==28 && sizeof(Result)==52);
#endif
#endif
