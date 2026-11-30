/* CT evidence preparation shared by initial assembly and UV transactions.
 * The original intrinsic chart coordinates only index physical neighborhoods;
 * a proposal, rigid gauge or canvas translation cannot change the sampled
 * material. The caller owns the raw handle/cache and arena. Keep the returned
 * directions until every before/trial comparison has finished. */
#include "../flatten/closeup_fiber.h"

static int afc_prepare(Arena_T arena,ZarrU8 *raw,const AsmChart *chart,
                        AfcChart *out,CloseupFiberStats *stats)
{
    if(!arena || !raw || !chart || !out || !chart->uv || chart->nv>INT_MAX || chart->nf>INT_MAX)return -1;
    double *frame=ARENA_ALLOC(arena,2*(chart->nv?chart->nv:1)*sizeof *frame);
    SlimRefineDirection *direction=ARENA_CALLOC(arena,chart->nf?chart->nf:1,sizeof *direction);
    for(size_t v=0;v<2*chart->nv;v++)frame[v]=chart->uv[v];
    out->chart=chart;out->direction=direction;
    return CloseupFiber_measure_volume(raw,chart->xyz,chart->nrm,frame,chart->nv,
                                       chart->faces,chart->nf,direction,stats);
}
