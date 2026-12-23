/* Dispatch the eligible full-fit rounds to the optional CUDA companion beside ink_closeup.exe.
 * A tile commits only after its whole device result arrived. On failure the original CPU loop
 * handles that tile and the remainder, using the same pre-round robust weights. */
#define CS_CUDA_TILE 512
#ifdef _WIN32
#include <windows.h>
#include <wchar.h>
#include "cuda/fit_abi.h"

typedef int (*CsCudaLaunch)(const CfShape *, const CfParameters *, const double *, const int32_t *,
                           const int32_t *, const CfObservation *, const uint8_t *, CfResult *);

static CsCudaLaunch cs_cuda_backend(void)
{
    static CsCudaLaunch launch = NULL;
    static int tried = 0;
    wchar_t path[32768];
    if (!tried) {
        tried = 1;
        DWORD n = GetModuleFileNameW(NULL, path, (DWORD)(sizeof path / sizeof *path));
        if (n && n < sizeof path / sizeof *path) {
            wchar_t *name = wcsrchr(path, L'\\');
            const wchar_t dll[] = L"closeup_fit_cuda.dll";
            if (name && (size_t)(name + 1 - path) + sizeof dll / sizeof *dll <= sizeof path / sizeof *path) {
                memcpy(name + 1, dll, sizeof dll);
                HMODULE library = LoadLibraryExW(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
                if (library) launch = (CsCudaLaunch)GetProcAddress(library, "closeup_fit_tile_v1");
            }
        }
    }
    return launch;
}

static int cs_cuda_eligible(const CloseupGrid *g, const CsPacked *pk, size_t nobs, const CloseupFitOpts *opt)
{
    const char *enable = getenv("VESUVIUS_CLOSEUP_CUDA_FIT");
    const char *visible = getenv("CUDA_VISIBLE_DEVICES");
    /* All weights used by this lattice then come from the CPU-computed Gaussian table. */
    return enable && !strcmp(enable, "1") && visible && *visible && strcmp(visible, "-1") &&
           cs_lattice_grid(g) && opt->fit_px * opt->fit_px < CS_GAUSS_TAB && nobs &&
           !memchr(pk->code, CS_OFF_LATTICE, nobs);
}

static int cs_cuda_round(CloseupGrid *g, const CsPacked *pk, const CsBins *bins,
                         const CsGauss *ga, const CsWindow *win, const CloseupFitOpts *opt,
                         const float *d2, int round, uint8_t *code, size_t *ndata,
                         size_t *nfail, size_t *completed)
{
    /* The companion retains device buffers between tiles. Concurrent fits can proceed on the CPU. */
    static SRWLOCK lock = SRWLOCK_INIT;
    if (!TryAcquireSRWLockExclusive(&lock)) return 0;
    CsCudaLaunch launch = cs_cuda_backend();
    const size_t tile = CS_CUDA_TILE, halo = (size_t)win->rc, stride = tile + 2 * halo;
    int32_t span[256], *offsets = NULL;
    uint8_t *mask = NULL;
    CfResult *rows = NULL;
    CfObservation *obs = NULL;
    size_t capacity = 0, evaluated = 0;
    int success = 0;
    if (!launch) goto done;
    offsets = malloc((stride * stride + 1) * sizeof *offsets);
    mask = malloc(tile * tile);
    rows = malloc(tile * tile * sizeof *rows);
    if (!offsets || !mask || !rows) goto done;
    for (long j = 0; j <= 2 * win->rc; j++) span[j] = (int32_t)win->half[j];
    for (size_t y0 = 0; y0 < g->nj; y0 += tile) for (size_t x0 = 0; x0 < g->ni; x0 += tile) {
        size_t w = g->ni-x0 < tile ? g->ni-x0 : tile, h = g->nj-y0 < tile ? g->nj-y0 : tile;
        size_t active = 0;
        for (size_t y = 0; y < h; y++) for (size_t x = 0; x < w; x++) {
            size_t k = (y0+y)*g->ni + x0+x;
            mask[y*w+x] = (uint8_t)(round ? g->state[k] == CLOSEUP_NODE_DATA : d2[k] <= 2.0f);
            active += mask[y*w+x];
        }
        if (!active) { (*completed)++; continue; }
        size_t left = x0 > halo ? x0-halo : 0, top = y0 > halo ? y0-halo : 0;
        size_t right = x0+w+halo < g->ni ? x0+w+halo : g->ni;
        size_t bottom = y0+h+halo < g->nj ? y0+h+halo : g->nj;
        size_t pw = right-left, count = 0;
        offsets[0] = 0;
        for (size_t y = top; y < bottom; y++) for (size_t x = left; x < right; x++) {
            size_t k = y*g->ni+x;
            count += bins->off[k+1]-bins->off[k];
            if (count > 4u*1024u*1024u) goto done;
            offsets[(y-top)*pw+x-left+1] = (int32_t)count;
        }
        if (!count) goto done;
        if (count > capacity) {
            free(obs);
            obs = malloc(count * sizeof *obs);
            if (!obs) goto done;
            capacity = count;
        }
        size_t next = 0;
        for (size_t y = top; y < bottom; y++) {
            for (size_t k = bins->off[y*g->ni+left]; k < bins->off[y*g->ni+right]; k++) {
                CfObservation *a = &obs[next++];
                a->u = pk->uv[2*k]; a->v = pk->uv[2*k+1]; a->weight = pk->w[k]; a->chart = pk->chart[k];
                memcpy(a->point, pk->p+3*k, sizeof a->point);
            }
        }
        CfShape shape = {(int32_t)w, (int32_t)h, (int32_t)pw, (int32_t)(bottom-top),
                         (int32_t)(x0-left), (int32_t)(y0-top), (int32_t)halo, (int32_t)ga->n,
                         (int32_t)opt->min_obs, (int32_t)count};
        CfParameters params = {g->u0 + g->h*(double)x0, g->v0 + g->h*(double)y0, g->h, opt->fit_px, ga->s2, 0};
        if (launch(&shape, &params, ga->tab, span, offsets, obs, mask, rows)) goto done;
        for (size_t y = 0; y < h; y++) for (size_t x = 0; x < w; x++) {
            size_t n = y*w+x, k = (y0+y)*g->ni+x0+x;
            if (!mask[n]) continue;
            const CfResult *r = &rows[n];
            if (!round) { g->dist[k] = r->distance; g->chart[k] = r->chart; }
            if (!r->status) {
                memcpy(g->pos+3*k, r->point, sizeof r->point);
                memcpy(g->tu+3*k, r->tu, sizeof r->tu);
                memcpy(g->tv+3*k, r->tv, sizeof r->tv);
                g->support[k] = r->support;
            }
            unsigned outcome;
            if (!round && g->dist[k] > (float)opt->data_reach_px) outcome = 3;
            else if (r->status) {
                if (round) g->state[k] = CLOSEUP_NODE_NONE;
                (*nfail)++; outcome = 2;
            } else {
                g->state[k] = CLOSEUP_NODE_DATA;
                (*ndata)++; outcome = 1;
            }
            if (code) code[k] |= (uint8_t)(outcome << (2*round));
        }
        (*completed)++;
        evaluated += active;
    }
    success = 1;
done:
    fprintf(stderr, "[fit CUDA] round %d: %zu tiles, %zu nodes%s\n", round, *completed, evaluated,
            success ? "" : ", continuing on CPU");
    free(offsets); free(mask); free(rows); free(obs);
    ReleaseSRWLockExclusive(&lock);
    return success;
}
#endif
