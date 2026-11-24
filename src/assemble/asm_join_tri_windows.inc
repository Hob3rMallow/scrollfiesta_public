/* A reusable triangle broad phase for local join windows. Contiguous face blocks preserve the existing face
 * visitation order exactly. Their bounds are only a conservative skip: raster tests and source ownership stay
 * unchanged. Cache lifetime is one join round; moving a chart invalidates it before the next wave. */
#define AGJ_TRI_BLOCK 128
#define AGJ_TRI_MIN_FACES 512

typedef struct AgjTriIndex {
    double *box;
    size_t nf, blocks;
    size_t builds, built_faces, queries, skipped_faces, visited_faces;
} AgjTriIndex;

static void agj_tri_forget(AgjTriIndex *x)
{
    if (!x) return;
    free(x->box); x->box = NULL; x->nf = x->blocks = 0;
}

static int agj_tri_prepare(const AsmChart *c, AgjTriIndex *x)
{
    if (x->box && x->nf == c->nf) return 0;
    agj_tri_forget(x);
    size_t blocks = c->nf/AGJ_TRI_BLOCK + (c->nf%AGJ_TRI_BLOCK != 0);
    if (blocks > SIZE_MAX/(4*sizeof(double))) return -1;
    double *box = malloc(4*blocks*sizeof *box);
    if (!box) return -1;
    for (size_t b = 0; b < blocks; b++) {
        double *p = box+4*b;
        p[0] = p[2] = INFINITY; p[1] = p[3] = -INFINITY;
        size_t end = (b+1)*AGJ_TRI_BLOCK; if (end > c->nf) end = c->nf;
        for (size_t t = b*AGJ_TRI_BLOCK; t < end; t++) for (int k = 0; k < 3; k++) {
            double q[2]; AsmChart_point(c, (size_t)c->faces[3*t+(size_t)k], q);
            p[0] = fmin(p[0], q[0]); p[1] = fmax(p[1], q[0]);
            p[2] = fmin(p[2], q[1]); p[3] = fmax(p[3], q[1]);
        }
    }
    x->box = box; x->blocks = blocks; x->nf = c->nf; x->builds++; x->built_faces += c->nf;
    return 0;
}

/* Use the rasterizer's own ceil/floor rule, including its one-cell padding. Testing against the nominal window
 * instead would incorrectly remove triangles in that padding. Monotonic bounds cannot skip a visited node. */
static int agj_tri_outside(const double *b, double u0, double v0, double h, size_t W, size_t H)
{
    return floor((b[1]-u0)/h) < 0 || floor((b[3]-v0)/h) < 0 ||
           ceil((b[0]-u0)/h) >= (double)W || ceil((b[2]-v0)/h) >= (double)H;
}
