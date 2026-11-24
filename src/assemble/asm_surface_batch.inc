/* Finalized piece-local meshes. No face index addresses another part. */
typedef struct AlfBatch { AlfOut *parts; size_t n; } AlfBatch;

static void alf_out_free(AlfOut *o)
{
    free(o->xyz); free(o->uv); free(o->faces); free(o->chart);
    memset(o,0,sizeof *o);
}

static void alf_out_trim(AlfOut *o)
{
    /* Finalized arrays will not grow again. Failed shrink reallocations keep
     * the old allocation; the advertised capacity is still a safe minimum. */
    if (!o->nv) { free(o->xyz); free(o->uv); free(o->chart); o->xyz = NULL; o->uv = NULL; o->chart = NULL; }
    else if (o->cap_v > o->nv) {
        float *xyz = realloc(o->xyz,3*o->nv*sizeof *xyz); if (xyz) o->xyz = xyz;
        double *uv = realloc(o->uv,2*o->nv*sizeof *uv); if (uv) o->uv = uv;
        int32_t *own = realloc(o->chart,o->nv*sizeof *own); if (own) o->chart = own;
    }
    if (!o->nf) { free(o->faces); o->faces = NULL; }
    else if (o->cap_f > o->nf) { int32_t *f = realloc(o->faces,3*o->nf*sizeof *f); if (f) o->faces = f; }
    o->cap_v = o->nv; o->cap_f = o->nf;
}

static int alf_batch_init(AlfBatch *b, size_t n)
{
    if (!b || b->parts || b->n || n > SIZE_MAX/sizeof *b->parts) return -1;
    if (!n) return 0;
    b->parts = calloc(n,sizeof *b->parts);
    if (!b->parts) return -1;
    b->n = n;
    return 0;
}

static void alf_batch_free(AlfBatch *b)
{
    if (!b) return;
    for (size_t k = 0; k < b->n; k++) alf_out_free(b->parts+k);
    free(b->parts); memset(b,0,sizeof *b);
}

static void alf_batch_take(AlfBatch *b, size_t k, AlfOut *o)
{
    alf_out_trim(o);
    b->parts[k] = *o; memset(o,0,sizeof *o);
}
