/* Relocate a three-way cut through an unambiguous part of a folded sheet.
 * The multicut is authoritative wherever projected triangles overlap. A
 * junction in the clear part can nevertheless divide a single slice into
 * several short arcs. Try expanding each incident label and keep only the
 * connected change that absorbs the junction. Never add or weld geometry.
 */
#include "overlap_recut.h"
#include "../common/bkflow.h"
#include "../common/pipeline_constants.h"
#include "../common/union_find.h"

#include <math.h>
#include <string.h>

/* Limit the support of one change to a quarter of a standard cube. */
#define RECUT_RADIUS 32
#define RECUT_PLANES (2 * RECUT_RADIUS + 2)

typedef struct {
    int32_t label[3];
    int count;
} Junction;

typedef struct {
    const ComponentMesh *m;
    const int32_t *label, *a, *b;
    size_t n;
    int32_t pivot;
    Junction junction;
    const uint8_t *movable;
} Patch;

static int index_of(const Junction *j, int32_t label)
{
    for (int k = 0; k < j->count; ++k)
        if (j->label[k] == label) return k;
    return -1;
}

/* Original edge IDs only. Even coincident vertices on different wraps
 * must not become adjacent through this optimization. */
static int edge(const Patch *p, size_t i, int32_t *u, int32_t *v)
{
    const int32_t *a = p->m->faces + 3 * (size_t)p->a[i];
    const int32_t *b = p->m->faces + 3 * (size_t)p->b[i];
    int n = 0;
    for (int k = 0; k < 3; ++k) {
        if (a[k] == b[0] || a[k] == b[1] || a[k] == b[2]) {
            if (n == 0) *u = a[k];
            else *v = a[k];
            ++n;
        }
    }
    return n == 2;
}

static double distance2(const float *a, const float *b)
{
    double z = (double)a[0] - b[0], y = (double)a[1] - b[1], x = (double)a[2] - b[2];
    return z*z + y*y + x*x;
}

static int incident(const int32_t *face, int32_t v)
{
    return face[0] == v || face[1] == v || face[2] == v;
}

/* Return the smallest minimum-cut expansion (sink side) for this label.
 * Stationary nodes are contracted into the corresponding terminal. */
static int propose(Arena_T arena, const Patch *p, int32_t target, int32_t *result)
{
    const ComponentMesh *m = p->m;
    const int32_t *label = p->label;
    int32_t *id = ARENA_ALLOC(arena, m->nf * sizeof(*id));
    int32_t nodes = 0;
    for (size_t i = 0; i < m->nf; ++i)
        id[i] = p->movable[i] && label[i] != target ? nodes++ : -1;
    if (!nodes) return 0;

    BKFlow_T g = BKFlow_new(arena, nodes, 3 * (size_t)nodes / 2);
    if (!g) return 0;
    for (size_t i = 0; i < p->n; ++i) {
        int32_t a = p->a[i], b = p->b[i];
        if (id[a] < 0 && id[b] < 0) continue;
        int32_t u, v;
        if (!edge(p, i, &u, &v)) return 0;
        const float *x = m->verts + 3 * (size_t)u, *y = m->verts + 3 * (size_t)v;
        /* Charge one voxel per integer XY plane in [lower z, higher z).
         * Use integer capacities for exact residual-side tie breaking. */
        double len = sqrt(distance2(x, y));
        if (!(len > 0.0) || !isfinite(len)) return 0;
        double w = round(10000.0 * (len + fabs(ceil(x[0]) - ceil(y[0]))));
        if (id[a] >= 0 && id[b] >= 0) {
            /* Different old labels cost 2w unless both move. One unary
             * penalty per stationary face plus w on disagreement gives
             * exactly that table. Equal labels pay only for disagreement. */
            double cut = 2*w;
            if (label[a] != label[b]) {
                BKFlow_add_tedge(g, id[a], 0, w);
                BKFlow_add_tedge(g, id[b], 0, w);
                cut = w;
            }
            if (BKFlow_add_edge(g, id[a], id[b], cut, cut) != 0) return 0;
        } else {
            int32_t active = id[a] >= 0 ? a : b, fixed = active == a ? b : a;
            BKFlow_add_tedge(g, id[active], label[fixed] != target ? 2*w : 0,
                             label[a] != label[b] ? 2*w : 0);
        }
    }
    BKFlow_maxflow(g);
    uint8_t *side = ARENA_ALLOC(arena, (size_t)nodes);
    if (BKFlow_sink_side(g, side) <= 0) return 0;

    UnionFind uf = UF_new(arena, nodes);
    for (size_t i = 0; i < p->n; ++i) {
        int32_t a = id[p->a[i]], b = id[p->b[i]];
        if (a >= 0 && b >= 0 && side[a] && side[b]) uf_union(&uf, a, b);
    }
    int32_t root = -1;
    for (size_t i = 0; i < m->nf; ++i) {
        if (label[i] == target || !incident(m->faces + 3*i, p->pivot)) continue;
        if (id[i] < 0 || !side[id[i]]) return 0;
        int32_t r = uf_find(&uf, id[i]);
        if (root >= 0 && r != root) return 0;
        root = r;
    }
    if (root < 0) return 0;
    for (size_t i = 0; i < m->nf; ++i)
        result[i] = id[i] >= 0 && side[id[i]] && uf_find(&uf, id[i]) == root
                    ? target : label[i];
    return 1;
}

/* Each participating label must remain one edge-connected component.
 * On an edge-manifold mesh, V - 2F + shared edges is the Euler number.
 * At a vertex, incident faces minus incident shared edges is half the
 * boundary degree. Compare pinches at the same original vertex. */
static int topology(Arena_T arena, const Patch *p, const int32_t *after)
{
    const ComponentMesh *m = p->m;
    const int32_t *labels[2] = {p->label, after};
    int32_t *degree[2];
    for (int s = 0; s < 2; ++s)
        degree[s] = ARENA_ALLOC(arena, m->nv * sizeof(int32_t));
    for (int k = 0; k < 3; ++k) {
        int32_t id = p->junction.label[k];
        int64_t chi[2] = {0, 0};
        for (int s = 0; s < 2; ++s) {
            Arena_Mark mark = Arena_save(arena);
            const int32_t *l = labels[s];
            int32_t *d = degree[s];
            memset(d, 0, m->nv * sizeof(*d));
            UnionFind uf = UF_new(arena, (int32_t)m->nf);
            int32_t faces = 0;
            for (size_t i = 0; i < m->nf; ++i) {
                if (l[i] != id) continue;
                ++faces;
                chi[s] -= 2;
                for (int j = 0; j < 3; ++j)
                    if (d[m->faces[3*i+(size_t)j]]++ == 0) ++chi[s];
            }
            for (size_t i = 0; i < p->n; ++i) {
                int32_t a = p->a[i], b = p->b[i];
                if (l[a] != id || l[b] != id) continue;
                int32_t u, v;
                if (!edge(p, i, &u, &v)) return 0;
                uf_union(&uf, a, b);
                --d[u]; --d[v]; ++chi[s];
            }
            if (faces < 1 || (int32_t)m->nf - uf.count != faces - 1) return 0;
            Arena_restore(arena, mark);
        }
        if (chi[0] != chi[1]) return 0;
        for (size_t i = 0; i < m->nv; ++i) {
            int32_t a = degree[0][i], b = degree[1][i];
            if (a < 0 || b < 0 || ((a > 1 || b > 1) && a != b)) return 0;
        }
    }
    return 1;
}

static int assess(Arena_T arena, const Patch *p, const int32_t *next,
                  const int32_t *sizes, OverlapRecutStats *s)
{
    const ComponentMesh *m = p->m;
    int lost[3] = {0};
    for (size_t i = 0; i < m->nf; ++i) {
        if (next[i] == p->label[i]) continue;
        if (!p->movable[i]) return 0;
        ++lost[index_of(&p->junction, p->label[i])];
        ++s->moved;
    }
    /* Do not let a local proposal consume a sheet or a large part of it. */
    for (int k = 0; k < 3; ++k) {
        int32_t l = p->junction.label[k];
        if ((l == s->target ? s->moved : lost[k]) > sizes[l] / 20) return 0;
    }

    int delta[RECUT_PLANES] = {0};
    int64_t axis_delta[3] = {0};
    double first = ceil(m->verts[3 * (size_t)p->pivot]) - RECUT_RADIUS;
    for (size_t i = 0; i < p->n; ++i) {
        int32_t a = p->a[i], b = p->b[i];
        int change = (next[a] != next[b]) - (p->label[a] != p->label[b]);
        if (!change) continue;
        int32_t u, v;
        if (!edge(p, i, &u, &v)) return 0;
        const float *x = m->verts + 3 * (size_t)u, *y = m->verts + 3 * (size_t)v;
        double len = sqrt(distance2(x, y));
        if (change > 0) s->inserted += len;
        else s->removed += len;
        for (int k = 0; k < 3; ++k)
            axis_delta[k] += change * (int64_t)fabs(ceil(x[k]) - ceil(y[k]));
        int lo = (int)(ceil(fmin(x[0], y[0])) - first);
        int hi = (int)(ceil(fmax(x[0], y[0])) - first);
        if (lo < 0 || hi >= RECUT_PLANES) return 0;
        delta[lo] += change;
        delta[hi] -= change;
    }
    if (!(s->removed > s->inserted) || axis_delta[0] >= 0 ||
        axis_delta[1] > 0 || axis_delta[2] > 0) return 0;
    int balance = 0;
    for (int k = 0; k < RECUT_PLANES; ++k) {
        balance += delta[k];
        if (balance > 0) return 0;
    }
    s->fewer_xy = (int32_t)-axis_delta[0];
    return topology(arena, p, next);
}

/* A single isolated triple junction between substantial, mutually
 * overlapping labels. Multi-junction networks need a joint decision. */
static int locate(Arena_T arena, Patch *p, const int32_t *sizes, const uint8_t *fixed,
                  size_t np, const int32_t *pa, const int32_t *pb)
{
    const ComponentMesh *m = p->m;
    Junction *j = ARENA_CALLOC(arena, m->nv, sizeof(*j));
    for (size_t i = 0; i < m->nf; ++i) {
        int32_t l = p->label[i];
        int small = sizes[l] < OVERLAP_MIN_FACES || (size_t)sizes[l] < m->nf / 50;
        for (int k = 0; k < 3; ++k) {
            Junction *q = j + m->faces[3*i+(size_t)k];
            if (q->count < 0) continue;
            if (small || fixed[i]) q->count = -1;
            else if (index_of(q, l) < 0) {
                if (q->count == 3) q->count = -1;
                else q->label[q->count++] = l;
            }
        }
    }
    for (size_t v = 0; v < m->nv; ++v) {
        if (j[v].count != 3) continue;
        if (p->pivot >= 0) return 0;
        p->pivot = (int32_t)v;
        p->junction = j[v];
    }
    if (p->pivot < 0) return 0;
    int conflicts = 0;
    for (size_t i = 0; i < np; ++i) {
        int a = index_of(&p->junction, p->label[pa[i]]);
        int b = index_of(&p->junction, p->label[pb[i]]);
        if (a >= 0 && b >= 0) conflicts |= 1 << (3 - a - b);
    }
    return conflicts == 7;
}

int OverlapRecut_refine(Arena_T arena, const ComponentMesh *mesh,
                        size_t n_adj, const int32_t *fa, const int32_t *fb,
                        size_t n_pairs, const int32_t *pa, const int32_t *pb,
                        int32_t n_labels, int32_t *labels, OverlapRecutStats *out)
{
    *out = (OverlapRecutStats){0};
    size_t nf = mesh->nf;
    if (n_labels < 3 || !n_pairs || nf > INT32_MAX || mesh->nv > INT32_MAX) return 0;
    Arena_Mark start = Arena_save(arena);
    int32_t *sizes = ARENA_CALLOC(arena, (size_t)n_labels, sizeof(*sizes));
    for (size_t i = 0; i < nf; ++i) {
        if (labels[i] < 0 || labels[i] >= n_labels) goto done;
        ++sizes[labels[i]];
    }
    int large = 0;
    for (int32_t l = 0; l < n_labels; ++l)
        if (sizes[l] >= OVERLAP_MIN_FACES && (size_t)sizes[l] >= nf / 50) ++large;
    if (large < 3) goto done;
    uint8_t *fixed = ARENA_CALLOC(arena, nf, 1);
    for (size_t i = 0; i < n_pairs; ++i) {
        if (labels[pa[i]] == labels[pb[i]]) goto done;
        fixed[pa[i]] = fixed[pb[i]] = 1;
    }
    uint8_t *movable = ARENA_CALLOC(arena, nf, 1);
    Patch p = {mesh, labels, fa, fb, n_adj, -1, {{0}, 0}, movable};
    Arena_Mark temp = Arena_save(arena);
    if (!locate(arena, &p, sizes, fixed, n_pairs, pa, pb)) goto done;
    Arena_restore(arena, temp);
    const float *center = mesh->verts + 3 * (size_t)p.pivot;
    for (size_t i = 0; i < nf; ++i) {
        if (fixed[i] || index_of(&p.junction, labels[i]) < 0) continue;
        movable[i] = 1;
        for (int k = 0; k < 3; ++k) {
            const float *x = mesh->verts + 3 * (size_t)mesh->faces[3*i+(size_t)k];
            if (!(distance2(x, center) <= RECUT_RADIUS * RECUT_RADIUS)) movable[i] = 0;
        }
    }
    int32_t *best = ARENA_ALLOC(arena, nf * sizeof(*best));
    int32_t *trial = ARENA_ALLOC(arena, nf * sizeof(*trial));
    double score = 0;
    for (int k = 0; k < 3; ++k) {
        OverlapRecutStats s = {0};
        s.junction = p.pivot;
        s.target = p.junction.label[k];
        Arena_Mark attempt = Arena_save(arena);
        int ok = propose(arena, &p, s.target, trial);
        Arena_restore(arena, attempt);
        if (ok && assess(arena, &p, trial, sizes, &s)) {
            double gain = s.removed - s.inserted + s.fewer_xy;
            if (gain > score) {
                score = gain;
                *out = s;
                memcpy(best, trial, nf * sizeof(*trial));
            }
        }
        Arena_restore(arena, attempt);
    }
    if (out->moved) memcpy(labels, best, nf * sizeof(*best));
done:
    Arena_restore(arena, start);
    return out->moved != 0;
}
