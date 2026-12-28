/*
 * l1sync_wrap.cpp -- exact weighted-L1 integer synchronisation via LEMON NetworkSimplex.
 *
 * Compiles as C++17 (like gco_wrap.cpp).  The construction follows docs/wrap-index-l1-sync-mincost-flow-2026-10-13.md
 * section 5 exactly: two arcs per relation (a->b cost -t cap W, b->a cost +t cap W), zero supplies, labels
 * x = -potential, per-component gauge, and the primal/dual equality as the correctness assertion.
 */
#include "l1sync.h"

#include <lemon/static_graph.h>
#include <lemon/network_simplex.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <utility>
#include <vector>

namespace {

typedef long long Int;

struct Dsu {
    std::vector<int32_t> p;
    explicit Dsu(int32_t n) : p(n) { std::iota(p.begin(), p.end(), 0); }
    int32_t find(int32_t v) { while (p[v] != v) { p[v] = p[p[v]]; v = p[v]; } return v; }
    void unite(int32_t a, int32_t b) { a = find(a); b = find(b); if (a != b) { if (a < b) p[b] = a; else p[a] = b; } }
};

/* up: the cost a unit above the target, dn: below it (the same array for the symmetric problem) */
int solve_impl(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const int32_t *t, const double *up, const double *dn,
               double weight_scale, int32_t *x, int64_t *flow, L1SyncStats *st)
{
    const auto t0 = std::chrono::steady_clock::now();
    if (st) { *st = L1SyncStats(); }
    if (n < 0 || m < 0 || (n > 0 && !x) || (m > 0 && (!a || !b || !t || !up || !dn)) || !(weight_scale > 0)) return 1;
    for (int32_t v = 0; v < n; v++) x[v] = 0;
    if (flow) for (int32_t e = 0; e < m; e++) flow[e] = 0;
    if (n == 0 || m == 0) { if (st) st->seconds = 0; return 0; }

    /* integer capacities; relations that round to nothing are dropped */
    std::vector<Int> cap(m, 0), low(m, 0);
    std::vector<int32_t> used; used.reserve(m);
    for (int32_t e = 0; e < m; e++) {
        if (a[e] < 0 || a[e] >= n || b[e] < 0 || b[e] >= n || a[e] == b[e] || !(up[e] >= 0) || !(dn[e] >= 0)) continue;
        const double c = std::floor(weight_scale * up[e] + 0.5), d = std::floor(weight_scale * dn[e] + 0.5);
        if (c < 1 && d < 1) continue;
        cap[e] = (Int)c; low[e] = (Int)d; used.push_back(e);
    }
    const int32_t mu = (int32_t)used.size();
    if (mu == 0) { if (st) st->seconds = 0; return 0; }

    /* components (gauges) and the compact site set */
    Dsu dsu(n);
    std::vector<char> touched(n, 0);
    for (int32_t e : used) { dsu.unite(a[e], b[e]); touched[a[e]] = 1; touched[b[e]] = 1; }

    /* arc list sorted by source then target then relation: StaticDigraph::build needs it sorted by source, and the
     * order is a pure function of the input, so the solve is deterministic */
    struct ArcRec { int32_t src, dst, rel; signed char sign; };
    std::vector<ArcRec> arcs; arcs.reserve((size_t)mu * 2);
    for (int32_t e : used) {
        if (low[e] > 0) arcs.push_back({a[e], b[e], e, +1});
        if (cap[e] > 0) arcs.push_back({b[e], a[e], e, -1});
    }
    std::sort(arcs.begin(), arcs.end(), [](const ArcRec &p, const ArcRec &q) {
        if (p.src != q.src) return p.src < q.src;
        if (p.dst != q.dst) return p.dst < q.dst;
        if (p.rel != q.rel) return p.rel < q.rel;
        return p.sign > q.sign;
    });
    std::vector<std::pair<int, int>> pairs(arcs.size());
    for (size_t i = 0; i < arcs.size(); i++) pairs[i] = std::make_pair((int)arcs[i].src, (int)arcs[i].dst);

    lemon::StaticDigraph g;
    g.build(n, pairs.begin(), pairs.end());
    lemon::StaticDigraph::ArcMap<Int> cost(g), upper(g);
    for (size_t i = 0; i < arcs.size(); i++) {
        const lemon::StaticDigraph::Arc arc = g.arcFromId((int)i);
        cost[arc] = arcs[i].sign > 0 ? -(Int)t[arcs[i].rel] : (Int)t[arcs[i].rel];
        upper[arc] = arcs[i].sign > 0 ? low[arcs[i].rel] : cap[arcs[i].rel];
    }
    lemon::NetworkSimplex<lemon::StaticDigraph, Int, Int> ns(g);
    ns.costMap(cost).upperMap(upper);
    const auto rc = ns.run();
    if (rc != lemon::NetworkSimplex<lemon::StaticDigraph, Int, Int>::OPTIMAL) return 2;

    /* labels: x = -potential, gauge per component on its lowest site id */
    std::vector<Int> pot(n, 0);
    for (int32_t v = 0; v < n; v++) pot[v] = -ns.potential(g.nodeFromId(v));
    std::vector<Int> root_pot(n, 0);
    for (int32_t v = 0; v < n; v++) if (touched[v] && dsu.find(v) == v) root_pot[v] = pot[v];
    for (int32_t v = 0; v < n; v++) {
        if (!touched[v]) { x[v] = 0; continue; }
        const Int val = pot[v] - root_pot[dsu.find(v)];
        x[v] = (int32_t)val;
    }
    /* flows per relation and the primal/dual check */
    std::vector<Int> frel(m, 0);
    for (size_t i = 0; i < arcs.size(); i++) {
        const Int f = ns.flow(g.arcFromId((int)i));
        frel[arcs[i].rel] += arcs[i].sign > 0 ? f : -f;
    }
    Int objective = 0; int32_t violated = 0, saturated = 0, components = 0;
    for (int32_t e : used) {
        const Int res = (Int)x[b[e]] - (Int)x[a[e]] - (Int)t[e];
        objective += res < 0 ? -res * low[e] : res * cap[e];
        if (res != 0) violated++;
        if (frel[e] == low[e] || frel[e] == -cap[e]) saturated++;
    }
    for (int32_t v = 0; v < n; v++) if (touched[v] && dsu.find(v) == v) components++;
    const Int dual = -ns.totalCost();
    if (flow) for (int32_t e = 0; e < m; e++) flow[e] = frel[e];
    if (st) {
        st->objective = objective; st->dual = dual; st->sites = 0;
        for (int32_t v = 0; v < n; v++) st->sites += touched[v] ? 1 : 0;
        st->relations = mu; st->components = components; st->violated = violated; st->saturated = saturated;
        st->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    if (objective != dual) {
        std::fprintf(stderr, "L1Sync_solve: primal objective %lld != dual %lld (build error)\n", (long long)objective, (long long)dual);
        return 3;
    }
    return 0;
}

/* brute force over x in [-range, range]^n with x[0] = 0 (the gauge) */
Int brute_force(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const int32_t *t, const double *up, const double *dn, int range)
{
    std::vector<int> x(n, -range); x[0] = 0;
    Int best = -1;
    for (;;) {
        double f = 0;
        for (int32_t e = 0; e < m; e++) { const int r = x[b[e]] - x[a[e]] - t[e]; f += r > 0 ? up[e] * r : -dn[e] * r; }
        const Int fi = (Int)std::floor(f + 0.5);
        if (best < 0 || fi < best) best = fi;
        int32_t k = 1;
        while (k < n) { if (++x[k] <= range) break; x[k] = -range; k++; }
        if (k >= n) break;
    }
    return best;
}

uint32_t rng_state = 12345u;
uint32_t rng_next(void) { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

} // namespace

#include "l1sync_large.inc"

extern "C" {

int L1Sync_solve(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const int32_t *t, const double *w,
                 double weight_scale, int32_t *x, int64_t *flow, L1SyncStats *st)
{
    try {
        return solve_impl(n, m, a, b, t, w, w, weight_scale, x, flow, st);
    } catch (std::exception &e) {
        std::fprintf(stderr, "L1Sync_solve: exception: %s\n", e.what());
        return 2;
    } catch (...) {
        std::fprintf(stderr, "L1Sync_solve: unknown exception\n");
        return 2;
    }
}

int L1Sync_solve_sides(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const int32_t *t, const double *up, const double *dn,
                       double weight_scale, int32_t *x, L1SyncStats *st)
{
    try {
        return solve_impl(n, m, a, b, t, up, dn, weight_scale, x, nullptr, st);
    } catch (std::exception &e) {
        std::fprintf(stderr, "L1Sync_solve_sides: exception: %s\n", e.what());
        return 2;
    } catch (...) {
        std::fprintf(stderr, "L1Sync_solve_sides: unknown exception\n");
        return 2;
    }
}

int L1Sync_selftest(void)
{
    int fails = 0;
    auto check = [&](bool ok, const char *what) { if (!ok) { std::fprintf(stderr, "  l1sync FAIL: %s\n", what); fails++; } };
    L1SyncStats st;
    {   /* consistent triangle: a->b 1, b->c 1, a->c 2 */
        const int32_t A[] = {0, 1, 0}, B[] = {1, 2, 2}, T[] = {1, 1, 2}; const double W[] = {1, 1, 1};
        int32_t x[3]; int64_t f[3];
        const int rc = L1Sync_solve(3, 3, A, B, T, W, 1000.0, x, f, &st);
        check(rc == 0 && st.objective == 0 && x[0] == 0 && x[1] == 1 && x[2] == 2, "consistent triangle");
    }
    {   /* contradicted triangle, equal weights: one relation must give (objective = one weight) */
        const int32_t A[] = {0, 1, 0}, B[] = {1, 2, 2}, T[] = {1, 1, 1}; const double W[] = {1, 1, 1};
        int32_t x[3]; int64_t f[3];
        const int rc = L1Sync_solve(3, 3, A, B, T, W, 1000.0, x, f, &st);
        check(rc == 0 && st.objective == 1000 && st.violated == 1, "contradicted triangle");
        check(st.saturated >= 1, "contradicted triangle: the violated relation is saturated");
    }
    {   /* contradicted triangle, a heavy relation: the heavy one is kept */
        const int32_t A[] = {0, 1, 0}, B[] = {1, 2, 2}, T[] = {1, 1, 1}; const double W[] = {1, 1, 5};
        int32_t x[3]; int64_t f[3];
        const int rc = L1Sync_solve(3, 3, A, B, T, W, 1000.0, x, f, &st);
        check(rc == 0 && st.objective == 1000 && x[2] - x[0] == 1, "heavy relation kept");
    }
    {   /* two components and an isolated site: independent gauges, both exact */
        const int32_t A[] = {0, 1, 3}, B[] = {1, 2, 4}, T[] = {-1, 2, 3}; const double W[] = {2, 2, 2};
        int32_t x[6]; int64_t f[3];
        const int rc = L1Sync_solve(6, 3, A, B, T, W, 1000.0, x, f, &st);
        check(rc == 0 && st.objective == 0 && st.components == 2 && x[0] == 0 && x[1] == -1 && x[2] == 1 && x[3] == 0 && x[4] == 3 && x[5] == 0,
              "two components");
    }
    {   /* random small graphs against brute force (integer weights, scale 1) */
        for (int trial = 0; trial < 60; trial++) {
            const int32_t n = 4 + (int32_t)(rng_next() % 3);          /* 4..6 */
            const int32_t m = n + (int32_t)(rng_next() % (2 * (uint32_t)n));
            std::vector<int32_t> A(m), B(m), T(m); std::vector<double> W(m);
            for (int32_t e = 0; e < m; e++) {
                A[e] = (int32_t)(rng_next() % (uint32_t)n); B[e] = (int32_t)(rng_next() % (uint32_t)n);
                if (B[e] == A[e]) B[e] = (A[e] + 1) % n;
                T[e] = (int32_t)(rng_next() % 5) - 2; W[e] = 1.0 + (double)(rng_next() % 3);
            }
            std::vector<int32_t> x(n); std::vector<int64_t> f(m);
            const int rc = L1Sync_solve(n, m, A.data(), B.data(), T.data(), W.data(), 1.0, x.data(), f.data(), &st);
            const Int bf = brute_force(n, m, A.data(), B.data(), T.data(), W.data(), W.data(), 4);
            /* the solver's gauge differs from the brute force's (x[0] = 0 only in one component); compare objectives */
            if (!(rc == 0 && st.objective == bf)) {
                std::fprintf(stderr, "  trial %d: rc %d objective %lld brute %lld\n", trial, rc, (long long)st.objective, (long long)bf);
                check(false, "random graph vs brute force");
            }
            /* determinism */
            std::vector<int32_t> y(n);
            L1Sync_solve(n, m, A.data(), B.data(), T.data(), W.data(), 1.0, y.data(), nullptr, nullptr);
            check(x == y, "determinism");
        }
    }
    {   /* a cost for each side: "at least 1" three times around a triangle costs one of them; a free side costs nothing */
        const int32_t A[] = {0, 1, 2}, B[] = {1, 2, 0}, T[] = {1, 1, -1}; const double U[] = {0, 0, 0}, D[] = {3, 2, 5}; int32_t x[3];
        int rc = L1Sync_solve_sides(3, 3, A, B, T, U, D, 1000.0, x, &st);
        check(rc == 0 && st.objective == 2000 && x[1] == 1 && x[2] == 1, "one-sided triangle");
        const int32_t T2[] = {1, 1, -4}; rc = L1Sync_solve_sides(3, 3, A, B, T2, U, D, 1000.0, x, &st);
        check(rc == 0 && st.objective == 0, "one-sided triangle with room");
        for (int trial = 0; trial < 120; trial++) {
            const int32_t n = 4 + (int32_t)(rng_next() % 3), m = n + (int32_t)(rng_next() % (2 * (uint32_t)n));
            std::vector<int32_t> P(m), Q(m), R(m), y(n); std::vector<double> V(m), W(m);
            for (int32_t e = 0; e < m; e++) {
                P[e] = (int32_t)(rng_next() % (uint32_t)n); Q[e] = (int32_t)(rng_next() % (uint32_t)n); if (Q[e] == P[e]) Q[e] = (P[e] + 1) % n;
                R[e] = (int32_t)(rng_next() % 5) - 2; V[e] = (double)(rng_next() % 4); W[e] = 1.0 + (double)(rng_next() % 3); if (rng_next() % 2) std::swap(V[e], W[e]);
            }
            const int r = L1Sync_solve_sides(n, m, P.data(), Q.data(), R.data(), V.data(), W.data(), 1.0, y.data(), &st);
            check(r == 0 && st.objective == brute_force(n, m, P.data(), Q.data(), R.data(), V.data(), W.data(), 6), "random graph with a cost for each side vs brute force");
        }
    }
    {   /* a long chain plus a few loop-closing relations: exact and fast */
        const int32_t n = 20000, m = n - 1 + 200;
        std::vector<int32_t> A(m), B(m), T(m); std::vector<double> W(m);
        for (int32_t e = 0; e < n - 1; e++) { A[e] = e; B[e] = e + 1; T[e] = (int32_t)(rng_next() % 3) - 1; W[e] = 2.0; }
        std::vector<int32_t> truth(n, 0);
        for (int32_t v = 1; v < n; v++) truth[v] = truth[v - 1] + T[v - 1];
        for (int32_t e = n - 1; e < m; e++) {
            A[e] = (int32_t)(rng_next() % (uint32_t)n); B[e] = (int32_t)(rng_next() % (uint32_t)n);
            if (B[e] == A[e]) B[e] = (A[e] + 1) % n;
            T[e] = truth[B[e]] - truth[A[e]]; W[e] = 1.0;
        }
        std::vector<int32_t> x(n);
        const int rc = L1Sync_solve(n, m, A.data(), B.data(), T.data(), W.data(), 1000.0, x.data(), nullptr, &st);
        bool same = rc == 0 && st.objective == 0;
        for (int32_t v = 0; same && v < n; v++) same = x[v] == truth[v];
        check(same, "chain with consistent closures");
        std::fprintf(stderr, "  l1sync chain: %d sites, %d relations, %.3f s\n", n, m, st.seconds);
    }
    fails += L1Sync_large_selftest();
    std::fprintf(stderr, "l1sync selftest: %d failure(s)\n", fails);
    return fails;
}

} // extern "C"
