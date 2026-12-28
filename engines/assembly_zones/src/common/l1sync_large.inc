








#include <lemon/cost_scaling.h>
#include <map>
#include <queue>
#include <tuple>

namespace {

struct Link { int32_t a, b; Int t, up, dn; };      /* costs up for every unit of x_b - x_a above t, dn below */

/* every link from the lower site to the higher one, links with the same target summed; the cost of a link from a site to itself is fixed */
void merge_links(std::vector<Link> &e, Int *fixed)
{
    size_t k = 0;
    for (size_t i = 0; i < e.size(); i++) {
        Link l = e[i];
        if (l.a == l.b) { *fixed += l.t > 0 ? l.dn * l.t : -l.up * l.t; continue; }
        if (l.a > l.b) { std::swap(l.a, l.b); std::swap(l.up, l.dn); l.t = -l.t; }
        e[k++] = l;
    }
    e.resize(k);
    std::sort(e.begin(), e.end(), [](const Link &p, const Link &q) { return p.a != q.a ? p.a < q.a : p.b != q.b ? p.b < q.b : p.t < q.t; });
    k = 0;
    for (size_t i = 0; i < e.size(); i++) {
        if (k && e[k - 1].a == e[i].a && e[k - 1].b == e[i].b && e[k - 1].t == e[i].t) { e[k - 1].up += e[i].up; e[k - 1].dn += e[i].dn; }
        else e[k++] = e[i];
    }
    e.resize(k);
}

/* half of the sites, another half every round, always the same ones: a site of this half may follow one of the other */
bool follows(int32_t v, int round)
{
    uint64_t h = ((uint64_t)(uint32_t)v + 1) * 0x9E3779B97F4A7C15ull + (uint64_t)round * 0xD1B54A32D192ED03ull;
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 27; h *= 0x94D049BB133111EBull; h ^= h >> 31;
    return (h & 1) != 0;
}

/* x[v] = x[rep[v]] + off[v] afterwards; returns the rounds */
int shrink_links(int32_t n, std::vector<Link> &e, std::vector<int32_t> &rep, std::vector<Int> &off, Int *fixed)
{
    std::vector<Int> held(n), move(n); std::vector<int32_t> into(n); int round = 0;
    for (int idle = 0; round < 400 && idle < 6 && !e.empty(); round++) {
        std::fill(held.begin(), held.end(), 0); std::fill(into.begin(), into.end(), -1); size_t moved = 0;
        for (const Link &l : e) { const Int most = std::max(l.up, l.dn); held[l.a] += most; held[l.b] += most; }
        for (const Link &l : e) {
            const Int least = std::min(l.up, l.dn), most = std::max(l.up, l.dn); if (least <= 0) continue;
            const bool fa = follows(l.a, round), fb = follows(l.b, round); if (fa == fb) continue;
            if (fa && into[l.a] < 0 && least >= held[l.a] - most) { into[l.a] = l.b; move[l.a] = -l.t; moved++; }
            if (fb && into[l.b] < 0 && least >= held[l.b] - most) { into[l.b] = l.a; move[l.b] = l.t; moved++; }
        }
        idle = moved * 10000 < e.size() ? idle + 1 : 0;
        if (!moved) continue;
        for (int32_t v = 0; v < n; v++) { const int32_t r = rep[v]; if (into[r] >= 0) { off[v] += move[r]; rep[v] = into[r]; } }
        for (Link &l : e) {
            if (into[l.b] >= 0) { l.t -= move[l.b]; l.b = into[l.b]; }
            if (into[l.a] >= 0) { l.t += move[l.a]; l.a = into[l.a]; }
        }
        merge_links(e, fixed);
    }
    return round;
}

template <class Solver> int flow_labels(int32_t n, const std::vector<Link> &e, std::vector<Int> &x, Int *dual)
{
    struct Arc { int32_t src, dst; Int cost, cap; };
    std::vector<Arc> arcs; arcs.reserve(2 * e.size());
    for (const Link &l : e) { if (l.dn > 0) arcs.push_back({l.a, l.b, -l.t, l.dn}); if (l.up > 0) arcs.push_back({l.b, l.a, l.t, l.up}); }
    if (arcs.size() > (size_t)INT32_MAX / 2) return 2;
    std::sort(arcs.begin(), arcs.end(), [](const Arc &p, const Arc &q) { return p.src != q.src ? p.src < q.src : p.dst != q.dst ? p.dst < q.dst : p.cost != q.cost ? p.cost < q.cost : p.cap < q.cap; });
    std::vector<std::pair<int, int>> ends(arcs.size()); for (size_t i = 0; i < arcs.size(); i++) ends[i] = std::make_pair((int)arcs[i].src, (int)arcs[i].dst);
    lemon::StaticDigraph g; g.build(n, ends.begin(), ends.end()); lemon::StaticDigraph::ArcMap<Int> cost(g), cap(g);
    for (size_t i = 0; i < arcs.size(); i++) { cost[g.arcFromId((int)i)] = arcs[i].cost; cap[g.arcFromId((int)i)] = arcs[i].cap; }
    Solver s(g); s.costMap(cost).upperMap(cap); if (s.run() != Solver::OPTIMAL) return 2;
    x.assign(n, 0); for (int32_t v = 0; v < n; v++) x[v] = -s.potential(g.nodeFromId(v));
    *dual = -s.template totalCost<Int>(); return 0;
}

int solve_large(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const int32_t *t, const double *up, const double *dn,
                double weight_scale, int32_t simplex_up_to, int32_t *x, L1SyncStats *st, int32_t left[2])
{
    const auto t0 = std::chrono::steady_clock::now(); L1SyncStats s = L1SyncStats(); if (st) *st = s; if (left) left[0] = left[1] = 0;
    if (n < 0 || m < 0 || (n > 0 && !x) || (m > 0 && (!a || !b || !t || !up || !dn)) || !(weight_scale > 0)) return 1;
    for (int32_t v = 0; v < n; v++) x[v] = 0;
    std::vector<Link> all; all.reserve((size_t)m); Dsu dsu(n); std::vector<char> touched((size_t)n, 0);
    for (int32_t e = 0; e < m; e++) {      /* the same relations, rounded the same way, as in solve_impl */
        if (a[e] < 0 || a[e] >= n || b[e] < 0 || b[e] >= n || a[e] == b[e] || !(up[e] >= 0) || !(dn[e] >= 0)) continue;
        const double c = std::floor(weight_scale * up[e] + 0.5), d = std::floor(weight_scale * dn[e] + 0.5); if (c < 1 && d < 1) continue;
        all.push_back({a[e], b[e], (Int)t[e], (Int)c, (Int)d}); dsu.unite(a[e], b[e]); touched[a[e]] = touched[b[e]] = 1;
    }
    if (all.empty()) return 0;
    std::vector<int32_t> rep(n); std::iota(rep.begin(), rep.end(), 0); std::vector<Int> off(n, 0), value(n, 0); Int fixed = 0, dual = 0;
    {
        std::vector<Link> e = all; merge_links(e, &fixed); shrink_links(n, e, rep, off, &fixed);
        std::vector<int32_t> id(n, -1), site; for (const Link &l : e) { id[l.a] = id[l.b] = 0; }
        for (int32_t v = 0; v < n; v++) if (id[v] >= 0) { id[v] = (int32_t)site.size(); site.push_back(v); }
        for (Link &l : e) { l.a = id[l.a]; l.b = id[l.b]; }
        if (left) { left[0] = (int32_t)site.size(); left[1] = (int32_t)std::min(e.size(), (size_t)INT32_MAX); }
        if (!e.empty()) {
            std::vector<Int> y; const int32_t k = (int32_t)site.size();
            const int rc = k <= simplex_up_to ? flow_labels<lemon::NetworkSimplex<lemon::StaticDigraph, Int, Int>>(k, e, y, &dual)
                                              : flow_labels<lemon::CostScaling<lemon::StaticDigraph, Int, Int>>(k, e, y, &dual);
            if (rc) return rc;
            for (int32_t v = 0; v < k; v++) value[site[v]] = y[v];
        }
    }
    std::vector<Int> z(n); for (int32_t v = 0; v < n; v++) z[v] = value[rep[v]] + off[v];
    for (int32_t v = 0; v < n; v++) if (touched[v]) { const Int d = z[v] - z[dsu.find(v)]; if (d > INT32_MAX || d < -INT32_MAX) return 2; x[v] = (int32_t)d; s.sites++; s.components += dsu.find(v) == v; }
    for (const Link &l : all) { const Int q = (Int)x[l.b] - (Int)x[l.a] - l.t; s.objective += q > 0 ? q * l.up : -q * l.dn; s.violated += q != 0; }
    s.dual = dual + fixed; s.relations = (int32_t)all.size(); s.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); if (st) *st = s;
    if (s.objective != s.dual) { std::fprintf(stderr, "L1Sync_solve_large: primal objective %lld != dual %lld (build error)\n", (long long)s.objective, (long long)s.dual); return 3; }
    return 0;
}

/* The largest groups of sites that hold together by `least` on their own: every way of splitting such a group cuts relations
 * between its own sites that weigh at least `least` together.  Nagamochi and Ibaraki's order (the site held most by those already
 * met comes next; one held by `least` or more is tied to the site that tipped it) shrinks the graph without touching a lighter
 * cut; a shrunken site held by less than `least` in all is such a cut, and its relations go.  What was tied before may have leant
 * on them, so everything is asked again until nothing goes.  rounds: how often. */
int tied(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const double *w, double weight_scale, double least, int32_t *label, int32_t *rounds)
{
    if (n < 0 || m < 0 || (n > 0 && !label) || (m > 0 && (!a || !b || !w)) || !(weight_scale > 0) || !(least > 0)) return 1;
    struct Tie { int32_t a, b, id; Int w; };
    const Int want = (Int)std::ceil(weight_scale * least - 1e-9); std::vector<Tie> all, e;
    for (int32_t i = 0; i < m; i++) if (a[i] >= 0 && a[i] < n && b[i] >= 0 && b[i] < n && a[i] != b[i] && w[i] > 0) { const double c = std::floor(weight_scale * w[i] + 0.5); if (c >= 1) all.push_back({a[i], b[i], 0, (Int)c}); }
    std::vector<Int> held(n), weight; std::vector<size_t> at((size_t)n + 1), next((size_t)n + 1); std::vector<int32_t> to; std::vector<char> met(n), gone; Dsu dsu(n); if (rounds) *rounds = 0;
    for (bool cut = true; cut;) {
        cut = false; if (rounds) ++*rounds;
        std::iota(dsu.p.begin(), dsu.p.end(), 0); gone.assign(all.size(), 0); for (size_t i = 0; i < all.size(); i++) all[i].id = (int32_t)i;
        for (e = all;;) {
            size_t k = 0; for (size_t i = 0; i < e.size(); i++) { Tie l = e[i]; l.a = dsu.find(l.a); l.b = dsu.find(l.b); if (l.a != l.b) e[k++] = l; }
            e.resize(k); if (e.empty()) break;
            std::fill(held.begin(), held.end(), 0); for (const Tie &l : e) { held[l.a] += l.w; held[l.b] += l.w; }
            k = 0; for (size_t i = 0; i < e.size(); i++) { if (held[e[i].a] >= want && held[e[i].b] >= want) e[k++] = e[i]; else gone[e[i].id] = 1; }
            if (k < e.size()) { e.resize(k); cut = true; continue; }
            std::fill(at.begin(), at.end(), 0); for (const Tie &l : e) { at[(size_t)l.a + 1]++; at[(size_t)l.b + 1]++; }
            for (int32_t v = 0; v < n; v++) at[(size_t)v + 1] += at[v];
            next = at; to.resize(2 * e.size()); weight.resize(2 * e.size());
            for (const Tie &l : e) { to[next[l.a]] = l.b; weight[next[l.a]++] = l.w; to[next[l.b]] = l.a; weight[next[l.b]++] = l.w; }
            std::fill(held.begin(), held.end(), 0); std::fill(met.begin(), met.end(), 0); std::priority_queue<std::pair<Int, int32_t>> heap; size_t joined = 0;
            for (int32_t s = 0; s < n; s++) {
                if (met[s] || at[s] == at[(size_t)s + 1]) continue;
                heap.push(std::make_pair((Int)0, s));
                while (!heap.empty()) {
                    const std::pair<Int, int32_t> h = heap.top(); heap.pop(); const int32_t v = h.second; if (met[v] || h.first != held[v]) continue;
                    met[v] = 1;
                    for (size_t i = at[v]; i < at[(size_t)v + 1]; i++) {
                        const int32_t u = to[i]; if (met[u]) continue;
                        held[u] += weight[i]; if (held[u] >= want && dsu.find(u) != dsu.find(v)) { dsu.unite(u, v); joined++; }
                        heap.push(std::make_pair(held[u], u));
                    }
                }
            }
            if (!joined) return 3;      /* cannot be: the last site met is held by all its relations */
        }
        size_t k = 0; for (size_t i = 0; i < all.size(); i++) if (!gone[i]) all[k++] = all[i];
        all.resize(k);
    }
    for (int32_t v = 0; v < n; v++) label[v] = dsu.find(v);
    return 0;
}

/* Parts smaller than `small` join a part they are tied to, the strongest tie first; the ties of two parts that became one add up.  Two parts of `small` or more are
 * never joined to each other.  label: the parts on entry (any site's number names its part), their lowest sites on return.  joined: how many went. */
int attach(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const double *w, double weight_scale, const double *size, double small, int32_t *label, int32_t *joined)
{
    if (n < 0 || m < 0 || (n > 0 && (!label || !size)) || (m > 0 && (!a || !b || !w)) || !(weight_scale > 0) || !(small >= 0)) return 1;
    for (int32_t v = 0; v < n; v++) if (label[v] < 0 || label[v] >= n) return 1;
    std::vector<double> area(n, 0.0); std::vector<std::map<int32_t, Int>> tie(n); std::vector<char> alive(n, 0); Dsu dsu(n); if (joined) *joined = 0;
    for (int32_t v = 0; v < n; v++) { area[label[v]] += size[v]; alive[label[v]] = 1; }
    for (int32_t i = 0; i < m; i++) if (a[i] >= 0 && a[i] < n && b[i] >= 0 && b[i] < n && label[a[i]] != label[b[i]] && w[i] > 0) { const Int c = (Int)std::floor(weight_scale * w[i] + 0.5); if (c < 1) continue; tie[label[a[i]]][label[b[i]]] += c; tie[label[b[i]]][label[a[i]]] += c; }
    std::priority_queue<std::tuple<Int, int32_t, int32_t>> heap; for (int32_t p = 0; p < n; p++) for (const auto &t : tie[p]) if (p < t.first) heap.push(std::make_tuple(t.second, -p, -t.first));
    while (!heap.empty()) {
        const std::tuple<Int, int32_t, int32_t> h = heap.top(); heap.pop(); int32_t p = -std::get<1>(h), q = -std::get<2>(h);
        if (!alive[p] || !alive[q] || (area[p] >= small && area[q] >= small)) continue;
        const auto now = tie[p].find(q); if (now == tie[p].end() || now->second != std::get<0>(h)) continue;
        if (tie[p].size() < tie[q].size()) std::swap(p, q);          /* q's few ties go over to p */
        alive[q] = 0; area[p] += area[q]; dsu.unite(p, q); tie[p].erase(q); if (joined) ++*joined;
        for (const auto &t : tie[q]) if (t.first != p) { const Int c = tie[p][t.first] += t.second; tie[t.first][p] = c; tie[t.first].erase(q); heap.push(std::make_tuple(c, -std::min(p, t.first), -std::max(p, t.first))); }
        std::map<int32_t, Int>().swap(tie[q]);
    }
    std::vector<int32_t> low(n, -1); for (int32_t v = 0; v < n; v++) { const int32_t p = dsu.find(label[v]); if (low[p] < 0) low[p] = v; label[v] = low[p]; }
    return 0;
}

} // namespace

extern "C" {

int L1Sync_solve_large(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const int32_t *t, const double *up, const double *dn,
                       double weight_scale, int32_t simplex_up_to, int32_t *x, L1SyncStats *st, int32_t left[2])
{
    try { return solve_large(n, m, a, b, t, up, dn, weight_scale, simplex_up_to < 0 ? 100000 : simplex_up_to, x, st, left); }
    catch (std::exception &e) { std::fprintf(stderr, "L1Sync_solve_large: exception: %s\n", e.what()); return 2; }
    catch (...) { std::fprintf(stderr, "L1Sync_solve_large: unknown exception\n"); return 2; }
}

int L1Sync_tied(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const double *w, double weight_scale, double least, int32_t *label, int32_t *rounds)
{
    try { return tied(n, m, a, b, w, weight_scale, least, label, rounds); }
    catch (std::exception &e) { std::fprintf(stderr, "L1Sync_tied: exception: %s\n", e.what()); return 2; }
    catch (...) { std::fprintf(stderr, "L1Sync_tied: unknown exception\n"); return 2; }
}

int L1Sync_attach(int32_t n, int32_t m, const int32_t *a, const int32_t *b, const double *w, double weight_scale, const double *size, double small, int32_t *label, int32_t *joined)
{
    try { return attach(n, m, a, b, w, weight_scale, size, small, label, joined); }
    catch (std::exception &e) { std::fprintf(stderr, "L1Sync_attach: exception: %s\n", e.what()); return 2; }
    catch (...) { std::fprintf(stderr, "L1Sync_attach: unknown exception\n"); return 2; }
}

int L1Sync_large_selftest(void)
{
    int fails = 0; L1SyncStats p, q; int32_t left[2]; size_t gone = 0, cut = 0, whole = 0, went = 0, stayed = 0;
    for (int trial = 0; trial < 400; trial++) {     /* small against brute force, larger against L1Sync_solve_sides; both flow solvers */
        const bool small = trial < 150; const int32_t n = small ? 4 + (int32_t)(rng_next() % 3) : 20 + (int32_t)(rng_next() % 200), m = n + (int32_t)(rng_next() % (3 * (uint32_t)n));
        std::vector<int32_t> A(m), B(m), T(m), x(n), y(n); std::vector<double> U(m), D(m);
        for (int32_t e = 0; e < m; e++) {
            A[e] = (int32_t)(rng_next() % (uint32_t)n); B[e] = small || rng_next() % 4 == 0 ? (int32_t)(rng_next() % (uint32_t)n) : (A[e] + 1 + (int32_t)(rng_next() % 5)) % n; if (B[e] == A[e]) B[e] = (A[e] + 1) % n;
            T[e] = (int32_t)(rng_next() % 5) - 2; U[e] = 1.0 + (double)(rng_next() % 9); D[e] = rng_next() % 3 ? U[e] : (double)(rng_next() % 9); if (rng_next() % 5 == 0) U[e] = 0;
        }
        const int r = L1Sync_solve_large(n, m, A.data(), B.data(), T.data(), U.data(), D.data(), 1.0, trial % 2 ? 0 : -1, x.data(), &p, left); gone += left[0] < n;
        if (small) { if (r || p.objective != brute_force(n, m, A.data(), B.data(), T.data(), U.data(), D.data(), 6)) fails++; }
        else { const int k = L1Sync_solve_sides(n, m, A.data(), B.data(), T.data(), U.data(), D.data(), 1.0, y.data(), &q); if (r || k || p.objective != q.objective || p.components != q.components) fails++; }
        L1Sync_solve_large(n, m, A.data(), B.data(), T.data(), U.data(), D.data(), 1.0, trial % 2 ? 0 : -1, y.data(), nullptr, nullptr); if (x != y) fails++;
    }
    for (int trial = 0; trial < 300; trial++) {     /* tied: against every group of sites and every way of splitting it */
        const int32_t n = 3 + (int32_t)(rng_next() % 6), m = (int32_t)(rng_next() % (3 * (uint32_t)n)); const Int want = 1 + (Int)(rng_next() % 12);
        std::vector<int32_t> A(m), B(m), l(n), best(n); std::vector<double> W(m);
        for (int32_t e = 0; e < m; e++) { A[e] = (int32_t)(rng_next() % (uint32_t)n); B[e] = (int32_t)(rng_next() % (uint32_t)n); W[e] = (double)(rng_next() % 7); }
        std::vector<uint32_t> most(n); for (int32_t v = 0; v < n; v++) most[v] = 1u << v;
        for (uint32_t set = 1; set < (1u << n); set++) {
            bool holds = true;
            for (uint32_t half = (set - 1) & set; half && holds; half = (half - 1) & set) {
                Int c = 0; for (int32_t e = 0; e < m; e++) if ((set >> A[e] & 1) && (set >> B[e] & 1) && (half >> A[e] & 1) != (half >> B[e] & 1)) c += (Int)W[e];
                holds = c >= want;
            }
            for (int32_t v = 0; holds && v < n; v++) if (set >> v & 1) most[v] |= set;      /* two that overlap hold together too */
        }
        if (L1Sync_tied(n, m, A.data(), B.data(), W.data(), 1.0, (double)want, l.data(), nullptr)) fails++;
        for (int32_t u = 0; u < n; u++) for (int32_t v = u + 1; v < n; v++) { const bool one = (most[u] >> v & 1) != 0; if (one != (l[u] == l[v])) fails++; cut += !one; whole += one; }
    }
    for (int trial = 0; trial < 300; trial++) {     /* attach: against looking through all pairs of parts again after every step */
        const int32_t n = 2 + (int32_t)(rng_next() % 30), m = (int32_t)(rng_next() % (4 * (uint32_t)n)); const double small = 1 + (double)(rng_next() % 12); int32_t joined = 0, steps = 0;
        std::vector<int32_t> A(m), B(m), l(n), z(n); std::vector<double> W(m), size(n);
        for (int32_t v = 0; v < n; v++) { size[v] = 1 + (double)(rng_next() % 5); z[v] = l[v] = rng_next() % 3 ? v : (int32_t)(rng_next() % (uint32_t)(v + 1)); }
        for (int32_t e = 0; e < m; e++) { A[e] = (int32_t)(rng_next() % (uint32_t)n); B[e] = (int32_t)(rng_next() % (uint32_t)n); W[e] = (double)(rng_next() % 1000003) - 1000; }
        for (;; steps++) {
            Int most = 0; int32_t i = -1, j = -1; std::vector<double> area(n, 0.0); for (int32_t v = 0; v < n; v++) area[z[v]] += size[v];
            for (int32_t s = 0; s < n; s++) for (int32_t t = s + 1; t < n; t++) {
                if (area[s] <= 0 || area[t] <= 0 || (area[s] >= small && area[t] >= small)) continue;
                Int c = 0; for (int32_t e = 0; e < m; e++) if (W[e] > 0 && ((z[A[e]] == s && z[B[e]] == t) || (z[A[e]] == t && z[B[e]] == s))) c += (Int)W[e];
                if (c > most) { most = c; i = s; j = t; }
            }
            if (i < 0) break;
            for (int32_t v = 0; v < n; v++) if (z[v] == j) z[v] = i;
        }
        if (L1Sync_attach(n, m, A.data(), B.data(), W.data(), 1.0, size.data(), small, l.data(), &joined) || joined != steps) fails++;
        for (int32_t u = 0; u < n; u++) { if (l[u] > u || l[l[u]] != l[u]) fails++; for (int32_t v = u + 1; v < n; v++) if ((l[u] == l[v]) != (z[u] == z[v])) fails++; }
        went += (size_t)joined; for (int32_t v = 0; v < n; v++) stayed += l[v] == v;
    }
    std::fprintf(stderr, "  l1sync for many sites: 400 graphs, both solvers (%zu made smaller first); weak ties: 300 graphs against every group and split (%zu pairs apart, %zu tied); small parts attached: 300 graphs (%zu went, %zu left): %s\n",
                 gone, cut, whole, went, stayed, fails ? "FAIL" : "ok");
    return fails;
}

} // extern "C"
