// Count the original sample footprint and find contacts between islands
// without changing the solver's vertex or triangle numbering.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct UV {
    double x, y;
    UV operator-(UV b) const { return {x-b.x,y-b.y}; }
};
double det(UV a, UV b) { return a.x*b.y-a.y*b.x; }
int root(int *group, int a) {
    while (a != group[a]) {
        group[a] = group[group[a]];
        a = group[a];
    }
    return a;
}
}

#ifdef _WIN32
#define GC_EXPORT extern "C" __declspec(dllexport)
#else
#define GC_EXPORT extern "C"
#endif

// Python validates references, dimensions and table lengths before entry.
// Each page row contains the X origin, width and height. Samples may be
// shared even with no shared vertex, e.g. at a coincident raster boundary.
GC_EXPORT int gc_pixel_contacts(int nf, const int *faces, const double *uv, const int *vertex_page,
                                const int *vertex_group, int np, const int *pages, int *group,
                                int64_t *coverage, int64_t *contacts, int threads) {
    try {
        std::vector<std::vector<int>> by_page(np);
        for (int i=0; i<nf; ++i) {
            int p=vertex_page[faces[3ull*i]];
            if (p<0 || p>=np) return 1;
            by_page[p].push_back(i);
        }
        int error=0;
        #pragma omp parallel for schedule(dynamic,1) num_threads(threads) reduction(|:error)
        for (int j=0; j<np; ++j) {
            int start=pages[3*j], w=pages[3*j+1], h=pages[3*j+2];
            std::vector<int> owners;
            try { owners.assign(size_t(w)*h,-1); }
            catch (...) { error|=2; continue; }
            auto xy=[&](int v){ return UV{uv[2ull*v]-start,uv[2ull*v+1]}; };
            int64_t count=0, shared=0;
            for (int f : by_page[j]) {
                auto t=faces+3ull*f;
                int id=vertex_group[t[0]];
                UV a=xy(t[0]), b=xy(t[1]), c=xy(t[2]);
                // Keep in sync with VerifiedStitch::raster (pixel centres).
                constexpr double tol=1.e-7;
                int x0=int(std::ceil(std::min({a.x,b.x,c.x})-.5-tol));
                int y0=int(std::ceil(std::min({a.y,b.y,c.y})-.5-tol));
                int x1=int(std::floor(std::max({a.x,b.x,c.x})-.5+tol));
                int y1=int(std::floor(std::max({a.y,b.y,c.y})-.5+tol));
                if (x0<0 || x1>=w || y0<0 || y1>=h || !(det(b-a,c-a)>1.e-8)) {
                    error|=4;
                    break;
                }
                for (int y=y0; y<=y1; ++y) for (int x=x0; x<=x1; ++x) {
                    auto &prior=owners[size_t(y)*w+x];
                    if (prior==id) continue;
                    UV q{x+.5,y+.5};
                    if (det(b-a,q-a)<-tol || det(c-b,q-b)<-tol || det(a-c,q-c)<-tol) continue;
                    if (prior<0) {
                        prior=id;
                        ++count;
                    } else {
                        // A vertex group is confined to a single frame. No
                        // other thread can visit either root of this union.
                        int u=root(group,prior), v=root(group,id);
                        group[std::max(u,v)]=std::min(u,v);
                        ++shared;
                    }
                }
            }
            coverage[j]=count;
            contacts[j]=shared;
        }
        return error;
    } catch (...) { return 8; }
}
