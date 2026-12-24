#pragma once
#include "common.hpp"

namespace gc {
// A three-corner cell contributes just the triangle those observations support.
// A hole, a separate component or a halo sample never becomes measured area.
template<class Visit>
void triangles(const Result &r,Visit visit){
    auto &p=r.patch;
    if(!p.data)return;
    vector<int> at(size_t(p.w)*p.h,-1);
    for(int i=0;i<int(r.points.size());i++){
        auto &n=r.points[i]; if(n.data()) at[size_t(n.v)*p.w+n.u]=i;
    }
    for(size_t k=0;k+p.w<at.size();k++){
        if((k+1)%p.w==0)continue;
        int a=at[k],b=at[k+1],c=at[k+p.w],d=at[k+p.w+1];
        // Preserve the diagonal of every inherited three-corner cell.
        // A new scan extension can complete the square, never replace an
        // observed triangle with a different one spanning the new point.
        bool previous_bc=b>=0&&c>=0&&r.points[b].support()!=3&&r.points[c].support()!=3;
        bool new_ad=a>=0&&d>=0&&(r.points[a].support()==3||r.points[d].support()==3);
        if(a>=0&&d>=0&&!(new_ad&&previous_bc)){
            if(b>=0)visit(Face{a,b,d});
            if(c>=0)visit(Face{a,d,c});
        }else if(b>=0&&c>=0){
            if(a>=0)visit(Face{a,b,c});
            if(d>=0)visit(Face{b,d,c});
        }
    }
}
struct Metric {double area=0;bool valid=false,band=false;};
inline Metric metric(const Result &r,Face f){
    auto &a=r.points[f.a],&b=r.points[f.b],&c=r.points[f.c];
    V e=b.p-a.p,l=c.p-a.p,n=cross(e,l);
    double area=len(n);
    Metric m{area*.5,false,false};
    if(a.component()!=b.component() || a.component()!=c.component() || area<1e-6 ||
        dot(n,a.n)<.8*area || dot(n,b.n)<.8*area || dot(n,c.n)<.8*area)return m;
    // Eigenvalues of the 3-D metric in the orthonormal UV leg basis.
    auto diagonal=[](const Node &x,const Node &y){return x.u!=y.u && x.v!=y.v;};
    V g=diagonal(a,b)?l:e;
    V h=diagonal(b,c)?l:c.p-b.p;
    double ss=double(r.patch.step*r.patch.step);
    // Use double precision at the two admission thresholds. In particular,
    // the determinant cannot be recovered stably by rounding a float cross.
    auto magnitude=[](V v){return double(v.x)*v.x+double(v.y)*v.y+double(v.z)*v.z;};
    double tr=(magnitude(g)+magnitude(h))/ss;
    double inner=double(g.x)*h.x+double(g.y)*h.y+double(g.z)*h.z;
    double product2=(magnitude(g)*magnitude(h)-inner*inner)/(ss*ss);
    double hi=.5*(tr+std::sqrt(std::max(0.,tr*tr-4*product2)));
    double lo=product2/hi;
    // Singular values here are 3-D per UV pixel, so invert the flattening bounds.
    m.valid=lo>=1/(1.35*1.35)&&hi<=1/(.75*.75);
    m.band=lo>=1/(1.1*1.1)&&hi<=1/(.9*.9);
    return m;
}
} // namespace gc
