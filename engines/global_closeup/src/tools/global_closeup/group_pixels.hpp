#pragma once
#include "planar.hpp"

namespace gc {
// Count unit pixel centres in the proposed layout before committing an
// undersized group. Pack adds only integer translations. Include original
// faces alone, using the same diagonal and boundary convention as export.
struct GroupPixels {
    vector<u64> ids;
    void add(const plane::Tree &surface,Pose pose){
        for(auto span:surface.runs){
            // Split a long rotated strip into cells to avoid a large
            // rectangular walk across the empty space around it.
            int end=span.x1;
            for(;span.x0<end;span.x0+=span.step){
                span.x1=span.x0+span.step;
                auto p=span.polygon().moved(pose);
                auto box=p.box();
                constexpr double tol=1.e-7;
                int x0=int(std::ceil(box.x0-.5-tol)),x1=int(std::floor(box.x1-.5+tol));
                int y0=int(std::ceil(box.y0-.5-tol)),y1=int(std::floor(box.y1-.5+tol));
                for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
                    UV q{x+.5,y+.5};
                    int j=0;
                    for(;j<p.n;j++)if(det(p.p[(j+1)%p.n]-p.p[j],q-p.p[j]) < -tol)break;
                    if(j==p.n)ids.push_back((u64(u32(y))<<32)|u32(x));
                }
            }
        }
    }
    u64 count(){
        std::sort(ids.begin(),ids.end());
        return u64(std::unique(ids.begin(),ids.end())-ids.begin());
    }
};
} // namespace gc
