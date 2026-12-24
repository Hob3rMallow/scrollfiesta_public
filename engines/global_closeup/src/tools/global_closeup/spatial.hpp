#pragma once
#include "common.hpp"

namespace gc {
struct Bounds {
    V lo{1e30f,1e30f,1e30f},hi{-1e30f,-1e30f,-1e30f};
    void add(V p){
        lo={std::min(lo.z,p.z),std::min(lo.y,p.y),std::min(lo.x,p.x)};
        hi={std::max(hi.z,p.z),std::max(hi.y,p.y),std::max(hi.x,p.x)};
    }
};
// A dense table of occupied-bin heads gives constant memory per spatial cell,
// independent of how many proposals compete. Postings use offsets, never pointers.
struct Lattice {
    V lo;
    int w=0,h=0,d=0;
    float width=0;
    vector<int> heads;
    explicit Lattice(const Bounds &b,float pitch){
        width=pitch;lo=b.lo;
        auto size=[&](float v){
            check(v>=0 && v<100000,"spatial bounds");
            return int(v/pitch)+2;
        };
        V span=b.hi-b.lo;w=size(span.x);h=size(span.y);d=size(span.z);
        check(u64(w)*h*d<1500000000,"subdivide oversized acquisition");
        heads.assign(size_t(w)*h*d,-1);
    }
    int key(int z,int y,int x)const{return (z*h+y)*w+x;}
    int index(V p)const{
        auto a=p-lo;int x=int(a.x/width),y=int(a.y/width),z=int(a.z/width);
        if(unsigned(x)>=unsigned(w)||unsigned(y)>=unsigned(h)||unsigned(z)>=unsigned(d))
            throw std::runtime_error("point outside index");
        return key(z,y,x);
    }
    template<class Fn> void visit(V p,float radius,Fn fn)const{
        V a=p-lo;
        int xa=std::max(0,int((a.x-radius)/width)),xb=std::min(w-1,int((a.x+radius)/width));
        int ya=std::max(0,int((a.y-radius)/width)),yb=std::min(h-1,int((a.y+radius)/width));
        int za=std::max(0,int((a.z-radius)/width)),zb=std::min(d-1,int((a.z+radius)/width));
        for(int z=za;z<=zb;z++)for(int y=ya;y<=yb;y++)for(int x=xa;x<=xb;x++){
            int v=heads[key(z,y,x)]; if(v>=0)fn(v);
        }
    }
};
} // namespace gc
