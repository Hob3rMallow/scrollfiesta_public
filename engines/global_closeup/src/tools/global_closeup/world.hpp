#pragma once
#include "ownership.hpp"
#include "seams.hpp"

namespace gc {
inline Triangle face_geometry(const OutputMesh &data,Face f){
    return {data.point(f.a),data.point(f.b),data.point(f.c)};
}
inline Bounds box_of(const Triangle &a){Bounds b;b.add(a.a);b.add(a.b);b.add(a.c);return b;}
inline V center(const Bounds &b){return (b.lo+b.hi)*.5f;}
inline float width(const Bounds &b){auto d=b.hi-b.lo;return std::max({d.z,d.y,d.x});}
struct Existing {
    const OutputMesh &data;
    struct Block {Bounds b;int begin,end,next;};
    vector<Block> blocks;
    Lattice index;
    static Bounds extent(const OutputMesh &data){
        Bounds b;for(int i=0;i<int(data.m.nv);i++)b.add(data.point(i));
        return b;
    }
    Triangle face(int i)const{
        auto v=data.m.faces+3ull*i;
        return {data.point(v[0]),data.point(v[1]),data.point(v[2])};
    }
    explicit Existing(const OutputMesh &d):data(d),index(extent(d),16.f){
        blocks.reserve(d.m.nf/12);
        // Export order follows grid tiles. Bounded consecutive runs usually
        // cover a full tile, but never rely on locality for correctness.
        for(int i=0;i<int(data.m.nf);){
            Block block{};block.begin=i;
            while(i<int(data.m.nf)&&i<block.begin+96){
                auto current=block.b;
                auto v=data.m.faces+3ull*i;
                for(int j=0;j<3;j++)current.add(data.point(v[j]));
                if(width(current)>14.f)break;
                block.b=current;++i;
            }
            check(i>block.begin,"excessive original triangle");
            block.end=i;
            auto &head=index.heads[index.index(center(block.b))];
            block.next=head;head=int(blocks.size());blocks.push_back(block);
        }
        std::cout<<"indexed "<<blocks.size()<<" scanner-space face blocks at "<<seconds()<<" s"<<std::endl;
    }
    bool collides(const Triangle &t)const{
        auto box=box_of(t);
        bool conflict=false;
        index.visit(center(box),width(box)*.5f+7+separation+.001f,[&](int i){
            if(conflict)return;
            for(;i>=0;i=blocks[i].next){
                auto &b=blocks[i];if(!overlap(box,b.b))continue;
                for(int j=b.begin;j<b.end;j++){
                    auto other=face(j);
                    if(overlap(box,box_of(other))&&duplicate(t,other)){conflict=true;return;}
                }
            }
        });
        return conflict;
    }
};
struct Added {
    const OutputMesh &data;
    std::unordered_map<u64,vector<Face>> cells;
    static u64 key(int z,int y,int x){
        return (u64(z+65536)<<40)|(u64(y+65536)<<20)|u64(x+65536);
    }
    template<class F> static bool visit(Bounds b,F fn){
        auto lo=[](float x){return int(std::floor((x-.501f)/12.f));};
        auto hi=[](float x){return int(std::floor((x+.501f)/12.f));};
        for(int z=lo(b.lo.z);z<=hi(b.hi.z);z++)
            for(int y=lo(b.lo.y);y<=hi(b.hi.y);y++)
                for(int x=lo(b.lo.x);x<=hi(b.hi.x);x++)if(fn(key(z,y,x)))return true;
        return false;
    }
    void add(Face f){
        visit(box_of(face_geometry(data,f)),[&](u64 k){cells[k].push_back(f);return false;});
    }
    bool collides(Face f)const{
        auto shape=face_geometry(data,f);
        return visit(box_of(shape),[&](u64 k){
            auto i=cells.find(k);if(i==cells.end())return false;
            for(auto g:i->second)if(duplicate(shape,face_geometry(data,g)))return true;
            return false;
        });
    }
};
} // namespace gc
