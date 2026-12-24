#pragma once
#include "stitch.hpp"

namespace gc {
// Use only the connected receiving surface. Neighbours can leave a
// shared frame later, so a shared page is not sufficient evidence of
// obstruction. Already installed triangles remain solid in 3-D everywhere.
// Polygons on a receiving sheet can number in the thousands. Restrict
// exact tests to overlapping grid bins. Padding only adds candidates.
// Very large entries are checked on every query to bound index size.
struct ReceiverBins {
    std::unordered_map<u64,vector<int>> cells;
    vector<int> wide;
    struct Bounds {
        int x0,y0,x1,y1;
        explicit Bounds(plane::Box b){
            constexpr double pad=1.e-5;
            auto cell=[](double x){return int(std::floor(x/64.));};
            x0=cell(b.x0-pad);y0=cell(b.y0-pad);
            x1=cell(b.x1+pad);y1=cell(b.y1+pad);
        }
        template<class F>bool visit(F f)const{
            for(int x=x0;x<=x1;x++)for(int y=y0;y<=y1;y++)
                if(f((u64(u32(x))<<32)|u32(y)))return true;
            return false;
        }
    };
    void add(plane::Box b,int id){
        Bounds q(b);
        if((q.x1-q.x0+1LL)*(q.y1-q.y0+1LL)>256){wide.push_back(id);return;}
        q.visit([&](u64 cell){cells[cell].push_back(id);return false;});
    }
    template<class F>bool blocked(plane::Box b,F test)const{
        for(int i:wide)if(test(i))return true;
        return Bounds(b).visit([&](u64 cell){
            auto it=cells.find(cell);
            if(it!=cells.end())for(int i:it->second)if(test(i))return true;
            return false;
        });
    }
};
struct ReceivingSurfaces {
    const BridgeContext &ctx;
    const vector<StitchMap> &map;
    const vector<uint8_t> &good;
    Added installed;
    std::unordered_map<int,ReceiverBins> bins;
    vector<vector<plane::Polygon>> seams;

    ReceivingSurfaces(const BridgeContext &source,const vector<StitchMap> &m,
                      const vector<uint8_t> &large,const fs::path &trial)
        :ctx(source),map(m),good(large),installed{ctx.sheet,{}},seams(m.size()){
        for(int i=0;i<int(map.size());i++)if(good[map[i].component])
            bins[map[i].component].add(ctx.trees[i].box().moved(map[i].local),i);
        for(auto &e:load<Applied>(trial/"joints.bin")){
            auto &l=map.at(e.a),&r=map.at(e.b);
            check(l.component==r.component&&l.frame==r.frame,"bad receiving surface");
            auto &m0=ctx.matches.at(e.joint.match);
            auto a=ctx.coast.boundary.at(m0.first),b=ctx.coast.boundary.at(m0.second);
            check(a.component==e.a&&b.component==e.b,"wrong installed seam orientation");
            for(auto f:{e.joint.first,e.joint.second}){
                installed.add(f);
                if(!good[l.component])continue;
                plane::Polygon poly;
                for(int v:{f.a,f.b,f.c}){
                    bool left=v==a.u||v==a.v;
                    check(left||v==b.u||v==b.v,"unknown receiver corner");
                    poly.p[poly.n++]=(left?l:r).local.apply(ctx.xy(v,left?e.a:e.b));
                }
                bins.at(l.component).add(poly.box(),-1-int(seams[l.component].size()));
                seams[l.component].push_back(poly);
            }
        }
    }
    int receiver(int a,int b)const{
        bool left=good[map[a].component]!=0,right=good[map[b].component]!=0;
        return left==right?-1:left?a:b;
    }
};

struct ReceiverRim final:ReceiverCheck {
    const ReceivingSurfaces &index;
    const int anchor;
    const bool left;
    ReceiverRim(const ReceivingSurfaces &r,int a,int b)
        :index(r),anchor(r.receiver(a,b)),left(anchor==a){check(anchor>=0,"need one receiver");}
    // In a two-way trial both unqualified groups may be receiving
    // candidates. Select exactly one destination per proposed pose.
    ReceiverRim(const ReceivingSurfaces &r,int a,int b,int destination)
        :index(r),anchor(destination),left(destination==a){
        check((left||destination==b)&&a!=b&&r.map.at(a).component!=r.map.at(b).component&&
              r.bins.count(r.map.at(anchor).component),"no nominated receiving group");
    }
    bool blocked(Face f,const plane::Polygon &p,Pose b_to_a)const override{
        auto &target=index.map[anchor];
        if(index.installed.collides(f))return true;
        auto q=p.moved(left?target.local:compose(target.local,inverse(b_to_a)));
        if(BridgeContext::distortion(face_geometry(index.ctx.sheet,f),q)>.0999999)return true;
        return index.bins.at(target.component).blocked(q.box(),[&](int i){
            if(i<0)return index.seams[target.component][-1-i].intersects(q);
            return index.ctx.trees[i].collides(q.moved(inverse(index.map[i].local)));
        });
    }
    bool usable(const Proposal &p,const vector<uint8_t> &used)const{
        auto &ctx=index.ctx;
        int count=0;
        for(auto &link:p.links){
            auto &m=ctx.matches.at(link.match);
            if(used.at(m.first)||used.at(m.second))continue;
            auto a=ctx.coast.boundary[m.first],b=ctx.coast.boundary[m.second];
            auto collision=[&](Face f){return blocked(f,ctx.triangle(f,a,b,p.relative),p.relative);};
            if(!collision(link.first)&&!collision(link.second)&&++count==2)return true;
        }
        return false;
    }
};
} // namespace gc
