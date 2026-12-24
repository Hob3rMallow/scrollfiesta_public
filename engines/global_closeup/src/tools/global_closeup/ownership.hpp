#pragma once
#include "triangles.hpp"
#include "spatial.hpp"
#include <numeric>

// Geometry policy: two non-adjacent triangles conflict if their normals agree up
// to sign, their projected interiors intersect, and somewhere on that intersection
// their separation along the average normal is <= one voxel. This also handles
// different triangulations, differently sampled charts and nonlocal self-folds.
// Use half-spaces of the first triangle to clip the second in 3-D. No origin-
// dependent plane constants and no minimum-vertex-distance aliasing.
namespace gc {
constexpr float separation=1.f;
inline bool overlap(const Bounds &a,const Bounds &b) {
    return a.lo.x<=b.hi.x+separation && b.lo.x<=a.hi.x+separation &&
           a.lo.y<=b.hi.y+separation && b.lo.y<=a.hi.y+separation &&
           a.lo.z<=b.hi.z+separation && b.lo.z<=a.hi.z+separation;
}
struct Triangle {
    V a,b,c,n;
    Triangle(V x,V y,V z):a(x),b(y),c(z),n(unit(cross(b-a,c-a))){}
    Triangle(const Result &r,Face f):a(r.points[f.a].p),b(r.points[f.b].p),c(r.points[f.c].p),
                                    n(unit(cross(b-a,c-a))){}
};
namespace precise {
// Compute in local double precision. Canonical ordering prevents section rank
// from perturbing contacts at the one-voxel and tiny-area boundaries.
struct Point {
    double z,y,x;
    Point operator+(Point b)const{return {z+b.z,y+b.y,x+b.x};}
    Point operator-(Point b)const{return {z-b.z,y-b.y,x-b.x};}
    Point operator*(double k)const{return {z*k,y*k,x*k};}
    double product(Point b)const{return z*b.z+y*b.y+x*b.x;}
    Point cross_with(Point b)const{return {y*b.x-x*b.y,x*b.z-z*b.x,z*b.y-y*b.z};}
    Point normalized()const{
        double s=product(*this);
        return s>1.e-20?*this*(1./std::sqrt(s)):Point{};
    }
};
inline Point as_double(V v){return {double(v.z),double(v.y),double(v.x)};}
struct Intersection {double area=0,gap=1.e12;};
inline bool before(const Triangle &a,const Triangle &b){
    return std::tie(a.a.z,a.a.y,a.a.x,a.b.z,a.b.y,a.b.x,a.c.z,a.c.y,a.c.x)<
           std::tie(b.a.z,b.a.y,b.a.x,b.b.z,b.b.y,b.b.x,b.c.z,b.c.y,b.c.x);
}
inline Intersection intersection(const Triangle &a,const Triangle &b){
    Point origin=as_double(a.a);
    Point corners[3]={{},as_double(a.b)-origin,as_double(a.c)-origin};
    Point old[10]={as_double(b.a)-origin,as_double(b.b)-origin,as_double(b.c)-origin},tmp[10];
    auto n0=corners[1].cross_with(corners[2]).normalized();
    auto n1=(old[1]-old[0]).cross_with(old[2]-old[0]).normalized();
    double cosine=n0.product(n1);
    if(std::abs(cosine)<.90)return {};
    auto normal=(n0+n1*(cosine>0?1.:-1.)).normalized();
    double scale=n0.product(normal);
    double l=n0.product(old[0]),m=n0.product(old[1]),h=n0.product(old[2]);
    if(std::min({l,m,h})>scale*separation||std::max({l,m,h})< -scale*separation)return {};
    int n=3;
    for(int k=0;k<3;k++){
        auto v=corners[k],axis=normal.cross_with(corners[(k+1)%3]-v);
        int cnt=0;
        auto prev=old[n-1];double dp=(prev-v).product(axis);
        for(int j=0;j<n;j++){
            auto cur=old[j];double dc=(cur-v).product(axis);
            if((dp>0)!=(dc>0))tmp[cnt++]=prev+(cur-prev)*(dp/(dp-dc));
            if(dc>0)tmp[cnt++]=cur;
            prev=cur;dp=dc;
        }
        if(cnt<3)return {};
        n=cnt;std::copy_n(tmp,n,old);
    }
    double low=1.e20,high=-1.e20,area=0;
    for(int i=0;i<n;++i){
        double z=n0.product(old[i]);low=std::min(low,z);high=std::max(high,z);
        if(i>=2)area+=normal.product((old[i-1]-old[0]).cross_with(old[i]-old[0]));
    }
    return {std::abs(area)*.5,std::max({0.,low,-high})/scale};
}
inline bool conflict(const Triangle &x,const Triangle &y,Intersection *value=nullptr){
    if(std::abs(dot(x.n,y.n))<.8999f)return false;
    auto result=before(x,y)?intersection(x,y):intersection(y,x);
    if(value)*value=result;
    return result.area>1.e-5&&result.gap<=separation;
}
} // namespace precise
inline bool duplicate(const Triangle &a,const Triangle &b){
    return precise::conflict(a,b);
}
inline bool incident(Face a,Face b){
    return a.a==b.a||a.a==b.b||a.a==b.c||a.b==b.a||a.b==b.b||a.b==b.c||a.c==b.a||a.c==b.b||a.c==b.c;
}
struct Tile { Bounds box;int start,end; };
struct Conflict {
    int local,other,remote;
    bool operator<(const Conflict &b)const{
        return std::tie(local,other,remote)<std::tie(b.local,b.other,b.remote);
    }
};
struct Piece {
    vector<Tile> tiles;
    vector<Face> faces;
    vector<Bounds> boxes;
    vector<Conflict> conflicts;
    vector<unsigned char> blocked;
    double measured=0,eligible=0,removed=0,inherited=0;
    u64 bad=0;
    void build(const Result &r){
        if(!r.patch.data)return;
        int side=std::max(2,8/int(r.patch.step));
        int w=(r.patch.w+side-1)/side,h=(r.patch.h+side-1)/side;
        vector<int> count(w*h);
        auto tile=[&](Face f){
            auto &a=r.points[f.a],&b=r.points[f.b],&c=r.points[f.c];
            return (std::min({a.v,b.v,c.v})/side)*w+std::min({a.u,b.u,c.u})/side;
        };
        vector<Face> ok;
        ok.reserve(size_t(r.patch.data)*2);
        triangles(r,[&](Face f){
            auto m=metric(r,f);
            if(m.valid)measured+=m.area;
            if(!m.valid||!m.band){bad++;return;}
            ++count[tile(f)];ok.push_back(f);eligible+=m.area;
            if(std::max({r.points[f.a].support(),r.points[f.b].support(),r.points[f.c].support()})!=3)
                inherited+=m.area;
        });
        if(ok.empty())return;
        faces.resize(ok.size());boxes.resize(ok.size());blocked.resize(ok.size());
        vector<int> where(count.size(),-1);
        int total=0;
        for(size_t k=0;k<count.size();k++)if(count[k]){
            where[k]=int(tiles.size());
            tiles.push_back({{},total,total+count[k]});total+=count[k];count[k]=tiles.back().start;
        }
        for(auto f:ok){
            int k=tile(f),idx=count[k]++;
            faces[idx]=f;
            auto &box=boxes[idx];box.add(r.points[f.a].p);box.add(r.points[f.b].p);box.add(r.points[f.c].p);
            auto &t=tiles[where[k]];t.box.add(box.lo);t.box.add(box.hi);
        }
    }
};
struct TileIndex {
    struct Ref { int region,tile,next; };
    Lattice bins;
    vector<Ref> refs;
    static Bounds extent(const vector<Piece> &parts){
        Bounds b;
        for(auto &p:parts)for(auto &t:p.tiles){b.add(t.box.lo);b.add(t.box.hi);}
        V margin{2,2,2};b.lo=b.lo-margin;b.hi=b.hi+margin;
        return b;
    }
    struct Cell {int z,y,x;};
    Cell cell(V a)const{
        V q=a-bins.lo;return {int(q.z/bins.width),int(q.y/bins.width),int(q.x/bins.width)};
    }
    static constexpr V pad{.501f,.501f,.501f};
    template<class Worker> void visit(const Bounds &bounds, Worker f)const{
        auto a=cell(bounds.lo-pad),b=cell(bounds.hi+pad);
        for(int z=a.z;z<=b.z;++z)for(int y=a.y;y<=b.y;++y)for(int x=a.x;x<=b.x;++x)
            f(bins.key(z,y,x),Cell{z,y,x},a);
    }
    explicit TileIndex(const vector<Piece> &parts):bins(extent(parts),12){
        size_t n=0;
        for(auto &p:parts)for(auto &t:p.tiles)visit(t.box,[&](int,Cell,Cell){n++;});
        check(n<INT32_MAX,"too many tile references");refs.reserve(n);
        for(int k=0;k<int(parts.size());++k)for(int i=0;i<int(parts[k].tiles.size());i++)
            visit(parts[k].tiles[i].box,[&](int j,Cell,Cell){
                refs.push_back({k,i,bins.heads[j]});bins.heads[j]=int(refs.size()-1);
            });
    }
    // One worker owns each region's conflict list. Compare a tile pair only at
    // its lexicographically first common spatial bin, including at tile borders.
    template<class Callback>
    void visit_pairs(int k,const vector<Result> &grids,const vector<Piece> &parts,
                     const vector<int> &rank,Callback record)const{
        auto &a=parts[k];
        for(int t=0;t<int(a.tiles.size());t++){
            auto &ta=a.tiles[t];
            visit(ta.box,[&](int key,Cell cell0,Cell low){
                for(int j=bins.heads[key];j>=0;j=refs[j].next){
                    int q=refs[j].region,u=refs[j].tile;
                    if(rank[q]>rank[k] || (k==q && u>t))continue;
                    auto &b=parts[q];auto &tb=b.tiles[u];
                    if(!overlap(ta.box,tb.box))continue;
                    Cell lb=cell(tb.box.lo-pad);
                    if(cell0.x!=std::max(low.x,lb.x)||cell0.y!=std::max(low.y,lb.y)||cell0.z!=std::max(low.z,lb.z))continue;
                    for(int f=ta.start;f<ta.end;++f){
                        if(!overlap(a.boxes[f],tb.box))continue;
                        int end=k==q?std::min(f,tb.end):tb.end;
                        for(int g=tb.start;g<end;++g){
                            if(!overlap(a.boxes[f],b.boxes[g]))continue;
                            if(k==q && incident(a.faces[f],b.faces[g]))continue;
                            if(duplicate(Triangle(grids[k],a.faces[f]),Triangle(grids[q],b.faces[g])))
                                record(Conflict{f,q,g});
                        }
                    }
                }
            });
        }
    }
    void scan(int k,const vector<Result> &grids,const vector<Piece> &parts,
              const vector<int> &rank,vector<Conflict> &found)const{
        visit_pairs(k,grids,parts,rank,[&](Conflict c){found.push_back(c);});
        std::sort(found.begin(),found.end());
    }
};
struct Audit {
    u64 total=0,removed=0,conflicts=0,remaining=0,internal=0;
    u64 tier_removed[4]={};
    double before=0,after=0;
};
inline int support_class(const Result &r,Face f){
    return std::max({r.points[f.a].support(),r.points[f.b].support(),r.points[f.c].support()});
}
inline Audit assign(const vector<Result> &grids,vector<Piece> &parts,int threads,const fs::path &dest){
    vector<int> order(grids.size()),rank(grids.size());
    std::iota(order.begin(),order.end(),0);
    // Prefer larger supported areas, then immutable ID. No dependence on worker
    // order, request time, or ink predictions. A rejected fragment cannot own another.
    std::sort(order.begin(),order.end(),[&](int a,int b){
        if(parts[a].inherited!=parts[b].inherited)return parts[a].inherited>parts[b].inherited;
        return grids[a].patch.id<grids[b].patch.id;
    });
    for(int k=0;k<int(order.size());k++)rank[order[k]]=k;
    {
        TileIndex index(parts);
        std::cout<<"tile postings "<<index.refs.size()<<" at "<<seconds()<<" s"<<std::endl;
        std::atomic<int> n{0};
        parallel(threads,order.size(),[&](size_t q){
            auto k=order[q];
            index.scan(k,grids,parts,rank,parts[k].conflicts);
            if((++n)%25000==0)std::cout<<"checked "<<n<<" regions at "<<seconds()<<" s"<<std::endl;
        });
    }
    Audit report;
    for(auto &p:parts){
        vector<Bounds>().swap(p.boxes);
        vector<Tile>().swap(p.tiles);
        report.total+=p.faces.size();report.conflicts+=p.conflicts.size();
    }
    std::ofstream aliases(dest/"aliases.i32",std::ios::binary);
    // This is a greedy independent set ordered first by source evidence,
    // then by the fixed section priority above and local face number. For
    // each tier, resolve all earlier-tier vetoes before comparing equals.
    // A rejected preliminary winner must never suppress a later face.
    auto block=[&](int k,int f,int q,int j,int tier){
        auto &p=parts[k];
        if(p.blocked[f]||parts[q].blocked[j])return;
        p.blocked[f]=1;report.removed++;report.tier_removed[tier]++;
        p.removed+=metric(grids[k],p.faces[f]).area;
        int row[4]={grids[k].patch.id,f,grids[q].patch.id,j};
        write(aliases,row,4);
    };
    for(int tier=0;tier<4;tier++){
        if(tier)for(int k:order)for(auto c:parts[k].conflicts){
            int x=support_class(grids[k],parts[k].faces[c.local]);
            int y=support_class(grids[c.other],parts[c.other].faces[c.remote]);
            if(x==tier && y<tier)block(k,c.local,c.other,c.remote,tier);
            if(y==tier && x<tier)block(c.other,c.remote,k,c.local,tier);
        }
        for(int k:order)for(auto c:parts[k].conflicts){
            if(!tier)report.internal+=k==c.other;
            if(support_class(grids[k],parts[k].faces[c.local])==tier &&
               support_class(grids[c.other],parts[c.other].faces[c.remote])==tier)
                block(k,c.local,c.other,c.remote,tier);
        }
    }
    for(auto &p:parts){report.before+=p.eligible;report.after+=p.eligible-p.removed;}
    aliases.close();check(aliases.good(),"alias log");
    // Audit the complete conflict set against the final surviving faces.
    for(auto &p:parts)for(auto c:p.conflicts)
        if(!p.blocked[c.local] && !parts[c.other].blocked[c.remote])report.remaining++;
    check(report.remaining==0,"unresolved ownership");
    return report;
}
} // namespace gc
