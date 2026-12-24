#pragma once
#include "ownership.hpp"
#include "refine.hpp"
#include <map>

namespace gc {
// Benchmark arbitrary triangulations in scanner space. Baseline completions
// change UV, chart IDs and resolution across passes. No ID equality or
// distance-to-nearest-vertex shortcut is used for physical coincidence.
struct Probe {
    V p,n;
    float weight;
    int subject;
};
static_assert(sizeof(Probe)==32);
struct ComparisonSurface {
    int id;
    u64 interested;
    size_t v0,v1,f0,f1;
    string stem;
    vector<uint8_t> large,observed,strict_large;
    vector<double> area3;
    double surface=0,direct=0,largest=0,band=0;
    std::map<int,std::array<u64,2>> conflicts;

    void open(Result &r,Piece &piece){
        std::ifstream mesh(stem+".vmesh",std::ios::binary);
        std::ifstream attrs(stem+"_attr.u8",std::ios::binary);
        uint64_t nv,nf;
        check(!gc_dimensions((stem+".vmesh").c_str(),&nv,&nf)&&v1<=nv&&f1<=nf&&
              v1>v0&&f1>f0&&f1-f0<INT32_MAX&&v1-v0<INT32_MAX,"bad evaluation mesh");
        vector<uint8_t> state(v1-v0);
        attrs.seekg(v0);read(attrs,state.data(),state.size());
        vector<V> xyz(state.size());vector<UV> uv(state.size());
        mesh.seekg(64+12*v0);read(mesh,xyz.data(),xyz.size());
        mesh.seekg(64+12*nv+16*v0);read(mesh,uv.data(),uv.size());
        r.points.resize(xyz.size());r.patch.id=id;
        for(size_t j=0;j<xyz.size();j++){
            // The native completion stage tags newly adopted observations 3.
            check(std::isfinite(norm2(xyz[j]))&&state[j]>=1&&state[j]<=3,"bad vertex");
            r.points[j].p=xyz[j];r.points[j].comp=int(state[j]==2)<<28;
        }
        vector<Face> f(f1-f0);
        mesh.seekg(64+28*nv+12*f0);read(mesh,f.data(),f.size());
        vector<uint8_t> inferred(f.size());
        // A bridge can connect measured vertices without itself being a
        // measurement. Keep that tag when sorting the extracted faces.
        if(fs::exists(stem+"_inferred.u8")){
            check(fs::file_size(stem+"_inferred.u8")==nf,"incorrect inferred face count");
            std::ifstream flags(stem+"_inferred.u8",std::ios::binary);
            flags.seekg(f0);read(flags,inferred.data(),inferred.size());
        }
        vector<int> parent(f.size(),-1);
        vector<uint8_t> in_band(f.size());
        vector<double> area(f.size());
        auto find=[&](int i){
            while(parent[i]>=0){
                int j=parent[i];if(parent[j]>=0)parent[i]=parent[j];i=j;
            }
            return i;
        };
        // Compact edges instead of a hash allocation for each of several
        // million triangles. Incidence at a vertex alone never joins faces.
        vector<std::pair<u64,int>> edges;edges.reserve(f.size()*3);
        vector<std::pair<u64,int>> by_cell;by_cell.reserve(f.size());
        for(int i=0;i<int(f.size());i++){
            auto &t=f[i];
            for(int *x:{&t.a,&t.b,&t.c}){
                check(unsigned(*x)>=v0&&unsigned(*x)<v1,"mesh crosses section");*x-=int(v0);
            }
            auto a=xyz[t.a],e=xyz[t.b]-a,l=xyz[t.c]-a;
            double s=len(cross(e,l));
            if(s<1.e-6)continue;
            area[i]=s*.5;surface+=area[i];
            if(!inferred[i]&&!support_class(r,t))direct+=area[i];
            auto b=uv[t.b]-uv[t.a],c=uv[t.c]-uv[t.a];
            double j=det(b,c);
            if(std::abs(j)>1.e-8){
                double tr=(norm2(e)*norm2(c)+norm2(l)*norm2(b)-2*dot(e,l)*dot(b,c))/(j*j);
                double det2=s*s/(j*j);
                double hi=.5*(tr+std::sqrt(std::max(0.,tr*tr-4*det2)));
                if(hi<=1/(.9*.9)&&hi>0&&det2/hi>=1/(1.1*1.1)){
                    band+=area[i];in_band[i]=1;
                }
            }
            edges.push_back({edge_key(t.a,t.b),i});edges.push_back({edge_key(t.b,t.c),i});
            edges.push_back({edge_key(t.a,t.c),i});
            V q=a+(e+l)*(1.f/3);
            auto cell=[](float x){return u64(std::floor(x/8)+65536);};
            by_cell.push_back({(cell(q.z)<<40)|(cell(q.y)<<20)|cell(q.x),i});
        }
        std::sort(edges.begin(),edges.end());
        for(size_t j=1;j<edges.size();j++)if(edges[j-1].first==edges[j].first){
            int a=find(edges[j-1].second),b=find(edges[j].second);
            if(a!=b){
                if(parent[b]<parent[a])std::swap(a,b);
                parent[a]+=parent[b];parent[b]=a;
            }
        }
        edges.clear();edges.shrink_to_fit();
        vector<double> size(parent.size());
        for(int j=0;j<int(area.size());j++)size[find(j)]+=area[j];
        largest=*std::max_element(size.begin(),size.end());
        std::sort(by_cell.begin(),by_cell.end());
        piece.faces.reserve(by_cell.size());piece.boxes.reserve(by_cell.size());
        piece.blocked.reserve(by_cell.size());area3.reserve(by_cell.size());
        large.reserve(by_cell.size());observed.reserve(by_cell.size());
        u64 last=UINT64_MAX;
        for(auto entry:by_cell){
            if(entry.first!=last){
                int begin=int(piece.faces.size());piece.tiles.push_back({{},begin,begin});last=entry.first;
            }
            Face t=f[entry.second];
            piece.faces.push_back(t);
            area3.push_back(area[entry.second]);
            piece.blocked.push_back(!in_band[entry.second]);
            large.push_back(size[find(entry.second)]>=250000.);
            observed.push_back(!inferred[entry.second]&&!support_class(r,t));
            Bounds b;b.add(xyz[t.a]);b.add(xyz[t.b]);b.add(xyz[t.c]);
            piece.boxes.push_back(b);
            auto &tile=piece.tiles.back();tile.end++;tile.box.add(b.lo);tile.box.add(b.hi);
        }
    }
    double retained=0,largest_kept=0;
    void recount(const Piece &piece){
        // An ablation for comparing exports at the same stretch and reuse
        // bounds. Recompute true edge connectivity after both exclusions.
        vector<int> parent(area3.size(),-1);
        vector<std::pair<u64,int>> edges;
        edges.reserve(3*area3.size());
        for(int j=0;j<int(area3.size());j++)if(!piece.blocked[j]){
            auto f=piece.faces[j];retained+=area3[j];
            edges.emplace_back(edge_key(f.a,f.b),j);
            edges.emplace_back(edge_key(f.b,f.c),j);
            edges.emplace_back(edge_key(f.c,f.a),j);
        }
        auto find=[&](int i){
            while(parent[i]>=0){int p=parent[i];if(parent[p]>=0)parent[i]=parent[p];i=p;}
            return i;
        };
        std::sort(edges.begin(),edges.end());
        for(size_t j=1;j<edges.size();j++)if(edges[j-1].first==edges[j].first){
            int a=find(edges[j-1].second),b=find(edges[j].second);
            if(a==b)continue;
            if(parent[a]>parent[b])std::swap(a,b);
            parent[a]+=parent[b];parent[b]=a;
        }
        vector<double> sum(area3.size());
        for(int j=0;j<int(area3.size());j++)if(!piece.blocked[j]){
            double x=sum[find(j)]+=area3[j];
            largest_kept=std::max(largest_kept,x);
        }
        strict_large.resize(area3.size());
        for(int j=0;j<int(area3.size());j++)strict_large[j]=sum[find(j)]>=250000.;
    }
};
// Project the original face centroid along the common normal, requiring
// the same one-voxel slab and normal tolerance as the duplicate detector.
inline bool contains(const Triangle &t,const Probe &p){
    float c=dot(t.n,p.n);
    if(std::abs(c)<.9f)return false;
    V normal=unit(t.n+p.n*(c<0?-1.f:1.f)),x=p.p-t.a;
    float d=dot(t.n,x)/dot(t.n,normal);if(std::abs(d)>separation)return false;
    V a=x-normal*d,b=t.b-t.a,h=t.c-t.a;
    float u=dot(cross(a,h),t.n),v=dot(cross(b,a),t.n),s=dot(cross(b,h),t.n);
    return u>=-1.e-5f&&v>=-1.e-5f&&u+v<=s+1.e-5f;
}
struct Hit {
    int first=-1;
    bool multiple=false,own=false,direct=false,own_direct=false,main=false,own_main=false;
    bool kept=false,own_kept=false,kept_large=false,own_kept_large=false;
};
inline bool in_box(const Bounds &b,V p){
    return p.z>=b.lo.z-1 && p.z<=b.hi.z+1 && p.y>=b.lo.y-1 && p.y<=b.hi.y+1 &&
           p.x>=b.lo.x-1 && p.x<=b.hi.x+1;
}

inline void inspect_surfaces(const fs::path &dir,int threads){
    check(threads>0&&threads<=64,"bad inspection thread count");
    vector<ComparisonSurface> surfaces;
    std::ifstream source(dir/"surfaces.tsv");string line;
    while(std::getline(source,line)){
        std::istringstream in(line);ComparisonSurface s;
        check(bool(in>>s.id>>s.interested>>s.v0>>s.v1>>s.f0>>s.f1)&&in.get()=='\t' &&
              bool(std::getline(in,s.stem)),"bad inspection descriptor");
        surfaces.push_back(std::move(s));
    }
    check(source.eof()&&!surfaces.empty(),"empty inspection");
    vector<Result> grids(surfaces.size());vector<Piece> parts(surfaces.size());
    vector<int> rank(surfaces.size());std::iota(rank.begin(),rank.end(),0);
    parallel(std::min(threads,4),surfaces.size(),[&](size_t i){surfaces[i].open(grids[i],parts[i]);});
    std::cout<<"read "<<surfaces.size()<<" evaluation surfaces at "<<seconds()<<" s"<<std::endl;
    std::ofstream sizes(dir/"surfaces.csv");
    sizes<<"id,vertices,faces,area,data_area,largest_component_area,band_area\n"<<std::setprecision(14);
    for(size_t i=0;i<surfaces.size();i++){
        auto &s=surfaces[i];
        sizes<<s.id<<','<<s.v1-s.v0<<','<<s.f1-s.f0<<','<<s.surface<<','<<s.direct<<','<<s.largest<<','<<s.band<<'\n';
    }
    sizes.close();check(sizes.good(),"surface measurement");
    vector<int> order=rank;
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){
        if(surfaces[a].band!=surfaces[b].band)return surfaces[a].band>surfaces[b].band;
        return surfaces[a].id<surfaces[b].id;
    });
    for(int k=0;k<int(order.size());k++)rank[order[k]]=k;
    TileIndex index(parts);
    parallel(threads,parts.size(),[&](size_t k){
        index.visit_pairs(int(k),grids,parts,rank,[&](Conflict c){
            auto &hit=surfaces[k].conflicts[c.other];
            hit[0]++;
            if(surfaces[k].observed[c.local]&&surfaces[c.other].observed[c.remote])hit[1]++;
            if(!parts[k].blocked[c.local]&&!parts[c.other].blocked[c.remote])parts[k].conflicts.push_back(c);
        });
        std::sort(parts[k].conflicts.begin(),parts[k].conflicts.end());
    });
    std::ofstream pairs(dir/"pairs.csv");
    pairs<<"first,second,conflicts,both_data\n";
    for(auto &s:surfaces)for(auto &entry:s.conflicts)
        pairs<<s.id<<','<<surfaces[entry.first].id<<','<<entry.second[0]<<','<<entry.second[1]<<'\n';
    pairs.close();check(pairs.good(),"pair measurement");
    // Resolve on the sampled cohort only. A larger measured surface wins
    // ties, then stable ID and local face. Do not let a removed face veto
    // another. This does not edit or replace either engine's real meshes.
    for(bool measured:{true,false}){
        if(!measured)for(int k:order)for(auto c:parts[k].conflicts){
            int l=c.other;
            if(parts[k].blocked[c.local]||parts[l].blocked[c.remote])continue;
            if(surfaces[k].observed[c.local]&&!surfaces[l].observed[c.remote])parts[l].blocked[c.remote]=1;
            if(!surfaces[k].observed[c.local]&&surfaces[l].observed[c.remote])parts[k].blocked[c.local]=1;
        }
        for(int k:order)for(auto c:parts[k].conflicts){
            if(bool(surfaces[k].observed[c.local])==measured&&bool(surfaces[c.other].observed[c.remote])==measured&&
               !parts[c.other].blocked[c.remote])parts[k].blocked[c.local]=1;
        }
    }
    parallel(std::min(4,threads),surfaces.size(),[&](size_t k){
        for(auto c:parts[k].conflicts)if(!parts[k].blocked[c.local]&&!parts[c.other].blocked[c.remote])
            throw std::runtime_error("comparison ownership failed");
        vector<Conflict>().swap(parts[k].conflicts);
        surfaces[k].recount(parts[k]);
    });
    std::ofstream kept(dir/"retained.csv");
    kept<<"id,in_band_unique,largest_in_band_unique\n"<<std::setprecision(14);
    for(auto &s:surfaces)kept<<s.id<<','<<s.retained<<','<<s.largest_kept<<'\n';
    kept.close();check(kept.good(),"retained ablation");
    std::cout<<"intersection check at "<<seconds()<<" s"<<std::endl;
    auto tests=load<Probe>(dir/"source.bin");
    vector<Hit> results(tests.size());
    parallel(threads,(tests.size()+2047)/2048,[&](size_t batch){
        for(size_t i=batch*2048;i<std::min(tests.size(),(batch+1)*2048);i++){
            auto &hit=results[i];auto &p=tests[i];
            check(p.subject>=0&&p.subject<64&&p.weight>0&&std::isfinite(norm2(p.p)),"bad source sample");
            // The indexed boxes were expanded by 0.501 vox. Search every
            // touched cell, evaluate a posting once per point and triangle.
            V origin=index.bins.lo,q=p.p-origin;
            if(q.x<0||q.y<0||q.z<0||q.x>=index.bins.w*12||q.y>=index.bins.h*12||q.z>=index.bins.d*12)continue;
            Bounds point;point.add(p.p);
            index.visit(point,[&](int key,TileIndex::Cell cell,TileIndex::Cell low){
                if(cell.z<0||cell.y<0||cell.x<0||cell.z>=index.bins.d||
                   cell.y>=index.bins.h||cell.x>=index.bins.w)return;
                for(int j=index.bins.heads[key];j>=0;j=index.refs[j].next){
                    auto ref=index.refs[j];int k=ref.region;
                    auto &part=parts[k];auto &tile=part.tiles[ref.tile];
                    if(!in_box(tile.box,p.p))continue;
                    auto lb=index.cell(tile.box.lo-index.pad);
                    if(cell.x!=std::max(low.x,lb.x)||cell.y!=std::max(low.y,lb.y)||
                       cell.z!=std::max(low.z,lb.z))continue;
                    bool own=(surfaces[k].interested&(u64(1)<<p.subject))!=0;
                    for(int z=tile.start;z<tile.end;z++){
                        if(!in_box(part.boxes[z],p.p))continue;
                        auto f=part.faces[z];auto &grid=grids[k];
                        if(!contains(Triangle(grid,f),p))continue;
                        if(hit.first<0)hit.first=k;
                        hit.multiple|=hit.first!=k;
                        bool direct=surfaces[k].observed[z]!=0,main=surfaces[k].large[z]!=0;
                        hit.own|=own;hit.direct|=direct;hit.own_direct|=own&&direct;
                        hit.main|=main;hit.own_main|=own&&main;
                        if(!part.blocked[z]){
                            hit.kept=true;hit.own_kept|=own;
                            hit.kept_large|=surfaces[k].strict_large[z]!=0;
                            hit.own_kept_large|=own&&surfaces[k].strict_large[z]!=0;
                        }
                    }
                }
            });
        }
    });
    std::map<int,std::array<double,13>> total;
    for(size_t i=0;i<tests.size();i++){
        auto &p=tests[i];auto &h=results[i];auto &a=total[p.subject];double w=p.weight;
        a[0]+=w;
        if(h.first>=0)a[1]+=w;
        if(h.own)a[2]+=w;
        if(h.multiple)a[3]+=w;
        if(h.direct)a[4]+=w;
        if(h.own_direct)a[5]+=w;
        if(h.main)a[6]+=w;
        if(h.own_main)a[7]+=w;
        a[8]++;
        if(h.kept)a[9]+=w;
        if(h.own_kept)a[10]+=w;
        if(h.kept_large)a[11]+=w;
        if(h.own_kept_large)a[12]+=w;
    }
    std::ofstream recovery(dir/"matches.csv");
    recovery<<"ordinal,source,any,requested,multiple,any_data,requested_data,any_large,requested_large,samples,"
               "any_strict,requested_strict,any_strict_large,requested_strict_large\n"
            <<std::setprecision(16);
    for(auto &q:total){
        recovery<<q.first;
        for(double x:q.second)recovery<<','<<x;
        recovery<<'\n';
    }
    recovery.close();check(recovery.good(),"incomplete matches");
    std::cout<<"checked "<<tests.size()<<" weighted probes at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
