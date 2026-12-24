#pragma once
#include "snapshot.hpp"
#include "scanner.hpp"
#include "stitch.hpp"

namespace gc {
// One growth round over an immutable fitted halo. No halo sample can seed
// another one. Parent, child and all scan probes refer to the pre-round fit.
struct TraceCandidate {
    u64 order;
    int section;
    Extension ray;
    uint8_t pass=0;
    bool operator<(const TraceCandidate &x)const{
        return std::tie(order,section,ray.node)<std::tie(x.order,x.section,x.ray.node);
    }
};
struct TraceStats {
    u64 offered=0,supported=0;
    vector<Extension> changes;
};
inline vector<TraceCandidate> targets(const Result &r,int section,int rings){
    auto &s=r.patch;
    vector<TraceCandidate> out;
    if(s.data<3||!s.fill)return out;
    int w=int(s.w),h=int(s.h);
    vector<int> address(size_t(w)*h,-1);
    for(int i=0;i<int(r.points.size());i++){
        auto &v=r.points[i];if(v.data())address[size_t(v.v)*w+v.u]=i;
    }
    // A ray terminates at a supported point on this very same fitted
    // component. Reject folds and shortcuts normal to the surface.
    for(int i=0;i<int(r.points.size());i++){
        auto &p=r.points[i];if(p.data())continue;
        int a=-1,best=INT32_MAX;
        for(int dv=-rings;dv<=rings;dv++)for(int du=-rings;du<=rings;du++){
            int x=p.u+du,y=p.v+dv,d=du*du+dv*dv;
            if(!d||d>best||unsigned(x)>=s.w||unsigned(y)>=s.h)continue;
            int j=address[size_t(y)*w+x];if(j<0)continue;
            auto &q=r.points[j];
            if(q.component()!=p.component()||dot(p.n,q.n)<.94f||q.support()==3)continue;
            if(d==best&&a>=0&&q.support()>=r.points[a].support())continue;
            V delta=p.p-q.p;
            double length=std::sqrt(double(d))*s.step;
            if(length>12||norm2(delta)<.80*length*length||norm2(delta)>1.25*length*length||
               std::abs(dot(delta,p.n+q.n))>.65f*length)continue;
            a=j;best=d;
        }
        if(a>=0)out.push_back({morton(p.p),section,{i,a}});
    }
    return out;
}
inline void anchored(Result &r,vector<Extension> &list){
    // Retain only new faces with an edge-connected route to an observed
    // triangle. A lone point or an isolated extrapolated island is insufficient.
    if(list.empty())return;
    for(auto e:list)activate(r,e);
    vector<Face> faces;
    triangles(r,[&](Face f){if(metric(r,f).band)faces.push_back(f);});
    vector<std::array<int,4>> edge(r.points.size(),{-1,-1,-1,-1});
    Disjoint parts(faces.size());
    auto record=[&](int a,int b,int id){
        if(a>b)std::swap(a,b);
        auto &u=r.points[a],&v=r.points[b];
        int slot=v.v==u.v?0:u.u==v.u?1:u.u<v.u?2:3;
        int &i=edge[a][slot];
        if(i<0)i=id;else parts.combine(i,id);
    };
    for(int i=0;i<int(faces.size());i++){
        auto f=faces[i];record(f.a,f.b,i);record(f.a,f.c,i);record(f.b,f.c,i);
    }
    vector<uint8_t> real(faces.size()),used(r.points.size());
    for(int i=0;i<int(faces.size());i++)if(support_class(r,faces[i])<3)real[parts.find(i)]=1;
    for(int i=0;i<int(faces.size());i++)if(real[parts.find(i)]){
        auto f=faces[i];used[f.a]=used[f.b]=used[f.c]=1;
    }
    list.erase(std::remove_if(list.begin(),list.end(),[&](Extension e){return !used[e.node];}),list.end());
    std::sort(list.begin(),list.end(),[](Extension a,Extension b){return a.node<b.node;});
}
inline void trace(const fs::path &base,const fs::path &dest,const fs::path &probability,
                  const fs::path &ct,int rings,int threads){
    check(rings>=1&&rings<=4&&threads>0&&threads<=16&&!fs::exists(dest/"active")&&
          !fs::exists(base/"active"/"trace.path"),"trace settings");
    Scan probability_source(probability),ct_source(ct);
    Frozen prior;prior.open(base);
    auto &grids=prior.grids;
    std::cout<<"read "<<grids.size()<<" fitted sections at "<<seconds()<<" s"<<std::endl;
    vector<TraceStats> stats(grids.size());
    vector<TraceCandidate> rays;
    for(size_t lo=0;lo<grids.size();lo+=4096){
        size_t n=std::min(size_t(4096),grids.size()-lo);
        vector<vector<TraceCandidate>> group(n);
        parallel(threads,n,[&](size_t j){
            int k=int(lo+j);
            if(prior.groups[k][0].depth<6)group[j]=targets(grids[k],k,rings);
            stats[k].offered=group[j].size();
        });
        for(auto &v:group)rays.insert(rays.end(),v.begin(),v.end());
    }
    std::cout<<"testing "<<rays.size()<<" growth paths at "<<seconds()<<" s"<<std::endl;
    std::sort(rays.begin(),rays.end());
    std::atomic<u64> next{0},done{0},passed{0},probes{0};
    parallel(threads,threads,[&](size_t){
        auto f=std::make_unique<Scan>(probability_source),raw=std::make_unique<Scan>(ct_source);
        for(;;){
            auto first=next.fetch_add(128);if(first>=rays.size())break;
            int good=0,count=0;
            for(size_t i=first;i<std::min(size_t(first)+128,rays.size());i++){
                auto &job=rays[i];auto &r=grids[job.section];
                auto &x=r.points[job.ray.node],&y=r.points[job.ray.parent];
                int n=std::max(1,int(std::ceil(len(x.p-y.p)/2.)));
                Profile status;
                // Test the endpoint first, then the entire return path. No
                // snapping across an ambiguous ridge or a dark CT trough.
                for(int j=n;j>0;--j){
                    float t=float(j)/n;
                    profile(*f,*raw,y.p+(x.p-y.p)*t,unit(y.n+(x.n-y.n)*t),status);
                    ++count;
                    if(!status.clear()||status.worst>1.5f)break;
                }
                if(status.passed==n&&status.worst<=1.5f){job.pass=1;++good;}
            }
            passed+=good;probes+=count;
            u64 complete=++done;
            if(!(complete%8192))std::cout<<"screened "<<complete*128<<"/"<<rays.size()
                <<" supported "<<passed<<" at "<<seconds()<<" s"<<std::endl;
        }
        check(!f->z.allocation_failed&&!raw->z.allocation_failed,"scanner allocation failed");
    });
    u64 candidates=rays.size();
    for(auto &r:rays)if(r.pass)stats[r.section].changes.push_back(r.ray);
    vector<TraceCandidate>().swap(rays);
    parallel(threads,grids.size(),[&](size_t j){
        auto &s=stats[j];s.supported=s.changes.size();
        anchored(grids[j],s.changes);
    });
    auto folder=dest/"trace.partial";
    check(fs::create_directory(folder),"trace output exists");
    u64 accepted=0,expanded=0;
    std::unordered_map<int,bool> changed;
    for(size_t i=0;i<stats.size();i++){
        auto n=stats[i].changes.size();accepted+=n;expanded+=n>0;
        changed.emplace(grids[i].patch.id,n>0);
    }
    std::ofstream log(dest/"extensions.csv"),edits(folder/"sections.bin",std::ios::binary);
    log<<"section,step,proposed,supported,anchored\n";
    FileHeader header{{'G','C','T','R','A','C','E','1'},u32(grids.size()),u32(rings),accepted,candidates};
    write(edits,&header,1);
    for(size_t i=0;i<grids.size();i++){
        auto &r=grids[i];auto &s=stats[i];u32 n=u32(s.changes.size());
        log<<r.patch.id<<','<<r.patch.step<<','<<s.offered<<','<<s.supported<<','<<n<<'\n';
        write(edits,&r.patch.id,1);write(edits,&n,1);write(edits,s.changes.data(),n);
    }
    std::ifstream poses(base/"active"/"placements.csv");
    std::ofstream updated(folder/"placements.csv"),route(folder/"trace.path");
    route<<fs::absolute(base).u8string()<<'\n';
    string line;
    check(bool(std::getline(poses,line)),"missing traced source positions");
    updated<<line<<'\n';
    while(std::getline(poses,line)){
        auto id=std::stoi(line.substr(line.find(',')+1));
        auto last=line.rfind(',');
        auto d=std::stoi(line.substr(last+1))+int(changed.at(id));
        check(d>=0&&d<=6,"trace round limit");
        updated<<line.substr(0,last+1)<<d<<'\n';
    }
    fs::copy_file(base/"active"/"parts.i32",folder/"parts.i32");
    route.close();log.close();edits.close();updated.close();
    check(route.good()&&log.good()&&edits.good()&&poses.eof()&&updated.good(),"trace write failed");
    std::ofstream result(dest/"trace.json");
    result<<"{\"candidates\": "<<candidates<<", \"probes\": "<<probes<<", \"supported\": "<<passed
          <<", \"anchored\": "<<accepted<<", \"expanded\": "<<expanded<<", \"rings\": "<<rings<<"}\n";
    result.close();check(result.good(),"trace report");
    publish_directory(folder,dest/"active");
    std::cout<<"anchored "<<accepted<<" nodes in "<<expanded<<" sections at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
