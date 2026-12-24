#pragma once
#include "trace.hpp"

namespace gc::chart_joint {
// Fill a short trim gap *inside* a single candidate fit. This is interpolation
// between two independently measured charts. No previous bridge, one-sided
// extrapolation or prior hole fill is a permissible endpoint.
struct Crossing {
    int node,left,right;
    V p,n;
    double score;
    u64 key;
    Profile proof{};
    bool passed=false;
};

inline vector<Crossing> crossings(const Result &r){
    GridView g(r);
    vector<Crossing> out;
    for(int i=0;i<int(r.points.size());++i){
        auto &missing=r.points[i];
        if(missing.data())continue;
        Crossing best{};best.score=1.e20;
        for(auto d:std::array<std::array<int,2>,4>{{{1,0},{0,1},{1,1},{1,-1}}}){
            int du=d[0],dv=d[1];
            auto end=[&](int sign){
                for(int s=1;s<=3;++s){
                    int j=g.find(missing.u+sign*s*du,missing.v+sign*s*dv);
                    if(j<0)return -1;
                    auto &other=r.points[j];
                    if(other.component()!=missing.component())return -1;
                    if(other.data())return other.support()<2?j:-1;
                }
                return -1;
            };
            int a=end(-1),b=end(1);
            if(a<0||b<0)continue;
            auto &u=r.points[a],&v=r.points[b];
            if(u.chart==v.chart||dot(u.n,v.n)<.94f)continue;
            auto x=r.patch.uv(u),y=r.patch.uv(v),q=r.patch.uv(missing);
            double length=std::sqrt(norm2(y-x));
            double fraction=std::sqrt(norm2(q-x))/length;
            V delta=v.p-u.p;
            if(length>20.||norm2(delta)<.80*length*length||norm2(delta)>1.25*length*length||
               std::abs(dot(delta,u.n+v.n))>.65*length)continue;
            V p=u.p+delta*float(fraction),n=unit(u.n+(v.n-u.n)*float(fraction));
            if(dot(n,missing.n)<.90f||len(missing.p-p)>3.f)continue;
            double score=std::abs(len(delta)-length)+.1*length+.5*len(missing.p-p);
            if(score<best.score)best={i,a,b,p,n,score,morton(p)};
        }
        if(best.score<1.e20)out.push_back(best);
    }
    std::sort(out.begin(),out.end(),[](const Crossing &a,const Crossing &b){
        return std::tie(a.key,a.node)<std::tie(b.key,b.node);
    });
    return out;
}
inline void seams(const fs::path &base,const fs::path &dest,const fs::path &probability,
                  const fs::path &ct,int threads){
    check(threads>=1&&threads<=16&&!fs::exists(dest/"active")&&
          fs::exists(base/"selected.bin")&&!fs::exists(base/"seams.csv"),"joint seam inputs");
    Frozen old;old.open(base);
    check(old.grids.size()==1&&old.groups[0].size()>1,"need a single joint trial");
    auto &r=old.grids[0];
    for(auto &node:r.points)check(node.support()!=3,"already scanned joint fit");
    auto pairs=crossings(r);
    std::cout<<"testing "<<pairs.size()<<" two-sided seam samples at "<<seconds()<<" s"<<std::endl;
    Scan probability_source(probability),ct_source(ct);
    std::atomic<size_t> next{0};
    parallel(threads,threads,[&](size_t){
        auto f=std::make_unique<Scan>(probability_source),raw=std::make_unique<Scan>(ct_source);
        for(;;){
            size_t first=next.fetch_add(128);
            if(first>=pairs.size())break;
            for(size_t k=first;k<std::min(first+128,pairs.size());++k){
                auto &link=pairs[k];
                auto &a=r.points[link.left],&b=r.points[link.right];
                int steps=int(std::ceil(len(b.p-a.p)/2.));
                profile(*f,*raw,link.p,link.n,link.proof);
                for(int j=0;j<=steps&&link.proof.clear()&&link.proof.worst<=1.5f;++j){
                    float t=float(j)/steps;
                    profile(*f,*raw,a.p+(b.p-a.p)*t,unit(a.n+(b.n-a.n)*t),link.proof);
                }
                link.passed=link.proof.clear()&&link.proof.worst<=1.5f;
            }
        }
        check(!f->z.allocation_failed&&!raw->z.allocation_failed,"joint scanner allocation failed");
    });
    vector<Extension> accepted;
    Result trial=r;
    for(auto &p:pairs)if(p.passed){
        auto &x=trial.points[p.node];
        x.p=p.p;x.n=p.n;
        auto &a=r.points[p.left],&b=r.points[p.right];
        accepted.push_back({p.node,norm2(x.p-a.p)<=norm2(x.p-b.p)?p.left:p.right});
    }
    auto supported=accepted.size();
    anchored(trial,accepted);
    for(auto e:accepted){
        auto &p=r.points[e.node];
        p.p=trial.points[e.node].p;p.n=trial.points[e.node].n;
        activate(r,e);
    }
    std::cout<<"supported "<<supported<<" anchored "<<accepted.size()<<" at "<<seconds()<<" s"<<std::endl;
    auto folder=dest/"seams.partial";
    check(fs::create_directory(folder),"existing seam trial");
    std::ofstream details(dest/"seams.csv");
    details<<"node,left,right,count,passed,worst_offset,anchored\n";
    for(auto &p:pairs)details<<p.node<<','<<p.left<<','<<p.right<<','<<int(p.proof.count)<<','
        <<int(p.proof.passed)<<','<<p.proof.worst<<','<<(r.points[p.node].support()==3)<<'\n';
    std::ofstream out(folder/"sections.bin",std::ios::binary);
    u32 n=u32(old.groups[0].size());
    FileHeader header{{'G','C','S','E','C','T','2',0},1,n,r.patch.charts,r.patch.faces};
    write(out,&header,1);write(out,&r.patch,1);write(out,r.points.data(),r.points.size());
    write(out,&n,1);write(out,old.groups[0].data(),n);
    details.close();out.close();check(out.good()&&details.good(),"incomplete seam data");
    for(auto file:{"parts.i32","placements.csv"})fs::copy_file(base/"active"/file,folder/file);
    publish_directory(folder,dest/"active");
}
} // namespace gc::chart_joint
