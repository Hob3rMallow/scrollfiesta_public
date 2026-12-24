#pragma once
#include "common.hpp"
#include "spatial.hpp"
#include <unordered_map>
#include <iomanip>

// Work in the saved chart frame, never in packed page/strip coordinates.
namespace gc {
struct GridView {
    const Result &r;
    vector<int> at;
    explicit GridView(const Result &res):r(res),at(size_t(r.patch.w)*r.patch.h,-1) {
        for(int i=0;i<int(r.points.size());i++){
            auto &p=r.points[i];
            at[size_t(p.v)*r.patch.w+p.u]=i;
        }
    }
    int find(int u,int v)const{
        if(unsigned(u)>=r.patch.w||unsigned(v)>=r.patch.h)return -1;
        return at[size_t(v)*r.patch.w+u];
    }
    // An edge must remain on this component and near unit scale.
    V tangent(const Node &p,int du,int dv)const{
        V t{};int n=0;
        for(int d:{-1,1}){
            int i=find(p.u+d*du,p.v+d*dv);
            if(i<0 || r.points[i].component()!=p.component())continue;
            V e=(r.points[i].p-p.p)*(float(d)/r.patch.step);
            if(norm2(e)>.49f && norm2(e)<1.69f){t=t+e;n++;}
        }
        return n?t*(1.f/n):V{};
    }
};
struct Pose{
    double c=1,s=0,tx=0,ty=0;
    UV apply(UV p)const{return {c*p.x-s*p.y+tx,s*p.x+c*p.y+ty};}
    UV inverse(UV p)const{return {c*(p.x-tx)+s*(p.y-ty),-s*(p.x-tx)+c*(p.y-ty)};}
};
struct Fit {
    Pose b_to_a;
    double rms=0,span=0,normal=0;
};
struct Moments {
    UV a{},b{};
    double aa=0,bb=0,ab=0,cr=0,dn=0;
    int n=0,real=0;
    void add(UV x,UV y,double separation,bool data) {
        ++n;real+=data;a=a+x;b=b+y;aa+=norm2(x);bb+=norm2(y);
        ab+=dot(x,y);cr+=det(y,x);dn+=separation*separation;
    }
    Fit fit()const{
        Fit f{};
        if(n<2)return f;
        auto x=a*(1./n),y=b*(1./n);
        double u=ab-n*dot(x,y),v=cr-n*det(y,x),m=std::hypot(u,v);
        if(m<1.e-7)return f;
        double l=aa-n*norm2(x),r=bb-n*norm2(y);
        f.span=std::sqrt(std::max(0.,std::min(l,r)/n));
        f.rms=std::sqrt(std::max(0.,(l+r-2*m)/n));
        f.normal=std::sqrt(dn/n);
        f.b_to_a={u/m,v/m,0,0};
        auto t=x-f.b_to_a.apply(y);f.b_to_a.tx=t.x;f.b_to_a.ty=t.y;
        return f;
    }
};
struct ContactIndex {
    struct Ref{int patch,node,next;};
    const vector<Result> &all;
    Lattice bins;
    vector<Ref> refs;
    static Bounds bounds(const vector<Result> &groups){
        Bounds b;for(auto &g:groups)for(auto &p:g.points)if(p.data())b.add(p.p);
        return b;
    }
    explicit ContactIndex(const vector<Result> &groups):all(groups),bins(bounds(groups),8){
        size_t total=0;
        for(auto &g:all)total+=g.patch.data;
        check(total<INT32_MAX,"too many proposed nodes");
        refs.reserve(total);
        for(int i=0;i<int(all.size());++i){
            auto &r=all[i];
            for(int j=0;j<int(r.points.size());++j){
                auto &p=r.points[j];
                if(!p.data())continue;
                if(r.patch.step==1 && r.patch.data>100 && ((p.u|p.v)&1))continue;
                int &first=bins.heads[bins.index(p.p)];
                refs.push_back({i,j,first});first=int(refs.size()-1);
            }
        }
    }
    // One vote per query sample. Fit the tangential displacement instead of
    // treating the nearest sampled vertex as the corresponding point.
    void observe(int i,V p,V n,V du,V dv,UV uv,bool data,std::unordered_map<int,Moments> &mom)const{
        double uu=norm2(du),uvv=dot(du,dv),vv=norm2(dv),den=uu*vv-uvv*uvv;
        if(!(den>.35 && den<2.2))return;
        float best=1e10f; int winner=-1,other=-1;float sep=0;
        const float rad=3.7f;
        bins.visit(p,rad,[&](int j){
            for(;j>=0;j=refs[j].next){
                auto &ref=refs[j]; if(ref.patch==i)continue;
                auto &q=all[ref.patch].points[ref.node];
                auto delta=q.p-p;float dd=norm2(delta);
                if(dd>rad*rad||dd>best)continue;
                if(dot(n,q.n)<.94f)continue;
                float h1=dot(n,delta),h2=dot(q.n,delta);
                if(std::max(std::abs(h1),std::abs(h2))>1.25f)continue;
                float score=dd+2*(h1*h1+h2*h2);
                if(score>=best)continue;
                best=score;winner=ref.patch;other=ref.node;sep=std::max(std::abs(h1),std::abs(h2));
            }
        });
        if(winner<0)return;
        auto &to=all[winner];auto &q=to.points[other];auto delta=q.p-p;
        double r=dot(du,delta),s=dot(dv,delta);
        UV foot=uv+UV{(vv*r-uvv*s)/den,(uu*s-uvv*r)/den};
        mom[winner].add(foot,to.patch.uv(q),sep,data);
    }
};
// For a scrap too small to sustain a quadric, project its original observations
// into a larger close-up. A successful refit must still yield a real shared seam.
inline void raw_contacts(const Input &in,int i,const ContactIndex &ix,std::unordered_map<int,Moments> &mom){
    const auto &g=in.groups[i];auto &m=in.mesh;
    std::unordered_map<int,bool> seen;
    for(size_t k=0;k<g.patch.faces;k++){
        auto f=m.faces+3ull*in.order[g.offset+k];V p[3];UV uv[3];
        for(int l=0;l<3;l++){
            std::memcpy(&p[l],m.verts+3ull*f[l],12);
            std::memcpy(&uv[l],m.uv64+2ull*f[l],16);
        }
        auto ab=uv[1]-uv[0],ac=uv[2]-uv[0];double jac=det(ab,ac);
        if(std::abs(jac)<.001)continue;
        auto b=p[1]-p[0],c=p[2]-p[0];
        auto du=b*float(ac.y/jac)-c*float(ab.y/jac),dv=c*float(ab.x/jac)-b*float(ac.x/jac);
        for(int l=0;l<3;l++)if(seen.emplace(f[l],true).second)
            ix.observe(i,p[l],unit(cross(du,dv)),du,dv,
                       uv[l]+UV{g.patch.x0-ix.all[i].patch.x0,g.patch.y0-ix.all[i].patch.y0},true,mom);
    }
}
struct Edge {
    int a=0,b=0;Fit f;
    int hits=0,observed=0;
    double score=0;
    bool small=false;
};
inline vector<Edge> candidates(const Input &in,const vector<Result> &all,int threads,const fs::path &dir){
    ContactIndex index(all);
    std::cout<<"indexed "<<index.refs.size()<<" data samples at "<<seconds()<<" s"<<std::endl;
    vector<vector<Edge>> batches(all.size());
    vector<int> tested(all.size());
    parallel(threads,all.size(),[&](size_t k){
        int i=int(k);
        auto &r=all[i];auto &p=r.patch;
        std::unordered_map<int,Moments> mom;
        if(!p.data)raw_contacts(in,i,index,mom);
        else{
            GridView grid(r);
            for(auto &n:r.points){
                if(p.step<4 && p.data>150 && ((n.u*p.step)%4 || (n.v*p.step)%4))continue;
                index.observe(i,n.p,n.n,grid.tangent(n,1,0),grid.tangent(n,0,1),p.uv(n),n.data(),mom);
            }
        }
        tested[i]=int(mom.size());
        for(const auto &pair:mom){
            auto &m=pair.second;
            bool tiny=p.data<30;
            auto f=m.fit();
            if(m.n<(tiny?3:7) || f.span<(tiny?1.2:4.) || f.normal>.9 || f.rms>(tiny?.55:1.25))continue;
            // Sort independent of the direction from which the contact was seen.
            double score=f.span*std::sqrt(double(std::min(m.n,1024)))/(1+f.rms+f.normal);
            batches[i].push_back({i,pair.first,f,m.n,m.real,score,tiny});
        }
    });
    vector<Edge> out;
    std::ofstream report(dir/"search.csv");
    report<<"region,points,halo,source_faces,source_area_vox2,tray,neighbours,fits\n";
    for(size_t i=0;i<all.size();i++){
        auto &p=all[i].patch;
        report<<p.id<<','<<p.data<<','<<p.fill<<','<<p.faces<<','<<std::setprecision(12)<<p.area<<','
              <<p.tray<<','<<tested[i]<<','<<batches[i].size()<<'\n';
        out.insert(out.end(),batches[i].begin(),batches[i].end());
    }
    report.close();check(report.good(),"search.csv");
    std::sort(out.begin(),out.end(),[](const Edge &a,const Edge &b){
        if(a.score!=b.score)return a.score>b.score;
        return std::tie(a.a,a.b)<std::tie(b.a,b.b);
    });
    std::cout<<"fit candidates "<<out.size()<<" at "<<seconds()<<" s"<<std::endl;
    return out;
}
} // namespace gc
