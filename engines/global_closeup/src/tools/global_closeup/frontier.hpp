#pragma once
#include "resolve.hpp"

namespace gc {
// A contact is the midpoint of a short segment in the common tangent plane.
// Both local frames vote on its orientation. A line of nearby samples alone
// can otherwise fit a half-turn that places two interiors on top of each other.
struct Witness {
    UV a,b;
    double c,s,separation,gap;
    int other;
};

struct Match {
    Edge edge;
    int contacts=0;
    double angular=0,gap=0;
    int tight=0;
};

inline Match fit_front(int a,int b,const vector<Witness> &pairs){
    Match out;
    auto &e=out.edge;e.a=a;e.b=b;
    out.contacts=int(pairs.size());
    if(pairs.size()<4)return out;
    Moments m;
    double c=0,s=0;
    auto add=[&](const Witness &p){
        m.add(p.a,p.b,p.separation,true);
        c+=p.c;s+=p.s;
    };
    auto solve=[&](){
        auto f=m.fit();
        if(m.n<2)return f;
        UV x=m.a*(1./m.n),y=m.b*(1./m.n);
        double dx=m.ab-m.n*dot(x,y),dy=m.cr-m.n*det(y,x);
        // One local frame carries the weight of a four-pixel baseline.
        double k=dx+16*c,l=dy+16*s,r=std::hypot(k,l);
        if(r<1.e-6)return Fit{};
        Pose t{k/r,l/r,0,0};
        auto delta=x-t.apply(y);t.tx=delta.x;t.ty=delta.y;
        f.b_to_a=t;
        return f;
    };
    for(auto &p:pairs)add(p);
    Fit fit=solve();
    auto cost=[](Pose t,const Witness &p){
        double cosine=t.c*p.c+t.s*p.s;
        return norm2(t.apply(p.b)-p.a)+32*(1-cosine);
    };
    // Use consensus to discard isolated hits on a second ridge. Sample always
    // in row order and include both ends even when a front has many witnesses.
    auto quality=[&](Pose t){
        double q=0;
        for(auto &p:pairs)q+=std::max(0.,6.25-cost(t,p));
        return q;
    };
    double best=quality(fit.b_to_a);
    if(best<4.75*pairs.size()){
        size_t n=std::min<size_t>(24,pairs.size());
        for(size_t i=0;i<n;i++){
            auto &p=pairs[i*(pairs.size()-1)/(n-1)];
            Pose t{p.c,p.s,0,0};
            auto delta=p.a-t.apply(p.b);
            t.tx=delta.x;t.ty=delta.y;
            double score=quality(t);
            if(score>best){best=score;fit.b_to_a=t;}
        }
    }
    for(double cut:{6.25,4.}){
        m={};c=s=0;
        for(auto &p:pairs)if(cost(fit.b_to_a,p)<=cut)add(p);
        if(m.n<4 || 2*m.n<out.contacts)return out;
        fit=solve();
    }
    double rms=0,angle=0,gap=0;
    std::unordered_set<int> seen;
    int count=0;
    for(auto &p:pairs){
        auto &t=fit.b_to_a;
        if(cost(t,p)>4.)continue;
        rms+=norm2(t.apply(p.b)-p.a);
        angle+=std::max(0.,2*(1-t.c*p.c-t.s*p.s));
        gap+=p.gap;
        out.tight+=p.gap<=6;
        ++count;seen.insert(p.other);
    }
    if(count<4||seen.size()<3||2*count<out.contacts)return out;
    fit.rms=std::sqrt(rms/count);
    out.angular=std::sqrt(angle/count);
    out.gap=gap/count;
    if(fit.span<2.5||fit.rms>1.25||fit.normal>1.05||out.angular>.22)return out;
    e.f=fit;e.hits=count;e.observed=out.tight;
    e.score=fit.span*std::sqrt(double(std::min(count,1024)))/
            (1+fit.rms+fit.normal+out.angular*4+out.gap*.1);
    return out;
}

struct FrontIndex {
    struct Sample { V u;int group,node,next; };
    struct Range {int first=0,last=0;};
    const vector<Result> &all;
    Lattice bins;
    vector<Sample> samples;
    vector<Range> active;
    static Bounds extent(const vector<Result> &data){
        auto box=ContactIndex::bounds(data);
        V pad{32,32,32};
        box.lo=box.lo-pad;box.hi=box.hi+pad;
        return box;
    }
    static vector<Sample> rim(const Result &r,int id){
        vector<Sample> result;
        if(!r.patch.data)return result;
        GridView grid(r);
        for(int i=0;i<int(r.points.size());i++){
            const auto &p=r.points[i];
            if(!p.data())continue;
            if(r.patch.step==1 && r.patch.data>150 && ((p.u+p.v)&1))continue;
            bool boundary=false;
            for(int y=-1;y<=1&&!boundary;y++)for(int x=-1;x<=1;x++){
                int j=grid.find(p.u+x,p.v+y);
                if(j<0 || !r.points[j].data() || r.points[j].component()!=p.component()){
                    boundary=true;break;
                }
            }
            if(!boundary)continue;
            V du=grid.tangent(p,1,0),dv=grid.tangent(p,0,1);
            V u=du+cross(dv,p.n);
            u=u-p.n*dot(u,p.n);
            if(norm2(u)<.5f)continue;
            result.push_back({unit(u),id,i,-1});
        }
        return result;
    }
    void replace(int k,const vector<Sample> &points){
        check(samples.size()+points.size()<INT32_MAX,"front posting limit");
        active[k].first=int(samples.size());
        for(auto entry:points){
            int &head=bins.heads[bins.index(all[k].points[entry.node].p)];
            entry.next=head;head=int(samples.size());
            samples.push_back(entry);
        }
        active[k].last=int(samples.size());
    }
    explicit FrontIndex(const vector<Result> &data,int threads)
        :all(data),bins(extent(data),10),active(data.size()){
        size_t n=0;
        for(auto &g:data)n+=g.patch.data;
        samples.reserve(n/2);
        for(size_t lo=0;lo<data.size();lo+=1024){
            vector<vector<Sample>> batch(std::min(size_t(1024),data.size()-lo));
            parallel(threads,batch.size(),[&](size_t i){batch[i]=rim(data[lo+i],int(lo+i));});
            for(size_t i=0;i<batch.size();i++)replace(int(lo+i),batch[i]);
        }
        std::cout<<"indexed "<<samples.size()<<" rim samples at "<<seconds()<<" s"<<std::endl;
    }
    // Previous postings stay in the chains. A generation range check is done
    // before indexing the grid, so retired indices never refer to replacement nodes.
    void joined(int a,int b){
        active[b]={};
        replace(a,rim(all[a],a));
    }
    vector<Match> search(int a,double radius,size_t &neighbours)const{
        auto &r=all[a];
        std::unordered_map<int,vector<Witness>> hits;
        for(int i=active[a].first;i<active[a].last;i++){
            auto &f=samples[i];auto &p=r.points[f.node];V pv=cross(p.n,f.u);
            struct Best {int group=-1,index=-1;float score=0;};
            std::array<Best,6> selected{};
            int used=0;
            bins.visit(p.p,float(radius),[&](int j){
                for(;j>=0;j=samples[j].next){
                    auto &other=samples[j];int b=other.group;
                    if(b==a || j<active[b].first || j>=active[b].last)continue;
                    auto &q=all[b].points[other.node];
                    V d=q.p-p.p;float d2=norm2(d);
                    if(d2>radius*radius||dot(p.n,q.n)<.94f)continue;
                    float h1=dot(d,p.n),h2=dot(d,q.n);
                    if(std::max(std::abs(h1),std::abs(h2))>1.9f || std::abs(h1+h2)>2.8f)continue;
                    float score=d2+3*(h1*h1+h2*h2);
                    int k=0;
                    while(k<used && selected[k].group!=b)k++;
                    if(k==used && used==int(selected.size())){
                        k=0;for(int l=1;l<used;l++)if(selected[l].score>selected[k].score)k=l;
                    }
                    if(k==used)used++;
                    else if(selected[k].score<=score)continue;
                    selected[k]={b,j,score};
                }
            });
            for(int k=0;k<used;k++){
                int b=selected[k].group;auto &partner=all[b];
                auto &g=samples[selected[k].index];auto &q=partner.points[g.node];
                V d=q.p-p.p,qv=cross(q.n,g.u);
                double c=dot(f.u,g.u)+dot(pv,qv),s=dot(pv,g.u)-dot(f.u,qv);
                double z=std::hypot(c,s);
                if(z<1.8)continue;
                auto x=r.patch.uv(p)+UV{.5*dot(d,f.u),.5*dot(d,pv)};
                auto y=partner.patch.uv(q)-UV{.5*dot(d,g.u),.5*dot(d,qv)};
                hits[b].push_back({x,y,c/z,s/z,std::abs(.5*dot(d,q.n+p.n)),len(d),g.node});
            }
        }
        neighbours=hits.size();
        vector<Match> out;
        for(auto &kv:hits){
            auto record=fit_front(a,kv.first,kv.second);
            if(record.edge.hits)out.push_back(record);
        }
        std::sort(out.begin(),out.end(),[](const Match &x,const Match &y){
            if(x.edge.score!=y.edge.score)return x.edge.score>y.edge.score;
            return x.edge.b<y.edge.b;
        });
        return out;
    }
};
} // namespace gc
