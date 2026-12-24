#pragma once
#include "contacts.hpp"
#include "triangles.hpp"
#include <unordered_set>

namespace gc {
// Each placement maps the local UV frame in proposals.bin into its current grid.
// Compose poses in double precision. Never take observations from a previous fit.
inline Pose compose(Pose a,Pose b){
    auto t=a.apply({b.tx,b.ty});
    return {a.c*b.c-a.s*b.s,a.s*b.c+a.c*b.s,t.x,t.y};
}
inline Pose inverse(Pose a){
    auto t=a.inverse({});
    return {a.c,-a.s,t.x,t.y};
}
struct Assembly {
    vector<int> parent;
    vector<Patch> original;
    vector<vector<int>> children;
    vector<Pose> placement;
    explicit Assembly(const vector<Result> &all):parent(all.size()),original(all.size()),
        children(all.size()),placement(all.size()){
        for(int i=0;i<int(all.size());++i){
            original[i]=all[i].patch;parent[i]=i;children[i].push_back(i);
        }
    }
    void attach(vector<Result> &all,int a,int b,Pose t,Result fused){
        check(a!=b && unsigned(a)<all.size() && unsigned(b)<all.size() &&
              parent[a]==a && parent[b]==b,"invalid or repeated join");
        check(fused.patch.id==all[a].patch.id &&
              fused.patch.charts==all[a].patch.charts+all[b].patch.charts &&
              fused.patch.faces==all[a].patch.faces+all[b].patch.faces,"inconsistent membership");
        Pose shift{1,0,-fused.patch.x0,-fused.patch.y0};
        for(int i:children[a])placement[i]=compose(shift,placement[i]);
        for(int i:children[b]){
            placement[i]=compose(shift,compose(t,placement[i]));
            parent[i]=a;children[a].push_back(i);
        }
        children[b].clear();all[a]=std::move(fused);
        all[b].points.clear();all[b].points.shrink_to_fit();all[b].patch.data=all[b].patch.fill=0;
    }
};
struct Join {
    string reason="untried";
    double akeep=0,bkeep=0,band=0;
    u32 mixed=0;
    u32 landed=0,bad=0;
    double worst=0;
    Result fused;
};
inline void add_observations(const Input &in,int i,Pose rot,UV shift,Surface &s,Patch &p,
                             const std::unordered_set<int> *include=nullptr){
    auto &g=in.groups[i];auto &m=in.mesh;
    CloseupObsGate gate{};CloseupObsGate_default(&gate);
    // Bounded scratch RAM even when the pair has millions of original faces.
    constexpr size_t chunk=65536;
    for(size_t lo=0;lo<g.patch.faces;lo+=chunk){
        size_t nf=std::min(size_t(g.patch.faces)-lo,chunk);
        vector<float> xyz(nf*9);
        vector<double> uv(nf*6);
        vector<int> faces(nf*3),labels(nf);
        size_t live=0;
        for(size_t k=0;k<nf;k++){
            auto *face=m.faces+size_t(in.order[g.offset+lo+k])*3;
            if(include && !include->count(in.chart[face[0]]))continue;
            labels[live]=in.chart[face[0]];
            for(size_t j=0;j<3;j++){
                size_t v=face[j],t=3*live+j;
                std::copy_n(m.verts+3*v,3,xyz.data()+3*t);
                auto q=rot.apply({m.uv64[2*v],m.uv64[2*v+1]})+shift;
                uv[2*t]=q.x;uv[2*t+1]=q.y;faces[t]=int(t);
            }
            ++live;
        }
        size_t used=0,gated=0;
        check(!CloseupObs_add_faces(&s.obs,xyz.data(),uv.data(),faces.data(),live,nullptr,labels.data(),
                                    &gate,&used,&gated),"refit observations");
        p.gated+=u32(gated);
    }
}
inline bool supported(const GridView &g,UV uv,V p,V normal){
    const auto h=g.r.patch.step;
    int u=int(std::round(uv.x/h)),v=int(std::round(uv.y/h));
    for(int j=v-1;j<=v+1;j++)for(int i=u-1;i<=u+1;i++){
        int k=g.find(i,j);if(k<0)continue;
        auto &n=g.r.points[k];
        if(!n.data()||dot(normal,n.n)<.90f)continue;
        auto d=n.p-p;
        if(norm2(d)<(h+1.)*(h+1.) && std::abs(dot(d,n.n))<1.5 && std::abs(dot(d,normal))<1.5)return true;
    }
    return false;
}
inline bool contact_conflicts(const Result &a,const Result &b,Pose t,Join &out){
    // Check both views in their entirety. A short clean rim cannot excuse a different layer farther in.
    auto conflicts=[&](const Result &x,const Result &y,const Pose &t,bool reverse){
        GridView gy(y);int landed=0,bad=0,good=0;
        for(auto &p:x.points)if(p.data()){
            auto uv=x.patch.uv(p);
            auto q=reverse?t.inverse(uv):t.apply(uv);
            int j=gy.find(int(std::round(q.x/y.patch.step)),int(std::round(q.y/y.patch.step)));
            if(j<0 || !y.points[j].data())continue;
            auto &p2=y.points[j];V d=p.p-p2.p;
            ++landed;
            out.worst=std::max(out.worst,double(std::abs(dot(d,p2.n))));
            if(std::abs(dot(d,p2.n))>2.25 || len(d)>y.patch.step+2.5 || dot(p.n,p2.n)<.85f)bad++;
            else good++;
        }
        out.landed+=landed;out.bad+=bad;
        if(bad>std::max(1,landed/100))return 1;
        return good>.92*x.patch.data?2:0;
    };
    if(a.patch.data&&b.patch.data){
        int ca=conflicts(a,b,t,true),cb=conflicts(b,a,t,false);
        if(ca||cb){
            out.reason=ca==1||cb==1?"wrong_layer":"already_covered";return true;
        }
    }
    return false;
}
inline Join trial(const Input &in,const vector<Result> &all,const Edge &e,const Assembly *state=nullptr){
    const auto &a=all[e.a],&b=all[e.b];
    auto &pa=a.patch,&pb=b.patch;
    Join out;
    auto t=e.f.b_to_a;
    if(contact_conflicts(a,b,t,out))return out;
    // Compose the transforms with the original local origins, not float atlas offsets.
    auto visit=[&](int root,Pose rotation,auto fn){
        auto member=[&](int i){
            auto &x=in.groups[i].patch,&y=state?state->original[i]:all[i].patch;
            Pose pose=state?compose(rotation,state->placement[i]):rotation;
            fn(i,pose,pose.apply({x.x0-y.x0,x.y0-y.y0})-pose.apply({}));
        };
        if(state){for(int i:state->children[root])member(i);}
        else member(root);
    };
    UV lo{1e99,1e99},hi{-1e99,-1e99};
    auto extend=[&](int i,Pose pose,UV shift){
        auto &p=in.groups[i].patch;
        for(double u:{0.,double(p.w)})for(double v:{0.,double(p.h)}){
            auto q=pose.apply({u,v})+shift;
            lo.x=std::min(lo.x,q.x);lo.y=std::min(lo.y,q.y);
            hi.x=std::max(hi.x,q.x);hi.y=std::max(hi.y,q.y);
        }
    };
    visit(e.a,{},extend);visit(e.b,t,extend);
    lo={std::floor(lo.x),std::floor(lo.y)};
    Patch p{};p.id=pa.id;p.x0=lo.x;p.y0=lo.y;p.w=u32(std::ceil(hi.x-lo.x));p.h=u32(std::ceil(hi.y-lo.y));
    p.tray=std::min(pa.tray,pb.tray);p.area=pa.area+pb.area;p.faces=pa.faces+pb.faces;p.charts=pa.charts+pb.charts;
    int h=std::max(pa.step,pb.step);
    if((p.w+32.)*(p.h+32.)/(h*h)>20000000){out.reason="oversized";return out;}
    Surface surf;
    auto collect=[&](int i,Pose pose,UV shift){add_observations(in,i,pose,shift-lo,surf,p);};
    visit(e.a,{},collect);visit(e.b,t,collect);
    auto r=finish(surf,p,h,h);
    if(!r.patch.data){out.reason="empty";return out;}
    GridView g(r);UV origin{r.patch.x0,r.patch.y0};
    auto retention=[&](const Result &old,Pose pose){
        u32 hit=0;
        for(auto &n:old.points)if(n.data())
            hit+=supported(g,pose.apply(old.patch.uv(n))-origin,n.p,n.n);
        return old.patch.data?double(hit)/old.patch.data:0.;
    };
    out.akeep=retention(a,{});out.bkeep=retention(b,t);
    if((pa.data && out.akeep<.96)||(pb.data && out.bkeep<.96)){out.reason="lost_support";return out;}
    double total=0,band=0;
    std::unordered_map<int,int> connected;
    auto root=[&](int k){
        auto it=connected.emplace(k,k).first;
        while(it->first!=it->second)it=connected.find(it->second);
        return it->first;
    };
    triangles(r,[&](Face f){
        auto m=metric(r,f);
        total+=m.area;
        if(!m.valid || !m.band)return;
        band+=m.area;
        auto from=[&](int k){return in.region.at(r.points[k].chart);};
        int x=from(f.a),y=from(f.b),z=from(f.c);
        if(x==y && x==z)return;
        if(state){
            int rx=root(x),ry=root(y),rz=root(z);
            connected[ry]=connected[rz]=rx;
            x=state->parent[x];y=state->parent[y];z=state->parent[z];
        }
        if(x!=y || x!=z)++out.mixed;
    });
    out.band=total>0?band/total:0;
    if(out.mixed<(e.small?2u:4u)){out.reason="no_seam";return out;}
    if(state)for(int k:{e.a,e.b})for(int i:state->children[k]){
        if(root(i)!=root(e.a)){out.reason="lost_seam";return out;}
    }
    if(out.band<.90){out.reason="stretch";return out;}
    out.reason="merged";out.fused=std::move(r);return out;
}
inline void resolve(const fs::path &layout,const fs::path &dir,int threads){
    check(threads>0 && threads<=64,"thread count");
    check(!fs::exists(dir/"refits.bin"),"refits already present");
    Input input;input.open(layout,dir);
    auto all=proposals(dir);
    check(input.groups.size()==all.size(),"mismatched input count");
    for(size_t i=0;i<all.size();i++){
        auto &x=all[i].patch,&y=input.groups[i].patch;
        check(x.id==y.id && x.faces==y.faces && x.charts==y.charts,"mismatched source group");
    }
    auto edges=candidates(input,all,threads,dir);
    std::ofstream audit(dir/"joins.csv"),output(dir/"refits.partial",std::ios::binary);
    audit<<"a,b,hits,observed_hits,rms,normal_rms,span,cos,sin,tx,ty,kept_a,kept_b,band,seam_faces,verdict\n";
    struct Alternative {double score=0;int id=-1;};
    vector<Alternative> best(all.size()),second(all.size());
    for(auto &e:edges){
        auto consider=[&](int i,int j){
            if(best[i].id<0)best[i]={e.score,j};
            else if(best[i].id!=j && second[i].id<0)second[i]={e.score,j};
        };
        consider(e.a,e.b);consider(e.b,e.a);
    }
    vector<uint8_t> claimed(all.size());
    std::unordered_set<u64> seen;
    size_t n=0,attempts=0,merged=0;
    auto record=[&](const Edge &e,const Join &q){
        auto t=e.f.b_to_a;
        audit<<all[e.a].patch.id<<','<<all[e.b].patch.id<<','<<e.hits<<','<<e.observed<<','<<std::setprecision(15)
             <<e.f.rms<<','<<e.f.normal<<','<<e.f.span<<','<<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty
             <<','<<q.akeep<<','<<q.bkeep<<','<<q.band<<','<<q.mixed<<','<<q.reason<<'\n';
    };
    // One matching per sweep. The score order, batch size and tie breaks are fixed;
    // concurrent completions never decide ownership. Rejected pairs remain separate.
    while(n<edges.size()){
        vector<Edge> todo;
        std::unordered_set<int> busy;
        for(;n<edges.size() && todo.size()<128;n++){
            auto &e=edges[n];
            int a=e.a,b=e.b;
            u64 key=(u64(std::min(a,b))<<32)|u32(std::max(a,b));
            if(!seen.insert(key).second)continue;
            Join q;
            int donor=all[a].patch.area<all[b].patch.area?a:b;
            if(claimed[a]||claimed[b])q.reason="already_merged";
            else if(best[donor].id!=(donor==a?b:a) || second[donor].score>.85*best[donor].score)q.reason="ambiguous";
            else if(busy.count(a)||busy.count(b)){seen.erase(key);break;}
            else{busy.insert(a);busy.insert(b);todo.push_back(e);continue;}
            record(e,q);
        }
        vector<Join> batch(todo.size());
        parallel(threads,todo.size(),[&](size_t k){batch[k]=trial(input,all,todo[k]);});
        for(size_t k=0;k<todo.size();k++){
            auto &q=batch[k];auto &e=todo[k];record(e,q);attempts++;
            if(q.reason!="merged")continue;
            claimed[e.a]=claimed[e.b]=1;
            int pair[2]={e.a,e.b};
            write(output,pair,2);write(output,&q.fused.patch,1);
            write(output,q.fused.points.data(),q.fused.points.size());
            ++merged;
        }
        if(attempts/1000!=(attempts-todo.size())/1000 || n==edges.size())
            std::cout<<"edges "<<n<<"/"<<edges.size()<<" tried "<<attempts<<" merged "<<merged<<" at "<<seconds()<<" s"<<std::endl;
    }
    audit.close();output.close();check(audit.good()&&output.good(),"write refit outputs");
    fs::rename(dir/"refits.partial",dir/"refits.bin");
}
} // namespace gc
