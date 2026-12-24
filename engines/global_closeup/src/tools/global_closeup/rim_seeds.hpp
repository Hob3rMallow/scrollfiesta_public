#pragma once
#include "rim_fit.hpp"

namespace gc {
// A seed describes geometry in the original scan. Neither the predicted
// distortion nor the ranking below can authorize its installation.
struct RimSeeds final : TrialLinks {
    struct Seed {Witness w;Joint link;Pose t;};
    const RimIndex &index;
    const BridgeContext &c;
    int anchor,donor;
    vector<Seed> seeds;
    std::unordered_map<int,vector<size_t>> by_id;
    explicit RimSeeds(const RimIndex &i,int a,int d):index(i),c(i.scene.ctx),anchor(a),donor(d){}
    void collect(const vector<Candidate> &rim,const vector<uint8_t> &pinned){
        for(auto &item:rim){
            int k=item.index;
            auto &m=c.matches[k];
            if(m.gap>16.f||!c.evidence[k].clear()||!usable_alignment(m,c.evidence[k]))continue;
            auto a=c.coast.boundary[m.first],b=c.coast.boundary[m.second],d=a.component==donor?a:b;
            if(a.u==b.u||a.u==b.v||a.v==b.u||a.v==b.v||pinned[d.u]||pinned[d.v])continue;
            auto w=c.observation(k);
            if(w.c==0&&w.s==0)continue;
            for(bool flip:{false,true}){
                Pose pose;
                if(!hinge_pose(c,k,flip,pose))continue;
                Face f=flip?Face{a.v,a.u,b.u}:Face{a.v,a.u,b.v};
                Face g=flip?Face{a.u,b.v,b.u}:Face{a.v,b.v,b.u};
                auto good=[&](Face face){
                    auto t=face_geometry(c.sheet,face);
                    return std::min({dot(t.n,c.sheet.n[face.a]),dot(t.n,c.sheet.n[face.b]),dot(t.n,c.sheet.n[face.c])})>=.91f&&
                           !c.solid.collides(t)&&!index.scene.installed.collides(face);
                };
                if(!good(f)||!good(g)||duplicate(face_geometry(c.sheet,f),face_geometry(c.sheet,g)))continue;
                by_id[k].push_back(seeds.size());
                seeds.push_back({w,{k,f,g,0,0.},pose});
            }
        }
    }
    bool propose(int k,Pose t,Joint &out)const override{
        auto it=by_id.find(k);
        if(it==by_id.end())return false;
        auto &m=c.matches[k];
        auto a=c.coast.boundary[m.first],b=c.coast.boundary[m.second];
        auto &scene=index.scene;
        auto &target=scene.map[anchor];
        auto collision=[&](plane::Polygon q){
            q=q.moved(a.component==anchor?target.local:compose(target.local,inverse(t)));
            return scene.bins.at(target.component).blocked(q.box(),[&](int i){
                if(i<0)return scene.seams[target.component][-1-i].intersects(q);
                return c.trees[i].collides(q.moved(inverse(scene.map[i].local)));
            });
        };
        double best=.45;
        for(size_t i:it->second){
            auto &j=seeds[i].link;
            auto x=c.triangle(j.first,a,b,t),y=c.triangle(j.second,a,b,t);
            double d=std::max(c.distortion(face_geometry(c.sheet,j.first),x),c.distortion(face_geometry(c.sheet,j.second),y));
            if(!(d<best)||x.intersects(y)||collision(x)||collision(y))continue;
            if(c.trees[donor].collides(donor==a.component?x:x.moved(inverse(t)))||
               c.trees[donor].collides(donor==a.component?y:y.moved(inverse(t))))continue;
            out=j;best=d;
            out.quality=1./(1.+4*d+.035*m.gap+.3*m.deviation+.2*c.evidence[k].worst);
        }
        return out.match>=0;
    }
    vector<Pose> positions()const{
        vector<Pose> pool;
        if(by_id.size()<2)return pool;
        for(size_t i=0;i<seeds.size();i++){
            auto &x=seeds[i];
            for(size_t j=i+1;j<seeds.size();j++){
                auto &y=seeds[j];
                auto &p=c.matches[x.link.match],&q=c.matches[y.link.match];
                if(p.first==q.first||p.second==q.second)continue;
                auto u=x.w.b,v=y.w.b,h=x.t.apply(u),k=y.t.apply(v);
                auto src=v-u,dst=k-h;
                if(std::abs(std::sqrt(norm2(src))-std::sqrt(norm2(dst)))>2.5||
                   x.t.c*y.t.c+x.t.s*y.t.s<.85)continue;
                double A=dot(src,dst)+8*(x.t.c+y.t.c),B=det(src,dst)+8*(x.t.s+y.t.s);
                double den=std::hypot(A,B);
                if(den<1.e-5)continue;
                double width=std::min(.095,1.2/std::sqrt(1+norm2(src)));
                for(double delta:{0.,-.33,.33,-.8,.8}){
                    double a=std::cos(delta*width)/den,b=std::sin(delta*width)/den;
                    Pose t{a*A-b*B,b*A+a*B,0,0};
                    auto shift=(h+k)*.5-t.apply((u+v)*.5);
                    t.tx=shift.x;t.ty=shift.y;
                    if(cost(x.w,t)<=4.&&cost(y.w,t)<=4.)pool.push_back(t);
                }
            }
        }
        if(pool.size()<=128)return pool;
        vector<Pose> q;
        for(size_t i=0;i<128;i++)q.push_back(pool[i*pool.size()/128]);
        return q;
    }
    void search(const vector<Candidate> &rim,const vector<uint8_t> &pins,vector<RimFit> &out,
                size_t &trials,size_t &viable,size_t &fitted){
        collect(rim,pins);
        auto options=positions();
        trials=options.size();
        if(options.empty())return;
        auto lab=c;lab.prefilter=this;
        vector<Proposal> possible;
        lab.search(rim,0,rim.size(),true,true,false,nullptr,&options,&possible);
        size_t front=possible.size();
        lab.portion_only=true;
        lab.search(rim,0,rim.size(),true,true,false,nullptr,&options,&possible);
        for(size_t i=front;i<possible.size();++i)possible[i].portion=true;
        viable=possible.size();
        if(possible.empty())return;
        vector<Proposal> best;
        RimSearch order{c,rim,0,rim.size(),rim.front().first,rim.front().second,nullptr};
        order.choose_fronts(possible,{}, {}, {},best,12);
        for(auto &p:best){
            // Rigidly valid seams do not exercise the new solver.
            bool repair=false;
            for(auto &link:p.links){
                auto m=c.matches[link.match];
                auto a=c.coast.boundary[m.first],b=c.coast.boundary[m.second];
                for(auto f:{link.first,link.second}){
                    auto q=c.triangle(f,a,b,p.relative);
                    if(c.distortion(face_geometry(c.sheet,f),q)>.1)repair=true;
                }
            }
            if(!repair)continue;
            fitted++;
            RimFit fit;
            if(!RimPatch(index,p).solve(fit,.65))continue;
            fit.joint=std::move(p);
            out.push_back(std::move(fit));
            if(out.size()==5)break;
        }
    }
};
} // namespace gc
