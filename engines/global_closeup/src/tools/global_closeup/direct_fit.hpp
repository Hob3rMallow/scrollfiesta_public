#pragma once
#include "pivots.hpp"
#include "rescan.hpp"
#include "rim_seeds.hpp"

namespace gc {
// Only use vacant diagonals to generate seeds. This is an additional
// search of the same rim, with the original observations, CT profiles,
// receiver, orientation, scale and overlap checks left in the decision.
struct DirectRim {
    int donor,anchor;
    vector<Candidate> rim;
    vector<Proposal> choices;
    size_t free_edges=0,tries=0,feasible=0,tested=0;
    struct Seed {int id;Witness w;JointBand band;Pose hinge;};
    void probe(const ReceivingSurfaces &index,const vector<uint8_t> &pinned,size_t keep,bool partial){
        const int a=std::min(anchor,donor),b=std::max(anchor,donor);
        ReceiverRim receiver(index,a,b,anchor);
        auto ctx=index.ctx;ctx.receiver=&receiver;
        vector<Seed> pool;
        bool far=false;
        for(auto &item:rim){
            int i=item.index;
            auto &m=ctx.matches.at(i);
            auto &evidence=ctx.evidence[i];
            if(!evidence.clear()||!usable_alignment(m,evidence)||m.gap>32.f)continue;
            if(m.gap>16.f&&(m.cosine<.96f||m.facing<.5f||m.deviation>1.25f))continue;
            if(m.gap>24.f&&(m.cosine<.97f||m.facing<.65f||m.deviation>1.f))continue;
            far|=m.gap>24.f;
            auto l=ctx.coast.boundary[m.first],r=ctx.coast.boundary[m.second];
            auto e=donor==a?l:r;
            if(pinned[e.u]||pinned[e.v])continue;
            auto w=ctx.observation(i);
            if(w.c==0&&w.s==0)continue;
            bool have=false;
            for(bool flip:{false,true}){
                Seed s{i,w,{},{}};
                if(!s.band.prepare(ctx,i,flip)||!hinge_pose(ctx,i,flip,s.hinge))continue;
                auto clear=[&](Face f){
                    auto t=face_geometry(ctx.sheet,f);
                    return std::min({dot(t.n,ctx.sheet.n[f.a]),dot(t.n,ctx.sheet.n[f.b]),
                                     dot(t.n,ctx.sheet.n[f.c])})>=.91f&&
                           !ctx.solid.collides(t)&&!index.installed.collides(f);
                };
                Face f=flip?Face{l.v,l.u,r.u}:Face{l.v,l.u,r.v};
                Face g=flip?Face{l.u,r.v,r.u}:Face{l.v,r.v,r.u};
                if(!clear(f)||!clear(g)||duplicate(face_geometry(ctx.sheet,f),face_geometry(ctx.sheet,g)))continue;
                pool.push_back(s);have=true;
            }
            free_edges+=have;
        }
        if(free_edges<2)return;
        // Neighboring hinges are often the only geometrically compatible
        // ones. Retain short baselines even on long folded boundaries.
        struct Pair {size_t x,y;double distance;};
        vector<Pair> pair;
        for(size_t i=0;i<pool.size();i++){
            auto &x=pool[i];
            auto &p=ctx.matches[x.id];
            for(size_t j=i+1;j<pool.size();j++){
                auto &y=pool[j];auto &q=ctx.matches[y.id];
                if(p.first==q.first||p.second==q.second)continue;
                double d=std::sqrt(norm2(y.w.b-x.w.b));
                if(std::abs(std::sqrt(norm2(y.w.a-x.w.a))-d)>4.)continue;
                if(dot(UV{x.w.c,x.w.s},UV{y.w.c,y.w.s})<.75)continue;
                pair.push_back({i,j,std::abs(d-10.)});
            }
        }
        auto less=[](const Pair &x,const Pair &y){
            return std::tie(x.distance,x.x,x.y)<std::tie(y.distance,y.x,y.y);
        };
        if(pair.size()>384){
            std::partial_sort(pair.begin(),pair.begin()+384,pair.end(),less);
            pair.resize(384);
        }
        vector<Pose> frames;
        for(auto &z:pair){
            auto &x=pool[z.x],&y=pool[z.y];
            auto u=x.w.b,v=y.w.b,h=x.hinge.apply(u),k=y.hinge.apply(v);
            auto src=v-u,dst=k-h;
            if(std::abs(std::sqrt(norm2(src))-std::sqrt(norm2(dst)))>5.)continue;
            double c=dot(src,dst)+8*(x.hinge.c+y.hinge.c);
            double s=det(src,dst)+8*(x.hinge.s+y.hinge.s);
            double den=std::hypot(c,s);
            if(den<1.e-7)continue;
            double delta=std::min(.14,2.4/std::sqrt(1.+norm2(src)));
            // Explore the feasible translations at each angle, including
            // the outer edges of the two scale bands. A least-squares
            // pose alone can put a donor just inside an occupied contour.
            for(double fraction:{0.,.125,-.125,.25,-.25,.5,-.5,.75,-.75,1.,-1.,.0625,-.0625}){
                double phi=fraction*delta,A=std::cos(phi)/den,B=std::sin(phi)/den;
                Pose r{A*c-B*s,B*c+A*s,0,0};
                auto d=(h+k)*.5-r.apply((u+v)*.5);
                for(auto bias:{UV{},UV{.65,0},UV{-.65,0},UV{0,.65},UV{0,-.65}}){
                    Pose t{r.c,r.s,d.x+bias.x,d.y+bias.y};
                    ++tries;
                    if(!fit_bands(x.band,y.band,t)||cost(x.w,t)>4.||cost(y.w,t)>4.)continue;
                    ++feasible;
                    frames.push_back(t);
                }
            }
        }
        if(frames.empty())return;
        // Bound expensive full-rim checks independently of vertex order.
        // Sampling limits the extra search only, never the ordinary fit.
        vector<Pose> trials;
        constexpr size_t cap=512;
        for(size_t i=0;i<std::min(cap,frames.size());i++)
            trials.push_back(frames[i*frames.size()/std::min(cap,frames.size())]);
        tested=trials.size();
        vector<Proposal> possible;
        for(int kind=0;kind<2+int(far);kind++){
            ctx.search(rim,0,rim.size(),true,kind!=0,kind==2,nullptr,&trials,&possible);
        }
        RimSearch fit{ctx,rim,0,rim.size(),a,b,nullptr};
        if(!possible.empty())fit.choose_fronts(possible,{}, {}, {},choices,keep);
        if(!partial||std::min(ctx.piece(a).pixels,ctx.piece(b).pixels)<=5000)return;
        // A whole island may be too large for the measured span, but its
        // connected cut can have enough support. Keep these poses separate
        // so that they cannot evict any of the rigid control candidates.
        possible.clear();
        ctx.portion_only=true;
        ctx.search(rim,0,rim.size(),true,true,false,nullptr,&trials,&possible);
        if(possible.empty())return;
        vector<Proposal> limited;
        fit.choose_fronts(possible,{}, {}, {},limited,keep);
        for(auto &p:limited){
            check(p.rms<=.95&&p.span>=6.,"invalid size-conditional directed pose");
            p.portion=true;
            choices.push_back(std::move(p));
        }
    }
};

// The target list controls only the work queue. Derive edge IDs from
// the parent, recheck the schedule and recompute actual vacant diagonals.
// Output goes through the ordinary opening and serial installer checks.
inline void direct_pivots(const fs::path &base,const fs::path &trial,const fs::path &dest,int threads,
                          const fs::path &table,const fs::path &extra={},bool groups=false,int keep=5,bool deform=false,bool partial=false){
    check(!partial||(!groups&&!deform&&extra.empty()),"size-conditional direct search needs an exact parent");
    check(keep>=1&&keep<=512,"invalid rim placement count");
    check(threads>0&&threads<=64&&fs::exists(trial/"validation"/"audit.json")&&
          !fs::exists(dest/"pivots.bin")&&!fs::exists(dest/"pivots.csv")&&!fs::exists(dest/"direct.csv"),
          "need an audited parent and fresh destination");
    auto dir=trial.parent_path();
    Coast c;c.read_files(dir);
    auto map=load<StitchMap>(trial/"map.bin");
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,c);
    auto profiles=load<Profile>(dir/"profiles.bin");
    append_contacts(extra,c,matches,profiles);
    check(map.size()==c.parts.size()&&matches.size()==profiles.size(),"wrong parent geometry");
    vector<uint8_t> good(map.size()),used(c.boundary.size());
    std::ifstream components(trial/"result"/"components.csv");
    string line;
    check(bool(std::getline(components,line)),"missing receiving surface table");
    while(std::getline(components,line)){
        std::replace(line.begin(),line.end(),',',' ');std::istringstream fields(line);
        int id,frame,yes;u64 before,after,joints,mixed;
        check(bool(fields>>id>>frame>>before>>after>>joints>>mixed>>yes),"invalid receiver data");
        good.at(id)=uint8_t(yes);
    }
    vector<DirectRim> tasks;
    std::unordered_map<u64,vector<size_t>> keys;
    auto indexed=good;
    if(groups)std::fill(indexed.begin(),indexed.end(),uint8_t(0));
    std::ifstream list(table);
    check(bool(std::getline(list,line))&&line=="rank,donor,anchor,independent_bound,donor_pixels","bad target header");
    while(std::getline(list,line)){
        std::replace(line.begin(),line.end(),',',' ');std::istringstream fields(line);
        int rank,d,a,bound;u64 pixels;
        check(bool(fields>>rank>>d>>a>>bound>>pixels)&&bound>=2&&pixels&&
              !good.at(map.at(d).component)&&bool(good.at(map.at(a).component))!=groups&&
              map[d].component!=map[a].component&&std::max(map[d].depth,map[a].depth)<6,
              "incorrect or expired rim target");
        auto &same=keys[edge_key(a,d)];
        check(std::none_of(same.begin(),same.end(),[&](size_t i){return tasks[i].anchor==a;}),
              "repeated directed target");
        same.push_back(tasks.size());
        indexed[map[a].component]=1;
        tasks.push_back({d,a,{},{}});
    }
    check(list.eof()&&components.eof()&&!tasks.empty(),"incomplete direct targets");
    OutputMesh sheet;sheet.load_files(base,dir);
    vector<uint8_t> pinned(sheet.m.nv);
    for(auto &x:load<Applied>(trial/"joints.bin")){
        auto &m=matches.at(x.joint.match);
        used.at(m.first)=used.at(m.second)=1;
        for(auto f:{x.joint.first,x.joint.second})for(int v:{f.a,f.b,f.c})pinned.at(v)=1;
    }
    for(int i=0;i<int(matches.size());i++){
        auto &m=matches[i];
        if(used[m.first]||used[m.second]||m.cosine<.88f)continue;
        int a=c.boundary[m.first].component,b=c.boundary[m.second].component;
        auto key=keys.find(edge_key(a,b));
        if(key!=keys.end())for(auto j:key->second)tasks[j].rim.push_back({a,b,i});
    }
    auto trees=plane::build(sheet,c,threads);
    Existing world(sheet);
    BridgeContext ctx{sheet,c,trees,world,matches,profiles,true};
    ReceivingSurfaces surfaces(ctx,map,indexed,trial);
    std::cout<<"fitting "<<tasks.size()<<" direct rims at "<<seconds()<<" s"<<std::endl;
    if(deform){
        check(!fs::exists(dest/"rim_candidates.bin")&&!fs::exists(dest/"rim_counts.csv")&&
              !fs::exists(dest/"rim_fits.csv")&&!fs::exists(dest/"rim_moves.csv"),"use a fresh rim trial folder");
        RimIndex index(surfaces,pinned);
        for(auto &t:tasks)for(auto &m:t.rim)index.add(m.index);
        index.finish();
        vector<vector<RimFit>> result(tasks.size());
        parallel(threads,tasks.size(),[&](size_t i){
            auto &t=tasks[i];
            RimSeeds(index,t.anchor,t.donor).search(t.rim,pinned,result[i],t.tries,t.feasible,t.tested);
        });
        std::ofstream counts(dest/"rim_counts.csv"),fits(dest/"rim_fits.csv"),moves(dest/"rim_moves.csv");
        std::ofstream data(dest/"rim_candidates.partial",std::ios::binary);
        counts<<"donor,anchor,poses,candidates,repaired_trials,successes\n";
        fits<<"index,donor,anchor,links,portion,span,rms,affected,left_vertices,right_vertices,peak,worst\n"
            <<std::setprecision(17);
        moves<<"index,vertex,island,dx,dy\n"<<std::setprecision(17);
        size_t serial=0;
        for(size_t i=0;i<tasks.size();i++){
            auto &t=tasks[i];
            counts<<t.donor<<','<<t.anchor<<','<<t.tries<<','<<t.feasible<<','<<t.tested<<','<<result[i].size()<<'\n';
            for(auto &r:result[i]){
                auto &p=r.joint;
                check(p.links.size()>=2&&p.span>=6.&&r.worst<=.1&&p.witnesses>=p.confirmed&&p.confirmed>=2,
                      "invalid two-sided proposal");
                LinkRecord record{p.a,p.b,p.relative,p.portion?-p.witnesses:p.witnesses,p.confirmed,
                                  p.span,p.confidence,p.rms,p.links.size()};
                write(data,&record,1);write(data,p.links.data(),p.links.size());
                fits<<serial<<','<<t.donor<<','<<t.anchor<<','<<p.links.size()<<','<<p.portion<<','<<p.span<<','
                    <<p.rms<<','<<r.affected<<','<<r.left<<','<<r.right<<','<<r.peak<<','<<r.worst<<'\n';
                for(auto &s:r.shifts)moves<<serial<<','<<s.vertex<<','<<s.island<<','<<s.delta.x<<','<<s.delta.y<<'\n';
                serial++;
            }
        }
        counts.close();fits.close();moves.close();data.close();
        check(counts.good()&&fits.good()&&moves.good()&&data.good(),"incomplete two-sided trials");
        fs::rename(dest/"rim_candidates.partial",dest/"rim_candidates.bin");
        std::cout<<"measured "<<serial<<" local seam fits at "<<seconds()<<" s"<<std::endl;
        return;
    }
    parallel(threads,tasks.size(),[&](size_t i){tasks[i].probe(surfaces,pinned,size_t(keep),partial);});
    std::ofstream report(dest/"direct.csv"),log(dest/"pivots.csv"),out(dest/"pivots.partial",std::ios::binary);
    report<<"donor,anchor,edges,vacant,projections,feasible,checked,fits\n";
    log<<"a,b,prior,poses,links,span,rms,whole,verdict,alternate\n"<<std::setprecision(10);
    size_t total=0,joined=0;
    for(auto &t:tasks){
        report<<t.donor<<','<<t.anchor<<','<<t.rim.size()<<','<<t.free_edges<<','<<t.tries<<','
              <<t.feasible<<','<<t.tested<<','<<t.choices.size()<<'\n';
        joined+=!t.choices.empty();
        for(auto &p:t.choices){
            check(p.links.size()>=2&&p.confirmed>=2&&p.span>=6.&&p.witnesses>=p.confirmed&&
                  edge_key(p.a,p.b)==edge_key(t.donor,t.anchor)&&ReceiverRim(surfaces,p.a,p.b,t.anchor).usable(p,used),
                  "unconfirmed direct fit");
            LinkRecord r{p.a,p.b,p.relative,p.portion?-p.witnesses:p.witnesses,p.confirmed,p.span,p.confidence,p.rms,p.links.size()};
            write(out,&r,1);write(out,p.links.data(),p.links.size());
            log<<p.a<<','<<p.b<<",0,"<<t.tested<<','<<p.links.size()<<','<<p.span<<','<<p.rms<<(p.portion?",0,direct_portion,11\n":groups?",0,group,10\n":",0,direct,9\n");
            ++total;
        }
    }
    report.close();log.close();out.close();
    check(report.good()&&log.good()&&out.good(),"incomplete fit report");
    fs::rename(dest/"pivots.partial",dest/"pivots.bin");
    std::cout<<total<<" direct alternatives across "<<joined<<" pairs at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
