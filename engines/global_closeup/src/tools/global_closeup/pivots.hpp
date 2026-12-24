#pragma once
#include "stitch.hpp"
#include "joint_fit.hpp"
#include "pairing.hpp"
#include "receiver.hpp"

namespace gc {
// Unfold the two measured triangles at a rim. For each shared edge the
// positive side in UV fixes the choice of side in the unfolded triangle.
// Project the free edge back to the rigid length of its source island.
// This is a pose estimate only. It cannot grant a joint or change evidence.
inline bool hinge_pose(const BridgeContext &ctx,int index,bool flip,Pose &to){
    auto m=ctx.matches[index];
    auto a=ctx.coast.boundary[m.first],b=ctx.coast.boundary[m.second];
    auto ax=ctx.xy(a.u,a.component),ay=ctx.xy(a.v,a.component);
    auto bx=ctx.xy(b.u,b.component),by=ctx.xy(b.v,b.component);
    auto third=[&](int x,int y,int z,UV px,UV py,UV &result){
        auto edge=ctx.sheet.point(y)-ctx.sheet.point(x);
        auto d=ctx.sheet.point(z)-ctx.sheet.point(x);
        auto dir=py-px;
        double length=std::sqrt(norm2(dir));
        if(length<1.e-6||norm2(edge)<1.e-8)return false;
        auto u=unit(edge);
        double along=dot(u,d),across=len(cross(u,d));
        if(across<1.e-4)return false;
        result=px+dir*(along/length)+UV{-dir.y,dir.x}*(across/length);
        return true;
    };
    UV l,r;
    if(flip){
        if(!third(a.v,a.u,b.u,ay,ax,l)||!third(b.u,a.u,b.v,l,ax,r))return false;
    }else{
        if(!third(a.v,a.u,b.v,ay,ax,r)||!third(a.v,b.v,b.u,ay,r,l))return false;
    }
    UV original=by-bx,unfolded=r-l;
    double size=std::sqrt(norm2(original)*norm2(unfolded));
    if(size<1.e-6)return false;
    to={dot(original,unfolded)/size,det(original,unfolded)/size,0,0};
    auto delta=(l+r)*.5-to.apply((bx+by)*.5);
    to.tx=delta.x;to.ty=delta.y;
    return true;
}

struct RimSearch {
    const BridgeContext &ctx;
    const vector<Candidate> &order;
    size_t lo,hi;
    int a,b;
    const Proposal *prior;
    // Fit a shared translation to the four triangles of two disjoint
    // measured links. Use only orientations derived from these hinges,
    // then send every surviving pose through the original full-rim test.
    Proposal fit_joints(const vector<uint8_t> &used,int &attempts)const{
        struct Seed {int index; Witness w; JointBand bands; Pose unfolded;};
        vector<int> ids;
        bool far=false;
        for(size_t j=lo;j<hi;j++){
            int id=order[j].index;
            auto &m=ctx.matches[id];
            if(!ctx.evidence[id].clear()||!usable_alignment(m,ctx.evidence[id]))continue;
            far|=m.gap>24;
            if(!used[m.first]&&!used[m.second])ids.push_back(id);
        }
        if(ids.size()<2)return {};
        vector<Seed> seeds;
        size_t step=(ids.size()+15)/16;
        for(size_t j=0;j<ids.size();j+=step){
            int id=ids[j];
            auto w=ctx.observation(id);
            if(w.c==0&&w.s==0)continue;
            for(bool flip:{false,true}){
                Seed s{id,w,{},{}};
                if(s.bands.prepare(ctx,id,flip)&&hinge_pose(ctx,id,flip,s.unfolded))
                    seeds.push_back(s);
            }
        }
        vector<Pose> frames;
        for(auto &x:seeds)for(auto &y:seeds){
            if(x.index>=y.index)continue;
            auto &p=ctx.matches[x.index],&q=ctx.matches[y.index];
            if(p.first==q.first||p.second==q.second)continue;
            auto u=x.w.b,v=y.w.b,h=x.unfolded.apply(u),k=y.unfolded.apply(v);
            auto src=v-u,dst=k-h;
            if(std::abs(std::sqrt(norm2(src))-std::sqrt(norm2(dst)))>5.)continue;
            double c=dot(src,dst)+8*(x.unfolded.c+y.unfolded.c);
            double s=det(src,dst)+8*(x.unfolded.s+y.unfolded.s);
            double den=std::hypot(c,s);
            if(den<1.e-7)continue;
            double delta=std::min(.05,.8/std::sqrt(norm2(src)+1.));
            for(double turn:{0.,delta,-delta,.35*delta,-.35*delta}){
                double a0=std::cos(turn)/den,b0=std::sin(turn)/den;
                Pose t{a0*c-b0*s,b0*c+a0*s,0,0};
                UV shift=(h+k)*.5-t.apply((u+v)*.5);
                t.tx=shift.x;t.ty=shift.y;
                ++attempts;
                if(!fit_bands(x.bands,y.bands,t)||cost(x.w,t)>4.||cost(y.w,t)>4.)continue;
                frames.push_back(t);
                break;
            }
        }
        Proposal best;
        for(int kind=0;kind<2+int(far)&&!frames.empty();kind++){
            auto result=ctx.search(order,lo,hi,true,kind!=0,kind==2,nullptr,&frames);
            if(result.links.size()>=2&&result.confirmed>=2&&result.confidence>best.confidence)
                best=std::move(result);
        }
        return best;
    }
    // Fit to two separated parts of the rim. Use the ends of the rigid
    // hinge fits as observations in a common least-squares fit. Averaging
    // pose translations directly would rotate about the chart origin.
    void paired_fits(const vector<int> &clear,vector<Pose> &options)const{
        struct Hinge {int id;UV centre;Pose pose;};
        vector<Hinge> sample;
        size_t step=std::max<size_t>(1,(clear.size()+7)/8);
        for(size_t k=0;k<clear.size();k+=step){
            int id=clear[k];
            auto w=ctx.observation(id);
            if(w.c==0&&w.s==0)continue;
            Pose best;
            double err=4.;
            for(bool flip:{false,true}){
                Pose t;
                if(hinge_pose(ctx,id,flip,t)&&cost(w,t)<err){
                    err=cost(w,t);best=t;
                }
            }
            if(err<4.)sample.push_back({id,w.b,best});
        }
        for(auto &x:sample)for(auto &y:sample){
            if(x.id>=y.id)continue;
            auto &i=ctx.matches[x.id],&j=ctx.matches[y.id];
            if(i.first==j.first||i.second==j.second)continue;
            auto u=x.centre,v=y.centre,p=x.pose.apply(u),q=y.pose.apply(v);
            auto src=v-u,dst=q-p;
            if(norm2(src)<4.||std::abs(std::sqrt(norm2(src))-std::sqrt(norm2(dst)))>3.)continue;
            // Keep the tangent information for short baselines.
            double c=dot(src,dst)+8*(x.pose.c+y.pose.c);
            double s=det(src,dst)+8*(x.pose.s+y.pose.s);
            double size=std::hypot(c,s);
            if(size<1.e-7)continue;
            Pose fit{c/size,s/size,0,0};
            auto left=p-fit.apply(u),right=q-fit.apply(v);
            for(double f:{.5,.2,.8}){
                auto t=left*f+right*(1.-f);
                fit.tx=t.x;fit.ty=t.y;
                if(cost(ctx.observation(x.id),fit)<=4.&&cost(ctx.observation(y.id),fit)<=4.)
                    options.push_back(fit);
            }
        }
    }
    // A confidence maximum can hide an independently supported patch
    // farther along the rim. Cover new contacts first, then choose poses
    // which displace the smaller patch farthest from all previous fits.
    // Keep the full checked link set of each individual transform.
    void choose_fronts(vector<Proposal> &pool,const Proposal &primary,const vector<Proposal> &turns,
                       const vector<Proposal> &wider,vector<Proposal> &out,size_t limit=5)const{
        bool reverse=ctx.piece(a).pixels<ctx.piece(b).pixels;
        auto box=ctx.trees[reverse?a:b].box();
        auto distance=[&](Pose p,Pose q){
            if(reverse){p=inverse(p);q=inverse(q);}
            double d=0;
            for(double x:{box.x0,box.x1})for(double y:{box.y0,box.y1})
                d=std::max(d,norm2(p.apply({x,y})-q.apply({x,y})));
            return d;
        };
        vector<double> gap(pool.size(),4096.);
        std::unordered_set<int> seen;
        auto include=[&](const Proposal &p){
            if(p.links.empty())return;
            for(auto &e:p.links)seen.insert(e.match);
            for(size_t i=0;i<pool.size();++i)
                gap[i]=std::min(gap[i],distance(pool[i].relative,p.relative));
        };
        if(prior)include(*prior);
        include(primary);
        for(auto &p:turns)include(p);
        for(auto &p:wider)include(p);
        while(out.size()<limit){
            size_t best=pool.size();
            double high=0;
            for(size_t i=0;i<pool.size();i++){
                auto &p=pool[i];
                if(gap[i]<1.e-12||p.links.empty())continue;
                size_t fresh=0;
                for(auto &e:p.links)fresh+=!seen.count(e.match);
                if(!fresh&&gap[i]<.25)continue;
                double score=(1.+std::min(4.,std::sqrt(gap[i]))+8.*std::min<size_t>(4,fresh))
                             *std::sqrt(p.confidence);
                if(score>high){high=score;best=i;}
            }
            if(best==pool.size())break;
            include(pool[best]);
            out.push_back(std::move(pool[best]));
        }
    }
    // Pivot around the centre of the observed correspondences. Rotation
    // has a larger effect on a distant overlap than on the contact itself.
    // Try both senses and keep the same residual and metric limits.
    Proposal probe(int &attempts,bool &whole,vector<Proposal> *turns=nullptr,vector<Proposal> *wider=nullptr,
                   vector<Proposal> *pool=nullptr)const{
        vector<int> clear;
        bool far=false;
        for(size_t k=lo;k<hi;k++){
            int id=order[k].index;
            auto &m=ctx.matches[id];
            if(!ctx.evidence[id].clear()||!usable_alignment(m,ctx.evidence[id]))continue;
            clear.push_back(id);far|=m.gap>24;
        }
        if(clear.size()<2)return {};
        vector<Pose> options;
        auto add=[&](Pose p){
            if(!std::isfinite(p.tx)||!std::isfinite(p.ty)||!(std::abs(p.c*p.c+p.s*p.s-1)<1.e-7))return;
            options.push_back(p);
        };
        auto spin=[&](Pose t,UV pivot,double angle){
            double c=std::cos(angle),s=std::sin(angle);
            Pose p{c*t.c-s*t.s,c*t.s+s*t.c,0,0};
            auto delta=t.apply(pivot)-p.apply(pivot);
            p.tx=delta.x;p.ty=delta.y;
            add(p);
        };
        if(prior&&!prior->links.empty()){
            UV centre{},along{};double shortest=1.e10;
            for(auto &link:prior->links){
                centre=centre+ctx.observation(link.match).b;
                auto &m=ctx.matches[link.match];
                auto &e=ctx.coast.boundary[m.first];
                along=along+(ctx.xy(e.v,a)-ctx.xy(e.u,a));
                shortest=std::min(shortest,double(m.gap));
            }
            centre=centre*(1./prior->links.size());
            for(double turn:{.003,.007,.014,.025,.042,.066,.095,.14}){
                spin(prior->relative,centre,turn);
                spin(prior->relative,centre,-turn);
            }
            // The measured lip can have a small clearance deficit near
            // the pivot. Bound any extra translation by the shortest
            // measured gap, then check the metric at every actual link.
            if(norm2(along)>1.e-9){
                UV normal=UV{along.y,-along.x}*(1./std::sqrt(norm2(along)));
                double limit=std::min(.8,shortest*.08);
                for(double f:{.25,.55,1.}){
                    auto t=prior->relative;
                    t.tx+=f*limit*normal.x;t.ty+=f*limit*normal.y;add(t);
                    for(double turn:{.003,.008,.017,.035,.065,.11}){
                        spin(t,centre,turn);spin(t,centre,-turn);
                    }
                }
            }
        }
        // An isometric hinge estimate can keep a short compressed edge
        // that the midpoint fit would lose. Fit the two possible diagonals.
        size_t step=std::max<size_t>(1,(clear.size()+11)/12);
        for(size_t k=0;k<clear.size();k+=step){
            auto w=ctx.observation(clear[k]);
            if(w.c==0&&w.s==0)continue;
            for(bool flip:{false,true}){
                Pose p;
                if(!hinge_pose(ctx,clear[k],flip,p)||cost(w,p)>4.)continue;
                add(p);
            }
            if(!prior)continue;
            // Recenter on a different part of a long contact to test
            // rotation about that part without shifting its midpoint.
            if(k% (step*3)==0){
                auto t=local_frame(w);
                for(double turn:{.012,.04,.08}){
                    spin(t,w.b,turn);spin(t,w.b,-turn);
                }
            }
        }
        auto key=[](const Pose &p){return std::tie(p.c,p.s,p.tx,p.ty);};
        std::sort(options.begin(),options.end(),[&](auto &x,auto &y){return key(x)<key(y);});
        options.erase(std::unique(options.begin(),options.end(),[&](auto &x,auto &y){
            return key(x)==key(y);
        }),options.end());
        attempts=int(options.size());
        if(pool){
            vector<Pose> paired;
            paired_fits(clear,paired);
            attempts+=int(paired.size());
            // The old ranking and emitted poses stay identical. Test
            // the new fits separately, including the local consensus.
            for(int kind=0;kind<2+int(far)&&!paired.empty();kind++)
                ctx.search(order,lo,hi,true,kind!=0,kind==2,nullptr,&paired,pool);
        }
        if(options.empty())return {};
        vector<Pose> free;
        for(auto &t:options)if(!ctx.trees[a].intersects(ctx.trees[b],t))free.push_back(t);
        auto try_poses=[&](const vector<Pose> &poses,bool collect=true){
            Proposal best;
            if(poses.empty())return best;
            for(int kind=0;kind<2+int(far);kind++){
                auto p=ctx.search(order,lo,hi,true,kind!=0,kind==2,nullptr,&poses,collect?pool:nullptr);
                if(p.confidence>best.confidence)best=std::move(p);
                if(best.links.size()>=6)break;
            }
            return best;
        };
        auto best=try_poses(free);
        if(!best.links.empty()){whole=true;return best;}
        // Keep alternative measured cuts as well. Their usable area can
        // differ from the old fit even with the same number of witnesses.
        if(prior&&prior->links.size()>=2&&prior->span>=6){
            if(turns){
                // A strong seam fixes the vicinity of the joint, but a tiny
                // rotation can change which distant edges a cut will carry.
                // Keep one independently verified pose on each side of the
                // original. Never pool witnesses from different rotations.
                vector<Pose> left,right;
                for(auto &pose:options){
                    double sn=prior->relative.c*pose.s-prior->relative.s*pose.c;
                    double cs=prior->relative.c*pose.c+prior->relative.s*pose.s;
                    if(cs<=0||std::abs(sn)<.0025||std::abs(sn)>.15)continue;
                    (sn>0?left:right).push_back(pose);
                }
                for(const auto *side:{&left,&right}){
                    auto q=try_poses(*side);
                    if(q.links.size()<2)continue;
                    check(q.confirmed>=2,"insufficient angle witnesses");
                    turns->push_back(std::move(q));
                }
                if(wider){
                    // A high-confidence fit can be almost parallel to the
                    // first pose. Reserve two genuinely different rotations
                    // per side, still using the measured transforms above.
                    auto distinct=[&](Pose p,const vector<Proposal> &accepted){
                        for(auto &q:accepted)if(std::abs(p.c*q.relative.s-p.s*q.relative.c)<.018)return false;
                        return true;
                    };
                    for(auto *side:{&left,&right}){
                        for(bool far_side:{false,true}){
                            vector<Pose> choices;
                            for(auto &pose:*side){
                                double sn=std::abs(prior->relative.c*pose.s-prior->relative.s*pose.c);
                                if(sn<.024||(sn>=.06)!=far_side)continue;
                                if(distinct(pose,*turns)&&distinct(pose,*wider))choices.push_back(pose);
                            }
                            auto q=try_poses(choices,false);
                            if(q.links.size()<2)continue;
                            check(q.confirmed>=2,"insufficient wider angle witnesses");
                            wider->push_back(std::move(q));
                        }
                    }
                }
            }
            return {};
        }
        return try_poses(options);
    }
};

inline void pivots(const fs::path &base,const fs::path &trial,const fs::path &dest,int threads,
                   const fs::path &extra={},bool angles=false,bool spread=false,bool fronts=false,bool islands=false,bool trim_seams=false,
                   bool joint_fit=false,bool refit_whole=false,bool small_pieces=false,bool pair_edges=false,bool portions=false,bool receivers=false){
    check(!receivers||refit_whole,"receiver checks require whole refits");
    check(!portions||refit_whole,"measured portion support requires whole refits");
    check(!pair_edges||refit_whole,"edge matching requires whole-piece refitting");
    check(!small_pieces||refit_whole,"small pieces require complete refitting");
    check(!refit_whole||joint_fit,"whole refit requires measured joint fitting");
    check(!joint_fit||trim_seams,"joint fitting requires seam cuts");
    check(!trim_seams||islands,"seam cuts require measured island refits");
    check(!spread||angles,"wider turns require angle support");
    check(!fronts||spread,"rim positions require wider turns");

    check(!islands||fronts,"island refits require measured rim positions");
    auto dir=trial.parent_path();
    check(threads>0&&threads<=64&&!fs::exists(dest/"pivots.bin")&&
          fs::exists(trial/"validation"/"audit.json"),"need an audited mesh and fresh refit destination");
    auto map=load<StitchMap>(trial/"map.bin");
    Coast c;c.read_files(dir);
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,c);
    auto profiles=load<Profile>(dir/"profiles.bin");
    const int previous=int(matches.size());
    append_contacts(extra,c,matches,profiles);
    check(map.size()==c.parts.size()&&profiles.size()==matches.size(),"stale refit inputs");
    auto diagnostic=read_proposals(dir,"diagnostic.bin");
    std::unordered_map<u64,int> prior;
    for(int i=0;i<int(diagnostic.size());i++)prior[edge_key(diagnostic[i].a,diagnostic[i].b)]=i;
    auto complete=read_proposals(dir);
    std::unordered_map<u64,const Proposal*> whole;
    for(const auto &p:complete){
        auto &best=whole[edge_key(p.a,p.b)];
        if(!best||best->links.size()<p.links.size())best=&p;
    }
    vector<uint8_t> good(map.size()),used(c.boundary.size());
    std::ifstream table(trial/"result"/"components.csv");string line;
    check(bool(std::getline(table,line)),"no saved component report");
    while(std::getline(table,line)){
        std::replace(line.begin(),line.end(),',',' ');std::istringstream s(line);
        int id,frame,yes;u64 before,after,joints,mixed;
        check(bool(s>>id>>frame>>before>>after>>joints>>mixed>>yes),"invalid component data");
        good.at(id)=uint8_t(yes);
    }
    for(auto &x:load<Applied>(trial/"joints.bin")){
        auto m=matches.at(x.joint.match);
        used[m.first]=used[m.second]=1;
    }
    vector<Candidate> order;
    auto siblings=[&](int a,int b){
        return map[a].frame==map[b].frame||c.parts[a].section==c.parts[b].section;
    };
    for(int i=0;i<int(matches.size());i++){
        auto &m=matches[i];int a=c.boundary[m.first].component,b=c.boundary[m.second].component;
        if(m.cosine<.88f||map[a].component==map[b].component||std::max(map[a].depth,map[b].depth)>=6||
           (siblings(a,b)&&!islands)||(!small_pieces&&std::min(c.parts[a].pixels,c.parts[b].pixels)<256)||
           (good[map[a].component]&&good[map[b].component]))continue;
        bool retry=!extra.empty()||(islands&&siblings(a,b));
        if(!retry&&whole.count(edge_key(a,b))){
            if(!refit_whole)continue;
            retry=true;
        }
        if(retry&&(used[m.first]||used[m.second]))continue;
        order.push_back({a,b,i});
    }
    std::sort(order.begin(),order.end());
    OutputMesh sheet;sheet.load_files(base,dir);
    auto trees=plane::build(sheet,c,threads);
    Existing world(sheet);
    BridgeContext ctx{sheet,c,trees,world,matches,profiles,trim_seams};
    vector<RimSearch> jobs,skipped;
    for(size_t j=0;j<order.size();){
        size_t lo=j;int a=order[j].first,b=order[j].second;
        int open=0;
        while(j<order.size()&&order[j].first==a&&order[j].second==b){
            int k=order[j++].index;auto m=matches[k];
            if(profiles[k].clear()&&!used[m.first]&&!used[m.second])open++;
        }
        if(open<2)continue;
        if(order[j-1].index<previous&&!siblings(a,b)&&whole.count(edge_key(a,b))){
            if(refit_whole)skipped.push_back({ctx,order,lo,j,a,b,whole.at(edge_key(a,b))});
            continue;
        }
        auto old=prior.find(edge_key(a,b));
        jobs.push_back({ctx,order,lo,j,a,b,old==prior.end()?nullptr:&diagnostic[old->second]});
    }
    std::cout<<"refitting "<<jobs.size()<<" rim pairs at "<<seconds()<<" s"<<std::endl;
    std::ofstream log(dest/"pivots.csv"),output(dest/"pivots.partial",std::ios::binary);
    log<<"a,b,prior,poses,links,span,rms,whole,verdict"<<(angles?",alternate\n":"\n")<<std::setprecision(10);
    int free=0,cuts=0;
    // Emit the original proposal table first, preserving every old ID.
    vector<size_t> missed;
    const auto original=jobs.size();
    for(size_t lo=0;lo<jobs.size();lo+=2048){
        struct Answer {Proposal p;int tested=0;bool whole=false;vector<Proposal> turns,wider,fronts;};
        vector<Answer> results(std::min<size_t>(2048,jobs.size()-lo));
        parallel(threads,results.size(),[&](size_t j){
            auto &r=results[j];auto &task=jobs[lo+j];
            // A newly observed contact may change the best rigid fit even
            // when the old fit was blocked only at an installed edge.
            if(order[task.hi-1].index>=previous){
                auto fitted=ctx.propose(order,task.lo,task.hi,true);
                if(fitted.links.size()>=2&&fitted.confirmed>=2&&
                   std::any_of(fitted.links.begin(),fitted.links.end(),
                               [&](const Joint &link){return link.match>=previous;})){
                    r.whole=!trees[task.a].intersects(trees[task.b],fitted.relative);
                    r.p=std::move(fitted);
                    if(r.whole)return;
                }
            }
            vector<Proposal> pool;
            bool free=false;auto p=task.probe(r.tested,free,angles?&r.turns:nullptr,spread?&r.wider:nullptr,
                                              fronts?&pool:nullptr);
            if(free||p.confidence>r.p.confidence){r.p=std::move(p);r.whole=free;}
            if(fronts&&!r.whole)task.choose_fronts(pool,r.p,r.turns,r.wider,r.fronts);
        });
        for(size_t j=0;j<results.size();j++){
            auto &job=jobs[lo+j];auto &r=results[j];
            auto emit=[&](const Proposal &p,int alternate){
                bool whole_fit=!alternate&&r.whole&&
                    std::none_of(p.links.begin(),p.links.end(),[](const Joint &link){return link.reserved!=0;});
                log<<job.a<<','<<job.b<<','<<(job.prior?job.prior->links.size():0)<<','
                   <<(alternate?0:r.tested)<<','<<p.links.size()<<','<<p.span<<','<<p.rms<<','<<whole_fit
                   <<','<<p.verdict;
                if(angles)log<<','<<alternate;
                log<<'\n';
                if(p.links.empty())return;
                check(p.a==job.a&&p.b==job.b&&p.links.size()>=2&&p.confirmed>=2,"insufficient support");
                LinkRecord record{p.a,p.b,p.relative,p.witnesses,p.confirmed,p.span,p.confidence,p.rms,p.links.size()};
                write(output,&record,1);write(output,p.links.data(),p.links.size());
                if(whole_fit)free++;else cuts++;
            };
            if(joint_fit&&(!job.prior||job.prior->links.size()<2)&&r.p.links.empty()&&
               r.turns.empty()&&r.wider.empty()&&r.fronts.empty())missed.push_back(lo+j);
            emit(r.p,0);
            for(auto &turn:r.turns)emit(turn,1);
            for(auto &turn:r.wider)emit(turn,2);
            for(auto &position:r.fronts)emit(position,3);
        }
        std::cout<<"considered "<<lo+results.size()<<" clear "<<free<<" partial "<<cuts
                 <<" at "<<seconds()<<" s"<<std::endl;
    }
    if(joint_fit){
        vector<Proposal> extra_fits(missed.size());
        vector<int> probes(missed.size());
        parallel(threads,missed.size(),[&](size_t j){
            extra_fits[j]=jobs[missed[j]].fit_joints(used,probes[j]);
        });
        u64 tried=0;int kept=0;
        for(size_t j=0;j<missed.size();j++){
            auto &task=jobs[missed[j]];
            auto &p=extra_fits[j];
            tried+=probes[j];
            if(p.links.empty())continue;
            check(p.a==task.a&&p.b==task.b&&p.links.size()>=2&&p.confirmed>=2,"invalid paired seam");
            log<<p.a<<','<<p.b<<','<<(task.prior?task.prior->links.size():0)<<','<<probes[j]<<','
               <<p.links.size()<<','<<p.span<<','<<p.rms<<",0,"<<p.verdict<<",4\n";
            LinkRecord record{p.a,p.b,p.relative,p.witnesses,p.confirmed,p.span,p.confidence,p.rms,p.links.size()};
            write(output,&record,1);write(output,p.links.data(),p.links.size());
            kept++;
        }
        std::cout<<"revisited "<<missed.size()<<" of "<<original<<" pairs, "<<tried<<" joint fits, "
                 <<kept<<" new placements at "<<seconds()<<" s"<<std::endl;
    }
    if(refit_whole){
        // A pose can clear the donor but fail against other islands in the
        // receiving frame, use already occupied edges, or have just one
        // usable joint. Keep all earlier IDs, then offer alternate poses
        // only on the edges that remain available. Never pool poses.
        struct Attempt {
            vector<Proposal> fits;
            int probes=0;
        };
        vector<Attempt> result(skipped.size());
        parallel(threads,skipped.size(),[&](size_t i){
            auto &task=skipped[i];
            auto &r=result[i];
            const auto &old=*task.prior;
            vector<Proposal> pool,turns,wider;
            bool free=false;
            auto q=task.probe(r.probes,free,&turns,&wider,&pool);
            if(q.links.size()>=2)pool.push_back(std::move(q));
            for(auto *side:{&turns,&wider})
                for(auto &x:*side)pool.push_back(std::move(x));
            if(old.links.size()<2||pool.empty()){
                auto paired=task.fit_joints(used,r.probes);
                if(paired.links.size()>=2)pool.push_back(std::move(paired));
            }
            task.choose_fronts(pool,{}, {}, {},r.fits);
        });
        int kept=0,seeds=0,improved=0;
        for(size_t i=0;i<result.size();i++){
            auto &task=skipped[i];
            auto &r=result[i];
            auto old=task.prior->links.size();
            seeds+=old<2;
            improved+=old<2&&!r.fits.empty();
            for(auto &p:r.fits){
                check(p.a==task.a&&p.b==task.b&&p.links.size()>=2&&p.confirmed>=2,
                      "unsupported whole-piece refit");
                for(auto &link:p.links){
                    auto &m=matches[link.match];
                    check(!used[m.first]&&!used[m.second]&&profiles[link.match].clear(),"invalid refit edge");
                }
                bool clear=!trees[p.a].intersects(trees[p.b],p.relative)&&
                    std::none_of(p.links.begin(),p.links.end(),[](const Joint &link){return link.reserved!=0;});
                log<<p.a<<','<<p.b<<','<<old<<','<<r.probes<<','<<p.links.size()<<','<<p.span<<','<<p.rms<<','
                   <<clear<<','<<p.verdict<<",5\n";
                LinkRecord record{p.a,p.b,p.relative,p.witnesses,p.confirmed,p.span,p.confidence,p.rms,p.links.size()};
                write(output,&record,1);write(output,p.links.data(),p.links.size());
                kept++;
            }
        }
        std::cout<<"refit "<<skipped.size()<<" previously whole pairs, including "<<seeds
                 <<" singles, improved "<<improved<<" singles, "<<kept<<" extra poses"<<std::endl;
    }
    if(pair_edges){
        // Append one physically tested alternative per affected pair. The
        // original proposal IDs, accepted contacts and poses stay intact.
        struct Result {Proposal p;int tries=0;bool changed=false;};
        int retested=0,added=0;
        for(auto *tasks:{&jobs,&skipped})for(size_t lo=0;lo<tasks->size();lo+=2048){
            vector<Result> answers(std::min<size_t>(2048,tasks->size()-lo));
            parallel(threads,answers.size(),[&](size_t j){
                auto &job=(*tasks)[lo+j];auto &out=answers[j];
                vector<int> fresh;
                auto order2=paired_order(ctx,order,job.lo,job.hi,used,fresh);
                if(order2.empty())return;
                out.changed=true;
                RimSearch retry{ctx,order2,0,order2.size(),job.a,job.b,nullptr};
                auto keep=[&](Proposal p){
                    if(p.links.size()<2||p.confirmed<2||p.confidence<=out.p.confidence)return;
                    if(std::none_of(p.links.begin(),p.links.end(),[&](const Joint &q){
                        return std::binary_search(fresh.begin(),fresh.end(),q.match);
                    }))return;
                    out.p=std::move(p);
                };
                keep(ctx.propose(order2,0,order2.size(),true));
                bool whole=false;
                keep(retry.probe(out.tries,whole));
                if(out.p.links.empty()){
                    int tested=0;
                    keep(retry.fit_joints(used,tested));out.tries+=tested;
                }
            });
            for(size_t j=0;j<answers.size();j++){
                auto &r=answers[j];auto &p=r.p;
                retested+=r.changed;
                if(p.links.empty())continue;
                auto &job=(*tasks)[lo+j];
                check(p.a==job.a&&p.b==job.b,"reassigned a match to the wrong islands");
                std::unordered_set<int> unique;
                for(auto &link:p.links){
                    auto &m=matches.at(link.match);
                    check(profiles.at(link.match).clear()&&!used[m.first]&&!used[m.second]&&
                          unique.insert(m.first).second&&unique.insert(m.second).second,
                          "occupied edge in a rematched proposal");
                }
                bool clear=!trees[p.a].intersects(trees[p.b],p.relative)&&
                    std::none_of(p.links.begin(),p.links.end(),[](const Joint &q){return q.reserved!=0;});
                log<<p.a<<','<<p.b<<','<<(job.prior?job.prior->links.size():0)<<','<<r.tries<<','
                   <<p.links.size()<<','<<p.span<<','<<p.rms<<','<<clear<<','<<p.verdict<<",6\n";
                LinkRecord record{p.a,p.b,p.relative,p.witnesses,p.confirmed,p.span,p.confidence,p.rms,p.links.size()};
                write(output,&record,1);write(output,p.links.data(),p.links.size());
                added++;
            }
        }
        std::cout<<"reassigned edge candidates for "<<retested<<" pairs, "<<added<<" alternatives"<<std::endl;
    }
    if(receivers){
        // Find every direct pair that has a measured pose but cannot
        // retain two links on the actual receiver. Include both earlier
        // pose tables and the new proposals before adding alternatives.
        output.close();check(output.good(),"incomplete receiving fit input");
        ReceivingSurfaces surfaces(ctx,map,good,trial);
        std::unordered_set<u64> clear;
        std::unordered_map<u64,Proposal> blocked;
        auto note=[&](const Proposal &p){
            if(p.links.size()<2||surfaces.receiver(p.a,p.b)<0)return;
            auto key=edge_key(p.a,p.b);
            if(clear.count(key))return;
            if(ReceiverRim(surfaces,p.a,p.b).usable(p,used)){
                clear.insert(key);blocked.erase(key);
            }else if(p.confidence>blocked[key].confidence)blocked[key]=p;
        };
        for(auto &p:diagnostic)note(p);
        for(auto &p:complete)note(p);
        for(auto &p:read_proposals(dest,"pivots.partial"))note(p);
        output.open(dest/"pivots.partial",std::ios::binary|std::ios::app);
        check(output.good(),"failed to append receiving fits");
        const auto &previous_fits=blocked;
        int retested=0,added=0;
        for(auto *tasks:{&jobs,&skipped})for(size_t lo=0;lo<tasks->size();lo+=2048){
            struct Try {Proposal p;int attempts=0;bool tried=false;};
            vector<Try> results(std::min<size_t>(2048,tasks->size()-lo));
            parallel(threads,results.size(),[&](size_t j){
                auto &job=(*tasks)[lo+j];auto &test=results[j];
                auto old=previous_fits.find(edge_key(job.a,job.b));
                if(old==previous_fits.end())return;
                ReceiverRim rim(surfaces,job.a,job.b);
                auto local=ctx;local.receiver=&rim;
                vector<Candidate> fresh;
                for(size_t i=job.lo;i<job.hi;i++){
                    auto &m=matches[order[i].index];
                    if(!used[m.first]&&!used[m.second])fresh.push_back(order[i]);
                }
                if(fresh.size()<2)return;
                test.tried=true;
                auto retry=[&](const vector<Candidate> &v){
                    RimSearch fit{local,v,0,v.size(),job.a,job.b,&old->second};
                    vector<Pose> fixed{old->second.relative};
                    for(int kind=0;kind<3;kind++){
                        auto q=local.search(v,0,v.size(),true,kind!=0,kind==2,nullptr,&fixed);
                        if(q.links.size()>=2&&q.confirmed>=2){test.p=std::move(q);return;}
                    }
                    bool empty=false;
                    int attempts=0;
                    vector<Proposal> turns,wider;
                    test.p=fit.probe(attempts,empty,&turns,&wider);
                    for(auto *other:{&turns,&wider})for(auto &q:*other)
                        if(q.confidence>test.p.confidence)test.p=std::move(q);
                    if(test.p.links.empty())test.p=fit.fit_joints(used,attempts);
                    test.attempts+=attempts;
                };
                retry(fresh);
                if(pair_edges&&test.p.links.empty()){
                    vector<int> unused;
                    auto ordered=paired_order(local,fresh,0,fresh.size(),used,unused);
                    if(!ordered.empty())retry(ordered);
                }
            });
            for(size_t j=0;j<results.size();j++){
                auto &t=results[j];auto &p=t.p;retested+=t.tried;
                if(p.links.empty())continue;
                auto &job=(*tasks)[lo+j];
                check(p.a==job.a&&p.b==job.b&&p.confirmed>=2&&
                      ReceiverRim(surfaces,p.a,p.b).usable(p,used),"invalid receiver retry");
                log<<p.a<<','<<p.b<<','<<previous_fits.at(edge_key(p.a,p.b)).links.size()<<','<<t.attempts
                   <<','<<p.links.size()<<','<<p.span<<','<<p.rms<<",0,receiver,8\n";
                LinkRecord record{p.a,p.b,p.relative,p.witnesses,p.confirmed,p.span,p.confidence,p.rms,p.links.size()};
                write(output,&record,1);write(output,p.links.data(),p.links.size());
                added++;
            }
        }
        std::cout<<"retried "<<retested<<" blocked pairs, "<<added<<" alternative receiver fits"<<std::endl;
    }
    if(portions){
        // The initial search tested each whole island. Probe only the
        // short, near fits rejected by its parent-size test. Append them
        // after all ordinary and rematched proposals to preserve IDs.
        auto local=ctx; local.portion_only=true;
        struct Result {Proposal p;int attempts=0;};
        int added=0;
        for(auto *tasks:{&jobs,&skipped})for(size_t lo=0;lo<tasks->size();lo+=2048){
            vector<Result> block(std::min<size_t>(2048,tasks->size()-lo));
            parallel(threads,block.size(),[&](size_t j){
                auto &job=(*tasks)[lo+j];auto &out=block[j];
                if(std::min(c.parts[job.a].pixels,c.parts[job.b].pixels)<=5000)return;
                // Each trial needs distinct available edges on both sides.
                vector<Candidate> candidates;
                for(size_t i=job.lo;i<job.hi;i++){
                    auto &e=matches[order[i].index];
                    if(!used[e.first]&&!used[e.second])candidates.push_back(order[i]);
                }
                if(candidates.size()<2)return;
                RimSearch probe{local,candidates,0,candidates.size(),job.a,job.b,nullptr};
                bool clear=false;
                out.p=probe.probe(out.attempts,clear);
                if(out.p.links.empty())out.p=probe.fit_joints(used,out.attempts);
            });
            for(size_t j=0;j<block.size();j++){
                auto &r=block[j];auto &p=r.p;
                if(p.links.empty())continue;
                auto &task=(*tasks)[lo+j];
                check(p.a==task.a&&p.b==task.b&&p.links.size()>=2&&p.confirmed>=2&&
                      p.witnesses>=p.confirmed&&p.span>=6.&&p.rms<=.95,"invalid deferred fit");
                log<<p.a<<','<<p.b<<','<<(task.prior?task.prior->links.size():0)<<','<<r.attempts
                   <<','<<p.links.size()<<','<<p.span<<','<<p.rms<<",0,portion,7\n";
                // The on-disk tag survives a replay independently of the
                // command line. A whole-piece reader must never install it.
                LinkRecord record{p.a,p.b,p.relative,-p.witnesses,p.confirmed,p.span,p.confidence,p.rms,p.links.size()};
                write(output,&record,1);write(output,p.links.data(),p.links.size());
                added++;
            }
        }
        std::cout<<"proposed "<<added<<" fits subject to the measured portion size"<<std::endl;
    }
    log.close();output.close();check(log.good()&&output.good(),"incomplete refit");
    fs::rename(dest/"pivots.partial",dest/"pivots.bin");
}
} // namespace gc
