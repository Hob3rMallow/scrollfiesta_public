#pragma once
#include "verify_stitch.hpp"
#include "recovery_groups.hpp"

namespace gc {
// Resume all previous placements as rigid units, including point locks,
// historical seams, and the flattened triangles changed by the last pass.
// No source chart or earlier connection can be detached here.
enum class JoinMode { Whole,Isolate,Expanded,Hinges,SameRound,Groups,Relay,Survey,Cuts,AllMains,Preserved,Replay };

// The packed atlas origin is an integer translation. Rasterize the moving
// group's original grid runs at the proposed phase before committing a
// placement. Neither an old nor a prospective seam earns material credit.
inline bool retains_raster(const Stitcher &work,int source,Pose move,const vector<StitchMap> &map,
                           const vector<u64> &prior){
    auto &page=work.frames[source];
    auto box=page.bounds.moved(move);
    UV lower{std::floor(box.x0),std::floor(box.y0)};
    Unfolded panel;
    panel.w=int(std::ceil(box.x1)-lower.x)+1;panel.h=int(std::ceil(box.y1)-lower.y)+1;
    if(panel.w<=0||panel.h<=0||size_t(panel.w)*panel.h>900000000)return false;
    vector<uint8_t> used(size_t(panel.w)*panel.h);
    // Several edge-connected groups may be inseparable at a shared
    // vertex. Check even the uncredited companions independently.
    auto order=page.components;
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){
        int a=map[i].component,b=map[j].component;
        return std::tie(prior[a],a)<std::tie(prior[b],b);
    });
    int last=-1;
    u64 pixels=0;
    for(int k:order){
        if(last!=map[k].component){
            if(last>=0&&pixels<prior[last])return false;
            last=map[k].component;pixels=0;
        }
        auto t=compose(move,work.local[k]);
        for(auto &run:work.context.trees[k].runs){
            // Bound the pixel box of an oblique run. A single diagonal
            // strip can otherwise rasterize a nearly empty square.
            for(int x=run.x0;x<run.x1;){
                auto r=run;r.x0=x;
                if(r.missing<0)r.x1=std::min(x+4*r.step,run.x1);
                auto q=r.polygon().moved(t);
                for(int j=2;j<q.n;j++)
                    pixels+=raster_face(panel,q.p[0]-lower,q.p[j-1]-lower,q.p[j]-lower,used,[](int,int){});
                x=r.x1;
            }
        }
    }
    return last>=0&&pixels>=prior[last];
}
inline void join_mains(const fs::path &base,const fs::path &prior,const fs::path &dest,int threads,u64 initial,JoinMode mode){
    const bool same_round=mode==JoinMode::SameRound;
    const bool intact=mode==JoinMode::Preserved||mode==JoinMode::Replay;
    const bool mains=mode==JoinMode::AllMains||intact;
    const bool hinges=mode==JoinMode::Hinges||same_round||mains;
    const bool expanded=mode==JoinMode::Expanded||hinges;
    const bool isolate=mode==JoinMode::Isolate||expanded;
    const bool cuts=mode==JoinMode::Cuts;
    const bool survey=mode==JoinMode::Survey||cuts;
    const bool relay=mode==JoinMode::Relay||survey;
    const bool recover=mode==JoinMode::Groups||relay;
    check(threads>0&&threads<=64&&!fs::exists(dest/"plan.json")&&fs::exists(prior/"validation/audit.json"),
          "need a checked main surface and fresh destination");
    auto dir=prior.parent_path();
    Coast c;c.read_files(dir);
    auto map=load<StitchMap>(prior/"map.bin");
    if(mode==JoinMode::Replay){
        // The driver independently rebuilds these depths from the source
        // assembly and the complete old seam forest before and after use.
        // No placement, source label, or installed link comes from replay.
        auto depth=load<int>(dest/"replay_depth.i32");
        check(depth.size()==map.size(),"wrong replay population");
        for(size_t i=0;i<map.size();i++){
            check(depth[i]>=0&&depth[i]<=map[i].depth&&map[i].depth<=6&&
                  depth[i]==depth.at(map[i].frame),"invalid replay depth");
            map[i].depth=depth[i];
        }
    }
    auto applied=load<Applied>(prior/"joints.bin");
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,c);
    auto profiles=load<Profile>(dir/"profiles.bin");
    check(map.size()==c.parts.size()&&profiles.size()==matches.size(),"stale main contact table");
    vector<uint8_t> good(map.size()),seen(map.size());
    vector<int> qualified(map.size());
    vector<u64> retained(map.size());
    std::ifstream table(prior/"result/components.csv");string line;
    check(bool(std::getline(table,line)),"missing qualifying groups");
    while(std::getline(table,line)){
        std::replace(line.begin(),line.end(),',',' ');std::istringstream in(line);
        int i,f,yes;u64 before,after,seam,mixed;
        check(bool(in>>i>>f>>before>>after>>seam>>mixed>>yes)&&map.at(i).component==i&&!seen.at(i)&&
              f==map[i].frame&&yes==int(before>=250000&&after>=250000&&mixed>=2),"changed main group");
        // A large sheet need not have won a prior tray pixel to be a
        // candidate for its first join. Credit itself still requires a
        // mixed, edge-connected group on both measured grids.
        seen[i]=1;good[i]=uint8_t(yes||(mains&&before>=250000&&after>=250000));
        retained[i]=after;
        if(good[i])qualified.at(f)++;
    }
    check(table.eof(),"failed component read");
    OutputMesh sheet;sheet.load_files(base,dir);
    auto credits=entitlements(dir);
    PhysicalPieceSet model(sheet,c,credits);
    auto original=map;
    vector<int> primary(map.size(),-1),loose(map.size(),-1);
    if(intact){
        // A packed page is not a physical group. Keep complete components,
        // including all old joins and all shared vertex stars, indivisible.
        isolate_connected(map,model);
        std::fill(qualified.begin(),qualified.end(),0);
        for(int i=0;i<int(map.size());i++)if(good[i])qualified[map[i].frame]++;
    }else if(recover)isolate_connected(map,model);
    else if(isolate){
        // Keep every existing joint and every star with a shared vertex
        // together. Partitions that meet only in atlas space can separate.
        Disjoint tied(map.size());
        for(int i=0;i<int(map.size());i++){
            tied.combine(i,model.locked[i]);
            tied.combine(i,map[i].component);
        }
        vector<uint8_t> keep(map.size());
        for(int i=0;i<int(map.size());i++)if(good[map[i].component])keep[tied.find(i)]=1;
        for(int i=0;i<int(map.size());i++){
            int f=map[i].frame;
            if(qualified[f]!=1)continue;
            int &owner=keep[tied.find(i)]?primary[f]:loose[f];
            if(owner<0||f==i)owner=i;
        }
        int isolated=0;
        for(int i=0;i<int(map.size());i++){
            int f=map[i].frame;
            if(qualified[f]!=1||loose[f]<0)continue;
            int k=keep[tied.find(i)]?primary[f]:loose[f];
            map[i].frame=k;
            if(i==k&&k==primary[f])isolated++;
        }
        std::fill(qualified.begin(),qualified.end(),0);
        for(int i=0;i<int(map.size());i++)if(good[i])qualified[map[i].frame]++;
        std::cout<<"isolated "<<isolated<<" qualifiers linked only by packing at "<<seconds()<<" s"<<std::endl;
    }
    auto trees=plane::build(sheet,c,threads);
    Existing world(sheet);
    BridgeContext context{sheet,c,trees,world,matches,profiles};
    Stitcher work(context,model,base);
    work.frames.clear();work.frames.resize(map.size());
    RimExport correction;correction.prepare(dir,sheet,c,map);
    vector<Proposal> decisions;
    for(int i=0;i<int(map.size());i++){
        auto m=map[i];int f=m.frame;
        check(seen.at(m.component)&&map.at(f).frame==f&&map[f].depth==m.depth&&m.depth>=0&&m.depth<=6,
              "inconsistent inherited frame");
        work.local[i]=m.local;work.frame[i]=f;
        auto &page=work.frames[f];
        page.depth=m.depth;page.components.push_back(i);page.pixels+=c.parts[i].pixels;
        page.bounds.include(trees[i].box().moved(m.local));
    }
    auto moved=[&](int v){return !correction.active.empty()&&correction.active.at(v);};
    // Retain both swept limits for conservative collision checks.
    auto shifted=[&](int i,Face face){
        if(!moved(face.a)&&!moved(face.b)&&!moved(face.c))return;
        plane::Polygon q;
        for(int v:{face.a,face.b,face.c}){
            int k=model.vertex.at(v);
            check(map[k].frame==map[i].frame,"motion spans pages");
            q.p[q.n++]=correction.apply(v,map[k].local.apply(context.xy(v,k)));
        }
        auto &page=work.frames[map[i].frame];page.added.push_back(q);page.bounds.include(q.box());
    };
    if(!correction.delta.empty())for(size_t j=0;j<sheet.m.nf;j++){
        auto *v=sheet.m.faces+3*j;
        shifted(c.labels[j],{v[0],v[1],v[2]});
    }
    for(auto &item:applied){
        int i=item.a,j=item.b;
        auto &link=item.joint;auto &m=matches.at(link.match);
        auto a=c.boundary.at(m.first),b=c.boundary.at(m.second);
        check(a.component==i&&b.component==j&&map[i].frame==map[j].frame&&profiles[link.match].clear()&&
              !work.unavailable[m.first]&&!work.unavailable[m.second],"stale installed edge");
        work.unavailable[m.first]=work.unavailable[m.second]=1;
        auto &page=work.frames[map[i].frame];
        for(auto face:{link.first,link.second}){
            work.geometry.add(face);
            plane::Polygon poly;
            for(int v:{face.a,face.b,face.c}){
                int k=v==a.u||v==a.v?i:j;
                poly.p[poly.n++]=map[k].local.apply(context.xy(v,k));
            }
            page.added.push_back(poly);shifted(i,face);
        }
        if(decisions.empty()||decisions.back().a!=i||decisions.back().b!=j){
            work.accepted.push_back(int(decisions.size()));
            auto &q=decisions.emplace_back();q.a=i;q.b=j;
        }
        decisions.back().links.push_back(link);
        model.joined.combine(i,j);
        model.groups[i].mixed+=model.mixed(link.first)+model.mixed(link.second);
    }
    vector<SurfaceGroup> groups(map.size());
    for(int i=0;i<int(map.size());i++){
        int k=model.joined.find(i);
        check(k==map[i].component,"prior connectivity changed");
        auto &g=groups[k],&h=model.groups[i];g.pixels+=h.pixels;g.credit+=h.credit;g.mixed+=h.mixed;
    }
    model.groups.swap(groups);
    for(int i=0;i<int(map.size());i++)check(model.current(i).mixed==u64(map[i].mixed),"changed main evidence");
    if(recover){
        group_recovery(dest,original,map,good,correction,work,decisions,credits,initial,threads,relay,survey,cuts);
        return;
    }
    // A stationary main which just received a round-six portion can
    // accept another independent neighbour in that same batch. Only
    // islands present on the main before the batch may supply contacts.
    // Neither a new portion nor a frame at depth six can be a donor.
    vector<uint8_t> ready(map.size());
    if(same_round){
        ready=load<uint8_t>(dest/"stationary.u8");
        check(ready.size()==map.size(),"wrong pre-round owner table");
        for(int i=0;i<int(map.size());i++)if(ready[i])
            check(ready[i]==1&&map[i].depth==6&&good[map[i].component],"invalid stationary receiver");
    }
    vector<Candidate> order;
    for(int i=0;i<int(matches.size());i++){
        auto &m=matches[i];
        if(m.cosine<.88f)continue;
        auto a=c.boundary[m.first],b=c.boundary[m.second];
        auto &x=map[a.component],&y=map[b.component];
        if(x.frame==y.frame)continue;
        if(intact){
            if(x.depth>=6||y.depth>=6||(!good[x.component]&&!good[y.component])||
               std::min(retained[x.component],retained[y.component])<128)continue;
        }else if(!good[x.component]||!good[y.component]||
           (x.depth>=6&&!ready[a.component])||(y.depth>=6&&!ready[b.component])||(x.depth>=6&&y.depth>=6)||
           qualified[x.frame]!=1||qualified[y.frame]!=1)continue;
        order.push_back({a.component,b.component,i});
    }
    std::sort(order.begin(),order.end());
    vector<size_t> begin;
    for(size_t j=0;j<order.size();j++)if(!j||order[j].first!=order[j-1].first||order[j].second!=order[j-1].second)
        begin.push_back(j);
    begin.push_back(order.size());
    std::cout<<"considering "<<begin.size()-1<<" main island pairs at "<<seconds()<<" s"<<std::endl;
    vector<vector<Proposal>> by_pair(begin.size()-1);
    parallel(threads,by_pair.size(),[&](size_t j){
        auto lo=begin[j],hi=begin[j+1];
        if(hi-lo<4)return;
        auto accept=[&](Proposal p){
            if(p.links.size()<(expanded?2u:4u)||p.confirmed<4||p.span<12||p.rms>1.1||p.portion)return;
            vector<Joint> free;
            for(auto &link:p.links){
                auto &m=matches[link.match];
                auto x=c.boundary[m.first],y=c.boundary[m.second];
                if(work.unavailable[m.first]||work.unavailable[m.second]||moved(x.u)||moved(x.v)||
                   moved(y.u)||moved(y.v))continue;
                free.push_back(link);
            }
            if(free.size()<(expanded?2u:4u))return;
            for(auto &old:by_pair[j]){
                auto x=old.relative,y=p.relative;
                if(std::abs(x.c-y.c)+std::abs(x.s-y.s)+std::abs(x.tx-y.tx)+std::abs(x.ty-y.ty)<1e-9)return;
            }
            if(expanded&&trees[p.a].intersects(trees[p.b],p.relative))return;
            p.links.swap(free);by_pair[j].push_back(std::move(p));
        };
        accept(context.propose(order,lo,hi));
        if(!expanded)return;
        // Explore measured alternatives along the whole contact. Never
        // remove points that disagree with the proposed local frame.
        vector<Pose> options;
        vector<Pose> interpolated;
        size_t samples=hinges?64:32;
        size_t stride=std::max<size_t>(1,(hi-lo+samples-1)/samples);
        for(size_t k=lo;k<hi;k+=stride){
            int id=order[k].index;
            if(!profiles[id].clear()||!usable_alignment(matches[id],profiles[id]))continue;
            auto w=context.observation(id);
            if(w.c||w.s)options.push_back(local_frame(w));
            if(hinges){
                // Fit each diagonal of the physical bridge. It fixes a
                // relative angle without perturbing either sheet. Score
                // the result on all observations, including disagreements.
                for(bool flip:{false,true}){
                    Pose t;
                    if(!hinge_pose(context,id,flip,t))continue;
                    options.push_back(t);
                    if(!intact||!(w.c||w.s))continue;
                    // Sample the interval between the normal-based
                    // estimate and the two measured bridge diagonals.
                    // Interpolate at this contact to avoid a lever arm
                    // from a distant chart origin. All witnesses, free
                    // edges and physical triangles are retested below.
                    auto s=local_frame(w);
                    if(t.c*s.c+t.s*s.s<.98)continue;
                    for(double f:{.25,.5,.75}){
                        double x=s.c+f*(t.c-s.c),y=s.s+f*(t.s-s.s),z=std::hypot(x,y);
                        Pose q{x/z,y/z,0,0};
                        auto d=s.apply(w.b)*(1-f)+t.apply(w.b)*f-q.apply(w.b);
                        q.tx=d.x;q.ty=d.y;interpolated.push_back(q);
                    }
                }
            }
        }
        if(options.empty())return;
        vector<Proposal> candidates;
        if(hinges)context.search(order,lo,hi,true,true,false,nullptr,nullptr,&candidates);
        context.search(order,lo,hi,true,true,false,nullptr,&options,&candidates);
        if(intact){
            if(!interpolated.empty())context.search(order,lo,hi,false,true,false,nullptr,&interpolated,&candidates);
            // Longer gaps need four independent matches, tighter
            // alignment, and the stricter distant-contact RMS gate.
            if(std::any_of(order.begin()+lo,order.begin()+hi,[&](const Candidate &k){
                    return matches[k.index].gap>24&&profiles[k.index].clear();}))
                context.search(order,lo,hi,false,true,true,nullptr,&options,&candidates);
        }
        for(auto &p:candidates)accept(std::move(p));
    });
    vector<Proposal> offers;
    for(auto &bucket:by_pair)for(auto &p:bucket)offers.push_back(std::move(p));
    // Limit each input page to one union in this pass. Earlier attachments
    // remain in their exact frames. Only the whole donor frame can move.
    struct Option {int index,receiver,donor;double priority;};
    vector<Option> available;
    int compatible=0;
    for(int i=0;i<int(offers.size());i++){
        auto &p=offers[i];if(p.links.empty())continue;
        compatible++;
        int a=map[p.a].frame,b=map[p.b].frame;
        auto t=compose(map[p.a].local,compose(p.relative,inverse(map[p.b].local)));
        for(int u:{a,b}){
            int v=u==a?b:a;
            if(work.frames[v].depth>=6)continue;
            if(intact){
                int stationary=map[u==a?p.a:p.b].component;
                if(!good[stationary]||!correction.active.empty())continue;
            }
            auto x=work.frames[u].bounds,y=work.frames[v].bounds;
            auto merged=x;merged.include(y.moved(u==a?t:inverse(t)));
            double w=merged.x1-merged.x0,h=merged.y1-merged.y0;
            double saved=(x.x1-x.x0)+(y.x1-y.x0)+48.-w;
            double taller=h-std::max(x.y1-x.y0,y.y1-y.y0);
            if(merged.area()>900000000.||(!expanded&&(saved<=0||h>1.6*std::max(x.y1-x.y0,y.y1-y.y0))))continue;
            // Prefer continuity over a long measured span and a narrower
            // packed result. Keep the larger frame upright on a tie.
            double reward=saved-std::max(0.,taller)*.6+20.*std::log1p(p.confidence);
            if(intact)reward=std::min(retained[map[p.a].component],retained[map[p.b].component])*std::log1p(p.confidence);
            if(work.frames[u].pixels>work.frames[v].pixels)reward+=1.;
            available.push_back({i,u,v,reward});
        }
    }
    std::cout<<compatible<<" strong whole-island placements at "<<seconds()<<" s"<<std::endl;
    std::stable_sort(available.begin(),available.end(),[](const Option &x,const Option &y){
        return x.priority>y.priority;
    });
    std::ofstream out(dest/"main_joins.csv");
    out<<"a,b,receiver,donor,round,proposed,installed,span,confirmed,rms,confidence,verdict\n"<<std::setprecision(17);
    vector<uint8_t> taken(map.size());
    int installed=0;
    // Workers only read the frozen frames. Install in the exact sorted
    // order after the barrier. A changed frame is always in taken, so
    // every surviving pair still has the geometry that was tested.
    vector<uint8_t> clear(available.size(),1);
    constexpr size_t window=4096;
    size_t raster_checks=0;
    for(size_t pos=0;pos<available.size();pos++){
        if(intact&&pos%window==0){
            if(pos%(window*4)==0)
                std::cout<<"tested "<<pos<<"/"<<available.size()<<" placements, "<<raster_checks
                         <<" raster checks, "<<installed<<" joined at "<<seconds()<<" s"<<std::endl;
            parallel(threads,std::min(window,available.size()-pos),[&](size_t j){
                auto &option=available[pos+j];
                int a=option.receiver,b=option.donor;
                if(taken[a]||taken[b])return;
                const auto &p=offers[option.index];
                auto t=compose(work.local[p.a],compose(p.relative,inverse(work.local[p.b])));
                if(a!=map[p.a].frame)t=inverse(t);
                clear[pos+j]=!work.intersects(work.frames[a],work.frames[b],t,p.a,p.b);
            });
        }
        if(!clear[pos])continue;
        auto candidate=available[pos];
        int a=candidate.receiver,b=candidate.donor;
        if(taken[a]||taken[b])continue;
        auto &p=offers[candidate.index];
        int round=std::max(work.frames[a].depth,work.frames[b].depth)+1;
        if(work.frames[a].depth==6){
            int receiver=map[p.a].frame==a?p.a:p.b;
            check(same_round&&ready[receiver]&&work.frames[b].depth<6,"unsupported arrival in round six");
            round=6;
        }
        check(round<=6&&work.frame[p.a]==map[p.a].frame&&work.frame[p.b]==map[p.b].frame,"changed input page");
        int proposed=int(p.links.size());
        if(intact){
            auto t=compose(work.local[p.a],compose(p.relative,inverse(work.local[p.b])));
            if(a!=map[p.a].frame)t=inverse(t);
            raster_checks++;
            if(!retains_raster(work,b,t,map,retained))continue;
        }
        auto verdict=work.apply(p,a,b,round,true,expanded);
        bool ok=verdict=="joined";
        out<<p.a<<','<<p.b<<','<<a<<','<<b<<','<<round<<','<<proposed<<','<<(ok?p.links.size():0)
           <<','<<p.span<<','<<p.confirmed<<','<<p.rms<<','<<p.confidence<<','<<verdict<<'\n';
        if(!ok)continue;
        taken[a]=taken[b]=1;
        work.accepted.push_back(int(decisions.size()));
        decisions.push_back(std::move(p));installed++;
    }
    out.close();check(out.good(),"main join ledger failed");
    if(intact){
        // Reunite untouched packing companions without undoing accepted
        // moves. The old page leader might itself have changed frames.
        vector<int> pre(map.size()),spare(map.size(),-1);
        for(int i=0;i<int(map.size());i++)if(!taken[map[i].frame]){
            int f=original[i].frame;
            if(spare[f]<0||i==f)spare[f]=i;
        }
        for(int i=0;i<int(map.size());i++){
            pre[i]=map[i].frame;
            if(taken[pre[i]])continue;
            int f=spare[original[i].frame];
            work.frame[i]=pre[i]=f;
            work.frames[f].depth=original[i].depth;
        }
        save_data(dest/"pre_frames.i32",pre);
    }else if(isolate){
        vector<int> pre(map.size());
        // Revert every temporary split unless the main actually joined.
        for(int i=0;i<int(map.size());i++){
            int f=original[i].frame;
            if(loose[f]>=0&&primary[f]>=0&&!taken[primary[f]]){
                work.frame[i]=f;work.frames[f].depth=original[i].depth;
                pre[i]=f;
            }else pre[i]=map[i].frame;
        }
        save_data(dest/"pre_frames.i32",pre);
    }
    summarize_stitch(dest,work,decisions,credits,initial,true);
    std::cout<<installed<<" disjoint whole-page joins among "<<available.size()<<" layout options at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
