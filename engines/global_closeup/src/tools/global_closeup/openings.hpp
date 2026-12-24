#pragma once
#include "private_frames.hpp"
#include "group_pixels.hpp"
#include "rim_check.hpp"
#include "rim_export.hpp"
#include "route_search.hpp"
#include "group_fits.hpp"

namespace gc {
struct JointChoice {int index,flip;double quality;};
struct Landing {Pose pose;int donor,anchor,match,depth;};
static_assert(sizeof(Landing)==48);
// Ask which unqualified fragments could be attached without displacing
// any part of a saved page or reusing an existing seam. These are
// independent offers. They grant no credit and can compete with each other.
struct OpeningSearch {
    bool install=false,gather=false,refit=false,relay=false,separate=false;
    bool adapt=false,detach=false,follow=false,main_chains=false,explore=false;
    bool count_groups=false,islands=false,allow_empty=false,reroute=false;
    bool isolate_main=false,small_pieces=false,groups_first=false,group_check=false;
    fs::path replay,extra,inspect,check_pages,group_reference,group_experiment;
    bool inspect_cuts=false,inspect_rims=false,commit_rims=false,post_rims=false;
    fs::path rigid_rims;

    explicit OpeningSearch(const string &mode,const fs::path &input={},bool isolate=false,bool small=false,bool promote=false)
        :isolate_main(isolate),small_pieces(small),groups_first(promote){
        check(!promote||mode=="try-branches"||mode=="branch-islands","group priority needs the branch solver");
        if(mode=="group-fits"){
            inspect=input;
            check(!inspect.empty(),"provide the fitted positions");
            return;
        }
        if(mode=="page-fits"){
            check(!input.empty(),"provide the fitted positions");
            check_pages=input;
            isolate_main=true;
            install=gather=refit=relay=separate=adapt=detach=follow=main_chains=count_groups=islands=true;
            return;
        }
        if(mode=="openings")return;
        install=true;
        const bool review=mode=="route-review"||mode=="refit-review";
        if(review)replay=input;
        else extra=input;
        reroute=mode=="branch-islands"||mode=="try-branches";
        allow_empty=mode=="try-islands"||mode=="try-branches";
        islands=reroute||allow_empty||mode=="islands"||mode=="explore-islands";
        explore=reroute||mode=="explore"||mode=="explore-islands";
        count_groups=islands||explore||mode=="count-groups";
        main_chains=count_groups||mode=="main-chains";
        follow=main_chains||mode=="follow";
        detach=follow||mode=="detach";
        adapt=detach||mode=="refit-chain"||mode=="refit-review";
        separate=adapt||review||mode=="release-corners";
        relay=separate||mode=="relay";
        refit=relay||mode=="pivot-join";
        gather=refit||mode=="gather";
        check(gather||mode=="extend","unknown opening search");
        check(!isolate_main||islands,"isolating a main requires the island search");
        check(!small_pieces||islands,"small portions require exact island counts");
        check(review==!replay.empty()&&(extra.empty()||adapt),"invalid opening search input");
    }
    void run(const fs::path &base,const fs::path &trial,const fs::path &file,int threads)const;
};

inline void OpeningSearch::run(const fs::path &base,const fs::path &trial,const fs::path &file,int threads)const{
    auto dir=trial.parent_path();
    check(!post_rims||(isolate_main&&count_groups&&small_pieces&&islands&&refit&&install&&
          !check_pages.empty()&&extra.empty()&&replay.empty()&&!inspect_cuts&&!commit_rims&&
          fs::exists(dir/"rim_delta.csv")),"invalid continuation of corrected geometry");
    check(threads>0&&threads<=64&&!fs::exists(file)&&(post_rims||fs::exists(dir/"collision.csv"))&&
          fs::exists(trial/"validation"/"audit.json"),"need a finished trial and collision survey");
    auto map=load<StitchMap>(trial/"map.bin");
    Coast c;c.read_files(dir);
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,c);
    auto profiles=load<Profile>(dir/"profiles.bin");
    append_contacts(extra,c,matches,profiles);
    check(map.size()==c.parts.size()&&profiles.size()==matches.size(),"stale placement or profiles");
    vector<uint8_t> good(map.size()),seen(map.size());
    vector<u64> area(map.size());
    vector<vector<int>> members(map.size());
    vector<vector<plane::Polygon>> seams(map.size());
    for(int i=0;i<int(map.size());i++){
        auto &m=map[i];
        check(map.at(m.component).component==m.component&&map.at(m.frame).frame==m.frame&&
              m.depth>=0&&m.depth<=6,"invalid opening placement");
        members[m.frame].push_back(i);
        area[m.component]+=c.parts[i].pixels;
    }
    std::ifstream table(trial/"result"/"components.csv");string line;
    check(bool(std::getline(table,line)),"no saved component report");
    while(std::getline(table,line)){
        std::replace(line.begin(),line.end(),',',' ');std::istringstream s(line);
        int id,frame,qualified;u64 before,after,joints,mixed;
        check(bool(s>>id>>frame>>before>>after>>joints>>mixed>>qualified)&&!seen.at(id)&&
              before==area[id]&&map[id].frame==frame&&
              qualified==int(before>=250000&&after>=250000&&mixed>=2),"inconsistent qualification");
        seen[id]=1;good[id]=uint8_t(qualified);
    }
    for(auto &p:map)check(seen[p.component],"missing saved component");
    OutputMesh sheet;sheet.load_files(base,dir);
    auto trees=plane::build(sheet,c,threads);
    check(!inspect_cuts||(!check_pages.empty()&&!group_check&&install&&refit&&replay.empty()&&inspect.empty()),
          "contour survey needs directed page offers");
    check(!inspect_rims||inspect_cuts,"rim candidates require full contour checks");
    check(!commit_rims||(inspect_rims&&!rigid_rims.empty()&&extra.empty()&&isolate_main&&
          small_pieces&&!groups_first&&!group_check&&islands&&count_groups),"invalid final rim pass");
    RimReview rims;
    int directed_start=0;
    auto proposals=post_rims?read_proposals(check_pages,"pivots.bin"):read_proposals(dir,"diagnostic.bin");
    if(post_rims){
        for(auto &p:proposals)check(p.portion&&p.links.size()>=2&&p.confirmed==int(p.links.size())&&
                good.at(map.at(p.a).component)!=good.at(map.at(p.b).component),"expected direct supported cuts");
    }else if(refit){
        // All contacts still refer to the same boundary and profile table.
        // A whole placement may become a partial one beside installed seams.
        for(auto &x:read_proposals(dir))proposals.push_back(std::move(x));
        auto positions=replay.empty()?file.parent_path():replay;
        if(!group_reference.empty()){
            check(groups_first&&check_pages.empty()&&replay.empty()&&!group_experiment.empty()&&
                  !fs::exists(file.parent_path()/"group_plan.json"),
                  "need both group search tables");
            positions=group_reference;
        }
        if(!check_pages.empty())positions=check_pages;
        if(inspect_cuts)directed_start=int(proposals.size());
        for(auto &x:read_proposals(positions,inspect_rims?"rim_candidates.bin":"pivots.bin"))proposals.push_back(std::move(x));
        if(inspect_rims)rims.load_moves(positions,sheet,c,int(proposals.size())-directed_start);
        if(commit_rims)for(auto &x:read_proposals(rigid_rims,"pivots.bin"))proposals.push_back(std::move(x));
        if(!group_reference.empty()){
            for(auto &x:read_proposals(group_experiment,"pivots.bin")){
                check(!good.at(map.at(x.a).component)&&!good.at(map.at(x.b).component)&&!x.portion,
                      "group experiment must target two undersized groups");
                proposals.push_back(std::move(x));
            }
        }
    }
    auto elastic=[&](int i){return inspect_rims&&i>=directed_start&&size_t(i-directed_start)<rims.per_pose.size();};
    vector<uint8_t> used(c.boundary.size()),pinned(sheet.m.nv);
    Added installed{sheet,{}};
    vector<JointChoice> connections;
    auto record=[&](const Joint &link){
        auto m=matches[link.match];
        auto &b=c.boundary[m.second];
        check(link.first.c==b.u||link.first.c==b.v,"wrong seam diagonal");
        connections.push_back({link.match,int(link.first.c==b.u),link.quality});
    };
    auto project=[&](Face f,const EdgeMatch &m,Pose first,Pose second){
        auto a=c.boundary.at(m.first),b=c.boundary.at(m.second);
        plane::Polygon poly;
        for(int v:{f.a,f.b,f.c}){
            bool left=v==a.u||v==a.v;
            check(left||v==b.u||v==b.v,"unknown joint endpoint");
            int index=left?a.component:b.component;
            UV xy=sheet.coord(v)-UV{sheet.sections[c.parts[index].section].offset,0};
            poly.p[poly.n++]=(left?first:second).apply(xy);
        }
        return poly;
    };
    auto applied=load<Applied>(trial/"joints.bin");
    for(auto &x:applied){
        auto m=matches.at(x.joint.match);
        auto a=map.at(x.a),b=map.at(x.b);
        check(a.frame==b.frame&&a.component==b.component&&profiles[x.joint.match].clear()&&
              !used[m.first]&&!used[m.second]&&c.boundary[m.first].component==x.a&&
              c.boundary[m.second].component==x.b,"invalid existing seam");
        used[m.first]=used[m.second]=1;
        if(install)record(x.joint);
        for(auto f:{x.joint.first,x.joint.second}){
            installed.add(f);
            for(int v:{f.a,f.b,f.c})pinned[v]=1;
            seams[a.frame].push_back(project(f,m,a.local,b.local));
        }
    }
    // A previously split corner already has its two UV images. Keep
    // both fixed. The original grid has a single sample per coordinate.
    for(auto &s:sheet.sections)for(size_t i=s.v0+1;i<s.v1;i++){
        if(!norm2(sheet.coord(int(i))-sheet.coord(int(i)-1))){pinned[i-1]|=2;pinned[i]|=2;}
    }
    RimExport fixed;
    if(post_rims){
        fixed.prepare(dir,sheet,c,map);
        for(auto &item:fixed.delta)pinned.at(item.first)|=1;
        for(auto &p:proposals)for(auto &joint:p.links)
            for(auto face:{joint.first,joint.second})for(int v:{face.a,face.b,face.c})
                check(!fixed.active.at(v),"correction on new bridge");
    }
    PrivateFrames pages;
    if(detach||!inspect.empty()){
        check(!inspect.empty()||(install&&adapt&&separate&&replay.empty()),"private frames need independent refitting");
        pages.prepare(sheet,c,map,good,area,pinned,isolate_main);
        members.resize(2*map.size());
        seams.resize(members.size());
        for(int i=0;i<int(map.size());i++)if(pages.allows(map[i].component))
            members[pages.slot(map[i])].push_back(i);
        for(auto &x:applied){
            auto &a=map[x.a];
            if(!pages.allows(a.component))continue;
            for(auto f:{x.joint.first,x.joint.second})
                seams[pages.slot(a)].push_back(project(f,matches[x.joint.match],a.local,map[x.b].local));
        }
    }
    if(post_rims&&!fixed.delta.empty()){
        // A previous rim correction sweeps a small area. The trees and
        // seam lists above already contain its rigid footprint. Reserve
        // the actual displaced footprint on every possible receiver too.
        auto shifted=[&](Face f,int id,int j,const Exposed *left){
            if(!fixed.active[f.a]&&!fixed.active[f.b]&&!fixed.active[f.c])return;
            plane::Polygon poly;
            for(int v:{f.a,f.b,f.c}){
                int k=!left||v==left->u||v==left->v?id:j;
                UV xy=sheet.coord(v)-UV{sheet.sections[c.parts[k].section].offset,0};
                poly.p[poly.n++]=fixed.apply(v,map[k].local.apply(xy));
            }
            seams[map[id].frame].push_back(poly);
            if(pages.allows(map[id].component))seams[pages.slot(map[id])].push_back(poly);
        };
        for(size_t k=0;k<sheet.m.nf;k++){
            auto v=sheet.m.faces+3*k;
            shifted({v[0],v[1],v[2]},c.labels[k],-1,nullptr);
        }
        for(auto &x:applied)for(auto f:{x.joint.first,x.joint.second})
            shifted(f,x.a,x.b,&c.boundary[matches[x.joint.match].first]);
    }
    vector<Applied>().swap(applied);
    if(!inspect.empty()){
        check(!refit&&!detach,"provide the pivot directory separately");
        for(auto &x:read_proposals(dir))proposals.push_back(std::move(x));
        for(auto &x:read_proposals(inspect,"pivots.bin"))proposals.push_back(std::move(x));
        group_fits(proposals,map,pages,members,seams,trees,area,good,used,matches,profiles,
                   installed,project,threads,file);
        return;
    }
    struct Offer {
        int index,a,b,open=0;Portion fit;
        Pose to;
        Contour shape;
        vector<Joint> links;
        vector<u64> rim;
        u64 preserved=0;
    };
    vector<Offer> candidates;
    // Several cuts at different places on a previously small connected
    // component can qualify together. First rule out centres which cannot
    // qualify even if every proposed neighbour transferred in its entirety.
    vector<u64> capacity=area;
    Disjoint possible(map.size());
    auto visit=[&](bool measure){
        for(int k=directed_start;k<int(proposals.size());k++){
            auto &p=proposals[k];
            if(p.links.size()<2)continue;
            for(int a:{p.a,p.b}){
                int b=a==p.a?p.b:p.a,root=map[a].component;
                // A private receiver can leave its old page with all
                // its seams. A separate island on that page can then
                // donate faces subject to the usual corner reservations.
                if(!check_pages.empty()&&bool(good[root])==group_check)continue;
                bool shared=map[a].frame==map[b].frame;
                if((!good[root]&&(!gather||area[root]>=250000))||good[map[b].component]||
                   (shared&&(!islands||!pages.allows(root)||root==map[b].component))||
                   std::max(map[a].depth,map[b].depth)>=6||
                   c.parts[b].pixels>=250000||(!small_pieces&&c.parts[b].pixels<256))continue;
                if(!measure){
                    capacity[root]+=c.parts[b].pixels;
                    // Even a tiny chain can reach an existing qualifying
                    // group. Count its mass for pruning only. Every edge
                    // still has to follow the directed, moved contour.
                    if(relay&&(main_chains||!good[root]))possible.combine(root,map[b].component);
                }else if(good[root]||capacity[root]>=250000)candidates.push_back({k,a,b,0,{},{},{},{},{}});
            }
        }
    };
    if(gather)visit(false);
    if(relay){
        vector<u64> mass(map.size());
        for(int i=0;i<int(map.size());i++)mass[possible.find(i)]+=area[i];
        for(int i=0;i<int(map.size());i++)capacity[i]=mass[possible.find(i)];
    }
    visit(true);
    std::cout<<"testing "<<candidates.size()<<" offers beside installed seams at "<<seconds()<<" s"<<std::endl;
    vector<ContourCensus> survey(inspect_cuts?candidates.size():0);
    std::unordered_set<int> separated;
    auto measure_portion=[&](Offer &offer,const Proposal &p,Pose to,
                             const vector<NeighbourShape> &occupied,const vector<plane::Polygon> &polys,
                             const plane::Tree *carried=nullptr,const std::unordered_set<int> *borders=nullptr){
        int b=offer.b;
        SplitPiece donor(sheet,c,trees,matches,b);
        auto &s=donor.range;
        vector<uint8_t> mask(pinned.begin()+s.v0,pinned.begin()+s.v1);
        if(!separate){
            for(size_t j=s.f0;j<s.f1;j++)if(c.labels[j]!=b)
                for(int k=0;k<3;k++)mask[sheet.m.faces[j*3+k]-s.v0]=1;
        }else{
            for(auto &x:mask)x&=1;
        }
        // A seam can cross distant faces of a folded donor in UV. Keep
        // those faces on their original page. The seam is an obstacle to
        // the connected portion that moves, on both the initial and the
        // remeasured fit. Never waive the collision check in scanner space.
        vector<plane::Polygon> obstacles;
        for(auto &link:p.links)if(link.reserved){
            check(islands,"deferred seam requires the island installer");
            Pose left=b==p.a?Pose{}:inverse(p.relative),right=b==p.a?p.relative:Pose{};
            for(auto f:{link.first,link.second}){
                auto poly=project(f,matches.at(link.match),left,right);
                if(!trees[b].collides(poly))continue;
                if(obstacles.empty())obstacles=polys;
                obstacles.push_back(poly);
            }
        }
        const auto &avoid=obstacles.empty()?polys:obstacles;
        vector<int> selected,transfer;
        auto measure=[&](){
            return donor.fit(p,offer.index,install,nullptr,&occupied,nullptr,install?&offer.shape:nullptr,
                             &mask,2,&avoid,install?&selected:nullptr,relay?&offer.rim:nullptr,separate,carried,
                             count_groups?&offer.preserved:nullptr,
                             inspect_cuts?&survey.at(&offer-candidates.data()):nullptr,
                             inspect_rims?&transfer:nullptr);
        };
        offer.fit=measure();
        if(separate&&std::any_of(offer.fit.corners.begin(),offer.fit.corners.end(),
                                [&](u32 k){
            int v=sheet.m.faces[k];
            return (pinned[v]&2)||(borders&&(borders->count(v)||separated.count(v)));
        })){
            // An existing UV image can move with all its incident faces.
            // If the new cut would have to divide it again, pin the prior
            // border and remeasure. Never allocate a third image here.
            std::copy(pinned.begin()+s.v0,pinned.begin()+s.v1,mask.begin());
            if(borders){
                // A simultaneous transfer can own a corner. Fit around
                // it instead of discarding the rest of the connected piece.
                auto lock=[&](const auto &set){
                    for(int v:set)if(size_t(v)>=s.v0&&size_t(v)<s.v1)mask[v-s.v0]=1;
                };
                lock(separated);lock(*borders);
            }
            offer.shape=Contour{};offer.rim.clear();selected.clear();
            offer.fit=measure();
        }
        // Only the search heuristic changes. A small transfer must still
        // have two independent supported links on the same connected part.
        // Reject portions lacking even one retained pixel after tie debits.
        if(offer.fit.verdict=="measured"&&(small_pieces?!offer.preserved:offer.fit.moved<256))
            offer.fit.verdict="small";
        if(!install)return;
        vector<uint8_t>().swap(offer.shape.moving);
        if(offer.fit.verdict!="measured")return;
        if(offer.fit.corners.empty()){
            if(!refit||!offer.fit.excluded.empty())return;
            // A complete transfer requires no new UV images. Endpoints of
            // installed joints remain pinned throughout both measurements.
            offer.fit.moved=double(c.parts[b].pixels);
            check(!count_groups||offer.preserved==c.parts[b].pixels,"whole donor count differs");
        }
        if(p.portion){
            check(count_groups,"contour-only fit needs an exact count");
            if(!p.supports_portion(offer.fit.moved,offer.preserved,int(selected.size()),offer.fit.span)){
                offer.fit.verdict="insufficient_span";return;
            }
        }
        if(elastic(offer.index)){
            if(selected.size()!=proposals[offer.index].links.size()){
                offer.fit.verdict="partial_rim";return;
            }
            if(!rims.clear(offer.index-directed_start,p,b,sheet,c,matches,pinned,trees[offer.a],offer.shape.tree,
                           transfer,occupied,polys)){
                offer.fit.verdict="rim_collision";return;
            }
        }
        offer.to=to;
        offer.fit.donor_to_anchor=b==p.b?p.relative:inverse(p.relative);
        for(auto &q:p.links)if(std::find(selected.begin(),selected.end(),q.match)!=selected.end())
            offer.links.push_back(q);
        check(offer.links.size()==selected.size()&&selected.size()>=2,"missing contact in measured portion");
    };
    parallel(threads,candidates.size(),[&](size_t i){
        auto &offer=candidates[i];int a=offer.a,b=offer.b;
        int frame=pages.slot(map[a]);
        Proposal p=proposals[offer.index];
        auto to=compose(map[a].local,b==p.b?p.relative:inverse(p.relative));
        Pose left=p.a==a?map[a].local:to,right=p.a==a?to:map[a].local;
        auto blocked=[&](Face f,const EdgeMatch &m){
            if(installed.collides(f))return true;
            auto q=project(f,m,left,right);
            // In a rim inspection the sparse displacement is applied after
            // the cut. The complete metric is checked on every touched face
            // there and again on the final assembled mesh.
            if(!elastic(offer.index)&&BridgeContext::distortion(face_geometry(sheet,f),q)>.0999999)return true;
            for(auto j:members[frame])if(trees[j].collides(q.moved(inverse(map[j].local))))return true;
            for(auto &poly:seams[frame])if(q.intersects(poly))return true;
            return false;
        };
        auto reject=[&](const Joint &link){
            auto &m=matches.at(link.match);
            check(c.boundary[m.first].component==p.a&&c.boundary[m.second].component==p.b&&
                  profiles[link.match].clear(),"changed opening endpoints");
            return used[m.first]||used[m.second]||blocked(link.first,m)||blocked(link.second,m);
        };
        p.links.erase(std::remove_if(p.links.begin(),p.links.end(),reject),p.links.end());
        offer.open=int(p.links.size());
        if(offer.open<2){offer.fit.verdict="occupied";return;}
        auto from=inverse(to);
        vector<NeighbourShape> occupied;
        auto footprint=trees[b].box();
        if(inspect_rims){
            // The inspection only proposes spans up to 16. Include the
            // whole displaced patch, including anchor-side neighbours.
            footprint.x0-=32;footprint.y0-=32;
            footprint.x1+=32;footprint.y1+=32;
        }
        for(auto j:members[frame])if(j!=a){
            Pose t=compose(from,map[j].local);
            if(trees[j].box().moved(t).overlaps(footprint))occupied.push_back({&trees[j],t});
        }
        vector<plane::Polygon> polys;
        for(auto &q:seams[frame]){
            auto moved=q.moved(from);
            if(moved.box().overlaps(footprint))polys.push_back(moved);
        }
        measure_portion(offer,p,to,occupied,polys);
    });
    std::ofstream out;
    if(replay.empty()){
        out.open(file);
        out<<"proposal,anchor,donor,frame,depth,links,free,support,span,moved,donor_pixels,verdict";
        if(inspect_cuts)out<<','<<ContourCensus::columns;
        out<<'\n';
    }
    int viable=0;
    for(auto &q:candidates){
        auto &v=q.fit;
        viable+=v.verdict=="measured";
        if(!replay.empty())continue;
        out<<q.index<<','<<q.a<<','<<q.b<<','<<map[q.a].frame<<','<<1+std::max(map[q.a].depth,map[q.b].depth)
           <<','<<proposals[q.index].links.size()<<','<<q.open<<','<<v.support<<','<<v.span<<','<<v.moved<<','
           <<c.parts[q.b].pixels<<','<<v.verdict;
        if(inspect_cuts){
            auto &info=survey.at(&q-candidates.data());
            check((info.total>0)==(q.open>=2),"missing direct fit census");
            out<<','<<info.total;
            for(auto count:info.faces)out<<','<<count;
        }
        out<<'\n';
    }
    if(replay.empty()){out.close();check(out.good(),"incomplete opening measurements");}
    std::cout<<viable<<" independent openings at "<<seconds()<<" s"<<std::endl;
    if(!install||(!check_pages.empty()&&!commit_rims&&!post_rims))return;
    auto dest=file.parent_path();
    if(replay.empty())check(!fs::exists(dest/"partition.json"),"use a fresh extension folder");
    std::ostringstream paths;
    auto route_log=replay.empty()?dest/"routes.csv":file;
    if(relay){
        check(!fs::exists(route_log),"need a fresh route log");
        paths<<"root,branch,initial,estimated,accepted,attachments,claimed,corner,returning,missing_edge,depth,existing,competing,joint,refit"<<(follow?",follow,revived":"")
             <<(count_groups?",policy,skip,preserved,rendered":"")<<'\n'
             <<std::setprecision(17);
    }
    vector<int> order;
    for(int i=0;i<int(candidates.size());i++)if(!candidates[i].links.empty())order.push_back(i);
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){
        if(commit_rims&&candidates[i].preserved==candidates[j].preserved)
            return elastic(candidates[j].index)&&!elastic(candidates[i].index);
        if(commit_rims||post_rims)return candidates[i].preserved>candidates[j].preserved;
        return candidates[i].fit.moved>candidates[j].fit.moved;
    });
    vector<Landing> landings;
    vector<vector<int>> admitted(members.size());
    vector<vector<plane::Polygon>> new_seams(members.size());
    vector<uint8_t> claimed(map.size()),role(map.size());
    Clipping changes;
    vector<vector<int>> routes(relay?map.size():0);
    if(relay)for(int i:order)routes[candidates[i].a].push_back(i);
    struct Placed {int option,depth;Pose pose;};
    unsigned relayed=0;
    double last_size=0;
    vector<double> continuation(explore?candidates.size():0);
    std::map<int,double> best;
    std::map<int,vector<int>> leading;
    std::map<int,GrowthPlan> failed;
    struct Retry {
        double last=0,high=0;
        int status=0;
        vector<int> leaders;
        GrowthPlan plan;
        std::ostringstream log;
    };
    // Make reservations only after the entire set fits and reaches the
    // area threshold. A refused set must not consume edges, donors or UVs.
    auto accept=[&](int root,const vector<int> &options,bool branch=false,bool remeasure=false,bool expand=false,
                    int policy=0,int skip=-1,const vector<int> *prefix=nullptr,GrowthPlan *probe=nullptr,Retry *draft=nullptr){
        // The parallel probes read one fixed snapshot. Only serial replay
        // can publish an accepted route or reserve any resources.
        check(!prefix||(reroute&&expand&&policy==4&&!prefix->empty()),"invalid growth prefix");
        check(!probe||prefix,"probe without growth prefix");
        check(!expand||(branch&&remeasure&&follow),"invalid relay retry");
        check(!draft||(!prefix&&!probe&&expand&&!good[root]),"invalid retry");
        if(draft)draft->last=0;
        else if(!probe)last_size=0;
        if(role[root]==1||options.empty())return false;
        int frame=pages.slot(map[root]);
        Added pending{sheet,{}};
        std::unordered_set<int> donors,edges;
        std::unordered_set<int> borders;
        // Later donors can reach the same qualified receiver. Its corners
        // were separated once, when the first landing reserved the page.
        bool release=pages.allows(root)&&role[root]!=2;
        if(release)for(auto k:pages.corners[root]){
            int vertex=sheet.m.faces[k];
            if(separated.count(vertex))return false;
            borders.insert(vertex);
        }
        vector<Placed> batch;
        // Do not change a saved offer until the entire chain qualifies.
        std::map<int,Offer> recuts;
        auto placed=[&](int index)->Offer&{
            auto it=recuts.find(index);
            return it==recuts.end()?candidates[index]:it->second;
        };
        vector<std::pair<int,int>> pending_offers;
        for(int i:options)pending_offers.push_back({i,-1});
        vector<plane::Polygon> reserved;
        double total=double(area[root]);
        int mixed=map[root].mixed;
        // Each reason counts an attempted offer, not a distinct fragment.
        // A failed branch is diagnostic only and reserves no material.
        int taken=0,corner=0,returning=0,missing=0,deep=0,existing=0,competing=0,joint=0,revived=0;
        for(size_t cursor=0;cursor<pending_offers.size();cursor++){
            if(prefix){
                if(cursor<=prefix->size()&&batch.size()!=cursor)return false;
                if(cursor<prefix->size()){
                    auto first=pending_offers.begin()+cursor;
                    auto next=std::find_if(first,pending_offers.end(),[&](auto x){return x.first==(*prefix)[cursor];});
                    if(next==pending_offers.end())return false;
                    std::rotate(first,next,next+1);
                }else if(!probe)break;
            }else if(policy){
                // Re-evaluate the next choice across the entire frontier.
                // Break ties in the original deterministic proposal order.
                auto merit=[&](std::pair<int,int> x){
                    auto &q=candidates[x.first];
                    double estimate=q.links.empty()?.25*c.parts[q.b].pixels:q.fit.moved;
                    if(policy!=3)estimate+=.65*continuation[x.first];
                    int depth=policy==2&&x.second>=0?batch[x.second].depth:0;
                    return std::pair<int,double>{depth,estimate};
                };
                auto first=pending_offers.begin()+cursor;
                auto next=std::max_element(first,pending_offers.end(),
                    [&](auto x,auto y){return merit(x)<merit(y);});
                std::iter_swap(first,next);
            }
            auto [i,parent]=pending_offers[cursor];
            if(i==skip)continue;
            auto &original=candidates[i];
            if(!expand&&original.links.empty())continue;
            vector<Joint> carried;
            if(claimed[original.b]||donors.count(original.b)||role[map[original.b].component]==2){taken++;continue;}
            if(!expand&&separate&&std::any_of(original.fit.corners.begin(),original.fit.corners.end(),[&](u32 corner){
                int v=sheet.m.faces[corner];
                return separated.count(v)||borders.count(v);
            })){corner++;continue;}
            Pose anchor=map[original.a].local;
            int level=map[original.a].depth;
            if(parent<0){
                check(pages.slot(map[original.a])==frame&&map[original.a].component==root,"different receiving group");
            }else{
                if(map[original.b].frame==frame||map[original.b].component==root){returning++;continue;}
                auto &at=batch[parent];
                auto &part=placed(at.option);
                check(part.b==original.a,"different parent in relay");
                anchor=at.pose;level=at.depth;
                auto attached=[&](const Joint &link){
                    auto &m=matches[link.match];
                    auto &e=c.boundary[c.boundary[m.first].component==original.a?m.first:m.second];
                    return std::binary_search(part.rim.begin(),part.rim.end(),edge_key(e.u,e.v));
                };
                if(remeasure){
                    // A first-pass fit may have discarded links against
                    // stationary material on a page we have since left.
                    const auto &links=expand?proposals[original.index].links:original.links;
                    for(auto &link:links)if(attached(link))carried.push_back(link);
                    if(carried.size()<2){missing++;continue;}
                }else if(!std::all_of(original.links.begin(),original.links.end(),attached)){missing++;continue;}
            }
            int depth=1+std::max(level,map[original.b].depth);
            if(depth>6){deep++;continue;}
            auto &proposed=proposals[original.index];
            Pose target=parent<0?original.to:compose(anchor,original.b==proposed.b?proposed.relative:inverse(proposed.relative));
            if(remeasure&&(expand||parent>=0||!batch.empty()||!admitted[frame].empty())){
                // Refit against the actual destination, including the joint
                // triangles. Recompute connected faces and rim support.
                auto from=inverse(target);
                vector<NeighbourShape> occupied;
                vector<plane::Polygon> polys;
                auto add_tree=[&](const plane::Tree &tree,Pose pose){
                    Pose t=compose(from,pose);
                    if(tree.box().moved(t).overlaps(trees[original.b].box()))occupied.push_back({&tree,t});
                };
                auto add_seams=[&](const vector<plane::Polygon> &links){
                    for(auto &p:links){
                        auto poly=p.moved(from);
                        if(poly.box().overlaps(trees[original.b].box()))polys.push_back(poly);
                    }
                };
                for(int k:members[frame])if(k!=original.a)add_tree(trees[k],map[k].local);
                for(int k:admitted[frame])add_tree(candidates[k].shape.tree,candidates[k].to);
                const plane::Tree *receiver=nullptr;
                if(expand&&parent>=0)receiver=&placed(batch[parent].option).shape.tree;
                for(auto &item:batch)if(&placed(item.option).shape.tree!=receiver)
                    add_tree(placed(item.option).shape.tree,item.pose);
                add_seams(seams[frame]);add_seams(new_seams[frame]);add_seams(reserved);
                Proposal p=proposals[original.index];
                p.links=parent<0?original.links:std::move(carried);
                Offer v{original.index,original.a,original.b,0,{},{},{},{},{}};
                if(expand){
                    auto blocked=[&](const Joint &link){
                        auto &m=matches.at(link.match);
                        check(profiles.at(link.match).clear()&&c.boundary[m.first].component==p.a&&
                              c.boundary[m.second].component==p.b,"unexpected relay contact");
                        if(used[m.first]||used[m.second]||edges.count(m.first)||edges.count(m.second))return true;
                        bool first=p.a==original.a;
                        for(auto f:{link.first,link.second}){
                            if(installed.collides(f)||pending.collides(f))return true;
                            auto poly=project(f,m,first?anchor:target,first?target:anchor);
                            if(BridgeContext::distortion(face_geometry(sheet,f),poly)>.0999999)return true;
                            // Recheck the final page. No link may cut
                            // through the surface or seam of an earlier arrival.
                            for(int id:members[frame])if(trees[id].collides(poly.moved(inverse(map[id].local))))return true;
                            for(int j:admitted[frame])if(candidates[j].shape.tree.collides(poly.moved(inverse(candidates[j].to))))return true;
                            for(auto &entry:batch)if(placed(entry.option).shape.tree.collides(poly.moved(inverse(entry.pose))))return true;
                            for(const auto *set:{&seams[frame],&new_seams[frame],&reserved})
                                for(auto &old:*set)if(old.intersects(poly))return true;
                        }
                        return false;
                    };
                    p.links.erase(std::remove_if(p.links.begin(),p.links.end(),blocked),p.links.end());
                    if(p.links.size()<2){joint++;continue;}
                }
                measure_portion(v,p,target,occupied,polys,receiver,expand?&borders:nullptr);
                if(v.links.empty()){competing++;continue;}
                if(std::any_of(v.fit.corners.begin(),v.fit.corners.end(),[&](u32 k){
                    int vertex=sheet.m.faces[k];
                    return separated.count(vertex)||borders.count(vertex);
                })){corner++;continue;}
                recuts.insert_or_assign(i,std::move(v));
            }
            auto &q=placed(i);
            auto &surface=q.shape.tree;
            auto from=inverse(target);
            if(parent>=0){
                // This fit was made against its immediate neighbour in a
                // different frame. Check the final destination from scratch.
                auto crosses=[&](int id){
                    return surface.intersects(trees[id],compose(from,map[id].local));
                };
                if(std::any_of(members[frame].begin(),members[frame].end(),crosses)||
                   std::any_of(seams[frame].begin(),seams[frame].end(),
                               [&](auto &poly){return surface.collides(poly.moved(from));})){existing++;continue;}
            }
            auto overlaps=[&](int j){
                auto &other=candidates[j];
                return surface.intersects(other.shape.tree,compose(from,other.to));
            };
            auto hits=[&](const plane::Polygon &poly){return surface.collides(poly.moved(from));};
            if(std::any_of(admitted[frame].begin(),admitted[frame].end(),overlaps)||
               std::any_of(batch.begin(),batch.end(),[&](const Placed &j){
                   return surface.intersects(placed(j.option).shape.tree,compose(from,j.pose));
               })||
               std::any_of(new_seams[frame].begin(),new_seams[frame].end(),hits)||
               std::any_of(reserved.begin(),reserved.end(),hits)){competing++;continue;}
            vector<plane::Polygon> append;
            auto blocked=[&](const Joint &link){
                auto &m=matches[link.match];
                if(used[m.first]||used[m.second]||edges.count(m.first)||edges.count(m.second))return true;
                bool right=c.boundary[m.first].component==q.a;
                for(auto f:{link.first,link.second}){
                    if(installed.collides(f)||pending.collides(f))return true;
                    auto poly=project(f,m,right?anchor:target,right?target:anchor);
                    // Recheck both actual contours even if an old proposal
                    // understated or omitted an obstruction.
                    if(surface.collides(poly.moved(from)))return true;
                    if(parent<0&&trees[q.a].collides(poly.moved(inverse(anchor))))return true;
                    if(parent>=0){
                        if(BridgeContext::distortion(face_geometry(sheet,f),poly)>.0999999)return true;
                        for(int j:members[frame])if(trees[j].collides(poly.moved(inverse(map[j].local))))return true;
                        for(auto &old:seams[frame])if(old.intersects(poly))return true;
                    }
                    auto cuts=[&](int j){
                        auto &other=candidates[j];
                        return other.shape.tree.collides(poly.moved(inverse(other.to)));
                    };
                    if(std::any_of(admitted[frame].begin(),admitted[frame].end(),cuts))return true;
                    for(auto &j:batch)
                        if(placed(j.option).shape.tree.collides(poly.moved(inverse(j.pose))))return true;
                    for(auto &old:new_seams[frame])if(old.intersects(poly))return true;
                    for(auto &old:reserved)if(old.intersects(poly))return true;
                    append.push_back(poly);
                }
                return false;
            };
            if(std::any_of(q.links.begin(),q.links.end(),blocked)){joint++;continue;}
            revived+=original.links.empty();
            int node=int(batch.size());
            donors.insert(q.b);batch.push_back({i,depth,target});total+=q.fit.moved;
            // Multiple face corners may request the same extra UV image,
            // but only one placement can take that image.
            if(separate)for(auto k:q.fit.corners)borders.insert(sheet.m.faces[k]);
            if(branch&&depth<6)for(int j:routes[q.b])
                if(!donors.count(candidates[j].b))pending_offers.push_back({j,node});
            reserved.insert(reserved.end(),append.begin(),append.end());
            for(auto &link:q.links){
                auto m=matches[link.match];edges.insert(m.first);edges.insert(m.second);
                auto source=[&](int v){return sheet.region[sheet.chart[v]];};
                for(auto f:{link.first,link.second}){
                    pending.add(f);
                    mixed+=source(f.a)!=source(f.b)||source(f.a)!=source(f.c);
                }
            }
        }
        // The final raster can differ slightly from the measured half-cell
        // area. Leave a margin here, then verify both counts independently.
        if(prefix&&(batch.size()<prefix->size()||(!probe&&batch.size()!=prefix->size())))return false;
        if(draft)draft->last=total;
        else if(!probe)last_size=total;
        bool eligible=!batch.empty()&&(good[root]||(total>=(branch?254000:252000)&&mixed>=2));
        u64 preserved=0,rendered=0;
        if(count_groups&&!good[root]&&!batch.empty()&&mixed>=2){
            if(explore&&!prefix&&total>(draft?draft->high:best[root])){
                (draft?draft->high:best[root])=total;
                if(total>=190000){
                    auto &leaders=draft?draft->leaders:leading[root];
                    leaders.clear();
                    for(auto &arrival:batch)if(leaders.size()<5)leaders.push_back(arrival.option);
                }
            }
            // Do not reject a real sheet solely because the estimate
            // falls inside the usual safety margin. Count both measures
            // using precisely the material that would be sent to export.
            preserved=area[root];
            for(auto &item:batch)preserved+=placed(item.option).preserved;
            if(preserved>=250000){
                GroupPixels sample;
                for(int j:members[frame])if(map[j].component==root)
                    sample.add(trees[j],map[j].local);
                for(auto &item:batch)sample.add(placed(item.option).shape.tree,item.pose);
                rendered=sample.count();
            }
            eligible=preserved>=250000&&rendered>=250000;
        }
        if(probe||(reroute&&!prefix&&expand&&!good[root]&&!eligible&&preserved)){
            GrowthPlan plan;
            for(auto &item:batch)plan.steps.push_back(item.option);
            plan.preserved=preserved;plan.rendered=rendered;plan.estimate=total;
            if(probe){
                *probe=std::move(plan);
                return eligible;
            }
            auto &previous=draft?draft->plan:failed[root];
            if(plan.score()>previous.score())previous=std::move(plan);
        }
        if(relay&&!good[root]){
            auto &trace=draft?draft->log:paths;
            trace<<root<<','<<branch<<','<<area[root]<<','<<total<<','<<eligible<<','<<batch.size()<<','
                 <<taken<<','<<corner<<','<<returning<<','<<missing<<','<<deep<<','<<existing<<','<<competing<<','<<joint<<','<<remeasure;
            if(follow)trace<<','<<expand<<','<<revived;
            if(count_groups)trace<<','<<policy<<','<<skip<<','<<preserved<<','<<rendered;
            trace<<'\n';
        }
        if(draft||!eligible)return eligible;
        if(release){
            check(!role[root],"private destination already used");
            pages.released.push_back(root);
            auto &extra_corners=pages.corners[root];
            changes.anchor_corners.insert(changes.anchor_corners.end(),extra_corners.begin(),extra_corners.end());
        }
        role[root]=2;
        separated.insert(borders.begin(),borders.end());
        new_seams[frame].insert(new_seams[frame].end(),reserved.begin(),reserved.end());
        for(auto &item:batch){
            int i=item.option;
            if(auto it=recuts.find(i);it!=recuts.end())candidates[i]=std::move(it->second);
            auto &q=candidates[i];
            q.to=item.pose;
            relayed+=map[q.a].component!=root;
            claimed[q.b]=1;role[map[q.b].component]=1;
            admitted[frame].push_back(i);
            for(auto &link:q.links){
                auto m=matches[link.match];used[m.first]=used[m.second]=1;
                installed.add(link.first);installed.add(link.second);record(link);
            }
            landings.push_back({q.to,q.b,q.a,q.fit.contact,item.depth});
            changes.chosen.push_back(std::move(q.fit));
        }
        return true;
    };
    // An edge blocked at the donor's old location may be clear on the
    // new page. It can only be reached through a full contour recheck.
    auto include_blocked=[&](){
        for(int i=0;i<int(candidates.size());i++){
            auto &q=candidates[i];
            if(q.links.empty()&&!claimed[q.b])routes[q.a].push_back(i);
        }
    };
    if(main_chains)include_blocked();
    std::map<int,vector<int>> groups;
    for(int i:order){
        int root=map[candidates[i].a].component;
        if(!good[root])groups[root].push_back(i);
    }
    // A small piece can be the only way to finish a new sheet. A tiny
    // direct cut would otherwise reserve it and rule out that entire
    // group. Test the alternative order without pre-awarding any donor.
    auto extend_existing=[&](){
        size_t before=landings.size(),primary=0;
        for(int i:order){
            int root=map[candidates[i].a].component;
            if(!good[root])continue;
            if(commit_rims){
                // All arrivals are independent direct transfers. For every
                // relaxed arrival protect the complete footprint plus the
                // receiver-side triangles, before testing ordinary conflicts.
                auto &q=candidates[i];
                if(claimed[q.b])continue;
                int frame=pages.slot(map[q.a]);
                auto box=[](const Offer &v){
                    auto b=v.shape.tree.box().moved(v.to);
                    b.x0-=32;b.y0-=32;b.x1+=32;b.y1+=32;
                    return b;
                };
                if(std::any_of(admitted[frame].begin(),admitted[frame].end(),[&](int j){
                    auto &v=candidates[j];
                    return (elastic(q.index)||elastic(v.index))&&box(q).overlaps(box(v));
                }))continue;
                primary+=accept(root,{i});
            }else if(main_chains)primary+=accept(root,{i},true,true,true);
            else accept(root,{i});
        }
        if(main_chains)std::cout<<"attached "<<primary<<" directly and "<<landings.size()-before-primary
                                <<" through moved donors on existing qualifying groups at "<<seconds()<<" s"<<std::endl;
    };
    if(!groups_first)extend_existing();
    if(gather&&!commit_rims){
        vector<int> centres;
        for(auto &entry:groups){
            int root=entry.first;
            double sum=double(area[root]);
            std::unordered_set<int> ids;
            for(int i:entry.second)if(ids.insert(candidates[i].b).second)sum+=candidates[i].fit.moved;
            if(sum>=(count_groups?250000:252000))centres.push_back(root);
        }
        std::stable_sort(centres.begin(),centres.end(),[&](int a,int b){return area[a]>area[b];});
        int accepted=0;
        for(int root:centres)accepted+=accept(root,groups.at(root));
        std::cout<<"formed "<<accepted<<" new groups from "<<centres.size()<<" eligible centres at "
                 <<seconds()<<" s"<<std::endl;
        if(relay){
            // A group too small even with all immediate neighbours may
            // become a sheet via the untouched rim of an attached piece.
            // Ignore competition for this initial reachability bound only.
            auto possible_roots=[&](){
                vector<int> roots,visited(map.size(),-1);
                for(auto &[root,options]:groups)if(!role[root]){
                    double sum=double(area[root]);
                    vector<int> walk;
                    auto push=[&](int index){
                        int b=candidates[index].b;
                        if(claimed[b]||role[map[b].component]==2||visited[b]==root)return;
                        visited[b]=root;sum+=double(c.parts[b].pixels);walk.push_back(b);
                    };
                    for(auto i:options)push(i);
                    for(size_t k=0;k<walk.size()&&sum<(count_groups?250000:254000);k++)for(int j:routes[walk[k]])push(j);
                    if(sum>=(count_groups?250000:254000))roots.push_back(root);
                }
                std::stable_sort(roots.begin(),roots.end(),[&](int a,int b){return area[a]>area[b];});
                return roots;
            };
            auto roots=possible_roots();
            int combined=0;
            for(int root:roots)if(!role[root])combined+=accept(root,groups.at(root),true);
            if(adapt&&!follow){
                auto count=landings.size();
                int additional=0;
                for(int root:roots)if(!role[root])additional+=accept(root,groups.at(root),true,true);
                std::cout<<"refits added "<<additional<<" groups and "<<landings.size()-count
                         <<" attachments at "<<seconds()<<" s"<<std::endl;
                combined+=additional;
            }
            if(follow){
                // Intact chains have priority. On a retry a partially moved
                // parent may expose a link blocked on the previous page.
                if(!main_chains)include_blocked();
                auto remaining=possible_roots();
                size_t count=landings.size();
                // Retry independent receivers against a read-only snapshot.
                // A successful placement invalidates every subsequent probe
                // in the batch. Replay that receiver serially and start a
                // fresh batch on the updated geometry. Failed attempts can
                // contribute diagnostics and seeds, never reservations.
                auto retry=[&](const vector<int> &queue,bool alternate,int &tested,int &switched){
                    auto run_one=[&](int root,Retry *draft){
                        auto options=groups.at(root);
                        auto attempt=[&](int policy=0,int skip=-1){
                            return accept(root,options,true,true,true,policy,skip,nullptr,nullptr,draft);
                        };
                        if(!alternate){
                            if(attempt())return 1;
                            // Vary the leading placement if the first cut
                            // occupied a useful corridor alongside the root.
                            if((draft?draft->last:last_size)<175000)return 0;
                            for(size_t k=1;k<options.size()&&k<=3;k++){
                                std::swap(options[0],options[k]);
                                if(attempt())return 2;
                                std::swap(options[0],options[k]);
                            }
                            return 0;
                        }
                        for(int policy:{1,2,3})if(attempt(policy))return 1;
                        if((draft?draft->high:best[root])>=190000){
                            auto skip=draft?draft->leaders:leading[root];
                            for(int i:skip)if(attempt(0,i))return 1;
                        }
                        return 0;
                    };
                    int successes=0;
                    // Limit speculation when many groups qualify. Grow
                    // the window again when the previous batch was dry.
                    size_t width=threads==1?1:threads*2;
                    for(size_t pos=0;pos<queue.size();){
                        size_t end=std::min(queue.size(),pos+width);
                        vector<int> pending;
                        for(size_t k=pos;k<end;k++){
                            int root=queue[k];
                            if(!role[root]&&(!alternate||best[root]>=120000))
                                pending.push_back(int(k));
                        }
                        pos=end;
                        bool dirty=false;
                        if(threads==1){
                            for(int k:pending){
                                tested++;
                                int status=run_one(queue[k],nullptr);
                                successes+=status>0;switched+=status==2;
                            }
                            continue;
                        }
                        vector<Retry> results(pending.size());
                        for(size_t k=0;k<pending.size();k++){
                            int root=queue[pending[k]];
                            auto &r=results[k];
                            r.log<<std::setprecision(17);
                            if(explore){
                                r.high=best[root];
                                if(r.high>=190000)r.leaders=leading[root];
                            }
                            if(reroute&&failed.count(root))r.plan=failed.at(root);
                        }
                        if(!pending.empty())parallel(threads,pending.size(),[&](size_t k){
                            auto &r=results[k];
                            r.status=run_one(queue[pending[k]],&r);
                        });
                        for(size_t k=0;k<pending.size();k++){
                            tested++;
                            int root=queue[pending[k]];
                            auto &r=results[k];
                            if(r.status){
                                check(run_one(root,nullptr)==r.status,"retry changed on serial replay");
                                successes++;switched+=r.status==2;dirty=true;
                                pos=pending[k]+1;
                                break;
                            }
                            paths<<r.log.str();
                            if(explore){
                                best[root]=r.high;
                                if(r.high>=190000)leading[root]=std::move(r.leaders);
                            }
                            if(reroute&&r.plan.preserved)failed[root]=std::move(r.plan);
                        }
                        width=dirty?std::max<size_t>(threads,width/2):std::min<size_t>(threads*16,width*2);
                    }
                    return successes;
                };
                int first_trials=0,reordered=0;
                int found=retry(remaining,false,first_trials,reordered);
                std::cout<<"retried "<<remaining.size()<<" roots on transferred contours, formed "<<found
                         <<" groups ("<<reordered<<" after reordering) and "<<landings.size()-count
                         <<" attachments at "<<seconds()<<" s"<<std::endl;
                combined+=found;
                if(explore){
                    // Score a candidate by what could still attach to its
                    // moved side. Different poses of the same next donor
                    // cannot increase this bound. A score only orders trials.
                    for(int i:order){
                        auto &q=candidates[i];
                        if(claimed[q.b]||q.rim.empty())continue;
                        std::map<int,double> prospects;
                        for(int j:routes[q.b]){
                            auto &next=candidates[j];
                            if(next.b==q.a||claimed[next.b]||role[map[next.b].component]==2)continue;
                            int witnesses=0;
                            for(auto &link:proposals[next.index].links){
                                auto &m=matches[link.match];
                                if(used[m.first]||used[m.second])continue;
                                auto &e=c.boundary[c.boundary[m.first].component==q.b?m.first:m.second];
                                if(std::binary_search(q.rim.begin(),q.rim.end(),edge_key(e.u,e.v))&&++witnesses==2)break;
                            }
                            if(witnesses<2)continue;
                            auto &value=prospects[next.b];
                            double estimate=next.links.empty()?.25*c.parts[next.b].pixels:next.fit.moved;
                            value=std::max(value,estimate);
                        }
                        for(auto &entry:prospects)continuation[i]+=entry.second;
                    }
                    auto refreshed=possible_roots();
                    int tested=0,unused=0;
                    int further=retry(refreshed,true,tested,unused);
                    combined+=further;
                    std::cout<<"explored "<<tested<<" alternate growth orders, formed "<<further
                             <<" extra groups at "<<seconds()<<" s"<<std::endl;
                }
                if(reroute){
                    // Different receivers often compete for the same faces.
                    // Evaluate against a shared snapshot and replay winners
                    // one at a time, in a deterministic order, on live state.
                    vector<int> pool;
                    for(auto &entry:failed)if(!role[entry.first]&&entry.second.score()>=135000)
                        pool.push_back(entry.first);
                    std::stable_sort(pool.begin(),pool.end(),[&](int a,int b){
                        return failed.at(a).score()>failed.at(b).score();
                    });
                    std::cout<<"testing placement prefixes on "<<pool.size()<<" failed groups at "
                             <<seconds()<<" s"<<std::endl;
                    vector<RouteSearch> trials(pool.size());
                    const auto &seeds=failed;
                    const auto &centres_by_root=groups;
                    parallel(threads,pool.size(),[&](size_t index){
                        int root=pool[index];
                        auto &seed=seeds.at(root);
                        auto &offers=centres_by_root.at(root);
                        auto choices=[&](int id)->const vector<int>&{
                            auto &x=candidates[id];
                            return map[x.a].component==root?offers:routes[x.a];
                        };
                        auto test=[&](const vector<int> &prefix,GrowthPlan &result){
                            return accept(root,offers,true,true,true,4,-1,&prefix,&result);
                        };
                        int budget=seed.score()>=235000?140:seed.score()>=210000?64:
                                   seed.score()>=180000?28:12;
                        trials[index]=improve_route(seed,candidates,continuation,choices,test,budget);
                    });
                    std::ofstream log(dest/"branch_search.csv");
                    log<<"root,seed_preserved,seed_estimate,trials,improvements,changed_step,preserved,rendered,qualified,committed,options\n"
                       <<std::setprecision(17);
                    int attempts=0,added=0;
                    for(size_t j=0;j<pool.size();j++){
                        auto &r=trials[j];
                        int root=pool[j];
                        auto &seed=failed.at(root);
                        attempts+=r.tests;
                        bool ok=false;
                        if(r.found&&!role[root]){
                            auto &steps=r.best.steps;
                            ok=accept(root,groups.at(root),true,true,true,4,-1,&steps);
                            if(ok)added++;
                        }
                        log<<root<<','<<seed.preserved<<','<<seed.estimate<<','<<r.tests<<','<<r.improvements
                           <<','<<r.changes<<','<<r.best.preserved<<','<<r.best.rendered<<','<<r.found<<','<<ok<<',';
                        if(ok)for(size_t i=0;i<r.best.steps.size();i++)log<<(i?" ":"")<<r.best.steps[i];
                        log<<'\n';
                    }
                    log.close();check(log.good(),"incomplete growth search");
                    combined+=added;
                    std::cout<<"tested "<<attempts<<" alternative prefixes, formed "<<added
                             <<" more groups at "<<seconds()<<" s"<<std::endl;
                }
            }
            std::cout<<"tried "<<roots.size()<<" further roots, formed "<<combined<<" groups with "
                     <<relayed<<" attachments via transferred pieces at "<<seconds()<<" s"<<std::endl;
        }
    }
    if(!group_reference.empty()){
        // Stop after the ordinary competing group search, before any
        // attachment to an existing sheet. No geometry or score is issued.
        std::ofstream log(route_log);
        log<<paths.str();log.close();check(log.good(),"incomplete group search log");
        auto group_count=std::count(role.begin(),role.end(),2);
        std::ofstream summary(dest/"group_plan.json");
        summary<<"{\"offers\":"<<candidates.size()<<",\"groups\":"<<group_count<<",\"attachments\":"
               <<landings.size()<<",\"relayed\":"<<relayed<<",\"planning_only\":true}\n";
        summary.close();check(summary.good(),"incomplete group plan");
        std::cout<<"planning only, "<<group_count<<" groups with "<<landings.size()<<" attachments"<<std::endl;
        return;
    }
    if(groups_first)extend_existing();
    if(commit_rims){
        std::ofstream moves(dest/"rim_delta.csv");
        moves<<"proposal,corner,vertex,island,dx,dy\n"<<std::setprecision(17);
        size_t adjusted=0;
        for(auto &fit:changes.chosen)if(elastic(fit.index)){
            for(auto &s:rims.per_pose[fit.index-directed_start]){
                check(s.corner<3*sheet.m.nf&&sheet.m.faces[s.corner]==s.vertex,"lost moved corner");
                moves<<fit.index<<','<<s.corner<<','<<s.vertex<<','<<s.part<<','<<s.offset.x<<','<<s.offset.y<<'\n';
            }
            ++adjusted;
        }
        moves.close();check(moves.good(),"incomplete rim movement table");
        std::cout<<"selected "<<adjusted<<" relaxed and "<<landings.size()-adjusted
                 <<" rigid transfers at "<<seconds()<<" s"<<std::endl;
    }
    if(allow_empty&&landings.empty()){
        // A valid empty search is a normal endpoint. Signal it explicitly
        // so a failed or partial export cannot be mistaken for a plateau.
        std::ofstream finish(dest/"no_landings.json");
        finish<<R"({"attachments":0,"offers":)"<<candidates.size()<<"}\n";
        finish.close();check(finish.good(),"incomplete empty search");
        return;
    }
    check(!landings.empty(),"no disjoint additions");
    if(!replay.empty()){
        auto saved=load<Landing>(replay/"landings.bin");
        check(!saved.empty()&&(adapt?saved.size()<=landings.size():saved.size()==landings.size())&&
              std::memcmp(saved.data(),landings.data(),saved.size()*sizeof(Landing))==0,
              "route replay disagrees with saved landings");
        std::cout<<"reproduced "<<saved.size()<<" landings exactly"<<std::endl;
    }
    if(relay){
        std::ofstream log(route_log);log<<paths.str();
        log.close();check(log.good(),"incomplete route counts");
    }
    if(!replay.empty())return;
    if(detach){
        save_data(dest/"detached.i32",pages.released);
        if(isolate_main){
            vector<int> qualified;
            for(int i:pages.released)if(good[i])qualified.push_back(i);
            save_data(dest/"isolated.i32",qualified);
        }
        std::cout<<"released "<<pages.released.size()<<" private frames using "<<changes.anchor_corners.size()
                 <<" shared corners at "<<seconds()<<" s"<<std::endl;
    }
    if(post_rims){
        // Face corners are permanent. Rebind their provenance to this
        // immediate parent before reindexing can renumber its vertices.
        std::ifstream in(dir/"rim_delta.csv");string row;
        std::ofstream out_shift(dest/"rim_delta.csv");
        check(bool(std::getline(in,row)),"missing prior shifts");
        out_shift<<row<<'\n'<<std::setprecision(17);
        size_t written=0;
        while(std::getline(in,row)){
            std::replace(row.begin(),row.end(),',',' ');std::istringstream s(row);
            int p,old_v,old_id;u32 corner;UV move;
            check(bool(s>>p>>corner>>old_v>>old_id>>move.x>>move.y)&&corner<3*sheet.m.nf,
                  "missing previous displacement");
            int v=sheet.m.faces[corner];int id=c.labels[corner/3];
            check(fixed.delta.at(v).island==id,"changed displacement origin");
            out_shift<<p<<','<<corner<<','<<v<<','<<id<<','<<move.x<<','<<move.y<<'\n';
            ++written;
        }
        out_shift.close();
        check(in.eof()&&out_shift.good()&&written==fixed.delta.size(),"lost displacement");
    }
    save_data(dest/"landings.bin",landings);
    save_data(dest/"connections.bin",connections);
    for(auto &part:c.parts)changes.old_pixels+=part.pixels;
    std::cout<<landings.size()<<" compatible partial joins at "<<seconds()<<" s"<<std::endl;
    vector<Offer>().swap(candidates);
    vector<plane::Tree>().swap(trees);
    vector<Proposal>().swap(proposals);
    changes.reindex(sheet,c,matches,dir,dest,threads,true,true,extra);
}
} // namespace gc
