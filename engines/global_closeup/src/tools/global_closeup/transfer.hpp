#pragma once
#include "atlas.hpp"
#include "conditioning.hpp"

namespace gc {
inline std::set<u64> contact_graph(const Result &r,const Input &in){
    std::set<u64> relationships;
    triangles(r,[&](Face f){
        auto m=metric(r,f);if(!m.valid||!m.band)return;
        int a=in.region[r.points[f.a].chart],b=in.region[r.points[f.b].chart],c=in.region[r.points[f.c].chart];
        if(a!=b)relationships.insert(edge_key(a,b));
        if(b!=c)relationships.insert(edge_key(b,c));
        if(c!=a)relationships.insert(edge_key(c,a));
    });
    return relationships;
}
inline bool keeps_contacts(const Result &old,const Result &next,const Input &in){
    auto was=contact_graph(old,in);
    if(was.empty())return true;
    auto now=contact_graph(next,in);
    return std::includes(now.begin(),now.end(),was.begin(),was.end());
}
struct Change {
    string verdict="untried";
    Section a,b;
    Result next,residual;
    SizeTest after,rest;
    Retention receiver,donor,leftover;
    double band=0,rest_band=0;
    int observed_seams=0;
    bool split=false;
    long long gain=0;
};
inline void translate(Section &s,Pose t){
    for(auto &part:s.parts)part.local=compose(t,part.local);
}
inline Change transfer(const Atlas &atlas,const CutCandidate &proposal,
                       const SizeTest &before_a,const SizeTest &before_b){
    const int a=proposal.a,b=proposal.b;
    auto &cut=proposal.part;const auto t=proposal.fit.b_to_a;
    const auto &ga=atlas.grids[a],&gb=atlas.grids[b];
    auto &source=atlas.in;
    Change test;
    test.a=atlas.sections[a];test.b=atlas.sections[b];
    Section moving;
    test.split=!cut.charts.empty();
    std::unordered_set<int> selected;
    if(test.split){
        // The complete chart goes exactly one way. Never reassign a whole
        // previous member, or peel off the partner of an established join.
        selected.insert(cut.charts.begin(),cut.charts.end());
        size_t n=0;
        for(auto &part:test.b.parts){
            vector<int> kept,shifted;
            for(int chart:part.charts){
                if(selected.count(chart))shifted.push_back(chart);
                else kept.push_back(chart);
            }
            if(shifted.empty())continue;
            if(kept.empty()){test.verdict="whole_member";return test;}
            n+=shifted.size();
            Part moved=part;
            moved.original.id=-1;moved.charts=std::move(shifted);
            part.charts=std::move(kept);
            atlas.refresh(moved);atlas.refresh(part);
            moving.parts.push_back(std::move(moved));
        }
        check(n==cut.charts.size() && n>0,"invalid donor chart set");
        if(moving.parts.size()!=1){test.verdict="crosses_join";return test;}
        if(before_a.total+cut.area*1.15<250000){test.verdict="too_small";return test;}
        // Confirm that the selected observations remain compatible on their own,
        // including support that was suppressed in the donor's old robust fit.
        auto probe=atlas.fit_section(moving,gb.patch.step,gb.patch.step);
        if(!probe.patch.data){test.verdict="unsupported_part";return test;}
        Join check;
        Pose shift{1,0,probe.patch.x0,probe.patch.y0};
        if(contact_conflicts(ga,probe,compose(t,shift),check)){test.verdict=check.reason;return test;}
    }else{
        Join check;
        if(contact_conflicts(ga,gb,t,check)){test.verdict=check.reason;return test;}
        moving=std::move(test.b);
    }
    // Repeating a historical region in one frame cannot create a new join.
    for(auto &part:test.a.parts)for(auto &p:moving.parts)if(part.source==p.source){
        test.verdict="same_source";return test;
    }
    translate(moving,t);
    for(auto &part:moving.parts)test.a.parts.push_back(std::move(part));
    int h=std::max(ga.patch.step,gb.patch.step);
    test.next=atlas.fit_section(test.a,h,h);
    auto &after=test.next;
    if(!after.patch.data){test.verdict="empty";return test;}
    // A conditional fit must pass both area measures before its moved
    // points are checked for retention. No trial changes the source grids.
    auto conditioned_share=[](Result &grid){
        double original=valid_share(grid);
        if(original>=.9)return original;
        auto detail=condition(grid);
        return std::min(detail.original_band,detail.after);
    };
    test.band=conditioned_share(after);
    if(test.band<.9){test.verdict="stretch";return test;}
    GridView first(after);
    test.receiver=remaining(ga,first,{});
    auto lost=[](const Retention &v){return v.share()<.96||v.other()<.94;};
    if(lost(test.receiver)){test.verdict="receiver_support";return test;}
    UV origin{after.patch.x0,after.patch.y0};
    for(auto &n:gb.points)if(n.data() && (!test.split||selected.count(n.chart))){
        UV q=t.apply(gb.patch.uv(n))-origin;
        test.donor.add(n,supported(first,q,n.p,n.n));
    }
    if(test.donor.measured<4||lost(test.donor)){test.verdict="donor_support";return test;}
    test.after=connected_size(after,source,atlas.owner,a,true);
    auto &stats=test.after;
    if(stats.mixed<4||stats.left<64||stats.right<64){
        test.verdict="weak_seam";return test;
    }
    if(stats.left*2<before_a.largest || (test.split?stats.right*2<cut.area:stats.right*2<before_b.largest)){
        test.verdict="secondary_component";return test;
    }
    if(test.split && cut.cut>2*stats.mixed){test.verdict="breaks_more_than_joins";return test;}
    if(test.split && stats.through<250000){test.verdict="below_threshold";return test;}
    if(!test.split&&stats.through<std::max(before_a.largest,before_b.largest)+
       std::max<u64>(1,std::min(before_a.largest,before_b.largest)/20)){
        test.verdict="no_connected_gain";return test;
    }
    if(atlas.sections[a].parts.size()>1&&!keeps_contacts(ga,after,source)){
        test.verdict="lost_receiver_seam";return test;
    }
    if(test.split){
        // A transfer is atomic. Refit and verify the remainder before either
        // side can own the new placement. Count previous main area on both.
        auto &residual=test.residual;
        residual=atlas.fit_section(test.b,gb.patch.step,gb.patch.step);
        if(!residual.patch.data){test.verdict="empty_remainder";return test;}
        test.rest_band=conditioned_share(residual);
        if(test.rest_band<.9){test.verdict="remainder_stretch";return test;}
        GridView second(residual);
        UV displacement{residual.patch.x0,residual.patch.y0};
        for(auto &n:gb.points)if(n.data()&&!selected.count(n.chart))
            test.leftover.add(n,supported(second,gb.patch.uv(n)-displacement,n.p,n.n));
        if(lost(test.leftover)){test.verdict="lost_remainder";return test;}
        test.rest=connected_size(residual,source,atlas.owner);
        if(test.rest.qualified<before_b.qualified || test.rest.total*100<90*(before_b.total-cut.area)){
            test.verdict="breaks_remainder";return test;
        }
        if(test.b.parts.size()>1&&!keeps_contacts(gb,residual,source)){
            test.verdict="lost_remainder_seam";return test;
        }
        Atlas::rebase(test.b,residual);
    }else if(atlas.sections[b].parts.size()>1&&!keeps_contacts(gb,after,source)){
        test.verdict="lost_donor_seam";return test;
    }
    if((stats.total+test.rest.total)*100<(before_a.total+before_b.total)*97){
        test.verdict="area_loss";return test;
    }
    test.gain=static_cast<long long>(stats.qualified+test.rest.qualified)-
              static_cast<long long>(before_a.qualified+before_b.qualified);
    if(test.gain<0 || (test.split && test.gain<std::max(256.,cut.area*.25))){
        test.verdict="no_net_gain";return test;
    }
    triangles(after,[&](Face f){
        auto &x=after.points[f.a],&y=after.points[f.b],&z=after.points[f.c];
        if(x.support()||y.support()||z.support())return;
        if(atlas.owner[x.chart]==atlas.owner[y.chart]&&atlas.owner[x.chart]==atlas.owner[z.chart])return;
        auto met=metric(after,f);
        test.observed_seams+=met.valid&&met.band;
    });
    Atlas::rebase(test.a,after);
    test.verdict="merged";
    return test;
}
inline vector<CutCandidate> cached_cuts(const fs::path &dir,const Atlas &atlas){
    vector<CutCandidate> cuts;
    auto list=load<int>(dir/"cuts.i32");
    std::ifstream in(dir/"cuts.csv");
    string line;
    check(bool(std::getline(in,line)),"missing cut scan");
    size_t next=0;
    while(std::getline(in,line)){
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);CutCandidate e;
        auto &f=e.fit;auto &t=f.b_to_a;auto &p=e.part;
        size_t offset,n;
        check(bool(row>>e.a>>e.b>>e.hits>>f.span>>f.rms>>f.normal>>t.c>>t.s>>t.tx>>t.ty>>
                   e.bad>>e.landed>>e.blocked>>e.donor_area>>p.area>>p.witnesses>>p.span>>p.cut>>offset>>n),
              "malformed scan row");
        e.a=atlas.by_id.at(e.a);e.b=atlas.by_id.at(e.b);
        check(offset==next && n<=list.size()-next,"invalid chart range");
        p.charts.assign(list.begin()+next,list.begin()+next+n);next+=n;
        for(int id:p.charts)if(atlas.owner.at(id)!=e.b)throw std::runtime_error("stale chart nomination");
        cuts.push_back(std::move(e));
    }
    check(next==list.size()&&in.eof(),"incomplete scan");
    return cuts;
}

inline void split_run(const fs::path &layout,const fs::path &base,const fs::path &dir,
                      const fs::path &extra,int threads){
    check(threads>0 && threads<=64 && !fs::exists(dir/"active")&&!fs::exists(dir/"result"),"split options");
    Input in;in.open(layout,dir);
    Atlas atlas(in);atlas.prepare(base,dir,extra);
    auto &g=atlas.grids;auto &sections=atlas.sections;
    auto proposals=cached_cuts(dir,atlas);
    // A trial always reads a fixed version of both inputs. Only independent
    // trials execute together. Commit in a fixed order, then open the new rims.
    std::ofstream out(dir/"transfers.csv"),growth(dir/"growth.csv",std::ios::trunc);
    std::ifstream previous(base/"growth.csv");
    check(previous.good()&&growth.good(),"missing growth history");
    growth<<previous.rdbuf()<<std::setprecision(17);
    out<<"round,a,b,source,part,charts,area,cut,witnesses,span,before_a,before_b,after_a,after_b,"
         "through,mixed,measured_seams,keep_a,keep_b,keep_remainder,band,remainder_band,"
         "net_qualifying,verdict\n"<<std::setprecision(12);
    vector<uint8_t> known(g.size());
    vector<SizeTest> sizes(g.size());
    size_t attempts=0,accepted=0,divided=0;
    long long gain=0;
    std::unique_ptr<FrontIndex> index;
    auto estimate=[&](int i){auto &p=g[i].patch;return double(p.data)*p.step*p.step;};
    auto priority=[&](const CutCandidate &e){
        auto &p=e.part;
        double first=estimate(e.a),second=p.charts.empty()?estimate(e.b):p.area;
        bool ready=first+second>=250000;
        return std::make_tuple(ready && std::max(sections[e.a].nominated,sections[e.b].nominated)>=200000,
            ready,p.cut==0,p.charts.empty(),std::min(first,second),p.merit(),e.hits,-e.a,-e.b);
    };
    for(int wave=1;wave<=6 && !proposals.empty();wave++){
        std::stable_sort(proposals.begin(),proposals.end(),[&](const auto &x,const auto &y){
            return priority(x)>priority(y);
        });
        vector<uint8_t> changed(g.size()),busy(g.size());
        vector<int> queue,renew;
        for(int i=0;i<int(proposals.size());i++){
            auto &e=proposals[i];auto &p=e.part;
            if(sections[e.a].depth>=6||sections[e.b].depth>=6)continue;
            if(!p.charts.empty()&&(p.area<512||p.cut>2*p.witnesses||p.span<8||
               estimate(e.a)+p.area*1.15<250000))continue;
            queue.push_back(i);
        }
        std::cout<<"wave "<<wave<<" trying "<<queue.size()<<" of "<<proposals.size()
                 <<" at "<<seconds()<<" s"<<std::endl;
        while(!queue.empty()){
            vector<int> batch,later;
            for(int i:queue){
                auto &e=proposals[i];
                if(changed[e.a]||changed[e.b])continue;
                if(busy[e.a]||busy[e.b]||batch.size()>=128){later.push_back(i);continue;}
                busy[e.a]=busy[e.b]=1;batch.push_back(i);
            }
            queue.swap(later);
            if(batch.empty())break;
            vector<Change> results(batch.size());
            parallel(threads,batch.size(),[&](size_t j){
                auto &e=proposals[batch[j]];
                for(int k:{e.a,e.b})if(!known[k]){
                    sizes[k]=connected_size(g[k],in,atlas.owner);known[k]=1;
                }
                results[j]=transfer(atlas,e,sizes[e.a],sizes[e.b]);
            });
            for(size_t j=0;j<batch.size();j++){
                auto &e=proposals[batch[j]];
                auto &v=results[j];int a=e.a,b=e.b;
                busy[a]=busy[b]=0;attempts++;
                int round=1+std::max(sections[a].depth,sections[b].depth);
                int ia=g[a].patch.id,ib=g[b].patch.id;
                int piece=-1,original=ib;
                if(v.split)original=in.groups[in.region[e.part.charts.front()]].patch.id;
                if(v.verdict=="merged" && v.split)piece=atlas.next_id++;
                out<<round<<','<<ia<<','<<ib<<','<<original<<','<<piece<<','<<e.part.charts.size()<<','
                   <<e.part.area<<','<<e.part.cut<<','<<e.part.witnesses<<','<<e.part.span<<','
                   <<sizes[a].total<<','<<sizes[b].total<<','<<v.after.total<<','<<v.rest.total<<','
                   <<v.after.through<<','<<v.after.mixed<<','<<v.observed_seams<<','<<v.receiver.share()<<','
                   <<v.donor.share()<<','<<v.leftover.share()<<','<<v.band<<','<<v.rest_band<<','
                   <<v.gain<<','<<v.verdict<<'\n';
                if(v.verdict!="merged")continue;
                auto t=e.fit.b_to_a;
                growth<<round<<','<<ia<<','<<original<<','<<ia<<','<<ib<<','<<v.a.parts.size()<<','<<e.hits
                      <<','<<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<','<<v.receiver.share()<<','<<v.donor.share()
                      <<','<<v.band<<','<<v.after.mixed<<",merged\n";
                changed[a]=changed[b]=1;accepted++;gain+=v.gain;
                if(v.split){
                    check(v.a.parts.back().original.id==-1,"missing new part");
                    v.a.parts.back().original.id=piece;divided++;
                    v.b.depth=round;
                    sections[b]=std::move(v.b);g[b]=std::move(v.residual);sizes[b]=v.rest;
                    if(round<6)renew.push_back(b);
                }else{
                    v.a.nominated+=sections[b].nominated;
                    sections[b]={};g[b]={};
                }
                for(auto &part:v.a.parts)for(int id:part.charts){
                    check(atlas.owner[id]==a||atlas.owner[id]==b,"nonlocal change");
                    atlas.owner[id]=a;
                }
                v.a.depth=round;
                sections[a]=std::move(v.a);g[a]=std::move(v.next);sizes[a]=v.after;
                if(round<6)renew.push_back(a);
            }
            out.flush();
        }
        std::cout<<"wave "<<wave<<" tested "<<attempts<<" accepted "<<accepted<<" split "<<divided
                 <<" net qualifying "<<gain<<" at "<<seconds()<<" s"<<std::endl;
        proposals.clear();
        if(renew.empty()||wave==6)break;
        if(!index)index=std::make_unique<FrontIndex>(g,threads);
        else for(int i=0;i<int(g.size());i++)if(changed[i]){
            if(g[i].patch.data)index->replace(i,FrontIndex::rim(g[i],i));
            else index->active[i]={};
        }
        vector<vector<CutCandidate>> fresh(renew.size());
        parallel(threads,renew.size(),[&](size_t j){boundary_choices(*index,changed,renew[j],fresh[j]);});
        for(auto &group:fresh)for(auto &e:group)proposals.push_back(std::move(e));
    }
    out.close();growth.close();check(out.good()&&growth.good(),"incomplete transfers");
    atlas.save(dir);
}
} // namespace gc
