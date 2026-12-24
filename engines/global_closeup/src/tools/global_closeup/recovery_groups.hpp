#pragma once
#include "verify_stitch.hpp"
#include "pivots.hpp"
#include "rescan.hpp"
#include "separate.hpp"

namespace gc {
// A connected surface can have more than one island on its rim. Fit in
// page coordinates so that a witness on a neighbouring attached island
// can confirm a placement. Shared vertices still move as one rigid body.
inline void isolate_connected(vector<StitchMap> &map,const PhysicalPieceSet &model){
    Disjoint stars(map.size());
    for(int i=0;i<int(map.size());i++){
        stars.combine(i,model.locked[i]);stars.combine(i,map[i].component);
    }
    vector<int> owner(map.size(),-1);
    for(int i=0;i<int(map.size());i++){
        int &frame=owner[stars.find(i)];
        if(frame<0||i==map[i].frame)frame=i;
    }
    for(int i=0;i<int(map.size());i++)map[i].frame=owner[stars.find(i)];
}
struct GroupFit {
    int a,b,key,second=-1;
    int receiver,donor;
    Pose pose;
    Joint link;
    double span=0.,error=0.,score=0.;
    int corroborated=0;
};
// Measure partial transfers at real contacts a whole rigid group could not
// use. Label the donor by shared edges, never by a common point. This is a
// survey only. An unselected triangle remains with its original owner.
inline void survey_group_cuts(const fs::path &dest,const vector<StitchMap> &map,
                             const vector<uint8_t> &good,const RimExport &correction,
                             const Stitcher &work,const vector<Proposal> &decisions,
                             const vector<GroupFit> &offers,int threads){
    auto &c=work.context;
    vector<uint8_t> pinned(c.sheet.m.nv);
    for(auto &p:decisions)for(auto &joint:p.links)
        for(auto f:{joint.first,joint.second})for(int i:{f.a,f.b,f.c})pinned[i]=1;
    for(auto &entry:correction.delta)pinned.at(entry.first)=1;
    vector<vector<int>> jobs(map.size());
    for(int n=0;n<int(offers.size());n++){
        auto &f=offers[n];int d=good[map[f.a].component]?f.b:f.a;
        if(f.second>=0&&c.piece(d).pixels>=256&&work.model.groups[map[d].component].credit>0)
            jobs[d].push_back(n);
    }
    struct Stats {
        int tested=0,connected=0,material=0,second=0,main=0,other=0,old=0,tied=0,free=0,total=0;
        int anchor=-1;
    };
    vector<Stats> results(offers.size());
    std::cout<<"survey "<<offers.size()<<" obstructed placements at "<<seconds()<<" s"<<std::endl;
    parallel(threads,jobs.size(),[&](size_t index){
        if(jobs[index].empty())return;
        int d=int(index);
        SplitPiece piece(c.sheet,c.coast,c.trees,c.matches,d);
        int base=int(piece.range.v0);
        for(int n:jobs[index]){
            auto &f=offers[n];auto &r=results[n];
            int a=f.a==d?f.b:f.a;
            auto &frame=work.frames[map[a].frame];
            auto to=compose(map[a].local,f.a==a?f.pose:inverse(f.pose));
            auto box=c.trees[d].box().moved(to);
            struct Part {int key;Pose back;};
            vector<Part> members;
            for(int id:frame.components)if(id!=a&&box.overlaps(c.trees[id].box().moved(map[id].local)))
                members.push_back({id,inverse(map[id].local)});
            vector<plane::Polygon> seams;
            for(auto &q:frame.added)if(box.overlaps(q.box()))seams.push_back(q);
            auto &m=c.matches[f.key];auto &k=c.matches[f.second];
            auto contact=[&](const EdgeMatch &e){
                for(int id:{e.first,e.second}){
                    auto h=c.coast.boundary[id];
                    if(h.component!=d)continue;
                    int slot=piece.edge(h.u-base,h.v-base);
                    check(slot>=0&&piece.faces[slot/3].near[slot%3]<0,"missing edge on projected donor");
                    return slot/3;
                }
                return -1;
            };
            int first_face=contact(m),second=contact(k);
            check(first_face>=0,"bad donor contact");
            r.tested=1;r.anchor=a;r.total=int(piece.faces.size());
            vector<uint8_t> clear(r.total);
            auto to_main=inverse(map[a].local);
            for(int i=0;i<r.total;i++){
                auto &face=piece.faces[i];plane::Polygon p;
                bool fixed=false;
                for(int v:face.u){
                    p.p[p.n++]=to.apply(c.xy(base+v,d));fixed|=pinned[base+v]!=0;
                }
                if(fixed){r.tied++;continue;}
                if(c.trees[a].collides(p.moved(to_main))){r.main++;continue;}
                bool hit=false;
                for(auto &t:members)if(c.trees[t.key].collides(p.moved(t.back))){hit=true;break;}
                if(hit){r.other++;continue;}
                for(auto &z:seams)if(z.intersects(p)){hit=true;break;}
                if(hit){r.old++;continue;}
                clear[i]=1;r.free++;
            }
            if(!clear[first_face])continue;
            vector<int> stack{first_face};clear[first_face]=2;
            for(size_t j=0;j<stack.size();j++)for(int v:piece.faces[stack[j]].near)
                if(v>=0&&clear[v]==1){stack.push_back(v);clear[v]=2;}
            r.connected=int(stack.size());r.second=second>=0&&clear[second]==2;
            r.material=r.connected*piece.h*piece.h/2;
        }
    });
    std::ofstream out(dest/"projected.csv");
    out<<"anchor,donor,first,support,faces,pinned,anchor_overlap,other_overlap,seam_overlap,free,connected,second_reached,estimated_area,span,error\n"<<std::setprecision(17);
    int total=0,both=0;
    for(int i=0;i<int(offers.size());i++){
        auto &r=results[i];if(!r.tested)continue;
        auto &f=offers[i];
        total++;both+=r.second;
        check(r.tied+r.main+r.other+r.old+r.free==r.total&&r.connected<=r.free,"unclassified donor face");
        out<<r.anchor<<','<<(f.a==r.anchor?f.b:f.a)<<','<<f.key<<','<<f.second<<','<<r.total<<','<<r.tied<<','
           <<r.main<<','<<r.other<<','<<r.old<<','<<r.free<<','<<r.connected<<','<<r.second<<','<<r.material
           <<','<<f.span<<','<<f.error<<'\n';
    }
    out.close();check(out.good(),"incomplete group survey");
    std::cout<<"measured "<<total<<" positions, both contacts reachable "<<both<<" at "<<seconds()<<" s"<<std::endl;
}

// A survey witness can support a pose without being a usable bridge.
// For a cut, insist on two actual bridges on the very same two islands.
// Persist only size-conditional proposals. The contour fitter rechecks
// support after clipping and after every competing reservation.
inline void projected_links(const fs::path &dest,const vector<GroupFit> &options,
                            const vector<vector<Joint>> &links){
    check(options.size()==links.size()&&!fs::exists(dest/"pivots.bin"),"stale projected cuts");
    std::ofstream ledger(dest/"pivots.csv"),out(dest/"pivots.partial",std::ios::binary);
    ledger<<"a,b,first,support,links,span,worst_error,confidence\n"<<std::setprecision(17);
    size_t total=0;
    for(size_t i=0;i<options.size();i++){
        auto &f=options[i];auto &v=links[i];
        if(v.size()<2)continue;
        check(f.a<f.b&&v[0].match==f.key&&v[1].match==f.second&&f.span>=6.&&
              f.span<=96.&&f.error>=0.&&f.error<=.95*.95,"invalid cut support");
        int n=int(v.size());
        LinkRecord r{f.a,f.b,f.pose,-n,n,f.span,f.score,std::sqrt(f.error),v.size()};
        write(out,&r,1);write(out,v.data(),v.size());
        ledger<<f.a<<','<<f.b<<','<<f.key<<','<<f.second<<','<<n<<','<<f.span<<','<<std::sqrt(f.error)<<','<<f.score<<'\n';
        total++;
    }
    out.close();ledger.close();check(out.good()&&ledger.good(),"incomplete projected links");
    fs::rename(dest/"pivots.partial",dest/"pivots.bin");
    std::cout<<total<<" supported contour proposals at "<<seconds()<<" s"<<std::endl;
}

inline void group_recovery(const fs::path &dest,const vector<StitchMap> &original,const vector<StitchMap> &map,
                           const vector<uint8_t> &good,const RimExport &correction,Stitcher &work,
                           vector<Proposal> &decisions,const vector<Entitlement>& credits,u64 initial,int threads,bool relay,bool survey,bool cuts=false){
    auto &c=work.context;
    auto &model=work.model;
    vector<int> active(map.size());
    for(int i=0;i<int(map.size());i++)if(good[i])active[map[i].frame]++;
    auto moved=[&](int v){return !correction.active.empty()&&correction.active[v];};
    vector<Candidate> order;
    for(int i=0;i<int(c.matches.size());i++){
        auto &m=c.matches[i];
        if(!c.evidence[i].clear()||m.cosine<.93f||m.facing<.38f||m.gap>16.f||m.deviation>1.5f||
           work.unavailable[m.first]||work.unavailable[m.second])continue;
        auto a=c.coast.boundary[m.first],b=c.coast.boundary[m.second];
        if(moved(a.u)||moved(a.v)||moved(b.u)||moved(b.v))continue;
        auto &x=map[a.component],&y=map[b.component];
        int l=x.component,r=y.component;
        if(x.frame==y.frame||x.depth>=6||y.depth>=6||(good[l]&&good[r]))continue;
        // Moving an undersized component must never move a qualified
        // neighbour that shares a vertex with it.
        if((!good[l]&&active[x.frame])||(!good[r]&&active[y.frame]))continue;
        if(survey&&good[l]==good[r])continue;
        if(!relay&&!good[l]&&!good[r]&&model.groups[l].pixels+model.groups[r].pixels<250000)continue;
        if(l>r)std::swap(l,r);
        order.push_back({l,r,i});
    }
    std::sort(order.begin(),order.end());
    vector<size_t> begin;
    for(size_t k=0;k<order.size();k++)if(!k||order[k].first!=order[k-1].first||order[k].second!=order[k-1].second)
        begin.push_back(k);
    begin.push_back(order.size());
    std::cout<<"group contacts "<<order.size()<<" from "<<begin.size()-1<<" pairs at "<<seconds()<<" s"<<std::endl;
    vector<vector<GroupFit>> fits(begin.size()-1);
    struct Anchor {int k,a,b;Witness obs;};
    struct Counters {int vacant=0,pose=0,bridge=0,flat=0,occupied=0,supported=0;};
    vector<Counters> diagnostic(fits.size());
    vector<vector<vector<Joint>>> details(cuts?fits.size():0);
    parallel(threads,fits.size(),[&](size_t j){
        int x=order[begin[j]].first,y=order[begin[j]].second;
        int u=map[x].frame,v=map[y].frame;
        auto &g=model.groups[x],&h=model.groups[y];
        if(good[y]||(!good[x]&&g.pixels<h.pixels))std::swap(u,v);
        vector<Anchor> free;
        for(size_t n=begin[j];n<begin[j+1];n++){
            int k=order[n].index;auto &m=c.matches[k];
            auto a=c.coast.boundary[m.first],b=c.coast.boundary[m.second];
            if(a.u==b.u||a.u==b.v||a.v==b.u||a.v==b.v||
               !vacant_span(c.sheet,c.solid,work.geometry,a,b))continue;
            auto w=c.observation(k);
            if(w.c||w.s)free.push_back({k,a.component,b.component,w});
        }
        auto &diag=diagnostic[j];
        diag.vacant=int(free.size());
        if(free.empty())return;
        auto evaluate=[&](const Anchor &e,Pose t){
            double err=cost(e.obs,t);
            if(!(err<=1.)||(cuts&&err>.95*.95))return;
            diag.pose++;
            Joint link;
            if(!c.make_joint(e.k,t,link)||work.geometry.collides(link.first)||work.geometry.collides(link.second))return;
            diag.bridge++;
            int a=e.a,b=e.b;
            auto &m=c.matches[e.k];
            auto first=c.coast.boundary[m.first],second=c.coast.boundary[m.second];
            auto unit=compose(map[a].local,compose(t,inverse(map[b].local)));
            Pose to=map[a].frame==u?unit:inverse(unit);
            bool overlap=work.intersects(work.frames[u],work.frames[v],to,-1,-1);
            if(overlap)diag.flat++;
            if(overlap!=survey)return;
            for(auto z:{link.first,link.second}){
                auto q=c.triangle(z,first,second,t).moved(map[a].local);
                if(work.blocked(work.frames[map[a].frame],q,a,b)||
                   work.blocked(work.frames[map[b].frame],q.moved(inverse(unit)),a,b))return;
            }
            diag.occupied++;
            GroupFit f{a,b,e.k,-1,u,v,t,link};
            f.error=err;
            // Compare both ends in their existing frames. A second
            // independently measured, free corridor must predict the same
            // rigid placement. A reused half-edge cannot supply support.
            auto pa=map[a].local.apply(e.obs.a),pb=map[b].local.apply(e.obs.b);
            struct Support {int id;double span,miss;};
            vector<Support> usable;
            for(auto &z:free){
                auto &other=c.matches[z.k];
                if(survey){
                    int donor=good[map[a].component]?b:a;
                    if(z.a!=donor&&z.b!=donor)continue;
                }
                if(m.first==other.first||m.second==other.second||
                   m.first==other.second||m.second==other.first)continue;
                bool same=map[z.a].frame==map[a].frame;
                auto pose=compose(inverse(map[z.a].local),compose(same?unit:inverse(unit),map[z.b].local));
                double miss=cost(z.obs,pose);
                if(miss>1.||(cuts&&(z.a!=a||z.b!=b||miss>.95*.95)))continue;
                auto qa=map[z.a].local.apply(z.obs.a),qb=map[z.b].local.apply(z.obs.b);
                if(!same)std::swap(qa,qb);
                double span=std::sqrt(std::min(norm2(pa-qa),norm2(pb-qb)));
                if(relay&&span<6.){
                    // For adjacent edges use the observed width of both
                    // rims. Never count the length across the gap.
                    auto reach=[&](Exposed l,Exposed r){
                        double length=0;
                        for(int q:{l.u,l.v})for(int z0:{r.u,r.v}){
                            auto i=map[l.component].local.apply(c.xy(q,l.component));
                            auto j0=map[r.component].local.apply(c.xy(z0,r.component));
                            length=std::max(length,norm2(i-j0));
                        }
                        return std::sqrt(length);
                    };
                    auto left=c.coast.boundary[other.first],right=c.coast.boundary[other.second];
                    if(!same)std::swap(left,right);
                    span=std::min(reach(first,left),reach(second,right));
                }
                if(span<6.||span>96.)continue;
                if(cuts){usable.push_back({z.k,span,miss});continue;}
                if(f.second<0||span>f.span){f.second=z.k;f.span=span;f.error=std::max(err,miss);}
                f.corroborated++;
            }
            if(cuts){
                if(usable.empty())return;
                std::stable_sort(usable.begin(),usable.end(),[](auto x0,auto y0){return x0.span>y0.span;});
                vector<Joint> links{link};
                for(auto z:usable){
                    auto &other=c.matches[z.id];bool bad=false;
                    for(auto &prev:links){
                        auto &h0=c.matches[prev.match];
                        if(h0.first==other.first||h0.second==other.second){bad=true;break;}
                    }
                    if(bad)continue;
                    Joint q;
                    if(!c.make_joint(z.id,t,q))continue;
                    auto l=c.coast.boundary[other.first],r=c.coast.boundary[other.second];
                    for(auto face:{q.first,q.second}){
                        if(work.geometry.collides(face)){bad=true;break;}
                        auto poly=c.triangle(face,l,r,t).moved(map[a].local);
                        if(work.blocked(work.frames[map[a].frame],poly,a,b)||
                           work.blocked(work.frames[map[b].frame],poly.moved(inverse(unit)),a,b)){bad=true;break;}
                        auto g0=face_geometry(c.sheet,face);
                        for(auto &prev:links){
                            auto &h0=c.matches[prev.match];
                            for(auto prevface:{prev.first,prev.second}){
                                auto p0=c.triangle(prevface,c.coast.boundary[h0.first],c.coast.boundary[h0.second],t);
                                if(poly.intersects(p0.moved(map[a].local))||duplicate(g0,face_geometry(c.sheet,prevface)))bad=true;
                            }
                        }
                        if(bad)break;
                    }
                    if(bad)continue;
                    if(f.second<0){f.second=z.id;f.span=z.span;}
                    f.error=std::max(f.error,z.miss);
                    links.push_back(q);
                }
                if(links.size()<2)return;
                f.corroborated=int(details[j].size());
                details[j].push_back(std::move(links));
            }
            f.score=link.quality/(1.+f.error)+std::log1p(std::min(48.,f.span))*.2;
            if(f.second>=0)diag.supported++;
            else if(survey)return;
            fits[j].push_back(f);
        };
        for(auto &e:free){
            for(bool flip:{false,true}){
                Pose t;
                if(hinge_pose(c,e.k,flip,t))evaluate(e,t);
            }
            evaluate(e,local_frame(e.obs));
        }
        auto &v1=fits[j];
        std::stable_sort(v1.begin(),v1.end(),[](auto &l,auto &r){
            if((l.second>=0)!=(r.second>=0))return l.second>=0;
            return l.score>r.score;
        });
        if(v1.size()>12)v1.resize(12);
    });
    if(cuts){
        vector<GroupFit> choices;vector<vector<Joint>> links;
        for(size_t j=0;j<fits.size();j++)for(auto &f:fits[j]){
            choices.push_back(f);
            links.push_back(std::move(details[j].at(f.corroborated)));
        }
        projected_links(dest,choices,links);
        return;
    }
    if(relay&&!survey){
        std::ofstream audit(dest/"group_contacts.csv");
        audit<<"x,y,matches,vacant,poses,bridges,overlap,whole,corroborated\n";
        for(size_t k=0;k<fits.size();k++){
            const auto &d=diagnostic[k];auto t=order[begin[k]];
            audit<<t.first<<','<<t.second<<','<<begin[k+1]-begin[k]<<','<<d.vacant<<','<<d.pose<<','
                 <<d.bridge<<','<<d.flat<<','<<d.occupied<<','<<d.supported<<'\n';
        }
        audit.close();check(audit.good(),"missing group contact counts");
    }
    vector<GroupFit> candidates;
    size_t supported=0;
    for(auto &list:fits)for(auto &f:list){
        if(f.second>=0)supported++;
        candidates.push_back(f);
    }
    std::cout<<"whole fits "<<candidates.size()<<" including "<<supported<<" corroborated at "<<seconds()<<" s"<<std::endl;
    if(survey){
        survey_group_cuts(dest,map,good,correction,work,decisions,candidates,threads);
        return;
    }
    // Gain estimates choose an order. Only a fresh raster and an exact
    // claim readback can grant credit.
    auto potential=[&](const GroupFit &f){
        double gain=0;
        for(int i:{f.a,f.b}){
            int k=map[i].component;
            if(!good[k])gain+=double(model.groups[k].credit);
        }
        return gain;
    };
    std::stable_sort(candidates.begin(),candidates.end(),[&](const GroupFit &a,const GroupFit &b){
        double x=potential(a),y=potential(b);
        if(x!=y)return x>y;
        return a.score>b.score;
    });
    std::ofstream out(dest/"group_fits.csv");
    out<<"a,b,receiver,donor,first,second,span,error,extra,round,verdict\n"<<std::setprecision(17);
    vector<uint8_t> busy(map.size());
    vector<u64> incoming(map.size());
    for(int i=0;i<int(map.size());i++)if(!good[i])incoming[i]=model.groups[i].credit;
    auto install=[&](const GroupFit &f,int &depth){
        if(f.second<0)return string("unconfirmed");
        int u=f.receiver,v=f.donor;
        if(busy[v]||busy[u]==2)return string("reserved");
        auto &m=c.matches[f.second];
        if(work.unavailable[m.first]||work.unavailable[m.second])return string("used_support");
        auto aa=c.coast.boundary[m.first],bb=c.coast.boundary[m.second];
        if(!vacant_span(c.sheet,c.solid,work.geometry,aa,bb))return string("blocked_support");
        if(busy[u]&&!active[u])return string("new_pair");
        auto &g=model.current(f.a),&h=model.current(f.b);
        if(g.mixed+h.mixed+model.mixed(f.link.first)+model.mixed(f.link.second)<2)return string("not_mixed");
        if(!incoming[map[f.a].component]&&!incoming[map[f.b].component])return string("no_claim");
        int ai=map[f.a].frame;
        auto unit=compose(map[f.a].local,compose(f.pose,inverse(map[f.b].local)));
        auto to=ai==u?unit:inverse(unit);
        auto box=work.frames[u].bounds;box.include(work.frames[v].bounds.moved(to));
        if(box.area()>900000000.)return string("too_wide");
        depth=std::max(map[u].depth,map[v].depth)+1;
        if(busy[u])depth=std::max(work.frames[u].depth,depth);
        Proposal p;p.a=f.a;p.b=f.b;p.relative=f.pose;
        p.links.push_back(f.link);
        auto result=work.apply(p,u,v,depth);
        if(result=="joined"){
            busy[u]=1;busy[v]=2;
            work.accepted.push_back(int(decisions.size()));
            decisions.push_back(std::move(p));
        }
        return result;
    };
    int installed=0;
    if(relay){
        // An arriving group can be the anchor at the next depth only.
        // A frame can receive several distinct donors in a single round.
        vector<uint8_t> live=good;
        vector<string> state(candidates.size(),"unreached");
        for(int round=1;round<=6;round++){
            auto ready=live;
            vector<uint8_t> free(map.size());
            int direct=0,through=0;
            for(int i=0;i<int(map.size());i++)
                free[i]=work.frame[i]==i&&work.frames[i].depth<round&&busy[i]!=2;
            for(size_t i=0;i<candidates.size();i++){
                const auto &f=candidates[i];
                if(state[i]!="unreached")continue;
                if(f.second<0){state[i]="unconfirmed";continue;}
                int x=map[f.a].component,y=map[f.b].component;
                if(ready[x]&&ready[y]){state[i]="already_large";continue;}
                int a=f.a,b=f.b;
                if(ready[y]||(!ready[x]&&map[b].frame==f.receiver)){std::swap(a,b);std::swap(x,y);}
                int u=work.frame[a],v=work.frame[b];
                if(u==v||busy[v]||busy[u]==2)continue;
                if(!free[u]||!free[v])continue;
                auto &gx=model.current(a),&gy=model.current(b);
                if(!ready[x]&&(busy[u]||gx.pixels+gy.pixels<250000))continue;
                if(ready[x]&&!incoming[y])continue;
                if(!ready[x]&&!incoming[x]&&!incoming[y])continue;
                if(gx.mixed+gy.mixed+model.mixed(f.link.first)+model.mixed(f.link.second)<2){
                    state[i]="not_mixed";continue;
                }
                auto &m=c.matches[f.second];
                auto aa=c.coast.boundary[m.first],bb=c.coast.boundary[m.second];
                if(work.unavailable[m.first]||work.unavailable[m.second]||
                   !vacant_span(c.sheet,c.solid,work.geometry,aa,bb)){
                    state[i]="blocked_support";continue;
                }
                auto unit=compose(work.local[f.a],compose(f.pose,inverse(work.local[f.b])));
                auto to=work.frame[f.a]==u?unit:inverse(unit);
                auto box=work.frames[u].bounds;box.include(work.frames[v].bounds.moved(to));
                if(box.area()>900000000.){state[i]="too_wide";continue;}
                Proposal p;p.a=f.a;p.b=f.b;p.relative=f.pose;p.links.push_back(f.link);
                state[i]=work.apply(p,u,v,round);
                if(state[i]!="joined")continue;
                if(ready[x]&&!good[x])through++;else direct++;
                live[x]=live[y]=1;busy[u]=1;busy[v]=2;
                work.accepted.push_back(int(decisions.size()));
                decisions.push_back(std::move(p));installed++;
                out<<f.a<<','<<f.b<<','<<u<<','<<v<<','<<f.key<<','<<f.second<<','<<f.span<<','
                   <<f.error<<','<<f.corroborated<<','<<round<<",joined\n";
            }
            std::cout<<"round "<<round<<" groups "<<direct<<" through earlier arrivals "<<through<<" at "<<seconds()<<" s"<<std::endl;
        }
        for(size_t i=0;i<candidates.size();i++)if(state[i]!="joined"){
            auto &f=candidates[i];
            out<<f.a<<','<<f.b<<','<<f.receiver<<','<<f.donor<<','<<f.key<<','<<f.second<<','<<f.span<<','
               <<f.error<<','<<f.corroborated<<",0,"<<state[i]<<'\n';
        }
    }else for(auto &f:candidates){
        int depth=0;
        auto verdict=install(f,depth);
        installed+=verdict=="joined";
        out<<f.a<<','<<f.b<<','<<f.receiver<<','<<f.donor<<','<<f.key<<','<<f.second<<','<<f.span<<','
           <<f.error<<','<<f.corroborated<<','<<depth<<','<<verdict<<'\n';
    }
    out.close();check(out.good(),"failed group ledger");
    // Keep the previous pages for all disconnected material that was
    // considered but never used, even when its old representative moved.
    vector<int> restored(map.size(),-1),pre(map.size());
    for(int i=0;i<int(map.size());i++)if(!busy[map[i].frame]){
        int f=original[i].frame;
        if(restored[f]<0||i==f)restored[f]=i;
    }
    for(int i=0;i<int(map.size());i++){
        if(!busy[map[i].frame]){
            int f=restored[original[i].frame];work.frame[i]=f;
            work.frames[f].depth=original[i].depth;pre[i]=f;
        }else pre[i]=map[i].frame;
    }
    save_data(dest/"pre_frames.i32",pre);
    summarize_stitch(dest,work,decisions,credits,initial,true);
    std::cout<<"whole groups joined "<<installed<<" at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
