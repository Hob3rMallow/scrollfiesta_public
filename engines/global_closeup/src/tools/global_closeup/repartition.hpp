#pragma once
#include "packing.hpp"
#include <queue>

namespace gc {
// A contact may connect the opposite side of a donor to a different
// receiver. Reserve vertices rather than assigning an entire section to
// one recipient. Distinct portions never share an output vertex. Rejected
// suggestions are harmless because the stitcher remaps the original scans
// and recomputes connectivity on the combined, trimmed geometry.
inline void ContourPacking::extend(const fs::path &dest,int links,const std::unordered_map<int,int> &depth,
                                   vector<Portion> &selected,const Keys &filter,bool replay,const Keys &seeds){
    struct Arc {
        double weight;
        int index,donor;
    };
    struct Choice {
        double weight;
        int index,donor,from,level;
        bool measured=false;
        bool operator<(const Choice &q)const{
            if(weight!=q.weight)return weight<q.weight;
            return std::tie(index,donor,from,level)>std::tie(q.index,q.donor,q.from,q.level);
        }
    };
    const int n=int(c.parts.size());
    auto original=[&](int i){return depth.at(sheet.sections[slot(i)].id);};
    vector<vector<Arc>> routes(n);
    vector<int> used_by(n),level(n);
    vector<double> allocated(n);
    vector<vector<uint8_t>> reserved(sheet.sections.size());
    vector<int> actual;
    vector<uint8_t> active(n);
    Keys used=seeds;
    for(auto [i,b]:seeds){
        auto &p=engine.proposals.at(i);int a=b==p.a?p.b:p.a;
        active[a]=active[b]=1;
    }
    // An unsuccessful hypothesis in the seed search has no right to
    // occupy a vertex or to consume a receiving slot.
    for(auto it=positioned.begin();it!=positioned.end();){
        if(!active[it->first])it=positioned.erase(it);
        else ++it;
    }
    groups.clear();
    std::fill(roles.begin(),roles.end(),uint8_t(0));
    auto reserve=[&](int id,const Contour &part,bool put){
        auto &mask=reserved[slot(id)];
        if(mask.empty())mask.resize(part.moving.size());
        check(mask.size()==part.moving.size(),"wrong reservation size");
        for(size_t j=0;j<mask.size();j++)if(part.moving[j]){
            if(bool(mask[j])==put)throw std::runtime_error("reused portion of donor");
            mask[j]=put;
        }
        used_by[id]+=put?1:-1;
        auto &role=roles[slot(id)];
        if(put)role=2;
        else if(std::find(mask.begin(),mask.end(),uint8_t(1))==mask.end())role=0;
    };
    auto name=[&](int k){return k<n?k:actual.at(k-n);};
    for(int k=0;k<n;k++)level[k]=original(k);
    for(auto &[key,s]:positioned){
        if(s.contour){
            reserve(key,*s.contour,true);
            for(auto &r:s.contour->tree.runs)allocated[key]+=r.bounds().area()*(r.missing<0?1.:.5);
            level[key]=std::max(level[key],original(s.root))+1;
        }else{
            roles[slot(key)]=1;
            allocated[key]=double(c.parts[key].pixels);
        }
        groups[s.root].push_back(key);
    }
    auto seat_root=[&](int i){
        check(!positioned.count(i)&&!groups.count(i),"duplicate packing root");
        positioned.emplace(i,Seat{i,{},nullptr});groups[i].push_back(i);
        roles[slot(i)]=1;
    };
    for(int i=0;i<n;i++)if(c.parts[i].pixels>=250000&&original(i)<6&&!positioned.count(i)&&
                                roles[slot(i)]!=2&&!groups.count(i))seat_root(i);
    // Rank paths from long locally consistent seams. The priority only
    // orders trials, never substitutes for a supported physical join.
    for(int i=0;i<int(engine.proposals.size());i++){
        auto &p=engine.proposals[i];
        if(int(p.links.size())<links||(!preserve&&p.span<6)||slot(p.a)==slot(p.b)||
           std::max(original(p.a),original(p.b))>=6)continue;
        for(int b:{p.a,p.b}){
            int a=b==p.a?p.b:p.a;
            double area=double(c.parts[b].pixels);
            if(area<256||area>=250000||roles[slot(b)]==1||used.count({i,b}))continue;
            double credit=engine.credits[b],quality=0;
            for(auto &link:p.links)quality+=link.quality;
            double span=std::min(80.,p.span);
            double score=std::sqrt(area*(credit+area*.12))*std::sqrt(span)*quality/
                         (p.links.size()*std::sqrt(1.+6./p.links.size()));
            routes[a].push_back({score,i,b});
        }
    }
    std::ofstream log(dest/"repartition.csv");
    log<<"root,anchor,donor,proposal,portions,level,support,span,moved,cut,verdict\n";
    u64 attempts=0,automatic=0,secondary=0,clusters=0,undone=0,carried=0;
    struct Placement {Portion cut;int seat;};
    vector<Placement> work;
    using Heap=std::priority_queue<Choice>;
    auto offer=[&](Heap &heap,int seat){
        int a=name(seat);
        if(level[seat]>=6)return;
        for(auto edge:routes[a]){
            int b=edge.donor;
            double area=double(c.parts[b].pixels);
            if(roles[slot(b)]==1||used_by[b]>=5||area-allocated[b]<256)continue;
            auto weight=edge.weight*std::max(0.,1.-allocated[b]/area)/(1+.12*level[seat]);
            heap.push({weight,edge.index,b,seat,1+std::max(level[seat],original(b))});
        }
    };
    auto add=[&](Choice q,int avoid,Heap &heap)->double{
        int a=name(q.from),b=q.donor;
        if(roles[slot(b)]==1||used_by[b]>=5||double(c.parts[b].pixels)-allocated[b]<256||
           used.count({q.index,b})||b==avoid)return 0;
        auto &parent=positioned.at(q.from);int root=parent.root;
        auto &panel=groups.at(root);
        auto &p=engine.proposals[q.index];
        Pose t=compose(parent.pose,b==p.b?p.relative:inverse(p.relative));
        vector<NeighbourShape> occupied;
        for(int k:panel)if(k!=q.from){
            Pose inv=compose(inverse(t),positioned.at(k).pose);
            if(shape(k).box().moved(inv).overlaps(engine.trees[b].box()))occupied.push_back({&shape(k),inv});
        }
        auto moved=std::make_unique<Contour>();
        SplitPiece donor(sheet,c,engine.trees,engine.matches,b);
        auto &mask=reserved[slot(b)];
        auto cut=donor.fit(p,q.index,true,&engine.touching[engine.locks[a]],&occupied,
                           parent.contour.get(),moved.get(),mask.empty()?nullptr:&mask,links);
        bool enough=admissible(cut,links,false);
        // A split along two copies of a boundary loses no triangles.
        // The area of a sacrificial band in the old clipping solver
        // is not an area penalty for this placement. Existing mains
        // retain the separate conservative limits in admissible().
        if(preserve&&c.parts[b].pixels<250000&&cut.verdict=="measured"&&
           cut.support>=links&&cut.span>=6&&cut.moved>=256&&!cut.corners.empty())enough=true;
        // A complete island can extend a prospective tree without a
        // boundary split. Reserve the whole footprint while exploring its
        // far side. A corner lock to an unplaced island rules this out.
        bool whole=preserve&&cut.verdict=="measured"&&cut.excluded.empty()&&
                   cut.support>=links&&cut.span>=6&&cut.moved>=256&&!used_by[b]&&
                   engine.touching[engine.locks[b]].size()==1;
        if(whole){
            cut.moved=double(c.parts[b].pixels);
            enough=true;
        }
        if(!enough&&cut.verdict=="measured"&&cut.support>=links&&cut.span>=6&&cut.moved>=256&&
           cut.cut>0&&cut.cut<=std::min(5200.,.13*cut.moved)){
            double credit=engine.credits[b]*std::min(1.,cut.moved/c.parts[b].pixels);
            enough=credit>=4*(cut.cut+cut.observed);
        }
        log<<root<<','<<a<<','<<b<<','<<q.index<<','<<used_by[b]<<','<<q.level<<','<<cut.support<<','
           <<cut.span<<','<<cut.moved<<','<<cut.cut<<','<<(whole?"whole":enough?"candidate":cut.verdict)<<'\n';
        if(++attempts%4096==0)std::cout<<"evaluated "<<attempts<<" alternative contours, proposed "<<automatic
             <<" including "<<secondary<<" remainders at "<<seconds()<<" s"<<std::endl;
        if(!enough)return 0;
        // The first ranking assumes the whole remaining donor can be
        // placed. A long seam can in fact expose only a tiny sliver.
        // Requeue it once at the measured share before reserving vertices.
        // Refit on extraction because the page may have gained neighbours.
        if(exact&&!q.measured&&!heap.empty()){
            auto free=std::max(1.,double(c.parts[b].pixels)-allocated[b]);
            double fraction=std::min(1.,cut.moved/free);
            double score=q.weight*fraction;
            if(score<heap.top().weight){
                q.measured=true;q.weight=score;heap.push(q);return 0;
            }
        }
        int key=n+int(actual.size());
        actual.push_back(b);level.push_back(q.level);
        used.emplace(q.index,b);
        reserve(b,*moved,true);
        positioned.emplace(key,Seat{root,t,std::move(moved)});panel.push_back(key);
        allocated[b]+=cut.moved;
        work.push_back({std::move(cut),key});
        return work.back().cut.moved;
    };
    auto commit=[&](){
        for(auto &x:work){
            auto &p=x.cut;
            // Whole placements do not own a split, and cannot receive
            // independent credit. Stitch them again from the measured rims.
            if(p.excluded.empty()){carried++;continue;}
            secondary+=used_by[p.id]>1;
            if(!replay||filter.count({p.index,p.id}))selected.push_back(std::move(p));
            automatic++;
        }
        work.clear();
    };
    auto undo=[&](int root){
        for(auto &x:work){
            auto &cut=x.cut;
            used.erase({cut.index,cut.id});
            reserve(cut.id,*positioned.at(x.seat).contour,false);
            allocated[cut.id]-=cut.moved;
            positioned.erase(x.seat);
        }
        level.resize(level.size()-work.size());actual.resize(actual.size()-work.size());
        work.clear();positioned.erase(root);groups.erase(root);roles[slot(root)]=0;
        undone++;
    };
    Heap pending;
    for(auto &[key,s]:positioned)offer(pending,key);
    while(!pending.empty()){
        Choice q=pending.top();pending.pop();
        if(add(q,-1,pending)>0)offer(pending,work.back().seat);
    }
    commit();
    // Grow a new tree from a remaining subthreshold island. If the union
    // cannot reach the limit, return every reserved face to the search.
    vector<int> roots;
    for(int i=0;i<n;i++)if(!roles[slot(i)]&&!groups.count(i)&&!routes[i].empty()&&
                          c.parts[i].pixels>=2000)roots.push_back(i);
    std::sort(roots.begin(),roots.end(),[&](int a,int b){
        if(c.parts[a].pixels!=c.parts[b].pixels)return c.parts[a].pixels>c.parts[b].pixels;
        return a<b;
    });
    vector<int> seen(n,-1);
    for(int root:roots){
        if(roles[slot(root)]||groups.count(root))continue;
        // An optimistic reachability count avoids building trees in
        // isolated neighbourhoods that could never meet the area floor.
        double budget=double(c.parts[root].pixels);
        vector<int> queue{root};seen[root]=root;
        for(size_t j=0;j<queue.size()&&budget<251000;j++)for(auto route:routes[queue[j]]){
            int b=route.donor;
            if(seen[b]==root||roles[slot(b)]==1)continue;
            seen[b]=root;queue.push_back(b);
            budget+=std::max(0.,c.parts[b].pixels-allocated[b]);
        }
        if(budget<251000)continue;
        seat_root(root);
        Heap search;offer(search,root);
        double pixels=double(c.parts[root].pixels);
        while(!search.empty()&&work.size()<64){
            Choice q=search.top();search.pop();
            double gain=add(q,root,search);
            if(gain>0){
                pixels+=gain;offer(search,work.back().seat);
                if(pixels>340000&&work.size()>20)break;
            }
        }
        if(pixels>=251000){commit();clusters++;}
        else undo(root);
    }
    log.close();check(log.good(),"incomplete repartition audit");
    std::cout<<"considered "<<attempts<<" cuts, selected "<<automatic<<" including "<<secondary
             <<" remainders, "<<carried<<" whole steps, "<<clusters<<" tentative clusters, reverted "<<undone<<" at "
             <<seconds()<<" s"<<std::endl;
}
} // namespace gc
