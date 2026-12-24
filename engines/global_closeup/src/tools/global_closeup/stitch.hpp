#pragma once
#include "bridge.hpp"

namespace gc {
// A shared vertex constrains UV motion but confers no edge connectivity.
// Keep two independent partitions. The second one alone determines eligibility.
struct Disjoint {
    vector<int> parent;
    explicit Disjoint(size_t n):parent(n,-1){}
    int find(int k){
        while(parent[k]>=0){int p=parent[k];if(parent[p]>=0)parent[k]=parent[p];k=p;}
        return k;
    }
    int combine(int i,int j){
        int a=find(i),b=find(j);if(a==b)return a;
        if(parent[b]<parent[a])std::swap(a,b);
        parent[a]+=parent[b];parent[b]=a;return a;
    }
};
struct Entitlement {
    int strip,pixels;
    vector<int> candidates;
};
inline vector<Entitlement> entitlements(const fs::path &dir){
    std::ifstream input(dir/"claims.csv");string line;
    check(bool(std::getline(input,line)),"no validated old-pixel ledger");
    vector<Entitlement> result;
    while(std::getline(input,line)){
        std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);
        Entitlement e;check(bool(row>>e.strip>>e.pixels)&&e.pixels>0,"invalid claim");
        int id;while(row>>id)e.candidates.push_back(id);
        check(row.eof()&&!e.candidates.empty(),"malformed claim");
        result.push_back(std::move(e));
    }
    return result;
}
inline vector<Proposal> read_proposals(const fs::path &dir,const char *name="proposals.bin"){
    vector<Proposal> proposals;std::ifstream input(dir/name,std::ios::binary);
    check(input.good(),"no accepted proposals");
    while(input.peek()!=EOF){
        LinkRecord r;read(input,&r,1);
        check(r.a<r.b&&r.a>=0&&r.n>0&&r.n<100000000&&std::abs(r.relative.c*r.relative.c+
              r.relative.s*r.relative.s-1)<1.e-7,"invalid proposal");
        auto &q=proposals.emplace_back();
        q.a=r.a;q.b=r.b;q.relative=r.relative;q.witnesses=r.witnesses;q.confirmed=r.confirmed;
        // A negative witness count tags a contour-only pivot. Keep
        // ordinary proposal files byte-compatible. Never read a deferred
        // proposal as an unrestricted whole-island bridge.
        if(r.witnesses<0){
            check((string(name)=="pivots.bin"||string(name)=="rim_candidates.bin")&&r.witnesses>INT32_MIN&&r.confirmed>=2&&
                  -r.witnesses>=r.confirmed&&r.span>=6.&&r.rms<=.95&&r.n>=2,"invalid contour-only proposal");
            q.portion=true;q.witnesses=-r.witnesses;
        }
        q.span=r.span;q.confidence=r.confidence;q.rms=r.rms;
        q.links.resize(size_t(r.n));read(input,q.links.data(),q.links.size());q.verdict="queued";
    }
    check(input.eof(),"proposal read");
    return proposals;
}
struct Frame {
    vector<int> components;
    vector<plane::Polygon> added;
    plane::Box bounds;
    u64 pixels=0;
    int depth=0;
};
struct SurfaceGroup {
    u64 pixels=0,credit=0,mixed=0;
    bool qualifies()const{return pixels>=250000 && mixed>=2;}
};
struct PhysicalPieceSet {
    const OutputMesh &sheet;
    const Coast &coast;
    Disjoint joined;
    vector<SurfaceGroup> groups;
    vector<int> vertex;
    vector<int> locked;
    explicit PhysicalPieceSet(const OutputMesh &d,const Coast &c,const vector<Entitlement> &credits)
        :sheet(d),coast(c),joined(c.parts.size()),groups(c.parts.size()),vertex(d.m.nv,-1),locked(c.parts.size()){
        Disjoint touch(c.parts.size());
        check(c.labels.size()==d.m.nf,"missing island labels");
        for(size_t i=0;i<c.parts.size();i++)groups[i].pixels=c.parts[i].pixels;
        for(auto &e:credits)groups.at(e.candidates.front()).credit+=e.pixels;
        for(size_t j=0;j<d.m.nf;j++){
            int island=c.labels[j];auto *f=d.m.faces+3*j;
            for(int k=0;k<3;k++){
                int &old=vertex[f[k]];
                if(old<0)old=island;
                else if(old!=island)touch.combine(old,island);
            }
            groups[island].mixed+=mixed({f[0],f[1],f[2]});
        }
        for(int i=0;i<int(c.parts.size());i++)locked[i]=touch.find(i);
    }
    bool mixed(Face f)const{
        auto id=[&](int v){return sheet.region[sheet.chart[v]];};
        return id(f.a)!=id(f.b)||id(f.a)!=id(f.c);
    }
    SurfaceGroup &current(int i){return groups[joined.find(i)];}
    void attach(const Proposal &p){
        int a=joined.find(p.a),b=joined.find(p.b);
        check(a!=b,"cyclic seam");
        auto total=groups[a];
        total.pixels+=groups[b].pixels;total.credit+=groups[b].credit;total.mixed+=groups[b].mixed;
        for(auto &link:p.links)total.mixed+=mixed(link.first)+mixed(link.second);
        groups[joined.combine(a,b)]=total;
    }
    u64 credit(const vector<Entitlement> &items){
        u64 sum=0;
        for(auto &r:items)for(int j:r.candidates)if(current(j).qualifies()){
            sum+=r.pixels;break;
        }
        return sum;
    }
};
struct Stitcher {
    const BridgeContext &context;
    PhysicalPieceSet &model;
    vector<int> frame;
    vector<Pose> local;
    vector<Frame> frames;
    vector<uint8_t> unavailable;
    Added geometry;
    vector<Joint> seams;
    vector<int> accepted;
    size_t regrouped=0;
    explicit Stitcher(const BridgeContext &c,PhysicalPieceSet &m,const fs::path &base)
        :context(c),model(m),frame(m.locked),local(frame.size()),frames(frame.size()),
         unavailable(c.coast.boundary.size()),geometry{c.sheet,{}}{
        std::unordered_map<int,int> depth;
        std::ifstream poses(base/"active"/"placements.csv");string line;
        check(bool(std::getline(poses,line)),"need a depth-tracked assembly");
        while(std::getline(poses,line)){
            int level=std::stoi(line.substr(line.rfind(',')+1));
            auto k=line.find(',');int section=std::stoi(line.substr(k+1));
            auto it=depth.emplace(section,level);
            check(it.first->second==level&&level>=0&&level<=6,"conflicting depth");
        }
        for(int i=0;i<int(frame.size());i++){
            auto &f=frames[frame[i]];f.components.push_back(i);
            f.pixels+=c.piece(i).pixels;
            f.bounds.include(c.trees[i].box());
            f.depth=depth.at(c.sheet.sections[c.piece(i).section].id);
        }
    }
    bool intersects(const Frame &u,const Frame &v,Pose t,int skip_a,int skip_b)const{
        if(!u.bounds.overlaps(v.bounds.moved(t)))return false;
        auto &trees=context.trees;
        for(int i:u.components){
            auto j_to_i=compose(inverse(local[i]),t);
            if(!trees[i].box().overlaps(v.bounds.moved(j_to_i)))continue;
            for(int j:v.components){
                if((i==skip_a&&j==skip_b)||(i==skip_b&&j==skip_a))continue;
                if(trees[i].intersects(trees[j],compose(j_to_i,local[j])))return true;
            }
            for(auto &poly:v.added)if(trees[i].collides(poly.moved(j_to_i)))return true;
        }
        for(auto &old:u.added){
            auto q=old.moved(inverse(t));
            for(auto &other:v.added)if(q.intersects(other))return true;
            for(int j:v.components)if(trees[j].collides(q.moved(inverse(local[j]))))return true;
        }
        return false;
    }
    bool blocked(const Frame &f,const plane::Polygon &q,int a,int b)const{
        if(!f.bounds.overlaps(q.box()))return false;
        for(auto &old:f.added)if(old.intersects(q))return true;
        for(int i:f.components)if(i!=a&&i!=b&&context.trees[i].collides(q.moved(inverse(local[i]))))return true;
        return false;
    }
    string apply(Proposal &p,int receiver,int donor,int round,bool whole_mains=false,bool expanded=false){
        auto &u=frames[receiver];auto &v=frames[donor];
        bool internal=receiver==donor;
        Pose b_to_a=compose(local[p.a],compose(p.relative,inverse(local[p.b])));
        Pose t=receiver==frame[p.a]?b_to_a:inverse(b_to_a);
        if(internal){
            if(std::hypot(t.tx,t.ty)>1.e-6||std::abs(t.s)>1.e-8||t.c<0)return "different_placement";
        }else if(intersects(u,v,t,p.a,p.b))return "assembly_uv";
        Pose first=receiver==frame[p.a]?local[p.a]:compose(t,local[p.a]);
        vector<plane::Polygon> pending;
        vector<Joint> accepted_here;
        Added provisional{context.sheet,{}};
        for(auto &link:p.links){
            auto &match=context.matches[link.match];
            if(unavailable[match.first]||unavailable[match.second])continue;
            auto a=context.coast.boundary[match.first],b=context.coast.boundary[match.second];
            check(a.component==p.a&&b.component==p.b&&context.evidence[link.match].clear(),"invalid seam endpoints");
            if(geometry.collides(link.first)||geometry.collides(link.second))continue;
            // A saved proposal is evidence, never a geometry reservation.
            // Check retained faces and this batch too, in publication order.
            auto s=face_geometry(context.sheet,link.first),r=face_geometry(context.sheet,link.second);
            if(context.solid.collides(s)||context.solid.collides(r)||duplicate(r,s)||
               provisional.collides(link.first)||provisional.collides(link.second))continue;
            auto x=context.triangle(link.first,a,b,p.relative);
            auto y=context.triangle(link.second,a,b,p.relative);
            // Cached proposals can have passed a single-precision check.
            // Test both triangles before reserving either one, with a
            // small margin for the final translation into page coordinates.
            if(BridgeContext::distortion(s,x)>.0999999||BridgeContext::distortion(r,y)>.0999999)continue;
            x=x.moved(first);y=y.moved(first);
            if(blocked(u,x,p.a,p.b)||blocked(u,y,p.a,p.b))continue;
            if(!internal&&(blocked(v,x.moved(inverse(t)),p.a,p.b)||blocked(v,y.moved(inverse(t)),p.a,p.b)))continue;
            pending.push_back(x);pending.push_back(y);accepted_here.push_back(link);
            provisional.add(link.first);provisional.add(link.second);
        }
        if(accepted_here.empty())return "occupied_seam";
        if(whole_mains){
            if(internal||accepted_here.size()<(expanded?2u:4u))return "short_main_contact";
            // Confirm the span on the installed, still-free subset on
            // both sides. Occupied matches may not supply the baseline.
            bool long_enough=false;
            for(size_t i=0;i<accepted_here.size()&&!long_enough;i++){
                auto x=context.observation(accepted_here[i].match);
                for(size_t j=0;j<i;j++){
                    auto y=context.observation(accepted_here[j].match);
                    if(std::min(norm2(x.a-y.a),norm2(x.b-y.b))>=(expanded?36.:144.)){long_enough=true;break;}
                }
            }
            if(!long_enough)return "short_main_span";
        }
        if(!internal){
            for(int i:v.components){
                frame[i]=receiver;local[i]=compose(t,local[i]);u.components.push_back(i);
            }
            for(auto &q:v.added)u.added.push_back(q.moved(t));
            u.bounds.include(v.bounds.moved(t));u.pixels+=v.pixels;
            v=Frame{};
        }
        u.depth=round;
        for(auto &q:pending){u.added.push_back(q);u.bounds.include(q.box());}
        p.links.swap(accepted_here);
        for(auto &link:p.links){
            auto &match=context.matches[link.match];
            unavailable[match.first]=unavailable[match.second]=1;
            geometry.add(link.first);geometry.add(link.second);
            seams.push_back(link);
        }
        model.attach(p);
        return "joined";
    }
    // Retain the original page for islands that have never moved. This
    // is a layout operation only. It never combines physical components,
    // changes the area test, or creates a seam. Where a new neighbour
    // now fills the old location, keep a separate page for the remainder.
    void restore_pages(bool wide=false){
        vector<vector<int>> bundles(context.sheet.sections.size());
        for(int i=0;i<int(frames.size());i++)if(!frames[i].components.empty()){
            auto &t=local[i];
            check(frame[i]==i&&t.c==1&&t.s==0&&t.tx==0&&t.ty==0,"moved frame origin");
            bundles[context.piece(i).section].push_back(i);
        }
        for(auto &bundle:bundles)if(bundle.size()>1){
            auto best=*std::max_element(bundle.begin(),bundle.end(),[&](int a,int b){
                return frames[a].pixels<frames[b].pixels;
            });
            int remainder=-1;
            for(int k:bundle){
                auto &v=frames[k];
                if(k==best||!v.added.empty())continue;
                auto &u=frames[best];bool blocked=false;
                for(int j:v.components){
                    auto &tree=context.trees[j];
                    for(int i:u.components){
                        auto &t=local[i];
                        if(context.piece(i).section==context.piece(j).section&&
                           t.c==1&&t.s==0&&t.tx==0&&t.ty==0)continue;
                        if(tree.intersects(context.trees[i],t)){blocked=true;break;}
                    }
                    for(auto &q:u.added)if(tree.collides(q)){blocked=true;break;}
                    if(blocked)break;
                }
                if(blocked&&remainder<0){remainder=k;continue;}
                int holder=blocked?remainder:best;
                auto &f=frames[holder];
                auto box=f.bounds;box.include(v.bounds);
                if(box.area()>(wide?1450000000.:900000000.))continue;
                for(int i:v.components){frame[i]=holder;f.components.push_back(i);}
                f.bounds=box;f.pixels+=v.pixels;f.depth=std::max(f.depth,v.depth);
                v=Frame{};regrouped++;
            }
        }
    }
};

// All choices in a round refer to the same pre-round frames. A receiver may
// accept several independent neighbours, but a donor cannot also receive or
// relay an attachment until the next round. A consumed edge never reappears.
enum class Order { direct,reserved,fronts,trees,retry,three,four,capacity,frontier };
struct ScheduledJoin {int index,receiver,donor,round;};
inline void schedule(Stitcher &work,vector<Proposal> &choices,const vector<Entitlement> &credits,
                     const fs::path &dest,Order policy,const vector<double> &missed,bool record,
                     vector<ScheduledJoin> *replay=nullptr){
    auto &group=work.model;auto &frames=work.frames;
    auto &frame=work.frame;
    const auto hints=partition_poses(dest.parent_path());
    vector<uint8_t> nominated(choices.size());
    for(size_t j=0;j<choices.size();j++){
        auto &p=choices[j];
        auto it=hints.find(edge_key(p.a,p.b));
        if(it==hints.end()||p.links.size()<2)continue;
        const auto &t=it->second;
        nominated[j]=std::abs(t.c-p.relative.c)+std::abs(t.s-p.relative.s)+
                     std::abs(t.tx-p.relative.tx)+std::abs(t.ty-p.relative.ty)<1.e-9;
    }
    std::ofstream log;
    if(record){
        log.open(dest/"decisions.csv");
        log<<"round,a,b,receiver,donor,left_pixels,right_pixels,witnesses,confirmed,joints,confidence,verdict\n";
    }
    for(int round=1;round<=6;round++){
        struct Offer {int index,x,y;double reward,score;};
        vector<Offer> offers;
        // An unqualified pair can help immediately when another small
        // neighbour can bring it over the line. Rebuild the neighbourhood
        // after each round: two alternative fits to a single island are
        // only one possible source of material.
        vector<u64> potential;
        if(policy==Order::capacity||policy==Order::frontier){
            potential.assign(group.groups.size(),0);
            std::unordered_set<u64> seen;
            for(auto &p:choices){
                if(p.verdict!="queued")continue;
                int a=group.joined.find(p.a),b=group.joined.find(p.b);
                if(a==b||!seen.insert(edge_key(a,b)).second)continue;
                potential[a]+=group.groups[b].pixels;
                potential[b]+=group.groups[a].pixels;
            }
        }
        for(int j=0;j<int(choices.size());j++){
            auto &p=choices[j];if(p.verdict!="queued")continue;
            int x=frame[p.a],y=frame[p.b];
            if(frames[x].depth>=round||frames[y].depth>=round)continue;
            if(group.joined.find(p.a)==group.joined.find(p.b)){p.verdict="already_joined";continue;}
            auto a=group.current(p.a),b=group.current(p.b);
            // Prefer a true promotion, then a prospect of reaching another
            // fragment. Do not spend the strongest evidence on large-to-large
            // mergers that recover no additional tray material.
            bool both=a.pixels>=250000&&b.pixels>=250000;
            if(both&&p.links.size()<3){p.verdict="thin_main_join";continue;}
            double benefit=(a.qualifies()?0:double(a.credit))+(b.qualifies()?0:double(b.credit));
            double reward=a.pixels+b.pixels>=250000?benefit:0.;
            if(!reward&&!both)reward=.025*benefit;
            // Prefer the measured pose for which space was reserved.
            // Keep an alternative in the queue if the panel is occupied.
            if(nominated[j])reward*=policy==Order::reserved?8.:1.25;
            // Try both growth directions. Rigid placements that are safe
            // separately can compete for space in a larger assembled page.
            if(policy==Order::fronts&&round<3&&a.pixels+b.pixels<250000)continue;
            if(policy==Order::three&&round<=3&&a.pixels+b.pixels<250000)continue;
            if(policy==Order::four&&round<=4&&a.pixels+b.pixels<250000)continue;
            if(!potential.empty()&&a.pixels+b.pixels<250000){
                auto x_total=a.pixels+potential[group.joined.find(p.a)];
                auto y_total=b.pixels+potential[group.joined.find(p.b)];
                if(policy==Order::frontier){
                    // Allow a small cluster to grow while keeping paths to
                    // qualifying neighbours available for the next round.
                    if(round<5 && (x_total>=250000||y_total>=250000))continue;
                }else{
                    // Try the opposite strategy. Favour a subthreshold group
                    // with enough neighbours for a promotion in this round.
                    if(round<3&&std::max(x_total,y_total)<250000)continue;
                    reward*=std::min(1.,double(std::max(x_total,y_total))/250000.);
                }
            }
            if(policy==Order::trees&&nominated[j]&&std::max(a.pixels,b.pixels)<250000)
                reward=std::max(reward,benefit*1.5);
            if(policy==Order::retry&&benefit>0)reward+=missed[j];
            if(policy!=Order::direct&&both&&benefit==0&&round<6)continue;
            double score=p.confidence*std::sqrt(std::min({double(a.pixels),double(b.pixels),50000.}));
            offers.push_back({j,x,y,reward,score});
        }
        std::sort(offers.begin(),offers.end(),[](const Offer &x,const Offer &y){
            double a=x.reward*std::log2(x.score+2),b=y.reward*std::log2(y.score+2);
            if(a!=b)return a>b;
            if(x.score!=y.score)return x.score>y.score;
            return x.index<y.index;
        });
        vector<uint8_t> busy(frames.size());
        int joins=0,declined=0;
        for(auto &o:offers){
            auto &p=choices[o.index];int a=o.x,b=o.y;
            if(busy[a]==2||busy[b]==2||(a!=b&&busy[a]&&busy[b]))continue;
            if(group.joined.find(p.a)==group.joined.find(p.b)){p.verdict="already_joined";continue;}
            if(busy[b]||(!busy[a]&&frames[b].pixels>frames[a].pixels))std::swap(a,b);
            u64 x=group.current(p.a).pixels,y=group.current(p.b).pixels;
            p.verdict=work.apply(p,a,b,round);
            if(record)log<<round<<','<<p.a<<','<<p.b<<','<<a<<','<<b<<','<<x<<','<<y<<','<<p.witnesses<<','
               <<p.confirmed<<','<<p.links.size()<<','<<p.confidence<<','<<p.verdict<<'\n';
            if(p.verdict!="joined"){declined++;continue;}
            if(replay)replay->push_back({o.index,a,b,round});
            busy[a]=1;if(a!=b)busy[b]=2;
            work.accepted.push_back(o.index);++joins;
        }
        if(record)std::cout<<"round "<<round<<" offers "<<offers.size()<<" accepted "<<joins<<" declined "<<declined
                 <<" total "<<work.accepted.size()<<" historical "<<group.credit(credits)
                 <<" at "<<seconds()<<" s"<<std::endl;
    }
    if(record){log.close();check(log.good(),"incomplete decisions");}
}

// Each ordering starts with the exact original islands, depth ledger, and
// empty edge reservations. No geometry, transform, depth or recovery credit
// from a trial can enter another one. Only the decision order is selected.
inline Order select_order(const fs::path &base,const fs::path &dir,const fs::path &dest,
                          const BridgeContext &context,PhysicalPieceSet &model,
                          const vector<Proposal> &choices,const vector<Entitlement> &credits,
                          vector<double> &missed,u64 &expected){
    if(partition_poses(dir).empty())return Order::direct;
    const auto initial=model.groups;
    auto clear=[&](){
        model.groups=initial;
        std::fill(model.joined.parent.begin(),model.joined.parent.end(),-1);
    };
    std::ofstream log(dest/"join_orders.csv");
    log<<"order,connected_credit,joined,joints\n";
    Order best=Order::direct;
    missed.assign(choices.size(),0.);
    for(auto [policy,name]:{std::pair{Order::direct,"direct"},std::pair{Order::reserved,"reserved"},
                            std::pair{Order::fronts,"fronts"},std::pair{Order::trees,"trees"},
                            std::pair{Order::retry,"retry"},std::pair{Order::three,"three"},
                            std::pair{Order::four,"four"},std::pair{Order::capacity,"capacity"},
                            std::pair{Order::frontier,"frontier"}}){
        clear();
        Stitcher attempt(context,model,base);
        auto queue=choices;
        schedule(attempt,queue,credits,dest,policy,missed,false);
        u64 value=model.credit(credits);
        log<<name<<','<<value<<','<<attempt.accepted.size()<<','<<attempt.seams.size()<<std::endl;
        std::cout<<"order "<<name<<" connected "<<value<<" at "<<seconds()<<" s"<<std::endl;
        if(policy==Order::direct||value>expected){best=policy;expected=value;}
        if(policy!=Order::direct)continue;
        // The final alternative prioritizes contacts between two different
        // groups which together could rescue uncredited material.
        for(size_t j=0;j<choices.size();j++){
            auto &p=choices[j];
            if(model.joined.find(p.a)==model.joined.find(p.b))continue;
            auto a=model.current(p.a),b=model.current(p.b);
            if(a.pixels+b.pixels<250000)continue;
            double gain=(a.qualifies()?0.:double(a.credit))+(b.qualifies()?0.:double(b.credit));
            missed[j]=std::min(gain,125000.);
        }
    }
    clear();
    log.close();check(log.good(),"incomplete order search");
    return best;
}
struct StitchMap {
    Pose local;
    int frame,component,depth;
    int mixed;
};
struct Applied {
    int a,b;
    Joint joint;
};
inline void summarize_stitch(const fs::path &dest,Stitcher &work,vector<Proposal> &choices,
                             const vector<Entitlement> &credits,u64 original,bool inherited=false){
    auto &model=work.model;
    std::ofstream csv(dest/"placements.csv");
    csv<<"island,section,frame,component,depth,pixels,component_pixels,mixed,cos,sin,tx,ty\n"<<std::setprecision(17);
    vector<StitchMap> entries;
    u64 total=0,small=0,main_count=0,components=0,frame_count=0,largest=0;
    for(int i=0;i<int(work.frame.size());i++){
        int owner=work.frame[i],c=model.joined.find(i);
        auto &s=work.frames[owner];auto &g=model.current(i);auto t=work.local[i];
        int section=work.context.sheet.sections[work.context.piece(i).section].id;
        if(i==owner)frame_count++;
        if(i==c){
            total+=g.pixels;++components;largest=std::max(largest,g.pixels);
            if(g.pixels<250000)small+=g.pixels;else main_count++;
        }
        entries.push_back({t,owner,c,s.depth,int(g.mixed)});
        csv<<i<<','<<section<<','<<owner<<','<<c<<','<<s.depth<<','<<work.context.piece(i).pixels<<','
           <<g.pixels<<','<<g.mixed<<','<<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<'\n';
    }
    csv.close();check(csv.good(),"placement log");
    save_data(dest/"map.bin",entries);
    vector<Applied> joints;
    for(int j:work.accepted){
        auto &p=choices[j];
        for(auto &link:p.links)joints.push_back({p.a,p.b,link});
    }
    save_data(dest/"joints.bin",joints);
    std::ofstream summary(dest/"plan.json");
    summary<<"{\n  \"frames\": "<<frame_count<<", \"components\": "<<components<<", \"largest\": "<<largest
           <<", \"main_components\": "<<main_count<<",\n  \"preserved_pixels\": "<<total<<", \"tray_pixels\": "<<small
           <<", \"connected_credit\": "<<model.credit(credits)<<", \"before\": "<<original
           <<",\n  \"joined\": "<<(inherited?work.frame.size()-components:work.accepted.size())<<", \"joints\": "<<joints.size()
           <<", \"original_frames_restored\": "<<work.regrouped<<"}\n";
    summary.close();check(summary.good(),"plan summary");
}
inline void stitch(const fs::path &base,const fs::path &dir,const fs::path &dest,int threads,bool promote=false){
    check(threads>0&&threads<=64&&!fs::exists(dest/"plan.json"),"stitch settings");
    Coast coast;coast.read_files(dir);
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,coast);
    auto profiles=load<Profile>(dir/"profiles.bin");check(profiles.size()==matches.size(),"profiles");
    OutputMesh sheet;sheet.load_files(base,dir);
    auto trees=plane::build(sheet,coast,threads);Existing world(sheet);
    BridgeContext context{sheet,coast,trees,world,matches,profiles};
    auto choices=read_proposals(dir);
    auto credits=entitlements(dir);
    PhysicalPieceSet model(sheet,coast,credits);
    auto before=model.credit(credits);
    std::cout<<"initial "<<before<<" at "<<seconds()<<" s"<<std::endl;
    vector<double> missed;
    u64 expected=0;
    Order selected=select_order(base,dir,dest,context,model,choices,credits,missed,expected);
    Stitcher work(context,model,base);
    vector<ScheduledJoin> replay;
    auto initial=promote?model.groups:vector<SurfaceGroup>{};
    schedule(work,choices,credits,dest,selected,missed,true,promote?&replay:nullptr);
    check(missed.empty()||model.credit(credits)==expected,"order search did not reproduce");
    if(promote){
        // Small-to-small chains are useful even when several intermediate
        // rounds are below threshold. Decide only on the final groups.
        // Keep the entire pose history of a successful group, including
        // islands locked to it through shared vertices. Roll back other
        // moves as a unit, so their original strip remains available.
        auto earned=model.credit(credits);
        vector<uint8_t> keep(work.frame.size());
        for(auto step:replay){
            auto &p=choices[step.index];
            if(model.current(p.a).pixels>=250000)keep[work.frame[p.a]]=1;
        }
        model.groups.swap(initial);
        std::fill(model.joined.parent.begin(),model.joined.parent.end(),-1);
        Stitcher result(context,model,base);
        std::ofstream proof(dest/"promotions.csv");
        proof<<"round,proposal,receiver,donor,final_frame,keep\n";
        for(auto step:replay){
            auto &p=choices[step.index];
            int k=work.frame[p.a];
            check(k==work.frame[p.b],"disconnected final attachment");
            proof<<step.round<<','<<step.index<<','<<step.receiver<<','<<step.donor<<','<<k<<','<<int(keep[k])<<'\n';
            if(!keep[k])continue;
            auto count=p.links.size();
            int a=result.frame[p.a],b=result.frame[p.b];
            check(((a==step.receiver&&b==step.donor)||(b==step.receiver&&a==step.donor))&&
                  result.apply(p,step.receiver,step.donor,step.round)=="joined"&&p.links.size()==count,
                  "cannot reproduce qualifying chain");
            result.accepted.push_back(step.index);
        }
        proof.close();
        check(proof.good()&&earned==model.credit(credits),"unqualified rollback changed credit");
        std::cout<<"kept "<<result.accepted.size()<<" of "<<replay.size()<<" joins after all rounds"<<std::endl;
        result.restore_pages(true);
        summarize_stitch(dest,result,choices,credits,before);
        return;
    }
    work.restore_pages();
    summarize_stitch(dest,work,choices,credits,before);
}
} // namespace gc
