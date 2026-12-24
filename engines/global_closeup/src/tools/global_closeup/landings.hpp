#pragma once
#include "openings.hpp"

namespace gc {
// Restore saved rigid motions and joints on a refined face partition.
// The atlas verifier independently rebuilds the components and checks every
// joint, occupied pixel and incident source triangle before publication.
inline void landings(const fs::path &base,const fs::path &prior,const fs::path &dest){
    auto dir=dest.parent_path();
    check(!fs::exists(dest/"plan.json"),"stale continuation");
    auto old=load<StitchMap>(prior/"map.bin");
    auto ancestor=load<int>(dir/"ancestor.i32");
    auto matches=load<EdgeMatch>(dir/"matches.bin");
    Coast c;c.read_files(dir);orient_matches(matches,c);
    check(c.parts.size()==ancestor.size(),"wrong island ancestry");
    OutputMesh sheet;sheet.load_files(base,dir);
    auto credits=entitlements(dir);
    PhysicalPieceSet model(sheet,c,credits);
    u64 original=model.credit(credits);
    vector<StitchMap> map;
    size_t slots=old.size();
    if(fs::exists(dir/"detached.i32")){
        check(old.size()<=INT32_MAX/2,"private frame index overflow");
        vector<uint8_t> independent(old.size());
        for(int root:load<int>(dir/"detached.i32")){
            check(old.at(root).component==root&&!independent[root],"invalid released component");
            independent[root]=1;
        }
        // Change only the page of the complete receiving component.
        // Preserve its rigid coordinates, original depth and internal seams.
        for(auto &m:old)if(independent[m.component])m.frame=int(old.size())+m.component;
        slots*=2;
    }
    vector<int> moved(ancestor.size(),-1),representative(slots,-1),depth(slots);
    for(auto id:ancestor)map.push_back(old.at(id));
    auto endpoints=[&](int index){
        auto m=matches.at(index);
        return std::make_pair(c.boundary.at(m.first),c.boundary.at(m.second));
    };
    for(auto q:load<Landing>(dir/"landings.bin")){
        auto [x,y]=endpoints(q.match);
        if(ancestor[x.component]==q.donor)std::swap(x,y);
        int a=x.component,b=y.component;
        check(ancestor[a]==q.anchor&&ancestor[b]==q.donor&&moved[b]<0,"new joint is not on the intended cut");
        auto &p=map[b];
        // The parent may itself have arrived along a previous, already
        // replayed edge. Count that growth before accepting this child.
        check(q.depth<=6&&q.depth==1+std::max(map[a].depth,old[q.donor].depth),"invalid attachment depth");
        moved[b]=a;p.local=q.pose;p.frame=map[a].frame;p.depth=q.depth;
    }
    for(int i=0;i<int(map.size());i++){
        int f=map[i].frame;
        if(moved[i]<0&&(representative[f]<0||ancestor[i]==f))representative[f]=i;
        depth[f]=std::max(depth[f],map[i].depth);
    }
    for(auto &p:map){
        p.depth=depth[p.frame];p.frame=representative[p.frame];
        check(p.frame>=0,"frame lost its anchor");
    }
    // Even islands that touch at only one corner must give it exactly
    // one UV assignment. Otherwise the exporter would use the first.
    for(size_t j=0;j<sheet.m.nf;j++){
        int id=c.labels[j];auto &a=map[id];
        for(int k=0;k<3;k++){
            int v=sheet.m.faces[3*j+k],other=model.vertex[v];
            if(id==other)continue;
            auto &b=map[other];
            check(a.frame==b.frame&&a.local.c==b.local.c&&a.local.s==b.local.s&&
                  a.local.tx==b.local.tx&&a.local.ty==b.local.ty,"unseparated UV corner");
        }
    }
    vector<Applied> applied;
    vector<int> reached(map.size());
    u64 joins=0;
    for(auto &q:load<JointChoice>(dir/"connections.bin")){
        auto [x,y]=endpoints(q.index);
        int a=x.component,b=y.component;
        check(a!=b&&map[a].frame==map[b].frame,"existing seam detached");
        if(moved[a]==b)reached[a]++;
        else if(moved[b]==a)reached[b]++;
        else check(moved[a]<0&&moved[b]<0,"unexpected donor");
        Face f=q.flip?Face{x.v,x.u,y.u}:Face{x.v,x.u,y.v};
        Face g=q.flip?Face{x.u,y.v,y.u}:Face{x.v,y.v,y.u};
        applied.push_back({a,b,Joint{q.index,f,g,0,q.quality}});
        if(model.joined.find(a)!=model.joined.find(b)){model.joined.combine(a,b);joins++;}
        model.groups[a].mixed+=model.mixed(f)+model.mixed(g);
    }
    vector<SurfaceGroup> groups(map.size());
    for(int i=0;i<int(map.size());i++){
        int root=model.joined.find(i);
        auto &u=model.groups[i],&v=groups[root];
        v.mixed+=u.mixed;v.pixels+=u.pixels;v.credit+=u.credit;
    }
    model.groups=std::move(groups);
    u64 frames=0,components=0,total=0,small=0,main_count=0,largest=0;
    std::ofstream csv(dest/"placements.csv");
    csv<<"island,section,frame,component,depth,pixels,component_pixels,mixed,cos,sin,tx,ty\n"<<std::setprecision(17);
    for(int i=0;i<int(map.size());i++){
        auto &p=map[i];p.component=model.joined.find(i);
        auto &g=model.current(i);p.mixed=int(g.mixed);
        if(moved[i]>=0)check(reached[i]>=2&&g.qualifies(),"a landing did not reach a qualifying main");
        if(i==p.frame)frames++;
        if(i==p.component){
            components++;total+=g.pixels;largest=std::max(largest,g.pixels);
            if(g.pixels>=250000)main_count++;else small+=g.pixels;
        }
        auto t=p.local;
        csv<<i<<','<<sheet.sections[c.parts[i].section].id<<','<<p.frame<<','<<p.component<<','<<p.depth<<','
           <<c.parts[i].pixels<<','<<g.pixels<<','<<g.mixed<<','<<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<'\n';
    }
    csv.close();check(csv.good(),"missing continued placements");
    save_data(dest/"map.bin",map);
    save_data(dest/"joints.bin",applied);
    std::ofstream summary(dest/"plan.json");
    summary<<"{\n  \"frames\": "<<frames<<", \"components\": "<<components<<", \"largest\": "<<largest
           <<", \"main_components\": "<<main_count<<",\n  \"preserved_pixels\": "<<total<<", \"tray_pixels\": "<<small
           <<", \"connected_credit\": "<<model.credit(credits)<<", \"before\": "<<original
           <<",\n  \"joined\": "<<joins<<", \"joints\": "<<applied.size()<<", \"original_frames_restored\": 0}\n";
    summary.close();check(summary.good(),"incomplete continuation");
    std::cout<<applied.size()<<" total joints, "<<model.credit(credits)<<" connected at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
