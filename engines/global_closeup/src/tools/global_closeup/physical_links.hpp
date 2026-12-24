#pragma once
#include "rescan.hpp"

namespace gc {
// Compare the abstract connectivity graph with the available *physical*
// bridges. Each match keeps its frozen ID. No probe is installed here.
// The two candidate triangles still need a compatible UV placement and
// may compete with other contacts. Report them only as opportunities.
inline void physical_links(const fs::path &base,const fs::path &trial,const fs::path &out,int threads){
    check(threads>0&&threads<=64&&fs::exists(trial/"validation"/"audit.json")&&
          !fs::exists(out/"clearance.u8"),"need a verified assembly and a fresh report");
    auto dir=trial.parent_path();
    OutputMesh sheet;sheet.load_files(base,dir);
    Coast c;c.read_files(dir);
    vector<int>().swap(c.labels);
    auto poses=load<StitchMap>(trial/"map.bin");
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,c);
    auto profiles=load<Profile>(dir/"profiles.bin");
    check(poses.size()==c.parts.size()&&matches.size()==profiles.size()&&sheet.excluded.empty(),
          "incomplete physical graph");
    vector<uint8_t> used(c.boundary.size()),status(matches.size());
    Added fixed{sheet,{}};
    for(auto &a:load<Applied>(trial/"joints.bin")){
        auto &m=matches.at(a.joint.match);
        check(!used.at(m.first)&&!used.at(m.second)&&profiles[a.joint.match].clear()&&
              poses.at(a.a).component==poses.at(a.b).component,"invalid installed contact");
        used[m.first]=used[m.second]=1;
        fixed.add(a.joint.first);fixed.add(a.joint.second);
    }
    exclude_split_edges(sheet,c,used);
    Existing world(sheet);
    constexpr size_t interval=4096;
    parallel(threads,(matches.size()+interval-1)/interval,[&](size_t k){
        for(size_t i=k*interval;i<std::min(matches.size(),(k+1)*interval);++i){
            auto &m=matches[i];auto &s=status[i];
            if(m.cosine<=0||!profiles[i].clear())continue;
            auto a=c.boundary[m.first],b=c.boundary[m.second];
            auto &x=poses[a.component],&y=poses[b.component];
            if(x.component==y.component)continue;
            s=1;
            if(used[m.first]||used[m.second])continue;
            s=2;
            if(x.depth>=6||y.depth>=6)continue;
            s=3;
            if(a.u==b.u||a.u==b.v||a.v==b.u||a.v==b.v||!vacant_span(sheet,world,fixed,a,b))continue;
            s=4;
            if(!usable_alignment(m,profiles[i])||m.gap>32.f||
               (m.gap>16.f&&(m.cosine<.96f||m.facing<.5f||m.deviation>1.25f))||
               (m.gap>24.f&&(m.cosine<.97f||m.facing<.65f||m.deviation>1.f)))continue;
            s=m.gap<=16.f?6:5;
        }
    });
    save_data(out/"clearance.u8",status);
    for(int lo=1;lo<=6;lo++)
        std::cout<<"level "<<lo<<" and up: "<<std::count_if(status.begin(),status.end(),
                     [&](uint8_t x){return x>=lo;})<<" at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
