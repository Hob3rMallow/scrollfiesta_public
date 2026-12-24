#pragma once
#include "landings.hpp"

namespace gc {
// Project the new arrivals back into the original page without moving
// their receiving group. Test only old faces that still occupy that page.
// Neither seams nor any newly arriving neighbour can create a witness.
inline void check_frames(const fs::path &base,const fs::path &prior,const fs::path &trial,
                         const fs::path &report,int threads){
    check(!fs::exists(report)&&threads>=1&&threads<=64,"need fresh page report and valid worker count");
    auto dir=trial.parent_path();
    auto released=load<int>(dir/"detached.i32");
    auto old=load<StitchMap>(prior/"map.bin"),now=load<StitchMap>(trial/"map.bin");
    auto parent=load<int>(dir/"ancestor.i32");
    check(now.size()==parent.size(),"invalid page ancestry");
    Coast c;c.read_files(dir);
    check(now.size()==c.parts.size(),"different page partition");
    vector<uint8_t> moved(now.size()),independent(old.size());
    for(int root:released){
        check(old.at(root).component==root&&!independent[root],"unexpected released root");
        independent[root]=1;
    }
    auto matches=load<EdgeMatch>(dir/"matches.bin");
    for(auto &step:load<Landing>(dir/"landings.bin")){
        auto &m=matches.at(step.match);
        int a=c.boundary.at(m.first).component,b=c.boundary.at(m.second).component;
        if(parent.at(a)==step.donor)std::swap(a,b);
        check(parent.at(a)==step.anchor&&parent.at(b)==step.donor&&!moved[b],"invalid transferred island");
        moved[b]=1;
    }
    vector<vector<int>> fixed(old.size()),arrivals(now.size());
    vector<int> anchor(old.size(),-1);
    for(int i=0;i<int(now.size());i++){
        auto &before=old.at(parent[i]);
        auto &after=now[i];
        if(moved[i]){
            arrivals.at(after.component).push_back(i);
            continue;
        }
        auto &p=before.local,&q=after.local;
        check(p.tx==q.tx&&p.ty==q.ty&&p.c==q.c&&p.s==q.s,"stationary island changed pose");
        if(!independent[before.component]){
            fixed.at(before.frame).push_back(i);
            continue;
        }
        int &key=anchor.at(before.component);
        check(key<0||now[key].component==after.component,"released anchor disconnected");
        key=i;
    }
    OutputMesh sheet;sheet.load_files(base,dir);
    auto trees=plane::build(sheet,c,threads);
    std::ostringstream rows;
    int witnessed=0;
    for(int root:released){
        int dest=now.at(anchor[root]).component,frame=old[root].frame;
        auto &incoming=arrivals.at(dest);
        check(!incoming.empty(),"empty released group");
        int hits=0,left=-1,right=-1;
        for(int a:incoming)for(int b:fixed.at(frame)){
            check(now[a].frame!=now[b].frame,"released page retained unrelated neighbours");
            auto t=compose(inverse(now[a].local),now[b].local);
            if(!trees[a].intersects(trees[b],t))continue;
            if(!hits){left=a;right=b;}
            hits++;
        }
        witnessed+=hits>0;
        rows<<root<<','<<frame<<','<<dest<<','<<now[dest].frame<<','<<incoming.size()<<','
            <<fixed[frame].size()<<','<<hits<<','<<left<<','<<right<<'\n';
    }
    std::ofstream out(report);
    out<<"old_root,old_page,component,page,arrivals,stationary,colliding_pairs,example_arrival,example_stationary\n"
       <<rows.str();
    out.close();check(out.good(),"cannot save page report");
    std::cout<<"original page collisions for "<<witnessed<<" of "<<released.size()<<" released groups"<<std::endl;
}
} // namespace gc
