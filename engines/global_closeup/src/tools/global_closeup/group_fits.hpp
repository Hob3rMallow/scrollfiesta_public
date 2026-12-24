#pragma once
#include "private_frames.hpp"

namespace gc {
// Test whether a measured attachment can carry an already joined group
// rigidly, including every one of its installed seam faces. This is a
// feasibility pass only. It grants no credit and makes no reservations.
template<class Project>
inline void group_fits(const vector<Proposal> &proposals,const vector<StitchMap> &map,
                       const PrivateFrames &pages,const vector<vector<int>> &members,
                       const vector<vector<plane::Polygon>> &seams,const vector<plane::Tree> &trees,
                       const vector<u64> &area,const vector<uint8_t> &good,const vector<uint8_t> &used,
                       const vector<EdgeMatch> &matches,const vector<Profile> &profiles,
                       const Added &installed,Project project,int threads,const fs::path &file){
    struct Fit {int key,a,b,room,incoming,open=0,clear=0;const char *status="occupied";};
    vector<Fit> tests;
    vector<int> count(map.size());
    for(auto &m:map)count[m.component]++;
    for(int i=0;i<int(proposals.size());i++){
        auto &p=proposals[i];
        if(p.links.size()<2||std::max(map[p.a].depth,map[p.b].depth)>=6)continue;
        for(int a:{p.a,p.b}){
            int b=a==p.a?p.b:p.a;
            auto &x=map[a],&y=map[b];
            if(x.component==y.component||good[y.component]||count[y.component]<2)continue;
            tests.push_back({i,a,b,pages.slot(x),pages.slot(y)});
        }
    }
    parallel(threads,tests.size(),[&](size_t index){
        auto &f=tests[index];
        auto &p=proposals[f.key];
        int a=f.a,b=f.b,dest=f.room,src=f.incoming;
        for(auto &link:p.links){
            auto m=matches.at(link.match);
            if(!used[m.first]&&!used[m.second]&&profiles[link.match].clear())f.open++;
        }
        if(f.open<2)return;
        if(src==dest||members[src].size()!=size_t(count[map[b].component])){
            f.status="shared_page";return;
        }
        Pose t=compose(map[a].local,compose(a==p.a?p.relative:inverse(p.relative),inverse(map[b].local)));
        auto blocked=[&](const plane::Polygon &q,int frame){
            for(int j:members[frame])if(trees[j].collides(q.moved(inverse(map[j].local))))return true;
            for(auto &r:seams[frame])if(q.intersects(r))return true;
            return false;
        };
        auto overlaps=[&](int u,int v){
            return trees[u].intersects(trees[v],compose(inverse(map[u].local),compose(t,map[v].local)));
        };
        if(overlaps(a,b)){f.status="contact_overlap";return;}
        for(int u:members[dest])for(int v:members[src])
            if((a!=u||b!=v)&&overlaps(u,v)){f.status="member_overlap";return;}
        for(auto &q:seams[src])if(blocked(q.moved(t),dest)){f.status="old_seam";return;}
        for(auto &q:seams[dest])if(blocked(q.moved(inverse(t)),src)){f.status="old_seam";return;}
        Pose placed=compose(t,map[b].local);
        auto invalid=[&](Face face,const EdgeMatch &m){
            if(installed.collides(face))return true;
            auto q=project(face,m,a==p.a?map[a].local:placed,a==p.a?placed:map[a].local);
            return blocked(q,dest)||blocked(q.moved(inverse(t)),src);
        };
        for(auto &link:p.links){
            auto m=matches[link.match];
            if(!used[m.first]&&!used[m.second]&&profiles[link.match].clear()&&
               !invalid(link.first,m)&&!invalid(link.second,m))f.clear++;
        }
        f.status=f.clear>=2?"clear":"new_seam";
    });
    std::ofstream out(file);
    out<<"proposal,anchor,donor,target,source,qualified,target_area,source_area,members,depth,open,clear,status\n";
    for(auto &f:tests){
        auto &x=map[f.a],&y=map[f.b];
        out<<f.key<<','<<f.a<<','<<f.b<<','<<x.component<<','<<y.component<<','<<int(good[x.component])
           <<','<<area[x.component]<<','<<area[y.component]<<','<<count[y.component]<<','
           <<1+std::max(x.depth,y.depth)<<','<<f.open<<','<<f.clear<<','<<f.status<<'\n';
    }
    out.close();check(out.good(),"incomplete joined group check");
    std::cout<<"tested "<<tests.size()<<" joined placements at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
