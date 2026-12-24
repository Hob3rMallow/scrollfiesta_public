#pragma once
#include "clip.hpp"

namespace gc {
// Give an undersized physical component a private destination for the trial.
// Its old frame remains fully occupied in the search. That conservatively
// protects the original layout even when the trial is later rejected.
struct PrivateFrames {
    vector<uint8_t> eligible;
    vector<vector<u32>> corners;
    vector<int> released;
    int count=0;

    void prepare(const OutputMesh &sheet,const Coast &coast,const vector<StitchMap> &map,
                 const vector<uint8_t> &good,const vector<u64> &area,const vector<uint8_t> &pinned,
                 bool isolate_main=false){
        check(map.size()<=INT32_MAX/2&&sheet.m.nf<=UINT32_MAX/3,"oversized private frame index");
        count=int(map.size());
        eligible.resize(count);
        corners.resize(count);
        vector<u64> occupied(count);
        vector<int> mains(count);
        for(int i=0;i<count;i++){
            auto &m=map[i];
            occupied[m.frame]+=coast.parts[i].pixels;
            if(m.component==i&&good[i])mains[m.frame]++;
        }
        for(int i=0;i<count;i++){
            auto &m=map[i];
            // A qualified sheet keeps its entire frame of reference.
            // A page with two mains must stay together.
            bool anchor=good[i]?(isolate_main&&mains[m.frame]==1):area[i]<250000;
            eligible[i]=m.component==i&&anchor&&m.depth<6&&occupied[m.frame]>area[i];
        }

        // Two components can touch at a vertex without sharing an edge.
        // Find all incident corners, including vertices absent from the
        // exposed-edge list. Shared seam vertices and prior splits stay fixed.
        vector<int> owner;
        for(auto &s:sheet.sections){
            owner.assign(s.v1-s.v0,-1);
            bool shared=false;
            for(size_t j=s.f0;j<s.f1;j++){
                int root=map[coast.labels[j]].component;
                for(size_t k=3*j;k<3*j+3;k++){
                    auto &id=owner.at(size_t(sheet.m.faces[k])-s.v0);
                    if(id==-1)id=root;
                    else if(id!=root){id=-2;shared=true;}
                }
            }
            if(!shared)continue;
            for(size_t j=s.f0;j<s.f1;j++){
                int root=map[coast.labels[j]].component;
                if(!eligible[root])continue;
                for(size_t k=3*j;k<3*j+3;k++){
                    int v=sheet.m.faces[k];
                    if(owner[size_t(v)-s.v0]!=-2)continue;
                    if(pinned[v]){eligible[root]=0;break;}
                    corners[root].push_back(u32(k));
                }
            }
        }
        std::cout<<"private frame candidates "<<std::count(eligible.begin(),eligible.end(),1)
                 <<" at "<<seconds()<<" s"<<std::endl;
    }

    bool allows(int root)const{return count&&eligible[root];}
    int slot(const StitchMap &m)const{return allows(m.component)?count+m.component:m.frame;}
};
} // namespace gc
