#pragma once
#include "separate.hpp"

namespace gc {
// Fit the contours in the coordinate system of a proposed receiver. A
// receiver may itself be the moving portion of a previous cut. The final
// seam solver still has to prove each placement on the actual clipped mesh.
struct ContourPacking {
    const Separation &engine;
    const Coast &c;
    const OutputMesh &sheet;
    struct Seat {
        int root;
        Pose pose;
        std::unique_ptr<Contour> contour;
    };
    std::map<int,Seat> positioned;
    std::map<int,vector<int>> groups;
    vector<uint8_t> roles;
    bool preserve,exact;
    explicit ContourPacking(const Separation &s,bool keep,bool measure):engine(s),c(s.coast),sheet(s.sheet),
        roles(s.sheet.sections.size()),preserve(keep),exact(measure){}
    int slot(int i)const{return c.parts.at(i).section;}
    const plane::Tree &shape(int i)const{
        auto &entry=positioned.at(i);
        return entry.contour?entry.contour->tree:engine.trees[i];
    }
    bool admissible(const Portion &x,int links,bool fixed)const{
        if(x.verdict!="measured"||x.support<links||x.span<6||x.moved<256||x.excluded.empty())return false;
        double amount=double(c.parts[x.id].pixels);
        if(amount>=250000){
            return engine.credits[x.id]==0&&c.parts[x.anchor].pixels<250000&&
                   x.moved>=251000&&x.moved>=.97*amount&&x.cut<=std::min(3000.,.005*amount)&&
                   amount-x.moved<=.2*engine.credits[x.anchor];
        }
        if(x.cut<=std::min(3000.,.045*x.moved))return true;
        // A wider contour is viable only if the moving portion can repay
        // its cut several times in historical material, without the anchor.
        auto credit=engine.credits[x.id]*std::min(1.,x.moved/amount);
        return !fixed&&x.cut<=std::min(4000.,.10*x.moved)&&credit>=6*x.cut;
    }
    using Keys=std::set<std::pair<int,int>>;
    void extend(const fs::path &dest,int links,const std::unordered_map<int,int> &depth,
                vector<Portion> &selected,const Keys &filter,bool replay,const Keys &seeds);
    void plan(const fs::path &dest,int links,const std::unordered_map<int,int> &depth,
              vector<Portion> &selected,const std::set<std::pair<int,int>> &filter,bool replay){
        auto requests=load<std::array<int,2>>(dest/"paths.i32");
        auto keep=load<int>(dest/"pack.i32");
        bool advanced=fs::exists(dest/"reserve.i32");
        Keys approved,seeds;
        if(advanced)for(auto q:load<std::array<int,2>>(dest/"reserve.i32"))
            check(approved.emplace(q[0],q[1]).second,"duplicate reserved contour");
        check(keep.size()==1&&keep[0]>=0&&keep[0]<=int(requests.size()),"wrong packing history");
        std::ofstream log(dest/"contours.csv");
        log<<"proposal,anchor,donor,neighbours,links,span,moved,cut,status\n";
        size_t taken=0;
        for(size_t i=0;i<requests.size();i++){
            auto order=requests[i];int b=order[1];
            auto &p=engine.proposals.at(order[0]);
            check(b==p.a||b==p.b,"invalid packing proposal");
            int a=p.a==b?p.b:p.a;
            const bool fixed=i<size_t(keep[0]);
            check(slot(a)!=slot(b)&&std::max(depth.at(sheet.sections[slot(a)].id),
                  depth.at(sheet.sections[slot(b)].id))<6,"invalid packing source");
            if(roles[slot(b)]&&!fixed)continue;
            check(roles[slot(b)]!=2,"attempted to move one section twice");
            auto anchor=positioned.find(a);
            int root=anchor==positioned.end()?a:anchor->second.root;
            Pose to_root=anchor==positioned.end()?Pose{}:anchor->second.pose;
            auto &panel=groups[root];
            Pose t=compose(to_root,b==p.b?p.relative:inverse(p.relative));
            vector<NeighbourShape> occupied;
            const Contour *edge=nullptr;
            if(!fixed){
                for(int j:panel)if(j!=a)occupied.push_back({&shape(j),compose(inverse(t),positioned.at(j).pose)});
                if(anchor!=positioned.end())edge=anchor->second.contour.get();
            }
            auto piece=std::make_unique<Contour>();
            SplitPiece donor(sheet,c,engine.trees,engine.matches,b);
            auto cut=donor.fit(p,order[0],true,&engine.touching[engine.locks[a]],&occupied,edge,piece.get(),
                               nullptr,exact&&!fixed?links:0);
            bool ok=admissible(cut,links,fixed);
            log<<order[0]<<','<<a<<','<<b<<','<<occupied.size()<<','<<cut.support<<','<<cut.span<<','
               <<cut.moved<<','<<cut.cut<<','<<(ok?(fixed?"retained":"selected"):cut.verdict)<<'\n';
            if(!ok){check(!fixed,"approved contour could not be reproduced");continue;}
            if(anchor==positioned.end()){
                positioned.emplace(a,Seat{a,{},nullptr});panel.push_back(a);
            }
            check(!positioned.count(b),"receiver cannot become a donor in the same packing pass");
            positioned.emplace(b,Seat{root,t,std::move(piece)});panel.push_back(b);
            roles[slot(b)]=2;
            if(!roles[slot(a)])roles[slot(a)]=1;
            // Duplicate the calculation on rollback, then select its verified
            // subset. Removing one proposal must not enlarge another's cut.
            if(approved.empty()||approved.count({cut.index,b})){
                seeds.emplace(cut.index,b);
                if(!replay||filter.count({cut.index,b}))selected.push_back(std::move(cut));
            }
            if(++taken%1000==0)std::cout<<"reserved "<<taken<<" of "<<requests.size()
                                      <<" paths at "<<seconds()<<" s"<<std::endl;
        }
        log.close();check(log.good(),"contour log");
        check(approved.empty()||approved==seeds,"prior contour replay disagrees with its receipt");
        if(advanced)extend(dest,links,depth,selected,filter,replay,seeds);
    }
};
} // namespace gc
