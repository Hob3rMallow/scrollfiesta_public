#pragma once
#include "route_search.hpp"

namespace gc {
inline void test_placement_routes(){
    // Two choices of pose for each donor. A different first choice
    // exposes a better second choice. Either edit alone is insufficient.
    struct Offer {int b;struct {double moved;} fit;};
    vector<Offer> offered{{4,{50000}},{4,{48000}},{7,{41000}},{7,{40000}}};
    vector<int> first{0,1},second{2,3,0};
    auto options=[&](int i)->const vector<int>&{return i<2?first:second;};
    auto search=[&](int limit,bool allow){
        std::set<vector<int>> visited;
        auto measure=[&](const vector<int> &prefix,GrowthPlan &plan){
            check(visited.insert(prefix).second,"retried identical prefix");
            check(prefix.size()<=2&&(prefix.size()<2||prefix[1]>=2),"reused earlier donor");
            int a=prefix[0],b=prefix.size()==1?2:prefix[1];
            u64 size=a==0?210000:b==2?241000:253000;
            u64 packed=size<250000?0:allow?251000:249999;
            plan={{a,b},size,packed,double(size)};
            return std::min(size,packed)>=250000;
        };
        return improve_route(GrowthPlan{{0,2},220000,0,220000},offered,vector<double>(4),
                             options,measure,limit);
    };
    auto first_only=search(1,true);
    check(!first_only.found&&first_only.tests==1&&first_only.best.steps==vector<int>({1,2}),
          "first edit should remain below qualification");
    auto both=search(8,true);
    check(both.found&&both.improvements==1&&both.changes==2&&both.best.steps==vector<int>({1,3}),
          "missed sequential placement edits");
    auto small=search(8,false);
    check(!small.found&&small.best.score()<250000,"accepted undersized packed group");
    std::cout<<"placement sequence tests passed"<<std::endl;
}
} // namespace gc
