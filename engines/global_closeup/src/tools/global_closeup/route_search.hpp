#pragma once
#include "common.hpp"
#include <set>
#include <unordered_set>

namespace gc {
// A search state contains only IDs and measurements. No mutable donor
// contours, page reservations or edge ownership escape a failed fit.
struct GrowthPlan {
    vector<int> steps;
    u64 preserved=0,rendered=0;
    double estimate=0;
    double score()const{
        return double(std::min(preserved,rendered?rendered:u64(estimate)));
    }
};
struct RouteSearch {
    GrowthPlan best;
    int tests=0,improvements=0,changes=0;
    bool found=false;
};

// At each step of a failed route, try another measured placement while
// preserving the choices that led to it. Rebuild the remaining frontier on
// the actual moved triangles. A better prefix can in turn seed another edit.
template<class Offers,class Options,class Measure>
inline RouteSearch improve_route(const GrowthPlan &seed,const Offers &offers,const vector<double> &onward,
                                 Options options,Measure measure,int budget){
    RouteSearch result;
    result.best=seed;
    std::set<vector<int>> tried;
    struct Edit {size_t step;int option;double value;};
    while(result.tests<budget){
        const auto &path=result.best.steps;
        vector<vector<Edit>> choices(path.size());
        std::unordered_set<int> placed;
        size_t longest=0;
        for(size_t j=0;j<path.size();j++){
            const auto &old=offers[path[j]];
            auto &list=choices[j];
            for(int option:options(path[j])){
                const auto &next=offers[option];
                if(option==path[j]||placed.count(next.b))continue;
                double gain=next.fit.moved+.5*onward[option];
                // Offer a different pose of this donor and competing
                // neighbours both a chance to reach the front of the queue.
                if(next.b==old.b)gain+=.25*old.fit.moved;
                list.push_back({j,option,gain});
            }
            placed.insert(old.b);
            std::stable_sort(list.begin(),list.end(),[](auto &a,auto &b){return a.value>b.value;});
            longest=std::max(longest,list.size());
        }
        // Round-robin across the entire chain. A long menu at the first
        // donor must not crowd out all alternatives at later hops.
        GrowthPlan top;
        int changed=0;
        for(size_t rank=0;rank<longest&&result.tests<budget;rank++){
            for(auto &list:choices){
                if(rank>=list.size()||result.tests>=budget)continue;
                const auto &edit=list[rank];
                vector<int> prefix(path.begin(),path.begin()+edit.step);
                prefix.push_back(edit.option);
                if(!tried.insert(prefix).second)continue;
                GrowthPlan trial;
                result.tests++;
                bool won=measure(prefix,trial);
                if(won||trial.score()>std::max(top.score(),result.best.score())){
                    top=std::move(trial);
                    changed=int(edit.step)+1;
                    if(won){
                        result.found=true;
                        result.changes=changed;
                        result.best=std::move(top);
                        return result;
                    }
                }
            }
            // Follow a promising improvement before spending the entire
            // budget on small variations of the original route.
            if(changed&&rank>=1)break;
        }
        if(!changed)break;
        result.best=std::move(top);
        result.improvements++;
        result.changes=changed;
    }
    return result;
}
} // namespace gc
