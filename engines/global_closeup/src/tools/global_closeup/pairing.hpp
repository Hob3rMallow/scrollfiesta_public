#pragma once
#include "bridge.hpp"

namespace gc {
// Each record connects a left rim edge to a right rim edge. An initial
// choice can consume the only partner of the next edge. Find augmenting
// paths without recursion and without depending on hash iteration order.
// The result changes proposal order only. It never certifies a joint.
struct RimPair { int left,right; };
inline vector<int> independent_pairs(const vector<RimPair> &edges){
    std::unordered_map<int,int> left,right;
    vector<vector<std::pair<int,int>>> adj;
    for(int k=0;k<int(edges.size());k++){
        int a=left.emplace(edges[k].left,int(left.size())).first->second;
        int b=right.emplace(edges[k].right,int(right.size())).first->second;
        if(a==int(adj.size()))adj.emplace_back();
        adj[a].emplace_back(b,k);
    }
    vector<int> owner(right.size(),-1),from(right.size(),-1),via(right.size(),-1);
    vector<int> mate(left.size(),-1),picked(left.size(),-1),seen(right.size(),-1),queue;
    for(int seed=0;seed<int(adj.size());seed++){
        queue.clear();queue.push_back(seed);
        int end=-1;
        for(size_t j=0;j<queue.size()&&end<0;j++){
            int a=queue[j];
            for(auto [b,k]:adj[a]){
                if(seen[b]==seed)continue;
                seen[b]=seed;from[b]=a;via[b]=k;
                if(owner[b]<0){end=b;break;}
                queue.push_back(owner[b]);
            }
        }
        while(end>=0){
            int a=from[end],old=mate[a];
            mate[a]=end;owner[end]=a;picked[a]=via[end];end=old;
        }
    }
    picked.erase(std::remove(picked.begin(),picked.end(),-1),picked.end());
    std::sort(picked.begin(),picked.end());
    return picked;
}

inline void test_independent_pairs(){
    // Enumerate every small bipartite graph, including missing neighbours.
    for(int bits=0;bits<512;bits++){
        vector<RimPair> edges;
        for(int i=0;i<9;i++)if(bits&(1<<i))edges.push_back({i/3,i%3});
        auto picked=independent_pairs(edges);
        int x=0,y=0;
        for(int i:picked){
            auto pair=edges.at(i);
            check(!(x&(1<<pair.left))&&!(y&(1<<pair.right)),"edge used twice");
            x|=1<<pair.left;y|=1<<pair.right;
        }
        // Any partial assignment on three rows extends to a permutation
        // if its missing slots are allowed to stay empty.
        int best=0;
        for(int a=0;a<3;a++)for(int b=0;b<3;b++)if(a!=b){
            int mask=(1<<a)|(1<<(3+b))|(1<<(6+3-a-b));
            int count=0;
            for(int hit=bits&mask;hit;hit&=hit-1)count++;
            best=std::max(best,count);
        }
        check(int(picked.size())==best,"missed disjoint edge pair");
    }
    check(independent_pairs({{15,40},{15,40},{15,90},{62,40}})==vector<int>({2,3}),
          "repeated edge or arbitrary IDs changed matching");
}

// Keep the complete original set of observations. A preferred edge might
// still fail the pose residual, scanner-space collision or stretch tests.
inline vector<Candidate> paired_order(const BridgeContext &ctx,const vector<Candidate> &order,
                                    size_t lo,size_t hi,const vector<uint8_t> &used,
                                    vector<int> &changed){
    vector<Candidate> options;
    std::unordered_set<int> taken;
    vector<int> initial;
    for(size_t i=lo;i<hi;i++){
        int id=order[i].index;
        const auto &m=ctx.matches[id];
        auto &p=ctx.evidence[id];
        if(used[m.first]||used[m.second]||!p.clear()||!usable_alignment(m,p))continue;
        options.push_back(order[i]);
        if(taken.count(m.first)||taken.count(m.second))continue;
        taken.insert(m.first);taken.insert(m.second);initial.push_back(id);
    }
    if(options.size()<=initial.size()||options.size()<3)return {};
    auto cost=[&](int i){
        auto &m=ctx.matches[i];
        return m.gap+2*m.deviation+ctx.evidence[i].worst;
    };
    std::stable_sort(options.begin(),options.end(),[&](const Candidate &x,const Candidate &y){
        return cost(x.index)<cost(y.index);
    });
    vector<RimPair> graph;
    for(auto &c:options){
        auto &m=ctx.matches[c.index];
        graph.push_back({m.first,m.second});
    }
    auto picks=independent_pairs(graph);
    if(picks.size()<2)return {};
    vector<Candidate> out;
    std::unordered_set<int> chosen;
    std::sort(initial.begin(),initial.end());
    for(int k:picks){
        auto c=options[k];out.push_back(c);chosen.insert(c.index);
        if(!std::binary_search(initial.begin(),initial.end(),c.index))changed.push_back(c.index);
    }
    if(changed.empty())return {};
    std::sort(changed.begin(),changed.end());
    for(size_t i=lo;i<hi;i++)if(!chosen.count(order[i].index))out.push_back(order[i]);
    check(out.size()==hi-lo,"lost or duplicated rim observation");
    return out;
}
} // namespace gc
