#pragma once
#include "resolve.hpp"
#include <sstream>

namespace gc {
// Keep the original contacts fixed. After accepting a join, transform deferred
// contacts into the new frames and re-fit all original observations together.
// First-pass wrong-layer and poor-quality fits are never overruled.
inline void grow(const fs::path &layout,const fs::path &dir,int threads){
    check(threads>0 && threads<=64 && !fs::exists(dir/"growth.bin") && !fs::exists(dir/"result"),
          "bad thread count or already completed");
    Input input;input.open(layout,dir);
    auto all=proposals(dir);
    Assembly state(all);
    std::unordered_map<int,int> index;
    check(input.groups.size()==all.size(),"wrong layout size");
    for(int i=0;i<int(all.size());i++){
        auto &x=all[i].patch,&y=input.groups[i].patch;
        check(x.id==y.id && x.faces==y.faces && x.charts==y.charts,"input generation mismatch");
        index[x.id]=i;
    }
    std::ifstream audit(dir/"joins.csv"),first(dir/"refits.bin",std::ios::binary);
    string line;
    check(bool(std::getline(audit,line)) && first.good(),"resolve required");
    vector<Edge> candidates;
    while(std::getline(audit,line)){
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);
        Edge e;
        auto &t=e.f.b_to_a;
        double akeep,bkeep,band;int seam;
        string verdict;
        check(bool(row>>e.a>>e.b>>e.hits>>e.observed>>e.f.rms>>e.f.normal>>e.f.span>>
                   t.c>>t.s>>t.tx>>t.ty>>akeep>>bkeep>>band>>seam>>verdict),"bad candidate row");
        e.a=index.at(e.a);e.b=index.at(e.b);
        if(verdict=="merged"){
            int pair[2];read(first,pair,2);
            check(e.a==pair[0]&&e.b==pair[1],"pair ledger mismatch");
            state.attach(all,e.a,e.b,t,load_result(first));
        }else if(verdict=="already_merged"||verdict=="ambiguous"){
            e.score=e.f.span*std::sqrt(double(std::min(e.hits,1024)))/(1+e.f.rms+e.f.normal);
            e.small=state.original[e.a].data<30;
            candidates.push_back(e);
        }
    }
    check(audit.eof() && first.peek()==EOF,"incomplete resolve ledger");
    std::sort(candidates.begin(),candidates.end(),[](const Edge &a,const Edge &b){
        if(a.score!=b.score)return a.score>b.score;
        return std::tie(a.a,a.b)<std::tie(b.a,b.b);
    });
    std::ofstream log(dir/"growth.csv"),file(dir/"growth.partial",std::ios::binary);
    log<<"round,left,right,a,b,members,hits,cos,sin,tx,ty,kept_a,kept_b,band,seam_faces,verdict\n";
    log<<std::setprecision(17);
    vector<uint8_t> done(candidates.size());
    std::cout<<"reconsidering "<<candidates.size()<<" deferred contacts at "<<seconds()<<" s"<<std::endl;
    for(int round=2;round<=6;round++){
        struct Choice {int id=-1;double strength=0;bool tie=false;};
        vector<Choice> best(all.size());
        vector<Edge> transformed(candidates.size());
        vector<int> donor(candidates.size(),-1);
        for(size_t i=0;i<candidates.size();i++)if(!done[i]){
            Edge e=candidates[i];int x=e.a,y=e.b;
            int a=state.parent[x],b=state.parent[y];if(a==b)continue;
            e.a=a;e.b=b;
            e.f.b_to_a=compose(state.placement[x],compose(e.f.b_to_a,inverse(state.placement[y])));
            transformed[i]=e;
            int k=all[a].patch.area<all[b].patch.area?a:b;
            int recipient=k==a?b:a;
            donor[i]=k;
            auto &choice=best[k];
            if(choice.id<0)choice={recipient,e.score,false};
            else if(choice.id!=recipient && e.score>.85*choice.strength)choice.tie=true;
        }
        vector<int> matches;
        vector<uint8_t> taken(all.size());
        for(int i=0;i<int(candidates.size());i++){
            if(donor[i]<0)continue;
            auto &e=transformed[i];auto &choice=best[donor[i]];
            if(taken[e.a]||taken[e.b]||choice.tie||choice.strength!=e.score)continue;
            taken[e.a]=taken[e.b]=done[i]=1;matches.push_back(i);
        }
        if(matches.empty())break;
        size_t accepted=0;
        std::cout<<"round "<<round<<" considering "<<matches.size()<<" at "<<seconds()<<" s"<<std::endl;
        for(size_t base=0;base<matches.size();base+=128){
            vector<Join> batch(std::min(size_t(128),matches.size()-base));
            parallel(threads,batch.size(),[&](size_t i){
                batch[i]=trial(input,all,transformed[matches[base+i]],&state);
            });
            for(size_t i=0;i<batch.size();++i){
                int idx=matches[base+i];
                auto &c=candidates[idx];auto &e=transformed[idx];auto t=e.f.b_to_a;
                auto &q=batch[i];
                log<<round<<','<<state.original[c.a].id<<','<<state.original[c.b].id<<','
                   <<all[e.a].patch.id<<','<<all[e.b].patch.id<<','
                   <<state.children[e.a].size()+state.children[e.b].size()<<','<<e.hits<<','
                   <<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<','<<q.akeep<<','<<q.bkeep<<','
                   <<q.band<<','<<q.mixed<<','<<q.reason<<'\n';
                if(q.reason!="merged")continue;
                int pair[2]={e.a,e.b};
                write(file,pair,2);write(file,&q.fused.patch,1);
                write(file,q.fused.points.data(),q.fused.points.size());
                state.attach(all,e.a,e.b,t,std::move(q.fused));++accepted;
            }
        }
        std::cout<<"round "<<round<<" joined "<<accepted<<" at "<<seconds()<<" s"<<std::endl;
    }
    std::ofstream poses(dir/"placements.csv");
    poses<<"region,section,members,origin_u,origin_v,cos,sin,tx,ty\n"<<std::setprecision(17);
    for(size_t i=0;i<all.size();i++){
        auto t=state.placement[i];auto &p=state.original[i];int k=state.parent[i];
        poses<<p.id<<','<<state.original[k].id<<','<<state.children[k].size()<<','<<p.x0<<','<<p.y0
             <<','<<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<'\n';
    }
    poses.close();file.close();log.close();
    check(poses.good()&&file.good()&&log.good(),"incomplete growth pass");
    fs::rename(dir/"growth.partial",dir/"growth.bin");
}
} // namespace gc
