#pragma once
#include "refine.hpp"
#include "publish.hpp"

namespace gc {
// Always cut along existing chart boundaries. The graph is built only from
// triangles which would pass the export metric. Interior pieces have no
// incentive to migrate unless they have direct support at the other rim.
struct ChartCut {
    vector<int> charts;
    double area=0;
    int witnesses=0,cut=0,bad=0;
    double span=0;
    double merit()const{return area*std::min(span,40.)*witnesses/(1.+cut);}
};
struct CutGraph {
    struct Vertex {
        int chart=-1;
        double area=0;
        vector<int> adjacent;
    };
    vector<Vertex> chart;
    vector<int> owner;
    explicit CutGraph(const Result &r):owner(r.points.size(),-1){
        std::unordered_map<int,int> ids;
        for(int i=0;i<int(r.points.size());i++)if(r.points[i].data()){
            int id=r.points[i].chart;
            auto it=ids.emplace(id,int(ids.size()));
            if(it.second)chart.push_back({id,0,{}});
            owner[i]=it.first->second;
        }
        auto join=[&](int i,int j){
            if(i==j)return;
            chart[i].adjacent.push_back(j);chart[j].adjacent.push_back(i);
        };
        triangles(r,[&](Face face){
            auto m=metric(r,face);
            if(!m.valid||!m.band)return;
            int x=owner[face.a],y=owner[face.b],z=owner[face.c];
            chart[x].area+=m.area/3;chart[y].area+=m.area/3;chart[z].area+=m.area/3;
            // Multiplicity is the edge strength. Every mixed triangle normally
            // crosses a chart boundary at two of its three edges.
            join(x,y);join(y,z);join(z,x);
        });
    }
};

struct Facing {
    int hits=0;
    UV lo{1e8,1e8},hi{-1e8,-1e8};
    void add(UV q){
        hits++;lo.x=std::min(lo.x,q.x);lo.y=std::min(lo.y,q.y);
        hi.x=std::max(hi.x,q.x);hi.y=std::max(hi.y,q.y);
    }
    void combine(const Facing &q){
        hits+=q.hits;lo.x=std::min(lo.x,q.lo.x);lo.y=std::min(lo.y,q.lo.y);
        hi.x=std::max(hi.x,q.hi.x);hi.y=std::max(hi.y,q.hi.y);
    }
    double span()const{return hits?std::sqrt(norm2(hi-lo)):0;}
};
struct CutOptions {
    vector<ChartCut> parts;
    int incompatible=0,landed=0,bad=0,charts=0;
    double safe=0,total=0;
};
inline bool layer_disagrees(const Node &a,const Node &b,int step){
    V d=a.p-b.p;
    return std::abs(dot(d,b.n))>2.25 || len(d)>step+2.5 || dot(a.n,b.n)<.85f;
}
// Pose maps the possible donor b into the receiving section a. Mark conflicts
// in both directions. One conflicting sample removes its entire chart from
// consideration. Removed charts stay with their original owner.
inline CutOptions cuts(const Result &a,const Result &b,const GridView &ga,const GridView &gb,
                       const CutGraph &graph,Pose pose){
    CutOptions out;
    out.charts=int(graph.chart.size());
    vector<int> overlap(out.charts);
    vector<Facing> support(out.charts);
    auto veto=[&](int i){
        int id=graph.owner[i];
        ++out.bad;
        if(!overlap[id]++)out.incompatible++;
    };
    double h=a.patch.step,k=b.patch.step;
    for(size_t i=0;i<b.points.size();i++){
        auto &p=b.points[i];if(!p.data())continue;
        auto x=b.patch.uv(p),q=pose.apply(x);
        int u=int(std::round(q.x/h)),v=int(std::round(q.y/h));
        int j=ga.find(u,v);
        if(j>=0&&a.points[j].data()){
            ++out.landed;
            if(layer_disagrees(p,a.points[j],a.patch.step)){veto(int(i));continue;}
        }
        int id=graph.owner[i];if(overlap[id])continue;
        bool found=false;
        for(int dv=-1;dv<=1&&!found;dv++)for(int du=-1;du<=1;du++){
            int at=ga.find(u+du,v+dv);
            if(at<0 || !a.points[at].data())continue;
            auto &n=a.points[at];auto diff=p.p-n.p;
            double uv=std::sqrt(norm2(q-a.patch.uv(n)));
            if(uv>7. || std::abs(len(diff)-uv)>1.5 || dot(p.n,n.n)<.94f ||
               std::max(std::abs(dot(diff,p.n)),std::abs(dot(diff,n.n)))>1.5f)continue;
            found=true;break;
        }
        if(found)support[id].add(x);
    }
    for(auto &p:a.points)if(p.data()){
        auto q=pose.inverse(a.patch.uv(p));
        int j=gb.find(int(std::round(q.x/k)),int(std::round(q.y/k)));
        if(j<0||!b.points[j].data())continue;
        ++out.landed;
        if(layer_disagrees(p,b.points[j],b.patch.step))veto(j);
    }
    if(!out.bad||out.charts<2)return out;
    vector<uint8_t> seen(out.charts);
    for(int i=0;i<out.charts;i++){
        out.total+=graph.chart[i].area;
        if(seen[i]||overlap[i])continue;
        ChartCut take;
        Facing frontage;
        vector<int> stack{i};seen[i]=1;
        while(!stack.empty()){
            int j=stack.back();stack.pop_back();
            auto &v=graph.chart[j];
            take.charts.push_back(v.chart);
            take.area+=v.area;frontage.combine(support[j]);
            for(int t:v.adjacent){
                if(overlap[t]){take.cut++;continue;}
                if(!seen[t]){seen[t]=1;stack.push_back(t);}
            }
        }
        take.witnesses=frontage.hits;take.span=frontage.span();
        take.bad=out.bad;out.safe+=take.area;
        if(take.area<64||take.witnesses<3||take.span<6)continue;
        std::sort(take.charts.begin(),take.charts.end());
        out.parts.push_back(std::move(take));
    }
    std::sort(out.parts.begin(),out.parts.end(),[](const ChartCut &x,const ChartCut &y){
        if(x.merit()!=y.merit())return x.merit()>y.merit();
        return x.charts.front()<y.charts.front();
    });
    return out;
}
struct CutCandidate {
    int a=0,b=0;
    Fit fit{};
    int hits=0;
    int bad=0,landed=0,blocked=0;
    double donor_area=0;
    ChartCut part;
};
// Search both directions across the current boundary. A whole compatible
// neighbour may appear for the first time after restoring or moving material.
inline u64 boundary_choices(const FrontIndex &index,const vector<uint8_t> &flagged,
                            int i,vector<CutCandidate> &out){
    auto &all=index.all;
    size_t neighbours=0;u64 rejected=0;
    auto matches=index.search(i,9.,neighbours);
    if(matches.empty())return 0;
    GridView first(all[i]);CutGraph gi(all[i]);
    for(auto &match:matches){
        int k=match.edge.b;
        if(flagged[k] && k<i)continue;
        Join checked;
        if(!contact_conflicts(all[i],all[k],match.edge.f.b_to_a,checked)){
            auto f=match.edge.f;
            int a=i,b=k;
            if(all[a].patch.area<all[b].patch.area){
                std::swap(a,b);f.b_to_a=inverse(f.b_to_a);
            }
            out.push_back({a,b,f,match.edge.hits,int(checked.bad),int(checked.landed),0,all[b].patch.area,{}});
            continue;
        }
        GridView second(all[k]);CutGraph gk(all[k]);
        for(bool reverse:{false,true}){
            int a=reverse?k:i,b=reverse?i:k;
            auto f=match.edge.f;
            if(reverse)f.b_to_a=inverse(f.b_to_a);
            auto choices=cuts(all[a],all[b],reverse?second:first,reverse?first:second,reverse?gi:gk,f.b_to_a);
            if(choices.bad<2)continue;
            ++rejected;
            for(auto &piece:choices.parts){
                out.push_back({a,b,f,match.edge.hits,choices.bad,choices.landed,choices.incompatible,
                               choices.total,std::move(piece)});
            }
        }
    }
    return rejected;
}
inline vector<int> target_ids(const fs::path &dir,const vector<Result> &all,
                              const vector<Member> &members){
    std::unordered_map<int,int> ids;
    for(int i=0;i<int(all.size());i++)ids[members[i].original.id]=members[i].parent;
    std::ifstream in(dir/"targets.csv");string line;
    check(bool(std::getline(in,line)),"missing targets");
    std::set<int> selected;
    while(std::getline(in,line)){
        int id=std::stoi(line);
        selected.insert(ids.at(id));
    }
    check(in.eof()&&!selected.empty(),"invalid targets");
    return vector<int>(selected.begin(),selected.end());
}
// Evaluate either side of every rejected contact as a donor. The input frame
// is never changed here. The independent trial stage reads chart sets by ordinal.
inline void cutscan(const fs::path &base,const fs::path &dir,int threads){
    check(threads>0 && threads<=64 && !fs::exists(dir/"cuts.i32"),"existing scan or bad thread count");
    vector<Result> all;
    auto members=load_model(base,all);
    auto selected=target_ids(dir,all,members);
    std::cout<<"loaded "<<selected.size()<<" selected sections at "<<seconds()<<" s"<<std::endl;
    FrontIndex index(all,threads);
    vector<uint8_t> flagged(all.size());
    for(int i:selected)flagged[i]=1;
    std::ofstream ledger(dir/"cuts.csv"),list(dir/"cuts.partial",std::ios::binary);
    ledger<<"a,b,hits,span,rms,normal,cos,sin,tx,ty,bad,landed,blocked,donor_area,moved_area,"
            "witnesses,extent,cut_cost,offset,charts\n"<<std::setprecision(17);
    u64 offset=0,options=0,conflicts=0;
    for(size_t lo=0;lo<selected.size();lo+=512){
        size_t n=std::min(size_t(512),selected.size()-lo);
        vector<vector<CutCandidate>> batch(n);
        vector<u64> failed(n);
        parallel(threads,n,[&](size_t j){
            failed[j]=boundary_choices(index,flagged,selected[lo+j],batch[j]);
        });
        for(size_t j=0;j<n;j++){
            conflicts+=failed[j];
            for(auto &item:batch[j]){
                auto &p=item.part;auto &f=item.fit;auto t=f.b_to_a;
                ledger<<all[item.a].patch.id<<','<<all[item.b].patch.id<<','<<item.hits<<','<<f.span<<','
                      <<f.rms<<','<<f.normal<<','<<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<','
                      <<item.bad<<','<<item.landed<<','<<item.blocked<<','<<item.donor_area<<','<<p.area<<','
                      <<p.witnesses<<','<<p.span<<','<<p.cut<<','<<offset<<','<<p.charts.size()<<'\n';
                if(!p.charts.empty())write(list,p.charts.data(),p.charts.size());
                offset+=p.charts.size();options++;
            }
        }
        ledger.flush();
        std::cout<<"evaluated "<<lo+n<<"/"<<selected.size()<<" conflicting directions "<<conflicts
                 <<" candidates "<<options<<" at "<<seconds()<<" s"<<std::endl;
    }
    list.close();ledger.close();check(list.good()&&ledger.good(),"short scan output");
    fs::rename(dir/"cuts.partial",dir/"cuts.i32");
}
} // namespace gc
