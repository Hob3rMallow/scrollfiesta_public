#pragma once
#include "frontier.hpp"
#include "measure.hpp"
#include <set>

namespace gc {
// Single-source edge-connected raster counts use exactly the same half-cell rule
// as the published mesh. Never promote a group by summing disconnected islands.
struct SizeTest {
    u64 total=0,largest=0,through=0;
    u64 qualified=0;
    u64 left=0,right=0;
    int mixed=0;
};
inline SizeTest connected_size(const Result &r,const Input &in,const vector<int> &owners,int left=-1,
                               bool chart_owners=false){
    vector<double> uv;
    vector<int> chart,faces;
    uv.reserve(2*r.points.size());chart.reserve(r.points.size());
    for(auto &p:r.points){
        auto q=r.patch.uv(p);
        uv.push_back(q.x);uv.push_back(q.y);chart.push_back(p.chart);
    }
    triangles(r,[&](Face face){
        auto m=metric(r,face);
        if(m.valid && m.band)faces.insert(faces.end(),{face.a,face.b,face.c});
    });
    GCInput mesh{};mesh.uv64=uv.data();mesh.faces=faces.data();
    SectionCount count{};
    count.v1=r.points.size();count.f1=faces.size()/3;count.step=r.patch.step;
    vector<uint8_t> good(count.f1);
    Components labels;
    count.count(mesh,in.region,chart,good,16,250000,&labels);
    SizeTest result{};
    result.total=count.pixels;
    for(u64 n:labels.pixels){
        result.largest=std::max(result.largest,n);
        if(n>=250000)result.qualified+=n;
    }
    if(left<0)return result;
    struct Sides {u64 a=0,b=0;int crossed=0;};
    std::unordered_map<int,Sides> sides;
    for(size_t i=0;i<count.f1;i++){
        int which=labels.root[i],n=0;
        for(int j=0;j<3;j++){
            int id=chart[faces[3*i+j]];
            n+=owners[chart_owners?id:in.region[id]]==left;
        }
        auto &d=sides[which];
        if(n==3)d.a+=labels.weight[i];
        else if(!n)d.b+=labels.weight[i];
        else d.crossed++;
    }
    int winner=INT32_MAX;
    for(auto &it:sides){
        auto &d=it.second;
        if(d.crossed<2 || d.a==0 || d.b==0)continue;
        auto size=labels.pixels[it.first];
        if(size>result.through || (size==result.through && it.first<winner)){
            winner=it.first;
            result.through=size;result.left=d.a;result.right=d.b;result.mixed=d.crossed;
        }
    }
    return result;
}

inline u64 edge_key(int a,int b){
    return (u64(std::min(a,b))<<32)|u32(std::max(a,b));
}

struct TrialSeed {
    Assembly state;
    vector<int> depth;
    vector<u64> targets;
    std::unordered_set<u64> previous;
    std::unordered_map<int,int> index;
    explicit TrialSeed(const vector<Result> &all):state(all),depth(all.size()),targets(all.size()){
        for(int i=0;i<int(all.size());i++)index.emplace(all[i].patch.id,i);
    }
    void read_seed(const fs::path &dir,vector<Result> &all,std::ofstream &growth,std::ofstream &ledger){
        auto old=source_dir(dir);
        check(old!=dir,"fresh search needs a frozen parent");
        std::ifstream tfile(dir/"targets.csv");string line;
        check(bool(std::getline(tfile,line)),"target list");
        while(std::getline(tfile,line)){
            std::replace(line.begin(),line.end(),',',' ');
            int id,strip;u64 area;
            std::istringstream row(line);
            check(bool(row>>id>>strip>>area),"bad target list");
            targets[index.at(id)]+=area;
        }
        check(tfile.eof(),"target input");
        // Replay the original pair frames, retaining disjoint joins. A merge
        // costs one round on each branch. Only steps independent of each other
        // are allowed at the same depth, including when reusing saved groups.
        for(int pass=0;pass<2;pass++){
            std::ifstream csv(pass?old/"growth.csv":dir/"joins.csv");
            std::ifstream bin(pass?old/"growth.bin":dir/"refits.bin",std::ios::binary);
            check(bool(std::getline(csv,line))&&bin.good(),"missing seed joins");
            while(std::getline(csv,line)){
                std::replace(line.begin(),line.end(),',',' ');
                std::istringstream row(line);
                int round=1,ia=0,ib=0,a,b,count=0,hits,seams;
                double keep1,keep2,band;
                string verdict;Pose t;
                if(pass)row>>round>>ia>>ib>>a>>b>>count>>hits;
                else{
                    int observed;double rms,sep,span;
                    row>>a>>b>>hits>>observed>>rms>>sep>>span;
                    ia=a;ib=b;
                }
                check(bool(row>>t.c>>t.s>>t.tx>>t.ty>>keep1>>keep2>>band>>seams>>verdict),
                      "invalid saved contact");
                previous.insert(edge_key(index.at(ia),index.at(ib)));
                if(verdict!="merged")continue;
                int i=index.at(a),j=index.at(b),pair[2];read(bin,pair,2);
                check(pair[0]==i&&pair[1]==j,"wrong saved merge");
                auto fused=load_result(bin);
                depth[i]=std::max(depth[i],depth[j])+1;
                check(depth[i]<=round && round<=6,"invalid merge depth");
                if(pass){
                    write(growth,pair,2);write(growth,&fused.patch,1);
                    write(growth,fused.points.data(),fused.points.size());
                    ledger<<depth[i]<<','<<ia<<','<<ib<<','<<a<<','<<b<<','<<count<<','<<hits<<','
                          <<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<','<<keep1<<','<<keep2<<','
                          <<band<<','<<seams<<",merged\n";
                }
                targets[i]+=targets[j];targets[j]=0;
                state.attach(all,i,j,t,std::move(fused));
            }
            check(csv.eof() && bin.peek()==EOF,"seed input mismatch");
        }
        std::ifstream placement(old/"placements.csv");
        check(bool(std::getline(placement,line)),"missing original poses");
        size_t seen=0;
        while(std::getline(placement,line)){
            std::replace(line.begin(),line.end(),',',' ');
            std::istringstream row(line);
            int region,section,n;double u,v;Pose t;
            check(bool(row>>region>>section>>n>>u>>v>>t.c>>t.s>>t.tx>>t.ty),"bad saved pose");
            int k=index.at(region),a=state.parent[k];auto &p=state.original[k];
            auto q=state.placement[k];
            check(a==index.at(section) && state.children[a].size()==size_t(n) && u==p.x0 && v==p.y0
                  && std::abs(q.c-t.c)+std::abs(q.s-t.s)+std::abs(q.tx-t.tx)+std::abs(q.ty-t.ty)<1.e-6,
                  "seed pose mismatch");
            ++seen;
        }
        check(placement.eof() && seen==all.size(),"missing saved frame");
    }
    bool novel(int a,int b)const{
        for(int i:state.children[a])for(int j:state.children[b])
            if(previous.count(edge_key(i,j)))return false;
        return true;
    }
    void save(const fs::path &dir){
        std::ofstream poses(dir/"placements.csv");
        poses<<"region,section,members,origin_u,origin_v,cos,sin,tx,ty\n"<<std::setprecision(17);
        for(size_t i=0;i<state.parent.size();++i){
            auto t=state.placement[i];auto &p=state.original[i];int k=state.parent[i];
            poses<<p.id<<','<<state.original[k].id<<','<<state.children[k].size()<<','<<p.x0<<','<<p.y0
                 <<','<<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<'\n';
        }
        poses.close();check(poses.good(),"placements");
    }
};

struct Tested {
    Join trial;
    SizeTest region;
};
inline void guard_size(Tested &answer,const SizeTest &a,const SizeTest &b){
    auto &after=answer.region;
    const u64 larger=std::max(a.largest,b.largest),smaller=std::min(a.largest,b.largest);
    if(after.through==0)answer.trial.reason="not_connected";
    else if(after.left*2<a.largest||after.right*2<b.largest)answer.trial.reason="minor_component";
    else if(after.total*100<(a.total+b.total)*94)answer.trial.reason="area_loss";
    else if(after.through<larger+std::max<u64>(1,smaller/20))answer.trial.reason="no_component_gain";
}
inline void refine(const fs::path &layout,const fs::path &dir,int threads){
    check(threads>0&&threads<=64 && !fs::exists(dir/"growth.bin") && !fs::exists(dir/"result"),
          "invalid thread count or already grown");
    Input input;input.open(layout,dir);
    auto all=proposals(dir);
    check(all.size()==input.groups.size(),"invalid source groups");
    for(size_t i=0;i<all.size();i++){
        const auto &x=all[i].patch,&y=input.groups[i].patch;
        check(x.id==y.id && x.charts==y.charts && x.faces==y.faces,"source group mismatch");
    }
    std::ofstream ledger(dir/"growth.csv"),output(dir/"growth.partial",std::ios::binary);
    std::ofstream searches(dir/"fresh_search.csv"),attempts(dir/"fresh_trials.csv");
    ledger<<"round,left,right,a,b,members,hits,cos,sin,tx,ty,kept_a,kept_b,band,seam_faces,verdict\n"
          <<std::setprecision(17);
    searches<<"round,section,samples,neighbours,fits,unseen\n";
    attempts<<"round,a,b,novel,hits,tight,span,rms,normal,angle,gap,cos,sin,tx,ty,landed,bad,worst,"
              "left_before,right_before,connected,through_left,through_right,crossed,verdict\n"<<std::setprecision(15);
    TrialSeed seed(all);
    seed.read_seed(dir,all,output,ledger);
    auto &state=seed.state;auto &depth=seed.depth;auto &targets=seed.targets;
    std::cout<<"restored "<<std::count_if(targets.begin(),targets.end(),[](u64 n){return n>0;})
             <<" target groups at "<<seconds()<<" s"<<std::endl;
    FrontIndex index(all,threads);
    vector<SizeTest> current(all.size());
    vector<unsigned char> counted(all.size()),completed(all.size());
    std::set<std::tuple<int,int,int,int>> considered;
    struct Proposal {Match match;bool novel;double priority;};
    for(int round=1;round<=6;round++){
        vector<int> queue;
        for(int i=0;i<int(all.size());i++)
            if(targets[i] && !completed[i] && depth[i]<round)queue.push_back(i);
        if(queue.empty())continue;
        vector<vector<Match>> per(queue.size());
        vector<size_t> visited(queue.size());
        parallel(threads,queue.size(),[&](size_t k){
            per[k]=index.search(queue[k],9.,visited[k]);
        });
        vector<Proposal> todo;
        for(size_t k=0;k<queue.size();k++){
            int a=queue[k];int fresh=0;
            for(auto &item:per[k]){
                int b=item.edge.b;
                bool unseen=seed.novel(a,b);
                fresh+=unseen;
                if(depth[b]>=round || completed[b])continue;
                auto key=std::make_tuple(std::min(a,b),std::max(a,b),depth[std::min(a,b)],depth[std::max(a,b)]);
                if(considered.count(key))continue;
                double area=all[a].patch.area+all[b].patch.area;
                double value=std::min(area,250000.)/250000.;
                // Prefer a likely crossing and a long, well-constrained rim.
                double rank=(.25+value)*std::log1p(item.edge.score)*
                             (area>=240000?2.:1.)*std::sqrt(1.+std::min(all[b].patch.area,250000.)/10000.);
                todo.push_back({item,unseen,rank});
            }
            auto limits=index.active[a];
            searches<<round<<','<<all[a].patch.id<<','<<limits.last-limits.first<<','<<visited[k]<<','
                    <<per[k].size()<<','<<fresh<<'\n';
        }
        std::sort(todo.begin(),todo.end(),[](const Proposal &x,const Proposal &y){
            if(x.priority!=y.priority)return x.priority>y.priority;
            auto &a=x.match.edge,&b=y.match.edge;
            return std::tie(a.a,a.b)<std::tie(b.a,b.b);
        });
        std::cout<<"round "<<round<<" queried "<<queue.size()<<" with "<<todo.size()
                 <<" potential joins at "<<seconds()<<" s"<<std::endl;
        size_t accepted=0,tried=0,promoted=0;
        for(;;){
            vector<int> batch;
            std::unordered_set<int> busy;
            for(int i=0;i<int(todo.size()) && batch.size()<size_t(threads)*4;i++){
                auto &e=todo[i].match.edge;
                int a=e.a,b=e.b;
                if(state.parent[a]!=a||state.parent[b]!=b||depth[a]>=round||depth[b]>=round||
                   busy.count(a)||busy.count(b))continue;
                int l=std::min(a,b),r=std::max(a,b);
                if(!considered.emplace(l,r,depth[l],depth[r]).second)continue;
                busy.insert(a);busy.insert(b);batch.push_back(i);
            }
            if(batch.empty())break;
            vector<Tested> tests(batch.size());
            parallel(threads,batch.size(),[&](size_t k){
                auto &e=todo[batch[k]].match.edge;
                auto &test=tests[k];
                test.trial=trial(input,all,e,&state);
                if(test.trial.reason!="merged")return;
                for(int i:{e.a,e.b})if(!counted[i]){
                    current[i]=connected_size(all[i],input,state.parent);counted[i]=1;
                }
                test.region=connected_size(test.trial.fused,input,state.parent,e.a);
                guard_size(test,current[e.a],current[e.b]);
            });
            for(size_t k=0;k<tests.size();k++){
                auto &p=todo[batch[k]];auto &m=p.match;auto &e=m.edge;
                auto &q=tests[k].trial;auto &stats=tests[k].region;
                int a=e.a,b=e.b,ia=all[a].patch.id,ib=all[b].patch.id;
                auto t=e.f.b_to_a;
                attempts<<round<<','<<ia<<','<<ib<<','<<int(p.novel)<<','<<e.hits<<','<<m.tight<<','
                        <<e.f.span<<','<<e.f.rms<<','<<e.f.normal<<','<<m.angular<<','<<m.gap<<','
                        <<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<','<<q.landed<<','<<q.bad<<','<<q.worst
                        <<','<<current[a].largest<<','<<current[b].largest<<','<<stats.through<<','
                        <<stats.left<<','<<stats.right<<','<<stats.mixed<<','<<q.reason<<'\n';
                ++tried;
                if(q.reason!="merged")continue;
                ledger<<round<<','<<ia<<','<<ib<<','<<ia<<','<<ib<<','
                      <<state.children[a].size()+state.children[b].size()<<','<<e.hits<<','
                      <<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<','<<q.akeep<<','<<q.bkeep<<','
                      <<q.band<<','<<q.mixed<<",merged\n";
                int pair[2]={a,b};
                write(output,pair,2);write(output,&q.fused.patch,1);
                write(output,q.fused.points.data(),q.fused.points.size());
                current[a]=stats;
                state.attach(all,a,b,t,std::move(q.fused));
                depth[a]=round;targets[a]+=targets[b];targets[b]=0;
                index.joined(a,b);++accepted;
                if(stats.through>=250000){completed[a]=1;promoted++;}
            }
        }
        ledger.flush();searches.flush();attempts.flush();
        std::cout<<"round "<<round<<" tested "<<tried<<" joined "<<accepted<<" qualified "<<promoted
                 <<" before ownership at "<<seconds()<<" s"<<std::endl;
    }
    seed.save(dir);
    output.close();ledger.close();searches.close();attempts.close();
    check(output.good()&&ledger.good()&&searches.good()&&attempts.good(),"incomplete search output");
    fs::rename(dir/"growth.partial",dir/"growth.bin");
}
} // namespace gc
