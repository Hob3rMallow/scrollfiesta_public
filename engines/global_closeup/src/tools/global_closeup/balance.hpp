#pragma once
#include "mend.hpp"

namespace gc {
// Project the two orthogonal grid legs onto a slightly narrower metric band.
// The closest Jacobian is U clamp(S) V^T. Computing the two spectral factors
// of J^T J needs no per-cell matrix allocations. A triangle already lying
// inside the inner band exerts no force.
struct BandTerm {
    Face face;
    float mass;
    bool protected_face,can_move;
    static bool across(const Node &a,const Node &b){return a.u!=b.u&&a.v!=b.v;}
    static Face legs(const Result &r,Face f){
        auto &p=r.points;
        if(across(p[f.a],p[f.b]))return {f.c,f.a,f.b};
        if(across(p[f.a],p[f.c]))return {f.b,f.c,f.a};
        return f;
    }
    bool correction(const Result &r,V &a,V &b,V &c)const{
        auto [i,j,k]=legs(r,face);
        auto &p=r.points;
        V u=p[j].p-p[i].p,v=p[k].p-p[i].p;
        double ss=r.patch.step*r.patch.step;
        double x=dot(u,u)/ss,y=dot(v,v)/ss,z=dot(u,v)/ss;
        double delta=std::sqrt((x-y)*(x-y)+4*z*z);
        double high=.5*(x+y+delta),low=.5*(x+y-delta);
        if(low<.16 || high>3.6 || (low>=.93*.93&&high<=1.09*1.09))return false;
        auto factor=[](double lambda){
            double sigma=std::sqrt(lambda);
            return std::clamp(sigma,.93,1.09)/sigma-1.;
        };
        double lo=factor(low),gradient=delta>1.e-7?(factor(high)-lo)/delta:0.;
        V e=u*float(lo+gradient*(x-low))+v*float(gradient*z);
        V f=v*float(lo+gradient*(y-low))+u*float(gradient*z);
        a=(e+f)*(-1.f/3);b=a+e;c=a+f;
        return true;
    }
};

struct BalanceStats:Conditioning {
    u64 originally_good=0,good=0,reverted=0;
};
inline BalanceStats balance_metric(Result &r,bool protect,bool local_charts=false){
    vector<BandTerm> terms;
    double total=0,accepted=0;
    BalanceStats out;
    triangles(r,[&](Face f){
        auto q=metric(r,f);
        bool pass=q.valid&&q.band;
        total+=q.area;
        if(pass){accepted+=q.area;out.originally_good++;}
        auto &p=r.points;
        auto &a=p[f.a],&b=p[f.b],&c=p[f.c];
        V n=cross(b.p-a.p,c.p-a.p);
        double size=q.area*2,ss=r.patch.step*r.patch.step;
        bool smooth=a.component()==b.component()&&a.component()==c.component()&&
             size>.50*ss&&size<1.85*ss&&
             std::min({dot(n,a.n),dot(n,b.n),dot(n,c.n)})>=.76*size;
        terms.push_back({f,float(q.area),pass&&protect,smooth});
    });
    if(total<=0)return out;
    out.good=out.originally_good;
    out.before=out.after=out.original_band=accepted/total;
    if(out.good==terms.size()||(!protect&&out.before>=.9))return out;
    // Only the neighbourhood of a defect needs adjustments. Limit the
    // calculation to two incident rings, freeze the rest of the section.
    const size_t n=r.points.size();
    vector<uint8_t> near(n,3);
    for(auto &t:terms)if(t.can_move&&!metric(r,t.face).band)
        for(int i:{t.face.a,t.face.b,t.face.c})near[i]=0;
    for(int d=0;d<2;d++)for(auto &t:terms)if(t.can_move){
        auto f=t.face;
        if(std::min({near[f.a],near[f.b],near[f.c]})==d)
            for(int i:{f.a,f.b,f.c})near[i]=std::min(near[i],uint8_t(d+1));
    }
    struct Variable {
        V anchor{},accum{},best{};
        int id=0,degree=0,used=0;
        int locks[8]{};
    };
    vector<int> address(n,-1),patch;
    vector<Variable> nodes;
    for(int i=0;i<int(n);i++)if(near[i]<=2){
        address[i]=int(nodes.size());
        auto p=r.points[i].p;
        nodes.push_back({p,{},p,i});
    }
    if(nodes.empty())return out;
    double fixed_mass=0,fixed_good=0;u64 fixed_count=0;
    for(int i=0;i<int(terms.size());i++){
        auto &t=terms[i];auto f=t.face;
        if(std::min({near[f.a],near[f.b],near[f.c]})==3){
            fixed_mass+=t.mass;
            if(metric(r,f).band){fixed_good+=t.mass;fixed_count++;}
            continue;
        }
        patch.push_back(i);
        if(t.protected_face)for(int k:{f.a,f.b,f.c})if(address[k]>=0){
            auto &v=nodes[address[k]];
            if(v.degree==8)throw std::runtime_error("invalid grid incidence");
            v.locks[v.degree++]=i;
        }
    }
    double best=out.before;
    // Joint proposals are fitted directly from the original triangles, so
    // the trust radius is relative to those observations. Never compound
    // this extra allowance on a conditioned or inherited frame.
    const int iterations=local_charts?36:(protect?10:36);
    for(int iteration=1;iteration<=iterations;iteration++){
        for(auto &v:nodes){v.accum={};v.used=0;}
        for(int k:patch){
            auto &term=terms[k];
            if(!term.can_move)continue;
            V a,b,c;
            if(!term.correction(r,a,b,c))continue;
            auto add=[&](int id,V d){
                int j=address[id];if(j<0)return;
                nodes[j].accum=nodes[j].accum+d;nodes[j].used++;
            };
            auto f=BandTerm::legs(r,term.face);
            add(f.a,a);add(f.b,b);add(f.c,c);
        }
        // Project onto the original observation's tangent plane, always
        // bounding the total displacement from that observation. A vertex
        // step is shortened or reverted if it would break any protected face.
        size_t changed=0;
        for(auto &v:nodes){
            if(!v.used)continue;
            auto &p=r.points[v.id];V prev=p.p;
            V offset=prev-v.anchor+v.accum*(.91f/v.used);
            offset=(offset-p.n*dot(offset,p.n))*(p.support()==0?.985f:.995f);
            float distance=len(offset);
            float limit=local_charts?std::min(.25f*r.patch.step,.93f):
                        std::min(.38f*r.patch.step,p.support()==0?.43f:.81f);
            if(distance>limit)offset=offset*(limit/distance);
            V step=(v.anchor+offset)-prev;
            for(int trial=0;trial<6;trial++){
                p.p=prev+step;
                bool ok=true;
                for(int j=0;j<v.degree;j++)if(!metric(r,terms[v.locks[j]].face).band){ok=false;break;}
                if(ok)break;
                p.p=prev;step=step*.5f;out.reverted++;
            }
            changed+=norm2(p.p-prev)>1.e-12f;
        }
        if(!changed)break;
        out.iterations=iteration;
        if(iteration!=1&&iteration!=3&&iteration!=6&&iteration!=10&&iteration!=20&&iteration!=36)continue;
        u64 good=fixed_count;
        double mass=fixed_mass,valid=fixed_good,original=fixed_good;
        for(int i:patch){
            auto &t=terms[i];auto q=metric(r,t.face);
            mass+=q.area;
            if(q.band&&q.valid){good++;valid+=q.area;original+=t.mass;}
            else if(t.protected_face)throw std::runtime_error("lost protected triangle");
        }
        double score=std::min(valid/mass,original/total);
        if((protect&&good>out.good&&score>=.90)||(!protect&&score>best)){
            best=score;out.good=good;out.after=valid/mass;out.original_band=original/total;
            for(auto &v:nodes)v.best=r.points[v.id].p;
        }
        if((!protect&&best>=.92)||good==terms.size())break;
    }
    for(auto &v:nodes){
        r.points[v.id].p=v.best;
        out.largest_adjustment=std::max(out.largest_adjustment,double(len(v.best-v.anchor)));
    }
    return out;
}

struct Adjustment {
    BalanceStats stats;
    int step=0;
    double measured=1,extra=1;
    u64 before=0,after=0;
    const char *decision="unchanged";
};

inline void balance(const fs::path &layout,const fs::path &base,const fs::path &dir,
                    const fs::path &extra,int threads){
    check(threads>0&&threads<=32&&!fs::exists(dir/"active")&&extra!="-"&&
          !fs::exists(base/"active"/"trace.path")&&!fs::exists(base/"balance.csv"),
          "balance needs an unadjusted section generation");
    Input in;in.open(layout,dir);
    Atlas atlas(in);atlas.prepare(base,dir,"-");
    // Restore only the refused registrations. Never compound corrections on
    // an already adjusted section or one that changed in a later transfer.
    vector<uint8_t> retry(atlas.grids.size()),skip(retry.size()),needed(in.region.size());
    std::ifstream ledger(dir/"prior.csv");string line;
    check(bool(std::getline(ledger,line)),"missing conditioning ledger");
    while(std::getline(ledger,line)){
        auto why=line.substr(line.rfind(',')+1);
        int k=atlas.by_id.at(std::stoi(line));
        if(why=="extended")skip[k]=1;
        if(why=="stretch"||why=="lost_support"||why=="lost_seam"||why=="breaks_sheet")retry[k]=1;
    }
    check(ledger.eof(),"bad conditioning ledger");
    if(fs::exists(base/"transfers.csv")){
        std::ifstream changes(base/"transfers.csv");
        check(bool(std::getline(changes,line)),"missing transfers");
        while(std::getline(changes,line)){
            if(line.substr(line.rfind(',')+1)!="merged")continue;
            std::replace(line.begin(),line.end(),',',' ');
            std::istringstream row(line);int round,a,b;
            check(bool(row>>round>>a>>b),"bad transfer");skip[atlas.by_id.at(a)]=skip[atlas.by_id.at(b)]=1;
        }
        check(changes.eof(),"incomplete transfers");
    }
    vector<int> todo;
    for(int i=0;i<int(retry.size());i++){
        auto &s=atlas.sections[i];
        if(s.parts.empty()||skip[i])continue;
        todo.push_back(i);
        if(retry[i])for(auto &p:s.parts)for(int id:p.charts)needed[id]=1;
    }
    atlas.evidence.open(extra,in,atlas.facts,&needed);
    std::ofstream audit(dir/"balance.csv");
    audit<<"section,step,retry,iterations,shortened_steps,max_displacement,initial_band,final_band,"
            "original_mass_in_band,passing_before,passing_after,measured,registered,before,after,verdict\n"
         <<std::setprecision(10);
    u64 extensions=0,adjusted=0,extra_pixels=0,extra_faces=0;
    for(size_t lo=0;lo<todo.size();){
        size_t hi=lo,cost=0;
        while(hi<todo.size()&&hi<lo+1536&&cost<1800000)cost+=atlas.grids[todo[hi++]].patch.data;
        vector<Adjustment> trials(hi-lo);
        parallel(threads,trials.size(),[&](size_t j){
            int k=todo[lo+j];auto &t=trials[j];auto &r=atlas.grids[k];auto &s=atlas.sections[k];
            t.step=int(r.patch.step);
            if(retry[k]&&atlas.supplement(s)){
                auto current=connected_size(r,in,atlas.owner);
                t.before=current.total;
                std::set<int> checked;
                for(int h:{int(r.patch.step),1,2,3}){
                    if(!checked.insert(h).second)continue;
                    if(h<int(r.patch.step)&&(r.patch.data>60000||r.patch.faces>35000))continue;
                    t.step=h;
                    Result trial=atlas.fit_section(s,h,8,true);
                    if(!trial.patch.data){t.decision="absent";continue;}
                    t.stats=balance_metric(trial,false);
                    if(std::min(t.stats.original_band,t.stats.after)<.90){t.decision="stretch";continue;}
                    auto support=remaining(r,GridView(trial),{});
                    t.measured=support.share();t.extra=support.other();
                    if(t.measured<.96||t.extra<.94){t.decision="support";continue;}
                    auto proposed=connected_size(trial,in,atlas.owner);
                    t.after=proposed.total;
                    if(t.after<=t.before){t.decision="no_gain";continue;}
                    if(proposed.qualified<current.qualified||proposed.largest<current.largest){
                        t.decision="breaks_sheet";continue;
                    }
                    if(s.parts.size()>1&&!keeps_contacts(r,trial,in)){t.decision="lost_seam";continue;}
                    Atlas::rebase(s,trial);r=std::move(trial);t.decision="registered";return;
                }
                return;
            }
            // Existing fitted triangles keep every UV address and label.
            // A change must strictly increase their count and preserve every
            // passing triangle, so no existing seam or component can be cut.
            if(!r.patch.data)return;
            t.stats=balance_metric(r,true);
            if(t.stats.good>t.stats.originally_good)t.decision="repaired";
        });
        for(size_t j=0;j<trials.size();j++){
            int k=todo[lo+j];auto &t=trials[j];auto &v=t.stats;
            if(!std::strcmp(t.decision,"registered")){extensions++;extra_pixels+=t.after-t.before;}
            if(!std::strcmp(t.decision,"repaired")){adjusted++;extra_faces+=v.good-v.originally_good;}
            audit<<atlas.grids[k].patch.id<<','<<t.step<<','<<int(retry[k])<<','<<v.iterations<<','
                 <<v.reverted<<','<<v.largest_adjustment<<','<<v.before<<','<<v.after<<','<<v.original_band
                 <<','<<v.originally_good<<','<<v.good<<','<<t.measured<<','<<t.extra<<','<<t.before
                 <<','<<t.after<<','<<t.decision<<'\n';
        }
        lo=hi;audit.flush();
        std::cout<<"balanced "<<lo<<"/"<<todo.size()<<" repaired "<<adjusted<<" +"<<extra_faces
                 <<" faces, registered "<<extensions<<" +"<<extra_pixels<<" px before ownership at "
                 <<seconds()<<" s"<<std::endl;
    }
    audit.close();check(audit.good(),"incomplete balance audit");
    atlas.save(dir);
}
} // namespace gc
