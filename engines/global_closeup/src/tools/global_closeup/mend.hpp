#pragma once
#include "transfer.hpp"

namespace gc {
struct Mend {
    string verdict="unchanged";
    Conditioning stats;
    u64 before=0,after=0;
    double measured=1,registered=1;
    int step=0;
};
inline void mend(const fs::path &layout,const fs::path &base,const fs::path &dir,
                 const fs::path &extra,int threads){
    check(threads>0&&threads<=64&&!fs::exists(dir/"active")&&extra!="-","refit arguments");
    Input in;in.open(layout,dir);
    Atlas atlas(in);atlas.prepare(base,dir,extra);
    vector<int> queue;std::set<int> ids;
    std::ifstream review(dir/"prior.csv");
    string line;check(bool(std::getline(review,line)),"no restoration audit");
    while(std::getline(review,line)){
        string why=line.substr(line.rfind(',')+1);
        if(why!="stretch"&&why!="lost_support"&&why!="no_fit"&&why!="lost_seam"&&why!="breaks_sheet")continue;
        int source=atlas.by_id.at(std::stoi(line));
        for(int chart:in.groups[source].charts)ids.insert(atlas.owner[chart]);
    }
    for(int k:ids)if(k>=0&&atlas.supplement(atlas.sections[k]))queue.push_back(k);
    check(review.eof(),"incomplete restoration ledger");
    std::cout<<"condition "<<queue.size()<<" previously refused sections at "<<seconds()<<" s"<<std::endl;
    std::ofstream audit(dir/"conditioning.csv");
    audit<<"section,step,iterations,max_displacement,initial_band,final_band,original_mass_in_band,"
            "retained,retained_extra,before,after,verdict\n"<<std::setprecision(9);
    u64 gain=0,accepted=0;
    for(size_t lo=0;lo<queue.size();){
        size_t hi=lo,work=0;
        while(hi<queue.size()&&hi<lo+1024&&work<2500000)work+=atlas.grids[queue[hi++]].patch.faces;
        vector<Mend> tests(hi-lo);
        parallel(threads,hi-lo,[&](size_t j){
            int i=queue[lo+j];
            auto &s=atlas.sections[i];auto &old=atlas.grids[i];auto &test=tests[j];
            auto current=connected_size(old,in,atlas.owner);
            test.before=current.total;
            // Finer observed sampling can restore the inside of a short bend.
            // A successful fit is decided by retained area, never candidate count.
            for(int h=old.patch.step;h>=1;h/=2){
                if(h<int(old.patch.step)&&(old.patch.data>60000||old.patch.faces>90000))break;
                if(h==1&&old.patch.faces>12000&&h<int(old.patch.step))break;
                test.step=h;
                auto fresh=atlas.fit_section(s,h,8);
                if(!fresh.patch.data){test.verdict="no_fit";continue;}
                test.stats=condition(fresh);
                if(std::min(test.stats.after,test.stats.original_band)<.90){test.verdict="stretch";continue;}
                auto kept=remaining(old,GridView(fresh),{});
                test.measured=kept.share();test.registered=kept.other();
                if(test.measured<.96||test.registered<.94){test.verdict="lost_support";continue;}
                auto after=connected_size(fresh,in,atlas.owner);
                test.after=after.total;
                if(after.total<=current.total){test.verdict="no_gain";continue;}
                if(after.largest<current.largest||after.qualified<current.qualified){
                    test.verdict="breaks_sheet";continue;
                }
                if(s.parts.size()>1&&!keeps_contacts(old,fresh,in)){test.verdict="lost_seam";continue;}
                Atlas::rebase(s,fresh);
                old=std::move(fresh);test.verdict="extended";break;
            }
        });
        for(size_t j=0;j<tests.size();j++){
            auto &m=tests[j];auto &s=m.stats;
            audit<<atlas.grids[queue[lo+j]].patch.id<<','<<m.step<<','<<s.iterations<<','<<s.largest_adjustment
                 <<','<<s.before<<','<<s.after<<','<<s.original_band<<','<<m.measured<<','<<m.registered
                 <<','<<m.before<<','<<m.after<<','<<m.verdict<<'\n';
            if(m.verdict=="extended"){++accepted;gain+=m.after-m.before;}
        }
        lo=hi;audit.flush();
        std::cout<<"conditioned "<<lo<<"/"<<queue.size()<<" extended "<<accepted<<" gained "<<gain
                 <<" before ownership at "<<seconds()<<" s"<<std::endl;
    }
    audit.close();check(audit.good(),"conditioning ledger");atlas.save(dir);
}
} // namespace gc
