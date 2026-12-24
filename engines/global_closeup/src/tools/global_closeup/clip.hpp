#pragma once
#include "packing.hpp"
#include "repartition.hpp"

namespace gc {
// The branch is a compact difference to a fixed physical mesh. Re-open both
// the moved part and its remainder before any of the selected joins can score.
struct Clipping {
    vector<Portion> chosen;
    vector<u32> anchor_corners;
    vector<int> excluded;
    u64 old_pixels=0;
    void select(const Separation &engine,const fs::path &base,const fs::path &dest,
                int links,int threads,bool preserve,bool exact){
        auto &s=engine.sheet;
        auto &c=engine.coast;
        for(auto &p:c.parts)old_pixels+=p.pixels;
        bool chains=fs::exists(dest/"paths.i32");
        vector<Portion> measurements;
        if(!chains)measurements=engine.measure(threads);
        std::set<std::pair<int,int>> filter;
        bool replay=fs::exists(dest/"approved.i32");
        if(replay){
            auto allowed=load<std::array<int,2>>(dest/"approved.i32");
            for(auto item:allowed)filter.emplace(item[0],item[1]);
            check(filter.size()==allowed.size(),"repeated split");
        }
        std::unordered_map<int,int> depth;
        std::ifstream poses(base/"active"/"placements.csv");string line;
        check(bool(std::getline(poses,line)),"need source depths");
        while(std::getline(poses,line)){
            int k=std::stoi(line.substr(line.find(',')+1));
            int d=std::stoi(line.substr(line.rfind(',')+1));
            depth[k]=d;
        }
        auto slot=[&](int k){return c.parts[k].section;};
        auto rank=[&](const Portion &x){
            return engine.offer(x)*std::min(1.,x.support/5.)*std::min(1.,x.span/20.);
        };
        vector<int> order;
        for(size_t i=0;i<measurements.size();i++){
            auto &x=measurements[i];
            if(x.id<0||c.parts[x.id].pixels>=250000||x.support<links||x.span<6||
               x.cut<=0||x.cut>.045*x.moved||rank(x)<=0)continue;
            if(replay&&!filter.count({x.index,x.id}))continue;
            if(std::max(depth.at(s.sections[slot(x.id)].id),depth.at(s.sections[slot(x.anchor)].id))>=6)continue;
            order.push_back(int(i));
        }
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){
            return rank(measurements[a])>rank(measurements[b]);
        });
        vector<uint8_t> occupied(s.sections.size());
        for(int i:order){
            auto &x=measurements[i];
            auto u=slot(x.anchor),v=slot(x.id);
            if(occupied[v]||occupied[u]==2||(occupied[u]&&c.parts[x.anchor].pixels<250000))continue;
            occupied[v]=2;occupied[u]=1;
            chosen.push_back(x);
        }
        bool packed=chains&&fs::exists(dest/"pack.i32");
        if(packed){
            ContourPacking(engine,preserve,exact).plan(dest,links,depth,chosen,filter,replay);
        }else if(chains){
            // A graph nomination is only a hint. Re-evaluate the actual
            // footprint, area, authorised depth and independent supports.
            auto routes=load<std::array<int,2>>(dest/"paths.i32");
            for(auto r:routes){
                if(replay&&!filter.count({r[0],r[1]}))continue;
                auto &p=engine.proposals.at(r[0]);
                int b=r[1];check(b==p.a||b==p.b,"invalid path");
                int a=p.a==b?p.b:p.a;
                check(slot(a)!=slot(b)&&occupied[slot(b)]==0&&
                      std::max(depth.at(s.sections[slot(b)].id),depth.at(s.sections[slot(a)].id))<6,
                      "path would duplicate or exceed depth");
                occupied[slot(b)]=2;
                Portion x;x.index=r[0];x.id=b;x.anchor=a;chosen.push_back(x);
            }
        }
        if(replay)check(chosen.size()==filter.size(),"nominations changed during rollback");
        std::cout<<"selected "<<chosen.size()<<" candidate cuts at "<<seconds()<<" s"<<std::endl;
        if(!packed)parallel(threads,chosen.size(),[&](size_t j){
            auto &x=chosen[j];
            SplitPiece donor(s,c,engine.trees,engine.matches,x.id);
            auto r=donor.fit(engine.proposals[x.index],x.index,true,&engine.touching[engine.locks[x.anchor]]);
            if(chains){
                check(r.verdict=="measured"&&r.support>=links&&r.span>=6&&r.moved>=256&&!r.excluded.empty()&&
                      r.cut<=std::min(3000.,.045*r.moved),"path does not survive exact clipping");
                if(c.parts[x.id].pixels>=250000){
                    double total=double(c.parts[x.id].pixels);
                    double loss=total-r.moved;
                    check(engine.credits[x.id]==0&&c.parts[x.anchor].pixels<250000&&
                          r.moved>=251000&&r.moved>=.97*total&&r.cut<=.005*total&&
                          loss<=.20*engine.credits[x.anchor],"unsafe cut of an existing main");
                }
                x=std::move(r);return;
            }
            check(r.verdict=="measured"&&r.contact==x.contact&&r.moved==x.moved&&r.cut==x.cut&&
                  !r.excluded.empty(),"irreproducible partition");
            x.excluded.swap(r.excluded);
            x.corners.swap(r.corners);
            x.diagonals.swap(r.diagonals);
        });
        for(auto &x:chosen){
            const auto &p=engine.proposals.at(x.index);
            x.donor_to_anchor=x.id==p.b?p.relative:inverse(p.relative);
            excluded.insert(excluded.end(),x.excluded.begin(),x.excluded.end());
        }
        std::sort(excluded.begin(),excluded.end());
        // A face between two separately placed portions can lie on both
        // cut contours. Charge the missing face once in the global ledger.
        excluded.erase(std::unique(excluded.begin(),excluded.end()),excluded.end());
    }

    void reindex(OutputMesh &sheet,Coast &before,vector<EdgeMatch> &matches,
                 const fs::path &dir,const fs::path &dest,int threads,bool preserve,bool extend=false,
                 const fs::path &extra={})const{
        check(!extend||preserve,"additional cuts must preserve every face");
        auto profiles=load<Profile>(dir/"profiles.bin");
        if(!extra.empty()){
            check(extend,"supplement needs an existing placement");
            auto additional=load<Profile>(extra/"new_profiles.bin");
            profiles.insert(profiles.end(),additional.begin(),additional.end());
        }
        check(profiles.size()==matches.size(),"profile mismatch");
        auto original=sheet.m.nv;
        const size_t seen_probes=matches.size();
        vector<int> mapping;
        if(preserve){
            vector<u32> vertices=std::move(anchor_corners);
            vector<int> debits;
            for(auto &x:chosen){
                check(!x.corners.empty()||(extend&&x.excluded.empty()&&x.diagonals.empty()&&
                      x.moved==double(before.parts.at(x.id).pixels)),"partition has no common border");
                vertices.insert(vertices.end(),x.corners.begin(),x.corners.end());
                debits.insert(debits.end(),x.diagonals.begin(),x.diagonals.end());
            }
            std::sort(vertices.begin(),vertices.end());std::sort(debits.begin(),debits.end());
            save_data(dest/"excluded.i32",vector<int>{});
            // A further split must leave every already split vertex
            // untouched. Its new corner addresses still refer to the
            // same original face order. Save one cumulative replay list.
            size_t inherited=sheet.split_count;
            if(extend){
                vector<u32> all=load<u32>(dir/"split_corners.u32");
                for(auto at:vertices){
                    int v=sheet.m.faces[at];
                    auto p=sheet.coord(v);
                    check((!v||norm2(p-sheet.coord(v-1)))&&
                          (size_t(v)+1>=sheet.m.nv||norm2(p-sheet.coord(v+1))),"would split a prior corner twice");
                }
                all.insert(all.end(),vertices.begin(),vertices.end());
                std::sort(all.begin(),all.end());
                check(std::adjacent_find(all.begin(),all.end())==all.end(),"duplicate inherited corner");
                save_data(dest/"split_corners.u32",all);
                debits.insert(debits.end(),sheet.split_diagonals.begin(),sheet.split_diagonals.end());
                std::sort(debits.begin(),debits.end());
                sheet.split_count=0;
            }else save_data(dest/"split_corners.u32",vertices);
            save_data(dest/"split_diagonals.i32",debits);
            mapping=sheet.partition(vertices,std::move(debits),true);
            sheet.split_count+=inherited;
        }else{
            save_data(dest/"excluded.i32",excluded);
            mapping=sheet.trim(excluded);
        }
        // Do not search through a new gap made by the operation itself.
        // Only transfer probes on oriented, still-exposed edges with precisely
        // the same endpoints. A refused contact cannot be promoted by clipping.
        vector<int> remap(before.boundary.size(),-1);
        if(!extend)vector<int>().swap(before.labels);
        vector<uint8_t> seen(before.boundary.size());
        auto directed=[](int u,int v){return (u64(u)<<32)|u32(v);};
        std::unordered_map<u64,int> requested;
        requested.reserve(matches.size()*2);
        for(auto &m:matches)for(int i:{m.first,m.second}){
            if(seen[i])continue;
            seen[i]=1;
            auto &b=before.boundary[i];int u=preserve?b.u:mapping[b.u],v=preserve?b.v:mapping[b.v];
            if(u>=0&&v>=0&&!requested.emplace(directed(u,v),i).second)
                throw std::runtime_error("old edge appears twice");
        }
        if(!preserve)vector<int>().swap(mapping);
        vector<uint8_t>().swap(seen);
        Coast now;now.extract(sheet,threads);now.save(sheet,dest);
        if(extend){
            check(now.labels.size()==before.labels.size(),"lost faces during further cut");
            vector<int> ancestor(now.parts.size(),-1);
            for(size_t i=0;i<now.labels.size();i++){
                auto &old=ancestor[now.labels[i]];
                if(old<0)old=before.labels[i];
                else if(old!=before.labels[i])throw std::runtime_error("a split merged two original islands");
            }
            check(std::find(ancestor.begin(),ancestor.end(),-1)==ancestor.end(),"unmapped new island");
            save_data(dest/"ancestor.i32",ancestor);
            vector<int>().swap(before.labels);
        }
        for(int i=0;i<int(now.boundary.size());i++){
            auto &b=now.boundary[i];
            auto it=requested.find(preserve?directed(mapping[b.u],mapping[b.v]):directed(b.u,b.v));
            if(it!=requested.end()){
                check(remap[it->second]<0,"reused an original rim probe");
                remap[it->second]=i;
            }
        }
        requested.clear();requested.rehash(0);
        std::ofstream selected(dest/"clips.csv");
        selected<<"proposal,anchor,donor,new_anchor,new_donor,links,span,moved,remainder,cut,measured_cut,faces,donor_pixels,new_donor_pixels";
        if(preserve)selected<<",hint_cos,hint_sin,hint_tx,hint_ty";
        selected<<'\n'<<std::setprecision(17);
        for(auto &x:chosen){
            auto e=matches.at(x.contact);
            if(before.boundary[e.first].component==x.id)std::swap(e.first,e.second);
            auto current=[&](int k){return remap[k]<0?-1:now.boundary[remap[k]].component;};
            int a=current(e.first),b=current(e.second);
            check(before.boundary[e.first].component==x.anchor&&before.boundary[e.second].component==x.id&&
                  b>=0&&a!=b&&profiles.at(x.contact).clear(),"lost nominated seam");
            if(preserve&&x.corners.empty())
                check(now.parts[b].pixels==before.parts[x.id].pixels,"whole placement lost area");
            selected<<x.index<<','<<x.anchor<<','<<x.id<<','<<a<<','<<b<<','<<x.support<<','<<x.span<<','
                    <<x.moved<<','<<x.rest<<','<<x.cut<<','<<x.observed<<','<<x.excluded.size()<<','
                    <<before.parts[x.id].pixels<<','<<now.parts[b].pixels;
            if(preserve){
                auto t=x.donor_to_anchor;
                selected<<','<<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty;
            }
            selected<<'\n';
        }
        selected.close();check(selected.good(),"clip ledger");
        size_t kept=0;
        for(size_t i=0;i<matches.size();i++){
            auto m=matches[i];m.first=remap[m.first];m.second=remap[m.second];
            if(m.first<0||m.second<0)continue;
            matches[kept]=m;profiles[kept]=profiles[i];kept++;
        }
        matches.resize(kept);profiles.resize(kept);
        save_data(dest/"matches.bin",matches);save_data(dest/"profiles.bin",profiles);
        u64 pixels=0;for(auto &p:now.parts)pixels+=p.pixels;
        check(preserve?pixels==old_pixels:pixels<=old_pixels,"inconsistent partition area");
        if(preserve)check(kept==seen_probes,"lost preserved profile");
        std::ofstream stats(dest/"partition.json");
        stats<<"{\n  \"before\": "<<old_pixels<<", \"retained\": "<<pixels<<", \"pixels_removed\": "
             <<old_pixels-pixels<<", \"cuts\": "<<chosen.size()<<",\n  \"faces_removed\": "<<sheet.excluded.size()
             <<", \"vertices_removed\": "<<(preserve?0:original-sheet.m.nv)<<", \"split_vertices\": "<<sheet.split_count
             <<", \"inherited_probes\": "<<kept<<"\n}\n";
        stats.close();check(stats.good(),"cut statistics");
        std::cout<<"removed "<<sheet.excluded.size()<<" faces and "<<old_pixels-pixels<<" pixels along "
                 <<chosen.size()<<" nominated cuts at "<<seconds()<<" s"<<std::endl;
    }
};
inline void clip(const fs::path &base,const fs::path &dir,const fs::path &dest,int min_links,int threads,
                 bool preserve=false,bool exact=false){
    check(!exact||(preserve&&fs::exists(dest/"reserve.i32")&&fs::exists(dest/"pack.i32")),
          "contour fit needs a complete partition plan");
    check(threads>0&&threads<=64&&min_links>=2&&!fs::exists(dir/"excluded.i32")&&
          !fs::exists(dest/"excluded.i32"),"invalid clipping source or destination");
    Coast coast;coast.read_files(dir);
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,coast);
    OutputMesh sheet;sheet.load_files(base,dir);
    Clipping changes;
    {
        auto trees=plane::build(sheet,coast,threads);
        Separation engine(sheet,coast,trees,matches,dir);
        if(preserve&&fs::exists(dest/"reserve.i32")){
            // Whole neighbours are also paths to potential new donors.
            // Append them behind the survey so every saved survey ID is
            // stable. Only the final stitcher can allocate an actual seam.
            auto whole=read_proposals(dir);
            std::cout<<"whole paths begin at "<<engine.proposals.size()<<", count "<<whole.size()<<std::endl;
            for(auto &p:whole)engine.proposals.push_back(std::move(p));
        }
        changes.select(engine,base,dest,min_links,threads,preserve,exact);
    }
    changes.reindex(sheet,coast,matches,dir,dest,threads,preserve);
}
} // namespace gc
