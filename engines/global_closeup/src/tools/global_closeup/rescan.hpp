#pragma once
#include "stitch.hpp"

namespace gc {
// Search the original, still exposed half edges after a face-preserving
// partition. An edge introduced by splitting two incident triangles has
// an opposite copy with the same source endpoints. Neither is a new rim.
inline void exclude_split_edges(const OutputMesh &sheet,const Coast &c,vector<uint8_t> &used){
    if(!sheet.split_count)return;
    vector<uint8_t> split(sheet.m.nv);
    for(auto &s:sheet.sections)for(size_t i=s.v0+1;i<s.v1;i++)
        if(!norm2(sheet.coord(int(i))-sheet.coord(int(i-1)))){
            split[i-1]=1;split[i]=2;
        }
    auto first=[&](int v){return v-int(split[v]==2);};
    vector<std::pair<u64,int>> ids;
    for(int i=0;i<int(c.boundary.size());i++){
        auto e=c.boundary[i];
        if(split[e.u]&&split[e.v])ids.emplace_back(edge_key(first(e.u),first(e.v)),i);
    }
    std::sort(ids.begin(),ids.end());
    for(size_t i=1;i<ids.size();i++)if(ids[i-1].first==ids[i].first)
        used[ids[i-1].second]=used[ids[i].second]=1;
}

// Reject a proposed crossing before doing expensive profile reads. A
// quad that fails this test could not pass make_joint in either diagonal.
// Passing here is never evidence: every retained span is sampled below.
inline bool vacant_span(const OutputMesh &sheet,const Existing &world,const Added &installed,
                        Exposed a,Exposed b){
    auto aligned=[&](Face f,const Triangle &t){
        return std::min({dot(t.n,sheet.n[f.a]),dot(t.n,sheet.n[f.b]),dot(t.n,sheet.n[f.c])})>=.91f;
    };
    for(bool flip:{false,true}){
        Face f=flip?Face{a.v,a.u,b.u}:Face{a.v,a.u,b.v};
        Face g=flip?Face{a.u,b.v,b.u}:Face{a.v,b.v,b.u};
        auto x=face_geometry(sheet,f),y=face_geometry(sheet,g);
        if(aligned(f,x)&&aligned(g,y)&&!duplicate(x,y)&&
           !world.collides(x)&&!world.collides(y)&&!installed.collides(f)&&!installed.collides(g))return true;
    }
    return false;
}
inline void rescan(const fs::path &base,const fs::path &trial,const fs::path &out,
                   const fs::path &probability,const fs::path &ct,int threads,float radius,bool corners=false,bool islands=false,
                   bool small_pieces=false){
    check(!small_pieces||(corners&&islands),"small-piece scan needs full island evidence");
    check(threads>0&&threads<=64&&radius>=4&&radius<=32&&
          fs::exists(trial/"validation"/"audit.json")&&!fs::exists(out/"new_matches.bin")&&
          !fs::exists(out/"new_profiles.bin"),"invalid rescan settings");
    auto dir=trial.parent_path();
    vector<SpanProbe> jobs;
    vector<Flanks> flanks;
    vector<std::pair<u64,int>> order;
    {
        OutputMesh sheet;sheet.load_files(base,dir);
        Coast c;c.read_files(dir);
        vector<int>().swap(c.labels);
        auto map=load<StitchMap>(trial/"map.bin");
        check(map.size()==c.parts.size()&&sheet.excluded.empty(),"need a complete source");
        vector<uint8_t> large(map.size()),present(map.size()),used(c.boundary.size());
        std::ifstream table(trial/"result"/"components.csv");string line;
        check(bool(std::getline(table,line)),"missing component report");
        while(std::getline(table,line)){
            std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);
            int id,frame,yes;u64 before,after,joints,mixed;
            check(bool(row>>id>>frame>>before>>after>>joints>>mixed>>yes)&&!present.at(id)&&
                  map.at(id).component==id&&map[id].frame==frame&&
                  yes==int(before>=250000&&after>=250000&&mixed>=2),"invalid prior group");
            large[id]=uint8_t(yes);present[id]=1;
        }
        for(auto &m:map)if(!present.at(m.component))throw std::runtime_error("missing prior group");
        Added installed{sheet,{}};
        vector<u64> known;
        {
            auto prior=load<EdgeMatch>(dir/"matches.bin");
            for(auto &x:load<Applied>(trial/"joints.bin")){
                auto &m=prior.at(x.joint.match);
                used.at(m.first)=used.at(m.second)=1;
                installed.add(x.joint.first);installed.add(x.joint.second);
            }
            known.reserve(prior.size());
            for(auto &m:prior)known.push_back(edge_key(m.first,m.second));
            std::sort(known.begin(),known.end());
        }
        exclude_split_edges(sheet,c,used);
        auto &all=c.boundary;
        vector<Rim> samples(all.size());
        vector<int> donors;
        Bounds bounds;u64 included=0;
        for(int i=0;i<int(all.size());i++)if(!used[i]){
            auto &e=all[i];auto &p=c.parts[e.component];auto &m=map[e.component];
            if(m.depth>=6||(!small_pieces&&p.pixels<256)){used[i]=1;continue;}
            samples[i]=sheet.rim(e);bounds.add(samples[i].p);included++;
            if(!large[m.component])donors.push_back(i);
        }
        // An already exhausted partition is a valid recovery input. Avoid
        // constructing a lattice with empty bounds if all rims are locked.
        if(donors.empty()){
            save_data(out/"new_matches.bin",vector<EdgeMatch>{});
            save_data(out/"new_profiles.bin",vector<Profile>{});
            std::cout<<"no exposed donors in remaining depth"<<std::endl;
            return;
        }
        Lattice grid(bounds,10.f);
        for(int i=0;i<int(all.size());i++)if(!used[i]){
            auto &p=samples[i];auto &head=grid.heads[grid.index(p.p)];p.next=head;head=i;
        }
        std::cout<<"available "<<included<<" free edges, "<<donors.size()<<" on undersized pieces at "<<seconds()<<" s"<<std::endl;
        Existing world(sheet);
        vector<EdgeMatch> extra;
        // Test every facing pair in range. Mutual nearest-neighbour
        // selection on the old mesh can miss an open edge at a corner.
        constexpr size_t block=1024;
        for(size_t lo=0;lo<donors.size();){
            size_t hi=std::min(donors.size(),lo+block*2048);
            vector<vector<EdgeMatch>> parts((hi-lo+block-1)/block);
            parallel(threads,parts.size(),[&](size_t index){
                auto &more=parts[index];
                for(size_t t=lo+index*block;t<std::min(hi,lo+(index+1)*block);t++){
                    int i=donors[t],x=all[i].component;
                    auto &a=samples[i];
                    grid.visit(a.p,radius,[&](int head){
                        for(int j=head;j>=0;j=samples[j].next){
                            int y=all[j].component;
                            // Two distinct physical groups can be packed together
                            // before a receiver leaves that page. Never probe back
                            // into the same physical group or across a split edge.
                            if(map[x].component==map[y].component||
                               (!islands&&(map[x].frame==map[y].frame||c.parts[x].section==c.parts[y].section))||
                               (i>=j&&!large[map[y].component]))continue;
                            auto &b=samples[j];V d=b.p-a.p;
                            float len2=norm2(d);
                            if(len2>radius*radius||len2<.0625f)continue;
                            float cosine=dot(a.n,b.n),facing=-dot(a.out,b.out);
                            if(cosine<.93f||(!corners&&facing<.38f))continue;
                            float da=dot(d,a.n),db=dot(d,b.n),dn=std::abs(da+db)*.5f;
                            if(dn>1.5f||std::max(std::abs(da),std::abs(db))>4.f)continue;
                            float u=dot(d,a.out),v=-dot(d,b.out);
                            if(u<-.25f||v<-.25f||u+v<.3f)continue;
                            if(facing<.38f){
                                float gap=std::sqrt(len2);
                                if(!corner_shape(gap,dn,cosine,facing)||std::min(u,v)<.25f*gap)continue;
                            }
                            if(len2>256&&(cosine<.96f||dn>1.25f||facing<.5f))continue;
                            if(len2>324&&std::min(u,v)<.4f*std::sqrt(len2))continue;
                            if(len2>576&&(cosine<.97f||dn>1||facing<.65f))continue;
                            if(std::binary_search(known.begin(),known.end(),edge_key(i,j)))continue;
                            if(!vacant_span(sheet,world,installed,all[i],all[j]))continue;
                            more.push_back({x<y?i:j,x<y?j:i,std::sqrt(len2),dn,cosine,facing});
                        }
                    });
                }
            });
            for(auto &v:parts)extra.insert(extra.end(),v.begin(),v.end());
            lo=hi;
            std::cout<<"tested "<<lo<<"/"<<donors.size()<<" new spans "<<extra.size()
                     <<" at "<<seconds()<<" s"<<std::endl;
        }
        check(extra.size()+known.size()<INT32_MAX,"too many edges");
        jobs.reserve(extra.size());order.reserve(extra.size());
        if(corners)flanks.resize(extra.size());
        for(int k=0;k<int(extra.size());k++){
            auto &x=extra[k];
            auto &a=samples[x.first],&b=samples[x.second];
            jobs.push_back({a.p,b.p,a.n,b.n});
            if(x.facing<.38f){
                auto quarter=[&](Exposed e){return (sheet.point(e.v)-sheet.point(e.u))*.25f;};
                flanks[k]={quarter(all[x.first]),quarter(all[x.second])};
            }
            order.emplace_back(morton((a.p+b.p)*.5f),k);
        }
        save_data(out/"new_matches.bin",extra);
    }
    Scan field(probability),raw(ct);
    auto profiles=sample_profiles(field,raw,jobs,order,std::min(threads,12),&flanks);
    save_data(out/"new_profiles.bin",profiles);
}
} // namespace gc
