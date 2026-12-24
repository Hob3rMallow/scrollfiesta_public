#pragma once
#include "common.hpp"
#include <sstream>

namespace gc {
struct Components {
    vector<int> root,weight;
    vector<u64> pixels;
};
// Recount the exported mesh at unit pixel centres. An h by h square contributes
// h(h+1)/2 centres per half, with the h diagonal centres counted only once.
// Also build components by shared edges. A point contact cannot earn a rescue.
struct SectionCount {
    int id,step;
    size_t v0,v1,f0,f1;
    double offset;
    size_t pieces=0,tray_pieces=0,components=0,large=0,qualified=0;
    u64 pixels=0,tray=0,connected_tray=0,joined_px=0;
    void count(const GCInput &m,const vector<int> &regions,const vector<int> &chart,
               vector<uint8_t> &good,int gap,u64 limit,Components *details=nullptr,
               const vector<int> *split_diagonals=nullptr){
        if(f0==f1)return;
        int n=int(f1-f0);
        vector<int> parent(n,-1),weight(n,step*(step+1)/2);
        // The two sides of a cut can now have independent UVs. A cell
        // centre on their former diagonal still belongs to one side only.
        if(split_diagonals){
            auto it=std::lower_bound(split_diagonals->begin(),split_diagonals->end(),int(f0));
            for(;it!=split_diagonals->end()&&size_t(*it)<f1;++it)weight[size_t(*it)-f0]-=step;
        }
        vector<unsigned char> touches(n);
        vector<std::array<int,4>> edge(v1-v0,{-1,-1,-1,-1});
        vector<int> columns;
        auto find=[&](int i){
            while(parent[i]>=0){
                int a=parent[i];
                if(parent[a]>=0)parent[i]=parent[a];
                i=a;
            }
            return i;
        };
        for(int i=0;i<n;++i){
            auto f=m.faces+3*(f0+i);
            int left=INT32_MAX,source=-1;
            for(int j=0;j<3;j++){
                size_t u=f[j],v=f[(j+1)%3];
                if(u<v0 || u>=v1 || v<v0 || v>=v1 || u==v)throw std::runtime_error("bad section face");
                int owner=regions.at(chart[u]);
                if(source>=0 && owner!=source)touches[i]=1;
                source=owner;
                left=std::min(left,int(m.uv64[2*u]-offset));
                if(u>v)std::swap(u,v);
                int dx=int(m.uv64[2*v]-m.uv64[2*u]),dy=int(m.uv64[2*v+1]-m.uv64[2*u+1]);
                if((dx!=0 && std::abs(dx)!=step) || (dy!=0 && dy!=step) || (!dx && !dy))
                    throw std::runtime_error("invalid regular grid");
                int side=!dy?0:!dx?1:dx>0?2:3;
                int &other=edge[u-v0][side];
                if(other>=0){
                    int a=find(i),b=find(other);
                    if(a!=b){
                        if(parent[a]>parent[b])std::swap(a,b);
                        parent[a]+=parent[b];parent[b]=a;
                    }
                    if(side>=2)weight[i]-=step;
                    other=-2;
                }else if(other==-2)throw std::runtime_error("nonmanifold export");
                else other=i;
            }
            if(left<0 || left%step || left>300000)throw std::runtime_error("bad column");
            int col=left/step;
            if(col>=int(columns.size()))columns.resize(size_t(col)+1);
            columns[col]+=weight[i];
        }
        int last=-1;u64 area=0;
        auto close_piece=[&](){
            if(!area)return;
            ++pieces;pixels+=area;
            if(area<limit){++tray_pieces;tray+=area;}
            area=0;
        };
        for(int k=0;k<int(columns.size());k++)if(columns[k]){
            if(last>=0 && (k-last-1)*step>=gap)close_piece();
            area+=columns[k];last=k;
        }
        close_piece();
        vector<u64> size(n);
        vector<int> seams(n);
        for(int i=0;i<n;i++){
            int root=find(i);
            size[root]+=weight[i];seams[root]+=touches[i];
        }
        u64 check_area=0;
        for(int i=0;i<n;i++)if(size[i]){
            ++components;check_area+=size[i];
            if(size[i]<limit)connected_tray+=size[i];
            else {
                ++large;
                if(seams[i]>=2){++qualified;joined_px+=size[i];}
            }
        }
        check(check_area==pixels,"inconsistent raster area");
        if(qualified)for(int i=0;i<n;i++){
            int k=find(i);
            good[f0+i]=size[k]>=limit && seams[k]>=2;
        }
        if(details){
            details->root.resize(n);
            for(int i=0;i<n;i++)details->root[i]=find(i);
            details->pixels=std::move(size);
            details->weight=std::move(weight);
        }
    }
};
inline void measure(const fs::path &dir,int gap,u64 limit,int threads,int joint_id=-1){
    check(threads>0 && threads<=64 && gap>=1 && gap<=32 && limit>0,"measurement settings");
    fs::path result=dir/"result";
    std::ifstream sections(result/"sections.csv");
    string line;
    check(bool(std::getline(sections,line)),"missing sections");
    vector<SectionCount> jobs;
    size_t nv=0,nf=0;
    while(std::getline(sections,line)){
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);SectionCount c{};int partner;
        check(bool(row>>c.id>>partner>>c.v0>>c.v1>>c.f0>>c.f1>>c.offset>>c.step) &&
              c.v0==nv && c.f0==nf && c.v1>=nv && c.f1>=nf && c.step>=1 && c.step<=4,"bad sections");
        nv=c.v1;nf=c.f1;jobs.push_back(c);
    }
    check(sections.eof() && nf<INT32_MAX,"incomplete sections");
    auto chart=load<int>(result/"global_surface_chart.i32"),region=load<int>(dir/"regions.i32");
    GCInput mesh{};
    check(!gc_load((result/"global_surface.vmesh").string().c_str(),&mesh) &&
          mesh.nv==nv && mesh.nf==nf && nv==chart.size(),"mesh size mismatch");
    std::cout<<"measuring "<<nf<<" faces at "<<seconds()<<" s"<<std::endl;
    vector<uint8_t> qualified(nf);
    if(joint_id>=0)
        check(std::count_if(jobs.begin(),jobs.end(),[&](const SectionCount &s){return s.id==joint_id;})==1,
              "missing or ambiguous joint section");
    parallel(threads,jobs.size(),[&](size_t k){
        auto &s=jobs[k];
        Components detail;
        bool capture=joint_id>=0 && s.id==joint_id;
        s.count(mesh,region,chart,qualified,gap,limit,capture?&detail:nullptr);
        if(capture){
            check(!detail.root.empty(),"no exported joint triangles");
            std::ofstream cc(dir/"joint_components.i32",std::ios::binary);
            write(cc,detail.root.data(),detail.root.size());
            cc.close();check(cc.good(),"incomplete joint components");
        }
    });
    // Independent ablation: remove every triangle incident on a registered
    // grow/fill sample, then recompute connectivity, seams AND size. Simply
    // counting measured vertices on the restored component overstates support.
    if(fs::exists(result/"global_surface_support.u8")){
        auto support=load<uint8_t>(result/"global_surface_support.u8");
        check(support.size()==nv,"bad observation classes");
        vector<uint8_t> direct(nf);
        parallel(threads,jobs.size(),[&](size_t k){
            SectionCount job=jobs[k];
            if(!job.qualified)return;
            vector<int> selected;vector<size_t> ix;
            for(size_t j=job.f0;j<job.f1;j++)if(qualified[j]){
                auto *v=mesh.faces+j*3;
                if(support[v[0]]||support[v[1]]||support[v[2]])continue;
                selected.insert(selected.end(),v,v+3);ix.push_back(j);
            }
            GCInput sub=mesh;sub.faces=selected.data();sub.nf=ix.size();
            SectionCount clean{};
            clean.v0=job.v0;clean.v1=job.v1;clean.offset=job.offset;clean.step=job.step;clean.f1=ix.size();
            vector<uint8_t> keep(ix.size());
            clean.count(sub,region,chart,keep,gap,limit);
            for(size_t j=0;j<ix.size();j++)direct[ix[j]]=keep[j];
        });
        std::ofstream out(dir/"qualifying_measured.u8",std::ios::binary);
        write(out,direct.data(),direct.size());out.close();check(out.good(),"measured recount");
    }
    gc_release(&mesh);
    std::ofstream csv(dir/"coverage.csv"),mask(dir/"qualifying_faces.u8",std::ios::binary);
    csv<<"section,pieces,tray_pieces,pixels,tray,components,large_components,connected_tray,joined_large,joined_pixels\n";
    for(auto &j:jobs)
        csv<<j.id<<','<<j.pieces<<','<<j.tray_pieces<<','<<j.pixels<<','<<j.tray<<','
           <<j.components<<','<<j.large<<','<<j.connected_tray<<','<<j.qualified<<','<<j.joined_px<<'\n';
    write(mask,qualified.data(),qualified.size());
    csv.close();mask.close();check(csv.good()&&mask.good(),"incomplete coverage");
    std::cout<<"completed recount at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
