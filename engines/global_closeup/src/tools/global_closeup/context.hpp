#pragma once
#include "common.hpp"
#include <unordered_map>

namespace gc {
// These are coverage samples from the original growth and hole-fill meshes.
// The surface fitter and the output always distinguish them from observations
// on the repaired source. Store centres by integer column to preserve large UVs.
constexpr int support_shift=28;
constexpr int support_mask=(1<<support_shift)-1;
struct ExtraSample { V p;i32 x,y; };
struct Slice { u64 first;u32 count,tag; };
static_assert(sizeof(ExtraSample)==20 && sizeof(Slice)==16);

struct SampleChunk {
    vector<ExtraSample> samples;
    vector<Slice> slices;
    size_t invalid=0,unused=0;
};
struct MeshStream {
    fs::path path,labels;
    std::ifstream verts,uv,face_file,ids;
    u64 nv=0,nf=0;
    int kind;
    MeshStream(const fs::path &folder,int tag):kind(tag){
        auto name=string(tag==1?"stage6_grow":"stage6_fill");
        path=folder/(name+".vmesh");labels=folder/(name+"_chart.i32");
        check(!gc_dimensions(path.string().c_str(),&nv,&nf)&&nv<INT32_MAX&&
              fs::file_size(labels)==nv*4,"bad registered context mesh");
        verts.open(path,std::ios::binary);uv.open(path,std::ios::binary);
        face_file.open(path,std::ios::binary);ids.open(labels,std::ios::binary);
    }
    struct Block {
        vector<V> p;
        vector<UV> st;
        vector<int> chart;
        vector<Face> face;
    };
    void fetch(u64 offset,size_t count,Block &dest){
        dest.face.resize(count);
        face_file.seekg(64+28*nv+12*offset);
        read(face_file,dest.face.data(),count);
        int a=INT32_MAX,b=-1;
        for(auto &f:dest.face){
            a=std::min({a,f.a,f.b,f.c});b=std::max({b,f.a,f.b,f.c});
        }
        check(a>=0&&u64(b)<nv && b-a<16000000,"invalid or nonlocal generated face block");
        size_t n=b-a+1;
        dest.p.resize(n);dest.st.resize(n);dest.chart.resize(n);
        verts.seekg(64+12ull*a);read(verts,dest.p.data(),n);
        uv.seekg(64+12*nv+16ull*a);read(uv,dest.st.data(),n);
        ids.seekg(4ull*a);read(ids,dest.chart.data(),n);
        for(auto &f:dest.face){f.a-=a;f.b-=a;f.c-=a;}
    }
    void raster(const Block &block,const vector<i32> &regions,SampleChunk &dest)const{
        size_t n=block.face.size();
        vector<int> faces(3*n),labels_local(n),charts(n),origin(n);
        vector<uint8_t> use(n,1);
        vector<float> xyz(9*n);
        vector<double> coords(6*n);
        for(size_t i=0;i<n;i++){
            Face f=block.face[i];
            int chart=block.chart[f.a];
            auto group=[&](int k){return unsigned(k)<regions.size()?regions[k]:-1;};
            if(group(chart)<0||group(chart)!=group(block.chart[f.b])||group(chart)!=group(block.chart[f.c])){
                ++dest.invalid;use[i]=0;continue;
            }
            check(chart<=support_mask,"chart ID range");
            if(block.chart[f.b]==block.chart[f.c])chart=block.chart[f.b];
            labels_local[i]=int(i);charts[i]=chart;
            origin[i]=int(std::floor(block.st[f.a].x));
            size_t j=3*i;
            for(int v:{f.a,f.b,f.c}){
                faces[j]=int(j);
                std::memcpy(xyz.data()+3*j,&block.p[v],12);
                coords[2*j]=block.st[v].x-origin[i];
                coords[2*j+1]=block.st[v].y;
                ++j;
            }
        }
        struct Temp {CloseupObs obs{};~Temp(){CloseupObs_free(&obs);}} work;
        auto &o=work.obs;size_t used=0,gated=0;
        CloseupObsGate gate{};CloseupObsGate_default(&gate);
        check(!CloseupObs_add_faces(&o,xyz.data(),coords.data(),faces.data(),n,use.data(),labels_local.data(),
                                    &gate,&used,&gated),"context raster");
        dest.unused=n-used-dest.invalid;
        std::unordered_map<int,int> index;
        vector<int> slice(o.n);
        for(size_t i=0;i<o.n;i++){
            int id=charts[o.chart[i]];
            auto t=index.emplace(id,int(index.size()));
            if(t.second)dest.slices.push_back({0,0,u32(id|(kind<<support_shift))});
            slice[i]=t.first->second;
            ++dest.slices[slice[i]].count;
        }
        size_t total=0;vector<size_t> at;
        for(auto &s:dest.slices){
            at.push_back(total);s.first=total;total+=s.count;
        }
        dest.samples.resize(total);
        for(size_t i=0;i<o.n;i++){
            int j=o.chart[i];
            int x=origin[j]+int(std::floor(o.uv[2*i])),y=int(std::floor(o.uv[2*i+1]));
            auto &p=dest.samples[at[slice[i]]++];
            std::memcpy(&p.p,o.p+3*i,12);
            p.x=x;p.y=y;
        }
    }
};

inline void cache_support(const fs::path &layout,const fs::path &dir,int threads){
    check(threads>0 && threads<=64 && !fs::exists(dir/"support.bin"),"use a fresh cache");
    auto regions=load<i32>(dir/"regions.i32");
    std::ofstream file(dir/"support.partial",std::ios::binary);
    std::ofstream slices(dir/"support.idx",std::ios::binary);
    std::ofstream ledger(dir/"support.csv");
    ledger<<"kind,vertices,faces,samples,ranges,unowned_faces,other_unpainted_faces\n";
    u64 total=0;
    for(int kind:{1,2}){
        MeshStream mesh(layout,kind);
        size_t invalid=0,gated=0,spans=0;
        u64 begin=total;
        constexpr size_t chunk=131072;
        size_t batch=std::min<size_t>(threads,24);
        for(u64 lo=0;lo<mesh.nf;lo+=chunk*batch){
            size_t n=std::min<u64>(batch,(mesh.nf-lo+chunk-1)/chunk);
            vector<MeshStream::Block> blocks(n);
            vector<SampleChunk> data(n);
            for(size_t k=0;k<n;k++){
                u64 off=lo+chunk*k;
                mesh.fetch(off,std::min<u64>(chunk,mesh.nf-off),blocks[k]);
            }
            parallel(threads,n,[&](size_t i){mesh.raster(blocks[i],regions,data[i]);});
            for(auto &d:data){
                for(auto &s:d.slices)s.first+=total;
                write(slices,d.slices.data(),d.slices.size());
                write(file,d.samples.data(),d.samples.size());
                total+=d.samples.size();spans+=d.slices.size();
                invalid+=d.invalid;gated+=d.unused;
            }
            if(lo/50000000!=(lo+chunk*batch)/50000000 || lo+chunk*batch>=mesh.nf)
                std::cout<<"support "<<kind<<" "<<std::min<u64>(lo+chunk*batch,mesh.nf)<<"/"<<mesh.nf
                         <<" samples "<<total-begin<<" invalid "<<invalid<<" at "<<seconds()<<" s"<<std::endl;
        }
        ledger<<kind<<','<<mesh.nv<<','<<mesh.nf<<','<<total-begin<<','<<spans<<','<<invalid<<','<<gated<<'\n';
    }
    file.close();slices.close();ledger.close();
    check(file.good()&&slices.good()&&ledger.good()&&fs::file_size(dir/"support.partial")==total*sizeof(ExtraSample),
          "incomplete support cache");
    fs::rename(dir/"support.partial",dir/"support.bin");
}
} // namespace gc
