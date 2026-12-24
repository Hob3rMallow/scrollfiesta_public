#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
extern "C" {
#include "mesh_io.h"
#include "flatten/closeup_surface.h"
}
namespace gc {
namespace fs = std::filesystem;
using std::vector;
using std::string;
using i32 = int32_t;
using u32 = uint32_t;
using u64 = uint64_t;
using Clock = std::chrono::steady_clock;
inline const auto start = Clock::now();
inline double seconds(){ return std::chrono::duration<double>(Clock::now()-start).count(); }
inline void check(bool ok, const string &why){ if (!ok) throw std::runtime_error(why); }
// Newly closed large files can be briefly held by an indexer on Windows.
// Retry only sharing errors, never replace a completed generation.
inline void publish_directory(const fs::path &pending,const fs::path &dest){
    for(int i=0;;i++){
        check(!fs::exists(dest),"refusing to replace "+dest.string());
        std::error_code error;
        fs::rename(pending,dest,error);
        if(!error)return;
#ifdef _WIN32
        if(i<9&&(error.value()==5||error.value()==32||error.value()==33)){
            std::this_thread::sleep_for(std::chrono::milliseconds(30<<std::min(i,5)));
            continue;
        }
#endif
        throw fs::filesystem_error("publish",pending,dest,error);
    }
}
template<class T> void read(std::istream &in,T *data,size_t n) {
    // Avoid a multi-gigabyte request tying up the file cache on Windows.
    for(size_t i=0;i<n&&in;){
        auto count=std::min(n-i,std::max(size_t(1),size_t(8388608)/sizeof(T)));
        in.read(reinterpret_cast<char*>(data+i),count*sizeof(T));
        i+=count;
    }
    if(!in) throw std::runtime_error("incomplete binary input");
}
template<class T> void write(std::ostream &out,const T *data,size_t n) {
    for(size_t i=0;i<n&&out;){
        auto count=std::min(n-i,std::max(size_t(1),size_t(8388608)/sizeof(T)));
        out.write(reinterpret_cast<const char*>(data+i),count*sizeof(T));
        i+=count;
    }
    if(!out) throw std::runtime_error("incomplete binary output");
}
template<class T> vector<T> load(const fs::path &p){
    auto n=fs::file_size(p);
    check(n%sizeof(T)==0,"misaligned "+p.string());
    vector<T> x(n/sizeof(T));
    std::ifstream f(p,std::ios::binary); read(f,x.data(),x.size()); return x;
}
template<class Func> void parallel(int nt,size_t n,Func worker){
    std::atomic<size_t> next{0};
    std::mutex m;
    std::exception_ptr error;
    auto run=[&]{
        try{
            for(;;){size_t k=next.fetch_add(1); if(k>=n)break; worker(k);}
        }catch(...){
            std::lock_guard<std::mutex> lock(m);
            if(!error) error=std::current_exception();
            next.store(n);
        }
    };
    vector<std::thread> pool;
    for(int i=1;i<nt;i++)pool.emplace_back(run);
    run();
    for(auto &t:pool)t.join();
    if(error)std::rethrow_exception(error);
}
struct V {
    float z,y,x;
    V operator+(V b)const{return {z+b.z,y+b.y,x+b.x};}
    V operator-(V b)const{return {z-b.z,y-b.y,x-b.x};}
    V operator*(float s)const{return {z*s,y*s,x*s};}
};
inline float dot(V a,V b){return a.z*b.z+a.y*b.y+a.x*b.x;}
inline V cross(V a,V b){return {a.y*b.x-a.x*b.y,a.x*b.z-a.z*b.x,a.z*b.y-a.y*b.z};}
inline float norm2(V a){return dot(a,a);}
inline float len(V a){return std::sqrt(norm2(a));}
inline V unit(V a){float n=len(a);return n>1.e-6f?a*(1.f/n):V{};}
struct UV {
    double x,y;
    UV operator+(UV b)const{return {x+b.x,y+b.y};}
    UV operator-(UV b)const{return {x-b.x,y-b.y};}
    UV operator*(double s)const{return {x*s,y*s};}
};
inline double dot(UV a,UV b){return a.x*b.x+a.y*b.y;}
inline double det(UV a,UV b){return a.x*b.y-a.y*b.x;}
inline double norm2(UV a){return dot(a,a);}
struct Face {i32 a,b,c;};
// Sparse row-major grids. u,v are indices, not pixels. Preserve global UV in double.
struct Node {
    V p,n;
    int32_t chart,comp;
    uint16_t u,v;
    bool data()const{return chart>=0;}
    // Upper bits distinguish observations sampled from the registered grow and
    // fill meshes. The lower bits keep the surface fitter's component ID.
    int support()const{return (comp>>28)&3;}
    int component()const{return comp&0x0fffffff;}
};
struct Patch {
    i32 id=0;
    u32 charts=0, faces=0, gated=0;
    u64 obs=0;
    double x0=0,y0=0,area=0;
    u32 data=0,fill=0;
    u32 w=0,h=0;
    u32 tray=0, step=0;
    UV uv(const Node &p)const{return {double(p.u*step),double(p.v*step)};}
};
struct FileHeader {char magic[8]; u32 regions,halo; u64 charts,faces;};
struct Result { Patch patch;vector<Node> points; };
inline Result load_result(std::istream &f){
    Result r;
    auto &p=r.patch; read(f,&p,1);
    check(p.step>=1 && p.step<=4 && u64(p.data)+p.fill<=u64(p.w)*p.h && u64(p.w)*p.h<=60500000,
          "invalid grid header");
    r.points.resize(size_t(p.data)+p.fill);read(f,r.points.data(),r.points.size());
    int prev=-1; u32 nd=0;
    for(auto &v:r.points){
        int k=int(v.v*p.w+v.u);
        if(k<=prev || v.u>=p.w || v.v>=p.h || !std::isfinite(norm2(v.p)) || !(norm2(v.n)>.9f))
            throw std::runtime_error("invalid grid data");
        prev=k;nd+=v.data();
    }
    check(nd==p.data,"inconsistent counts");return r;
}
inline fs::path source_dir(const fs::path &dir){
    if(!fs::exists(dir/"seed.path"))return dir;
    std::ifstream seed(dir/"seed.path");
    string path;
    check(bool(std::getline(seed,path))&&!path.empty(),"invalid immutable seed");
    return fs::u8path(path);
}
inline vector<Result> proposals(const fs::path &dir){
    std::ifstream f(source_dir(dir)/"proposals.bin",std::ios::binary); FileHeader h{};
    read(f,&h,1);
    check(std::memcmp(h.magic,"GCFIT01",8)==0 && h.regions<=10000000,"proposal format");
    vector<Result> all(h.regions); int id=-1;u64 faces=0,charts=0;
    for(auto &r:all){
        r=load_result(f);check(r.patch.id>id,"unsorted region");
        id=r.patch.id;faces+=r.patch.faces;charts+=r.patch.charts;
    }
    check(faces==h.faces && charts==h.charts && f.peek()==EOF,"inconsistent input ledger");
    return all;
}
static_assert(sizeof(Node)==36 && sizeof(Patch)==72 && sizeof(FileHeader)==32);
} // namespace gc
