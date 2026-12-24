#pragma once
#include "verify_stitch.hpp"
namespace gc {
// The reference for a generated section export is its *own* occupied
// surface. Reconstruct the production strip plan at full resolution.
// This does not recover an earlier, unrendered historical mask.
inline void fitted_lines(const fs::path &base,const fs::path &report,int threads,int64_t limit,const char *ledger){
    check(threads>0&&threads<=64&&limit>0&&!fs::exists(report)&&!fs::exists(ledger)&&
          fs::absolute(report).lexically_normal()!=fs::absolute(ledger).lexically_normal(),"fitted line outputs");
    OutputMesh sheet;sheet.load_files(base);
    struct Box {int x=0,w=0,h=0;};
    vector<Box> boxes(sheet.sections.size());
    int width=0,height=0;
    for(size_t k=0;k<boxes.size();k++){
        auto &s=sheet.sections[k];auto &p=boxes[k];
        if(s.f0==s.f1)continue;
        check(s.offset>=width&&s.offset<INT32_MAX&&int(s.offset)==s.offset,"overlapping section bounds");
        p.x=int(s.offset);
        for(size_t j=s.v0;j<s.v1;j++){
            auto a=sheet.coord(int(j));
            check(a.x>=p.x&&a.x<INT32_MAX&&a.y>=0&&a.y<INT32_MAX&&a.x==int(a.x)&&a.y==int(a.y),
                  "non-grid section");
            p.w=std::max(p.w,int(a.x)-p.x);p.h=std::max(p.h,int(a.y));
        }
        width=p.x+p.w;height=std::max(height,p.h);
    }
    check(width>0&&height>0,"empty layout");
    vector<int> top(width,height),bottom(width),count(width);
    parallel(threads,boxes.size(),[&](size_t k){
        auto &s=sheet.sections[k];auto &p=boxes[k];
        vector<uint8_t> visited(size_t(p.w)*p.h);
        for(size_t i=s.f0;i<s.f1;i++){
            auto f=sheet.m.faces+3*i;
            auto xy=[&](int v){return sheet.coord(v)-UV{double(p.x),0};};
            raster_face(p,xy(f[0]),xy(f[1]),xy(f[2]),visited,[&](int x,int y){
                x+=p.x;++count[x];top[x]=std::min(top[x],y);bottom[x]=std::max(bottom[x],y+1);
            });
        }
    });
    check(!gc_lines(report.string().c_str(),ledger,limit,width,height,top.data(),bottom.data(),count.data(),
                    nullptr,nullptr),"fitted strip plan failed");
}
// Read the final UV coordinates including any local adjustment. Build
// the exact same coverage as the atlas and run the production flow rules.
inline void review_lines(const fs::path &trial,const fs::path &report,int threads,int64_t line_limit,bool rotate=false,
                         const char *ledger=nullptr){
    check(threads>0&&threads<=64&&!fs::exists(report),"need fresh line output");
    check(!ledger||(!fs::exists(ledger)&&fs::absolute(ledger).lexically_normal()!=fs::absolute(report).lexically_normal()),
          "need a separate fresh ledger");
    auto dir=trial/"result";
    struct Page {int x,w,h;u64 area;vector<int> faces;};
    vector<Page> pages;
    std::ifstream file(dir/"frames.csv");string line;
    check(bool(std::getline(file,line)),"no frame table");
    int width=0,height=0;
    while(std::getline(file,line)){
        std::replace(line.begin(),line.end(),',',' ');std::istringstream f(line);
        Page p;int index,depth,n;u64 bridge;
        check(bool(f>>index>>p.x>>p.w>>p.h>>depth>>n>>p.area>>bridge)&&index>=int(pages.size())&&
              p.w>0&&p.h>0&&p.x>=width&&p.w<INT32_MAX-p.x,"invalid frame bounds");
        p.area+=bridge;
        width=p.x+p.w;height=std::max(height,p.h);
        pages.resize(index+1);pages.back()=std::move(p);
    }
    check(file.eof()&&width>0&&height>0,"invalid layout");
    GCInput m{};
    check(!gc_load((dir/"global_surface.vmesh").string().c_str(),&m)&&m.nf<INT32_MAX,"read global mesh");
    auto frame=load<int>(dir/"global_surface_frame.i32");
    check(frame.size()==m.nv,"wrong frame index");
    std::cout<<"planning "<<width<<" columns from "<<m.nf<<" triangles at "<<seconds()<<" s"<<std::endl;
    for(int j=0;j<int(m.nf);j++){
        auto v=m.faces+3ull*j;
        int k=frame.at(v[0]);
        check(k==frame.at(v[1])&&k==frame.at(v[2]),"face crosses frames");
        pages.at(k).faces.push_back(j);
    }
    vector<int> top(width,height),bottom(width),count(width);
    parallel(threads,pages.size(),[&](size_t i){
        auto &p=pages[i];if(!p.w)return;
        vector<uint8_t> occupied(size_t(p.w)*p.h);
        auto xy=[&](int v){return UV{m.uv64[2ull*v]-p.x,m.uv64[2ull*v+1]};};
        u64 covered=0;
        for(int j:p.faces){
            auto v=m.faces+3ull*j;
            covered+=raster_face(p,xy(v[0]),xy(v[1]),xy(v[2]),occupied,[&](int x,int y){
                x+=p.x;count[x]++;top[x]=std::min(top[x],y);bottom[x]=std::max(bottom[x],y+1);
            });
        }
        check(covered==p.area,"line coverage differs from export");
    });
    struct Data {const GCInput &mesh;const vector<Page> &pages;} data{m,pages};
    // Only the pieces that set the height limit need an exact turned profile.
    GCSubmask mask=[](void *raw,int x,int y,int w,int h,uint8_t *out){
        auto &ctx=*static_cast<Data*>(raw);
        for(auto &p:ctx.pages)if(p.w&&x>=p.x&&x+w<=p.x+p.w&&y>=0&&y+h<=p.h){
            auto &mesh=ctx.mesh;
            vector<uint8_t> bits(size_t(p.w)*p.h);
            auto xy=[&](int v){return UV{mesh.uv64[2ull*v]-p.x,mesh.uv64[2ull*v+1]};};
            for(int j:p.faces){
                auto v=mesh.faces+3ull*j;
                raster_face(p,xy(v[0]),xy(v[1]),xy(v[2]),bits,[&](int a,int b){
                    a+=p.x-x;b-=y;
                    if(a>=0&&a<w&&b>=0&&b<h)out[size_t(w)*b+a]=1;
                });
            }
            return 0;
        }
        return -1;
    };
    int rc=gc_lines(report.string().c_str(),ledger,line_limit,width,height,top.data(),bottom.data(),count.data(),
                    rotate?mask:nullptr,&data);
    gc_release(&m);
    check(!rc,"line flow failed");
    std::cout<<"planned review lines at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
