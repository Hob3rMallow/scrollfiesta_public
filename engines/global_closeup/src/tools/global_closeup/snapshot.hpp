#pragma once
#include "resolve.hpp"

namespace gc {
// A mutable section is a disjoint set of complete source charts. A part can
// move to another section but its coordinates still refer to one frozen source.
struct SourcePart {
    Patch original;
    int source=0,depth=0;
    Pose local;
};
static_assert(sizeof(SourcePart)==112);
struct Part : SourcePart {
    vector<int> charts;
};
struct Section {
    vector<Part> parts;
    int depth=0;
    u64 nominated=0;
};
// An extension is an already fitted halo node, with the observed node
// that owns its scan-validated path. Hiding its provenance would allow
// unmeasured material to collect historical mask credit.
struct Extension {int node,parent;};
inline void activate(Result &r,Extension e){
    auto &x=r.points.at(e.node),&support=r.points.at(e.parent);
    check(!x.data()&&support.data()&&support.support()<3&&x.component()==support.component()&&
          r.patch.fill>0,"invalid scan extension");
    x.chart=support.chart;x.comp=x.component()|(3<<28);
    r.patch.data++;r.patch.fill--;
}
struct Frozen {
    vector<Result> grids;
    vector<vector<SourcePart>> groups;
    void open(const fs::path &dir){
        if(fs::exists(dir/"active"/"trace.path")){
            std::ifstream route(dir/"active"/"trace.path");string parent;
            check(bool(std::getline(route,parent))&&!parent.empty(),"missing pre-extension frame");
            auto source=fs::u8path(parent);
            check(!fs::exists(source/"active"/"trace.path"),"extension must start at an unexpanded fit");
            open(source);
            std::ifstream edits(dir/"active"/"sections.bin",std::ios::binary);
            FileHeader header{};read(edits,&header,1);
            check(std::memcmp(header.magic,"GCTRACE1",8)==0&&header.regions==grids.size(),"different extension source");
            u64 applied=0;
            for(size_t i=0;i<grids.size();i++){
                int id;u32 n;read(edits,&id,1);read(edits,&n,1);
                auto &r=grids[i];check(id==r.patch.id&&n<=r.patch.fill,"wrong extension section");
                vector<Extension> changes(n);read(edits,changes.data(),n);
                for(auto e:changes)activate(r,e);
                if(n)for(auto &p:groups[i])check(++p.depth<=6,"extension exceeded depth");
                applied+=n;
            }
            check(applied==header.charts&&edits.peek()==EOF,"inconsistent extension ledger");
            return;
        }
        std::ifstream stream(dir/"active"/"sections.bin",std::ios::binary);
        FileHeader header{};
        read(stream,&header,1);
        check(std::memcmp(header.magic,"GCSECT2",8)==0&&header.regions>0&&header.regions<=10000000,
              "invalid section snapshot");
        grids.resize(header.regions);groups.resize(header.regions);
        u64 n=0,nch=0,nf=0;
        for(size_t k=0;k<grids.size();k++){
            grids[k]=load_result(stream);auto &r=grids[k].patch;
            u32 count=0;read(stream,&count,1);
            check(count>0&&count<=r.charts,"invalid part count");
            auto &parts=groups[k];parts.resize(count);read(stream,parts.data(),parts.size());
            u64 ch=0,faces=0;
            for(auto &part:parts){
                check(part.depth>=0 && part.depth<=6 && part.original.charts>0 &&
                      std::abs(part.local.c*part.local.c+part.local.s*part.local.s-1)<1.e-7,
                      "invalid source partition");
                ch+=part.original.charts;faces+=part.original.faces;
            }
            check(parts[0].original.id==r.id&&ch==r.charts&&faces==r.faces,"section totals disagree");
            n+=count;nch+=ch;nf+=faces;
        }
        check(n==header.halo&&nch==header.charts&&nf==header.faces&&stream.peek()==EOF,
              "incomplete section snapshot");
    }
};
inline fs::path effective_regions(const fs::path &dir){
    return fs::exists(dir/"active")?dir/"active"/"parts.i32":dir/"regions.i32";
}
} // namespace gc
