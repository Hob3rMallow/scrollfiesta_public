#pragma once
#include "inspect.hpp"
#include "postcheck.hpp"

namespace gc {
// A source census checks coverage independently of the historical mask.
// Each repaired triangle contributes its original 3-D area once, based on
// its centroid. A chart need not survive as a nearest-node label to have
// geometric support. This diagnostic cannot grant a single mask pixel.
struct Census {
    enum Hit { any=1,qualified=2,self=4,measured=8,bridge=16,other_frame=32 };
    struct Record {
        double area=0,covered=0,on_sheet=0,own=0,data=0,only_bridge=0,several=0;
        u64 n=0;
        void add(double mass,int flag){
            area+=mass;n++;
            if(flag&any)covered+=mass;
            if(flag&qualified)on_sheet+=mass;
            if(flag&self)own+=mass;
            if(flag&measured)data+=mass;
            if((flag&bridge)&&!(flag&any))only_bridge+=mass;
            if(flag&other_frame)several+=mass;
        }
        void describe(std::ostream &out)const{
            out<<std::setprecision(16)<<"{\"faces\": "<<n<<", \"input_area\": "<<area
               <<", \"covered_area\": "<<covered<<", \"qualified_area\": "<<on_sheet
               <<", \"matching_label_area\": "<<own<<", \"measured_area\": "<<data
               <<", \"bridge_only_area\": "<<only_bridge<<", \"multiple_frames_area\": "<<several<<'}';
        }
    };
    Validation result,original;
    void run(const fs::path &layout,const fs::path &source,const fs::path &trial,
             const fs::path &out,u64 retained,int threads){
        check(threads>0&&threads<=64&&!fs::exists(out/"census.json"),"invalid census destination");
        auto dir=trial/"result";
        auto &m=result.mesh;
        check(gc_load((dir/"global_surface.vmesh").string().c_str(),&m)==0&&m.nf>=retained&&
              m.nf<=INT32_MAX&&m.nv<=INT32_MAX,"census atlas");
        std::free(m.uv64);m.uv64=nullptr;
        auto frames=load<int>(dir/"global_surface_frame.i32"),target=load<int>(dir/"global_surface_chart.i32");
        auto support=load<uint8_t>(dir/"global_surface_support.u8");
        auto component=load<int>(dir/"global_surface_component.i32");
        check(target.size()==m.nv&&frames.size()==m.nv&&support.size()==m.nv&&component.size()==m.nf,
              "census lengths");
        vector<int8_t> large;string line;
        std::ifstream ledger(dir/"components.csv");
        check(bool(std::getline(ledger,line)),"missing size ledger");
        while(std::getline(ledger,line)){
            std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);
            int id,frame,yes;u64 count,reraster,added,mixed;
            check(bool(row>>id>>frame>>count>>reraster>>added>>mixed>>yes)&&id>=0&&size_t(id)<m.nf&&
                  yes==int(count>=250000&&reraster>=250000&&mixed>=2),"invalid component record");
            if(int(large.size())<=id)large.resize(size_t(id)+1,-1);
            check(large[id]<0,"duplicate component");large[id]=int8_t(yes);
        }
        check(ledger.eof(),"incomplete size ledger");
        for(auto &k:component){check(large.at(k)>=0,"unlisted component");k=large[k];}
        Bounds extent;for(int i=0;i<int(m.nv);i++)extent.add(result.point(i));
        std::cout<<"census target "<<m.nf<<" faces at "<<seconds()<<" s"<<std::endl;
        Lattice local(extent,12.f),wide(extent,40.f);
        auto &blocks=result.blocks;blocks.reserve(m.nf/12);
        float extra=0;
        for(int i=0;i<int(m.nf);){
            Validation::Block block{};block.begin=i;
            while(i<int(m.nf)&&i-block.begin<96){
                auto box=block.bounds;auto f=result.face(i);
                for(int j:{f.a,f.b,f.c})box.add(result.point(j));
                if(i!=block.begin&&width(box)>14)break;
                block.bounds=box;i++;
            }
            block.end=i;
            float w=width(block.bounds);
            if(w>14)extra=std::max(extra,w);
            auto &grid=w>14?wide:local;
            int &head=grid.heads[grid.index(center(block.bounds))];
            block.next=head;head=int(blocks.size());blocks.push_back(block);
        }
        std::cout<<"indexed "<<blocks.size()<<" spatial blocks at "<<seconds()<<" s"<<std::endl;
        auto charts=load<int>(layout/"stage6_repaired_chart.i32");
        auto regions=load<int>(source/"regions.i32");
        struct Strip {int x0,x1,tray;};
        auto strips=load<Strip>(source/"strips.i32");
        auto &old=original.mesh;
        check(gc_load((layout/"stage6_repaired.vmesh").string().c_str(),&old)==0&&charts.size()==old.nv&&
              old.nf<=INT32_MAX&&old.nv<=INT32_MAX&&old.uv64,"census repaired mesh");
        vector<Record> per_chart(regions.size());
        Record sum,tray;
        std::cout<<"project "<<old.nf<<" original faces at "<<seconds()<<" s"<<std::endl;
        constexpr size_t batch=16*1024*1024;
        for(size_t first=0;first<old.nf;first+=batch){
            size_t count=std::min(batch,size_t(old.nf-first));
            struct Observation {double mass;int chart,flags;bool tray;};
            vector<Observation> detail(count);
            parallel(threads,(count+1023)/1024,[&](size_t k){
                for(size_t ix=k*1024;ix<std::min(count,(k+1)*1024);ix++){
                    auto f=original.face(int(first+ix));
                    int id=charts[f.a];
                    if(charts[f.b]!=id||charts[f.c]!=id||id<0||size_t(id)>=regions.size()||regions[id]<0)
                        throw std::runtime_error("unknown source chart");
                    auto t=original.triangle(f);
                    auto e=precise::as_double(t.b)-precise::as_double(t.a);
                    auto d=precise::as_double(t.c)-precise::as_double(t.a);
                    auto normal=e.cross_with(d);
                    double mass=.5*std::sqrt(normal.product(normal));
                    double u=(original.coord(f.a).x+original.coord(f.b).x+original.coord(f.c).x)/3.;
                    auto it=std::lower_bound(strips.begin(),strips.end(),u,[](Strip s,double x){return s.x1<=x;});
                    bool small=it!=strips.end()&&u>=it->x0&&it->tray;
                    Probe p{(t.a+t.b+t.c)*(1.f/3),t.n,0,id};
                    Bounds point;point.add(p.p);
                    int flags=0,page=-1;
                    auto find=[&](int head){
                        for(int j=head;j>=0;j=blocks[j].next){
                            auto &b=blocks[j];
                            if(!overlap(point,b.bounds))continue;
                            for(int h=b.begin;h<b.end;h++){
                                auto y=result.face(h);
                                auto hit=result.triangle(y);
                                if(!overlap(point,box_of(hit))||!contains(hit,p))continue;
                                if(size_t(h)>=retained){flags|=bridge;continue;}
                                flags|=any;
                                if(component[h])flags|=qualified;
                                if(target[y.a]==id||target[y.b]==id||target[y.c]==id)flags|=self;
                                if(!support[y.a]&&!support[y.b]&&!support[y.c])flags|=measured;
                                if(page>=0&&page!=frames[y.a])flags|=other_frame;
                                page=frames[y.a];
                            }
                        }
                    };
                    if(mass>1.e-8){
                        local.visit(p.p,7.f+separation+.01f,find);
                        if(extra>0)wide.visit(p.p,extra*.5f+separation+.01f,find);
                    }
                    detail[ix]={mass,id,flags,small};
                }
            });
            for(auto &r:detail){
                per_chart[r.chart].add(r.mass,r.flags);sum.add(r.mass,r.flags);
                if(r.tray)tray.add(r.mass,r.flags);
            }
            std::cout<<"sampled "<<first+count<<" of "<<old.nf<<" covered "<<sum.covered/sum.area
                     <<" at "<<seconds()<<" s"<<std::endl;
        }
        std::ofstream csv(out/"charts.csv");
        csv<<"chart,region,faces,area,covered,qualified,same_label,measured,bridge_only,multiple_frames\n"
           <<std::setprecision(13);
        u64 total=0,missing=0,weak=0,unlabelled=0;
        for(int i=0;i<int(per_chart.size());i++)if(regions[i]>=0){
            auto &r=per_chart[i];total++;missing+=!r.covered;weak+=r.covered<.90*r.area;unlabelled+=!r.own;
            csv<<i<<','<<regions[i]<<','<<r.n<<','<<r.area<<','<<r.covered<<','<<r.on_sheet<<','<<r.own
               <<','<<r.data<<','<<r.only_bridge<<','<<r.several<<'\n';
        }
        csv.close();check(csv.good(),"incomplete chart census");
        std::ofstream report(out/"census.json");
        report<<"{\"charts\": "<<total<<", \"without_hits\": "<<missing<<", \"under_90_coverage\": "<<weak
              <<", \"no_matching_label\": "<<unlabelled<<", \"all\": ";sum.describe(report);
        report<<", \"original_tray\": ";tray.describe(report);report<<"}\n";
        report.close();check(report.good(),"census summary");
    }
};
} // namespace gc
