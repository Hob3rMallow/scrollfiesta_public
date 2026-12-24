#pragma once
#include "bridge.hpp"

namespace gc {
// Independent readback. Do not reuse the producer's chart IDs, ownership
// ledger or contact list. Iterate spatial blocks in the actual VMesh order,
// including the entire suffix of irregular triangles.
struct Validation {
    GCInput mesh{};
    struct Block {Bounds bounds;int begin,end,next;};
    struct Finding {int a,b;double area,gap;bool adjacent;};
    vector<Bounds> boxes;
    vector<Block> blocks;
    vector<int> frames;
    double wide=0;
    u64 nonregular=0;
    V point(int i)const{V p;std::memcpy(&p,mesh.verts+3ull*i,12);return p;}
    UV coord(int i)const{return {mesh.uv64[2ull*i],mesh.uv64[2ull*i+1]};}
    Face face(int i)const{auto p=mesh.faces+3ull*i;return {p[0],p[1],p[2]};}
    Triangle triangle(Face f)const{return {point(f.a),point(f.b),point(f.c)};}
    ~Validation(){gc_release(&mesh);}

    void run(const fs::path &trial,const fs::path &out,int threads){
        check(threads>=1&&threads<=64&&!fs::exists(out/"audit.json"),"verification arguments");
        auto base=trial/"result";
        frames=load<int>(base/"global_surface_frame.i32");
        check(gc_load((base/"global_surface.vmesh").string().c_str(),&mesh)==0&&mesh.nv==frames.size()
              &&mesh.nv<INT32_MAX&&mesh.nf<INT32_MAX,"cannot verify saved geometry");
        Bounds whole;
        for(size_t i=0;i<mesh.nv;i++){
            V v=point(int(i));auto q=coord(int(i));
            if(!std::isfinite(norm2(v))||!std::isfinite(norm2(q))||frames[i]<0)
                throw std::runtime_error("nonfinite geometry");
            whole.add(v);
        }
        std::cout<<"loaded "<<mesh.nf<<" triangles at "<<seconds()<<" s"<<std::endl;
        boxes.resize(mesh.nf);
        struct Mass {double all=0,band=0;u64 bad=0;};
        vector<Mass> metrics((mesh.nf+8191)/8192);
        parallel(threads,metrics.size(),[&](size_t j){
            auto &m=metrics[j];
            for(size_t i=j*8192;i<std::min(mesh.nf,(j+1)*8192);i++){
                auto f=face(int(i));
                if(size_t(f.a)>=mesh.nv||size_t(f.b)>=mesh.nv||size_t(f.c)>=mesh.nv||
                   frames[f.a]!=frames[f.b]||frames[f.b]!=frames[f.c])
                    throw std::runtime_error("cross-frame triangle or invalid index");
                auto t=triangle(f);boxes[i]=box_of(t);
                auto e=precise::as_double(t.b)-precise::as_double(t.a);
                auto g=precise::as_double(t.c)-precise::as_double(t.a);
                auto u=coord(f.b)-coord(f.a),v=coord(f.c)-coord(f.a);
                auto normal=e.cross_with(g);double area2=normal.product(normal);
                double d=det(u,v);
                if(area2<=1.e-12||!(d>0))throw std::runtime_error("inverted or degenerate saved geometry");
                double a=.5*std::sqrt(area2);m.all+=a;
                double tr=(e.product(e)*norm2(v)+g.product(g)*norm2(u)-2*e.product(g)*dot(u,v))/(d*d);
                double product=area2/(d*d),hi=.5*(tr+std::sqrt(std::max(0.,tr*tr-4*product)));
                // Repeat the test on the published coordinates, including
                // the final rigid transform and frame placement.
                if(hi<=1/(.9*.9)&&hi>0&&product/hi>=1/(1.1*1.1))m.band+=a;
                else m.bad++;
            }
        });
        std::free(mesh.uv64);mesh.uv64=nullptr;
        Lattice small(whole,12.f),large(whole,40.f);
        blocks.reserve(mesh.nf/12);
        for(int i=0;i<int(mesh.nf);){
            Block b{};b.begin=i;b.bounds=boxes[i++];
            while(i<int(mesh.nf)&&i-b.begin<96){
                auto bounds=b.bounds;bounds.add(boxes[i].lo);bounds.add(boxes[i].hi);
                if(width(bounds)>14.f)break;
                b.bounds=bounds;i++;
            }
            b.end=i;
            auto span=width(b.bounds);
            if(span>14){wide=std::max(wide,double(span));nonregular++;}
            auto &grid=span>14?large:small;
            auto &cell=grid.heads[grid.index(center(b.bounds))];
            b.next=cell;cell=int(blocks.size());blocks.push_back(b);
        }
        std::cout<<"indexed "<<blocks.size()<<" spatial groups, "<<nonregular<<" wide at "<<seconds()<<" s"<<std::endl;
        std::atomic<u64> completed{0};
        vector<vector<Finding>> problems((blocks.size()+2047)/2048);
        parallel(threads,problems.size(),[&](size_t batch){
            auto &list=problems[batch];
            for(size_t i=batch*2048;i<std::min(blocks.size(),(batch+1)*2048);i++){
                auto &a=blocks[i];double w=width(a.bounds);
                auto scan=[&](const Lattice &grid,double span,bool any){
                    grid.visit(center(a.bounds),float(.5*(w+span)+separation+.01),[&](int head){
                        for(int j=head;j>=0;j=blocks[j].next){
                            if(!any&&size_t(j)>i)continue;
                            auto &b=blocks[j];
                            if(!overlap(a.bounds,b.bounds))continue;
                            for(int f=a.begin;f<a.end;f++){
                                if(!overlap(boxes[f],b.bounds))continue;
                                auto x=face(f);auto left=triangle(x);
                                for(int g=b.begin;g<(size_t(j)==i?f:b.end);g++){
                                    if(!overlap(boxes[f],boxes[g]))continue;
                                    auto y=face(g);
                                    precise::Intersection result;
                                    if(precise::conflict(left,triangle(y),&result))
                                        list.push_back({f,g,result.area,result.gap,incident(x,y)});
                                }
                            }
                        }
                    });
                };
                scan(small,14.,w>14);
                if(w>14)scan(large,wide,false);
            }
            u64 done=++completed;
            if(!(done%2048))std::cout<<"audited "<<done<<"/"<<problems.size()<<" batches at "<<seconds()<<" s"<<std::endl;
        });
        u64 adjacent=0,within=0,cross_frame=0;
        std::ofstream log(out/"conflicts.csv");
        log<<"face_a,face_b,frame_a,frame_b,area,gap,adjacent\n"<<std::setprecision(14);
        for(auto &batch:problems)for(auto &r:batch){
            int a=frames[face(r.a).a],b=frames[face(r.b).a];
            if(r.adjacent)adjacent++;
            else if(a==b)within++;
            else cross_frame++;
            log<<r.a<<','<<r.b<<','<<a<<','<<b<<','<<r.area<<','<<r.gap<<','<<r.adjacent<<'\n';
        }
        log.close();check(log.good(),"conflict readback");
        Mass m;
        for(auto &v:metrics){m.all+=v.all;m.band+=v.band;m.bad+=v.bad;}
        std::ofstream report(out/"audit.json");
        report<<std::setprecision(16)<<"{\n  \"faces\": "<<mesh.nf<<", \"vertices\": "<<mesh.nv
              <<", \"area\": "<<m.all<<", \"in_band\": "<<m.band<<", \"out_of_band_faces\": "<<m.bad
              <<",\n  \"incident\": "<<adjacent<<", \"within_frame\": "<<within<<", \"cross_frame\": "
              <<cross_frame<<", \"remaining_conflicts\": "<<within+cross_frame<<"\n}\n";
        report.close();check(report.good(),"audit summary");
        std::cout<<"checked "<<mesh.nf<<" faces, nonincident conflicts "<<within+cross_frame
                 <<" adjacent "<<adjacent<<", out of band "<<m.bad<<" at "<<seconds()<<" s"<<std::endl;
    }
};
} // namespace gc
