#pragma once
#include "credits.hpp"
#include "postcheck.hpp"

namespace gc {
// Isolate missing historical pixels that can be traced to a *whole*
// original triangle. These are candidate faces, never recovery credits.
struct Unmapped {
    Validation source,atlas;
    enum Status : uint8_t { no_face, straddles, stretch, occupied, repeated, candidate, count };
    struct Entry {int face;Status status;};
    struct Strip {
        vector<int> input;
        vector<Entry> touched;
        std::array<u64,count> totals{};
    };
    struct Flat {
        UV a,u,v;
        double d,x0,x1,y0,y1;
        Flat(const Validation &m,Face f){
            a=m.coord(f.a);auto b=m.coord(f.b),c=m.coord(f.c);
            u=b-a;v=c-a;d=det(u,v);
            x0=std::min({a.x,b.x,c.x});x1=std::max({a.x,b.x,c.x});
            y0=std::min({a.y,b.y,c.y});y1=std::max({a.y,b.y,c.y});
        }
        template<class Fn> bool samples(const TrayStrip &s,Fn fn)const{
            if(std::abs(d)<=1.e-12)return false;
            int xlo=std::max(s.x0,int(std::floor(x0))),xhi=std::min(s.x1-1,int(std::floor(x1)));
            int ylo=std::max(s.y0,int(std::floor(y0))),yhi=std::min(s.y1-1,int(std::floor(y1)));
            // Include diagonal ties here, then resolve them by pixel below.
            double sign=d<0?-1:1;
            for(int y=ylo;y<=yhi;y++)for(int x=xlo;x<=xhi;x++){
                if(!s.test(x,y))continue;
                auto p=UV{x+.5,y+.5}-a;
                double i=sign*det(p,v),j=sign*det(u,p);
                if(i>=0&&j>=0&&i+j<=std::abs(d)&&fn(x,y))return true;
            }
            return false;
        }
        bool within(const Triangle &t)const{
            auto e=precise::as_double(t.b)-precise::as_double(t.a);
            auto g=precise::as_double(t.c)-precise::as_double(t.a);
            auto n=e.cross_with(g);
            double tr=(e.product(e)*norm2(v)+g.product(g)*norm2(u)-2*e.product(g)*dot(u,v))/(d*d);
            double product=n.product(n)/(d*d);
            double hi=.5*(tr+std::sqrt(std::max(0.,tr*tr-4*product)));
            return hi>0&&hi<=1/(.9*.9)&&product/hi>=1/(1.1*1.1);
        }
    };
    void run(const fs::path &layout,const fs::path &base,const fs::path &trial,
             const fs::path &out,int threads){
        check(threads>0&&threads<=64&&fs::exists(trial/"validation"/"audit.json")&&fs::is_empty(out),
              "need a checked atlas and empty output directory");
        vector<TrayStrip> holes;
        ledger(base,trial.parent_path(),threads,out/"distances.csv",&holes);
        u64 total=0;
        for(auto &s:holes){
            total+=s.covered-s.mapped;
            vector<int>().swap(s.candidates);vector<TrayStrip::Credit>().swap(s.hits);
            vector<vector<int>>().swap(s.alternatives);
        }
        std::cout<<"trace "<<total<<" missing mask pixels at "<<seconds()<<" s"<<std::endl;
        auto &old=source.mesh;
        check(!gc_load((layout/"stage6_repaired.vmesh").string().c_str(),&old)&&
              old.uv64&&old.nf<=INT32_MAX&&old.nv<=INT32_MAX,"need original repaired triangles");
        vector<Strip> strips(holes.size());
        // The UV x intervals are sorted and disjoint, including strips
        // spanning several charts. Keep a separate list for each strip.
        size_t k=0;
        for(int i=0;i<int(old.nf);i++){
            auto f=source.face(i);
            for(int v:{f.a,f.b,f.c})check(size_t(v)<old.nv,"bad original face");
            Flat uv(source,f);
            if(k==holes.size()||holes[k].x1<=uv.x0||(k&&holes[k-1].x1>uv.x0))
                k=std::lower_bound(holes.begin(),holes.end(),uv.x0,
                   [](const TrayStrip &s,double x){return s.x1<=x;})-holes.begin();
            for(size_t j=k;j<holes.size()&&holes[j].x0<=uv.x1;j++){
                auto &s=holes[j];
                if(s.mapped<u64(s.covered)&&s.y0<=uv.y1&&s.y1>uv.y0)strips[j].input.push_back(i);
            }
        }
        std::cout<<"indexed original strips at "<<seconds()<<" s"<<std::endl;
        parallel(threads,strips.size(),[&](size_t j){
            auto &s=holes[j];auto &r=strips[j];
            for(int i:r.input){
                auto f=source.face(i);Flat uv(source,f);
                if(!uv.samples(s,[](int,int){return true;}))continue;
                // A face crossing two strip boundaries cannot be imported
                // whole into just one of those original strips.
                Status flag=uv.x0<s.x0||uv.x1>s.x1?straddles:
                            uv.within(source.triangle(f))?candidate:stretch;
                r.touched.push_back({i,flag});
            }
            vector<int>().swap(r.input);
        });
        u64 examined=0;
        for(auto &r:strips)examined+=r.touched.size();
        std::cout<<"found "<<examined<<" original face contacts at "<<seconds()<<" s"<<std::endl;
        check_candidates(trial,threads,strips);
        resolve(strips,out);
        parallel(threads,strips.size(),[&](size_t j){
            auto &s=holes[j];auto &r=strips[j];
            size_t w=s.x1-s.x0;
            vector<Status> best(w*(s.y1-s.y0),no_face);
            r.totals[no_face]=s.covered-s.mapped;
            for(auto &x:r.touched){
                Flat uv(source,source.face(x.face));
                uv.samples(s,[&](int a,int b){
                    auto &slot=best[size_t(b-s.y0)*w+a-s.x0];
                    if(x.status>slot){r.totals[slot]--;slot=x.status;r.totals[slot]++;}
                    return false;
                });
            }
        });
        std::ofstream csv(out/"missing.csv");
        csv<<"strip,missing,no_face,crosses_strip,stretch,occupied,repeated,candidate\n";
        std::array<u64,count> sum{};
        for(size_t j=0;j<strips.size();j++){
            auto &s=holes[j];auto &r=strips[j];
            csv<<s.index<<','<<s.covered-s.mapped;
            u64 subtotal=0;
            for(int t=0;t<count;t++){
                auto n=r.totals[t];
                check(n<=u64(s.covered),"strip count underflow");
                csv<<','<<n;sum[t]+=n;subtotal+=n;
            }
            check(subtotal+s.mapped==u64(s.covered),"incomplete strip");
            csv<<'\n';
        }
        csv.close();check(csv.good(),"missing strip counts");
        std::cout<<"trace complete";
        for(auto n:sum)std::cout<<" "<<n;
        std::cout<<" at "<<seconds()<<" s"<<std::endl;
    }
    void check_candidates(const fs::path &trial,int threads,vector<Strip> &strips){
        auto &m=atlas.mesh;
        check(!gc_load((trial/"result"/"global_surface.vmesh").string().c_str(),&m)&&m.nf>0&&
              m.nf<=INT32_MAX&&m.nv<=INT32_MAX,"read final atlas");
        std::free(m.uv64);m.uv64=nullptr;
        // Include every seam in the final export. Large triangles use a
        // second grid so a long seam cannot escape the regular query.
        Bounds extent;
        for(int i=0;i<int(m.nv);i++)extent.add(atlas.point(i));
        Lattice local(extent,12.f),wide(extent,40.f);
        auto &blocks=atlas.blocks;blocks.reserve(m.nf/12);
        float extra=0;
        for(int i=0;i<int(m.nf);){
            Validation::Block block{};block.begin=i;
            while(i<int(m.nf)&&i-block.begin<96){
                auto box=block.bounds;auto f=atlas.face(i);
                for(int j:{f.a,f.b,f.c})box.add(atlas.point(j));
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
        std::cout<<"indexed "<<m.nf<<" installed faces at "<<seconds()<<" s"<<std::endl;
        parallel(threads,strips.size(),[&](size_t j){
            for(auto &x:strips[j].touched)if(x.status==candidate){
                auto t=source.triangle(source.face(x.face));auto box=box_of(t);
                auto test=[&](int head){
                    for(int i=head;i>=0&&x.status==candidate;i=blocks[i].next){
                        auto &b=blocks[i];
                        if(!overlap(box,b.bounds))continue;
                        for(int f=b.begin;f<b.end;f++){
                            auto other=atlas.triangle(atlas.face(f));
                            if(overlap(box,box_of(other))&&precise::conflict(t,other)){
                                x.status=occupied;return;
                            }
                        }
                    }
                };
                float reach=.5f*width(box)+separation+.01f;
                local.visit(center(box),reach+7.f,test);
                if(extra>0)wide.visit(center(box),reach+.5f*extra,test);
            }
        });
        std::cout<<"checked installed material at "<<seconds()<<" s"<<std::endl;
    }
    void resolve(vector<Strip> &strips,const fs::path &out){
        // A later contender can lose only to an actual retained face.
        // The order of the frozen strip masks and face IDs breaks ties.
        std::unordered_map<u64,vector<int>> cells;
        vector<int> saved;
        for(auto &r:strips)for(auto &x:r.touched)if(x.status==candidate){
            auto t=source.triangle(source.face(x.face));auto box=box_of(t);
            bool hit=Added::visit(box,[&](u64 key){
                auto i=cells.find(key);
                if(i==cells.end())return false;
                for(int id:i->second){
                    auto other=source.triangle(source.face(id));
                    if(overlap(box,box_of(other))&&precise::conflict(t,other))return true;
                }
                return false;
            });
            if(hit){x.status=repeated;continue;}
            saved.push_back(x.face);
            Added::visit(box,[&](u64 key){cells[key].push_back(x.face);return false;});
        }
        std::sort(saved.begin(),saved.end());
        check(std::adjacent_find(saved.begin(),saved.end())==saved.end(),"source face repeated");
        save_data(out/"candidates.i32",saved);
        std::cout<<"retained "<<saved.size()<<" whole candidate faces at "<<seconds()<<" s"<<std::endl;
    }
};
} // namespace gc
