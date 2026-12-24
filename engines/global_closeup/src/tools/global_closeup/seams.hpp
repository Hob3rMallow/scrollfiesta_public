#pragma once
#include "measure.hpp"
#include "contacts.hpp"

namespace gc {
// A seam is a proposal between two exterior half-edges in the mesh that
// actually survived the global arbitration. A vote between chart boxes is
// insufficient: attachments must reach the same edge-connected island.
struct Exposed {
    int u,v,component;
};
struct Rim {
    V p,n,out;
    int next=-1;
};
struct PhysicalComponent {
    int section;
    int key;
    u64 pixels;
};
struct EdgeMatch {
    int first,second;
    float gap,deviation,cosine,facing;
};
struct OutputMesh {
    GCInput m{};
    vector<SectionCount> sections;
    vector<V> n;
    vector<int> chart,region;
    vector<uint8_t> support;
    ~OutputMesh(){gc_release(&m);}
    V point(int i)const{V a;std::memcpy(&a,m.verts+3ull*i,12);return a;}
    UV coord(int i)const{return {m.uv64[2ull*i],m.uv64[2ull*i+1]};}
    vector<int> excluded;
    vector<int> split_diagonals;
    size_t split_count=0;
    // Separate incident face corners at a UV cut, retaining the original
    // face ID, winding, world position and data provenance of every sample.
    // Insert each extra vertex beside its source so that the regular-grid
    // edge ordering (including the two diagonal directions) is unchanged.
    vector<int> partition(const vector<u32> &corners,vector<int> debits,bool inverse_map){
        check(!split_count&&excluded.empty()&&m.nv<INT32_MAX&&m.nf<INT32_MAX,"invalid partition mesh");
        vector<int> ids(m.nv);
        for(size_t i=0;i<corners.size();i++){
            size_t corner=corners[i];
            check(corner<m.nf*3&&(!i||corners[i-1]<corner),"invalid or repeated partition corner");
            auto &id=ids.at(m.faces[corner]);
            if(!id){id=1;split_count++;}
        }
        for(size_t i=0;i<debits.size();++i)
            check(debits[i]>=0&&size_t(debits[i])<m.nf&&(!i||debits[i-1]<debits[i]),"invalid split diagonal");
        split_diagonals=std::move(debits);
        size_t nv=m.nv+split_count;
        check(nv<INT32_MAX,"too many split vertices");
        size_t next=0;
        for(auto &id:ids){size_t add=1+id;id=int(next);next+=add;}
        check(next==nv,"wrong boundary size");
        for(auto &s:sections){
            s.v0=s.v0==m.nv?nv:size_t(ids.at(s.v0));
            s.v1=s.v1==m.nv?nv:size_t(ids.at(s.v1));
        }
        for(size_t j=0;j<m.nf*3;j++)m.faces[j]=ids[m.faces[j]];
        for(auto j:corners)m.faces[j]++;
        auto *points=static_cast<float*>(std::realloc(m.verts,3*nv*sizeof(float)));
        check(points!=nullptr,"cannot expand vertex array");m.verts=points;
        auto *uv=static_cast<double*>(std::realloc(m.uv64,2*nv*sizeof(double)));
        check(uv!=nullptr,"cannot expand UV array");m.uv64=uv;
        chart.resize(nv);n.resize(nv);support.resize(nv);
        if(inverse_map)ids.resize(nv);
        for(size_t j=m.nv;j-->0;){
            size_t first_vertex=ids[j];
            for(size_t v=next;v-->first_vertex;){
                if(v!=j){
                    std::copy_n(m.verts+3*j,3,m.verts+3*v);
                    std::copy_n(m.uv64+2*j,2,m.uv64+2*v);
                    chart[v]=chart[j];n[v]=n[j];support[v]=support[j];
                }
                if(inverse_map)ids[v]=int(j);
            }
            next=first_vertex;
        }
        m.nv=nv;
        if(!inverse_map)vector<int>().swap(ids);
        return ids;
    }
    // Only triangles crossing a selected ownership cut are suppressed. The
    // frozen export and its vertex numbering remain immutable on disk. Apply
    // the same increasing old -> new indices on every read and on the labels.
    vector<int> trim(const vector<int> &drop){
        check(excluded.empty(),"repeated cut");
        int prev=-1;
        for(int j:drop){
            check(j>prev&&j<int(m.nf),"invalid or repeated cut face");
            prev=j;
        }
        excluded=drop;
        vector<int> mapping(m.nv,-1);
        size_t nv=0,nf=0,at=0;
        for(auto &s:sections){
            size_t v0=nv,f0=nf;
            for(size_t j=s.f0;j<s.f1;j++){
                if(at<drop.size()&&j==size_t(drop[at])){at++;continue;}
                for(int k=0;k<3;k++){
                    int v=m.faces[j*3+k];
                    if(size_t(v)<s.v0||size_t(v)>=s.v1)throw std::runtime_error("foreign cut face");
                    mapping[v]=0;m.faces[nf*3+k]=v;
                }
                ++nf;
            }
            for(size_t j=s.v0;j<s.v1;j++)if(mapping[j]==0){
                mapping[j]=int(nv);
                if(nv!=j){
                    std::copy_n(m.verts+j*3,3,m.verts+nv*3);
                    std::copy_n(m.uv64+j*2,2,m.uv64+nv*2);
                    chart[nv]=chart[j];n[nv]=n[j];support[nv]=support[j];
                }
                nv++;
            }
            for(size_t j=f0*3;j<nf*3;j++)m.faces[j]=mapping[m.faces[j]];
            s.f0=f0;s.f1=nf;s.v0=v0;s.v1=nv;
        }
        check(at==drop.size()&&nf+at==m.nf,"incomplete cut");
        m.nv=nv;m.nf=nf;chart.resize(nv);n.resize(nv);support.resize(nv);
        return mapping;
    }
    void load_files(const fs::path &base,const fs::path &overlay={},bool orient=true){
        auto folder=base/"result";
        std::ifstream index(folder/"sections.csv");string line;
        check(bool(std::getline(index,line)),"missing published sections");
        size_t nv=0,nf=0;
        while(std::getline(index,line)){
            SectionCount s{};int partner;
            std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);
            check(bool(row>>s.id>>partner>>s.v0>>s.v1>>s.f0>>s.f1>>s.offset>>s.step)&&
                  s.v0==nv&&s.f0==nf&&s.f1>=nf&&s.v1>=nv&&s.step>=1&&s.step<=4,"bad section ranges");
            sections.push_back(s);nv=s.v1;nf=s.f1;
        }
        check(index.eof()&&nv<INT32_MAX&&nf<INT32_MAX,"incomplete published sections");
        check(gc_load((folder/"global_surface.vmesh").string().c_str(),&m)==0&&nv==m.nv&&nf==m.nf,"mesh size");
        chart=load<int>(folder/"global_surface_chart.i32");
        region=load<int>(base/"regions.i32");
        n=load<V>(folder/"global_surface_nrm.f32");
        if(fs::exists(folder/"global_surface_support.u8"))support=load<uint8_t>(folder/"global_surface_support.u8");
        else support.resize(m.nv);
        check(n.size()==nv && chart.size()==nv && support.size()==nv,"bad mesh metadata");
        if(orient&&!overlay.empty()&&fs::exists(overlay/"orientation.i8")){
            auto flips=load<int8_t>(overlay/"orientation.i8");
            check(flips.size()==sections.size(),"wrong orientation count");
            // Reverse winding and the U axis together. The positions, face
            // indices and their historical projections remain immutable.
            // Reflect before cutting, so the same pivot serves every branch.
            for(size_t i=0;i<sections.size();i++){
                auto &s=sections[i];
                check(flips[i]==1||flips[i]==-1,"invalid section sign");
                if(flips[i]>0)continue;
                double x=s.offset;
                for(size_t j=s.v0;j<s.v1;++j)x=std::max(x,m.uv64[2*j]);
                for(size_t j=s.v0;j<s.v1;++j){
                    m.uv64[2*j]=s.offset+(x-m.uv64[2*j]);n[j]=n[j]*-1.f;
                }
                for(size_t j=s.f0;j<s.f1;++j)std::swap(m.faces[3*j+1],m.faces[3*j+2]);
            }
        }
        if(!overlay.empty()&&fs::exists(overlay/"split_corners.u32")){
            check(fs::file_size(overlay/"excluded.i32")==0,"cannot combine a partition with deleted faces");
            // The historical ledger projects original faces before winding
            // reversal. Its corner indices differ, its face order does not.
            if(orient)partition(load<u32>(overlay/"split_corners.u32"),load<int>(overlay/"split_diagonals.i32"),false);
        }else if(!overlay.empty()&&fs::exists(overlay/"excluded.i32"))trim(load<int>(overlay/"excluded.i32"));
        std::cout<<"read "<<m.nf<<" faces across "<<sections.size()<<" sections at "<<seconds()<<" s"<<std::endl;
    }
    Rim rim(const Exposed &e)const{
        V u=point(e.u),v=point(e.v),normal=unit(n[e.u]+n[e.v]);
        return {(u+v)*.5f,normal,unit(cross(v-u,normal))};
    }
    void exposed(size_t k,vector<uint8_t> &qualifying,vector<Exposed> &out,
                 vector<PhysicalComponent> &pieces,vector<int> &labels){
        auto &s=sections[k];
        if(s.v1==s.v0)return;
        Components detail;s.count(m,region,chart,qualifying,16,250000,&detail,
                                  split_diagonals.empty()?nullptr:&split_diagonals);
        vector<int> rewrite(s.f1-s.f0,-1);
        for(int i=0;i<int(detail.pixels.size());i++)if(detail.pixels[i]){
            rewrite[i]=int(pieces.size());pieces.push_back({int(k),i,detail.pixels[i]});
        }
        vector<std::array<int,4>> edges(s.v1-s.v0,{-1,-1,-1,-1});
        for(int i=0;i<int(s.f1-s.f0);i++){
            int *f=m.faces+3*(s.f0+i);
            int component=rewrite[detail.root[i]];check(component>=0,"invalid component");
            labels[s.f0+i]=component;
            for(int j=0;j<3;j++){
                int u=f[j],v=f[(j+1)%3];
                int a=std::min(u,v),b=std::max(u,v);
                UV d=coord(b)-coord(a);
                int side=!d.y?0:!d.x?1:d.x>0?2:3;
                auto &edge=edges[a-s.v0][side];
                if(edge==-1)edge=3*i+j;
                else{check(edge>=0,"nonmanifold surface");edge=-2;}
            }
        }
        for(auto &row:edges)for(int e:row)if(e>=0){
            size_t ix=s.f0+e/3;int *f=m.faces+3*ix;
            out.push_back({f[e%3],f[(e+1)%3],labels[ix]});
        }
    }
};
template<class T> inline void save_data(fs::path path,const vector<T> &items){
    std::ofstream out(path,std::ios::binary);
    write(out,items.data(),items.size());out.close();check(out.good(),"write "+path.string());
}
struct Coast {
    vector<Exposed> boundary;
    vector<int8_t> sign;
    vector<PhysicalComponent> parts;
    vector<int> labels;
    void extract(OutputMesh &data,int threads){
        labels.resize(data.m.nf);
        vector<uint8_t> good(data.m.nf);
        for(size_t lo=0;lo<data.sections.size();lo+=2048){
            size_t n=std::min(size_t(2048),data.sections.size()-lo);
            vector<vector<Exposed>> local(n);
            vector<vector<PhysicalComponent>> sets(n);
            parallel(threads,n,[&](size_t j){data.exposed(lo+j,good,local[j],sets[j],labels);});
            for(size_t j=0;j<n;j++){
                auto &s=data.sections[lo+j];
                int base=int(parts.size());
                parts.insert(parts.end(),sets[j].begin(),sets[j].end());
                for(size_t k=s.f0;k<s.f1;k++)labels[k]+=base;
                for(auto e:local[j]){e.component+=base;boundary.push_back(e);}
            }
        }
        check(!boundary.empty() && boundary.size()<INT32_MAX,"no open edges or excessive rim");
        std::cout<<"identified "<<parts.size()<<" components "<<boundary.size()<<" free edges at "
                 <<seconds()<<" s"<<std::endl;
    }
    void save(OutputMesh &data,const fs::path &dir){
        save_data(dir/"halfedges.bin",boundary);
        save_data(dir/"components.bin",parts);
        save_data(dir/"face_component.i32",labels);
        std::ofstream csv(dir/"islands.csv");csv<<"component,section,local,pixels,step\n";
        for(size_t j=0;j<parts.size();j++){
            auto c=parts[j];auto &s=data.sections[c.section];
            csv<<j<<','<<s.id<<','<<c.key<<','<<c.pixels<<','<<s.step<<'\n';
        }
        csv.close();check(csv.good(),"island ledger");
    }
    void read_files(const fs::path &dir){
        parts=load<PhysicalComponent>(dir/"components.bin");
        boundary=load<Exposed>(dir/"halfedges.bin");
        labels=load<int>(dir/"face_component.i32");
        // A trimmed overlay already has re-extracted, oriented edges.
        if(fs::exists(dir/"orientation.i8")&&!fs::exists(dir/"excluded.i32")){
            sign=load<int8_t>(dir/"orientation.i8");
            for(auto &e:boundary)if(sign.at(parts[e.component].section)<0)std::swap(e.u,e.v);
        }
    }
};
// Search each nearby island independently. Keep a separate choice for a
// crack within this section. A tiny fragment or obstruction should not
// suppress all other continuations in the outward tangent direction.
inline void find_seams(const fs::path &base,const fs::path &dir,int threads,float radius,int neighbours=1,
                       bool opposite=false,bool stagger=false){
    check(threads>0&&threads<=64&&radius>=4&&radius<=32&&neighbours>=1&&neighbours<=6&&
          !fs::exists(dir/"matches.bin"),"seam settings");
    OutputMesh data;data.load_files(base);
    Coast coast;coast.extract(data,threads);coast.save(data,dir);
    auto &all=coast.boundary;
    vector<Rim> samples(all.size());
    Bounds bounds;
    for(size_t i=0;i<all.size();i++){
        samples[i]=data.rim(all[i]);bounds.add(samples[i].p);
    }
    Lattice bins(bounds,12.f);
    for(int i=0;i<int(samples.size());i++){
        auto &p=samples[i];int &head=bins.heads[bins.index(p.p)];
        p.next=head;head=i;
    }
    std::cout<<"indexed "<<samples.size()<<" boundary edges at "<<seconds()<<" s"<<std::endl;
    // Keep the best facing mate in a *different* section separately, so a
    // neighbouring hole inside the same chart cannot hide a potential join.
    int extra=opposite?std::min(3,neighbours):0;
    size_t row=neighbours+1+extra;
    vector<int> best(all.size()*row,-1);
    // A staggered sampling grid can put the closest edge across a corner.
    // Keep a second contact on the same rim. It gets its own scan profile,
    // never a copy of the best edge's measurements.
    vector<int> alternate(stagger?all.size()*row:0,-1);
    parallel(threads,(all.size()+2047)/2048,[&](size_t batch){
        for(int i=int(batch*2048);i<int(std::min(all.size(),(batch+1)*2048));i++){
            auto &a=samples[i];auto &left=all[i];auto ia=coast.parts[left.component].section;
            float costs[10];std::fill_n(costs,row,1.e10f);
            float next_cost[10];std::fill_n(next_cost,row,1.e10f);
            int *chosen=&best[i*row];
            bins.visit(a.p,radius,[&](int head){
                for(int j=head;j>=0;j=samples[j].next){
                    auto &b=samples[j];auto d=b.p-a.p;float d2=norm2(d);
                    if(d2>radius*radius)continue;
                    auto &right=all[j];if(left.component==right.component)continue;
                    float cosine=dot(a.n,b.n);
                    if(std::abs(cosine)<.88f)continue;
                    float facing=-dot(a.out,b.out);
                    if(facing<.25f)continue;
                    float u=dot(d,a.out),v=-dot(d,b.out);
                    if(u<-.25f||v<-.25f||(u+v<.3f&&(d2>.25f||facing<.7f)))continue;
                    float da=dot(d,a.n),db=dot(d,b.n)*(cosine>0?1.f:-1.f);
                    float dn=std::abs(da+db)*.5f;
                    if(dn>2.1f||std::max(std::abs(da),std::abs(db))>4.f)continue;
                    int kind=coast.parts[right.component].section==ia?0:1;
                    bool reversed=opposite&&kind==1&&cosine<0;
                    if(neighbours>1){
                        if((cosine<.88f&&!reversed)||d2<.0625f)continue;
                        // Longer extrapolations need a well-aligned outward
                        // corridor. Test the complete span in the scan later.
                        if(d2>324.f&&(std::abs(cosine)<.94f||dn>1.5f||facing<.5f||
                           std::min(u,v)<.40f*std::sqrt(d2)))continue;
                    }
                    float distance=d2+7*dn*dn+1.8f*(d2-.5f*(u*u+v*v))+
                                   6.f*(1.f-facing)+24.f*(1-std::abs(cosine));
                    int target=kind;
                    if(kind==1&&(neighbours>1||opposite)){
                        int first=reversed?neighbours+1:1,limit=reversed?neighbours+extra:neighbours;
                        target=first;
                        for(int k=first;k<=limit;k++){
                            if(chosen[k]<0||all[chosen[k]].component==right.component){target=k;break;}
                            if(costs[k]>costs[target])target=k;
                        }
                    }
                    if(stagger&&kind){
                        int prev=chosen[target];
                        int &next=alternate[i*row+target];
                        bool same=prev>=0&&all[prev].component==right.component;
                        if(distance<costs[target]){
                            next=same?prev:-1;
                            next_cost[target]=same?costs[target]:1.e10f;
                        }else if(same&&distance<next_cost[target]){
                            next=j;next_cost[target]=distance;
                        }
                    }
                    if(distance<costs[target]){costs[target]=distance;chosen[target]=j;}
                }
            });
        }
    });
    vector<EdgeMatch> matches;
    for(int i=0;i<int(all.size());i++)for(int k=0;k<=neighbours+extra;k++){
        int j=best[i*row+k];if(j<0)continue;
        int back=-1;
        if(k==0)back=best[j*row];
        else for(int s=k>neighbours?neighbours+1:1;s<=(k>neighbours?neighbours+extra:neighbours);s++){
            int q=best[j*row+s];
            if(q>=0&&all[q].component==all[i].component){back=q;break;}
        }
        if(back<0)continue;
        if(back==i){
            if(j<=i)continue;
        }else{
            // Staggered rims can land on adjacent half-edges, especially
            // across grid resolutions. Require local reciprocity and let
            // physical probes, UV overlap and edge ownership arbitrate.
            if(k==0||neighbours==1||norm2(samples[back].p-samples[i].p)>25.f)continue;
        }
        auto &a=samples[i],&b=samples[j];
        auto c=dot(a.n,b.n);auto d=b.p-a.p;
        matches.push_back({i,j,len(d),std::abs(dot(d,a.n+b.n*(c>0?1.f:-1.f)))*.5f,c,-dot(a.out,b.out)});
    }
    if(stagger){
        size_t initial=matches.size();
        check(initial<INT32_MAX,"too many primary edge matches");
        save_data(dir/"primary.i32",vector<int>{int(initial)});
        for(int i=0;i<int(all.size());i++)for(int k=1;k<=neighbours+extra;k++){
            int j=alternate[i*row+k];if(j<0)continue;
            int first=best[i*row+k];
            check(first>=0&&all[first].component==all[j].component,"wrong secondary rim");
            if(norm2(samples[j].p-samples[first].p)>25.f)continue;
            // Demand the same local reciprocity as a primary match. Skip
            // primary pairs from either direction and emit mutual seconds once.
            int back=-1,other=-1;
            for(int s=k>neighbours?neighbours+1:1;s<=(k>neighbours?neighbours+extra:neighbours);s++){
                int q=best[j*row+s];
                if(q>=0&&all[q].component==all[i].component){back=q;other=alternate[j*row+s];break;}
            }
            if(back<0||back==i||(other==i&&j<i)||norm2(samples[back].p-samples[i].p)>25.f)continue;
            auto &a=samples[i],&b=samples[j];
            auto c=dot(a.n,b.n);auto d=b.p-a.p;
            float dn=std::abs(dot(d,a.n+b.n*(c>0?1.f:-1.f)))*.5f,facing=-dot(a.out,b.out);
            if(std::abs(c)<.93f||dn>1.5f||facing<.38f)continue;
            matches.push_back({i,j,len(d),dn,c,facing});
        }
        std::cout<<"added "<<matches.size()-initial<<" staggered contacts"<<std::endl;
    }
    check(matches.size()<INT32_MAX,"too many edge matches");
    save_data(dir/"matches.bin",matches);
    std::cout<<"found "<<matches.size()<<" mutual boundary correspondences at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
