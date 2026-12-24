#pragma once
#include "postcheck.hpp"

namespace gc {
// The annotator pager requires one contiguous run of vertices AND faces per
// chart. Stitches deliberately cross old chart boundaries. Give each final
// frame a new chart, with reversible permutations back to the audited atlas.
// No UV recentering, welding, filling or remeshing happens at import.
struct Catalog {
    struct Page {
        int id=0,x=0,w=0,h=0,depth=0,islands=0;
        u64 retained=0,added=0;
        size_t v0=0,f0=0,nv=0,nf=0;
        double area=0,band=0,xmax=0,ymax=0;
    };
    vector<Page> pages;
    vector<int> lookup;
    Validation source;
    void ledger(const fs::path &path){
        string line;
        std::ifstream input(path);
        check(bool(std::getline(input,line))&&line=="frame,x0,width,height,depth,islands,retained_pixels,bridge_pixels",
              "unexpected frame ledger");
        while(std::getline(input,line)){
            std::replace(line.begin(),line.end(),',',' ');
            std::istringstream row(line);
            Page p;
            check(bool(row>>p.id>>p.x>>p.w>>p.h>>p.depth>>p.islands>>p.retained>>p.added)&&
                  p.x>=0&&p.w>0&&p.h>0&&p.id>=0&&size_t(p.id)<source.mesh.nf&&
                  p.depth>=0&&p.depth<=6&&p.islands>0,"invalid frame dimensions");
            if(!pages.empty()){
                auto &last=pages.back();
                check(p.id>last.id&&u64(p.x)>=u64(last.x)+last.w+32,"unordered or overlapping frame ranges");
            }
            lookup.resize(size_t(p.id)+1,-1);
            lookup[p.id]=int(pages.size());pages.push_back(p);
        }
        check(input.eof()&&!pages.empty(),"empty or truncated frame ledger");
    }
    void run(const fs::path &trial,const fs::path &dest,int threads){
        check(threads>=1&&threads<=64&&!fs::exists(dest),"catalog requires a fresh output directory");
        auto tmp=dest;tmp+=".pending";
        check(fs::create_directory(tmp),"catalog output exists");
        auto dir=trial/"result";
        auto &m=source.mesh;
        check(gc_load((dir/"global_surface.vmesh").string().c_str(),&m)==0&&m.nv>0&&m.nf>0&&
              m.nv<INT32_MAX&&m.nf<INT32_MAX,"bad atlas for intake");
        ledger(dir/"frames.csv");
        auto frame=load<int>(dir/"global_surface_frame.i32");
        check(frame.size()==m.nv,"bad frame map");
        for(int &k:frame){
            k=lookup.at(k);
            if(k<0)throw std::runtime_error("vertex outside catalog");
            pages[k].nv++;
        }
        for(int i=0;i<int(m.nf);i++){
            auto f=source.face(i);
            if(size_t(f.a)>=m.nv||size_t(f.b)>=m.nv||size_t(f.c)>=m.nv||
               frame[f.a]!=frame[f.b]||frame[f.a]!=frame[f.c])throw std::runtime_error("uncatalogued triangle");
            pages[frame[f.a]].nf++;
        }
        size_t nv=0,nf=0;
        for(auto &p:pages){
            check(p.nv>=3&&p.nf>0,"empty chart");
            p.v0=nv;p.f0=nf;nv+=p.nv;nf+=p.nf;p.nv=p.nf=0;
        }
        vector<int> vertex(nv),face(nf),index(nv);
        for(int i=0;i<int(nv);i++){
            auto &p=pages[frame[i]];
            index[i]=int(p.v0+p.nv++);vertex[index[i]]=i;
        }
        for(int i=0;i<int(nf);i++){
            auto &p=pages[frame[m.faces[3ull*i]]];
            face[p.f0+p.nf++]=i;
        }
        vector<int>().swap(frame);
        std::cout<<"identified "<<pages.size()<<" charts at "<<seconds()<<" s"<<std::endl;
        // Check original 3-D area in band in each chart, in double precision.
        parallel(threads,pages.size(),[&](size_t j){
            auto &p=pages[j];
            for(size_t i=p.v0;i<p.v0+p.nv;i++){
                auto q=source.coord(vertex[i]);
                if(!(q.x>=p.x-1.e-7&&q.x<p.x+double(p.w)&&q.y>=-1.e-7&&q.y<p.h))
                    throw std::runtime_error("UV outside catalog frame");
                p.xmax=std::max(p.xmax,q.x);p.ymax=std::max(p.ymax,q.y);
            }
            for(size_t i=p.f0;i<p.f0+p.nf;i++){
                auto f=source.face(face[i]);auto t=source.triangle(f);
                auto a=precise::as_double(t.b)-precise::as_double(t.a);
                auto b=precise::as_double(t.c)-precise::as_double(t.a);
                auto u=source.coord(f.b)-source.coord(f.a),v=source.coord(f.c)-source.coord(f.a);
                auto n=a.cross_with(b);double area2=n.product(n),d=det(u,v);
                if(!(area2>1.e-12&&d>0))throw std::runtime_error("invalid catalog triangle");
                double tr=(a.product(a)*norm2(v)+b.product(b)*norm2(u)-2*a.product(b)*dot(u,v))/(d*d);
                double det2=area2/(d*d),hi=.5*(tr+std::sqrt(std::max(0.,tr*tr-4*det2)));
                double area=.5*std::sqrt(area2);p.area+=area;
                if(hi>0&&hi<=1/(.9*.9)&&det2/hi>=1/(1.1*1.1))p.band+=area;
            }
            if(!(p.area>0&&p.band>=.90*p.area))throw std::runtime_error("catalog chart below area threshold");
        });
        std::cout<<"checked per-chart area at "<<seconds()<<" s"<<std::endl;
        save_data(tmp/"global_vertex.i32",vertex);save_data(tmp/"global_face.i32",face);
        std::ofstream csv(tmp/"global_frames.csv"),pack(tmp/"region_pack.csv");
        csv<<"chart,frame,vertex_start,vertices,face_start,faces,x0,width,height,islands,depth,area,in_band\n";
        pack<<"chart,protected_region,du,dv,origin_u,origin_v,cosine,sine,sequence,approx_turn_lo,approx_turn_hi,source_supported_charts,mirror\n";
        vector<int> labels(nv);
        double min_band=1,width=0,height=0;
        for(int j=0;j<int(pages.size());j++){
            auto &p=pages[j];
            std::fill_n(labels.data()+p.v0,p.nv,j);
            csv<<j<<','<<p.id<<','<<p.v0<<','<<p.nv<<','<<p.f0<<','<<p.nf<<','<<p.x<<','<<p.w<<','<<p.h
               <<','<<p.islands<<','<<p.depth<<','<<std::setprecision(17)<<p.area<<','<<p.band<<'\n';
            pack<<j<<','<<j<<",0,0,0,0,1,0,"<<j<<",,,1,0\n";
            min_band=std::min(min_band,p.band/p.area);
            width=std::max(width,p.xmax);height=std::max(height,p.ymax);
        }
        csv.close();pack.close();check(csv.good()&&pack.good(),"catalog ledger write");
        save_data(tmp/"stage6_repaired_chart.i32",labels);
        {
            auto charts=load<int>(dir/"global_surface_chart.i32");
            check(charts.size()==nv,"bad provenance");
            for(size_t i=0;i<nv;i++)labels[i]=charts[vertex[i]];
            save_data(tmp/"global_original_chart.i32",labels);
        }
        vector<int>().swap(labels);
        {
            auto flags=load<uint8_t>(dir/"global_surface_support.u8");
            check(flags.size()==nv,"bad support");
            vector<uint8_t> sorted(nv);
            for(size_t i=0;i<nv;i++)sorted[i]=flags[vertex[i]];
            save_data(tmp/"global_support.u8",sorted);
        }
        vector<float> xyz(3*nv);
        for(size_t i=0;i<nv;i++)std::memcpy(&xyz[i*3],m.verts+3ull*vertex[i],12);
        std::free(m.verts);m.verts=nullptr;
        vector<double> uv(2*nv);
        for(size_t i=0;i<nv;i++)std::memcpy(&uv[i*2],m.uv64+2ull*vertex[i],16);
        std::free(m.uv64);m.uv64=nullptr;vector<int>().swap(vertex);
        vector<int> triangles(3*nf);
        for(size_t i=0;i<nf;i++){
            auto f=source.face(face[i]);
            triangles[3*i]=index[f.a];triangles[3*i+1]=index[f.b];triangles[3*i+2]=index[f.c];
        }
        std::free(m.faces);m.faces=nullptr;vector<int>().swap(face);vector<int>().swap(index);
        auto path=(tmp/"stage6_repaired.vmesh").string();
        std::cout<<"writing chart-contiguous copy at "<<seconds()<<" s"<<std::endl;
        check(!gc_write(path.c_str(),xyz.data(),nv,triangles.data(),nf,uv.data()),"catalog mesh write");
        uint64_t v=0,f=0;
        check(!gc_dimensions(path.c_str(),&v,&f)&&v==nv&&f==nf&&fs::file_size(path)==64+28*nv+12*nf,
              "catalog header mismatch");
        std::ifstream file(path,std::ios::binary);file.seekg(64);
        vector<char> chunk(8*1024*1024);
        auto verify=[&](const void *p,size_t bytes){
            for(size_t i=0;i<bytes;i+=chunk.size()){
                size_t n=std::min(chunk.size(),bytes-i);read(file,chunk.data(),n);
                if(std::memcmp(chunk.data(),static_cast<const char*>(p)+i,n))throw std::runtime_error("catalog readback mismatch");
            }
        };
        verify(xyz.data(),nv*12);verify(uv.data(),nv*16);verify(triangles.data(),nf*12);file.close();
        std::ofstream receipt(tmp/"ribbon_layout.json");
        receipt<<std::setprecision(17)<<"{\"schema\":\"global-closeup-catalog-v1\",\"kept\":true,"
               <<"\"ordering\":\"verified_frames\",\"connected_strip\":false,\"identity_certified\":false,"
               <<"\"source_only\":false,\"mesh_readback\":true,\"pitch\":1,\"gap\":32,\"dropped_charts\":[],"
               <<"\"charts\":"<<pages.size()<<",\"regions\":"<<pages.size()<<",\"vertices\":"<<nv<<",\"faces\":"<<nf
               <<",\"width\":"<<width<<",\"height\":"<<height<<",\"minimum_chart_fraction\":"<<min_band<<"}\n";
        receipt.close();check(receipt.good(),"catalog receipt");
        publish_directory(tmp,dest);
        std::cout<<"catalog verified at "<<seconds()<<" s"<<std::endl;
    }
};
}
