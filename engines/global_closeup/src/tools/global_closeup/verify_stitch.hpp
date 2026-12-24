#pragma once
#include "stitch.hpp"
#include "rim_export.hpp"

namespace gc {
// Rigid regrouping is an overlay on the immutable, ownership-checked mesh.
// Each original vertex and triangle keeps its index and geometry. Only UVs
// change. New connecting faces form an explicit suffix and never count as
// recovered input material.
// Independently recover the generated output's strip statistic. All frames
// have a gutter wider than the 16 blank columns needed to start a new strip.
struct StripTally {
    u64 pieces=0,small=0,tray=0,all=0;
    void count(const vector<unsigned> &columns){
        u64 area=0;int last=-1;
        auto finish=[&](){
            if(!area)return;
            pieces++;all+=area;
            if(area<250000){small++;tray+=area;}
            area=0;
        };
        for(int i=0;i<int(columns.size());i++)if(columns[i]){
            if(last>=0&&i-last-1>=16)finish();
            area+=columns[i];last=i;
        }
        finish();
    }
    void add(const StripTally &s){pieces+=s.pieces;small+=s.small;tray+=s.tray;all+=s.all;}
    void dump(std::ostream &out)const{
        out<<"{\"total\": "<<all<<", \"tray\": "<<tray<<", \"pieces\": "<<pieces
           <<", \"tray_pieces\": "<<small<<"}";
    }
};
struct Unfolded {
    plane::Box box;
    UV origin;
    vector<int> pieces;
    vector<int> faces;
    vector<plane::Polygon> seams;
    u64 area=0,added=0;
    int w=0,h=0,depth=0;
    StripTally material,combined;
};
struct Counted {
    u64 pixels=0,added=0,claimed=0;
};
// One pixel-centre raster rule for the export and its strip planner.
template<class P,class Sample>
inline int raster_face(const P &p,UV a,UV b,UV c,vector<uint8_t> &occupied,Sample sample){
    check(det(b-a,c-a)>1.e-8,"inverted export triangle");
    constexpr double tol=1.e-7;
    int x0=int(std::ceil(std::min({a.x,b.x,c.x})-.5-tol));
    int y0=int(std::ceil(std::min({a.y,b.y,c.y})-.5-tol));
    int x1=int(std::floor(std::max({a.x,b.x,c.x})-.5+tol));
    int y1=int(std::floor(std::max({a.y,b.y,c.y})-.5+tol));
    if(x0<0||x1>=p.w||y0<0||y1>=p.h)throw std::runtime_error("raster outside frame");
    int count=0;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        auto &bit=occupied[size_t(y)*p.w+x];if(bit)continue;
        UV q{x+.5,y+.5};
        if(det(b-a,q-a)<-tol||det(c-b,q-b)<-tol||det(a-c,q-c)<-tol)continue;
        bit=1;count++;sample(x,y);
    }
    return count;
}
struct VerifiedStitch {
    RimExport correction;
    OutputMesh &sheet;
    const Coast &coast;
    PhysicalPieceSet &model;
    const vector<StitchMap> &map;
    vector<Unfolded> pages;
    vector<Counted> measured;
    vector<int> frame,component;
    size_t old;
    VerifiedStitch(OutputMesh &s,const Coast &c,PhysicalPieceSet &m,const vector<StitchMap> &poses)
        :sheet(s),coast(c),model(m),map(poses),pages(poses.size()),measured(poses.size()),frame(s.m.nv),
         component(c.labels),old(s.m.nf){}
    UV moved(int i,int island)const{
        auto &s=sheet.sections[coast.parts[island].section];
        return map[island].local.apply(sheet.coord(i)-UV{s.offset,0});
    }
    void validate(const vector<Applied> &stitches,const vector<EdgeMatch> &matches,
                  const vector<Profile> &profiles,int threads){
        check(map.size()==coast.parts.size()&&matches.size()==profiles.size(),"missing solution");
        auto trees=plane::build(sheet,coast,threads);
        for(int k=0;k<int(map.size());k++){
            auto &m=map[k];auto &p=pages.at(m.frame);
            check(m.depth>=0&&m.depth<=6&&std::abs(m.local.c*m.local.c+m.local.s*m.local.s-1)<1.e-7,"not rigid");
            check(p.pieces.empty()||p.depth==m.depth,"frame depth mismatch");
            p.depth=m.depth;p.pieces.push_back(k);p.box.include(trees[k].box().moved(m.local));
            auto &lock=map[model.locked[k]];
            check(lock.frame==m.frame&&lock.local.tx==m.local.tx&&lock.local.ty==m.local.ty&&
                  lock.local.c==m.local.c&&lock.local.s==m.local.s,"a shared vertex would be duplicated");
        }
        parallel(threads,pages.size(),[&](size_t j){
            auto &p=pages[j];
            for(size_t x=0;x<p.pieces.size();x++)for(size_t y=x+1;y<p.pieces.size();y++){
                int a=p.pieces[x],b=p.pieces[y];
                auto t=compose(inverse(map[a].local),map[b].local);
                if(coast.parts[a].section==coast.parts[b].section&&
                   std::abs(t.tx)+std::abs(t.ty)+std::abs(t.s)+std::abs(t.c-1.)<1.e-8)continue;
                if(trees[a].intersects(trees[b],t))throw std::runtime_error("overlapping original UVs in frame "+std::to_string(j));
            }
        });
        vector<int> extension;extension.reserve(stitches.size()*6);
        Existing physical(sheet);Added added{sheet,{}};
        vector<uint8_t> used(coast.boundary.size());
        std::unordered_map<u64,int> edges;
        for(auto &item:stitches){
            auto &link=item.joint;
            const auto &m=matches.at(link.match);int a=item.a,b=item.b;
            check(map.at(a).frame==map.at(b).frame&&map[a].component==map[b].component&&
                  profiles[link.match].clear()&&!used[m.first]&&!used[m.second],"reused or unverified seam");
            used[m.first]=used[m.second]=1;
            auto &p=pages[map[a].frame];
            Exposed x=coast.boundary.at(m.first),y=coast.boundary.at(m.second);
            check(x.component==a&&y.component==b,"changed endpoints");
            auto same=[](Face f,int u,int v,int w){return f.a==u&&f.b==v&&f.c==w;};
            check((same(link.first,x.v,x.u,y.v)&&same(link.second,x.v,y.v,y.u))||
                  (same(link.first,x.v,x.u,y.u)&&same(link.second,x.u,y.v,y.u)),"unattached seam");
            model.joined.combine(a,b);
            for(auto f:{link.first,link.second}){
                auto t=face_geometry(sheet,f);
                if(physical.collides(t))throw std::runtime_error("joint overlaps retained geometry at match "+std::to_string(link.match));
                if(added.collides(f))throw std::runtime_error("joint overlaps another joint at match "+std::to_string(link.match));
                check(std::min({dot(sheet.n[f.a],t.n),dot(sheet.n[f.b],t.n),dot(sheet.n[f.c],t.n)})>=.91f,
                      "flipped connection");
                plane::Polygon q;
                for(auto v:{f.a,f.b,f.c}){
                    int k=v==x.u||v==x.v?a:b;
                    q.p[q.n++]=moved(v,k);
                }
                auto adjusted=q;
                int corner=0;
                for(int v:{f.a,f.b,f.c}){
                    adjusted.p[corner]=correction.apply(v,q.p[corner]);
                    corner++;
                }
                check(BridgeContext::distortion(t,adjusted)<=.10000001,"joint distortion");
                for(int i:p.pieces)if(trees[i].collides(q.moved(inverse(map[i].local))))
                    throw std::runtime_error("bridge overlays existing UV");
                for(auto &poly:p.seams)if(q.intersects(poly))throw std::runtime_error("bridge UV reused");
                p.seams.push_back(q);added.add(f);
                for(auto e:{edge_key(f.a,f.b),edge_key(f.b,f.c),edge_key(f.a,f.c)})
                    if(++edges[e]>2)throw std::runtime_error("nonmanifold inserted edges");
                extension.insert(extension.end(),{f.a,f.b,f.c});
                component.push_back(a);model.groups[a].mixed+=model.mixed(f);
            }
            ++edges[edge_key(x.u,x.v)];++edges[edge_key(y.u,y.v)];
        }
        for(auto e:edges)check(e.second<=2,"multiply incident boundary");
        vector<SurfaceGroup> groups(map.size());
        for(int i=0;i<int(map.size());i++){
            int u=model.joined.find(i),v=map[i].component;
            check(u==v,"solution differs from edge connectivity");
            auto &g=groups.at(v);auto &part=model.groups[i];
            g.pixels+=part.pixels;g.mixed+=part.mixed;g.credit+=part.credit;
        }
        model.groups=std::move(groups);
        for(size_t i=0;i<map.size();i++)
            check(model.current(int(i)).mixed==u64(map[i].mixed),"wrong mixed-face count");
        auto &mesh=sheet.m;
        if(!extension.empty()){
            auto *next=static_cast<i32*>(std::realloc(mesh.faces,(mesh.nf*3+extension.size())*4));
            if(!next)throw std::bad_alloc();
            mesh.faces=next;std::copy(extension.begin(),extension.end(),next+mesh.nf*3);
            mesh.nf=component.size();
        }
        for(size_t j=0;j<component.size();j++){
            int id=component[j];pages[map[id].frame].faces.push_back(int(j));
            component[j]=map[id].component;
        }
        std::cout<<"verified "<<stitches.size()<<" physical joints, "<<sheet.m.nf<<" unique faces at "
                 <<seconds()<<" s"<<std::endl;
    }
    void pack(){
        double left=0;
        for(auto &p:pages)if(!p.pieces.empty()){
            if(!correction.pages.empty()&&correction.pages.at(&p-pages.data())){
                p.box.x0-=1;p.box.y0-=1;p.box.x1+=1;p.box.y1+=1;
            }
            p.origin={left-std::floor(p.box.x0),-std::floor(p.box.y0)};
            p.w=int(std::ceil(p.box.x1)-std::floor(p.box.x0))+1;
            p.h=int(std::ceil(p.box.y1)-std::floor(p.box.y0))+1;
            check(p.w>0&&p.h>0&&size_t(p.w)*p.h<1500000000,"excessive atlas rectangle");
            left+=p.w+32.;
        }
        for(int j=0;j<int(sheet.m.nv);j++){
            int i=model.vertex[j];int id=map.at(i).frame;
            frame[j]=id;auto q=correction.apply(j,moved(j,i))+pages[id].origin;
            sheet.m.uv64[2ull*j]=q.x;sheet.m.uv64[2ull*j+1]=q.y;
        }
    }
    void raster(Unfolded &p){
        if(p.faces.empty())return;
        UV low{p.origin.x+std::floor(p.box.x0),0};
        vector<uint8_t> occupied(size_t(p.w)*p.h);
        vector<unsigned> retained(p.w),all(p.w);
        for(int j:p.faces){
            auto *f=sheet.m.faces+3ull*j;
            auto a=sheet.coord(f[0])-low,b=sheet.coord(f[1])-low,c=sheet.coord(f[2])-low;
            int count=raster_face(p,a,b,c,occupied,[&](int x,int){
                all[x]++;if(size_t(j)<old)retained[x]++;
            });
            if(size_t(j)<old){measured[component[j]].pixels+=count;p.area+=count;}
            else{measured[component[j]].added+=count;p.added+=count;}
        }
        p.material.count(retained);p.combined.count(all);
    }
    void recount(const fs::path &dir,const vector<Entitlement> &credits,int threads){
        parallel(threads,pages.size(),[&](size_t j){raster(pages[j]);});
        std::ofstream recoveries(dir/"recoveries.csv"),out(dir/"components.csv"),frames(dir/"frames.csv");
        recoveries<<"strip_index,component,credited_pixels\n";
        out<<"component,frame,preserved_pixels,rerasterized_pixels,bridge_pixels,mixed,qualified,credited_pixels\n";
        frames<<"frame,x0,width,height,depth,islands,retained_pixels,bridge_pixels\n";
        u64 credited=0,complete=0,kept=0,inferred=0,small=0,main=0,qualifying=0;
        StripTally material,combined;
        auto qualifies=[&](int k){return model.groups[k].qualifies()&&measured[k].pixels>=250000;};
        for(auto &r:credits)for(int i:r.candidates){
            int k=map.at(i).component;
            if(!qualifies(k))continue;
            recoveries<<r.strip<<','<<k<<','<<r.pixels<<'\n';measured[k].claimed+=r.pixels;
            credited+=r.pixels;break;
        }
        for(int i=0;i<int(pages.size());i++){
            auto &p=pages[i];
            material.add(p.material);combined.add(p.combined);
            if(!p.faces.empty())frames<<i<<','<<u64(p.origin.x+std::floor(p.box.x0))<<','<<p.w<<','<<p.h
                <<','<<p.depth<<','<<p.pieces.size()<<','<<p.area<<','<<p.added<<'\n';
            if(map[i].component!=i)continue;
            auto &g=model.groups[i];auto &m=measured[i];
            complete+=g.pixels;kept+=m.pixels;inferred+=m.added;qualifying+=qualifies(i);
            if(g.pixels>=250000&&m.pixels>=250000)main++;
            else small+=m.pixels;
            out<<i<<','<<map[i].frame<<','<<g.pixels<<','<<m.pixels<<','<<m.added<<','<<g.mixed<<','
               <<qualifies(i)<<','<<m.claimed<<'\n';
        }
        frames.close();recoveries.close();out.close();
        check(frames.good()&&recoveries.good()&&out.good(),"incomplete stitch score");
        std::ofstream stats(dir/"coverage.json");
        stats<<"{\n  \"credited_pixels\": "<<credited<<", \"original_pixels\": "<<complete
             <<", \"retained_pixels\": "<<kept<<",\n  \"bridge_pixels\": "<<inferred
             <<", \"connected_tray\": "<<small<<", \"main_components\": "<<main
             <<", \"qualifying_components\": "<<qualifying;
        check(material.all==kept&&combined.all==kept+inferred,"inconsistent packed strip area");
        stats<<",\n  \"retained_strips\": ";material.dump(stats);
        stats<<",\n  \"render_strips\": ";combined.dump(stats);stats<<"\n}\n";
        stats.close();check(stats.good(),"stitch statistics");
        std::cout<<"recounted "<<kept<<" retained, "<<inferred<<" additions and "<<credited
                 <<" original recovered at "<<seconds()<<" s"<<std::endl;
    }

    void emit(const fs::path &dir){
        auto &m=sheet.m;
        string stem=(dir/"global_surface").string();
        auto name=stem+".vmesh";
        check(gc_write(name.c_str(),m.verts,m.nv,m.faces,m.nf,m.uv64)==0,"write merged atlas");
        save_data(stem+"_chart.i32",sheet.chart);
        save_data(stem+"_support.u8",sheet.support);
        save_data(stem+"_frame.i32",frame);
        save_data(stem+"_nrm.f32",sheet.n);
        save_data(stem+"_component.i32",component);
        // Existing vertices keep their original provenance. A face can
        // interpolate a gap even if all its endpoints are measured.
        vector<uint8_t> attr(m.nv);
        for(size_t i=0;i<m.nv;i++)attr[i]=sheet.support[i]?2:1;
        save_data(stem+"_attr.u8",attr);
        uint64_t nv=0,nf=0;
        check(!gc_dimensions(name.c_str(),&nv,&nf)&&nv==m.nv&&nf==m.nf&&fs::file_size(name)==64+nv*28+nf*12,
              "merged header differs");
        std::ifstream file(name,std::ios::binary);file.seekg(64);
        vector<char> chunk(8*1024*1024);
        auto verify=[&](const void *p,size_t bytes){
            for(size_t i=0;i<bytes;i+=chunk.size()){
                size_t n=std::min(chunk.size(),bytes-i);
                read(file,chunk.data(),n);
                if(std::memcmp(chunk.data(),static_cast<const char*>(p)+i,n))throw std::runtime_error("atlas readback mismatch");
            }
        };
        verify(m.verts,12*nv);verify(m.uv64,16*nv);verify(m.faces,12*nf);
        check(file.peek()==EOF,"trailing geometry");
        std::ofstream summary(dir/"summary.json");
        summary<<"{\n  \"schema\": \"global-closeup-stitch-v1\", \"vertices\": "<<nv<<", \"faces\": "<<nf
               <<",\n  \"original_faces\": "<<old<<", \"bridge_faces\": "<<nf-old
               <<", \"bridge_faces_begin\": "<<old<<",\n  \"mesh_readback\": true, \"remaining_conflicts\": 0,"
                 " \"original_vertex_order_unchanged\": "<<(sheet.excluded.empty()&&!sheet.split_count?"true":"false")
               <<", \"cut_faces\": "<<sheet.excluded.size()<<",\n  \"definition\": \"Retained faces occur once in "
                 "source order. Each new triangle is checked against all retained and previously admitted triangles "
                 "using projected overlap, 0.9 absolute normal cosine and one-voxel separation.\"\n}\n";
        summary.close();check(summary.good(),"merge summary");
    }
};
inline void verify_stitch(const fs::path &base,const fs::path &dir,const fs::path &trial,int threads){
    check(threads>0&&threads<=64&&!fs::exists(trial/"result"),"verification output");
    auto pending=trial/"pending";
    for(int attempt=1;fs::exists(pending);attempt++)pending=trial/("pending_"+std::to_string(attempt));
    check(fs::create_directory(pending),"verification staging");
    Coast coast;coast.read_files(dir);
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,coast);
    auto profiles=load<Profile>(dir/"profiles.bin");
    auto joints=load<Applied>(trial/"joints.bin");
    auto mapping=load<StitchMap>(trial/"map.bin");
    OutputMesh sheet;sheet.load_files(base,dir);
    auto credits=entitlements(dir);
    PhysicalPieceSet model(sheet,coast,credits);
    VerifiedStitch check_mesh(sheet,coast,model,mapping);
    check_mesh.correction.prepare(dir,sheet,coast,mapping);
    check_mesh.validate(joints,matches,profiles,threads);
    check_mesh.pack();
    check_mesh.correction.audit(sheet,check_mesh.pages,coast,pending,threads);
    check_mesh.recount(pending,credits,threads);
    check_mesh.emit(pending);
    publish_directory(pending,trial/"result");
    std::cout<<"published verified mesh at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
