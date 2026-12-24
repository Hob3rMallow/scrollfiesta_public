#pragma once
#include "ownership.hpp"
#include "snapshot.hpp"

namespace gc {
struct Member {
    Patch original{};
    int parent=-1,other=-1;
    size_t kept=0,vertices=0;
    u64 mixed=0;
    double area=0;
};
inline vector<Member> apply_refits(const fs::path &dir,vector<Result> &all){
    vector<Member> members(all.size());
    Assembly state(all);
    for(auto name:{"refits.bin","growth.bin"}){
        std::ifstream input(dir/name,std::ios::binary);
        check(input.good(),"missing refits or growth pass");
        while(input.peek()!=EOF){
            int pair[2];read(input,pair,2);
            state.attach(all,pair[0],pair[1],{},load_result(input));
        }
        check(input.eof(),"read refits");
    }
    for(int i=0;i<int(all.size());i++){
        auto &m=members[i];m.original=state.original[i];m.parent=state.parent[i];
        auto &group=state.children[m.parent];
        if(group.size()>1)m.other=i==m.parent?group[1]:m.parent;
    }
    return members;
}
inline vector<Member> load_model(const fs::path &dir,vector<Result> &all){
    if(!fs::exists(dir/"active")){
        all=proposals(dir);
        return apply_refits(dir,all);
    }
    Frozen saved;saved.open(dir);
    vector<Member> members;
    for(size_t k=0;k<saved.groups.size();k++){
        auto &group=saved.groups[k];
        int root=int(all.size());
        for(size_t j=0;j<group.size();j++){
            Member m;
            m.original=group[j].original;m.parent=root;
            if(group.size()>1)m.other=j?root:root+1;
            members.push_back(m);
            if(j==0)all.push_back(std::move(saved.grids[k]));
            else {
                Result empty;empty.patch=m.original;empty.patch.data=empty.patch.fill=0;
                all.push_back(std::move(empty));
            }
        }
    }
    return members;
}
inline void emit(const fs::path &root,const fs::path &dest,vector<Result> &all,
                 vector<Piece> &parts,vector<Member> &members,const Audit &audit){
    auto region=load<i32>(effective_regions(root));
    size_t max_id=0;
    for(auto &p:members)max_id=std::max(max_id,size_t(p.original.id));
    vector<int> by_id(max_id+1,-1);
    for(int i=0;i<int(members.size());++i)by_id[members[i].original.id]=i;
    vector<int> source(region.size(),-1);
    for(size_t k=0;k<region.size();k++)if(region[k]>=0)source[k]=by_id.at(region[k]);
    auto member=[&](int chart){return source.at(chart);};
    u64 nvmax=0,not_fit=0,invalid=0;
    double raw_area=0,missing_area=0;
    for(size_t i=0;i<all.size();i++){
        auto &p=members[i].original;
        nvmax+=all[i].patch.data;raw_area+=p.area;
        if(!p.data){not_fit++;missing_area+=p.area;}
        invalid+=parts[i].bad;
    }
    check(nvmax<INT32_MAX && audit.total>audit.removed,"invalid size or no material");
    vector<float> xyz;vector<double> uv;vector<int> faces;
    xyz.reserve(nvmax*3);uv.reserve(nvmax*2);faces.reserve((audit.total-audit.removed)*3);
    std::ofstream labels(dest/"global_surface_chart.i32",std::ios::binary);
    std::ofstream states(dest/"global_surface_attr.u8",std::ios::binary);
    std::ofstream provenance(dest/"global_surface_support.u8",std::ios::binary);
    u64 support_totals[4]={};
    std::ofstream normals(dest/"global_surface_nrm.f32",std::ios::binary);
    std::ofstream sections(dest/"sections.csv");
    sections<<"region,partner,v_begin,v_end,f_begin,f_end,offset_u,grid_step,origin_u,origin_v,"
              "seam_faces,passed_faces,trimmed_faces,trimmed_area_vox2,area_vox2,metric_rejected\n";
    sections<<std::setprecision(16);
    double offset=0,area=0;
    u64 seams=0,recovered=0,lost_seam=0;
    vector<u64> contacts(members.size());
    for(int i=0;i<int(all.size());i++){
        auto &r=all[i];auto &m=members[i];auto &p=parts[i];
        if(m.parent!=i)continue;
        int partner=m.other;
        auto f0=faces.size()/3,v0=xyz.size()/3;
        vector<int> remap(r.points.size(),-1),ids;
        vector<V> nrm;
        vector<uint8_t> state,support;
        double width=0;
        for(size_t k=0;k<p.faces.size();++k)if(!p.blocked[k]){
            auto f=p.faces[k];remap[f.a]=remap[f.b]=remap[f.c]=0;
        }
        for(size_t j=0;j<remap.size();j++)if(remap[j]>=0){
            auto &n=r.points[j];auto q=r.patch.uv(n);
            int sub=member(n.chart);
            if(sub<0||members[sub].parent!=i)throw std::runtime_error("source belongs to another owner");
            members[sub].vertices++;
            remap[j]=int(xyz.size()/3);
            xyz.insert(xyz.end(),{n.p.z,n.p.y,n.p.x});uv.insert(uv.end(),{offset+q.x,q.y});
            width=std::max(width,q.x);
            ids.push_back(n.chart);nrm.push_back(n.n);
            check(n.support()<=3,"unknown support class");
            support_totals[n.support()]++;
            support.push_back(uint8_t(n.support()));
            state.push_back(uint8_t(n.support()?CLOSEUP_NODE_FILL:CLOSEUP_NODE_DATA));
        }
        write(provenance,support.data(),support.size());
        write(labels,ids.data(),ids.size());write(normals,nrm.data(),nrm.size());write(states,state.data(),state.size());
        for(size_t k=0;k<p.faces.size();++k)if(!p.blocked[k]){
            auto f=p.faces[k];
            faces.insert(faces.end(),{remap[f.a],remap[f.b],remap[f.c]});
            int a=member(r.points[f.a].chart),b=member(r.points[f.b].chart),c=member(r.points[f.c].chart);
            if(a!=b||a!=c){
                m.mixed++;contacts[a]++;
                if(b!=a)contacts[b]++;
                if(c!=a && c!=b)contacts[c]++;
            }
            double tri=metric(r,f).area;
            members[a].area+=tri/3;members[b].area+=tri/3;members[c].area+=tri/3;
            area+=tri;
        }
        if(partner>=0) {
            if(m.mixed)seams++;
            else lost_seam++;
        }
        m.kept=faces.size()/3-f0;
        sections<<r.patch.id<<','<<(partner<0?-1:members[partner].original.id)<<','<<v0<<','<<xyz.size()/3
                <<','<<f0<<','<<faces.size()/3<<','<<offset<<','<<r.patch.step<<','<<r.patch.x0<<','<<r.patch.y0
                <<','<<m.mixed<<','<<p.faces.size()<<','<<p.faces.size()-m.kept<<','<<p.removed
                <<','<<p.eligible-p.removed<<','<<p.bad<<'\n';
        if(m.kept)offset+=width+32;
    }
    labels.close();normals.close();states.close();sections.close();provenance.close();
    check(labels.good()&&normals.good()&&states.good()&&sections.good()&&provenance.good(),"incomplete surface attributes");
    check(std::abs(area-audit.after)<1.e-6*std::max(1.,area) &&
          faces.size()/3==audit.total-audit.removed,"material accounting mismatch");
    size_t nv=xyz.size()/3,nf=faces.size()/3;
    std::ofstream owners(dest/"owners.csv");
    owners<<"region,section,partner,source_charts,source_faces,source_area_vox2,strip_tray,fit_nodes,"
            "vertices,attributed_area_vox2,seam_faces,status\n";
    owners<<std::setprecision(14);
    size_t represented=0;
    for(auto &m:members){
        auto &q=members[m.parent];auto &p=m.original;
        auto touching=contacts[&m-members.data()];
        if(touching && !p.data)recovered++;
        string status=m.vertices?(touching?"joined":m.other<0?"single":"shared_frame"):
            !p.data?"no_fit":!parts[m.parent].faces.size()?"no_valid_faces":"not_retained";
        represented+=m.vertices>0;
        owners<<p.id<<','<<q.original.id<<','<<(m.other<0?-1:members[m.other].original.id)
              <<','<<p.charts<<','<<p.faces<<','<<p.area<<','<<p.tray<<','<<p.data<<','
              <<m.vertices<<','<<m.area<<','<<touching<<','<<status<<'\n';
    }
    owners.close();check(owners.good(),"incomplete ownership table");
    vector<Result>().swap(all);
    vector<Piece>().swap(parts);
    std::cout<<"writing "<<nv<<" vertices "<<nf<<" faces at "<<seconds()<<" s"<<std::endl;
    auto target=(dest/"global_surface.vmesh").string();
    check(!gc_write(target.c_str(),xyz.data(),nv,faces.data(),nf,uv.data()),"write mesh");
    // Verify the actual bytes of the mesh against the exact connectivity audited above.
    uint64_t v_check=0,f_check=0;
    check(!gc_dimensions(target.c_str(),&v_check,&f_check)&&v_check==nv&&f_check==nf,"readback dimensions");
    std::ifstream check_mesh(target,std::ios::binary);
    check_mesh.seekg(64);
    vector<char> block(8*1024*1024);
    auto verify=[&](const void *input,size_t n){
        for(size_t i=0;i<n;i+=block.size()){
            auto span=std::min(block.size(),n-i);
            read(check_mesh,block.data(),span);
            if(std::memcmp(block.data(),static_cast<const char*>(input)+i,span))return false;
        }
        return true;
    };
    bool verified=verify(xyz.data(),12*nv)&&verify(uv.data(),16*nv)&&
                  verify(faces.data(),12*nf)&&check_mesh.peek()==EOF;
    check(verified && fs::file_size(dest/"global_surface_chart.i32")==nv*4 &&
          fs::file_size(dest/"global_surface_attr.u8")==nv && fs::file_size(dest/"global_surface_nrm.f32")==12*nv &&
          fs::file_size(dest/"global_surface_support.u8")==nv &&
          support_totals[0]+support_totals[1]+support_totals[2]+support_totals[3]==nv,
          "published mesh failed verification");
    std::ofstream summary(dest/"summary.json");
    summary<<std::setprecision(15)<<"{\n  \"schema\": \"global-closeup-v1\",\n"
           <<"  \"regions\": "<<members.size()<<", \"regions_represented\": "<<represented
           <<", \"no_standalone_fit\": "<<not_fit<<", \"rescued\": "<<recovered<<",\n"
           <<"  \"input_area_vox2\": "<<raw_area<<", \"unsupported_input_area_vox2\": "<<missing_area<<",\n"
           <<"  \"seams\": "<<seams<<", \"seams_lost_on_trim\": "<<lost_seam<<",\n"
           <<"  \"candidate_faces\": "<<audit.total<<", \"metric_or_component_rejects\": "<<invalid<<",\n"
           <<"  \"conflict_pairs\": "<<audit.conflicts<<", \"within_region_pairs\": "<<audit.internal
           <<", \"trimmed_faces\": "<<audit.removed<<", \"remaining_conflicts\": "<<audit.remaining<<",\n"
           <<"  \"vertices_by_support\": ["<<support_totals[0]<<", "<<support_totals[1]<<", "<<support_totals[2]<<", "<<support_totals[3]<<"],\n"
           <<"  \"trimmed_by_support\": ["<<audit.tier_removed[0]<<", "<<audit.tier_removed[1]<<", "<<audit.tier_removed[2]<<", "<<audit.tier_removed[3]<<"],\n"
           <<"  \"support_classes\": [\"repaired\", \"prior_grow\", \"prior_fill\", \"scan_extension\"],\n"
           <<"  \"area_before_ownership_vox2\": "<<audit.before<<", \"output_area_vox2\": "<<area
           <<", \"vertices\": "<<nv<<", \"faces\": "<<nf<<", \"mesh_readback\": true,\n"
           <<"  \"definition\": \"Nonincident faces, absolute normal cosine >= 0.9, projected overlap > 1e-5 vox2, separation <= 1 voxel on that overlap. Area of removed whole triangles is not an overlap-area estimate.\"\n}\n";
    summary.close();check(summary.good(),"summary output");
}
inline void publish(const fs::path &dir,int threads){
    fs::path pending=dir/"pending",final_dir=dir/"result";
    check(threads>0 && threads<=64 && !fs::exists(final_dir),"bad threads or existing result");
    check(fs::create_directory(pending),"pending result already exists");
    vector<Result> all;
    auto members=load_model(dir,all);
    std::cout<<"read "<<all.size()<<" regions at "<<seconds()<<" s"<<std::endl;
    vector<Piece> parts(all.size());
    parallel(threads,all.size(),[&](size_t i){parts[i].build(all[i]);});
    std::cout<<"built face tiles at "<<seconds()<<" s"<<std::endl;
    auto audit=assign(all,parts,threads,pending);
    std::cout<<"conflicts "<<audit.conflicts<<" removed "<<audit.removed<<" at "<<seconds()<<" s"<<std::endl;
    for(auto &p:parts){
        vector<Tile>().swap(p.tiles);vector<Bounds>().swap(p.boxes);vector<Conflict>().swap(p.conflicts);
    }
    emit(dir,pending,all,parts,members,audit);
    publish_directory(pending,final_dir);
    std::cout<<"published at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
