#pragma once
#include "chart_joint.hpp"
#include "balance.hpp"

namespace gc::chart_joint {
struct Selected {
    int chart,part;
    Pose transform;
};
static_assert(sizeof(Selected)==40);

// Evaluate the *original* face area, before any observation filtering.
// tr and det are the two invariants of the squared flattening stretch.
inline std::pair<double,bool> original_metric(const vector<V> &x,const vector<UV> &uv,Face f){
    auto u=uv[f.b]-uv[f.a],v=uv[f.c]-uv[f.a];
    V p=x[f.b]-x[f.a],q=x[f.c]-x[f.a];
    auto product=[](V a,V b){return double(a.x)*b.x+double(a.y)*b.y+double(a.z)*b.z;};
    double a=product(p,p),b=product(q,q),c=product(p,q),d=a*b-c*c;
    if(!(d>0))return {0,false};
    double tr=(b*norm2(u)+a*norm2(v)-2*c*dot(u,v))/d;
    double delta=det(u,v);
    double hi=.5*(tr+std::sqrt(std::max(0.,tr*tr-4*delta*delta/d)));
    return {.5*std::sqrt(d),hi<=1.21&&tr-hi>=.81};
}

// Legacy pools can include out-of-band charts. Leave these with their
// original owner and remove their constraints before estimating any poses.
inline void screen(const fs::path &pool,const fs::path &dir){
    auto regions=load<int>(dir/"regions.i32"),ids=load<int>(dir/"proposed.i32");
    Mesh mesh;mesh.open(pool,regions.size());
    std::ofstream audit(dir/"rejected.csv");
    audit<<"chart,faces,area,within10,ratio\n"<<std::setprecision(17);
    vector<V> p;vector<UV> q;vector<Face> faces;
    int previous=-1;
    for(int k:ids){
        check(k>previous&&regions.at(k)>=0,"invalid proposed chart");
        previous=k;
        mesh.geometry(k,p,q,&faces);
        double area=0,band=0;
        for(auto f:faces){
            auto m=original_metric(p,q,f);
            area+=m.first;
            if(m.second)band+=m.first;
        }
        check(std::isfinite(area),"invalid source area");
        if(area<=0||band<.90*area)
            audit<<k<<','<<faces.size()<<','<<area<<','<<band<<','<<(area>0?band/area:0.)<<'\n';
    }
    audit.close();check(audit.good(),"incomplete stretch screening");
}

// Restore observations from the original registered grow and fill pools
// using exactly the same placement as the measured part. An unrelated
// extent of a split registration must not expand the joint bounding box.
inline void context(const fs::path &dir,const vector<Selected> &table,const Mesh &mesh,
                    const vector<SourcePart> &members,UV lower,Patch &patch,CloseupObs &obs){
    Evidence bank;
    bank.start.resize(mesh.index.size()+1);
    vector<int> which(mesh.index.size(),-1);
    Section section;
    for(int i=0;i<int(table.size());++i){
        int chart=table[i].chart;
        which[chart]=i;
        Part b;static_cast<SourcePart&>(b)=members[i];b.charts.push_back(chart);
        section.parts.push_back(std::move(b));
    }
    auto idx=load<Slice>(dir/"support.idx");
    std::ifstream input(dir/"support.bin",std::ios::binary);
    size_t at=0;
    vector<ExtraSample> buf;
    for(auto ref:idx){
        int id=ref.tag&support_mask,kind=ref.tag>>support_shift;
        check((kind==1||kind==2)&&ref.first==at&&ref.count>0&&unsigned(id)<which.size(),"bad registered context");
        at+=ref.count;
        int j=which[id];if(j<0)continue;
        auto &rec=mesh.index[id];auto &m=members[j];
        input.seekg(ref.first*sizeof(ExtraSample));buf.resize(ref.count);read(input,buf.data(),buf.size());
        size_t begin=bank.points.size();
        for(auto &s:buf){
            UV src{s.x+.5,s.y+.5};
            if(src.x<rec.lo.x-8||src.x>rec.hi.x+8||src.y<rec.lo.y-8||src.y>rec.hi.y+8)continue;
            UV pt=m.local.apply(src-UV{m.original.x0,m.original.y0})-lower;
            if(pt.x<0||pt.y<0||pt.x>patch.w||pt.y>patch.h)continue;
            bank.points.push_back(s);
        }
        if(bank.points.size()>begin){
            bank.ranges.push_back({begin,u32(bank.points.size()-begin),ref.tag});
            ++bank.start[id+1];
        }
    }
    check(fs::file_size(dir/"support.bin")==at*sizeof(ExtraSample),"wrong support sample count");
    std::partial_sum(bank.start.begin(),bank.start.end(),bank.start.begin());
    std::stable_sort(bank.ranges.begin(),bank.ranges.end(),[](auto a,auto b){
        return (a.tag&support_mask)<(b.tag&support_mask);
    });
    bank.append(section,lower,patch,obs);
}

// Fit a new Global section with disjoint source chart ownership. Each
// flattened chart has its own rigid placement in a common frame. This
// avoids imposing one rigid step on many thousands of voxels of papyrus.
inline void refit(const fs::path &pool,const fs::path &dir,int level,int step,const fs::path &extra){
    check(level>=1&&level<=6&&step>=1&&step<=4&&!fs::exists(dir/"active"),"joint fit depth, pitch or destination");
    auto regions=load<int>(dir/"regions.i32");
    auto table=load<Selected>(dir/"selected.bin");
    check(table.size()>=2&&table.size()<=regions.size(),"empty joint fit");
    Mesh mesh;mesh.open(pool,regions.size());
    auto names=regions;std::sort(names.begin(),names.end());
    names.erase(std::unique(names.begin(),names.end()),names.end());
    if(!names.empty()&&names.front()==-1)names.erase(names.begin());
    vector<UV> origin(names.size(),{1.e20,1.e20});
    for(size_t i=0;i<regions.size();++i)if(regions[i]>=0){
        auto &r=mesh.index[i];
        check(r.v1!=0,"unindexed source chart");
        int j=int(std::lower_bound(names.begin(),names.end(),regions[i])-names.begin());
        auto &lo=origin[j];regions[i]=j;
        lo={std::min(lo.x,std::floor(r.lo.x)),std::min(lo.y,std::floor(r.lo.y))};
    }
    Box box;vector<int> labels(regions.size(),-1);
    std::set<int> parts;
    for(auto &e:table){
        auto &r=mesh.index.at(e.chart);auto t=e.transform;
        check(labels[e.chart]==-1&&regions[e.chart]>=0&&e.part>=0&&parts.insert(e.part).second&&
              std::abs(t.c*t.c+t.s*t.s-1.)<1.e-8&&std::isfinite(t.tx+t.ty),"invalid joint placement");
        labels[e.chart]=e.part;
        for(auto x:{r.lo.x,r.hi.x})for(auto y:{r.lo.y,r.hi.y})
            box.add(t.apply(UV{x,y}-centre(r)));
    }
    UV lower{step*std::floor(box.lo.x/step),step*std::floor(box.lo.y/step)};
    check((box.hi.x-lower.x+64)*(box.hi.y-lower.y+64)/(step*step)<=20000000,
          "section exceeds Global fit budget");
    Patch patch{};patch.id=table.front().part;patch.charts=u32(table.size());
    patch.w=u32(std::ceil(box.hi.x-lower.x));patch.h=u32(std::ceil(box.hi.y-lower.y));
    patch.x0=lower.x;patch.y0=lower.y;
    vector<SourcePart> group;
    std::ofstream audit(dir/"chart_stretch.csv");
    audit<<"chart,faces,area,within10,ratio,gated\n"<<std::setprecision(16);
    Surface surface;CloseupObsGate gate{};CloseupObsGate_default(&gate);
    vector<V> p;vector<UV> q;vector<Face> faces;vector<int> ids;
    for(auto &e:table){
        mesh.geometry(e.chart,p,q,&faces);
        auto &r=mesh.index[e.chart];
        SourcePart part;part.depth=level;part.source=regions[e.chart];part.local=e.transform;
        auto &b=part.original;
        b.id=e.part;b.faces=u32(faces.size());b.charts=1;
        const auto lo=origin[part.source];b.x0=lo.x;b.y0=lo.y;
        auto t=e.transform.apply(lo-centre(r));
        part.local.tx=t.x;part.local.ty=t.y;
        double band=0;
        for(auto f:faces){
            auto m=original_metric(p,q,f);b.area+=m.first;
            if(m.second)band+=m.first;
        }
        check(b.area>0&&band>=.90*b.area,"source stretch failure on chart "+std::to_string(e.chart));
        for(auto &uv:q)uv=e.transform.apply(uv)-lower;
        ids.assign(faces.size(),e.chart);
        size_t used=0,gated=0;
        check(!CloseupObs_add_faces(&surface.obs,reinterpret_cast<float*>(p.data()),
                  reinterpret_cast<double*>(q.data()),reinterpret_cast<int*>(faces.data()),faces.size(),
                  nullptr,ids.data(),&gate,&used,&gated),"joint observations");
        b.gated=u32(gated);
        patch.gated+=b.gated;patch.faces+=b.faces;patch.area+=b.area;
        audit<<e.chart<<','<<b.faces<<','<<b.area<<','<<band<<','<<band/b.area<<','<<gated<<'\n';
        group.push_back(part);
    }
    audit.close();check(audit.good(),"joint metric ledger");
    std::cout<<"joint fit "<<table.size()<<" charts, "<<surface.obs.n<<" original samples, "
             <<patch.w<<" x "<<patch.h<<" at "<<seconds()<<" s"<<std::endl;
    if(extra!="-"){
        auto n=surface.obs.n;
        context(extra,table,mesh,group,lower,patch,surface.obs);
        std::cout<<"registered context "<<surface.obs.n-n<<" additional samples at "<<seconds()<<" s"<<std::endl;
    }
    Result result=finish(surface,patch,step,8,true);
    CloseupObs_free(&surface.obs);surface.obs={};
    CloseupGrid_free(&surface.grid);surface.grid={};
    // Seams occupy little of the total sheet area. A passing section can
    // still lose an entire connection at one out-of-band cell. Condition
    // only near defects and protect every originally passing triangle.
    auto score=balance_metric(result,true,true);
    std::cout<<"metric "<<score.before<<" -> "<<score.after<<" original share "<<score.original_band
             <<" max displacement "<<score.largest_adjustment<<" at "<<seconds()<<" s"<<std::endl;
    check(score.after>=.90&&score.original_band>=.90,"joint fit outside stretch band");
    auto staging=dir/"joint.partial";
    check(fs::create_directory(staging),"joint fit staging exists");
    auto &grid=result.patch;
    for(auto &p0:result.points)if(p0.data()){
        check(unsigned(p0.chart)<labels.size()&&labels[p0.chart]>=0,"unowned joint observation");
    }
    vector<u32> counts(labels.size());
    for(auto &p0:result.points)if(p0.data())++counts[p0.chart];
    std::ofstream poses(staging/"placements.csv");
    poses<<"region,section,members,origin_u,origin_v,cos,sin,tx,ty,source_region,depth\n"<<std::setprecision(17);
    for(size_t i=0;i<group.size();++i){
        auto &g=group[i];auto &b=g.original;auto &t=g.local;
        b.data=counts[table[i].chart];
        t.tx-=grid.x0;t.ty-=grid.y0;
        poses<<b.id<<','<<grid.id<<','<<group.size()<<','<<b.x0<<','<<b.y0<<','
             <<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<','<<names[g.source]<<','<<level<<'\n';
    }
    std::ofstream out(staging/"sections.bin",std::ios::binary),parts_out(staging/"parts.i32",std::ios::binary);
    u32 n=u32(table.size());
    FileHeader h{{'G','C','S','E','C','T','2',0},1,n,n,grid.faces};
    write(out,&h,1);write(out,&grid,1);write(out,result.points.data(),result.points.size());
    write(out,&n,1);write(out,group.data(),group.size());
    write(parts_out,labels.data(),labels.size());
    out.close();poses.close();parts_out.close();
    check(out.good()&&poses.good()&&parts_out.good(),"incomplete joint snapshot");
    publish_directory(staging,dir/"active");
}
} // namespace gc::chart_joint
