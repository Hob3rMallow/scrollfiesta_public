#include "common.hpp"
#include "context.hpp"
#include <memory>

namespace gc {
struct Input {
    GCInput mesh{};
    vector<i32> chart, region;
    struct Group { Patch patch; vector<int> charts; size_t offset=0; };
    vector<Group> groups;
    vector<u32> order;
    ~Input(){gc_release(&mesh);}
    void open(const fs::path &layout, const fs::path &work){
        // The driver maps each original chart to exactly one protected region.
        region=load<i32>(work/"regions.i32");
        chart=load<i32>(layout/"stage6_repaired_chart.i32");
        auto path=(layout/"stage6_repaired.vmesh").string();
        check(gc_load(path.c_str(),&mesh)==0,"failed to read "+path);
        check(mesh.uv64 && mesh.nv==chart.size() && mesh.nf<=INT32_MAX && mesh.nv<=INT32_MAX,
              "expected a precise VESMESH1 layout with one chart ID per vertex");
        std::cout<<"input "<<mesh.nv<<" vertices, "<<mesh.nf<<" faces at "<<seconds()<<" s"<<std::endl;
        vector<int> ids=region;
        std::sort(ids.begin(),ids.end());
        ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
        if(!ids.empty() && ids[0]==-1)ids.erase(ids.begin());
        check(!ids.empty() && ids.front()>=0,"invalid region index");
        groups.resize(ids.size());
        for(size_t i=0;i<ids.size();++i)groups[i].patch.id=ids[i];
        for(size_t id=0;id<region.size();++id){
            int &r=region[id];
            if(r<0)continue;
            r=int(std::lower_bound(ids.begin(),ids.end(),r)-ids.begin());
            groups[r].charts.push_back(int(id));
        }
        vector<double> xmin(ids.size(),1e100),xmax(ids.size(),-1e100),ymin(ids.size(),1e100),ymax(ids.size(),-1e100);
        vector<uint8_t> seen(region.size());
        for(size_t v=0;v<mesh.nv;v++){
            int id=chart[v];
            if(unsigned(id)>=region.size()||region[id]<0)throw std::runtime_error("vertex outside frozen chart index");
            seen[id]=1;
            int r=region[id];
            double x=mesh.uv64[2*v],y=mesh.uv64[2*v+1];
            if(!std::isfinite(x+y))throw std::runtime_error("nonfinite UV");
            xmin[r]=std::min(xmin[r],x);xmax[r]=std::max(xmax[r],x);
            ymin[r]=std::min(ymin[r],y);ymax[r]=std::max(ymax[r],y);
        }
        // Tray membership is the strip planner's physical x interval, not a cutoff on our fitted samples.
        struct Span { int32_t x0,x1,tray; };
        auto spans=load<Span>(work/"strips.i32");
        int last=-1;
        for(auto t:spans){check(t.x0>=last && t.x0<t.x1 && unsigned(t.tray)<2,"bad strip intervals");last=t.x1;}
        for(size_t i=0;i<groups.size();++i){
            auto &g=groups[i];auto &p=g.patch;
            for(int id:g.charts)check(seen[id]!=0,"missing chart "+std::to_string(id));
            p.charts=u32(g.charts.size());p.x0=std::floor(xmin[i]);p.y0=std::floor(ymin[i]);
            double center=(xmin[i]+xmax[i])*.5;
            auto it=std::lower_bound(spans.begin(),spans.end(),center,[](Span a,double v){return a.x1<=v;});
            p.tray=(it!=spans.end()&&it->x0<=center)?u32(it->tray):2;
            check(xmax[i]-xmin[i]<60000 && ymax[i]-ymin[i]<60000,"invalid region bounds");
            p.w=u32(std::ceil(xmax[i]-p.x0));p.h=u32(std::ceil(ymax[i]-p.y0));
        }
        // CloseupObs stores floats. Remove each large atlas offset in double before rasterizing.
        for(size_t v=0;v<mesh.nv;v++){
            auto &p=groups[region[chart[v]]].patch;
            mesh.uv64[2*v]-=p.x0;mesh.uv64[2*v+1]-=p.y0;
        }
        for(size_t f=0;f<mesh.nf;f++){
            const auto *v=mesh.faces+3*f;int id=chart[v[0]];
            if(chart[v[1]]!=id||chart[v[2]]!=id)throw std::runtime_error("cross-chart source face");
            ++groups[region[id]].patch.faces;
        }
        vector<size_t> cursor;
        size_t count=0;
        for(auto &g:groups){cursor.push_back(count);g.offset=count;count+=g.patch.faces;}
        order.resize(count);
        for(u32 f=0;f<mesh.nf;f++)order[cursor[region[chart[mesh.faces[3ull*f]]]]++]=f;
        std::cout<<"grouped "<<groups.size()<<" regions at "<<seconds()<<" s"<<std::endl;
    }
};
struct Surface {
    CloseupObs obs{};
    CloseupGrid grid{};
    ~Surface(){CloseupObs_free(&obs);CloseupGrid_free(&grid);}
};
Result finish(Surface &surf,Patch patch,int step,int halo,bool exact_step=false);
Result fit(const Input &in,const Input::Group &group,int step,int halo){
    Result result;
    Patch &p=result.patch;p=group.patch;
    const auto &m=in.mesh;
    vector<i32> faces(size_t(p.faces)*3),labels(p.faces);
    for(size_t j=0;j<p.faces;j++){
        auto *f=m.faces+size_t(in.order[group.offset+j])*3;
        std::copy_n(f,3,faces.data()+3*j);labels[j]=in.chart[f[0]];
        V a,b,c;
        std::memcpy(&a,m.verts+size_t(f[0])*3,12);
        std::memcpy(&b,m.verts+size_t(f[1])*3,12);
        std::memcpy(&c,m.verts+size_t(f[2])*3,12);
        p.area+=.5*len(cross(b-a,c-a));
    }
    check(std::isfinite(p.area),"nonfinite source area");
    Surface surf;auto &obs=surf.obs;
    CloseupObsGate gate{};CloseupObsGate_default(&gate);
    size_t gated=0,used=0;
    if(p.faces)check(!CloseupObs_add_faces(&obs,m.verts,m.uv64,faces.data(),p.faces,nullptr,labels.data(),&gate,&used,&gated),
                     "could not rasterize region");
    p.gated=u32(gated);
    return finish(surf,p,step,halo);
}
Result finish(Surface &surf,Patch patch,int step,int halo,bool exact_step){
    Result result;result.patch=patch;Patch &p=result.patch;
    auto &obs=surf.obs;auto &grid=surf.grid;p.obs=obs.n;
    // A finer sample pitch on small pieces gives the short, narrow scraps a chance to fit.
    p.step=exact_step?u32(step):(p.obs<1024?1u:(p.obs<12000?std::min(2,step):step));
    if(!obs.n){p.w=p.h=0;return result;}
    double border=halo+p.step;
    check((p.w+2*border)*(p.h+2*border)/(p.step*p.step)<90000000,"region too large for one worker");
    check(!CloseupGrid_alloc(&grid,-border,p.w+border,-border,p.h+border,p.step),"grid allocation");
    check(grid.ni<=65535 && grid.nj<=65535,"grid overflow");
    p.w=u32(grid.ni);p.h=u32(grid.nj);p.x0+=grid.u0;p.y0+=grid.v0;
    CloseupFitOpts opt{};CloseupFitOpts_default(&opt);
    opt.fill_px=halo; // extrapolation supplies contact evidence only
    CloseupFitStats st{};
    check(!CloseupSurface_fit(&grid,&obs,&opt,&st),"quadric fit failed in "+std::to_string(p.id));
    result.points.reserve(st.data_nodes+st.fill_nodes);
    for(size_t i=0;i<grid.ni*grid.nj;i++){
        if(!grid.state[i])continue;
        Node n{};n.u=uint16_t(i%grid.ni);n.v=uint16_t(i/grid.ni);
        std::memcpy(&n.p,grid.pos+3*i,12);std::memcpy(&n.n,grid.nrm+3*i,12);
        if(!std::isfinite(norm2(n.p)) || !(norm2(n.n)>.9f) || grid.component[i]<0)continue;
        n.chart=grid.chart[i];n.comp=grid.component[i];
        if(n.chart>=0){
            if(n.comp>support_mask || (n.chart>>support_shift)>2)
                throw std::runtime_error("invalid component or provenance");
            n.comp|=n.chart&~support_mask;
            n.chart&=support_mask;
        }
        if(n.data())p.data++;else p.fill++;
        result.points.push_back(n);
    }
    return result;
}

void run_fit(const fs::path &layout,const fs::path &work,int step,int halo,int threads){
    check(step>=1&&step<=4 && halo>=step&&halo<=24 && threads>=1&&threads<=64,"fit parameters");
    Input in;in.open(layout,work);
    fs::path file=work/"proposals.bin";
    check(!fs::exists(file),"use a new output directory");
    std::ofstream out(work/"proposals.partial",std::ios::binary);
    FileHeader header{{'G','C','F','I','T','0','1',0},u32(in.groups.size()),u32(halo),0,in.mesh.nf};
    for(auto &g:in.groups)header.charts+=g.patch.charts;
    write(out,&header,1);
    u64 obs=0,nodes=0,fill=0,empty=0;
    // Bounded batches, ordered by region, independent of worker completion order.
    for(size_t lo=0;lo<in.groups.size();){
        size_t hi=lo,faces=0;
        // A narrow, winding sheet can have a large grid even with few
        // observed faces. Run these frames alone without changing pitch.
        while(hi<in.groups.size() && hi<lo+2048 && faces<6000000){
            auto &p=in.groups[hi].patch;
            u64 border=2ull*(halo+step);
            bool wide=(p.w+border)*(p.h+border)>=60000000ull*step*step;
            if(wide&&hi>lo)break;
            faces+=p.faces;++hi;
            if(wide)break;
        }
        vector<Result> batch(hi-lo);
        parallel(threads,batch.size(),[&](size_t i){batch[i]=fit(in,in.groups[lo+i],step,halo);});
        for(auto &res:batch){
            auto &p=res.patch;
            write(out,&p,1);write(out,res.points.data(),res.points.size());
            nodes+=p.data;obs+=p.obs;fill+=p.fill;empty+=!p.data;
        }
        lo=hi;
        std::cout<<"fit "<<hi<<"/"<<in.groups.size()<<" obs "<<obs<<" data "<<nodes<<" halo "<<fill
                 <<" unsupported "<<empty<<" elapsed "<<seconds()<<std::endl;
    }
    out.close();check(out.good(),"flush proposals");fs::rename(work/"proposals.partial",file);
}
}
#include "resolve.hpp"
#include "grow.hpp"
#include "publish.hpp"
#include "measure.hpp"
#include "refine.hpp"
#include "cut.hpp"
#include "atlas.hpp"
#include "transfer.hpp"
#include "inspect.hpp"
#include "seams.hpp"
#include "credits.hpp"
#include "scanner.hpp"
#include "bridge.hpp"
#include "stitch.hpp"
#include "overlap.hpp"
#include "verify_stitch.hpp"
#include "review_lines.hpp"
#include "main_join.hpp"
#include "mend.hpp"
#include "balance.hpp"
#include "separate.hpp"
#include "check_frames.hpp"
#include "pivots.hpp"
#include "rescan.hpp"
#include "physical_links.hpp"
#include "direct_fit.hpp"
#include "rim_metric.hpp"
#include "clip.hpp"
#include "postcheck.hpp"
#include "census.hpp"
#include "unmapped.hpp"
#include "catalog.hpp"
#include "trace.hpp"
#include "visible.hpp"
#include "route_search_test.hpp"
#include "joint_fit_test.hpp"
#include "chart_refit.hpp"
#include "chart_seams.hpp"
int main(int argc,char **argv){
    try{
        if(argc==4&&std::string(argv[1])=="chart-check"){
            gc::chart_joint::screen(argv[2],argv[3]);return 0;
        }
        if(argc==7&&std::string(argv[1])=="chart-seams"){
            gc::chart_joint::seams(argv[2],argv[3],argv[4],argv[5],std::stoi(argv[6]));return 0;
        }
        if((argc==6||argc==7)&&std::string(argv[1])=="chart-refit"){
            gc::chart_joint::refit(argv[2],argv[3],std::stoi(argv[4]),std::stoi(argv[5]),argc==7?argv[6]:"-");return 0;
        }
        if(argc==7&&std::string(argv[1])=="measure-joint"){
            gc::measure(argv[2],std::stoi(argv[3]),std::stoull(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]));return 0;
        }
        if(argc==5&&std::string(argv[1])=="chart-contacts"){
            gc::chart_contacts::run(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==6||argc==7){
            using J=gc::JoinMode;
            const std::pair<const char*,J> methods[]={
                {"fit-group-cuts",J::Cuts},{"project-groups",J::Survey},{"relay-groups",J::Relay},
                {"join-groups",J::Groups},{"join-main-hinges",J::Hinges},{"join-main-wave",J::SameRound},
                {"join-main-search",J::Expanded},{"join-main-islands",J::Isolate},{"join-mains",J::Whole},
                {"join-all-mains",J::AllMains},{"join-preserved",J::Preserved},{"join-replayed",J::Replay}
            };
            for(auto [name,mode]:methods)if(std::string(argv[1])==name){
                bool survey=mode==J::Cuts||mode==J::Survey;
                gc::check(argc==(survey?6:7),"incorrect number of join arguments");
                gc::join_mains(argv[2],argv[3],argv[4],std::stoi(argv[5]),survey?0:std::stoull(argv[6]),mode);
                return 0;
            }
        }
        if(argc==7&&std::string(argv[1])=="fitted-lines"){
            gc::fitted_lines(argv[2],argv[3],std::stoi(argv[4]),std::stoll(argv[5]),argv[6]);return 0;
        }
        if((argc==6||argc==7)&&(std::string(argv[1])=="review-turns"||std::string(argv[1])=="review-lines")){
            gc::review_lines(argv[2],argv[3],std::stoi(argv[4]),std::stoll(argv[5]),
                             std::string(argv[1])=="review-turns",argc==7?argv[6]:nullptr);return 0;
        }
        if(argc==2 && std::string(argv[1])=="--selftest-joints"){
            gc::test_joint_bands();gc::test_independent_pairs();gc::test_rim_metric();gc::test_rim_holes();return 0;
        }
        if(argc==2 && std::string(argv[1])=="--selftest-routes"){
            gc::test_placement_routes();return 0;
        }
        if((argc==8||argc==9)&&std::string(argv[1])=="group-plan"){
            gc::OpeningSearch search("try-branches",argc==9?argv[8]:"",true,true,true);
            search.group_reference=argv[6];search.group_experiment=argv[7];
            search.run(argv[2],argv[3],gc::fs::path(argv[4])/"openings.csv",std::stoi(argv[5]));return 0;
        }
        if((argc==7||argc==8)&&std::string(argv[1])=="group-pivots"){
            gc::direct_pivots(argv[2],argv[3],argv[4],std::stoi(argv[5]),argv[6],argc==8?argv[7]:"",true);return 0;
        }
        if((argc==7||argc==8)&&std::string(argv[1])=="group-pages"){
            gc::OpeningSearch search("page-fits",argv[4],true,true);
            search.group_check=true;
            if(argc==8)search.extra=argv[7];
            search.run(argv[2],argv[3],argv[5],std::stoi(argv[6]));return 0;
        }
        if((argc==7||argc==8)&&std::string(argv[1])=="rim-fit"){
            gc::direct_pivots(argv[2],argv[3],argv[4],std::stoi(argv[5]),argv[6],argc==8?argv[7]:"",false,5,true);return 0;
        }
        if((argc==8||argc==9)&&std::string(argv[1])=="direct-sweep"){
            gc::direct_pivots(argv[2],argv[3],argv[4],std::stoi(argv[5]),argv[6],argc==9?argv[8]:"",
                              false,std::stoi(argv[7]));return 0;
        }
        if(argc==7&&std::string(argv[1])=="direct-portions"){
            gc::direct_pivots(argv[2],argv[3],argv[4],std::stoi(argv[5]),argv[6],{},false,5,false,true);return 0;
        }
        if((argc==7||argc==8)&&std::string(argv[1])=="direct-pivots"){
            gc::direct_pivots(argv[2],argv[3],argv[4],std::stoi(argv[5]),argv[6],argc==8?argv[7]:"");return 0;
        }
        if(argc==7&&std::string(argv[1])=="install-group-cuts"){
            gc::OpeningSearch search("page-fits",argv[4],true,true);
            search.post_rims=search.allow_empty=true;
            search.run(argv[2],argv[3],gc::fs::path(argv[5])/"openings.csv",std::stoi(argv[6]));return 0;
        }
        if(argc==8&&std::string(argv[1])=="install-rims"){
            gc::OpeningSearch search("page-fits",argv[4],true,true);
            search.rigid_rims=argv[5];
            search.inspect_cuts=search.inspect_rims=search.commit_rims=search.allow_empty=true;
            search.run(argv[2],argv[3],gc::fs::path(argv[6])/"openings.csv",std::stoi(argv[7]));return 0;
        }
        if((argc==7||argc==8)&&std::string(argv[1])=="inspect-rims"){
            gc::OpeningSearch search("page-fits",argv[4],true,true);
            search.inspect_cuts=search.inspect_rims=true;
            if(argc==8)search.extra=argv[7];
            search.run(argv[2],argv[3],argv[5],std::stoi(argv[6]));return 0;
        }
        if((argc==7||argc==8)&&(std::string(argv[1])=="direct-pages"||std::string(argv[1])=="inspect-cuts")){
            gc::OpeningSearch search("page-fits",argv[4],true,true);
            search.inspect_cuts=std::string(argv[1])=="inspect-cuts";
            if(argc==8)search.extra=argv[7];
            search.run(argv[2],argv[3],argv[5],std::stoi(argv[6]));return 0;
        }
        if(argc==6&&std::string(argv[1])=="physical-links"){
            gc::physical_links(argv[2],argv[3],argv[4],std::stoi(argv[5]));return 0;
        }
        if(argc==9 && (std::string(argv[1])=="rescan"||std::string(argv[1])=="rescan-corners"||
                       std::string(argv[1])=="rescan-islands"||std::string(argv[1])=="rescan-island-corners"||
                       std::string(argv[1])=="rescan-small")){
            const std::string mode=argv[1];
            gc::rescan(argv[2],argv[3],argv[4],argv[5],argv[6],std::stoi(argv[7]),std::stof(argv[8]),
                       mode=="rescan-corners"||mode=="rescan-island-corners"||mode=="rescan-small",
                       mode=="rescan-islands"||mode=="rescan-island-corners"||mode=="rescan-small",
                       mode=="rescan-small");return 0;
        }
        if(argc==6||argc==7){
            std::string command=argv[1];
            bool receiver=command.rfind("receiver-",0)==0;
            if(receiver)command.erase(0,9);
            bool portions=command.rfind("portion-",0)==0;
            if(portions)command.erase(0,8);
            if(command=="pivots"||command=="angle-pivots"||command=="spread-pivots"||
               command=="front-pivots"||command=="island-pivots"||command=="trim-pivots"||
               command=="fit-joints"||command=="refit-whole"||command=="small-pivots"||
               command=="pair-edges"||command=="pair-small"){
                bool rematch=command=="pair-edges"||command=="pair-small";
                bool small=command=="small-pivots"||command=="pair-small";
                bool refit_whole=small||rematch||command=="refit-whole";
                bool fit_joints=refit_whole||command=="fit-joints";
                bool trim_seams=fit_joints||command=="trim-pivots";
                bool islands=trim_seams||command=="island-pivots";
                bool fronts=islands||command=="front-pivots";
                gc::pivots(argv[2],argv[3],argv[4],std::stoi(argv[5]),argc==7?argv[6]:"",
                           command!="pivots",command=="spread-pivots"||fronts,fronts,islands,
                           trim_seams,fit_joints,refit_whole,small,rematch,portions,receiver);
                return 0;
            }
        }
        if(argc==7 && (std::string(argv[1])=="group-fits"||std::string(argv[1])=="page-fits"||
                       std::string(argv[1])=="route-review"||
                       std::string(argv[1])=="refit-review")){
            gc::OpeningSearch(argv[1],argv[4]).run(argv[2],argv[3],argv[5],std::stoi(argv[6]));
            return 0;
        }
        if(argc==6 && std::string(argv[1])=="openings"){
            gc::OpeningSearch(argv[1]).run(argv[2],argv[3],argv[4],std::stoi(argv[5]));return 0;
        }
        if(argc==6||argc==7){
            std::string command=argv[1];
            bool groups=command.rfind("groups-",0)==0;
            if(groups)command.erase(0,7);
            bool small=command.rfind("small-",0)==0;
            if(small)command.erase(0,6);
            bool isolate=command.rfind("isolate-",0)==0;
            const std::string mode=isolate?command.substr(8):command;
            if(mode=="refit-chain"||mode=="detach"||mode=="follow"||mode=="main-chains"||
               mode=="explore"||mode=="count-groups"||mode=="islands"||mode=="explore-islands"||
               mode=="try-islands"||mode=="branch-islands"||mode=="try-branches"||
               (argc==6&&(mode=="extend"||mode=="gather"||mode=="pivot-join"||mode=="relay"||mode=="release-corners"))){
                gc::OpeningSearch(mode,argc==7?argv[6]:"",isolate,small,groups).run(argv[2],argv[3],
                     std::filesystem::path(argv[4])/"openings.csv",std::stoi(argv[5]));
                return 0;
            }
        }
        if(argc==7 && std::string(argv[1])=="check-frames"){
            gc::check_frames(argv[2],argv[3],argv[4],argv[5],std::stoi(argv[6]));return 0;
        }
        if(argc==5 && std::string(argv[1])=="landings"){
            gc::landings(argv[2],argv[3],argv[4]);return 0;
        }
        if(argc==4 && std::string(argv[1])=="visible"){
            gc::visible::run(argv[2],std::stoi(argv[3]));return 0;
        }
        if(argc==4 && std::string(argv[1])=="visible-all"){
            gc::visible::run(argv[2],std::stoi(argv[3]),{},true);return 0;
        }
        if(argc==5 && std::string(argv[1])=="catalog-overlap"){
            gc::visible::run(argv[2],std::stoi(argv[3]),argv[4]);return 0;
        }
        if(argc==7 && std::string(argv[1])=="fit"){
            gc::run_fit(argv[2],argv[3],std::stoi(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]));
            return 0;
        }
        if(argc==5 && std::string(argv[1])=="resolve"){
            gc::resolve(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==5 && std::string(argv[1])=="grow"){
            gc::grow(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==5 && std::string(argv[1])=="refine"){
            gc::refine(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==5 && std::string(argv[1])=="context"){
            gc::cache_support(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==5 && std::string(argv[1])=="cutscan"){
            gc::cutscan(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==7 && std::string(argv[1])=="restore"){
            gc::restore(argv[2],argv[3],argv[4],argv[5],std::stoi(argv[6]));return 0;
        }
        if(argc==7 && std::string(argv[1])=="mend"){
            gc::mend(argv[2],argv[3],argv[4],argv[5],std::stoi(argv[6]));return 0;
        }
        if(argc==7 && std::string(argv[1])=="balance"){
            gc::balance(argv[2],argv[3],argv[4],argv[5],std::stoi(argv[6]));return 0;
        }
        if(argc==7 && std::string(argv[1])=="split"){
            gc::split_run(argv[2],argv[3],argv[4],argv[5],std::stoi(argv[6]));return 0;
        }
        if(argc==4 && std::string(argv[1])=="publish"){
            gc::publish(argv[2],std::stoi(argv[3]));return 0;
        }
        if(argc==4 && std::string(argv[1])=="inspect"){
            gc::inspect_surfaces(argv[2],std::stoi(argv[3]));return 0;
        }
        if(argc==5 && std::string(argv[1])=="audit"){
            gc::Validation validation;validation.run(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==5 && std::string(argv[1])=="catalog"){
            gc::Catalog catalog;catalog.run(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==8 && std::string(argv[1])=="census"){
            gc::Census census;
            census.run(argv[2],argv[3],argv[4],argv[5],std::stoull(argv[6]),std::stoi(argv[7]));return 0;
        }
        if((argc>=6&&argc<=9) && std::string(argv[1])=="seams"){
            gc::find_seams(argv[2],argv[3],std::stoi(argv[5]),std::stof(argv[4]),
                           argc>=7?std::stoi(argv[6]):1,argc>7&&std::stoi(argv[7])!=0,
                           argc>8&&std::stoi(argv[8])!=0);return 0;
        }
        if(argc==5 && std::string(argv[1])=="ledger"){
            gc::ledger(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==6 && std::string(argv[1])=="gaps"){
            gc::ledger(argv[2],argv[3],std::stoi(argv[5]),argv[4]);return 0;
        }
        if(argc==7 && std::string(argv[1])=="unmapped"){
            gc::Unmapped search;
            search.run(argv[2],argv[3],argv[4],argv[5],std::stoi(argv[6]));return 0;
        }
        if(argc==5 && std::string(argv[1])=="bridge"){
            gc::propose_links(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==5 && (std::string(argv[1])=="diagnose"||std::string(argv[1])=="diagnose-poses")){
            gc::diagnose(argv[2],argv[3],std::stoi(argv[4]),std::string(argv[1])=="diagnose-poses");return 0;
        }
        if(argc==5 && std::string(argv[1])=="separate"){
            gc::separate(argv[2],argv[3],std::stoi(argv[4]));return 0;
        }
        if(argc==5 && std::string(argv[1])=="survey"){
            gc::separate(argv[2],argv[3],std::stoi(argv[4]),true);return 0;
        }
        if(argc==7 && (std::string(argv[1])=="clip"||std::string(argv[1])=="partition"||
                       std::string(argv[1])=="fit-contours")){
            gc::clip(argv[2],argv[3],argv[4],std::stoi(argv[5]),std::stoi(argv[6]),
                     std::string(argv[1])!="clip",std::string(argv[1])=="fit-contours");return 0;
        }
        if(argc==6 && (std::string(argv[1])=="stitch"||std::string(argv[1])=="stitch-promotions")){
            gc::stitch(argv[2],argv[3],argv[4],std::stoi(argv[5]),std::string(argv[1])=="stitch-promotions");return 0;
        }
        if(argc==6 && std::string(argv[1])=="atlas"){
            gc::verify_stitch(argv[2],argv[3],argv[4],std::stoi(argv[5]));return 0;
        }
        if(argc==7 && std::string(argv[1])=="evidence"){
            gc::check_evidence(argv[2],argv[3],argv[4],argv[5],std::stoi(argv[6]));return 0;
        }
        if(argc==8 && std::string(argv[1])=="trace"){
            gc::trace(argv[2],argv[3],argv[4],argv[5],std::stoi(argv[6]),std::stoi(argv[7]));return 0;
        }
        if(argc==6 && std::string(argv[1])=="measure"){
            gc::measure(argv[2],std::stoi(argv[3]),std::stoull(argv[4]),std::stoi(argv[5]));return 0;
        }
        throw std::runtime_error("usage: global_closeup fit LAYOUT WORK STEP HALO THREADS | resolve/grow/refine LAYOUT WORK THREADS | publish WORK THREADS | measure WORK GAP LIMIT THREADS");
    }catch(const std::exception &e){
        std::cerr<<"global_closeup: "<<e.what()<<std::endl;return 1;
    }
}
