#pragma once
#include "cut.hpp"
#include "context.hpp"

namespace gc {
struct UVBox {
    UV lo{1.e12,1.e12},hi{-1.e12,-1.e12};
    void add(UV p){
        lo.x=std::min(lo.x,p.x);lo.y=std::min(lo.y,p.y);
        hi.x=std::max(hi.x,p.x);hi.y=std::max(hi.y,p.y);
    }
    void include(const UVBox &box,Pose t){
        for(double u:{box.lo.x,box.hi.x})for(double v:{box.lo.y,box.hi.y})add(t.apply({u,v}));
    }
};
struct ChartFacts {
    UVBox bounds;
    u32 faces=0,nearest=0;
    double area=0;
};

struct Evidence {
    vector<ExtraSample> points;
    vector<Slice> ranges;
    vector<size_t> start;
    void open(const fs::path &dir,const Input &in,vector<ChartFacts> &facts,
              const vector<uint8_t> *selected=nullptr){
        auto idx=load<Slice>(dir/"support.idx");
        start.resize(facts.size()+1);
        size_t count=0,keep=0;
        for(auto r:idx){
            int chart=r.tag&support_mask,kind=r.tag>>support_shift;
            check((kind==1||kind==2) && r.first==count && r.count &&
                  unsigned(chart)<facts.size()&&in.region[chart]>=0,"invalid context sample index");
            if(!selected||selected->at(chart)){
                start[chart+1]++;keep+=r.count;
            }
            count+=r.count;
        }
        check(fs::file_size(dir/"support.bin")==count*sizeof(ExtraSample),"incomplete context store");
        std::partial_sum(start.begin(),start.end(),start.begin());
        vector<size_t> cursor=start;
        ranges.resize(start.back());
        std::ifstream file(dir/"support.bin",std::ios::binary);
        points.resize(keep);
        size_t at=0,stored=0,first=0;
        vector<ExtraSample> block;
        for(auto r:idx){
            auto chart=r.tag&support_mask;
            if(at<r.first+r.count){
                // Do not split a slice that crosses a block boundary.
                size_t n=std::min(count-at,std::max(size_t(r.first+r.count-at),size_t(4*1024*1024)));
                if(selected){
                    size_t prev=at-r.first;
                    if(prev)std::memmove(block.data(),block.data()+(r.first-first),prev*sizeof(ExtraSample));
                    first=r.first;block.resize(n+prev);
                    read(file,block.data()+prev,n);
                }else read(file,points.data()+at,n);
                at+=n;
            }
            if(selected&&!selected->at(chart))continue;
            if(selected)std::copy_n(block.data()+(r.first-first),r.count,points.data()+stored);
            r.first=stored;stored+=r.count;
            ranges[cursor[chart]++]=r;
            auto &box=facts[chart].bounds;auto &p=in.groups[in.region[chart]].patch;
            for(size_t i=r.first;i<r.first+r.count;i++){
                auto &s=points[i];box.add({s.x+.5-p.x0,s.y+.5-p.y0});
            }
        }
        check(at==count && stored==keep && file.peek()==EOF,"wrong context count");
        std::cout<<"loaded "<<stored<<" of "<<count<<" registered samples at "<<seconds()<<" s"<<std::endl;
    }
    static void reserve(CloseupObs &o,size_t n){
        if(o.cap>=n)return;
        // Match the C fitter's ownership and allocation convention.
        auto resize=[](auto *p,size_t count){
            auto q=std::realloc(p,count*sizeof(*p));
            if(!q)throw std::bad_alloc();
            return static_cast<decltype(p)>(q);
        };
        o.uv=resize(o.uv,n*2);o.p=resize(o.p,n*3);o.w=resize(o.w,n);
        o.chart=resize(o.chart,n);o.cap=n;
    }
    // One vote per registered pixel. Earlier source observations take precedence
    // over old growth, which in turn takes precedence over the old hole fill.
    void append(const Section &s,UV lo,Patch &p,CloseupObs &o)const{
        if(points.empty())return;
        size_t extra=0;
        for(auto &part:s.parts)for(int id:part.charts)
            for(size_t k=start[id];k<start[id+1];k++)extra+=ranges[k].count;
        if(!extra)return;
        size_t w=p.w+2;
        vector<uint8_t> occupied(w*(p.h+2));
        auto cell=[&](UV q)->size_t{
            int x=int(std::floor(q.x)),y=int(std::floor(q.y));
            if(x<0 || y<0 || unsigned(x)>p.w || unsigned(y)>p.h)
                throw std::runtime_error("observation outside member bounds");
            return size_t(y)*w+x;
        };
        for(size_t i=0;i<o.n;i++)occupied[cell({o.uv[2*i],o.uv[2*i+1]})]=1;
        reserve(o,o.n+extra);
        for(int kind:{1,2})for(auto &part:s.parts)for(int id:part.charts){
            for(size_t j=start[id];j<start[id+1];j++){
                auto &slice=ranges[j];if(int(slice.tag>>support_shift)!=kind)continue;
                for(size_t k=slice.first;k<slice.first+slice.count;k++){
                    auto &sample=points[k];
                    UV pt=part.local.apply({sample.x+.5-part.original.x0,sample.y+.5-part.original.y0})-lo;
                    auto &taken=occupied[cell(pt)];if(taken)continue;taken=1;
                    auto ix=o.n++;
                    o.uv[2*ix]=float(pt.x);o.uv[2*ix+1]=float(pt.y);o.w[ix]=1;
                    std::memcpy(o.p+ix*3,&sample.p,12);o.chart[ix]=i32(slice.tag);
                }
            }
        }
    }
};

struct Atlas {
    const Input &in;
    vector<Result> grids;
    vector<Section> sections;
    vector<int> owner;
    vector<ChartFacts> facts;
    std::unordered_map<int,int> by_id;
    Evidence evidence;
    int next_id=0;
    explicit Atlas(const Input &input):in(input),owner(input.region.size(),-1),facts(owner.size()){
        for(int i=0;i<int(in.groups.size());i++){
            auto id=in.groups[i].patch.id;
            by_id[id]=i;next_id=std::max(next_id,id+1);
        }
        auto &m=in.mesh;
        for(size_t i=0;i<m.nv;i++)facts[in.chart[i]].bounds.add({m.uv64[2*i],m.uv64[2*i+1]});
        for(size_t i=0;i<m.nf;i++){
            auto v=m.faces+3*i;auto &q=facts[in.chart[v[0]]];
            auto point=[&](int j){V p;std::memcpy(&p,m.verts+size_t(v[j])*3,12);return p;};
            auto a=point(0);
            q.area+=.5*len(cross(point(1)-a,point(2)-a));q.faces++;
        }
        sections.resize(in.groups.size());
    }
    void prepare(const fs::path &root,const fs::path &work,const fs::path &extra){
        if(fs::exists(root/"active"))reload(root);
        else from_refits(root);
        size_t assigned=0;
        for(int i=0;i<int(sections.size());i++)for(auto &p:sections[i].parts)for(int id:p.charts){
            if(owner.at(id)!=-1 || in.region[id]!=p.source)throw std::runtime_error("invalid partition or double assignment");
            owner[id]=i;++assigned;
        }
        check(assigned==size_t(std::count_if(in.region.begin(),in.region.end(),[](int x){return x>=0;})),
              "chart left unowned");
        std::ifstream targets(work/"targets.csv");string line;
        check(bool(std::getline(targets,line)),"no search targets");
        while(std::getline(targets,line)){
            std::replace(line.begin(),line.end(),',',' ');
            int id,strip;u64 area;std::istringstream row(line);
            check(bool(row>>id>>strip>>area),"bad nominated strip");
            int source=by_id.at(id);
            sections[owner[in.groups[source].charts.front()]].nominated+=area;
        }
        if(!extra.empty()&&extra!="-")evidence.open(extra,in,facts);
        std::cout<<"assigned "<<assigned<<" charts at "<<seconds()<<" s"<<std::endl;
    }
    void from_refits(const fs::path &dir){
        grids=proposals(dir);
        check(grids.size()==in.groups.size(),"different seed generation");
        for(size_t i=0;i<grids.size();i++){
            auto &g=grids[i];
            check(g.patch.id==in.groups[i].patch.id && g.patch.faces==in.groups[i].patch.faces,"seed mismatch");
            for(auto &n:g.points)if(n.data())facts[n.chart].nearest++;
        }
        auto members=apply_refits(dir,grids);
        vector<int> depth(grids.size());
        for(auto name:{"joins.csv","growth.csv"}){
            std::ifstream csv(dir/name);string line;
            check(bool(std::getline(csv,line)),"missing merge history");
            while(std::getline(csv,line)){
                if(line.size()<7||line.substr(line.size()-7)!=",merged")continue;
                std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);
                int round=1,a=0,b=0;
                if(name[0]=='g')row>>round>>a>>b;
                check(bool(row>>a>>b),"merge history");
                int i=by_id.at(a),j=by_id.at(b);
                depth[i]=std::max(depth[i],depth[j])+1;
                check(depth[i]<=round && round<=6,"over-round source");
            }
        }
        std::ifstream f(dir/"placements.csv");string line;
        check(bool(std::getline(f,line)),"missing placements");
        while(std::getline(f,line)){
            std::replace(line.begin(),line.end(),',',' ');
            std::istringstream row(line);
            int id,section,n;double u,v;Pose t;
            check(bool(row>>id>>section>>n>>u>>v>>t.c>>t.s>>t.tx>>t.ty),"bad placement");
            int i=by_id.at(id),parent=by_id.at(section);
            auto &g=in.groups[i];auto &s=sections[parent];
            check(members[i].parent==parent && members[i].original.x0==u && members[i].original.y0==v,
                  "mismatched placement");
            Part p;p.source=i;p.original=members[i].original;p.charts=g.charts;
            p.original.x0=g.patch.x0;p.original.y0=g.patch.y0;
            p.local=compose(t,{1,0,g.patch.x0-u,g.patch.y0-v});
            s.depth=depth[parent];s.parts.push_back(std::move(p));
            if(i==parent)std::swap(s.parts.front(),s.parts.back());
        }
    }
    void reload(const fs::path &dir){
        Frozen cache;cache.open(dir);
        auto labels=load<i32>(effective_regions(dir));
        check(labels.size()==in.region.size(),"invalid partition length");
        std::unordered_map<int,std::pair<int,int>> dest;
        grids.resize(in.groups.size());
        for(size_t k=0;k<cache.groups.size();k++){
            int index=by_id.at(cache.grids[k].patch.id);
            auto &s=sections[index];
            check(s.parts.empty(),"repeated section");
            grids[index]=std::move(cache.grids[k]);
            for(auto &part:cache.groups[k]){
                int i=part.original.id;
                next_id=std::max(next_id,i+1);
                check(dest.emplace(i,std::make_pair(index,int(s.parts.size()))).second,"reused part ID");
                s.parts.emplace_back();static_cast<SourcePart&>(s.parts.back())=part;
                s.depth=part.depth;
            }
        }
        for(int i=0;i<int(labels.size());i++)if(labels[i]>=0){
            auto [section,part]=dest.at(labels[i]);
            sections[section].parts[part].charts.push_back(i);
        }
        for(auto &r:grids)for(auto &n:r.points)if(n.data()&&!n.support())facts[n.chart].nearest++;
    }

    void refresh(Part &p)const{
        auto &q=p.original;
        q.charts=u32(p.charts.size());q.faces=0;q.data=0;q.fill=0;q.area=0;
        for(int chart:p.charts){
            auto &f=facts[chart];
            q.faces+=f.faces;q.area+=f.area;q.data+=f.nearest;
        }
    }
    bool supplement(const Section &s)const{
        if(evidence.points.empty())return false;
        for(auto &part:s.parts)for(int id:part.charts)
            if(evidence.start[id]!=evidence.start[id+1])return true;
        return false;
    }
    Result fit_section(const Section &s,int step,int halo,bool exact_step=false)const{
        UVBox box;
        Patch p;p.id=s.parts.front().original.id;p.tray=2;
        for(auto &part:s.parts){
            for(int id:part.charts)box.include(facts[id].bounds,part.local);
            p.area+=part.original.area;p.faces+=part.original.faces;
            p.charts+=u32(part.charts.size());p.tray=std::min(p.tray,part.original.tray);
        }
        auto lo=UV{step*std::floor(box.lo.x/step),step*std::floor(box.lo.y/step)};
        p.w=u32(std::ceil(box.hi.x-lo.x));p.h=u32(std::ceil(box.hi.y-lo.y));p.x0=lo.x;p.y0=lo.y;
        if((p.w+64.)*(p.h+64.)/(step*step)>20000000)return {};
        Surface surface;
        for(auto &part:s.parts){
            bool subset=part.charts.size()!=in.groups[part.source].charts.size();
            std::unordered_set<int> include;
            if(subset)include.insert(part.charts.begin(),part.charts.end());
            add_observations(in,part.source,part.local,UV{}-lo,surface,p,subset?&include:nullptr);
        }
        if(!surface.obs.n)return {};
        evidence.append(s,lo,p,surface.obs);
        return finish(surface,p,step,halo,exact_step);
    }
    static void rebase(Section &s,const Result &r){
        for(auto &p:s.parts){
            p.local.tx-=r.patch.x0;p.local.ty-=r.patch.y0;
        }
    }
    void save(const fs::path &dir)const{
        auto folder=dir/"snapshot.partial";
        check(fs::create_directory(folder),"snapshot already exists");
        vector<int> labels(owner.size(),-1);
        FileHeader header{{'G','C','S','E','C','T','2',0},0,0,0,0};
        for(auto &s:sections)if(!s.parts.empty()){
            header.regions++;header.halo+=u32(s.parts.size());
            for(auto &p:s.parts){header.faces+=p.original.faces;header.charts+=p.charts.size();}
        }
        check(header.faces==in.mesh.nf,"source face loss");
        std::ofstream stream(folder/"sections.bin",std::ios::binary);
        std::ofstream poses(folder/"placements.csv");
        poses<<"region,section,members,origin_u,origin_v,cos,sin,tx,ty,source_region,depth\n"<<std::setprecision(17);
        write(stream,&header,1);
        std::unordered_set<int> ids;
        for(int i=0;i<int(sections.size());i++){
            auto &s=sections[i];if(s.parts.empty())continue;
            auto &r=grids[i];
            check(s.parts[0].original.id==r.patch.id && s.depth<=6,"invalid frame owner");
            write(stream,&r.patch,1);write(stream,r.points.data(),r.points.size());
            u32 count=u32(s.parts.size());write(stream,&count,1);
            for(auto &p:s.parts){
                auto &info=p.original;auto t=p.local;
                check(!p.charts.empty()&&info.charts==p.charts.size()&&ids.insert(info.id).second,"part identity");
                SourcePart data=p;data.depth=s.depth;write(stream,&data,1);
                for(int id:p.charts){
                    if(labels[id]!=-1||in.region[id]!=p.source||owner[id]!=i)
                        throw std::runtime_error("duplicate, misdirected or unrelated source chart");
                    labels[id]=info.id;
                }
                poses<<info.id<<','<<r.patch.id<<','<<count<<','<<info.x0<<','<<info.y0<<','
                     <<t.c<<','<<t.s<<','<<t.tx<<','<<t.ty<<','<<in.groups[p.source].patch.id<<','<<s.depth<<'\n';
            }
        }
        for(size_t id=0;id<labels.size();id++)if((labels[id]<0)!=(in.region[id]<0))
            throw std::runtime_error("incomplete chart partition");
        std::ofstream index(folder/"parts.i32",std::ios::binary);
        write(index,labels.data(),labels.size());
        stream.close();index.close();poses.close();
        check(stream.good()&&index.good()&&poses.good(),"incomplete snapshot");
        publish_directory(folder,dir/"active");
        std::cout<<"saved "<<header.regions<<" sections "<<header.charts<<" unique charts at "<<seconds()<<" s"<<std::endl;
    }
};
struct Retention {
    u64 measured=0,kept=0,extra=0,kept_extra=0;
    void add(const Node &p,bool ok){
        if(p.support()){extra++;kept_extra+=ok;}
        else {measured++;kept+=ok;}
    }
    double share()const{return measured?double(kept)/measured:1.;}
    double other()const{return extra?double(kept_extra)/extra:1.;}
};
inline Retention remaining(const Result &old,const GridView &g,Pose t){
    Retention ret;
    UV offset{g.r.patch.x0,g.r.patch.y0};
    for(auto &n:old.points)if(n.data())
        ret.add(n,supported(g,t.apply(old.patch.uv(n))-offset,n.p,n.n));
    return ret;
}
inline double valid_share(const Result &r){
    double mass=0,valid=0;
    triangles(r,[&](Face f){
        auto m=metric(r,f);mass+=m.area;
        if(m.valid&&m.band)valid+=m.area;
    });
    return mass?valid/mass:0.;
}
struct Recovery {
    const char *status="no_context";
    int id=0;
    double kept=0,band=0;
    u64 before=0,after=0,grown=0,filled=0;
};
inline void restore(const fs::path &layout,const fs::path &base,const fs::path &dir,
                    const fs::path &extra,int threads){
    check(threads>=1&&threads<=64&&!fs::exists(dir/"active")&&!extra.empty(),"restore options");
    Input in;in.open(layout,dir);
    Atlas atlas(in);atlas.prepare(base,dir,extra);
    vector<Recovery> reports(atlas.grids.size());
    std::ofstream audit(dir/"restore.csv");
    audit<<"section,retained,band,before,after,grow_nodes,fill_nodes,verdict\n";
    size_t changed=0;u64 gained=0;
    for(size_t lo=0;lo<reports.size();){
        size_t hi=lo,cost=0;
        while(hi<reports.size() && hi<lo+2048 && cost<6000000)cost+=atlas.grids[hi++].patch.faces;
        parallel(threads,hi-lo,[&](size_t k){
            size_t i=lo+k;auto &s=atlas.sections[i];
            if(s.parts.empty())return;
            auto &old=atlas.grids[i];
            auto &r=reports[i];r.id=old.patch.id;
            if(!atlas.supplement(s))return;
            Result fresh=atlas.fit_section(s,int(old.patch.step),8);
            if(!fresh.patch.data){r.status="no_fit";return;}
            auto retained=remaining(old,GridView(fresh),{});
            r.kept=retained.share();
            if(r.kept<.96){r.status="lost_support";return;}
            r.band=valid_share(fresh);
            if(r.band<.90){r.status="stretch";return;}
            auto a=connected_size(old,in,atlas.owner);
            auto b=connected_size(fresh,in,atlas.owner);
            r.before=a.total;r.after=b.total;
            if(b.total<=a.total){r.status="no_gain";return;}
            if(b.qualified<a.qualified || b.largest<a.largest){
                r.status="breaks_sheet";return;
            }
            if(s.parts.size()>1){
                // Do not trade away a previously established seam or a small
                // measured member in order to add many generated samples.
                std::unordered_set<int> old_contacts,new_contacts;
                auto contacts=[&](const Result &grid,std::unordered_set<int> &set){
                    triangles(grid,[&](Face f){
                        auto m=metric(grid,f);if(!m.valid||!m.band)return;
                        auto id=[&](int j){return in.region[grid.points[j].chart];};
                        int x=id(f.a),y=id(f.b),z=id(f.c);
                        if(x!=y||y!=z){set.insert(x);set.insert(y);set.insert(z);}
                    });
                };
                contacts(old,old_contacts);contacts(fresh,new_contacts);
                for(int x:old_contacts)if(!new_contacts.count(x)){r.status="lost_seam";return;}
            }
            for(auto &p:fresh.points){
                r.grown+=p.support()==1;r.filled+=p.support()==2;
            }
            Atlas::rebase(s,fresh);
            old=std::move(fresh);r.status="restored";
        });
        for(size_t i=lo;i<hi;i++)if(!atlas.sections[i].parts.empty()){
            auto &r=reports[i];
            audit<<r.id<<','<<r.kept<<','<<r.band<<','<<r.before<<','<<r.after<<','<<r.grown<<','
                 <<r.filled<<','<<r.status<<'\n';
            if(std::strcmp(r.status,"restored")==0){++changed;gained+=r.after-r.before;}
        }
        lo=hi;
        std::cout<<"checked "<<lo<<"/"<<reports.size()<<" extended "<<changed<<" gained "<<gained
                 <<" before ownership at "<<seconds()<<" s"<<std::endl;
    }
    audit.close();check(audit.good(),"restore audit");atlas.save(dir);
}
} // namespace gc
