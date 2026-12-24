#pragma once
#include "seams.hpp"
#include "snapshot.hpp"

namespace gc {
struct TrayStrip {
    int index,x0,x1,y0,y1,covered;
    vector<uint8_t> mask;
    vector<int> candidates;
    struct Credit {
        int component;
        int pixels;
    };
    vector<Credit> hits;
    vector<vector<int>> alternatives;
    u64 measured=0,mapped=0,known=0;
    // Four-neighbour distance in the original strip mask. Last two bins
    // mean farther than 32 pixels and no route within this mask.
    std::array<int,34> gaps{};
    int blended=0;
    int stride()const{return (x1-x0+7)/8;}
    bool test(int x,int y)const{return (mask[size_t(y-y0)*stride()+(x-x0)/8]>>((x-x0)&7))&1;}
};
struct Projection {
    UV origin;
    Pose motion;
    int section=-1,part=-1;
    double offset=0;
    int step=0;
    vector<int> triangles;
    double xmin=1.e20,xmax=-1.e20,ymin=1.e20,ymax=-1.e20;
    UV from_uv(UV uv)const{return motion.inverse(uv-UV{offset,0})+origin;}
    void add(UV pt){
        xmin=std::min(xmin,pt.x);xmax=std::max(xmax,pt.x);
        ymin=std::min(ymin,pt.y);ymax=std::max(ymax,pt.y);
    }
};
inline void measure_gaps(TrayStrip &s,vector<int> &first,const vector<uint8_t> &observed){
    const int w=s.x1-s.x0,h=s.y1-s.y0;
    check(u64(w)*h<=INT32_MAX,"strip index overflow");
    vector<int> queue;
    // Seed only missing cells adjacent to an unambiguous or shared
    // projection. A negative label encodes a distance, never an owner.
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int i=y*w+x;
        if(first[i]>=0)continue;
        if(!s.test(x+s.x0,y+s.y0)){first[i]=INT32_MIN;continue;}
        if(observed[i]&4)++s.blended;
        if((x&&first[i-1]>=0)||(x+1<w&&first[i+1]>=0)||(y&&first[i-w]>=0)||(y+1<h&&first[i+w]>=0)){
            first[i]=-2;queue.push_back(i);
        }
    }
    for(size_t k=0;k<queue.size();k++){
        int i=queue[k],x=i%w;
        ++s.gaps[std::min(32,-first[i]-2)];
        auto visit=[&](int j){
            if(first[j]==-1){first[j]=first[i]-1;queue.push_back(j);}
        };
        if(x)visit(i-1);
        if(x+1<w)visit(i+1);
        if(i>=w)visit(i-w);
        if(i<w*(h-1))visit(i+w);
    }
    s.gaps[33]=int(std::count(first.begin(),first.end(),-1));
    check(s.mapped+queue.size()+s.gaps[33]==u64(s.covered),"mask gap accounting");
}
inline void evaluate_strip(TrayStrip &s,const vector<Projection> &parts,const OutputMesh &sheet,
                           const vector<int> &components,const vector<uint8_t> &qualified,bool gaps=false,
                           bool keep_missing=false){
    if(s.candidates.empty()){s.gaps[33]=s.covered;return;}
    size_t width=s.x1-s.x0,length=width*(s.y1-s.y0);
    vector<int> first(length,-1);
    vector<uint8_t> observed(length);
    std::unordered_map<size_t,vector<int>> alternatives;
    for(int part:s.candidates){
        auto &p=parts[part];int h=p.step;
        for(int code:p.triangles){
            int i=code<0?~code:code;
            auto *f=sheet.m.faces+size_t(i)*3;
            auto a=sheet.coord(f[0]),b=sheet.coord(f[1]),c=sheet.coord(f[2]);
            UV low{std::min({a.x,b.x,c.x}),std::min({a.y,b.y,c.y})};
            int miss=6-int((a.x+b.x+c.x-3*low.x+2*(a.y+b.y+c.y-3*low.y))/h);
            if(unsigned(miss)>3)throw std::runtime_error("not a grid half-triangle");
            auto q=p.from_uv(a),r=p.from_uv(b),t=p.from_uv(c);
            int x0=std::max(s.x0,int(std::floor(std::min({q.x,r.x,t.x}))));
            int x1=std::min(s.x1,1+int(std::floor(std::max({q.x,r.x,t.x}))));
            int y0=std::max(s.y0,int(std::floor(std::min({q.y,r.y,t.y}))));
            int y1=std::min(s.y1,1+int(std::floor(std::max({q.y,r.y,t.y}))));
            bool data=!(sheet.support[f[0]]||sheet.support[f[1]]||sheet.support[f[2]]);
            for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
                if(!s.test(x,y))continue;
                auto at=p.motion.apply({x+.5-p.origin.x,y+.5-p.origin.y});
                auto u=at.x-(low.x-p.offset),v=at.y-low.y;
                if(u<0||u>=h||v<0||v>=h)continue;
                bool inside=miss==0?u+v>=h:miss==1?u<=v:miss==2?u>=v:u+v<=h;
                if(!inside)continue;
                size_t k=size_t(y-s.y0)*width+x-s.x0;
                if(code<0){observed[k]|=4;continue;}
                int id=components[i];
                if(first[k]<0)first[k]=id;
                else if(first[k]!=id){
                    auto &more=alternatives[k];
                    if(std::find(more.begin(),more.end(),id)==more.end())more.push_back(id);
                }
                observed[k]|=uint8_t(data+2*qualified[i]);
            }
        }
    }
    std::map<int,int> histogram;
    for(size_t i=0;i<length;i++)if(first[i]>=0){
        ++histogram[first[i]];s.measured+=observed[i]&1;s.known+=!!(observed[i]&2);
        ++s.mapped;
    }
    for(auto &v:alternatives){
        int key=first[v.first];--histogram[key];v.second.push_back(key);
        std::sort(v.second.begin(),v.second.end());
        s.alternatives.push_back(std::move(v.second));
    }
    std::sort(s.alternatives.begin(),s.alternatives.end());
    for(auto h:histogram)if(h.second)s.hits.push_back({h.first,h.second});
    check(s.mapped<=u64(s.covered),"duplicate strip credit");
    if(gaps)measure_gaps(s,first,observed);
    // The original packed mask is read only. Clear mapped pixels in this
    // private copy after the distance transform has finished with it.
    if(keep_missing)for(size_t k=0;k<length;k++)if(first[k]>=0){
        size_t x=k%width;
        s.mask[k/width*s.stride()+x/8]&=uint8_t(~(1u<<(x&7)));
    }
}
inline void ledger(const fs::path &base,const fs::path &dir,int threads,const fs::path &report={},
                   vector<TrayStrip> *missing=nullptr){
    bool gaps=!report.empty();
    check(!missing||gaps,"missing pixels require a gap report");
    check(threads>0&&threads<=64&&!fs::exists(gaps?report:dir/"claims.csv"),"ledger arguments");
    vector<TrayStrip> strips;
    std::ifstream in(dir/"tray.bin",std::ios::binary);
    check(in.good(),"missing packed masks");
    while(in.peek()!=EOF){
        int row[6];read(in,row,6);
        check(row[2]>row[1]&&row[4]>row[3]&&row[5]>0,"invalid strip");
        TrayStrip s;s.index=row[0];s.x0=row[1];s.x1=row[2];s.y0=row[3];s.y1=row[4];s.covered=row[5];
        s.mask.resize(size_t(s.stride())*(s.y1-s.y0));read(in,s.mask.data(),s.mask.size());
        if(!strips.empty())check(strips.back().x1<=s.x0,"overlapping strips");
        strips.push_back(std::move(s));
    }
    check(in.eof()&&!strips.empty(),"tray cache");
    // Always count original mask centres in the pre-reflection grid.
    OutputMesh sheet;sheet.load_files(base,dir,false);
    std::free(sheet.m.verts);sheet.m.verts=nullptr;vector<V>().swap(sheet.n);
    auto components=load<int>(dir/"face_component.i32");
    auto good=load<uint8_t>(base/"qualifying_faces.u8");
    if(!sheet.excluded.empty()){
        check(good.size()==sheet.m.nf+sheet.excluded.size(),"different parent face count");
        size_t at=0;
        for(size_t j=0;j<good.size();j++){
            if(at<sheet.excluded.size()&&j==size_t(sheet.excluded[at])){
                check(!good[j],"cut would remove previously qualifying material");at++;
            }else good[j-at]=good[j];
        }
        good.resize(sheet.m.nf);
    }
    check(components.size()==sheet.m.nf&&good.size()==sheet.m.nf,"different mesh generation");
    auto owner=load<i32>(effective_regions(base));
    vector<int> keys(size_t(*std::max_element(owner.begin(),owner.end()))+1,-1);
    std::unordered_map<int,int> section;
    for(int k=0;k<int(sheet.sections.size());k++)section[sheet.sections[k].id]=k;
    vector<Projection> parts;
    std::ifstream poses(fs::exists(base/"active")?base/"active"/"placements.csv":base/"placements.csv");
    string line;
    check(bool(std::getline(poses,line)),"missing placements");
    while(std::getline(poses,line)){
        std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);
        int sid,members;Projection p;auto &t=p.motion;
        check(bool(row>>p.part>>sid>>members>>p.origin.x>>p.origin.y>>t.c>>t.s>>t.tx>>t.ty),"bad projection");
        check(keys.at(p.part)<0,"part twice");
        keys[p.part]=int(parts.size());
        p.section=section.at(sid);auto &s=sheet.sections[p.section];p.offset=s.offset;p.step=s.step;
        parts.push_back(std::move(p));
    }
    // Every part belongs to a unique frame. Workers touch disjoint part lists.
    for(int &id:owner)if(id>=0)id=keys.at(id);
    vector<int> per_vertex(sheet.chart.size());
    for(size_t i=0;i<per_vertex.size();i++)per_vertex[i]=owner.at(sheet.chart[i]);
    for(auto &s:sheet.sections)for(size_t j=s.v0;j<s.v1;j++)
        if(per_vertex[j]<0||sheet.sections[parts[per_vertex[j]].section].id!=s.id)
            throw std::runtime_error("foreign vertex in section");
    parallel(threads,sheet.sections.size(),[&](size_t k){
        auto &s=sheet.sections[k];
        for(size_t i=s.v0;i<s.v1;i++){
            auto &p=parts[per_vertex[i]];
            p.add(p.from_uv(sheet.coord(int(i))));
        }
        for(size_t i=s.f0;i<s.f1;i++){
            auto *v=sheet.m.faces+3*i;
            if(std::max({sheet.support[v[0]],sheet.support[v[1]],sheet.support[v[2]]})==3)continue;
            int id=per_vertex[v[0]];
            if(id==per_vertex[v[1]]&&id==per_vertex[v[2]])parts[id].triangles.push_back(int(i));
            else if(gaps){
                // A face spans two source transforms. Project to each
                // involved source as a diagnostic only. No recovery credit.
                int j=per_vertex[v[1]],last=per_vertex[v[2]];
                parts[id].triangles.push_back(~int(i));
                if(j!=id)parts[j].triangles.push_back(~int(i));
                if(last!=id&&last!=j)parts[last].triangles.push_back(~int(i));
                for(int p:{id,j,last})for(int q=0;q<3;q++)
                    parts[p].add(parts[p].from_uv(sheet.coord(v[q])));
            }
        }
    });
    vector<int>().swap(per_vertex);
    for(size_t i=0;i<parts.size();i++){
        auto &p=parts[i];if(p.triangles.empty())continue;
        auto j=std::lower_bound(strips.begin(),strips.end(),p.xmin,[](const auto &s,double x){return s.x1<=x;});
        while(j!=strips.end() && j->x0<p.xmax){
            if(j->y0<p.ymax&&j->y1>p.ymin)j->candidates.push_back(int(i));
            ++j;
        }
    }
    std::cout<<"mapped frames at "<<seconds()<<" s"<<std::endl;
    parallel(threads,strips.size(),[&](size_t j){evaluate_strip(strips[j],parts,sheet,components,good,gaps,missing!=nullptr);});
    if(gaps){
        std::ofstream out(report);
        out<<"strip,covered,mapped,unmapped_on_blend";
        for(int i=1;i<=32;i++)out<<",d"<<i;
        out<<",far,disconnected\n";
        for(auto &s:strips){
            out<<s.index<<','<<s.covered<<','<<s.mapped<<','<<s.blended;
            for(auto n:s.gaps)out<<','<<n;
            out<<'\n';
        }
        out.close();check(out.good(),"gap report");
        if(missing)*missing=std::move(strips);
        return;
    }
    std::ofstream rows(dir/"claims.partial"),status(dir/"availability.csv");
    rows<<"strip,pixels,component,alternatives\n";
    status<<"strip,covered,mapped,measured,previously_credited\n";
    u64 available=0,measured=0,covered=0,validation=0,ambiguous=0;
    for(auto &s:strips){
        available+=s.mapped;measured+=s.measured;covered+=s.covered;validation+=s.known;
        status<<s.index<<','<<s.covered<<','<<s.mapped<<','<<s.measured<<','<<s.known<<'\n';
        for(auto h:s.hits)rows<<s.index<<','<<h.pixels<<','<<h.component<<",\n";
        for(size_t j=0;j<s.alternatives.size();){
            size_t k=j+1;while(k<s.alternatives.size()&&s.alternatives[k]==s.alternatives[j])k++;
            rows<<s.index<<','<<k-j<<','<<s.alternatives[j][0]<<',';
            for(size_t t=1;t<s.alternatives[j].size();t++){
                if(t>1)rows<<' ';
                rows<<s.alternatives[j][t];
            }
            rows<<'\n';ambiguous+=k-j;j=k;
        }
    }
    status.close();rows.close();check(status.good()&&rows.good(),"incomplete recovery ledger");
    fs::rename(dir/"claims.partial",dir/"claims.csv");
    std::cout<<"original "<<covered<<" available "<<available<<" direct "<<measured<<" claimed once across "
             <<ambiguous<<" multiple placements, historical "<<validation<<" at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
