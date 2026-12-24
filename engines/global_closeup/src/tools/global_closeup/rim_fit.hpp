#pragma once
#include "rim_metric.hpp"
#include "receiver.hpp"
#include "pivots.hpp"

namespace gc {
// Only the vertices of the proposed seam can move in UV. Index all of
// their incident input faces, including point neighbours on other islands.
// An endpoint shared with another island or an installed bridge is pinned.
struct RimIndex {
    struct Item {int face,next;};
    const ReceivingSurfaces &scene;
    vector<int> heads;
    vector<Item> stars;
    vector<uint8_t> pins;
    explicit RimIndex(const ReceivingSurfaces &s,const vector<uint8_t> &pinned)
        :scene(s),heads(pinned.size(),-2),pins(pinned){}
    void add(int match){
        auto &c=scene.ctx;
        auto &m=c.matches[match];
        for(auto id:{m.first,m.second}){
            auto &e=c.coast.boundary[id];
            heads[e.u]=heads[e.v]=-1;
        }
    }
    void finish(){
        auto &data=scene.ctx.sheet;
        for(auto &s:data.sections){
            for(size_t i=s.v0+1;i<s.v1;i++)
                if(!norm2(data.coord(int(i))-data.coord(int(i-1))))pins[i-1]=pins[i]=1;
        }
        for(size_t k=0;k<data.m.nf;k++)for(int j=0;j<3;j++){
            int id=data.m.faces[3*k+j];
            int &head=heads[id];
            if(head==-2)continue;
            if(stars.size()>=INT32_MAX)throw std::runtime_error("rim incidence overflow");
            stars.push_back({int(k),head});
            head=int(stars.size()-1);
        }
        std::cout<<"indexed "<<stars.size()<<" rim incidences at "<<seconds()<<" s"<<std::endl;
    }
    template<class F>void visit(int vertex,F f)const{
        check(heads.at(vertex)>=0,"no incident triangle on trial edge");
        for(int i=heads[vertex];i>=0;i=stars[i].next)f(stars[i].face);
    }
};
struct RimShift {
    int vertex,island;
    UV delta;
};
struct RimFit {
    Proposal joint;
    vector<RimShift> shifts;
    int affected=0,left=0,right=0;
    double worst=0.,peak=0.;
};
struct RimPatch {
    const RimIndex &index;
    const BridgeContext &c;
    const Proposal &p;
    struct LocalFace {Face f;int piece;RimMetric tri;};
    vector<int> ids;
    vector<RimVariable> vars;
    vector<int> parts;
    vector<LocalFace> faces;
    vector<RimMetric> bands;
    std::unordered_map<int,int> local;
    explicit RimPatch(const RimIndex &scene,const Proposal &proposal)
        :index(scene),c(scene.scene.ctx),p(proposal){}
    UV start(int id,int piece)const{
        auto q=c.xy(id,piece);
        return piece==p.a?q:p.relative.apply(q);
    }
    int variable(int v,int side,bool enable){
        auto it=local.find(v);
        if(it!=local.end())return parts[it->second]==side?it->second:-1;
        auto q=start(v,side);
        int id=int(ids.size());
        ids.push_back(v);parts.push_back(side);local[v]=id;
        vars.push_back({q,q,enable&&!index.pins[v]});
        return id;
    }
    bool append(Face f,int piece){
        RimMetric m{};
        int j=0;
        for(int v:{f.a,f.b,f.c}){
            int i=piece<0?local.at(v):variable(v,piece,false);
            if(i<0)return false;
            m.v[j++]=i;
        }
        if(!m.prepare(face_geometry(c.sheet,f)))return false;
        faces.push_back({f,piece,m});
        bands.push_back(m);
        return true;
    }
    bool solve(RimFit &fit,double cap){
        if(p.links.size()<2)return false;
        for(auto &link:p.links){
            auto &m=c.matches.at(link.match);
            for(int id:{m.first,m.second}){
                auto e=c.coast.boundary[id];
                for(int v:{e.u,e.v})if(variable(v,e.component,true)<0)return false;
            }
        }
        size_t free_count=ids.size();
        vector<int> incident;
        for(size_t i=0;i<free_count;i++)if(vars[i].movable){
            index.visit(ids[i],[&](int j){if(c.coast.labels[j]!=parts[i])vars[i].movable=false;});
            if(vars[i].movable)index.visit(ids[i],[&](int j){incident.push_back(j);});
        }
        for(auto &link:p.links)for(auto f:{link.first,link.second})if(!append(f,-1))return false;
        std::sort(incident.begin(),incident.end());
        incident.erase(std::unique(incident.begin(),incident.end()),incident.end());
        for(int j:incident){
            auto f=c.sheet.m.faces+size_t(j)*3;
            if(!append({f[0],f[1],f[2]},c.coast.labels[j]))return false;
        }
        if(!solve_rim(vars,bands,cap,56))return false;
        // Never accept the iterative solver's own error estimate. Rebuild
        // the triangles from their original world positions and final UVs.
        vector<plane::Polygon> patches;
        for(auto &face:faces){
            plane::Polygon q;
            for(int id:face.tri.v)q.p[q.n++]=vars[id].xy;
            double error=BridgeContext::distortion(face_geometry(c.sheet,face.f),q);
            if(!(error<=.09999999))return false;
            fit.worst=std::max(fit.worst,error);
            for(auto &old:patches)if(q.box().overlaps(old.box())&&q.intersects(old))return false;
            patches.push_back(q);
        }
        for(size_t i=0;i<free_count;i++){
            auto delta=vars[i].xy-vars[i].start;
            if(!norm2(delta))continue;
            if(!vars[i].movable||!(norm2(delta)<=cap*cap+1.e-10))return false;
            fit.peak=std::max(fit.peak,std::sqrt(norm2(delta)));
            if(parts[i]==p.b){
                ++fit.right;
                delta=UV{p.relative.c*delta.x+p.relative.s*delta.y,p.relative.c*delta.y-p.relative.s*delta.x};
            }else ++fit.left;
            fit.shifts.push_back({ids[i],parts[i],delta});
        }
        fit.affected=int(incident.size());
        return !fit.shifts.empty();
    }
};
} // namespace gc
