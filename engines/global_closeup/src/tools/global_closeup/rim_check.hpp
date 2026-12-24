#pragma once
#include "rim_metric.hpp"
#include "separate.hpp"
#include <map>
#include <set>

namespace gc {
// Remove just the original triangles touched by a displacement from the
// query. The other half of a full cell remains an obstacle. A bit names
// the omitted corner of one counter-clockwise half-cell.
struct RimHoles {
    std::map<std::pair<int,int>,int> cells;
    void erase(plane::Polygon original,int step){
        auto b=original.box();
        int x=int(std::round(b.x0)),y=int(std::round(b.y0));
        int miss=6;
        for(int i=0;i<3;i++){
            auto p=original.p[i];
            miss-=int(std::round((p.x-x+2*(p.y-y))/step));
        }
        check(miss>=0&&miss<4&&std::abs(b.x1-x-step)<1.e-6&&std::abs(b.y1-y-step)<1.e-6,
              "irregular input triangle");
        auto &mask=cells[{x,y}];
        check(!mask||mask==(1<<(3-miss)),"duplicated displaced input");
        mask|=1<<miss;
    }
    bool hit(const plane::Tree &t,const plane::Polygon &q,plane::Box b,int k=0)const{
        auto &node=t.nodes.at(k);
        if(!node.box.overlaps(b))return false;
        if(node.left>=0)return hit(t,q,b,node.left)||hit(t,q,b,node.right);
        for(int i=node.begin;i<node.end;i++){
            auto &r=t.runs[i];
            if(!r.bounds().overlaps(b)||!r.polygon().intersects(q))continue;
            int h=r.step;
            int lo=std::max(r.x0,r.x0+h*int(std::floor((b.x0-r.x0)/h)));
            for(int x=lo;x<r.x1&&x<b.x1;x+=h){
                auto it=cells.find({x,r.y});
                int skip=it==cells.end()?0:it->second;
                int miss=r.missing;
                if(skip){
                    if(miss>=0){
                        check(skip==(1<<miss),"changed half-cell index");
                        continue;
                    }
                    if(skip==9||skip==6)continue;
                    int j=0;while(!(skip&(1<<j)))j++;
                    miss=3-j;
                }
                if(plane::Run{x,x+h,r.y,h,miss}.polygon().intersects(q))return true;
            }
        }
        return false;
    }
};

struct RimReview {
    struct Move {int vertex,part;UV offset;u32 corner=UINT32_MAX;};
    struct Star {int face,next;};
    vector<vector<Move>> per_pose;
    vector<int> head;
    vector<Star> records;
    void load_moves(const fs::path &folder,const OutputMesh &sheet,const Coast &coast,int n){
        per_pose.resize(n);
        head.assign(sheet.m.nv,-2);
        std::ifstream f(folder/"rim_moves.csv");string line;
        check(bool(std::getline(f,line))&&line=="index,vertex,island,dx,dy","missing displacement list");
        while(std::getline(f,line)){
            std::replace(line.begin(),line.end(),',',' ');
            std::istringstream in(line);int pose;Move s;
            check(bool(in>>pose>>s.vertex>>s.part>>s.offset.x>>s.offset.y)&&
                  norm2(s.offset)>0&&norm2(s.offset)<=.65*.65+1.e-10,"invalid displacement");
            head.at(s.vertex)=-1;
            per_pose.at(pose).push_back(s);
        }
        check(f.eof(),"failed displacement read");
        for(auto &v:per_pose)check(!v.empty(),"missing trial movement");
        for(size_t j=0;j<coast.labels.size();j++)for(int k=0;k<3;k++){
            int &next=head[sheet.m.faces[3*j+k]];
            if(next==-2)continue;
            if(records.size()>=INT32_MAX)throw std::runtime_error("oversized displacement table");
            records.push_back({int(j),next});
            next=int(records.size()-1);
        }
    }
    // This pass runs on the *selected* edge-connected cut. Every changed
    // triangle including the new bridges competes against all other changed
    // triangles and both stationary portions of the landing page.
    bool clear(int pose,const Proposal &p,int donor,const OutputMesh &data,const Coast &c,
               const vector<EdgeMatch> &matches,const vector<uint8_t> &pins,
               const plane::Tree &receiver,const plane::Tree &carried,const vector<int> &transfer,
               const vector<NeighbourShape> &neighbours,const vector<plane::Polygon> &seams){
        std::map<int,UV> delta;
        std::set<std::pair<int,int>> changed;
        std::map<int,int> endpoints;
        for(auto &link:p.links){
            auto &m=matches.at(link.match);
            for(int e:{m.first,m.second}){
                auto &edge=c.boundary[e];
                endpoints[edge.u]=endpoints[edge.v]=edge.component;
            }
        }
        for(auto &s:per_pose.at(pose)){
            check((s.part==p.a||s.part==p.b)&&endpoints.count(s.vertex)&&endpoints.at(s.vertex)==s.part&&
                  !pins.at(s.vertex)&&delta.emplace(s.vertex,s.offset).second,"invalid motion of seam endpoint");
            bool found=false;
            for(int k=head.at(s.vertex);k>=0;k=records[k].next){
                int j=records[k].face;
                check(c.labels[j]==s.part,"shared endpoint moved");
                if(s.part==donor&&!std::binary_search(transfer.begin(),transfer.end(),j))continue;
                found=true;changed.insert({s.part,j});
                for(size_t at=size_t(j)*3;at<size_t(j)*3+3;at++)if(data.m.faces[at]==s.vertex){
                    check(at<UINT32_MAX,"rim corner overflow");
                    s.corner=u32(at);
                }
            }
            if(!found||s.corner==UINT32_MAX)return false;
        }
        Pose into=donor==p.b?inverse(p.relative):p.relative;
        auto back=inverse(into);
        auto xy=[&](int v,int k){return data.coord(v)-UV{data.sections[c.parts[k].section].offset,0};};
        vector<plane::Polygon> patches;
        RimHoles fixed,loose;
        auto append=[&](Face f,int part){
            plane::Polygon original,q;
            for(int v:{f.a,f.b,f.c}){
                int i=part<0?endpoints.at(v):part;
                auto point=xy(v,i);
                original.p[original.n++]=point;
                auto moved=point+delta[v];
                q.p[q.n++]=i==donor?moved:into.apply(moved);
            }
            if(part>=0)(part==donor?loose:fixed).erase(original,data.sections[c.parts[part].section].step);
            if(!(BridgeContext::distortion(face_geometry(data,f),q)<=.09999999))return false;
            for(auto &other:patches)if(q.box().overlaps(other.box())&&q.intersects(other))return false;
            patches.push_back(q);
            return true;
        };
        for(auto [piece,j]:changed){
            auto v=data.m.faces+size_t(j)*3;
            if(!append({v[0],v[1],v[2]},piece))return false;
        }
        for(auto &link:p.links)for(auto f:{link.first,link.second})if(!append(f,-1))return false;
        for(auto &q:patches){
            auto a=q.moved(back);
            if(fixed.hit(receiver,a,a.box())||loose.hit(carried,q,q.box()))return false;
            for(auto &other:neighbours)if(other.shape->collides(q.moved(inverse(other.transform))))return false;
            for(auto &s:seams)if(s.intersects(q))return false;
        }
        return true;
    }
};

inline void test_rim_holes(){
    plane::Tree t;t.runs.push_back({0,12,0,4,-1});t.finish();
    RimHoles holes;
    auto a=plane::Run{4,8,0,4,2}.polygon(),b=plane::Run{4,8,0,4,1}.polygon();
    auto neighbour=plane::Run{8,12,0,4,-1}.polygon();
    check(holes.hit(t,a,a.box()),"occupied half missing");
    holes.erase(a,4);
    check(!holes.hit(t,a,a.box())&&holes.hit(t,b,b.box()),"wrong side removed");
    holes.erase(b,4);
    check(!holes.hit(t,b,b.box())&&holes.hit(t,neighbour,neighbour.box()),"removed a neighbour");
}
} // namespace gc
