#pragma once
#include "seams.hpp"

namespace gc {
namespace plane {
// The common case is two non-overlapping UV islands. Compress full grid
// squares into runs; retain the exact half for every three-corner cell.
struct Box {
    double x0=1.e12,y0=1.e12,x1=-1.e12,y1=-1.e12;
    void add(UV q){
        x0=std::min(x0,q.x);x1=std::max(x1,q.x);y0=std::min(y0,q.y);y1=std::max(y1,q.y);
    }
    void include(const Box &b){x0=std::min(x0,b.x0);x1=std::max(x1,b.x1);y0=std::min(y0,b.y0);y1=std::max(y1,b.y1);}
    double center(bool y)const{return y?y0+y1:x0+x1;}
    double area()const{return (x1-x0)*(y1-y0);}
    bool overlaps(const Box &b)const{
        constexpr double tol=1.e-7;
        return x0<b.x1-tol&&y0<b.y1-tol&&b.x0<x1-tol&&b.y0<y1-tol;
    }
    Box moved(Pose t)const{
        UV p=t.apply({(x0+x1)*.5,(y0+y1)*.5});
        double a=(x1-x0)*.5,b=(y1-y0)*.5;
        double x=std::abs(t.c)*a+std::abs(t.s)*b,y=std::abs(t.s)*a+std::abs(t.c)*b;
        return {p.x-x,p.y-y,p.x+x,p.y+y};
    }
};
struct Polygon {
    UV p[4];int n=0;
    Box box()const{Box b;for(int k=0;k<n;k++)b.add(p[k]);return b;}
    Polygon moved(Pose t)const{auto q=*this;for(int i=0;i<n;i++)q.p[i]=t.apply(p[i]);return q;}
    // Counter-clockwise. Shared edges and vertices are legal. A positive
    // interior overlap prevents a single-valued parameterization.
    bool separated(const Polygon &b)const{
        for(int i=0;i<n;++i){
            UV a=p[i],e=p[(i+1)%n]-a;
            double tol=1.e-7*std::max(std::abs(e.x),std::abs(e.y));
            bool outside=true;
            for(int j=0;j<b.n;j++)if(det(e,b.p[j]-a)>tol){outside=false;break;}
            if(outside)return true;
        }
        return false;
    }
    bool intersects(const Polygon &b)const{return !separated(b)&&!b.separated(*this);}
};
struct Run {
    int x0,x1,y,step,missing;
    Box bounds()const{return {double(x0),double(y),double(x1),double(y+step)};}
    Polygon polygon()const{
        Polygon p;
        for(int k:{0,1,3,2})if(k!=missing)p.p[p.n++]={double(k&1?x1:x0),double(y+(k/2)*step)};
        return p;
    }
};
struct Tree {
    struct Node {
        Box box;
        int begin,end,left=-1,right=-1;
    };
    vector<Run> runs;
    vector<Node> nodes;
    int build(int lo,int hi){
        int id=int(nodes.size());
        Box b;for(int i=lo;i<hi;i++)b.include(runs[i].bounds());
        nodes.push_back({b,lo,hi});
        if(hi-lo>8){
            bool y=b.y1-b.y0>b.x1-b.x0;
            int mid=(lo+hi)/2;
            std::nth_element(runs.begin()+lo,runs.begin()+mid,runs.begin()+hi,[=](const auto &a,const auto &d){
                return a.bounds().center(y)<d.bounds().center(y);
            });
            int first=build(lo,mid),second=build(mid,hi);
            nodes[id].left=first;nodes[id].right=second;
        }
        return id;
    }
    void finish(){check(!runs.empty(),"empty island");nodes.reserve(1+runs.size()/2);build(0,int(runs.size()));}
    const Box &box()const{return nodes.front().box;}
    bool test(const Polygon &other,const Box &b,int i=0)const{
        auto &a=nodes[i];if(!a.box.overlaps(b))return false;
        if(a.left>=0)return test(other,b,a.left)||test(other,b,a.right);
        for(int j=a.begin;j<a.end;j++)
            if(runs[j].bounds().overlaps(b)&&runs[j].polygon().intersects(other))return true;
        return false;
    }
    bool collides(const Polygon &q)const{return test(q,q.box());}
    bool intersects(const Tree &other,Pose t,int i=0,int j=0)const{
        auto &a=nodes[i],&b=other.nodes[j];
        if(!a.box.overlaps(b.box.moved(t)))return false;
        if(a.left>=0&&(b.left<0||a.box.area()>=b.box.area()))
            return intersects(other,t,a.left,j)||intersects(other,t,a.right,j);
        if(b.left>=0)return intersects(other,t,i,b.left)||intersects(other,t,i,b.right);
        for(int l=b.begin;l<b.end;++l){
            auto q=other.runs[l].polygon().moved(t);
            if(test(q,q.box(),i))return true;
        }
        return false;
    }
};
// All native grids have local integer coordinates, even when the packed
// horizontal offset is beyond the precise range of a float.
inline vector<Tree> build(const OutputMesh &sheet,const Coast &coast,int threads){
    vector<Tree> trees(coast.parts.size());
    check(coast.labels.size()==sheet.m.nf,"wrong component file");
    parallel(threads,sheet.sections.size(),[&](size_t k){
        auto &s=sheet.sections[k];if(s.f0==s.f1)return;
        struct Unit {
            int island;
            uint16_t x,y;
            int miss;
            bool operator<(const Unit &q)const{return std::tie(island,y,x)<std::tie(q.island,q.y,q.x);}
        };
        vector<Unit> cells;cells.reserve(s.f1-s.f0);
        for(size_t i=s.f0;i<s.f1;i++){
            auto v=sheet.m.faces+i*3;
            auto a=sheet.coord(v[0]),b=sheet.coord(v[1]),c=sheet.coord(v[2]);
            double x=std::min({a.x,b.x,c.x}),y=std::min({a.y,b.y,c.y});
            int miss=6-int((a.x+b.x+c.x-3*x+2*(a.y+b.y+c.y-3*y))/s.step);
            double ix=(x-s.offset)/s.step,iy=y/s.step;
            if(unsigned(miss)>3||ix<0||iy<0||ix>65535||iy>65535||coast.parts.at(coast.labels[i]).section!=int(k))
                throw std::runtime_error("corrupt island geometry");
            cells.push_back({coast.labels[i],uint16_t(ix),uint16_t(iy),miss});
        }
        std::sort(cells.begin(),cells.end());
        for(size_t i=0;i<cells.size();i++){
            auto &c=cells[i];auto &tree=trees[c.island];
            int h=s.step,x=c.x*h,y=c.y*h,miss=c.miss;
            if(i+1<cells.size()&&!(c<cells[i+1])){
                if(miss+cells[i+1].miss!=3)throw std::runtime_error("overlapping half-cells");
                miss=-1;i++;
            }
            auto &v=tree.runs;
            if(miss<0&&!v.empty()&&v.back().missing<0&&v.back().y==y&&v.back().x1==x)v.back().x1+=h;
            else v.push_back({x,x+h,y,h,miss});
            if(i+1==cells.size()||cells[i+1].island!=c.island)tree.finish();
        }
    });
    size_t runs=0;
    for(auto &t:trees){check(!t.nodes.empty(),"unrepresented island");runs+=t.runs.size();}
    std::cout<<"indexed "<<runs<<" planar spans for "<<trees.size()<<" islands at "<<seconds()<<" s"<<std::endl;
    return trees;
}
} // namespace plane
} // namespace gc
