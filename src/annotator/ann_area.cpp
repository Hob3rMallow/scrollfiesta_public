#include "ann_area.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace ann {
static double cross(AreaPoint a, AreaPoint b, AreaPoint c)
{ return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x); }
static double signed_area(const AreaPolygon &p)
{
    double a=0;
    if(p.size()<3)return 0;
    for(size_t i=1;i+1<p.size();++i)a+=cross(p[0],p[i],p[i+1]);
    return a*.5;
}
double area_pixels(const AreaPolygon &p) { return std::fabs(signed_area(p)); }
Box area_bounds(const AreaPolygon &p)
{
    if(p.empty())return {};
    double x=p[0].x,y=p[0].y,X=x,Y=y;
    for(const auto &v:p){x=std::min(x,v.x);y=std::min(y,v.y);X=std::max(X,v.x);Y=std::max(Y,v.y);}
    return {(int)std::floor(x),(int)std::floor(y),(int)std::ceil(X),(int)std::ceil(Y)};
}
static bool on_segment(AreaPoint a,AreaPoint b,AreaPoint q)
{
    return std::fabs(cross(a,b,q))<=1e-8 && q.x>=std::min(a.x,b.x)-1e-8 && q.x<=std::max(a.x,b.x)+1e-8
        && q.y>=std::min(a.y,b.y)-1e-8 && q.y<=std::max(a.y,b.y)+1e-8;
}
bool area_contains(const AreaPolygon &p,AreaPoint q)
{
    bool inside=false;
    for(size_t i=0,j=p.empty()?0:p.size()-1;i<p.size();j=i++) {
        const auto a=p[j],b=p[i];
        if(on_segment(a,b,q))return true;
        if((a.y>q.y)!=(b.y>q.y) && q.x<(b.x-a.x)*(q.y-a.y)/(b.y-a.y)+a.x)inside=!inside;
    }
    return inside;
}
static bool segments_cross(AreaPoint a,AreaPoint b,AreaPoint c,AreaPoint d)
{
    const double ab1=cross(a,b,c),ab2=cross(a,b,d),cd1=cross(c,d,a),cd2=cross(c,d,b);
    if(((ab1>0&&ab2<0)||(ab1<0&&ab2>0))&&((cd1>0&&cd2<0)||(cd1<0&&cd2>0)))return true;
    return on_segment(a,b,c)||on_segment(a,b,d)||on_segment(c,d,a)||on_segment(c,d,b);
}
bool area_valid(const AreaPolygon &p,int width,int height,std::string &why)
{
    why.clear();
    if(p.size()<3){why="Add at least three corners";return false;}
    if(p.size()>256){why="Use at most 256 corners";return false;}
    for(size_t i=0;i<p.size();++i) {
        auto a=p[i],b=p[(i+1)%p.size()],c=p[(i+2)%p.size()];
        if(!std::isfinite(a.x)||!std::isfinite(a.y)||a.x<0||a.y<0||a.x>width||a.y>height){why="Keep every corner on the image";return false;}
        if(std::hypot(a.x-b.x,a.y-b.y)<1e-6){why="Remove duplicate corners";return false;}
        if(std::fabs(cross(a,b,c))<1e-8 && (a.x-b.x)*(c.x-b.x)+(a.y-b.y)*(c.y-b.y)>0){why="The perimeter doubles back";return false;}
        for(size_t j=i+1;j<p.size();++j) {
            if(j==i+1||(i==0&&j==p.size()-1))continue;
            if(segments_cross(a,b,p[j],p[(j+1)%p.size()])){why="The perimeter crosses or touches itself";return false;}
        }
    }
    if(area_pixels(p)<1){why="The area is empty or smaller than one pixel";return false;}
    return true;
}
std::vector<AreaSpan> area_spans(const AreaPolygon &p,int width,int height)
{
    std::vector<AreaSpan> out;
    if(p.size()<3)return out;
    const Box box=area_bounds(p);
    std::vector<double> xs;
    for(int y=std::max(0,box.y0);y<std::min(height,box.y1);++y) {
        const double yy=y+.5;xs.clear();
        for(size_t i=0,j=p.size()-1;i<p.size();j=i++) {
            const auto a=p[j],b=p[i];
            if((a.y>yy)!=(b.y>yy))xs.push_back(a.x+(yy-a.y)*(b.x-a.x)/(b.y-a.y));
        }
        std::sort(xs.begin(),xs.end());
        for(size_t i=0;i+1<xs.size();i+=2) {
            int x=std::max(0,(int)std::ceil(xs[i]-.5)),X=std::min(width,(int)std::ceil(xs[i+1]-.5));
            if(X>x)out.push_back({y,x,X});
        }
    }
    return out;
}
static AreaPolygon halfplane(const AreaPolygon &p,int axis,double value,bool above)
{
    AreaPolygon out;
    if(p.empty())return out;
    auto coord=[&](AreaPoint q){return axis?q.y:q.x;};
    auto inside=[&](AreaPoint q){return above?coord(q)>=value:coord(q)<=value;};
    AreaPoint a=p.back();bool ai=inside(a);
    for(auto b:p) {
        bool bi=inside(b);
        if(ai!=bi){double t=(value-coord(a))/(coord(b)-coord(a));out.push_back({a.x+t*(b.x-a.x),a.y+t*(b.y-a.y)});}
        if(bi)out.push_back(b);
        a=b;ai=bi;
    }
    return out;
}
AreaPolygon area_clip(const AreaPolygon &p,const Box &b)
{
    return halfplane(halfplane(halfplane(halfplane(p,0,b.x0,true),0,b.x1,false),1,b.y0,true),1,b.y1,false);
}
static std::vector<AreaPolygon> triangles(AreaPolygon p)
{
    std::vector<AreaPolygon> out;
    if(signed_area(p)<0)std::reverse(p.begin(),p.end());
    while(p.size()>3) {
        bool cut=false;
        for(size_t i=0;i<p.size();++i) {
            size_t a=(i+p.size()-1)%p.size(),b=(i+1)%p.size();
            double c=cross(p[a],p[i],p[b]);
            if(std::fabs(c)<1e-8){p.erase(p.begin()+i);cut=true;break;}
            if(c<0)continue;
            bool occupied=false;
            for(size_t j=0;j<p.size();++j)if(j!=a&&j!=i&&j!=b)
                if(cross(p[a],p[i],p[j])>=-1e-8&&cross(p[i],p[b],p[j])>=-1e-8&&cross(p[b],p[a],p[j])>=-1e-8){occupied=true;break;}
            if(occupied)continue;
            out.push_back({p[a],p[i],p[b]});p.erase(p.begin()+i);cut=true;break;
        }
        if(!cut)return {}; // invalid input: fail closed
    }
    if(p.size()==3&&area_pixels(p)>1e-8)out.push_back(p);
    return out;
}
std::vector<AreaPolygon> area_to_crop(const AreaPolygon &p,const std::vector<Turn> &turns)
{
    struct Part {AreaPolygon p;bool fx=false,fy=false;double bx=0,by=0;};
    std::vector<Part> todo;for(auto q:triangles(p))todo.push_back({std::move(q)});
    // Keep the partitions in ORIGINAL coordinates. turn_point tests original
    // membership and the last applicable declaration wins independently per axis.
    for(const auto &t:turns) {
        std::vector<Part> next;
        for(const auto &part:todo) {
            const auto &q=part.p;
            auto keep=[&](AreaPolygon polygon){if(area_pixels(polygon)>1e-8){auto s=part;s.p=std::move(polygon);next.push_back(std::move(s));}};
            auto in=area_clip(q,{t.x0,t.y0,t.x1,t.y1});
            if(area_pixels(in)>1e-8) {
                auto s=part;s.p=std::move(in);
                if(t.t==TURN_FLIP_LR||t.t==TURN_ROT180){s.fx=true;s.bx=t.x0+t.x1;}
                if(t.t==TURN_FLIP_UD||t.t==TURN_ROT180){s.fy=true;s.by=t.y0+t.y1;}
                next.push_back(std::move(s));
            }
            keep(halfplane(q,1,t.y0,false));keep(halfplane(q,1,t.y1,true));
            auto mid=halfplane(halfplane(q,1,t.y0,true),1,t.y1,false);
            keep(halfplane(mid,0,t.x0,false));keep(halfplane(mid,0,t.x1,true));
        }
        todo.swap(next);
    }
    std::vector<AreaPolygon> out;
    for(auto &s:todo){for(auto &v:s.p){if(s.fx)v.x=s.bx-v.x;if(s.fy)v.y=s.by-v.y;}out.push_back(std::move(s.p));}
    return out;
}
int area_selftest()
{
    int fails=0;std::string why;
    const AreaPolygon p{{1,1},{9,1},{9,3},{3,3},{3,9},{1,9}}; // concave L: 28 pixels, 64-pixel box
    fails+=!area_valid(p,20,20,why)||std::fabs(area_pixels(p)-28)>1e-9;
    fails+=area_contains(p,{5,5})||!area_contains(p,{2,5});
    fails+=area_valid({{0,0},{10,10},{0,10},{10,0}},20,20,why);
    fails+=area_valid({{0,0},{10,0},{5,0},{5,10}},20,20,why);
    fails+=area_valid({{0,0},{10,0},{10,0},{0,10}},20,20,why);
    fails+=area_valid({{0,0},{10,0},{0,std::numeric_limits<double>::quiet_NaN()}},20,20,why);
    const std::vector<std::vector<Turn>> cases={{{2,0,8,8,TURN_FLIP_LR,1}},{{2,0,8,8,TURN_FLIP_UD,1}},
        {{2,0,8,8,TURN_ROT180,1}},{{2,0,8,8,TURN_FLIP_LR,1},{0,2,10,10,TURN_FLIP_UD,2}}};
    for(const auto &ts:cases) {
        auto parts=area_to_crop(p,ts);double area=0;
        std::vector<int> a(400,0),b(400,0);
        for(auto s:area_spans(p,20,20))for(int x=s.x0;x<s.x1;++x){int X=x,Y=s.y;turn_point(ts,X,Y);a[(size_t)Y*20+X]++;}
        for(auto &q:parts){area+=area_pixels(q);for(auto s:area_spans(q,20,20))for(int x=s.x0;x<s.x1;++x)b[(size_t)s.y*20+x]++;}
        fails+=std::fabs(area-28)>1e-8||a!=b;
    }
    /* Analytic cap boundaries: 2 cm square at 10 um/px, plus an over-limit sliver. */
    fails+=std::fabs(area_pixels({{0,0},{2000,0},{2000,2000},{0,2000}})*1e-6-4)>1e-9;
    fails+=area_pixels({{0,0},{2001,0},{2001,2000},{0,2000}})*1e-6<=4;
    std::fprintf(stderr,"  ann_area selftest: %s (%d failures)\n",fails?"FAIL":"ok",fails);return fails;
}
}
