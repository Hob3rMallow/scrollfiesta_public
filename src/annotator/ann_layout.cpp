#include "ann_layout.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>

namespace ann {
static bool contains(const Box &b, double x, double y)
{ return b.x0 <= x && x < b.x1 && b.y0 <= y && y < b.y1; }

void LayoutPart::to_display(double &x, double &y) const
{
    double u=x-source.x0,v=y-source.y0,w=source.x1-source.x0,h=source.y1-source.y0;
    switch(rotation) {
    case 90: x=h-v;y=u;break;
    case 180: x=w-u;y=h-v;break;
    case 270: x=v;y=w-u;break;
    default: x=u;y=v;break;
    }
    x+=destination.x0;y+=destination.y0;
}

void LayoutPart::to_source(double &x, double &y) const
{
    double u=x-destination.x0,v=y-destination.y0,w=source.x1-source.x0,h=source.y1-source.y0;
    switch(rotation) {
    case 90: x=v;y=h-u;break;
    case 180: x=w-u;y=h-v;break;
    case 270: x=w-v;y=u;break;
    default: x=u;y=v;break;
    }
    x+=source.x0;y+=source.y0;
}

Box LayoutPart::display_box(const Box &b) const
{
    double x0=b.x0,y0=b.y0,x1=b.x1,y1=b.y1;
    to_display(x0,y0);to_display(x1,y1);
    return {(int)std::lround(std::min(x0,x1)),(int)std::lround(std::min(y0,y1)),
            (int)std::lround(std::max(x0,x1)),(int)std::lround(std::max(y0,y1))};
}

bool LineLayout::build(const std::vector<LayoutInput> &input, bool reverse)
{
    clear();
    struct Group { std::string key; LayoutPart part; };
    std::vector<Group> groups;
    std::map<std::string, int> ids;
    for (const auto &p : input) {
        if (p.source.x0 < 0 || p.source.y0 < 0 || p.source.x1 <= p.source.x0 || p.source.y1 <= p.source.y0 ||
            (p.rotation!=0 && p.rotation!=90 && p.rotation!=180 && p.rotation!=270)) return false;
        auto found = ids.find(p.group);
        if (found == ids.end()) {
            ids[p.group] = (int)groups.size(); groups.push_back({p.group,{p.source,{},-1,p.rotation}});
        } else {
            auto &g=groups[(size_t)found->second];
            if(g.part.rotation!=p.rotation)return false;
            Box &b = g.part.source;
            b = {std::min(b.x0,p.source.x0),std::min(b.y0,p.source.y0),std::max(b.x1,p.source.x1),std::max(b.y1,p.source.y1)};
        }
    }
    std::stable_sort(groups.begin(),groups.end(),[](const Group &a,const Group &b) {
        return (int64_t)a.part.source.x0+a.part.source.x1 < (int64_t)b.part.source.x0+b.part.source.x1;
    });
    for (const auto &g : groups) {
        const auto &b=g.part.source;
        height=std::max(height,g.part.rotation%180?b.x1-b.x0:b.y1-b.y0);
    }
    int64_t cursor = 0;
    ids.clear();
    for (auto &g : groups) {
        const auto &b=g.part.source;
        int w=b.x1-b.x0,h=b.y1-b.y0;
        if(g.part.rotation%180)std::swap(w,h);
        if (cursor + w > std::numeric_limits<int>::max()/2) { clear(); return false; }
        int y=reverse?height-h:0;
        g.part.destination={(int)cursor,y,(int)cursor+w,y+h};
        ids[g.key]=(int)ids.size();
        cursor += (int64_t)w+48;
    }
    width=groups.empty()?0:(int)(cursor-48);
    for (const auto &p : input) {
        int id=ids.at(p.group);const auto &g=groups[(size_t)id];
        parts.push_back({p.source,g.part.display_box(p.source),id,p.rotation});
    }
    return true;
}

int LineLayout::source_part(double x,double y) const
{ for (size_t i=0;i<parts.size();i++) if(contains(parts[i].source,x,y)) return (int)i; return -1; }
int LineLayout::display_part(double x,double y) const
{ for (size_t i=0;i<parts.size();i++) if(contains(parts[i].destination,x,y)) return (int)i; return -1; }
bool LineLayout::same_group(double ax,double ay,double bx,double by) const
{
    if(empty())return true;
    int a=source_part(ax,ay),b=source_part(bx,by);
    return a>=0 && b>=0 && parts[(size_t)a].group==parts[(size_t)b].group;
}
bool LineLayout::to_source(double &x,double &y,bool nearest) const
{
    if(empty())return true;
    int i=display_part(x,y);
    if(i<0 && nearest) {
        double best=std::numeric_limits<double>::max();
        for(size_t k=0;k<parts.size();k++) {
            const Box &b=parts[k].destination;
            double dx=std::max({(double)b.x0-x,0.0,x-b.x1}),dy=std::max({(double)b.y0-y,0.0,y-b.y1});
            double d=dx*dx+dy*dy;if(d<best){best=d;i=(int)k;}
        }
    }
    if(i<0){x=y=-1;return false;}
    parts[(size_t)i].to_source(x,y);return true;
}
void LineLayout::to_display(double &x,double &y) const
{
    if(empty())return;
    int i=source_part(x,y);
    if(i<0) { // Box margins and perimeter vertices use the nearest fragment's transform.
        double best=std::numeric_limits<double>::max();
        for(size_t k=0;k<parts.size();k++) {
            const Box &b=parts[k].source;
            double dx=std::max({(double)b.x0-x,0.0,x-b.x1}),dy=std::max({(double)b.y0-y,0.0,y-b.y1});
            double d=dx*dx+dy*dy;if(d<best){best=d;i=(int)k;}
        }
    }
    parts[(size_t)i].to_display(x,y);
}
std::vector<Box> LineLayout::display_boxes(const Box &b) const
{
    if(empty())return {b};
    std::vector<Box> out;
    for(const auto &p:parts) {
        Box c{std::max(b.x0,p.source.x0),std::max(b.y0,p.source.y0),std::min(b.x1,p.source.x1),std::min(b.y1,p.source.y1)};
        if(c.x0>=c.x1||c.y0>=c.y1)continue;
        out.push_back(p.display_box(c));
    }
    return out;
}

int layout_selftest()
{
    int fails=0;
    std::vector<LayoutInput> input={{{0,0,80,40},"old"},{{70,40,170,140},"closeup"},{{180,0,200,30},"small"}};
    for(bool reverse:{false,true}) {
        LineLayout l;fails+=!l.build(input,reverse);fails+=l.width!=296||l.height!=100;
        for(const auto &p:l.parts) {
            fails+=reverse?p.destination.y1!=l.height:p.destination.y0!=0;
            for(double f:{0.01,0.5,0.99}) {
                double x=p.source.x0+f*(p.source.x1-p.source.x0),y=p.source.y0+f*(p.source.y1-p.source.y0),a=x,b=y;
                l.to_display(a,b);fails+=!l.to_source(a,b);fails+=std::abs(a-x)>1e-8||std::abs(b-y)>1e-8;
            }
        }
        double x=90,y=50;fails+=l.to_source(x,y); // separating gap, never another chart's source pixels
        auto boxes=l.display_boxes({0,0,200,140});fails+=boxes.size()!=3;
    }
    LineLayout split;fails+=!split.build({{{0,0,20,20},"same"},{{0,30,20,50},"same"},{{30,0,60,50},"other"}},false);
    fails+=split.parts[0].group!=split.parts[1].group||split.parts[0].destination.y0!=0||split.parts[1].destination.y0!=30;
    for(int rotation:{0,90,180,270})for(bool reverse:{false,true}) {
        LineLayout l;
        fails+=!l.build({{{10,20,13,25},"chart",rotation},{{13,20,17,25},"chart",rotation},
                        {{30,0,32,4},"neighbor",0}},reverse);
        int w=rotation%180?5:7,h=rotation%180?7:5;
        fails+=l.width!=w+48+2 || l.height!=h || l.parts[2].destination.x0!=w+48;
        for(int y=0;y<5;y++)for(int x=0;x<7;x++) {
            double u=x+10.5,v=y+20.5;l.to_display(u,v);
            int ex=rotation==90?4-y:rotation==180?6-x:rotation==270?y:x;
            int ey=rotation==90?x:rotation==180?4-y:rotation==270?6-x:y;
            fails+=u!=ex+.5 || v!=ey+.5;
            fails+=!l.to_source(u,v) || u!=x+10.5 || v!=y+20.5;
        }
        auto boxes=l.display_boxes({10,20,17,25});
        fails+=boxes.size()!=2;
        double gap_x=w+10,gap_y=1;
        fails+=l.to_source(gap_x,gap_y);
    }
    std::fprintf(stderr,"[selftest] aligned line layout: %s (%d failures)\n",fails?"FAIL":"PASS",fails);
    return fails;
}
}
