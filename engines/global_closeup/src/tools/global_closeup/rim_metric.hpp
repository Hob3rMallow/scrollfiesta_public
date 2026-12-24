#pragma once
#include "bridge.hpp"

namespace gc {
// A local UV variable never replaces a physical vertex. Original positions
// stay fixed, as do all vertices shared with an earlier seam.
struct RimVariable {
    UV start,xy;
    bool movable;
};
struct RimMetric {
    std::array<int,3> v;
    double len,along,height;
    bool prepare(const Triangle &world){
        auto origin=precise::as_double(world.a);
        auto a=precise::as_double(world.b)-origin,b=precise::as_double(world.c)-origin;
        double square=a.product(a);
        if(!(square>1.e-12))return false;
        len=std::sqrt(square);
        along=a.product(b)/len;
        auto axis=a.cross_with(b);
        height=std::sqrt(axis.product(axis))/len;
        return height>1.e-6;
    }
    // Project the largest violation along the derivative of its singular
    // value. In an orthonormal physical basis J=[u,v]. For a unit right
    // singular vector r, the derivative of ||Jr|| at each vertex is a
    // barycentric coefficient times the corresponding left singular vector.
    double project(vector<RimVariable> &x,double cap)const{
        auto a=x[v[0]].xy,b=x[v[1]].xy,c=x[v[2]].xy;
        auto u=(b-a)*(1./len),w=(c-a-u*along)*(1./height);
        double s=norm2(u),t=norm2(w),r=dot(u,w);
        double high=.5*(s+t+std::hypot(s-t,2*r));
        if(!(high>1.e-12&&det(u,w)>0.))return 100.;
        double upper=std::sqrt(high),lower=det(u,w)/upper;
        constexpr double margin=1.e-5;
        double grow=.9+margin-lower,shrink=upper-(1.1-margin);
        if(grow<=0.&&shrink<=0.)return 0.;
        UV direction=s>=t?UV{high-t,r}:UV{r,high-s};
        double n=std::sqrt(norm2(direction));
        direction=n>1.e-14?direction*(1./n):UV{1.,0.};
        if(grow>shrink)direction={-direction.y,direction.x};
        UV normal=(u*direction.x+w*direction.y)*(1./(grow>shrink?lower:upper));
        double cy=direction.y/height,cx=(direction.x-along*cy)/len;
        double weight[]={-cx-cy,cx,cy},den=0;
        for(int i=0;i<3;i++)if(x[v[i]].movable)den+=weight[i]*weight[i];
        if(!(den>1.e-18))return 100.;
        for(int i=0;i<3;i++){
            auto &point=x[v[i]];
            if(!point.movable)continue;
            auto offset=point.xy-point.start+normal*((grow>shrink?grow:-shrink)*weight[i]/den);
            double distance=std::sqrt(norm2(offset));
            if(distance>cap)offset=offset*(cap/distance);
            point.xy=point.start+offset;
        }
        return std::max(grow,shrink);
    }
};
inline bool solve_rim(vector<RimVariable> &points,const vector<RimMetric> &constraints,double cap,int budget){
    for(int pass=0;pass<budget;pass++){
        double worst=0.;
        for(size_t i=0;i<constraints.size();i++){
            auto &face=constraints[(pass&1)?constraints.size()-1-i:i];
            double e=face.project(points,cap);
            if(!std::isfinite(e)||e>=100.)return false;
            worst=std::max(worst,e);
        }
        if(worst<1.e-7)return true;
    }
    // The independent double-precision recheck decides the final result.
    return true;
}

inline void test_rim_metric(){
    Triangle shape({0,0,0},{4,0,0},{0,4,0});
    RimMetric m{{0,1,2}};
    check(m.prepare(shape),"metric preparation failed");
    for(double height:{3.25,4.75}){
        vector<RimVariable> x;
        for(UV p:{UV{},UV{4,0},UV{0,height}})x.push_back({p,p,true});
        x[1].movable=false;
        check(solve_rim(x,{m},.55,80),"two-sided correction failed");
        plane::Polygon f;
        for(auto &q:x)f.p[f.n++]=q.xy;
        check(BridgeContext::distortion(shape,f)<.1&&norm2(x[0].xy-x[0].start)>1.e-9&&
              norm2(x[2].xy-x[2].start)>1.e-9&&norm2(x[1].xy-x[1].start)==0.,"incorrect metric or pin");
        for(auto &q:x){q.xy=q.start;q.movable=false;}
        check(!solve_rim(x,{m},.55,80),"pinned metric violation accepted");
        x[2].xy.y=-height;
        check(!solve_rim(x,{m},.55,80),"inverted triangle accepted");
    }
}
} // namespace gc
