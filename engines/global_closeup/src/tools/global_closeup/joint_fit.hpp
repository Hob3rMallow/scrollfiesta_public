#pragma once
#include "bridge.hpp"

namespace gc {
// With one UV edge fixed, the physical-to-flat Jacobian in edge
// coordinates is [[a, (x-centre)/height], [0, y/height]]. Requiring its
// singular values in [l,u] gives two convex inequalities for the third
// point, from the determinants of J'J-l^2 I and u^2 I-J'J. A supporting
// half-plane projection moves the translation toward the feasible set.
// These projections only generate poses. make_joint is authoritative.
struct EdgeBand {
    UV origin,axis,third;
    double centre,height,min_y,in_lower,in_upper;
    bool prepare(const BridgeContext &ctx,Exposed base,Exposed other,int vertex){
        const auto &s=ctx.sheet;
        auto x=precise::as_double(s.point(base.v));
        auto y=precise::as_double(s.point(base.u))-x,z=precise::as_double(s.point(vertex))-x;
        auto cross=y.cross_with(z);
        double physical=std::sqrt(y.product(y));
        if(!(physical>1.e-6))return false;
        origin=ctx.xy(base.v,base.component);
        axis=ctx.xy(base.u,base.component)-origin;
        third=ctx.xy(vertex,other.component);
        double length=std::sqrt(norm2(axis)),a=length/physical;
        if(!(a>.9&&a<1.1))return false;
        centre=a*y.product(z)/physical;
        height=std::sqrt(cross.product(cross))/physical;
        if(!(height>1.e-4))return false;
        axis=axis*(1./length);
        min_y=.50001/length;
        in_lower=1./(a*a-.81);
        in_upper=1./(1.21-a*a);
        return true;
    }
    struct Constraint {
        const EdgeBand &edge;
        UV offset,along;
        double adjust(UV &translation)const{
            auto relative=translation+offset;
            double x=dot(along,relative)-edge.centre,y=det(along,relative);
            auto shift=[&](double violation,double dx,double dy){
                UV normal{along.x*dx-along.y*dy,along.y*dx+along.x*dy};
                translation=translation-normal*((violation+1.e-6)/norm2(normal));
                return violation;
            };
            if(y<edge.min_y)return shift(edge.min_y-y,0,-1.);
            double lower=std::sqrt(edge.height*edge.height+x*x*edge.in_lower);
            if(y<.9*lower)return shift(.9*lower-y,.9*x*edge.in_lower/lower,-1.);
            double upper=std::sqrt(y*y/1.21+x*x*edge.in_upper);
            if(upper>edge.height)return shift(upper-edge.height,x*edge.in_upper/upper,y/(1.21*upper));
            return 0.;
        }
    };
    Constraint at(Pose rotation,bool moving_base)const{
        if(moving_base)return {*this,rotation.apply(origin)-third,rotation.apply(axis)*-1.};
        return {*this,rotation.apply(third)-origin,axis};
    }
};

struct JointBand {
    EdgeBand left,right;
    bool prepare(const BridgeContext &ctx,int id,bool flip){
        auto &m=ctx.matches[id];
        auto a=ctx.coast.boundary[m.first],b=ctx.coast.boundary[m.second];
        if(a.u==b.u||a.u==b.v||a.v==b.u||a.v==b.v)return false;
        return left.prepare(ctx,a,b,flip?b.u:b.v)&&right.prepare(ctx,b,a,flip?a.u:a.v);
    }
};

inline bool fit_bands(const JointBand &a,const JointBand &b,Pose &pose){
    Pose rotation{pose.c,pose.s,0.,0.};
    EdgeBand::Constraint edges[]={a.left.at(rotation,false),a.right.at(rotation,true),
                                  b.left.at(rotation,false),b.right.at(rotation,true)};
    UV t{pose.tx,pose.ty};
    for(int pass=0;pass<24;pass++){
        double worst=0.;
        for(auto &edge:edges)worst=std::max(worst,edge.adjust(t));
        if(worst==0.){
            if(!std::isfinite(t.x)||!std::isfinite(t.y))return false;
            pose.tx=t.x;pose.ty=t.y;
            return true;
        }
    }
    return false;
}
} // namespace gc
