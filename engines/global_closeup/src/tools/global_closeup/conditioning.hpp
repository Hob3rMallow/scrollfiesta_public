#pragma once
#include "atlas.hpp"

namespace gc {
// The previous fitted points are the data term. A local rigid fit to each
// triangle supplies its ideal edge vectors. Move only in the measured tangent
// plane, within a trust region anchored at the original observation, so an
// ill-conditioned extrapolation cannot migrate to a neighbouring layer.
struct Conditioning {
    double before=0,after=0,original_band=0,largest_adjustment=0;
    int iterations=0;
};
inline Conditioning condition(Result &r){
    struct Term {Face f;float mass;bool project;};
    vector<Term> terms;double total=0,in_band=0;
    triangles(r,[&](Face f){
        auto quality=metric(r,f);
        total+=quality.area;
        if(quality.band&&quality.valid)in_band+=quality.area;
        auto &a=r.points[f.a],&b=r.points[f.b],&c=r.points[f.c];
        auto n=cross(b.p-a.p,c.p-a.p);float l=len(n);
        bool project=l>1.e-5f&&a.component()==b.component()&&a.component()==c.component()&&
                     std::min({dot(n,a.n),dot(n,b.n),dot(n,c.n)})>.7f*l&&
                     l>.48f*r.patch.step*r.patch.step&&l<1.9f*r.patch.step*r.patch.step;
        terms.push_back({f,float(quality.area),project});
    });
    Conditioning result{};
    if(total<=0)return result;
    result.before=result.after=result.original_band=in_band/total;
    if(result.before>=.90)return result;
    vector<V> original,accum(r.points.size());
    vector<int> weight(r.points.size());
    for(auto &p:r.points)original.push_back(p.p);
    for(int iteration=0;iteration<20;iteration++){
        std::fill(accum.begin(),accum.end(),V{});std::fill(weight.begin(),weight.end(),0);
        for(auto &term:terms){
            if(!term.project)continue;
            auto f=term.f;
            auto &a=r.points[f.a],&b=r.points[f.b],&c=r.points[f.c];
            auto da=r.patch.uv(a),db=r.patch.uv(b)-da,dc=r.patch.uv(c)-da;
            V e=b.p-a.p,l=c.p-a.p,n=unit(cross(e,l));
            if(dot(n,a.n)<.7f)continue;
            V g=e*float(dc.y)-l*float(db.y),h=l*float(db.x)-e*float(dc.x);
            V u=unit(g+cross(h,n)),v=cross(n,u);
            V errb=(u*float(db.x)+v*float(db.y))-e,errc=(u*float(dc.x)+v*float(dc.y))-l;
            V move=(errb+errc)*(-1.f/3);
            accum[f.a]=accum[f.a]+move;accum[f.b]=accum[f.b]+(move+errb);
            accum[f.c]=accum[f.c]+(move+errc);
            ++weight[f.a];++weight[f.b];++weight[f.c];
        }
        for(size_t i=0;i<r.points.size();i++)if(weight[i]){
            Node &node=r.points[i];auto support=node.support();
            V delta=node.p-original[i]+accum[i]*(1.f/weight[i]);
            delta=(delta-node.n*dot(delta,node.n))*(support==0?.87f:(support==1?.93f:.965f));
            float limit=std::min(.25f*r.patch.step,support==0?.45f:.85f);
            float magnitude=len(delta);
            if(magnitude>limit)delta=delta*(limit/magnitude);
            node.p=original[i]+delta;
        }
        result.iterations++;
        if(result.iterations!=4&&result.iterations!=10&&result.iterations!=20)continue;
        double old=0,now=0,full=0;
        for(auto &term:terms){
            auto q=metric(r,term.f);
            full+=q.area;
            if(q.valid&&q.band){old+=term.mass;now+=q.area;}
        }
        result.original_band=old/total;
        result.after=full?now/full:0.;
        if(std::min(result.after,result.original_band)>=.90)break;
    }
    for(size_t i=0;i<original.size();i++)result.largest_adjustment=std::max(
        result.largest_adjustment,double(len(r.points[i].p-original[i])));
    return result;
}
} // namespace gc
