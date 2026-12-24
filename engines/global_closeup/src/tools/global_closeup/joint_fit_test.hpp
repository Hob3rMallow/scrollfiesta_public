#pragma once
#include "joint_fit.hpp"
#include "receiver.hpp"

namespace gc {
inline void test_joint_bands(){
    ReceiverBins bins;
    bins.add({-100.,-64.,-64.,-5.},-8);
    bins.add({0.,0.,1.,1.},9);
    bins.add({-100000.,0.,100000.,128.},77);
    check(bins.blocked({-64.,-65.,-63.,-64.},[](int i){return i==-8;})&&
          bins.blocked({-.01,-.01,.01,.01},[](int i){return i==9;})&&
          bins.blocked({98765.,20.,98766.,21.},[](int i){return i==77;})&&
          !bins.blocked({700.,700.,701.,701.},[](int i){return i!=77;}),"missed a receiving footprint");
    Proposal q;q.portion=true;q.rms=.95;q.confirmed=2;q.span=9;
    check(q.supports_portion(5000,5000,2,6.)&&!q.supports_portion(5001,4999,2,8.)&&
          !q.supports_portion(4999,5001,2,8.)&&!q.supports_portion(80,79,1,10.)&&
          !q.supports_portion(80,79,2,5.999),"invalid short contour support");
    q.confirmed=3;
    check(q.supports_portion(50000,50000,3,7.)&&!q.supports_portion(50001,50000,3,7.)&&
          !q.supports_portion(50000,50001,3,7.)&&!q.supports_portion(8000,8000,2,8.)&&
          !q.supports_portion(8000,8000,3,6.999),"invalid medium contour support");
    // The two individually isometric translations differ. Their permitted
    // intervals intersect away from either endpoint. Check both orientations
    // of the fixed edge, including a rotated donor and a nonzero UV offset.
    auto band=[](double width,Pose r){
        auto local=[&](UV p){return r.inverse(p);};
        double dl=1./.19,du=1./.21;
        EdgeBand a{{0,4},{0,-1},local({0,0}),4,width,.12501,dl,du};
        EdgeBand b{local({0,0}),{r.s,r.c},{0,4},4,width,.12501,dl,du};
        return JointBand{a,b};
    };
    for(Pose r:{Pose{},Pose{0.,1.,151.,-318.},Pose{.6,-.8,-114.,235.}}){
        for(double x:{8.,9.3}){
            Pose t=r;t.tx+=x;
            check(fit_bands(band(8.,r),band(9.3,r),t),"missed common hinge translation");
            double width=t.tx-r.tx;
            check(width>=.9*9.3&&width<=1.1*8.&&std::abs(t.ty-r.ty)<1.e-5,"width outside common interval");
            plane::Polygon uv;
            uv.p[0]={0,4};uv.p[1]={0,0};uv.p[2]={width,t.ty-r.ty};uv.n=3;
            for(float gap:{8.f,9.3f}){
                Triangle face(V{0,0,4},V{0,0,0},V{0,gap,0});
                check(BridgeContext::distortion(face,uv)<=.1,"invalid fitted triangle scale");
            }
        }
        Pose t=r;t.tx+=8.;t.ty+=.3;
        check(fit_bands(band(8.,r),band(9.1,r),t),"small shear prevented a feasible join");
        check(!fit_bands(band(8.,r),band(10.,r),t),"accepted incompatible measured heights");
    }
    std::cout<<"measured joint tests passed"<<std::endl;
}
} // namespace gc
