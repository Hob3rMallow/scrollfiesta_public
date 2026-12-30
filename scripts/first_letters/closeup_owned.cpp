// Batched, multi-frame F0 close-up growth in frozen output coordinates.
// Physical vetoes are evaluated by the same cf_owned_snap as ink_closeup.
// Chart data are immutable. Never extrapolate a colour or a reader score.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <memory>
#include <limits>
#include <cstring>
#include <array>
#include "../../src/common/pipeline_constants.h"
#include "../../src/flatten/closeup_f0bridge.h"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using B = uint8_t;
struct CloseupF0Cache {const B *bits; int z0,y0,x0,nz,ny,nx;};
// Identical ZYX indexing, rounding, foreground and missing-cube semantics.
// All 128^3 cubes must be present (checked when building the bit cache).
int CloseupF0_at(const CloseupF0 f,double a,double b,double c) {
    int z=int(floor(a+.5))-f->z0,y=int(floor(b+.5))-f->y0,x=int(floor(c+.5))-f->x0;
    if(unsigned(z)>=unsigned(128*f->nz)||unsigned(y)>=unsigned(128*f->ny)||unsigned(x)>=unsigned(128*f->nx))return -1;
    size_t k=((z>>7)*f->ny+(y>>7))*f->nx+(x>>7);
    int off=((z&127)<<14)|((y&127)<<7)|(x&127);
    return (f->bits[(k<<18)+(off>>3)]>>(off&7))&1;
}
#include "../../src/flatten/closeup_f0_profile.inc"
struct V {
    float z,y,x;
    V operator+(V b)const{return {z+b.z,y+b.y,x+b.x};}
    V operator-(V b)const{return {z-b.z,y-b.y,x-b.x};}
    V operator*(float b)const{return {z*b,y*b,x*b};}
    float dot(V b)const{return z*b.z+y*b.y+x*b.x;}
    float norm()const{return dot(*this);}
    V cross(V b)const{return {y*b.x-x*b.y,x*b.z-z*b.x,z*b.y-y*b.z};}
    V unit()const{return *this*(1.f/std::sqrt(std::max(1e-18f,norm())));}
    void copy(double *p)const{p[0]=z;p[1]=y;p[2]=x;}
};
static V read3(const double *a){return {float(a[0]),float(a[1]),float(a[2])};}
struct Seed {float x,y;V p,u,v;float hand,localx,localy;int owner()const{return int(std::abs(hand))-1;}};
struct Ref {V p;int id;};  // negative = unplaced, positive = reserved, 1-based
struct Repair {V p;float id;};
#pragma pack(push,4)
struct UV {double x,y;};
#pragma pack(pop)
struct Grid {
    int Z,Y,X,nz,ny,nx;
    std::vector<int> start;
    std::unique_ptr<Ref[]> list;
    int bin(int z,int y,int x)const{return (z*ny+y)*nx+x;}
    int bin(V p)const{
        int z=(int(p.z)-Z)>>3,y=(int(p.y)-Y)>>3,x=(int(p.x)-X)>>3;
        return unsigned(z)<unsigned(nz)&&unsigned(y)<unsigned(ny)&&unsigned(x)<unsigned(nx)?bin(z,y,x):-1;
    }
    void init(int *box){
        Z=box[0]-48;Y=box[1]-48;X=box[2]-48;
        nz=box[3]*16+12;ny=box[4]*16+12;nx=box[5]*16+12;
        // The bins are numbered with int. A larger box has to be worked in parts.
        if(box[3]<1||box[4]<1||box[5]<1||double(nz)*ny*nx>=INT32_MAX)throw 1;
        start.resize(nz*ny*nx+1);
    }
    template<class FN> bool each(V p,float radius,FN f)const{
        int a=int(p.z-Z-radius)>>3,b=int(p.y-Y-radius)>>3,c=int(p.x-X-radius)>>3;
        int A=int(p.z-Z+radius)>>3,H=int(p.y-Y+radius)>>3,W=int(p.x-X+radius)>>3;
        if(a<0||b<0||c<0||A>=nz||H>=ny||W>=nx)return false;
        for(int z=a;z<=A;++z)for(int y=b;y<=H;++y){
            int i=bin(z,y,c),stop=start[i+W-c+1];
            for(int k=start[i];k<stop;++k){
                const Ref& r=list[k];float d=(p-r.p).norm();
                if(d<=radius*radius&&!f(r,d))return false;
            }
        }
        return true;
    }
    template<class FN> void build(int n,FN position) {
        for(int k=0;k<n;k++){int t=bin(position(k));if(t>=0)++start[t];}
        int sum=0;
        for(int &i:start){sum+=i;i=sum;}
        list.reset(new Ref[sum]);
    }
};
struct Context {Grid grid;struct CloseupF0Cache f0;};
API Context* ownership_open(const B* bits,int *box,const V* points,const UV* uv,int n,
                            const double *mid,int count,const B* used,const Repair* fixes,int extra,int64_t *stats)try {
    if(!bits||!points||!uv||!mid||!used||n<1||count<1||extra<0||int64_t(n)+extra>=INT32_MAX)return nullptr;
    std::unique_ptr<Context> ctx(new Context);
    ctx->f0={bits,box[0],box[1],box[2],box[3],box[4],box[5]};
    Grid &g=ctx->grid;g.init(box);
    g.build(n+extra,[&](int k){return k<n?points[k]:fixes[k-n].p;});
    int id=0;
    for(int k=0;k<n;++k){
        int key=g.bin(points[k]); if(key<0){++stats[0];continue;}
        double x=uv[k].x;
        if((id>0&&x<=mid[id-1])||(id+1<count&&x>mid[id]))
            id=int(std::lower_bound(mid,mid+count-1,x)-mid);
        g.list[--g.start[key]]={points[k],used[id]?id+1:-1-id};++stats[1+used[id]];
    }
    for(int k=0;k<extra;k++){
        auto r=fixes[k];int key=g.bin(r.p);if(key<0){++stats[0];continue;}
        g.list[--g.start[key]]={r.p,int(r.id)+1};++stats[3];
    }
    return ctx.release();
}catch(...){return nullptr;}
API void ownership_free(Context *p){delete p;}
struct Gate {
    const Grid* g;const Seed* seed;int support=0,veto=0;
    float closest=10.f;
    bool provisional=false;
};
static int allowed(const void *p,const double xyz[3],const double normal[3],double u,double v){
    auto &test=*(Gate*)p;
    const Seed &a=*test.seed;
    V q=read3(xyz);
    float dx=float(u)-a.x,dy=float(v)-a.y;
    return test.g->each(q,3.25f,[&](Ref r,float d){
        // Provisional mode records the nearest measured material regardless of
        // its present owner. Resolve these claims after ALL frames are grown.
        if(test.provisional){
            int id=std::abs(r.id);
            if(d<test.closest && std::abs((r.p-q).dot(read3(normal)))<=1.f){
                test.support=id;test.closest=d;
            }
            return true;
        }
        if(r.id<0){
            if(d<test.closest && std::abs((r.p-q).dot(read3(normal)))<=1.f){
                test.support=-r.id;test.closest=d;
            }
            return true;
        }
        // A local contact is permitted only while leaving the seed at its rim.
        // No exception for another owner's contact, or for a nonlocal return.
        if(r.id==a.owner()+1&&dx*dx+dy*dy<64.f&&(r.p-a.p).norm()<100.f&&d>.20f){
            V along=a.u*dx+a.v*dy;
            if((r.p-q).dot(along)<=.1f)return true;
        }
        test.veto=r.id;
        return false;
    })?1:0;
}
struct Pixel {int x,y,owner; V p,n;uint16_t depth,confidence;int support;};
// The same 64 px maximum from measured support applies at every step.
constexpr int kDepth=int(CLOSEUP_F0_DEPTH_PX);
constexpr int kLimit=6*kDepth;
constexpr int kProposedLimit=2*kLimit;
struct Node {V p,u,v;int seed,site;uint16_t depth,confidence;int support;uint16_t gap,run;};
static_assert(sizeof(Seed)==56&&sizeof(Pixel)==44&&sizeof(Ref)==16);
struct Front {
    int x0,w,h,stride; const B*frame;
    const Seed* seeds;
    Context*ctx;
    bool provisional=false;
    int limit=kLimit;
    int64_t* stats;
    std::vector<int> index;
    std::vector<Node> accepted;
    std::vector<int> wave,next;
    std::vector<std::array<int,4>> disputes;
    int dx[4];
    bool mask(int x,int y,int kind)const{
        return x>=0&&x<w&&y>=0&&y<h&&
        (frame[((x0+x)*2+kind)*stride+(y>>3)]>>(y&7)&1);
    }
    bool rim(int x,int y)const{
        return mask(x,y,1)&&(mask(x+1,y,0)||mask(x-1,y,0)||mask(x,y-1,0)||mask(x,y+1,0));
    }
    float cost(const Seed&s,int x,int y)const{
        float ax=x+x0-s.x,ay=y-s.y;
        return ax*ax+ay*ay+2.f*std::abs(s.u.dot(s.v))+.5f*std::abs(s.u.norm()-1)+.5f*std::abs(s.v.norm()-1);
    }
    void seed(int k){
        const Seed &s=seeds[k];
        int x=int(std::floor(s.x+.5f))-x0,y=int(std::floor(s.y+.5f));
        if(x<-6||x>=w+6||y<-6||y>=h+6)return;
        ++stats[16];
        for(int a=std::max(0,x-5);a<std::min(w,x+6);a++)
            for(int b=std::max(0,y-5);b<std::min(h,y+6);b++){
                if(!rim(a,b))continue;
                float c=cost(s,a,b);if(c>26)continue;
                int &p=index[a*h+b];
                if(!p){wave.push_back(a*h+b);p=-k-1;}
                else if(c<cost(seeds[-1-p],a,b))p=-k-1;
            }
    }
    bool adjacent(int site,int d)const{
        int x=site/h,y=site%h;
        return d==0?x+1<w:d==1?x>0:d==2?y+1<h:y>0;
    }
    void start(){
        dx[0]=h;dx[1]=-h;dx[2]=1;dx[3]=-1;
        for(int site:wave){
            int k=-1-index[site];const Seed&s=seeds[k];
            V u=s.u.unit(),v=(s.v-u*u.dot(s.v)).unit();
            V p=s.p+u*(site/h+x0-s.x)+v*(site%h-s.y);
            accepted.push_back({p,u,v,k,site,0,0,0});index[site]=int(accepted.size());
        }
        stats[17]=wave.size();
    }
    void propose(int site){
        CloseupF0BridgeOpts opts;cf_profile_defaults(&opts);opts.accept=allowed;
        int x=site/h,y=site%h,ns=0,best=-1;
        int cand[4];V points[4];
        for(int d=0;d<4;d++){
            if(!adjacent(site,d))continue;
            int j=index[site+dx[d]]-1;if(j<0)continue;
            auto &a=accepted[j];if(a.gap>=kDepth||a.depth>=limit)continue;
            cand[ns]=j;
            points[ns]=a.p+(d==0?a.u*(-1):d==1?a.u:d==2?a.v*(-1):a.v);
            if(best<0||a.confidence<accepted[cand[best]].confidence)best=ns;
            ++ns;
        }
        if(!ns)return;
        const Node& a=accepted[cand[best]];const Seed&s=seeds[a.seed];
        V P={},U={},W={};int m=0;
        for(int k=0;k<ns;k++){
            const Node&r=accepted[cand[k]];
            if(seeds[r.seed].owner()!=s.owner()||(points[k]-points[best]).norm()>4.f||
               r.u.dot(a.u)<.86f||r.v.dot(a.v)<.86f){++stats[13];return;}
            P=P+points[k];U=U+r.u;W=W+r.v;++m;
        }
        P=P*(1.f/m);U=U.unit();V n=U.cross(W).unit();W=n.cross(U);
        double p[3],q[3],nn[3],pa[3];
        P.copy(p);n.copy(nn);(a.depth?a.p:s.p).copy(pa);
        Gate gate{&ctx->grid,&s};gate.provisional=provisional;opts.accept_context=&gate;
        int code=cf_owned_snap(&ctx->f0,&opts,p,nn,pa,x0+x,y,q);++stats[code];++stats[0];
        if(code!=CF_OK){
            if(code==CF_OWNED&&gate.veto&&gate.veto!=s.owner()+1&&disputes.size()<4096)
                disputes.push_back({x+x0,y,s.owner(),gate.veto-1});
            return;
        }
        V pos=read3(q);float err=(pos-P).dot(n);
        // Estimate the bend with a damped tangent correction. Bound normal
        // turning and check each 3-D edge before allowing the next ring.
        float gu=0,gv=0;
        for(int k=0;k<ns;k++){
            const Node&r=accepted[cand[k]];
            V delta=pos-r.p;
            float e=delta.norm();
            if(e>2.15f||e<.47f){++stats[12];return;}
            gu+=(x-r.site/h)*delta.dot(n);
            gv+=(y-r.site%h)*delta.dot(n);
        }
        U=(U+n*(.13f*gu/m)).unit();W=W+n*(.13f*gv/m);
        W=(W-U*U.dot(W)).unit();
        if(U.dot(s.u)<.65f||W.dot(s.v)<.65f){++stats[14];return;}
        int cost=std::lround(100*std::abs(err)+12*(4-m)+3*a.depth+(gate.support?0:24));
        // Reset the bridge budget only on a sustained run next to the same
        // unreserved piece, not on a single noisy match or a fitted patch.
        int run=(gate.support&&gate.closest<6.25f)?(gate.support==a.support?a.run+1:1):0;
        int gap=run>=8?0:a.gap+1;
        accepted.push_back({pos,U,W,a.seed,site,uint16_t(a.depth+1),uint16_t(cost),
                            gate.support,uint16_t(gap),uint16_t(run)});
        index[site]=-int(accepted.size())-1;
    }
    void run(){
        start();
        while(!wave.empty()){
            next.clear();
            for(int site:wave)for(int d=0;d<4;d++){
                if(!adjacent(site,d))continue;
                int q=site+dx[d];if(index[q]||!mask(q/h,q%h,0))continue;
                index[q]=-1;next.push_back(q);
            }
            for(int site:next)propose(site);
            wave.clear();
            for(int site:next){
                int &p=index[site];if(p<-1){p=-1-p;wave.push_back(site);}
            }
        }
    }
};
static int sweep_impl(bool provisional,Context*ctx,const B*mask,int width,int height,const Seed *seeds,int count,
                    int left,int right,const char*file,const char*conflicts,int64_t*stats)try{
    if(!ctx||left<0||left>=right||right>width)return -1;
    Front f;f.provisional=provisional;f.limit=provisional?kProposedLimit:kLimit;
    f.x0=std::max(0,left-f.limit-8);f.w=std::min(width,right+f.limit+8)-f.x0;
    f.h=height;f.stride=(height+7)/8;f.frame=mask;f.ctx=ctx;f.seeds=seeds;f.stats=stats;
    f.index.resize(f.w*height);
    for(int i=0;i<count;i++)f.seed(i);
    f.run();
    FILE *fp=std::fopen(file,"wb");if(!fp)return -2;
    for(const Node &r:f.accepted){
        int x=r.site/f.h+f.x0,y=r.site%f.h;
        if(!r.depth||x<left||x>=right)continue;
        const Seed &s=seeds[r.seed];
        Pixel p{x,y,s.owner(),r.p,r.u.cross(r.v).unit()*(s.hand<0?-1.f:1.f),r.depth,r.confidence,r.support};
        if(std::fwrite(&p,sizeof(p),1,fp)!=1){std::fclose(fp);return -3;}
        ++stats[18];stats[19]=std::max(stats[19],int64_t(r.depth));
        if(r.depth>kDepth)++stats[20];
        if(r.depth==f.limit)++stats[21];
    }
    if(std::fclose(fp))return -3;
    fp=std::fopen(conflicts,"wb");if(!fp)return -4;
    bool ok=std::fwrite(f.disputes.data(),16,f.disputes.size(),fp)==f.disputes.size();
    return std::fclose(fp)||!ok?-5:0;
}catch(...){return -6;}
API int sweep_frame(Context*ctx,const B*mask,int width,int height,const Seed *seeds,int count,
                    int left,int right,const char*file,const char*conflicts,int64_t*stats){
    return sweep_impl(false,ctx,mask,width,height,seeds,count,left,right,file,conflicts,stats);
}
// Proposals are deliberately non-publishable until the caller adjudicates them.
API int propose_frame(Context*ctx,const B*mask,int width,int height,const Seed *seeds,int count,
                      int left,int right,const char*file,const char*conflicts,int64_t*stats){
    return sweep_impl(true,ctx,mask,width,height,seeds,count,left,right,file,conflicts,stats);
}
