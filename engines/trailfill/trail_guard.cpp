// Independent collision screen for edits to measured sheets.
//
// Positions are binary32 in scanner coordinates. Products used by the separating
// plane tests are evaluated in binary64. Near contact is treated conservatively.
// One immutable hierarchy over the faces containing proposed vertices, then
// stream foreign charts through it in bounded batches. No mesh IO here.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using U = uint32_t;
constexpr U none = UINT32_MAX;
struct P {
    double x,y,z;
    P operator-(P a) const {return {x-a.x,y-a.y,z-a.z};}
    P operator+(P a) const {return {x+a.x,y+a.y,z+a.z};}
    P operator*(double d) const {return {x*d,y*d,z*d};}
    double at(int i) const {return i==0?x:(i==1?y:z);}
    double norm2() const {return x*x+y*y+z*z;}
};
double dot(P a,P b){return a.x*b.x+a.y*b.y+a.z*b.z;}
P cross(P a,P b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
using T = std::array<P,3>;
using F = std::array<U,3>;

struct Box {
    P lo,hi;
    explicit Box(P p):lo(p),hi(p){}
    explicit Box(const T &t):Box(t[0]){add(t[1]);add(t[2]);}
    void add(P p){
        lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
        hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
    }
    bool near(const Box &a,double gap) const{
        return lo.x<=a.hi.x+gap && lo.y<=a.hi.y+gap && lo.z<=a.hi.z+gap &&
               hi.x>=a.lo.x-gap && hi.y>=a.lo.y-gap && hi.z>=a.lo.z-gap;
    }
};

bool separate(const T &a,const T &b,P d){
    if(d.norm2()<1e-36)return false;
    const double x=dot(a[1]-a[0],d),y=dot(a[2]-a[0],d);
    const double u=dot(b[0]-a[0],d),v=dot(b[1]-a[0],d),w=dot(b[2]-a[0],d);
    const double tol=1e-10*(std::abs(d.x)+std::abs(d.y)+std::abs(d.z));
    return std::min({u,v,w})>std::max({0.,x,y})+tol ||
           std::max({u,v,w})<std::min({0.,x,y})-tol;
}
bool contact(const T &a,const T &b){
    const T x={a[1]-a[0],a[2]-a[1],a[0]-a[2]},y={b[1]-b[0],b[2]-b[1],b[0]-b[2]};
    P n=cross(x[0],x[1]),m=cross(y[0],y[1]);
    if(separate(a,b,n)||separate(a,b,m))return false;
    for(P u:x)for(P v:y)if(separate(a,b,cross(u,v)))return false;
    // Coplanar cases also need in-plane axes perpendicular to each edge.
    for(P u:x)if(separate(a,b,cross(n,u)))return false;
    for(P v:y)if(separate(a,b,cross(m,v)))return false;
    return true;
}
void shrink(T &t){
    const P c=(t[0]+t[1]+t[2])*(1./3.);
    for(auto &p:t)p=p+(c-p)*1e-7;
}
double segment2(P p,P a,P b){
    const P d=b-a;const double h=d.norm2();
    return (p-a-d*(h?std::clamp(dot(p-a,d)/h,0.,1.):0.)).norm2();
}
double distance2(P p,const T &t){
    const P a=t[0],b=t[1],c=t[2];
    P n=cross(b-a,c-a);double h=n.norm2();
    if(h>1e-24 && dot(cross(b-a,p-a),n)>=0 && dot(cross(c-b,p-b),n)>=0 &&
       dot(cross(a-c,p-c),n)>=0){
        const double q=dot(p-a,n);return q*q/h;
    }
    return std::min({segment2(p,a,b),segment2(p,b,c),segment2(p,c,a)});
}
struct Mesh {
    const float *xyz;
    const U *faces;
    U nv,nf;
    P operator[](U i)const{
        const float *x=xyz+size_t(i)*3;
        return {x[0],x[1],x[2]};
    }
    F face(U i) const{
        const U *f=faces+size_t(i)*3;return {f[0],f[1],f[2]};
    }
    T tri(F f)const{return {(*this)[f[0]],(*this)[f[1]],(*this)[f[2]]};}
    bool good()const{
        if(!xyz||!faces||!nv||!nf||nf==none||nv==none)return false;
        for(size_t i=0;i<size_t(nv)*3;i++)if(!std::isfinite(xyz[i]))return false;
        for(size_t i=0;i<size_t(nf)*3;i++)if(faces[i]>=nv)return false;
        return true;
    }
};
struct Leaf {Box box; U i;};
struct Node {Box box; U begin,end,left,right;};
struct Guard {
    Mesh m;
    const uint8_t *edit;
    uint8_t *flag;
    float *near2;
    double clearance;
    std::vector<U> owner;
    std::vector<Leaf> leaves;
    std::vector<Node> nodes;
    Guard(Mesh s,const uint8_t* a,uint8_t* b,float *dist,double r)
        :m(s),edit(a),flag(b),near2(dist),clearance(r),owner(m.nv,none){}
    void mark(const F &f,uint8_t bit){for(U v:f)if(edit[v])flag[v]|=bit;}
    U split(U l,U r){
        Box b=leaves[l].box;
        for(U i=l+1;i<r;i++){b.add(leaves[i].box.lo);b.add(leaves[i].box.hi);}
        U id=(U)nodes.size();nodes.push_back({b,l,r,none,none});
        if(r-l<=6)return id;
        P d=b.hi-b.lo;int k=d.y>d.x?1:0;if(d.z>d.at(k))k=2;
        U mid=l+(r-l)/2;
        std::nth_element(leaves.begin()+l,leaves.begin()+mid,leaves.begin()+r,[k](const Leaf &a,const Leaf &c){
            double i=a.box.lo.at(k)+a.box.hi.at(k),j=c.box.lo.at(k)+c.box.hi.at(k);
            return i==j?a.i<c.i:i<j;
        });
        U a=split(l,mid),c=split(mid,r);nodes[id].left=a;nodes[id].right=c;
        return id;
    }
    void init(){
        for(U i=0;i<m.nf;i++){
            F f=m.face(i);bool use=false;
            for(U v:f)if(edit[v]){use=true;owner[v]=i;}
            if(!use)continue;
            T q=m.tri(f);
            if(cross(q[1]-q[0],q[2]-q[0]).norm2()<1e-18)mark(f,4);
            leaves.push_back({Box(q),i});
        }
        if(!leaves.empty()){nodes.reserve(leaves.size()/2+32);split(0,(U)leaves.size());}
        for(U i=0;i<m.nv;i++)if(edit[i]&&owner[i]==none)flag[i]|=4;
    }
    void query(U node,const T &other,const Box &b,U self,const F &indices,bool edited,double radius){
        const Node &n=nodes[node];
        if(!n.box.near(b,radius))return;
        if(n.left!=none){
            query(n.left,other,b,self,indices,edited,radius);
            query(n.right,other,b,self,indices,edited,radius);
            return;
        }
        for(U j=n.begin;j<n.end;j++){
            const Leaf &l=leaves[j];
            if((edited&&l.i>=self)||!l.box.near(b,radius))continue;
            F f=m.face(l.i);
            if(self==none && radius>0){
                for(U v:f)if(owner[v]==l.i){
                    const P p=m[v];
                    if(!b.near(Box(p),radius))continue;
                    double d=distance2(p,other);
                    if(d<near2[v] && d<=radius*radius)near2[v]=(float)d;
                }
            }
            if(!l.box.near(b,0))continue;
            T a=m.tri(f),c=other;
            if(self!=none){
                bool shared=false;
                for(U u:f)for(U v:indices)shared|=u==v;
                if(shared){shrink(a);shrink(c);}
            }
            if(contact(a,c)){
                if(self!=none){mark(f,1);mark(indices,1);}
                else mark(f,2);
            }
        }
    }
    void scan(Mesh t,bool self,double gap){
        if(nodes.empty())return;
        for(U i=0;i<t.nf;i++){
            F f=t.face(i);T q=t.tri(f);Box b(q);
            bool edited=self&&(edit[f[0]]||edit[f[1]]||edit[f[2]]);
            query(0,q,b,self?i:none,f,edited,gap);
        }
    }
};
}
// The caller keeps all arrays alive until tf_end and initializes flag=0 and d2=+inf.
// flag bits: 1 self-contact, 2 foreign contact, 4 degenerate or isolated.
// d2 is the nearest squared distance to a foreign face within the chosen radius.
API void *tf_begin(const float *v,U nv,const U *f,U nf,const uint8_t *edit,uint8_t *flag,float *d2,double gap){
    try{
        Mesh m={v,f,nv,nf};
        if(!m.good()||!edit||!flag||!d2||!(gap>=0 && gap<=32))return nullptr;
        auto p=std::make_unique<Guard>(m,edit,flag,d2,gap);
        p->init();p->scan(m,true,0);return p.release();
    }catch(...){return nullptr;}
}
API int tf_compare(void *handle,const float *v,U nv,const U *f,U nf,int proximity){
    Mesh m={v,f,nv,nf};
    if(!handle||!m.good())return -1;
    Guard *p=static_cast<Guard*>(handle);
    p->scan(m,false,proximity?p->clearance:0.);return 0;
}
API void tf_end(void *p){delete static_cast<Guard*>(p);}
