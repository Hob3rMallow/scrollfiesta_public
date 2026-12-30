// Surface-level arbitration for propose_frame. Compile this one translation
// unit with C++17 and OpenMP. All point positions are in scan ZYX voxels.
// Caller owns immutable arrays until map_close. The rank array is indexed by
// owner, with lower rank preferred, and ties follow the input evidence order.
#include "closeup_owned.cpp"
#include <atomic>
struct Face {int i,j,k;};
struct Map {
 int n;const Pixel* pixels;const B* rows;
 Grid bins;
 Map(int*box,const Pixel* a,int n0,const B*r):n(n0),pixels(a),rows(r){
  bins.init(box);
  bins.build(n,[&](int i){return a[i].p;});
  for(int i=0;i<n;i++){
   int k=bins.bin(a[i].p);if(k<0)throw 1;
   bins.list[--bins.start[k]]={a[i].p,i};
  }
 }
};
API Map* map_open(int*box,const Pixel*a,int n,const B*r)try{
 if(!box||!a||n<=0||box[3]<=0||box[4]<=0||box[5]<=0)return nullptr;
 return new Map(box,a,n,r);
}catch(...){return nullptr;}
API void map_close(Map*p){delete p;}
static inline float seg(V p,V a,V b){
 V d=b-a;
 return (p-a-d*std::clamp((p-a).dot(d)/std::max(1.e-14f,d.norm()),0.f,1.f)).norm();
}
static inline float triangle(V p,V a,V b,V c){
 V ab=b-a,bc=c-b,ca=a-c;
 V n=ab.cross(bc);
 if(n.norm()>1e-10f&&(ab.cross(p-a).dot(n)>=0&&bc.cross(p-b).dot(n)>=0&&ca.cross(p-c).dot(n)>=0)){
  float t=(p-a).dot(n);return t*t/n.norm();
 }
 return std::min({seg(p,a,b),seg(p,b,c),seg(p,c,a)});
}
API int check_faces(Map*m,const Face*f,int nf,const V*v,const UV*uv,int nv,const double*mid,int size,const B*used,
                    B* flags,int threads){
 // Test the actual interiors even when vertices straddle a query. Each point
 // is written under an atomic store, with no shared insertion order.
 auto &g=m->bins;
 long long invalid=0;
 #pragma omp parallel for schedule(dynamic,16384) num_threads(threads) reduction(+:invalid)
 for(int block=0;block<nf;block+=65536){
  int owner=0;
  for(int k=block;k<std::min(nf,block+65536);k++){
   auto t=f[k];
   if(unsigned(t.i)>=unsigned(nv)||unsigned(t.j)>=unsigned(nv)||unsigned(t.k)>=unsigned(nv)){++invalid;continue;}
   double u=uv[t.i].x;
   if((owner>0&&u<=mid[owner-1])||(owner+1<size&&u>mid[owner]))owner=int(std::lower_bound(mid,mid+size-1,u)-mid);
   if(!used[owner])continue;
   V a=v[t.i],b=v[t.j],c=v[t.k];
   V lo={std::min({a.z,b.z,c.z})-1.01f,std::min({a.y,b.y,c.y})-1.01f,std::min({a.x,b.x,c.x})-1.01f};
   V hi={std::max({a.z,b.z,c.z})+1.01f,std::max({a.y,b.y,c.y})+1.01f,std::max({a.x,b.x,c.x})+1.01f};
   int zl=std::max(0,(int(lo.z)-g.Z)>>3),zh=std::min(g.nz-1,(int(hi.z)-g.Z)>>3);
   int yl=std::max(0,(int(lo.y)-g.Y)>>3),yh=std::min(g.ny-1,(int(hi.y)-g.Y)>>3);
   int xl=std::max(0,(int(lo.x)-g.X)>>3),xh=std::min(g.nx-1,(int(hi.x)-g.X)>>3);
   if(xl>xh)continue;
   for(int z=zl;z<=zh;z++)for(int y=yl;y<=yh;y++){
    int end=g.start[g.bin(z,y,xh)+1];
    for(int j=g.start[g.bin(z,y,xl)];j<end;++j){
     auto r=g.list[j];V p=r.p;
     if(p.z<lo.z||p.y<lo.y||p.x<lo.x||p.z>hi.z||p.y>hi.y||p.x>hi.x)continue;
     float d=triangle(p,a,b,c);
     // Allow the next pixel just beyond a source edge, never a repeated surface sample.
     if(d<=(m->pixels[r.id].owner==owner?.2025f:1.0f)){
      #pragma omp critical (writeOverlap)
      {flags[r.id]=1;}
     }
    }
   }
  }
 }
 return int(invalid);
}
// A set of prior CT samples can veto physical cross-piece duplicates, even if its
// original 2D pixel is later moved. Original XYZ remains unchanged by reassembly.
API void exclude_prior(Map*m,const Repair*old,int n,const unsigned char*held,float radius,B*flag,int threads){
 #pragma omp parallel for schedule(dynamic,4096) num_threads(threads)
 for(int k=0;k<n;k++){
  V v=old[k].p;
  int id=int(old[k].id);
  if(held&&!held[id])continue;
  m->bins.each(v,radius,[&](Ref r,float ds){
   if(!held||id!=m->pixels[r.id].owner){
    #pragma omp critical (mark_older)
    {flag[r.id]=1;}
   }
   return true;
  });
 }
}
// Joint audit. Each image contains different charts. A close-up can abut its
// parent only via locally adjacent pixels on the same oriented surface.
// Earlier ownership of transferred fragments refers to source addresses.
API int resolve_claims(Map*m,const int*rank,const B*deny,B*lose,int frozen,int threads){
 if(!m||!m->rows||!rank||!deny||!lose||deny==lose||threads<1||frozen<0||frozen>m->n)return -1;
 int n=0;
 #pragma omp parallel for schedule(dynamic,4096) num_threads(threads) reduction(+:n)
 for(int k=frozen;k<m->n;k++){
  if(deny[k])continue;
  const Pixel &a=m->pixels[k];
  bool clear=m->bins.each(a.p,1.75f,[&](Ref r,float ds){
   if(r.id==k||deny[r.id])return true;
   const Pixel &b=m->pixels[r.id];
   const float dx=float(a.x)-float(b.x),dy=float(a.y)-float(b.y);
   // The exemption is only for distinct neighbouring cells. A repeated
   // address must lose even when a worker submitted the identical claim twice.
   if(a.owner==b.owner && m->rows[k]==m->rows[r.id] && (dx!=0 || dy!=0) &&
      dx*dx+dy*dy<=ds*2.56f+.4f && a.n.dot(b.n)>.78f)return true;
   if(r.id<frozen)return false;
   return rank[a.owner]==rank[b.owner]?k<r.id:rank[a.owner]<rank[b.owner];
  });
  if(!clear){lose[k]=1;n++;}
 }
 return n;
}
// Independent voxel check against prior vertices, CT fill columns and prior growth.
// Keep the full packed index as well as a hash, so collisions cannot reject a site.
static uint64_t voxel(V p){
 // Zero is the empty hash slot. Keep the voxel at the scan origin representable.
 return 1+((uint64_t(p.z+.5f)<<32)|(uint64_t(p.y+.5f)<<16)|uint64_t(p.x+.5f));
}
API int audit_voxels(const Pixel*a,int n,const V*pts,const UV*uv,int nv,const double*mid,int count,const B*used,const Repair*fix,int nf,const Pixel*earlier,int nq,B*out,int threads)try{
 if(n<1||n>500000000)return -1;
 size_t size=1024;
 while(size<size_t(n)*2)size*=2;
 std::vector<uint64_t> code(size,0);
 auto locate=[&](uint64_t key){
  size_t k=((key^((key>>32)*68322613ULL))*11400714819323198485ULL >> 29)&(size-1);
  while(code[k]&&code[k]!=key)k=(k+1)&(size-1);
  return k;
 };
 for(int i=0;i<n;i++){auto key=voxel(a[i].p);code[locate(key)]=key;}
 std::unique_ptr<std::atomic<B>[]> flags(new std::atomic<B>[size]());
 auto mark=[&](V p,B type){
  size_t k=locate(voxel(p));if(code[k])flags[k].fetch_or(type,std::memory_order_relaxed);
 };
 #pragma omp parallel for schedule(dynamic,32768) num_threads(threads)
 for(int block=0;block<nv;block+=16384){
  int owner=0;
  for(int k=block;k<std::min(nv,block+16384);k++){
   double u=uv[k].x;
   if((owner>0&&u<=mid[owner-1])||(owner+1<count&&u>mid[owner]))owner=int(std::lower_bound(mid,mid+count-1,u)-mid);
   if(used[owner])mark(pts[k],1);
  }
 }
 #pragma omp parallel for schedule(dynamic,8192) num_threads(threads)
 for(int i=0;i<nf;i++)if(fix[i].id>=0 && fix[i].id<count && used[int(fix[i].id)])mark(fix[i].p,2);
 #pragma omp parallel for schedule(dynamic,8192) num_threads(threads)
 for(int i=0;i<nq;i++)mark(earlier[i].p,4);
 int conflicts=0;
 #pragma omp parallel for schedule(dynamic,8192) num_threads(threads) reduction(+:conflicts)
 for(int i=0;i<n;i++){out[i]=flags[locate(voxel(a[i].p))].load();conflicts+=out[i]!=0;}
 return conflicts;
}catch(...){return -2;}
