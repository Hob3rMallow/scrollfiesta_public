// Reconcile the faces in a composed sheet with its actual vc_render lattice.
// Every coordinate is a *node*, not a pixel centre. Keep packed U in double.
#include <algorithm>
#include <cmath>
#include <cstdint>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
struct UV { double u,v; };
struct Point { float a[3]; };
struct Face { int i[3]; };
struct Range { int first,stop; };

// Index runs by physical block. Never silently drop a face at a block boundary.
API int trail_blocks(const UV *uv, int nv, const Face *tri, int nf, int *by_u, int width, int *out) {
    for(int i=0;i<nf;++i){
        int owner=-1;
        for(int id:tri[i].i){
            if(unsigned(id)>=unsigned(nv))return -1;
            double x=uv[id].u;
            if(!(x>=0 && x<width && std::isfinite(uv[id].v)))return -2;
            int block=by_u[int(x)];
            if(owner!=-1 && block!=owner)return -3;
            owner=block;
        }
        out[i]=owner;
    }
    return 0;
}

API int trail_cover(const UV *uv,const Point *xyz,const Face *tri,int nf,
                    const Range *runs,int count,const int *columns,int u0,int w,int h,
                    const float *pos,uint8_t *conflict,double limit) {
    const int64_t plane=int64_t(h)*w;
    for(int k=0;k<count;++k){
        if(runs[k].first<0 || runs[k].stop>nf || runs[k].first>runs[k].stop)return -1;
        for(int i=runs[k].first;i<runs[k].stop;++i){
            const int *f=tri[i].i;
            const UV a=uv[f[0]],b=uv[f[1]],c=uv[f[2]];
            const double e=b.u-a.u,l=b.v-a.v,m=c.u-a.u,n=c.v-a.v,det=e*n-l*m;
            if(std::abs(det)<1.e-12)continue;
            const int x0=int(std::ceil(std::min({a.u,b.u,c.u})))-u0;
            const int x1=int(std::floor(std::max({a.u,b.u,c.u})))-u0;
            const int y0=int(std::ceil(std::min({a.v,b.v,c.v})));
            const int y1=int(std::floor(std::max({a.v,b.v,c.v})));
            if(x0<0 || x1>=w || y0<0 || y1>=h)return -2;
            for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
                const double u=x+u0-a.u,v=y-a.v;
                const double s=(u*n-v*m)/det,t=(v*e-u*l)/det;
                if(s< -1.e-9 || t< -1.e-9 || s+t>1.000000001)continue;
                const int64_t idx=int64_t(y)*w+columns[x];
                if(conflict[idx] || !(pos[idx]>0))continue;
                double sq=0;
                for(int d=0;d<3;d++){
                    double z=(1-s-t)*xyz[f[0]].a[d]+s*xyz[f[1]].a[d]+t*xyz[f[2]].a[d];
                    z-=pos[idx+plane*d];
                    sq+=z*z;
                }
                if(!(sq<=limit*limit))conflict[idx]=1;
            }
        }
    }
    return 0;
}

// Six nodes used by the four-corner centre and the two central differences.
// Flag the cell if any input node has another, incompatible owner or if any
// adjacent pair crosses a physical gap. Never modify a source node or CT byte.
API void trail_cells(const float *pos,const uint8_t *conflict,const int *columns,
                     int w,int h,double limit,uint8_t *flags) {
    const int64_t plane=int64_t(h)*w;
    for(int y=0;y<h-2;y++)for(int x=0;x<w-2;x++){
        const int64_t p=int64_t(y)*w+x;
        if(!(pos[p]>0 && pos[p+1]>0 && pos[p+w]>0 && pos[p+w+1]>0 &&
             pos[p+w+2]>0 && pos[p+2*w+1]>0))continue;
        int state=conflict[p]|conflict[p+1]|conflict[p+w]|conflict[p+w+1]|conflict[p+w+2]|conflict[p+2*w+1];
        const int64_t i[]={p,p,p+1,p+w,p+w+1,p+w+1};
        const int64_t j[]={p+1,p+w,p+w+1,p+w+1,p+w+2,p+2*w+1};
        for(int k=0;k<6;k++){
            double sq=0;
            for(int d=0;d<3;d++){
                double delta=double(pos[plane*d+i[k]])-double(pos[plane*d+j[k]]);
                sq+=delta*delta;
            }
            if(!(sq<=limit*limit)){state|=2;break;}
        }
        if(state && unsigned(columns[x])<unsigned(w-1))flags[int64_t(y)*(w-1)+columns[x]]=uint8_t(state);
    }
}
