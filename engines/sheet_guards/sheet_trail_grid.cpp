// A separate two-voxel lattice for each joined physical region. Never span sheet gutters.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

struct Point { double x,y; };
struct Face { int32_t i,j,k; };
struct Grid { int64_t region,u,v,w,h,offset; };
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// Face numbers are one-based, with measured faces first. Overlap never overwrites an
// earlier source. Window coordinates are absolute doubles even on 13M-column sheets.
API int sheet_grid(uint32_t *index,const Grid *grids,int ng,const int *by_u,int width,
                   const Point *uv,int nv,const Face *faces,int begin,int end,uint32_t bias) {
    for(int i=begin;i<end;++i){
        const Face f=faces[i];
        if(unsigned(f.i)>=unsigned(nv)||unsigned(f.j)>=unsigned(nv)||unsigned(f.k)>=unsigned(nv))return -1;
        const Point a=uv[f.i],b=uv[f.j],c=uv[f.k];
        if(!std::isfinite(a.x+a.y+b.x+b.y+c.x+c.y))return -2;
        const int col=int(std::floor(a.x));
        if(unsigned(col)>=unsigned(width)||unsigned(by_u[col])>=unsigned(ng))return -3;
        const Grid &g=grids[by_u[col]];
        const double e=b.x-a.x,l=b.y-a.y,m=c.x-a.x,n=c.y-a.y,det=e*n-l*m;
        if(std::abs(det)<1e-12)continue;
        const int x0=int(std::ceil((std::min({a.x,b.x,c.x})-g.u)*.5));
        const int x1=int(std::floor((std::max({a.x,b.x,c.x})-g.u)*.5));
        const int y0=int(std::ceil((std::min({a.y,b.y,c.y})-g.v)*.5));
        const int y1=int(std::floor((std::max({a.y,b.y,c.y})-g.v)*.5));
        if(x0<0 || y0<0 || x1>=g.w || y1>=g.h)return -4;
        for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
            uint32_t &o=index[g.offset+y*g.w+x];
            if(o)continue;
            const double u=g.u+2*x-a.x,v=g.v+2*y-a.y;
            const double s=(u*n-v*m)/det,t=(v*e-u*l)/det;
            if(s>=-1e-9 && t>=-1e-9 && s+t<=1.000000001)o=bias+i+1;
        }
    }
    return 0;
}
