// A short, scan-tested bracket during close-up growth, on a frontier that has
// no mesh yet.
// CT is sampled at every address. Never interpolate values or ink probability.
#pragma once

namespace crack_line {
struct Scan {
    const B *const* cubes;
    int nz,ny,nx;
    const B* block(int z,int y,int x)const{
        if(unsigned(z)>=unsigned(nz*128)||unsigned(y)>=unsigned(ny*128)||unsigned(x)>=unsigned(nx*128))return nullptr;
        return cubes[((z>>7)*ny+(y>>7))*nx+(x>>7)];
    }
    float read(V a)const{
        int z=int(a.z),y=int(a.y),x=int(a.x);
        float dz=a.z-z,dy=a.y-y,dx=a.x-x;
        const B* v=block(z,y,x);
        if(!v)return -1;
        int offset=((z&127)<<14)|((y&127)<<7)|(x&127);
        if(((z&127)!=127)&&((y&127)!=127)&&((x&127)!=127)){
            v+=offset;
            float p=(v[0]*(1-dx)+v[1]*dx)*(1-dy)+(v[128]*(1-dx)+v[129]*dx)*dy;
            v+=16384;
            float q=(v[0]*(1-dx)+v[1]*dx)*(1-dy)+(v[128]*(1-dx)+v[129]*dx)*dy;
            return p*(1-dz)+q*dz;
        }
        float sum=0;
        for(int i=0;i<2;i++)for(int j=0;j<2;j++)for(int k=0;k<2;k++){
            const B* w=block(z+i,y+j,x+k);
            if(!w)return -1;
            sum+=w[(((z+i)&127)<<14)|(((y+j)&127)<<7)|((x+k)&127)]*(i?dz:1-dz)*(j?dy:1-dy)*(k?dx:1-dx);
        }
        return sum;
    }
};
struct Profile {
    float f[21];
    bool init(const float* raw,bool bank=false){
        float mean=0,sq=0;
        for(int k=0;k<21;k++){f[k]=bank?std::floor(raw[k]):raw[k];mean+=f[k];}
        mean/=21;
        for(float&v:f){v-=mean;sq+=v*v;}
        float inv=1/std::sqrt(std::max(sq,1.e-12f));
        for(float&v:f)v*=inv;
        return sq>=21*36;
    }
    float cc(const Profile&other)const{
        float r=0;
        for(int k=0;k<21;k++)r+=f[k]*other.f[k];
        return r;
    }
    bool read(const Scan&scan,V p,V n){
        float z[21];
        for(int i=0;i<21;i++){z[i]=scan.read(p+n*float(i-10));if(z[i]<0)return false;}
        return init(z,true);
    }
};
struct Line {
    V p[10],n[10];
    int steps;
    float margin,weakest;
    bool test(const Scan&scan,V start,V end,V a,V b,int count,int dx,int dy){
        if(count<2||count>9)return false;
        V d=end-start;
        const float dist=d.norm(),span=float(count*count*(dx*dx+dy*dy));
        if(dist>100.f||dist<.45f*.45f*span||dist>1.75f*1.75f*span||
           std::abs(d.dot(a))>1.5f||std::abs(d.dot(b))>1.5f||a.dot(b)<.91f)return false;
        Profile ct[10],low[10],high[10];p[0]=start;p[count]=end;n[0]=a;n[count]=b;
        if(!ct[0].read(scan,start,a)||!ct[count].read(scan,end,b)||ct[0].cc(ct[count])<.5f)return false;
        for(int i=1;i<count;i++){
            float w=float(i)/count;
            p[i]=start+d*w;n[i]=(a*(1-w)+b*w).unit();
            float z[33];
            for(int j=0;j<33;j++){
                z[j]=scan.read(p[i]+n[i]*float(j-16));
                if(!(z[j]>0))return false;
            }
            if(!ct[i].init(z+6))return false;
            low[i].init(z);high[i].init(z+12);
        }
        margin=weakest=1;
        for(int i=1;i<count;i++){
            float live=std::min(ct[i].cc(ct[i-1]),ct[i].cc(ct[i+1]));
            float wrong=std::max({low[i].cc(ct[i-1]),low[i].cc(ct[i+1]),high[i].cc(ct[i-1]),high[i].cc(ct[i+1])});
            if(live<.60f||live<=wrong+.06f)return false;
            margin=std::min(margin,live-wrong);weakest=std::min(weakest,live);
        }
        steps=count;
        return true;
    }
};
}
