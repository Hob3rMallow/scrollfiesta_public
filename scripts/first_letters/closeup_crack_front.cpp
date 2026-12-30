// In-ring crack repair. Build as a separate library with C++17 and OpenMP.
// Every repair and every descendant remains a proposal until the global audit.
#include "closeup_owned_audit.cpp"
#include "closeup_crack_line.h"

namespace wave {
using namespace crack_line;
enum Origin:B { ordinary=0, crack=1, beyond=2 };
struct Item {
    Pixel site;
    int origin;
};
static_assert(sizeof(Item)==48);
struct Expanding:Front {
    Scan scan;
    bool repair=true;
    int maximum=8;
    std::vector<B> mode;
    std::vector<int> retry;
    V normal(const Node&a)const{return a.u.cross(a.v).unit()*(seeds[a.seed].hand<0?-1.f:1.f);}
    int cell(int x,int y)const{return x>=0&&x<w&&y>=0&&y<h?index[x*h+y]:0;}
    bool free(int x,int y)const{return mask(x,y,0)&&cell(x,y)<=0;}
    // Compare proposed corners with the already committed part of this wave.
    // Evaluate the sign in the handedness of the local tangent frame.
    bool compatible(int x,int y,V p,V n,float sign)const{
        for(int ax:{1,-1})for(int ay:{1,-1}){
            int h0=cell(x+ax,y),v0=cell(x,y+ay),d0=cell(x+ax,y+ay);
            for(int id:{h0,v0})if(id>0){
                const Node&m=accepted[id-1];V delta=p-m.p,n2=normal(m);
                if(delta.norm()>4.5f*4.5f||delta.norm()<.20f||std::abs(delta.dot(n))>1.5f||
                   std::abs(delta.dot(n2))>1.5f||n.dot(n2)<.86f)return false;
            }
            for(auto pair: {std::array<int,2>{h0,v0},std::array<int,2>{h0,d0},std::array<int,2>{d0,v0}}){
                if(pair[0]<=0||pair[1]<=0)continue;
                const auto &a=accepted[pair[0]-1],&b=accepted[pair[1]-1];
                V cross=(a.p-p).cross(b.p-p)*float(ax*ay)*sign;
                if(cross.dot(n)<=.01f||cross.dot(normal(a))<=.01f||cross.dot(normal(b))<=.01f)return false;
            }
        }
        return true;
    }
    bool landing(const Node&a,V u,int k,V&out)const{
        CloseupF0BridgeOpts opts;cf_profile_defaults(&opts);
        double raw[3],n[3],p[3];
        (a.p+u*float(k)).copy(p);normal(a).copy(n);
        // The missing segment is verified by the CT line test, never by F0
        // extrapolation alone. This probe only determines the opposing bank.
        if(cf_snap(&ctx->f0,&opts,p,n,p,raw)!=CF_OK)return false;
        out=read3(raw);return true;
    }
    bool bridge(int site,int ax,int ay){
        int x=site/h,y=site%h,begin=cell(x-ax,y-ay);
        if(begin<=0)return false;
        Node a=accepted[begin-1];
        if(a.depth+2>limit||mode[begin-1]==crack)return false;
        V u=a.u*float(ax)+a.v*float(ay),n=normal(a);
        V b={},m=n;int len=0;bool measured=false;
        // First use an observed opposing bank. Never cross a forbidden pixel.
        int reach=0;
        for(int i=2;i<=maximum+1;i++){
            int X=x+(i-1)*ax,Y=y+(i-1)*ay;
            int id=cell(X,Y);
            if(id>0){
                const auto &c=accepted[id-1];
                if(mode[id-1]==crack)return false;
                b=c.p;m=normal(c);len=i;measured=true;break;
            }
            if(!free(X,Y))break;
            reach=i;
        }
        if(!measured){
            if(ax*ay||reach<2||a.depth<2)return false;
            // A true gap at the front has no opposing TIFF pixel yet. Require
            // two consecutive F0-supported sites with stable continuation.
            for(int i=2;i<=reach&&a.depth+i<=limit;i++){
                if(!landing(a,u,i,b))continue;
                V c;int X=x+i*ax,Y=y+i*ay;
                if(!free(X,Y)||!landing(a,u,i+1,c)||(c-b-u).norm()>.7f)continue;
                len=i;break;
            }
        }
        if(!len||a.depth+len>limit)return false;
        ++stats[24+int(!measured)];
        Line line;
        if(!line.test(scan,a.p,b,n,m,len,ax,ay))return false;
        ++stats[26+int(!measured)];
        int stop=len-int(measured),owner=a.seed;
        float sign=seeds[owner].hand<0?-1.f:1.f;
        size_t start=accepted.size();
        for(int i=1;i<=stop;i++){
            int X=x+(i-1)*ax,Y=y+(i-1)*ay,loc=X*h+Y;
            if(!compatible(X,Y,line.p[i],line.n[i],sign)){
                for(size_t k=start;k<accepted.size();++k)index[accepted[k].site]=-1;
                accepted.resize(start);mode.resize(start);
                ++stats[28];return false;
            }
            V U=(a.u-line.n[i]*a.u.dot(line.n[i])).unit();
            V V0=line.n[i].cross(U).unit()*sign;
            auto cost=uint16_t(70+3*(a.depth+i)+std::lround(100*(1.-line.weakest)));
            accepted.push_back({line.p[i],U,V0,owner,loc,uint16_t(a.depth+i),cost,0,0,0});
            mode.push_back(i==len?beyond:crack);
            index[loc]=int(accepted.size());
        }
        for(size_t i=start;i<accepted.size();i++)wave.push_back(accepted[i].site);
        ++stats[29+int(!measured)];stats[31]+=len-1;
        return true;
    }
    void run20(){
        provisional=true;start();mode.assign(accepted.size(),ordinary);
        while(!wave.empty()){
            next.clear();
            for(int site:wave)for(int d=0;d<4;d++){
                if(!adjacent(site,d))continue;
                int q=site+dx[d];
                if(index[q]>0||index[q]==-2||!mask(q/h,q%h,0))continue;
                // A newly arrived bank may rescue a previously rejected site.
                index[q]=-2;next.push_back(q);
            }
            retry.clear();wave.clear();
            for(int site:next){
                size_t before=accepted.size();index[site]=-1;
                propose(site);
                if(before==accepted.size()){retry.push_back(site);continue;}
                auto &a=accepted.back();B kind=ordinary;
                for(int d=0;d<4;d++)if(adjacent(site,d)){
                    int k=index[site+dx[d]];
                    if(k>0 && accepted[k-1].seed==a.seed && mode[k-1])kind=beyond;
                }
                // A stable CT column on a measured F0 path can renew the
                // unsupported-distance budget even away from any old mesh.
                if(a.gap>=48&&a.gap%8==0){
                    Profile c;
                    V n=normal(a);
                    if(c.read(scan,a.p,n)){
                        Profile b;bool ok=false;
                        for(int d=0;d<4&&!ok;d++)if(adjacent(site,d)){
                            int k=index[site+dx[d]];
                            if(k>0&&accepted[k-1].seed==a.seed){
                                const Node&o=accepted[k-1];
                                ok=b.read(scan,o.p,normal(o))&&c.cc(b)>.75f;
                            }
                        }
                        if(ok){a.gap=0;++stats[32];}
                    }
                }
                mode.push_back(kind);
            }
            for(int site:next)if(index[site]<-1){
                index[site]=-1-index[site];wave.push_back(site);
            }
            if(repair)for(int q:retry)if(index[q]<=0){
                if(bridge(q,1,0)||bridge(q,-1,0)||bridge(q,0,1)||bridge(q,0,-1))continue;
                if(bridge(q,1,1)||bridge(q,-1,1)||bridge(q,1,-1)||bridge(q,-1,-1))continue;
            }
        }
    }
    // After the entire front stops, remove claims on earlier placements.
    // The full joint triangle and transfer checks follow across all rows.
    int produce(int l,int r,const char* file){
        if(accepted.size()!=mode.size())return -3;
        for(size_t i=0;i<accepted.size();i++){
            Node &a=accepted[i];if(!a.depth)continue;
            int X=a.site/h+x0;
            if(X>=l&&X<r)++stats[33+mode[i]];
            int owner=seeds[a.seed].owner();
            bool ok=ctx->grid.each(a.p,1.76f,[&](Ref ref,float ds){
                if(ref.id<=0)return true;
                return ds>(owner+1==ref.id?.81f:3.0625f);
            });
            if(!ok)index[a.site]=0;
        }
        FILE*fp=std::fopen(file,"wb");if(!fp)return -4;
        std::vector<int> component;
        std::vector<Item> part;
        for(const Node&a:accepted){
            if(!a.depth||index[a.site]<=0)continue;
            int touches=0;component.clear();component.push_back(a.site);index[a.site]*=-1;
            for(size_t k=0;k<component.size();k++){
                int site=component[k];
                for(int d=0;d<4;d++)if(adjacent(site,d)){
                    int q=site+dx[d];
                    if(mask(q/h,q%h,1)){touches++;continue;}
                    if(index[q]>0){component.push_back(q);index[q]*=-1;}
                }
            }
            if(component.size()<24||touches<2)continue;
            part.clear();
            for(int site:component){
                int X=site/h+x0,Y=site%h;if(X<l||X>=r)continue;
                int k=-index[site]-1;const auto&b=accepted[k];
                Pixel v{X,Y,seeds[b.seed].owner(),b.p,normal(b),b.depth,b.confidence,b.support};
                part.push_back({v,mode[k]});++stats[37+mode[k]];
            }
            if(!part.empty()&&std::fwrite(part.data(),sizeof(Item),part.size(),fp)!=part.size()){std::fclose(fp);return -5;}
        }
        return std::fclose(fp)?-6:0;
    }
};
}
// cubes: one pointer per 128^3 block of the scan, from the scan's origin, in
// ZYX order. shape: the number of blocks in Z, Y and X. A null block is missing.
API int crack_wave(Context*ctx,const B*const*cubes,const int*shape,const B*mask,int width,int height,const Seed*seeds,int count,
                   int l,int r,int limit,int maximum,const char*file,int64_t*stats)try{
    if(!ctx||!cubes||!shape||!mask||!seeds||!file||!stats||maximum<0||maximum>8||limit<1||limit>4096||
       height<=0||l<0||l>=r||r>width||shape[0]<1||shape[1]<1||shape[2]<1)return -1;
    wave::Expanding f;f.ctx=ctx;f.scan={cubes,shape[0],shape[1],shape[2]};f.limit=limit;f.maximum=maximum;f.repair=maximum>0;
    f.x0=std::max(0,l-limit-10);f.w=std::min(r+limit+10,width)-f.x0;
    f.h=height;f.stride=(height+7)/8;f.stats=stats;f.seeds=seeds;f.frame=mask;f.index.resize(f.w*height);
    for(int k=0;k<count;k++)f.seed(k);
    f.run20();return f.produce(l,r,file);
}catch(...){return -2;}
