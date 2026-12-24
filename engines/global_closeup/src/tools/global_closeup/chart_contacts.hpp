#pragma once
#include "common.hpp"
#include <unordered_map>

namespace gc::chart_contacts {
// Recover correspondences *before* an unfortunate choice of section poses can
// hide them. Only the measured triangle boundary participates. A halo, prior
// chart ownership or an extrapolated grid cell cannot create a contact here.
struct Record {
    int chart,pad;
    u64 v0,v1,f0,f1;
    double box[6];
    UV lo,hi;
};
struct IndexHeader {
    char magic[8];u32 version,flags;
    u64 nv,nf,bytes,chart_bytes,mtime,n;
};
static_assert(sizeof(Record)==120 && sizeof(IndexHeader)==64);

struct Sample {
    V p,n,u;
    float x,y;
    int chart;
    UV project(V d)const{return {x+dot(u,d),y+dot(cross(n,u),d)};}
};
struct Vertex {
    V n{},u{};
    int ends=0;
};
struct Source {
    vector<Record> records;
    vector<Sample> rim;
    vector<size_t> offsets;
    // Accumulating the two other vertices at every corner modulo two
    // cancels interior edges. A nonzero residue implies unpaired boundary
    // edges. A degenerate fan can only lose support, never invent it.
    void gather(size_t k,const V *x,const UV *uv,const Face *f,vector<Sample> &result)const{
        auto &r=records[k];
        vector<Vertex> v(size_t(r.v1-r.v0));
        for(size_t j=0;j<r.f1-r.f0;++j){
            int a=f[j].a-int(r.v0),b=f[j].b-int(r.v0),c=f[j].c-int(r.v0);
            if(unsigned(a)>=v.size()||unsigned(b)>=v.size()||unsigned(c)>=v.size())
                throw std::runtime_error("contact face outside indexed chart");
            v[a].ends^=b^c;v[b].ends^=c^a;v[c].ends^=a^b;
            auto s=uv[b]-uv[a],t=uv[c]-uv[a];
            V e=x[b]-x[a],h=x[c]-x[a];
            double d=det(s,t);
            V n=cross(e,h)*(d>0?1.f:-1.f);
            float mass=len(n);
            if(mass<1.e-6f || std::abs(d)<.25*mass || std::abs(d)>4*mass)continue;
            V u=(e*float(t.y)-h*float(s.y))*float(mass/d);
            for(int i:{a,b,c}){v[i].n=v[i].n+n;v[i].u=v[i].u+u;}
        }
        UV center=(r.lo+r.hi)*.5;
        for(size_t j=0;j<v.size();++j)if(v[j].ends){
            V n=unit(v[j].n),u=unit(v[j].u-n*dot(n,v[j].u));
            if(norm2(n)<.99f||norm2(u)<.99f)continue;
            UV q=uv[j]-center;
            result.push_back({x[j],n,u,float(q.x),float(q.y),r.chart});
        }
    }
    void open(const fs::path &pool,int threads){
        auto path=pool/"stage6_repaired.vmesh";
        std::ifstream idx(pool/"stage6_repaired.vmesh.chartidx",std::ios::binary);
        IndexHeader h{}; read(idx,&h,1);
        check(!std::memcmp(h.magic,"VMCHIDX1",8)&&h.version==1&&h.flags==3&&h.n>0&&
              h.n<=h.nv&&h.nv<INT32_MAX&&h.nf<INT32_MAX&&h.bytes==64+28*h.nv+12*h.nf&&
              fs::file_size(path)==h.bytes&&h.chart_bytes==4*h.nv&&
              fs::file_size(pool/"stage6_repaired_chart.i32")==h.chart_bytes,
              "invalid contact mesh index");
        records.resize(h.n);read(idx,records.data(),records.size());
        check(idx.peek()==EOF,"trailing chart records");
        u64 end=0,faces=0;
        for(auto &r:records){
            check(r.v0==end&&r.v1>r.v0&&r.v1<=h.nv&&r.f0==faces&&r.f1>=faces&&r.f1<=h.nf&&r.chart>=0,
                  "noncontiguous input chart");
            end=r.v1;faces=r.f1;
        }
        check(end==h.nv&&faces==h.nf,"incomplete contact index");
        std::ifstream xyz(path,std::ios::binary),tex(path,std::ios::binary),tri(path,std::ios::binary);
        std::ifstream lab(pool/"stage6_repaired_chart.i32",std::ios::binary);
        xyz.seekg(64);tex.seekg(64+12*h.nv);tri.seekg(64+28*h.nv);
        offsets.reserve(h.n+1);rim.reserve(h.nv/3);
        for(size_t k=0;k<h.n;){
            size_t hi=k+1;
            while(hi<h.n&&records[hi].v1-records[k].v0<=2000000)++hi;
            u64 a=records[k].v0,b=records[k].f0;
            vector<V> x(records[hi-1].v1-a);vector<UV> uv(x.size());vector<int> id(x.size());
            vector<Face> f(records[hi-1].f1-b);
            read(xyz,x.data(),x.size());read(tex,uv.data(),uv.size());
            read(tri,f.data(),f.size());read(lab,id.data(),id.size());
            vector<vector<Sample>> rows(hi-k);
            parallel(threads,hi-k,[&](size_t i){
                auto &r=records[k+i];
                for(size_t j=r.v0-a;j<r.v1-a;++j)if(id[j]!=r.chart)
                    throw std::runtime_error("mismatched contact chart");
                if(r.f1>r.f0)gather(k+i,x.data()+(r.v0-a),uv.data()+(r.v0-a),f.data()+(r.f0-b),rows[i]);
            });
            for(auto &row:rows){
                offsets.push_back(rim.size());rim.insert(rim.end(),row.begin(),row.end());
            }
            if(k/100000!=hi/100000)std::cout<<"contacts: read "<<hi<<" charts "<<rim.size()<<" rim vertices "<<seconds()<<" s"<<std::endl;
            k=hi;
        }
        offsets.push_back(rim.size());
        check(rim.size()<INT32_MAX,"too many chart boundary vertices");
    }
};

struct Link {
    int a,b,samples;
    float span,rms,gap,offset,cosine,angle;
    float ax,ay,bx,by;
};
static_assert(sizeof(Link)==52);
struct Match {int i,j;float distance;};
struct Hash {
    const Source &src;
    vector<int> head,next;
    static constexpr float cell=10.f, radius=4.5f;
    size_t bucket(int x,int y,int z)const{
        return ((u32(x)*73856093u)^(u32(y)*19349663u)^(u32(z)*83492791u))&(head.size()-1);
    }
    static int coord(float x){return int(std::floor(x/cell));}
    explicit Hash(const Source &s):src(s),next(s.rim.size()){
        size_t count=1;
        while(count<s.rim.size()/2)count*=2;
        head.assign(count,-1);
        for(int i=0;i<int(s.rim.size());++i){
            auto p=s.rim[i].p;
            auto &list=head[bucket(coord(p.x),coord(p.y),coord(p.z))];
            next[i]=list;list=i;
        }
    }
    void fit(const vector<Match> &matches,vector<Link> &out)const{
        if(matches.size()<3)return;
        // Project both samples to the midpoint in their own tangent
        // frames. Aligning the raw endpoints would squeeze every trim gap.
        UV sa{},sb{};double xx=0,xy=0,mass=0;
        V lo{1e9f,1e9f,1e9f},hi{-1e9f,-1e9f,-1e9f};
        double gap=0,dev=0,facing=0;
        for(auto m:matches){
            auto &a=src.rim[m.i],&b=src.rim[m.j];
            auto d=b.p-a.p;
            auto u=a.project(d*.5f),v=b.project(d*(-.5f));
            sa=sa+u;sb=sb+v;
            xx+=dot(v,u);xy+=det(v,u);mass+=norm2(u)+norm2(v);
            auto p=(a.p+b.p)*.5f;
            lo={std::min(lo.z,p.z),std::min(lo.y,p.y),std::min(lo.x,p.x)};
            hi={std::max(hi.z,p.z),std::max(hi.y,p.y),std::max(hi.x,p.x)};
            gap+=len(d);dev+=std::max(std::abs(dot(d,a.n)),std::abs(dot(d,b.n)));facing+=dot(a.n,b.n);
        }
        int n=int(matches.size());double k=1./n;
        xx-=dot(sb,sa)*k;xy-=det(sb,sa)*k;mass-=(norm2(sa)+norm2(sb))*k;
        double spread=std::hypot(xx,xy);
        double rms=std::sqrt(std::max(0.,(mass-2*spread)*k));
        float span=len(hi-lo);
        if(span<4||spread<4||rms>2.)return;
        auto f=matches.front();
        out.push_back({src.rim[f.i].chart,src.rim[f.j].chart,n,span,float(rms),
            float(k*gap),float(k*dev),float(k*facing),float(std::atan2(xy,xx)),
            float(k*sa.x),float(k*sa.y),float(k*sb.x),float(k*sb.y)});
    }
    void find(size_t k,vector<Link> &out)const{
        std::unordered_map<int,vector<Match>> hits;
        for(int i=int(src.offsets[k]);i<int(src.offsets[k+1]);++i){
            auto &a=src.rim[i];
            auto p=a.p;
            for(int x=coord(p.x-radius);x<=coord(p.x+radius);++x)
            for(int y=coord(p.y-radius);y<=coord(p.y+radius);++y)
            for(int z=coord(p.z-radius);z<=coord(p.z+radius);++z){
                for(int j=head[bucket(x,y,z)];j>=0;j=next[j]){
                    auto &b=src.rim[j];
                    if(b.chart<=a.chart)continue;
                    auto d=b.p-p;
                    float ds=norm2(d);
                    if(ds>radius*radius||dot(a.n,b.n)<.88f||
                       std::max(std::abs(dot(d,a.n)),std::abs(dot(d,b.n)))>1.15f)continue;
                    auto &m=hits[b.chart];
                    if(m.empty()||m.back().i!=i)m.push_back({i,j,ds});
                    else if(ds<m.back().distance)m.back()={i,j,ds};
                }
            }
        }
        for(auto &h:hits){
            auto &pairs=h.second;
            if(pairs.size()<3)continue;
            // A fan of almost coincident vertices cannot vote for a seam
            // by all projecting onto one point of the receiving chart.
            std::sort(pairs.begin(),pairs.end(),[](Match a,Match b){
                return std::tie(a.j,a.distance,a.i)<std::tie(b.j,b.distance,b.i);
            });
            pairs.erase(std::unique(pairs.begin(),pairs.end(),[](Match a,Match b){return a.j==b.j;}),pairs.end());
            fit(pairs,out);
        }
        std::sort(out.begin(),out.end(),[](const Link &a,const Link &b){return a.b<b.b;});
    }
};
inline void run(const fs::path &layout,const fs::path &out,int threads){
    check(threads>=1&&threads<=64&&!fs::exists(out),"invalid chart contact output");
    Source s;s.open(layout,threads);
    Hash hash(s);
    std::cout<<"indexed "<<s.rim.size()<<" boundary vertices at "<<seconds()<<" s"<<std::endl;
    auto temp=out;temp+=".partial";
    std::ofstream save(temp,std::ios::binary);
    size_t n=0;
    for(size_t lo=0;lo<s.records.size();lo+=25000){
        auto count=std::min(size_t(25000),s.records.size()-lo);
        vector<vector<Link>> batch(count);
        parallel(threads,count,[&](size_t i){hash.find(lo+i,batch[i]);});
        for(auto &r:batch){write(save,r.data(),r.size());n+=r.size();}
        if(lo%100000==0)std::cout<<"measured "<<lo+count<<" charts, "<<n<<" links at "<<seconds()<<" s"<<std::endl;
    }
    save.close();check(save.good(),"incomplete chart contacts");
    fs::rename(temp,out);
}
} // namespace gc::chart_contacts
