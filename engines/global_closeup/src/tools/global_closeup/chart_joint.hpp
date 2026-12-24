#pragma once
#include "chart_contacts.hpp"
#include "contacts.hpp"
#include <set>

namespace gc::chart_joint {
using chart_contacts::Record;
using chart_contacts::IndexHeader;
inline UV centre(const Record &r){return (r.lo+r.hi)*.5;}

// Read only the charts reached by this solve. The same frozen layout
// supplies the trial fit. Never re-sample an accepted close-up as evidence.
struct Mesh {
    vector<Record> index;
    IndexHeader h{};
    std::ifstream xyz,tex,tri;
    void open(const fs::path &pool,size_t labels){
        auto path=pool/"stage6_repaired.vmesh";
        std::ifstream idx(pool/"stage6_repaired.vmesh.chartidx",std::ios::binary);
        read(idx,&h,1);
        check(!std::memcmp(h.magic,"VMCHIDX1",8)&&h.version==1&&h.flags==3&&
              h.n>0&&h.n<=labels&&h.nv<=INT32_MAX&&h.nf<=INT32_MAX&&
              h.bytes==fs::file_size(path)&&h.bytes==64+28*h.nv+12*h.nf,
              "invalid source chart index");
        index.resize(labels);
        u64 n=0,m=0;
        for(size_t i=0;i<h.n;++i){
            Record r;read(idx,&r,1);
            check(r.v0==n&&r.v1>n&&r.v1<=h.nv&&r.f0==m&&r.f1>=m&&r.f1<=h.nf&&
                  unsigned(r.chart)<labels&&!index[r.chart].v1,"invalid or repeated chart");
            n=r.v1;m=r.f1;index[r.chart]=r;
        }
        check(n==h.nv&&m==h.nf&&idx.peek()==EOF,"incomplete joint source");
        xyz.open(path,std::ios::binary);tex.open(path,std::ios::binary);tri.open(path,std::ios::binary);
    }
    void geometry(int k,vector<V> &p,vector<UV> &q,vector<Face> *faces=nullptr){
        auto &r=index.at(k);
        check(r.v1>r.v0,"missing chart geometry");
        xyz.seekg(64+12*r.v0);tex.seekg(64+12*h.nv+16*r.v0);
        p.resize(r.v1-r.v0);q.resize(p.size());
        read(xyz,p.data(),p.size());read(tex,q.data(),q.size());
        for(auto &u:q)u=u-centre(r);
        if(!faces)return;
        tri.seekg(64+28*h.nv+12*r.f0);
        faces->resize(r.f1-r.f0);
        read(tri,faces->data(),faces->size());
        for(auto &f:*faces)for(int *i:{&f.a,&f.b,&f.c}){
            check(unsigned(*i)>=r.v0&&unsigned(*i)<r.v1,"chart triangle leaves source");
            *i-=int(r.v0);
        }
    }
};

struct Box {
    UV lo{1e10,1e10},hi{-1e10,-1e10};
    void add(UV q){
        lo.x=std::min(lo.x,q.x);lo.y=std::min(lo.y,q.y);
        hi.x=std::max(hi.x,q.x);hi.y=std::max(hi.y,q.y);
    }
    double area()const{return (hi.x-lo.x)*(hi.y-lo.y);}
};
} // namespace gc::chart_joint
