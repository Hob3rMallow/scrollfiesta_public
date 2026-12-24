#pragma once
#include "seams.hpp"
extern "C" {
#include "common/zarr_u8.h"
#include "common/pipeline_constants.h"
}

namespace gc {
struct Scan {
    ZarrU8 z{};
    explicit Scan(const fs::path &p){check(!ZarrU8_open(&z,p.string().c_str()),"scan open "+p.string());}
    explicit Scan(const Scan &other){check(!ZarrU8_clone(&z,&other.z),"scanner clone");}
    Scan &operator=(const Scan &)=delete;
    ~Scan(){ZarrU8_close(&z);}
    bool missing=false;
    double tri(V p){
        long i=long(std::floor(p.z)),j=long(std::floor(p.y)),k=long(std::floor(p.x));
        double a=p.z-i,b=p.y-j,c=p.x-k;
        uint8_t raw[8];ZarrU8_get8(&z,i,j,k,raw);
        if(ZarrU8_get_present(&z,i,j,k)<0)missing=true;
        if((i&127)==127||(j&127)==127||(k&127)==127)
            for(int t=1;t<8;t++)if(ZarrU8_get_present(&z,i+t/4,j+(t/2)%2,k+t%2)<0)missing=true;
        auto at=[&](int t){return (1-b)*((1-c)*raw[t]+c*raw[t+1])+b*((1-c)*raw[t+2]+c*raw[t+3]);};
        return (1-a)*at(0)+a*at(4);
    }
};
struct Profile {
    uint8_t count=0,passed=0,absent=0,weak=0,far=0,ambiguous=0,trough=0,off_volume=0;
    float worst=0,minimum=1;
    bool clear()const{return passed>0&&count==passed;}
};
static_assert(sizeof(Profile)==16);
// Follow the same probability profile, ambiguity and CT trough tests as the
// assembly band snap (asm_piece_grow.inc). Here the path is prescribed by two
// measured boundaries. A peak cannot move either boundary or invent a link.
inline void profile(Scan &f0,Scan &raw,V p,V n,Profile &out){
    constexpr int K=int(2*ASM_GROW_SEARCH_VOX/ASM_GROW_STEP_VOX+1.5);
    constexpr int R=int(ASM_GROW_PROM_REACH_VOX/ASM_GROW_STEP_VOX+.5);
    double v[K],sm[K];
    auto offset=[](int k){return -ASM_GROW_SEARCH_VOX+k*ASM_GROW_STEP_VOX;};
    ++out.count;f0.missing=raw.missing=false;
    for(int k=0;k<K;k++)v[k]=f0.tri(p+n*float(offset(k)))/255.;
    if(f0.missing){out.off_volume++;return;}
    for(int k=0;k<K;k++)sm[k]=.25*v[std::max(0,k-1)]+.5*v[k]+.25*v[std::min(K-1,k+1)];
    auto peak=[&](int k){return sm[k]>=ASM_GROW_P_LO&&sm[k]>=sm[k-1]&&sm[k]>=sm[k+1];};
    auto prominence=[&](int k){
        double a=1,b=1;
        for(int i=std::max(k-R,0);i<k;i++)a=std::min(a,sm[i]);
        for(int i=k+1;i<=std::min(K-1,k+R);i++)b=std::min(b,sm[i]);
        return sm[k]-std::max(a,b);
    };
    int best=-1;
    for(int k=1;k<K-1;k++)if(peak(k)&&(best<0||std::abs(offset(k))<std::abs(offset(best))))best=k;
    if(best<0){out.absent++;return;}
    if(std::abs(offset(best))>ASM_GROW_BAND_SNAP_VOX){out.far++;return;}
    double strength=prominence(best);out.minimum=std::min(out.minimum,float(strength));
    if(strength<ASM_GROW_PROMINENCE){out.weak++;return;}
    for(int k=1;k<K-1;k++)if(k!=best&&std::abs(offset(k)-offset(best))<=ASM_GROW_AMBIG_VOX&&
                             peak(k)&&prominence(k)>=strength*ASM_GROW_AMBIG_RATIO){
        out.ambiguous++;return;
    }
    double curvature=sm[best-1]-2*sm[best]+sm[best+1];
    double d=offset(best);
    if(curvature< -1.e-12)d+=ASM_GROW_STEP_VOX*std::clamp(.5*(sm[best-1]-sm[best+1])/curvature,-.5,.5);
    out.worst=std::max(out.worst,float(std::abs(d)));
    V center=p+n*float(d);double c0=raw.tri(center),pos=0,neg=0;
    for(float x:{1.f,1.5f,2.f,2.5f}){
        pos=std::max(pos,raw.tri(center+n*x));
        neg=std::max(neg,raw.tri(center-n*x));
    }
    if(raw.missing)out.off_volume++;
    else if(std::min(pos,neg)-c0>=ASM_GROW_CT_GAP)out.trough++;
    else out.passed++;
}
inline u64 morton(V p){
    u64 x=u64(std::max(0.f,p.x)),y=u64(std::max(0.f,p.y)),z=u64(std::max(0.f,p.z)),key=0;
    for(int i=3;i<21;i++){
        int bit=3*(i-3);
        key|=((x>>i)&1)<<bit;
        key|=((y>>i)&1)<<(bit+1);
        key|=((z>>i)&1)<<(bit+2);
    }
    return key;
}
inline int centre_samples(float gap){return std::max(1,int(std::ceil(gap/2.)));}
// At a jagged corner the two grid edges may be nearly perpendicular.
// Require short, nearly coplanar gaps and two additional off-centre paths.
// A standard middle-only profile can never qualify an oblique contact.
inline bool corner_shape(float gap,float deviation,float cosine,float facing){
    return gap>=.25f&&gap<=12.f&&deviation>=0&&deviation<=1.25f&&
           cosine>=.96f&&facing>=-.5f&&facing<.38f;
}
inline bool corner_profile(const EdgeMatch &m,const Profile &p){
    return corner_shape(m.gap,m.deviation,m.cosine,m.facing)&&p.count==3*centre_samples(m.gap)+4;
}
inline bool usable_alignment(const EdgeMatch &m,const Profile &p){
    return (m.cosine>=.93f&&m.facing>=.38f&&m.deviation<=1.5f)||
           (corner_profile(m,p)&&p.clear());
}
// The original profile IDs must remain valid for all installed seams.
// New records form a suffix only. Reject a mismatched edge table before
// any fit consumes new evidence.
inline void append_contacts(const fs::path &extra,const Coast &coast,vector<EdgeMatch> &matches,
                            vector<Profile> &profiles){
    if(extra.empty())return;
    auto incoming=load<EdgeMatch>(extra/"new_matches.bin");
    auto survey=load<Profile>(extra/"new_profiles.bin");
    check(matches.size()==profiles.size()&&incoming.size()==survey.size()&&
          matches.size()+incoming.size()<INT32_MAX,"incomplete scan supplement");
    for(size_t k=0;k<incoming.size();k++){
        auto &e=incoming[k];auto &p=survey[k];
        if(coast.boundary.at(e.first).component>=coast.boundary.at(e.second).component||
           !(e.gap>=.25f&&e.gap<=32.f&&e.deviation>=0&&e.deviation<=1.5f&&
             e.cosine>=.93f&&(e.facing>=.38f||corner_profile(e,p)))||p.count==0||p.passed>p.count)
            throw std::runtime_error("incompatible edge survey");
    }
    matches.insert(matches.end(),incoming.begin(),incoming.end());
    profiles.insert(profiles.end(),survey.begin(),survey.end());
}
struct SpanProbe {V a,b,n0,n1;};
struct Flanks {V a,b;};
inline vector<Profile> sample_profiles(const Scan &probability_source,const Scan &ct_source,
                                        const vector<SpanProbe> &jobs,vector<std::pair<u64,int>> &order,int threads,
                                        const vector<Flanks> *flanks=nullptr){
    check(!flanks||flanks->empty()||flanks->size()==jobs.size(),"missing corner probes");
    check(threads>0&&threads<=16&&jobs.size()==order.size(),"invalid scan batches");
    std::sort(order.begin(),order.end());
    std::cout<<"sampling "<<jobs.size()<<" spans at "<<seconds()<<" s"<<std::endl;
    vector<Profile> profiles(jobs.size());
    std::atomic<size_t> next{0},done{0},accepted{0};
    parallel(threads,threads,[&](size_t){
        auto f=std::make_unique<Scan>(probability_source),raw=std::make_unique<Scan>(ct_source);
        for(;;){
            size_t i=next.fetch_add(64);
            if(i>=order.size())break;
            int valid=0;
            for(size_t j=i;j<std::min(i+64,order.size());j++){
                int k=order[j].second;auto &s=jobs[k];auto &out=profiles[k];
                auto path=[&](V a,V b,int n){
                    for(int l=0;l<n;l++){
                        float t=(l+.5f)/n;
                        profile(*f,*raw,a+(b-a)*t,unit(s.n0+(s.n1-s.n0)*t),out);
                    }
                };
                int n=centre_samples(len(s.b-s.a));
                path(s.a,s.b,n);
                if(flanks&&!flanks->empty()){
                    auto q=(*flanks)[k];
                    // Opposite edge directions. Probe the two sides of the
                    // strip at quarter and three-quarter edge length. Two
                    // more steps cover the extra length on diagonal edges.
                    if(norm2(q.a)>0&&norm2(q.b)>0){
                        path(s.a+q.a,s.b-q.b,n+2);
                        path(s.a-q.a,s.b+q.b,n+2);
                    }
                }
                valid+=out.clear();
            }
            accepted+=valid;
            auto n=++done;
            if(n%4096==0)std::cout<<"read "<<n*64<<"/"<<jobs.size()<<" all probes pass "<<accepted
                                  <<" at "<<seconds()<<" s"<<std::endl;
        }
        check(!f->z.allocation_failed&&!raw->z.allocation_failed,"scanner allocation failed");
    });
    std::cout<<"cleared "<<accepted<<" of "<<profiles.size()<<" at "<<seconds()<<" s"<<std::endl;
    return profiles;
}
inline void check_evidence(const fs::path &base,const fs::path &dir,const fs::path &probability,
                           const fs::path &ct,int threads){
    check(threads>0&&threads<=16&&!fs::exists(dir/"profiles.bin"),"evidence settings");
    Scan probability_source(probability),ct_source(ct);
    vector<SpanProbe> jobs;
    vector<std::pair<u64,int>> order;
    {
        auto matches=load<EdgeMatch>(dir/"matches.bin");
        auto half=load<Exposed>(dir/"halfedges.bin");
        auto stem=base/"result"/"global_surface";
        std::ifstream mesh(stem.string()+".vmesh",std::ios::binary);
        uint64_t nv,nf;check(!gc_dimensions((stem.string()+".vmesh").c_str(),&nv,&nf),"profile input");
        vector<V> xyz(nv),normals=load<V>(stem.string()+"_nrm.f32");
        check(normals.size()==nv,"missing normals");mesh.seekg(64);read(mesh,xyz.data(),nv);
        jobs.reserve(matches.size());order.reserve(matches.size());
        for(int j=0;j<int(matches.size());j++){
            auto &match=matches[j];auto a=half.at(match.first),b=half.at(match.second);
            auto mid=[&](Exposed h){return (xyz.at(h.u)+xyz.at(h.v))*.5f;};
            auto normal=[&](Exposed h){return unit(normals.at(h.u)+normals.at(h.v));};
            jobs.push_back({mid(a),mid(b),normal(a),normal(b)*(match.cosine>=0?1.f:-1.f)});
            order.emplace_back(morton((mid(a)+mid(b))*.5f),j);
        }
    }
    auto profiles=sample_profiles(probability_source,ct_source,jobs,order,threads);
    save_data(dir/"profiles.partial",profiles);fs::rename(dir/"profiles.partial",dir/"profiles.bin");
}
} // namespace gc
