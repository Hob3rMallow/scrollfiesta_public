#include "closeup_crack_front.cpp"
#undef NDEBUG        // the checks below have to run in a Release build too
#include <cassert>
int main(){
    std::vector<B> bits(128*128*16),frame(128*2*16),raw(128*128*128,20);
    for(int z=59;z<=61;z++){
        for(int y=0;y<128;y++)for(int x=0;x<128;x++)if(x<42||x>47)
            bits[(z*128+y)*16+x/8]|=B(1<<(x%8));
        std::fill(raw.begin()+z*16384,raw.begin()+(z+1)*16384,180);
    }
    const B*cubes[]={raw.data()};
    frame[32*32+16+4]=1;
    for(int x=33;x<=84;x++)frame[x*32+4]=1;
    V p[]={{60,32,32}};Seed seed{32,32,p[0],{0,0,1},{0,1,0},1,0,0};
    UV uv[]={{0,0}};B used[]={1};int box[]={0,0,0,1,1,1};double mid[]={1};
    int64_t stats[56]={};
    Context*g=ownership_open(bits.data(),box,p,uv,1,mid,1,used,nullptr,0,stats);assert(g);
    auto sample=[&](bool repair,int last,int inserted,int limit=200){
        wave::Expanding f{};
        f.scan={cubes,1,1,1};f.repair=repair;f.limit=limit;f.ctx=g;f.w=f.h=128;f.stride=16;
        f.index.resize(128*128);f.frame=frame.data();f.seeds=&seed;
        std::memset(stats,0,sizeof(stats));f.stats=stats;f.seed(0);f.run20();
        assert(f.accepted.back().site/128==last);
        assert(stats[31]==inserted);
        assert(f.accepted.size()==size_t(last-31));
        for(int x=32;x<=last;++x){
            const auto &a=f.accepted[x-32];
            assert(a.depth<=limit && a.site==x*128+32);
            // Half-voxel profile steps can move the fitted midpoint within
            // the expected cell. Check the actual scan address.
            assert(std::lround(a.p.x)==x && std::lround(a.p.y)==32 && std::lround(a.p.z)==60);
        }
        if(inserted)assert(f.mode.back()==wave::beyond);
        if(inserted&&last>=56){
            // A genuine propagation across the gap can still hit a prior
            // source in another row. Arbitrate the resulting physical claims.
            const auto &a=f.accepted[53-32];
            Pixel q[]={{8,19,7,a.p,f.normal(a)},{53,32,0,a.p,f.normal(a)},
                       {56,32,0,f.accepted[56-32].p,f.normal(a)}};
            B rows[]={7,1,1},deny[3]={},lost[3]={};
            int ranks[8]={};
            Map* m=map_open(box,q,3,rows);assert(m);
            assert(resolve_claims(m,ranks,deny,lost,1,2)==1);
            assert(!lost[0]&&lost[1]&&!lost[2]);
            assert(resolve_claims(m,ranks,lost,deny,1,2)==0);
            map_close(m);
        }
    };
    sample(false,41,0);sample(true,84,6);
    sample(true,41,0,15);sample(true,50,6,18);
    auto band=[&](int x0,int x1,bool present){
        for(int z=59;z<=61;z++)for(int x=x0;x<=x1;x++){
            B& v=bits[(z*128+32)*16+x/8];
            if(present)v|=B(1<<(x%8));else v&=B(~(1<<(x%8)));
        }
    };
    // Normal growth can reach another break. The configured bound still
    // applies independently at each crossing.
    band(60,63,false);sample(true,84,10);band(60,63,true);
    band(43,47,true);sample(true,84,1);
    band(43,49,false);sample(true,84,8);
    band(50,50,false);sample(true,41,0);band(48,50,true);
    // A section crossing the frame boundary cannot be a bridge.
    frame[45*32+4]=0;sample(true,41,0);frame[45*32+4]=1;
    // A nearby but wrong layer has a displaced CT profile.
    for(int z=0;z<128;z++)raw[z*16384+32*128+44]=z>=65&&z<=67?180:20;
    sample(true,41,0);
    for(int z=0;z<128;z++)raw[z*16384+32*128+44]=0;
    sample(true,41,0);
    cubes[0]=nullptr;sample(true,41,0);
    int shape[]={1,1,1},none[]={1,0,1};
    assert(crack_wave(g,cubes,nullptr,frame.data(),128,128,&seed,1,0,128,200,8,"unused",stats)==-1);
    assert(crack_wave(g,cubes,none,frame.data(),128,128,&seed,1,0,128,200,8,"unused",stats)==-1);
    assert(crack_wave(g,cubes,shape,frame.data(),128,128,&seed,1,0,128,200,9,"unused",stats)==-1);
    ownership_free(g);
    std::puts("PASS gap limits, repeated crossings, growth budget, row ownership, forbidden edge, displaced layer, absent column and missing cube");
}
