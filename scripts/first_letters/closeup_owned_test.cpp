#include "closeup_owned_audit.cpp"
#undef NDEBUG        // the checks below have to run in a Release build too
#include <cassert>
int main(){
    std::vector<B> bits(128*128*16);
    // One measured foreground run, with a gap in the domain (not the scan).
    for(int z=59;z<62;z++)for(int i=0;i<128*16;i++)bits[z*128*16+i]=255;
    V p[]={{60,32,32},{60,32,40}};
    Seed s{32,32,p[0],{0,0,1},{0,1,0},1,0,0};
    UV uv[]={{3,4},{10,4}};
    B used[]={1,1};int box[]={0,0,0,1,1,1};double mid[]={7};
    std::vector<B> frame(128*2*16);
    frame[(32*2+1)*16+4]=1;
    for(int x=33;x<=80;x++)frame[x*32+4]=1;
    auto test=[&](int n,int to,int stop,int repairs,bool competing=false){
        int64_t stats[24]={};
        Repair extra[]={{{60,32,45},7}};
        Context *g=ownership_open(bits.data(),box,p,uv,n,mid,2,used,extra,repairs,stats);
        assert(g);std::memset(stats,0,sizeof(stats));
        Front f{};f.index.resize(128*128);f.x0=0;f.w=128;f.h=128;f.stride=16;
        f.frame=frame.data();f.ctx=g;f.stats=stats;f.seeds=&s;
        f.provisional=competing;f.limit=competing?kProposedLimit:kLimit;
        f.seed(0);f.run();
        if(competing){
            // The owner at x=40 is identified without cutting off the front.
            assert(f.accepted[8].site/128==40);
            assert(f.accepted[8].support==2);
        }
        assert(f.accepted.size()==size_t(to-31));
        assert(f.accepted.back().site/128==to);
        assert(stats[CF_OWNED]==stop);
        ownership_free(g);
    };
    test(1,80,0,0);test(2,36,1,0);
    test(1,41,1,1);test(2,80,0,0,true);
    used[1]=0;test(2,80,0,0);
    frame[63*32+4]=0;test(2,62,0,0);
    std::fill(bits.begin(),bits.end(),0);test(1,32,0,0);
    // Distinguish adjacent cells on a single surface from a rival chart,
    // a non-local return to the same surface and an independent row.
    V normal{1,0,0};
    Pixel a[]={
        {0,0,0,{60,32,32},normal},
        {1,0,0,{60,32,33},normal},
        {70,0,0,{60,32,32},normal},
        {1,0,0,{60,32,32},normal},
        {4,0,1,{60,32,32},normal},
        {5,0,1,{60,32,84},normal},
        {6,0,2,{60,32,84},normal},
        {7,0,2,{60,32,90},normal},
        {8,0,2,{60,32,90},normal}
    };
    B rows[]={1,1,1,2,1,2,3,4,4};
    int rank[]={0,2,1}; B denied[9]={},lost[9]={},check[9]={};
    Map*m=map_open(box,a,9,rows);assert(m);
    assert(resolve_claims(m,rank,denied,lost,1,2)==5);
    for(int k=0;k<9;k++)assert(lost[k]==(k==2||k==3||k==4||k==5||k==8));
    assert(resolve_claims(m,rank,lost,check,1,3)==0);
    assert(resolve_claims(m,rank,lost,lost,1,1)==-1);
    map_close(m);
    // A box whose bins cannot be numbered is refused, not wrapped around.
    int large[]={0,0,0,152,64,64};
    assert(!map_open(large,a,9,rows));
    int64_t outside[4]={};
    assert(!ownership_open(bits.data(),large,p,uv,2,mid,2,used,nullptr,0,outside));
    Pixel repeat[]={a[1],a[1]};
    B none[2]={},drop[2]={};
    m=map_open(box,repeat,2,rows);assert(m);
    assert(resolve_claims(m,rank,none,drop,0,2)==1);
    assert(!drop[0] && drop[1]);
    map_close(m);
    // A point inside a previously occupied triangle is invisible to a
    // vertex-only test. The interior check must still protect it.
    V tri[]={{60,20,20},{60,60,20},{60,20,60}};
    UV tex[]={{3,0},{3,1},{4,0}};Face face{0,1,2};
    m=map_open(box,a,1,rows);assert(m);
    assert(check_faces(m,&face,1,tri,tex,3,mid,2,used,check,1)==0);
    assert(check[0]==1);
    map_close(m);
    Repair repair[] = {{{60.1f,32.2f,84.1f},0}};
    std::memset(check,0,sizeof(check));
    assert(audit_voxels(a,9,p,uv,2,mid,2,used,repair,1,&a[7],1,check,2)==8);
    assert(check[0]==1 && check[1]==0 && check[5]==2 && check[7]==4);
    std::puts("PASS growth, line bounds, competing placements, prior transfers, triangle interiors and voxel audit.");
}
