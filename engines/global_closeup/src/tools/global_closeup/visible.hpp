#pragma once
#include "ownership.hpp"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

// Projected cell intersections across blocks and optionally within each block.
// Use the accepted, oriented render lattices, with the actual paste masks.
// Split by UV ranges, bound by scanner coordinates. No nearest-node cutoff.
namespace gc::visible {
struct Node {
    Bounds bounds;
    int left=-1,right=-1,x=0,y=0,w=0,h=0;
};
struct Grid {
    int stride,root;
    vector<V> xyz;
    vector<uint8_t> mask;
    vector<Node> nodes;
    int build(int x,int y,int w,int h) {
        Node node;
        node.x=x;node.y=y;node.w=w;node.h=h;
        if(w<=5 && h<=5){
            bool valid=false;
            for(int r=y;r<y+h;r++)for(int c=x;c<x+w;c++){
                if(!mask[r*(stride-1)+c])continue;
                valid=true;
                int k=r*stride+c;
                for(int j:{k,k+1,k+stride,k+stride+1}){
                    V p=xyz[j];
                    if(!(p.x>=0 && p.y>=0 && p.z>=0 && std::isfinite(norm2(p))))
                        throw std::runtime_error("invalid corner of a displayed cell");
                    node.bounds.add(p);
                }
            }
            if(!valid)return -1;
        }else{
            int u=w>=h?w/2:0,v=w>=h?0:h/2;
            node.left=build(x,y,u?u:w,v?v:h);
            node.right=build(x+u,y+v,w-u,h-v);
            if(node.left<0)return node.right;
            if(node.right<0)return node.left;
            node.bounds=nodes[node.left].bounds;
            auto b=nodes[node.right].bounds;
            node.bounds.add(b.lo);node.bounds.add(b.hi);
        }
        nodes.push_back(node);
        return int(nodes.size())-1;
    }
    void open(){
        int dims[2];read(std::cin,dims,2);
        int h=dims[0],w=dims[1];
        check(w>=1&&h>=1&&(u64(w)+1)*(u64(h)+1)<=INT32_MAX,"invalid paste dimensions");
        stride=w+1;
        mask.resize(size_t(w)*h);xyz.resize(size_t(w+1)*(h+1));
        read(std::cin,mask.data(),mask.size());read(std::cin,xyz.data(),xyz.size());
        root=build(0,0,w,h);
    }
    template<class Fn>void cells(const Node &n,const Bounds &target,Fn fn)const{
        for(int y=n.y;y<n.y+n.h;y++)for(int x=n.x;x<n.x+n.w;x++){
            int id=y*(stride-1)+x;
            if(!mask[id])continue;
            int i=y*stride+x;
            V p=xyz[i],q=xyz[i+1],s=xyz[i+stride],r=xyz[i+stride+1];
            Bounds box;box.add(p);box.add(q);box.add(r);box.add(s);
            if(overlap(box,target))fn(id,box,Triangle(p,q,r),Triangle(p,r,s));
        }
    }
};
struct Hit {int a,b,p,q,triangles;float area;};
static_assert(sizeof(Hit)==24 && sizeof(V)==12);
struct Pair {
    int first,second;
    vector<Hit> hits;
    void compare(const Grid &a,int u,const Grid &b,int v){
        if(u<0||v<0)return;
        const Node &s=a.nodes[u],&t=b.nodes[v];
        if(!overlap(s.bounds,t.bounds))return;
        const bool diagonal=first==second&&u==v;
        if(diagonal&&s.left>=0){
            // The two subtrees have disjoint cell indices. Test the
            // off-diagonal rectangle once, including adjacent cells.
            compare(a,s.left,b,s.left);compare(a,s.left,b,s.right);
            compare(a,s.right,b,s.right);return;
        }
        if(s.left>=0&&(t.left<0||s.w*s.h>=t.w*t.h)){
            compare(a,s.left,b,v);compare(a,s.right,b,v);return;
        }
        if(t.left>=0){
            compare(a,u,b,t.left);compare(a,u,b,t.right);return;
        }
        a.cells(s,t.bounds,[&](int p,const Bounds &box,Triangle x,Triangle y){
            b.cells(t,box,[&](int q,const Bounds &,Triangle r,Triangle l){
                if(diagonal&&p>q)return;
                if(diagonal&&p==q){
                    // A quad that folds across its own diagonal can
                    // double-cover material even in a one-cell block.
                    precise::Intersection z;
                    if(precise::conflict(x,y,&z))hits.push_back({first,second,p,p,1,float(z.area)});
                    return;
                }
                int count=0;double area=0;
                for(auto &i:{x,y})for(auto &j:{r,l}){
                    precise::Intersection z;
                    if(precise::conflict(i,j,&z)){count++;area+=z.area;}
                }
                if(count){
                    bool flip=first==second&&p>q;
                    hits.push_back({first,second,flip?q:p,flip?p:q,count,float(area)});
                }
            });
        });
    }
};
// An overlay of close-ups can grow back onto a different, untouched
// original strip. Test against original catalog triangles in source UV,
// excluding pieces that have been removed from the visible lines.
struct Strip {
    int x0,y0,x1,y1;
    bool inside(UV p)const{return x0<=p.x&&p.x<=x1&&y0<=p.y&&p.y<=y1;}
};
struct Reference {
    GCInput mesh{};
    vector<Strip> strips;
    ~Reference(){gc_release(&mesh);}
    V point(int i)const{auto q=mesh.verts+3ull*i;return {q[0],q[1],q[2]};}
    UV uv(int i)const{return {mesh.uv64[2ull*i],mesh.uv64[2ull*i+1]};}
    const i32 *vertices(int j)const{return mesh.faces+3ull*j;}
    void query(const Grid &g,int id,int node,int lo,int hi,const Bounds &box,vector<Hit> &out)const{
        if(node<0)return;
        auto &n=g.nodes[node];
        if(!overlap(n.bounds,box))return;
        if(hi>lo+1){
            int mid=(hi+lo)/2;
            for(int side=0;side<2;side++){
                int l=side?mid:lo,r=side?hi:mid;
                Bounds child;
                for(auto i=vertices(l);i<vertices(r);i++)child.add(point(*i));
                query(g,id,node,l,r,child,out);
            }
            return;
        }
        if(n.left>=0){
            query(g,id,n.left,lo,hi,box,out);query(g,id,n.right,lo,hi,box,out);
            return;
        }
        auto f=vertices(lo);
        UV a=uv(f[0]),b=uv(f[1]),c=uv(f[2]);
        double x0=std::min({a.x,b.x,c.x}),x1=std::max({a.x,b.x,c.x});
        auto it=std::lower_bound(strips.begin(),strips.end(),x0,[](auto &s,double x){return s.x1<=x;});
        if(it==strips.end()||it->x0>=x1)return;
        Triangle t(point(f[0]),point(f[1]),point(f[2]));
        g.cells(n,box,[&](int p,const Bounds &,Triangle left,Triangle right){
            int count=0;double area=0;
            for(auto &q:{left,right}){
                precise::Intersection z;
                if(precise::conflict(q,t,&z)){count++;area+=z.area;}
            }
            if(!count)return;
            // Keep partial edge contacts as candidates, separately from
            // those entirely within a displayed source rectangle.
            for(auto i=it;i!=strips.end()&&i->x0<x1;++i){
                if(std::max({a.y,b.y,c.y})<=i->y0||std::min({a.y,b.y,c.y})>=i->y1)continue;
                bool inside=i->inside(a)&&i->inside(b)&&i->inside(c);
                out.push_back({id,int(i-strips.begin()),p,lo,inside?count:-count,float(area)});
            }
        });
    }
    void compare(const fs::path &source,const vector<Grid> &grids,int nt,std::ofstream &f){
        int size;read(std::cin,&size,1);
        check(size>0&&size<=1000000,"invalid strip count");
        strips.resize(size);read(std::cin,strips.data(),strips.size());
        int end=-1;
        for(auto &s:strips){
            check(s.x0>=end&&s.x1>s.x0&&s.y1>s.y0,"unexpected source rectangles");end=s.x1;
        }
        check(!gc_load(source.string().c_str(),&mesh)&&mesh.uv64&&mesh.nf<INT32_MAX&&mesh.nv<INT32_MAX,
              "expected a precise catalog mesh");
        std::cout<<"comparing "<<mesh.nf<<" original faces to "<<grids.size()<<" blocks"<<std::endl;
        for(int start_at=0;start_at<int(mesh.nf);){
            int last=start_at+std::min(4194304,int(mesh.nf)-start_at);
            vector<vector<Hit>> results((last-start_at+8191)/8192);
            parallel(nt,results.size(),[&](size_t k){
                int from=start_at+int(8192*k),stop=from+std::min(last-from,8192);
                auto &hits=results[k];
                for(int a=from;a<stop;){
                    int b=a+std::min(stop-a,32);
                    Bounds box;
                    for(auto i=vertices(a);i<vertices(b);i++){
                        if(unsigned(*i)>=mesh.nv)throw std::runtime_error("invalid catalog vertex");
                        box.add(point(*i));
                    }
                    for(int id=0;id<int(grids.size());id++)
                        query(grids[id],id,grids[id].root,a,b,box,hits);
                    a=b;
                }
            });
            for(auto &r:results)write(f,r.data(),r.size());
            start_at=last;
        }
    }
};
inline void run(const fs::path &out,int nt,const fs::path &source={},bool within=false){
#ifdef _WIN32
    check(_setmode(_fileno(stdin),_O_BINARY)!=-1,"cannot open binary pipe");
#endif
    check(!fs::exists(out)&&nt>0,"expected new output and positive thread count");
    i32 head[2];read(std::cin,head,2);
    check(head[0]==1&&head[1]>0&&head[1]<=2048,"bad paste stream");
    vector<Grid> grids(head[1]);
    vector<Pair> pairs;
    for(int i=0;i<head[1];i++){
        grids[i].open();
        for(int j=0;j<i;j++)pairs.push_back({j,i,{}});
        if(within)pairs.push_back({i,i,{}});
    }
    std::ofstream f(out,std::ios::binary);
    if(!source.empty()){
        Reference ref;
        ref.compare(source,grids,nt,f);
        check(std::cin.peek()==EOF,"trailing paste data");
        f.close();check(bool(f),"failed to write catalog hits");return;
    }
    check(std::cin.peek()==EOF,"trailing paste data");
    parallel(nt,pairs.size(),[&](size_t i){
        auto &p=pairs[i];auto &a=grids[p.first],&b=grids[p.second];
        p.compare(a,a.root,b,b.root);
    });
    for(auto &p:pairs)write(f,p.hits.data(),p.hits.size());
    f.close();check(bool(f),"failed to write contact pairs");
}
} // namespace gc::visible
