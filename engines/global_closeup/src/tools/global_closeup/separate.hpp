#pragma once
#include "stitch.hpp"

// A valid local contact may put remote, unrelated parts of two layers on
// top of one another in UV. Compute a conservative front, never the union
// of coincident UVs. Each vertex stays on exactly one side of the cut.
namespace gc {
struct Stencil {
    int x0,y0,w,h;
    double step;
    vector<uint8_t> pixels;
    Stencil(plane::Box b,int spacing):step(spacing){
        x0=int(std::round(b.x0/step));y0=int(std::round(b.y0/step));
        w=1+int(std::round(b.x1/step))-x0;h=1+int(std::round(b.y1/step))-y0;
        check(w>=1&&h>=1&&u64(w)*h<=60500000,"stencil bounds");
        pixels.resize(size_t(w)*h);
    }
    int index(UV q)const{
        int x=int(std::round(q.x/step))-x0,y=int(std::round(q.y/step))-y0;
        if(unsigned(x)>=unsigned(w)||unsigned(y)>=unsigned(h))throw std::runtime_error("stencil coordinate");
        return y*w+x;
    }
    // A covered triangle in this grid is contained in the union of the
    // three half-step squares around its vertices, including diagonal cells.
    // A vertex is blocked whenever that square touches the other material.
    void paint(plane::Polygon q){
        for(int i=0;i<q.n;i++)q.p[i]=q.p[i]*(1./step)-UV{double(x0),double(y0)};
        auto b=q.box();
        int y0r=std::max(0,int(std::ceil(b.y0-.5000001)));
        int y1r=std::min(h-1,int(std::floor(b.y1+.5000001)));
        for(int y=y0r;y<=y1r;y++){
            double left=1.e10,right=-1.e10;
            auto accept=[&](double x){left=std::min(left,x);right=std::max(right,x);};
            for(int j=0;j<q.n;j++){
                UV a=q.p[j],d=q.p[(j+1)%q.n]-a;
                if(std::abs(a.y-y)<=.5000001)accept(a.x);
                if(std::abs(d.y)>1.e-10)for(double v:{y-.5,y+.5}){
                    double t=(v-a.y)/d.y;
                    if(t>=0&&t<=1)accept(a.x+t*d.x);
                }
            }
            if(left>right)continue;
            int l=std::max(0,int(std::ceil(left-.5000001)));
            int r=std::min(w-1,int(std::floor(right+.5000001)));
            if(l<=r)std::memset(pixels.data()+y*w+l,1,r-l+1);
        }
    }
    void cover(const plane::Tree &other,Pose t,const plane::Box &target,int node=0){
        auto &n=other.nodes[node];
        if(!target.overlaps(n.box.moved(t)))return;
        if(n.left>=0){cover(other,t,target,n.left);cover(other,t,target,n.right);return;}
        for(int i=n.begin;i<n.end;++i){
            auto &p=other.runs[i];
            if(target.overlaps(p.bounds().moved(t)))paint(p.polygon().moved(t));
        }
    }
};
struct Portion {
    int index=0,id=-1,anchor=-1,contact=-1;
    Pose donor_to_anchor;
    int support=0;
    double span=0,confidence=0;
    double moved=0,rest=0,cut=0,observed=0;
    int parts=0;
    string verdict="no_link";
    vector<int> excluded;
    vector<u32> corners;
    vector<int> diagonals;
};
struct NeighbourShape {
    const plane::Tree *shape;
    Pose transform;
};
struct Contour {
    plane::Tree tree;
    vector<uint8_t> moving;
};
// Classify each triangle once on a proposed direct placement. Inspection
// reuses the final collision decisions, including a second pass if an old
// cut had to be pinned. These counts cannot change which piece moves.
struct ContourCensus {
    enum Bin {Pinned,PriorCut,Anchor,Member,Seam,Detached,OneLink,Short,Other,Selected,Count};
    std::array<size_t,Count> faces{};
    size_t total=0;
    static constexpr const char *columns="faces,pinned,prior_cut,anchor_faces,member_faces,seam_faces,detached,one_link,short_span,other,selected";
};
struct SplitPiece {
    const OutputMesh &data;
    const Coast &coast;
    const vector<plane::Tree> &trees;
    const vector<EdgeMatch> &matches;
    int id,h;
    const SectionCount &range;
    Stencil stencil;
    struct TriangleInfo {
        int u[3],near[3],index;
    };
    vector<TriangleInfo> faces;
    vector<std::array<int,4>> edges;
    vector<int> address;
    // Pairs of vertices belong to just four positive grid directions.
    int &edge(int u,int v){
        int i=std::min(u,v),j=std::max(u,v);
        int dx=address[j]%stencil.w-address[i]%stencil.w;
        int dy=address[j]/stencil.w-address[i]/stencil.w;
        int at=dy==0?0:dx==0?1:dx>0?2:3;
        return edges[i][at];
    }
    SplitPiece(const OutputMesh &d,const Coast &c,const vector<plane::Tree> &t,
               const vector<EdgeMatch> &m,int key)
        :data(d),coast(c),trees(t),matches(m),id(key),h(d.sections[c.parts[id].section].step),
         range(d.sections[c.parts[id].section]),stencil(trees[id].box(),h),
         edges(range.v1-range.v0,{-1,-1,-1,-1}),address(range.v1-range.v0,-1){
        int base=int(range.v0);
        for(int j=int(range.f0);j<int(range.f1);j++){
            if(c.labels[j]!=key)continue;
            int *f=d.m.faces+3ull*j;
            TriangleInfo q{{f[0]-base,f[1]-base,f[2]-base},{-1,-1,-1},j};
            for(int u:q.u)if(address[u]<0)address[u]=stencil.index(d.coord(base+u)-UV{range.offset,0});
            for(int k=0;k<3;k++){
                auto &at=edge(q.u[k],q.u[(k+1)%3]);
                if(at>=0){
                    q.near[k]=at/3;
                    faces[at/3].near[at%3]=int(faces.size());
                }else at=int(faces.size())*3+k;
            }
            faces.push_back(q);
        }
        check(!faces.empty(),"empty proposed donor");
    }
    Portion fit(const Proposal &p,int index,bool save=false,const vector<int> *locked=nullptr,
                const vector<NeighbourShape> *additional=nullptr,const Contour *anchor=nullptr,
                Contour *out=nullptr,const vector<uint8_t> *reserved=nullptr,int minimum=0,
                const vector<plane::Polygon> *seams=nullptr,vector<int> *contacts=nullptr,
                vector<u64> *moved_rim=nullptr,bool separate_points=false,
                const plane::Tree *carried_shape=nullptr,u64 *preserved=nullptr,
                ContourCensus *inspection=nullptr,vector<int> *transfer=nullptr){
        if(transfer)transfer->clear();
        check(!inspection||(minimum>=2&&separate_points&&save&&!anchor&&!carried_shape&&!locked),
              "inspection needs the initial direct contour");
        if(preserved)*preserved=0;
        Portion test;test.index=index;test.id=id;test.anchor=id==p.a?p.b:p.a;
        const int a=test.anchor,base=int(range.v0);
        // A relay can expose a different footprint. The caller has already
        // restricted its joints to edges carried by this particular portion.
        check(!carried_shape||(!anchor&&minimum>=2&&additional),"unchecked transferred contour");
        const auto &other=carried_shape?*carried_shape:trees[a];
        auto t=id==p.a?p.relative:inverse(p.relative);
        std::fill(stencil.pixels.begin(),stencil.pixels.end(),uint8_t(0));
        stencil.cover(anchor?anchor->tree:other,t,trees[id].box());
        if(locked)for(int j:*locked)if(j!=a)stencil.cover(trees[j],t,trees[id].box());
        if(additional)for(auto &q:*additional)stencil.cover(*q.shape,q.transform,trees[id].box());
        if(seams)for(auto &q:*seams)stencil.paint(q);
        vector<int> marks(faces.size(),-1),sizes;
        vector<int> queue;
        int biggest=0;
        // The half-cell stencil is a cheap sufficient clearance test. In
        // exact mode, decide ambiguous cells by separating axes, allowing
        // true shared borders. Also pin vertices of a protected neighbour.
        vector<uint8_t> blocked;
        if(minimum){
            if(reserved)blocked=*reserved;
            else blocked.resize(address.size());
            check(blocked.size()==address.size(),"wrong reserved vertex map");
            if(!separate_points)for(int j=int(range.f0);j<int(range.f1);j++)if(coast.labels[j]!=id&&
                    coast.parts[coast.labels[j]].pixels>=250000){
                auto *f=data.m.faces+3ull*j;
                for(int k=0;k<3;k++)blocked[f[k]-base]=1;
            }
        }
        using C=ContourCensus;
        auto free_face=[&](const TriangleInfo &q,C::Bin *reason=nullptr){
            auto reject=[&](C::Bin which){
                if(reason)*reason=which;
                return false;
            };
            bool suspect=false;
            for(int v:q.u){
                if(minimum&&blocked[v])return reject((blocked[v]&1)?C::Pinned:C::PriorCut);
                suspect|=stencil.pixels[address[v]]!=0;
            }
            if(!suspect)return true;
            if(!minimum)return false;
            plane::Polygon tri;
            for(int v:q.u)tri.p[tri.n++]=data.coord(base+v)-UV{range.offset,0};
            auto local=tri.moved(inverse(t));
            if((anchor?anchor->tree:other).collides(local))return reject(C::Anchor);
            if(locked)for(int j:*locked)if(j!=a&&trees[j].collides(local))return false;
            if(additional)for(auto &other_shape:*additional)
                if(other_shape.shape->collides(tri.moved(inverse(other_shape.transform))))return reject(C::Member);
            if(seams)for(auto &poly:*seams)if(poly.intersects(tri))return reject(C::Seam);
            return true;
        };
        auto label=[&](int k){
            if(marks[k]!=-1)return marks[k];
            if(!free_face(faces[k]))return marks[k]=-2;
            int z=int(sizes.size());queue.clear();queue.push_back(k);marks[k]=z;
            for(size_t at=0;at<queue.size();at++){
                for(int j:faces[queue[at]].near)if(j>=0&&marks[j]==-1){
                    if(!free_face(faces[j])){marks[j]=-2;continue;}
                    marks[j]=z;queue.push_back(j);
                }
            }
            sizes.push_back(int(queue.size()));return z;
        };
        struct Supported {int island;UV mid;double quality;int contact;};
        vector<Supported> witnesses;
        for(auto &joint:p.links){
            auto m=matches[joint.match];
            auto e=coast.boundary[id==p.a?m.first:m.second];
            if(anchor){
                auto opposite=coast.boundary[id==p.a?m.second:m.first];
                auto first=data.sections[coast.parts[a].section].v0;
                if(!anchor->moving.at(opposite.u-first)||!anchor->moving.at(opposite.v-first))continue;
            }
            check(e.component==id,"bad seam orientation");
            int f=edge(e.u-base,e.v-base);
            check(f>=0&&faces[f/3].near[f%3]<0,"contact is not an open edge");
            int z=label(f/3);
            if(z<0)continue;
            witnesses.push_back({z,(data.coord(e.u)+data.coord(e.v))*.5,joint.quality,joint.match});
            if(sizes[z]>biggest)biggest=sizes[z];
        }
        if(!biggest&&!inspection)return test;
        // Midpoints underestimate the extent of two adjacent 4-voxel
        // edges. For short exact fits measure the actual support of the
        // two distinct joints, on BOTH rims. Never count endpoints as
        // additional witnesses or include the length across the gap.
        auto extent=[&](int island,const Facing &front){
            double width=front.span();
            if(!minimum||front.hits<minimum||width>=6)return width;
            for(auto &u:witnesses)if(u.island==island){
                for(auto &v:witnesses)if(v.island==island&&v.contact>u.contact){
                    const auto &m=matches[u.contact],&n=matches[v.contact];
                    auto reach=[&](int a,int b){
                        if(a==b)return 0.;
                        double d=0;
                        for(int i:{coast.boundary[a].u,coast.boundary[a].v})
                            for(int j:{coast.boundary[b].u,coast.boundary[b].v})
                                d=std::max(d,norm2(data.coord(i)-data.coord(j)));
                        return std::sqrt(d);
                    };
                    width=std::max(width,std::min(reach(m.first,n.first),reach(m.second,n.second)));
                }
            }
            return width;
        };
        if(minimum){
            // A larger fragment with a single isolated contact cannot
            // displace a smaller one supported by a line of observations.
            vector<Facing> counts(sizes.size());
            for(auto &w:witnesses)counts[w.island].add(w.mid);
            biggest=0;
            for(size_t i=0;i<sizes.size();i++){
                if(counts[i].hits<minimum||extent(int(i),counts[i])<6)sizes[i]=0;
                biggest=std::max(biggest,sizes[i]);
            }
            if(inspection){
                *inspection={};
                inspection->total=faces.size();
                int selected=-1;
                if(biggest)for(auto &w:witnesses)if(sizes[w.island]==biggest){selected=w.island;break;}
                // Label only in a separate census. Extending the flood here
                // would make unsupported faces appear to reach a witness.
                for(size_t j=0;j<faces.size();j++){
                    int mark=marks[j];
                    C::Bin why=C::Count;
                    if(mark<0){
                        if(free_face(faces[j],&why)){
                            check(mark==-1,"inconsistent blocked face");
                            why=C::Detached;
                        }
                    }else if(counts[mark].hits<minimum)why=C::OneLink;
                    else if(!sizes[mark])why=C::Short;
                    else why=mark==selected?C::Selected:C::Other;
                    check(why!=C::Count,"unclassified face");
                    ++inspection->faces[why];
                }
                check(inspection->faces[C::Selected]==size_t(biggest),"wrong selected face count");
            }
            if(!biggest)return test;
        }
        int take=-1;
        for(auto &w:witnesses)if(sizes[w.island]==biggest){take=w.island;break;}
        if(transfer)for(size_t j=0;j<faces.size();j++)if(marks[j]==take)transfer->push_back(faces[j].index);
        Facing front;
        for(auto &w:witnesses)if(w.island==take){
            front.add(w.mid);test.confidence+=w.quality;test.contact=w.contact;
            if(contacts)contacts->push_back(w.contact);
        }
        test.span=extent(take,front);test.support=front.hits;
        double unit=.5*h*h;
        test.moved=biggest*unit;
        vector<uint8_t> moving(address.size());
        for(size_t j=0;j<faces.size();j++)if(marks[j]==take)
            for(int v:faces[j].u)moving[v]=1;
        // Measure the exact cut and the largest surviving remainder, including
        // any corner-locked material in other islands of the same input. Do
        // not detach a vertex from an existing qualifying component.
        int leftover=0,kept=0;
        size_t cursor=0;
        for(int j=int(range.f0);j<int(range.f1);j++){
            bool own=coast.labels[j]==id;
            bool chosen=own&&marks[cursor++]==take;
            int *f=data.m.faces+3ull*j;
            int n=moving[f[0]-base]+moving[f[1]-base]+moving[f[2]-base];
            if(n==0)continue;
            if(coast.labels[j]!=id){
                if(separate_points){
                    // A point contact need not keep two islands in the
                    // same UV frame. The neighbouring triangle stays
                    // intact on the original side of the split.
                    if(save)test.excluded.push_back(j);
                    continue;
                }
                if(coast.parts[coast.labels[j]].pixels>=250000){
                    test.verdict="locked_to_main";return test;
                }
                if(n==3)continue;
            }
            if(n==3&&(!minimum||chosen)){kept++;continue;}
            test.cut+=unit;
            if(!data.support[f[0]]&&!data.support[f[1]]&&!data.support[f[2]])test.observed+=unit;
            if(save)test.excluded.push_back(j);
        }
        if(kept!=biggest){test.verdict="corner_only";return test;}
        if(save&&!test.excluded.empty()){
            // A chart boundary can have two UV images of a vertex without
            // copying a single triangle. Only corners of the chosen faces
            // can use the new vertex. Other islands keep the original.
            vector<uint8_t> border(moving.size());
            size_t at=0;
            for(size_t j=range.f0;j<range.f1;j++){
                if(coast.labels[j]==id&&marks[at++]==take)continue;
                for(int k=0;k<3;k++)border[data.m.faces[3*j+k]-base]=1;
            }
            for(size_t j=0;j<faces.size();j++)if(marks[j]==take){
                const auto &q=faces[j];
                for(int k=0;k<3;k++){
                    if(border[q.u[k]]){
                        check(3ull*q.index+k<=UINT32_MAX,"corner address overflow");
                        test.corners.push_back(u32(3ull*q.index+k));
                    }
                    int near=q.near[k];
                    if(near<0||marks[near]==take)continue;
                    int x=address[q.u[k]],y=address[q.u[(k+1)%3]];
                    if(x%stencil.w!=y%stencil.w&&x/stencil.w!=y/stencil.w)
                        test.diagonals.push_back(q.index);
                }
            }
        }
        if(out){
            // Reserve only the edge-connected material that will actually
            // move. The other side of a cut retains its own UV frame.
            auto &spans=out->tree.runs;
            auto debit=data.split_diagonals.end();
            if(preserved)debit=std::lower_bound(data.split_diagonals.begin(),data.split_diagonals.end(),int(range.f0));
            for(size_t j=0;j<faces.size();j++){
                auto &face=faces[j];
                if(minimum&&marks[j]!=take)continue;
                auto &v=face.u;
                if(!(moving[v[0]]&&moving[v[1]]&&moving[v[2]]))continue;
                if(preserved){
                    // Reproduce SectionCount's ownership of diagonal
                    // pixel centres. A new diagonal cut assigns all ties
                    // to the stationary side. Old tie decisions persist.
                    while(debit!=data.split_diagonals.end()&&*debit<face.index)++debit;
                    bool tied=debit!=data.split_diagonals.end()&&*debit==face.index;
                    for(int k=0;k<3;k++){
                        int near=face.near[k];
                        if(near<0||(marks[near]==take&&near>int(j)))continue;
                        int x=address[v[k]],y=address[v[(k+1)%3]];
                        if(x%stencil.w!=y%stencil.w&&x/stencil.w!=y/stencil.w)tied=true;
                    }
                    *preserved+=h*(h+1)/2-(tied?h:0);
                }
                // A subsequent join needs the actual incident triangle on
                // this side of the cut. Two moved endpoints alone could
                // bound a triangle that stayed behind.
                if(moved_rim)for(int k=0;k<3;k++)if(face.near[k]<0)
                    moved_rim->push_back(edge_key(v[k]+base,v[(k+1)%3]+base));
                int x=INT32_MAX,y=INT32_MAX;
                for(int k:v){
                    x=std::min(x,address[k]%stencil.w);
                    y=std::min(y,address[k]/stencil.w);
                }
                int miss=6;
                for(int k:v)miss-=address[k]%stencil.w-x+2*(address[k]/stencil.w-y);
                x=(x+stencil.x0)*h;y=(y+stencil.y0)*h;
                spans.push_back({x,x+h,y,h,miss});
            }
            std::sort(spans.begin(),spans.end(),[](const auto &l,const auto &r){
                return std::tie(l.y,l.x0,l.missing)<std::tie(r.y,r.x0,r.missing);
            });
            size_t count=0;
            for(size_t j=0;j<spans.size();j++){
                auto r=spans[j];
                if(j+1<spans.size()&&r.y==spans[j+1].y&&r.x0==spans[j+1].x0){
                    check(r.missing+spans[j+1].missing==3,"overlapping reserved cells");
                    r.missing=-1;j++;
                }
                if(count&&r.missing<0&&spans[count-1].missing<0&&spans[count-1].x1==r.x0&&
                   spans[count-1].y==r.y)spans[count-1].x1=r.x1;
                else spans[count++]=r;
            }
            spans.resize(count);spans.shrink_to_fit();out->tree.finish();out->moving=moving;
            if(moved_rim)std::sort(moved_rim->begin(),moved_rim->end());
        }
        std::fill(marks.begin(),marks.end(),-1);
        auto still=[&](int i){
            for(int v:faces[i].u)if(moving[v])return false;
            return true;
        };
        for(int j=0;j<int(faces.size());j++)if(marks[j]<0&&still(j)){
            queue.clear();queue.push_back(j);marks[j]=1;
            while(!queue.empty()){
                int at=queue.back();queue.pop_back();leftover++;
                for(int k:faces[at].near)if(k>=0&&marks[k]<0&&still(k)){marks[k]=1;queue.push_back(k);}
            }
            test.parts++;
            test.rest=std::max(test.rest,leftover*unit);leftover=0;
        }
        test.verdict="measured";
        return test;
    }
};
struct Separation {
    const OutputMesh &sheet;
    const Coast &coast;
    const vector<plane::Tree> &trees;
    const vector<EdgeMatch> &matches;
    vector<Proposal> proposals;
    vector<double> credits;
    vector<int> locks;
    vector<vector<int>> touching;
    explicit Separation(const OutputMesh &s,const Coast &c,const vector<plane::Tree> &t,
                        const vector<EdgeMatch> &m,const fs::path &dir):
        sheet(s),coast(c),trees(t),matches(m),proposals(read_proposals(dir,"diagnostic.bin")),
        credits(c.parts.size()),touching(c.parts.size()){
        for(auto &e:entitlements(dir))credits.at(e.candidates.front())+=e.pixels;
        PhysicalPieceSet partition(sheet,coast,{});
        locks=std::move(partition.locked);
        for(int i=0;i<int(locks.size());i++)touching[locks[i]].push_back(i);
    }
    double offer(const Portion &x)const{
        auto a=coast.parts[x.anchor].pixels,b=coast.parts[x.id].pixels;
        double proportional=credits[x.id]*std::min(1.,x.moved/b);
        double value=(a>=250000?0:credits[x.anchor])+proportional;
        if(x.verdict!="measured"||x.support<2||x.span<6||x.moved<500||a+x.moved<251000||
           x.cut>std::min(x.moved*.06,3000.)||(b>=250000&&x.rest<251000)||
           (b>=250000&&credits[x.id]>0))return 0;
        // Cutting an existing main must earn back its entire small remainder.
        double penalty=x.cut*3+x.observed*3;
        if(b>=250000)penalty+=std::max(0.,b-x.rest-x.moved);
        return std::max(0.,value-penalty);
    }
    vector<Portion> measure(int threads,bool chains=false)const{
        vector<vector<int>> queue(coast.parts.size());
        vector<int> active;
        for(int i=0;i<int(proposals.size());i++){
            auto &p=proposals[i];
            auto a=coast.parts[p.a].pixels,b=coast.parts[p.b].pixels;
            if(std::min(a,b)>=250000)continue;
            if(!chains&&(a+b<249000||std::min(a,b)<500||p.links.size()<2||p.span<6))continue;
            for(int k:{p.a,p.b}){
                if(queue[k].empty())active.push_back(k);
                queue[k].push_back(i);
            }
        }
        std::stable_sort(active.begin(),active.end(),[&](int a,int b){
            return coast.parts[a].pixels*queue[a].size()>coast.parts[b].pixels*queue[b].size();
        });
        std::cout<<"evaluating "<<active.size()<<" donor components at "<<seconds()<<" s"<<std::endl;
        vector<Portion> result(proposals.size()*2);
        std::atomic<int> count{0};
        parallel(threads,active.size(),[&](size_t j){
            int k=active[j];
            SplitPiece d(sheet,coast,trees,matches,k);
            for(int i:queue[k]){
                auto &p=proposals[i];
                auto &r=result[2*i+(k==p.b)];
                r=d.fit(p,i,false,&touching[locks[k==p.a?p.b:p.a]]);
            }
            if(++count%1000==0)std::cout<<"considered "<<count<<"/"<<active.size()<<" donors at "
                                       <<seconds()<<" s"<<std::endl;
        });
        return result;
    }
};
inline void separate(const fs::path &base,const fs::path &dir,int threads,bool chains=false){
    auto file=dir/(chains?"wide.csv":"separation.csv");
    check(threads>0&&threads<=64&&!fs::exists(file),"separation settings");
    Coast coast;coast.read_files(dir);
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,coast);
    OutputMesh sheet;sheet.load_files(base,dir);
    auto trees=plane::build(sheet,coast,threads);
    Separation engine(sheet,coast,trees,matches,dir);
    auto result=engine.measure(threads,chains);
    auto partial=dir/(chains?"wide.partial":"separation.partial");
    std::ofstream audit(partial);
    audit<<"proposal,anchor,donor,receiver_pixels,donor_pixels,receiver_tray,donor_tray,links,span,"
           "quality,moved,remainder,fragments,cut,cut_measured,benefit,verdict\n"<<std::setprecision(10);
    int eligible=0;
    for(auto &x:result)if(x.id>=0){
        auto score=engine.offer(x);eligible+=score>0;
        audit<<x.index<<','<<x.anchor<<','<<x.id<<','<<coast.parts[x.anchor].pixels<<','<<coast.parts[x.id].pixels
             <<','<<engine.credits[x.anchor]<<','<<engine.credits[x.id]<<','<<x.support<<','<<x.span<<','
             <<x.confidence<<','<<x.moved<<','<<x.rest<<','<<x.parts<<','<<x.cut<<','<<x.observed<<','
             <<score<<','<<x.verdict<<'\n';
    }
    audit.close();check(audit.good(),"separation diagnostics");
    fs::rename(partial,file);
    std::cout<<"estimated qualifying cuts "<<eligible<<" at "<<seconds()<<" s"<<std::endl;
}
} // namespace gc
