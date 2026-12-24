#pragma once
#include "planar.hpp"
#include "world.hpp"
#include "scanner.hpp"

namespace gc {
// No endpoint moves in 3-D. Each link carries two existing boundary edges
// and a locally isometric quadrilateral between them. Both UV and 3-D are
// tested against all retained material before the link can be committed.
struct Joint {
    int match=-1;
    Face first{},second{};
    // Name the four bytes that precede the double in the disk format.
    int reserved=0;
    double quality=0;
};
static_assert(sizeof(Joint)==40);
struct Proposal {
    int a=-1,b=-1;
    Pose relative;
    int witnesses=0,confirmed=0;
    double span=0,confidence=0,rms=0;
    vector<Joint> links;
    string verdict="untried";
    // The parent is only a size estimate until clipping. A deferred fit
    // needs sufficient support *on the selected contour*, including after
    // any competition or relay has caused it to be measured again.
    bool portion=false;
    bool supports_portion(double moved,u64 preserved,int contacts,double extent)const{
        if(!portion)return true;
        if(contacts<2||confirmed<2||!(extent>=6.)||!(span>=6.)||!(rms<=.95)||
           !(moved>0)||!preserved)return false;
        if(moved<=5000.&&preserved<=5000)return true;
        return moved<=50000.&&preserved<=50000&&contacts>=3&&confirmed>=3&&extent>=7.&&span>=7.;
    }
};
struct Exterior {
    Exposed e;
    V u,v;
    UV mid;
    Rim frame;
};
struct Candidate {
    int first,second,index;
    bool operator<(const Candidate &o)const{
        return std::tie(first,second,index)<std::tie(o.first,o.second,o.index);
    }
};
// A receiver can rule out a joint before either diagonal consumes a
// candidate edge. This is only a pruning test. The serial installer still
// checks the actual destination and all previous arrivals.
struct ReceiverCheck {
    virtual bool blocked(Face f,const plane::Polygon &p,Pose b_to_a)const=0;
};
// Optional laboratory prefilter for local seam optimization. It is only
// usable on explicit trial poses, never for installed or replayed joints.
struct TrialLinks {
    virtual bool propose(int index,Pose pose,Joint &out)const=0;
};
struct BridgeContext {
    const OutputMesh &sheet;
    const Coast &coast;
    const vector<plane::Tree> &trees;
    const Existing &solid;
    const vector<EdgeMatch> &matches;
    const vector<Profile> &evidence;
    // Only the contour refitter may defer a one-sided UV obstruction.
    // Its installer measures the moving faces against the proposed seam.
    bool trim_seams=false;
    bool portion_only=false;
    const ReceiverCheck *receiver=nullptr;
    const TrialLinks *prefilter=nullptr;
    const PhysicalComponent &piece(int id)const{return coast.parts[id];}
    UV xy(int vertex,int component)const{
        auto &s=sheet.sections[piece(component).section];
        return sheet.coord(vertex)-UV{s.offset,0};
    }
    Exterior edge(int i)const{
        auto e=coast.boundary[i];
        Rim r=sheet.rim(e);
        auto a=xy(e.u,e.component),b=xy(e.v,e.component);
        auto d=(b-a)*(1/std::sqrt(norm2(b-a)));
        V x=unit(sheet.point(e.v)-sheet.point(e.u));
        x=unit(x-r.n*dot(x,r.n));
        V y=cross(r.n,x);
        return {e,x*float(d.x)-y*float(d.y),y*float(d.x)+x*float(d.y),(a+b)*.5,r};
    }
    Witness observation(int k)const{
        auto &m=matches[k];auto a=edge(m.first),b=edge(m.second);
        V d=b.frame.p-a.frame.p;
        double c=dot(a.u,b.u)+dot(a.v,b.v),s=dot(a.v,b.u)-dot(a.u,b.v),den=std::hypot(c,s);
        auto x=a.mid+UV{dot(d,a.u)*.5,dot(d,a.v)*.5};
        auto y=b.mid-UV{dot(d,b.u)*.5,dot(d,b.v)*.5};
        if(den<1)return {x,y,0,0,m.deviation,m.gap,k};
        return {x,y,c/den,s/den,m.deviation,m.gap,k};
    }
    static double distortion(const Triangle &t,const plane::Polygon &uv){
        auto b=uv.p[1]-uv.p[0],c=uv.p[2]-uv.p[0];
        // Narrow seam triangles can lose enough precision in the metric
        // discriminant for a float pass to fail the saved-mesh audit.
        auto x=precise::as_double(t.b)-precise::as_double(t.a);
        auto y=precise::as_double(t.c)-precise::as_double(t.a);
        double j=det(b,c);if(j<.5)return 1.;
        double tr=(x.product(x)*norm2(c)+y.product(y)*norm2(b)-2*x.product(y)*dot(b,c))/(j*j);
        auto normal=x.cross_with(y);
        double det2=normal.product(normal)/(j*j);
        double hi=.5*(tr+std::sqrt(std::max(0.,tr*tr-4*det2)));
        if(hi<=0 || det2<=0)return 1.;
        return std::max(1.-1./std::sqrt(hi),std::sqrt(hi/det2)-1.);
    }
    plane::Polygon triangle(Face f,Exposed a,Exposed b,Pose t)const{
        plane::Polygon q;
        for(int i:{f.a,f.b,f.c}){
            bool left=i==a.u||i==a.v;
            q.p[q.n++]=left?xy(i,a.component):t.apply(xy(i,b.component));
        }
        return q;
    }
    bool make_joint(int index,Pose t,Joint &take)const{
        auto &m=matches[index];auto a=coast.boundary[m.first],b=coast.boundary[m.second];
        // A shared point can belong to two islands separated by a pinhole.
        // Such a point alone cannot define a physical seam.
        if(a.u==b.u||a.u==b.v||a.v==b.u||a.v==b.v)return false;
        auto valid=[&](Face f,plane::Polygon &q,int &obstructed){
            auto shape=face_geometry(sheet,f);
            if(std::min({dot(shape.n,sheet.n[f.a]),dot(shape.n,sheet.n[f.b]),dot(shape.n,sheet.n[f.c])})<.91f)
                return 1.;
            q=triangle(f,a,b,t);double d=distortion(shape,q);
            if(d>.10)return 1.;
            if(trees[a.component].collides(q))obstructed|=1;
            if(trees[b.component].collides(q.moved(inverse(t))))obstructed|=2;
            if(obstructed&&(!trim_seams||obstructed==3))return 1.;
            return d;
        };
        for(int flip=0;flip<2;flip++){
            Face f=flip?Face{a.v,a.u,b.u}:Face{a.v,a.u,b.v};
            Face g=flip?Face{a.u,b.v,b.u}:Face{a.v,b.v,b.u};
            plane::Polygon x,y;
            int obstructed=0;
            double d=valid(f,x,obstructed);if(d>.1)continue;
            d=std::max(d,valid(g,y,obstructed));if(d>.1||x.intersects(y))continue;
            double quality=1./(1.+d*4+m.gap*.035+m.deviation*.3f+evidence[index].worst*.2);
            // Always prefer a clear diagonal over one needing a cut.
            if(take.match>=0&&(bool(obstructed)!=bool(take.reserved)?bool(obstructed):quality<=take.quality))continue;
            auto s=face_geometry(sheet,f),r=face_geometry(sheet,g);
            if(duplicate(s,r)||solid.collides(s)||solid.collides(r))continue;
            if(receiver&&(receiver->blocked(f,x,t)||receiver->blocked(g,y,t)))continue;
            take={index,f,g,obstructed,quality};
        }
        return take.match>=0;
    }
    Proposal search(const vector<Candidate> &order,size_t first,size_t last,bool diagnose,bool local,
                    bool distant=false,const Pose *hint=nullptr,const vector<Pose> *trials=nullptr,
                    vector<Proposal> *accepted=nullptr)const;
    Proposal propose(const vector<Candidate> &order,size_t first,size_t last,bool diagnose=false)const{
        auto base=search(order,first,last,diagnose,false);
        if(piece(base.a).section==piece(base.b).section||last-first<2||
           (!base.links.empty()&&(!diagnose||base.links.size()>=4)))return base;
        auto alt=search(order,first,last,diagnose,true);
        if(alt.links.empty()&&base.links.empty()&&last-first>=4&&
           std::any_of(order.begin()+first,order.begin()+last,
                       [&](const auto &q){return matches[q.index].gap>24&&evidence[q.index].clear();})){
            auto far=search(order,first,last,diagnose,true,true);
            if(!far.links.empty()||far.verdict=="uv_overlap")return far;
        }
        if(!alt.links.empty()&&(base.links.empty()||alt.links.size()>base.links.size()))return alt;
        if(base.links.empty()&&alt.verdict=="uv_overlap")return alt;
        return base;
    }
};
inline double cost(const Witness &p,Pose t){
    return norm2(t.apply(p.b)-p.a)+32*std::max(0.,1-(t.c*p.c+t.s*p.s));
}
inline Pose local_frame(const Witness &p){
    Pose t{p.c,p.s,0,0};UV shift=p.a-t.apply(p.b);t.tx=shift.x;t.ty=shift.y;return t;
}
inline Proposal BridgeContext::search(const vector<Candidate> &order,size_t first,size_t last,bool diagnose,
                                      bool local,bool distant,const Pose *hint,const vector<Pose> *trials,
                                      vector<Proposal> *accepted)const{
    check(!prefilter||(trials&&diagnose&&accepted&&!receiver),"unverified joint outside trial");
    Proposal out;out.a=order[first].first;out.b=order[first].second;
    int a=out.a,b=out.b;
    // An explicit measured refit may move disconnected islands of one
    // section independently. Ordinary internal proposals stay fixed.
    const bool internal=!trials&&piece(a).section==piece(b).section;
    vector<Witness> hits;
    for(size_t j=first;j<last;j++){
        int ix=order[j].index;
        auto &m=matches[ix];
        if(!usable_alignment(m,evidence[ix]))continue;
        if(m.gap>16.f&&(!local||m.cosine<.96f||m.facing<.5f||m.deviation>1.25))continue;
        if(m.gap>24.f&&(!distant||m.gap>32.f||m.cosine<.97f||m.facing<.65f||m.deviation>1.))continue;
        if(local&&!evidence[ix].clear())continue;
        auto w=observation(ix);if(w.c==0&&w.s==0)continue;
        // Free edge order is the sorted component order, except for islands
        // within one section. Keep the exterior endpoints attached to their IDs.
        if(coast.boundary[m.first].component!=a)throw std::runtime_error("unsorted matches");
        if(internal&&cost(w,{})>4.)continue;
        hits.push_back(w);
    }
    out.witnesses=int(hits.size());
    if(hits.empty()){out.verdict="facing";return out;}
    if(local&&hits.size()<2){out.verdict="no_profile";return out;}
    vector<Pose> frames;
    if(internal)frames.push_back({});
    else if(trials)frames=*trials;
    else if(hint)frames.push_back(*hint);
    else{
        auto consensus=fit_front(a,b,hits);
        if(consensus.edge.hits)frames.push_back(consensus.edge.f.b_to_a);
        // Alternative seed poses are local observations, never arbitrary
        // offsets introduced to push overlapping pieces apart.
        size_t seeds=local?32:16;
        size_t step=std::max<size_t>(1,(hits.size()+seeds-1)/seeds);
        for(size_t j=0;j<hits.size();j+=step)if(evidence[hits[j].other].clear()){
            frames.push_back(local_frame(hits[j]));
            if(local){
                // A long folded rim can contact the same neighbour at
                // several unrelated places. Fit a local consensus on both
                // rims before deciding whether a contact is usable.
                vector<Witness> nearby;
                for(auto &p:hits)if(norm2(p.a-hits[j].a)<=48*48&&norm2(p.b-hits[j].b)<=48*48)
                    nearby.push_back(p);
                if(nearby.size()>=4&&nearby.size()<hits.size()){
                    auto estimate=fit_front(a,b,nearby);
                    if(estimate.edge.hits)frames.push_back(estimate.edge.f.b_to_a);
                }
                // For a short scan-confirmed rim, the fit to all matches can
                // be dominated by the second mate of a staggered edge.
                // Estimate a local rotation and translation from one-to-one
                // inliers, regularized by the measured tangent directions.
                // This pose must pass the same tests on the entire rim.
                if(nearby.size()>=2&&nearby.size()<=96){
                    auto seed=local_frame(hits[j]);
                    std::stable_sort(nearby.begin(),nearby.end(),[&](const Witness &p,const Witness &q){
                        return cost(p,seed)<cost(q,seed);
                    });
                    vector<Witness> paired;
                    std::unordered_set<int> taken;
                    UV left{},right{};
                    for(auto &w:nearby){
                        auto &m=matches[w.other];
                        if(cost(w,seed)>4.)break;
                        if(taken.count(m.first)||taken.count(m.second))continue;
                        taken.insert(m.first);taken.insert(m.second);
                        left=left+w.a;right=right+w.b;
                        paired.push_back(w);
                    }
                    if(paired.size()>=2){
                        left=left*(1./paired.size());right=right*(1./paired.size());
                        double x=0,y=0;
                        for(auto &w:paired){
                            x+=dot(w.b-right,w.a-left)+16*w.c;
                            y+=det(w.b-right,w.a-left)+16*w.s;
                        }
                        double length=std::hypot(x,y);
                        if(length>1.e-8){
                            Pose pose{x/length,y/length,0,0};
                            auto d=left-pose.apply(right);
                            pose.tx=d.x;pose.ty=d.y;
                            frames.push_back(pose);
                        }
                    }
                }
            }
        }
    }
    if(frames.empty()){out.verdict="no_profile";return out;}
    bool overlap_seen=false;
    out.verdict="no_supported_frame";
    for(auto t:frames){
        int count=0,strong=0;
        std::unordered_set<int> left_hits,right_hits,observed_left,observed_right;
        double error=0,longest=0;
        Facing extent;
        for(auto &p:hits)if(cost(p,t)<=4.){
            auto &m=matches[p.other];
            observed_left.insert(m.first);observed_right.insert(m.second);
            ++count;extent.add(p.a);error+=norm2(t.apply(p.b)-p.a);
            if(evidence[p.other].clear()){
                longest=std::max(longest,p.gap);
                // Several candidate pairs may share an edge. Count only
                // a matching of distinct edge pairs as independent support.
                if(!left_hits.count(m.first)&&!right_hits.count(m.second)){
                    left_hits.insert(m.first);right_hits.insert(m.second);
                }
            }
        }
        strong=int(std::min(left_hits.size(),right_hits.size()));
        if(!strong||(trials&&strong<2)||(!local&&count*2<int(hits.size())))continue;
        double span=extent.span(),rms=std::sqrt(error/count);
        int independent=int(std::min(observed_left.size(),observed_right.size()));
        if(rms>1.25)continue;
        // Edge midpoints underestimate short contacts. Recover the actual
        // extent only for independent, clear edge pairs, and take the
        // smaller of the two physical lengths. Never count across the gap.
        if(local&&!distant&&longest<=16&&strong>=2&&span<12&&rms<=.95&&hits.size()<=96){
            auto reach=[&](int i,int j){
                auto &x=coast.boundary[i],&y=coast.boundary[j];
                double d=0;
                for(int u:{x.u,x.v})for(int v:{y.u,y.v})
                    d=std::max(d, double(norm2(sheet.point(u)-sheet.point(v))));
                return std::sqrt(d);
            };
            for(auto &p:hits)if(cost(p,t)<=4.){
                auto &m=matches[p.other];
                for(auto &q:hits)if(q.other>p.other&&cost(q,t)<=4.){
                    auto &n=matches[q.other];
                    if(m.first==n.first||m.second==n.second)continue;
                    span=std::max(span,std::min(reach(m.first,n.first),reach(m.second,n.second)));
                }
            }
        }
        if(distant&&(longest<=24||strong<4||span<12||rms>.95))continue;
        // A small island can have only one free edge, but a large sheet must
        // have a line of support, not one nearby corner at a crossing.
        auto smaller=std::min(piece(a).pixels,piece(b).pixels);
        if(local){
            if(strong<2||span<3||rms>1.1)continue;
            if(longest>16&&(strong<3||span<8))continue;
            if(count*2<int(hits.size())){
                if(strong<4||span<12)continue;
                int peak=0;
                for(auto &p:hits)if(cost(p,t)<=4.){
                    int yes=0,no=0;
                    for(auto &w:hits)if(norm2(p.a-w.a)<=48*48&&norm2(p.b-w.b)<=48*48){
                        if(cost(w,t)<=4.)yes++;else no++;
                    }
                    if(yes>=2*no)peak=std::max(peak,yes);
                    if(peak>=4)break;
                }
                if(peak<4)continue;
            }
        }
        if(!internal && smaller>512&&(independent<2||strong<2||span<3.0))continue;
        bool needs_size=!internal&&((smaller>5000&&(independent<3||span<7.0))||
                                    (smaller>50000&&(independent<4||span<12.0)));
        if(needs_size!=portion_only)continue;
        // A short measured rim can justify a smaller cut. Require the
        // stricter local evidence here and enforce the actual size later.
        if(portion_only&&(!diagnose||!trials||!local||distant||longest>16||
                          strong<2||span<6.||rms>.95))continue;
        if(!internal&&!diagnose&&trees[a].intersects(trees[b],t)){
            overlap_seen=true;
            continue;
        }
        vector<Joint> links;
        vector<plane::Polygon> polys;
        std::unordered_set<int> used;
        for(auto &p:hits){
            int id=p.other;
            if(!evidence[id].clear()||cost(p,t)>4.)continue;
            auto &m=matches[id];
            if(used.count(m.first)||used.count(m.second))continue;
            Joint link;
            if(!(prefilter?prefilter->propose(id,t,link):make_joint(id,t,link)))continue;
            auto e=coast.boundary[m.first],f=coast.boundary[m.second];
            auto q=triangle(link.first,e,f,t),r=triangle(link.second,e,f,t);
            bool conflict=false;
            for(auto &poly:polys)if(poly.intersects(q)||poly.intersects(r)){conflict=true;break;}
            if(conflict)continue;
            for(auto &prev:links)for(auto v:{prev.first,prev.second}){
                auto w=face_geometry(sheet,v);
                if(duplicate(w,face_geometry(sheet,link.first))||duplicate(w,face_geometry(sheet,link.second)))conflict=true;
            }
            if(conflict)continue;
            used.insert(m.first);used.insert(m.second);
            links.push_back(link);polys.push_back(q);polys.push_back(r);
        }
        if(links.size()==1&&matches[links.front().match].facing<.38f)continue;
        if(links.empty()||((local||trials)&&links.size()<2)){if(out.links.empty())out.verdict="no_valid_strip";continue;}
        double confidence=0;for(auto &link:links)confidence+=link.quality;
        confidence*=std::sqrt(double(independent))*std::sqrt(1.+std::min(span,80.))/(1+rms);
        if(accepted&&strong>=2&&links.size()>=2&&span>=6){
            accepted->push_back({a,b,t,out.witnesses,strong,span,confidence,rms,links,"possible"});
        }
        if(confidence>out.confidence){
            out.confirmed=strong;out.span=span;out.confidence=confidence;out.rms=rms;
            out.relative=t;out.links=std::move(links);out.verdict="possible";
        }
    }
    if(out.links.empty()&&overlap_seen)out.verdict="uv_overlap";
    return out;
}

inline void orient_matches(vector<EdgeMatch> &matches,const Coast &coast){
    for(auto &m:matches){
        int i=coast.boundary[m.first].component,j=coast.boundary[m.second].component;
        if(i>j)std::swap(m.first,m.second);
        if(!coast.sign.empty()&&coast.sign[coast.parts[i].section]!=coast.sign[coast.parts[j].section])
            m.cosine=-m.cosine;
    }
}
struct LinkRecord {
    int a,b;
    Pose relative;
    int witnesses,confirmed;
    double span,confidence,rms;
    u64 n;
};
// A new fit to the surviving subset of the rim can move a distant end
// into its neighbour. Retest the pose used to partition the material too.
// Neither the cut nor this pose authorizes even one triangle of a seam.
inline std::unordered_map<u64,Pose> partition_poses(const fs::path &dir){
    std::unordered_map<u64,Pose> poses;
    std::ifstream in(dir/"clips.csv");string line;
    if(!std::getline(in,line)||line.find(",hint_cos,")==string::npos)return poses;
    while(std::getline(in,line)){
        std::istringstream row(line);string item;
        auto next=[&](){
            check(bool(std::getline(row,item,',')),"incomplete partition pose");
            return item;
        };
        for(int i=0;i<3;i++)next();
        int a=std::stoi(next()),b=std::stoi(next());
        for(int i=5;i<14;i++)next();
        Pose t{std::stod(next()),std::stod(next()),std::stod(next()),std::stod(next())};
        check(a>=0&&b>=0&&a!=b&&std::isfinite(t.tx)&&std::isfinite(t.ty)&&
              std::abs(t.c*t.c+t.s*t.s-1.)<1.e-7,"invalid partition pose");
        poses.emplace(edge_key(a,b),a<b?t:inverse(t));
    }
    check(in.eof(),"failed reading partition poses");
    return poses;
}
inline void propose_links(const fs::path &base,const fs::path &dir,int threads){
    check(threads>0&&threads<=64&&!fs::exists(dir/"proposals.bin"),"bridge settings");
    Coast coast;coast.read_files(dir);
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,coast);
    auto profiles=load<Profile>(dir/"profiles.bin");
    check(profiles.size()==matches.size(),"missing scan profiles");
    OutputMesh sheet;sheet.load_files(base,dir);
    auto trees=plane::build(sheet,coast,threads);
    Existing world(sheet);
    BridgeContext context{sheet,coast,trees,world,matches,profiles};
    const auto hints=partition_poses(dir);
    vector<Candidate> order;
    for(int i=0;i<int(matches.size());i++){
        auto &m=matches[i];int a=coast.boundary[m.first].component,b=coast.boundary[m.second].component;
        if(m.cosine>=.88f)order.push_back({a,b,i});
    }
    std::sort(order.begin(),order.end());
    vector<size_t> begin;
    for(size_t i=0;i<order.size();i++)if(!i||order[i].first!=order[i-1].first||order[i].second!=order[i-1].second)
        begin.push_back(i);
    begin.push_back(order.size());
    std::ofstream out(dir/"proposals.partial",std::ios::binary),csv(dir/"proposals.csv");
    csv<<"a,b,internal,contacts,witnesses,confirmed,links,span,rms,confidence,verdict\n"<<std::setprecision(9);
    u64 proposals=0,bridges=0,verified_poses=0;
    for(size_t lo=0;lo+1<begin.size();lo+=8192){
        size_t n=std::min<size_t>(8192,begin.size()-lo-1);
        vector<Proposal> group(n),alternate(n);
        parallel(threads,n,[&](size_t j){
            auto start_at=begin[lo+j],stop=begin[lo+j+1];
            auto &p=group[j];p=context.propose(order,start_at,stop);
            auto it=hints.find(edge_key(p.a,p.b));if(it==hints.end())return;
            auto &t=it->second;
            if(p.links.size()>=2&&std::abs(p.relative.c-t.c)+std::abs(p.relative.s-t.s)+
               std::abs(p.relative.tx-t.tx)+std::abs(p.relative.ty-t.ty)<1.e-9)return;
            auto q=context.search(order,start_at,stop,false,true,false,&t);
            if(q.links.size()<2)q=context.search(order,start_at,stop,false,false,false,&t);
            if(q.links.size()<2)q=context.search(order,start_at,stop,false,true,true,&t);
            if(q.links.size()<2||q.confirmed<2)return;
            if(!p.links.empty())alternate[j]=std::move(p);
            p=std::move(q);
        });
        for(size_t j=0;j<n;j++){
            auto &p=group[j];bool internal=coast.parts[p.a].section==coast.parts[p.b].section;
            csv<<p.a<<','<<p.b<<','<<internal<<','<<begin[lo+j+1]-begin[lo+j]<<','
               <<p.witnesses<<','<<p.confirmed<<','<<p.links.size()<<','<<p.span<<','<<p.rms<<','
               <<p.confidence<<','<<p.verdict<<'\n';
            auto emit=[&](const Proposal &q){
                if(q.links.empty())return;
                LinkRecord record{q.a,q.b,q.relative,q.witnesses,q.confirmed,q.span,q.confidence,q.rms,q.links.size()};
                write(out,&record,1);write(out,q.links.data(),q.links.size());
                ++proposals;bridges+=q.links.size();
            };
            emit(p);
            if(!alternate[j].links.empty()){
                const auto &q=alternate[j];
                csv<<q.a<<','<<q.b<<','<<internal<<','<<begin[lo+j+1]-begin[lo+j]<<','
                   <<q.witnesses<<','<<q.confirmed<<','<<q.links.size()<<','<<q.span<<','<<q.rms<<','
                   <<q.confidence<<','<<q.verdict<<'\n';
                emit(alternate[j]);verified_poses++;
            }
        }
        if((lo+n)%65536==0||lo+n==begin.size()-1)
            std::cout<<"tested "<<lo+n<<"/"<<begin.size()-1<<" viable "<<proposals<<" joints "<<bridges
                     <<" at "<<seconds()<<" s"<<std::endl;
    }
    out.close();csv.close();check(out.good()&&csv.good(),"incomplete bridge proposals");
    if(!hints.empty())std::cout<<"retained two measured fits for "<<verified_poses<<" pairs"<<std::endl;
    fs::rename(dir/"proposals.partial",dir/"proposals.bin");
}
} // namespace gc
