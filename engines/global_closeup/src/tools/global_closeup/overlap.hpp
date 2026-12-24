#pragma once
#include "stitch.hpp"

namespace gc {
struct Impact {
    double area=0;
    int overlaps=0,hits=0;
    double distance=0,peak=0;
    UV point;
    bool timed_out=false;
};
inline std::pair<double,UV> intersect_area(const plane::Polygon &a,const plane::Polygon &b){
    UV src[16],dst[16];int n=b.n;
    std::copy_n(b.p,n,src);
    for(int i=0;i<a.n;i++){
        UV x=a.p[i],d=a.p[(i+1)%a.n]-x;
        UV p=src[n-1];double before=det(d,p-x);int k=0;
        for(int j=0;j<n;j++){
            UV q=src[j];double after=det(d,q-x);
            if((before>0)!=(after>0))dst[k++]=p+(q-p)*(before/(before-after));
            if(after>0)dst[k++]=q;
            p=q;before=after;
        }
        if(k<3)return {};
        n=k;std::copy_n(dst,n,src);
    }
    double mass=0;UV center{};
    for(int i=0;i<n;i++){
        center=center+src[i];
        if(i>1)mass+=det(src[i-1]-src[0],src[i]-src[0]);
    }
    return {std::abs(mass)*.5,center*(1./n)};
}
inline V nearest_corner(const OutputMesh &sheet,int section,UV q){
    auto &s=sheet.sections[section];
    int h=s.step;double u=std::floor(q.x/h)*h+s.offset,v=std::floor(q.y/h)*h;
    int closest=-1;double d=1.e20;
    for(double row:{v,v+h}){
        // The input can already be reflected before orientation. Infer the
        // actual row order instead of assuming which sign runs left to right.
        int i=int(s.v0),j=int(s.v1);
        while(i<j){
            int k=(i+j)/2;
            if(sheet.coord(k).y<row)i=k+1;else j=k;
        }
        if(i==int(s.v1)||sheet.coord(i).y!=row)continue;
        // Partitioning can duplicate the first corner of a reversed
        // row. Equal neighbours carry no information about direction.
        // Bound this row and compare its endpoints, then inspect every
        // copy in the two columns bracketing the overlap.
        int end=i;j=int(s.v1);
        while(end<j){
            int k=end+(j-end)/2;
            if(sheet.coord(k).y==row)end=k+1;else j=k;
        }
        bool reversed=sheet.coord(end-1).x<sheet.coord(i).x;
        j=end;
        while(i<j){
            int k=(i+j)/2;auto xy=sheet.coord(k);
            if(reversed?xy.x>u+h:xy.x<u)i=k+1;else j=k;
        }
        for(int l=i;l<end;l++){
            auto p=sheet.coord(l);if(p.y!=row||p.x>u+h||p.x<u)break;
            double distance=norm2(p-UV{q.x+s.offset,q.y});
            if(distance<d){d=distance;closest=l;}
        }
    }
    check(closest>=0,"projected overlap misses grid");
    return sheet.point(closest);
}
inline void impact(const BridgeContext &context,int a,int b,Pose t,Impact &out,int i=0,int j=0){
    if(out.timed_out)return;
    auto &left=context.trees[a],&right=context.trees[b];
    auto &x=left.nodes[i],&y=right.nodes[j];
    if(!x.box.overlaps(y.box.moved(t)))return;
    if(x.left>=0&&(y.left<0||x.box.area()>=y.box.area())){
        impact(context,a,b,t,out,x.left,j);impact(context,a,b,t,out,x.right,j);return;
    }
    if(y.left>=0){
        impact(context,a,b,t,out,i,y.left);impact(context,a,b,t,out,i,y.right);return;
    }
    for(int m=y.begin;m<y.end;m++){
        auto q=right.runs[m].polygon().moved(t);auto box=q.box();
        if(!box.overlaps(x.box))continue;
        for(int n=x.begin;n<x.end;n++){
            auto &run=left.runs[n];if(!box.overlaps(run.bounds()))continue;
            auto p=run.polygon();
            if(!p.intersects(q))continue;
            auto [area,at]=intersect_area(p,q);out.area+=area;out.overlaps++;
            if(out.hits<32&&area>1.e-6){
                auto u=nearest_corner(context.sheet,context.piece(a).section,at);
                auto v=nearest_corner(context.sheet,context.piece(b).section,t.inverse(at));
                ++out.hits;double gap=len(u-v);
                out.distance+=gap;out.peak=std::max(out.peak,gap);out.point=at;
            }
            if(out.area>=25000||out.overlaps>10000){out.timed_out=true;return;}
        }
    }
}
inline bool hinge_pose(const BridgeContext &,int,bool,Pose &);
// A good match at the contact can put the remote end of a long donor
// through an existing sheet. Preserve alternative measured positions for
// the cutter instead of deciding solely on the longest supported seam.
inline vector<Proposal> contour_poses(const BridgeContext &ctx,const vector<Candidate> &order,
                                      size_t lo,size_t hi,const Proposal &prior){
    vector<Pose> seeds;
    vector<int> clear;
    for(size_t j=lo;j<hi;++j){
        int id=order[j].index;
        if(ctx.evidence[id].clear()&&usable_alignment(ctx.matches[id],ctx.evidence[id]))clear.push_back(id);
    }
    if(clear.size()<2)return {};
    size_t stride=(clear.size()+11)/12;
    for(size_t j=0;j<clear.size();j+=stride){
        int id=clear[j];auto w=ctx.observation(id);
        if(!w.c&&!w.s)continue;
        seeds.push_back(local_frame(w));
        for(bool flip:{false,true}){
            Pose t;
            if(hinge_pose(ctx,id,flip,t)&&cost(w,t)<=4.)seeds.push_back(t);
        }
    }
    if(seeds.empty())return {};
    vector<Proposal> all,result;
    ctx.search(order,lo,hi,true,true,false,nullptr,&seeds,&all);
    std::stable_sort(all.begin(),all.end(),[](const auto &a,const auto &b){
        return a.confidence>b.confidence;
    });
    auto box=ctx.trees[prior.b].box();
    auto distinct=[&](const Pose &a,const Pose &b){
        for(double x:{box.x0,box.x1})for(double y:{box.y0,box.y1})
            if(norm2(a.apply({x,y})-b.apply({x,y}))>16.)return true;
        return false;
    };
    for(auto &p:all){
        if(p.links.size()<2||p.span<6||p.confirmed<2)continue;
        if(!prior.links.empty()&&!distinct(p.relative,prior.relative))continue;
        if(std::any_of(result.begin(),result.end(),[&](auto &q){return !distinct(p.relative,q.relative);}))continue;
        result.push_back(std::move(p));
        if(result.size()==3)break;
    }
    return result;
}
inline void diagnose(const fs::path &base,const fs::path &dir,int threads,bool alternatives=false){
    check(threads>0&&threads<=64&&!fs::exists(dir/"collision.csv"),"diagnosis settings");
    Coast coast;coast.read_files(dir);
    auto matches=load<EdgeMatch>(dir/"matches.bin");orient_matches(matches,coast);
    auto profiles=load<Profile>(dir/"profiles.bin");check(profiles.size()==matches.size(),"profiles");
    OutputMesh sheet;sheet.load_files(base,dir);
    auto trees=plane::build(sheet,coast,threads);Existing world(sheet);
    BridgeContext context{sheet,coast,trees,world,matches,profiles};
    vector<u64> credit(coast.parts.size());
    if(alternatives)for(auto &r:entitlements(dir))credit.at(r.candidates.front())+=r.pixels;
    std::set<u64> failed;
    std::ifstream csv(dir/"proposals.csv");string line;
    check(bool(std::getline(csv,line)),"missing proposal audit");
    while(std::getline(csv,line)){
        if(line.substr(line.rfind(',')+1)!="uv_overlap")continue;
        auto i=line.find(',');
        failed.insert(edge_key(std::stoi(line),std::stoi(line.substr(i+1))));
    }
    vector<Candidate> order;
    for(int i=0;i<int(matches.size());i++){
        auto &m=matches[i];if(m.cosine<.88f)continue;
        int a=coast.boundary[m.first].component,b=coast.boundary[m.second].component;
        if(failed.count(edge_key(a,b)))order.push_back({a,b,i});
    }
    std::sort(order.begin(),order.end());
    vector<size_t> begin;
    for(size_t i=0;i<order.size();i++)if(!i||order[i].first!=order[i-1].first||order[i].second!=order[i-1].second)
        begin.push_back(i);
    begin.push_back(order.size());
    check(begin.size()==failed.size()+1,"stale rejection ledger");
    std::ofstream stream(dir/"diagnostic.bin",std::ios::binary),report(dir/"overlap.partial");
    report<<"a,b,left,right,witnesses,span,links,overlap_area,capped,patches,probes,gap_mean,gap_max,verdict\n"
          <<std::setprecision(10);
    for(size_t lo=0;lo+1<begin.size();lo+=4096){
        size_t n=std::min<size_t>(4096,begin.size()-lo-1);
        vector<vector<Proposal>> result(n);vector<vector<Impact>> area(n);
        parallel(threads,n,[&](size_t j){
            size_t first=begin[lo+j],last=begin[lo+j+1];
            auto &list=result[j];
            auto p=context.propose(order,first,last,true);
            if(alternatives&&credit[p.a]+credit[p.b]>=10000&&
               context.piece(p.a).section!=context.piece(p.b).section)
                list=contour_poses(context,order,first,last,p);
            list.insert(list.begin(),std::move(p));
            area[j].resize(list.size());
            for(size_t k=0;k<list.size();k++){
                auto &q=list[k];
                if(!q.links.empty())impact(context,q.a,q.b,q.relative,area[j][k]);
            }
        });
        for(size_t j=0;j<n;j++)for(size_t k=0;k<result[j].size();k++){
            auto &p=result[j][k];auto &s=area[j][k];
            report<<p.a<<','<<p.b<<','<<context.piece(p.a).pixels<<','<<context.piece(p.b).pixels<<','
                  <<p.witnesses<<','<<p.span<<','<<p.links.size()<<','<<s.area<<','<<s.timed_out<<','<<s.overlaps
                  <<','<<s.hits<<','<<s.distance/std::max(s.hits,1)<<','<<s.peak<<','<<p.verdict<<'\n';
            if(!p.links.empty()){
                LinkRecord record{p.a,p.b,p.relative,p.witnesses,p.confirmed,p.span,p.confidence,p.rms,p.links.size()};
                write(stream,&record,1);write(stream,p.links.data(),p.links.size());
            }
        }
        std::cout<<"analysed "<<lo+n<<" of "<<failed.size()<<" at "<<seconds()<<" s"<<std::endl;
    }
    stream.close();report.close();check(stream.good()&&report.good(),"incomplete overlap audit");
    fs::rename(dir/"overlap.partial",dir/"collision.csv");
}
} // namespace gc
