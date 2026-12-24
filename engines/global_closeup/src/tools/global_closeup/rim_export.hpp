#pragma once
#include "stitch.hpp"

namespace gc {
// Terminal sparse UV corrections on a partition. A corner is stable under
// insertion of new UV images, whereas vertex numbers after a cut are not.
struct RimExport {
    struct Motion {UV shift;int island;};
    std::unordered_map<int,Motion> delta;
    vector<uint8_t> active,pages;
    void prepare(const fs::path &dir,const OutputMesh &sheet,const Coast &coast,const vector<StitchMap> &map){
        if(!fs::exists(dir/"rim_delta.csv"))return;
        active.resize(sheet.m.nv);pages.resize(map.size());
        auto prior=load<int>(dir/"ancestor.i32");
        std::ifstream in(dir/"rim_delta.csv");string line;
        check(bool(std::getline(in,line))&&line=="proposal,corner,vertex,island,dx,dy","bad rim motion header");
        while(std::getline(in,line)){
            std::replace(line.begin(),line.end(),',',' ');
            std::istringstream s(line);int key,vertex,old;u32 k;UV move;
            check(bool(s>>key>>k>>vertex>>old>>move.x>>move.y)&&key>=0&&
                  size_t(k)<sheet.m.nf*3&&norm2(move)>0.&&norm2(move)<=.65*.65+1.e-10,"bad UV motion");
            int island=coast.labels[k/3],v=sheet.m.faces[k];
            auto &pose=map[island];
            auto t=pose.local;
            UV change{t.c*move.x-t.s*move.y,t.s*move.x+t.c*move.y};
            check(prior.at(island)==old&&delta.emplace(v,Motion{change,island}).second,"UV motion changed owner");
            active[v]=pages.at(pose.frame)=1;
        }
        check(in.eof(),"truncated UV changes");
    }
    UV apply(int vertex,UV point)const{
        return !active.empty()&&active[vertex]?point+delta.at(vertex).shift:point;
    }
    template<class P>void audit(const OutputMesh &sheet,const vector<P> &frames,const Coast &coast,
                                const fs::path &out,int threads)const{
        // An all-rigid win has a motion header but no changed triangles.
        // Emit an explicit zero receipt so publication can distinguish it
        // from an interrupted audit or a non-terminal run.
        if(active.empty())return;
        vector<u64> checked(frames.size());
        vector<double> error(frames.size());
        const auto &data=sheet.m;
        parallel(threads,frames.size(),[&](size_t k){
            if(!pages[k])return;
            auto &frame=frames[k];
            auto xy=[&](int id){return sheet.coord(id)-frame.origin;};
            auto shape=[&](int j){
                auto v=data.faces+3ull*j;
                return plane::Polygon{{xy(v[0]),xy(v[1]),xy(v[2]),{}},3};
            };
            struct Entry {int id;plane::Polygon poly;};
            vector<Entry> altered;
            auto moved=[&](int j){
                auto v=data.faces+3ull*j;
                return active[v[0]]||active[v[1]]||active[v[2]];
            };
            plane::Box limit;
            for(int j:frame.faces)if(moved(j)){
                auto f=data.faces+3ull*j;
                if(size_t(j)<coast.labels.size())for(int v:{f[0],f[1],f[2]})if(active[v])
                    check(delta.at(v).island==coast.labels[j],"movement escaped a cut");
                auto poly=shape(j);
                double d=BridgeContext::distortion(face_geometry(sheet,{f[0],f[1],f[2]}),poly);
                if(!(d<=.10000001))throw std::runtime_error("packed rim distortion at face "+std::to_string(j));
                error[k]=std::max(error[k],d);
                altered.push_back({j,poly});
                limit.include(poly.box());
            }
            check(!altered.empty(),"unreferenced UV movement");
            checked[k]=altered.size();
            // Every unchanged pair has already passed the ordinary atlas
            // verification. Check each changed face against its entire page
            // in packed coordinates, including all prior and new seams.
            for(int j:frame.faces){
                auto q=shape(j);
                auto b=q.box();
                if(!limit.overlaps(b))continue;
                for(auto &entry:altered)if(entry.id!=j&&entry.poly.box().overlaps(b)&&entry.poly.intersects(q))
                    throw std::runtime_error("packed rim overlap "+std::to_string(j)+" with "+std::to_string(entry.id));
            }
        });
        u64 total=std::accumulate(checked.begin(),checked.end(),u64(0));
        std::ofstream receipt(out/"rim_validation.json");
        receipt<<"{\"shifted_vertices\":"<<delta.size()<<",\"touched_faces\":"<<total
               <<",\"frames\":"<<std::count(pages.begin(),pages.end(),1)<<",\"max_distortion\":"
               <<std::setprecision(17)<<*std::max_element(error.begin(),error.end())
               <<",\"flat_overlaps\":0}\n";
        receipt.close();check(receipt.good(),"incomplete final rim audit");
        std::cout<<"verified "<<delta.size()<<" displacements on "<<total<<" faces at "<<seconds()<<" s"<<std::endl;
    }
};
} // namespace gc
