#include "ann_workflow.h"
#include "ann_io.h"
#include "ann_platform.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace ann {
using orch::Json;

Json handoff_job(const std::string &root, const std::string &workspace, const std::string &config,
                 const std::string &action, const std::string &path, const std::string &lines,
                 const std::string &result)
{
    Json job=Json::object(), argv=Json::array(), resources=Json::object(), tags=Json::array();
    for(const auto &a:std::vector<std::string>{venv_python(root), join_path(root,"scripts/ink/annotator_handoff.py"),
        action,"--workspace",workspace,"--config",config,"--path",path,"--lines",lines,"--result",result})
        argv.push(Json::string(a));
    job.set("name",Json::string("annotator: "+action+" annotation ZIP"));
    job.set("owner",Json::string("annotator"));job.set("argv",argv);job.set("cwd",Json::string(root));
    job.set("submit_key",Json::string("annotator:handoff:"+result));
    resources.set("threads",Json::number(2));resources.set("mem_gb",Json::number(4));
    resources.set("gpu",Json::string("none"));job.set("resources",resources);
    job.set("priority",Json::number(5));tags.push(Json::string("handoff"));job.set("tags",tags);
    return job;
}

Json chart_turn_job(const std::string &root, const std::string &sheet, int piece, int rot, bool flip)
{
    Json job=Json::object(), argv=Json::array(), resources=Json::object(), tags=Json::array(), env=Json::object();
    std::vector<std::string> a{venv_python(root), "-u", join_path(root,"scripts/ink/chart_turn.py"), "turn", "--sheet", sheet,
                               "--piece", std::to_string(piece), "--rot", std::to_string(rot)};
    if (flip) a.push_back("--flip");
    for (const auto &s:a) argv.push(Json::string(s));
    job.set("name",Json::string("annotator: turn chart "+std::to_string(piece)+" of "+sheet+" by "+std::to_string(rot)+
                                (flip?" degrees + mirror":" degrees")+" and re-pack the sheet"));
    job.set("owner",Json::string("annotator"));job.set("argv",argv);job.set("cwd",Json::string(root));
    env.set("PYTHONUNBUFFERED",Json::string("1"));job.set("env",env);
    job.set("submit_key",Json::string("annotator:chart_turn:"+sheet+":"+std::to_string(piece)));   /* one at a time per piece */
    resources.set("threads",Json::number(8));resources.set("mem_gb",Json::number(24));
    resources.set("gpu",Json::string("none"));job.set("resources",resources);job.set("mem_cap",Json::boolean(false));
    job.set("priority",Json::number(9));tags.push(Json::string("annotator"));tags.push(Json::string("chart_turn"));job.set("tags",tags);
    return job;
}

std::vector<Box> workflow_display_boxes(const Box &crop, const std::vector<Turn> &turns)
{
    auto boxes=display_to_crop_rects(crop,turns);
    // A box covering a whole turned piece is still one box. Do not draw artificial internal seams.
    for(size_t i=0;i<boxes.size();i++)for(size_t j=i+1;j<boxes.size();) {
        auto &a=boxes[i];const auto &b=boxes[j];
        bool join=(a.y0==b.y0 && a.y1==b.y1 && a.x0<=b.x1 && b.x0<=a.x1) ||
                  (a.x0==b.x0 && a.x1==b.x1 && a.y0<=b.y1 && b.y0<=a.y1);
        if(join){a={std::min(a.x0,b.x0),std::min(a.y0,b.y0),std::max(a.x1,b.x1),std::max(a.y1,b.y1)};
            boxes.erase(boxes.begin()+j);i=(size_t)-1;break;}
        ++j;
    }
    return boxes;
}

Box workflow_piece_box(const std::vector<Fragment> &pieces, int piece, int width, int height)
{
    Box b{width,height,0,0};
    for (const auto &f : pieces) if (fragment_selection(f) == piece) {
        b.x0=std::min(b.x0,f.crop.x0); b.y0=std::min(b.y0,f.crop.y0);
        b.x1=std::max(b.x1,f.crop.x1); b.y1=std::max(b.y1,f.crop.y1);
    }
    if (b.x1<=b.x0 || b.y1<=b.y0) return Box{};
    return Box{std::max(0,b.x0),std::max(0,b.y0),std::min(width,b.x1),std::min(height,b.y1)};
}

bool CompareData::load(const std::string &path, std::string &err)
{
    std::string text; Json j;
    if(!read_file(path,text) || orch::json_parse(text,j) || j.str("schema")!="annotator-comparison-v1") {
        err="The physical comparison is not ready yet."; return false;
    }
    before=j.str("before"); after=j.str("after"); spacing=(int)j.num("spacing",64);
    unresolved=(int)j.num("annotations_needing_attention"); anchors.clear(); added.clear();lost.clear();annotations.clear();
    if(const Json *a=j.get("after_to_before")) for(const Json &r:a->a) if(r.a.size()==6) {
        bool good=true; for(const auto &v:r.a) good=good && v.type==Json::Number && std::isfinite(v.n);
        if(good) anchors.push_back({r.a[0].n,r.a[1].n,r.a[2].n,r.a[3].n,r.a[4].n,r.a[5].n});
    }
    auto boxes=[&](const char *key,std::vector<Box> &out,bool tiles) {
        if(const Json *a=j.get(key)) for(const Json &r:a->a) if(r.a.size()==2) {
            int x=(int)r.a[0].n*(tiles?spacing:1),y=(int)r.a[1].n*(tiles?spacing:1);
            out.push_back({x,y,x+spacing,y+spacing});
        }
    };
    boxes("added",added,false); boxes("lost",lost,false); boxes("annotation_tiles",annotations,true);
    return !before.empty() && !after.empty() && spacing>0;
}

bool CompareData::map(double x,double y,ComparePoint &out) const
{
    if(translate) {                                       // a close-up and its snapped draft: one page, one depth
        out.x=x+dx;out.y=y+dy;out.depth=0;out.sign=1;out.scale=1;out.rotate=false;
        return std::isfinite(out.x) && std::isfinite(out.y);
    }
    // Fit a local affine map only to verified anchors. Abstain at gaps and conflicting seams.
    double weight=0,mx=0,my=0,bx=0,by=0,dep=0,sign=0;
    double radius=1.8*spacing;
    std::vector<const CompareAnchor*> near;
    for(const auto &a:anchors) if(std::hypot(a.x-x,a.y-y)<radius) near.push_back(&a);
    if(near.size()<3) return false;
    for(const auto *a:near) { weight+=1; mx+=a->x;my+=a->y;bx+=a->bx;by+=a->by;dep+=a->depth;sign+=a->sign; }
    mx/=weight;my/=weight;bx/=weight;by/=weight;
    double xx=0,xy=0,yy=0,ux=0,uy=0,vx=0,vy=0;
    for(const auto *a:near) { double dx=a->x-mx,dy=a->y-my,du=a->bx-bx,dv=a->by-by;
        xx+=dx*dx;xy+=dx*dy;yy+=dy*dy;ux+=dx*du;uy+=dy*du;vx+=dx*dv;vy+=dy*dv; }
    double det=xx*yy-xy*xy;
    if(det<1e-6) return false;
    double a=(yy*ux-xy*uy)/det,b=(xx*uy-xy*ux)/det,c=(yy*vx-xy*vy)/det,d=(xx*vy-xy*vx)/det;
    double error=0;
    for(const auto *p:near) error+=std::pow(p->bx-bx-a*(p->x-mx)-b*(p->y-my),2)+std::pow(p->by-by-c*(p->x-mx)-d*(p->y-my),2);
    if(std::sqrt(error/weight)>4 || std::abs(sign/weight)<.7 || a*d-b*c<.25 || a*d-b*c>4) return false;
    out.x=bx+a*(x-mx)+b*(y-my);out.y=by+c*(x-mx)+d*(y-my);
    out.depth=dep/weight;out.sign=sign/weight;out.scale=std::sqrt(a*d-b*c);out.rotate=a+d<0;
    return true;
}

int workflow_selftest(const std::string &)
{
    int fail=0;
    Json zip=handoff_job("D:/repo","D:/a workspace","D:/config.json","export","C:/Dropbox/a b.zip","all","D:/result.json");
    fail+=zip.get("argv")->a.size()!=13 || zip.get("argv")->a[8].s!="C:/Dropbox/a b.zip";
    fail+=zip.get("resources")->str("gpu")!="none" || zip.str("submit_key")!="annotator:handoff:D:/result.json";
    Json turn=chart_turn_job("D:/repo","PHercX_sheet",1018,90,false), turnf=chart_turn_job("D:/repo","PHercX_sheet",7,270,true);
    fail+=turn.get("argv")->a.size()!=10 || turn.get("argv")->a[3].s!="turn" || turn.get("argv")->a[7].s!="1018" || turn.get("argv")->a[9].s!="90";
    fail+=turnf.get("argv")->a.size()!=11 || turnf.get("argv")->a[10].s!="--flip" || turn.str("submit_key")!="annotator:chart_turn:PHercX_sheet:1018";
    fail+=turn.get("resources")->str("gpu")!="none" || turn.get("tags")->a.size()!=2;
    std::vector<Fragment> f{{1,{0,0,80,100},0,0},{2,{90,0,180,100},0,0},{1,{0,100,80,140},0,0}};
    Box b=workflow_piece_box(f,1,200,200);fail+=b.x0!=0||b.x1!=80||b.y1!=140;
    {   /* a close-up | snapped pair: the after point moved by the page origins' difference, same depth, no turn */
        CompareData pair;pair.before="L_cuA";pair.after="L_cuS";pair.translate=true;pair.dx=5;pair.dy=-3;
        ComparePoint p;
        fail+=!pair.map(10,10,p) || p.x!=15 || p.y!=7 || p.scale!=1 || p.depth!=0 || p.sign!=1 || p.rotate;
        CompareData none;none.before="a";none.after="b";       /* no anchors and no translation: abstains */
        fail+=none.map(10,10,p);
    }
    std::vector<Turn> turns{{0,0,800,600,TURN_FLIP_LR,1}};
    auto boxes=workflow_display_boxes({0,0,1600,600},turns);
    fail+=boxes.size()!=1 || boxes[0].x0!=0 || boxes[0].x1!=1600;
    boxes=workflow_display_boxes({100,40,600,500},turns);
    fail+=boxes.size()!=1 || boxes[0].x0!=200 || boxes[0].x1!=700;
    boxes=workflow_display_boxes({600,40,1000,500},turns);
    fail+=boxes.size()!=2; // a partial selection crosses a turned piece: its displayed parts really are separate.
    CompareData data; ComparePoint out;
    for(int y=0;y<=256;y+=64) for(int x=0;x<=256;x+=64)data.anchors.push_back({(double)x,(double)y,x+37.,y+18.,2.,1.});
    fail+=!data.map(123,117,out)||std::abs(out.x-160)>1e-6||std::abs(out.y-135)>1e-6||std::abs(out.depth-2)>1e-6;
    fail+=data.map(3000,117,out);
    for(auto &a:data.anchors) {a.bx=400-a.x;a.by=400-a.y;}
    fail+=!data.map(123,117,out)||!out.rotate||std::abs(out.x-277)>1e-6;
    std::fprintf(stderr,"  workflow: whole pieces, physical comparison and gap abstention %s\n",fail?"FAIL":"PASS");
    return fail?1:0;
}
}
