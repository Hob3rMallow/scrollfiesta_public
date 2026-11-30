/* App's polygon editor. Measurement, clipping and persistence live in ann_area
   and ann_candidates; this file only manages interaction with the native canvas. */
static AreaPolygon resize_handles(const AreaPolygon &polygon)
{
    if(polygon.empty())return {};
    double x0=polygon[0].x,x1=x0,y0=polygon[0].y,y1=y0;
    for(auto p:polygon){x0=std::min(x0,p.x);x1=std::max(x1,p.x);y0=std::min(y0,p.y);y1=std::max(y1,p.y);}
    return {{x0,y0},{(x0+x1)/2,y0},{x1,y0},{x1,(y0+y1)/2},
            {x1,y1},{(x0+x1)/2,y1},{x0,y1},{x0,(y0+y1)/2}};
}

void App::area_start(const Candidate *from,bool resize)
{
    const Region *r=region();
    if(!r || img_.valid.px.empty()) { message("Open a loaded line to draw an area",true); return; }
    area_draft_={}; area_undo_.clear(); area_parent_.clear(); area_region_=r->name;
    if(from) {
        if(!area_geometry_current(*from)){message("This line's source geometry changed. Draw a new perimeter.",true);return;}
        area_parent_=from->id;area_draft_.outline=from->polygon;area_draft_.letters=from->letters;
        if(area_draft_.outline.empty()) {
            const Box b=from->display;
            area_draft_.outline={{(double)b.x0,(double)b.y0},{(double)b.x1,(double)b.y0},
                                 {(double)b.x1,(double)b.y1},{(double)b.x0,(double)b.y1}};
        }
        area_draft_.closed=true;center_on(from->display);
    }
    painting_=cand_mode_=cu_mode_=cand_drag_=defect_mode_=false;stroke_end(false);
    area_active_=true;area_letters_=false;area_resize_=resize;area_drag_=-1;panel_tab_=3;test_panel_scroll_=0;
}
void App::area_remember()
{
    if(area_undo_.size()>=100)area_undo_.erase(area_undo_.begin());
    area_undo_.push_back(area_draft_);
}
void App::area_undo()
{
    if(area_undo_.empty())return;
    area_draft_=area_undo_.back();area_undo_.pop_back();area_drag_=-1;
    if(!area_draft_.closed)area_letters_=false;
}
bool App::area_geometry_current(const Candidate &c) const
{
    const Region *r=region();if(!r||c.region!=r->name)return false;
    std::vector<Candidate::Src> src;
    auto boxes=display_to_crop_rects(c.display,r->turns);
    if(!c.polygon.empty()) {
        auto current=area_to_crop(c.polygon,r->turns);AreaPolygon envelope;
        if(current.size()!=c.crop_polygons.size())return false;
        for(size_t i=0;i<current.size();++i) {
            if(current[i].size()!=c.crop_polygons[i].size())return false;
            for(size_t j=0;j<current[i].size();++j)
                if(std::hypot(current[i][j].x-c.crop_polygons[i][j].x,current[i][j].y-c.crop_polygons[i][j].y)>1e-6)return false;
            envelope.insert(envelope.end(),current[i].begin(),current[i].end());
        }
        boxes={area_bounds(envelope)};
    }
    for(const auto &b:boxes)for(const auto &f:frags_) {
        Box i{std::max(b.x0,f.crop.x0),std::max(b.y0,f.crop.y0),std::min(b.x1,f.crop.x1),std::min(b.y1,f.crop.y1)};
        if(i.x1>i.x0&&i.y1>i.y0)src.push_back({f.piece,fragment_source_box(f,i)});
    }
    auto key=[](const Candidate::Src &s){return std::make_tuple(s.piece,s.rect.x0,s.rect.y0,s.rect.x1,s.rect.y1);};
    auto old=c.source;auto less=[&](const Candidate::Src&a,const Candidate::Src&b){return key(a)<key(b);};
    std::sort(src.begin(),src.end(),less);std::sort(old.begin(),old.end(),less);
    if(src.size()!=old.size()||src.empty())return false;
    for(size_t i=0;i<src.size();++i)if(key(src[i])!=key(old[i]))return false;
    return true;
}
bool App::area_letter_ok(AreaPoint p) const
{
    const Region *r=region();
    if(!r||r->name!=area_region_||!area_draft_.closed||!std::isfinite(p.x)||!std::isfinite(p.y)
       ||p.x<0||p.y<0||p.x>=r->width||p.y>=r->height||!area_contains(area_draft_.outline,p))return false;
    int x=(int)std::floor(p.x),y=(int)std::floor(p.y);turn_point(r->turns,x,y);
    return x>=0&&y>=0&&x<img_.valid.w&&y<img_.valid.h&&img_.valid.px[(size_t)y*img_.valid.w+x]!=0;
}
int App::area_letter_count() const
{
    int n=0;
    for(size_t i=0;i<area_draft_.letters.size();++i) {
        auto p=area_draft_.letters[i];if(!area_letter_ok(p))continue;
        bool duplicate=false;
        for(size_t j=0;j<i;++j)if(std::hypot(p.x-area_draft_.letters[j].x,p.y-area_draft_.letters[j].y)<1)duplicate=true;
        if(!duplicate)++n;
    }
    return n;
}
bool App::area_save(bool for_beauty,std::string &why)
{
    const Region *r=region();
    if(!area_active_||!r||r->name!=area_region_||!area_draft_.closed){why="Close a perimeter on the current line first";return false;}
    if(!cands_loaded_){why="The saved candidates are still loading";return false;}
    Candidate c;c.id="c"+utc_compact();c.created=utc_iso();c.region=r->name;c.scroll=r->scroll;c.sheet=r->sheet;c.box=r->box;
    c.voxel_um=voxel_for(r->scroll,c.voxel_source);c.polygon=area_draft_.outline;c.letters=area_draft_.letters;c.replaces_id=area_parent_;
    if(!measure_polygon_candidate(c,img_.valid,frags_,r->turns,why))return false;
    if(for_beauty&&!c.within_rule()){why="Use Save region to keep this outline with its over-limit or unmeasured flag";return false;}
    if(for_beauty&&!c.beauty_ready()){why="Mark at least ten letters inside the perimeter on valid papyrus";return false;}
    if(!area_parent_.empty()&&!cands_.remove(area_parent_,why))return false;
    cands_.add(c);cands_save();area_active_=false;area_drag_=-1;
    char b[180];std::snprintf(b,sizeof b,"Saved polygon: %.6f cm2, %d letter markers%s",c.area_cm2,c.letters_inside,
        c.voxel_um<=0?"; area unmeasured":!c.within_rule()?"; exceeds 4 cm2":c.beauty_ready()?"; ready for a beauty report":"; draft");
    why=b;return true;
}
void App::area_input(bool over)
{
    const Region *r=region();if(!r||r->name!=area_region_){area_active_=false;area_drag_=-1;return;}
    ImGuiIO &io=ImGui::GetIO();double x,y;cv_.to_image(io.MousePos.x,io.MousePos.y,x,y);
    if(x<0 || y<0) { if(!ImGui::IsMouseDown(ImGuiMouseButton_Left))area_drag_=-1;return; }
    if(!area_draft_.outline.empty() && !cv_.layout.same_group(area_draft_.outline.front().x,area_draft_.outline.front().y,x,y)) {
        if(over && ImGui::IsMouseClicked(ImGuiMouseButton_Left))message("Keep this perimeter on one chart; turn off Align charts in one row to work across charts.",false);
        if(!ImGui::IsMouseDown(ImGuiMouseButton_Left))area_drag_=-1;
        return;
    }
    AreaPoint p{std::max(0.,std::min((double)r->width,x)),std::max(0.,std::min((double)r->height,y))};
    auto hit_test=[&](const AreaPolygon &points) {
        int best=-1;double distance=12;
        for(size_t i=0;i<points.size();++i){float sx,sy;cv_.to_screen(points[i].x,points[i].y,sx,sy);
            double d=std::hypot(io.MousePos.x-sx,io.MousePos.y-sy);if(d<distance){distance=d;best=(int)i;}}
        return best;
    };
    if(area_drag_!=-1) {
        if(ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            if(area_drag_==-10000) {
                auto b=area_bounds(area_drag_before_.outline);
                double dx=std::max(-(double)b.x0,std::min((double)r->width-b.x1,p.x-area_drag_origin_.x));
                double dy=std::max(-(double)b.y0,std::min((double)r->height-b.y1,p.y-area_drag_origin_.y));
                area_draft_.outline=area_drag_before_.outline;
                for(auto &v:area_draft_.outline){v.x+=dx;v.y+=dy;}
            } else if(area_drag_>=10000) {
                auto handles=resize_handles(area_drag_before_.outline);
                const int handle=area_drag_-10000;
                double x0=handles[0].x,y0=handles[0].y,x1=handles[4].x,y1=handles[4].y;
                if(handle==0||handle==6||handle==7)x0=std::min(p.x,x1-1);
                if(handle==2||handle==3||handle==4)x1=std::max(p.x,x0+1);
                if(handle==0||handle==1||handle==2)y0=std::min(p.y,y1-1);
                if(handle==4||handle==5||handle==6)y1=std::max(p.y,y0+1);
                double w=handles[4].x-handles[0].x,h=handles[4].y-handles[0].y;
                if(w>0&&h>0) {
                    area_draft_.outline=area_drag_before_.outline;
                    for(auto &v:area_draft_.outline) {
                        v.x=x0+(v.x-handles[0].x)*(x1-x0)/w;
                        v.y=y0+(v.y-handles[0].y)*(y1-y0)/h;
                    }
                }
            } else if(area_drag_>=0)area_draft_.outline[(size_t)area_drag_]=p;
            else area_draft_.letters[(size_t)(-area_drag_-2)]=p;
        } else area_drag_=-1;
        return;
    }
    if(!over||!ImGui::IsMouseClicked(ImGuiMouseButton_Left))return;
    if(area_resize_ && !area_letters_ && area_draft_.closed) {
        int handle=hit_test(resize_handles(area_draft_.outline));
        if(handle>=0) {
            area_remember();area_drag_before_=area_draft_;area_drag_origin_=p;area_drag_=10000+handle;
        } else if(io.KeyShift && area_contains(area_draft_.outline,p)) {
            area_remember();area_drag_before_=area_draft_;area_drag_origin_=p;area_drag_=-10000;
        }
        return;
    }
    auto &points=area_letters_?area_draft_.letters:area_draft_.outline;
    const int hit=hit_test(points);
    if(!area_draft_.closed) {
        area_remember();
        if(hit==0&&points.size()>=3)area_draft_.closed=true;
        else if(points.size()<256)points.push_back(p);
        return;
    }
    if(hit>=0) {
        if(io.KeyAlt){if(area_letters_||points.size()>3){area_remember();points.erase(points.begin()+hit);}return;}
        area_remember();area_drag_before_=area_draft_;area_drag_origin_=p;area_drag_=area_letters_?-hit-2:hit;return;
    }
    if(area_letters_) {
        p={std::floor(p.x)+.5,std::floor(p.y)+.5};
        if(area_letter_ok(p)){area_remember();points.push_back(p);}
        else message("Place the letter marker inside the outline on valid papyrus",true);
        return;
    }
    if(io.KeyShift&&area_contains(points,p)) {
        area_remember();area_drag_before_=area_draft_;area_drag_origin_=p;area_drag_=-10000;return;
    }
    // Insert a corner on a nearby edge, in screen pixels so zoom never changes the hit target.
    double nearest=12;int edge=-1;AreaPoint at;
    for(size_t i=0;i<points.size();++i) {
        auto a=points[i],b=points[(i+1)%points.size()];float ax,ay,bx,by;cv_.to_screen(a.x,a.y,ax,ay);cv_.to_screen(b.x,b.y,bx,by);
        double dx=bx-ax,dy=by-ay,len=dx*dx+dy*dy;if(len<=0)continue;
        double t=std::max(0.,std::min(1.,((io.MousePos.x-ax)*dx+(io.MousePos.y-ay)*dy)/len));
        double d=std::hypot(io.MousePos.x-(ax+t*dx),io.MousePos.y-(ay+t*dy));
        if(d<nearest){nearest=d;edge=(int)i;at={a.x+t*(b.x-a.x),a.y+t*(b.y-a.y)};}
    }
    if(edge>=0&&points.size()<256){area_remember();points.insert(points.begin()+edge+1,at);area_drag_=edge+1;}
}
void App::area_draw(ImDrawList *dl)
{
    const Region *r=region();if(!r)return;
    auto screen=[&](AreaPoint p){float x,y;cv_.to_screen(p.x,p.y,x,y);return ImVec2(x,y);};
    auto outline=[&](const AreaPolygon &p,bool closed,ImU32 col,bool handles) {
        for(size_t i=1;i<p.size();++i)dl->AddLine(screen(p[i-1]),screen(p[i]),col,2.0f);
        if(closed&&p.size()>2)dl->AddLine(screen(p.back()),screen(p.front()),col,2.0f);
        if(handles)for(auto v:p){auto q=screen(v);dl->AddCircleFilled(q,4.5f,IM_COL32(25,25,25,255));dl->AddCircle(q,4.5f,col,12,1.5f);}
    };
    for(const auto &c:cands_.list())if(c.region==r->name&&!c.polygon.empty()&&!(area_active_&&area_parent_==c.id))
        outline(c.polygon,true,IM_COL32(60,220,230,220),false);
    if(!area_active_||r->name!=area_region_)return;
    std::string src,why;double um=voxel_for(r->scroll,src),cm2=area_pixels(area_draft_.outline)*um*um/1e8;
    bool valid=area_draft_.closed&&area_valid(area_draft_.outline,r->width,r->height,why)&&um>0&&cm2<=kFirstLettersMaxCm2;
    ImU32 col=valid?IM_COL32(70,245,170,255):IM_COL32(255,150,70,255);
    outline(area_draft_.outline,area_draft_.closed,col,!area_resize_ || !area_draft_.closed);
    if(area_resize_ && area_draft_.closed && !area_letters_) {
        auto handles=resize_handles(area_draft_.outline);
        AreaPolygon box={handles[0],handles[2],handles[4],handles[6]};
        outline(box,true,IM_COL32(255,205,60,200),false);
        for(auto v:handles) {
            auto q=screen(v);
            dl->AddRectFilled(ImVec2(q.x-5,q.y-5),ImVec2(q.x+5,q.y+5),IM_COL32(25,25,25,255));
            dl->AddRect(ImVec2(q.x-5,q.y-5),ImVec2(q.x+5,q.y+5),col,0,0,2);
        }
    }
    if(!area_draft_.closed&&!area_draft_.outline.empty())dl->AddLine(screen(area_draft_.outline.back()),ImGui::GetIO().MousePos,col,1);
    for(size_t i=0;i<area_draft_.letters.size();++i) {
        auto p=screen(area_draft_.letters[i]);ImU32 ink=area_letter_ok(area_draft_.letters[i])?IM_COL32(255,235,95,255):IM_COL32(255,85,85,255);
        dl->AddCircle(p,7,ink,16,2);char n[20];std::snprintf(n,sizeof n,"%zu",i+1);dl->AddText(ImVec2(p.x+9,p.y-9),ink,n);
    }
    if(!area_draft_.outline.empty()) {
        auto b=area_bounds(area_draft_.outline);auto p=screen({(double)b.x0,(double)b.y0});
        char text[120];std::snprintf(text,sizeof text,"%.6f / 4.000000 cm2  |  %d / 10 letters",cm2,area_letter_count());
        ImVec2 size=ImGui::CalcTextSize(text);dl->AddRectFilled(ImVec2(p.x,p.y-23),ImVec2(p.x+size.x+10,p.y-2),IM_COL32(10,15,20,230),3);
        dl->AddText(ImVec2(p.x+5,p.y-21),col,text);
    }
}
void App::area_panel()
{
    const Region *r=region();
    ImGui::BeginDisabled(!r);
    if(panel_button(area_active_?"Restart polygon (Alt+Q)":"Polygon area (Alt+Q)","area_start"))area_start();
    ImGui::EndDisabled();
    if(!area_active_||!r||r->name!=area_region_)return;
    if(area_draft_.closed) {
        if(ImGui::Checkbox("Resize with handles",&area_resize_))area_drag_=-1;
        ui_mark("area_resize_mode");
    }
    ImGui::TextWrapped(area_resize_ && area_draft_.closed?
        "Drag a corner or side handle to resize. Shift-drag inside to move the outline. Letter markers stay on their source pixels. Save region applies the change; Cancel keeps the saved region.":
        "Click corners; click the first corner or press Enter to close. Drag corners; click an edge to add one; Alt-click to remove. Shift-drag inside to move the outline. Right-drag to pan.");
    std::string src,why;double um=voxel_for(r->scroll,src),cm2=area_pixels(area_draft_.outline)*um*um/1e8;
    bool geometry=area_draft_.closed&&area_valid(area_draft_.outline,r->width,r->height,why);
    bool allowed=geometry&&std::isfinite(um)&&um>=0;
    bool within=allowed&&um>0&&cm2<=kFirstLettersMaxCm2;
    int letters=area_letter_count();
    if(um>0) {
        ImGui::Text("Scan scale: %.3f um per pixel",um);
        if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",src.c_str());
        ImGui::TextColored(within?ImVec4(.3f,.95f,.6f,1):ImVec4(1,.55f,.3f,1),"%.6f / 4.000000 cm2  |  %d / 10 letters",cm2,letters);
    } else {
        ImGui::TextWrapped("Scan scale unavailable. You can save the outline in pixels; its area will be marked unmeasured.");
        if(ImGui::CollapsingHeader("Known scan scale (optional)")) {
            ImGui::TextWrapped("Use the voxel size recorded with the scan, in micrometres. It cannot be calculated from the displayed image.");
            ImGui::InputFloat("um per pixel",&voxel_override_,0,0,"%.3f");
        }
    }
    ImGui::TextWrapped("The enclosed area counts, including gaps. Mark letters you can read; markers do not assess legibility.");
    if(!area_draft_.closed) {
        ImGui::TextWrapped(area_draft_.outline.size()<3?"Add at least three corners, then press Enter.":"Press Enter to close the perimeter before saving.");
        ImGui::BeginDisabled(area_draft_.outline.size()<3);
        if(panel_button("Close perimeter (Enter)","area_close")){area_remember();area_draft_.closed=true;}
        ImGui::EndDisabled();
    } else {
        if(!geometry)ImGui::TextWrapped("%s",why.c_str());
        if(geometry)ImGui::TextWrapped("Perimeter closed. Save region keeps your outline.");
        if(um>0&&cm2>4)ImGui::TextWrapped("Exceeds 4 cm2. You can save this region; it will be marked over the limit.");
        if(letters<10)ImGui::TextWrapped("Letter markers are optional when saving a region. Mark ten legible letters for beauty readiness.");
        if(ImGui::Checkbox("Mark letters",&area_letters_))area_drag_=-1;ui_mark("area_letters");
        if(area_letters_)ImGui::TextWrapped("Click each letter once. Drag a marker to move it; Alt-click to remove. Red markers are outside the outline or papyrus.");
        ImGui::BeginDisabled(!geometry||um<=0||cm2<=0);
        if(panel_button("Resize outline to 3.99 cm2","area_fit")) {
            double s=std::sqrt(3.99/cm2);AreaPoint center;for(auto p:area_draft_.outline){center.x+=p.x;center.y+=p.y;}
            center.x/=area_draft_.outline.size();center.y/=area_draft_.outline.size();auto q=area_draft_.outline;
            for(auto &p:q){p.x=center.x+(p.x-center.x)*s;p.y=center.y+(p.y-center.y)*s;}
            if(area_valid(q,r->width,r->height,why)){area_remember();area_draft_.outline=q;}
            else message("Resized outline would leave the image. Move it inward first.",true);
        }
        ImGui::EndDisabled();
    }
    ImGui::BeginDisabled(area_undo_.empty());if(panel_button("Undo (Ctrl+Z)","area_undo"))area_undo();ImGui::EndDisabled();
    ImGui::SameLine();if(panel_button("Cancel (Esc)","area_cancel")){area_active_=false;area_drag_=-1;}
    ImGui::BeginDisabled(!allowed||!cands_loaded_);
    if(panel_button("Save region","area_draft")){bool ok=area_save(false,why);message(why,!ok);}
    ImGui::EndDisabled();ImGui::SameLine();
    ImGui::BeginDisabled(!within||letters<10||!cands_loaded_);
    if(panel_button("Save for beauty","area_save")){bool ok=area_save(true,why);message(why,!ok);}
    ImGui::EndDisabled();ImGui::Separator();
}
