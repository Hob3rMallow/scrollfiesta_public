#include <float.h>
/* Source-connected pieces share a frame even through missing charts.
 * Unrelated frames can be translated apart without changing a source seam. */
typedef struct AnpRegion {
    size_t root,charts,faces;
    double lo[2],hi[2],shift[2];
    double origin[2],gradient[2],cosine,sine;
    double turn_lo,turn_hi,angular_gradient[2];
    size_t supported_charts;
    /* the wrap index as layout keys (AsmRibbonKey.wrap_known): the region's wrap range, its charts' radius sum,
     * and the gap placed before it (the measured arc to the previous region on the same wrap, or a wrap break) */
    int32_t wrap_lo,wrap_hi;size_t wrap_charts;double radius_sum,gap_before;
    /* Handedness against the scroll (winding ribbon only): area-weighted
     * sign((dP/du x dP/dv) . inward), cross product in the (z,y,x) order of
     * chart xyz -- > 0 is the handedness of the team's VC3D reading canvases
     * (sheet_layers' census, checked on PHerc0139 against the exact 3-D map
     * onto their canvases).  A rotation cannot change it: a piece flattened
     * mirror-image is presented with u -> -u (mirror = 1) and its charts'
     * ASM_CHART_MIRROR toggled, so every piece shows the recto the same way
     * round and the scroll axis runs the same way down every piece.
     * Reading orientation (2026-10-04): aligned to increasing phase, that
     * frame runs +u OUTWARD along the spiral and, with the team's handedness,
     * puts the scroll's bottom at the top of the rows -- PHerc0343 and every
     * measured sheet read upside down (blind letter tests, 2026-10-03).  Each
     * region whose rows run the scan-Z way most of the area's rows run in that
     * frame is turned half round (+u inward, the scroll's top up; the
     * handedness is unchanged), and the regions run from the outer end, the
     * beginning of the text.  A region whose own rows already run the other
     * way (a phase frame turned by a weak angular gradient) is left as it is:
     * scan Z is measured on every piece, the phase direction is not. */
    double handed;
    int mirror;
    /* The fibre frame (asm_fibre_frame.h, winding ribbon with a CT only): the piece's summed texture moments in the
     * assembly frame, and the turn that lays its fibre cross along the axes, applied after the phase frame and before
     * the reading half-turn (which keeps the cross on the axes). */
    AsmFibreMoments fm;
    AsmFibreTurn ft;
    int32_t sheet,window;double sheet_at;   /* (2026-12-25) a window of a large sheet (-1: none) and where that sheet begins, in turns */
} AnpRegion;
typedef struct AnpStats {
    size_t regions,charts,faces,passing_before,passing_after,mirrored,turned;
    size_t fibre_measured,fibre_lengthwise,fibre_main,fibre_weak;
    double fibre_turn_abs;
    int32_t first_bad_chart;
    double seconds,width,height,gap;
    int kept;
    const char *reason;
} AnpStats;

static int anp_order(const void *a,const void *b)
{
    const AnpRegion *x=a,*y=b;double hx=x->hi[1]-x->lo[1],hy=y->hi[1]-y->lo[1];
    if(hx!=hy)return hx>hy?-1:1;
    double wx=x->hi[0]-x->lo[0],wy=y->hi[0]-y->lo[0];
    if(wx!=wy)return wx>wy?-1:1;
    return x->root<y->root?-1:x->root>y->root;
}

/* The region's presentation frame of a UV point: about its origin, reflected
 * (u -> -u) for a mirror-imaged region, then rotated. */
static inline void anp_frame(const AnpRegion *r,const double *uv,double out[2])
{
    double x=uv[0]-r->origin[0],y=uv[1]-r->origin[1];
    if(r->mirror)x=-x;
    out[0]=r->cosine*x-r->sine*y;out[1]=r->sine*x+r->cosine*y;
}

/* Signed handedness weight of one chart's placed faces against the inward
 * direction at the chart's centroid (see AnpRegion.handed). */
static double anp_chart_handedness(const AsmChart *ch,const double *uv,const AsmAxis *axis)
{
    double foot[3],in[3],l=0,sum=0;
    AsmAxis_project(axis,ch->centroid,NULL,NULL,NULL,foot);
    for(int d=0;d<3;d++){in[d]=foot[d]-ch->centroid[d];l+=in[d]*in[d];}
    l=sqrt(l);if(!(l>1e-9) || !isfinite(l))return 0;
    for(int d=0;d<3;d++)in[d]/=l;
    for(size_t k=0;k<ch->nf;k++){
        const int32_t *t=ch->faces+3*k;
        const double *p=uv+2*(size_t)t[0],*q=uv+2*(size_t)t[1],*s=uv+2*(size_t)t[2];
        double det=(q[0]-p[0])*(s[1]-p[1])-(s[0]-p[0])*(q[1]-p[1]),e[3],g[3],c[3];
        if(!(fabs(det)>1e-20))continue;
        for(int d=0;d<3;d++){
            e[d]=(double)ch->xyz[3*(size_t)t[1]+(size_t)d]-ch->xyz[3*(size_t)t[0]+(size_t)d];
            g[d]=(double)ch->xyz[3*(size_t)t[2]+(size_t)d]-ch->xyz[3*(size_t)t[0]+(size_t)d];
        }
        c[0]=e[1]*g[2]-e[2]*g[1];c[1]=e[2]*g[0]-e[0]*g[2];c[2]=e[0]*g[1]-e[1]*g[0];
        sum+=(det>0?1:-1)*(c[0]*in[0]+c[1]*in[1]+c[2]*in[2]);
    }
    return isfinite(sum)?sum:0;
}

static int anp_winding_order(const void *a,const void *b)
{
    const AnpRegion *x=a,*y=b;
    if(x->turn_lo!=y->turn_lo)return x->turn_lo<y->turn_lo?-1:1;
    if(x->turn_hi!=y->turn_hi)return x->turn_hi<y->turn_hi?-1:1;
    return x->root<y->root?-1:x->root>y->root;
}

/* Reading order of the winding ribbon: from the outer end (see AnpRegion). */
static int anp_reading_order(const void *a,const void *b)
{return anp_winding_order(b,a);}

/* (2026-12-25) The same with the windows of large sheets (AsmRun.window_sheet): those of one sheet side by side, from its outer end inward, the
 * sheet where its outer end lies; every other region has sheet_at = turn_lo and keeps its place. */
static int anp_window_order(const void *a,const void *b)
{
    const AnpRegion *x=a,*y=b;
    if(x->sheet>=0 && x->sheet==y->sheet)return x->window!=y->window?(x->window>y->window)-(x->window<y->window):anp_reading_order(a,b);
    if(x->sheet_at!=y->sheet_at)return x->sheet_at>y->sheet_at?-1:1;
    if(x->sheet>=0 || y->sheet>=0){
        size_t p=x->sheet>=0?(size_t)x->sheet:x->root,q=y->sheet>=0?(size_t)y->sheet:y->root;
        if(p!=q)return p>q?-1:1;
    }
    return anp_reading_order(a,b);
}
static void anp_window_keys(const AsmRun *run,AnpRegion *regions,size_t n)
{
    double *outer=malloc((run->n_charts?run->n_charts:1)*sizeof *outer);
    for(size_t c=0;outer && c<run->n_charts;c++)outer[c]=-DBL_MAX;
    for(size_t i=0;i<n;i++){
        AnpRegion *r=regions+i;r->sheet=run->window_sheet[r->root];r->window=run->window_number[r->root];r->sheet_at=r->turn_lo;
        if(outer && r->sheet>=0)outer[r->sheet]=fmax(outer[r->sheet],r->turn_hi);
    }
    for(size_t i=0;outer && i<n;i++)if(regions[i].sheet>=0)regions[i].sheet_at=outer[regions[i].sheet];
    if(!outer)for(size_t i=0;i<n;i++)regions[i].sheet=-1;
    free(outer);
}

/* The scan-Z run of a region's rows in its presentation frame: the v
 * component of its integrated Z gradient, reflected and rotated with it. */
static inline double anp_rows_z(const AnpRegion *r)
{return r->sine*r->gradient[0]+r->cosine*r->gradient[1];}

/* Turn half round every region whose rows run the scan-Z way most of the
 * area's rows run (an unmeasured region goes with them); the regions turned,
 * or SIZE_MAX for a non-finite gradient.  See AnpRegion. */
static size_t anp_reading_turn(AnpRegion *regions,size_t n)
{
    double majority=0;size_t turned=0;
    for(size_t i=0;i<n;i++)majority+=anp_rows_z(regions+i);
    if(!isfinite(majority))return SIZE_MAX;
    for(size_t i=0;i<n;i++){
        AnpRegion *r=regions+i;
        if(anp_rows_z(r)*majority>=0){r->cosine=-r->cosine;r->sine=-r->sine;turned++;}
    }
    return turned;
}

/* (v22c, 2026-10-24) A rigid move cannot change a seam inside a region: the two measures differ by rounding only.  Every
 * moved coordinate carries a few ulp of the layout's extent (the frame's products, the slot's shift), a residual -- a
 * signed combination of up to four coordinates a side -- at most 16 ulp, and the energy sum w/2 (a^2+b^2) then moves by
 * at most 16 ulp(extent) * sum w (|a|+|b|) <= 16 ulp(extent) * 2 sqrt(mass energy) (Cauchy-Schwarz).  The PHerc0358
 * 32^3 pack (270k vox wide) refused a kept, passing required seam over 3e-8 on an energy of 2.38 against the bare 1e-8
 * relative rule and left the box without an assembly; four times the bound is allowed on top of that rule.  A pass
 * lost while the energy stays within the bound is a tie at the four-voxel threshold, the same rounding. */
static double anp_seam_rounding(double extent,const AsmSeamMeasure *m)
{
    return 4*16*DBL_EPSILON*fmax(extent,1)*2*sqrt(fmax(m->mass,0)*fmax(m->energy,0));
}
static double anp_seam_tolerance(double extent,const AsmSeamMeasure *old)
{
    return 1e-8*fmax(1,old->energy)+anp_seam_rounding(extent,old);
}
static int anp_seam_regressed_within(const AsmSeamMeasure *old,const AsmSeamMeasure *next,int same,int required,double tol)
{
    int within=next->invalid==old->invalid && fabs(next->energy-old->energy)<=tol;
    if(same && old->pass && !next->pass && !within)return 1;
    if(required && (old->invalid!=next->invalid || next->energy>old->energy+tol))return 1;
    return 0;
}
static int anp_seam_regressed(const AsmSeamMeasure *old,const AsmSeamMeasure *next,int same,int required,double extent)
{
    return anp_seam_regressed_within(old,next,same,required,anp_seam_tolerance(extent,old));
}

/* (v22d, 2026-12-01) The v22c bound takes a seam residual for a combination of moved coordinates with weights near one
 * ("at most 16 ulp").  A witness's weights are its trim face's inverse times its gap (aff_trim): on a sliver face they
 * run to hundreds, and the rigid move's rounding is multiplied by them (AsmField_residual: "large extrapolation
 * weights").  The PHerc0175A 42^3 slab 01 grow-join (one winding ribbon, extent 1.54e7 vox) refused required seam 93788
 * at +6.9e-6 on an energy of 1.46 against the v22c tolerance 2.67e-6, and the slab had no grow-join.  This bound follows
 * each witness:
 *   - a moved coordinate carries at most ~5.3 eps extent (anp_frame's difference, products and sum, then the slot's
 *     shift); 8 eps extent is allowed;
 *   - the difference of two moved coordinates carries twice that, a residual component sum_k<3 |c_k| times it, and the
 *     residual vector sqrt 2 times that (D);
 *   - the witness's energy w/2 (|a|^2+|b|^2) then moves by at most w (|a| D_a + D_a^2/2 + |b| D_b + D_b^2/2).
 * Four times the bound is allowed, as in v22c.  The v22c tolerance stays the floor (fmax) and the bound is consulted only
 * after v22c refuses, so every seam v22c admitted is still admitted and a layout v22c passed is unchanged.  The bound is
 * only as sharp as the seam's witnesses: a near-degenerate face (weights ~1e5) widens its own seam's bound to ~1e-2 in
 * energy at extent 1.5e7, still far below a real displacement's (the selftest refuses a vertex moved 1 vox). */
static double anp_seam_witness_rounding(const AsmField *f,size_t seam,const double *uv,double extent)
{
    const AsmFieldSeam *s=f->seams+seam;
    const double unit=4*2*8*DBL_EPSILON*fmax(extent,1)*1.4142135623730951;
    double sum=0;
    for(size_t k=0;k<s->count;k++){
        const AsmWitness *w=f->witness+s->first+k;
        if(!w->valid || !(w->weight>0))continue;
        double moved=0;
        for(int d=0;d<2;d++){
            double r[2],c=0;AsmField_residual(w,d,uv,r);
            for(int j=0;j<3;j++)c+=fabs(w->coefficient[d][j]);
            double D=unit*c;
            moved+=hypot(r[0],r[1])*D+.5*D*D;
        }
        sum+=w->weight*moved;
    }
    return sum;
}
static double anp_seam_witness_tolerance(const AsmField *f,size_t seam,const double *uv,double extent,const AsmSeamMeasure *old)
{
    double floor=anp_seam_tolerance(extent,old),w=1e-8*fmax(1,old->energy)+anp_seam_witness_rounding(f,seam,uv,extent);
    return isfinite(w)?fmax(floor,w):floor;
}

/* owners, when supplied, names each chart's certified working frame by a
 * representative chart. Independent local coordinates cannot establish a
 * join by coincidence. NULL retains the incumbent seam-derived frames.
 * fibre, when supplied with an axis (the winding ribbon), holds each chart's
 * CT texture moments (AsmFibre_measure): every piece whose fibre cross is
 * measurable is turned to lay it along the axes (asm_fibre_frame.h), and
 * fibre_ledger (nullable) gets one row per piece. */
/* Preserve a measured material frame while retaining physical winding order.
 * Existing zero/one callers retain their previous presentation policy. */
enum { ANP_PRESERVE_FRAME = -1 };

static int anp_pack_layout(AsmRun *run,AsmField *f,double gap,double deadline,AnpStats *out,FILE *ledger,int align,const AsmAxis *axis,const size_t *owners,
                           const AsmFibreMoments *fibre,FILE *fibre_ledger)
{
    if(!out)return 0;
    double started=ves_clock_sec();memset(out,0,sizeof *out);out->gap=gap;out->reason="invalid_input";out->first_bad_chart=-1;
    Arena_T arena=Arena_new();size_t nc=run?run->n_charts:0;
    if(!run || !f || !nc || !f->nv || !(gap>0) || !isfinite(gap) || f->contacts || f->run!=run)goto done;
    for(size_t c=0;c<nc;c++)if(AsmChart_registered(run->charts+c)!=(f->vertex_offset[c]!=SIZE_MAX)){
        out->reason="incomplete_field";goto done;
    }
    if(deadline>0 && ves_clock_sec()>=deadline){out->reason="deadline";goto done;}
    AsmRibbonKey *keys=NULL;
    if(axis){
        keys=ARENA_CALLOC(arena,nc,sizeof *keys);
        if(AsmReadingOrder_ribbon_keys(run,axis,keys)){out->reason="winding_evidence_failed";goto done;}
        if(align!=ANP_PRESERVE_FRAME)align=1;
    }
    size_t *group=ARENA_ALLOC(arena,nc*sizeof *group),*index=ARENA_ALLOC(arena,nc*sizeof *index);
    for(size_t c=0;c<nc;c++){
        group[c]=owners?owners[c]:c;index[c]=SIZE_MAX;
        if(owners && (owners[c]>=nc || owners[owners[c]]!=owners[c] ||
           (f->vertex_offset[c]!=SIZE_MAX && f->vertex_offset[owners[c]]==SIZE_MAX))){
            out->reason="invalid_ownership";goto done;
        }
    }
    for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *s=f->seams+i;AsmSeamMeasure m;AsmField_seam(f,i,f->uv,&m);
        if(owners){
            int same=group[s->a]==group[s->b];
            if(!same && s->required && f->vertex_offset[s->a]!=SIZE_MAX && f->vertex_offset[s->b]!=SIZE_MAX){
                out->reason="required_cross_frame";goto done;
            }
            out->passing_before+=same && m.pass;
        }else{
            out->passing_before+=m.pass;
            if(s->required || m.pass){size_t a=apr_root(group,s->a),b=apr_root(group,s->b);group[a>b?a:b]=a<b?a:b;}
        }
    }
    AnpRegion *regions=ARENA_CALLOC(arena,nc,sizeof *regions);
    for(size_t c=0;c<nc;c++)if(f->vertex_offset[c]!=SIZE_MAX){
        size_t root=apr_root(group,c),at=index[root];
        if(at==SIZE_MAX){
            at=index[root]=out->regions++;regions[at].root=root;regions[at].cosine=1;
            regions[at].turn_lo=DBL_MAX;regions[at].turn_hi=-DBL_MAX;
            for(int d=0;d<2;d++){regions[at].lo[d]=DBL_MAX;regions[at].hi[d]=-DBL_MAX;}
        }
        AnpRegion *r=regions+at;r->charts++;r->faces+=run->charts[c].nf;
        if(fibre){
            const AsmFibreMoments *q=fibre+c;
            r->fm.w+=q->w;r->fm.px+=q->px;
            for(int d=0;d<2;d++){r->fm.m2[d]+=q->m2[d];r->fm.m4[d]+=q->m4[d];}
        }
        if(keys){
            r->turn_lo=fmin(r->turn_lo,keys[c].turn_lo);r->turn_hi=fmax(r->turn_hi,keys[c].turn_hi);
            r->supported_charts+=(size_t)keys[c].source_supported;
            r->radius_sum+=keys[c].radius;
            if(keys[c].wrap_known){
                if(!r->wrap_charts){r->wrap_lo=r->wrap_hi=keys[c].wrap;}
                else{if(keys[c].wrap<r->wrap_lo)r->wrap_lo=keys[c].wrap;if(keys[c].wrap>r->wrap_hi)r->wrap_hi=keys[c].wrap;}
                r->wrap_charts++;
            }
            for(int d=0;d<2;d++)r->angular_gradient[d]+=keys[c].angular_gradient[d];
            r->handed+=anp_chart_handedness(run->charts+c,f->uv+2*f->vertex_offset[c],axis);
        }
        out->charts++;out->faces+=run->charts[c].nf;
        for(size_t v=0;v<run->charts[c].nv;v++)for(int d=0;d<2;d++){
            double x=f->uv[2*(f->vertex_offset[c]+v)+d];
            if(!isfinite(x)){out->reason="nonfinite_uv";goto done;}
            r->lo[d]=fmin(r->lo[d],x);r->hi[d]=fmax(r->hi[d],x);
        }
        /* Integrate the source scan-Z gradient over represented UV faces.
         * This chooses a presentation frame, never an elastic deformation. */
        if(align>0){
            const AsmChart *ch=run->charts+c;size_t first=f->vertex_offset[c];
            for(size_t k=0;k<ch->nf;k++){
                const int32_t *t=ch->faces+3*k;
                const double *p=f->uv+2*(first+(size_t)t[0]),*q=f->uv+2*(first+(size_t)t[1]),*s=f->uv+2*(first+(size_t)t[2]);
                double u=q[0]-p[0],v=q[1]-p[1],a=s[0]-p[0],b=s[1]-p[1],det=u*b-v*a;
                double dz=(double)ch->xyz[3*(size_t)t[1]]-ch->xyz[3*(size_t)t[0]],ez=(double)ch->xyz[3*(size_t)t[2]]-ch->xyz[3*(size_t)t[0]];
                if(fabs(det)>1e-20){double sign=det>0?1:-1;r->gradient[0]+=.5*sign*(dz*b-ez*v);r->gradient[1]+=.5*sign*(ez*u-dz*a);}
            }
        }
    }
    if(align>0){
        for(size_t i=0;i<out->regions;i++){
            AnpRegion *r=regions+i;
            if(keys && r->handed<0){        /* present the mirror image's reflection: u -> -u */
                r->mirror=1;out->mirrored++;
                r->gradient[0]=-r->gradient[0];r->angular_gradient[0]=-r->angular_gradient[0];
            }
            double length=hypot(r->gradient[0],r->gradient[1]);
            if(!isfinite(length)){out->reason="nonfinite_axis_gradient";goto done;}
            if(length>1e-20){
                r->cosine=r->gradient[1]/length;r->sine=r->gradient[0]/length;
                /* Choose the equivalent frame with at most a quarter turn.
                 * Scan-Z alignment does not determine reading direction. */
                if(r->cosine<0){r->cosine=-r->cosine;r->sine=-r->sine;}
            }
            if(keys){
                double phase_length=hypot(r->angular_gradient[0],r->angular_gradient[1]);
                if(phase_length>1e-20){
                    r->cosine=r->angular_gradient[0]/phase_length;
                    r->sine=-r->angular_gradient[1]/phase_length;
                }
            }
            if(fibre && keys){              /* the fibre frame: the piece's cross along the axes (asm_fibre_frame.h) */
                AsmFibreMoments m=r->fm;
                AsmFibre_transform(&m,r->mirror,r->cosine,r->sine);
                AsmFibre_turn(&m,&r->ft);
                out->fibre_measured++;
                if(r->ft.decided_by){
                    double t=r->ft.turn_deg*3.14159265358979323846/180,tc=cos(t),ts=sin(t);
                    double rot_c=r->cosine*tc-r->sine*ts,rot_s=r->sine*tc+r->cosine*ts;
                    r->cosine=rot_c;r->sine=rot_s;
                    if(r->ft.decided_by==1)out->fibre_lengthwise++;else out->fibre_main++;
                    out->fibre_turn_abs+=fabs(r->ft.turn_deg);
                }else out->fibre_weak++;
            }
        }
        if(keys){                           /* reading orientation (see AnpRegion) */
            size_t turned=anp_reading_turn(regions,out->regions);
            if(turned==SIZE_MAX){out->reason="nonfinite_axis_gradient";goto done;}
            out->turned=turned;
        }
        for(size_t i=0;i<out->regions;i++){
            AnpRegion *r=regions+i;
            for(int d=0;d<2;d++){r->origin[d]=r->lo[d];r->lo[d]=DBL_MAX;r->hi[d]=-DBL_MAX;}
        }
        for(size_t c=0;c<nc;c++)if(f->vertex_offset[c]!=SIZE_MAX){
            AnpRegion *r=regions+index[apr_root(group,c)];size_t first=f->vertex_offset[c];
            for(size_t v=0;v<run->charts[c].nv;v++){
                double point[2];anp_frame(r,f->uv+2*(first+v),point);
                for(int d=0;d<2;d++){r->lo[d]=fmin(r->lo[d],point[d]);r->hi[d]=fmax(r->hi[d],point[d]);}
            }
        }
    }
    if(keys && run->window_sheet){   /* (2026-12-25) */
        anp_window_keys(run,regions,out->regions);qsort(regions,out->regions,sizeof *regions,anp_window_order);
    }else qsort(regions,out->regions,sizeof *regions,keys?anp_reading_order:anp_order);
    double area=0,wide=0;
    for(size_t i=0;i<out->regions;i++){
        AnpRegion *r=regions+i;index[r->root]=i;
        double w=r->hi[0]-r->lo[0],h=r->hi[1]-r->lo[1];area+=(w+gap)*(h+gap);wide=fmax(wide,w);
        if(!isfinite(area)){out->reason="nonfinite_layout";goto done;}
    }
    double limit=fmax(wide,sqrt(area)),x=0,y=0,row_height=0;
    for(size_t i=0;i<out->regions;i++){
        AnpRegion *r=regions+i;double w=r->hi[0]-r->lo[0],h=r->hi[1]-r->lo[1];
        if(!keys && x>0 && x+w>limit){y+=row_height+gap;x=0;row_height=0;}
        /* wrap-index keys: the gap before this region is the measured arc to the previous region on the same wrap
         * (turns x 2 pi x radius, at most one turn) or a visible break at a wrap boundary; otherwise the ribbon gap */
        double before=0;
        if(keys && i>0 && r->wrap_charts && regions[i-1].wrap_charts && r->charts && regions[i-1].charts){
            const AnpRegion *p=regions+i-1;
            if(p->wrap_lo<=r->wrap_hi && r->wrap_lo<=p->wrap_hi){
                double radius=.5*(p->radius_sum/(double)p->charts+r->radius_sum/(double)r->charts);
                double turns=fmin(fmax(0,p->turn_lo-r->turn_hi),1.0);
                before=fmax(gap,turns*6.283185307179586*radius);
            }else before=ASM_READING_RIBBON_WRAP_BREAK*gap;
            x+=before-gap;
        }else if(keys && i>0)before=gap;
        r->gap_before=before;
        r->shift[0]=x-r->lo[0];r->shift[1]=y-r->lo[1];
        out->width=fmax(out->width,x+w);out->height=fmax(out->height,y+h);
        x+=w+gap;row_height=fmax(row_height,h);
        if(!isfinite(x) || !isfinite(y) || !isfinite(out->width) || !isfinite(out->height)){out->reason="nonfinite_layout";goto done;}
    }
    double *candidate=ARENA_ALLOC(arena,2*f->nv*sizeof(double));
    double extent=fmax(out->width,out->height);   /* (v22c) the coordinate magnitude the seam rounding bound scales with */
    for(size_t c=0;c<nc;c++)if(f->vertex_offset[c]!=SIZE_MAX){
        const AnpRegion *r=regions+index[apr_root(group,c)];size_t first=f->vertex_offset[c];
        for(size_t v=0;v<run->charts[c].nv;v++){
            const double *o=f->uv+2*(first+v);extent=fmax(extent,fmax(fabs(o[0]),fabs(o[1])));
            double point[2];anp_frame(r,o,point);
            candidate[2*(first+v)]=point[0]+r->shift[0];
            candidate[2*(first+v)+1]=point[1]+r->shift[1];
        }
    }
    /* Certify every original face before publishing rigidly moved coordinates,
     * including inherited imperfect charts and parity-encoded source UVs. */
    for(size_t c=0;c<nc;c++)if(f->vertex_offset[c]!=SIZE_MAX){
        if(deadline>0 && ves_clock_sec()>=deadline){out->reason="deadline";goto done;}
        Arena_Mark mark=Arena_save(arena);AsmChart chart=run->charts[c];
        chart.placed_uv=f->uv+2*f->vertex_offset[c];
        AsmMetricFace *metric=ARENA_ALLOC(arena,chart.nf*sizeof *metric);AsmMetricStats old={0},next={0};
        if(AsmMetric_prepare(&chart,metric)){out->reason="source_metric_failed";out->first_bad_chart=(int32_t)c;goto done;}
        /* a reflected region is certified under the parity it will carry */
        AsmChart moved=chart;if(regions[index[apr_root(group,c)]].mirror)moved.flags^=ASM_CHART_MIRROR;
        AsmMetric_measure_encoded_uv64(&chart,metric,chart.placed_uv,&old);
        AsmMetric_measure_encoded_uv64(&moved,metric,candidate+2*f->vertex_offset[c],&next);
        int area_kept=AsmMetric_preserved(&old,&next);size_t bad_face=SIZE_MAX;
        if(!area_kept ||
           !AsmMetric_rigid_faces_preserved_parity(&chart,metric,candidate+2*f->vertex_offset[c],
                                                   (moved.flags&ASM_CHART_MIRROR)!=0,&bad_face)){
            /* Diagnostic: which test refused, and the refusing face before and after the move. */
            fprintf(stderr,"[region pack] chart %zu refused (%zu faces, area test %s; within10 %.6g -> %.6g, within25 %.6g -> %.6g of %.6g)",
                c,chart.nf,area_kept?"passed":"FAILED",old.within10,next.within10,old.within25,next.within25,old.area);
            if(bad_face!=SIZE_MAX){
                const int32_t *tf=chart.faces+3*bad_face;const double *pu=chart.placed_uv,*nu=candidate+2*f->vertex_offset[c];
                fprintf(stderr,"; face %zu reference length %.17g height %.17g along %.17g; before (%.17g,%.17g) (%.17g,%.17g) (%.17g,%.17g); after (%.17g,%.17g) (%.17g,%.17g) (%.17g,%.17g)",
                    bad_face,metric[bad_face].length,metric[bad_face].height,metric[bad_face].along,
                    pu[2*tf[0]],pu[2*tf[0]+1],pu[2*tf[1]],pu[2*tf[1]+1],pu[2*tf[2]],pu[2*tf[2]+1],
                    nu[2*tf[0]],nu[2*tf[0]+1],nu[2*tf[1]],nu[2*tf[1]+1],nu[2*tf[2]],nu[2*tf[2]+1]);
            }
            fprintf(stderr,"\n");
            out->reason="metric_regression";out->first_bad_chart=(int32_t)c;goto done;
        }
        Arena_restore(arena,mark);
    }
    size_t rounding_admitted=0;
    for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *seam=f->seams+i;
        int same=!owners || group[seam->a]==group[seam->b];
        AsmSeamMeasure old,next;AsmField_seam(f,i,f->uv,&old);AsmField_seam(f,i,candidate,&next);
        out->passing_after+=same && next.pass;
        if(anp_seam_regressed(&old,&next,same,seam->required,extent)){
            /* (v22d) the v22c bound refused: the move's rounding through this seam's own witness weights */
            double bound=anp_seam_witness_tolerance(f,i,f->uv,extent,&old);
            if(!anp_seam_regressed_within(&old,&next,same,seam->required,bound)){
                if(rounding_admitted<8)
                    fprintf(stderr,"[region pack] seam %zu within the witness rounding bound: charts %d and %d (groups %s), required %d; "
                                   "energy %.9g -> %.9g (witness bound %.3g; v22c %.3g at extent %.6g)\n",i,(int)seam->a,(int)seam->b,
                            same?"same":"different",(int)seam->required,old.energy,next.energy,bound,anp_seam_tolerance(extent,&old),extent);
                rounding_admitted++;
                continue;
            }
            /* (v22b/v22c) which seam, and why: the PHerc0358 32^3 pack refused with "seam_regression, chart -1" and nothing
             * else to go on */
            fprintf(stderr,"[region pack] seam %zu refused: charts %d and %d (groups %s), required %d; pass %d -> %d, invalid %d -> %d, "
                           "energy %.9g -> %.9g (tolerance %.3g at extent %.6g; witness bound %.3g)\n",i,(int)seam->a,(int)seam->b,
                    same?"same":"different",(int)seam->required,(int)old.pass,(int)next.pass,(int)old.invalid,(int)next.invalid,
                    old.energy,next.energy,anp_seam_tolerance(extent,&old),extent,bound);
            out->reason="seam_regression";goto done;
        }
    }
    if(rounding_admitted)
        fprintf(stderr,"[region pack] %zu seams past the v22c bound, within their witness rounding bounds (v22d)\n",rounding_admitted);
    if(deadline>0 && ves_clock_sec()>=deadline){out->reason="deadline";goto done;}
    if(ledger){
        if(fputs("chart,protected_region,du,dv,origin_u,origin_v,cosine,sine,sequence,approx_turn_lo,approx_turn_hi,source_supported_charts,mirror,wrap_lo,wrap_hi,wrap_charts,gap_before\n",ledger)<0){out->reason="ledger_failed";goto done;}
        for(size_t c=0;c<nc;c++)if(f->vertex_offset[c]!=SIZE_MAX){
            const AnpRegion *r=regions+index[apr_root(group,c)];
            if(fprintf(ledger,"%zu,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%zu,%.17g,%.17g,%zu,%d,%d,%d,%zu,%.17g\n",c,r->root,r->shift[0],r->shift[1],r->origin[0],r->origin[1],r->cosine,r->sine,index[r->root],keys?r->turn_lo:0,keys?r->turn_hi:0,r->supported_charts,r->mirror,
                       r->wrap_charts?(int)r->wrap_lo:0,r->wrap_charts?(int)r->wrap_hi:0,r->wrap_charts,r->gap_before)<0){out->reason="ledger_failed";goto done;}
        }
        if(fflush(ledger)){out->reason="ledger_failed";goto done;}
    }
    if(fibre_ledger && fibre && keys){
        if(fputs("protected_region,sequence,charts,px,weight,coherence,cross_deg,energy_near,energy_far,decided_by,turn_deg,cosine,sine,mirror\n",fibre_ledger)<0){out->reason="ledger_failed";goto done;}
        for(size_t i=0;i<out->regions;i++){
            const AnpRegion *r=regions+i;
            if(fprintf(fibre_ledger,"%zu,%zu,%zu,%zu,%.9g,%.6f,%.4f,%.9g,%.9g,%d,%.4f,%.17g,%.17g,%d\n",r->root,i,r->charts,r->fm.px,r->fm.w,
                       r->ft.coherence,r->ft.cross_deg,r->ft.energy_near,r->ft.energy_far,r->ft.decided_by,r->ft.turn_deg,r->cosine,r->sine,r->mirror)<0){
                out->reason="ledger_failed";goto done;
            }
        }
        if(fflush(fibre_ledger)){out->reason="ledger_failed";goto done;}
    }
    /* The complete field and its owner were checked above. Publishing the
     * rigid motion and its chart pointers has no remaining failure path. */
    memcpy(f->uv,candidate,2*f->nv*sizeof(double));
    for(size_t c=0;c<nc;c++)if(f->vertex_offset[c]!=SIZE_MAX){
        run->charts[c].placed_uv=f->uv+2*f->vertex_offset[c];
        if(regions[index[apr_root(group,c)]].mirror)run->charts[c].flags^=ASM_CHART_MIRROR;
    }
    out->kept=1;out->reason="kept";
done:
    out->seconds=ves_clock_sec()-started;Arena_dispose(&arena);return out->kept;
}

static int anp_pack_mode(AsmRun *run,AsmField *f,double gap,double deadline,AnpStats *out,FILE *ledger,int align)
{return anp_pack_layout(run,f,gap,deadline,out,ledger,align,NULL,NULL,NULL,NULL);}

static int anp_pack(AsmRun *run,AsmField *f,double gap,double deadline,AnpStats *out,FILE *ledger)
{return anp_pack_mode(run,f,gap,deadline,out,ledger,0);}
