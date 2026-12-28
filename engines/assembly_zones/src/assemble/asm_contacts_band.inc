/* Continuous material-width predicate. An overlap is within the tolerance
 * iff every point is within half that tolerance of an ORIGINAL boundary.
 * Internal triangulation edges never enter this query. A segment's band is
 * its rectangle plus two endpoint disks. Subtract the rectangles exactly;
 * maxima of distance to the remaining disk centers occur at polygon
 * vertices, edge/bisector intersections or Voronoi vertices. No pixel grid,
 * finite probe sampling, or polygonal approximation of circles certifies it.
 * Storage/work exhaustion returns -1, never a false clear result. */
#define ACB_VERTICES 32
#define ACB_PIECES 128
#define ACB_SEGMENTS 512   /* 128 until 2026-10-23: one self pair of PHerc1218 chart 63586 (a chart laid over itself) gathered more original boundary edges in its 4-vox box and its audit died; an overflow is now an UNMEASURED pair */
#define ACB_POINTS (2*ACB_SEGMENTS)
#define ACB_CANDIDATES 65536u
/* (2026-10-29) a gather past ACB_SEGMENTS is gathered again into storage eight times larger, up to this many
 * segments (ac_material_contact_grown): a full buffer is a storage limit, not a verdict. */
#define AC_MATERIAL_SEGMENTS_MAX (64*(size_t)ACB_SEGMENTS)

/* (2026-10-29) why a band test gave up, for the UNMEASURED diagnostics */
enum { ACB_WHY_NONE, ACB_WHY_CLIP, ACB_WHY_PIECES, ACB_WHY_ENDPOINTS, ACB_WHY_CANDIDATES, ACB_WHY_ROUNDED, ACB_WHY_INPUT };

typedef struct AcBandPoly { double xy[2*ACB_VERTICES]; int n; } AcBandPoly;
typedef struct AcBandWork {
    AcBandPoly first[ACB_PIECES],second[ACB_PIECES],temp[3];
    double point[2*ACB_POINTS];
    double *pt;size_t pt_cap;   /* the endpoint store of the current test: point[], or a larger one (acb_contact_store) */
    int why;   /* why the last acb_contact_store gave up: ACB_WHY_* */
    int pieces_cap;size_t cand_cap;   /* the current test's budgets: ACB_PIECES / ACB_CANDIDATES, or grown ones */
    int grew;   /* the growth steps the last acb_contact_grown took (0 = the fixed budgets sufficed) */
    size_t candidates;
} AcBandWork;

static double acb_segment_distance2(const double p[2],const double segment[4])
{
    double x=segment[2]-segment[0],y=segment[3]-segment[1];
    double a=p[0]-segment[0],b=p[1]-segment[1],length=x*x+y*y;
    double t=length>0?ac_max(0,ac_min(1,(a*x+b*y)/length)):0;
    a-=t*x;b-=t*y;return a*a+b*b;
}

static int acb_uncovered(const double p[2],const double *segments,size_t count,double radius2)
{
    for(size_t i=0;i<count;i++)if(acb_segment_distance2(p,segments+4*i)<=radius2)return 0;
    return 1;
}

static double acb_area(const AcBandPoly *p)
{
    double area=0;
    for(int i=1;i+1<p->n;i++)area+=ac_cross(p->xy[2*i]-p->xy[0],p->xy[2*i+1]-p->xy[1],
        p->xy[2*i+2]-p->xy[0],p->xy[2*i+3]-p->xy[1]);
    return .5*fabs(area);
}

static int acb_append(AcBandPoly *p,double x,double y)
{
    if(p->n && p->xy[2*p->n-2]==x && p->xy[2*p->n-1]==y)return 1;
    if(p->n==ACB_VERTICES)return 0;
    p->xy[2*p->n]=x;p->xy[2*p->n+1]=y;p->n++;return 1;
}

/* Keep nx*x+ny*y >= height. */
static int acb_clip(const AcBandPoly *input,double nx,double ny,double height,AcBandPoly *out)
{
    out->n=0;
    for(int i=0;i<input->n;i++){
        int j=(i+1)%input->n;const double *a=input->xy+2*i,*b=input->xy+2*j;
        double da=nx*a[0]+ny*a[1]-height,db=nx*b[0]+ny*b[1]-height;
        if(da>=0 && !acb_append(out,a[0],a[1]))return 0;
        if((da<0 && db>0) || (da>0 && db<0)){
            double t=da/(da-db);
            if(!acb_append(out,a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])))return 0;
        }
    }
    if(out->n>1 && out->xy[0]==out->xy[2*out->n-2] && out->xy[1]==out->xy[2*out->n-1])out->n--;
    return 1;
}

/* (2026-12-26) the exact check on needle-thin pieces, off unless VESUVIUS_BAND_BOX=1 (asm_contacts.h) */
static int acb_box_state;   /* 0 not read yet, 1 off, 2 on */
static int acb_box(void)
{
    int s=acb_box_state;
    if(!s){const char *v=getenv("VESUVIUS_BAND_BOX");s=v && !strcmp(v,"1")?2:1;acb_box_state=s;}
    return s==2;
}
int AsmContacts_band_box(int on){int was=acb_box();acb_box_state=on?2:1;return was;}

static int acb_inside(const AcBandPoly *p,const double at[2],double roundoff)
{
    if(acb_box())for(int d=0;d<2;d++){
        double lo=DBL_MAX,hi=-DBL_MAX;for(int i=0;i<p->n;i++){lo=ac_min(lo,p->xy[2*i+d]);hi=ac_max(hi,p->xy[2*i+d]);}
        if(at[d]<lo-roundoff || at[d]>hi+roundoff)return 0;
    }
    for(int i=0;i<p->n;i++){
        int j=(i+1)%p->n;double x=p->xy[2*j]-p->xy[2*i],y=p->xy[2*j+1]-p->xy[2*i+1];
        if(ac_cross(x,y,at[0]-p->xy[2*i],at[1]-p->xy[2*i+1]) < -roundoff*hypot(x,y))return 0;
    }
    return 1;
}

static int acb_witness(AcBandWork *work,const AcBandPoly *poly,const double p[2],int points,
                       const double *segments,size_t count,double radius2,double roundoff,double witness[2])
{
    if(++work->candidates>work->cand_cap)return -1;
    if(!isfinite(p[0]) || !isfinite(p[1]))return -1;
    if(!acb_inside(poly,p,roundoff))return 0;
    double nearest=DBL_MAX;
    for(int i=0;i<points;i++){
        double x=p[0]-work->pt[2*i],y=p[1]-work->pt[2*i+1];nearest=ac_min(nearest,x*x+y*y);
    }
    if(nearest<=radius2)return 0;
    if(acb_uncovered(p,segments,count,radius2)){if(witness)memcpy(witness,p,2*sizeof(double));return 1;}
    /* Rectangle subtraction leaves closed polygon pieces. A maximizing
     * vertex can lie exactly ON a removed rectangle even though its open
     * neighborhood is uncovered. Move toward this piece's interior by less
     * than half the endpoint-disk clearance, then validate against the exact
     * original segments. Testing only the vertex would silently miss the
     * eroded interior of a triangle cut by an internal triangulation edge. */
    double center[2]={0};
    for(int i=0;i<poly->n;i++){center[0]+=poly->xy[2*i]/poly->n;center[1]+=poly->xy[2*i+1]/poly->n;}
    double length=hypot(center[0]-p[0],center[1]-p[1]);
    double step=points && length>0?ac_min(.5,.25*(sqrt(nearest)-sqrt(radius2))/length):.5;
    double inside[2]={p[0]+step*(center[0]-p[0]),p[1]+step*(center[1]-p[1])};
    if(!acb_uncovered(inside,segments,count,radius2))return -1;
    if(witness)memcpy(witness,inside,sizeof inside);return 1;
}

/* Complete complement of the endpoint disks inside one remaining convex
 * piece. Collinear centers need only the polygon-edge candidates. */
static int acb_disk_complement(AcBandWork *work,const AcBandPoly *poly,int points,
                                const double *segments,size_t count,double radius2,double roundoff,double witness[2])
{
    int incomplete=0;
    for(int i=0;i<poly->n;i++){
        int found=acb_witness(work,poly,poly->xy+2*i,points,segments,count,radius2,roundoff,witness);
        if(found>0)return found;
        if(found<0){incomplete=1;if(work->candidates>work->cand_cap)return -1;}
    }
    /* One disk containing every vertex contains this complete convex piece. */
    for(int i=0;i<points;i++){
        int inside=1;const double *p=work->pt+2*i;
        for(int j=0;j<poly->n && inside;j++){
            double x=poly->xy[2*j]-p[0],y=poly->xy[2*j+1]-p[1];inside=x*x+y*y<=radius2;
        }
        if(inside)return 0;
    }
    for(int i=0;i<points;i++)for(int j=i+1;j<points;j++){
        const double *a=work->pt+2*i,*b=work->pt+2*j;
        double nx=b[0]-a[0],ny=b[1]-a[1],height=.5*(nx*nx+ny*ny);
        if(!(height>0))continue;
        for(int k=0;k<poly->n;k++){
            const double *start=poly->xy+2*k,*end=poly->xy+2*((k+1)%poly->n);
            double denominator=nx*(end[0]-start[0])+ny*(end[1]-start[1]);
            if(denominator==0)continue;
            double t=(height-nx*(start[0]-a[0])-ny*(start[1]-a[1]))/denominator;
            if(t<0 || t>1)continue;
            double p[2]={start[0]+t*(end[0]-start[0]),start[1]+t*(end[1]-start[1])};
            int found=acb_witness(work,poly,p,points,segments,count,radius2,roundoff,witness);
            if(found>0)return found;
            if(found<0){incomplete=1;if(work->candidates>work->cand_cap)return -1;}
        }
        for(int k=j+1;k<points;k++){
            const double *c=work->pt+2*k;
            double x=c[0]-a[0],y=c[1]-a[1],denominator=2*ac_cross(nx,ny,x,y);
            if(denominator==0)continue;
            double ab=nx*nx+ny*ny,ac=x*x+y*y;
            double p[2]={a[0]+(ab*y-ac*ny)/denominator,a[1]+(ac*nx-ab*x)/denominator};
            int found=acb_witness(work,poly,p,points,segments,count,radius2,roundoff,witness);
            if(found>0)return found;
            if(found<0){incomplete=1;if(work->candidates>work->cand_cap)return -1;}
        }
    }
    /* A rounded boundary candidate is not a clear result and cannot hide a
     * later exact positive witness. If none was established, retain failure. */
    return incomplete?-1:0;
}

/* polygon and segments are recentered in the same frame. The caller supplies
 * a scale-aware floating-point allowance, not a new physical tolerance.
 * store holds store_points segment endpoints (two doubles each); 2*count is
 * always enough (2026-10-29: a gather past ACB_SEGMENTS is measured with a
 * larger store instead of being left unmeasured). */
static int acb_contact_store(AcBandWork *work,double *store,size_t store_points,AcBandPoly *pieces_a,AcBandPoly *pieces_b,
                             int pieces_cap,size_t cand_cap,const double *polygon,int vertices,
                             const double *segments,size_t count,double tolerance,double roundoff,double witness[2])
{
    if(!work || !store || !pieces_a || !pieces_b || pieces_cap<1 || !polygon || vertices<3 || vertices>ACB_VERTICES ||
       (count && !segments) || !isfinite(tolerance) || tolerance<0 || !isfinite(roundoff) || roundoff<0)return -1;
    work->pt=store;work->pt_cap=store_points;work->why=ACB_WHY_NONE;work->pieces_cap=pieces_cap;work->cand_cap=cand_cap;
    work->candidates=0;AcBandPoly *a=pieces_a,*b=pieces_b;
    a[0].n=vertices;memcpy(a[0].xy,polygon,2*(size_t)vertices*sizeof(double));
    for(int k=0;k<2*vertices;k++)if(!isfinite(polygon[k])){work->why=ACB_WHY_INPUT;return -1;}
    for(size_t k=0;k<4*count;k++)if(!isfinite(segments[k])){work->why=ACB_WHY_INPUT;return -1;}
    if(!(acb_area(a)>0))return 0;
    double radius=.5*tolerance+roundoff,radius2=radius*radius,center[2]={0};
    if(!isfinite(radius2))return -1;
    for(int k=0;k<vertices;k++){center[0]+=polygon[2*k]/vertices;center[1]+=polygon[2*k+1]/vertices;}
    if(acb_uncovered(center,segments,count,radius2)){if(witness)memcpy(witness,center,sizeof center);return 1;}
    for(int k=0;k<vertices;k++)if(acb_uncovered(polygon+2*k,segments,count,radius2)){
        if(witness)memcpy(witness,polygon+2*k,2*sizeof(double));return 1;
    }
    for(size_t i=0;i<count;i++){
        int inside=1;
        for(int k=0;k<vertices && inside;k++)inside=acb_segment_distance2(polygon+2*k,segments+4*i)<=radius2;
        if(inside)return 0;
    }
    int pieces=1;
    for(size_t i=0;i<count && pieces;i++){
        const double *s=segments+4*i;double nx=s[2]-s[0],ny=s[3]-s[1],length=hypot(nx,ny);
        if(!(length>0))continue;nx/=length;ny/=length;
        double ax=nx*s[0]+ny*s[1],ay=-ny*s[0]+nx*s[1];int next=0;
        const double planes[12]={nx,ny,ax,-nx,-ny,-ax-length,-ny,nx,ay-radius,ny,-nx,-ay-radius};
        for(int j=0;j<pieces;j++){
            AcBandPoly *current=work->temp,*inside=work->temp+1,*outside=work->temp+2;*current=a[j];
            for(int k=0;k<4 && current->n>=3;k++){
                const double *h=planes+3*k;
                if(!acb_clip(current,-h[0],-h[1],-h[2],outside) || !acb_clip(current,h[0],h[1],h[2],inside)){work->why=ACB_WHY_CLIP;return -1;}
                if(outside->n>=3 && acb_area(outside)>0){if(next==work->pieces_cap){work->why=ACB_WHY_PIECES;return -1;}b[next++]=*outside;}
                *current=*inside;
            }
        }
        pieces=next;AcBandPoly *swap=a;a=b;b=swap;
    }
    if(!pieces)return 0;
    double lo[2]={DBL_MAX,DBL_MAX},hi[2]={-DBL_MAX,-DBL_MAX};
    for(int i=0;i<vertices;i++)for(int d=0;d<2;d++){lo[d]=ac_min(lo[d],polygon[2*i+d]);hi[d]=ac_max(hi[d],polygon[2*i+d]);}
    int points=0;
    for(size_t i=0;i<count;i++)for(int end=0;end<2;end++){
        const double *p=segments+4*i+2*end;int exists=0;
        double dx=ac_max(0,ac_max(lo[0]-p[0],p[0]-hi[0])),dy=ac_max(0,ac_max(lo[1]-p[1],p[1]-hi[1]));
        if(dx*dx+dy*dy>radius2)continue;
        for(int j=0;j<points;j++)if(work->pt[2*j]==p[0] && work->pt[2*j+1]==p[1]){exists=1;break;}
        if(!exists){if((size_t)points==work->pt_cap){work->why=ACB_WHY_ENDPOINTS;return -1;}memcpy(work->pt+2*points++,p,2*sizeof(double));}
    }
    int incomplete=0;
    for(int i=0;i<pieces;i++){
        int found=acb_disk_complement(work,a+i,points,segments,count,radius2,roundoff,witness);
        if(found>0)return found;
        if(found<0){incomplete=1;if(work->candidates>work->cand_cap){work->why=ACB_WHY_CANDIDATES;return -1;}}
    }
    if(incomplete)work->why=ACB_WHY_ROUNDED;
    return incomplete?-1:0;
}

/* The fixed store: at most ACB_SEGMENTS segments. */
static int acb_contact(AcBandWork *work,const double *polygon,int vertices,
                       const double *segments,size_t count,double tolerance,double roundoff,double witness[2])
{
    if(!work || count>ACB_SEGMENTS)return -1;
    return acb_contact_store(work,work->point,ACB_POINTS,work->first,work->second,ACB_PIECES,ACB_CANDIDATES,
                             polygon,vertices,segments,count,tolerance,roundoff,witness);
}

/* (2026-10-29) The band test with grown budgets: when the pieces or witness-candidate budget stops it, again with eight
 * then sixty-four times the pieces and sixteen then 256 times the candidates (heap pieces, freed per try).  A budget
 * is a work limit, not a verdict.  store holds store_points >= 2*count endpoints. */
static int acb_contact_grown(AcBandWork *work,double *store,size_t store_points,const double *polygon,int vertices,
                             const double *segments,size_t count,double tolerance,double roundoff,double witness[2])
{
    if(!work)return -1;
    work->grew=0;
    int result=acb_contact_store(work,store,store_points,work->first,work->second,ACB_PIECES,ACB_CANDIDATES,
                                 polygon,vertices,segments,count,tolerance,roundoff,witness);
    for(int grow=1;grow<=2 && result<0 && (work->why==ACB_WHY_PIECES || work->why==ACB_WHY_CANDIDATES);grow++){
        int pieces=ACB_PIECES*(grow==1?8:64);size_t candidates=(size_t)ACB_CANDIDATES*(grow==1?16u:256u);
        AcBandPoly *pa=malloc((size_t)pieces*sizeof *pa),*pb=malloc((size_t)pieces*sizeof *pb);
        int stored=pa && pb;work->grew=grow;
        if(stored)result=acb_contact_store(work,store,store_points,pa,pb,pieces,candidates,polygon,vertices,segments,count,
                                           tolerance,roundoff,witness);
        free(pa);free(pb);
        if(!stored)break;
    }
    return result;
}

static int acb_selftest(void)
{
    Arena_T arena=Arena_new();AcBandWork *work=ARENA_ALLOC(arena,sizeof *work);int failures=0;
    {
        /* Captured PHerc0358 source/fill pair, unchanged complete material
         * boundaries. An endpoint-disk clearance of one ulp rounded the first
         * interior step to zero; the next candidate has a verified interior
         * clearance. Old early failure hid this positive material contact. */
        const double polygon[10]={
            .10865195065166694,-.033773336831545958,.67996972366608222,-.21136156668049194,
            4.6583042346029853,-.26474229306644381,3.5405132888372464,1.8613880550105932,
            .30712869663602138,.16146971939681998};
        const double segments[20]={
            5.4019013891065697,-1.679125262370917,7.2632894653634139,-5.2196385502359135,
            3.5405132888372464,1.8613880550105932,5.4019013891065697,-1.679125262370917,
            1.6791251843133068,5.4019013763418116,3.5405132888372464,1.8613880550105932,
            -.061760299202433089,-.20140913877526145,4.3551910976348154,-4.9348262640048688,
            -1.0898905258109153,4.3527319129427724,-.061760299202433089,-.20140913877526145};
        double witness[2],roundoff=2.1164592306497379e-10,radius=2+roundoff;
        int result=acb_contact(work,polygon,5,segments,5,4,roundoff,witness);
        int okay=result==1 && acb_uncovered(witness,segments,5,radius*radius);
        failures+=!okay;
        fprintf(stderr,"  rounded material boundary candidate retains later exact witness: %s\n",okay?"ok":"FAIL");
    }
    /* A material triangle of leg 8 has inscribed diameter 4.686. Cutting
     * its overlap along x=y must retain that contact; eroded-piece vertices
     * lie exactly on rectangle boundaries and need an interior witness. */
    {
        double half[6]={8,8,16,8,12,12},segments[12]={8,8,16,8,16,8,8,16,8,16,8,8},witness[2];
        if(acb_contact(work,half,3,segments,3,4,1e-10,witness)!=1 || !acb_uncovered(witness,segments,3,4))failures++;
    }
    /* Two squares overlap in strips of known physical width. Subdividing
     * either mesh changes none of these original boundary segments. */
    for(int pose=0;pose<2;pose++)for(int width=0;width<4;width++)for(int fine=0;fine<2;fine++){
        double depth=width==0?3.5:width==1?4:width==2?4.0001:6;
        double angle=pose?.37:0,cs=cos(angle),sn=sin(angle),segments[32],base[32]={
            0,0,20,0,20,0,20,20,20,20,0,20,0,20,0,0,
            20-depth,0,40-depth,0,40-depth,0,40-depth,20,40-depth,20,20-depth,20,20-depth,20,20-depth,0};
        for(int i=0;i<16;i++){segments[2*i]=cs*base[2*i]-sn*base[2*i+1];segments[2*i+1]=sn*base[2*i]+cs*base[2*i+1];}
        int hit=0,complete=1,cells=fine?20:1;
        for(int j=0;j<cells;j++)for(int i=0;i<cells;i++){
            double lo=20-depth+depth*i/cells,hi=20-depth+depth*(i+1)/cells,y0=20.*j/cells,y1=20.*(j+1)/cells;
            double box[8]={lo,y0,hi,y0,hi,y1,lo,y1},poly[8],witness[2];
            for(int k=0;k<4;k++){poly[2*k]=cs*box[2*k]-sn*box[2*k+1];poly[2*k+1]=sn*box[2*k]+cs*box[2*k+1];}
            int result=acb_contact(work,poly,4,segments,8,4,1e-10,witness);complete&=result>=0;hit|=result>0;
            if(result>0 && !acb_uncovered(witness,segments,8,(2+1e-10)*(2+1e-10)))failures++;
        }
        if(!complete || hit!=(width>=2)){failures++;fprintf(stderr,"  boundary band pose %d width %.7g fine %d: hit %d complete %d\n",pose,depth,fine,hit,complete);}
    }
    /* Vertices and centroid are covered, while internal Voronoi vertices
     * contain holes. Increasing the radius covers the entire square using
     * a union of disks; no individual disk covers it. */
    {
        double poly[8]={0,0,6,0,6,6,0,6},segments[36],witness[2];
        for(int j=0;j<3;j++)for(int i=0;i<3;i++){
            size_t k=(size_t)j*3+i;segments[4*k]=segments[4*k+2]=3*i;segments[4*k+1]=segments[4*k+3]=3*j;
        }
        if(acb_contact(work,poly,4,segments,9,4.1,1e-10,witness)!=1 ||
           !acb_uncovered(witness,segments,9,2.05*2.05) || witness[0]<=0 || witness[0]>=6 || witness[1]<=0 || witness[1]>=6)failures++;
        if(acb_contact(work,poly,4,segments,9,4.25,1e-10,NULL)!=0)failures++;
    }
    {
        double poly[8]={-3,-2,3,-2,3,2,-3,2},segments[16]={-3,-2,-3,-2,3,-2,3,-2,3,2,3,2,-3,2,-3,2},witness[2];
        if(acb_contact(work,poly,4,segments,4,4,1e-10,witness)!=1)failures++;
        double small[8]={-.8,-.8,.8,-.8,.8,.8,-.8,.8},disk[4]={0,0,0,0};
        if(acb_contact(work,small,4,disk,1,4,1e-10,NULL)!=0)failures++;
        if(acb_contact(work,small,4,NULL,0,4,1e-10,NULL)!=1 || acb_contact(work,small,4,disk,ACB_SEGMENTS+1,4,0,NULL)!=-1)failures++;
    }
    {
        /* (2026-10-29) more boundary segments than the fixed store holds: 700 far
         * ones and one covering a unit square, measured with a larger store, are a
         * clear result; without the covering one the square is a contact; the
         * fixed store still refuses the count. */
        enum { MANY=700 };
        double *many=ARENA_ALLOC(arena,4*(MANY+1)*sizeof *many),*store=ARENA_ALLOC(arena,4*(MANY+1)*sizeof *store);
        for(int i=0;i<MANY;i++){many[4*i]=many[4*i+2]=10+i;many[4*i+1]=10;many[4*i+3]=11;}
        many[4*MANY]=-1;many[4*MANY+1]=.5;many[4*MANY+2]=2;many[4*MANY+3]=.5;
        const double square[8]={0,0,1,0,1,1,0,1};
        int covered=acb_contact_store(work,store,2*(MANY+1),work->first,work->second,ACB_PIECES,ACB_CANDIDATES,square,4,many,MANY+1,4,1e-10,NULL);
        int open=acb_contact_store(work,store,2*(MANY+1),work->first,work->second,ACB_PIECES,ACB_CANDIDATES,square,4,many,MANY,4,1e-10,NULL);
        int fixed=acb_contact(work,square,4,many,MANY+1,4,1e-10,NULL);
        int okay=covered==0 && open==1 && fixed==-1;
        failures+=!okay;
        fprintf(stderr,"  a boundary gather past %d segments measured with a larger store: %s\n",(int)ACB_SEGMENTS,okay?"ok":"FAIL");
    }
    {
        /* (2026-10-29) thirteen horizontal and thirteen vertical boundary lines 4.5 apart (bands 4 wide) leave 0.5-wide
         * gaps that split a 54-square into 144 uncovered pieces: the fixed budget gives up on its pieces, the grown
         * one finds the contact inside a gap. */
        enum { LINES=13 };
        double grid[4*2*LINES],*store=ARENA_ALLOC(arena,4*2*LINES*sizeof *store),witness[2];
        for(int k=0;k<LINES;k++){
            double at=4.5*k,*h=grid+4*k,*v=grid+4*(LINES+k);
            h[0]=-10;h[1]=at;h[2]=64;h[3]=at;v[0]=at;v[1]=-10;v[2]=at;v[3]=64;
        }
        const double square[8]={0,0,54,0,54,54,0,54};
        int fixed=acb_contact(work,square,4,grid,2*LINES,4,1e-10,NULL),why=work->why;
        int grown=acb_contact_grown(work,store,4*LINES,square,4,grid,2*LINES,4,1e-10,witness);
        int okay=fixed==-1 && why==ACB_WHY_PIECES && grown==1 && acb_uncovered(witness,grid,2*LINES,4.0);
        failures+=!okay;
        fprintf(stderr,"  the band test's pieces budget grows before a pair is left unmeasured: %s\n",okay?"ok":"FAIL");
    }
    fprintf(stderr,"  original-boundary material band: %s (%d failures)\n",failures?"FAIL":"ok",failures);
    Arena_dispose(&arena);return failures;
}
