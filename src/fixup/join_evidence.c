/* Bounded local cubic search. No CT threshold can certify material identity:
 * the recorded measurements are evidence, followed by HARD topology vetoes. */
#include "join_evidence.h"
#include "../common/pipeline_constants.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { JE_SAMPLES = 25 };

static float je_raw(const uint8_t *raw, int H, int W, float y, float x)
{
    if (y < 0.0f || x < 0.0f || y >= (float)(H-1) || x >= (float)(W-1))
        return -1000.0f; /* missing context cannot be positive evidence */
    int iy = (int)y, ix = (int)x;
    float fy = y-(float)iy, fx = x-(float)ix;
    size_t k = (size_t)iy*(size_t)W+(size_t)ix;
    return (1.0f-fy)*((1.0f-fx)*raw[k]+fx*raw[k+1]) +
           fy*((1.0f-fx)*raw[k+(size_t)W]+fx*raw[k+(size_t)W+1]);
}

static void je_measure(const uint8_t *raw, int H, int W,
                        const JoinPaintCurve *curve, float intensity_floor,
                        JoinEvidence *out, float *worst_block)
{
    float contrast = 0.0f, intensity = 0.0f;
    int good = 0, blocks[5] = {0};
    /* Equal arclength, NOT equal Bezier t. Otherwise a long unsupported
     * shortcut can hide behind many clustered samples at a slow corner. */
    enum { ARC_STEPS = 64 };
    float arc[ARC_STEPS+1]; arc[0]=0.0f;
    float last_y=curve->p[0], last_x=curve->p[1];
    for (int k=1;k<=ARC_STEPS;k++) {
        float y,x;
        JoinPaint_curve_eval(curve,(float)k/(float)ARC_STEPS,&y,&x);
        arc[k]=arc[k-1]+hypotf(y-last_y,x-last_x);
        last_y=y; last_x=x;
    }
    int segment=1;
    for (int s = 0; s < JE_SAMPLES; s++) {
        float target=(0.1f+0.8f*(float)s/(float)(JE_SAMPLES-1))*arc[ARC_STEPS];
        while (segment<ARC_STEPS && arc[segment]<target) segment++;
        float length=arc[segment]-arc[segment-1];
        float f=length>1e-6f?(target-arc[segment-1])/length:0.0f;
        float t=((float)(segment-1)+f)/(float)ARC_STEPS, u=1.0f-t;
        float y, x;
        const float *p = curve->p;
        JoinPaint_curve_eval(curve, t, &y, &x);
        float dy = u*u*(p[2]-p[0])+2.0f*u*t*(p[4]-p[2])+t*t*(p[6]-p[4]);
        float dx = u*u*(p[3]-p[1])+2.0f*u*t*(p[5]-p[3])+t*t*(p[7]-p[5]);
        float len = sqrtf(dy*dy+dx*dx);
        if (len < 1e-6f) len = 1e-6f;
        float ny = -dx/len, nx = dy/len;
        float center = je_raw(raw,H,W,y,x);
        float left = je_raw(raw,H,W,y+4.0f*ny,x+4.0f*nx);
        float right = je_raw(raw,H,W,y-4.0f*ny,x-4.0f*nx);
        float c = center-0.5f*(left+right);
        if (center < 0.0f || left < 0.0f || right < 0.0f) c = -1000.0f;
        int supported = center >= intensity_floor && c >= 4.0f;
        good += supported; blocks[s/5] += supported;
        /* Winsorization prevents one bright inclusion from buying a join. */
        contrast += fmaxf(-64.0f, fminf(64.0f,c));
        intensity += center;
    }
    out->coverage = (float)good/(float)JE_SAMPLES;
    out->contrast = contrast/(float)JE_SAMPLES;
    out->intensity = intensity/(float)JE_SAMPLES;
    int low = 5;
    out->supporting_spans=0;
    for (int k = 0; k < 5; k++) {
        if (blocks[k] < low) low = blocks[k];
        if (blocks[k] >= 2) out->supporting_spans++;
    }
    *worst_block = (float)low/5.0f;
}

/* No backtracking along the chord: the derivative projection is quadratic,
 * so checking its endpoints and internal minimum covers ALL t, not samples. */
static int je_forward(const JoinPaintCurve *c)
{
    const float *p = c->p;
    float y = p[6]-p[0], x = p[7]-p[1];
    float d0 = (p[2]-p[0])*y+(p[3]-p[1])*x;
    float d1 = (p[4]-p[2])*y+(p[5]-p[3])*x;
    float d2 = (p[6]-p[4])*y+(p[7]-p[5])*x;
    if (d0 < 0.0f || d2 < 0.0f) return 0;
    float aa = d0-2.0f*d1+d2;
    if (aa > 0.0f) {
        float t = (d0-d1)/aa;
        if (t > 0.0f && t < 1.0f &&
            (1.0f-t)*(1.0f-t)*d0+2.0f*(1.0f-t)*t*d1+t*t*d2 < 0.0f) return 0;
    }
    return 1;
}

int JoinEvidence_fit(const uint8_t *raw, const int32_t *labels,
                      int D, int H, int W, int z,
                      const SliceTraceEndpoint *a, const SliceTraceEndpoint *b,
                      int radius, int allow_partial, JoinPaintCurve *curve, JoinEvidence *evidence)
{
    memset(evidence,0,sizeof(*evidence));
    if (!raw || !labels || z < 0 || z >= D) return 0;
    float dy = (float)(b->y-a->y), dx = (float)(b->x-a->x);
    float d = sqrtf(dy*dy+dx*dx);
    if (d < 1.0f || d > (float)JOINEVIDENCE_REACH) return 0;
    /* Permit bends; still disallow endpoints pointing away from the gap. */
    if ((a->tan_dy*dy+a->tan_dx*dx)/d < 0.5f ||
        -(b->tan_dy*dy+b->tan_dx*dx)/d < 0.5f) return 0;
    size_t ps = (size_t)H*(size_t)W;
    const uint8_t *plane = raw+(size_t)z*ps;
    float ref = 0.5f*(je_raw(plane,H,W,(float)a->y,(float)a->x)+
                     je_raw(plane,H,W,(float)b->y,(float)b->x));
    float floor_value = fmaxf(32.0f,0.55f*ref);
    static const float cs[9] = {1.0f,0.965925826f,0.965925826f,
        0.866025404f,0.866025404f,0.707106781f,0.707106781f,0.5f,0.5f};
    static const float sn[9] = {0.0f,-0.258819045f,0.258819045f,
        -0.5f,0.5f,-0.707106781f,0.707106781f,-0.866025404f,0.866025404f};
    static const int dz[4] = {-4,-2,2,4};
    float best = -1e30f;
    int found = 0;
    for (int ia = 0; ia < 9; ia++) for (int ib = 0; ib < 9; ib++)
        for (int ha = 1; ha <= 8; ha++) for (int hb = 1; hb <= 8; hb++) {
            JoinPaintCurve c;
            float *p = c.p;
            p[0] = (float)a->y; p[1] = (float)a->x;
            p[6] = (float)b->y; p[7] = (float)b->x;
            p[2] = p[0]+d*(float)ha/4.0f*(cs[ia]*a->tan_dy-sn[ia]*a->tan_dx);
            p[3] = p[1]+d*(float)ha/4.0f*(sn[ia]*a->tan_dy+cs[ia]*a->tan_dx);
            p[4] = p[6]+d*(float)hb/4.0f*(cs[ib]*b->tan_dy-sn[ib]*b->tan_dx);
            p[5] = p[7]+d*(float)hb/4.0f*(sn[ib]*b->tan_dy+cs[ib]*b->tan_dx);
            if (!je_forward(&c) || !JoinPaint_curve_arc_ok(&c,1.8f)) continue;
            JoinEvidence e = {0}; float block;
            je_measure(plane,H,W,&c,floor_value,&e,&block);
            int central_strong=e.coverage>=0.76f && e.contrast>=10.0f && block>=0.4f;
            if (!central_strong && (!allow_partial || e.coverage<0.52f ||
                e.contrast<12.0f || e.supporting_spans<3)) continue;
            e.requires_track=!central_strong;
            float score = e.contrast+40.0f*e.coverage-0.1875f*(float)(ha+hb);
            if (found && e.requires_track>evidence->requires_track) continue;
            if (found && e.requires_track==evidence->requires_track && score<=best) continue;
            int margin = radius+1;
            if (margin < FIXUP_MERGER_MARGIN) margin = FIXUP_MERGER_MARGIN;
            if (!JoinPaint_curve_merger_safe(labels+(size_t)z*ps,H,W,&c,margin) ||
                JoinPaint_curve_crosses_sheet(&c,labels,D,H,W,z,FIXUP_CROSS_CHECK_RANGE)) continue;
            *evidence = e; *curve = c; best = score; found = 1;
        }
    if (!found) return 0;
    /* ONE held-out validation, after central-plane selection has finished.
     * Never search for another curve after seeing a neighbor failure: that
     * would turn the validation slices into more fitting data. */
    int supported=0, below=0, above=0;
    int partial=0, partial_below=0, partial_above=0;
    float coverage=0.0f;
    for(int k=0;k<4;k++) {
        int zz=z+dz[k];
        if(zz<0 || zz>=D) continue;
        JoinEvidence other={0}; float block;
        je_measure(raw+(size_t)zz*ps,H,W,curve,floor_value,&other,&block);
        coverage+=other.coverage;
        if(other.coverage>=0.68f && other.contrast>=8.0f && block>=0.2f) {
            supported++; if(dz[k]<0) below++; else above++;
        }
        if(other.coverage>=0.44f && other.contrast>=5.0f && other.supporting_spans>=3) {
            partial++; if(dz[k]<0) partial_below++; else partial_above++;
        }
    }
    if(evidence->requires_track || supported<3 || !below || !above) {
        if(!allow_partial || evidence->coverage<0.52f || evidence->contrast<12.0f ||
           evidence->supporting_spans<3 || partial<3 || !partial_below || !partial_above) return 0;
        evidence->requires_track=1;
    }
    evidence->supporting_planes=1+(evidence->requires_track?partial:supported);
    evidence->neighbor_coverage=coverage/4.0f;
    return 1;
}

int JoinEvidence_selftest(void)
{
    enum { D=9,H=64,W=64 };
    uint8_t raw[D*H*W]; int32_t labels[D*H*W];
    memset(raw,20,sizeof(raw)); memset(labels,0,sizeof(labels));
    SliceTraceEndpoint a = {0}, b = {0};
    a.y=b.y=32; a.x=18; b.x=44; a.tan_dx=1.0f; b.tan_dx=-1.0f;
    JoinPaintCurve curve; JoinEvidence evidence;
    int fails = JoinEvidence_fit(NULL,labels,D,H,W,4,&a,&b,1,1,&curve,&evidence) != 0;
    fails += JoinEvidence_fit(raw,labels,D,H,W,4,&a,&b,1,1,&curve,&evidence) != 0;
    for (int z=0;z<D;z++) for (int x=18;x<=44;x++) {
        raw[(z*H+32)*W+x]=140;
        raw[(z*H+31)*W+x]=110; raw[(z*H+33)*W+x]=110;
    }
    fails += !JoinEvidence_fit(raw,labels,D,H,W,4,&a,&b,1,0,&curve,&evidence);
    /* An actual CT gap: aggregate support is meaningful but not continuous.
     * It cannot qualify for the untracked/strong route. */
    for(int z=0;z<D;z++) for(int y=31;y<=33;y++) for(int x=28;x<=34;x++)
        raw[(z*H+y)*W+x]=20;
    fails += JoinEvidence_fit(raw,labels,D,H,W,4,&a,&b,1,0,&curve,&evidence) != 0;
    fails += !JoinEvidence_fit(raw,labels,D,H,W,4,&a,&b,1,1,&curve,&evidence);
    fails += !evidence.requires_track;
    /* Bright evidence on ONE slice cannot validate itself. */
    for (int z=0;z<D;z++) if (z!=4) memset(raw+z*H*W,20,H*W);
    fails += JoinEvidence_fit(raw,labels,D,H,W,4,&a,&b,1,1,&curve,&evidence) != 0;
    /* One extremely bright speck cannot buy a whole join. */
    memset(raw,20,sizeof(raw));
    for (int z=0;z<D;z++) raw[(z*H+32)*W+31]=255;
    fails += JoinEvidence_fit(raw,labels,D,H,W,4,&a,&b,1,1,&curve,&evidence) != 0;
    fprintf(stderr,"JoinEvidence_selftest: %s\n",fails?"FAIL":"ok");
    return fails;
}
