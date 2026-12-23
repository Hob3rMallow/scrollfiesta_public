__global__ void fit_tile(Shape s, Parameters p, const double *gauss, const int32_t *span,
                         const int32_t *offsets, const Observation *obs, const uint8_t *active, Result *result)
{
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=s.width*s.height) return;
    Result &out=result[id];
    if (!active[id]) { out.status=-2; return; }
    const int x=id%s.width, y=id/s.width, cell_x=x+s.offset_x, cell_y=y+s.offset_y;
    const double u=p.u0+x*p.spacing, v=p.v0+y*p.spacing, inv=1.0/p.reach;
    double A[36]={}, B[18]={}, sum=0.0, closest=1e300;
    int count=0, chart=-1;
    for (int dy=-s.radius;dy<=s.radius;dy++) {
        const int row=cell_y+dy, half=span[dy+s.radius];
        if (row<0 || row>=s.padded_h || half<0) continue;
        const int begin=max(0,cell_x-half), end=min(s.padded_w-1,cell_x+half);
        for (int t=offsets[row*s.padded_w+begin];t<offsets[row*s.padded_w+end+1];t++) {
            const Observation a=obs[t];
            const double du=double(a.u)-u, dv=double(a.v)-v, r2=du*du+dv*dv;
            if (r2>p.reach*p.reach) continue;
            if (r2<closest) { closest=r2; chart=a.chart; }
            int m=(int)(r2-0.5);
            const double g=(r2>=0.5 && m<s.weights && double(m)+0.5==r2)?gauss[m]:exp(-r2/p.sigma2);
            const double w=g*double(a.weight);
            if (w<1e-6) continue;
            const double a1=du*inv, a2=dv*inv;
            const double basis[6]={1.0,a1,a2,a1*a1,a1*a2,a2*a2};
            #pragma unroll
            for (int i=0;i<6;i++) {
                const double coeff=w*basis[i];
                #pragma unroll
                for (int j=0;j<=i;j++) A[6*i+j]+=coeff*basis[j];
                #pragma unroll
                for (int d=0;d<3;d++) B[6*d+i]+=coeff*double(a.point[d]);
            }
            sum+=w; ++count;
        }
    }
    out.chart=chart; out.distance=closest<1e300?(float)sqrt(closest):INFINITY;
    out.status=-1;
    if (count<s.min_obs) return;
    for (int i=3;i<6;i++) A[7*i]+=1e-3*A[7*i]+1e-9*sum;
    // The unused upper triangle is excluded. Use the same Cholesky pivot test and loop order as cs_chol6.
    for (int i=0;i<6;i++) for (int j=0;j<=i;j++) {
        double value=A[6*i+j];
        for (int k=0;k<j;k++) value-=A[6*i+k]*A[6*j+k];
        if (i==j) {
            if (!(value>1e-12)) return;
            A[7*i]=sqrt(value);
        } else A[6*i+j]=value/A[7*j];
    }
    for (int d=0;d<3;d++) {
        double *b=B+6*d;
        for (int i=0;i<6;i++) {
            double v0=b[i];
            for (int k=0;k<i;k++) v0-=A[6*i+k]*b[k];
            b[i]=v0/A[7*i];
        }
        for (int i=5;i>=0;i--) {
            double v0=b[i];
            for (int k=i+1;k<6;k++) v0-=A[6*k+i]*b[k];
            b[i]=v0/A[7*i];
        }
        out.point[d]=(float)b[0]; out.tu[d]=(float)(b[1]*inv); out.tv[d]=(float)(b[2]*inv);
    }
    out.status=0; out.support=(float)sum;
}
