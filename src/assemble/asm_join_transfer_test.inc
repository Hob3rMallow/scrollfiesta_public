/* A proxy cell is two affine triangles, not a bilinear quadrilateral.
 * The concave target below has two positive triangle determinants (0.2),
 * but its bilinear determinant is 1-0.8*(u+v), negative near (1,1).
 * Check both transfer callers on a refinement conforming to the diagonal.
 * Arbitrary fine faces crossing that diagonal still need their own audit. */
static double agj_transfer_test_det(const double *a, const double *b, const double *c)
{
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
}

static int agj_selftest_transfer(void)
{
    enum { K = 33 };
    Arena_T arena = Arena_new();
    double *mapped = ARENA_ALLOC(arena, 2*K*K*sizeof *mapped);
    double *legacy = ARENA_ALLOC(arena, 2*K*K*sizeof *legacy);
    int fails = 0; size_t inverted = 0, legacy_inverted = 0, checked = 0;
    float xyz[12] = {0,0,0, 0,0,1, 0,1,0, 0,1,1};
    int32_t vid[4] = {0,1,2,3}, faces[6] = {0,1,3, 0,3,2};
    double uv0[8] = {0,0, 1,0, 0,1, 1,1}, uvn[8] = {0,0, 1,0, 0,1, .2,.2};
    float disp[8] = {0,0, 0,0, 0,0, -.8f,-.8f};
    uint8_t state[4] = {1,1,1,1}, sh[4] = {2,2,2,2};
    AgjProxy px; memset(&px, 0, sizeof px);
    px.W = px.H = 2; px.c = 1; px.nv = 4; px.nf = 2;
    px.xyz = xyz; px.vid = vid; px.faces = faces; px.uv0 = uv0; px.uvn = uvn; px.disp = disp;
    for (int t = 0; t < 2; t++) {
        const int32_t *f = faces+3*t;
        if (!(agj_transfer_test_det(uvn+2*f[0], uvn+2*f[1], uvn+2*f[2]) > 0)) fails++;
    }
    for (int caller = 0; caller < 2; caller++) {
        for (int j = 0; j < K; j++) for (int i = 0; i < K; i++) {
            size_t v = (size_t)(j*K+i);
            double p[2] = {(double)i/(K-1), (double)j/(K-1)}, d[2];
            float x[3] = {0, (float)p[1], (float)p[0]};
            if (caller) agj_solid_disp(&px, state, xyz, disp, sh, 10, x, p, d);
            else agj_proxy_disp(&px, p, d);
            mapped[2*v] = p[0]+d[0]; mapped[2*v+1] = p[1]+d[1];
            /* An independent reference evaluates the solver's actual face. */
            int32_t f[3]; double lam[3], expected[2] = {0,0};
            if (agj_proxy_locate(&px, p, f, lam)) fails++;
            else {
                for (int q = 0; q < 3; q++) for (int a = 0; a < 2; a++)
                    expected[a] += lam[q]*uvn[2*(size_t)f[q]+(size_t)a];
                if (hypot(mapped[2*v]-expected[0], mapped[2*v+1]-expected[1]) > 3e-8) fails++;
            }
            legacy[2*v] = p[0]-.8*p[0]*p[1]; legacy[2*v+1] = p[1]-.8*p[0]*p[1];
        }
        for (int j = 0; j+1 < K; j++) for (int i = 0; i+1 < K; i++) {
            size_t a = (size_t)(j*K+i), b = a+1, c = a+K, d = c+1;
            inverted += !(agj_transfer_test_det(mapped+2*a, mapped+2*b, mapped+2*d) > 0);
            inverted += !(agj_transfer_test_det(mapped+2*a, mapped+2*d, mapped+2*c) > 0);
            legacy_inverted += !(agj_transfer_test_det(legacy+2*a, legacy+2*b, legacy+2*d) > 0);
            legacy_inverted += !(agj_transfer_test_det(legacy+2*a, legacy+2*d, legacy+2*c) > 0);
            checked += 2;
        }
    }
    if (inverted || !legacy_inverted) fails++;
    /* Every affine displacement must remain affine at arbitrary interior
     * points, with the original clamping behaviour outside the grid. */
    for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
        size_t v = (size_t)(2*j+i);
        disp[2*v] = (float)(2*i-3*j+4); disp[2*v+1] = (float)(-i+5*j-2);
    }
    for (int j = -2; j <= 12; j++) for (int i = -2; i <= 12; i++) {
        double p[2] = {.1*i, .1*j}, d[2], u = fmin(1,fmax(0,p[0])), v = fmin(1,fmax(0,p[1]));
        agj_proxy_disp(&px, p, d);
        if (hypot(d[0]-(2*u-3*v+4), d[1]-(-u+5*v-2)) > 1e-12) fails++;
    }
    /* An off-sheet corner must not affect the surface-carried displacement.
     * The surviving corner fallback remains available at an incomplete rim. */
    for (int v = 0; v < 4; v++) { disp[2*v] = 6; disp[2*v+1] = -2; }
    xyz[9] = 100; disp[6] = -100; disp[7] = 100;
    {
        double p[2] = {.7,.8}, d[2]; float x[3] = {0,.8f,.7f};
        agj_solid_disp(&px, state, xyz, disp, sh, 2, x, p, d);
        if (hypot(d[0]-6,d[1]+2) > 1e-12) fails++;
        sh[0] = sh[1] = sh[3] = 0;
        agj_solid_disp(&px, state, xyz, disp, sh, 2, x, p, d);
        if (hypot(d[0]-6,d[1]+2) > 1e-12) fails++;
        agj_proxy_disp(NULL, p, d);
        if (d[0] != 0 || d[1] != 0) fails++;
    }
    fprintf(stderr, "  triangle transfer: %zu refined faces, %zu inverted (legacy bilinear %zu); affine/clamp and own-sheet fallback: %d failure(s)\n",
            checked, inverted, legacy_inverted, fails);
    Arena_dispose(&arena); return fails;
}
