/* Piecewise-affine face constraints coupled through shared source vertices.
 * The unknown is displacement from the captured UV, so exact outside pins
 * eliminate to zero and large canvas translations do not enter the RHS. */
typedef struct RmaFace {
    double gx[3], gy[3], base[4], dual[4], projected[4];
    double area, lower, upper, pressure;
    double fixed_edge_min, fixed_edge_max;
    double rotation[4], project_lower, project_upper;
    int core;
} RmaFace;

static void rma_singular(const double j[4], double *low, double *high)
{
    *high = .5 * (hypot(j[0] + j[3], j[2] - j[1]) +
                  hypot(j[0] - j[3], j[2] + j[1]));
    *low = *high > 0 ? fabs(j[0] * j[3] - j[1] * j[2]) / *high : 0;
}

static int rma_frame(const MeshBinData *mesh, const int32_t f[3],
                     int core, RmaFace *s)
{
    const float *xyz = mesh->verts;
    double a[3] = {0}, b[3] = {0}, cross[3] = {0};
    double aa = 0, ab = 0, length = 0, height = 0;
    memset(s, 0, sizeof *s);
    for (size_t d = 0; d < 3; d++) {
        a[d] = (double)xyz[3 * (size_t)f[1] + d] - xyz[3 * (size_t)f[0] + d];
        b[d] = (double)xyz[3 * (size_t)f[2] + d] - xyz[3 * (size_t)f[0] + d];
        aa += a[d] * a[d]; ab += a[d] * b[d];
    }
    cross[0] = a[1] * b[2] - a[2] * b[1];
    cross[1] = a[2] * b[0] - a[0] * b[2];
    cross[2] = a[0] * b[1] - a[1] * b[0];
    length = sqrt(aa);
    if (!(length > 0) || !isfinite(length)) return -1;
    height = hypot(hypot(cross[0], cross[1]), cross[2]) / length;
    if (!(height > 0) || !isfinite(height)) return -1;
    double along = ab / length;
    s->gx[1] = 1 / length; s->gx[0] = -s->gx[1];
    s->gy[1] = -along / (length * height); s->gy[2] = 1 / height;
    s->gy[0] = -s->gy[1] - s->gy[2];
    s->area = .5 * length * height; s->pressure = 1;
    s->fixed_edge_min = DBL_MAX;
    s->core = core;
    for (size_t d = 0; d < 2; d++) {
        double e = MeshBin_uv(mesh,2 * (size_t)f[1] + d) - MeshBin_uv(mesh,2 * (size_t)f[0] + d);
        double g = MeshBin_uv(mesh,2 * (size_t)f[2] + d) - MeshBin_uv(mesh,2 * (size_t)f[0] + d);
        s->base[2 * d] = e / length;
        s->base[2 * d + 1] = (g - along * e / length) / height;
    }
    double low = 0, high = 0;
    rma_singular(s->base, &low, &high);
    if (!isfinite(low) || !isfinite(high) || !isfinite(s->area)) return -1;
    s->lower = core ? QS_ATTACH_METRIC_MIN : fmin(QS_ATTACH_METRIC_MIN, low);
    s->upper = core ? QS_ATTACH_METRIC_MAX : fmax(QS_ATTACH_METRIC_MAX, high);
    return 0;
}

static void rma_jacobian(const RmaFace *s, const int32_t f[3], const double *uv,
                         double j[4])
{
    for (size_t d = 0; d < 2; d++) {
        double a = uv[2 * (size_t)f[1] + d] - uv[2 * (size_t)f[0] + d];
        double b = uv[2 * (size_t)f[2] + d] - uv[2 * (size_t)f[0] + d];
        j[2 * d] = s->gx[1] * a + s->gx[2] * b;
        j[2 * d + 1] = s->gy[1] * a + s->gy[2] * b;
    }
}

/* Closest positive signed-SVD projection onto the closed physical interval.
 * Zero source lower bounds still require numerical positive orientation.
 * Unlike a fixed polar cone, a physical rigid rotation remains feasible. */
static int rma_project(const double j[4], double lower, double upper, double z[4])
{
    for (size_t k = 0; k < 4; k++) if (!isfinite(j[k])) return -1;
    double angle = .5 * atan2(2 * (j[0] * j[1] + j[2] * j[3]),
                               j[0] * j[0] + j[2] * j[2] - j[1] * j[1] - j[3] * j[3]);
    double vx = cos(angle), vy = sin(angle);
    double ux = j[0] * vx + j[1] * vy, uy = j[2] * vx + j[3] * vy;
    double hi = hypot(ux, uy), lo = 0;
    if (hi > 0) {
        ux /= hi; uy /= hi;
        lo = -uy * (-j[0] * vy + j[1] * vx) + ux * (-j[2] * vy + j[3] * vx);
    } else { ux = 1; uy = 0; vx = 1; vy = 0; }
    lower = fmax(lower, sqrt(128 * DBL_EPSILON) * upper);
    hi = fmax(lower, fmin(upper, hi)); lo = fmax(lower, fmin(upper, lo));
    z[0] = hi * ux * vx + lo * uy * vy; z[1] = hi * ux * vy - lo * uy * vx;
    z[2] = hi * uy * vx - lo * ux * vy; z[3] = hi * uy * vy + lo * ux * vx;
    for (size_t k = 0; k < 4; k++) if (!isfinite(z[k])) return -1;
    return 0;
}

static size_t rma_matrix(const MeshBinData *m, const RmaFace *face, const int32_t *map,
                         int *row, int *col, double *value)
{
    size_t at = 0;
    for (size_t f = 0; f < m->nf; f++) {
        const RmaFace *s = face + f;
        double w = s->area * (1 + QS_ATTACH_PENALTY * s->pressure);
        for (size_t a = 0; a < 3; a++) for (size_t b = 0; b <= a; b++) {
            int32_t i = map[(size_t)m->faces[3 * f + a]], j = map[(size_t)m->faces[3 * f + b]];
            if (i < 0 || j < 0) continue;
            row[at] = i > j ? i : j; col[at] = i > j ? j : i;
            value[at++] = w * (s->gx[a] * s->gx[b] + s->gy[a] * s->gy[b]);
        }
    }
    return at;
}

/* Weyl's bound: each singular value changes by at most ||encoding error||_2,
 * bounded here by its Frobenius norm. Each free UV coordinate can round by
 * half its larger adjacent float spacing; exact pins contribute no error.
 * This is an optimization reserve, never a relaxation of the final bounds. */
static double rma_rounding_reserve(const RmaFace *s, const int32_t ids[3],
                                    const double *uv, const int32_t *map)
{
    double bound[4] = {0};
    for (size_t k = 0; k < 3; k++) {
        size_t v = (size_t)ids[k];
        if (map[v] < 0) continue;
        for (size_t d = 0; d < 2; d++) {
            float value = (float)uv[2 * v + d];
            double up = (double)nextafterf(value, INFINITY) - value;
            double down = (double)value - nextafterf(value, -INFINITY);
            double error = .5 * fmax(up, down);
            bound[2 * d] += fabs(s->gx[k]) * error;
            bound[2 * d + 1] += fabs(s->gy[k]) * error;
        }
    }
    return hypot(hypot(bound[0], bound[1]), hypot(bound[2], bound[3]));
}

static void rma_projection_bounds(const RmaFace *s, double reserve, double *lower, double *upper)
{
    double lo = reserve, hi = reserve;
    if (s->fixed_edge_min < DBL_MAX) {
        /* An immutable edge fixes one directional stretch. A reserve larger
         * than its available slack would demand an impossible singular band.
         * Smoothly limit the optional reserve; original hard bounds and the
         * final stored-float audit remain unchanged. This limited reserve is
         * no longer a sufficient encoding certificate on its own. */
        double low_slack = fmax(0, s->fixed_edge_min - s->lower);
        double high_slack = fmax(0, s->upper - s->fixed_edge_max);
        lo = low_slack > 0 ? reserve / (1 + reserve / low_slack) : 0;
        hi = high_slack > 0 ? reserve / (1 + reserve / high_slack) : 0;
    }
    if (!s->core) {
        /* Context is allowed to retain its captured distortion. Tightening
         * every active context bound would instead demand improvement even
         * far from the repair, and can exclude an otherwise feasible patch.
         * Keep the positive captured map inside this optional search margin;
         * the final stored-float bounds remain the original hard bounds. */
        double original_low = 0, original_high = 0;
        rma_singular(s->base, &original_low, &original_high);
        double low_slack = fmax(0, original_low - s->lower);
        double high_slack = fmax(0, s->upper - original_high);
        lo = low_slack > 0 ? lo / (1 + lo / low_slack) : 0;
        hi = high_slack > 0 ? hi / (1 + hi / high_slack) : 0;
    }
    *lower = s->lower + lo; *upper = s->upper - hi;
}

static void rma_measure(const MeshBinData *m, const RmaFace *face, const double *uv,
                        RibbonAttachReport *report, uint8_t *failures)
{
    report->metric_failures = report->nonpositive_faces = 0;
    report->maximum_violation = 0;
    for (size_t f = 0; f < m->nf; f++) {
        double j[4] = {0}, low = 0, high = 0;
        rma_jacobian(face + f, m->faces + 3 * f, uv, j);
        rma_singular(j, &low, &high);
        double excess = fmax(face[f].lower - low, high - face[f].upper);
        if (!isfinite(low) || !isfinite(high)) excess = DBL_MAX;
        report->maximum_violation = fmax(report->maximum_violation, excess);
        report->metric_failures += (size_t)(excess > ASM_METRIC_ROUNDOFF);
        report->nonpositive_faces += (size_t)!UvGuard_positive(uv, m->faces + 3 * f);
        if (failures) failures[f] = (uint8_t)(
            (excess > ASM_METRIC_ROUNDOFF ? RIBBON_ATTACH_METRIC : 0) |
            (!UvGuard_positive(uv, m->faces + 3*f) ? RIBBON_ATTACH_ORIENTATION : 0) |
            (face[f].fixed_edge_min < DBL_MAX &&
             (face[f].fixed_edge_min < face[f].lower-ASM_METRIC_ROUNDOFF ||
              face[f].fixed_edge_max > face[f].upper+ASM_METRIC_ROUNDOFF) ? RIBBON_ATTACH_FIXED_EDGE : 0));
    }
}

static double rma_encoding_cost(const MeshBinData *m, const RmaFace *face, const double *uv,
                                 const size_t *incident, size_t count)
{
    double cost = 0;
    for (size_t k = 0; k < count; k++) {
        size_t f = incident[k]; double j[4] = {0}, low = 0, high = 0;
        const int32_t *ids = m->faces + 3 * f;
        if (!UvGuard_positive(uv, ids)) return DBL_MAX;
        rma_jacobian(face + f, ids, uv, j); rma_singular(j, &low, &high);
        double excess = fmax(0, fmax(face[f].lower - low, high - face[f].upper) - ASM_METRIC_ROUNDOFF);
        cost += face[f].area * excess * excess;
    }
    return isfinite(cost) ? cost : DBL_MAX;
}

/* Choose between the two enclosing floats of each solved coordinate. Nearest
 * rounding can break an active context bound even when the precise map is
 * feasible. This finite encoding search never moves exact pins, never leaves
 * that enclosing pair by default, and accepts only a strict decrease of the
 * all-face squared violation. Optional lattice descent also visits adjacent
 * representable floats around the best vertex value. It has the same strict
 * descent and deadline, without assuming a feasible encoding lies inside the
 * two enclosing choices. Local minima remain failures, never admissions. */
static size_t rma_encode(Arena_T arena, const MeshBinData *m, const RmaFace *face,
                          const int32_t *map, const double *precise, double *encoded,
                          int lattice, double deadline, size_t *sweeps)
{
    *sweeps = 0;
    if (ves_clock_sec() >= deadline) return 0;
    Arena_Mark mark = Arena_save(arena);
    size_t *first = ARENA_CALLOC(arena, m->nv + 1, sizeof *first);
    size_t *fill = ARENA_CALLOC(arena, m->nv, sizeof *fill);
    size_t *incident = ARENA_ALLOC(arena, 3 * m->nf * sizeof *incident);
    double *bracket = ARENA_ALLOC(arena, 4 * m->nv * sizeof *bracket);
    for (size_t f = 0; f < m->nf; f++) for (size_t k = 0; k < 3; k++)
        first[(size_t)m->faces[3*f+k]+1]++;
    for (size_t v = 0; v < m->nv; v++) first[v+1] += first[v];
    for (size_t f = 0; f < m->nf; f++) for (size_t k = 0; k < 3; k++) {
        size_t v = (size_t)m->faces[3*f+k]; incident[first[v]+fill[v]++] = f;
    }
    for (size_t i = 0; i < 2 * m->nv; i++) {
        float nearest = (float)precise[i];
        bracket[2*i] = (double)nearest > precise[i] ? nextafterf(nearest,-INFINITY) : nearest;
        bracket[2*i+1] = (double)nearest < precise[i] ? nextafterf(nearest,INFINITY) : nearest;
    }
    size_t updates = 0;
    for (;;) {
        size_t changed = 0; (*sweeps)++;
        for (size_t v = 0; v < m->nv && ves_clock_sec() < deadline; v++) {
            if (map[v] < 0) continue;
            const size_t *star = incident + first[v]; size_t count = first[v+1]-first[v];
            double cost = rma_encoding_cost(m,face,encoded,star,count);
            if (!(cost > 0) || cost == DBL_MAX) continue;
            double old_u = encoded[2*v], old_v = encoded[2*v+1];
            double best_u = old_u, best_v = old_v, best = cost;
            for (size_t a = 0; a < 2; a++) for (size_t b = 0; b < 2; b++) {
                double u = bracket[4*v+a], w = bracket[4*v+2+b];
                if (!isfinite(u) || !isfinite(w)) continue;
                encoded[2*v] = u; encoded[2*v+1] = w;
                double candidate = rma_encoding_cost(m,face,encoded,star,count);
                if (candidate < best) { best = candidate; best_u = u; best_v = w; }
            }
            if (lattice) {
                double us[3] = {nextafterf((float)best_u,-INFINITY),best_u,nextafterf((float)best_u,INFINITY)};
                double vs[3] = {nextafterf((float)best_v,-INFINITY),best_v,nextafterf((float)best_v,INFINITY)};
                for (size_t a = 0; a < 3; a++) for (size_t b = 0; b < 3; b++) {
                    if (!isfinite(us[a]) || !isfinite(vs[b])) continue;
                    encoded[2*v] = us[a]; encoded[2*v+1] = vs[b];
                    double candidate = rma_encoding_cost(m,face,encoded,star,count);
                    if (candidate < best) { best = candidate; best_u = us[a]; best_v = vs[b]; }
                }
            }
            encoded[2*v] = best_u; encoded[2*v+1] = best_v;
            if (best < cost) { changed++; updates++; }
        }
        if (!changed || ves_clock_sec() >= deadline) break;
    }
    Arena_restore(arena,mark); return updates;
}

static int rma_attach(Arena_T arena, const MeshBinData *m, const RibbonAttachOpts *o,
                       float *uv, double *uv64, RibbonAttachReport *report)
{
    RibbonAttachReport local = {0};
    if (!report) report = &local;
    memset(report, 0, sizeof *report);
    if (!arena || !m || !o || (!uv && !uv64) || !m->verts || !m->faces ||
        (!m->uv && !m->uv64) || (m->uv && m->uv64) || (o->initial_uv && o->initial_uv64) ||
        (!uv64 && (m->uv64 || o->initial_uv64)) ||
        m->nv < 3 || m->nv > INT_MAX || !m->nf || m->nf > INT_MAX / 6 ||
        m->nf > SIZE_MAX / sizeof(RmaFace) || m->nv > SIZE_MAX / (4 * sizeof(double)) ||
        o->iterations < 1 || !(o->seconds > 0) || !isfinite(o->seconds)) return -1;
    for (size_t i = 0; i < 3 * m->nv; i++) if (!isfinite(m->verts[i])) return -1;
    for (size_t i = 0; i < 2 * m->nv; i++)
        if (!isfinite(MeshBin_uv(m,i)) || (o->initial_uv && !isfinite(o->initial_uv[i])) ||
            (o->initial_uv64 && !isfinite(o->initial_uv64[i]))) return -1;
    for (size_t i = 0; i < 3 * m->nf; i++)
        if (m->faces[i] < 0 || (size_t)m->faces[i] >= m->nv) return -1;
    double started = ves_clock_sec(), next_log = started;
    Arena_Mark mark = Arena_save(arena);
    SparseFactor_T factor = NULL;
    int rc = -1;
    RmaFace *face = ARENA_ALLOC(arena, m->nf * sizeof *face);
    UnionFind uf = UF_new(arena, (int32_t)m->nv);
    uint8_t *used = ARENA_CALLOC(arena, m->nv, sizeof *used);
    uint8_t *fixed = ARENA_CALLOC(arena, m->nv, sizeof *fixed);
    uint8_t *anchored = ARENA_CALLOC(arena, m->nv, sizeof *anchored);
    for (size_t f = 0; f < m->nf; f++) {
        const int32_t *ids = m->faces + 3 * f;
        if (rma_frame(m, ids, !o->core_faces || o->core_faces[f], face + f))
            report->degenerate_faces++;
        for (size_t k = 0; k < 3; k++) used[(size_t)ids[k]] = 1;
        uf_union(&uf, ids[0], ids[1]); uf_union(&uf, ids[0], ids[2]);
    }
    if (report->degenerate_faces) goto done;
    for (size_t v = 0; v < m->nv; v++) if (o->fixed_vertices && o->fixed_vertices[v]) {
        fixed[v] = 1; anchored[(size_t)uf_find(&uf, (int32_t)v)] = 1;
        report->fixed_vertices++;
    }
    /* One translation gauge in an otherwise free component. Orphans retain
     * their exact source UV and enter neither the matrix nor face constraints. */
    for (size_t v = 0; v < m->nv; v++) if (used[v]) {
        size_t root = (size_t)uf_find(&uf, (int32_t)v);
        if (!anchored[root]) { fixed[v] = anchored[root] = 1; report->gauge_pins++; }
    }
    int32_t *map = ARENA_ALLOC(arena, m->nv * sizeof *map);
    size_t n = 0;
    for (size_t v = 0; v < m->nv; v++) map[v] = used[v] && !fixed[v] ? (int32_t)n++ : -1;
    report->free_vertices = n;
    double *current = ARENA_ALLOC(arena, 2 * m->nv * sizeof *current);
    double *encoded = ARENA_ALLOC(arena, 2 * m->nv * sizeof *encoded);
    for (size_t v = 0; v < m->nv; v++) for (size_t d = 0; d < 2; d++)
        current[2 * v + d] = map[v] < 0 ? MeshBin_uv(m,2*v+d) :
            o->initial_uv64 ? o->initial_uv64[2*v+d] : o->initial_uv ? o->initial_uv[2*v+d] : MeshBin_uv(m,2*v+d);
    for (size_t i = 0; i < 2 * m->nv; i++) encoded[i] = uv64 ? current[i] : (double)(float)current[i];
    if (o->diagnostic_uv) for (size_t i = 0; i < 2 * m->nv; i++) o->diagnostic_uv[i] = (float)encoded[i];
    if (o->diagnostic_uv64) memcpy(o->diagnostic_uv64,encoded,2*m->nv*sizeof *encoded);
    for (size_t f = 0; f < m->nf; f++) for (size_t k = 0; k < 3; k++) {
        size_t a = (size_t)m->faces[3 * f + k], b = (size_t)m->faces[3 * f + (k + 1) % 3];
        if (!fixed[a] || !fixed[b]) continue;
        double d2 = 0;
        for (size_t d = 0; d < 3; d++) { double delta = (double)m->verts[3 * a + d] - m->verts[3 * b + d]; d2 += delta * delta; }
        double ratio = hypot(MeshBin_uv(m,2 * a) - MeshBin_uv(m,2 * b),
                             MeshBin_uv(m,2 * a + 1) - MeshBin_uv(m,2 * b + 1)) / sqrt(d2);
        face[f].fixed_edge_min = fmin(face[f].fixed_edge_min, ratio);
        face[f].fixed_edge_max = fmax(face[f].fixed_edge_max, ratio);
        if (ratio < face[f].lower - ASM_METRIC_ROUNDOFF || ratio > face[f].upper + ASM_METRIC_ROUNDOFF)
            report->infeasible_fixed_face_edges++;
    }
    rma_measure(m, face, encoded, report, o->failure_faces);
    report->double_metric_failures = report->metric_failures;
    report->double_nonpositive_faces = report->nonpositive_faces;
    report->double_maximum_violation = report->maximum_violation;
    if (report->infeasible_fixed_face_edges) { rc = 2; goto done; }
    if (!report->metric_failures && !report->nonpositive_faces) goto certify;
    if (!n) { rc = 1; goto done; }
    if (o->fixed_polar) {
        /* Freeze a convex search model. Positive context uses its captured
         * polar frame, so the original context remains in the closed cone
         * before an optional encoding reserve. Core/invalid faces prefer the
         * coherent world-derived frame when that local projection exists.
         * Failure of this subset is never evidence of physical infeasibility. */
        double *world_uv = ARENA_ALLOC(arena, 2 * m->nv * sizeof *world_uv);
        RibbonMetricSeedReport seed_report = {0};
        int projected;
        if(uv64)projected = RibbonMetric_project_seed_uv64(arena, m, world_uv, &seed_report) == 0;
        else {
            float *legacy = ARENA_ALLOC(arena, 2 * m->nv * sizeof *legacy);
            projected = RibbonMetric_project_seed(arena, m, legacy, &seed_report) == 0;
            if(projected)for(size_t i=0;i<2*m->nv;i++)world_uv[i]=legacy[i];
        }
        double *reference = ARENA_ALLOC(arena, 2 * m->nv * sizeof *reference);
        double *magnitude = ARENA_CALLOC(arena, 2 * m->nv, sizeof *magnitude);
        double *rounding = ARENA_ALLOC(arena, 2 * m->nv * sizeof *rounding);
        for (size_t v = 0; v < m->nv; v++) for (size_t d = 0; d < 2; d++) {
            size_t root = (size_t)uf_find(&uf, (int32_t)v);
            reference[2 * v + d] = projected ? world_uv[2 * v + d] : MeshBin_uv(m,2 * v + d);
            double maximum = fmax(fabs(reference[2 * v + d]), fabs(MeshBin_uv(m,2 * v + d)));
            magnitude[2 * root + d] = fmax(magnitude[2 * root + d], maximum);
        }
        for (size_t v = 0; v < m->nv; v++) for (size_t d = 0; d < 2; d++)
            rounding[2 * v + d] = magnitude[2 * (size_t)uf_find(&uf, (int32_t)v) + d];
        for (size_t f = 0; f < m->nf; f++) {
            RmaFace *s = face + f; double j[4] = {0};
            memcpy(j, s->base, sizeof j);
            if (projected && (s->core || s->base[0] * s->base[3] - s->base[1] * s->base[2] <= 0)) {
                rma_jacobian(s, m->faces + 3 * f, reference, j); report->geometry_frame_faces++;
            }
            if (rma_project(j, 1, 1, s->rotation)) goto done;
            double reserve = uv64 ? 0 : rma_rounding_reserve(s, m->faces + 3 * f, rounding, map);
            report->maximum_rounding_reserve = fmax(report->maximum_rounding_reserve, reserve);
            rma_projection_bounds(s, reserve, &s->project_lower, &s->project_upper);
            s->project_lower = fmax(s->project_lower, sqrt(128 * DBL_EPSILON) * s->upper);
            if (!isfinite(reserve) || s->project_lower >= s->project_upper) { rc = 1; goto done; }
        }
    }
    int *row = ARENA_ALLOC(arena, 6 * m->nf * sizeof *row);
    int *col = ARENA_ALLOC(arena, 6 * m->nf * sizeof *col);
    double *value = ARENA_ALLOC(arena, 6 * m->nf * sizeof *value);
    double *rhs = ARENA_ALLOC(arena, 2 * n * sizeof *rhs);
    double *delta = ARENA_ALLOC(arena, 2 * n * sizeof *delta);
    double *residual = ARENA_ALLOC(arena, 2 * n * sizeof *residual);
    size_t nt = rma_matrix(m, face, map, row, col, value);
    if (Sparse_factor_spd((int)n, (int)nt, row, col, value, &factor)) goto done;
    rc = 1;
    for (int iteration = 0; iteration < o->iterations && ves_clock_sec() - started < o->seconds; iteration++) {
        memset(rhs, 0, 2 * n * sizeof *rhs);
        for (size_t f = 0; f < m->nf; f++) {
            RmaFace *s = face + f; double j[4] = {0}, target[4] = {0};
            rma_jacobian(s, m->faces + 3 * f, current, j);
            /* ARAP preference in the core; retain the original gradient in
             * context. Hard physical intervals apply to both independently. */
            if (s->core) {
                if (o->fixed_polar) memcpy(target, s->rotation, sizeof target);
                else if (rma_project(j, 1, 1, target)) { rc = -1; goto done; }
            } else memcpy(target, s->base, sizeof target);
            for (size_t k = 0; k < 4; k++) j[k] += s->dual[k];
            if (o->fixed_polar) {
                if (MetricCone_project(j, s->rotation, s->project_lower, s->project_upper, 0, s->projected)) { rc = -1; goto done; }
            } else {
                double reserve = uv64 ? 0 : rma_rounding_reserve(s, m->faces + 3 * f, current, map);
                report->maximum_rounding_reserve = fmax(report->maximum_rounding_reserve, reserve);
                double project_lower = 0, project_upper = 0;
                rma_projection_bounds(s, reserve, &project_lower, &project_upper);
                if (!isfinite(reserve) || project_lower >= project_upper) { rc = 1; goto done; }
                if (rma_project(j, project_lower, project_upper, s->projected)) { rc = -1; goto done; }
            }
            double w = QS_ATTACH_PENALTY * s->pressure * s->area;
            for (size_t k = 0; k < 3; k++) {
                int32_t q = map[(size_t)m->faces[3 * f + k]];
                if (q < 0) continue;
                for (size_t d = 0; d < 2; d++)
                    rhs[d * n + (size_t)q] +=
                        s->area * (s->gx[k] * (target[2 * d] - s->base[2 * d]) +
                                   s->gy[k] * (target[2 * d + 1] - s->base[2 * d + 1])) +
                        w * (s->gx[k] * (s->projected[2 * d] - s->dual[2 * d] - s->base[2 * d]) +
                             s->gy[k] * (s->projected[2 * d + 1] - s->dual[2 * d + 1] - s->base[2 * d + 1]));
            }
        }
        if (Sparse_factor_solve_multi(factor, rhs, delta, 2)) { rc = -1; goto done; }
        memcpy(residual, rhs, 2 * n * sizeof *rhs);
        for (size_t k = 0; k < nt; k++) for (size_t d = 0; d < 2; d++) {
            size_t a = d * n + (size_t)row[k], b = d * n + (size_t)col[k];
            residual[a] -= value[k] * delta[b];
            if (a != b) residual[b] -= value[k] * delta[a];
        }
        double r2 = 0, b2 = 0;
        for (size_t i = 0; i < 2 * n; i++) { r2 += residual[i] * residual[i]; b2 += rhs[i] * rhs[i]; }
        double relative = sqrt(r2 / fmax(DBL_MIN, b2));
        report->linear_relative_residual_max = fmax(report->linear_relative_residual_max, relative);
        if (!isfinite(relative) || relative > QS_ATTACH_LINEAR_RESIDUAL) { rc = -1; goto done; }
        for (size_t v = 0; v < m->nv; v++) for (size_t d = 0; d < 2; d++) {
            current[2 * v + d] = map[v] >= 0 ?
                MeshBin_uv(m,2 * v + d) + delta[d * n + (size_t)map[v]] : MeshBin_uv(m,2 * v + d);
            encoded[2 * v + d] = uv64 ? current[2 * v + d] : (double)(float)current[2 * v + d];
            if (!isfinite(encoded[2 * v + d])) { rc = -1; goto done; }
        }
        if (o->diagnostic_uv) for (size_t i = 0; i < 2 * m->nv; i++) o->diagnostic_uv[i] = (float)encoded[i];
        if (o->diagnostic_uv64) memcpy(o->diagnostic_uv64,encoded,2*m->nv*sizeof *encoded);
        rma_measure(m, face, encoded, report, o->failure_faces);
        RibbonAttachReport precise = {0};
        rma_measure(m, face, current, &precise, NULL);
        report->double_metric_failures = precise.metric_failures;
        report->double_nonpositive_faces = precise.nonpositive_faces;
        report->double_maximum_violation = precise.maximum_violation;
        double sum = 0, mass = 0;
        size_t pressured = 0;
        for (size_t f = 0; f < m->nf; f++) {
            RmaFace *s = face + f; double j[4] = {0}, low = 0, high = 0;
            rma_jacobian(s, m->faces + 3 * f, current, j);
            for (size_t k = 0; k < 4; k++) {
                double error = j[k] - s->projected[k];
                s->dual[k] += error; sum += s->area * error * error;
            }
            mass += s->area;
            rma_jacobian(s, m->faces + 3 * f, encoded, j); rma_singular(j, &low, &high);
            int bad = low < s->lower - ASM_METRIC_ROUNDOFF || high > s->upper + ASM_METRIC_ROUNDOFF ||
                !UvGuard_positive(encoded, m->faces + 3 * f);
            if (bad && (iteration + 1) % QS_ATTACH_REWEIGHT_STEPS == 0 && s->pressure < QS_ATTACH_PRESSURE_MAX) {
                double next = fmin(QS_ATTACH_PRESSURE_MAX, s->pressure * QS_ATTACH_PRESSURE_GAIN);
                for (size_t k = 0; k < 4; k++) s->dual[k] *= s->pressure / next;
                s->pressure = next; pressured++;
            }
        }
        report->iterations = iteration + 1; report->primal_rms = sqrt(sum / mass);
        if (!uv64 && report->metric_failures && !report->nonpositive_faces &&
            report->maximum_violation <= report->maximum_rounding_reserve &&
            ((iteration + 1) % QS_ATTACH_REWEIGHT_STEPS == 0 || iteration + 1 == o->iterations)) {
            size_t sweeps = 0;
            size_t updates = rma_encode(arena,m,face,map,current,encoded,o->lattice_encoding,started+o->seconds,&sweeps);
            report->encoding_vertex_updates += updates; report->encoding_sweeps += sweeps;
            for (size_t v = 0; v < m->nv; v++)
                report->encoding_max_displacement = fmax(report->encoding_max_displacement,
                    hypot(encoded[2*v]-current[2*v],encoded[2*v+1]-current[2*v+1]));
            if (updates) {
                rma_measure(m,face,encoded,report,o->failure_faces);
                if (o->diagnostic_uv) for (size_t i = 0; i < 2 * m->nv; i++) o->diagnostic_uv[i] = (float)encoded[i];
                if (o->diagnostic_uv64) memcpy(o->diagnostic_uv64,encoded,2*m->nv*sizeof *encoded);
            }
        }
        if (ves_clock_sec() >= next_log || (!report->metric_failures && !report->nonpositive_faces)) {
            fprintf(stderr, "[ribbon attach] %d: %zu metric, %zu orientation, excess %.9g, primal %.9g; %.3fs\n",
                report->iterations, report->metric_failures, report->nonpositive_faces,
                report->maximum_violation, report->primal_rms, ves_clock_sec() - started);
            fflush(stderr); next_log = ves_clock_sec() + QS_ATTACH_LOG_SECONDS;
        }
        if (!report->metric_failures && !report->nonpositive_faces) goto certify;
        if (pressured && iteration + 1 < o->iterations && ves_clock_sec() - started < o->seconds) {
            Sparse_factor_free(&factor);
            nt = rma_matrix(m, face, map, row, col, value);
            if (Sparse_factor_spd((int)n, (int)nt, row, col, value, &factor)) { rc = -1; goto done; }
        }
    }
    goto done;
certify: {
        SlimRefineOpts check; SlimRefineStats stats = {0};
        SlimRefine_defaults(&check); check.iterations = 0; check.strip_pack = 0;
        check.guard_boundary = 1; check.verbose = 0;
        size_t active = 0;
        int32_t *compact = ARENA_ALLOC(arena, m->nv * sizeof *compact);
        for (size_t v = 0; v < m->nv; v++) compact[v] = used[v] ? (int32_t)active++ : -1;
        float *positions = ARENA_ALLOC(arena, 3 * active * sizeof *positions);
        double *coords = ARENA_ALLOC(arena, 2 * active * sizeof *coords);
        double *copy = ARENA_ALLOC(arena, 2 * active * sizeof *copy);
        int32_t *faces = ARENA_ALLOC(arena, 3 * m->nf * sizeof *faces);
        uint8_t *pins = ARENA_ALLOC(arena, active * sizeof *pins);
        for (size_t v = 0; v < m->nv; v++) if (compact[v] >= 0) {
            size_t q = (size_t)compact[v]; pins[q] = fixed[v];
            memcpy(positions + 3 * q, m->verts + 3 * v, 3 * sizeof *positions);
            memcpy(coords + 2 * q, encoded + 2 * v, 2 * sizeof *coords);
        }
        for (size_t i = 0; i < 3 * m->nf; i++) faces[i] = compact[(size_t)m->faces[i]];
        check.fixed_vertices = pins;
        int valid = SlimRefine_run_double(arena, positions, active, faces, m->nf, coords, &check, copy, &stats);
        report->boundary_intersections = stats.boundary_intersections_before;
        if (stats.boundary_intersections_before && o->failure_faces)
            for (size_t f=0;f<m->nf;f++) o->failure_faces[f] |= RIBBON_ATTACH_BOUNDARY;
        if (valid || stats.boundary_intersections_before || stats.flips_before) { rc = 1; goto done; }
        if (uv64) memcpy(uv64,encoded,2*m->nv*sizeof *encoded);
        else for (size_t i = 0; i < 2 * m->nv; i++) uv[i] = (float)encoded[i];
        report->converged = 1; rc = 0;
    }
done:
    report->seconds = ves_clock_sec() - started;
    fprintf(stderr, "[ribbon attach] status %d, %d iterations, %zu exact outside pins, %zu free vertices; %.3fs\n",
        rc, report->iterations, report->fixed_vertices, report->free_vertices, report->seconds);
    fflush(stderr); Sparse_factor_free(&factor); Arena_restore(arena, mark); return rc;
}

int RibbonMetric_attach(Arena_T arena, const MeshBinData *m, const RibbonAttachOpts *o,
                        float *uv, RibbonAttachReport *report)
{
    return rma_attach(arena,m,o,uv,NULL,report);
}

int RibbonMetric_attach_uv64(Arena_T arena, const MeshBinData *m, const RibbonAttachOpts *o,
                             double *uv, RibbonAttachReport *report)
{
    return rma_attach(arena,m,o,NULL,uv,report);
}
