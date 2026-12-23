/* Bounded endpoint reinitialization of an already represented chart. The
 * original intrinsic map and a unit-scale source projection are proposals,
 * never replacement metrics. The optional local correction shares a deadline
 * and never calls the cold flattener.
 * Each proposal must qualify every original face and preserve passing seams
 * and every existing contact pair's area before the parent field is changed. */
typedef struct AmrMetric {
    size_t bad, invalid;
    double area, within10, lo, hi;
} AmrMetric;

typedef struct AmrResult {
    AmrMetric before, after;
    size_t field_faces, passing_before, passing_after, local_pairs, external_pairs, regressions;
    size_t seed_bad, seed_invalid, free_vertices, active_faces, refine_steps;
    double seconds, factor_seconds, solve_seconds;
    int kept, expired, projection;
    int trace_written;
    int local_checked, exterior_checked;
    int clearance_attempted;
    size_t clearance_steps;
    double clearance_seconds, clearance_area_before, clearance_area_after;
    size_t polish_steps;
    double polish_seconds;
    size_t vertex_polish_steps;
    double vertex_polish_seconds;
    const char *reason;
} AmrResult;

static AmrMetric amr_metric(const AsmField *f, size_t chart, const double *uv)
{
    AmrMetric m = {0}; m.lo = DBL_MAX;
    size_t first = f->face_offset[chart];
    for (size_t k = 0; k < f->run->charts[chart].nf; k++) {
        size_t t = first + k; double j[4], lo, hi, det;
        AsmField_face(f, t, uv, j, &lo, &hi, &det);
        int valid = UvGuard_positive(uv, f->faces + 3*t) && lo > 0 && isfinite(lo) && isfinite(hi);
        m.invalid += !valid; m.bad += !valid || !AsmMetric_within25(lo,hi);
        m.area += f->metric[t].area;
        if (valid) {
            m.lo = fmin(m.lo, lo); m.hi = fmax(m.hi, hi);
            if (AsmMetric_within10(lo,hi)) m.within10 += f->metric[t].area;
        }
    }
    if (m.lo == DBL_MAX) m.lo = 0;
    return m;
}

static int amr_qualified(const AmrMetric *m)
{
    return m->area > 0 && !m->bad && m->within10 >= ASM_CHART_WITHIN10_MIN_FRACTION*m->area - 32*DBL_EPSILON*m->area;
}

#include "asm_repair_metric_band.inc"

static int amr_seed(AsmField *f, size_t chart, int projection, const double *before)
{
    const AsmChart *ch = f->run->charts + chart; size_t first = f->vertex_offset[chart];
    double *uv = f->uv + 2*first;
    if (!projection) {
        if (!ch->uv) return 0;
        for (size_t v = 0; v < ch->nv; v++) {
            uv[2*v] = (ch->flags & ASM_CHART_MIRROR) ? -ch->uv[2*v] : ch->uv[2*v];
            uv[2*v+1] = ch->uv[2*v+1];
        }
    } else {
        double center[3] = {0}, covariance[3][3] = {{0}}, eigen[3], basis[3][3];
        /* Subtract a nearby source point before accumulating the centroid. */
        for (size_t v = 0; v < ch->nv; v++) for (int d = 0; d < 3; d++)
            center[d] += ((double)ch->xyz[3*v+d] - ch->xyz[d])/(double)ch->nv;
        for (size_t v = 0; v < ch->nv; v++) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++)
            covariance[a][b] += ((double)ch->xyz[3*v+a]-ch->xyz[a]-center[a]) *
                                ((double)ch->xyz[3*v+b]-ch->xyz[b]-center[b]);
        Eig3_sym(covariance, eigen, basis);
        memset(uv, 0, 2*ch->nv*sizeof(double));
        for (size_t v = 0; v < ch->nv; v++) for (int d = 0; d < 2; d++) for (int k = 0; k < 3; k++)
            uv[2*v+d] += ((double)ch->xyz[3*v+k]-ch->xyz[k]-center[k])*basis[k][d+1];
        /* The field has already encoded the recorded mirror parity. */
        if (!UvGuard_positive(f->uv, f->faces+3*f->face_offset[chart]))
            for (size_t v = 0; v < ch->nv; v++) uv[2*v] = -uv[2*v];
    }
    double mass = 0, source[2] = {0}, target[2] = {0}, cosine = 0, sine = 0;
    const double *old = before + 2*first;
    for (size_t v = 0; v < ch->nv; v++) {
        double w = f->mass[first+v]; mass += w;
        for (int d = 0; d < 2; d++) {
            if (!isfinite(uv[2*v+d])) return 0;
            source[d] += w*uv[2*v+d]; target[d] += w*(old[2*v+d]-old[d]);
        }
    }
    if (!(mass > 0) || !isfinite(mass)) return 0;
    for (int d = 0; d < 2; d++) { source[d] /= mass; target[d] /= mass; }
    for (size_t v = 0; v < ch->nv; v++) {
        double x = uv[2*v]-source[0], y = uv[2*v+1]-source[1];
        double u = old[2*v]-old[0]-target[0], w = old[2*v+1]-old[1]-target[1];
        cosine += f->mass[first+v]*(x*u+y*w); sine += f->mass[first+v]*(x*w-y*u);
    }
    double length = hypot(cosine, sine);
    if (!(length > 0) || !isfinite(length)) return 0;
    cosine /= length; sine /= length;
    for (size_t v = 0; v < ch->nv; v++) {
        double x = uv[2*v]-source[0], y = uv[2*v+1]-source[1];
        uv[2*v] = old[0] + (cosine*x-sine*y+target[0]);
        uv[2*v+1] = old[1] + (sine*x+cosine*y+target[1]);
    }
    return 1;
}

typedef struct AmrTraceContacts { const AsmField *field; const double *before; FILE *csv; int okay; } AmrTraceContacts;
static void amr_trace_contact(void *context, size_t a, size_t b, double area)
{
    AmrTraceContacts *s=context;const AsmField *f=s->field;
    double old=AsmContacts_pair_faces(f->contacts,s->before,a,b,NULL,NULL);
    int32_t ca = f->face_chart[a], cb = f->face_chart[b];
    s->okay &= fprintf(s->csv,"%d,%zu,%d,%zu,%.17g,%.17g\n",ca,a-f->face_offset[ca],cb,b-f->face_offset[cb],old,area) >= 0;
}

static int amr_trace(AsmField *f, size_t chart, const double *before, const char *dir)
{
    char path[2048]; ves_mkdir(dir); size_t first = f->vertex_offset[chart], nf = f->run->charts[chart].nf;
    const AsmChart *ch = f->run->charts+chart; int okay = 1;
    snprintf(path,sizeof path,"%s/candidate_vertices.csv",dir); FILE *csv = fopen(path,"wb"); if (!csv) return 0;
    okay &= fprintf(csv,"vertex,source_vertex,source_0,source_1,source_2,before_u,before_v,candidate_u,candidate_v\n") >= 0;
    for (size_t v = 0; v < ch->nv && okay; v++) okay &= fprintf(csv,"%zu,%d,%.9g,%.9g,%.9g,%.17g,%.17g,%.17g,%.17g\n",
        v,ch->vid?ch->vid[v]:-1,ch->xyz[3*v],ch->xyz[3*v+1],ch->xyz[3*v+2],before[2*(first+v)],before[2*(first+v)+1],f->uv[2*(first+v)],f->uv[2*(first+v)+1]) >= 0;
    if (fclose(csv)) okay = 0;
    snprintf(path,sizeof path,"%s/candidate_faces.csv",dir); csv = fopen(path,"wb"); if (!csv) return 0;
    okay &= fprintf(csv,"original_face,v0,v1,v2,sigma_lo,sigma_hi,det,source_area\n") >= 0;
    for (size_t k = 0; k < nf && okay; k++) {
        size_t t = f->face_offset[chart]+k; double j[4], lo, hi, det; AsmField_face(f,t,f->uv,j,&lo,&hi,&det);
        okay &= fprintf(csv,"%zu,%zu,%zu,%zu,%.17g,%.17g,%.17g,%.17g\n",k,(size_t)f->faces[3*t]-first,
            (size_t)f->faces[3*t+1]-first,(size_t)f->faces[3*t+2]-first,lo,hi,det,f->metric[t].area) >= 0;
    }
    if (fclose(csv)) okay = 0;
    if (f->contacts) {
        snprintf(path,sizeof path,"%s/candidate_contacts.csv",dir); csv = fopen(path,"wb"); if (!csv) return 0;
        okay &= fprintf(csv,"chart_a,original_face_a,chart_b,original_face_b,before_area,candidate_area\n") >= 0;
        AmrTraceContacts context = {f,before,csv,1}; AsmContactStats stats = {0};
        if (AsmContacts_measure(f->contacts,f->uv,NULL,amr_trace_contact,&context,&stats)) okay = 0;
        okay &= context.okay; if (fclose(csv)) okay = 0;
    }
    return okay;
}

#include "asm_repair_metric_context.inc"
#include "asm_repair_metric_region.inc"
#include "asm_repair_metric_sides.inc"
#include "asm_repair_metric_path.inc"

typedef struct AmrPolishVertex { size_t vertex; double gradient; } AmrPolishVertex;

static int amr_polish_order(const void *a,const void *b)
{
    const AmrPolishVertex *x=a,*y=b;
    if(x->gradient!=y->gradient)return x->gradient>y->gradient?-1:1;
    return x->vertex<y->vertex?-1:x->vertex>y->vertex;
}

typedef struct AmrPolishInterface {
    AmbContactSeeds seeds;
    uint8_t *opponents;
} AmrPolishInterface;

static void amr_polish_interface(void *context,size_t a,size_t b,double area)
{
    AmrPolishInterface *p=context;
    size_t ca=(size_t)p->seeds.field->face_chart[a],cb=(size_t)p->seeds.field->face_chart[b];
    amb_contact_seed(&p->seeds,a,b,area);
    if(ca==p->seeds.chart){p->opponents[cb]=1;}
    if(cb==p->seeds.chart){p->opponents[ca]=1;}
}

/* Retain the WHOLE chart-pair intersection, including tolerated boundary
 * triangles and zero-area touching derivatives. Filtering individual
 * certified triangles would again erase the material-boundary force. */
static double amr_polish_weight(void *context,size_t a,size_t b,double raw_area)
{
    (void)raw_area;const AmrPolishInterface *p=context;
    size_t ca=(size_t)p->seeds.field->face_chart[a],cb=(size_t)p->seeds.field->face_chart[b];
    return (ca==p->seeds.chart && p->opponents[cb]) || (cb==p->seeds.chart && p->opponents[ca]);
}

/* Contact residue can stall a simultaneous constrained solve. Probe one
 * contact vertex along the exact area gradient, checking the whole chart,
 * every passing seam and the complete local contact tree at each endpoint.
 * Spend the deadline on physical progress, not tessellation-count gates. */
/* A nonzero trial limit bounds numerical work. The deadline remains
 * an independent cancellation limit; neither exhaustion certifies refusal. */
static int amr_polish_available(double deadline,size_t trial_limit,const AmrPolishStats *stats)
{return (!trial_limit || stats->trials<trial_limit) && ves_clock_sec()<deadline;}

static size_t amr_vertex_polish_work_report(AsmField *f,size_t chart,double deadline,size_t trial_limit,AmrPolishStats *stats)
{
    AmrPolishStats local={0};if(!stats)stats=&local;memset(stats,0,sizeof *stats);stats->stop="deadline";
    if(ves_clock_sec()>=deadline)return 0;
    Arena_T arena = Arena_new(); size_t steps = 0;int focused=0;
    size_t first=f->vertex_offset[chart],nv=f->run->charts[chart].nv;
    double *gradient = ARENA_ALLOC(arena,2*f->nv*sizeof(double));
    AmrPolishVertex *order=ARENA_ALLOC(arena,nv*sizeof *order);
    uint8_t *vertices = ARENA_CALLOC(arena,f->nv,1), *passing = ARENA_CALLOC(arena,f->n_seams,1);
    uint8_t *opponents=ARENA_CALLOC(arena,f->run->n_charts,1);
    for (size_t i = 0; i < f->n_seams; i++) { AsmSeamMeasure m; AsmField_seam(f,i,f->uv,&m); passing[i] = (uint8_t)m.pass; }
    while(amr_polish_available(deadline,trial_limit,stats)){
        stats->rounds++;
        memset(vertices,0,f->nv);memset(opponents,0,f->run->n_charts);
        AmrPolishInterface interface={{f,chart,vertices},opponents};AsmContactStats old = {0};
        double overlap_objective=0;
        int rc;
        if(focused){
            stats->focused_rounds++;
            rc=AsmContacts_measure(f->contacts,f->uv,NULL,amr_polish_interface,&interface,&old);
            if(!rc && old.complete){
                rc=AsmContacts_weighted_objective(f->contacts,f->uv,gradient,NULL,NULL,
                    amr_polish_weight,&interface,&old,&overlap_objective);
            }
        }else{
            rc=AsmContacts_objective(f->contacts,f->uv,gradient,amr_polish_interface,&interface,&old,&overlap_objective);
        }
        if(rc || !old.complete){
            stats->query_failed++;stats->stop="contact_query_failed";break;
        }
        if(stats->rounds==1){stats->pairs_before=old.pairs;stats->area_before=old.area;}
        stats->pairs_after=old.pairs;stats->area_after=old.area;
        if(!old.pairs){stats->stop="clear";break;}
        size_t count=0;
        for(size_t v=first;v<first+nv;v++)if(focused || vertices[v]){
            double length=hypot(gradient[2*v],gradient[2*v+1]);
            if(!(length>1e-12) || !isfinite(length)){stats->zero_gradient++;continue;}
            stats->boundary_candidates+=!vertices[v];
            order[count++]=(AmrPolishVertex){v,length};
        }
        stats->candidates+=count;qsort(order,count,sizeof *order,amr_polish_order);
        size_t best_vertex=SIZE_MAX,best_pairs=old.pairs;
        double best_point[2]={0},best_area=old.area,best_objective=overlap_objective;int zero=0;
        for(size_t k=0;k<count && !zero && amr_polish_available(deadline,trial_limit,stats);k++){
            size_t v=order[k].vertex;double length=order[k].gradient;stats->vertices++;
            double saved[2] = {f->uv[2*v],f->uv[2*v+1]}, base = fmin(.02,2*old.area/length+1e-4);
            for (int scale = 0; scale < 4 && amr_polish_available(deadline,trial_limit,stats); scale++) {
                stats->trials++;
                double move = fmin(.05,base*ldexp(1.,scale-1));
                for (int d = 0; d < 2; d++) f->uv[2*v+d] = saved[d]-move*gradient[2*v+d]/length;
                AmrMetric metric = amr_metric(f,chart,f->uv); int valid = amr_qualified(&metric);
                stats->metric_refused+=!valid;
                for (size_t i = 0; i < f->n_seams && valid; i++) if (passing[i]) {
                    AsmSeamMeasure m; AsmField_seam(f,i,f->uv,&m);valid=m.pass;stats->seam_refused+=!valid;
                }
                AsmContactStats next = {0};
                if(valid){
                    stats->contact_queries++;
                    double next_objective=0;
                    rc=focused?AsmContacts_weighted_objective(f->contacts,f->uv,NULL,NULL,NULL,
                        amr_polish_weight,&interface,&next,&next_objective):
                        AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&next);
                    double tolerance=1e-12*fmax(1,best_area);
                    int plateau=focused && next.area<=best_area && fabs(next.area-best_area)<=tolerance &&
                        next_objective<best_objective-1e-12*fmax(1,best_objective);
                    if(rc || !next.complete)stats->query_failed++;
                    else if(!next.pairs || next.area<best_area-tolerance || plateau){
                        best_vertex=v;memcpy(best_point,f->uv+2*v,sizeof best_point);best_area=next.area;best_pairs=next.pairs;
                        best_objective=next_objective;zero=!next.pairs;
                    }else stats->contact_refused++;
                }
                memcpy(f->uv+2*v,saved,sizeof saved);
                if (zero) break;
            }
        }
        if(best_vertex==SIZE_MAX){
            /* A certified triangle may be entirely inside the overlap while
             * its boundary is in the tolerated band. Follow that complete
             * interface and permit raw-area descent across a certificate
             * plateau. Physical contact area may not increase; the caller's
             * full admission certificate remains the acceptance gate. */
            if(!focused){focused=1;continue;}
            stats->stop="no_improving_vertex";break;
        }
        memcpy(f->uv+2*best_vertex,best_point,sizeof best_point); steps++;
        stats->pair_increasing_steps+=best_pairs>old.pairs;
        stats->plateau_steps+=focused && fabs(best_area-old.area)<=1e-12*fmax(1,old.area);
        stats->pairs_after=best_pairs;stats->area_after=best_area;
    }
    if(trial_limit && stats->trials>=trial_limit)stats->stop="work_limit";
    if(ves_clock_sec()>=deadline)stats->stop="deadline";
    Arena_dispose(&arena); return steps;
}

static size_t amr_vertex_polish_report(AsmField *f,size_t chart,double deadline,AmrPolishStats *stats)
{return amr_vertex_polish_work_report(f,chart,deadline,0,stats);}

static size_t amr_vertex_polish(AsmField *f,size_t chart,double deadline)
{return amr_vertex_polish_report(f,chart,deadline,NULL);}

static int amr_attempt_trace(AsmField *parent, size_t chart, int projection, int anchor_fit,
                             const AsmRepairOpts *opts, AmrResult *out, const char *diagnostic_dir)
{
    double start = ves_clock_sec(); memset(out, 0, sizeof *out); out->reason = "invalid_chart";
    Arena_T arena = Arena_new(); size_t nc = parent->run->n_charts; AsmField *f = NULL; double *before = NULL;
    int trace_okay = 1; uint8_t *context_charts = diagnostic_dir ? ARENA_CALLOC(arena,nc,1) : NULL;
    if (apr_expired(opts)) { out->reason = "deadline"; goto done; }
    if (chart >= nc || parent->vertex_offset[chart] == SIZE_MAX) goto done;
    const AsmChart *ch = parent->run->charts + chart;
    out->before = amr_metric(parent, chart, parent->uv);
    if (amr_qualified(&out->before)) { out->reason = "already_qualified"; goto done; }
    if (ch->nf > opts->patch_faces) { out->reason = "moving_resource_cap"; goto done; }
    uint8_t *core = ARENA_CALLOC(arena, nc, 1), *member = ARENA_CALLOC(arena, nc, 1);
    uint8_t *anchor = ARENA_CALLOC(arena, nc, 1);
    core[chart] = member[chart] = 1;
    for (size_t i = 0; i < parent->n_seams; i++) {
        const AsmFieldSeam *s = parent->seams+i;
        if (!s->complete || ((size_t)s->a != chart && (size_t)s->b != chart)) continue;
        member[s->a] = member[s->b] = 1; anchor[s->a] = anchor[s->b] = 1;
    }
    anchor[chart] = 0;
    for (size_t c = 0; c < nc; c++) if (member[c]) out->field_faces += parent->run->charts[c].nf;
    if (out->field_faces > opts->patch_field_faces) { out->reason = "halo_resource_cap"; goto done; }
    f = AsmField_new_local(arena, parent->run, member, parent);
    if (!f) { out->reason = "field_failed"; goto done; }
    before = ARENA_ALLOC(arena, 2*f->nv*sizeof(double)); memcpy(before, f->uv, 2*f->nv*sizeof(double));
    out->projection = projection == 1;
    if (!amr_seed(f, chart, out->projection, before)) { out->reason = "seed_failed"; goto done; }
    if (projection >= 2) {
        AmrMetric intrinsic = amr_metric(f, chart, f->uv);
        size_t offset = 2*f->vertex_offset[chart], bytes = 2*ch->nv*sizeof(double);
        double *saved = ARENA_ALLOC(arena, bytes); memcpy(saved, f->uv+offset, bytes);
        if (!amr_seed(f, chart, 1, before)) { out->reason = "seed_failed"; goto done; }
        AmrMetric projected = amr_metric(f, chart, f->uv);
        out->projection = projected.bad < intrinsic.bad ||
            (projected.bad == intrinsic.bad && projected.within10 > intrinsic.within10);
        if (!out->projection) memcpy(f->uv+offset, saved, bytes);
        AmrMetric seed = amr_metric(f, chart, f->uv); out->seed_bad = seed.bad; out->seed_invalid = seed.invalid;
        double deadline = start+5;
        if (opts->deadline > 0 && opts->deadline < deadline) deadline = opts->deadline;
        if (!amb_refine(f, chart, deadline, projection >= 3, out)) { out->after = amr_metric(f, chart, f->uv); goto done; }
    }
    if (anchor_fit) {
        AgpPose pose;
        if (!agp_fit(f, core, anchor, &pose)) { out->reason = "no_required_anchor_fit"; goto done; }
        agp_apply(f, core, &pose);
    }
certify:
    out->passing_before = out->passing_after = 0;
    out->after = amr_metric(f, chart, f->uv);
    if (!amr_qualified(&out->after)) { out->reason = "original_metric"; goto done; }
    for (size_t i = 0; i < f->n_seams; i++) {
        const AsmFieldSeam *s = f->seams+i;
        if ((size_t)s->a != chart && (size_t)s->b != chart) continue;
        AsmSeamMeasure old, next; AsmField_seam(f, i, before, &old); AsmField_seam(f, i, f->uv, &next);
        out->passing_before += old.pass; out->passing_after += next.pass;
        if (old.pass && !next.pass) { out->reason = "passing_seam_regression"; goto done; }
        if (s->required && (old.invalid != next.invalid || old.observations != next.observations ||
            old.mass != next.mass || (!old.pass && next.energy > old.energy))) {
            out->reason = "required_seam_regression"; goto done;
        }
    }
    if (apr_expired(opts)) { out->reason = "deadline"; goto done; }
    if (AsmField_build_contacts(f)) { out->reason = "contact_tree_failed"; goto done; }
    uint8_t *active = ARENA_CALLOC(arena, f->nf, 1); memset(active+f->face_offset[chart], 1, ch->nf);
    AsmContacts_active_faces(f->contacts, active);
    AgpContacts local = {f,before,NULL,0}; AsmContactStats contacts = {0};
    if (AsmContacts_measure(f->contacts, f->uv, NULL, agp_contacts, &local, &contacts)) {
        out->reason = "local_walk_incomplete"; goto done;
    }
    out->local_checked = 1; out->local_pairs = contacts.pairs; out->regressions = local.regressions;
    if (local.regressions && projection >= 4 && !out->clearance_attempted) {
        /* One bounded existing local-clearance solve, then repeat EVERY
         * endpoint check against the unchanged incumbent, including contacts. */
        out->clearance_attempted = 1; double begin = ves_clock_sec();
        uint8_t *fixed = ARENA_ALLOC(arena,nc); memset(fixed,1,nc); fixed[chart] = 0;
        AsmRepairOpts correction = *opts; correction.compact = 1; correction.fixed_charts = fixed;
        correction.iterations = 0; correction.clearance_iterations = 8; correction.clearance_method = 1;
        correction.closure_iterations = 0; correction.restoration_only = 0; correction.external_guard = NULL;
        correction.checkpoint = NULL; correction.deadline = start+5;
        if (opts->deadline > 0 && opts->deadline < correction.deadline) correction.deadline = opts->deadline;
        AsmRepairStats st = {0}; st.first_metric_chart = -1; int rc = 0;
        if (projection >= 5) {
            AmrResult joint = {0}; st.overlap_before = contacts.area;
            amb_refine(f,chart,correction.deadline,2,&joint); st.clearance_steps = joint.refine_steps;
            AsmContacts_active_faces(f->contacts,active); AsmContactStats measured = {0};
            AgpContacts checked = {f,before,NULL,0};
            rc = AsmContacts_measure(f->contacts,f->uv,NULL,agp_contacts,&checked,&measured); st.overlap_after = measured.area;
            AmrMetric current = amr_metric(f,chart,f->uv);
            if (!rc && measured.pairs && amr_qualified(&current) && amb_cuts_pass(f) && !apr_expired(&correction)) {
                /* Once the endpoint is back inside every metric and cut
                 * constraint, polish contact residue with the existing QP. */
                AsmRepairStats polish = {0}; polish.first_metric_chart = -1;
                AsmRepairOpts finish = correction; finish.clearance_iterations = 2;
                double polish_start = ves_clock_sec(); rc = apr_solve(f,&finish,&polish);
                out->polish_seconds = ves_clock_sec()-polish_start; out->polish_steps = polish.clearance_steps;
                AsmContacts_active_faces(f->contacts,active); checked.regressions = 0;
                if (!rc) rc = AsmContacts_measure(f->contacts,f->uv,NULL,agp_contacts,&checked,&measured);
                st.overlap_after = measured.area;
            }
            if (!rc && measured.pairs && !apr_expired(&correction)) {
                current = amr_metric(f,chart,f->uv);
                if (amr_qualified(&current) && amb_cuts_pass(f)) {
                    double vertex_start = ves_clock_sec(); out->vertex_polish_steps = amr_vertex_polish(f,chart,correction.deadline);
                    out->vertex_polish_seconds = ves_clock_sec()-vertex_start; checked.regressions = 0;
                    rc = AsmContacts_measure(f->contacts,f->uv,NULL,agp_contacts,&checked,&measured); st.overlap_after = measured.area;
                }
            }
            out->local_checked = !rc; out->local_pairs = measured.pairs; out->regressions = checked.regressions;
        } else rc = apr_solve(f,&correction,&st);
        out->clearance_seconds = ves_clock_sec()-begin; out->clearance_steps = st.clearance_steps;
        out->clearance_area_before = st.overlap_before; out->clearance_area_after = st.overlap_after;
        if (rc) { out->reason = "local_clearance_failed"; goto done; }
        if (ves_clock_sec() >= correction.deadline) { out->reason = "local_clearance_deadline"; goto done; }
        goto certify;
    }
    if (local.regressions) { out->reason = "local_contact_regression"; goto done; }
    if (apr_expired(opts)) { out->reason = "deadline"; goto done; }
    size_t *query=ARENA_ALLOC(arena,ch->nf*sizeof(size_t));app_faces(f,core,query);
    size_t *original = ARENA_ALLOC(arena, ch->nf*sizeof(size_t));
    for (size_t t = 0; t < ch->nf; t++) original[t] = parent->face_offset[chart]+t;
    uint8_t *exclude = ARENA_CALLOC(arena, parent->nf, 1);
    for (size_t c = 0; c < nc; c++) if (member[c]) memset(exclude+parent->face_offset[c], 1, parent->run->charts[c].nf);
    AgpContacts exterior = {parent,parent->uv,original,0}; AsmContactStats outside = {0};
    AmrExteriorTrace trace = {exterior,NULL,context_charts,1};
    if (diagnostic_dir) {
        char path[2048]; ves_mkdir(diagnostic_dir); snprintf(path,sizeof path,"%s/candidate_exterior_contacts.csv",diagnostic_dir);
        trace.csv = fopen(path,"wb");
        if (trace.csv) trace.okay = fprintf(trace.csv,"chart_a,original_face_a,chart_b,original_face_b,before_area,candidate_area,b_u0,b_v0,b_u1,b_v1,b_u2,b_v2,b_z0,b_y0,b_x0,b_z1,b_y1,b_x1,b_z2,b_y2,b_x2\n") >= 0;
        else trace_okay = 0;
    }
    int probe = AsmContacts_probe_mesh_prepared(parent->contacts,f->contacts,f->uv,ch->nf,query,exclude,
        trace.csv ? amr_exterior_trace : agp_contacts,trace.csv ? (void *)&trace : (void *)&exterior,&outside);
    if (trace.csv) { exterior = trace.contacts; trace_okay &= trace.okay; if (fclose(trace.csv)) trace_okay = 0; }
    if (probe) {
        out->reason = "external_walk_incomplete"; goto done;
    }
    out->exterior_checked = 1; out->external_pairs = outside.pairs; out->regressions += exterior.regressions;
    if (exterior.regressions) { out->reason = "external_contact_regression"; goto done; }
    if (apr_expired(opts)) { out->reason = "deadline"; goto done; }
    memcpy(parent->uv+2*parent->vertex_offset[chart], f->uv+2*f->vertex_offset[chart], 2*ch->nv*sizeof(double));
    out->kept = 1; out->reason = "kept";
done:
    out->expired = apr_expired(opts); out->seconds = ves_clock_sec()-start;
    if (f && before) {
        out->after = amr_metric(f,chart,f->uv); out->passing_before = out->passing_after = 0;
        for (size_t i = 0; i < f->n_seams; i++) if ((size_t)f->seams[i].a == chart || (size_t)f->seams[i].b == chart) {
            AsmSeamMeasure a, b; AsmField_seam(f,i,before,&a); AsmField_seam(f,i,f->uv,&b);
            out->passing_before += a.pass; out->passing_after += b.pass;
        }
    }
    if (diagnostic_dir && f && before) {
        out->trace_written = amr_trace(f,chart,before,diagnostic_dir);
        out->trace_written &= amr_context_trace(parent,chart,context_charts,diagnostic_dir) && trace_okay;
        if (out->exterior_checked && out->regressions) {
            double deadline = ves_clock_sec()+(projection >= 6 ? 20 : 5);
            if (opts->deadline > 0) deadline = fmin(deadline,opts->deadline);
            out->trace_written &= amp_trace(parent,f,chart,diagnostic_dir,deadline,projection >= 6);
        }
    }
    Arena_dispose(&arena); return out->kept;
}

static int amr_attempt(AsmField *parent, size_t chart, int projection, int anchor_fit,
                       const AsmRepairOpts *opts, AmrResult *out)
{ return amr_attempt_trace(parent,chart,projection,anchor_fit,opts,out,NULL); }

int AsmRepair_metric_seed_case(const char *input, const char *dir, double seconds, int refine)
{
    if (!input || !dir || !(seconds > 0) || !isfinite(seconds) || refine < 0 || refine > 2) return -1;
    double start = ves_clock_sec(); Arena_T arena = Arena_new(); AsmRun run = {0}; run.arena = arena;
    int rc = -1; FILE *csv = NULL;
    if (AsmStore_read_run(input, &run)) goto done;
    AsmField_threads(24); AsmField *f = AsmField_new(arena, &run);
    if (!f || AsmContacts_refit(f->contacts, f->uv)) goto done;
    AsmRepairOpts opts; AsmRepair_defaults(&opts); opts.patch_faces = 300000; opts.patch_field_faces = 1000000;
    double search_start = ves_clock_sec(); opts.deadline = search_start+seconds;
    char path[2048]; ves_mkdir(dir); snprintf(path, sizeof path, "%s/metric_seeds.csv", dir);
    csv = fopen(path, "wb"); if (!csv) goto done;
    if (fprintf(csv, "chart,seed,fit,kept,reason,faces,field_faces,before_bad,after_bad,after_invalid,before_within10,after_within10,after_lo,after_hi,passing_before,passing_after,local_pairs,external_pairs,contact_regressions,seconds,refined,seed_bad,seed_invalid,free_vertices,active_faces,refine_steps,factor_seconds,solve_seconds\n") < 0) goto done;
    size_t damaged = 0, attempts = 0, kept = 0, removed_bad = 0; double candidate_seconds = 0;
    for (size_t c = 0; c < run.n_charts; c++) {
        if (apr_expired(&opts)) break;
        if (f->vertex_offset[c] == SIZE_MAX) continue;
        AmrMetric m = amr_metric(f, c, f->uv); if (amr_qualified(&m)) continue;
        damaged++; int accepted = 0, anchored = 0;
        for (size_t i = 0; i < f->n_seams; i++) if (f->seams[i].required && f->seams[i].complete &&
            ((size_t)f->seams[i].a == c || (size_t)f->seams[i].b == c)) anchored = 1;
        for (int seed = refine ? 1+refine : 0; seed < (refine ? 2+refine : 2) && !accepted && !apr_expired(&opts); seed++)
            for (int fit = refine ? anchored : 0; fit <= anchored && !accepted && !apr_expired(&opts); fit++) {
                AmrResult r; accepted = amr_attempt(f, c, seed, fit, &opts, &r); attempts++; candidate_seconds += r.seconds;
                if (fprintf(csv, "%zu,%s,%s,%d,%s,%zu,%zu,%zu,%zu,%zu,%.17g,%.17g,%.17g,%.17g,%zu,%zu,%zu,%zu,%zu,%.17g,%d,%zu,%zu,%zu,%zu,%zu,%.17g,%.17g\n",
                    c, r.projection ? "source_projection" : "intrinsic", fit ? "required_seams" : "current_pose", r.kept, r.reason,
                    run.charts[c].nf, r.field_faces, r.before.bad, r.after.bad, r.after.invalid,
                    r.before.area > 0 ? r.before.within10/r.before.area : 0,
                    r.after.area > 0 ? r.after.within10/r.after.area : 0, r.after.lo, r.after.hi,
                    r.passing_before, r.passing_after, r.local_pairs, r.external_pairs, r.regressions, r.seconds,
                    refine, r.seed_bad, r.seed_invalid, r.free_vertices, r.active_faces, r.refine_steps, r.factor_seconds, r.solve_seconds) < 0) goto done;
                fflush(csv);
                fprintf(stderr, "[metric seed] chart %zu %s/%s: %s, %zu -> %zu bad faces, %.3f s\n",
                    c, r.projection ? "projection" : "intrinsic", fit ? "seams" : "pose", r.reason, r.before.bad, r.after.bad, r.seconds);
                if (accepted) { kept++; removed_bad += r.before.bad; if (AsmContacts_refit(f->contacts, f->uv)) goto done; }
            }
    }
    if (fclose(csv)) { csv = NULL; goto done; } csv = NULL;
    double search_seconds = ves_clock_sec()-search_start; int expired = apr_expired(&opts); AsmAuditStats audit = {0};
    if (kept) {
        if (AsmField_commit(f, &run)) goto done;
        snprintf(path, sizeof path, "%s/proposal.asr", dir);
        if (AsmStore_write_run(path, &run) || AsmAudit_checkpoint(&run, dir, &audit)) goto done;
    }
    snprintf(path, sizeof path, "%s/metric_seeds.json", dir); FILE *report = fopen(path, "wb"); if (!report) goto done;
    int okay = fprintf(report, "{\"schema\":\"native-original-metric-seeds-v1\",\"diagnostic_only\":true,"
        "\"damaged_charts_examined\":%zu,\"attempts\":%zu,\"kept\":%zu,\"removed_strict_bad_faces\":%zu,"
        "\"candidate_seconds\":%.17g,\"search_seconds\":%.17g,\"deadline_reached\":%s,"
        "\"audit_performed\":%s,\"geometry_qualified\":%s,\"wall_seconds\":%.17g}\n",
        damaged, attempts, kept, removed_bad, candidate_seconds, search_seconds, expired ? "true" : "false",
        kept ? "true" : "false", audit.geometry_qualified ? "true" : "false", ves_clock_sec()-start) >= 0;
    if (fclose(report)) okay = 0; if (okay) rc = 0;
done:
    if (csv) fclose(csv); Arena_dispose(&arena); return rc;
}
