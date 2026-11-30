/* Complete-component physical alignment. All original vertices, including
 * isolated samples, survive in their original order. Component extraction is
 * temporary; no chart packing, scale change or boundary pin is introduced. */
#include "../flatten/closeup_align.h"

typedef struct IcPhysicalAlignStats {
    size_t components, proposed, unchanged, unknown, orphans, trials;
    size_t reference_objective_refusals;
    double area, measured_area, confidence_mass;
    double bad10_area_before, bad10_area_after;
    double bad25_area_before, bad25_area_after;
    double protected_area, protected_bad10_area_before, protected_bad10_area_after;
    double protected_bad25_area_before, protected_bad25_area_after;
    double min_sigma, max_sigma;
} IcPhysicalAlignStats;

typedef struct IcAlignPart {
    size_t vertices, faces, vertex_begin, face_begin;
} IcAlignPart;

static int32_t ic_align_root(int32_t *parent, int32_t vertex)
{
    while (parent[vertex] != vertex) {
        parent[vertex] = parent[parent[vertex]];
        vertex = parent[vertex];
    }
    return vertex;
}

static void ic_align_json_number(char text[64], double value)
{
    if (isfinite(value)) snprintf(text,64,"%.17g",value);
    else memcpy(text,"null",5);
}

static int ic_align_components(Arena_T arena, const MeshBinData *mesh,
                                const SlimRefineDirection *directions,
                                const uint8_t *attributes,
                                const CloseupAlignOpts *options, double *output,
                                SlimRefineStats *stats, IcPhysicalAlignStats *detail,
                                FILE *ledger)
{
    size_t nv = mesh->nv, nf = mesh->nf, nc = 0, incident = 0;
    int32_t *parent = ARENA_ALLOC(arena,nv*sizeof *parent);
    int32_t *map = ARENA_ALLOC(arena,nv*sizeof *map);
    double total_angle_before = 0, total_angle_after = 0;
    for (size_t v = 0; v < nv; v++) {
        parent[v] = (int32_t)v; map[v] = -1;
        for (size_t k = 0; k < 3; k++) if (!isfinite(mesh->verts[3*v+k])) return -1;
        for (size_t k = 0; k < 2; k++) {
            double value = MeshBin_uv(mesh,2*v+k);
            if (!isfinite(value)) return -1;
            output[2*v+k] = value;
        }
    }
    for (size_t f = 0; f < nf; f++) {
        const int32_t *face = mesh->faces+3*f;
        for (size_t k = 0; k < 3; k++) {
            if (face[k] < 0 || (size_t)face[k] >= nv) return -1;
            map[face[k]] = 0;
        }
        for (size_t k = 1; k < 3; k++) {
            int32_t a = ic_align_root(parent,face[0]), b = ic_align_root(parent,face[k]);
            if (a != b) parent[a > b ? a : b] = a < b ? a : b;
        }
    }
    for (size_t v = 0; v < nv; v++) if (map[v] >= 0) parent[v] = ic_align_root(parent,(int32_t)v);
    /* Every parent is now a root. Negative root entries encode component ids;
     * this reuses the union array rather than allocating a second nv lookup. */
    for (size_t v = 0; v < nv; v++) if (map[v] >= 0 && parent[v] == (int32_t)v)
        parent[v] = -(int32_t)(++nc);
    for (size_t v = 0; v < nv; v++) if (map[v] >= 0 && parent[v] >= 0) parent[v] = parent[parent[v]];
    if (!nc) return -1;
    IcAlignPart *part = ARENA_CALLOC(arena,nc,sizeof *part);
    for (size_t v = 0; v < nv; v++) if (map[v] >= 0) {
        part[(size_t)(-parent[v]-1)].vertices++; incident++;
    }
    for (size_t f = 0; f < nf; f++) part[(size_t)(-parent[mesh->faces[3*f]]-1)].faces++;
    size_t vertex_at = 0, face_at = 0;
    for (size_t c = 0; c < nc; c++) {
        part[c].vertex_begin = vertex_at; part[c].face_begin = face_at;
        vertex_at += part[c].vertices; face_at += part[c].faces;
        part[c].vertices = part[c].faces = 0;
    }
    int32_t *vertices = ARENA_ALLOC(arena,incident*sizeof *vertices);
    int32_t *faces = ARENA_ALLOC(arena,nf*sizeof *faces);
    for (size_t v = 0; v < nv; v++) if (map[v] >= 0) {
        IcAlignPart *p = part+(size_t)(-parent[v]-1);
        vertices[p->vertex_begin+p->vertices++] = (int32_t)v;
    }
    for (size_t f = 0; f < nf; f++) {
        IcAlignPart *p = part+(size_t)(-parent[mesh->faces[3*f]]-1);
        faces[p->face_begin+p->faces++] = (int32_t)f;
    }
    stats->components = detail->components = nc;
    detail->orphans = nv-incident;
    detail->min_sigma = stats->min_det_before = stats->min_det_after = DBL_MAX;
    for (size_t c = 0; c < nc; c++) {
        Arena_Mark mark = Arena_save(arena);
        const IcAlignPart *p = part+c;
        float *xyz = ARENA_ALLOC(arena,3*p->vertices*sizeof *xyz);
        double *seed = ARENA_ALLOC(arena,2*p->vertices*sizeof *seed);
        double *candidate = ARENA_ALLOC(arena,2*p->vertices*sizeof *candidate);
        int32_t *triangles = ARENA_ALLOC(arena,3*p->faces*sizeof *triangles);
        SlimRefineDirection *arms = directions ? ARENA_ALLOC(arena,p->faces*sizeof *arms) : NULL;
        uint8_t *protected_faces = attributes ? ARENA_ALLOC(arena,p->faces) : NULL;
        CloseupAlignStats report = {0};
        for (size_t k = 0; k < p->vertices; k++) {
            size_t v = (size_t)vertices[p->vertex_begin+k];
            map[v] = (int32_t)k;
            memcpy(xyz+3*k,mesh->verts+3*v,3*sizeof *xyz);
            seed[2*k] = output[2*v]; seed[2*k+1] = output[2*v+1];
        }
        for (size_t k = 0; k < p->faces; k++) {
            size_t f = (size_t)faces[p->face_begin+k];
            for (size_t a = 0; a < 3; a++) triangles[3*k+a] = map[mesh->faces[3*f+a]];
            if (arms) memcpy(arms+k,directions+f,sizeof *arms);
            if (protected_faces) {
                int original = 1;
                for (size_t a = 0; a < 3; a++) {
                    uint8_t value = attributes[mesh->faces[3*f+a]];
                    original &= value == 1 || value == 3;
                }
                protected_faces[k] = (uint8_t)original;
            }
        }
        int status = CloseupAlign_propose(arena,xyz,p->vertices,triangles,p->faces,
                                          seed,arms,protected_faces,options,candidate,&report);
        if (status < 0 || report.before.invalid_evidence_faces || report.after.invalid_evidence_faces) {
            fprintf(stderr,"ERROR: physical alignment component %zu (first face %d) refused: %d, invalid evidence %zu\n",
                    c,faces[p->face_begin],status,report.before.invalid_evidence_faces+report.after.invalid_evidence_faces);
            Arena_restore(arena,mark); return -1;
        }
        const double weight = CLOSEUP_FIBER_DIRECTION_WEIGHT;
        double before = report.before.sd_mean*report.before.area + weight*report.before.direction_energy;
        double after = report.after.sd_mean*report.after.area + weight*report.after.direction_energy;
        int reference_ok = isfinite(before) && isfinite(after) && after <= before+1e-8;
        /* Adaptive solve weights and the fixed audit objective are distinct.
         * An otherwise useful proposal may fail this existing source contract.
         * Retain its exact original UV, with the refusal visible in the ledger. */
        if (!reference_ok) {
            detail->reference_objective_refusals++;
            memcpy(candidate,seed,2*p->vertices*sizeof *candidate);
            report.after = report.before;
            status = CLOSEUP_ALIGN_UNCHANGED;
        }
        for (size_t k = 0; k < p->vertices; k++) {
            size_t v = (size_t)vertices[p->vertex_begin+k];
            output[2*v] = candidate[2*k]; output[2*v+1] = candidate[2*k+1];
        }
        detail->proposed += status == CLOSEUP_ALIGN_PROPOSED;
        detail->unchanged += status == CLOSEUP_ALIGN_UNCHANGED;
        detail->unknown += status == CLOSEUP_ALIGN_NO_EVIDENCE;
        detail->trials += report.trials;
        for (size_t k = 0; k < report.trials; k++) {
            stats->iterations_run += report.trial[k].iterations_run;
            stats->accepted_steps += report.trial[k].accepted_steps;
        }
        detail->area += report.after.area;
        detail->measured_area += report.after.measured_area;
        detail->confidence_mass += report.after.confidence_mass;
        detail->bad10_area_before += report.before.bad10_area;
        detail->bad10_area_after += report.after.bad10_area;
        detail->bad25_area_before += report.before.bad25_area;
        detail->bad25_area_after += report.after.bad25_area;
        detail->protected_area += report.after.protected_area;
        detail->protected_bad10_area_before += report.before.protected_bad10_area;
        detail->protected_bad10_area_after += report.after.protected_bad10_area;
        detail->protected_bad25_area_before += report.before.protected_bad25_area;
        detail->protected_bad25_area_after += report.after.protected_bad25_area;
        detail->min_sigma = fmin(detail->min_sigma,report.after.min_sigma);
        detail->max_sigma = fmax(detail->max_sigma,report.after.max_sigma);
        stats->energy_before += report.before.sd_mean*report.before.area;
        stats->energy_after += report.after.sd_mean*report.after.area;
        stats->direction_energy_before += weight*report.before.direction_energy;
        stats->direction_energy_after += weight*report.after.direction_energy;
        stats->direction_faces += report.after.measured_faces;
        stats->min_det_before = fmin(stats->min_det_before,report.before.min_det);
        stats->min_det_after = fmin(stats->min_det_after,report.after.min_det);
        stats->flips_before += report.before.inverted_faces;
        stats->flips_after += report.after.inverted_faces;
        if (report.after.confidence_mass > 0) {
            double a = report.before.fiber_rms_degrees/57.2957795130823208768;
            double b = report.after.fiber_rms_degrees/57.2957795130823208768;
            total_angle_before += report.before.confidence_mass*a*a;
            total_angle_after += report.after.confidence_mass*b*b;
        }
        if (ledger) {
            char rms_before[64], rms_after[64];
            ic_align_json_number(rms_before,report.before.fiber_rms_degrees);
            ic_align_json_number(rms_after,report.after.fiber_rms_degrees);
            if (fprintf(ledger,"{\"component\":%zu,\"first_source_face\":%d,\"vertices\":%zu,\"faces\":%zu,"
                        "\"status\":%d,\"trials\":%zu,\"selected_seed\":%d,\"selected_direction_weight\":%.17g,"
                        "\"reference_objective_accepted\":%s,\"rms_before\":%s,\"rms_after\":%s}\n",
                        c,faces[p->face_begin],p->vertices,p->faces,status,report.trials,report.selected_seed,
                        report.selected_direction_weight,reference_ok?"true":"false",rms_before,rms_after) < 0) {
                Arena_restore(arena,mark); return -1;
            }
        }
        if (options->slim.verbose) fprintf(stderr,"[ink_closeup] physical alignment component %zu/%zu: %zu faces, status %d, RMS %.8g -> %.8g\n",
                c+1,nc,p->faces,status,report.before.fiber_rms_degrees,report.after.fiber_rms_degrees);
        Arena_restore(arena,mark);
    }
    stats->objective_before = stats->energy_before+stats->direction_energy_before;
    stats->objective_after = stats->energy_after+stats->direction_energy_after;
    stats->direction_area_fraction = detail->area > 0 ? detail->measured_area/detail->area : 0;
    stats->direction_angle_before = detail->confidence_mass > 0 ? total_angle_before/detail->confidence_mass : NAN;
    stats->direction_angle_after = detail->confidence_mass > 0 ? total_angle_after/detail->confidence_mass : NAN;
    if (!isfinite(stats->objective_before) || !isfinite(stats->objective_after) ||
        stats->objective_after > stats->objective_before+1e-8 ||
        stats->energy_after > stats->energy_before+1e-8 || stats->flips_after) return -1;
    return 0;
}

/* UV and summary outputs commit together after every component succeeds.
 * The optional JSONL ledger is diagnostic and may record an incomplete attempt. */
static int ic_reparameterize_physical(const MeshBinData *mesh,
                                      const SlimRefineDirection *directions,
                                      const uint8_t *attributes,
                                      const CloseupAlignOpts *options, double *uv,
                                      SlimRefineStats *stats, IcPhysicalAlignStats *detail,
                                      FILE *ledger)
{
    if (!mesh || !options || !uv || !stats || !detail || !mesh->verts || !mesh->faces ||
        (!mesh->uv && !mesh->uv64) || mesh->nv < 3 || !mesh->nf ||
        mesh->nv > (size_t)INT_MAX/2 || mesh->nf > (size_t)INT_MAX/3 ||
        mesh->nv > SIZE_MAX/(8*sizeof(double)) || mesh->nf > SIZE_MAX/sizeof(SlimRefineDirection)) return -1;
    Arena_T arena = Arena_new();
    if (!arena) return -1;
    volatile int rc = -1;
    double started = ves_clock_sec();
    TRY {
        SlimRefineStats measured = {0};
        IcPhysicalAlignStats information = {0};
        double *candidate = ARENA_ALLOC(arena,2*mesh->nv*sizeof *candidate);
        rc = ic_align_components(arena,mesh,directions,attributes,options,candidate,&measured,&information,ledger);
        if (!rc) {
            measured.total_seconds = ves_clock_sec()-started;
            memcpy(uv,candidate,2*mesh->nv*sizeof *uv);
            *stats = measured; *detail = information;
        }
    } EXCEPT(Arena_Failed) {
        fprintf(stderr,"ERROR: physical alignment allocation failed; original surface retained\n");
        rc = -1;
    } FINALLY { Arena_dispose(&arena); } END_TRY;
    return rc;
}

static void ic_physical_alignment_report(FILE *fp, const IcPhysicalAlignStats *s)
{
    fprintf(fp," \"physical_alignment\": {\"schema\":\"closeup-physical-align-v1\","
            "\"component_scope\":\"all_incident_faces\",\"protected_faces\":\"all_three_DATA_or_adopted_vertices\","
            "\"boundary_free\":true,\"component_centroids_preserved\":true,"
            "\"components\":%zu,\"proposed\":%zu,\"unchanged\":%zu,\"unknown\":%zu,"
            "\"orphan_vertices_preserved\":%zu,\"solver_trials\":%zu,\"reference_objective_refusals\":%zu,"
            "\"area\":%.17g,\"measured_area\":%.17g,\"confidence_mass\":%.17g,"
            "\"bad10_area_before\":%.17g,\"bad10_area_after\":%.17g,"
            "\"bad25_area_before\":%.17g,\"bad25_area_after\":%.17g,"
            "\"protected_area\":%.17g,\"protected_bad10_area_before\":%.17g,\"protected_bad10_area_after\":%.17g,"
            "\"protected_bad25_area_before\":%.17g,\"protected_bad25_area_after\":%.17g,"
            "\"min_sigma\":%.17g,\"max_sigma\":%.17g},\n",
            s->components,s->proposed,s->unchanged,s->unknown,s->orphans,s->trials,
            s->reference_objective_refusals,s->area,s->measured_area,s->confidence_mass,
            s->bad10_area_before,s->bad10_area_after,s->bad25_area_before,s->bad25_area_after,
            s->protected_area,s->protected_bad10_area_before,s->protected_bad10_area_after,
            s->protected_bad25_area_before,s->protected_bad25_area_after,
            s->min_sigma,s->max_sigma);
}
