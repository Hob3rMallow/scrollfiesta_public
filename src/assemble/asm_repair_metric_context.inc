/* Read-only evidence for an endpoint refused by the whole-field check.
 * Exterior face IDs refer to the original chart's unchanged face order. */
typedef struct AmrExteriorTrace {
    AgpContacts contacts;
    FILE *csv;
    uint8_t *charts;
    int okay;
} AmrExteriorTrace;

static void amr_exterior_trace(void *context, size_t a, size_t b, double area)
{
    AmrExteriorTrace *s = context; const AsmField *f = s->contacts.field;
    agp_contacts(&s->contacts,a,b,area);
    size_t original = s->contacts.original[a];
    int32_t ca = f->face_chart[original], cb = f->face_chart[b]; s->charts[cb] = 1;
    double tri[2][6]; size_t faces[2] = {original,b};
    for (int side = 0; side < 2; side++) for (int k = 0; k < 3; k++) for (int d = 0; d < 2; d++)
        tri[side][2*k+d] = f->uv[2*(size_t)f->faces[3*faces[side]+k]+d];
    double old=AsmContacts_pair_faces(f->contacts,f->uv,original,b,NULL,NULL);
    s->okay &= fprintf(s->csv,"%d,%zu,%d,%zu,%.17g,%.17g",ca,original-f->face_offset[ca],cb,b-f->face_offset[cb],old,area) >= 0;
    for (int k = 0; k < 6; k++) s->okay &= fprintf(s->csv,",%.17g",tri[1][k]) >= 0;
    for (int k = 0; k < 3; k++) for (int d = 0; d < 3; d++)
        s->okay &= fprintf(s->csv,",%.9g",f->xyz[3*(size_t)f->faces[3*b+k]+d]) >= 0;
    s->okay &= fprintf(s->csv,"\n") >= 0;
}

static int amr_context_trace(const AsmField *f, size_t chart, uint8_t *selected, const char *dir)
{
    const AsmRun *run = f->run; char path[2048]; int okay = 1; selected[chart] = 1;
    snprintf(path,sizeof path,"%s/candidate_relations.csv",dir); FILE *csv = fopen(path,"wb"); if (!csv) return 0;
    okay &= fprintf(csv,"relation,chart_a,chart_b,flags,continuity,correspondences,seam_length,source_mean_gap,source_normal_gap,original_fit_rms,field_complete,required,observations,mass,parent_field_rms,parent_field_pass\n") >= 0;
    for (size_t i = 0; i < run->n_rels && okay; i++) {
        const AsmRelation *r = run->rels+i; if ((size_t)r->a != chart && (size_t)r->b != chart) continue;
        if ((size_t)r->a < run->n_charts) selected[r->a] = 1;
        if ((size_t)r->b < run->n_charts) selected[r->b] = 1;
        AsmSeamMeasure m = {0}; m.rms = INFINITY; int complete = 0, required = 0;
        for (size_t k = 0; k < f->n_seams; k++) if (f->seams[k].relation == i) {
            AsmField_seam(f,k,f->uv,&m); complete = f->seams[k].complete; required = f->seams[k].required; break;
        }
        okay &= fprintf(csv,"%zu,%d,%d,%u,%u,%d,%.17g,%.17g,%.17g,%.17g,%d,%d,%zu,%.17g,%.17g,%d\n",
            i,r->a,r->b,r->flags,r->continuity,r->corr_count,r->seam_len,r->mean_gap,r->normal_gap,r->rms,
            complete,required,m.observations,m.mass,m.rms,m.pass) >= 0;
    }
    if (fclose(csv)) okay = 0;
    snprintf(path,sizeof path,"%s/candidate_layers.csv",dir); csv = fopen(path,"wb"); if (!csv) return 0;
    okay &= fprintf(csv,"layer_pair,chart_a,chart_b,count,side,distance,crossing_order,normal_sign,hits\n") >= 0;
    for (size_t i = 0; i < run->n_layers && okay; i++) {
        const AsmLayerPair *p = run->layers+i; if ((size_t)p->a != chart && (size_t)p->b != chart) continue;
        if ((size_t)p->a < run->n_charts) selected[p->a] = 1;
        if ((size_t)p->b < run->n_charts) selected[p->b] = 1;
        okay &= fprintf(csv,"%zu,%d,%d,%d,%d,%.17g,%d,%d,%d\n",i,p->a,p->b,p->count,p->side,p->d_median,p->k,p->nsign,p->hit_count) >= 0;
    }
    if (fclose(csv)) okay = 0;
    snprintf(path,sizeof path,"%s/candidate_context_charts.csv",dir); csv = fopen(path,"wb"); if (!csv) return 0;
    okay &= fprintf(csv,"chart,cube,component,flags,registered,placement_group,placement_state,placement_parent,placement_support,placement_rms,faces,source_area,source_0,source_1,source_2,uv_min_u,uv_min_v,uv_max_u,uv_max_v\n") >= 0;
    for (size_t c = 0; c < run->n_charts && okay; c++) if (selected[c]) {
        const AsmChart *ch = run->charts+c; double lo[2] = {INFINITY,INFINITY}, hi[2] = {-INFINITY,-INFINITY};
        if (f->vertex_offset[c] != SIZE_MAX) for (size_t v = 0; v < ch->nv; v++) for (int d = 0; d < 2; d++) {
            double x = f->uv[2*(f->vertex_offset[c]+v)+d]; lo[d] = fmin(lo[d],x); hi[d] = fmax(hi[d],x);
        }
        okay &= fprintf(csv,"%zu,%d,%d,%u,%d,%d,%d,%d,%zu,%.17g,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
            c,ch->cube,ch->component,ch->flags,AsmChart_registered(ch),ch->placement_group,ch->placement_state,
            ch->placement_parent,ch->placement_support,ch->placement_rms,ch->nf,ch->area3d,
            ch->centroid[0],ch->centroid[1],ch->centroid[2],lo[0],lo[1],hi[0],hi[1]) >= 0;
    }
    if (fclose(csv)) okay = 0;
    return okay;
}
