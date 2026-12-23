static int agj_batch_charts_equal(const AsmRun *a, const AgjSurface *sa, const AsmRun *b, const AgjSurface *sb, size_t n_source)
{
    if (a->n_charts != b->n_charts) return 0;
    for (size_t c = n_source; c < a->n_charts; c++) {
        const AsmChart *x = a->charts+c, *y = b->charts+c;
        if (x->nv != y->nv || x->nf != y->nf || x->id != y->id || x->cube != y->cube ||
            x->comp != y->comp || x->parent != y->parent || x->component != y->component ||
            x->placed != y->placed || x->placement_state != y->placement_state ||
            x->placement_group != y->placement_group || x->placement_parent != y->placement_parent ||
            memcmp(&x->area3d,&y->area3d,sizeof x->area3d) || memcmp(x->centroid,y->centroid,sizeof x->centroid) ||
            memcmp(x->xyz,y->xyz,3*x->nv*sizeof *x->xyz) || memcmp(x->nrm,y->nrm,3*x->nv*sizeof *x->nrm) ||
            memcmp(x->uv,y->uv,2*x->nv*sizeof *x->uv) || memcmp(x->placed_uv,y->placed_uv,2*x->nv*sizeof *x->placed_uv) ||
            memcmp(x->faces,y->faces,3*x->nf*sizeof *x->faces) || memcmp(x->boundary,y->boundary,x->nv) ||
            sa[c-n_source].kind != sb[c-n_source].kind || memcmp(sa[c-n_source].vown,sb[c-n_source].vown,x->nv*sizeof(int32_t))) return 0;
    }
    return 1;
}

static int agj_selftest_batch(void)
{
    int fails = 0;
    for (int kind = 1; kind <= 3; kind++) {
        AsmRun old, newer; memset(&old,0,sizeof old); memset(&newer,0,sizeof newer);
        old.arena = Arena_new_sized(65536); newer.arena = Arena_new_sized(65536);
        AsmChart source; memset(&source,0,sizeof source);
        for (int k = 0; k < 4; k++) { AsmRun_push_chart(&old,&source); AsmRun_push_chart(&newer,&source); }
        AlfBatch batch; memset(&batch,0,sizeof batch);
        AlfOut joined; memset(&joined,0,sizeof joined);
        AgjSurface *so = NULL, *sn = NULL; size_t no = 0, nn = 0;
        int32_t groups[4] = {2,0,1,-1};
        const size_t counts[5] = {5,7,4,1,0}, triangles[5] = {2,4,1,0,0};
        const int32_t owners[17] = {0,0,0,0,0, 1,1,1,2,2,2,3, 1,1,1,1, 1};
        const int32_t faces[21] = {0,2,3,3,2,4, 0,1,2,3,4,5,0,3,6,6,3,4, 2,1,0};
        size_t at_v = 0, at_f = 0;
        if (alf_batch_init(&batch,5) || alf_reserve(&joined,17,7)) fails++;
        for (size_t k = 0; k < 5 && !fails; k++) {
            AlfOut part; memset(&part,0,sizeof part);
            if (alf_reserve(&part,counts[k],triangles[k])) { fails++; break; }
            part.nv = counts[k]; part.nf = triangles[k];
            for (size_t v = 0; v < part.nv; v++) {
                size_t w = at_v+v;
                part.xyz[3*v] = (float)(w%3); part.xyz[3*v+1] = (float)(w/3); part.xyz[3*v+2] = (float)(w*w)*0.01f;
                part.uv[2*v] = 1e12+(double)w*0.125; part.uv[2*v+1] = w ? (double)w*0.25 : -0.0;
                part.chart[v] = owners[w];
                memcpy(joined.xyz+3*w,part.xyz+3*v,3*sizeof(float));
                memcpy(joined.uv+2*w,part.uv+2*v,2*sizeof(double)); joined.chart[w] = part.chart[v];
            }
            for (size_t t = 0; t < 3*part.nf; t++) { part.faces[t] = faces[3*at_f+t]; joined.faces[3*at_f+t] = (int32_t)at_v+part.faces[t]; }
            at_v += part.nv; at_f += part.nf;
            alf_batch_take(&batch,k,&part);
            if (part.xyz || part.uv || part.faces || part.chart || part.nv || part.nf) fails++;
            if (batch.parts[k].cap_v != counts[k] || batch.parts[k].cap_f != triangles[k]) fails++;
        }
        joined.nv = at_v; joined.nf = at_f;
        if (!fails) {
            float *original_xyz = batch.parts[0].xyz; double *original_uv = batch.parts[0].uv;
            int32_t *original_faces = batch.parts[0].faces, *original_owners = batch.parts[0].chart;
            /* Invalid inputs fail before adding charts or taking allocations. */
            for (int bad = 0; bad < 3; bad++) {
                if (bad == 0) batch.parts[0].faces[0] = 5;
                if (bad == 1) groups[0] = 4;
                if (bad == 2) batch.parts[0].nv = (size_t)INT32_MAX+1;
                if (agj_push_batch(&newer,&batch,groups,4,kind,&sn,&nn,4) == 0 || newer.n_charts != 4 || nn || batch.parts[0].xyz != original_xyz) fails++;
                batch.parts[0].faces[0] = 0; groups[0] = 2; batch.parts[0].nv = 5;
            }
            if (agj_push_surface(&old,&joined,groups,4,kind,&so,&no,4) ||
                agj_push_batch(&newer,&batch,groups,4,kind,&sn,&nn,4) || no != nn ||
                !agj_batch_charts_equal(&old,so,&newer,sn,4)) fails++;
            if (nn != 3) fails++;
            else {
                AsmChart *adopted = newer.charts+6;
                if (adopted->xyz != original_xyz || adopted->placed_uv != original_uv || adopted->faces != original_faces ||
                    sn[2].vown != original_owners || sn[2].owned_xyz != original_xyz || sn[2].owned_uv != original_uv ||
                    sn[2].owned_faces != original_faces || sn[0].owned_xyz || sn[1].owned_xyz) fails++;
                /* Later edits may replace the chart's field. The sidecar still
                 * frees the original owned buffer, never the new arena field. */
                adopted->placed_uv = ARENA_ALLOC(newer.arena,2*adopted->nv*sizeof(double));
            }
            for (size_t k = 0; k < batch.n; k++) if (batch.parts[k].xyz || batch.parts[k].uv || batch.parts[k].faces || batch.parts[k].chart) fails++;
            AlfBatch empty; memset(&empty,0,sizeof empty);
            size_t before = newer.n_charts;
            if (agj_push_batch(&newer,&empty,groups,4,kind,&sn,&nn,4) || newer.n_charts != before) fails++;
        }
        for (size_t k = 0; k < no; k++) agj_surface_release(so+k);
        for (size_t k = 0; k < nn; k++) agj_surface_release(sn+k);
        free(so); free(sn); alf_batch_free(&batch); alf_out_free(&joined);
        Arena_dispose(&old.arena); Arena_dispose(&newer.arena);
    }
    /* Representation is per chart: a round's combined count may exceed the
     * old int32 aggregate ceiling, but an individual chart still may not. */
    size_t a = (size_t)INT32_MAX-2, b = (size_t)INT32_MAX-3;
    if (agj_piece_count_add(&a,2) || agj_piece_count_add(&b,3) || a+b <= (size_t)INT32_MAX || agj_piece_count_add(&a,1) == 0) fails++;
    fprintf(stderr,"[grow join selftest] batched surface handoff: exact legacy fields/order, buffer adoption, mixed owners, orphan retention, invalid input and lifetime; %d failure(s)\n",fails);
    return fails;
}

/* (gw5) The membranes' hand-off: agj_membrane_batch + agj_push_batch make exactly the charts the old round concatenation +
 * agj_push_surface made (the loop below is agj_solid_round's, verbatim), a group without faces skipped as before and left to
 * its owner, the parts with faces taken whole (adopted where one group owns them). */
static int agj_membranes_concat_ref(const AlfOut *mems, size_t n_pieces, AlfOut *mem_out)
{
    for (size_t p = 0; p < n_pieces; p++) {
        const AlfOut *o = mems+p; if (!o->nf) continue;
        if (alf_reserve(mem_out, o->nv, o->nf)) return -1;
        for (size_t v = 0; v < o->nv; v++) {
            size_t w = mem_out->nv+v;
            for (int d = 0; d < 3; d++) mem_out->xyz[3*w+(size_t)d] = o->xyz[3*v+(size_t)d];
            mem_out->uv[2*w] = o->uv[2*v]; mem_out->uv[2*w+1] = o->uv[2*v+1]; mem_out->chart[w] = o->chart[v];
        }
        for (size_t q = 0; q < 3*o->nf; q++) mem_out->faces[3*mem_out->nf+q] = (int32_t)mem_out->nv+o->faces[q];
        mem_out->nv += o->nv; mem_out->nf += o->nf;
    }
    return 0;
}

static int agj_selftest_membrane_batch(void)
{
    int fails = 0;
    /* five groups' membranes: 0 and 3 with faces (3 with a vertex of another group, which costs its face), 1 vertices without
     * faces (skipped, as the concatenation skipped it, although its vertices belong to group 0's piece), 2 empty, 4 faces */
    enum { NG = 5, NS = 6 };
    const size_t nv[NG] = {4, 3, 0, 5, 3}, nf[NG] = {2, 0, 0, 3, 1};
    const int32_t owner[NG][5] = {{0,0,1,1,0}, {0,1,1,0,0}, {0}, {2,2,3,2,4}, {5,5,5,0,0}};
    const int32_t faces[NG][9] = {{0,1,2, 2,1,3}, {0}, {0}, {0,1,2, 2,1,4, 1,3,2}, {0,1,2}};
    int32_t groups[NS] = {0, 0, 1, 1, 3, 2};          /* source chart -> its group's piece */
    AlfOut mems[NG], keep[NG]; memset(mems, 0, sizeof mems); memset(keep, 0, sizeof keep);
    for (size_t g = 0; g < NG && !fails; g++) {
        if ((nv[g] || nf[g]) && alf_reserve(mems+g, nv[g], nf[g])) { fails++; break; }
        mems[g].nv = nv[g]; mems[g].nf = nf[g];
        for (size_t v = 0; v < nv[g]; v++) {
            mems[g].xyz[3*v] = (float)g; mems[g].xyz[3*v+1] = (float)v*0.5f; mems[g].xyz[3*v+2] = (float)(g*v)*0.25f;
            mems[g].uv[2*v] = 1e11+(double)(10*g+v)*0.125; mems[g].uv[2*v+1] = -(double)v*0.375; mems[g].chart[v] = owner[g][v];
        }
        for (size_t t = 0; t < 3*nf[g]; t++) mems[g].faces[t] = faces[g][t];
    }
    AsmRun old, newer; memset(&old, 0, sizeof old); memset(&newer, 0, sizeof newer);
    old.arena = Arena_new_sized(65536); newer.arena = Arena_new_sized(65536);
    AsmChart source; memset(&source, 0, sizeof source);
    for (int k = 0; k < NS; k++) { AsmRun_push_chart(&old, &source); AsmRun_push_chart(&newer, &source); }
    AlfOut joined; memset(&joined, 0, sizeof joined); AlfBatch batch; memset(&batch, 0, sizeof batch);
    AgjSurface *so = NULL, *sn = NULL; size_t no = 0, nn = 0;
    if (!fails) {
        memcpy(keep, mems, sizeof mems);               /* the untaken part's pointer (a taken part may move: alf_out_trim) */
        if (agj_membranes_concat_ref(mems, NG, &joined) || agj_membrane_batch(mems, NG, &batch)) fails++;
        else {
            /* the parts with faces, in group order, taken whole (groups 0, 3, 4: told apart by their counts and owners) */
            if (batch.n != 3 || batch.parts[0].nv != nv[0] || batch.parts[0].nf != nf[0] || batch.parts[1].nv != nv[3] ||
                batch.parts[1].nf != nf[3] || batch.parts[2].nv != nv[4] || batch.parts[2].nf != nf[4] ||
                batch.parts[1].chart[4] != owner[3][4] || batch.parts[2].chart[0] != owner[4][0]) fails++;
            if (mems[0].xyz || mems[0].nv || mems[3].xyz || mems[4].xyz || mems[1].xyz != keep[1].xyz || mems[1].nv != 3) fails++;
            if (agj_push_surface(&old, &joined, groups, 4, 3, &so, &no, NS) ||
                agj_push_batch(&newer, &batch, groups, 4, 3, &sn, &nn, NS) || no != nn || !nn ||
                !agj_batch_charts_equal(&old, so, &newer, sn, NS)) fails++;
        }
    }
    for (size_t k = 0; k < no; k++) agj_surface_release(so+k);
    for (size_t k = 0; k < nn; k++) agj_surface_release(sn+k);
    free(so); free(sn); alf_batch_free(&batch); alf_out_free(&joined);
    for (size_t g = 0; g < NG; g++) alf_out_free(mems+g);
    Arena_dispose(&old.arena); Arena_dispose(&newer.arena);
    fprintf(stderr, "[grow join selftest] (gw5) SOLID membranes handed over one part a group: the old round concatenation's charts exactly, "
                    "a group without faces skipped and kept; %d failure(s)\n", fails);
    return fails;
}
