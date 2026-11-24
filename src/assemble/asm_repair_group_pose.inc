/* Move a complete passing source component by one proper rigid transform.
 * The fit has three pose degrees of freedom, irrespective of face count.
 * Original faces, all passing seams and all incumbent contacts are checked
 * before any coordinates are copied back. This is an isolated diagnostic. */
typedef struct AgpResult {
    size_t charts,faces,field_faces,fit_rows,passing_before,passing_after;
    size_t local_pairs,external_pairs,contact_regressions;
    double initial_rms,final_rms,angle,translation,seconds;
    double overlap_before,overlap_after,repair_seconds;
    size_t pairs_before;
    size_t halo_charts;
    size_t context_charts,context_faces;
    size_t workspace_estimate,workspace_observed,workspace_budget;
    int kept,expired;
    const char *reason;
} AgpResult;

typedef struct AgpPose {
    double origin[2],center[2],target[2],cosine,sine;
    size_t rows;
} AgpPose;

/* Deferred boundaries that already pass are part of the component. Give
 * them the same solver protection as the final acceptance check. */
static void agp_protect_passing(AsmField *f,const double *before)
{
    for(size_t i=0;i<f->n_seams;i++){
        AsmSeamMeasure m;AsmField_seam(f,i,before,&m);if(!m.pass)continue;
        AsmFieldSeam *s=f->seams+i;s->required=1;
        for(size_t k=0;k<s->count;k++)f->witness[s->first+k].required=1;
    }
}

static int agp_fit(const AsmField *f,const uint8_t *core,const uint8_t *anchor,AgpPose *pose)
{
    memset(pose,0,sizeof *pose);size_t first=SIZE_MAX;
    for(size_t c=0;c<f->run->n_charts;c++)if(core[c]){first=f->vertex_offset[c];break;}
    if(first==SIZE_MAX)return 0;
    memcpy(pose->origin,f->uv+2*first,sizeof pose->origin);
    double mass=0,cosine=0,sine=0;
    for(int pass=0;pass<2;pass++)for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *s=f->seams+i;
        if(!s->required || !s->complete || core[s->a]==core[s->b] ||
           !anchor[core[s->a]?s->b:s->a])continue;
        for(size_t k=0;k<s->count;k++)for(int d=0;d<2;d++){
            const AsmWitness *w=f->witness+s->first+k;if(!w->valid)return 0;
            double a[2]={0},b[2]={0},own=0;
            for(int q=0;q<4;q++){
                size_t v=(size_t)w->vertex[d][q];double coefficient=w->coefficient[d][q];
                int moving=core[f->vertex_chart[v]];if(moving)own+=coefficient;
                for(int axis=0;axis<2;axis++){
                    double x=f->uv[2*v+axis]-pose->origin[axis];
                    if(moving)a[axis]+=coefficient*x;else b[axis]-=coefficient*x;
                }
            }
            if(fabs(fabs(own)-1)>1e-8)return 0;
            double weight=.5*w->weight;
            if(!(weight>0) || !isfinite(weight))return 0;
            for(int axis=0;axis<2;axis++){a[axis]/=own;b[axis]/=own;}
            if(!pass){
                mass+=weight;pose->rows++;
                for(int axis=0;axis<2;axis++){pose->center[axis]+=weight*a[axis];pose->target[axis]+=weight*b[axis];}
            }else{
                for(int axis=0;axis<2;axis++){a[axis]-=pose->center[axis]/mass;b[axis]-=pose->target[axis]/mass;}
                cosine+=weight*(a[0]*b[0]+a[1]*b[1]);sine+=weight*(a[0]*b[1]-a[1]*b[0]);
            }
        }
    }
    double length=hypot(cosine,sine);
    if(!(mass>0) || !isfinite(mass) || !(length>0) || !isfinite(length))return 0;
    pose->cosine=cosine/length;pose->sine=sine/length;
    for(int axis=0;axis<2;axis++){pose->center[axis]/=mass;pose->target[axis]/=mass;}
    return 1;
}

static void agp_apply(AsmField *f,const uint8_t *core,const AgpPose *pose)
{
    for(size_t c=0;c<f->run->n_charts;c++)if(core[c]){
        size_t first=f->vertex_offset[c];
        for(size_t k=0;k<f->run->charts[c].nv;k++){
            size_t v=first+k;
            double x=(f->uv[2*v]-pose->origin[0])-pose->center[0];
            double y=(f->uv[2*v+1]-pose->origin[1])-pose->center[1];
            f->uv[2*v]=pose->origin[0]+(pose->cosine*x-pose->sine*y+pose->target[0]);
            f->uv[2*v+1]=pose->origin[1]+(pose->sine*x+pose->cosine*y+pose->target[1]);
        }
    }
}

typedef struct AgpContacts {
    const AsmField *field;
    const double *before;
    const size_t *original;
    size_t regressions;
} AgpContacts;

static void agp_contacts(void *context,size_t a,size_t b,double area)
{
    AgpContacts *p=context;
    size_t face[2]={p->original?p->original[a]:a,b};
    double old=AsmContacts_pair_faces(p->field->contacts,p->before,face[0],face[1],NULL,NULL);
    if(!(old>0) || area>old+1e-9*fmax(1,old))p->regressions++;
}

typedef struct AgpHalo {const AsmField *parent;uint8_t *member;size_t added;} AgpHalo;
static void agp_halo_contact(void *context,size_t a,size_t b,double area)
{
    AgpHalo *h=context;size_t chart=(size_t)h->parent->face_chart[b];(void)a;(void)area;
    if(!h->member[chart]){h->member[chart]=1;h->added++;}
}

/* Pose first, then query the unchanged complete sheet for collision owners.
 * Source adjacency alone does not contain every obstacle at the new pose. */
static int agp_collision_halo(Arena_T arena,AsmField *parent,AsmField **local,
                              const uint8_t *core,uint8_t *member,double **before,
                              const AsmRepairOpts *opts,AgpResult *out)
{
    AsmField *f=*local;size_t *query=ARENA_ALLOC(arena,out->faces*sizeof *query);
    app_faces(f,core,query);uint8_t *exclude=ARENA_CALLOC(arena,parent->nf,1);
    for(size_t c=0;c<parent->run->n_charts;c++)if(member[c] && parent->face_offset[c]!=SIZE_MAX)
        memset(exclude+parent->face_offset[c],1,parent->run->charts[c].nf);
    AgpHalo halo={parent,member,0};AsmContactStats contacts={0};
    if((!f->contacts && AsmField_build_contacts(f)) || AsmContacts_probe_mesh_prepared(parent->contacts,f->contacts,f->uv,out->faces,query,exclude,agp_halo_contact,&halo,&contacts))return 0;
    out->halo_charts=halo.added;if(!halo.added)return 1;
    size_t faces=0;for(size_t c=0;c<parent->run->n_charts;c++)if(member[c])faces+=parent->run->charts[c].nf;
    if(faces>opts->patch_field_faces || apr_expired(opts) ||
       !apr_workspace_check(opts,apr_member_workspace(parent->run,member)))return 0;
    AsmField *next=AsmField_new_local(arena,parent->run,member,parent);if(!next)return 0;
    double *reference=ARENA_ALLOC(arena,2*next->nv*sizeof *reference);memcpy(reference,next->uv,2*next->nv*sizeof *reference);
    for(size_t c=0;c<parent->run->n_charts;c++)if(core[c])
        memcpy(next->uv+2*next->vertex_offset[c],f->uv+2*f->vertex_offset[c],2*parent->run->charts[c].nv*sizeof(double));
    *local=next;*before=reference;out->field_faces=faces;return 1;
}

/* A valid connection can require motion on both sides. Free the measured
 * cavity owners and their passing-source neighbours in the anchor piece;
 * retain a fixed exterior source ring and one unchanged chart as the gauge.
 * Neither atlas proximity alone nor a rejected source edge expands motion. */
static int agp_joint_context(Arena_T arena,AsmField *parent,AsmField **local,
                             uint8_t *core,const uint8_t *anchor,uint8_t *member,uint8_t *fixed,
                             double **before,const AsmRepairOpts *opts,AgpResult *out)
{
    const AsmRun *run=parent->run;size_t nc=run->n_charts,gauge=SIZE_MAX;
    uint8_t *moving=ARENA_ALLOC(arena,nc),*seed=ARENA_ALLOC(arena,nc);
    uint8_t *included=ARENA_ALLOC(arena,nc);memcpy(moving,core,nc);memcpy(included,member,nc);
    for(size_t c=0;c<nc;c++)if(anchor[c]){
        if(gauge==SIZE_MAX || run->charts[c].area3d>run->charts[gauge].area3d)gauge=c;
        if(member[c] && !(opts->fixed_charts && opts->fixed_charts[c]))moving[c]=1;
    }
    if(gauge==SIZE_MAX)return 0;
    moving[gauge]=0;memcpy(seed,moving,nc);
    for(size_t i=0;i<parent->n_seams;i++){
        const AsmFieldSeam *s=parent->seams+i;AsmSeamMeasure m;AsmField_seam(parent,i,parent->uv,&m);
        if(!m.pass)continue;
        for(int d=0;d<2;d++){
            size_t a=(size_t)(d?s->b:s->a),b=(size_t)(d?s->a:s->b);
            if(seed[a] && anchor[b] && b!=gauge && !(opts->fixed_charts && opts->fixed_charts[b]))moving[b]=1;
        }
    }
    size_t added=0,extra_faces=0;
    for(size_t c=0;c<nc;c++)if(moving[c]){
        included[c]=1;if(!core[c]){added++;extra_faces+=run->charts[c].nf;}
    }
    if(!added)return 1;
    for(size_t i=0;i<parent->n_seams;i++){
        const AsmFieldSeam *s=parent->seams+i;
        if(!s->complete || (!moving[s->a] && !moving[s->b]))continue;
        AsmSeamMeasure m;AsmField_seam(parent,i,parent->uv,&m);
        if(m.pass || s->required)included[s->a]=included[s->b]=1;
    }
    size_t faces=0;for(size_t c=0;c<nc;c++)if(included[c])faces+=run->charts[c].nf;
    if(out->faces>opts->patch_faces || extra_faces>opts->patch_faces-out->faces ||
       faces>opts->patch_field_faces || apr_expired(opts) ||
       !apr_workspace_check(opts,apr_member_workspace(run,included)))return 0;
    AsmField *next=AsmField_new_local(arena,run,included,parent);if(!next)return 0;
    double *reference=ARENA_ALLOC(arena,2*next->nv*sizeof *reference);memcpy(reference,next->uv,2*next->nv*sizeof *reference);
    for(size_t c=0;c<nc;c++)if(core[c])
        memcpy(next->uv+2*next->vertex_offset[c],(*local)->uv+2*(*local)->vertex_offset[c],2*run->charts[c].nv*sizeof(double));
    memcpy(core,moving,nc);memcpy(member,included,nc);
    for(size_t c=0;c<nc;c++)fixed[c]=(uint8_t)!core[c];
    out->context_charts=added;out->context_faces=extra_faces;out->charts+=added;out->faces+=extra_faces;out->field_faces=faces;
    *local=next;*before=reference;
    fprintf(stderr,"[component context] %zu anchor charts freed, %zu total moving faces, fixed gauge %zu\n",added,out->faces,gauge);
    return apr_workspace_check(opts,0);
}

typedef struct AgpEndpoint {const AsmField *field;const double *before;FILE *csv;int okay;} AgpEndpoint;
static void agp_endpoint_contact(void *context,size_t a,size_t b,double area)
{
    AgpEndpoint *s=context;const AsmField *f=s->field;int32_t ca=f->face_chart[a],cb=f->face_chart[b];
    double old=AsmContacts_pair_faces(f->contacts,s->before,a,b,NULL,NULL);
    s->okay &= fprintf(s->csv,"%d,%zu,%d,%zu,%.17g,%.17g\n",ca,a-f->face_offset[ca],cb,b-f->face_offset[cb],old,area)>=0;
}

/* Export the complete contact ledger once, not once per chart. Every chart
 * retains its native original-vertex/face diagnostic and the precise VMESH
 * is independently read back before a CT bake can use it. */
static int agp_export_endpoint(AsmField *f,const double *before,const char *dir)
{
    if(!dir)return 1;
    AsmField geometry=*f;geometry.contacts=NULL;
    if(!apa_export_endpoint(&geometry,before,dir))return 0;
    char path[2048];snprintf(path,sizeof path,"%s/candidate_contacts.csv",dir);FILE *fp=fopen(path,"wb");if(!fp)return 0;
    int okay=fputs("chart_a,original_face_a,chart_b,original_face_b,before_area,candidate_area\n",fp)>=0;
    AgpEndpoint context={f,before,fp,1};AsmContactStats stats={0};
    if(f->contacts && AsmContacts_measure(f->contacts,f->uv,NULL,agp_endpoint_contact,&context,&stats))okay=0;
    okay &= context.okay;if(fclose(fp))okay=0;
    return okay && !AsmField_write(f,dir) && !AsmField_verify(f,dir);
}

static int agp_attempt_repair(AsmField *parent,size_t selected,size_t moving,const AsmRepairOpts *opts,
                        AgpResult *out,FILE *trace,int repair,uint8_t *changed_charts)
{
    double start=ves_clock_sec();memset(out,0,sizeof *out);out->reason="deferred";
    out->initial_rms=out->final_rms=-1;
    AsmRepairOpts policy=*opts;AprWorkspace workspace={0};policy.compact=1;
    if(!policy.workspace){workspace.measured=apr_process_bytes(&workspace.entry);policy.workspace=&workspace;}
    opts=&policy;out->workspace_budget=opts->patch_bytes;
    Arena_T arena=Arena_new();size_t nc=parent->run->n_charts;int kept=0;
    if(changed_charts)memset(changed_charts,0,nc);
    if(apr_expired(opts)){out->reason="deadline";goto done;}
    if(selected>=parent->n_seams || moving>=nc){out->reason="invalid_seed";goto done;}
    const AsmFieldSeam *target=parent->seams+selected;
    if(!target->required || !target->complete || !target->source_run){out->reason="unusable_required_seam";goto done;}
    AsmSeamMeasure initial;AsmField_seam(parent,selected,parent->uv,&initial);
    out->initial_rms=isfinite(initial.rms)?initial.rms:-1;
    if(initial.pass){out->reason="already_passing";goto done;}
    size_t *group=ARENA_ALLOC(arena,nc*sizeof *group);
    for(size_t c=0;c<nc;c++)group[c]=c;
    /* Protect passing deferred source runs as well as selected obligations. */
    for(size_t i=0;i<parent->n_seams;i++){
        AsmSeamMeasure m;AsmField_seam(parent,i,parent->uv,&m);
        if(m.pass){size_t a=apr_root(group,parent->seams[i].a),b=apr_root(group,parent->seams[i].b);group[a>b?a:b]=a<b?a:b;}
    }
    size_t a=apr_root(group,target->a),b=apr_root(group,target->b),root=apr_root(group,moving);
    if(a==b){out->reason="same_passing_component";goto done;}
    if(root!=a && root!=b){out->reason="moving_component_not_incident";goto done;}
    size_t other=root==a?b:a;
    uint8_t *core=ARENA_CALLOC(arena,nc,1),*anchor=ARENA_CALLOC(arena,nc,1);
    uint8_t *member=ARENA_CALLOC(arena,nc,1),*fixed=ARENA_ALLOC(arena,nc);
    for(size_t c=0;c<nc;c++){
        fixed[c]=1;if(parent->vertex_offset[c]==SIZE_MAX)continue;
        if(apr_root(group,c)==other)anchor[c]=1;
        if(apr_root(group,c)==root){core[c]=member[c]=1;fixed[c]=0;out->charts++;out->faces+=parent->run->charts[c].nf;}
    }
    if(out->faces>opts->patch_faces){out->reason="moving_resource_cap";goto done;}
    for(size_t i=0;i<parent->n_seams;i++){
        const AsmFieldSeam *s=parent->seams+i;
        if(s->complete && (core[s->a] || core[s->b]))member[s->a]=member[s->b]=1;
    }
    for(size_t c=0;c<nc;c++)if(member[c])out->field_faces+=parent->run->charts[c].nf;
    if(out->field_faces>opts->patch_field_faces){out->reason="halo_resource_cap";goto done;}
    if(!apr_workspace_check(opts,apr_member_workspace(parent->run,member))){out->reason="workspace_memory_budget";goto done;}
    if(apr_expired(opts)){out->reason="deadline";goto done;}
    AsmField *f=AsmField_new_local(arena,parent->run,member,parent);
    if(!f){out->reason="field_failed";goto done;}
    size_t local_target=SIZE_MAX;
    for(size_t i=0;i<f->n_seams;i++)if(f->seams[i].relation==target->relation)local_target=i;
    if(local_target==SIZE_MAX){out->reason="missing_target_seam";goto done;}
    double *before=ARENA_ALLOC(arena,2*f->nv*sizeof(double));memcpy(before,f->uv,2*f->nv*sizeof(double));
    AgpPose pose;if(!agp_fit(f,core,anchor,&pose)){out->reason="rigid_fit_failed";goto done;}
    out->fit_rows=pose.rows;out->angle=atan2(pose.sine,pose.cosine);
    out->translation=hypot(pose.target[0]-pose.center[0],pose.target[1]-pose.center[1]);
    agp_apply(f,core,&pose);
    AsmSeamMeasure preliminary;AsmField_seam(f,local_target,f->uv,&preliminary);
    out->final_rms=isfinite(preliminary.rms)?preliminary.rms:-1;
    if(!preliminary.pass){out->reason="target_seam_failed";goto done;}
    if(repair){
        if(!agp_collision_halo(arena,parent,&f,core,member,&before,opts,out)){
            out->reason=opts->workspace->exceeded?"workspace_memory_budget":"collision_halo_failed";goto done;
        }
        local_target=SIZE_MAX;for(size_t i=0;i<f->n_seams;i++)if(f->seams[i].relation==target->relation)local_target=i;
        if(local_target==SIZE_MAX){out->reason="collision_halo_lost_target";goto done;}
    }
    if(repair>=2){
        if(!agp_joint_context(arena,parent,&f,core,anchor,member,fixed,&before,opts,out)){
            out->reason=opts->workspace->exceeded?"workspace_memory_budget":"joint_context_failed";goto done;
        }
        local_target=SIZE_MAX;for(size_t i=0;i<f->n_seams;i++)if(f->seams[i].relation==target->relation)local_target=i;
        if(local_target==SIZE_MAX){out->reason="joint_context_lost_target";goto done;}
    }
    AsmSeamMeasure final;AsmField_seam(f,local_target,f->uv,&final);
    out->final_rms=isfinite(final.rms)?final.rms:-1;
    for(size_t i=0;i<f->n_seams;i++)if(core[f->seams[i].a] || core[f->seams[i].b]){
        AsmSeamMeasure old,next;AsmField_seam(f,i,before,&old);AsmField_seam(f,i,f->uv,&next);
        out->passing_before+=old.pass;out->passing_after+=next.pass;
        if(trace)fprintf(trace,"{\"relation\":%zu,\"required\":%s,\"initial_pass\":%s,\"final_pass\":%s,\"initial_rms\":%.17g,\"final_rms\":%.17g}\n",
            f->seams[i].relation,f->seams[i].required?"true":"false",old.pass?"true":"false",next.pass?"true":"false",
            isfinite(old.rms)?old.rms:-1,isfinite(next.rms)?next.rms:-1);
        if(old.pass && !next.pass){out->reason="passing_seam_regression";goto done;}
    }
    if(!final.pass){out->reason="target_seam_failed";goto done;}
    AprSolver entry={0};AsmRepairStats stats={0};stats.first_metric_chart=-1;
    app_entry_init(&entry,f,before,fixed,&stats,arena);entry.rigid=1;entry.trial=f->uv;
    double *candidate=f->uv;f->uv=before;
    int valid=apr_guard_mode(&entry,candidate,1,0);f->uv=candidate;
    if(!valid){out->reason="original_metric_or_fixed_guard";goto done;}
    if(apr_expired(opts)){out->reason="deadline";goto done;}
    if(AsmField_build_contacts(f)){out->reason="contact_tree_failed";goto done;}
    uint8_t *active=ARENA_CALLOC(arena,f->nf,1);
    for(size_t c=0;c<nc;c++)if(core[c])memset(active+f->face_offset[c],1,f->run->charts[c].nf);
    AsmContacts_active_faces(f->contacts,active);
    AgpContacts local={f,before,NULL,0};AsmContactStats contacts={0};
    if(AsmContacts_measure(f->contacts,f->uv,NULL,agp_contacts,&local,&contacts)){
        out->reason="local_walk_incomplete";goto done;
    }
    out->pairs_before=contacts.pairs;out->overlap_before=out->overlap_after=contacts.area;
    if(local.regressions && repair && !apr_expired(opts)){
        double repair_started=ves_clock_sec();AsmRepairOpts local_opts=*opts;AsmRepairStats repaired={0};
        agp_protect_passing(f,before);
        local_opts.fixed_charts=fixed;local_opts.regional=local_opts.admission=0;local_opts.source_trials=0;
        local_opts.iterations=local_opts.clearance_iterations=64;local_opts.closure_iterations=0;local_opts.clearance_method=2;
        if(repair==2){
            local_opts.restoration_only=6;local_opts.closure_iterations=64;
            local_opts.clearance_iterations=0;
        }
        if(apr_solve(f,&local_opts,&repaired)<0){out->reason="local_repair_failed";goto done;}
        out->repair_seconds=ves_clock_sec()-repair_started;
        local.regressions=0;AsmContacts_active_faces(f->contacts,active);
        if(AsmContacts_measure(f->contacts,f->uv,NULL,agp_contacts,&local,&contacts)){out->reason="repaired_walk_incomplete";goto done;}
        out->overlap_after=contacts.area;out->local_pairs=contacts.pairs;out->contact_regressions=local.regressions;
        AsmField_seam(f,local_target,f->uv,&final);out->final_rms=isfinite(final.rms)?final.rms:-1;
        if(!agp_export_endpoint(f,before,opts->admission_trace_dir)){
            out->reason="endpoint_export_failed";goto done;
        }
        /* Recheck every formerly passing seam and the new selected seam;
         * improved aggregate energy cannot pay for a broken existing join. */
        for(size_t i=0;i<f->n_seams;i++){
            AsmSeamMeasure old,next;AsmField_seam(f,i,before,&old);AsmField_seam(f,i,f->uv,&next);
            if((old.pass || i==local_target) && !next.pass){
                if(trace)fprintf(trace,"{\"phase\":\"repaired_seam_failed\",\"relation\":%zu,\"rms\":%.17g,\"mass\":%.17g,\"supported_mass\":%.17g}\n",
                    f->seams[i].relation,isfinite(next.rms)?next.rms:-1,next.mass,next.support);
                out->reason="repaired_seam_failed";goto done;
            }
        }
        entry.rigid=0;candidate=f->uv;f->uv=before;valid=apr_guard_mode(&entry,candidate,1,0);f->uv=candidate;
        if(!valid){out->reason="repaired_original_metric_failed";goto done;}
    }
    out->overlap_after=contacts.area;
    if(!out->repair_seconds && !agp_export_endpoint(f,before,opts->admission_trace_dir)){
        out->reason="endpoint_export_failed";goto done;
    }
    out->local_pairs=contacts.pairs;out->contact_regressions=local.regressions;
    if(local.regressions){out->reason="local_contact_regression";goto done;}
    /* The deadline stops iterative work and new proposals. Finish the
     * certificate for this already computed candidate: the solver can return
     * a valid restored field at its deadline. Discarding it here repeatedly
     * loses the same repair, irrespective of how long the quantum is.
     * Every exterior contact must still be measured and every original guard
     * above must pass; elapsed time is never evidence of validity. */
    size_t *query=ARENA_ALLOC(arena,out->faces*sizeof(size_t));app_faces(f,core,query);
    size_t *original=ARENA_ALLOC(arena,out->faces*sizeof(size_t)),at=0;
    for(size_t c=0;c<nc;c++)if(core[c])for(size_t k=0;k<f->run->charts[c].nf;k++)original[at++]=parent->face_offset[c]+k;
    uint8_t *exclude=ARENA_CALLOC(arena,parent->nf,1);
    for(size_t c=0;c<nc;c++)if(member[c])memset(exclude+parent->face_offset[c],1,parent->run->charts[c].nf);
    AgpContacts exterior={parent,parent->uv,original,0};AsmContactStats outside={0};
    if(AsmContacts_probe_mesh_prepared(parent->contacts,f->contacts,f->uv,out->faces,query,exclude,agp_contacts,&exterior,&outside)){
        out->reason="external_walk_incomplete";goto done;
    }
    out->external_pairs=outside.pairs;out->contact_regressions+=exterior.regressions;
    if(exterior.regressions){out->reason="external_contact_regression";goto done;}
    if(!apr_workspace_check(opts,0)){out->reason="workspace_memory_budget";goto done;}
    for(size_t c=0;c<nc;c++)if(core[c])
        memcpy(parent->uv+2*parent->vertex_offset[c],f->uv+2*f->vertex_offset[c],2*f->run->charts[c].nv*sizeof(double));
    if(changed_charts)memcpy(changed_charts,core,nc);
    out->kept=kept=1;out->reason="kept";
done:
    apr_workspace_check(opts,0);out->workspace_estimate=opts->workspace->estimate;out->workspace_observed=opts->workspace->peak;
    out->expired=opts->deadline>0 && ves_clock_sec()>=opts->deadline;out->seconds=ves_clock_sec()-start;
    Arena_dispose(&arena);return kept;
}

static int agp_attempt(AsmField *parent,size_t selected,size_t moving,const AsmRepairOpts *opts,
                        AgpResult *out,FILE *trace)
{return agp_attempt_repair(parent,selected,moving,opts,out,trace,0,NULL);}

typedef struct AgpPairCandidate {size_t seam;double cost;} AgpPairCandidate;
typedef struct AgpPairStats {size_t candidates,rigid,repairs,relation;int kept;} AgpPairStats;

static void agp_required(AsmField *f,size_t seam,int required)
{
    AsmFieldSeam *s=f->seams+seam;s->required=required;
    for(size_t k=0;k<s->count;k++)f->witness[s->first+k].required=required;
}

/* Competing deferred source runs are alternative placement hypotheses.
 * Survey each rigid pose before spending on deformation. Never average
 * mutually inconsistent observations into an unsupported intermediate pose. */
static int agp_pair_attempt(AsmRun *run,AsmField *f,size_t selected,size_t moving,
                          const AsmRepairOpts *opts,AgpResult *out,AgpPairStats *stats,FILE *trace,int repair)
{
    memset(stats,0,sizeof *stats);stats->relation=f->seams[selected].relation;
    memset(out,0,sizeof *out);out->reason="no_pair_candidate";out->initial_rms=out->final_rms=-1;
    Arena_T arena=Arena_new();size_t *group=ARENA_ALLOC(arena,run->n_charts*sizeof *group);
    for(size_t c=0;c<run->n_charts;c++)group[c]=c;
    for(size_t i=0;i<f->n_seams;i++){
        AsmSeamMeasure m;AsmField_seam(f,i,f->uv,&m);if(!m.pass)continue;
        size_t a=apr_root(group,f->seams[i].a),b=apr_root(group,f->seams[i].b);group[a>b?a:b]=a<b?a:b;
    }
    size_t a=apr_root(group,f->seams[selected].a),b=apr_root(group,f->seams[selected].b);
    if(a==b){out->reason="same_passing_component";Arena_dispose(&arena);return 0;}
    AgpPairCandidate *queue=ARENA_ALLOC(arena,f->n_seams*sizeof *queue);
    for(size_t pass=0;pass<2;pass++)for(size_t i=0;i<f->n_seams;i++){
        const AsmFieldSeam *s=f->seams+i;const AsmRelation *r=run->rels+s->relation;
        if((i==selected)!=(pass==0) || !s->complete || !s->source_run ||
           r->flags&(ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_CROSSWRAP))continue;
        size_t ga=apr_root(group,s->a),gb=apr_root(group,s->b);
        if((ga==a && gb==b) || (ga==b && gb==a))queue[stats->candidates++]=(AgpPairCandidate){i,DBL_MAX};
    }
    double best_cost=DBL_MAX;
    for(int phase=0;phase<1+!!repair && !stats->kept && !apr_expired(opts);phase++){
        for(size_t k=0;k<stats->candidates && !apr_expired(opts);k++){
            size_t chosen=k;
            if(phase)for(size_t j=k+1;j<stats->candidates;j++)if(queue[j].cost<queue[chosen].cost)chosen=j;
            AgpPairCandidate swap=queue[k];queue[k]=queue[chosen];queue[chosen]=swap;
            if(phase && queue[k].cost==DBL_MAX)break;
            size_t i=queue[k].seam;AsmFieldSeam *s=f->seams+i;AsmRelation *r=run->rels+s->relation;
            uint32_t continuity=r->continuity;int required=s->required;
            r->continuity|=ASM_CONT_REQUIRED;agp_required(f,i,1);
            AsmRepairOpts local=*opts;char endpoint[2048];
            if(opts->admission_trace_dir){
                ves_mkdir(opts->admission_trace_dir);
                snprintf(endpoint,sizeof endpoint,"%s/%s_%zu",opts->admission_trace_dir,phase?"repair":"rigid",s->relation);
                local.admission_trace_dir=endpoint;
            }
            if(phase && opts->deadline>0){
                size_t left=0;for(size_t j=k;j<stats->candidates;j++)left+=queue[j].cost<DBL_MAX;
                double now=ves_clock_sec();local.deadline=fmin(opts->deadline,now+fmax(opts->patch_seconds,(opts->deadline-now)/fmax(1,(double)left)));
            }
            AgpResult result;int kept=agp_attempt_repair(f,i,moving,&local,&result,trace,phase?2:0,NULL);
            if(phase)stats->repairs++;else stats->rigid++;
            if(trace){fprintf(trace,"{\"phase\":\"component_pair_%s\",\"relation\":%zu,\"kept\":%s,\"reason\":\"%s\",\"rms\":%.17g,\"overlap\":%.17g,\"pairs\":%zu,\"seconds\":%.17g}\n",
                phase?"repair":"rigid",s->relation,kept?"true":"false",result.reason,result.final_rms,result.overlap_after,result.contact_regressions,result.seconds);fflush(trace);}
            fprintf(stderr,"[component pair] %s relation %zu: %s, %.3f seconds, %.6g overlap\n",phase?"repair":"rigid",s->relation,result.reason,result.seconds,result.overlap_after);
            if(kept){stats->kept=1;stats->relation=s->relation;*out=result;break;}
            r->continuity=continuity;agp_required(f,i,required);
            if(!phase && (!strcmp(result.reason,"local_contact_regression") || !strcmp(result.reason,"external_contact_regression")))
                queue[k].cost=result.overlap_after+result.external_pairs;
            double cost=queue[k].cost;
            if(!out->charts || cost<best_cost || (phase && s->relation==stats->relation)){
                *out=result;stats->relation=s->relation;best_cost=cost;
            }
        }
    }
    Arena_dispose(&arena);return stats->kept;
}

static int agp_case_join(const char *input,const char *dir,int relation,int moving,double seconds,int mode)
{
    if(!input || !dir || relation<0 || moving<0 || !(seconds>0) || !isfinite(seconds))return -1;
    double start=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;
    if(AsmStore_read_run(input,&run) || (size_t)relation>=run.n_rels || (size_t)moving>=run.n_charts)goto done;
    uint32_t original_flags=run.rels[relation].flags;
    int fit_only=mode==2 || mode==4;
    if(mode){
        AsmRelation *r=run.rels+relation;
        if(!apa_source(r) || !AsmChart_registered(run.charts+r->a) || !AsmChart_registered(run.charts+r->b))goto done;
        if(!fit_only && (r->flags&(ASM_REL_DROPPED|ASM_REL_CONTACT|ASM_REL_CROSSWRAP)))goto done;
        /* A fit-only probe may inspect vetoed evidence, but never publishes
         * a checkpoint. Eligible joins still need every metric/contact check. */
    }
    AgpParity parity;
    AsmField_threads(24);int reframe=agp_component_parity(&run,(size_t)relation,(size_t)moving,&parity);
    ves_mkdir(dir);char parity_path[2048];snprintf(parity_path,sizeof parity_path,"%s/component_parity.json",dir);
    FILE *parity_file=fopen(parity_path,"wb");if(!parity_file)goto done;
    int parity_written=fprintf(parity_file,"{\"kept\":%s,\"reason\":\"%s\",\"charts\":%zu,\"represented\":%zu,\"boundary_hypotheses\":%zu}\n",
        reframe?"true":"false",parity.reason,parity.charts,parity.represented,parity.boundaries)>=0;
    if(fclose(parity_file))parity_written=0;if(!parity_written || !reframe)goto done;
    fprintf(stderr,"[component parity] %s: %zu represented charts, %zu boundary hypotheses\n",parity.reason,parity.represented,parity.boundaries);
    if(mode && mode!=5)run.rels[relation].continuity|=ASM_CONT_REQUIRED;
    AsmField_threads(24);AsmField *f=AsmField_new(arena,&run);if(!f)goto done;
    if(AsmContacts_refit(f->contacts,f->uv))goto done;
    size_t selected=SIZE_MAX;for(size_t i=0;i<f->n_seams;i++)if(f->seams[i].relation==(size_t)relation)selected=i;
    if(selected==SIZE_MAX)goto done;
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=ASM_REPAIR_COMPONENT_PATCH_FACES;
    opts.patch_field_faces=ASM_REPAIR_COMPONENT_FIELD_FACES;opts.patch_bytes=ASM_REPAIR_COMPONENT_PATCH_BYTES;
    opts.deadline=ves_clock_sec()+seconds;
    char path[2048];ves_mkdir(dir);snprintf(path,sizeof path,"%s/group_pose_seams.jsonl",dir);
    FILE *trace=fopen(path,"wb");if(!trace)goto done;
    char endpoint[2048];snprintf(endpoint,sizeof endpoint,"%s/endpoint",dir);if(mode)opts.admission_trace_dir=endpoint;
    AgpResult result;AgpPairStats pair={0};
    if(mode==5)agp_pair_attempt(&run,f,selected,(size_t)moving,&opts,&result,&pair,trace,1);
    else agp_attempt_repair(f,selected,(size_t)moving,&opts,&result,trace,mode>=3,NULL);
    if(fclose(trace))goto done;
    if(mode==5){
        snprintf(path,sizeof path,"%s/component_pair.json",dir);FILE *fp=fopen(path,"wb");if(!fp)goto done;
        int okay=fprintf(fp,"{\"repair_method\":\"original_entry_forest_and_metric_restoration\",\"requested_relation\":%d,\"selected_relation\":%zu,\"candidates\":%zu,\"rigid_attempts\":%zu,\"repair_attempts\":%zu,\"kept\":%s}\n",
            relation,pair.relation,pair.candidates,pair.rigid,pair.repairs,pair.kept?"true":"false")>=0;
        if(fclose(fp))okay=0;if(!okay)goto done;
        relation=(int)pair.relation;original_flags=run.rels[relation].flags;
    }
    AsmAuditStats audit={0};
    if(result.kept && !fit_only){
        if(AsmField_commit(f,&run))goto done;
        snprintf(path,sizeof path,"%s/proposal.asr",dir);
        if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit))goto done;
    }
    snprintf(path,sizeof path,"%s/group_pose.json",dir);FILE *report=fopen(path,"wb");if(!report)goto done;
    int okay=fprintf(report,"{\"schema\":\"native-passing-component-pose-v1\",\"diagnostic_only\":true,"
        "\"fit_only\":%s,\"repair_enabled\":%s,\"collision_halo_charts\":%zu,\"movable_context_charts\":%zu,\"movable_context_faces\":%zu,\"pairs_before_repair\":%zu,\"overlap_before\":%.17g,\"overlap_after\":%.17g,\"repair_seconds\":%.17g,\"original_relation_flags\":%u,\"relation\":%d,\"moving_chart\":%d,\"moving_charts\":%zu,\"moving_faces\":%zu,\"field_faces\":%zu,"
        "\"kept\":%s,\"reason\":\"%s\",\"initial_rms\":%.17g,\"final_rms\":%.17g,\"rotation_radians\":%.17g,"
        "\"centroid_translation\":%.17g,\"fit_rows\":%zu,\"passing_before\":%zu,\"passing_after\":%zu,"
        "\"local_pairs\":%zu,\"external_pairs\":%zu,\"contact_regressions\":%zu,\"pose_seconds\":%.17g,"
        "\"workspace_estimate_bytes\":%zu,\"workspace_observed_bytes\":%zu,\"workspace_budget_bytes\":%zu,"
        "\"deadline_reached\":%s,\"audit_performed\":%s,\"geometry_qualified\":%s,\"wall_seconds\":%.17g}\n",
        fit_only?"true":"false",mode>=3?"true":"false",result.halo_charts,result.context_charts,result.context_faces,result.pairs_before,result.overlap_before,result.overlap_after,result.repair_seconds,original_flags,relation,moving,result.charts,result.faces,result.field_faces,result.kept?"true":"false",result.reason,
        result.initial_rms,result.final_rms,result.angle,result.translation,result.fit_rows,result.passing_before,result.passing_after,
        result.local_pairs,result.external_pairs,result.contact_regressions,result.seconds,
        result.workspace_estimate,result.workspace_observed,result.workspace_budget,result.expired?"true":"false",
        result.kept && !fit_only?"true":"false",audit.geometry_qualified?"true":"false",ves_clock_sec()-start)>=0;
    if(fclose(report))okay=0;if(okay)rc=0;
done:
    Arena_dispose(&arena);return rc;
}

int AsmRepair_group_pose_case(const char *input,const char *dir,int relation,int moving,double seconds)
{return agp_case_join(input,dir,relation,moving,seconds,0);}

int AsmRepair_component_join_case(const char *input,const char *dir,int relation,int moving,double seconds,int fit_only,int repair)
{return agp_case_join(input,dir,relation,moving,seconds,(fit_only?2:1)+(repair?2:0));}

int AsmRepair_component_pair_case(const char *input,const char *dir,int relation,int moving,double seconds)
{return agp_case_join(input,dir,relation,moving,seconds,5);}
