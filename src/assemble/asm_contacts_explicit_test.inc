/* The unequal-bank fixture demonstrates why old-endpoint aliases do not reconstruct a complete
 * material boundary after one bank has been subdivided. */
static int ace_check(int okay,const char *label,size_t *checks)
{
    (*checks)++;if(!okay)fprintf(stderr,"  explicit contact boundary FAIL: %s\n",label);return !okay;
}

static int acm_explicit_selftest(void)
{
    Arena_T arena=Arena_new();size_t checks=0;int fails=0;
    const double uv[8]={0,0,20,0,20,20,0,20};
    const int32_t faces[6]={0,1,2,0,2,3},component[2]={0,0};
    const size_t boundary[4]={0,1,4,5};
    AsmContactTopology topology={component,1,boundary,4};
    /* The source probe is a small interior triangle of a larger complete
     * material patch. Its outer boundary is far from the probe, so neither
     * isolated-triangle borders nor selected-face borders can excuse overlap. */
    const double source_uv[12]={0,0,20,0,10,25,9,9,11,9,10,11};
    const int32_t source_faces[21]={3,4,5,0,1,4,0,4,3,1,2,5,1,5,4,2,0,3,2,3,5};
    const size_t selected[1]={0};double tolerance=AsmContacts_material_tolerance();
    AsmContacts *source=AsmContacts_new(arena,6,source_faces,7,source_uv,tolerance);
    AsmContacts *reference=AsmContacts_new(arena,4,faces,2,uv,tolerance);
    AsmContacts *provided=AsmContacts_new_explicit(arena,4,faces,2,uv,tolerance,1,&topology);
    fails+=ace_check(source && reference && provided,"construct conforming material",&checks);
    AsmContactStats before={0},after={0};
    if(source && reference && provided){
        int a=AsmContacts_probe_mesh(reference,uv,source,source_uv,1,selected,NULL,NULL,NULL,&before);
        int b=AsmContacts_probe_mesh(provided,uv,source,source_uv,1,selected,NULL,NULL,NULL,&after);
        fails+=ace_check(!a && !b && before.complete && after.complete && before.pairs>0 &&
            before.pairs==after.pairs && before.area==after.area && before.unmeasured==after.unmeasured,
            "conforming explicit boundaries match the native oracle",&checks);
    }
    const double split_uv[14]={0,0,20,0,20,20,0,0,20,20,0,20,10,10};
    const int32_t split_faces[9]={0,1,2,3,6,5,6,4,5};
    const int32_t material_vertex[7]={0,1,2,0,2,5,6},split_component[3]={0,0,0};
    const size_t split_boundary[4]={0,1,5,7};
    AsmContactTopology split_topology={split_component,1,split_boundary,4};
    AsmContacts *aliases=AsmContacts_new_source(arena,7,split_faces,3,split_uv,tolerance,1,material_vertex);
    AsmContacts *split=AsmContacts_new_explicit(arena,7,split_faces,3,split_uv,tolerance,1,&split_topology);
    fails+=ace_check(aliases && split,"construct unequal source-cut banks",&checks);
    if(source && aliases && split){
        AsmContactStats wrong={0},correct={0};
        int a=AsmContacts_probe_mesh(aliases,split_uv,source,source_uv,1,selected,NULL,NULL,NULL,&wrong);
        int b=AsmContacts_probe_mesh(split,split_uv,source,source_uv,1,selected,NULL,NULL,NULL,&correct);
        fails+=ace_check(!a && wrong.complete && !wrong.pairs && !wrong.unmeasured,
            "old endpoint aliases expose the artificial cut-boundary exemption",&checks);
        fails+=ace_check(!b && correct.complete && correct.pairs>0 && !correct.unmeasured &&
            fabs(correct.area-2)<=128*DBL_EPSILON && fabs(correct.area-before.area)<=128*DBL_EPSILON,
            "unequal bank subdivisions retain the complete interior overlap",&checks);
    }
    AsmContactTopology invalid=split_topology;invalid.component=NULL;
    fails+=ace_check(!AsmContacts_new_explicit(arena,7,split_faces,3,split_uv,tolerance,1,&invalid),
        "missing material components refuse",&checks);
    invalid=split_topology;invalid.components=2;
    fails+=ace_check(!AsmContacts_new_explicit(arena,7,split_faces,3,split_uv,tolerance,1,&invalid),
        "unused component labels refuse",&checks);
    const size_t duplicate[4]={0,1,1,7};invalid=split_topology;invalid.boundary_halfedge=duplicate;
    fails+=ace_check(!AsmContacts_new_explicit(arena,7,split_faces,3,split_uv,tolerance,1,&invalid),
        "duplicated boundary halfedge refuses",&checks);
    const size_t outside[4]={0,1,5,9};invalid.boundary_halfedge=outside;
    fails+=ace_check(!AsmContacts_new_explicit(arena,7,split_faces,3,split_uv,tolerance,1,&invalid),
        "out of range boundary halfedge refuses",&checks);
    fprintf(stderr,"  explicit material boundaries: %zu controls, %d failures\n",checks,fails);
    Arena_dispose(&arena);return fails;
}
