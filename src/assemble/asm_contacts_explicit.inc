/* Explicit original-material boundaries for an independently authenticated
 * spatial partition. This avoids inventing boundaries when the two banks of
 * a validated source cut use different subdivisions. It changes only the
 * boundary-distance index: every triangle pair still participates in contact.
 *
 * Both constructors share the normal face BVH and overlap predicates.
 * Nothing in this file authenticates caller-supplied physical topology. */
static AcMaterial *acm_explicit_construct(Arena_T arena,size_t nv,const int32_t *faces,
    size_t nf,const double *uv,const AsmContactTopology *topology,Arena_T scratch)
{
    if(!topology || !topology->component || !topology->components || topology->components>nf ||
       (topology->boundaries && !topology->boundary_halfedge) || topology->boundaries>3*nf ||
       topology->boundaries>INT32_MAX/2 || topology->boundaries>SIZE_MAX/2/sizeof(AcMaterialNode))return NULL;
    size_t components=topology->components,boundary=topology->boundaries;
    uint8_t *seen=ARENA_CALLOC(scratch,components,1);
    for(size_t f=0;f<nf;f++){
        int32_t component=topology->component[f];
        if(component<0 || (size_t)component>=components)return NULL;seen[component]=1;
        for(size_t k=0;k<3;k++){
            int32_t a=faces[3*f+k],b=faces[3*f+(k+1)%3];
            if(a<0 || b<0 || (size_t)a>=nv || (size_t)b>=nv || a==b)return NULL;
        }
    }
    for(size_t c=0;c<components;c++)if(!seen[c])return NULL;
    for(size_t i=0;i<boundary;i++){
        size_t halfedge=topology->boundary_halfedge[i];
        if(halfedge>=3*nf || (i && halfedge<=topology->boundary_halfedge[i-1]))return NULL;
    }
    AcMaterial *m=ARENA_CALLOC(arena,1,sizeof *m);m->uv=uv;m->edges=boundary;m->components=components;
    m->component=ARENA_ALLOC(arena,nf*sizeof *m->component);
    memcpy(m->component,topology->component,nf*sizeof *m->component);
    m->strict=ARENA_CALLOC(arena,components,1);m->offset=ARENA_CALLOC(arena,components+1,sizeof *m->offset);
    for(size_t i=0;i<boundary;i++){
        size_t face=topology->boundary_halfedge[i]/3;
        m->offset[(size_t)m->component[face]+1]++;
    }
    for(size_t c=0;c<components;c++)m->offset[c+1]+=m->offset[c];
    size_t *next=ARENA_CALLOC(scratch,components,sizeof *next);
    m->edge=ARENA_ALLOC(arena,(boundary?boundary:1)*sizeof *m->edge);
    m->order=ARENA_ALLOC(arena,(boundary?boundary:1)*sizeof *m->order);
    for(size_t i=0;i<boundary;i++){
        size_t halfedge=topology->boundary_halfedge[i],face=halfedge/3,corner=halfedge%3;
        size_t component=(size_t)m->component[face],at=m->offset[component]+next[component]++;
        m->edge[at]=(AcMaterialEdge){faces[3*face+corner],faces[3*face+(corner+1)%3],face};m->order[at]=at;
    }
    m->capacity=boundary?2*boundary:1;m->node=ARENA_ALLOC(arena,m->capacity*sizeof *m->node);
    m->root=ARENA_ALLOC(arena,components*sizeof *m->root);
    for(size_t c=0;c<components;c++){
        m->root[c]=-1;
        if(m->offset[c]==m->offset[c+1]){m->strict[c]=1;continue;}
        m->root[c]=acm_build(m,m->offset[c],m->offset[c+1]);if(m->root[c]<0)return NULL;
    }
    return m;
}

static AcMaterial *acm_explicit_new(Arena_T arena,size_t nv,const int32_t *faces,
    size_t nf,const double *uv,const AsmContactTopology *topology)
{
    if(!arena || !faces || !uv || !nf || nf>INT32_MAX || nf>SIZE_MAX/3/sizeof(uint64_t) || nv>INT32_MAX)return NULL;
    Arena_T scratch=Arena_new();AcMaterial *result=NULL;
    TRY
        result=acm_explicit_construct(arena,nv,faces,nf,uv,topology,scratch);
    FINALLY
        Arena_dispose(&scratch);
    END_TRY;
    return result;
}
