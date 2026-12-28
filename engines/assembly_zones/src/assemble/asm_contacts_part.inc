/* (2026-12-26, vesuvius-c-a0) A PART of a mesh whose whole topology the caller knows (AsmContactPart).
 *
 * Whether two faces are in contact depends on the two faces, on the component each lies in, on whether that component is
 * strict, and on the original boundary edges of the two components within half the tolerance of the overlap
 * (ac_material_pair).  acm_new works the last three out from the faces it is given, so over a part of a mesh it would take
 * the part's own rim for a material boundary.  Here the caller hands them over as they are in the WHOLE mesh; a part that
 * holds every face near an overlap then answers as the whole mesh does, at the part's cost.  The walk budget is the whole
 * mesh's.  Nothing here can check the caller's claims; asm_grow_strip.inc makes them and its tests compare both ways. */
static AcMaterial *acm_part_new(Arena_T arena,size_t nv,size_t nf,const double *uv,const AsmContactPart *part)
{
    if(!part || !part->component || !part->strict || !part->components || part->components>nf ||
       (part->edges && (!part->edge_vertex || !part->edge_face)) || part->edges>3*nf || part->edges>INT32_MAX/2)return NULL;
    for(size_t f=0;f<nf;f++)if(part->component[f]<0 || (size_t)part->component[f]>=part->components)return NULL;
    AcMaterial *m=ARENA_CALLOC(arena,1,sizeof *m);m->uv=uv;m->edges=part->edges;m->components=part->components;
    m->component=ARENA_ALLOC(arena,nf*sizeof *m->component);memcpy(m->component,part->component,nf*sizeof *m->component);
    m->strict=ARENA_ALLOC(arena,m->components);memcpy(m->strict,part->strict,m->components);
    m->offset=ARENA_CALLOC(arena,m->components+1,sizeof *m->offset);
    for(size_t i=0;i<part->edges;i++){
        int32_t a=part->edge_vertex[2*i],b=part->edge_vertex[2*i+1];
        if(a<0 || b<0 || (size_t)a>=nv || (size_t)b>=nv || a==b || part->edge_face[i]>=nf)return NULL;
        m->offset[(size_t)m->component[part->edge_face[i]]+1]++;
    }
    for(size_t c=0;c<m->components;c++)m->offset[c+1]+=m->offset[c];
    size_t *next=ARENA_CALLOC(arena,m->components,sizeof *next);
    m->edge=ARENA_ALLOC(arena,(m->edges?m->edges:1)*sizeof *m->edge);
    m->order=ARENA_ALLOC(arena,(m->edges?m->edges:1)*sizeof *m->order);
    for(size_t i=0;i<part->edges;i++){
        size_t c=(size_t)m->component[part->edge_face[i]],at=m->offset[c]+next[c]++;
        m->edge[at]=(AcMaterialEdge){part->edge_vertex[2*i],part->edge_vertex[2*i+1],part->edge_face[i]};m->order[at]=at;
    }
    m->capacity=m->edges?2*m->edges:1;m->node=ARENA_ALLOC(arena,m->capacity*sizeof *m->node);
    m->root=ARENA_ALLOC(arena,m->components*sizeof *m->root);
    for(size_t c=0;c<m->components;c++){
        m->root[c]=-1;                          /* no boundary edge of this component in the part: none is near */
        if(m->offset[c]==m->offset[c+1])continue;
        m->root[c]=acm_build(m,m->offset[c],m->offset[c+1]);if(m->root[c]<0)return NULL;
    }
    return m;
}

AsmContacts *AsmContacts_new_part(Arena_T arena,size_t nv,const int32_t *faces,size_t nf,const double *uv,double tolerance,
                                  int threads,const AsmContactPart *part)
{
    if(!arena || !nv || !nf || !faces || !uv || !part || !isfinite(tolerance) || tolerance<0 || nv>INT32_MAX ||
       nf>INT32_MAX/2 || nf>SIZE_MAX/3/sizeof(uint64_t))return NULL;
    for(size_t k=0;k<3*nf;k++)if(faces[k]<0 || (size_t)faces[k]>=nv)return NULL;
    for(size_t k=0;k<2*nv;k++)if(!isfinite(uv[k]))return NULL;
    AsmContacts *q=ARENA_CALLOC(arena,1,sizeof *q);
    q->nv=nv;q->nf=nf;q->faces=faces;q->uv=uv;q->tolerance=tolerance;q->threads=threads;q->memo_verify=ASM_CONTACT_MEMO_VERIFY;
    q->capacity=nf/4+64;q->tree=ARENA_ALLOC(arena,q->capacity*sizeof *q->tree);q->order=ARENA_ALLOC(arena,nf*sizeof *q->order);
    q->built=ARENA_ALLOC(arena,2*nv*sizeof *q->built);q->arena=arena;
    q->material=acm_part_new(arena,nv,nf,uv,part);if(!q->material)return NULL;
    AsmContacts_threads(q,threads);
    if(AsmContacts_rebuild(q,uv))return NULL;
    if(part->whole_faces>nf)AsmContacts_leaf_pair_budget(q,ac_default_budget((ac_count(part->whole_faces)+1)/2));
    return q;
}

/* the pair that showed it (2026-12-26): two faces whose overlap lies within 1.9318 vox of a boundary everywhere, asked with the
 * boundary edges in the order one tree gave them; and a part of a sheet against the whole of it */
int AsmContacts_part_selftest(void)
{
    static const double one[6]={-9.2889671271895722,44.970233937987715,-10.222408880999957,45.984035980783482,-11.110400223896059,45.166432384133046},two[6]={-9.3340377160450316,45.216316442299842,-10.99875744940573,46.721904797073933,-10.925864735019104,45.142834838996976},
        edges[56]={-6.5340922766726983,43.76023344904663,-7.4675340304830842,44.77403549184239,-7.4675340304830842,44.77403549184239,-8.40097578429347,45.787837534638157,-9.334417538103855,46.801639577433917,-10.26785929191424,47.815441620229677,-10.26785929191424,47.815441620229677,-11.201301045724625,48.829243663025444,-8.40097578429347,45.787837534638157,-9.334417538103855,46.801639577433917,-6.2961691068701384,48.521419565059404,-7.8879961258439835,48.447937961756566,-6.2232763924835126,46.942349606982475,-7.8879961258439835,48.447937961756566,-7.815103411457585,46.868868003679665,-7.8879961258439835,48.447937961756566,-7.815103411457585,46.868868003679665,-9.4798231448182833,48.374456358453727,-7.8879961258439835,48.447937961756566,-9.4798231448182833,48.374456358453727,-6.1503836780971142,45.363279648905518,-7.7422106970709592,45.289798045602708,-6.0774909637104884,43.784209690828618,-7.7422106970709592,45.289798045602708,-9.1882522872720074,42.058176526145985,-10.852972020632478,43.563764880920075,-10.780079306245852,41.984694922843119,-10.852972020632478,43.563764880920075};
    int fails=0,was=AsmContacts_band_box(1);double a[6],b[6],poly[24],moved[56];int ia[3],ib[3],corners=0,n=0,said[2]={-1,-1};
    ac_positive(one,a,ia,one);ac_positive(two,b,ib,one);for(int k=0;k<56;k++)moved[k]=edges[k]-one[k&1];
    double area=ac_clip_polygon(a,b,poly,&corners);AcBandWork *work=malloc(sizeof *work);
    if(!work || !(area>.6))fails++;
    else{
        for(int on=0;on<2;on++){AsmContacts_band_box(on);said[on]=acb_contact_grown(work,work->point,ACB_POINTS,poly,corners,moved,14,4,64*DBL_EPSILON*50,NULL);}
        if(said[1]!=0)fails++;                     /* no point of the overlap is 2 vox from every edge */
        for(int turn=1;turn<14;turn++){      /* nor in any other order */
            double other[56];for(int k=0;k<14;k++)memcpy(other+4*k,moved+4*((k+turn)%14),4*sizeof *other);
            if(acb_contact_grown(work,work->point,ACB_POINTS,poly,corners,other,14,4,64*DBL_EPSILON*50,NULL)!=0)fails++;
            n++;
        }
    }
    free(work);
    {   /* a 40 x 40 sheet over the corner of another one that has a doubled face at its far corner, so all of it is strict: the
         * strip where they meet, with that handed over from the whole, and as a mesh of its own, which cannot know it */
        enum {K=40};Arena_T arena=Arena_new();size_t nv=2*K*K,nf=0;double *uv=ARENA_ALLOC(arena,2*nv*sizeof *uv);int32_t *faces=ARENA_ALLOC(arena,(12*K*K+3)*sizeof *faces);
        for(int s=0;s<2;s++)for(int j=0;j<K;j++)for(int i=0;i<K;i++){size_t v=(size_t)(s*K*K+j*K+i);uv[2*v]=i+(s?30.25:0)+.1*sin(j*.7);uv[2*v+1]=j+(s?29.5:0)+.1*cos(i*.9);}
        for(int s=0;s<2;s++)for(int j=0;j+1<K;j++)for(int i=0;i+1<K;i++){int32_t v=s*K*K+j*K+i,t[6]={v,v+1,v+K+1,v,v+K+1,v+K};memcpy(faces+3*nf,t,sizeof t);nf+=2;}
        memcpy(faces+3*nf,faces,3*sizeof *faces);nf++;
        AsmContacts *whole=AsmContacts_new(arena,nv,faces,nf,uv,4);AsmContactStats x={0},y={0};
        int32_t *keep=ARENA_ALLOC(arena,nf*3*sizeof *keep),*component=ARENA_ALLOC(arena,nf*sizeof *component),*ends=ARENA_ALLOC(arena,6*nf*sizeof *ends);size_t *of=ARENA_ALLOC(arena,3*nf*sizeof *of),m=0,edge=0;
        for(size_t f=0;f<nf;f++){
            double lo[2]={DBL_MAX,DBL_MAX},hi[2]={-DBL_MAX,-DBL_MAX};for(int k=0;k<3;k++)for(int d=0;d<2;d++){lo[d]=ac_min(lo[d],uv[2*faces[3*f+k]+d]);hi[d]=ac_max(hi[d],uv[2*faces[3*f+k]+d]);}
            if(lo[0]>43 || hi[0]<26 || lo[1]>43 || hi[1]<25)continue;
            component[m]=whole?whole->material->component[f]:0;memcpy(keep+3*m,faces+3*f,3*sizeof *keep);
            if(whole)for(size_t e=0;e<whole->material->edges;e++)if(whole->material->edge[e].face==f){ends[2*edge]=whole->material->edge[e].a;ends[2*edge+1]=whole->material->edge[e].b;of[edge++]=m;}
            m++;
        }
        static const uint8_t none[2]={0,0};const AsmContactPart part={component,2,whole?whole->material->strict:none,ends,of,edge,nf};
        AsmContacts *strip=AsmContacts_new_part(arena,nv,keep,m,uv,4,1,&part),*rim=AsmContacts_new(arena,nv,keep,m,uv,4);AsmContactStats z={0};
        if(!whole || !strip || !rim || AsmContacts_measure(whole,uv,NULL,NULL,NULL,&x) || AsmContacts_measure(strip,uv,NULL,NULL,NULL,&y) || AsmContacts_measure(rim,uv,NULL,NULL,NULL,&z) ||
           !y.pairs || x.pairs!=y.pairs+1 || fabs(x.area-y.area-AsmContacts_pair_faces(whole,uv,0,nf-1,NULL,NULL))>1e-9*x.area ||   /* one more: the doubled face on itself, outside the part */
            z.pairs>=x.pairs || m>=nf/2)fails++;
        if(whole && AsmContacts_new_part(arena,nv,keep,m,uv,4,1,NULL))fails++;
        fprintf(stderr,"  contacts of a part: the pair whose verdict hung on the edges' order: %d without the exact check, %d with it (and in %d other orders); a part of a sheet with what the whole one knows: %zu of %zu faces, %zu pairs against %zu and the doubled face on itself (%zu as a mesh of its own): %s\n",
                said[0],said[1],n,m,nf,y.pairs,x.pairs-1,z.pairs,fails?"FAIL":"ok");
        Arena_dispose(&arena);
    }
    AsmContacts_band_box(was);return fails;
}
