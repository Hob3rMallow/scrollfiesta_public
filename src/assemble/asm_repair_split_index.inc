/* Sparse split ownership. Each face and each (part, source vertex) appears
 * once. Source face order and ascending source vertex order are retained, so
 * chart bytes and transported witnesses match the former parts*vertices map.
 * Temporary storage is O(vertices + faces + parts), including highly fractured
 * charts; none of these tables survive publication of the split geometry. */
typedef struct AhbSplitVertex {int32_t part,local;} AhbSplitVertex;
typedef struct AhbSplitMap {
    size_t parts,vertices;
    size_t *face_first,*vertex_first,*incident_first,*vpart;
    int32_t *face,*vertex,*fmap;
    AhbSplitVertex *incident;
} AhbSplitMap;

static void ahb_split_map(Arena_T arena,const AsmChart *ch,const AhbSplit *sp,AhbSplitMap *m)
{
    size_t nv=ch->nv,nf=ch->nf,np=sp->pieces,rest=0;
    for(size_t f=0;f<nf;f++)rest+=sp->piece[f]<0;
    size_t parts=m->parts=np+(rest!=0);
    m->face_first=ARENA_CALLOC(arena,parts+1,sizeof *m->face_first);
    m->vertex_first=ARENA_CALLOC(arena,parts+1,sizeof *m->vertex_first);
    m->incident_first=ARENA_CALLOC(arena,nv+1,sizeof *m->incident_first);
    m->vpart=ARENA_ALLOC(arena,(nv?nv:1)*sizeof *m->vpart);
    for(size_t v=0;v<nv;v++)m->vpart[v]=SIZE_MAX;
    for(size_t f=0;f<nf;f++){
        size_t part=sp->piece[f]>=0?(size_t)sp->piece[f]:np;
        m->face_first[part+1]++;
        for(int k=0;k<3;k++){
            size_t v=(size_t)ch->faces[3*f+(size_t)k];m->incident_first[v+1]++;
            if(m->vpart[v]==SIZE_MAX || m->vpart[v]==np)m->vpart[v]=part;
        }
    }
    for(size_t v=0;v<nv;v++)m->incident_first[v+1]+=m->incident_first[v];
    for(size_t p=0;p<parts;p++)m->face_first[p+1]+=m->face_first[p];
    size_t *cursor=ARENA_ALLOC(arena,(nv>parts?nv:parts)*sizeof *cursor);
    memcpy(cursor,m->incident_first,nv*sizeof *cursor);
    m->incident=ARENA_ALLOC(arena,(nf?3*nf:1)*sizeof *m->incident);
    for(size_t f=0;f<nf;f++){
        int32_t part=sp->piece[f]>=0?sp->piece[f]:(int32_t)np;
        for(int k=0;k<3;k++)m->incident[cursor[ch->faces[3*f+(size_t)k]]++].part=part;
    }
    size_t *seen=ARENA_ALLOC(arena,parts*sizeof *seen);
    for(size_t p=0;p<parts;p++)seen[p]=SIZE_MAX;
    size_t count=0;
    /* Compact in place. The unread range always starts at or after the
     * write cursor; repeated corners of a degenerate face are harmless. */
    for(size_t v=0;v<nv;v++){
        size_t first=m->incident_first[v],last=m->incident_first[v+1];
        m->incident_first[v]=count;
        for(size_t i=first;i<last;i++){
            size_t p=(size_t)m->incident[i].part;if(seen[p]==v)continue;seen[p]=v;
            AhbSplitVertex entry={(int32_t)p,(int32_t)m->vertex_first[p+1]++};
            m->incident[count++]=entry;
        }
    }
    m->incident_first[nv]=m->vertices=count;
    for(size_t p=0;p<parts;p++)m->vertex_first[p+1]+=m->vertex_first[p];
    m->vertex=ARENA_ALLOC(arena,(count?count:1)*sizeof *m->vertex);
    for(size_t v=0;v<nv;v++)for(size_t i=m->incident_first[v];i<m->incident_first[v+1];i++){
        const AhbSplitVertex *e=m->incident+i;
        m->vertex[m->vertex_first[e->part]+(size_t)e->local]=(int32_t)v;
    }
    memcpy(cursor,m->face_first,parts*sizeof *cursor);
    m->face=ARENA_ALLOC(arena,(nf?nf:1)*sizeof *m->face);
    m->fmap=ARENA_ALLOC(arena,(nf?nf:1)*sizeof *m->fmap);
    for(size_t f=0;f<nf;f++){
        size_t p=sp->piece[f]>=0?(size_t)sp->piece[f]:np,at=cursor[p]++;
        m->face[at]=(int32_t)f;m->fmap[f]=(int32_t)(at-m->face_first[p]);
    }
}

static int32_t ahb_split_vertex(const AhbSplitMap *m,size_t vertex,size_t part)
{
    for(size_t i=m->incident_first[vertex];i<m->incident_first[vertex+1];i++)
        if((size_t)m->incident[i].part==part)return m->incident[i].local;
    return -1;
}

static void *ahb_gather(Arena_T arena,const void *source,size_t width,const int32_t *vertex,size_t count)
{
    if(!source)return NULL;
    uint8_t *copy=ARENA_ALLOC(arena,width*(count?count:1));const uint8_t *from=source;
    for(size_t v=0;v<count;v++)memcpy(copy+width*v,from+width*(size_t)vertex[v],width);
    return copy;
}
