/* Exact cross-child broad phase. A sweep along u repeatedly scanned every
 * live interval, including same-child intervals; long, narrow sheets made
 * that quadratic even when no boxes met in v. Query a balanced 2-D hierarchy
 * instead. Already-marked subtrees need no further work once the query chart
 * is marked: the caller asks for the set of involved charts, not every pair. */
typedef struct AhbBoxNode {
    double lo[2],hi[2];
    size_t first,count,left,right,remaining;
} AhbBoxNode;

typedef struct AhbBoxStats {size_t nodes,visits,tests;} AhbBoxStats;

static int ahb_box_center(const AhbBox *x,const AhbBox *y,int axis)
{
    double a=.5*x->lo[axis]+.5*x->hi[axis],b=.5*y->lo[axis]+.5*y->hi[axis];
    if(a!=b)return a<b?-1:1;
    return x->chart<y->chart?-1:x->chart>y->chart;
}
static int ahb_box_center_u(const void *a,const void *b){return ahb_box_center(a,b,0);}
static int ahb_box_center_v(const void *a,const void *b){return ahb_box_center(a,b,1);}

static size_t ahb_box_tree(AhbBoxNode *nodes,size_t *used,AhbBox *box,size_t first,size_t count,const uint8_t *hit)
{
    size_t id=(*used)++;AhbBoxNode *node=nodes+id;
    double center_lo[2]={DBL_MAX,DBL_MAX},center_hi[2]={-DBL_MAX,-DBL_MAX};
    node->first=first;node->count=count;node->left=node->right=SIZE_MAX;node->remaining=0;
    for(int d=0;d<2;d++){node->lo[d]=DBL_MAX;node->hi[d]=-DBL_MAX;}
    for(size_t i=first;i<first+count;i++){
        for(int d=0;d<2;d++){
            node->lo[d]=fmin(node->lo[d],box[i].lo[d]);node->hi[d]=fmax(node->hi[d],box[i].hi[d]);
            double center=.5*box[i].lo[d]+.5*box[i].hi[d];
            center_lo[d]=fmin(center_lo[d],center);center_hi[d]=fmax(center_hi[d],center);
        }
        node->remaining+=(size_t)!hit[box[i].chart];
    }
    if(count>8){
        int axis=center_hi[1]-center_lo[1]>center_hi[0]-center_lo[0];
        qsort(box+first,count,sizeof *box,axis?ahb_box_center_v:ahb_box_center_u);
        size_t half=count/2;
        node->left=ahb_box_tree(nodes,used,box,first,half,hit);
        node->right=ahb_box_tree(nodes,used,box,first+half,count-half,hit);
    }
    return id;
}

static void ahb_box_query(AhbBoxNode *nodes,size_t id,const AhbBox *box,const AhbBox *query,uint8_t *hit,AhbBoxStats *st)
{
    AhbBoxNode *node=nodes+id;if(st)st->visits++;
    if((!node->remaining && hit[query->chart]) || query->lo[0]>node->hi[0] || node->lo[0]>query->hi[0] ||
        query->lo[1]>node->hi[1] || node->lo[1]>query->hi[1])return;
    if(node->left!=SIZE_MAX){
        ahb_box_query(nodes,node->left,box,query,hit,st);
        ahb_box_query(nodes,node->right,box,query,hit,st);
        node->remaining=nodes[node->left].remaining+nodes[node->right].remaining;
        return;
    }
    for(size_t i=node->first;i<node->first+node->count;i++){
        const AhbBox *b=box+i;
        if(hit[b->chart] && hit[query->chart])continue;
        if(st)st->tests++;
        if(b->lo[0]<=query->hi[0] && query->lo[0]<=b->hi[0] && b->lo[1]<=query->hi[1] && query->lo[1]<=b->hi[1]){
            if(!hit[b->chart])node->remaining--;
            hit[b->chart]=hit[query->chart]=1;
        }
    }
}

static void ahb_overlap_tree(Arena_T arena,const AhbBox *box,size_t n,uint8_t *hit,AhbBoxStats *st)
{
    if(st)memset(st,0,sizeof *st);
    if(!n)return;
    size_t sides[2]={0,0},unmarked=0;
    for(size_t i=0;i<n;i++){sides[box[i].side]++;unmarked+=(size_t)!hit[box[i].chart];}
    if(!sides[0] || !sides[1] || !unmarked)return;
    if(n<=16){
        for(size_t i=0;i<n;i++)for(size_t j=i+1;j<n;j++){
            const AhbBox *a=box+i,*b=box+j;
            if(a->side==b->side || (hit[a->chart] && hit[b->chart]))continue;
            if(st)st->tests++;
            if(a->lo[0]<=b->hi[0] && b->lo[0]<=a->hi[0] && a->lo[1]<=b->hi[1] && b->lo[1]<=a->hi[1])hit[a->chart]=hit[b->chart]=1;
        }
        return;
    }
    Arena_Mark mark=Arena_save(arena);
    /* Put the larger child in the tree; the small child makes the queries. */
    int side=sides[1]>sides[0];size_t count=sides[side],at=0,used=0;
    AhbBox *items=ARENA_ALLOC(arena,count*sizeof *items);
    size_t leaves=1;while(leaves*8<count)leaves*=2;
    AhbBoxNode *nodes=ARENA_ALLOC(arena,(2*leaves-1)*sizeof *nodes);
    for(size_t i=0;i<n;i++)if(box[i].side==side)items[at++]=box[i];
    size_t root=ahb_box_tree(nodes,&used,items,0,count,hit);
    if(st)st->nodes=used;
    for(size_t i=0;i<n;i++)if(box[i].side!=side)ahb_box_query(nodes,root,items,box+i,hit,st);
    Arena_restore(arena,mark);
}

static void ahb_overlap(Arena_T arena,AhbBox *box,size_t n,uint8_t *hit)
{ahb_overlap_tree(arena,box,n,hit,NULL);}
