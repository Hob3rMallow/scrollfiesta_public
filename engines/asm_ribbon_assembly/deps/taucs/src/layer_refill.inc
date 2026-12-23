#if defined(VES_LAYER_HELPERS) && defined(SPARSE_TAUCS_THREAD_SAFE) && defined(_OPENMP) && !defined(TAUCS_CILK)
extern int ala_front_share(int);
extern void ala_front_report(int,const char *);
#else
#define ala_front_share(x) (x)
#define ala_front_report(n,mode) ((void)0)
#endif
extern int agv_lower64(double *,int);
#include <stdint.h>
/* The serial plan admits at most 8192 rows per front. Every branch of a
 * parallel plan passes atlas_measure (at most 32768). A global variable
 * number still indexes the map, whose value is in [0,32767]. */
typedef uint16_t AtlasFrontRow;
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
static int atlas_add_large(supernodal_frontal_matrix *p,
                           supernodal_frontal_matrix *c,AtlasFrontRow *map)
{
    AtlasFrontRow offset[32768];
    const int n=c->up_size, w=p->sn_size, u=p->up_size;
    if (n<0 || n>32768 || p->n<1 || p->n>32768 || n>p->n) return 0;
    for (int i=0;i<p->n;i++) map[p->rowind[i]]=(AtlasFrontRow)i;
    for (int i=0;i<n;i++) {
        int k=map[c->up_vertices[i]];
        if (k>=p->n || p->rowind[k]!=c->up_vertices[i]) return 0;
        offset[i]=(AtlasFrontRow)k;
    }
    /* The lookup from a child column to the parent front is fixed for all
     * its contributions. Move it out of the triangular inner loop. */
    for (int j=0;j<n;j++) {
        const int col=offset[j];
        const double *a=c->SFM_U+(size_t)n*j;
        for (int i=j;i<n;i++) {
            const int row=offset[i], lo=row<col?row:col, hi=row<col?col:row;
            if (hi<w) p->SFM_F1[(size_t)w*lo+hi]+=a[i];
            else if (lo<w) p->SFM_F2[(size_t)u*lo+hi-w]+=a[i];
            else p->SFM_U[(size_t)u*(lo-w)+hi-w]+=a[i];
        }
    }
    return 1;
}
static int agv_merge(supernodal_frontal_matrix *p,supernodal_frontal_matrix *c,AtlasFrontRow *map)
{
    int n=c->up_size,w=p->sn_size,u=p->up_size;
    if(n>192)return 0;
    int idx[192],lead[192],trail[192],nf=0,nu=0;
    for(int k=0;k<p->n;k++)map[p->rowind[k]]=k;
    for(int i=0;i<n;i++) {
        int k=map[c->up_vertices[i]];
        if(k<0 || k>=p->n || p->rowind[k]!=c->up_vertices[i])return 0;
        idx[i]=k;
        if(k<w)lead[nf++]=i;
        else trail[nu++]=i;
    }
    int fb=0,ub=0;
    for(int j=0;j<n;j++) {
        const double *v=c->SFM_U+n*j;
        int k=idx[j];
        if(k<w){
            for(int z=fb;z<nf;z++){
                int i=lead[z],t=idx[i],lo=k<t?k:t,hi=k<t?t:k;
                p->SFM_F1[w*lo+hi]+=v[i];
            }
            fb++;
            int s=u*k;
            for(int z=ub;z<nu;z++){
                int i=trail[z];p->SFM_F2[s+(idx[i]-w)]+=v[i];
            }
        } else {
            k-=w;
            for(int z=ub;z<nu;z++){
                int i=trail[z],t=idx[i]-w,lo=k<t?k:t,hi=k<t?t:k;
                p->SFM_U[u*lo+hi]+=v[i];
            }
            ub++;
            for(int z=fb;z<nf;z++){
                int i=lead[z];p->SFM_F2[u*idx[i]+k]+=v[i];
            }
        }
    }
    return 1;
}

static int
ala_front_factor(int sn,
				     int* firstcol_in_supernode,
				     int sn_size,
				     taucs_ccs_matrix* A,
				     supernodal_frontal_matrix* mtr,
				     AtlasFrontRow* bitmap,
				     supernodal_factor_matrix* snL)
{
  int i,j;
  int* ind;
  taucs_datatype* re;
  int INFO = 0;

  /* creating transform for real indices */
  for(i=0;i<mtr->sn_size;i++) bitmap[mtr->sn_vertices[i]] = i;
  for(i=0;i<mtr->up_size;i++) bitmap[mtr->up_vertices[i]] = mtr->sn_size + i;

  /* adding sn_size column of A to first sn_size column of frontal matrix */

  for(j=0;j<(mtr->sn_size);j++) {
    ind = &(A->rowind[A->colptr[*(firstcol_in_supernode+j)]]);
    re  = &(A->taucs_values[A->colptr[*(firstcol_in_supernode+j)]]); 
    for(i=0;
	i < A->colptr[*(firstcol_in_supernode+j)+1] 
            - A->colptr[*(firstcol_in_supernode+j)];
	i++) {
      if (bitmap[ind[i]] < mtr->sn_size)
	mtr->SFM_F1[ (mtr->sn_size)*j + bitmap[ind[i]]] =
	  taucs_add( mtr->SFM_F1[ (mtr->sn_size)*j + bitmap[ind[i]]] , re[i] );
      else
	mtr->SFM_F2[ (mtr->up_size)*j + bitmap[ind[i]] - mtr->sn_size] =
	  taucs_add( mtr->SFM_F2[ (mtr->up_size)*j + bitmap[ind[i]] - mtr->sn_size] , re[i] );
    }
  }

  /* we use the BLAS through the Fortran interface */

  /* solving of lower triangular system for L */
  if (mtr->sn_size) {
    /*
    taucs_potrf ("LOWER",
		 &(mtr->sn_size),
		 mtr->SFM_F1,&(mtr->sn_size),
		 &INFO);
    */
    if (mtr->sn_size<=64) INFO=agv_lower64(mtr->SFM_F1,mtr->sn_size);
    else {
        spawn taucs_cilk_potrf ("LOWER",
		 &(mtr->sn_size),
		 mtr->SFM_F1,&(mtr->sn_size),
		 &INFO);
    }
    sync;
  }


  if (INFO) {
    taucs_printf("sivan %d %d\n",sn,sn_size);
    taucs_printf("\t\tLL^T Factorization: Matrix is not positive definite.\n");
    taucs_printf("\t\t                    nonpositive pivot in column %d\n",
		 (INFO > 0 && INFO <= mtr->sn_size) ? mtr->sn_vertices[INFO-1] : -1);
    return -1;
  }

  /* getting completion for found columns of L */
  if (mtr->up_size && mtr->sn_size) {

    spawn taucs_cilk_trsm ("Right",
			   "Lower",
			   "Conjugate",
			   "No unit diagonal",
			   &(mtr->up_size),&(mtr->sn_size),
			   &taucs_one_const,
			   mtr->SFM_F1,&(mtr->sn_size),
			   mtr->SFM_F2,&(mtr->up_size));
    sync;
    /*
    taucs_trsm ("Right",
		"Lower",
		"Conjugate",
		"No unit diagonal",
		&(mtr->up_size),&(mtr->sn_size),
		&taucs_one_const,
		mtr->SFM_F1,&(mtr->sn_size),
		mtr->SFM_F2,&(mtr->up_size));
    */
  }

  (snL->sn_blocks   )[sn] = mtr->SFM_F1;
  (snL->sn_blocks_ld)[sn] = mtr->sn_size;

  (snL->up_blocks   )[sn] = mtr->SFM_F2;
  (snL->up_blocks_ld)[sn] = mtr->up_size;
  /* printf("*** sn=%d up_ld=%d (%d)\n",sn,mtr->up_size,(snL->up_vertex_ptr)[sn+1] - (snL->up_vertex_ptr)[sn]);*/

  /* computation of updated part of frontal matrix */
  if (mtr->up_size && mtr->sn_size) {
    spawn taucs_cilk_herk ("Lower",
			   "No Conjugate",
			   &(mtr->up_size),&(mtr->sn_size),
			   &taucs_minusone_real_const,
			   mtr->SFM_F2,&(mtr->up_size),
			   &taucs_one_real_const,
			   mtr->SFM_U, &(mtr->up_size));
    sync;
  }

  mtr->SFM_F1 = NULL; /* so we don't free twice */
  mtr->SFM_F2 = NULL; /* so we don't free twice */

  return 0;
 }
/* Temporary bytes, shared between all factor and solve calls. Leave the
 * existing numeric blocks in their original owner. Decline excess requests
 * before changing anything. This limit does not charge the native solver. */
#include <stdint.h>
#include "../../../src/common/ves_pool.h"
static size_t atlas_bytes;
static int atlas_take(size_t bytes)
{
    int ok = 0;
    const size_t limit = (size_t)8 << 30;
#pragma omp critical(ves_layer_workspace)
    {
        if (bytes <= limit - atlas_bytes) { atlas_bytes += bytes; ok = 1; }
    }
    return ok;
}
static void atlas_give(size_t bytes)
{
#pragma omp critical(ves_layer_workspace)
    { atlas_bytes -= bytes; }
}

/* Reuse only a numeric factor already owned by an unchanged CCS pattern.
 * The factor remains sole owner of every sn/up block. No pointer in the
 * symbolic tree is redirected to the temporary update workspace. */
static int atlas_front_peak(supernodal_factor_matrix *L, int i, size_t active, size_t *maxp, unsigned depth)
{
    if (depth>1024 || i<0 || i>=L->n_sn) return 1;
    int w=L->sn_size[i], n=L->sn_up_size[i];
    if (w<=0 || n<w || n>8192 || !L->sn_blocks[i] || L->sn_blocks_ld[i]!=w ||
        (n>w && (!L->up_blocks[i] || L->up_blocks_ld[i]!=n-w))) return 1;
    active+=(size_t)(n-w)*(n-w);
    if (active>8u*1024u*1024u) return 1;
    if (active>*maxp) *maxp=active;
    for (int child=L->first_child[i]; child!=-1; child=L->next_child[child])
        if (atlas_front_peak(L,child,active,maxp,depth+1)) return 1;
    return 0;
}

static int atlas_refill_branch(taucs_ccs_matrix *A, supernodal_factor_matrix *L, int i,
                               supernodal_frontal_matrix *parent, AtlasFrontRow *map, double *updates,double *keep)
{
    int w=L->sn_size[i], n=L->sn_up_size[i], u=n-w;
    supernodal_frontal_matrix m;
    m.sn_size=w; m.n=n; m.up_size=u;
    m.sn_vertices=m.rowind=L->sn_struct[i];
    m.up_vertices=m.rowind+w;
    m.SFM_F1=L->sn_blocks[i];
    m.SFM_F2=L->up_blocks[i];
    m.SFM_U=u?(keep?keep:updates):NULL;
    memset(m.SFM_F1,0,(size_t)w*w*sizeof(double));
    if (u) {
        memset(m.SFM_F2,0,(size_t)u*w*sizeof(double));
        memset(m.SFM_U,0,(size_t)u*u*sizeof(double));
        if(!keep)updates+=(size_t)u*u;
    }
    /* The children contribute in exactly the normal serial order. The
     * child's update can be recycled as soon as it has been added. */
    for (int child=L->first_child[i]; child!=-1; child=L->next_child[child])
        if (atlas_refill_branch(A,L,child,&m,map,updates,NULL)) return -1;
    if (ala_front_factor(i,m.rowind,w,A,&m,map,L)) return -1;
    if (parent && !(parent->n<=8192 && agv_merge(parent,&m,map)))
            if (!atlas_add_large(parent,&m,map)) return -1;
    return 0;
}

/* Independent branches retain their root update for the parent. */
#define ATLAS_CUT_LIMIT 192
typedef struct AtlasSubtree {
    double weight;
    uint32_t peak; /* checked below before narrowing */
    int visited;
    double *ready;
} AtlasSubtree;

/* After amalgamation TAUCS keeps the old node numbers. Index arrays
 * by that range, but count only reachable fronts as numeric work.
 * Limits are per factor except for the existing atlas_take reservation. */
#define ATLAS_LIVE_LIMIT 12000000u
#define ATLAS_WIDE_COLUMNS 120000000
#define ATLAS_INITIAL_LIMIT 6000000u

static int atlas_slots_fit(int columns, int slots)
{
    return sizeof(size_t) >= 8 && columns > 0 && columns <= ATLAS_WIDE_COLUMNS &&
        slots > 0 && slots <= columns &&
        (size_t)slots <= ((size_t)1 << 30) / sizeof(AtlasSubtree);
}

static int atlas_front_fits(size_t live)
{
    return live > 0 && live <= ATLAS_LIVE_LIMIT;
}

typedef struct AtlasCut {
    int root;
    int rc;
    double weight;
    double *buffer;
    size_t start;
    uint32_t kept;
} AtlasCut;

typedef struct AtlasForest {
    AtlasSubtree *info;
    double low, high;
    size_t count, extra;
    size_t longest,total_stack,lane;
    int tasks, solve_only;
    AtlasCut cuts[ATLAS_CUT_LIMIT];
} AtlasForest;

static int atlas_measure(supernodal_factor_matrix *L, int i, AtlasForest *p, unsigned depth)
{
    if (depth>1024 || i<0 || i>=L->n_sn || p->info[i].visited) return 1;
    AtlasSubtree *a=p->info+i;
    if (!atlas_front_fits(++p->count)) return 1;
    a->visited=1;
    int w=L->sn_size[i], n=L->sn_up_size[i], u=n-w;
    if (w<=0 || n<w || n>32768 || !L->sn_struct[i] ||
        !L->sn_blocks[i] || L->sn_blocks_ld[i]!=w ||
        (u && (!L->up_blocks[i] || L->up_blocks_ld[i]!=u))) return 1;
    size_t below=0;
    a->weight=(double)w*((double)w*w/3. + (double)u*n) + 2.*u*u + 24.*n + 64.;
    for (int c=L->first_child[i]; c!=-1; c=L->next_child[c]) {
        if (atlas_measure(L,c,p,depth+1)) return 1;
        a->weight+=p->info[c].weight;
        if (below<p->info[c].peak) below=p->info[c].peak;
    }
    size_t peak=below+(size_t)u*u;
    if (peak>256u*1024u*1024u) return 1;
    a->peak=(uint32_t)peak;
    return 0;
}

/* Offsets count doubles. A checked front needs at most 2^28
 * of them. At most 192 such trees per wave, on a 64-bit host. */
static size_t atlas_remaining_peak(const supernodal_factor_matrix *L,int i,const AtlasSubtree *v)
{
    if(v[i].visited!=1)return 0;
    size_t child=0;
    for(int k=L->first_child[i];k!=-1;k=L->next_child[k]){
        size_t q=atlas_remaining_peak(L,k,v);
        if(q>child)child=q;
    }
    size_t u=(size_t)(L->sn_up_size[i]-L->sn_size[i]);
    return u*u+child;
}

#define ATLAS_KEEP_LIMIT (((size_t)7<<30)/sizeof(double))
static int atlas_keep_root(AtlasForest *p,const supernodal_factor_matrix *L,
                           int pos,int i,size_t peak)
{
    AtlasCut *cut=p->cuts+pos;
    size_t u=(size_t)(L->sn_up_size[i]-L->sn_size[i]);
    size_t root=u*u;
    if(peak<root || peak>p->info[i].peak || root>ATLAS_KEEP_LIMIT-p->extra)return 1;
    cut->kept=(uint32_t)root;
    cut->start=p->total_stack;
    p->extra+=root;
    p->total_stack+=peak-root;
    if(peak-root>p->longest)p->longest=peak-root;
    return 0;
}

/* Each active task either owns its section of the wave's stack space
 * or borrows one complete stack from its worker slot. Pick the smaller
 * upper bound. The slot set may shrink on replay, never grow. */
static size_t atlas_wave_stack(AtlasForest *p,size_t workers)
{
    p->lane=p->longest*workers<p->total_stack?p->longest:0;
    return p->lane?p->lane*workers:p->total_stack;
}

static size_t atlas_shared_stack(AtlasForest *p,AtlasForest *more,
                                 int waves,int workers,size_t top)
{
    size_t n=atlas_wave_stack(p,workers);
    if(n<top)n=top;
    for(int j=0;j<waves;j++){
        size_t t=atlas_wave_stack(more+j,workers);
        if(n<t)n=t;
    }
    return n;
}
static int atlas_divide(supernodal_factor_matrix *L, int i, AtlasForest *p)
{
    AtlasSubtree *s=p->info+i;
    if (s->weight<p->low) return 0;
    if (s->weight<=p->high || L->first_child[i]==-1) {
        if (p->tasks==ATLAS_CUT_LIMIT) return 1;
        int pos=p->tasks++;
        while (pos>0 && p->cuts[pos-1].weight<s->weight) {
            p->cuts[pos]=p->cuts[pos-1];
            --pos;
        }
        p->cuts[pos].root=i;
        p->cuts[pos].weight=s->weight;
        if (p->solve_only) return 0;
        return atlas_keep_root(p,L,pos,i,s->peak);
    }
    for (int c=L->first_child[i]; c!=-1; c=L->next_child[c])
        if (atlas_divide(L,c,p)) return 1;
    return 0;
}

static int atlas_finish_branch(taucs_ccs_matrix *A, supernodal_factor_matrix *L, int i,
                               supernodal_frontal_matrix *parent, AtlasFrontRow *map, double *updates, AtlasSubtree *info,double *keep)
{
    int w=L->sn_size[i], n=L->sn_up_size[i], u=n-w;
    supernodal_frontal_matrix m;
    m.sn_size=w; m.n=n; m.up_size=u;
    m.sn_vertices=m.rowind=L->sn_struct[i];
    m.up_vertices=m.rowind+w;
    if (info[i].ready) {
        m.SFM_F1=m.SFM_F2=NULL;
        m.SFM_U=u?info[i].ready:NULL;
        if (parent && !(parent->n<=8192 && agv_merge(parent,&m,map)))
            if (!atlas_add_large(parent,&m,map)) return -1;
        return 0;
    }
    m.SFM_F1=L->sn_blocks[i];
    m.SFM_F2=L->up_blocks[i];
    m.SFM_U=u?(keep?keep:updates):NULL;
    memset(m.SFM_F1,0,(size_t)w*w*sizeof(double));
    if (u) {
        memset(m.SFM_F2,0,(size_t)u*w*sizeof(double));
        memset(m.SFM_U,0,(size_t)u*u*sizeof(double));
        if(!keep)updates+=(size_t)u*u;
    }
    /* The children contribute in exactly the normal serial order. The
     * child's update can be recycled as soon as it has been added. */
    for (int child=L->first_child[i]; child!=-1; child=L->next_child[child])
        if (atlas_finish_branch(A,L,child,&m,map,updates,info,NULL)) return -1;
    if (ala_front_factor(i,m.rowind,w,A,&m,map,L)) return -1;
    if (parent && !(parent->n<=8192 && agv_merge(parent,&m,map)))
            if (!atlas_add_large(parent,&m,map)) return -1;
    return 0;
}

/* Run the same factor cut on the existing assembly helper pool. The caller
 * owns slot zero and no younger run may reuse a live slot's private map. */
typedef struct {
    taucs_ccs_matrix *A;
    supernodal_factor_matrix *L;
    AtlasForest *forest;
    AtlasFrontRow *maps;
    size_t stride;
    double *stack;
} AtlasLendFactor;

static void atlas_lend_factor(void *ctx,size_t start,size_t end,int id)
{
    AtlasLendFactor *p=ctx;
    for (size_t j=start;j<end;++j) {
        AtlasCut *task=p->forest->cuts+j;
        double *stack=p->stack+(p->forest->lane?p->forest->lane*id:task->start);
        int i=task->root;
        task->rc=atlas_refill_branch(p->A,p->L,i,NULL,p->maps+p->stride*id,stack,p->forest->info[i].ready);
    }
}

static int atlas_wave_divide(supernodal_factor_matrix *L, int i, AtlasForest *p)
{
    AtlasSubtree *s=p->info+i;
    if (s->visited!=1 || s->weight<=p->low) return 0;
    if (s->weight<=p->high) {
        if (p->tasks==ATLAS_CUT_LIMIT) return 1;
        int pos=p->tasks++;
        while (pos>0 && p->cuts[pos-1].weight<s->weight) {
            p->cuts[pos]=p->cuts[pos-1];
            --pos;
        }
        p->cuts[pos].root=i;
        p->cuts[pos].weight=s->weight;
        return atlas_keep_root(p,L,pos,i,atlas_remaining_peak(L,i,p->info));
    }
    for (int c=L->first_child[i]; c!=-1; c=L->next_child[c])
        if (atlas_wave_divide(L,c,p)) return 1;
    return 0;
}

/* A second cut stops at every already scheduled descendant.
 * Within one cut, roots have disjoint subtrees. Only the owner publishes
 * output pointers, and only after every task of the cut has joined. */
static int atlas_wave_plan(supernodal_factor_matrix *L,AtlasForest *p,
                           AtlasForest *more,int limit,double total,size_t *extra)
{
    for (int j=0;j<p->tasks;++j) p->info[p->cuts[j].root].visited=2;
    double high=p->high;
    int waves=0;
    for (int z=0;z<limit;++z) {
        AtlasForest *next=more+waves;
        memset(next,0,sizeof(*next));
        next->info=p->info;
        next->low=high;
        high=high*3.5;
        if (high>0.495*total) high=0.495*total;
        if (high<=next->low) break;
        next->high=high;
        for (int c=L->first_child[L->n_sn];c!=-1;c=L->next_child[c])
            if (atlas_wave_divide(L,c,next)) return waves;
        if (next->tasks<2) continue;
        /* The retained child updates and all scratch fit the existing cap. */
        if (next->extra>ATLAS_KEEP_LIMIT-*extra) break;
        for (int j=0;j<next->tasks;++j) {
            AtlasSubtree *s=p->info+next->cuts[j].root;
            s->visited=2;
        }
        *extra+=next->extra;
        ++waves;
    }
    return waves;
}

static void atlas_wave_worker(void *ctx,size_t start,size_t end,int id)
{
    AtlasLendFactor *p=ctx;
    /* Outlying branches outlast the first wave. Borrow only from the
     * same bounded pool. Keep the branch's private scratch live until
     * the last kernel returns. The root has its own timing counters. */
    int saved=ala_front_share(VesPool_share() >= 3 ? 2 : 0);
    for (size_t j=start;j<end;++j) {
        AtlasCut *task=p->forest->cuts+j;
        double *stack=p->stack+(p->forest->lane?p->forest->lane*id:task->start);
        task->rc=atlas_finish_branch(p->A,p->L,task->root,NULL,
                                     p->maps+p->stride*id,stack,p->forest->info,task->buffer);
    }
    ala_front_share(saved);
}


typedef struct {
    supernodal_factor_matrix *factor;
    taucs_ccs_matrix *values;
    AtlasForest first, more[2];
    int waves, workers, slots, n;
    size_t stride, held;
    double *work;
    AtlasFrontRow *maps;
} AtlasLayout;

/* Only the owning factor can hold a layout. The buffers are still charged
 * to the process budget. Retain at most half of that budget across steps.
 * Other callers can use the uncached executor under the original limits. */
static size_t atlas_layout_bytes;
static int atlas_layout_claim(size_t bytes)
{
    int ok=0;
    const size_t limit=(size_t)4<<30;
#pragma omp critical(ves_layer_workspace)
    {
        if (bytes<=limit-atlas_layout_bytes && sizeof(AtlasLayout)<=((size_t)8<<30)-atlas_bytes) {
            atlas_layout_bytes+=bytes;
            atlas_bytes+=sizeof(AtlasLayout);
            ok=1;
        }
    }
    return ok;
}

static void atlas_layout_return(size_t bytes)
{
#pragma omp critical(ves_layer_workspace)
    {
        atlas_layout_bytes-=bytes;
        atlas_bytes-=sizeof(AtlasLayout);
    }
}

void taucs_datlas_drop_layout(void **slot)
{
    if (slot && *slot) {
        AtlasLayout *v=(AtlasLayout*)*slot;
        size_t held=v->held;
        *slot=NULL;
        taucs_free(v->work);
        taucs_free(v->first.info);
        taucs_free(v);
        atlas_give(held-sizeof(AtlasLayout));
        atlas_layout_return(held);
    }
}

static int atlas_execute_layout(taucs_ccs_matrix *A,supernodal_factor_matrix *L,
                 AtlasForest *p,AtlasForest *more,int waves,int workers,
                 double *work,AtlasFrontRow *maps,size_t stride)
{
    int team;
    /* The first cut writes all its own root contributions afresh. A
     * later cut is visible to parents only after this run's workers have
     * completed it, even if it shared the buffer on an earlier run. */
    for (int z=0;z<waves;++z) {
        AtlasForest *q=more+z;
        for (int j=0;j<q->tasks;++j) {
            p->info[q->cuts[j].root].ready=NULL;
            q->cuts[j].rc=-1;
        }
    }
    for (int j=0;j<p->tasks;++j) p->cuts[j].rc=-1;
    int jobs=p->tasks;
    AtlasLendFactor ctx={A,L,p,maps,stride,work};
    team=VesPool_run((size_t)jobs,1,atlas_lend_factor,&ctx,workers-1);
    if (team<1 || team>workers) return -1;
    for (int j=0;j<p->tasks;++j) {
        if (p->cuts[j].rc) return -1;
    }
    for (int z=0;z<waves;++z) {
        AtlasForest *q=more+z;
        AtlasLendFactor other={A,L,q,maps,stride,work};
        int t=VesPool_run((size_t)q->tasks,1,atlas_wave_worker,&other,workers-1);
        if (t<1 || t>workers) return -1;
        for (int k=0;k<q->tasks;++k) {
            AtlasCut *a=q->cuts+k;
            AtlasSubtree *s=p->info+a->root;
            if (a->rc || s->ready || !a->buffer) return -1;
            s->ready=a->buffer;
        }
    }
    int prior=ala_front_share(1),result=0;
    for (int c=L->first_child[L->n_sn]; c!=-1; c=L->next_child[c])
        if (atlas_finish_branch(A,L,c,NULL,maps,work,p->info,NULL)) { result=-1; break; }
    ala_front_share(prior);
    ala_front_report(L->n,"root");
    return result;
}

/* Reserve scratch for concurrently active large factors. Never charge
 * this capacity to a saved layout, or keep it between numeric passes.
 * Fail closed when placement or the available memory cannot be read. */
#if defined(__linux__) && defined(__aarch64__)
static int atlas_unlimited_group(void)
{
    char group[768],path[896],setting[64];
    FILE *f=fopen("/proc/self/cgroup","r");
    if(!f)return 0;
    int ok=fgets(group,sizeof group,f)!=NULL && !strncmp(group,"0::/",4)
        && strchr(group,'\n') && !strstr(group,"..") && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    if(!ok)return 0;
    *strchr(group,'\n')=0;
    char *p=group+3;
    while(p[1]){
        int n=snprintf(path,sizeof path,"/sys/fs/cgroup%s/memory.max",p);
        if(n<0 || n>=(int)sizeof path || !(f=fopen(path,"r")))return 0;
        ok=fgets(setting,sizeof setting,f)!=NULL && !strcmp(setting,"max\n");
        fclose(f);
        if(!ok)return 0;
        char *slash=strrchr(p,'/');
        if(!slash)return 0;
        if(slash==p)break;
        *slash=0;
    }
    return 1;
}
static int atlas_host_space(void)
{
    char line[256];
    unsigned long long total=0,available=0,nearby=0,unused=0,clean=0,dirty=0,writing=0;
    FILE *f=fopen("/proc/meminfo","r");
    if(!f)return 0;
    while(fgets(line,sizeof line,f)){
        if(sscanf(line,"MemTotal: %llu kB",&total)==1)continue;
        if(sscanf(line,"MemAvailable: %llu kB",&available)==1)continue;
    }
    int ok=!ferror(f);
    fclose(f);
    if(!ok || total<(512ull<<20) || available<(208ull<<20))return 0;
    f=fopen("/sys/devices/system/node/node0/meminfo","r");
    if(!f)return 0;
    while(fgets(line,sizeof line,f)){
        if(sscanf(line,"Node 0 MemTotal: %llu kB",&nearby)==1)continue;
        if(sscanf(line,"Node 0 MemFree: %llu kB",&unused)==1)continue;
        if(sscanf(line,"Node 0 Inactive(file): %llu kB",&clean)==1)continue;
        if(sscanf(line,"Node 0 Dirty: %llu kB",&dirty)==1)continue;
        if(sscanf(line,"Node 0 Writeback: %llu kB",&writing)==1)continue;
    }
    ok=!ferror(f);fclose(f);
    return ok && nearby>=(384ull<<20) && unused+clean>=(64ull<<20)+dirty+writing
        && atlas_unlimited_group();
}
#else
static int atlas_host_space(void){return 0;}
#endif
static size_t atlas_temp_bytes;
static int atlas_temp_take(size_t amount,int n,int *allowed,int *temporary)
{
    *temporary=0;
    if(atlas_take(amount))return 1;
    if(n<4000000 || sizeof(size_t)<8)return 0;
    if(*allowed<0)*allowed=atlas_host_space();
    if(!*allowed)return 0;
#pragma omp critical(ves_layer_workspace)
    {
        if(amount<=((size_t)16<<30)-atlas_temp_bytes){
            atlas_temp_bytes+=amount;
            *temporary=1;
        }
    }
    return *temporary;
}
static void atlas_temp_give(size_t amount,int temporary)
{
    if(!temporary){atlas_give(amount);return;}
#pragma omp critical(ves_layer_workspace)
    {atlas_temp_bytes-=amount;}
}
static int atlas_plan_or_run(taucs_ccs_matrix *A,supernodal_factor_matrix *L,int workers,void **slot)
{
    if (workers<2 || workers>12 || !atlas_slots_fit(L->n,L->n_sn) ||
        !L->sn_size || !L->sn_struct || !L->sn_up_size || !L->first_child || !L->next_child ||
        !L->sn_blocks_ld || !L->up_blocks_ld) return 1;
    AtlasForest p={0};
    int rc=1;
    size_t peak=0,bytes=0,meta=sizeof(AtlasSubtree)*(size_t)L->n_sn;
    double total=0.;
    double *work=NULL;
    AtlasFrontRow *maps=NULL;
    size_t stride=((size_t)L->n+32)&~(size_t)31;
    int allowed=-1,meta_temp=0,work_temp=0;
    if(!atlas_temp_take(meta,L->n,&allowed,&meta_temp)){
        if(L->n>=4000000)fprintf(stderr,"[layer scratch] n=%d mode=no-metadata bytes=%zu\n",L->n,meta);
        return 1;
    }
    p.info=(AtlasSubtree*)taucs_malloc(meta);
    if (!p.info) { atlas_temp_give(meta,meta_temp); return 1; }
    memset(p.info,0,meta);
    for (int c=L->first_child[L->n_sn]; c!=-1; c=L->next_child[c]) {
        if (atlas_measure(L,c,&p,0)) goto done;
        total+=p.info[c].weight;
        if (p.info[c].peak>peak) peak=p.info[c].peak;
    }
    if (!p.count || p.count>(size_t)L->n_sn) goto done;
    p.low=total/(ATLAS_CUT_LIMIT-1);
    p.high=total/(workers*3.);
    for (int c=L->first_child[L->n_sn]; c!=-1; c=L->next_child[c])
        if (atlas_divide(L,c,&p)) goto done;
    if (p.tasks<workers) goto done;
    /* Use the coarsest available parallel plan. Drop one level at
     * a time if the process-wide workspace is busy. Plans never change
     * after the first numeric block is written. */
    size_t extra=p.extra;
    AtlasForest more[2];
    int waves=atlas_wave_plan(L,&p,more,2,total,&extra);
    for (;;) {
        /* The branches do not depend on the number of workers that
         * execute them. Acquire only as many independent maps as fit.
         * No writes to the factor precede the final allocation. */
        for (int use=workers;use>=2;--use) {
            size_t shared=atlas_shared_stack(&p,more,waves,use,peak);
            bytes=(shared+extra)*sizeof(double)+stride*use*sizeof(AtlasFrontRow);
            if (bytes+meta>((size_t)7<<30) || !atlas_temp_take(bytes,L->n,&allowed,&work_temp)) continue;
            work=(double*)taucs_malloc(bytes);
            if (work) { peak=shared;workers=use;break; }
            atlas_temp_give(bytes,work_temp);
            break;
        }
        if (work) break;
        if (!waves) goto done;
        extra-=more[--waves].extra;
    }
    if(L->n>=4000000)
        fprintf(stderr,"[layer scratch] n=%d mode=parallel workers=%d waves=%d bytes=%zu transient=%zu live=%zu\n",
            L->n,workers,waves,bytes+meta,(meta_temp?meta:0)+(work_temp?bytes:0),p.count);
    size_t offset=peak;
    for (int j=0;j<p.tasks;++j) {
        AtlasSubtree *s=p.info+p.cuts[j].root;
        if(p.cuts[j].kept>peak+extra-offset)goto done;
        s->ready=work+offset;
        offset+=p.cuts[j].kept;
    }
    if (offset!=peak+p.extra) goto done;
    for (int z=0;z<waves;++z) {
        AtlasForest *q=more+z;
        for (int k=0;k<q->tasks;++k) {
            AtlasCut *a=q->cuts+k;
            AtlasSubtree *s=p.info+a->root;
            if (s->ready || a->kept>peak+extra-offset) goto done;
            a->buffer=work+offset;
            offset+=a->kept;
        }
    }
    if (offset!=peak+extra) goto done;
    maps=(AtlasFrontRow*)(work+offset);
    rc=atlas_execute_layout(A,L,&p,more,waves,workers,work,maps,stride);
    if (slot && !rc && !*slot && workers>=2 && !meta_temp && !work_temp) {
        size_t held=meta+bytes+sizeof(AtlasLayout);
        if (atlas_layout_claim(held)) {
            AtlasLayout *v=(AtlasLayout*)taucs_malloc(sizeof(AtlasLayout));
            if (!v) atlas_layout_return(held);
            else {
                v->factor=L;
                v->values=A;
                v->first=p;
                v->waves=waves; v->workers=workers;
                v->slots=L->n_sn; v->n=L->n;
                v->held=held; v->stride=stride;
                v->work=work; v->maps=maps;
                for (int z=0;z<waves;++z) v->more[z]=more[z];
                *slot=v;
                return 0;
            }
        }
    }
done:
    if(rc && L->n>=4000000)
        fprintf(stderr,"[layer scratch] n=%d mode=decline rc=%d live=%zu cuts=%d peak=%zu bottom=%zu\n",
                L->n,rc,p.count,p.tasks,peak*sizeof(double),p.extra*sizeof(double));
    if (work) { taucs_free(work); atlas_temp_give(bytes,work_temp); }
    taucs_free(p.info);
    atlas_temp_give(meta,meta_temp);
    return rc;
}

/* 1 leaves all old blocks intact for the usual free and refactor path.
 * -1 requires the caller to discard every numeric block, including those
 * not reached after a bad pivot. The symbolic factor remains reusable. */
static int atlas_normal_refill(taucs_ccs_matrix *,void *,int);

static int atlas_refill_parallel(taucs_ccs_matrix *A,supernodal_factor_matrix *L,int workers)
{
    return atlas_plan_or_run(A,L,workers,NULL);
}

int taucs_datlas_refill(taucs_ccs_matrix *,void *);
int taucs_datlas_layout_refill(taucs_ccs_matrix *A,void *matrix,void **slot)
{
    supernodal_factor_matrix *L=(supernodal_factor_matrix*)matrix;
    if (!slot) return taucs_datlas_refill(A,matrix);
    if (!A || !L || L->n<65536 || A->n!=L->n || !L->sn_blocks || !L->up_blocks) {
        taucs_datlas_drop_layout(slot);
        return taucs_datlas_refill(A,matrix);
    }
    int spares=VesPool_share();
    int workers=spares>=11?12:1+spares;
    AtlasLayout *v=(AtlasLayout*)*slot;
    if (v && (workers<2 || v->factor!=L || v->values!=A || v->n!=A->n ||
              v->slots!=L->n_sn || workers>v->workers)) {
        taucs_datlas_drop_layout(slot);
        v=NULL;
    }
    if (v) {
        int rc=atlas_execute_layout(A,L,&v->first,v->more,v->waves,workers,
                                    v->work,v->maps,v->stride);
        if (rc) taucs_datlas_drop_layout(slot);
        return rc;
    }
    if (workers>1) {
        int rc=atlas_plan_or_run(A,L,workers,slot);
        if (rc!=1) return rc;
    }
    /* Allocation, branching or workspace refusal happened before any
     * write. Continue through the original serial fallback. */
    return atlas_normal_refill(A,matrix,1);
}

int taucs_datlas_refill(taucs_ccs_matrix *A, void *factor)
{
    return atlas_normal_refill(A,factor,0);
}

static int atlas_normal_refill(taucs_ccs_matrix *A,void *factor,int serial)
{
    supernodal_factor_matrix *L=(supernodal_factor_matrix *)factor;
    if (!A || !L || L->n!=A->n || L->n<=0 || L->n>ATLAS_WIDE_COLUMNS || L->n_sn<=0 ||
        L->n_sn>L->n || !L->sn_blocks || !L->up_blocks) return 1;
    if (!serial && L->n>=65536) {
        int helpers=VesPool_share();
        if (helpers>0) {
            int check=atlas_refill_parallel(A,L,helpers>=11?12:helpers+1);
            if (check!=1) return check;
        }
    }
    /* The small serial path has no new input range. */
    if (L->n>64000000) return 1;
    size_t maxp=0;
    for (int child=L->first_child[L->n_sn]; child!=-1; child=L->next_child[child])
        if (atlas_front_peak(L,child,0,&maxp,0)) return 1;
    /* Same temporary map used from one leaf to the next. Keep updates
     * 8-byte aligned by placing the row offset array last. */
    size_t bytes=sizeof(double)*maxp + ((size_t)L->n+1)*sizeof(AtlasFrontRow);
    if (!atlas_take(bytes)) return 1;
    double *workspace=(double*)taucs_malloc(bytes);
    if (!workspace) { atlas_give(bytes); return 1; }
    AtlasFrontRow *map=(AtlasFrontRow*)(workspace+maxp);
    int rc=0;
    int prior=ala_front_share(1);
    for (int child=L->first_child[L->n_sn]; child!=-1; child=L->next_child[child])
        if (atlas_refill_branch(A,L,child,NULL,map,workspace,NULL)) { rc=-1; break; }
    ala_front_share(prior);
    ala_front_report(L->n,"single-tree");
    taucs_free(workspace);
    atlas_give(bytes);
    return rc;
}

/* First numeric pass into a newly computed supernodal symbolic structure.
 * The same branch evaluator initializes each block. Keep TAUCS ownership
 * and its numeric-only free so future solves can use the original API.
 * Return 1 for a clean decline, -1 after a pivot failure, or 0 for success.
 * In the first two cases no new numeric allocation survives this call. */
#ifndef TAUCS_CILK
typedef struct {
    size_t calls, allowance, cols, entries, live;
} AtlasStart;

static double *atlas_start_block(AtlasStart *s,size_t n)
{
    if (s->calls>=s->allowance || !n || n>SIZE_MAX/sizeof(double)) return NULL;
    s->calls++;
    return (double*)taucs_malloc(n*sizeof(double));
}

static int atlas_start_node(supernodal_factor_matrix *L,int i,unsigned depth,AtlasStart *s)
{
    if (depth>1024 || i<0 || i>=L->n_sn || L->sn_blocks[i] || L->up_blocks[i]) return 1;
    int w=L->sn_size[i],n=L->sn_up_size[i];
    if (w<=0 || w>n || n>32768 || !L->sn_struct[i] || n>L->n ||
        (size_t)w>(size_t)L->n-s->cols) return 1;
    if (++s->live>ATLAS_INITIAL_LIMIT) return 1;
    size_t elements=(size_t)w*n;
    if (elements>(((size_t)28<<30)/sizeof(double))-s->entries) return 1;
    s->cols+=w;
    s->entries+=elements;
    L->sn_blocks[i]=atlas_start_block(s,(size_t)w*w);
    if (!L->sn_blocks[i]) return 1;
    L->sn_blocks_ld[i]=w;
    L->up_blocks_ld[i]=n-w;
    if (n>w) {
        L->up_blocks[i]=atlas_start_block(s,(size_t)(n-w)*w);
        if (!L->up_blocks[i]) return 1;
    }
    /* A repeated child or cycle encounters an existing block before
     * its successor can be dereferenced. */
    for (int child=L->first_child[i];child!=-1;child=L->next_child[child])
        if (atlas_start_node(L,child,depth+1,s)) return 1;
    return 0;
}
#endif

static int taucs_datlas_empty_numeric(void *vL)
{
    supernodal_factor_matrix *L=(supernodal_factor_matrix*)vL;
    if (!L || !atlas_slots_fit(L->n,L->n_sn) || !L->sn_blocks || !L->up_blocks) return 0;
    for (int k=0;k<L->n_sn;k++) if (L->sn_blocks[k] || L->up_blocks[k]) return 0;
    return 1;
}

int taucs_datlas_first_group(taucs_ccs_matrix *A,void *vL,int workers)
{
#ifdef TAUCS_CILK
    return 1;
#else
    supernodal_factor_matrix *L=(supernodal_factor_matrix*)vL;
    if (!A || !L || workers<4 || workers>12 || A->n<=0 || A->n>64000000 || A->n!=L->n ||
        (size_t)L->n_sn>(size_t)L->n || !L->sn_size || !L->sn_up_size ||
        !L->sn_blocks_ld || !L->up_blocks_ld || !L->sn_struct ||
        !L->first_child || !L->next_child || !taucs_datlas_empty_numeric(L)) return 1;
    AtlasStart s={0};
    s.allowance=SIZE_MAX;
    int rc=1;
    for (int c=L->first_child[L->n_sn];c!=-1;c=L->next_child[c])
        if (atlas_start_node(L,c,0,&s)) goto done;
    if (s.cols!=(size_t)L->n) goto done;
    rc=atlas_refill_parallel(A,L,workers);
done:
    if (rc) taucs_supernodal_factor_free_numeric(L);
    return rc;
#endif
}

/* Repeated small and medium single-owner group factors. Only the matrix
 * structure and scratch layout survive. Never reuse a numerical result.
 * The input values are private to one assembly solve. */

typedef struct {
    int source, target;
} AtlasValueSlot;

typedef struct {
    int sn,end,begin,stop,nf,nu;
    uint16_t *index;
} AtlasDirectNode;

typedef struct {
    supernodal_factor_matrix *symbolic;
    taucs_ccs_matrix *pattern;
    const int *permutation;
    int n,nnz,slots,used,count,insertions;
    size_t reserved,peak,indices,at;
    AtlasDirectNode *nodes;
    AtlasValueSlot *values;
    uint16_t *locations;
    double *scratch;
} AtlasDirectPlan;

static size_t atlas_direct_live;
static int atlas_direct_charge(size_t bytes)
{
    int ok=0;
    if (bytes>((size_t)192<<20) || !atlas_take(bytes)) return 0;
#pragma omp critical(ves_layer_workspace)
    {
        if (bytes<=((size_t)1536<<20)-atlas_direct_live) {
            atlas_direct_live+=bytes;
            ok=1;
        }
    }
    if (!ok) atlas_give(bytes);
    return ok;
}

static void atlas_direct_release(size_t bytes)
{
#pragma omp critical(ves_layer_workspace)
    { atlas_direct_live-=bytes; }
    atlas_give(bytes);
}

void taucs_datlas_direct_free(void **owner)
{
    if (!owner || !*owner) return;
    AtlasDirectPlan *p=(AtlasDirectPlan*)*owner;
    size_t held=p->reserved;
    *owner=NULL;
    if (p->scratch) taucs_free(p->scratch);
    if (p->locations) taucs_free(p->locations);
    if (p->values) taucs_free(p->values);
    if (p->nodes) taucs_free(p->nodes);
    taucs_free(p);
    atlas_direct_release(held);
}

/* Count exactly the fronts that the old serial path can use. Check the
 * bounds before allocating the plan or writing to a numeric block. */
static int atlas_direct_measure(AtlasDirectPlan *p,int i,size_t active,unsigned depth)
{
    supernodal_factor_matrix *L=p->symbolic;
    if (depth>1024 || i<0 || i>=L->n_sn || ++p->count>L->n_sn || p->count>131072) return 1;
    int w=L->sn_size[i],n=L->sn_up_size[i];
    if (w<=0 || n<w || n>8192 || !L->sn_struct[i] || !L->sn_blocks[i] || L->sn_blocks_ld[i]!=w ||
        (n>w && (!L->up_blocks[i] || L->up_blocks_ld[i]!=n-w))) return 1;
    int u=n-w;
    active+=(size_t)u*u;
    if (active>8u*1024u*1024u) return 1;
    if (active>p->peak) p->peak=active;
    p->indices+=(size_t)3*u;
    if (p->indices>32u*1024u*1024u) return 1;
    for (int c=L->first_child[i]; c!=-1; c=L->next_child[c])
        if (atlas_direct_measure(p,c,active,depth+1)) return 1;
    return 0;
}

static int atlas_direct_build(AtlasDirectPlan *p,int i,int *map,int *inverse)
{
    supernodal_factor_matrix *L=p->symbolic;
    taucs_ccs_matrix *A=p->pattern;
    int w=L->sn_size[i],n=L->sn_up_size[i],u=n-w;
    int *rows=L->sn_struct[i];
    if (p->used>=p->count || (size_t)3*u>p->indices-p->at) return 1;
    int current=p->used++;
    AtlasDirectNode *v=p->nodes+current;
    v->sn=i; v->nf=v->nu=0; v->index=p->locations+p->at;
    p->at+=(size_t)3*u;
    for (int c=L->first_child[i]; c!=-1; c=L->next_child[c])
        if (atlas_direct_build(p,c,map,inverse)) return 1;
    v->end=p->used;
    for (int j=0;j<n;++j) {
        if (rows[j]<0 || rows[j]>=p->n) return 1;
        map[rows[j]]=j;
    }
    for (int j=0;j<n;++j) if (map[rows[j]]!=j) return 1;
    /* Keep every input in the original insertion order. The inverse
     * permutation is consumed exactly once. A negative slot addresses F2. */
    v->begin=p->insertions;
    for (int j=0;j<w;++j) {
        int col=rows[j],first=A->colptr[col],end=A->colptr[col+1];
        if (first<0 || end<=first || end>p->nnz) return 1;
        for (int k=first;k<end;++k) {
            int row=A->rowind[k];
            if (row<0 || row>=p->n || inverse[k]<0 || p->insertions>=p->nnz) return 1;
            int r=map[row];
            if (r<0 || r>=n || rows[r]!=row) return 1;
            AtlasValueSlot *s=p->values+p->insertions++;
            s->source=inverse[k];
            inverse[k]=-1;
            s->target=r<w ? w*j+r : ~(u*j+(r-w));
        }
    }
    v->stop=p->insertions;
    for (int child=current+1;child<v->end;) {
        AtlasDirectNode *c=p->nodes+child;
        int z=L->sn_size[c->sn],m=L->sn_up_size[c->sn]-z;
        int *keys=L->sn_struct[c->sn]+z;
        for (int k=0;k<m;++k) {
            int r=map[keys[k]];
            if (r<0 || r>=n || rows[r]!=keys[k]) return 1;
            c->index[k]=(uint16_t)r;
            if (r<w) c->index[m+c->nf++]=(uint16_t)k;
            else c->index[2*m+c->nu++]=(uint16_t)k;
        }
        if (c->nf+c->nu!=m || c->end<=child || c->end>v->end) return 1;
        child=c->end;
    }
    return 0;
}

static int atlas_direct_prepare(void **owner,supernodal_factor_matrix *L,
                              taucs_ccs_matrix *A,const int *dst)
{
    AtlasDirectPlan seed={0};
    seed.symbolic=L; seed.pattern=A; seed.permutation=dst;
    seed.n=L->n; seed.slots=L->n_sn; seed.nnz=A->colptr[A->n];
    if (seed.nnz<seed.n || seed.nnz>6000000 || A->colptr[0]!=0) return 1;
    for (int c=L->first_child[L->n_sn];c!=-1;c=L->next_child[c]) {
        if (atlas_direct_measure(&seed,c,0,0)) return 1;
        if (L->sn_up_size[c]!=L->sn_size[c]) return 1;
    }
    if (!seed.count) return 1;
    size_t entries=(size_t)seed.nnz*sizeof(AtlasValueSlot);
    size_t nodes=(size_t)seed.count*sizeof(AtlasDirectNode);
    size_t work=(seed.peak+1)*sizeof(double);
    size_t loc=(seed.indices+1)*sizeof(uint16_t);
    size_t tmp=((size_t)seed.n+seed.nnz)*sizeof(int);
    size_t bytes=sizeof(AtlasDirectPlan)+entries+nodes+work+loc;
    if (!atlas_direct_charge(bytes+tmp)) return 1;
    AtlasDirectPlan *p=(AtlasDirectPlan*)taucs_malloc(sizeof(AtlasDirectPlan));
    if (!p) { atlas_direct_release(bytes+tmp); return 1; }
    *p=seed;
    *owner=p;
    p->reserved=bytes;
    int *map=(int*)taucs_malloc(tmp);
    int good=0;
    p->scratch=(double*)taucs_malloc(work);
    p->locations=(uint16_t*)taucs_malloc(loc);
    p->nodes=(AtlasDirectNode*)taucs_malloc(nodes);
    p->values=(AtlasValueSlot*)taucs_malloc(entries);
    if (map && p->scratch && p->locations && p->nodes && p->values) {
        int *inverse=map+p->n;
        for (int i=0;i<p->n;++i) map[i]=-1;
        for (int q=0;q<p->nnz;++q) inverse[q]=-1;
        for (int q=0;q<p->nnz;++q) {
            int j=dst[q];
            if (j<0 || j>=p->nnz || inverse[j]!=-1) goto done;
            inverse[j]=q;
        }
        for (int c=L->first_child[L->n_sn];c!=-1;c=L->next_child[c])
            if (atlas_direct_build(p,c,map,inverse)) goto done;
        good=(p->used==p->count && p->at==p->indices && p->insertions==p->nnz);
    }
done:
    if (map) taucs_free(map);
    atlas_direct_release(tmp);
    if (!good) taucs_datlas_direct_free(owner);
    return !good;
}

static int atlas_direct_factor(int sn,int sn_size,supernodal_frontal_matrix *mtr,
                               supernodal_factor_matrix *snL)
{
  int INFO=0;
  /* we use the BLAS through the Fortran interface */

  /* solving of lower triangular system for L */
  if (mtr->sn_size) {
    /*
    taucs_potrf ("LOWER",
		 &(mtr->sn_size),
		 mtr->SFM_F1,&(mtr->sn_size),
		 &INFO);
    */
    if (mtr->sn_size<=64) INFO=agv_lower64(mtr->SFM_F1,mtr->sn_size);
    else {
        spawn taucs_cilk_potrf ("LOWER",
		 &(mtr->sn_size),
		 mtr->SFM_F1,&(mtr->sn_size),
		 &INFO);
    }
    sync;
  }


  if (INFO) {
    taucs_printf("sivan %d %d\n",sn,sn_size);
    taucs_printf("\t\tLL^T Factorization: Matrix is not positive definite.\n");
    taucs_printf("\t\t                    nonpositive pivot in column %d\n",
		 (INFO > 0 && INFO <= mtr->sn_size) ? mtr->sn_vertices[INFO-1] : -1);
    return -1;
  }

  /* getting completion for found columns of L */
  if (mtr->up_size && mtr->sn_size) {

    spawn taucs_cilk_trsm ("Right",
			   "Lower",
			   "Conjugate",
			   "No unit diagonal",
			   &(mtr->up_size),&(mtr->sn_size),
			   &taucs_one_const,
			   mtr->SFM_F1,&(mtr->sn_size),
			   mtr->SFM_F2,&(mtr->up_size));
    sync;
    /*
    taucs_trsm ("Right",
		"Lower",
		"Conjugate",
		"No unit diagonal",
		&(mtr->up_size),&(mtr->sn_size),
		&taucs_one_const,
		mtr->SFM_F1,&(mtr->sn_size),
		mtr->SFM_F2,&(mtr->up_size));
    */
  }

  (snL->sn_blocks   )[sn] = mtr->SFM_F1;
  (snL->sn_blocks_ld)[sn] = mtr->sn_size;

  (snL->up_blocks   )[sn] = mtr->SFM_F2;
  (snL->up_blocks_ld)[sn] = mtr->up_size;
  /* printf("*** sn=%d up_ld=%d (%d)\n",sn,mtr->up_size,(snL->up_vertex_ptr)[sn+1] - (snL->up_vertex_ptr)[sn]);*/

  /* computation of updated part of frontal matrix */
  if (mtr->up_size && mtr->sn_size) {
    spawn taucs_cilk_herk ("Lower",
			   "No Conjugate",
			   &(mtr->up_size),&(mtr->sn_size),
			   &taucs_minusone_real_const,
			   mtr->SFM_F2,&(mtr->up_size),
			   &taucs_one_real_const,
			   mtr->SFM_U, &(mtr->up_size));
    sync;
  }

  mtr->SFM_F1 = NULL; /* so we don't free twice */
  mtr->SFM_F2 = NULL; /* so we don't free twice */

  return 0;
 }

static void atlas_direct_add(supernodal_frontal_matrix *p,supernodal_frontal_matrix *c,
                             const AtlasDirectNode *node)
{
    int n=c->up_size,w=p->sn_size,u=p->up_size;
    int nf=node->nf,nu=node->nu;
    const uint16_t *idx=node->index,*lead=idx+n,*trail=lead+n;
    int fb=0,ub=0;
    for(int j=0;j<n;j++) {
        const double *v=c->SFM_U+n*j;
        int k=idx[j];
        if(k<w){
            for(int z=fb;z<nf;z++){
                int i=lead[z],t=idx[i],lo=k<t?k:t,hi=k<t?t:k;
                p->SFM_F1[w*lo+hi]+=v[i];
            }
            fb++;
            int s=u*k;
            for(int z=ub;z<nu;z++){
                int i=trail[z];p->SFM_F2[s+(idx[i]-w)]+=v[i];
            }
        } else {
            k-=w;
            for(int z=ub;z<nu;z++){
                int i=trail[z],t=idx[i]-w,lo=k<t?k:t,hi=k<t?t:k;
                p->SFM_U[u*lo+hi]+=v[i];
            }
            ub++;
            for(int z=fb;z<nf;z++){
                int i=lead[z];p->SFM_F2[u*idx[i]+k]+=v[i];
            }
        }
    }
}


static int atlas_direct_walk(AtlasDirectPlan *p,int k,const double *values,
                             supernodal_frontal_matrix *parent,double *work)
{
    const AtlasDirectNode *v=p->nodes+k;
    supernodal_factor_matrix *L=p->symbolic;
    int i=v->sn,w=L->sn_size[i],n=L->sn_up_size[i],u=n-w;
    supernodal_frontal_matrix m;
    m.sn_size=w; m.n=n; m.up_size=u;
    m.sn_vertices=m.rowind=L->sn_struct[i];
    m.up_vertices=m.rowind+w;
    m.SFM_F1=L->sn_blocks[i];
    m.SFM_F2=L->up_blocks[i];
    m.SFM_U=u?work:NULL;
    memset(m.SFM_F1,0,(size_t)w*w*sizeof(double));
    if (u) {
        memset(m.SFM_F2,0,(size_t)u*w*sizeof(double));
        memset(m.SFM_U,0,(size_t)u*u*sizeof(double));
        work+=(size_t)u*u;
    }
    for (int c=k+1;c<v->end;c=p->nodes[c].end)
        if (atlas_direct_walk(p,c,values,&m,work)) return -1;
    for (int j=v->begin;j<v->stop;++j) {
        AtlasValueSlot s=p->values[j];
        if (s.target>=0) m.SFM_F1[s.target]=taucs_add(m.SFM_F1[s.target],values[s.source]);
        else m.SFM_F2[~s.target]=taucs_add(m.SFM_F2[~s.target],values[s.source]);
    }
    if (atlas_direct_factor(i,w,&m,L)) return -1;
    if (parent && u) atlas_direct_add(parent,&m,v);
    return 0;
}

int taucs_datlas_direct(void **owner,void *factor,taucs_ccs_matrix *A,
                       const int *dst,const double *values)
{
    supernodal_factor_matrix *L=(supernodal_factor_matrix*)factor;
    if (!owner || !L || !A || !dst || !values || A->n!=L->n || A->n<8192 || A->n>524288 ||
        !A->colptr || !A->rowind || L->n_sn<=0 || L->n_sn>L->n ||
        !L->sn_size || !L->sn_up_size || !L->sn_struct || !L->first_child || !L->next_child ||
        !L->sn_blocks || !L->up_blocks || !L->sn_blocks_ld || !L->up_blocks_ld) return 1;
    if (!*owner && atlas_direct_prepare(owner,L,A,dst)) return 1;
    AtlasDirectPlan *p=(AtlasDirectPlan*)*owner;
    if (p->symbolic!=L || p->pattern!=A || p->permutation!=dst ||
        p->n!=A->n || p->slots!=L->n_sn || p->nnz!=A->colptr[A->n]) return 1;
    for (int k=0;k<p->count;k=p->nodes[k].end)
        if (atlas_direct_walk(p,k,values,NULL,p->scratch)) return -1;
    return 0;
}
