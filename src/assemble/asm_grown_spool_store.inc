/* A private directory is created once per round. Creation refuses any existing
 * directory; cleanup visits only successfully written slots owned by this run.
 * Different G workers own different slots. OpenMP's phase barrier precedes all
 * replay and cleanup, so no worker can read or delete a live writer's record.
 * (2026-10-27, vesuvius-c-22) The records are appended to ONE file of that directory, records.agrown (created new,
 * opened for update), each at an offset kept per slot, under a critical section: a file per piece cost a create, two
 * opens and an unlink per piece and round -- 603,424 pieces in a PHerc0358 32^3 round; on NTFS the creates alone held
 * ~10% of the C4 growth workers' samples, and both serial replays opened every file.  A record's bytes (header,
 * sections, checksums) are the per-piece file's (agsp_store_selftest); replay reads them at the slot's offset and
 * checks them against the writer's header.  A dropped slot is forgotten; close removes the file and the directory.
 * INVARIANT: replay (agsp_store_get) stays SERIAL -- every read seeks the one shared FILE* (the metadata replay and the
 * resolution, asm_repair_layer_fill.inc); a parallel replay needs a FILE* per reader. */
typedef struct AgspStore {
    char dir[2048], file[2304];
    size_t n;
    uint8_t *owned;
    AgspInfo *info;
    uint64_t *offset;   /* [n] each written slot's offset in the records file */
    FILE *fp;           /* the records file, for update */
    uint64_t end;       /* its length */
    int created, writing;
} AgspStore;

static void agsp_store_release(AgspStore *s)
{
    free(s->owned); free(s->info); free(s->offset); memset(s,0,sizeof *s);
}

static int agsp_store_open(AgspStore *s, const char *run_dir, int round, size_t n)
{
    if (s->created || s->owned || s->info || !run_dir || round < 0 || n > SIZE_MAX/sizeof *s->info) return -1;
    memset(s,0,sizeof *s);
    int len = snprintf(s->dir,sizeof s->dir,"%s/growth_spool_round_%03d",run_dir,round);
    if (len < 0 || (size_t)len >= sizeof s->dir) return -1;
    len = snprintf(s->file,sizeof s->file,"%s/records.agrown",s->dir);
    if (len < 0 || (size_t)len >= sizeof s->file) return -1;
    s->owned = calloc(n ? n : 1,1); s->info = calloc(n ? n : 1,sizeof *s->info); s->offset = calloc(n ? n : 1,sizeof *s->offset);
    s->n = n;
    if (!s->owned || !s->info || !s->offset) { agsp_store_release(s); return -1; }
    if (ves_mkdir(s->dir)) {
        fprintf(stderr,"[growth spool] cannot create private directory %s (existing attempts are not overwritten)\n",s->dir);
        agsp_store_release(s); return -1;
    }
    s->fp = agsp_create_update(s->file);
    if (!s->fp) {
        fprintf(stderr,"[growth spool] cannot create %s\n",s->file);
        (void)ves_rmdir(s->dir); agsp_store_release(s); return -1;
    }
    s->created = 1; s->writing = 1;
    return 0;
}

static int agsp_store_put(AgspStore *s, size_t k, const ApgGrown *g)
{
    AgspInfo info; uint8_t header[AGSP_HEADER]; const void *data[AGSP_SECTIONS];
    int bad = !s->created || !s->fp || k >= s->n || s->owned[k] || agsp_prepare((uint64_t)k,g,&info,header,data);
    if (!bad) {
#pragma omp critical(agsp_store)
        {
            if (!s->writing || agsp_seek(s->fp,s->end) || agsp_emit(s->fp,header,data,&info)) { bad = 1; s->writing = 0; }
            else { s->offset[k] = s->end; s->end += info.bytes; s->info[k] = info; s->owned[k] = 1; }
        }
    }
    if (bad) {
        fprintf(stderr,"[growth spool] record %zu write failed: %s; growth does not fall back to retained raw records\n",k,s->file);
        return -1;
    }
    return 0;
}

static int agsp_store_same(const AgspInfo *a, const AgspInfo *b)
{
    return a->id == b->id && a->W == b->W && a->H == b->H && a->n == b->n && a->fronts == b->fronts &&
        a->rims == b->rims && a->grown == b->grown && a->bytes == b->bytes &&
        !memcmp(&a->u0,&b->u0,sizeof a->u0) && !memcmp(&a->v0,&b->v0,sizeof a->v0) &&
        !memcmp(&a->h,&b->h,sizeof a->h) && !memcmp(a->size,b->size,sizeof a->size) && !memcmp(a->hash,b->hash,sizeof a->hash);
}

/* replay: after the writers' phase (its barrier) only; the first read ends the writing */
static int agsp_store_get(AgspStore *s, size_t k, unsigned sections, ApgGrown *g)
{
    AgspInfo read;
    if (!s->created || !s->fp || k >= s->n || !s->owned[k]) return -1;
    if (s->writing) { s->writing = 0; if (fflush(s->fp)) return -1; }
    if (agsp_read_at(s->fp,s->offset[k],s->end-s->offset[k],0,(uint64_t)k,sections,&read,g) || !agsp_store_same(s->info+k,&read)) {
        fprintf(stderr,"[growth spool] record %zu replay failed: %s at %llu\n",k,s->file,(unsigned long long)s->offset[k]);
        alf_grown_free(g); return -1;
    }
    return 0;
}

static int agsp_store_drop(AgspStore *s, size_t k)
{
    if (!s->created || k >= s->n || !s->owned[k]) return -1;
    s->owned[k] = 0;   /* its bytes stay in the records file until close */
    return 0;
}

static int agsp_store_close(AgspStore *s)
{
    int bad = 0;
    if (s->fp && fclose(s->fp)) bad = 1;
    s->fp = NULL;
    if (s->created && ves_unlink(s->file)) { fprintf(stderr,"[growth spool] cannot remove the records file %s\n",s->file); bad = 1; }
    if (s->created && ves_rmdir(s->dir)) {
        fprintf(stderr,"[growth spool] private directory remains at %s; cleanup did not remove unowned files\n",s->dir); bad = 1;
    }
    agsp_store_release(s);
    return bad ? -1 : 0;
}
