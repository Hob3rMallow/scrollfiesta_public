#ifndef CLOSEUP_SEED_INCLUDED
#define CLOSEUP_SEED_INCLUDED

/* Exact, bounded crop of the rendered source+fill+growth mesh. The manifest
 * binds component chart sidecars, the region index, box, margin and output.
 * No fit, welding, coordinate change or chart renumbering is performed. */
int CloseupSeed_write(const char *manifest);
/* Optional read-only source cache holder. Its manifest explicitly bounds the
 * mapped bytes and lifetime and supplies report/stop paths. No geometry is
 * written and no pages are locked: the OS may reclaim them under pressure. */
int CloseupSeed_cache(const char *manifest);
int CloseupSeed_selftest(void);

#endif
