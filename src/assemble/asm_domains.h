#ifndef ASM_DOMAINS_INCLUDED
#define ASM_DOMAINS_INCLUDED
#include "asm_types.h"

/* Step 16 candidate: immutable source obligations, graph-wide rigid placement,
 * then chart-local SLIM blocks. A work limit never deletes a source edge or
 * manufactures a tear. Outputs are private until the independent audit passes. */
int AsmDomains_case(const char *input, const char *directory, int sweeps, int threads);
int AsmDomains_grow_case(const char *seed, const char *inventory,
                        const char *directory, int sweeps, int threads);
int AsmDomains_cut_case(const char *seed, const char *inventory, const char *prediction,
                       const char *directory, int sweeps, int threads);
int AsmDomains_selftest(void);
int AsmDomains_discover(AsmRun *run, const char *ledger_path);
int AsmDomains_revalidate(AsmRun *run, const char *ledger_path, uint8_t **eligible);
int AsmDomains_source_cuts(AsmRun *run, const char *prediction, const char *directory,
                           uint8_t **supported);
int AsmDomains_source_cuts_selftest(void);
int AsmDomains_discovery_selftest(void);

#endif
