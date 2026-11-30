/*
 * wrap_index.exe -- the post-assembly wrap index stage (a separate step after sheet_assemble's bottom-up).
 *
 *   wrap_index --selftest
 *   wrap_index --l1sync-file <relations.csv> [<labels.csv>]      exact L1 synchronisation of a relation ledger
 *
 * Entry point only: argument parsing and stage calls live in src/assemble/asm_wrap_index.c.
 */
#include "../assemble/asm_wrap_index.h"
#include "../assemble/asm_wrap_rays.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int usage(void)
{
    fprintf(stderr,
            "usage: wrap_index <run_dir> <inventory_dir> <axis.csv> <out_dir>     the wrap index of a finished bottom-up run\n"
            "       wrap_index --selftest\n"
            "       wrap_index --l1sync-file <relations.csv> [<labels.csv>]\n");
    return 2;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "--selftest")) return AsmWrapIndex_selftest() ? 1 : 0;
    if (argc >= 2 && !strcmp(argv[1], "--rays-selftest")) return AsmWrapRays_selftest() ? 1 : 0;
    if (argc >= 5 && !strcmp(argv[1], "--rays")) {
        /* wrap_index --rays <inventory.asr> <axis.csv> <out_dir> [--dz 8] [--dtheta 1] [--window 3] [--dup 0.35] [--seam-weight 3] [--near 2] [--eyes-every 8] */
        AsmWrapRaysOpts o; AsmWrapRays_default_opts(&o);
        for (int i = 5; i + 1 < argc; i += 2) {
            if (!strcmp(argv[i], "--dz")) o.dz = atof(argv[i + 1]);
            else if (!strcmp(argv[i], "--dtheta")) o.dtheta_deg = atof(argv[i + 1]);
            else if (!strcmp(argv[i], "--window")) o.window = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "--dup")) o.dup_fraction = atof(argv[i + 1]);
            else if (!strcmp(argv[i], "--seam-weight")) o.seam_weight = atof(argv[i + 1]);
            else if (!strcmp(argv[i], "--near")) o.near_gaps = atof(argv[i + 1]);
            else if (!strcmp(argv[i], "--eyes-every")) o.eyes_every = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "--rays-dir")) o.normal_rays = !strcmp(argv[i + 1], "normal");
            else return usage();
        }
        return AsmWrapRays_case(argv[2], argv[3], argv[4], &o) ? 1 : 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "--l1sync-file")) return AsmWrapIndex_l1sync_file(argv[2], argc >= 4 ? argv[3] : NULL) ? 1 : 0;
    if (argc == 5 && argv[1][0] != '-') return AsmWrapIndex_case(argv[1], argv[2], argv[3], argv[4]) ? 1 : 0;
    if (argc == 6 && !strcmp(argv[1], "--audit-charts")) return AsmWrapIndex_case_mode(argv[2], argv[3], argv[4], argv[5], 1) ? 1 : 0;
    return usage();
}
