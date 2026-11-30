/* closeup_join -- which close-ups are one sheet, and each group's stitch job (src/flatten/closeup_join.h; vesuvius-c-0f,
 * 2026-11-06).
 *
 *   closeup_join <job.json>     the join job (schema closeup-join-v1): writes <out>/join_b10.json, <out>/stitch/stitch_g<k>.json
 *   closeup_join --consensus <job.json> <join_b10.json> <out dir> [cons_min 0.8]
 *                               the clusters' votes: cleaned close-ups + <out dir>/join_job.json for the join over them
 *   closeup_join --certificate-pairs <stage2_layer_hits.csv> <min_hits> <out.csv>
 *                               the certified pairs once (chart_a,chart_b,hits): a compact certificate (its "hits" column counts: read it with the same min_hits)
 *   closeup_join --remainder <joined stem> <member final stem> <member attr | -> <out attr> [vox 1.5]
 *                               a join member's data points the joined surface does not hold stay data (<out attr>)
 *   closeup_join --selftest
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../flatten/closeup_join.h"

int main(int argc, char **argv)
{
    CloseupJoinStats st;
    CloseupConsensusStats cs;
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) return CloseupJoin_selftest();
    if (argc == 5 && strcmp(argv[1], "--certificate-pairs") == 0)
        return CloseupJoin_certificate_pairs(argv[2], atoi(argv[3]), argv[4]) == 0 ? 0 : 1;
    if ((argc == 5 || argc == 6) && strcmp(argv[1], "--consensus") == 0)
        return CloseupJoin_consensus(argv[2], argv[3], argv[4], argc == 6 ? strtod(argv[5], NULL) : 0.8, &cs) == 0 ? 0 : 1;
    if ((argc == 6 || argc == 7) && strcmp(argv[1], "--remainder") == 0) {
        size_t kept = 0, taken = 0;
        if (CloseupJoin_remainder(argv[2], argv[3], argv[4], argv[5], argc == 7 ? strtod(argv[6], NULL) : 1.5, &kept, &taken) != 0)
            return 1;
        printf("{\"kept\": %zu, \"taken\": %zu}\n", kept, taken);
        return 0;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: closeup_join <job.json> | --consensus <job.json> <join_b10.json> <out dir> [cons_min] | "
                        "--certificate-pairs <hits.csv> <min_hits> <out.csv> | --remainder <joined> <member> <attr|-> <out attr> [vox] | "
                        "--selftest\n");
        return 2;
    }
    return CloseupJoin_run(argv[1], &st) == 0 ? 0 : 1;
}
