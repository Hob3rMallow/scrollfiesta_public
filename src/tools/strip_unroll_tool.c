/* strip_unroll -- the comparison strip of a whole roll laid by turn and angle (flatten/unroll_plan.h).
 *
 *   strip_unroll --turns ROLL.tab OUT.tab             the turn numbers alone
 *   strip_unroll --plan ROLL.tab OWNER.tif PREFIX     where every piece belongs: PREFIX.tab, PREFIX.csv, PREFIX.json
 *   strip_unroll --page ROLL.tab PLAN.tab OWNER.tif OLD.tif NEW.tif [COVERED.tif]
 *                                                     the old page laid out by a plan, and what lies under other papyrus
 *   strip_unroll --selftest */
#include <stdio.h>
#include <string.h>

#include "../common/bkflow.h"
#include "../common/pipeline_constants.h"
#include "../common/tile_pyramid.h"
#include "../common/ves_platform.h"
#include "../flatten/roll_table.h"
#include "../flatten/roll_turns.h"
#include "../flatten/sparse_solve.h"
#include "../flatten/strip_unroll.h"
#include "../flatten/turn_fit.h"
#include "../flatten/unroll_page.h"
#include "../flatten/unroll_plan.h"

static int selftest(void)
{
    char dir[512];
    int bad = ves_selftest_dir(dir, sizeof dir, "strip_unroll") != 0;
    bad += BKFlow_selftest() + Sparse_selftest() + TurnFit_selftest() + RollTurns_selftest() + StripUnroll_selftest();
    bad += RollTable_selftest(dir) + TilePyramid_selftest(dir) + UnrollPage_selftest(dir);
    if (!bad) ves_selftest_clean(dir);
    printf("strip_unroll selftest: %s\n", bad ? "FAILED" : "PASS");
    return bad ? 1 : 0;
}

static void write_turns_report(FILE *f, const RollTurnsReport *r)
{
    fprintf(f, " \"cells\": %d, \"held_pieces\": %d, \"ties\": %zu, \"cost_from_nothing\": %.1f, \"cost_from_the_layout\": %.1f,\n", r->cells,
            r->held, r->ties, r->fresh.cost, r->brought.cost);
    fprintf(f, " \"cost_of_the_layout\": %.1f, \"cost\": %.1f, \"cuts\": %d, \"joins_kept\": %.4f,\n", r->brought.cost_start, r->best.cost,
            r->fresh.moves + r->brought.moves + r->best.moves, r->joins_kept);
    fprintf(f, " \"sure_next_layers_one_turn\": %.4f, \"same_turn\": %.4f, \"two\": %.4f, \"more\": %.4f", r->layers[0],
            r->layers[1], r->layers[2], r->layers[3]);
}

static int turns(const char *table, const char *out)
{
    RollTurnsReport r;
    Arena_T arena = Arena_new();
    const int status = UnrollPlan_turns(arena, table, out, stdout, &r);
    Arena_dispose(&arena);
    if (status != 0) return 1;
    printf("{\n");
    write_turns_report(stdout, &r);
    printf("\n}\n");
    return 0;
}

static void write_plan_report(FILE *f, const PlanReport *r)
{
    fprintf(f, "{\n \"pieces\": %d,\n", r->pieces);
    write_turns_report(f, &r->turns);
    fprintf(f, ",\n");
    fprintf(f, " \"first_turn\": %.2f, \"last_turn\": %.2f, \"rise\": %.4f, \"fit_rounds\": %d, \"settled\": %s, \"last_move_px\": %.2f,\n",
            r->place.first_turn, r->place.last_turn, r->place.rise, r->place.rounds, r->place.converged ? "true" : "false", r->place.last_move);
    fprintf(f, " \"contact_pairs\": %zu, \"contact_px_median\": %.1f, \"contact_px_90\": %.1f,\n", r->place.contacts,
            r->place.contact_median, r->place.contact_p90);
    fprintf(f, " \"turned\": %d, \"turned_share\": %.5f, \"parked\": %d, \"parked_share\": %.5f, \"no_turn_known\": %d,\n", r->turned,
            r->turned_area, r->parked, r->parked_area, r->unknown);
    fprintf(f, " \"hidden_if_nothing_is_parked\": %.5f, \"hidden\": %.5f,\n", r->hidden_before, r->hidden);
    fprintf(f, " \"strip_px\": %d, \"empty_px_taken_out\": %d, \"places_shortened\": %d, \"box_top_line\": %.1f\n}\n", r->columns,
            r->taken, r->gaps, r->offset_y);
}

static int plan(const char *table, const char *owner, const char *prefix)
{
    char path[1024];
    PlanReport r;
    Arena_T arena = Arena_new();
    int status = UnrollPlan_make(arena, table, owner, ROLL_TURNS_HOLD_AREA, prefix, stdout, &r);
    Arena_dispose(&arena);
    if (status != 0) return 1;
    write_plan_report(stdout, &r);
    FILE *f = snprintf(path, sizeof path, "%s.json", prefix) < (int)sizeof path ? fopen(path, "w") : NULL;
    if (f) write_plan_report(f, &r);
    return f && fclose(f) == 0 ? 0 : 1;
}

static void write_classes(FILE *f, const char *name, const uint64_t *n)
{
    fprintf(f, " \"%s\": {\"measured\": %llu, \"attached\": %llu, \"grown\": %llu},\n", name, (unsigned long long)n[PLAN_MEASURED],
            (unsigned long long)n[PLAN_ATTACHED], (unsigned long long)n[PLAN_GROWN]);
}

static void write_page_report(FILE *f, const PageReport *r)
{
    fprintf(f, "{\n");
    write_classes(f, "pixels", r->pixels);
    write_classes(f, "shown", r->shown);
    write_classes(f, "directly_covered", r->covered);
    write_classes(f, "deeper", r->deeper);
    write_classes(f, "outside", r->outside);
    fprintf(f, " \"of_turned_pieces\": %llu, \"drawn_more_by_turning\": %lld,\n", (unsigned long long)r->turned, (long long)r->turning);
    fprintf(f, " \"coloured_without_owner\": %llu, \"owned_but_black\": %llu, \"rows_below\": %llu\n}\n", (unsigned long long)r->no_owner,
            (unsigned long long)r->owned_black, (unsigned long long)r->rest);
}

static int page(int argc, char **argv)
{
    char path[1024];
    PageReport r;
    Arena_T arena = Arena_new();
    const int status = UnrollPage_make(arena, argv[2], argv[3], argv[4], argv[5], argv[6], argc == 8 ? argv[7] : NULL, NULL, stdout, &r);
    Arena_dispose(&arena);
    if (status != 0) return 1;
    write_page_report(stdout, &r);
    FILE *f = snprintf(path, sizeof path, "%s.json", argv[6]) < (int)sizeof path ? fopen(path, "w") : NULL;
    if (f) write_page_report(f, &r);
    return f && fclose(f) == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) return selftest();
    if (argc == 4 && strcmp(argv[1], "--turns") == 0) return turns(argv[2], argv[3]);
    if (argc == 5 && strcmp(argv[1], "--plan") == 0) return plan(argv[2], argv[3], argv[4]);
    if ((argc == 7 || argc == 8) && strcmp(argv[1], "--page") == 0) return page(argc, argv);
    fprintf(stderr, "usage: strip_unroll --turns ROLL.tab OUT.tab | --plan ROLL.tab OWNER.tif PREFIX | --page ROLL.tab PLAN.tab OWNER.tif OLD.tif NEW.tif [COVERED.tif] | --selftest\n");
    return 2;
}
