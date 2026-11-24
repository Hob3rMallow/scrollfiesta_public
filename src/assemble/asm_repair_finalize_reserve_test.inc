/* The finalization reserve contract.
 *
 * The total budget ends at `seconds`; ASM_REPAIR_SEQUENCE_FINALIZE_SEC is its
 * final slice.  Component joining must stop at seconds - reserve, and the
 * reserve then holds the uninterruptible tail: packing, writing the proposal,
 * the full audit and the layout report.  Whole-field construction runs before
 * joining and spends join-window time, so it is not charged to the reserve.
 *
 * An overrun has two separable causes -- joining running past its deadline,
 * and a tail larger than the reserve -- and these controls pin the arithmetic
 * that keeps them apart.  The fixtures are constructed cases, not measurements. */

static int agr_finalize_reserve_control(void)
{
    int fails = 0;

    /* The tail is the post-join work only; the field build is excluded. */
    {
        AgrFinalizeTiming t = { 780.0, 170.0, 600.0, 50.0, 22.0, 33.0, 44.0, 5.0, 100000000, 50000000 };
        if (fabs(agr_finalize_tail(&t) - 104.0) > 1e-9) {
            fprintf(stderr, "  finalize reserve: tail %.17g, expected 104 (field excluded)\n", agr_finalize_tail(&t));
            fails++;
        }
        if (fabs(agr_finalize_rate(&t) - 2.08) > 1e-9 || fabs(agr_finalize_source_rate(&t) - 1.04) > 1e-9) {
            fprintf(stderr, "  finalize reserve: rates %.17g / %.17g, expected 2.08 / 1.04\n",
                    agr_finalize_rate(&t), agr_finalize_source_rate(&t));
            fails++;
        }
        /* Joining ended before its 610 s deadline and the tail fits: no overrun. */
        if (agr_join_overrun(&t) != 0.0 || !(agr_reserve_deficit(&t) < 0.0)) {
            fprintf(stderr, "  finalize reserve: overrun %.17g, deficit %.17g on an in-budget run\n",
                    agr_join_overrun(&t), agr_reserve_deficit(&t));
            fails++;
        }
    }

    /* Joining runs 40 s past its deadline while the tail fits the reserve:
     * the overrun belongs to joining, and the reserve reports no deficit. */
    {
        AgrFinalizeTiming t = { 780.0, 170.0, 650.0, 30.0, 10.0, 20.0, 100.0, 5.0, 53000000, 44000000 };
        if (fabs(agr_join_overrun(&t) - 40.0) > 1e-9 || !(agr_reserve_deficit(&t) < 0.0)) {
            fprintf(stderr, "  finalize reserve: join overrun %.17g (expected 40), deficit %.17g (expected < 0)\n",
                    agr_join_overrun(&t), agr_reserve_deficit(&t));
            fails++;
        }
        /* A large field build must not turn into a reserve deficit. */
        AgrFinalizeTiming big_field = t; big_field.field = 500.0;
        if (agr_reserve_deficit(&big_field) != agr_reserve_deficit(&t)) {
            fprintf(stderr, "  finalize reserve: the field build moved the reserve deficit\n");
            fails++;
        }
    }

    /* Joining stops on time but the tail is larger than the reserve: the
     * deficit is the reserve's, and joining reports no overrun. */
    {
        AgrFinalizeTiming t = { 780.0, 170.0, 610.0, 5.0, 40.0, 30.0, 130.0, 10.0, 53000000, 44000000 };
        if (agr_join_overrun(&t) != 0.0 || fabs(agr_reserve_deficit(&t) - 40.0) > 1e-9) {
            fprintf(stderr, "  finalize reserve: overrun %.17g (expected 0), deficit %.17g (expected 40)\n",
                    agr_join_overrun(&t), agr_reserve_deficit(&t));
            fails++;
        }
    }

    /* Zero faces measure no rate at all rather than dividing.  A run that
     * placed nothing still has source faces and a source rate. */
    {
        AgrFinalizeTiming t = { 780.0, 170.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0 };
        if (agr_finalize_rate(&t) != 0.0 || agr_finalize_source_rate(&t) != 0.0) {
            fprintf(stderr, "  finalize reserve: rates %.17g / %.17g on an empty mesh\n",
                    agr_finalize_rate(&t), agr_finalize_source_rate(&t));
            fails++;
        }
        AgrFinalizeTiming placed_nothing = { 780.0, 170.0, 0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 2000000, 0 };
        if (agr_finalize_rate(&placed_nothing) != 0.0 ||
            fabs(agr_finalize_source_rate(&placed_nothing) - 2.0) > 1e-9) {
            fprintf(stderr, "  finalize reserve: rates %.17g / %.17g when nothing was represented\n",
                    agr_finalize_rate(&placed_nothing), agr_finalize_source_rate(&placed_nothing));
            fails++;
        }
    }

    fprintf(stderr, "  native finalize reserve contract: %s (%d failures)\n", fails ? "FAIL" : "ok", fails);
    return fails;
}
