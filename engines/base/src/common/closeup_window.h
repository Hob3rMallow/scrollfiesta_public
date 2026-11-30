#ifndef CLOSEUP_WINDOW_INCLUDED
#define CLOSEUP_WINDOW_INCLUDED

#include <stddef.h>
#include "arena.h"
#include "json_read.h"

/* Fit a close-up crop to the physically matched required pieces, then place an
 * expanded crop without covering stationary strip fragments. JSON plan on stdout. */
int CloseupWindow_run(const char *input);
int CloseupWindow_selftest(void);

/* The plan of one placement (the --closeup-window input object), in process: the stage placement
 * (closeup_place.c, 2026-10-28) plans its window without a subprocess. 0, or -1 for invalid input or a required
 * piece without supported samples -- exactly when --closeup-window refuses. */
typedef struct CloseupWindowPlan {
    int window[4], page[4], added[4], shift_y, expanded;
    size_t samples;
} CloseupWindowPlan;
int CloseupWindow_plan(Arena_T arena, const JsonValue *input, CloseupWindowPlan *out);

#endif
