#ifndef SI_TURNMASK_H
#define SI_TURNMASK_H

/* si_turnmask -- the own-turn mask TM3R reads through, in C++ (scripts/ink/turnmask.py turn_mask, step for step).
 *
 * TM3R (output/ink_turnmask_20261012/models/TM3R) declares payload['turn_mask'] and readerv2_annotate.turn_conditioned
 * masks every 21-layer block it reads with that declaration before the reader sees it: per canvas pixel, the depth
 * profile (layer k inward, kc = 10 the surface) decides which layers belong to ANOTHER turn, and those are filled with
 * the gap's level. This port reproduces the decisions exactly (argmax / argmin take the first index on ties, float32
 * arithmetic in numpy's order) so the inspector shows the very mask TM3R was fed; the parity fixture
 * tests/spiral_inspector/turnmask_golden.bin (scripts/inspector/spiral_dataset.py golden) holds turnmask.py's own
 * output on real PHerc0211 columns and synthetic profiles for every mode. The fill noise (N(0, NOISE), drawn per voxel
 * position at read time) is not reproduced: masked layers are shown at the fill level itself. */

#include <cstdint>
#include <string>

namespace orch { struct Json; }

namespace si {

enum TurnMode { TM_RISE = 0, TM_CAP = 1, TM_CAP2 = 2 };

/* every constant of the rule (turnmask.DEFAULTS); defaults = the TM0-TM3 era (ERA_20261012) in MODE cap2 */
struct TurnParams {
    int HALF = 10, CREST_LO = -4, CREST_HI = 3, TROUGH_REACH = 9, RISE_REACH = 8;
    float MIN_GAP = 25.0f, MIN_GAP_OUT = 60.0f, MIN_RISE = 25.0f, MIN_RISE_FRAC = 0.5f;
    int KEEP_IN = 3, OUT_TROUGH_MIN = 5;
    float NOISE = 4.0f;
    int CAP_IN = 6, CAP_OUT = 8, SURF_IN = 0, SURF_OUT = 0;
    int SCAP_OUT = 0;                /* > 0 (TM3RO, 2026-10-13): every layer k <= kc - SCAP_OUT is another turn's */
    int MODE = TM_CAP2;
    int kc = 10, depth = 21;
    std::string mode_name() const;
};

/* a declaration's params object (+ kc / depth beside it) -> params; false with err on an unknown mode OR an unknown
 * constant (as turnmask.resolve: a rule this port does not know must never be drawn as if it were the old one) */
bool turn_params_from_json(const orch::Json &decl, TurnParams &p, std::string &err);

const int TM_MAX_D = 64;

/* the rule's decisions on one side of the surface */
struct TurnSide {
    bool window = false;     /* the trough search window holds a layer */
    int trough = -1;         /* the trough's layer (absolute k) */
    float depth = 0;         /* crest - trough (grey, smoothed) */
    float rise = 0;          /* the profile's rise beyond the trough */
    bool gap = false;        /* cap modes: a gap >= MIN_GAP in reach (else the cap fallback); rise: the full rule held */
    int cut = -1;            /* inward: the first masked layer; outward: the last masked layer; -1 = nothing masked */
    float fill = 0;          /* the masked layers' level (the trough's) */
};

struct TurnColumn {
    bool on = false;         /* every layer > 0 (on the sheet): else the column is left alone */
    int crest = -1;          /* the densest layer near the surface (absolute k) */
    float crest_v = 0;
    TurnSide in, out;
    uint64_t other = 0;      /* bit k: layer k is judged another turn's */
    float smooth[TM_MAX_D] = {0};   /* the 3-layer smoothed profile the rule reads (layers lo..hi-1; 0 elsewhere) */
    float masked[TM_MAX_D] = {0};   /* the stack as TM3R sees it (masked layers at their fill level, no noise) */
    int lo = 0, hi = 0;
};

/* one pixel's stack (D values, layer 0 outermost) through the rule; cut_in / cut_out = the optional geometric cuts
 * (offsets from kc; NaN = none, as turnmask_geo) */
void turn_mask_column(const float *stack, const TurnParams &p, TurnColumn &out, float cut_in, float cut_out);
void turn_mask_column_u8(const uint8_t *stack, const TurnParams &p, TurnColumn &out);

/* golden parity (the fixture's path; "" = <repo>/tests/spiral_inspector/turnmask_golden.bin); returns failures */
int turnmask_selftest(const std::string &fixture);

}  // namespace si

#endif
