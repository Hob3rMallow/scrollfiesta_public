#include "si_turnmask.h"

#include "../orchestrator/orch_json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace si {

std::string TurnParams::mode_name() const
{
    return MODE == TM_RISE ? "rise" : MODE == TM_CAP ? "cap" : "cap2";
}

bool turn_params_from_json(const orch::Json &decl, TurnParams &p, std::string &err)
{
    const orch::Json *prm = decl.get("params");
    const orch::Json &P = prm ? *prm : decl;
    p = TurnParams();
    p.kc = (int)decl.num("kc", 10);
    p.depth = (int)decl.num("depth", 21);
    p.HALF = (int)P.num("HALF", p.HALF);
    p.CREST_LO = (int)P.num("CREST_LO", p.CREST_LO);
    p.CREST_HI = (int)P.num("CREST_HI", p.CREST_HI);
    p.TROUGH_REACH = (int)P.num("TROUGH_REACH", p.TROUGH_REACH);
    p.RISE_REACH = (int)P.num("RISE_REACH", p.RISE_REACH);
    p.MIN_GAP = (float)P.num("MIN_GAP", p.MIN_GAP);
    p.MIN_GAP_OUT = (float)P.num("MIN_GAP_OUT", p.MIN_GAP_OUT);
    p.MIN_RISE = (float)P.num("MIN_RISE", p.MIN_RISE);
    p.MIN_RISE_FRAC = (float)P.num("MIN_RISE_FRAC", p.MIN_RISE_FRAC);
    p.KEEP_IN = (int)P.num("KEEP_IN", p.KEEP_IN);
    p.OUT_TROUGH_MIN = (int)P.num("OUT_TROUGH_MIN", p.OUT_TROUGH_MIN);
    p.NOISE = (float)P.num("NOISE", p.NOISE);
    p.CAP_IN = (int)P.num("CAP_IN", p.CAP_IN);
    p.CAP_OUT = (int)P.num("CAP_OUT", p.CAP_OUT);
    p.SURF_IN = (int)P.num("SURF_IN", p.SURF_IN);
    p.SURF_OUT = (int)P.num("SURF_OUT", p.SURF_OUT);
    p.SCAP_OUT = (int)P.num("SCAP_OUT", p.SCAP_OUT);
    static const char *const known[] = {"HALF", "CREST_LO", "CREST_HI", "TROUGH_REACH", "RISE_REACH", "MIN_GAP", "MIN_GAP_OUT",
                                        "MIN_RISE", "MIN_RISE_FRAC", "KEEP_IN", "OUT_TROUGH_MIN", "NOISE", "CAP_IN", "CAP_OUT",
                                        "SURF_IN", "SURF_OUT", "SCAP_OUT", "MODE", "NOISE_KIND"};
    for (const auto &kv : P.o) {
        bool ok = false;
        for (const char *k : known) ok = ok || kv.first == k;
        if (!ok) { err = "turn mask: unknown parameter " + kv.first + " (scripts/ink/turnmask.py has a rule src/inspector/si_turnmask.cpp lacks)"; return false; }
    }
    std::string m = P.str("MODE", "cap2");
    if (m == "rise") p.MODE = TM_RISE;
    else if (m == "cap") p.MODE = TM_CAP;
    else if (m == "cap2") p.MODE = TM_CAP2;
    else { err = "turn mask: unknown MODE " + m; return false; }
    if (p.depth < 1 || p.depth > TM_MAX_D || p.kc < 0 || p.kc >= p.depth) { err = "turn mask: kc / depth out of range"; return false; }
    return true;
}

void turn_mask_column(const float *A, const TurnParams &p, TurnColumn &o, float ci, float co)
{
    const int D = p.depth, kc = p.kc;
    const float BIG = 1e9f;
    float Ain[TM_MAX_D];
    o = TurnColumn();
    for (int k = 0; k < D; k++) Ain[k] = A[k];
    const bool gi = std::isfinite(ci), go = std::isfinite(co);
    /* beyond a geometric cut the layers are another turn's by definition: the rule sees the last kept layer there */
    if (gi) {
        const long first = (long)std::ceil(ci);
        const int last_kept = (int)std::min<long>(std::max<long>(kc + first - 1, 0), D - 1);
        const float v = Ain[last_kept];
        for (int k = 0; k < D; k++) if (k - kc >= first) Ain[k] = v;
    }
    if (go) {
        const long lastc = (long)std::floor(co);
        const int first_kept = (int)std::min<long>(std::max<long>(kc + lastc + 1, 0), D - 1);
        const float v = Ain[first_kept];
        for (int k = 0; k < D; k++) if (k - kc <= lastc) Ain[k] = v;
    }
    const int lo = std::max(0, kc - p.HALF), hi = std::min(D, kc + p.HALF + 1), n = hi - lo, c = kc - lo;
    float P[TM_MAX_D];
    for (int i = 0; i < n; i++) P[i] = Ain[lo + i];
    for (int i = 1; i + 1 < n; i++) {
        float s = Ain[lo + i - 1] + Ain[lo + i];            /* numpy: (P[:-2] + P[1:-1] + P[2:]) / 3.0 in float32 */
        s = s + Ain[lo + i + 1];
        P[i] = s / 3.0f;
    }
    bool on = true;
    for (int k = 0; k < D; k++) if (!(Ain[k] > 0)) on = false;
    const int cl = std::max(0, c + p.CREST_LO), ch = std::min(n - 1, c + p.CREST_HI);
    int crest = cl;
    for (int i = cl + 1; i <= ch; i++) if (P[i] > P[crest]) crest = i;
    const float cv = P[crest];
    uint64_t other = 0;
    float fill[TM_MAX_D] = {0};
    for (int si = 0; si < 2; si++) {
        const int side = si == 0 ? 1 : -1;
        const float gap_min = side == 1 ? p.MIN_GAP : p.MIN_GAP_OUT;
        bool win[TM_MAX_D], after[TM_MAX_D], reached[TM_MAX_D], m[TM_MAX_D];
        bool winany = false;
        for (int k = 0; k < n; k++) {
            win[k] = side == 1 ? (k > crest && k <= crest + p.TROUGH_REACH)
                               : (k <= crest - p.OUT_TROUGH_MIN && k >= crest - p.TROUGH_REACH);
            winany = winany || win[k];
        }
        int t = 0;
        float best = win[0] ? P[0] : BIG;
        for (int k = 1; k < n; k++) {
            const float v = win[k] ? P[k] : BIG;
            if (v < best) { best = v; t = k; }
        }
        const float tv = P[t];
        const float depth = cv - tv;
        float mx = -BIG;
        for (int k = 0; k < n; k++) {
            after[k] = side == 1 ? (k > t && k <= t + p.RISE_REACH) : (k < t && k >= t - p.RISE_REACH);
            const float v = after[k] ? P[k] : -BIG;
            if (v > mx) mx = v;
        }
        const float rise = mx - tv;
        const float frac = p.MIN_RISE_FRAC * depth;
        const bool ok = on && winany && depth >= gap_min && rise >= p.MIN_RISE && rise >= frac;
        const float half = tv + 0.5f * std::max(rise, 0.0f);
        bool any_reached = false;
        for (int k = 0; k < n; k++) { reached[k] = after[k] && P[k] >= half; any_reached = any_reached || reached[k]; }
        bool gap = ok;
        if (side == 1 && (p.MODE == TM_CAP || p.MODE == TM_CAP2)) {
            gap = on && winany && depth >= gap_min;
            int start = gap ? std::max(t + 1, crest + p.KEEP_IN + 1) : crest + p.CAP_IN;
            if (p.SURF_IN > 0) start = std::max(start, c + p.SURF_IN);
            for (int k = 0; k < n; k++) m[k] = on && k >= start;
        } else if (side == -1 && p.MODE == TM_CAP2) {
            gap = on && winany && depth >= p.MIN_GAP;
            int last = gap ? t - 1 : crest - p.CAP_OUT;
            if (p.SURF_OUT > 0) last = std::min(last, c - p.SURF_OUT);
            for (int k = 0; k < n; k++) m[k] = on && k <= last;
        } else if (side == 1) {
            int first = n;
            for (int k = 0; k < n; k++) if (reached[k]) { first = k; break; }
            int start = std::max(first - 1, crest + p.KEEP_IN + 1);
            if (p.SURF_IN > 0) start = std::max(start, c + p.SURF_IN);
            for (int k = 0; k < n; k++) m[k] = ok && k >= start && k > t;
        } else {
            int last = -1;
            for (int k = n - 1; k >= 0; k--) if (reached[k]) { last = k; break; }
            int start = last + 1;
            if (p.SURF_OUT > 0) start = std::min(start, c - p.SURF_OUT);
            for (int k = 0; k < n; k++) m[k] = ok && k <= start && k < t;
        }
        if (side == -1 && p.SCAP_OUT > 0)                  /* the surface-anchored outward cap (TM3RO) */
            for (int k = 0; k < n; k++) m[k] = m[k] || (on && k <= c - p.SCAP_OUT);
        const bool g = side == 1 ? gi : go;
        if (g) {                                            /* the meshes' cut, wherever the profile abstained */
            const float cut = side == 1 ? std::ceil(ci) : std::floor(co);
            for (int k = 0; k < n; k++) {
                const float krel = (float)(k + lo - kc);
                if (on && (side == 1 ? krel >= cut : krel <= cut)) m[k] = true;
            }
        }
        TurnSide &S = side == 1 ? o.in : o.out;
        S.window = winany;
        S.trough = winany ? t + lo : -1;
        S.depth = depth;
        S.rise = rise;
        S.gap = gap;
        S.fill = tv;
        S.cut = -1;
        for (int k = 0; k < n; k++) {
            if (!m[k]) continue;
            other |= (uint64_t)1 << (k + lo);
            fill[k] = tv;
            if (side == 1) { if (S.cut < 0) S.cut = k + lo; }
            else S.cut = k + lo;
        }
    }
    o.on = on;
    o.crest = crest + lo;
    o.crest_v = cv;
    o.other = other;
    o.lo = lo;
    o.hi = hi;
    for (int k = 0; k < D; k++) o.masked[k] = A[k];
    for (int i = 0; i < n; i++) {
        o.smooth[lo + i] = P[i];
        if (other >> (lo + i) & 1u) o.masked[lo + i] = std::min(255.0f, std::max(1.0f, fill[i]));
    }
}

void turn_mask_column_u8(const uint8_t *stack, const TurnParams &p, TurnColumn &out)
{
    float a[TM_MAX_D];
    for (int k = 0; k < p.depth; k++) a[k] = stack[k];
    turn_mask_column(a, p, out, NAN, NAN);
}

/* ------------------------------------------------------------------------------------------------- selftest */
static bool read_all(const std::string &path, std::vector<uint8_t> &out)
{
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize(n > 0 ? (size_t)n : 0);
    bool ok = n > 0 && std::fread(out.data(), 1, out.size(), f) == out.size();
    std::fclose(f);
    return ok;
}

int turnmask_selftest(const std::string &fixture)
{
    int fails = 0;
    /* the module's own synthetic column (turnmask.selftest): our sheet, a 3-layer gap, the next turn from kc + 5 */
    {
        TurnParams p;
        p.MODE = TM_RISE;
        float prof[21];
        for (int k = 0; k < 21; k++) prof[k] = 120;
        for (int k = 12; k < 15; k++) prof[k] = 60;
        for (int k = 15; k < 21; k++) prof[k] = 125;
        for (int k = 0; k < 4; k++) prof[k] = 110;
        prof[9] = 140;
        TurnColumn o;
        turn_mask_column(prof, p, o, NAN, NAN);
        int lo_k = 99, hi_k = -1;
        for (int k = 0; k < 21; k++) if (o.other >> k & 1u) { lo_k = std::min(lo_k, k); hi_k = std::max(hi_k, k); }
        if (!(lo_k >= 14 && hi_k == 20) || (o.other & 0xFFFu)) { std::fprintf(stderr, "  turnmask: the synthetic rise column\n"); fails++; }
        p.MODE = TM_CAP2;
        turn_mask_column(prof, p, o, NAN, NAN);
        bool outer = false;
        for (int k = 0; k < 10; k++) outer = outer || (o.other >> k & 1u);
        if (!outer || o.out.cut > 9 - 8) { std::fprintf(stderr, "  turnmask: cap2 caps the outer side at crest - 8\n"); fails++; }
    }
    std::string path = fixture;
    std::vector<uint8_t> buf;
    if (!read_all(path, buf) || buf.size() < 20 || std::memcmp(buf.data(), "SPTMGLD2", 8) != 0) {
        std::fprintf(stderr, "  turnmask: the golden fixture %s is missing or unreadable\n", path.c_str());
        return fails + 1;
    }
    int32_t nsets = 0, n = 0, D = 0;
    std::memcpy(&nsets, &buf[8], 4);
    std::memcpy(&n, &buf[12], 4);
    std::memcpy(&D, &buf[16], 4);
    size_t at = 20;
    if (n <= 0 || D != 21 || buf.size() < at + (size_t)n * D + (size_t)n * 8) { std::fprintf(stderr, "  turnmask: fixture header\n"); return fails + 1; }
    const uint8_t *stacks = &buf[at];
    at += (size_t)n * D;
    std::vector<float> gin((size_t)n), gout((size_t)n);
    std::memcpy(gin.data(), &buf[at], (size_t)n * 4);
    at += (size_t)n * 4;
    std::memcpy(gout.data(), &buf[at], (size_t)n * 4);
    at += (size_t)n * 4;
    for (int s = 0; s < nsets; s++) {
        int32_t len = 0;
        if (at + 4 > buf.size()) { fails++; break; }
        std::memcpy(&len, &buf[at], 4);
        at += 4;
        if (len <= 0 || at + (size_t)len + (size_t)n * 4 + 4 > buf.size()) { std::fprintf(stderr, "  turnmask: fixture set %d\n", s); fails++; break; }
        std::string js((const char *)&buf[at], (size_t)len);
        at += (size_t)len;
        const uint8_t *want_m = &buf[at];                   /* uint32 per column: bit k = layer k masked */
        at += (size_t)n * 4;
        int32_t has_out = 0;
        std::memcpy(&has_out, &buf[at], 4);
        at += 4;
        const uint8_t *want_o = nullptr;                    /* float32 [n][D]: the values TM3R sees (one set) */
        if (has_out) {
            if (at + (size_t)n * D * 4 > buf.size()) { fails++; break; }
            want_o = &buf[at];
            at += (size_t)n * D * 4;
        }
        orch::Json j;
        std::string err;
        TurnParams p;
        if (orch::json_parse(js, j) || !j.get("params") || !turn_params_from_json(*j.get("params"), p, err)) {
            std::fprintf(stderr, "  turnmask: fixture set %d params (%s)\n", s, err.c_str());
            fails++;
            continue;
        }
        p.kc = 10;
        p.depth = 21;
        const bool cuts = j.flag("cuts");
        int bad_m = 0, bad_o = 0, masked = 0;
        for (int i = 0; i < n; i++) {
            float a[21];
            for (int k = 0; k < 21; k++) a[k] = stacks[(size_t)i * 21 + k];
            TurnColumn o;
            turn_mask_column(a, p, o, cuts ? gin[(size_t)i] : NAN, cuts ? gout[(size_t)i] : NAN);
            uint32_t wm = 0;
            std::memcpy(&wm, &want_m[(size_t)i * 4], 4);
            for (int k = 0; k < 21; k++) {
                const bool m = (o.other >> k & 1u) != 0;
                masked += m;
                if (m != ((wm >> k & 1u) != 0)) bad_m++;
                if (!want_o) continue;
                float w;
                std::memcpy(&w, &want_o[((size_t)i * 21 + k) * 4], 4);
                if (std::fabs(w - o.masked[k]) > 1e-3f) bad_o++;
            }
        }
        std::fprintf(stderr, "  turnmask golden %-10s %d columns, %d masked voxels: %d mask / %d value mismatches\n",
                     j.str("name").c_str(), n, masked, bad_m, bad_o);
        if (bad_m || bad_o) fails++;
    }
    return fails;
}

}  // namespace si
