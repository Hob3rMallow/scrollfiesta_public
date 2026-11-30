/* The close-up stage's placement (closeup_place.h): closeup_splice.cmd_stage's arithmetic from the close-up grid to
 * the planned window, operation for operation, so its records are the Python stage's.  Where numpy's evaluation
 * order decides the bits (bilinear frames, cross products, norms, 3-term dots) this code keeps that order; the
 * decimal rounding is CPython's (correctly rounded, ties to even) and floats are written as Python's repr.  The
 * nearest-cell searches are exact float64 searches (cKDTree semantics: strictly closer than the bound). */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "closeup_place.h"
#include "closeup_window.h"
#include "json_read.h"
#include "pipeline_constants.h"
#include "png_rows.h"
#include "tiff_io.h"
#include "ves_platform.h"
#include "tiffio.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#ifndef _WIN32
#include <sys/stat.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define CP_PRINTF(a, b) __attribute__((format(printf, a, b)))
#else
#define CP_PRINTF(a, b)
#endif

enum { CP_OK = 0, CP_REFUSED = 1, CP_ERROR = -1 };
#define CP_CACHE_BYTES ((size_t)128 << 20)     /* per coordinate plane: the decoded strips a window reader keeps */
#define CP_NOIDX SIZE_MAX

/* ------------------------------------------------------------------------------------------- buffers and errors */

typedef struct CpBuf { char *p; size_t n, cap; int bad; } CpBuf;

static void cb_put(CpBuf *b, const char *s, size_t n)
{
    if (b->bad) return;
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->n + n + 1) cap *= 2;
        char *p = realloc(b->p, cap);
        if (!p) { b->bad = 1; return; }
        b->p = p;
        b->cap = cap;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = '\0';
}

static void cb_puts(CpBuf *b, const char *s) { cb_put(b, s, strlen(s)); }

static void cb_printf(CpBuf *b, const char *fmt, ...) CP_PRINTF(2, 3);
static void cb_printf(CpBuf *b, const char *fmt, ...)
{
    char tmp[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (n < 0) { b->bad = 1; return; }
    if ((size_t)n < sizeof tmp) { cb_put(b, tmp, (size_t)n); return; }
    char *big = malloc((size_t)n + 1);
    if (!big) { b->bad = 1; return; }
    va_start(ap, fmt);
    vsnprintf(big, (size_t)n + 1, fmt, ap);
    va_end(ap);
    cb_put(b, big, (size_t)n);
    free(big);
}

typedef struct Pv Pv;

typedef struct Cp {
    Arena_T arena;
    char error[2048];
    char *refusal;           /* the stage's SystemExit text */
    Pv *log;                 /* the stage's log lines, in order */
} Cp;

static int cp_fail(Cp *cp, const char *fmt, ...) CP_PRINTF(2, 3);
static int cp_fail(Cp *cp, const char *fmt, ...)
{
    if (!cp->error[0]) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(cp->error, sizeof cp->error, fmt, ap);
        va_end(ap);
    }
    return CP_ERROR;
}

static char *cp_strdup(Arena_T a, const char *s)
{
    size_t n = strlen(s);
    char *d = ARENA_ALLOC(a, n + 1);
    memcpy(d, s, n + 1);
    return d;
}

/* ------------------------------------------------------------------------------------- Python's numbers in C */

/* repr(float): the shortest digits that read back as x, laid out as CPython does ('r' format, exponent when the
 * decimal point falls before the 4th zero or past the 16th digit). */
static void py_repr(double x, char out[48])
{
    if (isnan(x)) { strcpy(out, "nan"); return; }
    if (isinf(x)) { strcpy(out, x < 0 ? "-inf" : "inf"); return; }
    if (x == 0) { strcpy(out, signbit(x) ? "-0.0" : "0.0"); return; }
    char e[48];
    for (int p = 1; p <= 17; p++) {
        snprintf(e, sizeof e, "%.*e", p - 1, x);
        if (strtod(e, NULL) == x) break;
    }
    const char *s = e;
    int neg = *s == '-';
    if (neg) s++;
    char dg[24];
    int nd = 0;
    for (; *s && *s != 'e' && *s != 'E'; s++)
        if (isdigit((unsigned char)*s) && nd < 23) dg[nd++] = *s;
    int ex = (*s == 'e' || *s == 'E') ? atoi(s + 1) : 0;
    while (nd > 1 && dg[nd - 1] == '0') nd--;
    dg[nd] = '\0';
    int decpt = ex + 1;
    char *o = out;
    if (neg) *o++ = '-';
    if (decpt <= -4 || decpt > 16) {
        *o++ = dg[0];
        if (nd > 1) { *o++ = '.'; memcpy(o, dg + 1, (size_t)(nd - 1)); o += nd - 1; }
        snprintf(o, 12, "e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
    } else if (decpt <= 0) {
        *o++ = '0';
        *o++ = '.';
        for (int i = 0; i < -decpt; i++) *o++ = '0';
        memcpy(o, dg, (size_t)nd);
        o[nd] = '\0';
    } else if (decpt >= nd) {
        memcpy(o, dg, (size_t)nd);
        o += nd;
        for (int i = nd; i < decpt; i++) *o++ = '0';
        strcpy(o, ".0");
    } else {
        memcpy(o, dg, (size_t)decpt);
        o += decpt;
        *o++ = '.';
        memcpy(o, dg + decpt, (size_t)(nd - decpt));
        o[nd - decpt] = '\0';
    }
}

/* round(x, nd): the decimal nearest x, ties to even on x's exact binary value (CPython rounds through dtoa) */
static double py_round(double x, int nd)
{
    if (!isfinite(x)) return x;
    char s[400];
    int len = snprintf(s, sizeof s, "%.*f", nd + 25, x);
    if (len < 0 || len >= (int)sizeof s) return x;
    int neg = s[0] == '-';
    char *ip = s + neg, *dot = strchr(ip, '.');
    if (!dot) return x;
    size_t il = (size_t)(dot - ip), n = il + (size_t)nd;
    const char *fr = dot + 1;
    char dg[400], out[420];
    memcpy(dg, ip, il);
    memcpy(dg + il, fr, (size_t)nd);
    int up = 0;
    if (fr[nd] > '5') {
        up = 1;
    } else if (fr[nd] == '5') {
        int rest = 0;
        for (const char *q = fr + nd + 1; *q; q++) if (*q != '0') { rest = 1; break; }
        up = rest ? 1 : (dg[n - 1] - '0') & 1;
    }
    size_t k = 0;
    if (neg) out[k++] = '-';
    if (up) {
        size_t i = n;
        while (i > 0 && dg[i - 1] == '9') dg[--i] = '0';
        if (i == 0) out[k++] = '1';
        else dg[i - 1]++;
    }
    memcpy(out + k, dg, n - (size_t)nd);
    k += n - (size_t)nd;
    out[k++] = '.';
    memcpy(out + k, dg + (n - (size_t)nd), (size_t)nd);
    k += (size_t)nd;
    out[k] = '\0';
    return strtod(out, NULL);
}

/* round(x) */
static long long py_round_int(double x)
{
    double f = floor(x), d = x - f;
    if (d > 0.5 || (d == 0.5 && fmod(f, 2.0) != 0.0)) f += 1.0;
    return (long long)f;
}

static int cp_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* np.median (sorts v): the middle value, or the mean of the two middle values */
static double np_median(double *v, size_t n)
{
    if (!n) return NAN;
    qsort(v, n, sizeof *v, cp_cmp_double);
    return n & 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

/* numpy's pairwise summation of contiguous float64 (add.reduce) */
static double np_sum(const double *a, size_t n)
{
    if (n < 8) {
        double s = 0.0;
        for (size_t i = 0; i < n; i++) s += a[i];
        return s;
    }
    if (n <= 128) {
        double r[8];
        size_t i;
        for (int j = 0; j < 8; j++) r[j] = a[j];
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + (size_t)j];
        double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) s += a[i];
        return s;
    }
    size_t h = n / 2;
    h -= h % 8;
    return np_sum(a, h) + np_sum(a + h, n - h);
}

/* np.corrcoef(x, y)[0, 1] (cov with ddof 1, scaled by both deviations, clipped) */
static double np_corrcoef(const double *x, const double *y, size_t n)
{
    double mx = np_sum(x, n) / (double)n, my = np_sum(y, n) / (double)n, sxx = 0, syy = 0, sxy = 0;
    for (size_t i = 0; i < n; i++) {
        double a = x[i] - mx, b = y[i] - my;
        sxx += a * a;
        syy += b * b;
        sxy += a * b;
    }
    double f = 1.0 / (double)(n - 1), c00 = sxx * f, c11 = syy * f, c01 = sxy * f;
    double r = (c01 / sqrt(c00)) / sqrt(c11);
    return r > 1.0 ? 1.0 : r < -1.0 ? -1.0 : r;
}

/* np.dot of two contiguous float64 vectors as SPICYBOY's numpy computes it: cblas_ddot of its OpenBLAS (0.3.31,
 * DYNAMIC_ARCH -> the SkylakeX kernel on the Zen 4): 32-blocks in four 8-lane FMA accumulators folded to 4 lanes, then
 * 16-blocks in four 4-lane FMA accumulators, ((a0 + a1) + a2) + a3, (lane 0 + lane 2) + (lane 1 + lane 3), and an FMA
 * tail; verified bit for bit for n = 1 .. 113 */
static double np_dot(const double *x, const double *y, size_t n)
{
    size_t n1 = n & ~(size_t)15, n32 = n1 & ~(size_t)31, i = 0;
    double dot = 0.0;
    if (n1) {
        double a5[4][8] = {{0}}, acc[4][4];
        for (; i < n32; i += 32)
            for (int r = 0; r < 4; r++)
                for (int l = 0; l < 8; l++) a5[r][l] = fma(x[i + 8 * (size_t)r + (size_t)l], y[i + 8 * (size_t)r + (size_t)l], a5[r][l]);
        for (int r = 0; r < 4; r++)
            for (int l = 0; l < 4; l++) acc[r][l] = a5[r][l] + a5[r][l + 4];
        for (; i < n1; i += 16)
            for (int r = 0; r < 4; r++)
                for (int l = 0; l < 4; l++) acc[r][l] = fma(x[i + 4 * (size_t)r + (size_t)l], y[i + 4 * (size_t)r + (size_t)l], acc[r][l]);
        double s[4];
        for (int l = 0; l < 4; l++) s[l] = ((acc[0][l] + acc[1][l]) + acc[2][l]) + acc[3][l];
        dot = (s[0] + s[2]) + (s[1] + s[3]);
    }
    for (; i < n; i++) dot = fma(y[i], x[i], dot);
    return dot;
}

/* --------------------------------------------------------------------------------- Python values (the records) */

typedef enum { PV_NONE, PV_BOOL, PV_INT, PV_FLOAT, PV_STR, PV_LIST, PV_DICT } PvKind;

struct Pv {
    PvKind kind;
    int intkeys;             /* a dict Python keys with ints: repr without quotes (JSON still quotes them) */
    long long i;
    double f;
    const char *s;
    size_t n, cap;
    Pv **items;
    const char **keys;
};

static Pv *pv_make(Arena_T a, PvKind k) { Pv *v = ARENA_CALLOC(a, 1, sizeof *v); v->kind = k; return v; }
static Pv *pv_none(Arena_T a) { return pv_make(a, PV_NONE); }
static Pv *pv_bool(Arena_T a, int b) { Pv *v = pv_make(a, PV_BOOL); v->i = b != 0; return v; }
static Pv *pv_int(Arena_T a, long long i) { Pv *v = pv_make(a, PV_INT); v->i = i; return v; }
static Pv *pv_float(Arena_T a, double f) { Pv *v = pv_make(a, PV_FLOAT); v->f = f; return v; }
static Pv *pv_str(Arena_T a, const char *s) { Pv *v = pv_make(a, PV_STR); v->s = cp_strdup(a, s); return v; }
static Pv *pv_list(Arena_T a) { return pv_make(a, PV_LIST); }
static Pv *pv_dict(Arena_T a) { return pv_make(a, PV_DICT); }

static void pv_grow(Arena_T a, Pv *c)
{
    if (c->n < c->cap) return;
    size_t cap = c->cap ? c->cap * 2 : 8;
    Pv **items = ARENA_ALLOC(a, cap * sizeof *items);
    if (c->n) memcpy(items, c->items, c->n * sizeof *items);
    c->items = items;
    if (c->kind == PV_DICT) {
        const char **keys = ARENA_ALLOC(a, cap * sizeof *keys);
        if (c->n) memcpy(keys, c->keys, c->n * sizeof *keys);
        c->keys = keys;
    }
    c->cap = cap;
}

static void pv_append(Arena_T a, Pv *list, Pv *v) { pv_grow(a, list); list->items[list->n++] = v; }

static Pv *pv_get(const Pv *d, const char *key)
{
    if (!d || d->kind != PV_DICT) return NULL;
    for (size_t i = 0; i < d->n; i++) if (!strcmp(d->keys[i], key)) return d->items[i];
    return NULL;
}

/* d[key] = v: in place when the key is there (Python keeps its position), else appended */
static void pv_set(Arena_T a, Pv *d, const char *key, Pv *v)
{
    for (size_t i = 0; i < d->n; i++) if (!strcmp(d->keys[i], key)) { d->items[i] = v; return; }
    pv_grow(a, d);
    d->keys[d->n] = cp_strdup(a, key);
    d->items[d->n++] = v;
}

static double pv_num(const Pv *v)
{
    return !v ? NAN : v->kind == PV_FLOAT ? v->f : (v->kind == PV_INT || v->kind == PV_BOOL) ? (double)v->i : NAN;
}

static Pv *pv_ints(Arena_T a, const long long *x, size_t n)
{
    Pv *l = pv_list(a);
    for (size_t i = 0; i < n; i++) pv_append(a, l, pv_int(a, x[i]));
    return l;
}

static void pv_quote(CpBuf *b, const char *s, int json)
{
    if (json) {                          /* json.dumps(ensure_ascii=False): short escapes, other controls as \u00xx */
        cb_put(b, "\"", 1);
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            if (*p == '"' || *p == '\\') { char e[2] = {'\\', (char)*p}; cb_put(b, e, 2); }
            else if (*p == '\n') cb_puts(b, "\\n");
            else if (*p == '\r') cb_puts(b, "\\r");
            else if (*p == '\t') cb_puts(b, "\\t");
            else if (*p == '\b') cb_puts(b, "\\b");
            else if (*p == '\f') cb_puts(b, "\\f");
            else if (*p < 0x20) cb_printf(b, "\\u%04x", (unsigned)*p);
            else cb_put(b, (const char *)p, 1);
        }
        cb_put(b, "\"", 1);
        return;
    }
    char q = strchr(s, '\'') && !strchr(s, '"') ? '"' : '\'';
    cb_put(b, &q, 1);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '\\' || *p == (unsigned char)q) { char e[2] = {'\\', (char)*p}; cb_put(b, e, 2); }
        else if (*p == '\n') cb_puts(b, "\\n");
        else if (*p == '\r') cb_puts(b, "\\r");
        else if (*p == '\t') cb_puts(b, "\\t");
        else if (*p < 0x20 || *p == 0x7f) cb_printf(b, "\\x%02x", (unsigned)*p);
        else cb_put(b, (const char *)p, 1);
    }
    cb_put(b, &q, 1);
}

/* json: JSON; else Python's repr (str(dict) in an f-string) */
static void pv_emit(CpBuf *b, const Pv *v, int json)
{
    char num[48];
    switch (v ? v->kind : PV_NONE) {
    case PV_NONE: cb_puts(b, json ? "null" : "None"); break;
    case PV_BOOL: cb_puts(b, v->i ? (json ? "true" : "True") : (json ? "false" : "False")); break;
    case PV_INT: cb_printf(b, "%lld", v->i); break;
    case PV_FLOAT:
        if (json && !isfinite(v->f)) cb_puts(b, isnan(v->f) ? "NaN" : v->f > 0 ? "Infinity" : "-Infinity");
        else { py_repr(v->f, num); cb_puts(b, num); }
        break;
    case PV_STR: pv_quote(b, v->s, json); break;
    case PV_LIST: {                      /* intkeys 2 on a list: a tuple to Python (repr in parentheses) */
        int tuple = !json && v->intkeys == 2;
        cb_put(b, tuple ? "(" : "[", 1);
        for (size_t k = 0; k < v->n; k++) { if (k) cb_puts(b, ", "); pv_emit(b, v->items[k], json); }
        if (tuple && v->n == 1) cb_put(b, ",", 1);
        cb_put(b, tuple ? ")" : "]", 1);
        break;
    }
    case PV_DICT:
        cb_put(b, "{", 1);
        for (size_t k = 0; k < v->n; k++) {
            if (k) cb_puts(b, ", ");
            if (v->intkeys && !json) cb_puts(b, v->keys[k]);
            else pv_quote(b, v->keys[k], json);
            cb_puts(b, ": ");
            pv_emit(b, v->items[k], json);
        }
        cb_put(b, "}", 1);
        break;
    }
}

/* json.dumps(v, indent=1, ensure_ascii=False): what workspace_lock.write_json_atomic writes */
static void pv_emit_indent(CpBuf *b, const Pv *v, int level)
{
    if (v && (v->kind == PV_LIST || v->kind == PV_DICT) && v->n) {
        int dict = v->kind == PV_DICT;
        cb_put(b, dict ? "{" : "[", 1);
        for (size_t k = 0; k < v->n; k++) {
            cb_puts(b, k ? ",\n" : "\n");
            for (int i = 0; i <= level; i++) cb_put(b, " ", 1);
            if (dict) { pv_quote(b, v->keys[k], 1); cb_puts(b, ": "); }
            pv_emit_indent(b, v->items[k], level + 1);
        }
        cb_put(b, "\n", 1);
        for (int i = 0; i < level; i++) cb_put(b, " ", 1);
        cb_put(b, dict ? "}" : "]", 1);
        return;
    }
    pv_emit(b, v, 1);
}

/* a record file's text, as write_json_atomic writes it (indent 1, a final newline) */
static char *pv_file_text(Arena_T a, const Pv *v)
{
    CpBuf b = {0};
    pv_emit_indent(&b, v, 0);
    cb_put(&b, "\n", 1);
    char *s = cp_strdup(a, b.p && !b.bad ? b.p : "");
    free(b.p);
    return s;
}

static char *pv_text(Arena_T a, const Pv *v, int json)
{
    CpBuf b = {0};
    pv_emit(&b, v, json);
    char *s = cp_strdup(a, b.p && !b.bad ? b.p : "");
    free(b.p);
    return s;
}

/* a request value echoed into a record (numbers: integral -> int) */
static Pv *pv_from_json(Arena_T a, const JsonValue *v)
{
    switch (v ? Json_type(v) : JSON_NULL) {
    case JSON_BOOL: return pv_bool(a, Json_as_bool(v, 0));
    case JSON_NUMBER: {
        double x = Json_as_double(v, 0);
        return x == floor(x) && fabs(x) < 9.0e15 ? pv_int(a, (long long)x) : pv_float(a, x);
    }
    case JSON_STRING: return pv_str(a, Json_as_string(v));
    case JSON_ARRAY: {
        Pv *l = pv_list(a);
        for (size_t i = 0; i < Json_array_len(v); i++) pv_append(a, l, pv_from_json(a, Json_array_get(v, i)));
        return l;
    }
    case JSON_OBJECT: {
        Pv *d = pv_dict(a);
        for (size_t i = 0; i < Json_object_len(v); i++) pv_set(a, d, Json_object_key(v, i), pv_from_json(a, Json_object_value_at(v, i)));
        return d;
    }
    default: return pv_none(a);
    }
}

/* ----------------------------------------------------------------------------------------------- JSON reading */

static int cp_ll(const JsonValue *v, long long *out)
{
    double x = Json_as_double(v, NAN);
    if (!isfinite(x) || x != floor(x) || fabs(x) > 9.0e15) return -1;
    *out = (long long)x;
    return 0;
}

static int cp_lls(const JsonValue *v, long long *out, size_t n)
{
    if (!v || Json_type(v) != JSON_ARRAY || Json_array_len(v) != n) return -1;
    for (size_t i = 0; i < n; i++) if (cp_ll(Json_array_get(v, i), &out[i])) return -1;
    return 0;
}

static int cp_truthy(const JsonValue *v)
{
    if (!v) return 0;
    switch (Json_type(v)) {
    case JSON_BOOL: return Json_as_bool(v, 0);
    case JSON_NUMBER: return Json_as_double(v, 0) != 0;
    case JSON_STRING: return Json_as_string(v)[0] != '\0';
    case JSON_ARRAY: return Json_array_len(v) > 0;
    case JSON_OBJECT: return Json_object_len(v) > 0;
    default: return 0;
    }
}

static const char *cp_string(const JsonValue *obj, const char *key)
{
    const char *s = Json_as_string(Json_object_get(obj, key));
    return s && *s ? s : NULL;
}

/* -------------------------------------------------------------------------------------- strip fragments (turns) */

typedef struct CpFrag {
    long long crop[4], source[4], piece;
    int rot, flip;           /* fragment_turn: mirrored left-right when flip, then turned rot degrees clockwise */
    int closeup;             /* a packed close-up (crop_to_sheet skips it) */
    const char *closeup_id;  /* its id when the member is a string */
} CpFrag;

typedef struct CpRegion {
    const char *name, *segment;
    long long width, height;
    CpFrag *f;
    size_t nf;
} CpRegion;

/* fragment_turn.turn_of */
static int cp_turn(const JsonValue *t, int *rot, int *flip)
{
    *rot = 0;
    *flip = 0;
    if (!cp_truthy(t)) return 0;
    if (Json_type(t) == JSON_STRING) {
        const char *s = Json_as_string(t);
        if (!strcmp(s, "none")) return 0;
        if (!strcmp(s, "rot180")) { *rot = 180; return 0; }
        if (!strcmp(s, "flip_lr")) { *flip = 1; return 0; }
        if (!strcmp(s, "flip_ud")) { *rot = 180; *flip = 1; return 0; }
        return -1;
    }
    if (Json_type(t) != JSON_OBJECT) return -1;
    long long r = 0;
    const JsonValue *rv = Json_object_get(t, "rot");
    if (rv && cp_ll(rv, &r)) return -1;
    r %= 360;
    if (r < 0) r += 360;
    if (r % 90) return -1;
    *rot = (int)r;
    *flip = cp_truthy(Json_object_get(t, "flip"));
    return 0;
}

static int cp_region(Cp *cp, const JsonValue *r, CpRegion *out)
{
    memset(out, 0, sizeof *out);
    const JsonValue *frs = Json_object_get(r, "fragments");
    out->name = cp_string(r, "name");
    if (!out->name || cp_ll(Json_object_get(r, "width"), &out->width) ||
        cp_ll(Json_object_get(r, "height"), &out->height) || !frs || Json_type(frs) != JSON_ARRAY)
        return cp_fail(cp, "the job's region needs name, width, height and fragments");
    const char *seg = cp_string(Json_object_get(r, "exploration"), "segment");
    out->segment = seg ? seg : cp_string(Json_object_get(r, "pipeline_preview"), "segment");
    out->nf = Json_array_len(frs);
    out->f = ARENA_CALLOC(cp->arena, out->nf ? out->nf : 1, sizeof *out->f);
    for (size_t k = 0; k < out->nf; k++) {
        const JsonValue *f = Json_array_get(frs, k), *pc = Json_object_get(f, "piece"), *cl = Json_object_get(f, "closeup");
        CpFrag *g = &out->f[k];
        if (cp_lls(Json_object_get(f, "crop"), g->crop, 4) || cp_lls(Json_object_get(f, "source"), g->source, 4) ||
            cp_turn(Json_object_get(f, "turn"), &g->rot, &g->flip))
            return cp_fail(cp, "%s: fragment %zu has no crop / source rect or an unknown turn", out->name, k);
        g->closeup = cp_truthy(cl);
        g->closeup_id = cl && Json_type(cl) == JSON_STRING ? Json_as_string(cl) : NULL;
        g->piece = -1;
        if (pc && Json_type(pc) != JSON_NULL && cp_ll(pc, &g->piece))
            return cp_fail(cp, "%s: fragment %zu has a non-integer piece", out->name, k);
        if (!g->closeup && (!pc || Json_type(pc) == JSON_NULL))
            return cp_fail(cp, "%s: fragment %zu of the strip has no piece", out->name, k);
        long long h = g->source[3] - g->source[1], w = g->source[2] - g->source[0];
        long long ch = g->rot == 90 || g->rot == 270 ? w : h, cw = g->rot == 90 || g->rot == 270 ? h : w;
        if (!g->closeup && (g->crop[3] - g->crop[1] != ch || g->crop[2] - g->crop[0] != cw))
            return cp_fail(cp, "%s: fragment %lld: its crop is not the turned size of its source", out->name, g->piece);
    }
    return CP_OK;
}

/* fragment_turn.crop_to_source */
static void cp_crop_to_source(const CpFrag *f, long long x, long long y, long long *u, long long *v)
{
    long long h = f->source[3] - f->source[1], w = f->source[2] - f->source[0];
    long long lx = x - f->crop[0], ly = y - f->crop[1], su, sv;
    switch (f->rot) {
    case 0: su = lx; sv = ly; break;
    case 90: su = ly; sv = h - 1 - lx; break;
    case 180: su = w - 1 - lx; sv = h - 1 - ly; break;
    default: su = w - 1 - ly; sv = lx; break;
    }
    if (f->flip) su = w - 1 - su;
    *u = su + f->source[0];
    *v = sv + f->source[1];
}

/* closeup_splice.crop_to_sheet: the first of the strip's own fragments holding the crop px (packed close-ups
 * skipped), through its turn; -1 off them */
static void cp_crop_to_sheet(const CpRegion *R, long long x, long long y, long long *u, long long *v, long long *piece)
{
    for (size_t k = 0; k < R->nf; k++) {
        const CpFrag *f = &R->f[k];
        if (f->closeup || x < f->crop[0] || x >= f->crop[2] || y < f->crop[1] || y >= f->crop[3]) continue;
        cp_crop_to_source(f, x, y, u, v);
        *piece = f->piece;
        return;
    }
    *u = *v = *piece = -1;
}

/* explore.frames_for_region's sheet branch: the first fragment holding the px, close-ups included, through its turn
 * (2026-10-28: the Python took the crop offset as is, so a turned piece of a whole line was read at the wrong cells;
 * fixed in both, the user: "do fix that bug") */
static void cp_region_to_sheet(const CpRegion *R, long long x, long long y, long long *u, long long *v)
{
    for (size_t k = 0; k < R->nf; k++) {
        const CpFrag *f = &R->f[k];
        if (x < f->crop[0] || x >= f->crop[2] || y < f->crop[1] || y >= f->crop[3]) continue;
        cp_crop_to_source(f, x, y, u, v);
        return;
    }
    *u = *v = -1;
}

/* ----------------------------------------------------------------------------------------------- cell frames */

/* label_port.bilinear_frame of one cell: its corner nodes a (0,0), b (0,1), c (1,0), d (1,1) -> the render point
 * (their mean) and n = -normalize(dP/dc x dP/dr); NaN when an edge crosses a seam or a corner is missing */
static void cp_frame(const double a[3], const double b[3], const double c[3], const double d[3], double P[3], double n[3])
{
    double e[4] = {0, 0, 0, 0};
    const double *pairs[4][2] = {{a, b}, {c, d}, {a, c}, {b, d}};
    for (int k = 0; k < 4; k++) {
        double x = pairs[k][0][0] - pairs[k][1][0], y = pairs[k][0][1] - pairs[k][1][1], z = pairs[k][0][2] - pairs[k][1][2];
        e[k] = sqrt((x * x + y * y) + z * z);
    }
    int ok = e[0] < CLOSEUP_PLACE_CONTINUITY && e[1] < CLOSEUP_PLACE_CONTINUITY &&
             e[2] < CLOSEUP_PLACE_CONTINUITY && e[3] < CLOSEUP_PLACE_CONTINUITY;
    double du[3], dv[3];
    for (int k = 0; k < 3; k++) {
        P[k] = (((a[k] + b[k]) + c[k]) + d[k]) / 4;
        du[k] = (((b[k] - a[k]) + d[k]) - c[k]) / 2;
        dv[k] = (((c[k] - a[k]) + d[k]) - b[k]) / 2;
    }
    double x0 = du[1] * dv[2] - du[2] * dv[1], x1 = du[2] * dv[0] - du[0] * dv[2], x2 = du[0] * dv[1] - du[1] * dv[0];
    n[0] = -x0;
    n[1] = -x1;
    n[2] = -x2;
    double nn = sqrt((n[0] * n[0] + n[1] * n[1]) + n[2] * n[2]);
    if (nn > 1e-6) {
        n[0] /= nn; n[1] /= nn; n[2] /= nn;
    } else {
        n[0] = n[1] = n[2] = NAN;
    }
    if (!ok) P[0] = P[1] = P[2] = n[0] = n[1] = n[2] = NAN;
}

static int cp_finite3(const double *p) { return isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]); }

static double cp_dot(const double *a, const double *b) { return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]; }

/* np.einsum('ij,ij->i') over 3 columns: numpy's AVX2 kernel multiplies 4 masked lanes and sums them (lane 0 + lane 2)
 * + (lane 1 + lane 3) -- bit for bit on SPICYBOY (numpy 2.4); np.sum(a * b, 1) and np.linalg.norm keep cp_dot's order */
static double cp_ein3(const double *a, const double *b) { return (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1]; }

/* ------------------------------------------------------------------------------------ the sheet's 3-D geometry */

typedef struct CpBlock {
    long long c0, c1;        /* the sheet columns it serves [c0, c1); a ledger sheet: the whole grid */
    int R, C;                /* its node grid */
    const char *seg;         /* the tifxyz directory */
    TiffFloatWindow *xyz[3];
} CpBlock;

typedef struct CpSheet {
    CpBlock *b;
    size_t nb;
    int ledger, loaded;
    long long (*refl)[2];    /* reflected sheet column ranges [a, b), sorted */
    size_t nrefl;
} CpSheet;

static void cp_close_planes(CpBlock *b)
{
    for (int k = 0; k < 3; k++) {
        if (b->xyz[k]) TiffIO_float_window_close(b->xyz[k]);
        b->xyz[k] = NULL;
    }
}

/* the block's x/y/z planes; the first opening of a block without a ledger shape takes the file's */
static int cp_open_planes(Cp *cp, CpBlock *b)
{
    if (b->xyz[0]) return CP_OK;
    char p[2048];
    for (int k = 0; k < 3; k++) {
        int W = 0, H = 0;
        snprintf(p, sizeof p, "%s/%c.tif", b->seg, "xyz"[k]);
        b->xyz[k] = TiffIO_float_window_open(p, CP_CACHE_BYTES, &W, &H);
        if (!b->xyz[k]) { cp_close_planes(b); return cp_fail(cp, "cannot open the coordinate plane %s", p); }
        if (!b->R && !b->C) { b->R = H; b->C = W; }
        else if (H != b->R || W != b->C) {
            cp_close_planes(b);
            return cp_fail(cp, "%s: coordinate TIFF differs from its ledger shape/dtype", p);
        }
    }
    return CP_OK;
}

/* a ledger's reflected pieces, their columns shifted by `shift` (block mode) */
static int cp_ledger_reflected(Cp *cp, const JsonValue *L, long long shift, long long (**refl)[2], size_t *n, size_t *cap)
{
    const JsonValue *fields = Json_object_get(L, "piece_fields"), *pieces = Json_object_get(L, "pieces");
    size_t np = Json_array_len(pieces);
    long ic0 = -1, ic1 = -1, ir = -1;
    for (size_t i = 0; i < Json_array_len(fields); i++) {
        const char *f = Json_as_string(Json_array_get(fields, i));
        if (!f) continue;
        if (!strcmp(f, "col0")) ic0 = (long)i;
        if (!strcmp(f, "col1")) ic1 = (long)i;
        if (!strcmp(f, "reflected")) ir = (long)i;
    }
    if (np && (ic0 < 0 || ic1 < 0 || ir < 0)) return cp_fail(cp, "a ledger's pieces lack col0 / col1 / reflected");
    for (size_t i = 0; i < np; i++) {
        const JsonValue *p = Json_array_get(pieces, i);
        if (!cp_truthy(Json_array_get(p, (size_t)ir))) continue;
        long long a, b;
        if (cp_ll(Json_array_get(p, (size_t)ic0), &a) || cp_ll(Json_array_get(p, (size_t)ic1), &b))
            return cp_fail(cp, "a reflected ledger piece has no integer columns");
        if (*n == *cap) {
            size_t c2 = *cap ? *cap * 2 : 64;
            long long (*g)[2] = ARENA_ALLOC(cp->arena, c2 * sizeof *g);
            if (*n) memcpy(g, *refl, *n * sizeof *g);
            *refl = g;
            *cap = c2;
        }
        (*refl)[*n][0] = a + shift - 1;
        (*refl)[*n][1] = b + shift;
        (*n)++;
    }
    return CP_OK;
}

static int cp_cmp_range(const void *x, const void *y)
{
    const long long *a = x, *b = y;
    return a[0] != b[0] ? (a[0] > b[0]) - (a[0] < b[0]) : (a[1] > b[1]) - (a[1] < b[1]);
}

typedef struct CpOrder { long long key; size_t i; } CpOrder;

static int cp_cmp_order(const void *x, const void *y)
{
    const CpOrder *a = x, *b = y;
    return a->key != b->key ? (a->key > b->key) - (a->key < b->key) : (a->i > b->i) - (a->i < b->i);
}

/* label_port.Sheet's geometry from the layers report: one ledger tifxyz, or column blocks (appended close-up
 * windows past the sheet included, stale re-staged entries skipped), and the reflected piece ranges */
static int cp_sheet_load(Cp *cp, const char *report, CpSheet *sh)
{
    if (sh->loaded) return CP_OK;
    const char *err = NULL;
    const JsonValue *rep = Json_parse_file(cp->arena, report, &err);
    if (!rep) return cp_fail(cp, "cannot read the layers report %s%s%s", report, err ? ": " : "", err ? err : "");
    const char *ledger = cp_string(rep, "ledger");
    const JsonValue *blocks = Json_object_get(rep, "blocks");
    size_t cap = 0;
    if (ledger) {
        const JsonValue *L = Json_parse_file(cp->arena, ledger, &err);
        const char *seg = L ? cp_string(L, "segment") : NULL;
        if (!seg) return cp_fail(cp, "cannot read the ledger %s or its segment", ledger);
        sh->b = ARENA_CALLOC(cp->arena, 1, sizeof *sh->b);
        sh->nb = 1;
        sh->ledger = 1;
        sh->b[0].c0 = 0;
        sh->b[0].c1 = LLONG_MAX;
        sh->b[0].seg = cp_strdup(cp->arena, seg);
        if (cp_open_planes(cp, &sh->b[0])) return CP_ERROR;
        cp_close_planes(&sh->b[0]);
        if (cp_ledger_reflected(cp, L, 0, &sh->refl, &sh->nrefl, &cap)) return CP_ERROR;
    } else if (blocks && Json_type(blocks) == JSON_ARRAY && Json_array_len(blocks)) {
        size_t nb = Json_array_len(blocks);
        CpOrder *order = ARENA_ALLOC(cp->arena, nb * sizeof *order);
        for (size_t i = 0; i < nb; i++) {
            if (cp_ll(Json_object_get(Json_array_get(blocks, i), "col0"), &order[i].key))
                return cp_fail(cp, "%s: block %zu has no integer col0", report, i);
            order[i].i = i;
        }
        qsort(order, nb, sizeof *order, cp_cmp_order);                  /* sorted by col0, stable */
        sh->b = ARENA_CALLOC(cp->arena, nb, sizeof *sh->b);
        long long end = 0;
        for (size_t k = 0; k < nb; k++) {
            const JsonValue *b = Json_array_get(blocks, order[k].i), *kv = Json_object_get(b, "k");
            long long c0, c1, w0 = -1, w1 = -1;
            const char *lp = cp_string(b, "ledger");
            if (cp_ll(Json_object_get(b, "col0"), &c0) || cp_ll(Json_object_get(b, "col1"), &c1) || !lp)
                return cp_fail(cp, "%s: a block lacks col0 / col1 / ledger", report);
            int appended = kv && Json_type(kv) == JSON_STRING && !strncmp(Json_as_string(kv), "cu:", 3);
            Arena_Mark mark = Arena_save(cp->arena);
            const JsonValue *L = Json_parse_file(cp->arena, lp, &err);
            if (!L) return cp_fail(cp, "cannot read the block ledger %s", lp);
            const JsonValue *w = Json_object_get(L, "window");
            if (w && Json_object_get(w, "col0") && cp_ll(Json_object_get(w, "col0"), &w0)) w0 = LLONG_MIN;
            if (w && Json_object_get(w, "col1") && cp_ll(Json_object_get(w, "col1"), &w1)) w1 = LLONG_MIN;
            if (w0 != c0 || w1 != c1) {
                Arena_restore(cp->arena, mark);
                if (appended) continue;          /* a close-up staged again: the report keeps its stale first window */
                return cp_fail(cp, "block window [%lld, %lld) is not the report window [%lld, %lld)", w0, w1, c0, c1);
            }
            if (c0 != end && !appended)
                return cp_fail(cp, "block at column %lld does not continue the tiling at %lld", c0, end);
            const char *seg = cp_string(L, "segment");
            long long shp[2] = {0, 0};
            const JsonValue *ng = Json_object_get(L, "node_grid");
            int has_shape = ng && Json_object_get(ng, "shape_hw") && !cp_lls(Json_object_get(ng, "shape_hw"), shp, 2);
            if (!seg) return cp_fail(cp, "the block ledger %s names no segment", lp);
            long long (*refl)[2] = sh->refl;
            size_t nrefl = sh->nrefl, rcap = cap;
            /* the ledger's members are copied out before its tree is dropped */
            char *segc = NULL;
            {
                size_t m = strlen(seg);
                segc = malloc(m + 1);
                if (!segc) return cp_fail(cp, "out of memory");
                memcpy(segc, seg, m + 1);
            }
            long long (*tmp)[2] = NULL;
            size_t ntmp = 0, tcap = 0;
            int bad = cp_ledger_reflected(cp, L, c0, &tmp, &ntmp, &tcap);
            long long (*keep)[2] = NULL;
            if (!bad && ntmp) {
                keep = malloc(ntmp * sizeof *keep);
                if (!keep) bad = cp_fail(cp, "out of memory");
                else memcpy(keep, tmp, ntmp * sizeof *keep);
            }
            Arena_restore(cp->arena, mark);
            if (bad) { free(segc); free(keep); return CP_ERROR; }
            CpBlock *B = &sh->b[sh->nb];
            B->c0 = c0;
            B->c1 = c1;
            B->seg = cp_strdup(cp->arena, segc);
            free(segc);
            if (has_shape) { B->R = (int)shp[0]; B->C = (int)shp[1]; }
            else if (cp_open_planes(cp, B)) { free(keep); return CP_ERROR; }
            cp_close_planes(B);
            if (B->C < c1 - c0 + 1) {
                free(keep);
                return cp_fail(cp, "block tifxyz %s is narrower than its window + 1", B->seg);
            }
            for (size_t i = 0; i < ntmp; i++) {
                if (nrefl == rcap) {
                    size_t c2 = rcap ? rcap * 2 : 64;
                    long long (*g)[2] = ARENA_ALLOC(cp->arena, c2 * sizeof *g);
                    if (nrefl) memcpy(g, refl, nrefl * sizeof *g);
                    refl = g;
                    rcap = c2;
                }
                refl[nrefl][0] = keep[i][0];
                refl[nrefl][1] = keep[i][1];
                nrefl++;
            }
            free(keep);
            sh->refl = refl;
            sh->nrefl = nrefl;
            cap = rcap;
            sh->nb++;
            if (c1 > end) end = c1;
        }
    } else {
        return cp_fail(cp, "%s names neither a ledger nor blocks", report);
    }
    if (sh->nrefl) qsort(sh->refl, sh->nrefl, sizeof *sh->refl, cp_cmp_range);
    for (size_t i = 0; i < sh->nrefl; i++)
        if (sh->refl[i][1] <= sh->refl[i][0] || (i && sh->refl[i][0] < sh->refl[i - 1][1]))
            return cp_fail(cp, "reflected pieces overlap in the ledger");
    sh->loaded = 1;
    return CP_OK;
}

static void cp_sheet_close(CpSheet *sh)
{
    for (size_t i = 0; i < sh->nb; i++) cp_close_planes(&sh->b[i]);
}

/* Sheet.node_col: sheet px column -> tifxyz node column (each reflected range maps onto itself) */
static long long cp_node_col(const CpSheet *sh, long long u)
{
    size_t lo = 0, hi = sh->nrefl;
    while (lo < hi) {                                                  /* the first range starting past u */
        size_t mid = (lo + hi) / 2;
        if (sh->refl[mid][0] <= u) lo = mid + 1; else hi = mid;
    }
    if (lo && u < sh->refl[lo - 1][1]) return sh->refl[lo - 1][0] + sh->refl[lo - 1][1] - 1 - u;
    return u;
}

typedef struct CpCellReq { long long r, c; size_t i, blk; } CpCellReq;

static int cp_cmp_cellreq(const void *x, const void *y)
{
    const CpCellReq *a = x, *b = y;
    if (a->blk != b->blk) return (a->blk > b->blk) - (a->blk < b->blk);
    if (a->r != b->r) return (a->r > b->r) - (a->r < b->r);
    if (a->c != b->c) return (a->c > b->c) - (a->c < b->c);
    return (a->i > b->i) - (a->i < b->i);
}

/* Sheet.cells: the render points and inward normals of sheet cells (row r, NODE column c) read from the tifxyz
 * (nodes with a coordinate below -0.5 are no surface); NaN off the sheet */
static int cp_sheet_cells(Cp *cp, CpSheet *sh, size_t n, const long long *r, const long long *c, double *P, double *N)
{
    for (size_t i = 0; i < 3 * n; i++) P[i] = N[i] = NAN;
    if (!n) return CP_OK;
    CpCellReq *q = malloc(n * sizeof *q);
    if (!q) return cp_fail(cp, "out of memory");
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        size_t blk = 0;
        if (!sh->ledger) {
            size_t lo = 0, hi = sh->nb;
            while (lo < hi) {
                size_t mid = (lo + hi) / 2;
                if (sh->b[mid].c0 <= c[i]) lo = mid + 1; else hi = mid;
            }
            if (!lo || c[i] >= sh->b[lo - 1].c1) continue;
            blk = lo - 1;
        }
        q[m].r = r[i];
        q[m].c = c[i] - sh->b[blk].c0;
        q[m].i = i;
        q[m].blk = blk;
        m++;
    }
    qsort(q, m, sizeof *q, cp_cmp_cellreq);
    int rc = CP_OK;
    for (size_t at = 0; at < m && rc == CP_OK;) {
        CpBlock *B = &sh->b[q[at].blk];
        size_t end = at;
        while (end < m && q[end].blk == q[at].blk) end++;
        /* uncompressed planes: per sample row, only rows r and r + 1 over that row's columns (the bytes numpy's
         * memory map touches; whole decoded strips cost ~80x more on the PHerc1203 sheet's 42,369-column strips) */
        Arena_T ra = Arena_new();
        TiffRowReader rd[3];
        int rows = 1, opened = 0;
        char p[2048];
        for (int pl = 0; pl < 3 && rows; pl++) {
            snprintf(p, sizeof p, "%s/%c.tif", B->seg, "xyz"[pl]);
            rows = TiffIO_rows_open(ra, p, &rd[pl]) == 0 && rd[pl].px_bytes == 4;
            if (rows) opened = pl + 1;
            if (rows && (!B->R || !B->C)) { B->R = rd[pl].H; B->C = rd[pl].W; }
            if (rows && (rd[pl].H != B->R || rd[pl].W != B->C)) {
                rc = cp_fail(cp, "%s: coordinate TIFF differs from its ledger shape/dtype", p);
                rows = 0;
            }
        }
        if (rows && !rc) {
            float *buf = NULL;
            size_t cap = 0;
            for (size_t k = at; k < end && rc == CP_OK;) {
                size_t e = k;
                long long lo = LLONG_MAX, hi = -1;
                while (e < end && q[e].r == q[k].r) {
                    if (q[e].c >= 0 && q[e].c + 1 < B->C) { if (q[e].c < lo) lo = q[e].c; if (q[e].c > hi) hi = q[e].c; }
                    e++;
                }
                long long rr = q[k].r;
                if (hi >= 0 && rr >= 0 && rr + 1 < B->R) {
                    size_t span = (size_t)(hi - lo + 2);
                    if (6 * span > cap) {
                        free(buf);
                        cap = 6 * span;
                        buf = malloc(cap * sizeof *buf);
                        if (!buf) { rc = cp_fail(cp, "out of memory"); break; }
                    }
                    for (int pl = 0; pl < 3 && !rc; pl++)
                        for (int dr = 0; dr < 2 && !rc; dr++)
                            if (TiffIO_rows_read_f32(&rd[pl], (int)(rr + dr), (int)lo, (int)span, buf + ((size_t)pl * 2 + (size_t)dr) * span))
                                rc = cp_fail(cp, "cannot read row %lld of %s", rr + dr, B->seg);
                    for (size_t t = k; t < e && !rc; t++) {
                        long long cc = q[t].c;
                        if (!(cc >= 0 && cc + 1 < B->C)) continue;
                        double node[4][3];
                        for (int j = 0; j < 4; j++) {
                            int gone = 0;
                            size_t col = (size_t)(cc - lo) + (size_t)(j & 1);
                            for (int pl = 0; pl < 3; pl++) {
                                node[j][pl] = (double)buf[((size_t)pl * 2 + (size_t)(j >> 1)) * span + col];
                                gone |= node[j][pl] < -0.5;
                            }
                            if (gone) node[j][0] = node[j][1] = node[j][2] = NAN;
                        }
                        cp_frame(node[0], node[1], node[2], node[3], P + 3 * q[t].i, N + 3 * q[t].i);
                    }
                }
                k = e;
            }
            free(buf);
        }
        for (int pl = 0; pl < opened; pl++) TiffIO_rows_close(&rd[pl]);
        Arena_dispose(&ra);
        if (rows || rc) { at = end; continue; }
        for (size_t k = at; k < end && rc == CP_OK; k++) {
            long long rr = q[k].r, cc = q[k].c;
            if (!(rr >= 0 && rr + 1 < B->R && cc >= 0 && cc + 1 < B->C)) continue;
            if (cp_open_planes(cp, B)) { rc = CP_ERROR; break; }
            float w[3][4];
            for (int pl = 0; pl < 3; pl++)
                if (TiffIO_float_window_read(B->xyz[pl], (int)rr, (int)cc, 2, 2, w[pl])) {
                    rc = cp_fail(cp, "cannot read the cell (%lld, %lld) of %s", rr, cc, B->seg);
                    break;
                }
            if (rc) break;
            double node[4][3];
            for (int j = 0; j < 4; j++) {
                int gone = 0;
                for (int pl = 0; pl < 3; pl++) {
                    node[j][pl] = (double)w[pl][j];
                    gone |= node[j][pl] < -0.5;
                }
                if (gone) node[j][0] = node[j][1] = node[j][2] = NAN;
            }
            cp_frame(node[0], node[1], node[2], node[3], P + 3 * q[k].i, N + 3 * q[k].i);
        }
        cp_close_planes(B);
        at = end;
    }
    free(q);
    return rc;
}

/* explore.frames_for_region's segment branch: the line's own tifxyz (an exploration / pipeline preview region);
 * nodes that are not finite or have a negative coordinate are no surface */
static int cp_segment_cells(Cp *cp, const char *segment, size_t n, const long long *r, const long long *c, double *P, double *N)
{
    CpBlock B;
    memset(&B, 0, sizeof B);
    B.seg = segment;
    for (size_t i = 0; i < 3 * n; i++) P[i] = N[i] = NAN;
    if (cp_open_planes(cp, &B)) return CP_ERROR;
    int rc = CP_OK;
    for (size_t i = 0; i < n && rc == CP_OK; i++) {
        if (!(r[i] >= 0 && c[i] >= 0 && r[i] + 1 < B.R && c[i] + 1 < B.C)) continue;
        float w[3][4];
        for (int pl = 0; pl < 3 && rc == CP_OK; pl++)
            if (TiffIO_float_window_read(B.xyz[pl], (int)r[i], (int)c[i], 2, 2, w[pl]))
                rc = cp_fail(cp, "cannot read the cell (%lld, %lld) of %s", r[i], c[i], segment);
        if (rc) break;
        double node[4][3];
        for (int j = 0; j < 4; j++) {
            int gone = 0;
            for (int pl = 0; pl < 3; pl++) {
                node[j][pl] = (double)w[pl][j];
                gone |= !isfinite(node[j][pl]) || node[j][pl] < 0;
            }
            if (gone) node[j][0] = node[j][1] = node[j][2] = NAN;
        }
        cp_frame(node[0], node[1], node[2], node[3], P + 3 * i, N + 3 * i);
    }
    cp_close_planes(&B);
    return rc;
}

/* --------------------------------------------------------------------------------------- the close-up's canvas */

typedef struct CpCanvas {
    int H, W;
    float *X;                /* H x W nodes, (x, y, z) each, as the tifxyz holds them */
    uint8_t *ok;             /* a node with every coordinate above -0.5 inside the mask */
} CpCanvas;

/* closeup_splice.closeup_grid: the close-up's final tifxyz and its valid nodes */
static int cp_canvas_load(Cp *cp, const char *dir, CpCanvas *cv)
{
    char p[2048];
    float *plane = NULL;
    int H = 0, W = 0;
    for (int k = 0; k < 3; k++) {
        int w = 0, h = 0;
        snprintf(p, sizeof p, "%s/%c.tif", dir, "xyz"[k]);
        TiffFloatWindow *r = TiffIO_float_window_open(p, CP_CACHE_BYTES, &w, &h);
        if (!r) { free(plane); return cp_fail(cp, "cannot open the close-up grid %s", p); }
        if (!k) {
            H = h;
            W = w;
            if (H < 2 || W < 2) { TiffIO_float_window_close(r); return cp_fail(cp, "the close-up grid %s is too small", p); }
            cv->X = ARENA_ALLOC(cp->arena, (size_t)H * (size_t)W * 3 * sizeof *cv->X);
            plane = malloc((size_t)H * (size_t)W * sizeof *plane);
            if (!plane) { TiffIO_float_window_close(r); return cp_fail(cp, "out of memory"); }
        } else if (h != H || w != W) {
            TiffIO_float_window_close(r);
            free(plane);
            return cp_fail(cp, "the close-up grid's planes differ in size (%s)", p);
        }
        int bad = TiffIO_float_window_read(r, 0, 0, H, W, plane);
        TiffIO_float_window_close(r);
        if (bad) { free(plane); return cp_fail(cp, "cannot read %s", p); }
        for (size_t i = 0; i < (size_t)H * (size_t)W; i++) cv->X[3 * i + (size_t)k] = plane[i];
    }
    free(plane);
    uint8_t *mask = NULL;
    int D = 0, MH = 0, MW = 0;
    snprintf(p, sizeof p, "%s/mask.tif", dir);
    if (TiffIO_load(cp->arena, p, &mask, &D, &MH, &MW) || D != 1 || MH != H || MW != W)
        return cp_fail(cp, "cannot read the close-up mask %s at %d x %d", p, W, H);
    cv->H = H;
    cv->W = W;
    cv->ok = ARENA_ALLOC(cp->arena, (size_t)H * (size_t)W);
    for (size_t i = 0; i < (size_t)H * (size_t)W; i++) {
        const float *x = cv->X + 3 * i;
        cv->ok[i] = (uint8_t)(x[0] > -0.5f && x[1] > -0.5f && x[2] > -0.5f && mask[i] > 0);
    }
    return CP_OK;
}

static void cp_swap_node(CpCanvas *cv, size_t i, size_t j)
{
    for (int k = 0; k < 3; k++) {
        float t = cv->X[3 * i + (size_t)k];
        cv->X[3 * i + (size_t)k] = cv->X[3 * j + (size_t)k];
        cv->X[3 * j + (size_t)k] = t;
    }
    uint8_t o = cv->ok[i];
    cv->ok[i] = cv->ok[j];
    cv->ok[j] = o;
}

/* closeup_splice.turn_grid, in place: rot180 reverses rows and columns, flip_ud rows, flip_lr columns */
static void cp_canvas_turn(CpCanvas *cv, const char *rot)
{
    size_t H = (size_t)cv->H, W = (size_t)cv->W;
    int rows = !strcmp(rot, "rot180") || !strcmp(rot, "flip_ud"), cols = !strcmp(rot, "rot180") || !strcmp(rot, "flip_lr");
    if (rows)
        for (size_t r = 0; r < H / 2; r++)
            for (size_t c = 0; c < W; c++) cp_swap_node(cv, r * W + c, (H - 1 - r) * W + c);
    if (cols)
        for (size_t r = 0; r < H; r++)
            for (size_t c = 0; c < W / 2; c++) cp_swap_node(cv, r * W + c, r * W + (W - 1 - c));
}

/* the cell (r, c) whose four nodes are valid (closeup_splice's cv) */
static int cp_cell_ok(const CpCanvas *cv, long long r, long long c)
{
    size_t W = (size_t)cv->W, i = (size_t)r * W + (size_t)c;
    return cv->ok[i] && cv->ok[i + 1] && cv->ok[i + W] && cv->ok[i + W + 1];
}

/* label_port.cell_frames on the close-up grid (its -1 nodes are NOT masked: a missing node makes a seam edge) */
static void cp_grid_frame(const CpCanvas *cv, long long r, long long c, double P[3], double n[3])
{
    if (r < 0 || c < 0 || r >= cv->H || c >= cv->W) { P[0] = P[1] = P[2] = n[0] = n[1] = n[2] = NAN; return; }
    int ok = r + 1 < cv->H && c + 1 < cv->W;
    long long r1 = ok ? r + 1 : r, c1 = ok ? c + 1 : c;
    double nd[4][3];
    long long rs[4] = {r, r, r1, r1}, cs[4] = {c, c1, c, c1};
    for (int j = 0; j < 4; j++) {
        const float *x = cv->X + 3 * ((size_t)rs[j] * (size_t)cv->W + (size_t)cs[j]);
        nd[j][0] = (double)x[0];
        nd[j][1] = (double)x[1];
        nd[j][2] = (double)x[2];
    }
    cp_frame(nd[0], nd[1], nd[2], nd[3], P, n);
    if (!ok) P[0] = P[1] = P[2] = n[0] = n[1] = n[2] = NAN;
}

typedef struct CpCells { size_t n; int32_t *rr, *cc; double *P, *N; } CpCells;

/* closeup_splice.closeup_cells: every CELL_STEP-th valid cell's centre and inward frame (in the scratch arena a) */
static void cp_closeup_cells(Arena_T a, const CpCanvas *cv, CpCells *out)
{
    size_t m = 0;
    for (long long r = 0; r < cv->H - 1; r += CLOSEUP_PLACE_CELL_STEP)
        for (long long c = 0; c < cv->W - 1; c += CLOSEUP_PLACE_CELL_STEP) m += (size_t)cp_cell_ok(cv, r, c);
    out->rr = ARENA_ALLOC(a, (m ? m : 1) * sizeof *out->rr);
    out->cc = ARENA_ALLOC(a, (m ? m : 1) * sizeof *out->cc);
    out->P = ARENA_ALLOC(a, (m ? m : 1) * 3 * sizeof *out->P);
    out->N = ARENA_ALLOC(a, (m ? m : 1) * 3 * sizeof *out->N);
    out->n = 0;
    for (long long r = 0; r < cv->H - 1; r += CLOSEUP_PLACE_CELL_STEP)
        for (long long c = 0; c < cv->W - 1; c += CLOSEUP_PLACE_CELL_STEP) {
            if (!cp_cell_ok(cv, r, c)) continue;
            double *P = out->P + 3 * out->n, *N = out->N + 3 * out->n;
            cp_grid_frame(cv, r, c, P, N);
            if (!cp_finite3(P) || !cp_finite3(N)) continue;
            out->rr[out->n] = (int32_t)r;
            out->cc[out->n] = (int32_t)c;
            out->n++;
        }
}

/* ------------------------------------------------------------------------- exact float64 nearest-point search */

typedef struct CpHash {
    double cell, lo[3];
    size_t n, ncell;
    const double *P;         /* n x 3, not owned */
    uint64_t *key;           /* the occupied cells, ascending */
    size_t *start;           /* ncell + 1 */
    size_t *order;           /* the points of each cell, ascending index */
} CpHash;

typedef struct CpKeyIdx { uint64_t key; size_t i; } CpKeyIdx;

static int cp_cmp_keyidx(const void *x, const void *y)
{
    const CpKeyIdx *a = x, *b = y;
    return a->key != b->key ? (a->key > b->key) - (a->key < b->key) : (a->i > b->i) - (a->i < b->i);
}

static uint64_t cp_hash_key(long long ix, long long iy, long long iz)
{
    return ((uint64_t)ix << 42) | ((uint64_t)iy << 21) | (uint64_t)iz;
}

/* the points' cells of size `cell` (the search bound: every point closer than it lies in one of 27 cells), in a */
static int cp_hash_build(Cp *cp, Arena_T a, CpHash *h, const double *P, size_t n, double cell)
{
    memset(h, 0, sizeof *h);
    h->P = P;
    h->n = n;
    h->cell = cell;
    double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        if (!cp_finite3(P + 3 * i)) continue;
        m++;
        for (int k = 0; k < 3; k++) {
            if (P[3 * i + (size_t)k] < lo[k]) lo[k] = P[3 * i + (size_t)k];
            if (P[3 * i + (size_t)k] > hi[k]) hi[k] = P[3 * i + (size_t)k];
        }
    }
    if (!m) return CP_OK;
    for (int k = 0; k < 3; k++) {
        h->lo[k] = lo[k] - 2 * cell;
        if ((hi[k] - h->lo[k]) / cell > (double)((1 << 21) - 4)) return cp_fail(cp, "the points span too far for the search grid");
    }
    CpKeyIdx *ki = malloc(m * sizeof *ki);
    if (!ki) return cp_fail(cp, "out of memory");
    size_t j = 0;
    for (size_t i = 0; i < n; i++) {
        const double *p = P + 3 * i;
        if (!cp_finite3(p)) continue;
        ki[j].key = cp_hash_key((long long)floor((p[0] - h->lo[0]) / cell), (long long)floor((p[1] - h->lo[1]) / cell),
                                (long long)floor((p[2] - h->lo[2]) / cell));
        ki[j].i = i;
        j++;
    }
    qsort(ki, m, sizeof *ki, cp_cmp_keyidx);
    size_t nc = 0;
    for (size_t i = 0; i < m; i++) nc += !i || ki[i].key != ki[i - 1].key;
    h->key = ARENA_ALLOC(a, nc * sizeof *h->key);
    h->start = ARENA_ALLOC(a, (nc + 1) * sizeof *h->start);
    h->order = ARENA_ALLOC(a, m * sizeof *h->order);
    nc = 0;
    for (size_t i = 0; i < m; i++) {
        if (!i || ki[i].key != ki[i - 1].key) { h->key[nc] = ki[i].key; h->start[nc] = i; nc++; }
        h->order[i] = ki[i].i;
    }
    h->start[nc] = m;
    h->ncell = nc;
    free(ki);
    return CP_OK;
}

static size_t cp_hash_cell(const CpHash *h, uint64_t key)
{
    size_t lo = 0, hi = h->ncell;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (h->key[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo < h->ncell && h->key[lo] == key ? lo : CP_NOIDX;
}

static double cp_sqdist(const double *p, const double *q)
{
    double a = q[0] - p[0], b = q[1] - p[1], c = q[2] - p[2];
    return (a * a + b * b) + c * c;
}

/* up to k points strictly closer than sqrt(bound2), nearest first (ties: the lower index) */
static size_t cp_hash_knearest(const CpHash *h, const double q[3], double bound2, size_t k, size_t *idx, double *d2)
{
    size_t m = 0;
    if (!h->ncell || !cp_finite3(q) || !k) return 0;
    long long ix = (long long)floor((q[0] - h->lo[0]) / h->cell), iy = (long long)floor((q[1] - h->lo[1]) / h->cell),
              iz = (long long)floor((q[2] - h->lo[2]) / h->cell);
    for (long long a = ix - 1; a <= ix + 1; a++)
        for (long long b = iy - 1; b <= iy + 1; b++)
            for (long long c = iz - 1; c <= iz + 1; c++) {
                if (a < 0 || b < 0 || c < 0 || a >= (1 << 21) || b >= (1 << 21) || c >= (1 << 21)) continue;
                size_t cell = cp_hash_cell(h, cp_hash_key(a, b, c));
                if (cell == CP_NOIDX) continue;
                for (size_t s = h->start[cell]; s < h->start[cell + 1]; s++) {
                    size_t i = h->order[s];
                    double d = cp_sqdist(h->P + 3 * i, q);
                    if (!(d < bound2)) continue;
                    if (m == k && (d > d2[m - 1] || (d == d2[m - 1] && i > idx[m - 1]))) continue;
                    size_t at = m < k ? m++ : m - 1;
                    while (at > 0 && (d2[at - 1] > d || (d2[at - 1] == d && idx[at - 1] > i))) {
                        d2[at] = d2[at - 1];
                        idx[at] = idx[at - 1];
                        at--;
                    }
                    d2[at] = d;
                    idx[at] = i;
                }
            }
    return m;
}

/* -------------------------------------------------------------------------------- the physical matcher (index) */

typedef struct CpIndex {
    const CpCanvas *cv;
    const uint8_t *valid;    /* H x W */
    long long stride;
    size_t n;
    long long *rr, *cc;
    double *P;
    CpHash hash;
} CpIndex;

/* annotator_compare.RegionIndex(.., xyz=X, valid=valid): every stride-th valid cell plus one cell of each tile the
 * regular grid misses, with their frames (in the scratch arena a) */
static int cp_index_build(Cp *cp, Arena_T a, CpIndex *ix, const CpCanvas *cv, const uint8_t *valid)
{
    memset(ix, 0, sizeof *ix);
    ix->cv = cv;
    ix->valid = valid;
    long long H = cv->H, W = cv->W, s = (long long)CLOSEUP_PLACE_INDEX_STRIDE;
    if (H * W < 1000000 && s > 4) s = 4;
    ix->stride = s;
    long long nty = (H + s - 1) / s, ntx = (W + s - 1) / s;
    size_t cap = (size_t)(nty * ntx) * 2 + 1;
    long long *rr = malloc(cap * sizeof *rr), *cc = malloc(cap * sizeof *cc);
    if (!rr || !cc) { free(rr); free(cc); return cp_fail(cp, "out of memory"); }
    size_t m = 0;
    for (long long r = 0; r < H; r += s)
        for (long long c = 0; c < W; c += s)
            if (valid[r * W + c] && r < H - 1 && c < W - 1) { rr[m] = r; cc[m] = c; m++; }
    for (long long ty = 0; ty < nty; ty++)
        for (long long tx = 0; tx < ntx; tx++) {
            long long r0 = ty * s, c0 = tx * s;
            if (valid[r0 * W + c0]) continue;
            long long r1 = r0 + s < H ? r0 + s : H, c1 = c0 + s < W ? c0 + s : W;
            int any = 0;
            for (long long r = r0; r < r1 && !any; r++)
                for (long long c = c0; c < c1; c++) if (valid[r * W + c]) { any = 1; break; }
            if (!any) continue;
            long long rb = r0 + s < H - 1 ? r0 + s : H - 1, cb = c0 + s < W - 1 ? c0 + s : W - 1;
            size_t cnt = 0;
            for (long long r = r0; r < rb; r++)
                for (long long c = c0; c < cb; c++) cnt += valid[r * W + c] != 0;
            if (!cnt) continue;
            size_t want = cnt / 2, seen = 0;
            for (long long r = r0; r < rb; r++)
                for (long long c = c0; c < cb; c++)
                    if (valid[r * W + c] && seen++ == want) { rr[m] = r; cc[m] = c; m++; }
        }
    ix->rr = ARENA_ALLOC(a, (m ? m : 1) * sizeof *ix->rr);
    ix->cc = ARENA_ALLOC(a, (m ? m : 1) * sizeof *ix->cc);
    ix->P = ARENA_ALLOC(a, (m ? m : 1) * 3 * sizeof *ix->P);
    for (size_t i = 0; i < m; i++) {
        double n[3];
        double *P = ix->P + 3 * ix->n;
        cp_grid_frame(cv, rr[i], cc[i], P, n);
        if (!cp_finite3(P) || !cp_finite3(n)) continue;
        ix->rr[ix->n] = rr[i];
        ix->cc[ix->n] = cc[i];
        ix->n++;
    }
    free(rr);
    free(cc);
    return cp_hash_build(cp, a, &ix->hash, ix->P, ix->n, (double)(2 * s));
}

/* label_port.agree */
static int cp_agree(const double *p, const double *nm, const double *q, const double *m, double *h, double *t)
{
    double d[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
    *h = cp_ein3(d, nm);
    double r0 = d[0] - *h * nm[0], r1 = d[1] - *h * nm[1], r2 = d[2] - *h * nm[2];
    *t = sqrt((r0 * r0 + r1 * r1) + r2 * r2);
    double cs = cp_ein3(nm, m);
    return fabs(*h) <= CLOSEUP_PLACE_NORMAL_TOL && *t <= CLOSEUP_PLACE_TANGENT_TOL && fabs(cs) >= CLOSEUP_PLACE_MIN_COS &&
           isfinite(*h) && isfinite(*t) && isfinite(cs);
}

static double cp_nan_to_num(double x) { return isfinite(x) ? x : 0.0; }

static long long cp_clip_ll(long long x, long long lo, long long hi) { return x < lo ? lo : x > hi ? hi : x; }

/* RegionIndex.match: each sample's cell on the canvas (tr, tc; -1 = none), its offset along the cell's normal and
 * the normals' agreement */
static void cp_index_match(const CpIndex *ix, size_t n, const double *P, const double *N, long long *tr, long long *tc,
                           double *shifted, double *sign)
{
    const CpCanvas *cv = ix->cv;
    long long s = ix->stride, H = cv->H, W = cv->W, lim = 3 * s;
    size_t K = ix->n < CLOSEUP_PLACE_INDEX_K ? ix->n : CLOSEUP_PLACE_INDEX_K;
    double bound = (double)(2 * s);
    for (size_t i = 0; i < n; i++) {
        tr[i] = tc[i] = -1;
        shifted[i] = 0.0;
        sign[i] = 1.0;
        const double *p = P + 3 * i, *nm = N + 3 * i;
        if (!ix->n || !cp_finite3(p) || !cp_finite3(nm)) continue;
        size_t idx[CLOSEUP_PLACE_INDEX_K];
        double d2[CLOSEUP_PLACE_INDEX_K];
        size_t k = cp_hash_knearest(&ix->hash, p, bound * bound, K, idx, d2);
        if (!k) continue;
        long long cr[CLOSEUP_PLACE_INDEX_K], ccl[CLOSEUP_PLACE_INDEX_K];
        double cq[CLOSEUP_PLACE_INDEX_K][3], cm[CLOSEUP_PLACE_INDEX_K][3], cost[CLOSEUP_PLACE_INDEX_K];
        int cok[CLOSEUP_PLACE_INDEX_K];
        size_t chosen = CP_NOIDX;
        double best = INFINITY;
        for (size_t j = 0; j < k; j++) {
            long long r = ix->rr[idx[j]], c = ix->cc[idx[j]];
            int use = 1;
            for (int it = 0; it < CLOSEUP_PLACE_PROJECT_ITERS; it++) {
                double q[3], m[3], qu[3], qv[3], un[3];
                cp_grid_frame(cv, r, c, q, m);
                long long dcs = c < W - 2 ? 1 : -1, drs = r < H - 2 ? 1 : -1;
                cp_grid_frame(cv, r, c + dcs, qu, un);
                cp_grid_frame(cv, r + drs, c, qv, un);
                double u[3], v[3], dl[3];
                for (int a = 0; a < 3; a++) {
                    u[a] = (qu[a] - q[a]) * (double)dcs;
                    v[a] = (qv[a] - q[a]) * (double)drs;
                    dl[a] = p[a] - q[a];
                }
                double aa = cp_ein3(u, u), bb = cp_ein3(u, v), ee = cp_ein3(v, v), det = aa * ee - bb * bb;
                double up = cp_ein3(u, dl), vp = cp_ein3(v, dl);
                int usable = isfinite(det) && det > 1e-8;
                double den = usable ? det : 1.0;
                double dc = rint(cp_nan_to_num((ee * up - bb * vp) / den)), dr = rint(cp_nan_to_num((aa * vp - bb * up) / den));
                use = use && usable && fabs(dc) <= (double)lim && fabs(dr) <= (double)lim;
                double dcc = dc < -(double)lim ? -(double)lim : dc > (double)lim ? (double)lim : dc;
                double drc = dr < -(double)lim ? -(double)lim : dr > (double)lim ? (double)lim : dr;
                c = cp_clip_ll(c + (long long)dcc, 0, W - 2);
                r = cp_clip_ll(r + (long long)drc, 0, H - 2);
            }
            double h, t;
            cp_grid_frame(cv, r, c, cq[j], cm[j]);
            int ok = cp_agree(p, nm, cq[j], cm[j], &h, &t) && use && ix->valid[r * W + c];
            cr[j] = r;
            ccl[j] = c;
            cok[j] = ok;
            cost[j] = ok ? fabs(h) + t : INFINITY;
            if (cost[j] < best) { best = cost[j]; chosen = j; }
        }
        if (chosen == CP_NOIDX) continue;
        const double *qs = cq[chosen], *ms = cm[chosen];
        int keep = 1;
        for (size_t j = 0; j < k && keep; j++) {
            if (!cok[j]) continue;
            double dq[3] = {cq[j][0] - qs[0], cq[j][1] - qs[1], cq[j][2] - qs[2]};
            if (fabs(cp_ein3(dq, ms)) > CLOSEUP_PLACE_AMBIGUOUS_VOX) keep = 0;
        }
        if (!keep) continue;
        double dp[3] = {p[0] - qs[0], p[1] - qs[1], p[2] - qs[2]};
        tr[i] = cr[chosen];
        tc[i] = ccl[chosen];
        shifted[i] = cp_ein3(dp, ms);
        sign[i] = cp_ein3(nm, ms);
    }
}

/* ------------------------------------------------------------------------------------------------- the job */

typedef struct CpJob {
    const char *cid, *grid, *operation, *region_valid, *layers_report, *source_valid_tif, *source_valid_png;
    const char *live_region, *plan_path, *plan_rel, *tool, *coverage_failure, *seed_receipt;
    const JsonValue *seed_box;
    long long rect[4], page_box[4];
    long long *drop;
    size_t ndrop;
    const char **replaced;
    size_t nreplaced;
    int whole;
    CpRegion reg;
} CpJob;

static int cp_job(Cp *cp, const char *path, CpJob *job)
{
    const char *err = NULL;
    const JsonValue *j = Json_parse_file(cp->arena, path, &err);
    memset(job, 0, sizeof *job);
    if (!j) return cp_fail(cp, "cannot read the placement job %s%s%s", path, err ? ": " : "", err ? err : "");
    const char *schema = cp_string(j, "schema");
    if (!schema || strcmp(schema, "closeup-place-job-v1"))
        return cp_fail(cp, "%s is not a closeup-place-job-v1", path);
    job->cid = cp_string(j, "cid");
    job->grid = cp_string(j, "grid");
    job->operation = cp_string(j, "operation");
    job->region_valid = cp_string(j, "region_valid");
    job->layers_report = cp_string(j, "layers_report");
    job->source_valid_tif = cp_string(j, "source_valid_tif");
    job->source_valid_png = cp_string(j, "source_valid_png");
    job->live_region = cp_string(j, "live_region");
    job->plan_path = cp_string(j, "window_plan");
    job->plan_rel = cp_string(j, "window_plan_rel");
    job->tool = cp_string(j, "tool");
    job->coverage_failure = cp_string(j, "coverage_failure");
    job->seed_receipt = cp_string(j, "seed_receipt");
    job->seed_box = Json_object_get(j, "seed_box");
    job->whole = cp_truthy(Json_object_get(j, "whole_region"));
    const JsonValue *drop = Json_object_get(j, "drop_pieces"), *rep = Json_object_get(j, "replaced");
    if (!job->cid || !job->grid || !job->region_valid || !job->layers_report || !job->plan_path || !job->plan_rel ||
        !job->tool || cp_lls(Json_object_get(j, "rect"), job->rect, 4) || cp_lls(Json_object_get(j, "page_box"), job->page_box, 4) ||
        !drop || Json_type(drop) != JSON_ARRAY)
        return cp_fail(cp, "%s lacks cid, grid, region_valid, layers_report, window_plan(_rel), tool, rect, page_box or drop_pieces", path);
    job->ndrop = Json_array_len(drop);
    job->drop = ARENA_ALLOC(cp->arena, (job->ndrop ? job->ndrop : 1) * sizeof *job->drop);
    for (size_t i = 0; i < job->ndrop; i++)
        if (cp_ll(Json_array_get(drop, i), &job->drop[i])) return cp_fail(cp, "drop_pieces must be integers");
    job->nreplaced = rep ? Json_array_len(rep) : 0;
    job->replaced = ARENA_ALLOC(cp->arena, (job->nreplaced ? job->nreplaced : 1) * sizeof *job->replaced);
    for (size_t i = 0; i < job->nreplaced; i++) {
        job->replaced[i] = Json_as_string(Json_array_get(rep, i));
        if (!job->replaced[i]) return cp_fail(cp, "replaced must hold close-up ids");
    }
    return cp_region(cp, Json_object_get(j, "region"), &job->reg);
}

static int cp_dropped(const CpJob *job, long long p)
{
    for (size_t i = 0; i < job->ndrop; i++) if (job->drop[i] == p) return 1;
    return 0;
}

/* ------------------------------------------------------------------------------------- masks of the strip line */

/* the mask values (> 0) at sample px (ys ascending): a PNG read row by row up to the last sample */
static int cp_png_lookup(Cp *cp, const char *path, size_t n, const long long *ys, const long long *xs, uint8_t *out)
{
    PngRows pr = NULL;
    int W = 0, H = 0;
    Arena_Mark mark = Arena_save(cp->arena);
    if (PngRows_open(cp->arena, path, &pr, &W, &H)) return cp_fail(cp, "Invalid source-mask PNG %s", path);
    uint8_t *row = ARENA_ALLOC(cp->arena, (size_t)W);
    int rc = CP_OK;
    long long have = -1;
    for (size_t i = 0; i < n && rc == CP_OK; i++) {
        if (ys[i] < 0 || ys[i] >= H || xs[i] < 0 || xs[i] >= W) { rc = cp_fail(cp, "PNG mask sampled outside its image"); break; }
        if (i && ys[i] < ys[i - 1]) { rc = cp_fail(cp, "mask samples out of row order"); break; }
        while (have < ys[i]) {
            if (PngRows_next(pr, row)) { rc = cp_fail(cp, "Source-mask PNG %s has too few decoded rows", path); break; }
            have++;
        }
        if (rc) break;
        out[i] = row[xs[i]] > 0;
    }
    PngRows_close(pr);
    Arena_restore(cp->arena, mark);
    return rc;
}

/* closeup_mask.FrozenMask: the request's window of the original strip mask, frozen at request time */
static int cp_frozen_lookup(Cp *cp, const CpJob *job, size_t n, const long long *ys, const long long *xs, uint8_t *out)
{
    TIFF *tif = TIFFOpen(job->source_valid_tif, "r");
    if (!tif) return cp_fail(cp, "cannot open the frozen source mask %s", job->source_valid_tif);
    char *desc = NULL;
    uint32_t w = 0, h = 0;
    uint16_t bps = 0, spp = 1;
    int rc = CP_OK;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &h);
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    Arena_Mark mark = Arena_save(cp->arena);
    const JsonValue *meta = NULL;
    if (TIFFGetField(tif, TIFFTAG_IMAGEDESCRIPTION, &desc) && desc) meta = Json_parse(cp->arena, desc, NULL);
    long long rect[4], shape[2];
    const char *schema = meta ? cp_string(meta, "schema") : NULL;
    if (!schema || strcmp(schema, "closeup-source-valid-window-v1"))
        rc = cp_fail(cp, "Unknown frozen source mask schema");
    else if (cp_lls(Json_object_get(meta, "rect"), rect, 4) || cp_lls(Json_object_get(meta, "line_shape"), shape, 2) ||
             (long long)w != rect[2] - rect[0] || (long long)h != rect[3] - rect[1] || bps != 8 || spp != 1)
        rc = cp_fail(cp, "Frozen source mask dimensions changed");
    else if (memcmp(rect, job->rect, sizeof rect))
        rc = cp_fail(cp, "Frozen source mask selection changed");
    else if (shape[0] != job->reg.height || shape[1] != job->reg.width)
        rc = cp_fail(cp, "Frozen source mask line dimensions changed");
    uint8_t *img = NULL;
    if (!rc) {
        img = ARENA_CALLOC(cp->arena, (size_t)w * (size_t)h, 1);
        if (TIFFIsTiled(tif)) {
            uint32_t tw = 0, th = 0;
            TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
            TIFFGetField(tif, TIFFTAG_TILELENGTH, &th);
            tmsize_t ts = TIFFTileSize(tif);
            uint8_t *tile = tw && th && ts > 0 ? malloc((size_t)ts) : NULL;
            if (!tile) rc = cp_fail(cp, "cannot read the frozen source mask's tiles");
            for (uint32_t y = 0; !rc && y < h; y += th)
                for (uint32_t x = 0; !rc && x < w; x += tw) {
                    if (TIFFReadTile(tif, tile, x, y, 0, 0) < 0) { rc = cp_fail(cp, "cannot read the frozen source mask"); break; }
                    for (uint32_t r = 0; r < th && y + r < h; r++)
                        for (uint32_t c = 0; c < tw && x + c < w; c++)
                            img[(size_t)(y + r) * w + (x + c)] = tile[(size_t)r * tw + c];
                }
            free(tile);
        } else {
            for (uint32_t y = 0; !rc && y < h; y++)
                if (TIFFReadScanline(tif, img + (size_t)y * w, y, 0) < 0) rc = cp_fail(cp, "cannot read the frozen source mask");
        }
    }
    for (size_t i = 0; !rc && i < n; i++) {
        if (ys[i] < job->rect[1] || ys[i] >= job->rect[3] || xs[i] < job->rect[0] || xs[i] >= job->rect[2]) {
            rc = cp_fail(cp, "Frozen source mask sampled outside its retained window");
            break;
        }
        out[i] = img[(size_t)(ys[i] - job->rect[1]) * w + (size_t)(xs[i] - job->rect[0])] > 0;
    }
    TIFFClose(tif);
    Arena_restore(cp->arena, mark);
    return rc;
}

/* ---------------------------------------------------------------------------------------------- the placement */

typedef struct CpSamples {
    size_t n;
    long long *xs, *ys, *labels;
    double *P, *N;
} CpSamples;

/* closeup_splice.box_samples: the box's px every `st` px (SAMPLE_PX to place, DUP_STEP to find its own papyrus),
 * valid or on a required piece, on the strip's own fragments, found on the sheet with a finite frame */
static int cp_box_samples(Cp *cp, const CpJob *job, CpSheet *sh, CpSamples *S, long long st)
{
    long long x0 = job->rect[0], y0 = job->rect[1], x1 = job->rect[2], y1 = job->rect[3];
    size_t nx = 0, ny = 0;
    for (long long x = x0 + st / 2; x < x1; x += st) nx++;
    for (long long y = y0 + st / 2; y < y1; y += st) ny++;
    size_t n = nx * ny;
    memset(S, 0, sizeof *S);
    if (!n) return CP_OK;
    long long *xs = ARENA_ALLOC(cp->arena, n * sizeof *xs), *ys = ARENA_ALLOC(cp->arena, n * sizeof *ys);
    long long *u = ARENA_ALLOC(cp->arena, n * sizeof *u), *v = ARENA_ALLOC(cp->arena, n * sizeof *v);
    long long *pc = ARENA_ALLOC(cp->arena, n * sizeof *pc);
    uint8_t *valid = ARENA_ALLOC(cp->arena, n);
    size_t k = 0;
    for (long long y = y0 + st / 2; y < y1; y += st)
        for (long long x = x0 + st / 2; x < x1; x += st) { xs[k] = x; ys[k] = y; k++; }
    if (cp_png_lookup(cp, job->region_valid, n, ys, xs, valid)) return CP_ERROR;
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        long long uu, vv, p;
        cp_crop_to_sheet(&job->reg, xs[i], ys[i], &uu, &vv, &p);
        if (!(valid[i] || cp_dropped(job, p)) || uu < 0) continue;
        xs[m] = xs[i]; ys[m] = ys[i]; u[m] = uu; v[m] = vv; pc[m] = p;
        m++;
    }
    if (cp_sheet_load(cp, job->layers_report, sh)) return CP_ERROR;
    for (size_t i = 0; i < m; i++) u[i] = cp_node_col(sh, u[i]);
    double *P = ARENA_ALLOC(cp->arena, (m ? m : 1) * 3 * sizeof *P), *N = ARENA_ALLOC(cp->arena, (m ? m : 1) * 3 * sizeof *N);
    double t0 = ves_clock_sec();
    if (cp_sheet_cells(cp, sh, m, v, u, P, N)) return CP_ERROR;
    fprintf(stderr, "[closeup place] box samples: %zu of %zu on the strip's pieces, their sheet cells read in %.1f s\n",
            m, n, ves_clock_sec() - t0);
    S->xs = xs; S->ys = ys; S->labels = pc; S->P = P; S->N = N;
    for (size_t i = 0; i < m; i++) {
        if (!cp_finite3(P + 3 * i) || !cp_finite3(N + 3 * i)) continue;
        xs[S->n] = xs[i]; ys[S->n] = ys[i]; pc[S->n] = pc[i];
        memmove(P + 3 * S->n, P + 3 * i, 3 * sizeof *P);
        memmove(N + 3 * S->n, N + 3 * i, 3 * sizeof *N);
        S->n++;
    }
    return CP_OK;
}

static int cp_cmp_ll(const void *x, const void *y)
{
    long long a = *(const long long *)x, b = *(const long long *)y;
    return (a > b) - (a < b);
}

/* closeup_splice.carried: per piece (ascending; -1 = off the pieces) its samples and the share of them in `reach` */
static Pv *cp_carried(Cp *cp, const long long *labels, const uint8_t *reach, size_t n)
{
    Pv *d = pv_dict(cp->arena);
    if (!n) return d;
    long long *u = malloc(n * sizeof *u);
    if (!u) return d;
    memcpy(u, labels, n * sizeof *u);
    qsort(u, n, sizeof *u, cp_cmp_ll);
    for (size_t a = 0; a < n;) {
        size_t b = a;
        while (b < n && u[b] == u[a]) b++;
        long long p = u[a];
        if (p >= 0) {
            size_t cnt = 0, in = 0;
            for (size_t i = 0; i < n; i++) if (labels[i] == p) { cnt++; in += reach[i] != 0; }
            Pv *q = pv_dict(cp->arena);
            pv_set(cp->arena, q, "samples", pv_int(cp->arena, (long long)cnt));
            pv_set(cp->arena, q, "carried", pv_float(cp->arena, py_round((double)in / (double)cnt, 4)));
            char key[32];
            snprintf(key, sizeof key, "%lld", p);
            pv_set(cp->arena, d, key, q);
        }
        a = b;
    }
    free(u);
    return d;
}

/* closeup_splice.strip_relation: the least-squares linear map strip (x, y) -> close-up (col, row) over the matches:
 * its determinant (turn > 0, mirror < 0) and the turn of its nearest orthogonal map, in degrees */
static Pv *cp_strip_relation(Cp *cp, const double *x, const double *y, const double *cc, const double *rr, size_t n)
{
    double mx = 0, my = 0, mc = 0, mr = 0;
    for (size_t i = 0; i < n; i++) { mx += x[i]; my += y[i]; mc += cc[i]; mr += rr[i]; }
    mx /= (double)n; my /= (double)n; mc /= (double)n; mr /= (double)n;
    double sxx = 0, sxy = 0, syy = 0, sxc = 0, syc = 0, sxr = 0, syr = 0;
    for (size_t i = 0; i < n; i++) {
        double a = x[i] - mx, b = y[i] - my, c = cc[i] - mc, r = rr[i] - mr;
        sxx += a * a; sxy += a * b; syy += b * b;
        sxc += a * c; syc += b * c; sxr += a * r; syr += b * r;
    }
    double dn = sxx * syy - sxy * sxy;
    double M00 = (sxc * syy - syc * sxy) / dn, M01 = (syc * sxx - sxc * sxy) / dn;
    double M10 = (sxr * syy - syr * sxy) / dn, M11 = (syr * sxx - sxr * sxy) / dn;
    double det = M00 * M11 - M01 * M10;
    double ang = det >= 0 ? atan2(M10 - M01, M00 + M11) : atan2(M10 + M01, M00 - M11);
    Pv *d = pv_dict(cp->arena);
    pv_set(cp->arena, d, "det", pv_float(cp->arena, py_round(det, 4)));
    pv_set(cp->arena, d, "turn_deg", pv_float(cp->arena, py_round(ang * (180.0 / 3.141592653589793), 2)));
    return d;
}

/* closeup_splice.match_offset (labels given): the box samples against the close-up cells; NULL = None */
static Pv *cp_match_offset(Cp *cp, const CpSamples *S, const CpCells *C, const CpHash *hash, Pv *support)
{
    Arena_T a = cp->arena;
    if (!S->n || !C->n) return NULL;
    size_t n = S->n, nh = 0;
    size_t *hit = malloc(n * sizeof *hit);
    double *d = malloc(n * sizeof *d);
    uint8_t *reach = calloc(n ? n : 1, 1);
    double *w1 = malloc(n * sizeof *w1), *w2 = malloc(n * sizeof *w2), *w3 = malloc(n * sizeof *w3), *w4 = malloc(n * sizeof *w4);
    Pv *res = pv_dict(a);
    if (!hit || !d || !reach || !w1 || !w2 || !w3 || !w4) { cp_fail(cp, "out of memory"); res = NULL; goto done; }
    for (size_t i = 0; i < n; i++) {
        size_t j[1];
        double dd[1];
        hit[i] = cp_hash_knearest(hash, S->P + 3 * i, CLOSEUP_PLACE_MATCH_VOX * CLOSEUP_PLACE_MATCH_VOX, 1, j, dd) ? j[0] : CP_NOIDX;
        d[i] = hit[i] != CP_NOIDX ? sqrt(dd[0]) : INFINITY;
        nh += hit[i] != CP_NOIDX;
    }
    pv_set(a, res, "samples", pv_int(a, (long long)n));
    pv_set(a, res, "matched", pv_int(a, (long long)nh));
    if (!nh) {
        pv_set(a, res, "share", pv_float(a, 0.0));
        pv_set(a, res, "pieces", cp_carried(cp, S->labels, reach, n));
        goto done;
    }
    size_t k = 0;
    for (size_t i = 0; i < n; i++) if (hit[i] != CP_NOIDX) {
        w1[k] = (double)((long long)C->cc[hit[i]] - S->xs[i]);
        w2[k] = (double)((long long)C->rr[hit[i]] - S->ys[i]);
        k++;
    }
    long long dx = py_round_int(np_median(w1, nh)), dy = py_round_int(np_median(w2, nh));
    pv_set(a, res, "share", pv_float(a, py_round((double)nh / (double)n, 4)));
    pv_set(a, res, "dx", pv_int(a, dx));
    pv_set(a, res, "dy", pv_int(a, dy));
    k = 0;
    for (size_t i = 0; i < n; i++) if (hit[i] != CP_NOIDX) {
        long long ox = (long long)C->cc[hit[i]] - S->xs[i], oy = (long long)C->rr[hit[i]] - S->ys[i];
        w1[k] = (double)llabs(ox - dx);
        w2[k] = (double)llabs(oy - dy);
        const double *nm = S->N + 3 * i, *nc = C->N + 3 * hit[i];
        w3[k] = cp_dot(nm, nc);                        /* np.sum(n * nc, 1): sequential */
        w4[k] = d[i];
        k++;
    }
    Pv *spread = pv_list(a);
    pv_append(a, spread, pv_float(a, py_round(np_median(w1, nh), 1)));
    pv_append(a, spread, pv_float(a, py_round(np_median(w2, nh), 1)));
    pv_set(a, res, "spread_px", spread);
    pv_set(a, res, "side", pv_float(a, py_round(np_median(w3, nh), 3)));
    pv_set(a, res, "dist_vox_p50", pv_float(a, py_round(np_median(w4, nh), 2)));
    long long xmin = LLONG_MAX, xmax = LLONG_MIN, ymin = LLONG_MAX, ymax = LLONG_MIN;
    k = 0;
    for (size_t i = 0; i < n; i++) if (hit[i] != CP_NOIDX) {
        if (S->xs[i] < xmin) xmin = S->xs[i];
        if (S->xs[i] > xmax) xmax = S->xs[i];
        if (S->ys[i] < ymin) ymin = S->ys[i];
        if (S->ys[i] > ymax) ymax = S->ys[i];
        w1[k] = (double)S->xs[i];
        w2[k] = (double)S->ys[i];
        w3[k] = (double)C->cc[hit[i]];
        w4[k] = (double)C->rr[hit[i]];
        k++;
    }
    if (nh >= 3 && xmax > xmin && ymax > ymin) {
        Pv *o = pv_list(a);
        pv_append(a, o, pv_float(a, py_round(np_corrcoef(w1, w3, nh), 3)));
        pv_append(a, o, pv_float(a, py_round(np_corrcoef(w2, w4, nh), 3)));
        pv_set(a, res, "orient", o);
        pv_set(a, res, "relation", cp_strip_relation(cp, w1, w2, w3, w4, nh));
    }
    for (size_t i = 0; i < n; i++) if (hit[i] != CP_NOIDX) {
        long long ex = (long long)C->cc[hit[i]] - S->xs[i] - dx, ey = (long long)C->rr[hit[i]] - S->ys[i] - dy;
        reach[i] = ex * ex + ey * ey <= (long long)CLOSEUP_PLACE_CARRY_PX * CLOSEUP_PLACE_CARRY_PX;
    }
    pv_set(a, res, "pieces", cp_carried(cp, S->labels, reach, n));
    for (size_t i = 0; i < n; i++) if (hit[i] != CP_NOIDX) {
        long long row[3] = {S->labels[i], (long long)C->cc[hit[i]], (long long)C->rr[hit[i]]};
        pv_append(a, support, pv_ints(a, row, 3));
    }
done:
    free(hit); free(d); free(reach); free(w1); free(w2); free(w3); free(w4);
    return res;
}

/* closeup_splice.uncarried: the leaving pieces the close-up does not carry {piece: carried}, and the staying
 * pieces' box samples it leaves out {piece: samples} (dicts Python keys with ints) */
static void cp_uncarried(Cp *cp, const CpJob *job, const Pv *fit, Pv **lost, Pv **hidden)
{
    Arena_T a = cp->arena;
    *lost = pv_dict(a);
    *hidden = pv_dict(a);
    (*lost)->intkeys = (*hidden)->intkeys = 1;
    const Pv *pieces = pv_get(fit, "pieces");
    for (size_t i = 0; pieces && i < pieces->n; i++) {
        long long p = atoll(pieces->keys[i]);
        const Pv *q = pieces->items[i];
        double carried = pv_num(pv_get(q, "carried"));
        if (!(carried < CLOSEUP_PLACE_CARRY_MIN)) continue;
        char key[32];
        snprintf(key, sizeof key, "%lld", p);
        if (cp_dropped(job, p)) {
            pv_set(a, *lost, key, pv_get(q, "carried"));
        } else {
            double samples = pv_num(pv_get(q, "samples"));
            pv_set(a, *hidden, key, pv_int(a, py_round_int(samples * (1.0 - carried))));
        }
    }
}

/* the canvas cells' mask on the node grid (last row and column empty): physical_matches' valid */
static uint8_t *cp_cell_mask(Arena_T a, const CpCanvas *cv)
{
    uint8_t *m = ARENA_CALLOC(a, (size_t)cv->H * (size_t)cv->W, 1);
    for (long long r = 0; r + 1 < cv->H; r++)
        for (long long c = 0; c + 1 < cv->W; c++) m[(size_t)r * (size_t)cv->W + (size_t)c] = (uint8_t)cp_cell_ok(cv, r, c);
    return m;
}

/* closeup_splice.place_window: the offset fit, the physical coverage when it leaves a required piece out, the gate */
static int cp_place_window(Cp *cp, const CpJob *job, const CpCanvas *cv, const CpSamples *S, Pv **fit_out,
                           long long win[4], Pv *support)
{
    Arena_T a = cp->arena, sc = Arena_new();     /* sc: the cells, their search grid and the index, this call only */
    CpCells C;
    CpHash hash;
    double t0 = ves_clock_sec();
    cp_closeup_cells(sc, cv, &C);
    if (cp_hash_build(cp, sc, &hash, C.P, C.n, CLOSEUP_PLACE_MATCH_VOX)) { Arena_dispose(&sc); return CP_ERROR; }
    Pv *fit = cp_match_offset(cp, S, &C, &hash, support);
    if (cp->error[0]) { Arena_dispose(&sc); return CP_ERROR; }
    fprintf(stderr, "[closeup place] offset fit: %zu close-up cells, %s of %zu samples matched, %.1f s\n", C.n,
            fit ? pv_text(a, pv_get(fit, "matched"), 1) : "none", S->n, ves_clock_sec() - t0);
    if (fit && pv_get(fit, "dx")) {
        Pv *lost, *hidden;
        cp_uncarried(cp, job, fit, &lost, &hidden);
        const Pv *o = pv_get(fit, "orient");
        int against = 0;
        for (size_t i = 0; o && i < o->n; i++) against |= pv_num(o->items[i]) < -0.5;
        if (lost->n && !against) {
            CpIndex ix;
            uint8_t *valid = cp_cell_mask(sc, cv);
            if (cp_index_build(cp, sc, &ix, cv, valid)) { Arena_dispose(&sc); return CP_ERROR; }
            long long *tr = malloc(S->n * sizeof *tr), *tc = malloc(S->n * sizeof *tc);
            double *sh = malloc(S->n * sizeof *sh), *sg = malloc(S->n * sizeof *sg);
            uint8_t *hit = calloc(S->n ? S->n : 1, 1);
            if (!tr || !tc || !sh || !sg || !hit) {
                free(tr); free(tc); free(sh); free(sg); free(hit);
                Arena_dispose(&sc);
                return cp_fail(cp, "out of memory");
            }
            cp_index_match(&ix, S->n, S->P, S->N, tr, tc, sh, sg);
            size_t nh = 0;
            for (size_t i = 0; i < S->n; i++) { hit[i] = tr[i] >= 0; nh += hit[i]; }
            pv_set(a, fit, "offset_pieces", pv_get(fit, "pieces"));
            pv_set(a, fit, "pieces", cp_carried(cp, S->labels, hit, S->n));
            pv_set(a, fit, "coverage", pv_str(a, "physical"));
            pv_set(a, fit, "matched", pv_int(a, (long long)nh));
            pv_set(a, fit, "share", pv_float(a, py_round((double)nh / (double)S->n, 4)));
            if (nh) {
                size_t k = 0;
                for (size_t i = 0; i < S->n; i++) if (hit[i]) sg[k++] = sg[i];
                pv_set(a, fit, "side", pv_float(a, py_round(np_median(sg, nh), 3)));
            }
            support->n = 0;
            for (size_t i = 0; i < S->n; i++) if (hit[i]) {
                long long row[3] = {S->labels[i], tc[i], tr[i]};
                pv_append(a, support, pv_ints(a, row, 3));
            }
            fprintf(stderr, "[closeup place] physical coverage: %zu index cells, %zu of %zu samples matched, %.1f s\n",
                    ix.n, nh, S->n, ves_clock_sec() - t0);
            free(tr); free(tc); free(sh); free(sg); free(hit);
        }
    }
    Arena_dispose(&sc);
    if (!fit || pv_num(pv_get(fit, "share")) < CLOSEUP_PLACE_MIN_MATCHED) {
        CpBuf b = {0};
        cb_puts(&b, "the close-up holds too little of the box's papyrus to place it: ");
        pv_emit(&b, fit, 0);
        cp->refusal = cp_strdup(a, b.p && !b.bad ? b.p : "the close-up holds too little of the box's papyrus to place it");
        free(b.p);
        return CP_REFUSED;
    }
    long long dx = pv_get(fit, "dx")->i, dy = pv_get(fit, "dy")->i;
    win[0] = job->rect[0] + dx;
    win[1] = job->rect[1] + dy;
    win[2] = job->rect[2] + dx;
    win[3] = job->rect[3] + dy;
    *fit_out = fit;
    return CP_OK;
}

/* closeup_splice.place_whole_canvas: a whole line, repacked and turned per piece, covered in physical space */
static int cp_place_whole(Cp *cp, const CpJob *job, const CpCanvas *cv, CpSheet *sh, Pv **fit_out, long long win[4])
{
    Arena_T a = cp->arena;
    long long x0 = job->rect[0], y0 = job->rect[1], x1 = job->rect[2], y1 = job->rect[3], st = CLOSEUP_PLACE_SAMPLE_PX;
    size_t n = 0;
    for (long long y = y0 + st / 2; y < y1; y += st)
        for (long long x = x0 + st / 2; x < x1; x += st) n++;
    long long *rr = ARENA_ALLOC(a, (n ? n : 1) * sizeof *rr), *cc = ARENA_ALLOC(a, (n ? n : 1) * sizeof *cc);
    uint8_t *use = ARENA_ALLOC(a, n ? n : 1);
    size_t k = 0;
    for (long long y = y0 + st / 2; y < y1; y += st)
        for (long long x = x0 + st / 2; x < x1; x += st) { rr[k] = y; cc[k] = x; k++; }
    double t0 = ves_clock_sec();
    int rc = job->source_valid_tif ? cp_frozen_lookup(cp, job, n, rr, cc, use)
                                   : cp_png_lookup(cp, job->source_valid_png ? job->source_valid_png : job->region_valid, n, rr, cc, use);
    if (rc) return CP_ERROR;
    fprintf(stderr, "[closeup place] whole line: %zu samples' mask read, %.1f s\n", n, ves_clock_sec() - t0);
    size_t m = 0;
    for (size_t i = 0; i < n; i++) if (use[i]) { rr[m] = rr[i]; cc[m] = cc[i]; m++; }
    long long *labels = ARENA_ALLOC(a, (m ? m : 1) * sizeof *labels), *u = ARENA_ALLOC(a, (m ? m : 1) * sizeof *u),
              *v = ARENA_ALLOC(a, (m ? m : 1) * sizeof *v);
    for (size_t i = 0; i < m; i++) {
        long long uu, vv;
        cp_crop_to_sheet(&job->reg, cc[i], rr[i], &uu, &vv, &labels[i]);
    }
    double *P = ARENA_ALLOC(a, (m ? m : 1) * 3 * sizeof *P), *N = ARENA_ALLOC(a, (m ? m : 1) * 3 * sizeof *N);
    if (job->reg.segment) {
        if (cp_segment_cells(cp, job->reg.segment, m, rr, cc, P, N)) return CP_ERROR;
    } else {
        for (size_t i = 0; i < m; i++) cp_region_to_sheet(&job->reg, cc[i], rr[i], &u[i], &v[i]);
        if (cp_sheet_load(cp, job->layers_report, sh)) return CP_ERROR;
        for (size_t i = 0; i < m; i++) u[i] = cp_node_col(sh, u[i]);
        if (cp_sheet_cells(cp, sh, m, v, u, P, N)) return CP_ERROR;
    }
    fprintf(stderr, "[closeup place] whole line: %zu valid samples' sheet cells read, %.1f s\n", m, ves_clock_sec() - t0);
    size_t g = 0;
    for (size_t i = 0; i < m; i++) {
        if (!cp_finite3(P + 3 * i) || !cp_finite3(N + 3 * i) || labels[i] < 0) continue;
        labels[g] = labels[i];
        memmove(P + 3 * g, P + 3 * i, 3 * sizeof *P);
        memmove(N + 3 * g, N + 3 * i, 3 * sizeof *N);
        g++;
    }
    CpIndex ix;
    Arena_T sc = Arena_new();
    if (cp_index_build(cp, sc, &ix, cv, cv->ok)) { Arena_dispose(&sc); return CP_ERROR; }
    fprintf(stderr, "[closeup place] whole line: physical index of %zu cells built, %.1f s\n", ix.n, ves_clock_sec() - t0);
    long long *tr = ARENA_ALLOC(a, (g ? g : 1) * sizeof *tr), *tc = ARENA_ALLOC(a, (g ? g : 1) * sizeof *tc);
    double *shf = ARENA_ALLOC(a, (g ? g : 1) * sizeof *shf), *sg = ARENA_ALLOC(a, (g ? g : 1) * sizeof *sg);
    uint8_t *hit = ARENA_CALLOC(a, g ? g : 1, 1);
    cp_index_match(&ix, g, P, N, tr, tc, shf, sg);
    Arena_dispose(&sc);
    fprintf(stderr, "[closeup place] whole line: %zu samples matched physically, %.1f s\n", g, ves_clock_sec() - t0);
    size_t nh = 0;
    for (size_t i = 0; i < g; i++) { hit[i] = tr[i] >= 0; nh += hit[i]; }
    if (!g || !nh) return cp_fail(cp, "The complete canvas has no physically matching selected papyrus.");
    size_t q = 0;
    double *signs = ARENA_ALLOC(a, nh * sizeof *signs);
    for (size_t i = 0; i < g; i++) if (hit[i]) signs[q++] = sg[i];
    Pv *fit = pv_dict(a);
    pv_set(a, fit, "samples", pv_int(a, (long long)g));
    pv_set(a, fit, "matched", pv_int(a, (long long)nh));
    pv_set(a, fit, "share", pv_float(a, (double)nh / (double)g));
    pv_set(a, fit, "pieces", cp_carried(cp, labels, hit, g));
    pv_set(a, fit, "side", pv_float(a, np_median(signs, nh)));
    pv_set(a, fit, "rot180", pv_bool(a, 0));
    pv_set(a, fit, "whole_region", pv_bool(a, 1));
    pv_set(a, fit, "dx", pv_int(a, 0));
    pv_set(a, fit, "dy", pv_int(a, 0));
    win[0] = 0;
    win[1] = 0;
    win[2] = cv->W - 1;
    win[3] = cv->H - 1;
    *fit_out = fit;
    return CP_OK;
}

/* place_request's tail: every leaving piece listed, with nothing carried when the fit never saw it */
static void cp_drop_defaults(Cp *cp, const CpJob *job, Pv *fit)
{
    Pv *pieces = pv_get(fit, "pieces");
    if (!pieces) return;
    for (size_t i = 0; i < job->ndrop; i++) {
        char key[32];
        snprintf(key, sizeof key, "%lld", job->drop[i]);
        if (pv_get(pieces, key)) continue;
        Pv *q = pv_dict(cp->arena);
        pv_set(cp->arena, q, "samples", pv_int(cp->arena, 0));
        pv_set(cp->arena, q, "carried", pv_int(cp->arena, 0));
        pv_set(cp->arena, pieces, key, q);
    }
}

/* closeup_splice.against_strip */
static char *cp_against_strip(Cp *cp, const Pv *o, const Pv *relation)
{
    CpBuf b = {0};
    if (relation && pv_num(pv_get(relation, "det")) > 0) {
        double t = py_round(pv_num(pv_get(relation, "turn_deg")), 0);
        cb_printf(&b, "the close-up is turned %+.0f degrees against the strip (orientation ", t);
        pv_emit(&b, o, 0);
        cb_puts(&b, ": a rotation, not a mirror) -- nothing staged; realign the close-up to turn it onto the strip");
    } else {
        cb_puts(&b, "the close-up is mirrored against the strip (orientation ");
        pv_emit(&b, o, 0);
        cb_puts(&b, ": one axis reversed, seen from the other side) -- nothing staged");
    }
    char *s = cp_strdup(cp->arena, b.p && !b.bad ? b.p : "the close-up runs against the strip -- nothing staged");
    free(b.p);
    return s;
}

/* closeup_splice.canvas_turn: the turn the stage pastes, or a refusal (*why) */
static const char *cp_turn_of(Cp *cp, const Pv *o, const Pv *relation, char **why)
{
    *why = NULL;
    if (!o || o->kind != PV_LIST || o->n < 2) return NULL;
    int lr = pv_num(o->items[0]) < -0.5, ud = pv_num(o->items[1]) < -0.5;
    if (lr && ud) return "rot180";
    if (lr == ud) return NULL;
    if (relation && pv_num(pv_get(relation, "det")) > 0) {
        *why = cp_against_strip(cp, o, relation);
        return NULL;
    }
    return lr ? "flip_lr" : "flip_ud";
}

static int cp_keep_prev(Cp *cp, const char *path, double retry_s);   /* closeup_place_append.inc */

static int cp_replace(const char *src, const char *dst); /* closeup_place_append.inc */

static int cp_write_text(Cp *cp, const char *path, const char *text)
{
    if (cp_keep_prev(cp, path, 5)) return CP_ERROR;
    char tmp[2100];
    snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, ves_getpid());
    FILE *fp = fopen(tmp, "w");                  /* text mode, as Python's Path.write_text: CRLF on Windows */
    if (!fp) return cp_fail(cp, "cannot write %s", tmp);
    int ok = fputs(text, fp) >= 0;
    if (ok) ok = ves_flush_fp(fp) == 0;                   /* 2026-11-06 power cut: on the disk before the rename */
    if (fclose(fp)) ok = 0;
    if (ok) ok = cp_replace(tmp, path) == 0;
    if (!ok) { remove(tmp); return cp_fail(cp, "cannot write %s", path); }
    return CP_OK;
}

/* closeup_splice.finish_window: the window grown to the close-up's papyrus in its columns and to all of its
 * material, planned among the strip's stationary fragments (the closeup_window planner, in process) */
static int cp_finish_window(Cp *cp, const CpJob *job, const CpCanvas *cv, long long win[4], Pv *fit, Pv *support,
                            long long page[4])
{
    Arena_T a = cp->arena;
    long long x0 = job->rect[0], y0 = job->rect[1], y1 = job->rect[3], px = job->page_box[0], py = job->page_box[1];
    long long up = 0, down = 0;
    if (job->whole) {
        down = win[3] - (y1 - y0) > 0 ? win[3] - (y1 - y0) : 0;
    } else {
        long long a0 = win[0] > 0 ? win[0] : 0, a1 = win[2] < cv->W - 1 ? win[2] : cv->W - 1, first = -1, last = -1;
        for (long long r = 0; a1 > a0 && r + 1 < cv->H; r++)
            for (long long c = a0; c < a1; c++) if (cp_cell_ok(cv, r, c)) { if (first < 0) first = r; last = r; break; }
        if (first >= 0) {
            long long top = win[1] - y0 > first ? win[1] - y0 : first;
            top = win[1] < top ? win[1] : top;
            long long bot = win[3] > last + 1 ? win[3] : last + 1;
            up = win[1] - top;
            down = bot - win[3];
            win[1] = top;
            win[3] = bot;
        }
    }
    pv_set(a, fit, "grown_up", pv_int(a, up));
    pv_set(a, fit, "grown_down", pv_int(a, down));
    page[0] = px + x0;
    page[1] = py + y0 - up;
    page[2] = px + x0 + win[2] - win[0];
    page[3] = py + y0 - up + win[3] - win[1];
    if (job->whole) return CP_OK;
    long long r0 = -1, r1 = -1, c0 = LLONG_MAX, c1 = -1;
    for (long long r = 0; r + 1 < cv->H; r++)
        for (long long c = 0; c + 1 < cv->W; c++) if (cp_cell_ok(cv, r, c)) {
            if (r0 < 0) r0 = r;
            r1 = r;
            if (c < c0) c0 = c;
            if (c > c1) c1 = c;
        }
    if (r0 < 0) return cp_fail(cp, "Close-up has no renderable cells");
    long long mb[4] = {c0, r0, c1 + 1, r1 + 1};
    pv_set(a, fit, "complete_material_canvas", pv_bool(a, 1));
    if (job->operation && !strcmp(job->operation, "assembly")) pv_set(a, fit, "complete_imported_canvas", pv_bool(a, 1));
    /* the live line's stationary fragments, accepted close-ups included */
    const CpRegion *cur = &job->reg;
    CpRegion live;
    long long cx = job->page_box[0], cy = job->page_box[1];
    const JsonValue *lj = NULL;
    if (job->live_region) {
        FILE *probe = fopen(job->live_region, "rb");
        if (probe) {
            fclose(probe);
            const char *err = NULL;
            lj = Json_parse_file(a, job->live_region, &err);
            if (!lj) return cp_fail(cp, "cannot read the live region %s", job->live_region);
        }
    }
    if (lj) {
        memset(&live, 0, sizeof live);
        const JsonValue *frs = Json_object_get(lj, "fragments");
        live.nf = Json_array_len(frs);
        live.f = ARENA_CALLOC(a, live.nf ? live.nf : 1, sizeof *live.f);
        for (size_t k = 0; k < live.nf; k++) {
            const JsonValue *f = Json_array_get(frs, k), *cl = Json_object_get(f, "closeup"), *pc = Json_object_get(f, "piece");
            if (cp_lls(Json_object_get(f, "crop"), live.f[k].crop, 4)) return cp_fail(cp, "a live fragment has no crop");
            live.f[k].closeup = cp_truthy(cl);
            live.f[k].closeup_id = cl && Json_type(cl) == JSON_STRING ? Json_as_string(cl) : NULL;
            live.f[k].piece = LLONG_MIN;
            if (pc && Json_type(pc) == JSON_NUMBER) cp_ll(pc, &live.f[k].piece);
        }
        long long pb[4];
        const JsonValue *pbj = Json_object_get(lj, "page_box");
        if (pbj && !cp_lls(pbj, pb, 4)) { cx = pb[0]; cy = pb[1]; }
        else if (pbj && Json_array_len(pbj) >= 2 && !cp_ll(Json_array_get(pbj, 0), &pb[0]) && !cp_ll(Json_array_get(pbj, 1), &pb[1])) {
            cx = pb[0]; cy = pb[1];
        }
        cur = &live;
    }
    /* finish_window's planner input, as Python wrote it (write_json: indent 1) */
    Pv *inp = pv_dict(a), *obs = pv_list(a);
    long long origin[2] = {px, py}, canvas[2] = {cv->W - 1, cv->H - 1};
    pv_set(a, inp, "window", pv_ints(a, win, 4));
    pv_set(a, inp, "page_rect", pv_ints(a, page, 4));
    pv_set(a, inp, "page_origin", pv_ints(a, origin, 2));
    pv_set(a, inp, "canvas", pv_ints(a, canvas, 2));
    pv_set(a, inp, "pad", pv_int(a, CLOSEUP_PLACE_SAMPLE_PX));
    pv_set(a, inp, "required", pv_ints(a, job->drop, job->ndrop));
    pv_set(a, inp, "matches", support);
    for (size_t k = 0; k < cur->nf; k++) {
        const CpFrag *f = &cur->f[k];
        int replaced = 0;
        for (size_t i = 0; f->closeup_id && i < job->nreplaced; i++) replaced |= !strcmp(f->closeup_id, job->replaced[i]);
        if (replaced) continue;
        if (!f->closeup && f->piece != LLONG_MIN && cp_dropped(job, f->piece)) continue;
        long long o4[4] = {cx + f->crop[0], cy + f->crop[1], cx + f->crop[2], cy + f->crop[3]};
        pv_append(a, obs, pv_ints(a, o4, 4));
    }
    pv_set(a, inp, "obstacles", obs);
    pv_set(a, inp, "material_bounds", pv_ints(a, mb, 4));
    const char *in_text = pv_file_text(a, inp);
    char logp[2100], planp[2100];
    const char *dot = strrchr(job->plan_path, '.');
    size_t stem = dot && !strchr(dot, '/') && !strchr(dot, '\\') ? (size_t)(dot - job->plan_path) : strlen(job->plan_path);
    snprintf(logp, sizeof logp, "%.*s.log", (int)stem, job->plan_path);
    snprintf(planp, sizeof planp, "%.*s.plan.json", (int)stem, job->plan_path);
    if (cp_write_text(cp, job->plan_path, in_text)) return CP_ERROR;
    const JsonValue *pj = Json_parse(a, in_text, NULL);
    CloseupWindowPlan plan;
    if (CloseupWindow_plan(a, pj, &plan)) {
        const char *msg = "closeup window: invalid plan input or a required piece has no supported samples";
        char line[256];
        snprintf(line, sizeof line, "%s\n", msg);
        cp_write_text(cp, logp, line);
        return cp_fail(cp, "Close-up window planning failed: %s (input %s)", msg, job->plan_path);
    }
    if (cp_write_text(cp, logp, "")) return CP_ERROR;
    if (plan.window[0] > mb[0] || plan.window[1] > mb[1] || plan.window[2] < mb[2] || plan.window[3] < mb[3])
        return cp_fail(cp, "Close-up window planner clipped renderable material; update the closeup_window engine");
    Pv *p = pv_dict(a);
    long long w4[4], p4[4], a4[4];
    for (int i = 0; i < 4; i++) { w4[i] = plan.window[i]; p4[i] = plan.page[i]; a4[i] = plan.added[i]; }
    pv_set(a, p, "schema", pv_str(a, "closeup-window-v1"));
    pv_set(a, p, "window", pv_ints(a, w4, 4));
    pv_set(a, p, "page_rect", pv_ints(a, p4, 4));
    pv_set(a, p, "added_px", pv_ints(a, a4, 4));
    pv_set(a, p, "expanded", pv_bool(a, plan.expanded));
    pv_set(a, p, "neighbor_shift_y", pv_int(a, plan.shift_y));
    pv_set(a, p, "required_samples", pv_int(a, (long long)plan.samples));
    Pv *rec = pv_dict(a);
    for (size_t i = 0; i < p->n; i++) pv_set(a, rec, p->keys[i], p->items[i]);
    pv_set(a, rec, "tool", pv_str(a, job->tool));
    if (cp_write_text(cp, planp, pv_file_text(a, rec))) return CP_ERROR;
    Pv *wp = pv_dict(a);
    for (size_t i = 0; i < p->n; i++) pv_set(a, wp, p->keys[i], p->items[i]);
    pv_set(a, wp, "input", pv_str(a, job->plan_rel));
    pv_set(a, wp, "tool", pv_str(a, job->tool));
    pv_set(a, fit, "window_plan", wp);
    memcpy(win, w4, sizeof w4);
    memcpy(page, p4, sizeof p4);
    return CP_OK;
}

static void cp_log(Cp *cp, const char *text) { pv_append(cp->arena, cp->log, pv_str(cp->arena, text)); }

/* cmd_stage from the close-up grid to the planned window */
static int cp_stage(Cp *cp, const CpJob *job, CpSheet *sh, CpCanvas *cv, Pv **fit_out, long long win[4], long long page[4],
                    const char **rot_out)
{
    Arena_T a = cp->arena;
    Pv *support = pv_list(a), *fit = NULL;
    CpSamples S;
    memset(&S, 0, sizeof S);
    int rc;
    if (job->whole) {
        rc = cp_place_whole(cp, job, cv, sh, &fit, win);
    } else {
        rc = cp_box_samples(cp, job, sh, &S, CLOSEUP_PLACE_SAMPLE_PX);
        if (!rc) rc = cp_place_window(cp, job, cv, &S, &fit, win, support);
    }
    if (rc) return rc;
    cp_drop_defaults(cp, job, fit);
    Pv *o = pv_get(fit, "orient");
    char *why = NULL;
    const char *rot = cp_turn_of(cp, o, pv_get(fit, "relation"), &why);
    if (why) { cp->refusal = why; return CP_REFUSED; }
    if (rot) {
        cp_canvas_turn(cv, rot);
        support->n = 0;
        Pv *fit2 = NULL;
        long long win2[4];
        rc = cp_place_window(cp, job, cv, &S, &fit2, win2, support);
        if (rc) return rc;
        cp_drop_defaults(cp, job, fit2);
        Pv *o2 = pv_get(fit2, "orient");
        if (strcmp(rot, "rot180")) {
            if (!(o2 && o2->n >= 2 && pv_num(o2->items[0]) > CLOSEUP_PLACE_FLIP_COS && pv_num(o2->items[1]) > CLOSEUP_PLACE_FLIP_COS)) {
                CpBuf b = {0};
                cb_puts(&b, "the close-up is mirrored against the strip (orientation ");
                pv_emit(&b, o, 0);
                cb_printf(&b, ") and reflecting it (%s) does not line it up with the strip (orientation ", rot);
                pv_emit(&b, o2, 0);
                cb_puts(&b, ") -- nothing staged");
                cp->refusal = cp_strdup(a, b.p && !b.bad ? b.p : "the close-up is mirrored against the strip -- nothing staged");
                free(b.p);
                return CP_REFUSED;
            }
            Pv *side = pv_get(fit2, "side");
            pv_set(a, fit2, "side", pv_float(a, -pv_num(side)));
        }
        CpBuf b = {0};
        cb_printf(&b, "%s: the close-up's grid runs against the strip's (orientation ", job->cid);
        pv_emit(&b, o, 0);
        if (!strcmp(rot, "rot180")) cb_puts(&b, "): turned 180 degrees -> ");
        else cb_printf(&b, "): reflected (%s) -> ", rot);
        pv_emit(&b, o2, 0);
        if (!b.bad && b.p) cp_log(cp, b.p);
        free(b.p);
        fit = fit2;
        memcpy(win, win2, sizeof win2);
    }
    pv_set(a, fit, "rot180", pv_bool(a, rot && !strcmp(rot, "rot180")));
    pv_set(a, fit, "flip", rot && strcmp(rot, "rot180") ? pv_str(a, rot) : pv_none(a));
    Pv *lost, *hidden;
    cp_uncarried(cp, job, fit, &lost, &hidden);
    if (lost->n) {
        if (job->coverage_failure) {
            Pv *cf = pv_dict(a);
            pv_set(a, cf, "kind", pv_str(a, "missing_source_material"));
            pv_set(a, cf, "minimum_retained", pv_float(a, CLOSEUP_PLACE_CARRY_MIN));
            pv_set(a, cf, "pieces", lost);
            pv_set(a, cf, "rect", pv_ints(a, job->rect, 4));
            pv_set(a, cf, "seed_box", pv_from_json(a, job->seed_box));
            pv_set(a, cf, "fit", fit);
            pv_set(a, cf, "seed_receipt", job->seed_receipt ? pv_str(a, job->seed_receipt) : pv_none(a));
            if (cp_write_text(cp, job->coverage_failure, pv_file_text(a, cf))) return CP_ERROR;
        }
        long long *keys = ARENA_ALLOC(a, lost->n * sizeof *keys);
        for (size_t i = 0; i < lost->n; i++) keys[i] = atoll(lost->keys[i]);
        qsort(keys, lost->n, sizeof *keys, cp_cmp_ll);
        CpBuf b = {0};
        cb_puts(&b, "the close-up does not carry piece(s) ");
        pv_emit(&b, pv_ints(a, keys, lost->n), 0);
        cb_puts(&b, " that the box takes off the strip (share of their box papyrus physically retained by the close-up: ");
        pv_emit(&b, lost, 0);
        char num[48];
        py_repr(CLOSEUP_PLACE_CARRY_MIN, num);
        cb_printf(&b, "; at least %s needed) -- nothing staged. The preview shows the surviving surface; replacing the box "
                      "would lose the missing material. Regenerate to use the current surface input; the original remains "
                      "available.", num);
        cp->refusal = cp_strdup(a, b.p && !b.bad ? b.p : "the close-up does not carry a leaving piece -- nothing staged");
        free(b.p);
        return CP_REFUSED;
    }
    if (hidden->n) {
        CpBuf b = {0};
        cb_printf(&b, "%s: the patch covers box papyrus of staying pieces that the close-up does not hold (samples of %d px): ",
                  job->cid, CLOSEUP_PLACE_SAMPLE_PX);
        pv_emit(&b, hidden, 0);
        if (!b.bad && b.p) cp_log(cp, b.p);
        free(b.p);
    }
    rc = cp_finish_window(cp, job, cv, win, fit, support, page);
    if (rc) return rc;
    *fit_out = fit;
    *rot_out = rot;
    return CP_OK;
}

int CloseupPlace_run(const char *job_path)
{
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    cp.log = pv_list(cp.arena);
    CpJob job;
    CpSheet sheet;
    CpCanvas cv;
    memset(&sheet, 0, sizeof sheet);
    memset(&cv, 0, sizeof cv);
    Pv *fit = NULL;
    long long win[4] = {0, 0, 0, 0}, page[4] = {0, 0, 0, 0};
    const char *rot = NULL;
    double t0 = ves_clock_sec();
    int rc = cp_job(&cp, job_path, &job);
    if (!rc) rc = cp_canvas_load(&cp, job.grid, &cv);
    if (!rc) fprintf(stderr, "[closeup place] %s: the close-up's %d x %d node canvas read, %.1f s\n", job.cid, cv.H, cv.W,
                     ves_clock_sec() - t0);
    if (!rc) rc = cp_stage(&cp, &job, &sheet, &cv, &fit, win, page, &rot);
    fprintf(stderr, "[closeup place] %s after %.1f s\n", rc == CP_OK ? "placed" : rc == CP_REFUSED ? "refused" : "failed",
            ves_clock_sec() - t0);
    cp_sheet_close(&sheet);
    CpBuf out = {0};
    cb_puts(&out, "{\"schema\": \"closeup-place-v1\", ");
    if (rc == CP_OK) {
        cb_printf(&out, "\"status\": \"placed\", \"rot\": ");
        if (rot) cb_printf(&out, "\"%s\"", rot); else cb_puts(&out, "null");
        cb_printf(&out, ", \"window\": [%lld, %lld, %lld, %lld], \"page\": [%lld, %lld, %lld, %lld], \"canvas_hw\": [%d, %d], \"fit\": ",
                  win[0], win[1], win[2], win[3], page[0], page[1], page[2], page[3], cv.H, cv.W);
        pv_emit(&out, fit, 1);
    } else if (rc == CP_REFUSED) {
        cb_puts(&out, "\"status\": \"refused\", \"refusal\": ");
        pv_quote(&out, cp.refusal ? cp.refusal : "", 1);
    } else {
        cb_puts(&out, "\"status\": \"error\", \"error\": ");
        pv_quote(&out, cp.error[0] ? cp.error : "unknown failure", 1);
    }
    cb_puts(&out, ", \"log\": ");
    pv_emit(&out, cp.log, 1);
    cb_printf(&out, ", \"seconds\": %.3f}\n", ves_clock_sec() - t0);
    if (!out.bad && out.p) fputs(out.p, stdout);
    fflush(stdout);
    if (rc == CP_ERROR) fprintf(stderr, "closeup place: %s\n", cp.error[0] ? cp.error : "unknown failure");
    free(out.p);
    Arena_dispose(&cp.arena);
    return rc == CP_ERROR || out.bad ? 1 : 0;
}

#include "closeup_place_dup.inc"
#include "closeup_place_audit.inc"
#include "closeup_place_append.inc"
#include "closeup_place_blit.inc"
#include "closeup_place_basefit.inc"
#include "closeup_place_ftfit.inc"
#include "closeup_place_labels.inc"
#include "closeup_place_records.inc"
#include "closeup_place_artifacts.inc"
#include "closeup_place_layout.inc"
#include "closeup_place_orch.inc"
#include "closeup_place_accept.inc"
#include "closeup_place_chain.inc"
#include "closeup_place_test.inc"
