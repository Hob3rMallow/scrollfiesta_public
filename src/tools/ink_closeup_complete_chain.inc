/* Native close-up completion orchestration; included after ic_complete_pass. */

/* "1,234,567" (a pass's progress line, as closeup_fibers.py printed it) */
static void ic_thousands(char *buf, size_t cap, size_t value)
{
    char digits[32];
    size_t n = (size_t)snprintf(digits, sizeof digits, "%zu", value), i = 0, o = 0;
    for (i = 0; i < n && o + 2 < cap; i++) {
        if (i > 0 && (n - i) % 3 == 0) buf[o++] = ',';
        buf[o++] = digits[i];
    }
    buf[o] = 0;
}

/* Whether two stems name one file set (separators and, on Windows, case aside). */
static int ic_same_stem(const char *a, const char *b)
{
    for (; *a && *b; a++, b++) {
        int x = (unsigned char)*a, y = (unsigned char)*b;
        if (x == '\\') x = '/';
        if (y == '\\') y = '/';
#ifdef _WIN32
        if (x >= 'A' && x <= 'Z') x += 'a' - 'A';
        if (y >= 'A' && y <= 'Z') y += 'a' - 'A';
#endif
        if (x != y) return 0;
    }
    return *a == *b;
}

/* ---- the completion stage's own files (closeup_fibers.py wrote these before 2026-10-30): pass configs, summary */

#ifdef _WIN32
#define IC_SEP '\\'
#else
#define IC_SEP '/'
#endif

/* A JSON number the way Python's json writes one: the shortest text that reads back as the same double, with ".0" on
 * an integral value written as a float (as_float); null when not finite. */
static void ic_json_shortest(char *buf, size_t cap, double v, int as_float)
{
    int p = 0;
    if (!isfinite(v)) { snprintf(buf, cap, "null"); return; }
    for (p = 1; p <= 17; p++) {
        double back = 0.0;
        snprintf(buf, cap, "%.*g", p, v);
        back = strtod(buf, NULL);
        if (memcmp(&back, &v, sizeof v) == 0) break;
    }
    if (as_float && strpbrk(buf, ".eEn") == NULL && strlen(buf) + 3 <= cap) strcat(buf, ".0");
}

static void ic_json_put_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        const unsigned ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') { fputc('\\', f); fputc((int)ch, f); }
        else if (ch == '\n') fputs("\\n", f);
        else if (ch == '\r') fputs("\\r", f);
        else if (ch == '\t') fputs("\\t", f);
        else if (ch < 0x20) fprintf(f, "\\u%04x", ch);
        else fputc((int)ch, f);
    }
    fputc('"', f);
}

/* v as Python's json.dump(..., indent=1) lays it out, on a line at depth d. */
static void ic_json_put(FILE *f, const JsonValue *v, int d)
{
    char num[48];
    size_t k = 0, n = 0;
    switch (Json_type(v)) {
    case JSON_BOOL: fputs(Json_as_bool(v, 0) ? "true" : "false", f); break;
    case JSON_NUMBER: ic_json_shortest(num, sizeof num, Json_as_double(v, NAN), 0); fputs(num, f); break;
    case JSON_STRING: ic_json_put_str(f, Json_as_string(v)); break;
    case JSON_ARRAY:
        n = Json_array_len(v);
        if (n == 0) { fputs("[]", f); break; }
        fputs("[\n", f);
        for (k = 0; k < n; k++) {
            fprintf(f, "%*s", d + 1, "");
            ic_json_put(f, Json_array_get(v, k), d + 1);
            fputs(k + 1 < n ? ",\n" : "\n", f);
        }
        fprintf(f, "%*s]", d, "");
        break;
    case JSON_OBJECT:
        n = Json_object_len(v);
        if (n == 0) { fputs("{}", f); break; }
        fputs("{\n", f);
        for (k = 0; k < n; k++) {
            fprintf(f, "%*s", d + 1, "");
            ic_json_put_str(f, Json_object_key(v, k));
            fputs(": ", f);
            ic_json_put(f, Json_object_value_at(v, k), d + 1);
            fputs(k + 1 < n ? ",\n" : "\n", f);
        }
        fprintf(f, "%*s}", d, "");
        break;
    case JSON_NULL:
    default: fputs("null", f); break;
    }
}

/* The same double, bit for bit (a value written and read back must be this exactly). */
static int ic_same_bits(double a, double b)
{
    return memcmp(&a, &b, sizeof a) == 0;
}

/* Two parsed values the same: types, numbers bit for bit, strings, members in order. */
static int ic_json_same(const JsonValue *a, const JsonValue *b)
{
    size_t k = 0;
    if (Json_type(a) != Json_type(b)) return 0;
    switch (Json_type(a)) {
    case JSON_BOOL: return Json_as_bool(a, 0) == Json_as_bool(b, 0);
    case JSON_NUMBER: return ic_same_bits(Json_as_double(a, 0.0), Json_as_double(b, 0.0));
    case JSON_STRING: return strcmp(Json_as_string(a), Json_as_string(b)) == 0;
    case JSON_ARRAY:
        if (Json_array_len(a) != Json_array_len(b)) return 0;
        for (k = 0; k < Json_array_len(a); k++) if (!ic_json_same(Json_array_get(a, k), Json_array_get(b, k))) return 0;
        return 1;
    case JSON_OBJECT:
        if (Json_object_len(a) != Json_object_len(b)) return 0;
        for (k = 0; k < Json_object_len(a); k++)
            if (strcmp(Json_object_key(a, k), Json_object_key(b, k)) != 0 ||
                !ic_json_same(Json_object_value_at(a, k), Json_object_value_at(b, k))) return 0;
        return 1;
    default: return 1;
    }
}

/* tmp takes path's place in one step: a reader sees the old file or the new one, never half of one. */
static int ic_replace_file(const char *tmp, const char *path)
{
#ifdef _WIN32
    return MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? 0 : -1;
#else
    return rename(tmp, path) == 0 ? 0 : -1;
#endif
}

static FILE *ic_open_tmp(const char *path, char *tmp, size_t cap)
{
    if (snprintf(tmp, cap, "%s.tmp", path) >= (int)cap || ves_ensure_parent_dir(path) != 0) return NULL;
    return fopen(tmp, "wb");
}

static int ic_close_tmp(FILE *f, const char *tmp, const char *path)
{
    int ok = !ferror(f);
    if (fclose(f) != 0) ok = 0;
    if (!ok || ic_replace_file(tmp, path) != 0) {
        remove(tmp);
        fprintf(stderr, "ERROR: cannot write %s\n", path);
        return -1;
    }
    return 0;
}

/* The settings' "adopt" object (NULL: none) with "min_corr" CLOSEUP_ADOPT_RELAXED_MIN_CORR, "layer_vox"
 * CLOSEUP_ADOPT_RELAXED_LAYER_VOX and "split_conflicts" CLOSEUP_ADOPT_RELAXED_SPLIT -- a relaxed pass's admission --
 * written as ic_json_put writes an object at depth d. */
static void ic_json_put_adopt_relaxed(FILE *f, const JsonValue *adopt, int d)
{
    const size_t n = Json_type(adopt) == JSON_OBJECT ? Json_object_len(adopt) : 0;
    char num[48];
    size_t k = 0;
    fputs("{\n", f);
    for (k = 0; k < n; k++) {
        const char *key = Json_object_key(adopt, k);
        if (strcmp(key, "min_corr") == 0 || strcmp(key, "layer_vox") == 0 || strcmp(key, "split_conflicts") == 0) continue;
        fprintf(f, "%*s", d + 1, "");
        ic_json_put_str(f, key);
        fputs(": ", f);
        ic_json_put(f, Json_object_value_at(adopt, k), d + 1);
        fputs(",\n", f);
    }
    ic_json_shortest(num, sizeof num, CLOSEUP_ADOPT_RELAXED_LAYER_VOX, 1);
    fprintf(f, "%*s\"min_corr\": %d,\n%*s\"layer_vox\": %s,\n%*s\"split_conflicts\": %s\n%*s}", d + 1, "",
            CLOSEUP_ADOPT_RELAXED_MIN_CORR, d + 1, "", num, d + 1, "", CLOSEUP_ADOPT_RELAXED_SPLIT ? "true" : "false", d, "");
}

/* One pass's config as the per-pass stage wrote it: its id and folder, the request's pass settings, its source.
 * relaxed (the relaxed phase of a chain with "relax_after_converged"): the same settings, admission with
 * CLOSEUP_ADOPT_RELAXED_MIN_CORR contacts -- the config records what the pass ran. */
static int ic_chain_write_config(const char *path, const char *id, const char *out_dir, const JsonValue *settings,
                                 const char *source, int relaxed)
{
    char tmp[2900];
    FILE *f = ic_open_tmp(path, tmp, sizeof tmp);
    size_t k = 0;
    int had_adopt = 0;
    if (f == NULL) { fprintf(stderr, "ERROR: cannot write %s\n", path); return -1; }
    fputs("{\n \"id\": ", f); ic_json_put_str(f, id);
    fputs(",\n \"out_dir\": ", f); ic_json_put_str(f, out_dir);
    for (k = 0; k < Json_object_len(settings); k++) {
        const char *key = Json_object_key(settings, k);
        fputs(",\n ", f);
        ic_json_put_str(f, key);
        fputs(": ", f);
        if (relaxed && strcmp(key, "adopt") == 0) {
            ic_json_put_adopt_relaxed(f, Json_object_value_at(settings, k), 1);
            had_adopt = 1;
        } else {
            ic_json_put(f, Json_object_value_at(settings, k), 1);
        }
    }
    if (relaxed && !had_adopt) { fputs(",\n \"adopt\": ", f); ic_json_put_adopt_relaxed(f, NULL, 1); }
    fputs(",\n \"surface_source\": ", f); ic_json_put_str(f, source);
    fputs("\n}", f);
    return ic_close_tmp(f, tmp, path);
}

/* A surface's vertex count as its report records it ("vertices", else surface.verts); 0 without one. */
static double ic_report_vertices(const char *stem)
{
    char path[2800];
    const char *err = NULL;
    Arena_T a = NULL;
    const JsonValue *r = NULL;
    FILE *probe = NULL;
    double v = 0.0;
    if (snprintf(path, sizeof path, "%s_surface_report.json", stem) >= (int)sizeof path) return 0.0;
    probe = fopen(path, "rb");
    if (probe == NULL) return 0.0;
    fclose(probe);
    a = Arena_new();
    r = Json_parse_file(a, path, &err);
    if (r != NULL) {
        v = Json_member_double(r, "vertices", 0.0);
        if (!(v > 0.0)) v = Json_member_double(Json_object_get(r, "surface"), "verts", 0.0);
    }
    Arena_dispose(&a);
    return isfinite(v) && v > 0.0 ? v : 0.0;
}

/* What the summary records of one pass: vertices and gain when it ends; adopted charts and seconds from its report. */
typedef struct IcChainPass {
    double verts, gain;            /* gain NAN: no vertex count before it */
    double adopted, seconds;       /* NAN: not in the report */
    int facts;                     /* adopted / seconds read */
} IcChainPass;

/* Grow the ledger with the work, not a completion-pass ceiling. On allocation failure
 * the stage fails and remains retryable; it must not report a partial surface complete. */
static int ic_chain_reserve(IcChainPass **pass, char (**stems)[2048], size_t *capacity, size_t need)
{
    size_t n = *capacity ? *capacity : 16;
    IcChainPass *p = NULL;
    char (*s)[2048] = NULL;
    if (need <= *capacity) return 0;
    while (n < need) {
        if (n > SIZE_MAX / 2) return -1;
        n *= 2;
    }
    if (n > SIZE_MAX / sizeof **pass || n > SIZE_MAX / sizeof **stems) return -1;
    p = (IcChainPass *)realloc(*pass, n * sizeof *p);
    if (p == NULL) return -1;
    *pass = p;
    s = (char (*)[2048])realloc(*stems, n * sizeof *s);
    if (s == NULL) return -1;
    *stems = s;
    memset(p + *capacity, 0, (n - *capacity) * sizeof *p);
    memset(s + *capacity, 0, (n - *capacity) * sizeof *s);
    *capacity = n;
    return 0;
}

static int ic_chain_stem(char *dest, size_t cap, const char *base, const char *stem, size_t k)
{
    return snprintf(dest, cap, "%s%cgrow%zu%c%s_grow%zu", base, IC_SEP, k + 1, IC_SEP, stem, k + 1) >= (int)cap ? -1 : 0;
}

static int ic_chain_pass_facts(IcChainPass *p, const char *stem)
{
    char path[2800];
    const char *err = NULL;
    Arena_T a = NULL;
    const JsonValue *r = NULL, *ad = NULL;
    if (p->facts) return 0;
    if (snprintf(path, sizeof path, "%s_surface_report.json", stem) >= (int)sizeof path) return -1;
    a = Arena_new();
    r = Json_parse_file(a, path, &err);
    if (r == NULL) { fprintf(stderr, "ERROR: cannot read %s (%s)\n", path, err ? err : "?"); Arena_dispose(&a); return -1; }
    ad = Json_object_get(Json_object_get(r, "adopt"), "charts");
    p->adopted = Json_type(ad) == JSON_NUMBER ? Json_as_double(ad, NAN) : NAN;
    p->seconds = Json_type(Json_object_get(r, "seconds")) == JSON_NUMBER ? Json_member_double(r, "seconds", NAN) : NAN;
    p->facts = 1;
    Arena_dispose(&a);
    return 0;
}

/* The close-up summary closeup_fibers.py's finish() wrote: the final pass, every pass so far, why they ended.  relax
 * (a chain with "relax_after_converged"): each pass's "phase" and the first relaxed pass ("relaxed_from", null until
 * the strict passes converge). */
static int ic_chain_write_summary(const JsonValue *sj, const char *final_dir, const char *final_stem,
                                  const IcChainPass *p, size_t n, const char *stop, int relax, size_t relaxed_from)
{
    const char *path = Json_as_string(Json_object_get(sj, "path"));
    char tmp[2900], num[48];
    FILE *f = path != NULL ? ic_open_tmp(path, tmp, sizeof tmp) : NULL;
    size_t k = 0;
    if (f == NULL) { fprintf(stderr, "ERROR: cannot write the close-up summary %s\n", path ? path : "(none)"); return -1; }
    fputs("{\n \"area\": ", f); ic_json_put_str(f, Json_as_string(Json_object_get(sj, "area")));
    fputs(",\n \"operation\": ", f); ic_json_put_str(f, Json_as_string(Json_object_get(sj, "operation")));
    fputs(",\n \"final_dir\": ", f); ic_json_put_str(f, final_dir);
    fputs(",\n \"final_stem\": ", f); ic_json_put_str(f, final_stem);
    fputs(",\n \"seed_box\": ", f); ic_json_put(f, Json_object_get(sj, "seed_box"), 1);
    fputs(",\n \"passes\": ", f);
    if (n == 0) fputs("[]", f);
    else {
        fputs("[\n", f);
        for (k = 0; k < n; k++) {
            fprintf(f, "  {\n   \"k\": %zu,\n   \"verts\": %.0f,\n   \"gain\": ", k + 1, p[k].verts);
            ic_json_shortest(num, sizeof num, p[k].gain, 1); fputs(num, f);
            fputs(",\n   \"adopted\": ", f);
            if (isfinite(p[k].adopted)) fprintf(f, "%.0f", p[k].adopted); else fputs("null", f);
            fputs(",\n   \"seconds\": ", f);
            ic_json_shortest(num, sizeof num, p[k].seconds, 1); fputs(num, f);
            if (relax) fprintf(f, ",\n   \"phase\": \"%s\"", relaxed_from > 0 && k + 1 >= relaxed_from ? "relaxed" : "strict");
            fputs(k + 1 < n ? "\n  },\n" : "\n  }\n", f);
        }
        fputs(" ]", f);
    }
    if (relax) {
        if (relaxed_from > 0) fprintf(f, ",\n \"relaxed_from\": %zu", relaxed_from);
        else fputs(",\n \"relaxed_from\": null", f);
        fprintf(f, ",\n \"relaxed_min_corr\": %d", CLOSEUP_ADOPT_RELAXED_MIN_CORR);
    }
    fputs(",\n \"stop_reason\": ", f); ic_json_put_str(f, stop);
    fputs("\n}", f);
    return ic_close_tmp(f, tmp, path);
}

/* The stage job's shape; NULL when it is usable, else what is wrong with it. */
static const char *ic_chain_job_problem(const JsonValue *j)
{
    const JsonValue *settings = Json_object_get(j, "pass_config"), *sj = Json_object_get(j, "summary");
    const char *schema = Json_as_string(Json_object_get(j, "schema"));
    const double np = Json_member_double(j, "passes", NAN), gain = Json_member_double(j, "min_gain", NAN);
    static const char *const req[] = { "base", "stem", "source" };
    static const char *const sreq[] = { "path", "area", "operation" };
    static const char *const own[] = { "id", "out_dir", "surface_source" };
    size_t k = 0;
    if (schema == NULL || strcmp(schema, "ink-closeup-complete-chain-v2") != 0) return "schema is not ink-closeup-complete-chain-v2";
    for (k = 0; k < 3; k++) {
        const char *v = Json_as_string(Json_object_get(j, req[k]));
        if (v == NULL || v[0] == 0) return "base, stem and source must be strings";
        v = Json_as_string(Json_object_get(sj, sreq[k]));
        if (v == NULL || v[0] == 0) return "summary needs path, area and operation";
        if (Json_object_get(settings, own[k]) != NULL) return "pass_config may not name id, out_dir or surface_source";
    }
    if (!(np >= 1.0 && np <= 64.0) || floor(np) != np) return "passes must be a whole number from 1 to 64";
    if (!isfinite(gain)) return "min_gain must be a number";
    if (Json_object_get(j, "until_min_gain") != NULL && Json_type(Json_object_get(j, "until_min_gain")) != JSON_BOOL)
        return "until_min_gain must be true or false";
    if (Json_as_bool(Json_object_get(j, "until_min_gain"), 1) && !(gain > 0.0))
        return "min_gain must be positive for completion until measured gain";
    if (Json_type(settings) != JSON_OBJECT) return "pass_config must be an object";
    if (Json_object_get(sj, "seed_box") == NULL) return "summary needs seed_box";
    if (Json_object_get(j, "keep_pass_meshes") != NULL && Json_type(Json_object_get(j, "keep_pass_meshes")) != JSON_BOOL)
        return "keep_pass_meshes must be true or false";
    if (Json_object_get(j, "relax_after_converged") != NULL &&
        Json_type(Json_object_get(j, "relax_after_converged")) != JSON_BOOL)
        return "relax_after_converged must be true or false";
    return NULL;
}

static int ic_file_exists(const char *stem, const char *suffix)
{
    char path[2900];
    FILE *f = NULL;
    if (snprintf(path, sizeof path, "%s%s", stem, suffix) >= (int)sizeof path) return 0;
    f = fopen(path, "rb");
    if (f == NULL) return 0;
    fclose(f);
    return 1;
}

/* Where a retry resumes: the passes recorded in order (their reports), up to the last of them whose mesh is on disk --
 * the next pass's source.  A pass recorded after it has no mesh (an intermediate pass) and runs again. */
static size_t ic_chain_resume_point(char (*stems)[2048], size_t np)
{
    size_t k = 0, upto = 0;
    for (k = 0; k < np; k++) {
        if (!ic_file_exists(stems[k], "_surface_report.json")) break;
        if (ic_file_exists(stems[k], "_surface.vmesh")) upto = k + 1;
    }
    return upto;
}

/* closeup_fibers.py's fiber_complete stage in one process (2026-10-30; the user: the stage "took 30.2 minutes. Get that
 * to 2 minutes", and "make sure that everything is C and not python").  job.json {"schema":
 * "ink-closeup-complete-chain-v2", "base", "stem", "source", "passes" (1..64), "min_gain", "pass_config": the request's
 * pass settings, "summary": {"path", "area", "operation", "seed_box"}}.  Pass k runs in <base>/grow<k> as
 * <stem>_grow<k> on the pass before it (pass 1 on "source"), from a config written there as the per-pass stage wrote
 * it.  A pass whose report exists is done (a retry resumes after it); otherwise it runs on the previous pass's surface
 * in memory, the pool meshes read once, and its files are written behind the next pass.  The passes end where a pass
 * gains less than min_gain of the vertices before it (pass 1: the source's report). "passes" is a legacy budget,
 * not evidence of convergence. Only an explicit "until_min_gain": false bounds diagnostic jobs. Progress:
 * the stage's two status lines per pass.  Only the final pass's mesh is written unless "keep_pass_meshes" (the user,
 * 2026-10-30: write only the final completion pass's mesh -- "yes"); every pass keeps its config, report and adoption
 * CSVs.  A retry resumes after the last recorded pass whose mesh is on disk.  The close-up summary names a pass only
 * once its files are complete and its mesh is on disk (at the latest, the final pass at the end), with every pass's
 * vertices, gain, adopted charts and seconds, and why the passes ended.  "relax_after_converged": true (2026-11-05,
 * default off; pipeline_constants.h CLOSEUP_ADOPT_RELAXED_*): the pass where the gain first falls under min_gain ends the
 * strict phase (its mesh is written) and the passes continue with the relaxed admission -- RELAXED_MIN_CORR contacts, the
 * layer gate reaching RELAXED_LAYER_VOX, conflicting charts split (RELAXED_SPLIT) -- until the gain falls under min_gain
 * again; the summary records each pass's phase and the first relaxed pass. */
static int ic_stage_complete_chain(const char *job_path)
{
    Arena_T arena = Arena_new();
    const char *err = NULL, *problem = NULL, *base = NULL, *stem = NULL, *source0 = NULL;
    const JsonValue *j = Json_parse_file(arena, job_path, &err), *settings = NULL, *sj = NULL;
    IcPoolCache *pc = (IcPoolCache *)calloc(1, sizeof *pc);
    IcConfig *c = (IcConfig *)calloc(1, sizeof *c);
    IcChainPass *pass = NULL;
    IcSurfaceMem src;
    IcWriter wr;
    char prev_stem[2048] = "", report[2800], count[48], folder[2048], name[256], cfg[2400];
    char (*stems)[2048] = NULL;
    double previous = 0.0, min_gain = 0.0, t0 = ves_clock_sec();
    size_t np = 0, k = 0, ran = 0, landed = 0, reached = 0, resume = 0, capacity = 0;
    size_t relaxed_from = 0;       /* the first relaxed pass (1-based); 0 while the strict passes have not converged */
    int have_src = 0, rc = 1, until_gain = 1, relax = 0;
    const char *stop = "pass_limit";
    memset(&src, 0, sizeof src); memset(&wr, 0, sizeof wr);
    if (j == NULL || pc == NULL || c == NULL) {
        fprintf(stderr, "ERROR: cannot read the completion job %s (%s)\n", job_path, err ? err : "no memory");
        goto out;
    }
    if ((problem = ic_chain_job_problem(j)) != NULL) { fprintf(stderr, "ERROR: %s: %s\n", job_path, problem); goto out; }
    base = Json_as_string(Json_object_get(j, "base"));
    stem = Json_as_string(Json_object_get(j, "stem"));
    source0 = Json_as_string(Json_object_get(j, "source"));
    settings = Json_object_get(j, "pass_config");
    sj = Json_object_get(j, "summary");
    np = (size_t)Json_member_double(j, "passes", 1.0);
    min_gain = Json_member_double(j, "min_gain", 0.01);
    until_gain = Json_as_bool(Json_object_get(j, "until_min_gain"), 1);
    wr.keep_all = Json_as_bool(Json_object_get(j, "keep_pass_meshes"), 0);
    relax = Json_as_bool(Json_object_get(j, "relax_after_converged"), 0);
    wr.min_gain = min_gain;
    previous = ic_report_vertices(source0);
    /* Discover retained results beyond an older budget too. Reports without a mesh
     * are replayed from the last retained surface after interruption. */
    for (k = 0; until_gain || k < np; k++) {
        if (ic_chain_reserve(&pass, &stems, &capacity, k + 1) != 0 ||
            ic_chain_stem(stems[k], sizeof stems[k], base, stem, k) != 0) {
            fprintf(stderr, "ERROR: cannot prepare completion pass %zu under %s\n", k + 1, base);
            goto out;
        }
        if (!ic_file_exists(stems[k], "_surface_report.json")) break;
    }
    resume = ic_chain_resume_point(stems, k);
    for (k = 0; until_gain || k < np; k++) {
        double verts = 0.0;
        int ran_here = 0, relaxed_here = 0;
        if (ic_chain_reserve(&pass, &stems, &capacity, k + 1) != 0 ||
            ic_chain_stem(stems[k], sizeof stems[k], base, stem, k) != 0 ||
            snprintf(folder, sizeof folder, "%s%cgrow%zu", base, IC_SEP, k + 1) >= (int)sizeof folder ||
            snprintf(name, sizeof name, "%s_grow%zu", stem, k + 1) >= (int)sizeof name ||
            snprintf(cfg, sizeof cfg, "%s%c%s.json", folder, IC_SEP, name) >= (int)sizeof cfg) {
            fprintf(stderr, "ERROR: cannot prepare completion pass %zu under %s\n", k + 1, base);
            goto out;
        }
        /* a retry replays the recorded passes' gains, so it finds the same first relaxed pass */
        relaxed_here = relaxed_from > 0 && k + 1 >= relaxed_from;
        if (ic_chain_write_config(cfg, name, folder, settings, k == 0 ? source0 : prev_stem, relaxed_here) != 0) goto out;
        free(c->chart_wrap);
        ic_cert_release(c);          /* the previous pass's certificate: ic_config reads it again */
        if (ic_config(cfg, c) != 0) { fprintf(stderr, "ERROR: pass %zu: cannot read %s\n", k + 1, cfg); goto out; }
        if (until_gain) printf("[orch] status Close-up completion pass %zu%s\n", k + 1, relaxed_here ? " (relaxed admission)" : "");
        else printf("[orch] status Close-up completion pass %zu of %zu%s\n", k + 1, np, relaxed_here ? " (relaxed admission)" : "");
        fflush(stdout);
        snprintf(report, sizeof report, "%s_surface_report.json", stems[k]);
        if (k < resume) {              /* done before (a retry): its files, not memory, are the next source */
            verts = ic_report_vertices(stems[k]);
            if (!(verts > 0.0)) { fprintf(stderr, "ERROR: %s holds no surface\n", report); goto out; }
            if (have_src) { ic_surface_mem_free(&src); have_src = 0; }
            if (ic_writer_wait(&wr) != 0) goto out;
            fprintf(stderr, "[ink_closeup] chain: pass %zu was complete (%s)\n", k + 1, report);
        } else {
            IcSurfaceMem next;
            const int mem = have_src && ic_same_stem(c->surface_source, prev_stem);
            if (have_src && !mem) { ic_surface_mem_free(&src); have_src = 0; }
            if (!mem && ic_writer_wait(&wr) != 0) goto out;      /* a source on disk must have landed */
            wr.last = !until_gain && k + 1 == np;
            wr.previous = previous;
            if (ic_complete_pass(c, mem ? &src : NULL, &next, pc, &wr) != 0) goto out;
            src = next; have_src = 1; ran++; ran_here = 1;
            verts = (double)next.m.nv;
        }
        if (!(verts > 0.0)) { fprintf(stderr, "ERROR: pass %zu produced no surface\n", k + 1); goto out; }
        reached = k + 1;
        memcpy(prev_stem, stems[k], strlen(stems[k]) + 1);
        pass[k].verts = verts;
        pass[k].gain = previous > 0.0 ? verts / previous - 1.0 : NAN;
        pass[k].adopted = pass[k].seconds = NAN;
        ic_thousands(count, sizeof count, (size_t)verts);
        if (previous > 0.0) printf("[orch] status Close-up pass %zu: %s vertices; %+.1f%% change\n", k + 1, count,
                                   pass[k].gain * 100.0);
        else printf("[orch] status Close-up pass %zu: %s vertices; initial completion\n", k + 1, count);
        fflush(stdout);
        {   /* the passes whose files are complete: before this one when it was queued here, else this one too */
            const size_t now = ran_here ? k : k + 1;
            if (now > landed && ic_file_exists(stems[now - 1], "_surface.vmesh")) {
                size_t q = 0;
                for (q = 0; q < now; q++) if (ic_chain_pass_facts(&pass[q], stems[q]) != 0) goto out;
                landed = now;
                snprintf(folder, sizeof folder, "%s%cgrow%zu", base, IC_SEP, landed);
                snprintf(name, sizeof name, "%s_grow%zu", stem, landed);
                if (ic_chain_write_summary(sj, folder, name, pass, landed, "continuing", relax, relaxed_from) != 0) goto out;
            }
        }
        if (previous > 0.0 && pass[k].gain < min_gain && relax && relaxed_from == 0) {
            relaxed_from = k + 2;      /* the strict passes converged here (their mesh is written); relaxed from the next */
            printf("[orch] status Close-up strict passes converged at pass %zu; relaxed admission (%d contacts) from pass %zu\n",
                   k + 1, CLOSEUP_ADOPT_RELAXED_MIN_CORR, relaxed_from);
            fflush(stdout);
            previous = verts;
            continue;
        }
        if (previous > 0.0 && pass[k].gain < min_gain) {
            stop = "min_gain";
            if (ran_here && wr.queued_no_mesh) { fprintf(stderr, "ERROR: pass %zu ended the passes without its mesh\n", k + 1); goto out; }
            break;
        }
        previous = verts;
    }
    if (ic_writer_wait(&wr) != 0) goto out;
    if (reached == 0 || !ic_file_exists(stems[reached - 1], "_surface.vmesh")) {
        fprintf(stderr, "ERROR: the final pass %zu has no mesh on disk\n", reached);
        goto out;
    }
    for (k = 0; k < reached; k++) if (ic_chain_pass_facts(&pass[k], stems[k]) != 0) goto out;
    snprintf(folder, sizeof folder, "%s%cgrow%zu", base, IC_SEP, reached);
    snprintf(name, sizeof name, "%s_grow%zu", stem, reached);
    if (ic_chain_write_summary(sj, folder, name, pass, reached, stop, relax, relaxed_from) != 0) goto out;
    fprintf(stderr, "[ink_closeup] chain: %zu of %zu passes run here, ended by %s (%.1fs)\n", ran, reached, stop,
            ves_clock_sec() - t0);
    if (relax) fprintf(stderr, "[ink_closeup] chain: relaxed admission from pass %zu (0: the strict passes never converged)\n",
                       relaxed_from);
    rc = 0;
out:
    if (ic_writer_wait(&wr) != 0) rc = 1;
    if (have_src) ic_surface_mem_free(&src);
    if (pc != NULL) ic_pool_cache_free(pc);
    if (c != NULL) { free(c->chart_wrap); ic_cert_release(c); }
    free(pc); free(c); free(pass); free(stems);
    Arena_dispose(&arena);
    return rc;
}

/* The stage's files without a close-up: pass configs, report vertex counts, the summary, numbers, the job check. */
static int ic_chain_selftest(void)
{
    char dir[600], path[800], stem[800], num[48];
    const char *err = NULL;
    int fails = 0;
    size_t k = 0;
    Arena_T a = Arena_new();
    const char *settings_text =
        "{\"layout\": \"D:\\\\vesuvius\\\\takein\\\\x\\\\closeup_context\", \"voxel_um\": 8.64, \"z_top_to_bottom\": true,"
        " \"seed_box\": [15636359.760440797, 14.0, 1e-7, -3], \"grow_px\": 0, \"complete_gaps\": true,"
        " \"adopt\": {\"rounds\": 3}, \"empty\": {}, \"none\": [], \"q\": \"a \\\"quoted\\\" \\\\ name\\n\", \"n\": null}";
    const JsonValue *settings = Json_parse(a, settings_text, &err), *back = NULL;
    static const double nums[] = { 0.1, 1.0 / 3.0, 1e-7, 262.57, 14.0, 1e300, 6800516.0, -0.0, 0.14372101917319613,
                                   -0.02, 1e16, 123456.0, 5e-324 };
    if (ves_selftest_dir(dir, sizeof dir, "ink_closeup_chain") != 0 || settings == NULL) { Arena_dispose(&a); return 1; }
    for (k = 0; k < sizeof nums / sizeof nums[0]; k++) {   /* shortest text, read back bit for bit */
        double v = 0.0;
        ic_json_shortest(num, sizeof num, nums[k], 1);
        v = strtod(num, NULL);
        if (memcmp(&v, &nums[k], sizeof v) != 0) fails++;
    }
    ic_json_shortest(num, sizeof num, 14.0, 1); if (strcmp(num, "14.0") != 0) fails++;
    ic_json_shortest(num, sizeof num, 14.0, 0); if (strcmp(num, "14") != 0) fails++;
    ic_json_shortest(num, sizeof num, 1e-5, 1); if (strcmp(num, "1e-05") != 0) fails++;
    ic_json_shortest(num, sizeof num, 0.1, 1); if (strcmp(num, "0.1") != 0) fails++;
    ic_json_shortest(num, sizeof num, NAN, 1); if (strcmp(num, "null") != 0) fails++;
    snprintf(path, sizeof path, "%s/grow1/x_grow1.json", dir);
    if (ic_chain_write_config(path, "x_grow1", "D:\\out\\grow1", settings, "D:\\src \"stem\"", 0) != 0) fails++;
    else if ((back = Json_parse_file(a, path, &err)) == NULL) fails++;
    else {
        if (strcmp(Json_as_string(Json_object_get(back, "id")), "x_grow1") != 0 ||
            strcmp(Json_as_string(Json_object_get(back, "out_dir")), "D:\\out\\grow1") != 0 ||
            strcmp(Json_as_string(Json_object_get(back, "surface_source")), "D:\\src \"stem\"") != 0) fails++;
        if (Json_object_len(back) != Json_object_len(settings) + 3) fails++;
        for (k = 0; k < Json_object_len(settings); k++)
            if (strcmp(Json_object_key(back, k + 2), Json_object_key(settings, k)) != 0 ||
                !ic_json_same(Json_object_value_at(back, k + 2), Json_object_value_at(settings, k))) fails++;
    }
    {   /* a relaxed pass's config: the same settings in order, "adopt" with the relaxed min_corr and layer_vox (replaced,
         * not doubled; added when the request has no "adopt") and its other keys kept */
        static const char *const texts[4] = {
            "{\"layout\": \"l\", \"adopt\": {\"rounds\": 3}, \"n\": null}",
            "{\"adopt\": {\"min_corr\": 32, \"rms_px\": 1.5}, \"layout\": \"l\"}",
            "{\"layout\": \"l\"}",
            "{\"adopt\": {\"layer_vox\": 8, \"min_corr\": 40, \"rounds\": 2}}" };
        static const size_t adopt_keys[4] = { 4, 4, 3, 4 }, extra[4] = { 3, 3, 4, 3 };
        for (k = 0; k < 4; k++) {
            const JsonValue *s = Json_parse(a, texts[k], &err), *ad = NULL, *sad = NULL;
            size_t q = 0, n = 0, mc = 0, lv = 0, sc = 0;
            snprintf(path, sizeof path, "%s/relaxed%zu/x.json", dir, k);
            if (s == NULL || ic_chain_write_config(path, "x", "o", s, "src", 1) != 0 ||
                (back = Json_parse_file(a, path, &err)) == NULL) { fails++; continue; }
            ad = Json_object_get(back, "adopt");
            sad = Json_object_get(s, "adopt");
            n = Json_object_len(ad);
            for (q = 0; q < n; q++) {
                mc += strcmp(Json_object_key(ad, q), "min_corr") == 0;
                lv += strcmp(Json_object_key(ad, q), "layer_vox") == 0;
                sc += strcmp(Json_object_key(ad, q), "split_conflicts") == 0;
            }
            if (Json_object_len(back) != Json_object_len(s) + extra[k] || n != adopt_keys[k] || mc != 1 || lv != 1 || sc != 1 ||
                Json_member_double(ad, "min_corr", 0.0) != (double)CLOSEUP_ADOPT_RELAXED_MIN_CORR ||
                !ic_same_bits(Json_member_double(ad, "layer_vox", 0.0), CLOSEUP_ADOPT_RELAXED_LAYER_VOX) ||
                Json_type(Json_object_get(ad, "split_conflicts")) != JSON_BOOL ||
                Json_as_bool(Json_object_get(ad, "split_conflicts"), -1) != (CLOSEUP_ADOPT_RELAXED_SPLIT != 0)) fails++;
            for (q = 0; q < Json_object_len(sad); q++)
                if (strcmp(Json_object_key(sad, q), "min_corr") != 0 && strcmp(Json_object_key(sad, q), "layer_vox") != 0 &&
                    strcmp(Json_object_key(sad, q), "split_conflicts") != 0 &&
                    !ic_json_same(Json_object_get(ad, Json_object_key(sad, q)), Json_object_value_at(sad, q))) fails++;
            for (q = 0; q < Json_object_len(s); q++)
                if (strcmp(Json_object_key(s, q), "adopt") != 0 &&
                    !ic_json_same(Json_object_get(back, Json_object_key(s, q)), Json_object_value_at(s, q))) fails++;
        }
    }
    {   /* report vertex counts: "vertices" first, then surface.verts, else none */
        static const char *const reports[] = { "{\"vertices\": 5945957, \"surface\": {\"verts\": 1}}",
                                               "{\"surface\": {\"verts\": 77}}", "{\"vertices\": 0, \"surface\": {\"verts\": 5}}",
                                               "{}" };
        static const double want[] = { 5945957.0, 77.0, 5.0, 0.0 };
        for (k = 0; k < 4; k++) {
            FILE *f = NULL;
            snprintf(stem, sizeof stem, "%s/r%zu", dir, k);
            snprintf(path, sizeof path, "%s_surface_report.json", stem);
            f = fopen(path, "wb");
            if (f == NULL) { fails++; continue; }
            fputs(reports[k], f);
            fclose(f);
            if (!ic_same_bits(ic_report_vertices(stem), want[k])) fails++;
        }
        snprintf(stem, sizeof stem, "%s/absent", dir);
        if (!ic_same_bits(ic_report_vertices(stem), 0.0)) fails++;
    }
    {   /* the summary: two passes, a null gain and a null adopted count, read back */
        IcChainPass p[2];
        char sjt[1200], bs[900], ps[900];
        const JsonValue *sj = NULL, *sb = NULL, *pp = NULL;
        FILE *f = NULL;
        memset(p, 0, sizeof p);
        p[0].verts = 6800516; p[0].gain = NAN; p[0].adopted = 300; p[0].seconds = 262.57;
        p[1].verts = 7564718; p[1].gain = 0.11237411984619983; p[1].adopted = NAN; p[1].seconds = 262.0;
        snprintf(path, sizeof path, "%s/cu_x_closeup_summary.json", dir);
        ic_json_str(ps, sizeof ps, path);
        snprintf(sjt, sizeof sjt, "{\"path\": %s, \"area\": \"cu_x\", \"operation\": \"align-closeup\", "
                 "\"seed_box\": [15636359.760440797, 14.0, 15645124.760440797, 3594.0]}", ps);
        sj = Json_parse(a, sjt, &err);
        if (sj == NULL || ic_chain_write_summary(sj, "D:\\out\\grow2", "x_grow2", p, 2, "min_gain", 0, 0) != 0) fails++;
        else if ((sb = Json_parse_file(a, path, &err)) == NULL) fails++;
        else {
            pp = Json_object_get(sb, "passes");
            if (Json_object_get(sb, "relaxed_from") != NULL || Json_object_get(Json_array_get(pp, 0), "phase") != NULL)
                fails++;               /* a chain without the relaxed phase writes the summary as before */
            if (strcmp(Json_as_string(Json_object_get(sb, "area")), "cu_x") != 0 ||
                strcmp(Json_as_string(Json_object_get(sb, "operation")), "align-closeup") != 0 ||
                strcmp(Json_as_string(Json_object_get(sb, "final_dir")), "D:\\out\\grow2") != 0 ||
                strcmp(Json_as_string(Json_object_get(sb, "final_stem")), "x_grow2") != 0 ||
                strcmp(Json_as_string(Json_object_get(sb, "stop_reason")), "min_gain") != 0 ||
                !ic_json_same(Json_object_get(sb, "seed_box"), Json_object_get(sj, "seed_box")) ||
                Json_array_len(pp) != 2) fails++;
            else {
                const JsonValue *p0 = Json_array_get(pp, 0), *p1 = Json_array_get(pp, 1);
                if (!ic_same_bits(Json_member_double(p0, "k", 0), 1.0) ||
                    !ic_same_bits(Json_member_double(p0, "verts", 0), 6800516.0) ||
                    Json_type(Json_object_get(p0, "gain")) != JSON_NULL ||
                    !ic_same_bits(Json_member_double(p0, "adopted", 0), 300.0) ||
                    !ic_same_bits(Json_member_double(p0, "seconds", 0), 262.57)) fails++;
                if (!ic_same_bits(Json_member_double(p1, "k", 0), 2.0) ||
                    !ic_same_bits(Json_member_double(p1, "gain", 0), 0.11237411984619983) ||
                    Json_type(Json_object_get(p1, "adopted")) != JSON_NULL ||
                    !ic_same_bits(Json_member_double(p1, "seconds", 0), 262.0)) fails++;
            }
        }
        f = fopen(path, "rb");     /* no leftover temporary beside it */
        if (f != NULL) fclose(f);
        snprintf(bs, sizeof bs, "%s.tmp", path);
        f = fopen(bs, "rb");
        if (f != NULL) { fclose(f); fails++; }
        /* a relaxed chain: each pass's phase, the first relaxed pass (null before the strict passes converge) */
        if (sj == NULL || ic_chain_write_summary(sj, "D:\\out\\grow2", "x_grow2", p, 2, "min_gain", 1, 2) != 0 ||
            (sb = Json_parse_file(a, path, &err)) == NULL) fails++;
        else {
            pp = Json_object_get(sb, "passes");
            if (!ic_same_bits(Json_member_double(sb, "relaxed_from", 0), 2.0) ||
                !ic_same_bits(Json_member_double(sb, "relaxed_min_corr", 0), (double)CLOSEUP_ADOPT_RELAXED_MIN_CORR) ||
                strcmp(Json_as_string(Json_object_get(Json_array_get(pp, 0), "phase")), "strict") != 0 ||
                strcmp(Json_as_string(Json_object_get(Json_array_get(pp, 1), "phase")), "relaxed") != 0 ||
                strcmp(Json_as_string(Json_object_get(sb, "stop_reason")), "min_gain") != 0) fails++;
        }
        if (sj == NULL || ic_chain_write_summary(sj, "D:\\out\\grow2", "x_grow2", p, 2, "continuing", 1, 0) != 0 ||
            (sb = Json_parse_file(a, path, &err)) == NULL) fails++;
        else {
            pp = Json_object_get(sb, "passes");
            if (Json_type(Json_object_get(sb, "relaxed_from")) != JSON_NULL ||
                strcmp(Json_as_string(Json_object_get(Json_array_get(pp, 1), "phase")), "strict") != 0) fails++;
        }
    }
    {   /* the resume point: reports in order, up to the last pass with its mesh */
        static char st[5][2048];
        static const int has_report[5] = { 1, 1, 1, 1, 0 }, has_mesh[5] = { 0, 1, 0, 0, 1 };
        size_t q = 0;
        for (q = 0; q < 5; q++) {
            FILE *f = NULL;
            snprintf(st[q], sizeof st[q], "%s/rp%zu", dir, q);
            snprintf(path, sizeof path, "%s_surface_report.json", st[q]);
            if (has_report[q] && (f = fopen(path, "wb")) != NULL) { fputs("{}", f); fclose(f); }
            snprintf(path, sizeof path, "%s_surface.vmesh", st[q]);
            if (has_mesh[q] && (f = fopen(path, "wb")) != NULL) fclose(f);
        }
        if (ic_chain_resume_point(st, 5) != 2) fails++;           /* pass 2 has the last mesh; 3, 4 run again */
        if (ic_chain_resume_point(st, 1) != 0) fails++;           /* pass 1: recorded, no mesh */
        snprintf(path, sizeof path, "%s_surface.vmesh", st[3]);
        { FILE *f = fopen(path, "wb"); if (f) fclose(f); }
        if (ic_chain_resume_point(st, 5) != 4) fails++;           /* pass 5 has a mesh but no report: not recorded */
    }
    {   /* the job check */
        static const char *const bad[] = {
            "{\"schema\": \"ink-closeup-complete-chain-v1\"}",
            "{\"schema\": \"ink-closeup-complete-chain-v2\", \"base\": \"b\", \"stem\": \"s\", \"source\": \"x\", \"passes\": 0,"
            " \"min_gain\": 0.01, \"pass_config\": {}, \"summary\": {\"path\": \"p\", \"area\": \"a\", \"operation\": \"o\", \"seed_box\": []}}",
            "{\"schema\": \"ink-closeup-complete-chain-v2\", \"base\": \"b\", \"stem\": \"s\", \"source\": \"x\", \"passes\": 2.5,"
            " \"min_gain\": 0.01, \"pass_config\": {}, \"summary\": {\"path\": \"p\", \"area\": \"a\", \"operation\": \"o\", \"seed_box\": []}}",
            "{\"schema\": \"ink-closeup-complete-chain-v2\", \"base\": \"b\", \"stem\": \"s\", \"source\": \"x\", \"passes\": 65,"
            " \"min_gain\": 0.01, \"pass_config\": {}, \"summary\": {\"path\": \"p\", \"area\": \"a\", \"operation\": \"o\", \"seed_box\": []}}",
            "{\"schema\": \"ink-closeup-complete-chain-v2\", \"base\": \"b\", \"stem\": \"s\", \"source\": \"x\", \"passes\": 6,"
            " \"min_gain\": 0.01, \"pass_config\": {\"id\": \"no\"}, \"summary\": {\"path\": \"p\", \"area\": \"a\", \"operation\": \"o\", \"seed_box\": []}}",
            "{\"schema\": \"ink-closeup-complete-chain-v2\", \"base\": \"b\", \"stem\": \"s\", \"source\": \"x\", \"passes\": 6,"
            " \"min_gain\": 0.01, \"pass_config\": {}, \"summary\": {\"path\": \"p\", \"area\": \"a\", \"operation\": \"o\"}}",
            "{\"schema\": \"ink-closeup-complete-chain-v2\", \"base\": \"b\", \"stem\": \"s\", \"source\": \"x\", \"passes\": 6,"
            " \"min_gain\": 0.01, \"keep_pass_meshes\": 1, \"pass_config\": {}, \"summary\": {\"path\": \"p\", \"area\": \"a\","
            " \"operation\": \"o\", \"seed_box\": []}}",
            "{\"schema\": \"ink-closeup-complete-chain-v2\", \"base\": \"b\", \"stem\": \"s\", \"source\": \"x\", \"passes\": 6,"
            " \"min_gain\": 0.01, \"relax_after_converged\": 1, \"pass_config\": {}, \"summary\": {\"path\": \"p\", \"area\": \"a\","
            " \"operation\": \"o\", \"seed_box\": []}}" };
        const char *good = "{\"schema\": \"ink-closeup-complete-chain-v2\", \"base\": \"b\", \"stem\": \"s\", \"source\": \"x\","
                           " \"passes\": 6, \"min_gain\": 0.01, \"pass_config\": {\"layout\": \"l\"}, \"summary\": {\"path\": \"p\","
                           " \"area\": \"a\", \"operation\": \"o\", \"seed_box\": [1, 2, 3, 4]}}";
        const char *good_relax = "{\"schema\": \"ink-closeup-complete-chain-v2\", \"base\": \"b\", \"stem\": \"s\", \"source\": \"x\","
                                 " \"passes\": 6, \"min_gain\": 0.01, \"relax_after_converged\": true, \"pass_config\": {}, "
                                 "\"summary\": {\"path\": \"p\", \"area\": \"a\", \"operation\": \"o\", \"seed_box\": [1, 2, 3, 4]}}";
        for (k = 0; k < sizeof bad / sizeof bad[0]; k++) {
            const JsonValue *jb = Json_parse(a, bad[k], &err);
            if (jb == NULL || ic_chain_job_problem(jb) == NULL) fails++;
        }
        if (ic_chain_job_problem(Json_parse(a, good, &err)) != NULL) fails++;
        if (ic_chain_job_problem(Json_parse(a, good_relax, &err)) != NULL) fails++;
    }
    Arena_dispose(&a);
    fprintf(stderr, "  completion stage files (pass configs, report vertices, summary, numbers, resume point, job check): %s\n",
            fails ? "FAIL" : "ok");
    if (!fails) (void)ves_selftest_clean(dir);
    return fails;
}

