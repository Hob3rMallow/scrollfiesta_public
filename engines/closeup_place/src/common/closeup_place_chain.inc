/* closeup_place_chain.inc -- closeup_splice.submit_chain in C (vesuvius-c-70, 2026-11-02; the user, 10-31: "get
 * closeup_splice.py out of python"; 11-02: "go carry on with that port").
 *
 * The chain of a close-up's jobs (closeup -> render -> preview -> ink -> stage, with an operation's own steps: the
 * quadribbon repair, the fibre stages, the post-alignment finals), built and posted as closeup_splice.submit_chain builds
 * and posts it, with what it calls for a request WITHOUT a native completed-alignment policy:
 *   closeup_fibers   request_steps / steps / stage_resources / realign_target / fibre_framed / job_resources / job_spec
 *   closeup_splice   render_job_resources, render_memory_gb, closeup_claim_gb / closeup_memory_gb, measured_memory,
 *                    sheet_entry (CONTEXTS + engine_audit.resolve), post, set_state, the cancels of a failed post
 *   closeup_render_memory   surface_size / plan / bucket
 * The same job specs (json.dumps bytes), state.json writes, target.json and render_memory_plan.json, and the same failure
 * texts ("<ExceptionName>: <str(e)>", which closeup_splice.native_error raises again).  A request carrying a native
 * completed-alignment policy (req.fiber.native_completed_alignment) is not taken: CP_REFUSED before any write, and
 * Python's chain does it (closeup_native_alignment's release checks stay in Python).
 *
 * Job (closeup-accept-job-v1, op "chain"): cid, ws, root, out, config, py, annotate, me, contexts, req, hold_stage,
 * start, attempt [, now].  The result carries "jobs" {step: id} when accepted.
 *
 * v16 (2026-11-03, capability closeup-ink-offload): the ink job's resources end with "offload": true, as Python's chain
 * adds it while the engine declares the capability (closeup_splice.ink_offload) -- the orchestrator may run that job on
 * another machine (vesuvius-c-9b; the user: "it now makes sense to use the worker for ink inference and close-ups").
 *
 * v19 (2026-11-03, capability closeup-ink-compute; output/worker_capacity_review_20261103, the user: "push stuff wherever
 * and not care if it's a remote job or not; it's a question of 'who has the capacity'?"): the ink step is a card-less
 * controller (CH_INK_CONTROLLER, memory key closeup:ink_controller:<sheet>, no "offload") and cmd_ink hands the inference
 * to a child job (scripts/orchestrator/compute.py) that the orchestrator places; Python follows the engine's capability
 * (closeup_splice.ink_compute).
 *
 * v20 (2026-11-04, capability closeup-snap; vesuvius-c-3d, the user: "add this as an add-on to the close-up path, let the
 * user preview it with ink both before and after snap, and then make the decision", "Every new close-up", "do the change
 * and hook yourself"): operation "snap" -- a sibling draft of a staged close-up whose surface label_snap (the C port of
 * scroll-label-snap, role label_snap) moved onto the papyrus face: snap -> render -> preview -> ink -> stage
 * (closeup_fibers.steps; the step runs scripts/first_letters/closeup_snap.py's run). */

#define CH_MAX_GB 120             /* CLOSEUP_MAX_GB */
#define CH_MIN_GB 16              /* CLOSEUP_MIN_GB */
#define CH_PAGED_GB 56            /* CLOSEUP_PAGED_GB */
#define CH_WHOLE_GB 76            /* STEPS' closeup mem_gb: the whole read */
#define CH_PEAK_MARGIN 1.15       /* CLOSEUP_PEAK_MARGIN */
#define CH_RAW_PAD 116.4          /* closeup_render_memory.RAW_PAD */
#define CH_CHUNK 128
#define CH_RASTER_MARGIN 72
#define CH_GIB 1073741824.0

typedef struct { const char *step; int mem_gb, threads; const char *gpu; int ink_env; } CpChStep;

/* closeup_splice.STEPS and closeup_fibers' tables */
static const CpChStep CH_NORMAL[5] = {{"closeup", 76, 16, "none", 0}, {"render", 28, 32, "none", 0},
                                      {"preview", 8, 4, "none", 0}, {"ink", 24, 8, "any", 1}, {"stage", 32, 8, "none", 0}};
static const CpChStep CH_FINAL[4] = {{"fiber_final_seed", 16, 2, "none", 0}, {"fiber_final_field", 24, 4, "any", 0},
                                     {"fiber_final_align", 32, 4, "none", 0}, {"fiber_final_reframe", 16, 2, "none", 0}};
/* 2026-12-09 (the user: "yes", to a fiber_seed cold start of 32 GB, not 76): only the cold start -- the orchestrator's
 * autopilot sizes each step from its sheet's measured peaks (mem_mode auto; fiber_seed's 12 GB floor in job_resources).
 * Every fiber_seed that ended since 2026-10-16 (~2,330 on 29 sheets): medians 1.3-3.4 GB, the highest peak 31.1 GB, no
 * OOM; PHerc1545 42^3: 237 runs, max 4.5 GB.  Once a sheet's jobs are archived the autopilot forgets them, and 76 GB
 * beside a 206 GB take-in claim ran one at a time and stalled 570 close-ups.  32 covers every measured peak and is the
 * orchestrator's 32 GB backfill size.  Twin: closeup_fibers.steps (scripts/first_letters/closeup_fibers.py). */
static const CpChStep CH_GEOMETRY[4] = {{"fiber_seed", 32, 16, "none", 0}, {"fiber_field", 24, 4, "any", 0},
                                        {"fiber_align", 32, 4, "none", 0}, {"fiber_reframe", 16, 2, "none", 0}};
static const CpChStep CH_COMPLETE = {"fiber_complete", 40, 32, "none", 0};
static const CpChStep CH_QUADRIBBON = {"quadribbon", 16, 1, "none", 0};
/* v20: label_snap --closeup on the parent's rendered surface (about 4 GB + 0.75 GB a thread + 80 B a sample + 6 B a
 * native node at 16 threads; the cold-start claim, measured under closeup:snap:<sheet> after that) */
static const CpChStep CH_SNAP = {"snap", 24, 16, "none", 0};
/* v19 (capability closeup-ink-compute, 2026-11-03): the chain's ink step is a card-less controller -- cmd_ink hands the
 * inference to a child job the orchestrator places by capacity (scripts/orchestrator/compute.py) -- measured under its
 * own key, closeup:ink_controller:<sheet> (closeup_splice.INK_CONTROLLER_RES) */
static const CpChStep CH_INK_CONTROLLER = {"ink", 8, 2, "none", 1};
#define CH_MAX_STEPS 20

/* str(v) as Python prints it (a string as itself, everything else its repr) */
static char *cp_ch_str(Arena_T a, const Pv *v)
{
    if (!v) return cp_strdup(a, "None");
    if (v->kind == PV_STR) return cp_strdup(a, v->s);
    return pv_text(a, v, 0);
}

/* the error already set (a JSON read's own text) as Python's <kind>: cp_fail keeps the first error, so it is re-made */
static int cp_ch_wrap(Cp *cp, const char *kind)
{
    char msg[sizeof cp->error];
    snprintf(msg, sizeof msg, "%s", cp->error[0] ? cp->error : "unreadable JSON");
    cp->error[0] = 0;
    return cp_fail(cp, "%s: %s", kind, msg);
}

static int cp_ch_key_error(Cp *cp, const char *key)
{
    return cp_fail(cp, "KeyError: %s", cp_repr_str(cp->arena, key));
}

/* d[key]: KeyError when absent (and when d is not a dict: Python's TypeError is not modelled -- the request is a dict) */
static int cp_ch_need(Cp *cp, const Pv *d, const char *key, const Pv **out)
{
    const Pv *v = d && d->kind == PV_DICT ? pv_get(d, key) : NULL;
    if (!v) return cp_ch_key_error(cp, key);
    *out = v;
    return CP_OK;
}

/* Python's type name, for the AttributeError of x.get on something that is not a dict */
static const char *cp_ch_type(const Pv *v)
{
    if (!v || v->kind == PV_NONE) return "NoneType";
    switch (v->kind) {
    case PV_BOOL: return "bool";
    case PV_INT: return "int";
    case PV_FLOAT: return "float";
    case PV_STR: return "str";
    case PV_LIST: return "list";
    default: return "dict";
    }
}

/* ------------------------------------------------------------------------------- closeup_fibers.steps / request_steps */

static int cp_ch_steps(Cp *cp, const Pv *req, const CpChStep **chain, size_t *n)
{
    const Pv *opv = pv_get(req, "operation");
    const char *op = !opv ? "closeup" : opv->kind == PV_STR ? opv->s : NULL;
    size_t k = 0;
    if (op && !strcmp(op, "repair")) {
        chain[k++] = &CH_QUADRIBBON;
        for (int i = 1; i < 5; i++) chain[k++] = &CH_NORMAL[i];
    } else if (op && !strcmp(op, "depth-restore")) {
        for (int i = 2; i < 5; i++) chain[k++] = &CH_NORMAL[i];
    } else if (op && !strcmp(op, "assembly")) {
        for (int i = 1; i < 5; i++) chain[k++] = &CH_NORMAL[i];
    } else if (op && !strcmp(op, "snap")) {                         /* v20: the snapped sibling draft */
        chain[k++] = &CH_SNAP;
        for (int i = 1; i < 5; i++) chain[k++] = &CH_NORMAL[i];
    } else if (!op || (strcmp(op, "closeup") && strcmp(op, "align") && strcmp(op, "align-closeup"))) {
        return cp_fail(cp, "ValueError: Unknown close-up operation: %s", cp_ch_str(cp->arena, opv));
    } else if (!strcmp(op, "closeup")) {
        int post = cp_lb_truthy(pv_get(req, "post_closeup_alignment"));
        chain[k++] = &CH_NORMAL[0];
        if (post) for (int i = 0; i < 4; i++) chain[k++] = &CH_FINAL[i];
        for (int i = 1; i < 5; i++) chain[k++] = &CH_NORMAL[i];
    } else {
        for (int i = 0; i < 4; i++) chain[k++] = &CH_GEOMETRY[i];
        if (!strcmp(op, "align-closeup")) {
            chain[k++] = &CH_COMPLETE;
            for (int i = 0; i < 4; i++) chain[k++] = &CH_FINAL[i];
        }
        for (int i = 1; i < 5; i++) chain[k++] = &CH_NORMAL[i];
    }
    /* merge_before_alignment: the acquired geometry merged first, so no initial field / align / reframe */
    if (cp_lb_truthy(pv_get(req, "merge_before_alignment"))) {
        const Pv *o = pv_get(req, "operation");
        if (!o || o->kind != PV_STR || strcmp(o->s, "align-closeup") || !cp_lb_truthy(pv_get(req, "original_region_source")) ||
            !cp_lb_truthy(pv_get(req, "additional_context")) || cp_lb_truthy(pv_get(req, "completion_source")) ||
            cp_lb_truthy(pv_get(req, "post_alignment_source")))
            return cp_fail(cp, "ValueError: Merge-before-alignment requires the original region and acquired geometry.");
        size_t w = 0;
        for (size_t i = 0; i < k; i++)
            if (strcmp(chain[i]->step, "fiber_field") && strcmp(chain[i]->step, "fiber_align") && strcmp(chain[i]->step, "fiber_reframe"))
                chain[w++] = chain[i];
        k = w;
    }
    *n = k;
    return CP_OK;
}

/* the step's resources as the table writes them: dict(mem_gb=, threads=, gpu=) */
static Pv *cp_ch_res(Arena_T a, const CpChStep *s)
{
    return cp_kw(a, "mem_gb", pv_int(a, s->mem_gb), "threads", pv_int(a, s->threads), "gpu", pv_str(a, s->gpu), NULL);
}

/* ------------------------------------------------------------------------------------------ sheet_entry's context */

/* sheet_entry(A.config(), sheet)['closeup']: the context from CONTEXTS, else the entry's own, its tools resolved */
static int cp_ch_context(CpAc *ac, const Pv *sheet, Pv **ctx_out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    if (!cp_is_file(ac->config))
        return cp_fail(cp, "FileNotFoundError: [Errno 2] No such file or directory: %s", cp_repr_str(a, ac->config));
    Pv *cfg = cp_read_json(cp, ac->config);
    if (!cfg) return cp_ch_wrap(cp, "ValueError");
    const Pv *ss = cfg->kind == PV_DICT ? pv_get(cfg, "sheets") : NULL, *s = NULL;
    for (size_t i = 0; ss && ss->kind == PV_LIST && i < ss->n && !s; i++) {
        const Pv *e = ss->items[i], *name = pv_get(e, "sheet");
        if (!name) return cp_ch_key_error(cp, "sheet");
        if (pv_equal(name, sheet)) s = e;
    }
    char *sname = cp_ch_str(a, sheet);
    if (!s) return cp_fail(cp, "SystemExit: %s: no annotator sheet entry", sname);
    const char *contexts = cp_bf_str(ac->job, "contexts");
    /* v17 (2026-11-03; sheet_entry's portable hand-off, ported on the user's word): own = s.get('closeup') or {}; a
       sheet whose own context carries portable_handoff (an annotation ZIP's relocated close-up inputs) keeps it and
       never reads CONTEXTS; any other takes CONTEXTS' entry, else its own. */
    const Pv *own = pv_get(s, "closeup");
    if (!cp_lb_truthy(own)) own = NULL;                              /* or {} */
    if (own && own->kind != PV_DICT) return cp_fail(cp, "AttributeError: '%s' object has no attribute 'get'", cp_ch_type(own));
    const Pv *ctx = NULL;
    if (own && cp_lb_truthy(pv_get(own, "portable_handoff"))) ctx = own;
    else {
        if (contexts && cp_is_file(contexts)) {
            Pv *all = cp_read_json(cp, contexts);
            if (!all) return cp_ch_wrap(cp, "ValueError");
            if (all->kind != PV_DICT) return cp_fail(cp, "AttributeError: '%s' object has no attribute 'get'", cp_ch_type(all));
            ctx = pv_get(all, sname);
        }
        if (!cp_lb_truthy(ctx)) ctx = own;
    }
    if (!cp_lb_truthy(ctx))
        return cp_fail(cp, "SystemExit: %s: no close-up context (%s: layout, pool, raw, axis, tools, model)", sname,
                       cp_ac_rel(ac, contexts ? contexts : ""));
    if (ctx->kind != PV_DICT) return cp_fail(cp, "TypeError: the close-up context of %s is not an object", sname);
    const Pv *tools = pv_get(ctx, "tools");
    if (!tools) return cp_ch_key_error(cp, "tools");
    if (tools->kind != PV_DICT) return cp_fail(cp, "TypeError: the close-up tools of %s are not an object", sname);
    Pv *c = cp_ac_copy(a, ctx), *t = cp_ac_copy(a, tools);
    pv_set(a, c, "tools", t);
    const Pv *bundles = cfg->kind == PV_DICT ? pv_get(cfg, "sheet_fiber_bundles") : NULL;
    if (cp_lb_truthy(bundles) && bundles->kind == PV_DICT && cp_lb_truthy(pv_get(bundles, sname)))
        pv_set(a, c, "fiber_bundles", (Pv *)pv_get(bundles, sname));
    static const char *const keys[3][2] = {{"ink_closeup", "ink_closeup"}, {"vmesh_tifxyz", "tifxyz"}, {"vc_render", "vc_render"}};
    for (int i = 0; i < 3; i++) {
        Pv *r = NULL;
        int rc = cp_resolve_role(cp, ac->root, keys[i][1], &r);
        if (rc) return rc;
        pv_set(a, t, keys[i][0], (Pv *)pv_get(r, "path"));
    }
    *ctx_out = c;
    return CP_OK;
}

/* the error kinds closeup_claim_gb's caller lets pass (KeyError, OSError and its kinds, ValueError, SystemExit) */
static int cp_ch_passable(const char *err)
{
    static const char *const kinds[] = {"KeyError:", "OSError:", "FileNotFoundError:", "PermissionError:", "ValueError:", "SystemExit:"};
    for (size_t i = 0; i < sizeof kinds / sizeof *kinds; i++) if (!strncmp(err, kinds[i], strlen(kinds[i]))) return 1;
    return 0;
}

/* os.stat(p).st_mtime as CPython computes it on Windows: sec + nsec * 1e-9 */
static int cp_ch_mtime(const char *p, double *out)
{
    long long size = 0, ns = 0;
    if (cp_stamp(p, &size, &ns)) return -1;
    long long sec = ns / 1000000000LL, nsec = ns % 1000000000LL;
    if (nsec < 0) { nsec += 1000000000LL; sec--; }
    *out = (double)sec + (double)nsec * 1e-9;
    return 0;
}

/* closeup_memory_gb(x): STEPS' 76 GB for a whole read, else CLOSEUP_PAGED_GB when the engine pages (ink_closeup_20261013
 * and later) and the layout and every pool has a current stage6_repaired.vmesh.chartidx */
static int cp_ch_memory_gb(Arena_T a, const Pv *x)
{
    const Pv *tools = pv_get(x, "tools"), *ink = pv_get(tools, "ink_closeup"), *layout = pv_get(x, "layout");
    if (!ink || ink->kind != PV_STR) return CH_WHOLE_GB;              /* KeyError / TypeError: the whole read */
    /* Path(tool).parent.name: the last component of the folder ('' for '.', a drive or a root) */
    char *p = cp_pnorm(a, ink->s), *cut = strrchr(p, CP_SEP);
    const char *parent = "";
    if (cut) {
        *cut = 0;
        char *c2 = strrchr(p, CP_SEP);
        parent = c2 ? c2 + 1 : p;
        size_t pl = strlen(parent);
        if (pl == 2 && parent[1] == ':') parent = "";                  /* the drive itself */
    }
    const char *date = NULL;
    for (const char *h = strstr(parent, "ink_closeup_"); h && !date; h = strstr(h + 1, "ink_closeup_")) {
        const char *d = h + strlen("ink_closeup_");
        int ok = 1;
        for (int i = 0; i < 8; i++) if (!isdigit((unsigned char)d[i])) { ok = 0; break; }
        if (ok) date = d;
    }
    if (!date || strncmp(date, "20261013", 8) < 0) return CH_WHOLE_GB;
    if (!layout) return CH_WHOLE_GB;                                   /* KeyError */
    if (layout->kind != PV_STR) return CH_WHOLE_GB;                    /* TypeError */
    Pv *dirs = pv_list(a);
    pv_append(a, dirs, (Pv *)layout);
    const Pv *pool = pv_get(x, "pool");
    if (pool && pool->kind == PV_LIST) {
        for (size_t i = 0; i < pool->n; i++) if (pool->items[i]->kind == PV_STR) pv_append(a, dirs, pool->items[i]);
    } else if (pool && pool->kind == PV_DICT) {
        for (size_t i = 0; i < pool->n; i++) pv_append(a, dirs, pv_str(a, pool->keys[i]));
    } else if (pool && pool->kind == PV_STR) {
        for (const char *c = pool->s; *c; c++) { char one[2] = {*c, 0}; pv_append(a, dirs, pv_str(a, one)); }
    } else if (pool) return CH_WHOLE_GB;                               /* iterating None / a number: TypeError */
    for (size_t i = 0; i < dirs->n; i++) {
        char *v = cp_pj(a, dirs->items[i]->s, "stage6_repaired.vmesh"), *ix = cp_pj(a, dirs->items[i]->s, "stage6_repaired.vmesh.chartidx");
        double ti = 0, tv = 0;
        if (!cp_is_file(ix)) return CH_WHOLE_GB;
        if (cp_ch_mtime(ix, &ti) || cp_ch_mtime(v, &tv) || ti < tv) return CH_WHOLE_GB;
    }
    return CH_PAGED_GB;
}

/* closeup_claim_gb(sheet, x): the context's default raised or lowered to 1.15 x the sheet's highest measured peak */
static int cp_ch_claim_gb(CpAc *ac, const char *sheet, const Pv *x, Pv **out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    int base = cp_ch_memory_gb(a, x);
    char *peaks = cp_pj(a, cp_pj(a, ac->ws, "closeups"), "closeup_peaks.json");
    const Pv *seen = NULL;
    if (cp_is_file(peaks)) {
        Pv *all = cp_read_json(cp, peaks);
        if (all) {                                                     /* OSError / ValueError: none seen */
            if (all->kind != PV_DICT) return cp_fail(cp, "AttributeError: '%s' object has no attribute 'get'", cp_ch_type(all));
            seen = pv_get(all, sheet);
        }
        cp->error[0] = 0;
    }
    if (!cp_lb_truthy(seen)) { *out = pv_int(a, base); return CP_OK; }
    if (seen->kind != PV_LIST) return cp_fail(cp, "TypeError: the measured peaks of %s are not a list", sheet);
    double m = -INFINITY;
    for (size_t i = 0; i < seen->n; i++) {
        double v = pv_num(seen->items[i]);
        if (isnan(v)) return cp_fail(cp, "TypeError: a measured peak of %s is not a number", sheet);
        if (v > m) m = v;
    }
    double c = ceil(m * CH_PEAK_MARGIN);
    if (c < CH_MIN_GB) c = CH_MIN_GB;
    if (c > CH_MAX_GB) c = CH_MAX_GB;
    *out = pv_float(a, c);
    return CP_OK;
}

/* --------------------------------------------------------------------- closeup_fibers.realign_target / stage_resources */

/* fibre_framed(layout): the ribbon_layout.json beside the close-up context, or above it, says the fibre frame was measured */
static int cp_ch_fibre_framed(Cp *cp, const char *layout, int *framed)
{
    Arena_T a = cp->arena;
    char *parent = cp_strdup(a, layout), *cut = strrchr(parent, CP_SEP);
    if (cut && cut > parent && !(cut == parent + 2 && parent[1] == ':')) *cut = 0;
    else if (cut) cut[1] = 0;
    else parent = cp_strdup(a, ".");
    const char *folders[2] = {layout, parent};
    *framed = 0;
    for (int i = 0; i < 2; i++) {
        char *p = cp_pj(a, folders[i], "ribbon_layout.json");
        if (!cp_is_file(p)) continue;                                 /* OSError */
        Pv *doc = cp_read_json(cp, p);
        if (!doc) { cp->error[0] = 0; continue; }                      /* ValueError */
        if (doc->kind != PV_DICT) return cp_fail(cp, "AttributeError: '%s' object has no attribute 'get'", cp_ch_type(doc));
        const Pv *frame = pv_get(doc, "fibre_frame");
        if (!cp_lb_truthy(frame)) { *framed = 0; return CP_OK; }
        if (frame->kind != PV_DICT) return cp_fail(cp, "AttributeError: '%s' object has no attribute 'get'", cp_ch_type(frame));
        const Pv *st = pv_get(frame, "state");
        *framed = cp_lb_truthy(pv_get(frame, "measured")) || (st && st->kind == PV_STR && !strcmp(st->s, "measured"));
        return CP_OK;
    }
    return CP_OK;
}

/* whole_region_request(req): req['rect'] == [0, 0, *req['page_box'][2:]] */
static int cp_ch_whole(Cp *cp, const Pv *req, int *whole)
{
    const Pv *rect = NULL, *box = NULL;
    int rc = cp_ch_need(cp, req, "rect", &rect);
    if (!rc) rc = cp_ch_need(cp, req, "page_box", &box);
    if (rc) return rc;
    *whole = 0;
    if (rect->kind != PV_LIST || box->kind != PV_LIST) return CP_OK;
    size_t want = 2 + (box->n > 2 ? box->n - 2 : 0);
    if (rect->n != want) return CP_OK;
    Arena_T a = cp->arena;
    if (!pv_equal(rect->items[0], pv_int(a, 0)) || !pv_equal(rect->items[1], pv_int(a, 0))) return CP_OK;
    for (size_t i = 2; i < want; i++) if (!pv_equal(rect->items[i], box->items[i])) return CP_OK;
    *whole = 1;
    return CP_OK;
}

/* realign_target(cu, req, config, folder): 'strip' or 'fibres', decided once and kept in <folder>/target.json */
static int cp_ch_realign_target(CpAc *ac, const Pv *req, const Pv *config, const char *folder, int *strip)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    char *path = cp_pj(a, folder, "target.json");
    if (cp_is_file(path)) {
        Pv *t = cp_read_json(cp, path);
        if (!t) return cp_ch_wrap(cp, "ValueError");
        const Pv *v = NULL;
        int rc = cp_ch_need(cp, t, "target", &v);
        if (rc) return rc;
        *strip = v->kind == PV_STR && !strcmp(v->s, "strip");
        return CP_OK;
    }
    const Pv *lay = NULL;
    int rc = cp_ch_need(cp, config, "layout", &lay);
    if (rc) return rc;
    if (lay->kind != PV_STR) return cp_fail(cp, "TypeError: unsupported operand type(s) for /: 'WindowsPath' and '%s'", cp_ch_type(lay));
    char *layout = cp_pj(a, ac->root, lay->s);
    int framed = 0, whole = 0;
    rc = cp_ch_fibre_framed(cp, layout, &framed);
    if (!rc && framed) rc = cp_ch_whole(cp, req, &whole);
    if (rc) return rc;
    *strip = framed && !whole;
    return cp_write_json_atomic(cp, path, cp_kw(a, "target", pv_str(a, *strip ? "strip" : "fibres"), "layout", pv_str(a, layout), NULL), 1, 1);
}

/* stage_resources(cu, cid, req, step, resources): a measured-frame field stage only reads metadata (no GPU, 1 GB) */
static int cp_ch_stage_resources(CpAc *ac, const Pv *req, const char *step, Pv **res)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    *res = cp_ac_copy(a, *res);
    int final = !strcmp(step, "fiber_final_field");
    if (strcmp(step, "fiber_field") && !final) return CP_OK;
    Pv *light = cp_kw(a, "mem_gb", pv_int(a, 1), "threads", pv_int(a, 1), "gpu", pv_str(a, "none"), NULL);
    if (final && cp_is_file(cp_pj(a, cp_pj(a, ac->outc, "fiber_final"), "recovery.json"))) {
        for (size_t i = 0; i < light->n; i++) pv_set(a, *res, light->keys[i], light->items[i]);
        return CP_OK;
    }
    char *path = cp_pj(a, ac->outc, "closeup_config.json");
    Pv *config = NULL;
    if (cp_is_file(path)) {
        config = cp_read_json(cp, path);
        if (!config) return cp_ch_wrap(cp, "ValueError");
    } else {
        const Pv *sheet = NULL;
        int rc = cp_ch_need(cp, req, "sheet", &sheet);
        if (!rc) rc = cp_ch_context(ac, sheet, &config);
        if (rc) return rc;
    }
    if (config->kind != PV_DICT) return cp_fail(cp, "AttributeError: '%s' object has no attribute 'get'", cp_ch_type(config));
    if (!cp_lb_truthy(pv_get(config, "layout"))) return CP_OK;
    int strip = 0;
    int rc = cp_ch_realign_target(ac, req, config, cp_pj(a, ac->outc, final ? "fiber_final" : "fiber"), &strip);
    if (rc) return rc;
    if (strip) for (size_t i = 0; i < light->n; i++) pv_set(a, *res, light->keys[i], light->items[i]);
    return CP_OK;
}

/* ------------------------------------------------------------------------- closeup_render_memory / render_job_resources */

/* closeup_render_memory.bucket(v): the next power of two at or above max(1, v) */
static long long cp_ch_bucket(long long v)
{
    unsigned long long u = v < 1 ? 1 : (unsigned long long)v, b = 1;
    while (b < u) b <<= 1;
    return (long long)b;
}

static long long cp_ch_floordiv(long long x, long long d)
{
    long long q = x / d;
    if ((x % d) && ((x < 0) != (d < 0))) q--;
    return q;
}

/* closeup_render_memory.surface_size(path): the XYZ / UV extents of a UV-carrying VESMESH1, scanned in bands */
static int cp_ch_surface_size(Cp *cp, const char *path, Pv **out)
{
    Arena_T a = cp->arena;
    long long size0 = 0, mt0 = 0, size1 = 0, mt1 = 0;
    if (cp_stamp(path, &size0, &mt0)) return cp_fail(cp, "FileNotFoundError: [Errno 2] No such file or directory: %s", cp_repr_str(a, path));
    FILE *fp = fopen(path, "rb");
    if (!fp) return cp_fail(cp, "OSError: cannot open %s", path);
    unsigned char h[64];
    if (fread(h, 1, 64, fp) != 64) { fclose(fp); return cp_fail(cp, "error: unpack requires a buffer of 64 bytes"); }
    uint32_t version, endian, flags, header;
    uint64_t nv, nf, xo, uo, fo;
    memcpy(&version, h + 8, 4); memcpy(&endian, h + 12, 4); memcpy(&flags, h + 16, 4); memcpy(&header, h + 20, 4);
    memcpy(&nv, h + 24, 8); memcpy(&nf, h + 32, 8); memcpy(&xo, h + 40, 8); memcpy(&uo, h + 48, 8); memcpy(&fo, h + 56, 8);
    uint64_t uvb = (flags & 2) ? 16 : 8;
    if (memcmp(h, "VESMESH1", 8) || version != 1 || endian != 0x01020304u || header != 64 || (flags != 1 && flags != 3) ||
        !nv || xo != 64 || uo != 64 + 12 * nv || fo != uo + uvb * nv || (uint64_t)size0 != fo + 12 * nf) {
        fclose(fp);
        return cp_fail(cp, "ValueError: Render memory sizing requires a complete UV-carrying VESMESH1");
    }
    double lo[3] = {INFINITY, INFINITY, INFINITY}, hi[3] = {-INFINITY, -INFINITY, -INFINITY}, umax[2] = {0, 0};
    const size_t band = 65536;
    float *xyz = malloc(band * 3 * sizeof(float));
    void *uv = malloc(band * (size_t)uvb);
    int rc = CP_OK;
    if (!xyz || !uv) rc = cp_fail(cp, "MemoryError: render memory sizing");
    for (uint64_t start = 0; !rc && start < nv; start += band) {
        size_t k = (size_t)(nv - start < band ? nv - start : band);
        if (cp_seek64(fp, (long long)(xo + 12 * start)) || fread(xyz, 12, k, fp) != k ||
            cp_seek64(fp, (long long)(uo + uvb * start)) || fread(uv, (size_t)uvb, k, fp) != k) {
            rc = cp_fail(cp, "OSError: short read of %s", path);
            break;
        }
        double blo[3] = {INFINITY, INFINITY, INFINITY}, bhi[3] = {-INFINITY, -INFINITY, -INFINITY}, bu[2] = {-INFINITY, -INFINITY};
        int finite = 1;
        for (size_t i = 0; i < k && finite; i++) {
            for (int c = 0; c < 3; c++) {
                double v = xyz[i * 3 + c];
                if (!isfinite(v)) { finite = 0; break; }
                if (v < blo[c]) blo[c] = v;
                if (v > bhi[c]) bhi[c] = v;
            }
            for (int c = 0; c < 2 && finite; c++) {
                double v = (flags & 2) ? ((const double *)uv)[i * 2 + c] : ((const float *)uv)[i * 2 + c];
                if (!isfinite(v)) { finite = 0; break; }
                if (v > bu[c]) bu[c] = v;
            }
        }
        if (!finite) { rc = cp_fail(cp, "ValueError: Render memory sizing found nonfinite mesh coordinates"); break; }
        for (int c = 0; c < 3; c++) { if (blo[c] < lo[c]) lo[c] = blo[c]; if (bhi[c] > hi[c]) hi[c] = bhi[c]; }
        for (int c = 0; c < 2; c++) if (bu[c] > umax[c]) umax[c] = bu[c];
    }
    free(xyz);
    free(uv);
    fclose(fp);
    if (rc) return rc;
    if (cp_stamp(path, &size1, &mt1) || size1 != size0 || mt1 != mt0)
        return cp_fail(cp, "ValueError: The final surface changed during render memory sizing");
    long long first[3], last[3], chunks = 1;
    for (int c = 0; c < 3; c++) {
        first[c] = cp_ch_floordiv((long long)floor(lo[c] - CH_RAW_PAD) - 1, CH_CHUNK);
        last[c] = cp_ch_floordiv((long long)ceil(hi[c] + CH_RAW_PAD) + 1, CH_CHUNK);
        chunks *= last[c] - first[c] + 1;
    }
    long long width = (long long)ceil(umax[0]) + CH_RASTER_MARGIN, height = (long long)ceil(umax[1]) + CH_RASTER_MARGIN;
    Pv *lol = pv_list(a), *hil = pv_list(a);
    for (int c = 0; c < 3; c++) { pv_append(a, lol, pv_float(a, lo[c])); pv_append(a, hil, pv_float(a, hi[c])); }
    long long hw[2] = {height, width};
    *out = cp_kw(a, "path", pv_str(a, cp_resolve(a, path)), "bytes", pv_int(a, size0), "mtime_ns", pv_int(a, mt0),
                 "vertices", pv_int(a, (long long)nv), "faces", pv_int(a, (long long)nf), "xyz_min_zyx", lol, "xyz_max_zyx", hil,
                 "raster_shape_hw", pv_ints(a, hw, 2), "raster_pixels", pv_int(a, width * height),
                 "raw_chunk_first_zyx", pv_ints(a, first, 3), "raw_chunk_last_zyx", pv_ints(a, last, 3),
                 "raw_table_chunks", pv_int(a, chunks), "raw_table_bytes", pv_int(a, chunks * CH_CHUNK * CH_CHUNK * CH_CHUNK),
                 "raw_extent_policy", pv_str(a, "complete padded bounding box, including missing and outside-volume chunks"), NULL);
    return CP_OK;
}

/* render_memory_gb(rect): 28 GiB plus 80 bytes per selected pixel; *pixels the selected pixels */
static int cp_ch_rect_pixels(Cp *cp, const Pv *rect, long long *pixels)
{
    *pixels = 0;
    if (!cp_lb_truthy(rect)) return CP_OK;
    if (rect->kind != PV_LIST || rect->n < 4) return cp_fail(cp, "IndexError: list index out of range");
    for (int i = 0; i < 4; i++)
        if (rect->items[i]->kind != PV_INT) return cp_fail(cp, "TypeError: a close-up box with non-integer corners");
    long long w = rect->items[2]->i - rect->items[0]->i, h = rect->items[3]->i - rect->items[1]->i;
    *pixels = (w > 0 ? w : 0) * (h > 0 ? h : 0);
    return CP_OK;
}

/* python's format(float(x), 'g') */
static char *cp_ch_g(Arena_T a, double x)
{
    char b[64];
    snprintf(b, sizeof b, "%g", x);
    return cp_strdup(a, b);
}

/* closeup_render_memory.plan(size, sheet, engine, threads, fallback_gb, cache_gb) */
static Pv *cp_ch_plan(Arena_T a, const Pv *size, const char *sheet, const char *engine, long long threads, long long fallback_gb,
                      double cache_gb)
{
    char key[17];
    if (strlen(engine) == 64) { memcpy(key, engine, 16); key[16] = 0; }
    else {
        VesSha256 sh;
        char hex[65];
        VesSha256_init(&sh);
        VesSha256_update(&sh, engine, strlen(engine));
        VesSha256_hex(&sh, hex);
        memcpy(key, hex, 16);
        key[16] = 0;
    }
    char *prefix = cp_ff_fmt(a, "closeup:render:size-v1:%s:engine-%s:threads-%lld:cache-%s", sheet, key, threads, cp_ch_g(a, cache_gb));
    if (!size)
        return cp_kw(a, "schema", pv_str(a, "closeup-render-memory-v1"), "complete", pv_bool(a, 0), "mem_gb", pv_float(a, (double)fallback_gb),
                     "mem_key", pv_str(a, cp_ff_fmt(a, "%s:pending", prefix)),
                     "reason", pv_str(a, "Final surface is pending; resize before render dependency completes"), NULL);
    long long raw = pv_get(size, "raw_table_bytes")->i, pixels = pv_get(size, "raster_pixels")->i;
    long long nv = pv_get(size, "vertices")->i, nf = pv_get(size, "faces")->i;
    double model = 3 + (double)(raw + 192 * pixels + 128 * nv + 128 * nf) / CH_GIB;
    double claim = ceil(1.1 * model);
    char *key2 = cp_ff_fmt(a, "%s:raw-%lld:pixels-%lld:verts-%lld:faces-%lld", prefix, cp_ch_bucket(raw), cp_ch_bucket(pixels),
                           cp_ch_bucket(nv), cp_ch_bucket(nf));
    return cp_kw(a, "schema", pv_str(a, "closeup-render-memory-v1"), "complete", pv_bool(a, 1), "mem_gb", pv_float(a, claim),
                 "mem_key", pv_str(a, key2), "surface", (Pv *)size, "fallback_gb", pv_float(a, (double)fallback_gb),
                 "native_working_estimate_gb", pv_float(a, model), "estimate_margin", pv_float(a, 1.1),
                 "coefficients", cp_kw(a, "base_gb", pv_int(a, 3), "raw_bytes_per_voxel", pv_int(a, 1), "raster_bytes_per_pixel", pv_int(a, 192),
                                       "bytes_per_vertex", pv_int(a, 128), "bytes_per_face", pv_int(a, 128), NULL), NULL);
}

/* measured_memory(res, step, sheet, tolerance='low', max_gb=None) */
static Pv *cp_ch_measured(Arena_T a, const Pv *res, const char *step, const char *sheet, const Pv *max_gb)
{
    Pv *r = cp_ac_copy(a, res), *slots = pv_list(a);
    const Pv *old = pv_get(res, "slots");
    if (cp_lb_truthy(old) && old->kind == PV_LIST) for (size_t i = 0; i < old->n; i++) pv_append(a, slots, old->items[i]);
    pv_set(a, r, "slots", slots);
    pv_set(a, r, "mem_mode", pv_str(a, "auto"));
    pv_set(a, r, "mem_key", pv_str(a, cp_ff_fmt(a, "closeup:%s:%s", step, sheet)));
    pv_set(a, r, "mem_tolerance", pv_str(a, "low"));
    pv_set(a, r, "mem_max_gb", pv_float(a, max_gb ? pv_num(max_gb) : (double)CH_MAX_GB));
    return r;
}

/* render_job_resources(cid, req, resources): sized by the final surface's RAW box and raster once it exists */
static int cp_ch_render_resources(CpAc *ac, const Pv *req, const Pv *res, Pv **out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    char *summary_path = cp_pj(a, ac->outc, cp_ff_fmt(a, "%s_closeup_summary.json", ac->cid));
    char *cfg_path = cp_pj(a, ac->outc, "closeup_config.json");
    Pv *cfg = pv_dict(a);
    if (cp_is_file(cfg_path) && !(cfg = cp_read_json(cp, cfg_path))) return cp_ch_wrap(cp, "ValueError");
    const Pv *fiber = pv_get(req, "fiber"), *repair = pv_get(req, "repair"), *tools = NULL;
    if (cp_lb_truthy(fiber)) tools = pv_get(fiber, "tools");
    if (!cp_lb_truthy(tools) && cp_lb_truthy(repair)) tools = pv_get(repair, "tools");
    const Pv *eng = NULL;
    if (cp_lb_truthy(tools)) { eng = pv_get(tools, "fiber_closeup"); if (!cp_lb_truthy(eng)) eng = pv_get(tools, "ink_closeup"); }
    const Pv *e = NULL;
    if (cp_lb_truthy(eng)) { e = pv_get(eng, "sha256"); if (!cp_lb_truthy(e)) e = pv_get(eng, "path"); }
    if (!cp_lb_truthy(e) && cfg->kind == PV_DICT) e = pv_get(cfg, "ink_closeup");
    char *engine = cp_lb_truthy(e) ? cp_ch_str(a, e) : cp_strdup(a, "unknown");
    Pv *size = NULL;
    if (cp_is_file(summary_path)) {
        Pv *summary = cp_read_json(cp, summary_path);
        if (!summary) return cp_ch_wrap(cp, "ValueError");
        const Pv *dir = NULL, *stem = NULL;
        int rc = cp_ch_need(cp, summary, "final_dir", &dir);
        if (!rc) rc = cp_ch_need(cp, summary, "final_stem", &stem);
        if (rc) return rc;
        char *surface = cp_pj(a, cp_ch_str(a, dir), cp_ff_fmt(a, "%s_surface.vmesh", cp_ch_str(a, stem)));
        if (cp_exists(surface) && (rc = cp_ch_surface_size(cp, surface, &size))) return rc;
    }
    const Pv *sheet = NULL, *rect = NULL, *threads = NULL;
    int rc = cp_ch_need(cp, req, "sheet", &sheet);
    if (!rc) rc = cp_ch_need(cp, res, "threads", &threads);
    if (!rc) rc = cp_ch_need(cp, req, "rect", &rect);
    long long pixels = 0;
    if (!rc) rc = cp_ch_rect_pixels(cp, rect, &pixels);
    if (rc) return rc;
    long long fallback = 28 + (pixels * 80 + (1LL << 30) - 1) / (1LL << 30);
    const Pv *render = cfg->kind == PV_DICT ? pv_get(cfg, "render") : NULL, *cache = NULL;
    if (cp_lb_truthy(render)) cache = pv_get(render, "cache_gb");
    else cache = pv_int(a, 24);                                         /* DEFAULT_RENDER's cache_gb */
    double cache_gb = cache ? pv_num(cache) : 24.0;
    char *sheet_s = cp_ch_str(a, sheet);
    Pv *plan = cp_ch_plan(a, size, sheet_s, engine, (long long)pv_num(threads), fallback, cache_gb);
    if (!size) {
        const Pv *k = pv_get(plan, "mem_key");
        pv_set(a, plan, "mem_key", pv_str(a, cp_ff_fmt(a, "%s:selected-pixels-%lld", k->s, cp_ch_bucket(pixels))));
    }
    if ((rc = cp_write_json_atomic(cp, cp_pj(a, ac->outc, "render_memory_plan.json"), plan, 1, 1))) return rc;
    const Pv *ceiling = pv_get(res, "mem_max_gb");
    if (!ceiling) ceiling = pv_int(a, CH_MAX_GB);
    if (cp_lb_truthy(pv_get(plan, "complete")) && pv_num(ceiling) == (double)CH_MAX_GB && pv_num(pv_get(plan, "mem_gb")) > pv_num(ceiling))
        ceiling = pv_get(plan, "mem_gb");
    Pv *r = cp_ch_measured(a, res, "render", sheet_s, ceiling);
    pv_set(a, r, "mem_gb", (Pv *)pv_get(plan, "mem_gb"));
    pv_set(a, r, "mem_key", (Pv *)pv_get(plan, "mem_key"));
    *out = r;
    return CP_OK;
}

/* ------------------------------------------------------------------------------------------------- submit_chain */

/* the cancels of a failed post: "<id>: <error>" for each one refused */
static Pv *cp_ch_cancel(CpAc *ac, const Pv *jobs)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    Pv *errors = pv_list(a);
    for (size_t i = 0; jobs && i < jobs->n; i++) {
        char *jid = cp_ch_str(a, jobs->items[i]), *reason = NULL, *resp = NULL;
        int code = 0;
        if (cp_http_full(cp, "POST", cp_ff_fmt(a, "/api/jobs/%s/cancel", jid), "{}", 30, &code, &reason, &resp))
            pv_append(a, errors, pv_str(a, cp_ff_fmt(a, "%s: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>", jid)));
        else if (code < 200 || code >= 300)
            pv_append(a, errors, pv_str(a, cp_ff_fmt(a, "%s: HTTP Error %d: %s", jid, code, reason ? reason : "")));
    }
    return errors;
}

/* post(spec): the job's id, or the error urllib / json / the lookup raise */
static int cp_ch_post(CpAc *ac, const Pv *spec, Pv **id)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    int st = 0;
    char *reason = NULL, *resp = NULL;
    if (cp_http_full(cp, "POST", "/api/jobs", cp_lb_dumps(a, spec), 60, &st, &reason, &resp))
        return cp_fail(cp, "URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>");
    if (st < 200 || st >= 300) return cp_fail(cp, "HTTPError: HTTP Error %d: %s", st, reason ? reason : "");
    const char *err = NULL;
    Pv *r = cp_lb_json(cp, resp ? resp : "", &err);
    if (!r) return cp_fail(cp, "JSONDecodeError: %s", err ? err : "Expecting value: line 1 column 1 (char 0)");
    const Pv *v = r->kind == PV_DICT ? pv_get(r, "id") : NULL;
    if (!v) return r->kind == PV_DICT ? cp_ch_key_error(cp, "id") : cp_fail(cp, "TypeError: the job service's answer is not an object");
    *id = (Pv *)v;
    return CP_OK;
}

/* a native completed-alignment policy: its release checks and job amendments stay in Python (CP_REFUSED) */
static int cp_ch_refuse_native(CpAc *ac, const Pv *req)
{
    const Pv *fiber = pv_get(req, "fiber");
    if (cp_lb_truthy(fiber)) {
        if (fiber->kind != PV_DICT) return cp_ac_unsupported(ac, "the request", "a fiber record that is not an object");
        const Pv *pol = pv_get(fiber, "native_completed_alignment");
        if (pol && pol->kind != PV_NONE) return cp_ac_unsupported(ac, "the request", "a native completed-alignment policy");
    }
    return CP_OK;
}

/* submit_chain(cid, req, hold_stage, start, attempt): ac->jobs the posted jobs {step: id}, or the error */
static int cp_ch_submit(CpAc *ac, const Pv *req, const Pv *startv, const Pv *attv, int hold_stage)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    const char *me = cp_bf_str(ac->job, "me");
    if (!me) return cp_fail(cp, "TypeError: the chain job names no closeup_splice.py (me)");
    const CpChStep *chain[CH_MAX_STEPS];
    size_t n = 0;
    int rc = cp_ch_steps(cp, req, chain, &n);
    if (rc) return rc;
    size_t from = 0;
    if (cp_lb_truthy(startv)) {
        if (startv->kind != PV_STR) return cp_fail(cp, "ValueError: %s is not in list", pv_text(a, startv, 0));
        while (from < n && strcmp(chain[from]->step, startv->s)) from++;
        if (from == n) return cp_fail(cp, "ValueError: %s is not in list", cp_repr_str(a, startv->s));
    }
    char attempt[33];
    if (cp_lb_truthy(attv)) snprintf(attempt, sizeof attempt, "%s", cp_ch_str(a, attv));
    else { cp_uuid_hex(attempt); attempt[10] = 0; }
    const Pv *opv = pv_get(req, "operation");
    const char *op = opv && opv->kind == PV_STR ? opv->s : "closeup";
    static const char *const labels[7][2] = {{"closeup", "Close-up"}, {"repair", "Quadribbon repair"}, {"assembly", "Assembly repair"},
                                             {"depth-restore", "Restore masked coverage"}, {"align", "Align fibers"},
                                             {"align-closeup", "Align fibers + close-up"}, {"snap", "Snapped close-up"}};
    const char *label = NULL;
    if (cp_lb_truthy(pv_get(req, "merge_before_alignment"))) label = "Merge patches + align fibers";
    for (int i = 0; i < 7 && !label; i++) if (!strcmp(op, labels[i][0])) label = labels[i][1];
    if (!label) return cp_fail(cp, "KeyError: %s", cp_repr_str(a, op));
    Pv *jobs = pv_dict(a), *after = pv_list(a);
    for (size_t k = from; k < n; k++) {
        const CpChStep *s = chain[k];
        const int ink_ctl = !strcmp(s->step, "ink");                 /* v19: the ink step is its child's controller */
        if (ink_ctl) s = &CH_INK_CONTROLLER;
        Pv *res = cp_ch_res(a, s);
        if ((rc = cp_ch_stage_resources(ac, req, s->step, &res))) return rc;
        if (!strcmp(s->step, "render")) {
            Pv *r2 = NULL;
            if ((rc = cp_ch_render_resources(ac, req, res, &r2))) return rc;
            res = r2;
        } else if (!strcmp(s->step, "closeup")) {
            const Pv *sheet = NULL;
            Pv *ctx = NULL, *gb = NULL;
            rc = cp_ch_need(cp, req, "sheet", &sheet);
            if (!rc) rc = cp_ch_context(ac, sheet, &ctx);
            if (!rc) rc = cp_ch_claim_gb(ac, cp_ch_str(a, sheet), ctx, &gb);
            if (rc && !cp_ch_passable(cp->error)) return rc;          /* RuntimeError (resolve), AttributeError, ...: raised */
            if (rc) { cp->error[0] = 0; rc = CP_OK; }                   /* the whole-read claim */
            else pv_set(a, res, "mem_gb", gb);
        }
        const Pv *line = NULL, *rect = NULL, *sheet = NULL;
        if ((rc = cp_ch_need(cp, req, "line", &line)) || (rc = cp_ch_need(cp, req, "rect", &rect))) return rc;
        char *name = cp_ff_fmt(a, "[%s %s] %s: %s box %s", label, ac->cid, s->step, cp_ch_str(a, line), cp_ch_str(a, rect));
        Pv *argv = pv_list(a);
        pv_append(a, argv, pv_str(a, ac->py));
        pv_append(a, argv, pv_str(a, "-u"));
        pv_append(a, argv, pv_str(a, me));
        pv_append(a, argv, pv_str(a, s->step));
        pv_append(a, argv, pv_str(a, ac->cid));
        Pv *tags = pv_list(a);
        pv_append(a, tags, pv_str(a, "closeup"));
        pv_append(a, tags, pv_str(a, ac->cid));
        pv_append(a, tags, pv_str(a, s->step));
        Pv *env = pv_dict(a);
        if (s->ink_env) pv_set(a, env, "RV2A_GPU_FRACTION", pv_str(a, "0"));
        Pv *resources = NULL;
        if (!strcmp(s->step, "render")) resources = cp_ac_copy(a, res);
        else {
            if ((rc = cp_ch_need(cp, req, "sheet", &sheet))) return rc;
            resources = cp_ch_measured(a, res, ink_ctl ? "ink_controller" : s->step, cp_ch_str(a, sheet), NULL);
        }
        if (!strcmp(s->step, "fiber_seed")) {                          /* job_resources: fiber_seed's 12 GB floor */
            const Pv *mn = pv_get(resources, "mem_min_gb");
            double m = mn ? pv_num(mn) : 0;
            pv_set(a, resources, "mem_min_gb", m > 12 ? (Pv *)mn : pv_int(a, 12));   /* max(12, x): 12 when equal */
        }
        /* v16-v18 put "offload": true last on the ink step (closeup-ink-offload, so the orchestrator could run it on
           another machine). v19 drops it: the ink step is a controller that runs here, and its child job is what the
           orchestrator places, by capacity. */
        Pv *after_copy = pv_list(a);
        for (size_t i = 0; i < after->n; i++) pv_append(a, after_copy, after->items[i]);
        Pv *spec = cp_kw(a, "name", pv_str(a, name), "owner", pv_str(a, "annotator"), "argv", argv, "cwd", pv_str(a, ac->root),
                         "mem_cap", pv_bool(a, 0), "priority", pv_int(a, 9), "after", after_copy, "tags", tags, "env", env,
                         "resources", resources, "submit_key", pv_str(a, cp_ff_fmt(a, "annotator:closeup:%s:%s:%s", ac->cid, attempt, s->step)),
                         "hold", pv_bool(a, hold_stage && !strcmp(s->step, "stage")), NULL);
        Pv *id = NULL;
        if ((rc = cp_ch_post(ac, spec, &id))) {
            /* the post's error set aside: the cancels and the state write (its history hook reads JSON) run clean, as
               they do in Python before the raise -- cp_fail keeps the first error, so a stale one would stop the hook */
            char err[sizeof cp->error];
            snprintf(err, sizeof err, "%s", cp->error);
            cp->error[0] = 0;
            Pv *errors = cp_ch_cancel(ac, jobs);
            int src = cp_ac_state(ac, cp_kw(a, "cancel_errors", errors, NULL));
            if (src) return src;
            return cp_fail(cp, "%s", err);
        }
        pv_set(a, jobs, s->step, id);
        if ((rc = cp_ac_state(ac, cp_kw(a, "jobs", jobs, "attempt", pv_str(a, attempt), NULL)))) return rc;
        after = pv_list(a);
        pv_append(a, after, id);
    }
    ac->jobs = jobs;
    return CP_OK;
}

/* op chain: submit_chain itself */
static int cp_cmd_chain(CpAc *ac)
{
    const Pv *req = pv_get(ac->job, "req");
    if (!req || req->kind != PV_DICT) return cp_fail(ac->cp, "TypeError: the chain job carries no request");
    ac->req = (Pv *)req;
    int rc = cp_ch_refuse_native(ac, req);
    if (rc) return rc;
    return cp_ch_submit(ac, req, pv_get(ac->job, "start"), pv_get(ac->job, "attempt"), cp_lb_truthy(pv_get(ac->job, "hold_stage")));
}

/* ------------------------------------------------------------------------------------------------------ cmd_retry */

/* closeup_fibers.retry_start(cu, cid, req, step): a legacy failed nonlinear reframe rebuilds the map when it now uses the
 * measured strip frame (its target decided -- and kept in fiber/target.json -- here when it is not yet) */
static int cp_ch_retry_start(CpAc *ac, const Pv *req, const char *step, const char **out)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    *out = step;
    if (strcmp(step, "fiber_reframe")) return CP_OK;
    char *config = cp_pj(a, ac->outc, "closeup_config.json"), *fiber = cp_pj(a, ac->outc, "fiber");
    if (!cp_exists(config)) return CP_OK;
    Pv *cfg = cp_read_json(cp, config);
    if (!cfg) return cp_ch_wrap(cp, "ValueError");
    int strip = 0, rc = cp_ch_realign_target(ac, req, cfg, fiber, &strip);
    if (rc) return rc;
    if (strip && !cp_exists(cp_pj(a, cp_pj(a, fiber, "aligned"), "strip_turn.json"))) *out = "fiber_align";
    return CP_OK;
}

/* the job service's record of one job: GET /api/jobs/<id> ({"job": ...} or the job itself); *gone on a 404 */
static int cp_ch_get_job(CpAc *ac, const Pv *jid, const Pv **job, int *gone)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    int st = 0;
    char *reason = NULL, *resp = NULL;
    *gone = 0;
    if (cp_http_full(cp, "GET", cp_ff_fmt(a, "/api/jobs/%s", cp_ch_str(a, jid)), NULL, 30, &st, &reason, &resp))
        return cp_fail(cp, "URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>");
    if (st == 404) { *gone = 1; return CP_OK; }
    if (st < 200 || st >= 300) return cp_fail(cp, "HTTPError: HTTP Error %d: %s", st, reason ? reason : "");
    const char *err = NULL;
    Pv *j = cp_lb_json(cp, resp ? resp : "", &err);
    if (!j) return cp_fail(cp, "JSONDecodeError: %s", err ? err : "Expecting value: line 1 column 1 (char 0)");
    const Pv *inner = j->kind == PV_DICT ? pv_get(j, "job") : NULL;
    *job = inner ? inner : j;
    return CP_OK;
}

static int cp_ch_state_is(const Pv *j, const char *const *names, size_t n)
{
    const Pv *st = pv_get(j, "state");
    for (size_t i = 0; st && st->kind == PV_STR && i < n; i++) if (!strcmp(st->s, names[i])) return 1;
    return 0;
}

/* cmd_retry under <cdir>/retry.lock */
static int cp_ch_retry_locked(CpAc *ac)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    char *sp = cp_pj(a, ac->cdir, "state.json"), *rp = cp_pj(a, ac->cdir, "request.json");
    if (!cp_is_file(sp)) return cp_fail(cp, "FileNotFoundError: [Errno 2] No such file or directory: %s", cp_repr_str(a, sp));
    Pv *s = cp_read_json(cp, sp);
    if (!s) return cp_ch_wrap(cp, "ValueError");
    if (s->kind != PV_DICT) return cp_fail(cp, "AttributeError: '%s' object has no attribute 'get'", cp_ch_type(s));
    static const char *const done[5] = {"accepted", "accepting", "discarded", "discarding", "staged"};
    if (cp_exists(cp_pj(a, ac->cdir, "accept.json")) || cp_ch_state_is(s, done, 5))
        return cp_fail(cp, "ValueError: Only interrupted close-ups can be resumed; regenerate a completed result instead.");
    const Pv *jv = pv_get(s, "jobs");
    if (jv && jv->kind != PV_DICT) return cp_fail(cp, "AttributeError: '%s' object has no attribute 'values'", cp_ch_type(jv));
    Pv *jobs = pv_list(a);
    int rc = CP_OK;
    for (size_t i = 0; jv && i < jv->n; i++) {
        const Pv *j = NULL;
        int gone = 0;
        if ((rc = cp_ch_get_job(ac, jv->items[i], &j, &gone))) return rc;
        if (!gone) pv_append(a, jobs, (Pv *)j);   /* a 404: the orchestrator archives ended jobs; the markers say where to resume */
    }
    static const char *const running[1] = {"running"}, *const ended[3] = {"failed", "cancelled", "blocked"},
                             *const waiting[2] = {"queued", "held"};
    for (size_t i = 0; i < jobs->n; i++)
        if (cp_ch_state_is(jobs->items[i], running, 1))
            return cp_fail(cp, "ValueError: A worker is still running. Wait for it to finish before resuming.");
    int any_ended = 0;
    for (size_t i = 0; i < jobs->n; i++) any_ended |= cp_ch_state_is(jobs->items[i], ended, 3);
    const Pv *stv = pv_get(s, "state");
    if (jobs->n && !any_ended && !(stv && stv->kind == PV_STR && !strcmp(stv->s, "failed")))
        return cp_fail(cp, "ValueError: This close-up is already queued.");
    for (size_t i = 0; i < jobs->n; i++) {                       /* blocked has ended (its dependency failed): left */
        if (!cp_ch_state_is(jobs->items[i], waiting, 2)) continue;
        const Pv *id = NULL;
        if ((rc = cp_ch_need(cp, jobs->items[i], "id", &id))) return rc;
        int code = 0;
        char *reason = NULL, *resp = NULL;
        if (cp_http_full(cp, "POST", cp_ff_fmt(a, "/api/jobs/%s/cancel", cp_ch_str(a, id)), "{}", 30, &code, &reason, &resp))
            return cp_fail(cp, "URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>");
        if (code < 200 || code >= 300) return cp_fail(cp, "HTTPError: HTTP Error %d: %s", code, reason ? reason : "");
    }
    char name[33];
    cp_uuid_hex(name);
    if ((rc = cp_write_json_atomic(cp, cp_pj(a, cp_pj(a, ac->cdir, "attempts"), cp_ff_fmt(a, "%s.json", name)), s, 1, 1))) return rc;
    if (!cp_is_file(rp)) return cp_fail(cp, "FileNotFoundError: [Errno 2] No such file or directory: %s", cp_repr_str(a, rp));
    Pv *req = cp_read_json(cp, rp);
    if (!req) return cp_ch_wrap(cp, "ValueError");
    if (req->kind != PV_DICT) return cp_fail(cp, "AttributeError: '%s' object has no attribute 'get'", cp_ch_type(req));
    ac->req = req;
    const CpChStep *chain[CH_MAX_STEPS];
    size_t n = 0;
    if ((rc = cp_ch_steps(cp, req, chain, &n))) return rc;
    const Pv *fv = pv_get(s, "failed_step");
    const char *failed = NULL;
    for (size_t i = 0; fv && fv->kind == PV_STR && i < n && !failed; i++) if (!strcmp(chain[i]->step, fv->s)) failed = chain[i]->step;
    for (size_t i = 0; !failed && i < n; i++)
        if (!cp_exists(cp_pj(a, ac->cdir, cp_ff_fmt(a, "%s.done.json", chain[i]->step)))) failed = chain[i]->step;
    if (!failed) failed = "stage";
    const char *start = NULL;
    if ((rc = cp_ch_retry_start(ac, req, failed, &start))) return rc;
    Pv *reset = cp_kw(a, "state", pv_str(a, "requested"), "cancel_requested", pv_bool(a, 0), "cancel_errors", pv_list(a),
                      "error", pv_none(a), "failed_step", pv_none(a), "jobs", pv_dict(a), NULL);
    if ((rc = cp_ac_state(ac, reset))) return rc;
    if ((rc = cp_ch_submit(ac, req, pv_str(a, start), NULL, 0))) {
        /* set_state(cid, state='failed', failed_step=failed, error=str(exc)), then the raise: str(exc) is the text after
           the kind ("KeyError: 'id'" -> "'id'") */
        char err[sizeof cp->error];
        snprintf(err, sizeof err, "%s", cp->error);
        cp->error[0] = 0;
        const char *msg = strstr(err, ": ");
        msg = msg ? msg + 2 : err;
        int src = cp_ac_state(ac, cp_kw(a, "state", pv_str(a, "failed"), "failed_step", pv_str(a, start), "error", pv_str(a, msg), NULL));
        if (src) return src;
        return cp_fail(cp, "%s", err);
    }
    ac->jobs = NULL;                                             /* cmd_retry returns 0, not the jobs */
    return CP_OK;
}

/* op retry: cmd_retry(cid).  A request the native chain does not take is decided before the lock, any read of the
 * orchestrator or any write (CP_REFUSED: Python retries from the start). */
static int cp_cmd_retry(CpAc *ac)
{
    Cp *cp = ac->cp;
    Arena_T a = cp->arena;
    char *rp = cp_pj(a, ac->cdir, "request.json");
    if (!cp_is_file(rp)) return cp_ac_unsupported(ac, "the retry", "no request.json");
    Pv *req = cp_read_json(cp, rp);
    if (!req || req->kind != PV_DICT) { cp->error[0] = 0; return cp_ac_unsupported(ac, "the retry", "a request.json that is not an object"); }
    int rc = cp_ch_refuse_native(ac, req);
    if (rc) return rc;
    CpLock lk;
    if ((rc = cp_lock(cp, cp_pj(a, ac->cdir, "retry.lock"), 30, 0, &lk))) return rc;
    rc = cp_ch_retry_locked(ac);
    cp_unlock(&lk);
    return rc;
}

/* ----------------------------------------------------------------------------------------------------- selftest */

static int cp_chain_selftest(const char *dir)
{
    int fails = 0;
    Cp cp;
    memset(&cp, 0, sizeof cp);
    cp.arena = Arena_new();
    Arena_T a = cp.arena;
#define CH_CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "  chain selftest: %s\n", msg); fails++; } } while (0)
    /* the step tables, per operation */
    struct { const char *op; int post; const char *want; } cases[] = {
        {"closeup", 0, "closeup render preview ink stage"},
        {"closeup", 1, "closeup fiber_final_seed fiber_final_field fiber_final_align fiber_final_reframe render preview ink stage"},
        {"repair", 0, "quadribbon render preview ink stage"},
        {"snap", 0, "snap render preview ink stage"},
        {"depth-restore", 0, "preview ink stage"},
        {"assembly", 0, "render preview ink stage"},
        {"align", 0, "fiber_seed fiber_field fiber_align fiber_reframe render preview ink stage"},
        {"align-closeup", 0, "fiber_seed fiber_field fiber_align fiber_reframe fiber_complete fiber_final_seed fiber_final_field "
                             "fiber_final_align fiber_final_reframe render preview ink stage"}};
    for (size_t c = 0; c < sizeof cases / sizeof *cases; c++) {
        Pv *req = cp_kw(a, "operation", pv_str(a, cases[c].op), "post_closeup_alignment", pv_bool(a, cases[c].post), NULL);
        const CpChStep *chain[CH_MAX_STEPS];
        size_t n = 0;
        CpBuf b = {0};
        if (cp_ch_steps(&cp, req, chain, &n)) { CH_CHECK(0, cases[c].op); continue; }
        for (size_t i = 0; i < n; i++) { if (i) cb_puts(&b, " "); cb_puts(&b, chain[i]->step); }
        cb_put(&b, "", 1);
        CH_CHECK(b.p && !strcmp(b.p, cases[c].want), cp_ff_fmt(a, "%s steps: %s", cases[c].op, b.p ? b.p : ""));
        free(b.p);
    }
    {   /* merge before alignment: the acquired geometry, no initial field / align / reframe; refused without it */
        Pv *ok = cp_kw(a, "operation", pv_str(a, "align-closeup"), "merge_before_alignment", pv_bool(a, 1),
                       "original_region_source", pv_str(a, "x"), "additional_context", pv_str(a, "y"), NULL);
        const CpChStep *chain[CH_MAX_STEPS];
        size_t n = 0;
        CH_CHECK(!cp_ch_steps(&cp, ok, chain, &n) && n == 10 && !strcmp(chain[1]->step, "fiber_complete"), "merge-before-alignment steps");
        Pv *bad = cp_kw(a, "operation", pv_str(a, "align-closeup"), "merge_before_alignment", pv_bool(a, 1), NULL);
        cp.error[0] = 0;
        CH_CHECK(cp_ch_steps(&cp, bad, chain, &n) && !strcmp(cp.error, "ValueError: Merge-before-alignment requires the original region and acquired geometry."),
                 "merge-before-alignment refused");
        cp.error[0] = 0;
        Pv *unk = cp_kw(a, "operation", pv_str(a, "explode"), NULL);
        CH_CHECK(cp_ch_steps(&cp, unk, chain, &n) && !strcmp(cp.error, "ValueError: Unknown close-up operation: explode"), "unknown operation");
        cp.error[0] = 0;
    }
    /* bucket, floor division, the plan's numbers */
    CH_CHECK(cp_ch_bucket(0) == 1 && cp_ch_bucket(1) == 1 && cp_ch_bucket(2) == 2 && cp_ch_bucket(5) == 8 && cp_ch_bucket(1024) == 1024, "bucket");
    CH_CHECK(cp_ch_floordiv(-1, 128) == -1 && cp_ch_floordiv(-128, 128) == -1 && cp_ch_floordiv(-129, 128) == -2 && cp_ch_floordiv(127, 128) == 0, "floor division");
    Pv *pending = cp_ch_plan(a, NULL, "S", "unknown", 32, 29, 24);
    CH_CHECK(!strncmp(pv_get(pending, "mem_key")->s, "closeup:render:size-v1:S:engine-", 32) &&
             strstr(pv_get(pending, "mem_key")->s, ":threads-32:cache-24:pending") && pv_num(pv_get(pending, "mem_gb")) == 29.0, "pending plan");
    /* surface_size on a two-vertex VESMESH1 (float UV): the padded chunk box and the raster */
    char *mesh = cp_ff_fmt(a, "%s/chain_selftest_surface.vmesh", dir);
    {
        unsigned char h[64] = {0};
        uint32_t v1 = 1, en = 0x01020304u, fl = 1, hd = 64;
        uint64_t nv = 2, nf = 1, xo = 64, uo = 64 + 24, fo = uo + 16;
        memcpy(h, "VESMESH1", 8); memcpy(h + 8, &v1, 4); memcpy(h + 12, &en, 4); memcpy(h + 16, &fl, 4); memcpy(h + 20, &hd, 4);
        memcpy(h + 24, &nv, 8); memcpy(h + 32, &nf, 8); memcpy(h + 40, &xo, 8); memcpy(h + 48, &uo, 8); memcpy(h + 56, &fo, 8);
        float xyz[6] = {10.0f, 20.0f, 30.0f, 200.5f, 300.25f, 400.0f}, uv[4] = {0.0f, 0.0f, 99.5f, 49.0f};
        int32_t face[3] = {0, 1, 0};
        FILE *fp = fopen(mesh, "wb");
        int ok = fp && fwrite(h, 1, 64, fp) == 64 && fwrite(xyz, 4, 6, fp) == 6 && fwrite(uv, 4, 4, fp) == 4 && fwrite(face, 4, 3, fp) == 3;
        if (fp) fclose(fp);
        Pv *size = NULL;
        CH_CHECK(ok && !cp_ch_surface_size(&cp, mesh, &size), cp_ff_fmt(a, "surface_size: %s", cp.error));
        if (size) {
            const Pv *f = pv_get(size, "raw_chunk_first_zyx"), *l = pv_get(size, "raw_chunk_last_zyx"), *hw = pv_get(size, "raster_shape_hw");
            /* floor(10 - 116.4) - 1 = -108 -> -1; ceil(200.5 + 116.4) + 1 = 318 -> 2 (x: 4 chunks); raster ceil(49)+72 x ceil(99.5)+72 */
            CH_CHECK(f->items[0]->i == -1 && l->items[0]->i == 2 && hw->items[0]->i == 121 && hw->items[1]->i == 172 &&
                     pv_get(size, "raster_pixels")->i == 121 * 172, "surface_size extents");
        }
        remove(mesh);
    }
    {   /* measured_memory: the auto mode keyed by step and sheet, the slots, the ceiling as a float */
        Pv *m = cp_ch_measured(a, cp_ch_res(a, &CH_NORMAL[4]), "stage", "S", NULL);
        CpBuf b = {0};
        pv_emit(&b, m, 1);
        cb_put(&b, "", 1);
        CH_CHECK(b.p && !strcmp(b.p, "{\"mem_gb\": 32, \"threads\": 8, \"gpu\": \"none\", \"slots\": [], \"mem_mode\": \"auto\", "
                                    "\"mem_key\": \"closeup:stage:S\", \"mem_tolerance\": \"low\", \"mem_max_gb\": 120.0}"), "measured_memory");
        free(b.p);
    }
#undef CH_CHECK
    fprintf(stderr, "  closeup_place chain: steps, merge / unknown refusals, bucket, plan, surface_size, measured_memory: %s\n",
            fails ? "FAIL" : "ok");
    Arena_dispose(&cp.arena);
    return fails;
}
