/* A strip line's layout in C (closeup_place.c; 2026-10-31, the user: "get closeup_splice.py out of python"): the
 * fragments of a page box from the strip ledger (readerv2_annotate.fragments / line_fragments), the close-ups laid
 * into it (apply_patches, clip_fragment, fragment_components; line_stack.source_rect through fragment_turn), and the
 * accept's geometry (closeup_splice.removed_rects, affected_lines; readerv2_annotate.patched_height / _width): the
 * same records, key for key, as the Python that the accept, its blit and the line rebuild read. */

/* fragment_turn.turn_of: (rot, flip) of a fragment's 'turn' (a {rot, flip} member or a legacy name) */
static int cp_lay_turn(const Pv *f, int *rot, int *flip)
{
    const Pv *t = f && f->kind == PV_DICT ? pv_get(f, "turn") : NULL;
    *rot = 0;
    *flip = 0;
    if (!cp_lb_truthy(t)) return 0;
    if (t->kind == PV_STR) {
        if (!strcmp(t->s, "none")) return 0;
        if (!strcmp(t->s, "rot180")) { *rot = 180; return 0; }
        if (!strcmp(t->s, "flip_lr")) { *flip = 1; return 0; }
        if (!strcmp(t->s, "flip_ud")) { *rot = 180; *flip = 1; return 0; }
        return -1;
    }
    return cp_turn_pv(t, rot, flip);
}

/* crop_to_source_local: crop-local (x, y) -> source-local (u, v) of an (h, w) source block */
static void cp_c2s(long long x, long long y, long long h, long long w, int rot, int flip, long long *u, long long *v)
{
    if (rot == 0) { *u = x; *v = y; }
    else if (rot == 90) { *u = y; *v = h - 1 - x; }
    else if (rot == 180) { *u = w - 1 - x; *v = h - 1 - y; }
    else { *u = w - 1 - y; *v = x; }
    if (flip) *u = w - 1 - *u;
}

static int cp_lay_rect(const Pv *l, long long r[4]) { return cp_ff_rect(l, r); }

/* line_stack.source_rect(f, a0, b0, a1, b1): the sheet rect under a crop rect, the bounds of its corners' sources */
static int cp_source_rect(const Pv *f, long long a0, long long b0, long long a1, long long b1, long long out[4])
{
    long long c[4], s[4];
    int rot = 0, flip = 0;
    if (cp_lay_rect(pv_get(f, "crop"), c) || cp_lay_rect(pv_get(f, "source"), s) || cp_lay_turn(f, &rot, &flip)) return -1;
    long long xs[4] = {a0, a1 - 1, a0, a1 - 1}, ys[4] = {b0, b0, b1 - 1, b1 - 1};
    long long umin = LLONG_MAX, vmin = LLONG_MAX, umax = LLONG_MIN, vmax = LLONG_MIN;
    for (int k = 0; k < 4; k++) {
        long long u, v;
        cp_c2s(xs[k] - c[0], ys[k] - c[1], s[3] - s[1], s[2] - s[0], rot, flip, &u, &v);
        u += s[0];
        v += s[1];
        if (u < umin) umin = u;
        if (v < vmin) vmin = v;
        if (u > umax) umax = u;
        if (v > vmax) vmax = v;
    }
    out[0] = umin; out[1] = vmin; out[2] = umax + 1; out[3] = vmax + 1;
    return 0;
}

static Pv *cp_lay_copy(Arena_T a, const Pv *f)
{
    Pv *g = pv_dict(a);
    for (size_t i = 0; i < f->n; i++) pv_set(a, g, f->keys[i], f->items[i]);
    return g;
}

/* fragment_components(f, components): display identities clipped to the fragment, its source offset kept */
static Pv *cp_fragment_components(Arena_T a, const Pv *f, const Pv *comps)
{
    Pv *out = pv_list(a);
    long long c[4], s[4];
    if (cp_lay_rect(pv_get(f, "crop"), c) || cp_lay_rect(pv_get(f, "source"), s)) return out;
    for (size_t i = 0; comps && comps->kind == PV_LIST && i < comps->n; i++) {
        const Pv *part = comps->items[i];
        long long r[4];
        if (!part || part->kind != PV_DICT || cp_lay_rect(pv_get(part, "crop"), r)) continue;
        long long x0 = r[0] > c[0] ? r[0] : c[0], y0 = r[1] > c[1] ? r[1] : c[1];
        long long x1 = r[2] < c[2] ? r[2] : c[2], y1 = r[3] < c[3] ? r[3] : c[3];
        if (!(x0 < x1 && y0 < y1)) continue;
        long long sx = s[0] - c[0], sy = s[1] - c[1];
        long long cr[4] = {x0, y0, x1, y1}, sr[4] = {x0 + sx, y0 + sy, x1 + sx, y1 + sy};
        Pv *o = pv_dict(a);
        pv_set(a, o, "id", (Pv *)pv_get(part, "id"));
        pv_set(a, o, "crop", pv_ints(a, cr, 4));
        pv_set(a, o, "source", pv_ints(a, sr, 4));
        pv_append(a, out, o);
    }
    return out;
}

/* clip_fragment(f, cut): the parts of f outside cut (above, below, left, right), page and source moved alike */
static int cp_clip_fragment(Arena_T a, const Pv *f, const long long cut[4], Pv *out)
{
    long long c[4];
    if (cp_lay_rect(pv_get(f, "crop"), c)) return -1;
    if (cut[2] <= c[0] || c[2] <= cut[0] || cut[3] <= c[1] || c[3] <= cut[1]) { pv_append(a, out, (Pv *)f); return 0; }
    long long m0 = c[1] > cut[1] ? c[1] : cut[1], m1 = c[3] < cut[3] ? c[3] : cut[3];
    long long parts[4][4] = {{c[0], c[1], c[2], cut[1]}, {c[0], cut[3], c[2], c[3]}, {c[0], m0, cut[0], m1}, {cut[2], m0, c[2], m1}};
    for (int k = 0; k < 4; k++) {
        long long a0 = parts[k][0], b0 = parts[k][1], a1 = parts[k][2], b1 = parts[k][3];
        if (!(a0 < a1 && b0 < b1)) continue;
        long long src[4];
        if (cp_source_rect(f, a0, b0, a1, b1, src)) return -1;
        Pv *g = cp_lay_copy(a, f);
        long long cr[4] = {a0, b0, a1, b1};
        pv_set(a, g, "crop", pv_ints(a, cr, 4));
        pv_set(a, g, "source", pv_ints(a, src, 4));
        const Pv *pg = pv_get(f, "page");
        if (cp_lb_truthy(pg)) {
            long long p[4];
            if (cp_lay_rect(pg, p)) return -1;
            long long dx = a0 - c[0], dy = b0 - c[1];
            long long np_[4] = {p[0] + dx, p[1] + dy, p[0] + dx + a1 - a0, p[1] + dy + b1 - b0};
            pv_set(a, g, "page", pv_ints(a, np_, 4));
        }
        if (pv_get(f, "display_components")) pv_set(a, g, "display_components", cp_fragment_components(a, g, pv_get(f, "display_components")));
        pv_append(a, out, g);
    }
    return 0;
}

static Pv *cp_clip_all(Arena_T a, const Pv *frs, const long long cut[4], int *bad)
{
    Pv *out = pv_list(a);
    for (size_t i = 0; i < frs->n && !*bad; i++) *bad = cp_clip_fragment(a, frs->items[i], cut, out) != 0;
    return out;
}

/* readerv2_annotate.fragments(ledger, box): every strip fragment inside the page box, clipped to it */
static int cp_ledger_fragments(Cp *cp, const Pv *j, const long long box[4], Pv **out)
{
    Arena_T a = cp->arena;
    const Pv *lf = pv_get(j, "line_fields"), *ll = pv_get(j, "line_list"), *ff = pv_get(j, "fragment_fields"), *fl = pv_get(j, "fragment_list");
    const Pv *turns = pv_get(j, "fragment_turns"), *margin = pv_get(j, "margin");
    if (!lf || !ll || !ff || !fl || !margin) return cp_fail(cp, "KeyError: a strip ledger's fields");
    long long mg = (long long)pv_num(margin);
    int fi[7];
    static const char *const names[7] = {"piece", "line", "sx0", "sx1", "sy0", "sy1", "dx"};
    for (int k = 0; k < 7; k++) {
        fi[k] = -1;
        for (size_t i = 0; i < ff->n; i++) if (ff->items[i]->kind == PV_STR && !strcmp(ff->items[i]->s, names[k])) fi[k] = (int)i;
        if (fi[k] < 0) return cp_fail(cp, "KeyError: '%s'", names[k]);
    }
    int dyi = -1;
    for (size_t i = 0; i < lf->n; i++) if (lf->items[i]->kind == PV_STR && !strcmp(lf->items[i]->s, "dy")) dyi = (int)i;
    if (dyi < 0) return cp_fail(cp, "KeyError: 'dy'");
    Pv *res = pv_list(a);
    for (size_t i = 0; i < fl->n; i++) {
        const Pv *fr = fl->items[i];
        long long piece = (long long)pv_num(fr->items[fi[0]]), line = (long long)pv_num(fr->items[fi[1]]);
        long long sx0 = (long long)pv_num(fr->items[fi[2]]), sx1 = (long long)pv_num(fr->items[fi[3]]);
        long long sy0 = (long long)pv_num(fr->items[fi[4]]), sy1 = (long long)pv_num(fr->items[fi[5]]), dx = (long long)pv_num(fr->items[fi[6]]);
        int rot = 0, flip = 0;
        const Pv *tn = turns && turns->kind == PV_LIST && i < turns->n ? turns->items[i] : NULL;
        if (tn && tn->kind == PV_LIST && tn->n >= 1) {
            long long r = (long long)pv_num(tn->items[0]) % 360;
            if (r < 0) r += 360;
            if (r % 90) return cp_fail(cp, "ValueError: a turn is a multiple of 90 degrees, not %lld", r);
            rot = (int)r;
            flip = tn->n > 1 && cp_lb_truthy(tn->items[1]);
        }
        long long fh = sy1 - sy0, fw = sx1 - sx0;
        if (rot == 90 || rot == 270) { long long t = fh; fh = fw; fw = t; }
        if (line < 0 || (size_t)line >= ll->n) return cp_fail(cp, "IndexError: list index out of range");
        long long px0 = mg + dx, py0 = (long long)pv_num(ll->items[line]->items[dyi]);
        long long px1 = px0 + fw, py1 = py0 + fh;
        long long ax0 = px0 > box[0] ? px0 : box[0], ay0 = py0 > box[1] ? py0 : box[1];
        long long ax1 = px1 < box[0] + box[2] ? px1 : box[0] + box[2], ay1 = py1 < box[1] + box[3] ? py1 : box[1] + box[3];
        if (ax0 >= ax1 || ay0 >= ay1) continue;
        Pv *whole = pv_dict(a), *tj = NULL;
        long long wc[4] = {px0, py0, px1, py1}, ws_[4] = {sx0, sy0, sx1, sy1};
        pv_set(a, whole, "crop", pv_ints(a, wc, 4));
        pv_set(a, whole, "source", pv_ints(a, ws_, 4));
        if (rot || flip) {
            tj = pv_dict(a);
            pv_set(a, tj, "rot", pv_int(a, rot));
            pv_set(a, tj, "flip", pv_bool(a, flip));
            pv_set(a, whole, "turn", tj);
        }
        long long src[4];
        if (cp_source_rect(whole, ax0, ay0, ax1, ay1, src)) return cp_fail(cp, "ValueError: a fragment's turn");
        Pv *o = pv_dict(a);
        long long pg[4] = {ax0, ay0, ax1, ay1}, cr[4] = {ax0 - box[0], ay0 - box[1], ax1 - box[0], ay1 - box[1]};
        pv_set(a, o, "piece", pv_int(a, piece));
        pv_set(a, o, "line", pv_int(a, line));
        pv_set(a, o, "page", pv_ints(a, pg, 4));
        pv_set(a, o, "crop", pv_ints(a, cr, 4));
        pv_set(a, o, "source", pv_ints(a, src, 4));
        if (tj) pv_set(a, o, "turn", tj);
        pv_append(a, res, o);
    }
    *out = res;
    return CP_OK;
}

static int cp_num_in(const Pv *v, const Pv *list)
{
    for (size_t i = 0; list && list->kind == PV_LIST && i < list->n; i++)
        if (v && pv_equal(v, list->items[i]) && (v->kind == PV_STR) == (list->items[i]->kind == PV_STR)) return 1;
    return 0;
}

/* apply_patches(frs, patches, box, line) */
static int cp_apply_patches(Cp *cp, const Pv *frs, const Pv *patches, const long long box[4], const Pv *line, Pv **out)
{
    Arena_T a = cp->arena;
    if (!patches || patches->kind != PV_LIST || !patches->n) { *out = (Pv *)frs; return CP_OK; }
    long long x = box[0], y = box[1], w = box[2], h = box[3];
    Pv *cur = pv_list(a);
    for (size_t i = 0; i < frs->n; i++) pv_append(a, cur, frs->items[i]);
    int has_line = line && line->kind != PV_NONE;
    for (size_t pi = 0; pi < patches->n; pi++) {
        const Pv *p = patches->items[pi];
        if (cp_lb_truthy(pv_get(p, "detached"))) continue;
        const Pv *drop = pv_get(p, "drop_pieces"), *rep = pv_get(p, "replaces_closeups"), *li = pv_get(p, "line_index");
        Pv *kept = pv_list(a);
        for (size_t i = 0; i < cur->n; i++) {
            const Pv *f = cur->items[i], *cu = pv_get(f, "closeup");
            if (cu && cu->kind != PV_NONE && cp_num_in(cu, rep)) continue;
            if (!cp_lb_truthy(cu) && cp_num_in(pv_get(f, "piece"), drop)) continue;
            pv_append(a, kept, (Pv *)f);
        }
        cur = kept;
        if (has_line && li && li->kind != PV_NONE && !pv_equal(li, line)) continue;
        if (cp_lb_truthy(pv_get(p, "whole_region")) && has_line && li && pv_equal(li, line)) cur = pv_list(a);
        int bad = 0;
        const Pv *rpr = pv_get(p, "replace_page_rect");
        if (cp_lb_truthy(rpr)) {
            long long R[4];
            if (cp_lay_rect(rpr, R)) return cp_fail(cp, "ValueError: replace_page_rect");
            long long cut[4] = {(R[0] > x ? R[0] : x) - x, (R[1] > y ? R[1] : y) - y, (R[2] < x + w ? R[2] : x + w) - x, (R[3] < y + h ? R[3] : y + h) - y};
            if (cut[0] < cut[2] && cut[1] < cut[3]) cur = cp_clip_all(a, cur, cut, &bad);
        }
        long long P[4];
        if (bad || cp_lay_rect(pv_get(p, "page_rect"), P)) return cp_fail(cp, "KeyError: 'page_rect'");
        long long a0 = P[0] > x ? P[0] : x, b0 = P[1] > y ? P[1] : y, a1 = P[2] < x + w ? P[2] : x + w, b1 = P[3] < y + h ? P[3] : y + h;
        if (a0 >= a1 || b0 >= b1) continue;
        long long cut[4] = {a0 - x, b0 - y, a1 - x, b1 - y};
        cur = cp_clip_all(a, cur, cut, &bad);
        if (bad) return cp_fail(cp, "ValueError: a fragment's rects");
        long long src[4], S[4];
        const Pv *turn = pv_get(p, "turn");
        if (cp_lay_rect(pv_get(p, "source"), S)) return cp_fail(cp, "KeyError: 'source'");
        if (cp_lb_truthy(turn)) {
            Pv *whole = pv_dict(a);
            pv_set(a, whole, "crop", (Pv *)pv_get(p, "page_rect"));
            pv_set(a, whole, "source", (Pv *)pv_get(p, "source"));
            pv_set(a, whole, "turn", (Pv *)turn);
            if (cp_source_rect(whole, a0, b0, a1, b1, src)) return cp_fail(cp, "ValueError: the patch's turn");
        } else {
            long long su = S[0] + a0 - P[0], sv = S[1] + b0 - P[1];
            src[0] = su; src[1] = sv; src[2] = su + a1 - a0; src[3] = sv + b1 - b0;
        }
        Pv *f = pv_dict(a);
        long long pg[4] = {a0, b0, a1, b1};
        pv_set(a, f, "piece", pv_int(a, -1));
        pv_set(a, f, "line", li ? (Pv *)li : pv_int(a, -1));
        pv_set(a, f, "page", pv_ints(a, pg, 4));
        pv_set(a, f, "crop", pv_ints(a, cut, 4));
        pv_set(a, f, "source", pv_ints(a, src, 4));
        pv_set(a, f, "closeup", (Pv *)pv_get(p, "id"));
        if (cp_lb_truthy(turn)) pv_set(a, f, "turn", (Pv *)turn);
        const Pv *dc = pv_get(p, "display_components");
        if (dc) {
            Pv *parts = pv_list(a);
            for (size_t k = 0; dc->kind == PV_LIST && k < dc->n; k++) {
                const Pv *q = dc->items[k];
                long long r[4];
                if (cp_lay_rect(pv_get(q, "rect"), r)) return cp_fail(cp, "KeyError: 'rect'");
                long long cr[4] = {r[0] + P[0] - x, r[1] + P[1] - y, r[2] + P[0] - x, r[3] + P[1] - y};
                Pv *o = pv_dict(a);
                pv_set(a, o, "id", (Pv *)pv_get(q, "id"));
                pv_set(a, o, "crop", pv_ints(a, cr, 4));
                pv_append(a, parts, o);
            }
            pv_set(a, f, "display_components", cp_fragment_components(a, f, parts));
        }
        pv_append(a, cur, f);
    }
    *out = cur;
    return CP_OK;
}

/* region_fragments(spec): the ledger's fragments of the page box (its line's when it names one), patched */
static int cp_region_fragments(Cp *cp, const char *ledger_path, const Pv *spec, Pv **out)
{
    Arena_T a = cp->arena;
    const Pv *sb = pv_get(spec, "source_box");
    if (sb) {
        long long s[4];
        if (cp_lay_rect(sb, s)) return cp_fail(cp, "ValueError: source_box");
        Pv *f = pv_dict(a), *l = pv_list(a);
        long long cr[4] = {0, 0, s[2], s[3]}, sr[4] = {s[0], s[1], s[0] + s[2], s[1] + s[3]};
        pv_set(a, f, "piece", pv_int(a, -1));
        pv_set(a, f, "line", pv_int(a, -1));
        pv_set(a, f, "page", pv_none(a));
        pv_set(a, f, "crop", pv_ints(a, cr, 4));
        pv_set(a, f, "source", pv_ints(a, sr, 4));
        pv_append(a, l, f);
        *out = l;
        return CP_OK;
    }
    long long box[4];
    if (cp_lay_rect(pv_get(spec, "page_box"), box)) return cp_fail(cp, "KeyError: 'page_box'");
    int miss = 0;
    Pv *led = cp_rec_read(cp, ledger_path, &miss);
    if (!led || miss) return led ? cp_fail(cp, "FileNotFoundError: %s", ledger_path) : CP_ERROR;
    Pv *frs = NULL;
    if (cp_ledger_fragments(cp, led, box, &frs)) return CP_ERROR;
    const Pv *line = pv_get(spec, "line");
    if (line && line->kind != PV_NONE) {
        Pv *l = pv_list(a);
        for (size_t i = 0; i < frs->n; i++) if (pv_equal(pv_get(frs->items[i], "line"), line)) pv_append(a, l, frs->items[i]);
        frs = l;
    }
    return cp_apply_patches(cp, frs, pv_get(spec, "patches"), box, line, out);
}

/* Python's == of two members that may be absent (None): None == None, None != anything else */
static int cp_py_eq(const Pv *x, const Pv *y)
{
    int xn = !x || x->kind == PV_NONE, yn = !y || y->kind == PV_NONE;
    if (xn || yn) return xn && yn;
    return pv_equal(x, y) && (x->kind == PV_STR) == (y->kind == PV_STR);
}

/* closeup_splice.removed_rects(info, patch, drop) */
static Pv *cp_removed_rects(Arena_T a, const Pv *info, const Pv *patch, const Pv *drop)
{
    Pv *rects = pv_list(a);
    const Pv *line = pv_get(info, "line"), *li = pv_get(patch, "line_index");
    if (cp_lb_truthy(pv_get(patch, "whole_region")) && line && line->kind != PV_NONE && li && pv_equal(line, li)) {
        long long r[4] = {0, 0, (long long)pv_num(pv_get(info, "width")), (long long)pv_num(pv_get(info, "height"))};
        pv_append(a, rects, pv_ints(a, r, 4));
        return rects;
    }
    const Pv *rep = pv_get(patch, "replaces_closeups"), *frs = pv_get(info, "fragments");
    for (size_t i = 0; frs && frs->kind == PV_LIST && i < frs->n; i++) {
        const Pv *f = frs->items[i], *cu = pv_get(f, "closeup");
        int hit = (cu && cu->kind != PV_NONE && cp_num_in(cu, rep));
        if (!hit && !cp_lb_truthy(cu)) {
            long long pc = (long long)pv_num(pv_get(f, "piece"));
            for (size_t k = 0; drop && drop->kind == PV_LIST && k < drop->n && !hit; k++) hit = (long long)pv_num(drop->items[k]) == pc;
        }
        if (hit) pv_append(a, rects, (Pv *)pv_get(f, "crop"));
    }
    const Pv *rpr = pv_get(patch, "replace_page_rect");
    if (cp_lb_truthy(rpr) && cp_py_eq(line, li)) {
        long long R[4], pb[4];
        if (!cp_lay_rect(rpr, R) && !cp_lay_rect(pv_get(info, "page_box"), pb)) {
            long long W = (long long)pv_num(pv_get(info, "width")), Hh = (long long)pv_num(pv_get(info, "height"));
            long long r[4] = {R[0] - pb[0] > 0 ? R[0] - pb[0] : 0, R[1] - pb[1] > 0 ? R[1] - pb[1] : 0,
                              W < R[2] - pb[0] ? W : R[2] - pb[0], Hh < R[3] - pb[1] ? Hh : R[3] - pb[1]};
            pv_append(a, rects, pv_ints(a, r, 4));
        }
    }
    return rects;
}

/* closeup_splice.affected_lines(W, req): the box's line, and every served line (not a preview, not a read-only saved
 * version) of the request's sheet holding a piece that leaves, sorted */
static int cp_affected_lines(Cp *cp, const char *ws, const Pv *req, Pv **out)
{
    Arena_T a = cp->arena;
    const Pv *drop = pv_get(req, "drop_pieces"), *line = pv_get(req, "line"), *sheet = pv_get(req, "sheet");
    if (!drop || !line || line->kind != PV_STR) return cp_fail(cp, "KeyError: 'drop_pieces' / 'line'");
    CpFiles names = {0};
    cp_files_add(a, &names, (char *)line->s);
    const Pv *ars = pv_get(req, "assembly_replacement_sources");
    for (size_t i = 0; ars && ars->kind == PV_LIST && i < ars->n; i++) {
        const Pv *l = pv_get(ars->items[i], "line");
        if (l && l->kind == PV_STR) cp_files_add(a, &names, (char *)l->s);
    }
    int miss = 0;
    Pv *spec = cp_rec_read(cp, cp_pj(a, ws, "workspace.json"), &miss);
    if (!spec || miss) return spec ? cp_fail(cp, "FileNotFoundError: workspace.json") : CP_ERROR;
    const Pv *regions = pv_get(spec, "regions");
    for (size_t i = 0; regions && regions->kind == PV_LIST && i < regions->n; i++) {
        const Pv *r = regions->items[i], *pp = pv_get(r, "pipeline_preview");
        if (cp_lb_truthy(pv_get(r, "preview")) || (pp && pp->kind == PV_DICT && cp_lb_truthy(pv_get(pp, "readonly"))) ||
            !cp_py_eq(pv_get(r, "sheet"), sheet) || !cp_lb_truthy(drop)) continue;
        const char *dir = cp_bf_str(r, "dir");
        if (!dir) return cp_fail(cp, "KeyError: 'dir'");
        Pv *info = cp_rec_read(cp, cp_pj(a, cp_pj(a, ws, dir), "region.json"), &miss);
        if (!info || miss) return info ? cp_fail(cp, "FileNotFoundError: %s", cp_pj(a, cp_pj(a, ws, dir), "region.json")) : CP_ERROR;
        const Pv *frs = pv_get(info, "fragments");
        int hit = 0;
        for (size_t k = 0; frs && frs->kind == PV_LIST && k < frs->n && !hit; k++) {
            const Pv *f = frs->items[k];
            if (cp_lb_truthy(pv_get(f, "closeup"))) continue;
            long long pc = (long long)pv_num(pv_get(f, "piece"));
            for (size_t d = 0; drop->kind == PV_LIST && d < drop->n && !hit; d++) hit = (long long)pv_num(drop->items[d]) == pc;
        }
        const char *rn = cp_bf_str(r, "name");
        if (hit && rn) cp_files_add(a, &names, (char *)rn);
    }
    qsort(names.v, names.n, sizeof *names.v, cp_name_strcmp);
    Pv *l = pv_list(a);
    for (size_t i = 0; i < names.n; i++) if (!i || strcmp(names.v[i], names.v[i - 1])) pv_append(a, l, pv_str(a, names.v[i]));
    *out = l;
    return CP_OK;
}
