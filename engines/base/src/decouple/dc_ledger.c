/* dc_ledger.c -- see dc_ledger.h. */
#include "dc_ledger.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "../common/pipeline_constants.h"
#include "../common/ves_platform.h"

static const char *kind_name(int k) { return k == DC_REGION_MERGED ? "merged" : k == DC_REGION_JUNCTION ? "junction" : "mixed"; }

/* a path as a JSON string body: backslashes and quotes escaped (Windows paths) */
static const char *json_path(const char *s, char *buf, size_t cap)
{
    size_t o = 0;
    for (; *s && o + 2 < cap; s++) {
        if (*s == '\\' || *s == '"') buf[o++] = '\\';
        buf[o++] = *s;
    }
    buf[o] = 0;
    return buf;
}

static void write_pairs(FILE *fp, const DcTangle *tg, const DcRegion *R, const DcMatching *m)
{
    if (!m || m->n_pairs == 0) { fputs("-", fp); return; }
    for (int k = 0; k < m->n_pairs; k++)
        fprintf(fp, "%s%d-%d", k ? " " : "", tg->ports[R->port0 + m->pair[k][0]].seg, tg->ports[R->port0 + m->pair[k][1]].seg);
}

int DcLedger_tile_marker(const char *grid_dir, const char *in_dir, int n_tiles, int core_cubes, int halo_cubes, int class_colours)
{
    char path[2048], tmp[2100], jp[2048];
    snprintf(path, sizeof path, "%s/cubes_PRED/sheet_colours.json", grid_dir);
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)ves_getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    fprintf(fp, "{\n \"policy\": \"decouple_v1\",\n \"stem_policy\": \"whole\",\n \"source\": \"%s\",\n"
                " \"tiles\": {\"count\": %d, \"core_cubes\": %d, \"halo_cubes\": %d, \"class_colours\": %d,"
                " \"colours\": \"tile parity class k = 4 (tz & 1) + 2 (ty & 1) + (tx & 1) owns colours 1 + k * class_colours .. (k + 1) * class_colours\"},\n"
                " \"ledgers\": \"tiles/<tile>/\"\n}\n",
            json_path(in_dir, jp, sizeof jp), n_tiles, core_cubes, halo_cubes, class_colours);
    fclose(fp);
    /* the parts of one run (--tile-part) all write this same marker: when another part's rename lands between this
     * part's unlink and rename, the marker it left is this one's text -- keep it */
    for (int attempt = 0; attempt < 3; attempt++) {
        (void)ves_unlink(path);
        if (rename(tmp, path) == 0) return 0;
    }
    FILE *ex = fopen(path, "rb");
    if (ex) { fclose(ex); (void)ves_unlink(tmp); return 0; }
    return -1;
}

int DcLedger_empty_marker(const char *grid_dir, const char *in_dir)
{
    char path[2048], tmp[2100], jp[2048];
    snprintf(path, sizeof path, "%s/cubes_PRED/sheet_colours.json", grid_dir);
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)ves_getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    fprintf(fp, "{\n \"policy\": \"decouple_v1\",\n \"stem_policy\": \"whole\",\n \"source\": \"%s\",\n"
                " \"empty\": true,\n \"n_sheets\": 0,\n \"n_colours\": 0\n}\n", json_path(in_dir, jp, sizeof jp));
    fclose(fp);
    (void)ves_unlink(path);
    return rename(tmp, path) == 0 ? 0 : -1;
}

int DcLedger_stitch_marker(const char *grid_dir, const char *in_dir, int n_tiles, int core_cubes, size_t n_components,
                           size_t n_sheets, size_t n_unions, size_t n_refused, int n_colours, double min_overlap_frac, int contact_vox)
{
    char path[2048], tmp[2100], jp[2048];
    snprintf(path, sizeof path, "%s/cubes_PRED/sheet_colours.json", grid_dir);
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)ves_getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    json_path(in_dir, jp, sizeof jp);
    fprintf(fp, "{\n \"policy\": \"decouple_v1\",\n \"stem_policy\": \"whole\",\n \"source\": \"%s\",\n"
                " \"stitched\": {\"from\": \"%s\", \"tiles\": %d, \"core_cubes\": %d, \"components\": %zu, \"sheets\": %zu,"
                " \"unions\": %zu, \"refused\": %zu, \"colours\": %d, \"min_overlap_frac\": %.3f, \"contact_vox\": %d},\n"
                " \"note\": \"one colour per sheet across the tile faces (dc_stitch); a proper colouring over contacts\"\n}\n",
            jp, jp, n_tiles, core_cubes, n_components, n_sheets, n_unions, n_refused, n_colours, min_overlap_frac, contact_vox);
    fclose(fp);
    (void)ves_unlink(path);
    return rename(tmp, path) == 0 ? 0 : -1;
}

int DcLedger_write(const char *out_dir, const char *in_dir, const DcWin *win, const DcFields *f, const DcTangle *tg,
                   const DcStack *st, const DcMatch *mt, const DcSolve *sv, const DcLayers *ly, const DcPaint *pt, const DcLedgerTimes *tm,
                   int write_marker)
{
    assert(out_dir && win && f && tg && st && mt && sv && pt && tm);
    char path[2048];
    const double oz = (double)win->origin[0], oy = (double)win->origin[1], ox = (double)win->origin[2];
    int n_by_kind[3] = {0, 0, 0}, n_ended = 0, n_two_plus = 0, n_too_complex = 0;

    snprintf(path, sizeof path, "%s/decisions.csv", out_dir);
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    fputs("region,kind,z,y,x,n_vox,t_ratio,capacity,n_ports,n_valid,n_sides,n_cand,greedy_pairs,chosen_pairs,runner_up_pairs,chosen_score,runner_score,v_greedy,v_chosen,decided_by_evidence,evidence_pair,too_complex,ended_ports,dist_to_core_edge\n", fp);
    for (int32_t r = 0; r < tg->n_regions; r++) {
        const DcRegion *R = &tg->regions[r];
        n_by_kind[R->kind < 3 ? R->kind : 0]++;
        int n_valid = 0, ended = 0;
        const DcMatching *mc = R->n_cand ? &mt->cand[R->cand0 + R->chosen] : NULL;
        const DcMatching *mg = R->n_cand ? &mt->cand[R->cand0 + R->greedy] : NULL;
        const DcMatching *mr = (R->n_cand && R->runner_up >= 0) ? &mt->cand[R->cand0 + R->runner_up] : NULL;
        for (int k = 0; k < R->n_ports; k++) {
            const DcPort *p = &tg->ports[R->port0 + k];
            if (!p->valid) continue;
            n_valid++;
            int matched = 0;
            if (mc) for (int j = 0; j < mc->n_pairs; j++) if (mc->pair[j][0] == k || mc->pair[j][1] == k) matched = 1;
            if (!matched) ended++;
        }
        if (n_valid >= 2) n_two_plus++;
        n_ended += ended;
        n_too_complex += R->too_complex;
        fprintf(fp, "%d,%s,%.1f,%.1f,%.1f,%d,%.2f,%d,%d,%d,%d,%d,", R->id, kind_name(R->kind), R->c[0] + oz, R->c[1] + oy, R->c[2] + ox, R->n_vox,
                R->t_ratio, R->capacity, R->n_ports, n_valid, R->n_sides, R->n_cand);
        write_pairs(fp, tg, R, mg); fputc(',', fp);
        write_pairs(fp, tg, R, mc); fputc(',', fp);
        write_pairs(fp, tg, R, mr); fputc(',', fp);
        int32_t ev = sv->evidence_pair ? sv->evidence_pair[r] : -1;
        fprintf(fp, "%.3f,%.3f,%d,%d,%d,", R->chosen_score, R->runner_score, R->v_greedy, R->v_chosen, R->decided_by_evidence);
        if (ev >= 0) fprintf(fp, "%d-%d", st->patches[st->pairs[ev].a].seg, st->patches[st->pairs[ev].b].seg); else fputc('-', fp);
        fprintf(fp, ",%d,%d,%.1f\n", R->too_complex, ended, R->dist_to_core_edge);
    }
    fclose(fp);

    snprintf(path, sizeof path, "%s/ports.csv", out_dir);
    fp = fopen(path, "wb");
    if (!fp) return -1;
    fputs("port,region,local,seg,patch,sheet,colour,valid,side,rank,s,z,y,x,n_contact,reach,thick,nz,ny,nx,tz,ty,tx,gsign,oblique,cut_by_unknown\n", fp);
    for (int32_t k = 0; k < tg->n_ports; k++) {
        const DcPort *p = &tg->ports[k];
        int32_t sheet = pt->sheet_of_port ? pt->sheet_of_port[k] : (pt->sheet_of_seg ? pt->sheet_of_seg[p->seg] : 0);
        fprintf(fp, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.2f,%.1f,%.1f,%.1f,%d,%.1f,%.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d\n", k, p->region,
                k - tg->regions[p->region - 1].port0, p->seg, st->port_patch ? st->port_patch[k] : -1, sheet,
                sheet ? pt->colour_of_sheet[sheet] : 0, p->valid, p->side, p->rank, p->s, p->c[0] + oz, p->c[1] + oy, p->c[2] + ox, p->n_contact,
                p->reach, p->thick, p->n[0], p->n[1], p->n[2], p->t[0], p->t[1], p->t[2], p->gsign, p->oblique, p->cut_by_unknown);
    }
    fclose(fp);

    snprintf(path, sizeof path, "%s/segments.csv", out_dir);
    fp = fopen(path, "wb");
    if (!fp) return -1;
    fputs("seg,n_vox,n_medial,sheet,colour,z0,z1,y0,y1,x0,x1,touches_unknown,skin\n", fp);
    for (int32_t s = 0; s < tg->n_segs; s++) {
        const DcSegment *S = &tg->segs[s];
        int32_t sheet = pt->sheet_of_seg ? pt->sheet_of_seg[S->id] : 0;
        fprintf(fp, "%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%d,%d\n", S->id, S->n_vox, S->n_medial, sheet, sheet ? pt->colour_of_sheet[sheet] : 0,
                (long long)S->bbox[0] + win->origin[0], (long long)S->bbox[1] + win->origin[0], (long long)S->bbox[2] + win->origin[1], (long long)S->bbox[3] + win->origin[1],
                (long long)S->bbox[4] + win->origin[2], (long long)S->bbox[5] + win->origin[2], S->touches_unknown, S->skin);
    }
    fclose(fp);

    snprintf(path, sizeof path, "%s/patches.csv", out_dir);
    fp = fopen(path, "wb");
    if (!fp) return -1;
    fputs("patch,seg,cell,n_vox,z,y,x,sheet\n", fp);
    for (int32_t i = 0; i < st->n_patches; i++) {
        const DcPatch *P = &st->patches[i];
        fprintf(fp, "%d,%d,%d,%d,%.1f,%.1f,%.1f,%d\n", i, P->seg, P->cell, P->n_vox, P->c[0] + oz, P->c[1] + oy, P->c[2] + ox,
                pt->sheet_of_patch ? pt->sheet_of_patch[i] : 0);
    }
    fclose(fp);
    snprintf(path, sizeof path, "%s/intra.csv", out_dir);
    fp = fopen(path, "wb");
    if (!fp) return -1;
    fputs("patch_a,patch_b,contacts\n", fp);
    for (int32_t e = 0; e < st->n_intra; e++)
        fprintf(fp, "%d,%d,%d\n", st->intra_e[2 * e], st->intra_e[2 * e + 1], st->intra_w ? st->intra_w[e] : 0);
    fclose(fp);

    snprintf(path, sizeof path, "%s/stacks.csv", out_dir);
    fp = fopen(path, "wb");
    if (!fp) return -1;
    fputs("patch_a,patch_b,seg_a,seg_b,za,ya,xa,zb,yb,xb,hits,d_median,k,rho,hard,sheet_a,sheet_b\n", fp);
    for (int32_t i = 0; i < st->n_pairs; i++) {
        const DcStackPair *p = &st->pairs[i];
        const DcPatch *A = &st->patches[p->a], *B = &st->patches[p->b];
        fprintf(fp, "%d,%d,%d,%d,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%d,%.1f,%d,%d,%d,%d,%d\n", p->a, p->b, A->seg, B->seg,
                A->c[0] + oz, A->c[1] + oy, A->c[2] + ox, B->c[0] + oz, B->c[1] + oy, B->c[2] + ox, p->hits, p->d_median, p->k, p->rho, p->hard,
                pt->sheet_of_patch ? pt->sheet_of_patch[p->a] : 0, pt->sheet_of_patch ? pt->sheet_of_patch[p->b] : 0);
    }
    fclose(fp);

    /* the marker the mesher reads, inside cubes_PRED (a tile's ledger leaves it to DcLedger_tile_marker) */
    char jp[2048];
    snprintf(path, sizeof path, "%s/cubes_PRED/sheet_colours.json", out_dir);
    fp = write_marker ? fopen(path, "wb") : NULL;
    if (write_marker && !fp) return -1;
    if (fp) {
    fprintf(fp, "{\n \"policy\": \"decouple_v1\",\n \"stem_policy\": \"whole\",\n \"source\": \"%s\",\n \"t_med\": %.3f,\n \"pitch\": %.2f,\n"
                " \"n_sheets\": %d,\n \"n_colours\": %d,\n \"constants\": {\"DC_MERGE_RATIO\": %.2f, \"DC_SEG_MIN_VOX\": %d, \"DC_PORT_MIN_REACH_VOX\": %d, \"DC_EVIDENCE_REACH_VOX\": %d,"
                " \"DC_VIOLATION_PENALTY\": %.1f, \"DC_END_PENALTY\": %.2f, \"DC_STACK_MIN_HITS\": %d, \"DC_ERASE_UNMATCHED_LANE\": %d}\n}\n",
            json_path(in_dir, jp, sizeof jp), f->t_med, st->pitch, pt->n_sheets, pt->n_colours, DC_MERGE_RATIO, DC_SEG_MIN_VOX, DC_PORT_MIN_REACH_VOX, DC_EVIDENCE_REACH_VOX,
            DC_VIOLATION_PENALTY, DC_END_PENALTY, DC_STACK_MIN_HITS, DC_ERASE_UNMATCHED_LANE);
    fclose(fp);
    }

    snprintf(path, sizeof path, "%s/decouple_summary.json", out_dir);
    fp = fopen(path, "wb");
    if (!fp) return -1;
    fprintf(fp, "{\n \"policy\": \"decouple_v1\",\n \"input\": \"%s\",\n \"window\": {\"origin_zyx\": [%lld, %lld, %lld], \"size_zyx\": [%d, %d, %d], \"cubes\": [%d, %d, %d]},\n",
            json_path(in_dir, jp, sizeof jp),   /* escaped (2026-11-05): a Windows path made the whole summary invalid JSON */
            (long long)win->origin[0], (long long)win->origin[1], (long long)win->origin[2], win->D, win->H, win->W, win->ncube[0], win->ncube[1], win->ncube[2]);
    fprintf(fp, " \"fields\": {\"foreground\": %zu, \"medial\": %zu, \"t_med\": %.3f},\n", tg->n_fg, f->n_medial, f->t_med);
    fprintf(fp, " \"tangle\": {\"merged_vox\": %zu, \"junction_seeds\": %zu, \"bridges\": %zu, \"bridge_path_vox\": %zu, \"junction_vox\": %zu, \"collar_vox\": %zu, \"tiny_returned_vox\": %zu, \"skins\": %zu, \"segments\": %d, \"regions\": %d, \"regions_by_kind\": {\"mixed\": %d, \"merged\": %d, \"junction\": %d}, \"regions_with_2plus_valid_ports\": %d, \"ports\": %d},\n",
            tg->n_merged, tg->n_junction_seeds, tg->n_bridges, tg->n_bridge_vox, tg->n_junction_vox, tg->n_collar, tg->n_tiny_returned, tg->n_skins, tg->n_segs, tg->n_regions, n_by_kind[0], n_by_kind[1], n_by_kind[2], n_two_plus, tg->n_ports);
    fprintf(fp, " \"stack\": {\"pitch\": %.2f, \"patches\": %d, \"intra_edges\": %d, \"probes\": %zu, \"rays_hit\": %zu, \"pairs\": %d, \"hard\": %d},\n", st->pitch, st->n_patches, st->n_intra, st->n_probes, st->n_rays_hit, st->n_pairs, st->n_hard);
    fprintf(fp, " \"match\": {\"candidates\": %d, \"decidable_regions\": %d, \"too_complex\": %d},\n", mt->n_cand, mt->n_decidable, n_too_complex);
    fprintf(fp, " \"solve\": {\"violations_greedy\": %d, \"violations_final\": %d, \"decided_by_evidence\": %d, \"exact_clusters\": %d, \"annealed_regions\": %d, \"polish_moves\": %d, \"conflicts_final\": {\"sign\": %d, \"dphi_1\": %d, \"dphi_2plus\": %d}},\n",
            sv->v_greedy_total, sv->v_final_total, sv->n_decided_by_evidence, sv->n_exact_clusters, sv->n_annealed, sv->n_polish_moves, sv->conflicts_sign, sv->conflicts_1, sv->conflicts_2plus);
    if (ly) fprintf(fp, " \"layers\": {\"clusters\": %d, \"merges\": %d, \"intra_cut\": %d, \"intra_edges\": %d, \"stacks_inside_cluster\": %d, \"stacks_inside_segment\": %d, \"DC_LAYERS_REPULSE\": %.2f, \"DC_LAYERS_W_INTRA\": %.2f},\n",
                    ly->n_clusters, ly->n_merges, ly->n_intra_cut, st->n_intra, ly->n_stack_inside, ly->n_stack_inside_seg, DC_LAYERS_REPULSE, DC_LAYERS_W_INTRA);
    fprintf(fp, " \"paint\": {\"sheets\": %d, \"colours\": %d, \"matched_pairs\": %d, \"ended_ports\": %d, \"lane_regions\": %d, \"port_lane_regions\": %d, \"nearest_regions\": %d, \"gap_regions\": %d, \"region_vox\": %zu, \"erased_vox\": %zu, \"DC_ENDED_REGION_GAP\": %d, \"DC_ENDED_MERGED_LANES\": %d},\n",
            pt->n_sheets, pt->n_colours, pt->n_matched_pairs, n_ended, pt->n_lane_regions, pt->n_port_lane_regions, pt->n_nearest_regions, pt->n_gap_regions, pt->n_region_vox, pt->n_erased, DC_ENDED_REGION_GAP, DC_ENDED_MERGED_LANES);
    fprintf(fp, " \"seconds\": {\"load\": %.1f, \"fields\": %.1f, \"tangle\": %.1f, \"stack\": %.1f, \"match\": %.1f, \"solve\": %.1f, \"layers\": %.1f, \"paint\": %.1f, \"write\": %.1f, \"total\": %.1f}\n}\n",
            tm->load, tm->fields, tm->tangle, tm->stack, tm->match, tm->solve, tm->layers, tm->paint, tm->write, tm->total);
    fclose(fp);
    return 0;
}
