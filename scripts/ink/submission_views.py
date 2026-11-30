"""Paired submission views on the annotator's current display levels."""
import ink_display as ID


def views(probability, mask, ct, levels=None):
    """Compute levels on the entire forward context; pass them to every back view."""
    d, lv = ID.darkness(probability, mask, levels)
    return dict(ink=ID.ink_page(d, mask), overlay=ID.ink_over_ct(d, ct, mask),
                heat=ID.heat(d, mask), heat_overlay=ID.heat(d, mask, ct)), lv


def display_record(levels):
    return dict(method='annotator-linear-median-p99.9-v1', levels=levels,
        level_scope='complete forward context, valid prediction pixels',
        back_levels='identical to the forward map of the same checkpoint',
        page_rgb=[243,236,222], ink_rgb=[22,20,18], off_sheet_rgb=[0,0,0],
        heat='RGB=clip(3*d-[0,1,2],0,1); alpha=clip(1.4*d,0,1)',
        heat_overlay_opacity=.55, heat_only_opacity=1,
        raw_probabilities='unscaled float32; display levels do not change measurements')
