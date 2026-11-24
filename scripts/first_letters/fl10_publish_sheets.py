"""Put every finished First Letters big sheet into D:/work/vesuvius-c/output_sheets (user request 2026-09-27).

For each box, the current completed review (archived runs stay in their run directories) contributes its
CT-baked sheet TIF (and PNG; converted from the TIF when the review wrote none) under the output_sheets naming,
  <box>_10x10x10_bottom_up_<assembler>[_<inventory build>]_big_sheet.tif / .png
as hard links (same volume, no copy of the gigabytes) or copies, and one README.txt section lists them
with their audit numbers.  Packaging only: pixels and geometry are never changed.

    python scripts/first_letters/fl10_publish_sheets.py PHerc0343 PHerc0175A ...
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'output/first_letters_10cube_20260926'
OUT = ROOT / 'output_sheets'
CLEAN = re.compile(r'^\[assemble clean\] cubes .*? flat_failed (\d+) ')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def short(tool):
    return tool.replace('asm_', '') if tool else '?'


def place(src, dst):
    """Hard link src at dst (same volume), else copy; an existing identical file is kept."""
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return 'kept'
        dst.unlink()
    try:
        os.link(src, dst)
        return 'linked'
    except OSError:
        shutil.copy2(src, dst)
        return 'copied'


def to_png(tif, png):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    tmp = png.with_suffix('.png.partial')
    with Image.open(tif) as im:
        im.save(tmp, format='PNG', compress_level=1)
    tmp.replace(png)


def flat_failed(inventory_dir):
    log = inventory_dir / 'native.log'
    if not log.exists():
        return None
    value = None
    with log.open(errors='replace') as fh:
        for line in fh:
            m = CLEAN.match(line)
            if m:
                value = int(m.group(1))       # the last clean summary (a resumed log holds several)
    return value


def entries(box):
    """The box's current review (published), then archived reviews whose sheet is still in output_sheets
    (documented only: the user prunes output_sheets, so a removed sheet is never re-added; 2026-09-27: page-tagged
    sheets that IrfanView/Paint refused were removed)."""
    run = EXP / 'runs' / box
    stages = run / 'stages'
    cur_inv = read(stages / 'inventory.json') if (stages / 'inventory.json').exists() else {}
    for d in [stages] + sorted((p for p in stages.glob('archive_*') if p.is_dir()), key=lambda p: -p.stat().st_mtime):
        rev, asm = d / 'review.json', d / 'assemble.json'
        if not rev.exists() or not asm.exists():
            continue
        r, a = read(rev), read(asm)
        if r.get('status') != 'complete' or a.get('status') != 'complete' or not r.get('tiff'):
            continue
        tif = Path(r['tiff'])
        if not tif.exists():
            continue
        inv = read(d / 'inventory.json') if (d / 'inventory.json').exists() else cur_inv
        asm_tool = a.get('assembler', '?')
        inv_tool = a.get('inventory_tool') or inv.get('assembler') or asm_tool
        name = f'{box}_10x10x10_bottom_up_{short(asm_tool)}' + ('' if inv_tool == asm_tool else f'_{short(inv_tool)}') + '_big_sheet'
        current = d == stages
        if not current and not any((OUT / f'{name}{ext}').exists() for ext in ('.tif', '.png')):
            continue
        inv_dir = run / f'inventory_{inv_tool}'
        if not inv_dir.exists() and cur_inv.get('assembler') == inv_tool:
            inv_dir = run / 'inventory'
        yield dict(box=box, name=name, tif=tif, png=tif.with_suffix('.png'), review=r, assemble=a, current=current,
                   inventory_tool=inv_tool, flat_failed=flat_failed(inv_dir))
        # the user's minimum piece (fl10_run.py min_piece: sheet_assemble --min-piece-case on this assembly) is
        # published next to the full sheet as the shipped one
        mp, mr = d / 'min_piece.json', d / 'min_review.json'
        if mp.exists() and mr.exists():
            m, q = read(mp), read(mr)
            if (m.get('status') == 'complete' and q.get('status') == 'complete' and q.get('tiff')
                    and m.get('source_run') == a.get('run') and Path(q['tiff']).exists()):
                mname = name[:-len('_big_sheet')] + f"_min{m['minimum_piece_area']:g}_big_sheet"
                if current or any((OUT / f'{mname}{ext}').exists() for ext in ('.tif', '.png')):
                    tif = Path(q['tiff'])
                    yield dict(box=box, name=mname, tif=tif, png=tif.with_suffix('.png'), review=q, assemble=m,
                               current=current, inventory_tool=inv_tool, flat_failed=flat_failed(inv_dir),
                               minimum=m['minimum_piece_area'])


def publish(box):
    """Place the box's sheets; returns its README lines (empty when it has no finished sheet)."""
    lines = []
    for e in entries(box):
        a, r = e['assemble'], e['review']
        if e['current']:
            how = place(e['tif'], OUT / f"{e['name']}.tif")
            png = OUT / f"{e['name']}.png"
            if e['png'].exists():
                how_png = place(e['png'], png)
            elif not png.exists():
                to_png(e['tif'], png)
                how_png = 'converted'
            else:
                how_png = 'kept'
            print(f"{e['name']}: tif {how}, png {how_png}", flush=True)
            label = 'current run'
        else:
            label = 'earlier run, still here'
        if e.get('minimum'):
            label += f", SHIPPED: pieces under {e['minimum']:,.0f} vox^2 dropped from the run above"
        present = ' / '.join(ext for ext in ('.png', '.tif') if (OUT / f"{e['name']}{ext}").exists())
        if e.get('minimum'):
            # a minimum piece removes area on purpose: the whole-box 85% coverage rule is not the sheet's quality
            clean = all(a.get(k) == 0 for k in ('invalid_faces', 'strict_bad_faces', 'overlapping_triangle_pairs'))
            quality = ('geometry qualified' if a.get('geometry_qualified') else
                       'geometry clean (no invalid or strictly bad faces, no overlaps); below the audit\'s 85% whole-box '
                       'coverage by design' if clean else 'NOT geometry qualified')
        else:
            quality = 'geometry qualified' if a.get('geometry_qualified') else 'NOT geometry qualified'
        lines += [
            f"{e['name']}{present}  ({label})",
            f"    {e['box']} 10^3, inventory {short(e['inventory_tool'])}: {100 * a.get('coverage', 0):.3f}% coverage, "
            f"{a.get('continuity_components')} pieces, largest connected {a.get('largest_connected_area', 0) / 1e6:.2f}M vox^2 "
            f"({100 * a.get('largest_share', 0):.2f}%), passing seams {a.get('passing_seams')}, "
            f"{quality}"
            + (f", {e['flat_failed']} chart{'' if e['flat_failed'] == 1 else 's'} refused by the flattener"
               if e['flat_failed'] is not None else ''),
            f"    layout: {'approximate winding ribbon' if r.get('ribbon_retained') else 'assembly layout (ribbon refused)'}"
            + (f", ribbon build {short(r['ribbon_tool'])}" if r.get('ribbon_tool') else ''),
            f"    source run: {a.get('run')}",
            f"    interactive review: {r.get('page') or ('(none: the review page is built only for geometry-qualified layouts)' if not a.get('geometry_qualified') else '(none: ribbon refused)' if not r.get('ribbon_retained') else '(none: page build failed, see qc_review/review_page.log)')}",
            '']
    return lines


def main():
    OUT.mkdir(exist_ok=True)
    boxes = sys.argv[1:] or sorted(p.name for p in (EXP / 'runs').iterdir() if (p / 'stages').is_dir())
    readme = OUT / 'README.txt'
    text = readme.read_text(encoding='utf-8') if readme.exists() else ''
    for box in boxes:
        lines = publish(box)
        if not lines:
            continue
        # one README block per box, replaced in place; other boxes' blocks and other text are kept
        begin, end = f'== {box} (First Letters 10^3, sheet_assemble bottom-up) ==', f'== end {box} =='
        if begin in text:
            head, rest = text.split(begin, 1)
            tail = rest.split(end, 1)[1] if end in rest else ''
            text = head.rstrip('\n') + '\n\n' + tail.lstrip('\n')
        block = [begin,
                 'Native CT texture, 1 pixel per voxel, pieces laid left to right; "flatfix" = inventory build with the',
                 'chart-flattening rescue (docs/chart-flatten-rescue-2026-09-27.md).', ''] + lines + [end, '']
        text = text.rstrip('\n') + '\n\n' + '\n'.join(block)
        print(f'README: {box}: {len(lines) // 6} sheet(s)', flush=True)
    readme.write_text(text.lstrip('\n'), encoding='utf-8')


if __name__ == '__main__':
    main()

