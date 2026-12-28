"""Check a reconstruction for lateral crop risk before reusing its work box.

Read the chart index via the close-up storage resolver. Suggest only chunk-aligned
translations that retain all measured extents. A proposal still needs scan review.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def check(job, low, high, margin=6):
    step = int(job['chunk_size'])
    box = np.array(job['box_zyx'], dtype=int).reshape(3, 2)
    shape = np.asarray(job['shape'], dtype=int)
    if (step <= 0 or not 0 <= margin < step or np.any(box % step)
            or np.any(box[:, 0] >= box[:, 1]) or np.any(box[:, 0] < 0)
            or shape.shape != (3,) or np.any(box[:, 1] > shape)):
        raise ValueError('Invalid scan geometry or margin')
    low, high = np.asarray(low), np.asarray(high)
    if (not len(low) or low.shape != (len(low), 3) or low.shape != high.shape
            or not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high)):
        raise ValueError('Invalid or empty chart extent table')
    bounds = np.column_stack((low.min(0), high.max(0))).astype(float)
    if (np.any(bounds[:, 0] < box[:, 0]-1) or np.any(bounds[:, 1] > box[:, 1]+1)):
        raise ValueError('Chart bounds inconsistent with source job')
    updated = box.copy()
    contacts, unresolved = {}, []
    for axis, label in ((1, 'Y'), (2, 'X')):
        a, b = box[axis]
        before = int(np.count_nonzero(low[:, axis] <= a+margin))
        after = int(np.count_nonzero(high[:, axis] >= b-margin))
        contacts[label] = dict(low=before, high=after)
        if not (before or after):
            continue
        # Maximize the smaller remaining clearance with one full context
        # chunk on both sides. Never slide the Z interval to hide a cut.
        starts = np.arange(step, shape[axis]-(b-a)-step+1, step)
        if len(starts):
            clearance = np.minimum(bounds[axis, 0]-starts, starts+(b-a)-bounds[axis, 1])
            best = int(clearance.argmax())
            if clearance[best] > margin:
                updated[axis] += starts[best]-a
                continue
        unresolved.append(label)
    risk = any(sum(pair.values()) for pair in contacts.values())
    result = dict(charts=len(low), bounds_zyx=bounds.tolist(), margin=margin,
                  box_zyx=box.ravel().tolist(), contacts=contacts, crop_risk=risk,
                  unresolved_axes=unresolved, proposal=None)
    if risk and not unresolved:
        halo = updated+np.array([-step, step])
        if np.any(halo[:, 0] < 0) or np.any(halo[:, 1] > shape):
            raise ValueError('Source cannot support a full context chunk')
        result['proposal'] = dict(target_bbox_l0_zyx=updated.ravel().tolist(),
                                  bbox_l0_zyx=halo.ravel().tolist(),
                                  centre_zyx=updated.mean(1).astype(int).tolist(),
                                  shift_chunks_zyx=((updated[:, 0]-box[:, 0])//step).tolist())
    return result


def audit(job_path, review, margin):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'first_letters'))
    from trailfill_guard import INDEX, chart_index

    job = json.loads(job_path.read_bytes())
    mesh, rows, _, _ = chart_index(review)
    with Path(str(mesh)+'.chartidx').open('rb') as stream:
        if INDEX.unpack(stream.read(INDEX.size))[-2] != int(mesh.stat().st_mtime):
            raise ValueError('Stale chart index')
    report = check(job, rows['lo'], rows['hi'], margin)
    report.update(job=str(job_path), review=str(review), mesh=str(mesh),
                  scan=job.get('source'), voxel_um=job.get('voxel_um'))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path, help='Source job.json with box_zyx and shape')
    parser.add_argument('review', type=Path)
    parser.add_argument('--margin', type=float, default=6)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = audit(args.job, args.review, args.margin)
    data = json.dumps(report, indent=2)+'\n'
    if args.out:
        args.out.write_text(data, encoding='utf-8')
    print(data, end='')
    return 1 if report['crop_risk'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
