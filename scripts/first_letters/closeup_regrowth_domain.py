"""Independent read-only audit of the explicitly versioned regrowth mask.

This module does not qualify geometry or change the existing v1 domain policy.
The v2 optional proposal domain never replaces the original required footprint.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/first_letters'))
from fiber_preservation import read_vmesh
import closeup_final_recovery as recovery

POLICY = 'supported-regrowth-domain-v2'
REQUIRED_POLICY = 'prior_incident_material_plus_enclosed_gaps'
GRID_PX = 2
REACH_PX = 160


def active_vertices(faces, count):
    if np.ndim(faces)!=2 or np.shape(faces)[1]!=3 or np.asarray(faces).dtype.kind not in 'iu':
        raise ValueError('Expected integer triangle connectivity')
    active = np.zeros(count, bool)
    for first in range(0, len(faces), 65536):
        band = np.asarray(faces[first:first+65536])
        if band.min()<0 or band.max()>=count:
            raise ValueError('Face index outside source vertices')
        active[band] = True
    return active


def derive(frame, faces, attributes):
    frame = np.asarray(frame)
    attributes = np.asarray(attributes)
    if frame.shape!=(len(attributes), 2) or not np.isfinite(frame).all():
        raise ValueError('Invalid original frame')
    if not np.isin(attributes, (1, 2, 3)).all():
        raise ValueError('Unknown original material attributes')
    active = active_vertices(faces, len(frame))
    if not active.any():
        raise ValueError('No incident source material')
    material = frame[active]
    low, high = material.min(0)-GRID_PX, material.max(0)+GRID_PX
    ij = np.rint((frame-low)/GRID_PX).astype('i8')
    if not np.allclose(frame[active], low+GRID_PX*ij[active], rtol=0, atol=1e-5):
        raise ValueError('Source does not have its original regular frame')
    shape = tuple((ij[active].max(0)+2)[::-1])
    footprint = np.zeros(shape, bool)
    footprint[ij[active, 1], ij[active, 0]] = True
    required = binary_fill_holes(footprint, structure=np.ones((3, 3)))
    donor_vertices = active & np.isin(attributes, (1, 3))
    donors = np.zeros(shape, bool)
    donors[ij[donor_vertices, 1], ij[donor_vertices, 0]] = True
    distance = distance_transform_edt(~donors, sampling=GRID_PX) if donors.any() else np.full(shape, np.inf)
    interior = np.zeros(shape, bool)
    interior[1:-1, 1:-1] = True
    allowed = required | (interior & (distance<=REACH_PX))
    counts = dict(policy=POLICY, required_policy=REQUIRED_POLICY, reach_px=REACH_PX,
        source_frame_bounds=[*(low+GRID_PX).tolist(), *(high-GRID_PX).tolist()],
        required_nodes=int(required.sum()), required_enclosed_gap_nodes=int((required & ~footprint).sum()),
        original_incident_nodes=int(footprint.sum()), data_donors=int(donors.sum()),
        added_nodes=int((allowed & ~required).sum()), nodes=int(allowed.sum()),
        required_beyond_reach=int((required & (distance>REACH_PX)).sum()), optional_added_nodes=True)
    return dict(counts=counts, low=low, active=active, required=required, allowed=allowed,
                distance=distance, donor_vertices=donor_vertices)


def verify_native(model, native):
    if not isinstance(native, dict):
        raise ValueError('Native v2 domain report is required')
    expected = model['counts']
    if native.get('optional_added_nodes') is not True:
        raise ValueError('V2 regrowth nodes must remain optional proposal coverage')
    for key in ('policy', 'required_policy', 'reach_px', 'source_frame_bounds', 'required_nodes',
                'required_enclosed_gap_nodes', 'data_donors', 'added_nodes', 'nodes', 'required_beyond_reach',
                'optional_added_nodes'):
        if native.get(key)!=expected[key]:
            raise ValueError('Native regrowth domain disagrees with independent source mask: '+key)


def inspect_candidate(model, frame, faces, source_map):
    frame = np.asarray(frame)
    source_map = np.asarray(source_map)
    if frame.shape!=(len(source_map), 2) or not np.isfinite(frame).all():
        raise ValueError('Incomplete candidate frame or source map')
    if source_map.ndim!=1 or source_map.dtype.kind not in 'iu':
        raise ValueError('Expected integer original vertex lineage')
    if np.any(source_map < -1) or np.any(source_map>=len(model['active'])):
        raise ValueError('Invalid original vertex lineage')
    active = active_vertices(faces, len(frame))
    nodes = np.flatnonzero(active)
    coordinates = frame[nodes]
    ij = np.rint((coordinates-model['low'])/GRID_PX).astype('i8')
    regular = np.all(np.abs(coordinates-(model['low']+GRID_PX*ij))<=1e-5, axis=1)
    shape = model['allowed'].shape
    inside = regular & (ij[:, 0]>=0) & (ij[:, 1]>=0) & (ij[:, 0]<shape[1]) & (ij[:, 1]<shape[0])
    occupied = np.zeros(shape, bool)
    occupied[ij[inside, 1], ij[inside, 0]] = True
    allowed = np.zeros(len(nodes), bool)
    allowed[inside] = model['allowed'][ij[inside, 1], ij[inside, 0]]
    generated = source_map[nodes]<0
    mapped = ~generated
    orphan = mapped.copy()
    orphan[mapped] = ~model['active'][source_map[nodes[mapped]]]
    orphan[generated] = False
    missing = int((model['required'] & ~occupied).sum())
    outside = int((generated & ~allowed).sum())
    new = occupied & ~model['required']
    result = dict(policy=POLICY, grid_px=GRID_PX, **{k:v for k,v in model['counts'].items() if k!='policy'},
        missing_required_nodes=missing, new_nodes_outside_allowed_domain=outside,
        active_generated_vertices=int(generated.sum()), occupied_optional_nodes=int(new.sum()),
        inactive_optional_nodes=int((model['allowed'] & ~model['required'] & ~occupied).sum()),
        original_orphans_newly_incident=int(np.unique(source_map[nodes[orphan]]).size),
        irregular_active_frame_nodes=int((~regular).sum()),
        maximum_optional_data_distance=float(model['distance'][new].max()) if new.any() else 0.,
        passed=missing==0 and outside==0 and not orphan.any() and regular.all())
    result['passed'] = bool(result['passed'])
    return result


def audit(source, candidate):
    source, candidate = Path(source), Path(candidate)
    sx, sf, su = read_vmesh(str(source)+'_surface.vmesh')
    cx, cf, _ = read_vmesh(str(candidate)+'_surface.vmesh')
    attr = np.memmap(str(source)+'_surface_attr.u8', 'u1', mode='r', shape=(len(sx),))
    frame_path = Path(str(candidate)+recovery.FRAME_SUFFIX)
    map_path = Path(str(candidate)+recovery.MAP_SUFFIX)
    if frame_path.stat().st_size!=len(cx)*16 or map_path.stat().st_size!=len(cx)*4:
        raise ValueError('Incomplete candidate frame/source map')
    frame = np.memmap(frame_path, '<f8', mode='r', shape=(len(cx), 2))
    source_map = np.memmap(map_path, '<i4', mode='r', shape=(len(cx),))
    native_path = Path(str(candidate)+'_surface_report.json')
    native = recovery.read(native_path)
    source_frame_path = Path(str(source)+recovery.FRAME_SUFFIX)
    if source_frame_path.exists():
        if source_frame_path.stat().st_size!=len(sx)*16:
            raise ValueError('Incomplete original source frame')
        su = np.memmap(source_frame_path, '<f8', mode='r', shape=(len(sx), 2))
    model = derive(su, sf, attr)
    verify_native(model, native.get('domain'))
    domain = inspect_candidate(model, frame, cf, source_map)
    return dict(schema='closeup-supported-regrowth-domain-readonly-v2', source=str(source), candidate=str(candidate),
        source_files=[recovery.file_record(Path(str(source)+suffix)) for suffix in ('_surface.vmesh','_surface_attr.u8')],
        provenance_frame=recovery.file_record(frame_path), provenance_source_map=recovery.file_record(map_path),
        native_report=recovery.file_record(native_path), domain=domain,
        mask_policy_passed=domain['passed'], recovery_qualified=False,
        remaining_checks='Exact DATA/face preservation, component continuation witnesses, topology, no holes, contact, material overlap, metric, fiber and final signal gates remain separate requirements.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.source, args.candidate)
    args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report['domain'], indent=2))
