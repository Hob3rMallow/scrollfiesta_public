"""Reject stale or incomplete plans before the first derived sheet is written."""
from sheet_trail_grid import Path, need, read, sha


def check_pins(plan):
    pins = plan['engines']
    required = {'asm_ribbon', 'ink_closeup', 'vc_render', 'joined_sheet_trailfill',
                'closeup_trailfill', 'closeup_trailfill_export'}
    need(required <= pins.keys(), ('missing engines', sorted(required - pins.keys())))
    for role in required:
        pin = pins[role]
        need(Path(pin['path']).is_absolute() and sha(pin['path']) == pin['sha256'], role)


def require_qualified_assembly(plan, *, verify_payload=False):
    """A completed diagnostic proposal is not permission to render or publish it."""
    run_dir = Path(plan.get('assembly_run') or plan['exp'])
    asm = run_dir / 'assembly'
    # The review runs after the assembly job ENDED (any state): its analysis tail (selection bakes, sheet PNGs) may fail
    # while the assembly itself is good, so judge the assembly by its own record. run_layer_assembly renames a first
    # pass to pass1_assembly/ and re-runs into assembly/ when it plans a contact split: the last assembly pass must pass.
    layer = run_dir / 'run_layer_assembly.json'
    bottom_up = run_dir / 'bottom_up_first_pass.json'
    path = asm / 'stage7_audit.json'
    continuations = {'chart_repair_continuation_sha256', 'checkpoint_qualification_sha256'}.intersection(plan)
    continuation = bool(continuations)
    if continuation or plan.get('assembly_audit_waiver'):
        raise ValueError('A completed assembly with an unwaived audit is required')
    elif layer.exists() or not bottom_up.exists():
        rec = read(layer)
        done = {s['stage']: s['exit_code'] for s in rec.get('stages', [])}
        final = 'assembly_contact_split' if 'inventory_contact_split' in done else 'assembly'
        if done.get(final) != 0:
            raise ValueError(f'the assembly did not finish: {final} -> {done.get(final)}')
    else:
        # 2026-11-02 (vesuvius-c-28, PHerc1203 Big Sheet parity): a BOTTOM-UP first pass writes no layer-assembly record.
        # bottom_up_first_pass.json names its steps (the bottom-up, then the final fused-wall cut over its stored proposal
        # into <run>/assembly) with their exit codes; every step must have finished, and the audit below decides the rest.
        rec = read(bottom_up)
        steps = rec.get('steps') or []
        if rec.get('schema') != 'bottom-up-first-pass-v1' or not steps or any(s.get('exit_code') != 0 for s in steps):
            raise ValueError(f'the bottom-up first pass did not finish: {[(s.get("step"), s.get("exit_code")) for s in steps]}')
    if not continuation:
        audit = read(path)
    contract = (audit.get('schema') == 'native-original-field-v2' and
                all(audit.get(key) is True for key in ('audit_complete', 'source_preserved', 'contact_walk_complete')) and
                audit.get('contact_policy') == 'original_boundary_overlap_width_v1' and
                audit.get('contact_tolerance_vox') == 4)
    if contract and audit.get('geometry_qualified') is True:
        return audit
    raise ValueError(f'Assembly did not pass the source, contact and geometry audit at {path}')
