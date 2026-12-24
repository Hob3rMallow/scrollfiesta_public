"""Terminal join checks on the same four synthetic sheets used by the existing global suite."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import csv
import subprocess

import numpy as np

from global_closeup import ROOT,read,save,sha,require
from global_closeup_main_join import inspect_plan,verify_preserved,replay_clock
from global_closeup_join_sides import recount_sides
from global_closeup_metrics import MAP
from global_closeup_mode import parse_args
from global_closeup_record import publication_campaign
from global_closeup_test import main_join_fixture,physical_fixture


def rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Accepted an invalid preservation replay")


def profiles(exe):
    args=['--source','example','--out','test']
    lab=[*args,'--experimental','--exe',str(exe),'--preserve-joins']
    rejected(lambda:parse_args(lab))
    assert parse_args([*lab,'--converge']).preserve_joins
    from global_closeup_record import resolve
    original,profile=resolve()
    profile['campaign'].pop('preserve_joins',None)
    with patch('global_closeup_record.resolve',return_value=(original,profile)):
        assert not parse_args(args).preserve_joins
        rejected(lambda:parse_args([*args,'--preserve-joins']))
        profile['campaign']['preserve_joins']=True
        selected=parse_args(args)
        assert selected.preserve_joins and selected.converge and selected.recovery_passes==6


def test_selection(root,exe,profile=None):
    """Only the validated final outcome can be selected for a preserved campaign."""
    role=profile or dict(sha256=sha(exe),campaign=dict(preserve_joins=True),
                         libraries={'global_closeup_pixels.dll':sha(exe.with_name('global_closeup_pixels.dll'))})
    assert role['campaign']['preserve_joins'] and role['sha256']==sha(exe)
    contract=dict(role['campaign'],sha256=role['sha256'],source='synthetic')
    old=root/'previous'
    folder=root/'preserved_joins'
    trial=folder/'partition/assembly'
    prior=old/'partition/assembly'
    for atlas in (prior,trial):
        (atlas/'census').mkdir(parents=True)
        save(atlas/'census/census.json',dict(charts=4))
        save(atlas/'score.json',dict(covered=640000))
    save(old/'result.json',dict(atlas=str(prior)))
    save(root/'campaign.json',dict(contract=contract))
    save(old/'campaign.json',dict(contract=contract))
    origin=sha(old/'result.json')
    save(folder/'campaign.json',dict(contract=contract,preserved=True,replay_from_source=True,
         control=str(old),old_result=origin,binary=role['sha256']))
    for name in ('replay.json','replay_events.i32','map.bin','joints.bin'):
        (trial/name).write_bytes(name.encode())
    for n in (0,1):
        selected,atlas=(folder,trial) if n else (old,prior)
        if n:
            (folder/'unchanged.json').unlink()
            save(folder/'result.json',dict(atlas=str(trial)))
        else:
            save(folder/'unchanged.json',dict(parent=origin))
        joins=dict(joined=n,new_joints=2*n,max_depth=6,replay=sha(trial/'replay.json'),
                   events=sha(trial/'replay_events.i32'),map=sha(trial/'map.bin'),seams=sha(trial/'joints.bin'))
        save(folder/'joins.json',joins)
        note=dict(campaign=str(folder),prior=origin,joined=n,links=2*n,receipt=sha(folder/'joins.json'))
        if n:
            save(folder/'preservation.json',dict(receipt=note['receipt'],retained_losses=0,
                 split_groups=0,demoted_groups=0,strip_losses=0))
            save(folder/'final_replay.json',dict(binary=role['sha256'],score=sha(trial/'score.json'),
                 map=joins['map'],seams=joins['seams'],sides=dict(groups=2,raster=role['libraries']['global_closeup_pixels.dll'])))
            note.update(preservation=sha(folder/'preservation.json'),final_replay=sha(folder/'final_replay.json'))
        save(root/'recovery.json',dict(selected_campaign=str(selected),atlas=str(atlas),preserved_joins=note,
             result_sha256=sha(selected/'result.json'),census_sha256=sha(atlas/'census/census.json'),
             review=dict(review_lines=1),readback=dict(total=640000)))
        for requested in (root,selected):
            assert publication_campaign(requested,role)==selected
        rejected(lambda:publication_campaign(old if n else folder,role))
        original=read(root/'recovery.json')
        incomplete=original.copy()
        del incomplete['preserved_joins']
        save(root/'recovery.json',incomplete)
        rejected(lambda:publication_campaign(root,role))
        save(root/'recovery.json',original)
        for path in [atlas/'census/census.json',selected/'campaign.json',selected/'result.json',
                     trial/'replay_events.i32',folder/'joins.json',folder/('final_replay.json' if n else 'unchanged.json')]:
            original=path.read_bytes()
            save(path,dict(contract=dict(contract,radius=12)))
            rejected(lambda:publication_campaign(root,role))
            path.write_bytes(original)


def fragment_fixture(exe,base,d,threads,run,boundary=False,branches=False,coupled=False,paired=False,combined=False):
    """Four 160k sheets share measured rims. None is a main in isolation."""
    prior=d/'loose'
    prior.mkdir()
    proposals=d/'proposals.bin'
    saved=proposals.read_bytes()
    try:
        proposals.write_bytes(b'')
        run('stitch',base,d,prior,threads)
    finally:
        proposals.write_bytes(saved)

    def export(atlas):
        run('atlas',base,d,atlas,threads)
        audit=atlas/'validation'
        audit.mkdir()
        run('audit',atlas,audit,threads)
        assert not read(audit/'audit.json')['remaining_conflicts']
        metrics=read(atlas/'result/coverage.json')
        save(atlas/'score.json',dict(export=metrics,mesh=read(atlas/'result/summary.json'),
             retention=dict(credited_pixels=metrics['credited_pixels'])))
        return metrics

    original=export(prior)
    assert original['retained_pixels']==640000 and original['credited_pixels']==0
    operations=['join-replayed','join-replayed-grid','join-replayed-fragments']
    result=[]
    if boundary:
        operations.append('join-replayed-boundary')
        if branches:
            operations.append('join-replayed-branches')
        if coupled:
            operations.append('join-replayed-coupled')
        if paired:
            operations.append('join-replayed-paired')
        if combined:
            operations.append('join-replayed-combined')
        if not (d/'ancestor.i32').exists():
            np.arange(len(np.fromfile(prior/'map.bin',MAP)),dtype='<i4').tofile(d/'ancestor.i32')
        for name in ('excluded.i32','split_corners.u32','split_diagonals.i32'):
            if not (d/name).exists():
                (d/name).write_bytes(b'')
    for operation in operations:
        trial=d/operation
        trial.mkdir()
        replay_clock(prior,trial,write=True)
        run(operation,base,prior,trial,threads,read(prior/'plan.json')['before'])
        summary=inspect_plan(prior,trial,True,preserved=True)
        if operation in ('join-replayed','join-replayed-grid'):
            assert not summary['joined']
            continue
        assert 1<=summary['joined']<=2
        assert export(trial)['retained_pixels']==original['retained_pixels']
        save(trial.parents[1]/'joins.json',summary)
        rejected(lambda:verify_preserved(prior,trial,summary))
        receipt=verify_preserved(prior,trial,summary,fragments=True)
        assert receipt['fragment_pairs']==summary['joined']
        sides=recount_sides(prior,trial,exe.with_name('global_closeup_pixels.dll'))
        assert sides['groups']==2*summary['joined']
        assert all(r['prior']==r['exported']==160000 for r in sides['components'])
        digests=[sha(trial/k) for k in ('map.bin','joints.bin','main_joins.csv','result/global_surface.vmesh')]
        if operation in ('join-replayed-boundary','join-replayed-branches','join-replayed-coupled','join-replayed-paired',
                         'join-replayed-combined'):
            assert result[:4]==digests
            for k in ('boundary_fits.csv','boundary_moves.csv'):
                assert len((trial/k).read_text().splitlines())==1
                digests.append(sha(trial/k))
            if operation!='join-replayed-boundary':
                assert result[4:10]==digests
                assert len((trial/'branches.csv').read_text().splitlines())==1
                digests.append(sha(trial/'branches.csv'))
                if operation!='join-replayed-branches':
                    assert result[10:17]==digests
        result.extend(digests)
    return result


def exercise(exe,root,threads,grid=False,boundary=False,branches=False,coupled=False,paired=False,combined=False):
    def run(*args):
        proc=subprocess.run([str(exe),*map(str,args)],capture_output=True,text=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout[-800:]+proc.stderr[-800:])
    physical_fixture(root,run,threads)
    main_join_fixture(root,run,threads)
    base=root/'main_join'
    d=base/'rims'
    save(d/'source.json',dict(parent=str(base)))
    digests=[]
    for case in ('before','sixth','one_pair'):
        prior=d/case
        trial=d/('preserve_'+case)
        trial.mkdir()
        run('join-preserved',base,prior,trial,threads,read(prior/'plan.json')['before'])
        summary=inspect_plan(prior,trial,True)
        if case=='sixth':
            assert summary['joined']==0 and all(sha(prior/k)==sha(trial/k) for k in ('map.bin','joints.bin'))
            # A proof from the incoming sections permits the same
            # contacts earlier. Manually edited ages must fail readback.
            trial=d/'replayed'
            trial.mkdir()
            replay_clock(prior,trial,write=True)
            run('join-replayed',base,prior,trial,threads,read(prior/'plan.json')['before'])
            summary=inspect_plan(prior,trial,True,preserved=True)
            assert summary['max_depth']==2
            for name in ('replay_events.i32','replay_depth.i32'):
                path=trial/name
                data=path.read_bytes()
                path.write_bytes(bytes(len(data)))
                rejected(lambda:inspect_plan(prior,trial,True,preserved=True))
                path.write_bytes(data)
            digests.append(summary['events'])
        assert summary['joined']==1 and summary['new_joints']>=2 and summary['max_depth']<=6
        run('atlas',base,d,trial,threads)
        audit=trial/'validation'
        audit.mkdir()
        run('audit',trial,audit,threads)
        assert not read(audit/'audit.json')['remaining_conflicts']
        for atlas in (prior,trial):
            metrics=read(atlas/'result/coverage.json')
            save(atlas/'score.json',dict(export=metrics,retention=dict(credited_pixels=metrics['credited_pixels'])))
        save(trial.parents[1]/'joins.json',summary)
        receipt=verify_preserved(prior,trial,summary)
        if case=='sixth':
            score=read(trial/'score.json')
            score['mesh']=read(trial/'result/summary.json')
            save(trial/'score.json',score)
            sides=recount_sides(prior,trial,exe.with_name('global_closeup_pixels.dll'))
            assert sides['groups']==2 and all(r['prior']==r['exported']==320000 for r in sides['components'])
        assert receipt['retained_before']==receipt['retained_after']==640000
        assert receipt['additional_credit']==(160000 if case=='one_pair' else 0)
        digests.extend(sha(trial/k) for k in ('map.bin','joints.bin','main_joins.csv','result/global_surface.vmesh'))
        # A missing pixel on another group cannot be compensated by a gain.
        path=trial/'result/components.csv'
        saved=path.read_bytes()
        with path.open(newline='') as stream:
            table=list(csv.DictReader(stream))
        table[0]['rerasterized_pixels']=int(table[0]['rerasterized_pixels'])-1
        if len(table)>1:
            table[1]['rerasterized_pixels']=int(table[1]['rerasterized_pixels'])+1
        with path.open('w',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        rejected(lambda:verify_preserved(prior,trial,summary))
        path.write_bytes(saved)
        path=trial/'map.bin'
        mapping=np.fromfile(path,MAP)
        mapping['depth'][0]=7
        mapping.tofile(path)
        rejected(lambda:inspect_plan(prior,trial,True))
    if grid:
        digests.extend(fragment_fixture(exe,base,d,threads,run,boundary,branches,coupled,paired,combined))
    return digests


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('exe',type=Path)
    cli.add_argument('--grid',action='store_true',help='Also check the opt-in grid and fragment operations')
    cli.add_argument('--boundary',action='store_true',help='Also verify terminal fitting preserves successful rigid joins')
    cli.add_argument('--branches',action='store_true',help='Include the terminal rigid branch search')
    cli.add_argument('--coupled',action='store_true',help='Include the terminal coupled fit')
    cli.add_argument('--paired',action='store_true',help='Try two separated rim contacts after the coupled fit')
    cli.add_argument('--combined',action='store_true',help='Try a coupled fit away from rigid branch anchors')
    args=cli.parse_args()
    exe=args.exe.resolve(strict=True)
    profiles(exe)
    with TemporaryDirectory(dir=ROOT/'selftest',prefix='preserved_selection_') as d:
        test_selection(Path(d),exe)
    results=[]
    for threads in (1,4):
        with TemporaryDirectory(dir=ROOT/'selftest',prefix='preserved_join_') as d:
            paired=args.paired or args.combined
            coupled=args.coupled or paired
            branches=args.branches or coupled
            boundary=args.boundary or branches
            results.append(exercise(exe,Path(d),threads,args.grid or boundary,boundary,branches,coupled,paired,args.combined))
    require(results[0]==results[1],'Schedule-dependent intact joins')
    print('Preserved join, prior area, depth, eligibility, profile and determinism checks passed.')


if __name__=='__main__':
    main()
