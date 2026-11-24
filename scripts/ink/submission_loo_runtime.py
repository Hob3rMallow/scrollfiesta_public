"""Run a campaign's exact pinned Python bytes while retaining logical repo paths."""
from __future__ import annotations
import argparse
import hashlib
import importlib.abc
import importlib.machinery
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def training_sheet_policy(module,run,bundle):
    """Derive ownership from the frozen workspace and actual eligible regions."""
    import sheet_colour_mask as SCM
    manifest_path=next((p/'refresh/manifest.json' for p in (run,*run.parents)
                        if (p/'refresh/manifest.json').is_file()),None)
    if manifest_path is None:return None,{}
    manifest=module.I.read(manifest_path)
    proof=run/'inner_holdout.json'
    if proof.is_file():
        counts=module.I.read(proof)['regions'];ink_key='ink'
    else:
        proof=manifest_path.parents[1]/'filter_certificate.json'
        if not proof.is_file():return None,{}
        counts=module.I.read(proof)['regions'];ink_key='after_ink'
    boxes=set();sources={}
    for name,count in counts.items():
        if not (count[ink_key] or count['notink']):continue
        if name not in manifest['regions']:raise ValueError('Training proof names an unfrozen region')
        reg=module.I.read(Path(manifest['frozen_workspace'])/'regions'/name/'region.json')
        spec=SCM.setting(reg)
        if spec is not None:
            boxes.add(reg['box']);sources[reg['box']]=spec
    policy=dict(policy=SCM.POLICY,boxes=sorted(boxes)) if boxes else None
    evidence=dict(manifest_sha256=sha(manifest_path),proof_sha256=sha(proof),sources=sources)
    if SCM.CONFIG.is_file():evidence['configuration_sha256']=sha(SCM.CONFIG)
    return policy,evidence


def validate_training_mask(base,model,recipe,receipt,expected_policy):
    """Accept only the declared recipe/ownership transformation of the base mask."""
    import readerv2_annotate as A
    import turnmask as TM
    import sheet_colour_mask as SCM
    original=A.turn_declaration(base);expected=original
    noise=recipe.get('training_turn_mask_noise')
    if noise is not None:
        if noise not in ('rng','hash'):raise ValueError('Unsupported pinned turn-mask noise')
        checked=TM.check_declaration(expected)
        expected=TM.declaration(dict(checked['params'],NOISE_KIND=noise),checked['kc'],checked['depth'])
    if expected_policy is not None:
        if noise=='rng':raise ValueError('Sheet ownership conflicts with pinned rng fill')
        expected=SCM.training_mask(expected,True);noise='hash'
    if model.get('sheet_colour_mask')!=expected_policy:
        raise ValueError('Checkpoint sheet ownership differs from its eligible frozen regions')
    if model.get('turn_mask')!=expected:
        raise ValueError('Checkpoint turn mask differs from the exact training policy')
    if model['finetune'].get('training_turn_mask_noise')!=noise or receipt.get('training_turn_mask_noise')!=noise:
        raise ValueError('Checkpoint or receipt declares different training mask fill')
    return dict(base_turn_mask=original,expected_turn_mask=expected,sheet_colour_mask=expected_policy,
                training_turn_mask_noise=noise,turn_mask_matches_upgraded_base=expected==original,
                turn_mask_matches_training_policy=True)


def validate_plain_checkpoint(module,run,bundle):
    """Validate plain or GMM fits without altering weights or the frozen recipe.

    Plain scorers omit the optional robust field. Sheet-aware fits preserve the
    base caps and thresholds but use the declared coordinate-stable fill.
    """
    import torch
    import readerv2_annotate as A
    fold=run/bundle['scroll']/'fold_all';model=torch.load(fold/'model.pth',map_location='cpu',weights_only=False)
    base=torch.load(module.ROOT/bundle['base']['checkpoint'],map_location='cpu',weights_only=False)
    tune=model['finetune'];recipe=module.I.read(run/'recipe.json');receipt=module.I.read(fold/'receipt.json')
    if not recipe['robust'] and (tune.get('robust') or receipt.get('robust')):
        raise ValueError('Plain scorer unexpectedly enabled robust training')
    if any((tune.get('robust') or {}).get(k)!=v for k,v in recipe['robust'].items()):
        raise ValueError('Saved checkpoint robust recipe differs')
    module.validate_receipt(receipt,bundle)
    if model['step']!=A.STEPS or tune['steps']!=A.STEPS or tune['fold']!='all' or tune['scroll']!=bundle['scroll']:
        raise ValueError('Incomplete plain scorer checkpoint')
    if tune['optimizer']!=A.OPTIMIZER or tune['lr']!=A.LR_ADAMW:
        raise ValueError('Plain scorer optimizer differs')
    policy,policy_evidence=training_sheet_policy(module,run,bundle)
    mask_check=validate_training_mask(base,model,recipe,receipt,policy)
    if not all(torch.isfinite(t).all().item() for t in model['model'].values() if t.is_floating_point()):
        raise ValueError('Nonfinite plain scorer parameters')
    history=[json.loads(line) for line in (fold/'train_log.jsonl').read_text().splitlines() if line.strip()]
    if (len(history)!=A.STEPS or [row['step'] for row in history]!=list(range(A.STEPS))
            or not all(math.isfinite(float(row[k])) for row in history for k in ('loss','grad_norm'))):
        raise ValueError('Incomplete or nonfinite plain scorer history')
    module.write(run/'checkpoint_validation.json',dict(run=run.name,scroll=bundle['scroll'],steps=A.STEPS,
        checkpoint_sha256=sha(fold/'model.pth'),base_sha256=bundle['base']['sha256'],
        all_floating_tensors_finite=True,all_losses_and_gradients_finite=True,**mask_check,
        mask_policy_evidence=policy_evidence,validator_sha256=sha(__file__),
        optimizer=tune['optimizer'],lr=tune['lr'],robust=tune.get('robust')))


class FrozenLoader(importlib.machinery.SourceFileLoader):
    def __init__(self,name,path,record,finder):
        super().__init__(name,path);self.record=record;self.finder=finder

    def get_code(self,fullname):
        frozen=self.finder.root/self.record['frozen'];data=frozen.read_bytes()
        if hashlib.sha256(data).hexdigest()!=self.record['sha256']:raise ValueError('Frozen Python file changed: '+str(frozen))
        return compile(data,self.path,'exec',dont_inherit=True)

    def exec_module(self,module):
        super().exec_module(module)
        if module.__name__=='annotation_series_worker':
            original=module.verify_files
            def verify(files):
                remaining={}
                for rel,expected in files.items():
                    record=self.finder.files.get(rel)
                    if record:
                        if expected!=record['sha256'] or sha(self.finder.root/record['frozen'])!=expected:
                            raise ValueError('Pinned Python differs from the training bundle: '+rel)
                    else:remaining[rel]=expected
                original(remaining)
            module.verify_files=verify
            def checkpoint(run,bundle):
                return validate_plain_checkpoint(module,run,bundle)
            module.validate_checkpoint=checkpoint


class FrozenFinder(importlib.abc.MetaPathFinder):
    def __init__(self,root,files):
        self.root=Path(root).resolve();self.files=files

    def find_spec(self,fullname,path=None,target=None):
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None or not spec.origin:return None
        try:rel=Path(spec.origin).resolve().relative_to(self.root).as_posix()
        except ValueError:return None
        record=self.files.get(rel)
        if not record:return None
        spec.loader=FrozenLoader(fullname,spec.origin,record,self)
        return spec


def install(binding,root=ROOT):
    binding=Path(binding);root=Path(root).resolve();record=json.loads(binding.read_text())
    for rel,item in record['files'].items():
        if sha(root/item['frozen'])!=item['sha256']:raise ValueError('Frozen code changed: '+rel)
        # Installation must precede imports, so no live module can remain in use.
        for module in tuple(sys.modules.values()):
            file=getattr(module,'__file__',None)
            if file and Path(file).resolve()==(root/rel).resolve():
                raise ValueError('Install frozen code before importing '+rel)
    finder=FrozenFinder(root,record['files']);sys.meta_path.insert(0,finder)
    return finder


def compute(binding,run):
    sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/ink'),str(ROOT/'scripts/first_letters')]
    install(binding)
    import submission_loo_filter as F
    from workspace_lock import write_json_atomic as write
    write(run/'label_contradictions/runtime_binding.json',dict(binding=str(Path(binding).relative_to(ROOT)),
        binding_sha256=sha(binding),runner=str(Path(__file__).relative_to(ROOT)),runner_sha256=sha(__file__),
        validation_compatibility='Plain scoring checkpoints omit optional finetune.robust; validate disabled robust mode without editing checkpoint bytes',
        imports='Exact pinned Python bytes; logical source paths retained; live shared code untouched'))
    F.compute(run)


def schedule(config):
    sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/ink')]
    import toolchain_env as TE
    import ink_refresh as I
    from workspace_lock import write_json_atomic as write
    cfg=I.read(config);out=ROOT/cfg['output'];path=out/'filter_jobs.json';jobs=I.read(path)
    worker = TE.ssh_worker(cfg.get('machine'))
    backup=out/'filter_jobs_before_code_binding.json'
    if not backup.exists():write(backup,jobs)
    baseline=I.read(out/'worker_jobs.json');runs=I.read(out/'runs.json')['candidates']
    report=I.read(out/'report_jobs.json');pub=I.read(out/'publication_jobs.json')
    binding=out/'code_binding.json';pinned=I.read(binding);created=out/'runtime_jobs.json'
    replacements=I.read(created) if created.exists() else {}
    def retry(job,after=None):
        rec=I.api(f'jobs/{job}')
        if rec['state'] in ('failed','blocked','cancelled'):
            I.api(f'jobs/{job}/requeue',dict(after=after if after is not None else rec['after'],
                reason='Use exact original Python bytes from the campaign code snapshot'))
        elif after is not None and rec['after']!=after:
            if rec['state'] not in ('queued','held'):raise ValueError('Do not modify an active job')
            I.api(f'jobs/{job}/cancel',{});I.api(f'jobs/{job}/requeue',dict(after=after,reason='Pinned campaign runtime'))
    retry(baseline['validate:5'])
    for n in range(1,6):
        key=f'compute:{n}';run=Path(runs[str(n)]);folder=run/'label_contradictions'
        listing=set((folder/'push.txt').read_text().splitlines())
        listing.update(item['frozen'] for item in pinned['files'].values())
        listing.add(binding.relative_to(ROOT).as_posix())
        push=folder/'push_runtime.txt';push.write_text('\n'.join(sorted(listing))+'\n')
        if key not in replacements:
            rec=I.api(f'jobs/{jobs[key]}')
            if rec['state'] in ('running','starting'):raise ValueError('Wait for the old job to finish before replacing it')
            if rec['state'] in ('queued','held'):I.api(f'jobs/{jobs[key]}/cancel',{})
            argv=list(rec['argv']);argv[argv.index('--push-list')+1]=str(push)
            argv[argv.index('--machine')+1]=worker
            argv=argv[:argv.index('--')+1]+['{python}','-u','scripts/ink/submission_loo_runtime.py','compute',
                binding.relative_to(ROOT).as_posix(),run.relative_to(ROOT).as_posix()]
            replacements[key]=I.api('jobs',dict(name=f'PHerc0211 nested OOF, frozen code: candidate {n}',owner='ink-refresh',
                argv=argv,cwd=str(ROOT),env=rec['env'],resources=dict(machine=worker,mem_gb=.25,slots=[worker+'_reink']),
                mem_cap=True,priority=cfg.get('priority',15),after=[jobs[f'inputs:{n}'],baseline[f'validate:{n}']],
                stop_file=rec['stop_file'],on_reboot='requeue',tags=['ink-refresh','PHerc0211','label-contradictions'],
                submit_key=f'loo-frozen-code:{cfg["output"]}:{n}'))['id'];write(created,replacements)
        jobs[key]=replacements[key];write(path,jobs)
        retry(jobs[key])
        if I.api(f'jobs/{jobs[key]}')['state']=='held':I.api(f'jobs/{jobs[key]}/release',{})
        retry(jobs[f'validate:{n}'],[jobs[key]])
        retry(report[f'standard:{n}'])
        retry(report[f'filtered:{n}'])
        retry(pub[f'standard:{n}']);retry(pub[f'filtered:{n}'])
    retry(report['pdf']);retry(report['comparison'])
    print(json.dumps(replacements),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['compute','submit']);p.add_argument('binding',type=Path);p.add_argument('run',nargs='?',type=Path)
    args=p.parse_args()
    if args.stage=='submit':schedule(args.binding)
    else:compute(ROOT/args.binding,ROOT/args.run)
