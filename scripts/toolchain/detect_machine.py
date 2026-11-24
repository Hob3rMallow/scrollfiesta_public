"""Describe this machine's cards in configs/machine.local.json (gitignored), from nvidia-smi (docs/toolchain-port.md).

The machine file is the one place a card is named by hardware id: the orchestrator takes its cards from it, the
annotator and the ink explainer ask for the card a ROLE names, and the Python side pins a role's uuid outside the
orchestrator. A new box runs this once (bootstrap does):

    python scripts/toolchain/detect_machine.py            print the description and write it (never over an existing one)
    python scripts/toolchain/detect_machine.py --print    print only
    python scripts/toolchain/detect_machine.py --force    write over an existing configs/machine.local.json
    python scripts/toolchain/detect_machine.py --selftest

Cards are named from their model (NVIDIA RTX PRO 6000 Blackwell Workstation Edition -> pro6000, GeForce RTX 4090 ->
rtx4090, GB300 -> gb300; duplicates get _<index>). Roles: annotation (retrains, base maps) = the card with the most
memory; explain (the ink explainer's jobs, locked while they run) = the next one, or the same card on a one-card box.
Without an NVIDIA card both roles are 'any' and the tools run on the CPU. Edit the file afterwards for path_map (data
paths written on other machines) or a different split of the roles.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / 'configs' / 'machine.local.json'
QUERY = ['nvidia-smi', '--query-gpu=index,uuid,name,memory.total', '--format=csv,noheader,nounits']
DROP = {'nvidia', 'geforce', 'blackwell', 'workstation', 'edition', 'generation', 'ada', 'max', 'q', 'laptop', 'gpu',
        'server', 'sff', 'pcie', 'sxm', 'sxm2', 'sxm4', 'sxm5', 'hbm2', 'hbm2e', 'hbm3', 'hbm3e', 'nvl', 'tesla'}


def card_name(model):
    """A short, stable card name from nvidia-smi's model string."""
    tokens = re.findall(r'[a-z0-9]+', model.lower())
    kept = [t for t in tokens if t not in DROP and not re.fullmatch(r'\d+gb', t)]
    if len(kept) >= 2 and kept[0] == 'rtx' and kept[1] == 'pro':
        kept = kept[1:]                                  # RTX PRO 6000 -> pro6000 (SPICYBOY's names)
    name = ''.join(kept) or 'gpu'
    return 'gpu' + name if name[0].isdigit() else name


def parse(csv_text):
    """nvidia-smi's csv -> [{name, index, uuid, model, memory_gb}] in index order."""
    cards = []
    for line in csv_text.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        cards.append(dict(index=int(parts[0]), uuid=parts[1], model=parts[2],
                          memory_gb=int(round(float(parts[3]) / 1024.0))))
    cards.sort(key=lambda c: c['index'])
    names = [card_name(c['model']) for c in cards]
    for c, n in zip(cards, names):
        c['name'] = n if names.count(n) == 1 else f'{n}_{c["index"]}'
    return cards


def describe(cards):
    """The machine file for these cards."""
    gpus = [dict(name=c['name'], index=c['index'], uuid=c['uuid'], memory_gb=c['memory_gb'],
                 batch=32 if c['memory_gb'] >= 64 else 16 if c['memory_gb'] >= 32 else 8,
                 fraction=0.25 if c['memory_gb'] >= 64 else 0.45, model=c['model']) for c in cards]
    by_mem = sorted(gpus, key=lambda g: (-g['memory_gb'], g['index']))
    roles = dict(annotation=by_mem[0]['name'] if by_mem else 'any',
                 explain=(by_mem[1] if len(by_mem) > 1 else by_mem[0])['name'] if by_mem else 'any')
    return {'_doc': 'This machine\'s cards (written by scripts/toolchain/detect_machine.py; edit freely). The format: '
                    'configs/machine.json\'s _doc. path_map: {prefix written on another machine: the prefix here}.',
            'gpus': gpus, 'roles': roles, 'path_map': {}}


def query():
    try:
        r = subprocess.run(QUERY, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        print(f'nvidia-smi is not available ({e}): no NVIDIA card described; the tools will run on the CPU')
        return []
    if r.returncode != 0:
        print(f'nvidia-smi failed (exit {r.returncode}): {r.stderr.strip()}; no card described')
        return []
    return parse(r.stdout)


def selftest():
    fails = 0

    def check(c, msg):
        nonlocal fails
        if not c:
            fails += 1
            print('FAIL', msg)

    spicyboy = ('0, GPU-00000000-0000-0000-0000-000000000001, NVIDIA RTX PRO 4000 Blackwell SFF Edition, 24467\n'
                '1, GPU-00000000-0000-0000-0000-000000000002, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887\n')
    d = describe(parse(spicyboy))
    check([g['name'] for g in d['gpus']] == ['pro4000', 'pro6000'], f'SPICYBOY names {[g["name"] for g in d["gpus"]]}')
    check(d['roles'] == dict(annotation='pro6000', explain='pro4000'), f'SPICYBOY roles {d["roles"]}')
    check([(g['index'], g['memory_gb'], g['batch'], g['fraction']) for g in d['gpus']] == [(0, 24, 8, 0.45), (1, 96, 32, 0.25)],
          'SPICYBOY indices, memory and tuning = its hand-written machine file')
    one = describe(parse('0, GPU-aaaa, NVIDIA GeForce RTX 4090, 24564\n'))
    check(one['roles'] == dict(annotation='rtx4090', explain='rtx4090'), f'one card holds both roles {one["roles"]}')
    two = parse('0, GPU-a, NVIDIA A100-SXM4-80GB, 81920\n1, GPU-b, NVIDIA A100-SXM4-80GB, 81920\n')
    check([c['name'] for c in two] == ['a100_0', 'a100_1'], f'duplicates get their index {[c["name"] for c in two]}')
    check(card_name('NVIDIA GB300') == 'gb300' and card_name('NVIDIA H100 80GB HBM3') == 'h100', 'model names')
    none = describe([])
    check(none['gpus'] == [] and none['roles'] == dict(annotation='any', explain='any'), 'no card: roles any')
    print(f'detect_machine selftest: {fails} failure(s)')
    return 1 if fails else 0


def main(argv):
    if '--selftest' in argv:
        return selftest()
    d = describe(query())
    text = json.dumps(d, indent=1) + '\n'
    print(text)
    if '--print' in argv:
        return 0
    if LOCAL.exists() and '--force' not in argv:
        print(f'{LOCAL} exists: left as it is (--force writes over it)')
        return 0
    LOCAL.write_text(text, encoding='utf-8')
    print(f'wrote {LOCAL}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
