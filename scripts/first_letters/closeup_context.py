"""Bind separately acquired native mesh pools to a close-up completion draft."""
from pathlib import Path
import copy
import hashlib
import json


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def freeze(config, raw, receipts):
    raw=Path(raw).resolve()
    old=Path(config['raw'])
    old_meta=old/'.zarray' if (old/'.zarray').is_file() else old/'0/.zarray'
    meta=raw/'0/.zarray'
    if read(meta)!=read(old_meta):
        raise ValueError('Acquired CT must use the exact original scan metadata.')
    files={str(meta):sha(meta),str(Path(config['axis']).resolve()):sha(config['axis'])}
    pools=[]
    for path in receipts:
        path=Path(path).resolve();record=read(path)
        if record.get('status')!='complete' or not record.get('vertices') or not record.get('faces'):
            raise ValueError('An acquired pool has not completed native export.')
        layout=Path(record['layout']).resolve()
        required=[layout/'stage6_repaired.vmesh',layout/'stage6_repaired_chart.i32']
        pins={str(Path(p).resolve()):h for p,h in record.get('files',{}).items()}
        if any(str(p) not in pins for p in required):
            raise ValueError('Native pool receipt does not bind both geometry and chart provenance.')
        axis=path.parent.parent/'axis.csv'
        if sha(axis)!=sha(config['axis']):
            raise ValueError('Acquired pool uses a different scroll axis.')
        files.update(pins);files[str(path)]=sha(path);files[str(axis)]=sha(axis)
        pools.append(str(layout))
    if not pools:
        raise ValueError('No acquired geometry pools were supplied.')
    result=dict(schema='closeup-acquired-context-v1',raw=str(raw),pools=list(dict.fromkeys(pools)),files=files)
    verify(result)
    return result


def verify(context):
    if context.get('schema')!='closeup-acquired-context-v1' or not context.get('pools'):
        raise ValueError('Invalid acquired close-up context.')
    for path,expected in context['files'].items():
        if sha(path)!=expected:
            raise ValueError(f'Acquired context changed after it was frozen: {path}')


def bind(config,fiber,context):
    verify(context)
    config=copy.deepcopy(config);fiber=copy.deepcopy(fiber)
    config['raw']=context['raw']
    config['volume']['raw_local']=context['raw']
    fiber['zarr']=str(Path(context['raw'])/'0')
    config['pool']=list(dict.fromkeys(context['pools']+config.get('pool',[])))
    config['fiber']=fiber
    return config,fiber
