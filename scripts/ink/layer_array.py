"""Metadata for native rendered layers; callers retain explicit array paths."""
import json
from pathlib import Path


def exists(path):
    path=Path(path)
    return (path/'.zarray').is_file() or (path/'zarr.json').is_file()


def metadata(path):
    path=Path(path)
    v2=path/'.zarray'
    return json.loads((v2 if v2.is_file() else path/'zarr.json').read_text(encoding='utf-8-sig'))


def shard_rows(cfg):
    value=cfg.get('sheet_zarr_shard_rows',0)
    if isinstance(value,bool) or not isinstance(value,int) or not 0<=value<=64:
        raise ValueError('sheet_zarr_shard_rows must be an integer from 0 to 64')
    return value


def grid(meta):
    """Native inner chunk and outer shard grids, after strict profile checks."""
    if meta.get('zarr_format',2)==2:
        if (meta.get('dtype')!='|u1' or meta.get('compressor') is not None or
                meta.get('filters') is not None or meta.get('order')!='C' or
                meta.get('fill_value')!=0 or meta.get('dimension_separator','.')!='.'):
            raise ValueError('not a native v2 layer array')
        return tuple(meta['chunks']),None
    codecs=meta.get('codecs',[])
    if len(codecs)!=1 or codecs[0].get('name')!='sharding_indexed':
        raise ValueError('not a native v3 sharded layer array')
    c=codecs[0].get('configuration',{})
    if (meta.get('zarr_format')!=3 or meta.get('node_type')!='array' or meta.get('data_type')!='uint8' or
            meta.get('fill_value')!=0 or meta.get('storage_transformers') or
            meta.get('chunk_grid',{}).get('name')!='regular' or
            meta.get('chunk_key_encoding')!={'name':'default','configuration':{'separator':'/'}} or
            c.get('codecs')!=[{'name':'bytes'}] or c.get('index_location','end')!='end' or
            c.get('index_codecs')!=[{'name':'bytes','configuration':{'endian':'little'}},{'name':'crc32c'}]):
        raise ValueError('unsupported v3 layer codecs or grid')
    inner=tuple(c['chunk_shape']);outer=tuple(meta['chunk_grid']['configuration']['chunk_shape'])
    if (len(inner)!=3 or len(outer)!=3 or any(type(v) is not int or v<1 for v in inner+outer) or
            inner[0]!=meta['shape'][0] or inner[1]!=inner[2] or outer[0]!=inner[0] or
            any(b%a for a,b in zip(inner,outer)) or
            (outer[1]//inner[1])*(outer[2]//inner[2])>64):
        raise ValueError('unsupported v3 layer chunk dimensions')
    return inner,(outer[1]//inner[1],outer[2]//inner[2])


def matches_storage(path,rows):
    if not exists(path):return False
    _,shards=grid(metadata(path))
    return shards==(rows,1) if rows else shards is None


def group_attrs(path):
    path=Path(path)
    return (json.loads((path/'.zattrs').read_text()) if (path/'.zattrs').exists() else
            json.loads((path/'zarr.json').read_text()).get('attributes',{}) if (path/'zarr.json').exists() else {})


def write_group(path,attrs,rows):
    path=Path(path)
    if rows:
        (path/'zarr.json').write_text(json.dumps(dict(zarr_format=3,node_type='group',attributes=attrs),indent=2)+'\n')
    else:
        (path/'.zgroup').write_text('{"zarr_format":2}\n')
        (path/'.zattrs').write_text(json.dumps(attrs,indent=2)+'\n')


def write_sharded_array(path,shape,rows):
    depth,_,_=shape
    meta=dict(zarr_format=3,node_type='array',data_type='uint8',shape=list(shape),
              chunk_grid={'name':'regular','configuration':{'chunk_shape':[depth,128*rows,128]}},
              chunk_key_encoding={'name':'default','configuration':{'separator':'/'}},fill_value=0,attributes={},
              codecs=[{'name':'sharding_indexed','configuration':{'chunk_shape':[depth,128,128],
                        'codecs':[{'name':'bytes'}],
                        'index_codecs':[{'name':'bytes','configuration':{'endian':'little'}},{'name':'crc32c'}],
                        'index_location':'end'}}])
    grid(meta)
    (Path(path)/'zarr.json').write_text(json.dumps(meta,indent=2)+'\n')


def needs_decode(path):
    """The native converter accepts raw v2 or the renderer's raw v3 shards.

    Compressed v2 retains its existing decoder. Unknown v3 codecs must not be
    silently treated as uncompressed bytes or fed to the v2-only decoder.
    """
    meta=metadata(path)
    if meta.get('zarr_format',2)==2:return meta.get('compressor') is not None
    if meta.get('zarr_format')!=3:raise ValueError(f'{path}: unsupported layer array format')
    codecs=meta.get('codecs',[])
    if len(codecs)==1 and codecs[0].get('name')=='sharding_indexed':
        inner=codecs[0].get('configuration',{}).get('codecs',[])
        if len(inner)==1 and inner[0].get('name')=='bytes':return False
    raise ValueError(f'{path}: unsupported compressed or transformed v3 layer array')
