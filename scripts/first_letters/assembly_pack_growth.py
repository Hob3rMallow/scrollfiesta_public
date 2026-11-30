"""Pad a reviewed assembly's destination pack while preserving its existing pixels."""
import math
import os

import numpy as np
import numpy.lib.format as npf
from PIL import Image
import tifffile


def pad_npy(path, height, width):
    """Stream a larger zero-padded array; replace only after the complete write."""
    temporary = path.with_name(path.name+'.growth.partial')
    with path.open('rb') as source:
        version = npf.read_magic(source)[0]
        if version not in (1,2):
            raise ValueError(f'Unsupported array format: {path}')
        shape, fortran, dtype = (npf.read_array_header_1_0 if version==1 else npf.read_array_header_2_0)(source)
        if fortran or len(shape) not in (2,3) or dtype.hasobject:
            raise ValueError(f'Unsupported pack array: {path}')
        h,w = shape[-2:]
        if (h,w)==(height,width):
            return
        if h>height or w>width:
            raise ValueError(f'Pack growth would crop {path}')
        target_shape = (*shape[:-2],height,width)
        with temporary.open('wb') as target:
            npf.write_array_header_1_0(target,dict(descr=npf.dtype_to_descr(dtype),fortran_order=False,shape=target_shape))
            zeros = np.zeros((64,width),dtype)
            for _ in range(math.prod(shape[:-2])):
                for start in range(0,h,64):
                    rows = min(64,h-start)
                    data = source.read(rows*w*dtype.itemsize)
                    if len(data)!=rows*w*dtype.itemsize:
                        raise ValueError(f'Short array read: {path}')
                    if w==width:
                        target.write(data)
                    else:
                        block = zeros[:rows].copy()
                        block[:,:w] = np.frombuffer(data,dtype).reshape(rows,w)
                        target.write(block.tobytes())
                for start in range(h,height,64):
                    target.write(zeros[:min(64,height-start)].tobytes())
    os.replace(temporary,path)


def grow(cu, workspace, info, height, width):
    """Normal writer leases/history are already held; each file is retryable."""
    directory = workspace/'regions'/info['name']
    for name in ('stack.npy','base_prob.npy'):
        path = directory/name
        if path.exists():
            cu.report(text=f"Preserving existing pixels while growing {info['name']}: {name}")
            pad_npy(path,height,width)
    paths = [directory/'valid.png',directory/'sheet_ct.tif']
    paths += sorted((directory/'maps').glob('*.tif'))+sorted((directory/'ft_maps').glob('*.tif'))
    for path in paths:
        if not path.exists():
            continue
        if path.suffix=='.png':
            with Image.open(path) as image:
                before = np.array(image)
        else:
            before = tifffile.imread(path)
        if before.ndim!=2 or before.shape[0]>height or before.shape[1]>width:
            raise ValueError(f'Unexpected raster shape during pack growth: {path}, {before.shape}')
        if before.shape==(height,width):
            continue
        after = np.zeros((height,width),before.dtype)
        after[:before.shape[0],:before.shape[1]] = before
        temporary = path.with_name(path.name+'.growth.partial')
        if path.suffix=='.png':
            Image.fromarray(after).save(temporary,format='PNG')
        else:
            tifffile.imwrite(temporary,after,compression='zlib')
        os.replace(temporary,path)
    result = dict(info,height=height,width=width,page_box=[*info['page_box'][:2],width,height])
    cu.write_json(directory/'region.json',result)
    return result
