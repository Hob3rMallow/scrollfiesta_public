"""Independent read-only check of a native, source-relative fiber remapping.

An input can already have negative UV faces. Count changes relative to each
original face, alongside unchanged XYZ/indices and the native physical band.
This does not repair or certify pre-existing UV overlaps.
"""
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python/src/scrollunwrap'))
from _vmesh import read_vmesh


def compare(source,output):
    xyz,faces,uv=read_vmesh(source)
    other_xyz,other_faces,other_uv=read_vmesh(output)
    if uv is None or other_uv is None or not np.array_equal(xyz,other_xyz) or not np.array_equal(faces,other_faces):
        raise ValueError('Fiber alignment changed original world vertices or faces')
    result=dict(vertices=len(xyz),faces=len(faces),world_vertices_exact=True,faces_exact=True,
                source_negative_faces=0,output_negative_faces=0,orientation_changes=0,collapsed_faces=0,
                source_metric_failures=0,metric_preservation_failures=0)
    for first in range(0,len(faces),65536):
        f=faces[first:first+65536]
        p=np.asarray(xyz[f],dtype=np.float64);e=p[:,1]-p[:,0];d=p[:,2]-p[:,0]
        length=np.linalg.norm(e,axis=1)
        height=np.linalg.norm(np.cross(e,d),axis=1)/length
        along=np.einsum('ij,ij->i',e,d)/length
        if not np.all((length>0)&(height>0)&np.isfinite(height)):
            raise ValueError('Source has a degenerate original-world triangle')
        def measure(coordinates):
            t=np.asarray(coordinates[f],dtype=np.float64);a=t[:,1]-t[:,0];b=t[:,2]-t[:,0]
            signed=a[:,0]*b[:,1]-a[:,1]*b[:,0]
            du=a/length[:,None];dv=(b-along[:,None]*du)/height[:,None]
            high=.5*(np.hypot(du[:,0]+dv[:,1],du[:,1]-dv[:,0])+np.hypot(du[:,0]-dv[:,1],du[:,1]+dv[:,0]))
            low=np.divide(np.abs(du[:,0]*dv[:,1]-dv[:,0]*du[:,1]),high,out=np.zeros_like(high),where=high>0)
            return signed,low,high
        s,lo,hi=measure(uv);t,new_lo,new_hi=measure(other_uv)
        lower=np.minimum(.75,lo);upper=np.maximum(1.25,hi)
        result['source_negative_faces']+=int((s<0).sum())
        result['output_negative_faces']+=int((t<0).sum())
        result['orientation_changes']+=int(((s<0)!=(t<0)).sum())
        result['collapsed_faces']+=int(((s==0)|(t==0)).sum())
        result['source_metric_failures']+=int(((lo<.75-1e-8)|(hi>1.25+1e-8)).sum())
        result['metric_preservation_failures']+=int(((new_lo<=0)|~np.isfinite(new_lo)|~np.isfinite(new_hi)|
            (new_lo<lower-1e-8)|(new_hi>upper+1e-8*np.maximum(1,upper))).sum())
    result['passed']=not any(result[k] for k in ('orientation_changes','collapsed_faces','metric_preservation_failures'))
    return result
