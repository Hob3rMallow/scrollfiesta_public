"""Read back every measured vertex and face of a keep-faces atlas in source order."""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
import struct

import numpy as np

from global_closeup import read, require, save, sha, storage, verify


class Mesh:
    def __init__(self,stack,folder):
        stem=folder/"global_surface.vmesh"
        self.points=stack.enter_context(stem.open("rb"))
        self.faces=stack.enter_context(stem.open("rb"))
        header=struct.unpack("<8s4I5Q",self.points.read(64))
        require(header[:5]==(b"VESMESH1",1,0x01020304,3,64),"Unexpected mesh format")
        self.nv,self.nf,v,t,f=header[5:]
        require((v,t,f)==(64,64+12*self.nv,64+28*self.nv) and stem.stat().st_size==f+12*self.nf,
                "Unexpected offsets or size")
        self.faces.seek(f)
        self.attributes={}
        for name,stride in (("chart.i32",4),("support.u8",1),("nrm.f32",12)):
            path=folder/("global_surface_"+name)
            require(path.stat().st_size==stride*self.nv,"Unexpected sidecar length")
            self.attributes[name]=stack.enter_context(path.open("rb"))


def array(file,n,dtype="<i4",width=1):
    data=np.fromfile(file,dtype,count=n*width)
    require(len(data)==n*width,"Short mesh read")
    return data.reshape(n,width)


def compare(base,atlas,folder,expected_extra):
    # No join records or saved vertex map are trusted to assign ownership.
    # Reconstruct the unique output ID of each source corner from the
    # original triangles and the boundary split receipt.
    with (base/"sections.csv").open() as f:
        sections=np.array([tuple(int(r[k]) for k in ("v_begin","v_end","f_begin","f_end"))
                           for r in csv.DictReader(f)],dtype=np.int64)
    require(len(sections)>0 and np.array_equal(sections[0,[0,2]],[0,0]) and
            np.all(sections[:,[1,3]]>=sections[:,[0,2]]) and
            np.array_equal(sections[:-1,[1,3]],sections[1:,[0,2]]),"Gaps in source ranges")
    signs=np.ones(len(sections),"i1")
    if (folder/"orientation.i8").is_file():
        signs=np.fromfile(folder/"orientation.i8","i1")
        require(len(signs)==len(sections) and np.all(np.abs(signs)==1),"Invalid orientation")
    corners=np.fromfile(folder/"split_corners.u32","<u4").astype(np.int64)
    with ExitStack() as stack:
        old=Mesh(stack,base)
        new=Mesh(stack,atlas)
        require(np.array_equal(sections[-1,[1,3]],[old.nv,old.nf]),"Incomplete original ranges")
        require(new.nf==old.nf+expected_extra and new.nv>=old.nv,"Unexplained mesh size")
        require(not len(corners) or (corners[-1]<3*old.nf and np.all(np.diff(corners)>0)),
                "Invalid or reused corner")
        first=offset=extra=0
        while first<len(sections):
            v0,_,f0,_=sections[first]
            last=min(len(sections),1+int(np.searchsorted(sections[:,3],f0+1000000)))
            block=sections[first:last]
            nv,nf=int(block[-1,1]-v0),int(block[-1,3]-f0)
            left=array(old.faces,nf,width=3)
            require(not nf or (left.min()>=v0 and left.max()<v0+nv),"Face outside its source block")
            orient=signs[first:last]
            flip=np.repeat(orient<0,block[:,3]-block[:,2])
            left[flip,1:]=left[flip,1:][:,::-1]
            left-=int(v0)
            stop=int(corners.searchsorted(3*(f0+nf)))
            ix=corners[offset:stop]-3*f0
            split=np.unique(left.ravel()[ix])
            mult=np.ones(nv,np.int32)
            mult[split]=2
            index=np.cumsum(mult,dtype=np.int32)-mult+int(v0+extra)
            expected=index[left]
            expected.ravel()[ix]+=1
            require(np.array_equal(expected,array(new.faces,nf,width=3)),f"Changed face block beginning at {f0}")
            # Compare world positions bit for bit. UV coordinates may change.
            take=nv+len(split)
            def same(a,b,label):
                require(np.array_equal(np.repeat(a,mult,axis=0),b),f"Changed {label} at vertex block {v0}")
            same(array(old.points,nv,"<u4",3),array(new.points,take,"<u4",3),"world positions")
            for name,stream in old.attributes.items():
                target=new.attributes[name]
                if name=="nrm.f32":
                    normal=array(stream,nv,"<f4",3)
                    normal*=np.repeat(orient,block[:,1]-block[:,0])[:,None]
                    same(normal,array(target,take,"<f4",3),name)
                else:
                    dtype="u1" if name=="support.u8" else "<i4"
                    same(array(stream,nv,dtype),array(target,take,dtype),name)
            first=last
            offset=stop
            extra+=len(split)
        require(offset==len(corners) and new.nv==old.nv+extra,"Unexpected duplicated vertices")
    return dict(source_faces=old.nf,source_vertices=old.nv,boundary_vertices=extra,face_corners=len(corners),
                reversed_sections=int(np.count_nonzero(signs<0)),new_joint_faces=expected_extra,
                source_world_positions_exact=True,source_faces_once=True,vertex_provenance_exact=True)


def verify_trial(trial,report_folder=None):
    folder=trial.parent
    info=read(folder/"source.json")
    original=Path(info["parent"])
    score=read(trial/"score.json")
    audit=read(trial/"validation/audit.json")
    require(info.get("cut",{}).get("keep_faces") and score["cuts"]["rollback_required"]==0 and
            not score["cuts"]["faces_removed"] and not score["cuts"]["pixels_removed"] and
            not audit["incident"] and not audit["remaining_conflicts"] and
            audit["faces"]==score["mesh"]["faces"],"Need an audited face-preserving partition")
    for name,sig in info["bindings"].items():
        require(storage.identity(Path(info["physical"][name]).stat())==sig,"Changed source "+name)
    # The completed mesh and corners are read-only. Budget output space
    # on the volume that will receive the verification report.
    verify(dict(source=original/"result",atlas=trial/"result",corners=folder/"split_corners.u32"),
           folder if report_folder is None else report_folder,report_only=True)
    if info.get("orient"):
        require(sha(folder/"orientation.i8")==read(folder/"orientation.json")["sha256"],"Changed orientation")
    require(storage.identity((folder/"split_corners.u32").stat())==info["cut"]["bindings"]["split_corners.u32"],
            "Changed split corners")
    result=compare(original/"result",trial/"result",folder,2*score["plan"]["joints"])
    require(result["boundary_vertices"]==score["cuts"]["split_vertices"] and
            result["source_faces"]==score["mesh"]["original_faces"],"Source totals changed")
    return dict(atlas=str(trial),score_sha256=sha(trial/"score.json"),**result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=verify_trial(args.atlas.resolve(strict=True))
    save(args.out,report)
    print(report)
