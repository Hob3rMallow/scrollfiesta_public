"""Extract one copy of each requested UV frame from a verified global close-up atlas."""
import argparse
from collections import defaultdict
from pathlib import Path
import struct

import numpy as np

from global_closeup import read, require, save, sha, storage, verify
from global_closeup_score import rows


def header(file):
    with file.open("rb") as f:
        stamp,ver,endian,flags,size,nv,nf,start,uv,faces=struct.unpack("<8s4I5Q",f.read(64))
    require(stamp==b"VESMESH1" and ver==1 and endian==0x01020304 and size==64 and flags==3 and
            start==64 and uv==64+12*nv and faces==uv+16*nv and file.stat().st_size==faces+nf*12,
            "Need precise close-up mesh")
    return nv,nf


def chart_records(mesh,nv,nf):
    """Map a frozen chart index. Boxes use the mesh's native Z, Y, X order."""
    index=mesh.with_suffix(mesh.suffix+".chartidx")
    with index.open("rb") as f:
        stamp,ver,flags,nv0,nf0,size,chart,mtime,nrec=struct.unpack("<8s2I6Q",f.read(64))
    dtype=np.dtype([("id","<i4"),("pad","<i4"),("v0","<u8"),("v1","<u8"),("f0","<u8"),("f1","<u8"),
                    ("bbox","<f8",(2,3)),("lo","<f8",2),("hi","<f8",2)])
    require(stamp==b"VMCHIDX1" and ver==1 and nv0==nv and nf0==nf and chart==nv*4 and
            size==mesh.stat().st_size and index.stat().st_size==64+nrec*dtype.itemsize,"Chart index mismatch")
    return np.memmap(index,dtype=dtype,mode="r",offset=64)


def ranges(n):
    for i in range(0,n,4_000_000):
        yield i,min(i+4_000_000,n)


def gather(dest,frames,chosen,start):
    pos=np.flatnonzero(chosen[frames])
    if len(pos):
        key=frames[pos]
        order=np.argsort(key,kind="stable")
        values=key[order]
        cuts=np.flatnonzero(values[1:]!=values[:-1])+1
        for split in np.split(order,cuts):
            dest[int(key[split[0]])].append((pos[split]+start).astype("<i4"))


def extract(atlas,output,regions=None,frames=None,campaign=None):
    """regions maps frozen region -> request bitmask. Frame selection uses union, never replication."""
    atlas=atlas.resolve(strict=True)
    meta=read(atlas.parent/"source.json")
    parent=Path(meta["parent"])
    if campaign:
        require(parent.samefile(campaign),"Wrong assembly for this atlas")
    require(sha(parent/"inputs.json")==meta["input_hash"],"Changed atlas inputs")
    for name,sig in meta["bindings"].items():
        require(storage.identity(Path(meta["physical"][name]).stat())==sig,"Source changed "+name)
    base=atlas/"result"
    files={key:base/key for key in ("global_surface.vmesh","global_surface_frame.i32","global_surface_attr.u8",
             "global_surface_nrm.f32","global_surface_chart.i32","global_surface_support.u8",
             "global_surface_component.i32","frames.csv","summary.json")}
    verify(dict(files,regions=parent/"regions.i32"),output)
    report=read(base/"summary.json")
    require(report["mesh_readback"] and report["remaining_conflicts"]==0,"Incomplete or conflicting atlas")
    mesh=base/"global_surface.vmesh"
    nv,nf=header(mesh)
    require(nv==report["vertices"] and nf==report["faces"] and max(nf,nv)<2**31,"Wrong atlas shape")
    xyz=np.memmap(mesh,dtype="<f4",mode="r",offset=64,shape=(nv,3))
    uv=np.memmap(mesh,dtype="<f8",mode="r",offset=64+12*nv,shape=(nv,2))
    faces=np.memmap(mesh,dtype="<i4",mode="r",offset=64+28*nv,shape=(nf,3))

    def field(suffix,dtype,count,width=1):
        path=base/("global_surface_"+suffix)
        require(path.stat().st_size==np.dtype(dtype).itemsize*count*width,"Incorrect sidecar "+suffix)
        return np.memmap(path,dtype=dtype,mode="r",shape=(count,width) if width>1 else (count,))

    frame=field("frame.i32","<i4",nv)
    chart=field("chart.i32","<i4",nv)
    attr=field("attr.u8","u1",nv)
    normals=field("nrm.f32","<f4",nv,3)
    support=field("support.u8","u1",nv)
    component=field("component.i32","<i4",nf)
    require(frame.min()>=0 and frame.max()<nf,"Invalid frame labels")
    tags=np.zeros(int(frame.max())+1,dtype="<u8")
    for key in frames or []:
        require(0<=key<len(tags),"Frame out of range")
        tags[key]=1
    if regions:
        ids=np.fromfile(parent/"regions.i32",dtype="<i4")
        lookup=np.zeros(int(ids.max())+1,dtype="<u8")
        for key,flags in regions.items():
            require(0<=key<len(lookup),"Region out of range")
            lookup[key]=flags
        by_chart=lookup[np.maximum(ids,0)]
        by_chart[ids<0]=0
        for i,j in ranges(nv):
            labels=chart[i:j]
            require(labels.min()>=0 and labels.max()<len(ids),"Unassigned chart")
            active=by_chart[labels]
            keep=active!=0
            np.bitwise_or.at(tags,frame[i:j][keep],active[keep])
    chosen=tags!=0
    bounds={int(r["frame"]):r for r in rows(base/"frames.csv") if chosen[int(r["frame"])]}
    require(bounds and len(bounds)==np.count_nonzero(chosen),"No retained frame or invalid frame ID")
    vertices,indices=defaultdict(list),defaultdict(list)
    for i,j in ranges(nv):
        gather(vertices,frame[i:j],chosen,i)
    for i,j in ranges(nf):
        f=faces[i:j]
        require(f.min()>=0 and f.max()<nv,"Bad face index")
        group=frame[f[:,0]]
        require(np.array_equal(group,frame[f[:,1]]) and np.array_equal(group,frame[f[:,2]]),
                "Face spans different UV frames")
        gather(indices,group,chosen,i)
    require(vertices.keys()==indices.keys()==bounds.keys(),"Invalid frame extraction")
    output.mkdir(parents=True,exist_ok=False)
    table=[]
    for key,row in sorted(bounds.items()):
        v=np.concatenate(vertices[key])
        f=np.concatenate(indices[key])
        a,b=len(v),len(f)
        tri=faces[f]
        local=np.searchsorted(v,tri).astype("<i4")
        require(np.array_equal(v[local],tri),"Extraction changed topology")
        points=uv[v].copy()
        points[:,0]-=int(row["x0"])
        inferred=(f>=report["bridge_faces_begin"]).astype("u1")
        name=f"frame_{key}_surface"
        with (output/(name+".vmesh")).open("xb") as writer:
            writer.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,a,b,64,64+12*a,64+28*a))
            xyz[v].tofile(writer)
            points.tofile(writer)
            local.tofile(writer)
        for suffix,values in (("chart.i32",chart[v]),("attr.u8",attr[v]),("support.u8",support[v]),
                              ("nrm.f32",normals[v]),("component.i32",component[f]),("inferred.u8",inferred),
                              ("vertex.i32",v),("face.i32",f)):
            values.tofile(output/(name+"_"+suffix))
        require(header(output/(name+".vmesh"))==(a,b),"Extraction readback failed")
        table.append([key,int(tags[key]),0,a,0,b,output/name])
    save(output/"manifest.json",dict(atlas=str(atlas),sheet=meta["sheet"],source=meta["input_hash"],
         summary=sha(base/"summary.json"),frames=bounds,requests={r[0]:r[1] for r in table},
         files={p.name:storage.identity(p.stat()) for p in files.values()}))
    print(f"Extracted {len(table)} unique frames with {sum(r[5] for r in table):,} triangles",flush=True)
    return table


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--atlas",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--frames",nargs="+",type=int)
    group.add_argument("--regions",nargs="+",type=int)
    args=p.parse_args()
    extract(args.atlas,args.out.resolve(),{k:1 for k in args.regions or []},args.frames)
