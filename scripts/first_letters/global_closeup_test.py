"""Small end-to-end test. Everything is synthetic and kept under selftest/ during the run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from global_closeup_score import claims, inside, chart_assignment

ROOT = Path(__file__).resolve().parents[2]


def fixture(folder):
    xyz, uv, faces, charts = [], [], [], []
    def patch(x,y,w,h,z,dx,region,dy=0):
        start=len(xyz)
        for j in range(h+1):
            for i in range(w+1):
                xyz.append([z,y+j,x+i])
                uv.append([dx+i,dy+j])
                charts.append(region)
                if i and j:
                    k=start+(w+1)*j+i
                    faces.extend([[k-w-2,k-w-1,k],[k-w-2,k,k-1]])
    # 0 and 1 touch along a genuine seam. The large global offset would corrupt
    # subpixel positions if rounded to float32 before subtracting the local origin.
    patch(0,0,48,48,50,22_000_000,0)
    patch(48,0,32,48,50,22_000_100,1)
    # Separate adjacent wrap, plus exact and re-triangulated aliases.
    patch(0,0,48,48,57,22_000_200,2)
    patch(100,0,40,40,50,22_000_300,3)
    patch(100,0,40,40,50,22_000_400,4)
    patch(108.45,3.1,16,20,50.25,22_000_500,5)
    patch(160,0,1,1,50,22_000_600,6)
    patch(190,0,32,32,50,22_000_700,7)
    patch(190,0,32,32,50,22_000_750,8)
    # The middle member can only accept its second neighbour in a later round.
    patch(80,0,16,48,50,22_000_900,9)
    # An independent small measured patch under the much larger registered fill.
    patch(8,60,16,12,50,22_001_000,10)
    nv,nf=len(xyz),len(faces)
    with (folder/"stage6_repaired.vmesh").open("wb") as f:
        f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,nv,nf,64,64+12*nv,64+28*nv))
        np.asarray(xyz,"<f4").tofile(f)
        np.asarray(uv,"<f8").tofile(f)
        np.asarray(faces,"<i4").tofile(f)
    np.asarray(charts,"<i4").tofile(folder/"stage6_repaired_chart.i32")
    np.array([0,1,2,3,4,5,6,7,7,9,10],"<i4").tofile(folder/"regions.i32")
    np.array([[22_000_000+i*100,22_000_100+i*100,1] for i in range(11)],"<i4").tofile(folder/"strips.i32")
    for name,start,depth in [("grow",48,16),("fill",64,8)]:
        xyz,uv,faces,charts=[],[],[],[]
        patch(0,start,32,depth,50,22_000_000,0,start)
        nv,nf=len(xyz),len(faces)
        with (folder/f"stage6_{name}.vmesh").open("wb") as f:
            f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,nv,nf,64,64+12*nv,64+28*nv))
            np.asarray(xyz,"<f4").tofile(f)
            np.asarray(uv,"<f8").tofile(f)
            np.asarray(faces,"<i4").tofile(f)
        np.asarray(charts,"<i4").tofile(folder/f"stage6_{name}_chart.i32")


def split_fixture(folder,run,threads):
    """One donor has a genuine continuation and an occluding second wrap."""
    test=folder/"partition"
    test.mkdir()
    xyz,uv,faces,chart=[],[],[],[]
    for i,(x,y,w,h,z,u) in enumerate([(0,0,400,480,50,0),(400,0,180,480,50,1420),
                                       (0,0,320,480,64,1020)]):
        q,p=np.mgrid[0:h+1:2,0:w+1:2]
        k=np.arange(p.size).reshape(p.shape)[:-1,:-1].ravel()+sum(len(a) for a in chart)
        a,b=k+1,k+p.shape[1]
        faces.extend([np.column_stack([k,a,b+1]),np.column_stack([k,b+1,b])])
        xyz.append(np.column_stack([np.full(p.size,z),(q+y).ravel(),(p+x).ravel()]))
        uv.append(np.column_stack([(p+u).ravel(),q.ravel()]))
        chart.append(np.full(p.size,i))
    nv,nf=sum(map(len,xyz)),sum(map(len,faces))
    with (test/"stage6_repaired.vmesh").open("wb") as f:
        f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,nv,nf,64,64+12*nv,64+28*nv))
        for data,fmt in [(xyz,"<f4"),(uv,"<f8"),(faces,"<i4")]:
            np.concatenate(data).astype(fmt).tofile(f)
    np.concatenate(chart).astype("<i4").tofile(test/"stage6_repaired_chart.i32")
    np.array([0,1,1],"<i4").tofile(test/"regions.i32")
    np.array([[0,420,1],[1020,1610,1]],"<i4").tofile(test/"strips.i32")
    run("fit",test,test,4,8,threads)
    (test/"joins.csv").write_text("header\n")
    (test/"refits.bin").write_bytes(b"")
    run("grow",test,test,threads)
    dst=test/"transfer"
    dst.mkdir()
    for name in ("regions.i32","strips.i32"):
        shutil.copyfile(test/name,dst/name)
    (dst/"targets.csv").write_text("region,strip,remaining\n0,0,192000\n")
    run("cutscan",test,dst,threads)
    run("split",test,test,dst,"-",threads)
    with (dst/"transfers.csv").open() as f:
        moves=list(csv.DictReader(f))
    assert len(moves)==1 and moves[0]["verdict"]=="merged" and int(moves[0]["through"])>=250000,moves
    assert np.fromfile(dst/"active/parts.i32","<i4").tolist()==[0,2,1]
    run("publish",dst,threads)
    run("measure",dst,16,250000,threads)
    assignment=chart_assignment(dst,{"charts":3})
    assert assignment[:,[1,2,4]].tolist()==[[0,0,0],[1,0,2],[1,1,1]]
    with (dst/"coverage.csv").open() as f:
        assert sum(int(r["joined_large"]) for r in csv.DictReader(f))==1
    return ["partition/transfer/"+p for p in ("active/sections.bin","active/placements.csv","transfers.csv",
                                               "result/global_surface.vmesh","qualifying_faces.u8")]


def physical_fixture(folder,run,threads):
    """Two 160k sheets, separated by 8 vox. Only a scanned continuation may join them."""
    base=folder/"physical"
    result=base/"result"
    active=base/"active"
    result.mkdir(parents=True)
    active.mkdir()
    xbase=22_000_000
    y,x=np.mgrid[0:401:4,0:401:4]
    n=x.size
    xyz=np.concatenate([np.column_stack([np.full(n,50),y.ravel(),x.ravel()+dx]) for dx in (0,408)])
    uv=np.concatenate([np.column_stack([x.ravel()+dx,y.ravel()]) for dx in (0,768)])
    a=np.arange(n).reshape(x.shape)[:-1,:-1].ravel()
    faces=np.concatenate([np.column_stack([a,a+1,a+102]),np.column_stack([a,a+102,a+101])])
    count=len(faces)
    faces=np.concatenate([faces,faces+n])
    with (result/"global_surface.vmesh").open("wb") as f:
        f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,2*n,2*count,64,64+24*n,64+56*n))
        xyz.astype("<f4").tofile(f)
        uv.astype("<f8").tofile(f)
        faces.astype("<i4").tofile(f)
    np.array([0,1],"<i4").tofile(active/"parts.i32")
    np.array([0,1],"<i4").tofile(base/"regions.i32")
    np.repeat(np.array([0,1],"<i4"),n).tofile(result/"global_surface_chart.i32")
    np.tile(np.array([-1,0,0],"<f4"),(2*n,1)).tofile(result/"global_surface_nrm.f32")
    np.zeros(n*2,"u1").tofile(result/"global_surface_support.u8")
    with (result/"sections.csv").open("w") as sections,(active/"placements.csv").open("w") as poses:
        sections.write("region,partner,v_begin,v_end,f_begin,f_end,offset_u,grid_step\n")
        poses.write("region,section,members,origin_u,origin_v,cos,sin,tx,ty,source_region,depth\n")
        for i in range(2):
            sections.write(f"{i},-1,{i*n},{(i+1)*n},{i*count},{(i+1)*count},{768*i},4\n")
            poses.write(f"{i},{i},1,{xbase+i*800},0,1,0,0,0,{i},0\n")
    for kind in ("prob","raw","trough"):
        folder0=base/kind/"0"
        folder0.mkdir(parents=True)
        (folder0/".zarray").write_text(json.dumps(dict(zarr_format=2,shape=[128,512,1024],chunks=[128]*3,
            dtype="|u1",compressor=None,fill_value=0,order="C",filters=None,dimension_separator="/")))
        chunk=np.zeros((128,128,128),dtype=np.uint8)
        if kind=="prob":
            chunk[49:52]=np.array([80,255,80],"u1")[:,None,None]
        else:
            chunk.fill(130)
            if kind=="trough":
                chunk[50]=0
        for tile in range(4):
            d=folder0/"0"/str(tile)
            d.mkdir(parents=True)
            chunk.tofile(d/"3")
    run("measure",base,16,250000,threads)
    verify=base/"rims"
    verify.mkdir()
    run("seams",base,verify,16,threads)
    with (verify/"tray.bin").open("wb") as stream:
        for i in range(2):
            start=xbase+800*i
            stream.write(struct.pack("<6i",i,start,start+400,0,400,160000))
            stream.write(b"\xff"*20000)
    run("ledger",base,verify,threads)
    for name in ("raw","trough"):
        d=verify if name=="raw" else base/"negative"
        if name=="trough":
            d.mkdir()
            for f in ("matches.bin","halfedges.bin","components.bin","face_component.i32"):
                shutil.copyfile(verify/f,d/f)
        run("evidence",base,d,base/"prob",base/name,threads)
        run("bridge",base,d,threads)
        if name=="trough":
            assert (d/"proposals.bin").stat().st_size==0,"CT trough incorrectly bridged"
    trial=verify/"trial"
    trial.mkdir()
    run("stitch",base,verify,trial,threads)
    plan=json.loads((trial/"plan.json").read_text())
    assert plan["joined"]==1 and plan["connected_credit"]==320000,plan
    run("atlas",base,verify,trial,threads)
    stats=json.loads((trial/"result/coverage.json").read_text())
    assert stats["credited_pixels"]==stats["retained_pixels"]==320000 and stats["bridge_pixels"]==3200,stats
    # Shift an independent copy half a grid step along the measured rim
    # and separate the two sections by 28 voxels. Every alternative gets
    # a separate CT profile. No undirected edge pair is emitted twice.
    shifted=base/"shifted"
    shutil.copytree(result,shifted/"result")
    shutil.copytree(active,shifted/"active")
    shutil.copyfile(base/"regions.i32",shifted/"regions.i32")
    xyz2=xyz.astype("<f4")
    xyz2[n:,1]+=2
    xyz2[n:,2]+=20
    with (shifted/"result/global_surface.vmesh").open("r+b") as f:
        f.seek(64)
        xyz2.tofile(f)
    second=shifted/"rims"
    second.mkdir()
    run("seams",shifted,second,32,threads,6,0,1)
    edges=np.fromfile(second/"matches.bin",dtype=[("pair","<i4",2),("metrics","<f4",4)])
    primary,=np.fromfile(second/"primary.i32","<i4")
    assert 0<primary<len(edges) and len(set(map(tuple,np.sort(edges["pair"],axis=1))))==len(edges)
    assert np.all(edges["metrics"][:,0]>24)
    for name in ("raw","trough"):
        d=second if name=="raw" else shifted/"negative"
        if name=="trough":
            d.mkdir()
            for f in ("matches.bin","halfedges.bin","components.bin","face_component.i32","primary.i32"):
                shutil.copyfile(second/f,d/f)
        run("evidence",shifted,d,base/"prob",base/name,threads)
        assert (d/"profiles.bin").stat().st_size==16*len(edges)
        run("bridge",shifted,d,threads)
        assert bool((d/"proposals.bin").stat().st_size)==(name=="raw"),name
    return ["physical/rims/"+s for s in ("matches.bin","profiles.bin","proposals.csv","claims.csv",
          "trial/placements.csv","trial/result/global_surface.vmesh","trial/result/coverage.json")]+[
          "physical/shifted/rims/"+s for s in ("matches.bin","primary.i32","profiles.bin","proposals.bin")]


def relay_fixture(folder,run,threads):
    """The last two pieces are too small even together. They can extend an existing surface in two waves."""
    from global_closeup_compare_extensions import records
    from global_closeup_main_join import inspect_plan
    base=folder/'group_chain'
    mesh,active,src=base/'result',base/'active',base/'rims'
    for path in (mesh,active,src):path.mkdir(parents=True)
    points=[];uv=[];tris=[];island=[]
    nv=nf=0
    with (mesh/'sections.csv').open('w') as sections,(active/'placements.csv').open('w') as poses,(src/'tray.bin').open('wb') as mask:
        sections.write('region,partner,v_begin,v_end,f_begin,f_end,offset_u,grid_step\n')
        poses.write('region,section,members,origin_u,origin_v,cos,sin,tx,ty,source_region,depth\n')
        for i,height in enumerate((400,400,160,160)):
            y,x=np.mgrid[0:height+1:4,0:401:4]
            n=x.size
            a=np.arange(n).reshape(x.shape)[:-1,:-1].ravel()+nv
            faces=np.concatenate([np.column_stack([a,a+1,a+102]),np.column_stack([a,a+102,a+101])])
            points.append(np.column_stack([np.full(n,50),y.ravel(),x.ravel()+408*i]))
            uv.append(np.column_stack([x.ravel()+768*i,y.ravel()]))
            tris.append(faces)
            island.append(np.full(n,i))
            start=22000000+i*800
            sections.write(f'{i},-1,{nv},{nv+n},{nf},{nf+len(faces)},{768*i},4\n')
            poses.write(f'{i},{i},1,{start},0,1,0,0,0,{i},0\n')
            mask.write(struct.pack('<6i',i,start,start+400,0,height,400*height))
            mask.write(b'\xff'*(50*height))
            nv+=n;nf+=len(faces)
    with (mesh/'global_surface.vmesh').open('wb') as stream:
        stream.write(struct.pack('<8s4I5Q',b'VESMESH1',1,0x01020304,3,64,nv,nf,64,64+12*nv,64+28*nv))
        for data,typ in [(points,'<f4'),(uv,'<f8'),(tris,'<i4')]:np.concatenate(data).astype(typ).tofile(stream)
    for path in (active/'parts.i32',base/'regions.i32'):np.arange(4,dtype='<i4').tofile(path)
    np.concatenate(island).astype('<i4').tofile(mesh/'global_surface_chart.i32')
    np.tile(np.array([-1,0,0],'<f4'),(nv,1)).tofile(mesh/'global_surface_nrm.f32')
    np.zeros(nv,'u1').tofile(mesh/'global_surface_support.u8')
    scan=folder/'main_join'
    run('measure',base,16,250000,threads)
    run('seams',base,src,16,threads)
    run('ledger',base,src,threads)
    run('evidence',base,src,scan/'prob',scan/'raw',threads)
    run('bridge',base,src,threads)
    choices=list(records(src/'proposals.bin'))
    # Parts 2 and 3 cover only 128k. They should stay home unless another
    # part connects them to a sufficiently large group in the same run.
    for label,minimum,expected in [('under',2,0),('chain',1,288000)]:
        test=src/label
        test.mkdir()
        (src/'proposals.bin').write_bytes(b''.join(data for a,b,n,data in choices if a>=minimum))
        run('stitch-promotions',base,src,test,threads)
        run('atlas',base,src,test,threads)
        score=json.loads((test/'result/coverage.json').read_text())
        assert score['credited_pixels']==expected and score['original_pixels']==448000
        with (test/'promotions.csv').open() as fp:
            moves=list(csv.DictReader(fp))
        assert len(moves)==3-minimum and all(int(x['keep'])==int(bool(expected)) for x in moves)
    initial=b''.join(data for a,b,n,data in choices if a==0 and b==1)
    (src/'proposals.bin').write_bytes(initial)
    prev=src/'initial'
    for name,credit in [('initial',320000),('join-groups',384000),('relay-groups',448000)]:
        trial=src/name
        trial.mkdir()
        if trial==prev:run('stitch',base,src,trial,threads)
        else:
            run(name,base,prev,trial,threads,json.loads((prev/'plan.json').read_text())['before'])
            info=inspect_plan(prev,trial,groups=True)
            assert info['joined']==(1 if name=='join-groups' else 2)
            if name=='relay-groups':
                assert info['through_arrivals']==1 and info['max_depth']==3
        run('atlas',base,src,trial,threads)
        (trial/'validation').mkdir()
        run('audit',trial,trial/'validation',threads)
        assert json.loads((trial/'validation/audit.json').read_text())['remaining_conflicts']==0
        shutil.copyfile(trial/'result/coverage.json',trial/'score.json')
        assert json.loads((trial/'score.json').read_text())['credited_pixels']==credit
    return ['group_chain/rims/relay-groups/'+k for k in ('group_contacts.csv','group_fits.csv','joints.bin','map.bin')]


def main_join_fixture(folder,run,threads):
    """Two independent 320k surfaces share a scanned rim after qualification."""
    from global_closeup_compare_extensions import records
    from global_closeup_main_join import inspect_plan
    base=folder/"main_join"
    result,active,d=base/"result",base/"active",base/"rims"
    for path in (result,active,d):path.mkdir(parents=True)
    y,x=np.mgrid[0:401:4,0:401:4]
    n=x.size
    xyz=np.concatenate([np.column_stack([np.full(n,50),y.ravel(),x.ravel()+408*i]) for i in range(4)])
    uv=np.concatenate([np.column_stack([x.ravel()+768*i,y.ravel()]) for i in range(4)])
    a=np.arange(n).reshape(x.shape)[:-1,:-1].ravel()
    square=np.concatenate([np.column_stack([a,a+1,a+102]),np.column_stack([a,a+102,a+101])])
    count=len(square)
    with (result/"global_surface.vmesh").open("wb") as f:
        f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,4*n,4*count,64,64+48*n,64+112*n))
        xyz.astype("<f4").tofile(f)
        uv.astype("<f8").tofile(f)
        for i in range(4):(square+i*n).astype("<i4").tofile(f)
    for path in (active/"parts.i32",base/"regions.i32"):np.arange(4,dtype="<i4").tofile(path)
    np.repeat(np.arange(4,dtype="<i4"),n).tofile(result/"global_surface_chart.i32")
    np.tile(np.array([-1,0,0],"<f4"),(4*n,1)).tofile(result/"global_surface_nrm.f32")
    np.zeros(4*n,"u1").tofile(result/"global_surface_support.u8")
    with (result/"sections.csv").open("w") as sections,(active/"placements.csv").open("w") as poses:
        sections.write("region,partner,v_begin,v_end,f_begin,f_end,offset_u,grid_step\n")
        poses.write("region,section,members,origin_u,origin_v,cos,sin,tx,ty,source_region,depth\n")
        for i in range(4):
            sections.write(f"{i},-1,{i*n},{(i+1)*n},{i*count},{(i+1)*count},{768*i},4\n")
            poses.write(f"{i},{i},1,{22000000+i*800},0,1,0,0,0,{i},0\n")
    for kind in ("prob","raw"):
        src=folder/"physical"/kind/"0"
        dest=base/kind/"0"
        dest.mkdir(parents=True)
        conf=json.loads((src/".zarray").read_text())
        conf['shape'][-1]=1792
        (dest/".zarray").write_text(json.dumps(conf))
        for i in range(4):
            tile=dest/"0"/str(i)
            tile.mkdir(parents=True)
            for j in ("3","6","9"):shutil.copyfile(src/"0"/str(i)/"3",tile/j)
    run("measure",base,16,250000,threads)
    run("seams",base,d,16,threads)
    with (d/"tray.bin").open("wb") as f:
        for i in range(4):
            start=22000000+i*800
            f.write(struct.pack("<6i",i,start,start+400,0,400,160000))
            f.write(b"\xff"*20000)
    run("ledger",base,d,threads)
    run("evidence",base,d,base/"prob",base/"raw",threads)
    run("bridge",base,d,threads)
    all_offers=list(records(d/"proposals.bin"))
    assert {(a,b) for a,b,_,_ in all_offers}=={(0,1),(1,2),(2,3)}
    from global_closeup_fitted import claims,cache,SCHEMA
    from global_closeup import sha
    fitted=base/"fitted"
    fitted.mkdir()
    run("fitted-lines",base,fitted/"stats.json",threads,268435456,fitted/"plan.json")
    info=dict(schema=SCHEMA,physical=dict(fitted_ledger=str(fitted/"plan.json")),
              hashes=dict(fitted_ledger=sha(fitted/"plan.json")))
    for filename in ("components.bin","face_component.i32"):
        shutil.copyfile(d/filename,fitted/filename)
    cache(fitted,info)
    assert claims(fitted,base,info)["reference_pixels"]==640000
    assert (fitted/"claims.csv").read_text()==(d/"claims.csv").read_text()
    (d/"proposals.bin").write_bytes(b"".join(data for a,b,_,data in all_offers if a!=1))
    before=d/"before"
    after=d/"after"
    for trial in (before,after):
        trial.mkdir()
        if trial==before:run("stitch",base,d,trial,threads)
        else:run("join-mains",base,before,trial,threads,json.loads((before/"plan.json").read_text())["before"])
        run("atlas",base,d,trial,threads)
        audit=trial/"validation"
        audit.mkdir()
        run("audit",trial,audit,threads)
        assert json.loads((audit/"audit.json").read_text())['remaining_conflicts']==0
        run("review-lines",trial,trial/"lines.json",threads,268435456)
        flow=json.loads((trial/"lines.json").read_text())
        score=json.loads((trial/"result/coverage.json").read_text())
        assert score['credited_pixels']==640000
        assert score['qualifying_components']==(2 if trial==before else 1)
        from global_closeup_readback import reconcile
        (fitted/"inputs.json").write_text(json.dumps(info))
        checked=dict(original=dict(total=640000,tray=640000), export=score,
                     retention=dict(credited_pixels=640000,remaining_original_tray_pixels=0,tray_percent=0))
        report=reconcile(fitted,trial,checked)
        assert report["wholly_recovered_strips"]==4 and report["remaining"]==0
        recoveries=trial/"result/recoveries.csv"
        valid=recoveries.read_bytes()
        swapped=valid.splitlines(keepends=True)
        # Every piece has the same area. Matching totals cannot detect
        # charging a piece to another physical group.
        swapped[1],swapped[-1]=swapped[-1],swapped[1]
        recoveries.write_bytes(b"".join(swapped))
        try:reconcile(fitted,trial,checked)
        except ValueError:pass
        else:raise AssertionError("Misassigned original claims passed readback")
        finally:recoveries.write_bytes(valid)
        assert all(flow[k]==v for k,v in score['render_strips'].items())
        assert flow['review_lines'] and flow['flow_width']<=268435456//400
        shutil.copyfile(trial/"result/coverage.json",trial/"score.json")
    check=inspect_plan(before,after)
    assert check['joined']==1 and check['new_joints']>=4 and check['max_depth']==2
    files=['main_join/rims/after/'+f for f in ('map.bin','joints.bin','lines.json','result/global_surface.vmesh')]
    promoted=d/"promoted"
    promoted.mkdir()
    run("stitch-promotions",base,d,promoted,threads)
    assert (promoted/"map.bin").read_bytes()==(before/"map.bin").read_bytes()
    assert (promoted/"joints.bin").read_bytes()==(before/"joints.bin").read_bytes()
    for mode in ('join-main-islands','join-main-search','join-main-hinges','join-all-mains'):
        sub=d/mode
        sub.mkdir()
        run(mode,base,before,sub,threads,json.loads((before/"plan.json").read_text())["before"])
        check=inspect_plan(before,sub,mode!='join-main-islands')
        assert check['joined']==1 and not check['released'] and check['max_depth']==2
        files+=['main_join/rims/'+mode+'/'+k for k in ('map.bin','joints.bin','pre_frames.i32','main_joins.csv')]
    # A round-six frame can receive an independent arrival through
    # the original island. Its other island cannot act as a relay.
    from global_closeup_metrics import MAP
    sixth=d/'sixth'
    shutil.copytree(before,sixth)
    depth=np.fromfile(before/'map.bin',MAP)
    depth['depth'][:2]=6
    depth.tofile(sixth/'map.bin')
    for number,active in enumerate(([0,0,0,0],[1,0,0,0],[0,1,0,0])):
        test=d/('sibling'+str(number))
        test.mkdir()
        np.asarray(active,'u1').tofile(test/'stationary.u8')
        run('join-main-wave',base,sixth,test,threads,json.loads((before/'plan.json').read_text())['before'])
        m=np.fromfile(test/'map.bin',MAP)
        assert m['depth'].max()==6 and np.array_equal(m['pose'][:2],depth['pose'][:2])
        if number<2:
            assert np.array_equal(m,depth)
        else:
            assert np.all(m['root']==m['root'][0]) and np.all(m['depth']==6)
            assert np.all(m['frame']==depth['frame'][0])
        files+=['main_join/rims/'+test.name+'/'+k for k in ('map.bin','joints.bin','main_joins.csv')]
    # Keep only one original connection, leaving two whole unqualified
    # groups. Preserve it exactly when those two neighbours can join.
    (d/'proposals.bin').write_bytes(b''.join(data for a,b,_,data in all_offers if a==0))
    one=d/'one_pair'
    one.mkdir()
    run('stitch',base,d,one,threads)
    run('atlas',base,d,one,threads)
    (one/'validation').mkdir()
    run('audit',one,one/'validation',threads)
    old_score=json.loads((one/'result/coverage.json').read_text())
    assert old_score['credited_pixels']==320000
    shutil.copyfile(one/'result/coverage.json',one/'score.json')
    trial=d/'recovered'
    trial.mkdir()
    run('join-groups',base,one,trial,threads,json.loads((one/'plan.json').read_text())['before'])
    result=inspect_plan(one,trial,groups=True)
    assert result['joined']==result['from_small_pairs']==1
    run('atlas',base,d,trial,threads)
    (trial/'validation').mkdir()
    run('audit',trial,trial/'validation',threads)
    assert json.loads((trial/'result/coverage.json').read_text())['credited_pixels']==640000
    assert json.loads((trial/'validation/audit.json').read_text())['remaining_conflicts']==0
    # A reused match is not an independent scan witness.
    file=trial/'group_fits.csv'
    original=file.read_bytes()
    with file.open() as stream:
        records_csv=list(csv.DictReader(stream))
    hit=next(r for r in records_csv if r['verdict']=='joined')
    hit['second']=hit['first']
    with file.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=records_csv[0].keys())
        writer.writeheader();writer.writerows(records_csv)
    try:inspect_plan(one,trial,groups=True)
    except ValueError:pass
    else:raise AssertionError('One scan contact counted twice')
    file.write_bytes(original)
    files+=['main_join/rims/recovered/'+k for k in ('map.bin','joints.bin','pre_frames.i32','group_fits.csv')]
    run('review-turns',before,before/'turns.json',threads,268435456)
    planned=json.loads((before/'turns.json').read_text())
    assert all(planned[k]==v for k,v in json.loads((before/'lines.json').read_text()).items())
    assert not planned['turns'] and planned['turned']['review_lines']==planned['review_lines']
    # Rasterize a tall piece for an actual 90-degree submask, with a gutter on both axes.
    tall=d/'tall'
    export=tall/'result'
    export.mkdir(parents=True)
    xy=np.array([[16,16],[416,16],[416,816],[16,816]],dtype='<f8')
    with (export/'global_surface.vmesh').open('wb') as f:
        f.write(struct.pack('<8s4I5Q',b'VESMESH1',1,0x01020304,3,64,4,2,64,112,176))
        np.column_stack((xy,np.zeros(4))).astype('<f4').tofile(f)
        xy.tofile(f)
        np.array([0,1,2,0,2,3],'<i4').tofile(f)
    np.zeros(4,'<i4').tofile(export/'global_surface_frame.i32')
    (export/'frames.csv').write_text('index,x,w,h,depth,n,area,bridge\n0,0,432,832,1,1,320000,0\n')
    run('review-turns',tall,tall/'turns.json',threads,268435456,tall/'ledger.json')
    rotated=json.loads((tall/'turns.json').read_text())
    assert rotated['height_limit']==400 and rotated['turns']==[[0,90,0]] and rotated['total']==320000
    assert rotated['review_lines']==rotated['turned']['review_lines']==1 and not rotated['turned']['split']
    from global_closeup_upright import balance,check as check_rows,upright,line_lower_bound
    ledger=json.loads((tall/'ledger.json').read_text())
    assert check_rows(upright(ledger))[2]==[[0]]
    # The tall piece can use its own narrow row while the shorter
    # neighbours fit on one wide line. All dimensions include the gap.
    assert balance([(6,10),(6,4),(6,4)],60,1)==[(0,1),(1,3)]
    assert balance([(3,4)]*4,40,1)==[(0,2),(2,4)]
    assert balance([],1,0)==[]
    assert line_lower_bound([],1,0)==0
    assert line_lower_bound([(6,10),(6,4),(6,4)],60,1)==2
    assert line_lower_bound([(6,10),(6,4),(6,4)],60,1,8)==3
    # Independent enumeration for the ordering and both tie breaks.
    from itertools import product
    for sequence in product([(2,3),(5,2),(2,6)],repeat=5):
        def cost(parts):
            rect=[(sum(x for x,_ in sequence[i:j])+j-i-1,max(y for _,y in sequence[i:j])) for i,j in parts]
            if any(w*h>30 for w,h in rect):return (999,0,0)
            return len(rect),max(w for w,h in rect),sum(w*h for w,h in rect)
        options=[]
        for mask in range(16):
            indices=[0]+[i for i in range(1,5) if mask & (1<<(i-1))]+[5]
            options.append(cost(list(zip(indices,indices[1:]))))
        assert cost(balance(sequence,30,1))==min(options)
        # The relaxation is independent of the actual order. Check it
        # against every ordering and feasible partition in this fixture.
        assert line_lower_bound(sequence,30,1)<=min(options)[0]
        for width in (6,10):
            feasible=min(opt[0] for opt in options if opt[1]<=width)
            assert line_lower_bound(sequence,30,1,width)<=feasible
    # Two short pieces fit into one row when an intervening tall union moves.
    example=dict(ledger,pieces=3,fragments=3,main_pieces=3,lines=3,main_area_vox2=960000,covered_px=960000,
                 page_h=3000,page_w=1010,source_w=3000,source_h=800,flow_width=818,max_line_pixels=660000,
                 piece_list=[[0,800,0,400,320000,320000,0],[850,1250,0,800,320000,320000,0],
                             [1300,2100,0,400,320000,320000,0]],
                 line_list=[[0,400,0],[496,800,0],[1392,400,0]],
                 fragment_list=[[0,0,0,800,0,400,0],[1,1,850,1250,0,800,0],[2,2,1300,2100,0,400,0]])
    assert check_rows(upright(example))[0]['review_lines']==3
    # A native soft wrap leaves only the occupied y bounds on each
    # half. Reassemble in the source frame, without crediting either
    # half as a second piece. Reject omissions and repeated columns.
    from global_closeup_upright import whole_locations
    from global_closeup_line_turns import crosswalk
    wrapped=dict(example,split_main_pieces=1,fragments=4,lines=4,
                 line_list=[[0,300,0],[396,370,0],[862,800,0],[1758,400,0]],
                 fragment_list=[[0,0,0,700,0,300,0],[0,1,700,800,30,400,0],
                                [1,2,850,1250,0,800,0],[2,3,1300,2100,0,400,0]])
    assert check_rows(wrapped,allow_split=True)[0]['review_lines']==4
    from global_closeup_compact import build,verify_plan
    compact=build(wrapped,1648)
    summary,boxes,ids,crops=verify_plan(wrapped,compact)
    assert summary["review_lines"]==2 and len(crops)==4 and ids==[[1],[0,2]]
    from global_closeup_compact import build_complete
    with_tray=dict(wrapped,pieces=5,fragments=6,lines=6,tray_pieces=2,covered_px=1015800,tray_area_vox2=55800,
                   piece_list=wrapped["piece_list"]+[[2200,2420,0,100,22000,22000,1],
                                                    [2470,2730,0,130,33800,33800,1]],
                   line_list=wrapped["line_list"]+[[2400,100,1],[2600,130,1]],
                   fragment_list=wrapped["fragment_list"]+[[3,4,2200,2420,0,100,0],[4,5,2470,2730,0,130,0]])
    complete=build_complete(with_tray,1648)
    both,rects,grouping,fullmap=verify_plan(with_tray,complete)
    assert grouping==[[1],[0,2],[4,3]] and both["total_lines"]==3 and both["tray_lines"]==1
    assert len(fullmap)==6 and sum(f[6] for f in complete["piece_list"])==2
    assert rects[-1][2:]==[528,130] and both["tray_pixels"]==55800
    for col in (0,1,2,3,4,5,6):
        bad=dict(complete,fragment_list=[list(row) for row in complete["fragment_list"]])
        bad["fragment_list"][-1][col]+=1
        try:verify_plan(with_tray,bad)
        except ValueError:pass
        else:raise AssertionError("Accepted changed tray fragment")
    for col in (2,3,4,5,6):
        bad=dict(compact,fragment_list=[list(row) for row in compact["fragment_list"]])
        bad["fragment_list"][1][col]+=1
        try:verify_plan(wrapped,bad)
        except ValueError:pass
        else:raise AssertionError("Accepted changed source interval")
    restored=upright(wrapped,width_limit=1648)
    assert restored['split_main_pieces']==0 and restored['fragments']==3 and check_rows(restored)[2]==[[1],[0,2]]
    crosswalk(wrapped,restored,base/'restored.csv')
    reference=whole_locations(restored,base/'restored.csv')
    assert reference[0]['covered_pixels']=='320000' and reference[0]['new_line']=='2'
    for column in (699,701):
        invalid=dict(wrapped,fragment_list=[list(t) for t in wrapped['fragment_list']])
        invalid['fragment_list'][1][2]=column
        try:upright(invalid)
        except ValueError:pass
        else:raise AssertionError('Accepted a gapped or duplicated source column')
    move=dict(piece=1,source_index=1,display_index=0,distance=1,planned=2,prior_lines=3)
    changed=upright(example,width_limit=1648)
    assert check_rows(changed)[2]==[[1],[0,2]]
    assert check_rows(upright(example,width_limit=1647))[0]['review_lines']==3
    changed['layout_by_height']=1647
    try:check_rows(changed)
    except ValueError:pass
    else:raise AssertionError('Accepted overwide height-sorted line')
    changed=upright(example,move)
    assert check_rows(changed)[2]==[[1],[0,2]]
    changed.pop('layout_move')
    try:check_rows(changed)
    except ValueError:pass
    else:raise AssertionError('Undeclared reordering')
    for bad in ('shift','overlap','budget'):
        trial=upright(ledger)
        if bad=='shift':trial['fragment_list'][0][4]+=1
        elif bad=='overlap':trial['fragment_list'][0][6]=-1
        else:trial['max_line_pixels']=319999
        try:check_rows(trial)
        except ValueError:pass
        else:raise AssertionError('Accepted invalid upright ledger '+bad)
    files.append('main_join/rims/tall/ledger.json')
    return files+['main_join/rims/'+f+'/turns.json' for f in ('before','tall')]


def tiny_connector(folder,run,threads):
    """The only path between two 160k pieces crosses an 8 by 24 island."""
    base=folder/"tiny"
    prior=base/"rims"
    initial=prior/"assembly"
    initial.mkdir(parents=True)
    source=base/"result"
    source.mkdir()
    active=base/"active"
    active.mkdir()
    scan=folder/"physical"
    xyz,uv,faces,chart=[],[],[],[]
    with (source/"sections.csv").open("w") as sections,(active/"placements.csv").open("w") as poses, \
            (prior/"tray.bin").open("wb") as tray:
        sections.write("region,partner,v_begin,v_end,f_begin,f_end,offset_u,grid_step\n")
        poses.write("region,section,members,origin_u,origin_v,cos,sin,tx,ty,source_region,depth\n")
        for i,(x0,y0,w,h) in enumerate(((0,0,400,400),(408,188,8,24),(424,0,400,400))):
            v,f=len(xyz),len(faces)
            for y in range(0,h+1,4):
                for x in range(0,w+1,4):
                    k=len(xyz)
                    xyz.append((50,y0+y,x0+x))
                    uv.append((768*i+x,y))
                    chart.append(i)
                    if x and y:
                        b=k-(w//4+1)
                        faces.extend(((b-1,b,k),(b-1,k,k-1)))
            left=22000000+i*800
            sections.write(f"{i},-1,{v},{len(xyz)},{f},{len(faces)},{768*i},4\n")
            poses.write(f"{i},{i},1,{left},0,1,0,0,0,{i},0\n")
            tray.write(struct.pack("<6i",i,left,left+w,0,h,w*h))
            tray.write(b"\xff"*(w*h//8))
    n=len(xyz)
    with (source/"global_surface.vmesh").open("wb") as f:
        f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,n,len(faces),64,64+12*n,64+28*n))
        np.asarray(xyz,"<f4").tofile(f)
        np.asarray(uv,"<f8").tofile(f)
        np.asarray(faces,"<i4").tofile(f)
    np.asarray(chart,"<i4").tofile(source/"global_surface_chart.i32")
    np.tile(np.array([-1,0,0],"<f4"),(n,1)).tofile(source/"global_surface_nrm.f32")
    np.zeros(n,"u1").tofile(source/"global_surface_support.u8")
    for path in ("regions.i32","active/parts.i32"):
        np.arange(3,dtype="<i4").tofile(base/path)
    run("measure",base,16,250000,threads)
    run("seams",base,prior,12,threads,4)
    run("ledger",base,prior,threads)
    # Start with no usable links. Only evidence from the new scan can join them.
    for name in ("matches.bin","profiles.bin","split_corners.u32","split_diagonals.i32","excluded.i32"):
        (prior/name).write_bytes(b"")
    run("bridge",base,prior,threads)
    run("diagnose",base,prior,threads)
    run("stitch",base,prior,initial,threads)
    run("atlas",base,prior,initial,threads)
    (initial/"validation").mkdir()
    run("audit",initial,initial/"validation",threads)
    assert not (initial/"joints.bin").stat().st_size
    for label in ("large","trough","raw"):
        extra=base/label
        extra.mkdir()
        run("rescan-island-corners" if label=="large" else "rescan-small",base,initial,extra,
            scan/"prob",scan/("trough" if label=="trough" else "raw"),threads,12)
        if label=="large":
            assert not (extra/"new_matches.bin").stat().st_size
            continue
        assert (extra/"new_matches.bin").stat().st_size>=4*24
        from global_closeup_small_pieces import probe_summary
        inspected=probe_summary(initial,extra)
        assert inspected["by_small_endpoints"]==[0,inspected["pairs"],0]
        assert (inspected["clear"]>=4)==(label=="raw")
        run("small-pivots",base,initial,extra,threads,extra)
        if label=="trough":
            assert not (extra/"pivots.bin").stat().st_size
            continue
        blocked=base/"former"
        blocked.mkdir()
        run("refit-whole",base,initial,blocked,threads,extra)
        assert not (blocked/"pivots.bin").stat().st_size
        run("try-islands",base,initial,blocked,threads,extra)
        assert (blocked/"no_landings.json").is_file()
        run("small-try-islands",base,initial,extra,threads,extra)
        assert (extra/"landings.bin").stat().st_size==2*48
        shutil.copyfile(prior/"tray.bin",extra/"tray.bin")
        run("ledger",base,extra,threads)
        final=extra/"assembly"
        final.mkdir()
        run("landings",base,initial,final)
        run("atlas",base,extra,final,threads)
        (final/"validation").mkdir()
        run("audit",final,final/"validation",threads)
        audit=json.loads((final/"validation/audit.json").read_text())
        assert not any(audit[k] for k in ("incident","remaining_conflicts","out_of_band_faces"))
        coverage=json.loads((final/"result/coverage.json").read_text())
        assert coverage["credited_pixels"]==320192 and coverage["qualifying_components"]==1,coverage
    return ["tiny/raw/"+s for s in ("new_matches.bin","pivots.bin","landings.bin",
            "assembly/result/global_surface.vmesh")]


def oblique_fixture(folder, run, threads):
    """Two diagonally separated sheets. Only the corners face the gap."""
    control=folder/"physical"
    work=folder/"oblique"
    shutil.copytree(control/"result",work/"result")
    shutil.copytree(control/"active",work/"active")
    shutil.copyfile(control/"regions.i32",work/"regions.i32")
    grid=101*101
    mesh=work/"result/global_surface.vmesh"
    xyz=np.fromfile(mesh,"<f4",count=6*grid,offset=64).reshape(-1,3)
    xyz[grid:,1]+=404
    xyz[grid:,2]-=4
    with mesh.open("r+b") as f:
        f.seek(64)
        xyz.tofile(f)
    rim=work/"rims"
    rim.mkdir()
    run("measure",work,16,250000,threads)
    run("seams",work,rim,12,threads,4)
    shutil.copyfile(control/"rims/tray.bin",rim/"tray.bin")
    run("ledger",work,rim,threads)
    run("evidence",work,rim,control/"prob",control/"raw",threads)
    run("bridge",work,rim,threads)
    prior=rim/"assembly"
    prior.mkdir()
    run("stitch",work,rim,prior,threads)
    run("atlas",work,rim,prior,threads)
    (prior/"validation").mkdir()
    run("audit",prior,prior/"validation",threads)
    assert (prior/"joints.bin").stat().st_size==0
    def scan(name, ct):
        path=work/name
        path.mkdir()
        run("rescan" if name=="ordinary" else "rescan-corners",work,prior,path,
            control/"prob",ct,threads,12)
        pairs=np.fromfile(path/"new_matches.bin",dtype=[("edge","<i4",2),("metrics","<f4",4)])
        profiles=np.fromfile(path/"new_profiles.bin","u1").reshape(-1,16)
        assert len(pairs)==len(profiles)
        return pairs,profiles
    ordinary,_=scan("ordinary",control/"raw")
    measured,profiles=scan("sides",control/"raw")
    assert not len(ordinary) and len(measured)>=2
    edges=np.fromfile(rim/"halfedges.bin","<i4").reshape(-1,3)
    assert np.all(np.abs(measured["metrics"][:,3])<1.e-6)
    steps=np.ceil(measured["metrics"][:,0]/2).astype(int)
    assert np.array_equal(profiles[:,0],steps*3+4)
    assert np.array_equal(profiles[:,0],profiles[:,1])
    # The middle path goes through y=401,x=403. Each flank has
    # one probe within half a voxel of its own artificial CT trough.
    pair=xyz[edges[measured["edge"],:2]].mean(axis=2)
    target,=np.flatnonzero((pair[:,0,1]==398)&(pair[:,1,2]==406))
    assert np.all(pair[target]==[[50,398,400],[50,404,406]])
    for y in (400,402):
        ct=work/("flank"+str(y))
        shutil.copytree(control/"raw",ct)
        tile=ct/"0/0/3/3"
        chunk=np.fromfile(tile,"u1").reshape(128,128,128)
        chunk[50,y%128,403%128]=0
        chunk.tofile(tile)
        path="trough"+str(y)
        tested,obstructed=scan(path,ct)
        assert np.array_equal(measured,tested)
        assert obstructed[target,6]>0 and obstructed[target,0]>obstructed[target,1],obstructed[target]
        middle=ct/"middle"
        middle.mkdir()
        shutil.copyfile(work/path/"new_matches.bin",middle/"matches.bin")
        shutil.copyfile(rim/"halfedges.bin",middle/"halfedges.bin")
        run("evidence",work,middle,control/"prob",ct,threads)
        central=np.fromfile(middle/"profiles.bin","u1").reshape(-1,16)
        assert central[target,0]==central[target,1]==steps[target]
    from global_closeup_extend import verify_corner_profiles
    check=work/"readback"
    (check/"assembly/result").mkdir(parents=True)
    for name in ("global_surface.vmesh","global_surface_nrm.f32"):
        shutil.copyfile(prior/"result"/name,check/"assembly/result"/name)
    shutil.copyfile(rim/"halfedges.bin",check/"halfedges.bin")
    measured.tofile(check/"matches.bin")
    profiles.tofile(check/"profiles.bin")
    report=verify_corner_profiles(check/"assembly",np.array([target]))
    assert report["links"]==1 and report["samples"]==steps[target]*3+4
    for damage in ("centre_only","changed_endpoints"):
        bad=profiles.copy()
        if damage=="centre_only":
            bad[target,:2]=steps[target]
        else:
            other=measured.copy()
            other["metrics"][target,0]+=.5
            other.tofile(check/"matches.bin")
        bad.tofile(check/"profiles.bin")
        try:
            verify_corner_profiles(check/"assembly",np.array([target]))
        except ValueError as e:
            assert str(e)==("Incomplete three-path corner profile" if damage=="centre_only"
                            else "Corner endpoints changed since probing"),str(e)
        else:
            raise AssertionError("Corrupt corner accepted")
    return ["oblique/"+name for name in ("sides/new_matches.bin","sides/new_profiles.bin",
             "trough400/new_profiles.bin","trough402/new_profiles.bin")]


def corner_fixture(folder,run,threads,occupied=False,pivot=False,point=False,trim=False,exe=None):
    """An upper lip crosses the other sheet in UV, 14 vox away in scanner space."""
    base=folder/("trim" if trim else "point" if point else "pivot" if pivot else "occupied" if occupied else "corner")
    pieces=3 if occupied else 2
    result=base/"result"
    active=base/"active"
    result.mkdir(parents=True)
    active.mkdir()
    xbase=22_000_000
    xyz,uv,tri,chart=[],[],[],[]
    with (result/"sections.csv").open("w") as sections,(active/"placements.csv").open("w") as poses:
        sections.write("region,partner,v_begin,v_end,f_begin,f_end,offset_u,grid_step\n")
        poses.write("region,section,members,origin_u,origin_v,cos,sin,tx,ty,source_region,depth\n")
        for i in range(pieces):
            v,f=len(xyz),len(tri)
            numbers={}
            for y in range(0,401,4):
                lip=413 if pivot else 553
                # A narrow finger bends back over the gap in UV. It
                # belongs to the donor via the high shelf and is fourteen
                # voxels above the seam throughout the measured contact.
                last=lip if not i and y>=320 else 413 if trim and not i else 401
                for x in range(0,last,4):
                    k=len(xyz)
                    numbers[x,y]=k
                    z=50 if i else 50+min(14,max(0,y-208)/8)
                    if trim and not i and x>400:z=64
                    xyz.append([z,y,x+i*408])
                    uv.append([x+i*768,y])
                    chart.append(i)
                    if trim and not i and x==404 and y<=320:continue
                    if x and (x,y-4) in numbers:
                        a,b=numbers[x-4,y-4],numbers[x,y-4]
                        tri.extend([(a,b,k),(a,k,k-1)])
            if point:
                # A tiny neighbour shares a vertex but no edge with
                # either possible donor. Keep its triangle in place.
                corner=len(xyz)-1
                for dy in (0,4):
                    xyz.append([z,y+dy,x+4+i*408])
                    uv.append([x+4+i*768,y+dy])
                    chart.append(i)
                tri.append((corner,corner+1,corner+2))
            sections.write(f"{i},-1,{v},{len(xyz)},{f},{len(tri)},{768*i},4\n")
            poses.write(f"{i},{i},1,{xbase+i*800},0,1,0,0,0,{i},0\n")
    n=len(xyz)
    with (result/"global_surface.vmesh").open("wb") as f:
        f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,n,len(tri),64,64+12*n,64+28*n))
        np.asarray(xyz,"<f4").tofile(f)
        np.asarray(uv,"<f8").tofile(f)
        np.asarray(tri,"<i4").tofile(f)
    np.asarray(chart,"<i4").tofile(result/"global_surface_chart.i32")
    np.tile(np.array([-1,0,0],"<f4"),(n,1)).tofile(result/"global_surface_nrm.f32")
    np.zeros(n,"u1").tofile(result/"global_surface_support.u8")
    for path in ("regions.i32","active/parts.i32"):
        np.arange(pieces,dtype="<i4").tofile(base/path)
    run("measure",base,16,250000,threads)
    d=base/"rims"
    d.mkdir()
    run("seams",base,d,24,threads,4)
    control=folder/"physical"
    if occupied:
        # The right-hand seam has already made a main. Test the left
        # lip in the remaining space, preserving the installed seam.
        for kind in ("prob","raw"):
            for row in range(4):
                tile=control/kind/"0"/"0"/str(row)
                shutil.copyfile(tile/"3",tile/"6")
    shutil.copyfile(control/"rims/tray.bin",d/"tray.bin")
    run("ledger",base,d,threads)
    run("evidence",base,d,control/"prob",control/"raw",threads)
    run("bridge",base,d,threads)
    if occupied:
        run("diagnose",base,d,threads)
        trial=d/"trial"
        trial.mkdir()
        run("stitch",base,d,trial,threads)
        run("atlas",base,d,trial,threads)
        check=trial/"validation"
        check.mkdir()
        run("audit",trial,check,threads)
        assert json.loads((trial/"plan.json").read_text())["joined"]==1
        surface=trial/"result/global_surface.vmesh"
        before=surface.read_bytes()
        if not trim:
            projected=base/'projected'
            projected.mkdir()
            run('project-groups',base,trial,projected,threads)
            from global_closeup_group_survey import summarize
            projection=summarize(trial,projected)
            assert projection['donors']==projection['both_donors']==1 and projection['estimated_both']>100000,projection
            assert projection['best_by_donor']['anchor_overlap']>0 and surface.read_bytes()==before
            run("openings",base,trial,trial/"openings.csv",threads)
            with (trial/"openings.csv").open() as f:
                best,=list(csv.DictReader(f))
            assert best["verdict"]=="measured" and int(best["support"])>=2 and int(best["donor"])==0,best
            assert 100000<float(best["moved"])<float(best["donor_pixels"]) and surface.read_bytes()==before
        # Model a preservation campaign whose first partition needed
        # zero cuts. Extending it must leave the first seam in place.
        for name in ("split_corners.u32","split_diagonals.i32","excluded.i32"):
            (d/name).write_bytes(b"")
        new=base/"extension"
        new.mkdir()
        if not trim:
            # A clear witness by itself cannot support a cut. This
            # synthetic lip has two usable bridges but exceeds the
            # maximum size for a short contact. The installer must
            # reject it even with a valid prior displacement ledger.
            offers=base/'cut_links'
            offers.mkdir()
            run('fit-group-cuts',base,trial,offers,threads)
            records=list(csv.DictReader((offers/'pivots.csv').read_text().splitlines()))
            assert records and all(int(r['links'])>=2 and r['first']!=r['support'] for r in records)
            copy=base/'cut_parent'
            shutil.copytree(d,copy)
            np.arange((d/'components.bin').stat().st_size//16,dtype='<i4').tofile(copy/'ancestor.i32')
            (copy/'rim_delta.csv').write_text('proposal,corner,vertex,island,dx,dy\n')
            late=base/'cut_trial'
            late.mkdir()
            run('install-group-cuts',base,copy/'trial',offers,late,threads)
            assert json.loads((late/'no_landings.json').read_text())['attachments']==0
            assert not (late/'landings.bin').exists() and surface.read_bytes()==before
            # The receiver has an installed seam. Check the new search
            # directly against the remaining donor and this exact receiver.
            guided=base/"guided"
            guided.mkdir()
            run("physical-links",base,trial,guided,threads)
            status=np.fromfile(guided/"clearance.u8","u1")
            assert len(status)*24==(d/"matches.bin").stat().st_size and np.any(status>=5)
            table=guided/"pairs.csv"
            anchor=int(best['anchor'])
            table.write_text("rank,donor,anchor,independent_bound,donor_pixels\n"
                             f"1,0,{anchor},2,{best['donor_pixels']}\n")
            run("direct-pivots",base,trial,guided,threads,table)
            run("direct-pages",base,trial,guided,guided/"openings.csv",threads)
            poses=list(csv.DictReader((guided/"pivots.csv").read_text().splitlines()))
            assert poses and all(p["alternate"]=="9" and int(p["links"])>=2 for p in poses)
            successes=[r for r in csv.DictReader((guided/"openings.csv").read_text().splitlines())
                       if r["verdict"]=="measured" and int(r["donor"])==0]
            assert successes and surface.read_bytes()==before
            repeat=base/"sweep"
            repeat.mkdir()
            run("direct-sweep",base,trial,repeat,threads,table,5)
            for filename in ("pivots.bin","pivots.csv","direct.csv"):
                assert (repeat/filename).read_bytes()==(guided/filename).read_bytes()
            run("inspect-cuts",base,trial,guided,guided/"census.csv",threads)
            detail=list(csv.DictReader((guided/"census.csv").read_text().splitlines()))
            assert len(detail)==len(poses)
            measured={r["proposal"]:r for r in csv.DictReader((guided/"openings.csv").read_text().splitlines())}
            for r in detail:
                assert all(r[k]==v for k,v in measured[r['proposal']].items())
                assert int(r['faces'])==sum(int(r[k]) for k in
                      ('pinned','prior_cut','anchor_faces','member_faces','seam_faces',
                       'detached','one_link','short_span','other','selected'))
                assert (int(r['free'])>=2)==bool(int(r['faces']))
                if r['verdict']=='measured':assert 0<int(r['selected'])<=int(r['faces'])
            # Rigid-only wins and a search with no landing are both valid.
            # The final audit must account for every movement, including zero.
            elastic=base/"elastic"
            elastic.mkdir()
            run("rim-fit",base,trial,elastic,threads,table)
            run("inspect-rims",base,trial,elastic,elastic/"inspection.csv",threads)
            # Exercise the campaign wrapper with real proposals and the
            # original mask. Only the SSD policy is inapplicable to this
            # tiny fixture in the test workspace.
            from global_closeup import read, save, sha
            from global_closeup_final_rims import prepare
            from unittest.mock import patch
            save(base/"source.json",dict())
            save(d/"source.json",dict(parent=str(base),cut=dict(keep_faces=True,prior=str(base)),physical={}))
            save(d/"clip.json",dict(rc=0,inputs=sha(base/"source.json")))
            pixels=read(trial/"result/coverage.json")["original_pixels"]
            save(d/"partition.json",dict(before=pixels,retained=pixels,faces_removed=0,inherited_probes=len(status)))
            for label in ("bridge","diagnose","ledger"):
                save(d/(label+".json"),dict(rc=0,inputs=sha(d/"source.json")))
            save(trial/"score.json",dict(cuts=dict(rollback_required=False),retention=read(trial/"result/coverage.json")))
            save(base/"result.json",dict(source=str(base),atlas=str(trial),retains_source=True,
                 source_readback=dict(source_faces_once=True,source_world_positions_exact=True,
                 vertex_provenance_exact=True,score_sha256=sha(trial/"score.json")),
                 validation=dict(sha256=sha(check/"audit.json")),score=read(trial/"score.json")))
            with patch("global_closeup.verify",return_value={}):
                auto=base/"auto"
                proof=prepare(base,auto,exe,threads,10)
                assert proof and proof==prepare(base,auto,exe,threads,10)
                from global_closeup_compare_extensions import records
                direct=list(csv.DictReader((auto/"rigid/pivots.csv").read_text().splitlines()))
                ordinary=[]
                for (a,b,n,data),row in zip(records(auto/"rigid/pivots.bin"),direct,strict=True):
                    count=struct.unpack_from('<i',data,40)[0]
                    if row['alternate']=='9':
                        assert count>0
                        ordinary.append(data)
                    else:
                        assert row['alternate']=='11' and count<0 and n>=2 and float(row['rms'])<=.95
                assert b''.join(ordinary)==(guided/"pivots.bin").read_bytes()
                assert (auto/"two_sided/rim_moves.csv").read_bytes()==(elastic/"rim_moves.csv").read_bytes()
                with (auto/"rigid/inspection.csv").open("a") as file:file.write("\n")
                try:prepare(base,auto,exe,threads,10)
                except ValueError:pass
                else:raise AssertionError("Changed terminal trial accepted on resume")
            finished=base/"finished"
            finished.mkdir()
            run("install-rims",base,trial,elastic,guided,finished,threads)
            motions=list(csv.DictReader((finished/"rim_delta.csv").read_text().splitlines()))
            assert len(motions)==len({r["vertex"] for r in motions})
            assert (finished/"landings.bin").stat().st_size==48
            shutil.copyfile(d/"tray.bin",finished/"tray.bin")
            run("ledger",base,finished,threads)
            final=finished/"assembly"
            final.mkdir()
            run("landings",base,trial,final)
            run("atlas",base,finished,final,threads)
            audit=json.loads((final/"result/rim_validation.json").read_text())
            assert audit["shifted_vertices"]==len(motions) and audit["flat_overlaps"]==0
            assert audit["max_distortion"]<=.10000001 and bool(audit["touched_faces"])==bool(motions)
            empty=base/"empty_rims"
            empty.mkdir()
            for name in ("rim_candidates.bin","pivots.bin"):(empty/name).write_bytes(b"")
            (empty/"rim_moves.csv").write_text("index,vertex,island,dx,dy\n")
            run("install-rims",base,trial,empty,empty,empty,threads)
            assert json.loads((empty/"no_landings.json").read_text())["attachments"]==0
            assert not (empty/"landings.bin").exists() and surface.read_bytes()==before
        if trim:
            plain=base/"untrimmed"
            plain.mkdir()
            run("island-pivots",base,trial,plain,threads)
            run("try-islands",base,trial,plain,threads)
            assert (plain/"no_landings.json").is_file()
            run("trim-pivots",base,trial,new,threads)
            run("try-islands",base,trial,new,threads)
            assert (new/"landings.bin").stat().st_size==48
            assert (new/"split_corners.u32").stat().st_size>0
            with (new/"clips.csv").open() as f:
                row,=list(csv.DictReader(f))
            assert int(row["donor"])==0 and 100000<int(row["new_donor_pixels"])<int(row["donor_pixels"])
        else:
            run("extend",base,trial,new,threads)
        assert (new/"profiles.bin").read_bytes()==(d/"profiles.bin").read_bytes()
        shutil.copyfile(d/"tray.bin",new/"tray.bin")
        run("ledger",base,new,threads)
        landed=new/"test"
        landed.mkdir()
        run("landings",base,trial,landed)
        run("atlas",base,new,landed,threads)
        audit=landed/"validation"
        audit.mkdir()
        run("audit",landed,audit,threads)
        assert json.loads((audit/"audit.json").read_text())["remaining_conflicts"]==0
        assert json.loads((landed/"plan.json").read_text())["joined"]==2
        assert json.loads((landed/"result/coverage.json").read_text())["credited_pixels"]>285000
        assert surface.read_bytes()==before
        from global_closeup_extend import verify_history
        for step in (trial,landed):
            shutil.copyfile(step/"result/coverage.json",step/"score.json")
        check=verify_history(trial,landed)
        assert check["new_joints"]>=2 and check["kept_joints"]>0
        from global_closeup_graph import installed_contacts
        ends=np.fromfile(new/"halfedges.bin","<i4").reshape(-1,3)
        edges=np.fromfile(new/"matches.bin",dtype=[("pair","<i4",2),("skip","<f4",4)])
        marks=np.fromfile(new/"profiles.bin",dtype=[("counts","u1",8),("skip","<f4",2)])["counts"]
        clear=(marks[:,0]>0)&(marks[:,0]==marks[:,1])
        pairs=ends[edges["pair"],2]
        assert len(installed_contacts(landed,pairs[:,::-1],clear))==2
        try:
            installed_contacts(landed,pairs,np.zeros_like(clear))
        except ValueError as error:
            assert "Invalid installed contact" in str(error)
        else:
            raise AssertionError("Bound admitted a joint without a clear profile")
        # An otherwise matching file with an altered inherited triangle
        # must fail even when the indexed match ID and endpoint pair agree.
        mesh=landed/"result/global_surface.vmesh"
        with mesh.open("r+b") as f:
            vertex=int(np.fromfile(landed/"joints.bin","<i4",1,offset=12)[0])
            f.seek(64+vertex*12)
            old=f.read(1)
            f.seek(-1,1)
            f.write(bytes([old[0]^1]))
        try:
            verify_history(trial,landed)
        except ValueError as error:
            assert "seam changed" in str(error)
        else:
            raise AssertionError("One-bit change to an inherited joint passed")
        with mesh.open("r+b") as f:
            f.seek(64+vertex*12)
            f.write(old)
        if trim:
            from global_closeup_seam_cuts import verify_trims
            with (new/"clips.csv").open() as f:
                clips=list(csv.DictReader(f))
            cuts=verify_trims(base,trial,landed,clips)
            assert cuts["moved_parts"]==1 and cuts["joints"]>=2 and cuts["retained_faces"]>0
            assert all(x["source"]==0 for x in cuts["details"])
            # Store the far section reflected, as in a two-sided atlas.
            # Replay must restore its physical orientation before deciding
            # which original faces obstruct the join.
            mirror=base/"mirror"
            (mirror/"result").mkdir(parents=True)
            inverted=mirror/"rims"
            (inverted/"trial").mkdir(parents=True)
            for name in ("diagnostic.bin","proposals.bin","face_component.i32","components.bin","split_corners.u32"):
                shutil.copyfile(d/name,inverted/name)
            shutil.copyfile(trial/"joints.bin",inverted/"trial/joints.bin")
            sign=np.ones(pieces,"i1")
            sign[1]=-1
            sign.tofile(inverted/"orientation.i8")
            shutil.copyfile(result/"sections.csv",mirror/"result/sections.csv")
            reflected=np.asarray(uv,"<f8").copy()
            right=np.asarray(chart)==1
            reflected[right,0]=768+reflected[right,0].max()-reflected[right,0]
            with (mirror/"result/global_surface.vmesh").open("wb") as f:
                payload=(result/"global_surface.vmesh").read_bytes()
                f.write(payload[:64+12*n])
                reflected.tofile(f)
                f.write(payload[64+28*n:])
            assert cuts==verify_trims(mirror,inverted/"trial",landed,clips)
            return ["trim/extension/landings.bin","trim/extension/test/result/global_surface.vmesh"]
        return ["occupied/rims/trial/openings.csv","occupied/extension/test/result/global_surface.vmesh"]
    assert not (d/"proposals.bin").stat().st_size,"Overlapping UV accepted"
    run("diagnose-poses" if pivot else "diagnose",base,d,threads)
    if pivot:
        # The last four voxels of the bent lip cross the far corner.
        # A slight rotation around the measured contact clears that lip
        # while allowing both islands to move intact.
        prior=d/"assembly"
        prior.mkdir()
        run("stitch",base,d,prior,threads)
        run("atlas",base,d,prior,threads)
        assert json.loads((prior/"result/coverage.json").read_text())["credited_pixels"]==0
        (prior/"validation").mkdir()
        run("audit",prior,prior/"validation",threads)
        for name in ("split_corners.u32","split_diagonals.i32","excluded.i32"):
            (d/name).write_bytes(b"")
        output=base/"alternate"
        output.mkdir()
        run("pivots",base,prior,output,threads)
        with (output/"pivots.csv").open() as f:
            entry,=list(csv.DictReader(f))
        assert entry["whole"]=="1" and int(entry["links"])>=2,entry
        if point:
            baseline=base/"pinned"
            baseline.mkdir()
            shutil.copyfile(output/"pivots.bin",baseline/"pivots.bin")
            run("pivot-join",base,prior,baseline,threads)
            with (baseline/"clips.csv").open() as f:
                pinned,=list(csv.DictReader(f))
            assert int(pinned["donor_pixels"])>int(pinned["new_donor_pixels"])
            run("release-corners",base,prior,output,threads)
            run("route-review",base,prior,output,base/"replay.csv",threads)
            assert (base/"replay.csv").read_bytes()==(output/"routes.csv").read_bytes()
            assert json.loads((output/"partition.json").read_text())["split_vertices"]==1
            with (output/"clips.csv").open() as f:
                released,=list(csv.DictReader(f))
            assert released["donor_pixels"]==released["new_donor_pixels"]
        else:
            run("pivot-join",base,prior,output,threads)
            assert not (output/"split_corners.u32").stat().st_size
        shutil.copyfile(d/"tray.bin",output/"tray.bin")
        run("ledger",base,output,threads)
        trial=output/"trial"
        trial.mkdir()
        run("landings",base,prior,trial)
        run("atlas",base,output,trial,threads)
        (trial/"validation").mkdir()
        run("audit",trial,trial/"validation",threads)
        status=json.loads((trial/"validation/audit.json").read_text())
        assert status["remaining_conflicts"]==status["incident"]==status["out_of_band_faces"]==0
        assert json.loads((trial/"result/coverage.json").read_text())["credited_pixels"]==320000
        if point:
            from global_closeup_preservation import compare
            joints=json.loads((trial/"plan.json").read_text())["joints"]
            proof=compare(result,trial/"result",output,2*joints)
            assert proof["source_faces"]==len(tri) and proof["boundary_vertices"]==1
            return ["point/alternate/"+name for name in ("clips.csv","split_corners.u32","trial/result/global_surface.vmesh")]
        # The best whole pose may have just one valid joint even though a
        # different motion can use multiple free contacts. Reproduce that
        # case with real contact geometry, then test a scan with only one
        # clear measurement. A prior pose is never independent evidence.
        single=base/"single"
        shutil.copytree(d,single)
        short=bytearray((output/"pivots.bin").read_bytes()[:120])
        struct.pack_into("<Q",short,72,1)
        (single/"proposals.bin").write_bytes(short)
        (single/"diagnostic.bin").write_bytes(b"")
        for mode,dest in (("fit-joints","old"),("refit-whole","retry"),("pair-edges","paired"),
                          ("portion-pair-edges","partial"),("receiver-portion-pair-edges","rim"),("refit-whole","weak"),
                          ("pair-small","weak_paired"),("portion-pair-small","weak_partial")):
            retry=base/dest
            retry.mkdir()
            if dest=="weak":
                measured=np.fromfile(single/"profiles.bin","u1").reshape(-1,16)
                keep=struct.unpack_from("<i",short,80)[0]
                measured[np.arange(len(measured))!=keep,1]=0
                measured.tofile(single/"profiles.bin")
            run(mode,base,single/"assembly",retry,threads)
            if dest in ("paired","partial","rim"):
                prefix=base/("retry" if dest=="paired" else "paired")
                for name in ("pivots.bin","pivots.csv"):
                    assert (retry/name).read_bytes().startswith((prefix/name).read_bytes())
                run("try-islands",base,single/"assembly",retry,threads)
                assert (retry/"landings.bin").stat().st_size==48
                continue
            if dest!="retry":
                assert not (retry/"pivots.bin").stat().st_size
                continue
            with (retry/"pivots.csv").open() as stream:
                added=list(csv.DictReader(stream))
            assert added and all(r["alternate"]=="5" and r["prior"]=="1" and int(r["links"])>=2 for r in added)
            run("try-islands",base,single/"assembly",retry,threads)
            assert (retry/"landings.bin").stat().st_size==48
        # An equally shaped edge with a CT trough must remain unjoined.
        neg=base/"negative"
        neg.mkdir()
        for name in ("components.bin","halfedges.bin","matches.bin","face_component.i32",
                     "proposals.bin","diagnostic.bin"):
            shutil.copyfile(d/name,neg/name)
        shutil.copytree(prior,neg/"assembly")
        run("evidence",base,neg,control/"prob",control/"trough",threads)
        run("pivots",base,neg/"assembly",neg,threads)
        assert not (neg/"pivots.bin").stat().st_size
        return (["pivot/alternate/"+name for name in ("pivots.bin","clips.csv","trial/result/global_surface.vmesh")]
                +["pivot/"+folder+"/"+name for folder in ("retry","paired","partial","rim") for name in ("pivots.bin","pivots.csv","landings.bin")])
    run("separate",base,d,threads)
    with (d/"separation.csv").open() as f:
        found=[r for r in csv.DictReader(f) if float(r["benefit"])>0]
    assert found and all(0<float(r["cut"])<2000 and int(r["links"])>20 for r in found),found
    intact=d/"partition"
    intact.mkdir()
    run("partition",base,d,intact,3,threads)
    receipt=json.loads((intact/"partition.json").read_text())
    assert receipt["cuts"]==1 and receipt["split_vertices"]>0 and receipt["faces_removed"]==0,receipt
    assert receipt["pixels_removed"]==0 and (intact/"excluded.i32").stat().st_size==0
    assert (intact/"profiles.bin").read_bytes()==(d/"profiles.bin").read_bytes()
    shutil.copyfile(d/"tray.bin",intact/"tray.bin")
    run("ledger",base,intact,threads)
    run("bridge",base,intact,threads)
    intact_trial=intact/"test"
    intact_trial.mkdir()
    run("stitch",base,intact,intact_trial,threads)
    run("atlas",base,intact,intact_trial,threads)
    meta=json.loads((intact_trial/"result/summary.json").read_text())
    assert meta["original_faces"]==len(tri) and meta["cut_faces"]==0 and meta["remaining_conflicts"]==0
    assert meta["vertices"]==len(xyz)+receipt["split_vertices"]
    path=intact_trial/"result/global_surface.vmesh"
    points=np.fromfile(path,dtype="<f4",offset=64,count=3*meta["vertices"]).reshape(-1,3)
    faces=np.fromfile(path,dtype="<i4",offset=64+28*len(points),count=3*len(tri)).reshape(-1,3)
    np.testing.assert_array_equal(points[faces],np.asarray(xyz,'<f4')[tri])
    audit=intact_trial/"audit"
    audit.mkdir()
    run("audit",intact_trial,audit,threads)
    checked=json.loads((audit/"audit.json").read_text())
    assert checked["remaining_conflicts"]==checked["incident"]==0
    sliced=d/"clipped"
    sliced.mkdir()
    run("clip",base,d,sliced,3,threads)
    cut=json.loads((sliced/"partition.json").read_text())
    assert cut["cuts"]==1 and cut["faces_removed"]>0 and 0<cut["pixels_removed"]<=2000,cut
    shutil.copyfile(d/"tray.bin",sliced/"tray.bin")
    run("ledger",base,sliced,threads)
    run("bridge",base,sliced,threads)
    attempt=sliced/"test"
    attempt.mkdir()
    run("stitch",base,sliced,attempt,threads)
    run("atlas",base,sliced,attempt,threads)
    coverage=json.loads((attempt/"result/coverage.json").read_text())
    assert 285000<coverage["credited_pixels"]<=320000 and coverage["original_pixels"]==cut["retained"],coverage
    meta=json.loads((attempt/"result/summary.json").read_text())
    assert meta["original_faces"]+cut["faces_removed"]==len(tri) and meta["remaining_conflicts"]==0
    output=attempt/"result/global_surface.vmesh"
    points=np.fromfile(output,dtype="<f4",offset=64,count=3*meta["vertices"]).reshape(-1,3)
    assert len(np.unique(points,axis=0))==len(points),"duplicated vertex"
    readback=attempt/"validation"
    readback.mkdir()
    run("audit",attempt,readback,threads)
    check=json.loads((readback/"audit.json").read_text())
    assert check["faces"]==meta["faces"] and check["remaining_conflicts"]==check["incident"]==0,check
    # Probe every original triangle, including the faces dropped by the cut.
    # Recovered material must not be inferred from the new bridge triangles.
    np.asarray([[0,10000,1]],dtype="<i4").tofile(base/"strips.i32")
    for suffix in (".vmesh","_chart.i32"):
        shutil.copyfile(result/("global_surface"+suffix),base/("stage6_repaired"+suffix))
    census=attempt/"census"
    census.mkdir()
    run("census",base,base,attempt,census,meta["original_faces"],threads)
    samples=json.loads((census/"census.json").read_text())
    probe=samples["all"]
    assert samples["charts"]==2 and probe["faces"]==len(tri)
    assert .98*probe["input_area"]<probe["covered_area"]<probe["input_area"] and probe["qualified_area"]>250000
    assert probe==samples["original_tray"] and probe["matching_label_area"]==probe["covered_area"]
    # The annotator needs consecutive faces and vertices per chart, including
    # all cross-chart joints. Invert its permutation back to the exact atlas.
    dest=attempt/"catalog"
    run("catalog",attempt,dest,threads)
    catalog=json.loads((dest/"ribbon_layout.json").read_text())
    assert catalog["minimum_chart_fraction"]>=.90 and catalog["mesh_readback"]
    nv,nf=catalog["vertices"],catalog["faces"]
    assert (nv,nf)==(meta["vertices"],meta["faces"])
    vertices=np.fromfile(dest/"global_vertex.i32","<i4")
    faces=np.fromfile(dest/"global_face.i32","<i4")
    assert np.array_equal(np.sort(vertices),np.arange(nv))
    assert np.array_equal(np.sort(faces),np.arange(nf))
    new=dest/"stage6_repaired.vmesh"
    for off,dtype,cols in [(64,"<u4",3),(64+12*nv,"<u8",2)]:
        def field(file):
            return np.fromfile(file,dtype,offset=off,count=nv*cols).reshape(-1,cols)
        assert np.array_equal(field(output)[vertices],field(new))
    def triangles(file):
        return np.fromfile(file,"<i4",offset=64+28*nv).reshape(-1,3)
    assert np.array_equal(triangles(output)[faces],vertices[triangles(new)])
    labels=np.fromfile(dest/"stage6_repaired_chart.i32","<i4")
    chunks=labels[triangles(new)]
    assert np.all(chunks==chunks[:,0,None]) and np.all(np.diff(chunks[:,0])>=0)
    assert np.all(np.diff(labels)>=0) and len(np.unique(labels))==catalog["charts"]
    for suffix,kind,dtype in [("chart.i32","original_chart.i32","<i4"),("support.u8","support.u8","u1")]:
        original=np.fromfile(attempt/("result/global_surface_"+suffix),dtype)
        assert np.array_equal(original[vertices],np.fromfile(dest/("global_"+kind),dtype))
    return ["corner/rims/"+s for s in ("separation.csv","collision.csv","clipped/excluded.i32",
             "partition/split_corners.u32","partition/split_diagonals.i32","partition/test/result/global_surface.vmesh",
             "clipped/test/catalog/stage6_repaired.vmesh","clipped/test/catalog/ribbon_layout.json",
             "clipped/test/result/global_surface.vmesh","clipped/test/result/coverage.json","clipped/test/census/census.json")]


def metric_fixture(folder,run,threads,context):
    """A single misplaced observation in a sheet. Keep its passing neighbours and original label."""
    work=folder/"band"
    work.mkdir()
    trial=folder/"defect"
    shutil.copytree(context/"active",trial/"active")
    for name in ("regions.i32","strips.i32","targets.csv"):
        shutil.copyfile(context/name,work/name)
    (work/"prior.csv").write_text("section,verdict\n")
    snapshot=trial/"active/sections.bin"
    patch=struct.Struct("<iIIIQdddIIIIII")
    node=struct.Struct("<6fiiHH")
    with snapshot.open("r+b") as stream:
        stream.seek(32)
        info=patch.unpack(stream.read(patch.size))
        step=info[-1]
        for _ in range(info[8]+info[9]):
            start=stream.tell()
            point=list(node.unpack(stream.read(node.size)))
            if point[6]>=0 and 10<point[2]<30 and 10<point[1]<30:
                point[2]+=.2*step
                stream.seek(start)
                stream.write(node.pack(*point))
                break
        else:
            raise AssertionError("No interior vertex")
    run("balance",folder,trial,work,folder,threads)
    with (work/"balance.csv").open() as f:
        stats=next(csv.DictReader(f))
    assert stats["verdict"]=="repaired" and int(stats["passing_after"])>int(stats["passing_before"]),stats
    assert .0<float(stats["max_displacement"])<=.431 and float(stats["original_mass_in_band"])>=.90
    assert (work/"active/parts.i32").read_bytes()==(trial/"active/parts.i32").read_bytes()
    with (work/"active/sections.bin").open("rb") as stream:
        stream.seek(start)
        fixed=node.unpack(stream.read(node.size))
    assert list(fixed[6:])==point[6:] and fixed[2]<point[2] and fixed[0]==point[0]
    return ["band/balance.csv","band/active/sections.bin"]


def trace_fixture(folder,run,threads):
    """Scan-validated growth preserves a half cell and never collects new original pixels."""
    scans=folder/"physical"
    initial=folder/"halo"
    names=[]
    for root,depth in ((initial,0),(folder/"limit",6)):
        active=root/"active"
        active.mkdir(parents=True)
        for p in (active/"parts.i32",root/"regions.i32"):
            np.array([0],"<i4").tofile(p)
        (active/"placements.csv").write_text("region,section,members,origin_u,origin_v,cos,sin,tx,ty,source_region,depth\n"
                                            f"0,0,1,0,0,1,0,0,0,0,{depth}\n")
        patch=struct.pack("<iIIIQdddIIIIII",0,1,31,0,24,0,0,248,24,25,7,7,1,4)
        with (active/"sections.bin").open("wb") as stream:
            stream.write(struct.pack("<8sIIQQ",b"GCSECT2",1,1,1,31)+patch)
            for v in range(7):
                for u in range(7):
                    measured=0<u<6 and 0<v<6 and (u,v)!=(1,1)
                    stream.write(struct.pack("<6fiiHH",50,32+4*v,400+4*u,-1,0,0,0 if measured else -1,0,u,v))
            stream.write(struct.pack("<I",1)+patch+struct.pack("<ii4d",0,depth,1,0,0,0))
    for case,source,volume in (("extension",initial,"raw"),("void",initial,"trough"),("last",folder/"limit","raw")):
        work=folder/case
        work.mkdir()
        shutil.copyfile(source/"regions.i32",work/"regions.i32")
        run("trace",source,work,scans/"prob",scans/volume,1,threads)
        stats=json.loads((work/"trace.json").read_text())
        if case=="extension":
            assert 0<stats["anchored"]<=25 and stats["expanded"]==1,stats
        else:
            assert stats["anchored"]==0 and stats["expanded"]==0,stats
        names+=[case+"/active/sections.bin",case+"/trace.json"]

    previous=None
    for root in (initial,folder/"extension"):
        run("publish",root,threads)
        metadata=json.loads((root/"result/summary.json").read_text())
        assert metadata["faces"]-31>0 if root!=initial else metadata["faces"]==31
        n=metadata["vertices"]
        mesh=root/"result/global_surface.vmesh"
        points=np.fromfile(mesh,"<f4",count=3*n,offset=64).reshape(-1,3)
        tris=np.fromfile(mesh,"<i4",offset=64+28*n).reshape(-1,3)
        current={tuple(map(tuple,points[f])) for f in tris}
        if previous is not None:
            assert previous.issubset(current),"Growth changed an inherited diagonal"
        previous=current
        run("measure",root,16,250000,threads)
        boundary=root/"boundary"
        boundary.mkdir()
        run("seams",root,boundary,12,threads)
        (boundary/"tray.bin").write_bytes(struct.pack("<6i",0,0,24,0,24,576)+b"\xff"*72)
        run("ledger",root,boundary,threads)
        run("gaps",root,boundary,boundary/"gaps.csv",threads)
        with (boundary/"gaps.csv").open() as f:
            gaps,=csv.DictReader(f)
        assert int(gaps["covered"])==576 and int(gaps["mapped"])==250
        assert sum(int(gaps[f"d{i}"]) for i in range(1,33))+int(gaps["far"])==326
        assert int(gaps["disconnected"])==0 and int(gaps["d1"])>0
        if root==initial:
            # Four holes in the left margin. One vacant triangle, a second
            # copy of that triangle, one already installed and one stretched.
            trial=boundary/"atlas"
            (trial/"result").mkdir(parents=True)
            shutil.copyfile(mesh,trial/"result/global_surface.vmesh")
            np.zeros(n,"<i4").tofile(trial/"result/global_surface_frame.i32")
            (trial/"validation").mkdir()
            run("audit",trial,trial/"validation",threads)
            clear=np.array([[20,40,400],[20,40,404],[20,44,400]],dtype="<f4")
            xyz=np.vstack([clear,clear,clear+[30,0,12],clear*.5])
            flat=np.vstack([[[0,y],[4,y],[0,y+4]] for y in (0,4,8,12)])
            with (root/"stage6_repaired.vmesh").open("wb") as f:
                f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,12,4,64,64+12*12,64+28*12))
                xyz.astype("<f4").tofile(f)
                flat.astype("<f8").tofile(f)
                np.arange(12,dtype="<i4").tofile(f)
            output=trial/"survey"
            output.mkdir()
            run("unmapped",root,root,trial,output,threads)
            assert (output/"distances.csv").read_bytes()==(boundary/"gaps.csv").read_bytes()
            with (output/"missing.csv").open() as f:
                row,=list(csv.DictReader(f))
            assert [int(row[k]) for k in ("missing","no_face","candidate","repeated","occupied","stretch")]==[326,286,10,10,10,10],row
            assert np.fromfile(output/"candidates.i32","<i4").tolist()==[0]
            names+=["halo/boundary/atlas/survey/"+s for s in ("candidates.i32","missing.csv")]
    assert (initial/"boundary/availability.csv").read_bytes()==(folder/"extension/boundary/availability.csv").read_bytes()
    return names+["extension/result/global_surface.vmesh","extension/boundary/availability.csv"]


def chain_fixture(folder,run,threads,opposite=False,mixed=False,relay=False,recut=False,detach=False,follow=False,angles=False,main_chain=False,near=False,islands=False,private_main=False):
    """Test independent and prequalified receivers with donors up to three links away."""
    from global_closeup_chains import nominate
    from global_closeup_stitch import audit_cuts
    base=folder/("private_main" if private_main else "islands" if islands else "near" if near else "main_chain" if main_chain else "angles" if angles else "follow" if follow else "detached" if detach else "recut" if recut else "relay" if relay else "mixed_chain" if mixed else "reversed_chain" if opposite else "chain")
    spacing=1024 if recut else 512
    pieces,height=(4,288) if relay else (3,400)
    if main_chain:pieces=3
    if near:height=256
    result=base/"result"
    active=base/"active"
    result.mkdir(parents=True)
    active.mkdir()
    xyz,uv,tri,chart=[],[],[],[]
    with (result/"sections.csv").open("w") as sections,(active/"placements.csv").open("w") as poses:
        sections.write("region,partner,v_begin,v_end,f_begin,f_end,offset_u,grid_step\n")
        poses.write("region,section,members,origin_u,origin_v,cos,sin,tx,ty,source_region,depth\n")
        for i in range(pieces):
            v,f=len(xyz),len(tri)
            lookup={}
            # The far end of the first piece makes it a qualifying group
            # on its own. Neither small donor can qualify with its sibling.
            h=1056 if main_chain and i==0 else height
            if near and i==pieces-1:h-=8
            for y in range(0,h+1+(16 if recut and i in (0,3) else 0),4):
                lip=64 if i==1 and y>=320 else 0
                # A reflected row can start at a cut vertex, with two
                # identical UVs. Keep a second grid copy there so a row
                # lookup cannot infer its direction from the first pair.
                mirrored=opposite and i==0
                if mirrored:
                    xyz.append([50,y,392])
                    uv.append([312,y])
                    chart.append(i)
                columns=range(0 if mixed else -lip,249+lip,4)
                if detach and i==1 and y in (188,192):
                    # A stationary patch occupies the right flank's UV
                    # footprint while resting on a separate physical layer.
                    columns=[*columns,360,364,368]
                if relay:
                    columns=range(0,281 if i<3 and y>=224 else 249,4)
                if private_main and i==0 and y<=212:
                    # A second component occupies the arriving lip in UV
                    # but lies well beyond the scanner contact radius.
                    columns=[*columns,*range(256,281,4)]
                if recut and i==0 and y>height:
                    # A high shelf passes above the last piece in 3-D.
                    # Its flat footprint interferes only when all four
                    # pieces are in one frame. No three can qualify.
                    columns=range(224,857,4)
                for x in reversed(columns) if mirrored else columns:
                    lookup[x,y]=len(xyz)
                    rise=min(14,max(0,y-208)/8) if i==1 else 0
                    if detach and i==1 and x>=360:rise=32
                    if relay:
                        rise=min(14,max(0,x-136)/8)*min(1,max(0,y-112)/112)
                    if private_main and i==0 and y<=212 and x>=256:
                        rise=48
                    xyz.append([50+rise,y,x+144+i*256])
                    uv.append([x+i*spacing+64,y])
                    chart.append(pieces if main_chain and y>height else i)
                for x in columns:
                    if (x-4,y) in lookup and (x-4,y-4) in lookup and (x,y-4) in lookup:
                        a,b=lookup[x-4,y-4],lookup[x,y-4]
                        k=lookup[x,y]
                        tri.extend([(a,b,k),(a,k,lookup[x-4,y])])
            if detach and i==1:
                # A disconnected square shares just the last corner of
                # the centre piece. It must stay behind on the old page.
                k=lookup[312,height]
                assert k==len(xyz)-1
                for x,y in [(316,height),(312,height+4),(316,height+4)]:
                    xyz.append([64,y,x+144+i*256])
                    uv.append([x+i*spacing+64,y])
                    chart.append(i)
                tri.extend([(k,k+1,k+3),(k,k+3,k+2)])
            if islands:
                # Pack disconnected strips in a single old section. In
                # the scan they are eight voxels apart. In the saved UVs
                # the strips are too far apart for an internal seam.
                if i==pieces-1:
                    sections.write(f"0,-1,0,{len(xyz)},0,{len(tri)},0,4\n")
                poses.write(f"{i},0,1,{i*spacing},0,1,0,{64+i*spacing},0,{i},0\n")
            else:
                sections.write(f"{i},-1,{v},{len(xyz)},{f},{len(tri)},{spacing*i},4\n")
                poses.write(f"{i},{i},1,{i*spacing},0,1,0,64,0,{i},0\n")
    n=len(xyz)
    if opposite:
        for k,i in enumerate(chart):
            if i==0:
                uv[k][0]=376-uv[k][0]
        tri=[(a,c,b) if chart[a]==0 else (a,b,c) for a,b,c in tri]
    with (result/"global_surface.vmesh").open("wb") as f:
        f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,n,len(tri),64,64+12*n,64+28*n))
        np.asarray(xyz,"<f4").tofile(f)
        np.asarray(uv,"<f8").tofile(f)
        np.asarray(tri,"<i4").tofile(f)
    np.asarray(chart,"<i4").tofile(result/"global_surface_chart.i32")
    normals=np.tile(np.array([-1,0,0],"<f4"),(n,1))
    if opposite:
        normals[np.asarray(chart)==0]*=-1
    normals.tofile(result/"global_surface_nrm.f32")
    np.zeros(n,"u1").tofile(result/"global_surface_support.u8")
    for path in ("regions.i32","active/parts.i32"):
        ids=np.arange(pieces+int(main_chain),dtype="<i4")
        if main_chain and path=="active/parts.i32":ids[-1]=0
        ids.tofile(base/path)
    run("measure",base,16,250000,threads)
    d=base/"rims"
    d.mkdir()
    (d/"source.json").write_text(json.dumps({"parent":str(base),"orient":opposite}))
    run("seams",base,d,24,threads,4,int(opposite))
    control=folder/"physical"
    for kind in ("prob","raw"):
        for y in range(4):
            cell=control/kind/"0"/"0"/str(y)
            shutil.copyfile(cell/"3",cell/"5")
            if relay:
                shutil.copyfile(cell/"3",cell/"7")
    with (d/"tray.bin").open("wb") as stream:
        for i in range(pieces):
            rows=height-8 if near and i==pieces-1 else height
            stream.write(struct.pack("<6i",i,spacing*i,spacing*i+248,0,rows,248*rows))
            stream.write(b"\xff"*(31*rows))
    run("ledger",base,d,threads)
    run("evidence",base,d,control/"prob",control/"raw",threads)
    if opposite:
        from global_closeup import sha
        from global_closeup_orientation import orient
        (d/"evidence.json").write_text(json.dumps({"inputs":sha(d/"source.json")}))
        orient(d)
        assert np.fromfile(d/"orientation.i8","i1").tolist()==[-1,1,1]
    run("bridge",base,d,threads)
    run("diagnose",base,d,threads)
    run("survey",base,d,threads)
    if mixed:
        # A 99k whole neighbour completes a tree with a third island
        # which must be split. No pair can qualify on its own.
        for label in ("together","replay"):
            work=base/label
            work.mkdir()
            for name in ("paths.i32","reserve.i32"):
                (work/name).write_bytes(b"")
            np.zeros(1,"<i4").tofile(work/"pack.i32")
            if label=="replay":
                shutil.copyfile(base/"together/assembly/approved.i32",work/"approved.i32")
            run("partition",base,d,work,2,threads)
            receipt=json.loads((work/"partition.json").read_text())
            assert receipt["cuts"]==1 and receipt["faces_removed"]==receipt["pixels_removed"]==0,receipt
            with (work/"repartition.csv").open() as f:
                assert any(r["verdict"]=="whole" for r in csv.DictReader(f))
            if label=="replay":
                for name in ("split_corners.u32","split_diagonals.i32","clips.csv"):
                    assert (work/name).read_bytes()==(base/"together"/name).read_bytes()
                # The reserved pose can differ slightly from the new
                # consensus. Verify both, then reject a gross displacement.
                with (work/"clips.csv").open() as f:
                    hint,=list(csv.DictReader(f))
                initial=float(hint["hint_tx"])
                for label2,delta in (("near",.04),("invalid",900.)):
                    box=base/label2
                    shutil.copytree(work,box)
                    hint["hint_tx"]=initial+(delta if initial>=0 else -delta)
                    with (box/"clips.csv").open("w",newline="") as f:
                        log=csv.DictWriter(f,fieldnames=list(hint))
                        log.writeheader()
                        log.writerow(hint)
                    run("bridge",base,box,threads)
                    with (box/"proposals.csv").open() as f:
                        good=[r for r in csv.DictReader(f) if r["verdict"]=="possible"]
                    assert len(good)==(3 if label2=="near" else 2),(hint,good)
                continue
            shutil.copyfile(d/"tray.bin",work/"tray.bin")
            run("ledger",base,work,threads)
            run("bridge",base,work,threads)
            trial=work/"assembly"
            trial.mkdir()
            run("stitch",base,work,trial,threads)
            with (trial/"join_orders.csv").open() as f:
                orders=list(csv.DictReader(f))
            assert {o['order'] for o in orders}=={
                'direct','reserved','fronts','trees','retry','three','four','capacity','frontier'}
            assert max(int(r["connected_credit"]) for r in orders)==json.loads(
                (trial/"plan.json").read_text())["connected_credit"]
            run("atlas",base,work,trial,threads)
            assert audit_cuts(trial)["promoted"]==1
            coverage=json.loads((trial/"result/coverage.json").read_text())
            assert 250000<=coverage["credited_pixels"]<=297600
            from global_closeup_mode import retains_source
            sample=dict(mesh=json.loads((trial/"result/summary.json").read_text()),export=coverage,cuts=receipt)
            assert retains_source(sample,len(tri),receipt["before"])
            assert not retains_source(sample,len(tri)+1,receipt["before"])
            assert not retains_source(sample,len(tri),receipt["before"]+1)
            from global_closeup_preservation import compare
            extra=2*json.loads((trial/"plan.json").read_text())["joints"]
            proof=compare(result,trial/"result",work,extra)
            assert proof["source_faces"]==len(tri) and proof["source_vertices"]==n
            assert proof["boundary_vertices"]==receipt["split_vertices"]
        return ["mixed_chain/together/"+s for s in ("clips.csv","assembly/join_orders.csv","assembly/result/global_surface.vmesh",
               "split_corners.u32","assembly/result/coverage.json")]
    if not opposite:
        # With the touching lips still intact no individual pair qualifies.
        # A continuation must reserve both disjoint flanks at once.
        from global_closeup_extend import verify_history
        prev=base/"prior"
        shutil.copytree(d,prev)
        for name in ("split_corners.u32","split_diagonals.i32","excluded.i32"):
            (prev/name).write_bytes(b"")
        initial=prev/"assembly"
        initial.mkdir()
        run("stitch",base,prev,initial,threads)
        run("atlas",base,prev,initial,threads)
        assert json.loads((initial/"result/coverage.json").read_text())["qualifying_components"]==int(main_chain)
        (initial/"validation").mkdir()
        run("audit",initial,initial/"validation",threads)
        if relay and not recut and not main_chain and not near:
            # A deliberately missed contact must be observed in the scan.
            # Reusing any accepted probe in the second search is forbidden.
            assert not (initial/"joints.bin").stat().st_size
            alt=base/"search"
            shutil.copytree(prev,alt)
            (alt/"matches.bin").write_bytes(b"")
            (alt/"profiles.bin").write_bytes(b"")
            for group in ("nearby","again"):
                extra=base/group
                extra.mkdir()
                run("rescan",base,alt/"assembly",extra,control/"prob",control/"raw",threads,12)
                pairs=np.fromfile(extra/"new_matches.bin",dtype=[("ends","<i4",2),("measure","<f4",4)])
                samples=np.fromfile(extra/"new_profiles.bin","u1").reshape(-1,16)
                assert len(samples)==len(pairs)
                if group=="nearby":
                    assert np.count_nonzero((samples[:,0]>0)&(samples[:,0]==samples[:,1]))>=2
                    assert len(np.unique(np.sort(pairs["ends"],axis=1),axis=0))==len(pairs)
                    # Build all four pieces from these profiles alone. The
                    # old placement has no joints or reusable proposals.
                    for name in ("proposals.bin","diagnostic.bin"):
                        (alt/name).write_bytes(b"")
                    fresh=base/"rediscovered"
                    fresh.mkdir()
                    run("pivots",base,alt/"assembly",fresh,threads,extra)
                    run("refit-chain",base,alt/"assembly",fresh,threads,extra)
                    shutil.copyfile(d/"tray.bin",fresh/"tray.bin")
                    run("ledger",base,fresh,threads)
                    landing=fresh/"assembly"
                    landing.mkdir()
                    run("landings",base,alt/"assembly",landing)
                    run("atlas",base,fresh,landing,threads)
                    (landing/"validation").mkdir()
                    run("audit",landing,landing/"validation",threads)
                    assert audit_cuts(landing)["promoted"]==pieces-1
                    for saved in (alt/"assembly",landing):
                        shutil.copyfile(saved/"result/coverage.json",saved/"score.json")
                    history=verify_history(alt/"assembly",landing,extra)
                    assert history["additional_profiles"]==len(pairs)
                    assert history["edge_usage"]["solely_rescan"]==pieces-1
                    assert history["edge_usage"]["edges_used"]==2*history["new_joints"]
                    assert history["additional_joints_from_rescan"]==history["new_joints"]>=6
                    try:
                        verify_history(alt/"assembly",landing)
                    except ValueError as e:
                        assert "Unexpected additional profiles" in str(e)
                    else:
                        raise AssertionError("Undeclared evidence was accepted")
                    shutil.copyfile(extra/"new_matches.bin",alt/"matches.bin")
                    shutil.copyfile(extra/"new_profiles.bin",alt/"profiles.bin")
                else:
                    assert len(pairs)==0
        gathered=base/"gathered"
        gathered.mkdir()
        if islands:
            from global_closeup_metrics import MAP
            old_map=np.fromfile(initial/"map.bin",MAP)
            assert len(np.unique(old_map["frame"]))==1 and len(np.unique(old_map["root"]))==pieces
            # Suppress every starting correspondence. A probe limited to
            # distinct pages must see nothing. Reacquire the entire chain
            # from measured, previously skipped intra-page profiles alone.
            stripped=base/"independent_rims"
            shutil.copytree(prev,stripped)
            for name in ("matches.bin","profiles.bin","diagnostic.bin","proposals.bin"):
                (stripped/name).write_bytes(b"")
            alt=stripped/"assembly"
            for mode in ("rescan-corners","rescan-island-corners"):
                scans=base/mode
                scans.mkdir()
                run(mode,base,alt,scans,control/"prob",control/"raw",threads,12)
                pairs=np.fromfile(scans/"new_matches.bin","<i4").reshape(-1,6)
                probes=np.fromfile(scans/"new_profiles.bin","u1").reshape(-1,16)
                assert len(pairs)==len(probes)
                if mode=="rescan-corners":
                    assert not len(pairs)
                    continue
                free=np.sort(pairs[:,:2],axis=1)
                assert len(np.unique(free,axis=0))==len(free)
                assert np.count_nonzero((probes[:,0]>0)&(probes[:,0]==probes[:,1]))>=2*(pieces-1)
                edges=np.fromfile(stripped/"halfedges.bin","<i4").reshape(-1,3)
                left,right=edges[pairs[:,:2],2].T
                assert np.all(old_map["root"][left]!=old_map["root"][right])
                assert np.all(old_map["frame"][left]==old_map["frame"][right])
                rebuilt=base/"from_island_scan"
                rebuilt.mkdir()
                run("island-pivots",base,alt,rebuilt,threads,scans)
                run("try-islands",base,alt,rebuilt,threads,scans)
                assert (rebuilt/"landings.bin").stat().st_size==48*(pieces-1)
                shutil.copyfile(scans/"new_matches.bin",stripped/"matches.bin")
                shutil.copyfile(scans/"new_profiles.bin",stripped/"profiles.bin")
                again=base/"island_repeat"
                again.mkdir()
                run(mode,base,alt,again,control/"prob",control/"raw",threads,12)
                assert not (again/"new_matches.bin").stat().st_size
                # A depth-exhausted sheet has no search bounds. Its scan
                # should be an explicit empty result with both files present.
                exhausted=base/"exhausted"
                exhausted.mkdir()
                locked=old_map.copy()
                locked["depth"][:]=6
                locked.tofile(alt/"map.bin")
                run(mode,base,alt,exhausted,control/"prob",control/"raw",threads,12)
                for name in ("new_matches.bin","new_profiles.bin"):
                    assert not (exhausted/name).stat().st_size
            unchanged=base/"fixed"
            unchanged.mkdir()
            run("front-pivots",base,initial,unchanged,threads)
            assert (unchanged/"pivots.bin").stat().st_size==0
            run("try-branches",base,initial,unchanged,threads)
            assert (unchanged/"branch_search.csv").is_file()
            assert json.loads((unchanged/"no_landings.json").read_text())["attachments"]==0
            assert not (unchanged/"landings.bin").exists()
            run("island-pivots",base,initial,gathered,threads)
            retry=base/"fitted"
            retry.mkdir()
            run("fit-joints",base,initial,retry,threads)
            assert (retry/"pivots.bin").is_file() and (retry/"pivots.csv").is_file()
            run("branch-islands",base,initial,gathered,threads)
            promoted=base/"groups_first"
            promoted.mkdir()
            shutil.copyfile(gathered/"pivots.bin",promoted/"pivots.bin")
            run("groups-try-branches",base,initial,promoted,threads)
            for name in ("landings.bin","connections.bin","clips.csv","split_corners.u32"):
                assert (promoted/name).read_bytes()==(gathered/name).read_bytes()
            # Neighbouring islands sharing a frame are still unjoined.
            # An intact group inspection should produce no transfers.
            rigid=gathered/"rigid.csv"
            run("group-fits",base,initial,gathered,rigid,threads)
            with rigid.open() as stream:
                records=csv.DictReader(stream)
                assert "source" in records.fieldnames and not list(records)
            assert (gathered/"branch_search.csv").is_file()
            assert not (gathered/"no_landings.json").exists()
            assert np.fromfile(gathered/"detached.i32","<i4").size==1
        elif private_main:
            run("island-pivots",base,initial,gathered,threads)
            comparison=base/"ordinary"
            comparison.mkdir()
            shutil.copyfile(gathered/"pivots.bin",comparison/"pivots.bin")
            run("try-islands",base,initial,comparison,threads)
            run("isolate-try-islands",base,initial,gathered,threads)
            assert np.fromfile(gathered/"isolated.i32","<i4").tolist()==[0]
            from global_closeup_group_fits import page_summary
            delta=page_summary(initial,comparison/"openings.csv",gathered/"openings.csv")
            assert delta["improved"]>=1,delta
        elif main_chain:
            run("angle-pivots",base,initial,gathered,threads)
            single=base/"direct"
            single.mkdir()
            shutil.copyfile(gathered/"pivots.bin",single/"pivots.bin")
            run("follow",base,initial,single,threads)
            run("main-chains",base,initial,gathered,threads)
            # The qualifying receiver here already occupies its own page.
            # Inspecting it in isolation should leave every fit unchanged.
            from global_closeup_group_fits import page_summary
            page=gathered/"page.csv"
            run("page-fits",base,initial,gathered,page,threads)
            measurements=page_summary(initial,gathered/"openings.csv",page)
            assert (measurements["old_donors"]==1 and not measurements["improved"]
                    and measurements["before"]==measurements["isolated"])
            def orders(directory):
                return np.fromfile(directory/"landings.bin","<i4").reshape(-1,12)[:,[8,9,11]].tolist()
            assert orders(single)==[[1,0,1]],orders(single)
            assert orders(gathered)==[[1,0,1],[2,1,2]],orders(gathered)
        elif detach:
            run("pivots",base,initial,gathered,threads)
            run("detach",base,initial,gathered,threads)
            released,=np.fromfile(gathered/"detached.i32","<i4")
        elif relay:
            run("angle-pivots" if angles else "pivots",base,initial,gathered,threads)
            if angles:
                with (gathered/"pivots.csv").open() as f:
                    variants=[r for r in csv.DictReader(f) if int(r["alternate"])]
                assert variants and all(int(r["links"])>=2 for r in variants),variants
                wider=base/"wider"
                wider.mkdir()
                run("spread-pivots",base,initial,wider,threads)
                from global_closeup_compare_extensions import records
                with (wider/"pivots.csv").open() as f:
                    wide=[r for r in csv.DictReader(f) if int(r["links"])]
                preserved=bytearray()
                turns={}
                for rec,(a,b,n,buf) in zip(wide,records(wider/"pivots.bin"),strict=True):
                    assert n==int(rec["links"])>=2
                    c,s=struct.unpack_from("<dd",buf,8)
                    previous=turns.setdefault((a,b),[])
                    if int(rec["alternate"])<2:
                        preserved.extend(buf)
                    else:
                        assert previous and all(abs(c*y-s*x)>=.018 for x,y in previous)
                    if int(rec["alternate"]):previous.append((c,s))
                assert all(len(x)<=6 for x in turns.values())
                assert preserved==(gathered/"pivots.bin").read_bytes()
                from global_closeup_compare_extensions import spaced_poses
                inventory,extra=spaced_poses(wider,d)
                assert inventory["original_turns"]==6 and inventory["wider_pairs"]==3
                assert len(extra)==inventory["wider_turns"]==12
                # Claiming the same measured pose twice must be rejected even
                # if both records retain the proper number of links.
                manifest=wider/"pivots.csv"
                data=manifest.read_bytes()
                try:
                    lines=data.splitlines(keepends=True)
                    j=next(i for i,s in enumerate(lines) if s.rstrip().endswith(b",2"))
                    lines[j]=lines[j].replace(b",possible,2",b",possible,1")
                    manifest.write_bytes(b"".join(lines))
                    try:
                        spaced_poses(wider,d)
                    except ValueError as e:
                        assert "Repeated rotation range" in str(e),str(e)
                    else:
                        raise AssertionError("Repeated rotation range was accepted")
                finally:
                    manifest.write_bytes(data)
                positions=base/"positions"
                positions.mkdir()
                run("front-pivots",base,initial,positions,threads)
                from global_closeup import sha
                from global_closeup_compare_extensions import front_poses
                inv,indices=front_poses(positions,d)
                assert inv["original_sha256"]==sha(wider/"pivots.bin")
                assert len(indices)==inv["added_positions"]>0 and 0<inv["maximum_per_pair"]<=5
                # Duplicating a placement with a different link record
                # must not count as testing a new part of the seam.
                manifest=positions/"pivots.csv"
                binary=positions/"pivots.bin"
                original=binary.read_bytes()
                try:
                    offset=0
                    seen={}
                    with manifest.open() as f:
                        rows=(r for r in csv.DictReader(f) if int(r["links"]))
                        for row,(a,b,_,data) in zip(rows,records(binary),strict=True):
                            if int(row["alternate"])==3 and (a,b) in seen:
                                binary.write_bytes(original[:offset+8]+seen[a,b]+original[offset+40:])
                                break
                            seen[a,b]=data[8:40]
                            offset+=len(data)
                    try:
                        front_poses(positions,d)
                    except ValueError as e:
                        assert "Repeated rim position" in str(e),str(e)
                    else:
                        raise AssertionError("Repeated rim position was accepted")
                finally:
                    binary.write_bytes(original)
                run("count-groups",base,initial,positions,threads)
                assert (positions/"landings.bin").stat().st_size>0
            run("explore" if near else "follow" if follow else "refit-chain" if recut else "relay",base,initial,gathered,threads)
            if near:
                fast=base/"counted"
                fast.mkdir()
                shutil.copyfile(gathered/"pivots.bin",fast/"pivots.bin")
                run("count-groups",base,initial,fast,threads)
                for key in ("clips.csv","landings.bin","connections.bin","ancestor.i32","detached.i32"):
                    assert (fast/key).read_bytes()==(gathered/key).read_bytes(),key
            with (gathered/"routes.csv").open() as f:
                won=[r for r in csv.DictReader(f) if int(r["accepted"])]
            assert len(won)==1 and int(won[0]["attachments"])==pieces-1 and int(won[0]["branch"])==1
            if near:
                assert 250000<=int(won[0]["preserved"])<254000 and int(won[0]["rendered"])>=250000,won
            elif not angles:
                assert int(won[0]["refit"])==int(recut),won
                if follow:assert int(won[0]["follow"])==1,won
        else:
            run("gather",base,initial,gathered,threads)
        shutil.copyfile(d/"tray.bin",gathered/"tray.bin")
        run("ledger",base,gathered,threads)
        together=gathered/"assembly"
        together.mkdir()
        run("landings",base,initial,together)
        run("atlas",base,gathered,together,threads)
        (together/"validation").mkdir()
        run("audit",together,together/"validation",threads)
        clean=json.loads((together/"validation/audit.json").read_text())
        assert clean["incident"]==clean["remaining_conflicts"]==clean["out_of_band_faces"]==0
        assert audit_cuts(together)["promoted"]==pieces-1
        for step in (initial,together):
            shutil.copyfile(step/"result/coverage.json",step/"score.json")
        recovered=json.loads((together/"score.json").read_text())["credited_pixels"]
        if near:
            # The qualifying surface includes material beyond the tray
            # masks. Those pixels count for size but earn no tray credit.
            assert recovered==249856
        else:
            assert recovered>(190000 if main_chain else 250000)
        history=verify_history(initial,together)
        if private_main:
            assert history["detached_groups"]==1
            from global_closeup_metrics import MAP
            old=np.fromfile(initial/"map.bin",MAP)
            new=np.fromfile(together/"map.bin",MAP)
            ancestor=np.fromfile(gathered/"ancestor.i32","<i4")
            assert old["frame"][0]==old["frame"][1] and old["root"][0]!=old["root"][1]
            assert not np.intersect1d(new["frame"][ancestor==0],new["frame"][ancestor==1]).size
            from global_closeup_isolation import recount
            check_table=gathered/"check_private.csv"
            run("check-frames",base,initial,together,check_table,threads)
            # The synthetic driver saves native coverage directly. Exercise
            # the production reader against the campaign score schema.
            scores={stage/"score.json":(stage/"score.json").read_bytes() for stage in (initial,together)}
            try:
                for report,data in scores.items():
                    report.write_text(json.dumps(dict(retention=json.loads(data))))
                metrics=recount(initial,together,check_table)
            finally:
                for report,data in scores.items():
                    report.write_bytes(data)
            assert metrics["receivers"]==metrics["obstructed"]==1 and metrics["gain"]==metrics["earned"]>0
            assert metrics["attachments"]==2
            table=gathered/"isolated.i32"
            saved=table.read_bytes()
            try:
                table.write_bytes(b"")
                try:verify_history(initial,together)
                except ValueError as e:assert "Unregistered private page" in str(e),str(e)
                else:raise AssertionError("Missing private sheet identity accepted")
            finally:table.write_bytes(saved)
        if main_chain:
            assert history["landings"]==dict(attachments=2,through_donors=1,direct_to_main=1,
                                              through_donors_to_main=1,longest_chain=2)
            path=gathered/"landings.bin"
            original=path.read_bytes()
            try:
                # Even if the actual triangles are intact, a forged
                # shorter chain must not buy another round of growth.
                invalid=np.frombuffer(original,"<i4").copy().reshape(-1,12)
                invalid[1,11]=1
                path.write_bytes(invalid.tobytes())
                try:
                    verify_history(initial,together)
                except ValueError as e:
                    assert str(e)=="Changed landing depth",str(e)
                else:
                    raise AssertionError("A reset of the growth depth was accepted")
            finally:
                path.write_bytes(original)
        if detach:
            assert history["detached_groups"]==1
            # Tamper only with this temporary synthetic branch. Distinct
            # match IDs alone must never suffice to prove unique edges.
            def must_reject(path, bad, message):
                original=path.read_bytes()
                try:
                    path.write_bytes(bad)
                    verify_history(initial,together)
                except ValueError as e:
                    assert message in str(e),e
                else:
                    raise AssertionError("Damaged landing was accepted")
                finally:
                    path.write_bytes(original)
            must_reject(gathered/"detached.i32",np.array([released,released],"<i4").tobytes(),
                        "Invalid released roots")
            pair_file=gathered/"matches.bin"
            pairs=np.fromfile(pair_file,"<i4").reshape(-1,6)
            ids=np.fromfile(together/"joints.bin","<i4").reshape(-1,12)[:,2]
            pairs[ids[1],0]=pairs[ids[0],0]
            must_reject(pair_file,pairs.tobytes(),"Invalid or reused seam edge")
            run("check-frames",base,initial,together,gathered/"conflicts.csv",threads)
            with (gathered/"conflicts.csv").open() as f:
                conflict,=list(csv.DictReader(f))
            assert int(conflict["old_root"])==released and int(conflict["colliding_pairs"])==1,conflict
            from global_closeup_metrics import MAP,ISLAND
            current=np.fromfile(together/"map.bin",MAP)
            prior=np.fromfile(initial/"map.bin",MAP)
            parts=np.fromfile(prev/"components.bin",ISLAND)
            parent=np.fromfile(gathered/"ancestor.i32","<i4")
            peer,=np.flatnonzero((parts["section"]==1)&(parts["pixels"]==16))
            assert prior["frame"][released]==prior["frame"][peer]
            assert current["frame"][parent==released].item()!=current["frame"][parent==peer].item()
            assert json.loads((together/"score.json").read_text())["qualifying_components"]==1
            return ["detached/gathered/"+name for name in ("clips.csv","conflicts.csv","detached.i32","split_corners.u32",
                      "assembly/placements.csv","assembly/result/global_surface.vmesh","assembly/result/coverage.json")]
        if near:
            with (together/"result/components.csv").open() as f:
                group,=[r for r in csv.DictReader(f) if int(r["qualified"])]
            assert int(won[0]["preserved"])==int(group["preserved_pixels"])
            assert int(won[0]["rendered"])==int(group["rerasterized_pixels"])
            counted,=history["counted_groups"]
            assert counted["component"]==int(group["component"]) and counted["inside_buffer"]
            path=gathered/"routes.csv"
            original=path.read_bytes()
            try:
                path.write_text("root,accepted\n")
                try:
                    verify_history(initial,together,counted=True)
                except ValueError as e:
                    assert str(e)=="Missing group counts",str(e)
                else:
                    raise AssertionError("An empty qualification record was accepted")
                path.write_bytes(original)
                with path.open() as f:
                    routes=list(csv.DictReader(f))
                selected,=[r for r in routes if int(r["accepted"])]
                selected["rendered"]=str(int(selected["rendered"])+1)
                with path.open("w",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=selected.keys())
                    writer.writeheader()
                    writer.writerows(routes)
                try:
                    verify_history(initial,together)
                except ValueError as e:
                    assert str(e)=="Preflight and exported group counts disagree",str(e)
                else:
                    raise AssertionError("A forged qualification count was accepted")
            finally:
                path.write_bytes(original)
        if islands:
            from global_closeup_main_chains import island_joins
            cuts=list(csv.DictReader((gathered/"clips.csv").read_text().splitlines()))
            joined=island_joins(initial,together,cuts)
            assert joined["same_page"]==joined["same_section"]==pieces-1
            assert joined["distinct_groups"]==1 and any(x["onward"] for x in joined["attachments"])
            releases=gathered/"detached.i32"
            data=releases.read_bytes()
            try:
                releases.write_bytes(b"")
                try:
                    island_joins(initial,together,cuts)
                except ValueError as e:
                    assert "Old page reused" in str(e),str(e)
                else:
                    raise AssertionError("Missing release on a shared page was accepted")
            finally:
                releases.write_bytes(data)
        assert history["kept_joints"]==0
        if relay:
            assert 2<=history["max_depth"]<=3
            assert not (d/"proposals.bin").stat().st_size
            assert json.loads((together/"score.json").read_text())["qualifying_components"]==1
            scans=[] if recut or main_chain or near else ["relay/nearby/new_matches.bin","relay/nearby/new_profiles.bin",
                                    "relay/rediscovered/assembly/result/global_surface.vmesh"]
            if islands:scans+=["islands/rescan-island-corners/new_matches.bin",
                               "islands/rescan-island-corners/new_profiles.bin",
                               "islands/from_island_scan/landings.bin"]
            if angles:scans+=["angles/gathered/pivots.bin","angles/gathered/pivots.csv",
                              "angles/wider/pivots.bin","angles/wider/pivots.csv",
                              "angles/positions/pivots.bin","angles/positions/pivots.csv","angles/positions/landings.bin"]
            return scans+[base.name+"/gathered/"+file for file in ("clips.csv","routes.csv","assembly/placements.csv",
                    "assembly/result/global_surface.vmesh","assembly/result/coverage.json")]
    chosen,counts=nominate(d,2)
    assert len(chosen)==2 and counts=={"cluster":2},(chosen,counts,(d/"wide.csv").read_text())
    out=base/"clipped"
    out.mkdir()
    np.asarray(chosen,dtype="<i4").tofile(out/"paths.i32")
    if opposite:
        shutil.copyfile(d/"orientation.i8",out/"orientation.i8")
    run("clip",base,d,out,2,threads)
    if opposite:
        from global_closeup_graph import aligned
        from global_closeup_metrics import ISLAND
        shutil.copyfile(d/"orientation.json",out/"orientation.json")
        (out/"source.json").write_text(json.dumps({"orient":True}))
        parts=np.fromfile(out/"components.bin",ISLAND)
        edges=np.fromfile(out/"halfedges.bin","<i4").reshape(-1,3)
        matches=np.fromfile(out/"matches.bin",dtype=[("edge","<i4",2),("skip","<f4",2),
                                                       ("cosine","<f4"),("facing","<f4")])
        pairs=edges[matches["edge"],2]
        assert (parts["section"][pairs]==0).any()
        assert np.array_equal(aligned(out,parts,pairs,matches),matches["cosine"]>0)
    shutil.copyfile(d/"tray.bin",out/"tray.bin")
    run("ledger",base,out,threads)
    run("bridge",base,out,threads)
    trial=out/"assembly"
    trial.mkdir()
    run("stitch",base,out,trial,threads)
    assert audit_cuts(trial,True)["promoted"]==2
    run("atlas",base,out,trial,threads)
    assert audit_cuts(trial)["promoted"]==2
    replay,counts=nominate(d,2,trial/"approved.i32")
    assert replay==chosen and counts=={"retained":2}
    coverage=json.loads((trial/"result/coverage.json").read_text())
    assert coverage["main_components"]==1 and coverage["credited_pixels"]>250000,coverage
    assert coverage["retained_strips"]["total"]==coverage["retained_pixels"]
    assert coverage["render_strips"]["total"]==coverage["retained_pixels"]+coverage["bridge_pixels"]
    if opposite:
        return ["reversed_chain/"+s for s in ("rims/orientation.i8","clipped/assembly/result/coverage.json")]
    packed=base/"packed"
    packed.mkdir()
    paths,counts=nominate(d,2,pack=True)
    assert counts["tree"]==2,counts
    np.asarray(paths,dtype="<i4").tofile(packed/"paths.i32")
    np.zeros(1,"<i4").tofile(packed/"pack.i32")
    run("clip",base,d,packed,2,threads)
    assert (packed/"excluded.i32").read_bytes()==(out/"excluded.i32").read_bytes()
    # Fit the first two nominees against the exact assembled footprint.
    # Replaying a selected subset must not silently re-expand any boundary.
    for label in ("measured","measured_again"):
        dest=base/label
        dest.mkdir()
        for name in ("pack.i32","paths.i32"):
            shutil.copyfile(packed/name,dest/name)
        (dest/"reserve.i32").write_bytes(b"")
        if label=="measured_again":
            shutil.copyfile(base/"measured/assembly/approved.i32",dest/"approved.i32")
        run("fit-contours",base,d,dest,2,threads)
        stats=json.loads((dest/"partition.json").read_text())
        assert stats["cuts"]==2 and stats["faces_removed"]==stats["pixels_removed"]==0,stats
        if label=="measured_again":
            for key in ("split_corners.u32","split_diagonals.i32","clips.csv"):
                assert (dest/key).read_bytes()==(base/"measured"/key).read_bytes()
            break
        shutil.copyfile(d/"tray.bin",dest/"tray.bin")
        run("ledger",base,dest,threads)
        run("bridge",base,dest,threads)
        target=dest/"assembly"
        target.mkdir()
        run("stitch",base,dest,target,threads)
        run("atlas",base,dest,target,threads)
        assert audit_cuts(target)["promoted"]==2
    with (packed/"contours.csv").open() as f:
        assert any(int(r["neighbours"])>0 for r in csv.DictReader(f))
    replay=base/"again"
    replay.mkdir()
    for name in ("pack.i32","paths.i32"):
        shutil.copyfile(packed/name,replay/name)
    shutil.copyfile(trial/"approved.i32",replay/"approved.i32")
    run("clip",base,d,replay,2,threads)
    assert (replay/"excluded.i32").read_bytes()==(packed/"excluded.i32").read_bytes()
    # Start the exact face search with no proposed paths. It must discover
    # this three-piece tree on its own, then replay only surviving contours.
    for label in ("exact","replay_exact"):
        advanced=base/label
        advanced.mkdir()
        for name in ("paths.i32","reserve.i32"):
            (advanced/name).write_bytes(b"")
        np.zeros(1,"<i4").tofile(advanced/"pack.i32")
        if label=="replay_exact":
            shutil.copyfile(base/"exact/assembly/approved.i32",advanced/"approved.i32")
        run("clip",base,d,advanced,2,threads)
        assert json.loads((advanced/"partition.json").read_text())["cuts"]==2
        if label=="replay_exact":
            assert (advanced/"excluded.i32").read_bytes()==(base/"exact/excluded.i32").read_bytes()
            break
        shutil.copyfile(d/"tray.bin",advanced/"tray.bin")
        run("ledger",base,advanced,threads)
        run("bridge",base,advanced,threads)
        test=advanced/"assembly"
        test.mkdir()
        run("stitch",base,advanced,test,threads)
        assert audit_cuts(test,True)["promoted"]==2
        run("atlas",base,advanced,test,threads)
        assert audit_cuts(test)["promoted"]==2
    return ["chain/"+s for s in ("clipped/excluded.i32","clipped/assembly/approved.i32",
            "measured/split_corners.u32","measured/assembly/result/global_surface.vmesh",
            "clipped/assembly/result/coverage.json","exact/excluded.i32","exact/assembly/result/coverage.json")]


def exercise(exe, folder, threads, publish):
    fixture(folder)
    def run(*args):
        p=subprocess.run([str(exe),*map(str,args)],capture_output=True,text=True)
        if p.returncode:
            raise RuntimeError(p.stdout[-1000:]+p.stderr[-1000:])
        print(p.stdout.strip())
    run("--selftest-routes")
    run("--selftest-joints")
    run("fit",folder,folder,2,8,threads)
    # Start with no cached contacts at all. The next piece at x=80 is more
    # than the search radius from region 0 until the first refit has finished.
    seed=folder/"seed"
    branch=folder/"branch"
    seed.mkdir()
    branch.mkdir()
    for name in ("joins.csv","refits.bin"):
        (seed/name).write_bytes(b"header\n" if name.endswith("csv") else b"")
    shutil.copyfile(folder/"proposals.bin",seed/"proposals.bin")
    shutil.copyfile(folder/"regions.i32",seed/"regions.i32")
    shutil.copyfile(folder/"strips.i32",seed/"strips.i32")
    run("grow",folder,seed,threads)
    if publish:
        # Inspect the exact post-arbitration rim. The adjacent wrap at z=57
        # has no facing contact with the measured surfaces at z=50.
        run("publish",seed,threads)
        rim=seed/"boundary"
        rim.mkdir()
        run("seams",seed,rim,12,threads)
        with (rim/"islands.csv").open() as f:
            island=np.array([int(x["section"]) for x in csv.DictReader(f)])
        border=np.fromfile(rim/"halfedges.bin","<i4").reshape(-1,3)
        raw=np.fromfile(rim/"matches.bin","<i4").reshape(-1,6)
        contacts={tuple(sorted(x)) for x in island[border[raw[:,:2],2]]}
        assert (0,1) in contacts and (0,2) not in contacts and (1,9) in contacts,contacts
    for name in ("joins.csv","refits.bin","regions.i32","strips.i32"):
        shutil.copyfile(seed/name,branch/name)
    (branch/"targets.csv").write_text("region,strip,remaining\n0,0,2304\n")
    (branch/"seed.path").write_text(str(seed)+"\n",encoding="utf-8")
    run("refine",folder,branch,threads)
    with (branch/"fresh_trials.csv").open() as f:
        fresh=[r for r in csv.DictReader(f) if r["verdict"]=="merged"]
    assert [(r["round"],r["b"]) for r in fresh[:2]]==[("1","1"),("2","9")],fresh
    assert all(int(r["connected"])>int(r["left_before"]) and r["novel"]=="1" for r in fresh)
    assert all(r["b"] not in ("2","6","7") for r in fresh)
    if publish:
        run("publish",branch,threads)
        run("measure",branch,16,4000,threads)
        with (branch/"coverage.csv").open() as f:
            assert sum(int(r["joined_large"]) for r in csv.DictReader(f))==1
    run("resolve",folder,folder,threads)
    with (folder/"joins.csv").open() as f:
        rows=list(csv.DictReader(f))
    joined=[{int(r["a"]),int(r["b"])} for r in rows if r["verdict"]=="merged"]
    assert len(joined)==1 and joined[0] in ({0,1},{1,9}),rows
    assert any(r["verdict"]=="already_covered" for r in rows), rows
    run("grow",folder,folder,threads)
    with (folder/"placements.csv").open() as f:
        placements={int(r["region"]):r for r in csv.DictReader(f)}
    assert len({placements[k]["section"] for k in (0,1,9)})==1,placements
    assert placements[1]["members"]=="3"
    names=["proposals.bin","refits.bin","joins.csv","search.csv","growth.bin","growth.csv","placements.csv",
           "branch/fresh_trials.csv","branch/placements.csv","branch/growth.bin"]
    if publish:
        run("publish",folder,threads)
        names+=["seed/boundary/halfedges.bin","seed/boundary/components.bin","seed/boundary/matches.bin"]
        run("context",folder,folder,threads)
        context=folder/"registered"
        context.mkdir()
        for name in ("regions.i32","strips.i32"):
            shutil.copyfile(folder/name,context/name)
        shutil.copyfile(branch/"targets.csv",context/"targets.csv")
        run("restore",folder,folder,context,folder,threads)
        with (context/"restore.csv").open() as f:
            kept=[r for r in csv.DictReader(f) if r["verdict"]=="restored"]
        assert len(kept)==1 and int(kept[0]["after"])>=int(kept[0]["before"])+600,kept
        assert int(kept[0]["grow_nodes"]) and int(kept[0]["fill_nodes"])
        run("publish",context,threads)
        run("measure",context,16,5000,threads)
        classes=np.fromfile(context/"result/global_surface_support.u8","u1")
        state=np.fromfile(context/"result/global_surface_attr.u8","u1")
        assert set(classes)=={0,1,2} and np.array_equal(state,np.where(classes==0,1,2))
        meta=json.loads((context/"result/summary.json").read_text())
        assert sum(meta["trimmed_by_support"][1:])>0
        assert np.count_nonzero(np.fromfile(context/"result/global_surface_chart.i32","<i4")==10)==np.count_nonzero(
            np.fromfile(folder/"result/global_surface_chart.i32","<i4")==10)
        assert np.fromfile(context/"qualifying_measured.u8","u1").sum()==0
        with (context/"coverage.csv").open() as f:
            assert sum(int(r["joined_large"]) for r in csv.DictReader(f))==1
        names+=["support.bin","support.idx","registered/active/sections.bin","registered/coverage.csv"]
        names+=metric_fixture(folder,run,threads,context)
        final=folder/"result"
        summary=json.loads((final/"summary.json").read_text())
        assert summary["regions"]==10 and summary["seams"]==1,summary
        assert summary["remaining_conflicts"]==0 and summary["trimmed_faces"]>0,summary
        with (final/"global_surface.vmesh").open("rb") as f:
            stamp,version,endian,flags,header,nv,nf,_,offset,foff=struct.unpack("<8s4I5Q",f.read(64))
            assert stamp==b"VESMESH1" and flags==3 and foff==offset+nv*16
            xyz=np.fromfile(f,"<f4",count=3*nv).reshape(-1,3)
            uv=np.fromfile(f,"<f8",count=2*nv).reshape(-1,2)
            faces=np.fromfile(f,"<i4").reshape(-1,3)
        ids=np.fromfile(final/"global_surface_chart.i32","<i4")
        assert len(ids)==nv and len(faces)==nf and len(np.unique(faces))==nv
        assert np.isfinite(uv).all()
        assert 0 in ids and 1 in ids and 2 in ids and 3 in ids and 9 in ids
        assert 4 not in ids and 5 not in ids and 6 not in ids
        assert np.allclose(xyz[ids==2,0],57,atol=.01)
        assert len({7,8}.intersection(ids))==1, "same-region nonlocal duplicate"
        run("measure",folder,16,3000,threads)
        with (folder/"coverage.csv").open() as f:
            counts=list(csv.DictReader(f))
        assert sum(int(i["joined_large"]) for i in counts)==1,counts
        assert sum(int(i["large_components"]) for i in counts)==1,counts
        qualified=np.fromfile(folder/"qualifying_faces.u8","u1")
        assert set(ids[faces[qualified>0]].ravel())=={0,1,9}
        assert len(qualified)==nf
        class RectangleMask:
            @staticmethod
            def points(piece):
                left, right, top, bottom = piece[:4]
                y,x = np.mgrid[top:bottom,left:right]
                return np.column_stack((x.ravel(),y.ravel())) + .5
        pieces = np.array([[22_000_000+i*100,22_000_000+i*100+w,0,48,w*48,1]
                           for i,w in [(0,48),(1,32),(9,16)]])
        joined_section = int(placements[1]["section"])
        credits = claims(folder,pieces,RectangleMask(),{joined_section})
        assert {r[1] for r in credits}=={0,1,9},credits
        assert all(0.65*r[3] < r[4] <= r[3] for r in credits),credits
        halves = np.array([[[0,0],[4,0],[4,4]],[[0,0],[4,4],[0,4]]])
        xy = RectangleMask.points([0,4,0,4])
        assert inside(halves,4,xy).sum()==16 and inside(halves[:1],4,xy).sum()==10
        run("measure",folder,16,6000,threads)
        assert np.fromfile(folder/"qualifying_faces.u8","u1").sum()==0
        names+=["coverage.csv","qualifying_faces.u8"]
        names+=["result/global_surface.vmesh","result/global_surface_chart.i32","result/owners.csv"]
        names+=split_fixture(folder,run,threads)
        names+=physical_fixture(folder,run,threads)
        names+=main_join_fixture(folder,run,threads)
        names+=relay_fixture(folder,run,threads)
        names+=tiny_connector(folder,run,threads)
        names+=oblique_fixture(folder,run,threads)
        names+=corner_fixture(folder,run,threads)
        names+=corner_fixture(folder,run,threads,True,exe=exe)
        names+=corner_fixture(folder,run,threads,occupied=True,trim=True)
        names+=corner_fixture(folder,run,threads,pivot=True)
        names+=corner_fixture(folder,run,threads,pivot=True,point=True)
        names+=chain_fixture(folder,run,threads)
        names+=["chain/gathered/"+s for s in ("clips.csv","assembly/result/global_surface.vmesh",
                                              "assembly/result/coverage.json","assembly/placements.csv")]
        names+=chain_fixture(folder,run,threads,True)
        names+=chain_fixture(folder,run,threads,mixed=True)
        names+=chain_fixture(folder,run,threads,detach=True)
        names+=chain_fixture(folder,run,threads,relay=True)
        names+=chain_fixture(folder,run,threads,relay=True,recut=True)
        names+=chain_fixture(folder,run,threads,relay=True,recut=True,follow=True)
        names+=chain_fixture(folder,run,threads,relay=True,recut=True,follow=True,angles=True)
        names+=chain_fixture(folder,run,threads,relay=True,main_chain=True)
        names+=chain_fixture(folder,run,threads,relay=True,main_chain=True,private_main=True)
        names+=chain_fixture(folder,run,threads,relay=True,near=True)
        names+=chain_fixture(folder,run,threads,relay=True,recut=True,follow=True,islands=True)
        names+=trace_fixture(folder,run,threads)
    return {name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in names}


def check_main_chain_report():
    from global_closeup_main_chains import attribute, onward, carried_edges
    with TemporaryDirectory(dir=ROOT/"selftest",prefix="global_closeup_contacts_") as tmp:
        folder=Path(tmp)
        prior=folder/"old"/"assembly"
        prior.mkdir(parents=True)
        with (folder/"claims.csv").open("w") as f:
            f.write("strip,pixels,component,alternatives\n1,10,1,2\n1,9,0,1\n2,2,2,\n3,3,3,\n")
        # Old main 0 already qualifies its entire ambiguous claim. The
        # first claim has two new owners and must be counted only once.
        ancestor=np.array([0,1,2,1])
        tags={1:"mixed",2:"prior_only"}
        gains,credits=attribute(folder,ancestor,np.array([1,0,0]),np.array([1,1,1,0]),tags)
        assert gains=={"shared":10,"prior_only":2} and credits=={1:10,2:2}
        # Original donor 1 splits into moving island 1 and remainder 3.
        # Both contacts need to be carried for the next step to work.
        for name in ("proposals.bin","diagnostic.bin"):
            (prior.parent/name).write_bytes(b"")
        with (folder/"pivots.bin").open("wb") as f:
            f.write(struct.pack("<ii64xQ",1,2,2))
            for ix in (0,1):
                f.write(struct.pack("<i36x",ix))
        np.array([[0,1,0,0,0,0],[2,3,0,0,0,0]],"<i4").tofile(folder/"matches.bin")
        half=np.array([[0,1,1],[2,3,2],[4,5,3],[6,7,2]],"<i4")
        args=(prior,folder,{1:{0}},{1:1},ancestor)
        half.tofile(folder/"halfedges.bin")
        assert onward(*args,set())["two_on_moved_piece"]==0
        half[2,2]=1
        half.tofile(folder/"halfedges.bin")
        kept=onward(*args,{2})
        assert kept["two_on_moved_piece"]==1 and kept["two_still_unused"]==0
        assert onward(*args,set())["two_still_unused"]==1
        clips=[dict(new_anchor=0,new_donor=1,links=2),dict(new_anchor=1,new_donor=2,links=2)]
        steps=np.zeros((2,12),"<i4")
        steps[:,8:]=[[1,0,2,1],[2,1,1,2]]
        pair_ids=np.array([2,3,0,1])
        matches=np.array([[0,1],[2,3],[4,5],[6,7]])
        more=np.array([[0,1,0],[2,3,1],[4,5,0],[6,7,1]],"<i4")
        sequence=(clips,steps,folder,[True,False,False],pair_ids,matches)
        np.vstack([half,more]).tofile(folder/"halfedges.bin")
        later,=carried_edges(*sequence)
        assert later["carried_edges"]==[0,2] and later["matches"]==[0,1] and later["hop"]==2
        half[2,2]=3
        np.vstack([half,more]).tofile(folder/"halfedges.bin")
        try:
            carried_edges(*sequence)
        except ValueError as e:
            assert "edges on another piece" in str(e),str(e)
        else:
            raise AssertionError("Stationary remainder witnessed a later attachment")


def check_patch_edges():
    from global_closeup_patches import edge_contacts
    from unittest.mock import patch
    f=np.array([[0,1,2],[0,2,3]])
    v=np.array([[0,0,0],[0,0,1],[0,1,1],[0,1,0],[0,1.0001,0]],dtype='<f4')
    e=np.array([[1,0],[0,2],[3,0],[4,0],[2,1],[2,3]])
    used=np.array([0,0,0,0,1,0],bool)
    # The interior diagonal, an almost coincident endpoint and a consumed
    # edge cannot qualify, even when every candidate hash collides.
    example=(f,v[f],used,e,v,2)
    correct=[(0,0),(5,2),(4,5)]
    assert list(edge_contacts(*example))==correct
    with patch('global_closeup_patches.edge_hash',lambda a,b:np.zeros(len(a),'u8')):
        assert list(edge_contacts(*example))==correct


def check_round_planning():
    from itertools import product
    from global_closeup_rounds import plan,replay
    edges=[(0,1),(1,2),(2,3),(0,4)]
    levels={0:4,1:0,2:0,3:0,4:1}
    steps=plan(levels,edges)
    # A deep anchor can receive an assembled branch and a leaf together.
    assert steps[0]==steps[3]==5 and max(steps[1:3])==2
    assert set(replay(levels,edges,steps)[0].values())=={(0,5)}
    for badlevels,badsteps in ((levels,[5,5,2,5]),(levels,[3,1,2,5]),
                                (levels,[5,1,5,5]),(levels,[7,1,2,5])):
        try:replay(badlevels,edges,badsteps)
        except ValueError:pass
        else:raise AssertionError("Invalid round or donor accepted")
    for tree in ([(0,1),(0,1)], [(0,1),(1,0)], [(0,1),(2,0)]):
        try:plan(levels,tree)
        except ValueError:pass
        else:raise AssertionError("Invalid join forest accepted")
    # Compare against exhaustive contraction for every increasing tree on
    # four islands and depth choices that leave one to three rounds.
    for parents in product(range(1),range(2),range(3)):
        arcs=list(zip(parents,range(1,4)))
        for depths in product((3,4,5),repeat=4):
            base=dict(enumerate(depths))
            best=7
            for times in product((4,5,6),repeat=3):
                try:replay(base,arcs,times)
                except ValueError:continue
                best=min(best,max(times))
            try:chosen=plan(base,arcs)
            except ValueError:
                assert best==7
                continue
            assert max(chosen)==best and chosen==plan(base,arcs)
            assert set(replay(base,arcs,chosen)[0].values())=={(0,best)}


def check_all_joins():
    from global_closeup_rounds import replay
    from global_closeup_arrivals import schedule_pages
    from global_closeup_metrics import ISLAND,MAP
    parts=np.zeros(7,ISLAND)
    parts['section']=[8,8,0,3,6,4,4]
    target=np.zeros(7,MAP)
    target['frame']=[0,0,0,0,0,5,6]
    target['root']=[0,0,0,0,4,5,6]
    target['depth']=[6]*7
    target['pose'][:,0]=1
    target['pose'][1,1]=-0.
    target['pose'][3,2]=14
    incoming=np.array([0,0,1,0,4,2,1],dtype='i4')
    # An internal seam receives its own slot even when two islands stay
    # at the same pose. No time is shared between distinct frames.
    pairs=np.array([[0,1],[0,1],[1,2],[1,2],[2,3],[2,3]],dtype='i4')
    def get():return schedule_pages(parts,target,pairs,incoming)
    after,unit,times,events,summary=get()
    assert unit.tolist()==[0,0,2,3,4,5,6]
    assert after['depth'].tolist()==[4,4,4,4,4,2,1]
    assert after['pose'].tobytes()==target['pose'].tobytes()
    assert summary['internal']==1 and summary['contractions']==2 and summary['trees']==1
    assert summary['released']==7 and len(times)==len(events)==3
    assert [row[2:4] for row in events]==[(0,2),(2,2),(4,2)]
    assert times==get()[2]
    # An inherited release at five permits all incoming work in the
    # final round, as long as the receiver is never a donor that round.
    incoming[:4]=5
    parts['section'][3]=8
    target['pose'][3,2]=0.
    assert get()[2]==[6,6,6]
    parts['section'][3]=3
    def rejected(fn):
        try:fn()
        except ValueError:return
        raise AssertionError('Invalid arrival ledger')
    rejected(get)  # middle must receive and both outside units must donate
    rejected(lambda:replay({0:0,1:0},[(0,1)],[1],internal=[(1,1)]))
    rejected(lambda:replay({0:4},[],[],internal=[(0,4)]))
    rejected(lambda:replay({0:0},[],[],internal=[(0,2),(0,3)]))
    incoming[:4]=0
    rejected(lambda:schedule_pages(parts,target,np.vstack([pairs,[0,3]]),incoming))
    rejected(lambda:schedule_pages(parts,target,np.vstack([pairs,[0,5]]),incoming))
    incoming[1]=1
    rejected(get)


def check_round_sensitivity(root):
    from global_closeup_metrics import MAP
    from global_closeup_timing import replay_dependencies
    folder=root/'rounds'
    parent,original,child=(folder/k for k in ('scheduled','original','child'))
    for path in parent,original,child:
        path.mkdir(parents=True)
    entries=np.zeros(5,MAP)
    entries['depth']=[4,0,0,1,1]
    entries.tofile(parent/'map.bin')
    entries['depth']=[5,0,0,1,6]
    entries.tofile(original/'map.bin')
    np.array([2,1,0,4,3,1],'<i4').tofile(folder/'ancestor.i32')
    # A branch arrives in round five. Its onward link needs round six.
    # The sibling uses the anchor directly and can fit either schedule.
    # The last attachment depends on the earlier release of its donor.
    def link(a,b,part,weight,fresh=0,group=False):
        return dict(parent=a,child=b,component=9,new_group=group,
                    moved=part,credit=weight,fresh=fresh)
    links=[link(2,1,300,200),link(1,0,42,12,2),link(2,4,444,38),link(4,3,500,0,3,True)]
    def observe(rows):
        return replay_dependencies(parent,original,child,dict(details=rows))
    assert observe(links)==dict(by_round={5:2,6:2},sensitive_attachments=2,
                                    sensitive_donor_pixels=12,new_groups_with_sensitive_attachments=1,
                                    sensitive_scan_links=5,sensitive_small_attachments=1)
    for extra in (link(0,5,44,2),link(-1,3,44,1),link(3,7,44,2)):
        try:observe(links[:2]+[extra])
        except ValueError:pass
        else:raise AssertionError("Bad ancestry or repeated transfer accepted")
    entries['pose'][0,0]=1
    entries.tofile(original/'map.bin')
    try:observe(links)
    except ValueError:pass
    else:raise AssertionError("Different proposed geometry entered timing comparison")


def check_contact_yield():
    from global_closeup_target_yield import classify

    def claim(n, owner, others=''):
        return dict(strip=7,pixels=n,component=owner,alternatives=others)
    before=[claim(11,0),claim(8,1,'2'),claim(4,3),claim(3,4)]
    after=[claim(11,0),claim(6,1,'2 5'),claim(2,6,'5'),claim(4,3),claim(3,4)]
    parent=np.array([0,1,2,3,4,2,1])
    good=[True,False,False,False,False]
    now=[True,False,True,True,False,False,False]
    first={3:(4,'possible')}
    later={2:(8,'uv_overlap'),3:(4,'possible')}
    def trace(active, shares, candidates):
        return classify(before,shares,good,active,parent,first,candidates)
    old,new,kinds,fit=trace(now,after,later)
    assert old=={7:11} and new=={7:21}
    assert kinds['both_direct']['recovered']==4 and kinds['indirect']['recovered']==0
    assert kinds['new_direct']==fit['uv_overlap']==dict(original=8,recovered=6,remaining=2)
    for active,claims,table in ((now,after[:-1],later),(now,after+after[:1],later),
                                ([False]+now[1:],after,later),(now,after,{2:(7,'uv_overlap')})):
        try:trace(active,claims,table)
        except ValueError:pass
        else:raise AssertionError("Inconsistent donor attribution accepted")


def check_contact_targets():
    from global_closeup_metrics import MAP
    from global_closeup_targets import counts_by_claim,network,open_contacts,LEVELS
    mapping=np.zeros(4,MAP)
    mapping["root"]=np.arange(4)
    mapping["depth"][2]=6
    pairs=np.repeat([[0,1],[1,2],[1,3]],2,axis=0)
    edges=np.arange(12).reshape(-1,2)
    used=np.zeros(12,bool)
    used[8]=True
    clear=np.ones(6,bool)
    size=np.array([200000,50000,1000,1000])
    fixed=np.empty((0,2),"i4")
    for mask,depth,expected in ((used,True,[1,1,0,0]),(used,False,[1,1,1,0]),
                                (None,True,[1,1,0,1]),(None,False,[1,1,1,1])):
        _,candidate=open_contacts(mapping,pairs,edges,clear,mask,depth)
        assert network(size,fixed,candidate).tolist()==expected
    # Duplicate half-edge on the left cannot supply a second independent link.
    edges[1,0]=edges[0,0]
    _,candidate=open_contacts(mapping,pairs,edges,clear,used)
    assert not len(candidate) and not network(size,fixed,candidate).any()
    claims=[dict(strip=0,pixels=n,component=2,alternatives=other)
            for n,other in ((12,"0"),(3,"1"),(7,"3"),(8,""))]
    levels=np.array([LEVELS.index(k) for k in ("recovered","direct","locked","locked")])
    relaxed=([1,1,1,0],[1,1,0,1])
    totals,donors,barriers=counts_by_claim(claims,levels,{0:(35,30)},{0:12},relaxed)
    assert sum(totals.values())==35 and totals["unmapped"]==5 and donors=={1:3}
    assert barriers=={"depth_only":8,"either":7}
    try:counts_by_claim(claims,levels,{0:(35,30)},{0:13},relaxed)
    except ValueError:pass
    else:raise AssertionError("Changed ownership accepted")


def check_reachability():
    from global_closeup_contacts import reachability
    from global_closeup_metrics import MAP,ISLAND
    mapping=np.zeros(10,MAP)
    mapping['root']=np.arange(10)
    mapping['root'][9]=6
    mapping['depth'][0]=4
    parts=np.zeros(10,ISLAND)
    parts['pixels']=[300000,5000,5000,5000,5000,100000,75000,74000,1000,20000]
    main=np.zeros(10,bool)
    main[0]=True
    # The fourth arrival is one round too late. The two arms reaching
    # island 7 must count it only once. A transfer from component 6 cannot
    # bring disconnected island 9 along without a supporting edge.
    edges={0:{1,2},1:{3},2:{3},3:{4},5:{6,7},6:{7},7:{6}}
    reach,stats=reachability(mapping,parts,main,edges)
    assert list(reach[:5])==[0,3,3,3,0]
    assert not reach[5:].any() and stats['potential_centres']==0
    edges[7].add(8)
    reach,stats=reachability(mapping,parts,main,edges)
    assert list(reach[5:])==[2,1,1,1,0] and stats['potential_centres']==1
    mapping['depth'][6]=5
    edges[5]={6}
    reach,stats=reachability(mapping,parts,main,edges)
    assert not reach[5:].any()


def check_branch_log(root):
    from global_closeup import save
    from global_closeup_branches import branch_history
    from global_closeup_metrics import MAP
    d=root/"branches"
    d.mkdir()
    mapping=np.zeros(3,MAP)
    mapping["root"]=2
    groups=[dict(receiver=1,component=2,order="branch",attachments=2,preserved=250123,
                 rendered=250010,recovered=25101)]
    save(d/"partition.json",dict(inherited_cuts=0))
    (d/"openings.csv").write_text("proposal,anchor,donor\n6,1,4\n9,4,7\n7,1,4\n")
    (d/"clips.csv").write_text("proposal,anchor,donor,new_anchor,new_donor\n7,1,4,2,0\n9,4,7,0,1\n")
    (d/"routes.csv").write_text(
        "root,branch,follow,refit,policy,skip,attachments,preserved,estimated,accepted\n"
        "1,1,1,1,0,-1,2,219301,218004,0\n1,1,1,1,4,-1,2,250123,250055,1\n")
    header="root,seed_preserved,seed_estimate,trials,improvements,changed_step,preserved,rendered,qualified,committed,options\n"
    def check(values):
        (d/"branch_search.csv").write_text(header+values)
        return branch_history(d,mapping,groups)
    ok="1,219301,218004,5,1,2,250123,250010,1,1,2 1\n"
    result=check(ok)
    assert result["multi_step"]==1 and result["credited"]==25101 and result["attachments"]==2
    for wrong in (ok.replace("2 1","0 1"),ok.replace("2 1","2 2"),ok.replace("219301","219302"),
                  ok.replace("250010","249999"),ok+ok,""):
        try:check(wrong)
        except ValueError:continue
        raise AssertionError("Changed placement sequence passed")
    from global_closeup_group_fits import reachable
    from global_closeup_branches import branch_credit
    example=reachable([(1,0),(0,1),(1,2),(2,0),(3,4)],
                      [100000,120000,30000,500,30000],[0,120,5,20,10])
    assert example==dict(components=2,reaching_threshold=1,uncredited_primary=125)
    trial=d/"assembly"
    (trial/"result").mkdir(parents=True)
    mapping["root"]=[0,1,2]
    mapping.tofile(trial/"map.bin")
    (trial/"result/components.csv").write_text("component,qualified\n0,1\n1,0\n2,1\n")
    # Two previously covered centres change their first qualifying
    # carrier. Reversing candidate order changes attribution only.
    path=d/"claims.csv"
    path.write_text("strip,pixels,component,alternatives\n1,2,2,0\n2,3,0,2\n3,7,1,2\n")
    assigned=[dict(component=2,credited=9)]
    old={1:2,2:3}
    new={1:2,2:3,3:7}
    delta=branch_credit(trial,assigned,old,new)
    assert delta["additional"]==7 and delta["reassigned"]==2
    for changed in ({1:3,2:2},{1:2,2:3,3:1}):
        try:branch_credit(trial,assigned,changed,new)
        except ValueError:continue
        raise AssertionError("Altered control accepted")
    path.write_text(path.read_text().replace("1,2,2,0","1,2,0,2"))
    delta=branch_credit(trial,[dict(component=2,credited=7)],old,new)
    assert delta["additional"]==7 and not delta["reassigned"]


def check_scan_comparison(root):
    from global_closeup import save
    from global_closeup_scan_comparison import check_inputs
    from global_closeup_metrics import MAP, ISLAND
    # Two positions on each of two islands. Only the second measurement
    # uses the freshly split UV vertex. Reverse its pair order on export.
    before,plain,scanned=[root/key/"partition/assembly" for key in ("start","plain","scanned")]
    survey=root/"extra"
    survey.mkdir()
    measured=np.array([[0,1,1,2,3,4],[2,3,5,6,7,8]],"<i4")
    edges=np.array([[0,1,0],[4,5,1],[1,2,0],[5,6,1]],"<i4")
    parts=np.zeros(2,ISLAND)
    places=np.zeros(2,MAP)
    places["root"]=[0,1]
    for trial in (before,plain,scanned):
        d=trial.parent
        (trial/"result").mkdir(parents=True)
        extra=int(trial==scanned)
        nv=7+extra
        save(d.parent/"result.json",dict(source_readback=dict(boundary_vertices=extra,source_vertices=7)))
        with (trial/"result/global_surface.vmesh").open("wb") as f:
            f.write(struct.pack("<8s4I5Q",b"VESMESH1",1,0x01020304,3,64,nv,1,64,64+12*nv,64+28*nv))
            f.write(bytes(28*nv))
            np.array([0,1+extra,2+extra],"<i4").tofile(f)
        np.array([1] if extra else [],"<u4").tofile(d/"split_corners.u32")
        new=edges.copy()
        if extra:
            new[:,:2]+=(new[:,:2]>1)
            new[2,0]=2
        new.tofile(d/"halfedges.bin")
        np.array([0,1],"<i4").tofile(d/"ancestor.i32")
        parts.tofile(d/"components.bin")
        places.tofile(trial/"map.bin")
        matches=measured[:1+extra].copy()
        if extra:matches[1,:2]=[3,2]
        matches.tofile(d/"matches.bin")
        joint=np.zeros((len(matches),12),"<i4")
        joint[:,2]=np.arange(len(matches))
        joint.tofile(trial/"joints.bin")
    measured[1:].tofile(survey/"new_matches.bin")
    (survey/"new_profiles.bin").write_bytes(bytes([2,2])+bytes(14))
    def check():
        return check_inputs(before,plain,scanned,survey)
    assert check()["installed"]["total"]==1
    def rejected():
        try:check()
        except ValueError:return
        raise AssertionError("Changed measurement passed the paired scan check")
    matches[1,2]+=1
    matches.tofile(scanned.parent/"matches.bin")
    rejected()
    matches[1,2]-=1
    matches.tofile(scanned.parent/"matches.bin")
    new[2,0]=0
    new.tofile(scanned.parent/"halfedges.bin")
    rejected()


def check_joint_fit_history(root):
    from global_closeup_joint_fits import placements, installed
    from global_closeup_metrics import MAP
    from global_closeup import save
    p=root/"joint_history"
    prior=p/"seed/assembly"
    trial=p/"fit/assembly"
    (prior/"result").mkdir(parents=True)
    trial.mkdir(parents=True)
    old=np.zeros(2,MAP)
    old["root"]=[0,1]
    old.tofile(prior/"map.bin")
    (prior/"result/components.csv").write_text("component,qualified\n0,1\n1,0\n")
    for key in ("diagnostic.bin","proposals.bin"):
        (prior.parent/key).write_bytes(b"")
    (prior/"joints.bin").write_bytes(b"")
    np.array([[0,1,0],[2,3,1],[4,5,0],[6,7,1]],"<i4").tofile(prior.parent/"halfedges.bin")
    np.array([[0,1,0,0,0,0],[2,3,0,0,0,0]],"<i4").tofile(prior.parent/"matches.bin")
    d=trial.parent
    manifest=("a,b,prior,poses,links,alternate\n0,1,0,6,0,0\n0,1,0,30,2,4\n")
    (d/"pivots.csv").write_text(manifest)
    def link(index):
        return struct.pack("<8id",index,0,1,2,1,2,3,0,.8)
    pair=struct.pack("<ii4dii3dQ",0,1,1.,0.,0.,8.,2,2,8.,.9,.1,2)
    (d/"pivots.bin").write_bytes(pair+link(0)+link(1))
    extra,summary=placements(prior,d)
    assert summary==dict(original=0,revisited=1,new=1,links=2,main=1,free=1)
    old["root"]=0
    old.tofile(trial/"map.bin")
    save(d/"partition.json",dict(inherited_cuts=0))
    (d/"clips.csv").write_text("proposal,anchor,donor,new_anchor,new_donor,links,new_donor_pixels\n0,0,1,0,1,2,7900\n")
    seam=np.zeros((2,12),"<i4")
    seam[:,2]=[1,0]
    seam.tofile(trial/"joints.bin")
    assert installed(prior,trial,extra)[0]["matches"]==[1,0]
    seam[:,2]=[0,0]
    seam.tofile(trial/"joints.bin")
    try:installed(prior,trial,extra)
    except ValueError:pass
    else:raise AssertionError("Repeated installed match accepted")
    for table,second in ((manifest,0),(manifest.replace("0,1,0,6","0,1,2,6"),1)):
        (d/"pivots.csv").write_text(table)
        (d/"pivots.bin").write_bytes(pair+link(0)+link(second))
        try:placements(prior,d)
        except ValueError:continue
        raise AssertionError("Reused edge or previous placement accepted")

    # A single-link placement can be replaced only by a fully supported pose.
    single=bytearray(pair+link(0))
    struct.pack_into("<Q",single,72,1)
    (prior.parent/"proposals.bin").write_bytes(single)
    (d/"pivots.csv").write_text("a,b,prior,poses,links,alternate\n0,1,1,20,2,5\n")
    (d/"pivots.bin").write_bytes(pair+link(0)+link(1))
    profiles=np.zeros((2,16),"u1")
    profiles[:,:2]=1
    profiles.tofile(prior.parent/"profiles.bin")
    extra,summary=placements(prior,d,True)
    assert summary["single_to_multiple"]==summary["single_to_main"]==1 and extra[1]["ids"]==[0,1]
    profiles[1,1]=0
    profiles.tofile(prior.parent/"profiles.bin")
    try:placements(prior,d,True)
    except ValueError:pass
    else:raise AssertionError("Whole refit accepted a failed scan profile")


def check_recovery_passes(root):
    from global_closeup import save
    from global_closeup_mode import recovery_sequence
    from global_closeup_readback import seam_keys
    seam=root/"test_joint.bin"
    def keys(a,b,triangles,labels):
        seam.write_bytes(struct.pack("<10id",a,b,99,*triangles,0,1.5))
        return seam_keys(seam,labels)
    expected=keys(2,0,(10,11,12,12,11,13),range(3))
    assert expected==keys(1,0,(11,13,12,11,12,10),[2,0,1])
    assert expected!=keys(1,0,(11,12,13,11,12,10),[2,0,1])
    assert expected!=keys(1,0,(10,11,12,12,11,13),range(3))
    paths=[root/("pass_"+str(k)) for k in range(5)]
    for index,(credited,missing) in enumerate([(10,8),(14,4),(17,1),(18,0),(21,1)]):
        paths[index].mkdir()
        save(paths[index]/"result.json",dict(source_readback=dict(valid=True),
             score=dict(retention=dict(credited_pixels=credited,remaining_original_tray_pixels=missing))))
    def advance(n,current):
        assert paths[n-1]==current
        return paths[n],paths[n],"increase",None
    from global_closeup_mode import combine_mains
    def union(parent,dest):
        if parent.name.endswith("_2"):return parent,dict(joined=0)
        dest.mkdir()
        save(dest/"result.json",dict(parent=str(parent)))
        return dest,dict(joined=2)
    last,history=combine_mains(paths[0],root,union,True)
    assert last==root/"large_joins_2" and history["joined"]==4 and len(history["passes"])==3
    try:combine_mains(paths[0],root,lambda p,d:(p,dict(joined=1)),True)
    except ValueError:pass
    else:raise AssertionError("Changed join count without a new group")
    selected,_,steps=recovery_sequence(paths[0],2,advance)
    assert selected==paths[2] and [r["additional_credit"] for r in steps]==[4,3]
    selected,reason,steps=recovery_sequence(paths[0],6,advance)
    assert reason=="complete recovery" and selected==paths[3] and len(steps)==3
    def stop(n,current):
        assert n<=2
        return advance(n,current) if n==1 else (paths[2],current,"no gain",None)
    selected,reason,steps=recovery_sequence(paths[0],6,stop)
    assert selected==paths[1] and reason=="no gain" and steps[-1]["additional_credit"]==0
    def regular(n,current,include_small):
        assert include_small==(n==2)
        return advance(n,current)
    selected,_,steps=recovery_sequence(paths[0],2,regular,small_last=True)
    assert selected==paths[2] and [s["small_pieces"] for s in steps]==[False,True]
    def finish_after_stall(n,current,include_small):
        if n<3:
            assert not include_small
            return stop(n,current)
        assert n==3 and include_small and current==paths[1]
        return paths[3],paths[3],"increase",None
    selected,reason,steps=recovery_sequence(paths[0],6,finish_after_stall,small_last=True)
    assert selected==paths[3] and reason=="complete recovery"
    assert [s["additional_credit"] for s in steps]==[4,0,4]
    assert [s["small_pieces"] for s in steps]==[False,False,True]
    def end_with_replay(n,current,include_small,rebuild=False):
        assert rebuild==include_small==(n==2)
        return advance(n,current)
    chosen,_,steps=recovery_sequence(paths[0],2,end_with_replay,small_last=True,replay_last=True)
    assert chosen==paths[2] and [s["reordered"] for s in steps]==[False,True]
    def replay_after_stall(n,current,rebuild=False):
        if n<=2:
            assert not rebuild
            return stop(n,current)
        assert n==3 and current==paths[1] and rebuild
        return paths[3],current,"no gain",None
    chosen,reason,steps=recovery_sequence(paths[0],6,replay_after_stall,replay_last=True)
    assert chosen==paths[1] and reason=="no gain" and [s["reordered"] for s in steps]==[False,False,True]
    # A full schedule is also meaningful before any successful cuts.
    def all_after_stall(n,current,rebuild=False):
        assert current==paths[0] and rebuild==(n==2)
        return paths[n],current,"no gain",None
    chosen,_,steps=recovery_sequence(paths[0],3,all_after_stall,all_joins=True)
    assert chosen==paths[0] and [s["reordered"] for s in steps]==[False,True]
    def immediately(n,current,rebuild=False):
        assert n==1 and current==paths[0] and rebuild
        return advance(n,current)
    chosen,_,steps=recovery_sequence(paths[0],1,immediately,all_joins=True)
    assert chosen==paths[1] and steps[0]["reordered"]
    def each(n,current,rebuild=False):
        assert rebuild and current==paths[n-1]
        return advance(n,current)
    chosen,_,steps=recovery_sequence(paths[0],4,each,schedule_each=True)
    assert chosen==paths[3] and len(steps)==3 and all(s["reordered"] for s in steps)
    def repeat_on_stall(n,current,rebuild=False,include_small=False):
        assert rebuild and include_small==(n==2) and n<=2
        return paths[n],current,"no gain",None
    chosen,_,steps=recovery_sequence(paths[0],5,repeat_on_stall,schedule_each=True)
    assert len(steps)==1 and chosen==paths[0]
    chosen,_,steps=recovery_sequence(paths[0],5,repeat_on_stall,schedule_each=True,small_last=True)
    assert len(steps)==2 and [s["small_pieces"] for s in steps]==[False,True]
    try:recovery_sequence(paths[0],2,advance,schedule_each=True,all_joins=True)
    except ValueError:pass
    else:raise AssertionError("Conflicting full schedules accepted")
    try:recovery_sequence(paths[0],2,advance,replay_last=True,all_joins=True)
    except ValueError:pass
    else:raise AssertionError("Conflicting scheduling modes accepted")
    # A failed first pass has no nomination. Do not replay the seed itself.
    chosen,_,steps=recovery_sequence(paths[0],4,lambda n,p:(paths[1],p,"no gain",None),replay_last=True)
    assert chosen==paths[0] and len(steps)==1 and not steps[0]["reordered"]
    try:recovery_sequence(paths[0],1,advance,replay_last=True)
    except ValueError:pass
    else:raise AssertionError("A single search cannot have a replay")
    for n,branch in ((1,paths[4]),(1,paths[0]),(0,paths[1]),(7,paths[1])):
        try:
            recovery_sequence(paths[0],n,lambda k,current:(branch,branch,"increase",None))
        except ValueError:
            continue
        raise AssertionError("Bad recovery pass or inconsistent gain accepted")


def check_replay_selection(root,exe):
    """Exercise driver handoffs independently of native search and the schedule solver."""
    from unittest.mock import patch
    from global_closeup import save, sha, storage, read
    from global_closeup_mode import finish_recovery

    seed=root/"replay"
    first,final=seed/"recovery",seed/"recovery_2"
    replay=seed/"recovery_schedule_2"
    atlas=first/"partition/assembly"
    census=atlas/"census"
    for p in (census,atlas/"validation",atlas/"result"):
        p.mkdir(parents=True)
    save(seed/"inputs.json",dict(charts=1))
    for path,n in ((seed,5),(first,7)):
        score=dict(retention=dict(credited_pixels=n,remaining_original_tray_pixels=10-n,
                                  tray_percent=10*(10-n)))
        audit=atlas/"validation/audit.json"
        save(audit,dict(out_of_band_faces=0))
        save(path/"result.json",dict(source_readback=True,retains_source=True,score=score,
             atlas=str(atlas),source=str(seed),validation=dict(counts=read(audit),sha256=sha(audit))))
    save(atlas/"score.json",score)
    save(atlas.parent/"source.json",{})
    for k in ("map.bin","joints.bin","result/global_surface.vmesh"):
        (atlas/k).write_bytes(b"test")
    bindings={f.relative_to(atlas.parent).as_posix():storage.identity(f.stat())
              for f in atlas.rglob("*") if f.is_file()}
    save(census/"run.json",dict(rc=0,sha256=sha(exe),inputs=sha(atlas.parent/"source.json"),
                                 export_bindings=bindings))
    save(census/"census.json",dict(charts=1))
    def rebuild(parent,nominated,out,binary,threads):
        assert (parent,nominated,out,binary,threads)==(seed,first,replay,exe,1)
        out.mkdir()
        save(out/"result.json",read(first/"result.json"))
        (out/"rounds.csv").write_bytes(b"test schedule")
    def extend(control,branch,*args,**kwargs):
        assert (control,branch)==(replay,final) and kwargs['small_pieces']
        branch.mkdir()
    def choose(parent,branch,*args,**kwargs):
        if branch==first:
            assert parent==seed and not kwargs["small_pieces"]
            return first,"increase"
        assert (parent,branch)==(replay,final) and kwargs["small_pieces"]
        return replay,"no gain"
    results=[]
    with patch("global_closeup_reschedule.run",side_effect=rebuild) as builder, \
         patch("global_closeup_reschedule.validate_schedule") as check, \
         patch("global_closeup_extend.extend",side_effect=extend) as fits, \
         patch("global_closeup_mode.select_recovery",side_effect=choose):
        for i in range(2):
            prepared=[]
            finish_recovery(seed,exe,1,passes=2,prepare=lambda k,p:prepared.append((k,p)),
                            refit_whole=True,small_last=True,replay_last=True)
            assert prepared==[(2,atlas.parent)]
            results.append(read(seed/"recovery.json"))
        builder.assert_called_once()
        fits.assert_called_once()
        check.assert_called_once_with(seed,first,replay,exe)
    assert results[0]==results[1] and results[0]["selected_campaign"]==str(first)
    tail=results[0]["passes"][-1]
    assert tail["reordered"] and tail["additional_credit"]==0
    assert tail["schedule"]["ledger"]==sha(replay/"rounds.csv") and tail["result"]==sha(first/"result.json")
    with patch("global_closeup_reschedule.validate_schedule") as check, \
         patch("global_closeup_mode.select_recovery",side_effect=choose):
        finish_recovery(seed,exe,1,passes=2,prepare=lambda k,p:None,
                        refit_whole=True,small_last=True,all_joins=True)
        check.assert_called_once_with(first,first,replay,exe,all_joins=True)


def check_recovery_selection(root, exe):
    from global_closeup import save, sha, storage, read
    from global_closeup_mode import finish_recovery

    # This tiny saved generation reached the end of a search. A clean
    # zero-landing receipt is required before the previous page can win.
    parent=root/"retained"
    branch=parent/"recovery"
    atlas=parent/"cut_1/assembly"
    census=atlas/"census"
    for folder in (census,atlas/"result",atlas/"validation",branch/"partition"):
        folder.mkdir(parents=True)
    audit=atlas/"validation/audit.json"
    save(audit,dict(out_of_band_faces=0,incident=0,remaining_conflicts=0))
    save(atlas.parent/"source.json",{})
    for item in ("map.bin","joints.bin","result/global_surface.vmesh"):
        (atlas/item).write_bytes(b"original")
    score=dict(cuts=dict(rollback_required=0),retention=dict(credited_pixels=8,
               remaining_original_tray_pixels=2,tray_percent=1.25))
    save(atlas/"score.json",score)
    save(parent/"inputs.json",dict(charts=5))
    save(parent/"result.json",dict(source=str(parent),atlas=str(atlas),score=score,retains_source=True,
         validation=dict(counts=read(audit),sha256=sha(audit)),source_readback=dict(source_faces_once=True,
         source_world_positions_exact=True,vertex_provenance_exact=True,score_sha256=sha(atlas/"score.json"))))
    binary=sha(exe)
    source=sha(parent/"result.json")
    save(branch/"campaign.json",dict(binary=binary,control=str(parent),islands=True,count_groups=True,
         old_score=sha(atlas/"score.json"),old_result=source,supplement=None,
         placement=sha(atlas/"map.bin"),seams=sha(atlas/"joints.bin")))
    save(census/"census.json",dict(charts=5))
    bindings={f.relative_to(atlas.parent).as_posix():storage.identity(f.stat())
              for f in atlas.rglob("*") if f.is_file() and f.parent!=census}
    save(census/"run.json",dict(rc=0,sha256=binary,inputs=sha(atlas.parent/"source.json"),export_bindings=bindings))
    def rejected(radius=None,**options):
        try:
            finish_recovery(parent,exe,1,radius,**options)
        except (ValueError,FileNotFoundError):
            return
        raise AssertionError("Incomplete or stale recovery accepted")
    rejected()
    assert not (parent/"recovery.json").exists()
    marker=branch/"partition/no_landings.json"
    save(marker,dict(attachments=0,offers=4))
    save(branch/"unchanged.json",dict(reason="no disjoint additions",evidence="partition/no_landings.json",
                                     sha256=sha(marker),parent=source))
    rejected(fit_joints=True)
    rejected(refit_whole=True)
    rejected(small_pieces=True)
    finish_recovery(parent,exe,1)
    result=read(parent/"recovery.json")
    assert result["additional_credit"]==0 and result["selected_campaign"]==str(parent)
    # A plain seed without a face-preserving partition cannot supply
    # qualifying joins. Preserve the current atlas and census on resume.
    finish_recovery(parent,exe,1,join_large=True)
    retained=read(parent/"recovery.json")
    assert retained['large_joins']['joined']==0 and retained['selected_campaign']==str(parent)
    assert not (parent/'large_joins').exists()
    assert source==sha(parent/"result.json")
    # A stalled whole search gets exactly one fresh attempt on its original
    # parent. Reuse the already checked boundary and test resuming both jobs.
    initial=read(branch/"campaign.json")
    settings=dict(initial,trim_seams=True,fit_joints=True,refit_whole=True)
    save(branch/"campaign.json",settings)
    late=parent/"recovery_2"
    shutil.copytree(branch,late)
    save(late/"campaign.json",dict(settings,small_pieces=True))
    def no_repeat(*args):
        raise AssertionError("Repeated the parent's boundary search")
    options=dict(passes=6,prepare=no_repeat,refit_whole=True,small_last=True)
    for _ in range(2):
        finish_recovery(parent,exe,1,**options)
        history=read(parent/"recovery.json")
        assert history["selected_campaign"]==str(parent)
        assert [s["small_pieces"] for s in history["passes"]]==[False,True]
    save(late/"campaign.json",settings)
    rejected(**options)
    rejected(**options,small_pieces=True)
    rejected(**options,pair_edges=True)
    rejected(**options,portion_support=True)
    rejected(**options,receiver_fits=True)
    rejected(**options,groups_first=True)
    save(branch/"campaign.json",initial)
    finish_recovery(parent,exe,1)
    assert result==read(parent/"recovery.json")
    # A previous search without evidence must never be silently reused for
    # an island scan. Even an otherwise valid empty result needs its receipt.
    rejected(24)
    survey=parent/"recovery_scan"
    survey.mkdir()
    receipt=dict(cmd=[str(exe),"rescan-corners","source",str(atlas),str(survey),"prob","raw","1","24"],
                 radius=24,corners=True,islands=True,binary=binary)
    save(survey/"rescan.json",receipt)
    rejected(24)
    receipt["cmd"][1]="rescan-island-corners"
    save(survey/"rescan.json",receipt)
    rejected(32)
    assert result==read(parent/"recovery.json")
    save(marker,dict(attachments=1,offers=4))
    rejected()
    save(marker,dict(attachments=0,offers=4))
    (atlas/"result/global_surface.vmesh").write_bytes(b"altered mesh")
    rejected()


def check_direct_blocks(tmp, with_groups=False):
    from global_closeup import sha,save
    from global_closeup_direct_rims import append_direct
    from global_closeup_metrics import MAP
    from global_closeup_seam_cuts import checked_blocks
    atlas=tmp/'parent/assembly'
    (atlas/'result').mkdir(parents=True)
    save(atlas.parent/'source.json',{})
    save(atlas/'score.json',{})
    (atlas/'joints.bin').write_bytes(b'')
    mapping=np.zeros(3,MAP)
    mapping['root']=[0,1,2]
    mapping.tofile(atlas/'map.bin')
    (atlas/'result/components.csv').write_text("component,qualified\n0,1\n1,0\n2,0\n")
    folder=tmp/'direct_test/partition'
    work=folder/'direct'
    targets=work/'targets'
    targets.mkdir(parents=True)
    job=dict(binary='engine',direct_limit=1)
    if with_groups:
        job['group_minimum']=150000
    save(folder.parent/'campaign.json',job)
    (work/'clearance.u8').write_bytes(bytes([6,6]))
    (targets/'pairs.csv').write_text("donor,anchor\n1,0\n")
    save(targets/'priority.json',dict(limit=1,score=sha(atlas/'score.json'),pairs=sha(targets/'pairs.csv'),
                                      clearance=sha(work/'clearance.u8'),receivers=1))
    for label in ('physical','guided'):
        save(work/(label+'.json'),dict(sha256='engine',rc=0,inputs=sha(atlas.parent/'source.json')))
    (work/'direct.csv').write_text("donor,anchor,fits\n1,0,1\n")
    def record(w,a=0,b=1):
        return struct.pack('<ii4dii3dQ',a,b,1,0,0,0,w,2,7,1,.5,2)+bytes(80)
    header='a,b,links,alternate\n'
    (folder/'pivots.csv').write_text(header+'0,1,2,0\n0,1,2,7\n')
    (work/'pivots.csv').write_text(header+'0,1,2,9\n')
    (folder/'pivots.bin').write_bytes(record(3)+record(-3))
    (work/'pivots.bin').write_bytes(record(4))
    files=[folder/'pivots.bin',work/'pivots.bin',atlas/'map.bin',targets/'pairs.csv']
    if with_groups:
        other=work/'groups'
        other.mkdir()
        (other/'pairs.csv').write_text('donor,anchor\n1,2\n2,1\n')
        (other/'direct.csv').write_text('donor,anchor,fits\n1,2,0\n2,1,1\n')
        (other/'pivots.csv').write_text(header+'1,2,2,10\n')
        (other/'pivots.bin').write_bytes(record(5,1,2))
        save(other/'groups.json',dict(sha256='engine',rc=0,inputs=sha(atlas.parent/'source.json')))
        save(other/'priority.json',dict(minimum=150000,score=sha(atlas/'score.json'),
             pairs=sha(other/'pairs.csv'),physical=sha(work/'clearance.u8'),directed=2))
        files.extend([other/'pairs.csv',other/'pivots.bin',other/'priority.json'])
    append_direct(folder,dict(receivers=1),'engine',atlas,1,job.get('group_minimum',0))
    result=list(checked_blocks(folder,atlas,True))
    assert [x[-1] for x in result]==[False,True,False]+([False] if with_groups else [])
    if with_groups:
        assert result[-1][:3]==(1,2,2)
        assert (folder/'pivots.bin').read_bytes()==record(3)+record(-3)+record(4)+record(5,1,2)
    for file in files:
        data=file.read_bytes()
        file.write_bytes(data[:-1]+bytes([data[-1]^1]))
        try:
            list(checked_blocks(folder,atlas,True))
        except (ValueError,RuntimeError,SystemExit):
            file.write_bytes(data)
            continue
        raise AssertionError('Changed guided input was accepted')
    try:
        list(checked_blocks(folder,atlas,False))
    except (ValueError,RuntimeError,SystemExit):
        return
    raise AssertionError('Deferred fit was accepted without size checks')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    check_reachability()
    from global_closeup_direct_rims import candidates
    edges=np.array([[0,1,0],[1,2,0],[3,4,1],[4,5,1],[5,6,2]])
    matches=np.zeros(5,dtype=[('edges','<i4',2)])
    matches['edges']=[[0,2],[0,3],[3,1],[1,4],[2,4]]
    # Shared edges, reverse records, inactive pairs and one obstructed link.
    status=np.array([6,6,4,6,6])
    active=np.array([True,False,False])
    assert candidates(active,edges,matches,status,active,5)[1].size==0
    eligible,support=candidates(active,edges,matches,status,active,4)
    assert eligible.tolist()==[[0,1]] and support.tolist()==[2]
    check_contact_targets()
    check_contact_yield()
    check_round_planning()
    check_all_joins()
    check_patch_edges()
    parser.add_argument("exe",type=Path)
    parser.add_argument("--through-refit",action="store_true")
    args=parser.parse_args()
    # Secondary observations of a single edge cannot manufacture support.
    from global_closeup_graph import support_bound
    pairs=np.array([[0,2],[2,0],[0,2],[1,2],[2,1]])
    probes=np.array([[1,2],[3,1],[1,2],[4,5],[6,7]])
    ids,counts=support_bound(3,pairs,probes)
    assert ids.tolist()==[[0,2],[1,2]] and counts.tolist()==[1,2]
    assert not len(support_bound(3,pairs[:0],probes[:0])[0])
    (ROOT/"selftest").mkdir(exist_ok=True)
    check_main_chain_report()
    with TemporaryDirectory(dir=ROOT/"selftest",prefix="global_closeup_recovery_") as tmp:
        check_direct_blocks(Path(tmp))
        check_direct_blocks(Path(tmp)/'paired',with_groups=True)
        check_round_sensitivity(Path(tmp))
        check_joint_fit_history(Path(tmp))
        check_recovery_passes(Path(tmp))
        check_recovery_selection(Path(tmp),args.exe.resolve())
        check_replay_selection(Path(tmp),args.exe.resolve())
        check_scan_comparison(Path(tmp))
        check_branch_log(Path(tmp))
        from global_closeup_rim_outcomes import outcomes
        donors={2:(111,'possible'),3:(177,'uv_overlap'),4:(18,'no_profile'),5:(3,'no_profile')}
        offers=[dict(anchor=1,donor=2,verdict='occupied'),dict(anchor=1,donor=2,verdict='no_link'),
                dict(anchor=0,donor=5,verdict='measured')]
        cuts=[dict(anchor=1,donor=3),dict(anchor=3,donor=4)]
        assert outcomes(donors,[False,True,False,False,False,False],offers,cuts)=={
            2:(111,'no_link'),3:(177,'transferred_directly'),4:(18,'transferred_via_other'),5:(3,'no_offer')}
        from global_closeup_seam_cuts import verify_portion
        raw=struct.pack("<40xii3dQ",-4,3,7.,2.,.9,3)+b"".join(struct.pack("<i36x",i) for i in range(3))
        cut=dict(proposal=9,donor=2,links=3,span=7,moved=49999,new_donor_pixels=50000)
        assert verify_portion(raw,cut,{0,1,2})["limit"]==50000
        for override,ids in [({"span":6.9},{0,1,2}),({"moved":50001},{0,1,2}),
                             ({"new_donor_pixels":50001},{0,1,2}),({"links":2},{0,1}),({},{0,1,8})]:
            try:
                verify_portion(raw,{**cut,**override},ids)
            except (ValueError,RuntimeError,SystemExit):
                continue
            raise AssertionError("unsupported deferred contour")
    runs=[]
    for threads in (1,4):
        with TemporaryDirectory(dir=ROOT/"selftest",prefix="global_closeup_") as tmp:
            runs.append(exercise(args.exe.resolve(),Path(tmp),threads,not args.through_refit))
    assert runs[0]==runs[1], "schedule-dependent output"
    print("global close-up synthetic test passed. One and four workers agree.")


if __name__=="__main__":
    main()
