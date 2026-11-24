"""Carry a saved material window onto an explicitly selected revised surface.

Only image coordinates and selection masks are mapped here. Native geometry and
CT are copied unchanged. The original saved candidate remains the audit anchor.
"""
from pathlib import Path
import copy
import json
import os
import shutil
import sys
import numpy as np
from PIL import Image, ImageDraw
import tifffile
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/ink'))
sys.path.append(str(ROOT/'scripts'))
import tif_view as TV  # noqa: E402  -- packed (deflate) block exports since 2026-10-21
import ink_refresh as I
import submission_area as SA
from workspace_lock import write_json_atomic as write
Image.MAX_IMAGE_PIXELS = None


def map_window(config):
    cfg = I.read(config); spec = cfg['surface_revision']; out = ROOT/spec['mapping']
    out.mkdir(parents=True, exist_ok=True)
    old = ROOT/spec['previous_package']; g = I.read(old/'candidate1/candidate.json')
    source = old/'candidate1/source_tifxyz'; target = ROOT/spec['segment']
    vm = tifffile.imread(target/'mask.tif') > 0
    om = tifffile.imread(source/'mask.tif') > 0
    print('[orch] stage map saved material boundary through 3-D correspondences', flush=True)
    nr,nc=np.nonzero(vm[::2,::2]); nr*=2; nc*=2
    xyz=np.column_stack([TV.open_view(target/f'{a}.tif')[nr,nc] for a in 'xyz'])
    tree=cKDTree(xyz); del xyz
    rr,cc=np.nonzero(om[::16,::16]); rr*=16; cc*=16
    pts=np.column_stack([TV.open_view(source/f'{a}.tif')[rr,cc] for a in 'xyz'])
    distance, index=tree.query(pts, workers=int(os.environ.get('OMP_NUM_THREADS','8')))
    good=distance<2.5
    uv=np.column_stack([cc[good],rr[good]]).astype(float)
    mapped=np.column_stack([nc[index[good]],nr[index[good]]]).astype(float)
    if len(uv)<1000 or good.mean()<.9:
        raise ValueError('Insufficient shared surface for a trustworthy selection transfer')
    # A smooth local map interpolates the perimeter across existing papyrus holes.
    # Independent spatially distributed correspondences quantify its error.
    check=np.arange(len(uv))%17==0
    fit=RBFInterpolator(uv[~check],mapped[~check],neighbors=32,smoothing=4)
    error=np.linalg.norm(fit(uv[check])-mapped[check],axis=1)
    if np.percentile(error,99)>8:
        raise ValueError('Surface correspondence is not a locally consistent image transform')
    fit=RBFInterpolator(uv,mapped,neighbors=32,smoothing=4)
    x,y,X,Y=g['claim_rect_source']
    corners=np.array([[x,y],[X,y],[X,Y],[x,Y]],float)
    perimeter=np.concatenate([a+(b-a)*np.linspace(0,1,32,endpoint=False)[:,None]
                              for a,b in zip(corners,np.roll(corners,-1,axis=0))])
    polygon=fit(perimeter).tolist()
    area=SA.polygon_area(polygon)*(cfg['voxel_um']/10000)**2
    if not 0<area<=4: raise ValueError(f'Mapped window exceeds area cap: {area}')
    points=np.asarray(polygon)
    rect=[int(np.floor(points[:,0].min())),int(np.floor(points[:,1].min())),
          int(np.ceil(points[:,0].max())),int(np.ceil(points[:,1].max()))]
    if not(0<=rect[0]<rect[2]<=vm.shape[1] and 0<=rect[1]<rect[3]<=vm.shape[0]):
        raise ValueError('Mapped selection extends outside revised context')
    # Inverse map on a modest image lattice is also retained to carry bad-pixel
    # exclusions. It is never used to resample geometry or ink probabilities.
    iy=np.unique(np.r_[np.arange(0,vm.shape[0],16),vm.shape[0]-1])
    ix=np.unique(np.r_[np.arange(0,vm.shape[1],16),vm.shape[1]-1])
    gx,gy=np.meshgrid(ix,iy)
    inv=RBFInterpolator(mapped,uv,neighbors=32,smoothing=4)
    inverse=inv(np.column_stack([gx.ravel(),gy.ravel()])).reshape(*gx.shape,2)
    np.savez_compressed(out/'mapping.npz',old_uv=uv,new_uv=mapped,
                        inverse=inverse.astype(np.float32),inverse_x=ix,inverse_y=iy)
    mask=SA.rasterize([polygon],vm.shape)
    Image.fromarray(mask.astype(np.uint8)*255).save(out/'claim_mask.png')
    preview=Image.open(ROOT/spec['preview']).convert('RGB')
    ImageDraw.Draw(preview).line(polygon+[polygon[0]],fill=(30,215,225),width=10)
    preview.thumbnail((1900,1900));preview.save(out/'mapped_candidate.png')
    record=dict(schema='saved-material-window-transfer-v1',saved_candidate_id=g['candidate_id'],
        previous_package=str(old),previous_rectangle=g['claim_rect_source'],
        previous_image_area_cm2=g['claim_area_cm2'],polygon=polygon,rect_canvas=rect,
        area_cm2=area,mask_pixels=int(mask.sum()),surface_pixels=int((mask&vm).sum()),
        correspondences=len(uv),accepted_fraction=float(good.mean()),
        xyz_distance_vox_percentiles=np.percentile(distance[good],[50,95,99,100]).tolist(),
        validation_uv_error_px_percentiles=np.percentile(error,[50,95,99,100]).tolist(),
        rule='Same saved material window; 128 boundary samples transferred through shared 3-D surface. Local thin-plate interpolation spans holes; no geometry, CT or probability resampling.',
        original_geometry={str(source/f'{a}.tif'):I.sha(source/f'{a}.tif') for a in ('x','y','z','mask')},
        revised_geometry={str(target/f'{a}.tif'):I.sha(target/f'{a}.tif') for a in ('x','y','z','mask')})
    record['files']={str(out/n):I.sha(out/n) for n in ('mapping.npz','claim_mask.png')}
    write(out/'transfer.json',record)
    print(json.dumps({k:record[k] for k in ('rect_canvas','area_cm2','correspondences','accepted_fraction','validation_uv_error_px_percentiles')}),flush=True)


def apply_revision(cfg,q,dest):
    """Replace frozen display geometry, retaining current-canvas holdout boxes."""
    from scipy.interpolate import RegularGridInterpolator
    spec=cfg['surface_revision']; mapping=ROOT/spec['mapping']; transfer=I.read(mapping/'transfer.json')
    if transfer['saved_candidate_id']!=q['id']: raise ValueError('Wrong saved window')
    I.verify_artifacts(transfer['revised_geometry']); I.verify_artifacts(transfer['files'])
    prior=dest/'prior_surface'; shutil.move(str(dest/'surface'),str(prior))
    oldbad=np.asarray(Image.open(q['display_bad']))>0
    previous=I.read(Path(transfer['previous_package'])/'candidate1/candidate.json')
    if q['rect_canvas']!=previous['claim_rect_source']:
        raise ValueError('Saved candidate moved since the previous submission')
    target=ROOT/spec['segment']; seg=dest/'surface';seg.mkdir()
    for name in ('x.tif','y.tif','z.tif','mask.tif','meta.json'):shutil.copy2(target/name,seg/name)
    valid=tifffile.imread(seg/'mask.tif')>0; h,w=valid.shape
    bad=np.zeros(valid.shape,bool)
    if oldbad.any():
        from scipy.ndimage import map_coordinates, binary_dilation
        with np.load(mapping/'mapping.npz') as z:
            inv=RegularGridInterpolator((z['inverse_y'],z['inverse_x']),z['inverse'])
        expanded=binary_dilation(oldbad,iterations=2)
        for y in range(0,h,128):
            gy,gx=np.mgrid[y:min(y+128,h),:w]
            uv=inv(np.column_stack([gy.ravel(),gx.ravel()]))
            bad[y:y+len(gy)]=map_coordinates(expanded.astype(np.uint8),[uv[:,1],uv[:,0]],order=0,mode='constant').reshape(gy.shape)>0
    bad &=valid
    Image.fromarray(valid.astype(np.uint8)*255).save(dest/'valid.png')
    Image.fromarray(bad.astype(np.uint8)*255).save(dest/'bad.png')
    reg=I.read(dest/'region.json')
    write(dest/'prior_region.json',reg)
    reg.update(width=w,height=h,zarr=str(ROOT/spec['layers']),view=dict(rotate=0,pieces=[]),
               fragments=[dict(piece=-1,crop=[0,0,w,h],source=[0,0,w,h],closeup=spec['closeup'])],
               surface_px=int(valid.sum()),closeups=[spec['closeup']],path=str(dest))
    reg.pop('layers_report',None)
    write(dest/'region.json',reg)
    shutil.copy2(mapping/'claim_mask.png',dest/'claim_mask.png')
    write(dest/'selection_transfer.json',transfer)
    q.update(prior_closeup=q['closeup'],closeup=spec['closeup'],source=dict(seg=str(seg)),
             rect_canvas=transfer['rect_canvas'],area_cm2=transfer['area_cm2'],
             selection_transfer=transfer,selection_mask=str(dest/'claim_mask.png'),
             selection_mask_sha256=I.sha(dest/'claim_mask.png'),surface_revision=spec,
             geometry_agreement=dict(all_displayed_points_match=True,pixels=int(valid.sum()),
                                     rule='Exact native aligned export chosen by user; no resampling'),
             display_bad_sha256=I.sha(dest/'bad.png'),
             inputs={str(seg/f'{a}.tif'):I.sha(seg/f'{a}.tif') for a in ('mask','x','y','z')})
    return q


if __name__=='__main__':
    if not os.environ.get('ORCH_JOB_ID'):raise RuntimeError('Run mapping through orchestrator')
    map_window(Path(sys.argv[1]))
