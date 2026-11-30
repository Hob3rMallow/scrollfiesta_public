"""Project a saved reading perimeter onto its accepted replacement, without resampling data."""
from pathlib import Path
import copy
import os
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
import tif_view as TV
import ink_refresh as I
import submission_area as SA
from workspace_lock import write_json_atomic as write


def pad_context(revised, padding, dest):
    """Extend only the empty image border; every native surface pixel is copied exactly."""
    import tifffile
    left,top,right,bottom=padding
    q=copy.deepcopy(revised);reg=I.read(q['surface_region'])
    h,w=reg['height'],reg['width'];shape=(h+top+bottom,w+left+right)
    seg=Path(q['source']['seg'])
    for axis in ('mask','x','y','z'):
        array=tifffile.imread(seg/f'{axis}.tif')
        padded=np.zeros(shape,array.dtype);padded[top:top+h,left:left+w]=array
        path=seg/f'{axis}.tif';temp=seg/f'{axis}.padding.tmp'
        tifffile.imwrite(temp,padded,bigtiff=axis!='mask');os.replace(temp,path)
        q['inputs'][str(path)]=I.sha(path)
        if axis=='mask':Image.fromarray(padded).save(q['display_valid'])
    reg.update(width=shape[1],height=shape[0])
    for f in reg['fragments']:
        f['crop']=[v+(left if i%2==0 else top) for i,v in enumerate(f['crop'])]
    write(q['surface_region'],reg)
    x,y,X,Y=q['canvas_bounds'];q['canvas_bounds']=[x-left,y-top,X+right,Y+bottom]
    return q


def fit_perimeter(uv, mapped, rectangle):
    """Use independent spatial samples to reject an inconsistent correspondence."""
    if len(uv) < 1000:
        raise ValueError('Too few source correspondences to transfer the saved perimeter')
    check = np.arange(len(uv)) % 17 == 0
    fit = RBFInterpolator(uv[~check], mapped[~check], neighbors=32, smoothing=4)
    error = np.linalg.norm(fit(uv[check]) - mapped[check], axis=1)
    if np.percentile(error, 99) > 8:
        raise ValueError('Saved selection correspondence is not locally consistent')
    fit = RBFInterpolator(uv, mapped, neighbors=32, smoothing=4)
    x, y, X, Y = rectangle
    corners = np.array([[x,y],[X,y],[X,Y],[x,Y]], float)
    perimeter = np.concatenate([a + (b-a)*np.linspace(0,1,32,endpoint=False)[:,None]
                                for a,b in zip(corners,np.roll(corners,-1,axis=0))])
    return fit(perimeter), error


def project(original, revised, saved, dest):
    """Keep the selected material; whole current fragments remain the outer holdout."""
    source, target = Path(original['source']['seg']), Path(revised['source']['seg'])
    sm = np.asarray(TV.open_view(source/'mask.tif')) > 0
    tm = np.asarray(TV.open_view(target/'mask.tif')) > 0
    tr, tc = np.nonzero(tm[::2,::2]); tr *= 2; tc *= 2
    xyz = np.column_stack([TV.open_view(target/f'{a}.tif')[tr,tc] for a in 'xyz'])
    tree = cKDTree(xyz)
    sr, sc = np.nonzero(sm[::16,::16]); sr *= 16; sc *= 16
    points = np.column_stack([TV.open_view(source/f'{a}.tif')[sr,sc] for a in 'xyz'])
    distance, nearest = tree.query(points, workers=4)
    good = distance < 4
    if not len(good) or good.mean() < .9:
        raise ValueError('Accepted replacement does not preserve enough of the saved source')
    uv = np.column_stack([sc[good],sr[good]]).astype(float)
    mapped = np.column_stack([tc[nearest[good]],tr[nearest[good]]]).astype(float)
    polygon, error = fit_perimeter(uv,mapped,original['rect_canvas'])
    h,w = tm.shape
    write(dest/'selection_transfer_diagnostic.json',dict(saved_candidate_id=saved['id'],target_shape=[h,w],
        projected_bounds=[float(polygon[:,0].min()),float(polygon[:,1].min()),float(polygon[:,0].max()),float(polygon[:,1].max())],
        accepted_fraction=float(good.mean()),xyz_distance_vox_percentiles=np.percentile(distance[good],[50,95,99,100]).tolist(),
        validation_uv_error_px_percentiles=np.percentile(error,[50,95,99,100]).tolist()))
    padding=[max(0,int(np.ceil(-polygon[:,0].min()))),max(0,int(np.ceil(-polygon[:,1].min()))),
             max(0,int(np.ceil(polygon[:,0].max()-w))),max(0,int(np.ceil(polygon[:,1].max()-h)))]
    if max(padding)>128:
        raise ValueError(f'Saved perimeter needs more than 128 pixels of empty border: {padding}')
    if any(padding):
        revised=pad_context(revised,padding,dest)
        polygon+=padding[:2];mapped+=padding[:2]
        tm=np.pad(tm,((padding[1],padding[3]),(padding[0],padding[2])))
        h,w=tm.shape
    rect = [int(np.floor(polygon[:,0].min())),int(np.floor(polygon[:,1].min())),
            int(np.ceil(polygon[:,0].max())),int(np.ceil(polygon[:,1].max()))]
    mask = SA.rasterize([polygon.tolist()],tm.shape)
    area = SA.polygon_area(polygon.tolist())*(saved['voxel_um']/10000)**2
    if not np.isfinite(area) or area<=0:
        raise ValueError('Transferred perimeter has invalid physical area')
    Image.fromarray(mask.astype(np.uint8)*255).save(dest/'claim_mask.png')
    np.savez_compressed(dest/'selection_mapping.npz',old_uv=uv,new_uv=mapped)
    record = dict(schema='saved-material-window-transfer-v1',saved_candidate_id=saved['id'],
        previous_rectangle=original['rect_canvas'],previous_image_area_cm2=saved['area_cm2'],
        polygon=polygon.tolist(),rect_canvas=rect,area_cm2=float(area),
        mask_pixels=int(mask.sum()),surface_pixels=int((mask&tm).sum()),
        correspondences=len(uv),accepted_fraction=float(good.mean()),matching_tolerance_vox=4,
        xyz_distance_vox_percentiles=np.percentile(distance[good],[50,95,99,100]).tolist(),
        validation_uv_error_px_percentiles=np.percentile(error,[50,95,99,100]).tolist(),
        empty_border_padding_px=padding,
        original_geometry=original['inputs'],revised_geometry=revised['inputs'],
        rule='Saved material perimeter projected onto its accepted replacement through world coordinates; no geometry, CT or probability resampling. Legacy rectangular reading regions keep their area, with no automatic prize-window crop.')
    write(dest/'selection_transfer.json',record)
    q = copy.deepcopy(revised)
    q.update(display_rect=saved['display_rect'],sheet_rects=saved['sheet_rects'],
             rect_canvas=rect,area_cm2=float(area),selection_transfer=record,
             selection_mask=str(dest/'claim_mask.png'),selection_mask_sha256=I.sha(dest/'claim_mask.png'),
             original_selection=copy.deepcopy(saved))
    q['additional_holdout_surfaces'] = [dict(source=copy.deepcopy(original['source']),
        inputs=copy.deepcopy(original['inputs']), reason='Complete original saved source before accepted replacement')]
    q['inputs'].update(original['inputs'])
    return q
