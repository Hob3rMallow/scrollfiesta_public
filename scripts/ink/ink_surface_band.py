"""An explicit mesh-normal input band, applied before profile masking and normalization."""
import numpy as np
MODEL_TYPE='vesuvius_ink_surface_band_v1'
BACKBONE='vesuvius_unet_3d_stem_2d'


def validate(spec):
    if not isinstance(spec,dict) or set(spec)!={'version','radius_vox'} or spec['version']!=1:
        raise ValueError('Unknown mesh-normal band contract')
    if type(spec['radius_vox']) is not int or not 1<=spec['radius_vox']<=8:
        raise ValueError('Mesh-normal radius must be an integer in 1..8 voxels')
    return dict(spec)


def config(original,radius):
    if original['model_type']!=BACKBONE:raise ValueError('Band requires the ordinary 3D-stem reader')
    return dict(original,model_type=MODEL_TYPE,surface_band=validate(dict(version=1,radius_vox=radius)))


def builder_config(config):
    if config.get('model_type')!=MODEL_TYPE:return config
    validate(config['surface_band']);out=dict(config,model_type=BACKBONE);out.pop('surface_band')
    return out


def bind(model,config):
    if config.get('model_type')==MODEL_TYPE:model.surface_band=validate(config['surface_band'])
    return model


def cuts(spec,shape,cut_in=None,cut_out=None):
    radius=validate(spec)['radius_vox'];limit=float(radius+1)
    ci=np.full(shape,limit,np.float32);co=np.full(shape,-limit,np.float32)
    if cut_in is not None:ci=np.minimum(ci,np.where(np.isfinite(cut_in),cut_in,limit))
    if cut_out is not None:co=np.maximum(co,np.where(np.isfinite(cut_out),cut_out,-limit))
    return dict(cut_in=ci,cut_out=co)


def selftest():
    import turnmask as T
    from types import SimpleNamespace
    import readerv2_annotate as A
    rng=np.random.default_rng(1);a=rng.integers(20,230,(21,25,37),dtype=np.uint8);a[:,0]=0
    spec=dict(version=1,radius_vox=2);params=dict(T.resolve(),NOISE_KIND='hash');origin=(101,207)
    def mask(x,o):return T.turn_mask_rows(x,10,params=params,origin=o,**cuts(spec,x.shape[1:]))
    expected=mask(a,origin);changed=a.copy();changed[:8]=1;changed[13:]=255;changed[:,0]=0
    assert np.array_equal(expected,mask(changed,origin)), 'Out-of-band signal leaked into the fill or normalization input'
    tiles=np.concatenate([mask(a[:,:,:15],origin),mask(a[:,:,15:],(origin[0],origin[1]+15))],2)
    assert np.array_equal(expected,tiles), 'Band depends on block boundaries'
    assert not expected[:,0].any()
    ci=np.full((25,37),2.,np.float32);co=np.full((25,37),np.nan,np.float32)
    merged=cuts(spec,ci.shape,ci,co);assert (merged['cut_in']==2).all() and (merged['cut_out']==-3).all()
    tm=T.declaration(params);model=SimpleNamespace(surface_band=spec,turn_mask=tm,sheet_colour_mask=None)
    vol=SimpleNamespace(turn_masked=True)
    try:A.turn_conditioned(model,vol,expected,origin)
    except ValueError:pass
    else:raise AssertionError('Wrong premasked cache accepted')
    vol.surface_band=spec
    assert A.turn_conditioned(model,vol,expected,origin) is expected
    print('Surface band: foreign-signal invariance, blocking invariance, background, tighter ownership and cache-contract rejection pass')


if __name__=='__main__':selftest()
