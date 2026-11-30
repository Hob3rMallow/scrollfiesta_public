"""Checkpoint-owned ink veto: a learned model may remove ink, never add it."""
import math
import torch
from torch import nn

MODEL_TYPE='vesuvius_ink_suppression_v1'
POSITIONED_MODEL_TYPE='vesuvius_ink_suppression_target_depth_v2'


def bounded_logits(base,veto,odds_scale):
    """p = p_base * sigmoid(logit(p_veto) + log(odds_scale))."""
    if not math.isfinite(odds_scale) or odds_scale<=0:
        raise ValueError('Suppression odds scale must be finite and positive')
    p=base.float().sigmoid()*(veto.float()+math.log(odds_scale)).sigmoid()
    return torch.logit(p.clamp(min=torch.finfo(p.dtype).tiny,max=1-torch.finfo(p.dtype).eps))


class Suppression(nn.Module):
    def __init__(self,base,veto,odds_scale):
        super().__init__();self.base=base;self.veto=veto;self.odds_scale=odds_scale
        if hasattr(base,'ink_depth_position'):
            raise ValueError('Suppression requires an ordinary frozen base')
        if hasattr(veto,'ink_depth_position'):
            import ink_depth_position as DP
            DP.bind(self,DP.contract(veto))
        if getattr(base,'surface_band',None) is not None or getattr(veto,'surface_band',None) is not None:
            raise ValueError('Suppression members must share the ordinary sheet-masked input, without a separate normal band')
        if getattr(base,'ink_patch',128)!=getattr(veto,'ink_patch',128):
            raise ValueError('Suppression readers require the same patch geometry')
        self.base.requires_grad_(False);self.base.eval()
        self.turn_mask=veto.turn_mask;self.sheet_colour_mask=veto.sheet_colour_mask
        self.ink_patch=getattr(base,'ink_patch',128)

    @property
    def model(self):return self

    def train(self,mode=True):
        super().train(mode);self.base.eval();return self

    def forward(self,x):
        if hasattr(self,'ink_depth_position'):
            if x.ndim!=5 or x.shape[1]!=2:raise ValueError('Positioned suppression requires intensity and target-depth coordinates')
            original=x[:,:1].contiguous()
        else:original=x
        return bounded_logits(self.base(original),self.veto(x),self.odds_scale)


def config(base,veto,odds_scale):
    if base.get('model_type') in (MODEL_TYPE,POSITIONED_MODEL_TYPE) or veto.get('model_type') in (MODEL_TYPE,POSITIONED_MODEL_TYPE):
        raise ValueError('Nested suppression models are not supported')
    positioned=bool(veto.get('target_depth_position'))
    if positioned:
        import ink_depth_position as DP
        if DP.model_type(veto['target_depth_position'])!=veto.get('model_type'):
            raise ValueError('Veto depth family and coordinate contract disagree')
    return dict(base,model_type=POSITIONED_MODEL_TYPE if positioned else MODEL_TYPE,base_config=base,veto_config=veto,
                ink_suppression=dict(version=2 if positioned else 1,odds_scale=float(odds_scale)))


def load(payload,checkpoint,device,loader):
    cfg=payload['config'];spec=cfg['ink_suppression']
    expected=2 if cfg.get('model_type')==POSITIONED_MODEL_TYPE else 1
    if set(spec)!= {'version','odds_scale'} or spec['version']!=expected:
        raise ValueError('Unknown ink suppression contract')
    if bool(cfg['veto_config'].get('target_depth_position'))!=(expected==2):
        raise ValueError('Suppression family would hide the depth-coordinate contract')
    parts=[]
    for key in ('base','veto'):
        prefix=key+'.model.'
        state={k[len(prefix):]:v for k,v in payload['model'].items() if k.startswith(prefix)}
        if not state:raise ValueError('Missing suppression reader weights')
        sub=dict(model=state,config=cfg[key+'_config'],turn_mask=payload['turn_mask'],
                 sheet_colour_mask=payload.get('sheet_colour_mask'))
        parts.append(loader(sub,checkpoint,device)[0])
    net=Suppression(*parts,spec['odds_scale'])
    net.load_state_dict(payload['model'],strict=True);net.eval()
    # Validate the scalar on load, before the first complete strip is inferred.
    bounded_logits(torch.tensor(0.),torch.tensor(0.),net.odds_scale)
    return net,payload,dict(family=cfg['model_type'],state_key='model',unexpected_keys=0)


def selftest():
    torch.manual_seed(4)
    base=torch.linspace(-100,100,1001);veto=torch.randn(1001)*20
    for k in (3.,5.,9.,19.):
        out=bounded_logits(base,veto,k).sigmoid()
        assert torch.isfinite(out).all() and (out-base.sigmoid()).max()<1e-7
        assert torch.all(out>=0)
    v=torch.tensor([0.,0.],requires_grad=True);b=torch.tensor([2.,2.])
    loss=torch.nn.functional.binary_cross_entropy_with_logits(bounded_logits(b,v,5.),torch.tensor([0.,1.]))
    loss.backward();assert v.grad[0]>0 and v.grad[1]<0
    import ink_depth_position as DP
    class Reader(nn.Module):
        def __init__(self,positioned=False):
            super().__init__();self.bias=nn.Parameter(torch.tensor(1.));self.turn_mask={};self.sheet_colour_mask={};self.ink_patch=128
            if positioned:DP.bind(self,dict(version=2,coordinate_scale=8.,offset_min=-10,offset_max=10,normalization='sqrt_depth',freeze=False))
        def forward(self,x):
            assert x.shape[1]==(2 if hasattr(self,'ink_depth_position') else 1)
            return x[:,:1].mean(2)+self.bias+(x[:,1:2].mean(2) if x.shape[1]==2 else 0.)
    original,correction=Reader(),Reader(True);net=Suppression(original,correction,1.)
    x=torch.randn(2,1,17,5,7);positioned=DP.add_coordinates(net,x,torch.tensor([6,10]))
    torch.testing.assert_close(net(positioned),bounded_logits(original(x),correction(positioned),1.))
    net.train();assert not original.training and correction.training
    net(positioned).sum().backward();assert original.bias.grad is None and correction.bias.grad is not None
    try:net(x)
    except ValueError:pass
    else:raise AssertionError('Positioned suppression accepted missing coordinates')
    print('Ink suppression: probability upper bound, extreme logits and supervised veto gradients pass')


if __name__=='__main__':selftest()
