"""Add norm-free whole-patch context to a spatial sheet-depth correction."""
import torch
from torch import nn
import ink_depth_position as DP
import ink_patch_veto as PV
import ink_suppression as S

MODEL_TYPE='vesuvius_spatial_patch_depth_veto_v1'


def config(spatial,hidden=32):
    if spatial.get('model_type')!=S.POSITIONED_MODEL_TYPE:raise ValueError('Spatial patch correction needs the positioned spatial parent')
    return dict(spatial,model_type=MODEL_TYPE,spatial_config=spatial,
        patch_conditioner=dict(version=1,hidden=hidden,statistics='mean_rms_presence',combination='add_retention_logits'))


class SpatialPatchVeto(nn.Module):
    def __init__(self,spatial,hidden=32):
        super().__init__();self.spatial=spatial;self.spatial.requires_grad_(False);self.spatial.eval()
        spec=DP.contract(spatial)
        if spec is None or spec['version']!=2 or spec['coordinate_scale']!=8.:raise ValueError('Unexpected spatial depth coordinates')
        self.channels=spatial.base.model.depth_fusion.channels
        self.project=nn.Linear(2*self.channels*21+21,hidden)
        self.head=nn.Linear(hidden,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.turn_mask=spatial.turn_mask;self.sheet_colour_mask=spatial.sheet_colour_mask;self.ink_patch=spatial.ink_patch
        DP.bind(self,spec)

    @property
    def model(self):return self

    @property
    def base(self):return self.spatial.base

    def train(self,mode=True):
        super().train(mode);self.spatial.eval();return self

    def correction(self,features,coordinate):
        descriptor=PV.PatchVeto.descriptor(self,features,coordinate)
        return self.head(torch.nn.functional.gelu(self.project(descriptor)))[:,:,None,None]

    def forward(self,image):
        if image.ndim!=5 or image.shape[1]!=2:raise ValueError('Spatial patch correction requires CT plus target offsets')
        with torch.no_grad():
            ct=image[:,:1].contiguous();original=self.base(ct);features=self.base.model.depth_fusion.features(ct)
        local=self.spatial.veto(image)
        return S.bounded_logits(original,local+self.correction(features,image[:,1:2,:,:1,:1]),self.spatial.odds_scale)


def load(payload,checkpoint,device,loader):
    cfg=payload['config'];spec=cfg['patch_conditioner']
    if set(spec)!={'version','hidden','statistics','combination'} or spec['version']!=1 or spec['statistics']!='mean_rms_presence' or spec['combination']!='add_retention_logits':raise ValueError('Unknown spatial patch contract')
    if type(spec['hidden']) is not int or not 1<=spec['hidden']<=256 or cfg['spatial_config'].get('model_type')!=S.POSITIONED_MODEL_TYPE:raise ValueError('Invalid spatial patch parent or width')
    state={k[len('spatial.'):]:v for k,v in payload['model'].items() if k.startswith('spatial.')}
    parent=dict(model=state,config=cfg['spatial_config'],turn_mask=payload['turn_mask'],sheet_colour_mask=payload.get('sheet_colour_mask'))
    spatial,_,_=loader(parent,checkpoint,device);net=SpatialPatchVeto(spatial,spec['hidden']).to(device)
    net.load_state_dict(payload['model'],strict=True);net.eval()
    return net,payload,dict(family=MODEL_TYPE,state_key='model',unexpected_keys=0)


def selftest():
    from types import SimpleNamespace
    class Base(nn.Module):
        def __init__(self):
            super().__init__();self.bias=nn.Parameter(torch.tensor(.3));self.depth_fusion=SimpleNamespace(channels=2,features=lambda x:torch.cat([x,x.square()],1))
            self.turn_mask={};self.sheet_colour_mask={};self.ink_patch=128
        @property
        def model(self):return self
        def forward(self,x):return x.mean(2)+self.bias
    class Veto(Base):
        def __init__(self):super().__init__();DP.bind(self,PV.POSITION)
        def forward(self,x):return x[:,:1].mean(2)+self.bias
    torch.manual_seed(42);spatial=S.Suppression(Base(),Veto(),1.);net=SpatialPatchVeto(spatial,4)
    x=DP.add_coordinates(net,torch.randn(2,1,17,7,9),torch.tensor([6,10]))
    torch.testing.assert_close(net(x),spatial(x))
    with torch.no_grad():net.head.bias.fill_(-2.)
    assert (net(x).sigmoid()<=spatial(x).sigmoid()+1e-7).all()
    with torch.no_grad():net.head.bias.fill_(2.)
    assert (net(x).sigmoid()>=spatial(x).sigmoid()-1e-7).all()
    assert (net(x).sigmoid()<=net.base(x[:,:1]).sigmoid()+1e-7).all()
    torch.nn.functional.binary_cross_entropy_with_logits(net(x),torch.zeros_like(net(x))).backward()
    assert net.head.weight.grad.abs().sum()>0 and all(v.grad is None for v in spatial.parameters())
    net.train();assert not spatial.training and not net.base.training
    print('Spatial patch conditioner: exact parent initialization, bidirectional retention adjustment, original probability ceiling and frozen features PASS')


if __name__=='__main__':selftest()
