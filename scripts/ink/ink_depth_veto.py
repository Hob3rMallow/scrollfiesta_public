"""Bounded ink correction from frozen, sheet-relative 3D stem features.

The inherited detector pools depth before its2D head. This correction sees
each feature's signed offset from the physical target plane instead. It never
raises the inherited probability and never updates the inherited detector.
"""
import math
import torch
from torch import nn
import ink_depth_position as DP
from ink_suppression import bounded_logits

MODEL_TYPE='vesuvius_depth_profile_veto_v1'
BACKBONE='vesuvius_unet_3d_stem_2d'
POSITION=dict(version=2,coordinate_scale=8.,offset_min=-10,offset_max=10,normalization='sqrt_depth',freeze=True)


def config(base,hidden=32):
    if base.get('model_type')!=BACKBONE:raise ValueError('Depth-profile correction needs the ordinary frozen base')
    if type(hidden) is not int or hidden<1:raise ValueError('Invalid depth-profile width')
    return dict(base,model_type=MODEL_TYPE,base_config=base,depth_veto=dict(version=1,hidden=hidden,position=POSITION.copy()))


class DepthVeto(nn.Module):
    def __init__(self,base,hidden=32):
        super().__init__();self.base=base;self.base.requires_grad_(False);self.base.eval()
        if hasattr(base,'ink_depth_position') or getattr(base,'surface_band',None) is not None:raise ValueError('Unexpected parent input contract')
        self.channels=base.model.depth_fusion.channels;self.hidden=hidden
        self.project=nn.Conv2d(self.channels*21,hidden,1)
        self.head=nn.Conv2d(hidden,1,1);nn.init.zeros_(self.head.weight);nn.init.constant_(self.head.bias,4.)
        self.turn_mask=base.turn_mask;self.sheet_colour_mask=base.sheet_colour_mask;self.ink_patch=base.ink_patch
        DP.bind(self,POSITION)

    @property
    def model(self):return self

    def train(self,mode=True):
        super().train(mode);self.base.eval();return self

    def retention_logits(self,features,coordinate):
        b,c,d,h,w=features.shape
        if c!=self.channels or coordinate.shape!=(b,1,d,1,1):raise ValueError('Depth profile coordinate shape mismatch')
        offsets=(coordinate[:,0,:,0,0].float()*POSITION['coordinate_scale']).round().long()
        index=offsets-POSITION['offset_min']
        bank=self.project.weight.reshape(self.hidden,c,21)[None].expand(b,-1,-1,-1)
        selected=bank.gather(3,index[:,None,None,:].expand(b,self.hidden,c,d))
        projected=torch.nn.functional.conv2d(features.reshape(1,b*c*d,h,w),selected.reshape(b*self.hidden,c*d,1,1),groups=b)
        projected=projected.reshape(b,self.hidden,h,w)/math.sqrt(d)+self.project.bias[None,:,None,None]
        return self.head(torch.nn.functional.gelu(projected))

    def forward(self,image):
        if image.ndim!=5 or image.shape[1]!=2:raise ValueError('Depth-profile veto requires normalized CT plus physical target offsets')
        with torch.no_grad():
            original=self.base(image[:,:1].contiguous())
            features=self.base.model.depth_fusion.features(image[:,:1].contiguous())
        veto=self.retention_logits(features,image[:,1:2,:,:1,:1])
        return bounded_logits(original,veto,1.)


def load(payload,checkpoint,device,loader):
    cfg=payload['config'];spec=cfg['depth_veto']
    if set(spec)!= {'version','hidden','position'} or spec['version']!=1 or spec['position']!=POSITION:
        raise ValueError('Unknown depth-profile veto contract')
    if type(spec['hidden']) is not int or not 1<=spec['hidden']<=256:raise ValueError('Invalid depth-profile width')
    if cfg['base_config'].get('model_type')!=BACKBONE:raise ValueError('Wrong depth-profile parent')
    state={k[len('base.model.'):]:v for k,v in payload['model'].items() if k.startswith('base.model.')}
    parent=dict(model=state,config=cfg['base_config'],turn_mask=payload['turn_mask'],sheet_colour_mask=payload.get('sheet_colour_mask'))
    base,_,_=loader(parent,checkpoint,device);net=DepthVeto(base,spec['hidden']).to(device)
    net.load_state_dict(payload['model'],strict=True);net.eval()
    return net,payload,dict(family=MODEL_TYPE,state_key='model',unexpected_keys=0)


def selftest():
    from types import SimpleNamespace
    class Base(nn.Module):
        def __init__(self):
            super().__init__();self.depth_fusion=SimpleNamespace(channels=2,features=lambda x:torch.cat([x,x.square()],1))
            self.turn_mask={};self.sheet_colour_mask={};self.ink_patch=128
        @property
        def model(self):return self
        def forward(self,x):return x.mean(2)
    torch.manual_seed(3);net=DepthVeto(Base(),4)
    image=torch.randn(2,1,17,7,9);x=DP.add_coordinates(net,image,torch.tensor([6,10]));p=net(x).sigmoid();base=net.base(image).sigmoid()
    torch.testing.assert_close(p,base*torch.sigmoid(torch.tensor(4.)),rtol=1e-6,atol=1e-7)
    # Explicit bank projection is an independent oracle for window jitter.
    f=net.base.depth_fusion.features(image);co=x[:,1:2,:,:1,:1];actual=net.retention_logits(f,co)
    with torch.no_grad():net.head.weight.fill_(.2)
    actual=net.retention_logits(f,co);expected=[]
    for b in range(2):
        offsets=(co[b,0,:,0,0]*8).round().long()+10
        selected=net.project.weight.reshape(4,2,21)[:,:,offsets]
        projected=torch.einsum('hcz,czxy->hxy',selected,f[b])/math.sqrt(17)+net.project.bias[:,None,None]
        expected.append(net.head(torch.nn.functional.gelu(projected)[None])[0])
    torch.testing.assert_close(actual,torch.stack(expected),rtol=1e-5,atol=1e-6)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(net(x),torch.zeros_like(p));loss.backward()
    assert net.head.weight.grad.abs().sum()>0 and not any(v.grad is not None for v in net.base.parameters())
    assert (net(x).sigmoid()<=base+1e-7).all()
    net.train();assert not net.base.training
    print('Depth veto: identity retention, signed-offset bank oracle, frozen base, gradients and probability bound PASS')


if __name__=='__main__':selftest()
