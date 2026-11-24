"""Sheet-relative patch retention without spatial instance normalization.

The frozen reader still supplies all pixel detail. A small classifier sees the
mean and RMS of its signed-depth stem features across the complete input patch.
One retention value per patch can reject broad false positives without learning
texture holes. Ordinary overlap/Hann inference blends the retained ink maps.
"""
import torch
from torch import nn
import ink_depth_position as DP
from ink_depth_veto import POSITION, BACKBONE
from ink_suppression import bounded_logits

MODEL_TYPE='vesuvius_patch_depth_veto_v1'


def config(base,hidden=32):
    if base.get('model_type')!=BACKBONE:raise ValueError('Patch correction requires the ordinary original detector')
    return dict(base,model_type=MODEL_TYPE,base_config=base,
                patch_veto=dict(version=1,hidden=hidden,position=POSITION.copy(),statistics='mean_rms_presence'))


class PatchVeto(nn.Module):
    def __init__(self,base,hidden=32):
        super().__init__();self.base=base;self.base.requires_grad_(False);self.base.eval()
        if hasattr(base,'ink_depth_position') or getattr(base,'surface_band',None) is not None:raise ValueError('Unexpected patch parent input contract')
        self.channels=base.model.depth_fusion.channels
        self.project=nn.Linear(2*self.channels*21+21,hidden)
        self.head=nn.Linear(hidden,1);nn.init.zeros_(self.head.weight);nn.init.constant_(self.head.bias,4.)
        self.turn_mask=base.turn_mask;self.sheet_colour_mask=base.sheet_colour_mask;self.ink_patch=base.ink_patch
        DP.bind(self,POSITION)

    @property
    def model(self):return self

    def train(self,mode=True):
        super().train(mode);self.base.eval();return self

    def descriptor(self,features,coordinate):
        b,c,d,_,_=features.shape
        if c!=self.channels or coordinate.shape!=(b,1,d,1,1):raise ValueError('Patch depth coordinate mismatch')
        index=(coordinate[:,0,:,0,0].float()*POSITION['coordinate_scale']).round().long()-POSITION['offset_min']
        stats=torch.cat([features.float().mean((-2,-1)),features.float().square().mean((-2,-1)).clamp(min=1e-12).sqrt()],1)
        bank=torch.zeros((b,2*c,21),device=features.device,dtype=stats.dtype)
        bank.scatter_(2,index[:,None].expand(b,2*c,d),stats)
        present=torch.zeros((b,21),device=features.device,dtype=stats.dtype).scatter_(1,index,1.)
        return torch.cat([bank.flatten(1),present],1)

    def retention_logits(self,features,coordinate):
        return self.head(torch.nn.functional.gelu(self.project(self.descriptor(features,coordinate))))[:,:,None,None]

    def forward(self,image):
        if image.ndim!=5 or image.shape[1]!=2:raise ValueError('Patch correction requires CT plus physical target offsets')
        with torch.no_grad():
            ct=image[:,:1].contiguous();original=self.base(ct);features=self.base.model.depth_fusion.features(ct)
        return bounded_logits(original,self.retention_logits(features,image[:,1:2,:,:1,:1]),1.)


def load(payload,checkpoint,device,loader):
    cfg=payload['config'];spec=cfg['patch_veto']
    if set(spec)!={'version','hidden','position','statistics'} or spec['version']!=1 or spec['position']!=POSITION or spec['statistics']!='mean_rms_presence':raise ValueError('Unknown patch retention contract')
    if type(spec['hidden']) is not int or not 1<=spec['hidden']<=256 or cfg['base_config'].get('model_type')!=BACKBONE:raise ValueError('Invalid patch retention geometry or parent')
    state={k[len('base.model.'):]:v for k,v in payload['model'].items() if k.startswith('base.model.')}
    parent=dict(model=state,config=cfg['base_config'],turn_mask=payload['turn_mask'],sheet_colour_mask=payload.get('sheet_colour_mask'))
    base,_,_=loader(parent,checkpoint,device);net=PatchVeto(base,spec['hidden']).to(device)
    net.load_state_dict(payload['model'],strict=True);net.eval()
    return net,payload,dict(family=MODEL_TYPE,state_key='model',unexpected_keys=0)


def selftest():
    from types import SimpleNamespace
    class Base(nn.Module):
        def __init__(self):
            super().__init__();self.gain=nn.Parameter(torch.tensor(1.));self.depth_fusion=SimpleNamespace(channels=2,features=lambda x:torch.cat([x,x.square()],1))
            self.turn_mask={};self.sheet_colour_mask={};self.ink_patch=128
        @property
        def model(self):return self
        def forward(self,x):return self.gain*x.mean(2)
    torch.manual_seed(42);net=PatchVeto(Base(),4);ct=torch.randn(2,1,17,7,9);x=DP.add_coordinates(net,ct,torch.tensor([6,10]))
    f=net.base.depth_fusion.features(ct);descriptor=net.descriptor(f,x[:,1:2,:,:1,:1]);oracle=[]
    for n,plane in enumerate([6,10]):
        bank=torch.zeros(4,21);presence=torch.zeros(21)
        for z in range(17):
            slot=z-plane+10;bank[:2,slot]=f[n,:,z].mean((-2,-1));bank[2:,slot]=f[n,:,z].square().mean((-2,-1)).sqrt();presence[slot]=1
        oracle.append(torch.cat([bank.flatten(),presence]))
    torch.testing.assert_close(descriptor,torch.stack(oracle))
    torch.testing.assert_close(net.descriptor(f.flip(-1),x[:,1:2,:,:1,:1]),descriptor)
    torch.testing.assert_close(net(x).sigmoid(),net.base(ct).sigmoid()*torch.sigmoid(torch.tensor(4.)))
    with torch.no_grad():net.head.weight.fill_(.2)
    assert net.retention_logits(f,x[:,1:2,:,:1,:1]).shape==(2,1,1,1)
    torch.nn.functional.binary_cross_entropy_with_logits(net(x),torch.zeros_like(net.base(ct))).backward()
    assert net.project.weight.grad.abs().sum()>0 and net.base.gain.grad is None
    assert (net(x).sigmoid()<=net.base(ct).sigmoid()+1e-7).all()
    net.train();assert not net.base.training
    print('Patch retention: signed-depth descriptor oracle, XY invariance, constant retention, frozen base and probability ceiling PASS')


if __name__=='__main__':selftest()
