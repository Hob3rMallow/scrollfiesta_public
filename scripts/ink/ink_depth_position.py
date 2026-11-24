"""Opt-in target-relative depth information for the local-3D/2D ink reader.

Version 1 retains the existing bounded affine conditioner. Version 2 preserves
the original attention/max features and adds a zero-initialized projection of
depth-resolved features. Both require coordinates after intensity normalization.
"""
import math
import torch
from torch import nn

MODEL_TYPE = 'vesuvius_unet_3d_stem_2d_target_depth_v1'
RESIDUAL_MODEL_TYPE = 'vesuvius_unet_3d_stem_2d_depth_residual_v1'
BACKBONE_TYPE = 'vesuvius_unet_3d_stem_2d'


def model_type(spec):
    return RESIDUAL_MODEL_TYPE if validate(spec)['version'] == 2 else MODEL_TYPE


def builder_config(config):
    """Only this runtime may translate the explicit positioned model family."""
    if config.get('model_type') not in (MODEL_TYPE, RESIDUAL_MODEL_TYPE):
        return config
    if model_type(config.get('target_depth_position')) != config['model_type']:
        raise ValueError('Depth model family and coordinate contract disagree')
    return dict(config, model_type=BACKBONE_TYPE)


def checkpoint_config(config):
    """An older reader must reject this family instead of ignoring extra weights."""
    if not config.get('target_depth_position'):
        if config.get('model_type') in (MODEL_TYPE, RESIDUAL_MODEL_TYPE):
            raise ValueError('Positioned checkpoint lacks its coordinate contract')
        return config
    family = model_type(config['target_depth_position'])
    if config.get('model_type') not in (BACKBONE_TYPE, family):
        raise ValueError('Unsupported depth-position backbone')
    return dict(config, model_type=family)


def validate(spec):
    if not isinstance(spec, dict) or spec.get('version') not in (1, 2):
        raise ValueError('Unsupported target-relative depth contract')
    version = spec['version']
    common = {'version', 'coordinate_scale', 'freeze'}
    keys = common | ({'modulation_limit'} if version == 1 else
                     {'offset_min', 'offset_max', 'normalization'})
    if set(spec) != keys:
        raise ValueError('Unexpected target-relative depth contract fields')
    if not math.isfinite(spec['coordinate_scale']) or spec['coordinate_scale'] <= 0:
        raise ValueError('coordinate_scale must be finite and positive')
    if not isinstance(spec['freeze'], bool):
        raise ValueError('Require an explicit freeze flag')
    if version == 1 and not 0 < spec['modulation_limit'] < 1:
        raise ValueError('Require bounded modulation and an explicit freeze flag')
    if version == 2 and (type(spec['offset_min']) is not int or type(spec['offset_max']) is not int
                         or spec['offset_min'] != -10 or spec['offset_max'] != 10
                         or spec['normalization'] != 'sqrt_depth'):
        raise ValueError('Residual depth bank requires offsets -10..10 and sqrt_depth normalization')
    return dict(spec)


def bind(wrapper, spec):
    if spec is not None:
        wrapper.ink_depth_position = validate(spec)
    return wrapper


def contract(model):
    return getattr(getattr(model, '_orig_mod', model), 'ink_depth_position', None)


def training_planes(depth, keep, offsets, reversed_samples):
    """Position of the retained surface after the trainer's crop then reversal."""
    if depth % 2 != 1 or keep % 2 != 1 or depth > keep:
        raise ValueError('Target-depth coordinates require odd centered windows')
    plane = keep//2 - (keep-depth)//2 - torch.as_tensor(offsets)
    reversed_samples = torch.as_tensor(reversed_samples, dtype=torch.bool)
    if plane.ndim != 1 or reversed_samples.shape != plane.shape:
        raise ValueError('Depth offsets and reversal flags must match the batch')
    plane = torch.where(reversed_samples, depth-1-plane, plane)
    if (plane < 0).any() or (plane >= depth).any():
        raise ValueError('Training crop excludes the target plane')
    return plane


def check_loaded_state(incompatible, config, parent_config=None):
    """Allow only the declared new zero parameters when starting from a parent."""
    spec = config.get('target_depth_position')
    parent_spec = (parent_config or {}).get('target_depth_position')
    allowed = new_parameter_names(spec) if spec and parent_config is not None and not parent_spec else set()
    missing = set(incompatible.missing_keys)
    unexpected = set(incompatible.unexpected_keys)
    if missing != allowed:
        if missing or allowed:
            raise RuntimeError(f'Depth model state mismatch: missing={sorted(missing)}, expected={sorted(allowed)}')
    if unexpected & all_new_parameter_names() or (spec and unexpected):
        raise RuntimeError(f'Unexpected depth model state: {sorted(unexpected)}')
    if spec and parent_spec:
        a, b = validate(spec), validate(parent_spec)
        a.pop('freeze')
        b.pop('freeze')
        if a != b:
            raise RuntimeError('Target-depth coordinate contract changed across checkpoints')


def add_coordinates(model, image, target_plane):
    """Append (local z - target z) / scale; intensity bytes are untouched."""
    spec = contract(model)
    if spec is None:
        return image
    if image.ndim != 5 or image.shape[1] != 1:
        raise ValueError('Depth coordinates require B,1,D,H,W normalized intensity')
    b, _, d, h, w = image.shape
    plane = torch.as_tensor(target_plane)
    if plane.ndim > 1 or plane.numel() not in (1, b):
        raise ValueError('Expected one target plane or one per sample')
    if not torch.isfinite(plane).all() or (plane < 0).any() or (plane >= d).any():
        raise ValueError('Target plane outside the input depth')
    if spec['version'] == 2:
        if (plane != plane.round()).any():
            raise ValueError('Residual depth bank requires integer target planes')
        if (-plane < spec['offset_min']).any() or (d-1-plane > spec['offset_max']).any():
            raise ValueError('Input exceeds the target-relative depth bank')
    plane = plane.to(device=image.device, dtype=image.dtype).reshape(-1,1,1,1,1)
    z = torch.arange(d, device=image.device, dtype=image.dtype)[None,None,:,None,None]
    coordinate = ((z-plane)/spec['coordinate_scale']).expand(b,1,d,h,w)
    return torch.cat([image, coordinate], dim=1)


class PositionedDepthFusion(nn.Module):
    def __init__(self, original, spec):
        super().__init__()
        self.spec = validate(spec)
        self.channels = original.channels
        # Preserve the original state-dict names and parameter objects.
        self.features = original.features
        self.attention_logits = original.attention_logits
        self.position = nn.Conv3d(2, 2*self.channels, kernel_size=1)
        self.position._skip_weight_init = True
        self.position.to(device=original.attention_logits.weight.device,
                         dtype=original.attention_logits.weight.dtype)
        nn.init.zeros_(self.position.weight)
        nn.init.zeros_(self.position.bias)
        if self.spec['freeze']:
            self.position.requires_grad_(False)

    @property
    def output_channels(self):
        return 2*self.channels

    def fuse_features(self, features, coordinate):
        if coordinate.shape != (len(features),1,features.shape[2],1,1):
            raise ValueError('Expected one target-relative coordinate per depth plane')
        basis = torch.cat([coordinate, coordinate.square()], dim=1)
        scale, shift = self.position(basis).tanh().chunk(2, dim=1)
        limit = self.spec['modulation_limit']
        features = features*(1+limit*scale.to(features.dtype))+limit*shift.to(features.dtype)
        # Condition BEFORE pooling: the max branch cannot bypass depth position.
        weights = torch.softmax(self.attention_logits(features).float(), dim=2)
        attention = (features*weights.to(features.dtype)).sum(dim=2)
        return torch.cat([attention,features.amax(dim=2)],dim=1)

    def forward(self, image):
        if image.ndim != 5 or image.shape[1] != 2:
            raise ValueError('Positioned stem requires intensity plus target-relative depth')
        return self.fuse_features(self.features(image[:,:1].contiguous()),image[:,1:2,:,:1,:1])


class RelativeDepthResidualFusion(nn.Module):
    """Keep all inherited pooled features and add a learnable depth projection.

    The parameter bank is indexed by (local z - target z), so different jitter
    windows use the same parameters for the same target-relative position.
    A grouped 1x1 convolution performs each sample's projection without padding
    every feature volume to the full 21-position bank.
    """
    def __init__(self, original, spec):
        super().__init__()
        self.spec = validate(spec)
        if self.spec['version'] != 2:
            raise ValueError('Residual fusion requires the version-2 contract')
        self.channels = original.channels
        self.bank_depth = spec['offset_max'] - spec['offset_min'] + 1
        self.features = original.features
        self.attention_logits = original.attention_logits
        self.residual = nn.Conv2d(self.channels*self.bank_depth, 2*self.channels, 1, bias=False)
        self.residual._skip_weight_init = True
        self.residual.to(device=original.attention_logits.weight.device,
                         dtype=original.attention_logits.weight.dtype)
        nn.init.zeros_(self.residual.weight)
        if spec['freeze']:
            self.residual.requires_grad_(False)

    @property
    def output_channels(self):
        return 2*self.channels

    def project(self, features, coordinate):
        b, c, d, h, w = features.shape
        if c != self.channels or coordinate.shape != (b,1,d,1,1):
            raise ValueError('Residual features and depth coordinates disagree')
        # add_coordinates checks integer target planes and supported offsets
        # before entering the compiled model. No clipping or fallback indices.
        index = (coordinate[:,0,:,0,0].float()*self.spec['coordinate_scale']).round().long()
        index = index - self.spec['offset_min']
        bank = self.residual.weight.reshape(2*c,c,self.bank_depth)[None].expand(b,-1,-1,-1)
        selected = bank.gather(3,index[:,None,None,:].expand(b,2*c,c,d))
        projected = torch.nn.functional.conv2d(
            features.reshape(1,b*c*d,h,w),
            selected.reshape(b*2*c,c*d,1,1), groups=b,
        ).reshape(b,2*c,h,w)
        return projected / math.sqrt(d)

    def fuse_features(self, features, coordinate):
        weights = torch.softmax(self.attention_logits(features).float(), dim=2)
        attention = (features*weights.to(features.dtype)).sum(dim=2)
        inherited = torch.cat([attention,features.amax(dim=2)],dim=1)
        return inherited + self.project(features, coordinate)

    def forward(self, image):
        if image.ndim != 5 or image.shape[1] != 2:
            raise ValueError('Residual stem requires intensity plus target-relative depth')
        return self.fuse_features(self.features(image[:,:1].contiguous()),image[:,1:2,:,:1,:1])


class Positioned3DStem2DUNet(nn.Module):
    def __init__(self, original, spec):
        super().__init__()
        self.network = original.network
        self.input_depth = original.input_depth
        fusion = RelativeDepthResidualFusion if spec['version'] == 2 else PositionedDepthFusion
        self.depth_fusion = fusion(original.depth_fusion, spec)

    @property
    def shared_encoder(self):
        return self.network.shared_encoder

    def forward(self, image):
        if image.ndim != 5 or image.shape[1] != 2 or image.shape[2] != self.input_depth:
            raise ValueError('Positioned reader input violates its channel/depth contract')
        return self.network(self.depth_fusion(image))


def install(backbone, config):
    spec = config.get('target_depth_position')
    if spec is None:
        if config.get('model_type') in (MODEL_TYPE, RESIDUAL_MODEL_TYPE):
            raise ValueError('Positioned model lacks its coordinate contract')
        return backbone
    if config.get('model_type') not in (BACKBONE_TYPE, model_type(spec)):
        raise ValueError('Depth conditioning requires the existing local-3D/2D reader')
    return Positioned3DStem2DUNet(backbone, validate(spec))


def new_parameter_names(spec=None):
    if spec is not None and validate(spec)['version'] == 2:
        return {'depth_fusion.residual.weight'}
    return {'depth_fusion.position.weight', 'depth_fusion.position.bias'}


def all_new_parameter_names():
    return new_parameter_names() | {'depth_fusion.residual.weight'}


def parameter_groups(net, weight_decay, kind, position_lr_scale):
    """Give new coordinates their own learning rate, preserving inherited SGD/AdamW decay."""
    if kind not in ('sgd','adamw') or not math.isfinite(position_lr_scale) or position_lr_scale <= 0:
        raise ValueError('Invalid positioned optimizer configuration')
    groups = {}
    for name, parameter in net.named_parameters():
        if not parameter.requires_grad:
            continue
        scale = position_lr_scale if name in all_new_parameter_names() else 1.
        decay = float(weight_decay) if kind == 'sgd' or parameter.ndim >= 2 else 0.
        groups.setdefault((scale,decay), []).append(parameter)
    return [dict(params=params, lr_scale=scale, weight_decay=decay)
            for (scale,decay),params in groups.items()]
