"""Checkpoint-owned XY context for the 17-layer ink readers.

Legacy checkpoints retain 128 px / half-overlap. Experimental inference overrides
live on the model instance, never on module globals shared by ensemble members.
"""
from __future__ import annotations

import copy
import math


def validate_patch(value):
    p = int(value)
    if p != value or p < 64 or p % 32:
        raise ValueError(f'ink patch must be an integer multiple of 32 >= 64, got {value!r}')
    return p


def config_patch(config):
    shape = config.get('crop_size', config.get('patch_size'))
    if shape is None:
        return validate_patch(config.get('patch', 128))
    if not isinstance(shape, (list, tuple)) or len(shape) != 3 or shape[0] != 17 or shape[1] != shape[2]:
        raise ValueError(f'ink context requires [17, P, P], got {shape!r}')
    return validate_patch(shape[1])


def bind(model, config):
    model.ink_patch = config_patch(config)
    return model


def geometry(model):
    p = validate_patch(getattr(model, 'ink_patch', 128))
    return p, p // 2


def norm_batch(patch, legacy=32):
    # torch.quantile has a 2**24 element limit; retain the old group at 128.
    n = max(1, min(int(legacy), int(legacy * 128 * 128 // (patch * patch))))
    return 2 ** int(math.log2(n))


def normalize(x, fn):
    """Per-sample normalization in quantile-safe groups, including fine-tuning."""
    import torch
    group = norm_batch(x.shape[-1])
    return fn(x) if len(x) <= group else torch.cat([fn(z) for z in x.split(group)])


def pad_block(block, height, width):
    import numpy as np
    if block.shape[-2:] == (height, width):
        return block
    if block.shape[-2] > height or block.shape[-1] > width:
        raise ValueError('context block exceeds its requested patch grid')
    return np.pad(block, ((0, 0), (0, height-block.shape[-2]), (0, width-block.shape[-1])))


def training_config(config, net, recipe):
    """Record the sampled crop and freeze the EXISTING network's stage layout.

Autoconfiguration at a larger crop must not add encoder stages on reload.
Build at the template geometry first, then serialize these resolved stages.
"""
    out = copy.deepcopy(config)
    patch = validate_patch(recipe['patch'])
    if int(recipe['depth']) != 17:
        raise ValueError('context continuation preserves the 17-layer depth contract')
    network = getattr(net, 'network', net)
    resolved = getattr(network, 'final_config', None)
    if resolved is None:
        if patch != config_patch(config):
            raise ValueError('cannot change crop without a resolved network architecture')
    else:
        mc = out.setdefault('model_config', {})
        for key in ('features_per_stage', 'n_blocks_per_stage', 'n_conv_per_stage_decoder',
                    'kernel_sizes', 'strides', 'pool_op_kernel_sizes'):
            mc[key] = copy.deepcopy(resolved[key])
    out['patch_size'] = out['crop_size'] = [17, patch, patch]
    out['batch_size'] = int(recipe['batch'])
    return out
