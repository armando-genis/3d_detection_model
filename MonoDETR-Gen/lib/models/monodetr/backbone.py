# ------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------

"""
Backbone modules.
"""
from collections import OrderedDict
import os

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List

from utils.misc import NestedTensor, is_main_process

from .position_encoding import build_position_encoding


class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other models than torchvision.models.resnet[18,34,50,101]
    produce nans.
    """

    def __init__(self, n, eps=1e-5):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))
        self.eps = eps

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = self.eps
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


# -------------------------------------------------------------------------
# Original ResNet backbone (unchanged)
# -------------------------------------------------------------------------

class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module, train_backbone: bool, return_interm_layers: bool):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)
        if return_interm_layers:
            return_layers = {"layer2": "0", "layer3": "1", "layer4": "2"}
            self.strides = [8, 16, 32]
            self.num_channels = [512, 1024, 2048]
        else:
            return_layers = {'layer4': "0"}
            self.strides = [32]
            self.num_channels = [2048]
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)

    def forward(self, images):
        xs = self.body(images)
        out = {}
        for name, x in xs.items():
            m = torch.zeros(x.shape[0], x.shape[2], x.shape[3]).to(torch.bool).to(x.device)
            out[name] = NestedTensor(x, m)
        return out


class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""
    def __init__(self, name: str,
                 train_backbone: bool,
                 return_interm_layers: bool,
                 dilation: bool):
        norm_layer = FrozenBatchNorm2d
        backbone = getattr(torchvision.models, name)(
            replace_stride_with_dilation=[False, False, dilation],
            pretrained=is_main_process(), norm_layer=norm_layer)
        assert name not in ('resnet18', 'resnet34'), "number of channels are hard coded"
        super().__init__(backbone, train_backbone, return_interm_layers)
        if dilation:
            self.strides[-1] = self.strides[-1] // 2


# -------------------------------------------------------------------------
# EfficientNet backbone — supports B0, B1, B2
#
# All variants tap blocks 3, 5, 7 at strides 8 / 16 / 32.
# Verified output channels on your torchvision version:
#
#   variant   block3   block5   block7   params   GFLOPs
#   B0          40      112      320      5.3M      0.39
#   B1          40      112      320      7.8M      0.70   (deeper, same channels)
#   B2          48      120      352      9.1M      1.00
#
# No FPN needed — MonoDETR's input_proj Conv2d(1x1) already projects
# each level to hidden_dim (256), same as it does for ResNet.
#
# Switch variants by changing one line in monodetr.yaml:
#   backbone: 'efficientnet_b0'   # or efficientnet_b1 / efficientnet_b2
# -------------------------------------------------------------------------

# Per-variant config: torchvision builder name, feature channels, cached weights filename
_EFFNET_VARIANTS = {
    'efficientnet_b0': {
        'builder':  'efficientnet_b0',
        'channels': [40, 112, 320],
        'ckpt':     'efficientnet_b0_rwightman-7f5810bc.pth',
    },
    'efficientnet_b1': {
        'builder':  'efficientnet_b1',
        'channels': [40, 112, 320],
        'ckpt':     'efficientnet_b1_rwightman-533bc792.pth',
    },
    'efficientnet_b2': {
        'builder':  'efficientnet_b2',
        'channels': [48, 120, 352],
        'ckpt':     'efficientnet_b2_rwightman-c35c1473.pth',
    },
}


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet-B0 / B1 / B2 backbone for MonoDETR.

    Exposes the same interface as BackboneBase:
        .strides       -> [8, 16, 32]
        .num_channels  -> variant-specific (see _EFFNET_VARIANTS above)
        forward()      -> dict[str, NestedTensor]  keys '0', '1', '2'
    """

    _TAP_BLOCKS = {3: '0', 5: '1', 7: '2'}

    def __init__(self, variant: str, train_backbone: bool):
        super().__init__()

        assert variant in _EFFNET_VARIANTS, (
            f"Unknown EfficientNet variant '{variant}'. "
            f"Choose from: {list(_EFFNET_VARIANTS.keys())}"
        )

        vcfg = _EFFNET_VARIANTS[variant]
        self.strides      = [8, 16, 32]
        self.num_channels = vcfg['channels']

        # Build architecture without pretrained weights to avoid hash-check errors
        builder_fn = getattr(torchvision.models, vcfg['builder'])
        effnet = builder_fn(weights=None)

        # Load cached weights manually on main process only
        if is_main_process():
            ckpt_path = os.path.expanduser(
                f"~/.cache/torch/hub/checkpoints/{vcfg['ckpt']}"
            )
            if os.path.exists(ckpt_path):
                state_dict = torch.load(ckpt_path, map_location='cpu')
                effnet.load_state_dict(state_dict)
                print(f'[EfficientNetBackbone] {variant} — weights loaded from {ckpt_path}')
            else:
                print(f'[EfficientNetBackbone] WARNING: {ckpt_path} not found. '
                      f'Training from scratch. Download manually with wget.')

        # Drop classifier head, keep feature extractor only
        self.body = effnet.features   # nn.Sequential of 9 blocks (indices 0-8)

        # Freeze strategy:
        #   train_backbone=False  ->  freeze everything
        #   train_backbone=True   ->  freeze stem (blocks 0-1), train blocks 2-8
        for param in self.body.parameters():
            param.requires_grad_(False)

        if train_backbone:
            for block_idx in range(2, 9):
                for param in self.body[block_idx].parameters():
                    param.requires_grad_(True)

    def forward(self, images) -> Dict[str, NestedTensor]:
        """
        Args:
            images: NestedTensor or plain Tensor (B x 3 x H x W)
                    The trainer passes a plain Tensor; NestedTensor also accepted.
        Returns:
            dict of NestedTensor, keys '0','1','2' — same contract as BackboneBase
        """
        x = images.tensors if isinstance(images, NestedTensor) else images
        out: Dict[str, NestedTensor] = {}

        for idx, block in enumerate(self.body):
            x = block(x)
            if idx in self._TAP_BLOCKS:
                key = self._TAP_BLOCKS[idx]
                m = torch.zeros(
                    x.shape[0], x.shape[2], x.shape[3],
                    dtype=torch.bool, device=x.device
                )
                out[key] = NestedTensor(x, m)

        return out


# -------------------------------------------------------------------------
# Joiner — unchanged, works for all backbones
# -------------------------------------------------------------------------

class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)
        self.strides = backbone.strides
        self.num_channels = backbone.num_channels

    def forward(self, images):
        xs = self[0](images)
        out: List[NestedTensor] = []
        pos = []
        for name, x in sorted(xs.items()):
            out.append(x)

        # position encoding
        for x in out:
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos


# -------------------------------------------------------------------------
# build_backbone
# Reads cfg['backbone'] and routes to ResNet or EfficientNet (B0/B1/B2).
# Default is 'resnet50' so existing configs without the key keep working.
# -------------------------------------------------------------------------

def build_backbone(cfg):
    position_embedding    = build_position_encoding(cfg)
    return_interm_layers  = cfg['masks'] or cfg['num_feature_levels'] > 1
    backbone_name         = cfg.get('backbone', 'resnet50')

    if backbone_name in _EFFNET_VARIANTS:
        backbone = EfficientNetBackbone(
            variant        = backbone_name,
            train_backbone = cfg['train_backbone'],
        )
    else:
        # Original ResNet path — completely unchanged
        backbone = Backbone(
            backbone_name,
            cfg['train_backbone'],
            return_interm_layers,
            cfg['dilation'],
        )

    return Joiner(backbone, position_embedding)