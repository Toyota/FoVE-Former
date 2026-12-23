# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import torch
import torch.nn as nn
from .module.dcnv3.ops_dcnv3 import modules as opsm
from .module.dcnv3.intern_image import InternImageBlock, build_norm_layer, build_act_layer


class StemLayerKeepResolution(nn.Module):
    r""" Stem layer of InternImage
    Args:
        in_chans (int): number of input channels
        out_chans (int): number of output channels
        act_layer (str): activation layer
        norm_layer (str): normalization layer
    """

    def __init__(self,
                 in_chans=3,
                 out_chans=96,
                 act_layer='GELU',
                 norm_layer='BN'):
        super().__init__()
        self.conv1 = nn.Conv2d(in_chans,
                               out_chans // 2,
                               kernel_size=3,
                               stride=1,
                               padding=1)
        self.norm1 = build_norm_layer(out_chans // 2, norm_layer,
                                      'channels_first', 'channels_first')
        self.act = build_act_layer(act_layer)
        self.conv2 = nn.Conv2d(out_chans // 2,
                               out_chans,
                               kernel_size=3,
                               stride=1,
                               padding=1)
        self.norm2 = build_norm_layer(out_chans, norm_layer, 'channels_first',
                                      'channels_last')

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm2(x)
        return x


class BlendRefiner(nn.Module):
    def __init__(
        self,
        core_op='DCNv3'
    ):
        super().__init__()
        act_layer = 'GELU'
        norm_layer = 'LN'
        latent_ch = 64
        self.patch_embed = StemLayerKeepResolution(in_chans=4,
                                                   out_chans=latent_ch,
                                                   act_layer=act_layer,
                                                   norm_layer=norm_layer)

        depths = [18]  # 18
        groups = [16]  # 16
        drop_path_rate = 0.1
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]
        self.dcn_block = InternImageBlock(
                        core_op=getattr(opsm, core_op),
                        channels=latent_ch,
                        depth=depths[0],
                        groups=groups[0],
                        mlp_ratio=4.0,
                        drop=0,
                        drop_path=dpr,
                        act_layer=act_layer,
                        norm_layer=norm_layer,
                        post_norm=False,
                        downsample=False,
                        layer_scale=None,
                        offset_scale=1.0,
                        with_cp=False,
                        dw_kernel_size=None,  # for InternImage-H/G
                        post_norm_block_ids=None,  # for InternImage-H/G
                        res_post_norm=False,  # for InternImage-H/G
                        center_feature_scale=False,  # for InternImage-H/G
                        remove_center=False,  # for InternImage-H/G
                    )

        self.proj = nn.Sequential(nn.Conv2d(latent_ch, 3, kernel_size=3, stride=1, padding=1),
                                  )

    def forward(self, x):
        x = self.dcn_block(self.patch_embed(x)).permute(0, 3, 1, 2)  # NHWC -> NCHW
        return self.proj(x) + x[:, :3]  # residual connection
