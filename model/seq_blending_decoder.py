# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import torch
import torch.nn as nn
import torch.nn.functional as F
from model.module.restormer.transformer import Upsample, RestormerTransformerBlock


class BlendingDecoderLevelSingle(nn.Module):
    def __init__(self, level, dim, bias, num_blocks, heads,
                 ffn_expansion_factor, LayerNorm_type):
        super().__init__()
        self.level = level
        scale = int(level) if level.isdigit() else 1
        self.upsample = Upsample(int(dim * scale))
        decode_dim = int(dim * scale)
        if level == "refine":
            _dim = dim*2**1
            self.decode = nn.Sequential(
                *[RestormerTransformerBlock(
                    dim=_dim,
                    num_heads=heads[level],
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias, LayerNorm_type=LayerNorm_type
                ) for _ in range(num_blocks[level])]
            )
        else:
            if level != "2":
                self.reduce = nn.Conv2d(int(dim * scale),
                                        int(dim * scale / 2),
                                        kernel_size=1,
                                        bias=bias)
                decode_dim = int(dim * scale / 2)

            self.decode = nn.Sequential(
                *[RestormerTransformerBlock(
                    dim=decode_dim,
                    num_heads=heads[level],
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias, LayerNorm_type=LayerNorm_type
                ) for _ in range(num_blocks[level])]
            )

    def forward(self, f_target_coarse, f_target_fine=None):
        if self.level == "latent" or self.level == "refine":
            f_target = f_target_coarse
        else:
            f_target_coarse = self.upsample(f_target_coarse)

            if f_target_fine is not None:
                f_target_coarse = F.interpolate(
                    f_target_coarse,
                    size=f_target_fine.shape[-2:],
                    mode="bicubic"
                )
                f_target = torch.cat([f_target_coarse, f_target_fine], dim=1)
            else:
                f_target = f_target_coarse

            if hasattr(self, "reduce"):
                f_target = self.reduce(f_target)

        f_target = self.decode(f_target)
        return f_target


class BlendingDecoderSingle(nn.Module):
    def __init__(self, decoder_cfg=None, downscale=2):
        super().__init__()
        if decoder_cfg is None:
            decoder_cfg = {
                "dim": 64,
                "bias": False,
                "num_blocks": {
                    "16": 4,
                    "8": 3,
                    "4": 3,
                    "2": 2,
                    "refine": 2,
                },
                "heads": {
                    "16": 8,
                    "8": 4,
                    "4": 2,
                    "2": 1,
                    "refine": 1,
                },
                "ffn_expansion_factor": 2.66,
                "LayerNorm_type": 'WithBias'
            }

        self.decoder = nn.ModuleDict({
            "16": BlendingDecoderLevelSingle("16", **decoder_cfg),
            "8": BlendingDecoderLevelSingle("8", **decoder_cfg),
            "4": BlendingDecoderLevelSingle("4", **decoder_cfg),
            "2": BlendingDecoderLevelSingle("2", **decoder_cfg),
            "refine": BlendingDecoderLevelSingle("refine", **decoder_cfg),
        })

        self.proj = nn.Conv2d(int(decoder_cfg["dim"] * 2**1),
                              3, kernel_size=3, stride=1, padding=1,
                              bias=decoder_cfg["bias"])
        self.downscale = downscale

    def forward(self, f_target, img_target):
        for i, level in enumerate(self.decoder.keys()):
            if level != "refine":
                f_target_coarse = f_target[int(level)]
                if self.downscale != 1:
                    f_target_coarse = F.interpolate(f_target_coarse,
                                                    scale_factor=1 / self.downscale,
                                                    mode='area')

                fine_level = int(list(self.decoder.keys())[i + 1]) if level != "2" else 1
                f_target_fine = f_target[fine_level]
                if self.downscale != 1:
                    f_target_fine = F.interpolate(f_target_fine,
                                                  scale_factor=1 / self.downscale,
                                                  mode='area')
                f_target_coarse = self.decoder[level](f_target_coarse, f_target_fine)
            else:
                f_target = self.decoder[level](f_target_coarse)

        out_img = F.interpolate(self.proj(f_target),
                                size=img_target.shape[-2:],
                                mode='area') + img_target
        return out_img
