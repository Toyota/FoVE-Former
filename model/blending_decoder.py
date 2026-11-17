# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import torch
import torch.nn as nn
import torch.nn.functional as F
from model.module.restormer.transformer import Upsample, TransformerBlock
from model.utils.sequential import MultipleInputSequential


class BlendingDecoderLevel(nn.Module):
    def __init__(self, level, dim, bias, num_blocks, heads,
                 ffn_expansion_factor, LayerNorm_type):
        super().__init__()
        self.level = level
        if level == "latent":
            _dim = dim*2**4
            self.decode = nn.Sequential(
                *[TransformerBlock(
                      dim=int(_dim),
                      num_heads=heads[level],
                      ffn_expansion_factor=ffn_expansion_factor,
                      bias=bias, LayerNorm_type=LayerNorm_type)
                  for i in range(num_blocks[level])
                  ]
            )
        elif level == "refine":
            _dim = dim*2**1
            self.decode = MultipleInputSequential(
                *[TransformerBlock(
                        dim=int(_dim),
                        num_heads=heads[level],
                        ffn_expansion_factor=ffn_expansion_factor,
                        bias=bias, LayerNorm_type=LayerNorm_type)
                  for i in range(num_blocks[level]-1)
                  ],
                TransformerBlock(
                    dim=int(_dim),
                    num_heads=heads[level],
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias, LayerNorm_type=LayerNorm_type,
                    refine=True)
            )
        else:
            scale = int(level)
            self.upsample_ref = Upsample(int(dim*scale))
            self.upsample_target = Upsample(int(dim*scale))
            decode_dim = int(dim*scale)
            if level != "2":
                self.reduce_ref = nn.Conv2d(
                    int(dim*scale),
                    int(dim*scale/2),
                    kernel_size=1,
                    bias=bias
                )
                self.reduce_target = nn.Conv2d(
                    int(dim*scale),
                    int(dim*scale/2),
                    kernel_size=1,
                    bias=bias
                )
                decode_dim = int(dim*scale/2)
            self.decode = MultipleInputSequential(
                *[TransformerBlock(
                    dim=decode_dim,
                    num_heads=heads[level],
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias, LayerNorm_type=LayerNorm_type)
                  for i in range(num_blocks[level])
                  ]
            )

    def forward(self, f_target_coarse, f_ref_coarse, f_ref_fine=None, f_target_fine=None):
        if self.level == "latent" or self.level == "refine":
            f_target = f_target_coarse
            f_ref = f_ref_coarse
        else:
            future_f_ref_coarse = torch.jit.fork(self.upsample_ref, f_ref_coarse)
            f_target_coarse = self.upsample_target(f_target_coarse)
            f_ref_coarse = torch.jit.wait(future_f_ref_coarse)

            if f_ref_fine.shape[-2:] != f_ref_coarse.shape[-2:]:
                f_ref_coarse = F.interpolate(
                    f_ref_coarse,
                    size=f_ref_fine.shape[-2:],
                    mode="bicubic",
                )
                f_target_coarse = F.interpolate(
                    f_target_coarse,
                    size=f_ref_fine.shape[-2:],
                    mode="bicubic",
                )
            f_ref = torch.cat([f_ref_coarse, f_ref_fine], dim=1)
            f_target = torch.cat([f_target_coarse, f_target_fine], dim=1)

            if self.level != "2":
                future_f_ref_coarse = torch.jit.fork(self.reduce_ref, f_ref)
                f_target = self.reduce_target(f_target)
                f_ref = torch.jit.wait(future_f_ref_coarse)

        f_target, f_ref = self.decode(f_target, f_ref)

        return f_target, f_ref


class BlendingDecoder(nn.Module):
    def __init__(
        self,
        decoder_cfg=None,
        downscale=2
    ):
        super().__init__()
        if decoder_cfg is None:
            decoder_cfg = {
                "dim": 64,
                "bias": False,
                "num_blocks":
                    {
                     "latent": 8,  # 8 is tentative. (Copy number of blocks from previous level)
                     "16": 4,
                     "8": 3,
                     "4": 3,
                     "2": 2,
                     "refine": 2,
                    },
                "heads":
                    {
                     "latent": 8,  # 16 is tentative. (2x the number of heads from previous level)
                     "16": 8,
                     "8": 4,
                     "4": 2,
                     "2": 1,
                     "refine": 1,
                    },
                "ffn_expansion_factor": 2.66,
                "LayerNorm_type": 'WithBias'
            }

        out_channels = 3

        self.decoder = nn.ModuleDict({
            "16": BlendingDecoderLevel("16", **decoder_cfg),
            "8": BlendingDecoderLevel("8", **decoder_cfg),
            "4": BlendingDecoderLevel("4", **decoder_cfg),
            "2": BlendingDecoderLevel("2", **decoder_cfg),
            "refine": BlendingDecoderLevel("refine", **decoder_cfg),
        })
        self.proj = nn.Conv2d(
            int(decoder_cfg["dim"])*2**1,
            out_channels, kernel_size=3, stride=1, padding=1,
            bias=decoder_cfg["bias"]
        )
        self.downscale = downscale

    def forward(self, f_target, f_ref, img_target):
        for i, level in enumerate(self.decoder.keys()):

            if not level == "refine":
                f_target_coarse, f_ref_coarse = f_target[int(level)], f_ref[int(level)]

                if self.downscale != 1:
                    f_target_coarse = F.interpolate(f_target_coarse, size=None,
                                                    scale_factor=1/self.downscale, mode='area')
                    f_ref_coarse = F.interpolate(f_ref_coarse, size=None, scale_factor=1/self.downscale, mode='area')

                if level == "2":
                    fine_level = 1
                else:
                    fine_level = int(list(self.decoder.keys())[i+1])

                f_target_fine, f_ref_fine = f_target[fine_level], f_ref[fine_level]
                if self.downscale != 1:
                    f_target_fine = F.interpolate(f_target_fine, size=None, scale_factor=1/self.downscale, mode='area')
                    f_ref_fine = F.interpolate(f_ref_fine, size=None, scale_factor=1/self.downscale, mode='area')

                f_target_coarse, f_ref_coarse = self.decoder[level](
                    f_target_coarse, f_ref_coarse,
                    f_target_fine, f_ref_fine
                )

            else:
                f_target, f_ref = self.decoder[level](f_target_coarse, f_ref_coarse)

        out_img = F.interpolate(
            self.proj(f_target),
            size=img_target.shape[-2:],
            mode='area'
        ) + img_target

        return out_img
