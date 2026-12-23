# --------------------------------------------------------
# Thisn code is based on Parskatt/RoMa (Parskatt/RoMa)
# Copyright (c) 2023 Johan Edstedt
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

from torch import nn
import torch

from model.roma.roma.models.transformer import Block, TransformerDecoder, MemEffAttention
from model.roma.roma.models.matcher import *
from model.roma.roma.models.encoders import *
from model.dinov2_encoder import CNNandDinov2_AMP, CNNandDinov2_AMP_DP


def get_roma_modules(pretrained_backbone, mode_roma, resolutions, resolution, amp, ddp=True):
    gp_dim = 512
    feat_dim = 512
    decoder_dim = gp_dim + feat_dim
    coordinate_decoder = TransformerDecoder(
        nn.Sequential(*[Block(decoder_dim, 8, attn_class=MemEffAttention) for _ in range(5)]),
        decoder_dim,
        2 + 1,  # default (for classification): cls_to_coord_res**2 + 1,
        is_classifier=False,  # default: True
        amp=True,
        pos_enc=False,)
    dw = True
    hidden_blocks = 8
    kernel_size = 5
    displacement_emb = "linear"
    disable_local_corr_grad = True

    conv_refiner = nn.ModuleDict(
        {
            "16": ConvRefiner(
                2 * 512+128+(2*7+1)**2,
                2 * 512+128+(2*7+1)**2,
                2 + 1,
                kernel_size=kernel_size,
                dw=dw,
                hidden_blocks=hidden_blocks,
                displacement_emb=displacement_emb,
                displacement_emb_dim=128,
                local_corr_radius=7,
                corr_in_other=True,
                amp=amp,
                disable_local_corr_grad=disable_local_corr_grad,
                bn_momentum=0.01,
            ),
            "8": ConvRefiner(
                2 * 512+64+(2*3+1)**2,
                2 * 512+64+(2*3+1)**2,
                2 + 1,
                kernel_size=kernel_size,
                dw=dw,
                hidden_blocks=hidden_blocks,
                displacement_emb=displacement_emb,
                displacement_emb_dim=64,
                local_corr_radius=3,
                corr_in_other=True,
                amp=amp,
                disable_local_corr_grad=disable_local_corr_grad,
                bn_momentum=0.01,
            ),
            "4": ConvRefiner(
                2 * 256+32+(2*2+1)**2,
                2 * 256+32+(2*2+1)**2,
                2 + 1,
                kernel_size=kernel_size,
                dw=dw,
                hidden_blocks=hidden_blocks,
                displacement_emb=displacement_emb,
                displacement_emb_dim=32,
                local_corr_radius=2,
                corr_in_other=True,
                amp=amp,
                disable_local_corr_grad=disable_local_corr_grad,
                bn_momentum=0.01,
            ),
            "2": ConvRefiner(
                2 * 64+16,
                128+16,
                2 + 1,
                kernel_size=kernel_size,
                dw=dw,
                hidden_blocks=hidden_blocks,
                displacement_emb=displacement_emb,
                displacement_emb_dim=16,
                amp=amp,
                disable_local_corr_grad=disable_local_corr_grad,
                bn_momentum=0.01,
            ),
            "1": ConvRefiner(
                2 * 9 + 6,
                24,
                2 + 1,
                kernel_size=kernel_size,
                dw=dw,
                hidden_blocks=hidden_blocks,
                displacement_emb=displacement_emb,
                displacement_emb_dim=6,
                amp=amp,
                disable_local_corr_grad=disable_local_corr_grad,
                bn_momentum=0.01,
            ),
        }
    )
    kernel_temperature = 0.2
    learn_temperature = False
    no_cov = True
    kernel = CosKernel
    only_attention = False
    basis = "fourier"
    gp16 = GP(
        kernel,
        T=kernel_temperature,
        learn_temperature=learn_temperature,
        only_attention=only_attention,
        gp_dim=gp_dim,
        basis=basis,
        no_cov=no_cov,
    )
    gps = nn.ModuleDict({"16": gp16})
    proj16 = nn.Sequential(nn.Conv2d(1024, 512, 1, 1), nn.BatchNorm2d(512))
    proj8 = nn.Sequential(nn.Conv2d(512, 512, 1, 1), nn.BatchNorm2d(512))
    proj4 = nn.Sequential(nn.Conv2d(256, 256, 1, 1), nn.BatchNorm2d(256))
    proj2 = nn.Sequential(nn.Conv2d(128, 64, 1, 1), nn.BatchNorm2d(64))
    proj1 = nn.Sequential(nn.Conv2d(64, 9, 1, 1), nn.BatchNorm2d(9))
    proj = nn.ModuleDict({
        "16": proj16,
        "8": proj8,
        "4": proj4,
        "2": proj2,
        "1": proj1,
        })
    displacement_dropout_p = 0.0
    gm_warp_dropout_p = 0.0

    align_decoder = Decoder(coordinate_decoder,
                            gps,
                            proj,
                            conv_refiner,
                            detach=False,
                            scales=["16", "8", "4", "2", "1"],
                            displacement_dropout_p=displacement_dropout_p,
                            gm_warp_dropout_p=gm_warp_dropout_p)
    if pretrained_backbone:
        align_weight = torch.load(f"./pretrain_weight/roma_decoder_{mode_roma}.pth")
        align_weight.pop("embedding_decoder.to_out.weight")
        align_weight.pop("embedding_decoder.to_out.bias")
        # print(align_weight.keys())
        align_decoder.load_state_dict(align_weight, strict=False)

    print(resolutions)
    h, w = resolutions[resolution]

    if pretrained_backbone:
        dinov2_weight = torch.load("./pretrain_weight/dinov2_vitl14_pretrain.pth")
    else:
        dinov2_weight = None
    # print(dinov2_weight.keys())
    if ddp:
        encoder = CNNandDinov2_AMP(
            cnn_kwargs=dict(
                pretrained=dinov2_weight,
                amp=amp),
            amp=amp,
            use_vgg=True,
        )
    else:
        encoder = CNNandDinov2_AMP_DP(
            cnn_kwargs=dict(
                pretrained=dinov2_weight,
                amp=amp),
            amp=amp,
            use_vgg=True,
        )

    return encoder, align_decoder, h, w
