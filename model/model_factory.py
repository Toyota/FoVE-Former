# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

from model.blending_decoder import BlendingDecoder
from model.seq_blending_decoder import BlendingDecoderSingle
from model.refiner import BlendRefiner
from model.stitchformer import StitchFormer
from model.roma_setting import get_roma_modules

# Resolution presets: Must be multiples of 14*8 (=112) for the backbone architecture
resolutions = {"low": (448, 448), "medium": (14*8*5, 14*8*5), "high": (14*8*6, 14*8*6)}


def get_model(pretrained_backbone=True, resolution="medium",
              amp=True, blending=True, warp_method="pixel", debug_gt_warp=False,
              completion=False, encoder_mode="para_share", is_eval=True, **kwargs):
    import warnings
    mode = "outdoor"
    warnings.filterwarnings('ignore', category=UserWarning,
                            message='TypedStorage is deprecated')
    encoder, align_decoder, h, w = get_roma_modules(
        pretrained_backbone, mode, resolutions, resolution, amp=amp)
    if encoder_mode != "seq":
        blend_decoder = BlendingDecoder()
    else:
        blend_decoder = BlendingDecoderSingle()

    blend_refiner = BlendRefiner()

    matcher = StitchFormer(encoder, align_decoder, blend_decoder,
                           blend_refiner=blend_refiner, h=h, w=w, do_inpaint=completion,
                           blending=blending, warp_method=warp_method,
                           debug_gt_warp=debug_gt_warp, encoder_mode=encoder_mode, **kwargs)

    if is_eval:
        print(f"Encoder mode: {matcher.encoder_mode}, "
              f"indipendent_blend_encoder: {hasattr(matcher, 'indipendent_blend_encoder')}")

    return matcher
