# --------------------------------------------------------
# Thisn code is based on Parskatt/RoMa (Parskatt/RoMa)
# Copyright (c) 2023 Johan Edstedt
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------


from roma.models.encoders import CNNandDinov2
import torch

import sys
sys.path.append("./model/roma/")


class CNNandDinov2_AMP(CNNandDinov2):
    def __init__(self, cnn_kwargs=None, amp=False, use_vgg=False, dinov2_weights=None, amp_dtype=torch.float16):
        super().__init__(cnn_kwargs, amp, use_vgg, dinov2_weights, amp_dtype)
        self.dinov2_vitl14[0] = self.dinov2_vitl14[0].to(torch.float32)

    def forward(self, x, upsample=False):
        B, C, H, W = x.shape
        feature_pyramid = self.cnn(x)
        with torch.autocast("cuda", dtype=self.amp_dtype):
            if not upsample:
                with torch.no_grad():
                    if self.dinov2_vitl14[0].device != x.device:
                        self.dinov2_vitl14[0] = self.dinov2_vitl14[0].to(
                            x.device)
                    dinov2_features_16 = self.dinov2_vitl14[0].forward_features(
                        x)
                    features_16 = dinov2_features_16['x_norm_patchtokens'].permute(
                        0, 2, 1).reshape(B, 1024, H//14, W//14)
                    del dinov2_features_16
                    feature_pyramid[16] = features_16
        return feature_pyramid


class CNNandDinov2_AMP_DP(CNNandDinov2):
    def __init__(self, cnn_kwargs=None, amp=False, use_vgg=False, dinov2_weights=None, amp_dtype=torch.float16):
        super().__init__(cnn_kwargs, amp, use_vgg, dinov2_weights, amp_dtype)
        self.dinov2_vitl14 = self.dinov2_vitl14[0].to(torch.float32)

    def forward(self, x, upsample=False):
        B, C, H, W = x.shape
        feature_pyramid = self.cnn(x)
        with torch.autocast("cuda", dtype=self.amp_dtype):
            if not upsample:
                with torch.no_grad():
                    if self.dinov2_vitl14.device != x.device:
                        self.dinov2_vitl14 = self.dinov2_vitl14.to(
                            x.device)
                    dinov2_features_16 = self.dinov2_vitl14.forward_features(
                        x)
                    features_16 = dinov2_features_16['x_norm_patchtokens'].permute(
                        0, 2, 1).reshape(B, 1024, H//14, W//14)
                    del dinov2_features_16
                    feature_pyramid[16] = features_16
        return feature_pyramid
