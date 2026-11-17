# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatcherAndReconstractor(nn.Module):
    def __init__(self, kernel_size=[4, 128, 128], stride_size=None):
        super().__init__()
        self.kernel_size = kernel_size  # [C, H, W]
        if stride_size is None:
            self.stride_size = kernel_size  # [C, H, W]
        else:
            self.stride_size = stride_size

    def pad_for_patch(self, images):
        """
        Pad images to have dimensions divisible by self.kernel_size.
        """
        batch_padded_images = []
        before_pad_res = []
        _, ph, pw = self.kernel_size
        for image in images:
            _, H, W = image.size()
            before_pad_res.append([H, W])
            pad_H = ph if H % ph == 0 else ph - (H % ph)
            pad_W = pw if W % pw == 0 else pw - (W % pw)
            padded_image = F.pad(
                image, (pad_W // 2, pad_W - pad_W // 2, pad_H // 2, pad_H - pad_H // 2), mode='reflect'
            )
            batch_padded_images.append(padded_image)
        return batch_padded_images, before_pad_res

    def patch(self, images):
        """
        Split images into kh x kw patches (default: with no overlap).
        """
        kc, kh, kw = self.kernel_size
        dc, dh, dw = self.stride_size

        cropped_images = []
        unfold_shapes = []
        for image in images:
            image = image[None]
            _, C, H, W = image.size()
            patches = image.unfold(1, kc, dc).unfold(2, kh, dh).unfold(3, kw, dw)
            unfold_shape = patches.size()
            patches = patches.contiguous().view(-1, kc, kh, kw)
            unfold_shapes.append(list(unfold_shape))
            cropped_images.append(patches)

        return torch.cat(cropped_images, dim=0), unfold_shapes

    def pad_and_patch(self, images, masks):
        batch_list = [torch.cat((image, mask), dim=0) for image, mask in zip(images, masks)]
        batch_list, before_pad_res = self.pad_for_patch(batch_list)  # [(4, H1, W1), (4, H2, W2), ...]
        patches, unfold_shapes = self.patch(batch_list)  # (N x B, 4, kh, kw), [(8), (8), ...]
        self.unfold_shapes = unfold_shapes
        return patches, before_pad_res

    def reshape_back(self, patches, output_c=None):
        """
        reshape_back
        """
        batch_list = []
        start_idx = 0
        for unfold_shape in self.unfold_shapes:
            if output_c is not None:
                unfold_shape[4] = output_c
            idx = unfold_shape[2] * unfold_shape[3]
            patches_orig = patches[start_idx:start_idx+idx].view(unfold_shape)
            start_idx += idx
            output_c = unfold_shape[1] * unfold_shape[4]
            output_h = unfold_shape[2] * unfold_shape[5]
            output_w = unfold_shape[3] * unfold_shape[6]
            patches_orig = patches_orig.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
            patches_orig = patches_orig.view(1, output_c, output_h, output_w)
            batch_list.append(patches_orig)

        del self.unfold_shapes  # debug

        return batch_list

    def crop_images(self, batch_list, before_pad_res):
        _batch_list = []
        for image, (h_o, w_o) in zip(batch_list, before_pad_res):
            _, _, h, w = image.shape
            h_coords = [(h - h_o)//2, -(h - h_o)//2]
            w_coords = [(w - w_o)//2, -(w - w_o)//2]
            cropped_image = image[:, :, h_coords[0]:h_coords[1], w_coords[0]:w_coords[1]]
            _batch_list.append(cropped_image)

        return _batch_list

    def reshape_crop(self, patches, before_pad_res, output_c=None):
        batch_list = self.reshape_back(patches, output_c)
        batch_list = self.crop_images(batch_list, before_pad_res)
        return batch_list


def pad4restore(batch_list, min_coords_list, max_coords_list, origin_res):
    _batch_list = []

    for image, min_hw, max_hw in zip(batch_list, min_coords_list, max_coords_list):
        _, _, h, w = image.shape
        pad_t, pad_l = [x for x in min_hw]
        pad_b = origin_res[0] - (max_hw[0] + 1)
        pad_r = origin_res[1] - (max_hw[1] + 1)
        padded_image = F.pad(image, (pad_l, pad_r, pad_t, pad_b), mode='constant', value=0)
        _batch_list.append(padded_image)

    return torch.cat(_batch_list, dim=0)
