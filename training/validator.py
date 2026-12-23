# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import torch
import torch.nn.functional as F


class PSNR:
    """Peak Signal to Noise Ratio
    img1 and img2 have range [0, 1]"""

    def __init__(self):
        self.name = "PSNR"
        self.eps = 1e-8

    def __call__(self, img1, img2):
        mse = torch.mean((img1 - img2) ** 2)
        assert torch.isnan(mse).sum().item() == 0, \
            print(f"MSE={mse}\n{img1}\n{img2}\n{torch.isnan(img1).sum()}\n{torch.isnan(img2).sum()}\n")
        return 20 * torch.log10((1 + self.eps) / (torch.sqrt(mse) + self.eps))


_psnr = PSNR()


def calc_metrics(batch, out, ref_img_mask):
    metrics = {}

    gt_img = batch["rgb"][(0, 2)]
    gt_raw_mask = batch["valid_gt"][(0, 2)][(0, 1)]["raw"]
    gt_convex_mask = batch["valid_gt"][(0, 2)][(0, 1)]["convex"]
    if len(gt_raw_mask.shape) == 3:
        gt_raw_mask = gt_raw_mask[:, None]
        gt_convex_mask = gt_convex_mask[:, None]

    b, c, h, w = gt_img.shape
    warp_mask = gt_raw_mask.expand(
        b, 3, -1, -1) - ref_img_mask.repeat(b, 1, 1, 1)
    warp_mask = torch.clamp(warp_mask, min=0)

    warp_convex_mask = gt_convex_mask.expand(
        b, 3, -1, -1) - ref_img_mask.repeat(b, 1, 1, 1)
    warp_convex_mask = torch.clamp(warp_convex_mask, min=0)

    if torch.any(warp_mask):
        op_img, _ = out["intermidate"]["op_img"], out["intermidate"]["op_certainty"]
        m_img_stitch = op_img.to("cpu")[warp_mask.to(torch.bool)]
        m_gt_img = gt_img.to("cpu")[warp_mask.to(torch.bool)]
        metrics["val_raw_psnr"] = _psnr(m_img_stitch, m_gt_img)

    if torch.any(warp_convex_mask):
        m_img_stitch = op_img.to("cpu")[warp_convex_mask.to(torch.bool)]
        m_gt_img = gt_img.to("cpu")[warp_convex_mask.to(torch.bool)]
        metrics["val_convex_psnr"] = _psnr(m_img_stitch, m_gt_img)

    metrics = metrics | calc_pck(out[1]["flow"], batch["warp"][(0, 1)][(
        0, 2)], batch["valid_warp"][(0, 1)][(0, 2)], th=[5, 10, 15])

    return metrics


def calc_pck(pred_warp, gt_warp, mask, th=5):
    mask = mask[..., None].expand(-1, -1, -1, 2)
    pred_warp = F.interpolate(
        pred_warp, size=gt_warp.shape[1:3], mode="area").cpu()

    epe = torch.abs(pred_warp.permute(0, 2, 3, 1) - gt_warp)  # [B, H, W, 2]
    epe[..., 0] = epe[..., 0] * (gt_warp.shape[3] / 2)  # x axis
    epe[..., 1] = epe[..., 1] * (gt_warp.shape[2] / 2)  # y axis
    ths = {}
    if type(th) is list:
        for _th in th:
            ths[f"val_pck_{_th}"] = (epe[mask > 0.99] < _th).float().mean()
    elif type(th) is int:
        ths[f"val_pck_{th}"] = (epe[mask > 0.99] < th).float().mean()

    return ths
