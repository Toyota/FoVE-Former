# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from utils.wandb_compat import wandb
import roma
from torch.nn import L1Loss
from .ssim_loss import SSIMLoss
from torchvision.transforms import ToPILImage
import os


def save_image(save_dir, images, _iter, prefix="output"):
    rank = dist.get_rank()
    for b in range(images.size(0)):

        # Get tensor for each batch
        image_tensor_b = images[b]

        # Convert tensor to image
        image = ToPILImage()(image_tensor_b.cpu().detach().clamp_(0, 1))
        # print(image, image_tensor_b.shape)

        # Save image as JPEG
        path = os.path.join(save_dir, f'{prefix}_iter{_iter}_{rank}_{b}.png')
        image.save(path)


class StitchFormerLoss(nn.Module):
    def __init__(
        self,
        robust=False,
        center_coords=False,
        scale_normalize=False,
        ce_weight=0.01,
        local_loss=True,
        local_dist=4.0,
        local_largest_scale=8,
        smooth_mask=False,
        depth_interpolation_mode="bilinear",
        mask_depth_loss=False,
        blending=True,
        inpaint=False,
        relative_depth_error_threshold=0.05,
        alpha=1.,
        c=1e-3,
        w_interm_loss=1,
        w_completion_loss=1,
        op_warp_proritize=1,
        origin_resolution={"input": [1080, 1920], "output": [4176, 7424]},
        downscale_factor_for_ssim_loss=1/4
    ):
        super().__init__()
        self.robust = robust  # measured in pixels
        self.center_coords = center_coords
        self.scale_normalize = scale_normalize
        self.ce_weight = ce_weight
        self.local_loss = local_loss
        self.local_dist = local_dist
        self.local_largest_scale = local_largest_scale
        self.w_interm_loss = w_interm_loss
        self.w_completion_loss = w_completion_loss
        self.op_warp_prioritize = op_warp_proritize
        self.smooth_mask = smooth_mask
        self.depth_interpolation_mode = depth_interpolation_mode
        self.mask_depth_loss = mask_depth_loss
        self.relative_depth_error_threshold = relative_depth_error_threshold
        self.avg_overlap = dict()
        self.alpha = alpha
        self.c = c
        self.l1_loss = L1Loss()
        self.ssim_loss = SSIMLoss()
        self.downscale_factor = downscale_factor_for_ssim_loss
        self.blending = blending
        self.inpaint = inpaint
        self.origin_resolution = origin_resolution
        h1, w1 = self.origin_resolution["output"]
        h2, w2 = self.origin_resolution["input"]
        # padding_left,padding_right, padding_top, padding_bottom
        _pad = [(w1-w2)//2, (w1-w2)//2, (h1-h2)//2, (h1-h2)//2]
        with torch.no_grad():
            self.ref_img_mask = F.pad(torch.ones(1, 1, h2, w2).to(
                "cuda"), _pad, "constant", 0)
        self._generate_coordinate_map()

    def _generate_coordinate_map(self):
        h, w = self.origin_resolution["input"]
        x_map = torch.linspace(-1, 1, w).view(1, w)
        x_map = x_map.expand(h, w)
        y_map = torch.linspace(-1, 1, h).view(h, 1)
        y_map = y_map.expand(h, w)
        self.coordinate_map = torch.stack((x_map, y_map), dim=0)[None, ...]

    def _gen_outpaint_warp_mask(self, gt_warp):
        x_mask = torch.where(torch.abs(gt_warp[:, 0]) > 1, torch.tensor(1), torch.tensor(0))
        y_mask = torch.where(torch.abs(gt_warp[:, 1]) > 1, torch.tensor(1), torch.tensor(0))
        union_mask = torch.logical_or(x_mask, y_mask)
        inv_union_mask = torch.logical_not(union_mask)
        return union_mask, inv_union_mask

    def _regression_robust_loss(self, scale, prob, epe, ce_loss, op_mask):
        a = self.alpha
        cs = self.c * scale
        and_mask = torch.logical_and(prob > 0.99, op_mask)  # b

        x = epe.norm(dim=-1)[and_mask]
        reg_loss = cs**a * ((x/(cs))**2 + 1**2)**(a/2)
        if not torch.any(reg_loss):
            # Prevent issues where prob is 0 everywhere
            reg_loss = (ce_loss * 0.0)
        return reg_loss.mean()

    def regression_loss(self, x2, prob, flow, certainty, scale, eps=1e-8, mode="delta"):
        flow = F.interpolate(flow, size=x2.shape[2:], mode="area")
        certainty = F.interpolate(certainty, size=x2.shape[2:], mode="area")

        epe = torch.abs(flow.permute(0, 2, 3, 1) - x2.permute(0, 2, 3, 1))

        op_warp_mask, inv_op_warp_mask = self._gen_outpaint_warp_mask(x2)

        # w/ sigmoid
        ce_loss = self.op_warp_prioritize * F.binary_cross_entropy_with_logits(
            certainty[:, 0][op_warp_mask], prob[op_warp_mask]) +\
            F.binary_cross_entropy_with_logits(
            certainty[:, 0][inv_op_warp_mask], prob[inv_op_warp_mask])

        reg_loss = self.op_warp_prioritize *\
            self._regression_robust_loss(scale, prob, epe, ce_loss, op_warp_mask) +\
            self._regression_robust_loss(scale, prob, epe, ce_loss, inv_op_warp_mask)

        losses = {
            f"{mode}_certainty_loss_{scale}": ce_loss.mean(),
            f"{mode}_regression_loss_{scale}": reg_loss.mean(),
        }
        wandb.log(losses, step=roma.GLOBAL_STEP)

        if scale == 1:
            epe_abs_rescale = epe.clone()
            epe_abs_rescale[..., 0] = epe_abs_rescale[..., 0] * \
                (self.origin_resolution["input"][1] / 2)  # x axis
            epe_abs_rescale[..., 1] = epe_abs_rescale[..., 1] * \
                (self.origin_resolution["input"][0] / 2)  # y axis
            pck_5 = (epe_abs_rescale[prob > 0.99] < 5).float().mean()
            pck_10 = (epe_abs_rescale[prob > 0.99] < 10).float().mean()
            pck_20 = (epe_abs_rescale[prob > 0.99] < 20).float().mean()
            wandb.log({"train_pck_5": pck_5}, step=roma.GLOBAL_STEP)
            wandb.log({"train_pck_10": pck_10}, step=roma.GLOBAL_STEP)
            wandb.log({"train_pck_20": pck_20}, step=roma.GLOBAL_STEP)
        return losses

    def stitch_loss(self, gt_img, warp_mask, img_stitch, mode="blending"):
        b, c, h, w = img_stitch.shape
        zero_tensor = torch.zeros(b, c, h, w).cuda()
        inv_mask = 1 - \
            torch.clamp(
                warp_mask + self.ref_img_mask.detach().repeat(b, 1, 1, 1), max=1)

        m_img_stitch = warp_mask * img_stitch
        m_img_stitch_v = img_stitch[warp_mask.to(torch.bool)]
        m_gt_img = warp_mask * gt_img
        m_gt_img_v = gt_img[warp_mask.to(torch.bool)]
        inv_m_img_stitch = inv_mask * img_stitch

        l1_loss = self.l1_loss(m_img_stitch_v, m_gt_img_v)\
            + 0.1 * self.l1_loss(inv_m_img_stitch, zero_tensor)
        if self.downscale_factor is not None:
            m_img_stitch = F.interpolate(
                m_img_stitch, scale_factor=self.downscale_factor, mode="area")
            m_gt_img = F.interpolate(
                m_gt_img, scale_factor=self.downscale_factor, mode="area")

        ssim_loss = 1 - self.ssim_loss(m_img_stitch, m_gt_img)

        losses = {
            f"{mode}_l1_loss": l1_loss.mean(),
            f"{mode}_ssim_loss": ssim_loss.mean(),
        }

        wandb.log(losses, step=roma.GLOBAL_STEP)
        return losses

    def forward(self, corresps, batch):
        torch.cuda.empty_cache()
        scales = list(corresps.keys())
        tot_loss = 0.0
        scale_weights = {1: 2, 2: 1, 4: 1, 8: 1, 16: 1}

        for scale in scales:
            scale_corresps = corresps[scale]
            if self.blending:
                gt_img = batch["rgb"][(0, 2)].to("cuda")  # new
                b, c, h, w = gt_img.shape
                # For VC image
                if scale == "intermidate" and not self.inpaint:
                    with torch.no_grad():
                        gt_raw_mask = batch["valid_gt"][(0, 2)][(0, 1)]["raw"].to("cuda")
                        gt_raw_mask_wo_ref = (
                            gt_raw_mask[:, None].expand(b, c, h, w)
                            - self.ref_img_mask.detach().repeat(b, 1, 1, 1)
                        )

                        gt_raw_mask_wo_ref = torch.clamp(
                            gt_raw_mask_wo_ref, min=0)
                    op_img, _ = scale_corresps["op_img"], scale_corresps["op_certainty"]
                    interm_stitch_losses = self.stitch_loss(
                        gt_img, gt_raw_mask_wo_ref, op_img, mode="blending")
                    tot_loss = tot_loss + self.w_interm_loss *\
                        (interm_stitch_losses["blending_l1_loss"] +
                         0.5 * interm_stitch_losses["blending_ssim_loss"])
                # For CV image
                if scale == "completion" and self.inpaint:
                    with torch.no_grad():
                        gt_convex_mask = (
                            batch["valid_gt"][(0, 2)][(0, 1)]["convex"].to("cuda")
                        )
                        gt_convex_mask_wo_ref = (
                            gt_convex_mask[:, None].expand(b, c, h, w)
                            - self.ref_img_mask.detach().repeat(b, 1, 1, 1)
                        )
                        gt_convex_mask_wo_ref = torch.clamp(
                            gt_convex_mask_wo_ref, min=0)
                    stitch_img = scale_corresps["completion_img"]
                    if stitch_img is not None:
                        completion_losses = self.stitch_loss(
                            gt_img, gt_convex_mask_wo_ref, stitch_img, mode="completion")
                        tot_loss = tot_loss + self.w_completion_loss * \
                            (completion_losses["completion_l1_loss"])
            elif scale != "intermidate" and scale != "completion":
                with torch.no_grad():
                    # new
                    gt_warp, gt_prob = (
                        batch["warp"][(0, 1)][(0, 2)].to("cuda"),
                        batch["valid_warp"][(0, 1)][(0, 2)].to("cuda")
                    )
                    x2 = gt_warp.to("cuda")  # reshape(B, H, W, 2) [-1, 1] | [W, H]?
                    # Flow expressed in absolute center coordinates (Based on RoMa)
                    x2 = x2.permute(0, 3, 1, 2) + self.coordinate_map.cuda()
                    prob = gt_prob

                scale_certainty = scale_corresps["certainty"]
                flow = scale_corresps["flow"]
                scale_gm_certainty = scale_corresps.get("gm_certainty")
                scale_gm_flow = scale_corresps.get("gm_flow")

                if scale_gm_flow is not None:
                    gm_flow_losses = self.regression_loss(
                        x2, prob, scale_gm_flow, scale_gm_certainty, scale, mode="gm"
                    )
                    gm_loss = (
                        self.ce_weight * gm_flow_losses[f"gm_certainty_loss_{scale}"]
                        + gm_flow_losses[f"gm_regression_loss_{scale}"]
                    )
                    # continue
                    tot_loss = tot_loss + scale_weights[scale] * gm_loss

                elif flow is not None:
                    delta_regression_losses = self.regression_loss(
                        x2, prob, flow, scale_certainty, scale
                    )
                    reg_loss = (
                        self.ce_weight * delta_regression_losses[f"delta_certainty_loss_{scale}"]
                        + delta_regression_losses[f"delta_regression_loss_{scale}"]
                    )
                    # continue
                    tot_loss = tot_loss + scale_weights[scale] * reg_loss
        return tot_loss
