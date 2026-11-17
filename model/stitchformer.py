# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import sys
sys.path.append("./model/roma/")
from roma.models.matcher import RegressionMatcher
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from kornia.geometry.transform import warp_image_tps, get_tps_transform
from .module.softsplat import softsplat
from .utils.crop import crop_ref_mask
from .utils.patch_reconst import PatcherAndReconstractor, pad4restore
import roma
import copy


class StitchFormer(RegressionMatcher):
    def __init__(
        self,
        encoder,
        align_decoder,
        blend_decoder,
        blend_refiner=None,
        h=448,
        w=448,
        sample_mode="threshold",
        upsample_preds=False,
        symmetric=False,
        name=None,
        attenuate_cert=None,
        recrop_upsample=False,
        amp=True,
        amp_dtype=torch.float16,
        do_inpaint=True,
        blending=True,
        warp_method="pixel",
        debug_gt_warp=False,
        encoder_mode="para_share"
    ):
        super().__init__(
            encoder, align_decoder, h, w,
            sample_mode, upsample_preds,
            symmetric, name, attenuate_cert,
            recrop_upsample
        )

        del self.decoder
        self.blending = blending
        self.warp_method = warp_method
        self.debug_gt_warp = debug_gt_warp
        if debug_gt_warp and dist.get_rank() == 0:
            print("[DEBUG] This process using gt warp for training...")

        self.align_decoder = align_decoder
        self.blend_decoder = blend_decoder

        self.blend_refiner = blend_refiner

        self.amp = amp
        self.amp_dtype = amp_dtype
        self.do_inpaint = do_inpaint

        self.dummy_conv = nn.Conv2d(3, 3, kernel_size=1, bias=False)

        self.origin_resolution = {
            "input": [1080, 1920], "output": [4176, 7424]}
        diff_H = int(
            (self.origin_resolution["output"][0]-self.origin_resolution["input"][0])/2)
        diff_W = int(
            (self.origin_resolution["output"][1]-self.origin_resolution["input"][1])/2)
        self._pad = (diff_W, diff_W, diff_H, diff_H)
        self.absolute_cood_scale = torch.tensor(self.origin_resolution["input"][::-1])\
            .reshape(1, 2, 1, 1).cuda() / 2

        self.patcher_reconstractor = PatcherAndReconstractor(kernel_size=[4, 128 * 2, 128 * 2])

        self._init_weights(self.blend_decoder)
        if self.warp_method == "pixel" or debug_gt_warp:
            self._generate_coordinate_map()
        if self.warp_method == "tps":
            self._generate_cv2_coordinate_map()

        # Opt-in inference options (defaults reproduce the paper setting exactly).
        # export_warp: additionally expose the dense warp (inverse map obtained by splatting the
        #   target pixel coordinates, splat coverage, warped certainty and the photometrically
        #   corrected target) in corresps["intermidate"]["export"].
        # flow_upsample: interpolation used to upsample the predicted flow to the input resolution.
        self.export_warp = False
        self.flow_upsample = "area"

        self.encoder_mode = encoder_mode
        if encoder_mode == "para_ind" or encoder_mode == "seq":
            self.indipendent_blend_encoder = copy.deepcopy(self.encoder)

    def _generate_coordinate_map(self):
        h, w = self.origin_resolution["input"]
        x_map = torch.linspace(-1, 1, w).view(1, w)
        x_map = x_map.expand(h, w)
        y_map = torch.linspace(-1, 1, h).view(h, 1)
        y_map = y_map.expand(h, w)
        self.coordinate_map = torch.stack((x_map, y_map), dim=0)[None, ...].cuda()

    def _generate_cv2_coordinate_map(self):
        h, w = self.origin_resolution["input"]
        x_map = torch.linspace(0, w, w).view(1, w)
        x_map = x_map.expand(h, w)
        y_map = torch.linspace(0, h, h).view(h, 1)
        y_map = y_map.expand(h, w)
        self.cv2_coordinate_map = torch.stack((x_map, y_map), dim=0)[None, ...].cuda()

    def extract_backbone_features(self, x_trg, x_ref, batched=True, upsample=False):
        if self.encoder_mode != "para_ind":
            if batched:
                X = torch.cat((x_trg, x_ref), dim=0)
                feature_pyramid = self.encoder(X, upsample=upsample)
            else:
                feature_pyramid = self.encoder(
                    x_trg, upsample=upsample), self.encoder(x_ref, upsample=upsample)
            return feature_pyramid
        else:
            if batched:
                X = torch.cat((x_trg, x_ref), dim=0)
                blend_input = {"x": X, "upsample": upsample}
                future_blend_encode = torch.jit.fork(self.indipendent_blend_encoder, **blend_input)
                feature_pyramid = self.encoder(X, upsample=upsample)
                blend_feature_pyramid = torch.jit.wait(future_blend_encode)
            else:
                feature_pyramid = self.encoder(
                    x_trg, upsample=upsample), self.encoder(x_ref, upsample=upsample)
                blend_feature_pyramid = self.indipendent_blend_encoder(
                    x_trg, upsample=upsample), self.indipendent_blend_encoder(x_ref, upsample=upsample)
            return feature_pyramid, blend_feature_pyramid

    def forward(self, batch, batched=True, upsample=False, scale_factor=1):
        """
        batch["im_A"]: target_img -> batch["rgb"][(0, 1)]: target_img
        batch["im_B"]: ref_img -> batch["rgb"][(0, 0)]: ref_img

        """
        # Branch to get images based on whether the key is a string (cvcore forcibly converts keys to strings)
        rgb_keys = list(batch["rgb"].keys())
        if isinstance(rgb_keys[0], str):
            trg_key, ref_key = "(0, 1)", "(0, 0)"
        else:
            trg_key, ref_key = (0, 1), (0, 0)

        x_trg = F.interpolate(batch["rgb"][trg_key], size=(
            self.h_resized, self.w_resized), mode='area')
        x_ref = F.interpolate(batch["rgb"][ref_key], size=(
            self.h_resized, self.w_resized), mode='area')

        if self.do_inpaint:
            with torch.no_grad():
                if self.encoder_mode != "seq":
                    corresps, op_img, op_certainty = self.before_completion(batch, x_trg, x_ref, batched,
                                                                        upsample, scale_factor)
                else:
                    corresps, op_img, op_certainty = self.before_completion_seq(batch, x_trg, x_ref, batched,
                                                                            upsample, scale_factor)

            completion_img = self.completion(op_img, op_certainty, batch["rgb"][ref_key])
            corresps["completion"] = {"completion_img": completion_img}
        else:
            if self.encoder_mode != "seq":
                corresps, op_img, op_certainty = self.before_completion(batch, x_trg, x_ref, batched,
                                                                    upsample, scale_factor)
            else:
                corresps, op_img, op_certainty = self.before_completion_seq(batch, x_trg, x_ref, batched,
                                                                        upsample, scale_factor)

            corresps["completion"] = {"completion_img": None}

        return corresps

    def before_completion(self, batch, x_trg, x_ref, batched=True, upsample=False, scale_factor=1):

        # ==== Encoding ===== #
        if self.encoder_mode == "para_ind":
            feature_pyramid, blend_feature_pyramid = self.extract_backbone_features(
                x_trg, x_ref, batched=batched, upsample=upsample)
            if batched:
                blend_f_trg_pyramid = {
                    scale: f_scale.chunk(2)[0] for scale, f_scale in blend_feature_pyramid.items()
                }
                blend_f_ref_pyramid = {
                    scale: f_scale.chunk(2)[1] for scale, f_scale in blend_feature_pyramid.items()
                }
            else:
                blend_f_trg_pyramid, blend_f_ref_pyramid = blend_feature_pyramid  # f_q: f_ref, f_s: f_target
        else:
            feature_pyramid = self.extract_backbone_features(
                x_trg, x_ref, batched=batched, upsample=upsample)

        if batched:
            f_trg_pyramid = {
                scale: f_scale.chunk(2)[0] for scale, f_scale in feature_pyramid.items()
            }
            f_ref_pyramid = {
                scale: f_scale.chunk(2)[1] for scale, f_scale in feature_pyramid.items()
            }
        else:
            f_trg_pyramid, f_ref_pyramid = feature_pyramid  # f_q: f_ref, f_s: f_target

        # ==== Decoding ===== #
        # Branch to get images based on whether the key is a string (cvcore forcibly converts keys to strings)
        rgb_keys = list(batch["rgb"].keys())
        if isinstance(rgb_keys[0], str):
            trg_key, ref_key = "(0, 1)", "(0, 0)"
        else:
            trg_key, ref_key = (0, 1), (0, 0)

        if self.blending:
            if self.encoder_mode == "para_ind":
                blend_input = [blend_f_trg_pyramid, blend_f_ref_pyramid, batch["rgb"][trg_key]]
            else:
                blend_input = [f_trg_pyramid, f_ref_pyramid, batch["rgb"][trg_key]]

            future_blend = torch.jit.fork(self.blend_decoder, *blend_input)
            # Since StitchFormer employs forward warp, the feature input was changed
            # from [features based on warp, features to warp] to [features to warp, features based on warp].
            with torch.no_grad():
                corresps = self.align_decoder(f_trg_pyramid,
                                              f_ref_pyramid,
                                              upsample=upsample,
                                              **(batch["corresps"] if "corresps" in batch else {}),
                                              scale_factor=scale_factor)
            pre_blend_img = torch.jit.wait(future_blend)
        else:
            corresps = self.align_decoder(f_trg_pyramid,
                                          f_ref_pyramid,
                                          upsample=upsample,
                                          **(batch["corresps"] if "corresps" in batch else {}),
                                          scale_factor=scale_factor)
            pre_blend_img = batch["rgb"][trg_key]

        # # w/o sigmoid
        # certainty = corresps[1]["certainty"].clone()
        # w/ sigmoid
        certainty = corresps[1]["certainty"].clone().sigmoid()  # logits -> probs
        warp = corresps[1]["flow"]

        # ==== Forward warp & Outpainting =====
        if self.warp_method == "pixel":
            warp_trg_img, warped_certainty = self.pixelwise_warp(
                warp, certainty, pre_blend_img)
        elif self.warp_method == "tps":
            warp_trg_img, warped_certainty = self.tps_warp(
                warp, certainty, pre_blend_img)

        op_img, op_certainty = self.outpaint_fusion(
            batch["rgb"][ref_key], warp_trg_img, warped_certainty)

        corresps["intermidate"] = {
            "op_img": op_img, "op_certainty": op_certainty,
            "warp_trg_img": warp_trg_img, "warp_certainty": warped_certainty}
        if self.export_warp and self.warp_method == "pixel":
            export = self._export
            export["pre_blend_img"] = pre_blend_img
            export["warp_certainty"] = warped_certainty
            corresps["intermidate"]["export"] = export
            self._export = None

        return corresps, op_img, op_certainty

    def before_completion_seq(self, batch, x_trg, x_ref, batched=True, upsample=False, scale_factor=1):

        # Branch to get images based on whether the key is a string (cvcore forcibly converts keys to strings)
        rgb_keys = list(batch["rgb"].keys())
        if isinstance(rgb_keys[0], str):
            trg_key, ref_key = "(0, 1)", "(0, 0)"
        else:
            trg_key, ref_key = (0, 1), (0, 0)

        feature_pyramid = self.extract_backbone_features(
            x_trg, x_ref, batched=batched, upsample=upsample)

        if batched:
            f_trg_pyramid = {
                scale: f_scale.chunk(2)[0] for scale, f_scale in feature_pyramid.items()
            }
            f_ref_pyramid = {
                scale: f_scale.chunk(2)[1] for scale, f_scale in feature_pyramid.items()
            }
        else:
            f_trg_pyramid, f_ref_pyramid = feature_pyramid  # f_q: f_ref, f_s: f_target

        # ==== Warp Decoding ===== #
        corresps = self.align_decoder(f_trg_pyramid,
                                      f_ref_pyramid,
                                      upsample=upsample,
                                      **(batch["corresps"] if "corresps" in batch else {}),
                                      scale_factor=scale_factor)
        input_img = batch["rgb"][trg_key]

        certainty = corresps[1]["certainty"].clone().sigmoid()  # logits -> probs
        warp = corresps[1]["flow"]

        # ==== Forward warp & Outpainting =====
        if self.warp_method == "pixel":
            warp_trg_img, warped_certainty = self.pixelwise_warp(
                warp, certainty, input_img)
        elif self.warp_method == "tps":
            warp_trg_img, warped_certainty = self.tps_warp(
                warp, certainty, input_img)
        op_img, op_certainty = self.outpaint_fusion(
            batch["rgb"][ref_key], warp_trg_img, warped_certainty)

        # ==== Sequential blending ====
        target_size = (1008, 1008)
        resized_op_img = F.interpolate(op_img, size=target_size,
                                       mode='bicubic', align_corners=False)

        op_feature_pyramid = self.indipendent_blend_encoder(resized_op_img, upsample=upsample)
        resized_op_img = self.blend_decoder(op_feature_pyramid, op_img)

        blend_op_img = F.interpolate(resized_op_img,
                                     size=self.origin_resolution["output"],
                                     mode='bicubic', align_corners=False)

        blend_op_img, op_certainty = self.outpaint_fusion(
            batch["rgb"][ref_key], blend_op_img, warped_certainty)

        corresps["intermidate"] = {
            "op_img": blend_op_img, "op_certainty": op_certainty}

        return corresps, blend_op_img, op_certainty

    def pixelwise_warp(self, warp, certainty, im, device="cuda",
                       symmetric=False, save_path=None, data_range=1, pad_flag=True):
        if not im.shape[2:] != self.origin_resolution["input"]:
            im_us = F.interpolate(im, self.origin_resolution["input"], mode="area")
        else:
            im_us = im
        # Absolute scale / relative coodinate warp is required
        if self.flow_upsample == "area":
            warp_us = F.interpolate(
                warp, self.origin_resolution["input"], mode="area")
        elif self.flow_upsample == "bicubic":
            warp_us = F.interpolate(
                warp, self.origin_resolution["input"], mode="bicubic", align_corners=False)
        else:
            raise ValueError(f"Unknown flow_upsample mode: {self.flow_upsample}")
        certainty_us = F.interpolate(
            certainty, self.origin_resolution["input"], mode="area")
        warp_us = (warp_us - self.coordinate_map.cuda()) *\
            self.absolute_cood_scale.repeat(
                warp_us.shape[0], 1, *warp_us.shape[2:])  # pure scale / relative cood

        if pad_flag:
            im_us = F.pad(im_us, self._pad, "constant", 0)
            # Pixels in the mask region are skipped out of the image.
            warp_us = F.pad(warp_us, self._pad, "constant",
                            self.origin_resolution["output"][1])
            certainty_us = F.pad(certainty_us, self._pad, "constant", 0)

        # The hyperparameter α=21.4 was determined by a prior experiment.
        warped_im = softsplat.softsplat(tenIn=im_us, tenFlow=warp_us,
                                        tenMetric=(21.4 * certainty_us),
                                        strMode='soft')

        # The hyperparameter α=21.4 was determined by a prior experiment.
        # Clarification of associations between matched and unmatched areas
        warped_certainty = softsplat.softsplat(tenIn=certainty_us, tenFlow=warp_us,
                                               tenMetric=(21.4 * certainty_us),
                                               strMode='soft')
        if self.export_warp:
            self._export = self._splat_inverse_map(warp_us, certainty_us, im.shape[2:])
        if save_path is not None:
            from roma.utils import tensor_to_pil
            tensor_to_pil(warped_im, unnormalize=False).save(save_path)
            tensor_to_pil(warped_certainty, unnormalize=False).save(
                save_path.split(".")[0]+"_cert.png")
        return warped_im, warped_certainty

    def _splat_inverse_map(self, warp_us, certainty_us, im_hw):
        """Splat target pixel coordinates with the same flow/metric as the image (export only).

        Separate softsplat calls are used so that the default outputs stay bit-identical.
        Returns canvas-sized tensors:
          inv_map  (B,2,H,W): target-image pixel coordinates (x, y) that land on each canvas pixel
                              (soft-splat average, same weights as the forward-warped image),
                              in the pixel grid of the image passed to pixelwise_warp.
          coverage (B,1,H,W): sum of bilinear splatting weights (0 = sampling hole).
        """
        b = warp_us.shape[0]
        h, w = self.origin_resolution["input"]
        ys, xs = torch.meshgrid(torch.arange(h, device=warp_us.device, dtype=torch.float32),
                                torch.arange(w, device=warp_us.device, dtype=torch.float32),
                                indexing="ij")
        # Pixel coordinates in the grid of the warped image (im may differ from the input size).
        sx, sy = float(im_hw[1]) / w, float(im_hw[0]) / h
        coords = torch.stack(((xs + 0.5) * sx - 0.5, (ys + 0.5) * sy - 0.5), 0)[None].repeat(b, 1, 1, 1)
        ones = torch.ones((b, 1, h, w), device=warp_us.device, dtype=torch.float32)
        if warp_us.shape[2:] != coords.shape[2:]:  # padded canvas
            coords = F.pad(coords, self._pad, "constant", 0)
            ones = F.pad(ones, self._pad, "constant", 0)
        # Splat [x, y, 1] in soft mode and divide by the splatted ones channel, which cancels the
        # +1e-7 normalisation epsilon (otherwise weakly covered pixels shrink towards (0, 0)).
        splat = softsplat.softsplat(tenIn=torch.cat([coords, ones], 1), tenFlow=warp_us,
                                    tenMetric=(21.4 * certainty_us), strMode='soft')
        inv_map = splat[:, :2] / splat[:, 2:3].clamp(min=1e-12)
        coverage = softsplat.softsplat(tenIn=ones, tenFlow=warp_us, tenMetric=None, strMode='sum')
        return {"inv_map": inv_map, "coverage": coverage}

    def get_topk_kpt(self, src, dst, certainty, top_k=400):
        b, c, h, w = src.shape
        top_k_indices_per_batch = []
        for batch_idx in range(certainty.shape[0]):
            certainty_batch = certainty[batch_idx].squeeze(0)
            top_k_values, top_k_indices = torch.topk(certainty_batch.view(-1), top_k)
            top_k_indices_2d = torch.stack([top_k_indices // certainty_batch.shape[1],
                                            top_k_indices % certainty_batch.shape[1]], dim=1)
            top_k_indices_per_batch.append(top_k_indices_2d[None])

        indices_2d = torch.cat(top_k_indices_per_batch, dim=0)
        indices_1d = (indices_2d[..., 0] * w + indices_2d[..., 1])[:, None, :]

        top_k_src = torch.gather(src.reshape(b, c, -1), 2,
                                 indices_1d.expand(-1, c, -1)).permute(0, 2, 1)

        top_k_dst = torch.gather(dst.reshape(b, c, -1), 2,
                                 indices_1d.expand(-1, c, -1)).permute(0, 2, 1)

        return top_k_src, top_k_dst

    def tps_warp(self, warp, certainty, im, k=32):
        if not im.shape[2:] != self.origin_resolution["input"]:
            im_us = F.interpolate(im, self.origin_resolution["input"], mode="area")
        else:
            im_us = im
        # Absolute scale / relative coodinate warp is required
        warp_us = F.interpolate(
            warp, self.origin_resolution["input"], mode="area")
        certainty_us = F.interpolate(
            certainty, self.origin_resolution["input"], mode="area")

        b, c = warp_us.shape[:2]
        certainty_us = certainty_us.repeat(1, c, 1, 1)

        warp_us = warp_us * self.absolute_cood_scale.repeat(b, 1, *warp_us.shape[2:]) +\
            (self.absolute_cood_scale).repeat(b, 1, *warp_us.shape[2:])
        # pure scale / absolute cood (origin left-top)
        h, w = self.origin_resolution["input"]
        im_us = F.pad(im_us, self._pad, "constant", 0)
        certainty_us_pad = F.pad(certainty_us, self._pad, "constant", 0)

        pw, ph = self._pad[0], self._pad[2]
        offset_map = torch.tensor([pw, ph])[None, :, None, None].cuda()
        points_src = self.cv2_coordinate_map.detach().repeat(b, 1, 1, 1) + offset_map
        points_dst = warp_us + offset_map

        warped_image = []
        warped_certainty = []

        top_k_src, top_k_dst = self.get_topk_kpt(points_src, points_dst, certainty, top_k=k)

        kernel_weights, affine_weights = get_tps_transform(
            top_k_src.to(torch.float64), top_k_dst.to(torch.float64))
        kernel_weights, affine_weights = kernel_weights.to(torch.float32), affine_weights.to(torch.float32)
        warped_image = warp_image_tps(im_us, top_k_src, kernel_weights, affine_weights)
        warped_certainty = warp_image_tps(certainty_us_pad, top_k_src, kernel_weights, affine_weights)

        if roma.GLOBAL_STEP % 10 == 0:
            _rank = dist.get_rank()
            # Save image tensor
            im_path = f'./tps/input_{roma.GLOBAL_STEP}_{_rank}.jpg'
            Image.fromarray((im_us[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')).save(im_path)
            warp_path = f'./tps/image_{roma.GLOBAL_STEP}_{_rank}.jpg'
            Image.fromarray((warped_image[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')).save(warp_path)
            cert_path = f'./tps/cert_{roma.GLOBAL_STEP}_{_rank}.jpg'
            Image.fromarray((warped_certainty[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8'),
                            mode='L').save(cert_path)

        return warped_image, warped_certainty

    def outpaint_fusion(self, im_ref, im_target, warped_certainty):
        B = im_ref.shape[0]
        im_ref = F.pad(im_ref, self._pad, "constant", 0)
        with torch.no_grad():
            ref_mask = torch.zeros(
                [B, 1, *self.origin_resolution["input"]]).to("cuda")
            ref_mask = F.pad(ref_mask, self._pad, "constant", 1)

        op_img = im_ref + ref_mask * im_target
        if warped_certainty is not None:
            op_certainty = (1 - ref_mask) + ref_mask * warped_certainty
            return op_img, op_certainty
        else:
            return op_img

    def sample_patches(self, patches, num_sample_patch, mode="random"):
        # Step 1: Calculate the sum of patch mask image tensor values
        cert_score = torch.sum(patches[:, 3], dim=[1, 2])
        ths = {"random": [0.3, 0.9], "all": [0, 1]}

        # Step 2: Create Boolean vector outpaint_flag
        H, W = patches.shape[2], patches.shape[3]
        outpaint_flag_low = (ths[mode][0] * 0.2 * H * W) < cert_score
        outpaint_flag_higt = cert_score < (ths[mode][1] * H * W)
        outpaint_flag = torch.logical_and(outpaint_flag_low, outpaint_flag_higt)

        # Step 3: Random sampling based on conditions
        indexes = torch.nonzero(outpaint_flag, as_tuple=True)[0]
        if len(indexes) == 0:
            selected_indexes = None
            sampled_patches = None
            return sampled_patches, selected_indexes
        else:
            if len(indexes) > num_sample_patch and mode == "random":
                selected_indexes = indexes[torch.randperm(len(indexes))[:num_sample_patch]]
            elif mode == "all" or mode == "random":
                selected_indexes = indexes
            else:
                assert False, f"{mode} can't be used. Select random or all"
            sampled_patches = patches[selected_indexes]
            return sampled_patches, selected_indexes

    def replace_completion_patches(self, patches, completion_sampled_patches, selected_indexes):
        # Create a new tensor while preserving the shape of existing patches tensor
        completion_patches = patches.clone()[:, :3]  # C:[RGB+Conf] -> C:[RGB]

        # Return completion_sampled_patches to original positions
        # Note: This method assumes selected_indexes preserves the original indices of patches
        for i, idx in enumerate(selected_indexes):
            completion_patches[idx] = completion_sampled_patches[i]

        return completion_patches

    def completion(self, img, certainty, ref_img):
        num_sample_patch = 4
        if self.training:  # model.train() or model.eval()
            sample_mode = "random"
        else:
            sample_mode = "all"

        # Crop to minimum area (reduce computation + prevent overfitting to all-black image restoration)
        cropped_images, cropped_mask, min_coords_list, max_coords_list = crop_ref_mask(
            img, certainty)

        # Pad image (suppress brightness reduction at image edges) + patchify
        patches, before_pad_res = self.patcher_reconstractor.pad_and_patch(
            cropped_images, cropped_mask)

        # === completion ====
        sampled_patches, selected_indexes = self.sample_patches(patches, num_sample_patch, sample_mode)

        if sample_mode == "random":
            if sampled_patches is not None:
                with torch.cuda.amp.autocast(dtype=torch.float):
                    completion_sampled_patches = self.blend_refiner(sampled_patches)
                completion_patches = self.replace_completion_patches(patches, completion_sampled_patches, selected_indexes)
            else:
                completion_patches = patches[:, :3]
        elif sample_mode == "all":
            if sampled_patches is not None:
                completion_sampled_patches = []

                mod_num = len(selected_indexes) % num_sample_patch
                for i in range(0, len(selected_indexes), num_sample_patch):
                    if len(selected_indexes) >= (i+num_sample_patch):
                        idxs = list(range(i, i+num_sample_patch))
                    else:
                        idxs = list(range(i, i+mod_num))

                    with torch.cuda.amp.autocast(dtype=torch.float):
                        _sampled_patches = sampled_patches[idxs]
                        _completion_sampled_patches = self.blend_refiner(_sampled_patches)
                        completion_sampled_patches.append(_completion_sampled_patches)

                completion_sampled_patches = torch.cat(completion_sampled_patches, dim=0)
                completion_patches = self.replace_completion_patches(patches, completion_sampled_patches, selected_indexes)
            else:
                completion_patches = patches[:, :3]
        else:
            assert False, f"{sample_mode} can't be used. Select random or all"

        # reshape back
        completion_img_list = self.patcher_reconstractor.reshape_crop(completion_patches, before_pad_res, output_c=3)

        img = pad4restore(completion_img_list, min_coords_list,
                          max_coords_list, self.origin_resolution["output"])

        if sampled_patches is not None:
            op_img = self.outpaint_fusion(ref_img, img, None)
        else:
            op_img = img + 0.0001 * self.dummy_conv(img)

        return op_img

    def _init_weights(self, module):
        for name, param in module.named_parameters():
            if 'weight' in name and param.data.dim() == 2:
                torch.nn.init.trunc_normal_(param)
