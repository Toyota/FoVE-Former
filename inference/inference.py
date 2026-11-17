# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from tqdm import tqdm
from pathlib import Path
import time
from thop import profile
from inference.result_saver import save_image, save_image_array, fname_unique, get_convex_mask


def to_cuda(batch):
    batch["rgb"][(0, 1)] = batch["rgb"][(0, 1)].cuda()
    batch["rgb"][(0, 0)] = batch["rgb"][(0, 0)].cuda()

    return batch


def eval_step(train_batch, model, save_dir=None, dtype=torch.float, test_model_cost=False, **kwargs):
    if test_model_cost:
        torch.cuda.synchronize()
        start = time.time()

        with torch.cuda.amp.autocast(dtype=dtype):
            with torch.no_grad():
                out = model(train_batch)

        torch.cuda.synchronize()
        inference_time = time.time() - start

        macs, params = profile(model, inputs=(train_batch,))
    else:
        with torch.cuda.amp.autocast(dtype=dtype):
            with torch.no_grad():
                out = model(train_batch)
        inference_time, macs, params = None, None, None

    return out, inference_time, macs, params


def save_warp_export(save_dir, export, hull, fnames, resize_res=None):
    """Save the dense-warp export (``--export-warp``) as one compressed .npz per pair.

    Canvas-sized maps are cropped to the bounding box of ``hull`` (convex hull of the FP
    output including the reference rectangle). Coordinates in ``inv_map`` are pixel
    coordinates (x, y) in ``pre_blend_img`` (the photometrically corrected target that is
    forward-warped by FoVE-Former). Maps are stored at the native canvas resolution even if
    ``resize_res`` is given (it is recorded for reference).
    """
    os.makedirs(save_dir, exist_ok=True)
    for b in range(hull.shape[0]):
        hull_b = hull[b, 0] > 0.5
        if torch.count_nonzero(hull_b).item() == 0:
            print(f"{fnames[b]}: empty hull, warp export skipped")
            continue
        ys = torch.nonzero(hull_b.any(dim=1)).flatten()
        xs = torch.nonzero(hull_b.any(dim=0)).flatten()
        y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
        crop = (slice(y0, y1), slice(x0, x1))
        path = os.path.join(save_dir, fnames[b].replace(".jpg", "").replace(".png", "") + ".npz")
        np.savez_compressed(
            path,
            inv_map=export["inv_map"][b][(slice(None),) + crop].float().cpu().numpy(),
            coverage=export["coverage"][b, 0][crop].half().cpu().numpy(),
            warp_certainty=export["warp_certainty"][b, 0][crop].half().cpu().numpy(),
            hull=hull_b[crop].cpu().numpy(),
            pre_blend_img=export["pre_blend_img"][b].half().cpu().numpy(),
            bbox=np.array([y0, y1, x0, x1], dtype=np.int64),
            canvas_hw=np.array(hull.shape[2:], dtype=np.int64),
            resize_res=np.array(resize_res if resize_res is not None else hull.shape[2:], dtype=np.int64),
        )


def eval_iteration(batch, model, save_dir, ref_img_mask, fnames, resize_res=None, test_model_cost=False):
    batch = to_cuda(batch)
    eval_result, inference_time, macs, params = eval_step(train_batch=batch, model=model,
                                                          save_dir=save_dir, test_model_cost=test_model_cost)

    if not test_model_cost:
        _inputs = [batch["rgb"][(0, 0)], batch["rgb"][(0, 1)]]
        cert_raw = (eval_result["intermidate"]["op_certainty"] - ref_img_mask > 0).float()

        _save_dir = os.path.join(save_dir, "fove-former-geo", "img")
        fnames = fname_unique(fnames, _save_dir)
        if resize_res is not None:
            eval_result["intermidate"]["op_img"] = F.interpolate(eval_result["intermidate"]["op_img"], size=resize_res,
                                                                 mode="area")
        save_image(_save_dir, eval_result["intermidate"]["op_img"], fnames=fnames)
        save_image_array(_save_dir, eval_result["intermidate"]["op_img"], inputs=_inputs, fnames=fnames)

        _save_dir = os.path.join(save_dir, "fove-former-geo", "certainty")
        if resize_res is not None:
            eval_result["intermidate"]["op_certainty"] = F.interpolate(eval_result["intermidate"]["op_certainty"],
                                                                       size=resize_res, mode="area")

        save_image(_save_dir, eval_result["intermidate"]["op_certainty"], fnames=fnames)
        save_image_array(_save_dir, eval_result["intermidate"]["op_certainty"], inputs=_inputs, fnames=fnames)

        if torch.count_nonzero(cert_raw).item() != 0:
            cert_convex = get_convex_mask(cert_raw)
            cert_convex = torch.clamp(cert_convex + ref_img_mask, min=0, max=1)
            if "export" in eval_result["intermidate"]:
                save_warp_export(os.path.join(save_dir, "fove-former-export"),
                                 eval_result["intermidate"]["export"], cert_convex, fnames, resize_res)
            completion_convex = eval_result["completion"]["completion_img"] * cert_convex

            if resize_res is not None:
                cert_convex = F.interpolate(cert_convex, size=resize_res, mode="area")
                completion_convex = F.interpolate(completion_convex, size=resize_res, mode="area")

            _save_dir = os.path.join(save_dir, "fove-former-gen", "certainty_convex")
            save_image(_save_dir, cert_convex, fnames=fnames)
            save_image_array(_save_dir, cert_convex, inputs=_inputs, fnames=fnames)

            _save_dir = os.path.join(save_dir, "fove-former-gen", "img")
            save_image(_save_dir, completion_convex, fnames=fnames)
            save_image_array(_save_dir, completion_convex, inputs=_inputs, fnames=fnames)
        else:
            print(f"{fnames} can't make convex mask!!")
            _save_dir = os.path.join(save_dir, "fove-former-gen", "certainty_convex")
            with open(os.path.join(_save_dir, fnames[0].replace(".jpg", "_fail.txt")), "w"):
                pass  # Do not write anything
            _save_dir = os.path.join(save_dir, "fove-former-gen", "img")
            with open(os.path.join(_save_dir, fnames[0].replace(".jpg", "_fail.txt")), "w"):
                pass  # Do not write anything
            if resize_res is not None:
                saved_img = F.interpolate(eval_result["completion"]["completion_img"], size=resize_res, mode="area")
            else:
                saved_img = eval_result["completion"]["completion_img"]
            save_image(_save_dir, saved_img, fnames=fnames)

        _save_dir = os.path.join(save_dir, "fove-former-gen", "img_wo_mask")
        if resize_res is not None:
            eval_result["completion"]["completion_img"] = F.interpolate(eval_result["completion"]["completion_img"], size=resize_res,
                                                                mode="area"
                                                                )
        save_image(_save_dir, eval_result["completion"]["completion_img"], fnames=fnames)
        save_image_array(_save_dir, eval_result["completion"]["completion_img"], inputs=_inputs, fnames=fnames)

    return inference_time, macs, params


def eval_epoch(
    dataloader=None,
    model=None,
    save_dir=None,
    demo_file=None,
    test_model_cost=False
):

    origin_resolution = {"input": [1080, 1920], "output": [4176, 7424]}
    h1, w1 = origin_resolution["output"]
    h2, w2 = origin_resolution["input"]
    # padding_left,padding_right, padding_top, padding_bottom
    _pad = [(w1-w2)//2, (w1-w2)//2, (h1-h2)//2, (h1-h2)//2]
    with torch.no_grad():
        ref_img_mask = F.pad(torch.ones(1, 1, h2, w2).to(
            "cuda"), _pad, "constant", 0)

    model.eval()
    if dataloader is not None:
        if test_model_cost:
            print("Test model cost:", test_model_cost)
            total_inference_time = 0.0
            total_macs = 0.0
            count = 0
            for batch in tqdm(dataloader, mininterval=5.0, disable=not (dist.get_rank() == 0)):
                if count >= len(dataloader):  # 100:  # Evaluate only 100 iterations
                    break
                fnames = [f"{Path(fname).parents[2].name}_{Path(fname).name[4:]}"
                          for fname in batch["filename"][(0, 0)]]
                it_time, it_macs, params = eval_iteration(batch, model, save_dir, ref_img_mask,
                                                          fnames, test_model_cost=test_model_cost)
                total_inference_time += it_time
                total_macs = total_macs + it_macs if isinstance(it_macs, float) else None
                count += 1
            if dist.get_rank() == 0 and count > 0:
                avg_inference_time = total_inference_time / count
                avg_macs = total_macs / count if isinstance(total_macs, float) else None
                metrics_results = (
                    f"Average Inference Time per iteration (over {count} iters): {avg_inference_time:.6f} sec\n"
                    f"Average macs per iteration (over {count} iters): {avg_macs}\n"
                    f"Model Parameter Count: {params}\n"
                )
                with open(os.path.join(save_dir, "eval_metrics.txt"), "w") as f:
                    f.write(metrics_results)
        else:
            # If not evaluating model cost, run normal eval_iteration
            for batch in tqdm(dataloader, mininterval=5.0, disable=not (dist.get_rank() == 0)):
                fnames = [f"{Path(fname).parents[2].name}_{Path(fname).name[4:]}"
                          for fname in batch["filename"][(0, 0)]]
                _ = eval_iteration(batch, model, save_dir, ref_img_mask, fnames)

    if demo_file is not None:
        from demo.demo_processor import process_demo
        process_demo(demo_file, model, save_dir, origin_resolution, ref_img_mask, eval_iteration)
