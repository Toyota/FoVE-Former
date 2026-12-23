# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Fidelity-oriented evaluation of FoVE outputs (GeoMask and margin-cropped metrics).

For every test pair and every ground-truth mask type (``raw_mask`` for the FP
task, ``convex_mask`` for the PC task), the evaluation mask M_y is the union of
the stored mask (target-side valid mask M_trg, or its convex hull) and the
reference-image footprint M_ref. Metrics:

* ``mPSNR`` (GeoMask-PSNR): PSNR over the pixels inside M, computed in the
  bounding box of M.
* ``cPSNR@r`` / ``cSSIM@r`` / ``cLPIPS@r``: the bounding box of M is enlarged by
  a margin of ``r/2`` of its width/height on each side, the ground truth outside
  M is set to black, and the metric is computed over the whole crop. Content
  predicted outside the valid region is therefore penalized. ``r = 0`` uses the
  bounding box without margin. The paper reports ``r = 0.2``.

Example:
    python evaluation/evaluation.py \
        --gt-dir data/eval/city_easy_jpg/gt \
        --pred-dir result_test/<run>/fove-former-geo/img \
        --method fove-former-geo --output eval_fove-former-geo.csv
"""

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Output canvas (H, W) and the centered reference-image footprint (H, W).
CANVAS_H, CANVAS_W = 4176, 7424
REF_H, REF_W = 1080, 1920
MASK_TYPES = ("raw_mask", "convex_mask")
ALL_METRICS = ("PSNR", "SSIM", "LPIPS")


def make_ref_mask() -> np.ndarray:
    mask = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    y0 = (CANVAS_H - REF_H) // 2
    x0 = (CANVAS_W - REF_W) // 2
    mask[y0:y0 + REF_H, x0:x0 + REF_W] = 1
    return mask


def load_image(path: str) -> Image.Image:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except OSError as e:
        raise RuntimeError(f"Failed to load image (corrupted or unsupported): {path}") from e


def read_bin_mask(path: str) -> np.ndarray:
    """Read a bit-packed binary mask (.bin) as a uint8 array of 0/1."""
    with open(path, "rb") as f:
        shape = tuple(np.load(f, allow_pickle=True))
        packed = np.frombuffer(f.read(), dtype=np.uint8)
    h, w = shape
    return np.unpackbits(packed)[: h * w].reshape(shape)


def pad_to_center(image: Image.Image, mask: Image.Image) -> Image.Image:
    """Place a near-input-resolution output on the canvas, centered on its validity mask."""
    ys, xs = np.where(np.array(mask) == 255)
    if ys.size == 0:
        raise ValueError("Prediction mask is empty")
    cy = (ys.min() + ys.max()) // 2
    cx = (xs.min() + xs.max()) // 2
    pad_left = max(CANVAS_W // 2 - cx, 0)
    pad_top = max(CANVAS_H // 2 - cy, 0)
    pad_right = CANVAS_W - image.width - pad_left
    pad_bottom = CANVAS_H - image.height - pad_top
    if pad_right < 0 or pad_bottom < 0:
        raise ValueError("Prediction does not fit on the evaluation canvas")
    return ImageOps.expand(image, (pad_left, pad_top, pad_right, pad_bottom), fill=0)


def crop_with_mask(
    gt: Image.Image, pred: Image.Image, mask: np.ndarray, margin_ratio: float = 0.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop GT, prediction, and mask to the bounding box of the mask (plus margin)."""
    ys, xs = np.where(mask == np.max(mask))
    min_y, max_y = ys.min(), ys.max()
    min_x, max_x = xs.min(), xs.max()

    if margin_ratio != 0:
        width, height = max_x - min_x, max_y - min_y
        margin_x = int(width * 0.5 * margin_ratio)
        margin_y = int(height * 0.5 * margin_ratio)
        margin_x = min(margin_x, min_x, CANVAS_W - max_x)
        margin_y = min(margin_y, min_y, CANVAS_H - max_y)
        min_x, max_x = min_x - margin_x, max_x + margin_x
        min_y, max_y = min_y - margin_y, max_y + margin_y

    box = (min_x, min_y, max_x + 1, max_y + 1)
    return (
        np.array(gt.crop(box)),
        np.array(pred.crop(box)),
        np.array(Image.fromarray(mask).crop(box)),
    )


class LpipsMetric:
    """Lazily constructed LPIPS (VGG) metric."""

    def __init__(self, device: str) -> None:
        import lpips
        import torch

        self._torch = torch
        self.device = device
        self.model = lpips.LPIPS(net="vgg").to(device)

    def __call__(self, a: np.ndarray, b: np.ndarray) -> float:
        t = self._torch
        to_tensor = lambda x: t.tensor((x / 255 - 0.5) * 2).to(self.device).float().permute(2, 0, 1)[None]
        with t.no_grad():
            return self.model.forward(to_tensor(a), to_tensor(b)).item()


def compute_metrics(
    pred: Image.Image,
    gt: Image.Image,
    mask: np.ndarray,
    metrics: Sequence[str],
    margin_ratio: float,
    lpips_metric: Optional[LpipsMetric],
) -> Dict[str, float]:
    gt0, pred0, mask0 = crop_with_mask(gt, pred, mask)
    gtx, predx, maskx = crop_with_mask(gt, pred, mask, margin_ratio=margin_ratio)
    gt0_masked = gt0 * mask0[:, :, None]
    gtx_masked = gtx * maskx[:, :, None]
    tag = f"{margin_ratio:.1f}"

    out: Dict[str, float] = {}
    if "PSNR" in metrics:
        valid = mask0.astype(bool)
        out["mPSNR"] = psnr(gt0_masked[valid], pred0[valid], data_range=255)
        out[f"cPSNR@{tag}"] = psnr(gtx_masked, predx, data_range=255)
    if "SSIM" in metrics and gt0.shape[0] > 7 and gt0.shape[1] > 7:
        out["cSSIM@0"] = ssim(gt0_masked, pred0, data_range=255, channel_axis=2)
        out[f"cSSIM@{tag}"] = ssim(gtx_masked, predx, data_range=255, channel_axis=2)
    if "LPIPS" in metrics and lpips_metric is not None:
        out["cLPIPS@0"] = lpips_metric(gt0_masked, pred0)
        out[f"cLPIPS@{tag}"] = lpips_metric(gtx_masked, predx)
    return out


def load_prediction(fname: str, args: argparse.Namespace) -> Optional[Image.Image]:
    stem = os.path.splitext(fname)[0]
    path = os.path.join(args.pred_dir, stem + args.pred_ext)
    if not os.path.exists(path):
        return None
    image = load_image(path)
    if args.pred_mask_dir is not None:
        mask = Image.open(os.path.join(args.pred_mask_dir, stem + args.pred_mask_ext)).convert("L")
        image = pad_to_center(image, mask)
    if args.resize_to_canvas:
        image = image.resize((CANVAS_W, CANVAS_H))
    return image


def evaluate(args: argparse.Namespace) -> pd.DataFrame:
    img_dir = os.path.join(args.gt_dir, "img")
    fnames = args.files or sorted(f for f in os.listdir(img_dir) if f.endswith(".jpg"))
    lpips_metric = LpipsMetric(args.device) if "LPIPS" in args.metrics else None
    ref_mask = make_ref_mask()

    rows: List[Dict[str, object]] = []
    for i, fname in enumerate(fnames, start=1):
        pred = load_prediction(fname, args)
        if pred is None:
            print(f"[skip] prediction not found for {fname}", file=sys.stderr)
            continue
        gt = load_image(os.path.join(img_dir, fname))
        stem = os.path.splitext(fname)[0]
        for mask_type in MASK_TYPES:
            mask_path = os.path.join(args.gt_dir, mask_type, stem + ".bin")
            if not os.path.exists(mask_path):
                continue
            mask = np.clip(read_bin_mask(mask_path) + ref_mask, 0, 1).astype(np.uint8)
            row: Dict[str, object] = {"filename": fname, "method": args.method, "mask_type": mask_type}
            if mask.sum() > 0:
                row.update(compute_metrics(pred, gt, mask, args.metrics, args.margin_ratio, lpips_metric))
            rows.append(row)
        if i % 100 == 0:
            print(f"{i}/{len(fnames)} pairs evaluated")
    return pd.DataFrame(rows)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt-dir", required=True,
                   help="Directory containing img/, raw_mask/ and convex_mask/ of the test split")
    p.add_argument("--pred-dir", required=True, help="Directory of predicted images")
    p.add_argument("--pred-ext", default=".png", help="Extension of predicted images")
    p.add_argument("--method", default="method", help="Method name written to the CSV")
    p.add_argument("--metrics", nargs="+", default=list(ALL_METRICS), choices=ALL_METRICS)
    p.add_argument("--margin-ratio", type=float, default=0.2, help="Crop margin ratio r for c*@r metrics")
    p.add_argument("--pred-mask-dir", default=None,
                   help="Optional validity masks of near-input-resolution outputs; "
                        "predictions are then centered on the canvas")
    p.add_argument("--pred-mask-ext", default=".png")
    p.add_argument("--resize-to-canvas", action="store_true",
                   help="Resize predictions to the canvas size")
    p.add_argument("--files", nargs="*", default=None, help="Evaluate only these file names")
    p.add_argument("--device", default="cuda", help="Device for LPIPS (cuda or cpu)")
    p.add_argument("--output", required=True, help="Output CSV path")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    for d in (os.path.join(args.gt_dir, "img"), args.pred_dir):
        if not os.path.isdir(d):
            print(f"Directory not found: {d}", file=sys.stderr)
            return 1
    df = evaluate(args)
    if df.empty:
        print("No pairs were evaluated (check paths and extensions).", file=sys.stderr)
        return 1
    df.to_csv(args.output, index=False)
    summary = df.drop(columns=["filename", "method"]).groupby("mask_type").mean()
    print(f"Evaluated {df['filename'].nunique()} pairs -> {args.output}")
    print(summary.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
