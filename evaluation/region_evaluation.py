# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Region-wise PSNR evaluation (overlapping vs. newly expanded regions).

For each test pair, the target-side valid mask M_trg (``raw_mask``) or the
convex-hull mask (``convex_mask``) is split into
  * the overlapping region:  M_trg AND M_ref        (M_trg ∩ M_ref)
  * the expanded region:     M_trg AND NOT M_ref    (M_FP − M_ref)
where M_ref is the reference-image footprint (1920x1080) at the center of the
7424x4176 output canvas. Only pixels that the method actually predicted (non-black) are
evaluated, so that methods with different output footprints are compared
under identical valid-pixel masking.

Example:
    python evaluation/region_evaluation.py \
        --gt-dir evaluation/results/city_easy_jpg/gt \
        --pred-dir evaluation/results/city_easy_jpg/fove-former-geo-high/img \
        --pred-ext .png --method fove-former-geo-high \
        --output region_eval_fove-former-geo-high.csv
"""

import argparse
import os
import sys
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio as psnr

# Output canvas (H, W) and the centered reference-image footprint (H, W).
CANVAS_H, CANVAS_W = 4176, 7424
REF_H, REF_W = 1080, 1920
MIN_PIXELS = 100
MASK_TYPES = ("raw_mask", "convex_mask")


def make_ref_mask() -> np.ndarray:
    mask = np.zeros((CANVAS_H, CANVAS_W), dtype=bool)
    y0 = (CANVAS_H - REF_H) // 2
    x0 = (CANVAS_W - REF_W) // 2
    mask[y0:y0 + REF_H, x0:x0 + REF_W] = True
    return mask


REF_MASK = make_ref_mask()


def read_bin_as_bool_array(filepath: str) -> np.ndarray:
    """Read a bit-packed binary mask (.bin) produced for the test split."""
    with open(filepath, "rb") as f:
        shape = tuple(np.load(f, allow_pickle=True))
        packed = np.frombuffer(f.read(), dtype=np.uint8)
    h, w = shape
    bits = np.unpackbits(packed)[: h * w]
    return bits.reshape(shape).astype(bool)


def pad_to_center(image: Image.Image, mask: Image.Image) -> Optional[Image.Image]:
    """Place a near-input-resolution output on the canvas, centered on its mask."""
    ys, xs = np.where(np.array(mask) == 255)
    if ys.size == 0:
        return None
    cy = (ys.min() + ys.max()) // 2
    cx = (xs.min() + xs.max()) // 2
    pad_left = max(CANVAS_W // 2 - cx, 0)
    pad_top = max(CANVAS_H // 2 - cy, 0)
    pad_right = CANVAS_W - image.width - pad_left
    pad_bottom = CANVAS_H - image.height - pad_top
    if pad_right < 0 or pad_bottom < 0:
        return None
    return ImageOps.expand(image, (pad_left, pad_top, pad_right, pad_bottom), fill=0)


def masked_psnr(gt: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> Optional[float]:
    if mask.sum() < MIN_PIXELS:
        return None
    return float(psnr(gt[mask], pred[mask], data_range=255))


def load_prediction(fname: str, args: argparse.Namespace) -> Optional[np.ndarray]:
    stem = os.path.splitext(fname)[0]
    path = os.path.join(args.pred_dir, stem + args.pred_ext)
    if not os.path.exists(path):
        return None
    image = Image.open(path).convert("RGB")
    if args.resize_to_canvas:
        return np.array(image.resize((CANVAS_W, CANVAS_H)))
    if args.pred_mask_dir is not None:
        mask_path = os.path.join(args.pred_mask_dir, stem + args.pred_mask_ext)
        if not os.path.exists(mask_path):
            return None
        padded = pad_to_center(image, Image.open(mask_path).convert("L"))
        return None if padded is None else np.array(padded)
    return np.array(image)


def evaluate_file(task: Tuple[str, argparse.Namespace]) -> List[Dict[str, object]]:
    fname, args = task
    gt_path = os.path.join(args.gt_dir, "img", fname)
    if not os.path.exists(gt_path):
        return []
    gt_img = np.array(Image.open(gt_path).convert("RGB"))

    pred_img = load_prediction(fname, args)
    if pred_img is None or pred_img.shape[:2] != gt_img.shape[:2]:
        return []
    pred_valid = np.any(pred_img > 0, axis=-1)

    rows: List[Dict[str, object]] = []
    for mask_type in MASK_TYPES:
        mask_path = os.path.join(args.gt_dir, mask_type, os.path.splitext(fname)[0] + ".bin")
        if not os.path.exists(mask_path):
            continue
        gt_mask = read_bin_as_bool_array(mask_path)
        overlap = gt_mask & REF_MASK & pred_valid
        expanded = gt_mask & ~REF_MASK & pred_valid
        rows.append({
            "filename": fname,
            "method": args.method,
            "mask_type": mask_type,
            "overlap_psnr": masked_psnr(gt_img, pred_img, overlap),
            "expanded_psnr": masked_psnr(gt_img, pred_img, expanded),
            "overlap_pixels": int(overlap.sum()),
            "expanded_pixels": int(expanded.sum()),
        })
    return rows


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt-dir", required=True,
                   help="Directory containing img/, raw_mask/ and convex_mask/ of the test split")
    p.add_argument("--pred-dir", required=True, help="Directory of predicted images")
    p.add_argument("--pred-ext", default=".png", help="Extension of predicted images")
    p.add_argument("--method", default="method", help="Method name written to the CSV")
    p.add_argument("--pred-mask-dir", default=None,
                   help="Optional validity masks of near-input-resolution outputs; "
                        "predictions are then centered on the canvas")
    p.add_argument("--pred-mask-ext", default=".png")
    p.add_argument("--resize-to-canvas", action="store_true",
                   help="Resize predictions to the canvas size instead of padding")
    p.add_argument("--files", nargs="*", default=None, help="Evaluate only these file names")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output", required=True, help="Output CSV path")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    img_dir = os.path.join(args.gt_dir, "img")
    if not os.path.isdir(img_dir):
        print(f"Ground-truth image directory not found: {img_dir}", file=sys.stderr)
        return 1
    if not os.path.isdir(args.pred_dir):
        print(f"Prediction directory not found: {args.pred_dir}", file=sys.stderr)
        return 1

    fnames = args.files or sorted(f for f in os.listdir(img_dir) if f.endswith(".jpg"))
    tasks = [(f, args) for f in fnames]
    rows: List[Dict[str, object]] = []
    with Pool(processes=max(1, args.workers)) as pool:
        for result in pool.imap_unordered(evaluate_file, tasks, chunksize=4):
            rows.extend(result)

    if not rows:
        print("No pairs were evaluated (check paths and extensions).", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows).sort_values(["mask_type", "filename"])
    df.to_csv(args.output, index=False)
    summary = df.groupby("mask_type")[["overlap_psnr", "expanded_psnr"]].mean()
    print(f"Evaluated {df['filename'].nunique()} pairs -> {args.output}")
    print(summary.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
