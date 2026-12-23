# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""PC-dense: dense backward re-warp of the photometrically corrected target (strategy S1).

FoVE-Former forward-splats the (photometrically corrected) target image onto the canvas.
The forward splat leaves 1-2 px sampling gaps (stripes) and the completion network that
fills them blurs the result. This script instead uses the exported inverse map (target
pixel coordinates splatted with the same flow/weights as the image, ``eval.py
--export-warp``), fills its small holes, smooths it, and samples the corrected target
backwards with bicubic interpolation. Where the inverse map is not trustworthy the PC
output (FoVE-Former completion) is kept.

Per pair (all parameters fixed, no per-image tuning):
  1. observed = coverage >= COV_MIN inside the convex hull
  2. fill holes of [u, v, certainty] by normalised convolution (sigma 1, 1.5, 2.5, 4 => <= ~8 px)
  3. smooth u, v with a normalised Gaussian (sigma SMOOTH) to remove the flow staircase
  4. cv2.remap(pre_blend_img, u, v, INTER_CUBIC)
  5. valid = dense & certainty >= CERT_MIN & stretch <= STRETCH_MAX & inside the target image
  6. composite: reference rectangle = exact I_ref, valid -> re-warp, else -> PC,
     FEATHER px linear feather from invalid pixels, outside hull = 0

Usage:
  python scripts/dense_warp.py --export-dir RUN/fove-former-export --pc-dir RUN/fove-former-gen/img \\
      --out-dir OUT [--ref-root PAIRS_ROOT] [--save-masks]
Outputs OUT/<name>.png (canvas size, same file name as the FoVE outputs) and OUT/stats.json.
"""
import argparse
import json
import os
import re
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

COV_MIN = 0.05          # splat coverage below this counts as a hole
FILL_SIGMAS = (1.0, 1.5, 2.5, 4.0)
FILL_THR = 0.15         # normalised-convolution support needed to fill a hole pixel
SMOOTH = 2.0            # Gaussian sigma (px) for smoothing the inverse map
CERT_MIN = 0.3          # warped certainty threshold
STRETCH_MAX = 4.0       # max singular value ratio of the inverse-map Jacobian (and its inverse)
FEATHER = 8.0           # px
REF_HW = (1080, 1920)


def nconv_fill(chans: np.ndarray, weight: np.ndarray, allow: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fill pixels with weight 0 inside ``allow`` from nearby observed pixels (normalised convolution).

    chans: (H, W, C) float32, weight: (H, W) float32 in {0, 1}. Returns (filled chans, filled mask).
    """
    out = chans.copy()
    w = weight.copy()
    filled = np.zeros(allow.shape, bool)
    for s in FILL_SIGMAS:
        num = cv2.GaussianBlur(out * w[..., None], (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)
        cand = allow & (w == 0) & (den > FILL_THR)
        out[cand] = num[cand] / den[cand][:, None]
        w[cand] = 1.0
        filled |= cand
    return out, filled


def smooth_masked(chans: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(chans * m[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    out = chans.copy()
    ok = mask & (den > 1e-3)
    out[ok] = num[ok] / den[ok][:, None]
    return out


def stretch_map(u: np.ndarray, v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Max of (s_max, 1/s_min) of the inverse-map Jacobian; inf where folded or undefined."""
    uu = np.where(mask, u, np.nan)
    vv = np.where(mask, v, np.nan)
    uy, ux = np.gradient(uu)
    vy, vx = np.gradient(vv)
    a = ux * ux + vx * vx
    b = ux * uy + vx * vy
    c = uy * uy + vy * vy
    tr = a + c
    disc = np.sqrt(np.maximum((a - c) ** 2 + 4 * b * b, 0))
    s_max = np.sqrt(np.maximum((tr + disc) / 2, 0))
    s_min = np.sqrt(np.maximum((tr - disc) / 2, 0))
    det = ux * vy - uy * vx
    st = np.maximum(s_max, 1.0 / np.maximum(s_min, 1e-6))
    st[~np.isfinite(st) | (det <= 0)] = np.inf
    return st


def dense_warp_pair(npz_path: str, pc: np.ndarray, ref: Optional[np.ndarray]) -> Tuple[np.ndarray, Dict, Dict]:
    d = np.load(npz_path)
    inv = d["inv_map"].astype(np.float32)               # (2, h, w)
    cov = d["coverage"].astype(np.float32)
    wc = d["warp_certainty"].astype(np.float32)
    hull = d["hull"].astype(bool)
    pre = np.ascontiguousarray(d["pre_blend_img"].astype(np.float32).transpose(1, 2, 0) * 255.0)
    y0, y1, x0, x1 = [int(x) for x in d["bbox"]]
    H, W = [int(x) for x in d["canvas_hw"]]
    if pc.shape[:2] != (H, W):
        raise ValueError(f"PC size {pc.shape[:2]} != canvas {(H, W)} for {npz_path}")
    th, tw = pre.shape[:2]
    ry0, rx0 = (H - REF_HW[0]) // 2, (W - REF_HW[1]) // 2
    REF = np.zeros((H, W), bool)
    REF[ry0:ry0 + REF_HW[0], rx0:rx0 + REF_HW[1]] = True
    sl = (slice(y0, y1), slice(x0, x1))
    refc = REF[sl]
    E = hull & ~refc

    obs = hull & (cov >= COV_MIN)
    chans = np.stack([inv[0], inv[1], wc], -1)
    chans[~obs] = 0
    filled_chans, filled = nconv_fill(chans, obs.astype(np.float32), hull)
    dense = obs | filled
    uv = smooth_masked(filled_chans[..., :2], dense, SMOOTH)
    u, v, cert = uv[..., 0], uv[..., 1], filled_chans[..., 2]
    st = stretch_map(u, v, dense)
    inside = (u >= -0.5) & (u <= tw - 0.5) & (v >= -0.5) & (v <= th - 0.5)
    valid = E & dense & (cert >= CERT_MIN) & (st <= STRETCH_MAX) & inside

    mx = np.where(dense, u, -10).astype(np.float32)
    my = np.where(dense, v, -10).astype(np.float32)
    rew = cv2.remap(pre, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Feather: weight grows linearly with the distance from invalid pixels of E.
    not_invalid = (~(E & ~valid)).astype(np.uint8)
    dist = cv2.distanceTransform(not_invalid, cv2.DIST_L2, 5)
    alpha = np.clip(dist / FEATHER, 0, 1) * valid
    pcc = pc[sl].astype(np.float32)
    comp = alpha[..., None] * rew + (1 - alpha[..., None]) * pcc

    out = np.zeros((H, W, 3), np.uint8)
    out[sl] = np.clip(np.rint(comp), 0, 255).astype(np.uint8)
    full_hull = np.zeros((H, W), bool)
    full_hull[sl] = hull
    out[~full_hull] = 0
    out[REF] = (ref if ref is not None else pc[REF].reshape(REF_HW + (3,))).reshape(-1, 3)
    assert np.array_equal(out[REF].reshape(REF_HW + (3,)), ref if ref is not None else pc[REF].reshape(REF_HW + (3,)))
    assert not out[~full_hull].any()

    nE = max(int(E.sum()), 1)
    stats = {"E_px": int(E.sum()), "obs_frac": float((obs & E).sum() / nE),
             "dense_frac": float((dense & E).sum() / nE), "valid_frac": float(valid.sum() / nE),
             "alpha_mean_E": float(alpha[E].mean()) if E.any() else 0.0,
             "rej_cert": float((E & dense & (cert < CERT_MIN)).sum() / nE),
             "rej_stretch": float((E & dense & (st > STRETCH_MAX)).sum() / nE),
             "rej_outside": float((E & dense & ~inside).sum() / nE)}
    masks = {"bbox": (y0, y1, x0, x1), "valid": valid, "dense": dense, "alpha": alpha, "E": E}
    return out, stats, masks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", required=True, help="fove-former-export/ of an eval.py --export-warp run")
    ap.add_argument("--pc-dir", required=True, help="PC outputs (fove-former-gen/img), same file names")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref-root", default=None,
                    help="Optional pairs root (<root>/<id>/ref.jpg); default: reference pixels from the PC output")
    ap.add_argument("--ids", nargs="*", default=None, help="Only these pair ids (e.g. 00478_000063)")
    ap.add_argument("--save-masks", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stats_all = {}
    for f in sorted(os.listdir(args.export_dir)):
        if not f.endswith(".npz"):
            continue
        name = f[:-4]
        m = re.search(r"\d{5}_\d{6}", name)
        pid = m.group(0) if m else name
        if args.ids and pid not in args.ids:
            continue
        pc_path = os.path.join(args.pc_dir, name + ".png")
        if not os.path.exists(pc_path):
            raise FileNotFoundError(pc_path)
        pc = np.asarray(Image.open(pc_path).convert("RGB"))
        ref = None
        if args.ref_root:
            rp = os.path.join(args.ref_root, pid, "ref.jpg")
            if not os.path.exists(rp):
                raise FileNotFoundError(rp)
            ref = np.asarray(Image.open(rp).convert("RGB"))
            if ref.shape[:2] != REF_HW:
                raise ValueError(f"reference {rp} is not {REF_HW}")
        out, st, masks = dense_warp_pair(os.path.join(args.export_dir, f), pc, ref)
        Image.fromarray(out).save(os.path.join(args.out_dir, name + ".png"), compress_level=1)
        if args.save_masks:
            md = os.path.join(args.out_dir, "masks")
            os.makedirs(md, exist_ok=True)
            vis = np.zeros(masks["valid"].shape + (3,), np.uint8)
            vis[masks["E"]] = (90, 0, 0)                    # E, invalid -> PC (dark red)
            vis[masks["E"] & masks["dense"]] = (200, 120, 0)  # dense but rejected (orange)
            vis[masks["valid"]] = (0, 160, 0)               # re-warped (green)
            Image.fromarray(vis).save(os.path.join(md, pid + "_valid.png"))
        stats_all[pid] = st
        print(pid, {k: round(v, 4) for k, v in st.items()}, flush=True)
    with open(os.path.join(args.out_dir, "stats.json"), "w") as fh:
        json.dump({"params": {"COV_MIN": COV_MIN, "FILL_SIGMAS": FILL_SIGMAS, "FILL_THR": FILL_THR,
                              "SMOOTH": SMOOTH, "CERT_MIN": CERT_MIN, "STRETCH_MAX": STRETCH_MAX,
                              "FEATHER": FEATHER}, "pairs": stats_all}, fh, indent=1)


if __name__ == "__main__":
    main()
