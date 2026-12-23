# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Colour transfer of the re-warp to I_ref and the re-warp sharpness gate of the generative completion."""
from typing import Dict

import cv2
import numpy as np

from completion.common import PARAMS, smoothstep


def fit_lab_affine(src: np.ndarray, dst: np.ndarray, m: np.ndarray) -> Dict:
    """Per-channel Lab mean / standard-deviation transfer ``src -> dst`` on the corresponding px ``m``.

    Both images are Gaussian-smoothed first (robust to residual misalignment); the mask is eroded by 4 px. The gain
    is clipped to PARAMS["COL_GAIN"]. Returns the identity if fewer than COL_MIN_PX px remain.
    """
    sigma = float(PARAMS["COL_SIGMA"])  # type: ignore[arg-type]
    s = cv2.GaussianBlur(src.astype(np.float32), (0, 0), sigma)
    d = cv2.GaussianBlur(dst.astype(np.float32), (0, 0), sigma)
    sl = cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    dl = cv2.cvtColor(np.clip(d, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    out: Dict = {"n": int(m.sum()), "a": [1.0, 1.0, 1.0], "b": [0.0, 0.0, 0.0], "mode": "identity"}
    if m.sum() < int(PARAMS["COL_MIN_PX"]):  # type: ignore[call-overload]
        return out
    lo, hi = PARAMS["COL_GAIN"]  # type: ignore[misc]
    modes = []
    for c in range(3):  # mean / std matching (Reinhard) on corresponding px
        x, y = sl[..., c][m], dl[..., c][m]
        a = float(np.clip(y.std() / max(x.std(), 1e-3), lo, hi))
        out["a"][c], out["b"][c] = a, float(y.mean() - a * x.mean())
        modes.append("meanstd")
    out["mode"] = ",".join(modes)
    return out


def apply_lab_affine(img: np.ndarray, t: Dict) -> np.ndarray:
    """Apply a ``fit_lab_affine`` transform to an RGB image in [0, 255]; returns float32 RGB."""
    lab = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    for c in range(3):
        lab[..., c] = t["a"][c] * lab[..., c] + t["b"][c]
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)


def sharp_gate(rew: np.ndarray, ref_img: np.ndarray, ref_m: np.ndarray) -> np.ndarray:
    """Re-warp sharpness gate ``q`` in [0, 1] (re-warp anchors only where the re-warp itself is sharp).

    q = smoothstep((HF/MF of the re-warp) / median(HF/MF of I_ref); Q_LO, Q_HI) with HF = |g - G1 g|,
    MF = |G1 g - G4 g| (both G16-smoothed); q = 1 on flat px (MF < Q_MF). A magnified or stretched re-warp is blurry
    and gets q -> 0.
    """
    sig, q_mf = float(PARAMS["Q_SIG"]), float(PARAMS["Q_MF"])  # type: ignore[arg-type]

    def ratio(im: np.ndarray):
        g = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        g1 = cv2.GaussianBlur(g, (0, 0), 1.0)
        g4 = cv2.GaussianBlur(g, (0, 0), 4.0)
        hf = cv2.GaussianBlur(np.abs(g - g1), (0, 0), sig)
        mf = cv2.GaussianBlur(np.abs(g1 - g4), (0, 0), sig)
        return hf / np.maximum(mf, 1e-3), mf

    r, mf = ratio(rew)
    rr, mfr = ratio(ref_img)
    sel = ref_m & (mfr >= q_mf)
    r_ref = float(np.median(rr[sel])) if sel.sum() > 1000 else float(np.median(rr[ref_m]))
    q = smoothstep(r / max(r_ref, 1e-3), float(PARAMS["Q_LO"]), float(PARAMS["Q_HI"]))  # type: ignore[arg-type]
    q[mf < q_mf] = 1.0
    return q.astype(np.float32)
