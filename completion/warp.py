# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Re-warp maps, soft re-warp confidence and the de-seamed multiband base composite of the generative completion.

Everything here is deterministic CPU code. ``compute_maps`` is the soft-confidence version of PC-dense: the same
inverse map and thresholds as ``scripts/dense_warp.py`` define the "strict" (green) set, and a soft weight ``w`` in
[0, 1] (certainty / stretch / photometric ramps, ~40 px inward feather) says how far the re-warp can be trusted.
"""
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.fft import dctn, idctn

from completion.common import CANVAS_H, CANVAS_W, dense_warp, ref_mask, smoothstep

SOFT: Dict[str, Any] = {
    "CERT_RAMP": (0.05, 0.30),      # smoothstep of warp certainty (PC-dense threshold 0.3 = top of the ramp)
    "STRETCH_RAMP": (4.0, 8.0),     # 1 - smoothstep of stretch (PC-dense threshold 4 = start of the ramp)
    "PHOTO_RAMP": (20.0, 40.0),     # 1 - smoothstep of |LF8(rewarp) - LF8(PC)| on the non-strict px
    "FEATHER_SIGMA": 16.0,          # w = clip(2 G_sigma(w_raw) - 1, 0, 1) * w_raw  (~40 px inward ramp)
    "HF_RAMP": (0.05, 0.25),        # high bands come from the re-warp where w_raw >= 0.25 (weakly valid)
    "HF_FEATHER_SIGMA": 8.0,
    "PYR_LEVELS": 6,
    "PYR_HF_LEVELS": 3,             # levels 0..2 (detail < ~8 px) use the HF weight
}
# Seam removal of the 256 px FoVE generation-tile grid.
PERIOD, HALF, BAND, MIN_SCORE, MIN_LINES = 256, 2, 4, 1.5, 3


def lowpass(img: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised Gaussian low-pass: pixels with w=0 do not leak into the result."""
    num = cv2.GaussianBlur(img * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    return num / np.maximum(den, 1e-3)[..., None]


def remap_cubic(pre: np.ndarray, u: np.ndarray, v: np.ndarray, ok: np.ndarray) -> np.ndarray:
    mx = np.where(ok, u, -10).astype(np.float32)
    my = np.where(ok, v, -10).astype(np.float32)
    return cv2.remap(pre, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def warp_maps(inv: np.ndarray, cov: np.ndarray, wc: np.ndarray, allow: np.ndarray) -> Dict[str, np.ndarray]:
    """PC-dense steps 1-3 on the export window: observed px, normalised-convolution fill, smoothing, stretch."""
    obs = allow & (cov >= dense_warp.COV_MIN)
    chans = np.stack([inv[0], inv[1], wc], -1)
    chans[~obs] = 0
    fch, filled = dense_warp.nconv_fill(chans, obs.astype(np.float32), allow)
    dense = obs | filled
    uv = dense_warp.smooth_masked(fch[..., :2], dense, dense_warp.SMOOTH)
    u, v, cert = uv[..., 0], uv[..., 1], fch[..., 2]
    st = dense_warp.stretch_map(u, v, dense)
    return {"obs": obs, "dense": dense, "u": u, "v": v, "cert": cert, "st": st}


def feather_in(w_raw: np.ndarray, sigma: float) -> np.ndarray:
    """Inward feather: 0 at the support border, ~1 deep inside; small islands (< ~sigma) fade out."""
    g = cv2.GaussianBlur(w_raw.astype(np.float32), (0, 0), sigma)
    return (np.clip(2.0 * g - 1.0, 0.0, 1.0) * w_raw).astype(np.float32)


def load_export(npz_path: str) -> Dict[str, np.ndarray]:
    """Read the arrays of an ``eval.py --export-warp`` file that the completion needs."""
    keys = ("inv_map", "coverage", "warp_certainty", "hull", "pre_blend_img", "bbox")
    with np.load(npz_path) as d:
        missing = [k for k in keys if k not in d.files]
        if missing:
            raise KeyError(f"{npz_path} lacks {missing}; was it written by eval.py --export-warp?")
        return {k: d[k] for k in keys}


def target_image(exp: Dict[str, np.ndarray]) -> np.ndarray:
    """Photometrically corrected target (pre-blend image) as float32 RGB in [0, 255], shape (h, w, 3)."""
    return np.ascontiguousarray(exp["pre_blend_img"].astype(np.float32).transpose(1, 2, 0) * 255.0)


def compute_maps(exp: Dict[str, np.ndarray], pc: np.ndarray) -> Dict[str, Any]:
    """Re-warp and its soft confidence on the export bbox (the maps PC-dense uses, plus the soft weights)."""
    pre = target_image(exp)
    th, tw = pre.shape[:2]
    y0, y1, x0, x1 = [int(x) for x in exp["bbox"]]
    sl = (slice(y0, y1), slice(x0, x1))
    hull = exp["hull"].astype(bool)
    e = hull & ~ref_mask()[sl]
    m = warp_maps(exp["inv_map"].astype(np.float32), exp["coverage"].astype(np.float32),
                  exp["warp_certainty"].astype(np.float32), hull)
    dense, u, v, cert, st = m["dense"], m["u"], m["v"], m["cert"], m["st"]
    inside = (u >= -0.5) & (u <= tw - 0.5) & (v >= -0.5) & (v <= th - 0.5)
    green = e & dense & (cert >= dense_warp.CERT_MIN) & (st <= dense_warp.STRETCH_MAX) & inside
    rew = remap_cubic(pre, u, v, dense)
    pcc = pc[sl].astype(np.float32)
    wr = (dense & hull).astype(np.float32)
    photo = np.abs(lowpass(rew, wr, 8.0) - lowpass(pcc, hull.astype(np.float32), 8.0)).mean(-1)
    st_f = np.where(np.isfinite(st), st, 1e6)
    c_cert = smoothstep(cert, *SOFT["CERT_RAMP"])
    c_st = 1.0 - smoothstep(st_f, *SOFT["STRETCH_RAMP"])
    c_ph = np.where(green, 1.0, 1.0 - smoothstep(photo, *SOFT["PHOTO_RAMP"]))
    support = e & dense & inside
    w_raw = (support * c_cert * c_st * c_ph).astype(np.float32)
    w_raw[green] = 1.0
    w = feather_in(w_raw, SOFT["FEATHER_SIGMA"]) * e
    w_hi = feather_in(smoothstep(w_raw, *SOFT["HF_RAMP"]), SOFT["HF_FEATHER_SIGMA"]) * e
    rew_f = np.where(support[..., None], rew, pcc)  # garbage outside the support replaced by PC (pyramid leakage)
    return {"bbox": np.array([y0, y1, x0, x1]), "hull": hull, "E": e, "green": green, "w_raw": w_raw,
            "w": w.astype(np.float32), "w_hi": w_hi.astype(np.float32),
            "rew": np.clip(rew_f, 0, 255).astype(np.float32), "pc": pcc, "trg": pre,
            "u": u, "v": v, "dense": dense, "cert": cert, "st": st}


# --------------------------------------------------------------------------- multiband blending
def _gpyr(x: np.ndarray, n: int) -> List[np.ndarray]:
    p = [x]
    for _ in range(n - 1):
        p.append(cv2.pyrDown(p[-1]))
    return p


def _lpyr(x: np.ndarray, n: int) -> List[np.ndarray]:
    g = _gpyr(x, n)
    out = []
    for i in range(n - 1):
        up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
        out.append(g[i] - up)
    out.append(g[-1])
    return out


def multiband(a: np.ndarray, b: np.ndarray, w_lo: np.ndarray, w_hi: np.ndarray) -> np.ndarray:
    """Laplacian-pyramid blend of a (weight w) and b (1 - w); the finest PYR_HF_LEVELS levels use w_hi."""
    n = SOFT["PYR_LEVELS"]
    la, lb = _lpyr(a, n), _lpyr(b, n)
    gl, gh = _gpyr(w_lo, n), _gpyr(w_hi, n)
    bands = []
    for i in range(n):
        wi = (gh[i] if i < SOFT["PYR_HF_LEVELS"] else gl[i])[..., None]
        bands.append(wi * la[i] + (1 - wi) * lb[i])
    x = bands[-1]
    for i in range(n - 2, -1, -1):
        x = cv2.pyrUp(x, dstsize=(bands[i].shape[1], bands[i].shape[0])) + bands[i]
    return x


# --------------------------------------------------------------------------- de-seaming of the PC output
def _detect(prof: np.ndarray, lo: int, hi: int) -> Tuple[float, Optional[int], List[int]]:
    base = cv2.blur(prof.reshape(1, -1).astype(np.float32), (63, 1)).ravel()
    ratio = prof / np.maximum(base, 1e-3)
    best: Tuple[float, Optional[int], List[int]] = (0.0, None, [])
    for o in range(PERIOD):
        lines = [x for x in range(o, len(prof), PERIOD) if lo + 8 <= x < hi - 8]
        if len(lines) < MIN_LINES:
            continue
        sc = float(np.median([ratio[max(x - HALF, 0):x + HALF + 1].max() for x in lines]))
        if sc > best[0]:
            best = (sc, o, lines)
    return best if best[0] >= MIN_SCORE else (best[0], None, [])


def _poisson(gx: np.ndarray, gy: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Least-squares integration (Neumann) of forward differences gx (H, W-1), gy (H-1, W); mean matched to ref."""
    h, w = ref.shape
    div = np.zeros((h, w), np.float64)
    div[:, :-1] += gx
    div[:, 1:] -= gx
    div[:-1, :] += gy
    div[1:, :] -= gy
    d = dctn(-div, type=2, norm="ortho")
    yy = 2 * np.cos(np.pi * np.arange(h) / h) - 2
    xx = 2 * np.cos(np.pi * np.arange(w) / w) - 2
    den = yy[:, None] + xx[None, :]
    den[0, 0] = 1.0
    d = d / den
    d[0, 0] = 0
    out = -idctn(d, type=2, norm="ortho")
    return out - out.mean() + ref.mean()


def deseam(pc_crop: np.ndarray, known: np.ndarray, off_y: int, off_x: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Remove luminance / colour steps along the 256 px FoVE tile grid of the PC output (deterministic).

    The grid offset is detected per axis from the gradient profile (in canvas coordinates); the gradient across
    accepted lines is set to zero and each RGB channel is re-integrated with a Poisson (DCT, Neumann) solve. Black
    (unknown) px stay black; without a detected grid the input is returned unchanged.
    """
    g = cv2.GaussianBlur(cv2.cvtColor(pc_crop.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2)
    mx = known[:, 1:] & known[:, :-1]
    my = known[1:] & known[:-1]
    px = (np.abs(np.diff(g, axis=1)) * mx).sum(0) / np.maximum(mx.sum(0), 1)
    py = (np.abs(np.diff(g, axis=0)) * my).sum(1) / np.maximum(my.sum(1), 1)
    pxc = np.zeros(CANVAS_W, np.float32)
    pyc = np.zeros(CANVAS_H, np.float32)
    pxc[off_x:off_x + len(px)] = px
    pyc[off_y:off_y + len(py)] = py
    sx, ox, lx = _detect(pxc, off_x, off_x + len(px))
    sy, oy, ly = _detect(pyc, off_y, off_y + len(py))
    info = {"score_x": sx, "offset_x": ox, "n_x": len(lx), "score_y": sy, "offset_y": oy, "n_y": len(ly)}
    if not lx and not ly:
        return pc_crop.astype(np.float32), info
    out = np.zeros(pc_crop.shape, np.float32)
    f = pc_crop.astype(np.float64)
    for c in range(3):
        ch = f[..., c]
        gx = np.diff(ch, axis=1)
        gy = np.diff(ch, axis=0)
        gx[~mx] = 0  # do not integrate across the black / hull border (keeps black px from leaking)
        gy[~my] = 0
        for x in lx:
            a = x - off_x
            gx[:, max(a - 1 - BAND, 0):max(a + BAND, 0)] = 0
        for y in ly:
            a = y - off_y
            gy[max(a - 1 - BAND, 0):max(a + BAND, 0), :] = 0
        r = _poisson(gx, gy, ch)
        r = r - r[known].mean() + ch[known].mean()  # keep the original mean of the known px
        out[..., c] = r
    out[~known] = 0
    return np.clip(out, 0, 255), info


def base_composite(m: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deterministic base: de-seamed PC, multiband-blended with the re-warp (weights w / w_hi), I_ref exact.

    Returns the uint8 bbox crop (zero outside the hull, I_ref = PC) as float32, and the de-seaming info.
    """
    y0, y1, x0, x1 = [int(v) for v in m["bbox"]]
    hull, e = m["hull"], m["E"]
    known = hull & (m["pc"].max(-1) > 3)
    pcd, info = deseam(m["pc"], known, y0, x0)
    pcs = pcd.copy()
    pcs[~known] = 0
    a2 = multiband(m["rew"], pcs, m["w"], m["w_hi"])
    a2 = np.where(e[..., None], a2, m["pc"])
    crop = np.clip(np.rint(a2), 0, 255).astype(np.uint8)
    crop[~hull] = 0
    refc = ref_mask()[y0:y1, x0:x1]
    crop[refc] = np.clip(np.rint(m["pc"][refc]), 0, 255).astype(np.uint8)
    return crop.astype(np.float32), info

