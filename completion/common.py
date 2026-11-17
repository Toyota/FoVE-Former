# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Shared constants and small helpers of the EXPERIMENTAL generative completion (geometry, padding, tile planning)."""
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
import dense_warp  # noqa: E402,F401  (PC-dense helpers shared with the deterministic ``dense`` mode)

CANVAS_H, CANVAS_W, REF_H, REF_W = 4176, 7424, 1080, 1920
REF_Y0, REF_X0 = (CANVAS_H - REF_H) // 2, (CANVAS_W - REF_W) // 2  # 1548, 2752

# Fixed parameters (no per-image tuning).
PARAMS: Dict[str, object] = {
    "LR_LONG": 1536,            # Stage 1 long side (px), multiple of 16
    "COL_SIGMA": 4.0,           # colour fit on Gaussian(4)-smoothed images (robust to residual misalignment)
    "COL_CERT": 0.3, "COL_ST": 4.0, "COL_MIN_PX": 5000,
    "COL_GAIN": (0.5, 2.0),
    "LOCK_K": 2.0,              # low-frequency lock: sigma = LOCK_K * (full / low-res scale)
    "TILE": 1024, "STRIDE": 768, "RAMP": 128,
    "S_REVISIT": 0.30, "ALPHA_RAMP": (0.0, 0.2), "MIN_FRAC": 0.002,
    "Q_SIG": 16.0, "Q_LO": 0.45, "Q_HI": 0.75, "Q_MF": 1.0,   # re-warp sharpness gate q
    "TRG_MIN_FRAC": 0.05, "TRG_PCT": (2, 98), "TRG_EXPAND": 0.15, "TRG_MIN": 384,
}
TILE = int(PARAMS["TILE"])      # type: ignore[call-overload]
STRIDE = int(PARAMS["STRIDE"])  # type: ignore[call-overload]
RAMP = int(PARAMS["RAMP"])      # type: ignore[call-overload]
LR_LONG = int(PARAMS["LR_LONG"])  # type: ignore[call-overload]


def pair_id(name: str) -> str:
    """``<scene>_<frame>`` id (e.g. ``90005_000000``) contained in an export / PC file stem, else the stem."""
    m = re.search(r"\d{5}_\d{6}", name)
    return m.group(0) if m else name


def ref_mask() -> np.ndarray:
    """Boolean canvas mask of the I_ref footprint."""
    m = np.zeros((CANVAS_H, CANVAS_W), bool)
    m[REF_Y0:REF_Y0 + REF_H, REF_X0:REF_X0 + REF_W] = True
    return m


def smoothstep(x: np.ndarray, a: float, b: float) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def lowpass_plain(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)


def disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


# --------------------------------------------------------------------------- padding / sizes
def pad_black(img: np.ndarray, valid: np.ndarray, q: int = 4) -> np.ndarray:
    """Telea inpainting of invalid px at 1/q resolution (the generators never see black)."""
    if valid.all() or not valid.any():
        return img
    h, w = valid.shape
    sh, sw = max(h // q, 8), max(w // q, 8)
    im = np.clip(img, 0, 255).astype(np.uint8)
    small = cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA)
    ms = cv2.resize((~valid).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
    ms = cv2.dilate(ms, np.ones((3, 3), np.uint8))
    f = cv2.inpaint(small, ms, 3, cv2.INPAINT_TELEA)
    up = cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)
    o = im.copy()
    o[~valid] = up[~valid]
    return o


def context_pad(win: np.ndarray) -> np.ndarray:
    """Telea inpainting of black pixels of a TILE x TILE window at 1/4 resolution (generator never sees black)."""
    black = ~win.any(-1)
    if not black.any() or black.all():
        return win
    q = cv2.resize(win, (TILE // 4, TILE // 4), interpolation=cv2.INTER_AREA)
    mq = cv2.resize(black.astype(np.uint8), (TILE // 4, TILE // 4), interpolation=cv2.INTER_NEAREST)
    mq = cv2.dilate(mq, np.ones((3, 3), np.uint8))  # area-downsampled pixels next to black are darkened too
    fq = cv2.inpaint(q, mq, 3, cv2.INPAINT_TELEA)
    up = cv2.resize(fq, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    o = win.copy()
    o[black] = up[black]
    return o


def lr_size(h: int, w: int) -> Tuple[int, int]:
    """Stage 1 size (H, W): long side LR_LONG, both sides multiples of 16."""
    s = LR_LONG / max(h, w)
    return max(16, int(round(h * s / 16)) * 16), max(16, int(round(w * s / 16)) * 16)


# --------------------------------------------------------------------------- tiles
def plan_tiles(active: np.ndarray) -> List[Dict]:
    """1024 px tiles (stride 768) covering ``active``; tiles with < MIN_FRAC active px are dropped.

    Ordered by the distance of the tile centre from the I_ref centre (canvas coordinates as in the prototype; the
    caller re-sorts in bounding-box coordinates).
    """
    ys, xs = np.where(active)
    if not len(ys):
        return []
    h, w = active.shape
    min_frac = float(PARAMS["MIN_FRAC"])  # type: ignore[arg-type]

    def starts(a: int, b: int, n: int) -> List[int]:
        length = b - a
        if length <= TILE:
            return [int(min(max((a + b) // 2 - TILE // 2, 0), n - TILE))]
        k = int(np.ceil((length - TILE) / STRIDE)) + 1
        return sorted({int(min(max(round(a + i * (length - TILE) / (k - 1)), 0), n - TILE)) for i in range(k)})

    tiles = []
    cy, cx = REF_Y0 + REF_H / 2, REF_X0 + REF_W / 2
    for ty in starts(int(ys.min()), int(ys.max()) + 1, h):
        for tx in starts(int(xs.min()), int(xs.max()) + 1, w):
            f = float(active[ty:ty + TILE, tx:tx + TILE].mean())
            if f >= min_frac:
                tiles.append({"y": ty, "x": tx, "frac": f,
                              "d": float(np.hypot(ty + TILE / 2 - cy, tx + TILE / 2 - cx))})
    return sorted(tiles, key=lambda t: t["d"])


def order_tiles(tiles: List[Dict], bbox_y0: int, bbox_x0: int) -> List[Dict]:
    """Re-sort tiles by distance from the I_ref centre expressed in bounding-box coordinates."""
    cy, cx = REF_Y0 + REF_H / 2 - bbox_y0, REF_X0 + REF_W / 2 - bbox_x0
    return sorted(tiles, key=lambda t: np.hypot(t["y"] + TILE / 2 - cy, t["x"] + TILE / 2 - cx))


def tile_ramp(ty: int, tx: int, h: int, w: int) -> np.ndarray:
    """Linear RAMP-px blending weight from the inner tile sides (1 on sides that touch the array border)."""
    r = np.arange(TILE, dtype=np.float32)
    up = np.clip((r + 0.5) / RAMP, 0, 1)
    dn = up[::-1]
    ry = np.minimum(up if ty > 0 else 1.0, dn if ty + TILE < h else 1.0) * np.ones(TILE, np.float32)
    rx = np.minimum(up if tx > 0 else 1.0, dn if tx + TILE < w else 1.0) * np.ones(TILE, np.float32)
    return np.minimum(ry[:, None], rx[None, :])


def tile_trg_box(u8: np.ndarray, v8: np.ndarray, ok8: np.ndarray, ty: int, tx: int,
                 trg_hw: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
    """I_trg box (y0, y1, x0, x1) seen by a bbox-coordinate tile (maps at 1/8 resolution); None if too few px map."""
    sl = (slice(ty // 8, (ty + TILE) // 8), slice(tx // 8, (tx + TILE) // 8))
    ok = ok8[sl]
    if ok.mean() < float(PARAMS["TRG_MIN_FRAC"]):  # type: ignore[arg-type]
        return None
    u, v = u8[sl][ok], v8[sl][ok]
    height, width = trg_hw
    pct = PARAMS["TRG_PCT"]
    x0, x1 = np.percentile(u, pct)  # type: ignore[arg-type]
    y0, y1 = np.percentile(v, pct)  # type: ignore[arg-type]
    expand = float(PARAMS["TRG_EXPAND"])  # type: ignore[arg-type]
    ex, ey = expand * (x1 - x0), expand * (y1 - y0)
    x0, x1, y0, y1 = x0 - ex, x1 + ex, y0 - ey, y1 + ey
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    tmin = int(PARAMS["TRG_MIN"])  # type: ignore[call-overload]
    hw, hh = max((x1 - x0) / 2, tmin / 2), max((y1 - y0) / 2, tmin / 2)
    x0, x1 = int(max(cx - hw, 0)), int(min(cx + hw, width))
    y0, y1 = int(max(cy - hh, 0)), int(min(cy + hh, height))
    if x1 - x0 < 64 or y1 - y0 < 64:
        return None
    return y0, y1, x0, x1
