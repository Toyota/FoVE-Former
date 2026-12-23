# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""CPU preparation of one pair for the generative completion (deterministic).

  * re-warp maps and soft confidence (``warp.compute_maps``), raw inverse map u, v
  * colour transfer T: Lab mean / std matching of the re-warp to I_ref on the overlap inside the reference rectangle;
    T is applied to the re-warp and to I_trg (the reference image given to the generators)
  * sharpness gate: w := w * q so that blurry (magnified / stretched) re-warp regions are not held as anchors
  * draft composite C = de-seamed multiband base + w0 (T(rew) - rew) on E, I_ref exact, black outside the hull
  * Stage 1 inputs at long side 1536: padded draft, and the w / I_ref / valid maps
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from completion import colour, warp
from completion.common import PARAMS, REF_H, REF_W, REF_X0, REF_Y0, lr_size, pad_black, ref_mask


@dataclass
class PairPrep:
    """Everything the generators and the final composition need for one pair."""
    bbox: Tuple[int, int, int, int]   # hull bounding box (y0, y1, x0, x1) on the canvas
    hull: np.ndarray                  # bool (h, w)
    e: np.ndarray                     # expanded region = hull & ~I_ref, bool (h, w)
    w: np.ndarray                     # gated re-warp confidence, float16 (h, w) (as stored by the prototype)
    rew_t: np.ndarray                 # colour-transferred re-warp, uint8 (h, w, 3)
    ref_img: np.ndarray               # I_ref, uint8 (1080, 1920, 3)
    trg_t: np.ndarray                 # colour-matched I_trg, uint8 (th, tw, 3)
    draft_lr: np.ndarray              # padded draft composite at Stage 1 size, uint8 (lh, lw, 3)
    w_lr: np.ndarray                  # float32 (lh, lw): gated w * E
    ref_lr: np.ndarray                # float32 (lh, lw): I_ref footprint
    valid_lr: np.ndarray              # float32 (lh, lw): known (non-black) draft px
    u8: np.ndarray                    # I_trg x coordinate of every 8th canvas px, float32
    v8: np.ndarray                    # I_trg y coordinate of every 8th canvas px, float32
    ok8: np.ndarray                   # bool: u8 / v8 are inside I_trg
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def lr_hw(self) -> Tuple[int, int]:
        return int(self.draft_lr.shape[0]), int(self.draft_lr.shape[1])


def prepare_pair(exp: Dict[str, np.ndarray], pc: np.ndarray, gate: bool = True) -> PairPrep:
    """Prepare one pair from its export arrays (``warp.load_export``) and the PC output canvas (uint8 RGB)."""
    t0 = time.time()
    m = warp.compute_maps(exp, pc)
    y0, y1, x0, x1 = [int(v) for v in m["bbox"]]
    hull, e, w0 = m["hull"], m["E"], m["w"]
    trg = m["trg"]
    th, tw = trg.shape[:2]
    u, v, dense, cert, st = m["u"], m["v"], m["dense"], m["cert"], m["st"]
    inside = dense & (u >= 0) & (u <= tw - 1) & (v >= 0) & (v <= th - 1)
    refc = ref_mask()[y0:y1, x0:x1]
    st_f = np.where(np.isfinite(st), st, 1e6)
    cm = refc & inside & (cert >= float(PARAMS["COL_CERT"])) & (st_f <= float(PARAMS["COL_ST"]))  # type: ignore[arg-type]
    rew_raw = warp.remap_cubic(trg, u, v, dense)   # the re-warp inside I_ref (m["rew"] keeps PC there)
    col = colour.fit_lab_affine(rew_raw, m["pc"], cm)
    rew_t = colour.apply_lab_affine(m["rew"], col)
    trg_t = colour.apply_lab_affine(trg, col)
    w = w0
    if gate:
        q = colour.sharp_gate(rew_t, m["pc"], refc)
        w = (w0 * q).astype(np.float32)
    base, deseam_info = warp.base_composite(m)
    c = base + (w0 * e)[..., None] * (rew_t - m["rew"])
    c[refc] = m["pc"][refc]
    c[~hull] = 0
    c = np.clip(c + 0.5, 0, 255).astype(np.uint8)
    valid = hull & ((c.max(-1) > 3) | refc)
    cp = pad_black(c, valid)
    lh, lw = lr_size(y1 - y0, x1 - x0)
    draft_lr = cv2.resize(cp, (lw, lh), interpolation=cv2.INTER_AREA)

    def rs(x: np.ndarray) -> np.ndarray:
        return cv2.resize(x.astype(np.float32), (lw, lh), interpolation=cv2.INTER_AREA)

    h8, w8 = u.shape[0] // 8, u.shape[1] // 8
    u8 = cv2.resize(u, (w8, h8), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    v8 = cv2.resize(v, (w8, h8), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    ok8 = cv2.resize(inside.astype(np.uint8), (w8, h8), interpolation=cv2.INTER_NEAREST) > 0
    ref_img = pc[REF_Y0:REF_Y0 + REF_H, REF_X0:REF_X0 + REF_W].copy()
    stats = {"w_mean_E": float(w[e].mean()) if e.any() else 0.0, "w0_mean_E": float(w0[e].mean()) if e.any() else 0.0,
             "col": col, "lr_hw": [lh, lw], "bbox_hw": [y1 - y0, x1 - x0], "deseam": deseam_info,
             "prep_sec": round(time.time() - t0, 1)}
    return PairPrep(bbox=(y0, y1, x0, x1), hull=hull, e=e, w=w.astype(np.float16),
                    rew_t=np.clip(rew_t + 0.5, 0, 255).astype(np.uint8), ref_img=ref_img,
                    trg_t=np.clip(trg_t + 0.5, 0, 255).astype(np.uint8), draft_lr=draft_lr,
                    w_lr=rs(w * e), ref_lr=rs(refc), valid_lr=rs(valid), u8=u8, v8=v8, ok8=ok8, stats=stats)
