# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Stage 2 of the generative completion: coarse-to-fine full-resolution synthesis guided by Stage 1.

Guide G (hull bounding box): multiband(T(rew), up(Stage 1), w, w) on E (re-warp high frequencies only where it is
confident), I_ref exact. FLUX.2 [klein] 4B then refines 1024 px tiles (stride 768, 128 px ramp, ordered by distance
from I_ref): x0 = the guide tile, references [guide tile, the colour-matched I_trg crop that the tile sees], strength
0.6 (1 - w). After all tiles a low-frequency lock pulls the result back to the guide, so global tone and layout come
from Stage 1: out += (1 - w) (G_sigma(G) - G_sigma(out)) on E with sigma = 2 * (bbox long side / 1536).
"""
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from PIL import Image

from completion import common as cm
from completion import prompts
from completion.common import PARAMS, ref_mask, smoothstep
from completion.prep import PairPrep
from completion.warp import multiband

#: (tile uint8 RGB, strength map float32, I_trg crop uint8 RGB, prompt, seed) -> generated tile, float32 RGB
TileGenerator = Callable[[np.ndarray, np.ndarray, np.ndarray, str, int], np.ndarray]
S2_SMAX = 0.60


def stage2_strength(w: np.ndarray, e: np.ndarray, smax: float = S2_SMAX) -> np.ndarray:
    """Effective tile strength smax (1 - w) on the expanded region E, 0 elsewhere (I_ref is held exactly)."""
    return (smax * (1 - w) * e).astype(np.float32)


def build_guide(prep: PairPrep, s1: Image.Image, pc: np.ndarray) -> Dict[str, Any]:
    """Guide G on the hull bounding box from the Stage 1 result and the re-warp."""
    y0, y1, x0, x1 = prep.bbox
    up = np.asarray(s1.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)).astype(np.float32)
    w = prep.w.astype(np.float32) * prep.e
    g = multiband(prep.rew_t.astype(np.float32), up, w, w)
    g = np.where(prep.e[..., None], g, pc[y0:y1, x0:x1].astype(np.float32))
    g[~prep.hull] = 0
    return {"G": np.clip(g, 0, 255), "w": w, "f": max(y1 - y0, x1 - x0) / int(PARAMS["LR_LONG"])}  # type: ignore[call-overload]


def lowfreq_lock(work: np.ndarray, guide: np.ndarray, w: np.ndarray, e: np.ndarray, f: float) -> np.ndarray:
    """Pull the low frequencies of ``work`` to those of ``guide`` on E (weight 1 - w); sigma = LOCK_K * f."""
    sig = float(PARAMS["LOCK_K"]) * f  # type: ignore[arg-type]
    corr = cm.lowpass_plain(guide, sig) - cm.lowpass_plain(work, sig)
    return work + ((1 - w) * e)[..., None] * corr


def finalize(work: np.ndarray, prep: PairPrep, pc: np.ndarray) -> np.ndarray:
    """Canvas output: E = result, I_ref = PC (bit-exact), outside the hull = 0. Verifies the invariants."""
    y0, y1, x0, x1 = prep.bbox
    out = np.zeros_like(pc)
    crop = np.clip(work + 0.5, 0, 255).astype(np.uint8)
    crop[~prep.hull] = 0
    out[y0:y1, x0:x1] = crop
    ref = ref_mask()
    full_hull = np.zeros(ref.shape, bool)
    full_hull[y0:y1, x0:x1] = prep.hull
    out[~full_hull] = 0
    out[ref] = pc[ref]
    if not np.array_equal(out[ref], pc[ref]):
        raise RuntimeError("I_ref changed")
    if out[~full_hull].any():
        raise RuntimeError("pixels outside the hull are not zero")
    return out


def run_stage2(prep: PairPrep, s1: Image.Image, pc: np.ndarray, scene: Any, seed: int,
               gen: TileGenerator) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run Stage 2 for one pair; returns (canvas output uint8, log). ``gen`` is injectable for tests."""
    t0 = time.time()
    y0, y1, x0, x1 = prep.bbox
    g = build_guide(prep, s1, pc)
    guide, w = g["G"], g["w"]
    e, hull = prep.e, prep.hull
    work = guide.copy()
    tile_log: List[Dict[str, Any]] = []
    s_eff = stage2_strength(w, e)
    h, wd = e.shape
    t = cm.TILE
    ph, pw = max(t - h, 0), max(t - wd, 0)  # pad the bbox so that tiles fit
    if ph or pw:
        work = np.pad(work, ((0, ph), (0, pw), (0, 0)))
        s_eff = np.pad(s_eff, ((0, ph), (0, pw)))
        e = np.pad(e, ((0, ph), (0, pw)))
        hull = np.pad(hull, ((0, ph), (0, pw)))
    hp, wp = e.shape
    tiles = cm.order_tiles(cm.plan_tiles(e & (s_eff > 0.01)), y0, x0)
    prompt = prompts.s2_prompt(scene)
    trg = prep.trg_t
    s_revisit = float(PARAMS["S_REVISIT"])  # type: ignore[arg-type]
    a_lo, a_hi = PARAMS["ALPHA_RAMP"]  # type: ignore[misc]
    for k, tl in enumerate(tiles):
        tt = time.time()
        sl = (slice(tl["y"], tl["y"] + t), slice(tl["x"], tl["x"] + t))
        hc = hull[sl]
        tile = np.clip(work[sl] + 0.5, 0, 255).astype(np.uint8)
        tile[~hc] = 0
        tile = cm.context_pad(tile)
        sp = np.where(hc, s_eff[sl], 1.0).astype(np.float32)
        box = cm.tile_trg_box(prep.u8, prep.v8, prep.ok8, tl["y"], tl["x"], trg.shape[:2])
        crop = trg if box is None else trg[box[0]:box[1], box[2]:box[3]]
        out = gen(tile, sp, crop, prompt, seed * 1000 + k)
        if out.shape != (t, t, 3):
            raise ValueError(f"tile generator returned {out.shape}, expected ({t}, {t}, 3)")
        b = cm.tile_ramp(tl["y"], tl["x"], hp, wp) * smoothstep(s_eff[sl], a_lo, a_hi) * e[sl]
        work[sl] = work[sl] * (1 - b[..., None]) + out * b[..., None]
        se = s_eff[sl]
        se[b >= 0.5] = np.minimum(se[b >= 0.5], s_revisit)  # revisit cap: committed px are mostly held later
        tile_log.append({"yx": [tl["y"], tl["x"]], "trg_box": None if box is None else [int(v) for v in box],
                         "sec": round(time.time() - tt, 1)})
    work = work[:h, :wd]
    work = lowfreq_lock(work, guide, w, prep.e, g["f"])
    result = finalize(work, prep, pc)
    return result, {"n_tiles": len(tile_log), "tiles": tile_log, "sec": round(time.time() - t0, 1),
                    "lock_sigma": float(PARAMS["LOCK_K"]) * g["f"]}  # type: ignore[arg-type]

