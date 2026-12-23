# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Stage 1 of the generative completion: the whole expanded region in ONE low-resolution pass (long side 1536).

FLUX.2 [dev] receives the reference images [draft composite, I_ref, colour-matched I_trg] and the scene prompt. The
differential hold keeps I_ref exactly (strength 0) and holds confident re-warp pixels (w = 1) as hard anchors;
everything else is regenerated with strength 1.0 (invalid / outside-hull pixels are always free).
"""
from typing import Any, Callable, Dict, Optional

import numpy as np
from PIL import Image

from completion import flux2, prompts
from completion.prep import PairPrep

Generate = Callable[..., Image.Image]


def stage1_strength(w_lr: np.ndarray, ref_lr: np.ndarray, valid_lr: np.ndarray, smax: float) -> np.ndarray:
    """Strength map: smax (1 - w) on the expanded region, 0 on I_ref, 1 where the draft has no pixels."""
    s = smax * (1.0 - np.clip(w_lr, 0, 1))
    s = s * (1.0 - np.clip(ref_lr, 0, 1))
    return np.maximum(s, 1.0 - np.clip(valid_lr, 0, 1)).astype(np.float32)


def run_stage1(pipe: Any, prep: PairPrep, scene: prompts.Scene, seed: int, cfg: Optional[Dict[str, Any]] = None,
               device: str = "cuda", generate: Generate = flux2.generate) -> Image.Image:
    """Generate the Stage 1 image (size = prep.lr_hw). ``generate`` is injectable for tests."""
    cfg = dict(cfg or flux2.STAGE1_CFG)
    draft = Image.fromarray(prep.draft_lr)
    refs = [draft, Image.fromarray(prep.ref_img), Image.fromarray(prep.trg_t)]
    s_px = stage1_strength(prep.w_lr, prep.ref_lr, prep.valid_lr, float(cfg["smax"]))
    return generate(pipe, cfg, draft, s_px, refs, prompts.s1_prompt(scene), seed, device)
