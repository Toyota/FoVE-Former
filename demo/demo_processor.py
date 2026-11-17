# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

import os
import re
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


def _sanitize(name: str) -> str:
    """Replace characters that are unsafe in file names."""
    return re.sub(r"[^0-9A-Za-z._-]+", "_", name)


def merge_to_filename(input1: str, input2: str, max_dirs: int = 3) -> str:
    """Build a collision-resistant output file name from an image pair.

    The name consists of up to ``max_dirs`` parent directory names of
    ``input1`` followed by the stems of both images, e.g.
    ``.../scene/input1/1.jpg`` and ``.../scene/input2/1.jpg`` become
    ``scene_input1_1__1.jpg``.
    """
    p1, p2 = Path(input1), Path(input2)
    ext = p1.suffix if p1.suffix else p2.suffix
    parents = [p.name for p in p1.parents if p.name not in ("", ".", "..")]
    rel_parts = [_sanitize(x) for x in reversed(parents[:max_dirs])]
    stem = _sanitize(p1.stem) + "__" + _sanitize(p2.stem)
    return "_".join(rel_parts + [stem]) + ext


def _load_rgb(path: str) -> Image.Image:
    """Load an image as RGB (handles grayscale, palette, and RGBA inputs)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input image not found: {path}")
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except OSError as e:
        raise RuntimeError(f"Failed to read input image: {path}") from e


def _read_pair_list(demo_file: str) -> List[Tuple[str, str]]:
    """Read a list of image pairs (``<reference> <target>`` per line)."""
    pairs: List[Tuple[str, str]] = []
    with open(demo_file, "r") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(
                    f"{demo_file}:{lineno}: expected two image paths, got {len(fields)}"
                )
            pairs.append((fields[0], fields[1]))
    if not pairs:
        raise ValueError(f"No image pairs found in {demo_file}")
    return pairs


def process_demo(
    demo_file: str,
    model: torch.nn.Module,
    save_dir: str,
    origin_resolution: Dict[str, Sequence[int]],
    ref_img_mask: torch.Tensor,
    eval_iteration: Callable[..., None],
) -> None:
    """Run FoVE-Former on arbitrary image pairs listed in ``demo_file``."""
    in_h, in_w = origin_resolution["input"]
    out_h, out_w = origin_resolution["output"]

    for fpath1, fpath2 in _read_pair_list(demo_file):
        im1 = _load_rgb(fpath1)
        im2 = _load_rgb(fpath2)

        src_h, src_w = im1.size[::-1]
        resize_res: List[int] = [
            int(out_h * src_h / in_h),
            int(out_w * src_w / in_w),
        ]

        im1 = im1.resize((in_w, in_h))
        im2 = im2.resize((in_w, in_h))

        batch = {
            "rgb": {
                (0, 0): (torch.tensor(np.array(im1)) / 255).permute(2, 0, 1)[None],
                (0, 1): (torch.tensor(np.array(im2)) / 255).permute(2, 0, 1)[None],
            }
        }
        fnames = [merge_to_filename(fpath1, fpath2)]
        eval_iteration(batch, model, save_dir, ref_img_mask, fnames, resize_res)

    shutil.copy(demo_file, save_dir)
