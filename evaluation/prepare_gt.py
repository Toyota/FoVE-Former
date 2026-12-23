# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Collect the ground truth of a SimFoVEDS split into the layout used by the evaluation scripts.

Creates (as symbolic links by default)::

    <out-dir>/img/<scene>_<frame>.jpg          <- <scene>/gt/rgb/rgb_<frame>.jpg
    <out-dir>/raw_mask/<scene>_<frame>.bin     <- <scene>/gt/eval_mask2/rgb_<frame>.bin        (M_trg, FP task)
    <out-dir>/convex_mask/<scene>_<frame>.bin  <- <scene>/gt/eval_convex_mask2/rgb_<frame>.bin (PC task)

Pairs are filtered with each scene's ``overlap_ratio.csv`` exactly as the data
loader does (edge cases without a shared visible region or with off-screen points
are excluded).

Example:
    python evaluation/prepare_gt.py --data-root data/SimFoVEDS/city_easy_jpg \
        --split test.txt --out-dir data/eval/city_easy_jpg/gt
"""

import argparse
import os
import shutil
import sys
from typing import List, Optional

import pandas as pd

SOURCES = {"img": ("rgb", ".jpg"), "raw_mask": ("eval_mask2", ".bin"), "convex_mask": ("eval_convex_mask2", ".bin")}


def valid_frames(scene_dir: str, overlap_column: str) -> List[str]:
    csv_path = os.path.join(scene_dir, "overlap_ratio.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"overlap_ratio.csv not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df = df[(df[overlap_column] > 0.0) & (df["off_screen_points"] <= 0.0)]
    # e.g. "input1/rgb/rgb_000030.png" -> "000030"
    return [os.path.splitext(os.path.basename(f))[0][len("rgb_"):] for f in df["filename"]]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="e.g. data/SimFoVEDS/city_easy_jpg")
    p.add_argument("--split", default="test.txt", help="Split file (list of scene IDs) under --data-root")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--overlap-column", default="raw_overlap_ratio")
    p.add_argument("--copy", action="store_true", help="Copy files instead of creating symbolic links")
    args = p.parse_args(argv)

    split_path = os.path.join(args.data_root, args.split)
    if not os.path.exists(split_path):
        print(f"Split file not found: {split_path}", file=sys.stderr)
        return 1
    with open(split_path) as f:
        scenes = [line.strip() for line in f if line.strip()]

    for sub in SOURCES:
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)

    n_pairs = 0
    for scene in scenes:
        scene_dir = os.path.join(args.data_root, scene)
        for frame in valid_frames(scene_dir, args.overlap_column):
            for sub, (folder, ext) in SOURCES.items():
                src = os.path.abspath(os.path.join(scene_dir, "gt", folder, f"rgb_{frame}{ext}"))
                dst = os.path.join(args.out_dir, sub, f"{scene}_{frame}{ext}")
                if not os.path.exists(src):
                    raise FileNotFoundError(f"Missing ground-truth file: {src}")
                if os.path.lexists(dst):
                    os.remove(dst)
                if args.copy:
                    shutil.copy2(src, dst)
                else:
                    os.symlink(src, dst)
            n_pairs += 1

    print(f"Prepared {n_pairs} pairs from {len(scenes)} scenes in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
