# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""EXPERIMENTAL: dense re-warp and generative completion on top of FoVE-Former outputs.

This script is NOT part of the paper pipeline and is NOT used for any number reported in the paper. The default
FoVE-Former inference (PC output) is unchanged; everything here is an opt-in post-processing step. The network and
its predicted warp field are unchanged; what is replaced is how the warped target pixels are rendered (backward
re-sampling instead of forward splatting) and how the expanded region is completed.

Modes (canvas-size PNGs with the same file name as the FoVE outputs):

  dense       PC-dense (deterministic, CPU, base environment). The photometrically corrected target is re-sampled
              backwards through the exported inverse map (``eval.py --export-warp``), see ``scripts/dense_warp.py``.
              Pixels without a trustworthy inverse map keep the PC output.
  generative  EXPERIMENTAL generative completion (PROBABILISTIC: depends on the seed, the library versions and the GPU;
              needs the separate environment of ``requirements-generative.txt``). Stage 0: a VLM (OpenAI
              gpt-4o-mini) describes the scene from I_ref and I_trg (the images are sent to the OpenAI API; use
              ``--no-vlm`` or ``--scene-prompt-file`` to avoid that). Stage 1: FLUX.2 [dev] generates the whole
              expanded region at once (long side 1536) from [draft, I_ref, colour-matched I_trg]; I_ref and
              confident re-warp tokens are held, everything else is regenerated. Stage 2: FLUX.2 [klein] 4B refines
              1024 px tiles at full resolution, then a low-frequency lock pulls the result back to Stage 1.
              I_ref stays bit-identical and pixels outside the convex hull are 0.
  both        dense and generative.

Usage:
  python scripts/generative_fill.py --export-dir RUN/fove-former-export --pc-dir RUN/fove-former-gen/img \\
      --out-dir OUT --mode dense                       # deterministic, CPU
  OPENAI_API_KEY=... python scripts/generative_fill.py --export-dir RUN/fove-former-export \\
      --pc-dir RUN/fove-former-gen/img --out-dir OUT --generative --seed 0        # EXPERIMENTAL, GPU
Outputs: OUT/dense/<name>.png, OUT/generative/<name>.png (+ stage1/, scene_prompts.json), OUT/stats.json.
"""
import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
sys.path.insert(0, _ROOT)
import dense_warp  # noqa: E402

SEED = 0


def _pair_id(name: str) -> str:
    m = re.search(r"\d{5}_\d{6}", name)
    return m.group(0) if m else name


def run_dense(names: Sequence[str], args: argparse.Namespace, out_dir: str) -> Dict[str, Dict[str, Any]]:
    """PC-dense for every export (identical to ``scripts/dense_warp.py``)."""
    os.makedirs(out_dir, exist_ok=True)
    stats: Dict[str, Dict[str, Any]] = {}
    for name in names:
        pid = _pair_id(name)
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
            if ref.shape[:2] != dense_warp.REF_HW:
                raise ValueError(f"reference {rp} is not {dense_warp.REF_HW}")
        out, st, _ = dense_warp.dense_warp_pair(os.path.join(args.export_dir, name + ".npz"), pc, ref)
        Image.fromarray(out).save(os.path.join(out_dir, name + ".png"), compress_level=1)
        stats[pid] = st
        print(pid, {k: round(v, 4) if isinstance(v, float) else v for k, v in st.items()}, flush=True)
    return stats


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="EXPERIMENTAL post-processing of FoVE-Former outputs: dense re-warp (PC-dense, deterministic) "
                    "and the generative completion (FLUX.2, probabilistic, not used for paper numbers).",
        epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", required=True, help="fove-former-export/ of an eval.py --export-warp run "
                    "(holds the warp, coverage, certainty and convex-hull data of every pair)")
    ap.add_argument("--pc-dir", required=True, help="PC outputs (fove-former-gen/img), same file names as the exports")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["dense", "generative", "both"], default="dense",
                    help="dense: deterministic, CPU. generative: EXPERIMENTAL, probabilistic, needs a CUDA GPU, "
                         "the gated FLUX.2-dev weights and requirements-generative.txt. both: write both")
    ap.add_argument("--generative", action="store_true",
                    help="shortcut for --mode generative (EXPERIMENTAL generative completion)")
    ap.add_argument("--ref-root", default=None, help="dense only: pairs root (<root>/<id>/ref.jpg) for the exact I_ref")
    ap.add_argument("--ids", nargs="*", default=None, help="only these pair ids (e.g. 00478_000063)")
    ap.add_argument("--seed", type=int, default=SEED, help="generative: noise seed (Stage 1; Stage 2 uses seed*1000+tile)")
    g = ap.add_argument_group("generative: scene description (Stage 0)")
    g.add_argument("--no-vlm", action="store_true",
                   help="do not call the VLM: use the neutral prompt (nothing is sent to OpenAI)")
    g.add_argument("--scene-prompt-file", default=None,
                   help="precomputed scene description instead of the VLM: JSON {pair id: VLM object}, a single VLM "
                        "object, or a plain-text file used verbatim. Without this and without --no-vlm, the images "
                        "of every pair are SENT TO THE OPENAI API (gpt-4o-mini; key from $OPENAI_API_KEY only)")
    g = ap.add_argument_group("generative: models")
    g.add_argument("--stage1-model", default=None, help="Hugging Face id or local path of FLUX.2-dev-bnb-4bit")
    g.add_argument("--stage2-model", default=None, help="Hugging Face id or local path of FLUX.2-klein-4B")
    g.add_argument("--device", default="cuda", help="torch device")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.generative:
        if args.mode not in ("dense", "generative"):
            print("error: --generative cannot be combined with --mode " + args.mode, file=sys.stderr)
            return 2
        args.mode = "generative"
    want_gen = args.mode in ("generative", "both")
    want_dense = args.mode in ("dense", "both")
    if want_gen:
        if args.ref_root:
            print("error: --ref-root is supported by the dense mode only", file=sys.stderr)
            return 2
        print("WARNING: the generative mode is EXPERIMENTAL and probabilistic (FLUX.2); not used for paper numbers.",
              file=sys.stderr)
        if not args.no_vlm and not args.scene_prompt_file:
            print("NOTICE: I_ref / I_trg are sent to the OpenAI API for the scene description "
                  "(use --no-vlm or --scene-prompt-file to avoid this).", file=sys.stderr)
    names: List[str] = [f[:-4] for f in sorted(os.listdir(args.export_dir)) if f.endswith(".npz")
                        and (not args.ids or _pair_id(f[:-4]) in args.ids)]
    if not names:
        print(f"no exports found in {args.export_dir}", file=sys.stderr)
        return 1
    os.makedirs(args.out_dir, exist_ok=True)
    pairs: Dict[str, Dict[str, Any]] = {}
    params: Dict[str, Any] = {"dense": {"COV_MIN": dense_warp.COV_MIN, "CERT_MIN": dense_warp.CERT_MIN,
                                         "STRETCH_MAX": dense_warp.STRETCH_MAX, "SMOOTH": dense_warp.SMOOTH,
                                         "FEATHER": dense_warp.FEATHER}}
    t0 = time.time()
    if want_dense:
        pairs = {k: {"dense": v} for k, v in run_dense(names, args, os.path.join(args.out_dir, "dense")).items()}
    if want_gen:
        try:
            from completion import pipeline, vlm
        except ImportError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        cfg = pipeline.GenerativeConfig(seed=args.seed, use_vlm=not args.no_vlm, scene_file=args.scene_prompt_file,
                                        device=args.device)
        if args.stage1_model:
            cfg.stage1_model = args.stage1_model
        if args.stage2_model:
            cfg.stage2_model = args.stage2_model
        try:
            gen_stats = pipeline.run_generative(names, args.export_dir, args.pc_dir,
                                                os.path.join(args.out_dir, "generative"), cfg)
        except (ImportError, RuntimeError, OSError, ValueError, KeyError) as e:
            print(f"error: {vlm.mask_secret(str(e))}", file=sys.stderr)
            return 2
        for pid, st in gen_stats.items():
            pairs.setdefault(pid, {})["generative"] = st
        params["generative"] = pipeline.params_record(cfg)
    with open(os.path.join(args.out_dir, "stats.json"), "w") as fh:
        json.dump({"mode": args.mode, "experimental": want_gen, "params": params, "pairs": pairs,
                   "total_sec": round(time.time() - t0, 1)}, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
