# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Download the third-party pretrained weights required to build FoVE-Former.

Files are fetched from their official distributors and written to ``pretrain_weight/``:

* ``dinov2_vitl14_pretrain.pth``  -- DINOv2 ViT-L/14 (Meta, Apache-2.0)
* ``roma_decoder_outdoor.pth``    -- decoder part of RoMa outdoor (Edstedt et al., MIT)

Usage:
    uv run python scripts/download_pretrained.py
"""

import argparse
import os
import sys
import tempfile
from typing import Dict, List, Optional

import torch

DINOV2_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"
ROMA_OUTDOOR_URL = "https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth"


def download(url: str, dst: str) -> None:
    print(f"Downloading {url}")
    tmp = dst + ".part"
    try:
        torch.hub.download_url_to_file(url, tmp, progress=True)
        os.replace(tmp, dst)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(f"Failed to download {url}: {e}") from e


def extract_roma_decoder(roma_ckpt: str, dst: str) -> None:
    state: Dict[str, torch.Tensor] = torch.load(roma_ckpt, map_location="cpu")
    prefix = "decoder."
    decoder = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not decoder:
        raise RuntimeError(f"No '{prefix}*' parameters found in {roma_ckpt}")
    torch.save(decoder, dst)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="pretrain_weight")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    dinov2 = os.path.join(args.out_dir, "dinov2_vitl14_pretrain.pth")
    if args.force or not os.path.exists(dinov2):
        download(DINOV2_URL, dinov2)

    decoder = os.path.join(args.out_dir, "roma_decoder_outdoor.pth")
    if args.force or not os.path.exists(decoder):
        with tempfile.TemporaryDirectory() as tmp:
            roma = os.path.join(tmp, "roma_outdoor.pth")
            download(ROMA_OUTDOOR_URL, roma)
            extract_roma_decoder(roma, decoder)

    print(f"Pretrained weights are ready in {args.out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
