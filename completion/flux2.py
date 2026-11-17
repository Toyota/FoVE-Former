# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""FLUX.2 generation with a per-token differential hold (EXPERIMENTAL; needs CUDA and requirements-generative.txt).

Both stages use the same mechanism. A strength map ``s`` (0 = hold exactly, 1 = free) is reduced to one value per
16 x 16 px token. During denoising a token is reset to the noised encoding of the known image,
``(1 - sigma) x0 + sigma eps``, while ``sigma > s_token`` (and always if ``s_token == 0``), i.e. it is generated like
SDEdit with strength ``s_token``. Tokens with ``s = 0`` therefore reproduce the known image; tokens with ``s = 1`` are
generated from pure noise. The reference images condition the generator through the pipeline's ``image=`` argument.
"""
import gc
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

#: Stage 1: whole expanded region at once (FLUX.2 [dev], bitsandbytes 4-bit; non-commercial licence, gated).
STAGE1_CFG: Dict[str, Any] = {"model": "diffusers/FLUX.2-dev-bnb-4bit", "kind": "dev", "steps": 28, "guidance": 4.0,
                              "smax": 1.0}
#: Stage 2: coarse-to-fine tiles (FLUX.2 [klein] 4B, distilled; Apache-2.0).
STAGE2_CFG: Dict[str, Any] = {"model": "black-forest-labs/FLUX.2-klein-4B", "kind": "klein", "steps": 8,
                              "guidance": 1.0, "smax": 0.6}

HoldCallback = Callable[[Any, int, Any, Dict[str, Any]], Dict[str, Any]]


def load_pipeline(kind: str, model_id: str, device: str = "cuda") -> Any:
    """Load ``Flux2Pipeline`` (kind 'dev') or ``Flux2KleinPipeline`` (kind 'klein') in bfloat16 onto ``device``."""
    try:
        import torch
        import diffusers
    except ImportError as e:
        raise ImportError("the generative mode needs the separate environment of requirements-generative.txt "
                          "(torch, diffusers, ...); see the README section 'Experimental'") from e
    cls_name = "Flux2Pipeline" if kind == "dev" else "Flux2KleinPipeline"
    cls = getattr(diffusers, cls_name, None)
    if cls is None:
        raise ImportError(f"diffusers {diffusers.__version__} has no {cls_name}; install the version pinned in "
                          "requirements-generative.txt")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("the generative mode needs a CUDA GPU")
    try:
        pipe = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    except OSError as e:  # gated repo / not logged in / offline
        raise RuntimeError(
            f"cannot load {model_id}. FLUX.2 [dev] is gated: accept its non-commercial license on the Hugging Face "
            "model page and log in (huggingface-cli login or HF_TOKEN). Original error: " + str(e)[:200]) from e
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def free_gpu() -> None:
    """Collect garbage and return cached GPU memory (call after dropping the last reference to a pipeline)."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def token_strength(s_px: np.ndarray, height: int, width: int) -> np.ndarray:
    """Mean strength of every 16 x 16 px token, shape (height // 16, width // 16), float32."""
    return cv2.resize(s_px.astype(np.float32), (width // 16, height // 16), interpolation=cv2.INTER_AREA)


def make_hold_callback(x0p: Any, epsp: Any, st: Any) -> HoldCallback:
    """Step-end callback implementing the differential hold on packed latents (see the module docstring)."""

    def cb(p: Any, i: int, tt: Any, kw: Dict[str, Any]) -> Dict[str, Any]:
        lat = kw["latents"]
        sg = float(p.scheduler.sigmas[p.scheduler.step_index])
        free = ((st >= sg) & (st > 0)).float()
        known = (1 - sg) * x0p + sg * epsp
        kw["latents"] = (free * lat.float() + (1 - free) * known).to(lat.dtype)
        return kw

    return cb


def generate(pipe: Any, cfg: Dict[str, Any], x0_img: Image.Image, s_px: np.ndarray, refs: List[Image.Image],
             prompt: str, seed: int, device: str = "cuda") -> Image.Image:
    """Generate an image of the size of ``x0_img`` with the strength map ``s_px`` (same size, float32 in [0, 1])."""
    import torch
    width, height = x0_img.size
    if width % 16 or height % 16:
        raise ValueError(f"generation size must be a multiple of 16, got {width}x{height}")
    if s_px.shape != (height, width):
        raise ValueError(f"strength map {s_px.shape} does not match the image {(height, width)}")
    h, w = height // 16, width // 16
    s_tok = token_strength(s_px, height, width)
    g = torch.Generator("cpu").manual_seed(seed)
    eps = torch.randn((1, 128, h, w), generator=g, dtype=torch.float32)
    with torch.no_grad():
        x = pipe.image_processor.preprocess(x0_img, height=height, width=width).to(device, pipe.vae.dtype)
        lat = pipe._encode_vae_image(x, None).float()
    x0p = pipe._pack_latents(lat)
    epsp = pipe._pack_latents(eps).to(device)
    st = torch.from_numpy(s_tok.reshape(1, -1, 1)).to(device)
    cb = make_hold_callback(x0p, epsp, st)
    with torch.no_grad():
        out = pipe(image=refs, prompt=prompt, height=height, width=width, num_inference_steps=cfg["steps"],
                   guidance_scale=cfg["guidance"], latents=eps.to(torch.bfloat16), generator=g,
                   callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["latents"]).images[0]
    return out.convert("RGB")


class KleinTileGenerator:
    """Stage 2 tile generator: FLUX.2 [klein] 4B with the tile and the matching I_trg crop as references."""

    def __init__(self, model_id: Optional[str] = None, device: str = "cuda", pipe: Any = None,
                 cfg: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = dict(cfg or STAGE2_CFG)
        self.device = device
        self.pipe = pipe if pipe is not None else load_pipeline("klein", model_id or self.cfg["model"], device)

    def __call__(self, tile: np.ndarray, s_px: np.ndarray, trg_crop: np.ndarray, prompt: str,
                 seed: int) -> np.ndarray:
        x0 = Image.fromarray(tile)
        out = generate(self.pipe, self.cfg, x0, s_px, [x0, Image.fromarray(trg_crop)], prompt, seed, self.device)
        return np.asarray(out).astype(np.float32)
