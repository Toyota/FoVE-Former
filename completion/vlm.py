# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Stage 0 of the generative completion: scene description by a VLM that sees both I_ref and I_trg.

PRIVACY: when this step runs, a down-scaled copy (1024 px long side, JPEG q90) of I_ref and of the photometrically
corrected I_trg of each pair is SENT TO THE OPENAI API. Use ``--no-vlm`` (neutral prompt) or ``--scene-prompt-file``
(precomputed description) to keep the images local.

The API key is read ONLY from the environment variable ``OPENAI_API_KEY``. It is never read from a file, never
logged, and masked in every error message. Fixed model (gpt-4o-mini), temperature 0, image detail "high", fixed
instruction.
"""
import base64
import io
import json
import os
import re
import time
from typing import Any, Callable, Dict, Optional

import numpy as np
from PIL import Image

from completion.prompts import Scene

VLM_MODEL = "gpt-4o-mini"
KEY_ENV = "OPENAI_API_KEY"
VLM_INSTR = (
    "You are shown two photos of the same real scene taken from nearby viewpoints: IMAGE A (the reference) and "
    "IMAGE B (a second view). They will be merged into one wider panorama; the parts of the panorama outside IMAGE A "
    "must be synthesised so that they look exactly like the same real scene. Describe the scene to guide an image "
    "generator. Use only what is actually visible in A or B; do not speculate.\n"
    "Return ONLY a JSON object with these keys:\n"
    '  "setting": "indoor" | "outdoor" | "mixed",\n'
    '  "scene_type": short noun phrase (e.g. "shopping-mall atrium", "residential street", "flower field"),\n'
    '  "main_elements": list of short phrases, each an object or surface with its material and colour,\n'
    '  "lighting_colour": one sentence on light source, time of day, white balance / colour cast and exposure,\n'
    '  "texture_detail": one sentence on what the fine detail looks like (e.g. foliage, brick, floor tiles),\n'
    '  "do_not_add": list of things that must NOT appear because they are not part of this scene '
    '(e.g. "sky" for an indoor scene, "buildings" if none are visible, "people", "vehicles", "text"),\n'
    '  "prompt": one paragraph (<= 70 words) describing the whole scene as a photograph of a wider view, only with '
    "things visible in A or B.\n"
)
SCENE_KEYS = ("setting", "scene_type", "main_elements", "lighting_colour", "texture_detail", "do_not_add", "prompt")


class VlmError(RuntimeError):
    """The VLM step failed (missing key, API error, malformed answer). The message never contains credentials."""


def mask_secret(s: str) -> str:
    """Mask OpenAI-style keys (``sk-...``) and the literal value of ``OPENAI_API_KEY`` in a message."""
    s = re.sub(r"sk-[A-Za-z0-9_\-]{6,}", "sk-***", s)
    key = os.environ.get(KEY_ENV, "")
    if len(key) >= 8:
        s = s.replace(key, "***")
    return s


def jpeg_url(im: np.ndarray) -> str:
    """``data:`` URL of a JPEG (q90) copy of an RGB uint8 image, long side <= 1024 px."""
    p = Image.fromarray(im.astype(np.uint8))
    p.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    b = io.BytesIO()
    p.save(b, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def make_client() -> Any:
    """OpenAI client from the ``OPENAI_API_KEY`` environment variable (nothing else is consulted)."""
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        raise VlmError(f"{KEY_ENV} is not set. Export it, or use --no-vlm (neutral prompt) or --scene-prompt-file.")
    try:
        from openai import OpenAI
    except ImportError as e:
        raise VlmError("the 'openai' package is not installed (pip install openai); or use --no-vlm / "
                       "--scene-prompt-file") from e
    return OpenAI(api_key=key)


def validate_scene(d: Any) -> Dict[str, Any]:
    """Check the VLM answer: a JSON object with a non-empty 'prompt' text. Unknown keys are kept."""
    if not isinstance(d, dict):
        raise VlmError(f"scene description must be a JSON object, got {type(d).__name__}")
    if not isinstance(d.get("prompt"), str) or not d["prompt"].strip():
        raise VlmError("scene description lacks a non-empty 'prompt' text")
    return d


def ask(client: Any, ref: np.ndarray, trg: np.ndarray, retries: int = 4,
        sleep: Callable[[float], None] = time.sleep) -> Dict[str, Any]:
    """Ask the VLM for the scene description of (I_ref, I_trg); ``retries`` attempts with linear back-off."""
    content = [{"type": "text", "text": VLM_INSTR},
               {"type": "text", "text": "IMAGE A:"}, {"type": "image_url", "image_url": {"url": jpeg_url(ref), "detail": "high"}},
               {"type": "text", "text": "IMAGE B:"}, {"type": "image_url", "image_url": {"url": jpeg_url(trg), "detail": "high"}}]
    last = "no attempt"
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(model=VLM_MODEL, temperature=0, max_tokens=700,
                                               response_format={"type": "json_object"},
                                               messages=[{"role": "user", "content": content}])
            return validate_scene(json.loads(r.choices[0].message.content))
        except Exception as e:  # noqa: BLE001  (API / network / JSON errors; credentials are masked below)
            last = mask_secret(f"{type(e).__name__}: {e}")[:400]
            if attempt + 1 < retries:
                sleep(5 * (attempt + 1))
    raise VlmError(f"VLM request failed after {retries} attempts: {last}")


def load_scene_file(path: str, pid: str) -> Scene:
    """Precomputed scene description for pair ``pid`` from ``--scene-prompt-file``.

    Accepted: a JSON object keyed by pair id whose values are VLM objects (or texts); a single VLM object (applies to
    every pair); or any other file, read as plain text and used verbatim as the scene slot.
    """
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        text = " ".join(raw.split())
        if not text:
            raise VlmError(f"{path} is empty")
        return text
    if isinstance(data, str):
        return " ".join(data.split())
    if not isinstance(data, dict):
        raise VlmError(f"{path}: expected a JSON object or plain text")
    if pid in data:
        entry = data[pid]
        return " ".join(entry.split()) if isinstance(entry, str) else validate_scene(entry)
    if any(k in data for k in SCENE_KEYS):
        return validate_scene(data)
    raise VlmError(f"{path}: no entry for pair '{pid}' (keys: {sorted(data)[:8]})")


def describe(client: Any, ref: np.ndarray, trg: np.ndarray, cache: Optional[Dict[str, Any]] = None,
             pid: str = "") -> Dict[str, Any]:
    """Cached ``ask``: one API call per pair id."""
    if cache is not None and pid in cache:
        return cache[pid]
    res = ask(client, ref, trg)
    if cache is not None:
        cache[pid] = res
    return res
