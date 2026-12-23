# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Fixed prompt templates of the generative completion. The scene description (VLM JSON, a plain-text file, or the neutral
fallback) fills the slots; nothing is edited per image."""
import re
from typing import Any, Dict, List, Union

S1_HEAD = (
    "Image 1 is a rough draft of a wide-angle photo: its outer parts are blurry, smeared, ghosted or patchy. "
    "Image 2 is the sharp original photo that sits at the centre of Image 1. Image 3 is a second photo of the same "
    "scene from a nearby viewpoint and shows the true appearance of the surroundings. "
    "Produce the finished wide-angle photo: keep the layout, perspective and every object of Image 1 exactly in place, "
    "make the whole image a clean, uniformly sharp, photorealistic continuation of Image 2 with the same colours, "
    "white balance and exposure, and take the true look of objects and textures from Image 3. "
    "Do not add new objects, no text."
)
S2_HEAD = (
    "Image 1 is a soft, low-detail crop of a photo. Image 2 shows the same place photographed sharply from a nearby "
    "viewpoint. Make Image 1 a crisp, high-resolution photo with fine natural detail like Image 2, keeping its exact "
    "layout, perspective, colours and every object in place. Do not add new objects, no text."
)
NEUTRAL_SCENE = "A sharp, high quality photograph, natural continuation of the same scene, same lighting and colours."

#: A scene description is the VLM's JSON object, a verbatim text, or None (neutral prompt, ``--no-vlm``).
Scene = Union[Dict[str, Any], str, None]


def _s(x: Any) -> str:
    """VLM list items are normally strings; flatten dict / list items to text."""
    if isinstance(x, dict):
        return " ".join(_s(y) for y in x.values())
    if isinstance(x, (list, tuple)):
        return " ".join(_s(y) for y in x)
    return str(x)


def consistent_dna(v: Dict[str, Any]) -> List[str]:
    """Filtered do-not-add list. Fixed rule: drop an item if any of its words (>= 3 letters) occurs in the VLM's own
    description of the scene (the VLM sometimes lists "sky" as forbidden while describing a blue sky)."""
    desc = " ".join([v.get("prompt", ""), v.get("lighting_colour", ""), v.get("texture_detail", ""),
                     v.get("scene_type", "")] + [_s(e) for e in v.get("main_elements", [])]).lower()
    words = set(re.findall(r"[a-z]{3,}", desc))
    words |= {w[:-1] for w in words if w.endswith("s")}
    keep = []
    for it in v.get("do_not_add", []):
        it = _s(it)
        ws = [x[:-1] if x.endswith("s") else x for x in re.findall(r"[a-z]{3,}", it.lower())]
        if not any(x in words for x in ws):
            keep.append(it)
    return keep


def scene_text(v: Union[Dict[str, Any], str]) -> str:
    """Scene slot of the prompts from a VLM JSON object (or a verbatim text)."""
    if isinstance(v, str):
        return " ".join(v.split())
    els = "; ".join(_s(e) for e in v.get("main_elements", [])[:10])
    dna = ", ".join(consistent_dna(v)[:10])
    s = (f"Scene: {v.get('setting', '')} {v.get('scene_type', '')}. {v.get('prompt', '')} "
         f"Visible elements: {els}. Lighting and colour: {v.get('lighting_colour', '')} "
         f"Fine detail: {v.get('texture_detail', '')}")
    if dna:
        s += f" Must not appear: {dna}."
    return " ".join(s.split())


def s1_prompt(scene: Scene) -> str:
    """Stage 1 prompt (whole expanded region)."""
    return S1_HEAD + " " + (scene_text(scene) if scene else NEUTRAL_SCENE)


def s2_prompt(scene: Scene) -> str:
    """Stage 2 prompt (full-resolution tiles)."""
    return S2_HEAD + " " + (scene_text(scene) if scene else NEUTRAL_SCENE)

