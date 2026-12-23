# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""EXPERIMENTAL generative completion: orchestration over a set of pairs.

Per pair:  Stage 0 scene description (VLM / file / neutral)  ->  CPU preparation  ->  Stage 1 (FLUX.2 [dev], whole
region, long side 1536)  ->  Stage 2 (FLUX.2 [klein] 4B tiles + low-frequency lock). The two models run one after the
other over all pairs (phase A: Stage 1, phase B: Stage 2) so that only one of them occupies the GPU at a time.
"""
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from completion import flux2, prompts, stage1, stage2, vlm
from completion.common import CANVAS_H, CANVAS_W, PARAMS, REF_H, REF_W, REF_X0, REF_Y0, pair_id
from completion.prep import PairPrep, prepare_pair
from completion.warp import load_export

Stage1Fn = Callable[[PairPrep, prompts.Scene, int], Image.Image]


@dataclass
class GenerativeConfig:
    """Options of the generative mode (everything else is fixed, see ``completion.common.PARAMS``)."""
    seed: int = 0
    use_vlm: bool = True                 # False: neutral prompt (--no-vlm)
    scene_file: Optional[str] = None     # precomputed description (--scene-prompt-file); takes precedence over the VLM
    stage1_model: str = str(flux2.STAGE1_CFG["model"])
    stage2_model: str = str(flux2.STAGE2_CFG["model"])
    device: str = "cuda"
    gate: bool = True                    # re-warp sharpness gate; False only for ablations


def _load_pc(pc_dir: str, name: str) -> np.ndarray:
    path = os.path.join(pc_dir, name + ".png")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    pc = np.asarray(Image.open(path).convert("RGB"))
    if pc.shape[:2] != (CANVAS_H, CANVAS_W):
        raise ValueError(f"{path}: expected a {CANVAS_W}x{CANVAS_H} canvas, got {pc.shape[1]}x{pc.shape[0]}")
    return pc


def vlm_images(exp: Dict[str, np.ndarray], pc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The two images shown to the VLM: I_ref (PC reference rectangle) and I_trg (export pre-blend image), uint8."""
    trg = np.clip(exp["pre_blend_img"].astype(np.float32).transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return pc[REF_Y0:REF_Y0 + REF_H, REF_X0:REF_X0 + REF_W], trg


def scene_for(pid: str, exp: Dict[str, np.ndarray], pc: np.ndarray, cfg: GenerativeConfig,
              client: Any, cache: Dict[str, Any]) -> prompts.Scene:
    """Stage 0: scene description of one pair (file > VLM > neutral)."""
    if cfg.scene_file:
        return vlm.load_scene_file(cfg.scene_file, pid)
    if not cfg.use_vlm:
        return None
    ref, trg = vlm_images(exp, pc)
    return vlm.describe(client, ref, trg, cache, pid)


def env_info() -> Dict[str, str]:
    """Versions of the generative stack (recorded in stats.json)."""
    info: Dict[str, str] = {}
    for mod in ("torch", "diffusers", "transformers", "bitsandbytes", "accelerate", "openai"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001  (not installed / not importable: just not recorded)
            pass
    return info


def default_stage1(cfg: GenerativeConfig) -> Tuple[Stage1Fn, Callable[[], None]]:
    """Load FLUX.2 [dev] and return (runner, closer)."""
    stage_cfg = dict(flux2.STAGE1_CFG, model=cfg.stage1_model)
    holder = [flux2.load_pipeline("dev", cfg.stage1_model, cfg.device)]

    def run(prep: PairPrep, scene: prompts.Scene, seed: int) -> Image.Image:
        return stage1.run_stage1(holder[0], prep, scene, seed, stage_cfg, cfg.device)

    def close() -> None:
        holder.clear()
        flux2.free_gpu()

    return run, close


def default_stage2(cfg: GenerativeConfig) -> Tuple[stage2.TileGenerator, Callable[[], None]]:
    """Load FLUX.2 [klein] 4B and return (tile generator, closer)."""
    gen = flux2.KleinTileGenerator(cfg.stage2_model, cfg.device, cfg=dict(flux2.STAGE2_CFG, model=cfg.stage2_model))

    def close() -> None:
        gen.pipe = None
        flux2.free_gpu()

    return gen, close


def _peak_vram_gb() -> Optional[float]:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    except ImportError:
        pass
    return None


def _reset_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def run_generative(names: List[str], export_dir: str, pc_dir: str, out_dir: str, cfg: GenerativeConfig,
                   client: Any = None,
                   stage1_factory: Optional[Callable[[GenerativeConfig], Tuple[Stage1Fn, Callable[[], None]]]] = None,
                   stage2_factory: Optional[Callable[[GenerativeConfig], Tuple[stage2.TileGenerator,
                                                                               Callable[[], None]]]] = None
                   ) -> Dict[str, Dict[str, Any]]:
    """Run the generative completion on the export stems ``names``; writes ``<out_dir>/<name>.png`` (+ scene_prompts.json, stage1/).

    ``client`` (VLM) and the two factories are injectable for tests. Returns the per-pair stats.
    """
    os.makedirs(os.path.join(out_dir, "stage1"), exist_ok=True)
    if client is None and cfg.use_vlm and not cfg.scene_file:
        client = vlm.make_client()  # fail fast (missing key / package) before the 15 GB model download
    stats: Dict[str, Dict[str, Any]] = {}
    scenes: Dict[str, Any] = {}
    cache: Dict[str, Any] = {}
    s1_imgs: Dict[str, Image.Image] = {}

    # ---- phase A: Stage 0 + preparation + Stage 1
    run1, close1 = (stage1_factory or default_stage1)(cfg)
    try:
        for name in names:
            pid = pair_id(name)
            t0 = time.time()
            exp = load_export(os.path.join(export_dir, name + ".npz"))
            pc = _load_pc(pc_dir, name)
            scene = scene_for(pid, exp, pc, cfg, client, cache)
            scenes[name] = scene
            prep = prepare_pair(exp, pc, cfg.gate)
            _reset_peak()
            t1 = time.time()
            s1 = run1(prep, scene, cfg.seed)
            if s1.size != (prep.lr_hw[1], prep.lr_hw[0]):
                raise RuntimeError(f"Stage 1 returned {s1.size}, expected {prep.lr_hw[::-1]}")
            s1.save(os.path.join(out_dir, "stage1", name + "_s1.png"))
            s1_imgs[name] = s1
            stats[pid] = dict(prep.stats, scene="neutral" if scene is None else "given" if cfg.scene_file else "vlm",
                              stage1_sec=round(time.time() - t1, 1), stage1_peak_vram_gb=_peak_vram_gb(),
                              total_stage0_1_sec=round(time.time() - t0, 1))
    finally:
        close1()
    with open(os.path.join(out_dir, "scene_prompts.json"), "w", encoding="utf-8") as fh:
        json.dump({pair_id(n): s for n, s in scenes.items()}, fh, indent=1, ensure_ascii=False)

    # ---- phase B: Stage 2 + final composition
    gen2, close2 = (stage2_factory or default_stage2)(cfg)
    try:
        for name in names:
            pid = pair_id(name)
            exp = load_export(os.path.join(export_dir, name + ".npz"))
            pc = _load_pc(pc_dir, name)
            prep = prepare_pair(exp, pc, cfg.gate)
            _reset_peak()
            out, log = stage2.run_stage2(prep, s1_imgs[name], pc, scenes[name], cfg.seed, gen2)
            Image.fromarray(out).save(os.path.join(out_dir, name + ".png"), compress_level=1)
            stats[pid]["stage2"] = {k: v for k, v in log.items() if k != "tiles"}
            stats[pid]["stage2"]["peak_vram_gb"] = _peak_vram_gb()
            print(pid, {k: v for k, v in stats[pid].items() if k not in ("col", "deseam")}, flush=True)
    finally:
        close2()
    return stats


def params_record(cfg: GenerativeConfig) -> Dict[str, Any]:
    """Fixed parameters + options for stats.json."""
    return {"params": dict(PARAMS), "stage1": dict(flux2.STAGE1_CFG, model=cfg.stage1_model),
            "stage2": dict(flux2.STAGE2_CFG, model=cfg.stage2_model), "stage2_smax": stage2.S2_SMAX,
            "seed": cfg.seed, "vlm": (None if (cfg.scene_file or not cfg.use_vlm) else vlm.VLM_MODEL),
            "scene_file": cfg.scene_file, "gate": cfg.gate, "env": env_info()}
