# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""CPU unit tests of the EXPERIMENTAL generative completion (completion/, scripts/generative_fill.py).

No model weights, no network: the FLUX generators and the VLM are replaced by stubs.
Run: python -m unittest tests.test_generative_completion
"""
import json
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import dense_warp  # noqa: E402
import generative_fill as cli  # noqa: E402
from completion import colour, common, flux2, pipeline, prompts, stage1, stage2, vlm  # noqa: E402
from completion.prep import prepare_pair  # noqa: E402
from completion.warp import load_export  # noqa: E402

H, W = common.CANVAS_H, common.CANVAS_W


# --------------------------------------------------------------------------- synthetic data
def make_export(path: str, bbox: Tuple[int, int, int, int] = (1400, 2800, 2500, 5000)) -> None:
    """A small synthetic ``--export-warp`` file: rectangular hull, target = a shifted textured image."""
    import cv2
    y0, y1, x0, x1 = bbox
    rng = np.random.default_rng(0)
    th, tw = 1080, 1920
    tex = cv2.GaussianBlur(rng.random((th, tw, 3)).astype(np.float32) * 255.0, (0, 0), 3)
    tex = np.clip((tex - tex.mean()) * 4.0 + 127.0, 0, 255)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    u = xx - (common.REF_X0 + 500)                 # the target sits 500 px to the right of I_ref
    v = yy - common.REF_Y0
    inside = (u >= 0) & (u <= tw - 1) & (v >= 0) & (v <= th - 1)
    np.savez(path, inv_map=np.stack([u, v]).astype(np.float32), coverage=inside.astype(np.float32),
             warp_certainty=np.where(inside, 0.9, 0.0).astype(np.float32), hull=np.ones((y1 - y0, x1 - x0), bool),
             pre_blend_img=(tex.transpose(2, 0, 1) / 255.0).astype(np.float32), bbox=np.array(bbox),
             canvas_hw=np.array([H, W]))


def make_pc(bbox: Tuple[int, int, int, int] = (1400, 2800, 2500, 5000)) -> np.ndarray:
    """PC canvas: smooth non-black content inside the hull, black outside."""
    y0, y1, x0, x1 = bbox
    pc = np.zeros((H, W, 3), np.uint8)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pc[y0:y1, x0:x1] = np.stack([(xx // 7) % 200 + 20, (yy // 5) % 200 + 20, ((xx + yy) // 9) % 200 + 20], -1)
    return pc


# --------------------------------------------------------------------------- tile planning
class TilePlanTest(unittest.TestCase):
    def test_tiles_cover_active_region_inside_array(self) -> None:
        act = np.zeros((2200, 3600), bool)
        act[100:2100, 200:3500] = True
        tiles = common.plan_tiles(act)
        self.assertGreater(len(tiles), 1)
        cover = np.zeros_like(act)
        for t in tiles:
            self.assertTrue(0 <= t["y"] and t["y"] + common.TILE <= act.shape[0])
            self.assertTrue(0 <= t["x"] and t["x"] + common.TILE <= act.shape[1])
            cover[t["y"]:t["y"] + common.TILE, t["x"]:t["x"] + common.TILE] = True
        self.assertTrue(cover[act].all())
        ys = sorted({t["y"] for t in tiles})
        self.assertTrue(all(b - a <= common.STRIDE for a, b in zip(ys, ys[1:])))

    def test_small_region_one_tile_and_sparse_tiles_dropped(self) -> None:
        act = np.zeros((2200, 3600), bool)
        act[500:700, 500:700] = True
        self.assertEqual(len(common.plan_tiles(act)), 1)
        act[2000:2002, 3000:3002] = True        # 4 px of 1024^2 < MIN_FRAC: that tile is dropped
        self.assertEqual(len(common.plan_tiles(act)), 1)
        self.assertEqual(common.plan_tiles(np.zeros((300, 300), bool)), [])

    def test_order_is_by_distance_from_ref_centre(self) -> None:
        act = np.zeros((2200, 3600), bool)
        act[:, :] = True
        tiles = common.order_tiles(common.plan_tiles(act), 1400, 2500)
        cy, cx = common.REF_Y0 + common.REF_H / 2 - 1400, common.REF_X0 + common.REF_W / 2 - 2500
        d = [np.hypot(t["y"] + common.TILE / 2 - cy, t["x"] + common.TILE / 2 - cx) for t in tiles]
        self.assertEqual(d, sorted(d))

    def test_ramp(self) -> None:
        r = common.tile_ramp(768, 768, 3000, 3000)          # interior tile: ramps on all four sides
        self.assertEqual(r.shape, (common.TILE, common.TILE))
        self.assertLess(r[0, 500], 0.01)
        self.assertEqual(float(r[512, 512]), 1.0)
        r0 = common.tile_ramp(0, 0, 1024, 1024)             # tile that fills the array: no ramp at all
        self.assertTrue((r0 == 1.0).all())

    def test_trg_box_needs_enough_mapped_px(self) -> None:
        u8 = np.full((300, 300), 500.0, np.float32)
        v8 = np.full((300, 300), 400.0, np.float32)
        ok = np.zeros((300, 300), bool)
        self.assertIsNone(common.tile_trg_box(u8, v8, ok, 0, 0, (1080, 1920)))
        ok[:] = True
        y0, y1, x0, x1 = common.tile_trg_box(u8, v8, ok, 0, 0, (1080, 1920))
        self.assertGreaterEqual(y1 - y0, int(common.PARAMS["TRG_MIN"]))
        self.assertTrue(0 <= x0 < x1 <= 1920 and 0 <= y0 < y1 <= 1080)

    def test_lr_size_multiple_of_16(self) -> None:
        lh, lw = common.lr_size(1111, 2017)
        self.assertEqual((lh % 16, lw % 16), (0, 0))
        self.assertEqual(lw, 1536)


# --------------------------------------------------------------------------- hold masks
class HoldMaskTest(unittest.TestCase):
    def test_stage1_strength(self) -> None:
        w = np.array([[0.0, 1.0, 0.5, 0.0]], np.float32)
        ref = np.array([[0.0, 0.0, 0.0, 1.0]], np.float32)
        valid = np.array([[1.0, 1.0, 1.0, 1.0]], np.float32)
        s = stage1.stage1_strength(w, ref, valid, 1.0)
        np.testing.assert_allclose(s, [[1.0, 0.0, 0.5, 0.0]])       # free, hard anchor, partial, I_ref held
        s2 = stage1.stage1_strength(w, ref, np.zeros_like(valid), 1.0)
        np.testing.assert_allclose(s2, np.ones_like(s2))             # invalid px are always free (even I_ref rows)

    def test_stage2_strength_holds_ref_and_scales_with_w(self) -> None:
        e = np.array([[False, True, True]])
        w = np.array([[0.0, 1.0, 0.25]], np.float32)
        np.testing.assert_allclose(stage2.stage2_strength(w, e), [[0.0, 0.0, 0.45]], atol=1e-6)

    def test_token_strength_is_mean_over_16px_tokens(self) -> None:
        s = np.zeros((32, 48), np.float32)
        s[:16, :16] = 1.0
        s[16:, 16:32] = 0.5
        t = flux2.token_strength(s, 32, 48)
        np.testing.assert_allclose(t, [[1, 0, 0], [0, 0.5, 0]])

    def test_hold_callback_resets_held_tokens_only(self) -> None:
        import torch

        class Sched:
            sigmas = torch.tensor([1.0, 0.5, 0.2, 0.0])
            step_index = 0

        class Pipe:
            scheduler = Sched()

        x0 = torch.full((1, 4, 2), 10.0)
        eps = torch.full((1, 4, 2), -4.0)
        st = torch.tensor([0.0, 0.3, 0.6, 1.0]).reshape(1, 4, 1)
        cb = flux2.make_hold_callback(x0, eps, st)
        gen = torch.full((1, 4, 2), 7.0)
        for step, sg in enumerate([1.0, 0.5, 0.2]):
            Pipe.scheduler.step_index = step
            out = cb(Pipe, step, None, {"latents": gen.clone()})["latents"][0, :, 0]
            known = (1 - sg) * 10.0 + sg * -4.0
            free = [(s >= sg) and (s > 0) for s in (0.0, 0.3, 0.6, 1.0)]
            for tok, f in enumerate(free):
                self.assertAlmostEqual(float(out[tok]), 7.0 if f else known, places=5, msg=f"step {step} token {tok}")
        # strength 0 is held at every step; strength 1 is free at every step
        self.assertEqual(free[0], False)


# --------------------------------------------------------------------------- colour transfer / lock
class ColourAndLockTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        import cv2
        base = cv2.GaussianBlur(rng.random((200, 300, 3)).astype(np.float32) * 255, (0, 0), 6)
        self.dst = np.clip(base * 0.5 + 60, 0, 255).astype(np.uint8)
        self.src = np.clip(255 - base * 0.5, 0, 255).astype(np.uint8)
        self.mask = np.ones((200, 300), bool)

    def test_mean_std_transfer_matches_target_statistics(self) -> None:
        import cv2
        common.PARAMS["COL_MIN_PX"] = 1000
        try:
            t = colour.fit_lab_affine(self.src.astype(np.float32), self.dst.astype(np.float32), self.mask)
        finally:
            common.PARAMS["COL_MIN_PX"] = 5000
        self.assertEqual(t["mode"], "meanstd,meanstd,meanstd")
        out = colour.apply_lab_affine(self.src.astype(np.float32), t)
        lo, hi = common.PARAMS["COL_GAIN"]
        self.assertTrue(all(lo <= a <= hi for a in t["a"]))
        m = self.mask
        lab_o = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[m]
        lab_s = cv2.cvtColor(self.src, cv2.COLOR_RGB2LAB).astype(np.float32)[m]
        lab_d = cv2.cvtColor(self.dst, cv2.COLOR_RGB2LAB).astype(np.float32)[m]
        err_after = np.abs(lab_o.mean(0) - lab_d.mean(0)).max()
        err_before = np.abs(lab_s.mean(0) - lab_d.mean(0)).max()
        self.assertLess(err_after, 0.3 * err_before)

    def test_identity_when_overlap_too_small(self) -> None:
        t = colour.fit_lab_affine(self.src.astype(np.float32), self.dst.astype(np.float32), self.mask)  # 60k px > min
        self.assertNotEqual(t["mode"], "identity")
        small = np.zeros_like(self.mask)
        small[:30, :30] = True
        t = colour.fit_lab_affine(self.src.astype(np.float32), self.dst.astype(np.float32), small)
        self.assertEqual((t["mode"], t["a"], t["b"]), ("identity", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]))
        np.testing.assert_allclose(colour.apply_lab_affine(self.src.astype(np.float32), t), self.src, atol=3.0)  # Lab 8-bit

    def test_sharp_gate_flags_blurry_rewarp(self) -> None:
        import cv2
        rng = np.random.default_rng(2)
        sharp = (rng.random((400, 400, 3)) * 255).astype(np.uint8)
        blurry = cv2.GaussianBlur(sharp, (0, 0), 3)
        ref = np.ones((400, 400), bool)
        q_sharp = colour.sharp_gate(sharp.astype(np.float32), sharp, ref)
        q_blur = colour.sharp_gate(blurry.astype(np.float32), sharp, ref)
        self.assertGreater(float(q_sharp.mean()), 0.9)
        self.assertLess(float(q_blur.mean()), 0.2)

    def test_lowfreq_lock(self) -> None:
        rng = np.random.default_rng(3)
        import cv2
        guide = cv2.GaussianBlur(rng.random((300, 400, 3)).astype(np.float32) * 255, (0, 0), 8)
        work = guide + 30.0 + rng.normal(0, 5, guide.shape).astype(np.float32)   # offset (low freq) + noise
        e = np.ones((300, 400), bool)
        e[:, :100] = False
        w = np.zeros((300, 400), np.float32)
        out = stage2.lowfreq_lock(work, guide, w, e, 1.0)
        sig = 2.0
        inner = (slice(50, 250), slice(150, 350))
        d_before = np.abs(common.lowpass_plain(work, sig) - common.lowpass_plain(guide, sig))[inner].mean()
        d_after = np.abs(common.lowpass_plain(out, sig) - common.lowpass_plain(guide, sig))[inner].mean()
        self.assertLess(d_after, 0.1 * d_before)
        self.assertTrue(np.array_equal(out[:, :100], work[:, :100]))              # outside E untouched
        w1 = np.ones_like(w)
        self.assertTrue(np.array_equal(stage2.lowfreq_lock(work, guide, w1, e, 1.0), work))   # w = 1 -> held


# --------------------------------------------------------------------------- prompts / VLM
def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


SCENE = {"setting": "indoor", "scene_type": "shopping mall", "main_elements": ["white floor", "glass railing"],
         "lighting_colour": "warm artificial light", "texture_detail": "smooth tiles",
         "do_not_add": ["sky", "People", {"x": "cars"}, "floor lamp"], "prompt": "A bright mall with a white floor."}


class PromptTest(unittest.TestCase):
    def test_dna_drops_items_contradicting_the_description(self) -> None:
        keep = prompts.consistent_dna(SCENE)
        self.assertNotIn("floor lamp", keep)          # 'floor' occurs in the description
        self.assertIn("sky", keep)
        self.assertIn("cars", keep)                   # dict item flattened

    def test_scene_text_and_prompts(self) -> None:
        txt = prompts.scene_text(SCENE)
        self.assertTrue(txt.startswith("Scene: indoor shopping mall."))
        self.assertIn("Visible elements: white floor; glass railing.", txt)
        self.assertIn("Must not appear: sky, People, cars.", txt)
        self.assertEqual(prompts.s1_prompt(SCENE), prompts.S1_HEAD + " " + txt)
        self.assertEqual(prompts.s2_prompt(SCENE), prompts.S2_HEAD + " " + txt)
        self.assertEqual(prompts.s1_prompt(None), prompts.S1_HEAD + " " + prompts.NEUTRAL_SCENE)
        self.assertEqual(prompts.s2_prompt("  my   text "), prompts.S2_HEAD + " my text")


class FakeClient:
    """OpenAI client stub: ``chat.completions.create`` returns a canned answer or raises."""

    def __init__(self, answer: Any = None, error: Exception = None) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.answer, self.error = answer, error
        self.chat = self
        self.completions = self

    def create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        if self.error:
            raise self.error
        msg = type("M", (), {"content": json.dumps(self.answer)})
        return type("R", (), {"choices": [type("C", (), {"message": msg})]})


class VlmTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ref = np.zeros((1080, 1920, 3), np.uint8)
        self.trg = np.full((1080, 1920, 3), 90, np.uint8)

    def test_ask_sends_fixed_request_and_images_as_jpeg(self) -> None:
        c = FakeClient(SCENE)
        out = vlm.ask(c, self.ref, self.trg)
        self.assertEqual(out["setting"], "indoor")
        kw = c.calls[0]
        self.assertEqual((kw["model"], kw["temperature"]), ("gpt-4o-mini", 0))
        content = kw["messages"][0]["content"]
        self.assertEqual(content[0]["text"], vlm.VLM_INSTR)
        urls = [x["image_url"]["url"] for x in content if x["type"] == "image_url"]
        self.assertEqual(len(urls), 2)
        self.assertTrue(all(u.startswith("data:image/jpeg;base64,") for u in urls))
        self.assertTrue(all(x["image_url"]["detail"] == "high" for x in content if x["type"] == "image_url"))

    def test_error_messages_never_contain_the_key(self) -> None:
        secret = "sk-proj-AbCdEf1234567890_xyz"
        old = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = secret
        try:
            c = FakeClient(error=RuntimeError(f"401 invalid key {secret}; Bearer {secret}"))
            with self.assertRaises(vlm.VlmError) as cm:
                vlm.ask(c, self.ref, self.trg, retries=2, sleep=lambda s: None)
            self.assertNotIn(secret, str(cm.exception))
            self.assertNotIn("AbCdEf", str(cm.exception))
            self.assertIn("sk-***", str(cm.exception))
            self.assertEqual(len(c.calls), 2)
        finally:
            if old is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = old

    def test_key_only_from_environment(self) -> None:
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with self.assertRaises(vlm.VlmError) as cm:
                vlm.make_client()
            self.assertIn("OPENAI_API_KEY", str(cm.exception))
        finally:
            if old is not None:
                os.environ["OPENAI_API_KEY"] = old
        with open(os.path.join(ROOT, "completion", "vlm.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("expanduser", src)           # no key file is ever opened

    def test_malformed_answer_is_rejected(self) -> None:
        with self.assertRaises(vlm.VlmError):
            vlm.ask(FakeClient({"setting": "indoor"}), self.ref, self.trg, retries=1)

    def test_scene_prompt_file_formats(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            by_pair = os.path.join(d, "a.json")
            _write(by_pair, json.dumps({"90005_000000": SCENE, "90007_000000": "plain text scene"}))
            self.assertEqual(vlm.load_scene_file(by_pair, "90005_000000"), SCENE)
            self.assertEqual(vlm.load_scene_file(by_pair, "90007_000000"), "plain text scene")
            with self.assertRaises(vlm.VlmError):
                vlm.load_scene_file(by_pair, "00001_000000")
            single = os.path.join(d, "b.json")
            _write(single, json.dumps(SCENE))
            self.assertEqual(vlm.load_scene_file(single, "anything"), SCENE)
            txt = os.path.join(d, "c.txt")
            _write(txt, "A  calm\nstreet.")
            self.assertEqual(vlm.load_scene_file(txt, "x"), "A calm street.")

    def test_cache_calls_api_once_per_pair(self) -> None:
        c = FakeClient(SCENE)
        cache: Dict[str, Any] = {}
        vlm.describe(c, self.ref, self.trg, cache, "p")
        vlm.describe(c, self.ref, self.trg, cache, "p")
        self.assertEqual(len(c.calls), 1)


# --------------------------------------------------------------------------- end-to-end with stubs
class StubTiles:
    """Stage 2 stub: returns noise for every tile and records the calls."""

    def __init__(self) -> None:
        self.calls: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str, int]] = []

    def __call__(self, tile: np.ndarray, s_px: np.ndarray, trg: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        self.calls.append((tile, s_px, trg, prompt, seed))
        return np.random.default_rng(seed).integers(0, 256, tile.shape).astype(np.float32)


class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        cls.name = "fove_test_pairs_90001_000000_ref__trg"
        os.makedirs(os.path.join(d, "export"))
        os.makedirs(os.path.join(d, "pc"))
        make_export(os.path.join(d, "export", cls.name + ".npz"))
        cls.pc = make_pc()
        Image.fromarray(cls.pc).save(os.path.join(d, "pc", cls.name + ".png"), compress_level=1)
        cls.exp = load_export(os.path.join(d, "export", cls.name + ".npz"))
        cls.prep = prepare_pair(cls.exp, cls.pc)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def setUp(self) -> None:
        # prepare_pair is deterministic and slow on a full canvas: the orchestration tests reuse the prepared pair
        # computed (and checked) in setUpClass.
        self._orig_prepare = pipeline.prepare_pair
        pipeline.prepare_pair = lambda exp, pc, gate=True: self.prep

    def tearDown(self) -> None:
        pipeline.prepare_pair = self._orig_prepare

    def test_prep_shapes_and_maps(self) -> None:
        p = self.prep
        lh, lw = p.lr_hw
        self.assertEqual((lh % 16, lw % 16, lw), (0, 0, 1536))
        for a in (p.w_lr, p.ref_lr, p.valid_lr):
            self.assertEqual(a.shape, (lh, lw))
        self.assertEqual(p.ref_img.shape, (1080, 1920, 3))
        self.assertTrue(np.array_equal(p.ref_img, self.pc[common.REF_Y0:common.REF_Y0 + 1080,
                                                           common.REF_X0:common.REF_X0 + 1920]))
        self.assertFalse((p.e & common.ref_mask()[1400:2800, 2500:5000]).any())
        self.assertGreater(p.stats["w_mean_E"], 0.0)       # part of the expanded region is covered by the target

    def test_end_to_end_with_stubs_keeps_invariants(self) -> None:
        d = self.tmp.name
        out_dir = os.path.join(d, "out")
        tiles = StubTiles()
        s1_calls: List[Tuple[Any, int]] = []

        def s1_factory(cfg: pipeline.GenerativeConfig):
            def run(prep: Any, scene: Any, seed: int) -> Image.Image:
                s1_calls.append((scene, seed))
                lh, lw = prep.lr_hw
                return Image.fromarray(prep.draft_lr).resize((lw, lh))
            return run, lambda: None

        client = FakeClient(SCENE)
        cfg = pipeline.GenerativeConfig(seed=3)
        stats = pipeline.run_generative([self.name], os.path.join(d, "export"), os.path.join(d, "pc"), out_dir, cfg,
                                        client=client, stage1_factory=s1_factory,
                                        stage2_factory=lambda c: (tiles, lambda: None))
        out = np.asarray(Image.open(os.path.join(out_dir, self.name + ".png")))
        ref = common.ref_mask()
        self.assertTrue(np.array_equal(out[ref], self.pc[ref]))                    # I_ref bit-exact
        hull = np.zeros((H, W), bool)
        hull[1400:2800, 2500:5000] = True
        self.assertFalse(out[~hull].any())                                         # outside the hull is 0
        self.assertTrue((out[hull & ~ref].max(-1) > 0).mean() > 0.9)               # the expanded region is filled
        self.assertEqual(len(client.calls), 1)                                     # one VLM call per pair
        self.assertEqual(s1_calls[0][0], SCENE)
        self.assertEqual(s1_calls[0][1], 3)
        self.assertGreater(len(tiles.calls), 1)
        seeds = [c[4] for c in tiles.calls]
        self.assertEqual(seeds, [3000 + k for k in range(len(seeds))])
        for tile, s_px, trg, prompt, _ in tiles.calls:
            self.assertEqual((tile.shape, s_px.shape, tile.dtype), ((1024, 1024, 3), (1024, 1024), np.uint8))
            self.assertTrue(prompt.startswith(prompts.S2_HEAD))
            self.assertGreaterEqual(min(trg.shape[:2]), 64)
            self.assertTrue(float(s_px.max()) <= 1.0 and float(s_px.min()) >= 0.0)
        with open(os.path.join(out_dir, "scene_prompts.json"), encoding="utf-8") as fh:
            saved = json.load(fh)
        self.assertEqual(saved["90001_000000"]["setting"], "indoor")
        self.assertIn("stage2", stats["90001_000000"])
        self.assertTrue(os.path.exists(os.path.join(out_dir, "stage1", self.name + "_s1.png")))

    def test_no_vlm_uses_neutral_prompt_and_makes_no_api_call(self) -> None:
        d = self.tmp.name
        tiles = StubTiles()
        seen: List[Any] = []

        def s1_factory(cfg: pipeline.GenerativeConfig):
            def run(prep: Any, scene: Any, seed: int) -> Image.Image:
                seen.append(scene)
                return Image.fromarray(prep.draft_lr)
            return run, lambda: None

        client = FakeClient(SCENE)
        cfg = pipeline.GenerativeConfig(use_vlm=False)
        pipeline.run_generative([self.name], os.path.join(d, "export"), os.path.join(d, "pc"),
                                os.path.join(d, "out_novlm"), cfg, client=client, stage1_factory=s1_factory,
                                stage2_factory=lambda c: (tiles, lambda: None))
        self.assertEqual(seen, [None])
        self.assertEqual(client.calls, [])
        self.assertTrue(all(c[3] == prompts.s2_prompt(None) for c in tiles.calls))

    def test_finalize_forces_ref_exact_and_zero_outside_hull(self) -> None:
        y0, y1, x0, x1 = self.prep.bbox
        work = np.full((y1 - y0, x1 - x0, 3), 100.0, np.float32)       # garbage everywhere, also over I_ref
        out = stage2.finalize(work, self.prep, self.pc)
        ref = common.ref_mask()
        self.assertTrue(np.array_equal(out[ref], self.pc[ref]))
        self.assertFalse(out[:y0].any() or out[y1:].any() or out[:, :x0].any() or out[:, x1:].any())
        self.assertTrue((out[y0:y1, x0:x1][~ref[y0:y1, x0:x1]] == 100).all())

    def test_run_stage2_rejects_wrong_tile_shape(self) -> None:
        s1 = Image.fromarray(self.prep.draft_lr)
        with self.assertRaises(ValueError):
            stage2.run_stage2(self.prep, s1, self.pc, None, 0, lambda *a: np.zeros((8, 8, 3), np.float32))

    def test_dense_cli_matches_dense_warp(self) -> None:
        d = self.tmp.name
        out_dir = os.path.join(d, "out_dense")
        self.assertEqual(cli.main(["--export-dir", os.path.join(d, "export"), "--pc-dir", os.path.join(d, "pc"),
                                   "--out-dir", out_dir, "--mode", "dense"]), 0)
        got = np.asarray(Image.open(os.path.join(out_dir, "dense", self.name + ".png")))
        ref, _, _ = dense_warp.dense_warp_pair(os.path.join(d, "export", self.name + ".npz"), self.pc, None)
        self.assertTrue(np.array_equal(got, ref))
        with open(os.path.join(out_dir, "stats.json"), encoding="utf-8") as fh:
            stats = json.load(fh)
        self.assertFalse(stats["experimental"])

    def test_generative_cli_rejects_ref_root(self) -> None:
        d = self.tmp.name
        rc = cli.main(["--export-dir", os.path.join(d, "export"), "--pc-dir", os.path.join(d, "pc"),
                       "--out-dir", os.path.join(d, "o2"), "--mode", "generative", "--ref-root", d])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
