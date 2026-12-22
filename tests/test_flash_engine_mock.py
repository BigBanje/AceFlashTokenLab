"""End-to-end mock integration tests for flash_engine.py & shipped workflow JSONs.

Verifies multi-stream cache alignment with unequal prefix lengths, front-loaded early stream
release, exact prefix continuation, STOP handling, plan caption rewriting, and workflow schemas.
"""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ACEFlashTokenLab.flash_engine import (
    MUSIC_START,
    STOPS,
    VOCAB,
    generate_guided_music_codes,
    resolve_plan_and_score,
    rewrite_plan_caption,
)
from ACEFlashTokenLab.sampler_core import (
    GuidanceScheduleConfig,
    MusicalSamplerConfig,
)


@dataclass
class _MockLayerCache:
    index: int = 0
    seen_tokens: list = None

    def __post_init__(self):
        if self.seen_tokens is None:
            self.seen_tokens = []


class _MockState:
    def __init__(self):
        self.released = False

    def release(self):
        self.released = True


class _MockKVCacheModel:
    def __init__(self, caches):
        self.caches = caches

    def load(self, state, device):
        return self


class _MockPrefetch:
    @staticmethod
    def malloc_graph_enabled(device):
        return False

    @staticmethod
    def cleanup_prefetch_queues():
        pass


class _MockMM:
    @staticmethod
    def throw_exception_if_processing_interrupted():
        pass


class _MockFlashLM(nn.Module):
    """Lightweight deterministic FlashLM stub matching ComfyUI FlashLM's exact method signatures."""

    def __init__(self, dim: int = 32):
        super().__init__()
        self.dim = dim
        self.config = type("Cfg", (), {"hidden_size": dim})()
        self.layers = nn.ModuleList([nn.Identity() for _ in range(24)])
        self.initial_state = type("Init", (), {"num_embeddings": 24576})()

        # Construct sparse deterministic embedding table so specific streams prefer distinct music tokens!
        g = torch.Generator().manual_seed(777)
        weight = torch.randn(VOCAB, dim, generator=g) * 0.05
        # Make codes 100, 200, 300 align cleanly with basis vectors 0, 1, 2; STOP[0] aligns with basis 3.
        weight[MUSIC_START + 100] = 0.0
        weight[MUSIC_START + 100, 0] = 6.0
        weight[MUSIC_START + 200] = 0.0
        weight[MUSIC_START + 200, 1] = 6.0
        weight[MUSIC_START + 300] = 0.0
        weight[MUSIC_START + 300, 2] = 6.0
        weight[STOPS[0]] = 0.0
        weight[STOPS[0], 3] = 6.0
        self.register_buffer("emb_weight", weight)
        self.step_calls = 0

    def embed_tokens(self, ids: torch.Tensor, out_dtype=None) -> torch.Tensor:
        out = self.emb_weight[ids]
        return out.to(out_dtype) if out_dtype is not None else out

    def compute_freqs_cis(self, positions, device):
        return positions

    def init_decode_buffers(self, batch, device, dtype, visits=32):
        hidden = torch.empty((batch, 1, self.dim), device=device, dtype=dtype)
        return hidden, None, 1, torch.empty_like(hidden)

    def step(self, tokens, layers, caches, rotary, buffers):
        self.step_calls += 1
        seq_len = tokens.shape[1]
        for c in caches:
            c.seen_tokens.extend(tokens[0].tolist())
            c.index += seq_len
        # Use the stream's first prefix token as a deterministic stream signature:
        #   10 -> primary stream (prefers code 100 slightly over code 200)
        #   20 -> score-base stream (prefers code 200)
        #   30 -> negative-style stream (strongly prefers code 200, dislikes 100)
        #   40 -> stop-trigger stream (emits STOP after 12 total tokens)
        sig = caches[0].seen_tokens[0]
        h = torch.zeros((1, 1, self.dim), device=tokens.device, dtype=buffers[0].dtype)
        if sig == 10:
            h[0, 0, 0] = 1.0  # code 100
            h[0, 0, 1] = 0.95  # code 200 (close runner-up)
        elif sig == 20:
            h[0, 0, 1] = 1.5  # code 200
            h[0, 0, 0] = 0.2
        elif sig == 30:
            h[0, 0, 1] = 1.6  # generic pop = code 200
            h[0, 0, 0] = -1.0  # dislikes code 100
        elif sig == 40:
            if caches[0].index >= 12:
                h[0, 0, 3] = 2.0  # trigger STOP!
            else:
                h[0, 0, 2] = 1.5  # code 300
        return h


def _mock_cache_factory(config, layers, capacity, device, dtype, kv_cache_mode):
    return [_MockLayerCache() for _ in layers]


class TestFlashEngineMock(unittest.TestCase):
    def setUp(self):
        self.lm = _MockFlashLM()

    def _run(self, **kwargs):
        return generate_guided_music_codes(
            self.lm,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cache_factory=_mock_cache_factory,
            state_cls=_MockState,
            kv_model_cls=_MockKVCacheModel,
            rope_fn=lambda x: x,
            prefetch_mod=_MockPrefetch,
            mm_mod=_MockMM,
            pbar_cls=None,
            **kwargs,
        )

    def test_dual_stream_unequal_prefixes_and_score_guidance_shift(self):
        # Primary has 9 prefix tokens; score_base has 4 prefix tokens (unequal lengths!).
        cfg_strict = MusicalSamplerConfig(
            temperature=0.0,  # greedy for deterministic check
            repetition_mode="none",
            score_guidance_scale=1.5,
        )
        codes_strict, tel_strict = self._run(
            primary_prefix_ids=[10, 1, 2, 3, 4, 5, 6, 7, 8],
            score_base_prefix_ids=[20, 1, 2, 3],
            limit=10,
            seed=42,
            sampler_cfg=cfg_strict,
        )
        self.assertEqual(codes_strict, [100] * 10)
        self.assertEqual(len(tel_strict.score_pmi), 10)

        # Now dial score_guidance_scale down to 0.0 -> follows score_base (code 200)!
        cfg_free = MusicalSamplerConfig(
            temperature=0.0,
            repetition_mode="none",
            score_guidance_scale=0.0,
        )
        codes_free, _ = self._run(
            primary_prefix_ids=[10, 1, 2, 3, 4, 5, 6, 7, 8],
            score_base_prefix_ids=[20, 1, 2, 3],
            limit=10,
            seed=42,
            sampler_cfg=cfg_free,
        )
        self.assertEqual(codes_free, [200] * 10)

    def test_front_loaded_style_schedule_releases_stream_early(self):
        self.lm.step_calls = 0
        # 50 steps = 2.0 seconds; front_loaded decays to 0.0 by 0.4s (step 10).
        sched = GuidanceScheduleConfig(mode="front_loaded", onset_seconds=0.2, decay_end_seconds=0.4, floor_ratio=0.0)
        cfg = MusicalSamplerConfig(
            temperature=0.0,
            repetition_mode="none",
            style_guidance_scale=0.8,
            style_schedule=sched,
        )
        codes, tel = self._run(
            primary_prefix_ids=[10, 1, 2],
            style_neg_prefix_ids=[30, 1, 2],
            limit=50,
            seed=7,
            sampler_cfg=cfg,
        )
        self.assertEqual(len(codes), 50)
        # Steps 0..9 ran 2 streams (20 calls), steps 10..49 ran 1 stream (40 calls) -> total 60 (NOT 100!).
        self.assertEqual(self.lm.step_calls, 60)
        self.assertEqual(len(tel.style_pmi), 10)

    def test_prefix_continuation_preserves_exact_prefix_and_continues(self):
        kept = [11, 22, 33, 44, 55]
        cfg = MusicalSamplerConfig(temperature=0.0, repetition_mode="none")
        codes, tel = self._run(
            primary_prefix_ids=[10, 1, 2],
            limit=12,
            seed=99,
            sampler_cfg=cfg,
            prefix_codes=kept,
        )
        self.assertEqual(codes[:5], kept)
        self.assertEqual(codes[5:], [100] * 7)
        self.assertEqual(len(tel.raw_entropy), 7)

    def test_stop_token_terminates_cleanly(self):
        cfg = MusicalSamplerConfig(temperature=0.0, repetition_mode="none")
        codes, _ = self._run(
            primary_prefix_ids=[40, 1, 2, 3],  # index starts at 4, triggers STOP at index >= 12 -> 8 codes
            limit=50,
            seed=1,
            sampler_cfg=cfg,
        )
        self.assertEqual(codes, [300] * 8)

    def test_min_frames_suppresses_premature_stop_token(self):
        cfg = MusicalSamplerConfig(temperature=0.0, repetition_mode="none")
        # Without min_frames, sig 40 stops after 8 frames; with min_frames=14, STOP is suppressed until step 14!
        codes, _ = self._run(
            primary_prefix_ids=[40, 1, 2, 3],
            limit=30,
            seed=1,
            sampler_cfg=cfg,
            min_frames=14,
        )
        self.assertEqual(len(codes), 14)

    def test_rewrite_plan_caption_preserves_all_other_fields(self):
        plan = '<think>\nbpm: 92\ncaption: "Smoky jazz"\nduration: 30\nkeyscale: "D minor"\nlanguage: "en"\ntimesignature: 4\n</think>'
        rewritten = rewrite_plan_caption(plan, "Generic pop")
        self.assertIn('caption: "Generic pop"', rewritten)
        self.assertIn("bpm: 92", rewritten)
        self.assertIn('keyscale: "D minor"', rewritten)
        self.assertNotIn("Smoky jazz", rewritten)

        # Multi-line YAML caption (e.g. folded/wrapped long plan caption) must be replaced cleanly.
        multiline_plan = (
            "<think>\n"
            "bpm: 130\n"
            "caption: >-\n"
            "  A lush acoustic ballad.\n"
            "  The arrangement features multiple vocal harmonies.\n"
            "duration: 30\n"
            'keyscale: "D minor"\n'
            "</think>"
        )
        rewritten_ml = rewrite_plan_caption(multiline_plan, "Bright piano")
        self.assertNotIn("The arrangement features", rewritten_ml)
        self.assertIn('caption: "Bright piano"', rewritten_ml)
        self.assertIn("bpm: 130", rewritten_ml)
        self.assertIn("duration: 30", rewritten_ml)
        import yaml

        parsed = yaml.safe_load(rewritten_ml.removeprefix("<think>").removesuffix("</think>").strip())
        self.assertEqual(parsed["bpm"], 130)
        self.assertEqual(parsed["caption"], "Bright piano")
        self.assertEqual(parsed["duration"], 30)

    def test_shipped_workflows_are_valid_json_and_links_resolve(self):
        wf_dir = Path(__file__).resolve().parents[1] / "workflows"
        workflow_names = (
            "1 - Music Generator.json",
            "2 - Audio to ABC.json",
            "3 - Token Remix.json",
            "4 - Extend & Repaint.json",
        )
        for name in workflow_names:
            data = json.loads((wf_dir / name).read_text(encoding="utf-8"))
            node_map = {n["id"]: n for n in data["nodes"]}
            for link in data["links"]:
                link_id, src_id, src_slot, dst_id, dst_slot, link_type = link
                self.assertIn(src_id, node_map, f"Broken src link {link_id} in {name}")
                self.assertIn(dst_id, node_map, f"Broken dst link {link_id} in {name}")
                self.assertLess(src_slot, len(node_map[src_id].get("outputs", [])), f"Bad src_slot in {name}")
                self.assertLess(dst_slot, len(node_map[dst_id].get("inputs", [])), f"Bad dst_slot in {name}")
                self.assertEqual(
                    node_map[dst_id]["inputs"][dst_slot]["type"],
                    link_type,
                    f"Link type mismatch on link {link_id} in {name}",
                )

    def test_comfyui_node_package_exports_and_widget_counts(self):
        import ACEFlashTokenLab as pkg

        expected = {
            "ACEFlashGuidedGenerator",
            "ACEFlashAdvancedOptions",
            "ACEFlashLoadABCFile",
            "ACEFlashABCTools",
            "ACEFlashSaveABCFile",
            "ACEFlashSaveSong",
            "ACEFlashSaveTokenBundle",
            "ACEFlashLoadTokenBundle",
            "ACEFlashReconditionTokens",
            "ACEFlashSectionRepaint",
            "ACEFlashHissyfilter",
        }
        self.assertEqual(set(pkg.NODE_CLASS_MAPPINGS.keys()), expected)
        self.assertEqual(set(pkg.NODE_DISPLAY_NAME_MAPPINGS.keys()), expected)
        for cls in pkg.NODE_CLASS_MAPPINGS.values():
            spec = cls.INPUT_TYPES()
            self.assertIn("required", spec)
            self.assertTrue(hasattr(cls, cls.FUNCTION))

        def count_widgets(node_type: str) -> int:
            spec = pkg.NODE_CLASS_MAPPINGS[node_type].INPUT_TYPES()
            n = 0
            for section in ("required", "optional"):
                for name, cfg in spec.get(section, {}).items():
                    if cfg[0] in ("MODEL", "CLIP", "AUDIO", "LATENT", "ACE_TOKEN_BUNDLE", "ACE_ADVANCED_OPTIONS"):
                        continue
                    if len(cfg) > 1 and isinstance(cfg[1], dict) and cfg[1].get("forceInput"):
                        continue
                    n += 1
                    if len(cfg) > 1 and isinstance(cfg[1], dict) and cfg[1].get("control_after_generate"):
                        n += 1
            return n

        wf_dir = Path(__file__).resolve().parents[1] / "workflows"

        def validate_node_widgets(node: dict, wf_name: str) -> None:
            ntype = node["type"]
            if ntype not in pkg.NODE_CLASS_MAPPINGS:
                return
            spec = pkg.NODE_CLASS_MAPPINGS[ntype].INPUT_TYPES()
            vals = node["widgets_values"]
            self.assertEqual(len(vals), count_widgets(ntype), f"Widget count mismatch for {ntype} in {wf_name}")
            idx = 0
            for section in ("required", "optional"):
                for name, cfg in spec.get(section, {}).items():
                    if cfg[0] in ("MODEL", "CLIP", "AUDIO", "LATENT", "ACE_TOKEN_BUNDLE", "ACE_ADVANCED_OPTIONS"):
                        continue
                    if len(cfg) > 1 and isinstance(cfg[1], dict) and cfg[1].get("forceInput"):
                        continue
                    if isinstance(cfg[0], list) and name != "token_file":
                        self.assertIn(
                            vals[idx],
                            cfg[0],
                            f"Invalid combo value {vals[idx]!r} for {ntype}.{name} in {wf_name}",
                        )
                    idx += 1
                    if len(cfg) > 1 and isinstance(cfg[1], dict) and cfg[1].get("control_after_generate"):
                        idx += 1

        for wf_name in (
            "1 - Music Generator.json",
            "2 - Audio to ABC.json",
            "3 - Token Remix.json",
            "4 - Extend & Repaint.json",
        ):
            wf = json.loads((wf_dir / wf_name).read_text(encoding="utf-8"))
            for node in wf["nodes"]:
                validate_node_widgets(node, wf_name)

        # Also validate all local A/B test workflows in ../ab_tests/ if present.
        ab_dir = wf_dir.parents[1] / "ab_tests"
        if ab_dir.is_dir():
            for p in sorted(ab_dir.glob("*.json")):
                wf = json.loads(p.read_text(encoding="utf-8"))
                node_map = {n["id"]: n for n in wf["nodes"]}
                for link in wf["links"]:
                    link_id, src_id, src_slot, dst_id, dst_slot, link_type = link
                    self.assertIn(src_id, node_map, f"Broken src link {link_id} in {p.name}")
                    self.assertIn(dst_id, node_map, f"Broken dst link {link_id} in {p.name}")
                    self.assertLess(src_slot, len(node_map[src_id].get("outputs", [])), f"Bad src_slot in {p.name}")
                    self.assertLess(dst_slot, len(node_map[dst_id].get("inputs", [])), f"Bad dst_slot in {p.name}")
                    self.assertEqual(
                        node_map[dst_id]["inputs"][dst_slot]["type"],
                        link_type,
                        f"Link type mismatch on link {link_id} in {p.name}",
                    )
                for node in wf["nodes"]:
                    validate_node_widgets(node, p.name)

    def test_resolve_plan_and_score_auto_duration_and_metadata_overrides(self):
        class _FakeTE:
            def __init__(self):
                self.abc_called_with_plan = None

            def _plan(self, tokens):
                plan = (
                    '<think>\nbpm: 100\ncaption: "Test"\nduration: 30\n'
                    'keyscale: "C major"\nlanguage: "en"\ntimesignature: 4\n</think>'
                )
                return plan, {
                    "bpm": 100,
                    "caption": "Test",
                    "duration": 30.0,
                    "keyscale": "C major",
                    "language": "en",
                    "timesignature": 4,
                }

            def _abc(self, tokens, plan_block, limit):
                self.abc_called_with_plan = plan_block
                return "X:1\nM:3/4\nL:1/16\nQ:1/4=96\nK:Dm\nV: Vocal\nZ|\nV: Ins\nZ|\n"

        class _FakeClip:
            def __init__(self):
                self.cond_stage_model = _FakeTE()

            def tokenize(self, caption, **kwargs):
                return {"caption": caption, **kwargs}

        # 8 bars of 3/4 at 80 BPM = 18.0 s -> auto duration = 18.0 + 2.0 = 20.0 s!
        abc_18s = (
            "X:1\nT:\nM:3/4\nL:1/16\nQ:1/4=80\n"
            'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
            'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
            "K:Dm\n"
            'V: Vocal\n"Dm"z12|"Am"z12|"Bb"z12|"A7"z12|"Dm"z12|"Am"z12|"Bb"z12|"A7"z12|\n'
            "V: Ins\nZ8|\n"
        )
        clip = _FakeClip()

        # 1. Uploaded ABC + duration=0 -> transfers full duration (20.0s), 80 BPM, D minor, 3/4!
        plan_b, meta, score, use_abc, eff_dur = resolve_plan_and_score(
            clip,
            caption="Acoustic test",
            lyrics="[Instrumental]",
            duration=0.0,
            seed=1,
            plan="",
            use_abc=True,
            abc=abc_18s,
            loop_depth=2,
        )
        self.assertTrue(use_abc)
        self.assertAlmostEqual(eff_dur, 20.0, places=2)
        self.assertEqual(meta["bpm"], 80)
        self.assertEqual(meta["keyscale"], "D minor")
        self.assertEqual(meta["timesignature"], 3)
        self.assertEqual(meta["language"], "zxx")
        self.assertIn("duration: 20", plan_b)

        # 2. Uploaded ABC + duration=0 + manual BPM override (160 BPM = 2x faster -> 9.0s + 2.0s = 11.0s)!
        plan_fast, meta_fast, _, _, eff_dur_fast = resolve_plan_and_score(
            clip,
            caption="Fast cover",
            lyrics="Hello world",
            duration=0.0,
            seed=1,
            plan="",
            use_abc=True,
            abc=abc_18s,
            loop_depth=2,
            bpm_override=160,
            key_override="E minor",
            language_override="es",
        )
        self.assertAlmostEqual(eff_dur_fast, 11.0, places=2)
        self.assertEqual(meta_fast["bpm"], 160)
        self.assertEqual(meta_fast["keyscale"], "E minor")
        self.assertEqual(meta_fast["language"], "es")
        self.assertIn("bpm: 160", plan_fast)

        # 3. No ABC + duration=0 + explicit BPM/key/meter/language -> falls back to 30s and patches plan BEFORE te._abc!
        plan_no_abc, meta_no_abc, _, _, eff_dur_no_abc = resolve_plan_and_score(
            clip,
            caption="Waltz",
            lyrics="Hola",
            duration=0.0,
            seed=1,
            plan="",
            use_abc=True,
            abc="",
            loop_depth=2,
            bpm_override=96,
            key_override="D minor",
            time_signature_override="3/4",
            language_override="es",
        )
        self.assertAlmostEqual(eff_dur_no_abc, 30.0, places=2)
        self.assertEqual(meta_no_abc["bpm"], 96)
        self.assertEqual(meta_no_abc["keyscale"], "D minor")
        self.assertEqual(meta_no_abc["timesignature"], 3)
        self.assertEqual(meta_no_abc["language"], "es")
        self.assertIn("bpm: 96", clip.cond_stage_model.abc_called_with_plan)
        self.assertIn('keyscale: "D minor"', clip.cond_stage_model.abc_called_with_plan)

    def test_hissyfilter_node_bypass_and_active_pass(self):
        import ACEFlashTokenLab as pkg

        hf = pkg.NODE_CLASS_MAPPINGS["ACEFlashHissyfilter"]()
        audio = {"waveform": torch.randn(1, 2, 48000), "sample_rate": 48000}
        # strength=0.0 bypasses immediately without touching waveform.
        bypassed = hf.filter_audio(audio, strength=0.0, chunk_seconds=10.0)[0]
        self.assertIs(bypassed, audio)
        # strength=1.0 runs cleanly (either applying local weights or gracefully passing through).
        out = hf.filter_audio(audio, strength=1.0, chunk_seconds=10.0)[0]
        self.assertEqual(tuple(out["waveform"].shape), (1, 2, 48000))
        self.assertEqual(out["sample_rate"], 48000)

    def test_load_token_bundle_dropdown_newest_first(self):
        import os
        import tempfile
        import types
        import ACEFlashTokenLab as pkg
        from ACEFlashTokenLab.token_bundle import make_token_bundle, save_bundle_json

        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "input"
            out_dir = Path(tmp) / "output"
            in_dir.mkdir()
            out_dir.mkdir()

            def _fake_save_image_path(prefix, output_dir, *_args, **_kwargs):
                p = Path(prefix)
                sub = p.parent.as_posix() if str(p.parent) != "." else ""
                folder = Path(output_dir) / sub if sub else Path(output_dir)
                return str(folder), p.name, 1, sub, prefix

            fake_fp = types.SimpleNamespace(
                get_output_directory=lambda: str(out_dir),
                get_input_directory=lambda: str(in_dir),
                get_save_image_path=_fake_save_image_path,
            )
            old_fp = sys.modules.get("folder_paths")
            sys.modules["folder_paths"] = fake_fp
            try:
                tok_dir = out_dir / "ace_tokens"
                b1 = make_token_bundle(
                    codes=[10, 20, 30], lm_caption="a", dit_caption="a", lyrics="", plan="", meta={},
                    abc="", use_abc=False, requested_duration=1.0, seed=1, loop_depth=2,
                    kv_cache_mode="auto", sampler_config={}, telemetry_summary={},
                )
                p1 = save_bundle_json(b1, tok_dir / "take_00001.acetok.json")
                p2 = save_bundle_json(b1, tok_dir / "take_00002.acetok.json")
                os.utime(p1, (1000, 1000))
                os.utime(p2, (2000, 2000))

                cls = pkg.NODE_CLASS_MAPPINGS["ACEFlashLoadTokenBundle"]
                choices = cls.INPUT_TYPES()["required"]["token_file"][0]
                self.assertEqual(choices[0], "ace_tokens/take_00002.acetok.json")
                self.assertEqual(choices[1], "ace_tokens/take_00001.acetok.json")
                self.assertTrue(cls.VALIDATE_INPUTS("ace_tokens/take_00002.acetok.json"))

                loaded, secs, _, _, lat = cls().load("ace_tokens/take_00002.acetok.json")
                self.assertEqual(loaded["audio_codes"], [10, 20, 30])
                self.assertAlmostEqual(secs, 3 / 25.0, places=4)
                self.assertIsNone(lat)

                # Save a self-contained FLAC via ACEFlashSaveSong and verify exact reload via Load Song / Take!
                save_song_cls = pkg.NODE_CLASS_MAPPINGS["ACEFlashSaveSong"]
                src_lat = torch.randn(1, 128, 3, dtype=torch.float32)
                fake_audio = {"waveform": torch.zeros(1, 2, 4800, dtype=torch.float32), "sample_rate": 48000}
                song_res = save_song_cls().save_song(
                    fake_audio, b1, "audio/test_song", latent={"samples": src_lat}, prompt={"1": {}}
                )
                saved_flac_rel = song_res["result"][1]
                self.assertTrue(saved_flac_rel.endswith(".flac"))
                self.assertEqual(song_res["ui"]["audio"][0]["type"], "output")

                choices2 = cls.INPUT_TYPES()["required"]["token_file"][0]
                self.assertEqual(choices2[0], saved_flac_rel)
                loaded_f, secs_f, _, _, lat_f = cls().load(saved_flac_rel)
                self.assertEqual(loaded_f["audio_codes"], [10, 20, 30])
                self.assertAlmostEqual(secs_f, 3 / 25.0, places=4)
                self.assertIsNotNone(lat_f)
                self.assertTrue(torch.equal(lat_f["samples"], src_lat))

                # Legacy Save Token Bundle with companion latent must also still round-trip cleanly.
                save_cls = pkg.NODE_CLASS_MAPPINGS["ACEFlashSaveTokenBundle"]
                saved_rel = save_cls().save(b1, "ace_tokens/with_lat", False, latent={"samples": src_lat})["result"][0]
                loaded2, secs2, _, _, lat2 = cls().load(saved_rel)
                self.assertEqual(loaded2["audio_codes"], [10, 20, 30])
                self.assertAlmostEqual(secs2, 3 / 25.0, places=4)
                self.assertIsNotNone(lat2)
                self.assertTrue(torch.equal(lat2["samples"], src_lat))
            finally:
                if old_fp is None:
                    sys.modules.pop("folder_paths", None)
                else:
                    sys.modules["folder_paths"] = old_fp

    def test_score_treatment_and_save_abc_nodes(self):
        import tempfile
        import types
        import ACEFlashTokenLab as pkg

        sample = (
            "X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=120\n"
            'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
            'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
            "K:C\n"
            'V: Vocal\n"C"c4d4e4f4|\n'
            "V: Ins\nZ|\n"
        )
        treat_node = pkg.NODE_CLASS_MAPPINGS["ACEFlashABCTools"]()
        treated, secs, summary = treat_node.process(sample, "Vocal to instrumental", 2, 1.0)
        self.assertAlmostEqual(secs, 2.0, places=2)
        self.assertIn("120 BPM", summary)
        self.assertIn("D major", summary)

        with tempfile.TemporaryDirectory() as tmp:
            fake_fp = types.SimpleNamespace(get_output_directory=lambda: tmp)
            old_fp = sys.modules.get("folder_paths")
            sys.modules["folder_paths"] = fake_fp
            try:
                save_node = pkg.NODE_CLASS_MAPPINGS["ACEFlashSaveABCFile"]()
                res1 = save_node.save(treated, "scores/my_song")
                res2 = save_node.save(treated, "scores/my_song")
                self.assertEqual(res1["result"][0], "scores/my_song_00001.abc")
                self.assertEqual(res2["result"][0], "scores/my_song_00002.abc")
                self.assertTrue((Path(tmp) / "scores" / "my_song_00001.abc").is_file())
                with self.assertRaises(ValueError):
                    save_node.save(treated, "../escape")
                with self.assertRaises(ValueError):
                    save_node.save("not an abc file", "scores/bad")
            finally:
                if old_fp is None:
                    sys.modules.pop("folder_paths", None)
                else:
                    sys.modules["folder_paths"] = old_fp

    def test_cuda_device_execution_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available in test environment")
        device = torch.device("cuda")
        lm_cuda = _MockFlashLM().to(device)
        cfg = MusicalSamplerConfig(
            temperature=0.9,
            adaptive_temp=True,
            min_p=0.05,
            repetition_mode="additive_capped",
            score_guidance_scale=0.6,
            style_guidance_scale=0.5,
        )
        codes, tel = generate_guided_music_codes(
            lm_cuda,
            primary_prefix_ids=[10, 1, 2, 3, 4],
            score_base_prefix_ids=[20, 1, 2],
            style_neg_prefix_ids=[30, 1, 2, 3],
            limit=20,
            seed=1234,
            device=device,
            dtype=torch.bfloat16,
            sampler_cfg=cfg,
            cache_factory=_mock_cache_factory,
            state_cls=_MockState,
            kv_model_cls=_MockKVCacheModel,
            rope_fn=lambda x: x,
            prefetch_mod=_MockPrefetch,
            mm_mod=_MockMM,
            pbar_cls=None,
        )
        self.assertEqual(len(codes), 20)
        self.assertEqual(len(tel.score_pmi), 20)
        self.assertEqual(len(tel.style_pmi), 20)


if __name__ == "__main__":
    unittest.main()
