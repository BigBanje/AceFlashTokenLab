"""Unit tests for ACE Flash Section Repaint & Song Extension (Clean-Context wrapper + pipeline)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ACEFlashTokenLab import flash_engine
from ACEFlashTokenLab.flash_engine import (
    make_clean_context_wrapper,
    pad_or_crop_audio_latent,
    run_section_repaint_pipeline,
)
from ACEFlashTokenLab.sampler_core import MusicalSamplerConfig
from ACEFlashTokenLab.token_bundle import make_token_bundle


class _FakeMaskEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.stack([torch.zeros(2048), torch.ones(2048)], dim=0))

    def forward(self, ids: torch.Tensor, out_dtype=None) -> torch.Tensor:
        out = self.table[ids]
        return out.to(out_dtype) if out_dtype is not None else out


class _FakeDiT:
    def __init__(self):
        self.embeddings = type("Emb", (), {"mask_embed": _FakeMaskEmbed()})()


class _FakeModelPatcher:
    def __init__(self):
        self.model = type("Base", (), {"diffusion_model": _FakeDiT()})()
        self.wrapper = None

    def clone(self):
        cloned = _FakeModelPatcher()
        cloned.model = self.model
        return cloned

    def set_model_unet_function_wrapper(self, fn):
        self.wrapper = fn


class TestSectionRepaint(unittest.TestCase):
    def _make_parent_bundle(self, frames: int = 250):
        codes = [100 + (i % 50) for i in range(frames)]
        return make_token_bundle(
            codes=codes,
            lm_caption="Warm acoustic folk, bright female vocal",
            dit_caption="Warm acoustic folk, bright female vocal",
            lyrics="[Verse]\nLine one\nLine two",
            plan='<think>\nbpm: 116\ncaption: "Warm acoustic folk, bright female vocal"\nduration: 10\nkeyscale: "G major"\nlanguage: "en"\ntimesignature: 4\n</think>',
            meta={"bpm": 116, "keyscale": "G major", "timesignature": 4, "language": "en"},
            abc="",
            use_abc=False,
            requested_duration=frames / 25.0,
            seed=42,
            loop_depth=2,
            kv_cache_mode="auto",
            sampler_config={},
            telemetry_summary={},
        )

    def test_clean_context_wrapper_odd_length_and_cfg_batch(self):
        # Odd frame count (21 frames -> t_pad=22) AND batch=2 (simulating cfg > 1.0).
        src = torch.arange(128 * 21, dtype=torch.float32).view(1, 128, 21)
        keep = torch.zeros(21, dtype=torch.bool)
        keep[:7] = True
        keep[15:] = True

        dit = _FakeDiT()
        wrapper = make_clean_context_wrapper(src, keep, dit_module=dit)

        captured = {}

        def fake_apply_model(x_in, timestep, **c):
            captured["x"] = x_in
            captured["fixed"] = c["fixed"]
            return x_in

        noisy_x = torch.full((2, 128, 21), -99.0)
        fixed = torch.cat(
            (torch.full((2, 22, 2048), 2.0), torch.full((2, 22, 2048), 9.0), torch.full((2, 22, 2048), 3.0)),
            dim=-1,
        )
        out = wrapper(fake_apply_model, {"input": noisy_x, "timestep": torch.tensor([0.5, 0.5]), "c": {"fixed": fixed}})

        # Original noisy_x must not be mutated in place.
        self.assertTrue(torch.all(noisy_x == -99.0))
        # Kept frames (0..6 and 15..20) must equal exact clean src across BOTH batch items.
        self.assertTrue(torch.equal(out[0, :, :7], src[0, :, :7]))
        self.assertTrue(torch.equal(out[1, :, 15:], src[0, :, 15:]))
        # Repainted frames (7..14) must remain untouched noisy_x (-99).
        self.assertTrue(torch.all(out[:, :, 7:15] == -99.0))

        # Check mask_embed slice in c["fixed"]: 0 on kept + trailing pad (idx 21), 1 on repainted (7..14).
        mask_slice = captured["fixed"][:, :, 2048:4096]
        self.assertTrue(torch.all(mask_slice[:, :7, :] == 0.0))
        self.assertTrue(torch.all(mask_slice[:, 7:15, :] == 1.0))
        self.assertTrue(torch.all(mask_slice[:, 15:21, :] == 0.0))
        self.assertTrue(torch.all(mask_slice[:, 21, :] == 0.0))  # odd-frame pad == 0!
        # src_proj & time_embed slices must stay untouched.
        self.assertTrue(torch.all(captured["fixed"][:, :, :2048] == 2.0))
        self.assertTrue(torch.all(captured["fixed"][:, :, 4096:] == 3.0))

    def test_clean_context_wrapper_rejects_non_ace_model(self):
        wrapper = make_clean_context_wrapper(torch.zeros(1, 128, 10), torch.ones(10, dtype=torch.bool), dit_module=object())
        with self.assertRaises(ValueError):
            wrapper(lambda x, t, **c: x, {"input": torch.zeros(1, 128, 10), "timestep": torch.tensor([0.5]), "c": {"fixed": torch.zeros(1, 10, 6144)}})

    def test_extend_song_pipeline_locks_prefix_and_updates_plan(self):
        parent = self._make_parent_bundle(250)  # 10.0s
        src_lat = torch.randn(1, 128, 250)
        model = _FakeModelPatcher()
        seen_calls = {}

        def fake_gen(clip, **kwargs):
            seen_calls["gen"] = kwargs
            prefix = list(kwargs["prefix_codes"])
            total = int(kwargs["lm_stop_frames"])
            full = prefix + [777] * (total - len(prefix))
            b = make_token_bundle(
                codes=full,
                lm_caption=kwargs["caption"],
                dit_caption=kwargs["dit_caption_override"] or kwargs["caption"],
                lyrics=kwargs["lyrics"],
                plan=kwargs["plan"],
                meta={"bpm": 116, "keyscale": "G major", "timesignature": 4, "language": "en"},
                abc="",
                use_abc=False,
                requested_duration=kwargs["duration"],
                seed=kwargs["seed"],
                loop_depth=kwargs["loop_depth"],
                kv_cache_mode=kwargs["kv_cache_mode"],
                sampler_config={},
                telemetry_summary={},
                parent_bundle_sha256=kwargs["parent_bundle_sha256"],
                prefix_frames_kept=len(prefix),
            )
            return [["pos"]], [["neg"]], len(full) / 25.0, b

        def fake_enc(clip, **kwargs):
            seen_calls.setdefault("enc", []).append(kwargs)
            return [[kwargs["codes"]]]

        with patch.object(flash_engine, "run_guided_generation_pipeline", side_effect=fake_gen), patch.object(
            flash_engine, "encode_dit_conditioning", side_effect=fake_enc
        ):
            patched_m, pos, neg, lat_out, new_bundle, diag = run_section_repaint_pipeline(
                model,
                clip=object(),
                token_bundle=parent,
                source_latent={"samples": src_lat},
                mode="Extend song",
                start_seconds=8.0,
                end_seconds=16.0,
                lyrics="[Verse]\nLine one\nLine two\n[Outro]\nNew ending",
                caption="",
                negative_caption="",
                seed=123,
                sampler_cfg=MusicalSamplerConfig(),
            )

        self.assertIsNot(patched_m, model)
        self.assertIsNotNone(patched_m.wrapper)
        self.assertIn("duration: 16", seen_calls["gen"]["plan"])
        self.assertEqual(len(seen_calls["gen"]["prefix_codes"]), 200)  # 8.0s * 25
        self.assertEqual(len(new_bundle["audio_codes"]), 400)  # 16.0s * 25
        self.assertEqual(new_bundle["audio_codes"][:200], parent["audio_codes"][:200])
        self.assertEqual(new_bundle["audio_codes"][200:], [777] * 200)
        self.assertEqual(new_bundle["parent_bundle_sha256"], parent["codes_sha256"])

        # Check latent & noise_mask alignment: 0 on 0..200 (keep), 1 on 200..400 (extend).
        self.assertEqual(tuple(lat_out["samples"].shape), (1, 128, 400))
        self.assertTrue(torch.equal(lat_out["samples"][:, :, :200], src_lat[:, :, :200]))
        self.assertTrue(torch.all(lat_out["noise_mask"][:, :, :200] == 0.0))
        self.assertTrue(torch.all(lat_out["noise_mask"][:, :, 200:] == 1.0))
        self.assertIn("0.00s–8.00s locked", diag)
        self.assertIn("8.00s–16.00s generated", diag)

    def test_rewrite_middle_splices_codes_and_preserves_full_plan_duration(self):
        parent = self._make_parent_bundle(250)  # 10.0s
        src_lat = torch.randn(1, 128, 250)
        model = _FakeModelPatcher()
        seen_calls = {}

        def fake_gen(clip, **kwargs):
            seen_calls["gen"] = kwargs
            prefix = list(kwargs["prefix_codes"])
            stop_f = int(kwargs["lm_stop_frames"])
            full = prefix + [999] * (stop_f - len(prefix))
            b = make_token_bundle(
                codes=full,
                lm_caption=kwargs["caption"],
                dit_caption=kwargs["caption"],
                lyrics=kwargs["lyrics"],
                plan=kwargs["plan"],
                meta={"bpm": 116, "keyscale": "G major", "timesignature": 4, "language": "en"},
                abc="",
                use_abc=False,
                requested_duration=kwargs["duration"],
                seed=kwargs["seed"],
                loop_depth=2,
                kv_cache_mode="auto",
                sampler_config={},
                telemetry_summary={},
            )
            return [["pos"]], [["neg"]], len(full) / 25.0, b

        with patch.object(flash_engine, "run_guided_generation_pipeline", side_effect=fake_gen), patch.object(
            flash_engine, "encode_dit_conditioning", side_effect=lambda clip, **kw: [[kw["codes"]]]
        ):
            _, _, _, lat_out, new_bundle, diag = run_section_repaint_pipeline(
                model,
                clip=object(),
                token_bundle=parent,
                source_latent={"samples": src_lat},
                mode="Rewrite middle",
                start_seconds=2.0,
                end_seconds=6.0,
                lyrics="[Verse]\nLine one\nBrand new middle line",
                caption="",
                negative_caption="",
                seed=555,
                sampler_cfg=MusicalSamplerConfig(),
            )

        # LM decoded only up to 6.0s (150 frames), min_frames=150, while plan duration stayed at full 10s!
        self.assertEqual(seen_calls["gen"]["lm_stop_frames"], 150)
        self.assertEqual(seen_calls["gen"]["min_frames"], 150)
        self.assertIn("duration: 10", seen_calls["gen"]["plan"])

        # Spliced codes: [0:50] orig + [50:150] new (999) + [150:250] orig!
        self.assertEqual(len(new_bundle["audio_codes"]), 250)
        self.assertEqual(new_bundle["audio_codes"][:50], parent["audio_codes"][:50])
        self.assertEqual(new_bundle["audio_codes"][50:150], [999] * 100)
        self.assertEqual(new_bundle["audio_codes"][150:], parent["audio_codes"][150:])

        # Mask: 0 on [0:50] and [150:250], 1 on [50:150].
        self.assertTrue(torch.all(lat_out["noise_mask"][:, :, :50] == 0.0))
        self.assertTrue(torch.all(lat_out["noise_mask"][:, :, 50:150] == 1.0))
        self.assertTrue(torch.all(lat_out["noise_mask"][:, :, 150:] == 0.0))
        self.assertIn("2.00s–6.00s rewritten", diag)

    def test_validation_errors_are_clear(self):
        parent = self._make_parent_bundle(250)
        src_lat = {"samples": torch.randn(1, 128, 250)}
        model = _FakeModelPatcher()
        common = dict(
            clip=object(),
            token_bundle=parent,
            lyrics="",
            caption="",
            negative_caption="",
            seed=1,
            sampler_cfg=MusicalSamplerConfig(),
        )
        # Missing source_latent (older take without .acelat.safetensors)
        with self.assertRaisesRegex(ValueError, "acelat.safetensors"):
            run_section_repaint_pipeline(model, source_latent=None, mode="Extend song", start_seconds=5.0, end_seconds=12.0, **common)
        # end_seconds <= start_seconds
        with self.assertRaisesRegex(ValueError, "greater than start_seconds"):
            run_section_repaint_pipeline(model, source_latent=src_lat, mode="Extend song", start_seconds=10.0, end_seconds=8.0, **common)
        # start_seconds == 0 in Extend song
        with self.assertRaisesRegex(ValueError, "must be > 0"):
            run_section_repaint_pipeline(model, source_latent=src_lat, mode="Extend song", start_seconds=0.0, end_seconds=12.0, **common)
        # start_seconds past end in Rewrite middle
        with self.assertRaisesRegex(ValueError, "past the end"):
            run_section_repaint_pipeline(model, source_latent=src_lat, mode="Rewrite middle", start_seconds=15.0, end_seconds=18.0, **common)

        # pad_or_crop sanity check
        t = torch.ones(1, 128, 10)
        self.assertEqual(tuple(pad_or_crop_audio_latent(t, 15).shape), (1, 128, 15))
        self.assertEqual(tuple(pad_or_crop_audio_latent(t, 6).shape), (1, 128, 6))


if __name__ == "__main__":
    unittest.main()
