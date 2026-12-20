"""Unit tests for sampler_core.py: guidance math, APC, Min-P, EDT, repetition modes, schedules, telemetry."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ACEFlashTokenLab.sampler_core import (
    FRAMES_PER_SECOND,
    NUM_STOPS,
    REDUCED_VOCAB_SIZE,
    FrameTelemetry,
    GuidanceScheduleConfig,
    MusicalSamplerConfig,
    RepetitionTracker,
    combine_guided_logits,
    compute_effective_temperature,
    sample_next_music_token,
)


class TestSamplerCore(unittest.TestCase):
    def test_native_exp_matches_comfyui_exact_formula(self):
        vocab = 64
        tracker = RepetitionTracker(vocab_size=vocab, window=10, device="cpu")
        # Token 5 appears 3 times, token 9 appears 1 time.
        for tid in (5, 9, 5, 5):
            tracker.update(tid)

        raw = torch.linspace(-4.0, 4.0, vocab, dtype=torch.float32)
        raw[5] = 3.6
        raw[9] = -2.0
        cfg = MusicalSamplerConfig(repetition_mode="native_exp", repetition_penalty=1.2, penalty_window=10)
        out = tracker.apply(raw, cfg, raw_top1_prob=0.5)

        self.assertAlmostEqual(out[5].item(), 3.6 / (1.2**3), places=5)
        self.assertAlmostEqual(out[9].item(), -2.0 * (1.2**1), places=5)
        self.assertAlmostEqual(out[12].item(), raw[12].item(), places=6)

    def test_additive_capped_is_shift_invariant_and_protects_sustain(self):
        vocab = 64
        tracker = RepetitionTracker(vocab_size=vocab, window=50, device="cpu")
        for _ in range(15):
            tracker.update(10)

        base = torch.zeros(vocab, dtype=torch.float32)
        base[10] = 5.0
        base[11] = 2.0
        shifted = base + 12.5

        cfg = MusicalSamplerConfig(
            repetition_mode="additive_capped",
            presence_penalty=0.25,
            frequency_penalty=0.10,
            max_penalty_count=6,
            sustain_protect_prob=0.70,
            sustain_protect_scale=0.20,
        )
        # Normal entropy regime (raw_top1_prob < 0.70): shift-invariant softmax!
        p1 = F.softmax(tracker.apply(base, cfg, raw_top1_prob=0.40), dim=-1)
        p2 = F.softmax(tracker.apply(shifted, cfg, raw_top1_prob=0.40), dim=-1)
        self.assertTrue(torch.allclose(p1, p2, atol=1e-6))

        # Capped at max_penalty_count=6: penalty = 0.25 + 6 * 0.10 = 0.85 nats.
        out_normal = tracker.apply(base, cfg, raw_top1_prob=0.40)
        self.assertAlmostEqual((base[10] - out_normal[10]).item(), 0.85, places=5)

        # Sustain protection active (raw_top1_prob >= 0.70): attenuated to 20% = 0.17 nats.
        out_sustain = tracker.apply(base, cfg, raw_top1_prob=0.85)
        self.assertAlmostEqual((base[10] - out_sustain[10]).item(), 0.85 * 0.20, places=5)
        # STOP tokens are never penalized.
        self.assertEqual(out_normal[0].item(), base[0].item())
        self.assertEqual(out_normal[1].item(), base[1].item())

    def test_motif_safe_antistall_spares_distant_motifs_and_penalizes_stalls(self):
        vocab = 64
        tracker = RepetitionTracker(vocab_size=vocab, window=50, device="cpu")
        # Emit motif token 20, then 10 distinct tokens -> NOT a stall.
        tracker.update(20)
        for t in range(30, 40):
            tracker.update(t)

        logits = torch.zeros(vocab, dtype=torch.float32)
        cfg = MusicalSamplerConfig(
            repetition_mode="motif_safe_antistall",
            max_consecutive_repeat=4,
            antistall_strength=1.5,
            antistall_max_period=6,
        )
        out_motif = tracker.apply(logits, cfg, raw_top1_prob=0.5)
        self.assertEqual(out_motif[20].item(), 0.0)

        # Now create a 5-token consecutive stall on token 25.
        for _ in range(5):
            tracker.update(25)
        out_run = tracker.apply(logits, cfg, raw_top1_prob=0.5)
        self.assertLess(out_run[25].item(), -2.9)  # excess=2 -> -3.0 nats

        # Now create an exact period-3 cycle [12, 13, 14, 12, 13, 14] -> next in cycle is 12.
        for tid in (12, 13, 14, 12, 13, 14):
            tracker.update(tid)
        out_cycle = tracker.apply(logits, cfg, raw_top1_prob=0.5)
        self.assertLess(out_cycle[12].item(), -2.9)
        self.assertEqual(out_cycle[13].item(), 0.0)

    def test_guided_logits_shift_invariance_interpolation_apc_and_stop_anchoring(self):
        v = 128
        primary = torch.full((v,), -5.0, dtype=torch.float32)
        primary[0] = -10.0  # STOP 0
        primary[1] = -9.0   # STOP 1
        primary[10] = 4.0   # plausible strong token (primary prefers)
        primary[11] = 3.5   # plausible token (neg also likes)
        primary[12] = -8.0  # implausible tail token (garbage/static risk)

        neg = torch.full((v,), -5.0, dtype=torch.float32)
        neg[0] = 2.0        # negative stream strongly wants STOP!
        neg[10] = 0.0       # neg dislikes 10
        neg[11] = 4.0       # neg loves 11 (generic pop token)
        neg[12] = -30.0     # huge delta (primary - neg = +22), MUST be blocked by APC!

        cfg = MusicalSamplerConfig(
            score_guidance_scale=1.0,
            style_guidance_scale=1.0,
            style_apc_beta=0.05,
            anchor_stops_to_primary=True,
        )
        # Test shift invariance: adding +17.0 to neg must produce identical guided distribution.
        g1, _ = combine_guided_logits(primary, style_neg_logits=neg, cfg=cfg, step=0, total_steps=100)
        g2, _ = combine_guided_logits(primary, style_neg_logits=neg + 17.0, cfg=cfg, step=0, total_steps=100)
        self.assertTrue(torch.allclose(g1, g2, atol=1e-5))

        # Token 10 (preferred by target, disliked by generic) beats token 11 (generic pop).
        self.assertGreater(g1[10].item(), g1[11].item())

        # APC prevented implausible garbage token 12 from overtaking plausible token 10!
        self.assertLess(g1[12].item(), g1[10].item() - 5.0)

        # STOP tokens stayed anchored to primary log_softmax!
        primary_logp = F.log_softmax(primary, dim=-1)
        self.assertAlmostEqual(g1[0].item(), primary_logp[0].item(), places=5)
        self.assertAlmostEqual(g1[1].item(), primary_logp[1].item(), places=5)

    def test_score_guidance_continuous_interpolation(self):
        v = 32
        score_logits = torch.zeros(v)
        score_logits[5] = 4.0
        base_logits = torch.zeros(v)
        base_logits[6] = 4.0

        cfg_0 = MusicalSamplerConfig(score_guidance_scale=0.0)
        g0, _ = combine_guided_logits(score_logits, score_base_logits=base_logits, cfg=cfg_0, step=0, total_steps=10)
        self.assertGreater(g0[6].item(), g0[5].item())

        cfg_half = MusicalSamplerConfig(score_guidance_scale=0.5)
        gh, _ = combine_guided_logits(score_logits, score_base_logits=base_logits, cfg=cfg_half, step=0, total_steps=10)
        self.assertAlmostEqual(gh[5].item(), gh[6].item(), places=5)

        cfg_strict = MusicalSamplerConfig(score_guidance_scale=1.5, score_apc_beta=0.01)
        gs, _ = combine_guided_logits(score_logits, score_base_logits=base_logits, cfg=cfg_strict, step=0, total_steps=10)
        self.assertGreater(gs[5].item() - gs[6].item(), score_logits[5].item() - score_logits[6].item())

    def test_min_p_and_adaptive_temperature(self):
        cfg = MusicalSamplerConfig(
            adaptive_temp=True, temp_min=0.75, temp_max=1.25, entropy_low=1.0, entropy_high=4.0, min_p=0.10, top_k=100, top_p=0.99
        )
        self.assertAlmostEqual(compute_effective_temperature(0.5, cfg), 0.75, places=5)
        self.assertAlmostEqual(compute_effective_temperature(2.5, cfg), 1.00, places=5)
        self.assertAlmostEqual(compute_effective_temperature(5.0, cfg), 1.25, places=5)

        # With min_p=0.10, low-prob tail tokens (< 0.1 * p_max) must never be sampled.
        logits = torch.full((100,), -4.0)
        logits[10] = 3.0  # p_max ~ 0.9+
        logits[11] = 2.0  # survives min_p
        tracker = RepetitionTracker(100, window=0)
        gen = torch.Generator().manual_seed(123)
        draws = set()
        for _ in range(80):
            tok, _, _ = sample_next_music_token(logits, cfg, tracker, gen, raw_entropy=1.0, raw_top1_prob=0.7, step=0)
            draws.add(tok)
        self.assertTrue(draws.issubset({10, 11}))

    def test_guidance_schedules_and_early_release(self):
        sched = GuidanceScheduleConfig(mode="front_loaded", onset_seconds=4.0, decay_end_seconds=10.0, floor_ratio=0.0)
        self.assertAlmostEqual(sched.evaluate(0, 750), 1.0, places=6)
        self.assertAlmostEqual(sched.evaluate(100, 750), 1.0, places=6)  # 4.0s
        self.assertAlmostEqual(sched.evaluate(175, 750), 0.5, places=3)  # 7.0s midpoint
        self.assertAlmostEqual(sched.evaluate(250, 750), 0.0, places=6)  # 10.0s
        self.assertFalse(sched.permanently_zero_after(200, 750))
        self.assertTrue(sched.permanently_zero_after(250, 750))

        ramp = GuidanceScheduleConfig(mode="section_ramp", ramp_start_seconds=10.0, ramp_end_seconds=20.0)
        self.assertAlmostEqual(ramp.evaluate(200, 750), 0.0, places=6)
        self.assertAlmostEqual(ramp.evaluate(375, 750), 0.5, places=3)
        self.assertAlmostEqual(ramp.evaluate(500, 750), 1.0, places=6)

    def test_telemetry_summary(self):
        tel = FrameTelemetry()
        v = 32
        p = torch.zeros(v)
        p[5] = 4.0
        b = torch.zeros(v)
        b[6] = 4.0
        n = torch.zeros(v)
        n[7] = 4.0
        codes = []
        for _ in range(30):
            tel.record(
                chosen_reduced_id=5,
                primary_logits=p,
                score_base_logits=b,
                style_neg_logits=n,
                raw_entropy=0.8,
                raw_top1_prob=0.85,
                eff_temp=0.85,
            )
            codes.append(5 - NUM_STOPS)
        summary = tel.summarize(codes)
        self.assertEqual(summary["frames"], 30)
        self.assertEqual(summary["max_consecutive_run"], 30)
        self.assertGreater(summary["mean_score_pmi"], 3.0)
        self.assertGreater(summary["mean_style_pmi"], 3.0)

    def test_native_exp_with_zero_delta_guidance_matches_raw_native_exp(self):
        # Regression: log_softmax shifts all logits <= 0, which previously distorted native_exp
        # whenever style_strength > 0. Restoring native_logit_offset must give identical draws.
        v = 256
        raw = torch.zeros(v, dtype=torch.float32)
        raw[10] = 12.0
        raw[11] = 11.5
        raw[12] = 5.0

        cfg_raw = MusicalSamplerConfig(repetition_mode="native_exp", repetition_penalty=1.2, temperature=0.8)
        cfg_guided = MusicalSamplerConfig(
            repetition_mode="native_exp", repetition_penalty=1.2, temperature=0.8, style_guidance_scale=1.2
        )
        t_raw = RepetitionTracker(v, window=50)
        t_guided = RepetitionTracker(v, window=50)
        for _ in range(5):
            t_raw.update(10)
            t_guided.update(10)

        c_raw, m_raw = combine_guided_logits(raw, cfg=cfg_raw, step=0, total_steps=100)
        c_guided, m_guided = combine_guided_logits(raw, style_neg_logits=raw, cfg=cfg_guided, step=0, total_steps=100)

        # Restored logits for native_exp must match raw logits bit-for-bit (within float32 tolerance).
        restored = c_guided + m_guided["native_logit_offset"]
        self.assertTrue(torch.allclose(restored, c_raw, atol=1e-4))
        p_raw = t_raw.apply(c_raw, cfg_raw, raw_top1_prob=0.6)
        p_guided = t_guided.apply(restored, cfg_guided, raw_top1_prob=0.6)
        self.assertTrue(torch.allclose(p_raw, p_guided, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
