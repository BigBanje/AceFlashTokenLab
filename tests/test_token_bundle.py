"""Unit tests for token_bundle.py: serialization, SHA-256 verification, prefix slicing, diagnostics."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ACEFlashTokenLab.token_bundle import (
    codes_sha256,
    format_diagnostics,
    load_bundle_json,
    make_token_bundle,
    save_bundle_json,
    slice_prefix_codes,
    validate_token_bundle,
)


class TestTokenBundle(unittest.TestCase):
    def _sample_bundle(self):
        codes = [100 + i for i in range(250)]  # 10.0 seconds @ 25 Hz
        return make_token_bundle(
            codes=codes,
            lm_caption="Smoky jazz-noir",
            dit_caption="Warm ribbon mic studio",
            lyrics="[Instrumental]",
            plan="<think>\nbpm: 90\n</think>",
            meta={"bpm": 90, "keyscale": "D minor", "timesignature": 4, "language": "zxx"},
            abc="X:1\nM:4/4\nL:1/16\nK:Dm\n",
            use_abc=True,
            requested_duration=10.0,
            seed=42,
            loop_depth=2,
            kv_cache_mode="bf16_exact",
            sampler_config={"score_guidance_scale": 0.6, "style_guidance_scale": 0.5, "repetition_mode": "additive_capped"},
            telemetry_summary={"frames": 250, "mean_entropy": 2.1, "mean_nll": 1.8, "mean_score_pmi": 0.42},
            telemetry_series={"raw_entropy": [2.1] * 250},
            runtime_seconds=4.5,
            peak_vram_mb=5120.0,
        )

    def test_codes_sha256_matches_sampler_lab_convention(self):
        codes = [1, 42, 32767, 0]
        t = torch.tensor([codes], dtype=torch.long)
        expected = hashlib.sha256(t.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
        self.assertEqual(codes_sha256(codes), expected)
        self.assertEqual(codes_sha256(t), expected)

    def test_save_load_roundtrip_and_tamper_detection(self):
        bundle = self._sample_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.acetok.json"
            save_bundle_json(bundle, p)
            loaded = load_bundle_json(p)
            self.assertEqual(loaded["audio_codes"], bundle["audio_codes"])
            self.assertEqual(loaded["codes_sha256"], bundle["codes_sha256"])

            # Tamper with one token -> SHA-256 mismatch must raise ValueError!
            tampered = json.loads(p.read_text(encoding="utf-8"))
            tampered["audio_codes"][10] ^= 1
            p.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bundle_json(p)

    def test_prefix_slicing_and_diagnostics(self):
        bundle = self._sample_bundle()
        prefix, count = slice_prefix_codes(bundle, 3.2)
        self.assertEqual(count, 80)  # 3.2 * 25 = 80
        self.assertEqual(prefix, bundle["audio_codes"][:80])

        diag = format_diagnostics(bundle)
        self.assertIn("250 frames (10.00 s @ 25 Hz)", diag)
        self.assertIn("bf16_exact", diag)
        self.assertIn("score_PMI=+0.420", diag)


if __name__ == "__main__":
    unittest.main()
