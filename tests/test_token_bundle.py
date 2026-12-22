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
    companion_latent_path,
    embed_take_in_flac_bytes,
    extract_generation_settings,
    extract_take_from_flac,
    extract_take_from_flac_bytes,
    flac_has_embedded_take,
    format_diagnostics,
    load_any_take,
    load_bundle_json,
    load_companion_latent,
    make_token_bundle,
    save_bundle_json,
    save_companion_latent,
    slice_prefix_codes,
    summarize_bundle_info,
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

    def test_companion_latent_roundtrip_and_summary(self):
        bundle = self._sample_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "take_00001.acetok.json"
            save_bundle_json(bundle, p)
            self.assertEqual(companion_latent_path(p).name, "take_00001.acelat.safetensors")
            self.assertIsNone(load_companion_latent(p))

            info_no_lat = summarize_bundle_info(p)
            self.assertFalse(info_no_lat["has_latent"])
            self.assertIn("tokens only", info_no_lat["badge"])
            self.assertEqual(info_no_lat["lyrics"], "[Instrumental]")

            lat = torch.randn(1, 128, 250, dtype=torch.float32)
            lat_path = save_companion_latent(lat, p)
            self.assertTrue(lat_path.is_file())
            loaded_lat = load_companion_latent(p)
            self.assertIsNotNone(loaded_lat)
            self.assertTrue(torch.equal(loaded_lat, lat))

            info_with_lat = summarize_bundle_info(p)
            self.assertTrue(info_with_lat["has_latent"])
            self.assertIn("repaint-ready", info_with_lat["badge"])
            self.assertIn("90 BPM", info_with_lat["badge"])
            self.assertIn("D minor", info_with_lat["badge"])

            with self.assertRaises(ValueError):
                save_companion_latent(torch.randn(1, 64, 100), p)

    def test_flac_embed_extract_and_pyav_playback_parity(self):
        import io
        import av
        import numpy as np

        bundle = self._sample_bundle()
        bundle["extra"] = {
            "generation_settings": {
                "caption": "Acoustic folk",
                "negative_caption": "soft voice",
                "lyrics": "[Verse]\nHello world",
                "duration": 15.0,
                "bpm": 116,
                "key": "G major",
                "time_signature": "4/4",
                "language": "en",
                "seed": 777,
                "style_strength": 1.3,
                "score_adherence": 1.4,
                "score_adherence_mode": "Full score",
            }
        }
        lat = torch.randn(1, 128, 250, dtype=torch.float32)

        # Build a real 0.25s stereo 48 kHz FLAC with standard ComfyUI workflow metadata.
        sr = 48000
        t = np.linspace(0.0, 0.25, sr // 4, endpoint=False, dtype=np.float32)
        stereo = np.stack([0.25 * np.sin(2 * np.pi * 440.0 * t), 0.25 * np.sin(2 * np.pi * 660.0 * t)], axis=0)
        buf = io.BytesIO()
        c = av.open(buf, mode="w", format="flac")
        c.metadata["prompt"] = '{"1": {"class_type": "Test"}}'
        c.metadata["workflow"] = '{"nodes": []}'
        s = c.add_stream("flac", rate=sr, layout="stereo")
        fr = av.AudioFrame.from_ndarray(stereo.T.reshape(1, -1).copy(), format="flt", layout="stereo")
        fr.sample_rate = sr
        fr.pts = 0
        for pkt in s.encode(fr):
            c.mux(pkt)
        for pkt in s.encode(None):
            c.mux(pkt)
        c.close()
        raw_flac = buf.getvalue()

        # Plain FLAC must report no embedded take and raise a clear ValueError.
        with self.assertRaisesRegex(ValueError, "Save Song"):
            extract_take_from_flac_bytes(raw_flac)

        embedded = embed_take_in_flac_bytes(raw_flac, bundle, lat)

        # Re-embedding must replace (not duplicate) the ACET block cleanly.
        embedded2 = embed_take_in_flac_bytes(embedded, bundle, lat)
        self.assertEqual(len(embedded2), len(embedded))

        # Fast metadata-only extraction (load_latent=False) & full extraction (load_latent=True).
        b_meta, has_lat = extract_take_from_flac_bytes(embedded, load_latent=False)
        self.assertTrue(has_lat)
        self.assertEqual(b_meta["codes_sha256"], bundle["codes_sha256"])
        gs = extract_generation_settings(b_meta)
        self.assertEqual(gs["negative_caption"], "soft voice")
        self.assertEqual(gs["seed"], 777)
        self.assertEqual(gs["style_strength"], 1.3)
        self.assertEqual(gs["score_adherence"], 1.4)

        b_full, lat_out = extract_take_from_flac_bytes(embedded, load_latent=True)
        self.assertEqual(b_full["audio_codes"], bundle["audio_codes"])
        self.assertTrue(torch.equal(lat_out, lat))

        # Audio decoded by PyAV must be bit-for-bit identical AND keep ComfyUI prompt/workflow tags!
        def decode_pcm(data: bytes):
            cont = av.open(io.BytesIO(data), mode="r")
            meta = dict(cont.metadata)
            chunks = [f.to_ndarray() for f in cont.decode(audio=0)]
            cont.close()
            return np.concatenate(chunks, axis=-1), meta

        pcm_orig, meta_orig = decode_pcm(raw_flac)
        pcm_emb, meta_emb = decode_pcm(embedded)
        self.assertTrue(np.array_equal(pcm_orig, pcm_emb))
        self.assertEqual(meta_emb.get("prompt"), meta_orig.get("prompt"))
        self.assertEqual(meta_emb.get("workflow"), meta_orig.get("workflow"))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "my_favorite_song.flac"
            p.write_bytes(embedded)
            self.assertTrue(flac_has_embedded_take(p))
            info = summarize_bundle_info(p)
            self.assertTrue(info["has_latent"])
            self.assertIn("repaint-ready", info["badge"])
            self.assertEqual(info["generation_settings"]["negative_caption"], "soft voice")

            b_disk, lat_disk = load_any_take(p)
            self.assertEqual(b_disk["codes_sha256"], bundle["codes_sha256"])
            self.assertTrue(torch.equal(lat_disk, lat))
            b_fast, _ = extract_take_from_flac(p, load_latent=False)
            self.assertEqual(b_fast["codes_sha256"], bundle["codes_sha256"])


if __name__ == "__main__":
    unittest.main()
