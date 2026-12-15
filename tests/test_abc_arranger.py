"""Unit tests for abc_arranger.py across real ACE native & SheetSage2 two-voice ABC idioms."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ACEFlashTokenLab.abc_arranger import (
    HARMONY_MODES,
    INS_ARRANGEMENT_MODES,
    MELODY_SKELETON_MODES,
    arrange_abc,
    extract_abc_metadata,
    parse_score,
    render_score,
    strip_melody_keep_chords,
)

# Representative SheetSage2 4/4 L:1/32 score (matching real transcribed pop output).
SAMPLE_SHEETSAGE_ABC = """\
X:1
T:
M:4/4
L:1/32
Q:1/4=118
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:Bbm
% intro
V: Vocal
"Gbmaj7"z32|"Gbmaj7"z32|"F"z32|"F"z32|
V: Ins
Z|z4f4f4f4f4f4f4f4|f4f4f4f4f4f4f4f4|=a4a4a4a4a4a4a4a4|
% verse
V: Vocal
"Gb"f2f4f2f2B2B4z8f2f2f4|"Gb"B4f4B4B4e8z8|"F"e4c4c4e4c8z4e4|"F"c4c4z4e4c8B4B4|
V: Ins
Z4|
% chorus
V: Vocal
"Gb"f6f2f4z16B4|"Gb"f6f2f4z4a4g4f8|"F"=a4a4a4a4a4a4a4a4|"F"B4c4d4e8d4c4B4|
V: Ins
Z4|
"""

# Representative ACE native 3/4 L:1/16 score with slash chords, low register & inline key change.
SAMPLE_ACE_NATIVE_ABC = """\
X:1
T:
M:3/4
L:1/16
Q:1/4=80
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:Dm
% intro
V: Vocal
"Dm"z12|"Am/C"z12|"Bbmaj7"z12|"Gm6"z6"A7"z6|
V: Ins
D,4A,3B,F,4|E,6F,2G,2A,2|D6C2B,2A,2|G,3A,B,4E,4|
% bridge
V: Vocal
[K:D]"D"z12|"A"z12|"Bm"z12|"G"z12|
V: Ins
d4a3=b^f4|e8^c4|d6^c2=B2A2|=B4G2A2B2d2|
"""


class TestABCArranger(unittest.TestCase):
    def test_round_trip_both_dialects(self):
        for abc in (SAMPLE_SHEETSAGE_ABC, SAMPLE_ACE_NATIVE_ABC):
            parsed = parse_score(abc)
            rendered = render_score(parsed, verify=True)
            reparsed = parse_score(rendered)
            self.assertEqual(len(parsed.blocks), len(reparsed.blocks))
            for b1, b2 in zip(parsed.blocks, reparsed.blocks):
                self.assertEqual(len(b1.vocal_bars), len(b2.vocal_bars))
                for bar1, bar2 in zip(b1.vocal_bars, b2.vocal_bars):
                    self.assertEqual([n.midi for n in bar1.notes], [n.midi for n in bar2.notes])
                    self.assertEqual(bar1.chords, bar2.chords)

    def test_all_harmony_modes_verify_cleanly(self):
        for abc in (SAMPLE_SHEETSAGE_ABC, SAMPLE_ACE_NATIVE_ABC):
            for mode in HARMONY_MODES:
                out, report = arrange_abc(abc, harmony_mode=mode)
                self.assertIn("round-trip verified", report)
                parse_score(out)

    def test_all_skeleton_modes_preserve_chords_and_reduce_notes(self):
        orig = parse_score(SAMPLE_SHEETSAGE_ABC)
        orig_notes = sum(len(bar.notes) for b in orig.blocks for bar in b.vocal_bars)
        orig_chords = [bar.chords for b in orig.blocks for bar in b.vocal_bars]

        counts = {}
        for mode in MELODY_SKELETON_MODES:
            out, _ = arrange_abc(SAMPLE_SHEETSAGE_ABC, melody_skeleton=mode)
            parsed = parse_score(out)
            counts[mode] = sum(len(bar.notes) for b in parsed.blocks for bar in b.vocal_bars)
            new_chords = [bar.chords for b in parsed.blocks for bar in b.vocal_bars]
            self.assertEqual(new_chords, orig_chords)

        self.assertEqual(counts["full"], orig_notes)
        self.assertLess(counts["phrase_anchors"], counts["full"])
        self.assertLess(counts["downbeat_guide"], counts["phrase_anchors"])
        self.assertEqual(counts["chords_only"], 0)

    def test_strip_melody_keep_chords(self):
        chords_only = strip_melody_keep_chords(SAMPLE_SHEETSAGE_ABC, clear_ins=True)
        parsed = parse_score(chords_only)
        total_notes = sum(len(bar.notes) for b in parsed.blocks for bar in b.vocal_bars + b.ins_bars)
        total_chords = sum(len(bar.chords) for b in parsed.blocks for bar in b.vocal_bars)
        self.assertEqual(total_notes, 0)
        self.assertGreater(total_chords, 8)

    def test_all_ins_arrangement_modes(self):
        for mode in INS_ARRANGEMENT_MODES:
            out, report = arrange_abc(SAMPLE_SHEETSAGE_ABC, ins_arrangement=mode)
            parsed = parse_score(out)
            ins_notes = sum(len(bar.notes) for b in parsed.blocks for bar in b.ins_bars)
            if mode == "clear_ins":
                self.assertEqual(ins_notes, 0)
            elif mode in ("guide_tone_countermelody", "arpeggiated_ostinato", "vocal_to_ins"):
                self.assertGreater(ins_notes, 0)
            self.assertIn("round-trip verified", report)

    def test_transpose_round_trip_preserves_exact_midi_and_chord_roots(self):
        up, _ = arrange_abc(SAMPLE_SHEETSAGE_ABC, transpose_semitones=5)
        back, _ = arrange_abc(up, transpose_semitones=-5)

        p_orig = parse_score(SAMPLE_SHEETSAGE_ABC)
        p_up = parse_score(up)
        p_back = parse_score(back)

        self.assertNotEqual(p_orig.key, p_up.key)
        self.assertEqual(p_orig.key, p_back.key)

        for b1, b_up, b2 in zip(p_orig.blocks, p_up.blocks, p_back.blocks):
            for v1, vu, v2 in zip(b1.vocal_bars, b_up.vocal_bars, b2.vocal_bars):
                self.assertEqual([n.midi + 5 for n in v1.notes], [n.midi for n in vu.notes])
                self.assertEqual([n.midi for n in v1.notes], [n.midi for n in v2.notes])

    def test_tempo_scaling(self):
        out, report = arrange_abc(SAMPLE_SHEETSAGE_ABC, tempo_scale=0.75)
        self.assertIn("Q:1/4=88", out)
        self.assertIn("bpm=88", report)

    def test_fails_closed_on_bad_bar_duration(self):
        bad = SAMPLE_SHEETSAGE_ABC.replace('"Gbmaj7"z32|', '"Gbmaj7"z30|', 1)
        with self.assertRaises(ValueError):
            arrange_abc(bad, harmony_mode="jazz_extensions")

    def test_extract_abc_metadata_bpm_key_meter_and_duration(self):
        # SAMPLE_ACE_NATIVE_ABC: 8 bars of 3/4 at 80 BPM -> 24 quarter notes -> 18.0 seconds!
        m = extract_abc_metadata(SAMPLE_ACE_NATIVE_ABC)
        self.assertEqual(m["bpm"], 80)
        self.assertEqual(m["keyscale"], "D minor")
        self.assertEqual(m["meter"], "3/4")
        self.assertEqual(m["timesignature"], 3)
        self.assertEqual(m["bars"], 8)
        self.assertAlmostEqual(m["duration_seconds"], 18.0, places=2)

        # SAMPLE_SHEETSAGE_ABC: 12 bars of 4/4 at 118 BPM -> 48 quarter notes -> 24.41 seconds!
        m2 = extract_abc_metadata(SAMPLE_SHEETSAGE_ABC)
        self.assertEqual(m2["bpm"], 118)
        self.assertEqual(m2["keyscale"], "Bb minor")
        self.assertEqual(m2["timesignature"], 4)
        self.assertEqual(m2["bars"], 12)
        self.assertAlmostEqual(m2["duration_seconds"], 48.0 * 60.0 / 118.0, places=2)


if __name__ == "__main__":
    unittest.main()
