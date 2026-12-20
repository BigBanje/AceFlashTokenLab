"""Unit tests for abc_tools.py across ACE native, SheetSage2, and non-standard ABC scores."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ACEFlashTokenLab.abc_tools import (
    SCORE_TREATMENT_MODES,
    extract_abc_metadata,
    parse_score,
    process_abc_score,
    render_score,
    strip_melody_keep_chords,
)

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


class TestABCTools(unittest.TestCase):
    def test_round_trip_both_dialects(self):
        for abc in (SAMPLE_SHEETSAGE_ABC, SAMPLE_ACE_NATIVE_ABC):
            parsed = parse_score(abc)
            reparsed = parse_score(render_score(parsed, verify=True))
            self.assertEqual(len(parsed.blocks), len(reparsed.blocks))
            for b1, b2 in zip(parsed.blocks, reparsed.blocks, strict=True):
                for bar1, bar2 in zip(b1.vocal_bars, b2.vocal_bars, strict=True):
                    self.assertEqual([n.midi for n in bar1.notes], [n.midi for n in bar2.notes])
                    self.assertEqual(bar1.chords, bar2.chords)

    def test_strip_melody_keep_chords(self):
        chords_only = strip_melody_keep_chords(SAMPLE_SHEETSAGE_ABC, clear_ins=True)
        parsed = parse_score(chords_only)
        total_notes = sum(len(bar.notes) for b in parsed.blocks for bar in b.vocal_bars + b.ins_bars)
        total_chords = sum(len(bar.chords) for b in parsed.blocks for bar in b.vocal_bars)
        self.assertEqual(total_notes, 0)
        self.assertGreater(total_chords, 8)

    def test_transpose_round_trip_and_tempo_scaling(self):
        up, rep_up = process_abc_score(SAMPLE_SHEETSAGE_ABC, transpose_semitones=5)
        back, _ = process_abc_score(up, transpose_semitones=-5)
        self.assertIn("+5 st", rep_up)

        p_orig = parse_score(SAMPLE_SHEETSAGE_ABC)
        p_up = parse_score(up)
        p_back = parse_score(back)
        self.assertNotEqual(p_orig.key, p_up.key)
        self.assertEqual(p_orig.key, p_back.key)
        for b1, bu, b2 in zip(p_orig.blocks, p_up.blocks, p_back.blocks, strict=True):
            for v1, vu, v2 in zip(b1.vocal_bars, bu.vocal_bars, b2.vocal_bars, strict=True):
                self.assertEqual([n.midi + 5 for n in v1.notes], [n.midi for n in vu.notes])
                self.assertEqual([n.midi for n in v1.notes], [n.midi for n in v2.notes])

        slow, rep_slow = process_abc_score(SAMPLE_SHEETSAGE_ABC, tempo_scale=0.75)
        self.assertIn("Q:1/4=88", slow)
        self.assertIn("88 BPM", rep_slow)

    def test_fails_closed_on_bad_bar_duration_when_modifying(self):
        bad = SAMPLE_SHEETSAGE_ABC.replace('"Gbmaj7"z32|', '"Gbmaj7"z30|', 1)
        with self.assertRaises(ValueError):
            process_abc_score(bad, transpose_semitones=2)

    def test_all_four_treatments_and_vocal_priority_overlap(self):
        out_orig, _ = process_abc_score(SAMPLE_SHEETSAGE_ABC, score_treatment="Preserve original")
        self.assertEqual(out_orig, SAMPLE_SHEETSAGE_ABC)

        overlap_abc = """\
X:1
T:
M:4/4
L:1/16
Q:1/4=120
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:C
V: Vocal
"C"z4c4d4z4|
V: Ins
E8z4G4|
"""
        out_v2i, note_v2i = process_abc_score(overlap_abc, score_treatment="Vocal to instrumental")
        p_v2i = parse_score(out_v2i)
        self.assertIn("1 overlapping", note_v2i)
        self.assertEqual(p_v2i.blocks[0].vocal_bars[0].notes, [])
        self.assertEqual([(n.start, n.pitch_text) for n in p_v2i.blocks[0].ins_bars[0].notes], [(4, "c"), (8, "d"), (12, "G")])

        out_rm, _ = process_abc_score(overlap_abc, score_treatment="Remove vocal melody")
        p_rm = parse_score(out_rm)
        self.assertEqual(p_rm.blocks[0].vocal_bars[0].notes, [])
        self.assertEqual(len(p_rm.blocks[0].ins_bars[0].notes), 2)

        out_ch, _ = process_abc_score(overlap_abc, score_treatment="Chords only")
        p_ch = parse_score(out_ch)
        self.assertEqual(p_ch.blocks[0].vocal_bars[0].notes, [])
        self.assertEqual(p_ch.blocks[0].ins_bars[0].notes, [])
        self.assertEqual(p_ch.blocks[0].vocal_bars[0].chords, [(0, '"C"')])

        with self.assertRaises(ValueError):
            process_abc_score(overlap_abc.replace('"C"', ""), score_treatment="Chords only")
        self.assertEqual(len(SCORE_TREATMENT_MODES), 4)

    def test_extract_abc_metadata_exact_and_tolerant_fallback(self):
        m = extract_abc_metadata(SAMPLE_ACE_NATIVE_ABC)
        self.assertEqual(m["bpm"], 80)
        self.assertEqual(m["keyscale"], "D minor")
        self.assertEqual(m["meter"], "3/4")
        self.assertEqual(m["timesignature"], 3)
        self.assertEqual(m["bars"], 8)
        self.assertAlmostEqual(m["duration_seconds"], 18.0, places=2)

        quirky_abc = """\
X:1
T:Folk Tune
M:C
L:1/8
Q:"Moderato" 120
K:G major clef=treble
G2 | "G"B2 c/2d/2 e2 d2 | Z4 | "D7"A4 F4 | "G"G6 |]
"""
        mq = extract_abc_metadata(quirky_abc)
        self.assertEqual(mq["bpm"], 120)
        self.assertEqual(mq["keyscale"], "G major")
        self.assertEqual(mq["meter"], "4/4")
        self.assertEqual(mq["bars"], 8)
        self.assertAlmostEqual(mq["duration_seconds"], 16.0, places=2)

        # Default no-op process_abc_score must pass non-strict ABC through untouched without crashing.
        passed, _ = process_abc_score(quirky_abc)
        self.assertEqual(passed, quirky_abc)


if __name__ == "__main__":
    unittest.main()
