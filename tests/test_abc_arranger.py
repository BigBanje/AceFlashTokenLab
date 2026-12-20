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
    SCORE_TREATMENT_MODES,
    arrange_abc,
    extract_abc_metadata,
    parse_score,
    render_score,
    strip_melody_keep_chords,
    treat_abc_score,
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
                if mode == "preserve":
                    self.assertEqual(out, abc)
                else:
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
            if mode == "preserve":
                self.assertEqual(out, SAMPLE_SHEETSAGE_ABC)
            else:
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

    def test_treat_abc_score_all_four_modes_and_vocal_priority_overlap(self):
        # 1. Preserve original is byte-for-byte identical.
        out_orig, _ = treat_abc_score(SAMPLE_SHEETSAGE_ABC, "Preserve original")
        self.assertEqual(out_orig, SAMPLE_SHEETSAGE_ABC)

        # 2. Vocal to instrumental preserves 100% of vocal notes even when an ins note starts earlier & overlaps!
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
        out_v2i, note_v2i = treat_abc_score(overlap_abc, "Vocal to instrumental")
        p_v2i = parse_score(out_v2i)
        self.assertIn("resolved 1 overlapping", note_v2i)
        self.assertEqual(p_v2i.blocks[0].vocal_bars[0].notes, [])
        self.assertEqual(p_v2i.blocks[0].vocal_bars[0].chords, [(0, '"C"')])
        # Vocal notes (c4 at 4, d4 at 8) + non-overlapping ins note (G4 at 12) all kept; overlapping E8 dropped!
        ins_starts = [(n.start, n.pitch_text) for n in p_v2i.blocks[0].ins_bars[0].notes]
        self.assertEqual(ins_starts, [(4, "c"), (8, "d"), (12, "G")])

        # 3. Remove vocal melody keeps chords and ins notes.
        out_rm, _ = treat_abc_score(overlap_abc, "Remove vocal melody")
        p_rm = parse_score(out_rm)
        self.assertEqual(p_rm.blocks[0].vocal_bars[0].notes, [])
        self.assertEqual(len(p_rm.blocks[0].ins_bars[0].notes), 2)
        self.assertEqual(p_rm.blocks[0].vocal_bars[0].chords, [(0, '"C"')])

        # 4. Chords only removes both vocal and ins notes, and rejects chordless melody-only scores.
        out_ch, _ = treat_abc_score(overlap_abc, "Chords only")
        p_ch = parse_score(out_ch)
        self.assertEqual(p_ch.blocks[0].vocal_bars[0].notes, [])
        self.assertEqual(p_ch.blocks[0].ins_bars[0].notes, [])
        self.assertEqual(p_ch.blocks[0].vocal_bars[0].chords, [(0, '"C"')])

        no_chord_abc = overlap_abc.replace('"C"', "")
        with self.assertRaises(ValueError):
            treat_abc_score(no_chord_abc, "Chords only")
        self.assertEqual(len(SCORE_TREATMENT_MODES), 4)

    def test_extract_abc_metadata_tolerant_fallback_for_nonstandard_abc(self):
        # Single-voice ABC with M:C, bare Q:120, pickup bar, fractional note, Z4|, and |] ending.
        quirky_abc = """\
X:1
T:Folk Tune
M:C
L:1/8
Q:"Moderato" 120
K:G major clef=treble
G2 | "G"B2 c/2d/2 e2 d2 | Z4 | "D7"A4 F4 | "G"G6 |]
"""
        m = extract_abc_metadata(quirky_abc)
        self.assertEqual(m["bpm"], 120)
        self.assertEqual(m["keyscale"], "G major")
        self.assertEqual(m["meter"], "4/4")
        self.assertEqual(m["timesignature"], 4)
        # 1 (pickup) + 1 + 4 (Z4) + 1 + 1 = 8 bars of 4/4 at 120 BPM = 32 quarter notes = 16.0 s
        self.assertEqual(m["bars"], 8)
        self.assertAlmostEqual(m["duration_seconds"], 16.0, places=2)

        # Default no-op arrange_abc must pass non-strict ABC through untouched without crashing.
        passed, _ = arrange_abc(quirky_abc)
        self.assertEqual(passed, quirky_abc)


if __name__ == "__main__":
    unittest.main()
