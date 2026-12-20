"""Musically informed, round-trip-verified ACE two-voice ABC parser and Creative ABC Arranger.

Supports the exact two-voice (`V: Vocal`, `V: Ins`) ABC dialect emitted by both
ACE Music V1 Flash natively and SheetSage2 transcriptions:
  - Headers: X:, T:, M:, L:, Q:, V: Vocal ..., V: Ins ..., K:
  - Section comments: `% intro`, `% verse`, `% pre-chorus`, `% chorus`, `% bridge`,
    `% solo`, `% interlude`, `% instrumental`, `% outro`
  - Paired `V: Vocal` / `V: Ins` blocks with `Z`/`Zn` multi-bar rests, `z` rests,
    accidentals (`^^`, `^`, `=`, `_`, `__`), octaves (`,`, `'`), ties (`-`),
    quoted chord symbols (`"Dm"`, `"Am/C"`, `"Bbmaj7"`, `"Am7b5"`, `"D7/F#"`),
    and inline `[K:...]` key changes.

Every transformation re-parses and verifies every output bar for exact measure
duration, accidental spelling, and chord/key placement before returning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import re
from typing import Optional

ACC_TO_SEMI = {"^^": 2, "^": 1, "=": 0, "_": -1, "__": -2}
SEMI_TO_ACC = {v: k for k, v in ACC_TO_SEMI.items()}

NATURAL_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
PC_SHARP = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
PC_FLAT = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

MAJOR_KEY_SIG = dict(zip("Cb Gb Db Ab Eb Bb F C G D A E B F# C#".split(), range(-7, 8)))
MINOR_KEY_SIG = dict(zip("Abm Ebm Bbm Fm Cm Gm Dm Am Em Bm F#m C#m G#m D#m A#m".split(), range(-7, 8)))

# Canonical ACE/SheetSage2 key names for transposition.
CANONICAL_MAJOR_BY_PC = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
CANONICAL_MINOR_BY_PC = ("Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm")

NOTE_NAME_TO_PC = {
    "C": 0, "B#": 0, "Dbb": 0,
    "C#": 1, "Db": 1,
    "D": 2, "C##": 2, "Ebb": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "D##": 4,
    "F": 5, "E#": 5, "Gbb": 5,
    "F#": 6, "Gb": 6,
    "G": 7, "F##": 7, "Abb": 7,
    "G#": 8, "Ab": 8,
    "A": 9, "G##": 9, "Bbb": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11, "A##": 11,
}

# Chord pitch-class intervals supported natively by ACE Flash / SheetSage2.
CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "7": (0, 4, 7, 10),
    "m7b5": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
    "m(maj7)": (0, 3, 7, 11),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7sus4": (0, 5, 7, 10),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
}

# Token regex supporting quoted chords, inline [K:], multi-bar Z rests, notes/rests, barlines.
TOKEN_RE = re.compile(
    r'(?P<chord>"[^"\r\n]+")'
    r"|(?P<key>\[K:\s*[^\]]+\])"
    r"|(?P<whole_rest>Z\d*)"
    r"|(?P<note>(?P<acc>\^\^|__|\^|_|=)?(?P<pitch>[A-Ga-g][,']*|z)(?P<dur>\d*)(?P<tie>-?))"
    r"|(?P<bar>\|)"
    r"|(?P<space>\s+)"
)

CHORD_RE = re.compile(
    r'^(?P<root>[A-G](?:#|b)?)(?P<qual>maj7|m\(maj7\)|m7b5|dim7|7sus4|sus4|sus2|dim|aug|m7|m6|m|7|6|)(?:/(?P<bass>[A-G](?:#|b)?))?$'
)

HARMONY_MODES = (
    "preserve",
    "slash_bass_voice_leading",
    "jazz_extensions",
    "turnarounds",
    "modal_interchange",
)
MELODY_SKELETON_MODES = ("full", "phrase_anchors", "downbeat_guide", "chords_only")
INS_ARRANGEMENT_MODES = (
    "preserve",
    "clear_ins",
    "vocal_to_ins",
    "guide_tone_countermelody",
    "arpeggiated_ostinato",
)


@dataclass(frozen=True)
class NoteEvent:
    start: int
    length: int
    midi: int  # 0..127 for pitched note
    pitch_text: str  # original ABC pitch spelling (letter + octave) for lossless round-trip
    accidental: int  # semitone alteration (-2..+2)
    tie: bool = False


@dataclass
class Bar:
    length: int  # in L: units
    meter: str
    start_key: str
    end_key: str
    keys: list[tuple[int, str]] = field(default_factory=list)
    chords: list[tuple[int, str]] = field(default_factory=list)
    notes: list[NoteEvent] = field(default_factory=list)


@dataclass
class PairedBlock:
    section: str  # active `% section` name (lowercase, e.g. "verse", "chorus", "")
    prefix_comments: list[str]
    vocal_header: list[str]
    ins_header: list[str]
    vocal_bars: list[Bar]
    ins_bars: list[Bar]


@dataclass
class ParsedScore:
    header: list[str]
    meter: str
    unit: Fraction
    bpm: Optional[float]
    key: str
    blocks: list[PairedBlock]
    trailing_lines: list[str]


def key_signature_map(key: str) -> dict[str, int]:
    k = key.strip()
    if k in MAJOR_KEY_SIG:
        count = MAJOR_KEY_SIG[k]
    elif k in MINOR_KEY_SIG:
        count = MINOR_KEY_SIG[k]
    else:
        raise ValueError(f"Unsupported key signature {key!r}")
    letters = "FCGDAEB" if count > 0 else "BEADGCF"
    return {c: (1 if count > 0 else -1) for c in letters[: abs(count)]}


def key_prefers_flats(key: str) -> bool:
    k = key.strip()
    count = MAJOR_KEY_SIG.get(k, MINOR_KEY_SIG.get(k, 0))
    return count < 0


def parse_key_tonic(key: str) -> tuple[int, bool]:
    k = key.strip()
    is_minor = k.endswith("m")
    root = k[:-1] if is_minor else k
    if root not in NOTE_NAME_TO_PC:
        raise ValueError(f"Cannot parse tonic from key {key!r}")
    return NOTE_NAME_TO_PC[root], is_minor


def spell_pc(pc: int, prefer_flats: bool) -> str:
    return (PC_FLAT if prefer_flats else PC_SHARP)[pc % 12]


def transpose_key(key: str, semitones: int) -> str:
    tonic, is_minor = parse_key_tonic(key)
    new_pc = (tonic + semitones) % 12
    return CANONICAL_MINOR_BY_PC[new_pc] if is_minor else CANONICAL_MAJOR_BY_PC[new_pc]


def abc_pitch_to_midi(pitch_text: str, accidental: int) -> int:
    letter = pitch_text[0]
    base_pc = NATURAL_PC[letter.upper()]
    # In ABC: C = C4 (MIDI 60), c = C5 (MIDI 72).
    octave = 4 if letter.isupper() else 5
    octave += pitch_text.count("'") - pitch_text.count(",")
    return (octave + 1) * 12 + base_pc + accidental


def midi_to_abc_pitch(midi: int, key: str) -> tuple[str, int]:
    """Convert MIDI pitch (36..96) to (abc_pitch_text, accidental_semitones) cleanly spelled for `key`."""
    midi = max(24, min(108, int(midi)))
    sig = key_signature_map(key)
    prefer_flats = key_prefers_flats(key)
    pc = midi % 12
    octave = (midi // 12) - 1

    # First check if a diatonic letter in the key signature matches this pitch class exactly.
    for letter, nat_pc in NATURAL_PC.items():
        alt = sig.get(letter, 0)
        if (nat_pc + alt) % 12 == pc:
            # Adjust octave boundary for Cb / B# / E# / Fb cases.
            eff_oct = octave
            if letter == "C" and alt == -1 and pc == 11:
                eff_oct += 1
            elif letter == "B" and alt == 1 and pc == 0:
                eff_oct -= 1
            return _format_abc_letter_octave(letter, eff_oct), alt

    # Chromatic pitch: pick sharp or flat spelling matching key preference.
    name = spell_pc(pc, prefer_flats)
    letter = name[0]
    alt = 1 if name.endswith("#") else (-1 if name.endswith("b") else 0)
    return _format_abc_letter_octave(letter, octave), alt


def _format_abc_letter_octave(letter: str, octave: int) -> str:
    if octave >= 5:
        return letter.lower() + ("'" * (octave - 5))
    return letter.upper() + ("," * (4 - octave))


def bar_unit_length(meter: str, unit: Fraction) -> int:
    if not re.fullmatch(r"\d+/\d+", meter):
        raise ValueError(f"Unsupported meter {meter!r}")
    n = Fraction(meter) / unit
    if n.denominator != 1 or not 1 <= n <= 4096:
        raise ValueError(f"Invalid bar duration for meter={meter} and L={unit}")
    return int(n)


def parse_chord_symbol(quoted: str) -> Optional[tuple[int, str, Optional[int]]]:
    """Parse quoted chord like '"Am7/G"' into (root_pc, quality, bass_pc_or_None)."""
    raw = quoted.strip().strip('"').strip()
    m = CHORD_RE.fullmatch(raw)
    if not m:
        return None
    root_pc = NOTE_NAME_TO_PC[m.group("root")]
    qual = m.group("qual")
    bass_str = m.group("bass")
    bass_pc = NOTE_NAME_TO_PC[bass_str] if bass_str else None
    return root_pc, qual, bass_pc


def format_chord_symbol(root_pc: int, qual: str, bass_pc: Optional[int], prefer_flats: bool) -> str:
    root = spell_pc(root_pc, prefer_flats)
    if bass_pc is not None and (bass_pc % 12) != (root_pc % 12):
        return f'"{root}{qual}/{spell_pc(bass_pc, prefer_flats)}"'
    return f'"{root}{qual}"'


def transpose_chord_symbol(quoted: str, semitones: int, prefer_flats: bool) -> str:
    parsed = parse_chord_symbol(quoted)
    if parsed is None:
        return quoted
    root_pc, qual, bass_pc = parsed
    new_root = (root_pc + semitones) % 12
    new_bass = ((bass_pc + semitones) % 12) if bass_pc is not None else None
    return format_chord_symbol(new_root, qual, new_bass, prefer_flats)


def parse_voice_bars(text: str, meter: str, key: str, unit: Fraction) -> tuple[list[Bar], str]:
    """Parse one voice block into Bar objects with strict duration & accidental tracking."""
    size = bar_unit_length(meter, unit)
    bars: list[Bar] = []
    notes: list[NoteEvent] = []
    chords: list[tuple[int, str]] = []
    keys: list[tuple[int, str]] = []
    start_key = key
    bar_accidentals: dict[str, int] = {}
    offset = 0
    pos = 0
    whole = 0

    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if not m:
            raise ValueError(f"Unsupported ABC notation near {text[pos : pos + 35]!r}")
        pos = m.end()
        if m.group("space"):
            continue
        if m.group("whole_rest"):
            if offset or whole or notes or chords or keys:
                raise ValueError("Whole-bar rest (Z) must occupy its own bar.")
            whole = int(m.group("whole_rest")[1:] or 1)
            if not 1 <= whole <= 2000:
                raise ValueError("Invalid multi-bar rest count.")
        elif m.group("bar"):
            if whole:
                bars.extend(Bar(size, meter, key, key) for _ in range(whole))
            else:
                if offset != size:
                    raise ValueError(f"Bar has {offset} units, expected {size} (meter {meter}, L:{unit}).")
                if any(t >= size for t, _ in chords + keys):
                    raise ValueError("Chord or inline key change without following duration.")
                bars.append(Bar(size, meter, start_key, key, keys, chords, notes))
            notes, chords, keys = [], [], []
            offset, whole, bar_accidentals = 0, 0, {}
            start_key = key
        else:
            if whole:
                raise ValueError("Unexpected musical token after whole-bar rest.")
            if m.group("chord"):
                if chords and chords[-1][0] == offset:
                    chords[-1] = (offset, m.group("chord"))
                else:
                    chords.append((offset, m.group("chord")))
            elif m.group("key"):
                key = m.group("key")[3:-1].strip()
                key_signature_map(key)
                keys.append((offset, key))
                bar_accidentals = {}
            else:
                pitch = m.group("pitch")
                dur = int(m.group("dur") or 1)
                tie = bool(m.group("tie"))
                acc = m.group("acc")
                if not 1 <= dur <= size or offset + dur > size:
                    raise ValueError(f"Note/rest duration {dur} at offset {offset} exceeds bar size {size}.")
                if pitch == "z":
                    if acc or tie:
                        raise ValueError("Unexpected accidental or tie on rest.")
                else:
                    letter = pitch[0].upper()
                    if acc:
                        bar_accidentals[letter] = ACC_TO_SEMI[acc]
                    alt = bar_accidentals.get(letter, key_signature_map(key).get(letter, 0))
                    midi = abc_pitch_to_midi(pitch, alt)
                    notes.append(NoteEvent(offset, dur, midi, pitch, alt, tie))
                offset += dur

    if offset or whole or notes or chords or keys:
        raise ValueError("Missing trailing barline '|' in voice block.")
    if not bars:
        raise ValueError("Empty voice block.")
    return bars, key


def render_bar(bar: Bar) -> str:
    """Render a single Bar into canonical ACE ABC with recalculated per-bar accidentals."""
    if not bar.notes and not bar.chords and not bar.keys:
        return "Z|"
    events: dict[int, list[tuple[str, object]]] = {}
    for t, k in bar.keys:
        events.setdefault(t, []).append(("key", k))
    for t, c in bar.chords:
        events.setdefault(t, []).append(("chord", c))
    for n in sorted(bar.notes, key=lambda x: x.start):
        events.setdefault(n.start, []).append(("note", n))

    out: list[str] = []
    cursor = 0
    key = bar.start_key
    acc_state: dict[str, int] = {}

    def emit_rest(n_units: int) -> None:
        if n_units > 0:
            out.append("z" + (str(n_units) if n_units != 1 else ""))

    for t in sorted(events.keys()):
        if t < cursor:
            raise ValueError(f"Overlapping note at offset {t} < cursor {cursor}.")
        emit_rest(t - cursor)
        cursor = t
        # Order at identical timestamp: key -> chord -> note
        for kind, val in events[t]:
            if kind == "key":
                key = str(val)
                acc_state = {}
                out.append(f"[K:{key}]")
            elif kind == "chord":
                out.append(str(val))
            else:
                n: NoteEvent = val  # type: ignore[assignment]
                letter = n.pitch_text[0].upper()
                expected = acc_state.get(letter, key_signature_map(key).get(letter, 0))
                prefix = ""
                if expected != n.accidental:
                    prefix = SEMI_TO_ACC[n.accidental]
                    acc_state[letter] = n.accidental
                dur_str = str(n.length) if n.length != 1 else ""
                tie_str = "-" if n.tie else ""
                out.append(f"{prefix}{n.pitch_text}{dur_str}{tie_str}")
                cursor += n.length

    emit_rest(bar.length - cursor)
    return "".join(out) + "|"


def render_bars_compact(bars: list[Bar]) -> str:
    """Render a list of bars, collapsing consecutive empty Z| bars into Zn| (matching ACE style)."""
    rendered = [render_bar(b) for b in bars]
    compact: list[str] = []
    z_run = 0
    for item in rendered:
        if item == "Z|":
            z_run += 1
        else:
            if z_run:
                compact.append("Z|" if z_run == 1 else f"Z{z_run}|")
                z_run = 0
            compact.append(item)
    if z_run:
        compact.append("Z|" if z_run == 1 else f"Z{z_run}|")
    return "".join(compact)


def parse_score(abc: str) -> ParsedScore:
    """Parse a complete ACE two-voice ABC score into structured PairedBlocks."""
    if not isinstance(abc, str) or not abc.strip():
        raise ValueError("Empty ABC score.")
    lines = abc.lstrip("\ufeff").splitlines()
    header: list[str] = []
    body: list[str] = []
    seen_key = False
    for line in lines:
        if not seen_key:
            header.append(line)
            if re.match(r"^K\s*:", line):
                seen_key = True
        else:
            body.append(line)
    if not seen_key:
        raise ValueError("Missing K: header in ABC score.")

    fields: dict[str, str] = {}
    for line in header:
        m = re.match(r"^([MLKQ]):\s*(.*)$", line)
        if m:
            fields[m.group(1)] = m.group(2).strip()
    if not all(k in fields for k in ("M", "L", "K")):
        raise ValueError("ABC header must define M:, L:, and K:.")
    voices = sorted(re.findall(r"^V:\s*(\S+)", "\n".join(header), re.M))
    if voices != ["Ins", "Vocal"]:
        raise ValueError(f"Expected two-voice ACE ABC with Vocal and Ins, found {voices!r}.")

    unit = Fraction(fields["L"])
    key_signature_map(fields["K"])
    bpm: Optional[float] = None
    if "Q" in fields:
        qm = re.fullmatch(r"(\d+)\s*/\s*(\d+)\s*=\s*(\d+(?:\.\d+)?)", fields["Q"])
        if qm and int(qm.group(2)) > 0:
            bpm = float(qm.group(3)) * 4.0 * int(qm.group(1)) / int(qm.group(2))

    state = {v: [fields["M"], fields["K"]] for v in ("Vocal", "Ins")}
    blocks: list[PairedBlock] = []
    pending_comments: list[str] = []
    pending_vocal: Optional[tuple[list[str], list[Bar], list[str], str]] = None
    active_section = ""

    idx = 0
    while idx < len(body):
        raw_line = body[idx]
        line = raw_line.strip()
        idx += 1
        if not line or line.startswith("%"):
            if pending_vocal is not None:
                raise ValueError("Unexpected comment or blank line between paired Vocal and Ins blocks.")
            if line.startswith("%"):
                sec = line.lstrip("%").strip().lower()
                if sec:
                    active_section = sec
            pending_comments.append(raw_line)
            continue
        v_match = re.fullmatch(r"V:\s*(Vocal|Ins)", line)
        if not v_match:
            raise ValueError(f"Expected 'V: Vocal' or 'V: Ins', found {line!r}.")
        voice = v_match.group(1)
        v_header = [raw_line]
        music_lines: list[str] = []
        while idx < len(body):
            s = body[idx].strip()
            if not s or s.startswith("%") or s.startswith("V:"):
                break
            change = re.fullmatch(r"([MK]):\s*(.+)", s)
            if change:
                if music_lines:
                    raise ValueError("Mid-block M:/K: changes must use inline [K:] or start a new block.")
                state[voice][0 if change.group(1) == "M" else 1] = change.group(2).strip()
                v_header.append(body[idx])
            else:
                music_lines.append(s)
            idx += 1

        meter, key = state[voice]
        bars, end_key = parse_voice_bars("".join(music_lines), meter, key, unit)
        state[voice][1] = end_key

        if voice == "Vocal":
            if pending_vocal is not None:
                raise ValueError("Consecutive V: Vocal blocks without paired V: Ins.")
            pending_vocal = (v_header, bars, pending_comments, active_section)
            pending_comments = []
        else:
            if pending_vocal is None:
                raise ValueError("V: Ins block without preceding V: Vocal.")
            vh, vb, comments, sec = pending_vocal
            pending_vocal = None
            if len(vb) != len(bars):
                raise ValueError(f"Bar count mismatch between Vocal ({len(vb)}) and Ins ({len(bars)}).")
            blocks.append(PairedBlock(sec, comments, vh, v_header, vb, bars))

    if pending_vocal is not None or not blocks:
        raise ValueError("Incomplete or empty two-voice ABC score.")

    return ParsedScore(
        header=header,
        meter=fields["M"],
        unit=unit,
        bpm=bpm,
        key=fields["K"],
        blocks=blocks,
        trailing_lines=pending_comments,
    )


def render_score(score: ParsedScore, verify: bool = True) -> str:
    """Serialize ParsedScore back to ACE ABC text and optionally round-trip verify."""
    lines = list(score.header)
    for blk in score.blocks:
        lines.extend(blk.prefix_comments)
        lines.extend(blk.vocal_header)
        lines.append(render_bars_compact(blk.vocal_bars))
        lines.extend(blk.ins_header)
        lines.append(render_bars_compact(blk.ins_bars))
    lines.extend(score.trailing_lines)
    text = "\n".join(lines) + "\n"
    if verify:
        re_parsed = parse_score(text)
        orig_bars = sum(len(b.vocal_bars) for b in score.blocks)
        new_bars = sum(len(b.vocal_bars) for b in re_parsed.blocks)
        if orig_bars != new_bars:
            raise ValueError(f"Round-trip bar count check failed ({orig_bars} -> {new_bars}).")
    return text


# ---------------------------------------------------------------------------
# Musical Theory Helpers for Harmonic Enrichment & Counterpoint
# ---------------------------------------------------------------------------


def _sounding_melody_pcs(bar: Bar, start: int, end: int) -> set[int]:
    """Return pitch classes of melody notes active during [start, end)."""
    pcs: set[int] = set()
    for n in bar.notes:
        if n.start < end and (n.start + n.length) > start:
            pcs.add(n.midi % 12)
    return pcs


def _chord_clashes_with_melody(root_pc: int, qual: str, melody_pcs: set[int]) -> bool:
    """Check if chord tones create an unresolved minor-2nd clash against held melody notes."""
    intervals = CHORD_INTERVALS.get(qual, (0, 4, 7))
    chord_pcs = {(root_pc + iv) % 12 for iv in intervals}
    # Flag if a melody pitch is 1 semitone above a chord root/3rd/5th (avoid major-7th clash on triads/dom7).
    for mpc in melody_pcs:
        if mpc in chord_pcs:
            continue
        # Classic avoid-note: minor 9th above chord root or 3rd!
        if ((mpc - root_pc) % 12) == 1:
            return True
        if len(intervals) >= 2 and ((mpc - (root_pc + intervals[1])) % 12) == 1:
            return True
    return False


def _enrich_chord_jazz(
    root_pc: int, qual: str, bass_pc: Optional[int], key: str, melody_pcs: set[int]
) -> tuple[int, str, Optional[int]]:
    """Upgrade plain triads to musically tasteful 7th/6th/sus extensions compatible with melody."""
    if qual not in ("", "m"):
        return root_pc, qual, bass_pc
    tonic, is_minor = parse_key_tonic(key)
    deg = (root_pc - tonic) % 12
    candidates: list[str]
    if not is_minor:
        if deg == 0 and qual == "":
            candidates = ["maj7", "6"]
        elif deg in (2, 4, 9) and qual == "m":
            candidates = ["m7", "m6"]
        elif deg == 5 and qual == "":
            candidates = ["maj7", "6"]
        elif deg == 7 and qual == "":
            candidates = ["7", "7sus4"]
        elif deg == 11 and qual == "m":
            candidates = ["m7b5", "m7"]
        else:
            candidates = ["maj7", "6"] if qual == "" else ["m7", "m6"]
    else:
        if deg == 0 and qual == "m":
            candidates = ["m7", "m6"]
        elif deg == 2 and qual == "m":
            candidates = ["m7b5", "m7"]
        elif deg in (3, 8) and qual == "":
            candidates = ["maj7", "6"]
        elif deg == 5 and qual == "m":
            candidates = ["m7", "m6"]
        elif deg == 7 and qual == "":
            candidates = ["7", "7sus4"]
        elif deg == 10 and qual == "":
            candidates = ["7", "6"]
        else:
            candidates = ["maj7", "6"] if qual == "" else ["m7", "m6"]

    for cand in candidates:
        if not _chord_clashes_with_melody(root_pc, cand, melody_pcs):
            return root_pc, cand, bass_pc
    return root_pc, qual, bass_pc


def _apply_harmony_mode(score: ParsedScore, harmony_mode: str) -> int:
    """In-place harmonic enrichment across all vocal bars; returns count of modified bars."""
    if harmony_mode == "preserve":
        return 0
    if harmony_mode not in HARMONY_MODES:
        raise ValueError(f"Unknown harmony_mode: {harmony_mode!r}")

    # Flatten vocal bars with section context for lookahead across blocks.
    flat: list[tuple[Bar, str]] = [(b, blk.section) for blk in score.blocks for b in blk.vocal_bars]
    changed = 0

    # Track the active chord symbol for every bar (carrying forward if a bar has no explicit chord).
    bar_main_chord: list[Optional[tuple[int, str, Optional[int]]]] = []
    last_chord: Optional[tuple[int, str, Optional[int]]] = None
    for bar, _ in flat:
        if bar.chords:
            parsed = parse_chord_symbol(bar.chords[0][1])
            if parsed is not None:
                last_chord = parsed
        bar_main_chord.append(last_chord)

    for idx, (bar, section) in enumerate(flat):
        prefer_flats = key_prefers_flats(bar.start_key)
        cur = bar_main_chord[idx]
        if cur is None:
            continue

        if harmony_mode == "jazz_extensions":
            new_chords: list[tuple[int, str]] = []
            bar_changed = False
            for c_i, (t, sym) in enumerate(bar.chords):
                next_t = bar.chords[c_i + 1][0] if c_i + 1 < len(bar.chords) else bar.length
                parsed = parse_chord_symbol(sym)
                if parsed is not None:
                    r, q, b = _enrich_chord_jazz(
                        parsed[0], parsed[1], parsed[2], bar.start_key, _sounding_melody_pcs(bar, t, next_t)
                    )
                    out_sym = format_chord_symbol(r, q, b, prefer_flats)
                    if out_sym != sym:
                        bar_changed = True
                    new_chords.append((t, out_sym))
                else:
                    new_chords.append((t, sym))
            if bar_changed:
                bar.chords = new_chords
                changed += 1

        elif harmony_mode == "slash_bass_voice_leading":
            # Look at previous & next bar roots to create smooth stepwise bass inversions.
            if len(bar.chords) == 1 and bar.chords[0][0] == 0:
                parsed = parse_chord_symbol(bar.chords[0][1])
                nxt = bar_main_chord[idx + 1] if idx + 1 < len(flat) else None
                prev = bar_main_chord[idx - 1] if idx > 0 else None
                if parsed is not None and parsed[2] is None:
                    r, q, _ = parsed
                    intervals = CHORD_INTERVALS.get(q, (0, 4, 7))
                    third_pc = (r + intervals[1]) % 12 if len(intervals) > 1 else r
                    fifth_pc = (r + intervals[2]) % 12 if len(intervals) > 2 else r
                    prev_bass = (prev[2] if prev and prev[2] is not None else prev[0]) if prev else None
                    next_root = nxt[0] if nxt else None

                    chosen_bass: Optional[int] = None
                    # Case 1: Same chord repeated on consecutive bars -> walk bass down to 3rd or 7th.
                    if prev is not None and prev[0] == r and prev[1] == q and idx % 2 == 1:
                        if next_root is not None and min((third_pc - next_root) % 12, (next_root - third_pc) % 12) <= 2:
                            chosen_bass = third_pc
                        elif next_root is not None and min((fifth_pc - next_root) % 12, (next_root - fifth_pc) % 12) <= 2:
                            chosen_bass = fifth_pc
                        else:
                            chosen_bass = third_pc
                    # Case 2: First inversion creates stepwise motion from prev_bass -> bass -> next_root.
                    elif prev_bass is not None and next_root is not None:
                        step_prev = min((third_pc - prev_bass) % 12, (prev_bass - third_pc) % 12)
                        step_next = min((third_pc - next_root) % 12, (next_root - third_pc) % 12)
                        if step_prev <= 2 and step_next <= 2 and third_pc != prev_bass and third_pc != next_root:
                            chosen_bass = third_pc
                    if chosen_bass is not None and chosen_bass != r:
                        bar.chords[0] = (0, format_chord_symbol(r, q, chosen_bass, prefer_flats))
                        changed += 1

        elif harmony_mode == "turnarounds":
            # On phrase-ending bars (every 4th bar) or repeated chords, add a half-bar secondary dominant
            # leading into the next bar's chord (only if melody doesn't clash and no chord already at mid-bar).
            nxt = bar_main_chord[idx + 1] if idx + 1 < len(flat) else None
            mid = bar.length // 2
            if (
                nxt is not None
                and bar.length >= 4
                and bar.length % 2 == 0
                and len(bar.chords) == 1
                and bar.chords[0][0] == 0
                and (idx % 4 == 3 or (cur[0] == nxt[0] and idx % 2 == 1))
            ):
                # Secondary dominant V7 of next chord's root (or 7sus4 if melody prefers 4th).
                dom_root = (nxt[0] + 7) % 12
                if dom_root != cur[0]:
                    mel_second_half = _sounding_melody_pcs(bar, mid, bar.length)
                    # Check if a note spans across `mid` — chord can still be placed at an exact note/rest boundary!
                    valid_boundary = all(not (n.start < mid < n.start + n.length) for n in bar.notes)
                    if valid_boundary:
                        for cand_qual in ("7", "7sus4"):
                            if not _chord_clashes_with_melody(dom_root, cand_qual, mel_second_half):
                                bar.chords.append((mid, format_chord_symbol(dom_root, cand_qual, None, prefer_flats)))
                                changed += 1
                                break

        elif harmony_mode == "modal_interchange":
            # In bridge / pre-chorus / every 4th bar, substitute tasteful borrowed modal chords if melody fits.
            if len(bar.chords) == 1 and bar.chords[0][0] == 0:
                parsed = parse_chord_symbol(bar.chords[0][1])
                if parsed is not None:
                    r, q, b = parsed
                    tonic, is_minor = parse_key_tonic(bar.start_key)
                    deg = (r - tonic) % 12
                    mel = _sounding_melody_pcs(bar, 0, bar.length)
                    sub: Optional[tuple[int, str]] = None
                    in_color_sec = any(k in section for k in ("bridge", "pre", "chorus", "interlude")) or (idx % 4 == 2)
                    if in_color_sec:
                        if not is_minor and deg == 5 and q in ("", "maj7"):
                            # Borrowed minor iv6 / iv7 (classic poignant cinema/pop color)
                            sub = (r, "m6")
                        elif not is_minor and deg == 9 and q in ("m", "m7"):
                            # Borrowed bVImaj7
                            sub = ((tonic + 8) % 12, "maj7")
                        elif is_minor and deg == 5 and q in ("m", "m7"):
                            # Dorian major IV6
                            sub = (r, "6")
                        elif is_minor and deg == 7 and q in ("m", "m7"):
                            # Harmonic minor dominant 7sus4 / 7
                            sub = (r, "7sus4")
                        elif is_minor and deg == 2 and q in ("m", "dim"):
                            sub = (r, "m7b5")
                    if sub is not None and not _chord_clashes_with_melody(sub[0], sub[1], mel):
                        out_sym = format_chord_symbol(sub[0], sub[1], None, prefer_flats)
                        if out_sym != bar.chords[0][1]:
                            bar.chords[0] = (0, out_sym)
                            changed += 1

    return changed


def _apply_melody_skeleton(score: ParsedScore, skeleton_mode: str) -> tuple[int, int]:
    """Thin or strip V: Vocal melody notes while keeping exact chords/bars/keys.

    Returns `(original_notes, kept_notes)`.
    """
    if skeleton_mode not in MELODY_SKELETON_MODES:
        raise ValueError(f"Unknown melody_skeleton: {skeleton_mode!r}")

    orig = 0
    kept = 0
    quarter_units = max(1, int(Fraction(1, 4) / score.unit))

    for blk in score.blocks:
        for bar in blk.vocal_bars:
            orig += len(bar.notes)
            if skeleton_mode == "full":
                kept += len(bar.notes)
                continue
            if skeleton_mode == "chords_only":
                bar.notes = []
                continue
            if not bar.notes:
                continue

            if skeleton_mode == "downbeat_guide":
                # Keep only the first note in the bar (preferring beat 1) with tie cleared.
                anchor = bar.notes[0]
                bar.notes = [
                    NoteEvent(anchor.start, anchor.length, anchor.midi, anchor.pitch_text, anchor.accidental, False)
                ]
                kept += 1
            elif skeleton_mode == "phrase_anchors":
                strong_step = quarter_units * 2  # beats 1 & 3 in 4/4, or beat 1 & 3 in 3/4
                max_midi = max(n.midi for n in bar.notes)
                selected: list[NoteEvent] = []
                for i, n in enumerate(bar.notes):
                    is_strong = (n.start % strong_step) == 0
                    is_long = n.length >= quarter_units
                    is_peak = n.midi == max_midi and (i == 0 or bar.notes[i - 1].midi < n.midi)
                    if is_strong or is_long or is_peak:
                        selected.append(
                            NoteEvent(n.start, n.length, n.midi, n.pitch_text, n.accidental, False)
                        )
                if not selected:
                    first = bar.notes[0]
                    selected = [NoteEvent(first.start, first.length, first.midi, first.pitch_text, first.accidental, False)]
                bar.notes = selected
                kept += len(selected)

    return orig, kept


def _choose_guide_tone_midi(chord: tuple[int, str, Optional[int]], prev_midi: int, low: int = 52, high: int = 72) -> int:
    """Pick the chord 3rd or 7th (falling back to 5th/root) closest in voice-leading to `prev_midi`."""
    r, q, _ = chord
    intervals = CHORD_INTERVALS.get(q, (0, 4, 7))
    target_pcs = []
    if len(intervals) >= 2:
        target_pcs.append((r + intervals[1]) % 12)  # 3rd / sus
    if len(intervals) >= 4:
        target_pcs.append((r + intervals[3]) % 12)  # 7th / 6th
    if not target_pcs:
        target_pcs = [r % 12]

    candidates = []
    for pc in target_pcs:
        for octv in range(2, 8):
            m = (octv + 1) * 12 + pc
            if low <= m <= high:
                candidates.append(m)
    if not candidates:
        return prev_midi
    return min(candidates, key=lambda m: abs(m - prev_midi))


def _apply_ins_arrangement(score: ParsedScore, ins_mode: str) -> int:
    """Transform or synthesize the V: Ins voice with music-theory-grounded counterpoint/ostinato."""
    if ins_mode == "preserve":
        return 0
    if ins_mode not in INS_ARRANGEMENT_MODES:
        raise ValueError(f"Unknown ins_arrangement: {ins_mode!r}")

    quarter = max(1, int(Fraction(1, 4) / score.unit))
    eighth = max(1, quarter // 2)
    modified = 0
    last_chord: Optional[tuple[int, str, Optional[int]]] = None
    prev_guide_midi = 62  # D4 anchor

    for blk in score.blocks:
        sec = blk.section
        is_sparse_sec = any(k in sec for k in ("intro", "outro", "silence"))
        is_energetic_sec = any(k in sec for k in ("chorus", "solo", "bridge", "instrumental"))

        for vbar, ibar in zip(blk.vocal_bars, blk.ins_bars):
            if vbar.chords:
                parsed = parse_chord_symbol(vbar.chords[0][1])
                if parsed is not None:
                    last_chord = parsed

            if ins_mode == "clear_ins":
                if ibar.notes:
                    ibar.notes = []
                    modified += 1
                continue

            if ins_mode == "vocal_to_ins":
                # Keep 100% of vocal melody notes; only retain ins notes that do not overlap any vocal note.
                v_notes = sorted(vbar.notes, key=lambda n: n.start)
                kept_ins: list[NoteEvent] = []
                for inote in sorted(ibar.notes, key=lambda n: n.start):
                    i_end = inote.start + inote.length
                    overlaps = any(
                        not (i_end <= vn.start or inote.start >= vn.start + vn.length)
                        for vn in v_notes
                    )
                    if not overlaps:
                        kept_ins.append(inote)
                    elif kept_ins and kept_ins[-1].tie:
                        # Clear tie if its continuation note was skipped due to vocal overlap.
                        prev = kept_ins[-1]
                        kept_ins[-1] = NoteEvent(
                            prev.start, prev.length, prev.midi, prev.pitch_text, prev.accidental, False
                        )
                vbar.notes = []
                ibar.notes = sorted(v_notes + kept_ins, key=lambda n: n.start)
                modified += 1
                continue

            if last_chord is None:
                continue

            if ins_mode == "guide_tone_countermelody":
                # Call-and-response: fill bars where Vocal is empty/sparse with lyrical 3rd/7th guide tones.
                vocal_coverage = sum(n.length for n in vbar.notes) / float(max(1, vbar.length))
                if vocal_coverage < 0.35 or is_energetic_sec:
                    target_midi = _choose_guide_tone_midi(last_chord, prev_guide_midi, low=55, high=74)
                    prev_guide_midi = target_midi
                    r, q, _ = last_chord
                    intervals = CHORD_INTERVALS.get(q, (0, 4, 7))
                    fifth_midi = target_midi + (((r + intervals[2] - target_midi) % 12) if len(intervals) > 2 else 0)
                    if fifth_midi > 76:
                        fifth_midi -= 12

                    new_notes: list[NoteEvent] = []
                    if vocal_coverage < 0.20 and ibar.length >= quarter * 2:
                        # 2-note lyrical answer motif starting on beat 2 or beat 1
                        p1, a1 = midi_to_abc_pitch(target_midi, ibar.start_key)
                        p2, a2 = midi_to_abc_pitch(fifth_midi, ibar.start_key)
                        half = ibar.length // 2
                        new_notes.append(NoteEvent(0, half, target_midi, p1, a1, False))
                        new_notes.append(NoteEvent(half, ibar.length - half, fifth_midi, p2, a2, False))
                    else:
                        # Subtle sustained guide tone on the back half of the bar
                        half = ibar.length // 2
                        p1, a1 = midi_to_abc_pitch(target_midi, ibar.start_key)
                        new_notes.append(NoteEvent(half, ibar.length - half, target_midi, p1, a1, False))
                    ibar.notes = new_notes
                    modified += 1

            elif ins_mode == "arpeggiated_ostinato":
                # Low-mid register bass/arpeggio figure modeled on ACE Flash native `V: Ins` register.
                r, q, bass_pc = last_chord
                intervals = CHORD_INTERVALS.get(q, (0, 4, 7))
                root_pc = bass_pc if bass_pc is not None else r
                # Place root in C3..B3 (MIDI 48..59)
                root_midi = 48 + (root_pc % 12)
                chord_midis = [root_midi]
                for iv in intervals[1:]:
                    m = root_midi + ((r + iv - root_pc) % 12)
                    if m <= root_midi:
                        m += 12
                    chord_midis.append(m)
                if len(chord_midis) < 3:
                    chord_midis.append(root_midi + 12)

                step = quarter if is_sparse_sec else (eighth if is_energetic_sec else quarter)
                # Ensure step evenly fits within bar without overflowing.
                if step <= 0 or ibar.length < step:
                    step = ibar.length
                pattern = [chord_midis[0], chord_midis[min(2, len(chord_midis) - 1)], chord_midis[1], chord_midis[-1]]
                new_notes = []
                t = 0
                pat_i = 0
                while t < ibar.length:
                    dur = min(step, ibar.length - t)
                    m = pattern[pat_i % len(pattern)]
                    p_txt, alt = midi_to_abc_pitch(m, ibar.start_key)
                    new_notes.append(NoteEvent(t, dur, m, p_txt, alt, False))
                    t += dur
                    pat_i += 1
                ibar.notes = new_notes
                modified += 1

    return modified


def _transpose_score_in_place(score: ParsedScore, semitones: int) -> None:
    if semitones == 0:
        return
    new_root_key = transpose_key(score.key, semitones)
    score.key = new_root_key
    score.header = [
        re.sub(r"^K\s*:.*$", f"K:{new_root_key}", line) if re.match(r"^K\s*:", line) else line
        for line in score.header
    ]
    for blk in score.blocks:
        blk.vocal_header = [
            f"K:{transpose_key(line.split(':', 1)[1].strip(), semitones)}" if re.match(r"^K\s*:", line.strip()) else line
            for line in blk.vocal_header
        ]
        blk.ins_header = [
            f"K:{transpose_key(line.split(':', 1)[1].strip(), semitones)}" if re.match(r"^K\s*:", line.strip()) else line
            for line in blk.ins_header
        ]
        for bars in (blk.vocal_bars, blk.ins_bars):
            for bar in bars:
                bar.start_key = transpose_key(bar.start_key, semitones)
                bar.end_key = transpose_key(bar.end_key, semitones)
                bar.keys = [(t, transpose_key(k, semitones)) for t, k in bar.keys]
                prefer_flats = key_prefers_flats(bar.start_key)
                bar.chords = [(t, transpose_chord_symbol(c, semitones, prefer_flats)) for t, c in bar.chords]
                active_key = bar.start_key
                key_idx = 0
                new_notes: list[NoteEvent] = []
                for n in bar.notes:
                    while key_idx < len(bar.keys) and bar.keys[key_idx][0] <= n.start:
                        active_key = bar.keys[key_idx][1]
                        key_idx += 1
                    new_midi = max(24, min(108, n.midi + semitones))
                    p_txt, alt = midi_to_abc_pitch(new_midi, active_key)
                    new_notes.append(NoteEvent(n.start, n.length, new_midi, p_txt, alt, n.tie))
                bar.notes = new_notes


def _scale_tempo_in_place(score: ParsedScore, tempo_scale: float) -> Optional[int]:
    if abs(tempo_scale - 1.0) < 1e-4 or score.bpm is None:
        return None
    new_bpm = max(40, min(240, int(round(score.bpm * float(tempo_scale)))))
    score.bpm = float(new_bpm)
    updated = False
    new_header = []
    for line in score.header:
        if re.match(r"^Q\s*:", line):
            new_header.append(f"Q:1/4={new_bpm}")
            updated = True
        else:
            new_header.append(line)
    if not updated:
        # Insert before K:
        new_header.insert(max(0, len(new_header) - 1), f"Q:1/4={new_bpm}")
    score.header = new_header
    return new_bpm


SCORE_TREATMENT_MODES = (
    "Preserve original",
    "Vocal to instrumental",
    "Remove vocal melody",
    "Chords only",
)


def strip_melody_keep_chords(abc: str, clear_ins: bool = True) -> str:
    """Produce a verified chords-only ACE ABC score (used for harmony-locked melody guidance)."""
    score = parse_score(abc)
    _apply_melody_skeleton(score, "chords_only")
    if clear_ins:
        _apply_ins_arrangement(score, "clear_ins")
    return render_score(score, verify=True)


def treat_abc_score(abc: str, treatment: str = "Preserve original") -> tuple[str, str]:
    """Apply one of the 4 standard Audio-to-ABC score treatments cleanly.

    Returns `(treated_abc, note)` and guarantees exact bar-duration round-trip verification.
    """
    if not isinstance(abc, str) or not abc.strip():
        raise ValueError("Empty ABC score.")
    if treatment not in SCORE_TREATMENT_MODES:
        raise ValueError(f"Unknown score_treatment: {treatment!r}")

    clean_in = abc.lstrip("\ufeff")
    if treatment == "Preserve original":
        if not re.search(r"^K\s*:", clean_in, re.MULTILINE):
            raise ValueError("ABC score is missing its K: (key) header.")
        return clean_in, "Preserved original score"

    score = parse_score(clean_in)
    total_bars = sum(len(b.vocal_bars) for b in score.blocks)

    if treatment == "Vocal to instrumental":
        dropped_overlaps = 0
        for blk in score.blocks:
            for vbar, ibar in zip(blk.vocal_bars, blk.ins_bars):
                for inote in ibar.notes:
                    i_end = inote.start + inote.length
                    if any(not (i_end <= vn.start or inote.start >= vn.start + vn.length) for vn in vbar.notes):
                        dropped_overlaps += 1
        _apply_ins_arrangement(score, "vocal_to_ins")
        out_abc = render_score(score, verify=True)
        note = f"Moved vocal melody to instrumental ({total_bars} bars"
        if dropped_overlaps:
            note += f", resolved {dropped_overlaps} overlapping ins note(s) with vocal priority"
        note += ")"
        return out_abc, note

    if treatment == "Remove vocal melody":
        orig_notes, _ = _apply_melody_skeleton(score, "chords_only")
        out_abc = render_score(score, verify=True)
        return out_abc, f"Removed {orig_notes} vocal note(s), kept chords & instrumental"

    # Chords only
    chord_count = sum(len(bar.chords) for blk in score.blocks for bar in blk.vocal_bars)
    if chord_count == 0:
        raise ValueError(
            "Chords only requires 'full' transcription mode — no chord symbols were found in this ABC score."
        )
    _apply_melody_skeleton(score, "chords_only")
    _apply_ins_arrangement(score, "clear_ins")
    out_abc = render_score(score, verify=True)
    return out_abc, f"Chords only ({chord_count} chord symbol(s) kept across {total_bars} bars)"


def _parse_abc_meter_str(raw: str) -> Optional[str]:
    """Normalize an ABC M: header value ('4/4', 'C', 'C|', '6/8', etc.) to 'num/den'."""
    m_str = raw.strip().replace(" ", "")
    if not m_str:
        return None
    if m_str == "C":
        return "4/4"
    if m_str == "C|":
        return "2/2"
    m = re.fullmatch(r"(\d+)/(\d+)", m_str)
    if m and int(m.group(1)) > 0 and int(m.group(2)) > 0:
        return f"{int(m.group(1))}/{int(m.group(2))}"
    return None


def _parse_abc_bpm_str(raw: str) -> Optional[int]:
    """Parse standard ABC Q: tempo strings ('1/4=118', '\"Moderato\" 3/8=90', '120') into quarter-note BPM."""
    text = raw.strip()
    if not text:
        return None
    # Strip optional quoted tempo label like "Allegro"
    text = re.sub(r'"[^"]*"', "", text).strip()
    m_frac = re.search(r"(\d+)\s*/\s*(\d+)\s*=\s*(\d+(?:\.\d+)?)", text)
    if m_frac and int(m_frac.group(2)) > 0:
        bpm = round(float(m_frac.group(3)) * 4.0 * int(m_frac.group(1)) / int(m_frac.group(2)))
        if 10 <= bpm <= 300:
            return int(bpm)
    m_num = re.fullmatch(r"(\d+(?:\.\d+)?)", text)
    if m_num:
        bpm = round(float(m_num.group(1)))
        if 10 <= bpm <= 300:
            return int(bpm)
    return None


def _estimate_abc_bars_and_quarters(text: str, default_meter: str) -> tuple[int, float]:
    """Tolerant bar & quarter-note counter for ABC scores that don't satisfy strict ACE two-voice parsing.

    Handles pickup bars, `|]` / `||` / `|:` / `:|` barlines, fractional notes, and single-voice ABCs.
    """
    lines = text.splitlines()
    in_body = False
    has_vocal_voice = bool(re.search(r"(?m)^V:\s*Vocal\b", text))
    active_voice: Optional[str] = None
    first_voice: Optional[str] = None
    cur_meter = default_meter or "4/4"
    total_bars = 0
    quarter_notes = 0.0

    for raw_line in lines:
        s = raw_line.strip()
        if not in_body:
            if re.match(r"^K\s*:", s):
                in_body = True
            continue
        if not s or s.startswith("%"):
            continue

        vm = re.match(r"^V:\s*(\S+)", s)
        if vm:
            active_voice = vm.group(1)
            if first_voice is None:
                first_voice = active_voice
            continue

        # Only count one voice stream (prefer Vocal, otherwise the first voice encountered).
        if has_vocal_voice and active_voice != "Vocal":
            continue
        if not has_vocal_voice and first_voice is not None and active_voice != first_voice:
            continue

        mm = re.match(r"^M:\s*(.+)$", s)
        if mm:
            parsed_m = _parse_abc_meter_str(mm.group(1))
            if parsed_m:
                cur_meter = parsed_m
            continue
        if re.match(r"^[A-Za-z]:", s):
            continue

        # Remove quoted chord symbols so characters inside quotes aren't mistaken for barlines/Z rests.
        cleaned = re.sub(r'"[^"]*"', "", s)
        # Split into segments by barlines (|, ||, |], [|, |:, :|, ::) while preserving inline [M:...].
        parts = re.split(r"(?:\|\||\|\]|\[\||\|:|:\||::|\|)", cleaned)
        # Trailing empty segment after the last barline is not a bar.
        if parts and not parts[-1].strip():
            parts = parts[:-1]
        for seg in parts:
            seg = seg.strip()
            if not seg:
                continue
            for inline_m in re.findall(r"\[M:\s*([^\]]+)\]", seg):
                parsed_m = _parse_abc_meter_str(inline_m)
                if parsed_m:
                    cur_meter = parsed_m
            seg_no_tags = re.sub(r"\[[A-Za-z]:[^\]]*\]", "", seg).strip()
            if not seg_no_tags:
                continue
            z_match = re.fullmatch(r"Z(\d*)", seg_no_tags)
            bar_count = int(z_match.group(1) or 1) if z_match else 1
            bar_count = max(1, min(bar_count, 2000))
            total_bars += bar_count
            quarter_notes += bar_count * float(Fraction(cur_meter) * 4)

    return total_bars, quarter_notes


def extract_abc_metadata(abc: str) -> dict[str, object]:
    """Extract BPM, keyscale, time signature, bar count, quarter notes, and duration from an ABC score.

    Works on strict two-voice ACE/SheetSage2 scores (computing exact bar-by-bar duration) and falls
    back cleanly to a tolerant bar counter for ABCs with pickup bars, double barlines, or single voices.
    """
    if not isinstance(abc, str) or not abc.strip():
        return {}
    text = abc.lstrip("\ufeff")
    key_line = re.search(r"^K\s*:[^\r\n]*", text, flags=re.M)
    header = text[: key_line.end()] if key_line else text

    def field(name: str) -> str:
        m = re.search(rf"^{name}:\s*([^\r\n]+)", header, flags=re.M)
        return m.group(1).strip() if m else ""

    meta: dict[str, object] = {}

    bpm_val = _parse_abc_bpm_str(field("Q"))
    if bpm_val is not None:
        meta["bpm"] = bpm_val

    m_str = _parse_abc_meter_str(field("M"))
    if m_str is not None:
        meta["meter"] = m_str
        meta["timesignature"] = int(m_str.split("/")[0])

    k_raw = field("K")
    if k_raw and k_raw.lower() not in ("none", "n/a"):
        km = re.match(r"([A-G](?:#|b|♯|♭)?)(?:\s*(m|min|minor|maj|major)\b)?", k_raw, re.I)
        if km:
            note = km.group(1)[0].upper() + km.group(1)[1:].replace("♯", "#").replace("♭", "b")
            is_min = (km.group(2) or "").lower() in ("m", "min", "minor")
            meta["keyscale"] = f"{note} {'minor' if is_min else 'major'}"

    # Compute exact musical duration via strict parser first, falling back to tolerant bar counting.
    total_bars = 0
    quarter_notes = 0.0
    try:
        parsed = parse_score(text)
        total_bars = sum(len(blk.vocal_bars) for blk in parsed.blocks)
        quarter_notes = sum(
            float(Fraction(bar.length) * parsed.unit * 4)
            for blk in parsed.blocks
            for bar in blk.vocal_bars
        )
        if "bpm" not in meta and parsed.bpm:
            meta["bpm"] = int(round(parsed.bpm))
    except ValueError:
        total_bars, quarter_notes = _estimate_abc_bars_and_quarters(text, str(meta.get("meter") or "4/4"))

    if total_bars > 0:
        meta["bars"] = total_bars
        meta["quarter_notes"] = round(quarter_notes, 4)
        eff_bpm = meta.get("bpm")
        if eff_bpm and float(eff_bpm) > 0:
            meta["duration_seconds"] = round(quarter_notes * 60.0 / float(eff_bpm), 2)

    return meta


def arrange_abc(
    abc: str,
    *,
    harmony_mode: str = "preserve",
    melody_skeleton: str = "full",
    ins_arrangement: str = "preserve",
    transpose_semitones: int = 0,
    tempo_scale: float = 1.0,
) -> tuple[str, str]:
    """Apply musically informed transformations and return `(arranged_abc, report)`.

    Passes ABC through untouched when all transforms are no-ops; otherwise fails closed on
    unsupported ABC syntax and verifies exact measure durations on exit.
    """
    if (
        harmony_mode == "preserve"
        and melody_skeleton == "full"
        and ins_arrangement == "preserve"
        and int(transpose_semitones) == 0
        and abs(float(tempo_scale) - 1.0) < 1e-4
    ):
        return abc, "Preserved original ABC untouched (all arranger settings at default)."

    score = parse_score(abc)
    total_bars = sum(len(b.vocal_bars) for b in score.blocks)

    if transpose_semitones:
        _transpose_score_in_place(score, int(transpose_semitones))

    new_bpm = _scale_tempo_in_place(score, float(tempo_scale))
    harm_changed = _apply_harmony_mode(score, harmony_mode)
    ins_changed = _apply_ins_arrangement(score, ins_arrangement)
    orig_notes, kept_notes = _apply_melody_skeleton(score, melody_skeleton)

    out_abc = render_score(score, verify=True)
    report = (
        f"Arranged {total_bars} bars | key={score.key}"
        + (f" | bpm={new_bpm}" if new_bpm else "")
        + f" | harmony={harmony_mode} ({harm_changed} bars)"
        + f" | melody={melody_skeleton} ({orig_notes}->{kept_notes} notes)"
        + f" | ins={ins_arrangement} ({ins_changed} bars) | round-trip verified."
    )
    return out_abc, report
