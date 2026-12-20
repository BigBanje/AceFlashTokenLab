"""Round-trip-verified ACE two-voice ABC parser, metadata extractor, and score tools.

Supports the two-voice (`V: Vocal`, `V: Ins`) ABC dialect used by ACE Music V1 Flash and
SheetSage2:
  - Headers: X:, T:, M:, L:, Q:, V: Vocal ..., V: Ins ..., K:
  - Paired `V: Vocal` / `V: Ins` blocks with `Z`/`Zn` multi-bar rests, `z` rests,
    accidentals (`^^`, `^`, `=`, `_`, `__`), octaves (`,`, `'`), ties (`-`),
    quoted chord symbols, and inline `[K:...]` key changes.
  - Operations: score treatment (Preserve original, Vocal to instrumental, Remove vocal
    melody, Chords only), transposition (-12..+12 semitones), and tempo scaling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import re

ACC_TO_SEMI = {"^^": 2, "^": 1, "=": 0, "_": -1, "__": -2}
SEMI_TO_ACC = {v: k for k, v in ACC_TO_SEMI.items()}
NATURAL_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
PC_SHARP = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
PC_FLAT = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

_MAJOR_KEYS = ("Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#")
_MINOR_KEYS = ("Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m")
MAJOR_KEY_SIG = dict(zip(_MAJOR_KEYS, range(-7, 8), strict=True))
MINOR_KEY_SIG = dict(zip(_MINOR_KEYS, range(-7, 8), strict=True))

CANONICAL_MAJOR_BY_PC = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
CANONICAL_MINOR_BY_PC = ("Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm")

NOTE_NAME_TO_PC = {
    "C": 0, "B#": 0, "Dbb": 0, "C#": 1, "Db": 1, "D": 2, "C##": 2, "Ebb": 2,
    "D#": 3, "Eb": 3, "E": 4, "Fb": 4, "D##": 4, "F": 5, "E#": 5, "Gbb": 5,
    "F#": 6, "Gb": 6, "G": 7, "F##": 7, "Abb": 7, "G#": 8, "Ab": 8,
    "A": 9, "G##": 9, "Bbb": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11, "A##": 11,
}

TOKEN_RE = re.compile(
    r'(?P<chord>"[^"\r\n]+")'
    r"|(?P<key>\[K:\s*[^\]]+\])"
    r"|(?P<whole_rest>Z\d*)"
    r"|(?P<note>(?P<acc>\^\^|__|\^|_|=)?(?P<pitch>[A-Ga-g][,']*|z)(?P<dur>\d*)(?P<tie>-?))"
    r"|(?P<bar>\|)"
    r"|(?P<space>\s+)"
)

CHORD_RE = re.compile(
    r"^(?P<root>[A-G](?:#|b)?)(?P<qual>maj7|m\(maj7\)|m7b5|dim7|7sus4|sus4|sus2|dim|aug|m7|m6|m|7|6|)"
    r"(?:/(?P<bass>[A-G](?:#|b)?))?$"
)

SCORE_TREATMENT_MODES = (
    "Preserve original",
    "Vocal to instrumental",
    "Remove vocal melody",
    "Chords only",
)


@dataclass(frozen=True)
class NoteEvent:
    start: int
    length: int
    midi: int
    pitch_text: str
    accidental: int
    tie: bool = False


@dataclass
class Bar:
    length: int
    meter: str
    start_key: str
    end_key: str
    keys: list[tuple[int, str]] = field(default_factory=list)
    chords: list[tuple[int, str]] = field(default_factory=list)
    notes: list[NoteEvent] = field(default_factory=list)


@dataclass
class PairedBlock:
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
    bpm: float | None
    key: str
    blocks: list[PairedBlock]
    trailing_lines: list[str]


def key_signature_map(key: str) -> dict[str, int]:
    k = key.strip()
    count = MAJOR_KEY_SIG.get(k, MINOR_KEY_SIG.get(k))
    if count is None:
        raise ValueError(f"Unsupported key signature {key!r}")
    letters = "FCGDAEB" if count > 0 else "BEADGCF"
    return {c: (1 if count > 0 else -1) for c in letters[: abs(count)]}


def key_prefers_flats(key: str) -> bool:
    k = key.strip()
    return MAJOR_KEY_SIG.get(k, MINOR_KEY_SIG.get(k, 0)) < 0


def transpose_key(key: str, semitones: int) -> str:
    k = key.strip()
    is_minor = k.endswith("m")
    root = k[:-1] if is_minor else k
    if root not in NOTE_NAME_TO_PC:
        raise ValueError(f"Cannot parse tonic from key {key!r}")
    new_pc = (NOTE_NAME_TO_PC[root] + semitones) % 12
    return CANONICAL_MINOR_BY_PC[new_pc] if is_minor else CANONICAL_MAJOR_BY_PC[new_pc]


def spell_pc(pc: int, prefer_flats: bool) -> str:
    return (PC_FLAT if prefer_flats else PC_SHARP)[pc % 12]


def transpose_chord_symbol(quoted: str, semitones: int, prefer_flats: bool) -> str:
    m = CHORD_RE.fullmatch(quoted.strip().strip('"').strip())
    if not m:
        return quoted
    root_pc = (NOTE_NAME_TO_PC[m.group("root")] + semitones) % 12
    qual = m.group("qual")
    bass_str = m.group("bass")
    root = spell_pc(root_pc, prefer_flats)
    if bass_str:
        bass_pc = (NOTE_NAME_TO_PC[bass_str] + semitones) % 12
        if bass_pc != root_pc:
            return f'"{root}{qual}/{spell_pc(bass_pc, prefer_flats)}"'
    return f'"{root}{qual}"'


def abc_pitch_to_midi(pitch_text: str, accidental: int) -> int:
    letter = pitch_text[0]
    octave = (4 if letter.isupper() else 5) + pitch_text.count("'") - pitch_text.count(",")
    return (octave + 1) * 12 + NATURAL_PC[letter.upper()] + accidental


def _format_abc_letter_octave(letter: str, octave: int) -> str:
    if octave >= 5:
        return letter.lower() + ("'" * (octave - 5))
    return letter.upper() + ("," * (4 - octave))


def midi_to_abc_pitch(midi: int, key: str) -> tuple[str, int]:
    midi = max(24, min(108, int(midi)))
    sig = key_signature_map(key)
    pc = midi % 12
    octave = (midi // 12) - 1
    for letter, nat_pc in NATURAL_PC.items():
        alt = sig.get(letter, 0)
        if (nat_pc + alt) % 12 == pc:
            eff_oct = octave + (1 if letter == "C" and alt == -1 and pc == 11 else (-1 if letter == "B" and alt == 1 and pc == 0 else 0))
            return _format_abc_letter_octave(letter, eff_oct), alt
    name = spell_pc(pc, key_prefers_flats(key))
    alt = 1 if name.endswith("#") else (-1 if name.endswith("b") else 0)
    return _format_abc_letter_octave(name[0], octave), alt


def bar_unit_length(meter: str, unit: Fraction) -> int:
    if not re.fullmatch(r"\d+/\d+", meter):
        raise ValueError(f"Unsupported meter {meter!r}")
    n = Fraction(meter) / unit
    if n.denominator != 1 or not 1 <= n <= 4096:
        raise ValueError(f"Invalid bar duration for meter={meter} and L={unit}")
    return int(n)


def _consume_note_token(
    m: re.Match[str],
    offset: int,
    size: int,
    key: str,
    bar_acc: dict[str, int],
    notes: list[NoteEvent],
) -> int:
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
            bar_acc[letter] = ACC_TO_SEMI[acc]
        alt = bar_acc.get(letter, key_signature_map(key).get(letter, 0))
        notes.append(NoteEvent(offset, dur, abc_pitch_to_midi(pitch, alt), pitch, alt, tie))
    return offset + dur


def parse_voice_bars(text: str, meter: str, key: str, unit: Fraction) -> tuple[list[Bar], str]:
    size = bar_unit_length(meter, unit)
    bars: list[Bar] = []
    notes: list[NoteEvent] = []
    chords: list[tuple[int, str]] = []
    keys: list[tuple[int, str]] = []
    start_key, bar_acc = key, {}
    offset, pos, whole = 0, 0, 0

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
            notes, chords, keys, bar_acc = [], [], [], {}
            offset, whole, start_key = 0, 0, key
        elif whole:
            raise ValueError("Unexpected musical token after whole-bar rest.")
        elif m.group("chord"):
            if chords and chords[-1][0] == offset:
                chords[-1] = (offset, m.group("chord"))
            else:
                chords.append((offset, m.group("chord")))
        elif m.group("key"):
            key = m.group("key")[3:-1].strip()
            key_signature_map(key)
            keys.append((offset, key))
            bar_acc = {}
        else:
            offset = _consume_note_token(m, offset, size, key, bar_acc, notes)

    if offset or whole or notes or chords or keys or not bars:
        raise ValueError("Incomplete or empty voice block (missing trailing '|').")
    return bars, key


def render_bar(bar: Bar) -> str:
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

    for t in sorted(events):
        if t < cursor:
            raise ValueError(f"Overlapping note at offset {t} < cursor {cursor}.")
        if t > cursor:
            gap = t - cursor
            out.append("z" + (str(gap) if gap != 1 else ""))
            cursor = t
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
                dur = str(n.length) if n.length != 1 else ""
                out.append(f"{prefix}{n.pitch_text}{dur}{'-' if n.tie else ''}")
                cursor += n.length

    if bar.length > cursor:
        gap = bar.length - cursor
        out.append("z" + (str(gap) if gap != 1 else ""))
    return "".join(out) + "|"


def render_bars_compact(bars: list[Bar]) -> str:
    compact: list[str] = []
    z_run = 0
    for item in (render_bar(b) for b in bars):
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


def _split_header_body(abc: str) -> tuple[list[str], list[str], dict[str, str]]:
    if not isinstance(abc, str) or not abc.strip():
        raise ValueError("Empty ABC score.")
    header: list[str] = []
    body: list[str] = []
    seen_key = False
    for line in abc.lstrip("\ufeff").splitlines():
        if not seen_key:
            header.append(line)
            if re.match(r"^K\s*:", line):
                seen_key = True
        else:
            body.append(line)
    if not seen_key:
        raise ValueError("Missing K: header in ABC score.")
    fields = {
        m.group(1): m.group(2).strip()
        for line in header
        if (m := re.match(r"^([MLKQ]):\s*(.*)$", line))
    }
    if not all(k in fields for k in ("M", "L", "K")):
        raise ValueError("ABC header must define M:, L:, and K:.")
    voices = sorted(re.findall(r"^V:\s*(\S+)", "\n".join(header), re.M))
    if voices != ["Ins", "Vocal"]:
        raise ValueError(f"Expected two-voice ACE ABC with Vocal and Ins, found {voices!r}.")
    return header, body, fields


def _read_voice_chunk(body: list[str], idx: int, voice_state: list[str]) -> tuple[list[str], list[str], int]:
    v_header = [body[idx - 1]]
    music_lines: list[str] = []
    while idx < len(body):
        s = body[idx].strip()
        if not s or s.startswith(("%", "V:")):
            break
        change = re.fullmatch(r"([MK]):\s*(.+)", s)
        if change:
            if music_lines:
                raise ValueError("Mid-block M:/K: changes must use inline [K:] or start a new block.")
            voice_state[0 if change.group(1) == "M" else 1] = change.group(2).strip()
            v_header.append(body[idx])
        else:
            music_lines.append(s)
        idx += 1
    return v_header, music_lines, idx


def parse_score(abc: str) -> ParsedScore:
    header, body, fields = _split_header_body(abc)
    unit = Fraction(fields["L"])
    key_signature_map(fields["K"])
    bpm_int = _parse_abc_bpm_str(fields.get("Q", ""))
    bpm = float(bpm_int) if bpm_int is not None else None

    state = {v: [fields["M"], fields["K"]] for v in ("Vocal", "Ins")}
    blocks: list[PairedBlock] = []
    pending_comments: list[str] = []
    pending_vocal: tuple[list[str], list[Bar], list[str]] | None = None

    idx = 0
    while idx < len(body):
        raw_line = body[idx]
        line = raw_line.strip()
        idx += 1
        if not line or line.startswith("%"):
            if pending_vocal is not None:
                raise ValueError("Unexpected comment or blank line between paired Vocal and Ins blocks.")
            pending_comments.append(raw_line)
            continue
        v_match = re.fullmatch(r"V:\s*(Vocal|Ins)", line)
        if not v_match:
            raise ValueError(f"Expected 'V: Vocal' or 'V: Ins', found {line!r}.")
        voice = v_match.group(1)
        v_header, music_lines, idx = _read_voice_chunk(body, idx, state[voice])
        bars, end_key = parse_voice_bars("".join(music_lines), state[voice][0], state[voice][1], unit)
        state[voice][1] = end_key

        if voice == "Vocal":
            if pending_vocal is not None:
                raise ValueError("Consecutive V: Vocal blocks without paired V: Ins.")
            pending_vocal = (v_header, bars, pending_comments)
            pending_comments = []
        else:
            if pending_vocal is None:
                raise ValueError("V: Ins block without preceding V: Vocal.")
            vh, vb, comments = pending_vocal
            pending_vocal = None
            if len(vb) != len(bars):
                raise ValueError(f"Bar count mismatch between Vocal ({len(vb)}) and Ins ({len(bars)}).")
            blocks.append(PairedBlock(comments, vh, v_header, vb, bars))

    if pending_vocal is not None or not blocks:
        raise ValueError("Incomplete or empty two-voice ABC score.")
    return ParsedScore(header, fields["M"], unit, bpm, fields["K"], blocks, pending_comments)


def render_score(score: ParsedScore, verify: bool = True) -> str:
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


def _transpose_score_in_place(score: ParsedScore, semitones: int) -> None:
    if semitones == 0:
        return
    new_root = transpose_key(score.key, semitones)
    score.key = new_root
    score.header = [
        re.sub(r"^K\s*:.*$", f"K:{new_root}", line) if re.match(r"^K\s*:", line) else line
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
        for bar in blk.vocal_bars + blk.ins_bars:
            bar.start_key = transpose_key(bar.start_key, semitones)
            bar.end_key = transpose_key(bar.end_key, semitones)
            bar.keys = [(t, transpose_key(k, semitones)) for t, k in bar.keys]
            prefer_flats = key_prefers_flats(bar.start_key)
            bar.chords = [(t, transpose_chord_symbol(c, semitones, prefer_flats)) for t, c in bar.chords]
            active_key, key_idx = bar.start_key, 0
            new_notes: list[NoteEvent] = []
            for n in bar.notes:
                while key_idx < len(bar.keys) and bar.keys[key_idx][0] <= n.start:
                    active_key = bar.keys[key_idx][1]
                    key_idx += 1
                new_midi = max(24, min(108, n.midi + semitones))
                p_txt, alt = midi_to_abc_pitch(new_midi, active_key)
                new_notes.append(NoteEvent(n.start, n.length, new_midi, p_txt, alt, n.tie))
            bar.notes = new_notes


def _scale_tempo_in_place(score: ParsedScore, tempo_scale: float) -> int | None:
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
        new_header.insert(max(0, len(new_header) - 1), f"Q:1/4={new_bpm}")
    score.header = new_header
    return new_bpm


def _move_vocal_to_ins(score: ParsedScore) -> int:
    dropped = 0
    for blk in score.blocks:
        for vbar, ibar in zip(blk.vocal_bars, blk.ins_bars, strict=True):
            v_notes = sorted(vbar.notes, key=lambda n: n.start)
            kept_ins: list[NoteEvent] = []
            for inote in sorted(ibar.notes, key=lambda n: n.start):
                i_end = inote.start + inote.length
                if any(not (i_end <= vn.start or inote.start >= vn.start + vn.length) for vn in v_notes):
                    dropped += 1
                    if kept_ins and kept_ins[-1].tie:
                        p = kept_ins[-1]
                        kept_ins[-1] = NoteEvent(p.start, p.length, p.midi, p.pitch_text, p.accidental, False)
                else:
                    kept_ins.append(inote)
            vbar.notes = []
            ibar.notes = sorted(v_notes + kept_ins, key=lambda n: n.start)
    return dropped


def strip_melody_keep_chords(abc: str, clear_ins: bool = True) -> str:
    score = parse_score(abc)
    for blk in score.blocks:
        for vbar, ibar in zip(blk.vocal_bars, blk.ins_bars, strict=True):
            vbar.notes = []
            if clear_ins:
                ibar.notes = []
    return render_score(score, verify=True)


def process_abc_score(
    abc: str,
    *,
    score_treatment: str = "Preserve original",
    transpose_semitones: int = 0,
    tempo_scale: float = 1.0,
) -> tuple[str, str]:
    """Apply score treatment, transposition, and tempo scaling; passes untouched when all are default."""
    if not isinstance(abc, str) or not abc.strip():
        return "", "No ABC supplied"
    if score_treatment not in SCORE_TREATMENT_MODES:
        raise ValueError(f"Unknown score_treatment: {score_treatment!r}")

    clean_in = abc.lstrip("\ufeff")
    semis = int(transpose_semitones)
    t_scale = float(tempo_scale)
    if score_treatment == "Preserve original" and semis == 0 and abs(t_scale - 1.0) < 1e-4:
        return clean_in, "Preserved original score"

    score = parse_score(clean_in)
    notes_summary: list[str] = []

    if semis:
        _transpose_score_in_place(score, semis)
        notes_summary.append(f"transposed {semis:+d} st -> {score.key}")
    new_bpm = _scale_tempo_in_place(score, t_scale)
    if new_bpm is not None:
        notes_summary.append(f"tempo -> {new_bpm} BPM")

    if score_treatment == "Vocal to instrumental":
        dropped = _move_vocal_to_ins(score)
        msg = "vocal -> instrumental"
        if dropped:
            msg += f" ({dropped} overlapping ins note(s) resolved)"
        notes_summary.append(msg)
    elif score_treatment == "Remove vocal melody":
        removed = sum(len(b.notes) for blk in score.blocks for b in blk.vocal_bars)
        for blk in score.blocks:
            for b in blk.vocal_bars:
                b.notes = []
        notes_summary.append(f"removed {removed} vocal note(s)")
    elif score_treatment == "Chords only":
        chord_count = sum(len(b.chords) for blk in score.blocks for b in blk.vocal_bars)
        if chord_count == 0:
            raise ValueError(
                "Chords only requires 'full' transcription mode — no chord symbols were found in this ABC score."
            )
        for blk in score.blocks:
            for vbar, ibar in zip(blk.vocal_bars, blk.ins_bars, strict=True):
                vbar.notes = []
                ibar.notes = []
        notes_summary.append(f"chords only ({chord_count} chord(s))")

    out_abc = render_score(score, verify=True)
    return out_abc, " | ".join(notes_summary) if notes_summary else "Round-trip verified"


def _parse_abc_meter_str(raw: str) -> str | None:
    m_str = raw.strip().replace(" ", "")
    if m_str == "C":
        return "4/4"
    if m_str == "C|":
        return "2/2"
    m = re.fullmatch(r"(\d+)/(\d+)", m_str)
    if m and int(m.group(1)) > 0 and int(m.group(2)) > 0:
        return f"{int(m.group(1))}/{int(m.group(2))}"
    return None


def _parse_abc_bpm_str(raw: str) -> int | None:
    text = re.sub(r'"[^"]*"', "", raw.strip()).strip()
    if not text:
        return None
    m_frac = re.search(r"(\d+)\s*/\s*(\d+)\s*=\s*(\d+(?:\.\d+)?)", text)
    if m_frac and int(m_frac.group(2)) > 0:
        bpm = round(float(m_frac.group(3)) * 4.0 * int(m_frac.group(1)) / int(m_frac.group(2)))
        return int(bpm) if 10 <= bpm <= 300 else None
    m_num = re.fullmatch(r"(\d+(?:\.\d+)?)", text)
    if m_num:
        bpm = round(float(m_num.group(1)))
        return int(bpm) if 10 <= bpm <= 300 else None
    return None


def _count_line_bars(line: str, cur_meter: str) -> tuple[int, float, str]:
    cleaned = re.sub(r'"[^"]*"', "", line)
    parts = re.split(r"(?:\|\||\|\]|\[\||\|:|:\||::|\|)", cleaned)
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    bars, quarters = 0, 0.0
    for seg in (p.strip() for p in parts):
        if not seg:
            continue
        for inline_m in re.findall(r"\[M:\s*([^\]]+)\]", seg):
            parsed_m = _parse_abc_meter_str(inline_m)
            if parsed_m:
                cur_meter = parsed_m
        seg_body = re.sub(r"\[[A-Za-z]:[^\]]*\]", "", seg).strip()
        if not seg_body:
            continue
        z_match = re.fullmatch(r"Z(\d*)", seg_body)
        count = max(1, min(int(z_match.group(1) or 1) if z_match else 1, 2000))
        bars += count
        quarters += count * float(Fraction(cur_meter) * 4)
    return bars, quarters, cur_meter


def _estimate_abc_bars_and_quarters(text: str, default_meter: str) -> tuple[int, float]:
    in_body = False
    has_vocal = bool(re.search(r"(?m)^V:\s*Vocal\b", text))
    active_voice: str | None = None
    first_voice: str | None = None
    cur_meter = default_meter or "4/4"
    total_bars, quarter_notes = 0, 0.0

    for raw_line in text.splitlines():
        s = raw_line.strip()
        if not in_body:
            in_body = bool(re.match(r"^K\s*:", s))
            continue
        if not s or s.startswith("%"):
            continue
        if vm := re.match(r"^V:\s*(\S+)", s):
            active_voice = vm.group(1)
            first_voice = first_voice or active_voice
            continue
        if (has_vocal and active_voice != "Vocal") or (not has_vocal and first_voice and active_voice != first_voice):
            continue
        if mm := re.match(r"^M:\s*(.+)$", s):
            cur_meter = _parse_abc_meter_str(mm.group(1)) or cur_meter
            continue
        if re.match(r"^[A-Za-z]:", s):
            continue
        b, q, cur_meter = _count_line_bars(s, cur_meter)
        total_bars += b
        quarter_notes += q
    return total_bars, quarter_notes


def extract_abc_metadata(abc: str) -> dict[str, object]:
    """Extract BPM, keyscale, meter, timesignature, bars, quarter_notes, and duration_seconds."""
    if not isinstance(abc, str) or not abc.strip():
        return {}
    text = abc.lstrip("\ufeff")
    key_line = re.search(r"^K\s*:[^\r\n]*", text, flags=re.M)
    header = text[: key_line.end()] if key_line else text

    def field(name: str) -> str:
        m = re.search(rf"^{name}:\s*([^\r\n]+)", header, flags=re.M)
        return m.group(1).strip() if m else ""

    meta: dict[str, object] = {}
    if (bpm_val := _parse_abc_bpm_str(field("Q"))) is not None:
        meta["bpm"] = bpm_val
    if (m_str := _parse_abc_meter_str(field("M"))) is not None:
        meta["meter"] = m_str
        meta["timesignature"] = int(m_str.split("/")[0])
    k_raw = field("K")
    if k_raw and k_raw.lower() not in ("none", "n/a") and (km := re.match(r"([A-G](?:#|b|♯|♭)?)(?:\s*(m|min|minor|maj|major)\b)?", k_raw, re.I)):
        note = km.group(1)[0].upper() + km.group(1)[1:].replace("♯", "#").replace("♭", "b")
        is_min = (km.group(2) or "").lower() in ("m", "min", "minor")
        meta["keyscale"] = f"{note} {'minor' if is_min else 'major'}"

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
